"""PyTorch port of fpo.py — Flow Policy Optimization agent.

Faithfully reproduces the JAX implementation from the paper
"Flow Policy Optimization" (https://arxiv.org/pdf/2507.21053).

Key design choices (matching the JAX code):
- Flow network predicts velocity u = x1 - x0 ("u_but_supervise_as_eps" mode by default)
- Euler integration from t=1 (noise) to t=0 (action)
- Policy ratio rho_s = exp(initial_cfm_loss - current_cfm_loss) used as PPO importance weight
- GAE advantage estimation
- Adam optimizer with manual LR scaling (matches optax.scale_by_adam pattern)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor

from .math_utils import RunningStats
from .networks import FlowMLP, ValueMLP


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class FpoConfig:
    # Dimensions (must be set at construction time)
    obs_dim: int = 3
    action_dim: int = 1

    # Flow parameters
    flow_steps: int = 10
    output_mode: Literal["u", "u_but_supervise_as_eps"] = "u_but_supervise_as_eps"
    timestep_embed_dim: int = 8   # Must be divisible by 2
    n_samples_per_action: int = 8
    average_losses_before_exp: bool = True
    discretize_t_for_training: bool = True
    feather_std: float = 0.0
    policy_mlp_output_scale: float = 0.25

    loss_mode: Literal["fpo", "denoising_mdp"] = "fpo"
    final_steps_only: bool = False

    # Fixed noise for denoising MDP / DDPO-style updates
    sde_sigma: float = 0.0

    clipping_epsilon: float = 0.05

    # Training hyper-parameters
    batch_size: int = 256
    discounting: float = 0.99
    learning_rate: float = 3e-4
    normalize_observations: bool = True
    num_envs: int = 1           # For gym-style single-env usage
    num_minibatches: int = 8
    num_updates_per_batch: int = 10
    reward_scaling: float = 1.0
    unroll_length: int = 200    # Steps per rollout

    gae_lambda: float = 0.95
    normalize_advantage: bool = True
    value_loss_coeff: float = 0.5

    # Network architecture
    policy_hidden_dims: tuple[int, ...] = field(default_factory=lambda: (64, 64, 64, 64))
    value_hidden_dims: tuple[int, ...] = field(default_factory=lambda: (256, 256, 256, 256, 256))

    def __post_init__(self) -> None:
        assert self.timestep_embed_dim % 2 == 0, "timestep_embed_dim must be even"


# ---------------------------------------------------------------------------
# Action info (stored alongside transitions for importance-weight recomputation)
# ---------------------------------------------------------------------------

@dataclass
class FpoActionInfo:
    """Stored during rollout for FPO ratio computation at update time."""
    loss_eps: Tensor            # (n_samples, action_dim) — noise samples
    loss_t: Tensor              # (n_samples, 1)          — timestep samples
    initial_cfm_loss: Tensor    # (n_samples,)            — CFM loss at rollout time


@dataclass
class DenoisingMdpActionInfo:
    """For treating the denoising chain as an MDP (DDPO-style)."""
    full_x_t_path: Tensor       # (flow_steps+1, action_dim)
    initial_log_likelihood: Tensor  # (flow_steps,)


# ---------------------------------------------------------------------------
# FPO Agent
# ---------------------------------------------------------------------------

class FpoAgent(nn.Module):
    """Flow Policy Optimization agent.

    This is a drop-in replacement for the JAX FpoState class.
    Call `sample_action()` during rollout collection and `update()` after
    collecting a batch of transitions.
    """

    def __init__(self, config: FpoConfig, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.config = config
        self.device = torch.device(device)

        self.flow_net = FlowMLP(
            obs_dim=config.obs_dim,
            action_dim=config.action_dim,
            timestep_embed_dim=config.timestep_embed_dim,
            hidden_dims=config.policy_hidden_dims,
            output_scale=config.policy_mlp_output_scale,
        ).to(self.device)

        self.value_net = ValueMLP(
            obs_dim=config.obs_dim,
            hidden_dims=config.value_hidden_dims,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.parameters(), lr=config.learning_rate, eps=1e-8)

        # Running observation statistics (not an nn.Module, managed manually)
        self.obs_stats = RunningStats.init((config.obs_dim,), device=self.device)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def get_schedule(self) -> tuple[Tensor, Tensor]:
        """Returns (t_current, t_next) each of shape (flow_steps,)."""
        full = torch.linspace(1.0, 0.0, self.config.flow_steps + 1, device=self.device)
        return full[:-1], full[1:]

    def embed_timestep(self, t: Tensor) -> Tensor:
        """Embed (*, 1) timestep into (*, timestep_embed_dim) using sinusoidal encoding."""
        assert t.shape[-1] == 1
        d = self.config.timestep_embed_dim
        freqs = (2.0 ** torch.arange(d // 2, device=self.device)).float()
        scaled = t * freqs  # (*, d//2)
        return torch.cat([scaled.cos(), scaled.sin()], dim=-1)  # (*, d)

    def _normalize_obs(self, obs: Tensor) -> Tensor:
        if self.config.normalize_observations:
            return (obs - self.obs_stats.mean) / (self.obs_stats.std + 1e-8)
        return obs

    # ------------------------------------------------------------------
    # CFM loss (used for both rollout storage and update-time recomputation)
    # ------------------------------------------------------------------

    def _compute_cfm_loss(
        self,
        obs_norm: Tensor,   # (*, obs_dim)
        action: Tensor,     # (*, action_dim)
        eps: Tensor,        # (*, n_samples, action_dim)
        t: Tensor,          # (*, n_samples, 1)
    ) -> Tensor:
        """Returns per-sample CFM loss of shape (*, n_samples)."""
        batch_shape = action.shape[:-1]
        action_dim = action.shape[-1]
        n_s = self.config.n_samples_per_action
        obs_dim = obs_norm.shape[-1]

        assert eps.shape == (*batch_shape, n_s, action_dim)
        assert t.shape == (*batch_shape, n_s, 1)

        # x_t = t * eps + (1-t) * action  — interpolate along straight-line path
        x_t = t * eps + (1.0 - t) * action.unsqueeze(-2)  # (*, n_s, action_dim)

        # Broadcast obs to match (*, n_s, obs_dim)
        obs_expanded = obs_norm.unsqueeze(-2).expand(*batch_shape, n_s, obs_dim)
        t_embed = self.embed_timestep(t)  # (*, n_s, embed_dim)

        network_pred = self.flow_net(obs_expanded, x_t, t_embed)  # (*, n_s, action_dim)

        if self.config.output_mode == "u":
            velocity_gt = eps - action.unsqueeze(-2)
            loss = ((network_pred - velocity_gt) ** 2).mean(dim=-1)  # (*, n_s)
        else:  # "u_but_supervise_as_eps"
            # Predict x1 from x_t using the velocity
            velocity_pred = network_pred
            x0_pred = x_t - t * velocity_pred
            x1_pred = x0_pred + velocity_pred
            loss = ((eps - x1_pred) ** 2).mean(dim=-1)  # (*, n_s)

        return loss  # (*, n_s)

    # ------------------------------------------------------------------
    # Denoising MDP log-likelihood (for DDPO-style experiments)
    # ------------------------------------------------------------------

    def _compute_denoising_log_likelihood(
        self,
        obs_norm: Tensor,   # (*, obs_dim)
        x_t_path: Tensor,   # (*, flow_steps+1, action_dim)
    ) -> Tensor:
        """Returns log likelihood for each Euler step, shape (*, flow_steps)."""
        *batch_dims, total_states, action_dim = x_t_path.shape
        t_current, t_next = self.get_schedule()
        flow_steps = t_current.shape[0]

        assert total_states == flow_steps + 1

        x_t = x_t_path[..., :-1, :]      # (*, flow_steps, action_dim)
        x_t_next = x_t_path[..., 1:, :]  # (*, flow_steps, action_dim)
        dt = t_next - t_current           # (flow_steps,)

        # Broadcast obs across flow steps
        obs_expanded = obs_norm.unsqueeze(-2).expand(*batch_dims, flow_steps, obs_dim := obs_norm.shape[-1])  # noqa: E231
        t_embed = self.embed_timestep(t_current.unsqueeze(-1))  # (flow_steps, embed_dim)
        t_embed = t_embed.expand(*batch_dims, flow_steps, self.config.timestep_embed_dim)

        velocity_pred = self.flow_net(obs_expanded, x_t, t_embed)  # (*, flow_steps, action_dim)

        expected_next = x_t + dt.view(*([1] * len(batch_dims)), flow_steps, 1) * velocity_pred
        realized_noise = (x_t_next - expected_next) / (self.config.sde_sigma + 1e-6)

        log_ll = (
            -0.5 * (realized_noise ** 2).sum(dim=-1)
            - 0.5 * action_dim * math.log(2 * math.pi)
        )
        return log_ll  # (*, flow_steps)

    # ------------------------------------------------------------------
    # Action sampling
    # ------------------------------------------------------------------

    @torch.no_grad()
    def sample_action(
        self, obs: Tensor, deterministic: bool = False
    ) -> tuple[Tensor, FpoActionInfo | DenoisingMdpActionInfo]:
        """Sample an action for a single (or batched) observation.

        Args:
            obs: (*, obs_dim)
            deterministic: If True skip feathering noise

        Returns:
            action: (*, action_dim)
            action_info: FpoActionInfo or DenoisingMdpActionInfo
        """
        obs_norm = self._normalize_obs(obs)
        batch_shape = obs.shape[:-1]
        action_dim = self.config.action_dim

        # ---- Euler integration: t=1 (pure noise) -> t=0 (action) ----
        t_current, t_next = self.get_schedule()
        x_t = torch.randn(*batch_shape, action_dim, device=self.device)

        # Store intermediate states for denoising MDP
        x_t_path = [x_t]

        for i in range(self.config.flow_steps):
            tc = t_current[i].unsqueeze(-1)  # scalar -> (1,)
            tn = t_next[i]
            dt = tn - t_current[i]

            t_embed = self.embed_timestep(
                tc.expand(*batch_shape, 1)
            )  # (*, embed_dim)

            velocity = self.flow_net(obs_norm, x_t, t_embed)

            noise = torch.randn_like(x_t) if self.config.sde_sigma > 0 else torch.zeros_like(x_t)
            x_t = x_t + dt * velocity + self.config.sde_sigma * noise
            x_t_path.append(x_t)

        x0 = x_t  # final denoised action

        if not deterministic and self.config.feather_std > 0:
            x0 = x0 + torch.randn_like(x0) * self.config.feather_std

        # ---- Build action info ----
        if self.config.loss_mode == "fpo":
            n_s = self.config.n_samples_per_action
            eps = torch.randn(*batch_shape, n_s, action_dim, device=self.device)

            if self.config.discretize_t_for_training:
                idx = torch.randint(0, self.config.flow_steps, (*batch_shape, n_s), device=self.device)
                t = t_current[idx].unsqueeze(-1)  # (*, n_s, 1)
            else:
                t = torch.rand(*batch_shape, n_s, 1, device=self.device)

            initial_cfm_loss = self._compute_cfm_loss(obs_norm, x0, eps, t)  # (*, n_s)
            return x0, FpoActionInfo(loss_eps=eps, loss_t=t, initial_cfm_loss=initial_cfm_loss)

        else:  # denoising_mdp
            # Stack all states: (*, flow_steps+1, action_dim)
            full_path = torch.stack(x_t_path, dim=-2)
            initial_log_ll = self._compute_denoising_log_likelihood(obs_norm, full_path)
            return x0, DenoisingMdpActionInfo(
                full_x_t_path=full_path,
                initial_log_likelihood=initial_log_ll,
            )

    # ------------------------------------------------------------------
    # GAE computation
    # ------------------------------------------------------------------

    @staticmethod
    def compute_gae(
        rewards: Tensor,         # (T, B)
        values: Tensor,          # (T, B)
        bootstrap_value: Tensor, # (B,)
        dones: Tensor,           # (T, B) — 1 if episode terminated
        truncations: Tensor,     # (T, B) — 1 if time-limit truncation
        discounting: float,
        gae_lambda: float,
    ) -> tuple[Tensor, Tensor]:
        """Returns (value_targets, advantages) each of shape (T, B).

        Matches the JAX rollouts.compute_gae logic:
        - discount=0 on real terminal states (so next-value bootstrapping is zeroed out)
        - truncation mask zeroes out TD errors at truncated timesteps
        """
        T, B = rewards.shape
        device = rewards.device

        # discount: 0 at true terminal states (not at truncations)
        discount = (1.0 - dones).float() * discounting
        trunc_mask = 1.0 - truncations  # (T, B)

        # Build extended values: (T+1, B) with bootstrap at the end
        values_ext = torch.cat([values, bootstrap_value.unsqueeze(0)], dim=0)  # (T+1, B)

        # TD deltas, zeroed out for truncated steps
        deltas = (rewards + discount * values_ext[1:] - values) * trunc_mask  # (T, B)
        accum_scale = discount * gae_lambda * trunc_mask  # (T, B)

        # Reverse scan for GAE
        gae = torch.zeros(B, device=device)
        gae_list = []
        for t in reversed(range(T)):
            gae = deltas[t] + accum_scale[t] * gae
            gae_list.append(gae)
        gae_list.reverse()

        vs_minus_v = torch.stack(gae_list, dim=0)  # (T, B)
        value_targets = vs_minus_v + values

        # Recompute advantages using value targets (matches JAX formulation)
        value_targets_ext = torch.cat([value_targets[1:], bootstrap_value.unsqueeze(0)], dim=0)
        advantages = (rewards + discount * value_targets_ext - values) * trunc_mask

        return value_targets, advantages

    # ------------------------------------------------------------------
    # Training update
    # ------------------------------------------------------------------

    def update(
        self,
        obs: Tensor,              # (T, B, obs_dim)
        actions: Tensor,          # (T, B, action_dim)
        action_infos: list[FpoActionInfo | DenoisingMdpActionInfo],
        rewards: Tensor,          # (T, B)
        dones: Tensor,            # (T, B)
        truncations: Tensor,      # (T, B)
        next_obs_last: Tensor,    # (B, obs_dim) — obs after the final step
    ) -> dict[str, float]:
        """Run multiple epochs of FPO updates on a collected batch.

        Args:
            obs, actions, rewards, dones, truncations: collected trajectory data
            action_infos: list of FpoActionInfo (one per timestep)
            next_obs_last: bootstrap observation

        Returns:
            Dictionary of training metrics.
        """
        cfg = self.config
        T, B = rewards.shape
        device = self.device

        # Update running observation stats
        if cfg.normalize_observations:
            self.obs_stats = self.obs_stats.update(obs)

        # Stack action info fields from list-of-structs into struct-of-tensors
        if cfg.loss_mode == "fpo":
            assert all(isinstance(ai, FpoActionInfo) for ai in action_infos)
            ai_eps = torch.stack([ai.loss_eps for ai in action_infos], dim=0)           # (T, B, n_s, a_dim)
            ai_t   = torch.stack([ai.loss_t for ai in action_infos], dim=0)             # (T, B, n_s, 1)
            ai_init_loss = torch.stack([ai.initial_cfm_loss for ai in action_infos], dim=0)  # (T, B, n_s)
        else:
            assert all(isinstance(ai, DenoisingMdpActionInfo) for ai in action_infos)
            ai_path = torch.stack([ai.full_x_t_path for ai in action_infos], dim=0)    # (T, B, flow_steps+1, a_dim)
            ai_init_ll = torch.stack([ai.initial_log_likelihood for ai in action_infos], dim=0)  # (T, B, flow_steps)

        # ---------- compute values & GAE (no grad needed here) ----------
        with torch.no_grad():
            obs_norm = self._normalize_obs(obs)
            values = self.value_net(obs_norm)  # (T, B)

            next_obs_norm = self._normalize_obs(next_obs_last)
            bootstrap_value = self.value_net(next_obs_norm)  # (B,)

            value_targets, advantages = self.compute_gae(
                rewards=rewards * cfg.reward_scaling,
                values=values,
                bootstrap_value=bootstrap_value,
                dones=dones,
                truncations=truncations,
                discounting=cfg.discounting,
                gae_lambda=cfg.gae_lambda,
            )

        # ---------- minibatch updates ----------
        all_metrics: dict[str, list[float]] = {}

        indices = torch.arange(T * B, device=device)

        for _ in range(cfg.num_updates_per_batch):
            perm = indices[torch.randperm(T * B, device=device)]
            mb_size = (T * B) // cfg.num_minibatches

            for mb_idx in range(cfg.num_minibatches):
                mb_sel = perm[mb_idx * mb_size : (mb_idx + 1) * mb_size]
                t_idx = mb_sel // B
                b_idx = mb_sel % B

                mb_obs = obs_norm[t_idx, b_idx]        # (mb, obs_dim)
                mb_act = actions[t_idx, b_idx]         # (mb, action_dim)
                mb_adv = advantages[t_idx, b_idx]      # (mb,)
                mb_vt  = value_targets[t_idx, b_idx]   # (mb,)
                mb_trunc = truncations[t_idx, b_idx]   # (mb,)

                if cfg.normalize_advantage:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                # ---------- policy ratio ----------
                if cfg.loss_mode == "fpo":
                    mb_eps      = ai_eps[t_idx, b_idx]       # (mb, n_s, a_dim)
                    mb_t        = ai_t[t_idx, b_idx]         # (mb, n_s, 1)
                    mb_init_loss = ai_init_loss[t_idx, b_idx] # (mb, n_s)

                    current_cfm_loss = self._compute_cfm_loss(
                        mb_obs, mb_act, mb_eps, mb_t
                    )  # (mb, n_s)

                    if cfg.average_losses_before_exp:
                        rho_s = torch.exp(
                            mb_init_loss.mean(dim=-1, keepdim=True)
                            - current_cfm_loss.mean(dim=-1, keepdim=True)
                        )  # (mb, 1)
                    else:
                        rho_s = torch.exp(
                            torch.clamp(mb_init_loss - current_cfm_loss, -3.0, 3.0)
                        )  # (mb, n_s)

                else:  # denoising_mdp
                    mb_path   = ai_path[t_idx, b_idx]        # (mb, flow_steps+1, a_dim)
                    mb_init_ll = ai_init_ll[t_idx, b_idx]    # (mb, flow_steps)

                    current_ll = self._compute_denoising_log_likelihood(mb_obs, mb_path)
                    rho_s = torch.exp(current_ll - mb_init_ll)  # (mb, flow_steps)

                    if cfg.final_steps_only:
                        rho_s = rho_s[..., cfg.flow_steps // 2 :]

                # ---------- clipped surrogate objective ----------
                mb_adv_expanded = mb_adv.unsqueeze(-1)  # (mb, 1)
                surr1 = rho_s * mb_adv_expanded
                surr2 = rho_s.clamp(1.0 - cfg.clipping_epsilon, 1.0 + cfg.clipping_epsilon) * mb_adv_expanded
                policy_loss = -torch.min(surr1, surr2).mean()

                # ---------- value loss (no update on truncated steps) ----------
                value_pred = self.value_net(mb_obs)  # (mb,)
                v_mask = 1.0 - mb_trunc
                v_error = (mb_vt - value_pred) * v_mask
                v_loss = (v_error ** 2).mean() * cfg.value_loss_coeff

                total_loss = policy_loss + v_loss

                self.optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), max_norm=0.5)
                self.optimizer.step()

                # --- metrics ---
                m: dict[str, float] = {
                    "policy_loss": policy_loss.item(),
                    "v_loss": v_loss.item(),
                    "total_loss": total_loss.item(),
                    "rho_s_mean": rho_s.mean().item(),
                    "rho_s_max": rho_s.max().item(),
                    "adv_mean": mb_adv.mean().item(),
                    "adv_std": mb_adv.std().item(),
                    "value_mean": value_pred.mean().item(),
                }
                for k, v in m.items():
                    all_metrics.setdefault(k, []).append(v)

        return {k: sum(v) / len(v) for k, v in all_metrics.items()}