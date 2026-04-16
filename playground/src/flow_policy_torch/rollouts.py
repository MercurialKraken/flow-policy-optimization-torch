"""Gym-compatible rollout helpers for FPO.

Collects transitions from a vectorized (or single) gymnasium environment
and feeds them to FpoAgent.update().
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .fpo import FpoActionInfo, DenoisingMdpActionInfo, FpoAgent


@dataclass
class RolloutBatch:
    """All data collected over one rollout horizon."""
    obs: Tensor                     # (T, B, obs_dim)
    actions: Tensor                 # (T, B, action_dim)
    action_infos: list              # length T — list of (B-stacked) FpoActionInfo
    rewards: Tensor                 # (T, B)
    dones: Tensor                   # (T, B)
    truncations: Tensor             # (T, B)
    next_obs_last: Tensor           # (B, obs_dim) — obs after the final timestep


def collect_rollouts(
    agent: FpoAgent,
    envs: Any,                      # gymnasium.Env or gymnasium.vector.VectorEnv
    current_obs: Tensor,            # (B, obs_dim)
    n_steps: int,
    device: torch.device,
    action_scale: float = 1.0,      # multiply tanh(action) by this — set to env action_high
) -> tuple[RolloutBatch, Tensor]:
    """Collect `n_steps` transitions from `envs`.

    Args:
        agent:       FPO agent (used only for sample_action, no grad)
        envs:        Gymnasium (vector) environment
        current_obs: Starting observation tensor (B, obs_dim)
        n_steps:     Rollout horizon (= config.unroll_length)
        device:      Torch device

    Returns:
        batch:       RolloutBatch with all transitions
        next_obs:    (B, obs_dim) — final observation for bootstrap
    """
    obs_list: list[Tensor] = []
    act_list: list[Tensor] = []
    info_list: list[Any] = []
    rew_list: list[Tensor] = []
    done_list: list[Tensor] = []
    trunc_list: list[Tensor] = []

    obs = current_obs
    B = obs.shape[0]          # number of parallel envs
    obs_dim = obs.shape[-1]

    for _ in range(n_steps):
        action, action_info = agent.sample_action(obs, deterministic=False)

        # Convert to numpy for gym step; action shape is (B, action_dim)
        action_np = action.cpu().numpy()

        # Apply tanh squashing scaled to the env's action range.
        # action_scale=1.0 keeps behaviour identical to JAX for Brax envs (action space [-1,1]).
        # For envs like Pendulum-v1 (action space [-2,2]) pass action_scale=2.0.
        action_env = np.tanh(action_np) * action_scale

        # Non-vectorized single env expects (action_dim,), not (1, action_dim)
        if B == 1:
            action_env = action_env.squeeze(0)

        result = envs.step(action_env)

        # Handle both gym (5-tuple) and older gym (4-tuple) interfaces
        if len(result) == 5:
            next_obs_np, reward_np, terminated_np, truncated_np, _ = result
            done_np = terminated_np
            trunc_np = truncated_np
        else:
            next_obs_np, reward_np, done_np, info = result
            trunc_np = np.array([i.get("TimeLimit.truncated", False) for i in (info if isinstance(info, list) else [info])])

        # Normalise shapes to (B, obs_dim) / (B,) regardless of env type
        next_obs = torch.as_tensor(np.array(next_obs_np), dtype=torch.float32, device=device)
        if next_obs.ndim == 1:
            next_obs = next_obs.unsqueeze(0)          # (obs_dim,) -> (1, obs_dim)
        next_obs = next_obs.reshape(B, obs_dim)

        reward = torch.as_tensor(np.array(reward_np, dtype=np.float32), device=device).reshape(B)
        done   = torch.as_tensor(np.array(done_np,   dtype=np.float32), device=device).reshape(B)
        trunc  = torch.as_tensor(np.array(trunc_np,  dtype=np.float32), device=device).reshape(B)

        obs_list.append(obs)
        act_list.append(action)
        info_list.append(action_info)
        rew_list.append(reward)
        done_list.append(done)
        trunc_list.append(trunc)

        # For non-vectorized envs gymnasium does NOT auto-reset — we must do it.
        # For vectorized envs this is handled internally, so skip.
        if B == 1 and (bool(done.item()) or bool(trunc.item())):
            reset_np, _ = envs.reset()
            next_obs = torch.as_tensor(
                np.array(reset_np, dtype=np.float32), device=device
            ).reshape(1, obs_dim)

        obs = next_obs

    batch = RolloutBatch(
        obs=torch.stack(obs_list, dim=0),
        actions=torch.stack(act_list, dim=0),
        action_infos=info_list,
        rewards=torch.stack(rew_list, dim=0),
        dones=torch.stack(done_list, dim=0),
        truncations=torch.stack(trunc_list, dim=0),
        next_obs_last=obs,  # last obs after n_steps
    )
    return batch, obs


def train_fpo(
    agent: FpoAgent,
    envs: Any,
    total_timesteps: int,
    log_interval: int = 2000,
    seed: int = 0,
    action_scale: float = 1.0,
) -> list[dict]:
    """Full training loop.

    Args:
        agent:           FpoAgent instance (already constructed)
        envs:            Gymnasium (vector) environment — must be already seeded / reset
        total_timesteps: Total env interactions
        log_interval:    Print summary every this many timesteps
        seed:            Random seed for initial reset

    Returns:
        history: list of dicts, one per rollout, with 'timestep' and training metrics
    """
    device = agent.device
    cfg = agent.config

    # Initial reset
    obs_np, _ = envs.reset(seed=seed)
    obs = torch.as_tensor(np.array(obs_np), dtype=torch.float32, device=device)
    if obs.ndim == 1:
        obs = obs.unsqueeze(0)  # (1, obs_dim) for single env

    history: list[dict] = []
    timestep = 0
    episode_rewards: list[float] = []
    current_episode_reward = np.zeros(obs.shape[0])

    while timestep < total_timesteps:
        batch, obs = collect_rollouts(agent, envs, obs, cfg.unroll_length, device, action_scale=action_scale)

        # Track episode rewards for logging
        for t in range(cfg.unroll_length):
            r = batch.rewards[t].cpu().numpy()
            current_episode_reward += r
            d = batch.dones[t].cpu().numpy().astype(bool)
            tr = batch.truncations[t].cpu().numpy().astype(bool)
            done_or_trunc = d | tr
            for i, finished in enumerate(done_or_trunc):
                if finished:
                    episode_rewards.append(current_episode_reward[i])
                    current_episode_reward[i] = 0.0

        metrics = agent.update(
            obs=batch.obs,
            actions=batch.actions,
            action_infos=batch.action_infos,
            rewards=batch.rewards,
            dones=batch.dones,
            truncations=batch.truncations,
            next_obs_last=batch.next_obs_last,
        )

        timestep += cfg.unroll_length * obs.shape[0]

        entry = {"timestep": timestep, **metrics}
        if episode_rewards:
            entry["ep_reward_mean"] = float(np.mean(episode_rewards[-20:]))
            entry["ep_reward_last"] = float(episode_rewards[-1])
        history.append(entry)

        if timestep % log_interval < cfg.unroll_length * obs.shape[0]:
            ep_str = (
                f"  ep_rew={entry.get('ep_reward_mean', float('nan')):.1f}"
                if episode_rewards
                else ""
            )
            print(
                f"[FPO] step={timestep:>8d}  "
                f"pol={metrics.get('policy_loss', 0):.4f}  "
                f"val={metrics.get('v_loss', 0):.4f}"
                f"{ep_str}"
            )

    return history