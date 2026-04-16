"""Comparison test: FPO (PyTorch) vs SB3 PPO on Pendulum-v1.

Both algorithms are trained for the same number of environment steps.
A plot is saved to fpo_vs_sb3_pendulum.png.

Usage:
    python test_fpo_vs_sb3.py [--timesteps 200000] [--seed 0]

Pendulum-v1 reference scores:
  - Random policy: ~-1400
  - Well-tuned PPO: ~-200 to -150 (near-optimal)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

# Make sure the package is importable when running this file directly
sys.path.insert(0, str(Path(__file__).parent.parent))

from flow_policy_torch import FpoAgent, FpoConfig
from flow_policy_torch.rollouts import train_fpo


# ---------------------------------------------------------------------------
# SB3 PPO training helper
# ---------------------------------------------------------------------------

def train_sb3_ppo(
    total_timesteps: int,
    seed: int,
    log_interval: int = 1,
) -> list[dict]:
    """Train SB3 PPO on Pendulum-v1 and return a list of episode reward dicts."""
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
    except ImportError:
        raise ImportError(
            "stable-baselines3 is required for this comparison. "
            "Install with: pip install stable-baselines3"
        )

    history: list[dict] = []

    class LogCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self._ep_rewards: list[float] = []

        def _on_step(self) -> bool:
            for info in self.locals.get("infos", []):
                if "episode" in info:
                    self._ep_rewards.append(info["episode"]["r"])
                    history.append({
                        "timestep": self.num_timesteps,
                        "ep_reward_mean": float(np.mean(self._ep_rewards[-20:])),
                        "ep_reward_last": float(self._ep_rewards[-1]),
                    })
            return True

    env = gym.make("Pendulum-v1")
    model = PPO(
        "MlpPolicy",
        env,
        verbose=0,
        seed=seed,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        tensorboard_log=None,
    )

    cb = LogCallback()
    t0 = time.time()
    model.learn(total_timesteps=total_timesteps, callback=cb, progress_bar=False)
    elapsed = time.time() - t0
    print(f"[SB3 PPO] Done in {elapsed:.1f}s  "
          f"final_ep_rew={history[-1]['ep_reward_mean'] if history else float('nan'):.1f}")
    model.save("sb3_ppo_pendulum")
    print("[SB3 PPO] Checkpoint saved to sb3_ppo_pendulum.zip")
    env.close()
    return history


# ---------------------------------------------------------------------------
# FPO training helper
# ---------------------------------------------------------------------------

def train_fpo_pendulum(
    total_timesteps: int,
    seed: int,
) -> list[dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[FPO] Using device: {device}")

    env = gym.make("Pendulum-v1")
    obs_dim = env.observation_space.shape[0]     # 3
    action_dim = env.action_space.shape[0]       # 1

    # action_high: used to scale tanh(action) to the env's actual range.
    # Pendulum action space is [-2, 2], so tanh output needs to be multiplied by 2.
    action_high = float(env.action_space.high[0])  # 2.0 for Pendulum-v1

    cfg = FpoConfig(
        obs_dim=obs_dim,
        action_dim=action_dim,
        flow_steps=10,
        output_mode="u_but_supervise_as_eps",
        timestep_embed_dim=8,
        n_samples_per_action=8,
        average_losses_before_exp=True,
        discretize_t_for_training=True,
        feather_std=0.0,
        policy_mlp_output_scale=0.25,
        loss_mode="fpo",
        sde_sigma=0.0,
        # Wider clip than the paper's humanoid value — Pendulum is simple so more
        # aggressive updates are fine and needed for fast convergence.
        clipping_epsilon=0.2,
        batch_size=256,
        discounting=0.99,
        learning_rate=3e-4,
        normalize_observations=True,
        num_envs=1,
        num_minibatches=8,
        # Fewer passes per rollout prevents over-fitting small batches and keeps
        # the importance-weight ratio rho_s from drifting too far from 1.
        num_updates_per_batch=4,
        # Pendulum rewards are in [-16, 0]/step; scaling by 0.1 keeps value
        # targets in a comfortable [-10, 0] range without numerical issues.
        reward_scaling=0.1,
        unroll_length=2048,
        gae_lambda=0.95,
        normalize_advantage=True,
        value_loss_coeff=0.5,
        policy_hidden_dims=(64, 64, 64, 64),
        value_hidden_dims=(256, 256, 256),
    )

    agent = FpoAgent(cfg, device=device)

    t0 = time.time()
    history = train_fpo(
        agent=agent,
        envs=env,
        total_timesteps=total_timesteps,
        log_interval=5000,
        seed=seed,
        action_scale=action_high,
    )
    elapsed = time.time() - t0
    ep_rewards = [h["ep_reward_mean"] for h in history if "ep_reward_mean" in h]
    final_rew = ep_rewards[-1] if ep_rewards else float("nan")
    print(f"[FPO] Done in {elapsed:.1f}s  final_ep_rew={final_rew:.1f}")

    # Save checkpoint so visualize.py can load it later
    ckpt = {
        "flow_net": agent.flow_net.state_dict(),
        "value_net": agent.value_net.state_dict(),
        "obs_stats_mean": agent.obs_stats.mean,
        "obs_stats_std": agent.obs_stats.std,
        "obs_stats_count": agent.obs_stats.count,
        "config": cfg,
        "action_scale": action_high,
    }
    torch.save(ckpt, "fpo_pendulum.pt")
    print("[FPO] Checkpoint saved to fpo_pendulum.pt")

    env.close()
    return history


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def smooth(values: list[float], window: int = 5) -> list[float]:
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return list(np.convolve(values, kernel, mode="valid"))


def plot_comparison(
    fpo_history: list[dict],
    sb3_history: list[dict],
    save_path: str = "fpo_vs_sb3_pendulum.png",
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping plot. pip install matplotlib")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("FPO vs SB3 PPO — Pendulum-v1", fontsize=14, fontweight="bold")

    # ---- Episode rewards ----
    ax = axes[0]

    fpo_steps = [h["timestep"] for h in fpo_history if "ep_reward_mean" in h]
    fpo_rews  = [h["ep_reward_mean"] for h in fpo_history if "ep_reward_mean" in h]

    sb3_steps = [h["timestep"] for h in sb3_history if "ep_reward_mean" in h]
    sb3_rews  = [h["ep_reward_mean"] for h in sb3_history if "ep_reward_mean" in h]

    if fpo_rews:
        ax.plot(fpo_steps, fpo_rews, alpha=0.3, color="tab:blue")
        if len(fpo_rews) >= 5:
            sm = smooth(fpo_rews)
            ax.plot(fpo_steps[len(fpo_steps) - len(sm):], sm, color="tab:blue", label="FPO", linewidth=2)
        else:
            ax.plot(fpo_steps, fpo_rews, color="tab:blue", label="FPO", linewidth=2)

    if sb3_rews:
        ax.plot(sb3_steps, sb3_rews, alpha=0.3, color="tab:orange")
        if len(sb3_rews) >= 5:
            sm = smooth(sb3_rews)
            ax.plot(sb3_steps[len(sb3_steps) - len(sm):], sm, color="tab:orange", label="SB3 PPO", linewidth=2)
        else:
            ax.plot(sb3_steps, sb3_rews, color="tab:orange", label="SB3 PPO", linewidth=2)

    ax.axhline(-200, color="gray", linestyle="--", alpha=0.5, label="near-optimal (~-200)")
    ax.set_xlabel("Environment Steps")
    ax.set_ylabel("Episode Reward (mean of last 20)")
    ax.set_title("Learning Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ---- FPO-specific training losses ----
    ax2 = axes[1]
    fpo_losses = [(h["timestep"], h["total_loss"]) for h in fpo_history if "total_loss" in h]
    if fpo_losses:
        steps_l, losses_l = zip(*fpo_losses)
        ax2.plot(steps_l, losses_l, color="tab:blue", alpha=0.7, label="FPO total loss")
        ax2.set_xlabel("Environment Steps")
        ax2.set_ylabel("Loss")
        ax2.set_title("FPO Training Loss")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    print(f"[plot] Saved to {save_path}")
    plt.close()


# ---------------------------------------------------------------------------
# Print final summary table
# ---------------------------------------------------------------------------

def print_summary(fpo_history: list[dict], sb3_history: list[dict]) -> None:
    fpo_rews = [h["ep_reward_mean"] for h in fpo_history if "ep_reward_mean" in h]
    sb3_rews = [h["ep_reward_mean"] for h in sb3_history if "ep_reward_mean" in h]

    print("\n" + "=" * 55)
    print("  RESULTS SUMMARY — Pendulum-v1")
    print("=" * 55)
    print(f"  {'Algorithm':<15} {'Final ep_rew':>15} {'Peak ep_rew':>15}")
    print("-" * 55)
    for name, rews in [("FPO (torch)", fpo_rews), ("SB3 PPO", sb3_rews)]:
        if rews:
            final = rews[-1]
            peak  = max(rews)
        else:
            final = peak = float("nan")
        print(f"  {name:<15} {final:>15.1f} {peak:>15.1f}")
    print("=" * 55)
    print("  Near-optimal PPO on Pendulum-v1: ~-200 to -150")
    print("  Random policy baseline:          ~-1400")
    print("=" * 55 + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="FPO vs SB3 PPO on Pendulum-v1")
    parser.add_argument("--timesteps", type=int, default=200_000,
                        help="Total env steps for both algorithms (default: 200000)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-sb3", action="store_true",
                        help="Skip SB3 PPO (useful if stable-baselines3 not installed)")
    parser.add_argument("--out", type=str, default="fpo_vs_sb3_pendulum.png")
    args = parser.parse_args()

    print(f"\nTraining both algorithms for {args.timesteps:,} steps on Pendulum-v1\n")

    print("━" * 55)
    print("  Training FPO (PyTorch)")
    print("━" * 55)
    fpo_history = train_fpo_pendulum(args.timesteps, args.seed)

    sb3_history: list[dict] = []
    if not args.skip_sb3:
        print("\n" + "━" * 55)
        print("  Training SB3 PPO")
        print("━" * 55)
        sb3_history = train_sb3_ppo(args.timesteps, args.seed)

    print_summary(fpo_history, sb3_history)
    plot_comparison(fpo_history, sb3_history, save_path=args.out)


if __name__ == "__main__":
    main()