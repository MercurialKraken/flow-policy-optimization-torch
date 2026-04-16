"""Visualize trained FPO and/or SB3 PPO agents on Pendulum-v1.

Usage (after running test_fpo_vs_sb3.py):
    python visualize.py                         # runs both FPO and SB3 PPO
    python visualize.py --agent fpo             # FPO only
    python visualize.py --agent ppo             # SB3 PPO only
    python visualize.py --fpo-ckpt my.pt        # custom FPO checkpoint path
    python visualize.py --ppo-ckpt my.zip       # custom SB3 checkpoint path
    python visualize.py --episodes 5            # run 5 episodes each
    python visualize.py --no-render             # headless, just print rewards
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from flow_policy_torch import FpoAgent
from flow_policy_torch.math_utils import RunningStats


def load_agent(ckpt_path: str, device: torch.device) -> tuple[FpoAgent, float]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    action_scale: float = ckpt.get("action_scale", 1.0)

    agent = FpoAgent(cfg, device=device)
    agent.flow_net.load_state_dict(ckpt["flow_net"])
    agent.value_net.load_state_dict(ckpt["value_net"])

    # Restore running obs stats
    agent.obs_stats = RunningStats(
        count=ckpt["obs_stats_count"],
        mean=ckpt["obs_stats_mean"].to(device),
        var_sum=ckpt["obs_stats_std"].to(device) ** 2 * max(ckpt["obs_stats_count"] - 1, 1),
        std=ckpt["obs_stats_std"].to(device),
    )
    agent.eval()
    return agent, action_scale


def run_episode(
    agent: FpoAgent,
    env: gym.Env,
    action_scale: float,
    device: torch.device,
    render: bool = True,
) -> float:
    obs_np, _ = env.reset()
    obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)  # (1, obs_dim)
    total_reward = 0.0
    done = False

    while not done:
        action, _ = agent.sample_action(obs, deterministic=True)
        action_np = np.tanh(action.cpu().numpy().squeeze(0)) * action_scale

        obs_np, reward, terminated, truncated, _ = env.step(action_np)
        total_reward += float(reward)
        done = terminated or truncated

        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device).unsqueeze(0)

        if render:
            env.render()

    return total_reward


def run_sb3_episode(model, env: gym.Env, render: bool = True) -> float:
    obs_np, _ = env.reset()
    total_reward = 0.0
    done = False
    while not done:
        action, _ = model.predict(obs_np, deterministic=True)
        obs_np, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)
        done = terminated or truncated
        if render:
            env.render()
    return total_reward


def run_fpo(ckpt_path: str, episodes: int, render: bool) -> list[float]:
    device = torch.device("cpu")
    agent, action_scale = load_agent(ckpt_path, device)
    print(f"\n[FPO] Loaded: {ckpt_path}  action_scale={action_scale}")

    render_mode = "human" if render else None
    env = gym.make("Pendulum-v1", render_mode=render_mode)
    rewards = []
    for ep in range(episodes):
        r = run_episode(agent, env, action_scale, device, render=render)
        rewards.append(r)
        print(f"  Episode {ep + 1}: {r:.1f}")
    env.close()
    print(f"  Mean: {np.mean(rewards):.1f}")
    return rewards


def run_ppo(ckpt_path: str, episodes: int, render: bool) -> list[float]:
    try:
        from stable_baselines3 import PPO
    except ImportError:
        print("stable-baselines3 not installed — skipping SB3 PPO visualization")
        return []

    ckpt_path = ckpt_path if ckpt_path.endswith(".zip") else ckpt_path + ".zip"
    if not Path(ckpt_path).exists():
        # SB3 saves without extension internally, try both
        alt = ckpt_path.replace(".zip", "")
        if not Path(alt).exists() and not Path(ckpt_path).exists():
            print(f"[SB3 PPO] Checkpoint not found: {ckpt_path}")
            return []

    model = PPO.load(ckpt_path)
    print(f"\n[SB3 PPO] Loaded: {ckpt_path}")

    render_mode = "human" if render else None
    env = gym.make("Pendulum-v1", render_mode=render_mode)
    rewards = []
    for ep in range(episodes):
        r = run_sb3_episode(model, env, render=render)
        rewards.append(r)
        print(f"  Episode {ep + 1}: {r:.1f}")
    env.close()
    print(f"  Mean: {np.mean(rewards):.1f}")
    return rewards


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=["fpo", "ppo", "both"], default="both",
                        help="Which agent to visualize (default: both)")
    parser.add_argument("--fpo-ckpt", default="fpo_pendulum.pt")
    parser.add_argument("--ppo-ckpt", default="sb3_ppo_pendulum")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()

    render = not args.no_render
    run_fpo_flag = args.agent in ("fpo", "both")
    run_ppo_flag = args.agent in ("ppo", "both")

    fpo_rewards: list[float] = []
    ppo_rewards: list[float] = []

    if run_fpo_flag:
        if not Path(args.fpo_ckpt).exists():
            print(f"FPO checkpoint not found: {args.fpo_ckpt} — run test_fpo_vs_sb3.py first")
        else:
            fpo_rewards = run_fpo(args.fpo_ckpt, args.episodes, render)

    if run_ppo_flag:
        ppo_rewards = run_ppo(args.ppo_ckpt, args.episodes, render)

    # Summary
    print("\n" + "=" * 45)
    print("  VISUALIZATION SUMMARY")
    print("=" * 45)
    if fpo_rewards:
        print(f"  FPO      mean={np.mean(fpo_rewards):>8.1f}  best={max(fpo_rewards):.1f}")
    if ppo_rewards:
        print(f"  SB3 PPO  mean={np.mean(ppo_rewards):>8.1f}  best={max(ppo_rewards):.1f}")
    print("  (Near-optimal: ~-200 | Random: ~-1400)")
    print("=" * 45)


if __name__ == "__main__":
    main()
