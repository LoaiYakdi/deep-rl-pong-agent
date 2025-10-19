from __future__ import annotations

import argparse
import os
import random
import shutil
from datetime import datetime
from typing import Dict, Tuple

import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from rl_pong import MetricLogger, PolicyNetwork, ReinforceAgent, TrainingConfig, make_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a REINFORCE agent on Pong.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--log-dir", type=str, default="runs", help="Base logging directory.")
    parser.add_argument("--run-name", type=str, default=None, help="Optional run name.")
    parser.add_argument("--total-episodes", type=int, default=None, help="Override episode count.")
    parser.add_argument("--device", type=str, default=None, help="Override device selection (cpu or cuda).")
    parser.add_argument("--record-video", action="store_true", help="Enable periodic episode video capture.")
    return parser.parse_args()


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_run_dirs(base_dir: str, run_name: str) -> Tuple[str, str, str]:
    run_dir = os.path.join(base_dir, run_name)
    tensorboard_dir = os.path.join(run_dir, "tensorboard")
    artifact_dir = os.path.join(run_dir, "artifacts")
    os.makedirs(tensorboard_dir, exist_ok=True)
    os.makedirs(artifact_dir, exist_ok=True)
    return run_dir, tensorboard_dir, artifact_dir


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    seed = config.get("seed", 42)
    set_seed(seed)

    total_episodes = args.total_episodes or config.get("total_episodes", 500)
    log_smoothing = config.get("log_smoothing", 0.95)
    save_every = config.get("save_every", 50)
    eval_interval = config.get("eval_interval", 50)
    max_episode_steps = config.get("max_episode_steps", 6000)

    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = args.device or config.get("device", default_device)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or f"reinforce-pong-{timestamp}"
    run_dir, tensorboard_dir, artifact_dir = build_run_dirs(args.log_dir, run_name)

    # Persist a snapshot of the configuration
    shutil.copy(args.config, os.path.join(run_dir, "config.yaml"))

    training_cfg = TrainingConfig(
        gamma=config.get("gamma", 0.99),
        learning_rate=config.get("learning_rate", 1.5e-4),
        entropy_coef=config.get("entropy_coef", 1e-3),
        normalize_returns=config.get("normalize_returns", True),
        gradient_clip=config.get("gradient_clip", 5.0),
        device=device,
    )

    record_dir = os.path.join(run_dir, "videos") if args.record_video else None
    env = make_env(seed=seed, record_video_dir=record_dir, max_episode_steps=max_episode_steps)

    obs_space = env.observation_space
    act_space = env.action_space

    if len(obs_space.shape) != 3:
        raise RuntimeError(f"Expected 3D observation space, got {obs_space.shape}")

    policy = PolicyNetwork(input_shape=obs_space.shape, num_actions=act_space.n)
    agent = ReinforceAgent(policy=policy, config=training_cfg)

    writer = SummaryWriter(tensorboard_dir)
    metric_logger = MetricLogger(log_dir=artifact_dir, smoothing=log_smoothing)

    global_step = 0
    best_reward = float("-inf")
    episode_rewards: list[float] = []

    progress = tqdm(range(1, total_episodes + 1), desc="Training", ncols=100)

    try:
        for episode in progress:
            obs, _ = env.reset(seed=seed + episode)
            agent.reset_episode()

            done = False
            episode_reward = 0.0
            episode_length = 0

            while not done:
                obs_tensor = torch.from_numpy(np.expand_dims(obs, axis=0))
                action, log_prob, entropy = agent.select_action(obs_tensor)
                next_obs, reward, terminated, truncated, _ = env.step(action)

                agent.store_outcome(log_prob, entropy, float(reward))
                episode_reward += float(reward)
                episode_length += 1
                global_step += 1

                obs = next_obs
                done = terminated or truncated

            update_metrics = agent.finish_episode()
            update_metrics.update(
                {
                    "episode_reward": episode_reward,
                    "episode_length": float(episode_length),
                    "learning_rate": training_cfg.learning_rate,
                }
            )

            episode_rewards.append(episode_reward)
            smoothed = metric_logger.log(episode, update_metrics)

            for key, value in update_metrics.items():
                writer.add_scalar(f"raw/{key}", value, episode)
            for key, value in smoothed.items():
                writer.add_scalar(f"smoothed/{key}", value, episode)

            avg_reward = np.mean(episode_rewards[-10:])
            progress.set_postfix({"reward": episode_reward, "avg_reward": f"{avg_reward:.1f}"})

            if episode_reward > best_reward:
                best_reward = episode_reward
                checkpoint_path = os.path.join(artifact_dir, "best_policy.pt")
                agent.save(checkpoint_path)

            if episode % save_every == 0:
                latest_path = os.path.join(artifact_dir, f"policy_ep{episode}.pt")
                agent.save(latest_path)

            if eval_interval and episode % eval_interval == 0:
                writer.add_scalar("diagnostics/best_reward", best_reward, episode)

    except KeyboardInterrupt:
        print("Training interrupted by user.")
    finally:
        env.close()
        writer.close()
        metric_logger.close()


if __name__ == "__main__":
    main()
