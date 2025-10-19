from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from rl_pong import PolicyNetwork, make_env
from rl_pong.visualize import video_to_gif


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render a trained policy and optionally export a GIF.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the trained policy checkpoint (.pt).")
    parser.add_argument("--video-dir", type=Path, required=True, help="Directory where mp4 videos will be stored.")
    parser.add_argument("--episodes", type=int, default=3, help="Number of evaluation episodes to record.")
    parser.add_argument("--seed", type=int, default=123, help="Random seed for evaluation.")
    parser.add_argument("--device", type=str, default=None, help="Device to run inference on (cpu or cuda).")
    parser.add_argument("--gif-output", type=Path, default=None, help="Optional GIF destination.")
    parser.add_argument("--gif-stride", type=int, default=2, help="Keep every Nth frame when exporting GIF.")
    parser.add_argument("--gif-fps", type=int, default=30, help="Target GIF frames per second.")
    return parser.parse_args()


def load_policy(env, checkpoint_path: Path, device: torch.device) -> PolicyNetwork:
    obs_shape = env.observation_space.shape
    num_actions = env.action_space.n
    policy = PolicyNetwork(input_shape=obs_shape, num_actions=num_actions).to(device)
    state = torch.load(checkpoint_path, map_location=device)
    policy.load_state_dict(state)
    policy.eval()
    return policy


def select_action(policy: PolicyNetwork, obs: np.ndarray, device: torch.device) -> int:
    with torch.no_grad():
        obs_tensor = torch.from_numpy(np.expand_dims(obs, axis=0)).to(device=device, dtype=torch.float32)
        logits = policy(obs_tensor)
        action = torch.argmax(logits, dim=-1)
    return int(action.item())


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    env = make_env(
        seed=args.seed,
        record_video_dir=str(args.video_dir),
        max_episode_steps=6_000,
        video_frequency=1,
    )

    policy = load_policy(env, args.checkpoint, device=device)

    rewards = []
    for episode in range(1, args.episodes + 1):
        obs, _ = env.reset(seed=args.seed + episode)
        done = False
        total_reward = 0.0

        while not done:
            action = select_action(policy, obs, device)
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            done = terminated or truncated

        rewards.append(total_reward)
        print(f"Episode {episode}: reward={total_reward:.1f}")

    env.close()

    if args.gif_output:
        video_files = sorted(Path(args.video_dir).glob("*.mp4"))
        if not video_files:
            raise FileNotFoundError("No video files found to convert into GIF.")
        latest_video = video_files[-1]
        video_to_gif(
            latest_video,
            args.gif_output,
            every_n_frames=max(args.gif_stride, 1),
            fps=args.gif_fps,
        )
        print(f"Exported GIF to {args.gif_output}")

    mean_reward = np.mean(rewards) if rewards else float("nan")
    print(f"Average reward across {len(rewards)} episodes: {mean_reward:.2f}")


if __name__ == "__main__":
    main()
