from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import imageio.v3 as iio
import matplotlib.pyplot as plt


def load_metrics(csv_path: str | Path) -> Dict[str, List[float]]:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        values: Dict[str, List[float]] = {field: [] for field in reader.fieldnames or []}
        for row in reader:
            for field, value in row.items():
                if not field:
                    continue
                values[field].append(float(value))
    return values


def plot_training_curves(
    csv_path: str | Path,
    output_path: str | Path,
    dpi: int = 200,
) -> None:
    """Generate a static plot summarising training dynamics."""

    metrics = load_metrics(csv_path)
    episodes = metrics.get("episode")
    if not episodes:
        raise ValueError("No episode data found in metrics file.")

    figure, axes = plt.subplots(3, 1, figsize=(8, 10), sharex=True)

    axes[0].plot(episodes, metrics.get("episode_reward", []), label="Episode Reward", color="#1f77b4")
    axes[0].set_ylabel("Reward")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    if "running_return" in metrics:
        axes[0].plot(
            episodes,
            metrics["running_return"],
            label="Running Return",
            color="#ff7f0e",
            alpha=0.8,
        )
    axes[0].legend()

    axes[1].plot(episodes, metrics.get("total_loss", []), label="Total Loss", color="#9467bd")
    axes[1].plot(episodes, metrics.get("policy_loss", []), label="Policy Loss", color="#2ca02c", alpha=0.7)
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    axes[2].plot(episodes, metrics.get("entropy", []), label="Policy Entropy", color="#d62728")
    axes[2].set_ylabel("Entropy")
    axes[2].set_xlabel("Episode")
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].legend()

    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi)
    plt.close(figure)


def video_to_gif(
    video_path: str | Path,
    output_path: str | Path,
    every_n_frames: int = 2,
    fps: int = 30,
) -> None:
    """Convert a recorded mp4 video into a lightweight GIF."""

    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    reader = iio.imiter(video_path, plugin="pyav")
    frames = []
    for idx, frame in enumerate(reader):
        if idx % every_n_frames == 0:
            frames.append(frame)

    if not frames:
        raise ValueError("No frames extracted from video.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = max(int(1000 / fps), 1)
    iio.imwrite(output_path, frames, plugin="pillow", duration=duration_ms, loop=0)
