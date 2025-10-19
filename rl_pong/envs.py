from __future__ import annotations

import os
from typing import Optional

import gymnasium as gym
import numpy as np
from PIL import Image

# Importing ale_py triggers registration of Atari environments with Gymnasium.
try:
    import ale_py  # noqa: F401
except ImportError as exc:
    raise ImportError(
        "ale-py is required for Atari environments. Install via `pip install ale-py AutoROM[accept-rom-license]`."
    ) from exc


class PongPreprocess(gym.ObservationWrapper):
    """Convert Pong frames to downsampled grayscale tensors."""

    def __init__(self, env: gym.Env, resize_shape: tuple[int, int] = (84, 84)) -> None:
        super().__init__(env)
        self.resize_shape = resize_shape
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(1, resize_shape[0], resize_shape[1]),
            dtype=np.float32,
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        frame = observation[34:194, :, :]  # crop scoring area
        image = Image.fromarray(frame)
        image = image.convert("L")
        image = image.resize(self.resize_shape, Image.BILINEAR)
        processed = np.asarray(image, dtype=np.float32) / 255.0
        return processed[np.newaxis, ...]


def make_env(
    seed: int,
    record_video_dir: Optional[str] = None,
    env_id: str = "ALE/Pong-v5",
    max_episode_steps: int = 6_000,
    video_frequency: int = 25,
) -> gym.Env:
    """Create a Pong environment with preprocessing and optional video capture."""

    render_mode = "rgb_array" if record_video_dir is not None else None
    env = gym.make(
        env_id,
        frameskip=1,
        repeat_action_probability=0.0,
        render_mode=render_mode,
    )
    env = gym.wrappers.RecordEpisodeStatistics(env)

    if record_video_dir is not None:
        if video_frequency <= 0:
            raise ValueError("video_frequency must be positive.")
        os.makedirs(record_video_dir, exist_ok=True)
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=record_video_dir,
            episode_trigger=lambda episode_id: episode_id % video_frequency == 0,
            name_prefix="reinforce-pong",
            disable_logger=True,
        )

    env = gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)
    env = PongPreprocess(env)

    env.action_space.seed(seed)

    return env
