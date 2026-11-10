# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NPZ replay adapter for the G1 + RH56DFTP tactile example."""

from pathlib import Path
from typing import Any

import numpy as np
from schema import LANGUAGE_KEY, STATE_DIMS, VIDEO_KEY, validate_observation_schema


class NpzReplayAdapter:
    """Read a time-indexed NPZ replay and emit standard policy observations.

    Expected NPZ arrays:
    - ``ego_view``: uint8, shape ``(T, H, W, 3)``
    - every key in ``STATE_DIMS``: float32, shape ``(T, D)``

    The adapter converts each timestep to the policy schema:
    - video arrays become ``(1, 1, H, W, 3)``
    - state arrays become ``(1, 1, D)``
    - language becomes ``[[instruction]]``
    """

    def __init__(self, path: str | Path, *, language_instruction: str):
        self.path = Path(path)
        self.language_instruction = language_instruction
        self.data = np.load(self.path, allow_pickle=False)
        self._length = self._validate_replay()

    def _validate_replay(self) -> int:
        if VIDEO_KEY not in self.data:
            raise KeyError(f"Replay is missing '{VIDEO_KEY}'")

        video = self.data[VIDEO_KEY]
        if video.dtype != np.uint8 or video.ndim != 4 or video.shape[-1] != 3:
            raise ValueError(
                f"{VIDEO_KEY} must be uint8 with shape (T, H, W, 3), got {video.shape}"
            )

        length = video.shape[0]
        for key, dim in STATE_DIMS.items():
            if key not in self.data:
                raise KeyError(f"Replay is missing '{key}'")
            value = self.data[key]
            if value.ndim != 2 or value.shape != (length, dim):
                raise ValueError(f"{key} must have shape ({length}, {dim}), got {value.shape}")
        return length

    def __len__(self) -> int:
        return self._length

    def get_observation(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= self._length:
            raise IndexError(f"Replay index {index} out of range for length {self._length}")

        observation = {
            "video": {
                VIDEO_KEY: self.data[VIDEO_KEY][index][None, None].astype(np.uint8, copy=False),
            },
            "state": {
                key: self.data[key][index][None, None].astype(np.float32, copy=False)
                for key in STATE_DIMS
            },
            "language": {
                LANGUAGE_KEY: [[self.language_instruction]],
            },
        }
        validate_observation_schema(observation)
        return observation


def create_demo_replay(
    path: str | Path,
    *,
    steps: int = 80,
    image_height: int = 128,
    image_width: int = 128,
    max_force: float = 1.0,
) -> Path:
    """Create a tiny synthetic replay for exercising the pipeline without hardware."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    phase = np.linspace(0.0, 1.0, steps, dtype=np.float32)
    data: dict[str, np.ndarray] = {}
    video = np.zeros((steps, image_height, image_width, 3), dtype=np.uint8)
    video[..., 0] = np.linspace(10, 180, steps, dtype=np.uint8)[:, None, None]
    video[..., 1] = 48
    video[..., 2] = 96
    data[VIDEO_KEY] = video

    for key, dim in STATE_DIMS.items():
        data[key] = np.zeros((steps, dim), dtype=np.float32)

    left_force = max_force * phase
    right_force = max_force * (0.5 + 0.5 * np.sin(2 * np.pi * phase))
    data["left_tactile"] = np.repeat(left_force[:, None], STATE_DIMS["left_tactile"], axis=1)
    data["right_tactile"] = np.repeat(
        np.clip(right_force, 0.0, max_force)[:, None],
        STATE_DIMS["right_tactile"],
        axis=1,
    )

    np.savez_compressed(path, **data)
    return path
