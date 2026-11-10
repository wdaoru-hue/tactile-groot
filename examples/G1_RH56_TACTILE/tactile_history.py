# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Short tactile history buffer and interpretable temporal features."""

from collections import deque
from typing import Any

import numpy as np


class TactileHistoryBuffer:
    """Maintain independent fixed-length force histories for tactile streams."""

    def __init__(
        self,
        *,
        history_length: int = 10,
        tactile_keys: tuple[str, ...] = ("left_tactile", "right_tactile"),
    ):
        if history_length < 2:
            raise ValueError("history_length must be at least 2")
        self.history_length = history_length
        self.tactile_keys = tactile_keys
        self._history: dict[str, deque[np.ndarray]] = {
            key: deque(maxlen=history_length) for key in tactile_keys
        }
        self.last_validity = {key: False for key in tactile_keys}
        self.last_fault = {key: "not_initialized" for key in tactile_keys}

    def append(self, observation: dict[str, Any]) -> dict[str, bool]:
        """Append valid tactile forces and return per-stream validity."""
        state = observation.get("state", {})
        for key in self.tactile_keys:
            if key not in state:
                raise KeyError(f"Observation is missing state.{key}")
            tactile = np.asarray(state[key], dtype=np.float32)
            if tactile.ndim != 3:
                raise ValueError(f"state.{key} must have shape (B, T, D), got {tactile.shape}")
            if not np.all(np.isfinite(tactile)):
                self.last_validity[key] = False
                self.last_fault[key] = "non_finite"
                continue
            force = np.mean(np.abs(tactile[:, -1]), axis=-1).astype(np.float32)
            history = self._history[key]
            if history and force.shape != history[-1].shape:
                raise ValueError(
                    f"state.{key} batch shape changed from {history[-1].shape} to {force.shape}"
                )
            history.append(force)
            self.last_validity[key] = True
            self.last_fault[key] = "none"
        return dict(self.last_validity)

    def features(self, key: str) -> dict[str, np.ndarray]:
        """Return current, mean, delta, linear slope, and standard deviation."""
        if key not in self._history:
            raise KeyError(f"Unknown tactile history key: {key}")
        if not self._history[key]:
            raise RuntimeError(f"No tactile history available for {key}")

        values = np.stack(self._history[key], axis=0)  # (T, B)
        current = values[-1]
        delta = current - values[-2] if len(values) > 1 else np.zeros_like(current)
        mean = np.mean(values, axis=0)
        std = np.std(values, axis=0)

        if len(values) > 1:
            time = np.arange(len(values), dtype=np.float32)
            centered_time = time - np.mean(time)
            denominator = float(np.sum(centered_time**2))
            slope = np.sum(centered_time[:, None] * (values - mean), axis=0) / denominator
        else:
            slope = np.zeros_like(current)

        return {
            "current_force": current.astype(np.float32),
            "mean_force": mean.astype(np.float32),
            "force_delta": delta.astype(np.float32),
            "force_slope": slope.astype(np.float32),
            "force_std": std.astype(np.float32),
            "history_size": np.full(current.shape, len(values), dtype=np.float32),
        }

    def reset(self) -> None:
        for history in self._history.values():
            history.clear()
        self.last_validity = {key: False for key in self.tactile_keys}
        self.last_fault = {key: "not_initialized" for key in self.tactile_keys}
