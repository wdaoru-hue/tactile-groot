# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observation and action schema for the G1 + RH56DFTP tactile example."""

from typing import Any

import numpy as np


ACTION_HORIZON = 40
VIDEO_KEY = "ego_view"
LANGUAGE_KEY = "annotation.human.task_description"

STATE_DIMS = {
    "left_wrist_eef_9d": 9,
    "right_wrist_eef_9d": 9,
    "left_arm": 7,
    "right_arm": 7,
    "left_hand_joints": 6,
    "right_hand_joints": 6,
    "left_tactile": 16,
    "right_tactile": 16,
    "waist": 3,
}

ACTION_DIMS = {
    "left_wrist_eef_9d": 9,
    "right_wrist_eef_9d": 9,
    "left_arm": 7,
    "right_arm": 7,
    "left_hand_joints": 6,
    "right_hand_joints": 6,
    "waist": 3,
}

TACTILE_KEYS = ("left_tactile", "right_tactile")
HAND_ACTION_KEYS = ("left_hand_joints", "right_hand_joints")


def make_fake_observation(
    *,
    language_instruction: str,
    left_tactile_force: float = 0.0,
    right_tactile_force: float = 0.0,
    batch_size: int = 1,
    image_height: int = 256,
    image_width: int = 256,
) -> dict[str, Any]:
    """Create one batched observation matching the G1 + RH56DFTP policy schema."""
    state = {
        key: np.zeros((batch_size, 1, dim), dtype=np.float32) for key, dim in STATE_DIMS.items()
    }
    state["left_tactile"] = np.full(
        (batch_size, 1, STATE_DIMS["left_tactile"]),
        left_tactile_force,
        dtype=np.float32,
    )
    state["right_tactile"] = np.full(
        (batch_size, 1, STATE_DIMS["right_tactile"]),
        right_tactile_force,
        dtype=np.float32,
    )

    return {
        "video": {
            VIDEO_KEY: np.zeros((batch_size, 1, image_height, image_width, 3), dtype=np.uint8),
        },
        "state": state,
        "language": {
            LANGUAGE_KEY: [[language_instruction] for _ in range(batch_size)],
        },
    }


def make_zero_action(
    *,
    batch_size: int = 1,
    action_horizon: int = ACTION_HORIZON,
) -> dict[str, np.ndarray]:
    """Create a zero action dict with the G1 + RH56DFTP action schema."""
    return {
        key: np.zeros((batch_size, action_horizon, dim), dtype=np.float32)
        for key, dim in ACTION_DIMS.items()
    }


def validate_observation_schema(observation: dict[str, Any]) -> None:
    """Lightweight validation for adapter outputs before calling a policy."""
    assert "video" in observation, "Observation must contain 'video'"
    assert "state" in observation, "Observation must contain 'state'"
    assert "language" in observation, "Observation must contain 'language'"
    assert VIDEO_KEY in observation["video"], f"Missing video.{VIDEO_KEY}"
    assert LANGUAGE_KEY in observation["language"], f"Missing language.{LANGUAGE_KEY}"

    for key, dim in STATE_DIMS.items():
        assert key in observation["state"], f"Missing state.{key}"
        value = observation["state"][key]
        assert isinstance(value, np.ndarray), f"state.{key} must be a numpy array"
        assert value.dtype == np.float32, f"state.{key} must be float32"
        assert value.ndim == 3, f"state.{key} must have shape (B, T, D)"
        assert value.shape[-1] == dim, f"state.{key} last dim must be {dim}, got {value.shape}"


def validate_action_schema(action: dict[str, Any]) -> None:
    """Lightweight validation for policy actions before sending to an adapter."""
    for key, dim in ACTION_DIMS.items():
        assert key in action, f"Missing action {key}"
        value = action[key]
        assert isinstance(value, np.ndarray), f"{key} must be a numpy array"
        assert value.dtype == np.float32, f"{key} must be float32"
        assert value.ndim == 3, f"{key} must have shape (B, T, D)"
        assert value.shape[-1] == dim, f"{key} last dim must be {dim}, got {value.shape}"
