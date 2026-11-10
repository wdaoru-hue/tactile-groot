# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hardware adapter skeletons for Unitree G1 + RH56DFTP tactile experiments."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inspire_dds_adapter import InspireDdsFeatureConfig, InspireDdsFrame, InspireDdsRawLog
import numpy as np
from schema import (
    ACTION_DIMS,
    ACTION_HORIZON,
    LANGUAGE_KEY,
    STATE_DIMS,
    VIDEO_KEY,
    make_zero_action,
    validate_action_schema,
    validate_observation_schema,
)


@dataclass(frozen=True)
class AdapterConfig:
    language_instruction: str = "pick up the object without slipping"
    image_height: int = 256
    image_width: int = 256
    control_hz: float = 20.0
    action_horizon: int = ACTION_HORIZON


class RealG1Rh56Adapter:
    """SDK integration slot for the real G1 + RH56DFTP + camera stack.

    Fill this class after the hardware is available. Its public methods are the
    contract used by ``run_hardware_loop.py`` and by future real-robot tests.
    """

    def __init__(self, config: AdapterConfig | None = None):
        self.config = config or AdapterConfig()
        self.connected = False

    def connect(self) -> None:
        """Connect G1, RH56DFTP hand, tactile stream, and camera devices."""
        raise NotImplementedError("Connect real SDK clients here before hardware runs.")

    def read_observation(self) -> dict[str, Any]:
        """Read one synchronized policy observation from real hardware."""
        raise NotImplementedError("Read real robot state, tactile, and RGB data here.")

    def send_action(self, action: dict[str, np.ndarray]) -> None:
        """Send one safe action command to the real robot controller."""
        raise NotImplementedError("Map policy action tensors to SDK commands here.")

    def get_safe_hold_action(self) -> dict[str, np.ndarray]:
        """Return the measured hold pose as the initial safe action."""
        raise NotImplementedError("Read current robot pose and tile it across the horizon here.")

    def reset(self) -> None:
        """Reset adapter-local state between episodes."""
        raise NotImplementedError("Reset real adapter state here.")

    def close(self) -> None:
        """Close hardware connections."""
        self.connected = False


class MockG1Rh56Adapter(RealG1Rh56Adapter):
    """No-hardware adapter that emits valid observations and records commands."""

    def __init__(
        self,
        config: AdapterConfig | None = None,
        *,
        left_tactile_force: float = 0.02,
        right_tactile_force: float = 0.4,
        tactile_ramp: float = 0.01,
    ):
        super().__init__(config)
        self.left_tactile_force = left_tactile_force
        self.right_tactile_force = right_tactile_force
        self.tactile_ramp = tactile_ramp
        self.step = 0
        self.sent_actions: list[dict[str, np.ndarray]] = []
        self.last_action: dict[str, np.ndarray] | None = None

    def connect(self) -> None:
        self.connected = True

    def read_observation(self) -> dict[str, Any]:
        if not self.connected:
            raise RuntimeError("Adapter must be connected before reading observations")

        phase = float(self.step)
        state = {key: np.zeros((1, 1, dim), dtype=np.float32) for key, dim in STATE_DIMS.items()}
        left_force = self.left_tactile_force + self.tactile_ramp * phase
        right_force = self.right_tactile_force + 0.5 * self.tactile_ramp * np.sin(0.2 * phase)
        state["left_tactile"] = np.full(
            (1, 1, STATE_DIMS["left_tactile"]),
            left_force,
            dtype=np.float32,
        )
        state["right_tactile"] = np.full(
            (1, 1, STATE_DIMS["right_tactile"]),
            right_force,
            dtype=np.float32,
        )

        image = np.zeros(
            (1, 1, self.config.image_height, self.config.image_width, 3),
            dtype=np.uint8,
        )
        image[..., 0] = np.uint8(min(255, 20 + self.step))
        image[..., 1] = 48
        image[..., 2] = 96
        observation = {
            "video": {VIDEO_KEY: image},
            "state": state,
            "language": {LANGUAGE_KEY: [[self.config.language_instruction]]},
        }
        validate_observation_schema(observation)
        self.step += 1
        return observation

    def send_action(self, action: dict[str, np.ndarray]) -> None:
        if not self.connected:
            raise RuntimeError("Adapter must be connected before sending actions")
        validate_action_schema(action)
        stored = {key: np.asarray(value, dtype=np.float32).copy() for key, value in action.items()}
        self.sent_actions.append(stored)
        self.last_action = stored

    def get_safe_hold_action(self) -> dict[str, np.ndarray]:
        return make_zero_action(action_horizon=self.config.action_horizon)

    def reset(self) -> None:
        self.step = 0
        self.sent_actions.clear()
        self.last_action = None

    def close(self) -> None:
        super().close()


class RecordedInspireDdsAdapter(RealG1Rh56Adapter):
    """Read-only adapter for raw files produced by ``record_dds_raw.py``.

    The recording contains one hand but no G1 state or RGB stream. Missing
    modalities are therefore explicit zeros, which makes this adapter suitable
    for tactile preprocessing, gate, and Shadow Mode checks only. ``send_action``
    records proposed commands in memory and never publishes DDS control data.
    """

    def __init__(
        self,
        path: str | Path,
        config: AdapterConfig | None = None,
        *,
        feature_config: InspireDdsFeatureConfig | None = None,
    ) -> None:
        super().__init__(config)
        self.log = InspireDdsRawLog(path, feature_config)
        self.step = 0
        self.sent_actions: list[dict[str, np.ndarray]] = []
        self.last_frame: InspireDdsFrame | None = None
        self.last_estimator_input: (
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
            ]
            | None
        ) = None

    def __len__(self) -> int:
        return len(self.log)

    def connect(self) -> None:
        self.connected = True

    def read_observation(self) -> dict[str, Any]:
        if not self.connected:
            raise RuntimeError("Adapter must be connected before reading observations")
        if self.step >= len(self):
            raise StopIteration(f"Reached the end of DDS recording {self.log.path}")

        frame = self.log.get_frame(self.step)
        state = {key: np.zeros((1, 1, dim), dtype=np.float32) for key, dim in STATE_DIMS.items()}
        side = self.log.hand
        state[f"{side}_tactile"][0, 0] = frame.tactile
        state[f"{side}_hand_joints"][0, 0] = frame.hand_position

        image = np.zeros(
            (1, 1, self.config.image_height, self.config.image_width, 3),
            dtype=np.uint8,
        )
        observation = {
            "video": {VIDEO_KEY: image},
            "state": state,
            "language": {LANGUAGE_KEY: [[self.config.language_instruction]]},
        }
        validate_observation_schema(observation)
        self.last_frame = frame
        self.last_estimator_input = self.log.bilateral_estimator_frame(self.step)
        self.step += 1
        return observation

    def send_action(self, action: dict[str, np.ndarray]) -> None:
        if not self.connected:
            raise RuntimeError("Adapter must be connected before sending actions")
        validate_action_schema(action)
        self.sent_actions.append(
            {key: np.asarray(value, dtype=np.float32).copy() for key, value in action.items()}
        )

    def get_safe_hold_action(self) -> dict[str, np.ndarray]:
        action = make_zero_action(action_horizon=self.config.action_horizon)
        hand_key = f"{self.log.hand}_hand_joints"
        action[hand_key][0] = self.log.hand_position[0]
        return action

    def reset(self) -> None:
        self.step = 0
        self.sent_actions.clear()
        self.last_frame = None
        self.last_estimator_input = None

    def close(self) -> None:
        super().close()


def first_command(action: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Extract the first control tick from a horizon action for compact logging."""
    validate_action_schema(action)
    return {key: value[:, :1].copy() for key, value in action.items() if key in ACTION_DIMS}


def save_hardware_loop_log(
    path: str | Path,
    rows: dict[str, list[Any]],
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        **{key: np.asarray(value, dtype=np.float32) for key, value in rows.items()},
    )
    return output
