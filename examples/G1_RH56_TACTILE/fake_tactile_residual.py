# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Simple tactile residual controller for G1 + RH56DFTP prototyping.

This controller is intentionally small and rule-based. It lets the policy stack
exercise the same interfaces that a learned tactile controller will use later:
observation + GR00T base action -> bounded residual action.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from tactile_history import TactileHistoryBuffer


def _latest_mean_force(observation: dict[str, Any], tactile_key: str) -> np.ndarray:
    tactile = observation.get("state", {}).get(tactile_key)
    if tactile is None:
        return np.zeros((1,), dtype=np.float32)

    tactile = np.asarray(tactile, dtype=np.float32)
    if tactile.ndim < 3:
        raise ValueError(
            f"Expected state.{tactile_key} to have shape (B, T, D), got {tactile.shape}"
        )

    latest = tactile[:, -1]
    return np.mean(np.abs(latest), axis=-1).astype(np.float32)


def tactile_contact_gate(
    observation: dict[str, Any],
    base_action: dict[str, np.ndarray],
    base_info: dict[str, Any],
    *,
    contact_threshold: float = 0.05,
    saturation_force: float = 1.0,
) -> float:
    """Return a scalar gate in [0, 1] from the strongest tactile reading."""
    del base_action, base_info
    left_force = _latest_mean_force(observation, "left_tactile")
    right_force = _latest_mean_force(observation, "right_tactile")
    force = float(max(np.max(left_force), np.max(right_force)))
    if force <= contact_threshold:
        return 0.0
    return float(np.clip((force - contact_threshold) / saturation_force, 0.0, 1.0))


def bilateral_tactile_contact_gate(
    observation: dict[str, Any],
    base_action: dict[str, np.ndarray],
    base_info: dict[str, Any],
    *,
    contact_threshold: float = 0.05,
    saturation_force: float = 1.0,
) -> dict[str, float]:
    """Return independent left/right gates keyed by hand action name."""
    del base_action, base_info

    def force_to_gate(force: float) -> float:
        if force <= contact_threshold:
            return 0.0
        return float(np.clip((force - contact_threshold) / saturation_force, 0.0, 1.0))

    left_force = float(np.max(_latest_mean_force(observation, "left_tactile")))
    right_force = float(np.max(_latest_mean_force(observation, "right_tactile")))
    return {
        "left_hand_joints": force_to_gate(left_force),
        "right_hand_joints": force_to_gate(right_force),
    }


@dataclass
class FakeTactileResidualController:
    """Rule-based hand residual for early integration tests.

    The rule keeps tactile force inside a target band:
    - below ``target_force_low``: close the hand a little
    - above ``target_force_high``: open the hand a little
    - inside the band: leave the GR00T action untouched

    ``close_sign`` captures the hand convention. Use ``1.0`` if increasing joint
    values closes RH56DFTP fingers, or ``-1.0`` if your adapter uses the opposite
    convention.
    """

    target_force_low: float = 0.15
    target_force_high: float = 0.65
    close_delta: float = 0.015
    open_delta: float = 0.02
    close_sign: float = 1.0

    def __call__(
        self,
        observation: dict[str, Any],
        base_action: dict[str, np.ndarray],
        base_info: dict[str, Any],
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        del base_info
        residual: dict[str, np.ndarray] = {}
        diagnostics: dict[str, Any] = {}

        hand_pairs = (
            ("left_hand_joints", "left_tactile"),
            ("right_hand_joints", "right_tactile"),
        )
        for action_key, tactile_key in hand_pairs:
            if action_key not in base_action:
                continue

            force = _latest_mean_force(observation, tactile_key)
            delta = np.zeros_like(base_action[action_key], dtype=np.float32)

            close_mask = force < self.target_force_low
            open_mask = force > self.target_force_high
            delta[close_mask] = self.close_sign * self.close_delta
            delta[open_mask] = -self.close_sign * self.open_delta

            residual[action_key] = delta.astype(base_action[action_key].dtype, copy=False)
            diagnostics[tactile_key] = {
                "mean_force": force.tolist(),
                "close": close_mask.tolist(),
                "open": open_mask.tolist(),
            }

        return residual, diagnostics

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        del options
        return {"controller": "fake_tactile_residual", "state": "reset"}


class HistoryAwareTactileResidualController:
    """Rule controller using a short tactile history instead of one frame only."""

    def __init__(
        self,
        *,
        history_length: int = 10,
        target_force_low: float = 0.15,
        target_force_high: float = 0.65,
        rapid_rise_threshold: float = 0.01,
        unstable_std_threshold: float = 0.12,
        close_delta: float = 0.015,
        open_delta: float = 0.02,
        close_sign: float = 1.0,
    ):
        self.history = TactileHistoryBuffer(history_length=history_length)
        self.target_force_low = target_force_low
        self.target_force_high = target_force_high
        self.rapid_rise_threshold = rapid_rise_threshold
        self.unstable_std_threshold = unstable_std_threshold
        self.close_delta = close_delta
        self.open_delta = open_delta
        self.close_sign = close_sign
        self.latest_features: dict[str, dict[str, np.ndarray]] = {}

    def __call__(
        self,
        observation: dict[str, Any],
        base_action: dict[str, np.ndarray],
        base_info: dict[str, Any],
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        del base_info
        validity = self.history.append(observation)
        residual: dict[str, np.ndarray] = {}
        diagnostics: dict[str, Any] = {}

        hand_pairs = (
            ("left_hand_joints", "left_tactile"),
            ("right_hand_joints", "right_tactile"),
        )
        for action_key, tactile_key in hand_pairs:
            if action_key not in base_action:
                continue

            if not validity[tactile_key]:
                self.latest_features.pop(tactile_key, None)
                residual[action_key] = np.zeros_like(base_action[action_key])
                diagnostics[tactile_key] = {
                    "valid": False,
                    "fault": self.history.last_fault[tactile_key],
                }
                continue

            features = self.history.features(tactile_key)
            self.latest_features[tactile_key] = features
            current = features["current_force"]
            mean = features["mean_force"]
            slope = features["force_slope"]
            std = features["force_std"]

            # Close only under stable low force. A rapid increase suppresses
            # further closing before the force reaches the high threshold.
            close_mask = (mean < self.target_force_low) & (slope < self.rapid_rise_threshold)
            open_mask = current > self.target_force_high
            unstable_mask = std > self.unstable_std_threshold

            delta = np.zeros_like(base_action[action_key], dtype=np.float32)
            delta[close_mask] = self.close_sign * self.close_delta
            delta[open_mask] = -self.close_sign * self.open_delta
            delta[unstable_mask] *= 0.5

            residual[action_key] = delta.astype(base_action[action_key].dtype, copy=False)
            diagnostics[tactile_key] = {key: value.tolist() for key, value in features.items()}
            diagnostics[tactile_key].update(
                {
                    "valid": True,
                    "fault": "none",
                    "close": close_mask.tolist(),
                    "open": open_mask.tolist(),
                    "unstable": unstable_mask.tolist(),
                }
            )

        return residual, diagnostics

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        del options
        self.history.reset()
        self.latest_features = {}
        return {"controller": "history_aware_tactile_residual", "state": "reset"}


class HistoryAwareBilateralContactGate:
    """Independent hand gates driven by a history-aware controller's features."""

    def __init__(
        self,
        controller: HistoryAwareTactileResidualController,
        *,
        contact_threshold: float = 0.05,
        saturation_force: float = 1.0,
    ):
        self.controller = controller
        self.contact_threshold = contact_threshold
        self.saturation_force = saturation_force

    def __call__(
        self,
        observation: dict[str, Any],
        base_action: dict[str, np.ndarray],
        base_info: dict[str, Any],
    ) -> dict[str, float]:
        del observation, base_action, base_info

        def feature_gate(tactile_key: str) -> float:
            features = self.controller.latest_features.get(tactile_key)
            if features is None or not self.controller.history.last_validity[tactile_key]:
                return 0.0
            force = float(np.max(features["current_force"]))
            if force <= self.contact_threshold:
                return 0.0
            return float(
                np.clip(
                    (force - self.contact_threshold) / self.saturation_force,
                    0.0,
                    1.0,
                )
            )

        return {
            "left_hand_joints": feature_gate("left_tactile"),
            "right_hand_joints": feature_gate("right_tactile"),
        }
