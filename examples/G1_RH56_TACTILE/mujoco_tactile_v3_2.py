# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo contact-to-tactile adapter and interpretable RH56 residual control."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from rh56_joint_mapping import STRUCTURAL_CONTACT_CHANNELS, TACTILE_SENSOR_LINK_NAMES, HandSide


FINGER_CHANNELS: dict[str, tuple[int, ...]] = {
    "thumb": (0, 1, 2, 3),
    "index": (4, 5, 6),
    "middle": (7, 8, 9),
    "ring": (10, 11, 12),
    "little": (13, 14, 15),
}
FINGER_NAMES = tuple(FINGER_CHANNELS)
FINGER_ACTION_INDICES = {
    "thumb": 1,
    "index": 2,
    "middle": 3,
    "ring": 4,
    "little": 5,
}
TACTILE_CHANNEL_COUNT = len(TACTILE_SENSOR_LINK_NAMES)


@dataclass(frozen=True)
class MujocoTactileConfig:
    """Conversion from MuJoCo contact force to normalized tactile channels."""

    force_scale: float = 0.08
    force_clip: float = 1.0
    smoothing: float = 0.75
    include_structural_contacts: bool = True
    noise_std: float = 0.0
    delay_steps: int = 0
    seed: int = 0

    def validate(self) -> None:
        if self.force_scale <= 0 or self.force_clip <= 0:
            raise ValueError("force_scale and force_clip must be positive")
        if not 0 <= self.smoothing < 1:
            raise ValueError("smoothing must be in [0, 1)")
        if self.noise_std < 0:
            raise ValueError("noise_std must be non-negative")
        if self.delay_steps < 0:
            raise ValueError("delay_steps must be non-negative")


@dataclass(frozen=True)
class TactileResidualConfig:
    """Rule-controller and hysteretic-gate tuning."""

    history_length: int = 10
    control_decimation: int = 5
    gate_on_threshold: float = 0.04
    gate_off_threshold: float = 0.005
    gate_release_updates: int = 5
    target_force_low: float = 0.015
    target_force_high: float = 0.75
    rapid_rise_threshold: float = 0.06
    slip_drop_threshold: float = 0.05
    unstable_std_threshold: float = 0.18
    close_delta: float = 0.004
    open_delta: float = 0.008
    slip_close_delta: float = 0.008
    max_residual: float = 0.02
    max_action_rate: float = 0.01
    emergency_force: float = 0.98
    emergency_open_delta: float = 0.02
    adaptive_stabilization: bool = False
    adaptive_gain_enabled: bool = True
    slip_hysteresis_enabled: bool = False
    emergency_cooldown_enabled: bool = False
    adaptive_gain_min: float = 0.35
    adaptive_std_start: float = 0.08
    adaptive_std_full: float = 0.18
    slip_confirm_updates: int = 2
    slip_release_updates: int = 3
    slip_release_slope: float = -0.01
    emergency_cooldown_steps: int = 30
    slip_confidence_enabled: bool = False
    slip_ratio_onset: float = 0.10
    slip_ratio_full: float = 0.35
    slip_confidence_threshold: float = 0.45
    slip_confidence_release_smoothing: float = 0.70
    slip_ratio_min_normal_force: float = 0.05

    def validate(self) -> None:
        if self.history_length < 2:
            raise ValueError("history_length must be at least 2")
        if self.control_decimation <= 0 or self.gate_release_updates <= 0:
            raise ValueError("control decimation and gate release updates must be positive")
        if not 0 <= self.gate_off_threshold < self.gate_on_threshold <= 1:
            raise ValueError("gate thresholds must satisfy 0 <= off < on <= 1")
        if not 0 <= self.target_force_low < self.target_force_high <= 1:
            raise ValueError("target force thresholds must satisfy 0 <= low < high <= 1")
        if (
            min(
                self.rapid_rise_threshold,
                self.slip_drop_threshold,
                self.unstable_std_threshold,
                self.close_delta,
                self.open_delta,
                self.slip_close_delta,
                self.max_residual,
                self.max_action_rate,
                self.emergency_open_delta,
            )
            < 0
        ):
            raise ValueError("residual tuning values must be non-negative")
        if not 0 < self.emergency_force <= 1:
            raise ValueError("emergency_force must be in (0, 1]")
        if not 0 < self.adaptive_gain_min <= 1:
            raise ValueError("adaptive_gain_min must be in (0, 1]")
        if not 0 <= self.adaptive_std_start < self.adaptive_std_full:
            raise ValueError("adaptive std thresholds must satisfy 0 <= start < full")
        if self.slip_confirm_updates <= 0 or self.slip_release_updates <= 0:
            raise ValueError("slip hysteresis updates must be positive")
        if not -self.slip_drop_threshold < self.slip_release_slope <= 0:
            raise ValueError(
                "slip_release_slope must be above -slip_drop_threshold and no greater than zero"
            )
        if self.emergency_cooldown_steps < 0:
            raise ValueError("emergency_cooldown_steps must be non-negative")
        if not 0 <= self.slip_ratio_onset < self.slip_ratio_full:
            raise ValueError("slip ratio thresholds must satisfy 0 <= onset < full")
        if not 0 < self.slip_confidence_threshold <= 1:
            raise ValueError("slip_confidence_threshold must be in (0, 1]")
        if not 0 <= self.slip_confidence_release_smoothing < 1:
            raise ValueError("slip_confidence_release_smoothing must be in [0, 1)")
        if self.slip_ratio_min_normal_force <= 0:
            raise ValueError("slip_ratio_min_normal_force must be positive")
        if self.slip_confidence_enabled and self.slip_drop_threshold <= 0:
            raise ValueError("slip_drop_threshold must be positive with slip confidence")


@dataclass(frozen=True)
class MujocoTactileSample:
    """One contact-derived tactile sample for both hands."""

    raw_normal: dict[HandSide, np.ndarray]
    raw_tangent: dict[HandSide, np.ndarray]
    raw_force_world: dict[HandSide, np.ndarray]
    raw_tangential_speed: dict[HandSide, np.ndarray]
    channel_contact_count: dict[HandSide, np.ndarray]
    normalized: dict[HandSide, np.ndarray]
    mapped_contact_count: dict[HandSide, int]

    def observation(self) -> dict[str, dict[str, np.ndarray]]:
        return {
            "state": {
                "left_tactile": self.normalized["left"][None, None, :].copy(),
                "right_tactile": self.normalized["right"][None, None, :].copy(),
            }
        }

    def finger_tangent_normal_ratio(
        self,
        side: HandSide,
        *,
        min_normal_force: float = 0.05,
    ) -> np.ndarray:
        """Return per-finger friction utilization from summed contact forces."""
        normal = np.asarray(self.raw_normal[side], dtype=np.float32)
        tangent = np.asarray(self.raw_tangent[side], dtype=np.float32)
        grouped_normal = np.asarray(
            [np.sum(normal[list(channels)]) for channels in FINGER_CHANNELS.values()],
            dtype=np.float32,
        )
        grouped_tangent = np.asarray(
            [np.sum(tangent[list(channels)]) for channels in FINGER_CHANNELS.values()],
            dtype=np.float32,
        )
        ratio = np.divide(
            grouped_tangent,
            grouped_normal,
            out=np.zeros_like(grouped_tangent),
            where=grouped_normal >= min_normal_force,
        )
        return np.maximum(ratio, 0.0).astype(np.float32)

    def finger_normal_force(self, side: HandSide) -> np.ndarray:
        """Return summed physical normal force for each finger in newtons."""
        return _group_channel_sum(self.raw_normal[side])

    def finger_tangential_force(self, side: HandSide) -> np.ndarray:
        """Return summed physical tangential force for each finger in newtons."""
        return _group_channel_sum(self.raw_tangent[side])

    def finger_tangential_speed(self, side: HandSide) -> np.ndarray:
        """Return normal-force-weighted contact slip speed for each finger."""
        normal = np.asarray(self.raw_normal[side], dtype=np.float32)
        speed = np.asarray(self.raw_tangential_speed[side], dtype=np.float32)
        grouped_speed = []
        for channels in FINGER_CHANNELS.values():
            indices = list(channels)
            weights = normal[indices]
            grouped_speed.append(
                np.divide(
                    np.sum(weights * speed[indices]),
                    np.sum(weights),
                    out=np.asarray(0.0, dtype=np.float32),
                    where=np.sum(weights) > 0,
                )
            )
        return np.asarray(grouped_speed, dtype=np.float32)

    def finger_contact_count(self, side: HandSide) -> np.ndarray:
        """Return the number of mapped MuJoCo contacts for each finger."""
        return _group_channel_sum(self.channel_contact_count[side], dtype=np.int16)

    def finger_force_world(self, side: HandSide) -> np.ndarray:
        """Return the force each mapped finger exerts on the object in world axes."""
        channel_force = np.asarray(self.raw_force_world[side], dtype=np.float32)
        return np.asarray(
            [
                np.sum(channel_force[list(channels)], axis=0)
                for channels in FINGER_CHANNELS.values()
            ],
            dtype=np.float32,
        )


@dataclass(frozen=True)
class TactileResidualOutput:
    residual: dict[HandSide, np.ndarray]
    gate: dict[HandSide, float]
    group_force: dict[HandSide, np.ndarray]
    group_slope: dict[HandSide, np.ndarray]
    group_std: dict[HandSide, np.ndarray]
    slip: dict[HandSide, np.ndarray]
    adaptive_gain: dict[HandSide, np.ndarray]
    tangent_normal_ratio: dict[HandSide, np.ndarray]
    slip_confidence: dict[HandSide, np.ndarray]
    updated: bool


@dataclass(frozen=True)
class SafeHandCommand:
    command: np.ndarray
    residual: np.ndarray
    intervened: bool
    reasons: tuple[str, ...]
    cooldown_active: bool


class MujocoRh56TactileAdapter:
    """Aggregate object-hand contacts into RH56's 16 force-sensor channels."""

    def __init__(
        self,
        mujoco: Any,
        model: Any,
        object_geom_ids: set[int] | frozenset[int],
        config: MujocoTactileConfig | None = None,
    ):
        self.mujoco = mujoco
        self.model = model
        self.object_geom_ids = frozenset(int(geom_id) for geom_id in object_geom_ids)
        self.config = config or MujocoTactileConfig()
        self.config.validate()
        self.body_channels = {side: self._resolve_body_channels(side) for side in ("left", "right")}
        self._smoothed_normal = {
            side: np.zeros(TACTILE_CHANNEL_COUNT, dtype=np.float64) for side in ("left", "right")
        }
        self._rng = np.random.default_rng(self.config.seed)
        self._delay_buffers = {
            side: deque(maxlen=self.config.delay_steps + 1) for side in ("left", "right")
        }

    def reset(self) -> None:
        for values in self._smoothed_normal.values():
            values.fill(0.0)
        for buffer in self._delay_buffers.values():
            buffer.clear()
        self._rng = np.random.default_rng(self.config.seed)

    def read(self, data: Any) -> MujocoTactileSample:
        raw_normal = {
            side: np.zeros(TACTILE_CHANNEL_COUNT, dtype=np.float64) for side in ("left", "right")
        }
        raw_tangent = {
            side: np.zeros(TACTILE_CHANNEL_COUNT, dtype=np.float64) for side in ("left", "right")
        }
        raw_force_world = {
            side: np.zeros((TACTILE_CHANNEL_COUNT, 3), dtype=np.float64)
            for side in ("left", "right")
        }
        tangential_speed_weighted = {
            side: np.zeros(TACTILE_CHANNEL_COUNT, dtype=np.float64) for side in ("left", "right")
        }
        tangential_speed_weight = {
            side: np.zeros(TACTILE_CHANNEL_COUNT, dtype=np.float64) for side in ("left", "right")
        }
        channel_contact_count = {
            side: np.zeros(TACTILE_CHANNEL_COUNT, dtype=np.int16) for side in ("left", "right")
        }
        contact_count: dict[HandSide, int] = {"left": 0, "right": 0}
        contact_force = np.zeros(6, dtype=np.float64)

        for contact_id in range(data.ncon):
            contact = data.contact[contact_id]
            geom1_is_object = int(contact.geom1) in self.object_geom_ids
            geom2_is_object = int(contact.geom2) in self.object_geom_ids
            if geom1_is_object == geom2_is_object:
                continue
            other_geom = int(contact.geom2) if geom1_is_object else int(contact.geom1)
            other_body = int(self.model.geom_bodyid[other_geom])
            mapped = self._channel_for_body(other_body)
            if mapped is None:
                continue
            side, channel = mapped
            self.mujoco.mj_contactForce(self.model, data, contact_id, contact_force)
            normal_force = max(0.0, float(contact_force[0]))
            raw_normal[side][channel] += normal_force
            raw_tangent[side][channel] += float(np.linalg.norm(contact_force[1:3]))
            raw_force_world[side][channel] += _force_on_object_world(
                contact,
                contact_force,
                object_is_geom1=geom1_is_object,
            )
            tangential_speed = _contact_tangential_speed_world(
                self.mujoco,
                self.model,
                data,
                contact,
            )
            speed_weight = max(normal_force, np.finfo(np.float64).eps)
            tangential_speed_weighted[side][channel] += speed_weight * tangential_speed
            tangential_speed_weight[side][channel] += speed_weight
            channel_contact_count[side][channel] += 1
            contact_count[side] += 1

        raw_tangential_speed = {}
        for side in ("left", "right"):
            raw_tangential_speed[side] = np.divide(
                tangential_speed_weighted[side],
                tangential_speed_weight[side],
                out=np.zeros(TACTILE_CHANNEL_COUNT, dtype=np.float64),
                where=tangential_speed_weight[side] > 0,
            )

        normalized = {}
        for side in ("left", "right"):
            self._smoothed_normal[side] = (
                self.config.smoothing * self._smoothed_normal[side]
                + (1.0 - self.config.smoothing) * raw_normal[side]
            )
            measured = self.config.force_scale * self._smoothed_normal[side]
            if self.config.noise_std > 0:
                measured = measured + self._rng.normal(
                    0.0,
                    self.config.noise_std,
                    size=TACTILE_CHANNEL_COUNT,
                )
            measured = np.clip(
                measured,
                0.0,
                self.config.force_clip,
            ).astype(np.float32)
            self._delay_buffers[side].append(measured)
            if len(self._delay_buffers[side]) <= self.config.delay_steps:
                normalized[side] = np.zeros(TACTILE_CHANNEL_COUNT, dtype=np.float32)
            else:
                normalized[side] = self._delay_buffers[side][0].copy()

        return MujocoTactileSample(
            raw_normal={side: values.astype(np.float32) for side, values in raw_normal.items()},
            raw_tangent={side: values.astype(np.float32) for side, values in raw_tangent.items()},
            raw_force_world={
                side: values.astype(np.float32) for side, values in raw_force_world.items()
            },
            raw_tangential_speed={
                side: values.astype(np.float32) for side, values in raw_tangential_speed.items()
            },
            channel_contact_count=channel_contact_count,
            normalized=normalized,
            mapped_contact_count=contact_count,
        )

    def _resolve_body_channels(self, side: HandSide) -> dict[int, int]:
        channels = {}
        prefix = f"rh56_{side}_"
        for channel, sensor_name in enumerate(TACTILE_SENSOR_LINK_NAMES):
            body_id = self.mujoco.mj_name2id(
                self.model,
                self.mujoco.mjtObj.mjOBJ_BODY,
                f"{prefix}{sensor_name}",
            )
            if body_id >= 0:
                channels[body_id] = channel
        if self.config.include_structural_contacts:
            for suffix, channel in STRUCTURAL_CONTACT_CHANNELS.items():
                body_id = self.mujoco.mj_name2id(
                    self.model,
                    self.mujoco.mjtObj.mjOBJ_BODY,
                    f"{prefix}{side}_{suffix}",
                )
                if body_id >= 0:
                    channels[body_id] = channel
        return channels

    def _channel_for_body(self, body_id: int) -> tuple[HandSide, int] | None:
        for side in ("left", "right"):
            channel = self.body_channels[side].get(body_id)
            if channel is not None:
                return side, channel
        return None


def _force_on_object_world(
    contact: Any,
    contact_force: np.ndarray,
    *,
    object_is_geom1: bool,
) -> np.ndarray:
    """Transform one MuJoCo contact force into the world force acting on the object."""
    contact_frame = np.asarray(contact.frame, dtype=np.float64).reshape(3, 3)
    force_world = contact_frame.T @ np.asarray(contact_force[:3], dtype=np.float64)
    return -force_world if object_is_geom1 else force_world


def _contact_tangential_speed_world(
    mujoco: Any,
    model: Any,
    data: Any,
    contact: Any,
) -> float:
    """Return relative contact-point speed tangent to the MuJoCo contact plane."""
    geom1_body = int(model.geom_bodyid[int(contact.geom1)])
    geom2_body = int(model.geom_bodyid[int(contact.geom2)])
    point = np.asarray(contact.pos, dtype=np.float64)
    velocity1 = _body_point_velocity_world(mujoco, model, data, geom1_body, point)
    velocity2 = _body_point_velocity_world(mujoco, model, data, geom2_body, point)
    normal = np.asarray(contact.frame, dtype=np.float64).reshape(3, 3)[0]
    relative_velocity = velocity2 - velocity1
    tangential_velocity = relative_velocity - normal * np.dot(relative_velocity, normal)
    return float(np.linalg.norm(tangential_velocity))


def _body_point_velocity_world(
    mujoco: Any,
    model: Any,
    data: Any,
    body_id: int,
    point_world: np.ndarray,
) -> np.ndarray:
    velocity = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(
        model,
        data,
        mujoco.mjtObj.mjOBJ_BODY,
        body_id,
        velocity,
        0,
    )
    angular_velocity = velocity[:3]
    linear_velocity = velocity[3:]
    offset = np.asarray(point_world, dtype=np.float64) - np.asarray(
        data.xpos[body_id],
        dtype=np.float64,
    )
    return linear_velocity + np.cross(angular_velocity, offset)


def _group_channel_sum(values: np.ndarray, *, dtype: Any = np.float32) -> np.ndarray:
    channels = np.asarray(values)
    return np.asarray(
        [np.sum(channels[list(indices)]) for indices in FINGER_CHANNELS.values()],
        dtype=dtype,
    )


class FingerTactileResidualController:
    """Channel-aware rule residual with independent hysteretic hand gates."""

    def __init__(self, config: TactileResidualConfig | None = None):
        self.config = config or TactileResidualConfig()
        self.config.validate()
        self._history = {
            side: deque(maxlen=self.config.history_length) for side in ("left", "right")
        }
        self._gate_active: dict[HandSide, bool] = {"left": False, "right": False}
        self._below_gate_updates: dict[HandSide, int] = {"left": 0, "right": 0}
        self._ever_contacted = {
            side: np.zeros(len(FINGER_NAMES), dtype=bool) for side in ("left", "right")
        }
        self._slip_active = {
            side: np.zeros(len(FINGER_NAMES), dtype=bool) for side in ("left", "right")
        }
        self._slip_confirm_updates = {
            side: np.zeros(len(FINGER_NAMES), dtype=np.int32) for side in ("left", "right")
        }
        self._slip_release_updates = {
            side: np.zeros(len(FINGER_NAMES), dtype=np.int32) for side in ("left", "right")
        }
        self._slip_confidence = {
            side: np.zeros(len(FINGER_NAMES), dtype=np.float32) for side in ("left", "right")
        }
        self._last_output = self._zero_output(updated=False)

    def reset(self) -> None:
        for history in self._history.values():
            history.clear()
        self._gate_active = {"left": False, "right": False}
        self._below_gate_updates = {"left": 0, "right": 0}
        self._ever_contacted = {
            side: np.zeros(len(FINGER_NAMES), dtype=bool) for side in ("left", "right")
        }
        for values in (
            self._slip_active,
            self._slip_confirm_updates,
            self._slip_release_updates,
            self._slip_confidence,
        ):
            for side_values in values.values():
                side_values.fill(0)
        self._last_output = self._zero_output(updated=False)

    def step(
        self,
        step: int,
        tactile: dict[HandSide, np.ndarray],
        *,
        tangent_normal_ratio: dict[HandSide, np.ndarray] | None = None,
        correction_enabled: bool,
        slip_recovery_enabled: bool,
        low_force_recovery_enabled: bool,
    ) -> TactileResidualOutput:
        if step % self.config.control_decimation != 0:
            return TactileResidualOutput(
                residual={
                    side: values.copy() for side, values in self._last_output.residual.items()
                },
                gate=dict(self._last_output.gate),
                group_force={
                    side: values.copy() for side, values in self._last_output.group_force.items()
                },
                group_slope={
                    side: values.copy() for side, values in self._last_output.group_slope.items()
                },
                group_std={
                    side: values.copy() for side, values in self._last_output.group_std.items()
                },
                slip={side: values.copy() for side, values in self._last_output.slip.items()},
                adaptive_gain={
                    side: values.copy() for side, values in self._last_output.adaptive_gain.items()
                },
                tangent_normal_ratio={
                    side: values.copy()
                    for side, values in self._last_output.tangent_normal_ratio.items()
                },
                slip_confidence={
                    side: values.copy()
                    for side, values in self._last_output.slip_confidence.items()
                },
                updated=False,
            )

        residual = {}
        gate = {}
        group_force = {}
        group_slope = {}
        group_std = {}
        slip = {}
        adaptive_gain = {}
        measured_ratio = {}
        slip_confidence = {}
        for side in ("left", "right"):
            values = np.asarray(tactile[side], dtype=np.float32)
            if values.shape != (TACTILE_CHANNEL_COUNT,):
                raise ValueError(
                    f"{side} tactile must have shape ({TACTILE_CHANNEL_COUNT},), got {values.shape}"
                )
            ratio = (
                np.zeros(len(FINGER_NAMES), dtype=np.float32)
                if tangent_normal_ratio is None
                else np.asarray(tangent_normal_ratio[side], dtype=np.float32)
            )
            if ratio.shape != (len(FINGER_NAMES),):
                raise ValueError(
                    f"{side} tangent/normal ratio must have shape ({len(FINGER_NAMES)},), "
                    f"got {ratio.shape}"
                )
            ratio_is_valid = np.all(np.isfinite(ratio)) and np.all(ratio >= 0)
            if not np.all(np.isfinite(values)) or (
                self.config.slip_confidence_enabled and not ratio_is_valid
            ):
                self._gate_active[side] = False
                self._history[side].clear()
                self._ever_contacted[side].fill(False)
                self._slip_active[side].fill(False)
                self._slip_confirm_updates[side].fill(0)
                self._slip_release_updates[side].fill(0)
                self._slip_confidence[side].fill(0)
                residual[side] = np.zeros(6, dtype=np.float32)
                gate[side] = 0.0
                group_force[side] = np.zeros(len(FINGER_NAMES), dtype=np.float32)
                group_slope[side] = np.zeros(len(FINGER_NAMES), dtype=np.float32)
                group_std[side] = np.zeros(len(FINGER_NAMES), dtype=np.float32)
                slip[side] = np.zeros(len(FINGER_NAMES), dtype=bool)
                adaptive_gain[side] = np.ones(len(FINGER_NAMES), dtype=np.float32)
                measured_ratio[side] = np.zeros(len(FINGER_NAMES), dtype=np.float32)
                slip_confidence[side] = np.zeros(len(FINGER_NAMES), dtype=np.float32)
                continue
            ratio = ratio if ratio_is_valid else np.zeros_like(ratio)

            self._history[side].append(values.copy())
            current, slope, std = self._group_features(side)
            self._ever_contacted[side] |= current >= self.config.gate_on_threshold
            self._update_gate(side, float(np.max(values, initial=0.0)))
            hand_gate = float(self._gate_active[side])
            correction = np.zeros(6, dtype=np.float32)
            confidence = self._update_slip_confidence(side, ratio, slope)
            if self.config.slip_confidence_enabled:
                slip_candidate = (
                    confidence >= self.config.slip_confidence_threshold
                ) & self._ever_contacted[side]
            else:
                slip_candidate = (slope < -self.config.slip_drop_threshold) & self._ever_contacted[
                    side
                ]
            slip_mask = self._update_slip(side, slip_candidate, slope)
            finger_gain = self._adaptive_gain(std)
            if correction_enabled and hand_gate > 0:
                for finger_index, finger_name in enumerate(FINGER_NAMES):
                    action_index = FINGER_ACTION_INDICES[finger_name]
                    if current[finger_index] > self.config.target_force_high:
                        delta = -self.config.open_delta
                    elif slope[finger_index] > self.config.rapid_rise_threshold:
                        delta = -self.config.open_delta
                    elif slip_recovery_enabled and slip_mask[finger_index]:
                        confidence_gain = (
                            confidence[finger_index] if self.config.slip_confidence_enabled else 1.0
                        )
                        delta = self.config.slip_close_delta * confidence_gain
                    elif (
                        low_force_recovery_enabled
                        and self._ever_contacted[side][finger_index]
                        and self.config.gate_off_threshold
                        < current[finger_index]
                        < self.config.target_force_low
                    ):
                        delta = self.config.close_delta
                    else:
                        delta = 0.0
                    if std[finger_index] > self.config.unstable_std_threshold:
                        delta *= 0.5
                    if delta > 0:
                        delta *= finger_gain[finger_index]
                    correction[action_index] = delta
            residual[side] = correction
            gate[side] = hand_gate
            group_force[side] = current
            group_slope[side] = slope
            group_std[side] = std
            slip[side] = slip_mask
            adaptive_gain[side] = finger_gain
            measured_ratio[side] = ratio
            slip_confidence[side] = confidence

        output = TactileResidualOutput(
            residual=residual,
            gate=gate,
            group_force=group_force,
            group_slope=group_slope,
            group_std=group_std,
            slip=slip,
            adaptive_gain=adaptive_gain,
            tangent_normal_ratio=measured_ratio,
            slip_confidence=slip_confidence,
            updated=True,
        )
        self._last_output = output
        return output

    def _group_features(
        self,
        side: HandSide,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        history = np.stack(self._history[side], axis=0)
        grouped = np.stack(
            [np.max(history[:, channels], axis=1) for channels in FINGER_CHANNELS.values()],
            axis=1,
        )
        current = grouped[-1]
        std = np.std(grouped, axis=0)
        if len(grouped) == 1:
            slope = np.zeros_like(current)
        else:
            time = np.arange(len(grouped), dtype=np.float32)
            centered_time = time - np.mean(time)
            centered_force = grouped - np.mean(grouped, axis=0)
            slope = np.sum(centered_time[:, None] * centered_force, axis=0) / np.sum(
                centered_time**2
            )
        return (
            current.astype(np.float32),
            slope.astype(np.float32),
            std.astype(np.float32),
        )

    def _update_gate(self, side: HandSide, max_force: float) -> None:
        if max_force >= self.config.gate_on_threshold:
            self._gate_active[side] = True
            self._below_gate_updates[side] = 0
        elif self._gate_active[side] and max_force <= self.config.gate_off_threshold:
            self._below_gate_updates[side] += 1
            if self._below_gate_updates[side] >= self.config.gate_release_updates:
                self._gate_active[side] = False
                self._below_gate_updates[side] = 0
        else:
            self._below_gate_updates[side] = 0

    def _update_slip(
        self,
        side: HandSide,
        candidate: np.ndarray,
        slope: np.ndarray,
    ) -> np.ndarray:
        if not (self.config.adaptive_stabilization and self.config.slip_hysteresis_enabled):
            self._slip_active[side] = candidate.copy()
            return candidate

        active = self._slip_active[side]
        confirm = self._slip_confirm_updates[side]
        release = self._slip_release_updates[side]
        for finger_index in range(len(FINGER_NAMES)):
            if candidate[finger_index]:
                confirm[finger_index] += 1
                release[finger_index] = 0
                if confirm[finger_index] >= self.config.slip_confirm_updates:
                    active[finger_index] = True
            elif active[finger_index]:
                confirm[finger_index] = 0
                if slope[finger_index] >= self.config.slip_release_slope:
                    release[finger_index] += 1
                    if release[finger_index] >= self.config.slip_release_updates:
                        active[finger_index] = False
                        release[finger_index] = 0
                else:
                    release[finger_index] = 0
            else:
                confirm[finger_index] = 0
                release[finger_index] = 0
        return active.copy()

    def _update_slip_confidence(
        self,
        side: HandSide,
        tangent_normal_ratio: np.ndarray,
        slope: np.ndarray,
    ) -> np.ndarray:
        ratio_score = np.clip(
            (tangent_normal_ratio - self.config.slip_ratio_onset)
            / (self.config.slip_ratio_full - self.config.slip_ratio_onset),
            0.0,
            1.0,
        )
        drop_score = np.clip(
            -slope / self.config.slip_drop_threshold,
            0.0,
            1.0,
        )
        instantaneous = ratio_score * (0.35 + 0.65 * drop_score)
        instantaneous = np.where(self._ever_contacted[side], instantaneous, 0.0)
        previous = self._slip_confidence[side]
        smoothing = self.config.slip_confidence_release_smoothing
        confidence = np.where(
            instantaneous >= previous,
            instantaneous,
            smoothing * previous + (1.0 - smoothing) * instantaneous,
        )
        self._slip_confidence[side] = confidence.astype(np.float32)
        return self._slip_confidence[side].copy()

    def _adaptive_gain(self, std: np.ndarray) -> np.ndarray:
        if not (self.config.adaptive_stabilization and self.config.adaptive_gain_enabled):
            return np.ones_like(std, dtype=np.float32)
        normalized = np.clip(
            (std - self.config.adaptive_std_start)
            / (self.config.adaptive_std_full - self.config.adaptive_std_start),
            0.0,
            1.0,
        )
        gain = 1.0 - normalized * (1.0 - self.config.adaptive_gain_min)
        return gain.astype(np.float32)

    def _zero_output(self, *, updated: bool) -> TactileResidualOutput:
        return TactileResidualOutput(
            residual={side: np.zeros(6, dtype=np.float32) for side in ("left", "right")},
            gate={"left": 0.0, "right": 0.0},
            group_force={
                side: np.zeros(len(FINGER_NAMES), dtype=np.float32) for side in ("left", "right")
            },
            group_slope={
                side: np.zeros(len(FINGER_NAMES), dtype=np.float32) for side in ("left", "right")
            },
            group_std={
                side: np.zeros(len(FINGER_NAMES), dtype=np.float32) for side in ("left", "right")
            },
            slip={side: np.zeros(len(FINGER_NAMES), dtype=bool) for side in ("left", "right")},
            adaptive_gain={
                side: np.ones(len(FINGER_NAMES), dtype=np.float32) for side in ("left", "right")
            },
            tangent_normal_ratio={
                side: np.zeros(len(FINGER_NAMES), dtype=np.float32) for side in ("left", "right")
            },
            slip_confidence={
                side: np.zeros(len(FINGER_NAMES), dtype=np.float32) for side in ("left", "right")
            },
            updated=updated,
        )


class HandCommandSafetyLimiter:
    """Bound residual magnitude, action range, rate, and emergency over-force."""

    def __init__(self, config: TactileResidualConfig | None = None):
        self.config = config or TactileResidualConfig()
        self.config.validate()
        self._previous: np.ndarray | None = None
        self._cooldown_remaining = 0

    def reset(self) -> None:
        self._previous = None
        self._cooldown_remaining = 0

    def apply(
        self,
        nominal: np.ndarray,
        residual: np.ndarray,
        *,
        gate: float,
        max_tactile_force: float,
    ) -> SafeHandCommand:
        nominal = np.asarray(nominal, dtype=np.float64)
        residual = np.asarray(residual, dtype=np.float64)
        reasons = []

        clipped_residual = np.clip(
            residual,
            -self.config.max_residual,
            self.config.max_residual,
        )
        if not np.allclose(clipped_residual, residual):
            reasons.append("residual_clip")
        emergency_triggered = gate > 0 and max_tactile_force >= self.config.emergency_force
        if emergency_triggered:
            emergency = np.zeros_like(clipped_residual)
            emergency[1:] = -self.config.emergency_open_delta
            clipped_residual = np.minimum(clipped_residual, emergency)
            reasons.append("emergency_force")
            if self.config.adaptive_stabilization and self.config.emergency_cooldown_enabled:
                self._cooldown_remaining = self.config.emergency_cooldown_steps
        elif (
            self.config.adaptive_stabilization
            and self.config.emergency_cooldown_enabled
            and self._cooldown_remaining > 0
        ):
            clipped_residual[1:] = np.minimum(clipped_residual[1:], 0.0)

        gated_residual = float(np.clip(gate, 0.0, 1.0)) * clipped_residual
        candidate = np.clip(nominal + gated_residual, 0.0, 1.0)
        if not np.allclose(candidate, nominal + gated_residual):
            reasons.append("action_bounds")

        if self._previous is not None:
            if (
                self.config.adaptive_stabilization
                and self.config.emergency_cooldown_enabled
                and self._cooldown_remaining > 0
                and not emergency_triggered
            ):
                cooled = candidate.copy()
                cooled[1:] = np.minimum(cooled[1:], self._previous[1:])
                cooled[1:] = np.maximum(
                    cooled[1:],
                    nominal[1:] - self.config.max_residual,
                )
                if not np.allclose(cooled, candidate):
                    reasons.append("emergency_cooldown")
                candidate = cooled
            lower = self._previous - self.config.max_action_rate
            upper = self._previous + self.config.max_action_rate
            limited = np.clip(candidate, lower, upper)
            if not np.allclose(limited, candidate):
                reasons.append("rate_limit")
            candidate = limited
        cooldown_active = (
            self.config.adaptive_stabilization
            and self.config.emergency_cooldown_enabled
            and self._cooldown_remaining > 0
        )
        if not emergency_triggered and self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
        self._previous = candidate.copy()
        return SafeHandCommand(
            command=candidate.astype(np.float64),
            residual=(candidate - nominal).astype(np.float64),
            intervened=bool(reasons),
            reasons=tuple(reasons),
            cooldown_active=cooldown_active,
        )
