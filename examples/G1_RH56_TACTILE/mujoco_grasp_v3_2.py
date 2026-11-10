# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo V3.2 grasp with simulated RH56 tactile residual feedback."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

from mujoco_cartesian_ik import GraspKinematicPlan
from mujoco_grasp_v3_1 import (
    PHASE_NAMES,
    MujocoGraspV31Config,
    _body_tilt_deg,
    _completed_phase_names,
    _render_rgb,
    _resolve_model_ids,
    _set_controls,
    _solve_grasp_plan,
    build_grasp_model,
    commands_for_phase,
    phase_at_step,
    waist_command_for_phase,
)
from mujoco_rh56_v2 import EXAMPLE_DIR, RH56_PREFIXES, MujocoRh56BuildReport
from mujoco_tactile_v3_2 import (
    FINGER_ACTION_INDICES,
    FINGER_NAMES,
    TACTILE_SENSOR_LINK_NAMES,
    FingerTactileResidualController,
    HandCommandSafetyLimiter,
    MujocoRh56TactileAdapter,
    MujocoTactileConfig,
    MujocoTactileSample,
    TactileResidualConfig,
    TactileResidualOutput,
    _force_on_object_world,
)
from mujoco_v1 import MujocoModelSummary, _configure_camera, _save_rgb, _wait_for_viewer_shutdown
import numpy as np
from rh56_joint_mapping import HandSide, Rh56PolicyToUrdfMapper
from tactile_state_shadow import (
    TactileStateShadowConfig,
    TactileStateShadowOutput,
    TactileStateShadowRuntime,
)


DEFAULT_GENERATED_SCENE_PATH = EXAMPLE_DIR / "outputs" / "generated" / "g1_rh56_grasp_v3_2.xml"
DEFAULT_REPORT_PATH = EXAMPLE_DIR / "outputs" / "mujoco_grasp_v3_2_report.json"
DEFAULT_TRACE_PATH = EXAMPLE_DIR / "outputs" / "mujoco_grasp_v3_2_log.npz"
DEFAULT_SNAPSHOT_PATH = EXAMPLE_DIR / "outputs" / "mujoco_grasp_v3_2_snapshot.png"
CONTACT_FORCE_THRESHOLD_N = 0.05
SLIP_SPEED_THRESHOLD_MPS = 0.005
CONTACT_PROBE_STAGE_NAMES = ("inactive", "release", "released", "recontact", "recovery")


@dataclass(frozen=True)
class MujocoGraspV32Config(MujocoGraspV31Config):
    """V3.1 task plus contact-derived tactile residual tuning."""

    generated_scene_path: Path = DEFAULT_GENERATED_SCENE_PATH
    snapshot_path: Path | None = DEFAULT_SNAPSHOT_PATH
    trace_path: Path | None = DEFAULT_TRACE_PATH
    tactile_force_scale: float = 0.08
    tactile_force_clip: float = 1.0
    tactile_smoothing: float = 0.75
    include_structural_contacts: bool = True
    tactile_noise_std: float = 0.0
    tactile_delay_steps: int = 0
    tactile_seed: int = 0
    residual_enabled: bool = True
    tactile_history_length: int = 10
    residual_control_decimation: int = 5
    gate_on_threshold: float = 0.04
    gate_off_threshold: float = 0.005
    gate_release_updates: int = 5
    target_force_low: float = 0.015
    target_force_high: float = 0.75
    rapid_rise_threshold: float = 0.06
    slip_drop_threshold: float = 0.05
    unstable_std_threshold: float = 0.18
    residual_close_delta: float = 0.004
    residual_open_delta: float = 0.008
    slip_close_delta: float = 0.008
    max_residual: float = 0.02
    max_hand_action_rate: float = 0.01
    emergency_force: float = 0.98
    emergency_open_delta: float = 0.02
    adaptive_stabilization_enabled: bool = False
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
    block_positive_thumb_residual: bool = False
    tactile_state_shadow_checkpoint: Path | None = None
    tactile_state_shadow_device: str = "cpu"
    tactile_state_shadow_inference_decimation: int = 5
    contact_probe_finger: str | None = None
    contact_probe_cycles: int = 0
    contact_probe_start_step: int = 100
    contact_probe_release_delta: float = 0.3
    contact_probe_recovery_close_delta: float = 0.0
    contact_probe_release_steps: int = 80
    contact_probe_released_steps: int = 80
    contact_probe_recontact_steps: int = 120
    contact_probe_recovery_steps: int = 180

    def tactile_config(self) -> MujocoTactileConfig:
        return MujocoTactileConfig(
            force_scale=self.tactile_force_scale,
            force_clip=self.tactile_force_clip,
            smoothing=self.tactile_smoothing,
            include_structural_contacts=self.include_structural_contacts,
            noise_std=self.tactile_noise_std,
            delay_steps=self.tactile_delay_steps,
            seed=self.tactile_seed,
        )

    def residual_config(self) -> TactileResidualConfig:
        return TactileResidualConfig(
            history_length=self.tactile_history_length,
            control_decimation=self.residual_control_decimation,
            gate_on_threshold=self.gate_on_threshold,
            gate_off_threshold=self.gate_off_threshold,
            gate_release_updates=self.gate_release_updates,
            target_force_low=self.target_force_low,
            target_force_high=self.target_force_high,
            rapid_rise_threshold=self.rapid_rise_threshold,
            slip_drop_threshold=self.slip_drop_threshold,
            unstable_std_threshold=self.unstable_std_threshold,
            close_delta=self.residual_close_delta,
            open_delta=self.residual_open_delta,
            slip_close_delta=self.slip_close_delta,
            max_residual=self.max_residual,
            max_action_rate=self.max_hand_action_rate,
            emergency_force=self.emergency_force,
            emergency_open_delta=self.emergency_open_delta,
            adaptive_stabilization=self.adaptive_stabilization_enabled,
            adaptive_gain_enabled=self.adaptive_gain_enabled,
            slip_hysteresis_enabled=self.slip_hysteresis_enabled,
            emergency_cooldown_enabled=self.emergency_cooldown_enabled,
            adaptive_gain_min=self.adaptive_gain_min,
            adaptive_std_start=self.adaptive_std_start,
            adaptive_std_full=self.adaptive_std_full,
            slip_confirm_updates=self.slip_confirm_updates,
            slip_release_updates=self.slip_release_updates,
            slip_release_slope=self.slip_release_slope,
            emergency_cooldown_steps=self.emergency_cooldown_steps,
            slip_confidence_enabled=self.slip_confidence_enabled,
            slip_ratio_onset=self.slip_ratio_onset,
            slip_ratio_full=self.slip_ratio_full,
            slip_confidence_threshold=self.slip_confidence_threshold,
            slip_confidence_release_smoothing=self.slip_confidence_release_smoothing,
            slip_ratio_min_normal_force=self.slip_ratio_min_normal_force,
        )

    def validate(self) -> None:
        super().validate()
        self.tactile_config().validate()
        self.residual_config().validate()
        if self.tactile_state_shadow_inference_decimation <= 0:
            raise ValueError("Tactile-state shadow inference decimation must be positive")
        if not self.tactile_state_shadow_device.strip():
            raise ValueError("Tactile-state shadow device must not be empty")
        if self.tactile_state_shadow_checkpoint is not None:
            TactileStateShadowConfig(
                checkpoint_path=Path(self.tactile_state_shadow_checkpoint),
                device=self.tactile_state_shadow_device,
                inference_decimation=self.tactile_state_shadow_inference_decimation,
            ).validate()
        if self.contact_probe_finger is not None and self.contact_probe_finger not in FINGER_NAMES:
            raise ValueError(f"contact_probe_finger must be one of {FINGER_NAMES}")
        if self.contact_probe_cycles < 0 or self.contact_probe_start_step < 0:
            raise ValueError("contact probe cycles and start step must be non-negative")
        if self.contact_probe_finger is None and self.contact_probe_cycles != 0:
            raise ValueError("contact_probe_cycles requires contact_probe_finger")
        if self.contact_probe_finger is not None and self.contact_probe_cycles <= 0:
            raise ValueError("contact_probe_finger requires positive contact_probe_cycles")
        if not 0 < self.contact_probe_release_delta <= 1:
            raise ValueError("contact_probe_release_delta must be in (0, 1]")
        if not 0 <= self.contact_probe_recovery_close_delta <= 1:
            raise ValueError("contact_probe_recovery_close_delta must be in [0, 1]")
        probe_stage_steps = (
            self.contact_probe_release_steps,
            self.contact_probe_released_steps,
            self.contact_probe_recontact_steps,
            self.contact_probe_recovery_steps,
        )
        if any(steps <= 0 for steps in probe_stage_steps):
            raise ValueError("contact probe stage lengths must be positive")
        if self.contact_probe_finger is not None:
            required_hold_steps = self.contact_probe_start_step + self.contact_probe_cycles * sum(
                probe_stage_steps
            )
            if required_hold_steps > self.hold_steps:
                raise ValueError(
                    "contact probe schedule requires "
                    f"{required_hold_steps} hold steps, but hold_steps={self.hold_steps}"
                )


@dataclass(frozen=True)
class MujocoGraspV32Result:
    mujoco_version: str
    model: MujocoModelSummary
    build: MujocoRh56BuildReport
    completed_steps: int
    completed_phases: tuple[str, ...]
    simulation_time_s: float
    wall_time_s: float
    state_finite: bool
    simulation_stable: bool
    torso_tilt_deg: float
    residual_enabled: bool
    grasp_success: bool
    dropped_after_lift: bool
    initial_object_position: tuple[float, float, float]
    final_object_position: tuple[float, float, float]
    max_bottom_clearance: float
    final_bottom_clearance: float
    hold_lifted_fraction: float
    hold_tactile_contact_fraction: float
    peak_raw_normal_force: float
    peak_normalized_tactile: float
    hold_mean_normalized_tactile: float
    hold_normalized_tactile_std: float
    hold_finger_force_mean: tuple[float, ...]
    hold_final_vertical_drift_relative_to_hand: float
    hold_max_downward_slip_relative_to_hand: float
    hold_mean_thumb_vertical_force: float
    hold_peak_thumb_downward_force: float
    hold_axis_tilt_change_deg: float
    hold_mean_hand_torque_norm: float
    hold_contact_collapse_time_s: float
    time_to_drop_after_lift_s: float
    right_gate_active_fraction: float
    residual_active_steps: int
    max_abs_residual: float
    safety_intervention_steps: int
    safety_cooldown_steps: int
    slip_event_steps: int
    high_slip_confidence_steps: int
    mean_slip_confidence: float
    peak_slip_confidence: float
    mean_adaptive_gain: float
    tactile_state_shadow_enabled: bool
    tactile_state_shadow_checkpoint: str | None
    tactile_state_shadow_history_length: int
    tactile_state_shadow_ready_steps: int
    tactile_state_shadow_inference_count: int
    tactile_state_shadow_mean_inference_ms: float
    tactile_state_shadow_max_inference_ms: float
    mapped_right_contact_steps: int
    final_right_arm_error: float
    final_waist_yaw_error: float
    ik_pregrasp_position_error: float
    ik_pregrasp_orientation_error_deg: float
    ik_final_position_error: float
    ik_final_orientation_error_deg: float
    ik_min_elbow_torso_distance: float
    ik_min_wrist_table_clearance: float
    ik_pregrasp_waist_yaw: float
    tactile_channel_names: tuple[str, ...]
    finger_names: tuple[str, ...]
    render_shape: tuple[int, int, int] | None
    render_std: float | None
    snapshot_path: str | None
    trace_path: str | None
    gui: bool
    gl_backend: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["build"]["stock_hands_removed"] = self.build.stock_hands_removed
        return payload


@dataclass
class _TactileTrace:
    time_s: list[float]
    phase_index: list[int]
    object_position: list[np.ndarray]
    object_velocity: list[np.ndarray]
    left_hand_position: list[np.ndarray]
    left_hand_rotation: list[np.ndarray]
    right_hand_position: list[np.ndarray]
    right_hand_rotation: list[np.ndarray]
    object_left_hand_offset_world: list[np.ndarray]
    object_left_hand_offset_velocity_world: list[np.ndarray]
    object_position_in_left_hand: list[np.ndarray]
    object_velocity_in_left_hand: list[np.ndarray]
    object_rotation_in_left_hand: list[np.ndarray]
    object_right_hand_offset_world: list[np.ndarray]
    object_right_hand_offset_velocity_world: list[np.ndarray]
    object_position_in_right_hand: list[np.ndarray]
    object_velocity_in_right_hand: list[np.ndarray]
    object_rotation_in_right_hand: list[np.ndarray]
    arm_command: list[np.ndarray]
    arm_position: list[np.ndarray]
    waist_yaw_command: list[float]
    waist_yaw_position: list[float]
    left_hand_joint_position: list[np.ndarray]
    right_hand_joint_position: list[np.ndarray]
    left_hand_joint_velocity: list[np.ndarray]
    right_hand_joint_velocity: list[np.ndarray]
    nominal_hand_command: list[np.ndarray]
    contact_probe_stage: list[int]
    contact_probe_cycle: list[int]
    residual_command: list[np.ndarray]
    corrected_hand_command: list[np.ndarray]
    left_tactile: list[np.ndarray]
    right_tactile: list[np.ndarray]
    left_raw_normal: list[np.ndarray]
    right_raw_normal: list[np.ndarray]
    left_raw_tangent: list[np.ndarray]
    right_raw_tangent: list[np.ndarray]
    left_raw_tangential_speed: list[np.ndarray]
    right_raw_tangential_speed: list[np.ndarray]
    left_tactile_validity: list[np.ndarray]
    right_tactile_validity: list[np.ndarray]
    left_sensor_health: list[np.ndarray]
    right_sensor_health: list[np.ndarray]
    left_gate: list[float]
    right_gate: list[float]
    right_group_force: list[np.ndarray]
    right_group_slope: list[np.ndarray]
    right_group_std: list[np.ndarray]
    right_slip: list[np.ndarray]
    right_tangent_normal_ratio: list[np.ndarray]
    right_slip_confidence: list[np.ndarray]
    right_adaptive_gain: list[np.ndarray]
    left_finger_normal_force: list[np.ndarray]
    right_finger_normal_force: list[np.ndarray]
    left_finger_tangential_force: list[np.ndarray]
    right_finger_tangential_force: list[np.ndarray]
    left_finger_tangential_speed: list[np.ndarray]
    right_finger_tangential_speed: list[np.ndarray]
    left_finger_contact_count: list[np.ndarray]
    right_finger_contact_count: list[np.ndarray]
    left_finger_contact: list[np.ndarray]
    right_finger_contact: list[np.ndarray]
    left_finger_slip: list[np.ndarray]
    right_finger_slip: list[np.ndarray]
    left_finger_force_world: list[np.ndarray]
    right_finger_force_world: list[np.ndarray]
    left_finger_force_hand: list[np.ndarray]
    right_finger_force_hand: list[np.ndarray]
    left_hand_force_world: list[np.ndarray]
    right_hand_force_world: list[np.ndarray]
    left_hand_torque_world: list[np.ndarray]
    right_hand_torque_world: list[np.ndarray]
    mapped_left_contacts: list[int]
    mapped_right_contacts: list[int]
    all_left_contacts: list[int]
    all_right_contacts: list[int]
    all_left_normal_force: list[float]
    all_right_normal_force: list[float]
    controller_updated: list[bool]
    safety_intervened: list[bool]
    safety_cooldown_active: list[bool]
    shadow_ready: list[bool]
    shadow_updated: list[bool]
    shadow_inference_latency_ms: list[float]
    shadow_latent: list[np.ndarray]
    shadow_normal_force: list[np.ndarray]
    shadow_tangential_force: list[np.ndarray]
    shadow_force_uncertainty: list[np.ndarray]
    shadow_contact_probability: list[np.ndarray]
    shadow_slip_probability: list[np.ndarray]
    shadow_sensor_health_probability: list[np.ndarray]
    shadow_stability_probability: list[np.ndarray]
    shadow_valid_fraction: list[np.ndarray]
    shadow_contact_state: list[np.ndarray]
    shadow_slip_state: list[np.ndarray]


@dataclass
class _RuntimeState:
    sample: MujocoTactileSample
    trace: _TactileTrace
    hand_truth_ids: _HandTruthIds
    hand_mappers: dict[HandSide, Rh56PolicyToUrdfMapper]
    max_object_height: float
    shadow_runtime: TactileStateShadowRuntime | None = None
    completed_steps: int = 0


@dataclass(frozen=True)
class _HandTruthIds:
    body_ids: dict[HandSide, frozenset[int]]
    base_body_ids: dict[HandSide, int]
    qpos_addresses: dict[HandSide, np.ndarray]
    dof_addresses: dict[HandSide, np.ndarray]


def run_mujoco_grasp_v3_2(config: MujocoGraspV32Config) -> MujocoGraspV32Result:
    """Run the V3.1 task with tactile extraction and bounded hand residuals."""
    config.validate()
    os.environ["MUJOCO_GL"] = config.gl_backend
    mujoco, model, summary, build = build_grasp_model(
        config,
        model_name="g1_29dof_rh56_grasp_v3_2",
    )
    data = mujoco.MjData(model)
    ids = _resolve_model_ids(mujoco, model)
    hand_mappers = {side: Rh56PolicyToUrdfMapper(side) for side in ("left", "right")}
    hand_truth_ids = _resolve_hand_truth_ids(mujoco, model, hand_mappers)
    kinematic_plan = _solve_grasp_plan(mujoco, model, ids, config)
    mujoco.mj_forward(model, data)

    tactile_adapter = MujocoRh56TactileAdapter(
        mujoco,
        model,
        ids.object_geom_ids,
        config.tactile_config(),
    )
    residual_controller = FingerTactileResidualController(config.residual_config())
    safety_limiter = HandCommandSafetyLimiter(config.residual_config())
    initial_object_position = data.qpos[
        ids.object_qpos_address : ids.object_qpos_address + 3
    ].copy()
    shadow_runtime = None
    if config.tactile_state_shadow_checkpoint is not None:
        shadow_runtime = TactileStateShadowRuntime.from_checkpoint(
            TactileStateShadowConfig(
                checkpoint_path=Path(config.tactile_state_shadow_checkpoint),
                device=config.tactile_state_shadow_device,
                inference_decimation=config.tactile_state_shadow_inference_decimation,
            )
        )
    runtime = _RuntimeState(
        sample=tactile_adapter.read(data),
        trace=_new_trace(),
        hand_truth_ids=hand_truth_ids,
        hand_mappers=hand_mappers,
        max_object_height=float(initial_object_position[2]),
        shadow_runtime=shadow_runtime,
    )

    wall_start = time.perf_counter()
    if config.gui:
        _run_gui(
            mujoco,
            model,
            data,
            ids,
            config,
            kinematic_plan,
            tactile_adapter,
            residual_controller,
            safety_limiter,
            runtime,
        )
    else:
        for step in range(config.total_steps):
            _simulate_step(
                mujoco,
                model,
                data,
                ids,
                config,
                kinematic_plan,
                tactile_adapter,
                residual_controller,
                safety_limiter,
                runtime,
                step,
            )
    wall_time_s = time.perf_counter() - wall_start

    trace_path = None
    if config.trace_path is not None:
        trace_path = str(
            save_tactile_grasp_trace(
                config.trace_path,
                runtime.trace,
                config=config,
                shadow_runtime=runtime.shadow_runtime,
            )
        )

    render_shape = None
    render_std = None
    snapshot_path = None
    if config.render_snapshot and not config.gui:
        image = _render_rgb(mujoco, model, data, config)
        render_shape = tuple(int(value) for value in image.shape)
        render_std = float(np.std(image))
        if config.snapshot_path is not None:
            snapshot_path = str(_save_rgb(config.snapshot_path, image))

    trace = runtime.trace
    phase_indices = np.asarray(trace.phase_index)
    hold_mask = phase_indices == PHASE_NAMES.index("hold")
    object_position = np.asarray(trace.object_position)
    object_z = object_position[:, 2]
    right_tactile = np.asarray(trace.right_tactile)
    right_gate = np.asarray(trace.right_gate)
    right_group_force = np.asarray(trace.right_group_force)
    object_hand_offset_world = np.asarray(trace.object_right_hand_offset_world)
    object_rotation_in_right_hand = np.asarray(trace.object_rotation_in_right_hand)
    right_finger_force_world = np.asarray(trace.right_finger_force_world)
    right_hand_torque_world = np.asarray(trace.right_hand_torque_world)
    mapped_contacts = np.asarray(trace.mapped_right_contacts)
    time_s = np.asarray(trace.time_s)
    object_half_height = config.object_half_size[2]
    lift_threshold = config.table_height + object_half_height + config.min_lift_clearance
    sustained_steps = max(1, int(round(0.05 / float(model.opt.timestep))))
    if np.any(hold_mask):
        hold_times = time_s[hold_mask]
        hold_lifted_fraction = float(np.mean(object_z[hold_mask] >= lift_threshold))
        hold_contact_fraction = float(np.mean(mapped_contacts[hold_mask] > 0))
        hold_channel_max = np.max(right_tactile[hold_mask], axis=1)
        hold_mean_tactile = float(np.mean(hold_channel_max))
        hold_tactile_std = float(np.std(hold_channel_max))
        hold_finger_force_mean = tuple(
            float(value) for value in np.mean(right_group_force[hold_mask], axis=0)
        )
        hold_vertical_offset = object_hand_offset_world[hold_mask, 2]
        hold_final_vertical_drift = float(hold_vertical_offset[-1] - hold_vertical_offset[0])
        hold_max_downward_slip = float(
            max(0.0, hold_vertical_offset[0] - np.min(hold_vertical_offset))
        )
        hold_thumb_vertical_force = right_finger_force_world[hold_mask, 0, 2]
        hold_mean_thumb_vertical_force = float(np.mean(hold_thumb_vertical_force))
        hold_peak_thumb_downward_force = float(max(0.0, -np.min(hold_thumb_vertical_force)))
        hold_rotations = object_rotation_in_right_hand[hold_mask]
        start_axis = hold_rotations[0, :, 2]
        final_axis = hold_rotations[-1, :, 2]
        hold_axis_tilt_change_deg = float(
            np.degrees(np.arccos(np.clip(np.dot(start_axis, final_axis), -1.0, 1.0)))
        )
        hold_mean_hand_torque_norm = float(
            np.mean(np.linalg.norm(right_hand_torque_world[hold_mask], axis=1))
        )
        collapse_index = _first_sustained_true(
            mapped_contacts[hold_mask] <= 0,
            sustained_steps,
        )
        hold_contact_collapse_time_s = (
            float(hold_times[collapse_index] - hold_times[0])
            if collapse_index is not None
            else math.nan
        )
    else:
        hold_lifted_fraction = 0.0
        hold_contact_fraction = 0.0
        hold_mean_tactile = 0.0
        hold_tactile_std = 0.0
        hold_finger_force_mean = tuple(0.0 for _ in FINGER_NAMES)
        hold_final_vertical_drift = 0.0
        hold_max_downward_slip = 0.0
        hold_mean_thumb_vertical_force = 0.0
        hold_peak_thumb_downward_force = 0.0
        hold_axis_tilt_change_deg = math.nan
        hold_mean_hand_torque_norm = math.nan
        hold_contact_collapse_time_s = math.nan

    lifted_indices = np.flatnonzero(object_z >= lift_threshold)
    time_to_drop_after_lift_s = math.nan
    if lifted_indices.size:
        first_lifted = int(lifted_indices[0])
        drop_index = _first_sustained_true(
            object_z[first_lifted:] < lift_threshold,
            sustained_steps,
        )
        if drop_index is not None:
            absolute_drop_index = first_lifted + drop_index
            time_to_drop_after_lift_s = float(time_s[absolute_drop_index] - time_s[first_lifted])

    final_object_position = data.qpos[ids.object_qpos_address : ids.object_qpos_address + 3].copy()
    grasp_success = (
        hold_lifted_fraction >= config.min_hold_success_fraction and hold_contact_fraction > 0.0
    )
    lifted_once = runtime.max_object_height >= lift_threshold
    final_lifted = float(final_object_position[2]) >= lift_threshold
    state_finite = all(
        np.all(np.isfinite(values))
        for values in (
            data.qpos,
            data.qvel,
            data.qacc,
            data.ctrl,
            right_tactile,
        )
    )
    expected_time = runtime.completed_steps * float(model.opt.timestep)
    simulation_stable = state_finite and np.isclose(
        float(data.time),
        expected_time,
        rtol=1e-5,
        atol=float(model.opt.timestep) * 0.5,
    )
    residual_commands = np.asarray(trace.residual_command)
    right_slip = np.asarray(trace.right_slip)
    right_slip_confidence = np.asarray(trace.right_slip_confidence)
    right_adaptive_gain = np.asarray(trace.right_adaptive_gain)
    gate_mask = right_gate > 0
    mean_slip_confidence = (
        float(np.mean(right_slip_confidence[gate_mask])) if np.any(gate_mask) else 0.0
    )
    arm_actual = data.qpos[ids.right_arm_qpos_addresses]
    waist_joint_id = ids.g1_joint_ids["waist_yaw_joint"]
    waist_actual = float(data.qpos[model.jnt_qposadr[waist_joint_id]])
    return MujocoGraspV32Result(
        mujoco_version=str(mujoco.__version__),
        model=summary,
        build=build,
        completed_steps=runtime.completed_steps,
        completed_phases=tuple(_completed_phase_names(config, runtime.completed_steps)),
        simulation_time_s=float(data.time),
        wall_time_s=wall_time_s,
        state_finite=bool(state_finite),
        simulation_stable=bool(simulation_stable),
        torso_tilt_deg=_body_tilt_deg(mujoco, model, data, "torso_link"),
        residual_enabled=config.residual_enabled,
        grasp_success=bool(grasp_success),
        dropped_after_lift=bool(lifted_once and not final_lifted),
        initial_object_position=tuple(float(value) for value in initial_object_position),
        final_object_position=tuple(float(value) for value in final_object_position),
        max_bottom_clearance=runtime.max_object_height - object_half_height - config.table_height,
        final_bottom_clearance=float(final_object_position[2])
        - object_half_height
        - config.table_height,
        hold_lifted_fraction=hold_lifted_fraction,
        hold_tactile_contact_fraction=hold_contact_fraction,
        peak_raw_normal_force=float(
            np.max(np.sum(np.asarray(trace.right_raw_normal), axis=1), initial=0.0)
        ),
        peak_normalized_tactile=float(np.max(right_tactile, initial=0.0)),
        hold_mean_normalized_tactile=hold_mean_tactile,
        hold_normalized_tactile_std=hold_tactile_std,
        hold_finger_force_mean=hold_finger_force_mean,
        hold_final_vertical_drift_relative_to_hand=hold_final_vertical_drift,
        hold_max_downward_slip_relative_to_hand=hold_max_downward_slip,
        hold_mean_thumb_vertical_force=hold_mean_thumb_vertical_force,
        hold_peak_thumb_downward_force=hold_peak_thumb_downward_force,
        hold_axis_tilt_change_deg=hold_axis_tilt_change_deg,
        hold_mean_hand_torque_norm=hold_mean_hand_torque_norm,
        hold_contact_collapse_time_s=hold_contact_collapse_time_s,
        time_to_drop_after_lift_s=time_to_drop_after_lift_s,
        right_gate_active_fraction=float(np.mean(right_gate > 0)),
        residual_active_steps=int(np.sum(np.max(np.abs(residual_commands), axis=1) > 0)),
        max_abs_residual=float(np.max(np.abs(residual_commands), initial=0.0)),
        safety_intervention_steps=int(np.sum(trace.safety_intervened)),
        safety_cooldown_steps=int(np.sum(trace.safety_cooldown_active)),
        slip_event_steps=int(np.sum(np.any(right_slip, axis=1))),
        high_slip_confidence_steps=int(
            np.sum(
                np.any(
                    right_slip_confidence >= config.slip_confidence_threshold,
                    axis=1,
                )
            )
        ),
        mean_slip_confidence=mean_slip_confidence,
        peak_slip_confidence=float(np.max(right_slip_confidence, initial=0.0)),
        mean_adaptive_gain=float(np.mean(right_adaptive_gain)),
        tactile_state_shadow_enabled=shadow_runtime is not None,
        tactile_state_shadow_checkpoint=(
            str(Path(config.tactile_state_shadow_checkpoint).resolve())
            if config.tactile_state_shadow_checkpoint is not None
            else None
        ),
        tactile_state_shadow_history_length=(
            shadow_runtime.history_length if shadow_runtime is not None else 0
        ),
        tactile_state_shadow_ready_steps=int(np.sum(trace.shadow_ready)),
        tactile_state_shadow_inference_count=(
            shadow_runtime.inference_count if shadow_runtime is not None else 0
        ),
        tactile_state_shadow_mean_inference_ms=(
            shadow_runtime.mean_inference_latency_ms if shadow_runtime is not None else 0.0
        ),
        tactile_state_shadow_max_inference_ms=(
            shadow_runtime.max_inference_latency_ms if shadow_runtime is not None else 0.0
        ),
        mapped_right_contact_steps=int(np.sum(mapped_contacts > 0)),
        final_right_arm_error=float(
            np.max(np.abs(kinematic_plan.lift_arm_waypoints[-1] - arm_actual))
        ),
        final_waist_yaw_error=abs(
            float(kinematic_plan.lift_waist_yaw_waypoints[-1]) - waist_actual
        ),
        ik_pregrasp_position_error=kinematic_plan.pregrasp_position_error,
        ik_pregrasp_orientation_error_deg=kinematic_plan.pregrasp_orientation_error_deg,
        ik_final_position_error=kinematic_plan.final_position_error,
        ik_final_orientation_error_deg=kinematic_plan.final_orientation_error_deg,
        ik_min_elbow_torso_distance=kinematic_plan.minimum_elbow_torso_distance,
        ik_min_wrist_table_clearance=kinematic_plan.minimum_wrist_table_clearance,
        ik_pregrasp_waist_yaw=kinematic_plan.pregrasp_waist_yaw,
        tactile_channel_names=TACTILE_SENSOR_LINK_NAMES,
        finger_names=FINGER_NAMES,
        render_shape=render_shape,
        render_std=render_std,
        snapshot_path=snapshot_path,
        trace_path=trace_path,
        gui=config.gui,
        gl_backend=config.gl_backend,
    )


def save_tactile_grasp_trace(
    path: str | Path,
    trace: _TactileTrace,
    *,
    config: MujocoGraspV32Config,
    shadow_runtime: TactileStateShadowRuntime | None = None,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    shadow_thresholds = (
        shadow_runtime.decision_thresholds
        if shadow_runtime is not None
        else {
            "contact": np.full((2, len(FINGER_NAMES)), 0.5, dtype=np.float32),
            "slip": np.full((2, len(FINGER_NAMES)), 0.5, dtype=np.float32),
        }
    )
    shadow_dataset_config = shadow_runtime.dataset_config if shadow_runtime is not None else {}
    np.savez_compressed(
        output,
        trace_schema_version=np.asarray(4, dtype=np.int16),
        hand_order=np.asarray(("left", "right")),
        contact_force_threshold_n=np.asarray(CONTACT_FORCE_THRESHOLD_N, dtype=np.float32),
        slip_speed_threshold_mps=np.asarray(SLIP_SPEED_THRESHOLD_MPS, dtype=np.float32),
        time_s=np.asarray(trace.time_s, dtype=np.float64),
        phase_index=np.asarray(trace.phase_index, dtype=np.int8),
        phase_names=np.asarray(PHASE_NAMES),
        finger_names=np.asarray(FINGER_NAMES),
        tactile_channel_names=np.asarray(TACTILE_SENSOR_LINK_NAMES),
        object_position=np.asarray(trace.object_position, dtype=np.float64),
        object_velocity=np.asarray(trace.object_velocity, dtype=np.float64),
        left_hand_position=np.asarray(trace.left_hand_position, dtype=np.float64),
        left_hand_rotation=np.asarray(trace.left_hand_rotation, dtype=np.float64),
        right_hand_position=np.asarray(trace.right_hand_position, dtype=np.float64),
        right_hand_rotation=np.asarray(trace.right_hand_rotation, dtype=np.float64),
        object_left_hand_offset_world=np.asarray(
            trace.object_left_hand_offset_world,
            dtype=np.float64,
        ),
        object_left_hand_offset_velocity_world=np.asarray(
            trace.object_left_hand_offset_velocity_world,
            dtype=np.float64,
        ),
        object_position_in_left_hand=np.asarray(
            trace.object_position_in_left_hand,
            dtype=np.float64,
        ),
        object_velocity_in_left_hand=np.asarray(
            trace.object_velocity_in_left_hand,
            dtype=np.float64,
        ),
        object_rotation_in_left_hand=np.asarray(
            trace.object_rotation_in_left_hand,
            dtype=np.float64,
        ),
        object_right_hand_offset_world=np.asarray(
            trace.object_right_hand_offset_world,
            dtype=np.float64,
        ),
        object_right_hand_offset_velocity_world=np.asarray(
            trace.object_right_hand_offset_velocity_world,
            dtype=np.float64,
        ),
        object_position_in_right_hand=np.asarray(
            trace.object_position_in_right_hand,
            dtype=np.float64,
        ),
        object_velocity_in_right_hand=np.asarray(
            trace.object_velocity_in_right_hand,
            dtype=np.float64,
        ),
        object_rotation_in_right_hand=np.asarray(
            trace.object_rotation_in_right_hand,
            dtype=np.float64,
        ),
        arm_command=np.asarray(trace.arm_command, dtype=np.float64),
        arm_position=np.asarray(trace.arm_position, dtype=np.float64),
        waist_yaw_command=np.asarray(trace.waist_yaw_command, dtype=np.float64),
        waist_yaw_position=np.asarray(trace.waist_yaw_position, dtype=np.float64),
        left_hand_joint_position=np.asarray(trace.left_hand_joint_position, dtype=np.float32),
        right_hand_joint_position=np.asarray(trace.right_hand_joint_position, dtype=np.float32),
        left_hand_joint_velocity=np.asarray(trace.left_hand_joint_velocity, dtype=np.float32),
        right_hand_joint_velocity=np.asarray(trace.right_hand_joint_velocity, dtype=np.float32),
        nominal_hand_command=np.asarray(trace.nominal_hand_command, dtype=np.float64),
        contact_probe_stage=np.asarray(trace.contact_probe_stage, dtype=np.int8),
        contact_probe_stage_names=np.asarray(CONTACT_PROBE_STAGE_NAMES),
        contact_probe_cycle=np.asarray(trace.contact_probe_cycle, dtype=np.int16),
        contact_probe_finger=np.asarray(config.contact_probe_finger or ""),
        contact_probe_cycles=np.asarray(config.contact_probe_cycles, dtype=np.int16),
        contact_probe_release_delta=np.asarray(
            config.contact_probe_release_delta, dtype=np.float32
        ),
        contact_probe_recovery_close_delta=np.asarray(
            config.contact_probe_recovery_close_delta, dtype=np.float32
        ),
        residual_command=np.asarray(trace.residual_command, dtype=np.float64),
        corrected_hand_command=np.asarray(trace.corrected_hand_command, dtype=np.float64),
        left_tactile=np.asarray(trace.left_tactile, dtype=np.float32),
        right_tactile=np.asarray(trace.right_tactile, dtype=np.float32),
        left_raw_normal=np.asarray(trace.left_raw_normal, dtype=np.float32),
        right_raw_normal=np.asarray(trace.right_raw_normal, dtype=np.float32),
        left_raw_tangent=np.asarray(trace.left_raw_tangent, dtype=np.float32),
        right_raw_tangent=np.asarray(trace.right_raw_tangent, dtype=np.float32),
        left_raw_tangential_speed=np.asarray(
            trace.left_raw_tangential_speed,
            dtype=np.float32,
        ),
        right_raw_tangential_speed=np.asarray(
            trace.right_raw_tangential_speed,
            dtype=np.float32,
        ),
        left_tactile_validity=np.asarray(trace.left_tactile_validity, dtype=bool),
        right_tactile_validity=np.asarray(trace.right_tactile_validity, dtype=bool),
        left_sensor_health=np.asarray(trace.left_sensor_health, dtype=np.float32),
        right_sensor_health=np.asarray(trace.right_sensor_health, dtype=np.float32),
        left_gate=np.asarray(trace.left_gate, dtype=np.float32),
        right_gate=np.asarray(trace.right_gate, dtype=np.float32),
        right_group_force=np.asarray(trace.right_group_force, dtype=np.float32),
        right_group_slope=np.asarray(trace.right_group_slope, dtype=np.float32),
        right_group_std=np.asarray(trace.right_group_std, dtype=np.float32),
        right_slip=np.asarray(trace.right_slip, dtype=bool),
        right_tangent_normal_ratio=np.asarray(
            trace.right_tangent_normal_ratio,
            dtype=np.float32,
        ),
        right_slip_confidence=np.asarray(trace.right_slip_confidence, dtype=np.float32),
        right_adaptive_gain=np.asarray(trace.right_adaptive_gain, dtype=np.float32),
        left_finger_normal_force=np.asarray(trace.left_finger_normal_force, dtype=np.float32),
        right_finger_normal_force=np.asarray(
            trace.right_finger_normal_force,
            dtype=np.float32,
        ),
        left_finger_tangential_force=np.asarray(
            trace.left_finger_tangential_force,
            dtype=np.float32,
        ),
        right_finger_tangential_force=np.asarray(
            trace.right_finger_tangential_force,
            dtype=np.float32,
        ),
        left_finger_tangential_speed=np.asarray(
            trace.left_finger_tangential_speed,
            dtype=np.float32,
        ),
        right_finger_tangential_speed=np.asarray(
            trace.right_finger_tangential_speed,
            dtype=np.float32,
        ),
        left_finger_contact_count=np.asarray(
            trace.left_finger_contact_count,
            dtype=np.int16,
        ),
        right_finger_contact_count=np.asarray(
            trace.right_finger_contact_count,
            dtype=np.int16,
        ),
        left_finger_contact=np.asarray(trace.left_finger_contact, dtype=bool),
        right_finger_contact=np.asarray(trace.right_finger_contact, dtype=bool),
        left_finger_slip=np.asarray(trace.left_finger_slip, dtype=bool),
        right_finger_slip=np.asarray(trace.right_finger_slip, dtype=bool),
        left_finger_force_world=np.asarray(trace.left_finger_force_world, dtype=np.float32),
        right_finger_force_world=np.asarray(trace.right_finger_force_world, dtype=np.float32),
        left_finger_force_hand=np.asarray(trace.left_finger_force_hand, dtype=np.float32),
        right_finger_force_hand=np.asarray(trace.right_finger_force_hand, dtype=np.float32),
        left_hand_force_world=np.asarray(trace.left_hand_force_world, dtype=np.float32),
        right_hand_force_world=np.asarray(trace.right_hand_force_world, dtype=np.float32),
        left_hand_torque_world=np.asarray(trace.left_hand_torque_world, dtype=np.float32),
        right_hand_torque_world=np.asarray(trace.right_hand_torque_world, dtype=np.float32),
        mapped_left_contacts=np.asarray(trace.mapped_left_contacts, dtype=np.int16),
        mapped_right_contacts=np.asarray(trace.mapped_right_contacts, dtype=np.int16),
        all_left_contacts=np.asarray(trace.all_left_contacts, dtype=np.int16),
        all_right_contacts=np.asarray(trace.all_right_contacts, dtype=np.int16),
        all_left_normal_force=np.asarray(trace.all_left_normal_force, dtype=np.float32),
        all_right_normal_force=np.asarray(trace.all_right_normal_force, dtype=np.float32),
        controller_updated=np.asarray(trace.controller_updated, dtype=bool),
        safety_intervened=np.asarray(trace.safety_intervened, dtype=bool),
        safety_cooldown_active=np.asarray(trace.safety_cooldown_active, dtype=bool),
        tactile_state_shadow_enabled=np.asarray(shadow_runtime is not None, dtype=bool),
        tactile_state_shadow_checkpoint=np.asarray(
            str(Path(shadow_runtime.config.checkpoint_path).resolve())
            if shadow_runtime is not None
            else ""
        ),
        tactile_state_shadow_checkpoint_schema_version=np.asarray(
            shadow_runtime.checkpoint_schema_version if shadow_runtime is not None else 0,
            dtype=np.int16,
        ),
        tactile_state_shadow_history_length=np.asarray(
            shadow_runtime.history_length if shadow_runtime is not None else 0,
            dtype=np.int16,
        ),
        tactile_state_shadow_inference_decimation=np.asarray(
            shadow_runtime.config.inference_decimation if shadow_runtime is not None else 0,
            dtype=np.int16,
        ),
        tactile_state_shadow_contact_thresholds=np.asarray(
            shadow_thresholds["contact"],
            dtype=np.float32,
        ),
        tactile_state_shadow_slip_thresholds=np.asarray(
            shadow_thresholds["slip"],
            dtype=np.float32,
        ),
        tactile_state_shadow_contact_force_threshold_n=np.asarray(
            shadow_dataset_config.get("contact_force_threshold_n", CONTACT_FORCE_THRESHOLD_N),
            dtype=np.float32,
        ),
        tactile_state_shadow_contact_release_force_threshold_n=np.asarray(
            shadow_dataset_config.get(
                "contact_release_force_threshold_n",
                CONTACT_FORCE_THRESHOLD_N,
            ),
            dtype=np.float32,
        ),
        tactile_state_shadow_contact_onset_frames=np.asarray(
            shadow_dataset_config.get("contact_onset_frames", 1),
            dtype=np.int16,
        ),
        tactile_state_shadow_contact_release_frames=np.asarray(
            shadow_dataset_config.get("contact_release_frames", 1),
            dtype=np.int16,
        ),
        tactile_state_shadow_slip_speed_threshold_mps=np.asarray(
            shadow_dataset_config.get("slip_speed_threshold_mps", SLIP_SPEED_THRESHOLD_MPS),
            dtype=np.float32,
        ),
        tactile_state_shadow_slip_release_speed_threshold_mps=np.asarray(
            shadow_dataset_config.get(
                "slip_release_speed_threshold_mps",
                SLIP_SPEED_THRESHOLD_MPS,
            ),
            dtype=np.float32,
        ),
        tactile_state_shadow_slip_onset_frames=np.asarray(
            shadow_dataset_config.get("slip_onset_frames", 1),
            dtype=np.int16,
        ),
        tactile_state_shadow_slip_release_frames=np.asarray(
            shadow_dataset_config.get("slip_release_frames", 1),
            dtype=np.int16,
        ),
        tactile_state_shadow_ready=np.asarray(trace.shadow_ready, dtype=bool),
        tactile_state_shadow_updated=np.asarray(trace.shadow_updated, dtype=bool),
        tactile_state_shadow_inference_latency_ms=np.asarray(
            trace.shadow_inference_latency_ms,
            dtype=np.float32,
        ),
        tactile_state_shadow_latent=np.asarray(trace.shadow_latent, dtype=np.float32),
        tactile_state_shadow_normal_force=np.asarray(
            trace.shadow_normal_force,
            dtype=np.float32,
        ),
        tactile_state_shadow_tangential_force=np.asarray(
            trace.shadow_tangential_force,
            dtype=np.float32,
        ),
        tactile_state_shadow_force_uncertainty=np.asarray(
            trace.shadow_force_uncertainty,
            dtype=np.float32,
        ),
        tactile_state_shadow_contact_probability=np.asarray(
            trace.shadow_contact_probability,
            dtype=np.float32,
        ),
        tactile_state_shadow_slip_probability=np.asarray(
            trace.shadow_slip_probability,
            dtype=np.float32,
        ),
        tactile_state_shadow_sensor_health_probability=np.asarray(
            trace.shadow_sensor_health_probability,
            dtype=np.float32,
        ),
        tactile_state_shadow_stability_probability=np.asarray(
            trace.shadow_stability_probability,
            dtype=np.float32,
        ),
        tactile_state_shadow_valid_fraction=np.asarray(
            trace.shadow_valid_fraction,
            dtype=np.float32,
        ),
        tactile_state_shadow_contact_state=np.asarray(trace.shadow_contact_state, dtype=bool),
        tactile_state_shadow_slip_state=np.asarray(trace.shadow_slip_state, dtype=bool),
    )
    return output


def save_mujoco_grasp_v3_2_report(
    path: str | Path,
    result: MujocoGraspV32Result,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    return output


def _apply_contact_probe(
    nominal_hand: np.ndarray,
    *,
    phase: str,
    progress: float,
    config: MujocoGraspV32Config,
) -> tuple[np.ndarray, int, int]:
    """Apply one smooth release/recontact cycle to a selected nominal finger command."""

    if config.contact_probe_finger is None or phase != "hold":
        return nominal_hand, 0, -1
    hold_step = int(round(float(progress) * max(config.hold_steps - 1, 0)))
    probe_step = hold_step - config.contact_probe_start_step
    cycle_steps = (
        config.contact_probe_release_steps
        + config.contact_probe_released_steps
        + config.contact_probe_recontact_steps
        + config.contact_probe_recovery_steps
    )
    if probe_step < 0 or probe_step >= config.contact_probe_cycles * cycle_steps:
        return nominal_hand, 0, -1

    cycle = probe_step // cycle_steps
    local_step = probe_step % cycle_steps
    release_end = config.contact_probe_release_steps
    released_end = release_end + config.contact_probe_released_steps
    recontact_end = released_end + config.contact_probe_recontact_steps
    if local_step < release_end:
        stage = 1
        fraction = (local_step + 1) / config.contact_probe_release_steps
        offset = config.contact_probe_release_delta * _smoothstep(fraction)
    elif local_step < released_end:
        stage = 2
        offset = config.contact_probe_release_delta
    elif local_step < recontact_end:
        stage = 3
        # Restore during the first half, then leave time for physical contact to settle.
        ramp_steps = max(config.contact_probe_recontact_steps // 2, 1)
        fraction = (local_step - released_end + 1) / ramp_steps
        blend = _smoothstep(fraction)
        offset = (
            config.contact_probe_release_delta * (1.0 - blend)
            - config.contact_probe_recovery_close_delta * blend
        )
    else:
        stage = 4
        recovery_step = local_step - recontact_end
        third = max(config.contact_probe_recovery_steps // 3, 1)
        if recovery_step < third:
            offset = -config.contact_probe_recovery_close_delta
        elif recovery_step < 2 * third:
            fraction = (recovery_step - third + 1) / third
            offset = -config.contact_probe_recovery_close_delta * (1.0 - _smoothstep(fraction))
        else:
            offset = 0.0

    command = np.asarray(nominal_hand, dtype=np.float64).copy()
    action_index = FINGER_ACTION_INDICES[config.contact_probe_finger]
    command[action_index] = np.clip(command[action_index] - offset, 0.0, 1.0)
    return command, stage, cycle


def _smoothstep(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


def _simulate_step(
    mujoco: Any,
    model: Any,
    data: Any,
    ids: Any,
    config: MujocoGraspV32Config,
    kinematic_plan: GraspKinematicPlan,
    tactile_adapter: MujocoRh56TactileAdapter,
    residual_controller: FingerTactileResidualController,
    safety_limiter: HandCommandSafetyLimiter,
    runtime: _RuntimeState,
    step: int,
) -> None:
    phase, progress = phase_at_step(config, step)
    arm_command, nominal_hand = commands_for_phase(
        phase,
        progress,
        config,
        kinematic_plan.lift_arm_waypoints,
        pregrasp_arm_positions=kinematic_plan.pregrasp_arm_positions,
    )
    nominal_hand, contact_probe_stage, contact_probe_cycle = _apply_contact_probe(
        nominal_hand,
        phase=phase,
        progress=progress,
        config=config,
    )
    waist_yaw_command = waist_command_for_phase(phase, progress, kinematic_plan)
    correction_phase = phase in ("lift", "hold")
    residual_output = residual_controller.step(
        step,
        runtime.sample.normalized,
        tangent_normal_ratio={
            side: runtime.sample.finger_tangent_normal_ratio(
                side,
                min_normal_force=config.slip_ratio_min_normal_force,
            )
            for side in ("left", "right")
        },
        correction_enabled=config.residual_enabled and correction_phase,
        slip_recovery_enabled=phase in ("lift", "hold"),
        low_force_recovery_enabled=phase == "hold",
    )
    right_residual = residual_output.residual["right"].copy()
    if config.block_positive_thumb_residual:
        thumb_index = FINGER_ACTION_INDICES["thumb"]
        right_residual[thumb_index] = min(0.0, float(right_residual[thumb_index]))
    applied_gate = residual_output.gate["right"] if config.residual_enabled else 0.0
    safe_command = safety_limiter.apply(
        nominal_hand,
        right_residual,
        gate=applied_gate,
        max_tactile_force=float(np.max(runtime.sample.normalized["right"], initial=0.0)),
    )
    _set_controls(
        mujoco,
        model,
        data,
        ids,
        config,
        arm_command,
        safe_command.command,
        waist_yaw_command=waist_yaw_command,
    )
    mujoco.mj_step(model, data)
    runtime.sample = tactile_adapter.read(data)
    hand_wrenches = {
        side: _hand_object_wrench(
            mujoco,
            model,
            data,
            ids,
            runtime.hand_truth_ids.body_ids[side],
        )
        for side in ("left", "right")
    }
    _append_trace(
        runtime.trace,
        model,
        data,
        ids,
        phase,
        arm_command,
        waist_yaw_command,
        nominal_hand,
        contact_probe_stage,
        contact_probe_cycle,
        safe_command.command - nominal_hand,
        safe_command.command,
        runtime.sample,
        residual_output,
        runtime.hand_truth_ids,
        runtime.hand_mappers,
        hand_wrenches,
        safe_command.intervened,
        safe_command.cooldown_active,
        runtime.shadow_runtime,
    )
    runtime.max_object_height = max(
        runtime.max_object_height,
        float(data.qpos[ids.object_qpos_address + 2]),
    )
    runtime.completed_steps += 1


def _run_gui(
    mujoco: Any,
    model: Any,
    data: Any,
    ids: Any,
    config: MujocoGraspV32Config,
    kinematic_plan: GraspKinematicPlan,
    tactile_adapter: MujocoRh56TactileAdapter,
    residual_controller: FingerTactileResidualController,
    safety_limiter: HandCommandSafetyLimiter,
    runtime: _RuntimeState,
) -> None:
    viewer_module = importlib.import_module("mujoco.viewer")
    next_step_time = time.perf_counter()
    with viewer_module.launch_passive(model, data) as viewer:
        _configure_camera(viewer.cam, config)
        while viewer.is_running() and runtime.completed_steps < config.total_steps:
            _simulate_step(
                mujoco,
                model,
                data,
                ids,
                config,
                kinematic_plan,
                tactile_adapter,
                residual_controller,
                safety_limiter,
                runtime,
                runtime.completed_steps,
            )
            viewer.sync()
            if config.realtime:
                next_step_time += float(model.opt.timestep)
                delay = next_step_time - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
    _wait_for_viewer_shutdown(viewer)


def _new_trace() -> _TactileTrace:
    return _TactileTrace(
        time_s=[],
        phase_index=[],
        object_position=[],
        object_velocity=[],
        left_hand_position=[],
        left_hand_rotation=[],
        right_hand_position=[],
        right_hand_rotation=[],
        object_left_hand_offset_world=[],
        object_left_hand_offset_velocity_world=[],
        object_position_in_left_hand=[],
        object_velocity_in_left_hand=[],
        object_rotation_in_left_hand=[],
        object_right_hand_offset_world=[],
        object_right_hand_offset_velocity_world=[],
        object_position_in_right_hand=[],
        object_velocity_in_right_hand=[],
        object_rotation_in_right_hand=[],
        arm_command=[],
        arm_position=[],
        waist_yaw_command=[],
        waist_yaw_position=[],
        left_hand_joint_position=[],
        right_hand_joint_position=[],
        left_hand_joint_velocity=[],
        right_hand_joint_velocity=[],
        nominal_hand_command=[],
        contact_probe_stage=[],
        contact_probe_cycle=[],
        residual_command=[],
        corrected_hand_command=[],
        left_tactile=[],
        right_tactile=[],
        left_raw_normal=[],
        right_raw_normal=[],
        left_raw_tangent=[],
        right_raw_tangent=[],
        left_raw_tangential_speed=[],
        right_raw_tangential_speed=[],
        left_tactile_validity=[],
        right_tactile_validity=[],
        left_sensor_health=[],
        right_sensor_health=[],
        left_gate=[],
        right_gate=[],
        right_group_force=[],
        right_group_slope=[],
        right_group_std=[],
        right_slip=[],
        right_tangent_normal_ratio=[],
        right_slip_confidence=[],
        right_adaptive_gain=[],
        left_finger_normal_force=[],
        right_finger_normal_force=[],
        left_finger_tangential_force=[],
        right_finger_tangential_force=[],
        left_finger_tangential_speed=[],
        right_finger_tangential_speed=[],
        left_finger_contact_count=[],
        right_finger_contact_count=[],
        left_finger_contact=[],
        right_finger_contact=[],
        left_finger_slip=[],
        right_finger_slip=[],
        left_finger_force_world=[],
        right_finger_force_world=[],
        left_finger_force_hand=[],
        right_finger_force_hand=[],
        left_hand_force_world=[],
        right_hand_force_world=[],
        left_hand_torque_world=[],
        right_hand_torque_world=[],
        mapped_left_contacts=[],
        mapped_right_contacts=[],
        all_left_contacts=[],
        all_right_contacts=[],
        all_left_normal_force=[],
        all_right_normal_force=[],
        controller_updated=[],
        safety_intervened=[],
        safety_cooldown_active=[],
        shadow_ready=[],
        shadow_updated=[],
        shadow_inference_latency_ms=[],
        shadow_latent=[],
        shadow_normal_force=[],
        shadow_tangential_force=[],
        shadow_force_uncertainty=[],
        shadow_contact_probability=[],
        shadow_slip_probability=[],
        shadow_sensor_health_probability=[],
        shadow_stability_probability=[],
        shadow_valid_fraction=[],
        shadow_contact_state=[],
        shadow_slip_state=[],
    )


def _resolve_hand_truth_ids(
    mujoco: Any,
    model: Any,
    hand_mappers: dict[HandSide, Rh56PolicyToUrdfMapper],
) -> _HandTruthIds:
    body_ids = {}
    base_body_ids = {}
    qpos_addresses = {}
    dof_addresses = {}
    for side in ("left", "right"):
        prefix = RH56_PREFIXES[side]
        body_ids[side] = frozenset(
            body_id
            for body_id in range(model.nbody)
            if (
                (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id))
                and name.startswith(prefix)
            )
        )
        base_body_ids[side] = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            f"rh56_{side}_base_link",
        )
        joint_ids = np.asarray(
            [
                mujoco.mj_name2id(
                    model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    f"{prefix}{name}",
                )
                for name in hand_mappers[side].joint_names
            ],
            dtype=np.int32,
        )
        if base_body_ids[side] < 0 or np.any(joint_ids < 0):
            raise KeyError(f"MuJoCo model is missing RH56 {side} hand truth IDs")
        qpos_addresses[side] = np.asarray(model.jnt_qposadr[joint_ids], dtype=np.int32)
        dof_addresses[side] = np.asarray(model.jnt_dofadr[joint_ids], dtype=np.int32)
    return _HandTruthIds(
        body_ids=body_ids,
        base_body_ids=base_body_ids,
        qpos_addresses=qpos_addresses,
        dof_addresses=dof_addresses,
    )


def _hand_object_wrench(
    mujoco: Any,
    model: Any,
    data: Any,
    ids: Any,
    hand_body_ids: frozenset[int],
) -> tuple[int, float, np.ndarray, np.ndarray]:
    contacts = 0
    total_normal_force = 0.0
    force_world = np.zeros(3, dtype=np.float64)
    torque_world = np.zeros(3, dtype=np.float64)
    contact_force = np.zeros(6, dtype=np.float64)
    object_position = data.xpos[ids.object_body_id]

    for contact_id in range(data.ncon):
        contact = data.contact[contact_id]
        geom1_is_object = int(contact.geom1) in ids.object_geom_ids
        geom2_is_object = int(contact.geom2) in ids.object_geom_ids
        if geom1_is_object == geom2_is_object:
            continue
        other_geom = int(contact.geom2) if geom1_is_object else int(contact.geom1)
        if int(model.geom_bodyid[other_geom]) not in hand_body_ids:
            continue
        contacts += 1
        mujoco.mj_contactForce(model, data, contact_id, contact_force)
        total_normal_force += max(0.0, float(contact_force[0]))
        contact_force_world = _force_on_object_world(
            contact,
            contact_force,
            object_is_geom1=geom1_is_object,
        )
        force_world += contact_force_world
        torque_world += np.cross(
            np.asarray(contact.pos, dtype=np.float64) - object_position,
            contact_force_world,
        )

    return contacts, total_normal_force, force_world, torque_world


def _first_sustained_true(mask: np.ndarray, required_steps: int) -> int | None:
    run_length = 0
    for index, active in enumerate(np.asarray(mask, dtype=bool)):
        run_length = run_length + 1 if active else 0
        if run_length >= required_steps:
            return index - required_steps + 1
    return None


def _append_trace(
    trace: _TactileTrace,
    model: Any,
    data: Any,
    ids: Any,
    phase: str,
    arm_command: np.ndarray,
    waist_yaw_command: float,
    nominal_hand: np.ndarray,
    contact_probe_stage: int,
    contact_probe_cycle: int,
    residual_command: np.ndarray,
    corrected_hand: np.ndarray,
    sample: MujocoTactileSample,
    residual_output: TactileResidualOutput,
    hand_truth_ids: _HandTruthIds,
    hand_mappers: dict[HandSide, Rh56PolicyToUrdfMapper],
    hand_wrenches: dict[HandSide, tuple[int, float, np.ndarray, np.ndarray]],
    safety_intervened: bool,
    safety_cooldown_active: bool,
    shadow_runtime: TactileStateShadowRuntime | None,
) -> None:
    time_s = float(data.time)
    object_position = data.xpos[ids.object_body_id].copy()
    object_rotation = data.xmat[ids.object_body_id].reshape(3, 3).copy()
    hand_position = {
        side: data.xpos[hand_truth_ids.base_body_ids[side]].copy() for side in ("left", "right")
    }
    hand_rotation = {
        side: data.xmat[hand_truth_ids.base_body_ids[side]].reshape(3, 3).copy()
        for side in ("left", "right")
    }
    object_hand_offset_world = {
        side: object_position - hand_position[side] for side in ("left", "right")
    }
    object_position_in_hand = {
        side: hand_rotation[side].T @ object_hand_offset_world[side] for side in ("left", "right")
    }
    object_rotation_in_hand = {
        side: hand_rotation[side].T @ object_rotation for side in ("left", "right")
    }
    if trace.time_s:
        dt = time_s - trace.time_s[-1]
        previous_offset = {
            "left": trace.object_left_hand_offset_world[-1],
            "right": trace.object_right_hand_offset_world[-1],
        }
        previous_position = {
            "left": trace.object_position_in_left_hand[-1],
            "right": trace.object_position_in_right_hand[-1],
        }
        object_hand_offset_velocity_world = {
            side: (object_hand_offset_world[side] - previous_offset[side]) / dt
            for side in ("left", "right")
        }
        object_velocity_in_hand = {
            side: (object_position_in_hand[side] - previous_position[side]) / dt
            for side in ("left", "right")
        }
    else:
        object_hand_offset_velocity_world = {
            side: np.zeros(3, dtype=np.float64) for side in ("left", "right")
        }
        object_velocity_in_hand = {
            side: np.zeros(3, dtype=np.float64) for side in ("left", "right")
        }

    hand_joint_position = {}
    hand_joint_velocity = {}
    finger_normal_force = {}
    finger_tangential_force = {}
    finger_tangential_speed = {}
    finger_contact_count = {}
    finger_contact = {}
    finger_slip = {}
    finger_force_world = {}
    finger_force_hand = {}
    for side in ("left", "right"):
        hand_joint_position[side] = hand_mappers[side].urdf_to_policy_array(
            data.qpos[hand_truth_ids.qpos_addresses[side]]
        )
        hand_joint_velocity[side] = hand_mappers[side].urdf_velocity_to_policy_array(
            data.qvel[hand_truth_ids.dof_addresses[side]]
        )
        finger_normal_force[side] = sample.finger_normal_force(side)
        finger_tangential_force[side] = sample.finger_tangential_force(side)
        finger_tangential_speed[side] = sample.finger_tangential_speed(side)
        finger_contact_count[side] = sample.finger_contact_count(side)
        finger_contact[side] = finger_normal_force[side] >= CONTACT_FORCE_THRESHOLD_N
        finger_slip[side] = finger_contact[side] & (
            finger_tangential_speed[side] >= SLIP_SPEED_THRESHOLD_MPS
        )
        finger_force_world[side] = sample.finger_force_world(side).astype(np.float64)
        finger_force_hand[side] = finger_force_world[side] @ hand_rotation[side]

    shadow_output = TactileStateShadowOutput.unavailable(
        shadow_runtime.model.config.latent_dim if shadow_runtime is not None else 0
    )
    if shadow_runtime is not None:
        shadow_output = shadow_runtime.observe(
            np.stack([sample.normalized[side] for side in ("left", "right")]),
            np.stack([hand_joint_position[side] for side in ("left", "right")]),
            np.stack([hand_joint_velocity[side] for side in ("left", "right")]),
            np.stack([np.isfinite(sample.normalized[side]) for side in ("left", "right")]),
        )

    trace.time_s.append(time_s)
    trace.phase_index.append(PHASE_NAMES.index(phase))
    trace.object_position.append(object_position)
    trace.object_velocity.append(
        data.qvel[ids.object_dof_address : ids.object_dof_address + 3].copy()
    )
    trace.left_hand_position.append(hand_position["left"])
    trace.left_hand_rotation.append(hand_rotation["left"])
    trace.right_hand_position.append(hand_position["right"])
    trace.right_hand_rotation.append(hand_rotation["right"])
    trace.object_left_hand_offset_world.append(object_hand_offset_world["left"])
    trace.object_left_hand_offset_velocity_world.append(object_hand_offset_velocity_world["left"])
    trace.object_position_in_left_hand.append(object_position_in_hand["left"])
    trace.object_velocity_in_left_hand.append(object_velocity_in_hand["left"])
    trace.object_rotation_in_left_hand.append(object_rotation_in_hand["left"])
    trace.object_right_hand_offset_world.append(object_hand_offset_world["right"])
    trace.object_right_hand_offset_velocity_world.append(object_hand_offset_velocity_world["right"])
    trace.object_position_in_right_hand.append(object_position_in_hand["right"])
    trace.object_velocity_in_right_hand.append(object_velocity_in_hand["right"])
    trace.object_rotation_in_right_hand.append(object_rotation_in_hand["right"])
    trace.arm_command.append(arm_command.copy())
    trace.arm_position.append(data.qpos[ids.right_arm_qpos_addresses].copy())
    waist_joint_id = ids.g1_joint_ids["waist_yaw_joint"]
    trace.waist_yaw_command.append(float(waist_yaw_command))
    trace.waist_yaw_position.append(float(data.qpos[model.jnt_qposadr[waist_joint_id]]))
    trace.left_hand_joint_position.append(hand_joint_position["left"])
    trace.right_hand_joint_position.append(hand_joint_position["right"])
    trace.left_hand_joint_velocity.append(hand_joint_velocity["left"])
    trace.right_hand_joint_velocity.append(hand_joint_velocity["right"])
    trace.nominal_hand_command.append(nominal_hand.copy())
    trace.contact_probe_stage.append(contact_probe_stage)
    trace.contact_probe_cycle.append(contact_probe_cycle)
    trace.residual_command.append(residual_command.copy())
    trace.corrected_hand_command.append(corrected_hand.copy())
    trace.left_tactile.append(sample.normalized["left"].copy())
    trace.right_tactile.append(sample.normalized["right"].copy())
    trace.left_raw_normal.append(sample.raw_normal["left"].copy())
    trace.right_raw_normal.append(sample.raw_normal["right"].copy())
    trace.left_raw_tangent.append(sample.raw_tangent["left"].copy())
    trace.right_raw_tangent.append(sample.raw_tangent["right"].copy())
    trace.left_raw_tangential_speed.append(sample.raw_tangential_speed["left"].copy())
    trace.right_raw_tangential_speed.append(sample.raw_tangential_speed["right"].copy())
    trace.left_tactile_validity.append(np.isfinite(sample.normalized["left"]))
    trace.right_tactile_validity.append(np.isfinite(sample.normalized["right"]))
    trace.left_sensor_health.append(np.ones(len(TACTILE_SENSOR_LINK_NAMES), dtype=np.float32))
    trace.right_sensor_health.append(np.ones(len(TACTILE_SENSOR_LINK_NAMES), dtype=np.float32))
    trace.left_gate.append(residual_output.gate["left"])
    trace.right_gate.append(residual_output.gate["right"])
    trace.right_group_force.append(residual_output.group_force["right"].copy())
    trace.right_group_slope.append(residual_output.group_slope["right"].copy())
    trace.right_group_std.append(residual_output.group_std["right"].copy())
    trace.right_slip.append(residual_output.slip["right"].copy())
    trace.right_tangent_normal_ratio.append(residual_output.tangent_normal_ratio["right"].copy())
    trace.right_slip_confidence.append(residual_output.slip_confidence["right"].copy())
    trace.right_adaptive_gain.append(residual_output.adaptive_gain["right"].copy())
    trace.left_finger_normal_force.append(finger_normal_force["left"])
    trace.right_finger_normal_force.append(finger_normal_force["right"])
    trace.left_finger_tangential_force.append(finger_tangential_force["left"])
    trace.right_finger_tangential_force.append(finger_tangential_force["right"])
    trace.left_finger_tangential_speed.append(finger_tangential_speed["left"])
    trace.right_finger_tangential_speed.append(finger_tangential_speed["right"])
    trace.left_finger_contact_count.append(finger_contact_count["left"])
    trace.right_finger_contact_count.append(finger_contact_count["right"])
    trace.left_finger_contact.append(finger_contact["left"])
    trace.right_finger_contact.append(finger_contact["right"])
    trace.left_finger_slip.append(finger_slip["left"])
    trace.right_finger_slip.append(finger_slip["right"])
    trace.left_finger_force_world.append(finger_force_world["left"])
    trace.right_finger_force_world.append(finger_force_world["right"])
    trace.left_finger_force_hand.append(finger_force_hand["left"])
    trace.right_finger_force_hand.append(finger_force_hand["right"])
    left_contacts, left_normal_force, left_force_world, left_torque_world = hand_wrenches["left"]
    right_contacts, right_normal_force, right_force_world, right_torque_world = hand_wrenches[
        "right"
    ]
    trace.left_hand_force_world.append(left_force_world.copy())
    trace.right_hand_force_world.append(right_force_world.copy())
    trace.left_hand_torque_world.append(left_torque_world.copy())
    trace.right_hand_torque_world.append(right_torque_world.copy())
    trace.mapped_left_contacts.append(sample.mapped_contact_count["left"])
    trace.mapped_right_contacts.append(sample.mapped_contact_count["right"])
    trace.all_left_contacts.append(left_contacts)
    trace.all_right_contacts.append(right_contacts)
    trace.all_left_normal_force.append(left_normal_force)
    trace.all_right_normal_force.append(right_normal_force)
    trace.controller_updated.append(residual_output.updated)
    trace.safety_intervened.append(safety_intervened)
    trace.safety_cooldown_active.append(safety_cooldown_active)
    trace.shadow_ready.append(shadow_output.ready)
    trace.shadow_updated.append(shadow_output.updated)
    trace.shadow_inference_latency_ms.append(shadow_output.inference_latency_ms)
    trace.shadow_latent.append(shadow_output.latent.copy())
    trace.shadow_normal_force.append(shadow_output.normal_force.copy())
    trace.shadow_tangential_force.append(shadow_output.tangential_force.copy())
    trace.shadow_force_uncertainty.append(shadow_output.force_uncertainty.copy())
    trace.shadow_contact_probability.append(shadow_output.contact_probability.copy())
    trace.shadow_slip_probability.append(shadow_output.slip_probability.copy())
    trace.shadow_sensor_health_probability.append(shadow_output.sensor_health_probability.copy())
    trace.shadow_stability_probability.append(shadow_output.stability_probability.copy())
    trace.shadow_valid_fraction.append(shadow_output.valid_fraction.copy())
    trace.shadow_contact_state.append(shadow_output.contact_state.copy())
    trace.shadow_slip_state.append(shadow_output.slip_state.copy())
