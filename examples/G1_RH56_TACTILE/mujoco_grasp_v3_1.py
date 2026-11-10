# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Scripted MuJoCo grasp baseline for the G1 right arm and RH56DFTP hand."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cache
import importlib
import json
import os
from pathlib import Path
import time
from typing import Any, Literal

from mujoco_cartesian_ik import (
    GraspKinematicPlan,
    rotation_error_vector,
    solve_object_relative_grasp_plan,
)
from mujoco_rh56_v2 import (
    DEFAULT_G1_SCENE_PATH,
    EXAMPLE_DIR,
    G1_IDLE_JOINT_POSITIONS,
    G1_LEG_WAIST_JOINTS,
    RH56_PREFIXES,
    MujocoRh56BuildReport,
    MujocoRh56V2Config,
    _body_tilt_deg,
    _render_rgb,
    build_g1_rh56_spec,
    write_portable_mjcf,
)
from mujoco_v1 import (
    MujocoModelSummary,
    _configure_camera,
    _save_rgb,
    _wait_for_viewer_shutdown,
    summarize_model,
)
import numpy as np
from rh56_joint_mapping import HandSide, Rh56PolicyToUrdfMapper


DEFAULT_GENERATED_SCENE_PATH = EXAMPLE_DIR / "outputs" / "generated" / "g1_rh56_grasp_v3_1.xml"
DEFAULT_REPORT_PATH = EXAMPLE_DIR / "outputs" / "mujoco_grasp_v3_1_report.json"
DEFAULT_TRACE_PATH = EXAMPLE_DIR / "outputs" / "mujoco_grasp_v3_1_log.npz"
DEFAULT_SNAPSHOT_PATH = EXAMPLE_DIR / "outputs" / "mujoco_grasp_v3_1_snapshot.png"

RIGHT_ARM_JOINTS = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
LEGACY_PREGRASP_ARM_POSITIONS = (-0.74, 0.09, -1.37, 1.39, -1.17, -0.72, 0.01)
DEFAULT_PREGRASP_ARM_POSITIONS = (
    -0.623,
    0.097,
    -0.598,
    1.220,
    -0.446,
    -0.564,
    0.006,
)
PHASE_NAMES = (
    "settle",
    "approach",
    "pregrasp",
    "finger_close",
    "thumb_close",
    "lift",
    "hold",
)
GraspPhase = Literal[
    "settle",
    "approach",
    "pregrasp",
    "finger_close",
    "thumb_close",
    "lift",
    "hold",
]


@dataclass(frozen=True)
class MujocoGraspV31Config:
    """Configuration for the first scripted right-hand dynamic grasp."""

    base_scene_path: Path = DEFAULT_G1_SCENE_PATH
    generated_scene_path: Path = DEFAULT_GENERATED_SCENE_PATH
    object_shape: Literal["box", "cylinder"] = "cylinder"
    object_position: tuple[float, float, float] = (0.46, -0.11, 0.85)
    object_yaw: float = 0.0
    object_half_size: tuple[float, float, float] = (0.02, 0.025, 0.05)
    object_mass: float = 0.03
    object_friction: tuple[float, float, float] = (3.0, 0.1, 0.01)
    table_height: float = 0.8
    settle_steps: int = 200
    approach_steps: int = 1000
    pregrasp_steps: int = 400
    finger_close_steps: int = 700
    thumb_close_steps: int = 700
    lift_steps: int = 1200
    hold_steps: int = 700
    pregrasp_arm_positions: tuple[float, ...] = DEFAULT_PREGRASP_ARM_POSITIONS
    cartesian_pregrasp_enabled: bool = True
    pregrasp_palm_position_object: tuple[float, float, float] = (
        -0.15116885262254381,
        -0.017841765900971265,
        -0.013825523931937145,
    )
    pregrasp_palm_quaternion_object: tuple[float, float, float, float] = (
        0.6674182205904279,
        0.003870395887933946,
        0.7446729881641126,
        -0.00028206082524933045,
    )
    natural_arm_positions: tuple[float, ...] = DEFAULT_PREGRASP_ARM_POSITIONS
    natural_waist_yaw: float = 0.0
    grasp_hand_command: tuple[float, ...] = (0.5, 0.4, 0.8, 0.8, 0.8, 0.8)
    lift_height: float = 0.1
    lift_waypoint_count: int = 10
    ik_iterations_per_waypoint: int = 100
    ik_tolerance: float = 2e-4
    ik_orientation_tolerance: float = np.deg2rad(0.5)
    ik_damping: float = 5e-4
    ik_max_delta: float = 0.015
    ik_position_weight: float = 1.0
    ik_orientation_weight: float = 0.35
    ik_posture_weight: float = 0.002
    ik_priority_posture_weight: float = 0.008
    ik_waist_regularization_weight: float = 1.0
    ik_waist_yaw_limit: float = 0.12
    ik_elbow_outward_weight: float = 10.0
    ik_elbow_outward_offset: float = 0.18
    ik_clearance_weight: float = 2.0
    ik_min_elbow_torso_distance: float = 0.145
    ik_min_wrist_table_clearance: float = 0.025
    actuator_kp: float = 30.0
    actuator_kv: float = 2.0
    joint_damping: float = 0.2
    joint_armature: float = 0.02
    joint_frictionloss: float = 0.01
    respect_urdf_mimic: bool = True
    g1_leg_waist_kp: float = 200.0
    g1_leg_waist_kd: float = 20.0
    g1_arm_kp: float = 120.0
    g1_arm_kd: float = 14.0
    min_lift_clearance: float = 0.03
    min_hold_success_fraction: float = 0.8
    gui: bool = False
    realtime: bool = True
    render_snapshot: bool = True
    width: int = 640
    height: int = 480
    snapshot_path: Path | None = DEFAULT_SNAPSHOT_PATH
    trace_path: Path | None = DEFAULT_TRACE_PATH
    gl_backend: str = "egl"
    camera_name: str | None = None
    camera_lookat: tuple[float, float, float] = (0.28, -0.04, 0.86)
    camera_distance: float = 1.35
    camera_azimuth: float = 145.0
    camera_elevation: float = -12.0

    @property
    def phase_steps(self) -> tuple[int, ...]:
        return (
            self.settle_steps,
            self.approach_steps,
            self.pregrasp_steps,
            self.finger_close_steps,
            self.thumb_close_steps,
            self.lift_steps,
            self.hold_steps,
        )

    @property
    def total_steps(self) -> int:
        return sum(self.phase_steps)

    def validate(self) -> None:
        if any(steps < 0 for steps in self.phase_steps):
            raise ValueError("phase step counts must be non-negative")
        if self.total_steps <= 0:
            raise ValueError("at least one phase step is required")
        if self.lift_steps == 0 or self.hold_steps == 0:
            raise ValueError("lift_steps and hold_steps must be positive")
        if len(self.object_position) != 3 or not np.all(np.isfinite(self.object_position)):
            raise ValueError("object_position must contain three finite values")
        if not np.isfinite(self.object_yaw):
            raise ValueError("object_yaw must be finite")
        if self.object_shape not in ("box", "cylinder"):
            raise ValueError("object_shape must be 'box' or 'cylinder'")
        if len(self.object_half_size) != 3 or np.any(np.asarray(self.object_half_size) <= 0):
            raise ValueError("object_half_size must contain three positive values")
        if self.object_mass <= 0:
            raise ValueError("object_mass must be positive")
        if len(self.object_friction) != 3 or np.any(np.asarray(self.object_friction) < 0):
            raise ValueError("object_friction must contain three non-negative values")
        if len(self.pregrasp_arm_positions) != len(RIGHT_ARM_JOINTS):
            raise ValueError("pregrasp_arm_positions must contain seven values")
        if len(self.natural_arm_positions) != len(RIGHT_ARM_JOINTS):
            raise ValueError("natural_arm_positions must contain seven values")
        if not np.all(np.isfinite(self.natural_arm_positions)):
            raise ValueError("natural_arm_positions must be finite")
        if len(self.pregrasp_palm_position_object) != 3 or not np.all(
            np.isfinite(self.pregrasp_palm_position_object)
        ):
            raise ValueError("pregrasp_palm_position_object must contain three finite values")
        if (
            len(self.pregrasp_palm_quaternion_object) != 4
            or not np.all(np.isfinite(self.pregrasp_palm_quaternion_object))
            or np.linalg.norm(self.pregrasp_palm_quaternion_object) <= 1e-8
        ):
            raise ValueError(
                "pregrasp_palm_quaternion_object must contain a non-zero finite quaternion"
            )
        if len(self.grasp_hand_command) != 6:
            raise ValueError("grasp_hand_command must contain six values")
        if np.any(np.asarray(self.grasp_hand_command) < 0) or np.any(
            np.asarray(self.grasp_hand_command) > 1
        ):
            raise ValueError("grasp_hand_command values must be in [0, 1]")
        if self.lift_height <= 0 or self.lift_waypoint_count <= 0:
            raise ValueError("lift height and waypoint count must be positive")
        if self.ik_iterations_per_waypoint <= 0:
            raise ValueError("ik_iterations_per_waypoint must be positive")
        if (
            self.ik_tolerance <= 0
            or self.ik_orientation_tolerance <= 0
            or self.ik_damping <= 0
            or self.ik_max_delta <= 0
        ):
            raise ValueError("IK tuning values must be positive")
        ik_non_negative = (
            self.ik_posture_weight,
            self.ik_priority_posture_weight,
            self.ik_waist_regularization_weight,
            self.ik_elbow_outward_weight,
        )
        if (
            self.ik_position_weight <= 0
            or self.ik_orientation_weight <= 0
            or self.ik_clearance_weight <= 0
            or any(value < 0 for value in ik_non_negative)
        ):
            raise ValueError("IK task weights are invalid")
        if (
            self.ik_waist_yaw_limit < 0
            or self.ik_elbow_outward_offset < 0
            or self.ik_min_elbow_torso_distance <= 0
            or self.ik_min_wrist_table_clearance <= 0
        ):
            raise ValueError("IK posture and clearance settings are invalid")
        if self.actuator_kp <= 0 or self.actuator_kv < 0:
            raise ValueError("RH56 actuator gains are invalid")
        if self.joint_damping < 0 or self.joint_armature < 0:
            raise ValueError("joint damping and armature must be non-negative")
        if (
            min(
                self.g1_leg_waist_kp,
                self.g1_leg_waist_kd,
                self.g1_arm_kp,
                self.g1_arm_kd,
            )
            < 0
        ):
            raise ValueError("G1 controller gains must be non-negative")
        if self.min_lift_clearance <= 0:
            raise ValueError("min_lift_clearance must be positive")
        if not 0 <= self.min_hold_success_fraction <= 1:
            raise ValueError("min_hold_success_fraction must be in [0, 1]")
        if self.width <= 0 or self.height <= 0 or self.camera_distance <= 0:
            raise ValueError("render dimensions and camera distance must be positive")


@dataclass(frozen=True)
class MujocoGraspV31Result:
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
    initial_object_position: tuple[float, float, float]
    final_object_position: tuple[float, float, float]
    max_object_height: float
    max_bottom_clearance: float
    final_bottom_clearance: float
    max_right_hand_contacts: int
    right_hand_contact_steps: int
    peak_right_hand_normal_force: float
    hold_contact_fraction: float
    hold_lifted_fraction: float
    grasp_success: bool
    dropped_after_lift: bool
    final_right_arm_error: float
    final_waist_yaw_error: float
    ik_pregrasp_position_error: float
    ik_pregrasp_orientation_error_deg: float
    ik_final_position_error: float
    ik_final_orientation_error_deg: float
    ik_min_elbow_torso_distance: float
    ik_min_wrist_table_clearance: float
    ik_pregrasp_waist_yaw: float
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
class _GraspTrace:
    time_s: list[float]
    phase_index: list[int]
    object_position: list[np.ndarray]
    object_velocity: list[np.ndarray]
    right_hand_contacts: list[int]
    right_hand_normal_force: list[float]
    arm_command: list[np.ndarray]
    arm_position: list[np.ndarray]
    waist_yaw_command: list[float]
    waist_yaw_position: list[float]
    hand_command: list[np.ndarray]


@dataclass(frozen=True)
class _ModelIds:
    object_body_id: int
    object_qpos_address: int
    object_dof_address: int
    object_geom_ids: frozenset[int]
    right_hand_body_ids: frozenset[int]
    g1_joint_ids: dict[str, int]
    g1_actuator_ids: dict[str, int]
    right_arm_qpos_addresses: np.ndarray
    right_arm_dof_addresses: np.ndarray
    left_hand_actuator_ids: np.ndarray
    right_hand_actuator_ids: np.ndarray
    right_hand_body_id: int


def build_grasp_model(
    config: MujocoGraspV31Config,
    *,
    model_name: str = "g1_29dof_rh56_grasp_v3_1",
) -> tuple[Any, Any, MujocoModelSummary, MujocoRh56BuildReport]:
    """Build V2, specialize its target object, and compile a portable V3.1 scene."""
    config.validate()
    v2_config = MujocoRh56V2Config(
        base_scene_path=config.base_scene_path,
        generated_scene_path=config.generated_scene_path,
        steps=1,
        target_object_position=config.object_position,
        actuator_kp=config.actuator_kp,
        actuator_kv=config.actuator_kv,
        joint_damping=config.joint_damping,
        joint_armature=config.joint_armature,
        joint_frictionloss=config.joint_frictionloss,
        render_snapshot=False,
    )
    mujoco, spec, build = build_g1_rh56_spec(v2_config)
    spec.modelname = model_name
    object_body = spec.body("target_box")
    object_body.quat = np.asarray(
        [np.cos(config.object_yaw / 2.0), 0.0, 0.0, np.sin(config.object_yaw / 2.0)],
        dtype=np.float64,
    )
    object_geoms = list(object_body.geoms)
    if len(object_geoms) != 1:
        raise RuntimeError(f"Expected one target-box geom, found {len(object_geoms)}")
    object_geom = object_geoms[0]
    if config.object_shape == "box":
        object_geom.size = np.asarray(config.object_half_size, dtype=np.float64)
    else:
        object_geom.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        object_geom.size = np.asarray(
            [config.object_half_size[0], config.object_half_size[2], 0.0],
            dtype=np.float64,
        )
    object_geom.mass = config.object_mass
    object_geom.friction = np.asarray(config.object_friction, dtype=np.float64)
    object_geom.condim = 6
    output = write_portable_mjcf(
        spec,
        config.base_scene_path,
        config.generated_scene_path,
    )
    model = mujoco.MjModel.from_xml_path(str(output.resolve()))
    summary = summarize_model(mujoco, model, model_name=spec.modelname)
    return mujoco, model, summary, build


def run_mujoco_grasp_v3_1(config: MujocoGraspV31Config) -> MujocoGraspV31Result:
    """Run the scripted approach-close-lift-hold baseline."""
    config.validate()
    os.environ["MUJOCO_GL"] = config.gl_backend
    mujoco, model, summary, build = build_grasp_model(config)
    data = mujoco.MjData(model)
    ids = _resolve_model_ids(mujoco, model)
    kinematic_plan = _solve_grasp_plan(mujoco, model, ids, config)
    trace = _new_trace()
    mujoco.mj_forward(model, data)

    initial_object_position = data.qpos[
        ids.object_qpos_address : ids.object_qpos_address + 3
    ].copy()
    max_object_height = float(initial_object_position[2])
    max_contacts = 0
    contact_steps = 0
    peak_force = 0.0
    completed_steps = 0
    completed_phases: list[str] = []
    wall_start = time.perf_counter()

    if config.gui:
        (
            completed_steps,
            completed_phases,
            max_object_height,
            max_contacts,
            contact_steps,
            peak_force,
        ) = _run_gui(
            mujoco,
            model,
            data,
            ids,
            config,
            kinematic_plan,
            trace,
        )
    else:
        for step in range(config.total_steps):
            phase, phase_progress = phase_at_step(config, step)
            arm_command, hand_command = commands_for_phase(
                phase,
                phase_progress,
                config,
                kinematic_plan.lift_arm_waypoints,
                pregrasp_arm_positions=kinematic_plan.pregrasp_arm_positions,
            )
            waist_yaw_command = waist_command_for_phase(
                phase,
                phase_progress,
                kinematic_plan,
            )
            _set_controls(
                mujoco,
                model,
                data,
                ids,
                config,
                arm_command,
                hand_command,
                waist_yaw_command=waist_yaw_command,
            )
            mujoco.mj_step(model, data)
            contacts, normal_force = _right_hand_object_contact(
                mujoco,
                model,
                data,
                ids,
            )
            _append_trace(
                trace,
                model,
                data,
                ids,
                phase,
                contacts,
                normal_force,
                arm_command,
                waist_yaw_command,
                hand_command,
            )
            max_object_height = max(
                max_object_height,
                float(data.qpos[ids.object_qpos_address + 2]),
            )
            max_contacts = max(max_contacts, contacts)
            contact_steps += int(contacts > 0)
            peak_force = max(peak_force, normal_force)
            completed_steps += 1
        completed_phases = _completed_phase_names(config, completed_steps)
    wall_time_s = time.perf_counter() - wall_start

    trace_path = None
    if config.trace_path is not None:
        trace_path = str(save_grasp_trace(config.trace_path, trace))

    render_shape = None
    render_std = None
    snapshot_path = None
    if config.render_snapshot and not config.gui:
        image = _render_rgb(mujoco, model, data, config)
        render_shape = tuple(int(value) for value in image.shape)
        render_std = float(np.std(image))
        if config.snapshot_path is not None:
            snapshot_path = str(_save_rgb(config.snapshot_path, image))

    final_object_position = data.qpos[ids.object_qpos_address : ids.object_qpos_address + 3].copy()
    object_half_height = config.object_half_size[2]
    lift_threshold = config.table_height + object_half_height + config.min_lift_clearance
    hold_mask = np.asarray(trace.phase_index) == PHASE_NAMES.index("hold")
    object_z = np.asarray(trace.object_position)[:, 2]
    contact_counts = np.asarray(trace.right_hand_contacts)
    if np.any(hold_mask):
        hold_lifted_fraction = float(np.mean(object_z[hold_mask] >= lift_threshold))
        hold_contact_fraction = float(np.mean(contact_counts[hold_mask] > 0))
    else:
        hold_lifted_fraction = 0.0
        hold_contact_fraction = 0.0
    grasp_success = (
        hold_lifted_fraction >= config.min_hold_success_fraction and hold_contact_fraction > 0.0
    )
    lifted_once = max_object_height >= lift_threshold
    final_lifted = float(final_object_position[2]) >= lift_threshold
    state_finite = all(
        np.all(np.isfinite(values)) for values in (data.qpos, data.qvel, data.qacc, data.ctrl)
    )
    expected_time = completed_steps * float(model.opt.timestep)
    simulation_stable = state_finite and np.isclose(
        float(data.time),
        expected_time,
        rtol=1e-5,
        atol=float(model.opt.timestep) * 0.5,
    )
    arm_target = kinematic_plan.lift_arm_waypoints[-1]
    arm_actual = data.qpos[ids.right_arm_qpos_addresses]
    waist_joint_id = ids.g1_joint_ids["waist_yaw_joint"]
    waist_actual = float(data.qpos[model.jnt_qposadr[waist_joint_id]])
    return MujocoGraspV31Result(
        mujoco_version=str(mujoco.__version__),
        model=summary,
        build=build,
        completed_steps=completed_steps,
        completed_phases=tuple(completed_phases),
        simulation_time_s=float(data.time),
        wall_time_s=wall_time_s,
        state_finite=bool(state_finite),
        simulation_stable=bool(simulation_stable),
        torso_tilt_deg=_body_tilt_deg(mujoco, model, data, "torso_link"),
        initial_object_position=tuple(float(value) for value in initial_object_position),
        final_object_position=tuple(float(value) for value in final_object_position),
        max_object_height=max_object_height,
        max_bottom_clearance=max_object_height - object_half_height - config.table_height,
        final_bottom_clearance=float(final_object_position[2])
        - object_half_height
        - config.table_height,
        max_right_hand_contacts=max_contacts,
        right_hand_contact_steps=contact_steps,
        peak_right_hand_normal_force=peak_force,
        hold_contact_fraction=hold_contact_fraction,
        hold_lifted_fraction=hold_lifted_fraction,
        grasp_success=bool(grasp_success),
        dropped_after_lift=bool(lifted_once and not final_lifted),
        final_right_arm_error=float(np.max(np.abs(arm_target - arm_actual))),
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
        render_shape=render_shape,
        render_std=render_std,
        snapshot_path=snapshot_path,
        trace_path=trace_path,
        gui=config.gui,
        gl_backend=config.gl_backend,
    )


def phase_at_step(config: MujocoGraspV31Config, step: int) -> tuple[GraspPhase, float]:
    """Return state-machine phase and normalized progress for a simulation step."""
    if not 0 <= step < config.total_steps:
        raise IndexError(f"step {step} is outside [0, {config.total_steps})")
    offset = 0
    for name, phase_steps in zip(PHASE_NAMES, config.phase_steps, strict=True):
        if phase_steps == 0:
            continue
        if step < offset + phase_steps:
            local_step = step - offset
            progress = 1.0 if phase_steps == 1 else local_step / (phase_steps - 1)
            return name, float(progress)
        offset += phase_steps
    raise RuntimeError("phase schedule did not cover the requested step")


def commands_for_phase(
    phase: GraspPhase,
    progress: float,
    config: MujocoGraspV31Config,
    lift_waypoints: np.ndarray,
    *,
    pregrasp_arm_positions: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Produce right-arm and 6D hand commands for one state-machine phase."""
    progress = float(np.clip(progress, 0.0, 1.0))
    idle_arm = np.zeros(len(RIGHT_ARM_JOINTS), dtype=np.float64)
    pregrasp = np.asarray(
        (
            config.pregrasp_arm_positions
            if pregrasp_arm_positions is None
            else pregrasp_arm_positions
        ),
        dtype=np.float64,
    )
    grasp = np.asarray(config.grasp_hand_command, dtype=np.float64)
    finger_grasp = grasp.copy()
    finger_grasp[:2] = 0.0
    open_hand = np.zeros(6, dtype=np.float64)

    if phase == "settle":
        return idle_arm, open_hand
    if phase == "approach":
        return _lerp(idle_arm, pregrasp, progress), open_hand
    if phase == "pregrasp":
        return pregrasp, open_hand
    if phase == "finger_close":
        return pregrasp, _lerp(open_hand, finger_grasp, progress)
    if phase == "thumb_close":
        return pregrasp, _lerp(finger_grasp, grasp, progress)
    if phase == "lift":
        return _sample_waypoints(lift_waypoints, progress), grasp
    if phase == "hold":
        return lift_waypoints[-1].copy(), grasp
    raise ValueError(f"Unknown grasp phase: {phase}")


def waist_command_for_phase(
    phase: GraspPhase,
    progress: float,
    plan: GraspKinematicPlan,
) -> float:
    """Track the small waist-yaw component of a whole-body IK plan."""
    progress = float(np.clip(progress, 0.0, 1.0))
    if phase == "settle":
        return 0.0
    if phase == "approach":
        return float(progress * plan.pregrasp_waist_yaw)
    if phase in ("pregrasp", "finger_close", "thumb_close"):
        return plan.pregrasp_waist_yaw
    if phase == "lift":
        return float(_sample_waypoints(plan.lift_waist_yaw_waypoints, progress))
    if phase == "hold":
        return float(plan.lift_waist_yaw_waypoints[-1])
    raise ValueError(f"Unknown grasp phase: {phase}")


def save_grasp_trace(path: str | Path, trace: _GraspTrace) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        time_s=np.asarray(trace.time_s, dtype=np.float64),
        phase_index=np.asarray(trace.phase_index, dtype=np.int8),
        phase_names=np.asarray(PHASE_NAMES),
        object_position=np.asarray(trace.object_position, dtype=np.float64),
        object_velocity=np.asarray(trace.object_velocity, dtype=np.float64),
        right_hand_contacts=np.asarray(trace.right_hand_contacts, dtype=np.int16),
        right_hand_normal_force=np.asarray(trace.right_hand_normal_force, dtype=np.float64),
        arm_command=np.asarray(trace.arm_command, dtype=np.float64),
        arm_position=np.asarray(trace.arm_position, dtype=np.float64),
        waist_yaw_command=np.asarray(trace.waist_yaw_command, dtype=np.float64),
        waist_yaw_position=np.asarray(trace.waist_yaw_position, dtype=np.float64),
        hand_command=np.asarray(trace.hand_command, dtype=np.float64),
    )
    return output


def save_mujoco_grasp_v3_1_report(
    path: str | Path,
    result: MujocoGraspV31Result,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    return output


def _resolve_model_ids(mujoco: Any, model: Any) -> _ModelIds:
    object_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_box")
    object_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "target_box")
    g1_joint_ids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in G1_IDLE_JOINT_POSITIONS
    }
    g1_actuator_ids = {
        name: mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            name.removesuffix("_joint"),
        )
        for name in G1_IDLE_JOINT_POSITIONS
    }
    hand_actuator_ids = {}
    for side in ("left", "right"):
        mapper = Rh56PolicyToUrdfMapper(side)
        hand_actuator_ids[side] = np.asarray(
            [
                mujoco.mj_name2id(
                    model,
                    mujoco.mjtObj.mjOBJ_ACTUATOR,
                    f"{RH56_PREFIXES[side]}{name}_position",
                )
                for name in mapper.joint_names
            ],
            dtype=np.int32,
        )
    right_hand_body_ids = frozenset(
        body_id
        for body_id in range(model.nbody)
        if (
            (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id))
            and name.startswith(RH56_PREFIXES["right"])
        )
    )
    return _ModelIds(
        object_body_id=object_body_id,
        object_qpos_address=int(model.jnt_qposadr[object_joint_id]),
        object_dof_address=int(model.jnt_dofadr[object_joint_id]),
        object_geom_ids=frozenset(
            geom_id
            for geom_id in range(model.ngeom)
            if int(model.geom_bodyid[geom_id]) == object_body_id
        ),
        right_hand_body_ids=right_hand_body_ids,
        g1_joint_ids=g1_joint_ids,
        g1_actuator_ids=g1_actuator_ids,
        right_arm_qpos_addresses=np.asarray(
            [model.jnt_qposadr[g1_joint_ids[name]] for name in RIGHT_ARM_JOINTS],
            dtype=np.int32,
        ),
        right_arm_dof_addresses=np.asarray(
            [model.jnt_dofadr[g1_joint_ids[name]] for name in RIGHT_ARM_JOINTS],
            dtype=np.int32,
        ),
        left_hand_actuator_ids=hand_actuator_ids["left"],
        right_hand_actuator_ids=hand_actuator_ids["right"],
        right_hand_body_id=mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            "rh56_right_base_link",
        ),
    )


def _solve_grasp_plan(
    mujoco: Any,
    model: Any,
    ids: _ModelIds,
    config: MujocoGraspV31Config,
) -> GraspKinematicPlan:
    if config.cartesian_pregrasp_enabled:
        return solve_object_relative_grasp_plan(
            mujoco,
            model,
            config,
            RIGHT_ARM_JOINTS,
        )

    lift_waypoints, final_position_error = _solve_legacy_lift_waypoints(
        mujoco,
        model,
        ids,
        config,
    )
    data = mujoco.MjData(model)
    data.qpos[ids.right_arm_qpos_addresses] = lift_waypoints[0]
    mujoco.mj_forward(model, data)
    target_position = data.xpos[ids.right_hand_body_id].copy()
    target_rotation = data.xmat[ids.right_hand_body_id].reshape(3, 3).copy()
    elbow_body_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        "right_elbow_link",
    )
    torso_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    wrist_body_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        "right_wrist_yaw_link",
    )
    elbow_distances = []
    wrist_clearances = []
    for arm_positions in lift_waypoints:
        data.qpos[ids.right_arm_qpos_addresses] = arm_positions
        mujoco.mj_forward(model, data)
        elbow_distances.append(np.linalg.norm(data.xpos[elbow_body_id] - data.xpos[torso_body_id]))
        wrist_clearances.append(data.xpos[wrist_body_id, 2] - config.table_height)
    final_rotation = data.xmat[ids.right_hand_body_id].reshape(3, 3)
    return GraspKinematicPlan(
        pregrasp_arm_positions=lift_waypoints[0].copy(),
        pregrasp_waist_yaw=0.0,
        lift_arm_waypoints=lift_waypoints,
        lift_waist_yaw_waypoints=np.zeros(len(lift_waypoints), dtype=np.float64),
        target_palm_position=target_position,
        target_palm_rotation=target_rotation,
        pregrasp_position_error=0.0,
        pregrasp_orientation_error_deg=0.0,
        final_position_error=final_position_error,
        final_orientation_error_deg=float(
            np.degrees(np.linalg.norm(rotation_error_vector(target_rotation, final_rotation)))
        ),
        minimum_elbow_torso_distance=float(np.min(elbow_distances)),
        minimum_wrist_table_clearance=float(np.min(wrist_clearances)),
    )


def _solve_lift_waypoints(
    mujoco: Any,
    model: Any,
    ids: _ModelIds,
    config: MujocoGraspV31Config,
) -> tuple[np.ndarray, float]:
    """Compatibility wrapper returning arm waypoints from the active planner."""
    plan = _solve_grasp_plan(mujoco, model, ids, config)
    return plan.lift_arm_waypoints, plan.final_position_error


def _solve_legacy_lift_waypoints(
    mujoco: Any,
    model: Any,
    ids: _ModelIds,
    config: MujocoGraspV31Config,
) -> tuple[np.ndarray, float]:
    data = mujoco.MjData(model)
    q = np.asarray(config.pregrasp_arm_positions, dtype=np.float64).copy()
    data.qpos[ids.right_arm_qpos_addresses] = q
    mujoco.mj_forward(model, data)
    start_position = data.xpos[ids.right_hand_body_id].copy()
    waypoints = [q.copy()]

    for lift_height in np.linspace(
        config.lift_height / config.lift_waypoint_count,
        config.lift_height,
        config.lift_waypoint_count,
    ):
        target = start_position + np.asarray([0.0, 0.0, lift_height])
        for _ in range(config.ik_iterations_per_waypoint):
            data.qpos[ids.right_arm_qpos_addresses] = q
            mujoco.mj_forward(model, data)
            error = target - data.xpos[ids.right_hand_body_id]
            if np.linalg.norm(error) <= config.ik_tolerance:
                break
            jacobian = np.zeros((3, model.nv), dtype=np.float64)
            mujoco.mj_jacBody(
                model,
                data,
                jacobian,
                None,
                ids.right_hand_body_id,
            )
            reduced = jacobian[:, ids.right_arm_dof_addresses]
            delta = reduced.T @ np.linalg.solve(
                reduced @ reduced.T + config.ik_damping * np.eye(3),
                error,
            )
            q += np.clip(delta, -config.ik_max_delta, config.ik_max_delta)
            for index, joint_name in enumerate(RIGHT_ARM_JOINTS):
                joint_id = ids.g1_joint_ids[joint_name]
                if model.jnt_limited[joint_id]:
                    q[index] = np.clip(q[index], *model.jnt_range[joint_id])
        waypoints.append(q.copy())

    data.qpos[ids.right_arm_qpos_addresses] = q
    mujoco.mj_forward(model, data)
    final_target = start_position + np.asarray([0.0, 0.0, config.lift_height])
    final_error = float(np.linalg.norm(final_target - data.xpos[ids.right_hand_body_id]))
    return np.asarray(waypoints), final_error


def _set_controls(
    mujoco: Any,
    model: Any,
    data: Any,
    ids: _ModelIds,
    config: MujocoGraspV31Config,
    arm_command: np.ndarray,
    hand_command: np.ndarray,
    *,
    waist_yaw_command: float = 0.0,
) -> None:
    targets = dict(G1_IDLE_JOINT_POSITIONS)
    targets.update(zip(RIGHT_ARM_JOINTS, arm_command, strict=True))
    targets["waist_yaw_joint"] = waist_yaw_command
    for joint_name, target in targets.items():
        joint_id = ids.g1_joint_ids[joint_name]
        actuator_id = ids.g1_actuator_ids[joint_name]
        qpos_address = model.jnt_qposadr[joint_id]
        dof_address = model.jnt_dofadr[joint_id]
        if joint_name in G1_LEG_WAIST_JOINTS:
            kp = config.g1_leg_waist_kp
            kd = config.g1_leg_waist_kd
        else:
            kp = config.g1_arm_kp
            kd = config.g1_arm_kd
        torque = (
            data.qfrc_bias[dof_address]
            + kp * (target - data.qpos[qpos_address])
            - kd * data.qvel[dof_address]
        )
        if model.actuator_ctrllimited[actuator_id]:
            torque = np.clip(torque, *model.actuator_ctrlrange[actuator_id])
        data.ctrl[actuator_id] = torque

    left_targets = _hand_targets(
        "left",
        np.zeros(6, dtype=np.float32),
        respect_urdf_mimic=config.respect_urdf_mimic,
    )
    right_targets = _hand_targets(
        "right",
        hand_command,
        respect_urdf_mimic=config.respect_urdf_mimic,
    )
    data.ctrl[ids.left_hand_actuator_ids] = left_targets
    data.ctrl[ids.right_hand_actuator_ids] = right_targets


def _right_hand_object_contact(
    mujoco: Any,
    model: Any,
    data: Any,
    ids: _ModelIds,
) -> tuple[int, float]:
    contacts = 0
    total_normal_force = 0.0
    contact_force = np.zeros(6, dtype=np.float64)
    for contact_id in range(data.ncon):
        contact = data.contact[contact_id]
        geom1_is_object = int(contact.geom1) in ids.object_geom_ids
        geom2_is_object = int(contact.geom2) in ids.object_geom_ids
        if geom1_is_object == geom2_is_object:
            continue
        other_geom = int(contact.geom2) if geom1_is_object else int(contact.geom1)
        if int(model.geom_bodyid[other_geom]) not in ids.right_hand_body_ids:
            continue
        contacts += 1
        mujoco.mj_contactForce(model, data, contact_id, contact_force)
        total_normal_force += max(0.0, float(contact_force[0]))
    return contacts, total_normal_force


def _run_gui(
    mujoco: Any,
    model: Any,
    data: Any,
    ids: _ModelIds,
    config: MujocoGraspV31Config,
    kinematic_plan: GraspKinematicPlan,
    trace: _GraspTrace,
) -> tuple[int, list[str], float, int, int, float]:
    viewer_module = importlib.import_module("mujoco.viewer")
    completed_steps = 0
    max_height = float(data.qpos[ids.object_qpos_address + 2])
    max_contacts = 0
    contact_steps = 0
    peak_force = 0.0
    next_step_time = time.perf_counter()
    with viewer_module.launch_passive(model, data) as viewer:
        _configure_camera(viewer.cam, config)
        while viewer.is_running() and completed_steps < config.total_steps:
            phase, progress = phase_at_step(config, completed_steps)
            arm_command, hand_command = commands_for_phase(
                phase,
                progress,
                config,
                kinematic_plan.lift_arm_waypoints,
                pregrasp_arm_positions=kinematic_plan.pregrasp_arm_positions,
            )
            waist_yaw_command = waist_command_for_phase(
                phase,
                progress,
                kinematic_plan,
            )
            _set_controls(
                mujoco,
                model,
                data,
                ids,
                config,
                arm_command,
                hand_command,
                waist_yaw_command=waist_yaw_command,
            )
            mujoco.mj_step(model, data)
            contacts, normal_force = _right_hand_object_contact(
                mujoco,
                model,
                data,
                ids,
            )
            _append_trace(
                trace,
                model,
                data,
                ids,
                phase,
                contacts,
                normal_force,
                arm_command,
                waist_yaw_command,
                hand_command,
            )
            max_height = max(max_height, float(data.qpos[ids.object_qpos_address + 2]))
            max_contacts = max(max_contacts, contacts)
            contact_steps += int(contacts > 0)
            peak_force = max(peak_force, normal_force)
            viewer.sync()
            completed_steps += 1
            if config.realtime:
                next_step_time += float(model.opt.timestep)
                delay = next_step_time - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
    _wait_for_viewer_shutdown(viewer)
    return (
        completed_steps,
        _completed_phase_names(config, completed_steps),
        max_height,
        max_contacts,
        contact_steps,
        peak_force,
    )


def _new_trace() -> _GraspTrace:
    return _GraspTrace(
        time_s=[],
        phase_index=[],
        object_position=[],
        object_velocity=[],
        right_hand_contacts=[],
        right_hand_normal_force=[],
        arm_command=[],
        arm_position=[],
        waist_yaw_command=[],
        waist_yaw_position=[],
        hand_command=[],
    )


def _append_trace(
    trace: _GraspTrace,
    model: Any,
    data: Any,
    ids: _ModelIds,
    phase: GraspPhase,
    contacts: int,
    normal_force: float,
    arm_command: np.ndarray,
    waist_yaw_command: float,
    hand_command: np.ndarray,
) -> None:
    trace.time_s.append(float(data.time))
    trace.phase_index.append(PHASE_NAMES.index(phase))
    trace.object_position.append(
        data.qpos[ids.object_qpos_address : ids.object_qpos_address + 3].copy()
    )
    trace.object_velocity.append(
        data.qvel[ids.object_dof_address : ids.object_dof_address + 3].copy()
    )
    trace.right_hand_contacts.append(contacts)
    trace.right_hand_normal_force.append(normal_force)
    trace.arm_command.append(arm_command.copy())
    trace.arm_position.append(data.qpos[ids.right_arm_qpos_addresses].copy())
    waist_joint_id = ids.g1_joint_ids["waist_yaw_joint"]
    trace.waist_yaw_command.append(float(waist_yaw_command))
    trace.waist_yaw_position.append(float(data.qpos[model.jnt_qposadr[waist_joint_id]]))
    trace.hand_command.append(hand_command.copy())


def _completed_phase_names(config: MujocoGraspV31Config, completed_steps: int) -> list[str]:
    names = []
    end_step = 0
    for name, phase_steps in zip(PHASE_NAMES, config.phase_steps, strict=True):
        end_step += phase_steps
        if completed_steps >= end_step:
            names.append(name)
    return names


def _lerp(start: np.ndarray, end: np.ndarray, progress: float) -> np.ndarray:
    return (1.0 - progress) * start + progress * end


def _sample_waypoints(waypoints: np.ndarray, progress: float) -> np.ndarray:
    coordinate = progress * (len(waypoints) - 1)
    lower = min(int(coordinate), len(waypoints) - 2)
    local_progress = coordinate - lower
    return _lerp(waypoints[lower], waypoints[lower + 1], local_progress)


@cache
def _cached_mapper(side: HandSide, respect_urdf_mimic: bool) -> Rh56PolicyToUrdfMapper:
    return Rh56PolicyToUrdfMapper(side, respect_mimic=respect_urdf_mimic)


def _hand_targets(
    side: HandSide,
    command: np.ndarray,
    *,
    respect_urdf_mimic: bool,
) -> np.ndarray:
    mapper = _cached_mapper(side, respect_urdf_mimic)
    return mapper.policy_to_urdf_array(command).astype(np.float64)
