# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo v2 scene composition and control for G1 with two RH56DFTP hands."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any
import xml.etree.ElementTree as ET

from mujoco_v1 import (
    DEFAULT_G1_SCENE_PATH,
    EXAMPLE_DIR,
    MujocoModelSummary,
    MujocoUnavailableError,
    _configure_camera,
    _save_rgb,
    _wait_for_viewer_shutdown,
    mujoco_is_available,
    summarize_model,
)
import numpy as np
from rh56_joint_mapping import (
    URDF_PATHS,
    HandSide,
    Rh56PolicyToUrdfMapper,
    resolve_urdf_package_paths,
)


DEFAULT_GENERATED_SCENE_PATH = EXAMPLE_DIR / "outputs" / "generated" / "g1_rh56_v2.xml"
DEFAULT_SNAPSHOT_PATH = EXAMPLE_DIR / "outputs" / "mujoco_rh56_v2_snapshot.png"
DEFAULT_REPORT_PATH = EXAMPLE_DIR / "outputs" / "mujoco_rh56_v2_report.json"
RH56_SIDES: tuple[HandSide, HandSide] = ("left", "right")
RH56_PREFIXES: dict[HandSide, str] = {
    "left": "rh56_left_",
    "right": "rh56_right_",
}
G1_LEG_WAIST_JOINTS = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
)
G1_ARM_JOINTS = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
G1_IDLE_JOINT_POSITIONS = {joint_name: 0.0 for joint_name in (*G1_LEG_WAIST_JOINTS, *G1_ARM_JOINTS)}


@dataclass(frozen=True)
class Rh56Mount:
    """Pose of an RH56 root frame in a G1 wrist-yaw frame."""

    position: tuple[float, float, float]
    euler: tuple[float, float, float] = (0.0, np.pi / 2.0, 0.0)


@dataclass(frozen=True)
class MujocoRh56V2Config:
    """Configuration for composing and exercising the G1 + RH56 model."""

    base_scene_path: Path = DEFAULT_G1_SCENE_PATH
    generated_scene_path: Path = DEFAULT_GENERATED_SCENE_PATH
    steps: int = 500
    ramp_steps: int = 250
    hand_closure: tuple[float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    left_mount: Rh56Mount = Rh56Mount(
        position=(0.04, 0.003, 0.0),
        euler=(0.0, np.pi / 2.0, np.pi),
    )
    right_mount: Rh56Mount = Rh56Mount(position=(0.04, -0.003, 0.0))
    target_object_position: tuple[float, float, float] = (0.48, 0.0, 0.85)
    actuator_kp: float = 5.0
    actuator_kv: float = 0.5
    joint_damping: float = 0.1
    joint_armature: float = 0.01
    joint_frictionloss: float = 0.01
    hold_g1_idle_pose: bool = True
    g1_leg_waist_kp: float = 200.0
    g1_leg_waist_kd: float = 20.0
    g1_arm_kp: float = 100.0
    g1_arm_kd: float = 12.0
    gui: bool = False
    realtime: bool = True
    render_snapshot: bool = True
    width: int = 640
    height: int = 480
    snapshot_path: Path | None = DEFAULT_SNAPSHOT_PATH
    gl_backend: str = "egl"
    camera_name: str | None = None
    camera_lookat: tuple[float, float, float] = (0.1, 0.0, 0.82)
    camera_distance: float = 1.65
    camera_azimuth: float = 150.0
    camera_elevation: float = -8.0

    def validate(self) -> None:
        if self.steps < 0:
            raise ValueError("steps must be non-negative")
        if not self.gui and self.steps == 0:
            raise ValueError("headless mode requires a positive number of steps")
        if self.ramp_steps < 0:
            raise ValueError("ramp_steps must be non-negative")
        if len(self.hand_closure) != 6:
            raise ValueError("hand_closure must contain six policy-hand values")
        if not np.all(np.isfinite(self.hand_closure)):
            raise ValueError("hand_closure must be finite")
        if len(self.target_object_position) != 3 or not np.all(
            np.isfinite(self.target_object_position)
        ):
            raise ValueError("target_object_position must contain three finite values")
        if np.any(np.asarray(self.hand_closure) < 0) or np.any(np.asarray(self.hand_closure) > 1):
            raise ValueError("hand_closure values must be in [0, 1]")
        if self.actuator_kp <= 0 or self.actuator_kv < 0:
            raise ValueError("actuator gains must be non-negative and kp must be positive")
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
            raise ValueError("G1 idle gains must be non-negative")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("render dimensions must be positive")
        if self.camera_distance <= 0:
            raise ValueError("camera distance must be positive")


@dataclass(frozen=True)
class MujocoRh56BuildReport:
    base_scene_path: str
    generated_scene_path: str
    removed_stock_body_names: tuple[str, ...]
    removed_stock_palm_geom_count: int
    removed_stock_mesh_count: int
    rh56_joint_names: dict[str, tuple[str, ...]]
    rh56_actuator_names: dict[str, tuple[str, ...]]

    @property
    def stock_hands_removed(self) -> bool:
        return len(self.removed_stock_body_names) == 6

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "stock_hands_removed": self.stock_hands_removed}


@dataclass(frozen=True)
class MujocoRh56V2Result:
    mujoco_version: str
    model: MujocoModelSummary
    build: MujocoRh56BuildReport
    requested_steps: int
    completed_steps: int
    simulation_time_s: float
    wall_time_s: float
    state_finite: bool
    simulation_stable: bool
    torso_tilt_deg: float
    g1_max_idle_joint_error: float
    contact_count: int
    max_abs_qacc: float
    left_max_joint_error: float
    right_max_joint_error: float
    render_shape: tuple[int, int, int] | None
    render_std: float | None
    snapshot_path: str | None
    gui: bool
    gl_backend: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["build"]["stock_hands_removed"] = self.build.stock_hands_removed
        return payload


def require_mujoco() -> Any:
    if not mujoco_is_available():
        raise MujocoUnavailableError(
            "mujoco is not installed; install the project mujoco optional dependency"
        )
    return importlib.import_module("mujoco")


def build_g1_rh56_spec(
    config: MujocoRh56V2Config,
) -> tuple[Any, Any, MujocoRh56BuildReport]:
    """Compose the stock G1 scene and both RH56 URDFs through MuJoCo MjSpec."""
    config.validate()
    if not config.base_scene_path.is_file():
        raise MujocoUnavailableError(f"G1 base scene is missing: {config.base_scene_path}")
    for side in RH56_SIDES:
        if not URDF_PATHS[side].is_file():
            raise MujocoUnavailableError(f"RH56 {side} URDF is missing: {URDF_PATHS[side]}")

    mujoco = require_mujoco()
    spec = mujoco.MjSpec.from_file(str(config.base_scene_path.resolve()))
    spec.modelname = "g1_29dof_rh56_v2"
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.body("target_box").pos = np.asarray(
        config.target_object_position,
        dtype=np.float64,
    )

    removed_bodies, removed_palm_geoms = _remove_stock_g1_hands(spec)
    removed_meshes = _remove_unused_stock_hand_meshes(spec)

    joint_names: dict[str, tuple[str, ...]] = {}
    actuator_names: dict[str, tuple[str, ...]] = {}
    with tempfile.TemporaryDirectory(prefix="tactile_groot_mujoco_rh56_") as resolved_dir:
        for side in RH56_SIDES:
            mapper = Rh56PolicyToUrdfMapper(side)
            prefix = RH56_PREFIXES[side]
            mount = config.left_mount if side == "left" else config.right_mount
            resolved_urdf = resolve_urdf_package_paths(
                URDF_PATHS[side],
                output_dir=resolved_dir,
            )
            hand_spec = mujoco.MjSpec.from_file(str(resolved_urdf))
            _configure_rh56_collision_masks(hand_spec)
            wrist = spec.body(f"{side}_wrist_yaw_link")
            frame = wrist.add_frame(
                name=f"{side}_rh56_mount",
                pos=mount.position,
                euler=mount.euler,
            )
            spec.attach(hand_spec, prefix=prefix, frame=frame)

            attached_joints = tuple(f"{prefix}{name}" for name in mapper.joint_names)
            attached_actuators = tuple(f"{name}_position" for name in attached_joints)
            _configure_rh56_joints_and_actuators(
                mujoco,
                spec,
                mapper,
                prefix,
                config,
            )
            joint_names[side] = attached_joints
            actuator_names[side] = attached_actuators

    output = write_portable_mjcf(spec, config.base_scene_path, config.generated_scene_path)
    report = MujocoRh56BuildReport(
        base_scene_path=str(config.base_scene_path.resolve()),
        generated_scene_path=str(output.resolve()),
        removed_stock_body_names=tuple(removed_bodies),
        removed_stock_palm_geom_count=removed_palm_geoms,
        removed_stock_mesh_count=removed_meshes,
        rh56_joint_names=joint_names,
        rh56_actuator_names=actuator_names,
    )
    return mujoco, spec, report


def load_g1_rh56_model(
    config: MujocoRh56V2Config,
) -> tuple[Any, Any, MujocoModelSummary, MujocoRh56BuildReport]:
    """Build a portable scene, then compile that exact generated scene."""
    mujoco, _, report = build_g1_rh56_spec(config)
    model = mujoco.MjModel.from_xml_path(report.generated_scene_path)
    summary = summarize_model(mujoco, model, model_name="g1_29dof_rh56_v2")
    _validate_compiled_model(mujoco, model, report)
    return mujoco, model, summary, report


def run_mujoco_rh56_v2(config: MujocoRh56V2Config) -> MujocoRh56V2Result:
    """Run mapped RH56 position commands in headless or passive-viewer mode."""
    config.validate()
    os.environ["MUJOCO_GL"] = config.gl_backend
    mujoco, model, summary, build = load_g1_rh56_model(config)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    wall_start = time.perf_counter()
    max_abs_qacc = 0.0
    if config.gui:
        completed_steps, max_abs_qacc = _run_gui(mujoco, model, data, config)
    else:
        for step in range(config.steps):
            _set_controls(mujoco, model, data, config, step)
            mujoco.mj_step(model, data)
            if data.qacc.size:
                max_abs_qacc = max(max_abs_qacc, float(np.max(np.abs(data.qacc))))
        completed_steps = config.steps
    wall_time_s = time.perf_counter() - wall_start

    errors = {
        side: _hand_max_joint_error(mujoco, model, data, side, config.hand_closure)
        for side in RH56_SIDES
    }
    render_shape = None
    render_std = None
    snapshot_path = None
    if config.render_snapshot and not config.gui:
        image = _render_rgb(mujoco, model, data, config)
        render_shape = tuple(int(value) for value in image.shape)
        render_std = float(np.std(image))
        if config.snapshot_path is not None:
            snapshot_path = str(_save_rgb(config.snapshot_path, image))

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
    torso_tilt_deg = _body_tilt_deg(mujoco, model, data, "torso_link")
    g1_idle_error = _g1_max_idle_joint_error(mujoco, model, data)
    return MujocoRh56V2Result(
        mujoco_version=str(mujoco.__version__),
        model=summary,
        build=build,
        requested_steps=config.steps,
        completed_steps=completed_steps,
        simulation_time_s=float(data.time),
        wall_time_s=wall_time_s,
        state_finite=bool(state_finite),
        simulation_stable=bool(simulation_stable),
        torso_tilt_deg=torso_tilt_deg,
        g1_max_idle_joint_error=g1_idle_error,
        contact_count=int(data.ncon),
        max_abs_qacc=max_abs_qacc,
        left_max_joint_error=errors["left"],
        right_max_joint_error=errors["right"],
        render_shape=render_shape,
        render_std=render_std,
        snapshot_path=snapshot_path,
        gui=config.gui,
        gl_backend=config.gl_backend,
    )


def save_mujoco_rh56_v2_report(
    path: str | Path,
    result: MujocoRh56V2Result,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
    return output


def write_portable_mjcf(spec: Any, base_scene_path: Path, output_path: Path) -> Path:
    """Write canonical MJCF with mesh paths relative to the generated XML."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    root = ET.fromstring(spec.to_xml())
    compiler = root.find("compiler")
    mesh_dir = base_scene_path.resolve().parent
    if compiler is not None and compiler.attrib.get("meshdir"):
        mesh_dir = (mesh_dir / compiler.attrib["meshdir"]).resolve()
        compiler.attrib.pop("meshdir")

    for mesh in root.findall("./asset/mesh"):
        mesh_file = mesh.attrib.get("file")
        if not mesh_file:
            continue
        source = Path(mesh_file)
        if not source.is_absolute():
            source = (mesh_dir / source).resolve()
        if not source.is_file():
            raise MujocoUnavailableError(f"Generated MJCF references a missing mesh: {source}")
        mesh.attrib["file"] = os.path.relpath(source, output.parent)

    ET.indent(root, space="  ")
    output.write_text(
        ET.tostring(root, encoding="unicode", xml_declaration=True) + "\n",
        encoding="utf-8",
    )
    return output


def _remove_stock_g1_hands(spec: Any) -> tuple[list[str], int]:
    removed_bodies = []
    removed_palm_geoms = 0
    for side in RH56_SIDES:
        wrist = spec.body(f"{side}_wrist_yaw_link")
        children = list(wrist.bodies)
        removed_bodies.extend(body.name for body in children)
        for body in children:
            spec.delete(body)
        for geom in list(wrist.geoms):
            if "hand_palm" in geom.meshname:
                spec.delete(geom)
                removed_palm_geoms += 1
    if len(removed_bodies) != 6 or removed_palm_geoms != 4:
        raise MujocoUnavailableError(
            "Unexpected stock G1 hand hierarchy; refusing an ambiguous replacement"
        )
    return removed_bodies, removed_palm_geoms


def _remove_unused_stock_hand_meshes(spec: Any) -> int:
    removed = 0
    for mesh in list(spec.meshes):
        if mesh.name.startswith(("left_hand_", "right_hand_")):
            spec.delete(mesh)
            removed += 1
    return removed


def _configure_rh56_joints_and_actuators(
    mujoco: Any,
    spec: Any,
    mapper: Rh56PolicyToUrdfMapper,
    prefix: str,
    config: MujocoRh56V2Config,
) -> None:
    for original_name in mapper.joint_names:
        attached_name = f"{prefix}{original_name}"
        limit = mapper.joint_limits[original_name]
        joint = spec.joint(attached_name)
        joint.damping = np.full(3, config.joint_damping, dtype=np.float64)
        joint.armature = config.joint_armature
        joint.frictionloss = config.joint_frictionloss
        actuator = spec.add_actuator(
            name=f"{attached_name}_position",
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            target=attached_name,
            ctrllimited=1,
            ctrlrange=[limit.lower, limit.upper],
            forcelimited=1,
            forcerange=[-(limit.effort or 10.0), limit.effort or 10.0],
        )
        actuator.set_to_position(kp=config.actuator_kp, kv=config.actuator_kv)


def _configure_rh56_collision_masks(hand_spec: Any) -> None:
    # Imported RH56 meshes overlap around mechanical joints. Bit 2 preserves
    # contact with default bit-1 scene geoms while suppressing hand self-contact.
    for geom in hand_spec.geoms:
        geom.contype = 2
        geom.conaffinity = 1


def _validate_compiled_model(
    mujoco: Any,
    model: Any,
    report: MujocoRh56BuildReport,
) -> None:
    for names, object_type in (
        (report.rh56_joint_names, mujoco.mjtObj.mjOBJ_JOINT),
        (report.rh56_actuator_names, mujoco.mjtObj.mjOBJ_ACTUATOR),
    ):
        for side in RH56_SIDES:
            missing = [
                name for name in names[side] if mujoco.mj_name2id(model, object_type, name) < 0
            ]
            if missing:
                raise MujocoUnavailableError(
                    f"Compiled RH56 {side} elements are missing: {missing}"
                )
    for side in RH56_SIDES:
        stock_prefix = f"{side}_hand_"
        stock_joints = [
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index)
            for index in range(model.njnt)
        ]
        if any(name and name.startswith(stock_prefix) for name in stock_joints):
            raise MujocoUnavailableError(f"Stock G1 {side} hand joints remain after replacement")


def _set_controls(
    mujoco: Any,
    model: Any,
    data: Any,
    config: MujocoRh56V2Config,
    step: int,
) -> None:
    _set_hand_controls(mujoco, model, data, config, step)
    if config.hold_g1_idle_pose:
        _set_g1_idle_controls(mujoco, model, data, config)


def _set_hand_controls(
    mujoco: Any,
    model: Any,
    data: Any,
    config: MujocoRh56V2Config,
    step: int,
) -> None:
    if config.ramp_steps == 0:
        ramp = 1.0
    else:
        ramp = min(1.0, (step + 1) / config.ramp_steps)
    command = np.asarray(config.hand_closure, dtype=np.float32) * ramp
    for side in RH56_SIDES:
        mapper = Rh56PolicyToUrdfMapper(side)
        targets = mapper.policy_to_urdf_array(command)
        for joint_name, target in zip(mapper.joint_names, targets, strict=True):
            actuator_name = f"{RH56_PREFIXES[side]}{joint_name}_position"
            actuator_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_ACTUATOR,
                actuator_name,
            )
            data.ctrl[actuator_id] = target


def _set_g1_idle_controls(
    mujoco: Any,
    model: Any,
    data: Any,
    config: MujocoRh56V2Config,
) -> None:
    for joint_name, target in G1_IDLE_JOINT_POSITIONS.items():
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        actuator_name = joint_name.removesuffix("_joint")
        actuator_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            actuator_name,
        )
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
            torque = np.clip(
                torque,
                model.actuator_ctrlrange[actuator_id, 0],
                model.actuator_ctrlrange[actuator_id, 1],
            )
        data.ctrl[actuator_id] = torque


def _body_tilt_deg(
    mujoco: Any,
    model: Any,
    data: Any,
    body_name: str,
) -> float:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    body_z_axis = data.xmat[body_id].reshape(3, 3)[:, 2]
    cosine = float(np.clip(body_z_axis[2], -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _g1_max_idle_joint_error(
    mujoco: Any,
    model: Any,
    data: Any,
) -> float:
    errors = []
    for joint_name, target in G1_IDLE_JOINT_POSITIONS.items():
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        errors.append(abs(float(data.qpos[model.jnt_qposadr[joint_id]]) - target))
    return max(errors, default=0.0)


def _hand_max_joint_error(
    mujoco: Any,
    model: Any,
    data: Any,
    side: HandSide,
    closure: tuple[float, ...],
) -> float:
    mapper = Rh56PolicyToUrdfMapper(side)
    targets = mapper.policy_to_urdf_array(np.asarray(closure, dtype=np.float32))
    actual = []
    for original_name in mapper.joint_names:
        joint_name = f"{RH56_PREFIXES[side]}{original_name}"
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        actual.append(float(data.qpos[model.jnt_qposadr[joint_id]]))
    return float(np.max(np.abs(targets - np.asarray(actual))))


def _run_gui(
    mujoco: Any,
    model: Any,
    data: Any,
    config: MujocoRh56V2Config,
) -> tuple[int, float]:
    viewer_module = importlib.import_module("mujoco.viewer")
    completed_steps = 0
    max_abs_qacc = 0.0
    next_step_time = time.perf_counter()
    with viewer_module.launch_passive(model, data) as viewer:
        _configure_camera(viewer.cam, config)
        while viewer.is_running() and (config.steps == 0 or completed_steps < config.steps):
            _set_controls(mujoco, model, data, config, completed_steps)
            mujoco.mj_step(model, data)
            if data.qacc.size:
                max_abs_qacc = max(max_abs_qacc, float(np.max(np.abs(data.qacc))))
            viewer.sync()
            completed_steps += 1
            if config.realtime:
                next_step_time += float(model.opt.timestep)
                delay = next_step_time - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
    _wait_for_viewer_shutdown(viewer)
    return completed_steps, max_abs_qacc


def _render_rgb(
    mujoco: Any,
    model: Any,
    data: Any,
    config: MujocoRh56V2Config,
) -> np.ndarray:
    renderer = mujoco.Renderer(model, height=config.height, width=config.width)
    try:
        if config.camera_name is not None:
            renderer.update_scene(data, camera=config.camera_name)
        else:
            camera = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(camera)
            _configure_camera(camera, config)
            renderer.update_scene(data, camera=camera)
        return renderer.render().copy()
    finally:
        renderer.close()
