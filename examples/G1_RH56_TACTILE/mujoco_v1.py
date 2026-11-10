# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo v1 asset validation, model loading, stepping, and rendering."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import importlib.util
import json
import os
from pathlib import Path
import time
from typing import Any, Literal
import xml.etree.ElementTree as ET

import numpy as np


EXAMPLE_DIR = Path(__file__).resolve().parent
G1_MJCF_DIR = EXAMPLE_DIR / "assets" / "unitree_g1" / "mjcf"
DEFAULT_G1_SCENE_PATH = G1_MJCF_DIR / "scene_29dof_with_hand.xml"
OUTPUT_DIR = EXAMPLE_DIR / "outputs"
GlBackend = Literal["egl", "osmesa", "glfw"]


@dataclass(frozen=True)
class MjcfAssetReport:
    scene_path: str
    xml_files: tuple[str, ...]
    mesh_files: tuple[str, ...]
    missing_files: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return not self.missing_files

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "xml_file_count": len(self.xml_files),
            "mesh_file_count": len(self.mesh_files),
            "valid": self.valid,
        }


@dataclass(frozen=True)
class MujocoModelSummary:
    model_name: str
    nq: int
    nv: int
    nu: int
    njnt: int
    nbody: int
    ngeom: int
    nmesh: int
    nsite: int
    nsensor: int
    nsensordata: int
    ncam: int
    neq: int
    timestep: float
    camera_names: tuple[str, ...]


@dataclass(frozen=True)
class MujocoV1Config:
    scene_path: Path = DEFAULT_G1_SCENE_PATH
    steps: int = 200
    gui: bool = False
    realtime: bool = True
    render_snapshot: bool = True
    width: int = 640
    height: int = 480
    snapshot_path: Path | None = OUTPUT_DIR / "mujoco_v1_snapshot.png"
    gl_backend: GlBackend = "egl"
    camera_name: str | None = None
    camera_lookat: tuple[float, float, float] = (0.1, 0.0, 0.75)
    camera_distance: float = 2.2
    camera_azimuth: float = 135.0
    camera_elevation: float = -15.0

    def validate(self) -> None:
        if self.steps < 0:
            raise ValueError("steps must be non-negative")
        if not self.gui and self.steps == 0:
            raise ValueError("headless mode requires a positive number of steps")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("render dimensions must be positive")
        if self.camera_distance <= 0:
            raise ValueError("camera distance must be positive")


@dataclass(frozen=True)
class MujocoV1Result:
    mujoco_version: str
    model: MujocoModelSummary
    requested_steps: int
    completed_steps: int
    simulation_time_s: float
    wall_time_s: float
    state_finite: bool
    contact_count: int
    qpos_norm: float
    qvel_norm: float
    render_shape: tuple[int, int, int] | None
    render_std: float | None
    snapshot_path: str | None
    gui: bool
    gl_backend: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class MujocoUnavailableError(RuntimeError):
    """Raised when MuJoCo or a required local asset is unavailable."""


def mujoco_is_available() -> bool:
    return importlib.util.find_spec("mujoco") is not None


def inspect_mjcf_assets(scene_path: str | Path = DEFAULT_G1_SCENE_PATH) -> MjcfAssetReport:
    """Resolve recursive MJCF includes and mesh files without importing MuJoCo."""
    scene = Path(scene_path).resolve()
    xml_files: set[Path] = set()
    mesh_files: set[Path] = set()
    missing_files: set[Path] = set()
    pending = [scene]

    while pending:
        xml_path = pending.pop()
        if xml_path in xml_files:
            continue
        if not xml_path.is_file():
            missing_files.add(xml_path)
            continue

        xml_files.add(xml_path)
        root = ET.parse(xml_path).getroot()
        for include in root.findall(".//include"):
            include_file = include.attrib.get("file")
            if include_file:
                pending.append((xml_path.parent / include_file).resolve())

        compiler = root.find("compiler")
        mesh_dir = xml_path.parent
        if compiler is not None and compiler.attrib.get("meshdir"):
            mesh_dir = (xml_path.parent / compiler.attrib["meshdir"]).resolve()
        for mesh in root.findall(".//asset/mesh"):
            mesh_file = mesh.attrib.get("file")
            if not mesh_file:
                continue
            path = Path(mesh_file)
            resolved = path if path.is_absolute() else (mesh_dir / path).resolve()
            mesh_files.add(resolved)
            if not resolved.is_file():
                missing_files.add(resolved)

    return MjcfAssetReport(
        scene_path=str(scene),
        xml_files=tuple(str(path) for path in sorted(xml_files)),
        mesh_files=tuple(str(path) for path in sorted(mesh_files)),
        missing_files=tuple(str(path) for path in sorted(missing_files)),
    )


def load_mujoco_model(
    scene_path: str | Path = DEFAULT_G1_SCENE_PATH,
) -> tuple[Any, Any, MujocoModelSummary]:
    """Compile an MJCF scene and return the MuJoCo module, model, and summary."""
    assets = inspect_mjcf_assets(scene_path)
    if not assets.valid:
        raise MujocoUnavailableError(f"MJCF assets are missing: {assets.missing_files}")
    if not mujoco_is_available():
        raise MujocoUnavailableError(
            "mujoco is not installed; install the project mujoco optional dependency"
        )

    mujoco = importlib.import_module("mujoco")
    resolved_scene = Path(scene_path).resolve()
    model = mujoco.MjModel.from_xml_path(str(resolved_scene))
    model_name = ET.parse(resolved_scene).getroot().attrib.get("model", "unnamed")
    return mujoco, model, summarize_model(mujoco, model, model_name=model_name)


def summarize_model(mujoco: Any, model: Any, *, model_name: str = "unnamed") -> MujocoModelSummary:
    camera_names = tuple(
        name
        for camera_id in range(model.ncam)
        if (name := mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_id)) is not None
    )
    return MujocoModelSummary(
        model_name=model_name,
        nq=int(model.nq),
        nv=int(model.nv),
        nu=int(model.nu),
        njnt=int(model.njnt),
        nbody=int(model.nbody),
        ngeom=int(model.ngeom),
        nmesh=int(model.nmesh),
        nsite=int(model.nsite),
        nsensor=int(model.nsensor),
        nsensordata=int(model.nsensordata),
        ncam=int(model.ncam),
        neq=int(model.neq),
        timestep=float(model.opt.timestep),
        camera_names=camera_names,
    )


def run_mujoco_v1(config: MujocoV1Config) -> MujocoV1Result:
    """Run the existing G1 scene in headless or passive-viewer mode."""
    config.validate()
    os.environ["MUJOCO_GL"] = config.gl_backend
    mujoco, model, summary = load_mujoco_model(config.scene_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    wall_start = time.perf_counter()
    if config.gui:
        completed_steps = _run_gui(mujoco, model, data, config)
    else:
        completed_steps = _step_headless(mujoco, model, data, config.steps)
    wall_time_s = time.perf_counter() - wall_start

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
        np.all(np.isfinite(values)) for values in (data.qpos, data.qvel, data.ctrl, data.sensordata)
    )
    return MujocoV1Result(
        mujoco_version=str(mujoco.__version__),
        model=summary,
        requested_steps=config.steps,
        completed_steps=completed_steps,
        simulation_time_s=float(data.time),
        wall_time_s=wall_time_s,
        state_finite=bool(state_finite),
        contact_count=int(data.ncon),
        qpos_norm=float(np.linalg.norm(data.qpos)),
        qvel_norm=float(np.linalg.norm(data.qvel)),
        render_shape=render_shape,
        render_std=render_std,
        snapshot_path=snapshot_path,
        gui=config.gui,
        gl_backend=config.gl_backend,
    )


def save_mujoco_v1_report(
    path: str | Path,
    assets: MjcfAssetReport,
    result: MujocoV1Result | None = None,
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "assets": assets.to_dict(),
        "result": result.to_dict() if result is not None else None,
    }
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output


def _step_headless(mujoco: Any, model: Any, data: Any, steps: int) -> int:
    for _ in range(steps):
        mujoco.mj_step(model, data)
    return steps


def _run_gui(mujoco: Any, model: Any, data: Any, config: MujocoV1Config) -> int:
    viewer_module = importlib.import_module("mujoco.viewer")
    completed_steps = 0
    next_step_time = time.perf_counter()
    with viewer_module.launch_passive(model, data) as viewer:
        _configure_camera(viewer.cam, config)
        while viewer.is_running() and (config.steps == 0 or completed_steps < config.steps):
            mujoco.mj_step(model, data)
            viewer.sync()
            completed_steps += 1
            if config.realtime:
                next_step_time += float(model.opt.timestep)
                delay = next_step_time - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
    _wait_for_viewer_shutdown(viewer)
    return completed_steps


def _wait_for_viewer_shutdown(viewer: Any, timeout_s: float = 5.0) -> None:
    """Wait for MuJoCo's GLFW thread before Python runs its GLFW atexit hook."""
    simulate_ref = getattr(viewer, "_sim", None)
    if not callable(simulate_ref):
        return
    deadline = time.perf_counter() + timeout_s
    while simulate_ref() is not None and time.perf_counter() < deadline:
        time.sleep(0.01)
    if simulate_ref() is not None:
        raise RuntimeError("MuJoCo viewer thread did not stop before GLFW shutdown")


def _render_rgb(mujoco: Any, model: Any, data: Any, config: MujocoV1Config) -> np.ndarray:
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


def _configure_camera(camera: Any, config: MujocoV1Config) -> None:
    camera.lookat[:] = config.camera_lookat
    camera.distance = config.camera_distance
    camera.azimuth = config.camera_azimuth
    camera.elevation = config.camera_elevation


def _save_rgb(path: str | Path, image: np.ndarray) -> Path:
    image_module = importlib.import_module("PIL.Image")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    image_module.fromarray(image).save(output)
    return output
