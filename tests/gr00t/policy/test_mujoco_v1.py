# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys

import pytest


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from mujoco_v1 import (  # noqa: E402
    DEFAULT_G1_SCENE_PATH,
    MujocoV1Config,
    inspect_mjcf_assets,
    load_mujoco_model,
    run_mujoco_v1,
    save_mujoco_v1_report,
)


def test_existing_g1_mjcf_assets_are_complete():
    report = inspect_mjcf_assets()

    assert report.valid
    assert len(report.xml_files) == 2
    assert len(report.mesh_files) >= 50
    assert not report.missing_files


def test_existing_g1_scene_compiles_with_expected_model_shape():
    pytest.importorskip("mujoco")
    _, _, summary = load_mujoco_model()

    assert summary.model_name == "g1_29dof scene"
    assert summary.njnt == 45
    assert summary.nu == 43
    assert summary.nsensor == 134
    assert summary.ncam == 3
    assert summary.camera_names == (
        "head_camera",
        "left_wrist_camera",
        "right_wrist_camera",
    )


def test_headless_v1_steps_scene_without_rendering():
    pytest.importorskip("mujoco")
    result = run_mujoco_v1(
        MujocoV1Config(
            steps=5,
            render_snapshot=False,
            gl_backend="egl",
        )
    )

    assert result.completed_steps == 5
    assert result.simulation_time_s == pytest.approx(0.01)
    assert result.state_finite
    assert result.render_shape is None


def test_mujoco_v1_report(tmp_path):
    assets = inspect_mjcf_assets()
    output = save_mujoco_v1_report(tmp_path / "report.json", assets)

    assert '"valid": true' in output.read_text(encoding="utf-8")


def test_headless_zero_steps_is_rejected():
    with pytest.raises(ValueError, match="positive number of steps"):
        MujocoV1Config(steps=0, gui=False).validate()


def test_default_scene_path_exists():
    assert DEFAULT_G1_SCENE_PATH.is_file()
