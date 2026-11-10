# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from mujoco_rh56_v2 import (  # noqa: E402
    MujocoRh56V2Config,
    Rh56Mount,
    load_g1_rh56_model,
    run_mujoco_rh56_v2,
)


def test_v2_config_rejects_invalid_hand_closure():
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        MujocoRh56V2Config(hand_closure=(0.0, 0.0, 0.0, 0.0, 0.0, 1.1)).validate()


def test_v2_replaces_stock_hands_and_compiles_portable_scene(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    config = MujocoRh56V2Config(
        generated_scene_path=tmp_path / "g1_rh56_v2.xml",
        steps=2,
        render_snapshot=False,
    )
    _, model, summary, report = load_g1_rh56_model(config)

    assert report.stock_hands_removed
    assert report.removed_stock_palm_geom_count == 4
    assert len(report.rh56_joint_names["left"]) == 12
    assert len(report.rh56_joint_names["right"]) == 12
    assert summary.njnt == 55
    assert summary.nu == 53
    assert report.removed_stock_mesh_count == 16
    assert summary.nmesh == 94
    assert all(
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) >= 0
        for names in report.rh56_joint_names.values()
        for name in names
    )
    root = ET.parse(config.generated_scene_path).getroot()
    assert all(
        not Path(mesh.attrib["file"]).is_absolute()
        for mesh in root.findall("./asset/mesh")
        if "file" in mesh.attrib
    )

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    object_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "target_box")
    object_qpos_address = model.jnt_qposadr[object_joint_id]
    np.testing.assert_allclose(
        data.qpos[object_qpos_address : object_qpos_address + 3],
        np.asarray([0.48, 0.0, 0.85]),
    )
    relative_orientations = {}
    for side in ("left", "right"):
        wrist_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            f"{side}_wrist_yaw_link",
        )
        hand_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            f"rh56_{side}_base_link",
        )
        wrist_rotation = data.xmat[wrist_id].reshape(3, 3)
        hand_rotation = data.xmat[hand_id].reshape(3, 3)
        relative_orientations[side] = wrist_rotation.T @ hand_rotation

    np.testing.assert_allclose(
        relative_orientations["left"],
        np.asarray([[0, 0, 1], [0, -1, 0], [1, 0, 0]]),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        relative_orientations["right"],
        np.asarray([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]),
        atol=1e-5,
    )


def test_v2_headless_steps_mapped_hands_stably(tmp_path):
    pytest.importorskip("mujoco")
    result = run_mujoco_rh56_v2(
        MujocoRh56V2Config(
            generated_scene_path=tmp_path / "g1_rh56_v2.xml",
            steps=500,
            ramp_steps=100,
            hand_closure=(0.1, 0.1, 0.1, 0.1, 0.1, 0.1),
            render_snapshot=False,
            gl_backend="egl",
        )
    )

    assert result.completed_steps == 500
    assert result.state_finite
    assert result.simulation_stable
    assert result.simulation_time_s == pytest.approx(1.0)
    assert result.torso_tilt_deg < 0.7
    assert result.g1_max_idle_joint_error < 0.01


def test_mount_defaults_point_rh56_forward_from_wrist():
    config = MujocoRh56V2Config()

    assert config.hand_closure == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert config.left_mount == Rh56Mount(
        position=(0.04, 0.003, 0.0),
        euler=(0.0, np.pi / 2.0, np.pi),
    )
    assert config.right_mount == Rh56Mount(position=(0.04, -0.003, 0.0))
