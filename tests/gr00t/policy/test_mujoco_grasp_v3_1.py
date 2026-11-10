# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys

import numpy as np
import pytest


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from mujoco_cartesian_ik import rotation_error_vector  # noqa: E402
from mujoco_grasp_v3_1 import (  # noqa: E402
    DEFAULT_PREGRASP_ARM_POSITIONS,
    PHASE_NAMES,
    RIGHT_ARM_JOINTS,
    MujocoGraspV31Config,
    _hand_targets,
    _resolve_model_ids,
    _solve_grasp_plan,
    build_grasp_model,
    commands_for_phase,
    phase_at_step,
    run_mujoco_grasp_v3_1,
)
from rh56_joint_mapping import Rh56PolicyToUrdfMapper  # noqa: E402


def test_v31_defaults_define_mimic_coupled_cylinder_grasp():
    config = MujocoGraspV31Config()

    assert config.object_shape == "cylinder"
    assert config.object_position == (0.46, -0.11, 0.85)
    assert config.respect_urdf_mimic
    assert config.grasp_hand_command == (0.5, 0.4, 0.8, 0.8, 0.8, 0.8)
    assert config.pregrasp_arm_positions == DEFAULT_PREGRASP_ARM_POSITIONS
    assert config.cartesian_pregrasp_enabled
    assert config.natural_arm_positions == DEFAULT_PREGRASP_ARM_POSITIONS
    assert config.ik_elbow_outward_offset == pytest.approx(0.18)
    assert config.ik_waist_yaw_limit == pytest.approx(0.12)
    assert len(config.phase_steps) == len(PHASE_NAMES)
    assert config.total_steps == 4900


def test_v31_config_rejects_invalid_grasp_command():
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        MujocoGraspV31Config(grasp_hand_command=(0.0, 0.0, 0.0, 0.0, 0.0, 1.1)).validate()


def test_v31_state_machine_separates_finger_and_thumb_closure():
    config = MujocoGraspV31Config()
    waypoints = np.stack(
        (
            np.asarray(config.pregrasp_arm_positions),
            np.asarray(config.pregrasp_arm_positions) + 0.1,
        )
    )

    finger_arm, finger_hand = commands_for_phase("finger_close", 1.0, config, waypoints)
    thumb_arm, thumb_hand = commands_for_phase("thumb_close", 1.0, config, waypoints)
    lift_arm, lift_hand = commands_for_phase("lift", 1.0, config, waypoints)

    np.testing.assert_allclose(finger_arm, config.pregrasp_arm_positions)
    np.testing.assert_allclose(finger_hand[:2], 0.0)
    np.testing.assert_allclose(finger_hand[2:], config.grasp_hand_command[2:])
    np.testing.assert_allclose(thumb_hand, config.grasp_hand_command)
    np.testing.assert_allclose(lift_arm, waypoints[-1])
    np.testing.assert_allclose(lift_hand, config.grasp_hand_command)


def test_v31_phase_schedule_covers_every_step():
    config = MujocoGraspV31Config(
        settle_steps=1,
        approach_steps=2,
        pregrasp_steps=0,
        finger_close_steps=2,
        thumb_close_steps=2,
        lift_steps=2,
        hold_steps=1,
    )

    phases = [phase_at_step(config, step)[0] for step in range(config.total_steps)]

    assert phases == [
        "settle",
        "approach",
        "approach",
        "finger_close",
        "finger_close",
        "thumb_close",
        "thumb_close",
        "lift",
        "lift",
        "hold",
    ]


def test_v31_mimic_targets_follow_urdf_multiplier():
    mapper = Rh56PolicyToUrdfMapper("right")
    targets = _hand_targets(
        "right",
        np.ones(6, dtype=np.float32),
        respect_urdf_mimic=True,
    )
    by_name = dict(zip(mapper.joint_names, targets, strict=True))

    assert by_name["right_index_2_joint"] == pytest.approx(1.0843 * by_name["right_index_1_joint"])
    assert by_name["right_thumb_3_joint"] == pytest.approx(0.8024 * by_name["right_thumb_2_joint"])
    assert by_name["right_thumb_4_joint"] == pytest.approx(0.9487 * by_name["right_thumb_3_joint"])


def test_v31_builds_cylinder_with_expected_dimensions(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    config = MujocoGraspV31Config(
        generated_scene_path=tmp_path / "g1_rh56_grasp_v3_1.xml",
        render_snapshot=False,
        trace_path=None,
    )

    _, model, summary, _ = build_grasp_model(config)
    object_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_box")
    object_geom_ids = np.flatnonzero(model.geom_bodyid == object_body_id)

    assert summary.model_name == "g1_29dof_rh56_grasp_v3_1"
    assert object_geom_ids.size == 1
    geom_id = object_geom_ids[0]
    assert model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_CYLINDER
    np.testing.assert_allclose(model.geom_size[geom_id, :2], [0.02, 0.05])
    assert model.body_mass[object_body_id] == pytest.approx(0.03)


def test_v31_object_relative_ik_locks_orientation_and_respects_clearances(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    config = MujocoGraspV31Config(
        generated_scene_path=tmp_path / "g1_rh56_grasp_v3_1.xml",
        object_yaw=np.deg2rad(12.0),
        render_snapshot=False,
        trace_path=None,
    )
    _, model, _, _ = build_grasp_model(config)
    ids = _resolve_model_ids(mujoco, model)
    plan = _solve_grasp_plan(mujoco, model, ids, config)
    data = mujoco.MjData(model)
    object_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_box")
    mujoco.mj_forward(model, data)
    object_rotation = data.xmat[object_body_id].reshape(3, 3)
    object_relative_target = object_rotation.T @ (
        plan.target_palm_position - data.xpos[object_body_id]
    )

    np.testing.assert_allclose(
        object_relative_target,
        config.pregrasp_palm_position_object,
        atol=1e-10,
    )
    assert np.max(np.abs(plan.lift_waist_yaw_waypoints)) <= config.ik_waist_yaw_limit
    assert plan.minimum_elbow_torso_distance >= config.ik_min_elbow_torso_distance - 1e-4
    assert plan.minimum_wrist_table_clearance >= config.ik_min_wrist_table_clearance - 1e-4

    palm_body_id = ids.right_hand_body_id
    waist_joint_id = ids.g1_joint_ids["waist_yaw_joint"]
    waist_qpos_address = model.jnt_qposadr[waist_joint_id]
    heights = np.linspace(0.0, config.lift_height, config.lift_waypoint_count + 1)
    for arm_positions, waist_yaw, lift_height in zip(
        plan.lift_arm_waypoints,
        plan.lift_waist_yaw_waypoints,
        heights,
        strict=True,
    ):
        data.qpos[ids.right_arm_qpos_addresses] = arm_positions
        data.qpos[waist_qpos_address] = waist_yaw
        mujoco.mj_forward(model, data)
        expected_position = plan.target_palm_position + np.asarray([0.0, 0.0, lift_height])
        orientation_error = rotation_error_vector(
            plan.target_palm_rotation,
            data.xmat[palm_body_id].reshape(3, 3),
        )
        np.testing.assert_allclose(data.xpos[palm_body_id], expected_position, atol=1e-3)
        assert np.linalg.norm(orientation_error) <= config.ik_orientation_tolerance

    assert plan.lift_arm_waypoints.shape == (
        config.lift_waypoint_count + 1,
        len(RIGHT_ARM_JOINTS),
    )


def test_v31_default_grasp_lifts_and_holds_object(tmp_path):
    pytest.importorskip("mujoco")
    trace_path = tmp_path / "grasp_trace.npz"
    config = MujocoGraspV31Config(
        generated_scene_path=tmp_path / "g1_rh56_grasp_v3_1.xml",
        render_snapshot=False,
        trace_path=trace_path,
        gl_backend="egl",
    )
    result = run_mujoco_grasp_v3_1(config)

    assert result.state_finite
    assert result.simulation_stable
    assert result.grasp_success
    assert not result.dropped_after_lift
    assert result.hold_lifted_fraction == pytest.approx(1.0)
    assert result.hold_contact_fraction == pytest.approx(1.0)
    assert result.final_bottom_clearance > config.min_lift_clearance
    assert result.max_right_hand_contacts > 0
    assert result.ik_final_position_error < 1e-3
    assert result.ik_final_orientation_error_deg < 1.0
    assert result.ik_min_elbow_torso_distance >= config.ik_min_elbow_torso_distance - 1e-4
    assert result.ik_min_wrist_table_clearance >= config.ik_min_wrist_table_clearance - 1e-4
    assert trace_path.is_file()
    trace = np.load(trace_path)
    assert trace["time_s"].shape == (result.completed_steps,)
    assert trace["waist_yaw_command"].shape == (result.completed_steps,)
    assert trace["waist_yaw_position"].shape == (result.completed_steps,)
    assert tuple(trace["phase_names"]) == PHASE_NAMES
