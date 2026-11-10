# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys

import numpy as np
import pytest


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from mujoco_grasp_v3_1 import PHASE_NAMES  # noqa: E402
from mujoco_grasp_v3_2 import (  # noqa: E402
    MujocoGraspV32Config,
    _apply_contact_probe,
    run_mujoco_grasp_v3_2,
)
from run_mujoco_grasp_v3_2 import parse_args  # noqa: E402


def test_v32_defaults_add_bounded_tactile_feedback_to_v31():
    config = MujocoGraspV32Config()

    assert config.residual_enabled
    assert config.tactile_history_length == 10
    assert config.residual_control_decimation == 5
    assert config.gate_off_threshold < config.gate_on_threshold
    assert config.max_residual == pytest.approx(0.02)
    assert not config.adaptive_stabilization_enabled
    assert config.adaptive_gain_enabled
    assert not config.slip_hysteresis_enabled
    assert not config.emergency_cooldown_enabled
    assert not config.slip_confidence_enabled
    assert config.tactile_state_shadow_checkpoint is None
    assert config.tactile_state_shadow_inference_decimation == 5
    assert config.total_steps == 4900


def test_v32_rejects_inverted_gate_thresholds():
    with pytest.raises(ValueError, match="gate thresholds"):
        MujocoGraspV32Config(
            gate_on_threshold=0.1,
            gate_off_threshold=0.2,
        ).validate()


def test_contact_probe_smoothly_releases_and_restores_selected_finger():
    config = MujocoGraspV32Config(
        hold_steps=500,
        contact_probe_finger="middle",
        contact_probe_cycles=1,
        contact_probe_start_step=20,
        contact_probe_release_delta=0.3,
        contact_probe_release_steps=50,
        contact_probe_released_steps=50,
        contact_probe_recontact_steps=80,
        contact_probe_recovery_steps=100,
    )
    config.validate()
    nominal = np.full(6, 0.8, dtype=np.float64)

    inactive, stage, cycle = _apply_contact_probe(
        nominal, phase="hold", progress=0.0, config=config
    )
    released, released_stage, released_cycle = _apply_contact_probe(
        nominal, phase="hold", progress=100 / 499, config=config
    )
    recovered, recovery_stage, recovery_cycle = _apply_contact_probe(
        nominal, phase="hold", progress=250 / 499, config=config
    )

    np.testing.assert_allclose(inactive, nominal)
    assert (stage, cycle) == (0, -1)
    assert released_stage == 2 and released_cycle == 0
    assert released[3] == pytest.approx(0.5)
    assert np.count_nonzero(released != nominal) == 1
    assert recovery_stage == 4 and recovery_cycle == 0
    np.testing.assert_allclose(recovered, nominal)


def test_v32_cli_can_disable_residual_and_tune_gate():
    args = parse_args(
        [
            "--disable-residual",
            "--gate-on-threshold",
            "0.12",
            "--control-decimation",
            "3",
            "--pregrasp-arm-positions",
            "-0.6",
            "0.1",
            "-0.5",
            "1.2",
            "-0.4",
            "-0.5",
            "0.0",
            "--legacy-joint-pregrasp",
            "--pregrasp-palm-position-object",
            "-0.15",
            "-0.02",
            "-0.01",
            "--natural-waist-yaw",
            "0.03",
            "--ik-waist-yaw-limit",
            "0.08",
            "--ik-elbow-outward-offset",
            "0.16",
            "--adaptive-stabilization",
            "--enable-slip-hysteresis",
            "--enable-emergency-cooldown",
            "--emergency-cooldown-steps",
            "20",
            "--slip-confidence",
            "--slip-ratio-onset",
            "0.12",
            "--block-positive-thumb-residual",
            "--tactile-state-shadow-checkpoint",
            "/tmp/tactile-state.pt",
            "--tactile-state-shadow-device",
            "cpu",
            "--tactile-state-shadow-decimation",
            "3",
            "--require-success",
        ]
    )

    assert not args.residual_enabled
    assert args.gate_on_threshold == pytest.approx(0.12)
    assert args.control_decimation == 3
    assert args.pregrasp_arm_positions == pytest.approx([-0.6, 0.1, -0.5, 1.2, -0.4, -0.5, 0.0])
    assert not args.cartesian_pregrasp_enabled
    assert args.pregrasp_palm_position_object == pytest.approx([-0.15, -0.02, -0.01])
    assert args.natural_waist_yaw == pytest.approx(0.03)
    assert args.ik_waist_yaw_limit == pytest.approx(0.08)
    assert args.ik_elbow_outward_offset == pytest.approx(0.16)
    assert args.adaptive_stabilization
    assert args.slip_hysteresis
    assert args.emergency_cooldown
    assert args.emergency_cooldown_steps == 20
    assert args.slip_confidence
    assert args.slip_ratio_onset == pytest.approx(0.12)
    assert args.block_positive_thumb_residual
    assert args.tactile_state_shadow_checkpoint == Path("/tmp/tactile-state.pt")
    assert args.tactile_state_shadow_device == "cpu"
    assert args.tactile_state_shadow_decimation == 3
    assert args.require_success


def test_v32_default_grasp_closes_tactile_loop_and_holds_object(tmp_path):
    pytest.importorskip("mujoco")
    trace_path = tmp_path / "grasp_v3_2_trace.npz"
    config = MujocoGraspV32Config(
        generated_scene_path=tmp_path / "g1_rh56_grasp_v3_2.xml",
        render_snapshot=False,
        trace_path=trace_path,
        gl_backend="egl",
    )
    result = run_mujoco_grasp_v3_2(config)

    assert result.state_finite
    assert result.simulation_stable
    assert result.grasp_success
    assert not result.dropped_after_lift
    assert result.hold_lifted_fraction == pytest.approx(1.0)
    assert result.hold_tactile_contact_fraction == pytest.approx(1.0)
    assert result.final_bottom_clearance > config.min_lift_clearance
    assert result.peak_normalized_tactile > 0.0
    assert result.right_gate_active_fraction > 0.0
    assert result.residual_enabled
    assert 0.0 <= result.max_abs_residual <= config.max_residual
    assert result.mapped_right_contact_steps > 0
    assert result.ik_final_position_error < 1e-3
    assert result.ik_final_orientation_error_deg < 1.0
    assert result.ik_min_elbow_torso_distance >= config.ik_min_elbow_torso_distance - 1e-4
    assert result.ik_min_wrist_table_clearance >= config.ik_min_wrist_table_clearance - 1e-4
    assert np.isfinite(result.hold_final_vertical_drift_relative_to_hand)
    assert result.hold_max_downward_slip_relative_to_hand >= 0.0
    assert np.isfinite(result.hold_mean_thumb_vertical_force)
    assert result.hold_peak_thumb_downward_force >= 0.0
    assert np.isfinite(result.hold_axis_tilt_change_deg)
    assert np.isfinite(result.hold_mean_hand_torque_norm)
    assert trace_path.is_file()

    trace = np.load(trace_path)
    assert int(trace["trace_schema_version"]) == 4
    assert tuple(trace["hand_order"]) == ("left", "right")
    assert trace["time_s"].shape == (result.completed_steps,)
    assert trace["left_hand_position"].shape == (result.completed_steps, 3)
    assert trace["right_hand_position"].shape == (result.completed_steps, 3)
    assert trace["object_velocity_in_left_hand"].shape == (result.completed_steps, 3)
    assert trace["right_hand_rotation"].shape == (result.completed_steps, 3, 3)
    assert trace["object_right_hand_offset_world"].shape == (result.completed_steps, 3)
    assert trace["object_right_hand_offset_velocity_world"].shape == (result.completed_steps, 3)
    assert trace["object_position_in_right_hand"].shape == (result.completed_steps, 3)
    assert trace["object_velocity_in_right_hand"].shape == (result.completed_steps, 3)
    assert trace["object_rotation_in_right_hand"].shape == (result.completed_steps, 3, 3)
    assert trace["right_tactile"].shape == (result.completed_steps, 16)
    assert trace["left_hand_joint_position"].shape == (result.completed_steps, 6)
    assert trace["right_hand_joint_position"].shape == (result.completed_steps, 6)
    assert trace["left_hand_joint_velocity"].shape == (result.completed_steps, 6)
    assert trace["right_hand_joint_velocity"].shape == (result.completed_steps, 6)
    assert trace["left_finger_normal_force"].shape == (result.completed_steps, 5)
    assert trace["right_finger_normal_force"].shape == (result.completed_steps, 5)
    assert trace["left_finger_tangential_force"].shape == (result.completed_steps, 5)
    assert trace["right_finger_tangential_force"].shape == (result.completed_steps, 5)
    assert trace["left_finger_tangential_speed"].shape == (result.completed_steps, 5)
    assert trace["right_finger_tangential_speed"].shape == (result.completed_steps, 5)
    assert trace["left_finger_contact"].shape == (result.completed_steps, 5)
    assert trace["right_finger_contact"].shape == (result.completed_steps, 5)
    assert trace["left_finger_slip"].shape == (result.completed_steps, 5)
    assert trace["right_finger_slip"].shape == (result.completed_steps, 5)
    assert trace["left_sensor_health"].shape == (result.completed_steps, 16)
    assert trace["right_sensor_health"].shape == (result.completed_steps, 16)
    assert trace["right_group_force"].shape == (result.completed_steps, 5)
    assert trace["right_tangent_normal_ratio"].shape == (result.completed_steps, 5)
    assert trace["right_slip_confidence"].shape == (result.completed_steps, 5)
    assert trace["right_adaptive_gain"].shape == (result.completed_steps, 5)
    assert trace["right_finger_force_world"].shape == (result.completed_steps, 5, 3)
    assert trace["right_finger_force_hand"].shape == (result.completed_steps, 5, 3)
    assert trace["right_hand_force_world"].shape == (result.completed_steps, 3)
    assert trace["left_hand_force_world"].shape == (result.completed_steps, 3)
    assert trace["left_hand_torque_world"].shape == (result.completed_steps, 3)
    assert trace["right_hand_torque_world"].shape == (result.completed_steps, 3)
    assert trace["residual_command"].shape == (result.completed_steps, 6)
    assert trace["contact_probe_stage"].shape == (result.completed_steps,)
    assert trace["contact_probe_cycle"].shape == (result.completed_steps,)
    assert not np.any(trace["contact_probe_stage"])
    assert trace["waist_yaw_command"].shape == (result.completed_steps,)
    assert trace["waist_yaw_position"].shape == (result.completed_steps,)
    assert trace["safety_cooldown_active"].shape == (result.completed_steps,)
    assert not bool(trace["tactile_state_shadow_enabled"])
    assert trace["tactile_state_shadow_ready"].shape == (result.completed_steps,)
    assert trace["tactile_state_shadow_latent"].shape == (result.completed_steps, 2, 0)
    assert trace["tactile_state_shadow_contact_probability"].shape == (
        result.completed_steps,
        2,
        5,
    )
    assert not np.any(trace["tactile_state_shadow_ready"])
    assert tuple(trace["phase_names"]) == PHASE_NAMES
    assert np.max(trace["left_tactile"], initial=0.0) == 0.0
    np.testing.assert_allclose(
        trace["right_hand_rotation"][-1].T @ trace["right_hand_rotation"][-1],
        np.eye(3),
        atol=1e-6,
    )
