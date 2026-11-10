# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys

import numpy as np
import pytest


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from evaluate_tactile_state_all_fingers import calculate_all_finger_metrics  # noqa: E402
from generate_tactile_state_trajectories import _scenario_config, default_scenarios  # noqa: E402
from generate_tactile_state_v2 import v2_scenarios  # noqa: E402
from train_tactile_state_multitrajectory import (  # noqa: E402
    MultiTrajectoryTrainingConfig,
    calibrate_binary_threshold,
    calibrate_per_finger_thresholds,
    threshold_matrices,
    validation_selection_score,
)


def test_default_multitrajectory_scenarios_are_disjoint_and_varied():
    scenarios = default_scenarios()
    train = [scenario for scenario in scenarios if scenario.split == "train"]
    val = [scenario for scenario in scenarios if scenario.split == "val"]
    test = [scenario for scenario in scenarios if scenario.split == "test"]

    assert len(train) == 7
    assert len(val) == 4
    assert len(test) == 3
    assert len({scenario.name for scenario in scenarios}) == len(scenarios)
    assert {scenario.seed for scenario in train}.isdisjoint({scenario.seed for scenario in val})
    assert {scenario.seed for scenario in train + val}.isdisjoint(
        {scenario.seed for scenario in test}
    )
    assert len({scenario.sliding_friction for scenario in scenarios}) > 3
    assert len({scenario.tactile_delay_steps for scenario in val}) == 3


def test_v2_scenarios_expand_finger_and_contact_dynamics_with_sealed_test_split(tmp_path):
    scenarios = v2_scenarios()
    train = [scenario for scenario in scenarios if scenario.split == "train"]
    val = [scenario for scenario in scenarios if scenario.split == "val"]
    test = [scenario for scenario in scenarios if scenario.split == "test"]

    assert (len(train), len(val), len(test)) == (17, 7, 4)
    assert len({scenario.name for scenario in scenarios}) == len(scenarios)
    assert {scenario.seed for scenario in train}.isdisjoint({scenario.seed for scenario in val})
    assert {scenario.seed for scenario in train + val}.isdisjoint(
        {scenario.seed for scenario in test}
    )
    assert min(scenario.sliding_friction for scenario in train) < 2.0
    assert max(scenario.sliding_friction for scenario in train) > 4.5
    assert len({scenario.index_command for scenario in train}) >= 5
    assert len({scenario.middle_command for scenario in train}) >= 5
    assert len({scenario.ring_command for scenario in train}) >= 5
    assert len({scenario.little_command for scenario in train}) >= 5
    probes = [scenario for scenario in train + val if scenario.contact_probe_finger]
    assert {scenario.contact_probe_finger for scenario in probes} == {"middle", "little"}
    assert all(not scenario.residual_enabled for scenario in probes)

    sample = train[0]
    config = _scenario_config(
        sample,
        scene_path=tmp_path / "scene.xml",
        trace_path=tmp_path / "trace.npz",
    )
    assert config.object_yaw == sample.object_yaw
    assert config.grasp_hand_command == (
        sample.thumb_rotation_command,
        sample.thumb_command,
        sample.index_command,
        sample.middle_command,
        sample.ring_command,
        sample.little_command,
    )
    assert config.lift_height == sample.lift_height_m
    assert config.tactile_smoothing == sample.tactile_smoothing


def test_threshold_calibration_uses_validation_f1_and_explicit_threshold():
    probability = np.asarray([0.2, 0.35, 0.45, 0.8], dtype=np.float32)
    target = np.asarray([0.0, 1.0, 1.0, 1.0], dtype=np.float32)

    result, curve = calibrate_binary_threshold(probability, target, (0.3, 0.4, 0.5))

    assert result["calibrated"]
    assert result["raw"]["f1"] == pytest.approx(0.5)
    assert result["best"]["threshold"] == pytest.approx(0.3)
    assert result["best"]["f1"] == pytest.approx(1.0)
    assert len(curve) == 3


def test_threshold_calibration_keeps_default_when_gain_is_not_meaningful():
    result, _ = calibrate_binary_threshold(
        np.asarray([0.1, 0.8], dtype=np.float32),
        np.asarray([0.0, 1.0], dtype=np.float32),
        (0.3, 0.4),
        minimum_f1_gain=0.005,
    )

    assert result["supported"]
    assert not result["calibrated"]
    assert result["best"]["threshold"] == pytest.approx(0.5)
    assert "below" in result["reason"]


def test_threshold_calibration_rejects_low_quality_extreme_threshold():
    result, _ = calibrate_binary_threshold(
        np.asarray([0.4, 0.4, 0.4, 0.4], dtype=np.float32),
        np.asarray([0.0, 1.0, 0.0, 1.0], dtype=np.float32),
        (0.1, 0.2, 0.3),
        minimum_calibrated_f1=0.7,
    )

    assert result["supported"]
    assert not result["calibrated"]
    assert result["best"]["threshold"] == pytest.approx(0.5)
    assert "required" in result["reason"]


def test_per_finger_calibration_leaves_unsupported_left_hand_at_default():
    shape = (4, 2, 5)
    predictions = {
        "contact_probability": np.full(shape, 0.1, dtype=np.float32),
        "contact_target": np.zeros(shape, dtype=np.float32),
        "slip_probability": np.full(shape, 0.1, dtype=np.float32),
        "slip_target": np.zeros(shape, dtype=np.float32),
    }
    predictions["contact_probability"][:, 1, 3] = (0.2, 0.35, 0.45, 0.8)
    predictions["contact_target"][:, 1, 3] = (0.0, 1.0, 1.0, 1.0)
    predictions["slip_probability"][:, 1, 3] = (0.2, 0.35, 0.45, 0.8)
    predictions["slip_target"][:, 1, 3] = (0.0, 1.0, 1.0, 1.0)

    rows, _ = calibrate_per_finger_thresholds(predictions, (0.3, 0.4, 0.5))
    matrices = threshold_matrices(rows)
    left_ring = next(
        row
        for row in rows
        if row["state"] == "contact" and row["side"] == "left" and row["finger"] == "ring"
    )

    assert not left_ring["calibrated"]
    assert matrices["contact"][0][3] == pytest.approx(0.5)
    assert matrices["contact"][1][3] == pytest.approx(0.3)
    right_ring = next(
        row
        for row in rows
        if row["state"] == "contact" and row["side"] == "right" and row["finger"] == "ring"
    )
    assert right_ring["grid_best_f1"] == pytest.approx(1.0)


def test_validation_selection_score_emphasizes_ring_without_excluding_other_fingers():
    rows = [
        {"side": "right", "finger": "ring", "calibrated": True, "f1": 0.6},
        {"side": "right", "finger": "index", "calibrated": True, "f1": 1.0},
        {"side": "left", "finger": "ring", "calibrated": True, "f1": 0.0},
    ]

    score = validation_selection_score(rows, ring_multiplier=2.0)

    assert score == pytest.approx((2.0 * 0.6 + 1.0) / 3.0)


def test_multitrajectory_config_rejects_invalid_threshold_grid():
    with pytest.raises(ValueError, match="threshold bounds"):
        MultiTrajectoryTrainingConfig(threshold_min=0.9, threshold_max=0.1).validate()

    with pytest.raises(ValueError, match="sampling_finger_indices"):
        MultiTrajectoryTrainingConfig(sampling_finger_indices=(2, 5)).validate()


def test_all_finger_metrics_require_episode_coverage_and_state_quality():
    shape = (4, 2, 5)
    target = np.broadcast_to(
        np.asarray([0.0, 1.0, 0.0, 1.0], dtype=np.float32)[:, None, None],
        shape,
    ).copy()
    probability = np.where(target > 0, 0.9, 0.1).astype(np.float32)
    arrays = {
        "episode_index": np.asarray([0, 0, 1, 1]),
        "normal_force_prediction": np.zeros(shape, dtype=np.float32),
        "normal_force_target": np.zeros(shape, dtype=np.float32),
        "tangential_force_prediction": np.zeros(shape, dtype=np.float32),
        "tangential_force_target": np.zeros(shape, dtype=np.float32),
        "contact_probability": probability,
        "contact_target": target,
        "slip_probability": probability,
        "slip_target": target,
    }
    thresholds = {
        "contact": np.full((2, 5), 0.5).tolist(),
        "slip": np.full((2, 5), 0.5).tolist(),
    }

    aggregate, episodes = calculate_all_finger_metrics(
        arrays,
        thresholds,
        episode_count=2,
        minimum_positive_episodes=2,
        minimum_state_f1=0.7,
    )

    assert len(aggregate) == 10
    assert len(episodes) == 20
    assert all(row["passed"] for row in aggregate)
    assert all(row["contact_positive_episode_count"] == 2 for row in aggregate)
