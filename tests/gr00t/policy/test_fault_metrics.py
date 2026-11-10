# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys

import numpy as np


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from fault_metrics import evaluate_fault_log  # noqa: E402


def make_nan_fault_log() -> dict[str, np.ndarray]:
    steps = 12
    active = np.zeros(steps, dtype=np.float32)
    active[3:6] = 1.0
    clean_left = np.full(steps, 0.2, dtype=np.float32)
    faulty_left = clean_left.copy()
    faulty_left[3:6] = 0.0
    clean_right = np.full(steps, 0.3, dtype=np.float32)

    return {
        "fault_type": np.asarray("nan"),
        "fault_target": np.asarray("left"),
        "fault_active": active,
        "left_valid": 1.0 - active,
        "right_valid": np.ones(steps, dtype=np.float32),
        "left_gate": np.zeros(steps, dtype=np.float32),
        "right_gate": np.ones(steps, dtype=np.float32),
        "clean_left_action": clean_left,
        "faulty_left_action": faulty_left,
        "clean_right_action": clean_right,
        "faulty_right_action": clean_right.copy(),
        "input_guard_intervened": active.copy(),
        "execution_safety_intervened": np.zeros(steps, dtype=np.float32),
        "final_action_finite": np.ones(steps, dtype=np.float32),
    }


def test_nan_fault_metrics_pass_for_detection_isolation_and_recovery():
    metrics = evaluate_fault_log(make_nan_fault_log())

    assert metrics["evaluation_mode"] == "strict_nonfinite"
    assert metrics["invalid_detection_rate"] == 1.0
    assert metrics["faulty_hand_gate_max"] == 0.0
    assert metrics["healthy_hand_action_mae"] == 0.0
    assert metrics["recovery_steps"] == 0
    assert metrics["passed"] is True
    assert all(metrics["checks"].values())


def test_nan_fault_metrics_fail_when_healthy_hand_is_not_isolated():
    data = make_nan_fault_log()
    active = data["fault_active"] > 0.5
    data["faulty_right_action"][active] += 0.1

    metrics = evaluate_fault_log(data)

    assert metrics["healthy_hand_action_mae"] > 0.09
    assert metrics["checks"]["healthy_hand_isolated"] is False
    assert metrics["passed"] is False
