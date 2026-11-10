# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from argparse import Namespace
import csv
import json
from pathlib import Path
import sys


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from run_fault_benchmark import (  # noqa: E402
    FaultBenchmarkCase,
    iter_fault_cases,
    row_from_metrics,
    write_summary,
)


def test_iter_fault_cases_expands_requested_grid():
    args = Namespace(
        fault_types="nan,spike",
        fault_targets="left,right",
        start_steps="10,25",
        durations="5",
        magnitude=2.0,
        delay_steps=4,
        seed=7,
    )

    cases = list(iter_fault_cases(args))

    assert len(cases) == 8
    assert cases[0] == FaultBenchmarkCase("nan", "left", 10, 5, 2.0, 4, 7)
    assert cases[-1] == FaultBenchmarkCase("spike", "right", 25, 5, 2.0, 4, 7)
    assert cases[0].case_id == "nan_left_s010_d005"


def test_write_summary_outputs_csv_and_json(tmp_path):
    case = FaultBenchmarkCase("nan", "left", 25, 15, 1.0, 3, 0)
    metrics = {
        "evaluation_mode": "strict_nonfinite",
        "passed": True,
        "final_finite_ratio": 1.0,
        "invalid_detection_rate": 1.0,
        "faulty_hand_gate_max": 0.0,
        "target_hand_action_mae": 0.0,
        "healthy_hand_action_mae": 0.0,
        "healthy_hand_gate_mean": 0.5,
        "input_guard_fault_rate": 1.0,
        "execution_safety_intervention_ratio": 0.0,
        "recovery_steps": 0,
    }
    row = row_from_metrics(
        case,
        metrics,
        log_path=tmp_path / case.case_id / "fault_replay_log.npz",
        metrics_path=tmp_path / case.case_id / "fault_metrics.json",
    )

    csv_path, json_path = write_summary(tmp_path, [row])

    with csv_path.open("r", newline="", encoding="utf-8") as file:
        csv_rows = list(csv.DictReader(file))
    summary = json.loads(json_path.read_text(encoding="utf-8"))

    assert csv_rows[0]["case_id"] == "nan_left_s025_d015"
    assert csv_rows[0]["passed"] == "True"
    assert summary["case_count"] == 1
    assert summary["strict_passed_count"] == 1
