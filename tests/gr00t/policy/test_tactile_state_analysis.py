# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import sys

import numpy as np
import pytest


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from compare_tactile_state_variants import flatten_variant_rows, parse_variant_spec  # noqa: E402
from tactile_state_analysis import (  # noqa: E402
    calculate_per_finger_metrics,
    calculate_per_finger_phase_metrics,
    save_per_finger_report,
)


def _prediction_arrays() -> dict[str, np.ndarray]:
    shape = (4, 2, 5)
    arrays = {
        "time_s": np.arange(4, dtype=np.float64),
        "normal_force_prediction": np.zeros(shape, dtype=np.float32),
        "normal_force_target": np.zeros(shape, dtype=np.float32),
        "tangential_force_prediction": np.zeros(shape, dtype=np.float32),
        "tangential_force_target": np.zeros(shape, dtype=np.float32),
        "contact_probability": np.full(shape, 0.1, dtype=np.float32),
        "contact_target": np.zeros(shape, dtype=np.float32),
        "slip_probability": np.full(shape, 0.1, dtype=np.float32),
        "slip_target": np.zeros(shape, dtype=np.float32),
    }
    arrays["normal_force_target"][:, 1, 0] = (0.0, 1.0, 2.0, 3.0)
    arrays["normal_force_prediction"][:, 1, 0] = (0.0, 1.1, 1.8, 3.3)
    arrays["tangential_force_target"][:, 1, 0] = (0.0, 0.5, 1.0, 1.5)
    arrays["tangential_force_prediction"][:, 1, 0] = (0.0, 0.5, 1.0, 1.5)
    arrays["contact_target"][:, 1, 0] = (0.0, 1.0, 1.0, 1.0)
    arrays["contact_probability"][:, 1, 0] = (0.1, 0.9, 0.4, 0.8)
    arrays["slip_target"][:, 1, 0] = (0.0, 0.0, 1.0, 1.0)
    arrays["slip_probability"][:, 1, 0] = (0.1, 0.6, 0.8, 0.2)
    return arrays


def test_per_finger_metrics_include_force_tail_error_and_confusion_counts():
    rows = calculate_per_finger_metrics(_prediction_arrays())
    right_thumb = next(row for row in rows if row["side"] == "right" and row["finger"] == "thumb")
    left_thumb = next(row for row in rows if row["side"] == "left" and row["finger"] == "thumb")

    assert len(rows) == 10
    assert right_thumb["normal_force_mae_n"] == pytest.approx(0.15)
    assert right_thumb["normal_force_bias_n"] == pytest.approx(0.05)
    assert right_thumb["tangential_force_rmse_n"] == 0.0
    assert right_thumb["contact_true_positive"] == 2
    assert right_thumb["contact_false_negative"] == 1
    assert right_thumb["contact_f1"] == pytest.approx(0.8)
    assert right_thumb["slip_f1"] == pytest.approx(0.5)
    assert not left_thumb["contact_f1_defined"]
    assert np.isnan(left_thumb["contact_f1"])


def test_phase_metrics_preserve_phase_and_finger_boundaries():
    rows = calculate_per_finger_phase_metrics(
        _prediction_arrays(),
        np.asarray([0, 0, 1, 1]),
        ("approach", "hold"),
    )

    assert len(rows) == 20
    hold_thumb = next(
        row
        for row in rows
        if row["phase"] == "hold" and row["side"] == "right" and row["finger"] == "thumb"
    )
    assert hold_thumb["sample_count"] == 2
    assert hold_thumb["contact_positive_count"] == 2


def test_positive_class_with_no_predictions_has_zero_f1():
    arrays = _prediction_arrays()
    arrays["contact_probability"][:, 1, 0] = 0.1

    right_thumb = next(
        row
        for row in calculate_per_finger_metrics(arrays)
        if row["side"] == "right" and row["finger"] == "thumb"
    )

    assert right_thumb["contact_precision"] == 0.0
    assert right_thumb["contact_recall"] == 0.0
    assert right_thumb["contact_f1"] == 0.0
    assert right_thumb["contact_f1_defined"]


def test_json_report_serializes_undefined_metrics_as_null(tmp_path):
    rows = calculate_per_finger_metrics(_prediction_arrays())
    output = save_per_finger_report(
        tmp_path / "analysis.json",
        overall_metrics={"loss": -1.0},
        finger_rows=rows,
        phase_rows=[],
        metadata={"name": "synthetic"},
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    left_thumb = next(
        row for row in payload["per_finger"] if row["side"] == "left" and row["finger"] == "thumb"
    )

    assert left_thumb["contact_f1"] is None


def test_ablation_variant_spec_and_row_flattening():
    name, directory = parse_variant_spec("weighted = outputs/weighted")
    variants = [
        {"per_finger": [{"variant": "baseline", "finger": "ring"}]},
        {"per_finger": [{"variant": name, "finger": "little"}]},
    ]

    assert name == "weighted"
    assert directory == Path("outputs/weighted")
    assert [row["finger"] for row in flatten_variant_rows(variants)] == ["ring", "little"]


def test_ablation_variant_spec_requires_name_and_directory():
    with pytest.raises(ValueError, match="NAME=DIR"):
        parse_variant_spec("missing-directory")
