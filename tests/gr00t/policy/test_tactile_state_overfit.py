# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys

import numpy as np
import pytest


pytest.importorskip("torch")

EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from train_tactile_state_overfit import (  # noqa: E402
    binary_metrics,
    overfit_acceptance,
    select_probe_indices,
)


def test_probe_indices_span_the_whole_trajectory():
    indices = select_probe_indices(100, 5)

    assert indices == [0, 24, 49, 74, 99]
    assert len(select_probe_indices(3, 20)) == 3


def test_binary_metrics_report_exact_confusion_statistics():
    probability = np.asarray([0.9, 0.8, 0.2, 0.6])
    target = np.asarray([1.0, 0.0, 0.0, 1.0])

    metrics = binary_metrics(probability, target)

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(0.8)
    assert metrics["positive_fraction"] == pytest.approx(0.5)


def test_overfit_acceptance_checks_right_hand_and_force_quality():
    metrics = {
        "right_contact_f1": 0.95,
        "right_slip_f1": 0.94,
        "stability_f1": 0.93,
        "right_normal_force_normalized_mae": 0.08,
        "right_tangential_force_normalized_mae": 0.09,
    }

    assert overfit_acceptance(metrics, relaxed=False)
    metrics["right_slip_f1"] = 0.7
    assert not overfit_acceptance(metrics, relaxed=False)
