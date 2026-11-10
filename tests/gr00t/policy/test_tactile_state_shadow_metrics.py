# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys

import numpy as np
import pytest


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from evaluate_tactile_state_shadow import (  # noqa: E402
    binary_metrics,
    build_hysteretic_truth,
    calculate_shadow_metrics,
    event_latency_metrics,
)


def _metadata() -> dict[str, np.ndarray]:
    return {
        "tactile_state_shadow_contact_force_threshold_n": np.asarray(0.05),
        "tactile_state_shadow_contact_release_force_threshold_n": np.asarray(0.03),
        "tactile_state_shadow_contact_onset_frames": np.asarray(2),
        "tactile_state_shadow_contact_release_frames": np.asarray(2),
        "tactile_state_shadow_slip_speed_threshold_mps": np.asarray(0.005),
        "tactile_state_shadow_slip_release_speed_threshold_mps": np.asarray(0.003),
        "tactile_state_shadow_slip_onset_frames": np.asarray(2),
        "tactile_state_shadow_slip_release_frames": np.asarray(2),
    }


def test_event_latency_reports_one_frame_onset_and_release_delay():
    time_s = np.arange(8, dtype=np.float64) * 0.01
    truth = np.asarray([0, 0, 1, 1, 1, 0, 0, 0], dtype=bool)
    prediction = np.asarray([0, 0, 0, 1, 1, 1, 0, 0], dtype=bool)

    metrics = event_latency_metrics(
        time_s,
        truth,
        prediction,
        np.ones(8, dtype=bool),
    )

    assert metrics["onset_event_count"] == 1
    assert metrics["onset_missed_count"] == 0
    assert metrics["onset_delay_mean_ms"] == pytest.approx(10.0)
    assert metrics["release_event_count"] == 1
    assert metrics["release_missed_count"] == 0
    assert metrics["release_delay_mean_ms"] == pytest.approx(10.0)


def test_event_latency_marks_undetected_truth_event_as_missed():
    metrics = event_latency_metrics(
        np.arange(6, dtype=np.float64) * 0.01,
        np.asarray([0, 1, 1, 1, 0, 0], dtype=bool),
        np.zeros(6, dtype=bool),
        np.ones(6, dtype=bool),
    )

    assert metrics["onset_event_count"] == 1
    assert metrics["onset_detected_count"] == 0
    assert metrics["onset_missed_count"] == 1
    assert np.isnan(metrics["onset_delay_mean_ms"])
    assert metrics["release_detected_count"] == 0
    assert metrics["release_missed_count"] == 1
    assert np.isnan(metrics["release_delay_mean_ms"])


def test_persistent_prediction_cannot_claim_multiple_truth_onsets():
    metrics = event_latency_metrics(
        np.arange(10, dtype=np.float64) * 0.01,
        np.asarray([0, 1, 1, 0, 0, 1, 1, 0, 0, 0], dtype=bool),
        np.asarray([0, 1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=bool),
        np.ones(10, dtype=bool),
    )

    assert metrics["onset_event_count"] == 2
    assert metrics["onset_detected_count"] == 1
    assert metrics["onset_missed_count"] == 1
    assert metrics["release_event_count"] == 2
    assert metrics["release_detected_count"] == 1
    assert metrics["release_missed_count"] == 1


def test_hysteretic_truth_uses_checkpoint_label_definition():
    length = 8
    trace = _metadata()
    for side in ("left", "right"):
        normal = np.zeros((length, 5), dtype=np.float32)
        speed = np.zeros((length, 5), dtype=np.float32)
        normal[1:6, 0] = (0.06, 0.06, 0.04, 0.02, 0.02)
        speed[2:6, 0] = (0.006, 0.006, 0.004, 0.002)
        trace[f"{side}_finger_normal_force"] = normal
        trace[f"{side}_finger_tangential_speed"] = speed

    truth = build_hysteretic_truth(trace)

    assert truth["contact"][:, 1, 0].tolist() == [
        False,
        False,
        True,
        True,
        True,
        False,
        False,
        False,
    ]
    assert truth["slip"][:, 1, 0].tolist() == [False, False, False, True, True, False, False, False]


def test_calculate_shadow_metrics_masks_warmup_and_counts_transitions():
    length = 10
    trace = _metadata()
    trace.update(
        {
            "tactile_state_shadow_enabled": np.asarray(True),
            "time_s": np.arange(length, dtype=np.float64) * 0.01,
            "tactile_state_shadow_ready": np.asarray(
                [False, False, True, True, True, True, True, True, True, True]
            ),
            "tactile_state_shadow_updated": np.asarray(
                [False, False, True, False, True, False, True, False, True, False]
            ),
            "tactile_state_shadow_inference_latency_ms": np.asarray(
                [0.0, 0.0, 2.0, 0.0, 3.0, 0.0, 2.0, 0.0, 3.0, 0.0]
            ),
        }
    )
    normal = np.zeros((length, 2, 5), dtype=np.float32)
    speed = np.zeros_like(normal)
    normal[2:8, :, :] = 0.06
    speed[3:7, :, :] = 0.006
    for hand_index, side in enumerate(("left", "right")):
        trace[f"{side}_finger_normal_force"] = normal[:, hand_index]
        trace[f"{side}_finger_tangential_speed"] = speed[:, hand_index]
    truth = build_hysteretic_truth(trace)
    trace["tactile_state_shadow_contact_state"] = truth["contact"].copy()
    trace["tactile_state_shadow_slip_state"] = truth["slip"].copy()

    rows, summary = calculate_shadow_metrics(trace, minimum_f1=0.7)

    right_thumb_contact = next(
        row
        for row in rows
        if row["side"] == "right" and row["finger"] == "thumb" and row["state"] == "contact"
    )
    assert len(rows) == 20
    assert right_thumb_contact["f1"] == pytest.approx(1.0)
    assert right_thumb_contact["truth_transition_count"] == 2
    assert right_thumb_contact["prediction_transition_count"] == 2
    assert right_thumb_contact["onset_delay_mean_ms"] == pytest.approx(0.0)
    assert summary["ready_sample_count"] == 8
    assert summary["inference_count"] == 4
    assert summary["right_finger_state_pass_count"] == 10
    assert summary["right_dual_state_passed_fingers"] == list(
        ("thumb", "index", "middle", "ring", "little")
    )


def test_binary_metrics_penalizes_false_alarms_and_misses():
    metrics = binary_metrics(
        np.asarray([1, 1, 0, 0], dtype=bool),
        np.asarray([1, 0, 1, 0], dtype=bool),
    )

    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
