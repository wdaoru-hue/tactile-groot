# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import sys

import numpy as np


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from audit_inspire_dds_recording import audit_inspire_dds_recording, save_audit_report  # noqa: E402
from inspire_dds_adapter import TOUCH_PATCH_SHAPES  # noqa: E402
from visualize_inspire_dds_recording import visualize_inspire_dds_recording  # noqa: E402


def _write_annotated_recording(path: Path) -> None:
    frame_count = 300
    period_ns = 33_333_333
    start_ns = 10_000_000_000
    touch_ns = start_ns + np.arange(1, frame_count + 1, dtype=np.int64) * period_ns
    state_ns = touch_ns - 2_000_000
    event_offsets_s = np.asarray((0.0, 0.05, 3.20, 4.20, 5.20, 6.20, 7.20, 10.0))
    event_labels = np.asarray(
        (
            "recording_start",
            "baseline",
            "contact_on",
            "hold",
            "slip_on",
            "slip_recovery",
            "release",
            "recording_stop",
        )
    )
    metadata = {
        "schema": "inspire_ftp_dds_raw_v2",
        "trial": {
            "trial_id": "R_index_top_light_test",
            "finger": "index",
            "region": "top",
            "pressure_level": "light",
        },
    }
    arrays: dict[str, np.ndarray] = {
        "schema_version": np.asarray(2, dtype=np.int32),
        "hand": np.asarray("right"),
        "dds_suffix": np.asarray("rt/inspire_hand/right"),
        "device_ip": np.asarray("192.168.123.211"),
        "joint_order": np.asarray(
            ("little_flex", "ring_flex", "middle_flex", "index_flex", "thumb_flex", "thumb_spread")
        ),
        "metadata_json": np.asarray(json.dumps(metadata)),
        "start_monotonic_ns": np.asarray(start_ns, dtype=np.int64),
        "end_monotonic_ns": np.asarray(start_ns + 10_000_000_000, dtype=np.int64),
        "state_receive_monotonic_ns": state_ns,
        "touch_receive_monotonic_ns": touch_ns,
        "state_angle_act": np.column_stack(
            [np.linspace(200 + 20 * joint, 500 + 20 * joint, frame_count) for joint in range(6)]
        ).astype(np.int16),
        "event_monotonic_ns": start_ns + (event_offsets_s * 1e9).astype(np.int64),
        "event_wall_time_ns": (event_offsets_s * 1e9).astype(np.int64),
        "event_sequence": np.arange(event_labels.size, dtype=np.int64),
        "event_label": event_labels,
        "invalid_state_events": np.asarray(0, dtype=np.int64),
        "invalid_control_events": np.asarray(0, dtype=np.int64),
        "invalid_touch_events": np.asarray(0, dtype=np.int64),
    }
    event_fields = {
        "finger": "index",
        "region": "top",
        "pressure_level": "light",
        "object_id": "calibration_probe",
        "trial_id": "R_index_top_light_test",
        "note": "",
    }
    for field, value in event_fields.items():
        arrays[f"event_{field}"] = np.full(event_labels.size, value)
    for field in ("pos_act", "force_act", "current", "err", "status", "temperature"):
        arrays[f"state_{field}"] = np.zeros((frame_count, 6), dtype=np.int16)
    for name, shape in TOUCH_PATCH_SHAPES.items():
        arrays[f"touch_{name}"] = np.zeros((frame_count, *shape), dtype=np.int16)

    contact = (touch_ns >= start_ns + 3_200_000_000) & (touch_ns < start_ns + 7_200_000_000)
    slip = (touch_ns >= start_ns + 5_200_000_000) & (touch_ns < start_ns + 6_200_000_000)
    index_top = arrays["touch_fingerfour_top_touch"]
    index_top[contact] = 500
    index_top[slip, :, :4] = 750
    np.savez_compressed(path, **arrays)


def test_audit_accepts_well_formed_annotated_recording(tmp_path: Path) -> None:
    recording = tmp_path / "annotated_right.npz"
    _write_annotated_recording(recording)

    report = audit_inspire_dds_recording(recording)

    assert report["status"] == "PASS"
    assert report["events"]["sequence_errors"] == []
    assert report["baseline"]["source"] == "annotated"
    assert report["annotations"]["supervised_frame_count"] >= 64
    assert report["annotations"]["contact_frame_count"] > 0
    assert report["annotations"]["slip_frame_count"] > 0
    assert report["tactile"]["strongest_channel"] == "index_top"
    assert report["tactile"]["channels"]["index_top"]["peak"] >= 0.5

    output = save_audit_report(tmp_path / "audit.json", report)
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["status"] == "PASS"


def test_visualizer_writes_real_data_dashboard(tmp_path: Path) -> None:
    recording = tmp_path / "annotated_right.npz"
    _write_annotated_recording(recording)

    output = visualize_inspire_dds_recording(
        recording,
        tmp_path / "diagnostics.png",
        channel="auto",
    )

    assert output.is_file()
    assert output.stat().st_size > 10_000
