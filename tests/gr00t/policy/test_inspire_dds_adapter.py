# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys

import numpy as np


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from inspire_dds_adapter import (  # noqa: E402
    POLICY_TACTILE_CHANNEL_NAMES,
    TOUCH_PATCH_SHAPES,
    InspireDdsFeatureConfig,
    InspireDdsRawLog,
)
from real_robot_adapter import AdapterConfig, RecordedInspireDdsAdapter  # noqa: E402
from schema import validate_observation_schema  # noqa: E402


def _write_raw_recording(path: Path) -> None:
    frame_count = 5
    start_ns = 1_000_000_000
    touch_ns = start_ns + np.arange(frame_count, dtype=np.int64) * 10_000_000
    state_ns = touch_ns - 2_000_000
    arrays: dict[str, np.ndarray] = {
        "schema_version": np.asarray(2, dtype=np.int32),
        "hand": np.asarray("right"),
        "metadata_json": np.asarray('{"schema":"inspire_ftp_dds_raw_v1"}'),
        "start_monotonic_ns": np.asarray(start_ns, dtype=np.int64),
        "state_receive_monotonic_ns": state_ns,
        "touch_receive_monotonic_ns": touch_ns,
        "state_angle_act": np.tile(
            np.asarray([0, 100, 200, 300, 400, 500], dtype=np.int16),
            (frame_count, 1),
        ),
        "event_monotonic_ns": start_ns + np.asarray([0, 1_000_000, 25_000_000], dtype=np.int64),
        "event_label": np.asarray(["recording_start", "baseline", "contact_on"]),
    }
    for name, shape in TOUCH_PATCH_SHAPES.items():
        arrays[f"touch_{name}"] = np.zeros((frame_count, *shape), dtype=np.int16)
    arrays["touch_fingerfour_top_touch"][3:] = 600
    arrays["touch_palm_touch"][3:] = 900
    np.savez_compressed(path, **arrays)


def test_raw_dds_log_maps_real_patches_and_joint_order(tmp_path: Path) -> None:
    path = tmp_path / "right_raw.npz"
    _write_raw_recording(path)
    log = InspireDdsRawLog(
        path,
        InspireDdsFeatureConfig(baseline_duration_s=0.015),
    )

    assert len(log) == 5
    assert POLICY_TACTILE_CHANNEL_NAMES[5] == "index_top"
    assert np.isclose(log.tactile[3, 5], 0.6)
    assert np.count_nonzero(log.tactile[3]) == 1
    assert np.allclose(log.hand_position[3], [0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
    assert log.palm_touch.shape == (5, 14, 8)
    assert np.all(log.state_validity)
    assert not log.frame_annotation_validity[0]
    assert np.all(log.frame_annotation_validity[1:])
    assert not np.any(log.frame_contact_label[:3])
    assert np.all(log.frame_contact_label[3:])
    assert log.get_frame(3).event_label == "contact_on"
    assert log.get_frame(3).annotation_valid

    tactile, position, velocity, validity = log.bilateral_estimator_frame(3)
    assert tactile.shape == (2, 16)
    assert position.shape == velocity.shape == (2, 6)
    assert validity.shape == (2, 16)
    assert np.all(tactile[0] == 0.0)
    assert np.isclose(tactile[1, 5], 0.6)
    assert not np.any(validity[0])
    assert np.all(validity[1])


def test_recorded_dds_adapter_emits_read_only_policy_observation(tmp_path: Path) -> None:
    path = tmp_path / "right_raw.npz"
    _write_raw_recording(path)
    adapter = RecordedInspireDdsAdapter(
        path,
        AdapterConfig(image_height=24, image_width=32),
        feature_config=InspireDdsFeatureConfig(baseline_duration_s=0.015),
    )
    adapter.connect()

    for _ in range(4):
        observation = adapter.read_observation()

    validate_observation_schema(observation)
    assert observation["video"]["ego_view"].shape == (1, 1, 24, 32, 3)
    assert np.isclose(observation["state"]["right_tactile"][0, 0, 5], 0.6)
    assert np.all(observation["state"]["left_tactile"] == 0.0)
    assert adapter.last_frame is not None
    assert adapter.last_estimator_input is not None
