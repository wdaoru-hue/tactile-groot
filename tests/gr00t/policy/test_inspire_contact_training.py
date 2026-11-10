# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import sys

import numpy as np
import pytest


torch = pytest.importorskip("torch")

EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from inspire_contact_dataset import (  # noqa: E402
    FINGER_NAMES,
    InspireContactDataset,
    InspireContactDatasetConfig,
)
from inspire_dds_adapter import TOUCH_PATCH_SHAPES, InspireDdsFeatureConfig  # noqa: E402
from tactile_state_estimator import TactileStateEstimatorConfig  # noqa: E402
from train_inspire_contact import (  # noqa: E402
    ContactTrainingConfig,
    overfit_inspire_contact,
    train_inspire_contact,
)


FINGER_TOP_PATCH = {
    "thumb": "fingerfive_top_touch",
    "index": "fingerfour_top_touch",
    "middle": "fingerthree_top_touch",
    "ring": "fingertwo_top_touch",
    "little": "fingerone_top_touch",
}


def _write_contact_recording(path: Path, *, finger: str, trial_id: str) -> None:
    frame_count = 120
    period_ns = 20_000_000
    start_ns = 1_000_000_000
    touch_ns = start_ns + np.arange(1, frame_count + 1, dtype=np.int64) * period_ns
    state_ns = touch_ns - 2_000_000
    event_offsets_s = np.asarray((0.0, 0.04, 0.70, 1.20, 1.80, 2.40))
    event_labels = np.asarray(
        ("recording_start", "baseline", "contact_on", "hold", "release", "recording_stop")
    )
    metadata = {
        "schema": "inspire_ftp_dds_raw_v2",
        "trial": {
            "trial_id": trial_id,
            "finger": finger,
            "region": "top",
            "pressure_level": "light",
        },
    }
    arrays: dict[str, np.ndarray] = {
        "schema_version": np.asarray(2, dtype=np.int32),
        "hand": np.asarray("right"),
        "metadata_json": np.asarray(json.dumps(metadata)),
        "start_monotonic_ns": np.asarray(start_ns, dtype=np.int64),
        "end_monotonic_ns": np.asarray(start_ns + 2_400_000_000, dtype=np.int64),
        "state_receive_monotonic_ns": state_ns,
        "touch_receive_monotonic_ns": touch_ns,
        "state_angle_act": np.full((frame_count, 6), 500, dtype=np.int16),
        "event_monotonic_ns": start_ns + (event_offsets_s * 1e9).astype(np.int64),
        "event_label": event_labels,
        "event_finger": np.full(event_labels.size, finger),
        "event_region": np.full(event_labels.size, "top"),
        "event_pressure_level": np.full(event_labels.size, "light"),
        "event_trial_id": np.full(event_labels.size, trial_id),
    }
    for name, shape in TOUCH_PATCH_SHAPES.items():
        arrays[f"touch_{name}"] = np.zeros((frame_count, *shape), dtype=np.int16)
    contact = (touch_ns >= start_ns + 700_000_000) & (touch_ns < start_ns + 1_800_000_000)
    arrays[f"touch_{FINGER_TOP_PATCH[finger]}"][contact] = 650
    np.savez_compressed(path, **arrays)


def test_real_contact_dataset_builds_masked_bilateral_windows(tmp_path: Path) -> None:
    path = tmp_path / "R_index_top_light_001.npz"
    _write_contact_recording(path, finger="index", trial_id=path.stem)
    dataset = InspireContactDataset(
        path,
        InspireContactDatasetConfig(
            history_length=8,
            maximum_touch_gap_s=0.05,
            event_boundary_margin_s=0.02,
        ),
        feature_config=InspireDdsFeatureConfig(baseline_duration_s=0.4),
    )

    assert len(dataset) > 50
    assert all(end >= 7 for _, end in dataset.sample_index)
    sample = next(item for item in dataset if item["targets"]["contact"][1, 1] == 1)
    assert sample["tactile_history"].shape == (2, 8, 16)
    assert sample["hand_position_history"].shape == (2, 8, 6)
    assert torch.count_nonzero(sample["validity_mask"][0]) == 0
    assert torch.all(sample["validity_mask"][1] == 1)
    assert sample["targets"]["contact"][1].tolist() == [0, 1, 0, 0, 0]
    assert sample["targets"]["finger_mask"][0].sum() == 0
    assert sample["targets"]["finger_mask"][1].sum() == 5
    positive, negative = dataset.contact_class_counts()
    assert positive[1, 1] > 0
    assert np.all(positive[0] == 0)
    assert np.all(negative[1] > 0)


def test_contact_only_training_entry_writes_reloadable_checkpoint(tmp_path: Path) -> None:
    data_dir = tmp_path / "recordings"
    data_dir.mkdir()
    for suffix in ("001", "002", "003"):
        for finger in FINGER_NAMES:
            name = f"R_{finger}_top_light_{suffix}"
            _write_contact_recording(data_dir / f"{name}.npz", finger=finger, trial_id=name)

    output_dir = tmp_path / "output"
    report = train_inspire_contact(
        data_dir=data_dir,
        output_dir=output_dir,
        dataset_config=InspireContactDatasetConfig(
            history_length=8,
            stride=4,
            maximum_touch_gap_s=0.05,
            event_boundary_margin_s=0.02,
        ),
        feature_config=InspireDdsFeatureConfig(baseline_duration_s=0.4),
        training_config=ContactTrainingConfig(
            epochs=1,
            batch_size=64,
            threshold_steps=9,
            seed=3,
        ),
        model_config=TactileStateEstimatorConfig(
            frame_hidden_dim=16,
            frame_dim=8,
            tcn_channels=(8, 8),
            dilations=(1, 2),
            latent_dim=8,
            head_hidden_dim=8,
            dropout=0.0,
        ),
        device_name="cpu",
    )

    checkpoint_path = Path(report["checkpoint"])
    assert checkpoint_path.is_file()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["task"] == "inspire_dds_contact_only"
    assert checkpoint["supervised_outputs"] == ["contact"]
    assert np.asarray(checkpoint["decision_thresholds"]["contact"]).shape == (2, 5)
    assert report["checkpoint_reload_max_abs_error"] <= 1e-7
    assert len(report["test"]["finger_metrics"]) == 5
    assert (output_dir / "contact_report.json").is_file()
    assert (output_dir / "test_predictions.csv").is_file()
    assert (output_dir / "contact_training_summary.png").is_file()


def test_single_trajectory_overfit_mode_is_explicitly_marked(tmp_path: Path) -> None:
    recording = tmp_path / "R_thumb_top_light_001.npz"
    _write_contact_recording(recording, finger="thumb", trial_id=recording.stem)
    output_dir = tmp_path / "overfit"

    report = overfit_inspire_contact(
        input_path=recording,
        output_dir=output_dir,
        dataset_config=InspireContactDatasetConfig(
            history_length=8,
            stride=4,
            maximum_touch_gap_s=0.05,
            event_boundary_margin_s=0.02,
        ),
        feature_config=InspireDdsFeatureConfig(baseline_duration_s=0.4),
        training_config=ContactTrainingConfig(
            epochs=1,
            batch_size=64,
            threshold_steps=9,
            seed=5,
        ),
        model_config=TactileStateEstimatorConfig(
            frame_hidden_dim=16,
            frame_dim=8,
            tcn_channels=(8, 8),
            dilations=(1, 2),
            latent_dim=8,
            head_hidden_dim=8,
            dropout=0.0,
        ),
        device_name="cpu",
        target_f1=0.5,
    )

    checkpoint = torch.load(report["checkpoint"], map_location="cpu", weights_only=False)
    assert report["finger"] == "thumb"
    assert report["evaluation_protocol"] == "training and evaluation use the same trajectory"
    assert checkpoint["task"] == "inspire_dds_contact_single_trajectory_overfit"
    assert checkpoint["input_path"] == str(recording.resolve())
    assert (output_dir / "overfit_report.json").is_file()
    assert (output_dir / "overfit_summary.png").is_file()
