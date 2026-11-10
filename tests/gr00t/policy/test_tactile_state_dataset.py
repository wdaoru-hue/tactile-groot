# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys

import numpy as np
import pytest


torch = pytest.importorskip("torch")

EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from tactile_state_dataset import (  # noqa: E402
    TactileStateDataset,
    TactileStateDatasetConfig,
    _hysteretic_threshold,
    tactile_state_targets_from_batch,
)
from tactile_state_estimator import (  # noqa: E402
    TactileStateEstimator,
    TactileStateEstimatorConfig,
    tactile_state_multitask_loss,
)


def _write_episode(path: Path, *, length: int, tactile_offset: float) -> None:
    time_s = np.arange(length, dtype=np.float64) * 0.002
    tactile = np.broadcast_to(
        tactile_offset + np.arange(length, dtype=np.float32)[:, None],
        (length, 16),
    ).copy()
    left_tactile = tactile.copy()
    right_tactile = tactile.copy() + 0.25
    right_tactile[-1, -1] = np.nan
    validity = np.ones((length, 16), dtype=bool)
    right_validity = validity.copy()
    right_validity[-1, -1] = False
    sensor_health = np.ones((length, 16), dtype=np.float32)
    right_sensor_health = sensor_health.copy()
    right_sensor_health[-1, 0] = 0.0

    left_normal = np.zeros((length, 5), dtype=np.float32)
    right_normal = np.zeros((length, 5), dtype=np.float32)
    left_normal[:, :2] = 1.0
    right_normal[:, :3] = 1.0
    tangential_force = np.full((length, 5), 0.1, dtype=np.float32)
    left_speed = np.zeros((length, 5), dtype=np.float32)
    right_speed = np.zeros((length, 5), dtype=np.float32)
    right_speed[:, 0] = 0.01
    relative_velocity = np.zeros((length, 3), dtype=np.float32)
    hand_position = np.broadcast_to(
        np.linspace(0.0, 0.5, 6, dtype=np.float32),
        (length, 6),
    ).copy()
    hand_velocity = np.full((length, 6), 0.2, dtype=np.float32)

    np.savez_compressed(
        path,
        trace_schema_version=np.asarray(2, dtype=np.int16),
        time_s=time_s,
        phase_index=np.arange(length, dtype=np.int64) % 6,
        left_tactile=left_tactile,
        right_tactile=right_tactile,
        left_tactile_validity=validity,
        right_tactile_validity=right_validity,
        left_sensor_health=sensor_health,
        right_sensor_health=right_sensor_health,
        left_hand_joint_position=hand_position,
        right_hand_joint_position=hand_position + 0.1,
        left_hand_joint_velocity=hand_velocity,
        right_hand_joint_velocity=hand_velocity + 0.1,
        left_finger_normal_force=left_normal,
        right_finger_normal_force=right_normal,
        left_finger_tangential_force=tangential_force,
        right_finger_tangential_force=tangential_force + 0.1,
        left_finger_tangential_speed=left_speed,
        right_finger_tangential_speed=right_speed,
        object_velocity_in_left_hand=relative_velocity,
        object_velocity_in_right_hand=relative_velocity,
    )


def test_dataset_builds_64_frame_windows_without_crossing_episodes(tmp_path):
    first_path = tmp_path / "episode_01.npz"
    second_path = tmp_path / "episode_02.npz"
    _write_episode(first_path, length=70, tactile_offset=10.0)
    _write_episode(second_path, length=66, tactile_offset=100.0)
    dataset = TactileStateDataset(
        tmp_path,
        TactileStateDatasetConfig(history_length=64, stride=2),
    )

    assert len(dataset) == 6
    first = dataset[0]
    second_episode = dataset[4]
    assert first["tactile_history"].shape == (2, 64, 16)
    assert first["hand_position_history"].shape == (2, 64, 6)
    assert first["hand_velocity_history"].shape == (2, 64, 6)
    assert first["validity_mask"].shape == (2, 64, 16)
    assert first["episode_index"].item() == 0
    assert first["frame_index"].item() == 63
    assert second_episode["episode_index"].item() == 1
    assert torch.all(first["tactile_history"] < 100.0)
    assert torch.all(second_episode["tactile_history"] >= 100.0)
    assert torch.count_nonzero(first["tactile_delta"][:, 0]) == 0
    assert torch.all(first["tactile_delta"][:, 1:] == 1.0)


def test_dataset_constructs_physical_targets_and_reliability_masks(tmp_path):
    path = tmp_path / "episode.npz"
    _write_episode(path, length=64, tactile_offset=0.0)
    sample = TactileStateDataset(path)[0]
    targets = sample["targets"]

    assert targets["normal_force"].shape == (2, 5)
    assert targets["contact"][0].tolist() == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert targets["contact"][1].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
    assert targets["slip"][0].tolist() == [0.0] * 5
    assert targets["slip"][1].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert targets["stability"].squeeze(-1).tolist() == [1.0, 1.0]
    assert targets["sensor_health"][1, 0] == 0.0
    assert sample["validity_mask"][1, -1, -1] == 0.0
    assert torch.isnan(sample["tactile_history"][1, -1, -1])
    assert sample["tactile_delta"][1, -1, -1] == 0.0


def test_hand_swap_augmentation_exposes_both_bilateral_views(tmp_path):
    path = tmp_path / "episode.npz"
    _write_episode(path, length=64, tactile_offset=0.0)
    dataset = TactileStateDataset(
        path,
        TactileStateDatasetConfig(hand_swap_augmentation=True),
    )
    native = dataset[0]
    swapped = dataset[1]

    assert len(dataset) == 2
    assert not native["hand_swapped"]
    assert swapped["hand_swapped"]
    assert torch.allclose(
        native["tactile_history"][1], swapped["tactile_history"][0], equal_nan=True
    )
    assert torch.equal(native["hand_position_history"][1], swapped["hand_position_history"][0])
    assert torch.equal(native["targets"]["contact"][1], swapped["targets"]["contact"][0])
    assert torch.equal(
        native["targets"]["sensor_health"][1], swapped["targets"]["sensor_health"][0]
    )


def test_dataset_batch_runs_estimator_and_multitask_loss(tmp_path):
    path = tmp_path / "episode.npz"
    _write_episode(path, length=65, tactile_offset=0.0)
    dataset = TactileStateDataset(path)
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=2)))
    config = TactileStateEstimatorConfig(
        frame_hidden_dim=16,
        frame_dim=12,
        tcn_channels=(16, 16),
        dilations=(1, 2),
        latent_dim=10,
        head_hidden_dim=12,
        dropout=0.0,
    )
    model = TactileStateEstimator(config)

    estimate = model(
        batch["tactile_history"],
        batch["hand_position_history"],
        batch["hand_velocity_history"],
        validity_mask=batch["validity_mask"],
        tactile_delta=batch["tactile_delta"],
    )
    losses = tactile_state_multitask_loss(
        estimate,
        tactile_state_targets_from_batch(batch["targets"]),
    )

    assert estimate.latent.shape == (2, 2, config.latent_dim)
    assert torch.isfinite(losses["total"])


def test_dataset_reports_old_trace_schema_clearly(tmp_path):
    path = tmp_path / "old_trace.npz"
    np.savez(path, time_s=np.arange(64), left_tactile=np.zeros((64, 16)))

    with pytest.raises(KeyError, match="trace schema v2"):
        TactileStateDataset(path)


def test_hysteretic_threshold_requires_confirmed_onset_and_release():
    values = np.asarray([0.0, 0.06, 0.04, 0.06, 0.06, 0.04, 0.02, 0.02], dtype=np.float32)
    labels = _hysteretic_threshold(
        values[:, None, None],
        onset_threshold=0.05,
        release_threshold=0.03,
        onset_frames=2,
        release_frames=2,
    )

    assert labels[:, 0, 0].tolist() == [False, False, False, False, True, True, True, False]


def test_sampling_weights_emphasize_rare_finger_events(tmp_path):
    path = tmp_path / "rare_finger.npz"
    _write_episode(path, length=70, tactile_offset=0.0)
    with np.load(path, allow_pickle=False) as source:
        payload = {key: source[key].copy() for key in source.files}
    payload["right_finger_normal_force"][66:, 3] = 1.0
    payload["right_finger_tangential_speed"][66:, 3] = 0.01
    np.savez_compressed(path, **payload)
    dataset = TactileStateDataset(path)

    weights = dataset.sampling_weights(
        positive_boost=2.0,
        transition_boost=4.0,
        transition_lookback=8,
    )
    transitions = dataset.label_transition_counts()

    assert weights.shape == (7,)
    assert np.all(weights[:3] == 1.0)
    assert np.all(weights[3:] == 7.0)
    assert transitions["contact"][1, 3] == 1
    assert transitions["slip"][1, 3] == 1
