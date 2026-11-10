# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Episode-safe 64-frame datasets for bilateral tactile state estimation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from tactile_state_estimator import TactileStateTargets
import torch
from torch.utils.data import Dataset


HAND_ORDER = ("left", "right")
TACTILE_DIM = 16
HAND_STATE_DIM = 6
FINGER_COUNT = 5


@dataclass(frozen=True)
class TactileStateDatasetConfig:
    """Windowing and physical-label thresholds for one dataset build."""

    history_length: int = 64
    stride: int = 1
    hand_swap_augmentation: bool = False
    contact_force_threshold_n: float = 0.05
    contact_release_force_threshold_n: float = 0.05
    contact_onset_frames: int = 1
    contact_release_frames: int = 1
    slip_speed_threshold_mps: float = 0.005
    slip_release_speed_threshold_mps: float = 0.005
    slip_onset_frames: int = 1
    slip_release_frames: int = 1
    minimum_stable_contact_fingers: int = 2
    maximum_stable_slip_fingers: int = FINGER_COUNT
    maximum_stable_relative_speed_mps: float = 0.03
    maximum_stable_normal_force_n: float = 250.0

    def __post_init__(self) -> None:
        if self.history_length <= 0 or self.stride <= 0:
            raise ValueError("history_length and stride must be positive")
        if self.contact_force_threshold_n < 0 or self.slip_speed_threshold_mps < 0:
            raise ValueError("contact and slip thresholds must be non-negative")
        if not 0 <= self.contact_release_force_threshold_n <= self.contact_force_threshold_n:
            raise ValueError("contact release threshold must be in [0, onset threshold]")
        if not 0 <= self.slip_release_speed_threshold_mps <= self.slip_speed_threshold_mps:
            raise ValueError("slip release threshold must be in [0, onset threshold]")
        if (
            min(
                self.contact_onset_frames,
                self.contact_release_frames,
                self.slip_onset_frames,
                self.slip_release_frames,
            )
            <= 0
        ):
            raise ValueError("label onset/release frame counts must be positive")
        if not 1 <= self.minimum_stable_contact_fingers <= FINGER_COUNT:
            raise ValueError("minimum_stable_contact_fingers must be in [1, 5]")
        if not 0 <= self.maximum_stable_slip_fingers <= FINGER_COUNT:
            raise ValueError("maximum_stable_slip_fingers must be in [0, 5]")
        if self.maximum_stable_relative_speed_mps < 0:
            raise ValueError("maximum_stable_relative_speed_mps must be non-negative")
        if self.maximum_stable_normal_force_n <= 0:
            raise ValueError("maximum_stable_normal_force_n must be positive")


@dataclass(frozen=True)
class TactileStateEpisode:
    """One validated trajectory with bilateral inputs and MuJoCo labels."""

    path: Path
    time_s: np.ndarray
    phase_index: np.ndarray
    tactile: np.ndarray
    hand_position: np.ndarray
    hand_velocity: np.ndarray
    validity: np.ndarray
    sensor_health: np.ndarray
    normal_force: np.ndarray
    tangential_force: np.ndarray
    tangential_speed: np.ndarray
    relative_object_velocity: np.ndarray

    @property
    def length(self) -> int:
        return int(self.time_s.shape[0])


@dataclass(frozen=True)
class TactileStateEpisodeLabels:
    """Precomputed sequential labels for one trajectory."""

    contact: np.ndarray
    slip: np.ndarray
    stability: np.ndarray


class TactileStateDataset(Dataset[dict[str, Any]]):
    """Read V3.2 traces and expose fixed histories without crossing episodes."""

    def __init__(
        self,
        paths: str | Path | Sequence[str | Path],
        config: TactileStateDatasetConfig | None = None,
    ) -> None:
        self.config = config or TactileStateDatasetConfig()
        episode_paths = resolve_tactile_episode_paths(paths)
        self.episodes = tuple(load_tactile_state_episode(path) for path in episode_paths)
        self.labels = tuple(
            _build_episode_labels(episode, self.config) for episode in self.episodes
        )
        self._sample_index: list[tuple[int, int, bool]] = []
        for episode_index, episode in enumerate(self.episodes):
            if episode.length < self.config.history_length:
                continue
            first_end = self.config.history_length - 1
            for end_index in range(first_end, episode.length, self.config.stride):
                self._sample_index.append((episode_index, end_index, False))
                if self.config.hand_swap_augmentation:
                    self._sample_index.append((episode_index, end_index, True))
        if not self._sample_index:
            raise ValueError(
                f"No trajectory contains a complete {self.config.history_length}-frame window"
            )

    def __len__(self) -> int:
        return len(self._sample_index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode_index, end_index, hand_swapped = self._sample_index[index]
        episode = self.episodes[episode_index]
        labels = self.labels[episode_index]
        start_index = end_index - self.config.history_length + 1
        frame_slice = slice(start_index, end_index + 1)

        tactile = episode.tactile[frame_slice].transpose(1, 0, 2).copy()
        validity = episode.validity[frame_slice].transpose(1, 0, 2).copy()
        safe_tactile = np.where(validity, tactile, 0.0)
        tactile_delta = np.zeros_like(safe_tactile, dtype=np.float32)
        pair_valid = validity[:, 1:] & validity[:, :-1]
        tactile_delta[:, 1:] = (safe_tactile[:, 1:] - safe_tactile[:, :-1]) * pair_valid

        normal_force = episode.normal_force[end_index]
        tangential_force = episode.tangential_force[end_index]
        tangential_speed = episode.tangential_speed[end_index]
        contact = labels.contact[end_index]
        slip = labels.slip[end_index]
        stability = labels.stability[end_index]
        sensor_health = episode.sensor_health[end_index]

        if hand_swapped:
            tactile = tactile[[1, 0]].copy()
            tactile_delta = tactile_delta[[1, 0]].copy()
            validity = validity[[1, 0]].copy()
            normal_force = normal_force[[1, 0]].copy()
            tangential_force = tangential_force[[1, 0]].copy()
            tangential_speed = tangential_speed[[1, 0]].copy()
            contact = contact[[1, 0]].copy()
            slip = slip[[1, 0]].copy()
            stability = stability[[1, 0]].copy()
            sensor_health = sensor_health[[1, 0]].copy()

        finger_mask = (
            np.isfinite(normal_force)
            & np.isfinite(tangential_force)
            & np.isfinite(tangential_speed)
        )
        channel_mask = np.isfinite(sensor_health)
        targets = {
            "normal_force": _float_tensor(normal_force),
            "tangential_force": _float_tensor(tangential_force),
            "contact": _float_tensor(contact),
            "slip": _float_tensor(slip),
            "sensor_health": _float_tensor(sensor_health),
            "stability": _float_tensor(stability),
            "finger_mask": _float_tensor(finger_mask),
            "channel_mask": _float_tensor(channel_mask),
        }
        return {
            "tactile_history": _float_tensor(tactile),
            "tactile_delta": _float_tensor(tactile_delta),
            "hand_position_history": _float_tensor(
                _history_with_optional_hand_swap(episode.hand_position, frame_slice, hand_swapped)
            ),
            "hand_velocity_history": _float_tensor(
                _history_with_optional_hand_swap(episode.hand_velocity, frame_slice, hand_swapped)
            ),
            "validity_mask": _float_tensor(validity),
            "targets": targets,
            "episode_index": torch.tensor(episode_index, dtype=torch.long),
            "hand_swapped": torch.tensor(hand_swapped, dtype=torch.bool),
            "frame_index": torch.tensor(end_index, dtype=torch.long),
            "time_s": torch.tensor(episode.time_s[end_index], dtype=torch.float64),
            "phase_index": torch.tensor(episode.phase_index[end_index], dtype=torch.long),
            "episode_path": str(episode.path),
        }

    def sampling_weights(
        self,
        *,
        finger_indices: Sequence[int] = (3, 4),
        positive_boost: float = 0.0,
        transition_boost: float = 0.0,
        transition_lookback: int = 16,
    ) -> np.ndarray:
        """Return weights that emphasize rare-finger positives and recent transitions."""
        if not finger_indices or any(
            index < 0 or index >= FINGER_COUNT for index in finger_indices
        ):
            raise ValueError("finger_indices must contain valid finger indices")
        if positive_boost < 0 or transition_boost < 0:
            raise ValueError("sampling boosts must be non-negative")
        if transition_lookback < 2:
            raise ValueError("transition_lookback must be at least 2")

        weights = np.ones(len(self), dtype=np.float64)
        selected_fingers = list(finger_indices)
        for sample_index, (episode_index, end_index, _) in enumerate(self._sample_index):
            labels = self.labels[episode_index]
            if np.any(labels.contact[end_index, :, selected_fingers]) or np.any(
                labels.slip[end_index, :, selected_fingers]
            ):
                weights[sample_index] += positive_boost
            start_index = max(0, end_index - transition_lookback + 1)
            contact = labels.contact[start_index : end_index + 1, :, selected_fingers]
            slip = labels.slip[start_index : end_index + 1, :, selected_fingers]
            if np.any(contact[1:] != contact[:-1]) or np.any(slip[1:] != slip[:-1]):
                weights[sample_index] += transition_boost
        return weights

    def label_transition_counts(self) -> dict[str, np.ndarray]:
        """Count contact/slip state changes over all episodes for each hand/finger."""
        counts = {
            "contact": np.zeros((2, FINGER_COUNT), dtype=np.int64),
            "slip": np.zeros((2, FINGER_COUNT), dtype=np.int64),
        }
        for labels in self.labels:
            counts["contact"] += np.sum(labels.contact[1:] != labels.contact[:-1], axis=0)
            counts["slip"] += np.sum(labels.slip[1:] != labels.slip[:-1], axis=0)
        return counts


def load_tactile_state_episode(path: str | Path) -> TactileStateEpisode:
    """Load one V3.2 NPZ trace and validate the estimator data contract."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Tactile trajectory does not exist: {path}")
    with np.load(path, allow_pickle=False) as trace:
        required_keys = (
            "time_s",
            "left_tactile",
            "right_tactile",
            "left_hand_joint_position",
            "right_hand_joint_position",
            "left_hand_joint_velocity",
            "right_hand_joint_velocity",
            "left_finger_normal_force",
            "right_finger_normal_force",
            "left_finger_tangential_force",
            "right_finger_tangential_force",
            "left_finger_tangential_speed",
            "right_finger_tangential_speed",
            "object_velocity_in_left_hand",
            "object_velocity_in_right_hand",
        )
        missing = [key for key in required_keys if key not in trace]
        if missing:
            raise KeyError(
                f"{path} is missing tactile-state keys {missing}; rerun MuJoCo V3.2 "
                "with trace schema v2"
            )

        time_s = np.asarray(trace["time_s"], dtype=np.float64).copy()
        length = int(time_s.shape[0])
        if time_s.ndim != 1 or length == 0:
            raise ValueError(f"{path}: time_s must be a non-empty one-dimensional array")
        phase_index = _optional_array(
            trace,
            "phase_index",
            np.full(length, -1, dtype=np.int64),
            dtype=np.int64,
        )
        tactile = _stack_hands(trace, "tactile", dtype=np.float32)
        hand_position = _stack_hands(trace, "hand_joint_position", dtype=np.float32)
        hand_velocity = _stack_hands(trace, "hand_joint_velocity", dtype=np.float32)
        normal_force = _stack_hands(trace, "finger_normal_force", dtype=np.float32)
        tangential_force = _stack_hands(trace, "finger_tangential_force", dtype=np.float32)
        tangential_speed = _stack_hands(trace, "finger_tangential_speed", dtype=np.float32)
        relative_object_velocity = np.stack(
            [
                np.asarray(trace[f"object_velocity_in_{side}_hand"], dtype=np.float32)
                for side in HAND_ORDER
            ],
            axis=1,
        )
        finite_tactile = np.isfinite(tactile)
        validity = (
            _optional_stacked_hands(
                trace,
                "tactile_validity",
                finite_tactile,
                dtype=bool,
            )
            & finite_tactile
        )
        sensor_health = _optional_stacked_hands(
            trace,
            "sensor_health",
            np.ones((length, 2, TACTILE_DIM), dtype=np.float32),
            dtype=np.float32,
        )

    _validate_shape(path, "phase_index", phase_index, (length,))
    _validate_shape(path, "tactile", tactile, (length, 2, TACTILE_DIM))
    _validate_shape(path, "hand_position", hand_position, (length, 2, HAND_STATE_DIM))
    _validate_shape(path, "hand_velocity", hand_velocity, (length, 2, HAND_STATE_DIM))
    _validate_shape(path, "validity", validity, (length, 2, TACTILE_DIM))
    _validate_shape(path, "sensor_health", sensor_health, (length, 2, TACTILE_DIM))
    _validate_shape(path, "normal_force", normal_force, (length, 2, FINGER_COUNT))
    _validate_shape(path, "tangential_force", tangential_force, (length, 2, FINGER_COUNT))
    _validate_shape(path, "tangential_speed", tangential_speed, (length, 2, FINGER_COUNT))
    _validate_shape(
        path,
        "relative_object_velocity",
        relative_object_velocity,
        (length, 2, 3),
    )
    for name, values in (
        ("time_s", time_s),
        ("hand_position", hand_position),
        ("hand_velocity", hand_velocity),
        ("normal_force", normal_force),
        ("tangential_force", tangential_force),
        ("tangential_speed", tangential_speed),
        ("relative_object_velocity", relative_object_velocity),
        ("sensor_health", sensor_health),
    ):
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{path}: {name} contains non-finite values")
    if np.any(sensor_health < 0) or np.any(sensor_health > 1):
        raise ValueError(f"{path}: sensor_health must be in [0, 1]")

    return TactileStateEpisode(
        path=path.resolve(),
        time_s=time_s,
        phase_index=phase_index,
        tactile=tactile,
        hand_position=hand_position,
        hand_velocity=hand_velocity,
        validity=validity,
        sensor_health=sensor_health,
        normal_force=normal_force,
        tangential_force=tangential_force,
        tangential_speed=tangential_speed,
        relative_object_velocity=relative_object_velocity,
    )


def resolve_tactile_episode_paths(
    paths: str | Path | Sequence[str | Path],
) -> tuple[Path, ...]:
    """Resolve individual NPZ files or directories in deterministic order."""
    requested = [paths] if isinstance(paths, (str, Path)) else list(paths)
    resolved = []
    for requested_path in requested:
        path = Path(requested_path)
        if path.is_dir():
            resolved.extend(sorted(path.glob("*.npz")))
        else:
            resolved.append(path)
    unique = tuple(dict.fromkeys(path.resolve() for path in resolved))
    if not unique:
        raise ValueError("No tactile trajectory paths were provided")
    return unique


def tactile_state_targets_from_batch(targets: Mapping[str, torch.Tensor]) -> TactileStateTargets:
    """Convert a collated dataset target dictionary to the estimator loss contract."""
    return TactileStateTargets(
        normal_force=targets["normal_force"],
        tangential_force=targets["tangential_force"],
        contact=targets["contact"],
        slip=targets["slip"],
        sensor_health=targets["sensor_health"],
        stability=targets["stability"],
        finger_mask=targets["finger_mask"],
        channel_mask=targets["channel_mask"],
    )


def _build_episode_labels(
    episode: TactileStateEpisode,
    config: TactileStateDatasetConfig,
) -> TactileStateEpisodeLabels:
    contact = _hysteretic_threshold(
        episode.normal_force,
        onset_threshold=config.contact_force_threshold_n,
        release_threshold=config.contact_release_force_threshold_n,
        onset_frames=config.contact_onset_frames,
        release_frames=config.contact_release_frames,
    )
    slip = _hysteretic_threshold(
        episode.tangential_speed,
        onset_threshold=config.slip_speed_threshold_mps,
        release_threshold=config.slip_release_speed_threshold_mps,
        onset_frames=config.slip_onset_frames,
        release_frames=config.slip_release_frames,
        eligibility=contact,
    )
    relative_speed = np.linalg.norm(episode.relative_object_velocity, axis=-1)
    stability = (
        (np.sum(contact, axis=-1) >= config.minimum_stable_contact_fingers)
        & (np.sum(slip, axis=-1) <= config.maximum_stable_slip_fingers)
        & (relative_speed <= config.maximum_stable_relative_speed_mps)
        & (np.sum(episode.normal_force, axis=-1) <= config.maximum_stable_normal_force_n)
    )[..., None]
    return TactileStateEpisodeLabels(
        contact=contact,
        slip=slip,
        stability=stability,
    )


def _hysteretic_threshold(
    values: np.ndarray,
    *,
    onset_threshold: float,
    release_threshold: float,
    onset_frames: int,
    release_frames: int,
    eligibility: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a causal Schmitt trigger with consecutive-frame confirmation."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError("Hysteretic labels expect shape (time, hand, finger)")
    if eligibility is not None and eligibility.shape != values.shape:
        raise ValueError("eligibility must match hysteretic label values")
    output = np.zeros(values.shape, dtype=bool)
    active = np.zeros(values.shape[1:], dtype=bool)
    onset_count = np.zeros(values.shape[1:], dtype=np.int32)
    release_count = np.zeros(values.shape[1:], dtype=np.int32)
    for frame_index, frame_values in enumerate(values):
        eligible = (
            np.ones(values.shape[1:], dtype=bool)
            if eligibility is None
            else eligibility[frame_index]
        )
        active &= eligible
        onset_count = np.where(eligible, onset_count, 0)
        release_count = np.where(eligible, release_count, 0)

        onset_candidate = eligible & ~active & (frame_values >= onset_threshold)
        onset_count = np.where(onset_candidate, onset_count + 1, 0)
        activate = onset_candidate & (onset_count >= onset_frames)
        active |= activate
        onset_count = np.where(active, 0, onset_count)

        release_candidate = active & (frame_values < release_threshold)
        release_count = np.where(release_candidate, release_count + 1, 0)
        deactivate = release_candidate & (release_count >= release_frames)
        active &= ~deactivate
        release_count = np.where(active, release_count, 0)
        output[frame_index] = active
    return output


def _stack_hands(trace: Mapping[str, Any], suffix: str, *, dtype: Any) -> np.ndarray:
    return np.stack(
        [np.asarray(trace[f"{side}_{suffix}"], dtype=dtype) for side in HAND_ORDER],
        axis=1,
    )


def _optional_stacked_hands(
    trace: Mapping[str, Any],
    suffix: str,
    default: np.ndarray,
    *,
    dtype: Any,
) -> np.ndarray:
    keys = [f"{side}_{suffix}" for side in HAND_ORDER]
    if all(key in trace for key in keys):
        return np.stack([np.asarray(trace[key], dtype=dtype) for key in keys], axis=1)
    if any(key in trace for key in keys):
        raise KeyError(f"Bilateral field {suffix!r} must include both left and right arrays")
    return np.asarray(default, dtype=dtype).copy()


def _optional_array(
    trace: Mapping[str, Any],
    key: str,
    default: np.ndarray,
    *,
    dtype: Any,
) -> np.ndarray:
    if key not in trace:
        return np.asarray(default, dtype=dtype).copy()
    return np.asarray(trace[key], dtype=dtype).copy()


def _validate_shape(path: Path, name: str, values: np.ndarray, expected: tuple[int, ...]) -> None:
    if values.shape != expected:
        raise ValueError(f"{path}: {name} must have shape {expected}, got {values.shape}")


def _history_with_optional_hand_swap(
    values: np.ndarray,
    frame_slice: slice,
    hand_swapped: bool,
) -> np.ndarray:
    history = values[frame_slice].transpose(1, 0, 2)
    return history[[1, 0]].copy() if hand_swapped else history


def _float_tensor(values: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(values, dtype=np.float32).copy())
