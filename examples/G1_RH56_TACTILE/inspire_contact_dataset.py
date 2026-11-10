# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Episode-safe 64-frame Contact-only windows from annotated Inspire DDS logs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from inspire_dds_adapter import InspireDdsFeatureConfig, InspireDdsRawLog
import numpy as np
import torch
from torch.utils.data import Dataset


HAND_ORDER = ("left", "right")
FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")
TACTILE_DIM = 16
HAND_STATE_DIM = 6
FINGER_COUNT = len(FINGER_NAMES)


@dataclass(frozen=True)
class InspireContactDatasetConfig:
    """Windowing and quality filters for annotated real-hand recordings."""

    history_length: int = 64
    stride: int = 1
    maximum_touch_gap_s: float = 0.10
    event_boundary_margin_s: float = 0.30
    minimum_tactile_valid_fraction: float = 1.0
    require_valid_state_history: bool = True

    def __post_init__(self) -> None:
        if self.history_length <= 0 or self.stride <= 0:
            raise ValueError("history_length and stride must be positive")
        if self.maximum_touch_gap_s <= 0:
            raise ValueError("maximum_touch_gap_s must be positive")
        if self.event_boundary_margin_s < 0:
            raise ValueError("event_boundary_margin_s must be non-negative")
        if not 0 < self.minimum_tactile_valid_fraction <= 1:
            raise ValueError("minimum_tactile_valid_fraction must be in (0, 1]")


@dataclass(frozen=True)
class InspireContactEpisode:
    """One annotated DDS recording and its controlled single-finger identity."""

    log: InspireDdsRawLog
    finger: str
    finger_index: int
    hand_index: int
    trial_id: str

    @property
    def path(self) -> Path:
        return self.log.path

    @property
    def length(self) -> int:
        return len(self.log)


class InspireContactDataset(Dataset[dict[str, Any]]):
    """Build fixed histories without mixing trajectories or unobserved hands.

    The active hand is supervised for all five fingers. During a controlled
    single-finger trial, the annotated finger follows the experiment event
    label and the other four fingers are valid negatives. The unrecorded hand
    is masked and never treated as a negative example.
    """

    def __init__(
        self,
        paths: str | Path | Sequence[str | Path],
        config: InspireContactDatasetConfig | None = None,
        *,
        feature_config: InspireDdsFeatureConfig | None = None,
    ) -> None:
        self.config = config or InspireContactDatasetConfig()
        self.feature_config = feature_config or InspireDdsFeatureConfig()
        resolved_paths = resolve_inspire_contact_paths(paths)
        self.episodes = tuple(
            _load_contact_episode(path, self.feature_config) for path in resolved_paths
        )
        self._sample_index: list[tuple[int, int]] = []
        self._filter_counts = {
            "candidate_windows": 0,
            "accepted_windows": 0,
            "annotation_invalid": 0,
            "event_boundary": 0,
            "touch_gap": 0,
            "state_invalid": 0,
            "tactile_invalid": 0,
        }
        self._episode_sample_counts = np.zeros(len(self.episodes), dtype=np.int64)
        for episode_index, episode in enumerate(self.episodes):
            self._append_episode_windows(episode_index, episode)
        if not self._sample_index:
            raise ValueError(
                "No usable Contact windows remain after annotation, gap, and validity filters"
            )

    def __len__(self) -> int:
        return len(self._sample_index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode_index, end_index = self._sample_index[index]
        episode = self.episodes[episode_index]
        log = episode.log
        start_index = end_index - self.config.history_length + 1
        frame_slice = slice(start_index, end_index + 1)

        tactile = np.zeros(
            (len(HAND_ORDER), self.config.history_length, TACTILE_DIM),
            dtype=np.float32,
        )
        hand_position = np.zeros(
            (len(HAND_ORDER), self.config.history_length, HAND_STATE_DIM),
            dtype=np.float32,
        )
        hand_velocity = np.zeros_like(hand_position)
        validity = np.zeros_like(tactile, dtype=bool)
        hand_index = episode.hand_index
        tactile[hand_index] = log.tactile[frame_slice]
        hand_position[hand_index] = log.hand_position[frame_slice]
        hand_velocity[hand_index] = log.hand_velocity[frame_slice]
        validity[hand_index] = (
            log.tactile_validity[frame_slice] & log.state_validity[frame_slice, None]
        )

        safe_tactile = np.where(validity, tactile, 0.0)
        tactile_delta = np.zeros_like(safe_tactile)
        pair_valid = validity[:, 1:] & validity[:, :-1]
        tactile_delta[:, 1:] = (safe_tactile[:, 1:] - safe_tactile[:, :-1]) * pair_valid

        contact = np.zeros((len(HAND_ORDER), FINGER_COUNT), dtype=np.float32)
        contact[hand_index, episode.finger_index] = float(log.frame_contact_label[end_index])
        finger_mask = np.zeros_like(contact)
        finger_mask[hand_index] = 1.0

        return {
            "tactile_history": torch.from_numpy(tactile),
            "tactile_delta": torch.from_numpy(tactile_delta),
            "hand_position_history": torch.from_numpy(hand_position),
            "hand_velocity_history": torch.from_numpy(hand_velocity),
            "validity_mask": torch.from_numpy(validity.astype(np.float32)),
            "targets": {
                "contact": torch.from_numpy(contact),
                "finger_mask": torch.from_numpy(finger_mask),
            },
            "episode_index": torch.tensor(episode_index, dtype=torch.long),
            "frame_index": torch.tensor(end_index, dtype=torch.long),
            "time_s": torch.tensor(log.touch_time_s[end_index], dtype=torch.float64),
            "hand_index": torch.tensor(hand_index, dtype=torch.long),
            "finger_index": torch.tensor(episode.finger_index, dtype=torch.long),
            "event_label": str(log.frame_event_label[end_index]),
            "episode_path": str(episode.path),
        }

    @property
    def sample_index(self) -> tuple[tuple[int, int], ...]:
        """Return immutable ``(episode, end-frame)`` pairs for diagnostics."""

        return tuple(self._sample_index)

    def filter_report(self) -> dict[str, Any]:
        """Summarize admission filters and per-trajectory sample coverage."""

        episodes = []
        for index, episode in enumerate(self.episodes):
            episodes.append(
                {
                    "path": str(episode.path),
                    "trial_id": episode.trial_id,
                    "hand": HAND_ORDER[episode.hand_index],
                    "finger": episode.finger,
                    "raw_frames": episode.length,
                    "accepted_windows": int(self._episode_sample_counts[index]),
                }
            )
        return {**self._filter_counts, "episodes": episodes}

    def contact_class_counts(self) -> tuple[np.ndarray, np.ndarray]:
        """Return masked positive and negative counts with shape ``(2, 5)``."""

        positive = np.zeros((len(HAND_ORDER), FINGER_COUNT), dtype=np.int64)
        negative = np.zeros_like(positive)
        for episode_index, end_index in self._sample_index:
            episode = self.episodes[episode_index]
            hand_index = episode.hand_index
            negative[hand_index] += 1
            if episode.log.frame_contact_label[end_index]:
                positive[hand_index, episode.finger_index] += 1
                negative[hand_index, episode.finger_index] -= 1
        return positive, negative

    def _append_episode_windows(
        self,
        episode_index: int,
        episode: InspireContactEpisode,
    ) -> None:
        log = episode.log
        history_length = self.config.history_length
        if episode.length < history_length:
            return

        event_times = np.asarray(log.event_stream()["time_s"], dtype=np.float64)
        gaps = np.diff(log.touch_time_s) > self.config.maximum_touch_gap_s
        gap_prefix = np.concatenate(([0], np.cumsum(gaps, dtype=np.int64)))
        tactile_valid_by_frame = np.mean(log.tactile_validity, axis=1)

        for end_index in range(history_length - 1, episode.length, self.config.stride):
            self._filter_counts["candidate_windows"] += 1
            start_index = end_index - history_length + 1
            if not log.frame_annotation_validity[end_index]:
                self._filter_counts["annotation_invalid"] += 1
                continue
            if event_times.size and np.any(
                np.abs(event_times - log.touch_time_s[end_index])
                <= self.config.event_boundary_margin_s
            ):
                self._filter_counts["event_boundary"] += 1
                continue
            if gap_prefix[end_index] - gap_prefix[start_index] > 0:
                self._filter_counts["touch_gap"] += 1
                continue
            if self.config.require_valid_state_history and not np.all(
                log.state_validity[start_index : end_index + 1]
            ):
                self._filter_counts["state_invalid"] += 1
                continue
            if np.any(
                tactile_valid_by_frame[start_index : end_index + 1]
                < self.config.minimum_tactile_valid_fraction
            ):
                self._filter_counts["tactile_invalid"] += 1
                continue
            self._sample_index.append((episode_index, end_index))
            self._episode_sample_counts[episode_index] += 1
            self._filter_counts["accepted_windows"] += 1


def resolve_inspire_contact_paths(
    paths: str | Path | Sequence[str | Path],
) -> tuple[Path, ...]:
    """Resolve files/directories deterministically and reject duplicate paths."""

    requested: Sequence[str | Path]
    if isinstance(paths, (str, Path)):
        requested = (paths,)
    else:
        requested = paths
    resolved: list[Path] = []
    for requested_path in requested:
        path = Path(requested_path).expanduser()
        if path.is_dir():
            resolved.extend(sorted(path.glob("*.npz")))
        else:
            resolved.append(path)
    unique = tuple(dict.fromkeys(path.resolve() for path in resolved))
    if not unique:
        raise ValueError("No Inspire DDS Contact recordings were provided")
    missing = [str(path) for path in unique if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Inspire DDS recordings do not exist: {missing}")
    return unique


def _load_contact_episode(
    path: Path,
    feature_config: InspireDdsFeatureConfig,
) -> InspireContactEpisode:
    log = InspireDdsRawLog(path, feature_config)
    trial = log.metadata.get("trial", {})
    finger = str(trial.get("finger", "")).strip().lower()
    if finger not in FINGER_NAMES:
        raise ValueError(
            f"{path} must declare one trial finger in metadata; expected {FINGER_NAMES}, "
            f"got {finger!r}"
        )
    if log.schema_version < 2 or not np.any(log.frame_annotation_validity):
        raise ValueError(f"{path} has no usable v2 experiment-event annotations")
    return InspireContactEpisode(
        log=log,
        finger=finger,
        finger_index=FINGER_NAMES.index(finger),
        hand_index=HAND_ORDER.index(log.hand),
        trial_id=str(trial.get("trial_id", path.stem)),
    )
