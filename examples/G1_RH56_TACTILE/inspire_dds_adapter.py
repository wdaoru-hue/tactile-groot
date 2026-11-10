# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Translate recorded Inspire DDS events into the 16-channel policy contract."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np


RAW_HAND_JOINT_ORDER = (
    "little_flex",
    "ring_flex",
    "middle_flex",
    "index_flex",
    "thumb_flex",
    "thumb_spread",
)
POLICY_HAND_JOINT_ORDER = (
    "thumb_spread",
    "thumb_flex",
    "index_flex",
    "middle_flex",
    "ring_flex",
    "little_flex",
)
RAW_TO_POLICY_JOINT_INDICES = np.asarray((5, 4, 3, 2, 1, 0), dtype=np.int64)

TOUCH_PATCH_SHAPES: dict[str, tuple[int, int]] = {
    "fingerone_tip_touch": (3, 3),
    "fingerone_top_touch": (12, 8),
    "fingerone_palm_touch": (10, 8),
    "fingertwo_tip_touch": (3, 3),
    "fingertwo_top_touch": (12, 8),
    "fingertwo_palm_touch": (10, 8),
    "fingerthree_tip_touch": (3, 3),
    "fingerthree_top_touch": (12, 8),
    "fingerthree_palm_touch": (10, 8),
    "fingerfour_tip_touch": (3, 3),
    "fingerfour_top_touch": (12, 8),
    "fingerfour_palm_touch": (10, 8),
    "fingerfive_tip_touch": (3, 3),
    "fingerfive_top_touch": (12, 8),
    "fingerfive_middle_touch": (3, 3),
    "fingerfive_palm_touch": (12, 8),
    "palm_touch": (14, 8),
}

# This order matches TACTILE_SENSOR_LINK_NAMES in rh56_joint_mapping.py.
POLICY_TACTILE_PATCHES = (
    "fingerfive_tip_touch",
    "fingerfive_top_touch",
    "fingerfive_middle_touch",
    "fingerfive_palm_touch",
    "fingerfour_tip_touch",
    "fingerfour_top_touch",
    "fingerfour_palm_touch",
    "fingerthree_tip_touch",
    "fingerthree_top_touch",
    "fingerthree_palm_touch",
    "fingertwo_tip_touch",
    "fingertwo_top_touch",
    "fingertwo_palm_touch",
    "fingerone_tip_touch",
    "fingerone_top_touch",
    "fingerone_palm_touch",
)
POLICY_TACTILE_CHANNEL_NAMES = (
    "thumb_tip",
    "thumb_top",
    "thumb_middle",
    "thumb_palm",
    "index_tip",
    "index_top",
    "index_palm",
    "middle_tip",
    "middle_top",
    "middle_palm",
    "ring_tip",
    "ring_top",
    "ring_palm",
    "little_tip",
    "little_top",
    "little_palm",
)
CHANNEL_TO_PATCH = dict(zip(POLICY_TACTILE_CHANNEL_NAMES, POLICY_TACTILE_PATCHES, strict=True))
TACTILE_DIM = len(POLICY_TACTILE_PATCHES)
HAND_STATE_DIM = len(POLICY_HAND_JOINT_ORDER)
RAW_STATE_FIELDS = (
    "pos_act",
    "angle_act",
    "force_act",
    "current",
    "err",
    "status",
    "temperature",
)
EVENT_FIELDS = (
    "label",
    "finger",
    "region",
    "pressure_level",
    "object_id",
    "trial_id",
    "note",
)


@dataclass(frozen=True)
class InspireDdsFeatureConfig:
    """Calibration and reduction used at the real-hardware boundary."""

    baseline_duration_s: float = 3.0
    top_taxel_fraction: float = 0.10
    tactile_raw_full_scale: float = 1000.0
    hand_angle_raw_full_scale: float = 1000.0
    maximum_state_age_s: float = 0.10

    def validate(self) -> None:
        if self.baseline_duration_s < 0:
            raise ValueError("baseline_duration_s must be non-negative")
        if not 0 < self.top_taxel_fraction <= 1:
            raise ValueError("top_taxel_fraction must be in (0, 1]")
        if self.tactile_raw_full_scale <= 0 or self.hand_angle_raw_full_scale <= 0:
            raise ValueError("raw full-scale values must be positive")
        if self.maximum_state_age_s <= 0:
            raise ValueError("maximum_state_age_s must be positive")


@dataclass(frozen=True)
class InspireDdsFrame:
    """One causal state/tactile sample aligned to a tactile DDS callback."""

    time_s: float
    tactile: np.ndarray
    tactile_validity: np.ndarray
    hand_position: np.ndarray
    hand_velocity: np.ndarray
    state_valid: bool
    state_age_s: float
    event_label: str = ""
    contact_label: bool = False
    slip_label: bool = False
    annotation_valid: bool = False


class InspireDdsRawLog:
    """Validated, calibrated view over one ``record_dds_raw.py`` NPZ file."""

    def __init__(
        self,
        path: str | Path,
        config: InspireDdsFeatureConfig | None = None,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        self.config = config or InspireDdsFeatureConfig()
        self.config.validate()
        if not self.path.is_file():
            raise FileNotFoundError(f"Inspire DDS recording does not exist: {self.path}")

        with np.load(self.path, allow_pickle=False) as source:
            self._arrays = {key: np.asarray(source[key]).copy() for key in source.files}
        self._validate()

        self.schema_version = int(self._arrays["schema_version"].item())
        self.hand = str(self._arrays["hand"].item())
        self.metadata = json.loads(str(self._arrays["metadata_json"].item()))
        self.touch_time_s = (
            self._arrays["touch_receive_monotonic_ns"].astype(np.float64)
            - float(self._arrays["start_monotonic_ns"].item())
        ) / 1e9
        self.state_time_s = (
            self._arrays["state_receive_monotonic_ns"].astype(np.float64)
            - float(self._arrays["start_monotonic_ns"].item())
        ) / 1e9

        self._baseline = self._estimate_baseline()
        self.tactile, self.tactile_validity = self._extract_tactile_features()
        self._state_indices, self.state_age_s, self.state_validity = self._align_state()
        self.hand_position, self.hand_velocity = self._extract_hand_state()
        (
            self.frame_event_label,
            self.frame_contact_label,
            self.frame_slip_label,
            self.frame_annotation_validity,
        ) = self._expand_event_annotations()

    def __len__(self) -> int:
        return int(self.touch_time_s.size)

    @property
    def recording_duration_s(self) -> float:
        """Return recorder lifetime from start through atomic stop."""

        return float(
            (self._arrays["end_monotonic_ns"].item() - self._arrays["start_monotonic_ns"].item())
            / 1e9
        )

    @property
    def palm_touch(self) -> np.ndarray:
        """Return the full palm matrix, which is outside the current 16-D contract."""

        return self._arrays["touch_palm_touch"].copy()

    def raw_touch_patch(self, patch_or_channel: str) -> np.ndarray:
        """Return one complete raw taxel stream by DDS patch or policy channel name."""

        patch = CHANNEL_TO_PATCH.get(patch_or_channel, patch_or_channel)
        if patch not in TOUCH_PATCH_SHAPES:
            raise KeyError(f"Unknown Inspire tactile patch or channel: {patch_or_channel}")
        return self._arrays[f"touch_{patch}"].copy()

    def touch_baseline(self, patch_or_channel: str) -> np.ndarray:
        """Return the per-taxel baseline estimated by this log's feature config."""

        patch = CHANNEL_TO_PATCH.get(patch_or_channel, patch_or_channel)
        if patch not in self._baseline:
            raise KeyError(f"Unknown Inspire tactile patch or channel: {patch_or_channel}")
        return self._baseline[patch].copy()

    def raw_state(self, field: str) -> np.ndarray:
        """Return one complete six-channel hand-state stream."""

        if field not in RAW_STATE_FIELDS:
            raise KeyError(f"Unknown Inspire hand-state field: {field}")
        key = f"state_{field}"
        if key not in self._arrays:
            raise KeyError(f"Raw DDS recording is missing {key}")
        return self._arrays[key].copy()

    def event_stream(self) -> dict[str, np.ndarray]:
        """Return timestamped v2 annotations, or stable empty arrays for v1 logs."""

        count = int(self._arrays.get("event_monotonic_ns", np.empty(0)).size)
        result = {
            "time_s": (
                (
                    self._arrays["event_monotonic_ns"].astype(np.float64)
                    - float(self._arrays["start_monotonic_ns"].item())
                )
                / 1e9
                if count
                else np.empty(0, dtype=np.float64)
            )
        }
        for field in EVENT_FIELDS:
            result[field] = self._arrays.get(
                f"event_{field}",
                np.full(count, "", dtype="<U1"),
            ).astype(str, copy=True)
        return result

    def invalid_event_counts(self) -> dict[str, int]:
        """Return recorder-side callback validation failures by DDS stream."""

        return {
            stream: int(self._arrays.get(f"invalid_{stream}_events", np.asarray(0)).item())
            for stream in ("state", "touch", "control")
        }

    def get_frame(self, index: int) -> InspireDdsFrame:
        if index < 0 or index >= len(self):
            raise IndexError(f"DDS frame index {index} is out of range for length {len(self)}")
        state_valid = bool(self.state_validity[index])
        return InspireDdsFrame(
            time_s=float(self.touch_time_s[index]),
            tactile=self.tactile[index].copy(),
            tactile_validity=self.tactile_validity[index].copy(),
            hand_position=self.hand_position[index].copy(),
            hand_velocity=self.hand_velocity[index].copy(),
            state_valid=state_valid,
            state_age_s=float(self.state_age_s[index]),
            event_label=str(self.frame_event_label[index]),
            contact_label=bool(self.frame_contact_label[index]),
            slip_label=bool(self.frame_slip_label[index]),
            annotation_valid=bool(self.frame_annotation_validity[index]),
        )

    def bilateral_estimator_frame(
        self,
        index: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return bilateral arrays accepted by ``TactileStateShadowRuntime.observe``."""

        frame = self.get_frame(index)
        tactile = np.zeros((2, TACTILE_DIM), dtype=np.float32)
        position = np.zeros((2, HAND_STATE_DIM), dtype=np.float32)
        velocity = np.zeros((2, HAND_STATE_DIM), dtype=np.float32)
        validity = np.zeros((2, TACTILE_DIM), dtype=bool)
        hand_index = 0 if self.hand == "left" else 1
        tactile[hand_index] = frame.tactile
        position[hand_index] = frame.hand_position
        velocity[hand_index] = frame.hand_velocity
        validity[hand_index] = frame.tactile_validity & frame.state_valid
        return tactile, position, velocity, validity

    def _validate(self) -> None:
        required = {
            "schema_version",
            "hand",
            "metadata_json",
            "start_monotonic_ns",
            "state_receive_monotonic_ns",
            "touch_receive_monotonic_ns",
            "state_angle_act",
            *(f"touch_{name}" for name in TOUCH_PATCH_SHAPES),
        }
        missing = sorted(required.difference(self._arrays))
        if missing:
            raise KeyError(f"{self.path} is missing raw DDS fields: {missing}")
        if int(self._arrays["schema_version"].item()) not in (1, 2):
            raise ValueError(f"Unsupported raw DDS schema version in {self.path}")
        hand = str(self._arrays["hand"].item())
        if hand not in ("left", "right"):
            raise ValueError(f"Recorded hand must be left or right, got {hand!r}")

        state_count = self._arrays["state_receive_monotonic_ns"].size
        touch_count = self._arrays["touch_receive_monotonic_ns"].size
        if state_count == 0 or touch_count == 0:
            raise ValueError("Raw DDS replay requires at least one state and one tactile event")
        if self._arrays["state_angle_act"].shape != (state_count, HAND_STATE_DIM):
            raise ValueError("state_angle_act must have shape (state_events, 6)")
        for name, shape in TOUCH_PATCH_SHAPES.items():
            actual = self._arrays[f"touch_{name}"].shape
            expected = (touch_count, *shape)
            if actual != expected:
                raise ValueError(f"touch_{name} must have shape {expected}, got {actual}")

        state_times = self._arrays["state_receive_monotonic_ns"]
        touch_times = self._arrays["touch_receive_monotonic_ns"]
        if np.any(np.diff(state_times) < 0) or np.any(np.diff(touch_times) < 0):
            raise ValueError("DDS callback timestamps must be monotonic within each stream")

    def _estimate_baseline(self) -> dict[str, np.ndarray]:
        relative_time = self.touch_time_s - self.touch_time_s[0]
        count = int(np.searchsorted(relative_time, self.config.baseline_duration_s, side="right"))
        count = min(len(self), max(1, count))
        return {
            name: np.median(self._arrays[f"touch_{name}"][:count], axis=0).astype(np.float32)
            for name in TOUCH_PATCH_SHAPES
        }

    def _extract_tactile_features(self) -> tuple[np.ndarray, np.ndarray]:
        features = []
        validity = []
        for name in POLICY_TACTILE_PATCHES:
            raw = self._arrays[f"touch_{name}"].astype(np.float32)
            finite = np.all(np.isfinite(raw), axis=tuple(range(1, raw.ndim)))
            corrected = np.maximum(raw - self._baseline[name], 0.0).reshape(len(self), -1)
            top_count = max(
                1,
                int(np.ceil(corrected.shape[1] * self.config.top_taxel_fraction)),
            )
            top_values = np.partition(
                corrected,
                corrected.shape[1] - top_count,
                axis=1,
            )[:, -top_count:]
            feature = np.mean(top_values, axis=1) / self.config.tactile_raw_full_scale
            features.append(np.clip(feature, 0.0, 1.0))
            validity.append(finite)
        return (
            np.stack(features, axis=1).astype(np.float32),
            np.stack(validity, axis=1).astype(bool),
        )

    def _align_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Use the latest state at or before each tactile callback to avoid future leakage.
        indices = np.searchsorted(self.state_time_s, self.touch_time_s, side="right") - 1
        has_previous = indices >= 0
        indices = np.clip(indices, 0, self.state_time_s.size - 1)
        age = self.touch_time_s - self.state_time_s[indices]
        validity = has_previous & (age >= 0.0) & (age <= self.config.maximum_state_age_s)
        return indices, age.astype(np.float64), validity.astype(bool)

    def _extract_hand_state(self) -> tuple[np.ndarray, np.ndarray]:
        raw_position = self._arrays["state_angle_act"].astype(np.float32)
        normalized = np.clip(
            raw_position / self.config.hand_angle_raw_full_scale,
            0.0,
            1.0,
        )[:, RAW_TO_POLICY_JOINT_INDICES]
        state_velocity = np.zeros_like(normalized)
        if normalized.shape[0] > 1:
            delta_t = np.diff(self.state_time_s)
            valid_dt = delta_t > 0
            differences = np.diff(normalized, axis=0)
            state_velocity[1:] = np.divide(
                differences,
                delta_t[:, None],
                out=np.zeros_like(differences),
                where=valid_dt[:, None],
            )
            state_velocity[0] = state_velocity[1]
        return normalized[self._state_indices], state_velocity[self._state_indices]

    def _expand_event_annotations(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        empty_labels = np.full(len(self), "", dtype="<U1")
        empty_state = np.zeros(len(self), dtype=bool)
        required = ("event_monotonic_ns", "event_label")
        if not all(key in self._arrays for key in required):
            return empty_labels, empty_state.copy(), empty_state.copy(), empty_state.copy()

        event_time_s = (
            self._arrays["event_monotonic_ns"].astype(np.float64)
            - float(self._arrays["start_monotonic_ns"].item())
        ) / 1e9
        event_labels = self._arrays["event_label"].astype(str)
        if event_time_s.size != event_labels.size:
            raise ValueError("event timestamps and labels must have equal length")
        if event_time_s.size == 0:
            return empty_labels, empty_state.copy(), empty_state.copy(), empty_state.copy()
        if np.any(np.diff(event_time_s) < 0):
            raise ValueError("event timestamps must be monotonic")

        event_contact = np.zeros(event_time_s.size, dtype=bool)
        event_slip = np.zeros(event_time_s.size, dtype=bool)
        event_valid = np.zeros(event_time_s.size, dtype=bool)
        contact = False
        slip = False
        valid = False
        for index, label in enumerate(event_labels):
            if label == "baseline":
                contact = False
                slip = False
                valid = True
            elif label in ("contact_on", "hold"):
                contact = True
                slip = False
                valid = True
            elif label == "release":
                contact = False
                slip = False
                valid = True
            elif label == "slip_on":
                contact = True
                slip = True
                valid = True
            elif label == "slip_recovery":
                contact = True
                slip = False
                valid = True
            event_contact[index] = contact
            event_slip[index] = slip
            event_valid[index] = valid

        event_indices = np.searchsorted(event_time_s, self.touch_time_s, side="right") - 1
        has_event = event_indices >= 0
        event_indices = np.clip(event_indices, 0, event_time_s.size - 1)
        frame_labels = np.where(has_event, event_labels[event_indices], "")
        return (
            frame_labels.astype(str),
            event_contact[event_indices] & has_event,
            event_slip[event_indices] & has_event,
            event_valid[event_indices] & has_event,
        )


def summarize_inspire_dds_log(log: InspireDdsRawLog) -> dict[str, Any]:
    """Return compact diagnostics useful before admitting a recording to replay."""

    peak_indices = np.argmax(log.tactile, axis=0)
    return {
        "path": str(log.path),
        "hand": log.hand,
        "frames": len(log),
        "duration_s": float(log.touch_time_s[-1] - log.touch_time_s[0]),
        "valid_state_fraction": float(np.mean(log.state_validity)),
        "channel_names": POLICY_TACTILE_CHANNEL_NAMES,
        "channel_peak": np.max(log.tactile, axis=0),
        "channel_peak_time_s": log.touch_time_s[peak_indices],
        "annotated_frame_fraction": float(np.mean(log.frame_annotation_validity)),
        "contact_frame_fraction": float(np.mean(log.frame_contact_label)),
        "slip_frame_fraction": float(np.mean(log.frame_slip_label)),
    }
