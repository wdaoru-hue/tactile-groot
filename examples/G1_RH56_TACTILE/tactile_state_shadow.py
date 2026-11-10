# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Read-only online runtime for a frozen tactile-state estimator checkpoint."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
import time
from typing import Any

import numpy as np
from tactile_state_estimator import TactileStateEstimator, TactileStateEstimatorConfig
import torch


HAND_COUNT = 2
FINGER_COUNT = 5
TACTILE_DIM = 16
HAND_STATE_DIM = 6


@dataclass(frozen=True)
class TactileStateShadowConfig:
    """Frozen-checkpoint and inference scheduling configuration."""

    checkpoint_path: Path
    device: str = "cpu"
    inference_decimation: int = 5

    def validate(self) -> None:
        if not Path(self.checkpoint_path).is_file():
            raise FileNotFoundError(
                f"Tactile-state shadow checkpoint does not exist: {self.checkpoint_path}"
            )
        if not self.device.strip():
            raise ValueError("Tactile-state shadow device must not be empty")
        if self.inference_decimation <= 0:
            raise ValueError("Tactile-state shadow inference decimation must be positive")


@dataclass(frozen=True)
class TactileStateShadowOutput:
    """One timestamp-aligned read-only estimate stored beside the control trace."""

    ready: bool
    updated: bool
    inference_latency_ms: float
    latent: np.ndarray
    normal_force: np.ndarray
    tangential_force: np.ndarray
    force_uncertainty: np.ndarray
    contact_probability: np.ndarray
    slip_probability: np.ndarray
    sensor_health_probability: np.ndarray
    stability_probability: np.ndarray
    valid_fraction: np.ndarray
    contact_state: np.ndarray
    slip_state: np.ndarray

    @classmethod
    def unavailable(cls, latent_dim: int) -> TactileStateShadowOutput:
        """Return an explicit warm-up/disabled placeholder with stable shapes."""

        return cls(
            ready=False,
            updated=False,
            inference_latency_ms=0.0,
            latent=np.full((HAND_COUNT, latent_dim), np.nan, dtype=np.float32),
            normal_force=np.full((HAND_COUNT, FINGER_COUNT), np.nan, dtype=np.float32),
            tangential_force=np.full((HAND_COUNT, FINGER_COUNT), np.nan, dtype=np.float32),
            force_uncertainty=np.full(
                (HAND_COUNT, 2, FINGER_COUNT),
                np.nan,
                dtype=np.float32,
            ),
            contact_probability=np.full(
                (HAND_COUNT, FINGER_COUNT),
                np.nan,
                dtype=np.float32,
            ),
            slip_probability=np.full(
                (HAND_COUNT, FINGER_COUNT),
                np.nan,
                dtype=np.float32,
            ),
            sensor_health_probability=np.full(
                (HAND_COUNT, TACTILE_DIM),
                np.nan,
                dtype=np.float32,
            ),
            stability_probability=np.full((HAND_COUNT, 1), np.nan, dtype=np.float32),
            valid_fraction=np.full(HAND_COUNT, np.nan, dtype=np.float32),
            contact_state=np.zeros((HAND_COUNT, FINGER_COUNT), dtype=bool),
            slip_state=np.zeros((HAND_COUNT, FINGER_COUNT), dtype=bool),
        )


class TactileStateShadowRuntime:
    """Maintain a causal history and run a frozen estimator without producing actions."""

    def __init__(
        self,
        config: TactileStateShadowConfig,
        model: TactileStateEstimator,
        *,
        history_length: int,
        checkpoint_schema_version: int,
        decision_thresholds: dict[str, np.ndarray],
        dataset_config: dict[str, Any],
    ) -> None:
        config.validate()
        if history_length <= 0:
            raise ValueError("Tactile-state shadow history length must be positive")
        self.config = config
        self.model = model
        self.device = next(model.parameters()).device
        self.history_length = int(history_length)
        self.checkpoint_schema_version = int(checkpoint_schema_version)
        self.decision_thresholds = decision_thresholds
        self.dataset_config = dataset_config
        self._tactile: deque[np.ndarray] = deque(maxlen=self.history_length)
        self._hand_position: deque[np.ndarray] = deque(maxlen=self.history_length)
        self._hand_velocity: deque[np.ndarray] = deque(maxlen=self.history_length)
        self._validity: deque[np.ndarray] = deque(maxlen=self.history_length)
        self._last_output = TactileStateShadowOutput.unavailable(model.config.latent_dim)
        self._ready_observation_count = 0
        self._latencies_ms: list[float] = []

    @classmethod
    def from_checkpoint(
        cls,
        config: TactileStateShadowConfig,
    ) -> TactileStateShadowRuntime:
        """Load and freeze one estimator checkpoint for online inference."""

        config.validate()
        device = torch.device(config.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                f"Tactile-state shadow requested {config.device!r}, but CUDA is unavailable"
            )
        checkpoint = torch.load(
            Path(config.checkpoint_path),
            map_location=device,
            weights_only=False,
        )
        if not isinstance(checkpoint, dict):
            raise ValueError("Tactile-state shadow checkpoint must contain a mapping")
        required = ("model_config", "dataset_config", "model_state_dict")
        missing = [key for key in required if key not in checkpoint]
        if missing:
            raise ValueError(f"Tactile-state shadow checkpoint is missing keys: {missing}")

        model_values = dict(checkpoint["model_config"])
        for name in ("tcn_channels", "dilations"):
            if name in model_values:
                model_values[name] = tuple(model_values[name])
        model_config = TactileStateEstimatorConfig(**model_values)
        if (
            model_config.hand_count != HAND_COUNT
            or model_config.tactile_dim != TACTILE_DIM
            or model_config.hand_state_dim != HAND_STATE_DIM
            or model_config.finger_count != FINGER_COUNT
        ):
            raise ValueError(
                "Tactile-state shadow checkpoint dimensions do not match the MuJoCo V3.2 contract"
            )

        model = TactileStateEstimator(model_config).to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        model.requires_grad_(False)
        dataset_config = dict(checkpoint["dataset_config"])
        history_length = int(dataset_config.get("history_length", 64))
        thresholds = _load_decision_thresholds(checkpoint.get("decision_thresholds"))
        return cls(
            config,
            model,
            history_length=history_length,
            checkpoint_schema_version=int(checkpoint.get("schema_version", 0)),
            decision_thresholds=thresholds,
            dataset_config=dataset_config,
        )

    @property
    def observation_count(self) -> int:
        return (
            len(self._tactile)
            if len(self._tactile) < self.history_length
            else (self.history_length + self._ready_observation_count - 1)
        )

    @property
    def inference_count(self) -> int:
        return len(self._latencies_ms)

    @property
    def mean_inference_latency_ms(self) -> float:
        return float(np.mean(self._latencies_ms)) if self._latencies_ms else 0.0

    @property
    def max_inference_latency_ms(self) -> float:
        return float(np.max(self._latencies_ms)) if self._latencies_ms else 0.0

    def observe(
        self,
        tactile: np.ndarray,
        hand_position: np.ndarray,
        hand_velocity: np.ndarray,
        validity: np.ndarray,
    ) -> TactileStateShadowOutput:
        """Append one frame and return an estimate or a marked warm-up placeholder."""

        tactile = _validated_frame("tactile", tactile, (HAND_COUNT, TACTILE_DIM))
        hand_position = _validated_frame(
            "hand_position",
            hand_position,
            (HAND_COUNT, HAND_STATE_DIM),
            require_finite=True,
        )
        hand_velocity = _validated_frame(
            "hand_velocity",
            hand_velocity,
            (HAND_COUNT, HAND_STATE_DIM),
            require_finite=True,
        )
        validity = np.asarray(validity, dtype=bool)
        if validity.shape != (HAND_COUNT, TACTILE_DIM):
            raise ValueError(
                f"validity must have shape {(HAND_COUNT, TACTILE_DIM)}, got {validity.shape}"
            )
        validity = validity & np.isfinite(tactile)

        self._tactile.append(tactile.copy())
        self._hand_position.append(hand_position.copy())
        self._hand_velocity.append(hand_velocity.copy())
        self._validity.append(validity.copy())
        if len(self._tactile) < self.history_length:
            return self._last_output

        should_update = self._ready_observation_count % self.config.inference_decimation == 0
        self._ready_observation_count += 1
        if not should_update:
            self._last_output = replace(
                self._last_output,
                ready=True,
                updated=False,
                inference_latency_ms=0.0,
            )
            return self._last_output

        output = self._infer()
        self._last_output = output
        return output

    def _infer(self) -> TactileStateShadowOutput:
        tactile = _history_tensor(self._tactile, self.device)
        hand_position = _history_tensor(self._hand_position, self.device)
        hand_velocity = _history_tensor(self._hand_velocity, self.device)
        validity = _history_tensor(self._validity, self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            estimate = self.model(
                tactile,
                hand_position,
                hand_velocity,
                validity_mask=validity,
            )
        latency_ms = (time.perf_counter() - start) * 1000.0
        self._latencies_ms.append(latency_ms)

        contact_probability = _numpy(estimate.contact_probability[0])
        slip_probability = _numpy(estimate.slip_probability[0])
        return TactileStateShadowOutput(
            ready=True,
            updated=True,
            inference_latency_ms=latency_ms,
            latent=_numpy(estimate.latent[0]),
            normal_force=_numpy(estimate.normal_force[0]),
            tangential_force=_numpy(estimate.tangential_force[0]),
            force_uncertainty=_numpy(estimate.force_uncertainty[0]),
            contact_probability=contact_probability,
            slip_probability=slip_probability,
            sensor_health_probability=_numpy(estimate.sensor_health_probability[0]),
            stability_probability=_numpy(estimate.stability_probability[0]),
            valid_fraction=_numpy(estimate.valid_fraction[0]),
            contact_state=contact_probability >= self.decision_thresholds["contact"],
            slip_state=slip_probability >= self.decision_thresholds["slip"],
        )


def _load_decision_thresholds(values: Any) -> dict[str, np.ndarray]:
    thresholds = {}
    for state in ("contact", "slip"):
        value = 0.5 if values is None else values.get(state, 0.5)
        array = np.asarray(value, dtype=np.float32)
        if array.ndim == 0:
            array = np.full((HAND_COUNT, FINGER_COUNT), float(array), dtype=np.float32)
        if array.shape != (HAND_COUNT, FINGER_COUNT):
            raise ValueError(
                f"Tactile-state shadow {state} thresholds must have shape "
                f"{(HAND_COUNT, FINGER_COUNT)}, got {array.shape}"
            )
        if not np.all(np.isfinite(array)) or np.any((array <= 0) | (array >= 1)):
            raise ValueError(f"Tactile-state shadow {state} thresholds must be finite in (0, 1)")
        thresholds[state] = array.copy()
    return thresholds


def _validated_frame(
    name: str,
    value: np.ndarray,
    shape: tuple[int, ...],
    *,
    require_finite: bool = False,
) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if require_finite and not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def _history_tensor(history: deque[np.ndarray], device: torch.device) -> torch.Tensor:
    # Deque order is time-major; the network contract is batch, hand, time, feature.
    values = np.stack(tuple(history), axis=0).transpose(1, 0, 2)[None]
    return torch.as_tensor(values, dtype=torch.float32, device=device)


def _numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy().astype(np.float32, copy=True)
