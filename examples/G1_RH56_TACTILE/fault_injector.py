# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fault injection utilities for tactile replay testing."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


FaultType = Literal["nan", "inf", "spike", "saturation", "stuck_zero", "noise", "delay"]
FaultTarget = Literal["left", "right", "both"]


@dataclass(frozen=True)
class TactileFaultSpec:
    fault_type: FaultType
    start_step: int
    duration: int
    target: FaultTarget = "left"
    magnitude: float = 1.0
    delay_steps: int = 3
    seed: int = 0

    def __post_init__(self):
        if self.start_step < 0:
            raise ValueError("start_step must be non-negative")
        if self.duration < 1:
            raise ValueError("duration must be positive")
        if self.delay_steps < 1:
            raise ValueError("delay_steps must be positive")


class TactileFaultInjector:
    """Inject one configured tactile fault into sequential observations."""

    def __init__(self, spec: TactileFaultSpec):
        self.spec = spec
        self.rng = np.random.default_rng(spec.seed)
        self._history: dict[str, deque[np.ndarray]] = {
            key: deque(maxlen=spec.delay_steps + 1) for key in ("left_tactile", "right_tactile")
        }

    @property
    def target_keys(self) -> tuple[str, ...]:
        if self.spec.target == "both":
            return ("left_tactile", "right_tactile")
        return (f"{self.spec.target}_tactile",)

    def is_active(self, step: int) -> bool:
        return self.spec.start_step <= step < self.spec.start_step + self.spec.duration

    def apply(
        self, observation: dict[str, Any], step: int
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return a copied observation with the configured fault applied."""
        faulty = deepcopy(observation)
        state = faulty["state"]
        for key in self._history:
            self._history[key].append(np.asarray(observation["state"][key]).copy())

        active = self.is_active(step)
        if active:
            for key in self.target_keys:
                state[key] = self._apply_to_array(key, np.asarray(state[key]).copy())

        return faulty, {
            "fault_type": self.spec.fault_type,
            "fault_active": active,
            "fault_target": self.spec.target,
            "fault_step": step,
        }

    def _apply_to_array(self, key: str, tactile: np.ndarray) -> np.ndarray:
        fault_type = self.spec.fault_type
        if fault_type == "nan":
            tactile[...] = np.nan
        elif fault_type == "inf":
            tactile[...] = np.inf
        elif fault_type == "spike":
            tactile[...] = tactile + self.spec.magnitude
        elif fault_type == "saturation":
            tactile[...] = self.spec.magnitude
        elif fault_type == "stuck_zero":
            tactile[...] = 0.0
        elif fault_type == "noise":
            tactile[...] = tactile + self.rng.normal(
                0.0, self.spec.magnitude, size=tactile.shape
            ).astype(tactile.dtype)
        elif fault_type == "delay":
            history = self._history[key]
            if len(history) > self.spec.delay_steps:
                tactile = history[-(self.spec.delay_steps + 1)].copy()
            else:
                tactile = history[0].copy()
        else:
            raise ValueError(f"Unsupported tactile fault type: {fault_type}")
        return tactile

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.spec.seed)
        for history in self._history.values():
            history.clear()
