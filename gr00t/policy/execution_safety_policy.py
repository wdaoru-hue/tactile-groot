# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Final action safety wrapper for policy-to-robot execution."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from .policy import BasePolicy, PolicyWrapper


SafetyValue = float | np.ndarray


@dataclass(frozen=True)
class ActionSafetyLimit:
    """Per-action position and per-control-step change limits."""

    lower: SafetyValue | None = None
    upper: SafetyValue | None = None
    max_delta: SafetyValue | None = None


class ExecutionSafetyPolicyWrapper(PolicyWrapper):
    """Apply final finite-value, bound, and action-rate safety checks.

    The wrapper is intended to be the outermost policy layer. ``max_delta`` is
    interpreted per control tick: the first action in a new chunk is limited
    against the previously issued first action, and later horizon entries are
    limited against the preceding safe entry.

    Non-finite actions fall back to the previous safe command (or an explicitly
    supplied initial safe action). If neither exists, execution is rejected.
    """

    def __init__(
        self,
        policy: BasePolicy,
        *,
        limits: dict[str, ActionSafetyLimit] | None = None,
        initial_safe_action: dict[str, np.ndarray] | None = None,
        include_diagnostics: bool = True,
        strict: bool = True,
    ):
        super().__init__(policy, strict=strict)
        self.limits = limits or {}
        self.include_diagnostics = include_diagnostics
        self._initial_safe_action = self._normalize_initial_safe_action(initial_safe_action or {})
        self._previous_safe_action = {
            key: value.copy() for key, value in self._initial_safe_action.items()
        }

    def check_observation(self, observation: dict[str, Any]) -> None:
        self.policy.check_observation(observation)

    def check_action(self, action: dict[str, Any]) -> None:
        self.policy.check_action(action)
        for key, value in action.items():
            if not np.all(np.isfinite(value)):
                raise ValueError(f"Safety layer produced non-finite action values for '{key}'")

    def _get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        action, policy_info = self.policy.get_action(observation, options)
        safe_action: dict[str, np.ndarray] = {}
        nonfinite_keys: list[str] = []
        bounds_clipped_keys: list[str] = []
        rate_limited_keys: list[str] = []

        for key, value in action.items():
            value = np.asarray(value)
            if not np.issubdtype(value.dtype, np.floating):
                safe_action[key] = value.copy()
                continue

            candidate = value.copy()
            finite_mask = np.isfinite(candidate)
            if not np.all(finite_mask):
                nonfinite_keys.append(key)
                fallback = self._fallback_for(key, candidate)
                candidate = np.where(finite_mask, candidate, fallback)

            limit = self.limits.get(key)
            if limit is not None:
                bounded = self._apply_bounds(candidate, limit)
                if not np.array_equal(bounded, candidate):
                    bounds_clipped_keys.append(key)
                candidate = bounded

                rate_limited = self._apply_rate_limit(key, candidate, limit)
                if not np.array_equal(rate_limited, candidate):
                    rate_limited_keys.append(key)
                candidate = self._apply_bounds(rate_limited, limit)

            safe_action[key] = candidate.astype(value.dtype, copy=False)

        self._remember_first_action(safe_action)

        info = dict(policy_info)
        if self.include_diagnostics:
            info["execution_safety"] = {
                "nonfinite_fallback_keys": sorted(nonfinite_keys),
                "bounds_clipped_keys": sorted(bounds_clipped_keys),
                "rate_limited_keys": sorted(rate_limited_keys),
                "intervened": bool(nonfinite_keys or bounds_clipped_keys or rate_limited_keys),
            }
        return safe_action, info

    def _fallback_for(self, key: str, candidate: np.ndarray) -> np.ndarray:
        previous = self._previous_safe_action.get(key)
        if previous is None:
            raise RuntimeError(
                f"Non-finite action for '{key}' before any safe command is available. "
                "Provide initial_safe_action or stop execution."
            )
        fallback = previous
        if candidate.ndim == previous.ndim + 1:
            fallback = np.expand_dims(previous, axis=1)
        try:
            return np.broadcast_to(fallback, candidate.shape)
        except ValueError as exc:
            raise ValueError(
                f"Safe fallback for '{key}' has shape {previous.shape}, "
                f"which cannot broadcast to {candidate.shape}"
            ) from exc

    @staticmethod
    def _apply_bounds(candidate: np.ndarray, limit: ActionSafetyLimit) -> np.ndarray:
        lower = -np.inf if limit.lower is None else np.asarray(limit.lower, dtype=candidate.dtype)
        upper = np.inf if limit.upper is None else np.asarray(limit.upper, dtype=candidate.dtype)
        if np.any(lower > upper):
            raise ValueError("Action safety lower limit exceeds upper limit")
        return np.clip(candidate, lower, upper)

    def _apply_rate_limit(
        self,
        key: str,
        candidate: np.ndarray,
        limit: ActionSafetyLimit,
    ) -> np.ndarray:
        if limit.max_delta is None or candidate.ndim < 2 or candidate.shape[1] == 0:
            return candidate

        max_delta = np.asarray(limit.max_delta, dtype=candidate.dtype)
        if np.any(max_delta < 0):
            raise ValueError("Action safety max_delta must be non-negative")

        result = candidate.copy()
        previous = self._previous_safe_action.get(key)
        if previous is not None:
            previous = np.broadcast_to(previous, result[:, 0].shape)
            result[:, 0] = previous + np.clip(result[:, 0] - previous, -max_delta, max_delta)

        for horizon_index in range(1, result.shape[1]):
            previous_step = result[:, horizon_index - 1]
            delta = result[:, horizon_index] - previous_step
            result[:, horizon_index] = previous_step + np.clip(delta, -max_delta, max_delta)
        return result

    def _remember_first_action(self, action: dict[str, np.ndarray]) -> None:
        for key, value in action.items():
            if np.issubdtype(value.dtype, np.floating) and value.ndim >= 2 and value.shape[1] > 0:
                self._previous_safe_action[key] = value[:, 0].copy()

    @staticmethod
    def _normalize_initial_safe_action(
        action: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        normalized = {}
        for key, value in action.items():
            value = np.asarray(value)
            if value.ndim >= 3 and value.shape[1] > 0:
                value = value[:, 0]
            if not np.all(np.isfinite(value)):
                raise ValueError(f"Initial safe action for '{key}' contains non-finite values")
            normalized[key] = value.copy()
        return normalized

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        self._previous_safe_action = {
            key: value.copy() for key, value in self._initial_safe_action.items()
        }
        return self.policy.reset(options)
