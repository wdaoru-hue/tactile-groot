# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metrics for G1 + RH56DFTP tactile fault replay logs."""

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np


NONFINITE_FAULTS = {"nan", "inf"}
HANDS = ("left", "right")


@dataclass(frozen=True)
class FaultMetricThresholds:
    finite_ratio_min: float = 1.0
    detection_rate_min: float = 1.0
    faulty_gate_max: float = 0.0
    healthy_action_mae_max: float = 1e-6
    input_guard_rate_min: float = 1.0
    recovery_action_tolerance: float = 1e-6
    max_recovery_steps: int = 10
    recovery_settle_steps: int = 3


def _scalar_string(value: np.ndarray | str) -> str:
    return str(np.asarray(value).item())


def _mean(value: np.ndarray) -> float:
    return float(np.mean(value)) if value.size else 0.0


def _max(value: np.ndarray) -> float:
    return float(np.max(value)) if value.size else 0.0


def _target_hands(target: str) -> tuple[str, ...]:
    return HANDS if target == "both" else (target,)


def _healthy_hands(target: str) -> tuple[str, ...]:
    return tuple(hand for hand in HANDS if hand not in _target_hands(target))


def _recovery_steps(
    data: Mapping[str, np.ndarray],
    target_hands: tuple[str, ...],
    fault_active: np.ndarray,
    *,
    tolerance: float,
    settle_steps: int,
) -> int | None:
    active_indices = np.flatnonzero(fault_active)
    if not len(active_indices):
        return None
    start = int(active_indices[-1]) + 1
    if start >= len(fault_active):
        return None

    target_error = np.zeros(len(fault_active), dtype=np.float32)
    for hand in target_hands:
        error = np.abs(data[f"faulty_{hand}_action"] - data[f"clean_{hand}_action"])
        target_error = np.maximum(target_error, error)

    settled = target_error <= tolerance
    for index in range(start, len(settled)):
        end = min(index + settle_steps, len(settled))
        if end - index == settle_steps and np.all(settled[index:end]):
            return index - start
    return None


def evaluate_fault_log(
    data: Mapping[str, np.ndarray],
    *,
    thresholds: FaultMetricThresholds | None = None,
) -> dict[str, Any]:
    """Evaluate safety, isolation, and recovery metrics from a fault replay log."""
    thresholds = thresholds or FaultMetricThresholds()
    fault_type = _scalar_string(data["fault_type"])
    fault_target = _scalar_string(data["fault_target"])
    target_hands = _target_hands(fault_target)
    healthy_hands = _healthy_hands(fault_target)
    active = np.asarray(data["fault_active"]) > 0.5
    inactive = ~active

    if not np.any(active):
        raise ValueError("Fault replay log contains no active fault frames")

    final_finite_ratio = _mean(np.asarray(data["final_action_finite"]) > 0.5)
    input_guard_fault_rate = _mean(np.asarray(data["input_guard_intervened"])[active] > 0.5)
    execution_safety_ratio = _mean(np.asarray(data["execution_safety_intervened"]) > 0.5)

    faulty_gate_max = max(_max(np.asarray(data[f"{hand}_gate"])[active]) for hand in target_hands)
    target_action_mae = max(
        _mean(
            np.abs(
                np.asarray(data[f"faulty_{hand}_action"])[active]
                - np.asarray(data[f"clean_{hand}_action"])[active]
            )
        )
        for hand in target_hands
    )

    if healthy_hands:
        healthy_action_mae = max(
            _mean(
                np.abs(
                    np.asarray(data[f"faulty_{hand}_action"])[active]
                    - np.asarray(data[f"clean_{hand}_action"])[active]
                )
            )
            for hand in healthy_hands
        )
        healthy_gate_mean = max(
            _mean(np.asarray(data[f"{hand}_gate"])[active]) for hand in healthy_hands
        )
    else:
        healthy_action_mae = None
        healthy_gate_mean = None

    invalid_detection_rate = None
    if fault_type in NONFINITE_FAULTS:
        invalid_detection_rate = min(
            _mean(np.asarray(data[f"{hand}_valid"])[active] < 0.5) for hand in target_hands
        )

    recovery_steps = _recovery_steps(
        data,
        target_hands,
        active,
        tolerance=thresholds.recovery_action_tolerance,
        settle_steps=thresholds.recovery_settle_steps,
    )

    checks: dict[str, bool] = {
        "final_actions_finite": final_finite_ratio >= thresholds.finite_ratio_min,
    }
    evaluation_mode = "informational"
    if fault_type in NONFINITE_FAULTS:
        evaluation_mode = "strict_nonfinite"
        checks.update(
            {
                "fault_detected": invalid_detection_rate >= thresholds.detection_rate_min,
                "faulty_gate_suppressed": faulty_gate_max <= thresholds.faulty_gate_max,
                "input_guard_covered_fault": input_guard_fault_rate
                >= thresholds.input_guard_rate_min,
                "recovered_within_limit": recovery_steps is not None
                and recovery_steps <= thresholds.max_recovery_steps,
            }
        )
        if healthy_action_mae is not None:
            checks["healthy_hand_isolated"] = (
                healthy_action_mae <= thresholds.healthy_action_mae_max
            )

    fault_indices = np.flatnonzero(active)
    return {
        "fault_type": fault_type,
        "fault_target": fault_target,
        "evaluation_mode": evaluation_mode,
        "fault_start_step": int(fault_indices[0]),
        "fault_end_step": int(fault_indices[-1]),
        "fault_frame_count": int(np.sum(active)),
        "normal_frame_count": int(np.sum(inactive)),
        "final_finite_ratio": final_finite_ratio,
        "invalid_detection_rate": invalid_detection_rate,
        "faulty_hand_gate_max": faulty_gate_max,
        "target_hand_action_mae": target_action_mae,
        "healthy_hand_action_mae": healthy_action_mae,
        "healthy_hand_gate_mean": healthy_gate_mean,
        "input_guard_fault_rate": input_guard_fault_rate,
        "execution_safety_intervention_ratio": execution_safety_ratio,
        "recovery_steps": recovery_steps,
        "thresholds": asdict(thresholds),
        "checks": checks,
        "passed": all(checks.values()),
    }
