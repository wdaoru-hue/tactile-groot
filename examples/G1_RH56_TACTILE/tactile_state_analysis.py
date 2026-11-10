# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Per-finger metrics and plots for tactile state estimator predictions."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np


HAND_NAMES = ("left", "right")
FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")
FORCE_NAMES = ("normal_force", "tangential_force")
STATE_NAMES = ("contact", "slip")


def calculate_per_finger_metrics(arrays: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Return physical regression and binary-state metrics for every hand/finger."""
    _validate_prediction_arrays(arrays)
    rows = []
    for hand_index, hand_name in enumerate(HAND_NAMES):
        for finger_index, finger_name in enumerate(FINGER_NAMES):
            rows.append(
                _finger_metric_row(
                    arrays,
                    np.ones(len(arrays["time_s"]), dtype=bool),
                    hand_index,
                    hand_name,
                    finger_index,
                    finger_name,
                )
            )
    return rows


def calculate_per_finger_phase_metrics(
    arrays: dict[str, np.ndarray],
    phase_index: np.ndarray,
    phase_names: Sequence[str],
) -> list[dict[str, Any]]:
    """Return the same per-finger metrics independently for every task phase."""
    _validate_prediction_arrays(arrays)
    phase_index = np.asarray(phase_index)
    if phase_index.shape != (len(arrays["time_s"]),):
        raise ValueError("phase_index must align with prediction windows")
    rows = []
    for phase_id, phase_name in enumerate(phase_names):
        phase_mask = phase_index == phase_id
        if not np.any(phase_mask):
            continue
        for hand_index, hand_name in enumerate(HAND_NAMES):
            for finger_index, finger_name in enumerate(FINGER_NAMES):
                row = _finger_metric_row(
                    arrays,
                    phase_mask,
                    hand_index,
                    hand_name,
                    finger_index,
                    finger_name,
                )
                row = {
                    "phase_index": phase_id,
                    "phase": str(phase_name),
                    **row,
                }
                rows.append(row)
    return rows


def save_metric_rows_csv(path: str | Path, rows: list[dict[str, Any]]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("Cannot save an empty metric table")
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return output


def save_per_finger_report(
    path: str | Path,
    *,
    overall_metrics: dict[str, float],
    finger_rows: list[dict[str, Any]],
    phase_rows: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "overall_metrics": overall_metrics,
        "per_finger": finger_rows,
        "per_phase_per_finger": phase_rows,
    }
    output.write_text(
        json.dumps(_json_safe(payload), indent=2) + "\n",
        encoding="utf-8",
    )
    return output


def save_per_finger_summary_plot(
    path: str | Path,
    finger_rows: list[dict[str, Any]],
    *,
    side: str = "right",
) -> Path:
    plt = _require_pyplot()
    rows = _rows_for_side(finger_rows, side)
    x = np.arange(len(FINGER_NAMES))
    width = 0.36
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)

    for axis, force_name, title in (
        (axes[0, 0], "normal_force", "Normal-force error"),
        (axes[0, 1], "tangential_force", "Tangential-force error"),
    ):
        axis.bar(
            x - width / 2,
            [row[f"{force_name}_mae_n"] for row in rows],
            width,
            label="MAE",
            color="#3A7CA5",
        )
        axis.bar(
            x + width / 2,
            [row[f"{force_name}_rmse_n"] for row in rows],
            width,
            label="RMSE",
            color="#D1495B",
        )
        axis.set_title(title)
        axis.set_ylabel("N")
        axis.set_xticks(x, FINGER_NAMES)
        axis.legend()

    for axis, state_name, title in (
        (axes[1, 0], "contact", "Contact classification"),
        (axes[1, 1], "slip", "Slip classification"),
    ):
        axis.bar(
            x - width,
            [row[f"{state_name}_precision"] for row in rows],
            width,
            label="precision",
            color="#3A7CA5",
        )
        axis.bar(
            x,
            [row[f"{state_name}_recall"] for row in rows],
            width,
            label="recall",
            color="#F4A261",
        )
        axis.bar(
            x + width,
            [row[f"{state_name}_f1"] for row in rows],
            width,
            label="F1",
            color="#2A9D8F",
        )
        axis.set_title(title)
        axis.set_ylim(0.0, 1.05)
        axis.set_xticks(x, FINGER_NAMES)
        axis.legend(fontsize=8)

    figure.suptitle(f"{side.capitalize()} hand per-finger error summary")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def save_per_finger_phase_plot(
    path: str | Path,
    phase_rows: list[dict[str, Any]],
    phase_names: Sequence[str],
    *,
    side: str = "right",
) -> Path:
    plt = _require_pyplot()
    figure, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    specs = (
        ("normal_force_mae_n", "Normal-force MAE", None, None),
        ("tangential_force_mae_n", "Tangential-force MAE", None, None),
        ("contact_f1", "Contact F1", 0.0, 1.0),
        ("slip_f1", "Slip F1", 0.0, 1.0),
    )
    available_phases = [
        str(name)
        for phase_id, name in enumerate(phase_names)
        if any(row["phase_index"] == phase_id and row["side"] == side for row in phase_rows)
    ]
    for axis, (metric, title, vmin, vmax) in zip(axes.flat, specs, strict=True):
        matrix = np.full((len(available_phases), len(FINGER_NAMES)), np.nan, dtype=np.float64)
        for phase_row in phase_rows:
            if phase_row["side"] != side or phase_row["phase"] not in available_phases:
                continue
            row_index = available_phases.index(phase_row["phase"])
            finger_index = FINGER_NAMES.index(phase_row["finger"])
            matrix[row_index, finger_index] = phase_row[metric]
        image = axis.imshow(matrix, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        axis.set_title(title)
        axis.set_xticks(np.arange(len(FINGER_NAMES)), FINGER_NAMES)
        axis.set_yticks(np.arange(len(available_phases)), available_phases)
        _annotate_heatmap(axis, matrix)
        figure.colorbar(image, ax=axis, shrink=0.85)
    figure.suptitle(f"{side.capitalize()} hand phase-by-finger metrics")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def save_per_finger_force_traces(
    path: str | Path,
    arrays: dict[str, np.ndarray],
    *,
    side: str = "right",
) -> Path:
    _validate_prediction_arrays(arrays)
    plt = _require_pyplot()
    hand_index = HAND_NAMES.index(side)
    time_s = arrays["time_s"]
    downsample = max(1, len(time_s) // 1800)
    selected = slice(None, None, downsample)
    figure, axes = plt.subplots(5, 2, figsize=(15, 13), sharex=True, constrained_layout=True)
    for finger_index, finger_name in enumerate(FINGER_NAMES):
        for column, (force_name, title) in enumerate(
            (("normal_force", "Fn"), ("tangential_force", "Ft"))
        ):
            axis = axes[finger_index, column]
            target = arrays[f"{force_name}_target"][:, hand_index, finger_index]
            prediction = arrays[f"{force_name}_prediction"][:, hand_index, finger_index]
            axis.plot(time_s[selected], target[selected], color="#222222", linewidth=1.0)
            axis.plot(time_s[selected], prediction[selected], color="#D1495B", linewidth=1.0)
            axis.set_ylabel(f"{finger_name}\nN")
            axis.set_title(title if finger_index == 0 else "")
    axes[-1, 0].set_xlabel("simulation time (s)")
    axes[-1, 1].set_xlabel("simulation time (s)")
    axes[0, 1].legend(("truth", "prediction"), fontsize=8)
    figure.suptitle(f"{side.capitalize()} hand force prediction by finger")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def _finger_metric_row(
    arrays: dict[str, np.ndarray],
    sample_mask: np.ndarray,
    hand_index: int,
    hand_name: str,
    finger_index: int,
    finger_name: str,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "side": hand_name,
        "finger_index": finger_index,
        "finger": finger_name,
        "sample_count": int(np.sum(sample_mask)),
    }
    for force_name in FORCE_NAMES:
        prediction = arrays[f"{force_name}_prediction"][sample_mask, hand_index, finger_index]
        target = arrays[f"{force_name}_target"][sample_mask, hand_index, finger_index]
        row.update(_force_metrics(force_name, prediction, target))
    for state_name in STATE_NAMES:
        probability = arrays[f"{state_name}_probability"][sample_mask, hand_index, finger_index]
        target = arrays[f"{state_name}_target"][sample_mask, hand_index, finger_index]
        row.update(_classification_metrics(state_name, probability, target))
    return row


def _force_metrics(name: str, prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    absolute_error = np.abs(error)
    target_range = float(np.ptp(target))
    return {
        f"{name}_target_mean_n": float(np.mean(target)),
        f"{name}_target_max_n": float(np.max(target, initial=0.0)),
        f"{name}_prediction_mean_n": float(np.mean(prediction)),
        f"{name}_bias_n": float(np.mean(error)),
        f"{name}_mae_n": float(np.mean(absolute_error)),
        f"{name}_rmse_n": float(np.sqrt(np.mean(np.square(error)))),
        f"{name}_p95_absolute_error_n": float(np.percentile(absolute_error, 95)),
        f"{name}_max_absolute_error_n": float(np.max(absolute_error, initial=0.0)),
        f"{name}_normalized_mae": (
            float(np.mean(absolute_error) / target_range) if target_range > 1e-6 else float("nan")
        ),
        f"{name}_correlation": _correlation(prediction, target),
    }


def _classification_metrics(
    name: str,
    probability: np.ndarray,
    target: np.ndarray,
) -> dict[str, Any]:
    probability = np.asarray(probability, dtype=np.float64)
    truth = np.asarray(target) >= 0.5
    prediction = probability >= 0.5
    true_positive = int(np.sum(prediction & truth))
    true_negative = int(np.sum(~prediction & ~truth))
    false_positive = int(np.sum(prediction & ~truth))
    false_negative = int(np.sum(~prediction & truth))
    positive_count = true_positive + false_negative
    predicted_positive_count = true_positive + false_positive
    precision = (
        true_positive / predicted_positive_count
        if predicted_positive_count
        else (0.0 if positive_count else float("nan"))
    )
    recall = true_positive / positive_count if positive_count else float("nan")
    if positive_count:
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    else:
        f1 = float("nan")
    negative_count = true_negative + false_positive
    return {
        f"{name}_positive_count": positive_count,
        f"{name}_predicted_positive_count": predicted_positive_count,
        f"{name}_true_positive": true_positive,
        f"{name}_true_negative": true_negative,
        f"{name}_false_positive": false_positive,
        f"{name}_false_negative": false_negative,
        f"{name}_positive_fraction": positive_count / max(len(truth), 1),
        f"{name}_accuracy": (true_positive + true_negative) / max(len(truth), 1),
        f"{name}_precision": precision,
        f"{name}_recall": recall,
        f"{name}_f1": f1,
        f"{name}_f1_defined": positive_count > 0,
        f"{name}_false_positive_rate": (
            false_positive / negative_count if negative_count else float("nan")
        ),
        f"{name}_brier_score": float(np.mean(np.square(probability - truth.astype(float)))),
    }


def _validate_prediction_arrays(arrays: dict[str, np.ndarray]) -> None:
    required = ["time_s"]
    required.extend(
        f"{name}_{suffix}" for name in FORCE_NAMES for suffix in ("prediction", "target")
    )
    required.extend(
        f"{name}_{suffix}" for name in STATE_NAMES for suffix in ("probability", "target")
    )
    missing = [key for key in required if key not in arrays]
    if missing:
        raise KeyError(f"Missing prediction arrays: {missing}")
    sample_count = len(arrays["time_s"])
    expected = (sample_count, len(HAND_NAMES), len(FINGER_NAMES))
    for key in required[1:]:
        if arrays[key].shape != expected:
            raise ValueError(f"{key} must have shape {expected}, got {arrays[key].shape}")


def _rows_for_side(rows: list[dict[str, Any]], side: str) -> list[dict[str, Any]]:
    if side not in HAND_NAMES:
        raise ValueError(f"Unknown hand side: {side}")
    by_finger = {row["finger"]: row for row in rows if row["side"] == side}
    if set(by_finger) != set(FINGER_NAMES):
        raise ValueError(f"Missing {side}-hand finger metrics")
    return [by_finger[name] for name in FINGER_NAMES]


def _correlation(first: np.ndarray, second: np.ndarray) -> float:
    if len(first) < 2 or np.std(first) <= 1e-12 or np.std(second) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(first, second)[0, 1])


def _annotate_heatmap(axis: Any, matrix: np.ndarray) -> None:
    finite = matrix[np.isfinite(matrix)]
    midpoint = float(np.median(finite)) if finite.size else 0.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            label = f"{value:.2f}" if np.isfinite(value) else "--"
            axis.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                color="white" if np.isfinite(value) and value < midpoint else "black",
                fontsize=8,
            )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _require_pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for per-finger plots") from exc
    return plt
