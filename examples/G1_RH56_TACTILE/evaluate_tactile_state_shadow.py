# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate online tactile-state F1, event latency, and prediction transitions."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from tactile_state_dataset import HAND_ORDER, _hysteretic_threshold


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")
STATE_NAMES = ("contact", "slip")
REQUIRED_LABEL_METADATA = (
    "tactile_state_shadow_contact_force_threshold_n",
    "tactile_state_shadow_contact_release_force_threshold_n",
    "tactile_state_shadow_contact_onset_frames",
    "tactile_state_shadow_contact_release_frames",
    "tactile_state_shadow_slip_speed_threshold_mps",
    "tactile_state_shadow_slip_release_speed_threshold_mps",
    "tactile_state_shadow_slip_onset_frames",
    "tactile_state_shadow_slip_release_frames",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "examples/G1_RH56_TACTILE/outputs/tactile_state_shadow_v1/trajectory_shadow.npz"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("examples/G1_RH56_TACTILE/outputs/tactile_state_shadow_v1"),
    )
    parser.add_argument("--plot-hand", choices=HAND_ORDER, default="right")
    parser.add_argument("--minimum-f1", type=float, default=0.7)
    return parser.parse_args(argv)


def build_hysteretic_truth(trace: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Rebuild the checkpoint's causal physical labels from MuJoCo truth channels."""

    missing = [key for key in REQUIRED_LABEL_METADATA if key not in trace]
    if missing:
        raise KeyError(
            "Shadow trace is missing checkpoint label metadata "
            f"{missing}; rerun MuJoCo V3.2 Shadow Mode"
        )
    normal_force = _stack_hands(trace, "finger_normal_force")
    tangential_speed = _stack_hands(trace, "finger_tangential_speed")
    contact = _hysteretic_threshold(
        normal_force,
        onset_threshold=float(trace["tactile_state_shadow_contact_force_threshold_n"]),
        release_threshold=float(trace["tactile_state_shadow_contact_release_force_threshold_n"]),
        onset_frames=int(trace["tactile_state_shadow_contact_onset_frames"]),
        release_frames=int(trace["tactile_state_shadow_contact_release_frames"]),
    )
    slip = _hysteretic_threshold(
        tangential_speed,
        onset_threshold=float(trace["tactile_state_shadow_slip_speed_threshold_mps"]),
        release_threshold=float(trace["tactile_state_shadow_slip_release_speed_threshold_mps"]),
        onset_frames=int(trace["tactile_state_shadow_slip_onset_frames"]),
        release_frames=int(trace["tactile_state_shadow_slip_release_frames"]),
        eligibility=contact,
    )
    return {"contact": contact, "slip": slip}


def binary_metrics(prediction: np.ndarray, truth: np.ndarray) -> dict[str, float | int]:
    """Return explicit confusion metrics for one ready online state sequence."""

    prediction = np.asarray(prediction, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    if prediction.shape != truth.shape or prediction.ndim != 1:
        raise ValueError("prediction and truth must be equal-length one-dimensional arrays")
    true_positive = int(np.sum(prediction & truth))
    false_positive = int(np.sum(prediction & ~truth))
    false_negative = int(np.sum(~prediction & truth))
    true_negative = int(np.sum(~prediction & ~truth))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, np.finfo(np.float64).eps)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "positive_count": int(np.sum(truth)),
        "negative_count": int(np.sum(~truth)),
    }


def event_latency_metrics(
    time_s: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    ready: np.ndarray,
) -> dict[str, float | int]:
    """Match predicted and truth transitions once per physical event interval.

    A predicted transition shortly before its truth transition is treated as
    zero-delay early detection and remains penalized as a false-positive frame
    by F1. A predictor that stays permanently active cannot claim subsequent
    onsets because each predicted transition is matched at most once.
    """

    time_s = np.asarray(time_s, dtype=np.float64)
    truth = np.asarray(truth, dtype=bool)
    prediction = np.asarray(prediction, dtype=bool)
    ready = np.asarray(ready, dtype=bool)
    if not (time_s.shape == truth.shape == prediction.shape == ready.shape):
        raise ValueError("time, truth, prediction, and ready must have matching shapes")
    if time_s.ndim != 1 or np.any(np.diff(time_s) <= 0):
        raise ValueError("time_s must be a strictly increasing one-dimensional array")

    events = _binary_events(truth)
    prediction_onsets = np.flatnonzero(prediction & ~np.r_[False, prediction[:-1]] & ready)
    prediction_releases = np.flatnonzero(~prediction & np.r_[False, prediction[:-1]] & ready)
    first_ready = int(np.flatnonzero(ready)[0]) if np.any(ready) else len(ready)
    onset_delays = _match_event_transitions(
        time_s,
        ready,
        events,
        prediction_onsets,
        transition_kind="onset",
        first_ready=first_ready,
    )
    release_delays = _match_event_transitions(
        time_s,
        ready,
        events,
        prediction_releases,
        transition_kind="release",
        first_ready=first_ready,
    )
    return {
        **_delay_summary("onset", onset_delays),
        **_delay_summary("release", release_delays),
    }


def calculate_shadow_metrics(
    trace: Mapping[str, np.ndarray],
    *,
    minimum_f1: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Calculate per-hand, per-finger online metrics from one shadow trace."""

    if not 0.0 <= minimum_f1 <= 1.0:
        raise ValueError("minimum_f1 must be in [0, 1]")
    if not bool(trace["tactile_state_shadow_enabled"]):
        raise ValueError("Trace was recorded without tactile-state Shadow Mode")
    time_s = np.asarray(trace["time_s"], dtype=np.float64)
    ready = np.asarray(trace["tactile_state_shadow_ready"], dtype=bool)
    if not np.any(ready):
        raise ValueError("Shadow trace does not contain any ready prediction frames")
    truth_by_state = build_hysteretic_truth(trace)
    rows = []
    for state in STATE_NAMES:
        prediction = np.asarray(trace[f"tactile_state_shadow_{state}_state"], dtype=bool)
        truth = truth_by_state[state]
        for hand_index, side in enumerate(HAND_ORDER):
            for finger_index, finger in enumerate(FINGER_NAMES):
                selected_prediction = prediction[ready, hand_index, finger_index]
                selected_truth = truth[ready, hand_index, finger_index]
                metrics = binary_metrics(selected_prediction, selected_truth)
                latency = event_latency_metrics(
                    time_s,
                    truth[:, hand_index, finger_index],
                    prediction[:, hand_index, finger_index],
                    ready,
                )
                duration_s = max(float(time_s[ready][-1] - time_s[ready][0]), 1e-9)
                truth_transition_count = _transition_count(selected_truth)
                prediction_transition_count = _transition_count(selected_prediction)
                rows.append(
                    {
                        "side": side,
                        "finger_index": finger_index,
                        "finger": finger,
                        "state": state,
                        "ready_sample_count": int(np.sum(ready)),
                        **metrics,
                        **latency,
                        "truth_transition_count": truth_transition_count,
                        "prediction_transition_count": prediction_transition_count,
                        "transition_count_delta": (
                            prediction_transition_count - truth_transition_count
                        ),
                        "truth_transition_rate_hz": truth_transition_count / duration_s,
                        "prediction_transition_rate_hz": (prediction_transition_count / duration_s),
                        "f1_passed": bool(metrics["f1"] >= minimum_f1),
                    }
                )

    updated = np.asarray(trace["tactile_state_shadow_updated"], dtype=bool)
    latency_ms = np.asarray(trace["tactile_state_shadow_inference_latency_ms"], dtype=np.float64)
    right_rows = [row for row in rows if row["side"] == "right"]
    summary = {
        "trace_path": "",
        "ready_start_time_s": float(time_s[np.flatnonzero(ready)[0]]),
        "ready_sample_count": int(np.sum(ready)),
        "inference_count": int(np.sum(updated)),
        "mean_inference_latency_ms": float(np.mean(latency_ms[updated])),
        "p95_inference_latency_ms": float(np.percentile(latency_ms[updated], 95)),
        "max_inference_latency_ms": float(np.max(latency_ms[updated])),
        "minimum_f1": minimum_f1,
        "right_finger_state_pass_count": int(sum(row["f1_passed"] for row in right_rows)),
        "right_finger_state_total": len(right_rows),
        "right_dual_state_passed_fingers": [
            finger
            for finger in FINGER_NAMES
            if all(row["f1_passed"] for row in right_rows if row["finger"] == finger)
        ],
        "label_definition": {
            key.removeprefix("tactile_state_shadow_"): _json_scalar(trace[key])
            for key in REQUIRED_LABEL_METADATA
        },
    }
    return rows, summary


def save_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_plot(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    side: str,
    minimum_f1: float,
) -> Path:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required to plot shadow metrics") from exc

    selected = [row for row in rows if row["side"] == side]
    by_key = {(row["state"], row["finger"]): row for row in selected}
    x = np.arange(len(FINGER_NAMES), dtype=np.float64)
    width = 0.36
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    figure.suptitle(
        f"MuJoCo V3.2 {side.title()}-hand Online Shadow Metrics",
        fontweight="bold",
    )

    for offset, (state, color) in enumerate((("contact", "#3182bd"), ("slip", "#e34a33"))):
        axes[0, 0].bar(
            x + (offset - 0.5) * width,
            [by_key[(state, finger)]["f1"] for finger in FINGER_NAMES],
            width,
            color=color,
            label=state,
        )
        delay_values = [by_key[(state, finger)]["onset_delay_mean_ms"] for finger in FINGER_NAMES]
        axes[0, 1].bar(
            x + (offset - 0.5) * width,
            [0.0 if not math.isfinite(value) else value for value in delay_values],
            width,
            color=color,
            label=state,
        )
        for finger_index, value in enumerate(delay_values):
            row = by_key[(state, FINGER_NAMES[finger_index])]
            if row["onset_event_count"] == 0:
                label = "n/a"
            elif not math.isfinite(value):
                label = f"miss {row['onset_missed_count']}"
            elif row["onset_missed_count"]:
                label = f"{value:.1f}\nmiss {row['onset_missed_count']}"
            else:
                label = f"{value:.1f}"
            axes[0, 1].text(
                x[finger_index] + (offset - 0.5) * width,
                0.0 if not math.isfinite(value) else value,
                label,
                ha="center",
                va="bottom",
                fontsize=8,
            )

    axes[0, 0].axhline(minimum_f1, color="#111827", linestyle="--", label="acceptance")
    axes[0, 0].set_ylim(0.0, 1.05)
    axes[0, 0].set_title("Online classification F1")
    axes[0, 0].set_ylabel("F1")
    axes[0, 1].set_title("Detected event onset delay")
    axes[0, 1].set_ylabel("mean delay (ms)")
    axes[0, 0].legend()
    axes[0, 1].legend()

    for axis, state in zip(axes[1], STATE_NAMES, strict=True):
        truth_counts = [
            by_key[(state, finger)]["truth_transition_count"] for finger in FINGER_NAMES
        ]
        prediction_counts = [
            by_key[(state, finger)]["prediction_transition_count"] for finger in FINGER_NAMES
        ]
        axis.bar(x - width / 2, truth_counts, width, color="#636363", label="truth")
        axis.bar(x + width / 2, prediction_counts, width, color="#756bb1", label="prediction")
        axis.set_title(f"{state.title()} state transitions")
        axis.set_ylabel("transition count")
        axis.legend()

    for axis in axes.flat:
        axis.set_xticks(x, FINGER_NAMES)
        axis.grid(axis="y", alpha=0.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def run(args: argparse.Namespace) -> dict[str, Path]:
    with np.load(args.input, allow_pickle=False) as trace:
        rows, summary = calculate_shadow_metrics(trace, minimum_f1=args.minimum_f1)
    summary["trace_path"] = str(args.input.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = save_csv(args.output_dir / "shadow_online_metrics.csv", rows)
    json_path = args.output_dir / "shadow_online_metrics.json"
    json_path.write_text(
        json.dumps({"summary": summary, "per_finger_state": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    plot_path = save_plot(
        args.output_dir / "shadow_online_metrics.png",
        rows,
        side=args.plot_hand,
        minimum_f1=args.minimum_f1,
    )
    return {"csv": csv_path, "json": json_path, "plot": plot_path}


def main() -> None:
    args = parse_args()
    outputs = run(args)
    report = json.loads(outputs["json"].read_text(encoding="utf-8"))
    summary = report["summary"]
    print(
        "Online shadow ready/inferences="
        f"{summary['ready_sample_count']}/{summary['inference_count']}; "
        "latency mean/p95/max="
        f"{summary['mean_inference_latency_ms']:.3f}/"
        f"{summary['p95_inference_latency_ms']:.3f}/"
        f"{summary['max_inference_latency_ms']:.3f} ms"
    )
    print(
        "Right-hand dual-state F1 passed: "
        + (", ".join(summary["right_dual_state_passed_fingers"]) or "none")
    )
    for name, path in outputs.items():
        print(f"Saved {name} to {path}")


def _match_event_transitions(
    time_s: np.ndarray,
    ready: np.ndarray,
    events: list[tuple[int, int]],
    prediction_transitions: np.ndarray,
    *,
    transition_kind: str,
    first_ready: int,
) -> dict[str, Any]:
    if transition_kind not in ("onset", "release"):
        raise ValueError("transition_kind must be onset or release")
    event_count = 0
    delays_ms = []
    missed = 0
    early = 0
    for event_index, (onset, release) in enumerate(events):
        if transition_kind == "onset":
            truth_transition = onset
            if not ready[truth_transition]:
                continue
            lower = (
                first_ready if event_index == 0 else max(events[event_index - 1][1], first_ready)
            )
            upper = release
        else:
            if release >= len(ready):
                continue
            truth_transition = release
            if not ready[truth_transition]:
                continue
            lower = max(onset, first_ready)
            upper = events[event_index + 1][0] if event_index + 1 < len(events) else len(ready)
        event_count += 1
        candidates = prediction_transitions[
            (prediction_transitions >= lower) & (prediction_transitions < upper)
        ]
        if not candidates.size:
            missed += 1
            continue
        before_or_at = candidates[candidates <= truth_transition]
        prediction_transition = int(before_or_at[-1]) if before_or_at.size else int(candidates[0])
        if prediction_transition < truth_transition:
            early += 1
        delays_ms.append(
            max(0.0, float((time_s[prediction_transition] - time_s[truth_transition]) * 1000.0))
        )
    return {
        "event_count": event_count,
        "detected_count": len(delays_ms),
        "missed_count": missed,
        "early_count": early,
        "delays_ms": delays_ms,
    }


def _delay_summary(prefix: str, values: dict[str, Any]) -> dict[str, float | int]:
    delays = np.asarray(values["delays_ms"], dtype=np.float64)
    return {
        f"{prefix}_event_count": values["event_count"],
        f"{prefix}_detected_count": values["detected_count"],
        f"{prefix}_missed_count": values["missed_count"],
        f"{prefix}_early_count": values["early_count"],
        f"{prefix}_delay_mean_ms": float(np.mean(delays)) if delays.size else math.nan,
        f"{prefix}_delay_p95_ms": (float(np.percentile(delays, 95)) if delays.size else math.nan),
        f"{prefix}_delay_max_ms": float(np.max(delays)) if delays.size else math.nan,
    }


def _transition_count(values: np.ndarray) -> int:
    values = np.asarray(values, dtype=bool)
    return int(np.sum(values[1:] != values[:-1])) if values.size > 1 else 0


def _binary_events(values: np.ndarray) -> list[tuple[int, int]]:
    values = np.asarray(values, dtype=bool)
    onsets = np.flatnonzero(values & ~np.r_[False, values[:-1]])
    releases = np.flatnonzero(~values & np.r_[False, values[:-1]])
    events = []
    for onset in onsets:
        following_releases = releases[releases > onset]
        release = int(following_releases[0]) if following_releases.size else len(values)
        events.append((int(onset), release))
    return events


def _stack_hands(trace: Mapping[str, np.ndarray], suffix: str) -> np.ndarray:
    return np.stack(
        [np.asarray(trace[f"{side}_{suffix}"]) for side in HAND_ORDER],
        axis=1,
    )


def _json_scalar(value: np.ndarray) -> float | int | bool | str:
    scalar = np.asarray(value).item()
    return scalar if isinstance(scalar, (bool, int, float, str)) else str(scalar)


if __name__ == "__main__":
    main()
