# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Create a raw-data diagnostic dashboard for one Inspire DDS recording."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from audit_inspire_dds_recording import InspireAuditConfig, audit_inspire_dds_recording
from inspire_dds_adapter import (
    POLICY_HAND_JOINT_ORDER,
    POLICY_TACTILE_CHANNEL_NAMES,
    InspireDdsFeatureConfig,
    InspireDdsRawLog,
)
import numpy as np


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

EVENT_COLORS = {
    "baseline": "#6b7280",
    "contact_on": "#0072b2",
    "hold": "#009e73",
    "release": "#d55e00",
    "slip_on": "#cc79a7",
    "slip_recovery": "#e69f00",
}
JOINT_COLORS = ("#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#4b5563")


def visualize_inspire_dds_recording(
    input_path: str | Path,
    output_path: str | Path,
    *,
    channel: str = "auto",
    baseline_duration_s: float = 3.0,
    annotate_taxels: bool = True,
) -> Path:
    """Render synchronized tactile, state, label, and callback diagnostics."""

    feature_config = InspireDdsFeatureConfig(baseline_duration_s=baseline_duration_s)
    log = InspireDdsRawLog(input_path, feature_config)
    report = audit_inspire_dds_recording(
        input_path,
        InspireAuditConfig(required_baseline_s=baseline_duration_s),
        feature_config=feature_config,
    )
    selected_channel = report["tactile"]["strongest_channel"] if channel == "auto" else channel
    if selected_channel not in POLICY_TACTILE_CHANNEL_NAMES:
        raise ValueError(
            f"channel must be 'auto' or one of {POLICY_TACTILE_CHANNEL_NAMES}, "
            f"got {selected_channel!r}"
        )
    channel_index = POLICY_TACTILE_CHANNEL_NAMES.index(selected_channel)
    time_s = log.touch_time_s - log.touch_time_s[0]
    event_stream = log.event_stream()
    event_time_s = event_stream["time_s"] - log.touch_time_s[0]

    raw_patch = log.raw_touch_patch(selected_channel).astype(np.float32)
    baseline = log.touch_baseline(selected_channel)
    raw_delta = np.maximum(raw_patch - baseline, 0.0)
    peak_frame = int(np.argmax(log.tactile[:, channel_index]))
    peak_matrix = raw_delta[peak_frame]
    selected_signal = log.tactile[:, channel_index]
    raw_active_count = np.sum(
        raw_delta.reshape(len(log), -1) >= feature_config.tactile_raw_full_scale * 0.05,
        axis=1,
    )

    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("matplotlib is required for Inspire DDS visualization") from error

    figure = plt.figure(figsize=(16, 12), constrained_layout=True)
    grid = figure.add_gridspec(4, 2, height_ratios=(1.35, 1.05, 1.0, 0.9), width_ratios=(3, 1))
    heatmap_axis = figure.add_subplot(grid[0, :])
    signal_axis = figure.add_subplot(grid[1, 0])
    matrix_axis = figure.add_subplot(grid[1, 1])
    joint_axis = figure.add_subplot(grid[2, :])
    label_axis = figure.add_subplot(grid[3, 0])
    timing_axis = figure.add_subplot(grid[3, 1])

    heatmap_limit = max(0.05, float(np.percentile(log.tactile, 99.5)))
    heatmap = heatmap_axis.imshow(
        log.tactile.T,
        aspect="auto",
        interpolation="nearest",
        origin="upper",
        extent=(float(time_s[0]), float(time_s[-1]), 15.5, -0.5),
        cmap="viridis",
        vmin=0.0,
        vmax=heatmap_limit,
    )
    heatmap_axis.set_yticks(np.arange(len(POLICY_TACTILE_CHANNEL_NAMES)))
    heatmap_axis.set_yticklabels(POLICY_TACTILE_CHANNEL_NAMES, fontsize=8)
    heatmap_axis.set_ylabel("Baseline-corrected channel")
    heatmap_axis.set_title("16-channel tactile history")
    figure.colorbar(heatmap, ax=heatmap_axis, pad=0.01, label="normalized intensity")
    _add_event_lines(heatmap_axis, event_time_s, event_stream["label"], annotate=False)

    signal_axis.plot(
        time_s,
        selected_signal,
        color="#0072b2",
        linewidth=1.8,
        label=f"{selected_channel} feature",
    )
    signal_axis.axhline(0.05, color="#d55e00", linestyle="--", linewidth=1.2, label="0.05 probe")
    signal_axis.axvline(
        time_s[peak_frame],
        color="#111827",
        linestyle=":",
        linewidth=1.2,
        label=f"peak frame {peak_frame}",
    )
    signal_axis.set_ylabel("Normalized intensity")
    signal_axis.set_ylim(bottom=-0.01)
    signal_axis.set_title(f"Selected tactile response: {selected_channel}")
    signal_axis.grid(alpha=0.22)
    active_axis = signal_axis.twinx()
    active_axis.plot(
        time_s,
        raw_active_count,
        color="#cc79a7",
        linewidth=1.0,
        alpha=0.65,
        label="active taxels",
    )
    active_axis.set_ylabel("Active taxels")
    lines, labels = signal_axis.get_legend_handles_labels()
    extra_lines, extra_labels = active_axis.get_legend_handles_labels()
    signal_axis.legend(lines + extra_lines, labels + extra_labels, loc="upper left", ncol=2)
    _add_event_lines(signal_axis, event_time_s, event_stream["label"], annotate=True)

    matrix_limit = max(1.0, float(np.max(peak_matrix)))
    matrix_image = matrix_axis.imshow(
        peak_matrix,
        cmap="magma",
        interpolation="nearest",
        vmin=0.0,
        vmax=matrix_limit,
    )
    matrix_axis.set_title(f"Peak taxel delta\nframe={peak_frame}, t={time_s[peak_frame]:.2f}s")
    matrix_axis.set_xlabel("Taxel column")
    matrix_axis.set_ylabel("Taxel row")
    if annotate_taxels:
        _annotate_matrix(matrix_axis, peak_matrix, matrix_limit)
    figure.colorbar(matrix_image, ax=matrix_axis, pad=0.03, label="raw delta")

    for index, (joint, color) in enumerate(zip(POLICY_HAND_JOINT_ORDER, JOINT_COLORS, strict=True)):
        joint_axis.plot(
            time_s,
            log.hand_position[:, index],
            color=color,
            linewidth=1.35,
            label=joint,
        )
    joint_axis.set_ylabel("Normalized position")
    joint_axis.set_title("Causally aligned six-dimensional hand state")
    joint_axis.grid(alpha=0.22)
    joint_axis.legend(loc="upper center", ncol=6, fontsize=8)
    _add_event_lines(joint_axis, event_time_s, event_stream["label"], annotate=False)

    if np.any(log.frame_annotation_validity):
        label_axis.step(
            time_s,
            log.frame_contact_label.astype(float),
            where="post",
            color="#0072b2",
            linewidth=1.8,
            label="Contact label",
        )
        label_axis.step(
            time_s,
            1.25 + log.frame_slip_label.astype(float),
            where="post",
            color="#cc79a7",
            linewidth=1.8,
            label="Slip label (+1.25)",
        )
        invalid = ~log.frame_annotation_validity
        label_axis.fill_between(
            time_s,
            0,
            2.4,
            where=invalid,
            color="#d1d5db",
            alpha=0.45,
            label="Unsupervised",
        )
        label_axis.set_ylim(-0.1, 2.4)
    else:
        label_axis.text(
            0.5,
            0.5,
            "No v2 experiment annotations in this recording",
            ha="center",
            va="center",
            transform=label_axis.transAxes,
            color="#6b7280",
        )
        label_axis.set_ylim(0, 1)
    label_axis.set_xlabel("Time from first tactile frame (s)")
    label_axis.set_xlim(float(time_s[0]), float(time_s[-1]))
    label_axis.set_title("Frame-level experiment labels")
    label_axis.grid(alpha=0.2)
    if np.any(log.frame_annotation_validity):
        label_axis.legend(loc="upper right", ncol=3, fontsize=8)
    _add_event_lines(label_axis, event_time_s, event_stream["label"], annotate=False)

    touch_intervals = np.diff(log.touch_time_s) * 1000
    state_intervals = np.diff(log.state_time_s) * 1000
    timing_axis.plot(
        time_s[1:],
        touch_intervals,
        color="#0072b2",
        linewidth=0.9,
        label="Touch dt",
    )
    state_time = log.state_time_s[1:] - log.touch_time_s[0]
    timing_axis.plot(
        state_time,
        state_intervals,
        color="#e69f00",
        linewidth=0.9,
        alpha=0.8,
        label="State dt",
    )
    timing_axis.axhline(100.0, color="#d55e00", linestyle="--", linewidth=1.1)
    timing_axis.set_xlabel("Time (s)")
    timing_axis.set_ylabel("Callback interval (ms)")
    timing_axis.set_title("DDS timing jitter")
    timing_axis.grid(alpha=0.22)
    timing_axis.legend(fontsize=8)

    trial = report.get("trial", {})
    trial_id = trial.get("trial_id") or Path(input_path).stem
    state_timing = report["streams"]["state"]
    touch_timing = report["streams"]["touch"]
    figure.suptitle(
        f"Inspire DDS diagnostic | {trial_id} | {log.hand} hand | audit {report['status']}\n"
        f"state={state_timing['rate_hz']:.2f} Hz, touch={touch_timing['rate_hz']:.2f} Hz | "
        f"max gaps={state_timing['maximum_gap_s'] * 1000:.1f}/"
        f"{touch_timing['maximum_gap_s'] * 1000:.1f} ms | "
        f"baseline={report['baseline']['duration_s']:.2f} s | "
        f"strongest={report['tactile']['strongest_channel']}",
        fontsize=14,
        fontweight="bold",
    )
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return output


def _add_event_lines(axis: Any, times: np.ndarray, labels: np.ndarray, *, annotate: bool) -> None:
    y_top = axis.get_ylim()[1]
    for index, (time_s, label) in enumerate(zip(times, labels, strict=True)):
        color = EVENT_COLORS.get(str(label), "#9ca3af")
        axis.axvline(time_s, color=color, linewidth=0.8, alpha=0.65)
        if annotate and label in EVENT_COLORS:
            axis.annotate(
                str(label),
                xy=(time_s, y_top),
                xytext=(2, -4 - 11 * (index % 2)),
                textcoords="offset points",
                rotation=90,
                va="top",
                ha="left",
                fontsize=7,
                color=color,
            )


def _annotate_matrix(axis: Any, matrix: np.ndarray, maximum: float) -> None:
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = float(matrix[row, column])
            color = "white" if value < 0.55 * maximum else "black"
            axis.text(
                column,
                row,
                f"{value:.0f}",
                ha="center",
                va="center",
                fontsize=5.5,
                color=color,
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--channel",
        choices=("auto", *POLICY_TACTILE_CHANNEL_NAMES),
        default="auto",
    )
    parser.add_argument("--baseline-duration-s", type=float, default=3.0)
    parser.add_argument("--no-taxel-values", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    output = visualize_inspire_dds_recording(
        args.input,
        args.output,
        channel=args.channel,
        baseline_duration_s=args.baseline_duration_s,
        annotate_taxels=not args.no_taxel_values,
    )
    print(f"Saved Inspire DDS diagnostic dashboard to {output}")


if __name__ == "__main__":
    main()
