# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Visualize MuJoCo V3.2 tactile feedback, residual commands, and grasp state."""

import argparse
import os
from pathlib import Path

import numpy as np


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

FINGER_COLORS = ("#8c564b", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd")
PHASE_COLORS = ("#dbeafe", "#ffedd5", "#dcfce7", "#fee2e2", "#ede9fe", "#cffafe", "#e5e7eb")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_2_log.npz"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_2_log.png"),
    )
    parser.add_argument("--table-height", type=float, default=0.8)
    parser.add_argument("--object-half-height", type=float, default=0.05)
    parser.add_argument("--success-clearance", type=float, default=0.03)
    parser.add_argument("--slip-ratio-onset", type=float, default=0.10)
    parser.add_argument("--slip-confidence-threshold", type=float, default=0.45)
    return parser.parse_args(argv)


def _short_channel_name(name: str) -> str:
    finger, _, sensor = name.partition("_force_sensor_")
    return f"{finger} {sensor}"


def _ema(values: np.ndarray, smoothing: float = 0.95) -> np.ndarray:
    output = np.asarray(values, dtype=np.float64).copy()
    for index in range(1, len(output)):
        output[index] = smoothing * output[index - 1] + (1.0 - smoothing) * output[index]
    return output


def _phase_ranges(
    time_s: np.ndarray,
    phase_index: np.ndarray,
    phase_names: np.ndarray,
) -> list[tuple[float, float, str, str]]:
    ranges = []
    for phase_id, phase_name in enumerate(phase_names):
        indices = np.flatnonzero(phase_index == phase_id)
        if indices.size == 0:
            continue
        ranges.append(
            (
                float(time_s[indices[0]]),
                float(time_s[indices[-1]]),
                str(phase_name),
                PHASE_COLORS[phase_id % len(PHASE_COLORS)],
            )
        )
    return ranges


def main() -> None:
    args = parse_args()
    data = np.load(args.input, allow_pickle=False)
    time_s = data["time_s"]
    phase_index = data["phase_index"]
    phase_names = data["phase_names"]
    finger_names = tuple(str(name) for name in data["finger_names"])
    channel_names = tuple(str(name) for name in data["tactile_channel_names"])
    object_position = data["object_position"]
    object_velocity = data["object_velocity"]
    right_tactile = data["right_tactile"]
    right_group_force = data["right_group_force"]
    right_ratio = (
        data["right_tangent_normal_ratio"]
        if "right_tangent_normal_ratio" in data.files
        else np.zeros((len(time_s), len(finger_names)), dtype=np.float32)
    )
    right_confidence = (
        data["right_slip_confidence"]
        if "right_slip_confidence" in data.files
        else np.zeros_like(right_ratio)
    )
    right_gate = data["right_gate"]
    residual = data["residual_command"]
    corrected = data["corrected_hand_command"]
    nominal = data["nominal_hand_command"]
    bottom_clearance = object_position[:, 2] - args.object_half_height - args.table_height
    arm_error = np.max(np.abs(data["arm_command"] - data["arm_position"]), axis=1)
    has_directional_diagnostics = {
        "object_right_hand_offset_world",
        "object_position_in_right_hand",
        "object_velocity_in_right_hand",
        "right_finger_force_world",
        "right_hand_force_world",
        "right_hand_torque_world",
    }.issubset(data.files)
    if has_directional_diagnostics:
        object_hand_offset_world = data["object_right_hand_offset_world"]
        object_position_in_hand = data["object_position_in_right_hand"]
        object_velocity_in_hand = data["object_velocity_in_right_hand"]
        finger_force_world = data["right_finger_force_world"]
        hand_force_world = data["right_hand_force_world"]
        hand_torque_world = data["right_hand_torque_world"]
    else:
        object_hand_offset_world = np.zeros_like(object_position)
        object_position_in_hand = np.zeros_like(object_position)
        object_velocity_in_hand = np.zeros_like(object_position)
        finger_force_world = np.zeros((len(time_s), len(finger_names), 3), dtype=np.float32)
        hand_force_world = np.zeros((len(time_s), 3), dtype=np.float32)
        hand_torque_world = np.zeros((len(time_s), 3), dtype=np.float32)
    finger_force_plot = _ema(finger_force_world)
    hand_force_plot = _ema(hand_force_world)
    hand_torque_plot = _ema(hand_torque_world)

    hold_indices = np.flatnonzero(phase_index == list(phase_names).index("hold"))
    relative_reference_index = int(hold_indices[0]) if hold_indices.size else 0
    relative_position_delta_mm = (
        object_position_in_hand - object_position_in_hand[relative_reference_index]
    ) * 1000.0
    relative_vertical_drift_mm = (
        object_hand_offset_world[:, 2] - object_hand_offset_world[relative_reference_index, 2]
    ) * 1000.0

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required; install project deps with `uv sync`.") from exc

    fig, axes = plt.subplots(
        8,
        1,
        figsize=(15, 23),
        sharex=True,
        gridspec_kw={"height_ratios": (1.0, 1.1, 1.5, 1.1, 1.1, 1.1, 1.1, 1.0)},
    )
    fig.suptitle("G1 + RH56DFTP MuJoCo Grasp V3.2: Tactile Residual Loop")

    axes[0].plot(time_s, bottom_clearance, color="#1f77b4", linewidth=2, label="clearance")
    axes[0].axhline(
        args.success_clearance,
        color="#2ca02c",
        linestyle="--",
        label="success threshold",
    )
    axes[0].axhline(0.0, color="#444444", linewidth=1)
    speed_axis = axes[0].twinx()
    speed_axis.plot(
        time_s,
        np.linalg.norm(object_velocity, axis=1),
        color="#17becf",
        alpha=0.65,
        label="object speed",
    )
    axes[0].set_ylabel("clearance (m)")
    speed_axis.set_ylabel("speed (m/s)")
    handles, labels = axes[0].get_legend_handles_labels()
    speed_handles, speed_labels = speed_axis.get_legend_handles_labels()
    axes[0].legend(handles + speed_handles, labels + speed_labels, loc="upper left", ncol=3)

    local_axis_colors = ("#2563eb", "#16a34a", "#dc2626")
    for axis_index, (axis_name, color) in enumerate(
        zip(("hand x", "hand y", "hand z"), local_axis_colors, strict=True)
    ):
        axes[1].plot(
            time_s,
            relative_position_delta_mm[:, axis_index],
            color=color,
            label=f"object relative {axis_name}",
        )
    axes[1].plot(
        time_s,
        relative_vertical_drift_mm,
        color="#111827",
        linewidth=1.6,
        linestyle="--",
        label="world vertical drift",
    )
    relative_speed_axis = axes[1].twinx()
    relative_speed_axis.plot(
        time_s,
        np.linalg.norm(object_velocity_in_hand, axis=1),
        color="#a855f7",
        alpha=0.45,
        label="relative speed",
    )
    axes[1].axhline(0.0, color="#64748b", linewidth=0.8)
    axes[1].set_ylabel("relative drift (mm)")
    relative_speed_axis.set_ylabel("relative speed (m/s)")
    handles, labels = axes[1].get_legend_handles_labels()
    speed_handles, speed_labels = relative_speed_axis.get_legend_handles_labels()
    axes[1].legend(handles + speed_handles, labels + speed_labels, loc="upper left", ncol=3)

    heatmap = axes[2].imshow(
        right_tactile.T,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap="magma",
        vmin=0.0,
        vmax=max(0.1, float(np.max(right_tactile, initial=0.0))),
        extent=(float(time_s[0]), float(time_s[-1]), -0.5, len(channel_names) - 0.5),
    )
    axes[2].set_yticks(np.arange(len(channel_names)))
    axes[2].set_yticklabels([_short_channel_name(name) for name in channel_names], fontsize=8)
    axes[2].set_ylabel("right tactile channel")
    colorbar = fig.colorbar(heatmap, ax=axes[2], pad=0.01)
    colorbar.set_label("normalized force")

    for finger_index, (finger_name, color) in enumerate(
        zip(finger_names, FINGER_COLORS, strict=True)
    ):
        axes[3].plot(
            time_s,
            right_group_force[:, finger_index],
            color=color,
            label=finger_name,
        )
    gate_axis = axes[3].twinx()
    gate_axis.step(
        time_s,
        right_gate,
        where="post",
        color="#111827",
        linewidth=1.5,
        alpha=0.75,
        label="right gate",
    )
    gate_axis.set_ylim(-0.05, 1.15)
    gate_axis.set_ylabel("gate")
    axes[3].set_ylabel("finger force")
    handles, labels = axes[3].get_legend_handles_labels()
    gate_handles, gate_labels = gate_axis.get_legend_handles_labels()
    axes[3].legend(handles + gate_handles, labels + gate_labels, loc="upper left", ncol=3)

    for finger_index, (finger_name, color) in enumerate(
        zip(finger_names, FINGER_COLORS, strict=True)
    ):
        axes[4].plot(
            time_s,
            right_confidence[:, finger_index],
            color=color,
            label=f"{finger_name} confidence",
        )
    axes[4].axhline(
        args.slip_confidence_threshold,
        color="#111827",
        linestyle="--",
        linewidth=1,
        label="trigger threshold",
    )
    ratio_axis = axes[4].twinx()
    ratio_axis.plot(
        time_s,
        np.max(right_ratio, axis=1),
        color="#64748b",
        alpha=0.65,
        label="max Ft/Fn",
    )
    ratio_axis.axhline(
        args.slip_ratio_onset,
        color="#64748b",
        linestyle=":",
        linewidth=1,
        label="ratio onset",
    )
    axes[4].set_ylim(-0.02, 1.02)
    axes[4].set_ylabel("slip confidence")
    ratio_axis.set_ylabel("Ft/Fn")
    handles, labels = axes[4].get_legend_handles_labels()
    ratio_handles, ratio_labels = ratio_axis.get_legend_handles_labels()
    axes[4].legend(handles + ratio_handles, labels + ratio_labels, loc="upper left", ncol=3)

    for finger_index, (finger_name, color) in enumerate(
        zip(finger_names, FINGER_COLORS, strict=True)
    ):
        axes[5].plot(
            time_s,
            finger_force_plot[:, finger_index, 2],
            color=color,
            label=f"{finger_name} vertical force",
        )
    axes[5].plot(
        time_s,
        np.sum(finger_force_plot[:, :, 2], axis=1),
        color="#64748b",
        linewidth=1.2,
        linestyle="--",
        label="total mapped vertical force",
    )
    axes[5].plot(
        time_s,
        hand_force_plot[:, 2],
        color="#111827",
        linewidth=1.8,
        label="all-hand vertical force",
    )
    torque_axis = axes[5].twinx()
    torque_axis.plot(
        time_s,
        np.linalg.norm(hand_torque_plot, axis=1),
        color="#ec4899",
        alpha=0.5,
        label="all-hand torque norm",
    )
    axes[5].axhline(0.0, color="#64748b", linewidth=0.8)
    axes[5].set_ylabel("force on object z (N)")
    torque_axis.set_ylabel("torque about object (N m)")
    handles, labels = axes[5].get_legend_handles_labels()
    torque_handles, torque_labels = torque_axis.get_legend_handles_labels()
    axes[5].legend(handles + torque_handles, labels + torque_labels, loc="upper left", ncol=3)

    for finger_index, (finger_name, color) in enumerate(
        zip(finger_names, FINGER_COLORS, strict=True),
        start=1,
    ):
        axes[6].plot(
            time_s,
            residual[:, finger_index],
            color=color,
            label=f"{finger_name} residual",
        )
    axes[6].axhline(0.0, color="#444444", linewidth=1)
    axes[6].set_ylabel("action correction")
    axes[6].legend(loc="upper left", ncol=3)

    axes[7].step(
        time_s,
        data["mapped_right_contacts"],
        where="post",
        color="#d62728",
        label="mapped tactile contacts",
    )
    quality_axis = axes[7].twinx()
    quality_axis.plot(
        time_s,
        np.max(np.abs(corrected - nominal), axis=1),
        color="#9467bd",
        label="max applied residual",
    )
    quality_axis.plot(time_s, arm_error, color="#17becf", label="max arm error")
    safety_indices = np.flatnonzero(data["safety_intervened"])
    if safety_indices.size:
        axes[7].scatter(
            time_s[safety_indices],
            np.zeros(safety_indices.size),
            color="#111827",
            marker="x",
            label="safety intervention",
            zorder=4,
        )
    axes[7].set_ylabel("contact count")
    quality_axis.set_ylabel("action / arm error")
    axes[7].set_xlabel("simulation time (s)")
    handles, labels = axes[7].get_legend_handles_labels()
    quality_handles, quality_labels = quality_axis.get_legend_handles_labels()
    axes[7].legend(
        handles + quality_handles,
        labels + quality_labels,
        loc="upper left",
        ncol=2,
    )

    phase_ranges = _phase_ranges(time_s, phase_index, phase_names)
    for axis_index, axis in enumerate(axes):
        for start, end, _, color in phase_ranges:
            if axis_index != 2:
                axis.axvspan(start, end, color=color, alpha=0.24, zorder=-1)
            else:
                axis.axvline(start, color="#f3f4f6", linewidth=0.6, alpha=0.8)
    for start, end, phase_name, _ in phase_ranges:
        axes[0].text(
            0.5 * (start + end),
            1.01,
            phase_name,
            transform=axes[0].get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=8,
        )

    for axis in axes:
        axis.grid(True, alpha=0.2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=180)
    print(f"Saved MuJoCo grasp V3.2 visualization to {args.output}")


if __name__ == "__main__":
    main()
