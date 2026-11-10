# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Visualize read-only tactile-state predictions stored by MuJoCo V3.2."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from evaluate_tactile_state_shadow import build_hysteretic_truth
import numpy as np


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

PHASE_COLORS = ("#dbeafe", "#ffedd5", "#dcfce7", "#fee2e2", "#ede9fe", "#cffafe", "#e5e7eb")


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
        "--output",
        type=Path,
        default=Path(
            "examples/G1_RH56_TACTILE/outputs/tactile_state_shadow_v1/shadow_diagnostics.png"
        ),
    )
    parser.add_argument("--hand", choices=("left", "right"), default="right")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    with np.load(args.input, allow_pickle=False) as trace:
        if not bool(trace.get("tactile_state_shadow_enabled", False)):
            raise SystemExit(f"{args.input} does not contain an enabled tactile-state shadow run")
        time_s = trace["time_s"]
        phase_index = trace["phase_index"]
        phase_names = tuple(str(value) for value in trace["phase_names"])
        hand_index = 0 if args.hand == "left" else 1
        prefix = args.hand
        ready = trace["tactile_state_shadow_ready"]
        updated = trace["tactile_state_shadow_updated"]
        truth = build_hysteretic_truth(trace)
        normal_truth = np.sum(trace[f"{prefix}_finger_normal_force"], axis=1)
        tangent_truth = np.sum(trace[f"{prefix}_finger_tangential_force"], axis=1)
        contact_truth = np.mean(truth["contact"][:, hand_index], axis=1)
        slip_truth = np.mean(truth["slip"][:, hand_index], axis=1)
        normal_prediction = np.sum(
            trace["tactile_state_shadow_normal_force"][:, hand_index], axis=1
        )
        tangent_prediction = np.sum(
            trace["tactile_state_shadow_tangential_force"][:, hand_index], axis=1
        )
        contact_probability = np.mean(
            trace["tactile_state_shadow_contact_probability"][:, hand_index], axis=1
        )
        slip_probability = np.mean(
            trace["tactile_state_shadow_slip_probability"][:, hand_index], axis=1
        )
        contact_state = np.mean(trace["tactile_state_shadow_contact_state"][:, hand_index], axis=1)
        slip_state = np.mean(trace["tactile_state_shadow_slip_state"][:, hand_index], axis=1)
        stability = trace["tactile_state_shadow_stability_probability"][:, hand_index, 0]
        health = np.mean(
            trace["tactile_state_shadow_sensor_health_probability"][:, hand_index], axis=1
        )
        latency_ms = trace["tactile_state_shadow_inference_latency_ms"]

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required; install project deps with `uv sync`.") from exc

    figure, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True, constrained_layout=True)
    figure.suptitle(
        f"MuJoCo V3.2 {args.hand.title()}-hand Tactile-state Shadow Mode\n"
        "Read-only predictions: no action feedback",
        fontweight="bold",
    )
    _prediction_axis(
        axes[0, 0], time_s, normal_truth, normal_prediction, ready, "Total normal force", "N"
    )
    _prediction_axis(
        axes[0, 1],
        time_s,
        tangent_truth,
        tangent_prediction,
        ready,
        "Total tangential force",
        "N",
    )
    _state_axis(
        axes[1, 0],
        time_s,
        contact_truth,
        contact_probability,
        contact_state,
        ready,
        "Contact occupancy",
    )
    _state_axis(
        axes[1, 1],
        time_s,
        slip_truth,
        slip_probability,
        slip_state,
        ready,
        "Slip occupancy",
    )
    axes[2, 0].plot(time_s[ready], stability[ready], label="grasp stability", color="#2563eb")
    axes[2, 0].plot(time_s[ready], health[ready], label="mean sensor health", color="#16a34a")
    axes[2, 0].set_ylim(-0.02, 1.02)
    axes[2, 0].set_title("Reliability estimates")
    axes[2, 0].set_ylabel("probability")
    axes[2, 0].legend()

    update_indices = np.flatnonzero(updated)
    axes[2, 1].plot(
        time_s[update_indices],
        latency_ms[update_indices],
        color="#7c3aed",
        linewidth=1.0,
    )
    axes[2, 1].set_title("Shadow inference latency")
    axes[2, 1].set_ylabel("latency (ms)")
    axes[2, 1].text(
        0.02,
        0.95,
        f"mean={np.mean(latency_ms[update_indices]):.2f} ms\n"
        f"max={np.max(latency_ms[update_indices]):.2f} ms",
        transform=axes[2, 1].transAxes,
        va="top",
    )

    for axis in axes.flat:
        _shade_phases(axis, time_s, phase_index, phase_names)
        axis.grid(True, alpha=0.2)
        axis.set_xlabel("simulation time (s)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    print(f"Saved tactile-state shadow visualization to {args.output}")


def _prediction_axis(
    axis,
    time_s: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    ready: np.ndarray,
    title: str,
    ylabel: str,
) -> None:
    axis.plot(time_s, truth, color="#222222", linewidth=1.0, label="MuJoCo truth")
    axis.plot(time_s[ready], prediction[ready], color="#d1495b", label="shadow prediction")
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.legend()


def _state_axis(
    axis,
    time_s: np.ndarray,
    truth: np.ndarray,
    probability: np.ndarray,
    state: np.ndarray,
    ready: np.ndarray,
    title: str,
) -> None:
    axis.step(time_s, truth, where="post", color="#222222", linewidth=1.0, label="MuJoCo truth")
    axis.plot(time_s[ready], probability[ready], color="#d1495b", label="mean probability")
    axis.step(
        time_s[ready],
        state[ready],
        where="post",
        color="#2563eb",
        alpha=0.65,
        label="thresholded state",
    )
    axis.set_ylim(-0.02, 1.02)
    axis.set_title(title)
    axis.set_ylabel("finger fraction")
    axis.legend()


def _shade_phases(
    axis,
    time_s: np.ndarray,
    phase_index: np.ndarray,
    phase_names: tuple[str, ...],
) -> None:
    for index, _ in enumerate(phase_names):
        selected = np.flatnonzero(phase_index == index)
        if selected.size:
            axis.axvspan(
                time_s[selected[0]],
                time_s[selected[-1]],
                color=PHASE_COLORS[index % len(PHASE_COLORS)],
                alpha=0.16,
                zorder=-1,
            )


if __name__ == "__main__":
    main()
