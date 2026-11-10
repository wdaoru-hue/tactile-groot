# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Visualize the MuJoCo V3.3 paired sliding-friction sweep."""

import argparse
import csv
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/friction_sweep/benchmark_pairs.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/friction_sweep/friction_sweep.png"
        ),
    )
    parser.add_argument(
        "--reference-input",
        type=Path,
        default=None,
        help="Optional fixed-gain benchmark_pairs.csv for adaptive comparison.",
    )
    parser.add_argument("--title", default=None)
    parser.add_argument("--baseline-label", default=None)
    parser.add_argument("--residual-label", default=None)
    parser.add_argument("--reference-label", default=None)
    parser.add_argument("--success-clearance", type=float, default=0.03)
    return parser.parse_args(argv)


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        rows = [
            row
            for row in csv.DictReader(file)
            if row["profile"] in ("friction_only", "low_friction_repeat")
        ]
    if not rows:
        raise ValueError(f"No friction-study rows found in {path}")
    return sorted(rows, key=lambda row: float(row["sliding_friction"]))


def _float(row: dict[str, Any], key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def _bool(row: dict[str, Any], key: str) -> bool:
    return str(row.get(key, "")).lower() == "true"


def _group_rows(rows: list[dict[str, Any]]) -> list[tuple[float, list[dict[str, Any]]]]:
    grouped: dict[float, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(_float(row, "sliding_friction"), []).append(row)
    return sorted(grouped.items())


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    values = np.asarray([_float(row, key) for row in rows])
    return float(np.nanmean(values)) if np.any(np.isfinite(values)) else math.nan


def main() -> None:
    args = parse_args()
    rows = _load_rows(args.input)
    reference_rows = _load_rows(args.reference_input) if args.reference_input else None
    grouped = _group_rows(rows)
    friction = np.asarray([value for value, _ in grouped])
    baseline_success = np.asarray(
        [
            np.mean([_bool(row, "baseline_success") for row in level_rows])
            for _, level_rows in grouped
        ]
    )
    residual_success = np.asarray(
        [
            np.mean([_bool(row, "residual_success") for row in level_rows])
            for _, level_rows in grouped
        ]
    )
    baseline_clearance = np.asarray(
        [_mean(level_rows, "baseline_final_clearance") for _, level_rows in grouped]
    )
    residual_clearance = np.asarray(
        [_mean(level_rows, "residual_final_clearance") for _, level_rows in grouped]
    )
    baseline_std = np.asarray(
        [_mean(level_rows, "baseline_hold_tactile_std") for _, level_rows in grouped]
    )
    residual_std = np.asarray(
        [_mean(level_rows, "residual_hold_tactile_std") for _, level_rows in grouped]
    )
    std_increase = np.asarray(
        [
            _mean(
                [
                    row
                    for row in level_rows
                    if _bool(row, "baseline_success") and _bool(row, "residual_success")
                ],
                "tactile_std_reduction",
            )
            * -1.0
            for _, level_rows in grouped
        ]
    )
    both_success = np.isfinite(std_increase)
    safety_steps = np.asarray(
        [_mean(level_rows, "safety_intervention_steps") for _, level_rows in grouped]
    )
    baseline_label = rows[0].get("baseline_controller_variant", "baseline").replace("_", " ")
    residual_label = rows[0].get("residual_controller_variant", "residual").replace("_", " ")
    baseline_label = args.baseline_label or baseline_label
    residual_label = args.residual_label or (
        "adaptive residual" if reference_rows is not None else residual_label
    )
    reference_label = args.reference_label or "fixed residual"
    if reference_rows is not None:
        reference_by_friction = dict(_group_rows(reference_rows))
        reference_groups = [reference_by_friction[value] for value in friction]
        fixed_success = np.asarray(
            [
                np.mean([_bool(row, "residual_success") for row in level_rows])
                for level_rows in reference_groups
            ]
        )
        fixed_std = np.asarray(
            [_mean(level_rows, "residual_hold_tactile_std") for level_rows in reference_groups]
        )
        fixed_safety = np.asarray(
            [_mean(level_rows, "safety_intervention_steps") for level_rows in reference_groups]
        )

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required; install project deps with `uv sync`.") from exc

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    title = args.title or "MuJoCo V3.3 Sliding-friction Sweep"
    if args.title is None and reference_rows is not None:
        title += ": Fixed vs Adaptive Gain"
    fig.suptitle(title)

    axes[0, 0].plot(
        friction,
        baseline_success,
        color="#7f7f7f",
        marker="o",
        label=baseline_label,
    )
    axes[0, 0].plot(
        friction,
        residual_success,
        color="#2ca02c",
        marker="x",
        label=residual_label,
    )
    if reference_rows is not None:
        axes[0, 0].plot(
            friction,
            fixed_success,
            color="#1f77b4",
            marker="+",
            linestyle="--",
            label=reference_label,
        )
    axes[0, 0].set_ylim(-0.05, 1.05)
    axes[0, 0].set_title("Strict benchmark success rate")
    axes[0, 0].legend(loc="best")

    axes[0, 1].axhline(
        args.success_clearance,
        color="#2ca02c",
        linestyle="--",
        label="final clearance threshold",
    )
    axes[0, 1].plot(
        friction,
        baseline_clearance,
        color="#7f7f7f",
        marker="o",
        label=baseline_label,
    )
    axes[0, 1].plot(
        friction,
        residual_clearance,
        color="#1f77b4",
        marker="x",
        label=residual_label,
    )
    axes[0, 1].set_title("Final object clearance")
    axes[0, 1].set_ylabel("bottom clearance (m)")
    axes[0, 1].legend(loc="best")

    axes[1, 0].plot(
        friction,
        baseline_std,
        color="#7f7f7f",
        marker="o",
        label=baseline_label,
    )
    axes[1, 0].plot(
        friction,
        residual_std,
        color="#d62728",
        marker="x",
        label=residual_label,
    )
    if reference_rows is not None:
        axes[1, 0].plot(
            friction,
            fixed_std,
            color="#1f77b4",
            marker="+",
            linestyle="--",
            label=reference_label,
        )
    axes[1, 0].set_title("Hold tactile variability")
    axes[1, 0].set_xlabel("sliding friction")
    axes[1, 0].set_ylabel("tactile std")
    axes[1, 0].legend(loc="best")

    axes[1, 1].axhline(0.0, color="#555555", linestyle="--", linewidth=1)
    axes[1, 1].scatter(
        friction[both_success],
        std_increase[both_success],
        color="#9467bd",
        s=50,
        label="std increase",
    )
    axes[1, 1].set_title("Residual behavior in successful pairs")
    axes[1, 1].set_xlabel("sliding friction")
    axes[1, 1].set_ylabel("residual std - baseline std")
    safety_axis = axes[1, 1].twinx()
    safety_axis.plot(
        friction,
        safety_steps,
        color="#ff7f0e",
        marker=".",
        alpha=0.75,
        label="safety interventions",
    )
    if reference_rows is not None:
        safety_axis.plot(
            friction,
            fixed_safety,
            color="#1f77b4",
            linestyle="--",
            alpha=0.75,
            label=f"{reference_label} safety interventions",
        )
    safety_axis.set_ylabel("intervention steps")
    handles, labels = axes[1, 1].get_legend_handles_labels()
    safety_handles, safety_labels = safety_axis.get_legend_handles_labels()
    axes[1, 1].legend(
        handles + safety_handles,
        labels + safety_labels,
        loc="best",
    )

    for axis in axes.flat:
        axis.grid(True, alpha=0.25)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=180)
    print(f"Saved MuJoCo friction sweep visualization to {args.output}")


if __name__ == "__main__":
    main()
