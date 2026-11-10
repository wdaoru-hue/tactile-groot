# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Visualize paired baseline/residual results from the MuJoCo V3.3 benchmark."""

import argparse
import csv
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

OUTCOME_COLORS = {
    "residual_win": "#2ca02c",
    "regression": "#d62728",
    "both_success": "#1f77b4",
    "both_fail": "#7f7f7f",
    "incomplete": "#ff7f0e",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/benchmark_pairs.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/benchmark_summary.png"),
    )
    return parser.parse_args(argv)


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No V3.3 benchmark rows found in {path}")
    return rows


def _float(row: dict[str, Any], key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def _bool(row: dict[str, Any], key: str) -> bool:
    return str(row.get(key, "")).lower() == "true"


def _finite_pairs(
    rows: list[dict[str, Any]],
    baseline_key: str,
    residual_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    pairs = [(_float(row, baseline_key), _float(row, residual_key)) for row in rows]
    pairs = [
        (baseline, residual)
        for baseline, residual in pairs
        if math.isfinite(baseline) and math.isfinite(residual)
    ]
    if not pairs:
        return np.asarray([]), np.asarray([])
    values = np.asarray(pairs, dtype=np.float64)
    return values[:, 0], values[:, 1]


def main() -> None:
    args = parse_args()
    rows = _load_rows(args.input)

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required; install project deps with `uv sync`.") from exc

    complete_rows = [
        row for row in rows if _bool(row, "baseline_completed") and _bool(row, "residual_completed")
    ]
    baseline_success = (
        float(np.mean([_bool(row, "baseline_success") for row in complete_rows]))
        if complete_rows
        else math.nan
    )
    residual_success = (
        float(np.mean([_bool(row, "residual_success") for row in complete_rows]))
        if complete_rows
        else math.nan
    )
    outcomes = tuple(OUTCOME_COLORS)
    outcome_counts = [sum(row["outcome"] == outcome for row in rows) for outcome in outcomes]

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle("G1 + RH56DFTP MuJoCo Grasp V3.3 Robustness Benchmark")

    rates = [baseline_success, residual_success]
    bars = axes[0, 0].bar(
        ("Baseline", "Tactile residual"),
        rates,
        color=("#7f7f7f", "#2ca02c"),
    )
    axes[0, 0].set_title("Grasp success rate")
    axes[0, 0].set_ylim(0.0, 1.05)
    axes[0, 0].set_ylabel("success rate")
    for bar, value in zip(bars, rates, strict=True):
        if math.isfinite(value):
            axes[0, 0].text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.02,
                f"{value:.1%}",
                ha="center",
            )

    axes[0, 1].bar(
        np.arange(len(outcomes)),
        outcome_counts,
        color=[OUTCOME_COLORS[outcome] for outcome in outcomes],
    )
    axes[0, 1].set_title("Paired outcomes")
    axes[0, 1].set_xticks(
        np.arange(len(outcomes)),
        [outcome.replace("_", "\n") for outcome in outcomes],
    )
    axes[0, 1].set_ylabel("case count")

    successful_rows = [row for row in complete_rows if row["outcome"] == "both_success"]
    baseline_std, residual_std = _finite_pairs(
        successful_rows,
        "baseline_hold_tactile_std",
        "residual_hold_tactile_std",
    )
    if baseline_std.size:
        limit = max(float(np.max(baseline_std)), float(np.max(residual_std)), 1e-3) * 1.08
        axes[1, 0].plot((0.0, limit), (0.0, limit), color="#555555", linestyle="--")
        axes[1, 0].scatter(
            baseline_std,
            residual_std,
            c=[
                OUTCOME_COLORS.get(row["outcome"], "#7f7f7f")
                for row in successful_rows
                if math.isfinite(_float(row, "baseline_hold_tactile_std"))
                and math.isfinite(_float(row, "residual_hold_tactile_std"))
            ],
            s=45,
        )
        axes[1, 0].set_xlim(0.0, limit)
        axes[1, 0].set_ylim(0.0, limit)
    axes[1, 0].set_title("Hold tactile variability")
    axes[1, 0].set_xlabel("baseline std")
    axes[1, 0].set_ylabel("residual std")
    axes[1, 0].text(
        0.03,
        0.96,
        "below diagonal is better",
        transform=axes[1, 0].transAxes,
        va="top",
    )

    for row in complete_rows:
        friction = _float(row, "sliding_friction")
        baseline_clearance = _float(row, "baseline_final_clearance")
        residual_clearance = _float(row, "residual_final_clearance")
        if not all(
            math.isfinite(value) for value in (friction, baseline_clearance, residual_clearance)
        ):
            continue
        axes[1, 1].plot(
            (friction, friction),
            (baseline_clearance, residual_clearance),
            color="#bbbbbb",
            linewidth=1,
        )
        axes[1, 1].scatter(
            friction,
            baseline_clearance,
            color="#7f7f7f",
            marker="o",
            s=35,
        )
        axes[1, 1].scatter(
            friction,
            residual_clearance,
            color="#2ca02c",
            marker="x",
            s=45,
        )
    axes[1, 1].set_title("Final clearance vs sliding friction")
    axes[1, 1].set_xlabel("sliding friction")
    axes[1, 1].set_ylabel("final bottom clearance (m)")
    axes[1, 1].scatter([], [], color="#7f7f7f", marker="o", label="baseline")
    axes[1, 1].scatter([], [], color="#2ca02c", marker="x", label="residual")
    axes[1, 1].legend(loc="best")

    for axis in axes.flat:
        axis.grid(True, alpha=0.25)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=180)
    print(f"Saved MuJoCo grasp V3.3 visualization to {args.output}")


if __name__ == "__main__":
    main()
