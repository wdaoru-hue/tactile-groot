# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Visualize single-factor tactile dynamics attribution from MuJoCo V3.3."""

import argparse
import csv
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

PROFILES = ("friction_only", "noise_only", "delay_only", "contact_combined")
PROFILE_LABELS = ("friction", "noise", "delay", "combined")
PROFILE_COLORS = ("#1f77b4", "#d62728", "#9467bd", "#ff7f0e")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            "examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/"
            "contact_dynamics_attribution/benchmark_pairs.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/"
            "contact_dynamics_attribution/attribution_summary.png"
        ),
    )
    return parser.parse_args(argv)


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No contact-attribution rows found in {path}")
    return rows


def _float(row: dict[str, Any], key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def _bool(row: dict[str, Any], key: str) -> bool:
    return str(row.get(key, "")).lower() == "true"


def _successful_rows(rows: list[dict[str, Any]], profile: str) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row["profile"] == profile
        and row["outcome"] == "both_success"
        and math.isfinite(_float(row, "tactile_std_reduction"))
    ]


def _std_increase(row: dict[str, Any]) -> float:
    return -_float(row, "tactile_std_reduction")


def _correlation(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def _plot_factor(
    axis: Any,
    rows: list[dict[str, Any]],
    profile: str,
    parameter: str,
    xlabel: str,
    color: str,
) -> None:
    successful = _successful_rows(rows, profile)
    x = np.asarray([_float(row, parameter) for row in successful], dtype=np.float64)
    y = np.asarray([_std_increase(row) for row in successful], dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    axis.axhline(0.0, color="#555555", linestyle="--", linewidth=1)
    axis.scatter(x, y, color=color, s=55)
    if x.size >= 2 and np.std(x) > 0:
        coefficients = np.polyfit(x, y, deg=1)
        line_x = np.linspace(float(np.min(x)), float(np.max(x)), 100)
        axis.plot(line_x, np.polyval(coefficients, line_x), color=color, alpha=0.7)
    correlation = _correlation(x, y)
    correlation_text = "n/a" if not math.isfinite(correlation) else f"{correlation:+.2f}"
    axis.set_title(f"{xlabel} effect, r={correlation_text}")
    axis.set_xlabel(xlabel)
    axis.set_ylabel("tactile std increase")
    if parameter == "tactile_noise_std" and x.size:
        ticks = np.unique(x)
        axis.set_xticks(ticks, [f"{value:.3f}" for value in ticks])


def main() -> None:
    args = parse_args()
    rows = _load_rows(args.input)

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required; install project deps with `uv sync`.") from exc

    x = np.arange(len(PROFILES))
    baseline_rates = []
    residual_rates = []
    means = []
    worsened_fractions = []
    for profile in PROFILES:
        selected = [row for row in rows if row["profile"] == profile]
        baseline_rates.append(
            float(np.mean([_bool(row, "baseline_success") for row in selected]))
            if selected
            else math.nan
        )
        residual_rates.append(
            float(np.mean([_bool(row, "residual_success") for row in selected]))
            if selected
            else math.nan
        )
        successful = _successful_rows(rows, profile)
        increases = np.asarray([_std_increase(row) for row in successful], dtype=np.float64)
        means.append(float(np.mean(increases)) if increases.size else math.nan)
        worsened_fractions.append(float(np.mean(increases > 0)) if increases.size else math.nan)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("MuJoCo V3.3 Contact Dynamics Attribution")

    width = 0.36
    axes[0, 0].bar(x - width / 2, baseline_rates, width, color="#7f7f7f", label="baseline")
    axes[0, 0].bar(x + width / 2, residual_rates, width, color="#2ca02c", label="residual")
    axes[0, 0].set_title("Grasp success rate")
    axes[0, 0].set_xticks(x, PROFILE_LABELS)
    axes[0, 0].set_ylim(0.0, 1.05)
    axes[0, 0].legend(loc="best")

    axes[0, 1].axhline(0.0, color="#555555", linestyle="--", linewidth=1)
    axes[0, 1].bar(x, means, color=PROFILE_COLORS, alpha=0.75)
    for profile_index, profile in enumerate(PROFILES):
        increases = [_std_increase(row) for row in _successful_rows(rows, profile)]
        axes[0, 1].scatter(
            np.full(len(increases), profile_index),
            increases,
            color="#111111",
            s=25,
            zorder=3,
        )
    axes[0, 1].set_title("Residual-induced tactile variability")
    axes[0, 1].set_xticks(x, PROFILE_LABELS)
    axes[0, 1].set_ylabel("residual std - baseline std")

    axes[0, 2].bar(x, worsened_fractions, color=PROFILE_COLORS)
    axes[0, 2].set_title("Fraction of successful pairs worsened")
    axes[0, 2].set_xticks(x, PROFILE_LABELS)
    axes[0, 2].set_ylim(0.0, 1.05)
    axes[0, 2].set_ylabel("fraction")

    _plot_factor(
        axes[1, 0],
        rows,
        "friction_only",
        "sliding_friction",
        "sliding friction",
        PROFILE_COLORS[0],
    )
    _plot_factor(
        axes[1, 1],
        rows,
        "noise_only",
        "tactile_noise_std",
        "tactile noise std",
        PROFILE_COLORS[1],
    )
    _plot_factor(
        axes[1, 2],
        rows,
        "delay_only",
        "tactile_delay_steps",
        "tactile delay steps",
        PROFILE_COLORS[2],
    )

    for axis in axes.flat:
        axis.grid(True, alpha=0.25)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=180)
    print(f"Saved MuJoCo contact attribution visualization to {args.output}")


if __name__ == "__main__":
    main()
