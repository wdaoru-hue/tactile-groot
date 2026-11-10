# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Visualize the four-controller MuJoCo V3.3 ablation."""

import argparse
import csv
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

VARIANTS = (
    "no_residual",
    "legacy_slip",
    "slip_confidence",
    "slip_confidence_no_thumb_close",
)
LABELS = {
    "no_residual": "A  No residual",
    "legacy_slip": "B  Legacy force-drop",
    "slip_confidence": "C  Slip confidence",
    "slip_confidence_no_thumb_close": "D  C + block thumb close",
}
SHORT_LABELS = {
    "no_residual": "A",
    "legacy_slip": "B",
    "slip_confidence": "C",
    "slip_confidence_no_thumb_close": "D",
}
COLORS = {
    "no_residual": "#6b7280",
    "legacy_slip": "#2563eb",
    "slip_confidence": "#f59e0b",
    "slip_confidence_no_thumb_close": "#059669",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    default_dir = Path(
        "examples/G1_RH56_TACTILE/outputs/mujoco_grasp_v3_3/controller_ablation_thumb04"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=default_dir / "controller_ablation_runs.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=default_dir / "controller_ablation.png",
    )
    parser.add_argument(
        "--title",
        default="MuJoCo V3.3 Controller Ablation (Thumb Flex 0.4)",
    )
    return parser.parse_args(argv)


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        rows = [
            row
            for row in csv.DictReader(file)
            if _bool(row, "run_completed") and row.get("controller_variant") in VARIANTS
        ]
    if not rows:
        raise ValueError(f"No completed controller-ablation rows found in {path}")
    return rows


def _float(row: dict[str, Any], key: str) -> float:
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def _bool(row: dict[str, Any], key: str) -> bool:
    return str(row.get(key, "")).lower() == "true"


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    values = [_float(row, key) for row in rows]
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite)) if finite else math.nan


def _rate(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([_bool(row, key) for row in rows])) if rows else math.nan


def _rows_for(
    rows: list[dict[str, Any]],
    variant: str,
    friction: float | None = None,
) -> list[dict[str, Any]]:
    selected = [row for row in rows if row["controller_variant"] == variant]
    if friction is not None:
        selected = [
            row for row in selected if math.isclose(_float(row, "sliding_friction"), friction)
        ]
    return selected


def _plot_rate_bars(axis: Any, rows: list[dict[str, Any]]) -> None:
    x = np.arange(len(VARIANTS))
    success = [_rate(_rows_for(rows, variant), "benchmark_success") for variant in VARIANTS]
    drops = [_rate(_rows_for(rows, variant), "dropped_after_lift") for variant in VARIANTS]
    width = 0.36
    success_bars = axis.bar(
        x - width / 2,
        success,
        width,
        color=[COLORS[variant] for variant in VARIANTS],
        label="Success",
    )
    axis.bar(
        x + width / 2,
        drops,
        width,
        color=[COLORS[variant] for variant in VARIANTS],
        alpha=0.35,
        hatch="//",
        label="Post-lift drop",
    )
    axis.set_title("Overall outcome")
    axis.set_ylabel("rate")
    axis.set_ylim(0.0, 1.08)
    axis.set_xticks(x, [SHORT_LABELS[variant] for variant in VARIANTS])
    axis.legend(loc="lower left")
    for bar, value in zip(success_bars, success, strict=True):
        if math.isfinite(value):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.025,
                f"{value:.0%}",
                ha="center",
                fontsize=9,
            )


def _plot_friction_lines(
    axis: Any,
    rows: list[dict[str, Any]],
    *,
    key: str,
    title: str,
    ylabel: str,
    scale: float = 1.0,
) -> None:
    frictions = sorted(
        {friction for row in rows if math.isfinite(friction := _float(row, "sliding_friction"))}
    )
    for variant in VARIANTS:
        means = []
        for friction in frictions:
            selected = _rows_for(rows, variant, friction)
            values = [value * scale for row in selected if math.isfinite(value := _float(row, key))]
            means.append(float(np.mean(values)) if values else math.nan)
            if values:
                offsets = np.linspace(-0.012, 0.012, len(values))
                axis.scatter(
                    np.asarray([friction] * len(values)) + offsets,
                    values,
                    color=COLORS[variant],
                    alpha=0.45,
                    s=22,
                )
        axis.plot(
            frictions,
            means,
            color=COLORS[variant],
            marker="o",
            linewidth=2,
            label=LABELS[variant],
        )
    axis.set_title(title)
    axis.set_xlabel("sliding friction")
    axis.set_ylabel(ylabel)


def _plot_metric_bars(
    axis: Any,
    rows: list[dict[str, Any]],
    *,
    key: str,
    title: str,
    ylabel: str,
    scale: float = 1.0,
) -> None:
    x = np.arange(len(VARIANTS))
    groups = [_rows_for(rows, variant) for variant in VARIANTS]
    means = [_mean(group, key) * scale for group in groups]
    axis.bar(
        x,
        means,
        color=[COLORS[variant] for variant in VARIANTS],
    )
    for index, group in enumerate(groups):
        values = [value * scale for row in group if math.isfinite(value := _float(row, key))]
        if values:
            offsets = np.linspace(-0.09, 0.09, len(values))
            axis.scatter(
                index + offsets,
                values,
                color="#111827",
                alpha=0.45,
                s=18,
                zorder=3,
            )
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.set_xticks(x, [SHORT_LABELS[variant] for variant in VARIANTS])


def _plot_success_by_friction(axis: Any, rows: list[dict[str, Any]]) -> None:
    frictions = sorted(
        {friction for row in rows if math.isfinite(friction := _float(row, "sliding_friction"))}
    )
    x = np.arange(len(frictions))
    width = 0.19
    for variant_index, variant in enumerate(VARIANTS):
        rates = [
            _rate(_rows_for(rows, variant, friction), "benchmark_success") for friction in frictions
        ]
        offset = (variant_index - (len(VARIANTS) - 1) / 2) * width
        axis.bar(
            x + offset,
            rates,
            width,
            color=COLORS[variant],
            label=LABELS[variant],
        )
    axis.set_title("Success across friction levels")
    axis.set_xlabel("sliding friction")
    axis.set_ylabel("success rate")
    axis.set_ylim(0.0, 1.05)
    axis.set_xticks(x, [f"{friction:.2f}" for friction in frictions])
    axis.legend(loc="lower right", fontsize=8)


def main() -> None:
    args = parse_args()
    rows = _load_rows(args.input)
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required; install project deps with `uv sync`.") from exc

    fig, axes = plt.subplots(3, 2, figsize=(14, 13))
    fig.suptitle(args.title, fontsize=16)
    _plot_rate_bars(axes[0, 0], rows)
    _plot_success_by_friction(axes[0, 1], rows)
    successful_rows = [row for row in rows if _bool(row, "benchmark_success")]
    _plot_friction_lines(
        axes[1, 0],
        successful_rows,
        key="hold_max_downward_slip_relative_to_hand",
        title="Object downward slip (successful grasps)",
        ylabel="max downward slip (mm)",
        scale=1000.0,
    )
    _plot_metric_bars(
        axes[1, 1],
        successful_rows,
        key="hold_axis_tilt_change_deg",
        title="Cylinder-axis change (successful grasps)",
        ylabel="axis change (deg)",
    )
    _plot_metric_bars(
        axes[2, 0],
        successful_rows,
        key="hold_mean_thumb_vertical_force",
        title="Mean thumb vertical force (successful grasps)",
        ylabel="world-Z force (N; positive supports)",
    )
    _plot_metric_bars(
        axes[2, 1],
        successful_rows,
        key="hold_normalized_tactile_std",
        title="Hold tactile variability (successful grasps)",
        ylabel="normalized tactile std",
    )

    for axis in axes.flat:
        axis.grid(True, alpha=0.25)
    fig.text(
        0.5,
        0.01,
        "A: no residual   B: legacy force-drop   C: slip confidence   "
        "D: C + block positive thumb residual. Quality panels exclude failed grasps.",
        ha="center",
        fontsize=10,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.035, 1.0, 0.97))
    fig.savefig(args.output, dpi=180)
    print(f"Saved controller-ablation visualization to {args.output}")


if __name__ == "__main__":
    main()
