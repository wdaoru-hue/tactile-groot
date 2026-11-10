# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Visualize aggregate metrics from a tactile fault benchmark summary."""

import argparse
import csv
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")


FAULT_TYPES = ("nan", "inf", "spike", "saturation", "stuck_zero", "noise", "delay")
FAULT_TARGETS = ("left", "right", "both")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="examples/G1_RH56_TACTILE/fault_benchmark/benchmark_summary.csv",
    )
    parser.add_argument(
        "--output",
        default="examples/G1_RH56_TACTILE/outputs/fault_benchmark/benchmark_summary.png",
    )
    return parser.parse_args()


def parse_float(value: str | None) -> float:
    if value in (None, "", "None"):
        return math.nan
    return float(value)


def parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    return value.lower() == "true"


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No benchmark rows found in {path}")
    return rows


def mean_for(rows: list[dict[str, Any]], fault_type: str, target: str, key: str) -> float:
    values = [
        parse_float(row[key])
        for row in rows
        if row["fault_type"] == fault_type and row["fault_target"] == target
    ]
    values = [value for value in values if math.isfinite(value)]
    return float(np.mean(values)) if values else math.nan


def nanmean_rows(matrix: np.ndarray) -> np.ndarray:
    values = []
    for row in matrix:
        finite = row[np.isfinite(row)]
        values.append(float(np.mean(finite)) if finite.size else math.nan)
    return np.asarray(values, dtype=np.float32)


def pass_rate_for(rows: list[dict[str, Any]], fault_type: str, target: str) -> float:
    values = [
        parse_bool(row["passed"])
        for row in rows
        if row["fault_type"] == fault_type and row["fault_target"] == target
    ]
    return float(np.mean(values)) if values else math.nan


def main() -> None:
    args = parse_args()
    rows = load_rows(Path(args.input))

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required; install project deps with `uv sync`.") from exc

    pass_matrix = np.asarray(
        [
            [pass_rate_for(rows, fault_type, target) for target in FAULT_TARGETS]
            for fault_type in FAULT_TYPES
        ],
        dtype=np.float32,
    )
    guard_matrix = np.asarray(
        [
            [
                mean_for(rows, fault_type, target, "input_guard_fault_rate")
                for target in FAULT_TARGETS
            ]
            for fault_type in FAULT_TYPES
        ],
        dtype=np.float32,
    )
    safety_matrix = np.asarray(
        [
            [
                mean_for(rows, fault_type, target, "execution_safety_intervention_ratio")
                for target in FAULT_TARGETS
            ]
            for fault_type in FAULT_TYPES
        ],
        dtype=np.float32,
    )
    recovery = [
        parse_float(row["recovery_steps"])
        for row in rows
        if row["evaluation_mode"] == "strict_nonfinite"
    ]
    recovery = [value for value in recovery if math.isfinite(value)]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("G1 + RH56DFTP tactile fault benchmark")

    image = axes[0, 0].imshow(pass_matrix, vmin=0.0, vmax=1.0, cmap="RdYlGn")
    axes[0, 0].set_title("Pass rate")
    axes[0, 0].set_xticks(range(len(FAULT_TARGETS)), FAULT_TARGETS)
    axes[0, 0].set_yticks(range(len(FAULT_TYPES)), FAULT_TYPES)
    for row_index, fault_type in enumerate(FAULT_TYPES):
        for col_index, target in enumerate(FAULT_TARGETS):
            value = pass_matrix[row_index, col_index]
            label = "n/a" if math.isnan(float(value)) else f"{value:.2f}"
            axes[0, 0].text(col_index, row_index, label, ha="center", va="center")
    fig.colorbar(image, ax=axes[0, 0], fraction=0.046, pad=0.04)

    width = 0.35
    x = np.arange(len(FAULT_TYPES))
    guard_by_type = nanmean_rows(guard_matrix)
    safety_by_type = nanmean_rows(safety_matrix)
    axes[0, 1].bar(x - width / 2, guard_by_type, width, label="input guard")
    axes[0, 1].bar(x + width / 2, safety_by_type, width, label="execution safety")
    axes[0, 1].set_title("Mean intervention ratio")
    axes[0, 1].set_xticks(x, FAULT_TYPES, rotation=30, ha="right")
    axes[0, 1].set_ylim(0.0, 1.05)
    axes[0, 1].legend(loc="upper right")
    axes[0, 1].grid(True, axis="y", alpha=0.3)

    axes[1, 0].imshow(guard_matrix, vmin=0.0, vmax=1.0, cmap="Blues")
    axes[1, 0].set_title("Input guard coverage")
    axes[1, 0].set_xticks(range(len(FAULT_TARGETS)), FAULT_TARGETS)
    axes[1, 0].set_yticks(range(len(FAULT_TYPES)), FAULT_TYPES)
    for row_index in range(len(FAULT_TYPES)):
        for col_index in range(len(FAULT_TARGETS)):
            value = guard_matrix[row_index, col_index]
            label = "n/a" if math.isnan(float(value)) else f"{value:.2f}"
            axes[1, 0].text(col_index, row_index, label, ha="center", va="center")

    if recovery:
        bins = range(0, int(max(recovery)) + 2)
        axes[1, 1].hist(recovery, bins=bins, color="#2ca02c", edgecolor="black")
    axes[1, 1].set_title("Strict-fault recovery steps")
    axes[1, 1].set_xlabel("steps after fault window")
    axes[1, 1].set_ylabel("case count")
    axes[1, 1].grid(True, axis="y", alpha=0.3)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    print(f"Saved fault benchmark visualization to {output}")


if __name__ == "__main__":
    main()
