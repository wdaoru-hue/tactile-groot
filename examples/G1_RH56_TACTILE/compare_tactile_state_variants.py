# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Compare per-finger tactile-state training variants and label chatter."""

from __future__ import annotations

import argparse
import csv
from dataclasses import fields
import json
import os
from pathlib import Path
from typing import Any, Sequence


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib.pyplot as plt
import numpy as np
from tactile_state_analysis import FINGER_NAMES
from tactile_state_dataset import TactileStateDataset, TactileStateDatasetConfig


EXAMPLE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = EXAMPLE_DIR / "outputs" / "tactile_state_ablation_v1"
DEFAULT_VARIANTS = (
    ("baseline", EXAMPLE_DIR / "outputs" / "tactile_state_overfit_v1"),
    ("weighted_focal", DEFAULT_OUTPUT_DIR / "weighted_focal"),
    ("weighted_focal_hysteresis", DEFAULT_OUTPUT_DIR / "weighted_focal_hysteresis"),
)
RARE_FINGERS = ("ring", "little")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="Variant label and directory. Repeat for multiple variants.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--hand", choices=("left", "right"), default="right")
    return parser.parse_args(argv)


def parse_variant_spec(spec: str) -> tuple[str, Path]:
    """Parse one NAME=DIR CLI item."""
    name, separator, directory = spec.partition("=")
    if not separator or not name.strip() or not directory.strip():
        raise ValueError(f"Invalid variant {spec!r}; expected NAME=DIR")
    return name.strip(), Path(directory.strip()).expanduser()


def load_variant(name: str, directory: Path, *, hand: str) -> dict[str, Any]:
    """Load one analysis report and attach per-finger label transition counts."""
    analysis_path = directory / "per_finger_analysis.json"
    metrics_path = directory / "metrics.json"
    if not analysis_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(
            f"{directory} must contain per_finger_analysis.json and metrics.json"
        )
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    transition_counts = metrics.get("dataset", {}).get("label_transition_counts")
    if transition_counts is None:
        transition_counts = _rebuild_transition_counts(metrics)

    hand_index = 0 if hand == "left" else 1
    rows = []
    for finger_index, finger_name in enumerate(FINGER_NAMES):
        source = next(
            row
            for row in analysis["per_finger"]
            if row["side"] == hand and row["finger"] == finger_name
        )
        row = {
            "variant": name,
            "side": hand,
            "finger_index": finger_index,
            "finger": finger_name,
            "normal_force_mae_n": source["normal_force_mae_n"],
            "tangential_force_mae_n": source["tangential_force_mae_n"],
            "contact_precision": source["contact_precision"],
            "contact_recall": source["contact_recall"],
            "contact_f1": source["contact_f1"],
            "slip_precision": source["slip_precision"],
            "slip_recall": source["slip_recall"],
            "slip_f1": source["slip_f1"],
            "contact_positive_count": source["contact_positive_count"],
            "slip_positive_count": source["slip_positive_count"],
            "contact_transition_count": transition_counts["contact"][hand_index][finger_index],
            "slip_transition_count": transition_counts["slip"][hand_index][finger_index],
        }
        rows.append(row)
    return {
        "name": name,
        "directory": str(directory.resolve()),
        "dataset_config": metrics.get("dataset_config", {}),
        "training_config": metrics.get("training_config", {}),
        "loss_weights": metrics.get("loss_weights", {}),
        "overall_metrics": analysis.get("overall_metrics", {}),
        "per_finger": rows,
    }


def _rebuild_transition_counts(metrics: dict[str, Any]) -> dict[str, list[list[int]]]:
    trajectory_paths = metrics.get("dataset", {}).get("trajectory_paths", [])
    if not trajectory_paths:
        raise KeyError("metrics.json does not contain trajectory paths")
    valid_names = {field.name for field in fields(TactileStateDatasetConfig)}
    config_values = {
        key: value for key, value in metrics.get("dataset_config", {}).items() if key in valid_names
    }
    dataset = TactileStateDataset(trajectory_paths, TactileStateDatasetConfig(**config_values))
    return {name: counts.tolist() for name, counts in dataset.label_transition_counts().items()}


def flatten_variant_rows(variants: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for variant in variants for row in variant["per_finger"]]


def save_comparison_csv(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_comparison_plot(path: Path, variants: Sequence[dict[str, Any]]) -> Path:
    """Plot classification quality and transition chatter for all variants."""
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [variant["name"] for variant in variants]
    colors = ("#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2")
    x = np.arange(len(labels), dtype=np.float64)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), constrained_layout=True)
    _plot_finger_f1(axes[0, 0], variants, labels, x, "contact_f1", "Contact F1", colors)
    _plot_finger_f1(axes[0, 1], variants, labels, x, "slip_f1", "Slip F1", colors)

    rare_rows = {
        (variant["name"], finger): next(
            row for row in variant["per_finger"] if row["finger"] == finger
        )
        for variant in variants
        for finger in RARE_FINGERS
    }
    width = 0.18
    metrics = (
        ("ring precision", "ring", "contact_precision", "#4C78A8"),
        ("ring recall", "ring", "contact_recall", "#72B7B2"),
        ("little precision", "little", "contact_precision", "#F58518"),
        ("little recall", "little", "contact_recall", "#ECA82C"),
    )
    for offset, (legend, finger, metric, color) in enumerate(metrics):
        values = [_finite_or_zero(rare_rows[(label, finger)][metric]) for label in labels]
        axes[1, 0].bar(x + (offset - 1.5) * width, values, width, label=legend, color=color)
    _style_axis(axes[1, 0], labels, "Rare-finger contact precision / recall", ylim=(0, 1.05))
    axes[1, 0].legend(frameon=False, ncols=2, fontsize=8)

    transition_metrics = (
        ("ring contact", "ring", "contact_transition_count", "#4C78A8"),
        ("ring slip", "ring", "slip_transition_count", "#72B7B2"),
        ("little contact", "little", "contact_transition_count", "#F58518"),
        ("little slip", "little", "slip_transition_count", "#ECA82C"),
    )
    for offset, (legend, finger, metric, color) in enumerate(transition_metrics):
        values = [rare_rows[(label, finger)][metric] for label in labels]
        axes[1, 1].bar(x + (offset - 1.5) * width, values, width, label=legend, color=color)
    _style_axis(axes[1, 1], labels, "Label transitions (lower means less chatter)")
    axes[1, 1].legend(frameon=False, ncols=2, fontsize=8)

    fig.suptitle("Tactile-state estimator ablation", fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _plot_finger_f1(
    axis,
    variants: Sequence[dict[str, Any]],
    labels: list[str],
    x: np.ndarray,
    metric: str,
    title: str,
    colors: Sequence[str],
) -> None:
    width = 0.15
    for finger_index, finger in enumerate(FINGER_NAMES):
        values = [
            _finite_or_zero(
                next(row for row in variant["per_finger"] if row["finger"] == finger)[metric]
            )
            for variant in variants
        ]
        axis.bar(
            x + (finger_index - 2) * width,
            values,
            width,
            label=finger,
            color=colors[finger_index],
        )
    _style_axis(axis, labels, title, ylim=(0, 1.05))
    axis.legend(frameon=False, ncols=5, fontsize=8)


def _style_axis(axis, labels: list[str], title: str, *, ylim=None) -> None:
    axis.set_title(title, fontsize=11, fontweight="bold")
    axis.set_xticks(np.arange(len(labels)), labels, rotation=12, ha="right")
    axis.grid(axis="y", alpha=0.22, linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)
    if ylim is not None:
        axis.set_ylim(*ylim)


def _finite_or_zero(value: float | None) -> float:
    if value is None or not np.isfinite(value):
        return 0.0
    return float(value)


def run_comparison(args: argparse.Namespace) -> dict[str, Path]:
    specs = [parse_variant_spec(spec) for spec in args.variant] or list(DEFAULT_VARIANTS)
    variants = [load_variant(name, directory, hand=args.hand) for name, directory in specs]
    rows = flatten_variant_rows(variants)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "csv": save_comparison_csv(args.output_dir / "tactile_state_ablation.csv", rows),
        "plot": save_comparison_plot(args.output_dir / "tactile_state_ablation.png", variants),
    }
    report_path = args.output_dir / "tactile_state_ablation.json"
    report_path.write_text(json.dumps({"variants": variants}, indent=2), encoding="utf-8")
    outputs["report"] = report_path
    return outputs


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    outputs = run_comparison(args)
    for name, path in outputs.items():
        print(f"Saved {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
