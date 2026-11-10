# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a frozen tactile-state checkpoint on all ten test-set finger views."""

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
from tactile_state_dataset import HAND_ORDER, TactileStateDataset, TactileStateDatasetConfig
from tactile_state_estimator import (
    TactileStateEstimator,
    TactileStateEstimatorConfig,
    TactileStateLossWeights,
)
import torch
from train_tactile_state_multitrajectory import binary_metrics_at_threshold
from train_tactile_state_overfit import evaluate_model


EXAMPLE_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = EXAMPLE_DIR / "outputs" / "tactile_state_multitrajectory_v1"
DEFAULT_INPUT = DEFAULT_ROOT / "data" / "test"
DEFAULT_CHECKPOINT = DEFAULT_ROOT / "training_all_fingers" / "tactile_state_estimator_calibrated.pt"
DEFAULT_OUTPUT_DIR = DEFAULT_ROOT / "test_all_fingers"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--minimum-positive-episodes", type=int, default=2)
    parser.add_argument("--minimum-state-f1", type=float, default=0.7)
    parser.add_argument("--no-hand-swap-view", action="store_false", dest="hand_swap_view")
    parser.set_defaults(hand_swap_view=True)
    return parser.parse_args(argv)


def calculate_all_finger_metrics(
    arrays: dict[str, np.ndarray],
    thresholds: dict[str, list[list[float]]],
    *,
    episode_count: int,
    minimum_positive_episodes: int,
    minimum_state_f1: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return aggregate and per-episode metrics without tuning on test labels."""
    aggregate_rows = []
    episode_rows = []
    episode_index = arrays["episode_index"].astype(np.int64)
    for hand_index, side in enumerate(HAND_ORDER):
        for finger_index, finger in enumerate(FINGER_NAMES):
            normal_error = np.abs(
                arrays["normal_force_prediction"][:, hand_index, finger_index]
                - arrays["normal_force_target"][:, hand_index, finger_index]
            )
            tangential_error = np.abs(
                arrays["tangential_force_prediction"][:, hand_index, finger_index]
                - arrays["tangential_force_target"][:, hand_index, finger_index]
            )
            row = {
                "side": side,
                "finger_index": finger_index,
                "finger": finger,
                "sample_count": int(len(episode_index)),
                "normal_force_mae_n": float(np.mean(normal_error)),
                "tangential_force_mae_n": float(np.mean(tangential_error)),
                "evidence": (
                    "native-right-physics" if side == "right" else "right-physics-hand-swap-view"
                ),
            }
            for state in ("contact", "slip"):
                probability = arrays[f"{state}_probability"][:, hand_index, finger_index]
                target = arrays[f"{state}_target"][:, hand_index, finger_index]
                threshold = float(thresholds[state][hand_index][finger_index])
                metrics = binary_metrics_at_threshold(probability, target, threshold)
                positive_episode_count = sum(
                    bool(np.any(target[episode_index == current_episode] >= 0.5))
                    for current_episode in range(episode_count)
                )
                row.update(
                    {
                        f"{state}_threshold": threshold,
                        f"{state}_positive_count": metrics["positive_count"],
                        f"{state}_negative_count": metrics["negative_count"],
                        f"{state}_positive_episode_count": positive_episode_count,
                        f"{state}_precision": metrics["precision"],
                        f"{state}_recall": metrics["recall"],
                        f"{state}_f1": metrics["f1"],
                    }
                )
            row["coverage_passed"] = bool(
                row["contact_positive_episode_count"] >= minimum_positive_episodes
                and row["slip_positive_episode_count"] >= minimum_positive_episodes
                and row["contact_positive_count"] > 0
                and row["contact_negative_count"] > 0
                and row["slip_positive_count"] > 0
                and row["slip_negative_count"] > 0
            )
            row["state_quality_passed"] = bool(
                row["contact_f1"] >= minimum_state_f1 and row["slip_f1"] >= minimum_state_f1
            )
            row["passed"] = bool(row["coverage_passed"] and row["state_quality_passed"])
            aggregate_rows.append(row)

            for current_episode in range(episode_count):
                selected = episode_index == current_episode
                episode_row = {
                    "episode_index": current_episode,
                    "side": side,
                    "finger_index": finger_index,
                    "finger": finger,
                    "sample_count": int(np.sum(selected)),
                }
                for state in ("contact", "slip"):
                    metrics = binary_metrics_at_threshold(
                        arrays[f"{state}_probability"][selected, hand_index, finger_index],
                        arrays[f"{state}_target"][selected, hand_index, finger_index],
                        float(thresholds[state][hand_index][finger_index]),
                    )
                    episode_row.update(
                        {
                            f"{state}_positive_count": metrics["positive_count"],
                            f"{state}_precision": metrics["precision"],
                            f"{state}_recall": metrics["recall"],
                            f"{state}_f1": metrics["f1"],
                        }
                    )
                episode_rows.append(episode_row)
    return aggregate_rows, episode_rows


def run_all_finger_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    if args.batch_size <= 0 or args.torch_threads <= 0:
        raise ValueError("batch_size and torch_threads must be positive")
    if args.minimum_positive_episodes <= 0:
        raise ValueError("minimum_positive_episodes must be positive")
    if not 0 <= args.minimum_state_f1 <= 1:
        raise ValueError("minimum_state_f1 must be in [0, 1]")
    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    dataset_config = _load_dataset_config(
        checkpoint.get("dataset_config", {}),
        hand_swap_augmentation=args.hand_swap_view,
    )
    dataset = TactileStateDataset(args.input, dataset_config)
    model = TactileStateEstimator(TactileStateEstimatorConfig(**checkpoint["model_config"])).to(
        device
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    loss_weights = TactileStateLossWeights(**checkpoint["loss_weights"])
    evaluation = evaluate_model(
        model,
        dataset,
        device=device,
        batch_size=args.batch_size,
        loss_weights=loss_weights,
        retain_predictions=True,
    )
    aggregate_rows, episode_rows = calculate_all_finger_metrics(
        evaluation["predictions"],
        checkpoint["decision_thresholds"],
        episode_count=len(dataset.episodes),
        minimum_positive_episodes=args.minimum_positive_episodes,
        minimum_state_f1=args.minimum_state_f1,
    )
    for row in episode_rows:
        row["episode"] = dataset.episodes[row["episode_index"]].path.stem

    args.output_dir.mkdir(parents=True, exist_ok=True)
    aggregate_path = save_rows_csv(args.output_dir / "all_finger_metrics.csv", aggregate_rows)
    episode_path = save_rows_csv(args.output_dir / "all_finger_episode_metrics.csv", episode_rows)
    plot_path = save_all_finger_plot(args.output_dir / "all_finger_evaluation.png", aggregate_rows)
    report = {
        "schema_version": 1,
        "checkpoint": str(args.checkpoint.resolve()),
        "test_trajectory_paths": [str(episode.path) for episode in dataset.episodes],
        "hand_swap_view_enabled": args.hand_swap_view,
        "left_hand_evidence_limitation": (
            "Left-hand rows are episode-level hand-swapped views of right-hand MuJoCo physics; "
            "they validate shared-model routing, not physical left-hand asymmetry."
        ),
        "acceptance": {
            "minimum_positive_episodes": args.minimum_positive_episodes,
            "minimum_state_f1": args.minimum_state_f1,
            "passed_finger_count": sum(row["passed"] for row in aggregate_rows),
            "total_finger_count": len(aggregate_rows),
            "all_passed": all(row["passed"] for row in aggregate_rows),
        },
        "overall_metrics_at_checkpoint_thresholds": aggregate_rows,
        "per_episode_metrics": episode_rows,
        "artifacts": {
            "aggregate_csv": str(aggregate_path),
            "episode_csv": str(episode_path),
            "plot": str(plot_path),
        },
    }
    report_path = args.output_dir / "all_finger_evaluation.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["artifacts"]["report"] = str(report_path)
    _print_summary(aggregate_rows)
    return report


def _load_dataset_config(
    values: dict[str, Any], *, hand_swap_augmentation: bool
) -> TactileStateDatasetConfig:
    valid_names = {field.name for field in fields(TactileStateDatasetConfig)}
    filtered = {key: value for key, value in values.items() if key in valid_names}
    filtered["hand_swap_augmentation"] = hand_swap_augmentation
    return TactileStateDatasetConfig(**filtered)


def save_rows_csv(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    if not rows:
        raise ValueError("cannot save an empty metric table")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_all_finger_plot(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    """Save hand-by-finger F1 and coverage heatmaps."""
    lookup = {(row["side"], row["finger"]): row for row in rows}
    figure, axes = plt.subplots(2, 2, figsize=(13, 6.8), constrained_layout=True)
    specs = (
        ("contact_f1", "Contact F1", 0.0, 1.0),
        ("slip_f1", "Slip F1", 0.0, 1.0),
        ("contact_positive_episode_count", "Contact-positive episodes", 0.0, None),
        ("slip_positive_episode_count", "Slip-positive episodes", 0.0, None),
    )
    for axis, (key, title, lower, upper) in zip(axes.flat, specs, strict=True):
        values = np.asarray(
            [[lookup[(side, finger)][key] for finger in FINGER_NAMES] for side in HAND_ORDER],
            dtype=np.float64,
        )
        maximum = upper if upper is not None else max(float(np.max(values)), 1.0)
        image = axis.imshow(values, vmin=lower, vmax=maximum, cmap="viridis", aspect="auto")
        axis.set_xticks(np.arange(len(FINGER_NAMES)), FINGER_NAMES)
        axis.set_yticks(np.arange(len(HAND_ORDER)), HAND_ORDER)
        axis.set_title(title, fontweight="bold")
        for hand_index in range(len(HAND_ORDER)):
            for finger_index in range(len(FINGER_NAMES)):
                value = values[hand_index, finger_index]
                label = f"{value:.2f}" if "f1" in key else f"{int(value)}"
                axis.text(
                    finger_index,
                    hand_index,
                    label,
                    ha="center",
                    va="center",
                    color="white" if value < maximum * 0.65 else "black",
                    fontsize=9,
                )
        figure.colorbar(image, ax=axis, fraction=0.04, pad=0.02)
    figure.suptitle("Frozen-checkpoint all-finger test evaluation", fontsize=14, fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def _print_summary(rows: Sequence[dict[str, Any]]) -> None:
    print("side   finger   contact F1   slip F1   Fn MAE   Ft MAE   pass")
    for row in rows:
        print(
            f"{row['side']:<6} {row['finger']:<7} "
            f"{row['contact_f1']:>10.4f} {row['slip_f1']:>9.4f} "
            f"{row['normal_force_mae_n']:>8.4f} {row['tangential_force_mae_n']:>8.4f} "
            f"{row['passed']}"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_all_finger_evaluation(args)
    print(json.dumps(report["artifacts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
