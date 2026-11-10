# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Train on multiple tactile episodes and calibrate held-out per-finger thresholds."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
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
from train_tactile_state_overfit import (
    OverfitTrainingConfig,
    evaluate_model,
    save_training_history,
    train_full_trajectory,
    verify_checkpoint_reload,
)


EXAMPLE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = EXAMPLE_DIR / "outputs" / "tactile_state_multitrajectory_v1" / "data"
DEFAULT_OUTPUT_DIR = EXAMPLE_DIR / "outputs" / "tactile_state_multitrajectory_v1" / "training"


@dataclass(frozen=True)
class MultiTrajectoryTrainingConfig:
    seed: int = 21
    device: str = "cpu"
    batch_size: int = 128
    epochs: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    gradient_clip_norm: float = 5.0
    log_every: int = 2
    rare_finger_positive_boost: float = 1.0
    rare_finger_transition_boost: float = 3.0
    transition_lookback: int = 32
    sampling_finger_indices: tuple[int, ...] = (3, 4)
    ring_weight_candidates: tuple[float, ...] = (1.0, 1.75, 2.5)
    index_positive_weight: float = 1.0
    middle_positive_weight: float = 1.0
    little_positive_weight: float = 1.5
    focal_gamma: float = 1.5
    threshold_min: float = 0.1
    threshold_max: float = 0.9
    threshold_steps: int = 81
    minimum_threshold_f1_gain: float = 0.005
    minimum_calibrated_f1: float = 0.7
    ring_selection_multiplier: float = 2.0

    def validate(self) -> None:
        positive = (
            self.batch_size,
            self.epochs,
            self.learning_rate,
            self.gradient_clip_norm,
            self.log_every,
            self.transition_lookback,
            self.index_positive_weight,
            self.middle_positive_weight,
            self.little_positive_weight,
            self.threshold_steps,
            self.ring_selection_multiplier,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("multi-trajectory training values must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if self.rare_finger_positive_boost < 0 or self.rare_finger_transition_boost < 0:
            raise ValueError("sampling boosts must be non-negative")
        if not self.sampling_finger_indices or any(
            index < 0 or index >= len(FINGER_NAMES) for index in self.sampling_finger_indices
        ):
            raise ValueError("sampling_finger_indices must contain values in [0, 4]")
        if not self.ring_weight_candidates or any(
            weight <= 0 for weight in self.ring_weight_candidates
        ):
            raise ValueError("ring weight candidates must be positive")
        if self.focal_gamma < 0:
            raise ValueError("focal_gamma must be non-negative")
        if not 0 < self.threshold_min < self.threshold_max < 1:
            raise ValueError("threshold bounds must satisfy 0 < min < max < 1")
        if self.threshold_steps < 2:
            raise ValueError("threshold_steps must be at least 2")
        if self.minimum_threshold_f1_gain < 0:
            raise ValueError("minimum_threshold_f1_gain must be non-negative")
        if not 0 <= self.minimum_calibrated_f1 <= 1:
            raise ValueError("minimum_calibrated_f1 must be in [0, 1]")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-input",
        type=Path,
        nargs="+",
        default=[DEFAULT_DATA_DIR / "train"],
        help="One or more disjoint training trajectory files or directories.",
    )
    parser.add_argument(
        "--val-input",
        type=Path,
        nargs="+",
        default=[DEFAULT_DATA_DIR / "val"],
        help="One or more disjoint validation trajectory files or directories.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--evaluate-checkpoint",
        type=Path,
        default=None,
        help="Skip training and emit per-episode validation metrics for this checkpoint.",
    )
    parser.add_argument(
        "--initial-checkpoint",
        type=Path,
        default=None,
        help="Initialize model weights from a compatible checkpoint before training.",
    )
    parser.add_argument("--history-length", type=int, default=64)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--hand-swap-augmentation", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-clip-norm", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=2)
    parser.add_argument("--ring-weight-candidates", type=float, nargs="+", default=(1.0, 1.75, 2.5))
    parser.add_argument("--index-positive-weight", type=float, default=1.0)
    parser.add_argument("--middle-positive-weight", type=float, default=1.0)
    parser.add_argument("--little-positive-weight", type=float, default=1.5)
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    parser.add_argument("--rare-finger-positive-boost", type=float, default=1.0)
    parser.add_argument("--rare-finger-transition-boost", type=float, default=3.0)
    parser.add_argument("--transition-lookback", type=int, default=32)
    parser.add_argument("--sampling-finger-indices", type=int, nargs="+", default=(3, 4))
    parser.add_argument("--threshold-min", type=float, default=0.1)
    parser.add_argument("--threshold-max", type=float, default=0.9)
    parser.add_argument("--threshold-steps", type=int, default=81)
    parser.add_argument("--minimum-threshold-f1-gain", type=float, default=0.005)
    parser.add_argument("--minimum-calibrated-f1", type=float, default=0.7)
    parser.add_argument("--ring-selection-multiplier", type=float, default=2.0)
    parser.add_argument("--contact-release-force-threshold", type=float, default=0.03)
    parser.add_argument("--contact-onset-frames", type=int, default=2)
    parser.add_argument("--contact-release-frames", type=int, default=5)
    parser.add_argument("--slip-release-speed-threshold", type=float, default=0.003)
    parser.add_argument("--slip-speed-threshold", type=float, default=0.005)
    parser.add_argument("--slip-onset-frames", type=int, default=2)
    parser.add_argument("--slip-release-frames", type=int, default=5)
    return parser.parse_args(argv)


def binary_metrics_at_threshold(
    probability: np.ndarray,
    target: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    """Calculate confusion metrics at one explicit deployment threshold."""
    prediction = np.asarray(probability) >= threshold
    truth = np.asarray(target) >= 0.5
    true_positive = int(np.sum(prediction & truth))
    false_positive = int(np.sum(prediction & ~truth))
    false_negative = int(np.sum(~prediction & truth))
    true_negative = int(np.sum(~prediction & ~truth))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, np.finfo(np.float64).eps)
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "positive_count": int(np.sum(truth)),
        "negative_count": int(np.sum(~truth)),
    }


def calibrate_binary_threshold(
    probability: np.ndarray,
    target: np.ndarray,
    thresholds: Sequence[float],
    *,
    minimum_f1_gain: float = 0.0,
    minimum_calibrated_f1: float = 0.0,
) -> tuple[dict[str, Any], list[dict[str, float | int]]]:
    """Select validation F1 threshold with a deterministic 0.5-proximity tie break."""
    if minimum_f1_gain < 0:
        raise ValueError("minimum_f1_gain must be non-negative")
    if not 0 <= minimum_calibrated_f1 <= 1:
        raise ValueError("minimum_calibrated_f1 must be in [0, 1]")
    truth = np.asarray(target) >= 0.5
    raw = binary_metrics_at_threshold(probability, target, 0.5)
    if not np.any(truth) or np.all(truth):
        return {
            "supported": False,
            "calibrated": False,
            "reason": "requires both positive and negative validation labels",
            "raw": raw,
            "best": raw,
        }, []
    curve = [binary_metrics_at_threshold(probability, target, value) for value in thresholds]
    best = max(
        curve,
        key=lambda row: (
            row["f1"],
            row["precision"],
            -abs(row["threshold"] - 0.5),
        ),
    )
    f1_gain = best["f1"] - raw["f1"]
    if best["f1"] < minimum_calibrated_f1:
        return {
            "supported": True,
            "calibrated": False,
            "reason": (f"best F1 {best['f1']:.6f} is below required {minimum_calibrated_f1:.6f}"),
            "raw": raw,
            "best": raw,
            "grid_best": best,
        }, curve
    if f1_gain < minimum_f1_gain:
        return {
            "supported": True,
            "calibrated": False,
            "reason": f"best F1 gain {f1_gain:.6f} is below {minimum_f1_gain:.6f}",
            "raw": raw,
            "best": raw,
            "grid_best": best,
        }, curve
    return {
        "supported": True,
        "calibrated": not np.isclose(best["threshold"], 0.5),
        "reason": None,
        "raw": raw,
        "best": best,
        "grid_best": best,
    }, curve


def calibrate_per_finger_thresholds(
    predictions: dict[str, np.ndarray],
    thresholds: Sequence[float],
    *,
    minimum_f1_gain: float = 0.0,
    minimum_calibrated_f1: float = 0.0,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, float | int]]]]:
    """Calibrate contact and slip independently for every hand and finger."""
    rows = []
    curves = {}
    for state in ("contact", "slip"):
        probability = predictions[f"{state}_probability"]
        target = predictions[f"{state}_target"]
        for hand_index, side in enumerate(HAND_ORDER):
            for finger_index, finger in enumerate(FINGER_NAMES):
                calibration, curve = calibrate_binary_threshold(
                    probability[:, hand_index, finger_index],
                    target[:, hand_index, finger_index],
                    thresholds,
                    minimum_f1_gain=minimum_f1_gain,
                    minimum_calibrated_f1=minimum_calibrated_f1,
                )
                row = {
                    "state": state,
                    "side": side,
                    "finger_index": finger_index,
                    "finger": finger,
                    "supported": calibration["supported"],
                    "calibrated": calibration["calibrated"],
                    "reason": calibration["reason"],
                    "raw_threshold": calibration["raw"]["threshold"],
                    "raw_precision": calibration["raw"]["precision"],
                    "raw_recall": calibration["raw"]["recall"],
                    "raw_f1": calibration["raw"]["f1"],
                    "threshold": calibration["best"]["threshold"],
                    "precision": calibration["best"]["precision"],
                    "recall": calibration["best"]["recall"],
                    "f1": calibration["best"]["f1"],
                    "grid_best_threshold": calibration.get("grid_best", calibration["best"])[
                        "threshold"
                    ],
                    "grid_best_precision": calibration.get("grid_best", calibration["best"])[
                        "precision"
                    ],
                    "grid_best_recall": calibration.get("grid_best", calibration["best"])["recall"],
                    "grid_best_f1": calibration.get("grid_best", calibration["best"])["f1"],
                    "positive_count": calibration["best"]["positive_count"],
                    "negative_count": calibration["best"]["negative_count"],
                }
                rows.append(row)
                curves[f"{state}:{side}:{finger}"] = curve
    return rows, curves


def threshold_matrices(rows: Sequence[dict[str, Any]]) -> dict[str, list[list[float]]]:
    """Convert calibration rows to contact/slip matrices in estimator hand order."""
    output = {
        state: np.full((len(HAND_ORDER), len(FINGER_NAMES)), 0.5, dtype=np.float64)
        for state in ("contact", "slip")
    }
    for row in rows:
        hand_index = HAND_ORDER.index(row["side"])
        output[row["state"]][hand_index, row["finger_index"]] = row["threshold"]
    return {state: values.tolist() for state, values in output.items()}


def validation_selection_score(
    rows: Sequence[dict[str, Any]],
    *,
    ring_multiplier: float,
) -> float:
    """Weight ring-finger validation F1 more strongly without dropping other fingers."""
    weighted_sum = 0.0
    weight_sum = 0.0
    for row in rows:
        if row["side"] != "right" or not row.get("supported", row["calibrated"]):
            continue
        weight = ring_multiplier if row["finger"] == "ring" else 1.0
        weighted_sum += weight * row["f1"]
        weight_sum += weight
    if weight_sum == 0:
        raise ValueError("validation set has no calibratable right-hand labels")
    return weighted_sum / weight_sum


def run_multitrajectory_training(
    train_dataset: TactileStateDataset,
    val_dataset: TactileStateDataset,
    model_config: TactileStateEstimatorConfig,
    config: MultiTrajectoryTrainingConfig,
    output_dir: Path,
    *,
    initial_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Train all ring-weight candidates and select using held-out validation episodes."""
    config.validate()
    _validate_episode_split(train_dataset, val_dataset)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(config.device)
    threshold_grid = np.linspace(
        config.threshold_min,
        config.threshold_max,
        config.threshold_steps,
        dtype=np.float64,
    )
    candidate_reports = []
    best_checkpoint = None
    best_score = -np.inf
    initial_state_dict = None
    if initial_checkpoint is not None:
        initial = torch.load(initial_checkpoint, map_location=device, weights_only=False)
        if initial.get("model_config") != asdict(model_config):
            raise ValueError("initial checkpoint model_config does not match requested model")
        initial_state_dict = initial["model_state_dict"]

    for ring_weight in config.ring_weight_candidates:
        candidate_name = f"ring_weight_{ring_weight:.2f}".replace(".", "p")
        candidate_dir = output_dir / "candidates" / candidate_name
        candidate_dir.mkdir(parents=True, exist_ok=True)
        _set_seed(config.seed)
        model = TactileStateEstimator(model_config).to(device)
        if initial_state_dict is not None:
            model.load_state_dict(initial_state_dict)
        loss_weights = _loss_weights(config, ring_weight)
        training_config = _overfit_training_config(config)
        print(
            f"Candidate ring_weight={ring_weight:.2f}: "
            f"train={len(train_dataset)}, val={len(val_dataset)} windows"
        )
        history = train_full_trajectory(
            model,
            train_dataset,
            training_config,
            loss_weights,
            device=device,
        )
        train_evaluation = evaluate_model(
            model,
            train_dataset,
            device=device,
            batch_size=config.batch_size,
            loss_weights=loss_weights,
        )
        val_evaluation = evaluate_model(
            model,
            val_dataset,
            device=device,
            batch_size=config.batch_size,
            loss_weights=loss_weights,
            retain_predictions=True,
        )
        calibration_rows, curves = calibrate_per_finger_thresholds(
            val_evaluation["predictions"],
            threshold_grid,
            minimum_f1_gain=config.minimum_threshold_f1_gain,
            minimum_calibrated_f1=config.minimum_calibrated_f1,
        )
        score = validation_selection_score(
            calibration_rows,
            ring_multiplier=config.ring_selection_multiplier,
        )
        checkpoint = {
            "schema_version": 2,
            "model_config": asdict(model_config),
            "dataset_config": asdict(train_dataset.config),
            "training_config": asdict(config),
            "loss_weights": asdict(loss_weights),
            "ring_positive_weight": ring_weight,
            "model_state_dict": model.state_dict(),
            "decision_thresholds": threshold_matrices(calibration_rows),
            "validation_selection_score": score,
            "initial_checkpoint": (
                str(initial_checkpoint.resolve()) if initial_checkpoint is not None else None
            ),
            "train_trajectory_paths": [str(episode.path) for episode in train_dataset.episodes],
            "val_trajectory_paths": [str(episode.path) for episode in val_dataset.episodes],
        }
        checkpoint_path = candidate_dir / "tactile_state_estimator.pt"
        torch.save(checkpoint, checkpoint_path)
        reload_error = verify_checkpoint_reload(
            checkpoint_path,
            model,
            val_dataset,
            device=device,
        )
        save_training_history(candidate_dir / "training_history.csv", history)
        summary = _candidate_summary(
            ring_weight,
            score,
            train_evaluation["metrics"],
            val_evaluation["metrics"],
            calibration_rows,
        )
        summary.update(
            {
                "name": candidate_name,
                "checkpoint": str(checkpoint_path.resolve()),
                "checkpoint_reload_max_abs_error": reload_error,
                "threshold_rows": calibration_rows,
                "ring_threshold_curves": {
                    key: value for key, value in curves.items() if key.endswith(":right:ring")
                },
            }
        )
        candidate_reports.append(summary)
        print(
            f"Validation score={score:.4f}, ring contact/slip F1="
            f"{summary['ring_contact_f1']:.4f}/{summary['ring_slip_f1']:.4f}"
        )
        if score > best_score:
            best_score = score
            best_checkpoint = checkpoint

    assert best_checkpoint is not None
    best_ring_weight = float(best_checkpoint["ring_positive_weight"])
    best_report = next(
        report for report in candidate_reports if report["ring_positive_weight"] == best_ring_weight
    )
    best_checkpoint["candidate_summaries"] = [
        _without_large_calibration_fields(report) for report in candidate_reports
    ]
    best_checkpoint_path = output_dir / "tactile_state_estimator_best.pt"
    torch.save(best_checkpoint, best_checkpoint_path)

    flat_threshold_rows = []
    for candidate in candidate_reports:
        flat_threshold_rows.extend(
            {"candidate": candidate["name"], **row} for row in candidate["threshold_rows"]
        )
    save_csv(
        output_dir / "candidate_metrics.csv",
        [_without_large_calibration_fields(report) for report in candidate_reports],
    )
    save_csv(output_dir / "threshold_calibration.csv", flat_threshold_rows)
    save_calibration_plot(output_dir / "multitrajectory_calibration.png", candidate_reports)

    report = {
        "schema_version": 1,
        "model_config": asdict(model_config),
        "dataset_config": asdict(train_dataset.config),
        "training_config": asdict(config),
        "dataset": {
            "train_episode_count": len(train_dataset.episodes),
            "val_episode_count": len(val_dataset.episodes),
            "train_window_count": len(train_dataset),
            "val_window_count": len(val_dataset),
            "train_trajectory_paths": [str(episode.path) for episode in train_dataset.episodes],
            "val_trajectory_paths": [str(episode.path) for episode in val_dataset.episodes],
        },
        "initial_checkpoint": (
            str(initial_checkpoint.resolve()) if initial_checkpoint is not None else None
        ),
        "selection": {
            "best_ring_positive_weight": best_ring_weight,
            "best_validation_score": best_score,
            "best_decision_thresholds": best_checkpoint["decision_thresholds"],
            "checkpoint": str(best_checkpoint_path.resolve()),
        },
        "candidates": candidate_reports,
    }
    report_path = output_dir / "multitrajectory_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["artifacts"] = {
        "checkpoint": str(best_checkpoint_path),
        "report": str(report_path),
        "candidate_metrics": str(output_dir / "candidate_metrics.csv"),
        "thresholds": str(output_dir / "threshold_calibration.csv"),
        "plot": str(output_dir / "multitrajectory_calibration.png"),
    }
    report["best_candidate"] = best_report
    return report


def _candidate_summary(
    ring_weight: float,
    score: float,
    train_metrics: dict[str, float],
    val_metrics: dict[str, float],
    calibration_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    ring_contact = _calibration_row(calibration_rows, "contact", "right", "ring")
    ring_slip = _calibration_row(calibration_rows, "slip", "right", "ring")
    little_contact = _calibration_row(calibration_rows, "contact", "right", "little")
    little_slip = _calibration_row(calibration_rows, "slip", "right", "little")
    return {
        "ring_positive_weight": float(ring_weight),
        "validation_score": float(score),
        "train_right_contact_f1_at_0p5": train_metrics["right_contact_f1"],
        "train_right_slip_f1_at_0p5": train_metrics["right_slip_f1"],
        "val_right_contact_f1_at_0p5": val_metrics["right_contact_f1"],
        "val_right_slip_f1_at_0p5": val_metrics["right_slip_f1"],
        "val_right_normal_force_normalized_mae": val_metrics["right_normal_force_normalized_mae"],
        "val_right_tangential_force_normalized_mae": val_metrics[
            "right_tangential_force_normalized_mae"
        ],
        "ring_contact_threshold": ring_contact["threshold"],
        "ring_contact_raw_f1": ring_contact["raw_f1"],
        "ring_contact_f1": ring_contact["f1"],
        "ring_slip_threshold": ring_slip["threshold"],
        "ring_slip_raw_f1": ring_slip["raw_f1"],
        "ring_slip_f1": ring_slip["f1"],
        "little_contact_threshold": little_contact["threshold"],
        "little_contact_f1": little_contact["f1"],
        "little_slip_threshold": little_slip["threshold"],
        "little_slip_f1": little_slip["f1"],
    }


def _calibration_row(
    rows: Sequence[dict[str, Any]], state: str, side: str, finger: str
) -> dict[str, Any]:
    return next(
        row
        for row in rows
        if row["state"] == state and row["side"] == side and row["finger"] == finger
    )


def _without_large_calibration_fields(report: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in report.items()
        if key not in ("threshold_rows", "ring_threshold_curves")
    }


def _loss_weights(
    config: MultiTrajectoryTrainingConfig, ring_weight: float
) -> TactileStateLossWeights:
    positive_weights = (
        1.0,
        config.index_positive_weight,
        config.middle_positive_weight,
        ring_weight,
        config.little_positive_weight,
    )
    return TactileStateLossWeights(
        contact_positive_weights=positive_weights,
        slip_positive_weights=positive_weights,
        focal_gamma=config.focal_gamma,
    )


def _overfit_training_config(
    config: MultiTrajectoryTrainingConfig,
) -> OverfitTrainingConfig:
    return OverfitTrainingConfig(
        seed=config.seed,
        device=config.device,
        batch_size=config.batch_size,
        epochs=config.epochs,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        gradient_clip_norm=config.gradient_clip_norm,
        probe_window_count=1,
        probe_steps=1,
        log_every=config.log_every,
        rare_finger_positive_boost=config.rare_finger_positive_boost,
        rare_finger_transition_boost=config.rare_finger_transition_boost,
        transition_lookback=config.transition_lookback,
        sampling_finger_indices=config.sampling_finger_indices,
    )


def _validate_episode_split(
    train_dataset: TactileStateDataset, val_dataset: TactileStateDataset
) -> None:
    train_paths = {episode.path.resolve() for episode in train_dataset.episodes}
    val_paths = {episode.path.resolve() for episode in val_dataset.episodes}
    overlap = train_paths & val_paths
    if overlap:
        raise ValueError(
            f"train/validation episode overlap: {sorted(str(path) for path in overlap)}"
        )


def evaluate_checkpoint_by_episode(
    checkpoint_path: Path,
    dataset: TactileStateDataset,
    output_dir: Path,
    *,
    device: torch.device,
    batch_size: int,
    threshold_min: float,
    threshold_max: float,
    threshold_steps: int,
    minimum_threshold_f1_gain: float,
    minimum_calibrated_f1: float,
) -> dict[str, Any]:
    """Evaluate fixed calibrated thresholds separately on every held-out episode."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = TactileStateEstimator(TactileStateEstimatorConfig(**checkpoint["model_config"])).to(
        device
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    loss_weights = TactileStateLossWeights(**checkpoint["loss_weights"])
    evaluation = evaluate_model(
        model,
        dataset,
        device=device,
        batch_size=batch_size,
        loss_weights=loss_weights,
        retain_predictions=True,
    )
    arrays = evaluation["predictions"]
    threshold_grid = np.linspace(threshold_min, threshold_max, threshold_steps)
    calibration_rows, _ = calibrate_per_finger_thresholds(
        arrays,
        threshold_grid,
        minimum_f1_gain=minimum_threshold_f1_gain,
        minimum_calibrated_f1=minimum_calibrated_f1,
    )
    thresholds = threshold_matrices(calibration_rows)
    calibrated_checkpoint = dict(checkpoint)
    calibrated_checkpoint["decision_thresholds"] = thresholds
    calibrated_checkpoint["threshold_calibration"] = {
        "threshold_min": threshold_min,
        "threshold_max": threshold_max,
        "threshold_steps": threshold_steps,
        "minimum_f1_gain": minimum_threshold_f1_gain,
        "minimum_calibrated_f1": minimum_calibrated_f1,
        "rows": calibration_rows,
    }
    calibrated_checkpoint_path = output_dir / "tactile_state_estimator_calibrated.pt"
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(calibrated_checkpoint, calibrated_checkpoint_path)
    rows = []
    for episode_index, episode in enumerate(dataset.episodes):
        selected = arrays["episode_index"] == episode_index
        if not np.any(selected):
            continue
        for finger_index, finger in enumerate(FINGER_NAMES):
            normal_error = np.abs(
                arrays["normal_force_prediction"][selected, 1, finger_index]
                - arrays["normal_force_target"][selected, 1, finger_index]
            )
            tangential_error = np.abs(
                arrays["tangential_force_prediction"][selected, 1, finger_index]
                - arrays["tangential_force_target"][selected, 1, finger_index]
            )
            row = {
                "episode_index": episode_index,
                "episode": episode.path.stem,
                "finger_index": finger_index,
                "finger": finger,
                "window_count": int(np.sum(selected)),
                "normal_force_mae_n": float(np.mean(normal_error)),
                "tangential_force_mae_n": float(np.mean(tangential_error)),
            }
            for state in ("contact", "slip"):
                probability = arrays[f"{state}_probability"][selected, 1, finger_index]
                target = arrays[f"{state}_target"][selected, 1, finger_index]
                raw = binary_metrics_at_threshold(probability, target, 0.5)
                threshold = thresholds[state][1][finger_index]
                calibrated = binary_metrics_at_threshold(probability, target, threshold)
                row.update(
                    {
                        f"{state}_positive_count": calibrated["positive_count"],
                        f"{state}_threshold": threshold,
                        f"{state}_raw_f1": raw["f1"],
                        f"{state}_precision": calibrated["precision"],
                        f"{state}_recall": calibrated["recall"],
                        f"{state}_f1": calibrated["f1"],
                    }
                )
            rows.append(row)

    csv_path = save_csv(output_dir / "validation_episode_metrics.csv", rows)
    plot_path = save_episode_validation_plot(output_dir / "validation_episode_ring.png", rows)
    ring_rows = [row for row in rows if row["finger"] == "ring"]
    right_threshold_rows = [row for row in calibration_rows if row["side"] == "right"]
    failed_states = [
        {
            "finger": row["finger"],
            "state": row["state"],
            "f1": row["f1"],
            "grid_best_f1": row["grid_best_f1"],
        }
        for row in right_threshold_rows
        if row["f1"] < minimum_calibrated_f1
    ]
    report = {
        "checkpoint": str(checkpoint_path.resolve()),
        "calibrated_checkpoint": str(calibrated_checkpoint_path.resolve()),
        "threshold_calibration": calibration_rows,
        "overall_metrics_at_0p5": evaluation["metrics"],
        "validation_acceptance": {
            "minimum_state_f1": minimum_calibrated_f1,
            "passed_state_count": len(right_threshold_rows) - len(failed_states),
            "total_state_count": len(right_threshold_rows),
            "all_passed": not failed_states,
            "failed_states": failed_states,
        },
        "ring_all_episode_contact_f1_min": min(row["contact_f1"] for row in ring_rows),
        "ring_all_episode_slip_f1_min": min(row["slip_f1"] for row in ring_rows),
        "per_episode_per_finger": rows,
        "artifacts": {
            "checkpoint": str(calibrated_checkpoint_path),
            "csv": str(csv_path),
            "plot": str(plot_path),
        },
    }
    report_path = output_dir / "validation_episode_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["artifacts"]["report"] = str(report_path)
    return report


def save_csv(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    if not rows:
        raise ValueError("cannot save an empty CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_calibration_plot(path: Path, reports: Sequence[dict[str, Any]]) -> Path:
    """Plot held-out weight selection and best ring threshold curves."""
    weights = [report["ring_positive_weight"] for report in reports]
    figure, axes = plt.subplots(2, 2, figsize=(12.5, 8.0), constrained_layout=True)
    axes[0, 0].plot(weights, [report["validation_score"] for report in reports], "o-")
    axes[0, 0].set_title("Weighted validation score")
    axes[0, 0].set_xlabel("ring positive weight")
    axes[0, 0].set_ylabel("weighted F1")

    for state, axis in (("contact", axes[0, 1]), ("slip", axes[1, 0])):
        axis.plot(
            weights,
            [report[f"ring_{state}_raw_f1"] for report in reports],
            "o--",
            label="threshold 0.5",
        )
        axis.plot(
            weights,
            [report[f"ring_{state}_f1"] for report in reports],
            "o-",
            label="calibrated",
        )
        axis.set_title(f"Right ring {state} F1")
        axis.set_xlabel("ring positive weight")
        axis.set_ylim(0, 1.02)
        axis.legend(frameon=False)

    best = max(reports, key=lambda report: report["validation_score"])
    for state, color in (("contact", "#4C78A8"), ("slip", "#E45756")):
        curve = best["ring_threshold_curves"][f"{state}:right:ring"]
        axes[1, 1].plot(
            [row["threshold"] for row in curve],
            [row["f1"] for row in curve],
            color=color,
            label=state,
        )
    axes[1, 1].set_title(f"Best ring threshold curves (weight={best['ring_positive_weight']:.2f})")
    axes[1, 1].set_xlabel("decision threshold")
    axes[1, 1].set_ylabel("validation F1")
    axes[1, 1].set_ylim(0, 1.02)
    axes[1, 1].legend(frameon=False)

    for axis in axes.flat:
        axis.grid(alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    figure.suptitle("Multi-trajectory tactile-state calibration", fontsize=14, fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def save_episode_validation_plot(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    """Plot calibrated and raw ring F1 separately for each validation episode."""
    ring_rows = [row for row in rows if row["finger"] == "ring"]
    labels = [row["episode"].removeprefix("val_") for row in ring_rows]
    x = np.arange(len(ring_rows), dtype=np.float64)
    width = 0.2
    figure, axis = plt.subplots(figsize=(10.5, 4.8), constrained_layout=True)
    series = (
        ("contact @ 0.5", "contact_raw_f1", "#9ECAE1"),
        ("contact calibrated", "contact_f1", "#3182BD"),
        ("slip @ 0.5", "slip_raw_f1", "#FCBBA1"),
        ("slip calibrated", "slip_f1", "#E34A33"),
    )
    for index, (label, key, color) in enumerate(series):
        axis.bar(
            x + (index - 1.5) * width,
            [row[key] for row in ring_rows],
            width,
            label=label,
            color=color,
        )
    axis.set_xticks(x, labels, rotation=10, ha="right")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("F1")
    axis.set_title("Right ring finger on held-out validation episodes", fontweight="bold")
    axis.grid(axis="y", alpha=0.22)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncols=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.torch_threads <= 0:
        raise ValueError("torch_threads must be positive")
    torch.set_num_threads(args.torch_threads)
    dataset_config = TactileStateDatasetConfig(
        history_length=args.history_length,
        stride=args.stride,
        hand_swap_augmentation=args.hand_swap_augmentation,
        contact_release_force_threshold_n=args.contact_release_force_threshold,
        contact_onset_frames=args.contact_onset_frames,
        contact_release_frames=args.contact_release_frames,
        slip_release_speed_threshold_mps=args.slip_release_speed_threshold,
        slip_speed_threshold_mps=args.slip_speed_threshold,
        slip_onset_frames=args.slip_onset_frames,
        slip_release_frames=args.slip_release_frames,
    )
    train_dataset = TactileStateDataset(args.train_input, dataset_config)
    val_dataset = TactileStateDataset(args.val_input, dataset_config)
    training_config = MultiTrajectoryTrainingConfig(
        seed=args.seed,
        device=args.device,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_clip_norm=args.gradient_clip_norm,
        log_every=args.log_every,
        rare_finger_positive_boost=args.rare_finger_positive_boost,
        rare_finger_transition_boost=args.rare_finger_transition_boost,
        transition_lookback=args.transition_lookback,
        sampling_finger_indices=tuple(args.sampling_finger_indices),
        ring_weight_candidates=tuple(args.ring_weight_candidates),
        index_positive_weight=args.index_positive_weight,
        middle_positive_weight=args.middle_positive_weight,
        little_positive_weight=args.little_positive_weight,
        focal_gamma=args.focal_gamma,
        threshold_min=args.threshold_min,
        threshold_max=args.threshold_max,
        threshold_steps=args.threshold_steps,
        minimum_threshold_f1_gain=args.minimum_threshold_f1_gain,
        minimum_calibrated_f1=args.minimum_calibrated_f1,
        ring_selection_multiplier=args.ring_selection_multiplier,
    )
    if args.evaluate_checkpoint is not None:
        report = evaluate_checkpoint_by_episode(
            args.evaluate_checkpoint,
            val_dataset,
            args.output_dir,
            device=torch.device(args.device),
            batch_size=args.batch_size,
            threshold_min=args.threshold_min,
            threshold_max=args.threshold_max,
            threshold_steps=args.threshold_steps,
            minimum_threshold_f1_gain=args.minimum_threshold_f1_gain,
            minimum_calibrated_f1=args.minimum_calibrated_f1,
        )
        print("episode                         contact F1   slip F1")
        for row in report["per_episode_per_finger"]:
            if row["finger"] == "ring":
                print(f"{row['episode']:<31} {row['contact_f1']:>10.4f} {row['slip_f1']:>9.4f}")
        print(json.dumps(report["artifacts"], indent=2))
        return 0
    report = run_multitrajectory_training(
        train_dataset,
        val_dataset,
        TactileStateEstimatorConfig(dropout=0.1),
        training_config,
        args.output_dir,
        initial_checkpoint=args.initial_checkpoint,
    )
    best = report["best_candidate"]
    print(
        f"Selected ring weight={best['ring_positive_weight']:.2f}, "
        f"validation score={best['validation_score']:.4f}"
    )
    print(
        "Right ring calibrated contact/slip: "
        f"threshold={best['ring_contact_threshold']:.3f}/{best['ring_slip_threshold']:.3f}, "
        f"F1={best['ring_contact_f1']:.4f}/{best['ring_slip_f1']:.4f}"
    )
    print(json.dumps(report["artifacts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
