# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Train and evaluate the tactile estimator's Contact head on real DDS logs."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from typing import Any, Sequence

from inspire_contact_dataset import (
    FINGER_NAMES,
    HAND_ORDER,
    InspireContactDataset,
    InspireContactDatasetConfig,
)
from inspire_dds_adapter import InspireDdsFeatureConfig
import numpy as np
from tactile_state_estimator import (
    TactileStateEstimator,
    TactileStateEstimatorConfig,
    TactileStateLossWeights,
    TactileStateTargets,
    tactile_state_multitask_loss,
)
import torch
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class ContactTrainingConfig:
    epochs: int = 30
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    focal_gamma: float = 0.0
    maximum_positive_weight: float = 20.0
    threshold_min: float = 0.05
    threshold_max: float = 0.95
    threshold_steps: int = 91
    seed: int = 7
    num_workers: int = 0

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative")
        if self.focal_gamma < 0 or self.maximum_positive_weight < 1:
            raise ValueError("focal_gamma must be non-negative and maximum_positive_weight >= 1")
        if not 0 < self.threshold_min < self.threshold_max < 1:
            raise ValueError("threshold bounds must satisfy 0 < min < max < 1")
        if self.threshold_steps < 2 or self.num_workers < 0:
            raise ValueError("threshold_steps must be at least 2 and num_workers non-negative")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=Path)
    source.add_argument(
        "--overfit-input",
        type=Path,
        help="Overfit one annotated DDS trajectory and evaluate on that same trajectory.",
    )
    parser.add_argument("--train-pattern", default="*_001.npz")
    parser.add_argument("--validation-pattern", default="*_002.npz")
    parser.add_argument("--test-pattern", default="*_003.npz")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--history-length", type=int, default=64)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--maximum-touch-gap-s", type=float, default=0.10)
    parser.add_argument("--event-boundary-margin-s", type=float, default=0.30)
    parser.add_argument("--minimum-tactile-valid-fraction", type=float, default=1.0)
    parser.add_argument("--baseline-duration-s", type=float, default=3.0)
    parser.add_argument("--maximum-state-age-s", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--focal-gamma", type=float, default=0.0)
    parser.add_argument("--maximum-positive-weight", type=float, default=20.0)
    parser.add_argument("--threshold-min", type=float, default=0.05)
    parser.add_argument("--threshold-max", type=float, default=0.95)
    parser.add_argument("--threshold-steps", type=int, default=91)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--overfit-target-f1", type=float, default=0.98)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_config = InspireContactDatasetConfig(
        history_length=args.history_length,
        stride=args.stride,
        maximum_touch_gap_s=args.maximum_touch_gap_s,
        event_boundary_margin_s=args.event_boundary_margin_s,
        minimum_tactile_valid_fraction=args.minimum_tactile_valid_fraction,
    )
    feature_config = InspireDdsFeatureConfig(
        baseline_duration_s=args.baseline_duration_s,
        maximum_state_age_s=args.maximum_state_age_s,
    )
    training_config = ContactTrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        focal_gamma=args.focal_gamma,
        maximum_positive_weight=args.maximum_positive_weight,
        threshold_min=args.threshold_min,
        threshold_max=args.threshold_max,
        threshold_steps=args.threshold_steps,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    if args.overfit_input is not None:
        report = overfit_inspire_contact(
            input_path=args.overfit_input,
            output_dir=args.output_dir,
            dataset_config=dataset_config,
            feature_config=feature_config,
            training_config=training_config,
            device_name=args.device,
            target_f1=args.overfit_target_f1,
        )
        print(
            "Single-trajectory Contact overfit complete: "
            f"best_epoch={report['best_epoch']}, "
            f"finger={report['finger']}, F1={report['target_metrics']['f1']:.3f}, "
            f"passed={report['passed']}"
        )
        print(f"Checkpoint: {report['checkpoint']}")
        return

    report = train_inspire_contact(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        train_pattern=args.train_pattern,
        validation_pattern=args.validation_pattern,
        test_pattern=args.test_pattern,
        dataset_config=dataset_config,
        feature_config=feature_config,
        training_config=training_config,
        device_name=args.device,
    )
    print(
        "Contact-only training complete: "
        f"best_epoch={report['best_epoch']}, "
        f"validation_macro_f1={report['validation']['macro_f1']:.3f}, "
        f"test_macro_f1={report['test']['macro_f1']:.3f}"
    )
    print(f"Checkpoint: {report['checkpoint']}")


def overfit_inspire_contact(
    *,
    input_path: str | Path,
    output_dir: str | Path,
    dataset_config: InspireContactDatasetConfig | None = None,
    feature_config: InspireDdsFeatureConfig | None = None,
    training_config: ContactTrainingConfig | None = None,
    model_config: TactileStateEstimatorConfig | None = None,
    device_name: str = "auto",
    target_f1: float = 0.98,
) -> dict[str, Any]:
    """Overfit one real trajectory as a label/alignment and capacity diagnostic."""

    if not 0 < target_f1 <= 1:
        raise ValueError("target_f1 must be in (0, 1]")
    dataset_config = dataset_config or InspireContactDatasetConfig()
    feature_config = feature_config or InspireDdsFeatureConfig()
    training_config = training_config or ContactTrainingConfig(epochs=100)
    model_config = model_config or TactileStateEstimatorConfig()
    device = _resolve_device(device_name)
    _set_seed(training_config.seed, include_cuda=device.type == "cuda")

    dataset = InspireContactDataset(
        input_path,
        dataset_config,
        feature_config=feature_config,
    )
    if len(dataset.episodes) != 1:
        raise ValueError("Single-trajectory overfit requires exactly one DDS recording")
    episode = dataset.episodes[0]
    positive, negative = dataset.contact_class_counts()
    positive = positive.sum(axis=0)
    negative = negative.sum(axis=0)
    if positive[episode.finger_index] == 0 or negative[episode.finger_index] == 0:
        raise ValueError("Overfit trajectory must contain both Contact and no-Contact windows")
    positive_weights = np.ones(len(FINGER_NAMES), dtype=np.float64)
    positive_weights[episode.finger_index] = np.clip(
        negative[episode.finger_index] / positive[episode.finger_index],
        1.0,
        training_config.maximum_positive_weight,
    )
    loss_weights = TactileStateLossWeights(
        force=0.0,
        contact=1.0,
        slip=0.0,
        sensor_health=0.0,
        stability=0.0,
        contact_positive_weights=tuple(float(value) for value in positive_weights),
        focal_gamma=training_config.focal_gamma,
    )
    train_loader = DataLoader(
        dataset,
        batch_size=training_config.batch_size,
        shuffle=True,
        num_workers=training_config.num_workers,
    )
    evaluation_loader = DataLoader(
        dataset,
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=training_config.num_workers,
    )
    model = TactileStateEstimator(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    history: list[dict[str, float | int]] = []
    best_epoch = 0
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    raw_thresholds = np.full((len(HAND_ORDER), len(FINGER_NAMES)), 0.5)
    for epoch in range(1, training_config.epochs + 1):
        train_loss = _train_epoch(model, train_loader, optimizer, loss_weights, device)
        predictions = evaluate_contact(
            model,
            evaluation_loader,
            loss_weights=loss_weights,
            device=device,
        )
        metrics = contact_metrics(predictions, raw_thresholds)
        target_metrics = _find_finger_metrics(metrics, episode.log.hand, episode.finger)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "same_trajectory_loss": float(predictions["loss"]),
                "target_f1_at_0_5": target_metrics["f1"],
            }
        )
        if epoch == 1 or epoch % 10 == 0 or epoch == training_config.epochs:
            print(
                f"epoch={epoch:03d} train_loss={train_loss:.6f} "
                f"same_trajectory_F1@0.5={target_metrics['f1']:.3f}"
            )
        if float(predictions["loss"]) < best_loss:
            best_loss = float(predictions["loss"])
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
    if best_state is None:
        raise RuntimeError("Overfit training did not produce a checkpoint")
    model.load_state_dict(best_state)
    predictions = evaluate_contact(
        model,
        evaluation_loader,
        loss_weights=loss_weights,
        device=device,
    )
    thresholds, calibration_rows = calibrate_contact_thresholds(
        predictions,
        np.linspace(
            training_config.threshold_min,
            training_config.threshold_max,
            training_config.threshold_steps,
        ),
    )
    metrics = contact_metrics(predictions, thresholds)
    target_metrics = _find_finger_metrics(metrics, episode.log.hand, episode.finger)

    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path / "inspire_contact_overfit.pt"
    checkpoint = {
        "schema_version": 1,
        "task": "inspire_dds_contact_single_trajectory_overfit",
        "supervised_outputs": ["contact"],
        "evaluation_protocol": "training and evaluation use the same trajectory",
        "model_config": asdict(model_config),
        "dataset_config": asdict(dataset_config),
        "feature_config": asdict(feature_config),
        "training_config": asdict(training_config),
        "loss_weights": asdict(loss_weights),
        "model_state_dict": best_state,
        "decision_thresholds": {
            "contact": thresholds.tolist(),
            "slip": np.full_like(thresholds, 0.5).tolist(),
        },
        "input_path": str(episode.path),
        "best_epoch": best_epoch,
        "target_metrics": target_metrics,
    }
    torch.save(checkpoint, checkpoint_path)
    reload_error = verify_checkpoint_reload(
        checkpoint_path,
        model,
        evaluation_loader,
        device,
    )
    report = {
        "task": checkpoint["task"],
        "evaluation_protocol": checkpoint["evaluation_protocol"],
        "input_path": str(episode.path),
        "hand": episode.log.hand,
        "finger": episode.finger,
        "windows": len(dataset),
        "best_epoch": best_epoch,
        "best_same_trajectory_loss": best_loss,
        "target_f1": target_f1,
        "passed": bool(target_metrics["f1"] >= target_f1),
        "target_metrics": target_metrics,
        "all_finger_metrics": metrics["finger_metrics"],
        "contact_positive_weights": positive_weights.tolist(),
        "contact_thresholds": thresholds.tolist(),
        "checkpoint": str(checkpoint_path),
        "checkpoint_reload_max_abs_error": reload_error,
        "dataset": dataset.filter_report(),
    }
    _write_json(output_path / "overfit_report.json", report)
    _write_csv(output_path / "training_history.csv", history)
    _write_csv(output_path / "threshold_calibration.csv", calibration_rows)
    _write_csv(output_path / "finger_metrics.csv", metrics["finger_metrics"])
    _write_prediction_csv(output_path / "predictions.csv", predictions, thresholds)
    _plot_overfit_summary(
        output_path / "overfit_summary.png",
        history,
        predictions,
        hand_index=episode.hand_index,
        finger_index=episode.finger_index,
        threshold=float(thresholds[episode.hand_index, episode.finger_index]),
    )
    return report


def train_inspire_contact(
    *,
    data_dir: str | Path,
    output_dir: str | Path,
    train_pattern: str = "*_001.npz",
    validation_pattern: str = "*_002.npz",
    test_pattern: str = "*_003.npz",
    dataset_config: InspireContactDatasetConfig | None = None,
    feature_config: InspireDdsFeatureConfig | None = None,
    training_config: ContactTrainingConfig | None = None,
    model_config: TactileStateEstimatorConfig | None = None,
    device_name: str = "auto",
) -> dict[str, Any]:
    """Train on trajectories, calibrate on validation, and evaluate test once."""

    dataset_config = dataset_config or InspireContactDatasetConfig()
    feature_config = feature_config or InspireDdsFeatureConfig()
    training_config = training_config or ContactTrainingConfig()
    model_config = model_config or TactileStateEstimatorConfig()
    device = _resolve_device(device_name)
    _set_seed(training_config.seed, include_cuda=device.type == "cuda")
    split_paths = resolve_contact_splits(
        data_dir,
        train_pattern=train_pattern,
        validation_pattern=validation_pattern,
        test_pattern=test_pattern,
    )
    datasets = {
        split: InspireContactDataset(
            paths,
            dataset_config,
            feature_config=feature_config,
        )
        for split, paths in split_paths.items()
    }
    for split, dataset in datasets.items():
        _require_five_finger_coverage(dataset, split)

    positive_weights = derive_contact_positive_weights(
        datasets["train"],
        maximum_weight=training_config.maximum_positive_weight,
    )
    loss_weights = TactileStateLossWeights(
        force=0.0,
        contact=1.0,
        slip=0.0,
        sensor_health=0.0,
        stability=0.0,
        contact_positive_weights=tuple(float(value) for value in positive_weights),
        focal_gamma=training_config.focal_gamma,
    )
    loaders = {
        split: DataLoader(
            dataset,
            batch_size=training_config.batch_size,
            shuffle=split == "train",
            num_workers=training_config.num_workers,
        )
        for split, dataset in datasets.items()
    }

    model = TactileStateEstimator(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    history: list[dict[str, float | int]] = []
    best_epoch = 0
    best_validation_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(1, training_config.epochs + 1):
        train_loss = _train_epoch(model, loaders["train"], optimizer, loss_weights, device)
        validation_predictions = evaluate_contact(
            model,
            loaders["validation"],
            loss_weights=loss_weights,
            device=device,
        )
        raw_validation = contact_metrics(
            validation_predictions,
            np.full((len(HAND_ORDER), len(FINGER_NAMES)), 0.5, dtype=np.float64),
        )
        validation_loss = float(validation_predictions["loss"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_macro_f1_at_0_5": raw_validation["macro_f1"],
            }
        )
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.6f} "
            f"validation_loss={validation_loss:.6f} "
            f"validation_macro_f1@0.5={raw_validation['macro_f1']:.3f}"
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            }
    if best_state is None:
        raise RuntimeError("Training did not produce a best checkpoint")
    model.load_state_dict(best_state)

    validation_predictions = evaluate_contact(
        model,
        loaders["validation"],
        loss_weights=loss_weights,
        device=device,
    )
    thresholds, calibration_rows = calibrate_contact_thresholds(
        validation_predictions,
        np.linspace(
            training_config.threshold_min,
            training_config.threshold_max,
            training_config.threshold_steps,
        ),
    )
    test_predictions = evaluate_contact(
        model,
        loaders["test"],
        loss_weights=loss_weights,
        device=device,
    )
    validation_metrics = contact_metrics(validation_predictions, thresholds)
    test_metrics = contact_metrics(test_predictions, thresholds)

    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_path / "inspire_contact_estimator.pt"
    checkpoint = {
        "schema_version": 1,
        "task": "inspire_dds_contact_only",
        "supervised_outputs": ["contact"],
        "model_config": asdict(model_config),
        "dataset_config": asdict(dataset_config),
        "feature_config": asdict(feature_config),
        "training_config": asdict(training_config),
        "loss_weights": asdict(loss_weights),
        "model_state_dict": best_state,
        "decision_thresholds": {
            "contact": thresholds.tolist(),
            "slip": np.full_like(thresholds, 0.5).tolist(),
        },
        "best_epoch": best_epoch,
        "split_paths": {
            split: [str(path) for path in paths] for split, paths in split_paths.items()
        },
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
    }
    torch.save(checkpoint, checkpoint_path)
    reload_error = verify_checkpoint_reload(checkpoint_path, model, loaders["test"], device)

    report = {
        "task": "inspire_dds_contact_only",
        "label_semantics": (
            "Manual experiment events supervise Contact; tactile intensity is not force in newtons."
        ),
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "device": str(device),
        "checkpoint": str(checkpoint_path),
        "checkpoint_reload_max_abs_error": reload_error,
        "contact_positive_weights": positive_weights.tolist(),
        "contact_thresholds": thresholds.tolist(),
        "validation": validation_metrics,
        "test": test_metrics,
        "splits": {
            split: {
                "paths": [str(path) for path in split_paths[split]],
                "dataset": datasets[split].filter_report(),
            }
            for split in ("train", "validation", "test")
        },
    }
    _write_json(output_path / "contact_report.json", report)
    _write_csv(output_path / "training_history.csv", history)
    _write_csv(output_path / "threshold_calibration.csv", calibration_rows)
    _write_csv(
        output_path / "validation_finger_metrics.csv",
        validation_metrics["finger_metrics"],
    )
    _write_csv(output_path / "test_finger_metrics.csv", test_metrics["finger_metrics"])
    _write_prediction_csv(output_path / "test_predictions.csv", test_predictions, thresholds)
    _plot_training_summary(output_path / "contact_training_summary.png", history, test_metrics)
    return report


def resolve_contact_splits(
    data_dir: str | Path,
    *,
    train_pattern: str,
    validation_pattern: str,
    test_pattern: str,
) -> dict[str, tuple[Path, ...]]:
    root = Path(data_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Contact data directory does not exist: {root}")
    patterns = {
        "train": train_pattern,
        "validation": validation_pattern,
        "test": test_pattern,
    }
    splits = {
        split: tuple(sorted(path.resolve() for path in root.glob(pattern)))
        for split, pattern in patterns.items()
    }
    for split, paths in splits.items():
        if not paths:
            raise ValueError(f"No {split} recordings match {root / patterns[split]}")
    seen: dict[Path, str] = {}
    for split, paths in splits.items():
        for path in paths:
            if path in seen:
                raise ValueError(f"Recording {path} appears in both {seen[path]} and {split}")
            seen[path] = split
    return splits


def derive_contact_positive_weights(
    dataset: InspireContactDataset,
    *,
    maximum_weight: float,
) -> np.ndarray:
    positive, negative = dataset.contact_class_counts()
    positive = positive.sum(axis=0)
    negative = negative.sum(axis=0)
    if np.any(positive == 0):
        missing = [FINGER_NAMES[index] for index in np.flatnonzero(positive == 0)]
        raise ValueError(f"Training split has no positive Contact windows for: {missing}")
    return np.clip(negative / positive, 1.0, maximum_weight).astype(np.float64)


def evaluate_contact(
    model: TactileStateEstimator,
    loader: DataLoader,
    *,
    loss_weights: TactileStateLossWeights,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    arrays: dict[str, list[Any]] = {
        "probability": [],
        "target": [],
        "mask": [],
        "episode_index": [],
        "frame_index": [],
        "time_s": [],
        "hand_index": [],
        "finger_index": [],
        "episode_path": [],
        "event_label": [],
    }
    with torch.no_grad():
        for raw_batch in loader:
            batch = _move_batch(raw_batch, device)
            estimate = _forward(model, batch)
            targets = _targets(batch)
            loss = tactile_state_multitask_loss(estimate, targets, loss_weights)["total"]
            count = int(batch["tactile_history"].shape[0])
            loss_sum += float(loss.detach().cpu()) * count
            sample_count += count
            for name, value in (
                ("probability", estimate.contact_probability),
                ("target", targets.contact),
                ("mask", targets.finger_mask),
                ("episode_index", batch["episode_index"]),
                ("frame_index", batch["frame_index"]),
                ("time_s", batch["time_s"]),
                ("hand_index", batch["hand_index"]),
                ("finger_index", batch["finger_index"]),
            ):
                arrays[name].append(value.detach().cpu().numpy())
            arrays["episode_path"].extend(raw_batch["episode_path"])
            arrays["event_label"].extend(raw_batch["event_label"])
    if sample_count == 0:
        raise ValueError("Cannot evaluate an empty Contact dataset")
    return {
        "loss": loss_sum / sample_count,
        **{
            name: np.concatenate(values, axis=0)
            for name, values in arrays.items()
            if name not in ("episode_path", "event_label")
        },
        "episode_path": np.asarray(arrays["episode_path"], dtype=str),
        "event_label": np.asarray(arrays["event_label"], dtype=str),
    }


def calibrate_contact_thresholds(
    predictions: dict[str, Any],
    threshold_grid: Sequence[float],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    thresholds = np.full((len(HAND_ORDER), len(FINGER_NAMES)), 0.5, dtype=np.float64)
    rows = []
    for hand_index, hand in enumerate(HAND_ORDER):
        for finger_index, finger in enumerate(FINGER_NAMES):
            mask = predictions["mask"][:, hand_index, finger_index] > 0
            probability = predictions["probability"][:, hand_index, finger_index][mask]
            target = predictions["target"][:, hand_index, finger_index][mask]
            if probability.size == 0:
                continue
            candidates = [
                _binary_metrics(probability, target, float(threshold))
                for threshold in threshold_grid
            ]
            best = max(candidates, key=lambda row: (row["f1"], -abs(row["threshold"] - 0.5)))
            thresholds[hand_index, finger_index] = best["threshold"]
            rows.append({"side": hand, "finger": finger, **best})
    return thresholds, rows


def contact_metrics(
    predictions: dict[str, Any],
    thresholds: np.ndarray,
) -> dict[str, Any]:
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if thresholds.shape != (len(HAND_ORDER), len(FINGER_NAMES)):
        raise ValueError("Contact thresholds must have shape (2, 5)")
    rows = []
    f1_values = []
    all_probability = []
    all_target = []
    all_threshold = []
    for hand_index, hand in enumerate(HAND_ORDER):
        for finger_index, finger in enumerate(FINGER_NAMES):
            mask = predictions["mask"][:, hand_index, finger_index] > 0
            probability = predictions["probability"][:, hand_index, finger_index][mask]
            target = predictions["target"][:, hand_index, finger_index][mask]
            if probability.size == 0:
                continue
            metrics = _binary_metrics(
                probability,
                target,
                float(thresholds[hand_index, finger_index]),
            )
            rows.append({"side": hand, "finger": finger, **metrics})
            if metrics["positive_count"] > 0 and metrics["negative_count"] > 0:
                f1_values.append(metrics["f1"])
            all_probability.append(probability)
            all_target.append(target)
            all_threshold.append(np.full(probability.size, metrics["threshold"]))
    micro = _binary_metrics(
        np.concatenate(all_probability),
        np.concatenate(all_target),
        np.concatenate(all_threshold),
    )
    episode_rows = _per_episode_metrics(predictions, thresholds)
    return {
        "loss": float(predictions["loss"]),
        "macro_f1": float(np.mean(f1_values)) if f1_values else 0.0,
        "micro_f1": micro["f1"],
        "micro_precision": micro["precision"],
        "micro_recall": micro["recall"],
        "finger_metrics": rows,
        "episode_metrics": episode_rows,
    }


def verify_checkpoint_reload(
    checkpoint_path: Path,
    reference: TactileStateEstimator,
    loader: DataLoader,
    device: torch.device,
) -> float:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_config = dict(checkpoint["model_config"])
    model_config["tcn_channels"] = tuple(model_config["tcn_channels"])
    model_config["dilations"] = tuple(model_config["dilations"])
    restored = TactileStateEstimator(TactileStateEstimatorConfig(**model_config)).to(device)
    restored.load_state_dict(checkpoint["model_state_dict"])
    restored.eval()
    reference.eval()
    batch = _move_batch(next(iter(loader)), device)
    with torch.no_grad():
        expected = _forward(reference, batch).contact_probability
        actual = _forward(restored, batch).contact_probability
    return float(torch.max(torch.abs(expected - actual)).cpu())


def _train_epoch(
    model: TactileStateEstimator,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_weights: TactileStateLossWeights,
    device: torch.device,
) -> float:
    model.train()
    loss_sum = 0.0
    sample_count = 0
    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        optimizer.zero_grad(set_to_none=True)
        estimate = _forward(model, batch)
        loss = tactile_state_multitask_loss(estimate, _targets(batch), loss_weights)["total"]
        loss.backward()
        optimizer.step()
        count = int(batch["tactile_history"].shape[0])
        loss_sum += float(loss.detach().cpu()) * count
        sample_count += count
    return loss_sum / sample_count


def _forward(model: TactileStateEstimator, batch: dict[str, Any]):
    return model(
        batch["tactile_history"],
        batch["hand_position_history"],
        batch["hand_velocity_history"],
        validity_mask=batch["validity_mask"],
        tactile_delta=batch["tactile_delta"],
    )


def _targets(batch: dict[str, Any]) -> TactileStateTargets:
    return TactileStateTargets(
        contact=batch["targets"]["contact"],
        finger_mask=batch["targets"]["finger_mask"],
    )


def _binary_metrics(
    probability: np.ndarray,
    target: np.ndarray,
    threshold: float | np.ndarray,
) -> dict[str, Any]:
    truth = np.asarray(target) >= 0.5
    prediction = np.asarray(probability) >= threshold
    tp = int(np.sum(prediction & truth))
    fp = int(np.sum(prediction & ~truth))
    fn = int(np.sum(~prediction & truth))
    tn = int(np.sum(~prediction & ~truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    scalar_threshold = float(threshold) if np.asarray(threshold).ndim == 0 else float("nan")
    return {
        "threshold": scalar_threshold,
        "sample_count": int(truth.size),
        "positive_count": int(np.sum(truth)),
        "negative_count": int(np.sum(~truth)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _per_episode_metrics(
    predictions: dict[str, Any],
    thresholds: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for episode_index in np.unique(predictions["episode_index"]):
        selected = predictions["episode_index"] == episode_index
        hand_index = int(predictions["hand_index"][selected][0])
        finger_index = int(predictions["finger_index"][selected][0])
        metrics = _binary_metrics(
            predictions["probability"][selected, hand_index, finger_index],
            predictions["target"][selected, hand_index, finger_index],
            float(thresholds[hand_index, finger_index]),
        )
        rows.append(
            {
                "episode_index": int(episode_index),
                "path": str(predictions["episode_path"][selected][0]),
                "side": HAND_ORDER[hand_index],
                "finger": FINGER_NAMES[finger_index],
                **metrics,
            }
        )
    return rows


def _require_five_finger_coverage(dataset: InspireContactDataset, split: str) -> None:
    observed = {episode.finger for episode in dataset.episodes}
    missing = sorted(set(FINGER_NAMES) - observed)
    if missing:
        raise ValueError(f"{split} split is missing controlled recordings for: {missing}")


def _write_prediction_csv(
    path: Path,
    predictions: dict[str, Any],
    thresholds: np.ndarray,
) -> None:
    rows = []
    for index in range(predictions["probability"].shape[0]):
        hand_index = int(predictions["hand_index"][index])
        row: dict[str, Any] = {
            "episode_path": str(predictions["episode_path"][index]),
            "frame_index": int(predictions["frame_index"][index]),
            "time_s": float(predictions["time_s"][index]),
            "side": HAND_ORDER[hand_index],
            "controlled_finger": FINGER_NAMES[int(predictions["finger_index"][index])],
            "event_label": str(predictions["event_label"][index]),
        }
        for finger_index, finger in enumerate(FINGER_NAMES):
            probability = float(predictions["probability"][index, hand_index, finger_index])
            row[f"{finger}_probability"] = probability
            row[f"{finger}_target"] = int(
                predictions["target"][index, hand_index, finger_index] >= 0.5
            )
            row[f"{finger}_prediction"] = int(probability >= thresholds[hand_index, finger_index])
        rows.append(row)
    _write_csv(path, rows)


def _find_finger_metrics(
    metrics: dict[str, Any],
    side: str,
    finger: str,
) -> dict[str, Any]:
    for row in metrics["finger_metrics"]:
        if row["side"] == side and row["finger"] == finger:
            return row
    raise ValueError(f"No Contact metrics are available for {side} {finger}")


def _plot_overfit_summary(
    path: Path,
    history: Sequence[dict[str, Any]],
    predictions: dict[str, Any],
    *,
    hand_index: int,
    finger_index: int,
    threshold: float,
) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    epochs = [row["epoch"] for row in history]
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train batch loss")
    axes[0].plot(
        epochs,
        [row["same_trajectory_loss"] for row in history],
        label="full trajectory loss",
    )
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("Contact loss")
    axes[0].set_title("Single-trajectory memorization")
    axes[0].legend()

    time_s = predictions["time_s"]
    probability = predictions["probability"][:, hand_index, finger_index]
    target = predictions["target"][:, hand_index, finger_index]
    axes[1].plot(time_s, probability, label="Contact probability")
    axes[1].step(time_s, target, where="post", label="event target", linewidth=1.5)
    axes[1].axhline(threshold, color="black", linestyle="--", label=f"threshold {threshold:.2f}")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].set_xlabel("recording time (s)")
    axes[1].set_ylabel("Contact")
    axes[1].set_title(f"{HAND_ORDER[hand_index]} {FINGER_NAMES[finger_index]}")
    axes[1].legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_training_summary(
    path: Path,
    history: Sequence[dict[str, Any]],
    test_metrics: dict[str, Any],
) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    epochs = [row["epoch"] for row in history]
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["validation_loss"] for row in history], label="validation")
    best_row = min(history, key=lambda row: row["validation_loss"])
    axes[0].axvline(
        best_row["epoch"],
        color="black",
        linestyle="--",
        linewidth=1.0,
        label=f"best epoch {best_row['epoch']}",
    )
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("Contact loss")
    axes[0].set_title("Real DDS Contact-only learning")
    axes[0].legend()
    right_rows = [row for row in test_metrics["finger_metrics"] if row["side"] == "right"]
    axes[1].bar([row["finger"] for row in right_rows], [row["f1"] for row in right_rows])
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_ylabel("F1")
    axes[1].set_title("Independent test trajectories")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True), encoding="utf-8")


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _move_batch(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_batch(item, device) for key, item in value.items()}
    return value


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {name!r}, but CUDA is unavailable")
    return device


def _set_seed(seed: int, *, include_cuda: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if include_cuda:
        torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    main()
