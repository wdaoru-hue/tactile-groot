# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Overfit the tactile state estimator on one MuJoCo trajectory."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import random
from typing import Any


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import numpy as np
from tactile_state_dataset import (
    TactileStateDataset,
    TactileStateDatasetConfig,
    tactile_state_targets_from_batch,
)
from tactile_state_estimator import (
    TactileStateEstimator,
    TactileStateEstimatorConfig,
    TactileStateLossWeights,
    tactile_state_multitask_loss,
)
import torch
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler


EXAMPLE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = EXAMPLE_DIR / "outputs" / "tactile_state_overfit_v1" / "trajectory.npz"
DEFAULT_OUTPUT_DIR = EXAMPLE_DIR / "outputs" / "tactile_state_overfit_v1"
LOSS_NAMES = ("force", "contact", "slip", "sensor_health", "stability", "total")


@dataclass(frozen=True)
class OverfitTrainingConfig:
    seed: int = 7
    device: str = "cpu"
    batch_size: int = 128
    epochs: int = 60
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    gradient_clip_norm: float = 5.0
    probe_window_count: int = 32
    probe_steps: int = 400
    log_every: int = 5
    rare_finger_positive_boost: float = 0.0
    rare_finger_transition_boost: float = 0.0
    transition_lookback: int = 16
    sampling_finger_indices: tuple[int, ...] = (3, 4)

    def validate(self) -> None:
        positive = (
            self.batch_size,
            self.epochs,
            self.learning_rate,
            self.gradient_clip_norm,
            self.probe_window_count,
            self.probe_steps,
            self.log_every,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("Overfit training values must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")
        if self.rare_finger_positive_boost < 0 or self.rare_finger_transition_boost < 0:
            raise ValueError("rare-finger sampling boosts must be non-negative")
        if self.transition_lookback < 2:
            raise ValueError("transition_lookback must be at least 2")
        if not self.sampling_finger_indices or any(
            index < 0 or index >= 5 for index in self.sampling_finger_indices
        ):
            raise ValueError("sampling_finger_indices must contain values in [0, 4]")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--history-length", type=int, default=64)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--gradient-clip-norm", type=float, default=5.0)
    parser.add_argument("--probe-window-count", type=int, default=32)
    parser.add_argument("--probe-steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--rare-finger-positive-boost", type=float, default=0.0)
    parser.add_argument("--rare-finger-transition-boost", type=float, default=0.0)
    parser.add_argument("--transition-lookback", type=int, default=16)
    parser.add_argument("--contact-release-force-threshold", type=float, default=0.05)
    parser.add_argument("--contact-onset-frames", type=int, default=1)
    parser.add_argument("--contact-release-frames", type=int, default=1)
    parser.add_argument("--slip-release-speed-threshold", type=float, default=0.005)
    parser.add_argument("--slip-onset-frames", type=int, default=1)
    parser.add_argument("--slip-release-frames", type=int, default=1)
    parser.add_argument("--force-loss-weight", type=float, default=1.0)
    parser.add_argument("--contact-loss-weight", type=float, default=0.5)
    parser.add_argument("--slip-loss-weight", type=float, default=1.0)
    parser.add_argument("--health-loss-weight", type=float, default=0.5)
    parser.add_argument("--stability-loss-weight", type=float, default=0.5)
    parser.add_argument(
        "--contact-positive-weights",
        type=float,
        nargs=5,
        metavar=("THUMB", "INDEX", "MIDDLE", "RING", "LITTLE"),
        default=(1.0, 1.0, 1.0, 1.0, 1.0),
    )
    parser.add_argument(
        "--slip-positive-weights",
        type=float,
        nargs=5,
        metavar=("THUMB", "INDEX", "MIDDLE", "RING", "LITTLE"),
        default=(1.0, 1.0, 1.0, 1.0, 1.0),
    )
    parser.add_argument("--focal-gamma", type=float, default=0.0)
    return parser.parse_args(argv)


def select_probe_indices(dataset_length: int, count: int) -> list[int]:
    """Select phase-spanning windows instead of only the trajectory prefix."""
    if dataset_length <= 0 or count <= 0:
        raise ValueError("dataset_length and count must be positive")
    selected_count = min(dataset_length, count)
    return np.linspace(0, dataset_length - 1, selected_count, dtype=np.int64).tolist()


def binary_metrics(probability: np.ndarray, target: np.ndarray) -> dict[str, float]:
    prediction = np.asarray(probability) >= 0.5
    truth = np.asarray(target) >= 0.5
    true_positive = int(np.sum(prediction & truth))
    false_positive = int(np.sum(prediction & ~truth))
    false_negative = int(np.sum(~prediction & truth))
    true_negative = int(np.sum(~prediction & ~truth))
    precision = _safe_binary_ratio(true_positive, true_positive + false_positive, truth)
    recall = _safe_binary_ratio(true_positive, true_positive + false_negative, truth)
    f1 = 2.0 * precision * recall / max(precision + recall, np.finfo(np.float64).eps)
    total = true_positive + false_positive + false_negative + true_negative
    return {
        "accuracy": (true_positive + true_negative) / max(total, 1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "positive_fraction": float(np.mean(truth)),
    }


def run_overfit_experiment(
    dataset: TactileStateDataset,
    model_config: TactileStateEstimatorConfig,
    training_config: OverfitTrainingConfig,
    loss_weights: TactileStateLossWeights,
    output_dir: str | Path,
) -> dict[str, Any]:
    training_config.validate()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _set_seed(training_config.seed)
    device = torch.device(training_config.device)

    probe_indices = select_probe_indices(len(dataset), training_config.probe_window_count)
    probe_dataset = Subset(dataset, probe_indices)
    print(
        f"Probe: {len(probe_dataset)} phase-spanning windows, {training_config.probe_steps} steps"
    )
    probe_model = TactileStateEstimator(model_config).to(device)
    probe_initial = evaluate_model(
        probe_model,
        probe_dataset,
        device=device,
        batch_size=len(probe_dataset),
        loss_weights=loss_weights,
    )
    probe_history = train_probe(
        probe_model,
        probe_dataset,
        training_config,
        loss_weights,
        device=device,
    )
    probe_final = evaluate_model(
        probe_model,
        probe_dataset,
        device=device,
        batch_size=len(probe_dataset),
        loss_weights=loss_weights,
    )

    _set_seed(training_config.seed)
    model = TactileStateEstimator(model_config).to(device)
    print(f"Full trajectory: {len(dataset)} windows, {training_config.epochs} epochs")
    initial = evaluate_model(
        model,
        dataset,
        device=device,
        batch_size=training_config.batch_size,
        loss_weights=loss_weights,
    )
    history = train_full_trajectory(
        model,
        dataset,
        training_config,
        loss_weights,
        device=device,
    )
    final = evaluate_model(
        model,
        dataset,
        device=device,
        batch_size=training_config.batch_size,
        loss_weights=loss_weights,
        retain_predictions=True,
    )

    checkpoint_path = output_dir / "tactile_state_estimator_overfit.pt"
    checkpoint = {
        "schema_version": 1,
        "model_config": asdict(model_config),
        "dataset_config": asdict(dataset.config),
        "training_config": asdict(training_config),
        "loss_weights": asdict(loss_weights),
        "model_state_dict": model.state_dict(),
        "metrics": final["metrics"],
        "trajectory_paths": [str(episode.path) for episode in dataset.episodes],
    }
    torch.save(checkpoint, checkpoint_path)
    reload_max_abs_error = verify_checkpoint_reload(
        checkpoint_path,
        model,
        dataset,
        device=device,
    )

    report = {
        "model_config": asdict(model_config),
        "dataset_config": asdict(dataset.config),
        "training_config": asdict(training_config),
        "loss_weights": asdict(loss_weights),
        "dataset": {
            "episode_count": len(dataset.episodes),
            "window_count": len(dataset),
            "trajectory_paths": [str(episode.path) for episode in dataset.episodes],
            "label_transition_counts": {
                name: values.tolist() for name, values in dataset.label_transition_counts().items()
            },
        },
        "probe": {
            "window_indices": probe_indices,
            "initial_metrics": probe_initial["metrics"],
            "final_metrics": probe_final["metrics"],
            "passed": overfit_acceptance(probe_final["metrics"], relaxed=True),
        },
        "full_trajectory": {
            "initial_metrics": initial["metrics"],
            "final_metrics": final["metrics"],
            "passed": overfit_acceptance(final["metrics"], relaxed=False),
        },
        "checkpoint_reload_max_abs_error": reload_max_abs_error,
        "checkpoint_reload_passed": reload_max_abs_error <= 1e-6,
    }
    report["passed"] = bool(
        report["probe"]["passed"]
        and report["full_trajectory"]["passed"]
        and report["checkpoint_reload_passed"]
    )

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    history_path = output_dir / "training_history.csv"
    save_training_history(history_path, history)
    plot_path = output_dir / "overfit_diagnostics.png"
    save_overfit_plot(plot_path, history, final["predictions"])
    probe_history_path = output_dir / "probe_history.csv"
    save_training_history(probe_history_path, probe_history)

    report["artifacts"] = {
        "checkpoint": str(checkpoint_path),
        "metrics": str(metrics_path),
        "history": str(history_path),
        "probe_history": str(probe_history_path),
        "plot": str(plot_path),
    }
    return report


def train_probe(
    model: TactileStateEstimator,
    dataset: Dataset[dict[str, Any]],
    config: OverfitTrainingConfig,
    loss_weights: TactileStateLossWeights,
    *,
    device: torch.device,
) -> list[dict[str, float]]:
    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)
    batch = _move_batch(next(iter(loader)), device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    history = []
    model.train()
    for step in range(1, config.probe_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        losses = _batch_losses(model, batch, loss_weights)
        losses["total"].backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.gradient_clip_norm
        )
        optimizer.step()
        if step == 1 or step % max(1, config.probe_steps // 20) == 0:
            row = {"step": float(step), "gradient_norm": float(gradient_norm)}
            row.update({name: float(losses[name].detach().cpu()) for name in LOSS_NAMES})
            history.append(row)
    return history


def train_full_trajectory(
    model: TactileStateEstimator,
    dataset: Dataset[dict[str, Any]],
    config: OverfitTrainingConfig,
    loss_weights: TactileStateLossWeights,
    *,
    device: torch.device,
) -> list[dict[str, float]]:
    generator = torch.Generator().manual_seed(config.seed)
    if isinstance(dataset, TactileStateDataset) and (
        config.rare_finger_positive_boost > 0 or config.rare_finger_transition_boost > 0
    ):
        sample_weights = dataset.sampling_weights(
            finger_indices=config.sampling_finger_indices,
            positive_boost=config.rare_finger_positive_boost,
            transition_boost=config.rare_finger_transition_boost,
            transition_lookback=config.transition_lookback,
        )
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(dataset),
            replacement=True,
            generator=generator,
        )
        loader = DataLoader(dataset, batch_size=config.batch_size, sampler=sampler)
    else:
        loader = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=True,
            generator=generator,
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        sums = {name: 0.0 for name in LOSS_NAMES}
        sample_count = 0
        gradient_norm_sum = 0.0
        for raw_batch in loader:
            batch = _move_batch(raw_batch, device)
            optimizer.zero_grad(set_to_none=True)
            losses = _batch_losses(model, batch, loss_weights)
            losses["total"].backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config.gradient_clip_norm,
            )
            optimizer.step()
            batch_size = int(batch["tactile_history"].shape[0])
            sample_count += batch_size
            gradient_norm_sum += float(gradient_norm) * batch_size
            for name in LOSS_NAMES:
                sums[name] += float(losses[name].detach().cpu()) * batch_size
        row = {
            "epoch": float(epoch),
            "gradient_norm": gradient_norm_sum / sample_count,
            **{name: sums[name] / sample_count for name in LOSS_NAMES},
        }
        history.append(row)
        if epoch == 1 or epoch % config.log_every == 0 or epoch == config.epochs:
            print(
                f"epoch={epoch:03d} total={row['total']:.5f} "
                f"force={row['force']:.5f} contact={row['contact']:.5f} "
                f"slip={row['slip']:.5f} stability={row['stability']:.5f}"
            )
    return history


@torch.no_grad()
def evaluate_model(
    model: TactileStateEstimator,
    dataset: Dataset[dict[str, Any]],
    *,
    device: torch.device,
    batch_size: int,
    loss_weights: TactileStateLossWeights,
    retain_predictions: bool = False,
) -> dict[str, Any]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    loss_sums = {name: 0.0 for name in LOSS_NAMES}
    sample_count = 0
    arrays: dict[str, list[np.ndarray]] = {
        "normal_force_prediction": [],
        "normal_force_target": [],
        "tangential_force_prediction": [],
        "tangential_force_target": [],
        "contact_probability": [],
        "contact_target": [],
        "slip_probability": [],
        "slip_target": [],
        "health_probability": [],
        "health_target": [],
        "stability_probability": [],
        "stability_target": [],
        "episode_index": [],
        "hand_swapped": [],
        "frame_index": [],
        "time_s": [],
    }
    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        estimate = _forward(model, batch)
        targets = tactile_state_targets_from_batch(batch["targets"])
        losses = tactile_state_multitask_loss(estimate, targets, loss_weights)
        current_batch_size = int(batch["tactile_history"].shape[0])
        sample_count += current_batch_size
        for name in LOSS_NAMES:
            loss_sums[name] += float(losses[name].detach().cpu()) * current_batch_size
        for key, value in (
            ("normal_force_prediction", estimate.normal_force),
            ("normal_force_target", targets.normal_force),
            ("tangential_force_prediction", estimate.tangential_force),
            ("tangential_force_target", targets.tangential_force),
            ("contact_probability", estimate.contact_probability),
            ("contact_target", targets.contact),
            ("slip_probability", estimate.slip_probability),
            ("slip_target", targets.slip),
            ("health_probability", estimate.sensor_health_probability),
            ("health_target", targets.sensor_health),
            ("stability_probability", estimate.stability_probability),
            ("stability_target", targets.stability),
            ("episode_index", batch["episode_index"]),
            ("hand_swapped", batch["hand_swapped"]),
            ("frame_index", batch["frame_index"]),
            ("time_s", batch["time_s"]),
        ):
            arrays[key].append(value.detach().cpu().numpy())

    predictions = {key: np.concatenate(values, axis=0) for key, values in arrays.items()}
    metrics = calculate_metrics(
        predictions,
        {name: value / sample_count for name, value in loss_sums.items()},
    )
    return {
        "metrics": metrics,
        "predictions": predictions if retain_predictions else {},
    }


def calculate_metrics(
    arrays: dict[str, np.ndarray],
    losses: dict[str, float],
) -> dict[str, float]:
    metrics = {f"loss_{name}": float(value) for name, value in losses.items()}
    for force_name in ("normal_force", "tangential_force"):
        prediction = arrays[f"{force_name}_prediction"]
        target = arrays[f"{force_name}_target"]
        absolute_error = np.abs(prediction - target)
        target_range = np.ptp(target[:, 1])
        metrics[f"{force_name}_mae_n"] = float(np.mean(absolute_error))
        metrics[f"right_{force_name}_mae_n"] = float(np.mean(absolute_error[:, 1]))
        metrics[f"right_{force_name}_normalized_mae"] = float(
            np.mean(absolute_error[:, 1]) / max(float(target_range), 1e-6)
        )
    for state_name in ("contact", "slip", "health", "stability"):
        probability = arrays[f"{state_name}_probability"]
        target = arrays[f"{state_name}_target"]
        for prefix, hand_slice in (("", slice(None)), ("right_", 1)):
            values = binary_metrics(probability[:, hand_slice], target[:, hand_slice])
            metrics.update({f"{prefix}{state_name}_{key}": value for key, value in values.items()})
    return metrics


def overfit_acceptance(metrics: dict[str, float], *, relaxed: bool) -> bool:
    f1_threshold = 0.85 if relaxed else 0.90
    force_threshold = 0.15 if relaxed else 0.10
    return bool(
        np.isfinite(list(metrics.values())).all()
        and metrics["right_contact_f1"] >= f1_threshold
        and metrics["right_slip_f1"] >= f1_threshold
        and metrics["stability_f1"] >= f1_threshold
        and metrics["right_normal_force_normalized_mae"] <= force_threshold
        and metrics["right_tangential_force_normalized_mae"] <= force_threshold
    )


@torch.no_grad()
def verify_checkpoint_reload(
    checkpoint_path: Path,
    original_model: TactileStateEstimator,
    dataset: Dataset[dict[str, Any]],
    *,
    device: torch.device,
) -> float:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    restored = TactileStateEstimator(TactileStateEstimatorConfig(**checkpoint["model_config"])).to(
        device
    )
    restored.load_state_dict(checkpoint["model_state_dict"])
    restored.eval()
    original_model.eval()
    batch = _move_batch(next(iter(DataLoader(dataset, batch_size=2, shuffle=False))), device)
    original = _forward(original_model, batch)
    reloaded = _forward(restored, batch)
    return float(torch.max(torch.abs(original.latent - reloaded.latent)).cpu())


def save_training_history(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_overfit_plot(
    path: Path,
    history: list[dict[str, float]],
    arrays: dict[str, np.ndarray],
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required to save overfit diagnostics") from exc

    time_s = arrays["time_s"]
    downsample = max(1, len(time_s) // 1400)
    selected = slice(None, None, downsample)
    figure, axes = plt.subplots(3, 2, figsize=(14, 10), constrained_layout=True)
    epochs = [row["epoch"] for row in history]
    for name in ("total", "force", "contact", "slip", "stability"):
        axes[0, 0].plot(epochs, [row[name] for row in history], label=name)
    axes[0, 0].set_yscale("symlog", linthresh=1e-3)
    axes[0, 0].set_title("Training losses")
    axes[0, 0].set_xlabel("epoch")
    axes[0, 0].legend(ncols=2, fontsize=8)

    plot_specs = (
        ("normal_force", axes[0, 1], "Right total normal force", "N"),
        ("tangential_force", axes[1, 0], "Right total tangential force", "N"),
        ("contact", axes[1, 1], "Right contact occupancy", "fraction"),
        ("slip", axes[2, 0], "Right slip occupancy", "fraction"),
        ("stability", axes[2, 1], "Right grasp stability", "probability"),
    )
    for name, axis, title, ylabel in plot_specs:
        prediction = (
            arrays[f"{name}_prediction"] if "force" in name else arrays[f"{name}_probability"]
        )
        target = arrays[f"{name}_target"]
        if prediction.ndim == 3:
            if "force" in name:
                prediction = np.sum(prediction[:, 1], axis=-1)
                target = np.sum(target[:, 1], axis=-1)
            else:
                prediction = np.mean(prediction[:, 1], axis=-1)
                target = np.mean(target[:, 1], axis=-1)
        else:
            prediction = prediction[:, 1, 0]
            target = target[:, 1, 0]
        axis.plot(time_s[selected], target[selected], color="#222222", linewidth=1.2, label="truth")
        axis.plot(
            time_s[selected],
            prediction[selected],
            color="#D1495B",
            linewidth=1.0,
            alpha=0.9,
            label="prediction",
        )
        axis.set_title(title)
        axis.set_xlabel("simulation time (s)")
        axis.set_ylabel(ylabel)
        axis.legend(fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _batch_losses(
    model: TactileStateEstimator,
    batch: dict[str, Any],
    weights: TactileStateLossWeights,
) -> dict[str, torch.Tensor]:
    estimate = _forward(model, batch)
    targets = tactile_state_targets_from_batch(batch["targets"])
    return tactile_state_multitask_loss(estimate, targets, weights)


def _forward(model: TactileStateEstimator, batch: dict[str, Any]):
    return model(
        batch["tactile_history"],
        batch["hand_position_history"],
        batch["hand_velocity_history"],
        validity_mask=batch["validity_mask"],
        tactile_delta=batch["tactile_delta"],
    )


def _move_batch(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_batch(item, device) for key, item in value.items()}
    return value


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _safe_binary_ratio(numerator: int, denominator: int, truth: np.ndarray) -> float:
    if denominator:
        return numerator / denominator
    return 1.0 if not np.any(truth) else 0.0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.torch_threads <= 0:
        raise ValueError("torch_threads must be positive")
    torch.set_num_threads(args.torch_threads)
    dataset = TactileStateDataset(
        args.input,
        TactileStateDatasetConfig(
            history_length=args.history_length,
            stride=args.stride,
            contact_release_force_threshold_n=args.contact_release_force_threshold,
            contact_onset_frames=args.contact_onset_frames,
            contact_release_frames=args.contact_release_frames,
            slip_release_speed_threshold_mps=args.slip_release_speed_threshold,
            slip_onset_frames=args.slip_onset_frames,
            slip_release_frames=args.slip_release_frames,
        ),
    )
    training_config = OverfitTrainingConfig(
        seed=args.seed,
        device=args.device,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        gradient_clip_norm=args.gradient_clip_norm,
        probe_window_count=args.probe_window_count,
        probe_steps=args.probe_steps,
        log_every=args.log_every,
        rare_finger_positive_boost=args.rare_finger_positive_boost,
        rare_finger_transition_boost=args.rare_finger_transition_boost,
        transition_lookback=args.transition_lookback,
    )
    loss_weights = TactileStateLossWeights(
        force=args.force_loss_weight,
        contact=args.contact_loss_weight,
        slip=args.slip_loss_weight,
        sensor_health=args.health_loss_weight,
        stability=args.stability_loss_weight,
        contact_positive_weights=tuple(args.contact_positive_weights),
        slip_positive_weights=tuple(args.slip_positive_weights),
        focal_gamma=args.focal_gamma,
    )
    model_config = TactileStateEstimatorConfig(dropout=0.0)
    report = run_overfit_experiment(
        dataset,
        model_config,
        training_config,
        loss_weights,
        args.output_dir,
    )
    full_metrics = report["full_trajectory"]["final_metrics"]
    print(
        "Final: "
        f"right Fn NMAE={full_metrics['right_normal_force_normalized_mae']:.4f}, "
        f"Ft NMAE={full_metrics['right_tangential_force_normalized_mae']:.4f}, "
        f"contact F1={full_metrics['right_contact_f1']:.4f}, "
        f"slip F1={full_metrics['right_slip_f1']:.4f}, "
        f"stability F1={full_metrics['stability_f1']:.4f}"
    )
    print(f"Checkpoint reload max error={report['checkpoint_reload_max_abs_error']:.3e}")
    print(f"Single-trajectory overfit passed={report['passed']}")
    print(json.dumps(report["artifacts"], indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
