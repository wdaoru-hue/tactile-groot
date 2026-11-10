# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Analyze every RH56 finger from a trained tactile-state checkpoint."""

from __future__ import annotations

import argparse
from dataclasses import fields
import os
from pathlib import Path


os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import numpy as np
from tactile_state_analysis import (
    FINGER_NAMES,
    calculate_per_finger_metrics,
    calculate_per_finger_phase_metrics,
    save_metric_rows_csv,
    save_per_finger_force_traces,
    save_per_finger_phase_plot,
    save_per_finger_report,
    save_per_finger_summary_plot,
)
from tactile_state_dataset import TactileStateDataset, TactileStateDatasetConfig
from tactile_state_estimator import (
    TactileStateEstimator,
    TactileStateEstimatorConfig,
    TactileStateLossWeights,
)
import torch
from train_tactile_state_overfit import evaluate_model


EXAMPLE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = EXAMPLE_DIR / "outputs" / "tactile_state_overfit_v1"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_OUTPUT_DIR / "trajectory.npz")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "tactile_state_estimator_overfit.pt",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=4)
    return parser.parse_args(argv)


def run_analysis(args: argparse.Namespace) -> dict[str, Path]:
    if args.batch_size <= 0 or args.torch_threads <= 0:
        raise ValueError("batch_size and torch_threads must be positive")
    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model_config = TactileStateEstimatorConfig(**checkpoint["model_config"])
    dataset_config = _load_dataclass_config(
        TactileStateDatasetConfig,
        checkpoint.get("dataset_config", {}),
    )
    loss_weights = _load_dataclass_config(
        TactileStateLossWeights,
        checkpoint.get("loss_weights", {}),
    )
    dataset = TactileStateDataset(args.input, dataset_config)
    model = TactileStateEstimator(model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    evaluation = evaluate_model(
        model,
        dataset,
        device=device,
        batch_size=args.batch_size,
        loss_weights=loss_weights,
        retain_predictions=True,
    )
    arrays = evaluation["predictions"]

    with np.load(args.input, allow_pickle=False) as trajectory:
        phase_names = tuple(str(name) for name in trajectory["phase_names"])
        trajectory_phase_index = np.asarray(trajectory["phase_index"], dtype=np.int64)
    frame_index = np.asarray(arrays["frame_index"], dtype=np.int64)
    phase_index = trajectory_phase_index[frame_index]

    finger_rows = calculate_per_finger_metrics(arrays)
    phase_rows = calculate_per_finger_phase_metrics(arrays, phase_index, phase_names)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "finger_csv": save_metric_rows_csv(
            args.output_dir / "per_finger_metrics.csv",
            finger_rows,
        ),
        "phase_csv": save_metric_rows_csv(
            args.output_dir / "per_finger_phase_metrics.csv",
            phase_rows,
        ),
        "report": save_per_finger_report(
            args.output_dir / "per_finger_analysis.json",
            overall_metrics=evaluation["metrics"],
            finger_rows=finger_rows,
            phase_rows=phase_rows,
            metadata={
                "trajectory": str(args.input.resolve()),
                "checkpoint": str(args.checkpoint.resolve()),
                "window_count": len(dataset),
                "phase_names": phase_names,
            },
        ),
        "summary_plot": save_per_finger_summary_plot(
            args.output_dir / "per_finger_summary.png",
            finger_rows,
        ),
        "phase_plot": save_per_finger_phase_plot(
            args.output_dir / "per_finger_phase_heatmap.png",
            phase_rows,
            phase_names,
        ),
        "force_traces": save_per_finger_force_traces(
            args.output_dir / "per_finger_force_traces.png",
            arrays,
        ),
    }
    _print_right_hand_table(finger_rows)
    return outputs


def _load_dataclass_config(config_type, values: dict):
    valid_names = {field.name for field in fields(config_type)}
    return config_type(**{key: value for key, value in values.items() if key in valid_names})


def _print_right_hand_table(rows: list[dict]) -> None:
    print("finger   Fn_MAE   Ft_MAE   contact_F1   slip_F1   contact+/slip+")
    for finger_name in FINGER_NAMES:
        row = next(row for row in rows if row["side"] == "right" and row["finger"] == finger_name)
        print(
            f"{finger_name:<7} "
            f"{row['normal_force_mae_n']:>7.4f} "
            f"{row['tangential_force_mae_n']:>8.4f} "
            f"{row['contact_f1']:>12.4f} "
            f"{row['slip_f1']:>9.4f} "
            f"{row['contact_positive_count']:>8}/{row['slip_positive_count']}"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    outputs = run_analysis(args)
    for name, path in outputs.items():
        print(f"Saved {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
