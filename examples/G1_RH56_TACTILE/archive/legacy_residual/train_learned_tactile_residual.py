# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Train a small learned tactile residual controller from replay teacher logs."""

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np


EXAMPLE_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = EXAMPLE_DIR.parents[1]
for import_path in (REPO_ROOT, EXAMPLE_DIR):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from learned_tactile_residual import (  # noqa: E402
    LearnedTactileResidualConfig,
    TactileResidualMLP,
    build_learned_residual_features,
    require_torch,
    save_learned_residual_checkpoint,
)
from replay_adapter import NpzReplayAdapter  # noqa: E402
from tactile_history import TactileHistoryBuffer  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="examples/G1_RH56_TACTILE/outputs/demo_replay.npz",
    )
    parser.add_argument(
        "--teacher-log",
        default="examples/G1_RH56_TACTILE/outputs/replay_log.npz",
    )
    parser.add_argument(
        "--output",
        default="examples/G1_RH56_TACTILE/outputs/learned_tactile_residual.pt",
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-hidden-layers", type=int, default=2)
    parser.add_argument("--history-length", type=int, default=10)
    parser.add_argument("--residual-output-scale", type=float, default=0.03)
    parser.add_argument("--gate-loss-weight", type=float, default=0.1)
    parser.add_argument("--smooth-loss-weight", type=float, default=0.01)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--language-instruction",
        default="pick up the object without slipping",
    )
    return parser.parse_args()


def teacher_action_at(log: np.lib.npyio.NpzFile, step: int) -> dict[str, np.ndarray]:
    return {
        "left_hand_joints": log["base_left_hand_joints"][step : step + 1].astype(np.float32),
        "right_hand_joints": log["base_right_hand_joints"][step : step + 1].astype(np.float32),
    }


def build_dataset(
    replay: NpzReplayAdapter,
    teacher_log: np.lib.npyio.NpzFile,
    config: LearnedTactileResidualConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    steps = min(
        len(replay),
        len(teacher_log["residual_left_hand_joints"]),
        len(teacher_log["residual_right_hand_joints"]),
    )
    history = TactileHistoryBuffer(history_length=config.history_length)
    features = []
    residual_targets = []
    gate_targets = []

    for step in range(steps):
        observation = replay.get_observation(step)
        base_action = teacher_action_at(teacher_log, step)
        feature, _ = build_learned_residual_features(observation, base_action, history, config)
        features.append(feature[0])
        left_residual = teacher_log["residual_left_hand_joints"][step, 0]
        right_residual = teacher_log["residual_right_hand_joints"][step, 0]
        residual_targets.append(np.concatenate([left_residual, right_residual], axis=-1))
        gate_targets.append(
            np.asarray(
                [
                    teacher_log["left_contact_gate"][step],
                    teacher_log["right_contact_gate"][step],
                ],
                dtype=np.float32,
            )
        )

    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(residual_targets, dtype=np.float32),
        np.asarray(gate_targets, dtype=np.float32),
    )


def train_model(
    features: np.ndarray,
    residual_targets: np.ndarray,
    gate_targets: np.ndarray,
    config: LearnedTactileResidualConfig,
    args: argparse.Namespace,
) -> tuple[Any, dict[str, float]]:
    torch, nn = require_torch()
    device = torch.device(args.device)
    model = TactileResidualMLP.build(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    residual_y = torch.as_tensor(residual_targets, dtype=torch.float32, device=device)
    gate_y = torch.as_tensor(gate_targets, dtype=torch.float32, device=device)

    last_metrics: dict[str, float] = {}
    model.train()
    for epoch in range(args.epochs):
        optimizer.zero_grad(set_to_none=True)
        output = model(x)
        residual_pred = torch.tanh(output[:, : 2 * config.hand_dim]) * config.residual_output_scale
        gate_pred = torch.sigmoid(output[:, 2 * config.hand_dim :])

        residual_loss = nn.functional.mse_loss(residual_pred, residual_y)
        gate_loss = nn.functional.mse_loss(gate_pred, gate_y)
        if len(residual_pred) > 1:
            smooth_loss = nn.functional.mse_loss(residual_pred[1:], residual_pred[:-1])
        else:
            smooth_loss = torch.zeros((), dtype=torch.float32, device=device)
        loss = (
            residual_loss
            + args.gate_loss_weight * gate_loss
            + args.smooth_loss_weight * smooth_loss
        )
        loss.backward()
        optimizer.step()

        last_metrics = {
            "epoch": float(epoch + 1),
            "loss": float(loss.detach().cpu()),
            "residual_loss": float(residual_loss.detach().cpu()),
            "gate_loss": float(gate_loss.detach().cpu()),
            "smooth_loss": float(smooth_loss.detach().cpu()),
        }

    model.eval()
    return model, last_metrics


def main() -> None:
    args = parse_args()
    config = LearnedTactileResidualConfig(
        hidden_dim=args.hidden_dim,
        num_hidden_layers=args.num_hidden_layers,
        history_length=args.history_length,
        residual_output_scale=args.residual_output_scale,
    )
    replay = NpzReplayAdapter(Path(args.input), language_instruction=args.language_instruction)
    teacher_log = np.load(args.teacher_log, allow_pickle=False)
    features, residual_targets, gate_targets = build_dataset(replay, teacher_log, config)
    model, metrics = train_model(features, residual_targets, gate_targets, config, args)
    output = save_learned_residual_checkpoint(
        args.output,
        model,
        config,
        metadata={
            "teacher_log": args.teacher_log,
            "input": args.input,
            "steps": int(len(features)),
            "final_metrics": metrics,
        },
    )
    print(f"Saved learned tactile residual checkpoint to {output}")
    print(metrics)


if __name__ == "__main__":
    main()
