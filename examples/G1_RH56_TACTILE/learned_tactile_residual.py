# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small learned tactile residual controller for G1 + RH56DFTP prototyping."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tactile_history import TactileHistoryBuffer


HAND_ACTION_KEYS = ("left_hand_joints", "right_hand_joints")
TACTILE_KEYS = ("left_tactile", "right_tactile")
HISTORY_FEATURE_KEYS = (
    "current_force",
    "mean_force",
    "force_delta",
    "force_slope",
    "force_std",
    "history_size",
)


@dataclass(frozen=True)
class LearnedTactileResidualConfig:
    tactile_dim: int = 16
    hand_dim: int = 6
    history_feature_dim: int = len(HISTORY_FEATURE_KEYS)
    hidden_dim: int = 128
    num_hidden_layers: int = 2
    history_length: int = 10
    residual_output_scale: float = 0.03
    gate_temperature: float = 1.0

    @property
    def input_dim(self) -> int:
        tactile = 2 * self.tactile_dim
        history = 2 * self.history_feature_dim
        hand_state = 2 * self.hand_dim
        base_action = 2 * self.hand_dim
        validity = 2
        return tactile + history + hand_state + base_action + validity

    @property
    def output_dim(self) -> int:
        return 2 * self.hand_dim + 2


def require_torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise ImportError("PyTorch is required for learned tactile residual control.") from exc
    return torch, nn


def latest_state_vector(
    observation: dict[str, Any],
    key: str,
    *,
    dim: int,
) -> np.ndarray:
    value = np.asarray(observation["state"][key], dtype=np.float32)
    if value.ndim != 3:
        raise ValueError(f"state.{key} must have shape (B, T, D), got {value.shape}")
    latest = value[:, -1, :]
    if latest.shape[-1] != dim:
        raise ValueError(f"state.{key} expected dim {dim}, got {latest.shape[-1]}")
    if not np.all(np.isfinite(latest)):
        latest = np.zeros_like(latest, dtype=np.float32)
    return latest.astype(np.float32, copy=False)


def current_base_action(base_action: dict[str, np.ndarray], key: str, *, dim: int) -> np.ndarray:
    value = np.asarray(base_action[key], dtype=np.float32)
    if value.ndim != 3:
        raise ValueError(f"base_action[{key}] must have shape (B, H, D), got {value.shape}")
    current = value[:, 0, :]
    if current.shape[-1] != dim:
        raise ValueError(f"base_action[{key}] expected dim {dim}, got {current.shape[-1]}")
    return current.astype(np.float32, copy=False)


def history_feature_vector(
    history: TactileHistoryBuffer,
    tactile_key: str,
    *,
    batch_size: int,
    history_length: int,
) -> np.ndarray:
    if not history.last_validity[tactile_key]:
        return np.zeros((batch_size, len(HISTORY_FEATURE_KEYS)), dtype=np.float32)

    features = history.features(tactile_key)
    values = []
    for key in HISTORY_FEATURE_KEYS:
        value = np.asarray(features[key], dtype=np.float32).reshape(batch_size, 1)
        if key == "history_size":
            value = value / float(history_length)
        values.append(value)
    return np.concatenate(values, axis=-1).astype(np.float32, copy=False)


def build_learned_residual_features(
    observation: dict[str, Any],
    base_action: dict[str, np.ndarray],
    history: TactileHistoryBuffer,
    config: LearnedTactileResidualConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Append tactile history and build one feature vector per batch element."""
    validity = history.append(observation)
    left_tactile = latest_state_vector(observation, "left_tactile", dim=config.tactile_dim)
    right_tactile = latest_state_vector(observation, "right_tactile", dim=config.tactile_dim)
    left_hand = latest_state_vector(observation, "left_hand_joints", dim=config.hand_dim)
    right_hand = latest_state_vector(observation, "right_hand_joints", dim=config.hand_dim)
    left_base = current_base_action(base_action, "left_hand_joints", dim=config.hand_dim)
    right_base = current_base_action(base_action, "right_hand_joints", dim=config.hand_dim)

    batch_size = left_tactile.shape[0]
    left_history = history_feature_vector(
        history,
        "left_tactile",
        batch_size=batch_size,
        history_length=config.history_length,
    )
    right_history = history_feature_vector(
        history,
        "right_tactile",
        batch_size=batch_size,
        history_length=config.history_length,
    )
    valid_flags = np.asarray(
        [[float(validity["left_tactile"]), float(validity["right_tactile"])]],
        dtype=np.float32,
    )
    if batch_size > 1:
        valid_flags = np.repeat(valid_flags, batch_size, axis=0)

    features = np.concatenate(
        [
            np.abs(left_tactile),
            np.abs(right_tactile),
            left_history,
            right_history,
            left_hand,
            right_hand,
            left_base,
            right_base,
            valid_flags,
        ],
        axis=-1,
    ).astype(np.float32, copy=False)
    diagnostics = {
        "left_valid": bool(validity["left_tactile"]),
        "right_valid": bool(validity["right_tactile"]),
        "feature_dim": int(features.shape[-1]),
    }
    return features, diagnostics


class TactileResidualMLP:
    """Factory wrapper for a PyTorch MLP module."""

    @staticmethod
    def build(config: LearnedTactileResidualConfig):
        torch, nn = require_torch()
        layers = []
        input_dim = config.input_dim
        for _ in range(config.num_hidden_layers):
            layers.extend([nn.Linear(input_dim, config.hidden_dim), nn.ReLU()])
            input_dim = config.hidden_dim
        layers.append(nn.Linear(input_dim, config.output_dim))
        model = nn.Sequential(*layers)
        del torch
        return model


class LearnedTactileResidualController:
    """MLP residual controller with the same call interface as the rule controller."""

    def __init__(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        config: LearnedTactileResidualConfig | None = None,
        device: str = "cpu",
    ):
        torch, _ = require_torch()
        self.torch = torch
        self.device = torch.device(device)
        self.config = config or LearnedTactileResidualConfig()
        self.model = TactileResidualMLP.build(self.config).to(self.device)
        self.history = TactileHistoryBuffer(history_length=self.config.history_length)
        self.latest_gates = {"left_hand_joints": 0.0, "right_hand_joints": 0.0}
        self.latest_features: np.ndarray | None = None
        if checkpoint_path is not None:
            self.load(checkpoint_path)
        self.model.eval()

    def load(self, checkpoint_path: str | Path) -> None:
        checkpoint = self.torch.load(checkpoint_path, map_location=self.device)
        config = checkpoint.get("config")
        if config is not None:
            self.config = LearnedTactileResidualConfig(**config)
            self.model = TactileResidualMLP.build(self.config).to(self.device)
            self.history = TactileHistoryBuffer(history_length=self.config.history_length)
        self.model.load_state_dict(checkpoint["model_state_dict"])

    def __call__(
        self,
        observation: dict[str, Any],
        base_action: dict[str, np.ndarray],
        base_info: dict[str, Any],
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        del base_info
        features, diagnostics = build_learned_residual_features(
            observation,
            base_action,
            self.history,
            self.config,
        )
        self.latest_features = features.copy()
        with self.torch.no_grad():
            inputs = self.torch.as_tensor(features, dtype=self.torch.float32, device=self.device)
            outputs = self.model(inputs).detach().cpu().numpy().astype(np.float32)

        residual_raw = np.tanh(outputs[:, : 2 * self.config.hand_dim])
        residual = residual_raw * self.config.residual_output_scale
        gate_logits = outputs[:, 2 * self.config.hand_dim :]
        gates = 1.0 / (1.0 + np.exp(-gate_logits / self.config.gate_temperature))

        left_valid = diagnostics["left_valid"]
        right_valid = diagnostics["right_valid"]
        if not left_valid:
            residual[:, : self.config.hand_dim] = 0.0
            gates[:, 0] = 0.0
        if not right_valid:
            residual[:, self.config.hand_dim :] = 0.0
            gates[:, 1] = 0.0

        residual_action = {
            "left_hand_joints": self._expand_like(
                residual[:, : self.config.hand_dim],
                base_action["left_hand_joints"],
            ),
            "right_hand_joints": self._expand_like(
                residual[:, self.config.hand_dim :],
                base_action["right_hand_joints"],
            ),
        }
        self.latest_gates = {
            "left_hand_joints": float(np.mean(gates[:, 0])),
            "right_hand_joints": float(np.mean(gates[:, 1])),
        }
        diagnostics.update(
            {
                "controller": "learned_tactile_residual",
                "left_gate": self.latest_gates["left_hand_joints"],
                "right_gate": self.latest_gates["right_hand_joints"],
                "residual_output_scale": self.config.residual_output_scale,
            }
        )
        return residual_action, diagnostics

    @staticmethod
    def _expand_like(current: np.ndarray, action: np.ndarray) -> np.ndarray:
        expanded = np.repeat(current[:, None, :], action.shape[1], axis=1)
        return expanded.astype(action.dtype, copy=False)

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        del options
        self.history.reset()
        self.latest_gates = {"left_hand_joints": 0.0, "right_hand_joints": 0.0}
        self.latest_features = None
        return {"controller": "learned_tactile_residual", "state": "reset"}


class LearnedBilateralContactGate:
    """Expose the learned controller's independent gates to the policy wrapper."""

    def __init__(self, controller: LearnedTactileResidualController):
        self.controller = controller

    def __call__(
        self,
        observation: dict[str, Any],
        base_action: dict[str, np.ndarray],
        base_info: dict[str, Any],
    ) -> dict[str, float]:
        del observation, base_action, base_info
        return dict(self.controller.latest_gates)


def save_learned_residual_checkpoint(
    path: str | Path,
    model: Any,
    config: LearnedTactileResidualConfig,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    torch, _ = require_torch()
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "metadata": metadata or {},
        },
        output,
    )
    return output
