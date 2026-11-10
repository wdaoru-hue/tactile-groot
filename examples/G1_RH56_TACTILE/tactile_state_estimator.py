# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Reliability-aware bilateral tactile state estimation network."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class TactileStateEstimatorConfig:
    """Dimensions and capacity of the shared bilateral state estimator."""

    hand_count: int = 2
    tactile_dim: int = 16
    hand_state_dim: int = 6
    finger_count: int = 5
    frame_hidden_dim: int = 64
    frame_dim: int = 32
    tcn_channels: tuple[int, ...] = (64, 64, 64, 64)
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    kernel_size: int = 3
    latent_dim: int = 64
    head_hidden_dim: int = 64
    dropout: float = 0.1
    min_force_log_variance: float = -6.0
    max_force_log_variance: float = 3.0

    def __post_init__(self) -> None:
        positive_values = (
            self.hand_count,
            self.tactile_dim,
            self.hand_state_dim,
            self.finger_count,
            self.frame_hidden_dim,
            self.frame_dim,
            self.kernel_size,
            self.latent_dim,
            self.head_hidden_dim,
        )
        if any(value <= 0 for value in positive_values):
            raise ValueError("Tactile state estimator dimensions must be positive")
        if self.hand_count != 2:
            raise ValueError("The bilateral estimator expects exactly two hands")
        if not self.tcn_channels or len(self.tcn_channels) != len(self.dilations):
            raise ValueError("tcn_channels and dilations must be non-empty and have equal length")
        if any(channel <= 0 for channel in self.tcn_channels):
            raise ValueError("TCN channel dimensions must be positive")
        if any(dilation <= 0 for dilation in self.dilations):
            raise ValueError("TCN dilations must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.min_force_log_variance >= self.max_force_log_variance:
            raise ValueError("force log-variance bounds are invalid")

    @property
    def frame_input_dim(self) -> int:
        # tactile, tactile delta, channel-validity mask, q, dq
        return 3 * self.tactile_dim + 2 * self.hand_state_dim

    @property
    def receptive_field(self) -> int:
        # Each residual block contains two convolutions at the same dilation.
        return 1 + 2 * (self.kernel_size - 1) * sum(self.dilations)


@dataclass
class TactileStateEstimate:
    """Bilateral current-state estimates and the causal latent sequence."""

    latent: torch.Tensor
    latent_sequence: torch.Tensor
    normal_force: torch.Tensor
    tangential_force: torch.Tensor
    force_log_variance: torch.Tensor
    contact_logits: torch.Tensor
    slip_logits: torch.Tensor
    sensor_health_logits: torch.Tensor
    stability_logits: torch.Tensor
    valid_fraction: torch.Tensor

    @property
    def contact_probability(self) -> torch.Tensor:
        return torch.sigmoid(self.contact_logits)

    @property
    def slip_probability(self) -> torch.Tensor:
        return torch.sigmoid(self.slip_logits)

    @property
    def sensor_health_probability(self) -> torch.Tensor:
        return torch.sigmoid(self.sensor_health_logits)

    @property
    def stability_probability(self) -> torch.Tensor:
        """Return auxiliary stability evidence, not the final grasp-state label."""

        return torch.sigmoid(self.stability_logits)

    @property
    def force_uncertainty(self) -> torch.Tensor:
        """Return one standard deviation for normal/tangential force per finger."""

        return torch.exp(0.5 * self.force_log_variance)


@dataclass(frozen=True)
class TactileStateTargets:
    """Optional labels used by the multi-task supervised objective."""

    normal_force: torch.Tensor | None = None
    tangential_force: torch.Tensor | None = None
    contact: torch.Tensor | None = None
    slip: torch.Tensor | None = None
    sensor_health: torch.Tensor | None = None
    stability: torch.Tensor | None = None
    finger_mask: torch.Tensor | None = None
    channel_mask: torch.Tensor | None = None


@dataclass(frozen=True)
class TactileStateLossWeights:
    force: float = 1.0
    contact: float = 0.5
    slip: float = 1.0
    sensor_health: float = 0.5
    stability: float = 0.5
    contact_positive_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0)
    slip_positive_weights: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0)
    focal_gamma: float = 0.0

    def __post_init__(self) -> None:
        scalar_weights = (
            self.force,
            self.contact,
            self.slip,
            self.sensor_health,
            self.stability,
            self.focal_gamma,
        )
        if any(value < 0 for value in scalar_weights):
            raise ValueError("Tactile state loss weights must be non-negative")
        for name, values in (
            ("contact_positive_weights", self.contact_positive_weights),
            ("slip_positive_weights", self.slip_positive_weights),
        ):
            if not values or any(value <= 0 for value in values):
                raise ValueError(f"{name} must contain positive values")


class CausalConv1d(nn.Module):
    """One-dimensional convolution whose output at t only uses inputs up to t."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        dilation: int,
    ) -> None:
        super().__init__()
        self.left_context = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=self.left_context,
            dilation=dilation,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.conv(inputs)
        if self.left_context:
            outputs = outputs[..., : -self.left_context]
        return outputs


class PerStepLayerNorm(nn.Module):
    """Normalize channels independently at every time step without future leakage."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.norm(inputs.transpose(1, 2)).transpose(1, 2)


class CausalResidualBlock(nn.Module):
    """Two causal dilated convolutions with per-step normalization and a skip path."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )
        self.norm1 = PerStepLayerNorm(out_channels)
        self.conv2 = CausalConv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )
        self.norm2 = PerStepLayerNorm(out_channels)
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.skip(inputs)
        outputs = self.dropout(self.activation(self.norm1(self.conv1(inputs))))
        outputs = self.dropout(self.norm2(self.conv2(outputs)))
        return self.activation(outputs + residual)


class TactileStateHeads(nn.Module):
    """Multi-task physical-state and reliability heads shared by both hands."""

    def __init__(self, config: TactileStateEstimatorConfig) -> None:
        super().__init__()
        self.config = config
        self.trunk = nn.Sequential(
            nn.LayerNorm(config.latent_dim),
            nn.Linear(config.latent_dim, config.head_hidden_dim),
            nn.SiLU(),
        )
        self.force_head = nn.Linear(config.head_hidden_dim, 2 * config.finger_count)
        self.force_log_variance_head = nn.Linear(
            config.head_hidden_dim,
            2 * config.finger_count,
        )
        self.contact_head = nn.Linear(config.head_hidden_dim, config.finger_count)
        self.slip_head = nn.Linear(config.head_hidden_dim, config.finger_count)
        self.sensor_health_head = nn.Linear(config.head_hidden_dim, config.tactile_dim)
        self.stability_head = nn.Linear(config.head_hidden_dim, 1)

    def forward(self, latent: torch.Tensor, *, batch_size: int) -> dict[str, torch.Tensor]:
        config = self.config
        features = self.trunk(latent)
        force = F.softplus(self.force_head(features)).view(
            batch_size,
            config.hand_count,
            2,
            config.finger_count,
        )
        force_log_variance = (
            self.force_log_variance_head(features)
            .view_as(force)
            .clamp(
                min=config.min_force_log_variance,
                max=config.max_force_log_variance,
            )
        )
        return {
            "normal_force": force[:, :, 0],
            "tangential_force": force[:, :, 1],
            "force_log_variance": force_log_variance,
            "contact_logits": self.contact_head(features).view(
                batch_size,
                config.hand_count,
                config.finger_count,
            ),
            "slip_logits": self.slip_head(features).view(
                batch_size,
                config.hand_count,
                config.finger_count,
            ),
            "sensor_health_logits": self.sensor_health_head(features).view(
                batch_size,
                config.hand_count,
                config.tactile_dim,
            ),
            "stability_logits": self.stability_head(features).view(
                batch_size,
                config.hand_count,
                1,
            ),
        }


class TactileStateEstimator(nn.Module):
    """Encode independent left/right histories with one shared causal network.

    Inputs use the shape ``(batch, hand=2, history, feature)``. The network does
    not consume nominal actions and does not produce residual actions.
    """

    def __init__(self, config: TactileStateEstimatorConfig | None = None) -> None:
        super().__init__()
        self.config = config or TactileStateEstimatorConfig()
        config = self.config
        self.frame_encoder = nn.Sequential(
            nn.LayerNorm(config.frame_input_dim),
            nn.Linear(config.frame_input_dim, config.frame_hidden_dim),
            nn.SiLU(),
            nn.Linear(config.frame_hidden_dim, config.frame_dim),
        )

        blocks = []
        in_channels = config.frame_dim
        for out_channels, dilation in zip(config.tcn_channels, config.dilations, strict=True):
            blocks.append(
                CausalResidualBlock(
                    in_channels,
                    out_channels,
                    kernel_size=config.kernel_size,
                    dilation=dilation,
                    dropout=config.dropout,
                )
            )
            in_channels = out_channels
        self.temporal_encoder = nn.Sequential(*blocks)
        self.latent_projection = nn.Sequential(
            nn.Linear(in_channels, config.latent_dim),
            nn.LayerNorm(config.latent_dim),
        )
        self.heads = TactileStateHeads(config)

    def forward(
        self,
        tactile_history: torch.Tensor,
        hand_position_history: torch.Tensor,
        hand_velocity_history: torch.Tensor,
        *,
        validity_mask: torch.Tensor | None = None,
        tactile_delta: torch.Tensor | None = None,
    ) -> TactileStateEstimate:
        frame_inputs, valid_mask = self._prepare_inputs(
            tactile_history,
            hand_position_history,
            hand_velocity_history,
            validity_mask=validity_mask,
            tactile_delta=tactile_delta,
        )
        batch_size, hand_count, history_length, _ = frame_inputs.shape
        merged = frame_inputs.reshape(batch_size * hand_count, history_length, -1)
        frame_features = self.frame_encoder(merged)
        temporal_features = self.temporal_encoder(frame_features.transpose(1, 2))
        latent_sequence = self.latent_projection(temporal_features.transpose(1, 2)).view(
            batch_size,
            hand_count,
            history_length,
            self.config.latent_dim,
        )
        latent = latent_sequence[:, :, -1]
        head_outputs = self.heads(
            latent.reshape(batch_size * hand_count, self.config.latent_dim),
            batch_size=batch_size,
        )
        return TactileStateEstimate(
            latent=latent,
            latent_sequence=latent_sequence,
            valid_fraction=valid_mask.mean(dim=(-1, -2)),
            **head_outputs,
        )

    def _prepare_inputs(
        self,
        tactile_history: torch.Tensor,
        hand_position_history: torch.Tensor,
        hand_velocity_history: torch.Tensor,
        *,
        validity_mask: torch.Tensor | None,
        tactile_delta: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        config = self.config
        self._validate_history(
            "tactile_history",
            tactile_history,
            feature_dim=config.tactile_dim,
        )
        self._validate_history(
            "hand_position_history",
            hand_position_history,
            feature_dim=config.hand_state_dim,
            prefix=tactile_history.shape[:3],
        )
        self._validate_history(
            "hand_velocity_history",
            hand_velocity_history,
            feature_dim=config.hand_state_dim,
            prefix=tactile_history.shape[:3],
        )
        if not torch.isfinite(hand_position_history).all():
            raise ValueError("hand_position_history contains non-finite values")
        if not torch.isfinite(hand_velocity_history).all():
            raise ValueError("hand_velocity_history contains non-finite values")

        finite_tactile = torch.isfinite(tactile_history)
        if validity_mask is None:
            valid_mask = finite_tactile
        else:
            self._validate_history(
                "validity_mask",
                validity_mask,
                feature_dim=config.tactile_dim,
                prefix=tactile_history.shape[:3],
                require_floating=False,
            )
            valid_mask = finite_tactile & torch.isfinite(validity_mask) & (validity_mask > 0)
        valid_mask_float = valid_mask.to(dtype=tactile_history.dtype)
        safe_tactile = torch.where(valid_mask, tactile_history, torch.zeros_like(tactile_history))

        if tactile_delta is None:
            safe_delta = torch.zeros_like(safe_tactile)
            pair_valid = valid_mask[:, :, 1:] & valid_mask[:, :, :-1]
            safe_delta[:, :, 1:] = (
                safe_tactile[:, :, 1:] - safe_tactile[:, :, :-1]
            ) * pair_valid.to(dtype=tactile_history.dtype)
        else:
            self._validate_history(
                "tactile_delta",
                tactile_delta,
                feature_dim=config.tactile_dim,
                prefix=tactile_history.shape[:3],
            )
            delta_valid = valid_mask & torch.isfinite(tactile_delta)
            safe_delta = torch.where(delta_valid, tactile_delta, torch.zeros_like(tactile_delta))

        return (
            torch.cat(
                [
                    safe_tactile,
                    safe_delta,
                    valid_mask_float,
                    hand_position_history,
                    hand_velocity_history,
                ],
                dim=-1,
            ),
            valid_mask_float,
        )

    def _validate_history(
        self,
        name: str,
        value: torch.Tensor,
        *,
        feature_dim: int,
        prefix: torch.Size | tuple[int, ...] | None = None,
        require_floating: bool = True,
    ) -> None:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if value.ndim != 4:
            raise ValueError(f"{name} must have shape (B, 2, H, D), got {tuple(value.shape)}")
        if value.shape[1] != self.config.hand_count or value.shape[-1] != feature_dim:
            raise ValueError(
                f"{name} must have shape (B, {self.config.hand_count}, H, {feature_dim}), "
                f"got {tuple(value.shape)}"
            )
        if value.shape[2] == 0:
            raise ValueError(f"{name} history must contain at least one frame")
        if prefix is not None and tuple(value.shape[:3]) != tuple(prefix):
            raise ValueError(f"{name} history prefix must match {tuple(prefix)}")
        if require_floating and not value.is_floating_point():
            raise TypeError(f"{name} must use a floating-point dtype")


def tactile_state_multitask_loss(
    estimate: TactileStateEstimate,
    targets: TactileStateTargets,
    weights: TactileStateLossWeights | None = None,
) -> dict[str, torch.Tensor]:
    """Compute available supervised losses and return each term plus ``total``."""

    weights = weights or TactileStateLossWeights()
    losses: dict[str, torch.Tensor] = {}
    total = estimate.latent.sum() * 0.0

    if targets.normal_force is not None or targets.tangential_force is not None:
        if targets.normal_force is None or targets.tangential_force is None:
            raise ValueError("normal and tangential force targets must be provided together")
        force_target = torch.stack([targets.normal_force, targets.tangential_force], dim=2)
        force_prediction = torch.stack(
            [estimate.normal_force, estimate.tangential_force],
            dim=2,
        )
        force_nll = 0.5 * (
            torch.exp(-estimate.force_log_variance) * (force_prediction - force_target).square()
            + estimate.force_log_variance
        )
        force_mask = None if targets.finger_mask is None else targets.finger_mask.unsqueeze(2)
        losses["force"] = _masked_mean(force_nll, force_mask)
        total = total + weights.force * losses["force"]

    for name, logits, target, weight, mask in (
        (
            "contact",
            estimate.contact_logits,
            targets.contact,
            weights.contact,
            targets.finger_mask,
        ),
        ("slip", estimate.slip_logits, targets.slip, weights.slip, targets.finger_mask),
        (
            "sensor_health",
            estimate.sensor_health_logits,
            targets.sensor_health,
            weights.sensor_health,
            targets.channel_mask,
        ),
        (
            "stability",
            estimate.stability_logits,
            targets.stability,
            weights.stability,
            None,
        ),
    ):
        if target is None:
            continue
        if name in ("contact", "slip"):
            positive_weights = (
                weights.contact_positive_weights
                if name == "contact"
                else weights.slip_positive_weights
            )
            element_loss = _binary_focal_loss(
                logits,
                target,
                positive_weights=positive_weights,
                gamma=weights.focal_gamma,
            )
        else:
            element_loss = F.binary_cross_entropy_with_logits(
                logits,
                target.to(dtype=logits.dtype),
                reduction="none",
            )
        losses[name] = _masked_mean(element_loss, mask)
        total = total + weight * losses[name]

    if not losses:
        raise ValueError("At least one tactile state target is required")
    losses["total"] = total
    return losses


def _masked_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    expanded_mask = mask.to(device=values.device, dtype=values.dtype)
    expanded_mask = torch.broadcast_to(expanded_mask, values.shape)
    denominator = expanded_mask.sum().clamp_min(1.0)
    return (values * expanded_mask).sum() / denominator


def _binary_focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    positive_weights: tuple[float, ...],
    gamma: float,
) -> torch.Tensor:
    if len(positive_weights) != logits.shape[-1]:
        raise ValueError(
            f"Expected {logits.shape[-1]} positive weights, got {len(positive_weights)}"
        )
    target = target.to(dtype=logits.dtype)
    positive_weight = logits.new_tensor(positive_weights)
    loss = F.binary_cross_entropy_with_logits(
        logits,
        target,
        pos_weight=positive_weight,
        reduction="none",
    )
    if gamma > 0:
        probability = torch.sigmoid(logits)
        probability_true = probability * target + (1.0 - probability) * (1.0 - target)
        loss = loss * (1.0 - probability_true).pow(gamma)
    return loss
