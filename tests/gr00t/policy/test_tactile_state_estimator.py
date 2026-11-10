# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys

import pytest


torch = pytest.importorskip("torch")

EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from tactile_state_estimator import (  # noqa: E402
    TactileStateEstimator,
    TactileStateEstimatorConfig,
    TactileStateLossWeights,
    TactileStateTargets,
    _binary_focal_loss,
    tactile_state_multitask_loss,
)


def small_config() -> TactileStateEstimatorConfig:
    return TactileStateEstimatorConfig(
        frame_hidden_dim=16,
        frame_dim=12,
        tcn_channels=(16, 16, 16),
        dilations=(1, 2, 4),
        latent_dim=10,
        head_hidden_dim=12,
        dropout=0.0,
    )


def histories(
    config: TactileStateEstimatorConfig,
    *,
    batch_size: int = 2,
    history_length: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tactile = torch.randn(
        batch_size,
        config.hand_count,
        history_length,
        config.tactile_dim,
    )
    hand_position = torch.randn(
        batch_size,
        config.hand_count,
        history_length,
        config.hand_state_dim,
    )
    hand_velocity = torch.randn_like(hand_position)
    return tactile, hand_position, hand_velocity


def test_estimator_output_contract_and_probabilities():
    config = small_config()
    model = TactileStateEstimator(config).eval()
    tactile, hand_position, hand_velocity = histories(config)

    estimate = model(tactile, hand_position, hand_velocity)

    assert estimate.latent.shape == (2, 2, config.latent_dim)
    assert estimate.latent_sequence.shape == (2, 2, 16, config.latent_dim)
    assert estimate.normal_force.shape == (2, 2, config.finger_count)
    assert estimate.tangential_force.shape == (2, 2, config.finger_count)
    assert estimate.force_log_variance.shape == (2, 2, 2, config.finger_count)
    assert estimate.sensor_health_logits.shape == (2, 2, config.tactile_dim)
    assert estimate.stability_logits.shape == (2, 2, 1)
    assert estimate.valid_fraction.shape == (2, 2)
    assert torch.all(estimate.normal_force >= 0)
    assert torch.all(estimate.tangential_force >= 0)
    for probability in (
        estimate.contact_probability,
        estimate.slip_probability,
        estimate.sensor_health_probability,
        estimate.stability_probability,
    ):
        assert torch.all((0.0 <= probability) & (probability <= 1.0))


def test_estimator_is_strictly_causal():
    torch.manual_seed(3)
    config = small_config()
    model = TactileStateEstimator(config).eval()
    tactile, hand_position, hand_velocity = histories(config, batch_size=1)
    changed_tactile = tactile.clone()
    changed_position = hand_position.clone()
    changed_velocity = hand_velocity.clone()
    cutoff = 7
    changed_tactile[:, :, cutoff + 1 :] += 100.0
    changed_position[:, :, cutoff + 1 :] -= 50.0
    changed_velocity[:, :, cutoff + 1 :] *= -20.0

    original = model(tactile, hand_position, hand_velocity)
    changed = model(changed_tactile, changed_position, changed_velocity)

    torch.testing.assert_close(
        original.latent_sequence[:, :, : cutoff + 1],
        changed.latent_sequence[:, :, : cutoff + 1],
        rtol=0.0,
        atol=1e-6,
    )


def test_shared_encoder_is_equivariant_to_hand_swap():
    torch.manual_seed(7)
    config = small_config()
    model = TactileStateEstimator(config).eval()
    tactile, hand_position, hand_velocity = histories(config, batch_size=1)

    original = model(tactile, hand_position, hand_velocity)
    swapped = model(
        tactile.flip(1),
        hand_position.flip(1),
        hand_velocity.flip(1),
    )

    for original_value, swapped_value in (
        (original.latent, swapped.latent),
        (original.normal_force, swapped.normal_force),
        (original.tangential_force, swapped.tangential_force),
        (original.contact_logits, swapped.contact_logits),
        (original.slip_logits, swapped.slip_logits),
        (original.sensor_health_logits, swapped.sensor_health_logits),
        (original.stability_logits, swapped.stability_logits),
    ):
        torch.testing.assert_close(original_value.flip(1), swapped_value)


def test_invalid_tactile_is_masked_but_invalid_proprioception_is_rejected():
    config = small_config()
    model = TactileStateEstimator(config).eval()
    tactile, hand_position, hand_velocity = histories(config, batch_size=1)
    tactile[:, 0, -1, 0] = torch.nan

    estimate = model(tactile, hand_position, hand_velocity)

    assert estimate.valid_fraction[0, 0] < 1.0
    assert torch.isfinite(estimate.latent).all()
    invalid_position = hand_position.clone()
    invalid_position[:, 0, -1, 0] = torch.inf
    with pytest.raises(ValueError, match="hand_position_history contains non-finite"):
        model(tactile, invalid_position, hand_velocity)


def test_multitask_loss_backpropagates_through_all_heads():
    config = small_config()
    model = TactileStateEstimator(config)
    tactile, hand_position, hand_velocity = histories(config)
    estimate = model(tactile, hand_position, hand_velocity)
    finger_shape = (2, 2, config.finger_count)
    targets = TactileStateTargets(
        normal_force=torch.rand(finger_shape),
        tangential_force=torch.rand(finger_shape),
        contact=torch.randint(0, 2, finger_shape).float(),
        slip=torch.randint(0, 2, finger_shape).float(),
        sensor_health=torch.ones(2, 2, config.tactile_dim),
        stability=torch.randint(0, 2, (2, 2, 1)).float(),
        finger_mask=torch.ones(finger_shape),
        channel_mask=torch.ones(2, 2, config.tactile_dim),
    )

    losses = tactile_state_multitask_loss(estimate, targets)
    losses["total"].backward()

    assert set(losses) == {
        "force",
        "contact",
        "slip",
        "sensor_health",
        "stability",
        "total",
    }
    assert torch.isfinite(losses["total"])
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )


def test_focal_loss_applies_per_finger_positive_weight():
    logits = torch.zeros(1, 1, 5)
    target = torch.ones_like(logits)

    weighted = _binary_focal_loss(
        logits,
        target,
        positive_weights=(1.0, 1.0, 1.0, 3.0, 2.0),
        gamma=0.0,
    )
    focal = _binary_focal_loss(
        logits,
        target,
        positive_weights=(1.0, 1.0, 1.0, 3.0, 2.0),
        gamma=2.0,
    )

    assert weighted[0, 0, 3] == pytest.approx(3.0 * weighted[0, 0, 0])
    torch.testing.assert_close(focal, 0.25 * weighted)


def test_loss_weights_reject_invalid_positive_weight_configuration():
    with pytest.raises(ValueError, match="contact_positive_weights"):
        TactileStateLossWeights(contact_positive_weights=(1.0, 1.0, 0.0, 1.0, 1.0))
