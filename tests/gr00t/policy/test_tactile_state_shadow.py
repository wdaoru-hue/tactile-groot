# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import pytest


torch = pytest.importorskip("torch")

EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from tactile_state_estimator import TactileStateEstimator, TactileStateEstimatorConfig  # noqa: E402
from tactile_state_shadow import TactileStateShadowConfig, TactileStateShadowRuntime  # noqa: E402


def _write_checkpoint(path: Path, *, history_length: int = 4) -> TactileStateEstimator:
    torch.manual_seed(17)
    config = TactileStateEstimatorConfig(
        frame_hidden_dim=16,
        frame_dim=12,
        tcn_channels=(16, 16),
        dilations=(1, 2),
        latent_dim=10,
        head_hidden_dim=12,
        dropout=0.0,
    )
    model = TactileStateEstimator(config).eval()
    torch.save(
        {
            "schema_version": 2,
            "model_config": asdict(config),
            "dataset_config": {"history_length": history_length},
            "model_state_dict": model.state_dict(),
            "decision_thresholds": {
                "contact": np.full((2, 5), 0.4, dtype=np.float32).tolist(),
                "slip": np.full((2, 5), 0.6, dtype=np.float32).tolist(),
            },
        },
        path,
    )
    return model


def _frames(count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(9)
    tactile = rng.normal(size=(count, 2, 16)).astype(np.float32)
    hand_position = rng.normal(size=(count, 2, 6)).astype(np.float32)
    hand_velocity = rng.normal(size=(count, 2, 6)).astype(np.float32)
    validity = np.ones((count, 2, 16), dtype=bool)
    return tactile, hand_position, hand_velocity, validity


def test_shadow_runtime_matches_direct_causal_window_and_decimates(tmp_path):
    checkpoint = tmp_path / "estimator.pt"
    original_model = _write_checkpoint(checkpoint)
    runtime = TactileStateShadowRuntime.from_checkpoint(
        TactileStateShadowConfig(
            checkpoint_path=checkpoint,
            inference_decimation=2,
        )
    )
    tactile, hand_position, hand_velocity, validity = _frames(7)
    outputs = [
        runtime.observe(tactile[index], hand_position[index], hand_velocity[index], validity[index])
        for index in range(7)
    ]

    assert [output.ready for output in outputs] == [False, False, False, True, True, True, True]
    assert [output.updated for output in outputs] == [False, False, False, True, False, True, False]
    assert runtime.inference_count == 2
    assert runtime.mean_inference_latency_ms > 0.0
    assert outputs[3].latent.shape == (2, 10)
    assert outputs[3].normal_force.shape == (2, 5)
    assert outputs[3].sensor_health_probability.shape == (2, 16)
    assert outputs[3].contact_state.dtype == bool

    with torch.inference_mode():
        direct = original_model(
            torch.from_numpy(tactile[:4].transpose(1, 0, 2)[None]),
            torch.from_numpy(hand_position[:4].transpose(1, 0, 2)[None]),
            torch.from_numpy(hand_velocity[:4].transpose(1, 0, 2)[None]),
            validity_mask=torch.from_numpy(validity[:4].transpose(1, 0, 2)[None]),
        )
    np.testing.assert_allclose(
        outputs[3].latent,
        direct.latent[0].numpy(),
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        outputs[3].contact_probability,
        direct.contact_probability[0].numpy(),
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_array_equal(
        outputs[3].contact_state,
        outputs[3].contact_probability >= 0.4,
    )


def test_shadow_runtime_freezes_checkpoint_and_masks_invalid_tactile(tmp_path):
    checkpoint = tmp_path / "estimator.pt"
    _write_checkpoint(checkpoint, history_length=2)
    runtime = TactileStateShadowRuntime.from_checkpoint(
        TactileStateShadowConfig(checkpoint_path=checkpoint)
    )
    tactile, hand_position, hand_velocity, validity = _frames(2)
    tactile[-1, 0, 0] = np.nan
    validity[-1, 0, 0] = False

    runtime.observe(tactile[0], hand_position[0], hand_velocity[0], validity[0])
    output = runtime.observe(tactile[1], hand_position[1], hand_velocity[1], validity[1])

    assert output.ready
    assert np.isfinite(output.latent).all()
    assert output.valid_fraction[0] < 1.0
    assert all(not parameter.requires_grad for parameter in runtime.model.parameters())
    assert not runtime.model.training


def test_shadow_config_rejects_missing_checkpoint_and_bad_decimation(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        TactileStateShadowConfig(checkpoint_path=tmp_path / "missing.pt").validate()

    checkpoint = tmp_path / "estimator.pt"
    _write_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="decimation"):
        TactileStateShadowConfig(
            checkpoint_path=checkpoint,
            inference_decimation=0,
        ).validate()
