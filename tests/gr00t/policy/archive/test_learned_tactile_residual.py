# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys

import numpy as np
import pytest


EXAMPLE_DIR = Path(__file__).resolve().parents[4] / "examples" / "G1_RH56_TACTILE"
ARCHIVE_DIR = EXAMPLE_DIR / "archive" / "legacy_residual"
for import_path in (EXAMPLE_DIR, ARCHIVE_DIR):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from learned_tactile_residual import (  # noqa: E402
    LearnedBilateralContactGate,
    LearnedTactileResidualConfig,
    LearnedTactileResidualController,
)


torch = pytest.importorskip("torch")


def observation(left_tactile: float = 0.2, right_tactile: float = 0.3):
    return {
        "state": {
            "left_tactile": np.full((1, 1, 16), left_tactile, dtype=np.float32),
            "right_tactile": np.full((1, 1, 16), right_tactile, dtype=np.float32),
            "left_hand_joints": np.zeros((1, 1, 6), dtype=np.float32),
            "right_hand_joints": np.zeros((1, 1, 6), dtype=np.float32),
        }
    }


def base_action():
    return {
        "left_hand_joints": np.zeros((1, 4, 6), dtype=np.float32),
        "right_hand_joints": np.zeros((1, 4, 6), dtype=np.float32),
    }


def test_learned_controller_matches_residual_interface():
    controller = LearnedTactileResidualController(
        config=LearnedTactileResidualConfig(hidden_dim=16),
        device="cpu",
    )

    residual, info = controller(observation(), base_action(), {})
    gates = LearnedBilateralContactGate(controller)(observation(), base_action(), {})

    assert set(residual) == {"left_hand_joints", "right_hand_joints"}
    assert residual["left_hand_joints"].shape == (1, 4, 6)
    assert residual["right_hand_joints"].shape == (1, 4, 6)
    assert 0.0 <= gates["left_hand_joints"] <= 1.0
    assert 0.0 <= gates["right_hand_joints"] <= 1.0
    assert info["controller"] == "learned_tactile_residual"


def test_learned_controller_suppresses_nonfinite_tactile_hand():
    controller = LearnedTactileResidualController(
        config=LearnedTactileResidualConfig(hidden_dim=16),
        device="cpu",
    )

    residual, info = controller(observation(left_tactile=np.nan), base_action(), {})

    np.testing.assert_array_equal(residual["left_hand_joints"], 0.0)
    assert controller.latest_gates["left_hand_joints"] == 0.0
    assert info["left_valid"] is False
    assert info["right_valid"] is True
