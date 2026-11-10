# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
MODULE_PATH = EXAMPLE_DIR / "tactile_history.py"
SPEC = importlib.util.spec_from_file_location("g1_rh56_tactile_history", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
TactileHistoryBuffer = MODULE.TactileHistoryBuffer

if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from fake_tactile_residual import HistoryAwareTactileResidualController  # noqa: E402


def observation(force: float) -> dict:
    tactile = np.full((1, 1, 4), force, dtype=np.float32)
    return {"state": {"left_tactile": tactile, "right_tactile": tactile.copy()}}


def test_history_features_for_linear_force_ramp():
    history = TactileHistoryBuffer(history_length=3)
    for force in (0.0, 0.1, 0.2):
        history.append(observation(force))

    features = history.features("left_tactile")

    assert features["current_force"][0] == pytest.approx(0.2)
    assert features["mean_force"][0] == pytest.approx(0.1)
    assert features["force_delta"][0] == pytest.approx(0.1)
    assert features["force_slope"][0] == pytest.approx(0.1)
    assert features["force_std"][0] == pytest.approx(np.std([0.0, 0.1, 0.2]))
    assert features["history_size"][0] == 3


def test_history_reset_clears_features():
    history = TactileHistoryBuffer(history_length=3)
    history.append(observation(0.2))
    history.reset()

    with pytest.raises(RuntimeError, match="No tactile history"):
        history.features("left_tactile")


def test_history_rejects_batch_shape_change():
    history = TactileHistoryBuffer(history_length=3)
    history.append(observation(0.2))
    changed = {
        "state": {
            "left_tactile": np.zeros((2, 1, 4), dtype=np.float32),
            "right_tactile": np.zeros((2, 1, 4), dtype=np.float32),
        }
    }

    with pytest.raises(ValueError, match="batch shape changed"):
        history.append(changed)


def test_nonfinite_sample_is_not_appended_to_history():
    history = TactileHistoryBuffer(history_length=3)
    history.append(observation(0.2))
    invalid = observation(np.nan)

    validity = history.append(invalid)
    features = history.features("left_tactile")

    assert validity["left_tactile"] is False
    assert history.last_fault["left_tactile"] == "non_finite"
    assert features["history_size"][0] == 1
    assert features["current_force"][0] == pytest.approx(0.2)


def test_history_controller_suppresses_closing_during_rapid_force_rise():
    controller = HistoryAwareTactileResidualController(
        history_length=3,
        rapid_rise_threshold=0.01,
    )
    base_action = {
        "left_hand_joints": np.zeros((1, 2, 3), dtype=np.float32),
        "right_hand_joints": np.zeros((1, 2, 3), dtype=np.float32),
    }

    first_residual, _ = controller(observation(0.0), base_action, {})
    rising_residual, info = controller(observation(0.1), base_action, {})

    np.testing.assert_array_equal(
        first_residual["left_hand_joints"],
        np.full((1, 2, 3), controller.close_delta, dtype=np.float32),
    )
    np.testing.assert_array_equal(
        rising_residual["left_hand_joints"],
        np.zeros((1, 2, 3), dtype=np.float32),
    )
    assert info["left_tactile"]["force_slope"][0] == pytest.approx(0.1)
