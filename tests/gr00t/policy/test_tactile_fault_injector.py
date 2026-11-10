# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys
from typing import Any

from gr00t.policy import BasePolicy
import numpy as np


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from fake_tactile_residual import (  # noqa: E402
    HistoryAwareBilateralContactGate,
    HistoryAwareTactileResidualController,
)
from fault_injector import TactileFaultInjector, TactileFaultSpec  # noqa: E402
from tactile_input_guard import TactileInputGuardPolicy  # noqa: E402


def observation(left: float = 0.2, right: float = 0.3) -> dict[str, Any]:
    return {
        "state": {
            "left_tactile": np.full((1, 1, 4), left, dtype=np.float32),
            "right_tactile": np.full((1, 1, 4), right, dtype=np.float32),
        }
    }


class RecordingPolicy(BasePolicy):
    def __init__(self):
        super().__init__(strict=True)
        self.last_observation = None

    def check_observation(self, observation: dict[str, Any]) -> None:
        assert "state" in observation

    def check_action(self, action: dict[str, Any]) -> None:
        assert action["joint"].dtype == np.float32

    def _get_action(self, observation, options=None):
        del options
        self.last_observation = observation
        return {"joint": np.zeros((1, 1, 1), dtype=np.float32)}, {}

    def reset(self, options=None):
        del options
        return {}


def test_nan_fault_is_windowed_and_does_not_mutate_source():
    source = observation()
    injector = TactileFaultInjector(
        TactileFaultSpec("nan", start_step=2, duration=2, target="left")
    )

    before, _ = injector.apply(source, 1)
    active, info = injector.apply(source, 2)
    after, _ = injector.apply(source, 4)

    assert np.all(np.isfinite(before["state"]["left_tactile"]))
    assert np.all(np.isnan(active["state"]["left_tactile"]))
    assert np.all(np.isfinite(active["state"]["right_tactile"]))
    assert np.all(np.isfinite(after["state"]["left_tactile"]))
    assert info["fault_active"] is True
    assert np.all(np.isfinite(source["state"]["left_tactile"]))


def test_delay_fault_uses_older_tactile_frame():
    injector = TactileFaultInjector(
        TactileFaultSpec("delay", start_step=2, duration=2, target="left", delay_steps=2)
    )
    injector.apply(observation(left=0.1), 0)
    injector.apply(observation(left=0.2), 1)
    delayed, _ = injector.apply(observation(left=0.9), 2)

    np.testing.assert_allclose(delayed["state"]["left_tactile"], 0.1)


def test_nonfinite_tactile_disables_only_faulty_hand():
    controller = HistoryAwareTactileResidualController(history_length=3)
    gate = HistoryAwareBilateralContactGate(controller)
    base_action = {
        "left_hand_joints": np.zeros((1, 2, 3), dtype=np.float32),
        "right_hand_joints": np.zeros((1, 2, 3), dtype=np.float32),
    }
    faulty = observation(left=np.nan, right=0.8)

    residual, info = controller(faulty, base_action, {})
    gates = gate(faulty, base_action, {})

    np.testing.assert_array_equal(residual["left_hand_joints"], 0.0)
    assert info["left_tactile"]["valid"] is False
    assert info["left_tactile"]["fault"] == "non_finite"
    assert gates["left_hand_joints"] == 0.0
    assert gates["right_hand_joints"] > 0.0


def test_input_guard_reuses_last_valid_tactile_for_base_policy():
    base = RecordingPolicy()
    guard = TactileInputGuardPolicy(base)
    guard.get_action(observation(left=0.25))

    faulty = observation(left=np.nan)
    _, info = guard.get_action(faulty)

    np.testing.assert_allclose(base.last_observation["state"]["left_tactile"], 0.25)
    assert info["tactile_input_guard"] == {
        "replaced_keys": ["left_tactile"],
        "intervened": True,
    }
