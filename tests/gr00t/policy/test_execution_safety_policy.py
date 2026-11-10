# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

from gr00t.policy import ActionSafetyLimit, BasePolicy, ExecutionSafetyPolicyWrapper
import numpy as np
import pytest


class SequencePolicy(BasePolicy):
    def __init__(self, actions: list[np.ndarray]):
        super().__init__(strict=True)
        self.actions = list(actions)
        self.index = 0

    def check_observation(self, observation: dict[str, Any]) -> None:
        assert "state" in observation

    def check_action(self, action: dict[str, Any]) -> None:
        assert action["joint"].shape == (1, 3, 2)
        assert action["joint"].dtype == np.float32

    def _get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del observation, options
        action = self.actions[self.index]
        self.index += 1
        return {"joint": action.copy()}, {"source": "sequence"}

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        del options
        self.index = 0
        return {"base_reset": True}


def observation() -> dict[str, Any]:
    return {"state": {}}


def action(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float32).reshape(1, 3, 2)


def test_safety_clips_bounds_and_limits_horizon_rate():
    base = SequencePolicy([action([[0.0, 0.0], [2.0, -2.0], [2.0, -2.0]])])
    wrapper = ExecutionSafetyPolicyWrapper(
        base,
        limits={"joint": ActionSafetyLimit(lower=-1.0, upper=1.0, max_delta=0.25)},
    )

    safe, info = wrapper.get_action(observation())

    np.testing.assert_allclose(
        safe["joint"],
        action([[0.0, 0.0], [0.25, -0.25], [0.5, -0.5]]),
    )
    assert info["execution_safety"]["bounds_clipped_keys"] == ["joint"]
    assert info["execution_safety"]["rate_limited_keys"] == ["joint"]


def test_safety_limits_first_action_against_previous_command():
    first = action([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    second = action([[1.0, -1.0], [1.0, -1.0], [1.0, -1.0]])
    wrapper = ExecutionSafetyPolicyWrapper(
        SequencePolicy([first, second]),
        limits={"joint": ActionSafetyLimit(max_delta=0.2)},
    )

    wrapper.get_action(observation())
    safe, _ = wrapper.get_action(observation())

    np.testing.assert_allclose(safe["joint"][:, 0], [[0.2, -0.2]])


def test_nonfinite_action_holds_previous_safe_values():
    first = action([[0.2, -0.2], [0.2, -0.2], [0.2, -0.2]])
    second = action([[np.nan, np.inf], [0.4, -0.4], [0.4, -0.4]])
    wrapper = ExecutionSafetyPolicyWrapper(SequencePolicy([first, second]))

    wrapper.get_action(observation())
    safe, info = wrapper.get_action(observation())

    np.testing.assert_allclose(safe["joint"][:, 0], [[0.2, -0.2]])
    assert info["execution_safety"]["nonfinite_fallback_keys"] == ["joint"]
    assert info["execution_safety"]["intervened"] is True


def test_first_nonfinite_action_without_fallback_rejects_execution():
    bad = action([[np.nan, 0.0], [0.0, 0.0], [0.0, 0.0]])
    wrapper = ExecutionSafetyPolicyWrapper(SequencePolicy([bad]))

    with pytest.raises(RuntimeError, match="before any safe command"):
        wrapper.get_action(observation())


def test_initial_safe_action_supports_first_nonfinite_fallback_and_reset():
    bad = action([[np.nan, np.inf], [0.0, 0.0], [0.0, 0.0]])
    initial = {"joint": np.array([[0.1, -0.1]], dtype=np.float32)}
    wrapper = ExecutionSafetyPolicyWrapper(
        SequencePolicy([bad]),
        initial_safe_action=initial,
    )

    safe, _ = wrapper.get_action(observation())
    np.testing.assert_allclose(safe["joint"][:, 0], initial["joint"])

    info = wrapper.reset()
    assert info == {"base_reset": True}
