# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any

from gr00t.policy import BasePolicy, TactileResidualPolicyWrapper
import numpy as np
import pytest


class DummyPolicy(BasePolicy):
    def __init__(self):
        super().__init__(strict=True)
        self.reset_called = False

    def check_observation(self, observation: dict[str, Any]) -> None:
        assert "state" in observation

    def check_action(self, action: dict[str, Any]) -> None:
        assert "joint" in action
        assert action["joint"].dtype == np.float32
        assert action["joint"].shape == (1, 2, 3)

    def _get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        return {"joint": np.ones((1, 2, 3), dtype=np.float32)}, {"base": True}

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        self.reset_called = True
        return {"base_reset": True}


class ResettableResidualController:
    def __call__(
        self,
        observation: dict[str, Any],
        base_action: dict[str, np.ndarray],
        base_info: dict[str, Any],
    ):
        return {"joint": np.ones_like(base_action["joint"])}, {"controller": True}

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"residual_reset": True}


class DualHandPolicy(BasePolicy):
    def __init__(self):
        super().__init__(strict=True)

    def check_observation(self, observation: dict[str, Any]) -> None:
        assert "state" in observation

    def check_action(self, action: dict[str, Any]) -> None:
        assert set(action) == {"left_hand_joints", "right_hand_joints"}

    def _get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del observation, options
        return {
            "left_hand_joints": np.ones((1, 2, 3), dtype=np.float32),
            "right_hand_joints": np.ones((1, 2, 3), dtype=np.float32),
        }, {}

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        return {}


def _obs():
    return {"state": {"tactile": np.zeros((1, 1, 4), dtype=np.float32)}}


def test_wrapper_without_controller_is_identity():
    wrapper = TactileResidualPolicyWrapper(DummyPolicy())

    action, info = wrapper.get_action(_obs())

    np.testing.assert_array_equal(action["joint"], np.ones((1, 2, 3), dtype=np.float32))
    assert info["base"] is True
    assert info["tactile_residual"]["applied"] is False


def test_wrapper_applies_scaled_gated_clipped_residual():
    def controller(observation, base_action, base_info):
        return {"joint": np.full_like(base_action["joint"], 10.0)}

    wrapper = TactileResidualPolicyWrapper(
        DummyPolicy(),
        residual_controller=controller,
        residual_scale=0.5,
        residual_clip=0.2,
        contact_gate=lambda observation, base_action, base_info: 0.5,
    )

    action, info = wrapper.get_action(_obs())

    expected = np.full((1, 2, 3), 1.05, dtype=np.float32)
    np.testing.assert_allclose(action["joint"], expected)
    assert info["tactile_residual"]["applied"] is True
    assert info["tactile_residual"]["contact_gate"] == 0.5


def test_wrapper_rejects_unknown_residual_key():
    wrapper = TactileResidualPolicyWrapper(
        DummyPolicy(),
        residual_controller=lambda observation, base_action, base_info: {
            "unknown": np.ones((1, 2, 3), dtype=np.float32)
        },
    )

    with pytest.raises(KeyError, match="unknown"):
        wrapper.get_action(_obs())


def test_wrapper_rejects_bad_residual_shape():
    wrapper = TactileResidualPolicyWrapper(
        DummyPolicy(),
        residual_controller=lambda observation, base_action, base_info: {
            "joint": np.ones((1, 2, 2), dtype=np.float32)
        },
    )

    with pytest.raises(ValueError, match="shape"):
        wrapper.get_action(_obs())


def test_wrapper_applies_independent_action_gates():
    def controller(observation, base_action, base_info):
        del observation, base_info
        return {
            "left_hand_joints": np.ones_like(base_action["left_hand_joints"]),
            "right_hand_joints": np.ones_like(base_action["right_hand_joints"]),
        }

    wrapper = TactileResidualPolicyWrapper(
        DualHandPolicy(),
        residual_controller=controller,
        contact_gate=lambda observation, base_action, base_info: {
            "left_hand_joints": 1.5,
            "right_hand_joints": -0.5,
        },
    )

    action, info = wrapper.get_action(_obs())

    np.testing.assert_array_equal(
        action["left_hand_joints"], np.full((1, 2, 3), 2.0, dtype=np.float32)
    )
    np.testing.assert_array_equal(action["right_hand_joints"], np.ones((1, 2, 3), dtype=np.float32))
    assert info["tactile_residual"]["contact_gate"] == {
        "left_hand_joints": 1.0,
        "right_hand_joints": 0.0,
    }


def test_wrapper_missing_action_gate_defaults_to_zero():
    wrapper = TactileResidualPolicyWrapper(
        DualHandPolicy(),
        residual_controller=lambda observation, base_action, base_info: {
            "left_hand_joints": np.ones_like(base_action["left_hand_joints"]),
            "right_hand_joints": np.ones_like(base_action["right_hand_joints"]),
        },
        contact_gate={"left_hand_joints": 0.5},
    )

    action, _ = wrapper.get_action(_obs())

    np.testing.assert_array_equal(
        action["left_hand_joints"], np.full((1, 2, 3), 1.5, dtype=np.float32)
    )
    np.testing.assert_array_equal(action["right_hand_joints"], np.ones((1, 2, 3), dtype=np.float32))


def test_wrapper_resets_base_policy_and_controller():
    policy = DummyPolicy()
    wrapper = TactileResidualPolicyWrapper(policy, ResettableResidualController())

    info = wrapper.reset()

    assert policy.reset_called is True
    assert info == {
        "base_reset": True,
        "residual_controller": {"residual_reset": True},
    }
