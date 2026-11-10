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

"""Policy wrapper for frozen GR00T plus tactile residual control."""

from collections.abc import Callable
from typing import Any, Protocol

import numpy as np

from .policy import BasePolicy, PolicyWrapper


ResidualOutput = dict[str, np.ndarray] | tuple[dict[str, np.ndarray], dict[str, Any]]
ResidualControllerFn = Callable[
    [dict[str, Any], dict[str, np.ndarray], dict[str, Any]], ResidualOutput
]
ContactGate = float | dict[str, float]
ContactGateFn = Callable[[dict[str, Any], dict[str, np.ndarray], dict[str, Any]], ContactGate]


class ResidualController(Protocol):
    """Protocol for tactile residual controllers.

    Controllers receive the original observation, the frozen/base policy action, and
    the base policy info dict. They return either a residual action dict or a
    ``(residual_action, residual_info)`` tuple.
    """

    def __call__(
        self,
        observation: dict[str, Any],
        base_action: dict[str, np.ndarray],
        base_info: dict[str, Any],
    ) -> ResidualOutput: ...

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]: ...


class TactileResidualPolicyWrapper(PolicyWrapper):
    """Compose a frozen policy with an action-space tactile residual controller.

    This wrapper keeps GR00T unchanged: it first queries the wrapped policy for a
    base action, then adds a bounded residual correction:

        final_action = base_action + contact_gate * residual_scale * residual_delta

    The residual controller can be a learned module, a classical feedback
    controller, or any callable that returns a dict keyed like the wrapped policy's
    action output. If no controller is provided, the wrapper is an identity wrapper.
    """

    def __init__(
        self,
        policy: BasePolicy,
        residual_controller: ResidualControllerFn | ResidualController | None = None,
        *,
        residual_scale: float = 1.0,
        residual_clip: float | dict[str, float | np.ndarray] | None = None,
        contact_gate: ContactGate | ContactGateFn = 1.0,
        include_diagnostics: bool = True,
        strict: bool = True,
    ):
        super().__init__(policy, strict=strict)
        if residual_scale < 0:
            raise ValueError(f"residual_scale must be non-negative, got {residual_scale}")
        self.residual_controller = residual_controller
        self.residual_scale = residual_scale
        self.residual_clip = residual_clip
        self.contact_gate = contact_gate
        self.include_diagnostics = include_diagnostics

    def check_observation(self, observation: dict[str, Any]) -> None:
        self.policy.check_observation(observation)

    def check_action(self, action: dict[str, Any]) -> None:
        self.policy.check_action(action)

    def _get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        base_action, base_info = self.policy.get_action(observation, options)

        residual_action: dict[str, np.ndarray] = {}
        residual_info: dict[str, Any] = {}
        if self.residual_controller is not None:
            residual_output = self.residual_controller(observation, base_action, base_info)
            if isinstance(residual_output, tuple):
                residual_action, residual_info = residual_output
            else:
                residual_action = residual_output

        gate = self._compute_contact_gate(observation, base_action, base_info)
        final_action = self._apply_residual(base_action, residual_action, gate)

        info = dict(base_info)
        if residual_info:
            info["residual_controller"] = residual_info
        if self.include_diagnostics:
            info["tactile_residual"] = {
                "applied": self.residual_controller is not None,
                "contact_gate": gate,
                "residual_scale": self.residual_scale,
                "residual_keys": sorted(residual_action.keys()),
            }
        return final_action, info

    def _compute_contact_gate(
        self,
        observation: dict[str, Any],
        base_action: dict[str, np.ndarray],
        base_info: dict[str, Any],
    ) -> ContactGate:
        if callable(self.contact_gate):
            gate = self.contact_gate(observation, base_action, base_info)
        else:
            gate = self.contact_gate
        if isinstance(gate, dict):
            return {key: float(np.clip(float(value), 0.0, 1.0)) for key, value in gate.items()}
        return float(np.clip(float(gate), 0.0, 1.0))

    def _apply_residual(
        self,
        base_action: dict[str, np.ndarray],
        residual_action: dict[str, np.ndarray],
        contact_gate: ContactGate,
    ) -> dict[str, np.ndarray]:
        final_action = {key: value.copy() for key, value in base_action.items()}
        if not residual_action:
            return final_action

        for key, residual in residual_action.items():
            if key not in final_action:
                raise KeyError(f"Residual action key '{key}' is not present in base action")
            residual = np.asarray(residual, dtype=final_action[key].dtype)
            if residual.shape != final_action[key].shape:
                raise ValueError(
                    f"Residual action key '{key}' has shape {residual.shape}, "
                    f"expected {final_action[key].shape}"
                )
            gate = contact_gate.get(key, 0.0) if isinstance(contact_gate, dict) else contact_gate
            gain = self.residual_scale * gate
            if gain == 0:
                continue
            residual = self._clip_residual(key, residual)
            final_action[key] = (final_action[key] + gain * residual).astype(
                final_action[key].dtype,
                copy=False,
            )
        return final_action

    def _clip_residual(self, key: str, residual: np.ndarray) -> np.ndarray:
        if self.residual_clip is None:
            return residual
        clip_value = (
            self.residual_clip.get(key)
            if isinstance(self.residual_clip, dict)
            else self.residual_clip
        )
        if clip_value is None:
            return residual
        clip_array = np.asarray(clip_value, dtype=residual.dtype)
        return np.clip(residual, -clip_array, clip_array)

    def get_modality_config(self) -> dict[str, Any]:
        if not hasattr(self.policy, "get_modality_config"):
            raise AttributeError("Wrapped policy does not expose get_modality_config()")
        return self.policy.get_modality_config()

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        info = self.policy.reset(options)
        if self.residual_controller is not None and hasattr(self.residual_controller, "reset"):
            residual_reset = self.residual_controller.reset  # type: ignore[attr-defined]
            residual_reset_info = residual_reset(options)
            if residual_reset_info:
                info = dict(info)
                info["residual_controller"] = residual_reset_info
        return info
