# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Input guard that prevents invalid tactile values from reaching a base policy."""

from copy import deepcopy
from typing import Any

from gr00t.policy import BasePolicy, PolicyWrapper
import numpy as np


class TactileInputGuardPolicy(PolicyWrapper):
    """Sanitize tactile streams for the wrapped base policy only."""

    def __init__(
        self,
        policy: BasePolicy,
        *,
        tactile_keys: tuple[str, ...] = ("left_tactile", "right_tactile"),
        strict: bool = True,
    ):
        super().__init__(policy, strict=strict)
        self.tactile_keys = tactile_keys
        self._last_valid: dict[str, np.ndarray] = {}

    def check_observation(self, observation: dict[str, Any]) -> None:
        self.policy.check_observation(observation)

    def check_action(self, action: dict[str, Any]) -> None:
        self.policy.check_action(action)

    def _get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        guarded = deepcopy(observation)
        replaced: list[str] = []
        for key in self.tactile_keys:
            tactile = np.asarray(guarded["state"][key])
            if np.all(np.isfinite(tactile)):
                self._last_valid[key] = tactile.copy()
                continue
            replacement = self._last_valid.get(key)
            if replacement is None or replacement.shape != tactile.shape:
                replacement = np.zeros_like(tactile)
            guarded["state"][key] = replacement.copy()
            replaced.append(key)

        action, info = self.policy.get_action(guarded, options)
        info = dict(info)
        info["tactile_input_guard"] = {
            "replaced_keys": sorted(replaced),
            "intervened": bool(replaced),
        }
        return action, info

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        self._last_valid = {}
        return self.policy.reset(options)
