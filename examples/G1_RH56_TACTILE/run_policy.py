# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dry-run GR00T + tactile residual policy composition for G1 + RH56DFTP."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fake_tactile_residual import (  # noqa: E402
    HistoryAwareBilateralContactGate,
    HistoryAwareTactileResidualController,
)
from gr00t.data.embodiment_tags import EmbodimentTag  # noqa: E402
from gr00t.policy import (  # noqa: E402
    ActionSafetyLimit,
    BasePolicy,
    ExecutionSafetyPolicyWrapper,
    Gr00tPolicy,
    TactileResidualPolicyWrapper,
)
from schema import (  # noqa: E402
    make_fake_observation,
    make_zero_action,
    validate_action_schema,
    validate_observation_schema,
)
from tactile_input_guard import TactileInputGuardPolicy  # noqa: E402


class DryRunG1Policy(BasePolicy):
    """Small stand-in for GR00T when the robot hand or checkpoint is unavailable."""

    def __init__(self, *, hand_target: float = 0.0, strict: bool = True):
        super().__init__(strict=strict)
        self.hand_target = float(hand_target)

    def check_observation(self, observation: dict[str, Any]) -> None:
        validate_observation_schema(observation)

    def check_action(self, action: dict[str, Any]) -> None:
        validate_action_schema(action)

    def _get_action(
        self, observation: dict[str, Any], options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        del observation, options
        action = make_zero_action(batch_size=1)
        action["left_hand_joints"][:] = self.hand_target
        action["right_hand_joints"][:] = self.hand_target
        return action, {
            "dry_run_base_policy": True,
            "hand_target": self.hand_target,
        }

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        del options
        return {"dry_run_base_policy": "reset"}


@dataclass
class Args:
    """Command-line options for the tactile residual demo."""

    model_path: str | None = None
    device: str = "cuda:0"
    language_instruction: str = "pick up the object without slipping"
    left_tactile_force: float = 0.02
    right_tactile_force: float = 0.8
    residual_scale: float = 1.0
    residual_clip: float = 0.03
    hand_action_lower: float = -1.0
    hand_action_upper: float = 1.0
    hand_max_delta: float = 0.05


def parse_args() -> Args:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--language-instruction",
        default="pick up the object without slipping",
    )
    parser.add_argument("--left-tactile-force", type=float, default=0.02)
    parser.add_argument("--right-tactile-force", type=float, default=0.8)
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--residual-clip", type=float, default=0.03)
    parser.add_argument("--hand-action-lower", type=float, default=-1.0)
    parser.add_argument("--hand-action-upper", type=float, default=1.0)
    parser.add_argument("--hand-max-delta", type=float, default=0.05)
    return Args(**vars(parser.parse_args()))


def build_base_policy(args: Args) -> BasePolicy:
    if args.model_path is None:
        return DryRunG1Policy(strict=True)

    model_path = Path(args.model_path)
    return Gr00tPolicy(
        embodiment_tag=EmbodimentTag.UNITREE_G1_RH56_TACTILE,
        model_path=str(model_path),
        device=args.device,
        strict=True,
    )


def main(args: Args | None = None) -> None:
    args = args or parse_args()
    base_policy = build_base_policy(args)
    guarded_base_policy = TactileInputGuardPolicy(base_policy, strict=True)
    residual_controller = HistoryAwareTactileResidualController()
    tactile_policy = TactileResidualPolicyWrapper(
        guarded_base_policy,
        residual_controller=residual_controller,
        residual_scale=args.residual_scale,
        residual_clip={
            "left_hand_joints": args.residual_clip,
            "right_hand_joints": args.residual_clip,
        },
        contact_gate=HistoryAwareBilateralContactGate(residual_controller),
        strict=True,
    )
    hand_limit = ActionSafetyLimit(
        lower=args.hand_action_lower,
        upper=args.hand_action_upper,
        max_delta=args.hand_max_delta,
    )
    policy = ExecutionSafetyPolicyWrapper(
        tactile_policy,
        limits={
            "left_hand_joints": hand_limit,
            "right_hand_joints": hand_limit,
        },
        initial_safe_action=make_zero_action(batch_size=1),
        strict=True,
    )

    observation = make_fake_observation(
        language_instruction=args.language_instruction,
        left_tactile_force=args.left_tactile_force,
        right_tactile_force=args.right_tactile_force,
    )
    action, info = policy.get_action(observation)

    print("GR00T + tactile residual policy ran successfully.")
    print(f"Base policy: {type(base_policy).__name__}")
    print(f"Residual diagnostics: {info.get('tactile_residual')}")
    print(f"Execution safety: {info.get('execution_safety')}")
    print(f"Left hand residual sample: {action['left_hand_joints'][0, 0].tolist()}")
    print(f"Right hand residual sample: {action['right_hand_joints'][0, 0].tolist()}")


if __name__ == "__main__":
    main()
