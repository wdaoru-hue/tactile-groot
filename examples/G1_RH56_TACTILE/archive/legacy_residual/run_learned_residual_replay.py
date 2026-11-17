# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run replay through GR00T + learned tactile residual controller."""

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np


EXAMPLE_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = EXAMPLE_DIR.parents[1]
for import_path in (REPO_ROOT, EXAMPLE_DIR):
    if str(import_path) not in sys.path:
        sys.path.insert(0, str(import_path))

from gr00t.data.embodiment_tags import EmbodimentTag  # noqa: E402
from gr00t.policy import (  # noqa: E402
    ActionSafetyLimit,
    BasePolicy,
    ExecutionSafetyPolicyWrapper,
    Gr00tPolicy,
    TactileResidualPolicyWrapper,
)
from learned_tactile_residual import (  # noqa: E402
    LearnedBilateralContactGate,
    LearnedTactileResidualController,
)
from replay_adapter import NpzReplayAdapter, create_demo_replay  # noqa: E402
from run_policy import DryRunG1Policy  # noqa: E402
from run_replay import CapturingResidualController, mean_tactile, zeros_like_hand  # noqa: E402
from schema import make_zero_action  # noqa: E402
from tactile_input_guard import TactileInputGuardPolicy  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="examples/G1_RH56_TACTILE/outputs/demo_replay.npz",
    )
    parser.add_argument(
        "--checkpoint",
        default="examples/G1_RH56_TACTILE/outputs/learned_tactile_residual.pt",
    )
    parser.add_argument(
        "--output",
        default="examples/G1_RH56_TACTILE/outputs/learned_replay_log.npz",
    )
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--policy-device", default="cuda:0")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--residual-clip", type=float, default=0.03)
    parser.add_argument("--hand-action-lower", type=float, default=-1.0)
    parser.add_argument("--hand-action-upper", type=float, default=1.0)
    parser.add_argument("--hand-max-delta", type=float, default=0.05)
    parser.add_argument("--demo-steps", type=int, default=80)
    parser.add_argument(
        "--language-instruction",
        default="pick up the object without slipping",
    )
    return parser.parse_args()


def build_base_policy(args: argparse.Namespace) -> BasePolicy:
    if args.model_path is None:
        return DryRunG1Policy(strict=True)
    return Gr00tPolicy(
        embodiment_tag=EmbodimentTag.UNITREE_G1_RH56_TACTILE,
        model_path=args.model_path,
        device=args.policy_device,
        strict=True,
    )


def scalar_info(info: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = info.get(key, default)
    if isinstance(value, list):
        return float(value[0])
    return float(value)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        created = create_demo_replay(input_path, steps=args.demo_steps)
        print(f"Created synthetic replay: {created}")

    replay = NpzReplayAdapter(input_path, language_instruction=args.language_instruction)
    base_policy = build_base_policy(args)
    guarded_base_policy = TactileInputGuardPolicy(base_policy, strict=True)
    learned_controller = LearnedTactileResidualController(
        checkpoint_path=args.checkpoint,
        device=args.device,
    )
    capturing_controller = CapturingResidualController(learned_controller)
    tactile_policy = TactileResidualPolicyWrapper(
        guarded_base_policy,
        residual_controller=capturing_controller,
        residual_scale=args.residual_scale,
        residual_clip={
            "left_hand_joints": args.residual_clip,
            "right_hand_joints": args.residual_clip,
        },
        contact_gate=LearnedBilateralContactGate(learned_controller),
        strict=True,
    )
    hand_limit = ActionSafetyLimit(
        lower=args.hand_action_lower,
        upper=args.hand_action_upper,
        max_delta=args.hand_max_delta,
    )
    policy = ExecutionSafetyPolicyWrapper(
        tactile_policy,
        limits={"left_hand_joints": hand_limit, "right_hand_joints": hand_limit},
        initial_safe_action=make_zero_action(batch_size=1),
        strict=True,
    )

    steps = len(replay) if args.max_steps is None else min(args.max_steps, len(replay))
    log: dict[str, list[Any]] = {
        "step": [],
        "left_tactile_mean": [],
        "right_tactile_mean": [],
        "left_contact_gate": [],
        "right_contact_gate": [],
        "safety_intervened": [],
        "base_left_hand_joints": [],
        "base_right_hand_joints": [],
        "corrected_left_hand_joints": [],
        "corrected_right_hand_joints": [],
        "residual_left_hand_joints": [],
        "residual_right_hand_joints": [],
    }

    for step in range(steps):
        observation = replay.get_observation(step)
        base_action, _ = base_policy.get_action(observation)
        corrected_action, info = policy.get_action(observation)
        residual_info = capturing_controller.last_info

        left_residual = capturing_controller.last_residual.get(
            "left_hand_joints",
            zeros_like_hand(base_action, "left_hand_joints"),
        )
        right_residual = capturing_controller.last_residual.get(
            "right_hand_joints",
            zeros_like_hand(base_action, "right_hand_joints"),
        )

        log["step"].append(step)
        log["left_tactile_mean"].append(mean_tactile(observation, "left_tactile"))
        log["right_tactile_mean"].append(mean_tactile(observation, "right_tactile"))
        log["left_contact_gate"].append(scalar_info(residual_info, "left_gate"))
        log["right_contact_gate"].append(scalar_info(residual_info, "right_gate"))
        log["safety_intervened"].append(float(info["execution_safety"]["intervened"]))
        log["base_left_hand_joints"].append(base_action["left_hand_joints"][0])
        log["base_right_hand_joints"].append(base_action["right_hand_joints"][0])
        log["corrected_left_hand_joints"].append(corrected_action["left_hand_joints"][0])
        log["corrected_right_hand_joints"].append(corrected_action["right_hand_joints"][0])
        log["residual_left_hand_joints"].append(left_residual[0])
        log["residual_right_hand_joints"].append(right_residual[0])

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        **{key: np.asarray(value, dtype=np.float32) for key, value in log.items()},
    )
    print(f"Saved learned replay log to {output_path}")
    print(f"Steps: {steps}")


if __name__ == "__main__":
    main()
