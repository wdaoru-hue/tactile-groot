# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a G1 + RH56DFTP NPZ replay through GR00T + tactile residual policy."""

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np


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
from replay_adapter import NpzReplayAdapter, create_demo_replay  # noqa: E402
from run_policy import DryRunG1Policy  # noqa: E402
from schema import make_zero_action  # noqa: E402
from tactile_input_guard import TactileInputGuardPolicy  # noqa: E402


class CapturingResidualController:
    """Wrap a residual controller and keep the most recent residual for logging."""

    def __init__(self, controller: HistoryAwareTactileResidualController):
        self.controller = controller
        self.last_residual: dict[str, np.ndarray] = {}
        self.last_info: dict[str, Any] = {}

    def __call__(
        self,
        observation: dict[str, Any],
        base_action: dict[str, np.ndarray],
        base_info: dict[str, Any],
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        residual, info = self.controller(observation, base_action, base_info)
        self.last_residual = {key: value.copy() for key, value in residual.items()}
        self.last_info = dict(info)
        return residual, info

    def reset(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        self.last_residual = {}
        self.last_info = {}
        return self.controller.reset(options)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="examples/G1_RH56_TACTILE/outputs/demo_replay.npz",
        help="Input replay NPZ. If missing, a synthetic replay is created.",
    )
    parser.add_argument(
        "--output",
        default="examples/G1_RH56_TACTILE/outputs/replay_log.npz",
        help="Output policy log NPZ.",
    )
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--residual-clip", type=float, default=0.03)
    parser.add_argument("--history-length", type=int, default=10)
    parser.add_argument("--hand-action-lower", type=float, default=-1.0)
    parser.add_argument("--hand-action-upper", type=float, default=1.0)
    parser.add_argument("--hand-max-delta", type=float, default=0.05)
    parser.add_argument(
        "--language-instruction",
        default="pick up the object without slipping",
    )
    parser.add_argument("--demo-steps", type=int, default=80)
    return parser.parse_args()


def build_base_policy(args: argparse.Namespace) -> BasePolicy:
    if args.model_path is None:
        return DryRunG1Policy(strict=True)

    return Gr00tPolicy(
        embodiment_tag=EmbodimentTag.UNITREE_G1_RH56_TACTILE,
        model_path=args.model_path,
        device=args.device,
        strict=True,
    )


def mean_tactile(observation: dict[str, Any], key: str) -> float:
    tactile = observation["state"][key]
    return float(np.mean(np.abs(tactile[:, -1])))


def zeros_like_hand(action: dict[str, np.ndarray], key: str) -> np.ndarray:
    return np.zeros_like(action[key], dtype=np.float32)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        created = create_demo_replay(input_path, steps=args.demo_steps)
        print(f"Created synthetic replay: {created}")

    replay = NpzReplayAdapter(input_path, language_instruction=args.language_instruction)
    base_policy = build_base_policy(args)
    guarded_base_policy = TactileInputGuardPolicy(base_policy, strict=True)
    history_controller = HistoryAwareTactileResidualController(history_length=args.history_length)
    capturing_controller = CapturingResidualController(history_controller)
    tactile_policy = TactileResidualPolicyWrapper(
        guarded_base_policy,
        residual_controller=capturing_controller,
        residual_scale=args.residual_scale,
        residual_clip={
            "left_hand_joints": args.residual_clip,
            "right_hand_joints": args.residual_clip,
        },
        contact_gate=HistoryAwareBilateralContactGate(history_controller),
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

    steps = len(replay) if args.max_steps is None else min(args.max_steps, len(replay))
    log: dict[str, list[Any]] = {
        "step": [],
        "left_tactile_mean": [],
        "right_tactile_mean": [],
        "left_contact_gate": [],
        "right_contact_gate": [],
        "left_force_delta": [],
        "right_force_delta": [],
        "left_force_slope": [],
        "right_force_slope": [],
        "left_force_std": [],
        "right_force_std": [],
        "left_force_window_mean": [],
        "right_force_window_mean": [],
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

        # This second base-policy call is only for logging. The wrapper computes
        # its own base action internally, which keeps the demo path identical to
        # real policy use. For large checkpoints, prefer logging inside a wrapper.
        base_action, _ = base_policy.get_action(observation)
        corrected_action, info = policy.get_action(observation)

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
        gates = info["tactile_residual"]["contact_gate"]
        log["left_contact_gate"].append(gates["left_hand_joints"])
        log["right_contact_gate"].append(gates["right_hand_joints"])
        left_features = capturing_controller.last_info["left_tactile"]
        right_features = capturing_controller.last_info["right_tactile"]
        log["left_force_delta"].append(left_features["force_delta"][0])
        log["right_force_delta"].append(right_features["force_delta"][0])
        log["left_force_slope"].append(left_features["force_slope"][0])
        log["right_force_slope"].append(right_features["force_slope"][0])
        log["left_force_std"].append(left_features["force_std"][0])
        log["right_force_std"].append(right_features["force_std"][0])
        log["left_force_window_mean"].append(left_features["mean_force"][0])
        log["right_force_window_mean"].append(right_features["mean_force"][0])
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
    print(f"Saved replay log to {output_path}")
    print(f"Steps: {steps}")
    print(f"Base policy: {type(base_policy).__name__}")


if __name__ == "__main__":
    main()
