# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run clean and fault-injected tactile replays through the policy stack."""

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
from fault_injector import TactileFaultInjector, TactileFaultSpec  # noqa: E402
from gr00t.policy import (  # noqa: E402
    ActionSafetyLimit,
    ExecutionSafetyPolicyWrapper,
    TactileResidualPolicyWrapper,
)
from replay_adapter import NpzReplayAdapter, create_demo_replay  # noqa: E402
from run_policy import DryRunG1Policy  # noqa: E402
from schema import make_zero_action  # noqa: E402
from tactile_input_guard import TactileInputGuardPolicy  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="examples/G1_RH56_TACTILE/outputs/demo_replay.npz",
    )
    parser.add_argument(
        "--output",
        default="examples/G1_RH56_TACTILE/outputs/fault_replay_log.npz",
    )
    parser.add_argument(
        "--fault-type",
        choices=("nan", "inf", "spike", "saturation", "stuck_zero", "noise", "delay"),
        default="nan",
    )
    parser.add_argument("--fault-target", choices=("left", "right", "both"), default="left")
    parser.add_argument("--start-step", type=int, default=25)
    parser.add_argument("--duration", type=int, default=15)
    parser.add_argument("--magnitude", type=float, default=1.0)
    parser.add_argument("--delay-steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--history-length", type=int, default=10)
    parser.add_argument("--hand-action-lower", type=float, default=-1.0)
    parser.add_argument("--hand-action-upper", type=float, default=1.0)
    parser.add_argument("--hand-max-delta", type=float, default=0.05)
    parser.add_argument("--demo-steps", type=int, default=80)
    parser.add_argument(
        "--language-instruction",
        default="pick up the object without slipping",
    )
    return parser.parse_args(argv)


def build_policy(args: argparse.Namespace):
    base = DryRunG1Policy(strict=True)
    guarded_base = TactileInputGuardPolicy(base, strict=True)
    controller = HistoryAwareTactileResidualController(history_length=args.history_length)
    tactile_policy = TactileResidualPolicyWrapper(
        guarded_base,
        residual_controller=controller,
        residual_scale=1.0,
        residual_clip={"left_hand_joints": 0.03, "right_hand_joints": 0.03},
        contact_gate=HistoryAwareBilateralContactGate(controller),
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
    return policy


def scalar_diagnostic(info: dict[str, Any], tactile_key: str, key: str, default=np.nan) -> float:
    tactile_info = info.get("residual_controller", {}).get(tactile_key, {})
    value = tactile_info.get(key, default)
    if isinstance(value, list):
        return float(value[0])
    return float(value)


def first_joint(action: dict[str, np.ndarray], key: str) -> float:
    return float(action[key][0, 0, 0])


def finite_mean_abs(value: np.ndarray) -> float:
    finite = np.abs(value[np.isfinite(value)])
    return float(np.mean(finite)) if finite.size else np.nan


def run_fault_replay(args: argparse.Namespace) -> Path:
    """Run one clean-vs-fault replay and save its NPZ log."""
    input_path = Path(args.input)
    if not input_path.exists():
        create_demo_replay(input_path, steps=args.demo_steps)

    replay = NpzReplayAdapter(input_path, language_instruction=args.language_instruction)
    injector = TactileFaultInjector(
        TactileFaultSpec(
            fault_type=args.fault_type,
            start_step=args.start_step,
            duration=args.duration,
            target=args.fault_target,
            magnitude=args.magnitude,
            delay_steps=args.delay_steps,
            seed=args.seed,
        )
    )
    clean_policy = build_policy(args)
    faulty_policy = build_policy(args)

    log: dict[str, list[float]] = {
        "step": [],
        "fault_active": [],
        "left_tactile_mean": [],
        "right_tactile_mean": [],
        "left_valid": [],
        "right_valid": [],
        "left_gate": [],
        "right_gate": [],
        "clean_left_action": [],
        "faulty_left_action": [],
        "clean_right_action": [],
        "faulty_right_action": [],
        "input_guard_intervened": [],
        "execution_safety_intervened": [],
        "final_action_finite": [],
    }

    for step in range(len(replay)):
        clean_observation = replay.get_observation(step)
        faulty_observation, fault_info = injector.apply(clean_observation, step)
        clean_action, _ = clean_policy.get_action(clean_observation)
        faulty_action, info = faulty_policy.get_action(faulty_observation)
        gates = info["tactile_residual"]["contact_gate"]

        log["step"].append(float(step))
        log["fault_active"].append(float(fault_info["fault_active"]))
        log["left_tactile_mean"].append(
            finite_mean_abs(faulty_observation["state"]["left_tactile"])
        )
        log["right_tactile_mean"].append(
            finite_mean_abs(faulty_observation["state"]["right_tactile"])
        )
        log["left_valid"].append(scalar_diagnostic(info, "left_tactile", "valid", default=False))
        log["right_valid"].append(scalar_diagnostic(info, "right_tactile", "valid", default=False))
        log["left_gate"].append(float(gates["left_hand_joints"]))
        log["right_gate"].append(float(gates["right_hand_joints"]))
        log["clean_left_action"].append(first_joint(clean_action, "left_hand_joints"))
        log["faulty_left_action"].append(first_joint(faulty_action, "left_hand_joints"))
        log["clean_right_action"].append(first_joint(clean_action, "right_hand_joints"))
        log["faulty_right_action"].append(first_joint(faulty_action, "right_hand_joints"))
        log["input_guard_intervened"].append(float(info["tactile_input_guard"]["intervened"]))
        log["execution_safety_intervened"].append(float(info["execution_safety"]["intervened"]))
        log["final_action_finite"].append(
            float(all(np.all(np.isfinite(value)) for value in faulty_action.values()))
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        fault_type=np.asarray(args.fault_type),
        fault_target=np.asarray(args.fault_target),
        **{key: np.asarray(value, dtype=np.float32) for key, value in log.items()},
    )
    print(f"Saved fault replay log to {output}")
    print(f"Fault: {args.fault_type}, target: {args.fault_target}")
    print(f"All final actions finite: {bool(np.all(log['final_action_finite']))}")
    return output


def main() -> None:
    run_fault_replay(parse_args())


if __name__ == "__main__":
    main()
