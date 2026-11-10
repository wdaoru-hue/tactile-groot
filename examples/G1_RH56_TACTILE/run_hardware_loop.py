# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a hardware-style control loop through an adapter and policy stack."""

import argparse
from pathlib import Path
import sys
import time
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
from inspire_dds_adapter import InspireDdsFeatureConfig  # noqa: E402
from real_robot_adapter import (  # noqa: E402
    AdapterConfig,
    MockG1Rh56Adapter,
    RealG1Rh56Adapter,
    RecordedInspireDdsAdapter,
    first_command,
    save_hardware_loop_log,
)
from run_policy import DryRunG1Policy  # noqa: E402
from tactile_input_guard import TactileInputGuardPolicy  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", choices=("mock", "dds-replay", "real"), default="mock")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--control-hz", type=float, default=20.0)
    parser.add_argument(
        "--output",
        default="examples/G1_RH56_TACTILE/outputs/hardware_loop_log.npz",
    )
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--history-length", type=int, default=10)
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--residual-clip", type=float, default=0.03)
    parser.add_argument("--hand-action-lower", type=float, default=-1.0)
    parser.add_argument("--hand-action-upper", type=float, default=1.0)
    parser.add_argument("--hand-max-delta", type=float, default=0.05)
    parser.add_argument("--left-tactile-force", type=float, default=0.02)
    parser.add_argument("--right-tactile-force", type=float, default=0.4)
    parser.add_argument("--tactile-ramp", type=float, default=0.01)
    parser.add_argument(
        "--dds-recording",
        default=None,
        help="Raw NPZ produced by record_dds_raw.py when --adapter dds-replay is used.",
    )
    parser.add_argument("--dds-baseline-duration-s", type=float, default=3.0)
    parser.add_argument("--dds-tactile-raw-full-scale", type=float, default=1000.0)
    parser.add_argument(
        "--language-instruction",
        default="pick up the object without slipping",
    )
    parser.add_argument(
        "--no-sleep",
        action="store_true",
        help="Run as fast as possible instead of sleeping to match control-hz.",
    )
    return parser.parse_args(argv)


def build_adapter(args: argparse.Namespace) -> RealG1Rh56Adapter:
    config = AdapterConfig(
        language_instruction=args.language_instruction,
        control_hz=args.control_hz,
    )
    if args.adapter == "mock":
        return MockG1Rh56Adapter(
            config,
            left_tactile_force=args.left_tactile_force,
            right_tactile_force=args.right_tactile_force,
            tactile_ramp=args.tactile_ramp,
        )
    if args.adapter == "dds-replay":
        if not args.dds_recording:
            raise ValueError("--dds-recording is required with --adapter dds-replay")
        return RecordedInspireDdsAdapter(
            args.dds_recording,
            config,
            feature_config=InspireDdsFeatureConfig(
                baseline_duration_s=args.dds_baseline_duration_s,
                tactile_raw_full_scale=args.dds_tactile_raw_full_scale,
            ),
        )
    return RealG1Rh56Adapter(config)


def build_base_policy(args: argparse.Namespace) -> BasePolicy:
    if args.model_path is None:
        return DryRunG1Policy(
            hand_target=getattr(args, "dry_run_hand_target", 0.0),
            strict=True,
        )
    return Gr00tPolicy(
        embodiment_tag=EmbodimentTag.UNITREE_G1_RH56_TACTILE,
        model_path=args.model_path,
        device=args.device,
        strict=True,
    )


def build_policy(args: argparse.Namespace, initial_safe_action: dict[str, np.ndarray]):
    base_policy = build_base_policy(args)
    guarded_base_policy = TactileInputGuardPolicy(base_policy, strict=True)
    residual_controller = HistoryAwareTactileResidualController(history_length=args.history_length)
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
        limits={"left_hand_joints": hand_limit, "right_hand_joints": hand_limit},
        initial_safe_action=initial_safe_action,
        strict=True,
    )
    return policy, base_policy


def mean_tactile(observation: dict[str, Any], key: str) -> float:
    return float(np.mean(np.abs(observation["state"][key][:, -1])))


def first_joint(action: dict[str, np.ndarray], key: str) -> float:
    return float(action[key][0, 0, 0])


def run_loop(args: argparse.Namespace) -> Path:
    adapter = build_adapter(args)
    adapter.connect()
    policy, base_policy = build_policy(args, adapter.get_safe_hold_action())
    step_count = (
        min(args.steps, len(adapter))
        if isinstance(adapter, RecordedInspireDdsAdapter)
        else args.steps
    )
    log: dict[str, list[Any]] = {
        "step": [],
        "loop_time_s": [],
        "left_tactile_mean": [],
        "right_tactile_mean": [],
        "left_gate": [],
        "right_gate": [],
        "execution_safety_intervened": [],
        "final_action_finite": [],
        "sent_left_hand_j0": [],
        "sent_right_hand_j0": [],
    }

    period_s = 1.0 / args.control_hz
    try:
        for step in range(step_count):
            loop_start = time.perf_counter()
            observation = adapter.read_observation()
            action, info = policy.get_action(observation)
            command = first_command(action)
            adapter.send_action(command)

            gates = info["tactile_residual"]["contact_gate"]
            log["step"].append(step)
            log["loop_time_s"].append(time.perf_counter() - loop_start)
            log["left_tactile_mean"].append(mean_tactile(observation, "left_tactile"))
            log["right_tactile_mean"].append(mean_tactile(observation, "right_tactile"))
            log["left_gate"].append(float(gates["left_hand_joints"]))
            log["right_gate"].append(float(gates["right_hand_joints"]))
            log["execution_safety_intervened"].append(float(info["execution_safety"]["intervened"]))
            log["final_action_finite"].append(
                float(all(np.all(np.isfinite(value)) for value in command.values()))
            )
            log["sent_left_hand_j0"].append(first_joint(command, "left_hand_joints"))
            log["sent_right_hand_j0"].append(first_joint(command, "right_hand_joints"))

            elapsed = time.perf_counter() - loop_start
            if not args.no_sleep and elapsed < period_s:
                time.sleep(period_s - elapsed)
    finally:
        adapter.close()

    output = save_hardware_loop_log(args.output, log)
    print(f"Saved hardware loop log to {output}")
    print(f"Adapter: {type(adapter).__name__}")
    print(f"Base policy: {type(base_policy).__name__}")
    print(f"Steps: {step_count}")
    print(f"All commands finite: {bool(np.all(log['final_action_finite']))}")
    return output


def main() -> None:
    run_loop(parse_args())


if __name__ == "__main__":
    main()
