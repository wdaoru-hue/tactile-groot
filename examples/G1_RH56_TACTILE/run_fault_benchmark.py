# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a batch benchmark over tactile fault replay configurations."""

import argparse
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Any, Iterable

from fault_injector import FaultTarget, FaultType
from fault_metrics import FaultMetricThresholds, evaluate_fault_log
import numpy as np
from run_fault_replay import parse_args as parse_fault_replay_args, run_fault_replay


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_FAULT_TYPES = ("nan", "inf", "spike", "saturation", "stuck_zero", "noise", "delay")
DEFAULT_FAULT_TARGETS = ("left", "right", "both")
DEFAULT_START_STEPS = (10, 25, 40)
DEFAULT_DURATIONS = (5, 15, 30)


@dataclass(frozen=True)
class FaultBenchmarkCase:
    fault_type: FaultType
    fault_target: FaultTarget
    start_step: int
    duration: int
    magnitude: float
    delay_steps: int
    seed: int

    @property
    def case_id(self) -> str:
        return f"{self.fault_type}_{self.fault_target}_s{self.start_step:03d}_d{self.duration:03d}"


SUMMARY_FIELDS = (
    "case_id",
    "fault_type",
    "fault_target",
    "start_step",
    "duration",
    "magnitude",
    "delay_steps",
    "seed",
    "evaluation_mode",
    "passed",
    "final_finite_ratio",
    "invalid_detection_rate",
    "faulty_hand_gate_max",
    "target_hand_action_mae",
    "healthy_hand_action_mae",
    "healthy_hand_gate_mean",
    "input_guard_fault_rate",
    "execution_safety_intervention_ratio",
    "recovery_steps",
    "log_path",
    "metrics_path",
)


def parse_csv_strings(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def parse_csv_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in parse_csv_strings(value))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="examples/G1_RH56_TACTILE/outputs/demo_replay.npz",
    )
    parser.add_argument(
        "--output-dir",
        default="examples/G1_RH56_TACTILE/outputs/fault_benchmark",
    )
    parser.add_argument("--fault-types", default=",".join(DEFAULT_FAULT_TYPES))
    parser.add_argument("--fault-targets", default=",".join(DEFAULT_FAULT_TARGETS))
    parser.add_argument(
        "--start-steps",
        default=",".join(str(value) for value in DEFAULT_START_STEPS),
    )
    parser.add_argument(
        "--durations",
        default=",".join(str(value) for value in DEFAULT_DURATIONS),
    )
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
    parser.add_argument("--healthy-action-mae-max", type=float, default=1e-6)
    parser.add_argument("--recovery-action-tolerance", type=float, default=1e-6)
    parser.add_argument("--max-recovery-steps", type=int, default=10)
    parser.add_argument("--recovery-settle-steps", type=int, default=3)
    parser.add_argument(
        "--fail-on-threshold",
        action="store_true",
        help="Exit with status 1 when any strict benchmark case fails.",
    )
    return parser.parse_args()


def iter_fault_cases(args: argparse.Namespace) -> Iterable[FaultBenchmarkCase]:
    fault_types = parse_csv_strings(args.fault_types)
    fault_targets = parse_csv_strings(args.fault_targets)
    start_steps = parse_csv_ints(args.start_steps)
    durations = parse_csv_ints(args.durations)

    for fault_type in fault_types:
        if fault_type not in DEFAULT_FAULT_TYPES:
            raise ValueError(f"Unsupported fault type: {fault_type}")
        for fault_target in fault_targets:
            if fault_target not in DEFAULT_FAULT_TARGETS:
                raise ValueError(f"Unsupported fault target: {fault_target}")
            for start_step in start_steps:
                for duration in durations:
                    yield FaultBenchmarkCase(
                        fault_type=fault_type,  # type: ignore[arg-type]
                        fault_target=fault_target,  # type: ignore[arg-type]
                        start_step=start_step,
                        duration=duration,
                        magnitude=args.magnitude,
                        delay_steps=args.delay_steps,
                        seed=args.seed,
                    )


def build_fault_replay_args(
    benchmark_args: argparse.Namespace,
    case: FaultBenchmarkCase,
    log_path: Path,
) -> argparse.Namespace:
    args = parse_fault_replay_args([])
    args.input = benchmark_args.input
    args.output = str(log_path)
    args.fault_type = case.fault_type
    args.fault_target = case.fault_target
    args.start_step = case.start_step
    args.duration = case.duration
    args.magnitude = case.magnitude
    args.delay_steps = case.delay_steps
    args.seed = case.seed
    args.history_length = benchmark_args.history_length
    args.hand_action_lower = benchmark_args.hand_action_lower
    args.hand_action_upper = benchmark_args.hand_action_upper
    args.hand_max_delta = benchmark_args.hand_max_delta
    args.demo_steps = benchmark_args.demo_steps
    args.language_instruction = benchmark_args.language_instruction
    return args


def json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def row_from_metrics(
    case: FaultBenchmarkCase,
    metrics: dict[str, Any],
    *,
    log_path: Path,
    metrics_path: Path,
) -> dict[str, Any]:
    row = {
        **asdict(case),
        "case_id": case.case_id,
        "log_path": str(log_path),
        "metrics_path": str(metrics_path),
    }
    for key in SUMMARY_FIELDS:
        if key in row:
            continue
        row[key] = metrics.get(key)
    return row


def write_summary(output_dir: Path, rows: list[dict[str, Any]]) -> tuple[Path, Path]:
    csv_path = output_dir / "benchmark_summary.csv"
    json_path = output_dir / "benchmark_summary.json"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "case_count": len(rows),
        "passed_count": sum(bool(row["passed"]) for row in rows),
        "strict_case_count": sum(row["evaluation_mode"] == "strict_nonfinite" for row in rows),
        "strict_passed_count": sum(
            row["evaluation_mode"] == "strict_nonfinite" and bool(row["passed"]) for row in rows
        ),
        "rows": rows,
    }
    json_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=json_default) + "\n",
        encoding="utf-8",
    )
    return csv_path, json_path


def run_fault_benchmark(args: argparse.Namespace) -> list[dict[str, Any]]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    thresholds = FaultMetricThresholds(
        healthy_action_mae_max=args.healthy_action_mae_max,
        recovery_action_tolerance=args.recovery_action_tolerance,
        max_recovery_steps=args.max_recovery_steps,
        recovery_settle_steps=args.recovery_settle_steps,
    )

    cases = list(iter_fault_cases(args))
    rows: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        case_dir = output_dir / case.case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        log_path = case_dir / "fault_replay_log.npz"
        metrics_path = case_dir / "fault_metrics.json"
        print(f"[{index}/{len(cases)}] {case.case_id}")

        run_fault_replay(build_fault_replay_args(args, case, log_path))
        metrics = evaluate_fault_log(np.load(log_path, allow_pickle=False), thresholds=thresholds)
        metrics_path.write_text(
            json.dumps(metrics, indent=2, sort_keys=True, default=json_default) + "\n",
            encoding="utf-8",
        )
        rows.append(row_from_metrics(case, metrics, log_path=log_path, metrics_path=metrics_path))

    csv_path, json_path = write_summary(output_dir, rows)
    print(f"Saved benchmark CSV to {csv_path}")
    print(f"Saved benchmark JSON to {json_path}")

    if args.fail_on_threshold and any(not row["passed"] for row in rows):
        raise SystemExit(1)
    return rows


def main() -> None:
    run_fault_benchmark(parse_args())


if __name__ == "__main__":
    main()
