# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Generate deterministic train/validation MuJoCo tactile-state trajectories."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Literal

from mujoco_grasp_v3_2 import (
    MujocoGraspV32Config,
    run_mujoco_grasp_v3_2,
    save_mujoco_grasp_v3_2_report,
)


EXAMPLE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = EXAMPLE_DIR / "outputs" / "tactile_state_multitrajectory_v1" / "data"


@dataclass(frozen=True)
class TactileTrajectoryScenario:
    """One held-out physical/sensor variation for trajectory generation."""

    name: str
    split: Literal["train", "val", "test"]
    seed: int
    object_position: tuple[float, float, float]
    object_radius_m: float
    object_half_height_m: float
    object_mass_kg: float
    sliding_friction: float
    tactile_noise_std: float
    tactile_delay_steps: int
    ring_command: float
    little_command: float
    lift_steps: int = 1200
    hold_steps: int = 700
    middle_command: float = 0.8
    thumb_rotation_command: float = 0.5
    thumb_command: float = 0.4
    index_command: float = 0.8
    object_yaw: float = 0.0
    lift_height_m: float = 0.1
    tactile_smoothing: float = 0.75
    residual_enabled: bool = True
    contact_probe_finger: str | None = None
    contact_probe_cycles: int = 0
    contact_probe_start_step: int = 100
    contact_probe_release_delta: float = 0.3
    contact_probe_recovery_close_delta: float = 0.0
    contact_probe_release_steps: int = 80
    contact_probe_released_steps: int = 80
    contact_probe_recontact_steps: int = 120
    contact_probe_recovery_steps: int = 180

    def validate(self) -> None:
        if not self.name or self.split not in ("train", "val", "test"):
            raise ValueError("scenario requires a name and train/val/test split")
        if self.object_radius_m <= 0 or self.object_half_height_m <= 0:
            raise ValueError("object dimensions must be positive")
        if self.object_mass_kg <= 0 or self.sliding_friction <= 0:
            raise ValueError("mass and friction must be positive")
        if self.tactile_noise_std < 0 or self.tactile_delay_steps < 0:
            raise ValueError("tactile noise and delay must be non-negative")
        finger_commands = (
            self.thumb_rotation_command,
            self.thumb_command,
            self.index_command,
            self.middle_command,
            self.ring_command,
            self.little_command,
        )
        if any(not 0 <= command <= 1 for command in finger_commands):
            raise ValueError("finger commands must be in [0, 1]")
        if self.lift_steps <= 0 or self.hold_steps <= 0:
            raise ValueError("lift and hold steps must be positive")
        if self.lift_height_m <= 0:
            raise ValueError("lift height must be positive")
        if not 0 <= self.tactile_smoothing < 1:
            raise ValueError("tactile smoothing must be in [0, 1)")
        if self.contact_probe_finger is not None and self.contact_probe_finger not in (
            "thumb",
            "index",
            "middle",
            "ring",
            "little",
        ):
            raise ValueError("contact probe finger is invalid")
        if self.contact_probe_cycles < 0:
            raise ValueError("contact probe cycles must be non-negative")


def default_scenarios() -> tuple[TactileTrajectoryScenario, ...]:
    """Return seven train, four validation, and three independent test scenarios."""
    return (
        TactileTrajectoryScenario(
            "train_00_nominal",
            "train",
            10,
            (0.460, -0.110, 0.850),
            0.0200,
            0.050,
            0.030,
            3.00,
            0.000,
            0,
            0.80,
            0.80,
        ),
        TactileTrajectoryScenario(
            "train_01_pose_noise",
            "train",
            11,
            (0.464, -0.113, 0.850),
            0.0200,
            0.050,
            0.030,
            3.00,
            0.005,
            0,
            0.80,
            0.80,
        ),
        TactileTrajectoryScenario(
            "train_02_low_friction",
            "train",
            12,
            (0.456, -0.107, 0.850),
            0.0190,
            0.050,
            0.028,
            2.40,
            0.010,
            0,
            0.78,
            0.82,
        ),
        TactileTrajectoryScenario(
            "train_03_high_friction",
            "train",
            13,
            (0.462, -0.106, 0.850),
            0.0210,
            0.050,
            0.035,
            3.60,
            0.008,
            1,
            0.82,
            0.78,
        ),
        TactileTrajectoryScenario(
            "train_04_heavy_delayed",
            "train",
            14,
            (0.458, -0.114, 0.850),
            0.0205,
            0.052,
            0.040,
            2.70,
            0.012,
            2,
            0.76,
            0.84,
        ),
        TactileTrajectoryScenario(
            "train_05_light_asymmetric",
            "train",
            15,
            (0.463, -0.108, 0.850),
            0.0195,
            0.048,
            0.025,
            3.30,
            0.004,
            1,
            0.84,
            0.76,
        ),
        TactileTrajectoryScenario(
            "train_06_balanced_little",
            "train",
            16,
            (0.459, -0.112, 0.850),
            0.0202,
            0.051,
            0.033,
            3.15,
            0.009,
            2,
            0.82,
            0.90,
        ),
        TactileTrajectoryScenario(
            "val_00_intermediate_low",
            "val",
            101,
            (0.463, -0.114, 0.850),
            0.0205,
            0.051,
            0.032,
            2.55,
            0.007,
            1,
            0.88,
            0.82,
        ),
        TactileTrajectoryScenario(
            "val_01_intermediate_high",
            "val",
            102,
            (0.457, -0.106, 0.850),
            0.0195,
            0.049,
            0.038,
            3.45,
            0.011,
            2,
            0.82,
            0.78,
        ),
        TactileTrajectoryScenario(
            "val_02_unseen_sensor",
            "val",
            103,
            (0.465, -0.107, 0.850),
            0.0215,
            0.052,
            0.027,
            2.85,
            0.015,
            3,
            0.86,
            0.81,
        ),
        TactileTrajectoryScenario(
            "val_03_balanced_digits",
            "val",
            104,
            (0.461, -0.111, 0.850),
            0.0201,
            0.050,
            0.034,
            3.20,
            0.013,
            1,
            0.82,
            0.88,
        ),
        TactileTrajectoryScenario(
            "test_00_balanced_unseen",
            "test",
            201,
            (0.4595, -0.1095, 0.850),
            0.0203,
            0.0505,
            0.031,
            3.10,
            0.006,
            1,
            0.90,
            0.86,
        ),
        TactileTrajectoryScenario(
            "test_01_high_friction_fast_lift",
            "test",
            202,
            (0.4615, -0.1080, 0.850),
            0.0210,
            0.051,
            0.042,
            3.90,
            0.010,
            2,
            0.85,
            0.86,
            lift_steps=900,
            hold_steps=900,
        ),
        TactileTrajectoryScenario(
            "test_02_little_sensor_shift",
            "test",
            203,
            (0.4580, -0.1130, 0.850),
            0.0204,
            0.052,
            0.029,
            2.65,
            0.018,
            4,
            0.80,
            0.94,
            lift_steps=1100,
            hold_steps=800,
            middle_command=0.95,
        ),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--split", choices=("all", "train", "val", "test"), default="all")
    parser.add_argument(
        "--scenario",
        action="append",
        default=[],
        help="Generate only the named scenario. Repeat to select multiple scenarios.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--require-success", action="store_true")
    return parser.parse_args(argv)


def generate_scenarios(
    scenarios: tuple[TactileTrajectoryScenario, ...],
    output_dir: Path,
    *,
    overwrite: bool,
    require_success: bool,
) -> dict:
    """Generate all scenarios and return a serializable manifest."""
    names = [scenario.name for scenario in scenarios]
    if len(names) != len(set(names)):
        raise ValueError("scenario names must be unique")
    manifest_path = output_dir / "manifest.json"
    existing_runs = []
    if manifest_path.is_file():
        existing_runs = json.loads(manifest_path.read_text(encoding="utf-8")).get("runs", [])
    generated_runs = []
    for scenario in scenarios:
        scenario.validate()
        split_dir = output_dir / scenario.split
        trace_path = split_dir / f"{scenario.name}.npz"
        scene_path = split_dir / "generated" / f"{scenario.name}.xml"
        report_path = split_dir / "reports" / f"{scenario.name}.json"
        if trace_path.is_file() and not overwrite:
            saved_report = json.loads(report_path.read_text(encoding="utf-8"))
            generated_runs.append(
                {
                    "scenario": asdict(scenario),
                    "trace_path": str(trace_path.resolve()),
                    "report_path": str(report_path.resolve()),
                    "grasp_success": saved_report["grasp_success"],
                    "simulation_stable": saved_report["simulation_stable"],
                    "reused": True,
                }
            )
            print(f"Reused {scenario.name}: {trace_path}")
            continue

        config = _scenario_config(scenario, scene_path=scene_path, trace_path=trace_path)
        result = run_mujoco_grasp_v3_2(config)
        save_mujoco_grasp_v3_2_report(report_path, result)
        if require_success and not result.grasp_success:
            raise RuntimeError(f"{scenario.name} did not satisfy grasp success criteria")
        generated_runs.append(
            {
                "scenario": asdict(scenario),
                "trace_path": str(trace_path.resolve()),
                "report_path": str(report_path.resolve()),
                "grasp_success": result.grasp_success,
                "simulation_stable": result.simulation_stable,
                "reused": False,
            }
        )
        print(
            f"Generated {scenario.name}: success={result.grasp_success}, "
            f"stable={result.simulation_stable}, steps={result.completed_steps}"
        )

    runs_by_name = {run["scenario"]["name"]: run for run in existing_runs}
    runs_by_name.update({run["scenario"]["name"]: run for run in generated_runs})
    runs = sorted(
        runs_by_name.values(),
        key=lambda run: (run["scenario"]["split"], run["scenario"]["name"]),
    )
    manifest = {
        "schema_version": 1,
        "output_dir": str(output_dir.resolve()),
        "train_count": sum(run["scenario"]["split"] == "train" for run in runs),
        "val_count": sum(run["scenario"]["split"] == "val" for run in runs),
        "test_count": sum(run["scenario"]["split"] == "test" for run in runs),
        "runs": runs,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _scenario_config(
    scenario: TactileTrajectoryScenario,
    *,
    scene_path: Path,
    trace_path: Path,
) -> MujocoGraspV32Config:
    return MujocoGraspV32Config(
        generated_scene_path=scene_path,
        object_position=scenario.object_position,
        object_yaw=scenario.object_yaw,
        object_half_size=(
            scenario.object_radius_m,
            scenario.object_radius_m,
            scenario.object_half_height_m,
        ),
        object_mass=scenario.object_mass_kg,
        object_friction=(scenario.sliding_friction, 0.1, 0.01),
        grasp_hand_command=(
            scenario.thumb_rotation_command,
            scenario.thumb_command,
            scenario.index_command,
            scenario.middle_command,
            scenario.ring_command,
            scenario.little_command,
        ),
        lift_height=scenario.lift_height_m,
        tactile_smoothing=scenario.tactile_smoothing,
        residual_enabled=scenario.residual_enabled,
        contact_probe_finger=scenario.contact_probe_finger,
        contact_probe_cycles=scenario.contact_probe_cycles,
        contact_probe_start_step=scenario.contact_probe_start_step,
        contact_probe_release_delta=scenario.contact_probe_release_delta,
        contact_probe_recovery_close_delta=scenario.contact_probe_recovery_close_delta,
        contact_probe_release_steps=scenario.contact_probe_release_steps,
        contact_probe_released_steps=scenario.contact_probe_released_steps,
        contact_probe_recontact_steps=scenario.contact_probe_recontact_steps,
        contact_probe_recovery_steps=scenario.contact_probe_recovery_steps,
        tactile_noise_std=scenario.tactile_noise_std,
        tactile_delay_steps=scenario.tactile_delay_steps,
        tactile_seed=scenario.seed,
        lift_steps=scenario.lift_steps,
        hold_steps=scenario.hold_steps,
        gui=False,
        realtime=False,
        render_snapshot=False,
        snapshot_path=None,
        trace_path=trace_path,
        gl_backend="egl",
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    scenarios = default_scenarios()
    if args.split != "all":
        scenarios = tuple(scenario for scenario in scenarios if scenario.split == args.split)
    if args.scenario:
        selected_names = set(args.scenario)
        scenarios = tuple(scenario for scenario in scenarios if scenario.name in selected_names)
        missing = selected_names - {scenario.name for scenario in scenarios}
        if missing:
            raise ValueError(f"unknown or split-filtered scenarios: {sorted(missing)}")
    if not scenarios:
        raise ValueError("no scenarios selected")
    manifest = generate_scenarios(
        scenarios,
        args.output_dir,
        overwrite=args.overwrite,
        require_success=args.require_success,
    )
    print(
        f"Saved {manifest['train_count']} train, {manifest['val_count']} validation, and "
        f"{manifest['test_count']} test trajectories to {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
