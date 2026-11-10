# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Paired domain-randomization benchmark for the MuJoCo V3.2 tactile grasp."""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import asdict, dataclass, field, replace
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Literal

from mujoco_grasp_v3_2 import MujocoGraspV32Config, run_mujoco_grasp_v3_2
from mujoco_rh56_v2 import EXAMPLE_DIR
import numpy as np


DEFAULT_OUTPUT_DIR = EXAMPLE_DIR / "outputs" / "mujoco_grasp_v3_3"
DEFAULT_CONTACT_ATTRIBUTION_OUTPUT_DIR = DEFAULT_OUTPUT_DIR / "contact_dynamics_attribution"
DEFAULT_LOW_FRICTION_REPEAT_OUTPUT_DIR = DEFAULT_OUTPUT_DIR / "low_friction_repeat"
DEFAULT_CONTROLLER_ABLATION_OUTPUT_DIR = DEFAULT_OUTPUT_DIR / "controller_ablation_thumb04"
RunMode = Literal["baseline", "residual"]
TracePolicy = Literal["none", "failures", "all"]
BaselineController = Literal["none", "legacy_slip"]
ControllerVariant = Literal[
    "no_residual",
    "legacy_slip",
    "slip_confidence",
    "slip_confidence_no_thumb_close",
]
CONTROLLER_ABLATION_VARIANTS: tuple[ControllerVariant, ...] = (
    "no_residual",
    "legacy_slip",
    "slip_confidence",
    "slip_confidence_no_thumb_close",
)
V33_PROFILES = (
    "nominal",
    "contact_dynamics",
    "geometry",
    "combined",
    "friction_only",
    "noise_only",
    "delay_only",
    "contact_combined",
    "low_friction_repeat",
)

RUN_FIELDS = (
    "case_id",
    "case_index",
    "scenario_seed",
    "profile",
    "friction_level_index",
    "repeat_index",
    "mode",
    "controller_variant",
    "residual_enabled",
    "adaptive_stabilization_enabled",
    "slip_confidence_enabled",
    "block_positive_thumb_residual",
    "object_shape",
    "object_mass",
    "sliding_friction",
    "size_scale",
    "object_half_size_x",
    "object_half_size_y",
    "object_half_size_z",
    "object_position_x",
    "object_position_y",
    "object_position_z",
    "object_yaw_deg",
    "tactile_noise_std",
    "tactile_delay_steps",
    "run_completed",
    "state_finite",
    "simulation_stable",
    "grasp_success",
    "benchmark_success",
    "dropped_after_lift",
    "final_bottom_clearance",
    "hold_lifted_fraction",
    "hold_tactile_contact_fraction",
    "peak_normalized_tactile",
    "hold_mean_normalized_tactile",
    "hold_normalized_tactile_std",
    "hold_final_vertical_drift_relative_to_hand",
    "hold_max_downward_slip_relative_to_hand",
    "hold_mean_thumb_vertical_force",
    "hold_peak_thumb_downward_force",
    "hold_axis_tilt_change_deg",
    "hold_mean_hand_torque_norm",
    "hold_contact_collapse_time_s",
    "time_to_drop_after_lift_s",
    "right_gate_active_fraction",
    "residual_active_steps",
    "max_abs_residual",
    "safety_intervention_steps",
    "safety_cooldown_steps",
    "slip_event_steps",
    "high_slip_confidence_steps",
    "mean_slip_confidence",
    "peak_slip_confidence",
    "mean_adaptive_gain",
    "wall_time_s",
    "trace_path",
    "error",
)

PAIR_FIELDS = (
    "case_id",
    "case_index",
    "scenario_seed",
    "profile",
    "friction_level_index",
    "repeat_index",
    "baseline_controller_variant",
    "residual_controller_variant",
    "object_shape",
    "object_mass",
    "sliding_friction",
    "size_scale",
    "object_position_x",
    "object_position_y",
    "object_yaw_deg",
    "tactile_noise_std",
    "tactile_delay_steps",
    "outcome",
    "baseline_completed",
    "residual_completed",
    "baseline_success",
    "residual_success",
    "success_delta",
    "baseline_dropped",
    "residual_dropped",
    "baseline_final_clearance",
    "residual_final_clearance",
    "clearance_delta",
    "baseline_hold_tactile_std",
    "residual_hold_tactile_std",
    "tactile_std_reduction",
    "tactile_std_reduction_pct",
    "baseline_peak_tactile",
    "residual_peak_tactile",
    "peak_tactile_reduction",
    "baseline_hold_contact_fraction",
    "residual_hold_contact_fraction",
    "hold_contact_delta",
    "residual_active_steps",
    "max_abs_residual",
    "safety_intervention_steps",
    "safety_cooldown_steps",
    "slip_event_steps",
    "high_slip_confidence_steps",
    "mean_slip_confidence",
    "peak_slip_confidence",
    "mean_adaptive_gain",
)

ABLATION_SUMMARY_FIELDS = (
    "controller_variant",
    "run_count",
    "completed_count",
    "successful_count",
    "error_count",
    "success_rate",
    "drop_rate",
    "mean_final_clearance",
    "mean_hold_tactile_std",
    "mean_final_vertical_drift",
    "mean_max_downward_slip",
    "mean_axis_tilt_change_deg",
    "mean_thumb_vertical_force",
    "mean_peak_thumb_downward_force",
    "mean_hand_torque_norm",
    "mean_contact_collapse_time_s",
    "mean_time_to_drop_after_lift_s",
    "mean_residual_active_steps",
    "mean_safety_intervention_steps",
    "mean_slip_event_steps",
    "successful_mean_max_downward_slip",
    "successful_mean_axis_tilt_change_deg",
    "successful_mean_thumb_vertical_force",
    "successful_mean_peak_thumb_downward_force",
    "successful_mean_hand_torque_norm",
    "successful_mean_hold_tactile_std",
)


@dataclass(frozen=True)
class V33RandomizationConfig:
    """Ranges used to generate reproducible V3.3 grasp scenarios."""

    case_count: int = 4
    seed: int = 33
    object_shapes: tuple[str, ...] = ("cylinder", "box")
    object_mass_range: tuple[float, float] = (0.02, 0.06)
    sliding_friction_range: tuple[float, float] = (0.5, 3.0)
    size_scale_range: tuple[float, float] = (0.85, 1.15)
    object_xy_jitter: float = 0.008
    object_yaw_deg_range: tuple[float, float] = (-10.0, 10.0)
    tactile_noise_std_range: tuple[float, float] = (0.0, 0.02)
    tactile_delay_steps_range: tuple[int, int] = (0, 5)
    scenario_profiles: tuple[str, ...] | None = None
    friction_level_count: int = 4
    friction_repeats_per_level: int = 3

    def validate(self) -> None:
        if self.case_count <= 0:
            raise ValueError("case_count must be positive")
        if self.scenario_profiles is not None:
            if len(self.scenario_profiles) != self.case_count:
                raise ValueError("scenario_profiles length must equal case_count")
            unsupported = set(self.scenario_profiles) - set(V33_PROFILES)
            if unsupported:
                raise ValueError(f"unsupported scenario profiles: {sorted(unsupported)}")
            repeat_case_count = self.scenario_profiles.count("low_friction_repeat")
            expected_repeat_cases = self.friction_level_count * self.friction_repeats_per_level
            if repeat_case_count and repeat_case_count != expected_repeat_cases:
                raise ValueError(
                    "low_friction_repeat profile count must equal "
                    "friction_level_count * friction_repeats_per_level"
                )
        if not self.object_shapes or any(
            shape not in ("box", "cylinder") for shape in self.object_shapes
        ):
            raise ValueError("object_shapes must contain box and/or cylinder")
        _validate_float_range(
            "object_mass_range",
            self.object_mass_range,
            lower_bound=0.0,
            strict_lower_bound=True,
        )
        _validate_float_range(
            "sliding_friction_range",
            self.sliding_friction_range,
            lower_bound=0.0,
        )
        _validate_float_range(
            "size_scale_range",
            self.size_scale_range,
            lower_bound=0.0,
            strict_lower_bound=True,
        )
        _validate_float_range("object_yaw_deg_range", self.object_yaw_deg_range)
        _validate_float_range(
            "tactile_noise_std_range",
            self.tactile_noise_std_range,
            lower_bound=0.0,
        )
        if self.object_xy_jitter < 0:
            raise ValueError("object_xy_jitter must be non-negative")
        if self.friction_level_count <= 0 or self.friction_repeats_per_level <= 0:
            raise ValueError("friction level count and repeats per level must be positive")
        delay_low, delay_high = self.tactile_delay_steps_range
        if delay_low < 0 or delay_high < delay_low:
            raise ValueError("tactile_delay_steps_range must be ordered and non-negative")


@dataclass(frozen=True)
class MujocoGraspV33Config:
    """Batch benchmark settings and the fixed V3.2 controller configuration."""

    output_dir: Path = DEFAULT_OUTPUT_DIR
    randomization: V33RandomizationConfig = field(default_factory=V33RandomizationConfig)
    base_grasp_config: MujocoGraspV32Config = field(
        default_factory=lambda: MujocoGraspV32Config(
            gui=False,
            realtime=False,
            render_snapshot=False,
            snapshot_path=None,
            trace_path=None,
            gl_backend="egl",
        )
    )
    trace_policy: TracePolicy = "failures"
    continue_on_error: bool = True
    baseline_controller: BaselineController = "none"

    def validate(self) -> None:
        self.randomization.validate()
        self.base_grasp_config.validate()
        if self.base_grasp_config.gui:
            raise ValueError("V3.3 benchmark requires a headless base_grasp_config")
        if self.trace_policy not in ("none", "failures", "all"):
            raise ValueError("trace_policy must be none, failures, or all")
        if self.baseline_controller not in ("none", "legacy_slip"):
            raise ValueError("baseline_controller must be none or legacy_slip")


@dataclass(frozen=True)
class V33ControllerAblationConfig:
    """Four-way controller ablation over one shared V3.3 scenario schedule."""

    output_dir: Path = DEFAULT_CONTROLLER_ABLATION_OUTPUT_DIR
    randomization: V33RandomizationConfig = field(default_factory=V33RandomizationConfig)
    base_grasp_config: MujocoGraspV32Config = field(
        default_factory=lambda: MujocoGraspV32Config(
            gui=False,
            realtime=False,
            render_snapshot=False,
            snapshot_path=None,
            trace_path=None,
            gl_backend="egl",
            adaptive_stabilization_enabled=True,
        )
    )
    variants: tuple[ControllerVariant, ...] = CONTROLLER_ABLATION_VARIANTS
    trace_policy: TracePolicy = "failures"
    continue_on_error: bool = True

    def validate(self) -> None:
        self.randomization.validate()
        self.base_grasp_config.validate()
        if self.base_grasp_config.gui:
            raise ValueError("controller ablation requires a headless base_grasp_config")
        if self.trace_policy not in ("none", "failures", "all"):
            raise ValueError("trace_policy must be none, failures, or all")
        if not self.variants or len(set(self.variants)) != len(self.variants):
            raise ValueError("controller ablation variants must be non-empty and unique")
        unsupported = set(self.variants) - set(CONTROLLER_ABLATION_VARIANTS)
        if unsupported:
            raise ValueError(f"unsupported controller variants: {sorted(unsupported)}")


@dataclass(frozen=True)
class V33Scenario:
    case_id: str
    case_index: int
    scenario_seed: int
    profile: str
    friction_level_index: int
    repeat_index: int
    object_shape: Literal["box", "cylinder"]
    object_mass: float
    sliding_friction: float
    size_scale: float
    object_half_size: tuple[float, float, float]
    object_position: tuple[float, float, float]
    object_yaw_deg: float
    tactile_noise_std: float
    tactile_delay_steps: int

    def flat_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "case_index": self.case_index,
            "scenario_seed": self.scenario_seed,
            "profile": self.profile,
            "friction_level_index": self.friction_level_index,
            "repeat_index": self.repeat_index,
            "object_shape": self.object_shape,
            "object_mass": self.object_mass,
            "sliding_friction": self.sliding_friction,
            "size_scale": self.size_scale,
            "object_half_size_x": self.object_half_size[0],
            "object_half_size_y": self.object_half_size[1],
            "object_half_size_z": self.object_half_size[2],
            "object_position_x": self.object_position[0],
            "object_position_y": self.object_position[1],
            "object_position_z": self.object_position[2],
            "object_yaw_deg": self.object_yaw_deg,
            "tactile_noise_std": self.tactile_noise_std,
            "tactile_delay_steps": self.tactile_delay_steps,
        }


@dataclass(frozen=True)
class V33BenchmarkResult:
    scenarios: tuple[V33Scenario, ...]
    run_rows: tuple[dict[str, Any], ...]
    pair_rows: tuple[dict[str, Any], ...]
    aggregate: dict[str, Any]
    scenario_path: Path
    runs_path: Path
    pairs_path: Path
    summary_path: Path


@dataclass(frozen=True)
class V33ControllerAblationResult:
    scenarios: tuple[V33Scenario, ...]
    run_rows: tuple[dict[str, Any], ...]
    variant_rows: tuple[dict[str, Any], ...]
    aggregate: dict[str, Any]
    scenario_path: Path
    runs_path: Path
    variants_path: Path
    summary_path: Path


def generate_v33_scenarios(
    config: MujocoGraspV33Config | V33ControllerAblationConfig,
) -> tuple[V33Scenario, ...]:
    """Generate stable, independently seeded randomization cases."""
    config.validate()
    randomization = config.randomization
    base = config.base_grasp_config
    children = np.random.SeedSequence(randomization.seed).spawn(randomization.case_count)
    profiles = _scenario_profiles(randomization)
    profile_totals = Counter(profiles)
    profile_seen: Counter[str] = Counter()
    scenarios = []
    for case_index, (child, profile) in enumerate(zip(children, profiles, strict=True)):
        scenario_seed = int(child.generate_state(1, dtype=np.uint32)[0])
        rng = np.random.default_rng(child)
        profile_index = profile_seen[profile]
        profile_seen[profile] += 1
        repeat_friction = profile == "low_friction_repeat"
        randomize_dynamics = profile in ("contact_dynamics", "combined") or repeat_friction
        randomize_geometry = profile in ("geometry", "combined") or repeat_friction
        randomize_mass = randomize_dynamics
        randomize_friction = randomize_dynamics or profile in (
            "friction_only",
            "contact_combined",
        )
        randomize_noise = randomize_dynamics or profile in (
            "noise_only",
            "contact_combined",
        )
        randomize_delay = randomize_dynamics or profile in (
            "delay_only",
            "contact_combined",
        )
        shape = (
            str(rng.choice(randomization.object_shapes))
            if randomize_geometry
            else base.object_shape
        )
        mass = (
            float(rng.uniform(*randomization.object_mass_range))
            if randomize_mass
            else base.object_mass
        )
        friction_level_index = -1
        repeat_index = -1
        if profile == "friction_only":
            friction_level_index = profile_index
            repeat_index = 0
            sliding_friction = _float_level(
                randomization.sliding_friction_range,
                profile_index,
                profile_totals[profile],
            )
        elif repeat_friction:
            friction_level_index = profile_index // randomization.friction_repeats_per_level
            repeat_index = profile_index % randomization.friction_repeats_per_level
            sliding_friction = _float_level(
                randomization.sliding_friction_range,
                friction_level_index,
                randomization.friction_level_count,
            )
        elif randomize_friction:
            sliding_friction = float(rng.uniform(*randomization.sliding_friction_range))
        else:
            sliding_friction = base.object_friction[0]
        size_scale = (
            float(rng.uniform(*randomization.size_scale_range)) if randomize_geometry else 1.0
        )
        half_size = tuple(
            float(value * size_scale) for value in config.base_grasp_config.object_half_size
        )
        jitter = (
            rng.uniform(
                -randomization.object_xy_jitter,
                randomization.object_xy_jitter,
                size=2,
            )
            if randomize_geometry
            else np.zeros(2)
        )
        position = (
            float(base.object_position[0] + jitter[0]),
            float(base.object_position[1] + jitter[1]),
            float(base.table_height + half_size[2]),
        )
        yaw_deg = (
            float(rng.uniform(*randomization.object_yaw_deg_range)) if randomize_geometry else 0.0
        )
        if profile == "noise_only":
            noise_std = _float_level(
                randomization.tactile_noise_std_range,
                profile_index,
                profile_totals[profile],
            )
        elif randomize_noise:
            noise_std = float(rng.uniform(*randomization.tactile_noise_std_range))
        else:
            noise_std = 0.0
        if profile == "delay_only":
            delay_steps = _int_level(
                randomization.tactile_delay_steps_range,
                profile_index,
                profile_totals[profile],
            )
        elif randomize_delay:
            delay_steps = int(
                rng.integers(
                    randomization.tactile_delay_steps_range[0],
                    randomization.tactile_delay_steps_range[1] + 1,
                )
            )
        else:
            delay_steps = 0
        scenarios.append(
            V33Scenario(
                case_id=f"case_{case_index:04d}",
                case_index=case_index,
                scenario_seed=scenario_seed,
                profile=profile,
                friction_level_index=friction_level_index,
                repeat_index=repeat_index,
                object_shape=shape,  # type: ignore[arg-type]
                object_mass=mass,
                sliding_friction=sliding_friction,
                size_scale=size_scale,
                object_half_size=half_size,
                object_position=position,
                object_yaw_deg=yaw_deg,
                tactile_noise_std=noise_std,
                tactile_delay_steps=delay_steps,
            )
        )
    return tuple(scenarios)


def contact_attribution_profiles(
    samples_per_factor: int,
    factors: tuple[str, ...] = ("friction", "noise", "delay", "combined"),
) -> tuple[str, ...]:
    """Build a nominal anchor plus single-factor and interaction profiles."""
    if samples_per_factor <= 0:
        raise ValueError("samples_per_factor must be positive")
    profile_by_factor = {
        "friction": "friction_only",
        "noise": "noise_only",
        "delay": "delay_only",
        "combined": "contact_combined",
    }
    unsupported = set(factors) - set(profile_by_factor)
    if not factors or unsupported:
        raise ValueError(f"unsupported contact attribution factors: {sorted(unsupported)}")
    profiles = ["nominal"]
    for factor in factors:
        profiles.extend([profile_by_factor[factor]] * samples_per_factor)
    return tuple(profiles)


def low_friction_repeat_profiles(
    friction_level_count: int,
    repeats_per_level: int,
) -> tuple[str, ...]:
    """Build a balanced repeated-randomization friction schedule."""
    if friction_level_count <= 0 or repeats_per_level <= 0:
        raise ValueError("friction level count and repeats per level must be positive")
    return ("low_friction_repeat",) * (friction_level_count * repeats_per_level)


def build_v33_run_config(
    config: MujocoGraspV33Config,
    scenario: V33Scenario,
    mode: RunMode,
) -> MujocoGraspV32Config:
    """Apply one random scenario to the fixed V3.2 controller configuration."""
    case_dir = config.output_dir / scenario.case_id
    trace_path = None
    if config.trace_policy != "none":
        trace_path = case_dir / f"{mode}_trace.npz"
    residual_enabled = mode == "residual" or config.baseline_controller == "legacy_slip"
    slip_confidence_enabled = (
        config.base_grasp_config.slip_confidence_enabled if mode == "residual" else False
    )
    return replace(
        config.base_grasp_config,
        generated_scene_path=case_dir / "scene.xml",
        object_shape=scenario.object_shape,
        object_position=scenario.object_position,
        object_yaw=np.deg2rad(scenario.object_yaw_deg),
        object_half_size=scenario.object_half_size,
        object_mass=scenario.object_mass,
        object_friction=(scenario.sliding_friction, 0.1, 0.01),
        tactile_noise_std=scenario.tactile_noise_std,
        tactile_delay_steps=scenario.tactile_delay_steps,
        tactile_seed=scenario.scenario_seed,
        residual_enabled=residual_enabled,
        slip_confidence_enabled=slip_confidence_enabled,
        gui=False,
        realtime=False,
        render_snapshot=False,
        snapshot_path=None,
        trace_path=trace_path,
    )


def build_v33_ablation_run_config(
    config: V33ControllerAblationConfig,
    scenario: V33Scenario,
    variant: ControllerVariant,
) -> MujocoGraspV32Config:
    """Apply one scenario and one controller variant to the V3.2 runner."""
    case_dir = config.output_dir / scenario.case_id
    trace_path = None
    if config.trace_policy != "none":
        trace_path = case_dir / f"{variant}_trace.npz"
    residual_enabled = variant != "no_residual"
    slip_confidence_enabled = variant in (
        "slip_confidence",
        "slip_confidence_no_thumb_close",
    )
    return replace(
        config.base_grasp_config,
        generated_scene_path=case_dir / "scene.xml",
        object_shape=scenario.object_shape,
        object_position=scenario.object_position,
        object_yaw=np.deg2rad(scenario.object_yaw_deg),
        object_half_size=scenario.object_half_size,
        object_mass=scenario.object_mass,
        object_friction=(scenario.sliding_friction, 0.1, 0.01),
        tactile_noise_std=scenario.tactile_noise_std,
        tactile_delay_steps=scenario.tactile_delay_steps,
        tactile_seed=scenario.scenario_seed,
        residual_enabled=residual_enabled,
        slip_confidence_enabled=slip_confidence_enabled,
        block_positive_thumb_residual=variant == "slip_confidence_no_thumb_close",
        gui=False,
        realtime=False,
        render_snapshot=False,
        snapshot_path=None,
        trace_path=trace_path,
    )


def run_mujoco_grasp_v3_3(
    config: MujocoGraspV33Config,
    *,
    runner: Callable[[MujocoGraspV32Config], Any] = run_mujoco_grasp_v3_2,
) -> V33BenchmarkResult:
    """Run paired baseline/residual trials and write reproducible summaries."""
    config.validate()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = generate_v33_scenarios(config)
    scenario_path = config.output_dir / "scenarios.json"
    scenario_path.write_text(
        json.dumps([asdict(scenario) for scenario in scenarios], indent=2) + "\n",
        encoding="utf-8",
    )

    run_rows = []
    total_runs = len(scenarios) * 2
    run_index = 0
    wall_start = time.perf_counter()
    for scenario in scenarios:
        for mode in ("baseline", "residual"):
            run_index += 1
            print(
                f"[{run_index}/{total_runs}] {scenario.case_id} "
                f"{scenario.profile}/{mode}: "
                f"{scenario.object_shape}, mass={scenario.object_mass:.3f}, "
                f"friction={scenario.sliding_friction:.2f}"
            )
            run_config = build_v33_run_config(config, scenario, mode)
            row = _run_case(config, scenario, mode, run_config, runner)
            run_rows.append(row)
            if row["error"] and not config.continue_on_error:
                raise RuntimeError(str(row["error"]))

    pair_rows = _build_pair_rows(scenarios, run_rows)
    aggregate = _aggregate_results(run_rows, pair_rows)
    aggregate["by_profile"] = _aggregate_by_profile(run_rows, pair_rows)
    aggregate["by_friction_level"] = _aggregate_by_friction_level(pair_rows)
    aggregate["wall_time_s"] = time.perf_counter() - wall_start
    runs_path = _write_csv(config.output_dir / "benchmark_runs.csv", RUN_FIELDS, run_rows)
    pairs_path = _write_csv(config.output_dir / "benchmark_pairs.csv", PAIR_FIELDS, pair_rows)
    summary_path = config.output_dir / "benchmark_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "config": _jsonable(asdict(config)),
                "aggregate": aggregate,
                "pairs": pair_rows,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return V33BenchmarkResult(
        scenarios=scenarios,
        run_rows=tuple(run_rows),
        pair_rows=tuple(pair_rows),
        aggregate=aggregate,
        scenario_path=scenario_path,
        runs_path=runs_path,
        pairs_path=pairs_path,
        summary_path=summary_path,
    )


def run_v33_controller_ablation(
    config: V33ControllerAblationConfig,
    *,
    runner: Callable[[MujocoGraspV32Config], Any] = run_mujoco_grasp_v3_2,
) -> V33ControllerAblationResult:
    """Run A/B/C/D controller variants over the same randomized scenarios."""
    config.validate()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = generate_v33_scenarios(config)
    scenario_path = config.output_dir / "scenarios.json"
    scenario_path.write_text(
        json.dumps([asdict(scenario) for scenario in scenarios], indent=2) + "\n",
        encoding="utf-8",
    )

    run_rows = []
    total_runs = len(scenarios) * len(config.variants)
    run_index = 0
    wall_start = time.perf_counter()
    for scenario in scenarios:
        for variant in config.variants:
            run_index += 1
            print(
                f"[{run_index}/{total_runs}] {scenario.case_id} "
                f"{scenario.profile}/{variant}: "
                f"{scenario.object_shape}, mass={scenario.object_mass:.3f}, "
                f"friction={scenario.sliding_friction:.2f}"
            )
            run_config = build_v33_ablation_run_config(config, scenario, variant)
            row = _run_case(config, scenario, variant, run_config, runner)
            run_rows.append(row)
            if row["error"] and not config.continue_on_error:
                raise RuntimeError(str(row["error"]))

    variant_rows = _aggregate_controller_variants(run_rows, config.variants)
    common_success_case_ids = {
        scenario.case_id
        for scenario in scenarios
        if all(
            any(
                row["case_id"] == scenario.case_id
                and row["controller_variant"] == variant
                and row["run_completed"]
                and row["benchmark_success"]
                for row in run_rows
            )
            for variant in config.variants
        )
    }
    common_success_variant_rows = _aggregate_controller_variants(
        [row for row in run_rows if row["case_id"] in common_success_case_ids],
        config.variants,
    )
    aggregate = {
        "case_count": len(scenarios),
        "variant_count": len(config.variants),
        "run_count": len(run_rows),
        "completed_run_count": sum(bool(row["run_completed"]) for row in run_rows),
        "run_error_count": sum(bool(row["error"]) for row in run_rows),
        "by_variant": {row["controller_variant"]: row for row in variant_rows},
        "common_success_case_count": len(common_success_case_ids),
        "common_success_by_variant": {
            row["controller_variant"]: row for row in common_success_variant_rows
        },
        "by_friction_level": _aggregate_ablation_by_friction(run_rows, config.variants),
        "wall_time_s": time.perf_counter() - wall_start,
    }
    runs_path = _write_csv(config.output_dir / "controller_ablation_runs.csv", RUN_FIELDS, run_rows)
    variants_path = _write_csv(
        config.output_dir / "controller_ablation_summary.csv",
        ABLATION_SUMMARY_FIELDS,
        variant_rows,
    )
    summary_path = config.output_dir / "controller_ablation_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "config": _jsonable(asdict(config)),
                "aggregate": aggregate,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return V33ControllerAblationResult(
        scenarios=scenarios,
        run_rows=tuple(run_rows),
        variant_rows=tuple(variant_rows),
        aggregate=aggregate,
        scenario_path=scenario_path,
        runs_path=runs_path,
        variants_path=variants_path,
        summary_path=summary_path,
    )


def _run_case(
    benchmark_config: Any,
    scenario: V33Scenario,
    mode: str,
    run_config: MujocoGraspV32Config,
    runner: Callable[[MujocoGraspV32Config], Any],
) -> dict[str, Any]:
    row = {
        **scenario.flat_dict(),
        "mode": mode,
        "controller_variant": _controller_variant(run_config),
        "residual_enabled": run_config.residual_enabled,
        "adaptive_stabilization_enabled": run_config.adaptive_stabilization_enabled,
        "slip_confidence_enabled": run_config.slip_confidence_enabled,
        "block_positive_thumb_residual": run_config.block_positive_thumb_residual,
        "run_completed": False,
        "state_finite": False,
        "simulation_stable": False,
        "grasp_success": False,
        "benchmark_success": False,
        "dropped_after_lift": False,
        "error": "",
        "trace_path": "",
    }
    try:
        result = runner(run_config)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        return {field_name: row.get(field_name, "") for field_name in RUN_FIELDS}

    row.update(
        {
            "run_completed": True,
            "state_finite": bool(result.state_finite),
            "simulation_stable": bool(result.simulation_stable),
            "grasp_success": bool(result.grasp_success),
            "benchmark_success": bool(result.grasp_success and not result.dropped_after_lift),
            "dropped_after_lift": bool(result.dropped_after_lift),
            "final_bottom_clearance": float(result.final_bottom_clearance),
            "hold_lifted_fraction": float(result.hold_lifted_fraction),
            "hold_tactile_contact_fraction": float(result.hold_tactile_contact_fraction),
            "peak_normalized_tactile": float(result.peak_normalized_tactile),
            "hold_mean_normalized_tactile": float(result.hold_mean_normalized_tactile),
            "hold_normalized_tactile_std": float(result.hold_normalized_tactile_std),
            "hold_final_vertical_drift_relative_to_hand": float(
                getattr(result, "hold_final_vertical_drift_relative_to_hand", math.nan)
            ),
            "hold_max_downward_slip_relative_to_hand": float(
                getattr(result, "hold_max_downward_slip_relative_to_hand", math.nan)
            ),
            "hold_mean_thumb_vertical_force": float(
                getattr(result, "hold_mean_thumb_vertical_force", math.nan)
            ),
            "hold_peak_thumb_downward_force": float(
                getattr(result, "hold_peak_thumb_downward_force", math.nan)
            ),
            "hold_axis_tilt_change_deg": float(
                getattr(result, "hold_axis_tilt_change_deg", math.nan)
            ),
            "hold_mean_hand_torque_norm": float(
                getattr(result, "hold_mean_hand_torque_norm", math.nan)
            ),
            "hold_contact_collapse_time_s": float(
                getattr(result, "hold_contact_collapse_time_s", math.nan)
            ),
            "time_to_drop_after_lift_s": float(
                getattr(result, "time_to_drop_after_lift_s", math.nan)
            ),
            "right_gate_active_fraction": float(result.right_gate_active_fraction),
            "residual_active_steps": int(result.residual_active_steps),
            "max_abs_residual": float(result.max_abs_residual),
            "safety_intervention_steps": int(result.safety_intervention_steps),
            "safety_cooldown_steps": int(getattr(result, "safety_cooldown_steps", 0)),
            "slip_event_steps": int(result.slip_event_steps),
            "high_slip_confidence_steps": int(getattr(result, "high_slip_confidence_steps", 0)),
            "mean_slip_confidence": float(getattr(result, "mean_slip_confidence", 0.0)),
            "peak_slip_confidence": float(getattr(result, "peak_slip_confidence", 0.0)),
            "mean_adaptive_gain": float(getattr(result, "mean_adaptive_gain", 1.0)),
            "wall_time_s": float(result.wall_time_s),
            "trace_path": result.trace_path or "",
        }
    )
    trace_path = Path(result.trace_path) if result.trace_path else None
    keep_trace = benchmark_config.trace_policy == "all" or (
        benchmark_config.trace_policy == "failures" and not row["benchmark_success"]
    )
    if trace_path is not None and trace_path.is_file() and not keep_trace:
        trace_path.unlink()
        row["trace_path"] = ""
    return {field_name: row.get(field_name, "") for field_name in RUN_FIELDS}


def _build_pair_rows(
    scenarios: tuple[V33Scenario, ...],
    run_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows_by_case = {(row["case_id"], row["mode"]): row for row in run_rows}
    pair_rows = []
    for scenario in scenarios:
        baseline = rows_by_case[(scenario.case_id, "baseline")]
        residual = rows_by_case[(scenario.case_id, "residual")]
        baseline_completed = bool(baseline["run_completed"])
        residual_completed = bool(residual["run_completed"])
        baseline_success = bool(baseline["benchmark_success"])
        residual_success = bool(residual["benchmark_success"])
        if not baseline_completed or not residual_completed:
            outcome = "incomplete"
        elif residual_success and not baseline_success:
            outcome = "residual_win"
        elif baseline_success and not residual_success:
            outcome = "regression"
        elif baseline_success:
            outcome = "both_success"
        else:
            outcome = "both_fail"

        baseline_std = _finite_float(baseline["hold_normalized_tactile_std"])
        residual_std = _finite_float(residual["hold_normalized_tactile_std"])
        std_reduction = _subtract(baseline_std, residual_std)
        pair = {
            **scenario.flat_dict(),
            "baseline_controller_variant": baseline["controller_variant"],
            "residual_controller_variant": residual["controller_variant"],
            "outcome": outcome,
            "baseline_completed": baseline_completed,
            "residual_completed": residual_completed,
            "baseline_success": baseline_success,
            "residual_success": residual_success,
            "success_delta": int(residual_success) - int(baseline_success),
            "baseline_dropped": bool(baseline["dropped_after_lift"]),
            "residual_dropped": bool(residual["dropped_after_lift"]),
            "baseline_final_clearance": baseline["final_bottom_clearance"],
            "residual_final_clearance": residual["final_bottom_clearance"],
            "clearance_delta": _subtract(
                _finite_float(residual["final_bottom_clearance"]),
                _finite_float(baseline["final_bottom_clearance"]),
            ),
            "baseline_hold_tactile_std": baseline_std,
            "residual_hold_tactile_std": residual_std,
            "tactile_std_reduction": std_reduction,
            "tactile_std_reduction_pct": (
                100.0 * std_reduction / baseline_std
                if math.isfinite(std_reduction) and baseline_std > 0
                else math.nan
            ),
            "baseline_peak_tactile": baseline["peak_normalized_tactile"],
            "residual_peak_tactile": residual["peak_normalized_tactile"],
            "peak_tactile_reduction": _subtract(
                _finite_float(baseline["peak_normalized_tactile"]),
                _finite_float(residual["peak_normalized_tactile"]),
            ),
            "baseline_hold_contact_fraction": baseline["hold_tactile_contact_fraction"],
            "residual_hold_contact_fraction": residual["hold_tactile_contact_fraction"],
            "hold_contact_delta": _subtract(
                _finite_float(residual["hold_tactile_contact_fraction"]),
                _finite_float(baseline["hold_tactile_contact_fraction"]),
            ),
            "residual_active_steps": residual["residual_active_steps"],
            "max_abs_residual": residual["max_abs_residual"],
            "safety_intervention_steps": residual["safety_intervention_steps"],
            "safety_cooldown_steps": residual["safety_cooldown_steps"],
            "slip_event_steps": residual["slip_event_steps"],
            "high_slip_confidence_steps": residual["high_slip_confidence_steps"],
            "mean_slip_confidence": residual["mean_slip_confidence"],
            "peak_slip_confidence": residual["peak_slip_confidence"],
            "mean_adaptive_gain": residual["mean_adaptive_gain"],
        }
        pair_rows.append({field_name: pair.get(field_name, "") for field_name in PAIR_FIELDS})
    return pair_rows


def _controller_variant(config: MujocoGraspV32Config) -> ControllerVariant:
    if not config.residual_enabled:
        return "no_residual"
    if not config.slip_confidence_enabled:
        return "legacy_slip"
    if config.block_positive_thumb_residual:
        return "slip_confidence_no_thumb_close"
    return "slip_confidence"


def _aggregate_results(
    run_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    baseline = [row for row in run_rows if row["mode"] == "baseline" and row["run_completed"]]
    residual = [row for row in run_rows if row["mode"] == "residual" and row["run_completed"]]
    complete_pairs = [
        row for row in pair_rows if row["baseline_completed"] and row["residual_completed"]
    ]
    successful_pairs = [row for row in complete_pairs if row["outcome"] == "both_success"]
    return {
        "case_count": len(pair_rows),
        "completed_pair_count": len(complete_pairs),
        "baseline_success_rate": _bool_mean(baseline, "benchmark_success"),
        "residual_success_rate": _bool_mean(residual, "benchmark_success"),
        "success_rate_delta": _bool_mean(residual, "benchmark_success")
        - _bool_mean(baseline, "benchmark_success"),
        "baseline_drop_rate": _bool_mean(baseline, "dropped_after_lift"),
        "residual_drop_rate": _bool_mean(residual, "dropped_after_lift"),
        "residual_win_count": sum(row["outcome"] == "residual_win" for row in pair_rows),
        "regression_count": sum(row["outcome"] == "regression" for row in pair_rows),
        "both_success_count": sum(row["outcome"] == "both_success" for row in pair_rows),
        "both_fail_count": sum(row["outcome"] == "both_fail" for row in pair_rows),
        "mean_tactile_std_reduction": _mean_finite(
            row["tactile_std_reduction"] for row in successful_pairs
        ),
        "mean_tactile_std_reduction_pct": _mean_finite(
            row["tactile_std_reduction_pct"] for row in successful_pairs
        ),
        "mean_peak_tactile_reduction": _mean_finite(
            row["peak_tactile_reduction"] for row in successful_pairs
        ),
        "mean_clearance_delta": _mean_finite(row["clearance_delta"] for row in successful_pairs),
        "total_safety_interventions": int(
            sum(
                int(row["safety_intervention_steps"])
                for row in residual
                if row["safety_intervention_steps"] != ""
            )
        ),
        "total_safety_cooldown_steps": int(
            sum(
                int(row["safety_cooldown_steps"])
                for row in residual
                if row["safety_cooldown_steps"] != ""
            )
        ),
        "total_slip_event_steps": int(
            sum(int(row["slip_event_steps"]) for row in residual if row["slip_event_steps"] != "")
        ),
        "total_high_slip_confidence_steps": int(
            sum(
                int(row["high_slip_confidence_steps"])
                for row in residual
                if row["high_slip_confidence_steps"] != ""
            )
        ),
        "mean_slip_confidence": _mean_finite(row["mean_slip_confidence"] for row in residual),
        "mean_peak_slip_confidence": _mean_finite(row["peak_slip_confidence"] for row in residual),
        "mean_adaptive_gain": _mean_finite(row["mean_adaptive_gain"] for row in residual),
        "run_error_count": sum(bool(row["error"]) for row in run_rows),
    }


def _aggregate_by_profile(
    run_rows: list[dict[str, Any]],
    pair_rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    profiles = {}
    profile_names = tuple(dict.fromkeys(str(row["profile"]) for row in run_rows))
    factor_parameters = {
        "friction_only": "sliding_friction",
        "noise_only": "tactile_noise_std",
        "delay_only": "tactile_delay_steps",
    }
    for profile in profile_names:
        baseline = [
            row
            for row in run_rows
            if row["profile"] == profile and row["mode"] == "baseline" and row["run_completed"]
        ]
        residual = [
            row
            for row in run_rows
            if row["profile"] == profile and row["mode"] == "residual" and row["run_completed"]
        ]
        if not baseline and not residual:
            continue
        paired = [
            row
            for row in pair_rows
            if row["profile"] == profile and row["baseline_completed"] and row["residual_completed"]
        ]
        successful_pairs = [row for row in paired if row["outcome"] == "both_success"]
        std_increases = [
            -float(row["tactile_std_reduction"])
            for row in successful_pairs
            if math.isfinite(_finite_float(row["tactile_std_reduction"]))
        ]
        baseline_rate = _bool_mean(baseline, "benchmark_success")
        residual_rate = _bool_mean(residual, "benchmark_success")
        profile_summary = {
            "case_count": max(len(baseline), len(residual)),
            "completed_pair_count": len(paired),
            "both_success_count": len(successful_pairs),
            "baseline_success_rate": baseline_rate,
            "residual_success_rate": residual_rate,
            "success_rate_delta": residual_rate - baseline_rate,
            "mean_tactile_std_increase": _mean_finite(std_increases),
            "median_tactile_std_increase": _median_finite(std_increases),
            "mean_tactile_std_increase_pct": -_mean_finite(
                row["tactile_std_reduction_pct"] for row in successful_pairs
            ),
            "worsened_fraction": (
                float(np.mean(np.asarray(std_increases) > 0)) if std_increases else math.nan
            ),
        }
        parameter_name = factor_parameters.get(profile)
        if parameter_name is not None:
            factor_pairs = [
                (
                    _finite_float(row[parameter_name]),
                    -_finite_float(row["tactile_std_reduction"]),
                )
                for row in successful_pairs
                if math.isfinite(_finite_float(row[parameter_name]))
                and math.isfinite(_finite_float(row["tactile_std_reduction"]))
            ]
            profile_summary["factor_parameter"] = parameter_name
            profile_summary["parameter_to_std_increase_correlation"] = _correlation(
                [pair[0] for pair in factor_pairs],
                [pair[1] for pair in factor_pairs],
            )
        profiles[profile] = profile_summary
    return profiles


def _aggregate_by_friction_level(
    pair_rows: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    levels: dict[str, dict[str, Any]] = {}
    repeat_rows = [row for row in pair_rows if row["profile"] == "low_friction_repeat"]
    for friction in sorted({_finite_float(row["sliding_friction"]) for row in repeat_rows}):
        if not math.isfinite(friction):
            continue
        rows = [
            row
            for row in repeat_rows
            if math.isclose(_finite_float(row["sliding_friction"]), friction)
        ]
        complete = [row for row in rows if row["baseline_completed"] and row["residual_completed"]]
        successful = [row for row in complete if row["outcome"] == "both_success"]
        levels[f"{friction:.6g}"] = {
            "case_count": len(rows),
            "completed_pair_count": len(complete),
            "baseline_success_rate": (
                float(np.mean([bool(row["baseline_success"]) for row in complete]))
                if complete
                else math.nan
            ),
            "residual_success_rate": (
                float(np.mean([bool(row["residual_success"]) for row in complete]))
                if complete
                else math.nan
            ),
            "residual_win_count": sum(row["outcome"] == "residual_win" for row in complete),
            "regression_count": sum(row["outcome"] == "regression" for row in complete),
            "mean_tactile_std_reduction": _mean_finite(
                row["tactile_std_reduction"] for row in successful
            ),
            "mean_tactile_std_reduction_pct": _mean_finite(
                row["tactile_std_reduction_pct"] for row in successful
            ),
            "mean_slip_confidence": _mean_finite(row["mean_slip_confidence"] for row in complete),
        }
    return levels


def _aggregate_controller_variants(
    run_rows: list[dict[str, Any]],
    variants: tuple[ControllerVariant, ...],
) -> list[dict[str, Any]]:
    summaries = []
    for variant in variants:
        rows = [row for row in run_rows if row["controller_variant"] == variant]
        completed = [row for row in rows if row["run_completed"]]
        successful = [row for row in completed if row["benchmark_success"]]
        summary = {
            "controller_variant": variant,
            "run_count": len(rows),
            "completed_count": len(completed),
            "successful_count": len(successful),
            "error_count": sum(bool(row["error"]) for row in rows),
            "success_rate": _bool_mean(completed, "benchmark_success"),
            "drop_rate": _bool_mean(completed, "dropped_after_lift"),
            "mean_final_clearance": _mean_finite(
                row["final_bottom_clearance"] for row in completed
            ),
            "mean_hold_tactile_std": _mean_finite(
                row["hold_normalized_tactile_std"] for row in completed
            ),
            "mean_final_vertical_drift": _mean_finite(
                row["hold_final_vertical_drift_relative_to_hand"] for row in completed
            ),
            "mean_max_downward_slip": _mean_finite(
                row["hold_max_downward_slip_relative_to_hand"] for row in completed
            ),
            "mean_axis_tilt_change_deg": _mean_finite(
                row["hold_axis_tilt_change_deg"] for row in completed
            ),
            "mean_thumb_vertical_force": _mean_finite(
                row["hold_mean_thumb_vertical_force"] for row in completed
            ),
            "mean_peak_thumb_downward_force": _mean_finite(
                row["hold_peak_thumb_downward_force"] for row in completed
            ),
            "mean_hand_torque_norm": _mean_finite(
                row["hold_mean_hand_torque_norm"] for row in completed
            ),
            "mean_contact_collapse_time_s": _mean_finite(
                row["hold_contact_collapse_time_s"] for row in completed
            ),
            "mean_time_to_drop_after_lift_s": _mean_finite(
                row["time_to_drop_after_lift_s"] for row in completed
            ),
            "mean_residual_active_steps": _mean_finite(
                row["residual_active_steps"] for row in completed
            ),
            "mean_safety_intervention_steps": _mean_finite(
                row["safety_intervention_steps"] for row in completed
            ),
            "mean_slip_event_steps": _mean_finite(row["slip_event_steps"] for row in completed),
            "successful_mean_max_downward_slip": _mean_finite(
                row["hold_max_downward_slip_relative_to_hand"] for row in successful
            ),
            "successful_mean_axis_tilt_change_deg": _mean_finite(
                row["hold_axis_tilt_change_deg"] for row in successful
            ),
            "successful_mean_thumb_vertical_force": _mean_finite(
                row["hold_mean_thumb_vertical_force"] for row in successful
            ),
            "successful_mean_peak_thumb_downward_force": _mean_finite(
                row["hold_peak_thumb_downward_force"] for row in successful
            ),
            "successful_mean_hand_torque_norm": _mean_finite(
                row["hold_mean_hand_torque_norm"] for row in successful
            ),
            "successful_mean_hold_tactile_std": _mean_finite(
                row["hold_normalized_tactile_std"] for row in successful
            ),
        }
        summaries.append(
            {field_name: summary.get(field_name, "") for field_name in ABLATION_SUMMARY_FIELDS}
        )
    return summaries


def _aggregate_ablation_by_friction(
    run_rows: list[dict[str, Any]],
    variants: tuple[ControllerVariant, ...],
) -> dict[str, dict[str, Any]]:
    levels = {}
    friction_values = sorted(
        {
            _finite_float(row["sliding_friction"])
            for row in run_rows
            if math.isfinite(_finite_float(row["sliding_friction"]))
        }
    )
    for friction in friction_values:
        variant_summary = {}
        for variant in variants:
            rows = [
                row
                for row in run_rows
                if row["controller_variant"] == variant
                and row["run_completed"]
                and math.isclose(_finite_float(row["sliding_friction"]), friction)
            ]
            successful = [row for row in rows if row["benchmark_success"]]
            variant_summary[variant] = {
                "run_count": len(rows),
                "successful_count": len(successful),
                "success_rate": _bool_mean(rows, "benchmark_success"),
                "drop_rate": _bool_mean(rows, "dropped_after_lift"),
                "mean_max_downward_slip": _mean_finite(
                    row["hold_max_downward_slip_relative_to_hand"] for row in rows
                ),
                "mean_axis_tilt_change_deg": _mean_finite(
                    row["hold_axis_tilt_change_deg"] for row in rows
                ),
                "successful_mean_max_downward_slip": _mean_finite(
                    row["hold_max_downward_slip_relative_to_hand"] for row in successful
                ),
                "successful_mean_axis_tilt_change_deg": _mean_finite(
                    row["hold_axis_tilt_change_deg"] for row in successful
                ),
            }
        levels[f"{friction:.6g}"] = variant_summary
    return levels


def _scenario_profiles(config: V33RandomizationConfig) -> tuple[str, ...]:
    if config.scenario_profiles is not None:
        return config.scenario_profiles
    return tuple(
        "nominal"
        if case_index == 0
        else ("contact_dynamics", "geometry", "combined")[(case_index - 1) % 3]
        for case_index in range(config.case_count)
    )


def _float_level(
    value_range: tuple[float, float],
    index: int,
    count: int,
) -> float:
    if count <= 1:
        return float(np.mean(value_range))
    return float(value_range[0] + (value_range[1] - value_range[0]) * index / (count - 1))


def _int_level(
    value_range: tuple[int, int],
    index: int,
    count: int,
) -> int:
    return int(round(_float_level(value_range, index, count)))


def _write_csv(
    path: Path,
    fields: tuple[str, ...],
    rows: list[dict[str, Any]],
) -> Path:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _validate_float_range(
    name: str,
    values: tuple[float, float],
    *,
    lower_bound: float | None = None,
    strict_lower_bound: bool = False,
) -> None:
    if len(values) != 2 or not np.all(np.isfinite(values)) or values[1] < values[0]:
        raise ValueError(f"{name} must contain two finite ordered values")
    if lower_bound is not None:
        outside = values[0] <= lower_bound if strict_lower_bound else values[0] < lower_bound
        if outside:
            relation = "greater than" if strict_lower_bound else "at least"
            raise ValueError(f"{name} lower value must be {relation} {lower_bound}")


def _finite_float(value: Any) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return math.nan
    return converted if math.isfinite(converted) else math.nan


def _subtract(left: float, right: float) -> float:
    return left - right if math.isfinite(left) and math.isfinite(right) else math.nan


def _mean_finite(values: Any) -> float:
    finite = [converted for value in values if math.isfinite(converted := _finite_float(value))]
    return float(np.mean(finite)) if finite else math.nan


def _median_finite(values: Any) -> float:
    finite = [converted for value in values if math.isfinite(converted := _finite_float(value))]
    return float(np.median(finite)) if finite else math.nan


def _correlation(left: list[float], right: list[float]) -> float:
    pairs = [
        (left_value, right_value)
        for left_value, right_value in zip(left, right, strict=True)
        if math.isfinite(left_value) and math.isfinite(right_value)
    ]
    if len(pairs) < 2:
        return math.nan
    values = np.asarray(pairs, dtype=np.float64)
    if np.std(values[:, 0]) == 0 or np.std(values[:, 1]) == 0:
        return math.nan
    return float(np.corrcoef(values[:, 0], values[:, 1])[0, 1])


def _bool_mean(rows: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([bool(row[key]) for row in rows])) if rows else math.nan


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value
