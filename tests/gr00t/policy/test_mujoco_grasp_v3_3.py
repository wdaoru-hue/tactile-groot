# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from mujoco_grasp_v3_2 import MujocoGraspV32Config  # noqa: E402
from mujoco_grasp_v3_3 import (  # noqa: E402
    CONTROLLER_ABLATION_VARIANTS,
    MujocoGraspV33Config,
    V33ControllerAblationConfig,
    V33RandomizationConfig,
    build_v33_ablation_run_config,
    build_v33_run_config,
    contact_attribution_profiles,
    generate_v33_scenarios,
    low_friction_repeat_profiles,
    run_mujoco_grasp_v3_3,
    run_v33_controller_ablation,
)
from run_mujoco_grasp_v3_3 import parse_args  # noqa: E402


def _benchmark_config(tmp_path: Path, *, case_count: int = 3) -> MujocoGraspV33Config:
    return MujocoGraspV33Config(
        output_dir=tmp_path,
        randomization=V33RandomizationConfig(case_count=case_count, seed=123),
        base_grasp_config=MujocoGraspV32Config(
            render_snapshot=False,
            snapshot_path=None,
            trace_path=None,
        ),
        trace_policy="none",
    )


def test_v33_scenarios_are_reproducible_and_within_ranges(tmp_path):
    config = _benchmark_config(tmp_path)

    first = generate_v33_scenarios(config)
    second = generate_v33_scenarios(config)

    assert first == second
    assert len(first) == 3
    assert len({scenario.scenario_seed for scenario in first}) == 3
    assert [scenario.profile for scenario in first] == [
        "nominal",
        "contact_dynamics",
        "geometry",
    ]
    assert first[0].object_mass == config.base_grasp_config.object_mass
    assert first[0].object_position == pytest.approx(config.base_grasp_config.object_position)
    assert first[0].tactile_noise_std == 0.0
    assert first[0].tactile_delay_steps == 0
    for scenario in first:
        assert scenario.object_shape in ("box", "cylinder")
        assert 0.02 <= scenario.object_mass <= 0.06
        assert 0.5 <= scenario.sliding_friction <= 3.0
        assert 0.85 <= scenario.size_scale <= 1.15
        assert scenario.object_position[2] == pytest.approx(
            config.base_grasp_config.table_height + scenario.object_half_size[2]
        )
        assert 0.0 <= scenario.tactile_noise_std <= 0.02
        assert 0 <= scenario.tactile_delay_steps <= 5


def test_v33_paired_configs_share_scenario_and_only_enable_residual(tmp_path):
    config = _benchmark_config(tmp_path, case_count=1)
    scenario = generate_v33_scenarios(config)[0]

    baseline = build_v33_run_config(config, scenario, "baseline")
    residual = build_v33_run_config(config, scenario, "residual")

    assert not baseline.residual_enabled
    assert residual.residual_enabled
    assert baseline.object_position == residual.object_position
    assert baseline.object_friction == residual.object_friction
    assert baseline.object_half_size == residual.object_half_size
    assert baseline.tactile_noise_std == residual.tactile_noise_std
    assert baseline.tactile_delay_steps == residual.tactile_delay_steps
    assert baseline.tactile_seed == residual.tactile_seed == scenario.scenario_seed


def test_contact_attribution_profiles_isolate_each_factor(tmp_path):
    profiles = contact_attribution_profiles(3)
    config = MujocoGraspV33Config(
        output_dir=tmp_path,
        randomization=V33RandomizationConfig(
            case_count=len(profiles),
            seed=5,
            scenario_profiles=profiles,
        ),
        base_grasp_config=MujocoGraspV32Config(
            render_snapshot=False,
            snapshot_path=None,
            trace_path=None,
        ),
        trace_policy="none",
    )

    scenarios = generate_v33_scenarios(config)
    friction = [scenario for scenario in scenarios if scenario.profile == "friction_only"]
    noise = [scenario for scenario in scenarios if scenario.profile == "noise_only"]
    delay = [scenario for scenario in scenarios if scenario.profile == "delay_only"]

    assert len(scenarios) == 13
    assert [scenario.sliding_friction for scenario in friction] == pytest.approx([0.5, 1.75, 3.0])
    assert [scenario.tactile_noise_std for scenario in friction] == [0.0] * 3
    assert [scenario.tactile_delay_steps for scenario in friction] == [0] * 3
    assert [scenario.tactile_noise_std for scenario in noise] == pytest.approx([0.0, 0.01, 0.02])
    assert [scenario.sliding_friction for scenario in noise] == [3.0] * 3
    assert [scenario.tactile_delay_steps for scenario in delay] == [0, 2, 5]


def test_low_friction_repeat_schedule_balances_levels_and_randomizes_repeats(tmp_path):
    profiles = low_friction_repeat_profiles(3, 2)
    config = MujocoGraspV33Config(
        output_dir=tmp_path,
        randomization=V33RandomizationConfig(
            case_count=len(profiles),
            seed=17,
            object_shapes=("cylinder",),
            sliding_friction_range=(1.2, 1.9),
            scenario_profiles=profiles,
            friction_level_count=3,
            friction_repeats_per_level=2,
        ),
        base_grasp_config=MujocoGraspV32Config(
            render_snapshot=False,
            snapshot_path=None,
            trace_path=None,
        ),
        trace_policy="none",
    )

    scenarios = generate_v33_scenarios(config)

    assert [scenario.sliding_friction for scenario in scenarios] == pytest.approx(
        [1.2, 1.2, 1.55, 1.55, 1.9, 1.9]
    )
    assert [scenario.friction_level_index for scenario in scenarios] == [0, 0, 1, 1, 2, 2]
    assert [scenario.repeat_index for scenario in scenarios] == [0, 1, 0, 1, 0, 1]
    assert all(scenario.profile == "low_friction_repeat" for scenario in scenarios)
    assert len({scenario.object_mass for scenario in scenarios}) == len(scenarios)
    assert len({scenario.object_position for scenario in scenarios}) == len(scenarios)


def test_v33_can_compare_legacy_slip_with_slip_confidence(tmp_path):
    config = MujocoGraspV33Config(
        output_dir=tmp_path,
        randomization=V33RandomizationConfig(case_count=1),
        base_grasp_config=MujocoGraspV32Config(
            slip_confidence_enabled=True,
            render_snapshot=False,
            snapshot_path=None,
            trace_path=None,
        ),
        trace_policy="none",
        baseline_controller="legacy_slip",
    )
    scenario = generate_v33_scenarios(config)[0]

    baseline = build_v33_run_config(config, scenario, "baseline")
    residual = build_v33_run_config(config, scenario, "residual")

    assert baseline.residual_enabled
    assert residual.residual_enabled
    assert not baseline.slip_confidence_enabled
    assert residual.slip_confidence_enabled


def test_v33_controller_ablation_builds_the_four_intended_variants(tmp_path):
    config = V33ControllerAblationConfig(
        output_dir=tmp_path,
        randomization=V33RandomizationConfig(case_count=1),
        base_grasp_config=MujocoGraspV32Config(
            adaptive_stabilization_enabled=True,
            render_snapshot=False,
            snapshot_path=None,
            trace_path=None,
        ),
        trace_policy="none",
    )
    scenario = generate_v33_scenarios(config)[0]
    run_configs = {
        variant: build_v33_ablation_run_config(config, scenario, variant)
        for variant in CONTROLLER_ABLATION_VARIANTS
    }

    assert not run_configs["no_residual"].residual_enabled
    assert run_configs["legacy_slip"].residual_enabled
    assert not run_configs["legacy_slip"].slip_confidence_enabled
    assert run_configs["slip_confidence"].slip_confidence_enabled
    assert not run_configs["slip_confidence"].block_positive_thumb_residual
    assert run_configs["slip_confidence_no_thumb_close"].slip_confidence_enabled
    assert run_configs["slip_confidence_no_thumb_close"].block_positive_thumb_residual
    assert {run_config.object_friction for run_config in run_configs.values()} == {
        run_configs["no_residual"].object_friction
    }
    assert {run_config.tactile_seed for run_config in run_configs.values()} == {
        scenario.scenario_seed
    }


def test_v33_rejects_invalid_randomization_ranges(tmp_path):
    config = MujocoGraspV33Config(
        output_dir=tmp_path,
        randomization=V33RandomizationConfig(
            tactile_noise_std_range=(-0.1, 0.1),
        ),
    )

    with pytest.raises(ValueError, match="tactile_noise_std_range"):
        config.validate()


def test_v33_writes_paired_metrics_with_positive_reduction(tmp_path):
    config = _benchmark_config(tmp_path, case_count=2)

    def fake_runner(run_config: MujocoGraspV32Config) -> SimpleNamespace:
        residual = run_config.residual_enabled
        success = run_config.generated_scene_path.parent.name == "case_0000"
        return SimpleNamespace(
            state_finite=True,
            simulation_stable=True,
            grasp_success=success,
            dropped_after_lift=False,
            final_bottom_clearance=0.15 if residual else 0.14,
            hold_lifted_fraction=1.0,
            hold_tactile_contact_fraction=1.0,
            peak_normalized_tactile=0.7 if residual else 0.8,
            hold_mean_normalized_tactile=0.1,
            hold_normalized_tactile_std=((0.1 if residual else 0.2) if success else 10.0),
            right_gate_active_fraction=0.5,
            residual_active_steps=20 if residual else 0,
            max_abs_residual=0.008 if residual else 0.0,
            safety_intervention_steps=0,
            slip_event_steps=0,
            wall_time_s=0.01,
            trace_path=None,
        )

    result = run_mujoco_grasp_v3_3(config, runner=fake_runner)

    assert result.aggregate["completed_pair_count"] == 2
    assert result.aggregate["baseline_success_rate"] == pytest.approx(0.5)
    assert result.aggregate["residual_success_rate"] == pytest.approx(0.5)
    assert result.aggregate["mean_tactile_std_reduction"] == pytest.approx(0.1)
    assert result.aggregate["mean_tactile_std_reduction_pct"] == pytest.approx(50.0)
    assert [row["outcome"] for row in result.pair_rows] == [
        "both_success",
        "both_fail",
    ]
    assert result.scenario_path.is_file()
    assert result.runs_path.is_file()
    assert result.pairs_path.is_file()
    assert result.summary_path.is_file()


def test_v33_cli_accepts_randomization_and_trace_options():
    args = parse_args(
        [
            "--cases",
            "8",
            "--seed",
            "7",
            "--shapes",
            "cylinder",
            "--mass-range",
            "0.01",
            "0.08",
            "--tactile-delay-range",
            "1",
            "4",
            "--trace-policy",
            "all",
            "--adaptive-stabilization",
            "--enable-slip-hysteresis",
            "--fail-on-regression",
        ]
    )

    assert args.cases == 8
    assert args.seed == 7
    assert args.shapes == ("cylinder",)
    assert args.mass_range == [0.01, 0.08]
    assert args.tactile_delay_range == [1, 4]
    assert args.trace_policy == "all"
    assert args.adaptive_stabilization
    assert args.slip_hysteresis
    assert not args.emergency_cooldown
    assert args.fail_on_regression


def test_v33_cli_accepts_contact_attribution_study():
    args = parse_args(
        [
            "--study",
            "contact-attribution",
            "--samples-per-factor",
            "4",
            "--factors",
            "friction,noise",
        ]
    )

    assert args.study == "contact-attribution"
    assert args.samples_per_factor == 4
    assert args.factors == ("friction", "noise")
    assert args.output_dir is None


def test_v33_cli_accepts_low_friction_repeat_and_confidence_options():
    args = parse_args(
        [
            "--study",
            "low-friction-repeat",
            "--friction-levels",
            "5",
            "--repeats-per-level",
            "4",
            "--friction-range",
            "1.2",
            "1.9",
            "--slip-confidence",
            "--baseline-controller",
            "legacy-slip",
        ]
    )

    assert args.study == "low-friction-repeat"
    assert args.friction_levels == 5
    assert args.repeats_per_level == 4
    assert args.friction_range == [1.2, 1.9]
    assert args.slip_confidence
    assert args.baseline_controller == "legacy-slip"


def test_v33_controller_ablation_writes_variant_metrics(tmp_path):
    profiles = low_friction_repeat_profiles(2, 1)
    config = V33ControllerAblationConfig(
        output_dir=tmp_path,
        randomization=V33RandomizationConfig(
            case_count=len(profiles),
            seed=9,
            object_shapes=("cylinder",),
            sliding_friction_range=(1.2, 1.9),
            scenario_profiles=profiles,
            friction_level_count=2,
            friction_repeats_per_level=1,
        ),
        base_grasp_config=MujocoGraspV32Config(
            adaptive_stabilization_enabled=True,
            render_snapshot=False,
            snapshot_path=None,
            trace_path=None,
        ),
        trace_policy="none",
    )

    def fake_runner(run_config: MujocoGraspV32Config) -> SimpleNamespace:
        variant_score = (
            int(run_config.residual_enabled)
            + int(run_config.slip_confidence_enabled)
            + int(run_config.block_positive_thumb_residual)
        )
        return SimpleNamespace(
            state_finite=True,
            simulation_stable=True,
            grasp_success=variant_score >= 1,
            dropped_after_lift=False,
            final_bottom_clearance=0.12 + 0.01 * variant_score,
            hold_lifted_fraction=1.0,
            hold_tactile_contact_fraction=1.0,
            peak_normalized_tactile=0.8,
            hold_mean_normalized_tactile=0.1,
            hold_normalized_tactile_std=0.2 - 0.02 * variant_score,
            hold_final_vertical_drift_relative_to_hand=-0.002 * variant_score,
            hold_max_downward_slip_relative_to_hand=0.01 - 0.002 * variant_score,
            hold_mean_thumb_vertical_force=0.1,
            hold_peak_thumb_downward_force=0.01,
            hold_axis_tilt_change_deg=4.0 - variant_score,
            hold_mean_hand_torque_norm=0.02,
            hold_contact_collapse_time_s=float("nan"),
            time_to_drop_after_lift_s=float("nan"),
            right_gate_active_fraction=0.5,
            residual_active_steps=20 if run_config.residual_enabled else 0,
            max_abs_residual=0.008 if run_config.residual_enabled else 0.0,
            safety_intervention_steps=0,
            slip_event_steps=0,
            wall_time_s=0.01,
            trace_path=None,
        )

    result = run_v33_controller_ablation(config, runner=fake_runner)

    assert len(result.run_rows) == 8
    assert len(result.variant_rows) == 4
    assert set(result.aggregate["by_variant"]) == set(CONTROLLER_ABLATION_VARIANTS)
    assert result.aggregate["by_variant"]["no_residual"]["success_rate"] == pytest.approx(0.0)
    assert result.aggregate["by_variant"]["legacy_slip"]["success_rate"] == pytest.approx(1.0)
    assert result.aggregate["by_variant"]["legacy_slip"]["successful_count"] == 2
    assert result.aggregate["common_success_case_count"] == 0
    assert set(result.aggregate["by_friction_level"]) == {"1.2", "1.9"}
    assert result.runs_path.is_file()
    assert result.variants_path.is_file()
    assert result.summary_path.is_file()


def test_v33_cli_accepts_controller_ablation_study():
    args = parse_args(
        [
            "--study",
            "controller-ablation",
            "--friction-levels",
            "4",
            "--repeats-per-level",
            "3",
        ]
    )

    assert args.study == "controller-ablation"
    assert args.friction_levels == 4
    assert args.repeats_per_level == 3


def test_v33_profile_summary_attributes_std_increase_to_factor(tmp_path):
    profiles = ("friction_only",) * 3
    config = MujocoGraspV33Config(
        output_dir=tmp_path,
        randomization=V33RandomizationConfig(
            case_count=3,
            seed=3,
            scenario_profiles=profiles,
        ),
        base_grasp_config=MujocoGraspV32Config(
            render_snapshot=False,
            snapshot_path=None,
            trace_path=None,
        ),
        trace_policy="none",
    )

    def fake_runner(run_config: MujocoGraspV32Config) -> SimpleNamespace:
        residual = run_config.residual_enabled
        friction = run_config.object_friction[0]
        return SimpleNamespace(
            state_finite=True,
            simulation_stable=True,
            grasp_success=True,
            dropped_after_lift=False,
            final_bottom_clearance=0.15,
            hold_lifted_fraction=1.0,
            hold_tactile_contact_fraction=1.0,
            peak_normalized_tactile=0.8,
            hold_mean_normalized_tactile=0.1,
            hold_normalized_tactile_std=0.1 + (0.001 * friction if residual else 0.0),
            right_gate_active_fraction=0.5,
            residual_active_steps=20 if residual else 0,
            max_abs_residual=0.008 if residual else 0.0,
            safety_intervention_steps=0,
            slip_event_steps=0,
            wall_time_s=0.01,
            trace_path=None,
        )

    result = run_mujoco_grasp_v3_3(config, runner=fake_runner)
    summary = result.aggregate["by_profile"]["friction_only"]

    assert summary["both_success_count"] == 3
    assert summary["mean_tactile_std_increase"] == pytest.approx(0.00175)
    assert summary["worsened_fraction"] == pytest.approx(1.0)
    assert summary["parameter_to_std_increase_correlation"] == pytest.approx(1.0)
