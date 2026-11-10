# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the MuJoCo V3.3 paired domain-randomization grasp benchmark."""

import argparse
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mujoco_grasp_v3_2 import MujocoGraspV32Config  # noqa: E402
from mujoco_grasp_v3_3 import (  # noqa: E402
    DEFAULT_CONTACT_ATTRIBUTION_OUTPUT_DIR,
    DEFAULT_CONTROLLER_ABLATION_OUTPUT_DIR,
    DEFAULT_LOW_FRICTION_REPEAT_OUTPUT_DIR,
    DEFAULT_OUTPUT_DIR,
    MujocoGraspV33Config,
    V33ControllerAblationConfig,
    V33RandomizationConfig,
    contact_attribution_profiles,
    low_friction_repeat_profiles,
    run_mujoco_grasp_v3_3,
    run_v33_controller_ablation,
)
from mujoco_v1 import MujocoUnavailableError  # noqa: E402


def _parse_shapes(value: str) -> tuple[str, ...]:
    shapes = tuple(item.strip() for item in value.split(",") if item.strip())
    if not shapes:
        raise argparse.ArgumentTypeError("at least one object shape is required")
    return shapes


def _parse_factors(value: str) -> tuple[str, ...]:
    factors = tuple(item.strip() for item in value.split(",") if item.strip())
    if not factors:
        raise argparse.ArgumentTypeError("at least one attribution factor is required")
    return factors


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--study",
        choices=(
            "stratified",
            "contact-attribution",
            "low-friction-repeat",
            "controller-ablation",
        ),
        default="stratified",
    )
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--samples-per-factor", type=int, default=3)
    parser.add_argument("--friction-levels", type=int, default=4)
    parser.add_argument("--repeats-per-level", type=int, default=3)
    parser.add_argument(
        "--factors",
        type=_parse_factors,
        default=("friction", "noise", "delay", "combined"),
        help="Comma-separated contact-attribution factors.",
    )
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--shapes", type=_parse_shapes, default=("cylinder", "box"))
    parser.add_argument("--mass-range", type=float, nargs=2, default=(0.02, 0.06))
    parser.add_argument("--friction-range", type=float, nargs=2, default=None)
    parser.add_argument("--size-scale-range", type=float, nargs=2, default=(0.85, 1.15))
    parser.add_argument("--xy-jitter", type=float, default=0.008)
    parser.add_argument("--yaw-deg-range", type=float, nargs=2, default=(-10.0, 10.0))
    parser.add_argument("--tactile-noise-range", type=float, nargs=2, default=(0.0, 0.02))
    parser.add_argument("--tactile-delay-range", type=int, nargs=2, default=(0, 5))
    parser.add_argument(
        "--adaptive-stabilization",
        action="store_true",
        help="Enable adaptive residual stabilization features selected below.",
    )
    parser.add_argument("--disable-adaptive-gain", action="store_false", dest="adaptive_gain")
    parser.add_argument(
        "--enable-slip-hysteresis",
        action="store_true",
        dest="slip_hysteresis",
    )
    parser.add_argument(
        "--enable-emergency-cooldown",
        action="store_true",
        dest="emergency_cooldown",
    )
    parser.set_defaults(
        adaptive_gain=True,
        slip_hysteresis=False,
        emergency_cooldown=False,
    )
    parser.add_argument("--adaptive-gain-min", type=float, default=0.35)
    parser.add_argument("--adaptive-std-start", type=float, default=0.08)
    parser.add_argument("--adaptive-std-full", type=float, default=0.18)
    parser.add_argument("--slip-confirm-updates", type=int, default=2)
    parser.add_argument("--slip-release-updates", type=int, default=3)
    parser.add_argument("--slip-release-slope", type=float, default=-0.01)
    parser.add_argument("--emergency-cooldown-steps", type=int, default=30)
    parser.add_argument(
        "--slip-confidence",
        action="store_true",
        help="Use tangential/normal force ratio to qualify and scale slip recovery.",
    )
    parser.add_argument("--slip-ratio-onset", type=float, default=0.10)
    parser.add_argument("--slip-ratio-full", type=float, default=0.35)
    parser.add_argument("--slip-confidence-threshold", type=float, default=0.45)
    parser.add_argument("--slip-confidence-release-smoothing", type=float, default=0.70)
    parser.add_argument("--slip-ratio-min-normal-force", type=float, default=0.05)
    parser.add_argument(
        "--baseline-controller",
        choices=("none", "legacy-slip"),
        default="none",
        help="Compare against no residual or the legacy normal-force-drop slip controller.",
    )
    parser.add_argument(
        "--trace-policy",
        choices=("none", "failures", "all"),
        default="failures",
        help="Keep no traces, failed-run traces, or every run trace.",
    )
    parser.add_argument("--gl-backend", choices=("egl", "osmesa"), default="egl")
    parser.add_argument(
        "--stop-on-error",
        action="store_false",
        dest="continue_on_error",
        help="Stop after the first scenario that cannot complete.",
    )
    parser.set_defaults(continue_on_error=True)
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit non-zero if residual success rate is lower than baseline.",
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    profiles = None
    case_count = args.cases
    output_dir = args.output_dir
    if args.study == "contact-attribution":
        profiles = contact_attribution_profiles(args.samples_per_factor, tuple(args.factors))
        case_count = len(profiles)
        output_dir = output_dir or DEFAULT_CONTACT_ATTRIBUTION_OUTPUT_DIR
    elif args.study in ("low-friction-repeat", "controller-ablation"):
        profiles = low_friction_repeat_profiles(
            args.friction_levels,
            args.repeats_per_level,
        )
        case_count = len(profiles)
        output_dir = output_dir or (
            DEFAULT_CONTROLLER_ABLATION_OUTPUT_DIR
            if args.study == "controller-ablation"
            else DEFAULT_LOW_FRICTION_REPEAT_OUTPUT_DIR
        )
    else:
        output_dir = output_dir or DEFAULT_OUTPUT_DIR
    friction_range = tuple(
        args.friction_range
        if args.friction_range is not None
        else (
            (1.2, 1.9)
            if args.study in ("low-friction-repeat", "controller-ablation")
            else (0.5, 3.0)
        )
    )
    randomization = V33RandomizationConfig(
        case_count=case_count,
        seed=args.seed,
        object_shapes=tuple(args.shapes),
        object_mass_range=tuple(args.mass_range),
        sliding_friction_range=friction_range,
        size_scale_range=tuple(args.size_scale_range),
        object_xy_jitter=args.xy_jitter,
        object_yaw_deg_range=tuple(args.yaw_deg_range),
        tactile_noise_std_range=tuple(args.tactile_noise_range),
        tactile_delay_steps_range=tuple(args.tactile_delay_range),
        scenario_profiles=profiles,
        friction_level_count=args.friction_levels,
        friction_repeats_per_level=args.repeats_per_level,
    )
    base_grasp_config = MujocoGraspV32Config(
        gui=False,
        realtime=False,
        render_snapshot=False,
        snapshot_path=None,
        trace_path=None,
        gl_backend=args.gl_backend,
        adaptive_stabilization_enabled=args.adaptive_stabilization,
        adaptive_gain_enabled=args.adaptive_gain,
        slip_hysteresis_enabled=args.slip_hysteresis,
        emergency_cooldown_enabled=args.emergency_cooldown,
        adaptive_gain_min=args.adaptive_gain_min,
        adaptive_std_start=args.adaptive_std_start,
        adaptive_std_full=args.adaptive_std_full,
        slip_confirm_updates=args.slip_confirm_updates,
        slip_release_updates=args.slip_release_updates,
        slip_release_slope=args.slip_release_slope,
        emergency_cooldown_steps=args.emergency_cooldown_steps,
        slip_confidence_enabled=args.slip_confidence,
        slip_ratio_onset=args.slip_ratio_onset,
        slip_ratio_full=args.slip_ratio_full,
        slip_confidence_threshold=args.slip_confidence_threshold,
        slip_confidence_release_smoothing=args.slip_confidence_release_smoothing,
        slip_ratio_min_normal_force=args.slip_ratio_min_normal_force,
    )
    if args.study == "controller-ablation":
        ablation_config = V33ControllerAblationConfig(
            output_dir=output_dir,
            randomization=randomization,
            base_grasp_config=base_grasp_config,
            trace_policy=args.trace_policy,
            continue_on_error=args.continue_on_error,
        )
        try:
            result = run_v33_controller_ablation(ablation_config)
        except (MujocoUnavailableError, ImportError, OSError, RuntimeError, ValueError) as exc:
            print(f"MuJoCo controller ablation did not complete: {exc}", file=sys.stderr)
            return 2
        aggregate = result.aggregate
        print(
            f"Completed {aggregate['completed_run_count']}/{aggregate['run_count']} runs "
            f"in {aggregate['wall_time_s']:.1f}s"
        )
        for variant, summary in aggregate["by_variant"].items():
            print(
                f"{variant}: success={summary['success_rate']:.1%}, "
                f"drop={summary['drop_rate']:.1%}, "
                "successful-grasp slip="
                f"{summary['successful_mean_max_downward_slip']:.4f} m, "
                "successful-grasp axis tilt="
                f"{summary['successful_mean_axis_tilt_change_deg']:.2f} deg"
            )
        print(f"Saved scenarios to {result.scenario_path}")
        print(f"Saved ablation runs to {result.runs_path}")
        print(f"Saved variant summary to {result.variants_path}")
        print(f"Saved ablation summary to {result.summary_path}")
        return 2 if aggregate["run_error_count"] > 0 else 0

    config = MujocoGraspV33Config(
        output_dir=output_dir,
        randomization=randomization,
        base_grasp_config=base_grasp_config,
        trace_policy=args.trace_policy,
        continue_on_error=args.continue_on_error,
        baseline_controller=args.baseline_controller.replace("-", "_"),
    )
    try:
        result = run_mujoco_grasp_v3_3(config)
    except (MujocoUnavailableError, ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"MuJoCo grasp V3.3 did not complete: {exc}", file=sys.stderr)
        return 2

    aggregate = result.aggregate
    print(
        f"Completed {aggregate['completed_pair_count']}/{aggregate['case_count']} paired cases "
        f"in {aggregate['wall_time_s']:.1f}s"
    )
    print(
        f"Success rate baseline/residual/delta: "
        f"{aggregate['baseline_success_rate']:.1%}/"
        f"{aggregate['residual_success_rate']:.1%}/"
        f"{aggregate['success_rate_delta']:+.1%}"
    )
    print(
        f"Paired outcomes: residual wins={aggregate['residual_win_count']}, "
        f"regressions={aggregate['regression_count']}, "
        f"both success={aggregate['both_success_count']}, "
        f"both fail={aggregate['both_fail_count']}"
    )
    print(
        f"Mean tactile std reduction: {aggregate['mean_tactile_std_reduction']:.5f} "
        f"({aggregate['mean_tactile_std_reduction_pct']:+.1f}%)"
    )
    for profile, profile_summary in aggregate["by_profile"].items():
        if profile not in (
            "friction_only",
            "noise_only",
            "delay_only",
            "contact_combined",
            "low_friction_repeat",
        ):
            continue
        print(
            f"{profile}: success={profile_summary['residual_success_rate']:.1%}, "
            f"mean std increase={profile_summary['mean_tactile_std_increase']:+.5f}, "
            f"worsened={profile_summary['worsened_fraction']:.1%}"
        )
    for friction, level_summary in aggregate["by_friction_level"].items():
        print(
            f"friction={friction}: "
            f"baseline/residual success="
            f"{level_summary['baseline_success_rate']:.1%}/"
            f"{level_summary['residual_success_rate']:.1%}, "
            f"mean std reduction={level_summary['mean_tactile_std_reduction']:+.5f}"
        )
    print(f"Saved scenarios to {result.scenario_path}")
    print(f"Saved run rows to {result.runs_path}")
    print(f"Saved paired rows to {result.pairs_path}")
    print(f"Saved summary to {result.summary_path}")

    if aggregate["run_error_count"] > 0:
        return 2
    if args.fail_on_regression and aggregate["success_rate_delta"] < 0:
        return 3
    return 0


def main() -> None:
    raise SystemExit(run(parse_args()))


if __name__ == "__main__":
    main()
