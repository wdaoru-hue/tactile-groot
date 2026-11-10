# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run MuJoCo V3.2 with simulated RH56 tactile residual feedback."""

import argparse
from pathlib import Path
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mujoco_grasp_v3_1 import DEFAULT_PREGRASP_ARM_POSITIONS  # noqa: E402
from mujoco_grasp_v3_2 import (  # noqa: E402
    DEFAULT_GENERATED_SCENE_PATH,
    DEFAULT_REPORT_PATH,
    DEFAULT_SNAPSHOT_PATH,
    DEFAULT_TRACE_PATH,
    MujocoGraspV32Config,
    run_mujoco_grasp_v3_2,
    save_mujoco_grasp_v3_2_report,
)
from mujoco_v1 import DEFAULT_G1_SCENE_PATH, MujocoUnavailableError  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-scene", type=Path, default=DEFAULT_G1_SCENE_PATH)
    parser.add_argument("--generated-scene", type=Path, default=DEFAULT_GENERATED_SCENE_PATH)
    parser.add_argument("--object-shape", choices=("box", "cylinder"), default="cylinder")
    parser.add_argument(
        "--object-position",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=(0.46, -0.11, 0.85),
    )
    parser.add_argument("--object-yaw-deg", type=float, default=0.0)
    parser.add_argument(
        "--object-half-size",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=(0.02, 0.025, 0.05),
    )
    parser.add_argument("--object-mass", type=float, default=0.03)
    parser.add_argument(
        "--object-friction",
        type=float,
        nargs=3,
        metavar=("SLIDE", "TORSION", "ROLL"),
        default=(3.0, 0.1, 0.01),
    )
    parser.add_argument(
        "--grasp-hand-command",
        type=float,
        nargs=6,
        metavar=("THUMB_S", "THUMB_F", "INDEX", "MIDDLE", "RING", "LITTLE"),
        default=(0.5, 0.4, 0.8, 0.8, 0.8, 0.8),
    )
    parser.add_argument(
        "--pregrasp-arm-positions",
        type=float,
        nargs=7,
        metavar=("SH_P", "SH_R", "SH_Y", "ELBOW", "WR_R", "WR_P", "WR_Y"),
        default=DEFAULT_PREGRASP_ARM_POSITIONS,
        help="Fixed right-arm pregrasp used only with --legacy-joint-pregrasp.",
    )
    ik = parser.add_argument_group("object-relative whole-body IK")
    ik.add_argument(
        "--legacy-joint-pregrasp",
        action="store_false",
        dest="cartesian_pregrasp_enabled",
        help="Use the legacy fixed joint pregrasp and position-only lift IK.",
    )
    ik.set_defaults(cartesian_pregrasp_enabled=True)
    ik.add_argument(
        "--pregrasp-palm-position-object",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=MujocoGraspV32Config.pregrasp_palm_position_object,
        help="Palm position in the object frame in meters.",
    )
    ik.add_argument(
        "--pregrasp-palm-quaternion-object",
        type=float,
        nargs=4,
        metavar=("W", "X", "Y", "Z"),
        default=MujocoGraspV32Config.pregrasp_palm_quaternion_object,
        help="Palm orientation in the object frame as a WXYZ quaternion.",
    )
    ik.add_argument(
        "--natural-arm-positions",
        type=float,
        nargs=7,
        metavar=("SH_P", "SH_R", "SH_Y", "ELBOW", "WR_R", "WR_P", "WR_Y"),
        default=MujocoGraspV32Config.natural_arm_positions,
        help="Natural right-arm posture used by the IK null-space task.",
    )
    ik.add_argument("--natural-waist-yaw", type=float, default=0.0)
    ik.add_argument("--ik-waist-yaw-limit", type=float, default=0.12)
    ik.add_argument("--ik-elbow-outward-weight", type=float, default=10.0)
    ik.add_argument("--ik-elbow-outward-offset", type=float, default=0.18)
    ik.add_argument("--ik-clearance-weight", type=float, default=2.0)
    ik.add_argument("--ik-min-elbow-torso-distance", type=float, default=0.145)
    ik.add_argument("--ik-min-wrist-table-clearance", type=float, default=0.025)
    parser.add_argument("--lift-height", type=float, default=0.1)
    parser.add_argument("--settle-steps", type=int, default=200)
    parser.add_argument("--approach-steps", type=int, default=1000)
    parser.add_argument("--pregrasp-steps", type=int, default=400)
    parser.add_argument("--finger-close-steps", type=int, default=700)
    parser.add_argument("--thumb-close-steps", type=int, default=700)
    parser.add_argument("--lift-steps", type=int, default=1200)
    parser.add_argument("--hold-steps", type=int, default=700)

    residual = parser.add_argument_group("tactile residual")
    residual.add_argument("--disable-residual", action="store_false", dest="residual_enabled")
    residual.set_defaults(residual_enabled=True)
    residual.add_argument("--tactile-force-scale", type=float, default=0.08)
    residual.add_argument("--tactile-smoothing", type=float, default=0.75)
    residual.add_argument("--tactile-noise-std", type=float, default=0.0)
    residual.add_argument("--tactile-delay-steps", type=int, default=0)
    residual.add_argument("--tactile-seed", type=int, default=0)
    residual.add_argument("--control-decimation", type=int, default=5)
    residual.add_argument("--gate-on-threshold", type=float, default=0.04)
    residual.add_argument("--gate-off-threshold", type=float, default=0.005)
    residual.add_argument("--target-force-low", type=float, default=0.015)
    residual.add_argument("--target-force-high", type=float, default=0.75)
    residual.add_argument("--close-delta", type=float, default=0.004)
    residual.add_argument("--open-delta", type=float, default=0.008)
    residual.add_argument("--max-residual", type=float, default=0.02)
    residual.add_argument("--adaptive-stabilization", action="store_true")
    residual.add_argument("--disable-adaptive-gain", action="store_false", dest="adaptive_gain")
    residual.add_argument(
        "--enable-slip-hysteresis",
        action="store_true",
        dest="slip_hysteresis",
    )
    residual.add_argument(
        "--enable-emergency-cooldown",
        action="store_true",
        dest="emergency_cooldown",
    )
    residual.set_defaults(
        adaptive_gain=True,
        slip_hysteresis=False,
        emergency_cooldown=False,
    )
    residual.add_argument("--adaptive-gain-min", type=float, default=0.35)
    residual.add_argument("--adaptive-std-start", type=float, default=0.08)
    residual.add_argument("--adaptive-std-full", type=float, default=0.18)
    residual.add_argument("--slip-confirm-updates", type=int, default=2)
    residual.add_argument("--slip-release-updates", type=int, default=3)
    residual.add_argument("--slip-release-slope", type=float, default=-0.01)
    residual.add_argument("--emergency-cooldown-steps", type=int, default=30)
    residual.add_argument(
        "--slip-confidence",
        action="store_true",
        help="Use tangential/normal force ratio to qualify and scale slip recovery.",
    )
    residual.add_argument("--slip-ratio-onset", type=float, default=0.10)
    residual.add_argument("--slip-ratio-full", type=float, default=0.35)
    residual.add_argument("--slip-confidence-threshold", type=float, default=0.45)
    residual.add_argument("--slip-confidence-release-smoothing", type=float, default=0.70)
    residual.add_argument("--slip-ratio-min-normal-force", type=float, default=0.05)
    residual.add_argument(
        "--block-positive-thumb-residual",
        action="store_true",
        help="Keep protective thumb opening but block residual thumb closing.",
    )

    shadow = parser.add_argument_group("read-only tactile-state shadow mode")
    shadow.add_argument(
        "--tactile-state-shadow-checkpoint",
        type=Path,
        default=None,
        help="Frozen estimator checkpoint; predictions are logged but never affect actions.",
    )
    shadow.add_argument("--tactile-state-shadow-device", default="cpu")
    shadow.add_argument(
        "--tactile-state-shadow-decimation",
        type=int,
        default=5,
        help="Run one shadow inference every N simulation steps after history warm-up.",
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_false", dest="gui")
    mode.add_argument("--gui", action="store_true", dest="gui")
    parser.set_defaults(gui=False)
    parser.add_argument("--no-realtime", action="store_false", dest="realtime")
    parser.set_defaults(realtime=True)
    parser.add_argument("--no-render", action="store_false", dest="render_snapshot")
    parser.set_defaults(render_snapshot=True)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT_PATH)
    parser.add_argument("--trace", type=Path, default=DEFAULT_TRACE_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--camera", default=None)
    parser.add_argument(
        "--camera-lookat",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=(0.28, -0.04, 0.86),
    )
    parser.add_argument("--camera-distance", type=float, default=1.35)
    parser.add_argument("--camera-azimuth", type=float, default=145.0)
    parser.add_argument("--camera-elevation", type=float, default=-12.0)
    parser.add_argument(
        "--gl-backend",
        choices=("egl", "osmesa", "glfw"),
        default=None,
    )
    parser.add_argument("--require-success", action="store_true")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    backend = args.gl_backend or ("glfw" if args.gui else "egl")
    config = MujocoGraspV32Config(
        base_scene_path=args.base_scene,
        generated_scene_path=args.generated_scene,
        object_shape=args.object_shape,
        object_position=tuple(args.object_position),
        object_yaw=np.deg2rad(args.object_yaw_deg),
        object_half_size=tuple(args.object_half_size),
        object_mass=args.object_mass,
        object_friction=tuple(args.object_friction),
        grasp_hand_command=tuple(args.grasp_hand_command),
        pregrasp_arm_positions=tuple(args.pregrasp_arm_positions),
        cartesian_pregrasp_enabled=args.cartesian_pregrasp_enabled,
        pregrasp_palm_position_object=tuple(args.pregrasp_palm_position_object),
        pregrasp_palm_quaternion_object=tuple(args.pregrasp_palm_quaternion_object),
        natural_arm_positions=tuple(args.natural_arm_positions),
        natural_waist_yaw=args.natural_waist_yaw,
        ik_waist_yaw_limit=args.ik_waist_yaw_limit,
        ik_elbow_outward_weight=args.ik_elbow_outward_weight,
        ik_elbow_outward_offset=args.ik_elbow_outward_offset,
        ik_clearance_weight=args.ik_clearance_weight,
        ik_min_elbow_torso_distance=args.ik_min_elbow_torso_distance,
        ik_min_wrist_table_clearance=args.ik_min_wrist_table_clearance,
        lift_height=args.lift_height,
        settle_steps=args.settle_steps,
        approach_steps=args.approach_steps,
        pregrasp_steps=args.pregrasp_steps,
        finger_close_steps=args.finger_close_steps,
        thumb_close_steps=args.thumb_close_steps,
        lift_steps=args.lift_steps,
        hold_steps=args.hold_steps,
        residual_enabled=args.residual_enabled,
        tactile_force_scale=args.tactile_force_scale,
        tactile_smoothing=args.tactile_smoothing,
        tactile_noise_std=args.tactile_noise_std,
        tactile_delay_steps=args.tactile_delay_steps,
        tactile_seed=args.tactile_seed,
        residual_control_decimation=args.control_decimation,
        gate_on_threshold=args.gate_on_threshold,
        gate_off_threshold=args.gate_off_threshold,
        target_force_low=args.target_force_low,
        target_force_high=args.target_force_high,
        residual_close_delta=args.close_delta,
        residual_open_delta=args.open_delta,
        max_residual=args.max_residual,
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
        block_positive_thumb_residual=args.block_positive_thumb_residual,
        tactile_state_shadow_checkpoint=args.tactile_state_shadow_checkpoint,
        tactile_state_shadow_device=args.tactile_state_shadow_device,
        tactile_state_shadow_inference_decimation=args.tactile_state_shadow_decimation,
        gui=args.gui,
        realtime=args.realtime,
        render_snapshot=args.render_snapshot,
        width=args.width,
        height=args.height,
        snapshot_path=args.snapshot,
        trace_path=args.trace,
        gl_backend=backend,
        camera_name=args.camera,
        camera_lookat=tuple(args.camera_lookat),
        camera_distance=args.camera_distance,
        camera_azimuth=args.camera_azimuth,
        camera_elevation=args.camera_elevation,
    )
    try:
        result = run_mujoco_grasp_v3_2(config)
    except (MujocoUnavailableError, ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"MuJoCo grasp V3.2 did not start: {exc}", file=sys.stderr)
        return 2

    output = save_mujoco_grasp_v3_2_report(args.report, result)
    print(
        f"Completed {result.completed_steps} steps in {result.wall_time_s:.3f}s; "
        f"stable={result.simulation_stable}, finite={result.state_finite}"
    )
    print(
        f"Grasp success={result.grasp_success}, residual={result.residual_enabled}, "
        f"max/final clearance={result.max_bottom_clearance:.4f}/"
        f"{result.final_bottom_clearance:.4f} m"
    )
    print(
        f"Hold lifted/tactile-contact={result.hold_lifted_fraction:.1%}/"
        f"{result.hold_tactile_contact_fraction:.1%}, "
        f"gate active={result.right_gate_active_fraction:.1%}"
    )
    print(
        f"Tactile peak/hold mean/std={result.peak_normalized_tactile:.4f}/"
        f"{result.hold_mean_normalized_tactile:.4f}/"
        f"{result.hold_normalized_tactile_std:.4f}"
    )
    print(
        f"Residual active steps={result.residual_active_steps}, "
        f"max correction={result.max_abs_residual:.4f}, "
        f"safety interventions={result.safety_intervention_steps}"
    )
    if config.adaptive_stabilization_enabled:
        print(
            f"Adaptive mean gain={result.mean_adaptive_gain:.4f}, "
            f"cooldown steps={result.safety_cooldown_steps}, "
            f"slip steps={result.slip_event_steps}"
        )
    print(
        f"Slip confidence mean/peak/high steps={result.mean_slip_confidence:.4f}/"
        f"{result.peak_slip_confidence:.4f}/{result.high_slip_confidence_steps}"
    )
    print(
        "Hold finger force "
        + ", ".join(
            f"{name}={force:.4f}"
            for name, force in zip(
                result.finger_names,
                result.hold_finger_force_mean,
                strict=True,
            )
        )
    )
    print(
        "Hold relative vertical drift/max downward slip="
        f"{result.hold_final_vertical_drift_relative_to_hand:+.4f}/"
        f"{result.hold_max_downward_slip_relative_to_hand:.4f} m"
    )
    print(
        "Hold thumb vertical force mean/peak downward="
        f"{result.hold_mean_thumb_vertical_force:+.4f}/"
        f"{result.hold_peak_thumb_downward_force:.4f} N"
    )
    print(
        "Hold axis tilt/mean torque="
        f"{result.hold_axis_tilt_change_deg:.2f} deg/"
        f"{result.hold_mean_hand_torque_norm:.4f} N m; "
        "contact collapse/time-to-drop="
        f"{result.hold_contact_collapse_time_s:.3f}/"
        f"{result.time_to_drop_after_lift_s:.3f} s"
    )
    print(
        "IK pregrasp/final position error="
        f"{result.ik_pregrasp_position_error:.6f}/"
        f"{result.ik_final_position_error:.6f} m; "
        "orientation error="
        f"{result.ik_pregrasp_orientation_error_deg:.3f}/"
        f"{result.ik_final_orientation_error_deg:.3f} deg"
    )
    print(
        "IK min elbow-torso/wrist-table clearance="
        f"{result.ik_min_elbow_torso_distance:.4f}/"
        f"{result.ik_min_wrist_table_clearance:.4f} m; "
        f"pregrasp waist yaw={result.ik_pregrasp_waist_yaw:+.4f} rad"
    )
    if result.tactile_state_shadow_enabled:
        print(
            "Tactile-state shadow ready/inferences="
            f"{result.tactile_state_shadow_ready_steps}/"
            f"{result.tactile_state_shadow_inference_count}; "
            "latency mean/max="
            f"{result.tactile_state_shadow_mean_inference_ms:.3f}/"
            f"{result.tactile_state_shadow_max_inference_ms:.3f} ms"
        )
    if result.trace_path is not None:
        print(f"Saved V3.2 trace to {result.trace_path}")
    if result.snapshot_path is not None:
        print(f"Saved V3.2 snapshot to {result.snapshot_path}")
    print(f"Saved V3.2 report to {output}")

    if not result.state_finite or not result.simulation_stable:
        return 2
    if args.require_success and not result.grasp_success:
        return 3
    return 0


def main() -> None:
    raise SystemExit(run(parse_args()))


if __name__ == "__main__":
    main()
