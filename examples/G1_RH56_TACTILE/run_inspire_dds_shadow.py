# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Run a frozen tactile-state estimator over a recorded Inspire DDS stream."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from inspire_dds_adapter import InspireDdsFeatureConfig, InspireDdsRawLog
import numpy as np
from tactile_state_shadow import TactileStateShadowConfig, TactileStateShadowRuntime


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--inference-decimation", type=int, default=1)
    parser.add_argument("--baseline-duration-s", type=float, default=3.0)
    parser.add_argument("--tactile-raw-full-scale", type=float, default=1000.0)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum frames to process; zero processes the complete recording.",
    )
    args = parser.parse_args(argv)
    if args.max_frames < 0:
        parser.error("--max-frames must be non-negative")
    return args


def run_shadow(args: argparse.Namespace) -> Path:
    log = InspireDdsRawLog(
        args.input,
        InspireDdsFeatureConfig(
            baseline_duration_s=args.baseline_duration_s,
            tactile_raw_full_scale=args.tactile_raw_full_scale,
        ),
    )
    runtime = TactileStateShadowRuntime.from_checkpoint(
        TactileStateShadowConfig(
            checkpoint_path=args.checkpoint,
            device=args.device,
            inference_decimation=args.inference_decimation,
        )
    )
    frame_count = len(log) if args.max_frames == 0 else min(len(log), args.max_frames)
    rows: dict[str, list[np.ndarray | float | bool]] = {
        "ready": [],
        "updated": [],
        "inference_latency_ms": [],
        "latent": [],
        "normal_force": [],
        "tangential_force": [],
        "force_uncertainty": [],
        "contact_probability": [],
        "slip_probability": [],
        "sensor_health_probability": [],
        "stability_probability": [],
        "valid_fraction": [],
        "contact_state": [],
        "slip_state": [],
    }
    input_tactile = []
    input_position = []
    input_velocity = []
    input_validity = []
    for index in range(frame_count):
        tactile, position, velocity, validity = log.bilateral_estimator_frame(index)
        output = runtime.observe(tactile, position, velocity, validity)
        input_tactile.append(tactile)
        input_position.append(position)
        input_velocity.append(velocity)
        input_validity.append(validity)
        for key in rows:
            rows[key].append(getattr(output, key))

    metadata = {
        "schema": "inspire_tactile_state_shadow_v1",
        "source": str(log.path),
        "hand": log.hand,
        "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
        "checkpoint_schema_version": runtime.checkpoint_schema_version,
        "history_length": runtime.history_length,
        "inference_decimation": args.inference_decimation,
        "baseline_duration_s": args.baseline_duration_s,
        "tactile_raw_full_scale": args.tactile_raw_full_scale,
        "labels_available": False,
        "control_authority": "none",
    }
    arrays: dict[str, np.ndarray] = {
        "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True)),
        "time_s": log.touch_time_s[:frame_count].copy(),
        "input_tactile": np.asarray(input_tactile, dtype=np.float32),
        "input_hand_position": np.asarray(input_position, dtype=np.float32),
        "input_hand_velocity": np.asarray(input_velocity, dtype=np.float32),
        "input_validity": np.asarray(input_validity, dtype=bool),
    }
    for key, values in rows.items():
        arrays[key] = np.asarray(values)

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **arrays)
    ready_count = int(np.sum(arrays["ready"]))
    updated_count = int(np.sum(arrays["updated"]))
    print(f"Saved read-only Shadow replay to {output_path}")
    print(f"Frames: {frame_count}; ready: {ready_count}; inference updates: {updated_count}")
    print(
        "Inference latency mean/max: "
        f"{runtime.mean_inference_latency_ms:.3f}/{runtime.max_inference_latency_ms:.3f} ms"
    )
    print("Labels: unavailable; Contact/Slip F1 must not be computed from this recording")
    return output_path


def main() -> None:
    run_shadow(parse_args())


if __name__ == "__main__":
    main()
