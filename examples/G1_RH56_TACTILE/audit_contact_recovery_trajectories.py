# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Audit scripted release, recontact, slip, and recovery events in V2 traces."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from tactile_state_dataset import _hysteretic_threshold


EXAMPLE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = EXAMPLE_DIR / "outputs" / "tactile_state_v2" / "data"
DEFAULT_OUTPUT_DIR = EXAMPLE_DIR / "outputs" / "tactile_state_v2" / "recovery_audit"
FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", default=[DEFAULT_INPUT])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--contact-threshold", type=float, default=0.05)
    parser.add_argument("--contact-release-threshold", type=float, default=0.03)
    parser.add_argument("--slip-threshold", type=float, default=0.005)
    parser.add_argument("--slip-release-threshold", type=float, default=0.003)
    parser.add_argument("--onset-frames", type=int, default=2)
    parser.add_argument("--release-frames", type=int, default=5)
    parser.add_argument("--stable-frames", type=int, default=30)
    return parser.parse_args(argv)


def audit_trace(path: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    with np.load(path, allow_pickle=False) as trace:
        if "contact_probe_finger" not in trace:
            return []
        required = (
            "contact_probe_cycle",
            "contact_probe_stage",
            "right_finger_normal_force",
            "right_finger_tangential_speed",
            "time_s",
        )
        missing = [key for key in required if key not in trace]
        if missing:
            raise KeyError(f"{path} is missing contact-probe keys {missing}")
        finger = str(trace["contact_probe_finger"])
        if not finger:
            return []
        finger_index = FINGER_NAMES.index(finger)
        normal_force = np.asarray(trace["right_finger_normal_force"], dtype=np.float64)
        tangential_speed = np.asarray(trace["right_finger_tangential_speed"], dtype=np.float64)
        contact = _hysteretic_threshold(
            normal_force[:, None, :],
            onset_threshold=args.contact_threshold,
            release_threshold=args.contact_release_threshold,
            onset_frames=args.onset_frames,
            release_frames=args.release_frames,
        )[:, 0]
        slip = _hysteretic_threshold(
            tangential_speed[:, None, :],
            onset_threshold=args.slip_threshold,
            release_threshold=args.slip_release_threshold,
            onset_frames=args.onset_frames,
            release_frames=args.release_frames,
            eligibility=contact[:, None, :],
        )[:, 0]
        stage = np.asarray(trace["contact_probe_stage"], dtype=np.int64)
        cycle = np.asarray(trace["contact_probe_cycle"], dtype=np.int64)
        time_s = np.asarray(trace["time_s"], dtype=np.float64)

    rows = []
    for cycle_index in sorted(set(cycle[cycle >= 0].tolist())):
        cycle_mask = cycle == cycle_index
        cycle_indices = np.flatnonzero(cycle_mask)
        release_indices = np.flatnonzero(cycle_mask & (stage == 1))
        released_indices = np.flatnonzero(cycle_mask & (stage == 2))
        recontact_indices = np.flatnonzero(cycle_mask & (stage == 3))
        recovery_indices = np.flatnonzero(cycle_mask & (stage == 4))
        if not all(
            values.size
            for values in (release_indices, released_indices, recontact_indices, recovery_indices)
        ):
            raise ValueError(f"{path}: cycle {cycle_index} is missing a probe stage")
        pre_start = max(0, int(cycle_indices[0]) - args.stable_frames)
        pre_indices = np.arange(pre_start, int(cycle_indices[0]))
        recontact_search = np.concatenate((recontact_indices, recovery_indices))
        contact_onset = _first_true_transition(contact[:, finger_index], recontact_search)
        slip_onset = _first_true_transition(slip[:, finger_index], recontact_search)
        stable_indices = recovery_indices[-args.stable_frames :]
        rows.append(
            {
                "trace": path.stem,
                "path": str(path.resolve()),
                "finger": finger,
                "cycle": int(cycle_index),
                "pre_contact_fraction": _fraction(contact[pre_indices, finger_index]),
                "released_contact_fraction": _fraction(contact[released_indices, finger_index]),
                "recontact_detected": contact_onset is not None,
                "recontact_delay_ms": _delay_ms(time_s, int(recontact_indices[0]), contact_onset),
                "slip_during_recontact": slip_onset is not None,
                "slip_onset_delay_ms": _delay_ms(time_s, int(recontact_indices[0]), slip_onset),
                "recovery_contact_fraction": _fraction(contact[stable_indices, finger_index]),
                "recovery_slip_fraction": _fraction(slip[stable_indices, finger_index]),
                "recovery_speed_median_mps": float(
                    np.median(tangential_speed[stable_indices, finger_index])
                ),
                "peak_recontact_speed_mps": float(
                    np.max(tangential_speed[recontact_search, finger_index])
                ),
                "release_passed": bool(
                    np.any(contact[pre_indices, finger_index])
                    and not np.any(contact[released_indices[-args.stable_frames :], finger_index])
                ),
                "recontact_passed": bool(
                    contact_onset is not None
                    and np.mean(contact[stable_indices, finger_index]) >= 0.9
                ),
                "slip_recovery_passed": bool(
                    slip_onset is not None and not np.any(slip[stable_indices, finger_index])
                ),
            }
        )
    for row in rows:
        row["passed"] = bool(
            row["release_passed"] and row["recontact_passed"] and row["slip_recovery_passed"]
        )
    return rows


def run(args: argparse.Namespace) -> dict[str, Path]:
    if args.stable_frames <= 0 or args.onset_frames <= 0 or args.release_frames <= 0:
        raise ValueError("frame counts must be positive")
    paths = []
    for requested in args.input:
        paths.extend(requested.rglob("*.npz") if requested.is_dir() else (requested,))
    paths = sorted(dict.fromkeys(path.resolve() for path in paths))
    rows = []
    for path in paths:
        rows.extend(audit_trace(path, args))
    if not rows:
        raise ValueError("no contact-probe trajectories found")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "recovery_events.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "schema_version": 1,
        "thresholds": {
            "contact_onset_n": args.contact_threshold,
            "contact_release_n": args.contact_release_threshold,
            "slip_onset_mps": args.slip_threshold,
            "slip_release_mps": args.slip_release_threshold,
            "onset_frames": args.onset_frames,
            "release_frames": args.release_frames,
            "stable_frames": args.stable_frames,
        },
        "summary": {
            "cycle_count": len(rows),
            "release_pass_count": sum(row["release_passed"] for row in rows),
            "recontact_pass_count": sum(row["recontact_passed"] for row in rows),
            "slip_recovery_pass_count": sum(row["slip_recovery_passed"] for row in rows),
            "full_pass_count": sum(row["passed"] for row in rows),
        },
        "cycles": rows,
    }
    json_path = args.output_dir / "recovery_events.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {"csv": csv_path, "json": json_path}


def main() -> None:
    outputs = run(parse_args())
    report = json.loads(outputs["json"].read_text(encoding="utf-8"))
    summary = report["summary"]
    print(
        "Recovery cycles release/recontact/slip-recovery/full="
        f"{summary['release_pass_count']}/{summary['recontact_pass_count']}/"
        f"{summary['slip_recovery_pass_count']}/{summary['full_pass_count']} "
        f"of {summary['cycle_count']}"
    )
    print(json.dumps({name: str(path) for name, path in outputs.items()}, indent=2))


def _first_true_transition(values: np.ndarray, search_indices: np.ndarray) -> int | None:
    transitions = np.asarray(values, dtype=bool) & ~np.r_[False, values[:-1]]
    selected = search_indices[transitions[search_indices]]
    return int(selected[0]) if selected.size else None


def _delay_ms(time_s: np.ndarray, start: int, event: int | None) -> float:
    return float((time_s[event] - time_s[start]) * 1000.0) if event is not None else math.nan


def _fraction(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else math.nan


if __name__ == "__main__":
    main()
