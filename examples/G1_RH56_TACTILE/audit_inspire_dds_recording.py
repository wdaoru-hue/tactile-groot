# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Audit raw Inspire DDS recordings before admitting them to a real dataset."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Sequence

from inspire_dds_adapter import (
    CHANNEL_TO_PATCH,
    POLICY_TACTILE_CHANNEL_NAMES,
    InspireDdsFeatureConfig,
    InspireDdsRawLog,
)
import numpy as np


SEVERITY_RANK = {"PASS": 0, "WARN": 1, "FAIL": 2}
CONTACT_THRESHOLD = 0.05
KNOWN_EVENT_LABELS = {
    "recording_start",
    "recording_stop",
    "baseline",
    "contact_on",
    "hold",
    "release",
    "slip_on",
    "slip_recovery",
}


@dataclass(frozen=True)
class InspireAuditConfig:
    """Acceptance thresholds for one raw-data qualification pass."""

    minimum_rate_hz: float = 20.0
    maximum_rate_hz: float = 60.0
    long_gap_s: float = 0.10
    failure_gap_s: float = 0.50
    minimum_state_alignment_fraction: float = 0.99
    required_baseline_s: float = 3.0
    boundary_exclusion_s: float = 0.30
    minimum_target_peak: float = CONTACT_THRESHOLD
    saturation_threshold: float = 0.98
    maximum_saturated_fraction: float = 0.01
    minimum_supervised_frames: int = 64


@dataclass(frozen=True)
class AuditFinding:
    severity: str
    code: str
    message: str


def audit_inspire_dds_recording(
    path: str | Path,
    config: InspireAuditConfig | None = None,
    *,
    feature_config: InspireDdsFeatureConfig | None = None,
) -> dict[str, Any]:
    """Return a JSON-serializable quality report for one v1/v2 raw log."""

    config = config or InspireAuditConfig()
    log = InspireDdsRawLog(path, feature_config)
    findings: list[AuditFinding] = []

    def add(severity: str, code: str, message: str) -> None:
        findings.append(AuditFinding(severity, code, message))

    state_timing = _stream_timing(log.state_time_s, config.long_gap_s)
    touch_timing = _stream_timing(log.touch_time_s, config.long_gap_s)
    for stream, timing in (("state", state_timing), ("touch", touch_timing)):
        rate = timing["rate_hz"]
        if not config.minimum_rate_hz <= rate <= config.maximum_rate_hz:
            add(
                "WARN",
                f"{stream}_rate_out_of_range",
                f"{stream} rate {rate:.2f} Hz is outside "
                f"[{config.minimum_rate_hz:.1f}, {config.maximum_rate_hz:.1f}] Hz",
            )
        if timing["maximum_gap_s"] >= config.failure_gap_s:
            add(
                "FAIL",
                f"{stream}_gap_failure",
                f"{stream} maximum callback gap is {timing['maximum_gap_s'] * 1000:.1f} ms",
            )
        elif timing["long_gap_count"]:
            add(
                "WARN",
                f"{stream}_long_gaps",
                f"{stream} contains {timing['long_gap_count']} gaps above "
                f"{config.long_gap_s * 1000:.0f} ms",
            )

    aligned_fraction = float(np.mean(log.state_validity))
    if aligned_fraction < config.minimum_state_alignment_fraction:
        severity = "FAIL" if aligned_fraction < 0.95 else "WARN"
        add(
            severity,
            "state_alignment",
            f"Only {aligned_fraction:.2%} of tactile frames have a recent causal hand state",
        )

    invalid_counts = log.invalid_event_counts()
    if sum(invalid_counts.values()):
        add(
            "WARN",
            "invalid_callbacks",
            f"Recorder rejected DDS callbacks: {invalid_counts}",
        )

    event_stream = log.event_stream()
    event_report = _audit_events(event_stream, log, add)
    baseline_mask, baseline_source = _baseline_mask(log, config.required_baseline_s)
    baseline_duration_s = _mask_duration(log.touch_time_s, baseline_mask)
    if baseline_duration_s < config.required_baseline_s:
        severity = "FAIL" if log.schema_version >= 2 else "WARN"
        add(
            severity,
            "baseline_too_short",
            f"Usable {baseline_source} baseline is {baseline_duration_s:.2f} s; "
            f"at least {config.required_baseline_s:.2f} s is required",
        )

    tactile_report = _audit_tactile(log, baseline_mask, config)
    target_channel = _target_channel(log.metadata)
    if target_channel is not None:
        target_peak = tactile_report["channels"][target_channel]["peak"]
        if target_peak < config.minimum_target_peak:
            add(
                "FAIL",
                "target_response_missing",
                f"Expected {target_channel} response peaks at {target_peak:.4f}, below "
                f"{config.minimum_target_peak:.4f}",
            )
    saturated_fraction = tactile_report["overall_saturated_fraction"]
    if saturated_fraction > config.maximum_saturated_fraction:
        add(
            "WARN",
            "tactile_saturation",
            f"{saturated_fraction:.2%} of normalized channel samples are saturated",
        )

    annotation_report = _annotation_frame_report(log, config)
    if event_stream["time_s"].size == 0:
        add(
            "WARN",
            "annotations_missing",
            "Legacy/unannotated recording cannot provide supervised Contact or Slip labels",
        )
    elif annotation_report["supervised_frame_count"] < config.minimum_supervised_frames:
        add(
            "FAIL",
            "insufficient_supervised_frames",
            f"Only {annotation_report['supervised_frame_count']} frames remain after boundary masking",
        )

    if not findings:
        add("PASS", "qualified", "All configured raw-data quality checks passed")
    status = max(findings, key=lambda item: SEVERITY_RANK[item.severity]).severity
    trial = dict(log.metadata.get("trial", {}))
    report = {
        "schema": "inspire_dds_audit_v1",
        "status": status,
        "source": str(log.path),
        "raw_schema_version": log.schema_version,
        "hand": log.hand,
        "trial": trial,
        "config": asdict(config),
        "streams": {"state": state_timing, "touch": touch_timing},
        "alignment": {
            "valid_fraction": aligned_fraction,
            **_state_age_metrics(log),
        },
        "invalid_callbacks": invalid_counts,
        "baseline": {
            "source": baseline_source,
            "frame_count": int(np.sum(baseline_mask)),
            "duration_s": baseline_duration_s,
        },
        "events": event_report,
        "annotations": annotation_report,
        "tactile": tactile_report,
        "findings": [asdict(finding) for finding in findings],
    }
    return report


def save_audit_report(path: str | Path, report: dict[str, Any]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return output


def _stream_timing(time_s: np.ndarray, long_gap_s: float) -> dict[str, Any]:
    time_s = np.asarray(time_s, dtype=np.float64)
    intervals = np.diff(time_s)
    duration = float(time_s[-1] - time_s[0]) if time_s.size > 1 else 0.0
    rate = float((time_s.size - 1) / duration) if duration > 0 else 0.0
    return {
        "event_count": int(time_s.size),
        "duration_s": duration,
        "rate_hz": rate,
        "interval_ms_p50": float(np.percentile(intervals, 50) * 1000) if intervals.size else 0.0,
        "interval_ms_p95": float(np.percentile(intervals, 95) * 1000) if intervals.size else 0.0,
        "interval_ms_p99": float(np.percentile(intervals, 99) * 1000) if intervals.size else 0.0,
        "maximum_gap_s": float(np.max(intervals)) if intervals.size else 0.0,
        "long_gap_count": int(np.sum(intervals > long_gap_s)),
    }


def _audit_events(
    events: dict[str, np.ndarray],
    log: InspireDdsRawLog,
    add: Any,
) -> dict[str, Any]:
    labels = events["label"]
    times = events["time_s"]
    counts = {label: int(np.sum(labels == label)) for label in np.unique(labels)}
    errors = []
    if labels.size:
        if labels[0] != "recording_start":
            errors.append("first event is not recording_start")
        if labels[-1] != "recording_stop":
            errors.append("last event is not recording_stop")
        contact = False
        slip = False
        baseline_seen = False
        stopped = False
        for index, label in enumerate(labels):
            if stopped:
                errors.append(f"event after recording_stop at index {index}")
                break
            if label == "recording_start" and index != 0:
                errors.append(f"duplicate recording_start at index {index}")
            elif label == "baseline":
                if contact:
                    errors.append(f"baseline entered while contact is active at index {index}")
                baseline_seen = True
                contact = False
                slip = False
            elif label == "contact_on":
                if not baseline_seen:
                    errors.append(f"contact_on precedes baseline at index {index}")
                if contact:
                    errors.append(f"duplicate contact_on at index {index}")
                contact = True
                slip = False
            elif label == "hold":
                if not contact:
                    errors.append(f"hold without contact at index {index}")
            elif label == "release":
                if not contact:
                    errors.append(f"release without contact at index {index}")
                contact = False
                slip = False
            elif label == "slip_on":
                if not contact:
                    errors.append(f"slip_on without contact at index {index}")
                if slip:
                    errors.append(f"duplicate slip_on at index {index}")
                contact = True
                slip = True
            elif label == "slip_recovery":
                if not slip:
                    errors.append(f"slip_recovery without slip_on at index {index}")
                contact = True
                slip = False
            elif label == "recording_stop":
                stopped = True
            elif label not in KNOWN_EVENT_LABELS:
                errors.append(f"unknown event label {label!r} at index {index}")
        if not baseline_seen:
            errors.append("recording has no baseline event")
        if times[0] < 0 or times[-1] > log.recording_duration_s:
            errors.append("event timestamp lies outside recording bounds")
    for message in errors:
        add("FAIL", "event_sequence", message)
    durations = np.diff(times, append=times[-1] if times.size else 0.0)
    return {
        "count": int(labels.size),
        "counts_by_label": counts,
        "sequence_errors": errors,
        "timeline": [
            {"time_s": float(time), "label": str(label), "duration_s": float(duration)}
            for time, label, duration in zip(times, labels, durations, strict=True)
        ],
    }


def _baseline_mask(log: InspireDdsRawLog, required_s: float) -> tuple[np.ndarray, str]:
    annotated = log.frame_annotation_validity & (log.frame_event_label == "baseline")
    if np.any(annotated):
        return annotated, "annotated"
    elapsed = log.touch_time_s - log.touch_time_s[0]
    return elapsed <= required_s, "fallback_prefix"


def _mask_duration(time_s: np.ndarray, mask: np.ndarray) -> float:
    indices = np.flatnonzero(mask)
    if indices.size < 2:
        return 0.0
    intervals = np.diff(time_s)
    frame_period = float(np.median(intervals)) if intervals.size else 0.0
    return float(time_s[indices[-1]] - time_s[indices[0]] + frame_period)


def _state_age_metrics(log: InspireDdsRawLog) -> dict[str, float | None]:
    ages_ms = log.state_age_s[log.state_validity] * 1000
    if not ages_ms.size:
        return {
            "state_age_ms_p50": None,
            "state_age_ms_p95": None,
            "state_age_ms_max": None,
        }
    return {
        "state_age_ms_p50": float(np.percentile(ages_ms, 50)),
        "state_age_ms_p95": float(np.percentile(ages_ms, 95)),
        "state_age_ms_max": float(np.max(ages_ms)),
    }


def _audit_tactile(
    log: InspireDdsRawLog,
    baseline_mask: np.ndarray,
    config: InspireAuditConfig,
) -> dict[str, Any]:
    channels = {}
    saturated = log.tactile >= config.saturation_threshold
    for index, channel in enumerate(POLICY_TACTILE_CHANNEL_NAMES):
        values = log.tactile[:, index]
        raw = log.raw_touch_patch(channel).astype(np.float32).reshape(len(log), -1)
        baseline_raw = raw[baseline_mask]
        taxel_std = np.std(baseline_raw, axis=0) if baseline_raw.size else np.zeros(raw.shape[1])
        channels[channel] = {
            "patch": CHANNEL_TO_PATCH[channel],
            "peak": float(np.max(values)),
            "p95": float(np.percentile(values, 95)),
            "active_frame_fraction": float(np.mean(values > CONTACT_THRESHOLD)),
            "saturated_fraction": float(np.mean(saturated[:, index])),
            "baseline_taxel_std_median_raw": float(np.median(taxel_std)),
            "baseline_taxel_std_p95_raw": float(np.percentile(taxel_std, 95)),
            "constant_taxel_fraction": float(np.mean(np.ptp(raw, axis=0) == 0)),
        }
    return {
        "channels": channels,
        "strongest_channel": str(
            POLICY_TACTILE_CHANNEL_NAMES[int(np.argmax(np.max(log.tactile, axis=0)))]
        ),
        "overall_saturated_fraction": float(np.mean(saturated)),
    }


def _target_channel(metadata: dict[str, Any]) -> str | None:
    trial = metadata.get("trial", {})
    finger = str(trial.get("finger", "none"))
    region = str(trial.get("region", "none"))
    channel = f"{finger}_{region}"
    return channel if channel in CHANNEL_TO_PATCH else None


def _annotation_frame_report(
    log: InspireDdsRawLog,
    config: InspireAuditConfig,
) -> dict[str, Any]:
    boundary = np.zeros(len(log), dtype=bool)
    events = log.event_stream()
    experimental = ~np.isin(events["label"], ("recording_start", "recording_stop"))
    for event_time in events["time_s"][experimental]:
        boundary |= np.abs(log.touch_time_s - event_time) <= config.boundary_exclusion_s
    supervised = log.frame_annotation_validity & ~boundary
    return {
        "annotated_frame_count": int(np.sum(log.frame_annotation_validity)),
        "annotated_frame_fraction": float(np.mean(log.frame_annotation_validity)),
        "boundary_excluded_frame_count": int(np.sum(log.frame_annotation_validity & boundary)),
        "supervised_frame_count": int(np.sum(supervised)),
        "contact_frame_count": int(np.sum(log.frame_contact_label & supervised)),
        "slip_frame_count": int(np.sum(log.frame_slip_label & supervised)),
        "boundary_exclusion_s": config.boundary_exclusion_s,
    }


def resolve_inputs(path: str | Path) -> tuple[Path, ...]:
    source = Path(path).expanduser()
    if source.is_dir():
        files = tuple(sorted(source.glob("*.npz")))
    else:
        files = (source,)
    if not files:
        raise ValueError(f"No NPZ recordings found at {source}")
    return files


def _summary_row(report: dict[str, Any]) -> dict[str, Any]:
    state = report.get("streams", {}).get("state", {})
    touch = report.get("streams", {}).get("touch", {})
    alignment = report.get("alignment", {})
    baseline = report.get("baseline", {})
    events = report.get("events", {})
    annotations = report.get("annotations", {})
    tactile = report.get("tactile", {})
    return {
        "source": report["source"],
        "status": report["status"],
        "schema_version": report["raw_schema_version"],
        "hand": report["hand"],
        "trial_id": report["trial"].get("trial_id", ""),
        "state_rate_hz": state.get("rate_hz", ""),
        "touch_rate_hz": touch.get("rate_hz", ""),
        "state_max_gap_ms": state.get("maximum_gap_s", 0.0) * 1000 if state else "",
        "touch_max_gap_ms": touch.get("maximum_gap_s", 0.0) * 1000 if touch else "",
        "alignment_valid_fraction": alignment.get("valid_fraction", ""),
        "baseline_duration_s": baseline.get("duration_s", ""),
        "event_count": events.get("count", ""),
        "supervised_frame_count": annotations.get("supervised_frame_count", ""),
        "strongest_channel": tactile.get("strongest_channel", ""),
        "finding_codes": ",".join(item["code"] for item in report["findings"]),
    }


def _write_summary_csv(path: Path, reports: Sequence[dict[str, Any]]) -> Path:
    rows = [_summary_row(report) for report in reports]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="One NPZ file or directory.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline-duration-s", type=float, default=3.0)
    parser.add_argument("--boundary-exclusion-s", type=float, default=0.30)
    parser.add_argument("--strict-warnings", action="store_true")
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    config = InspireAuditConfig(
        required_baseline_s=args.baseline_duration_s,
        boundary_exclusion_s=args.boundary_exclusion_s,
    )
    reports = []
    for source in resolve_inputs(args.input):
        try:
            report = audit_inspire_dds_recording(
                source,
                config,
                feature_config=InspireDdsFeatureConfig(
                    baseline_duration_s=args.baseline_duration_s
                ),
            )
        except Exception as error:
            report = {
                "schema": "inspire_dds_audit_v1",
                "status": "FAIL",
                "source": str(source.expanduser().resolve()),
                "raw_schema_version": -1,
                "hand": "",
                "trial": {},
                "findings": [
                    {
                        "severity": "FAIL",
                        "code": "load_or_schema_error",
                        "message": str(error),
                    }
                ],
            }
        reports.append(report)
        output = args.output_dir / f"{source.stem}_audit.json"
        save_audit_report(output, report)
        codes = ", ".join(item["code"] for item in report["findings"])
        print(f"[{report['status']}] {source}: {codes}")
    _write_summary_csv(args.output_dir / "audit_summary.csv", reports)
    has_failure = any(report["status"] == "FAIL" for report in reports)
    has_warning = any(report["status"] == "WARN" for report in reports)
    return 2 if has_failure or (args.strict_warnings and has_warning) else 0


if __name__ == "__main__":
    raise SystemExit(main())
