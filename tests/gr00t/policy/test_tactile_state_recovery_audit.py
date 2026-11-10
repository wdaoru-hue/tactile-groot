# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

from argparse import Namespace
from pathlib import Path
import sys

import numpy as np


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from audit_contact_recovery_trajectories import audit_trace  # noqa: E402


def test_recovery_audit_requires_release_recontact_slip_and_stable_recovery(tmp_path):
    length = 90
    stage = np.zeros(length, dtype=np.int8)
    cycle = np.full(length, -1, dtype=np.int16)
    stage[20:30], cycle[20:30] = 1, 0
    stage[30:40], cycle[30:40] = 2, 0
    stage[40:60], cycle[40:60] = 3, 0
    stage[60:90], cycle[60:90] = 4, 0
    normal_force = np.zeros((length, 5), dtype=np.float32)
    tangential_speed = np.zeros((length, 5), dtype=np.float32)
    normal_force[:24, 2] = 0.2
    normal_force[45:, 2] = 0.2
    tangential_speed[45:55, 2] = 0.08
    path = tmp_path / "probe.npz"
    np.savez_compressed(
        path,
        contact_probe_finger=np.asarray("middle"),
        contact_probe_stage=stage,
        contact_probe_cycle=cycle,
        right_finger_normal_force=normal_force,
        right_finger_tangential_speed=tangential_speed,
        time_s=np.arange(length, dtype=np.float64) * 0.01,
    )
    args = Namespace(
        contact_threshold=0.05,
        contact_release_threshold=0.03,
        slip_threshold=0.04,
        slip_release_threshold=0.025,
        onset_frames=2,
        release_frames=5,
        stable_frames=20,
    )

    rows = audit_trace(path, args)

    assert len(rows) == 1
    assert rows[0]["release_passed"]
    assert rows[0]["recontact_passed"]
    assert rows[0]["slip_during_recontact"]
    assert rows[0]["slip_recovery_passed"]
    assert rows[0]["passed"]
