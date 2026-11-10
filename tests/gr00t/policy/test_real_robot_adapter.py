# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys

import numpy as np


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from real_robot_adapter import AdapterConfig, MockG1Rh56Adapter, first_command  # noqa: E402
from run_hardware_loop import parse_args, run_loop  # noqa: E402
from schema import validate_action_schema, validate_observation_schema  # noqa: E402


def test_mock_adapter_emits_valid_observation_and_safe_action():
    adapter = MockG1Rh56Adapter(AdapterConfig(image_height=32, image_width=48))
    adapter.connect()

    observation = adapter.read_observation()
    safe_action = adapter.get_safe_hold_action()

    validate_observation_schema(observation)
    validate_action_schema(safe_action)
    assert observation["video"]["ego_view"].shape == (1, 1, 32, 48, 3)
    assert np.allclose(safe_action["left_hand_joints"], 0.0)


def test_mock_adapter_records_first_command():
    adapter = MockG1Rh56Adapter()
    adapter.connect()
    action = adapter.get_safe_hold_action()
    command = first_command(action)

    adapter.send_action(command)

    assert len(adapter.sent_actions) == 1
    assert adapter.last_action["left_hand_joints"].shape == (1, 1, 6)


def test_mock_hardware_loop_writes_finite_log(tmp_path):
    output = tmp_path / "hardware_loop_log.npz"
    args = parse_args(
        [
            "--adapter",
            "mock",
            "--steps",
            "3",
            "--output",
            str(output),
            "--no-sleep",
        ]
    )

    run_loop(args)
    data = np.load(output, allow_pickle=False)

    assert data["step"].shape == (3,)
    assert np.all(data["final_action_finite"] == 1.0)
    assert np.all(np.isfinite(data["sent_left_hand_j0"]))
