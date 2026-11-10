# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys

import numpy as np
import pytest


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from rh56_joint_mapping import (  # noqa: E402
    POLICY_HAND_JOINT_NAMES,
    URDF_PATHS,
    Rh56PolicyToUrdfMapper,
    parse_rh56_mimic_joints,
    parse_rh56_revolute_joint_limits,
    resolve_urdf_package_paths,
)


def test_parse_rh56_urdf_revolute_joint_limits_for_both_hands():
    for side in ("left", "right"):
        limits = parse_rh56_revolute_joint_limits(URDF_PATHS[side])

        assert len(limits) == 12
        assert all(joint_name.startswith(side) for joint_name in limits)
        assert all(limit.upper > limit.lower for limit in limits.values())


def test_resolve_urdf_package_paths_rewrites_mesh_refs(tmp_path):
    resolved = resolve_urdf_package_paths(URDF_PATHS["right"], output_dir=tmp_path)
    text = resolved.read_text(encoding="utf-8")

    assert resolved.exists()
    assert "package://" not in text
    assert "right_thumb_1.STL" in text


def test_policy_zero_maps_to_urdf_lower_limits():
    mapper = Rh56PolicyToUrdfMapper("right")
    action = np.zeros((2, len(POLICY_HAND_JOINT_NAMES)), dtype=np.float32)

    urdf = mapper.policy_to_urdf_array(action)
    lower = np.asarray([mapper.joint_limits[name].lower for name in mapper.joint_names])

    np.testing.assert_allclose(urdf, np.repeat(lower[None], 2, axis=0), atol=1e-6)


def test_policy_one_maps_to_urdf_upper_limits():
    mapper = Rh56PolicyToUrdfMapper("left")
    action = np.ones((1, len(POLICY_HAND_JOINT_NAMES)), dtype=np.float32)

    urdf = mapper.policy_to_urdf_array(action)
    upper = np.asarray([mapper.joint_limits[name].upper for name in mapper.joint_names])

    np.testing.assert_allclose(urdf[0], upper, atol=1e-6)


def test_policy_index_dimension_only_drives_index_urdf_joints():
    mapper = Rh56PolicyToUrdfMapper("right")
    action = np.zeros((1, len(POLICY_HAND_JOINT_NAMES)), dtype=np.float32)
    action[0, 2] = 1.0

    urdf = mapper.policy_to_urdf_dict(action)

    assert np.allclose(
        urdf["right_index_1_joint"], mapper.joint_limits["right_index_1_joint"].upper
    )
    assert np.allclose(
        urdf["right_index_2_joint"], mapper.joint_limits["right_index_2_joint"].upper
    )
    assert np.allclose(
        urdf["right_thumb_1_joint"], mapper.joint_limits["right_thumb_1_joint"].lower
    )
    assert np.allclose(
        urdf["right_middle_1_joint"], mapper.joint_limits["right_middle_1_joint"].lower
    )


def test_round_trip_mapping_recovers_policy_closure():
    mapper = Rh56PolicyToUrdfMapper("left")
    action = np.asarray([[0.0, 0.25, 0.5, 0.75, 1.0, -1.0]], dtype=np.float32)

    urdf = mapper.policy_to_urdf_array(action)
    recovered = mapper.urdf_to_policy_array(urdf)

    np.testing.assert_allclose(recovered, np.clip(action, 0.0, 1.0), atol=1e-6)


def test_urdf_velocity_mapping_recovers_policy_velocity():
    mapper = Rh56PolicyToUrdfMapper("right")
    policy_velocity = np.asarray([0.1, -0.2, 0.3, -0.4, 0.5, -0.6], dtype=np.float32)
    urdf_velocity = []
    for policy_index, policy_name in enumerate(POLICY_HAND_JOINT_NAMES):
        for joint_name in mapper.groups[policy_name]:
            limit = mapper.joint_limits[joint_name]
            urdf_velocity.append(policy_velocity[policy_index] * (limit.upper - limit.lower))

    recovered = mapper.urdf_velocity_to_policy_array(np.asarray(urdf_velocity))

    np.testing.assert_allclose(recovered, policy_velocity, atol=1e-6)


def test_mimic_aware_mapping_follows_urdf_and_round_trips_root_joints():
    mapper = Rh56PolicyToUrdfMapper("right", respect_mimic=True)
    action = np.asarray([[0.5, 0.8, 0.7, 0.6, 0.5, 0.4]], dtype=np.float32)

    urdf = mapper.policy_to_urdf_array(action)
    by_name = dict(zip(mapper.joint_names, urdf[0], strict=True))
    mimics = parse_rh56_mimic_joints(URDF_PATHS["right"])

    for child, (parent, multiplier, offset) in mimics.items():
        assert by_name[child] == pytest.approx(by_name[parent] * multiplier + offset)
    np.testing.assert_allclose(mapper.urdf_to_policy_array(urdf), action, atol=1e-6)
