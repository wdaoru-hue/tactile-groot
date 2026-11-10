# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


EXAMPLE_DIR = Path(__file__).resolve().parents[3] / "examples" / "G1_RH56_TACTILE"
if str(EXAMPLE_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLE_DIR))

from mujoco_tactile_v3_2 import (  # noqa: E402
    FINGER_ACTION_INDICES,
    TACTILE_CHANNEL_COUNT,
    FingerTactileResidualController,
    HandCommandSafetyLimiter,
    MujocoRh56TactileAdapter,
    MujocoTactileConfig,
    MujocoTactileSample,
    TactileResidualConfig,
    _contact_tangential_speed_world,
    _force_on_object_world,
)


def _tactile(**channels: float) -> dict[str, np.ndarray]:
    values = {side: np.zeros(TACTILE_CHANNEL_COUNT, dtype=np.float32) for side in ("left", "right")}
    channel_indices = {
        "thumb": 3,
        "index": 6,
        "middle": 9,
        "ring": 12,
        "little": 15,
    }
    for key, force in channels.items():
        side, finger = key.split("_", maxsplit=1)
        values[side][channel_indices[finger]] = force
    return values


def _ratios(**fingers: float) -> dict[str, np.ndarray]:
    values = {side: np.zeros(5, dtype=np.float32) for side in ("left", "right")}
    finger_indices = {"thumb": 0, "index": 1, "middle": 2, "ring": 3, "little": 4}
    for key, ratio in fingers.items():
        side, finger = key.split("_", maxsplit=1)
        values[side][finger_indices[finger]] = ratio
    return values


def test_independent_gates_and_high_force_relief():
    controller = FingerTactileResidualController(
        TactileResidualConfig(
            control_decimation=1,
            gate_on_threshold=0.2,
            gate_off_threshold=0.05,
            target_force_high=0.7,
        )
    )

    output = controller.step(
        0,
        _tactile(right_thumb=0.9),
        correction_enabled=True,
        slip_recovery_enabled=False,
        low_force_recovery_enabled=False,
    )

    assert output.gate == {"left": 0.0, "right": 1.0}
    assert output.residual["left"].tolist() == [0.0] * 6
    assert output.residual["right"][FINGER_ACTION_INDICES["thumb"]] < 0.0
    assert np.count_nonzero(output.residual["right"]) == 1


def test_gate_hysteresis_waits_for_release_updates():
    controller = FingerTactileResidualController(
        TactileResidualConfig(
            control_decimation=1,
            gate_on_threshold=0.2,
            gate_off_threshold=0.1,
            gate_release_updates=3,
        )
    )

    first = controller.step(
        0,
        _tactile(right_index=0.4),
        correction_enabled=False,
        slip_recovery_enabled=False,
        low_force_recovery_enabled=False,
    )
    low_outputs = [
        controller.step(
            step,
            _tactile(right_index=0.05),
            correction_enabled=False,
            slip_recovery_enabled=False,
            low_force_recovery_enabled=False,
        )
        for step in range(1, 4)
    ]

    assert first.gate["right"] == 1.0
    assert [output.gate["right"] for output in low_outputs] == [1.0, 1.0, 0.0]


def test_low_force_recovery_only_closes_a_previously_contacted_finger():
    controller = FingerTactileResidualController(
        TactileResidualConfig(
            control_decimation=1,
            gate_on_threshold=0.2,
            gate_off_threshold=0.01,
            target_force_low=0.18,
            target_force_high=0.8,
            rapid_rise_threshold=0.5,
            close_delta=0.006,
        )
    )
    controller.step(
        0,
        _tactile(right_ring=0.3),
        correction_enabled=True,
        slip_recovery_enabled=False,
        low_force_recovery_enabled=True,
    )

    output = controller.step(
        1,
        _tactile(right_ring=0.1, right_little=0.1),
        correction_enabled=True,
        slip_recovery_enabled=False,
        low_force_recovery_enabled=True,
    )

    assert output.residual["right"][FINGER_ACTION_INDICES["ring"]] == pytest.approx(0.006)
    assert output.residual["right"][FINGER_ACTION_INDICES["little"]] == 0.0


def test_non_finite_tactile_disables_the_affected_hand():
    controller = FingerTactileResidualController(TactileResidualConfig(control_decimation=1))
    tactile = _tactile(left_thumb=0.2, right_thumb=0.2)
    tactile["right"][0] = np.nan

    output = controller.step(
        0,
        tactile,
        correction_enabled=True,
        slip_recovery_enabled=True,
        low_force_recovery_enabled=True,
    )

    assert output.gate["left"] == 1.0
    assert output.gate["right"] == 0.0
    assert not np.any(output.residual["right"])


def test_hand_command_safety_clips_residual_rate_and_emergency_force():
    config = TactileResidualConfig(
        max_residual=0.02,
        max_action_rate=0.01,
        emergency_force=0.9,
        emergency_open_delta=0.02,
    )
    limiter = HandCommandSafetyLimiter(config)
    nominal = np.full(6, 0.5)

    clipped = limiter.apply(
        nominal,
        np.full(6, 0.2),
        gate=1.0,
        max_tactile_force=0.2,
    )
    rate_limited = limiter.apply(
        np.full(6, 0.8),
        np.zeros(6),
        gate=1.0,
        max_tactile_force=0.2,
    )

    assert "residual_clip" in clipped.reasons
    np.testing.assert_allclose(clipped.command, 0.52)
    assert "rate_limit" in rate_limited.reasons
    np.testing.assert_allclose(rate_limited.command, 0.53)

    emergency_limiter = HandCommandSafetyLimiter(config)
    emergency = emergency_limiter.apply(
        nominal,
        np.zeros(6),
        gate=1.0,
        max_tactile_force=0.95,
    )
    assert "emergency_force" in emergency.reasons
    np.testing.assert_allclose(emergency.command[1:], 0.48)

    disabled_limiter = HandCommandSafetyLimiter(config)
    disabled = disabled_limiter.apply(
        nominal,
        np.zeros(6),
        gate=0.0,
        max_tactile_force=0.95,
    )
    assert not disabled.intervened
    np.testing.assert_allclose(disabled.command, nominal)


def test_adaptive_slip_hysteresis_scales_closing_gain_and_releases_cleanly():
    config = TactileResidualConfig(
        history_length=4,
        control_decimation=1,
        gate_on_threshold=0.1,
        gate_off_threshold=0.01,
        target_force_high=0.95,
        slip_drop_threshold=0.05,
        slip_close_delta=0.008,
        adaptive_stabilization=True,
        slip_hysteresis_enabled=True,
        adaptive_gain_min=0.25,
        adaptive_std_start=0.01,
        adaptive_std_full=0.10,
        slip_confirm_updates=2,
        slip_release_updates=2,
        slip_release_slope=-0.01,
    )
    controller = FingerTactileResidualController(config)

    outputs = []
    for step, force in enumerate((0.8, 0.6, 0.4)):
        outputs.append(
            controller.step(
                step,
                _tactile(right_index=force),
                correction_enabled=True,
                slip_recovery_enabled=True,
                low_force_recovery_enabled=False,
            )
        )

    index = FINGER_ACTION_INDICES["index"]
    assert not outputs[1].slip["right"][1]
    assert outputs[2].slip["right"][1]
    assert config.adaptive_gain_min <= outputs[2].adaptive_gain["right"][1] < 1.0
    assert 0 < outputs[2].residual["right"][index] < config.slip_close_delta

    release_outputs = []
    for step in range(3, 7):
        release_outputs.append(
            controller.step(
                step,
                _tactile(right_index=0.4),
                correction_enabled=True,
                slip_recovery_enabled=True,
                low_force_recovery_enabled=False,
            )
        )
    assert release_outputs[-2].slip["right"][1]
    assert not release_outputs[-1].slip["right"][1]


def test_finger_tangent_normal_ratio_uses_grouped_contact_forces():
    normal = {side: np.zeros(TACTILE_CHANNEL_COUNT, dtype=np.float32) for side in ("left", "right")}
    tangent = {
        side: np.zeros(TACTILE_CHANNEL_COUNT, dtype=np.float32) for side in ("left", "right")
    }
    force_world = {
        side: np.zeros((TACTILE_CHANNEL_COUNT, 3), dtype=np.float32) for side in ("left", "right")
    }
    tangential_speed = {
        side: np.zeros(TACTILE_CHANNEL_COUNT, dtype=np.float32) for side in ("left", "right")
    }
    channel_contact_count = {
        side: np.zeros(TACTILE_CHANNEL_COUNT, dtype=np.int16) for side in ("left", "right")
    }
    normal["right"][[4, 5]] = (2.0, 1.0)
    tangent["right"][[4, 5]] = (0.4, 0.2)
    force_world["right"][4] = (0.1, 0.2, 0.3)
    force_world["right"][5] = (0.4, 0.5, 0.6)
    tangential_speed["right"][[4, 5]] = (0.01, 0.03)
    channel_contact_count["right"][[4, 5]] = (1, 2)
    normal["right"][9] = 0.01
    tangent["right"][9] = 1.0
    sample = MujocoTactileSample(
        raw_normal=normal,
        raw_tangent=tangent,
        raw_force_world=force_world,
        raw_tangential_speed=tangential_speed,
        channel_contact_count=channel_contact_count,
        normalized=normal,
        mapped_contact_count={"left": 0, "right": 2},
    )

    ratio = sample.finger_tangent_normal_ratio("right", min_normal_force=0.05)
    finger_force = sample.finger_force_world("right")
    finger_speed = sample.finger_tangential_speed("right")
    finger_contacts = sample.finger_contact_count("right")

    assert ratio[1] == pytest.approx(0.2)
    assert ratio[2] == 0.0
    assert finger_speed[1] == pytest.approx((2.0 * 0.01 + 1.0 * 0.03) / 3.0)
    assert finger_contacts[1] == 3
    np.testing.assert_allclose(finger_force[1], (0.5, 0.7, 0.9))


def test_contact_force_transform_returns_force_acting_on_object():
    contact = SimpleNamespace(
        frame=np.asarray(
            [
                [0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
            ]
        )
    )
    contact_force = np.asarray([2.0, 3.0, 4.0, 0.0, 0.0, 0.0])

    force_if_geom2 = _force_on_object_world(
        contact,
        contact_force,
        object_is_geom1=False,
    )
    force_if_geom1 = _force_on_object_world(
        contact,
        contact_force,
        object_is_geom1=True,
    )

    np.testing.assert_allclose(force_if_geom2, (4.0, 3.0, -2.0))
    np.testing.assert_allclose(force_if_geom1, (-4.0, -3.0, 2.0))


def test_contact_tangential_speed_uses_relative_point_velocity():
    class FakeMujoco:
        mjtObj = SimpleNamespace(mjOBJ_BODY=1)

        @staticmethod
        def mj_objectVelocity(model, data, objtype, body_id, output, local):
            del model, data, objtype, local
            output[:] = {
                1: (0.0, 0.0, 0.0, 0.0, 0.1, 0.0),
                2: (0.0, 0.0, 0.0, 0.0, 0.4, 0.0),
            }[body_id]

    model = SimpleNamespace(geom_bodyid=np.asarray([1, 2]))
    data = SimpleNamespace(xpos=np.zeros((3, 3), dtype=np.float64))
    contact = SimpleNamespace(
        geom1=0,
        geom2=1,
        pos=np.zeros(3),
        frame=np.eye(3),
    )

    speed = _contact_tangential_speed_world(FakeMujoco(), model, data, contact)

    assert speed == pytest.approx(0.3)


def test_slip_confidence_rejects_static_load_and_scales_dynamic_recovery():
    config = TactileResidualConfig(
        history_length=4,
        control_decimation=1,
        gate_on_threshold=0.1,
        gate_off_threshold=0.01,
        target_force_high=0.95,
        slip_drop_threshold=0.05,
        slip_close_delta=0.008,
        slip_confidence_enabled=True,
        slip_ratio_onset=0.10,
        slip_ratio_full=0.30,
        slip_confidence_threshold=0.45,
        slip_confidence_release_smoothing=0.5,
    )
    controller = FingerTactileResidualController(config)

    static = controller.step(
        0,
        _tactile(right_index=0.8),
        tangent_normal_ratio=_ratios(right_index=0.30),
        correction_enabled=True,
        slip_recovery_enabled=True,
        low_force_recovery_enabled=False,
    )
    dropping = controller.step(
        1,
        _tactile(right_index=0.6),
        tangent_normal_ratio=_ratios(right_index=0.25),
        correction_enabled=True,
        slip_recovery_enabled=True,
        low_force_recovery_enabled=False,
    )

    index = FINGER_ACTION_INDICES["index"]
    assert static.slip_confidence["right"][1] == pytest.approx(0.35)
    assert not static.slip["right"][1]
    assert dropping.slip_confidence["right"][1] == pytest.approx(0.75)
    assert dropping.slip["right"][1]
    assert dropping.residual["right"][index] == pytest.approx(0.006)


def test_emergency_cooldown_blocks_immediate_reclosing():
    config = TactileResidualConfig(
        max_action_rate=1.0,
        emergency_force=0.9,
        emergency_open_delta=0.02,
        adaptive_stabilization=True,
        emergency_cooldown_enabled=True,
        emergency_cooldown_steps=2,
    )
    limiter = HandCommandSafetyLimiter(config)
    nominal = np.full(6, 0.5)

    emergency = limiter.apply(
        nominal,
        np.zeros(6),
        gate=1.0,
        max_tactile_force=0.95,
    )
    first_cooldown = limiter.apply(
        nominal,
        np.full(6, 0.02),
        gate=1.0,
        max_tactile_force=0.2,
    )
    second_cooldown = limiter.apply(
        nominal,
        np.full(6, 0.02),
        gate=1.0,
        max_tactile_force=0.2,
    )
    released = limiter.apply(
        nominal,
        np.full(6, 0.02),
        gate=1.0,
        max_tactile_force=0.2,
    )

    np.testing.assert_allclose(emergency.command[1:], 0.48)
    assert first_cooldown.cooldown_active
    assert second_cooldown.cooldown_active
    assert "emergency_cooldown" in first_cooldown.reasons
    np.testing.assert_allclose(first_cooldown.command[1:], 0.48)
    np.testing.assert_allclose(second_cooldown.command[1:], 0.48)
    assert not released.cooldown_active
    np.testing.assert_allclose(released.command, 0.52)


def test_tactile_noise_and_delay_are_seeded_and_reproducible():
    class FakeMujoco:
        mjtObj = SimpleNamespace(mjOBJ_BODY=0)

        @staticmethod
        def mj_name2id(model, object_type, name):
            return -1

    config = MujocoTactileConfig(
        smoothing=0.0,
        noise_std=0.1,
        delay_steps=2,
        seed=9,
    )
    data = SimpleNamespace(ncon=0)
    first_adapter = MujocoRh56TactileAdapter(FakeMujoco(), SimpleNamespace(), set(), config)
    second_adapter = MujocoRh56TactileAdapter(FakeMujoco(), SimpleNamespace(), set(), config)

    first_samples = [first_adapter.read(data) for _ in range(3)]
    second_samples = [second_adapter.read(data) for _ in range(3)]

    assert not np.any(first_samples[0].normalized["right"])
    assert not np.any(first_samples[1].normalized["right"])
    assert np.any(first_samples[2].normalized["right"])
    np.testing.assert_allclose(
        first_samples[2].normalized["right"],
        second_samples[2].normalized["right"],
    )
