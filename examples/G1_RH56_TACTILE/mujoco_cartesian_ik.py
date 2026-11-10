# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Object-relative 6D whole-body IK for the MuJoCo G1 + RH56 grasp."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class GraspKinematicPlan:
    pregrasp_arm_positions: np.ndarray
    pregrasp_waist_yaw: float
    lift_arm_waypoints: np.ndarray
    lift_waist_yaw_waypoints: np.ndarray
    target_palm_position: np.ndarray
    target_palm_rotation: np.ndarray
    pregrasp_position_error: float
    pregrasp_orientation_error_deg: float
    final_position_error: float
    final_orientation_error_deg: float
    minimum_elbow_torso_distance: float
    minimum_wrist_table_clearance: float


@dataclass(frozen=True)
class _IKModelIds:
    joint_ids: np.ndarray
    qpos_addresses: np.ndarray
    dof_addresses: np.ndarray
    palm_body_id: int
    object_body_id: int
    elbow_body_id: int
    shoulder_body_id: int
    torso_body_id: int
    wrist_body_id: int


def solve_object_relative_grasp_plan(
    mujoco: Any,
    model: Any,
    config: Any,
    right_arm_joint_names: Sequence[str],
) -> GraspKinematicPlan:
    """Solve pregrasp and orientation-locked lift waypoints."""
    ids = _resolve_ids(mujoco, model, right_arm_joint_names)
    data = mujoco.MjData(model)
    q_reference = np.asarray(
        (config.natural_waist_yaw, *config.natural_arm_positions),
        dtype=np.float64,
    )
    q = q_reference.copy()
    _set_joint_positions(data, ids, q)
    mujoco.mj_forward(model, data)

    object_position = data.xpos[ids.object_body_id].copy()
    object_rotation = data.xmat[ids.object_body_id].reshape(3, 3).copy()
    relative_position = np.asarray(config.pregrasp_palm_position_object, dtype=np.float64)
    relative_rotation = _quaternion_to_matrix(
        np.asarray(config.pregrasp_palm_quaternion_object, dtype=np.float64)
    )
    target_position = object_position + object_rotation @ relative_position
    target_rotation = object_rotation @ relative_rotation

    q, pregrasp_metrics = _solve_pose(
        mujoco,
        model,
        data,
        ids,
        config,
        q,
        q_reference,
        target_position,
        target_rotation,
    )
    arm_waypoints = [q[1:].copy()]
    waist_waypoints = [float(q[0])]
    minimum_elbow_distance = pregrasp_metrics.elbow_torso_distance
    minimum_wrist_clearance = pregrasp_metrics.wrist_table_clearance
    final_metrics = pregrasp_metrics

    for lift_height in np.linspace(
        config.lift_height / config.lift_waypoint_count,
        config.lift_height,
        config.lift_waypoint_count,
    ):
        lift_target = target_position + np.asarray([0.0, 0.0, lift_height])
        q, final_metrics = _solve_pose(
            mujoco,
            model,
            data,
            ids,
            config,
            q,
            q_reference,
            lift_target,
            target_rotation,
        )
        arm_waypoints.append(q[1:].copy())
        waist_waypoints.append(float(q[0]))
        minimum_elbow_distance = min(
            minimum_elbow_distance,
            final_metrics.elbow_torso_distance,
        )
        minimum_wrist_clearance = min(
            minimum_wrist_clearance,
            final_metrics.wrist_table_clearance,
        )

    plan = GraspKinematicPlan(
        pregrasp_arm_positions=arm_waypoints[0].copy(),
        pregrasp_waist_yaw=waist_waypoints[0],
        lift_arm_waypoints=np.asarray(arm_waypoints, dtype=np.float64),
        lift_waist_yaw_waypoints=np.asarray(waist_waypoints, dtype=np.float64),
        target_palm_position=target_position,
        target_palm_rotation=target_rotation,
        pregrasp_position_error=pregrasp_metrics.position_error,
        pregrasp_orientation_error_deg=pregrasp_metrics.orientation_error_deg,
        final_position_error=final_metrics.position_error,
        final_orientation_error_deg=final_metrics.orientation_error_deg,
        minimum_elbow_torso_distance=minimum_elbow_distance,
        minimum_wrist_table_clearance=minimum_wrist_clearance,
    )
    _validate_plan(plan, config)
    return plan


@dataclass(frozen=True)
class _PoseMetrics:
    position_error: float
    orientation_error_deg: float
    elbow_torso_distance: float
    wrist_table_clearance: float


def _solve_pose(
    mujoco: Any,
    model: Any,
    data: Any,
    ids: _IKModelIds,
    config: Any,
    q_initial: np.ndarray,
    q_reference: np.ndarray,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
) -> tuple[np.ndarray, _PoseMetrics]:
    q = q_initial.copy()
    lower, upper = _joint_bounds(model, ids, config)
    variable_count = len(q)

    for iteration in range(config.ik_iterations_per_waypoint):
        _set_joint_positions(data, ids, q)
        mujoco.mj_forward(model, data)
        palm_position = data.xpos[ids.palm_body_id]
        palm_rotation = data.xmat[ids.palm_body_id].reshape(3, 3)
        position_error = target_position - palm_position
        orientation_error = rotation_error_vector(target_rotation, palm_rotation)

        palm_jacobian_position, palm_jacobian_rotation = _body_jacobians(
            mujoco,
            model,
            data,
            ids.palm_body_id,
            ids.dof_addresses,
        )
        primary_rows = [
            config.ik_position_weight * palm_jacobian_position,
            config.ik_orientation_weight * palm_jacobian_rotation,
        ]
        primary_errors = [
            config.ik_position_weight * position_error,
            config.ik_orientation_weight * orientation_error,
        ]

        posture_weights = _posture_weights(config, variable_count)
        secondary_rows = [np.diag(np.sqrt(posture_weights))]
        secondary_errors = [np.sqrt(posture_weights) * (q_reference - q)]

        _append_elbow_outward_task(
            mujoco,
            model,
            data,
            ids,
            config,
            secondary_rows,
            secondary_errors,
        )
        _append_clearance_tasks(
            mujoco,
            model,
            data,
            ids,
            config,
            secondary_rows,
            secondary_errors,
        )

        primary_jacobian = np.vstack(primary_rows)
        primary_error = np.concatenate(primary_errors)
        inverse_motion_metric = np.eye(variable_count)
        inverse_motion_metric[0, 0] = 1.0 / (1.0 + 100.0 * config.ik_waist_regularization_weight)
        task_matrix = (
            primary_jacobian @ inverse_motion_metric @ primary_jacobian.T
            + config.ik_damping * np.eye(primary_jacobian.shape[0])
        )
        primary_pseudoinverse = (
            inverse_motion_metric @ primary_jacobian.T @ np.linalg.inv(task_matrix)
        )
        primary_delta = primary_pseudoinverse @ primary_error
        undamped_task_matrix = primary_jacobian @ inverse_motion_metric @ primary_jacobian.T
        null_space_pseudoinverse = (
            inverse_motion_metric
            @ primary_jacobian.T
            @ np.linalg.pinv(undamped_task_matrix, rcond=1e-8)
        )
        null_space = np.eye(variable_count) - null_space_pseudoinverse @ primary_jacobian

        secondary_jacobian = np.vstack(secondary_rows)
        secondary_error = np.concatenate(secondary_errors)
        secondary_delta = np.linalg.solve(
            secondary_jacobian.T @ secondary_jacobian + config.ik_damping * np.eye(variable_count),
            secondary_jacobian.T @ secondary_error,
        )
        delta = primary_delta + null_space @ secondary_delta
        delta = np.clip(delta, -config.ik_max_delta, config.ik_max_delta)
        q = np.clip(q + delta, lower, upper)

        pose_converged = (
            np.linalg.norm(position_error) <= config.ik_tolerance
            and np.linalg.norm(orientation_error) <= config.ik_orientation_tolerance
        )
        if iteration >= 4 and pose_converged and np.linalg.norm(delta) <= 1e-6:
            break

    _set_joint_positions(data, ids, q)
    mujoco.mj_forward(model, data)
    return q, _pose_metrics(data, ids, config, target_position, target_rotation)


def _append_elbow_outward_task(
    mujoco: Any,
    model: Any,
    data: Any,
    ids: _IKModelIds,
    config: Any,
    rows: list[np.ndarray],
    errors: list[np.ndarray],
) -> None:
    if config.ik_elbow_outward_weight <= 0:
        return
    elbow_jacobian, _ = _body_jacobians(
        mujoco,
        model,
        data,
        ids.elbow_body_id,
        ids.dof_addresses,
    )
    shoulder_jacobian, _ = _body_jacobians(
        mujoco,
        model,
        data,
        ids.shoulder_body_id,
        ids.dof_addresses,
    )
    lateral_offset = data.xpos[ids.elbow_body_id, 1] - data.xpos[ids.shoulder_body_id, 1]
    desired_offset = -config.ik_elbow_outward_offset
    weight = np.sqrt(config.ik_elbow_outward_weight)
    rows.append(weight * (elbow_jacobian[1:2] - shoulder_jacobian[1:2]))
    errors.append(np.asarray([weight * (desired_offset - lateral_offset)]))


def _append_clearance_tasks(
    mujoco: Any,
    model: Any,
    data: Any,
    ids: _IKModelIds,
    config: Any,
    rows: list[np.ndarray],
    errors: list[np.ndarray],
) -> None:
    elbow_position = data.xpos[ids.elbow_body_id]
    torso_position = data.xpos[ids.torso_body_id]
    difference = elbow_position - torso_position
    distance = float(np.linalg.norm(difference))
    if distance < config.ik_min_elbow_torso_distance and distance > 1e-9:
        elbow_jacobian, _ = _body_jacobians(
            mujoco,
            model,
            data,
            ids.elbow_body_id,
            ids.dof_addresses,
        )
        torso_jacobian, _ = _body_jacobians(
            mujoco,
            model,
            data,
            ids.torso_body_id,
            ids.dof_addresses,
        )
        direction = difference / distance
        weight = np.sqrt(config.ik_clearance_weight)
        rows.append(weight * (direction @ (elbow_jacobian - torso_jacobian))[None, :])
        errors.append(
            np.asarray(
                [weight * (config.ik_min_elbow_torso_distance - distance)],
                dtype=np.float64,
            )
        )

    wrist_position = data.xpos[ids.wrist_body_id]
    minimum_wrist_z = config.table_height + config.ik_min_wrist_table_clearance
    if wrist_position[2] < minimum_wrist_z:
        wrist_jacobian, _ = _body_jacobians(
            mujoco,
            model,
            data,
            ids.wrist_body_id,
            ids.dof_addresses,
        )
        weight = np.sqrt(config.ik_clearance_weight)
        rows.append(weight * wrist_jacobian[2:3])
        errors.append(np.asarray([weight * (minimum_wrist_z - wrist_position[2])]))


def _pose_metrics(
    data: Any,
    ids: _IKModelIds,
    config: Any,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
) -> _PoseMetrics:
    palm_position = data.xpos[ids.palm_body_id]
    palm_rotation = data.xmat[ids.palm_body_id].reshape(3, 3)
    elbow_torso_distance = float(
        np.linalg.norm(data.xpos[ids.elbow_body_id] - data.xpos[ids.torso_body_id])
    )
    wrist_table_clearance = float(data.xpos[ids.wrist_body_id, 2] - config.table_height)
    return _PoseMetrics(
        position_error=float(np.linalg.norm(target_position - palm_position)),
        orientation_error_deg=float(
            np.degrees(np.linalg.norm(rotation_error_vector(target_rotation, palm_rotation)))
        ),
        elbow_torso_distance=elbow_torso_distance,
        wrist_table_clearance=wrist_table_clearance,
    )


def rotation_error_vector(target_rotation: np.ndarray, current_rotation: np.ndarray) -> np.ndarray:
    """Return the world-frame rotation vector from current to target."""
    relative = target_rotation @ current_rotation.T
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    skew = np.asarray(
        [
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ],
        dtype=np.float64,
    )
    if angle < 1e-8:
        return 0.5 * skew
    sine = float(np.sin(angle))
    if abs(sine) < 1e-8:
        symmetric = 0.5 * (relative + relative.T)
        eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
        axis = eigenvectors[:, int(np.argmax(eigenvalues))]
        return angle * axis / max(np.linalg.norm(axis), 1e-12)
    return angle * skew / (2.0 * sine)


def _validate_plan(plan: GraspKinematicPlan, config: Any) -> None:
    position_limit = max(5.0 * config.ik_tolerance, 1e-3)
    orientation_limit_deg = max(
        5.0 * np.degrees(config.ik_orientation_tolerance),
        1.0,
    )
    if max(plan.pregrasp_position_error, plan.final_position_error) > position_limit:
        raise RuntimeError(
            "whole-body IK position target is unreachable: "
            f"pregrasp={plan.pregrasp_position_error:.6f} m, "
            f"final={plan.final_position_error:.6f} m"
        )
    if (
        max(
            plan.pregrasp_orientation_error_deg,
            plan.final_orientation_error_deg,
        )
        > orientation_limit_deg
    ):
        raise RuntimeError(
            "whole-body IK orientation target is unreachable: "
            f"pregrasp={plan.pregrasp_orientation_error_deg:.3f} deg, "
            f"final={plan.final_orientation_error_deg:.3f} deg"
        )
    clearance_tolerance = 1e-4
    if plan.minimum_elbow_torso_distance < config.ik_min_elbow_torso_distance - clearance_tolerance:
        raise RuntimeError(
            "whole-body IK violates elbow-to-torso clearance: "
            f"{plan.minimum_elbow_torso_distance:.4f} m < "
            f"{config.ik_min_elbow_torso_distance:.4f} m"
        )
    if (
        plan.minimum_wrist_table_clearance
        < config.ik_min_wrist_table_clearance - clearance_tolerance
    ):
        raise RuntimeError(
            "whole-body IK violates wrist-to-table clearance: "
            f"{plan.minimum_wrist_table_clearance:.4f} m < "
            f"{config.ik_min_wrist_table_clearance:.4f} m"
        )


def _body_jacobians(
    mujoco: Any,
    model: Any,
    data: Any,
    body_id: int,
    dof_addresses: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    jacobian_position = np.zeros((3, model.nv), dtype=np.float64)
    jacobian_rotation = np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jacBody(
        model,
        data,
        jacobian_position,
        jacobian_rotation,
        body_id,
    )
    return (
        jacobian_position[:, dof_addresses],
        jacobian_rotation[:, dof_addresses],
    )


def _posture_weights(config: Any, variable_count: int) -> np.ndarray:
    weights = np.full(variable_count, config.ik_posture_weight, dtype=np.float64)
    weights[0] = config.ik_waist_regularization_weight
    for arm_index in (1, 2, 3):
        weights[1 + arm_index] = config.ik_priority_posture_weight
    return weights


def _joint_bounds(
    model: Any,
    ids: _IKModelIds,
    config: Any,
) -> tuple[np.ndarray, np.ndarray]:
    lower = np.full(len(ids.joint_ids), -np.inf, dtype=np.float64)
    upper = np.full(len(ids.joint_ids), np.inf, dtype=np.float64)
    for index, joint_id in enumerate(ids.joint_ids):
        if model.jnt_limited[joint_id]:
            lower[index], upper[index] = model.jnt_range[joint_id]
    lower[0] = max(lower[0], config.natural_waist_yaw - config.ik_waist_yaw_limit)
    upper[0] = min(upper[0], config.natural_waist_yaw + config.ik_waist_yaw_limit)
    return lower, upper


def _set_joint_positions(data: Any, ids: _IKModelIds, q: np.ndarray) -> None:
    data.qpos[ids.qpos_addresses] = q


def _resolve_ids(
    mujoco: Any,
    model: Any,
    right_arm_joint_names: Sequence[str],
) -> _IKModelIds:
    joint_names = ("waist_yaw_joint", *right_arm_joint_names)
    joint_ids = np.asarray(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names],
        dtype=np.int32,
    )
    if np.any(joint_ids < 0):
        raise RuntimeError("whole-body IK could not resolve every controlled joint")
    return _IKModelIds(
        joint_ids=joint_ids,
        qpos_addresses=np.asarray(
            [model.jnt_qposadr[joint_id] for joint_id in joint_ids],
            dtype=np.int32,
        ),
        dof_addresses=np.asarray(
            [model.jnt_dofadr[joint_id] for joint_id in joint_ids],
            dtype=np.int32,
        ),
        palm_body_id=_body_id(mujoco, model, "rh56_right_base_link"),
        object_body_id=_body_id(mujoco, model, "target_box"),
        elbow_body_id=_body_id(mujoco, model, "right_elbow_link"),
        shoulder_body_id=_body_id(mujoco, model, "right_shoulder_roll_link"),
        torso_body_id=_body_id(mujoco, model, "torso_link"),
        wrist_body_id=_body_id(mujoco, model, "right_wrist_yaw_link"),
    )


def _body_id(mujoco: Any, model: Any, name: str) -> int:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body_id < 0:
        raise RuntimeError(f"whole-body IK could not resolve body {name}")
    return int(body_id)


def _quaternion_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    quaternion = quaternion / np.linalg.norm(quaternion)
    w, x, y, z = quaternion
    return np.asarray(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )
