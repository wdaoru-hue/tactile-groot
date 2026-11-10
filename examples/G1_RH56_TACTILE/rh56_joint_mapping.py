# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Policy-hand to RH56DFTP URDF joint mapping utilities."""

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Literal
import xml.etree.ElementTree as ET

import numpy as np


HandSide = Literal["left", "right"]
NormalizationMode = Literal["zero_to_one", "minus_one_to_one"]

ASSET_ROOT = Path(__file__).resolve().parent / "assets" / "RH56DFTP"
URDF_PATHS: dict[HandSide, Path] = {
    "left": ASSET_ROOT
    / "urdf_left_with_force_sensor"
    / "urdf"
    / "urdf_left_with_force_sensor.urdf",
    "right": ASSET_ROOT
    / "urdf_right_with_force_sensor"
    / "urdf"
    / "urdf_right_with_force_sensor.urdf",
}
PACKAGE_ROOTS = {
    "urdf_left_with_force_sensor": ASSET_ROOT / "urdf_left_with_force_sensor",
    "urdf_right_with_force_sensor": ASSET_ROOT / "urdf_right_with_force_sensor",
}

TACTILE_SENSOR_LINK_NAMES = (
    "thumb_force_sensor_1",
    "thumb_force_sensor_2",
    "thumb_force_sensor_3",
    "thumb_force_sensor_4",
    "index_force_sensor_1",
    "index_force_sensor_2",
    "index_force_sensor_3",
    "middle_force_sensor_1",
    "middle_force_sensor_2",
    "middle_force_sensor_3",
    "ring_force_sensor_1",
    "ring_force_sensor_2",
    "ring_force_sensor_3",
    "little_force_sensor_1",
    "little_force_sensor_2",
    "little_force_sensor_3",
)
STRUCTURAL_CONTACT_CHANNELS = {
    "thumb_1": 0,
    "thumb_2": 1,
    "thumb_3": 2,
    "thumb_4": 3,
    "index_1": 4,
    "index_2": 6,
    "middle_1": 7,
    "middle_2": 9,
    "ring_1": 10,
    "ring_2": 12,
    "little_1": 13,
    "little_2": 15,
}

POLICY_HAND_JOINT_NAMES = (
    "thumb_spread",
    "thumb_flex",
    "index_flex",
    "middle_flex",
    "ring_flex",
    "little_flex",
)

GROUP_TEMPLATES = {
    "thumb_spread": ("{side}_thumb_1_joint",),
    "thumb_flex": (
        "{side}_thumb_2_joint",
        "{side}_thumb_3_joint",
        "{side}_thumb_4_joint",
    ),
    "index_flex": ("{side}_index_1_joint", "{side}_index_2_joint"),
    "middle_flex": ("{side}_middle_1_joint", "{side}_middle_2_joint"),
    "ring_flex": ("{side}_ring_1_joint", "{side}_ring_2_joint"),
    "little_flex": ("{side}_little_1_joint", "{side}_little_2_joint"),
}


def resolve_urdf_package_paths(
    urdf_path: str | Path,
    *,
    package_roots: dict[str, Path] | None = None,
    output_dir: str | Path | None = None,
) -> Path:
    """Write a URDF copy with package mesh references resolved to local paths."""
    urdf_path = Path(urdf_path)
    package_roots = package_roots or PACKAGE_ROOTS
    output_dir = Path(output_dir or Path(tempfile.gettempdir()) / "tactile_groot_rh56_urdf")
    output_dir.mkdir(parents=True, exist_ok=True)

    text = urdf_path.read_text(encoding="utf-8")
    for package, root in package_roots.items():
        text = text.replace(f"package://{package}/", root.resolve().as_posix() + "/")

    output = output_dir / f"{urdf_path.stem}_resolved.urdf"
    output.write_text(text, encoding="utf-8")
    return output


@dataclass(frozen=True)
class Rh56JointLimit:
    name: str
    lower: float
    upper: float
    effort: float | None = None
    velocity: float | None = None

    def interpolate(self, closure: np.ndarray) -> np.ndarray:
        return self.lower + closure * (self.upper - self.lower)

    def normalize(self, position: np.ndarray) -> np.ndarray:
        span = self.upper - self.lower
        if span <= 0:
            return np.zeros_like(position, dtype=np.float32)
        return (position - self.lower) / span


def parse_rh56_revolute_joint_limits(urdf_path: str | Path) -> dict[str, Rh56JointLimit]:
    """Parse revolute joint limits from an RH56DFTP URDF file."""
    root = ET.parse(urdf_path).getroot()
    limits: dict[str, Rh56JointLimit] = {}
    for joint in root.findall("joint"):
        if joint.attrib.get("type") != "revolute":
            continue
        limit = joint.find("limit")
        if limit is None:
            raise ValueError(f"Revolute joint {joint.attrib['name']} is missing a limit tag")
        name = joint.attrib["name"]
        limits[name] = Rh56JointLimit(
            name=name,
            lower=float(limit.attrib["lower"]),
            upper=float(limit.attrib["upper"]),
            effort=float(limit.attrib["effort"]) if "effort" in limit.attrib else None,
            velocity=float(limit.attrib["velocity"]) if "velocity" in limit.attrib else None,
        )
    return limits


def parse_rh56_mimic_joints(
    urdf_path: str | Path,
) -> dict[str, tuple[str, float, float]]:
    """Return child-to-parent mimic relationships in URDF declaration order."""
    root = ET.parse(urdf_path).getroot()
    relationships = {}
    for joint in root.findall("joint"):
        mimic = joint.find("mimic")
        if mimic is None:
            continue
        relationships[joint.attrib["name"]] = (
            mimic.attrib["joint"],
            float(mimic.attrib.get("multiplier", 1.0)),
            float(mimic.attrib.get("offset", 0.0)),
        )
    return relationships


class Rh56PolicyToUrdfMapper:
    """Map a 6D policy hand action to the 12 revolute joints in an RH56DFTP URDF.

    Default normalization uses the project convention established by the current
    dry-run stack: 0 means open/lower-limit, 1 means fully closed/upper-limit,
    and negative values are clipped to open. Use ``minus_one_to_one`` if a later
    policy emits -1=open and +1=closed normalized commands.
    """

    def __init__(
        self,
        side: HandSide,
        *,
        urdf_path: str | Path | None = None,
        normalization: NormalizationMode = "zero_to_one",
        close_sign: float = 1.0,
        respect_mimic: bool = False,
    ):
        self.side = side
        self.urdf_path = Path(urdf_path) if urdf_path is not None else URDF_PATHS[side]
        self.normalization = normalization
        self.close_sign = float(close_sign)
        self.respect_mimic = respect_mimic
        self.joint_limits = parse_rh56_revolute_joint_limits(self.urdf_path)
        self.mimic_joints = parse_rh56_mimic_joints(self.urdf_path)
        self.groups = {
            name: tuple(template.format(side=side) for template in GROUP_TEMPLATES[name])
            for name in POLICY_HAND_JOINT_NAMES
        }
        self.joint_names = tuple(
            joint_name for group in self.groups.values() for joint_name in group
        )
        self._validate_mapping()

    def policy_to_urdf_array(self, hand_action: np.ndarray) -> np.ndarray:
        """Return URDF joint positions with shape ``hand_action.shape[:-1] + (12,)``."""
        hand_action = np.asarray(hand_action, dtype=np.float32)
        if hand_action.shape[-1] != len(POLICY_HAND_JOINT_NAMES):
            raise ValueError(
                f"Expected policy hand action last dim {len(POLICY_HAND_JOINT_NAMES)}, "
                f"got {hand_action.shape}"
            )
        closure = self._policy_to_closure(hand_action)
        outputs = []
        for policy_index, policy_name in enumerate(POLICY_HAND_JOINT_NAMES):
            policy_closure = closure[..., policy_index]
            for joint_name in self.groups[policy_name]:
                limit = self.joint_limits[joint_name]
                outputs.append(limit.interpolate(policy_closure))
        positions = np.stack(outputs, axis=-1)
        if self.respect_mimic:
            indices = {name: index for index, name in enumerate(self.joint_names)}
            for child, (parent, multiplier, offset) in self.mimic_joints.items():
                target = positions[..., indices[parent]] * multiplier + offset
                limit = self.joint_limits[child]
                positions[..., indices[child]] = np.clip(target, limit.lower, limit.upper)
        return positions.astype(np.float32, copy=False)

    def policy_to_urdf_dict(self, hand_action: np.ndarray) -> dict[str, np.ndarray]:
        positions = self.policy_to_urdf_array(hand_action)
        return {
            joint_name: positions[..., index].copy()
            for index, joint_name in enumerate(self.joint_names)
        }

    def urdf_to_policy_array(
        self,
        joint_positions: dict[str, float | np.ndarray] | np.ndarray,
    ) -> np.ndarray:
        """Approximate inverse mapping by averaging each coupled joint group."""
        if isinstance(joint_positions, dict):
            normalized_groups = []
            for policy_name in POLICY_HAND_JOINT_NAMES:
                values = []
                for joint_name in self.groups[policy_name]:
                    if self.respect_mimic and joint_name in self.mimic_joints:
                        continue
                    value = np.asarray(joint_positions[joint_name], dtype=np.float32)
                    values.append(self.joint_limits[joint_name].normalize(value))
                normalized_groups.append(np.mean(np.stack(values, axis=-1), axis=-1))
            closure = np.stack(normalized_groups, axis=-1)
        else:
            joint_positions = np.asarray(joint_positions, dtype=np.float32)
            if joint_positions.shape[-1] != len(self.joint_names):
                raise ValueError(
                    f"Expected URDF joint array last dim {len(self.joint_names)}, "
                    f"got {joint_positions.shape}"
                )
            normalized_groups = []
            offset = 0
            for policy_name in POLICY_HAND_JOINT_NAMES:
                values = []
                for joint_name in self.groups[policy_name]:
                    value = joint_positions[..., offset]
                    if not self.respect_mimic or joint_name not in self.mimic_joints:
                        values.append(self.joint_limits[joint_name].normalize(value))
                    offset += 1
                normalized_groups.append(np.mean(np.stack(values, axis=-1), axis=-1))
            closure = np.stack(normalized_groups, axis=-1)

        closure = np.clip(closure, 0.0, 1.0)
        if self.normalization == "zero_to_one":
            return (closure / self.close_sign).astype(np.float32, copy=False)
        if self.normalization == "minus_one_to_one":
            return ((2.0 * closure - 1.0) / self.close_sign).astype(np.float32, copy=False)
        raise ValueError(f"Unsupported normalization mode: {self.normalization}")

    def urdf_velocity_to_policy_array(self, joint_velocities: np.ndarray) -> np.ndarray:
        """Map 12 physical joint velocities to the six policy-space velocities."""
        joint_velocities = np.asarray(joint_velocities, dtype=np.float32)
        if joint_velocities.shape[-1] != len(self.joint_names):
            raise ValueError(
                f"Expected URDF joint velocity last dim {len(self.joint_names)}, "
                f"got {joint_velocities.shape}"
            )

        normalized_groups = []
        offset = 0
        for policy_name in POLICY_HAND_JOINT_NAMES:
            values = []
            for joint_name in self.groups[policy_name]:
                velocity = joint_velocities[..., offset]
                if not self.respect_mimic or joint_name not in self.mimic_joints:
                    limit = self.joint_limits[joint_name]
                    values.append(velocity / (limit.upper - limit.lower))
                offset += 1
            normalized_groups.append(np.mean(np.stack(values, axis=-1), axis=-1))
        normalized_velocity = np.stack(normalized_groups, axis=-1)

        if self.normalization == "zero_to_one":
            scale = 1.0 / self.close_sign
        elif self.normalization == "minus_one_to_one":
            scale = 2.0 / self.close_sign
        else:
            raise ValueError(f"Unsupported normalization mode: {self.normalization}")
        return (scale * normalized_velocity).astype(np.float32, copy=False)

    def mapping_table(self) -> list[dict[str, object]]:
        rows = []
        for policy_index, policy_name in enumerate(POLICY_HAND_JOINT_NAMES):
            for joint_name in self.groups[policy_name]:
                limit = self.joint_limits[joint_name]
                rows.append(
                    {
                        "policy_index": policy_index,
                        "policy_name": policy_name,
                        "urdf_joint": joint_name,
                        "lower": limit.lower,
                        "upper": limit.upper,
                        "effort": limit.effort,
                        "velocity": limit.velocity,
                    }
                )
        return rows

    def _policy_to_closure(self, hand_action: np.ndarray) -> np.ndarray:
        signed = self.close_sign * hand_action
        if self.normalization == "zero_to_one":
            closure = signed
        elif self.normalization == "minus_one_to_one":
            closure = 0.5 * (signed + 1.0)
        else:
            raise ValueError(f"Unsupported normalization mode: {self.normalization}")
        return np.clip(closure, 0.0, 1.0)

    def _validate_mapping(self) -> None:
        missing = [
            joint_name for joint_name in self.joint_names if joint_name not in self.joint_limits
        ]
        if missing:
            raise KeyError(f"URDF is missing mapped joints: {missing}")
        if len(self.joint_names) != 12:
            raise ValueError(f"Expected 12 mapped URDF joints, got {len(self.joint_names)}")
        invalid_mimics = [
            (child, parent)
            for child, (parent, _, _) in self.mimic_joints.items()
            if child not in self.joint_names or parent not in self.joint_names
        ]
        if invalid_mimics:
            raise KeyError(f"URDF mimic joints are outside the policy mapping: {invalid_mimics}")
