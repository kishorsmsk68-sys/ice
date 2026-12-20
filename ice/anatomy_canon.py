"""Accurate metric human anatomy proportions & joint pivots (8-head / heroic / anime canons).

Provides exact segment lengths, widths, and world-space rigging pivots for
blocking, rigging, and validating human characters across Three.js, Godot, and Blender.
"""

from __future__ import annotations

from typing import Dict, List, Literal

from pydantic import BaseModel, Field

AnatomyStyle = Literal["realistic", "heroic", "anime"]


class HumanProportions(BaseModel):
    """Metric human proportions in meters (Y-up for Three.js/Godot)."""

    style: AnatomyStyle
    height_m: float = Field(gt=0.5, le=100.0)
    head_count: float
    head_height: float
    neck_height: float
    torso_height: float
    pelvis_height: float
    thigh_length: float
    shin_length: float
    foot_height: float
    shoulder_width: float
    hip_width: float
    upper_arm_length: float
    forearm_length: float
    hand_length: float
    joints: Dict[str, List[float]]


# Canonical head-count ratios (total body height in head heights)
_STYLE_SPECS = {
    "realistic": {
        "head_count": 7.5,
        "shoulder_heads": 2.0,
        "hip_heads": 1.45,
    },
    "heroic": {
        "head_count": 8.0,
        "shoulder_heads": 2.35,
        "hip_heads": 1.50,
    },
    "anime": {
        "head_count": 6.5,
        "shoulder_heads": 1.75,
        "hip_heads": 1.35,
    },
}


def compute_human_proportions(
    height_m: float = 1.75,
    style: AnatomyStyle = "realistic",
) -> HumanProportions:
    """Compute exact anatomical segment dimensions and Y-up joint pivots."""
    spec = _STYLE_SPECS[style]
    h = float(height_m)
    head_h = h / spec["head_count"]

    # Vertical stack summing strictly to height_m:
    # foot + shin + thigh + pelvis + torso + neck + head == h
    foot_h = round(h * 0.045, 4)
    shin_len = round(h * 0.225, 4)
    thigh_len = round(h * 0.245, 4)
    pelvis_h = round(h * 0.065, 4)
    neck_h = round(h * 0.045, 4)
    head_height = round(head_h, 4)
    torso_h = round(h - (foot_h + shin_len + thigh_len + pelvis_h + neck_h + head_height), 4)

    shoulder_w = round(head_h * spec["shoulder_heads"], 4)
    hip_w = round(head_h * spec["hip_heads"], 4)
    upper_arm = round(h * 0.186, 4)
    forearm = round(h * 0.146, 4)
    hand_len = round(h * 0.108, 4)

    ankle_y = foot_h
    knee_y = round(ankle_y + shin_len, 4)
    hip_y = round(knee_y + thigh_len, 4)
    spine_y = round(hip_y + pelvis_h, 4)
    chest_y = round(spine_y + torso_h * 0.65, 4)
    shoulder_y = round(spine_y + torso_h, 4)
    neck_y = shoulder_y
    head_y = round(neck_y + neck_h, 4)

    half_sh = round(shoulder_w * 0.5, 4)
    half_hip = round(hip_w * 0.5, 4)

    joints: Dict[str, List[float]] = {
        "pelvis": [0.0, hip_y, 0.0],
        "spine": [0.0, spine_y, 0.0],
        "chest": [0.0, chest_y, 0.0],
        "neck": [0.0, neck_y, 0.0],
        "head": [0.0, head_y, 0.0],
        "head_top": [0.0, round(head_y + head_height, 4), 0.0],
        "shoulder_l": [half_sh, shoulder_y, 0.0],
        "elbow_l": [half_sh, round(shoulder_y - upper_arm, 4), 0.0],
        "wrist_l": [half_sh, round(shoulder_y - upper_arm - forearm, 4), 0.0],
        "shoulder_r": [-half_sh, shoulder_y, 0.0],
        "elbow_r": [-half_sh, round(shoulder_y - upper_arm, 4), 0.0],
        "wrist_r": [-half_sh, round(shoulder_y - upper_arm - forearm, 4), 0.0],
        "hip_l": [half_hip, hip_y, 0.0],
        "knee_l": [half_hip, knee_y, 0.0],
        "ankle_l": [half_hip, ankle_y, 0.0],
        "hip_r": [-half_hip, hip_y, 0.0],
        "knee_r": [-half_hip, knee_y, 0.0],
        "ankle_r": [-half_hip, ankle_y, 0.0],
    }

    return HumanProportions(
        style=style,
        height_m=h,
        head_count=spec["head_count"],
        head_height=head_height,
        neck_height=neck_h,
        torso_height=torso_h,
        pelvis_height=pelvis_h,
        thigh_length=thigh_len,
        shin_length=shin_len,
        foot_height=foot_h,
        shoulder_width=shoulder_w,
        hip_width=hip_w,
        upper_arm_length=upper_arm,
        forearm_length=forearm,
        hand_length=hand_len,
        joints=joints,
    )
