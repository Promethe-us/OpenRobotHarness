"""Robot state and multi-modal camera snapshot types for RoboColiseum Season II."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

ARMS: tuple[str, str] = ("left", "right")
ARM_INDEX: dict[str, int] = {"left": 0, "right": 1}

CAM_ALIASES: dict[str, str] = {
    "head": "head",
    "head_camera": "head",
    "hand_left": "left_wrist",
    "left_hand": "left_wrist",
    "left_wrist": "left_wrist",
    "hand_right": "right_wrist",
    "right_hand": "right_wrist",
    "right_wrist": "right_wrist",
}

CANON_TO_WIRE_CAM: dict[str, str] = {
    "head": "head",
    "left_wrist": "hand_left",
    "right_wrist": "hand_right",
}


def canon_cam_name(cam: str) -> str:
    """Normalize Season II wire (`head`, `hand_left`, `hand_right`) or canonical camera names."""
    key = str(cam).strip()
    return CAM_ALIASES.get(key, key)


@dataclass
class ArmState:
    joints: np.ndarray
    flange: np.ndarray
    grasp: np.ndarray
    tip: np.ndarray
    grip: float  # normalized openness: 0.0 (closed) .. 1.0 (open)
    raw_effector: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float64))
    finger_tips: dict[str, np.ndarray] = field(default_factory=dict)  # measured pad centers in base_link

    @property
    def xyz(self) -> np.ndarray:
        return self.grasp[:3, 3]

    @property
    def tip_xyz(self) -> np.ndarray:
        return self.tip[:3, 3]


@dataclass
class Snapshot:
    seq: int
    step: int
    dispatch_count: int
    sim_time_s: float
    arms: dict[str, ArmState]
    waist: np.ndarray
    head: np.ndarray
    chassis: np.ndarray
    images: dict[str, np.ndarray]  # RGB uint8, keyed by "head", "left_wrist", "right_wrist"
    depths: dict[str, np.ndarray] = field(default_factory=dict)  # float32 metres
    calibrations: dict[str, dict[str, Any]] = field(default_factory=dict)
    end_pose_bl: dict[str, Any] = field(default_factory=dict)
    task_name: str = ""
    prompt: str = ""
    segments: list[str] = field(default_factory=list)
    timestamps: dict[str, Any] = field(default_factory=dict)
    robot_type: str = ""
    ee_type: str = ""
    runtime: str = "isaac"
    episode_done: bool = False
    steps_left: int | None = None
    history_frames: list[dict[str, np.ndarray]] = field(default_factory=list)
    allow_waist: bool = True
    allow_head: bool = True
    allow_chassis: bool = True
    max_chunk_size: int | None = None
    action_time_scale: float = 1.0
    substep_quintic: bool = False

    @property
    def chassis_delta(self) -> np.ndarray:
        """Backward-compatible alias for chassis odometry delta vector."""
        return self.chassis

    @property
    def arms_in_pictures(self) -> dict[str, Any]:
        """Full joint state dict used for URDF forward kinematics and robot self-masking."""
        return {
            "left": self.arms["left"].joints,
            "right": self.arms["right"].joints,
            "waist": self.waist,
            "head": self.head,
        }

    def image(self, cam: str) -> np.ndarray | None:
        return self.images.get(canon_cam_name(cam))

    def depth(self, cam: str) -> np.ndarray | None:
        return self.depths.get(canon_cam_name(cam))

    def calibration(self, cam: str) -> dict[str, Any] | None:
        cal = self.calibrations.get(canon_cam_name(cam))
        if isinstance(cal, dict) and cal.get("available") is True:
            return cal
        return None
