"""Observation snapshot parsing for RoboDojo / XPolicyLab observations (Zero Magic Floats)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .urdf_spec import pose_from_xyzwxyz

ARMS = ("left", "right")
CAMERA_KEYS = {
    "cam_head": "head",
    "cam_left_wrist": "left_wrist",
    "cam_right_wrist": "right_wrist",
}
CAMERAS = tuple(CAMERA_KEYS.values())
STATUS_KEY = "openrobotharness"


@dataclass
class ArmReading:
    joints: np.ndarray      # 6 arm joint angles (rad)
    flange: np.ndarray      # 4x4 world pose of link6
    gripper: float          # normalized [0, 1] or raw scalar
    grasp_xyz: np.ndarray | None = None
    tip_xyz: np.ndarray | None = None
    jaw_mm: float | None = None

    _DICT_KEYS = ("joints", "flange", "gripper", "grasp_xyz", "tip_xyz", "jaw_mm")

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self._DICT_KEYS}

    def keys(self):
        return self._DICT_KEYS

    def __contains__(self, key: object) -> bool:
        return key in self._DICT_KEYS

    def __getitem__(self, key: str) -> Any:
        if key in self._DICT_KEYS:
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key) if key in self._DICT_KEYS else default


@dataclass
class CameraReading:
    name: str
    K: np.ndarray | None
    extrinsic_isaac: np.ndarray | None  # 4x4 cam-to-world (x right, y up, -z forward)


@dataclass
class Snapshot:
    seq: int
    arms: dict[str, ArmReading]
    images: dict[str, np.ndarray]
    instruction: str
    step: int | None = None
    step_limit: int | None = None
    pictures_behind: int = 1
    info: dict[str, Any] = field(default_factory=dict)
    pictured_arms: dict[str, ArmReading] | None = None
    cam_meta: dict[str, CameraReading] = field(default_factory=dict)
    table_z: float | None = None
    cameras: dict[str, Any] = field(default_factory=dict)

    _DICT_KEYS = (
        "seq",
        "step",
        "step_limit",
        "steps_left",
        "table_z",
        "arms",
        "cameras",
        "images",
        "instruction",
        "info",
    )

    def keys(self):
        return self._DICT_KEYS

    def __contains__(self, key: object) -> bool:
        return key in self._DICT_KEYS

    def __getitem__(self, key: str) -> Any:
        if key in self._DICT_KEYS:
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key) if key in self._DICT_KEYS else default

    @property
    def arms_in_pictures(self) -> dict[str, ArmReading]:
        return self.pictured_arms or self.arms

    @property
    def steps_left(self) -> int | None:
        if self.step is None or self.step_limit is None:
            return None
        return max(0, self.step_limit - self.step)


def _int_or_none(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def parse_obs(obs: dict[str, Any], seq: int, previous: Snapshot | None = None) -> Snapshot:
    state = obs.get("state") or {}
    arms: dict[str, ArmReading] = {}
    for arm in ARMS:
        joints = np.asarray(state.get(f"{arm}_arm_joint_state", [0.0] * 6), dtype=np.float64).reshape(-1)[:6]
        ee = state.get(f"{arm}_ee_pose")
        flange = pose_from_xyzwxyz(ee) if ee is not None and len(ee) >= 7 else np.eye(4, dtype=np.float64)
        grip_raw = state.get(f"{arm}_ee_joint_state", [1.0])
        try:
            g = float(np.asarray(grip_raw, dtype=np.float64).reshape(-1)[0])
        except (TypeError, ValueError, IndexError):
            g = 1.0
        arms[arm] = ArmReading(joints=joints, flange=flange, gripper=g)

    images: dict[str, np.ndarray] = {}
    cam_meta: dict[str, CameraReading] = {}
    vision = obs.get("vision") or {}
    for key, name in CAMERA_KEYS.items():
        vdata = vision.get(key)
        if not isinstance(vdata, dict):
            continue
        color = vdata.get("color")
        if color is not None:
            arr = np.asarray(color)
            if arr.ndim == 3 and arr.shape[2] >= 3:
                images[name] = np.ascontiguousarray(arr[:, :, :3]).astype(np.uint8, copy=False)
        K_raw = vdata.get("intrinsic_matrix")
        E_raw = vdata.get("extrinsic_matrix")
        K = np.asarray(K_raw, dtype=np.float64).reshape(3, 3) if K_raw is not None else None
        E = np.asarray(E_raw, dtype=np.float64).reshape(4, 4) if E_raw is not None else None
        cam_meta[name] = CameraReading(name=name, K=K, extrinsic_isaac=E)

    add_info = obs.get("additional_info") or {}
    info = dict(add_info.get(STATUS_KEY) or {})
    if isinstance(obs.get("extra_info"), dict) and "extra_info" not in info:
        info["extra_info"] = dict(obs["extra_info"])
    instruction = obs.get("instruction") or ""
    if isinstance(instruction, (list, tuple)):
        instruction = instruction[0] if instruction else ""
    raw_behind = info.get("pictures_behind")
    behind = 1 if raw_behind is None else int(raw_behind or 0)
    snap = Snapshot(
        seq=seq,
        arms=arms,
        images=images,
        instruction=str(instruction),
        step=_int_or_none(info.get("step")),
        step_limit=_int_or_none(info.get("step_limit")),
        pictures_behind=behind,
        info=info,
        cam_meta=cam_meta,
    )
    if behind and previous is not None:
        snap.pictured_arms = previous.arms
    return snap
