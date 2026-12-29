"""Pinocchio kinematics, calibrated camera projection, self-masking, and gripper mapping for Season II."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .state import ARMS, ArmState, Snapshot, canon_cam_name

MIN_DEPTH_M = 0.05
MAX_DEPTH_M = 4.50
IK_MAX_ITERS = 200
IK_DAMPING = 1e-3
IK_POS_WEIGHT = 4.0
IK_ROT_WEIGHT = 0.5
IK_POS_TOL_M = 1.5e-3
IK_ROT_TOL_RAD = 1.5e-2
IK_NULLSPACE_GAIN = 0.08


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "third_party/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark").is_dir():
            return p
    raise FileNotFoundError(f"Cannot locate repo root containing third_party/genie_sim from {here}")


REPO_ROOT = _find_repo_root()
SIM_PKG = REPO_ROOT / "third_party/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark"
ROBOT_CFG_DIR = SIM_PKG / "app/robot_cfg"


def _load_robot_configs_ast() -> dict[str, dict[str, Any]]:
    """AST-isolated loader for genie_sim ROBOT_CONFIGS (avoids importing Isaac/ROS runtime)."""
    utils_dir = SIM_PKG / "utils"
    ns: dict[str, Any] = {}
    for fname in ("infer_post_process.py", "name_utils.py"):
        tree = ast.parse((utils_dir / fname).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("geniesim_benchmark"):
                continue
            mod = ast.Module(body=[node], type_ignores=[])
            exec(compile(mod, str(utils_dir / fname), "exec"), ns)
    return ns["ROBOT_CONFIGS"]


ROBOT_CONFIGS: dict[str, dict[str, Any]] = _load_robot_configs_ast()

WUJI_OPEN_20 = np.array(
    [0.068, 0.0, 0.0, 0.0] + [0.0] * 16,
    dtype=np.float64,
)
WUJI_POWER_20 = np.array(
    [
        1.10, 0.50, 0.85, 0.85,
        1.25, 0.00, 1.15, 0.95,
        1.25, 0.00, 1.15, 0.95,
        1.25, 0.00, 1.15, 0.95,
        1.25, 0.00, 1.15, 0.95,
    ],
    dtype=np.float64,
)
WUJI_PINCH_20 = np.array(
    [
        1.05, 0.45, 0.65, 0.55,
        1.05, 0.00, 0.95, 0.70,
        0.95, 0.00, 0.90, 0.65,
        1.20, 0.00, 1.10, 0.90,
        1.20, 0.00, 1.10, 0.90,
    ],
    dtype=np.float64,
)
WUJI_PINCH_READY_20 = np.array(
    [
        0.25, 0.50, 0.10, 0.05,
        0.18, 0.00, 0.15, 0.10,
        1.20, 0.00, 1.10, 0.90,
        1.20, 0.00, 1.10, 0.90,
        1.20, 0.00, 1.10, 0.90,
    ],
    dtype=np.float64,
)
WUJI_TRIPOD_20 = np.array(
    [
        1.00, 0.48, 0.60, 0.55,
        0.95, -0.05, 0.85, 0.65,
        0.95, 0.05, 0.85, 0.65,
        1.25, 0.00, 1.15, 0.95,
        1.25, 0.00, 1.15, 0.95,
    ],
    dtype=np.float64,
)
WUJI_SCOOP_20 = np.array(
    [
        0.25, 0.15, 0.10, 0.10,
        0.55, 0.00, 0.45, 0.35,
        0.55, 0.00, 0.45, 0.35,
        0.55, 0.00, 0.45, 0.35,
        0.55, 0.00, 0.45, 0.35,
    ],
    dtype=np.float64,
)
WUJI_OPPOSE_READY_20 = np.array(
    [
        0.22, 0.55, 0.00, 0.00,
        0.10, -0.18, 0.05, 0.05,
        0.10, 0.18, 0.05, 0.05,
        1.30, 0.00, 1.25, 1.05,
        1.30, 0.00, 1.25, 1.05,
    ],
    dtype=np.float64,
)
WUJI_OPPOSE_CLOSE_20 = np.array(
    [
        1.35, 0.78, 1.05, 0.90,
        1.35, 0.06, 1.15, 0.95,
        1.35, -0.06, 1.15, 0.95,
        1.35, 0.00, 1.30, 1.10,
        1.35, 0.00, 1.30, 1.10,
    ],
    dtype=np.float64,
)
WUJI_OPPOSE_WIDE_20 = np.array(
    [
        0.068, 0.45, 0.00, 0.00,
        0.00, -0.15, 0.00, 0.00,
        0.00, 0.15, 0.00, 0.00,
        1.30, 0.00, 1.25, 1.05,
        1.30, 0.00, 1.25, 1.05,
    ],
    dtype=np.float64,
)
_WUJI_FINGER_ABD_IDX: tuple[int, ...] = (5, 9, 13, 17)
WUJI_FINGER_SLICES: dict[str, slice] = {
    "thumb": slice(0, 4),
    "index": slice(4, 8),
    "middle": slice(8, 12),
    "ring": slice(12, 16),
    "pinky": slice(16, 20),
}
WUJI_OPEN_CURL_VALS: dict[str, tuple[float, float, float, float]] = {
    "thumb": (0.068, 0.0, 0.0, 0.0),
    "index": (0.0, 0.0, 0.0, 0.0),
    "middle": (0.0, 0.0, 0.0, 0.0),
    "ring": (0.0, 0.0, 0.0, 0.0),
    "pinky": (0.0, 0.0, 0.0, 0.0),
}
WUJI_CLOSED_CURL_VALS: dict[str, tuple[float, float, float, float]] = {
    "thumb": (1.15, 0.55, 0.90, 0.90),
    "index": (1.30, 0.0, 1.20, 1.00),
    "middle": (1.30, 0.0, 1.20, 1.00),
    "ring": (1.30, 0.0, 1.20, 1.00),
    "pinky": (1.30, 0.0, 1.20, 1.00),
}


@dataclass(frozen=True)
class EmbodimentSpec:
    robot_config: str
    robot_type: str
    ee_type: str
    arm_dof: int
    eff_dim: int
    waist_dim: int
    head_dim: int
    chassis_dim: int
    is_dex_hand: bool
    flange_links: tuple[str, str]
    ee_links: tuple[str, str]
    grasp_offset_xyz: tuple[float, float, float]
    tip_offset_xyz: tuple[float, float, float]
    finger_base_x: float
    jaw_max_m: float
    u_fwd: tuple[float, float, float]
    u_jaw: tuple[float, float, float]
    wire_open: float
    wire_closed: float
    default_table_z: float
    preferred_pitches_deg: tuple[float, ...] = (75.0, 90.0, 60.0, 45.0, 30.0)
    symmetric_jaw: bool = True
    movable_arms: tuple[str, ...] = ("left", "right")


EMBODIMENT_SPECS: dict[str, EmbodimentSpec] = {
    "G2_crsB_90d": EmbodimentSpec(
        robot_config="G2_crsB_90d",
        robot_type="g2a_sim",
        ee_type="zhiyuan_gripper_ctek90d",
        arm_dof=7,
        eff_dim=1,
        waist_dim=5,
        head_dim=3,
        chassis_dim=0,
        is_dex_hand=False,
        flange_links=("arm_l_end_link", "arm_r_end_link"),
        ee_links=("gripper_l_center_link", "gripper_r_center_link"),
        grasp_offset_xyz=(0.0, 0.0, 0.185),
        tip_offset_xyz=(0.0, 0.0, 0.200),
        finger_base_x=0.140,
        jaw_max_m=0.090,
        u_fwd=(0.0, 0.0, 1.0),
        u_jaw=(0.0, 1.0, 0.0),
        wire_open=0.0,
        wire_closed=-0.90,
        default_table_z=0.75,
        preferred_pitches_deg=(60.0, 75.0, 45.0, 90.0, 30.0),
        symmetric_jaw=True,
    ),
    "G2_crsB_90d_wbc": EmbodimentSpec(
        robot_config="G2_crsB_90d_wbc",
        robot_type="g2a_sim",
        ee_type="zhiyuan_gripper_ctek90d",
        arm_dof=7,
        eff_dim=1,
        waist_dim=5,
        head_dim=3,
        chassis_dim=3,
        is_dex_hand=False,
        flange_links=("arm_l_end_link", "arm_r_end_link"),
        ee_links=("gripper_l_center_link", "gripper_r_center_link"),
        grasp_offset_xyz=(0.0, 0.0, 0.185),
        tip_offset_xyz=(0.0, 0.0, 0.200),
        finger_base_x=0.140,
        jaw_max_m=0.090,
        u_fwd=(0.0, 0.0, 1.0),
        u_jaw=(0.0, 1.0, 0.0),
        wire_open=0.0,
        wire_closed=-0.90,
        default_table_z=0.75,
        preferred_pitches_deg=(60.0, 75.0, 45.0, 90.0, 30.0),
        symmetric_jaw=True,
    ),
    "G1_omnipicker": EmbodimentSpec(
        robot_config="G1_omnipicker",
        robot_type="a2d_sim",
        ee_type="zhiyuan_gripper_omnipicker",
        arm_dof=7,
        eff_dim=1,
        waist_dim=2,
        head_dim=2,
        chassis_dim=0,
        is_dex_hand=False,
        flange_links=("arm_l_end_link", "arm_r_end_link"),
        ee_links=("gripper_l_center_link", "gripper_r_center_link"),
        grasp_offset_xyz=(0.0, 0.0, 0.1431),
        tip_offset_xyz=(0.0, 0.0, 0.158),
        finger_base_x=0.095,
        jaw_max_m=0.140,
        u_fwd=(0.0, 0.0, 1.0),
        u_jaw=(1.0, 0.0, 0.0),
        wire_open=-0.785,
        wire_closed=0.0,
        default_table_z=0.75,
        preferred_pitches_deg=(35.0, 45.0, 25.0, 60.0, 15.0, 75.0),
        symmetric_jaw=True,
    ),
    "G2_omnipicker": EmbodimentSpec(
        robot_config="G2_omnipicker",
        robot_type="g2a_sim",
        ee_type="zhiyuan_gripper_omnipicker",
        arm_dof=7,
        eff_dim=1,
        waist_dim=5,
        head_dim=3,
        chassis_dim=0,
        is_dex_hand=False,
        flange_links=("arm_l_end_link", "arm_r_end_link"),
        ee_links=("gripper_l_center_link", "gripper_r_center_link"),
        grasp_offset_xyz=(0.0, 0.0, 0.1484),
        tip_offset_xyz=(0.0, 0.0, 0.163),
        finger_base_x=0.100,
        jaw_max_m=0.140,
        u_fwd=(0.0, 0.0, 1.0),
        u_jaw=(1.0, 0.0, 0.0),
        wire_open=-0.785,
        wire_closed=0.0,
        default_table_z=0.75,
        preferred_pitches_deg=(45.0, 35.0, 60.0, 25.0, 75.0),
    ),
    "arx": EmbodimentSpec(
        robot_config="arx",
        robot_type="arx_sim",
        ee_type="arx_gripper",
        arm_dof=6,
        eff_dim=1,
        waist_dim=0,
        head_dim=0,
        chassis_dim=0,
        is_dex_hand=False,
        flange_links=("arm_l_end_link", "arm_r_end_link"),
        ee_links=("gripper_l_center", "gripper_r_center"),
        grasp_offset_xyz=(0.15, 0.0, 0.0),
        tip_offset_xyz=(0.165, 0.0, 0.0),
        finger_base_x=0.084,
        jaw_max_m=0.088,
        u_fwd=(1.0, 0.0, 0.0),
        u_jaw=(0.0, 1.0, 0.0),
        wire_open=-3.5,
        wire_closed=0.0,
        default_table_z=0.0,
    ),
    "agilex": EmbodimentSpec(
        robot_config="agilex",
        robot_type="agilex_sim",
        ee_type="agilex_gripper",
        arm_dof=6,
        eff_dim=1,
        waist_dim=0,
        head_dim=0,
        chassis_dim=0,
        is_dex_hand=False,
        flange_links=("arm_fl_end_link", "arm_fr_end_link"),
        ee_links=("gripper_l_center_link", "gripper_r_center_link"),
        grasp_offset_xyz=(0.0, 0.0, 0.14),
        tip_offset_xyz=(0.0, 0.0, 0.155),
        finger_base_x=0.100,
        jaw_max_m=0.080,
        u_fwd=(0.0, 0.0, 1.0),
        u_jaw=(1.0, 0.0, 0.0),
        wire_open=-3.5,
        wire_closed=0.0,
        default_table_z=0.75,
        preferred_pitches_deg=(60.0, 45.0, 75.0, 35.0, 30.0, 90.0),
    ),
    "G2_crsB_wuji": EmbodimentSpec(
        robot_config="G2_crsB_wuji",
        robot_type="g2a_sim",
        ee_type="wuji",
        arm_dof=7,
        eff_dim=20,
        waist_dim=5,
        head_dim=3,
        chassis_dim=0,
        is_dex_hand=True,
        flange_links=("arm_l_end_link", "arm_r_end_link"),
        ee_links=("hand_l_index_link4", "hand_r_index_link4"),
        grasp_offset_xyz=(0.02, 0.0, 0.14),
        tip_offset_xyz=(0.04, 0.0, 0.20),
        finger_base_x=0.090,
        jaw_max_m=0.090,
        u_fwd=(0.0, 0.0, 1.0),
        u_jaw=(1.0, 0.0, 0.0),
        wire_open=0.068,
        wire_closed=1.15,
        default_table_z=0.75,
        preferred_pitches_deg=(75.0, 60.0, 90.0, 45.0, 30.0),
        symmetric_jaw=False,
    ),
}


def _mirror_wuji_abduction_for_arm(arm: str, q20: np.ndarray) -> np.ndarray:
    """Mirror finger abduction signs (joint2 for index/middle/ring/pinky) for the left Wuji hand."""
    out = np.asarray(q20, dtype=np.float64).reshape(20).copy()
    if str(arm).strip().lower() == "left":
        out[list(_WUJI_FINGER_ABD_IDX)] *= -1.0
    return out


def infer_robot_config(
    *,
    robot_type: str = "",
    ee_type: str = "",
    arm_len: int = 0,
    waist_len: int = 0,
    grip_len: int = 0,
    chassis_len: int = 0,
) -> str:
    """Infer Season II robot_config key strictly from observation protocol metadata."""
    _ = waist_len
    rt = str(robot_type).strip()
    ee = str(ee_type).strip()
    has_chassis = int(chassis_len) > 0

    if rt == "agilex_sim":
        return "agilex"
    if rt == "arx_sim":
        return "arx"
    if rt == "a2d_sim":
        return "G1_omnipicker"
    if rt == "g2a_sim":
        if ee == "wuji" or grip_len >= 40:
            return "G2_crsB_wuji"
        if "omnipicker" in ee:
            return "G2_omnipicker"
        return "G2_crsB_90d_wbc" if has_chassis else "G2_crsB_90d"
    if arm_len == 12:
        return "agilex"
    if grip_len >= 40:
        return "G2_crsB_wuji"
    return "G2_crsB_90d_wbc" if has_chassis else "G2_crsB_90d"


def _build_optical_mount(
    pos: Sequence[float],
    forward: Sequence[float],
    up: Sequence[float],
) -> np.ndarray:
    """Build 4x4 link->optical transform (+x right, +y down, +z forward)."""
    fwd = np.asarray(forward, dtype=np.float64).reshape(3)
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-12)
    up_v = np.asarray(up, dtype=np.float64).reshape(3)
    up_v = up_v - float(np.dot(up_v, fwd)) * fwd
    up_v = up_v / max(float(np.linalg.norm(up_v)), 1e-12)
    right = np.cross(fwd, up_v)
    right = right / max(float(np.linalg.norm(right)), 1e-12)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.column_stack([right, -up_v, fwd])
    T[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return T


def _pose_mat(pos: Sequence[float], R3: Sequence[Sequence[float]]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R3, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(pos, dtype=np.float64).reshape(3)
    return T


_G2_WUJI_HEAD_T = _build_optical_mount(
    [0.10237, 0.02375, 0.10256],
    [0.9102939146473407, 0.009608399548178215, -0.41385102103793714],
    [0.413916670380296, -0.006243205597576296, 0.9102933660997188],
)
_G2_WUJI_LEFT_T = _build_optical_mount(
    [0.04591868482678052, 0.02199999934282286, -0.004108434975343633],
    [0.13917310096006524, -0.12068331933261858, 0.9828867607227298],
    [0.480091486348674, -0.8598776002890614, -0.1735588581912388],
)
_G2_WUJI_RIGHT_T = _build_optical_mount(
    [0.04733658977677768, -0.021999354329208146, -0.0042763585815623895],
    [0.11827579046293916, 0.21424698664234538, 0.9695921519236388],
    [0.4686038968927356, 0.8488340997575392, -0.24472649816836423],
)
_G2_90D_HEAD_T = _pose_mat(
    [0.10237, 0.02375, 0.10256],
    [[0.006163, -0.413917, 0.910294], [-0.999934, 0.006243, 0.009608], [-0.009660, -0.910293, -0.413851]],
)
_G2_OMNI_HEAD_T = _pose_mat(
    [0.106447, 0.02375, 0.095222],
    [[0.006162, -0.413917, 0.910294], [-0.999934, 0.006241, 0.009607], [-0.009658, -0.910293, -0.413851]],
)
_G2_OMNI_LEFT_T = _pose_mat(
    [-0.089797, -0.001159, 0.060707],
    [[0.0, 0.737277, 0.67559], [-1.0, 0.0, 0.0], [0.0, -0.67559, 0.737277]],
)
_G2_OMNI_RIGHT_T = _pose_mat(
    [0.089800, 0.001160, 0.060707],
    [[0.0, -0.737277, -0.67559], [1.0, 0.0, 0.0], [0.0, -0.67559, 0.737277]],
)
_G2_90D_LEFT_T = _pose_mat(
    [0.072951, 0.000483, 0.097058],
    [[0.0, -0.866026, -0.5], [1.0, 0.0, 0.0], [0.0, -0.5, 0.866026]],
)
_G2_90D_RIGHT_T = _pose_mat(
    [0.072951, 0.000483, 0.097058],
    [[0.0, -0.866025, -0.5], [1.0, 0.0, 0.0], [0.0, -0.5, 0.866025]],
)
_G1_OMNI_HEAD_T = _pose_mat(
    [0.085799, -0.04119, 0.0],
    [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
)
_G1_OMNI_LEFT_T = _pose_mat(
    [-0.009, -0.075935, 0.0205],
    [[0.999848, 0.017452, 0.0], [-0.016064, 0.920365, 0.390731], [0.006819, -0.390672, 0.920505]],
)
_G1_OMNI_RIGHT_T = _pose_mat(
    [-0.009, -0.075930, 0.0210],
    [[0.999848, 0.017452, 0.0], [-0.016065, 0.920365, 0.390732], [0.006819, -0.390672, 0.920505]],
)
_ARX_HEAD_T = _pose_mat(
    [0.1, 0.0, 0.6],
    [[0.0, -0.891007, 0.453991], [-1.0, 0.0, 0.0], [0.0, -0.453991, -0.891007]],
)
_ARX_WRIST_T = _pose_mat(
    [0.072886, 0.0, 0.071624],
    [[0.0, -0.601815, 0.798635], [-1.0, 0.0, 0.0], [0.0, -0.798635, -0.601815]],
)
_AGILEX_HEAD_T = _pose_mat(
    [0.238173, 0.0, 1.2],
    [[0.0, -0.798636, 0.601815], [-1.0, 0.0, 0.0], [0.0, -0.601815, -0.798636]],
)
_AGILEX_WRIST_T = _pose_mat(
    [-0.000583, 0.070478, 0.036524],
    [[-1.0, 0.0, 0.0], [0.0, -0.939692, -0.342021], [0.0, -0.342021, 0.939692]],
)

FALLBACK_CAMERA_MOUNTS: dict[tuple[str, str], dict[str, Any]] = {
    ("G2_crsB_wuji", "head"): {
        "link": "head_link3",
        "T_link_opt": _G2_WUJI_HEAD_T,
        "width": 640,
        "height": 400,
        "fx": 306.69110107421875,
        "fy": 306.5507507324219,
        "cx": 319.90093994140625,
        "cy": 201.29141235351562,
        "distortion_model": "pinhole",
        "mujoco_isaac_dist_coeffs": [-0.031128238886594772, 0.03271407261490822, 0.0002466687001287937, 3.2653999824105995e-06, -0.011283845640718937],
    },
    ("G2_crsB_wuji", "left_wrist"): {
        "link": "hand_l_base_link",
        "T_link_opt": _G2_WUJI_LEFT_T,
        "width": 960,
        "height": 768,
        "fx": 363.1182861328125,
        "fy": 363.16827392578125,
        "cx": 482.89935302734375,
        "cy": 372.7657470703125,
        "distortion_model": "fisheye",
        "dist_coeffs": [-0.002479762304574251, -6.387999746948481e-07, -0.0013551259180530906, 0.00023899998632259667],
        "mujoco_pinhole": {
            "width": 1280,
            "height": 1056,
            "fx": 486.1373291015625,
            "fy": 485.9415283203125,
            "cx": 614.3196411132812,
            "cy": 529.999755859375,
            "distortion_model": "pinhole",
            "mujoco_isaac_dist_coeffs": [-0.04644061625003815, -0.011465538293123245, 0.00033718859776854515, -0.00019672630878631026, 0.002211029641330242],
        },
    },
    ("G2_crsB_wuji", "right_wrist"): {
        "link": "hand_r_base_link",
        "T_link_opt": _G2_WUJI_RIGHT_T,
        "width": 960,
        "height": 768,
        "fx": 363.1182861328125,
        "fy": 363.16827392578125,
        "cx": 482.89935302734375,
        "cy": 372.7657470703125,
        "distortion_model": "fisheye",
        "dist_coeffs": [-0.002479762304574251, -6.387999746948481e-07, -0.0013551259180530906, 0.00023899998632259667],
        "mujoco_pinhole": {
            "width": 1280,
            "height": 1056,
            "fx": 465.1793212890625,
            "fy": 465.01617431640625,
            "cx": 630.6480102539062,
            "cy": 527.8828125,
            "distortion_model": "pinhole",
            "mujoco_isaac_dist_coeffs": [-0.036002930253744125, -0.014382577501237392, -0.00022836736752651632, -0.00030626903753727674, 0.0026454415637999773],
        },
    },
    ("G2_omnipicker", "head"): {
        "link": "head_link3",
        "T_link_opt": _G2_OMNI_HEAD_T,
        "width": 640,
        "height": 400,
        "fx": 317.04312011949685,
        "fy": 317.0431201194969,
        "cx": 320.0,
        "cy": 200.0,
        "distortion_model": "pinhole",
    },
    ("G2_omnipicker", "left_wrist"): {
        "link": "gripper_l_base_link",
        "T_link_opt": _G2_OMNI_LEFT_T,
        "width": 640,
        "height": 528,
        "fx": 328.4991733710964,
        "fy": 328.4991733710964,
        "cx": 320.0,
        "cy": 264.0,
        "distortion_model": "pinhole",
    },
    ("G2_omnipicker", "right_wrist"): {
        "link": "gripper_r_base_link",
        "T_link_opt": _G2_OMNI_RIGHT_T,
        "width": 640,
        "height": 528,
        "fx": 328.4991733710964,
        "fy": 328.4991733710964,
        "cx": 320.0,
        "cy": 264.0,
        "distortion_model": "pinhole",
    },
    ("G2_crsB_90d", "head"): {
        "link": "head_link3",
        "T_link_opt": _G2_90D_HEAD_T,
        "width": 640,
        "height": 400,
        "fx": 317.04312011949685,
        "fy": 317.0431201194969,
        "cx": 320.0,
        "cy": 200.0,
        "distortion_model": "pinhole",
    },
    ("G2_crsB_90d", "left_wrist"): {
        "link": "arm_l_end_link",
        "T_link_opt": _G2_90D_LEFT_T,
        "width": 1280,
        "height": 1056,
        "fx": 656.9983467421928,
        "fy": 656.9983467421928,
        "cx": 640.0,
        "cy": 528.0,
        "distortion_model": "pinhole",
    },
    ("G2_crsB_90d", "right_wrist"): {
        "link": "arm_r_end_link",
        "T_link_opt": _G2_90D_RIGHT_T,
        "width": 1280,
        "height": 1056,
        "fx": 656.9983467421928,
        "fy": 656.9983467421928,
        "cx": 640.0,
        "cy": 528.0,
        "distortion_model": "pinhole",
    },
    ("G2_crsB_90d_wbc", "head"): {
        "link": "head_link3",
        "T_link_opt": _G2_90D_HEAD_T,
        "width": 640,
        "height": 400,
        "fx": 317.04312011949685,
        "fy": 317.0431201194969,
        "cx": 320.0,
        "cy": 200.0,
        "distortion_model": "pinhole",
    },
    ("G2_crsB_90d_wbc", "left_wrist"): {
        "link": "arm_l_end_link",
        "T_link_opt": _G2_90D_LEFT_T,
        "width": 1280,
        "height": 1056,
        "fx": 656.9983467421928,
        "fy": 656.9983467421928,
        "cx": 640.0,
        "cy": 528.0,
        "distortion_model": "pinhole",
    },
    ("G2_crsB_90d_wbc", "right_wrist"): {
        "link": "arm_r_end_link",
        "T_link_opt": _G2_90D_RIGHT_T,
        "width": 1280,
        "height": 1056,
        "fx": 656.9983467421928,
        "fy": 656.9983467421928,
        "cx": 640.0,
        "cy": 528.0,
        "distortion_model": "pinhole",
    },
    ("G1_omnipicker", "head"): {
        "link": "head_link2",
        "T_link_opt": _G1_OMNI_HEAD_T,
        "width": 640,
        "height": 400,
        "fx": 317.04312011949685,
        "fy": 317.0431201194969,
        "cx": 320.0,
        "cy": 200.0,
        "distortion_model": "pinhole",
    },
    ("G1_omnipicker", "left_wrist"): {
        "link": "arm_l_end_link",
        "T_link_opt": _G1_OMNI_LEFT_T,
        "width": 848,
        "height": 480,
        "fx": 435.2614,
        "fy": 435.2614,
        "cx": 424.0,
        "cy": 240.0,
        "distortion_model": "pinhole",
    },
    ("G1_omnipicker", "right_wrist"): {
        "link": "arm_r_end_link",
        "T_link_opt": _G1_OMNI_RIGHT_T,
        "width": 848,
        "height": 480,
        "fx": 435.2614,
        "fy": 435.2614,
        "cx": 424.0,
        "cy": 240.0,
        "distortion_model": "pinhole",
    },
    ("arx", "head"): {
        "link": "base_link",
        "T_link_opt": _ARX_HEAD_T,
        "width": 640,
        "height": 480,
        "fx": 317.04312011949685,
        "fy": 317.0431201194969,
        "cx": 320.0,
        "cy": 240.0,
        "distortion_model": "pinhole",
    },
    ("arx", "left_wrist"): {
        "link": "arm_l_end_link",
        "T_link_opt": _ARX_WRIST_T,
        "width": 640,
        "height": 480,
        "fx": 317.04312011949685,
        "fy": 317.0431201194969,
        "cx": 320.0,
        "cy": 240.0,
        "distortion_model": "pinhole",
    },
    ("arx", "right_wrist"): {
        "link": "arm_r_end_link",
        "T_link_opt": _ARX_WRIST_T,
        "width": 640,
        "height": 480,
        "fx": 317.04312011949685,
        "fy": 317.0431201194969,
        "cx": 320.0,
        "cy": 240.0,
        "distortion_model": "pinhole",
    },
    ("agilex", "head"): {
        "link": "base_link",
        "T_link_opt": _AGILEX_HEAD_T,
        "width": 640,
        "height": 480,
        "fx": 317.04312011949685,
        "fy": 317.0431201194969,
        "cx": 320.0,
        "cy": 240.0,
        "distortion_model": "pinhole",
    },
    ("agilex", "left_wrist"): {
        "link": "arm_fl_end_link",
        "T_link_opt": _AGILEX_WRIST_T,
        "width": 640,
        "height": 480,
        "fx": 317.04312011949685,
        "fy": 317.0431201194969,
        "cx": 320.0,
        "cy": 240.0,
        "distortion_model": "pinhole",
    },
    ("agilex", "right_wrist"): {
        "link": "arm_fr_end_link",
        "T_link_opt": _AGILEX_WRIST_T,
        "width": 640,
        "height": 480,
        "fx": 317.04312011949685,
        "fy": 317.0431201194969,
        "cx": 320.0,
        "cy": 240.0,
        "distortion_model": "pinhole",
    },
}


def normalize_camera_calibration(cal: dict[str, Any]) -> dict[str, Any]:
    """Normalize official/Newton calibration (`model`/`distortion`/`k1..k4`, `opencv_pinhole` distortion & square pixels)."""
    if not isinstance(cal, dict):
        return cal
    model = str(cal.get("model") or cal.get("distortion_model") or "").strip().lower()
    model_clean = model.replace("_", "").replace("-", "")
    out: dict[str, Any] | None = None
    if model_clean in ("opencvfisheye", "fisheye"):
        if str(cal.get("distortion_model") or "").strip().lower() != "fisheye":
            out = dict(cal)
            out["distortion_model"] = "fisheye"
        if cal.get("dist_coeffs") is None:
            if cal.get("distortion") is not None:
                out = dict(cal) if out is None else out
                out["dist_coeffs"] = cal["distortion"]
            elif all(cal.get(k) is not None for k in ("k1", "k2", "k3", "k4")):
                out = dict(cal) if out is None else out
                out["dist_coeffs"] = [float(cal[k]) for k in ("k1", "k2", "k3", "k4")]
        return out if out is not None else cal
    if model_clean in ("opencvpinhole", "pinhole"):
        if str(cal.get("distortion_model") or "").strip().lower() != "pinhole":
            out = dict(cal)
            out["distortion_model"] = "pinhole"
        if cal.get("dist_coeffs") is None:
            vals: list[float] | None = None
            raw_d = cal.get("distortion")
            if raw_d is not None:
                try:
                    vals = [float(x) for x in raw_d]
                except (TypeError, ValueError):
                    vals = None
            elif any(cal.get(k) is not None for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")):
                try:
                    vals = [float(cal.get(k) or 0.0) for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")]
                except (TypeError, ValueError):
                    vals = None
            if vals is not None and len(vals) in (4, 5, 8, 12, 14) and any(abs(x) > 1e-12 for x in vals):
                out = dict(cal) if out is None else out
                out["dist_coeffs"] = vals
    if model_clean != "opencvpinhole":
        return out if out is not None else cal
    try:
        fx = float(cal.get("fx", 0.0))
        fy = float(cal.get("fy", 0.0))
    except (TypeError, ValueError):
        return out if out is not None else cal
    if fx > 0.0 and fy > 0.0 and abs(fy / fx - 1.0) > 0.15:
        out = dict(cal) if out is None else out
        out.setdefault("fy_raw", fy)
        out["fy"] = fx
    return out if out is not None else cal


class CameraModel:
    """Pinhole or fisheye camera calibrated in `base_link` (`p_base = T_base_opt @ [x, y, z, 1]`)."""

    def __init__(self, name: str, cal: dict[str, Any]):
        cal = normalize_camera_calibration(cal)
        self.name = canon_cam_name(name)
        self.cal = cal
        self.width = int(cal["width"])
        self.height = int(cal["height"])
        self.fx = float(cal["fx"])
        self.fy = float(cal["fy"])
        self.cx = float(cal["cx"])
        self.cy = float(cal["cy"])
        self.from_calibration = bool(cal.get("from_calibration", cal.get("available") is True))
        self.distortion_model = str(cal.get("distortion_model", "pinhole") or "pinhole").strip().lower()
        dc = cal.get("dist_coeffs")
        self.dist_coeffs = np.asarray(dc, dtype=np.float64).reshape(-1) if dc is not None else None
        self.K = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.T_base_opt = np.asarray(cal["optical_to_frame"], dtype=np.float64).reshape(4, 4)
        self.T_opt_base = np.linalg.inv(self.T_base_opt)
        self.position = self.T_base_opt[:3, 3].copy()
        self.axis = (self.T_base_opt[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=np.float64))
        n = float(np.linalg.norm(self.axis))
        if n > 1e-9:
            self.axis = self.axis / n
        self._has_pinhole_distortion = bool(
            self.distortion_model == "pinhole"
            and self.dist_coeffs is not None
            and self.dist_coeffs.size in (4, 5, 8, 12, 14)
            and np.all(np.isfinite(self.dist_coeffs))
            and float(np.max(np.abs(self.dist_coeffs))) > 1e-12
        )
        self._pinhole_max_r = 2.5
        if self._has_pinhole_distortion:
            w_edge = max(1.0, float(self.width - 1))
            h_edge = max(1.0, float(self.height - 1))
            b_uv = np.array(
                [
                    [0.0, 0.0],
                    [w_edge, 0.0],
                    [0.0, h_edge],
                    [w_edge, h_edge],
                    [self.cx, 0.0],
                    [self.cx, h_edge],
                    [0.0, self.cy],
                    [w_edge, self.cy],
                ],
                dtype=np.float64,
            )
            ux_b, uy_b, ok_b = self._pinhole_undistort_xy(
                (b_uv[:, 0] - self.cx) / max(self.fx, 1e-6),
                (b_uv[:, 1] - self.cy) / max(self.fy, 1e-6),
                self.dist_coeffs,
            )
            if np.any(ok_b):
                self._pinhole_max_r = max(1.0, float(np.max(np.hypot(ux_b[ok_b], uy_b[ok_b]))) * 1.08)

    @staticmethod
    def _pinhole_undistort_xy(
        xd: np.ndarray,
        yd: np.ndarray,
        dist_coeffs: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Invert OpenCV Brown-Conrady rational + tangential distortion (k1..k6, p1, p2) via damped Newton."""
        xd_a = np.asarray(xd, dtype=np.float64)
        yd_a = np.asarray(yd, dtype=np.float64)
        c = np.zeros(8, dtype=np.float64)
        dc_arr = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
        n_c = min(8, dc_arr.size)
        if n_c:
            c[:n_c] = dc_arr[:n_c]
        k1, k2, p1, p2, k3, k4, k5, k6 = [float(v) for v in c]
        r0 = np.hypot(xd_a, yd_a)
        init_scale = np.where(r0 > 0.8, 0.8 / np.maximum(r0, 0.8), 1.0)
        x = xd_a * init_scale
        y = yd_a * init_scale
        fx_val = np.zeros_like(xd_a)
        fy_val = np.zeros_like(yd_a)
        for _ in range(16):
            r2 = x * x + y * y
            r4 = r2 * r2
            r6 = r4 * r2
            num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6
            den = 1.0 + k4 * r2 + k5 * r4 + k6 * r6
            safe_den = np.where(np.abs(den) > 1e-9, den, np.where(den >= 0.0, 1e-9, -1e-9))
            inv_den = 1.0 / safe_den
            cdist = num * inv_den
            dnum_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4
            dden_dr2 = k4 + 2.0 * k5 * r2 + 3.0 * k6 * r4
            dcdist_dr2 = (dnum_dr2 * den - num * dden_dr2) * (inv_den * inv_den)
            fx_val = x * cdist + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) - xd_a
            fy_val = y * cdist + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y - yd_a
            if float(np.max(np.hypot(fx_val, fy_val))) < 1e-12:
                break
            j00 = cdist + 2.0 * x * x * dcdist_dr2 + 2.0 * p1 * y + 6.0 * p2 * x
            j01 = 2.0 * x * y * dcdist_dr2 + 2.0 * p1 * x + 2.0 * p2 * y
            j11 = cdist + 2.0 * y * y * dcdist_dr2 + 6.0 * p1 * y + 2.0 * p2 * x
            det = j00 * j11 - j01 * j01
            ok_det = det > 1e-7
            safe_det = np.where(ok_det, det, 1.0)
            dx = np.where(ok_det, (j11 * fx_val - j01 * fy_val) / safe_det, 0.0)
            dy = np.where(ok_det, (-j01 * fx_val + j00 * fy_val) / safe_det, 0.0)
            step_norm = np.hypot(dx, dy)
            scale = np.where(step_norm > 0.75, 0.75 / np.maximum(step_norm, 0.75), 1.0)
            x = x - dx * scale
            y = y - dy * scale
        valid = np.isfinite(x) & np.isfinite(y) & (np.hypot(fx_val, fy_val) < 1e-3)
        return x, y, valid

    @staticmethod
    def _fisheye_undistort_theta(
        xd: np.ndarray,
        yd: np.ndarray,
        dist_coeffs: Sequence[float] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Invert Kannala-Brandt fisheye distortion over 0..pi without tan(pi/2) blowup or sign flip."""
        xd_a = np.asarray(xd, dtype=np.float64)
        yd_a = np.asarray(yd, dtype=np.float64)
        k1, k2, k3, k4 = [float(x) for x in dist_coeffs]
        r_d = np.hypot(xd_a, yd_a)
        theta = np.clip(r_d, 0.0, math.pi - 0.05)
        for _ in range(8):
            t2 = theta * theta
            poly = 1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))
            f = theta * poly - r_d
            df = 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * (9.0 * k4))))
            safe_df = np.where(df > 0.05, df, 0.05)
            step = np.clip(f / safe_df, -0.5, 0.5)
            theta = np.clip(theta - step, 0.0, math.pi - 1e-3)
        t2 = theta * theta
        res = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - r_d
        safe_r = np.where(r_d > 1e-12, r_d, 1.0)
        ux = np.where(r_d > 1e-12, xd_a / safe_r, 0.0)
        uy = np.where(r_d > 1e-12, yd_a / safe_r, 0.0)
        valid = (
            np.isfinite(theta)
            & np.isfinite(res)
            & (theta >= 0.0)
            & (theta < math.radians(120.0))
            & (np.abs(res) < 1e-3)
        )
        return theta, ux, uy, valid

    def project(self, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
        if pts.shape[0] == 0:
            return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64)
        hom = np.column_stack([pts, np.ones(pts.shape[0], dtype=np.float64)])
        cam_pts = (self.T_opt_base @ hom.T).T[:, :3]
        z = cam_pts[:, 2]
        if self.distortion_model == "fisheye" and self.dist_coeffs is not None and self.dist_coeffs.size == 4:
            k1, k2, k3, k4 = [float(x) for x in self.dist_coeffs]
            rho = np.hypot(cam_pts[:, 0], cam_pts[:, 1])
            theta = np.arctan2(rho, z)
            t2 = theta * theta
            theta_d = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
            safe_rho = np.where(rho > 1e-9, rho, 1.0)
            scale = np.where(rho > 1e-9, theta_d / safe_rho, 1.0)
            u = self.fx * cam_pts[:, 0] * scale + self.cx
            v = self.fy * cam_pts[:, 1] * scale + self.cy
            return np.column_stack([u, v]), z
        if self._has_pinhole_distortion:
            safe_z = np.where(np.abs(z) > 1e-6, z, 1e-6)
            uv_out = np.column_stack([self.fx * (cam_pts[:, 0] / safe_z) + self.cx, self.fy * (cam_pts[:, 1] / safe_z) + self.cy])
            front = z > 1e-6
            if np.any(front):
                zf = z[front]
                xn = cam_pts[front, 0] / zf
                yn = cam_pts[front, 1] / zf
                r = np.hypot(xn, yn)
                max_r = self._pinhole_max_r
                out_scale = np.where(r > max_r, max_r / np.maximum(r, max_r), 1.0)
                clamped_pts = np.column_stack([xn * out_scale, yn * out_scale, np.ones(xn.shape[0], dtype=np.float64)])
                uv_front, _ = cv2.projectPoints(
                    clamped_pts.reshape(-1, 1, 3),
                    np.zeros((3, 1), dtype=np.float64),
                    np.zeros((3, 1), dtype=np.float64),
                    self.K,
                    self.dist_coeffs,
                )
                uv_front = uv_front.reshape(-1, 2)
                beyond = r > max_r
                if np.any(beyond):
                    inv_scale = (r[beyond] / max_r)[:, None]
                    center = np.array([self.cx, self.cy], dtype=np.float64)
                    uv_front[beyond] = center + (uv_front[beyond] - center) * inv_scale
                uv_out[front] = uv_front
            return uv_out, z
        safe_z = np.where(np.abs(z) > 1e-6, z, 1e-6)
        xn = cam_pts[:, 0] / safe_z
        yn = cam_pts[:, 1] / safe_z
        u = self.fx * xn + self.cx
        v = self.fy * yn + self.cy
        return np.column_stack([u, v]), z

    def pixel(self, pt_world: Sequence[float] | np.ndarray, *, in_frame: bool = True) -> tuple[float, float] | None:
        pt = np.asarray(pt_world, dtype=np.float64).reshape(1, 3)
        uv, d = self.project(pt)
        if self.distortion_model == "fisheye" and self.dist_coeffs is not None and self.dist_coeffs.size == 4:
            cam_pt = (self.T_opt_base[:3, :3] @ pt[0]) + self.T_opt_base[:3, 3]
            dist = float(np.linalg.norm(cam_pt))
            if dist <= MIN_DEPTH_M or math.acos(max(-1.0, min(1.0, float(cam_pt[2]) / dist))) > math.radians(105.0):
                return None
        elif float(d[0]) <= MIN_DEPTH_M:
            return None
        u, v = float(uv[0, 0]), float(uv[0, 1])
        if in_frame and not (0.0 <= u < float(self.width) and 0.0 <= v < float(self.height)):
            return None
        return u, v

    def ray(self, uv: Sequence[float] | float, v: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return origin and unit direction for a pixel given as (u, v) or two scalars."""
        u, v = (float(uv[0]), float(uv[1])) if v is None else (float(uv), float(v))
        d_opt: np.ndarray | None = None
        if self.distortion_model == "fisheye" and self.dist_coeffs is not None and self.dist_coeffs.size == 4:
            theta, ux, uy, valid = self._fisheye_undistort_theta(
                np.array([(u - self.cx) / self.fx], dtype=np.float64),
                np.array([(v - self.cy) / self.fy], dtype=np.float64),
                self.dist_coeffs,
            )
            if bool(valid[0]):
                st = float(math.sin(float(theta[0])))
                ct = float(math.cos(float(theta[0])))
                d_opt = np.array([st * float(ux[0]), st * float(uy[0]), ct], dtype=np.float64)
        elif self._has_pinhole_distortion:
            ux, uy, valid = self._pinhole_undistort_xy(
                np.array([(u - self.cx) / self.fx], dtype=np.float64),
                np.array([(v - self.cy) / self.fy], dtype=np.float64),
                self.dist_coeffs,
            )
            if bool(valid[0]):
                d_opt = np.array([float(ux[0]), float(uy[0]), 1.0], dtype=np.float64)
        if d_opt is None:
            d_opt = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0], dtype=np.float64)
        d_opt /= max(float(np.linalg.norm(d_opt)), 1e-9)
        d_base = self.T_base_opt[:3, :3] @ d_opt
        d_base /= max(float(np.linalg.norm(d_base)), 1e-9)
        return self.position.copy(), d_base

    def rays(self, uvs: np.ndarray) -> np.ndarray:
        """Vectorized Nx2 pixel -> Nx3 unit direction vectors in `base_link`."""
        arr = np.asarray(uvs, dtype=np.float64).reshape(-1, 2)
        if arr.shape[0] == 0:
            return np.zeros((0, 3), dtype=np.float64)
        d_opt: np.ndarray | None = None
        if self.distortion_model == "fisheye" and self.dist_coeffs is not None and self.dist_coeffs.size == 4:
            theta, ux, uy, valid = self._fisheye_undistort_theta(
                (arr[:, 0] - self.cx) / self.fx,
                (arr[:, 1] - self.cy) / self.fy,
                self.dist_coeffs,
            )
            theta_safe = np.where(valid, theta, np.clip(theta, 0.0, math.radians(119.9)))
            st = np.sin(theta_safe)
            d_opt = np.column_stack([st * ux, st * uy, np.cos(theta_safe)])
        elif self._has_pinhole_distortion:
            xd = (arr[:, 0] - self.cx) / self.fx
            yd = (arr[:, 1] - self.cy) / self.fy
            ux, uy, valid = self._pinhole_undistort_xy(xd, yd, self.dist_coeffs)
            d_opt = np.column_stack([np.where(valid, ux, xd), np.where(valid, uy, yd), np.ones(arr.shape[0], dtype=np.float64)])
        if d_opt is None:
            d_opt = np.column_stack(
                [
                    (arr[:, 0] - self.cx) / self.fx,
                    (arr[:, 1] - self.cy) / self.fy,
                    np.ones(arr.shape[0], dtype=np.float64),
                ]
            )
        d_base = (self.T_base_opt[:3, :3] @ d_opt.T).T
        norms = np.linalg.norm(d_base, axis=1, keepdims=True)
        norms = np.where(norms > 1e-9, norms, 1.0)
        return d_base / norms

    def unproject_pixels(
        self,
        us: np.ndarray | Sequence[float],
        vs: np.ndarray | Sequence[float],
        depth_m: np.ndarray | float,
        *,
        keep_invalid: bool = False,
    ) -> np.ndarray:
        """Vectorized back-projection from `(u, v)` + aligned Z-depth map (or scalar depth) to `base_link` Nx3."""
        us_a = np.asarray(us, dtype=np.float64).reshape(-1)
        vs_a = np.asarray(vs, dtype=np.float64).reshape(-1)
        if us_a.size == 0 or vs_a.size == 0 or us_a.size != vs_a.size:
            return np.zeros((0, 3), dtype=np.float64)
        if np.ndim(depth_m) == 0:
            z = np.full(us_a.shape, float(depth_m), dtype=np.float64)
        else:
            d_arr = np.asarray(depth_m, dtype=np.float32)
            if d_arr.ndim == 1 and d_arr.size == us_a.size:
                z = d_arr.astype(np.float64)
            elif d_arr.ndim >= 2:
                if d_arr.shape[:2] != (self.height, self.width):
                    d_arr = cv2.resize(
                        d_arr,
                        (self.width, self.height),
                        interpolation=cv2.INTER_NEAREST,
                    )
                iu = np.clip(np.round(us_a).astype(np.int64), 0, self.width - 1)
                iv = np.clip(np.round(vs_a).astype(np.int64), 0, self.height - 1)
                z = np.asarray(d_arr[iv, iu], dtype=np.float64)
            else:
                return np.zeros((0, 3), dtype=np.float64)
        valid = np.isfinite(z) & (z >= MIN_DEPTH_M) & (z <= MAX_DEPTH_M)
        dense = np.full((len(z), 3), np.nan) if keep_invalid else None
        if not np.any(valid):
            return dense if keep_invalid else np.zeros((0, 3), dtype=np.float64)
        z_v = z[valid]
        u_v = us_a[valid]
        v_v = vs_a[valid]
        ux_vy: np.ndarray | None = None
        if self.distortion_model == "fisheye" and self.dist_coeffs is not None and self.dist_coeffs.size == 4:
            theta, ux, uy, theta_ok = self._fisheye_undistort_theta(
                (u_v - self.cx) / self.fx,
                (v_v - self.cy) / self.fy,
                self.dist_coeffs,
            )
            # IsaacSim distance_to_image_plane depth is planar optical Z; reject rays past 82 deg
            # where Z -> 0 makes planar back-projection ill-conditioned or backward-flipped.
            fin = theta_ok & (theta <= math.radians(82.0))
            if np.any(fin):
                tan_t = np.tan(theta[fin])
                ux_vy = np.column_stack([tan_t * ux[fin], tan_t * uy[fin]])
                z_v = z_v[fin]
                if keep_invalid:
                    valid[valid] = fin
            else:
                return dense if keep_invalid else np.zeros((0, 3), dtype=np.float64)
        elif self._has_pinhole_distortion:
            ux, uy, ok_u = self._pinhole_undistort_xy(
                (u_v - self.cx) / self.fx,
                (v_v - self.cy) / self.fy,
                self.dist_coeffs,
            )
            r_lim = min(self._pinhole_max_r, math.tan(math.radians(82.0)))
            fin = ok_u & (np.hypot(ux, uy) <= r_lim)
            if np.any(fin):
                ux_vy = np.column_stack([ux[fin], uy[fin]])
                z_v = z_v[fin]
                if keep_invalid:
                    valid[valid] = fin
            else:
                return dense if keep_invalid else np.zeros((0, 3), dtype=np.float64)
        if ux_vy is not None:
            # IsaacSim distance_to_image_plane depth is planar optical Z along rectified rays.
            x_opt = z_v * ux_vy[:, 0]
            y_opt = z_v * ux_vy[:, 1]
        else:
            x_opt = z_v * (u_v - self.cx) / self.fx
            y_opt = z_v * (v_v - self.cy) / self.fy
        pts_opt = np.column_stack([x_opt, y_opt, z_v])
        xyz = (self.T_base_opt[:3, :3] @ pts_opt.T).T + self.T_base_opt[:3, 3]
        if dense is None:
            return xyz
        dense[valid] = xyz
        return dense

    def xyz_map(self, depth_m: np.ndarray) -> np.ndarray:
        """H×W×3 in base_link, aligned to the camera image with NaNs at invalid samples."""
        if np.ndim(depth_m) != 2:
            raise ValueError('xyz_map requires an aligned optical depth image')
        v, u = np.indices((self.height, self.width))
        return self.unproject_pixels(u, v, depth_m, keep_invalid=True).reshape(self.height, self.width, 3)

    def unproject_mask(
        self,
        mask: np.ndarray,
        depth_m: np.ndarray,
        *,
        stride: int = 2,
    ) -> np.ndarray:
        """Vectorized back-projection of boolean mask pixels with valid depth into `base_link` Nx3."""
        m = np.asarray(mask, dtype=bool)
        if m.shape[:2] != (self.height, self.width):
            m = cv2.resize(m.astype(np.uint8), (self.width, self.height), interpolation=cv2.INTER_NEAREST) > 0
        vs, us = np.nonzero(m)
        if vs.size == 0:
            return np.zeros((0, 3), dtype=np.float64)
        if stride > 1 and vs.size > stride * 16:
            vs = vs[::stride]
            us = us[::stride]
        return self.unproject_pixels(us.astype(np.float64), vs.astype(np.float64), depth_m)


class RobotSpec:
    """Multi-embodiment URDF/Pinocchio kinematics, IK solver, gripper model, and workspace geometry."""

    def __init__(self, robot_config: str = "G2_crsB_90d"):
        if robot_config not in EMBODIMENT_SPECS:
            raise KeyError(f"Unsupported Season II robot_config {robot_config!r}")
        self.robot_config = str(robot_config)
        self.cfg_spec = EMBODIMENT_SPECS[self.robot_config]
        self.cfg_reg = ROBOT_CONFIGS[self.robot_config]
        self.rc_json = json.loads((ROBOT_CFG_DIR / f"{self.robot_config}.json").read_text(encoding="utf-8"))

        urdf_rel = self.rc_json["robot"]["urdf_name"].lstrip("/")
        self.urdf_path = ROBOT_CFG_DIR / urdf_rel
        self.model = pin.buildModelFromUrdf(str(self.urdf_path))
        self.data = self.model.createData()
        self._q_neutral = pin.neutral(self.model)
        self._q_ref = self._q_neutral.copy()

        self.base_frame_id = (
            self.model.getFrameId("base_link") if self.model.existFrame("base_link") else 0
        )

        self.arm_dof = int(self.cfg_spec.arm_dof)
        self.eff_dim = int(self.cfg_spec.eff_dim)
        self.jaw_max_m = float(self.cfg_spec.jaw_max_m)
        self.grasp_offset_xyz = np.array(self.cfg_spec.grasp_offset_xyz, dtype=np.float64)
        self.tip_offset_xyz = np.array(self.cfg_spec.tip_offset_xyz, dtype=np.float64)
        self.grasp_reach = float(np.linalg.norm(self.grasp_offset_xyz))
        self.tip_reach = float(np.linalg.norm(self.tip_offset_xyz))
        self.finger_base_x = float(self.cfg_spec.finger_base_x)
        self.arm_len_m = 0.85

        self.u_fwd = np.array(self.cfg_spec.u_fwd, dtype=np.float64)
        self.u_fwd /= np.linalg.norm(self.u_fwd)
        self.u_jaw = np.array(self.cfg_spec.u_jaw, dtype=np.float64)
        self.u_jaw -= float(np.dot(self.u_jaw, self.u_fwd)) * self.u_fwd
        self.u_jaw /= np.linalg.norm(self.u_jaw)
        self.u_norm = np.cross(self.u_fwd, self.u_jaw)
        self.R_canon = np.column_stack([self.u_fwd, self.u_jaw, self.u_norm])

        self.arm_joint_names: dict[str, list[str]] = {
            "left": list(self.cfg_reg["left_arm_joints"]),
            "right": list(self.cfg_reg["right_arm_joints"]),
        }
        self.waist_joint_names: list[str] = list(self.cfg_reg.get("waist_joints") or [])
        self.head_joint_names: list[str] = list(self.cfg_reg.get("head_joints") or [])
        all_grip_names = list(self.cfg_reg.get("gripper_joints") or [])
        half_g = len(all_grip_names) // 2
        self.gripper_joint_names: dict[str, list[str]] = {
            "left": all_grip_names[:half_g],
            "right": all_grip_names[half_g : 2 * half_g],
        }

        self.arm_q_idx: dict[str, list[int]] = {}
        self.arm_v_idx: dict[str, list[int]] = {}
        self.q_min: dict[str, np.ndarray] = {}
        self.q_max: dict[str, np.ndarray] = {}
        for arm in ARMS:
            qs, vs, lo, hi = [], [], [], []
            for jn in self.arm_joint_names[arm]:
                jid = self.model.getJointId(jn)
                jobj = self.model.joints[jid]
                iq = int(jobj.idx_q)
                iv = int(jobj.idx_v)
                qs.append(iq)
                vs.append(iv)
                lo.append(float(self.model.lowerPositionLimit[iq]))
                hi.append(float(self.model.upperPositionLimit[iq]))
            self.arm_q_idx[arm] = qs
            self.arm_v_idx[arm] = vs
            self.q_min[arm] = np.asarray(lo, dtype=np.float64)
            self.q_max[arm] = np.asarray(hi, dtype=np.float64)

        self.waist_bounds = self._joint_bounds(self.waist_joint_names)
        self.head_bounds = self._joint_bounds(self.head_joint_names)
        self.hand_bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {
            arm: self._joint_bounds(self.gripper_joint_names[arm], arx_alias=True)
            for arm in ARMS
        }

        self.flange_frame_id: dict[str, int] = {}
        self.ee_frame_id: dict[str, int] = {}
        for idx, arm in enumerate(ARMS):
            fn = self.cfg_spec.flange_links[idx]
            if not self.model.existFrame(fn):
                fn = self.cfg_spec.ee_links[idx]
            self.flange_frame_id[arm] = self.model.getFrameId(fn)
            en = self.cfg_spec.ee_links[idx]
            self.ee_frame_id[arm] = (
                self.model.getFrameId(en) if self.model.existFrame(en) else self.flange_frame_id[arm]
            )

        # Nominal planning reference only until this episode supplies a plane.
        self.table_z: float = float(self.cfg_spec.default_table_z)
        self.workspace_bounds_xy: tuple[float, float, float, float] = (0.05, 0.95, -0.60, 0.60)
        self._table_z_locked: bool = False

    def _joint_bounds(self, names: list[str], *, arx_alias: bool = False) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = [], []
        for jn in names:
            jn_u = jn
            if not self.model.existJointName(jn_u) and arx_alias and jn_u.endswith("active_joint"):
                jn_u = jn_u.replace("active_joint", "inner_joint")
            if self.model.existJointName(jn_u):
                iq = int(self.model.joints[self.model.getJointId(jn_u)].idx_q)
                lo.append(float(self.model.lowerPositionLimit[iq]))
                hi.append(float(self.model.upperPositionLimit[iq]))
            else:
                lo.append(-math.pi)
                hi.append(math.pi)
        return np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)

    def _set_joint_vector(self, q_full: np.ndarray, names: list[str], vals: Sequence[float]) -> None:
        for jn, v in zip(names, vals):
            if self.model.existJointName(jn):
                iq = int(self.model.joints[self.model.getJointId(jn)].idx_q)
                q_full[iq] = float(v)

    def _build_q(
        self,
        arm: str,
        q_arm: Sequence[float] | np.ndarray,
        *,
        q_waist: Sequence[float] | np.ndarray | None = None,
        q_head: Sequence[float] | np.ndarray | None = None,
        q_other_arm: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        q = self._q_ref.copy()
        for iq, v in zip(self.arm_q_idx[arm], q_arm):
            q[iq] = float(v)
        if q_other_arm is not None:
            other = "right" if arm == "left" else "left"
            for iq, v in zip(self.arm_q_idx[other], q_other_arm):
                q[iq] = float(v)
        if q_waist is not None and self.waist_joint_names:
            self._set_joint_vector(q, self.waist_joint_names, q_waist)
        if q_head is not None and self.head_joint_names:
            self._set_joint_vector(q, self.head_joint_names, q_head)
        return q

    def update_reference_joints(self, snap: Snapshot) -> None:
        """Keep full-body Pinocchio reference vector synchronized with live torso/head/arms."""
        for arm in ARMS:
            for iq, v in zip(self.arm_q_idx[arm], snap.arms[arm].joints):
                self._q_ref[iq] = float(v)
            if self.cfg_spec.is_dex_hand:
                self._set_joint_vector(self._q_ref, self.gripper_joint_names[arm], snap.arms[arm].raw_effector)
        if snap.waist.size and self.waist_joint_names:
            self._set_joint_vector(self._q_ref, self.waist_joint_names, snap.waist)
        if snap.head.size and self.head_joint_names:
            self._set_joint_vector(self._q_ref, self.head_joint_names, snap.head)

    @property
    def measured_table_z(self) -> float | None:
        """Current observation-based plane, excluding nominal and invalidated heights."""
        return float(self.table_z) if self._table_z_locked and math.isfinite(self.table_z) else None

    def reset_workspace_origin(self) -> None:
        """Invalidate cached table_z after a chassis or waist motion changes robot-to-table height."""
        self._table_z_locked = False

    def clamp_q(self, arm: str, q_arm: Sequence[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(q_arm, dtype=np.float64).reshape(self.arm_dof)
        return np.clip(arr, self.q_min[arm], self.q_max[arm])

    def fk(
        self,
        arm: str,
        q_arm: Sequence[float] | np.ndarray,
        offset_local: Sequence[float] | np.ndarray | None = None,
        *,
        q_waist: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """4x4 pose of `arm` flange (or `offset_local` point in flange frame) expressed in `base_link`."""
        q = self._build_q(arm, q_arm, q_waist=q_waist)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        T_base = self.data.oMf[self.base_frame_id].homogeneous
        T_fl_world = self.data.oMf[self.flange_frame_id[arm]].homogeneous
        T_fl_base = np.linalg.inv(T_base) @ T_fl_world
        if offset_local is None:
            return T_fl_base
        off = np.asarray(offset_local, dtype=np.float64).reshape(3)
        out = T_fl_base.copy()
        out[:3, 3] = T_fl_base[:3, 3] + T_fl_base[:3, :3] @ off
        return out

    def top_down_pose(
        self,
        arm: str | Sequence[float] | np.ndarray,
        xyz: Sequence[float] | np.ndarray | float | None = None,
        yaw_rad: float = 0.0,
        pitch_rad: float = math.pi * 0.5,
    ) -> np.ndarray:
        """4x4 target pose in `base_link` pointing fingers at `(yaw_rad, pitch_rad)` (`pi/2` = straight `-Z`)."""
        # The orientation basis is shared by both arms; also accept (xyz, yaw).
        if not isinstance(arm, str):
            if xyz is not None:
                yaw_rad = float(xyz)
            xyz = arm
        if xyz is None:
            raise ValueError("top_down_pose expects an xyz target in base_link")
        p = np.asarray(xyz, dtype=np.float64).reshape(3)
        cy, sy = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
        cp, sp = math.cos(float(pitch_rad)), math.sin(float(pitch_rad))
        d_fwd = np.array([cy * cp, sy * cp, -sp], dtype=np.float64)
        d_jaw = np.array([-sy, cy, 0.0], dtype=np.float64)
        d_norm = np.cross(d_fwd, d_jaw)
        R_des = np.column_stack([d_fwd, d_jaw, d_norm]) @ self.R_canon.T
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_des
        T[:3, 3] = p
        return T

    def _single_ik_solve(
        self,
        arm: str,
        T_des: np.ndarray,
        q_seed: np.ndarray,
        *,
        offset_local: np.ndarray | None = None,
        pos_weight: float = IK_POS_WEIGHT,
        rot_weight: float = IK_ROT_WEIGHT,
        refine: bool = False,
        max_iters: int = IK_MAX_ITERS,
        q_post_ref: np.ndarray | None = None,
        q_waist: Sequence[float] | np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, float]:
        q_arm = self.clamp_q(arm, q_arm=q_seed)
        fid = self.flange_frame_id[arm]
        v_idx = self.arm_v_idx[arm]
        lo, hi = self.q_min[arm], self.q_max[arm]
        q_post = q_arm.copy() if q_post_ref is None else self.clamp_q(arm, q_arm=q_post_ref)
        p_des = T_des[:3, 3]
        R_des = T_des[:3, :3]
        W = np.diag([pos_weight, pos_weight, pos_weight, rot_weight, rot_weight, rot_weight])

        span = np.maximum(hi - lo, 1e-6)
        lim_margin = 0.15 * span
        for _ in range(max_iters):
            q_full = self._build_q(arm, q_arm, q_waist=q_waist)
            pin.forwardKinematics(self.model, self.data, q_full)
            pin.updateFramePlacements(self.model, self.data)
            pin.computeJointJacobians(self.model, self.data, q_full)

            T_base = self.data.oMf[self.base_frame_id].homogeneous
            T_base_inv = np.linalg.inv(T_base)
            R_base_inv = T_base_inv[:3, :3]
            T_fl_w = self.data.oMf[fid].homogeneous
            T_fl_b = T_base_inv @ T_fl_w

            p_cur = T_fl_b[:3, 3] if offset_local is None else (T_fl_b[:3, 3] + T_fl_b[:3, :3] @ offset_local)
            e_pos = p_des - p_cur
            e_rot = Rotation.from_matrix(R_des @ T_fl_b[:3, :3].T).as_rotvec()
            pe = float(np.linalg.norm(e_pos))
            re = float(np.linalg.norm(e_rot))
            converged = pe <= IK_POS_TOL_M * 0.5 and re <= IK_ROT_TOL_RAD * 0.5
            if converged and (not refine or pe < .00005):
                return q_arm, pe, re

            J_full = pin.getFrameJacobian(self.model, self.data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
            J_arm = J_full[:, v_idx].copy()
            # Map Jacobian spatial frame from model root world into base_link
            J_arm[:3, :] = R_base_inv @ J_arm[:3, :]
            J_arm[3:, :] = R_base_inv @ J_arm[3:, :]
            if offset_local is not None:
                r_b = T_fl_b[:3, :3] @ offset_local
                # v_pt = v_fl + w x r_b = v_fl - [r_b]_x w
                r_skew = np.array(
                    [
                        [0.0, -r_b[2], r_b[1]],
                        [r_b[2], 0.0, -r_b[0]],
                        [-r_b[1], r_b[0], 0.0],
                    ],
                    dtype=np.float64,
                )
                J_arm[:3, :] = J_arm[:3, :] - r_skew @ J_arm[3:, :]

            J_w = W @ J_arm
            err_w = W @ np.concatenate([e_pos, e_rot])
            JJt = J_w @ J_w.T + (IK_DAMPING * np.eye(6))
            J_pinv = J_w.T @ np.linalg.inv(JJt)
            dq = J_pinv @ err_w

            if converged:
                # Fine increments can be smaller than the general IK stopping
                # tolerance. Try one local correction without posture bias;
                # bound angular drift while reducing the position error.
                refined = np.clip(q_arm + np.clip(dq, -.02, .02), lo, hi)
                pose = self.fk(arm, refined, offset_local=offset_local, q_waist=q_waist)
                dp = float(np.linalg.norm(p_des - pose[:3, 3]))
                dr = float(np.linalg.norm(Rotation.from_matrix(R_des @ pose[:3, :3].T).as_rotvec()))
                if dp < pe and dr <= max(re, .001):
                    return refined, dp, dr
                return q_arm, pe, re

            if self.arm_dof > 6:
                N = np.eye(self.arm_dof) - J_pinv @ J_w
                # Repel only near the outer 15% joint-limit boundary so safe continuous posture is preserved
                lim_push = np.where(
                    q_arm < lo + lim_margin,
                    (lo + lim_margin) - q_arm,
                    np.where(q_arm > hi - lim_margin, (hi - lim_margin) - q_arm, 0.0),
                )
                dq = dq + IK_NULLSPACE_GAIN * (N @ ((q_post - q_arm) + 0.8 * lim_push))

            step_scale = min(1.0, 0.35 / max(float(np.max(np.abs(dq))), 1e-9))
            q_arm = np.clip(q_arm + step_scale * dq, lo, hi)

        T_end = self.fk(arm, q_arm, offset_local=offset_local, q_waist=q_waist)
        pe = float(np.linalg.norm(T_des[:3, 3] - T_end[:3, 3]))
        re = float(np.linalg.norm(Rotation.from_matrix(T_des[:3, :3] @ T_end[:3, :3].T).as_rotvec()))
        return q_arm, pe, re

    def solve_ik(
        self,
        arm: str,
        T_des: np.ndarray,
        q_seed: Sequence[float] | np.ndarray,
        offset_local: Sequence[float] | np.ndarray | None = None,
        *,
        q_waist: Sequence[float] | np.ndarray | None = None,
        refine: bool = False,
        bounded: bool = True,
        pos_tol_m: float = 5e-3,
        rot_tol_rad: float = 0.08,
    ) -> tuple[np.ndarray, bool, float, float]:
        """Multi-start damped-LS IK in `base_link` returning `(q, ok, pos_err_m, rot_err_rad)`."""
        if q_waist is not None:
            q_waist = np.asarray(q_waist, dtype=np.float64).reshape(len(self.waist_joint_names))
            if not np.isfinite(q_waist).all():
                raise ValueError("non-finite waist pose")
            q_waist = np.clip(q_waist, *self.waist_bounds)
        off = np.asarray(offset_local, dtype=np.float64).reshape(3) if offset_local is not None else None
        q0 = self.clamp_q(arm, q_seed)
        rng = np.random.default_rng(7)
        lo, hi = self.q_min[arm], self.q_max[arm]

        best_q, best_pe, best_re = self._single_ik_solve(arm, T_des, q0, offset_local=off, q_post_ref=q0, q_waist=q_waist, refine=refine)
        if best_pe <= pos_tol_m and best_re <= rot_tol_rad:
            return best_q, True, best_pe, best_re

        local_seeds = [np.clip(q0 + rng.uniform(-0.55, 0.55, size=self.arm_dof), lo, hi) for _ in range(5)]
        valid_cands: list[tuple[float, np.ndarray, float, float]] = []
        for s in local_seeds:
            q_c, pe_c, re_c = self._single_ik_solve(arm, T_des, s, offset_local=off, q_post_ref=q0, q_waist=q_waist, refine=refine)
            if pe_c <= pos_tol_m and re_c <= rot_tol_rad:
                valid_cands.append((float(np.linalg.norm(q_c - q0)), q_c, pe_c, re_c))
            elif (pe_c + 0.05 * re_c) < (best_pe + 0.05 * best_re):
                best_q, best_pe, best_re = q_c, pe_c, re_c
        if valid_cands:
            _, best_q, best_pe, best_re = min(valid_cands, key=lambda x: x[0])
            return best_q, True, best_pe, best_re

        q_z, pe_z, re_z = self._single_ik_solve(
            arm, T_des, np.zeros(self.arm_dof, dtype=np.float64), offset_local=off, q_post_ref=q0, q_waist=q_waist, refine=refine
        )
        if pe_z <= pos_tol_m and re_z <= rot_tol_rad:
            return q_z, True, pe_z, re_z
        if (pe_z + 0.05 * re_z) < (best_pe + 0.05 * best_re):
            best_q, best_pe, best_re = q_z, pe_z, re_z
        # Clipping a damped step at a joint stop can stall even when an
        # alternative elbow posture realizes the full tool pose. Only after
        # all starts failed, try a bounded solve from the measured posture.
        # Do not substitute its nearest infeasible point or relax orientation.
        margin = np.minimum(0.06, 0.02 * (hi - lo))
        near_limit = np.any(np.minimum(best_q - lo, hi - best_q) <= margin)
        if (bounded and near_limit
                and ((self.arm_dof > 6 and best_pe < self.tip_reach) or (self.arm_dof == 6 and best_pe <= 0.045))
                and np.all(hi > lo) and np.isfinite(T_des).all()):
            candidate, pe, re = self._bounded_ik(arm, T_des, q0, off, q_waist=q_waist)
            if pe <= pos_tol_m and re <= rot_tol_rad:
                return candidate, True, pe, re
        return best_q, False, best_pe, best_re

    def _bounded_ik(self, arm, T_des, seed, offset_local=None, *, q_waist=None, local=False):
        """Fit a full pose with joint bounds; optionally keep a path knot on its local branch."""
        lo, hi = self.q_min[arm], self.q_max[arm]
        margin = np.minimum(0.06, 0.02 * (hi - lo))
        lower, upper = lo + margin, hi - margin
        if local:
            lower = np.maximum(np.minimum(lower, seed), seed - 0.30)
            upper = np.minimum(np.maximum(upper, seed), seed + 0.30)

        def residual(q):
            pose = self.fk(arm, q, offset_local=offset_local, q_waist=q_waist)
            delta = Rotation.from_matrix(pose[:3, :3] @ T_des[:3, :3].T).as_rotvec()
            return np.concatenate((pose[:3, 3] - T_des[:3, 3], 0.28 * delta, 0.002 * (q - seed)))

        bounds = (lower, upper)
        fit = least_squares(residual, np.clip(seed, *bounds), bounds=bounds, max_nfev=30 if local else 60)
        error = residual(fit.x)
        return fit.x, float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:6]) / 0.28)

    def solve_ik_position_priority(
        self,
        arm: str,
        p_des: Sequence[float] | np.ndarray,
        R_des: np.ndarray,
        q_seed: Sequence[float] | np.ndarray,
        offset_local: Sequence[float] | np.ndarray | None = None,
        *,
        max_rot_rad: float = math.pi / 4,
    ) -> tuple[np.ndarray, bool, float, float]:
        """Position-prioritized IK relaxing orientation softly when exact 6-DoF pose is tight."""
        T_des = np.eye(4, dtype=np.float64)
        T_des[:3, :3] = np.asarray(R_des, dtype=np.float64).reshape(3, 3)
        T_des[:3, 3] = np.asarray(p_des, dtype=np.float64).reshape(3)
        off = np.asarray(offset_local, dtype=np.float64).reshape(3) if offset_local is not None else None
        q0 = self.clamp_q(arm, q_seed)
        best_q, best_pe, best_re = self._single_ik_solve(
            arm, T_des, q0, offset_local=off, pos_weight=5.0, rot_weight=0.35
        )
        ok_best = bool(best_pe <= 6e-3 and best_re <= max_rot_rad)
        if ok_best:
            return best_q, True, best_pe, best_re

        lo, hi = self.q_min[arm], self.q_max[arm]
        rng = np.random.default_rng(11)
        extra_seeds = [
            np.zeros(self.arm_dof, dtype=np.float64),
            np.clip(q0 + rng.uniform(-0.45, 0.45, size=self.arm_dof), lo, hi),
            np.clip(q0 + rng.uniform(-0.45, 0.45, size=self.arm_dof), lo, hi),
        ]
        for s in extra_seeds:
            qc, pec, rec = self._single_ik_solve(
                arm, T_des, s, offset_local=off, pos_weight=5.0, rot_weight=0.35
            )
            okc = bool(pec <= 6e-3 and rec <= max_rot_rad)
            cur_cost = best_pe + 0.05 * best_re + 0.002 * float(np.linalg.norm(best_q - q0))
            cand_cost = pec + 0.05 * rec + 0.002 * float(np.linalg.norm(qc - q0))
            if (okc and not ok_best) or (okc == ok_best and cand_cost < cur_cost):
                best_q, best_pe, best_re, ok_best = qc, pec, rec, okc
        return best_q, ok_best, best_pe, best_re

    def palm_normal_flange(self, arm: str) -> np.ndarray:
        """Unit palm-facing vector in flange coordinates (+Y on left Wuji hand, -Y on right)."""
        if self.cfg_spec.is_dex_hand:
            return np.array([0.0, 1.0, 0.0], dtype=np.float64) if arm == "left" else np.array([0.0, -1.0, 0.0], dtype=np.float64)
        return self.u_norm.copy()

    def pose_from_axis(
        self,
        xyz: Sequence[float] | np.ndarray,
        align_axis: Sequence[float] | np.ndarray,
        roll_rad: float = 0.0,
    ) -> np.ndarray:
        """Build 4x4 target pose aligning local `u_fwd` along `align_axis` rotated by `roll_rad`."""
        p = np.asarray(xyz, dtype=np.float64).reshape(3)
        d_fwd = np.asarray(align_axis, dtype=np.float64).reshape(3)
        n = float(np.linalg.norm(d_fwd))
        d_fwd = (d_fwd / n) if n > 1e-9 else np.array([0.0, 0.0, -1.0], dtype=np.float64)
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(d_fwd[2])) > 0.90 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u0 = np.cross(ref, d_fwd)
        u0 /= max(float(np.linalg.norm(u0)), 1e-9)
        v0 = np.cross(d_fwd, u0)
        cr, sr = math.cos(float(roll_rad)), math.sin(float(roll_rad))
        d_jaw = cr * u0 + sr * v0
        d_norm = np.cross(d_fwd, d_jaw)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.column_stack([d_fwd, d_jaw, d_norm]) @ self.R_canon.T
        T[:3, 3] = p
        return T

    def solve_ik_adaptive(
        self,
        arm: str,
        xyz: Sequence[float] | np.ndarray,
        q_seed: Sequence[float] | np.ndarray,
        offset_local: Sequence[float] | np.ndarray | None = None,
        yaw_rad: float | None = None,
        pitch_rad: float | None = None,
        approach: str = "auto",
        free_roll: bool = False,
        align_axis: Sequence[float] | np.ndarray | None = None,
        allow_yaw_flip: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray, bool, float, float, float, float]:
        """Embodiment-adaptive IK using jaw 180-deg symmetry, preferred pitch envelope, and 5-DoF free-roll."""
        p = np.asarray(xyz, dtype=np.float64).reshape(3)
        off = np.asarray(offset_local, dtype=np.float64).reshape(3) if offset_local is not None else None
        q0 = self.clamp_q(arm, q_seed)

        # O(1) shoulder-sphere reachability early-reject to avoid 6x10 multi-start sweep on out-of-range targets
        if self.arm_joint_names.get(arm):
            q_sh = self._build_q(arm, q0)
            pin.forwardKinematics(self.model, self.data, q_sh)
            pin.updateFramePlacements(self.model, self.data)
            T_base_inv = np.linalg.inv(self.data.oMf[self.base_frame_id].homogeneous)
            jid_sh = self.model.getJointId(self.arm_joint_names[arm][0])
            p_sh = (T_base_inv @ self.data.oMi[jid_sh].homogeneous)[:3, 3]
            off_reach = float(np.linalg.norm(off)) if off is not None else float(self.tip_reach)
            max_reach = float(self.arm_len_m) + max(float(self.tip_reach), off_reach) + 0.25
            if float(np.linalg.norm(p - p_sh)) > max_reach:
                p_deg_fb = math.degrees(float(pitch_rad)) if pitch_rad is not None else float(self.cfg_spec.preferred_pitches_deg[0])
                y_rad_fb = float(yaw_rad) if yaw_rad is not None else 0.0
                T_fb = self.top_down_pose(arm, p, yaw_rad=y_rad_fb, pitch_rad=math.radians(p_deg_fb))
                q_fb, ok_fb, pe_fb, re_fb = self.solve_ik(arm, T_fb, q0, offset_local=off, bounded=False)
                return q_fb, self.fk(arm, q_fb), ok_fb, pe_fb, re_fb, float(p_deg_fb), float(math.degrees(y_rad_fb))

        def _norm_ang(a: float) -> float:
            while a > math.pi:
                a -= 2.0 * math.pi
            while a <= -math.pi:
                a += 2.0 * math.pi
            return a

        if align_axis is not None:
            ax = np.asarray(align_axis, dtype=np.float64).reshape(3)
            pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, -float(ax[2]) / max(float(np.linalg.norm(ax)), 1e-9)))))
            yaw_base = math.atan2(float(ax[1]), float(ax[0]))
            rolls = [0.0, math.pi, 0.5 * math.pi, -0.5 * math.pi, math.pi / 3.0, -math.pi / 3.0]
            best_c = None
            for rr in rolls:
                T_cand = self.pose_from_axis(p, ax, roll_rad=rr)
                qc, okc, pec, rec = self.solve_ik(arm, T_cand, q0, offset_local=off, bounded=False)
                cost = (0.0 if okc else 10.0) + pec + 0.02 * rec + 0.002 * float(np.linalg.norm(qc - q0))
                if best_c is None or cost < best_c[0]:
                    best_c = (cost, qc, pec, rec, okc, pitch_deg, math.degrees(_norm_ang(yaw_base + rr)))
                if okc and pec < 2.5e-3 and float(np.max(np.abs(qc - q0))) < 1.2:
                    break
            assert best_c is not None
            _, q_sol, pe_s, re_s, ok_s, p_deg, y_deg = best_c
            return q_sol, self.fk(arm, q_sol), ok_s, pe_s, re_s, p_deg, y_deg

        # Build candidate (pitch_deg, yaw_rad) list according to embodiment & approach mode
        app = str(approach or "auto").strip().lower()
        side_yaw = math.radians(-120.0 if arm == "left" else 120.0)
        explicit_pitch = (pitch_rad is not None) and (not free_roll)
        if explicit_pitch:
            pitch_list = [math.degrees(float(pitch_rad))]
            # Keep user's explicit pitch first, then soft nearby tilt ONLY if unreachable
            if app == "auto":
                for p_alt in self.cfg_spec.preferred_pitches_deg:
                    if abs(p_alt - pitch_list[0]) > 5.0:
                        pitch_list.append(p_alt)
        elif app == "top":
            pitch_list = [90.0, 75.0, 60.0, 45.0]
        elif app in ("vertical", "plunge"):
            pitch_list = [90.0, 84.0]
        elif app == "side":
            pitch_list = [25.0, 35.0, 15.0, 0.0, 45.0]
        elif app == "front":
            pitch_list = [0.0, 15.0, -10.0, 30.0]
        else:
            pitch_list = list(self.cfg_spec.preferred_pitches_deg)

        do_flip = bool(allow_yaw_flip) if allow_yaw_flip is not None else False
        if yaw_rad is not None:
            y0 = _norm_ang(float(yaw_rad))
            yaw_list = [y0, _norm_ang(y0 + math.pi)] if (do_flip and self.cfg_spec.symmetric_jaw) else [y0]
            if free_roll:
                for extra in (_norm_ang(y0 + 0.5 * math.pi), _norm_ang(y0 - 0.5 * math.pi), side_yaw, _norm_ang(side_yaw + math.pi)):
                    if all(abs(_norm_ang(extra - y)) > 0.2 for y in yaw_list):
                        yaw_list.append(extra)
        else:
            if app == "front":
                yaw_list = [
                    0.0,
                    math.pi,
                    math.radians(-30.0),
                    math.radians(30.0),
                    math.radians(-60.0),
                    math.radians(60.0),
                    side_yaw,
                    _norm_ang(side_yaw + math.pi),
                    math.radians(-90.0),
                    math.radians(90.0),
                ]
            else:
                # Try neutral 0/pi and embodiment-friendly arm-side approach yaw
                yaw_list = [0.0, math.pi, side_yaw, _norm_ang(side_yaw + math.pi), 0.5 * math.pi, -0.5 * math.pi]
                if "omnipicker" in self.robot_config:
                    yaw_list = [side_yaw, _norm_ang(side_yaw + math.pi), math.radians(-90.0), math.radians(90.0), 0.0, math.pi]
            if not self.cfg_spec.symmetric_jaw:
                yaw_list = [y for i, y in enumerate(yaw_list) if i == 0 or y != 0.0]

        best_res = None
        for idx_p, p_deg in enumerate(pitch_list):
            p_rad = math.radians(p_deg)
            if yaw_rad is not None and not free_roll and idx_p == 0:
                yaws_for_pitch = yaw_list[: (2 if (do_flip and self.cfg_spec.symmetric_jaw) else 1)]
            else:
                yaws_for_pitch = yaw_list
            for y_rad in yaws_for_pitch:
                T_cand = self.top_down_pose(arm, p, yaw_rad=y_rad, pitch_rad=p_rad)
                # A new IK branch can displace a safer automatic orientation.
                # Only expand the search for a specifically requested attitude.
                qc, okc, pec, rec = self.solve_ik(
                    arm, T_cand, q0, offset_local=off,
                    bounded=explicit_pitch and yaw_rad is not None and idx_p == 0 and y_rad == yaw_list[0],
                )
                need_pp = (not okc and (idx_p == 0 or idx_p == len(pitch_list) - 1)) or (
                    self.arm_dof == 6 and pec > 0.0035 and idx_p == 0
                )
                if need_pp:
                    max_r = 0.35 if (self.arm_dof == 6 and idx_p == 0) else (0.45 if idx_p == 0 else math.pi / 4)
                    q_pp, ok_pp, pe_pp, re_pp = self.solve_ik_position_priority(
                        arm, p, T_cand[:3, :3], q0, offset_local=off, max_rot_rad=max_r
                    )
                    if (ok_pp and not okc) or (pe_pp < pec - 0.001) or (not okc and pe_pp < pec):
                        qc, okc, pec, rec = q_pp, ok_pp, pe_pp, re_pp
                # Prefer smaller deviation from requested pitch/yaw, closer joints, and natural palm orientation
                dq_cost = 0.002 * float(np.linalg.norm(qc - q0))
                palm_pen = 0.0
                if self.cfg_spec.is_dex_hand and yaw_rad is None:
                    n_palm_w = T_cand[:3, :3] @ self.palm_normal_flange(arm)
                    if app != "front" and float(n_palm_w[2]) > 0.20:
                        palm_pen += 0.006 * float(n_palm_w[2])
                    inward_y = -1.0 if arm == "left" else 1.0
                    if float(n_palm_w[1]) * inward_y < -0.25:
                        palm_pen += 0.003 if p_deg < 75.0 else 0.0005
                pref_pen = (
                    (0.030 * idx_p + 0.0005 * abs(p_deg - pitch_list[0]))
                    if explicit_pitch
                    else (0.001 * idx_p)
                )
                flip_pen = 0.0
                if "omnipicker" in self.robot_config and yaw_rad is not None and abs(_norm_ang(y_rad - float(yaw_rad))) > 1.5:
                    flip_pen = 0.004
                cost = (0.0 if okc else 10.0) + pec + 0.02 * rec + dq_cost + pref_pen + palm_pen + flip_pen
                if best_res is None or cost < best_res[0]:
                    best_res = (cost, qc, pec, rec, okc, p_deg, math.degrees(y_rad))
                if okc and pec < 2.5e-3 and idx_p == 0 and yaw_rad is not None and len(yaws_for_pitch) <= 2:
                    # Check 180-deg symmetric jaw only when explicit yaw requested, otherwise take clean first hit
                    if y_rad == yaws_for_pitch[-1]:
                        break
            early_pe_tol = 5.5e-3 if (explicit_pitch and idx_p == 0) else 3.0e-3
            if best_res is not None and best_res[4] and best_res[2] <= early_pe_tol:
                if yaw_rad is None or idx_p == 0:
                    break

        assert best_res is not None
        _, q_sol, pe_s, re_s, ok_s, p_deg_out, y_deg_out = best_res
        return q_sol, self.fk(arm, q_sol), ok_s, pe_s, re_s, float(p_deg_out), float(y_deg_out)

    # ---- Semantic WBC Torso & Head Solvers (A3) ----

    def torso_arm_base_z(self, q_waist: Sequence[float] | np.ndarray) -> float:
        """Height of `arm_base_link` in `base_link` for a given `q_waist` vector."""
        q = self._q_ref.copy()
        if self.waist_joint_names:
            self._set_joint_vector(q, self.waist_joint_names, q_waist)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        T_base_inv = np.linalg.inv(self.data.oMf[self.base_frame_id].homogeneous)
        fn = "arm_base_link" if self.model.existFrame("arm_base_link") else ("body_link5" if self.model.existFrame("body_link5") else "base_link")
        T_ab = T_base_inv @ self.data.oMf[self.model.getFrameId(fn)].homogeneous
        return float(T_ab[2, 3])

    def solve_torso_waist(
        self,
        q_waist_cur: Sequence[float] | np.ndarray,
        *,
        height_dz: float = 0.0,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        preset: str | None = None,
    ) -> np.ndarray:
        """Solve semantic torso `(height_dz, pitch_deg, yaw_deg)` or preset -> `q_waist` vector."""
        w_dim = int(self.cfg_spec.waist_dim)
        if w_dim <= 0:
            return np.zeros((0,), dtype=np.float64)
        lo, hi = self.waist_bounds
        q_cur = np.clip(np.asarray(q_waist_cur, dtype=np.float64).reshape(w_dim), lo, hi)

        if w_dim == 2:
            # G1_omnipicker: waist_joints = ['idx02_body_joint2' (pitch), 'idx01_body_joint1' (lift)]
            if preset is not None:
                pk = preset.strip().lower()
                presets_g1 = {"stand": [0.0, 0.55], "table": [0.85, 0.40], "crouch": [1.15, 0.20], "low": [1.40, 0.02], "floor": [1.45, 0.0]}
                return np.clip(np.asarray(presets_g1.get(pk, [0.85, 0.40]), dtype=np.float64), lo, hi)
            q_out = q_cur.copy()
            q_out[0] = float(q_cur[0] + math.radians(pitch_deg))
            q_out[1] = float(q_cur[1] + height_dz)
            return np.clip(q_out, lo, hi)

        # G2 (waist_dim == 5): [idx01_RY, idx02_RY, idx03_RY, idx04_RX, idx05_RZ]
        if preset is not None:
            pk = preset.strip().lower()
            presets_g2 = {
                "stand": [0.0, 0.0, 0.0, 0.0, 0.0],
                "upright": [0.0, 0.0, 0.0, 0.0, 0.0],
                "table": [-0.55, 1.10, -0.55, 0.0, 0.0],
                "crouch": [-0.80, 1.60, -0.80, 0.0, 0.0],
                "low": [-0.95, 1.90, -0.95, 0.0, 0.0],
                "floor": [-0.95, 1.90, -0.95, 0.0, 0.0],
            }
            if pk in presets_g2:
                return np.clip(np.asarray(presets_g2[pk], dtype=np.float64), lo, hi)

        z_cur = self.torso_arm_base_z(q_cur)
        z_target = z_cur + float(height_dz)
        pitch_r = math.radians(max(-15.0, min(20.0, float(pitch_deg))))
        yaw_r = math.radians(float(yaw_deg))

        def _make_g2(a: float) -> np.ndarray:
            return np.clip(np.array([-a, 2.0 * a, -a + pitch_r, 0.0, yaw_r], dtype=np.float64), lo, hi)

        # 1D bisection over upright knee/hip bend `a in [0.0, 0.95]` (`a=0` max height, `a=0.95` min safe height)
        a_lo, a_hi = 0.0, 0.95
        for _ in range(18):
            a_mid = 0.5 * (a_lo + a_hi)
            z_mid = self.torso_arm_base_z(_make_g2(a_mid))
            if z_mid > z_target:
                a_lo = a_mid
            else:
                a_hi = a_mid
        return _make_g2(0.5 * (a_lo + a_hi))

    def solve_head_look_at(
        self,
        xyz: Sequence[float] | np.ndarray,
        snap: Snapshot | None = None,
    ) -> np.ndarray:
        """Compute `q_head` pointing head camera toward `xyz` (in `base_link`)."""
        h_dim = int(self.cfg_spec.head_dim)
        if h_dim <= 0:
            return np.zeros((0,), dtype=np.float64)
        lo, hi = self.head_bounds
        if snap is not None:
            self.update_reference_joints(snap)

        q_zero = self._q_ref.copy()
        self._set_joint_vector(q_zero, self.head_joint_names, np.zeros(h_dim, dtype=np.float64))
        pin.forwardKinematics(self.model, self.data, q_zero)
        pin.updateFramePlacements(self.model, self.data)
        T_base_inv = np.linalg.inv(self.data.oMf[self.base_frame_id].homogeneous)
        if h_dim == 2 and self.model.existFrame("head_link1"):
            ref_name = "head_link1"
            head_name = "head_link2" if self.model.existFrame("head_link2") else "head_link1"
        else:
            ref_name = "body_link5" if self.model.existFrame("body_link5") else ("body_link2" if self.model.existFrame("body_link2") else "base_link")
            head_name = "head_link3" if self.model.existFrame("head_link3") else ("head_link2" if self.model.existFrame("head_link2") else ref_name)
        T_torso_b = T_base_inv @ self.data.oMf[self.model.getFrameId(ref_name)].homogeneous
        T_head_b = T_base_inv @ self.data.oMf[self.model.getFrameId(head_name)].homogeneous

        p_tgt = np.asarray(xyz, dtype=np.float64).reshape(3)
        v_b = p_tgt - T_head_b[:3, 3]
        v_torso = T_torso_b[:3, :3].T @ v_b
        pan = math.atan2(float(v_torso[1]), max(float(v_torso[0]), 0.05))
        horiz = max(math.hypot(float(v_torso[0]), float(v_torso[1])), 0.05)
        pitch_down = math.atan2(-float(v_torso[2]), horiz)

        if h_dim == 3:
            # G2: [idx11_RZ (pan), idx12_RX (roll=0), idx13_RY (pitch down positive)]
            q_h = np.array([pan, 0.0, pitch_down], dtype=np.float64)
        elif h_dim == 2:
            # G1: [idx11_RZ (pan), idx12_RZ (pitch down positive)]
            q_h = np.array([pan, pitch_down], dtype=np.float64)
        else:
            q_h = np.zeros(h_dim, dtype=np.float64)
        return np.clip(q_h, lo, hi)

    # ---- Gripper & Wuji Hand Conversions ----

    def coerce_effector_cmd(self, arm: str, val: Any) -> np.ndarray:
        """Convert high-level openness `0..1`, preset string, or raw effector vector to wire values."""
        if self.cfg_spec.is_dex_hand:
            return self._wuji_effector_cmd(arm, val)

        if isinstance(val, (list, tuple, np.ndarray)):
            arr = np.asarray(val, dtype=np.float64).reshape(-1)
            val = float(arr[0])

        if isinstance(val, str):
            k = val.strip().lower()
            if k in ("open", "release"):
                open_frac = 1.0
            elif k in ("close", "closed", "grasp", "grab", "pinch", "power"):
                open_frac = 0.0
            else:
                open_frac = float(k)
        elif isinstance(val, bool):
            open_frac = 1.0 if val else 0.0
        else:
            open_frac = float(val)

        open_frac = max(0.0, min(1.0, open_frac))
        wire = float(self.cfg_spec.wire_closed + open_frac * (self.cfg_spec.wire_open - self.cfg_spec.wire_closed))
        return np.array([wire], dtype=np.float64)

    def build_wuji_hand_pose(
        self,
        arm: str,
        val: Any = None,
        *,
        curl: float | None = None,
        thumb: Any = None,
        index: Any = None,
        middle: Any = None,
        ring: Any = None,
        pinky: Any = None,
        spread: float | None = None,
        base_q20: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Build 20-DoF Wuji finger vector (`curl` & per-finger kwargs: `0.0=open..1.0=closed`; `val` scalar: `0.0=close..1.0=open`)."""
        lo, hi = self.hand_bounds[arm]
        if val is not None:
            q20 = self._wuji_base_from_val(arm, val)
        elif curl is not None:
            c_frac = max(0.0, min(1.0, float(curl)))
            q20 = np.clip(WUJI_OPEN_20 + c_frac * (WUJI_POWER_20 - WUJI_OPEN_20), lo, hi)
        elif base_q20 is not None:
            q20 = np.asarray(base_q20, dtype=np.float64).reshape(20).copy()
        else:
            q20 = WUJI_OPEN_20.copy()

        overrides = {"thumb": thumb, "index": index, "middle": middle, "ring": ring, "pinky": pinky}
        for fname, spec in overrides.items():
            if spec is None:
                continue
            sl = WUJI_FINGER_SLICES[fname]
            j_open = np.array(WUJI_OPEN_CURL_VALS[fname], dtype=np.float64)
            j_close = np.array(WUJI_CLOSED_CURL_VALS[fname], dtype=np.float64)
            if isinstance(spec, (list, tuple, np.ndarray)):
                arr = np.asarray(spec, dtype=np.float64).reshape(-1)
                if arr.size == 4:
                    q20[sl] = arr
                elif arr.size == 2 and fname == "thumb":
                    curl, opp = max(0.0, min(1.0, float(arr[0]))), max(0.0, min(1.0, float(arr[1])))
                    vec = j_open + curl * (j_close - j_open)
                    vec[1] = 0.0 + opp * 0.75
                    q20[sl] = vec
                elif arr.size == 2:
                    curl, abd = max(0.0, min(1.0, float(arr[0]))), float(arr[1])
                    vec = j_open + curl * (j_close - j_open)
                    vec[1] = abd
                    q20[sl] = vec
                else:
                    raise ValueError(f"Invalid finger spec for {fname}: {spec!r}")
            else:
                if isinstance(spec, str):
                    sk = spec.strip().lower()
                    curl = 0.0 if sk in ("open", "extended", "straight") else (1.0 if sk in ("close", "closed", "flex", "curl", "tuck") else max(0.0, min(1.0, float(sk))))
                else:
                    # float 0.0 = straight/open, 1.0 = flexed/closed (matching curl intuition)
                    curl = max(0.0, min(1.0, float(spec)))
                q20[sl] = j_open + curl * (j_close - j_open)

        if spread is not None:
            sp = max(-0.35, min(0.35, float(spread)))
            abd_vals = np.array([-sp, 0.0, sp, max(-0.35, min(0.35, 1.4 * sp))], dtype=np.float64)
            if str(arm).strip().lower() == "left":
                abd_vals = -abd_vals
            q20[list(_WUJI_FINGER_ABD_IDX)] = abd_vals

        return np.clip(q20, lo, hi)

    def _wuji_base_from_val(self, arm: str, val: Any) -> np.ndarray:
        lo, hi = self.hand_bounds[arm]
        if isinstance(val, (list, tuple, np.ndarray)):
            arr = np.asarray(val, dtype=np.float64).reshape(-1)
            if arr.size == self.eff_dim:
                return np.clip(arr, lo, hi)
            if arr.size == 1:
                val = float(arr[0])
            else:
                raise ValueError(f"Wuji effector expects scalar/preset or {self.eff_dim}-DoF vector, got {arr.size}")

        if isinstance(val, str):
            k = val.strip().lower()
            preset_map = {
                "open": WUJI_OPEN_20,
                "release": WUJI_OPEN_20,
                "pinch": WUJI_PINCH_20,
                "pinch_ready": WUJI_PINCH_READY_20,
                "pre_pinch": WUJI_PINCH_READY_20,
                "tripod": WUJI_TRIPOD_20,
                "scoop": WUJI_SCOOP_20,
                "oppose_ready": WUJI_OPPOSE_READY_20,
                "oppose_open": WUJI_OPPOSE_READY_20,
                "oppose_wide": WUJI_OPPOSE_WIDE_20,
                "oppose_close": WUJI_OPPOSE_CLOSE_20,
                "close": WUJI_POWER_20,
                "closed": WUJI_POWER_20,
                "grasp": WUJI_POWER_20,
                "grab": WUJI_POWER_20,
                "power": WUJI_POWER_20,
            }
            if k in preset_map:
                return np.clip(_mirror_wuji_abduction_for_arm(arm, preset_map[k]), lo, hi)
            open_frac = max(0.0, min(1.0, float(k)))
        elif isinstance(val, bool):
            open_frac = 1.0 if val else 0.0
        else:
            open_frac = max(0.0, min(1.0, float(val)))

        q20 = WUJI_POWER_20 + open_frac * (WUJI_OPEN_20 - WUJI_POWER_20)
        return np.clip(q20, lo, hi)

    def _wuji_effector_cmd(self, arm: str, val: Any) -> np.ndarray:
        return self._wuji_base_from_val(arm, val)

    def _hand_contact_frame(self, arm: str, frame_name: str) -> str | None:
        """Prefer the URDF contact frame; older descriptions only have the distal joint."""
        prefix = f"hand_{arm[0]}_"
        if frame_name == "palm":
            return prefix + "base_link"
        finger = frame_name.removesuffix("_tip")
        if not frame_name.endswith("_tip") or finger not in WUJI_FINGER_SLICES:
            return None
        pad = prefix + finger + "_pad_link"
        return pad if self.model.existFrame(pad) else prefix + finger + "_link4"

    def finger_tips_fk(
        self,
        arm: str,
        q_arm: Sequence[float] | np.ndarray,
        q_hand20: Sequence[float] | np.ndarray | None = None,
        *,
        q_waist: Sequence[float] | np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Measured pad positions or estimated inner jaw tips, expressed in base_link."""
        if not self.cfg_spec.is_dex_hand:
            pose = self.fk(arm, q_arm, offset_local=self.tip_offset_xyz, q_waist=q_waist)
            if q_hand20 is None:
                return {}  # no observed gap
            gap = self.gap_for_open_frac(self.wire_to_open_frac(arm, q_hand20))
            half = 0.5 * gap * (pose[:3, :3] @ self.u_jaw)
            return {"jaw_minus": pose[:3, 3] - half, "jaw_plus": pose[:3, 3] + half}
        q = self._build_q(arm, q_arm, q_waist=q_waist)
        if self.cfg_spec.is_dex_hand and q_hand20 is not None:
            self._set_joint_vector(q, self.gripper_joint_names[arm], q_hand20)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        T_base_inv = np.linalg.inv(self.data.oMf[self.base_frame_id].homogeneous)
        out: dict[str, np.ndarray] = {}
        for k in ("palm", *(f"{name}_tip" for name in WUJI_FINGER_SLICES)):
            fn = self._hand_contact_frame(arm, k)
            if fn is not None and self.model.existFrame(fn):
                p_b = (T_base_inv @ self.data.oMf[self.model.getFrameId(fn)].homogeneous)[:3, 3]
                out[k] = np.asarray(p_b, dtype=np.float64).copy()
        return out

    def finger_tips_xyz(
        self,
        arm: str,
        q_arm: Sequence[float] | np.ndarray,
        q_hand20: Sequence[float] | np.ndarray | None = None,
        *,
        q_waist: Sequence[float] | np.ndarray | None = None,
    ) -> dict[str, list[float]]:
        """Return world (`base_link`) rounded 3D coordinates for palm and all 5 Wuji fingertips."""
        return {
            k: [round(float(x), 5) for x in v]
            for k, v in self.finger_tips_fk(arm, q_arm, q_hand20, q_waist=q_waist).items()
        }

    def solve_opposition_pose(
        self,
        arm: str,
        thumb_target_xyz: Sequence[float] | np.ndarray,
        finger_target_xyz: Sequence[float] | np.ndarray,
        q_seed: Sequence[float] | np.ndarray,
        *,
        approach_axis: Sequence[float] | np.ndarray | None = None,
        finger: str = "index",
        insert_depth_m: float = 0.0,
        allow_swap: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, bool, float]:
        """Solve 7-DoF arm + 20-DoF Wuji opposition hand pose placing `thumb_tip` and `finger_tip` onto two distinct 3D targets."""
        if not self.cfg_spec.is_dex_hand:
            raise ValueError("solve_opposition_pose requires a dexterous hand embodiment")
        f_key = f"{str(finger).strip().lower().replace('_tip', '')}_tip"
        if f_key not in ("index_tip", "middle_tip"):
            raise ValueError(f"Unsupported opposing finger {finger!r}; expected 'index' or 'middle'")

        p_a_in = np.asarray(thumb_target_xyz, dtype=np.float64).reshape(3)
        p_b_in = np.asarray(finger_target_xyz, dtype=np.float64).reshape(3)
        d_pair = float(np.linalg.norm(p_b_in - p_a_in))
        if d_pair < 0.008:
            raise ValueError("thumb_target_xyz and finger_target_xyz must be distinct (>= 8mm apart)")
        q0 = self.clamp_q(arm, q_seed)
        lo_h, hi_h = self.hand_bounds[arm]

        # 1. Pick opposition hand aperture whose thumb<->finger spacing best matches target separation
        T_fl0 = self.fk(arm, q0)
        R_fl0_inv = T_fl0[:3, :3].T
        p_fl0 = T_fl0[:3, 3]
        op_wide = self._wuji_base_from_val(arm, "oppose_wide")
        op_ready = self._wuji_base_from_val(arm, "oppose_ready")
        op_close = self._wuji_base_from_val(arm, "oppose_close")
        best_hand = op_ready.copy()
        best_gap_diff = 1e9
        cands_h = [op_wide.copy(), op_ready.copy()]
        for alpha in (0.15, 0.30, 0.45, 0.60, 0.75):
            cands_h.append(op_wide + alpha * (op_close - op_wide))
        for qh_c in cands_h:
            qh_cl = np.clip(qh_c, lo_h, hi_h)
            tips_c = self.finger_tips_fk(arm, q0, qh_cl)
            d_c = float(np.linalg.norm(tips_c[f_key] - tips_c["thumb_tip"]))
            if abs(d_c - d_pair) < best_gap_diff:
                best_gap_diff = abs(d_c - d_pair)
                best_hand = qh_cl

        # Pad spacing is not monotonic in curl. Refine just the opposing digits
        # around the closest seed, without moving the other fingers or wrist.
        if best_gap_diff > 0.001:
            pair_idx = np.r_[WUJI_FINGER_SLICES["thumb"], WUJI_FINGER_SLICES[f_key.removesuffix("_tip")]]
            seed = best_hand[pair_idx]

            def aperture_error(x: np.ndarray) -> np.ndarray:
                h = best_hand.copy()
                h[pair_idx] = x
                tips = self.finger_tips_fk(arm, q0, h)
                err = np.linalg.norm(tips[f_key] - tips["thumb_tip"]) - d_pair
                return np.r_[err, 0.003 * (x - seed)]

            lo_p, hi_p = lo_h[pair_idx], hi_h[pair_idx]
            seed_cl = np.clip(np.asarray(seed, dtype=np.float64), lo_p, hi_p)
            fit = least_squares(aperture_error, seed_cl, bounds=(lo_p, hi_p), max_nfev=15)
            if abs(fit.fun[0]) < best_gap_diff:
                best_hand[pair_idx] = fit.x

        tips_fl = {
            k: R_fl0_inv @ (v - p_fl0)
            for k, v in self.finger_tips_fk(arm, q0, best_hand).items()
        }
        p_th_fl = tips_fl["thumb_tip"]
        p_fg_fl = tips_fl[f_key]
        p_mid_fl = 0.5 * (p_th_fl + p_fg_fl)
        u_pair_fl = p_fg_fl - p_th_fl
        u_pair_fl /= max(float(np.linalg.norm(u_pair_fl)), 1e-9)
        u_fwd_fl = p_mid_fl - tips_fl["palm"]
        u_fwd_fl = u_fwd_fl - float(np.dot(u_fwd_fl, u_pair_fl)) * u_pair_fl
        u_fwd_fl /= max(float(np.linalg.norm(u_fwd_fl)), 1e-9)
        u_ortho_fl = np.cross(u_pair_fl, u_fwd_fl)
        R_local_basis = np.column_stack([u_pair_fl, u_fwd_fl, u_ortho_fl])

        pairings = [(p_a_in, p_b_in, 0.0)]
        if allow_swap:
            # Biomechanical pronation/supination fallback when unswapped ordering twists forearm >180 deg
            pairings.append((p_b_in, p_a_in, 0.004))

        best_sol: tuple[float, np.ndarray, bool, float] | None = None
        for p_th_t, p_fg_t, swap_pen in pairings:
            u_pair_w = (p_fg_t - p_th_t) / d_pair
            cand_dirs: list[np.ndarray] = []
            if approach_axis is not None:
                ax_in = np.asarray(approach_axis, dtype=np.float64).reshape(3)
                ax_in /= max(float(np.linalg.norm(ax_in)), 1e-9)
                ax_orth = ax_in - float(np.dot(ax_in, u_pair_w)) * u_pair_w
                if float(np.linalg.norm(ax_orth)) > 0.15:
                    ax_orth /= float(np.linalg.norm(ax_orth))
                    for tilt_deg in (0.0, 15.0, -15.0, 30.0, -30.0, 50.0, -50.0):
                        cand_dirs.append(Rotation.from_rotvec(math.radians(tilt_deg) * u_pair_w).as_matrix() @ ax_orth)
            if not cand_dirs:
                base_down = np.array([0.35, 0.0, -0.9367], dtype=np.float64)
                bd_orth = base_down - float(np.dot(base_down, u_pair_w)) * u_pair_w
                if float(np.linalg.norm(bd_orth)) < 0.15:
                    bd_orth = np.array([1.0, 0.0, 0.0], dtype=np.float64) - float(u_pair_w[0]) * u_pair_w
                bd_orth /= max(float(np.linalg.norm(bd_orth)), 1e-9)
                for tilt_deg in (0.0, 20.0, -20.0, 40.0, -40.0, 60.0, -60.0):
                    d_try = Rotation.from_rotvec(math.radians(tilt_deg) * u_pair_w).as_matrix() @ bd_orth
                    if float(d_try[2]) <= 0.15:
                        cand_dirs.append(d_try)

            for idx_d, d_fwd_w in enumerate(cand_dirs):
                u_ortho_w = np.cross(u_pair_w, d_fwd_w)
                u_ortho_w /= max(float(np.linalg.norm(u_ortho_w)), 1e-9)
                R_world_basis = np.column_stack([u_pair_w, d_fwd_w, u_ortho_w])
                R_fl_des = R_world_basis @ R_local_basis.T
                p_mid_w = 0.5 * (p_th_t + p_fg_t) + float(insert_depth_m) * d_fwd_w
                T_mid_des = np.eye(4, dtype=np.float64)
                T_mid_des[:3, :3] = R_fl_des
                T_mid_des[:3, 3] = p_mid_w

                q_c, ok_c, pe_c, re_c = self.solve_ik(arm, T_mid_des, q0, offset_local=p_mid_fl)
                if not ok_c:
                    q_c, ok_c, pe_c, re_c = self.solve_ik_position_priority(
                        arm, p_mid_w, R_fl_des, q0, offset_local=p_mid_fl, max_rot_rad=0.35
                    )
                tips_act = self.finger_tips_fk(arm, q_c, best_hand)
                p_th_exp = p_th_t + float(insert_depth_m) * d_fwd_w
                p_fg_exp = p_fg_t + float(insert_depth_m) * d_fwd_w
                err_th = float(np.linalg.norm(tips_act["thumb_tip"] - p_th_exp))
                err_fg = float(np.linalg.norm(tips_act[f_key] - p_fg_exp))
                tip_err = max(err_th, err_fg)
                ok_pair = bool(ok_c and tip_err <= 0.018)
                cost = (
                    (0.0 if ok_pair else 5.0)
                    + tip_err
                    + 0.02 * re_c
                    + 0.002 * float(np.linalg.norm(q_c - q0))
                    + 0.002 * idx_d
                    + swap_pen
                )
                if best_sol is None or cost < best_sol[0]:
                    best_sol = (cost, q_c, ok_pair, tip_err)
                if ok_pair and tip_err < 0.010 and idx_d == 0 and swap_pen == 0.0:
                    break
            if best_sol is not None and best_sol[2] and best_sol[3] < 0.012 and swap_pen == 0.0:
                break

        assert best_sol is not None
        _, q_best, ok_best, err_best = best_sol
        return q_best, best_hand, ok_best, err_best

    def finger_links_xyz(
        self,
        arm: str,
        q_arm: Sequence[float] | np.ndarray,
        q_hand20: Sequence[float] | np.ndarray | None = None,
        *,
        include_pad: bool = False,
        q_waist: Sequence[float] | np.ndarray | None = None,
    ) -> dict[str, dict[str, list[float]]]:
        """Finger joint origins in base_link. With include_pad, append the URDF contact point where available."""
        q = self._build_q(arm, q_arm, q_waist=q_waist)
        if self.cfg_spec.is_dex_hand and q_hand20 is not None:
            self._set_joint_vector(q, self.gripper_joint_names[arm], q_hand20)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        T_base_inv = np.linalg.inv(self.data.oMf[self.base_frame_id].homogeneous)
        side_ch = "l" if arm == "left" else "r"
        out: dict[str, dict[str, list[float]]] = {}
        palm_fn = f"hand_{side_ch}_base_link"
        if self.model.existFrame(palm_fn):
            p_p = (T_base_inv @ self.data.oMf[self.model.getFrameId(palm_fn)].homogeneous)[:3, 3]
            out["palm"] = {"base": [round(float(x), 5) for x in p_p]}
        for fname in ("thumb", "index", "middle", "ring", "pinky"):
            seg: dict[str, list[float]] = {}
            for j in (2, 3, 4):
                fn = f"hand_{side_ch}_{fname}_link{j}"
                if self.model.existFrame(fn):
                    p_l = (T_base_inv @ self.data.oMf[self.model.getFrameId(fn)].homogeneous)[:3, 3]
                    seg[f"link{j}"] = [round(float(x), 5) for x in p_l]
            pad = f"hand_{side_ch}_{fname}_pad_link"
            if include_pad and self.model.existFrame(pad):
                p_pad = (T_base_inv @ self.data.oMf[self.model.getFrameId(pad)].homogeneous)[:3, 3]
                seg["pad"] = [round(float(x), 5) for x in p_pad]
            if seg:
                out[fname] = seg
        return out

    def finger_array(
        self, arm: str, q_arm: Sequence[float], q_hand20: Sequence[float] | None = None,
        *, q_waist: Sequence[float] | None = None, local: bool = False,
    ) -> np.ndarray:
        """(5,4,3), thumb through pinky × (link2,link3,link4,pad) × XYZ. Unknown frames are NaN."""
        if not self.cfg_spec.is_dex_hand:
            raise ValueError('Use finger_tips_xyz for a parallel gripper')
        links = self.finger_links_xyz(arm, q_arm, q_hand20, include_pad=True, q_waist=q_waist)
        pts = np.array([[links.get(d, {}).get(k, [np.nan] * 3) for k in ('link2', 'link3', 'link4', 'pad')]
                        for d in ('thumb', 'index', 'middle', 'ring', 'pinky')], dtype=np.float64)
        if local:
            pose = self.fk(arm, q_arm, q_waist=q_waist)
            pts = (pts - pose[:3, 3]) @ pose[:3, :3]
        return pts

    def hand_frame_offset(
        self,
        arm: str,
        frame_name: str,
        q_hand20: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute flange-local 3D offset for Wuji finger frames (`palm`, `pinch`, `thumb_tip`, `index_tip`, `middle_tip`)."""
        if not self.cfg_spec.is_dex_hand:
            return self.grasp_offset_xyz.copy()
        fk_n = str(frame_name).strip().lower()
        q = self._q_ref.copy()
        if fk_n in ("pinch", "pinch_center"):
            qh_ref = (
                q_hand20
                if (q_hand20 is not None and self.wire_to_open_frac(arm, q_hand20) < 0.55)
                else self._wuji_base_from_val(arm, "pinch")
            )
            th_name = self._hand_contact_frame(arm, "thumb_tip")
            ix_name = self._hand_contact_frame(arm, "index_tip")
            if th_name and ix_name and self.model.existFrame(th_name) and self.model.existFrame(ix_name):
                self._set_joint_vector(q, self.gripper_joint_names[arm], qh_ref)
                pin.forwardKinematics(self.model, self.data, q)
                pin.updateFramePlacements(self.model, self.data)
                T_fl_inv = np.linalg.inv(self.data.oMf[self.flange_frame_id[arm]].homogeneous)
                p_th = (T_fl_inv @ self.data.oMf[self.model.getFrameId(th_name)].homogeneous)[:3, 3]
                p_ix = (T_fl_inv @ self.data.oMf[self.model.getFrameId(ix_name)].homogeneous)[:3, 3]
                return np.asarray(0.5 * (p_th + p_ix), dtype=np.float64).reshape(3)
            return self.grasp_offset_xyz.copy()
        link_name = self._hand_contact_frame(arm, fk_n)
        if link_name is None or not self.model.existFrame(link_name):
            return self.grasp_offset_xyz.copy()
        if q_hand20 is not None:
            self._set_joint_vector(q, self.gripper_joint_names[arm], q_hand20)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        T_fl_inv = np.linalg.inv(self.data.oMf[self.flange_frame_id[arm]].homogeneous)
        p_loc = (T_fl_inv @ self.data.oMf[self.model.getFrameId(link_name)].homogeneous)[:3, 3]
        return np.asarray(p_loc, dtype=np.float64).reshape(3)

    def wire_to_open_frac(self, arm: str, wire_vec: Sequence[float] | np.ndarray) -> float:
        """Convert raw wire effector state to normalized openness `0.0` (closed) .. `1.0` (open)."""
        arr = np.asarray(wire_vec, dtype=np.float64).reshape(-1)
        if arr.size == 0:
            return 1.0
        if self.cfg_spec.is_dex_hand:
            # Ring and little fingers may already be tucked at a wide pinch.
            # Vote per opposition digit, ignoring abduction and inactive fingers.
            curl_idx = [0, 2, 3, 4, 6, 7, 8, 10, 11]
            if arr.size < 20:
                return 1.0
            cur = arr[curl_idx]
            op = WUJI_OPEN_20[curl_idx]
            cl = WUJI_POWER_20[curl_idx]
            denom = np.maximum(np.abs(cl - op), 1e-4)
            fracs = 1.0 - np.abs(cur - op) / denom
            return float(np.clip(np.median(np.median(fracs.reshape(3, 3), axis=1)), 0.0, 1.0))

        span = float(self.cfg_spec.wire_open - self.cfg_spec.wire_closed)
        if abs(span) < 1e-6:
            return 1.0
        return float(np.clip((float(arr[0]) - self.cfg_spec.wire_closed) / span, 0.0, 1.0))

    def gap_for_open_frac(self, open_frac: float) -> float:
        return float(np.clip(float(open_frac), 0.0, 1.0)) * self.jaw_max_m

    def open_frac_for_gap(self, gap_m: float) -> float:
        return float(np.clip(float(gap_m) / max(self.jaw_max_m, 1e-4), 0.0, 1.0))

    # ---- Observation Decoding & Self-Masking ----

    def decode_arms(
        self,
        arm_joints: Sequence[float],
        grippers: Sequence[float],
        waist: Sequence[float],
        head: Sequence[float],
    ) -> dict[str, ArmState]:
        """Compute left/right `ArmState` (flange, grasp, tip, grip) from raw state arrays."""
        self._set_joint_vector(self._q_ref, self.waist_joint_names, waist or [])
        self._set_joint_vector(self._q_ref, self.head_joint_names, head or [])
        aj = np.asarray(arm_joints, dtype=np.float64)
        gr = np.asarray(grippers, dtype=np.float64)
        n_arm = self.arm_dof
        n_half = gr.size // 2

        out: dict[str, ArmState] = {}
        for idx, arm in enumerate(ARMS):
            q_a = aj[idx * n_arm : (idx + 1) * n_arm] if aj.size >= (idx + 1) * n_arm else np.zeros(n_arm)
            for iq, v in zip(self.arm_q_idx[arm], q_a):
                self._q_ref[iq] = float(v)
            raw_eff = (
                gr[idx * n_half : (idx + 1) * n_half].copy()
                if n_half > 0
                else np.array([self.cfg_spec.wire_open], dtype=np.float64)
            )
            if self.cfg_spec.is_dex_hand:
                self._set_joint_vector(self._q_ref, self.gripper_joint_names[arm], raw_eff)
            T_fl = self.fk(arm, q_a)
            T_gr = T_fl.copy()
            T_gr[:3, 3] = T_fl[:3, 3] + T_fl[:3, :3] @ self.grasp_offset_xyz
            T_tp = T_fl.copy()
            T_tp[:3, 3] = T_fl[:3, 3] + T_fl[:3, :3] @ self.tip_offset_xyz
            out[arm] = ArmState(
                joints=q_a.copy(),
                flange=T_fl,
                grasp=T_gr,
                tip=T_tp,
                grip=self.wire_to_open_frac(arm, raw_eff),
                raw_effector=raw_eff,
                finger_tips=self.finger_tips_fk(arm, q_a, raw_eff),
            )
        return out

    def fk_link(self, link_name: str, snap: Snapshot | None = None) -> np.ndarray | None:
        """Compute 4x4 SE(3) pose of URDF frame `link_name` in `base_link`."""
        if snap is not None:
            self.update_reference_joints(snap)
            for arm in ARMS:
                g_names = self.gripper_joint_names.get(arm) or []
                raw_e = snap.arms[arm].raw_effector
                if g_names and raw_e.size == len(g_names):
                    self._set_joint_vector(self._q_ref, g_names, raw_e)
        if not self.model.existFrame(link_name):
            return None
        pin.forwardKinematics(self.model, self.data, self._q_ref)
        pin.updateFramePlacements(self.model, self.data)
        T_base = self.data.oMf[self.base_frame_id].homogeneous
        T_link = self.data.oMf[self.model.getFrameId(link_name)].homogeneous
        return np.linalg.inv(T_base) @ T_link

    def cameras_for(self, snap: Snapshot) -> dict[str, CameraModel]:
        """Return calibrated `CameraModel` objects for all cameras with `available == True`."""
        models: dict[str, CameraModel] = {}
        for name, cal in snap.calibrations.items():
            cn = canon_cam_name(name)
            if isinstance(cal, dict) and cal.get("available") is True:
                try:
                    models[cn] = CameraModel(cn, cal)
                except Exception:
                    pass
        return models

    def all_cameras_for(self, snap: Snapshot) -> dict[str, CameraModel]:
        """Return live calibrated cameras PLUS Pinocchio-FK mounts for RGB-only uncalibrated cameras."""
        models = dict(self.cameras_for(snap))
        is_mujoco = str(getattr(snap, "runtime", "") or "").strip().lower() == "mujoco"
        is_mujoco_opengl = False
        if is_mujoco:
            ref_img = snap.images.get("left_wrist")
            if ref_img is None:
                ref_img = snap.images.get("right_wrist")
            if ref_img is None:
                ref_img = snap.images.get("head")
            if isinstance(ref_img, np.ndarray) and ref_img.ndim == 3 and ref_img.shape[2] >= 3 and ref_img.size > 0:
                is_mujoco_opengl = bool(float(np.mean(np.all(ref_img[:, :, :3] <= 2, axis=-1))) > 0.12)
            else:
                is_mujoco_opengl = True
        for cname in ("head", "left_wrist", "right_wrist"):
            if cname in models or cname not in snap.images:
                continue
            spec_m = FALLBACK_CAMERA_MOUNTS.get((self.robot_config, cname))
            if spec_m is None:
                continue
            T_base_link = self.fk_link(spec_m["link"], snap=snap)
            if T_base_link is None:
                continue
            img = snap.images[cname]
            img_h, img_w = int(img.shape[0]), int(img.shape[1])
            intr = spec_m
            if (img_w, img_h) == (1280, 1056) and "mujoco_pinhole" in spec_m:
                intr = spec_m["mujoco_pinhole"]
            sx = float(img_w) / float(intr["width"])
            sy = float(img_h) / float(intr["height"])
            fx_val = float(intr["fx"]) * sx
            fy_val = float(intr["fy"]) * sy
            cx_val = float(intr["cx"]) * sx
            cy_val = float(intr["cy"]) * sy
            if is_mujoco_opengl:
                # MuJoCo Renderer treats frustum_width as half-width -> effective horizontal fx is 0.5*fx.
                fx_val = 0.5 * fx_val
                cx_val = 0.5 * (0.5 * float(img_w) + cx_val)
            T_bo = T_base_link @ np.asarray(spec_m["T_link_opt"], dtype=np.float64)
            cal_fb: dict[str, Any] = {
                "width": img_w,
                "height": img_h,
                "fx": fx_val,
                "fy": fy_val,
                "cx": cx_val,
                "cy": cy_val,
                "optical_to_frame": T_bo,
                "available": False,
                "from_calibration": False,
                "distortion_model": intr.get("distortion_model", "pinhole"),
            }
            if is_mujoco and (not is_mujoco_opengl) and intr.get("mujoco_isaac_dist_coeffs") is not None:
                cal_fb["dist_coeffs"] = intr["mujoco_isaac_dist_coeffs"]
            elif intr.get("dist_coeffs") is not None:
                cal_fb["dist_coeffs"] = intr["dist_coeffs"]
            try:
                models[cname] = CameraModel(cname, cal_fb)
            except Exception:
                pass
        return models

    def arm_chain_spheres(
        self,
        arm: str,
        q_arm: Sequence[float] | np.ndarray,
        *,
        q_waist: Sequence[float] | np.ndarray | None = None,
    ) -> list[tuple[np.ndarray, float]]:
        """Return `(center_in_base_link, radius_m)` bounding spheres covering arm links + gripper."""
        q = self._build_q(arm, q_arm, q_waist=q_waist)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        T_base_inv = np.linalg.inv(self.data.oMf[self.base_frame_id].homogeneous)

        pts_r: list[tuple[np.ndarray, float]] = []
        prev_p: np.ndarray | None = None
        for iq_idx, jn in enumerate(self.arm_joint_names[arm]):
            jid = self.model.getJointId(jn)
            T_j = T_base_inv @ self.data.oMi[jid].homogeneous
            p_j = T_j[:3, 3]
            rad = 0.065 if iq_idx < 4 else 0.055
            pts_r.append((p_j, rad))
            if prev_p is not None and float(np.linalg.norm(p_j - prev_p)) > 0.04:
                pts_r.append((0.5 * (prev_p + p_j), rad))
            prev_p = p_j

        T_fl = T_base_inv @ self.data.oMf[self.flange_frame_id[arm]].homogeneous
        for frac, rad in ((0.0, 0.060), (0.45, 0.065), (0.90, 0.060)):
            c = T_fl[:3, 3] + T_fl[:3, :3] @ (frac * self.tip_offset_xyz)
            pts_r.append((c, rad))
        return pts_r

    def self_mask_spheres(
        self,
        arm: str,
        q_arm: Sequence[float] | np.ndarray,
        *,
        snap: Snapshot | None = None,
        q_waist: Sequence[float] | np.ndarray | None = None,
    ) -> list[tuple[np.ndarray, float]]:
        """Dense URDF self-exclusion spheres (<=3.5cm spacing) for depth/mask filtering only."""
        q = self._build_q(arm, q_arm, q_waist=q_waist)
        if snap is not None and arm in snap.arms:
            g_names = self.gripper_joint_names.get(arm) or []
            raw_e = snap.arms[arm].raw_effector
            if g_names and raw_e.size == len(g_names):
                self._set_joint_vector(q, g_names, raw_e)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        T_base_inv = np.linalg.inv(self.data.oMf[self.base_frame_id].homogeneous)

        anchors: list[tuple[np.ndarray, float]] = []
        for iq_idx, jn in enumerate(self.arm_joint_names[arm]):
            jid = self.model.getJointId(jn)
            p_j = (T_base_inv @ self.data.oMi[jid].homogeneous)[:3, 3]
            anchors.append((p_j, 0.068 if iq_idx < 4 else 0.058))
        T_fl = T_base_inv @ self.data.oMf[self.flange_frame_id[arm]].homogeneous
        anchors.append((T_fl[:3, 3], 0.060))
        anchors.append((T_fl[:3, 3] + T_fl[:3, :3] @ self.tip_offset_xyz, 0.060))

        spheres: list[tuple[np.ndarray, float]] = []
        for idx, (p_curr, r_curr) in enumerate(anchors):
            if idx == 0:
                spheres.append((p_curr, r_curr))
                continue
            p_prev, r_prev = anchors[idx - 1]
            dist = float(np.linalg.norm(p_curr - p_prev))
            n_seg = max(1, int(math.ceil(dist / 0.035)))
            for s_i in range(1, n_seg + 1):
                u = float(s_i) / float(n_seg)
                spheres.append(((1.0 - u) * p_prev + u * p_curr, max(r_prev, r_curr)))

        if "omnipicker" in self.robot_config:
            side = "l" if arm == "left" else "r"
            omni_frames: list[tuple[str, float]] = [(f"gripper_{side}_base_link", 0.072)]
            for grp in ("inner", "outer"):
                for k_i in (1, 2, 3, 4):
                    omni_frames.append((f"gripper_{side}_{grp}_link{k_i}", 0.055))
            for fn, rad_f in omni_frames:
                if self.model.existFrame(fn):
                    p_f = (T_base_inv @ self.data.oMf[self.model.getFrameId(fn)].homogeneous)[:3, 3]
                    spheres.append((p_f, rad_f))
            wc_mount = FALLBACK_CAMERA_MOUNTS.get((self.robot_config, f"{arm}_wrist"))
            if wc_mount is not None and self.model.existFrame(wc_mount["link"]):
                T_wc_link = T_base_inv @ self.data.oMf[self.model.getFrameId(wc_mount["link"])].homogeneous
                p_cam_h = (T_wc_link @ np.asarray(wc_mount["T_link_opt"], dtype=np.float64))[:3, 3]
                spheres.append((p_cam_h, 0.070))
        return spheres

    def render_robot_mask(
        self,
        cam: CameraModel,
        snap_or_arms: Snapshot | dict[str, Any],
        *,
        exclude_wrist_arm: str | None = None,
    ) -> np.ndarray:
        """Project live URDF arm/gripper spheres + head camera exclusion into boolean pixel mask."""
        mask_u8 = np.zeros((cam.height, cam.width), dtype=np.uint8)
        if isinstance(snap_or_arms, Snapshot):
            arms_d = snap_or_arms.arms_in_pictures
            self.update_reference_joints(snap_or_arms)
        else:
            arms_d = snap_or_arms
            if "waist" in arms_d and self.waist_joint_names:
                self._set_joint_vector(self._q_ref, self.waist_joint_names, arms_d["waist"])

        spheres: list[tuple[np.ndarray, float]] = []
        for arm in ARMS:
            q_a = arms_d.get(arm)
            if q_a is None:
                continue
            if arm == exclude_wrist_arm and cam.name == f"{arm}_wrist":
                # Own wrist camera: mask only distal finger-tip clusters visible at image edges.
                T_fl = self.fk(arm, q_a)
                p_tip = T_fl[:3, 3] + T_fl[:3, :3] @ (0.85 * self.tip_offset_xyz)
                spheres.append((p_tip, 0.045))
                continue
            spheres.extend(self.self_mask_spheres(arm, q_a, snap=snap_or_arms if isinstance(snap_or_arms, Snapshot) else None))
            if isinstance(snap_or_arms, Snapshot):
                if self.cfg_spec.is_dex_hand:
                    fl_links = self.finger_links_xyz(arm, q_a, snap_or_arms.arms[arm].raw_effector, include_pad=True)
                    for grp, pts_dict in fl_links.items():
                        f_rad = 0.036 if grp == "palm" else 0.020
                        for pt in pts_dict.values():
                            spheres.append((np.asarray(pt, dtype=np.float64), f_rad))
                elif "omnipicker" in self.robot_config and self.jaw_max_m > 0.10:
                    T_fl = self.fk(arm, q_a)
                    u_jaw_w = T_fl[:3, :3] @ self.u_jaw
                    u_fwd_w = T_fl[:3, :3] @ self.u_fwd
                    half_span = 0.5 * max(float(snap_or_arms.arms[arm].grip), 0.35) * self.jaw_max_m
                    jaw_rad = max(0.052, 0.38 * self.jaw_max_m)
                    p_mid = np.asarray(snap_or_arms.arms[arm].grasp[:3, 3], dtype=np.float64)
                    for base_p in (p_mid, p_mid - 0.045 * u_fwd_w):
                        spheres.append((base_p + half_span * u_jaw_w, jaw_rad))
                        spheres.append((base_p - half_span * u_jaw_w, jaw_rad))
                wc_mount = FALLBACK_CAMERA_MOUNTS.get((self.robot_config, f"{arm}_wrist"))
                if wc_mount is not None:
                    T_wc_link = self.fk_link(wc_mount["link"], snap=None)
                    if T_wc_link is not None:
                        p_cam_h = (T_wc_link @ np.asarray(wc_mount["T_link_opt"], dtype=np.float64))[:3, 3]
                        spheres.append((p_cam_h, 0.052))

        if spheres:
            centers = np.asarray([s[0] for s in spheres], dtype=np.float64)
            radii = np.asarray([s[1] for s in spheres], dtype=np.float64)
            uvs, depths = cam.project(centers)
            for (u, v), d, r_m in zip(uvs, depths, radii):
                if d <= MIN_DEPTH_M:
                    continue
                r_px = int(math.ceil(cam.fx * r_m / d))
                iu, iv = int(round(float(u))), int(round(float(v)))
                if -r_px <= iu < cam.width + r_px and -r_px <= iv < cam.height + r_px and r_px > 0:
                    cv2.circle(mask_u8, (iu, iv), r_px, 1, -1)

        if cam.name == "head":
            p_chest = np.array([0.05, 0.0, max(0.3, float(self.table_z) - 0.1)], dtype=np.float64)
            uv_c, d_c = cam.project(p_chest.reshape(1, 3))
            if d_c.size and d_c[0] > MIN_DEPTH_M:
                r_c = int(math.ceil(cam.fx * 0.18 / float(d_c[0])))
                iu, iv = int(round(float(uv_c[0, 0]))), int(round(float(uv_c[0, 1])))
                if 0 <= iu < cam.width and 0 <= iv < cam.height + r_c:
                    cv2.circle(mask_u8, (iu, iv), r_c, 1, -1)
        return mask_u8 > 0
