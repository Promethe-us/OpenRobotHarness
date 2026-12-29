"""Zero-magic-float hardware, URDF kinematics, camera geometry, and self-occlusion module."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation
import yaml

DT_CONTROL_S = 0.04  # HW: 25 Hz RoboDojo control cycle (0.04 s)
GRAZING_MIN_RAD = math.pi / 15  # ALG: pi/15 rad (12 deg) epipolar grazing angle floor

# Fallback sensor specs only used when live obs omits intrinsic_matrix / extrinsic_matrix (e.g. unit tests)
HEAD_FOCAL_FALLBACK_PX = 288.1325  # SENSOR: Gemini_345Lg nominal 640x480 focal length
WRIST_FOCAL_FALLBACK_PX = 397.0413  # SENSOR: D435 nominal 640x480 focal length
CAM_WIDTH_DEFAULT = 640
CAM_HEIGHT_DEFAULT = 480
STEP_JOINT_CLAMP_RAD = 0.34  # HW: per-step joint position delta safety limit
SETTLE_TOL_RAD = 0.01  # HW: joint settle tolerance (rad)
SETTLE_STILL_RAD = 0.001  # HW: joint stationary threshold (rad)
POS_TOL_M = 0.002  # KIN: nominal 2 mm Cartesian IK tolerance
HW_JOINT_LOWER_RAD = (-3.1, -0.2, 0.0, -1.75, -1.52, -3.1)  # HW: ARX-X5 physical lower joint stops (rad)
HW_JOINT_UPPER_RAD = (3.1, 3.1, 3.1, 1.75, 1.52, 3.1)  # HW: ARX-X5 physical upper joint stops (rad)
ROBOT_OVERLAP_MAX_RATIO = 0.5  # ALG: majority set-membership ratio rejecting SAM3 masks dominated by robot body
EPIPOLAR_MAX_GAP_M = 10.0 * POS_TOL_M  # KIN: 20 mm calibrated 3D ray-to-ray epipolar gate
MIN_RAY_DEPTH_M = 0.02  # SENSOR: minimum positive optical depth in front of pinhole center (m)
MIN_SEG_AREA_PX = 16.0  # SENSOR: minimum foreground segmentation pixel area
MASK_DILATE_PX = 5  # SENSOR: morphological boundary pad covering sub-pixel and wrist-cable fringe
IK_SEED_YAW_FRAC = 0.25  # KIN: quarter-span base-yaw multi-start IK seed fraction
IK_JOINT_DISP_WEIGHT = 0.1  # ALG: joint-displacement regularization weight in position-priority IK


def pose_from_xyzwxyz(vec: Any) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = arr[:3]
    qw, qx, qy, qz = arr[3:7]
    T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    return T


def xyzwxyz_from_pose(T: np.ndarray) -> np.ndarray:
    t = np.asarray(T, dtype=np.float64).reshape(4, 4)
    qx, qy, qz, qw = Rotation.from_matrix(t[:3, :3]).as_quat()
    return np.array([t[0, 3], t[1, 3], t[2, 3], qw, qx, qy, qz], dtype=np.float64)


@dataclass
class CameraModel:
    name: str
    K: np.ndarray           # 3x3 pinhole intrinsics
    pose_isaac: np.ndarray  # 4x4 cam-to-world (x right, y up, -z forward)
    width: int = CAM_WIDTH_DEFAULT
    height: int = CAM_HEIGHT_DEFAULT

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @property
    def fy(self) -> float:
        return float(self.K[1, 1])

    @property
    def cx(self) -> float:
        return float(self.K[0, 2])

    @property
    def cy(self) -> float:
        return float(self.K[1, 2])

    @property
    def position(self) -> np.ndarray:
        return self.pose_isaac[:3, 3]

    @property
    def axis(self) -> np.ndarray:
        return -self.pose_isaac[:3, 2]

    @property
    def T_cam_world_cv(self) -> np.ndarray:
        """4x4 world-to-camera in OpenCV frame (x right, y down, +z forward)."""
        S = np.diag([1.0, -1.0, -1.0, 1.0])
        T_w_c_cv = self.pose_isaac @ S
        return np.linalg.inv(T_w_c_cv)

    @property
    def T_world_cam_cv(self) -> np.ndarray:
        return self.pose_isaac @ np.diag([1.0, -1.0, -1.0, 1.0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": str(self.name),
            "width": int(self.width),
            "height": int(self.height),
            "K": np.asarray(self.K, dtype=np.float64).tolist(),
            "pose_isaac": np.asarray(self.pose_isaac, dtype=np.float64).tolist(),
            "T_world_cam_cv": np.asarray(self.T_world_cam_cv, dtype=np.float64).tolist(),
        }

    def project(self, points_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(points_w, dtype=np.float64).reshape(-1, 3)
        local = (pts - self.pose_isaac[:3, 3]) @ self.pose_isaac[:3, :3]
        depth = -local[:, 2]
        safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
        u = self.fx * local[:, 0] / safe + self.cx
        v = -self.fy * local[:, 1] / safe + self.cy
        return np.stack([u, v], axis=1), depth

    def pixel(self, pt_w: np.ndarray, in_frame: bool = False) -> tuple[float, float] | None:
        uv, d = self.project(pt_w)
        if d[0] <= 1e-4:
            return None
        x, y = float(uv[0, 0]), float(uv[0, 1])
        if in_frame and not (-0.5 <= x <= self.width - 0.5 and -0.5 <= y <= self.height - 0.5):
            return None
        return (x, y)

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        px = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        local = np.stack([(px[:, 0] - self.cx) / self.fx, -(px[:, 1] - self.cy) / self.fy, -np.ones(len(px))], axis=1)
        world = local @ self.pose_isaac[:3, :3].T
        return world / np.maximum(np.linalg.norm(world, axis=1, keepdims=True), 1e-12)

    def ray(self, pixel: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
        return self.position.copy(), self.rays(np.asarray([pixel], dtype=np.float64))[0]


def triangulate_rays(rays: list[tuple[np.ndarray, np.ndarray]], focal_px: float = WRIST_FOCAL_FALLBACK_PX) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Multi-view DLT ray intersection returning (p_world, cov_3x3, rms_gap_m, max_parallax_deg)."""
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    dirs = []
    origins = []
    for o, d in rays:
        o = np.asarray(o, dtype=np.float64).reshape(3)
        d = np.asarray(d, dtype=np.float64).reshape(3)
        d = d / max(float(np.linalg.norm(d)), 1e-12)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
        dirs.append(d)
        origins.append(o)
    eigvals = np.linalg.eigvalsh(A)
    if eigvals[0] < 1e-6:
        p = np.linalg.lstsq(A + 1e-6 * np.eye(3), b, rcond=None)[0]
    else:
        p = np.linalg.solve(A, b)

    gaps = []
    for o, d in zip(origins, dirs):
        perp = (p - o) - np.dot(p - o, d) * d
        gaps.append(float(np.linalg.norm(perp)))
    rms_gap = math.sqrt(sum(g * g for g in gaps) / max(len(gaps), 1))

    max_ang = 0.0
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            cos_a = max(-1.0, min(1.0, float(np.dot(dirs[i], dirs[j]))))
            max_ang = max(max_ang, math.degrees(math.acos(cos_a)))

    # Fisher information weighted by (r / focal)^2 for 0.5 px localization standard deviation
    F = np.zeros((3, 3), dtype=np.float64)
    sigma_px = 0.5
    for o, d in zip(origins, dirs):
        r = max(float(np.linalg.norm(p - o)), POS_TOL_M)
        var_m2 = (sigma_px * r / focal_px) ** 2
        F += (np.eye(3) - np.outer(d, d)) / max(var_m2, 1e-12)
    cov = np.linalg.inv(F + 1e-6 * np.eye(3))
    return p, cov, rms_gap, max_ang


def filter_non_robot_segment(
    seg_mask: np.ndarray,
    robot_mask: np.ndarray,
    min_area_px: float = MIN_SEG_AREA_PX,
) -> np.ndarray | None:
    """Subtract URDF robot silhouette and reject SAM3 masks dominated by arm/cable fringe."""
    seg_bool = np.asarray(seg_mask, dtype=bool)
    raw_area = int(np.count_nonzero(seg_bool))
    if raw_area == 0:
        return None
    clean = seg_bool & (~np.asarray(robot_mask, dtype=bool))
    clean_area = int(np.count_nonzero(clean))
    if clean_area < min_area_px or (clean_area / raw_area) < ROBOT_OVERLAP_MAX_RATIO:
        return None
    return clean


def validate_stereo_rays(
    cam_a: CameraModel,
    uv_a: tuple[float, float],
    cam_b: CameraModel,
    uv_b: tuple[float, float],
) -> tuple[bool, np.ndarray, np.ndarray, float, float]:
    """Validate cross-view pixel bounds, positive ray depths, parallax, and calibrated epipolar gap."""
    ua, va = float(uv_a[0]), float(uv_a[1])
    ub, vb = float(uv_b[0]), float(uv_b[1])
    if not (0.0 <= ua < cam_a.width and 0.0 <= va < cam_a.height and 0.0 <= ub < cam_b.width and 0.0 <= vb < cam_b.height):
        return False, np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64), float("inf"), 0.0
    ray_a = cam_a.ray((ua, va))
    ray_b = cam_b.ray((ub, vb))
    focal = 0.5 * (cam_a.fx + cam_b.fx)
    p_w, cov_m2, rms_gap_m, parallax_deg = triangulate_rays([ray_a, ray_b], focal_px=focal)
    d_a = float(np.dot(p_w - ray_a[0], ray_a[1]))
    d_b = float(np.dot(p_w - ray_b[0], ray_b[1]))
    ok = bool(
        np.all(np.isfinite(p_w))
        and d_a > MIN_RAY_DEPTH_M
        and d_b > MIN_RAY_DEPTH_M
        and parallax_deg >= 0.5 * math.degrees(GRAZING_MIN_RAD)
        and rms_gap_m <= EPIPOLAR_MAX_GAP_M
    )
    return ok, p_w, cov_m2, rms_gap_m, parallax_deg


class RobotSpec:
    """Authoritative URDF hardware specification, step-0 dynamic calibrator, and FK/Jacobian/Coal engine."""

    def __init__(self, assets_dir: Path | str | None = None):
        if assets_dir is None:
            assets_dir = Path(__file__).resolve().parents[1] / "assets" / "x5"
        self.assets_dir = Path(assets_dir)
        self.urdf_path = self.assets_dir / "X5A.urdf"
        self.model = pin.buildModelFromUrdf(str(self.urdf_path))
        self.data = self.model.createData()
        self.geom_model = pin.buildGeomFromUrdf(
            self.model, str(self.urdf_path), pin.GeometryType.COLLISION, package_dirs=[str(self.assets_dir)]
        )

        rcfg = yaml.safe_load((self.assets_dir / "robot_config.yml").read_text(encoding="utf-8")) or {}
        ccfg = yaml.safe_load((self.assets_dir / "camera_config.yml").read_text(encoding="utf-8")) or {}

        self.dt = DT_CONTROL_S
        self.q_min = np.maximum(self.model.lowerPositionLimit[:6].copy(), np.asarray(HW_JOINT_LOWER_RAD, dtype=np.float64))
        self.q_max = np.minimum(self.model.upperPositionLimit[:6].copy(), np.asarray(HW_JOINT_UPPER_RAD, dtype=np.float64))
        j6_id = self.model.getJointId("joint6")
        j6_lim = float(self.model.upperPositionLimit[self.model.joints[j6_id].idx_q])
        self.joint6_limit_rad = j6_lim - DT_CONTROL_S
        self.q_min[5] = max(self.q_min[5], -self.joint6_limit_rad)
        self.q_max[5] = min(self.q_max[5], self.joint6_limit_rad)
        self.dq_max = np.full(6, STEP_JOINT_CLAMP_RAD / DT_CONTROL_S, dtype=np.float64)

        self.grasp_reach = float(rcfg["gripper_bias"])
        g_lo, g_hi = (float(v) for v in rcfg["gripper_scale"])
        self.gripper_scale = (g_lo, g_hi)

        # Derive exact finger geometry from link7 mesh AABB and joint7 origin in link6
        q0 = pin.neutral(self.model)
        pin.forwardKinematics(self.model, self.data, q0)
        pin.updateFramePlacements(self.model, self.data)
        T_l6 = self.data.oMf[self.model.getFrameId("link6")].homogeneous
        T_l7 = self.data.oMf[self.model.getFrameId("link7")].homogeneous
        l7_in_l6 = np.linalg.inv(T_l6) @ T_l7
        ox, oy, oz = l7_in_l6[:3, 3]
        g_l7 = self.geom_model.geometryObjects[self.geom_model.getGeometryId("link7_0")].geometry
        g_l7.computeLocalAABB()
        aabb7_min = np.asarray(g_l7.aabb_local.min_, dtype=np.float64)
        aabb7_max = np.asarray(g_l7.aabb_local.max_, dtype=np.float64)

        self.finger_base_x = float(ox)
        self.tip_reach = float(ox + aabb7_max[0])
        self.pad_reach = 0.5 * (self.grasp_reach + self.tip_reach)
        # All offset_local vectors passed to fk()/fk_and_jacobian() are relative to link6!
        self.grasp_offset_xyz = np.array([self.grasp_reach, 0.0, 0.0], dtype=np.float64)
        self.pad_offset_xyz = np.array([self.pad_reach, 0.0, float(oz)], dtype=np.float64)
        self.tip_offset_xyz = np.array([self.tip_reach, 0.0, 0.0], dtype=np.float64)

        self.jaw_min_m = max(0.0, 2.0 * (float(oy) + float(aabb7_min[1])))
        self.jaw_max_m = max(self.jaw_min_m, 2.0 * (float(oy) + float(aabb7_min[1]) + g_hi))
        self.g_touch = max(0.0, -g_lo / max(g_hi - g_lo, 1e-9))
        self.last_g_cmd: dict[str, float] = {"left": 1.0, "right": 1.0}

        # Exact collision spheres for moving arm/wrist links link2..link6 from collision_X5A.yml (zero finger spheres)
        self.collision_spheres: list[tuple[str, np.ndarray, float]] = []
        cs_path = self.assets_dir / "collision_X5A.yml"
        if cs_path.is_file():
            cs_cfg = yaml.safe_load(cs_path.read_text(encoding="utf-8")) or {}
            for lname, lst in (cs_cfg.get("collision_spheres") or {}).items():
                if lname in ("base_link", "link1", "link7", "link8"):
                    continue
                for ent in lst or ():
                    c_arr = np.asarray(ent.get("center", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
                    rad_f = float(ent.get("radius", 0.0))
                    if rad_f > 0.0:
                        self.collision_spheres.append((str(lname), c_arr, rad_f))

        # Sampled mesh vertices & exact link-local AABBs for self-occlusion masking & 15-axis OBB SAT
        self.link_meshes_local: dict[str, np.ndarray] = {}
        self.link_aabbs: list[tuple[str, np.ndarray, np.ndarray]] = []
        for gobj in self.geom_model.geometryObjects:
            lname = gobj.name.removesuffix("_0")
            verts = np.asarray(gobj.geometry.vertices(), dtype=np.float64)
            step = max(1, len(verts) // 128)
            self.link_meshes_local[lname] = verts[::step]
            if lname in ("base_link", "link1") or verts.shape[0] == 0:
                continue
            if lname in ("link7", "link8") and verts.shape[0] >= 4:
                x_mid = 0.5 * (float(verts[:, 0].min()) + float(verts[:, 0].max()))
                for mask in (verts[:, 0] <= x_mid, verts[:, 0] >= x_mid):
                    sub = verts[mask]
                    if sub.shape[0] == 0:
                        continue
                    vmin, vmax = sub.min(axis=0), sub.max(axis=0)
                    self.link_aabbs.append((lname, 0.5 * (vmin + vmax), 0.5 * (vmax - vmin)))
            else:
                vmin, vmax = verts.min(axis=0), verts.max(axis=0)
                self.link_aabbs.append((lname, 0.5 * (vmin + vmax), 0.5 * (vmax - vmin)))

        self.arm_len_m = float(sum(
            np.linalg.norm(self.model.jointPlacements[self.model.getJointId(f"joint{k}")].translation)
            for k in range(1, 7)
        ))

        # Wrist camera mount in link6 frame derived from URDF + robot_config.yml
        T_cam = self.data.oMf[self.model.getFrameId("camera")].homogeneous
        T_l6_cam_urdf = np.linalg.inv(T_l6) @ T_cam
        cam_cfg = (rcfg.get("camera") or [{}])[0]
        T_cam_cfg = np.eye(4, dtype=np.float64)
        T_cam_cfg[:3, 3] = np.asarray(cam_cfg.get("pos", [0.0, 0.0, 0.0]), dtype=np.float64)
        ori = cam_cfg.get("ori", [0.0, 0.0, 0.0])
        T_cam_cfg[:3, :3] = Rotation.from_euler("XYZ", ori, degrees=True).as_matrix()
        # Isaac camera frame: x right, y up, -z forward
        self.T_link6_wrist_cam_isaac = T_l6_cam_urdf @ T_cam_cfg

        # Head camera fallback from camera_config.yml
        head_cfg = (ccfg.get("cam_head") or {}).get("camera") or {}
        h_pos = np.asarray(head_cfg.get("pos", [0.0, 0.0, 1.0]), dtype=np.float64)
        h_ori = np.asarray(head_cfg.get("ori", [0.0, 0.0, 0.0]), dtype=np.float64)
        # cam_head ori=[30,0,0] pitches +30 deg from straight-down -Z -> 60 deg below horizontal
        t_rad = math.radians(90.0 - float(h_ori[0]))
        T_head = np.eye(4, dtype=np.float64)
        T_head[:3, 0] = [1.0, 0.0, 0.0]
        T_head[:3, 1] = [0.0, math.sin(t_rad), math.cos(t_rad)]
        T_head[:3, 2] = [0.0, -math.cos(t_rad), math.sin(t_rad)]
        T_head[:3, 3] = h_pos
        self.head_pose_fallback = T_head

        # Calibrated per episode at step 0 via calibrate_from_snapshot(); symmetric URDF fallback for unit tests
        T_l = np.eye(4, dtype=np.float64)
        T_r = np.eye(4, dtype=np.float64)
        T_l[0, 3] = -0.5 * self.arm_len_m
        T_r[0, 3] = 0.5 * self.arm_len_m
        self.base_poses: dict[str, np.ndarray] = {"left": T_l, "right": T_r}
        self.table_z: float = 0.0
        self._calibrated: bool = False
        self._last_snap: Any = None

    def _full_q(self, q6: np.ndarray, gripper_unit: float = 1.0) -> np.ndarray:
        q = np.zeros(self.model.nq, dtype=np.float64)
        q[:6] = np.asarray(q6, dtype=np.float64).reshape(6)
        g_lo, g_hi = self.gripper_scale
        g_val = max(0.0, g_lo + float(np.clip(float(gripper_unit), 0.0, 1.0)) * (g_hi - g_lo))
        if self.model.nq >= 8:
            q[6] = g_val
            q[7] = g_val
        return q

    def calibrate_from_snapshot(self, snap: Any) -> None:
        """Compute exact world->base_arm poses and table_z from step-0 live obs + URDF FK."""
        table_zs = []
        for arm in ("left", "right"):
            reading = snap.arms[arm]
            q = self._full_q(reading.joints, reading.gripper)
            pin.forwardKinematics(self.model, self.data, q)
            pin.updateFramePlacements(self.model, self.data)
            T_base_l6 = self.data.oMf[self.model.getFrameId("link6")].homogeneous
            T_w_base = reading.flange @ np.linalg.inv(T_base_l6)
            self.base_poses[arm] = T_w_base
            table_zs.append(float(T_w_base[2, 3]))
        self.table_z = sum(table_zs) / len(table_zs)
        self.last_g_cmd = {arm: float(snap.arms[arm].gripper) for arm in ("left", "right")}
        self._calibrated = True

    def fk(self, arm: str, q6: np.ndarray, offset_local: np.ndarray | None = None, gripper: float = 1.0) -> np.ndarray:
        q = self._full_q(q6, gripper)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        T_base_l6 = self.data.oMf[self.model.getFrameId("link6")].homogeneous
        T_w_l6 = self.base_poses[arm] @ T_base_l6
        if offset_local is None:
            return T_w_l6
        off_arr = np.asarray(offset_local, dtype=np.float64)
        T_off = np.eye(4, dtype=np.float64)
        if off_arr.shape == (4, 4):
            T_off = off_arr
        else:
            T_off[:3, 3] = off_arr.reshape(3)
        return T_w_l6 @ T_off

    def fk_and_jacobian(self, arm: str, q6: np.ndarray, offset_local: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return (T_world_frame 4x4, J_world 6x6 [linear_vel; angular_vel]) for link6 + optional local offset."""
        q = self._full_q(q6)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        fid = self.model.getFrameId("link6")
        T_base_l6 = self.data.oMf[fid].homogeneous
        J_base_l6 = pin.computeFrameJacobian(self.model, self.data, q, fid, pin.LOCAL_WORLD_ALIGNED)[:, :6]
        R_wb = self.base_poses[arm][:3, :3]
        Ad_wb = np.zeros((6, 6), dtype=np.float64)
        Ad_wb[:3, :3] = R_wb
        Ad_wb[3:, 3:] = R_wb
        T_w_l6 = self.base_poses[arm] @ T_base_l6
        J_w_l6 = Ad_wb @ J_base_l6
        if offset_local is None:
            return T_w_l6, J_w_l6
        off_arr = np.asarray(offset_local, dtype=np.float64)
        if off_arr.shape == (4, 4):
            r_w = T_w_l6[:3, :3] @ off_arr[:3, 3]
            T_w = T_w_l6 @ off_arr
        else:
            r_loc = off_arr.reshape(3)
            r_w = T_w_l6[:3, :3] @ r_loc
            T_w = T_w_l6.copy()
            T_w[:3, 3] += r_w
        # v_pt = v_l6 + w x r_w = v_l6 - [r_w]_x w
        rx = np.array([[0.0, -r_w[2], r_w[1]], [r_w[2], 0.0, -r_w[0]], [-r_w[1], r_w[0], 0.0]], dtype=np.float64)
        J_pt = J_w_l6.copy()
        J_pt[:3, :] -= rx @ J_w_l6[3:, :]
        return T_w, J_pt

    def link_poses_world(self, arm: str, q6: np.ndarray, gripper: float = 1.0) -> dict[str, np.ndarray]:
        q = self._full_q(q6, gripper)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        T_wb = self.base_poses[arm]
        out: dict[str, np.ndarray] = {}
        for gobj in self.geom_model.geometryObjects:
            lname = gobj.name.removesuffix("_0")
            fid = self.model.getFrameId(lname)
            out[lname] = T_wb @ self.data.oMf[fid].homogeneous
        return out

    def jaw_gap_m(self, gripper_unit: float, squeezing: bool = True) -> float:
        g_lo, g_hi = self.gripper_scale
        g_c = float(np.clip(float(gripper_unit), 0.0, 1.0))
        if squeezing:
            return min(self.jaw_max_m, self.jaw_min_m + 2.0 * g_c * (g_hi - g_lo))
        return max(0.0, min(self.jaw_max_m, self.jaw_min_m + 2.0 * (g_lo + g_c * (g_hi - g_lo))))

    def opening_for_gap(self, gap_m: float) -> float:
        """Exact normalized [0, 1] gripper command producing free-air jaw opening `gap_m` (m), or 0.0 for full squeeze."""
        g_f = float(gap_m)
        if g_f <= self.jaw_min_m:
            return 0.0
        g_lo, g_hi = self.gripper_scale
        q7_des = 0.5 * (g_f - self.jaw_min_m)
        return float(np.clip((q7_des - g_lo) / max(g_hi - g_lo, 1e-9), 0.0, 1.0))

    @staticmethod
    def default_K(focal: float, width: int = CAM_WIDTH_DEFAULT, height: int = CAM_HEIGHT_DEFAULT) -> np.ndarray:
        return np.array([[focal, 0.0, (width - 1) / 2.0], [0.0, focal, (height - 1) / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    def cameras_for(self, snap: Any = None) -> dict[str, CameraModel]:
        if snap is None:
            snap = self._last_snap
            if snap is None:
                raise ValueError("No snapshot bound yet")
        if isinstance(snap, dict):
            return {
                cname: CameraModel(
                    cname,
                    np.asarray(cd["K"], dtype=np.float64).reshape(3, 3),
                    np.asarray(cd["T_world_cam_isaac"], dtype=np.float64).reshape(4, 4),
                    int(cd.get("width", CAM_WIDTH_DEFAULT)),
                    int(cd.get("height", CAM_HEIGHT_DEFAULT)),
                )
                for cname, cd in (snap.get("cameras") or {}).items()
            }
        self._last_snap = snap
        arms = snap.arms_in_pictures
        cams: dict[str, CameraModel] = {}
        h_img = snap.images.get("head")
        hw, hh = (h_img.shape[1], h_img.shape[0]) if h_img is not None else (CAM_WIDTH_DEFAULT, CAM_HEIGHT_DEFAULT)
        h_meta = snap.cam_meta.get("head")
        h_K = h_meta.K if (h_meta and h_meta.K is not None) else self.default_K(HEAD_FOCAL_FALLBACK_PX, hw, hh)
        h_pose = h_meta.extrinsic_isaac if (h_meta and h_meta.extrinsic_isaac is not None) else self.head_pose_fallback.copy()
        cams["head"] = CameraModel("head", h_K, h_pose, hw, hh)

        for arm in ("left", "right"):
            cname = f"{arm}_wrist"
            w_img = snap.images.get(cname)
            ww, wh = (w_img.shape[1], w_img.shape[0]) if w_img is not None else (CAM_WIDTH_DEFAULT, CAM_HEIGHT_DEFAULT)
            w_meta = snap.cam_meta.get(cname)
            w_K = w_meta.K if (w_meta and w_meta.K is not None) else self.default_K(WRIST_FOCAL_FALLBACK_PX, ww, wh)
            if w_meta and w_meta.extrinsic_isaac is not None and not snap.pictures_behind:
                w_pose = w_meta.extrinsic_isaac
            else:
                w_pose = arms[arm].flange @ self.T_link6_wrist_cam_isaac
            cams[cname] = CameraModel(cname, w_K, w_pose, ww, wh)
        return cams

    def render_robot_mask(self, cam: CameraModel, arms: dict[str, Any], exclude_wrist_arm: str | None = None) -> np.ndarray:
        """Rasterize exact URDF link point clouds into camera pixels to mask self-occlusion."""
        mask = np.zeros((cam.height, cam.width), dtype=np.uint8)
        for arm in ("left", "right"):
            if arm == exclude_wrist_arm:
                continue
            reading = arms[arm]
            poses = self.link_poses_world(arm, reading.joints, reading.gripper)
            for lname, T_wl in poses.items():
                if cam.name == f"{arm}_wrist" and lname in ("link6", "camera_base", "camera"):
                    continue
                pts_loc = self.link_meshes_local[lname]
                pts_w = (pts_loc @ T_wl[:3, :3].T) + T_wl[:3, 3]
                uv, depth = cam.project(pts_w)
                valid = (depth > MIN_RAY_DEPTH_M) & (uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
                if not np.any(valid):
                    continue
                pts_i = np.round(uv[valid]).astype(np.int32)
                pts_i[:, 0] = np.clip(pts_i[:, 0], 0, cam.width - 1)
                pts_i[:, 1] = np.clip(pts_i[:, 1], 0, cam.height - 1)
                mask[pts_i[:, 1], pts_i[:, 0]] = 1
                # Fill small convex hull / local gaps from sparse sampling
                if len(pts_i) >= 3:
                    hull = cv2.convexHull(pts_i)
                    cv2.fillConvexPoly(mask, hull, 1)
        # Morphological pad covering sub-pixel & wrist-cable boundary quantization
        mask = cv2.dilate(mask, np.ones((MASK_DILATE_PX, MASK_DILATE_PX), dtype=np.uint8))
        return mask > 0

    def top_down_rotation(
        self, arm: str | float = "right", yaw_rad: float | None = None, pitch_rad: float | None = None
    ) -> np.ndarray:
        """Exact link6 world orientation pointing finger approach +X straight down (-Z_world)."""
        if not isinstance(arm, str):
            yaw_val = float(arm)
            pitch_val = math.pi * 0.5 if yaw_rad is None else float(yaw_rad)
            arm_name = "right"
        else:
            arm_name = arm
            yaw_val = 0.0 if yaw_rad is None else float(yaw_rad)
            pitch_val = math.pi * 0.5 if pitch_rad is None else float(pitch_rad)
        cp, sp = math.cos(pitch_val), math.sin(pitch_val)
        R_in_base = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
        R0 = self.base_poses[arm_name][:3, :3] @ R_in_base
        if abs(yaw_val) > 1e-9:
            cy, sy = math.cos(yaw_val), math.sin(yaw_val)
            Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            return Rz @ R0
        return R0

    def top_down_pose(self, arm: str, xyz: Any, yaw_rad: float = 0.0, pitch_rad: float = math.pi * 0.5) -> np.ndarray:
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.top_down_rotation(arm, yaw_rad=yaw_rad, pitch_rad=pitch_rad)
        T[:3, 3] = np.asarray(xyz, dtype=np.float64).reshape(3)
        return T

    def _analytical_ik_seeds(self) -> tuple[np.ndarray, ...]:
        q_mid = 0.5 * (self.q_min + self.q_max)
        q_elbow = q_mid.copy()
        q_elbow[3] = 0.5 * self.q_min[3]
        s_neg = q_elbow.copy()
        s_neg[0] = -IK_SEED_YAW_FRAC * self.q_max[0]
        s_pos = q_elbow.copy()
        s_pos[0] = IK_SEED_YAW_FRAC * self.q_max[0]
        return (q_elbow, s_neg, s_pos)

    def _run_ik_seed(
        self,
        arm: str,
        T_world_target: Any,
        q_seed: Any,
        offset_local: Any,
        max_iters: int,
        pos_tol: float,
        rot_tol: float,
    ) -> tuple[np.ndarray, bool, float, float]:
        T_tgt = np.asarray(T_world_target, dtype=np.float64).reshape(4, 4)
        q = np.clip(np.asarray(q_seed, dtype=np.float64).reshape(6).copy(), self.q_min, self.q_max)
        lam = 1e-4
        for _ in range(max_iters):
            T_cur, J = self.fk_and_jacobian(arm, q, offset_local)
            dp = T_tgt[:3, 3] - T_cur[:3, 3]
            R_err = T_tgt[:3, :3] @ T_cur[:3, :3].T
            rotvec = Rotation.from_matrix(R_err).as_rotvec()
            pos_err = float(np.linalg.norm(dp))
            rot_err = float(np.linalg.norm(rotvec))
            if pos_err <= pos_tol and rot_err <= rot_tol:
                return q, True, pos_err, rot_err
            err = np.concatenate([dp, rotvec])
            JJ = J.T @ J + lam * np.eye(6)
            dq = np.linalg.solve(JJ, J.T @ err)
            step_norm = float(np.max(np.abs(dq)))
            if step_norm > STEP_JOINT_CLAMP_RAD:
                dq *= STEP_JOINT_CLAMP_RAD / step_norm
            q = np.clip(q + dq, self.q_min, self.q_max)
        T_cur, _ = self.fk_and_jacobian(arm, q, offset_local)
        pos_err = float(np.linalg.norm(T_tgt[:3, 3] - T_cur[:3, 3]))
        rot_err = float(np.linalg.norm(Rotation.from_matrix(T_tgt[:3, :3] @ T_cur[:3, :3].T).as_rotvec()))
        return q, (pos_err <= 2.0 * pos_tol and rot_err <= 2.0 * rot_tol), pos_err, rot_err

    def solve_ik(
        self,
        arm: str,
        T_world_target: Any,
        q_init: Any,
        offset_local: Any = None,
        max_iters: int = 80,
        pos_tol: float = POS_TOL_M,
        rot_tol: float = math.pi / 180,
    ) -> tuple[np.ndarray, bool, float, float]:
        """Multi-seed damped least-squares Pinocchio IK respecting physical limits & table clearance."""
        T_arr = np.asarray(T_world_target, dtype=np.float64)
        T_tgt = self.top_down_pose(arm, T_arr) if T_arr.shape == (3,) else T_arr.reshape(4, 4)
        q_ref = np.clip(np.asarray(q_init, dtype=np.float64).reshape(6), self.q_min, self.q_max)
        q, ok, pos_err, rot_err = self._run_ik_seed(arm, T_tgt, q_ref, offset_local, max_iters, pos_tol, rot_tol)
        above0 = float(self.fk(arm, q, offset_local=self.tip_offset_xyz)[2, 3]) >= self.table_z - EPIPOLAR_MAX_GAP_M
        if ok and above0:
            return q, True, pos_err, rot_err

        best = (q, ok, pos_err, rot_err)
        best_above = bool(ok and above0)
        best_cost = float("inf") if not best_above else float(np.linalg.norm(q - q_ref))
        # Wrist +/-pi branches first (avoid joint6 +/-3.10 stop), then analytical joint-limit interior seeds
        wrist_seeds: list[np.ndarray] = []
        for delta_j6 in (-math.pi, math.pi, -2.0 * math.pi, 2.0 * math.pi):
            cand6 = float(q_ref[5]) + delta_j6
            if self.q_min[5] <= cand6 <= self.q_max[5]:
                qw = q_ref.copy()
                qw[5] = cand6
                wrist_seeds.append(qw)
        extra_seeds: list[np.ndarray] = list(wrist_seeds)
        for bs in self._analytical_ik_seeds():
            extra_seeds.append(bs)
            for j6_s in (-0.5 * math.pi, 0.5 * math.pi):
                bw = bs.copy()
                bw[5] = j6_s
                extra_seeds.append(bw)
        for sd in extra_seeds:
            qc, okc, pec, rec = self._run_ik_seed(arm, T_tgt, sd, offset_local, max_iters, pos_tol, rot_tol)
            abovec = float(self.fk(arm, qc, offset_local=self.tip_offset_xyz)[2, 3]) >= self.table_z - EPIPOLAR_MAX_GAP_M
            if okc and abovec:
                cost = float(np.linalg.norm(qc - q_ref))
                if not best_above or cost < best_cost:
                    best = (qc, True, pec, rec)
                    best_above = True
                    best_cost = cost
            elif not best_above:
                if okc and (not best[1] or float(np.linalg.norm(qc - q_ref)) < float(np.linalg.norm(best[0] - q_ref))):
                    best = (qc, True, pec, rec)
                elif not best[1] and (pec + rot_tol * rec) < (best[2] + rot_tol * best[3]):
                    best = (qc, False, pec, rec)
        return best

    def solve_ik_position_priority(
        self,
        arm: str,
        p_world: Any,
        R_pref: Any,
        q_init: Any,
        offset_local: Any = None,
        max_iters: int = 80,
        pos_tol: float = POS_TOL_M,
        max_rot_rad: float = math.pi / 3.0,
    ) -> tuple[np.ndarray, bool, float, float]:
        """Analytical weighted DLS IK minimizing tilt from `R_pref` when full 6-DoF IK is out of reach."""
        p_tgt = np.asarray(p_world, dtype=np.float64).reshape(3)
        R_p = np.asarray(R_pref, dtype=np.float64).reshape(3, 3)
        q_ref = np.clip(np.asarray(q_init, dtype=np.float64).reshape(6), self.q_min, self.q_max)
        w_r = EPIPOLAR_MAX_GAP_M
        cands: list[np.ndarray] = [q_ref]
        for delta_j6 in (-math.pi, math.pi):
            cand6 = float(q_ref[5]) + delta_j6
            if self.q_min[5] <= cand6 <= self.q_max[5]:
                qw = q_ref.copy()
                qw[5] = cand6
                cands.append(qw)
        for bs in self._analytical_ik_seeds():
            for j6_s in (0.0, -0.5 * math.pi, 0.5 * math.pi):
                bw = bs.copy()
                bw[5] = j6_s
                cands.append(bw)

        best = (q_ref.copy(), False, float("inf"), float("inf"))
        best_score = float("inf")
        for sd in cands:
            q = np.clip(np.asarray(sd, dtype=np.float64).copy(), self.q_min, self.q_max)
            for _ in range(max_iters):
                T_cur, J = self.fk_and_jacobian(arm, q, offset_local)
                ep = p_tgt - T_cur[:3, 3]
                er = Rotation.from_matrix(R_p @ T_cur[:3, :3].T).as_rotvec()
                Jw = np.vstack([J[:3, :], w_r * J[3:, :]])
                ew = np.concatenate([ep, w_r * er])
                dq = np.linalg.solve(Jw.T @ Jw + 1e-6 * np.eye(6), Jw.T @ ew)
                sn = float(np.max(np.abs(dq)))
                if sn > STEP_JOINT_CLAMP_RAD:
                    dq *= STEP_JOINT_CLAMP_RAD / sn
                q_next = np.clip(q + dq, self.q_min, self.q_max)
                if float(np.max(np.abs(q_next - q))) <= 1e-6:
                    q = q_next
                    break
                q = q_next
            for _ in range(10):
                T_cur, J = self.fk_and_jacobian(arm, q, offset_local)
                ep = p_tgt - T_cur[:3, 3]
                if float(np.linalg.norm(ep)) <= 0.5 * pos_tol:
                    break
                Jp = J[:3, :]
                dq = Jp.T @ np.linalg.solve(Jp @ Jp.T + 1e-6 * np.eye(3), ep)
                q = np.clip(q + dq, self.q_min, self.q_max)
            T_cur, _ = self.fk_and_jacobian(arm, q, offset_local)
            pe = float(np.linalg.norm(p_tgt - T_cur[:3, 3]))
            re = float(np.linalg.norm(Rotation.from_matrix(R_p @ T_cur[:3, :3].T).as_rotvec()))
            tz = float(self.fk(arm, q, offset_local=self.tip_offset_xyz)[2, 3])
            ok = bool(pe <= pos_tol and re <= max_rot_rad and tz >= self.table_z - EPIPOLAR_MAX_GAP_M)
            if ok:
                score = re + IK_JOINT_DISP_WEIGHT * float(np.linalg.norm(q - q_ref))
                if not best[1] or score < best_score:
                    best = (q, True, pe, re)
                    best_score = score
            elif not best[1] and pe < best[2]:
                best = (q, False, pe, re)
        return best
