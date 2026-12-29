"""Fast depth-first 2.5D workspace elevation field H_t(x, y) & dynamic tabletop estimator."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from ..core_hw.service_clients import RoMaV2Client
from ..core_hw.state import Snapshot
from ..core_hw.urdf_spec import CameraModel, RobotSpec

FIELD_RES_M = 0.015
FIELD_DECAY_ALPHA = 0.70
FIELD_Z_FLOOR_SLACK_M = 0.03
FIELD_TRANSIT_Z_SLACK_M = 0.015
FIELD_CORRIDOR_STEP_M = 0.02
FIELD_SUBSTEP_M = 0.02
FIELD_COLLISION_TOL_M = 0.015
POS_TOL_M = 0.004


FIELD_SOBEL_THRESH = 25.0
FIELD_EDGE_KEYPOINTS_MAX = 24
FIELD_QUERIES_MAX = 40
FIELD_DEDUP_PX = 24.0
FIELD_MIN_PARALLAX_DEG = 5.0
FIELD_MIN_CERTAINTY = 0.18
FIELD_MAX_GAP_M = 0.028
FIELD_MIN_VERTICAL_COS = 0.20


def _is_blank_rgb(arr: Any) -> bool:
    if arr is None:
        return True
    rgb = np.asarray(arr)
    if rgb.size == 0 or rgb.ndim < 2 or rgb.shape[0] < 64 or rgb.shape[1] < 64:
        return True
    ch = rgb[:, :, :3] if rgb.ndim == 3 else rgb
    return bool(float(np.mean(ch)) < 1.5 and float(np.max(ch)) < 8.0)


def render_depth_relief_rgb(depth: Any, *, max_range_m: float = 4.0) -> np.ndarray | None:
    """Render metric 2D depth into shaded Turbo relief RGB fallback when camera RGB is blank/dark."""
    if depth is None:
        return None
    d = np.asarray(depth, dtype=np.float32)
    if d.ndim != 2 or d.size == 0:
        return None
    h, w = int(d.shape[0]), int(d.shape[1])
    valid = np.isfinite(d) & (d >= 0.02) & (d <= float(max_range_m))
    if int(np.count_nonzero(valid)) < 32:
        return None
    d_lo, d_hi = [float(v) for v in np.percentile(d[valid], [2.0, 98.0])]
    span = max(0.05, d_hi - d_lo)

    d_fill = np.where(valid, d, np.float32(d_hi))
    d_sm = cv2.GaussianBlur(d_fill, (3, 3), 0.0)
    gx = cv2.Sobel(d_sm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d_sm, cv2.CV_32F, 0, 1, ksize=3)
    nx = -gx * np.float32(12.0)
    ny = -gy * np.float32(12.0)
    nz = np.ones_like(nx, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + np.float32(1e-6)
    shade = np.clip(0.35 + 0.65 * (0.25 * nx - 0.35 * ny + 0.90 * nz) / norm, 0.25, 1.15)

    norm_d = np.clip((d_hi - d_fill) / span, 0.0, 1.0)
    cmap_bgr = cv2.applyColorMap((norm_d * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    cmap_rgb = cv2.cvtColor(cmap_bgr, cv2.COLOR_BGR2RGB)
    rgb = np.clip(cmap_rgb.astype(np.float32) * shade[:, :, None], 0.0, 255.0).astype(np.uint8)
    rgb[~valid] = (22, 24, 28)

    if h >= 48 and w >= 120:
        cv2.putText(
            rgb,
            f"D:{d_lo:.2f}-{d_hi:.2f}m",
            (8, h - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46 if w >= 300 else 0.38,
            (245, 248, 250),
            1,
            cv2.LINE_AA,
        )
    return rgb


def _triangulate_pair(
    ray_a: tuple[np.ndarray, np.ndarray],
    ray_b: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, float, float, float, float]:
    (o1, d1), (o2, d2) = ray_a, ray_b
    o1 = np.asarray(o1, dtype=np.float64).reshape(3)
    o2 = np.asarray(o2, dtype=np.float64).reshape(3)
    d1 = np.asarray(d1, dtype=np.float64).reshape(3)
    d2 = np.asarray(d2, dtype=np.float64).reshape(3)
    d1 = d1 / max(float(np.linalg.norm(d1)), 1e-9)
    d2 = d2 / max(float(np.linalg.norm(d2)), 1e-9)
    par_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(d1, d2))))))
    P1 = np.eye(3, dtype=np.float64) - np.outer(d1, d1)
    P2 = np.eye(3, dtype=np.float64) - np.outer(d2, d2)
    A = P1 + P2
    b = P1 @ o1 + P2 @ o2
    p_w, *_ = np.linalg.lstsq(A, b, rcond=None)
    gap_m = max(
        float(np.linalg.norm(np.cross(p_w - o1, d1))),
        float(np.linalg.norm(np.cross(p_w - o2, d2))),
    )
    d_a = float(np.dot(p_w - o1, d1))
    d_b = float(np.dot(p_w - o2, d2))
    return p_w, gap_m, par_deg, d_a, d_b


class WorkspaceElevationField:
    """2.5D obstacle heightfield H_t(x, y) grounded in `base_link` from live calibrated depth."""

    def __init__(self, robot: RobotSpec):
        self.robot = robot
        self.raw_h = np.zeros((0, 0), dtype=np.float64)
        self.dilated_h = np.zeros((0, 0), dtype=np.float64)
        self.low_h = np.zeros((0, 0), dtype=np.float64)
        self.held_extent: dict[str, dict[str, float]] = {}
        self._x_min, self._x_max, self._y_min, self._y_max = robot.workspace_bounds_xy
        self._nx = 0
        self._ny = 0
        self._last_seq = -1
        self._points_used = 0
        self._rays_cleared = 0
        self._last_depth_sample: dict[str, np.ndarray] = {}
        self._surface: cKDTree | None = None

    def _ensure_grid(self) -> None:
        self._x_min, self._x_max, self._y_min, self._y_max = self.robot.workspace_bounds_xy
        nx = max(1, int(math.ceil((self._x_max - self._x_min) / FIELD_RES_M)))
        ny = max(1, int(math.ceil((self._y_max - self._y_min) / FIELD_RES_M)))
        if self.raw_h.shape == (ny, nx):
            return
        self._nx, self._ny = nx, ny
        tz = float(self.robot.table_z)
        self.raw_h = np.full((ny, nx), tz, dtype=np.float64)
        self.dilated_h = np.full((ny, nx), tz, dtype=np.float64)
        self.low_h = np.zeros((ny, nx), dtype=np.float64)

    def reset(self) -> None:
        """Reset heightfield after chassis or waist motion invalidates previous base_link heights."""
        self.raw_h = np.zeros((0, 0), dtype=np.float64)
        self.dilated_h = np.zeros((0, 0), dtype=np.float64)
        self.low_h = np.zeros((0, 0), dtype=np.float64)
        self._last_seq = -1
        self._points_used = 0
        self._last_depth_sample.clear()
        self._surface = None
        self.robot.reset_workspace_origin()

    def _xy_to_idx(self, x: float, y: float) -> tuple[int, int] | None:
        ix = int(math.floor((x - self._x_min) / FIELD_RES_M))
        iy = int(math.floor((y - self._y_min) / FIELD_RES_M))
        if 0 <= ix < self._nx and 0 <= iy < self._ny:
            return ix, iy
        return None

    def height_at(self, x: float, y: float, *, dilated: bool = True) -> float:
        self._ensure_grid()
        idx = self._xy_to_idx(float(x), float(y))
        if idx is None:
            return float(self.robot.table_z)
        ix, iy = idx
        grid = self.dilated_h if dilated else self.raw_h
        return max(float(self.robot.table_z), float(grid[iy, ix]))

    @property
    def terminal_cone_radius_m(self) -> float:
        return 0.5 * float(self.robot.jaw_max_m)

    @property
    def portal_margin_m(self) -> float:
        base_m = 0.040 if self.robot.cfg_spec.is_dex_hand else 0.035
        return max(base_m, float(self.robot.tip_reach) - float(self.robot.grasp_reach))

    def has_obstacles(self) -> bool:
        if self.dilated_h.size == 0:
            return False
        return bool(np.any(self.dilated_h > float(self.robot.table_z) + FIELD_RES_M))

    def _refresh_dilation(self) -> None:
        if self.raw_h.size > 0:
            self.dilated_h = maximum_filter(self.raw_h, size=3)

    def ingest_points(
        self,
        points_world: np.ndarray,
        cam_positions: list[np.ndarray] | None = None,
    ) -> int:
        """Vectorized binning of `base_link` 3D points into H_t(x, y) in < 5 ms."""
        _ = cam_positions
        self._ensure_grid()
        self._surface = None
        pts_all = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        if pts_all.shape[0] == 0:
            return 0
        low_used = 0
        if self.robot.cfg_spec.chassis_dim > 0:
            low_valid = (
                np.all(np.isfinite(pts_all), axis=1)
                & (pts_all[:, 2] >= 0.04)
                & (pts_all[:, 2] < 0.35)
            )
            if np.any(low_valid):
                pts_low = pts_all[low_valid]
                ix_l = np.floor((pts_low[:, 0] - self._x_min) / FIELD_RES_M).astype(np.int64)
                iy_l = np.floor((pts_low[:, 1] - self._y_min) / FIELD_RES_M).astype(np.int64)
                in_bl = (ix_l >= 0) & (ix_l < self._nx) & (iy_l >= 0) & (iy_l < self._ny)
                if np.any(in_bl):
                    new_low = np.zeros_like(self.low_h)
                    np.maximum.at(new_low, (iy_l[in_bl], ix_l[in_bl]), pts_low[in_bl, 2])
                    self.low_h = np.maximum(self.low_h, new_low)
                    low_used = int(np.count_nonzero(in_bl))
                    self._points_used += low_used
        tz = float(self.robot.table_z)
        valid = (
            np.all(np.isfinite(pts_all), axis=1)
            & (pts_all[:, 2] >= tz - FIELD_Z_FLOOR_SLACK_M)
            & (pts_all[:, 2] <= tz + float(self.robot.arm_len_m))
        )
        pts = pts_all[valid]
        if pts.shape[0] == 0:
            return low_used

        ix = np.floor((pts[:, 0] - self._x_min) / FIELD_RES_M).astype(np.int64)
        iy = np.floor((pts[:, 1] - self._y_min) / FIELD_RES_M).astype(np.int64)
        in_b = (ix >= 0) & (ix < self._nx) & (iy >= 0) & (iy < self._ny)
        ix, iy, pz = ix[in_b], iy[in_b], np.maximum(tz, pts[in_b, 2])
        if pz.size == 0:
            return low_used

        # Keep measured 3D surfaces separate from the dilated, decaying height map.
        # A high cell alone says nothing about occupancy underneath an overhang.
        # The incoming cloud is already bounded by the arm's vertical reach.
        # Upper shelves and hanging obstacles still occupy that workspace.
        band = pz > tz + 1.5 * FIELD_RES_M
        if np.count_nonzero(band) >= 3:
            self._surface = cKDTree(pts[in_b][band])

        # Record all observed cells (including tabletop points at z <= tz) so cleared obstacles decay cleanly
        observed = np.zeros_like(self.raw_h, dtype=bool)
        observed[iy, ix] = True
        new_h = np.full_like(self.raw_h, tz)
        np.maximum.at(new_h, (iy, ix), pz)
        # Blend down observed cleared cells gradually while raising occupied cells immediately
        decayed = np.maximum(
            new_h,
            FIELD_DECAY_ALPHA * self.raw_h + (1.0 - FIELD_DECAY_ALPHA) * new_h,
        )
        decayed = np.where(decayed <= tz + 0.002, tz, decayed)
        self.raw_h = np.where(
            new_h >= self.raw_h,
            new_h,
            np.where(observed, decayed, self.raw_h),
        )
        self._points_used += int(pz.size)
        self._refresh_dilation()
        return int(pz.size) + low_used

    def has_live_surface(self, snap: Snapshot) -> bool:
        """Refresh after a motion even if no perception tool was called between actions."""
        if self._last_seq >= 0 and self._last_seq != snap.seq:
            self.update_from_depth(snap, self.robot.cameras_for(snap))
        return self._surface is not None

    def surface_crossing(self, spheres: list[tuple[np.ndarray, float]]) -> tuple[float, np.ndarray] | None:
        """Require three nearby surface returns inside the moving link, not one isolated depth edge."""
        if self._surface is None or not spheres:
            return None
        xyz = np.asarray([p for p, _ in spheres], dtype=np.float64)
        radii = np.asarray([r for _, r in spheres], dtype=np.float64)
        valid = np.all(np.isfinite(xyz), axis=1)
        xyz, radii = xyz[valid], radii[valid]
        dists, ids = self._surface.query(xyz, k=3)
        supported = (dists[:, -1] <= radii) & (dists[:, 0] < radii - 0.002)
        if not np.any(supported):
            return None
        points = self._surface.data[ids[supported]].mean(axis=1)
        gaps = xyz[supported, 2] - radii[supported] - points[:, 2]
        worst = int(np.argmin(gaps))
        if gaps[worst] < -0.010:
            return float(gaps[worst]), points[worst]
        return None

    def estimate_table_z(self, snap: Snapshot, cam_models: dict[str, CameraModel]) -> float | None:
        """Estimate horizontal tabletop plane height `table_z` in `base_link` from calibrated `head` depth."""
        if "head" not in cam_models:
            return self.robot.measured_table_z
        depth_h = snap.depth("head")
        if depth_h is None:
            return self.robot.measured_table_z
        head_cam = cam_models["head"]
        mask_robot = self.robot.render_robot_mask(head_cam, snap)
        mask_free = ~cv2.dilate(mask_robot.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        pts = head_cam.unproject_mask(mask_free, depth_h, stride=4)
        if pts.shape[0] < 30:
            return self.robot.measured_table_z
        # Filter workspace XY box and plausible table-height window around nominal robot table_z
        is_mobile = self.robot.cfg_spec.chassis_dim > 0
        nom = float(self.robot.cfg_spec.default_table_z)
        z_hi = nom + (0.25 if not is_mobile else 0.32)
        ws = pts[
            (pts[:, 0] >= 0.15)
            & (pts[:, 0] <= 0.95)
            & (np.abs(pts[:, 1]) <= 0.60)
            & (pts[:, 2] >= nom - 0.35)
            & (pts[:, 2] <= z_hi)
        ]
        if ws.shape[0] < 30:
            return self.robot.measured_table_z
        # Coarse 1.5cm Z histogram -> pick dominant mode weighted slightly toward lower-middle plane (tabletop)
        z_min, z_max = float(np.min(ws[:, 2])), float(np.max(ws[:, 2]))
        bins = np.arange(z_min - 0.015, z_max + 0.03, 0.015)
        if bins.size < 3:
            if is_mobile:
                span_x = float(np.percentile(ws[:, 0], 90.0) - np.percentile(ws[:, 0], 10.0))
                span_y = float(np.percentile(ws[:, 1], 90.0) - np.percentile(ws[:, 1], 10.0))
                if ws.shape[0] < 15 or span_x < 0.06 or span_y < 0.08:
                    return self.robot.measured_table_z
            est = float(np.median(ws[:, 2]))
        else:
            hist, edges = np.histogram(ws[:, 2], bins=bins)
            if np.max(hist) == 0:
                return self.robot.measured_table_z
            # Among modes >= 45% of max density, prefer the lowest planar surface (the tabletop beneath objects)
            thresh = 0.45 * float(np.max(hist))
            cand_bins = np.nonzero(hist >= thresh)[0]
            if cand_bins.size == 0:
                cand_bins = np.array([int(np.argmax(hist))], dtype=np.int64)
            chosen_inliers: np.ndarray | None = None
            chosen_lo, chosen_hi = 0.0, 0.0
            for b_idx in cand_bins:
                lo_b, hi_b = float(edges[int(b_idx)]) - 0.015, float(edges[int(b_idx) + 1]) + 0.015
                inlier_pts = ws[(ws[:, 2] >= lo_b) & (ws[:, 2] <= hi_b)]
                if is_mobile:
                    # Reject vertical wall slices / narrow ledges with tiny X/Y horizontal support.
                    if inlier_pts.shape[0] < 15:
                        continue
                    span_x = float(np.percentile(inlier_pts[:, 0], 90.0) - np.percentile(inlier_pts[:, 0], 10.0))
                    span_y = float(np.percentile(inlier_pts[:, 1], 90.0) - np.percentile(inlier_pts[:, 1], 10.0))
                    if span_x < 0.06 or span_y < 0.08:
                        continue
                chosen_inliers = inlier_pts[:, 2]
                chosen_lo, chosen_hi = lo_b, hi_b
                break
            if chosen_inliers is None:
                if is_mobile:
                    return self.robot.measured_table_z
                best_b = int(cand_bins[0])
                chosen_lo, chosen_hi = float(edges[best_b]) - 0.015, float(edges[best_b + 1]) + 0.015
                chosen_inliers = ws[(ws[:, 2] >= chosen_lo) & (ws[:, 2] <= chosen_hi), 2]
            est = float(np.median(chosen_inliers)) if chosen_inliers.size >= 10 else float(0.5 * (chosen_lo + chosen_hi))
        self.robot.table_z = float(est)
        self.robot._table_z_locked = True
        return float(est)

    def update_from_depth(
        self,
        snap: Snapshot,
        cam_models: dict[str, CameraModel],
        *,
        force: bool = False,
    ) -> bool:
        """Fast 0-dispatch heightfield update directly from calibrated depth + URDF self-mask."""
        if not force and snap.seq == self._last_seq:
            return False
        if not self.robot._table_z_locked:
            self.estimate_table_z(snap, cam_models)
        self._ensure_grid()

        dm_h_chk = snap.depth("head")
        head_valid = (
            "head" in cam_models
            and dm_h_chk is not None
            and int(np.count_nonzero(np.isfinite(dm_h_chk) & (dm_h_chk >= 0.05) & (dm_h_chk <= 4.0))) > 200
        )
        src_cams: tuple[str, ...] = ("head",) if head_valid else ("head", "left_wrist", "right_wrist")
        cur_sigs: dict[str, np.ndarray] = {}
        for cn in src_cams:
            if cn in cam_models:
                dm_c = snap.depth(cn)
                if dm_c is not None:
                    cur_sigs[cn] = np.nan_to_num(np.asarray(dm_c, dtype=np.float32)[::16, ::16], nan=-1.0)
        if (
            not force
            and self._points_used > 0
            and cur_sigs
            and set(cur_sigs.keys()) == set(self._last_depth_sample.keys())
            and all(
                cur_sigs[k].shape == self._last_depth_sample[k].shape
                and np.array_equal(cur_sigs[k], self._last_depth_sample[k])
                for k in cur_sigs
            )
        ):
            self._last_seq = snap.seq
            return False

        all_pts: list[np.ndarray] = []
        for cname in src_cams:
            cm = cam_models.get(cname)
            dm = snap.depth(cname)
            if cm is None or dm is None:
                continue
            ex_arm = "left" if cname == "left_wrist" else ("right" if cname == "right_wrist" else None)
            mask_robot = self.robot.render_robot_mask(cm, snap, exclude_wrist_arm=ex_arm)
            dil_robot = cv2.dilate(mask_robot.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            dm_f = np.asarray(dm, dtype=np.float32)
            if dm_f.shape[:2] != (cm.height, cm.width):
                dm_f = cv2.resize(dm_f, (cm.width, cm.height), interpolation=cv2.INTER_NEAREST)
            dm_clean = np.where(np.isfinite(dm_f) & (dm_f >= 0.02) & (dm_f <= 4.5), dm_f, np.float32(0.0))
            gx = cv2.Sobel(dm_clean, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
            gy = cv2.Sobel(dm_clean, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)
            edge_mask = np.hypot(gx, gy) > 0.08
            adj_robot = cv2.dilate(dil_robot.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
            free_mask = (~dil_robot) & (~(edge_mask & adj_robot))
            pts = cm.unproject_mask(free_mask, dm_f, stride=3 if cname == "head" else 4)
            if pts.shape[0] > 0:
                all_pts.append(pts)

        if not all_pts:
            self._surface = None
            self._last_seq = snap.seq
            return False
        pts_cat = np.vstack(all_pts)
        # Drop any raw wrist-depth / unmasked bracket points falling inside the robot's own 3D link/EE/camera envelopes
        if pts_cat.shape[0] > 0:
            ex_spheres: list[tuple[np.ndarray, float]] = []
            qw = snap.waist if snap.waist.size else None
            has_waist = self.robot.cfg_spec.waist_dim > 0
            shoulder_bases: dict[str, np.ndarray] = {}
            for arm_n in ("left", "right"):
                qa = snap.arms[arm_n].joints
                chain_s = (
                    self.robot.self_mask_spheres(arm_n, qa, snap=snap, q_waist=qw)
                    if hasattr(self.robot, "self_mask_spheres")
                    else self.robot.arm_chain_spheres(arm_n, qa, q_waist=qw)
                )
                for s_i, (c_s, r_s) in enumerate(chain_s):
                    # Dense forearm/wrist exclusion + wider proximal shoulder pad on waisted dual-arm bodies.
                    pad_r = 0.065 if (has_waist and s_i < 6) else 0.035
                    ex_spheres.append((np.asarray(c_s, dtype=np.float64).reshape(3), float(r_s) + pad_r))
                if chain_s:
                    shoulder_bases[arm_n] = np.asarray(chain_s[0][0], dtype=np.float64).reshape(3)
                for pt_ee in (snap.arms[arm_n].flange[:3, 3], snap.arms[arm_n].grasp[:3, 3], snap.arms[arm_n].tip[:3, 3]):
                    ex_spheres.append((np.asarray(pt_ee, dtype=np.float64).reshape(3), 0.075))
                ext_a = self.held_extent.get(arm_n) or {}
                ext_r = max(float(ext_a.get("drop_m", 0.0)), float(ext_a.get("radius_m", 0.0)))
                is_holding_arm = bool(float(snap.arms[arm_n].grip) < 0.85 or ext_r > 0.0)
                if ext_r > 0.0:
                    ex_spheres.append((np.asarray(snap.arms[arm_n].grasp[:3, 3], dtype=np.float64).reshape(3), max(0.075, ext_r + 0.03)))
                if is_holding_arm:
                    fl_p = np.asarray(snap.arms[arm_n].flange[:3, 3], dtype=np.float64).reshape(3)
                    tip_T = np.asarray(snap.arms[arm_n].tip, dtype=np.float64).reshape(4, 4)
                    tip_p = tip_T[:3, 3]
                    u_fwd_w = tip_T[:3, :3] @ self.robot.u_fwd
                    tool_rad = max(0.065, ext_r + 0.03)
                    ex_spheres.append((fl_p - 0.05 * u_fwd_w, tool_rad))
                    ex_spheres.append((0.5 * (fl_p + tip_p), tool_rad))
                    ex_spheres.append((tip_p, tool_rad))
                    ex_spheres.append((tip_p + 0.08 * u_fwd_w, tool_rad))
                if self.robot.cfg_spec.is_dex_hand:
                    qh_ex = snap.arms[arm_n].raw_effector
                    for fl_map in self.robot.finger_links_xyz(arm_n, qa, qh_ex, include_pad=True).values():
                        for p_fl in fl_map.values():
                            ex_spheres.append((np.asarray(p_fl, dtype=np.float64).reshape(3), 0.055))
                elif "omnipicker" in self.robot.robot_config and self.robot.jaw_max_m > 0.10:
                    fl_T = np.asarray(snap.arms[arm_n].flange, dtype=np.float64).reshape(4, 4)
                    u_jaw_w = fl_T[:3, :3] @ self.robot.u_jaw
                    u_fwd_w = fl_T[:3, :3] @ self.robot.u_fwd
                    half_span = 0.5 * max(float(snap.arms[arm_n].grip), 0.35) * self.robot.jaw_max_m
                    jaw_rad = max(0.065, 0.42 * self.robot.jaw_max_m) + 0.020
                    p_mid = np.asarray(snap.arms[arm_n].grasp[:3, 3], dtype=np.float64).reshape(3)
                    for base_p in (p_mid, p_mid - 0.045 * u_fwd_w):
                        ex_spheres.append((base_p + half_span * u_jaw_w, jaw_rad))
                        ex_spheres.append((base_p - half_span * u_jaw_w, jaw_rad))
            if has_waist and "left" in shoulder_bases and "right" in shoulder_bases:
                # Exclude wide upper-chest / shoulder-bridge shroud between shoulder bases.
                sh_l, sh_r = shoulder_bases["left"], shoulder_bases["right"]
                for alpha in (0.25, 0.50, 0.75):
                    ex_spheres.append(((1.0 - alpha) * sh_l + alpha * sh_r, 0.095))
            if has_waist and "head" in cam_models:
                ex_spheres.append((np.asarray(cam_models["head"].position, dtype=np.float64).reshape(3), 0.090))
            for wc in ("left_wrist", "right_wrist"):
                if wc in cam_models:
                    ex_spheres.append((np.asarray(cam_models[wc].position, dtype=np.float64).reshape(3), 0.095))
            keep_mask = np.ones(pts_cat.shape[0], dtype=bool)
            for c_ex, rad_ex in ex_spheres:
                if not np.all(np.isfinite(c_ex)):
                    continue
                d2 = np.sum((pts_cat - c_ex[None, :]) ** 2, axis=1)
                keep_mask &= d2 > (rad_ex * rad_ex)
            tz_ex = float(self.robot.table_z)
            # Exclude upper torso/shoulder shrouds near the base that curved-mesh masks may miss
            keep_mask &= ~((pts_cat[:, 0] < 0.36) & (np.abs(pts_cat[:, 1]) <= 0.44) & (pts_cat[:, 2] > tz_ex + 0.16))
            pts_cat = pts_cat[keep_mask]
        if pts_cat.shape[0] == 0:
            self._surface = None
            self._last_seq = snap.seq
            return False
        # Adjust workspace XY bounds automatically if valid foreground points extend slightly past default
        used = self.ingest_points(pts_cat)
        self._last_depth_sample = {k: v.copy() for k, v in cur_sigs.items()}
        self._last_seq = snap.seq
        return used > 0

    @staticmethod
    def _sample_head_queries(
        head_img: np.ndarray,
        head_cam: CameraModel,
        head_mask: np.ndarray,
    ) -> list[tuple[float, float]]:
        h, w = head_img.shape[:2]
        gray = cv2.cvtColor(np.ascontiguousarray(head_img[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        mag[head_mask] = 0.0

        edge_pts: list[tuple[float, float, float]] = []
        cell = 40
        for y0 in range(16, h - 16, cell):
            for x0 in range(16, w - 16, cell):
                blk = mag[y0 : min(h - 8, y0 + cell), x0 : min(w - 8, x0 + cell)]
                if blk.size == 0:
                    continue
                max_idx = int(np.argmax(blk))
                by, bx = divmod(max_idx, blk.shape[1])
                sc = float(blk[by, bx])
                if sc < FIELD_SOBEL_THRESH:
                    continue
                u_e, v_e = float(x0 + bx), float(y0 + by)
                _, r_dir = head_cam.ray((u_e, v_e))
                if abs(float(r_dir[2])) >= FIELD_MIN_VERTICAL_COS:
                    edge_pts.append((sc, u_e, v_e))
        edge_pts.sort(key=lambda item: -item[0])

        dedup_r2 = FIELD_DEDUP_PX * FIELD_DEDUP_PX
        selected: list[tuple[float, float]] = []

        def _try_add(u_q: float, v_q: float) -> None:
            for eu, ev in selected:
                if (u_q - eu) ** 2 + (v_q - ev) ** 2 < dedup_r2:
                    return
            selected.append((u_q, v_q))

        for _, ue, ve in edge_pts[:FIELD_EDGE_KEYPOINTS_MAX]:
            _try_add(ue, ve)
            if len(selected) >= FIELD_QUERIES_MAX:
                return selected

        for vy in range(48, h - 32, 56):
            for ux in range(48, w - 32, 64):
                if not head_mask[vy, ux]:
                    _try_add(float(ux), float(vy))
                    if len(selected) >= FIELD_QUERIES_MAX:
                        return selected
        return selected

    def _update_from_stereo(
        self,
        snap: Snapshot,
        all_cam_models: dict[str, CameraModel],
        romav2: RoMaV2Client | None,
    ) -> bool:
        """Depthless fallback: triangulate sparse RoMaV2 correspondences + calibrate `table_z` in 0 steps."""
        if romav2 is None:
            return False
        head_img = snap.images.get("head")
        head_cam = all_cam_models.get("head")
        if head_cam is None or _is_blank_rgb(head_img):
            return False
        wrist_cams = [
            wc
            for wc in ("left_wrist", "right_wrist")
            if wc in all_cam_models and not _is_blank_rgb(snap.images.get(wc))
        ]
        if not wrist_cams:
            return False

        self._ensure_grid()
        assert head_img is not None
        head_mask = cv2.dilate(
            self.robot.render_robot_mask(head_cam, snap, exclude_wrist_arm=None).astype(np.uint8),
            np.ones((5, 5), dtype=np.uint8),
        ) > 0
        queries = self._sample_head_queries(head_img, head_cam, head_mask)
        if not queries:
            return False
        q_dict = {f"f{i}": list(uv) for i, uv in enumerate(queries)}

        pts_accepted: list[np.ndarray] = []
        for wc in wrist_cams:
            w_cam = all_cam_models[wc]
            ex_arm = "left" if wc == "left_wrist" else "right"
            w_mask = self.robot.render_robot_mask(w_cam, snap, exclude_wrist_arm=ex_arm)
            try:
                res = romav2.match_pair(head_img, snap.images[wc], q_dict, filter_threshold=FIELD_MIN_CERTAINTY)
            except Exception:
                continue
            q_out = res.get("queries") or {}
            if not q_out:
                continue
            for idx_q, uv_h in enumerate(queries):
                info = q_out.get(f"f{idx_q}")
                if not isinstance(info, dict):
                    continue
                uv_w_raw = info.get("uv")
                if uv_w_raw is None or float(info.get("score", 1.0)) < FIELD_MIN_CERTAINTY:
                    continue
                u_w, v_w = float(uv_w_raw[0]), float(uv_w_raw[1])
                iu_w, iv_w = int(round(u_w)), int(round(v_w))
                if not (0 <= iu_w < w_cam.width and 0 <= iv_w < w_cam.height) or w_mask[iv_w, iu_w]:
                    continue
                p_w, gap_m, par_deg, d_h, d_w = _triangulate_pair(head_cam.ray(uv_h), w_cam.ray((u_w, v_w)))
                if (
                    np.all(np.isfinite(p_w))
                    and d_h > 0.10
                    and d_w > 0.10
                    and par_deg >= FIELD_MIN_PARALLAX_DEG
                    and gap_m <= FIELD_MAX_GAP_M
                    and math.hypot(float(p_w[0]), float(p_w[1])) <= 1.8
                    and 0.20 <= float(p_w[2]) <= float(self.robot.table_z) + float(self.robot.arm_len_m) + 0.40
                ):
                    pts_accepted.append(p_w)

        if not pts_accepted:
            return False
        pts_arr = np.asarray(pts_accepted, dtype=np.float64)
        if not self.robot._table_z_locked and len(pts_arr) >= 10:
            z_vals = pts_arr[:, 2]
            z_tbl = z_vals[(z_vals >= 0.45) & (z_vals <= 1.25)]
            if len(z_tbl) >= 8:
                tz_est = float(np.percentile(z_tbl, 20.0))
                self.robot.table_z = tz_est
                self.robot._table_z_locked = True
                self.raw_h = np.full((self._ny, self._nx), tz_est, dtype=np.float64)
                self.dilated_h = np.full((self._ny, self._nx), tz_est, dtype=np.float64)
        used = self.ingest_points(pts_arr)
        # Sparse stereo triangulations remain advisory; they are not depth samples.
        self._surface = None
        return used > 0

    def update(
        self,
        snap: Snapshot,
        cam_models: dict[str, CameraModel],
        romav2: RoMaV2Client | None = None,
        *,
        all_cam_models: dict[str, CameraModel] | None = None,
        force: bool = False,
    ) -> bool:
        """Update H_t(x, y) in 0 sim steps (depth-first, RoMaV2 stereo fallback when depth unavailable)."""
        if not force and snap.seq == self._last_seq:
            return False
        depth_cams = dict(cam_models)
        if all_cam_models:
            for cname, cm in all_cam_models.items():
                if cname not in depth_cams and snap.depth(cname) is not None:
                    depth_cams[cname] = cm
        if self.update_from_depth(snap, depth_cams, force=force):
            return True
        if not snap.depths:
            ok_st = self._update_from_stereo(snap, all_cam_models or cam_models, romav2)
            self._last_seq = snap.seq
            return ok_st
        return False

    def clear_held_extent(self, arm: str) -> None:
        self.held_extent[arm] = {"drop_m": 0.0, "radius_m": 0.0}

    def get_held_extent(self, arm: str) -> tuple[float, float]:
        ext = self.held_extent.get(arm) or {}
        return float(ext.get("drop_m", 0.0)), float(ext.get("radius_m", 0.0))

    def _footprint_height(self, x: float, y: float, radius_m: float) -> float:
        h_max = self.height_at(x, y, dilated=True)
        if radius_m > POS_TOL_M:
            d7 = 0.7071 * radius_m
            r_half = 0.5 * radius_m
            offsets = (
                (radius_m, 0.0),
                (-radius_m, 0.0),
                (0.0, radius_m),
                (0.0, -radius_m),
                (d7, d7),
                (d7, -d7),
                (-d7, d7),
                (-d7, -d7),
            )
            for dx, dy in offsets:
                h_max = max(h_max, self.height_at(x + dx, y + dy, dilated=True))
            if radius_m > 2.5 * FIELD_RES_M:
                for dx, dy in ((r_half, 0.0), (-r_half, 0.0), (0.0, r_half), (0.0, -r_half)):
                    h_max = max(h_max, self.height_at(x + dx, y + dy, dilated=True))
        return h_max

    def corridor_max_height(
        self,
        p_start: np.ndarray,
        p_tgt: np.ndarray,
        *,
        radius_m: float = 0.0,
        exclude_terminal_m: float | None = None,
    ) -> float:
        self._ensure_grid()
        ex_r = self.terminal_cone_radius_m if exclude_terminal_m is None else float(exclude_terminal_m)
        tz = float(self.robot.table_z)
        ps = np.asarray(p_start, dtype=np.float64).reshape(3)
        pt = np.asarray(p_tgt, dtype=np.float64).reshape(3)
        dxy = float(np.hypot(pt[0] - ps[0], pt[1] - ps[1]))
        if dxy <= 1e-6:
            return tz
        n_samp = max(2, int(math.ceil(dxy / FIELD_CORRIDOR_STEP_M)))
        h_peak = tz
        for k in range(n_samp + 1):
            frac = float(k) / float(n_samp)
            px = float(ps[0] + frac * (pt[0] - ps[0]))
            py = float(ps[1] + frac * (pt[1] - ps[1]))
            if math.hypot(px - ps[0], py - ps[1]) <= ex_r or math.hypot(px - pt[0], py - pt[1]) <= ex_r:
                continue
            h_peak = max(h_peak, self._footprint_height(px, py, radius_m))
        return h_peak

    def query_box_max_z(self, x0: float, y0: float, x1: float, y1: float) -> float:
        """Return max height (m) in `dilated_h` inside axis-aligned XY box, else `table_z`."""
        self._ensure_grid()
        tz = float(self.robot.table_z)
        if self.dilated_h.size == 0 or self._nx <= 0 or self._ny <= 0:
            return tz
        xa, xb = min(float(x0), float(x1)), max(float(x0), float(x1))
        ya, yb = min(float(y0), float(y1)), max(float(y0), float(y1))
        if xb < self._x_min or xa >= self._x_max or yb < self._y_min or ya >= self._y_max:
            return tz
        ix0 = max(0, min(self._nx - 1, int(math.floor((xa - self._x_min) / FIELD_RES_M))))
        ix1 = max(0, min(self._nx - 1, int(math.floor((xb - self._x_min) / FIELD_RES_M))))
        iy0 = max(0, min(self._ny - 1, int(math.floor((ya - self._y_min) / FIELD_RES_M))))
        iy1 = max(0, min(self._ny - 1, int(math.floor((yb - self._y_min) / FIELD_RES_M))))
        sub = self.dilated_h[iy0 : iy1 + 1, ix0 : ix1 + 1]
        if sub.size == 0:
            return tz
        return max(tz, float(np.max(sub)))

    def check_spheres_clearance(
        self,
        spheres_xyz_r: list[tuple[np.ndarray, float]],
        *,
        margin_m: float = 0.010,
        ignore_center_xy: tuple[float, float] | None = None,
        ignore_radius_m: float = 0.0,
        ignore_indices: set[int] | None = None,
    ) -> tuple[bool, float, np.ndarray | None]:
        """Check robot/held link bounding spheres against elevated `H_t(x, y)` cells."""
        self._ensure_grid()
        if not self.has_obstacles():
            return True, 1.0, None
        tz = float(self.robot.table_z)
        min_gap = 1.0
        worst_xyz: np.ndarray | None = None
        ig_r = float(ignore_radius_m)
        for idx, (c_raw, r_raw) in enumerate(spheres_xyz_r):
            c = np.asarray(c_raw, dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(c)):
                continue
            r = max(0.0, float(r_raw))
            cx, cy, cz = float(c[0]), float(c[1]), float(c[2])
            if (
                ignore_center_xy is not None
                and ig_r > 0.0
                and (ignore_indices is None or idx in ignore_indices)
                and math.hypot(cx - float(ignore_center_xy[0]), cy - float(ignore_center_xy[1])) <= ig_r
            ):
                continue
            h_obs = self._footprint_height(cx, cy, r)
            if h_obs <= tz + FIELD_RES_M:
                continue
            gap = (cz - r) - h_obs
            if gap < min_gap:
                min_gap = gap
                worst_xyz = np.array([cx, cy, h_obs], dtype=np.float64)
        ok = bool(min_gap >= float(margin_m))
        return ok, float(min_gap), (None if ok else worst_xyz)

    def needs_portal_lift(
        self,
        p_start: np.ndarray,
        p_tgt: np.ndarray,
        *,
        held_drop_m: float = 0.0,
        held_radius_m: float = 0.0,
    ) -> tuple[bool, float]:
        ps = np.asarray(p_start, dtype=np.float64).reshape(3)
        pt = np.asarray(p_tgt, dtype=np.float64).reshape(3)
        h_peak = self.corridor_max_height(ps, pt, radius_m=held_radius_m)
        tz = float(self.robot.table_z)
        if h_peak <= tz + FIELD_RES_M:
            return False, max(float(ps[2]), float(pt[2]))
        drop_eff = max(0.0, float(held_drop_m))
        z_clear = h_peak + drop_eff + self.portal_margin_m
        z_low = min(float(ps[2]), float(pt[2]))
        z_bottom_low = z_low - drop_eff
        needed = bool(z_clear > z_low + FIELD_TRANSIT_Z_SLACK_M and h_peak > z_bottom_low - FIELD_TRANSIT_Z_SLACK_M)
        return needed, z_clear

    def check_trajectory_collision(
        self,
        pts_world: np.ndarray,
        p_start: np.ndarray,
        p_tgt: np.ndarray,
        *,
        held_drop_m: float = 0.0,
        held_radius_m: float = 0.0,
        exclude_terminal_m: float | None = None,
    ) -> tuple[bool, float, np.ndarray | None]:
        self._ensure_grid()
        if not self.has_obstacles():
            return False, 1.0, None
        ex_r = self.terminal_cone_radius_m if exclude_terminal_m is None else float(exclude_terminal_m)
        pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
        ps = np.asarray(p_start, dtype=np.float64).reshape(3)
        pt = np.asarray(p_tgt, dtype=np.float64).reshape(3)
        tz = float(self.robot.table_z)
        dense_pts: list[np.ndarray] = []
        for idx, p in enumerate(pts):
            if idx == 0:
                dense_pts.append(p)
                continue
            p_prev = pts[idx - 1]
            seg_len = float(np.linalg.norm(p - p_prev))
            n_sub = max(1, int(math.ceil(seg_len / FIELD_SUBSTEP_M)))
            for s in range(1, n_sub + 1):
                frac = float(s) / float(n_sub)
                dense_pts.append((1.0 - frac) * p_prev + frac * p)
        min_clr = 1.0
        for p in dense_pts:
            if math.hypot(p[0] - ps[0], p[1] - ps[1]) <= ex_r or math.hypot(p[0] - pt[0], p[1] - pt[1]) <= ex_r:
                continue
            h_obs = self._footprint_height(float(p[0]), float(p[1]), held_radius_m)
            if h_obs <= tz + FIELD_RES_M:
                continue
            clr = (float(p[2]) - max(0.0, float(held_drop_m))) - h_obs
            min_clr = min(min_clr, clr)
            if clr < -FIELD_COLLISION_TOL_M:
                return True, clr, np.array([float(p[0]), float(p[1]), h_obs], dtype=np.float64)
        return False, min_clr, None

    def summary(self) -> dict[str, Any]:
        self._ensure_grid()
        tz = float(self.robot.table_z)
        elev_mask = self.dilated_h > (tz + FIELD_RES_M)
        max_h = float(np.max(self.dilated_h)) if self.dilated_h.size else tz
        return {
            "ok": True,
            "resolution_m": FIELD_RES_M,
            "table_z": round(tz, 4) if self.robot.measured_table_z is not None else None,
            "bounds_xy": [round(self._x_min, 3), round(self._x_max, 3), round(self._y_min, 3), round(self._y_max, 3)],
            "grid_shape": [self._ny, self._nx],
            "max_height_m": round(max_h, 4) if self.robot.measured_table_z is not None else None,
            "max_elevation_above_table_m": round(max(0.0, max_h - tz), 4) if self.robot.measured_table_z is not None else None,
            "num_elevated_cells": int(np.count_nonzero(elev_mask)),
            "num_low_obstacle_cells": int(np.count_nonzero(self.low_h >= 0.04)) if self.low_h.size else 0,
            "max_low_obstacle_m": round(float(np.max(self.low_h)), 4) if self.low_h.size else 0.0,
            "points_used": int(self._points_used),
            "last_seq": int(self._last_seq),
        }


DEX_FINGER_ORDER: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
DEX_FINGER_SHORT: dict[str, str] = {
    "thumb": "T",
    "index": "I",
    "middle": "M",
    "ring": "R",
    "pinky": "P",
}
DEX_FINGER_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "thumb": (255, 55, 55),
    "index": (45, 235, 85),
    "middle": (65, 165, 255),
    "ring": (255, 215, 0),
    "pinky": (235, 75, 255),
}


def draw_dex_hand_overlay(
    vis_rgb: np.ndarray,
    cm: CameraModel | None,
    robot: RobotSpec,
    snap: Snapshot,
    *,
    arms: tuple[str, ...] = ("left", "right"),
    arm_overrides: dict[str, tuple[np.ndarray, np.ndarray | None]] | None = None,
    crop_box: tuple[int, int, int, int] | None = None,
    raw_wh: tuple[int, int] | None = None,
    draw_tip_labels: bool = False,
    draw_legend: bool = True,
    line_thickness: int = 2,
    fingertips_only: bool = True,
) -> bool:
    """Draw color-coded 5-fingertip contact dots (or full skeleton when fingertips_only=False)."""
    if cm is None or vis_rgb is None or vis_rgb.ndim < 3 or not getattr(robot.cfg_spec, "is_dex_hand", False):
        return False
    vis_h, vis_w = int(vis_rgb.shape[0]), int(vis_rgb.shape[1])
    if vis_h <= 0 or vis_w <= 0:
        return False
    cm_w = float(max(1, int(getattr(cm, "width", vis_w))))
    cm_h = float(max(1, int(getattr(cm, "height", vis_h))))
    if crop_box is not None:
        x0, y0, x1, y1 = crop_box
        rw = float(max(1, raw_wh[0])) if raw_wh is not None else cm_w
        rh = float(max(1, raw_wh[1])) if raw_wh is not None else cm_h
        u_scale = rw / cm_w
        v_scale = rh / cm_h
        sx = float(vis_w) / float(max(1, x1 - x0))
        sy = float(vis_h) / float(max(1, y1 - y0))
    else:
        x0 = y0 = 0
        u_scale = v_scale = 1.0
        sx = float(vis_w) / cm_w
        sy = float(vis_h) / cm_h

    def _to_vis(pt_world: np.ndarray) -> tuple[int, int] | None:
        pt_v = np.asarray(pt_world, dtype=np.float64).reshape(1, 3)
        uv_arr, z_arr = cm.project(pt_v)
        if not np.isfinite(z_arr[0]):
            return None
        if cm.distortion_model == "fisheye" and cm.dist_coeffs is not None and cm.dist_coeffs.size == 4:
            cam_pt = (cm.T_opt_base[:3, :3] @ pt_v[0]) + cm.T_opt_base[:3, 3]
            dist = float(np.linalg.norm(cam_pt))
            if dist <= 0.02 or float(cam_pt[2]) < -0.26 * dist:
                return None
        elif float(z_arr[0]) <= 0.02:
            return None
        u_val, v_val = float(uv_arr[0, 0]), float(uv_arr[0, 1])
        if not (math.isfinite(u_val) and math.isfinite(v_val)):
            return None
        px = int(round(((u_val + .5) * u_scale - x0) * sx - .5))
        py = int(round(((v_val + .5) * v_scale - y0) * sy - .5))
        return (px, py)

    def _in_vis(pt_px: tuple[int, int] | None, pad: int = 0) -> bool:
        return pt_px is not None and (-pad <= pt_px[0] < vis_w + pad) and (-pad <= pt_px[1] < vis_h + pad)

    any_drawn = False
    t_line = max(1, int(line_thickness))
    r_joint = max(2, t_line + 1)
    r_tip = max(3, t_line + 2)
    try:
        robot.update_reference_joints(snap)
    except Exception:
        pass

    for arm in arms:
        if arm_overrides is not None and arm in arm_overrides:
            q_arm, q_hand = arm_overrides[arm]
        else:
            arm_st = snap.arms.get(arm)
            if arm_st is None:
                continue
            q_arm = arm_st.joints
            q_hand = arm_st.raw_effector
        try:
            links = robot.finger_links_xyz(arm, q_arm, q_hand, include_pad=True)
        except Exception:
            continue
        if not links:
            continue
        palm_pt = links.get("palm", {}).get("base")
        palm_px = _to_vis(np.asarray(palm_pt, dtype=np.float64)) if palm_pt is not None else None
        palm_visible = _in_vis(palm_px, pad=vis_w // 4)
        arm_prefix = "L" if arm == "left" else "R"

        for fname in DEX_FINGER_ORDER:
            seg = links.get(fname)
            if not seg:
                continue
            col = DEX_FINGER_COLORS_RGB[fname]
            pts_px: list[tuple[int, int]] = []
            if palm_px is not None and palm_visible:
                pts_px.append(palm_px)
            for lk in ("link1", "link2", "link3", "link4", "pad"):
                if lk in seg:
                    p_px = _to_vis(np.asarray(seg[lk], dtype=np.float64))
                    if p_px is not None:
                        pts_px.append(p_px)
            if not any(_in_vis(p) for p in pts_px):
                continue
            any_drawn = True
            if fingertips_only:
                if "link4" in seg or "pad" in seg:
                    p_k = pts_px[-1]
                    if _in_vis(p_k):
                        cv2.circle(vis_rgb, p_k, r_tip + 2, (16, 16, 16), -1, cv2.LINE_AA)
                        cv2.circle(vis_rgb, p_k, r_tip + 1, col, -1, cv2.LINE_AA)
                        cv2.circle(vis_rgb, p_k, r_tip + 1, (255, 255, 255), 1, cv2.LINE_AA)
                        if draw_tip_labels:
                            lbl = f"{arm_prefix}{DEX_FINGER_SHORT[fname]}" if len(arms) > 1 else DEX_FINGER_SHORT[fname]
                            tx, ty = min(vis_w - 18, p_k[0] + r_tip + 3), max(12, p_k[1] - 2)
                            cv2.putText(vis_rgb, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (16, 16, 16), 2, cv2.LINE_AA)
                            cv2.putText(vis_rgb, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
                continue
            for i_s in range(len(pts_px) - 1):
                p0, p1 = pts_px[i_s], pts_px[i_s + 1]
                if _in_vis(p0, pad=vis_w // 2) or _in_vis(p1, pad=vis_w // 2):
                    cv2.line(vis_rgb, p0, p1, (16, 16, 16), t_line + 2, cv2.LINE_AA)
                    cv2.line(vis_rgb, p0, p1, col, t_line, cv2.LINE_AA)
            for idx_k, p_k in enumerate(pts_px):
                if not _in_vis(p_k):
                    continue
                is_palm = (idx_k == 0 and palm_px is not None and palm_visible)
                is_tip = (idx_k == len(pts_px) - 1) and ("link4" in seg)
                if is_palm:
                    cv2.circle(vis_rgb, p_k, r_joint + 1, (16, 16, 16), -1, cv2.LINE_AA)
                    cv2.circle(vis_rgb, p_k, r_joint, (245, 245, 245), -1, cv2.LINE_AA)
                elif is_tip:
                    cv2.circle(vis_rgb, p_k, r_tip + 1, (16, 16, 16), -1, cv2.LINE_AA)
                    cv2.circle(vis_rgb, p_k, r_tip, col, -1, cv2.LINE_AA)
                    cv2.circle(vis_rgb, p_k, r_tip, (255, 255, 255), 1, cv2.LINE_AA)
                    if draw_tip_labels:
                        lbl = f"{arm_prefix}{DEX_FINGER_SHORT[fname]}" if len(arms) > 1 else DEX_FINGER_SHORT[fname]
                        tx, ty = min(vis_w - 18, p_k[0] + r_tip + 2), max(12, p_k[1] - 2)
                        cv2.putText(vis_rgb, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (16, 16, 16), 2, cv2.LINE_AA)
                        cv2.putText(vis_rgb, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
                else:
                    cv2.circle(vis_rgb, p_k, r_joint + 1, (16, 16, 16), -1, cv2.LINE_AA)
                    cv2.circle(vis_rgb, p_k, r_joint, col, -1, cv2.LINE_AA)

    if any_drawn and draw_legend and vis_w >= 180 and vis_h >= 120:
        x_cur = 6
        y_base = vis_h - 8
        cv2.rectangle(vis_rgb, (2, vis_h - 20), (min(vis_w - 2, 132), vis_h - 2), (18, 18, 18), -1)
        for fname in DEX_FINGER_ORDER:
            col = DEX_FINGER_COLORS_RGB[fname]
            cv2.circle(vis_rgb, (x_cur + 4, y_base - 3), 3, col, -1, cv2.LINE_AA)
            cv2.putText(
                vis_rgb,
                DEX_FINGER_SHORT[fname],
                (x_cur + 10, y_base),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                col,
                1,
                cv2.LINE_AA,
            )
            x_cur += 24
    return any_drawn
