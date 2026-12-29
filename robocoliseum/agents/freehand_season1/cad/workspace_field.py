"""0-step live 3D workspace elevation / occupancy field H_t(x, y) via URDF robot masking + RoMaV2 stereo."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import maximum_filter

from core_hw.service_clients import LomaClient
from core_hw.state import ARMS, Snapshot
from core_hw.urdf_spec import (
    GRAZING_MIN_RAD,
    MIN_RAY_DEPTH_M,
    POS_TOL_M,
    CameraModel,
    RobotSpec,
    triangulate_rays,
)

# Strictly grounded geometric, sensor, and algorithmic constants
FIELD_RES_M = 0.02  # KIN: 2.0 cm workspace 2.5D heightfield resolution
FIELD_MAX_GAP_M = 0.010  # KIN: 10 mm strict epipolar ray-gap floor rejecting specular table reflections
FIELD_MIN_CERTAINTY = 0.30  # SENSOR: minimum RoMaV2 correspondence certainty
FIELD_MIN_PARALLAX_DEG = 6.0  # KIN: minimum cross-view stereo ray parallax (deg)
FIELD_MIN_VERTICAL_COS = 0.20  # SENSOR: minimum vertical ray cosine rejecting near-horizontal grazing rays
FIELD_Z_FLOOR_SLACK_M = 0.010  # KIN: 10 mm vertical slack below table_z for epipolar noise
FIELD_COLLISION_TOL_M = 0.005  # KIN: 5 mm vertical tolerance before flagging workspace obstacle collision
FIELD_RAY_CLEAR_MARGIN_M = 0.015  # ALG: 15 mm ray-free-space clearance margin for stale cell decay
FIELD_DECAY_ALPHA = 0.25  # ALG: exponential free-space decay retention weight
FIELD_WS_PAD_FRAC = 0.15  # KIN: workspace grid pad fraction of arm_len_m
FIELD_GRID_STEP_M = 0.045  # ALG: uniform tabletop world query grid spacing (m)
FIELD_EDGE_KEYPOINTS_MAX = 160  # ALG: max top-gradient/edge keypoints sampled per head frame
FIELD_QUERIES_MAX = 320  # ALG: max combined uniform + edge queries sent per stereo pair
FIELD_DEDUP_PX = 5.0  # ALG: minimum pixel spacing between sampled query keypoints
FIELD_SOBEL_THRESH = 25.0  # SENSOR: minimum Sobel gradient magnitude for rim/edge keypoint sampling
FIELD_CANNY_LOW = 40.0  # SENSOR: Canny lower hysteresis threshold for edge sampling
FIELD_CANNY_HIGH = 120.0  # SENSOR: Canny upper hysteresis threshold for edge sampling
FIELD_CORRIDOR_STEP_M = 0.008  # ALG: horizontal corridor sampling pitch (m)
FIELD_SUBSTEP_M = 0.005  # ALG: 5 mm segment sub-sampling pitch preventing waypoint wall-skipping
FIELD_TRANSIT_Z_SLACK_M = 0.010  # KIN: 10 mm vertical slack triggering portal lift
FIELD_CELL_BUCKET_PX = 20  # ALG: spatial non-maxima suppression bucket size (px)
FIELD_RAY_START_FRAC = 0.15  # ALG: near-lens ray skip fraction for free-space decay
CUROBO_MAX_CUBOIDS = 48  # ALG: maximum merged obstacle cuboids exported to cuRobo
CUROBO_TABLE_THICKNESS_M = 0.10  # KIN: tabletop collision slab thickness (m)
CUROBO_TABLE_XY_SPAN_M = 1.60  # KIN: tabletop collision slab XY extent (m)


class WorkspaceElevationField:
    """Persistent 2.0 cm 2.5D heightfield H_t(x, y) built in 0 sim steps from URDF-masked multi-view stereo."""

    def __init__(self, robot: RobotSpec):
        self.robot = robot
        self._nx = 0
        self._ny = 0
        self._x_min = 0.0
        self._x_max = 0.0
        self._y_min = 0.0
        self._y_max = 0.0
        self.raw_h: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.dilated_h: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.held_extent: dict[str, dict[str, float]] = {
            a: {"drop_m": 0.0, "radius_m": 0.0} for a in ARMS
        }
        self._last_seq: int = -1
        self._points_used: int = 0
        self._rays_cleared: int = 0
        self._ensure_grid()

    def _ensure_grid(self) -> None:
        bl = self.robot.base_poses["left"][:2, 3]
        br = self.robot.base_poses["right"][:2, 3]
        span = float(self.robot.arm_len_m) * (1.0 + FIELD_WS_PAD_FRAC)
        x_min = min(float(bl[0]), float(br[0])) - span
        x_max = max(float(bl[0]), float(br[0])) + span
        y_min = min(float(bl[1]), float(br[1])) - span
        y_max = max(float(bl[1]), float(br[1])) + span
        nx = max(8, int(math.ceil((x_max - x_min) / FIELD_RES_M)))
        ny = max(8, int(math.ceil((y_max - y_min) / FIELD_RES_M)))
        if (
            self.raw_h.shape != (ny, nx)
            or abs(x_min - self._x_min) > POS_TOL_M
            or abs(y_min - self._y_min) > POS_TOL_M
        ):
            self._x_min = x_min
            self._x_max = x_min + nx * FIELD_RES_M
            self._y_min = y_min
            self._y_max = y_min + ny * FIELD_RES_M
            self._nx = nx
            self._ny = ny
            tz = float(self.robot.table_z)
            self.raw_h = np.full((ny, nx), tz, dtype=np.float64)
            self.dilated_h = np.full((ny, nx), tz, dtype=np.float64)

    def reset(self) -> None:
        self._last_seq = -1
        self._points_used = 0
        self._rays_cleared = 0
        self.held_extent = {a: {"drop_m": 0.0, "radius_m": 0.0} for a in ARMS}
        self.raw_h = np.zeros((0, 0), dtype=np.float64)
        self.dilated_h = np.zeros((0, 0), dtype=np.float64)
        self._ensure_grid()

    def _xy_to_idx(self, x: float, y: float) -> tuple[int, int] | None:
        if x < self._x_min or x >= self._x_max or y < self._y_min or y >= self._y_max:
            return None
        ix = int((x - self._x_min) / FIELD_RES_M)
        iy = int((y - self._y_min) / FIELD_RES_M)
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
        """URDF-grounded terminal carve radius derived from open jaw span."""
        return 0.5 * float(self.robot.jaw_max_m)

    @property
    def portal_margin_m(self) -> float:
        """URDF-grounded vertical clearance margin derived from distal finger span."""
        return max(FIELD_RES_M, float(self.robot.tip_reach) - float(self.robot.grasp_reach))

    def has_obstacles(self) -> bool:
        if self.dilated_h.size == 0:
            return False
        return bool(np.any(self.dilated_h > float(self.robot.table_z) + FIELD_RES_M))

    def _refresh_dilation(self) -> None:
        if self.raw_h.size == 0:
            return
        self.dilated_h = maximum_filter(self.raw_h, size=3)

    def ingest_points(
        self,
        points_world: np.ndarray,
        cam_positions: list[np.ndarray] | None = None,
    ) -> int:
        """Fuse validated 3D points into raw_h with ray-free-space decay and 3x3 safety dilation."""
        self._ensure_grid()
        pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        tz = float(self.robot.table_z)
        accepted = 0
        for p in pts:
            if not np.all(np.isfinite(p)):
                continue
            if p[2] < tz - FIELD_Z_FLOOR_SLACK_M or p[2] > tz + float(self.robot.arm_len_m):
                continue
            pz = max(tz, float(p[2]))
            idx = self._xy_to_idx(float(p[0]), float(p[1]))
            if idx is None:
                continue
            ix, iy = idx
            cur = float(self.raw_h[iy, ix])
            if pz >= cur:
                self.raw_h[iy, ix] = pz
            else:
                self.raw_h[iy, ix] = max(pz, FIELD_DECAY_ALPHA * cur + (1.0 - FIELD_DECAY_ALPHA) * pz)
            accepted += 1

            if cam_positions:
                for o in cam_positions:
                    o_arr = np.asarray(o, dtype=np.float64).reshape(3)
                    seg = p - o_arr
                    dist = float(np.linalg.norm(seg))
                    if dist <= 3.0 * FIELD_RES_M:
                        continue
                    n_s = max(2, int(dist / FIELD_RES_M))
                    for k in range(1, n_s - 1):
                        frac = float(k) / float(n_s)
                        if frac < FIELD_RAY_START_FRAC:
                            continue
                        pt_r = o_arr + frac * seg
                        if pt_r[2] > tz + float(self.robot.arm_len_m) or pt_r[2] < tz:
                            continue
                        r_idx = self._xy_to_idx(float(pt_r[0]), float(pt_r[1]))
                        if r_idx is None or r_idx == idx:
                            continue
                        rx, ry = r_idx
                        old_h = float(self.raw_h[ry, rx])
                        if float(pt_r[2]) < old_h - FIELD_RAY_CLEAR_MARGIN_M:
                            floor_r = max(tz, float(pt_r[2]))
                            self.raw_h[ry, rx] = max(
                                tz,
                                FIELD_DECAY_ALPHA * old_h + (1.0 - FIELD_DECAY_ALPHA) * floor_r,
                            )
                            self._rays_cleared += 1

        if accepted > 0:
            self._points_used += accepted
            self._refresh_dilation()
        return accepted

    def _sample_head_queries(
        self,
        head_img: np.ndarray,
        head_cam: CameraModel,
        robot_mask: np.ndarray,
    ) -> list[tuple[float, float]]:
        h, w = head_img.shape[:2]
        mask_pad = cv2.dilate(robot_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        tz = float(self.robot.table_z)

        candidates: list[tuple[float, float]] = []
        # 1. Uniform workspace grid projected into head camera
        xs = np.arange(self._x_min + FIELD_RES_M, self._x_max - FIELD_RES_M, FIELD_GRID_STEP_M)
        ys = np.arange(self._y_min + FIELD_RES_M, self._y_max - FIELD_RES_M, FIELD_GRID_STEP_M)
        if len(xs) > 0 and len(ys) > 0:
            gx, gy = np.meshgrid(xs, ys)
            pts_w = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, tz, dtype=np.float64)])
            uvs, depths = head_cam.project(pts_w)
            for (u, v), d in zip(uvs, depths):
                if d <= MIN_RAY_DEPTH_M:
                    continue
                iu, iv = int(round(float(u))), int(round(float(v)))
                if 2 <= iu < w - 2 and 2 <= iv < h - 2 and not mask_pad[iv, iu]:
                    _, r_dir = head_cam.ray((float(u), float(v)))
                    if abs(float(r_dir[2])) >= FIELD_MIN_VERTICAL_COS:
                        candidates.append((float(u), float(v)))

        # 2. Top image-gradient / edge keypoints (Sobel + Canny) for rims, racks, and lids
        gray = cv2.cvtColor(np.ascontiguousarray(head_img[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        gx_im = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_im = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx_im, gy_im)
        edges = cv2.Canny(gray, FIELD_CANNY_LOW, FIELD_CANNY_HIGH)
        score_map = np.where(edges > 0, mag + FIELD_SOBEL_THRESH, mag)
        score_map[mask_pad] = 0.0

        edge_pts: list[tuple[float, float, float]] = []
        step_b = FIELD_CELL_BUCKET_PX
        for y0 in range(4, h - 4, step_b):
            y1 = min(h - 4, y0 + step_b)
            for x0 in range(4, w - 4, step_b):
                x1 = min(w - 4, x0 + step_b)
                blk = score_map[y0:y1, x0:x1]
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
                du = u_q - eu
                dv = v_q - ev
                if du * du + dv * dv < dedup_r2:
                    return
            selected.append((u_q, v_q))

        for _, ue, ve in edge_pts[:FIELD_EDGE_KEYPOINTS_MAX]:
            _try_add(ue, ve)
            if len(selected) >= FIELD_QUERIES_MAX:
                return selected

        for ug, vg in candidates:
            _try_add(ug, vg)
            if len(selected) >= FIELD_QUERIES_MAX:
                break

        return selected

    def update(
        self,
        snap: Snapshot,
        cam_models: dict[str, CameraModel],
        loma: LomaClient,
        *,
        force: bool = False,
    ) -> bool:
        """Update H_t(x, y) in 0 sim steps from live head + wrist cameras."""
        self._ensure_grid()
        if not force and snap.seq == self._last_seq:
            return False
        if "head" not in snap.images or "head" not in cam_models:
            return False
        wrist_cams = [c for c in ("left_wrist", "right_wrist") if c in snap.images and c in cam_models]
        if not wrist_cams:
            return False

        head_cam = cam_models["head"]
        head_img = snap.images["head"]
        head_mask = self.robot.render_robot_mask(head_cam, snap.arms_in_pictures, exclude_wrist_arm=None)
        queries = self._sample_head_queries(head_img, head_cam, head_mask)
        if not queries:
            self._last_seq = snap.seq
            return False

        q_dict = {f"f{i}": uv for i, uv in enumerate(queries)}
        pts_accepted: list[np.ndarray] = []
        cam_origins: list[np.ndarray] = [head_cam.position.copy()]
        par_floor_deg = max(FIELD_MIN_PARALLAX_DEG, 0.5 * math.degrees(GRAZING_MIN_RAD))
        tz = float(self.robot.table_z)

        for wc in wrist_cams:
            w_cam = cam_models[wc]
            ex_arm = "left" if wc == "left_wrist" else "right"
            w_mask = self.robot.render_robot_mask(w_cam, snap.arms_in_pictures, exclude_wrist_arm=ex_arm)
            try:
                res = loma.match_pair(
                    head_img,
                    snap.images[wc],
                    q_dict,
                    num_keypoints=len(q_dict),
                    filter_threshold=FIELD_MIN_CERTAINTY,
                    prefer_romav2=True,
                )
            except TypeError:
                res = loma.match_pair(
                    head_img,
                    snap.images[wc],
                    q_dict,
                    num_keypoints=len(q_dict),
                    filter_threshold=FIELD_MIN_CERTAINTY,
                )
            except Exception:
                continue

            q_out = res.get("queries") or {}
            if not q_out:
                continue
            cam_origins.append(w_cam.position.copy())
            focal = 0.5 * (head_cam.fx + w_cam.fx)
            for idx_q, uv_h in enumerate(queries):
                info = q_out.get(f"f{idx_q}")
                if not isinstance(info, dict):
                    continue
                uv_w_raw = info.get("uv")
                if uv_w_raw is None:
                    continue
                cert = float(info.get("score", 1.0))
                if cert < FIELD_MIN_CERTAINTY:
                    continue
                u_w, v_w = float(uv_w_raw[0]), float(uv_w_raw[1])
                iu_w, iv_w = int(round(u_w)), int(round(v_w))
                if not (0 <= iu_w < w_cam.width and 0 <= iv_w < w_cam.height) or w_mask[iv_w, iu_w]:
                    continue

                r_h = head_cam.ray(uv_h)
                r_w = w_cam.ray((u_w, v_w))
                if abs(float(r_h[1][2])) < FIELD_MIN_VERTICAL_COS or abs(float(r_w[1][2])) < FIELD_MIN_VERTICAL_COS:
                    continue

                p_w, _, gap_m, par_deg = triangulate_rays([r_h, r_w], focal_px=focal)
                d_h = float(np.dot(p_w - r_h[0], r_h[1]))
                d_w = float(np.dot(p_w - r_w[0], r_w[1]))
                if (
                    np.all(np.isfinite(p_w))
                    and d_h > MIN_RAY_DEPTH_M
                    and d_w > MIN_RAY_DEPTH_M
                    and par_deg >= par_floor_deg
                    and gap_m <= FIELD_MAX_GAP_M
                    and tz - FIELD_Z_FLOOR_SLACK_M <= float(p_w[2]) <= tz + float(self.robot.arm_len_m)
                ):
                    pts_accepted.append(p_w)

        if pts_accepted:
            self.ingest_points(np.asarray(pts_accepted, dtype=np.float64), cam_positions=cam_origins)
        self._last_seq = snap.seq
        return bool(pts_accepted)

    def capture_held_extent(self, arm: str, grasp_xyz: np.ndarray, jaw_gap_m: float = 0.0) -> dict[str, float]:
        """Compute pure inscribed jaw-contact sphere radius from URDF jaw span (zero object priors)."""
        _ = grasp_xyz
        self._ensure_grid()
        gap = min(max(0.0, float(jaw_gap_m)), float(self.robot.jaw_max_m))
        rad_m = 0.5 * gap
        ext = {"drop_m": round(rad_m, 4), "radius_m": round(rad_m, 4)}
        self.held_extent[arm] = ext
        return dict(ext)

    def clear_held_extent(self, arm: str) -> None:
        self.held_extent[arm] = {"drop_m": 0.0, "radius_m": 0.0}

    def get_held_extent(self, arm: str) -> tuple[float, float]:
        ext = self.held_extent.get(arm) or {}
        return float(ext.get("drop_m", 0.0)), float(ext.get("radius_m", 0.0))

    def _footprint_height(self, x: float, y: float, radius_m: float) -> float:
        h_max = self.height_at(x, y, dilated=True)
        if radius_m > POS_TOL_M:
            for dx, dy in ((radius_m, 0.0), (-radius_m, 0.0), (0.0, radius_m), (0.0, -radius_m)):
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
        """Return max elevated H_t(x, y) along XY transit corridor excluding terminal cones."""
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
            d_s = float(np.hypot(px - ps[0], py - ps[1]))
            d_t = float(np.hypot(px - pt[0], py - pt[1]))
            if d_s <= ex_r or d_t <= ex_r:
                continue
            h_loc = self._footprint_height(px, py, radius_m)
            if h_loc > h_peak:
                h_peak = h_loc
        return h_peak

    def needs_portal_lift(
        self,
        p_start: np.ndarray,
        p_tgt: np.ndarray,
        *,
        held_drop_m: float = 0.0,
        held_radius_m: float = 0.0,
    ) -> tuple[bool, float]:
        """Check whether horizontal transit crosses elevated H_t and return (needed, z_clear)."""
        ps = np.asarray(p_start, dtype=np.float64).reshape(3)
        pt = np.asarray(p_tgt, dtype=np.float64).reshape(3)
        h_peak = self.corridor_max_height(ps, pt, radius_m=held_radius_m)
        tz = float(self.robot.table_z)
        if h_peak <= tz + FIELD_RES_M:
            return False, max(float(ps[2]), float(pt[2]))
        z_clear = h_peak + max(0.0, float(held_drop_m)) + self.portal_margin_m
        z_low = min(float(ps[2]), float(pt[2]))
        needed = bool(z_clear > z_low + FIELD_TRANSIT_Z_SLACK_M and h_peak > z_low - FIELD_TRANSIT_Z_SLACK_M)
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
        """Check swept 3D trajectory points against H_t(x, y), excluding URDF terminal cylinders."""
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
            d_s = float(np.hypot(p[0] - ps[0], p[1] - ps[1]))
            d_t = float(np.hypot(p[0] - pt[0], p[1] - pt[1]))
            if d_s <= ex_r or d_t <= ex_r:
                continue
            h_obs = self._footprint_height(float(p[0]), float(p[1]), held_radius_m)
            if h_obs <= tz + FIELD_RES_M:
                continue
            z_eff = float(p[2]) - max(0.0, float(held_drop_m))
            clr = z_eff - h_obs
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
            "table_z": round(tz, 4),
            "bounds_xy": [round(self._x_min, 3), round(self._x_max, 3), round(self._y_min, 3), round(self._y_max, 3)],
            "grid_shape": [self._ny, self._nx],
            "max_height_m": round(max_h, 4),
            "max_elevation_above_table_m": round(max(0.0, max_h - tz), 4),
            "num_elevated_cells": int(np.count_nonzero(elev_mask)),
            "points_used": int(self._points_used),
            "rays_cleared": int(self._rays_cleared),
            "held_extent": {k: dict(v) for k, v in self.held_extent.items()},
            "last_seq": int(self._last_seq),
        }

    def to_curobo_cuboids(
        self,
        *,
        exclude_xy_cylinders: list[Any] | tuple[Any, ...] | None = None,
        max_cuboids: int = CUROBO_MAX_CUBOIDS,
    ) -> list[dict[str, Any]]:
        """Export table cuboid + merged elevated dilated_h cuboids (<=48) excluding terminal carve cylinders."""
        self._ensure_grid()
        tz = float(self.robot.table_z)
        bl = self.robot.base_poses["left"][:2, 3]
        br = self.robot.base_poses["right"][:2, 3]
        tcx = 0.5 * (float(bl[0]) + float(br[0]))
        tcy = 0.5 * (float(bl[1]) + float(br[1]))
        table_cub = {
            "name": "table",
            "pose": [tcx, tcy, tz - 0.5 * CUROBO_TABLE_THICKNESS_M, 1.0, 0.0, 0.0, 0.0],
            "dims": [CUROBO_TABLE_XY_SPAN_M, CUROBO_TABLE_XY_SPAN_M, CUROBO_TABLE_THICKNESS_M],
        }

        if not self.has_obstacles():
            return [table_cub]

        default_r = self.terminal_cone_radius_m
        cyls: list[tuple[float, float, float, float]] = []
        for c in exclude_xy_cylinders or ():
            if isinstance(c, dict):
                xy = c.get("xy") or c.get("center") or (0.0, 0.0)
                r = float(c.get("r", default_r))
                z_min = float(c.get("z_min", -1.0))
                cyls.append((float(xy[0]), float(xy[1]), r, z_min))
            else:
                arr = np.asarray(c, dtype=np.float64).reshape(-1)
                if arr.size >= 2:
                    cyls.append((float(arr[0]), float(arr[1]), default_r, -1.0))

        xs_c = self._x_min + (np.arange(self._nx, dtype=np.float64) + 0.5) * FIELD_RES_M
        ys_c = self._y_min + (np.arange(self._ny, dtype=np.float64) + 0.5) * FIELD_RES_M
        elev = self.dilated_h > (tz + FIELD_RES_M)

        # Exclude 5 cm terminal carve-out cylinders
        if cyls:
            gx, gy = np.meshgrid(xs_c, ys_c)
            for cx, cy, cr, cz_min in cyls:
                in_cyl = ((gx - cx) ** 2 + (gy - cy) ** 2) <= (cr * cr)
                if cz_min > 0.0:
                    in_cyl = in_cyl & (self.dilated_h > cz_min)
                elev = elev & (~in_cyl)

        # Greedy 2D rectangle merging on occupied cells
        visited = np.zeros_like(elev, dtype=bool)
        rects: list[tuple[int, int, int, int, float]] = []
        for iy in range(self._ny):
            ix = 0
            while ix < self._nx:
                if not elev[iy, ix] or visited[iy, ix]:
                    ix += 1
                    continue
                ix_end = ix + 1
                while ix_end < self._nx and elev[iy, ix_end] and not visited[iy, ix_end]:
                    ix_end += 1
                iy_end = iy + 1
                while iy_end < self._ny and np.all(elev[iy_end, ix:ix_end]) and not np.any(visited[iy_end, ix:ix_end]):
                    iy_end += 1
                visited[iy:iy_end, ix:ix_end] = True
                h_peak = float(np.max(self.dilated_h[iy:iy_end, ix:ix_end]))
                rects.append((ix, ix_end, iy, iy_end, h_peak))
                ix = ix_end

        cap = max(1, int(max_cuboids))
        while len(rects) > cap:
            # Merge the two closest/smallest rectangles to stay strictly <= max_cuboids
            rects.sort(key=lambda r: (r[1] - r[0]) * (r[3] - r[2]))
            a = rects.pop(0)
            ax = 0.5 * (a[0] + a[1])
            ay = 0.5 * (a[2] + a[3])
            best_i = 0
            best_d = float("inf")
            for idx_b, b in enumerate(rects):
                bx = 0.5 * (b[0] + b[1])
                by = 0.5 * (b[2] + b[3])
                d2 = (ax - bx) ** 2 + (ay - by) ** 2
                if d2 < best_d:
                    best_d = d2
                    best_i = idx_b
            b = rects.pop(best_i)
            rects.append((min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]), max(a[4], b[4])))

        cuboids: list[dict[str, Any]] = [table_cub]
        for idx_r, (ix0, ix1, iy0, iy1, h_peak) in enumerate(rects):
            dx = float(ix1 - ix0) * FIELD_RES_M
            dy = float(iy1 - iy0) * FIELD_RES_M
            dz = max(FIELD_RES_M, float(h_peak) - tz)
            cx = self._x_min + 0.5 * float(ix0 + ix1) * FIELD_RES_M
            cy = self._y_min + 0.5 * float(iy0 + iy1) * FIELD_RES_M
            cz = tz + 0.5 * dz
            cuboids.append({
                "name": f"occ_{idx_r}",
                "pose": [round(cx, 5), round(cy, 5), round(cz, 5), 1.0, 0.0, 0.0, 0.0],
                "dims": [round(dx, 5), round(dy, 5), round(dz, 5)],
            })
        return cuboids
