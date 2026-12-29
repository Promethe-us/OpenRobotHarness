"""Pure-RGB multi-view adaptive Zoom-In stage filmstrip renderer.

ZERO depth maps, ZERO 2.5D heightfields:
- Pixel density `px_per_m` is computed purely from `cam.fx / median(z_cam_fk)`.
- Every stage in the same local spatial zone shares an EXACT locked crop ROI
  so the decision model can track gripper motion without scale jumping.
- Renders `Clean (t0)` in column 0, followed by `S_k [L_i] INTENT` overlays.
- Always includes `head` and `own_wrist(t0)` (when available), plus `other_wrist(t0)`
  adaptively when >= 1 stage target projects cleanly into its frustum.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any

import cv2
import numpy as np

from .contracts import (
    CameraMeta,
    CameraRigAdapter,
    EffectorGeometry3D,
    PlannedRollout,
    StageKinState,
    StageOp,
)

# RGB color palette (converted to BGR only when encoding if needed; internally RGB!)
COLOR_OPEN_RGB = (0, 235, 255)      # cyan: free/open approach & transit
COLOR_GRASP_RGB = (255, 225, 0)     # yellow: grasp close / contact / insert
COLOR_HOLD_RGB = (255, 125, 40)     # orange: holding motion
COLOR_HELD_BOX_RGB = (255, 165, 60) # amber: approximate held-object ghost box
COLOR_PIN_RGB = (180, 255, 180)     # soft green: table ground-drop pin
COLOR_T0_CHECK_RGB = (230, 230, 230)# light grey: t0 arm reference crosshair
COLOR_BAD_RGB = (255, 55, 55)       # red: conflict highlight border
COLOR_ARROW_RGB = (255, 255, 255)   # white: previous->current motion arrow


@dataclass
class ZoomRendererConfig:
    tile_w: int = 448
    tile_h: int = 336
    margin_tight_m: float = 0.10
    margin_corridor_m: float = 0.12
    min_crop_w: int = 160
    min_crop_h: int = 120
    zone_split_dist_m: float = 0.22
    overlay_alpha: float = 0.76
    jpeg_quality: int = 92
    max_zones: int = 2
    max_stages_per_zone: int = 5
    wrist_zoom_max_frac: float = 0.55
    min_z_cam_m: float = 0.03
    header_h: int = 24


@dataclass
class ZoneRenderResult:
    zone_idx: int
    zone_kind: str  # "tight" | "corridor"
    stage_indices: list[int]  # 0-based indices into ops
    stage_ids: list[str]
    cameras_used: list[str]
    rois: dict[str, tuple[int, int, int, int]]
    px_per_m_tile: dict[str, float]
    filmstrip_rgb: np.ndarray
    filmstrip_jpeg: bytes
    tiles: dict[tuple[str, int], np.ndarray] = field(default_factory=dict)  # (cam_id, col_idx) -> RGB
    oov_flags: dict[tuple[str, int], bool] = field(default_factory=dict)
    decision_jpegs: list[bytes] = field(default_factory=list)
    decision_image_labels: list[str] = field(default_factory=list)
    effector_mode: str = "inner_wall"

    @property
    def description(self) -> str:
        ids = ", ".join(self.stage_ids)
        cams = ", ".join(self.cameras_used)
        return f"Zone {self.zone_idx + 1} ({self.zone_kind}): stages [{ids}], rows=[{cams}]"


def _stage_active_arm(op: StageOp, st: StageKinState) -> str:
    if st.arm and st.arm in st.geometries:
        return st.arm
    if op.arm and op.arm in st.geometries:
        return op.arm
    if st.geometries:
        return sorted(st.geometries.keys())[0]
    return "left"


def _stage_active_arms(op: StageOp, st: StageKinState) -> list[str]:
    """Return all active arms for a stage (both arms for bimanual stages)."""
    if str(op.arm or "").strip().lower() == "both" or str(st.arm or "").strip().lower() == "both":
        both = [a for a in ("left", "right") if a in st.geometries]
        if both:
            return both
    return [_stage_active_arm(op, st)]


def _stage_color_rgb(op: StageOp, geo: EffectorGeometry3D) -> tuple[int, int, int]:
    if op.intent in ("GRASP_CLOSE", "INSERT"):
        return COLOR_GRASP_RGB
    if geo.is_holding or op.intent in ("LIFT", "PLACE_OPEN"):
        return COLOR_HOLD_RGB
    return COLOR_OPEN_RGB


def partition_stage_zones(
    ops: list[StageOp],
    rollout: PlannedRollout,
    *,
    split_dist_m: float = 0.22,
    max_zones: int = 2,
    max_stages_per_zone: int = 5,
) -> list[tuple[str, list[int]]]:
    """Group consecutive stages into local spatial zones to keep zoom crops razor sharp."""
    n = min(len(ops), len(rollout.stage_states))
    if n == 0:
        return []

    zones: list[tuple[str, list[int]]] = []
    cur: list[int] = [0]
    anchor_xyz: np.ndarray | None = None
    st0 = rollout.stage_states[0]
    arm0 = _stage_active_arms(ops[0], st0)[0]
    if arm0 in st0.geometries:
        anchor_xyz = np.asarray(st0.geometries[arm0].grasp_xyz, dtype=np.float64).reshape(3)

    for i in range(1, n):
        st = rollout.stage_states[i]
        arm = _stage_active_arms(ops[i], st)[0]
        xyz = (
            np.asarray(st.geometries[arm].grasp_xyz, dtype=np.float64).reshape(3)
            if arm in st.geometries
            else anchor_xyz
        )
        dist = float(np.linalg.norm(xyz - anchor_xyz)) if (xyz is not None and anchor_xyz is not None) else 0.0
        if len(cur) >= max_stages_per_zone or (dist > split_dist_m and len(zones) + 1 < max_zones):
            kind = _classify_zone_kind(ops, rollout, cur)
            zones.append((kind, cur))
            cur = [i]
            anchor_xyz = xyz
        else:
            cur.append(i)
            if anchor_xyz is None:
                anchor_xyz = xyz

    if cur:
        zones.append((_classify_zone_kind(ops, rollout, cur), cur))

    # Respect max_zones cap by merging tail into last zone as a corridor view
    while len(zones) > max_zones and len(zones) >= 2:
        _, tail = zones.pop()
        _, prev = zones.pop()
        merged = prev + tail
        zones.append(("corridor", merged))
    return zones


def _classify_zone_kind(ops: list[StageOp], rollout: PlannedRollout, idxs: list[int]) -> str:
    pts: list[np.ndarray] = []
    for i in idxs:
        st = rollout.stage_states[i]
        arm = _stage_active_arm(ops[i], st)
        if arm in st.geometries:
            pts.append(np.asarray(st.geometries[arm].grasp_xyz, dtype=np.float64).reshape(3))
    if len(pts) >= 2:
        arr = np.vstack(pts)
        span = float(np.max(np.linalg.norm(arr - arr[0], axis=1)))
        if span > 0.25:
            return "corridor"
    return "tight"


def _zone_3d_points(
    ops: list[StageOp],
    rollout: PlannedRollout,
    idxs: list[int],
    table_z: float | None,
    *,
    include_t0: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (all_box_points, target_grasp_points) in world frame."""
    all_pts: list[np.ndarray] = []
    tgt_pts: list[np.ndarray] = []
    active_arms: set[str] = set()
    for i in idxs:
        active_arms.update(_stage_active_arms(ops[i], rollout.stage_states[i]))
    if include_t0:
        for arm in active_arms:
            g0 = rollout.t0_geometries.get(arm)
            if g0 is not None:
                # Include t0 grasp center (not full shoulder) to keep grasp zone tight if far away
                p0 = np.asarray(g0.grasp_xyz, dtype=np.float64).reshape(3)
                if not idxs:
                    all_pts.append(p0)
                else:
                    st_first = rollout.stage_states[idxs[0]]
                    if arm in st_first.geometries:
                        d0 = float(np.linalg.norm(p0 - st_first.geometries[arm].grasp_xyz))
                        if d0 <= 0.16:
                            all_pts.append(g0.all_points())
    for i in idxs:
        st = rollout.stage_states[i]
        for arm in active_arms:
            g = st.geometries.get(arm)
            if g is None:
                continue
            pts_g = g.all_points()
            all_pts.append(pts_g)
            gp = np.asarray(g.grasp_xyz, dtype=np.float64).reshape(3)
            tgt_pts.append(gp)
            # Include table ground-drop point only if reasonably close to grasp height
            if table_z is not None and 0.0 <= gp[2] - table_z <= 0.25:
                all_pts.append(np.array([gp[0], gp[1], table_z], dtype=np.float64))
        if st.midpoint_geometries:
            for arm in active_arms:
                gm = st.midpoint_geometries.get(arm)
                if gm is not None:
                    all_pts.append(np.asarray(gm.grasp_xyz, dtype=np.float64).reshape(3))
        if st.path_xyz:
            for arm in active_arms:
                parr = st.path_xyz.get(arm)
                if parr is not None and np.asarray(parr).size >= 3:
                    all_pts.append(np.asarray(parr, dtype=np.float64).reshape(-1, 3))
    if not all_pts:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    all_arr = np.vstack(all_pts)
    tgt_arr = np.vstack(tgt_pts) if tgt_pts else all_arr[:1]
    return all_arr, tgt_arr


def compute_locked_roi(
    rig: CameraRigAdapter,
    cam: CameraMeta,
    pts_world: np.ndarray,
    *,
    margin_m: float = 0.10,
    min_crop_w: int = 160,
    min_crop_h: int = 120,
    aspect: float = 4.0 / 3.0,
    min_z_cam_m: float = 0.03,
    keep_full_if_large_frac: float | None = None,
) -> tuple[tuple[int, int, int, int], float] | None:
    """Compute a locked physical-margin 4:3 ROI `[u0, v0, u1, v1]` and `px_per_m` using FK depth."""
    if pts_world.shape[0] == 0:
        return None
    uv, z_cam, in_front = rig.project(cam.cam_id, pts_world)
    vis = in_front & np.isfinite(z_cam) & (z_cam >= min_z_cam_m) & np.all(np.isfinite(uv), axis=1)
    in_bounds = (
        vis
        & (uv[:, 0] >= -0.05 * cam.width)
        & (uv[:, 0] <= 1.05 * cam.width)
        & (uv[:, 1] >= -0.05 * cam.height)
        & (uv[:, 1] <= 1.05 * cam.height)
    )
    if not np.any(in_bounds):
        return None

    uv_b = uv[in_bounds]
    z_med = float(np.median(z_cam[in_bounds]))
    px_per_m = float(cam.fx) / max(z_med, 0.12)
    margin_px = max(36.0, float(margin_m) * px_per_m)

    u0 = float(np.min(uv_b[:, 0])) - margin_px
    u1 = float(np.max(uv_b[:, 0])) + margin_px
    v0 = float(np.min(uv_b[:, 1])) - margin_px
    v1 = float(np.max(uv_b[:, 1])) + margin_px

    # Clamp raw box inside frame first to measure coverage fraction
    u0_c, u1_c = max(0.0, u0), min(float(cam.width), u1)
    v0_c, v1_c = max(0.0, v0), min(float(cam.height), v1)
    if keep_full_if_large_frac is not None:
        raw_area = max(1.0, (u1_c - u0_c) * (v1_c - v0_c))
        if raw_area / max(1.0, float(cam.width * cam.height)) >= keep_full_if_large_frac:
            return (0, 0, cam.width, cam.height), px_per_m

    cx = 0.5 * (u0 + u1)
    cy = 0.5 * (v0 + v1)
    bw = max(float(min_crop_w), u1 - u0)
    bh = max(float(min_crop_h), v1 - v0)

    # Normalize to target aspect ratio (4:3)
    if bw / max(bh, 1.0) < aspect:
        bw = bh * aspect
    else:
        bh = bw / aspect

    if bw > cam.width:
        bw = float(cam.width)
        bh = min(float(cam.height), bw / aspect)
    if bh > cam.height:
        bh = float(cam.height)
        bw = min(float(cam.width), bh * aspect)

    iu0 = int(round(cx - 0.5 * bw))
    iv0 = int(round(cy - 0.5 * bh))
    iu1 = iu0 + int(round(bw))
    iv1 = iv0 + int(round(bh))

    if iu0 < 0:
        iu1 = min(cam.width, iu1 - iu0)
        iu0 = 0
    if iv0 < 0:
        iv1 = min(cam.height, iv1 - iv0)
        iv0 = 0
    if iu1 > cam.width:
        iu0 = max(0, iu0 - (iu1 - cam.width))
        iu1 = cam.width
    if iv1 > cam.height:
        iv0 = max(0, iv0 - (iv1 - cam.height))
        iv1 = cam.height

    iu1 = max(iu0 + 16, min(cam.width, iu1))
    iv1 = max(iv0 + 16, min(cam.height, iv1))
    return (iu0, iv0, iu1, iv1), px_per_m


def _clip_segment_to_canvas(
    canvas: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    if not (math.isfinite(p0[0]) and math.isfinite(p0[1]) and math.isfinite(p1[0]) and math.isfinite(p1[1])):
        return None
    h, w = int(canvas.shape[0]), int(canvas.shape[1])
    if w <= 1 or h <= 1:
        return None
    # Guard against extreme projected coordinates overflowing int32 in cv2.clipLine
    lim = 1e6
    x0, y0 = float(np.clip(p0[0], -lim, lim)), float(np.clip(p0[1], -lim, lim))
    x1, y1 = float(np.clip(p1[0], -lim, lim)), float(np.clip(p1[1], -lim, lim))
    a = (int(round(x0)), int(round(y0)))
    b = (int(round(x1)), int(round(y1)))
    ok, ac, bc = cv2.clipLine((0, 0, w, h), a, b)
    if not ok:
        return None
    return ac, bc


def _draw_dashed_line(
    canvas: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int],
    *,
    thickness: int = 1,
    dash_px: int = 5,
    gap_px: int = 4,
) -> None:
    clipped = _clip_segment_to_canvas(canvas, p0, p1)
    if clipped is None:
        return
    a_c, b_c = clipped
    dx = float(b_c[0] - a_c[0])
    dy = float(b_c[1] - a_c[1])
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    ux, uy = dx / dist, dy / dist
    step = dash_px + gap_px
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash_px)
        a = (int(round(a_c[0] + ux * pos)), int(round(a_c[1] + uy * pos)))
        b = (int(round(a_c[0] + ux * end)), int(round(a_c[1] + uy * end)))
        cv2.line(canvas, a, b, color, thickness, cv2.LINE_AA)
        pos += step


def _draw_crosshair(
    canvas: np.ndarray,
    pt: tuple[float, float],
    color: tuple[int, int, int],
    *,
    radius: int = 5,
    thickness: int = 1,
) -> None:
    x, y = int(round(pt[0])), int(round(pt[1]))
    cv2.line(canvas, (x - radius, y), (x + radius, y), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x, y - radius), (x, y + radius), color, thickness, cv2.LINE_AA)


def _crop_and_resize(
    img_rgb: np.ndarray,
    roi: tuple[int, int, int, int],
    tile_w: int,
    tile_h: int,
    *,
    cam_wh: tuple[int, int] | None = None,
) -> np.ndarray:
    img_h, img_w = img_rgb.shape[:2]
    if img_h <= 0 or img_w <= 0:
        return np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
    u0, v0, u1, v1 = float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3])
    if cam_wh is not None and cam_wh[0] > 0 and cam_wh[1] > 0 and (img_w, img_h) != (int(cam_wh[0]), int(cam_wh[1])):
        sx_img = float(img_w) / float(cam_wh[0])
        sy_img = float(img_h) / float(cam_wh[1])
        u0 *= sx_img
        u1 *= sx_img
        v0 *= sy_img
        v1 *= sy_img
    iu0 = max(0, min(img_w - 1, int(round(u0))))
    iv0 = max(0, min(img_h - 1, int(round(v0))))
    iu1 = max(iu0 + 1, min(img_w, int(round(u1))))
    iv1 = max(iv0 + 1, min(img_h, int(round(v1))))
    crop = img_rgb[iv0:iv1, iu0:iu1]
    if crop.size == 0:
        return np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
    cw, ch = iu1 - iu0, iv1 - iv0
    interp = cv2.INTER_AREA if (cw > tile_w or ch > tile_h) else cv2.INTER_LINEAR
    return cv2.resize(crop, (tile_w, tile_h), interpolation=interp)


def _to_tile_px(
    uv_full: np.ndarray,
    roi: tuple[int, int, int, int],
    tile_w: int,
    tile_h: int,
) -> np.ndarray:
    u0, v0, u1, v1 = roi
    sx = float(tile_w) / max(1.0, float(u1 - u0))
    sy = float(tile_h) / max(1.0, float(v1 - v0))
    out = np.empty_like(uv_full, dtype=np.float64)
    out[:, 0] = ((uv_full[:, 0] + 0.5) - u0) * sx - 0.5
    out[:, 1] = ((uv_full[:, 1] + 0.5) - v0) * sy - 0.5
    return out


def _draw_scale_bar(tile: np.ndarray, px_per_m_tile: float, *, bar_m: float = 0.02) -> None:
    bar_px = int(round(bar_m * px_per_m_tile))
    if bar_px < 10 or bar_px > tile.shape[1] - 28:
        return
    h = tile.shape[0]
    x0, y0 = 12, h - 14
    x1 = x0 + bar_px
    # Dark backing for guaranteed contrast on bright/dark tables
    cv2.line(tile, (x0, y0), (x1, y0), (15, 15, 15), 4, cv2.LINE_AA)
    cv2.line(tile, (x0, y0 - 4), (x0, y0 + 4), (15, 15, 15), 3, cv2.LINE_AA)
    cv2.line(tile, (x1, y0 - 4), (x1, y0 + 4), (15, 15, 15), 3, cv2.LINE_AA)
    cv2.line(tile, (x0, y0), (x1, y0), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(tile, (x0, y0 - 4), (x0, y0 + 4), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(tile, (x1, y0 - 4), (x1, y0 + 4), (255, 255, 255), 1, cv2.LINE_AA)
    label = f"{int(round(bar_m * 100))}cm"
    cv2.putText(tile, label, (x1 + 5, y0 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (15, 15, 15), 3, cv2.LINE_AA)
    cv2.putText(tile, label, (x1 + 5, y0 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)


def _draw_badge(tile: np.ndarray, text: str, *, bg: tuple[int, int, int] = (20, 22, 26), fg: tuple[int, int, int] = (255, 255, 255)) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.44
    (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
    cv2.rectangle(tile, (0, 0), (min(tile.shape[1], tw + 12), th + 10), bg, -1)
    cv2.putText(tile, text, (6, th + 4), font, scale, fg, 1, cv2.LINE_AA)


def _draw_chevron_arrow(
    canvas: np.ndarray,
    p_from: tuple[float, float],
    p_to: tuple[float, float],
    color: tuple[int, int, int],
    *,
    size: float = 7.0,
    thickness: int = 2,
    halo: bool = True,
) -> None:
    """Draw a crisp V-chevron directional arrowhead pointing from `p_from -> p_to`."""
    dx = float(p_to[0] - p_from[0])
    dy = float(p_to[1] - p_from[1])
    norm = math.hypot(dx, dy)
    if norm < 1e-3:
        return
    ux, uy = dx / norm, dy / norm
    px, py = -uy, ux
    tip = (int(round(p_to[0])), int(round(p_to[1])))
    wing_l = (int(round(p_to[0] - size * ux + 0.58 * size * px)), int(round(p_to[1] - size * uy + 0.58 * size * py)))
    wing_r = (int(round(p_to[0] - size * ux - 0.58 * size * px)), int(round(p_to[1] - size * uy - 0.58 * size * py)))
    if halo:
        cv2.line(canvas, wing_l, tip, (15, 15, 15), thickness + 2, cv2.LINE_AA)
        cv2.line(canvas, wing_r, tip, (15, 15, 15), thickness + 2, cv2.LINE_AA)
    cv2.line(canvas, wing_l, tip, color, thickness, cv2.LINE_AA)
    cv2.line(canvas, wing_r, tip, color, thickness, cv2.LINE_AA)


def _sample_arc_point_and_tangent(
    pts_px: np.ndarray,
    vis_mask: np.ndarray,
    frac: float,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Return `(p_from, p_to)` along visible polyline at arc-length fraction `frac`."""
    segs: list[tuple[int, int, float]] = []
    total = 0.0
    for i in range(pts_px.shape[0] - 1):
        if vis_mask[i] and vis_mask[i + 1]:
            d = math.hypot(float(pts_px[i + 1, 0] - pts_px[i, 0]), float(pts_px[i + 1, 1] - pts_px[i, 1]))
            if d > 1e-3:
                segs.append((i, i + 1, d))
                total += d
    if not segs or total < 1e-3:
        return None
    target_d = max(0.0, min(total, float(frac) * total))
    acc = 0.0
    for i0, i1, d in segs:
        if acc + d >= target_d or (i0, i1) == segs[-1][:2]:
            t = 0.0 if d <= 1e-6 else (target_d - acc) / d
            p_to = (
                float(pts_px[i0, 0] + t * (pts_px[i1, 0] - pts_px[i0, 0])),
                float(pts_px[i0, 1] + t * (pts_px[i1, 1] - pts_px[i0, 1])),
            )
            p_from = (float(pts_px[i0, 0]), float(pts_px[i0, 1]))
            if math.hypot(p_to[0] - p_from[0], p_to[1] - p_from[1]) < 1.0:
                p_from = (p_to[0] - float(pts_px[i1, 0] - pts_px[i0, 0]), p_to[1] - float(pts_px[i1, 1] - pts_px[i0, 1]))
            return p_from, p_to
        acc += d
    return None


def _polyline_arc_len(pts_px: np.ndarray, vis_mask: np.ndarray) -> float:
    return sum(
        math.hypot(float(pts_px[i + 1, 0] - pts_px[i, 0]), float(pts_px[i + 1, 1] - pts_px[i, 1]))
        for i in range(pts_px.shape[0] - 1)
        if vis_mask[i] and vis_mask[i + 1]
    )


def _draw_polyline_px(
    canvas: np.ndarray,
    pts_px: np.ndarray,
    vis_mask: np.ndarray,
    color: tuple[int, int, int],
    *,
    thickness: int = 2,
    halo_thickness: int = 0,
    dashed: bool = False,
    dash_px: int = 5,
    gap_px: int = 4,
) -> None:
    """Draw a projected polyline clipped strictly to the tile bounds, skipping invalid segments."""
    n = pts_px.shape[0]
    if n < 2:
        return
    if halo_thickness > 0 and not dashed:
        for i in range(n - 1):
            if vis_mask[i] and vis_mask[i + 1]:
                clipped = _clip_segment_to_canvas(
                    canvas,
                    (float(pts_px[i, 0]), float(pts_px[i, 1])),
                    (float(pts_px[i + 1, 0]), float(pts_px[i + 1, 1])),
                )
                if clipped is not None:
                    cv2.line(canvas, clipped[0], clipped[1], (15, 15, 15), halo_thickness, cv2.LINE_AA)
    for i in range(n - 1):
        if vis_mask[i] and vis_mask[i + 1]:
            if dashed:
                _draw_dashed_line(
                    canvas,
                    (float(pts_px[i, 0]), float(pts_px[i, 1])),
                    (float(pts_px[i + 1, 0]), float(pts_px[i + 1, 1])),
                    color,
                    thickness=thickness,
                    dash_px=dash_px,
                    gap_px=gap_px,
                )
            else:
                clipped = _clip_segment_to_canvas(
                    canvas,
                    (float(pts_px[i, 0]), float(pts_px[i, 1])),
                    (float(pts_px[i + 1, 0]), float(pts_px[i + 1, 1])),
                )
                if clipped is not None:
                    cv2.line(canvas, clipped[0], clipped[1], color, thickness, cv2.LINE_AA)


def _render_stage_tile(
    base_tile: np.ndarray,
    rig: CameraRigAdapter,
    cam: CameraMeta,
    roi: tuple[int, int, int, int],
    px_per_m_tile: float,
    op: StageOp,
    st: StageKinState,
    prev_grasp_xyz: np.ndarray | dict[str, np.ndarray] | None,
    t0_geo: EffectorGeometry3D | dict[str, EffectorGeometry3D] | None,
    table_z: float | None,
    cfg: ZoomRendererConfig,
    *,
    prior_paths: list[np.ndarray] | dict[str, list[np.ndarray]] | None = None,
    cur_path: np.ndarray | dict[str, np.ndarray] | None = None,
    cur_tip_paths: list[tuple[tuple[int, int, int], np.ndarray]] | dict[str, list[tuple[tuple[int, int, int], np.ndarray]]] | None = None,
) -> tuple[np.ndarray, bool]:
    """Render one stage projection (single-arm or bimanual) onto a locked RGB tile; returns (tile_rgb, is_oov)."""
    tile = base_tile.copy()
    if not cam.project_enabled:
        _draw_badge(tile, f"{cam.cam_id} REF(t0)", bg=(45, 50, 58), fg=(220, 225, 230))
        cv2.putText(
            tile,
            "NO t0 PROJ",
            (10, tile.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        return tile, True

    arms_stage = [a for a in _stage_active_arms(op, st) if a in st.geometries]
    if not arms_stage:
        return tile, True

    u0, v0, u1, v1 = roi
    any_inside = False
    for arm in arms_stage:
        geo_chk = st.geometries[arm]
        all_pts = geo_chk.all_points()
        uv_all, z_all, in_front_all = rig.project(cam.cam_id, all_pts)
        vis = in_front_all & np.isfinite(z_all) & (z_all >= cfg.min_z_cam_m) & np.all(np.isfinite(uv_all), axis=1)
        inside = vis & (uv_all[:, 0] >= u0 - 4) & (uv_all[:, 0] <= u1 + 4) & (uv_all[:, 1] >= v0 - 4) & (uv_all[:, 1] <= v1 + 4)
        if np.any(inside):
            any_inside = True
            break
    if not any_inside:
        _draw_badge(tile, f"{op.span.label} OOV", bg=(70, 35, 35), fg=(255, 210, 210))
        cv2.putText(
            tile,
            "OUT OF t0 VIEW",
            (tile.shape[1] // 2 - 58, tile.shape[0] // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 215, 215),
            2,
            cv2.LINE_AA,
        )
        return tile, True

    overlay = tile.copy()
    badge_col = _stage_color_rgb(op, st.geometries[arms_stage[0]])

    for arm in arms_stage:
        geo = st.geometries[arm]
        col = _stage_color_rgb(op, geo)
        if isinstance(prev_grasp_xyz, dict):
            prev_xyz_a = prev_grasp_xyz.get(arm)
        else:
            prev_xyz_a = prev_grasp_xyz
        if isinstance(prior_paths, dict):
            prior_paths_a = prior_paths.get(arm)
        else:
            prior_paths_a = prior_paths
        if isinstance(cur_path, dict):
            cur_path_a = cur_path.get(arm)
        else:
            cur_path_a = cur_path
        if isinstance(cur_tip_paths, dict):
            cur_tip_paths_a = cur_tip_paths.get(arm)
        else:
            cur_tip_paths_a = cur_tip_paths

        # 1a. Cumulative prior trajectory trail (t0 -> S1 -> ... -> S_{k-1})
        if prior_paths_a:
            for pp in prior_paths_a:
                pp_arr = np.asarray(pp, dtype=np.float64).reshape(-1, 3)
                if pp_arr.shape[0] < 2:
                    continue
                uv_pr, z_pr, f_pr = rig.project(cam.cam_id, pp_arr)
                v_pr = f_pr & np.isfinite(z_pr) & (z_pr >= cfg.min_z_cam_m) & np.all(np.isfinite(uv_pr), axis=1)
                t_pr = _to_tile_px(uv_pr, roi, cfg.tile_w, cfg.tile_h)
                _draw_polyline_px(overlay, t_pr, v_pr, (215, 220, 228), thickness=1, dashed=True, dash_px=4, gap_px=4)
                if _polyline_arc_len(t_pr, v_pr) >= 14.0:
                    mid_pr = _sample_arc_point_and_tangent(t_pr, v_pr, 0.55)
                    if mid_pr is not None:
                        _draw_chevron_arrow(overlay, mid_pr[0], mid_pr[1], (225, 230, 236), size=5.0, thickness=1, halo=True)
                if v_pr[0] and 0 <= t_pr[0, 0] < cfg.tile_w and 0 <= t_pr[0, 1] < cfg.tile_h:
                    pt_s = (int(round(t_pr[0, 0])), int(round(t_pr[0, 1])))
                    cv2.circle(overlay, pt_s, 3, (15, 15, 15), -1, cv2.LINE_AA)
                    cv2.circle(overlay, pt_s, 2, (215, 220, 228), -1, cv2.LINE_AA)
                if v_pr[-1] and 0 <= t_pr[-1, 0] < cfg.tile_w and 0 <= t_pr[-1, 1] < cfg.tile_h:
                    pt_e = (int(round(t_pr[-1, 0])), int(round(t_pr[-1, 1])))
                    cv2.circle(overlay, pt_e, 4, (15, 15, 15), -1, cv2.LINE_AA)
                    cv2.circle(overlay, pt_e, 2, (235, 240, 245), -1, cv2.LINE_AA)

        # 1b. Active swept trajectory curve (S_{k-1} -> S_k) + ground-shadow path
        has_active_trail_end = False
        path_use: np.ndarray | None = None
        if cur_path_a is not None and np.asarray(cur_path_a).size >= 6:
            path_use = np.asarray(cur_path_a, dtype=np.float64).reshape(-1, 3)
        elif prev_xyz_a is not None:
            path_use = np.vstack([prev_xyz_a.reshape(3), geo.grasp_xyz.reshape(3)])

        if path_use is not None and path_use.shape[0] >= 2:
            # Tabletop ground-shadow curve (z = table_z) separates vertical descent vs lateral sweep
            if table_z is not None and np.all((path_use[:, 2] >= table_z - 0.02) & (path_use[:, 2] <= table_z + 0.45)):
                path_gnd = path_use.copy()
                path_gnd[:, 2] = table_z
                uv_gnd, z_gnd, f_gnd = rig.project(cam.cam_id, path_gnd)
                v_gnd = f_gnd & np.isfinite(z_gnd) & (z_gnd >= cfg.min_z_cam_m) & np.all(np.isfinite(uv_gnd), axis=1)
                t_gnd = _to_tile_px(uv_gnd, roi, cfg.tile_w, cfg.tile_h)
                _draw_polyline_px(overlay, t_gnd, v_gnd, COLOR_PIN_RGB, thickness=1, dashed=True, dash_px=4, gap_px=3)
                if _polyline_arc_len(t_gnd, v_gnd) >= 14.0:
                    mid_g = _sample_arc_point_and_tangent(t_gnd, v_gnd, 0.55)
                    if mid_g is not None:
                        _draw_chevron_arrow(overlay, mid_g[0], mid_g[1], COLOR_PIN_RGB, size=5.0, thickness=1, halo=True)

            uv_p, z_p, f_p = rig.project(cam.cam_id, path_use)
            v_p = f_p & np.isfinite(z_p) & (z_p >= cfg.min_z_cam_m) & np.all(np.isfinite(uv_p), axis=1)
            tp = _to_tile_px(uv_p, roi, cfg.tile_w, cfg.tile_h)
            arc_len = _polyline_arc_len(tp, v_p)
            if arc_len >= 4.0:
                has_active_trail_end = True
                _draw_polyline_px(overlay, tp, v_p, col, thickness=3, halo_thickness=5)
                if v_p[0] and 0 <= tp[0, 0] < cfg.tile_w and 0 <= tp[0, 1] < cfg.tile_h:
                    ps0 = (int(round(tp[0, 0])), int(round(tp[0, 1])))
                    cv2.circle(overlay, ps0, 5, (15, 15, 15), -1, cv2.LINE_AA)
                    cv2.circle(overlay, ps0, 4, (245, 248, 250), 1, cv2.LINE_AA)
                if arc_len >= 18.0 and tp.shape[0] >= 4:
                    n_beads = min(4, max(2, int(arc_len // 26)))
                    for bi in range(1, n_beads + 1):
                        idx_b = int(round(bi * (tp.shape[0] - 1) / (n_beads + 1)))
                        if 0 < idx_b < tp.shape[0] - 1 and v_p[idx_b] and 0 <= tp[idx_b, 0] < cfg.tile_w and 0 <= tp[idx_b, 1] < cfg.tile_h:
                            pb = (int(round(tp[idx_b, 0])), int(round(tp[idx_b, 1])))
                            cv2.circle(overlay, pb, 3, (15, 15, 15), -1, cv2.LINE_AA)
                            cv2.circle(overlay, pb, 2, (255, 255, 255), -1, cv2.LINE_AA)
                if arc_len >= 42.0:
                    for af in (0.38, 0.72):
                        seg_a = _sample_arc_point_and_tangent(tp, v_p, af)
                        if seg_a is not None and 0 <= seg_a[1][0] < cfg.tile_w and 0 <= seg_a[1][1] < cfg.tile_h:
                            _draw_chevron_arrow(overlay, seg_a[0], seg_a[1], COLOR_ARROW_RGB, size=7.5, thickness=2, halo=True)
                elif arc_len >= 14.0:
                    seg_a = _sample_arc_point_and_tangent(tp, v_p, 0.55)
                    if seg_a is not None and 0 <= seg_a[1][0] < cfg.tile_w and 0 <= seg_a[1][1] < cfg.tile_h:
                        _draw_chevron_arrow(overlay, seg_a[0], seg_a[1], COLOR_ARROW_RGB, size=7.0, thickness=2, halo=True)
                if v_p[-1] and arc_len >= 5.0:
                    seg_end = _sample_arc_point_and_tangent(tp, v_p, 1.0)
                    if seg_end is not None and 0 <= seg_end[1][0] < cfg.tile_w and 0 <= seg_end[1][1] < cfg.tile_h:
                        _draw_chevron_arrow(overlay, seg_end[0], seg_end[1], COLOR_ARROW_RGB, size=7.0, thickness=2, halo=True)

        # 1c. Subtle fingertip sub-trajectories (e.g. Wuji thumb & index pinch/curl motion)
        if cur_tip_paths_a:
            for tp_col, tp_arr in cur_tip_paths_a:
                t_arr = np.asarray(tp_arr, dtype=np.float64).reshape(-1, 3)
                if t_arr.shape[0] < 2:
                    continue
                uv_t, z_t, f_t = rig.project(cam.cam_id, t_arr)
                v_t = f_t & np.isfinite(z_t) & (z_t >= cfg.min_z_cam_m) & np.all(np.isfinite(uv_t), axis=1)
                t_px = _to_tile_px(uv_t, roi, cfg.tile_w, cfg.tile_h)
                t_len = _polyline_arc_len(t_px, v_t)
                if t_len >= 5.0:
                    _draw_polyline_px(overlay, t_px, v_t, tp_col, thickness=1, halo_thickness=3)
                    if t_len >= 12.0:
                        tip_seg = _sample_arc_point_and_tangent(t_px, v_t, 0.72)
                        if tip_seg is not None and 0 <= tip_seg[1][0] < cfg.tile_w and 0 <= tip_seg[1][1] < cfg.tile_h:
                            _draw_chevron_arrow(overlay, tip_seg[0], tip_seg[1], tp_col, size=4.5, thickness=1, halo=True)

        # 2. Ground-drop pins (table_z vertical reference without depth sensor)
        if geo.render_mode in ("fingertips", "dex_skeleton") and geo.contact_pts:
            c_arr = [np.asarray(cp, dtype=np.float64).reshape(3) for cp in geo.contact_pts]
            pin_idxs: list[int] = [0]
            if len(c_arr) >= 2:
                pin_idxs.append(1)
            if len(c_arr) >= 3:
                low_idx = int(np.argmin([float(p[2]) for p in c_arr]))
                if low_idx not in pin_idxs:
                    pin_idxs.append(low_idx)
            pin_sources = [c_arr[i] for i in pin_idxs[:3]]
        elif geo.render_mode == "inner_wall" and geo.contact_pts:
            pin_sources = [np.asarray(cp, dtype=np.float64).reshape(3) for cp in geo.contact_pts[:2]]
        else:
            pin_sources = [np.asarray(geo.grasp_xyz, dtype=np.float64).reshape(3)]
            for cp in geo.contact_pts[:4]:
                pin_sources.append(np.asarray(cp, dtype=np.float64).reshape(3))
        for ps in pin_sources:
            if table_z is None or ps[2] < table_z - 0.02 or ps[2] - table_z > 0.45:
                continue
            pg = np.array([ps[0], ps[1], table_z], dtype=np.float64)
            uv_pin, z_pin, f_pin = rig.project(cam.cam_id, np.vstack([ps, pg]))
            if np.all(f_pin & (z_pin >= cfg.min_z_cam_m) & np.all(np.isfinite(uv_pin), axis=1)):
                tpin = _to_tile_px(uv_pin, roi, cfg.tile_w, cfg.tile_h)
                _draw_dashed_line(
                    overlay,
                    (float(tpin[0, 0]), float(tpin[0, 1])),
                    (float(tpin[1, 0]), float(tpin[1, 1])),
                    COLOR_PIN_RGB,
                    thickness=1,
                )
                if 0 <= tpin[1, 0] < cfg.tile_w and 0 <= tpin[1, 1] < cfg.tile_h:
                    _draw_crosshair(overlay, (float(tpin[1, 0]), float(tpin[1, 1])), COLOR_PIN_RGB, radius=5, thickness=1)

        # 3. Held-object rigid ghost wireframe box
        if geo.held_box_segments:
            seg_pts = np.vstack([np.asarray(p, dtype=np.float64).reshape(3) for ab in geo.held_box_segments for p in ab])
            uv_h, z_h, f_h = rig.project(cam.cam_id, seg_pts)
            th = _to_tile_px(uv_h, roi, cfg.tile_w, cfg.tile_h)
            for s_idx in range(0, th.shape[0], 2):
                if f_h[s_idx] and f_h[s_idx + 1] and z_h[s_idx] >= cfg.min_z_cam_m and z_h[s_idx + 1] >= cfg.min_z_cam_m:
                    _draw_dashed_line(
                        overlay,
                        (float(th[s_idx, 0]), float(th[s_idx, 1])),
                        (float(th[s_idx + 1, 0]), float(th[s_idx + 1, 1])),
                        COLOR_HELD_BOX_RGB,
                        thickness=1,
                        dash_px=4,
                        gap_px=3,
                    )

        # 4a. Embodiment-specific gripper inner-wall clamping face contours
        if geo.inner_wall_loops:
            fill_layer = overlay.copy()
            polys_draw: list[np.ndarray] = []
            for loop in geo.inner_wall_loops:
                lp_arr = np.asarray(loop, dtype=np.float64).reshape(-1, 3)
                if lp_arr.shape[0] < 3:
                    continue
                uv_l, z_l, f_l = rig.project(cam.cam_id, lp_arr)
                vis_l = f_l & np.isfinite(z_l) & (z_l >= cfg.min_z_cam_m) & np.all(np.isfinite(uv_l), axis=1)
                if int(np.count_nonzero(vis_l)) < 3:
                    continue
                tl = _to_tile_px(uv_l[vis_l], roi, cfg.tile_w, cfg.tile_h)
                poly_i32 = np.round(tl).astype(np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(fill_layer, [poly_i32], col, cv2.LINE_AA)
                polys_draw.append(poly_i32)
            if polys_draw:
                cv2.addWeighted(fill_layer, 0.18, overlay, 0.82, 0.0, dst=overlay)
                for poly_i32 in polys_draw:
                    cv2.polylines(overlay, [poly_i32], True, (15, 15, 15), 4, cv2.LINE_AA)
                    cv2.polylines(overlay, [poly_i32], True, col, 2, cv2.LINE_AA)

        # 4b. Crisp auxiliary segments (centerline pad ticks for inner_wall; full wireframe fallback)
        if geo.segments:
            seg_pts = np.vstack([np.asarray(p, dtype=np.float64).reshape(3) for ab in geo.segments for p in ab])
            uv_s, z_s, f_s = rig.project(cam.cam_id, seg_pts)
            ts = _to_tile_px(uv_s, roi, cfg.tile_w, cfg.tile_h)
            is_tick = geo.render_mode == "inner_wall" and bool(geo.inner_wall_loops)
            h_th = 3 if is_tick else 4
            c_th = 1 if is_tick else 2
            for s_idx in range(0, ts.shape[0], 2):
                if f_s[s_idx] and f_s[s_idx + 1] and z_s[s_idx] >= cfg.min_z_cam_m and z_s[s_idx + 1] >= cfg.min_z_cam_m:
                    clipped = _clip_segment_to_canvas(
                        overlay,
                        (float(ts[s_idx, 0]), float(ts[s_idx, 1])),
                        (float(ts[s_idx + 1, 0]), float(ts[s_idx + 1, 1])),
                    )
                    if clipped is not None:
                        cv2.line(overlay, clipped[0], clipped[1], (15, 15, 15), h_th, cv2.LINE_AA)
                        cv2.line(overlay, clipped[0], clipped[1], col, c_th, cv2.LINE_AA)

        # 4c. Full 5-finger articulated dexterous hand skeleton (only when explicitly requested)
        if geo.render_mode == "dex_skeleton" and geo.finger_chains:
            palm_drawn: tuple[int, int] | None = None
            for _lbl, f_col, chain_3d in geo.finger_chains:
                c_arr = np.asarray(chain_3d, dtype=np.float64).reshape(-1, 3)
                if c_arr.shape[0] < 2:
                    continue
                uv_fc, z_fc, f_fc = rig.project(cam.cam_id, c_arr)
                t_fc = _to_tile_px(uv_fc, roi, cfg.tile_w, cfg.tile_h)
                n_fc = t_fc.shape[0]
                for si in range(n_fc - 1):
                    if (
                        f_fc[si]
                        and f_fc[si + 1]
                        and z_fc[si] >= cfg.min_z_cam_m
                        and z_fc[si + 1] >= cfg.min_z_cam_m
                        and np.all(np.isfinite(t_fc[si]))
                        and np.all(np.isfinite(t_fc[si + 1]))
                    ):
                        clipped = _clip_segment_to_canvas(
                            overlay,
                            (float(t_fc[si, 0]), float(t_fc[si, 1])),
                            (float(t_fc[si + 1, 0]), float(t_fc[si + 1, 1])),
                        )
                        if clipped is not None:
                            cv2.line(overlay, clipped[0], clipped[1], (16, 16, 16), 4, cv2.LINE_AA)
                            cv2.line(overlay, clipped[0], clipped[1], f_col, 2, cv2.LINE_AA)
                for ji in range(1, n_fc - 1):
                    if f_fc[ji] and z_fc[ji] >= cfg.min_z_cam_m and np.all(np.isfinite(t_fc[ji])):
                        jp = (int(round(t_fc[ji, 0])), int(round(t_fc[ji, 1])))
                        cv2.circle(overlay, jp, 4, (16, 16, 16), -1, cv2.LINE_AA)
                        cv2.circle(overlay, jp, 3, f_col, -1, cv2.LINE_AA)
                if geo.palm_xyz is not None and f_fc[0] and z_fc[0] >= cfg.min_z_cam_m and np.all(np.isfinite(t_fc[0])):
                    palm_drawn = (int(round(t_fc[0, 0])), int(round(t_fc[0, 1])))
                if f_fc[-1] and z_fc[-1] >= cfg.min_z_cam_m and np.all(np.isfinite(t_fc[-1])):
                    tp = (int(round(t_fc[-1, 0])), int(round(t_fc[-1, 1])))
                    cv2.circle(overlay, tp, 6, (16, 16, 16), -1, cv2.LINE_AA)
                    cv2.circle(overlay, tp, 5, f_col, -1, cv2.LINE_AA)
                    cv2.circle(overlay, tp, 5, (255, 255, 255), 1, cv2.LINE_AA)
            if palm_drawn is not None:
                cv2.circle(overlay, palm_drawn, 4, (16, 16, 16), -1, cv2.LINE_AA)
                cv2.circle(overlay, palm_drawn, 3, (245, 245, 245), -1, cv2.LINE_AA)

        # 5. Grasp center (grippers only) + contact / fingertip dots
        if geo.render_mode not in ("fingertips", "dex_skeleton"):
            uv_g, z_g, f_g = rig.project(cam.cam_id, np.asarray(geo.grasp_xyz, dtype=np.float64).reshape(1, 3))
            if f_g[0] and z_g[0] >= cfg.min_z_cam_m:
                tg = _to_tile_px(uv_g, roi, cfg.tile_w, cfg.tile_h)[0]
                gc = (int(round(tg[0])), int(round(tg[1])))
                if geo.render_mode == "inner_wall" and has_active_trail_end:
                    cv2.circle(overlay, gc, 3, (15, 15, 15), -1, cv2.LINE_AA)
                    cv2.circle(overlay, gc, 2, col, -1, cv2.LINE_AA)
                else:
                    r_in = 3 if geo.render_mode == "inner_wall" else 4
                    cv2.circle(overlay, gc, r_in + 1, (15, 15, 15), -1, cv2.LINE_AA)
                    cv2.circle(overlay, gc, r_in, col, -1, cv2.LINE_AA)

        if geo.contact_pts and geo.render_mode != "dex_skeleton":
            cp_arr = np.vstack([np.asarray(p, dtype=np.float64).reshape(3) for p in geo.contact_pts])
            uv_c, z_c, f_c = rig.project(cam.cam_id, cp_arr)
            tc = _to_tile_px(uv_c, roi, cfg.tile_w, cfg.tile_h)
            if geo.render_mode == "fingertips":
                for ci in range(tc.shape[0]):
                    if f_c[ci] and z_c[ci] >= cfg.min_z_cam_m and np.all(np.isfinite(tc[ci])):
                        cx_i, cy_i = int(round(tc[ci, 0])), int(round(tc[ci, 1]))
                        if -8 <= cx_i < cfg.tile_w + 8 and -8 <= cy_i < cfg.tile_h + 8:
                            core_col = (
                                geo.contact_colors[ci]
                                if ci < len(geo.contact_colors)
                                else (255, 255, 255)
                            )
                            cv2.circle(overlay, (cx_i, cy_i), 7, (15, 15, 15), -1, cv2.LINE_AA)
                            cv2.circle(overlay, (cx_i, cy_i), 5, core_col, -1, cv2.LINE_AA)
                            cv2.circle(overlay, (cx_i, cy_i), 5, (255, 255, 255), 1, cv2.LINE_AA)
                            if ci < len(geo.contact_labels) and geo.contact_labels[ci]:
                                lbl = str(geo.contact_labels[ci])
                                if len(arms_stage) > 1:
                                    lbl = f"{'L' if arm == 'left' else 'R'}{lbl}"
                                tx = max(2, min(cfg.tile_w - 18, cx_i + 7))
                                ty = max(12, min(cfg.tile_h - 4, cy_i - 4))
                                cv2.putText(overlay, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (15, 15, 15), 2, cv2.LINE_AA)
                                cv2.putText(overlay, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                for ci in range(tc.shape[0]):
                    if f_c[ci] and z_c[ci] >= cfg.min_z_cam_m:
                        cpt = (int(round(tc[ci, 0])), int(round(tc[ci, 1])))
                        cv2.circle(overlay, cpt, 4, (15, 15, 15), -1, cv2.LINE_AA)
                        cv2.circle(overlay, cpt, 2, col, -1, cv2.LINE_AA)

    alpha = float(cfg.overlay_alpha)
    cv2.addWeighted(overlay, alpha, tile, 1.0 - alpha, 0.0, dst=tile)

    # Optional subtle t0 self-check marker on first stage tile
    if t0_geo is not None and op.span.stage_id == "S1":
        t0_map = t0_geo if isinstance(t0_geo, dict) else {arms_stage[0]: t0_geo}
        for arm in arms_stage:
            g0_a = t0_map.get(arm)
            if g0_a is None:
                continue
            uv_0, z_0, f_0 = rig.project(cam.cam_id, np.asarray(g0_a.grasp_xyz, dtype=np.float64).reshape(1, 3))
            if f_0[0] and z_0[0] >= cfg.min_z_cam_m:
                t0p = _to_tile_px(uv_0, roi, cfg.tile_w, cfg.tile_h)[0]
                if 0 <= t0p[0] < cfg.tile_w and 0 <= t0p[1] < cfg.tile_h:
                    _draw_crosshair(tile, (float(t0p[0]), float(t0p[1])), COLOR_T0_CHECK_RGB, radius=6, thickness=1)

    _draw_scale_bar(tile, px_per_m_tile, bar_m=0.02)
    tag = f"{op.span.label} {op.intent}"
    if op.after_contact:
        tag += "*"
    _draw_badge(tile, tag, bg=(18, 22, 28), fg=badge_col)
    return tile, False


def _select_cameras(
    rig: CameraRigAdapter,
    moving_arms: str | set[str],
    zone_target_pts: np.ndarray,
    *,
    min_z_cam_m: float = 0.03,
) -> list[CameraMeta]:
    """Select `[head, moving_wrist(t0 REF ONLY), (optional) stationary_other_wrist(t0)]`.

    Moving arms' own wrist cameras ALWAYS get `project_enabled=False` so future stages
    are NEVER overlaid onto a stale t0 black glove/jaw frame.
    """
    mv_set = {moving_arms} if isinstance(moving_arms, str) else set(moving_arms)
    cams = rig.list_cameras()
    head_cams = [c for c in cams if c.role == "head"]
    moving_wrists = [c for c in cams if c.role == "wrist" and c.attached_arm in mv_set]
    static_wrists = [c for c in cams if c.role == "wrist" and c.attached_arm not in mv_set]

    selected: list[CameraMeta] = []
    if head_cams:
        selected.append(head_cams[0])
    # Always include t0 moving wrist(s) as Clean(t0) reference ONLY (zero future projections)
    for mw in moving_wrists:
        rgb_w = rig.get_rgb(mw.cam_id)
        if rgb_w is not None and rgb_w.size > 0:
            selected.append(replace(mw, project_enabled=False))
    # Adaptively include stationary opposite wrist only if >= 1 target point lands cleanly inside frustum
    if static_wrists and zone_target_pts.shape[0] > 0:
        for ow in static_wrists:
            if not ow.project_enabled:
                continue
            rgb_ow = rig.get_rgb(ow.cam_id)
            if rgb_ow is None or rgb_ow.size == 0:
                continue
            uv, z, front = rig.project(ow.cam_id, zone_target_pts)
            vis = (
                front
                & np.isfinite(z)
                & (z >= min_z_cam_m)
                & (uv[:, 0] >= 0.0)
                & (uv[:, 0] < float(ow.width))
                & (uv[:, 1] >= 0.0)
                & (uv[:, 1] < float(ow.height))
            )
            if int(np.count_nonzero(vis)) >= 1:
                selected.append(ow)
    return selected


def encode_rgb_jpeg(img_rgb: np.ndarray, *, quality: int = 86) -> bytes:
    bgr = cv2.cvtColor(np.ascontiguousarray(img_rgb[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode filmstrip JPEG")
    return buf.tobytes()


def render_multi_view_zoom(
    rig: CameraRigAdapter,
    ops: list[StageOp],
    rollout: PlannedRollout,
    *,
    table_z: float | None,
    cfg: ZoomRendererConfig | None = None,
) -> list[ZoneRenderResult]:
    """Render one or more locked multi-view pure-RGB Zoom-In filmstrips for `ops[:M_eff]`."""
    rc = cfg or ZoomRendererConfig()
    m_eff = min(len(ops), len(rollout.stage_states))
    if m_eff == 0:
        return []
    zones = partition_stage_zones(
        ops[:m_eff],
        rollout,
        split_dist_m=rc.zone_split_dist_m,
        max_zones=rc.max_zones,
        max_stages_per_zone=rc.max_stages_per_zone,
    )
    results: list[ZoneRenderResult] = []
    for z_idx, (z_kind, idxs) in enumerate(zones):
        moving_arms: set[str] = set()
        for i in idxs:
            moving_arms.update(_stage_active_arms(ops[i], rollout.stage_states[i]))
        all_pts, tgt_pts = _zone_3d_points(ops, rollout, idxs, table_z, include_t0=True)
        cams = _select_cameras(rig, moving_arms, tgt_pts, min_z_cam_m=rc.min_z_cam_m)
        if not cams:
            continue
        margin_m = rc.margin_corridor_m if z_kind == "corridor" else rc.margin_tight_m
        rows: list[np.ndarray] = []
        rois: dict[str, tuple[int, int, int, int]] = {}
        scales: dict[str, float] = {}
        cams_used: list[str] = []
        tiles_map: dict[tuple[str, int], np.ndarray] = {}
        oov_map: dict[tuple[str, int], bool] = {}
        decision_jpegs: list[bytes] = []
        decision_image_labels: list[str] = []

        for cam in cams:
            rgb_full = rig.get_rgb(cam.cam_id)
            if rgb_full is None or rgb_full.size == 0:
                continue
            cams_used.append(cam.cam_id)
            if cam.role == "wrist" and cam.attached_arm in moving_arms:
                roi_info = None
                if roi_info is None:
                    roi = (0, 0, cam.width, cam.height)
                    px_per_m_full = float(cam.fx) / 0.30
                else:
                    roi, px_per_m_full = roi_info
            else:
                roi_info = compute_locked_roi(
                    rig,
                    cam,
                    all_pts,
                    margin_m=margin_m,
                    min_crop_w=rc.min_crop_w,
                    min_crop_h=rc.min_crop_h,
                    min_z_cam_m=rc.min_z_cam_m,
                )
                if roi_info is None:
                    roi = (0, 0, cam.width, cam.height)
                    px_per_m_full = float(cam.fx) / 0.65
                else:
                    roi, px_per_m_full = roi_info

            scale_x = float(rc.tile_w) / max(1.0, float(roi[2] - roi[0]))
            px_per_m_tile = px_per_m_full * scale_x
            rois[cam.cam_id] = roi
            scales[cam.cam_id] = px_per_m_tile

            base_tile = _crop_and_resize(rgb_full, roi, rc.tile_w, rc.tile_h, cam_wh=(cam.width, cam.height))
            clean_tile = base_tile.copy()
            # Faint t0 moving-arm(s) self-check outline on Clean(t0) head tile so calibration_ok works cleanly
            if cam.role == "head" and cam.project_enabled:
                for m_arm in sorted(moving_arms):
                    t0_g = rollout.t0_geometries.get(m_arm)
                    if t0_g is None:
                        continue
                    if t0_g.render_mode == "dex_skeleton" and t0_g.finger_chains:
                        for _lbl, _fcol, chain_3d in t0_g.finger_chains:
                            c0 = np.asarray(chain_3d, dtype=np.float64).reshape(-1, 3)
                            if c0.shape[0] < 2:
                                continue
                            uv_0, z_0, f_0 = rig.project(cam.cam_id, c0)
                            t0_px = _to_tile_px(uv_0, roi, rc.tile_w, rc.tile_h)
                            for si in range(t0_px.shape[0] - 1):
                                if (
                                    f_0[si]
                                    and f_0[si + 1]
                                    and z_0[si] >= rc.min_z_cam_m
                                    and z_0[si + 1] >= rc.min_z_cam_m
                                    and np.all(np.isfinite(t0_px[si]))
                                    and np.all(np.isfinite(t0_px[si + 1]))
                                ):
                                    _draw_dashed_line(
                                        clean_tile,
                                        (float(t0_px[si, 0]), float(t0_px[si, 1])),
                                        (float(t0_px[si + 1, 0]), float(t0_px[si + 1, 1])),
                                        COLOR_T0_CHECK_RGB,
                                        thickness=1,
                                        dash_px=3,
                                        gap_px=4,
                                    )
                            if f_0[-1] and z_0[-1] >= rc.min_z_cam_m and np.all(np.isfinite(t0_px[-1])):
                                cv2.circle(
                                    clean_tile,
                                    (int(round(t0_px[-1, 0])), int(round(t0_px[-1, 1]))),
                                    4,
                                    COLOR_T0_CHECK_RGB,
                                    1,
                                    cv2.LINE_AA,
                                )
                    elif t0_g.render_mode == "fingertips" and t0_g.contact_pts:
                        cp0 = np.vstack([np.asarray(p, dtype=np.float64).reshape(3) for p in t0_g.contact_pts])
                        uv_0, z_0, f_0 = rig.project(cam.cam_id, cp0)
                        t0_px = _to_tile_px(uv_0, roi, rc.tile_w, rc.tile_h)
                        for ci in range(t0_px.shape[0]):
                            if f_0[ci] and z_0[ci] >= rc.min_z_cam_m and np.all(np.isfinite(t0_px[ci])):
                                cv2.circle(
                                    clean_tile,
                                    (int(round(t0_px[ci, 0])), int(round(t0_px[ci, 1]))),
                                    4,
                                    COLOR_T0_CHECK_RGB,
                                    1,
                                    cv2.LINE_AA,
                                )
                    elif t0_g.inner_wall_loops:
                        for loop in t0_g.inner_wall_loops:
                            lp0 = np.asarray(loop, dtype=np.float64).reshape(-1, 3)
                            if lp0.shape[0] < 2:
                                continue
                            uv_0, z_0, f_0 = rig.project(cam.cam_id, lp0)
                            t0_px = _to_tile_px(uv_0, roi, rc.tile_w, rc.tile_h)
                            n_v = t0_px.shape[0]
                            for vi in range(n_v):
                                vj = (vi + 1) % n_v
                                if (
                                    f_0[vi]
                                    and f_0[vj]
                                    and z_0[vi] >= rc.min_z_cam_m
                                    and z_0[vj] >= rc.min_z_cam_m
                                    and np.all(np.isfinite(t0_px[vi]))
                                    and np.all(np.isfinite(t0_px[vj]))
                                ):
                                    _draw_dashed_line(
                                        clean_tile,
                                        (float(t0_px[vi, 0]), float(t0_px[vi, 1])),
                                        (float(t0_px[vj, 0]), float(t0_px[vj, 1])),
                                        COLOR_T0_CHECK_RGB,
                                        thickness=1,
                                        dash_px=3,
                                        gap_px=4,
                                    )
                        if t0_g.segments:
                            seg_pts = np.vstack([np.asarray(p, dtype=np.float64).reshape(3) for ab in t0_g.segments for p in ab])
                            uv_0, z_0, f_0 = rig.project(cam.cam_id, seg_pts)
                            t0_px = _to_tile_px(uv_0, roi, rc.tile_w, rc.tile_h)
                            for si in range(0, t0_px.shape[0], 2):
                                if f_0[si] and f_0[si + 1] and z_0[si] >= rc.min_z_cam_m and z_0[si + 1] >= rc.min_z_cam_m:
                                    _draw_dashed_line(
                                        clean_tile,
                                        (float(t0_px[si, 0]), float(t0_px[si, 1])),
                                        (float(t0_px[si + 1, 0]), float(t0_px[si + 1, 1])),
                                        COLOR_T0_CHECK_RGB,
                                        thickness=1,
                                        dash_px=3,
                                        gap_px=4,
                                    )
                    elif t0_g.segments:
                        seg_pts = np.vstack([np.asarray(p, dtype=np.float64).reshape(3) for ab in t0_g.segments for p in ab])
                        uv_0, z_0, f_0 = rig.project(cam.cam_id, seg_pts)
                        t0_px = _to_tile_px(uv_0, roi, rc.tile_w, rc.tile_h)
                        for si in range(0, t0_px.shape[0], 2):
                            if f_0[si] and f_0[si + 1] and z_0[si] >= rc.min_z_cam_m and z_0[si + 1] >= rc.min_z_cam_m:
                                _draw_dashed_line(
                                    clean_tile,
                                    (float(t0_px[si, 0]), float(t0_px[si, 1])),
                                    (float(t0_px[si + 1, 0]), float(t0_px[si + 1, 1])),
                                    COLOR_T0_CHECK_RGB,
                                    thickness=1,
                                    dash_px=3,
                                    gap_px=4,
                                )
            _draw_badge(clean_tile, f"{cam.cam_id} Clean(t0)", bg=(24, 34, 28), fg=(220, 255, 225))
            row_tiles: list[np.ndarray] = [clean_tile]
            tiles_map[(cam.cam_id, 0)] = clean_tile
            oov_map[(cam.cam_id, 0)] = False

            if not cam.project_enabled:
                # Never duplicate the same unprojected wrist frame across S1..SM!
                # Show Clean(t0) wrist close-up in column 0, and compact stage-info cards beside it
                # so tokens are saved and the decision model is never confused by stale wrist frames.
                for col_off, idx in enumerate(idxs, start=1):
                    op = ops[idx]
                    card = np.full((rc.tile_h, rc.tile_w, 3), 26, dtype=np.uint8)
                    _draw_badge(card, f"{op.span.label} {op.intent}", bg=(38, 44, 52), fg=(220, 226, 234))
                    cv2.putText(
                        card,
                        "wrist(t0): reference only",
                        (14, 56),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.44,
                        (170, 180, 192),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        card,
                        "(camera moves with arm)",
                        (14, 78),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.40,
                        (135, 145, 158),
                        1,
                        cv2.LINE_AA,
                    )
                    # Print wrapped action summary cleanly at spaces without splitting floats
                    import textwrap
                    for li, chunk in enumerate(textwrap.wrap(op.short_summary(), width=34)[:3]):
                        cv2.putText(
                            card,
                            chunk,
                            (14, 120 + li * 22),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.39,
                            (230, 235, 240),
                            1,
                            cv2.LINE_AA,
                        )
                    if op.after_contact:
                        cv2.putText(
                            card,
                            "[AFTER CONTACT BOUNDARY]",
                            (14, 210),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.42,
                            (255, 190, 90),
                            1,
                            cv2.LINE_AA,
                        )
                    row_tiles.append(card)
                    tiles_map[(cam.cam_id, col_off)] = card
                    oov_map[(cam.cam_id, col_off)] = True
            else:
                prev_xyz_map: dict[str, np.ndarray] = {
                    a_k: np.asarray(g_k.grasp_xyz, dtype=np.float64).reshape(3)
                    for a_k, g_k in rollout.t0_geometries.items()
                }
                prior_paths_map: dict[str, list[np.ndarray]] = {}
                for col_off, idx in enumerate(idxs, start=1):
                    op = ops[idx]
                    st = rollout.stage_states[idx]
                    arms_i = [a for a in _stage_active_arms(op, st) if a in st.geometries]
                    cur_path_map: dict[str, np.ndarray] = {}
                    cur_tips_map: dict[str, list[tuple[tuple[int, int, int], np.ndarray]]] = {}
                    for arm_i in arms_i:
                        cp_i = st.path_xyz.get(arm_i) if st.path_xyz else None
                        if cp_i is None and arm_i in prev_xyz_map and arm_i in st.geometries:
                            cp_i = np.vstack([prev_xyz_map[arm_i].reshape(3), np.asarray(st.geometries[arm_i].grasp_xyz, dtype=np.float64).reshape(3)])
                        if cp_i is not None:
                            cur_path_map[arm_i] = cp_i
                        ct_i = st.tip_paths_xyz.get(arm_i, []) if st.tip_paths_xyz else []
                        if ct_i:
                            cur_tips_map[arm_i] = ct_i
                    s_tile, is_oov = _render_stage_tile(
                        base_tile,
                        rig,
                        cam,
                        roi,
                        px_per_m_tile,
                        op,
                        st,
                        prev_xyz_map,
                        rollout.t0_geometries if col_off == 1 else None,
                        table_z,
                        rc,
                        prior_paths={a_k: list(v_k) for a_k, v_k in prior_paths_map.items()},
                        cur_path=cur_path_map,
                        cur_tip_paths=cur_tips_map,
                    )
                    row_tiles.append(s_tile)
                    tiles_map[(cam.cam_id, col_off)] = s_tile
                    oov_map[(cam.cam_id, col_off)] = is_oov
                    for arm_i in arms_i:
                        cp_i = cur_path_map.get(arm_i)
                        if cp_i is not None and np.asarray(cp_i).size >= 6:
                            prior_paths_map.setdefault(arm_i, []).append(np.asarray(cp_i, dtype=np.float64).reshape(-1, 3))
                        if arm_i in st.geometries:
                            prev_xyz_map[arm_i] = np.asarray(st.geometries[arm_i].grasp_xyz, dtype=np.float64).reshape(3)

            # Thin divider line between tiles
            sep = np.full((rc.tile_h, 2, 3), 24, dtype=np.uint8)
            row_parts: list[np.ndarray] = []
            for ti, t_img in enumerate(row_tiles):
                if ti > 0:
                    row_parts.append(sep)
                row_parts.append(t_img)
            row_img = np.hstack(row_parts)
            rows.append(row_img)

        if not rows:
            continue

        # Build high-resolution interleaved per-baseline and per-stage 4:3 images
        # (maximum visual accuracy for multimodal decision APIs — no squished 6:1 strips).
        head_id = next((c.cam_id for c in cams if c.role == "head" and c.cam_id in cams_used), None)
        if head_id is None and cams_used:
            head_id = cams_used[0]
        if head_id is not None and (head_id, 0) in tiles_map:
            decision_jpegs.append(encode_rgb_jpeg(tiles_map[(head_id, 0)], quality=rc.jpeg_quality))
            decision_image_labels.append(
                f"Zone {z_idx + 1} BASELINE — {head_id} Clean(t0) "
                "[locked zoom crop BEFORE motion; faint white dashed outline = t0 self-check]"
            )
        for cam in cams:
            if cam.cam_id in cams_used and cam.role == "wrist" and (cam.cam_id, 0) in tiles_map:
                decision_jpegs.append(encode_rgb_jpeg(tiles_map[(cam.cam_id, 0)], quality=rc.jpeg_quality))
                decision_image_labels.append(
                    f"BASELINE — {cam.cam_id} Clean(t0) close-up [reference view before motion]"
                )
        proj_wrist_ids = [c.cam_id for c in cams if c.cam_id in cams_used and c.role == "wrist" and c.project_enabled]
        for col_off, idx in enumerate(idxs, start=1):
            op = ops[idx]
            st_i = rollout.stage_states[idx]
            stage_tiles: list[np.ndarray] = []
            stage_cam_names: list[str] = []
            if head_id is not None and (head_id, col_off) in tiles_map:
                stage_tiles.append(tiles_map[(head_id, col_off)])
                stage_cam_names.append(head_id)
            for w_id in proj_wrist_ids:
                if (w_id, col_off) in tiles_map and not oov_map.get((w_id, col_off), True):
                    stage_tiles.append(tiles_map[(w_id, col_off)])
                    stage_cam_names.append(w_id)
            if not stage_tiles:
                continue
            if len(stage_tiles) == 1:
                st_img = stage_tiles[0]
            else:
                div = np.full((rc.tile_h, 3, 3), 24, dtype=np.uint8)
                st_parts: list[np.ndarray] = []
                for sti, st_t in enumerate(stage_tiles):
                    if sti > 0:
                        st_parts.append(div)
                    st_parts.append(st_t)
                st_img = np.hstack(st_parts)
            arms_lbl = _stage_active_arms(op, st_i)
            if table_z is None:
                h_str = " | h_table=unknown"
            elif len(arms_lbl) > 1:
                h_parts = [
                    f"{a[0].upper()}={(float(st_i.geometries[a].grasp_xyz[2]) - float(table_z)) * 100.0:+.1f}cm"
                    for a in arms_lbl
                    if a in st_i.geometries
                ]
                h_str = f" | h_table=({', '.join(h_parts)})" if h_parts else ""
            else:
                arm_i = arms_lbl[0] if arms_lbl else _stage_active_arm(op, st_i)
                g_i = st_i.geometries.get(arm_i)
                p_tgt = g_i.grasp_xyz if g_i is not None else op.target_xyz
                h_str = f" | h_table={(float(p_tgt[2]) - float(table_z)) * 100.0:+.1f}cm" if p_tgt is not None else ""
            ac_str = " [POST_CONTACT]" if op.after_contact else ""
            views_str = "+".join(stage_cam_names)
            decision_jpegs.append(encode_rgb_jpeg(st_img, quality=rc.jpeg_quality))
            decision_image_labels.append(
                f"Zone {z_idx + 1} STAGE {op.span.label} {op.intent}{ac_str} ({views_str}): "
                f"{op.short_summary()}{h_str}"
            )
        row_sep = np.full((2, rows[0].shape[1], 3), 24, dtype=np.uint8)
        stacked: list[np.ndarray] = []
        for ri, r_img in enumerate(rows):
            if ri > 0:
                stacked.append(row_sep)
            stacked.append(r_img)
        filmstrip = np.vstack(stacked)
        # Compact header legend bar reflecting active effector geometry mode
        modes_seen: set[str] = set()
        kinds_seen: set[str] = set()
        for i in idxs:
            st_i = rollout.stage_states[i]
            g_i = st_i.geometries.get(_stage_active_arm(ops[i], st_i))
            if g_i is not None:
                modes_seen.add(g_i.render_mode)
                if g_i.effector_kind:
                    kinds_seen.add(g_i.effector_kind)
        if modes_seen == {"dex_skeleton"}:
            geo_tag = "HAND-SKELETON(T=red I=grn M=blu R=yel P=mag)"
            eff_mode = "dex_skeleton"
        elif modes_seen == {"fingertips"}:
            geo_tag = "FINGERTIPS(T/I/M/R/P)"
            eff_mode = "fingertips"
        elif modes_seen == {"inner_wall"}:
            kind_lbl = "+".join(sorted(kinds_seen))
            geo_tag = f"GRIPPER({kind_lbl})" if kind_lbl else "GRIPPER"
            eff_mode = "inner_wall"
        elif modes_seen & {"fingertips", "dex_skeleton"} and "inner_wall" in modes_seen:
            geo_tag = "GRIPPER+HAND-SKELETON"
            eff_mode = "mixed"
        else:
            geo_tag = "WIREFRAME"
            eff_mode = "mixed"
        hdr = np.full((rc.header_h, filmstrip.shape[1], 3), 18, dtype=np.uint8)
        hdr_txt = (
            f"ZONE {z_idx + 1} ({z_kind.upper()}) | {geo_tag} | TRAIL=prev->cur "
            f"CYAN=open YELLOW=grasp/insert ORANGE=holding {'GREEN-PIN=table_z' if table_z is not None else 'table_z=unknown'} | {', '.join(ops[i].span.label for i in idxs)}"
        )
        cv2.putText(hdr, hdr_txt, (8, rc.header_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 238, 242), 1, cv2.LINE_AA)
        filmstrip_full = np.vstack([hdr, filmstrip])
        results.append(
            ZoneRenderResult(
                zone_idx=z_idx,
                zone_kind=z_kind,
                stage_indices=list(idxs),
                stage_ids=[ops[i].span.stage_id for i in idxs],
                cameras_used=cams_used,
                rois=rois,
                px_per_m_tile=scales,
                filmstrip_rgb=filmstrip_full,
                filmstrip_jpeg=encode_rgb_jpeg(filmstrip_full, quality=rc.jpeg_quality),
                tiles=tiles_map,
                oov_flags=oov_map,
                decision_jpegs=decision_jpegs,
                decision_image_labels=decision_image_labels,
                effector_mode=eff_mode,
            )
        )
    return results


def render_conflict_card(
    zones: list[ZoneRenderResult],
    bad_stage_idx: int,
    *,
    reason: str = "",
) -> np.ndarray | None:
    """Emit ONE compact Clean(t0) vs bad-stage red-bordered zoom-in card on truncation."""
    for zr in zones:
        if bad_stage_idx in zr.stage_indices:
            col = zr.stage_indices.index(bad_stage_idx) + 1
            cam_id = zr.cameras_used[0]
            clean = zr.tiles.get((cam_id, 0))
            bad = zr.tiles.get((cam_id, col))
            if clean is None or bad is None:
                continue
            bad_b = bad.copy()
            cv2.rectangle(bad_b, (0, 0), (bad_b.shape[1] - 1, bad_b.shape[0] - 1), COLOR_BAD_RGB, 4)
            sep = np.full((clean.shape[0], 4, 3), 255, dtype=np.uint8)
            pair = np.hstack([clean, sep, bad_b])
            hdr = np.full((24, pair.shape[1], 3), 90, dtype=np.uint8)
            cv2.putText(
                hdr,
                f"CONFLICT BLOCKED BEFORE {zr.stage_ids[col - 1]} ({reason or 'CHECK'})",
                (8, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            return np.vstack([hdr, pair])
    return zones[0].filmstrip_rgb if zones else None
