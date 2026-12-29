"""Depth-first + multi-view fusion 3D perception (`locate_3d`, `scan_scene`, `measure`, `zoom`, `active_observe`)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from ..core_hw.service_clients import RoMaV2Client, Sam3Client, Segment
from ..core_hw.state import ARMS, Snapshot, canon_cam_name
from ..core_hw.urdf_spec import MAX_DEPTH_M, MIN_DEPTH_M, CameraModel, RobotSpec
from .stroke_feedback import trace_gaps
from .tx_guard import arm_obb_signed_gap, arm_scene_signed_gap
from .workspace_field import WorkspaceElevationField, _is_blank_rgb, draw_dex_hand_overlay, render_depth_relief_rgb

MIN_SEG_AREA_PX = 12
ZOOM_MIN_SCALE = 1.2
ZOOM_MAX_SCALE = 8.0
ZOOM_MIN_CROP_PX = 48
ZOOM_DEFAULT_W_PX = 640
ZOOM_DEFAULT_H_PX = 480
ZOOM_RETICLE_PX = 10
ZOOM_HDR_H_PX = 24
ZOOM_HDR_BG = 26
ZOOM_FONT_SCALE = 0.50
ZOOM_JPEG_QUALITY = 90
DEFAULT_SCAN_LABELS = ("cup", "mug", "bottle", "box", "bowl", "plate", "block", "pen", "cube", "rack", "lid")


class _AttrDict(dict):
    def __getattr__(self, k: str) -> Any:
        try:
            return self[k]
        except KeyError as exc:
            raise AttributeError(k) from exc


class _ZoomResult(_AttrDict):
    def native_uv(self, panel_uv: Any) -> np.ndarray:
        """Convert one or more full zoom panel pixel centers (including header) to camera pixels."""
        points = np.asarray(panel_uv, dtype=float)
        if points.shape[-1:] != (2,) or not np.isfinite(points).all():
            raise ValueError("Expected [u,v] or an array of pixel pairs")
        xy = points - [0, self.header_px]
        if np.any(xy < 0) or np.any(xy >= [self.width, self.height]):
            raise ValueError("Point in zoom title or outside image content")
        return (xy + 0.5) / self.scale_xy + self.box[:2] - 0.5


def triangulate_rays(
    rays: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    focal_px: float = 400.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Least-squares intersection of 2+ calibrated rays returning `(p_mid, dirs, ep_gap_m, parallax_deg)`."""
    if len(rays) < 2:
        raise ValueError("Need at least 2 rays to triangulate")
    origins, dirs = np.asarray(rays, dtype=np.float64).reshape(-1, 2, 3).transpose(1, 0, 2)
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    if np.any(norms < 1e-9) or not np.isfinite([origins, dirs]).all():
        raise ValueError("Invalid camera ray")
    dirs = dirs / norms
    # Opposite rays on the same line are as ill-conditioned as parallel
    # rays. Use the best baseline across all supplied views, in any order.
    par_deg = math.degrees(math.acos(float(np.clip(np.min(np.abs(dirs @ dirs.T)), 0., 1.))))
    normal = np.eye(3) - dirs[:, :, None] * dirs[:, None, :]
    b = np.einsum('nij,nj->i', normal, origins)
    p_est = np.linalg.lstsq(normal.sum(axis=0), b, rcond=None)[0]
    gaps = np.linalg.norm(np.cross(p_est - origins, dirs), axis=1)
    return p_est, dirs[0], float(gaps.max()), par_deg


def _checked_intersection(views, tolerance_m=None):
    """Validate correspondences independently of the order of camera pairs."""
    out = _AttrDict(ok=False, steps=0)
    if len(views) < 2:
        return _AttrDict(out, reason="fewer_than_2_cameras")
    rays = []
    for name, camera, point in views:
        uv = np.asarray(point, dtype=float).reshape(-1)
        if uv.size != 2 or not np.isfinite(uv).all():
            return _AttrDict(out, reason=f"invalid_pixel: {name}")
        rays.append(camera.ray(uv))
    p, _, gap, parallax = triangulate_rays(rays)
    out.update(parallax_deg=round(parallax, 2), gap_mm=round(gap*1000., 2))
    if parallax < 1.5 or not np.isfinite(p).all():
        return _AttrDict(out, reason="poor_baseline: move the observer sideways")
    residuals = {}
    for name, camera, point in views:
        uv, depth = camera.project(p)
        if not np.isfinite(uv).all():
            return _AttrDict(out, reason=f"behind_camera: {name}")
        if camera.distortion_model == "fisheye" and camera.dist_coeffs is not None and camera.dist_coeffs.size == 4:
            cam_pt = (camera.T_opt_base[:3, :3] @ p) + camera.T_opt_base[:3, 3]
            dist = float(np.linalg.norm(cam_pt))
            if dist <= MIN_DEPTH_M or math.acos(max(-1.0, min(1.0, float(cam_pt[2]) / dist))) > math.radians(105.0):
                return _AttrDict(out, reason=f"behind_camera: {name}")
        elif depth[0] <= 0:
            return _AttrDict(out, reason=f"behind_camera: {name}")
        residuals[name] = float(np.linalg.norm(uv[0] - np.asarray(point).reshape(2)))
    out['reprojection_px'] = {name: round(err, 2) for name, err in residuals.items()}
    # Near-parallel pairs amplify a one-pixel click error. Only compare
    # independent pairs that have leverage comparable to the best baseline.
    estimates = []
    if len(rays) > 2:
        for i, ray in enumerate(rays):
            for other in rays[:i]:
                pt, _, _, angle = triangulate_rays([other, ray])
                if angle >= max(1.5, parallax / 3):
                    estimates.append(pt)
    spread = max((np.linalg.norm(a - b) for i, a in enumerate(estimates) for b in estimates[:i]), default=0.)
    if len(estimates) > 1:
        out['pair_spread_mm'] = round(float(spread * 1000.), 2)
    if max(residuals.values()) > 4.:
        return _AttrDict(out, reason="inconsistent_views: recheck the same physical landmark in each camera")
    if tolerance_m is not None and max(gap, spread) > float(tolerance_m):
        return _AttrDict(out, reason="outside_requested_tolerance")
    return _AttrDict(out, ok=True, xyz=p.round(5).tolist())


def _skeletonize_binary(mask: np.ndarray, *, max_iters: int = 64) -> np.ndarray:
    """Thin a 2D foreground mask to a 1-pixel-wide centerline via Zhang-Suen."""
    bw = np.asarray(mask, dtype=bool)
    if bw.ndim != 2 or not np.any(bw):
        return np.zeros_like(bw, dtype=bool)
    img = np.pad(bw, 1, mode="constant", constant_values=False)

    def _neighbors(grid: np.ndarray) -> tuple[np.ndarray, ...]:
        p2 = grid[:-2, 1:-1]
        p3 = grid[:-2, 2:]
        p4 = grid[1:-1, 2:]
        p5 = grid[2:, 2:]
        p6 = grid[2:, 1:-1]
        p7 = grid[2:, :-2]
        p8 = grid[1:-1, :-2]
        p9 = grid[:-2, :-2]
        return p2, p3, p4, p5, p6, p7, p8, p9

    def _transitions(nbrs: tuple[np.ndarray, ...]) -> np.ndarray:
        p2, p3, p4, p5, p6, p7, p8, p9 = nbrs
        return (
            ((~p2) & p3).astype(np.uint8)
            + ((~p3) & p4).astype(np.uint8)
            + ((~p4) & p5).astype(np.uint8)
            + ((~p5) & p6).astype(np.uint8)
            + ((~p6) & p7).astype(np.uint8)
            + ((~p7) & p8).astype(np.uint8)
            + ((~p8) & p9).astype(np.uint8)
            + ((~p9) & p2).astype(np.uint8)
        )

    for _ in range(max(1, int(max_iters))):
        changed = False
        for subiter in (0, 1):
            p1 = img[1:-1, 1:-1]
            nbrs = _neighbors(img)
            p2, _p3, p4, _p5, p6, _p7, p8, _p9 = nbrs
            b_cnt = sum((n.astype(np.uint8) for n in nbrs))
            a_cnt = _transitions(nbrs)
            if subiter == 0:
                cond_prod = (~(p2 & p4 & p6)) & (~(p4 & p6 & p8))
            else:
                cond_prod = (~(p2 & p4 & p8)) & (~(p2 & p6 & p8))
            rm = p1 & (b_cnt >= 2) & (b_cnt <= 6) & (a_cnt == 1) & cond_prod
            if np.any(rm):
                p1[rm] = False
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1].astype(bool)


def _trace_skeleton_polylines(skel: np.ndarray, *, min_len: int = 4, join_aligned: bool = False) -> list[np.ndarray]:
    """Trace an 8-connected 1px skeleton into ordered (N, 2) (u, v) polylines split at junctions."""
    ys, xs = np.nonzero(skel)
    if ys.size == 0:
        return []
    nodes = {(int(u), int(v)) for u, v in zip(xs.tolist(), ys.tolist())}
    # Prefer 4-neighbors before diagonals when walking ambiguous corners.
    offsets = ((0, -1), (1, 0), (0, 1), (-1, 0), (1, -1), (1, 1), (-1, 1), (-1, -1))
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for u, v in nodes:
        nbrs: list[tuple[int, int]] = []
        for du, dv in offsets:
            nb = (u + du, v + dv)
            # An orthogonal staircase already connects these pixels. Adding its
            # diagonal as well makes every bend into two artificial junctions.
            if du and dv and ((u + du, v) in nodes or (u, v + dv) in nodes):
                continue
            if nb in nodes:
                nbrs.append(nb)
        adj[(u, v)] = nbrs

    def _tangent(origin: tuple[int, int], neighbor: tuple[int, int]) -> np.ndarray:
        # Estimate the outgoing direction over several pixels, not just the
        # first horizontal/vertical step of a rasterized diagonal.
        prev, cur = origin, neighbor
        for _ in range(5):
            if len(adj[cur]) != 2:
                break
            nxt = next(q for q in adj[cur] if q != prev)
            prev, cur = cur, nxt
        v = np.subtract(cur, origin)
        return v / max(1.0, float(np.linalg.norm(v)))

    through = {}
    if join_aligned:
        unpaired = {}
        for origin, nbrs in adj.items():
            if len(nbrs) < 3:
                continue
            directions = {p: _tangent(origin, p) for p in nbrs}
            pairs = [(float(directions[a] @ directions[b]), a, b)
                     for i, a in enumerate(nbrs) for b in nbrs[i + 1:]]
            for dot, a, b in sorted(pairs):
                if dot < -0.86 and (a, origin) not in through and (b, origin) not in through:
                    through[a, origin], through[b, origin] = b, a
            free = [p for p in nbrs if (p, origin) not in through]
            if len(free) == 1:
                unpaired[origin] = free[0]

        # Raster thinning can split one crossing into two adjacent T junctions.
        # Pair their remaining arms only along an existing skeleton bridge;
        # nearby but disconnected strokes must still trigger a lift.
        for a, p in unpaired.items():
            for first in adj[a]:
                if first == p or (p, a) in through:
                    continue
                prev, b = a, first
                for _ in range(3):
                    if len(adj[b]) != 2:
                        break
                    prev, b = b, next(q for q in adj[b] if q != prev)
                q = unpaired.get(b)
                if q is None or q == prev or (q, b) in through or b in adj[a]:
                    continue
                if _tangent(a, p) @ _tangent(b, q) < -0.86:
                    through[p, a], through[b, a] = b, p
                    through[q, b], through[a, b] = a, q

    def _edge_key(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (a, b) if a <= b else (b, a)

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    polylines: list[np.ndarray] = []

    def _walk_branch(start: tuple[int, int], first: tuple[int, int]) -> None:
        ek0 = _edge_key(start, first)
        if ek0 in visited_edges:
            return
        visited_edges.add(ek0)
        path = [start, first]
        prev, cur = start, first
        while len(adj[cur]) == 2 or (prev, cur) in through:
            nxt = through.get((prev, cur))
            if nxt is None:
                nxt = next(nb for nb in adj[cur] if nb != prev)
            if _edge_key(cur, nxt) in visited_edges:
                break
            visited_edges.add(_edge_key(cur, nxt))
            path.append(nxt)
            if nxt == start:
                break
            prev, cur = cur, nxt
        if len(path) >= max(2, int(min_len)):
            polylines.append(np.asarray(path, dtype=np.float64))

    endpoints = sorted(p for p, nbrs in adj.items() if len(nbrs) == 1)
    junctions = sorted(p for p, nbrs in adj.items() if len(nbrs) >= 3)
    for start in endpoints + junctions:
        for nb in adj[start]:
            # Start at a free end; paired arms belong to through-strokes.
            if (nb, start) not in through:
                _walk_branch(start, nb)

    # Trace remaining closed loops (all nodes degree == 2).
    for start in sorted(adj.keys()):
        if len(adj[start]) >= 2:
            for nb in adj[start]:
                _walk_branch(start, nb)

    polylines.sort(
        key=lambda pts: float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))),
        reverse=True,
    )
    return polylines


def _refine_stroke_center(uv: np.ndarray, contrast: np.ndarray) -> np.ndarray:
    """Remove pixel rounding bias using the contrast centroid across each segment."""
    delta = np.zeros_like(uv, dtype=float)
    weight = np.zeros((len(uv), 1))
    for i, (a, b) in enumerate(zip(uv, uv[1:])):
        length = float(np.linalg.norm(b - a))
        if length < 8.0:
            continue
        # Fit only the interior: crossing strokes and rounded caps bias the ends.
        normal = np.array([a[1] - b[1], b[0] - a[0]]) / length
        t = np.linspace(0.14, 0.86, int(length))
        s = np.linspace(-2.5, 2.5, 11)
        strip = a + t[:, None, None] * (b - a) + s[None, :, None] * normal
        w = cv2.remap(contrast, strip.astype(np.float32), None, cv2.INTER_LINEAR)
        mass = w.sum(axis=1)
        keep = mass > max(1.0, 0.5 * float(np.median(mass)))
        if keep.sum() < 0.65 * len(t):
            continue
        offset = (w[keep] @ s) / mass[keep]
        shape = np.column_stack([1.0 - t[keep], t[keep]])
        shift = np.linalg.lstsq(shape, offset, rcond=None)[0]
        if np.max(np.abs(shift)) <= 1.6 and np.std(offset - shape @ shift) < 0.5:
            delta[i:i+2] += shift[:, None] * normal
            weight[i:i+2] += 1.0
    if np.array_equal(uv[0], uv[-1]):
        delta[[0, -1]] = delta[0] + delta[-1]
        weight[[0, -1]] = weight[0] + weight[-1]
    return uv + delta / np.maximum(1.0, weight)


def _is_blank_rgb_arr(arr: Any) -> bool:
    if arr is None:
        return True
    rgb = np.asarray(arr)
    if rgb.size == 0 or rgb.ndim < 2 or rgb.shape[0] < 32 or rgb.shape[1] < 32:
        return True
    ch = rgb[:, :, :3] if rgb.ndim == 3 else rgb
    return bool(float(np.mean(ch)) < 1.5 and float(np.max(ch)) < 8.0)


def _minor_axis_grasp_yaw(ax_minor_xy: np.ndarray) -> float:
    """Compute yaw_rad in [-pi/2, pi/2] aligning jaw axis across object's minor XY width."""
    v = np.asarray(ax_minor_xy, dtype=np.float64).reshape(2)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return 0.0
    v /= n
    yaw = math.atan2(-v[0], v[1])
    while yaw > 0.5 * math.pi:
        yaw -= math.pi
    while yaw < -0.5 * math.pi:
        yaw += math.pi
    return float(yaw)


class CADPerception:
    """Zero-dispatch depth-first 3D object grounding, scene scanning, and ROI zooming."""

    def __init__(
        self,
        robot: RobotSpec,
        sam3: Sam3Client,
        romav2: RoMaV2Client,
        workspace_field: WorkspaceElevationField,
        runtime: Any = None,
        act_engine: Any = None,
    ):
        self.robot = robot
        self.sam3 = sam3
        self.romav2 = romav2
        self.workspace_field = workspace_field
        self.runtime = runtime
        self.act_engine = act_engine
        self.last_entities: list[dict[str, Any]] = []
        self._last_scan_seq = -1
        self._initial_images: dict[str, np.ndarray] = {}
        self._initial_cam_poses: dict[str, np.ndarray] = {}
        self.last_surface_path: list[np.ndarray] | None = None
        self._last_sam3_candidates: list[tuple[np.ndarray, Segment, float]] = []

    def bind(self, runtime: Any, act_engine: Any) -> None:
        self.runtime = runtime
        self.act_engine = act_engine

    def _all_cams(self, snap: Snapshot, cam_models: dict[str, CameraModel]) -> dict[str, CameraModel]:
        if "cameras_for" in getattr(self.robot, "__dict__", {}):
            return cam_models
        if hasattr(self.robot, "all_cameras_for"):
            return self.robot.all_cameras_for(snap)
        return cam_models

    def _depth_cams(self, snap: Snapshot, cam_models: dict[str, CameraModel]) -> dict[str, CameraModel]:
        """Return runtime-calibrated OR FK-calibrated cameras that have live depth frames."""
        all_cams = self._all_cams(snap, cam_models)
        out = dict(cam_models)
        for cn, cm in all_cams.items():
            if cn not in out and snap.depth(cn) is not None:
                out[cn] = cm
        return out

    def _snap_and_cams(self) -> tuple[Snapshot, dict[str, CameraModel]]:
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADPerception")
        snap = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap)
        cams = self.robot.cameras_for(snap)
        for cname, img in snap.images.items():
            if cname not in self._initial_images:
                self._initial_images[cname] = np.ascontiguousarray(img[:, :, :3], dtype=np.uint8).copy()
                if cname in cams:
                    self._initial_cam_poses[cname] = cams[cname].T_base_opt.copy()
        all_cams = self._all_cams(snap, cams)
        self.workspace_field.update(snap, cams, self.romav2, all_cam_models=all_cams)
        return snap, cams

    def _rgb_or_depth_relief(self, snap: Snapshot, cam_c: str) -> tuple[np.ndarray | None, bool]:
        """Return RGB uint8 array, falling back to Turbo depth relief when RGB is blank/black."""
        rgb = snap.image(cam_c)
        if _is_blank_rgb(rgb):
            dm = snap.depth(cam_c) if hasattr(snap, "depth") else None
            d_rel = render_depth_relief_rgb(dm) if dm is not None else None
            if d_rel is not None:
                return np.ascontiguousarray(d_rel, dtype=np.uint8), True
        if rgb is None:
            return None, False
        return np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8), False

    def _depth_foreground_cluster(
        self,
        snap: Snapshot,
        cam_c: str,
        cm: CameraModel,
        dm: np.ndarray,
    ) -> tuple[np.ndarray | None, list[int] | None]:
        """Depth-only tabletop foreground clustering fallback when RGB is blank and depth is calibrated."""
        d_raw = np.asarray(dm, dtype=np.float32)
        if d_raw.ndim != 2 or int(np.count_nonzero(np.isfinite(d_raw) & (d_raw >= 0.02) & (d_raw <= 4.0))) <= 32:
            return None, None
        d_cm = d_raw if d_raw.shape[:2] == (cm.height, cm.width) else cv2.resize(d_raw, (cm.width, cm.height), interpolation=cv2.INTER_NEAREST)
        ex_arm = "left" if cam_c == "left_wrist" else ("right" if cam_c == "right_wrist" else None)
        robot_mask = self.robot.render_robot_mask(cm, snap, exclude_wrist_arm=ex_arm)
        free_mask = ~cv2.dilate(robot_mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        fin = free_mask & np.isfinite(d_cm) & (d_cm >= MIN_DEPTH_M) & (d_cm <= MAX_DEPTH_M)
        ys_v, xs_v = np.nonzero(fin)
        if ys_v.size < 25:
            return None, None
        dz_v = d_cm[ys_v, xs_v].astype(np.float64)
        pts = cm.unproject_pixels(xs_v.astype(np.float64), ys_v.astype(np.float64), dz_v)
        if pts.shape[0] < 25:
            return None, None
        tz = float(self.robot.table_z)
        fg_pts = (
            np.all(np.isfinite(pts), axis=1)
            & (pts[:, 2] > tz + 0.015)
            & (pts[:, 2] < tz + float(self.robot.arm_len_m))
            & (pts[:, 0] >= 0.12)
            & (pts[:, 0] <= 1.15)
            & (np.abs(pts[:, 1]) <= 0.70)
        )
        if int(np.count_nonzero(fg_pts)) < 25:
            return None, None
        fg_mask = np.zeros((cm.height, cm.width), dtype=np.uint8)
        if pts.shape[0] == ys_v.size:
            fg_mask[ys_v[fg_pts], xs_v[fg_pts]] = 1
        else:
            for pt in pts[fg_pts]:
                uv_p = cm.pixel(pt, in_frame=True)
                if uv_p is not None:
                    fg_mask[int(round(uv_p[1])), int(round(uv_p[0]))] = 1
        fg_clean = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n_lbl, labels_im, stats, _ = cv2.connectedComponentsWithStats(fg_clean)
        best_sc = -1.0
        best_lbl = -1
        best_box: list[int] | None = None
        for cid in range(1, n_lbl):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < 25:
                continue
            comp = labels_im == cid
            c_pts = cm.unproject_mask(comp, d_cm, stride=2)
            if c_pts.shape[0] < 6:
                continue
            med_c = np.median(c_pts, axis=0)
            dist_xy = max(0.20, float(math.hypot(float(med_c[0]), float(med_c[1]))))
            sc = float(area) / dist_xy
            if sc > best_sc:
                best_sc = sc
                best_lbl = cid
                x, y, w_b, h_b = [int(stats[cid, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)]
                best_box = [x, y, x + w_b, y + h_b]
        if best_lbl < 0:
            return None, None
        return (labels_im == best_lbl), best_box

    def _clean_sam3_mask(
        self,
        snap: Snapshot,
        cam_name: str,
        cam_model: CameraModel | None,
        *,
        text: str | None = None,
        points: Sequence[Sequence[float]] | None = None,
        box: Sequence[float] | None = None,
        min_score: float = 0.0,
    ) -> tuple[np.ndarray | None, Segment | None]:
        img, _ = self._rgb_or_depth_relief(snap, cam_name)
        if img is None:
            return None, None
        try:
            segs = self.sam3.segment(img, text=text, points=points, box=box, max_masks=6, min_score=min_score)
        except Exception:
            return None, None
        if not segs:
            return None, None

        robot_mask = (
            self.robot.render_robot_mask(
                cam_model,
                snap,
                exclude_wrist_arm=("left" if cam_name == "left_wrist" else ("right" if cam_name == "right_wrist" else None)),
            )
            if cam_model is not None
            else np.zeros(img.shape[:2], dtype=bool)
        )
        robot_dil = cv2.dilate(robot_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

        best_seg: Segment | None = None
        best_mask: np.ndarray | None = None
        best_score = -1.0
        scored_cands: list[tuple[np.ndarray, Segment, float]] = []
        for s in segs:
            cleaned = s.mask & (~robot_dil)
            area = int(np.count_nonzero(cleaned))
            if area < MIN_SEG_AREA_PX:
                continue
            sc = float(s.score) * min(1.0, float(area) / 64.0)
            scored_cands.append((cleaned, s, sc))
            if sc > best_score:
                best_score = sc
                best_seg = s
                best_mask = cleaned
        scored_cands.sort(key=lambda item: -item[2])
        self._last_sam3_candidates = scored_cands
        if best_mask is None:
            # Fall back to raw high-confidence mask when object lies close to or inside the hand
            raw_best = max(
                (s for s in segs if float(s.score) >= 0.35 and int(np.count_nonzero(s.mask)) >= MIN_SEG_AREA_PX),
                key=lambda s: float(s.score),
                default=None,
            )
            if raw_best is not None:
                return raw_best.mask, raw_best
        return best_mask, best_seg

    @staticmethod
    def _mask_interior_uv(mask: np.ndarray) -> tuple[float, float]:
        u8 = mask.astype(np.uint8)
        dist = cv2.distanceTransform(u8, cv2.DIST_L2, 3)
        iy, ix = np.unravel_index(int(np.argmax(dist)), dist.shape)
        if float(dist[iy, ix]) > 0.0:
            return float(ix), float(iy)
        ys, xs = np.nonzero(mask)
        return float(np.mean(xs)), float(np.mean(ys))

    @staticmethod
    def _estimate_local_support_z(
        mask: np.ndarray,
        depth_m: np.ndarray,
        cam: CameraModel,
        global_table_z: float,
    ) -> float | None:
        """Estimate local tabletop support height around `mask` from a 21x21-7x7 ring."""
        try:
            m_u8 = np.asarray(mask, dtype=np.uint8)
            outer = cv2.dilate(m_u8, np.ones((21, 21), dtype=np.uint8), iterations=1) > 0
            inner = cv2.dilate(m_u8, np.ones((7, 7), dtype=np.uint8), iterations=1) > 0
            ring = outer & (~inner)
            rys, rxs = np.nonzero(ring)
            if len(rys) < 24:
                return None
            dm = depth_m
            if dm.shape[:2] != (cam.height, cam.width):
                dm = cv2.resize(dm.astype(np.float32), (cam.width, cam.height), interpolation=cv2.INTER_NEAREST)
            step = max(1, len(rys) // 120)
            rxs_s = rxs[::step]
            rys_s = rys[::step]
            rds = dm[rys_s, rxs_s]
            rv = np.isfinite(rds) & (rds > 0.08) & (rds < 2.50)
            if int(np.count_nonzero(rv)) < 20:
                return None
            rpts = cam.unproject_pixels(rxs_s[rv].astype(np.float64), rys_s[rv].astype(np.float64), rds[rv].astype(np.float64))
            if len(rpts) < 12:
                return None
            rz = rpts[:, 2]
            tz_g = float(global_table_z)
            near_tbl = rz[np.isfinite(rz) & (rz >= tz_g - 0.035) & (rz <= tz_g + 0.015)]
            if len(near_tbl) < 12:
                return None
            q25, q50, q75 = np.percentile(near_tbl, [25.0, 50.0, 75.0])
            if float(q75 - q25) <= 0.008:
                return min(tz_g, float(q50))
        except Exception:
            pass
        return None

    @staticmethod
    def _robust_point_stats(
        pts: np.ndarray,
        table_z: float | None,
        *,
        cam_pos: np.ndarray | None = None,
        local_support_z: float | None = None,
    ) -> dict[str, Any]:
        """Compute IQR-trimmed 3D centroid, top, bottom, rim, grasp_xyz, and PCA yaw_rad."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        if pts.shape[0] == 0:
            if table_z is None:
                raise ValueError("Cannot estimate a grasp without points or a measured support plane")
            tz = float(table_z)
            p_empty = [0.0, 0.0, round(tz, 5)]
            return {
                "xyz": p_empty,
                "top_xyz": p_empty,
                "bottom_xyz": p_empty,
                "grasp_xyz": p_empty,
                "rim_center_xyz": p_empty,
                "size_xyz": [0.005, 0.005, 0.005],
                "yaw_rad": 0.0,
                "grasp_yaw_rad": 0.0,
                "n_pts": 0,
            }
        if pts.shape[0] >= 8:
            med = np.median(pts, axis=0)
            mad = np.maximum(np.median(np.abs(pts - med), axis=0), np.array([0.015, 0.015, 0.015]))
            inlier = pts[np.all(np.abs(pts - med) <= 3.0 * mad + 0.02, axis=1)]
            if inlier.shape[0] >= 4:
                pts = inlier

        med = np.median(pts, axis=0)
        p05 = np.percentile(pts, 5.0, axis=0)
        p95 = np.percentile(pts, 95.0, axis=0)
        top_z = float(p95[2])
        min_z = float(p05[2])
        support = table_z if local_support_z is None else local_support_z
        sup_z = min_z if support is None else float(support)

        core = pts[
            (pts[:, 0] >= p05[0])
            & (pts[:, 0] <= p95[0])
            & (pts[:, 1] >= p05[1])
            & (pts[:, 1] <= p95[1])
        ]
        if len(core) < 6:
            core = pts

        cx = float(med[0])
        cy = float(med[1])
        shift_xy = np.zeros(2, dtype=np.float64)
        if cam_pos is not None:
            try:
                bx = float(0.5 * (float(np.min(core[:, 0])) + float(np.max(core[:, 0]))))
                by = float(0.5 * (float(np.min(core[:, 1])) + float(np.max(core[:, 1]))))
                v_cam = np.array([bx, by, 0.5 * (min_z + top_z)], dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64).reshape(3)
                r_xy = float(math.hypot(v_cam[0], v_cam[1]))
                r_3d = float(np.linalg.norm(v_cam))
                cos_elev = (r_xy / r_3d) if r_3d > 1e-6 else 0.0
                if cos_elev >= 0.35 and r_xy > 1e-6:
                    u_ray = v_cam[:2] / r_xy
                    u_perp = np.array([-u_ray[1], u_ray[0]], dtype=np.float64)
                    span_along = float(np.max(core[:, :2] @ u_ray) - np.min(core[:, :2] @ u_ray))
                    span_perp = float(np.max(core[:, :2] @ u_perp) - np.min(core[:, :2] @ u_perp))
                    obj_base_est = min(min_z, sup_z) if min_z <= sup_z + 0.08 else min_z
                    h_est = max(0.0, top_z - obj_base_est)
                    if 0.018 <= span_perp <= 0.125 and h_est >= 0.022:
                        d_est = min(0.115, span_perp * 1.12)
                        if h_est <= 0.075 and span_perp <= 0.075 and h_est > 1.15 * span_along:
                            d_est = max(d_est, min(h_est * 0.95, 0.068))
                        deficit = max(0.0, d_est - span_along)
                        shift_m = min(0.022, 0.5 * deficit * cos_elev)
                        if shift_m >= 0.002:
                            shift_xy = shift_m * u_ray
                            cx = bx + float(shift_xy[0])
                            cy = by + float(shift_xy[1])
            except Exception:
                pass

        p75_z = float(np.percentile(core[:, 2], 75.0))
        rim_pts = core[core[:, 2] >= p75_z]
        if len(rim_pts) >= 4:
            rim_xy = np.mean(rim_pts[:, :2], axis=0) + shift_xy
        else:
            rim_xy = np.array([cx, cy], dtype=np.float64)
        top_xy = np.median(pts[pts[:, 2] >= float(np.percentile(pts[:, 2], 80.0)), :2], axis=0) + shift_xy

        # PCA in XY plane for elongated object handle/axis yaw & minor-axis jaw alignment
        yaw_rad = 0.0
        grasp_yaw_rad = 0.0
        if pts.shape[0] >= 6:
            xy_c = pts[:, :2] - np.mean(pts[:, :2], axis=0)
            cov = (xy_c.T @ xy_c) / float(pts.shape[0])
            eigvals, eigvecs = np.linalg.eigh(cov)
            order = np.argsort(eigvals)[::-1]
            v_major = eigvecs[:, order[0]]
            v_minor = eigvecs[:, order[1]]
            grasp_yaw_rad = _minor_axis_grasp_yaw(v_minor)
            if eigvals[order[0]] > 1.5 * max(eigvals[order[1]], 1e-8):
                yaw_rad = float(math.atan2(float(v_major[1]), float(v_major[0])))
                while yaw_rad > 0.5 * math.pi:
                    yaw_rad -= math.pi
                while yaw_rad < -0.5 * math.pi:
                    yaw_rad += math.pi

        obj_base_z = min(min_z, sup_z) if min_z <= sup_z + 0.08 else min_z
        obj_h = max(0.0, top_z - obj_base_z)
        if obj_h <= 0.065:
            grasp_z = max(sup_z + 0.010, obj_base_z + min(0.020, max(0.012, 0.36 * obj_h)))
        else:
            grasp_z = max(sup_z + 0.010, obj_base_z + 0.45 * obj_h)
        if support is None:
            grasp_z = float(med[2])
        elif top_z > sup_z + 0.018:
            grasp_z = min(top_z - 0.005, grasp_z)
        else:
            grasp_z = max(sup_z + 0.010, float(med[2]))

        return {
            "xyz": [round(cx, 5), round(cy, 5), round(float(med[2]), 5)],
            "top_xyz": [round(float(top_xy[0]), 5), round(float(top_xy[1]), 5), round(top_z, 5)],
            "bottom_xyz": [round(cx, 5), round(cy, 5), round(min_z, 5)],
            "grasp_xyz": [round(cx, 5), round(cy, 5), round(float(grasp_z), 5)],
            "rim_center_xyz": [round(float(rim_xy[0]), 5), round(float(rim_xy[1]), 5), round(top_z, 5)],
            "size_xyz": [round(float(max(0.005, p95[i] - p05[i])), 4) for i in range(3)],
            "yaw_rad": round(yaw_rad, 4),
            "grasp_yaw_rad": round(grasp_yaw_rad, 4),
            "n_pts": int(pts.shape[0]),
        }

    def _record_entity(self, label: str, res: dict[str, Any]) -> None:
        self.last_entities.append({"id": str(label), **res})
        if len(self.last_entities) > 64:
            self.last_entities = self.last_entities[-64:]

    def _resolve_cam_with_cache(
        self,
        target: Any,
        snap: Snapshot,
        cam_models: dict[str, CameraModel],
        cam: str,
        *,
        min_score: float = 0.0,
    ) -> tuple[str, tuple[np.ndarray, Segment | None] | None, list[tuple[np.ndarray, Segment, float]]]:
        """Resolve `cam='auto'` ranking unobstructed views and caching SAM3 output to avoid duplicate RPCs."""
        if str(cam).strip().lower() != "auto":
            return canon_cam_name(cam), None, []
        depth_cams = self._depth_cams(snap, cam_models)
        if isinstance(target, str):
            lbl = target.strip()
            best_score = -1.0
            best_cam = "head"
            best_mask_seg: tuple[np.ndarray, Segment | None] | None = None
            best_cands: list[tuple[np.ndarray, Segment, float]] = []
            for cname in ("left_wrist", "right_wrist", "head"):
                cm_w = depth_cams.get(cname)
                d_w = snap.depth(cname)
                if cm_w is None or d_w is None:
                    continue
                mw, seg_w = self._clean_sam3_mask(snap, cname, cm_w, text=lbl, min_score=min_score)
                if mw is None:
                    continue
                area_px = int(np.count_nonzero(mw))
                if area_px < 20:
                    continue
                d_m = np.asarray(d_w, dtype=np.float32)
                if d_m.shape[:2] != mw.shape[:2]:
                    d_m = cv2.resize(d_m, (mw.shape[1], mw.shape[0]), interpolation=cv2.INTER_NEAREST)
                vals_d = d_m[mw]
                n_valid_d = int(np.count_nonzero(np.isfinite(vals_d) & (vals_d >= MIN_DEPTH_M) & (vals_d <= MAX_DEPTH_M)))
                if n_valid_d < 12:
                    continue
                ys, xs = np.nonzero(mw)
                mh, mw_w = mw.shape[:2]
                touches_border = (
                    int(xs.min()) < 12
                    or int(ys.min()) < 12
                    or int(xs.max()) >= mw_w - 12
                    or int(ys.max()) >= mh - 12
                )
                periphery_factor = 1.0
                if (
                    cname != "head"
                    and cm_w.distortion_model == "fisheye"
                    and cm_w.dist_coeffs is not None
                    and cm_w.dist_coeffs.size == 4
                ):
                    xd_m = (xs.astype(np.float64) - cm_w.cx) / max(1.0, cm_w.fx)
                    yd_m = (ys.astype(np.float64) - cm_w.cy) / max(1.0, cm_w.fy)
                    theta_px, _, _, theta_ok = cm_w._fisheye_undistort_theta(xd_m, yd_m, cm_w.dist_coeffs)
                    theta_valid = theta_px[theta_ok]
                    if theta_valid.size == 0:
                        continue
                    theta_m = float(np.median(theta_valid))
                    if theta_m > math.radians(74.0):
                        continue
                    if theta_m > math.radians(45.0):
                        periphery_factor = max(0.25, math.cos(theta_m))
                solid_angle = min(float(n_valid_d) / max(1.0, cm_w.fx * cm_w.fy), 0.25)
                border_factor = 0.55 if touches_border else 1.0
                sam_sc = float(seg_w.score) if seg_w is not None else 0.5
                wrist_bonus = 1.15 if cname != "head" else 1.0
                rank_sc = sam_sc * solid_angle * border_factor * periphery_factor * wrist_bonus
                if rank_sc > best_score:
                    best_score = rank_sc
                    best_cam = cname
                    best_mask_seg = (mw, seg_w)
                    best_cands = list(self._last_sam3_candidates)
            return best_cam, best_mask_seg, best_cands
        arr = np.asarray(target, dtype=np.float64).reshape(-1) if not (isinstance(target, np.ndarray) and target.dtype == bool) else None
        if arr is not None and arr.size == 3:
            for wc in ("left_wrist", "right_wrist"):
                cm_w = depth_cams.get(wc)
                if cm_w is not None and snap.depth(wc) is not None and cm_w.pixel(arr, in_frame=True) is not None:
                    return wc, None, []
        return "head", None, []

    def _resolve_cam(
        self,
        target: Any,
        snap: Snapshot,
        cam_models: dict[str, CameraModel],
        cam: str,
        *,
        min_score: float = 0.0,
    ) -> str:
        """Resolve `cam='auto'` to sharpest calibrated/FK depth wrist view for text labels, else `'head'`."""
        best_cam, _, _ = self._resolve_cam_with_cache(target, snap, cam_models, cam, min_score=min_score)
        return best_cam

    @staticmethod
    def _cap_points(pts: np.ndarray, max_n: int = 800) -> np.ndarray:
        if pts.shape[0] <= max_n:
            return pts
        idx = np.round(np.linspace(0, pts.shape[0] - 1, max_n)).astype(np.int64)
        return pts[idx]

    def locate_3d(
        self,
        target: Any,
        *,
        cam: str = "head",
        cams: Sequence[str] | None = None,
        min_score: float = 0.0,
        queue_view: bool = False,
        erode_px: int = 2,
        foreground_bias: bool = False,
        _allow_depth_fg_fallback: bool = True,
    ) -> _AttrDict:
        """Locate object/pixel/box in `base_link` 3D using calibrated/FK depth + SAM3 + multi-view fusion.

        Pass `cam="auto"` to automatically prefer a high-res wrist RGB-D view when visible,
        falling back to `"head"`. Refuses 3D unprojection on depthless uncalibrated single views.
        """
        snap, cam_models = self._snap_and_cams()
        all_cams = self._all_cams(snap, cam_models)
        depth_cams = self._depth_cams(snap, cam_models)
        cam_c, cached_ms, cached_cands = self._resolve_cam_with_cache(target, snap, cam_models, cam, min_score=min_score)
        if cam_c not in snap.images:
            return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": "camera_unavailable"})

        cm_prim = depth_cams.get(cam_c) or all_cams.get(cam_c)
        if cm_prim is None:
            return _AttrDict(
                {
                    "ok": False,
                    "cam": cam_c,
                    "steps": 0,
                    "reason": f"camera {cam_c!r} has calibration['available']==False; pass cam='head' for 3D",
                }
            )
        has_cal_depth = (cam_c in depth_cams) and (snap.depth(cam_c) is not None)
        if (cam_c not in depth_cams) and len(all_cams) < 2:
            return _AttrDict(
                {
                    "ok": False,
                    "cam": cam_c,
                    "steps": 0,
                    "reason": f"camera {cam_c!r} has calibration['available']==False; pass cam='head' for 3D",
                }
            )

        mask_prim: np.ndarray | None = None
        uv_prim: tuple[float, float] | None = None
        box_out: list[int] | None = None
        label_str = ""
        used_depth_fg = False
        self._last_sam3_candidates = []

        if isinstance(target, str):
            label_str = target.strip()
            if cached_ms is not None:
                mask_prim, seg = cached_ms
                self._last_sam3_candidates = list(cached_cands)
            else:
                mask_prim, seg = self._clean_sam3_mask(snap, cam_c, cm_prim, text=label_str, min_score=min_score)
            if mask_prim is None and _allow_depth_fg_fallback and has_cal_depth and _is_blank_rgb(snap.image(cam_c)):
                dm_fg = snap.depth(cam_c)
                if dm_fg is not None:
                    mask_prim, box_out = self._depth_foreground_cluster(snap, cam_c, cm_prim, dm_fg)
                    used_depth_fg = mask_prim is not None
                    seg = None
            if mask_prim is None:
                return _AttrDict({"ok": False, "label": label_str, "cam": cam_c, "steps": 0, "reason": "not_found"})
            uv_prim = self._mask_interior_uv(mask_prim)
            if seg is not None and box_out is None:
                box_out = list(seg.box)
        elif isinstance(target, np.ndarray) and target.ndim == 2 and target.dtype == bool:
            mask_prim = target
            uv_prim = self._mask_interior_uv(mask_prim)
        else:
            try:
                arr = np.asarray(target, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError):
                return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": f"invalid_target ({type(target).__name__})"})
            if arr.size == 0:
                return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": "empty_target"})
            if arr.size == 3:
                # 3D query point: snap to nearest depth surface or pass through
                uv_p = cm_prim.pixel(arr, in_frame=True)
                return _AttrDict(
                    {
                        "ok": True,
                        "xyz": [round(float(v), 5) for v in arr],
                        "grasp_xyz": [round(float(v), 5) for v in arr],
                        "top_xyz": [round(float(v), 5) for v in arr],
                        "uv": [round(float(v), 1) for v in uv_p] if uv_p is not None else None,
                        "cam": cam_c,
                        "source": "3d_passthrough",
                        "steps": 0,
                    }
                )
            elif arr.size == 2:
                uv_prim = (float(arr[0]), float(arr[1]))
                dm = snap.depth(cam_c) if has_cal_depth else None
                if dm is not None:
                    # Try small 7x7 depth patch around pixel first for sub-cm point grounding
                    u0, v0 = int(round(uv_prim[0])), int(round(uv_prim[1]))
                    x0, x1 = max(0, u0 - 3), min(cm_prim.width, u0 + 4)
                    y0, y1 = max(0, v0 - 3), min(cm_prim.height, v0 + 4)
                    if x1 > x0 and y1 > y0:
                        gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
                        pts_patch = cm_prim.unproject_pixels(gx.ravel().astype(np.float64), gy.ravel().astype(np.float64), dm)
                        if pts_patch.shape[0] > 0:
                            pts_use = pts_patch
                            if pts_patch.shape[0] >= 4:
                                d_cam = np.linalg.norm(pts_patch - cm_prim.position, axis=1)
                                d_sorted = np.sort(d_cam)
                                d_anchor = float(d_sorted[min(1, d_sorted.size - 1)])
                                d_bg = float(np.percentile(d_cam, 85))
                                if foreground_bias or (d_bg - d_anchor) > 0.04:
                                    fg = pts_patch[d_cam <= d_anchor + 0.025]
                                    if fg.shape[0] >= 2:
                                        pts_use = fg
                            p_med = np.median(pts_use, axis=0)
                            return _AttrDict(
                                {
                                    "ok": True,
                                    "xyz": [round(float(v), 5) for v in p_med],
                                    "grasp_xyz": [round(float(v), 5) for v in p_med],
                                    "top_xyz": [round(float(v), 5) for v in p_med],
                                    "uv": [round(uv_prim[0], 1), round(uv_prim[1], 1)],
                                    "cam": cam_c,
                                    "source": "depth_patch",
                                    "steps": 0,
                                }
                            )
                if has_cal_depth:
                    mask_prim, _ = self._clean_sam3_mask(snap, cam_c, cm_prim, points=[uv_prim], min_score=min_score)
            elif arr.size == 4:
                x0, y0, x1, y1 = int(round(arr[0])), int(round(arr[1])), int(round(arr[2])), int(round(arr[3]))
                if x1 < x0:
                    x0, x1 = x1, x0
                if y1 < y0:
                    y0, y1 = y1, y0
                box_out = [x0, y0, x1, y1]
                mask_prim, _ = self._clean_sam3_mask(snap, cam_c, cm_prim, box=[x0, y0, x1, y1], min_score=min_score)
                if mask_prim is None:
                    h_i, w_i = snap.image(cam_c).shape[:2]
                    cx0, cx1 = max(0, min(w_i, x0)), max(0, min(w_i, x1))
                    cy0, cy1 = max(0, min(h_i, y0)), max(0, min(h_i, y1))
                    if cx1 <= cx0 or cy1 <= cy0:
                        return _AttrDict({"ok": False, "cam": cam_c, "box": box_out, "steps": 0, "reason": "empty_box_roi"})
                    m_box = np.zeros((h_i, w_i), dtype=bool)
                    m_box[cy0:cy1, cx0:cx1] = True
                    mask_prim = m_box
                uv_prim = self._mask_interior_uv(mask_prim)
            else:
                return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": f"unsupported_locate_3d_target ({target!r})"})

        pts_list: list[np.ndarray] = []
        cams_used: list[str] = []
        tz = self.robot.measured_table_z
        dm_prim = snap.depth(cam_c) if has_cal_depth else None
        if mask_prim is not None and dm_prim is not None:
            img_area = float(max(1, cm_prim.width * cm_prim.height))

            def _box_frac(b: Any) -> float:
                if b is None or len(b) != 4:
                    return 0.0
                return float(max(0.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))) / img_area

            def _filter_table_bleed(pts: np.ndarray) -> np.ndarray:
                if tz is None or pts.shape[0] < 16:
                    return pts
                above = pts[pts[:, 2] >= tz - 0.035]
                if above.shape[0] >= 12 and above.shape[0] >= 0.15 * pts.shape[0]:
                    return above
                return pts

            def _unproj_clean(m_in: np.ndarray) -> np.ndarray:
                m_u = m_in
                if erode_px > 0 and int(np.count_nonzero(m_in)) > 80:
                    er = cv2.erode(m_in.astype(np.uint8), np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)) > 0
                    if int(np.count_nonzero(er)) >= 12:
                        m_u = er
                return _filter_table_bleed(cm_prim.unproject_mask(m_u, dm_prim, stride=2))

            p_p = _unproj_clean(mask_prim)
            # Reachable above-table priority when multiple SAM3 matches exist or primary mask bleeds off-table
            if label_str and p_p.shape[0] > 0 and len(self._last_sam3_candidates) > 1:
                med0 = np.median(p_p, axis=0)
                need_rerank = (
                    math.hypot(float(med0[0]), float(med0[1])) > 0.88
                    or (tz is not None and float(med0[2]) < tz - 0.08)
                    or _box_frac(box_out) > 0.45
                )
                if need_rerank:
                    top_sc = self._last_sam3_candidates[0][2]
                    rel_floor = max(0.38, 0.65 * top_sc)
                    best_reach: tuple[float, np.ndarray, Segment, np.ndarray] | None = None
                    for cand_m, cand_s, cand_sc in self._last_sam3_candidates[1:6]:
                        if cand_sc < rel_floor:
                            break
                        if _box_frac(cand_s.box) > 0.45:
                            continue
                        pc = _unproj_clean(cand_m)
                        if pc.shape[0] < 6:
                            continue
                        mc = np.median(pc, axis=0)
                        rc = math.hypot(float(mc[0]), float(mc[1]))
                        if rc <= 0.86 and (tz is None or mc[2] >= tz - 0.05):
                            if best_reach is None or rc < best_reach[0]:
                                best_reach = (rc, cand_m, cand_s, pc)
                    if best_reach is not None:
                        _, mask_prim, seg_r, p_p = best_reach
                        uv_prim = self._mask_interior_uv(mask_prim)
                        box_out = list(seg_r.box)
            if p_p.shape[0] > 0:
                pts_list.append(self._cap_points(p_p, 800))
                cams_used.append(cam_c)

        # Multi-view calibrated depth fusion: cap per-view density equally and scale outlier gate from mask 3D span
        extra_cams = [canon_cam_name(c) for c in (cams or ("head", "left_wrist", "right_wrist")) if canon_cam_name(c) != cam_c]
        if pts_list and (not used_depth_fg):
            rough_center = np.median(pts_list[0], axis=0)
            if pts_list[0].shape[0] >= 4:
                span_m = float(np.linalg.norm(np.percentile(pts_list[0], 95.0, axis=0) - np.percentile(pts_list[0], 5.0, axis=0)))
                rad_gate = max(0.14, min(0.45, 0.75 * span_m))
            else:
                rad_gate = 0.14
            for oc in extra_cams:
                cm_o = depth_cams.get(oc)
                dm_o = snap.depth(oc)
                if cm_o is None or dm_o is None:
                    continue
                if cm_o.pixel(rough_center, in_frame=True) is None:
                    continue
                if label_str:
                    m_o, _ = self._clean_sam3_mask(snap, oc, cm_o, text=label_str, min_score=min_score)
                    if m_o is None:
                        continue
                    p_o = cm_o.unproject_mask(m_o, dm_o, stride=2)
                    if p_o.shape[0] > 0:
                        close = np.linalg.norm(p_o - rough_center[None, :], axis=1) <= rad_gate
                        if int(np.count_nonzero(close)) >= 6:
                            pts_list.append(self._cap_points(p_o[close], 800))
                            cams_used.append(oc)

        if pts_list:
            local_sup = (
                self._estimate_local_support_z(mask_prim, dm_prim, cm_prim, tz)
                if (tz is not None and mask_prim is not None and dm_prim is not None)
                else None
            )
            cam_pos_stat = cm_prim.position if (len(cams_used) == 1 and cm_prim is not None) else None
            stats = self._robust_point_stats(
                np.vstack(pts_list),
                tz,
                cam_pos=cam_pos_stat,
                local_support_z=local_sup,
            )
            src_lbl = "depth_foreground_fallback" if used_depth_fg else ("depth_fusion" if len(cams_used) > 1 else "depth_sam3")
            out = {
                "ok": True,
                "label": label_str or None,
                "cam": cam_c,
                "cams_used": cams_used,
                "uv": [round(float(uv_prim[0]), 1), round(float(uv_prim[1]), 1)] if uv_prim is not None else None,
                "box": box_out,
                "source": src_lbl,
                "steps": 0,
                **stats,
            }
            if queue_view:
                self._queue_annotated_locate(snap, cam_c, mask_prim, uv_prim, out)
            self._record_entity(label_str or "target", out)
            return _AttrDict(out)

        # Fallback: multi-view SAM3 + RoMaV2 stereo ray triangulation using FK-grounded cameras (no depth required)
        if uv_prim is not None:
            o_a, d_a = cm_prim.ray(uv_prim)
            rays: list[tuple[np.ndarray, np.ndarray]] = [(o_a, d_a)]
            st_cams = [cam_c]
            img_p = snap.image(cam_c)
            t_seed = (tz - float(o_a[2])) / float(d_a[2]) if tz is not None and float(d_a[2]) < -0.05 else -1.0
            seed_valid = 0.08 <= t_seed <= 2.4
            pt_seed = o_a + t_seed * d_a if seed_valid else None
            sec_order = [canon_cam_name(c) for c in (cams or ("head", "left_wrist", "right_wrist")) if canon_cam_name(c) != cam_c]
            for oc in all_cams:
                if oc != cam_c and oc not in sec_order:
                    sec_order.append(oc)

            if not _is_blank_rgb_arr(img_p):
                for oc in sec_order:
                    cm_o = all_cams.get(oc)
                    img_o = snap.image(oc)
                    if cm_o is None or _is_blank_rgb_arr(img_o):
                        continue
                    cands_uv: list[tuple[float, float]] = []
                    try:
                        res = self.romav2.match_pair(img_p, img_o, {"q": list(uv_prim)}, filter_threshold=0.12)
                        q_out = (res.get("queries") or {}).get("q")
                        if isinstance(q_out, dict) and q_out.get("uv") is not None:
                            cands_uv.append((float(q_out["uv"][0]), float(q_out["uv"][1])))
                    except Exception:
                        pass
                    if label_str:
                        try:
                            m_o, _ = self._clean_sam3_mask(snap, oc, cm_o, text=label_str, min_score=min_score)
                            if m_o is not None:
                                cands_uv.append(self._mask_interior_uv(m_o))
                        except Exception:
                            pass
                    if pt_seed is not None and not cands_uv:
                        uv_s = cm_o.pixel(pt_seed, in_frame=True)
                        if uv_s is not None:
                            try:
                                m_pt, _ = self._clean_sam3_mask(snap, oc, cm_o, points=[uv_s])
                                if m_pt is not None:
                                    cands_uv.append(self._mask_interior_uv(m_pt))
                            except Exception:
                                pass
                    for uv_cand in cands_uv:
                        if not (0.0 <= uv_cand[0] < cm_o.width and 0.0 <= uv_cand[1] < cm_o.height):
                            continue
                        r_o = cm_o.ray(uv_cand)
                        try:
                            p_try, _, gap_try, par_try = triangulate_rays([rays[0], r_o], focal_px=cm_prim.fx)
                        except Exception:
                            continue
                        d1 = float(np.dot(p_try - o_a, d_a))
                        d2 = float(np.dot(p_try - r_o[0], r_o[1]))
                        if (
                            np.all(np.isfinite(p_try))
                            and 0.08 <= d1 <= 2.4
                            and 0.08 <= d2 <= 2.4
                            and par_try >= 4.0
                            and gap_try <= 0.045
                            and math.hypot(float(p_try[0]), float(p_try[1])) <= 2.2
                            and float(p_try[2]) >= 0.03
                        ):
                            rays.append(r_o)
                            st_cams.append(oc)
                            break

            if len(rays) >= 2:
                p_est, _, gap_m, par_deg = triangulate_rays(rays, focal_px=cm_prim.fx)
                if np.all(np.isfinite(p_est)) and par_deg >= 4.0 and gap_m <= 0.06:
                    p_r = [round(float(v), 5) for v in p_est]
                    # Estimate horizontal extent and yaw from primary mask rays intersecting z = p_est[2]
                    size_est = [0.04, 0.04, 0.04]
                    yaw_est = 0.0
                    gyaw_est = 0.0
                    if mask_prim is not None:
                        ys_m, xs_m = np.nonzero(mask_prim)
                        if xs_m.size >= 12:
                            stride_m = max(1, xs_m.size // 200)
                            px_sub = np.column_stack([xs_m[::stride_m], ys_m[::stride_m]])
                            dirs_m = cm_prim.rays(px_sub)
                            dz_ok = np.abs(dirs_m[:, 2]) > 0.05
                            if int(np.count_nonzero(dz_ok)) >= 6:
                                t_h = (float(p_est[2]) - float(cm_prim.position[2])) / dirs_m[dz_ok, 2]
                                in_r = (t_h >= 0.08) & (t_h <= 2.4)
                                if int(np.count_nonzero(in_r)) >= 6:
                                    pts_xy = cm_prim.position[:2] + t_h[in_r, None] * dirs_m[dz_ok][in_r, :2]
                                    pts_xy = pts_xy[np.linalg.norm(pts_xy - p_est[None, :2], axis=1) <= 0.40]
                                    if len(pts_xy) >= 6:
                                        ctr_xy = pts_xy - np.mean(pts_xy, axis=0)
                                        ev_s, evec_s = np.linalg.eigh((ctr_xy.T @ ctr_xy) / float(len(pts_xy)))
                                        ord_s = np.argsort(ev_s)[::-1]
                                        v_maj, v_min = evec_s[:, ord_s[0]], evec_s[:, ord_s[1]]
                                        p0_s = ctr_xy @ v_maj
                                        p1_s = ctr_xy @ v_min
                                        maj_m = max(float(np.percentile(p0_s, 96.0) - np.percentile(p0_s, 4.0)), 0.015)
                                        min_m = max(float(np.percentile(p1_s, 96.0) - np.percentile(p1_s, 4.0)), 0.015)
                                        h_est = max(0.02, float(p_est[2]) - tz + 0.02) if tz is not None and float(p_est[2]) > tz else 0.04
                                        size_est = [round(maj_m, 4), round(min_m, 4), round(h_est, 4)]
                                        gyaw_est = _minor_axis_grasp_yaw(v_min)
                                        yaw_est = round(float(math.atan2(float(v_maj[1]), float(v_maj[0]))), 4)
                    top_z_st = round(float(p_est[2]) + 0.5 * size_est[2], 5)
                    bot_z_st = round(max(0.03, float(p_est[2]) - 0.5 * size_est[2]), 5)
                    out = {
                        "ok": True,
                        "label": label_str or None,
                        "cam": cam_c,
                        "cams_used": st_cams,
                        "xyz": p_r,
                        "grasp_xyz": p_r,
                        "top_xyz": [p_r[0], p_r[1], top_z_st],
                        "bottom_xyz": [p_r[0], p_r[1], bot_z_st],
                        "rim_center_xyz": [p_r[0], p_r[1], top_z_st],
                        "size_xyz": size_est,
                        "yaw_rad": yaw_est,
                        "grasp_yaw_rad": round(gyaw_est, 4),
                        "uv": [round(float(uv_prim[0]), 1), round(float(uv_prim[1]), 1)],
                        "box": box_out,
                        "gap_mm": round(gap_m * 1000.0, 2),
                        "parallax_deg": round(par_deg, 1),
                        "source": "stereo_triangulation",
                        "steps": 0,
                    }
                    if queue_view:
                        self._queue_annotated_locate(snap, cam_c, mask_prim, uv_prim, out)
                    self._record_entity(label_str or "target", out)
                    return _AttrDict(out)

            # Tabletop ray intersection fallback ONLY when depth or multi-view failed
            if tz is not None and cam_c in depth_cams and abs(float(d_a[2])) > 1e-4:
                t_ray = (tz - float(o_a[2])) / float(d_a[2])
                if t_ray > MIN_DEPTH_M:
                    p_est = o_a + d_a * t_ray
                    p_r = [round(float(v), 5) for v in p_est]
                    out = {
                        "ok": True,
                        "label": label_str or None,
                        "xyz": p_r,
                        "grasp_xyz": p_r,
                        "top_xyz": p_r,
                        "rim_center_xyz": p_r,
                        "uv": [round(float(uv_prim[0]), 1), round(float(uv_prim[1]), 1)],
                        "source": "ray_table_fallback",
                        "steps": 0,
                    }
                    self._record_entity(label_str or "target", out)
                    return _AttrDict(out)

        if cam_c not in depth_cams:
            return _AttrDict(
                {
                    "ok": False,
                    "label": label_str or None,
                    "cam": cam_c,
                    "steps": 0,
                    "reason": f"camera {cam_c!r} has calibration['available']==False and stereo triangulation failed",
                }
            )
        return _AttrDict({"ok": False, "label": label_str or None, "cam": cam_c, "steps": 0, "reason": "no_depth_or_stereo"})

    def _queue_annotated_locate(
        self,
        snap: Snapshot,
        cam_c: str,
        mask: np.ndarray | None,
        uv: tuple[float, float] | None,
        info: dict[str, Any],
    ) -> None:
        vis_base, used_dr = self._rgb_or_depth_relief(snap, cam_c)
        if vis_base is None:
            return
        vis = vis_base.copy()
        if mask is not None:
            m_vis = mask if mask.shape[:2] == vis.shape[:2] else cv2.resize(mask.astype(np.uint8), (vis.shape[1], vis.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            overlay = vis.copy()
            overlay[m_vis] = (0, 220, 120)
            vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0.0)
        if uv is not None:
            cv2.circle(vis, (int(round(uv[0])), int(round(uv[1]))), 7, (255, 220, 0), 2, cv2.LINE_AA)
        label = str(info.get("label") or "target")
        xyz = info.get("xyz")
        dr_tag = " [DEPTH]" if used_dr else ""
        txt = (f"{label}: {xyz}" if xyz else label) + dr_tag
        cv2.putText(vis, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 0), 2, cv2.LINE_AA)
        if self.runtime is not None and hasattr(self.runtime, "queue_image"):
            self.runtime.queue_image(vis, f"locate_{cam_c}", caption=txt)

    def _resolve_target_mask(
        self,
        target: Any,
        snap: Snapshot,
        cam_c: str,
        cm: CameraModel,
        *,
        min_score: float = 0.0,
    ) -> tuple[np.ndarray | None, list[int] | None, str]:
        """Resolve text label, `[x0,y0,x1,y1]` box, or bool mask into `(mask, box, label_str)`."""
        if isinstance(target, np.ndarray) and target.ndim == 2 and target.dtype == bool:
            ys, xs = np.nonzero(target)
            bx = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if xs.size else None
            return target, bx, ""
        if isinstance(target, str):
            lbl = target.strip()
            m, seg = self._clean_sam3_mask(snap, cam_c, cm, text=lbl, min_score=min_score)
            return m, (list(seg.box) if seg is not None else None), lbl
        arr = np.asarray(target, dtype=np.float64).reshape(-1)
        if arr.size == 4:
            x0, y0, x1, y1 = int(round(arr[0])), int(round(arr[1])), int(round(arr[2])), int(round(arr[3]))
            x0, x1 = max(0, min(x0, x1)), min(cm.width, max(x0, x1))
            y0, y1 = max(0, min(y0, y1)), min(cm.height, max(y0, y1))
            m = np.zeros((cm.height, cm.width), dtype=bool)
            if x1 > x0 and y1 > y0:
                m[y0:y1, x0:x1] = True
            return m, [x0, y0, x1, y1], ""
        return None, None, ""

    @staticmethod
    def _fit_plane_svd(pts: np.ndarray) -> tuple[np.ndarray, float]:
        """Fit plane `(n_hat, d)` such that `n_hat @ p + d ≈ 0` with `n_hat` oriented toward viewer/up."""
        center = np.mean(pts, axis=0)
        _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
        n = vt[-1]
        n = n / max(float(np.linalg.norm(n)), 1e-9)
        if abs(float(n[2])) >= 0.4 and n[2] < 0.0:
            n = -n
        elif abs(float(n[2])) < 0.4 and n[0] > 0.0:
            # Vertical workspace surface: orient normal back toward robot (`-X`)
            n = -n
        d = -float(np.dot(n, center))
        return n, d

    def fit_axis_3d(
        self,
        target: Any = None,
        *,
        cam: str = "head",
        erode_px: int = 1,
        min_score: float = 0.0,
        mask: Any = None,
    ) -> _AttrDict:
        """Fit dominant 3D principal axis, endpoints, radius, and orientation on calibrated/FK RGB-D."""
        snap, cam_models = self._snap_and_cams()
        depth_cams = self._depth_cams(snap, cam_models)
        if target is None and mask is not None:
            target = mask
        if target is None:
            return _AttrDict({"ok": False, "cam": canon_cam_name(cam), "steps": 0, "reason": "missing_target_or_mask"})
        cam_c, cached_ms, cached_cands = self._resolve_cam_with_cache(target, snap, cam_models, cam, min_score=min_score)
        cm = depth_cams.get(cam_c)
        dm = snap.depth(cam_c)
        if cm is None or dm is None:
            return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": "calibrated_depth_unavailable"})

        if cached_ms is not None and isinstance(target, str):
            resolved_mask, seg_c = cached_ms
            box = list(seg_c.box) if seg_c is not None else None
            lbl = target.strip()
            self._last_sam3_candidates = list(cached_cands)
        else:
            resolved_mask, box, lbl = self._resolve_target_mask(target, snap, cam_c, cm, min_score=min_score)
        if resolved_mask is not None and mask is not None and target is not mask:
            ext_m = np.asarray(mask, dtype=bool)
            if ext_m.shape == resolved_mask.shape:
                resolved_mask = resolved_mask & ext_m
        mask_use = resolved_mask
        if mask_use is None:
            return _AttrDict({"ok": False, "cam": cam_c, "label": lbl, "steps": 0, "reason": "not_found"})
        if erode_px > 0 and int(np.count_nonzero(mask_use)) > 60:
            er = cv2.erode(mask_use.astype(np.uint8), np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)) > 0
            if int(np.count_nonzero(er)) >= 12:
                mask_use = er

        pts = cm.unproject_mask(mask_use, dm, stride=1 if cm.width <= 640 else 2)
        if pts.shape[0] < 8:
            return _AttrDict({"ok": False, "cam": cam_c, "label": lbl, "steps": 0, "reason": "insufficient_depth_points"})

        med = np.median(pts, axis=0)
        mad = np.maximum(np.median(np.abs(pts - med), axis=0), 0.015)
        pts = pts[np.all(np.abs(pts - med) <= 3.0 * mad + 0.02, axis=1)]
        if pts.shape[0] < 6:
            return _AttrDict({"ok": False, "cam": cam_c, "label": lbl, "steps": 0, "reason": "outlier_filtered_empty"})

        center = np.mean(pts, axis=0)
        cov = np.cov((pts - center).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        v_maj = eigvecs[:, order[0]]
        if v_maj[0] < 0.0:
            v_maj = -v_maj
        v_maj /= max(float(np.linalg.norm(v_maj)), 1e-9)

        proj = (pts - center) @ v_maj
        t_lo = float(np.percentile(proj, 3.0))
        t_hi = float(np.percentile(proj, 97.0))
        end_a = center + t_lo * v_maj
        end_b = center + t_hi * v_maj
        top_end, bot_end = (end_a, end_b) if end_a[2] >= end_b[2] else (end_b, end_a)

        perp = pts - (center[None, :] + proj[:, None] * v_maj[None, :])
        perp_r = float(np.percentile(np.linalg.norm(perp, axis=1), 85.0))
        yaw = float(math.atan2(float(v_maj[1]), float(v_maj[0])))
        pitch_h = float(math.asin(max(-1.0, min(1.0, float(v_maj[2])))))

        return _AttrDict(
            {
                "ok": True,
                "label": lbl or None,
                "cam": cam_c,
                "box": box,
                "center_xyz": [round(float(x), 5) for x in center],
                "axis_3d": [round(float(x), 4) for x in v_maj],
                "length_m": round(max(0.005, t_hi - t_lo), 4),
                "radius_m": round(max(0.002, perp_r), 4),
                "end_a_xyz": [round(float(x), 5) for x in end_a],
                "end_b_xyz": [round(float(x), 5) for x in end_b],
                "top_end_xyz": [round(float(x), 5) for x in top_end],
                "bottom_end_xyz": [round(float(x), 5) for x in bot_end],
                "yaw_rad": round(yaw, 4),
                "pitch_from_horiz_rad": round(pitch_h, 4),
                "n_pts": int(pts.shape[0]),
                "steps": 0,
            }
        )

    def find_cavity_3d(
        self,
        target: Any,
        *,
        cam: str = "head",
        min_depth_drop_m: float = 0.008,
        min_score: float = 0.0,
        toward_xyz: Any = None,
    ) -> _AttrDict:
        """Detect recessed slot/hole/rim cavity center & axis inside container/surface ROI on calibrated/FK RGB-D."""
        snap, cam_models = self._snap_and_cams()
        depth_cams = self._depth_cams(snap, cam_models)
        cam_c, cached_ms, cached_cands = self._resolve_cam_with_cache(target, snap, cam_models, cam, min_score=min_score)
        cm = depth_cams.get(cam_c)
        dm = snap.depth(cam_c)
        rgb, _ = self._rgb_or_depth_relief(snap, cam_c)
        if cm is None or dm is None or rgb is None:
            return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": "calibrated_rgbd_unavailable"})

        if cached_ms is not None and isinstance(target, str):
            mask, seg_c = cached_ms
            box = list(seg_c.box) if seg_c is not None else None
            lbl = target.strip()
            self._last_sam3_candidates = list(cached_cands)
        else:
            mask, box, lbl = self._resolve_target_mask(target, snap, cam_c, cm, min_score=min_score)
        if mask is None:
            return _AttrDict({"ok": False, "cam": cam_c, "label": lbl, "steps": 0, "reason": "not_found"})

        pts_all = cm.unproject_mask(mask, dm, stride=1)
        if pts_all.shape[0] < 20:
            return _AttrDict({"ok": False, "cam": cam_c, "label": lbl, "steps": 0, "reason": "insufficient_depth_points"})

        # Fit supporting rim/surface plane on the upper-depth (closer-to-camera / top-surface) 70% of points
        vs, us = np.nonzero(mask)
        if dm.shape[:2] != (cm.height, cm.width):
            dm_rs = cv2.resize(dm.astype(np.float32), (cm.width, cm.height), interpolation=cv2.INTER_NEAREST)
        else:
            dm_rs = dm
        z_vals = dm_rs[vs, us].astype(np.float64)
        valid_px = np.isfinite(z_vals) & (z_vals >= MIN_DEPTH_M)
        if int(np.count_nonzero(valid_px)) < 20:
            return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": "invalid_depth"})

        z_valid = z_vals[valid_px]
        pts_px = cm.unproject_pixels(us[valid_px].astype(np.float64), vs[valid_px].astype(np.float64), dm_rs)

        def _fit_toward_cam(pts_in: np.ndarray) -> tuple[np.ndarray, float]:
            c_m = np.mean(pts_in, axis=0)
            _, _, vt_m = np.linalg.svd(pts_in - c_m, full_matrices=False)
            n_m = vt_m[-1]
            n_m = n_m / max(float(np.linalg.norm(n_m)), 1e-9)
            # Orient plane normal back toward camera so recessed interior points have signed < 0
            if float(np.dot(n_m, cm.axis)) > 0.0:
                n_m = -n_m
            return n_m, -float(np.dot(n_m, c_m))

        # Seed rim plane from closest-to-camera pixels so deep cavity interiors never tilt initial SVD
        rim_seed = pts_px[z_valid <= float(np.percentile(z_valid, 45.0))]
        if rim_seed.shape[0] < 12:
            rim_seed = pts_px
        n_hat, d_plane = _fit_toward_cam(rim_seed)
        signed = pts_px @ n_hat + d_plane
        s_top = float(np.percentile(signed, 95.0))
        rim_pts = pts_px[signed >= s_top - 0.025]
        if rim_pts.shape[0] < 12:
            rim_pts = pts_px[signed >= float(np.percentile(signed, 55.0))]
        if rim_pts.shape[0] >= 12:
            n_hat, d_plane = _fit_toward_cam(rim_pts)
            signed = pts_px @ n_hat + d_plane

        # Interior mask (eroded slightly) to avoid outer tabletop edge false positives
        u8 = mask.astype(np.uint8)
        inner = cv2.erode(u8, np.ones((5, 5), np.uint8)) > 0
        if int(np.count_nonzero(inner)) < 12:
            inner = mask

        recessed = signed < -float(min_depth_drop_m)
        # Also detect dark slit inside bright/uniform top face when depth cannot resolve very narrow coin/USB slots
        gray = cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2GRAY)
        if gray.shape[:2] != (cm.height, cm.width):
            gray = cv2.resize(gray, (cm.width, cm.height), interpolation=cv2.INTER_AREA)

        cav_pts = pts_px[recessed] if int(np.count_nonzero(recessed)) >= 6 else np.zeros((0, 3), dtype=np.float64)
        src_mode = "depth_recess"
        max_drop = float(-np.min(signed)) if signed.size else 0.0

        if cav_pts.shape[0] < 6:
            # Photometric dark-cavity fallback restricted inside `inner` surface and projected onto fitted plane
            vals_in = gray[inner].astype(np.float64)
            dark_thresh = max(12.0, float(np.percentile(vals_in, 12.0)))
            dark_mask = inner & (gray <= dark_thresh)
            if int(np.count_nonzero(dark_mask)) >= 5:
                vs_d, us_d = np.nonzero(dark_mask)
                pts_d = []
                for u_d, v_d in zip(us_d[::1], vs_d[::1]):
                    ro, rd = cm.ray((float(u_d), float(v_d)))
                    denom = float(np.dot(n_hat, rd))
                    if abs(denom) > 1e-4:
                        t_hit = -(float(np.dot(n_hat, ro)) + d_plane) / denom
                        if t_hit > MIN_DEPTH_M:
                            pts_d.append(ro + t_hit * rd)
                if pts_d:
                    cav_pts = np.asarray(pts_d, dtype=np.float64)
                    src_mode = "plane_dark_cavity"

        rim_pool = rim_pts if rim_pts.shape[0] >= 6 else pts_px
        rim_center = np.median(rim_pool, axis=0)
        rim_rad = float(np.percentile(np.linalg.norm(rim_pool - rim_center, axis=1), 90.0))
        rad_xy = np.linalg.norm(rim_pool[:, :2] - rim_center[None, :2], axis=1)
        rim_protrusion = rim_pool[int(np.argmax(rad_xy))] if rim_pool.shape[0] > 0 else rim_center

        spout_out: list[float] | None = None
        if toward_xyz is not None and rim_pool.shape[0] > 0:
            try:
                t_arr = np.asarray(toward_xyz, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError):
                t_arr = np.zeros((0,), dtype=np.float64)
            if t_arr.size >= 2 and np.all(np.isfinite(t_arr[:2])):
                d2 = t_arr[:2] - rim_center[:2]
                dn = float(np.linalg.norm(d2))
                if dn > 1e-6:
                    u2 = d2 / dn
                    proj_xy = (rim_pool[:, :2] - rim_center[None, :2]) @ u2
                    top_mask = proj_xy >= float(np.percentile(proj_xy, 90.0))
                    sp_pt = np.median(rim_pool[top_mask], axis=0) if np.any(top_mask) else rim_protrusion
                    spout_out = [round(float(x), 5) for x in sp_pt]

        if cav_pts.shape[0] < 4:
            # No sharp sub-cavity found -> fall back to top rim centroid as conservative target
            cav_center = rim_center.copy()
            slot_yaw = 0.0
            slot_size = [round(2.0 * rim_rad, 4), round(2.0 * rim_rad, 4), round(max(0.005, max_drop), 4)]
            src_mode = "rim_center"
        else:
            cav_center = np.median(cav_pts, axis=0)
            p05_c = np.percentile(cav_pts, 5.0, axis=0)
            p95_c = np.percentile(cav_pts, 95.0, axis=0)
            slot_size = [round(float(max(0.003, p95_c[i] - p05_c[i])), 4) for i in range(3)]
            slot_yaw = 0.0
            if cav_pts.shape[0] >= 6:
                xy_c = cav_pts[:, :2] - np.mean(cav_pts[:, :2], axis=0)
                ev, evec = np.linalg.eigh((xy_c.T @ xy_c) / float(cav_pts.shape[0]))
                vm = evec[:, int(np.argmax(ev))]
                slot_yaw = float(math.atan2(float(vm[1]), float(vm[0])))

        return _AttrDict(
            {
                "ok": True,
                "label": lbl or None,
                "cam": cam_c,
                "box": box,
                "source": src_mode,
                "surface_normal": [round(float(x), 4) for x in n_hat],
                "rim_xyz": [round(float(x), 5) for x in rim_center],
                "rim_radius_m": round(rim_rad, 4),
                "rim_protrusion_xyz": [round(float(x), 5) for x in rim_protrusion],
                "spout_xyz": spout_out,
                "cavity_xyz": [round(float(x), 5) for x in cav_center],
                "slot_yaw_rad": round(slot_yaw, 4),
                "slot_size_m": slot_size,
                "depth_drop_m": round(max(0.0, max_drop), 4),
                "steps": 0,
            }
        )

    def extract_surface_curve_3d(
        self,
        roi_or_target: Any,
        *,
        cam: str = "head",
        mode: str = "dark",
        max_points: int = 24,
        n_pts: int | None = None,
        min_area_px: int = 12,
        min_score: float = 0.0,
    ) -> _AttrDict:
        """Extract ordered 3D polylines from surface markings/strokes (`dark`|`bright`|`edges`) via depth plane."""
        if n_pts is not None:
            max_points = int(n_pts)
        snap, cam_models = self._snap_and_cams()
        depth_cams = self._depth_cams(snap, cam_models)
        cam_c = self._resolve_cam(roi_or_target, snap, cam_models, cam, min_score=min_score)
        cm = depth_cams.get(cam_c)
        dm = snap.depth(cam_c)
        rgb = snap.image(cam_c)
        if cm is None or dm is None or rgb is None:
            return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": "calibrated_rgbd_unavailable"})

        mask, box, lbl = self._resolve_target_mask(roi_or_target, snap, cam_c, cm, min_score=min_score)
        if mask is None:
            return _AttrDict({"ok": False, "cam": cam_c, "label": lbl, "steps": 0, "reason": "not_found"})

        dm_rs = (
            cv2.resize(dm.astype(np.float32), (cm.width, cm.height), interpolation=cv2.INTER_NEAREST)
            if dm.shape[:2] != (cm.height, cm.width)
            else dm
        )
        own_arm = cam_c.removesuffix("_wrist") if cam_c in {"left_wrist", "right_wrist"} else None
        r_mask = self.robot.render_robot_mask(cm, snap, exclude_wrist_arm=own_arm)
        r_mask = cv2.dilate(r_mask.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
        plane_mask = mask & (~r_mask)
        if int(np.count_nonzero(plane_mask)) < 15:
            plane_mask = mask
        pts_plane = cm.unproject_mask(plane_mask, dm_rs, stride=2)
        if pts_plane.shape[0] < 15:
            return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": "insufficient_surface_depth"})
        n_hat, d_plane = self._fit_plane_svd(pts_plane)
        res_p = pts_plane @ n_hat + d_plane
        med_p = float(np.median(res_p))
        mad_p = float(np.median(np.abs(res_p - med_p)))
        inliers = np.abs(res_p - med_p) <= max(0.008, 2.5 * mad_p)
        if int(np.count_nonzero(inliers)) >= 15:
            n_hat, d_plane = self._fit_plane_svd(pts_plane[inliers])

        rgb_rs = cv2.resize(rgb[:, :, :3], (cm.width, cm.height), interpolation=cv2.INTER_AREA) if rgb.shape[:2] != (cm.height, cm.width) else rgb[:, :, :3]
        gray = cv2.cvtColor(np.ascontiguousarray(rgb_rs, dtype=np.uint8), cv2.COLOR_RGB2GRAY)

        m_mode = str(mode).strip().lower()
        u8_m = mask.astype(np.uint8)
        inner = (cv2.erode(u8_m, np.ones((5, 5), np.uint8)) > 0) & (~r_mask)
        if int(np.count_nonzero(inner)) < 20:
            inner = plane_mask
        vals = gray[inner].astype(np.float64)
        med_g = float(np.median(vals))
        mad_g = max(8.0, float(np.median(np.abs(vals - med_g))))

        if m_mode == "bright":
            fg = inner & (gray.astype(np.float64) >= med_g + 2.2 * mad_g)
        elif m_mode == "edges":
            edges = cv2.Canny(gray, 50, 140) > 0
            fg = inner & edges
        else:  # "dark": ink/pencil/chalk shadows on brighter paper/board
            fg = inner & (gray.astype(np.float64) <= med_g - 2.0 * mad_g)

        fg_u8 = (fg.astype(np.uint8)) * 255
        n_lbl, labels_img, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
        kept = np.zeros_like(fg)
        for cid in range(1, n_lbl):
            if int(stats[cid, cv2.CC_STAT_AREA]) >= int(min_area_px):
                kept |= labels_img == cid
        if not np.any(kept):
            return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": "no_surface_strokes_detected"})

        # Skeletonize to 1px centerlines and split at junctions so strokes stay centered (falling back to outer contours if empty)
        skel = _skeletonize_binary(kept)
        raw_polylines = _trace_skeleton_polylines(skel, min_len=4, join_aligned=True)
        if not raw_polylines:
            contours, _ = cv2.findContours((kept.astype(np.uint8)) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            raw_polylines = [cnt.reshape(-1, 2).astype(np.float64) for cnt in contours if len(cnt) >= 4]

        polylines_3d: list[list[list[float]]] = []
        total_len = 0.0
        n_target = max(4, int(max_points))
        contrast = (gray.astype(np.float32) - med_g) * (1 if m_mode == "bright" else -1)
        contrast = np.maximum(0.0, contrast - 0.5 * mad_g) * inner
        for pts2 in raw_polylines:
            if len(pts2) < 2:
                continue
            approx = cv2.approxPolyDP(
                np.asarray(pts2, dtype=np.float32).reshape(-1, 1, 2),
                epsilon=1.8,
                closed=False,
            )
            pts2_simp = approx.reshape(-1, 2).astype(np.float64) if approx.size >= 4 else pts2
            if m_mode != "edges":
                pts2_simp = _refine_stroke_center(pts2_simp, contrast)
            seg = np.linalg.norm(np.diff(pts2_simp, axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            if len(pts2_simp) > n_target and cum[-1] > 1e-6:
                q_arc = np.linspace(0.0, cum[-1], n_target)
                sub2 = np.column_stack(
                    [np.interp(q_arc, cum, pts2_simp[:, 0]), np.interp(q_arc, cum, pts2_simp[:, 1])]
                )
            else:
                sub2 = pts2_simp
            stroke_3d: list[list[float]] = []
            for u_p, v_p in sub2:
                ro, rd = cm.ray((float(u_p), float(v_p)))
                denom = float(np.dot(n_hat, rd))
                if abs(denom) > 1e-4:
                    t_hit = -(float(np.dot(n_hat, ro)) + d_plane) / denom
                    if t_hit > MIN_DEPTH_M:
                        pw = ro + t_hit * rd
                        stroke_3d.append([round(float(x), 5) for x in pw])
            if len(stroke_3d) >= 2:
                arr3 = np.asarray(stroke_3d, dtype=np.float64)
                total_len += float(np.sum(np.linalg.norm(np.diff(arr3, axis=0), axis=1)))
                polylines_3d.append(stroke_3d)

        # Also emit resampled centerline points directly from traced strokes (falling back to ridge transform)
        pts_3d_list: list[list[float]] = []
        if polylines_3d:
            flat_3d = [pt for st in polylines_3d for pt in st]
            step_f = max(1, int(math.ceil(len(flat_3d) / max(8, int(max_points)))))
            pts_3d_list = flat_3d[::step_f]
        else:
            dist_fg = cv2.distanceTransform(kept.astype(np.uint8), cv2.DIST_L2, 3)
            ridge = kept & (dist_fg >= np.maximum(1.0, 0.45 * float(np.max(dist_fg))))
            if not np.any(ridge):
                ridge = kept
            ry, rx = np.nonzero(ridge)
            if ry.size > 0:
                step_r = max(1, int(math.ceil(ry.size / max(8, int(max_points)))))
                for u_p, v_p in zip(rx[::step_r], ry[::step_r]):
                    ro, rd = cm.ray((float(u_p), float(v_p)))
                    denom = float(np.dot(n_hat, rd))
                    if abs(denom) > 1e-4:
                        t_hit = -(float(np.dot(n_hat, ro)) + d_plane) / denom
                        if t_hit > MIN_DEPTH_M:
                            pts_3d_list.append([round(float(x), 5) for x in (ro + t_hit * rd)])

        return _AttrDict(
            {
                "ok": bool(polylines_3d or pts_3d_list),
                "label": lbl or None,
                "cam": cam_c,
                "box": box,
                "mode": m_mode,
                "surface_normal": [round(float(x), 4) for x in n_hat],
                "polylines_3d": polylines_3d,
                "points_3d": pts_3d_list,
                "num_strokes": len(polylines_3d),
                "total_length_m": round(total_len, 4),
                "steps": 0,
            }
        )

    def scan_scene(
        self,
        labels: Sequence[str] | str | None = None,
        *,
        cam: str = "head",
        queue_view: bool = False,
    ) -> _AttrDict:
        """Scan `cam` via SAM3 + depth fusion in 0 dispatches; returns grounded object map."""
        snap, cam_models = self._snap_and_cams()
        if isinstance(labels, str):
            label_list = [tok.strip() for tok in labels.split(",") if tok.strip()]
        elif labels is not None:
            label_list = [str(tok).strip() for tok in labels if str(tok).strip()]
        else:
            label_list = list(DEFAULT_SCAN_LABELS)

        found: dict[str, dict[str, Any]] = {}
        for lbl in label_list:
            res = self.locate_3d(lbl, cam=cam, queue_view=False, _allow_depth_fg_fallback=False)
            if res.get("ok"):
                found[lbl] = dict(res)
        if not found:
            cam_fb = canon_cam_name("head" if str(cam).strip().lower() == "auto" else cam)
            if cam_fb in snap.images and _is_blank_rgb(snap.images.get(cam_fb)) and snap.depth(cam_fb) is not None:
                res_fg = self.locate_3d("foreground", cam=cam_fb, queue_view=False, _allow_depth_fg_fallback=True)
                if res_fg.get("ok"):
                    found["foreground_object"] = dict(res_fg)

        if queue_view and "head" in snap.images:
            vis_base, used_dr = self._rgb_or_depth_relief(snap, "head")
            if vis_base is not None:
                vis = vis_base.copy()
                for lbl, obj in found.items():
                    uv = obj.get("uv")
                    if uv:
                        u, v = int(round(uv[0])), int(round(uv[1]))
                        cv2.circle(vis, (u, v), 5, (0, 255, 180), -1, cv2.LINE_AA)
                        cv2.putText(vis, lbl, (u + 6, v - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 180), 1, cv2.LINE_AA)
                if used_dr:
                    cv2.putText(vis, "head [DEPTH]", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
                if self.runtime is not None and hasattr(self.runtime, "queue_image"):
                    dr_tag = " [DEPTH]" if used_dr else ""
                    self.runtime.queue_image(vis, "scan_scene", caption=f"scan_scene ({len(found)} objects){dr_tag}")

        return _AttrDict(
            {
                "ok": True,
                "table_z": self.robot.measured_table_z,
                "workspace": self.workspace_field.summary(),
                "objects": found,
                "cams_calibrated": sorted(cam_models.keys()),
                "steps": 0,
            }
        )

    def measure(
        self,
        target: Any,
        other: Any = None,
        *,
        cam: str = "head",
        cams: tuple[str, ...] = ("head", "left_wrist", "right_wrist"),
    ) -> _AttrDict:
        """Measure single object 3D bounding box/extent OR distance vector between two targets."""
        if other is not None:
            r1 = self.locate_3d(target, cam=cam, cams=cams)
            r2 = self.locate_3d(other, cam=cam, cams=cams)
            if not (r1.get("ok") and r2.get("ok")):
                return _AttrDict({"ok": False, "steps": 0, "reason": "target_not_resolved", "a": r1, "b": r2})
            p1 = np.asarray(r1["xyz"], dtype=np.float64)
            p2 = np.asarray(r2["xyz"], dtype=np.float64)
            diff = p2 - p1
            return _AttrDict(
                {
                    "ok": True,
                    "p1": [round(float(v), 5) for v in p1],
                    "p2": [round(float(v), 5) for v in p2],
                    "delta_xyz": [round(float(v), 5) for v in diff],
                    "dist_m": round(float(np.linalg.norm(diff)), 5),
                    "xy_dist_m": round(float(math.hypot(diff[0], diff[1])), 5),
                    "yaw_rad": round(math.atan2(float(diff[1]), float(diff[0])), 4),
                    "steps": 0,
                }
            )
        return self.locate_3d(target, cam=cam, cams=cams)

    def triangulate(
        self,
        uv1: Sequence[float] | dict[str, Any],
        uv2: Sequence[float] | None = None,
        *,
        cam1: str = "head",
        cam2: str = "left_wrist",
        tolerance_m: float | None = None,
    ) -> _AttrDict:
        """Triangulate a common landmark from two or more camera pixels.

        Reprojection residuals are in native pixels. Supply tolerance_m to
        reject ray gaps or disagreements between well-separated camera
        pairs exceeding the available geometric clearance. Consistency does
        not guarantee absolute accuracy or matching landmark identity.
        """
        snap, cam_models = self._snap_and_cams()
        cameras = self._all_cams(snap, cam_models)
        if tolerance_m is not None and (not np.isfinite(tolerance_m) or tolerance_m <= 0):
            return _AttrDict(ok=False, steps=0, reason="invalid_tolerance")
        if not isinstance(uv1, dict) and uv2 is None:
            return _AttrDict(ok=False, steps=0, reason="need uv2")
        pixels = uv1.items() if isinstance(uv1, dict) else [(cam1, uv1), (cam2, uv2)]
        points = {canon_cam_name(k): uv for k, uv in pixels}
        missing = sorted(points.keys() - cameras.keys())
        if missing:
            return _AttrDict(ok=False, steps=0, reason=f"uncalibrated_cam {missing}")
        return _checked_intersection([(k, cameras[k], uv) for k, uv in points.items()], tolerance_m)

    def wrist_stereo_3d(
        self,
        arm: str,
        pixels: Any = None,
        *,
        shift_xy_m: tuple[float, float] = (0.04, 0.0),
        return_back: bool = True,
        cam: str | None = None,
        cams: Any = None,
    ) -> Any:
        """Use calibrated wrist depth when available; otherwise shift the wrist.

        Without depth, default return_back=True costs two movements. Only
        use a free wrist. A failed return invalidates the observation plan.
        """
        if self.runtime is None or self.act_engine is None:
            raise RuntimeError("wrist_stereo_3d requires bound runtime & CADActionEngine")
        arm_str = str(arm).strip().lower() if isinstance(arm, str) else ""
        if pixels is None and arm_str not in ("left", "right", "left_wrist", "right_wrist"):
            cam_hint = cam or (cams[0] if isinstance(cams, (list, tuple)) and cams else (cams if isinstance(cams, str) else "auto"))
            return self.locate_3d(arm, cam=str(cam_hint))
        if arm_str in ("left_wrist", "right_wrist"):
            arm_eff = arm_str.removesuffix("_wrist")
        elif arm_str in ("left", "right"):
            arm_eff = arm_str
        else:
            cam_seq = [cam] if isinstance(cam, str) else (list(cams) if isinstance(cams, (list, tuple)) else [cams])
            arm_eff = next((c.removesuffix("_wrist") for c in cam_seq if isinstance(c, str) and c.endswith("_wrist")), "left")
        arm = arm_eff
        if pixels is None:
            return []
        snap0, cams0 = self._snap_and_cams()
        all0 = self._all_cams(snap0, cams0)
        cam_c = f"{arm}_wrist"
        if cam_c not in snap0.images or cam_c not in all0:
            return _AttrDict({"ok": False, "reason": "wrist_cam_missing", "steps": 0, "dispatches": 0})

        single = isinstance(pixels, (tuple, list, np.ndarray)) and len(pixels) == 2 and isinstance(pixels[0], (int, float, np.integer, np.floating))
        pts_uv = [pixels] if single else list(pixels)
        if not pts_uv:
            return []

        # 0-dispatch shortcut when calibrated wrist depth is available
        dm0 = snap0.depth(cam_c)
        if cam_c in cams0 and dm0 is not None:
            cm0 = cams0[cam_c]
            out_d = []
            for u, v in pts_uv:
                pts_p = cm0.unproject_pixels([float(u)], [float(v)], dm0)
                if pts_p.shape[0] > 0:
                    out_d.append(_AttrDict({"ok": True, "xyz": [round(float(x), 5) for x in pts_p[0]], "source": f"rgbd_{cam_c}", "steps": 0, "dispatches": 0}))
                else:
                    out_d.append(_AttrDict({"ok": False, "reason": "invalid_depth", "steps": 0, "dispatches": 0}))
            return out_d[0] if single else out_d

        # Stereo baseline shift via 1 bounded cartesian chunk
        img0 = snap0.images[cam_c].copy()
        q0 = self.act_engine._latched_q(arm, snap0)
        T0 = self.robot.fk(arm, q0)
        T1 = T0.copy()
        T1[0, 3] += float(shift_xy_m[0])
        T1[1, 3] += float(shift_xy_m[1])
        rep = self.act_engine.move_to(arm, T1, frame="flange", capture_views=False, linear=True, gentle=False, raise_on_fault=False)
        if not rep.ok and rep.dispatches == 0:
            T1_alt = T0.copy()
            T1_alt[0, 3] -= float(shift_xy_m[0])
            T1_alt[1, 3] -= float(shift_xy_m[1])
            rep = self.act_engine.move_to(arm, T1_alt, frame="flange", capture_views=False, linear=True, gentle=False, raise_on_fault=False)
        steps_tot = int(rep.steps)
        dispatches = int(rep.dispatches)

        def failed(reason):
            err = _AttrDict(ok=False, reason=reason, steps=steps_tot, dispatches=dispatches)
            return err if single else [err for _ in pts_uv]

        if not rep.ok or not rep.settled:
            return failed(f"shift_failed:{rep.reason or rep.advisory or 'unsettled'}")
        snap1 = self.runtime.latest_snapshot()
        img1 = snap1.image(cam_c)
        if img1 is not None:
            img1 = img1.copy()
        cm1 = self.robot.all_cameras_for(snap1).get(cam_c)
        # Both views are captured. Return before matching, so a missing
        # frame or perception service error cannot strand a shifted wrist.
        if return_back:
            rep_b = self.act_engine.move_to(arm, T0, frame="flange", capture_views=False, linear=True,
                                             gentle=False, raise_on_fault=False)
            steps_tot += int(rep_b.steps)
            dispatches += int(rep_b.dispatches)
            if not rep_b.ok or not rep_b.settled:
                return failed(f"return_failed:{rep_b.reason or rep_b.advisory or 'unsettled'}")
        if cm1 is None or img1 is None:
            return failed('second_frame_missing')
        q_dict = {f"p{i}": [float(p[0]), float(p[1])] for i, p in enumerate(pts_uv)}
        roma_q = self.romav2.match_pair(img0, img1, q_dict).get("queries") or {}

        results = []
        for i, p in enumerate(pts_uv):
            uv0 = (float(p[0]), float(p[1]))
            uv1 = (roma_q.get(f"p{i}") or {}).get("uv")
            if uv1 is None:
                results.append(_AttrDict({"ok": False, "reason": "roma_no_match", "steps": steps_tot, "dispatches": dispatches}))
                continue
            matched = (float(uv1[0]), float(uv1[1]))
            result = _checked_intersection([("before", all0[cam_c], uv0), ("after", cm1, matched)])
            result.update(source="wrist_stereo_roma", matched_uv=[round(v, 1) for v in matched], steps=steps_tot, dispatches=dispatches)
            results.append(result)
        return results[0] if single else results

    def calibrate_held_tip(
        self,
        arm: str,
        head_uv: tuple[float, float] | Sequence[float] | None = None,
        obs_uv: tuple[float, float] | Sequence[float] | None = None,
        observer_cam: str | None = None,
        *,
        head_tip_uv: tuple[float, float] | Sequence[float] | None = None,
        obs_tip_uv: tuple[float, float] | Sequence[float] | None = None,
        observer_arm: str | None = None,
        xyz: Any = None,
        cam1: str = "head",
        cam: str | None = None,
        force: bool = False,
        **kwargs: Any,
    ) -> _AttrDict:
        """Ground a held object's distal tip into flange-local coordinates in 0 dispatches (auto-detects from depth when omitted)."""
        _ = observer_arm, kwargs
        snap, cam_models = self._snap_and_cams()
        q_arm = self.robot.clamp_q(arm, snap.arms[arm].joints)
        T_fl = self.robot.fk(arm, q_arm)
        uv_q = head_tip_uv if head_tip_uv is not None else head_uv
        cam_eff = canon_cam_name(cam or cam1)

        p_tip_w: np.ndarray | None = None
        src = ""
        all_cams = self._all_cams(snap, cam_models)
        if xyz is not None:
            p_tip_w = np.asarray(xyz, dtype=np.float64).reshape(3)
            src = "xyz"
        elif obs_uv is not None or obs_tip_uv is not None:
            oc = canon_cam_name(observer_cam or ("left_wrist" if arm == "right" else "right_wrist"))
            ouv = obs_tip_uv if obs_tip_uv is not None else obs_uv
            if uv_q is not None and oc in all_cams and cam_eff in all_cams:
                tr = self.triangulate(uv_q, ouv, cam1=cam_eff, cam2=oc)
                if tr.get("ok"):
                    p_tip_w = np.asarray(tr["xyz"], dtype=np.float64)
                    src = f"triangulate_{oc}"
        if p_tip_w is None and uv_q is not None:
            loc = self.locate_3d(uv_q, cam=cam_eff, foreground_bias=True)
            if loc.get("ok"):
                p_tip_w = np.asarray(loc["xyz"], dtype=np.float64)
                src = "depth_head"
        if p_tip_w is None and uv_q is None:
            # Zero-arg auto calibration: find farthest non-robot 3D depth cluster within 0.05..0.32m of flange
            tz_lim = float(self.robot.table_z) + 0.008
            depth_cams = self._depth_cams(snap, cam_models)
            cand_cams = []
            for ck in (cam_eff if cam is not None else "", f"{arm}_wrist", "head", "left_wrist", "right_wrist"):
                ck_c = canon_cam_name(ck) if ck else ""
                if ck_c and ck_c not in cand_cams and ck_c in depth_cams and snap.depth(ck_c) is not None:
                    cand_cams.append(ck_c)
            p_fl = T_fl[:3, 3]
            for ca in cand_cams:
                cm_a = depth_cams[ca]
                dm_a = snap.depth(ca)
                assert dm_a is not None
                dm_rs = (
                    cv2.resize(dm_a.astype(np.float32), (cm_a.width, cm_a.height), interpolation=cv2.INTER_NEAREST)
                    if dm_a.shape[:2] != (cm_a.height, cm_a.width)
                    else dm_a
                )
                r_mask = self.robot.render_robot_mask(
                    cm_a,
                    snap,
                    exclude_wrist_arm=(arm if ca == f"{arm}_wrist" else None),
                )
                r_mask = cv2.dilate(r_mask.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
                valid_m = np.isfinite(dm_rs) & (dm_rs >= MIN_DEPTH_M) & (dm_rs <= MAX_DEPTH_M) & (~r_mask)
                st_2d = 2 if (cm_a.width * cm_a.height) <= 80000 else 4
                ys_a, xs_a = np.nonzero(valid_m[::st_2d, ::st_2d])
                if xs_a.size < 18:
                    ys_a, xs_a = np.nonzero(valid_m)
                    st_2d = 1
                if xs_a.size < 18:
                    continue
                pts_a = cm_a.unproject_pixels(
                    (xs_a * st_2d).astype(np.float64),
                    (ys_a * st_2d).astype(np.float64),
                    dm_rs,
                )
                dists = np.linalg.norm(pts_a - p_fl[None, :], axis=1)
                keep_a = (pts_a[:, 2] > tz_lim) & (dists >= 0.05) & (dists <= 0.32)
                if int(np.count_nonzero(keep_a)) < 18:
                    continue
                pts_tool = pts_a[keep_a]
                d_tool = dists[keep_a]
                thr_d = float(np.percentile(d_tool, 94.0))
                distal_pts = pts_tool[d_tool >= thr_d]
                if distal_pts.shape[0] >= 3:
                    proposal = np.median(distal_pts, axis=0)
                    # Two disconnected foreground clusters can put the median in
                    # thin air. The working wrist also sees its own unmasked jaws.
                    nearest = np.min(np.linalg.norm(distal_pts - proposal, axis=1))
                    pixel_m = np.linalg.norm(proposal - cm_a.position) / min(cm_a.fx, cm_a.fy)
                    if nearest > max(0.004, 2.5 * st_2d * pixel_m):
                        continue
                    if ca == f"{arm}_wrist" and np.linalg.norm(proposal - p_fl) < self.robot.tip_reach:
                        continue
                    previous = getattr(self.act_engine, '_held_tip_local', {}).get(arm)
                    if previous is not None:
                        shift = np.linalg.norm(T_fl[:3, :3].T @ (proposal - p_fl) - previous)
                        if shift > max(0.01, 0.18 * np.linalg.norm(previous)):
                            continue  # require an explicit measurement to change tool length substantially
                    p_tip_w = proposal
                    src = f"auto_depth_distal_{ca}"
                    break
        if p_tip_w is None:
            return _AttrDict({"ok": False, "arm": arm, "steps": 0, "reason": "could_not_resolve_tip"})

        local_off = T_fl[:3, :3].T @ (p_tip_w - T_fl[:3, 3])
        off_norm = float(np.linalg.norm(local_off))
        if off_norm > 0.45:
            return _AttrDict(
                {
                    "ok": False,
                    "arm": arm,
                    "tip_xyz": [round(float(v), 5) for v in p_tip_w],
                    "local_offset_xyz": [round(float(v), 5) for v in local_off],
                    "source": src,
                    "steps": 0,
                    "reason": (
                        f"tip_offset_out_of_bounds ({off_norm:.3f}m > 0.45m; "
                        "likely background depth - pass obs_uv or xyz)"
                    ),
                }
            )
        act_eng = self.act_engine
        if act_eng is not None and hasattr(act_eng, "_held_tip_local"):
            prev_off = act_eng._held_tip_local.get(arm)
            if (
                src == "depth_head"
                and prev_off is not None
                and not force
                and float(np.linalg.norm(local_off - np.asarray(prev_off, dtype=np.float64))) > 0.15
            ):
                return _AttrDict(
                    {
                        "ok": False,
                        "arm": arm,
                        "tip_xyz": [round(float(v), 5) for v in p_tip_w],
                        "local_offset_xyz": [round(float(v), 5) for v in local_off],
                        "source": src,
                        "steps": 0,
                        "reason": "tip_offset_jump_rejected",
                    }
                )
            act_eng._held_tip_local[arm] = local_off.copy()
        return _AttrDict(
            {
                "ok": True,
                "arm": arm,
                "tip_xyz": [round(float(v), 5) for v in p_tip_w],
                "local_offset_xyz": [round(float(v), 5) for v in local_off],
                "source": src,
                "steps": 0,
            }
        )

    def align_held_to_target(
        self,
        arm: str,
        target_xyz: Sequence[float],
        *,
        axis_world: Sequence[float] | None = None,
        cam: str = "auto",
    ) -> _AttrDict:
        """Compare calibrated `held` frame (fallback `tip`) to `target_xyz` in 0 dispatches."""
        if arm not in ARMS:
            return _AttrDict({"ok": False, "steps": 0, "reason": f"unknown_arm:{arm!r}"})
        try:
            tgt = np.asarray(target_xyz, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            return _AttrDict({"ok": False, "arm": arm, "steps": 0, "reason": "invalid_target_xyz"})
        if tgt.size != 3 or not np.all(np.isfinite(tgt)):
            return _AttrDict({"ok": False, "arm": arm, "steps": 0, "reason": "invalid_target_xyz"})

        u_axis: np.ndarray | None = None
        if axis_world is not None:
            try:
                ax = np.asarray(axis_world, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError):
                return _AttrDict({"ok": False, "arm": arm, "steps": 0, "reason": "invalid_axis_world"})
            if ax.size != 3 or not np.all(np.isfinite(ax)) or float(np.linalg.norm(ax)) < 1e-8:
                return _AttrDict({"ok": False, "arm": arm, "steps": 0, "reason": "invalid_axis_world"})
            u_axis = ax / float(np.linalg.norm(ax))

        snap, _ = self._snap_and_cams()
        q_arm = self.robot.clamp_q(arm, snap.arms[arm].joints)
        T_fl = self.robot.fk(arm, q_arm)
        held_tips = getattr(self.act_engine, "_held_tip_local", {}) if self.act_engine is not None else {}
        u_fwd_loc = np.asarray(self.robot.u_fwd, dtype=np.float64)
        grasp_off = np.asarray(self.robot.grasp_offset_xyz, dtype=np.float64)

        if arm in held_tips:
            local_off = np.asarray(held_tips[arm], dtype=np.float64).reshape(3)
            p_frame = T_fl[:3, 3] + T_fl[:3, :3] @ local_off
            frame_used = "held"
            tool_vec = local_off - grasp_off
            if float(np.linalg.norm(tool_vec)) > 0.015:
                u_tool_w = T_fl[:3, :3] @ (tool_vec / float(np.linalg.norm(tool_vec)))
            else:
                u_tool_w = T_fl[:3, :3] @ u_fwd_loc
        else:
            T_tip = self.robot.fk(arm, q_arm, offset_local=self.robot.tip_offset_xyz)
            p_frame = T_tip[:3, 3]
            frame_used = "tip"
            u_tool_w = T_tip[:3, :3] @ u_fwd_loc

        u_tool_w = u_tool_w / max(float(np.linalg.norm(u_tool_w)), 1e-9)
        diff = tgt - p_frame
        u_ref = u_axis if u_axis is not None else u_tool_w
        signed_along = float(np.dot(diff, u_ref))
        lat_vec = diff - signed_along * u_ref
        axial_tilt_deg: float | None = None
        if u_axis is not None:
            cos_ang = float(np.clip(abs(float(np.dot(u_tool_w, u_axis))), 0.0, 1.0))
            axial_tilt_deg = round(float(np.degrees(math.acos(cos_ang))), 2)

        return _AttrDict(
            {
                "ok": True,
                "arm": arm,
                "frame_used": frame_used,
                "cam": str(cam),
                "held_xyz": [round(float(v), 5) for v in p_frame],
                "target_xyz": [round(float(v), 5) for v in tgt],
                "tool_axis_world": [round(float(v), 4) for v in u_tool_w],
                "offset_mm": [round(float(v) * 1000.0, 2) for v in diff],
                "dist_mm": round(float(np.linalg.norm(diff)) * 1000.0, 2),
                "lateral_err_mm": round(float(np.linalg.norm(lat_vec)) * 1000.0, 2),
                "standoff_mm": round(signed_along * 1000.0, 2),
                "axial_tilt_deg": axial_tilt_deg,
                "steps": 0,
            }
        )

    def zoom(
        self,
        cam: str = "head",
        uv_or_box: Any = None,
        scale: float = 2.0,
        size_px: tuple[int, int] | int | None = None,
        queue_view: bool = True,
        draw_hands: bool = True,
    ) -> _AttrDict:
        """Zoom a live camera crop without moving. Convert displayed [u,v] with result.native_uv([u,v]).

        scale requests the crop size for a center point. For a box its edges
        define the crop; actual resize factors are scale_xy. The full panel
        includes header_px above the image. Measure angles in native pixels.
        """
        snap, cams = self._snap_and_cams()
        if not isinstance(cam, str):
            return _AttrDict({"ok": False, "cam": str(cam), "steps": 0, "reason": f"invalid_cam_type ({type(cam).__name__})"})
        cam_c = canon_cam_name(cam)
        rgb = snap.image(cam_c)
        dm = snap.depth(cam_c)
        if rgb is None and dm is None:
            return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": "camera_unavailable"})
        if rgb is not None:
            rgb = np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
            h, w = int(rgb.shape[0]), int(rgb.shape[1])
        else:
            dm_shape = np.asarray(dm).shape
            h, w = (int(dm_shape[0]), int(dm_shape[1])) if len(dm_shape) >= 2 else (0, 0)
        if h <= 0 or w <= 0:
            return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": "empty_image"})
        sc = max(ZOOM_MIN_SCALE, min(ZOOM_MAX_SCALE, float(scale)))

        focus_uv: tuple[float, float] | None = None
        if uv_or_box is None:
            cx, cy = 0.5 * float(w), 0.5 * float(h)
            hw = max(float(ZOOM_MIN_CROP_PX), 0.5 * float(w) / sc)
            hh = max(float(ZOOM_MIN_CROP_PX), 0.5 * float(h) / sc)
            x0, y0, x1, y1 = int(round(cx - hw)), int(round(cy - hh)), int(round(cx + hw)), int(round(cy + hh))
        else:
            try:
                arr = np.asarray(uv_or_box, dtype=np.float64).reshape(-1)
            except (TypeError, ValueError):
                return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": f"invalid_uv_or_box ({uv_or_box!r})"})
            if arr.size == 2 and np.all(np.isfinite(arr)):
                cx, cy = float(arr[0]), float(arr[1])
                focus_uv = (cx, cy)
                hw = max(float(ZOOM_MIN_CROP_PX), 0.5 * float(w) / sc)
                hh = max(float(ZOOM_MIN_CROP_PX), 0.5 * float(h) / sc)
                x0, y0, x1, y1 = int(round(cx - hw)), int(round(cy - hh)), int(round(cx + hw)), int(round(cy + hh))
            elif arr.size == 4 and np.all(np.isfinite(arr)):
                x0, y0, x1, y1 = sorted((int(arr[0]), int(arr[2])))[0], sorted((int(arr[1]), int(arr[3])))[0], sorted((int(arr[0]), int(arr[2])))[1], sorted((int(arr[1]), int(arr[3])))[1]
            else:
                return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": f"invalid_uv_or_box ({uv_or_box!r})"})

        min_cw = min(w, ZOOM_MIN_CROP_PX)
        min_ch = min(h, ZOOM_MIN_CROP_PX)
        x0 = max(0, min(w - min_cw, x0))
        y0 = max(0, min(h - min_ch, y0))
        x1 = max(x0 + min_cw, min(w, x1))
        y1 = max(y0 + min_ch, min(h, y1))

        used_depth_relief = False
        crop: np.ndarray | None = None
        if (rgb is None or _is_blank_rgb(rgb)) and dm is not None:
            dm_arr = np.asarray(dm, dtype=np.float32)
            if dm_arr.ndim >= 2:
                if dm_arr.shape[:2] != (h, w):
                    dm_arr = cv2.resize(dm_arr, (w, h), interpolation=cv2.INTER_NEAREST)
                relief_crop = render_depth_relief_rgb(dm_arr[y0:y1, x0:x1])
                if relief_crop is not None:
                    crop = relief_crop
                    used_depth_relief = True
        if crop is None:
            if rgb is None:
                return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": "camera_unavailable"})
            crop = rgb[y0:y1, x0:x1]
        if crop.size == 0:
            return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": "empty_crop"})
        if size_px is None:
            out_w, out_h = ZOOM_DEFAULT_W_PX, ZOOM_DEFAULT_H_PX
        elif isinstance(size_px, (int, float, np.integer, np.floating)):
            out_w = out_h = max(ZOOM_MIN_CROP_PX, int(size_px))
        else:
            out_w, out_h = max(ZOOM_MIN_CROP_PX, int(size_px[0])), max(ZOOM_MIN_CROP_PX, int(size_px[1]))
        interp = cv2.INTER_CUBIC if (out_w > crop.shape[1] or out_h > crop.shape[0]) else cv2.INTER_AREA
        resized = cv2.resize(crop, (out_w, out_h), interpolation=interp)

        sx, sy = out_w / (x1 - x0), out_h / (y1 - y0)
        if focus_uv is not None:
            px = round((focus_uv[0] - x0 + .5) * sx - .5)
            py = round((focus_uv[1] - y0 + .5) * sy - .5)
            if 0 <= px < out_w and 0 <= py < out_h:
                cv2.circle(resized, (px, py), ZOOM_RETICLE_PX, (0, 245, 255), 2, cv2.LINE_AA)

        if draw_hands and getattr(self.robot.cfg_spec, "is_dex_hand", False):
            cm_z = cams.get(cam_c)
            if cm_z is not None:
                z_arms = (
                    ("left",)
                    if cam_c == "left_wrist"
                    else (("right",) if cam_c == "right_wrist" else ("left", "right"))
                )
                draw_dex_hand_overlay(
                    resized,
                    cm_z,
                    self.robot,
                    snap,
                    arms=z_arms,
                    crop_box=(x0, y0, x1, y1),
                    raw_wh=(w, h),
                    draw_tip_labels=True,
                    draw_legend=True,
                    line_thickness=2,
                )

        hdr_tag = " [DEPTH]" if used_depth_relief else ""
        hdr = np.full((ZOOM_HDR_H_PX, out_w, 3), ZOOM_HDR_BG, dtype=np.uint8)
        label = (f"{cam_c}{hdr_tag} [{x0}:{x1}, {y0}:{y1}]  xy scale {sx:.2f},{sy:.2f}  "
                 f"header {ZOOM_HDR_H_PX}px  .native_uv([u,v])")
        cv2.putText(
            hdr,
            label,
            (6, ZOOM_HDR_H_PX - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            ZOOM_FONT_SCALE,
            (238, 242, 246),
            1,
            cv2.LINE_AA,
        )
        panel = np.vstack([hdr, resized])
        out_path: str | None = None
        if self.runtime is not None and getattr(self.runtime, "rec", None) is not None:
            p = Path(self.runtime.rec.obs_dir) / f"zoom_{cam_c}.jpg"
            self.runtime.rec.save_image(panel, p.name, quality=ZOOM_JPEG_QUALITY)
            out_path = str(p)
        if queue_view and self.runtime is not None and hasattr(self.runtime, "queue_image"):
            self.runtime.queue_image(panel, f"zoom_{cam_c}", caption=label)

        return _ZoomResult(
            {
                "ok": True,
                "cam": cam_c,
                "box": [x0, y0, x1, y1],
                "scale": round(sc, 2),
                "scale_xy": [sx, sy],
                "header_px": ZOOM_HDR_H_PX,
                "width": out_w,
                "height": out_h,
                "depth_relief": used_depth_relief,
                "path": out_path,
                "steps": 0,
            }
        )

    def active_observe(
        self,
        target: Any = "working_grasp",
        *,
        observer_arm: str | None = None,
        working_arm: str | None = None,
        view: str = "auto",
        dist_m: float | None = None,
        height_m: float | None = None,
        zoom: float = 2.0,
        queue_view: bool = True,
    ) -> _AttrDict:
        """Aim the free wrist at a target. Inspect `status` for LOCKED, OCCLUDED or fallbacks."""
        snap, cam_models = self._snap_and_cams()
        all_cams = self._all_cams(snap, cam_models)

        act_eng = self.act_engine
        held_tips = getattr(act_eng, "_held_tip_local", {}) if act_eng is not None else {}

        def _is_holding(arm_name: str) -> bool:
            if arm_name in held_tips:
                return True
            if not self.robot.cfg_spec.is_dex_hand:
                return float(snap.arms[arm_name].grip) < 0.85
            return False

        p_tgt: np.ndarray | None = None
        tgt_label: str | None = None
        wa_inferred: str | None = working_arm if working_arm in ARMS else None

        is_working_alias = (target is None) or (
            isinstance(target, str) and target.strip().lower() in ("working_tip", "working_grasp", "held", "tip")
        )
        if is_working_alias:
            alias_s = str(target or "working_grasp").strip().lower()
            if wa_inferred is None:
                if observer_arm in ARMS:
                    wa_inferred = "right" if observer_arm == "left" else "left"
                else:
                    h_l, h_r = _is_holding("left"), _is_holding("right")
                    if h_l and not h_r:
                        wa_inferred = "left"
                    elif h_r and not h_l:
                        wa_inferred = "right"
                    else:
                        ws_ctr = np.array([0.55, 0.0, float(self.robot.table_z)], dtype=np.float64)
                        dl = float(np.linalg.norm(snap.arms["left"].grasp[:3, 3] - ws_ctr))
                        dr = float(np.linalg.norm(snap.arms["right"].grasp[:3, 3] - ws_ctr))
                        wa_inferred = "left" if dl <= dr else "right"
            if wa_inferred in held_tips:
                T_fl_w = self.robot.fk(wa_inferred, snap.arms[wa_inferred].joints)
                p_tgt = T_fl_w[:3, 3] + T_fl_w[:3, :3] @ np.asarray(held_tips[wa_inferred], dtype=np.float64).reshape(3)
            elif "tip" in alias_s:
                p_tgt = np.asarray(snap.arms[wa_inferred].tip[:3, 3], dtype=np.float64)
            else:
                p_tgt = np.asarray(snap.arms[wa_inferred].grasp[:3, 3], dtype=np.float64)
        else:
            arr_t = None
            if not (isinstance(target, str) or (isinstance(target, np.ndarray) and target.dtype == bool)):
                try:
                    cand_arr = np.asarray(target, dtype=np.float64).reshape(-1)
                    if cand_arr.size == 3 and np.all(np.isfinite(cand_arr)):
                        arr_t = cand_arr
                except (TypeError, ValueError):
                    arr_t = None
            if arr_t is not None:
                p_tgt = arr_t
            else:
                if isinstance(target, str):
                    tgt_label = target.strip()
                loc = self.locate_3d(target, cam="auto")
                if not loc.get("ok") or loc.get("xyz") is None:
                    loc = self.locate_3d(target, cam="head")
                if not loc.get("ok") or loc.get("xyz") is None:
                    return _AttrDict({"ok": False, "status": "UNCERTAIN", "steps": 0, "reason": "target_not_resolved"})
                p_tgt = np.asarray(loc["xyz"], dtype=np.float64)

        assert p_tgt is not None
        if observer_arm in ARMS:
            oa = str(observer_arm)
        elif wa_inferred in ARMS:
            oa = "right" if wa_inferred == "left" else "left"
        else:
            h_l, h_r = _is_holding("left"), _is_holding("right")
            if h_l and not h_r:
                oa = "right"
            elif h_r and not h_l:
                oa = "left"
            else:
                dl = float(np.linalg.norm(snap.arms["left"].grasp[:3, 3] - p_tgt))
                dr = float(np.linalg.norm(snap.arms["right"].grasp[:3, 3] - p_tgt))
                oa = "left" if dl >= dr else "right"

        wa_other = "right" if oa == "left" else "left"
        oc = f"{oa}_wrist"

        def _framed(cam: CameraModel, uv: tuple[float, float] | None) -> bool:
            return (uv is not None and 0.12 * cam.width <= uv[0] <= 0.88 * cam.width
                    and 0.12 * cam.height <= uv[1] <= 0.88 * cam.height)

        def _head_fallback(reason: str, steps_done: int = 0) -> _AttrDict:
            current, cams = (snap, all_cams)
            if steps_done:
                current, models = self._snap_and_cams()
                cams = self._all_cams(current, models)
            h_uv = cams["head"].pixel(p_tgt, in_frame=True) if "head" in cams else None
            zres = self.zoom(cam="head", uv_or_box=h_uv, scale=zoom, queue_view=queue_view) if "head" in current.images else {}
            return _AttrDict(
                {
                    "ok": True,
                    "status": "HEAD_FALLBACK",
                    "observer_arm": oa,
                    "cam": "head",
                    "view": str(view),
                    "xyz": [round(float(v), 5) for v in p_tgt],
                    "target_uv": [round(float(v), 1) for v in h_uv] if h_uv is not None else None,
                    "zoom_path": zres.get("path"),
                    "steps": int(steps_done),
                    "reason": reason,
                }
            )

        if oc not in all_cams:
            return _head_fallback(f"{oc} has no FK/calibrated camera model")
        if act_eng is None:
            return _head_fallback("action_engine_unbound")

        q_oa0 = act_eng._latched_q(oa, snap) if hasattr(act_eng, "_latched_q") else self.robot.clamp_q(oa, snap.arms[oa].joints)
        q_other = (
            act_eng._stationary_q(wa_other, snap)
            if hasattr(act_eng, "_stationary_q")
            else self.robot.clamp_q(wa_other, snap.arms[wa_other].joints)
        )
        # Estimate the camera mount from synchronized feedback. A latched
        # command is useful as an IK seed, but can lag the measured extrinsics.
        T_base_flange = self.robot.fk(oa, snap.arms[oa].joints, offset_local=None)
        T_flange_opt = np.linalg.inv(T_base_flange) @ all_cams[oc].T_base_opt
        T_opt_flange = np.linalg.inv(T_flange_opt)
        p_other_grasp = np.asarray(snap.arms[wa_other].grasp[:3, 3], dtype=np.float64)

        g_oa = float(snap.arms[oa].grip)
        g_other = float(snap.arms[wa_other].grip)
        qh_l = act_eng._latched_eff("left", snap) if hasattr(act_eng, "_latched_eff") else snap.arms["left"].raw_effector
        qh_r = act_eng._latched_eff("right", snap) if hasattr(act_eng, "_latched_eff") else snap.arms["right"].raw_effector
        ws = self.workspace_field
        pad_l = ws.get_held_extent("left")[1] if ws is not None else 0.0
        pad_r = ws.get_held_extent("right")[1] if ws is not None else 0.0

        sy = 1.0 if oa == "left" else -1.0
        tz = float(self.robot.table_z)
        view_l = str(view or "auto").strip().lower()
        rolls = (
            0.0,
            math.radians(30.0),
            math.radians(-30.0),
            math.radians(60.0),
            math.radians(-60.0),
            math.radians(90.0),
            math.radians(-90.0),
            math.radians(120.0),
            math.radians(-120.0),
            math.pi,
        )

        cm_obs_base = all_cams[oc]

        def _pair_gap(q_oa_v: np.ndarray) -> float:
            return arm_obb_signed_gap(
                self.robot,
                q_oa_v if oa == "left" else q_other,
                g_oa if oa == "left" else g_other,
                q_oa_v if oa == "right" else q_other,
                g_oa if oa == "right" else g_other,
                include_fingers=bool(self.robot.cfg_spec.is_dex_hand),
                q_hand_left=qh_l,
                q_hand_right=qh_r,
                held_pad_l_m=pad_l,
                held_pad_r_m=pad_r,
            )

        scene_blocked_hits = 0

        def _search_view_vantage(v_mode: str, *, z_boost: bool = False) -> tuple[float, np.ndarray] | None:
            nonlocal scene_blocked_hits
            if v_mode == "level":
                d_v = 0.22 if dist_m is None else float(dist_m)
                dzs_v = [float(height_m)] if height_m is not None else [0.0, 0.03, 0.06, -0.02]
                dxs_v = [-0.08, -0.04, -0.14, 0.0]
                pairs_v = [(dx, dz) for dz in dzs_v for dx in dxs_v]
                z_fl = tz + 0.06
            elif v_mode == "side":
                d_v = 0.24 if dist_m is None else float(dist_m)
                dzs_v = [float(height_m)] if height_m is not None else [0.06, 0.10, 0.02, 0.15]
                dxs_v = [-0.08, -0.14, -0.02]
                pairs_v = [(dx, dz) for dz in dzs_v for dx in dxs_v]
                z_fl = tz + 0.07
            elif v_mode == "top":
                d_v = 0.25 if dist_m is None else float(dist_m)
                dzs_v = [float(height_m)] if height_m is not None else [0.20, 0.16, 0.24]
                dxs_v = [-0.08, -0.12, -0.04]
                pairs_v = [(dx, dz) for dz in dzs_v for dx in dxs_v]
                z_fl = tz + 0.14
            else:
                d_v = 0.24 if dist_m is None else float(dist_m)
                if height_m is not None:
                    hm_v = float(height_m)
                    pairs_v = [(-0.10, hm_v), (-0.08, hm_v), (-0.14, hm_v), (-0.04, hm_v)]
                else:
                    pairs_v = [(-0.10, 0.12), (-0.08, 0.06), (-0.12, 0.18), (-0.14, 0.10), (-0.06, 0.14)]
                z_fl = tz + 0.08
            if z_boost and ws is not None and ws.has_obstacles():
                ws_local_peak = ws.query_box_max_z(
                    float(p_tgt[0]) - 0.18, float(p_tgt[1]) - 0.18, float(p_tgt[0]) + 0.18, float(p_tgt[1]) + 0.18
                )
                z_fl = max(z_fl, float(ws_local_peak) + 0.08)

            best_v: tuple[float, np.ndarray] | None = None
            for pair_idx, (dx, dz) in enumerate(pairs_v):
                d_lat = math.sqrt(max(0.08 * 0.08, d_v * d_v - dx * dx - dz * dz))
                p_cam = np.array([float(p_tgt[0]) + dx, float(p_tgt[1]) + sy * d_lat, max(z_fl, float(p_tgt[2]) + dz)], dtype=np.float64)
                if float(np.linalg.norm(p_cam - p_other_grasp)) < 0.10:
                    continue
                z_opt = p_tgt - p_cam
                zn = float(np.linalg.norm(z_opt))
                if zn < 0.06:
                    continue
                z_opt /= zn
                w_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                if abs(float(np.dot(z_opt, w_up))) > 0.96:
                    w_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                x0 = np.cross(z_opt, w_up)
                xn = float(np.linalg.norm(x0))
                if xn < 1e-6:
                    continue
                x0 /= xn
                y0 = np.cross(z_opt, x0)
                y0 /= max(float(np.linalg.norm(y0)), 1e-9)

                for roll_r in rolls:
                    cr, sr = math.cos(roll_r), math.sin(roll_r)
                    xr = cr * x0 + sr * y0
                    yr = -sr * x0 + cr * y0
                    T_opt_des = np.eye(4, dtype=np.float64)
                    T_opt_des[:3, :3] = np.column_stack([xr, yr, z_opt])
                    T_opt_des[:3, 3] = p_cam
                    T_fl_des = T_opt_des @ T_opt_flange

                    q_sol, _, pe, re = self.robot.solve_ik(
                        oa, T_fl_des, q_oa0, offset_local=None, pos_tol_m=0.020, rot_tol_rad=0.20
                    )
                    if pe > 0.020 or re > 0.20:
                        continue
                    T_fl_actual = self.robot.fk(oa, q_sol, offset_local=None)
                    T_opt_actual = T_fl_actual @ T_flange_opt
                    to_tgt = p_tgt - T_opt_actual[:3, 3]
                    tn = float(np.linalg.norm(to_tgt))
                    if tn < 0.04 or float(np.dot(T_opt_actual[:3, 2], to_tgt / tn)) < 0.980:
                        continue
                    cm_cand = CameraModel(oc, {**cm_obs_base.cal, "optical_to_frame": T_opt_actual.tolist()})
                    uv_cand = cm_cand.pixel(p_tgt, in_frame=True)
                    if not _framed(cm_cand, uv_cand):
                        continue
                    gap = _pair_gap(q_sol)
                    if gap < 0.020:
                        continue
                    if any(_pair_gap((1.0 - frac) * q_oa0 + frac * q_sol) < 0.015 for frac in (0.25, 0.5, 0.75)):
                        continue
                    if ws is not None and ws.has_obstacles():
                        scene_ok = True
                        for frac_s in (0.33, 0.66, 1.0):
                            qk_s = (1.0 - frac_s) * q_oa0 + frac_s * q_sol
                            s_ok, _, _ = arm_scene_signed_gap(
                                self.robot,
                                qk_s,
                                oa,
                                ws,
                                margin_m=0.010,
                                include_fingers=bool(self.robot.cfg_spec.is_dex_hand),
                                q_hand=(qh_l if oa == "left" else qh_r),
                            )
                            if not s_ok:
                                scene_ok = False
                                break
                        if not scene_ok:
                            scene_blocked_hits += 1
                            continue
                    score = float(pair_idx) * 0.25 + 0.5 * abs(roll_r) + 0.15 * float(np.linalg.norm(q_sol - q_oa0)) + 10.0 * pe
                    if best_v is None or score < best_v[0]:
                        best_v = (score, T_fl_actual)
                    if pair_idx == 0 and abs(roll_r) <= math.radians(31.0):
                        break
                if best_v is not None and best_v[0] < 0.45:
                    break
            return best_v

        view_used = view_l
        best_cand = _search_view_vantage(view_l, z_boost=False)
        if best_cand is None and scene_blocked_hits > 0:
            for alt_v in ("oblique", "side", "top"):
                if alt_v == view_l:
                    continue
                cand_alt = _search_view_vantage(alt_v, z_boost=True)
                if cand_alt is not None:
                    best_cand = cand_alt
                    view_used = alt_v
                    break

        if best_cand is None:
            if scene_blocked_hits > 0:
                return _AttrDict(
                    {
                        "ok": False,
                        "status": "SCENE_BLOCKED",
                        "observer_arm": oa,
                        "cam": oc,
                        "view": view_l,
                        "steps": 0,
                        "reason": "observer_arm_scene_blocked",
                    }
                )
            return _head_fallback(f"no collision-free vantage for {oc} ({view_l})")

        _, T_best_flange = best_cand
        rep = act_eng.move_to(oa, T_best_flange, frame="flange", portal=True, capture_views=True, raise_on_fault=False)
        steps_used = int(getattr(rep, "steps", 0))
        if not getattr(rep, "ok", False):
            return _head_fallback(f"move_to({oa}) failed: {getattr(rep, 'reason', '')}", steps_done=steps_used)

        snap2, cam_models2 = self._snap_and_cams()
        all_cams2 = self._all_cams(snap2, cam_models2)
        depth_cams2 = self._depth_cams(snap2, cam_models2)

        xyz_out: list[float] = [round(float(v), 5) for v in p_tgt]
        if tgt_label and (oc in depth_cams2) and snap2.depth(oc) is not None:
            loc2 = self.locate_3d(tgt_label, cam=oc, cams=("head", oc))
            if loc2.get("ok") and loc2.get("xyz") is not None:
                xyz_out = list(loc2["xyz"])

        p_proj = np.asarray(xyz_out, dtype=np.float64)
        uv_w = all_cams2[oc].pixel(p_proj, in_frame=True) if oc in all_cams2 else None
        if uv_w is None or oc not in snap2.images:
            return _head_fallback(f"observer {oc} did not frame target after move_to", steps_done=steps_used)
        if not _framed(all_cams2[oc], uv_w):
            return _head_fallback(f"observer {oc} target near frame edge; try a wider view", steps_done=steps_used)
        zres = self.zoom(cam=oc, uv_or_box=uv_w, scale=zoom, queue_view=queue_view)
        result = _AttrDict(
            {
                "ok": True,
                "status": "LOCKED",
                "observer_arm": oa,
                "cam": oc,
                "view": view_used,
                "xyz": xyz_out,
                "target_uv": [round(float(v), 1) for v in uv_w] if uv_w is not None else None,
                "zoom_path": zres.get("path"),
                "steps": steps_used,
            }
        )
        # Count only definite foreground. Missing depth or the back of a
        # cavity must not be mistaken for an obstruction at its opening.
        cm = all_cams2[oc]
        depth = snap2.depth(oc)
        if depth is not None and depth.shape == (cm.height, cm.width):
            _, z = cm.project(p_proj)
            z_target = float(z[0])
            radius = int(np.clip(round(0.006 * cm.fx / z_target), 3, 16))
            u, v = (int(round(x)) for x in uv_w)
            yy, xx = np.ogrid[-radius:radius+1, -radius:radius+1]
            mask = (xx * xx + yy * yy) <= radius * radius
            samples = depth[v-radius:v+radius+1, u-radius:u+radius+1]
            if samples.shape == mask.shape:
                values = samples[mask]
                near = np.isfinite(values) & (values > 0.02) & (values < z_target - max(0.035, 0.14 * z_target))
                if np.mean(near) > 0.75:
                    result.update(
                        ok=False, status="OCCLUDED", foreground_fraction=round(float(np.mean(near)), 3),
                        reason="Depth shows a nearer surface covering the target; try another viewing angle.",
                    )
        return result

    def compare_views(
        self,
        cam: str = "head",
        box: Sequence[float] | None = None,
        *,
        threshold: int = 20,
        mode: str = "auto",
        queue_view: bool = True,
        reset_baseline: bool = False,
        strokes_3d: Any = None,
    ) -> _AttrDict:
        """Compare current RGB view against initial step-0 frame in ROI with robot masking and camera-drift guard (0 dispatches)."""
        snap, cams = self._snap_and_cams()
        cam_c = canon_cam_name(cam)
        if cam_c not in snap.images:
            return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": "current_view_unavailable"})
        img1 = np.ascontiguousarray(snap.images[cam_c][:, :, :3], dtype=np.uint8)
        cm = cams.get(cam_c)
        if reset_baseline:
            self._initial_images[cam_c] = img1.copy()
            if cm is not None:
                self._initial_cam_poses[cam_c] = cm.T_base_opt.copy()
            return _AttrDict({"ok": True, "cam": cam_c, "baseline_reset": True, "steps": 0})
        if cam_c not in self._initial_images:
            return _AttrDict({"ok": False, "cam": cam_c, "steps": 0, "reason": "initial_or_current_view_unavailable"})
        img0 = self._initial_images[cam_c]
        h, w = int(img1.shape[0]), int(img1.shape[1])
        if img0.shape[:2] != (h, w):
            img0 = cv2.resize(img0, (w, h), interpolation=cv2.INTER_AREA)

        if box is not None:
            b = np.asarray(box, dtype=np.float64).reshape(-1)
            if b.size != 4:
                raise ValueError(f"box must have 4 coordinates [x0,y0,x1,y1], got {box!r}")
            x0, x1 = sorted((int(round(b[0])), int(round(b[2]))))
            y0, y1 = sorted((int(round(b[1])), int(round(b[3]))))
            x0, y0 = max(0, min(w - 2, x0)), max(0, min(h - 2, y0))
            x1, y1 = max(x0 + 2, min(w, x1)), max(y0 + 2, min(h, y1))
        else:
            x0, y0, x1, y1 = 0, 0, w, h

        valid_roi = np.ones((y1 - y0, x1 - x0), dtype=bool)
        robot_occluded_frac = 0.0
        roi_occluded = False
        camera_moved = False
        dp_m = 0.0
        ang_rad = 0.0
        T_init = None
        if cm is not None:
            own_wrist_arm = "left" if cam_c == "left_wrist" else ("right" if cam_c == "right_wrist" else None)
            r_mask = (
                cv2.dilate(
                    self.robot.render_robot_mask(cm, snap, exclude_wrist_arm=own_wrist_arm).astype(np.uint8),
                    np.ones((9, 9), dtype=np.uint8),
                )
                > 0
            )
            if r_mask.shape != (h, w):
                r_mask = cv2.resize(r_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            rm_roi = r_mask[y0:y1, x0:x1]
            robot_occluded_frac = round(float(np.mean(rm_roi)), 4)
            roi_occluded = bool(robot_occluded_frac > 0.75 or int(np.count_nonzero(~rm_roi)) < 16)
            if int(np.count_nonzero(~rm_roi)) >= 16:
                valid_roi = ~rm_roi
            T_init = self._initial_cam_poses.get(cam_c)
            if T_init is not None:
                dp_m = float(np.linalg.norm(cm.T_base_opt[:3, 3] - T_init[:3, 3]))
                R_rel = T_init[:3, :3].T @ cm.T_base_opt[:3, :3]
                ang_rad = math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(R_rel)) - 1.0))))

        roi0 = img0[y0:y1, x0:x1]
        roi1 = img1[y0:y1, x0:x1]
        # Even a small camera deflection can be wider than a mark. Register
        # to the *current* pixels via live depth, never by aligning the marks:
        # a real tool offset must remain visible in the difference image.
        baseline_shift_px = 0.0
        if (cm is not None and T_init is not None and not roi_occluded
                and dp_m <= 0.004 and ang_rad <= math.radians(0.5)
                and (dp_m > 1e-6 or ang_rad > 1e-6)):
            depth_now = snap.depth(cam_c)
            if depth_now is not None:
                if depth_now.shape[:2] != (h, w):
                    depth_now = cv2.resize(depth_now, (w, h), interpolation=cv2.INTER_NEAREST)
                depth_roi = depth_now[y0:y1, x0:x1]
                vy, vx = np.nonzero(valid_roi & (depth_roi >= MIN_DEPTH_M) & (depth_roi <= MAX_DEPTH_M))
                if len(vx) >= max(16, 0.8 * np.count_nonzero(valid_roi)):
                    scale = np.array([cm.width / w, cm.height / h])
                    uv = np.column_stack([vx + x0, vy + y0])
                    pts = cm.unproject_pixels(*(uv * scale).T, depth_roi[vy, vx])
                    initial_cam = CameraModel(cam_c, {**cm.cal, "optical_to_frame": T_init})
                    src, z_src = initial_cam.project(pts)
                    src /= scale
                    good = (z_src > MIN_DEPTH_M) & ((src >= 0) & (src <= [w - 1, h - 1])).all(axis=1)
                    if good.sum() >= max(16, 0.8 * len(vx)):
                        vx, vy = vx[good], vy[good]
                        baseline_shift_px = float(np.median(np.linalg.norm(src[good] - uv[good], axis=1)))
                        sample = np.zeros((*valid_roi.shape, 2), dtype=np.float32)
                        sample[vy, vx] = src[good]
                        roi0 = cv2.remap(img0, sample, None, cv2.INTER_LINEAR)
                        valid_roi = np.zeros_like(valid_roi)
                        valid_roi[vy, vx] = True
        diff_rgb = np.max(np.abs(roi1.astype(np.int16) - roi0.astype(np.int16)), axis=2)
        changed = (diff_rgb >= int(threshold)) & valid_roi
        changed_frac = float(np.mean(changed[valid_roi]))

        g0 = cv2.cvtColor(roi0, cv2.COLOR_RGB2GRAY).astype(np.float64)
        g1 = cv2.cvtColor(roi1, cv2.COLOR_RGB2GRAY).astype(np.float64)
        darkened = ((g0 - g1) >= int(threshold)) & valid_roi
        lightened = ((g1 - g0) >= int(threshold)) & valid_roi
        med_bg = float(max(np.median(g0[valid_roi]), np.median(g1[valid_roi])))
        mad_bg = max(
            4.0,
            float(min(np.median(np.abs(g0[valid_roi] - med_bg)), np.median(np.abs(g1[valid_roi] - med_bg)))),
        )
        dark_thr = med_bg - max(10.0, 2.5 * mad_bg)
        dark0 = (g0 <= dark_thr) & valid_roi
        dark1 = (g1 <= dark_thr) & valid_roi
        dark0_frac = float(np.mean(dark0[valid_roi]))
        dark1_frac = float(np.mean(dark1[valid_roi]))
        dark_rem_frac = float(dark1_frac / max(dark0_frac, 1e-6)) if dark0_frac > 1e-4 else (1.0 if dark1_frac > 1e-4 else 0.0)
        dark_added_frac = float(np.mean((dark1 & (~dark0))[valid_roi]))

        med_lo = float(min(np.median(g0[valid_roi]), np.median(g1[valid_roi])))
        mad_lo = max(
            4.0,
            float(min(np.median(np.abs(g0[valid_roi] - med_lo)), np.median(np.abs(g1[valid_roi] - med_lo)))),
        )
        bright_thr = med_lo + max(10.0, 2.5 * mad_lo)
        bright0 = (g0 >= bright_thr) & valid_roi
        bright1 = (g1 >= bright_thr) & valid_roi
        bright0_frac = float(np.mean(bright0[valid_roi]))
        bright1_frac = float(np.mean(bright1[valid_roi]))
        bright_rem_frac = (
            float(bright1_frac / max(bright0_frac, 1e-6))
            if bright0_frac > 1e-4
            else (1.0 if bright1_frac > 1e-4 else 0.0)
        )

        req_mode = str(mode or "auto").strip().lower()
        use_bright = bool(
            req_mode == "bright"
            or (
                req_mode != "dark"
                and med_lo < 85.0
                and int(np.count_nonzero(bright0)) > int(np.count_nonzero(dark0))
                and (int(np.count_nonzero(bright0)) > 16 or int(np.count_nonzero(lightened)) > int(np.count_nonzero(darkened)))
            )
        )

        k3 = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        if use_bright:
            mark0, mark1, mark_chg = bright0, bright1, lightened
            has_mark0 = bool(np.any(mark0))
            is_erasing = has_mark0 and (
                (bright1_frac < bright0_frac * 0.92) or (int(np.count_nonzero(darkened)) > int(np.count_nonzero(lightened)))
            )
        else:
            mark0, mark1, mark_chg = dark0, dark1, darkened
            has_mark0 = bool(np.any(dark0))
            is_erasing = has_mark0 and (
                (dark1_frac < dark0_frac * 0.92) or (int(np.count_nonzero(lightened)) > int(np.count_nonzero(darkened)))
            )

        is_wbc = bool(self.robot.cfg_spec.chassis_dim > 0)
        if is_erasing and is_wbc:
            camera_moved = bool(dp_m > 0.015 or ang_rad > math.radians(1.5))
        else:
            camera_moved = bool(dp_m > 0.004 or ang_rad > math.radians(0.5))

        mark0_dil = (cv2.dilate(mark0.astype(np.uint8), k3) > 0) & valid_roi
        bg_mask = valid_roi & (~mark0_dil)
        bg_darkened_frac = float(np.mean(darkened[bg_mask])) if int(np.count_nonzero(bg_mask)) >= 32 else 0.0
        shadow_occluded = (not is_erasing) and (bg_darkened_frac > 0.18)

        guide_cov: float | None = None
        mark_precision: float | None = None
        shift_corrected_precision: float | None = None
        mark_offset_uv: list[float] | None = None
        mark_offset_3d_mm: list[float] | None = None
        min_reg_cov: float | None = None
        worst_uncovered_bbox: list[int] | None = None
        uncov = np.zeros_like(valid_roi)
        if (not camera_moved) and (not shadow_occluded) and (not roi_occluded):
            if has_mark0:
                if is_erasing:
                    guide_cov = float(np.mean((~mark1)[mark0]))
                    uncov = mark0 & mark1
                else:
                    guide_cov = float(np.mean(mark_chg[mark0]))
                    uncov = mark0 & (~mark_chg)
                    if np.any(mark_chg):
                        mark_precision = round(float(np.mean(mark0_dil[mark_chg])), 4)
                    if int(np.count_nonzero(mark_chg)) >= 12:
                        roi_h_m, roi_w_m = mark0.shape
                        dt_g = cv2.distanceTransform((~mark0).astype(np.uint8), cv2.DIST_L2, 3)
                        w_guide = np.exp(-0.5 * (dt_g / 1.5) ** 2)
                        ys_m, xs_m = np.nonzero(mark_chg)
                        if len(xs_m) > 800:
                            idx_sub = np.round(np.linspace(0, len(xs_m) - 1, 800)).astype(np.int64)
                            ys_pts, xs_pts = ys_m[idx_sub], xs_m[idx_sub]
                        else:
                            ys_pts, xs_pts = ys_m, xs_m
                        shifts = np.arange(-12, 13, dtype=np.int64)
                        n_pts = float(max(1, len(xs_pts)))
                        score_grid = np.zeros((shifts.size, shifts.size), dtype=np.float64)
                        for vi, dv in enumerate(shifts):
                            ys_s = ys_pts - int(dv)
                            inb_y = (ys_s >= 0) & (ys_s < roi_h_m)
                            if not np.any(inb_y):
                                continue
                            y_valid = ys_s[inb_y]
                            xs_cand = xs_pts[inb_y][None, :] - shifts[:, None]
                            inb_x = (xs_cand >= 0) & (xs_cand < roi_w_m)
                            xs_clip = np.clip(xs_cand, 0, roi_w_m - 1)
                            vals = np.where(inb_x, w_guide[y_valid[None, :], xs_clip], 0.0)
                            score_grid[vi, :] = np.sum(vals, axis=1) / n_pts
                        pen = 1e-9 * ((shifts[:, None] ** 2) + (shifts[None, :] ** 2))
                        best_vi, best_ui = np.unravel_index(int(np.argmax(score_grid - pen)), score_grid.shape)
                        int_du = int(shifts[best_ui])
                        int_dv = int(shifts[best_vi])

                        def _subpx_off(s_m: float, s_0: float, s_p: float) -> float:
                            denom = 2.0 * (s_m - 2.0 * s_0 + s_p)
                            if denom < -1e-6:
                                return float(np.clip((s_m - s_p) / denom, -0.49, 0.49))
                            return 0.0

                        sub_u = _subpx_off(
                            float(score_grid[best_vi, max(0, best_ui - 1)]),
                            float(score_grid[best_vi, best_ui]),
                            float(score_grid[best_vi, min(shifts.size - 1, best_ui + 1)]),
                        ) if (0 < best_ui < shifts.size - 1) else 0.0
                        sub_v = _subpx_off(
                            float(score_grid[max(0, best_vi - 1), best_ui]),
                            float(score_grid[best_vi, best_ui]),
                            float(score_grid[min(shifts.size - 1, best_vi + 1), best_ui]),
                        ) if (0 < best_vi < shifts.size - 1) else 0.0
                        best_du = float(int_du) + sub_u
                        best_dv = float(int_dv) + sub_v
                        mark_offset_uv = [round(best_du, 2), round(best_dv, 2)]

                        xs_f = xs_m - int_du
                        ys_f = ys_m - int_dv
                        inb_f = (xs_f >= 0) & (xs_f < roi_w_m) & (ys_f >= 0) & (ys_f < roi_h_m)
                        hits_f = np.zeros(len(xs_m), dtype=bool)
                        if np.any(inb_f):
                            hits_f[inb_f] = mark0_dil[ys_f[inb_f], xs_f[inb_f]]
                        shift_corrected_precision = round(float(np.mean(hits_f)), 4)

                        if cm is not None:
                            sx_cm = float(cm.width) / float(max(1, w))
                            sy_cm = float(cm.height) / float(max(1, h))
                            u_c = (float(x0) + float(np.mean(xs_m))) * sx_cm
                            v_c = (float(y0) + float(np.mean(ys_m))) * sy_cm
                            tz = self.robot.measured_table_z
                            p_plane = np.array([0.0, 0.0, tz]) if tz is not None else None
                            n_plane = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                            dm_c = snap.depth(cam_c)
                            if dm_c is not None:
                                vy_p, vx_p = np.nonzero(valid_roi)
                                if len(vx_p) >= 16:
                                    if len(vx_p) > 400:
                                        st_p = np.round(np.linspace(0, len(vx_p) - 1, 400)).astype(np.int64)
                                        vy_p, vx_p = vy_p[st_p], vx_p[st_p]
                                    pts_pl = cm.unproject_pixels(
                                        (float(x0) + vx_p.astype(np.float64)) * sx_cm,
                                        (float(y0) + vy_p.astype(np.float64)) * sy_cm,
                                        dm_c,
                                    )
                                    fin_pl = np.all(np.isfinite(pts_pl), axis=1)
                                    pts_pl = pts_pl[fin_pl]
                                    if pts_pl.shape[0] >= 16:
                                        p_plane = np.mean(pts_pl, axis=0)
                                        _, _, vh_pl = np.linalg.svd(pts_pl - p_plane, full_matrices=False)
                                        n_cand = vh_pl[-1]
                                        if float(np.linalg.norm(n_cand)) > 1e-6:
                                            n_plane = n_cand / float(np.linalg.norm(n_cand))
                                            if float(np.dot(n_plane, cm.position - p_plane)) < 0.0:
                                                n_plane = -n_plane
                            dirs_off = cm.rays(
                                np.array([[u_c - best_du * sx_cm, v_c - best_dv * sy_cm], [u_c, v_c]], dtype=np.float64)
                            )
                            o_cam = cm.position
                            dn0 = float(np.dot(dirs_off[0], n_plane))
                            dn1 = float(np.dot(dirs_off[1], n_plane))
                            if p_plane is not None and abs(dn0) > 1e-4 and abs(dn1) > 1e-4:
                                t0_ray = float(np.dot(p_plane - o_cam, n_plane)) / dn0
                                t1_ray = float(np.dot(p_plane - o_cam, n_plane)) / dn1
                                if t0_ray > 0.05 and t1_ray > 0.05:
                                    delta_m = (o_cam + t1_ray * dirs_off[1]) - (o_cam + t0_ray * dirs_off[0])
                                    if float(np.linalg.norm(delta_m)) < 0.15:
                                        mark_offset_3d_mm = [round(float(v) * 1000.0, 2) for v in delta_m]
                roi_h, roi_w = mark0.shape
                hy, hx = roi_h // 2, roi_w // 2
                worst_q_cov = 2.0
                for qy0, qy1 in ((0, hy), (hy, roi_h)):
                    for qx0, qx1 in ((0, hx), (hx, roi_w)):
                        if qy1 <= qy0 or qx1 <= qx0:
                            continue
                        qd0 = mark0[qy0:qy1, qx0:qx1]
                        if int(np.count_nonzero(qd0)) < 8:
                            continue
                        qcov = (
                            float(np.mean((~mark1)[qy0:qy1, qx0:qx1][qd0]))
                            if is_erasing
                            else float(np.mean(mark_chg[qy0:qy1, qx0:qx1][qd0]))
                        )
                        if qcov < worst_q_cov:
                            worst_q_cov = qcov
                            qunc = uncov[qy0:qy1, qx0:qx1]
                            if np.any(qunc):
                                ys_q, xs_q = np.nonzero(qunc)
                                worst_uncovered_bbox = [
                                    int(x0 + qx0 + xs_q.min()),
                                    int(y0 + qy0 + ys_q.min()),
                                    int(x0 + qx0 + xs_q.max() + 1),
                                    int(y0 + qy0 + ys_q.max() + 1),
                                ]
                            else:
                                worst_uncovered_bbox = None
                if worst_q_cov <= 1.0:
                    min_reg_cov = round(worst_q_cov, 4)
            else:
                guide_cov = 1.0
                min_reg_cov = 1.0

        changed_bbox = None
        if np.any(changed):
            ys_c, xs_c = np.nonzero(changed)
            changed_bbox = [int(x0 + xs_c.min()), int(y0 + ys_c.min()), int(x0 + xs_c.max() + 1), int(y0 + ys_c.max() + 1)]
        uncovered_bbox = None
        if np.any(uncov):
            ys_u, xs_u = np.nonzero(uncov)
            uncovered_bbox = [int(x0 + xs_u.min()), int(y0 + ys_u.min()), int(x0 + xs_u.max() + 1), int(y0 + ys_u.max() + 1)]
        remaining_dark_bbox = None
        if np.any(dark1):
            ys_d, xs_d = np.nonzero(dark1)
            remaining_dark_bbox = [int(x0 + xs_d.min()), int(y0 + ys_d.min()), int(x0 + xs_d.max() + 1), int(y0 + ys_d.max() + 1)]

        out_path: str | None = None
        if queue_view:
            tw, th = 260, max(120, min(320, int(round(260 * float(y1 - y0) / float(max(1, x1 - x0))))))
            t0_r = cv2.resize(roi0, (tw, th), interpolation=cv2.INTER_AREA)
            t1_r = cv2.resize(roi1, (tw, th), interpolation=cv2.INTER_AREA)
            ov = t1_r.copy()
            if camera_moved:
                d1_rs = cv2.resize(dark1.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
                ov[d1_rs] = (0.35 * ov[d1_rs] + 0.65 * np.array([255, 220, 0])).astype(np.uint8)
                ov_lbl = f"MOVED D{100*dark1_frac:.1f}%"
            elif roi_occluded:
                rm_rs = cv2.resize(rm_roi.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
                ov[rm_rs] = (0.35 * ov[rm_rs] + 0.65 * np.array([255, 120, 0])).astype(np.uint8)
                ov_lbl = f"OCCLUDED {100*robot_occluded_frac:.0f}%"
            elif shadow_occluded:
                sh_rs = cv2.resize((darkened & bg_mask).astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
                ov[sh_rs] = (0.35 * ov[sh_rs] + 0.65 * np.array([255, 160, 0])).astype(np.uint8)
                ov_lbl = f"SHADOW {100*bg_darkened_frac:.0f}%"
            else:
                ch_rs = cv2.resize(changed.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
                unc_rs = cv2.resize(uncov.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST) > 0
                ov[ch_rs] = (0.45 * ov[ch_rs] + 0.55 * np.array([255, 60, 60])).astype(np.uint8)
                ov[unc_rs] = (0.35 * ov[unc_rs] + 0.65 * np.array([0, 255, 255])).astype(np.uint8)
                ov_lbl = f"COV {100*(guide_cov or 0.0):.0f}%"
                if mark_precision is not None:
                    ov_lbl += f" P {100*mark_precision:.0f}%"
                if mark_offset_3d_mm is not None and math.hypot(mark_offset_3d_mm[0], mark_offset_3d_mm[1]) >= 1.5:
                    ov_lbl += f" OFF({mark_offset_3d_mm[0]:+.0f},{mark_offset_3d_mm[1]:+.0f})mm"
            for tile, lbl in ((t0_r, "INITIAL"), (t1_r, "CURRENT"), (ov, ov_lbl)):
                fscale = 0.42 if len(lbl) > 18 else 0.52
                cv2.putText(tile, lbl, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, fscale, (0, 245, 255), 1, cv2.LINE_AA)
            panel = np.hstack([t0_r, t1_r, ov])
            if self.runtime is not None and getattr(self.runtime, "rec", None) is not None:
                p = Path(self.runtime.rec.obs_dir) / f"compare_{cam_c}.jpg"
                self.runtime.rec.save_image(panel, p.name, quality=ZOOM_JPEG_QUALITY)
                out_path = str(p)
            if self.runtime is not None and hasattr(self.runtime, "queue_image"):
                status_str = (
                    "camera_moved"
                    if camera_moved
                    else (
                        f"occluded={100*robot_occluded_frac:.0f}%"
                        if roi_occluded
                        else (
                            f"shadow={100*bg_darkened_frac:.0f}%"
                            if shadow_occluded
                            else f"changed={100*changed_frac:.1f}% cov={100*(guide_cov or 0.0):.0f}%"
                        )
                    )
                )
                cap = f"compare {cam_c} {status_str}"
                self.runtime.queue_image(panel, f"compare_{cam_c}", caption=cap)

        out = {
            "ok": True,
            "cam": cam_c,
            "box": [x0, y0, x1, y1],
            "camera_moved": camera_moved,
            "baseline_shift_px": round(baseline_shift_px, 3),
            "shadow_occluded": bool(shadow_occluded),
            "bg_darkened_frac": round(bg_darkened_frac, 4),
            "robot_occluded_frac": robot_occluded_frac,
            "roi_occluded": bool(roi_occluded),
            "changed_frac": round(changed_frac, 4),
            "guide_covered_frac": round(guide_cov, 4) if guide_cov is not None else None,
            "min_region_covered_frac": min_reg_cov,
            "mark_precision": mark_precision,
            "shift_corrected_precision": shift_corrected_precision,
            "mark_offset_uv": mark_offset_uv,
            "mark_offset_3d_mm": mark_offset_3d_mm,
            "dark_initial_frac": round(dark0_frac, 4),
            "dark_current_frac": round(dark1_frac, 4),
            "dark_remaining_frac": round(dark_rem_frac, 4),
            "bright_remaining_frac": round(bright_rem_frac, 4),
            "active_remaining_frac": round(bright_rem_frac if use_bright else dark_rem_frac, 4),
            "mark_polarity": "bright" if use_bright else "dark",
            "dark_added_frac": round(dark_added_frac, 4),
            "changed_bbox": changed_bbox,
            "uncovered_bbox": uncovered_bbox,
            "worst_uncovered_bbox": worst_uncovered_bbox,
            "remaining_dark_bbox": remaining_dark_bbox,
            "path": out_path,
            "steps": 0,
        }
        if (cm is not None and T_init is not None and not camera_moved and not roi_occluded
                and not shadow_occluded and (not is_erasing or strokes_3d is not None)):
            paths = self.last_surface_path if strokes_3d is None else strokes_3d
            if paths is not None:
                audit = trace_gaps(cm, paths, g0, g1, valid_roi, [x0, y0],
                                   [w / cm.width, h / cm.height], bright=use_bright, threshold=threshold)
                if audit:
                    out.update(audit)
        if camera_moved:
            out["note"] = "camera_moved_use_dark_current_frac_or_reset_baseline"
        elif roi_occluded:
            out["reason"] = "roi_occluded_by_robot; retract arm clear of ROI before compare_views"
        elif shadow_occluded:
            out["reason"] = "shadow_or_tool_in_roi; retract arm clear of ROI before compare_views"
        if robot_occluded_frac > 0.15 or shadow_occluded or roi_occluded:
            out["suggest_active_observe"] = True
        if (not is_erasing) and guide_cov is not None and mark_precision is not None:
            if guide_cov >= 0.88 and (min_reg_cov is None or min_reg_cov >= 0.75) and mark_precision >= 0.76:
                out["recommended_action"] = "coverage_and_precision_sufficient_stop_and_finish"
            elif guide_cov >= 0.80:
                out["recommended_action"] = (
                    "do_not_retrace_covered_strokes_degrades_mark_precision; "
                    "touch_up_only_uncovered_bbox"
                )
        return _AttrDict(out)
