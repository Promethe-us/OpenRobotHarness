"""Analytical 3D CAD primitive perception (`cad.perceive`): DLT triangulation + LoMa/SAM3 2-view stereo."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core_hw.records import encode_jpeg
from core_hw.service_clients import CoTrackerClient, LomaClient, Sam3Client
from core_hw.state import ARMS, Snapshot
from core_hw.urdf_spec import (
    DT_CONTROL_S,
    EPIPOLAR_MAX_GAP_M,
    GRAZING_MIN_RAD,
    MASK_DILATE_PX,
    MIN_RAY_DEPTH_M,
    MIN_SEG_AREA_PX,
    POS_TOL_M,
    SETTLE_STILL_RAD,
    SETTLE_TOL_RAD,
    STEP_JOINT_CLAMP_RAD,
    CameraModel,
    RobotSpec,
    filter_non_robot_segment,
    triangulate_rays,
    validate_stereo_rays,
)
from .workspace_field import WorkspaceElevationField

M_TO_MM = 1000.0  # KIN: metric-to-millimeter unit scale factor
WRIST_STEREO_RAMP_STEPS = 4  # KIN: nominal smooth joint ramp ticks for wrist stereo baseline
WRIST_STEREO_SETTLE_STEPS = 6  # KIN: max stationary settle ticks before second wrist stereo frame
LK_WIN_PX = 21  # SENSOR: pyramidal Lucas-Kanade patch window size (px)
LK_MAX_LEVEL = 3  # ALG: pyramidal Lucas-Kanade pyramid depth
LK_MAX_ITERS = 30  # ALG: pyramidal Lucas-Kanade iteration cap
WRIST_STEREO_VEL_RAD_S = 1.5  # KIN: nominal 1.5 rad/s wrist stereo baseline joint speed
PATCH_HALF_PX = 16  # SENSOR: half-window radius (px) for local patch correlation
PATCH_SEARCH_PAD_PX = 36  # SENSOR: search padding (px) around local patch
MIN_TEXTURE_STD = 2.0  # SENSOR: grayscale intensity std floor for template reliability
NCC_MIN_CONF = 0.5  # SENSOR: minimum normalized cross-correlation rejecting low-confidence matches
NCC_HIGH_CONF = 0.65  # SENSOR: verified normalized cross-correlation threshold confirming motion
ZOOM_DEFAULT_W_PX = 480  # ALG: default resized width for 0-step ROI zoom crop
ZOOM_DEFAULT_H_PX = 360  # ALG: default resized height for 0-step ROI zoom crop
ZOOM_RETICLE_PX = 8  # ALG: zoom reticle radius (px)
ZOOM_MIN_CROP_PX = 24  # SENSOR: minimum crop span (px) before resizing
ZOOM_MIN_SCALE = 0.5  # ALG: minimum zoom scale factor
ZOOM_MAX_SCALE = 8.0  # ALG: maximum zoom scale factor
ZOOM_FONT_SCALE = 0.45  # ALG: OpenCV header label scale for zoom crops
ZOOM_HDR_H_PX = 22  # ALG: header banner height on zoom crops (px)
ZOOM_HDR_BG = 20  # ALG: dark zoom header background intensity
ZOOM_JPEG_QUALITY = 90  # SENSOR: JPEG compression quality for ROI zoom crops
MAX_TRACKED_ENTITIES = 8  # ALG: bounded grounded entity memory buffer size
SOM_BADGE_FONT_SCALE = 0.45  # ALG: SoM overlay badge font scale
OBSERVE_FOV_BORDER_FRAC = 0.15  # ALG: inner normalized border margin for active_observe projection
OBSERVE_PITCH_LOW_RAD = math.pi / 6  # KIN: pi/6 rad (30 deg) oblique wrist camera pitch
OBSERVE_PITCH_MID_RAD = math.pi / 4  # KIN: pi/4 rad (45 deg) oblique wrist camera pitch
OBSERVE_PITCH_HIGH_RAD = math.pi / 3  # KIN: pi/3 rad (60 deg) steep wrist camera pitch
HULL_MAX_RAYS = 512  # ALG: maximum contour + interior rays marched per camera silhouette
HULL_MAX_STEPS = 400  # ALG: maximum ray-march samples across workspace height
OBSERVE_UP_DOT_LIMIT = 0.9  # ALG: optical-axis dot threshold switching reference-up to world +Y
OBSERVE_MAX_EP_GAP_MM = 10.0  # KIN: 10 mm epipolar ray-gap ceiling locking 2-view 3D target
OBSERVE_MAX_POOL = 6  # ALG: max validated oblique vantage candidates attempted per active_observe


def track_patch_ncc(
    img_prev: np.ndarray,
    img_next: np.ndarray,
    uv: tuple[float, float] | list[float],
) -> _AttrDict:
    """Sub-pixel-safe NCC patch matcher that explicitly abstains on low texture/confidence (no synthetic drift)."""
    h, w = img_prev.shape[:2]
    g0 = cv2.cvtColor(np.ascontiguousarray(img_prev[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(np.ascontiguousarray(img_next[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    u0, v0 = float(uv[0]), float(uv[1])
    cx = int(round(max(0.0, min(float(w - 1), u0))))
    cy = int(round(max(0.0, min(float(h - 1), v0))))

    x0 = max(0, cx - PATCH_HALF_PX)
    x1 = min(w, cx + PATCH_HALF_PX + 1)
    y0 = max(0, cy - PATCH_HALF_PX)
    y1 = min(h, cy + PATCH_HALF_PX + 1)
    tmpl = g0[y0:y1, x0:x1]
    if tmpl.shape[0] < 4 or tmpl.shape[1] < 4 or float(np.std(tmpl)) < MIN_TEXTURE_STD:
        return _AttrDict({
            "ok": False,
            "confident": False,
            "uv": [u0, v0],
            "disp_px": 0.0,
            "ncc": 0.0,
            "reason": "low_texture_or_ncc",
        })

    sx0 = max(0, x0 - PATCH_SEARCH_PAD_PX)
    sx1 = min(w, x1 + PATCH_SEARCH_PAD_PX)
    sy0 = max(0, y0 - PATCH_SEARCH_PAD_PX)
    sy1 = min(h, y1 + PATCH_SEARCH_PAD_PX)
    search = g1[sy0:sy1, sx0:sx1]
    if search.shape[0] < tmpl.shape[0] or search.shape[1] < tmpl.shape[1]:
        return _AttrDict({
            "ok": False,
            "confident": False,
            "uv": [u0, v0],
            "disp_px": 0.0,
            "ncc": 0.0,
            "reason": "low_texture_or_ncc",
        })
    res = cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if float(max_val) < NCC_MIN_CONF or not math.isfinite(float(max_val)):
        return _AttrDict({
            "ok": False,
            "confident": False,
            "uv": [u0, v0],
            "disp_px": 0.0,
            "ncc": float(max_val) if math.isfinite(float(max_val)) else 0.0,
            "reason": "low_texture_or_ncc",
        })
    new_x0 = sx0 + int(max_loc[0])
    new_y0 = sy0 + int(max_loc[1])
    du = float(new_x0 - x0)
    dv = float(new_y0 - y0)
    disp_px = math.hypot(du, dv)
    confident = bool(float(max_val) >= NCC_HIGH_CONF)
    return _AttrDict({
        "ok": True,
        "confident": confident,
        "uv": [u0 + du, v0 + dv],
        "disp_px": float(disp_px),
        "ncc": float(max_val),
        "reason": "" if confident else "moderate_ncc",
    })


@dataclass
class StereoPoint:
    """Ephemeral 3D triangulation result returned by `CADPerception.triangulate` / `scan_scene`."""

    uid: str
    xyz: np.ndarray
    T_world: np.ndarray
    cov_mm: np.ndarray
    params: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, idx: int | slice | str) -> Any:
        if isinstance(idx, str):
            return getattr(self, idx)
        return self.xyz[idx]

    def __iter__(self):
        return iter(self.xyz)

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self.xyz, dtype=dtype)


class _NodeStore:
    """Lightweight in-memory lookup store preserving `cad.graph.nodes[uid].xyz` ergonomics without disk JSON."""

    def __init__(self) -> None:
        self.nodes: dict[str, StereoPoint] = {}

    def sync_fk(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def save(self) -> None:
        return None


class _AttrDict(dict):
    """Dictionary with attribute lookup that preserves standard dict RPC/JSON serialization."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


class CADPerception:
    """Analytical multi-view & active eye-in-hand stereo perception (`cad.perceive`)."""

    def __init__(self, robot: RobotSpec, runtime: Any = None):
        self.robot = robot
        self.runtime = runtime
        self.graph = _NodeStore()
        self.act_engine: Any = None
        self.sam3 = Sam3Client()
        self.loma = LomaClient()
        self.cotracker = CoTrackerClient()
        self.workspace_field = WorkspaceElevationField(robot)
        self._held_tip_local: dict[str, np.ndarray] = {}
        self._held_far_local: dict[str, np.ndarray] = {}
        self.last_entities: list[dict[str, Any]] = []
        self._tri_counter = 0

    def bind_runtime(self, runtime: Any) -> None:
        self.runtime = runtime
        self.workspace_field.reset()
        self._held_tip_local.clear()
        self._held_far_local.clear()
        self.last_entities = []

    def _record_entity(self, uid: str, xyz: list[float], size_mm: str = "-", top_z: float | None = None) -> None:
        entry = {
            "id": str(uid),
            "xyz": [round(float(v), 3) for v in xyz[:3]],
            "size_mm": size_mm,
            "top_z": round(float(top_z), 3) if top_z is not None else round(float(xyz[2]), 3),
        }
        self.last_entities = [e for e in self.last_entities if e["id"] != entry["id"]]
        self.last_entities.append(entry)
        if len(self.last_entities) > MAX_TRACKED_ENTITIES:
            self.last_entities = self.last_entities[-MAX_TRACKED_ENTITIES:]

    def workspace_height(self, xy: Any = None, *, refresh: bool = True) -> Any:
        """Zero-step query of live 2.5D workspace heightfield H_t(x, y) or full field summary."""
        if refresh and self.runtime is not None:
            snap, cams = self._snap_and_cams()
            self.workspace_field.update(snap, cams, self.loma)
        if xy is None:
            return self.workspace_field.summary()
        arr = np.asarray(xy, dtype=np.float64).reshape(-1)
        if arr.size < 2:
            raise ValueError(f"xy must have at least 2 elements, got {xy!r}")
        return float(self.workspace_field.height_at(float(arr[0]), float(arr[1])))

    def _snap_and_cams(self) -> tuple[Snapshot, dict[str, CameraModel]]:
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADPerception")
        snap = self.runtime.latest_snapshot()
        return snap, self.robot.cameras_for(snap)

    @staticmethod
    def _robot_mask_for(robot: RobotSpec, cam_name: str, cam_model: CameraModel, snap: Snapshot) -> np.ndarray:
        ex_arm = "left" if cam_name == "left_wrist" else ("right" if cam_name == "right_wrist" else None)
        return robot.render_robot_mask(cam_model, snap.arms, exclude_wrist_arm=ex_arm)

    def _sam3_point_centroid(
        self,
        img: np.ndarray,
        arm_mask: np.ndarray,
        uv_pt: tuple[float, float],
    ) -> tuple[float, float] | None:
        segs = self.sam3.segment(img, points=[uv_pt], max_masks=2)
        for seg in segs:
            clean = filter_non_robot_segment(seg.mask, arm_mask, MIN_SEG_AREA_PX)
            if clean is None:
                continue
            if int(np.count_nonzero(clean)) * 4 >= img.shape[0] * img.shape[1]:
                continue
            ys, xs = np.nonzero(clean)
            return (float(np.mean(xs)), float(np.mean(ys)))
        return None

    def triangulate(
        self,
        cam1: str,
        uv1: list[float] | tuple[float, float],
        cam2: str,
        uv2: list[float] | tuple[float, float],
        uid: str | None = None,
        kind: str = "point",
    ) -> StereoPoint:
        _, cams = self._snap_and_cams()
        rays = [cams[cam1].ray((float(uv1[0]), float(uv1[1]))), cams[cam2].ray((float(uv2[0]), float(uv2[1])))]
        focal = 0.5 * (cams[cam1].fx + cams[cam2].fx)
        p_world, cov_m2, _, _ = triangulate_rays(rays, focal_px=focal)
        eigs = np.sqrt(np.maximum(np.linalg.eigvalsh(cov_m2), 0.0)) * M_TO_MM
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = p_world
        if uid is None:
            self._tri_counter += 1
            uid = f"pt_{self._tri_counter:03d}"
        pt = StereoPoint(uid=uid, xyz=np.asarray(p_world, dtype=np.float64), T_world=T, cov_mm=eigs)
        self.graph.nodes[uid] = pt
        return pt

    def locate_3d(
        self,
        uv: Any,
        cam: str = "head",
        cams: tuple[str, ...] = ("head", "left_wrist", "right_wrist"),
    ) -> Any:
        """Zero-step calibrated 2-view LoMa + DLT stereo locator."""
        snap, cam_models = self._snap_and_cams()
        if cam not in snap.images or cam not in cam_models:
            raise KeyError(f"Camera {cam!r} unavailable in live snapshot")
        is_dict = isinstance(uv, dict)
        dict_keys: list[Any] = []
        if is_dict:
            if not uv:
                return {}
            dict_keys = list(uv.keys())
            pts_uv = np.asarray(list(uv.values()), dtype=np.float64).reshape(-1, 2)
            single = False
        else:
            arr = np.asarray(uv, dtype=np.float64)
            single = arr.ndim == 1
            pts_uv = arr.reshape(-1, 2)
        queries = {f"p{i}": (float(p[0]), float(p[1])) for i, p in enumerate(pts_uv)}
        sec_cams = [c for c in cams if c != cam and c in snap.images and c in cam_models]
        sec_matches: dict[str, dict[str, Any]] = {}
        sec_masks: dict[str, np.ndarray] = {}
        for sc in sec_cams:
            res = self.loma.match_pair(snap.images[cam], snap.images[sc], queries)
            sec_matches[sc] = res.get("queries") or {}
            sec_masks[sc] = self._robot_mask_for(self.robot, sc, cam_models[sc], snap)

        results: list[dict[str, Any]] = []
        for i, p in enumerate(pts_uv):
            uv_a = (float(p[0]), float(p[1]))
            best: dict[str, Any] = {"ok": False, "xyz": None, "gap_mm": None, "matched_cam": None, "matched_uv": None}
            best_gap = float("inf")
            for sc in sec_cams:
                qinfo = sec_matches[sc].get(f"p{i}") or {}
                uv_b_raw = qinfo.get("uv")
                if uv_b_raw is None:
                    continue
                u_b, v_b = float(uv_b_raw[0]), float(uv_b_raw[1])
                ix_b, iy_b = int(round(u_b)), int(round(v_b))
                smask = sec_masks[sc]
                if not (0 <= iy_b < smask.shape[0] and 0 <= ix_b < smask.shape[1]) or smask[iy_b, ix_b]:
                    continue
                ok_ep, p_w, _, gap_m, _ = validate_stereo_rays(cam_models[cam], uv_a, cam_models[sc], (u_b, v_b))
                if (
                    ok_ep
                    and gap_m <= 0.5 * EPIPOLAR_MAX_GAP_M
                    and p_w[2] >= self.robot.table_z - 0.5 * EPIPOLAR_MAX_GAP_M
                    and gap_m < best_gap
                ):
                    best_gap = gap_m
                    p_clean = p_w.copy()
                    if p_clean[2] < self.robot.table_z:
                        p_clean[2] = float(self.robot.table_z)
                    best = {
                        "ok": True,
                        "xyz": p_clean.tolist(),
                        "gap_mm": float(gap_m * M_TO_MM),
                        "matched_cam": sc,
                        "matched_uv": [u_b, v_b],
                    }
            if best["ok"] and best["xyz"] is not None:
                lbl_e = str(dict_keys[i]) if is_dict else f"pt_{i}"
                self._record_entity(lbl_e, best["xyz"])
            else:
                best["hint"] = "unmatched_from_current_wrist_views_try_active_observe_or_wrist_stereo_3d"
            results.append(best)
        if is_dict:
            return _AttrDict({k: _AttrDict(r) for k, r in zip(dict_keys, results)})
        return _AttrDict(results[0]) if single else [_AttrDict(r) for r in results]

    def wrist_stereo_3d(
        self,
        arm: str,
        uv: Any,
        baseline_m: float | None = None,
        return_back: bool = True,
    ) -> Any:
        """Active eye-in-hand motion stereo using a short wrist shift and exact FK baseline."""
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        cam_name = f"{arm}_wrist"
        snap0, cam_models0 = self._snap_and_cams()
        if cam_name not in snap0.images or cam_name not in cam_models0:
            raise KeyError(f"Camera {cam_name!r} unavailable in live snapshot")

        is_dict = isinstance(uv, dict)
        dict_keys: list[Any] = []
        if is_dict:
            if not uv:
                return _AttrDict()
            dict_keys = list(uv.keys())
            pts_uv = np.asarray(list(uv.values()), dtype=np.float64).reshape(-1, 2)
            single = False
        else:
            arr = np.asarray(uv, dtype=np.float64)
            single = arr.ndim == 1
            pts_uv = arr.reshape(-1, 2)

        def _pack_fail(reason: str, b_mm: float = 0.0, steps: int = 0) -> Any:
            rows = [
                _AttrDict({
                    "ok": False,
                    "xyz": None,
                    "gap_mm": None,
                    "parallax_deg": None,
                    "baseline_mm": float(b_mm),
                    "matched_uv": None,
                    "method": None,
                    "steps": int(steps),
                    "reason": reason,
                })
                for _ in range(len(pts_uv))
            ]
            if is_dict:
                return _AttrDict({k: r for k, r in zip(dict_keys, rows)})
            return rows[0] if single else rows

        img0 = snap0.images[cam_name]
        cam0 = cam_models0[cam_name]
        q_start = np.clip(np.asarray(snap0.arms[arm].joints, dtype=np.float64).reshape(6), self.robot.q_min, self.robot.q_max)
        T_fl0 = self.robot.fk(arm, q_start)
        tip_z0 = float(self.robot.fk(arm, q_start, offset_local=self.robot.tip_offset_xyz)[2, 3])
        o_m, d_mean = cam0.ray((float(np.mean(pts_uv[:, 0])), float(np.mean(pts_uv[:, 1]))))
        den_m = float(d_mean[2]) if abs(float(d_mean[2])) > 1e-9 else -1e-9
        t_m = (float(self.robot.table_z) - float(o_m[2])) / den_m
        depth_0 = t_m if (t_m > MIN_RAY_DEPTH_M and t_m <= float(self.robot.arm_len_m)) else float(self.robot.tip_reach)
        p_fov_ref = o_m + depth_0 * d_mean
        tip_floor = min(tip_z0, self.robot.table_z + 0.5 * POS_TOL_M) - POS_TOL_M
        b_des = (
            min(float(self.robot.jaw_max_m), max(POS_TOL_M, depth_0 * math.sin(GRAZING_MIN_RAD)))
            if baseline_m is None
            else max(POS_TOL_M, float(baseline_m))
        )

        x_c = cam0.pose_isaac[:3, 0]
        y_c = cam0.pose_isaac[:3, 1]
        cand_dirs = [x_c, -x_c, y_c, -y_c, x_c + y_c, -x_c - y_c]
        q_shift: np.ndarray | None = None
        fallback_q: np.ndarray | None = None

        finger_span = max(POS_TOL_M, float(self.robot.tip_reach) - float(self.robot.grasp_reach))
        for raw_dir in cand_dirs:
            d_vec = np.asarray(raw_dir, dtype=np.float64).copy()
            d_norm = float(np.linalg.norm(d_vec))
            if d_norm <= 1e-9:
                continue
            d_vec /= d_norm
            if tip_z0 <= self.robot.table_z + finger_span and d_vec[2] < 0.0:
                d_vec[2] = 0.0
                n_xy = float(np.linalg.norm(d_vec))
                if n_xy <= 1e-9:
                    continue
                d_vec /= n_xy
            T_cand = T_fl0.copy()
            T_cand[:3, 3] += b_des * d_vec
            q_c, ok_c, _, _ = self.robot.solve_ik(arm, T_cand, q_start)
            if not ok_c:
                q_c, ok_c, _, _ = self.robot.solve_ik_position_priority(
                    arm, T_cand[:3, 3], T_cand[:3, :3], q_start, max_rot_rad=GRAZING_MIN_RAD
                )
            if not ok_c:
                continue
            q_c = np.clip(q_c, self.robot.q_min, self.robot.q_max)
            if float(np.max(np.abs(q_c - q_start))) > 2.0 * STEP_JOINT_CLAMP_RAD:
                continue
            if float(self.robot.fk(arm, q_c, offset_local=self.robot.tip_offset_xyz)[2, 3]) < tip_floor:
                continue
            T_cam_c = self.robot.fk(arm, q_c) @ self.robot.T_link6_wrist_cam_isaac
            if float(np.linalg.norm(T_cam_c[:3, 3] - cam0.position)) < 0.5 * b_des:
                continue
            if fallback_q is None:
                fallback_q = q_c
            cam_test = CameraModel(cam_name, cam0.K, T_cam_c, cam0.width, cam0.height)
            if cam_test.pixel(p_fov_ref, in_frame=True) is not None:
                q_shift = q_c
                break

        if q_shift is None:
            q_shift = fallback_q
        if q_shift is None:
            return _pack_fail("baseline_ik_unreachable")

        other_arm = "right" if arm == "left" else "left"
        act_eng = self.act_engine
        if act_eng is not None:
            q_hold_other = act_eng._latched_q(other_arm, snap0)
            g_l = act_eng._latched_g("left", snap0)
            g_r = act_eng._latched_g("right", snap0)
        else:
            q_hold_other = np.clip(np.asarray(snap0.arms[other_arm].joints, dtype=np.float64).reshape(6), self.robot.q_min, self.robot.q_max)
            g_l = float(snap0.arms["left"].gripper)
            g_r = float(snap0.arms["right"].gripper)

        def _step_to(q_from: np.ndarray, q_to: np.ndarray, cur_snap: Snapshot, ramp_ticks: int, settle_ticks: int) -> tuple[Snapshot, int]:
            ticks = 0
            s_cur = cur_snap
            for idx in range(1, ramp_ticks + 1):
                tau = float(idx) / float(ramp_ticks)
                frac = 0.5 * (1.0 - math.cos(math.pi * tau))
                q_ref = (1.0 - frac) * q_from + frac * q_to
                if act_eng is not None:
                    q_cmd = act_eng._step_joint_cmd(s_cur.arms[arm].joints, q_ref)
                else:
                    q_prev = np.asarray(s_cur.arms[arm].joints, dtype=np.float64).reshape(6)
                    q_cmd = np.clip(q_prev + np.clip(q_ref - q_prev, -STEP_JOINT_CLAMP_RAD, STEP_JOINT_CLAMP_RAD), self.robot.q_min, self.robot.q_max)
                ql = q_cmd if arm == "left" else q_hold_other
                qr = q_cmd if arm == "right" else q_hold_other
                s_cur = self.runtime.act_and_step(ql, g_l, qr, g_r)
                ticks += 1
            for _ in range(settle_ticks):
                q_prev = np.asarray(s_cur.arms[arm].joints, dtype=np.float64).reshape(6)
                ql = q_to if arm == "left" else q_hold_other
                qr = q_to if arm == "right" else q_hold_other
                s_cur = self.runtime.act_and_step(ql, g_l, qr, g_r)
                ticks += 1
                if (
                    float(np.max(np.abs(s_cur.arms[arm].joints - q_prev))) <= SETTLE_STILL_RAD
                    and float(np.max(np.abs(q_to - s_cur.arms[arm].joints))) <= SETTLE_TOL_RAD
                ):
                    break
            return s_cur, ticks

        max_dq = float(np.max(np.abs(q_shift - q_start)))
        n_ramp = max(WRIST_STEREO_RAMP_STEPS, int(math.ceil(max_dq / (WRIST_STEREO_VEL_RAD_S * DT_CONTROL_S))))
        snap1, steps1 = _step_to(q_start, q_shift, snap0, n_ramp, WRIST_STEREO_SETTLE_STEPS)
        steps_total = steps1

        cam_models1 = self.robot.cameras_for(snap1)
        cam1 = cam_models1.get(cam_name)
        img1 = snap1.images.get(cam_name)
        b_mm = float(np.linalg.norm(cam1.position - cam0.position) * M_TO_MM) if cam1 is not None else 0.0

        queries = {f"p{i}": (float(p[0]), float(p[1])) for i, p in enumerate(pts_uv)}
        loma_q: dict[str, Any] = {}
        try:
            loma_res = self.loma.match_pair(img0, img1, queries) if img1 is not None else {}
            loma_q = loma_res.get("queries") or {}
        except Exception:
            loma_q = {}

        lk_pts: np.ndarray | None = None
        lk_ok: np.ndarray | None = None
        lk_seed_pts: np.ndarray | None = None
        lk_seed_ok: np.ndarray | None = None
        if img1 is not None and cam1 is not None and len(pts_uv) > 0:
            gray0 = cv2.cvtColor(np.ascontiguousarray(img0[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2GRAY)
            gray1 = cv2.cvtColor(np.ascontiguousarray(img1[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2GRAY)
            p0_arr = np.asarray(pts_uv, dtype=np.float32).reshape(-1, 1, 2)
            lk_crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, LK_MAX_ITERS, 1e-4)
            p1_arr, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
                gray0, gray1, p0_arr, None, winSize=(LK_WIN_PX, LK_WIN_PX), maxLevel=LK_MAX_LEVEL, criteria=lk_crit
            )
            if p1_arr is not None and st_fwd is not None:
                p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
                    gray1, gray0, p1_arr, None, winSize=(LK_WIN_PX, LK_WIN_PX), maxLevel=LK_MAX_LEVEL, criteria=lk_crit
                )
                lk_pts = p1_arr.reshape(-1, 2)
                if p0_back is not None and st_bwd is not None:
                    fb_err = np.linalg.norm(p0_arr.reshape(-1, 2) - p0_back.reshape(-1, 2), axis=1)
                    lk_ok = (st_fwd.reshape(-1) == 1) & (st_bwd.reshape(-1) == 1) & (fb_err <= 2.0)
                else:
                    lk_ok = (st_fwd.reshape(-1) == 1)

            z_seed = float(self.robot.table_z)
            init_uvs: list[list[float]] = []
            for p in pts_uv:
                o_s, d_s = cam0.ray((float(p[0]), float(p[1])))
                den_s = float(d_s[2]) if abs(float(d_s[2])) > 1e-9 else -1e-9
                t_s = (z_seed - float(o_s[2])) / den_s
                p_seed_w = o_s + (t_s if t_s > MIN_RAY_DEPTH_M else depth_0) * d_s
                uv_s = cam1.pixel(p_seed_w, in_frame=False)
                init_uvs.append([float(uv_s[0]), float(uv_s[1])] if uv_s is not None else [float(p[0]), float(p[1])])
            p1_init = np.asarray(init_uvs, dtype=np.float32).reshape(-1, 1, 2)
            p1_s, st_s_fwd, _ = cv2.calcOpticalFlowPyrLK(
                gray0,
                gray1,
                p0_arr,
                p1_init.copy(),
                winSize=(LK_WIN_PX, LK_WIN_PX),
                maxLevel=LK_MAX_LEVEL,
                criteria=lk_crit,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )
            if p1_s is not None and st_s_fwd is not None:
                p0_s_back, st_s_bwd, _ = cv2.calcOpticalFlowPyrLK(
                    gray1,
                    gray0,
                    p1_s,
                    p0_arr.copy(),
                    winSize=(LK_WIN_PX, LK_WIN_PX),
                    maxLevel=LK_MAX_LEVEL,
                    criteria=lk_crit,
                    flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                )
                lk_seed_pts = p1_s.reshape(-1, 2)
                if p0_s_back is not None and st_s_bwd is not None:
                    fb_s = np.linalg.norm(p0_arr.reshape(-1, 2) - p0_s_back.reshape(-1, 2), axis=1)
                    lk_seed_ok = (st_s_fwd.reshape(-1) == 1) & (st_s_bwd.reshape(-1) == 1) & (fb_s <= 2.0)
                else:
                    lk_seed_ok = (st_s_fwd.reshape(-1) == 1)

        mask0 = self._robot_mask_for(self.robot, cam_name, cam0, snap0)
        mask1 = self._robot_mask_for(self.robot, cam_name, cam1, snap1) if cam1 is not None else mask0

        if return_back:
            snap_end, steps_back = _step_to(snap1.arms[arm].joints, q_start, snap1, n_ramp, 1)
            steps_total += steps_back
            if act_eng is not None:
                act_eng._latch_end_q(arm, q_start, snap_end.arms[arm].joints, stalled=False)
        else:
            if act_eng is not None:
                act_eng._latch_end_q(arm, q_shift, snap1.arms[arm].joints, stalled=False)

        if cam1 is None or img1 is None:
            return _pack_fail("second_frame_missing", b_mm=b_mm, steps=steps_total)

        par_floor_deg = math.degrees(GRAZING_MIN_RAD) / 4.0
        focal = 0.5 * (cam0.fx + cam1.fx)
        results: list[_AttrDict] = []
        for i, p in enumerate(pts_uv):
            uv0 = (float(p[0]), float(p[1]))
            ix0, iy0 = int(round(uv0[0])), int(round(uv0[1]))
            q_on_robot = bool(0 <= iy0 < mask0.shape[0] and 0 <= ix0 < mask0.shape[1] and mask0[iy0, ix0])
            cands: list[tuple[str, float, float]] = []
            if lk_pts is not None and lk_ok is not None and bool(lk_ok[i]):
                cands.append(("lk", float(lk_pts[i, 0]), float(lk_pts[i, 1])))
            if lk_seed_pts is not None and lk_seed_ok is not None and bool(lk_seed_ok[i]):
                cands.append(("lk_seed", float(lk_seed_pts[i, 0]), float(lk_seed_pts[i, 1])))
            loma_uv = (loma_q.get(f"p{i}") or {}).get("uv")
            if loma_uv is not None:
                cands.append(("loma", float(loma_uv[0]), float(loma_uv[1])))

            best = _AttrDict({
                "ok": False,
                "xyz": None,
                "gap_mm": None,
                "parallax_deg": None,
                "baseline_mm": float(b_mm),
                "matched_uv": None,
                "method": None,
                "steps": int(steps_total),
            })
            best_gap = float("inf")
            for meth, u1, v1 in cands:
                if not (0.0 <= u1 < cam1.width and 0.0 <= v1 < cam1.height):
                    continue
                ix1, iy1 = int(round(u1)), int(round(v1))
                if not q_on_robot and (0 <= iy1 < mask1.shape[0] and 0 <= ix1 < mask1.shape[1] and mask1[iy1, ix1]):
                    continue
                r0 = cam0.ray(uv0)
                r1 = cam1.ray((u1, v1))
                p_w, _, rms_gap_m, par_deg = triangulate_rays([r0, r1], focal_px=focal)
                d0 = float(np.dot(p_w - r0[0], r0[1]))
                d1 = float(np.dot(p_w - r1[0], r1[1]))
                if (
                    np.all(np.isfinite(p_w))
                    and MIN_RAY_DEPTH_M < d0 <= 2.0 * self.robot.arm_len_m
                    and d1 > MIN_RAY_DEPTH_M
                    and par_deg >= par_floor_deg
                    and rms_gap_m <= 0.5 * EPIPOLAR_MAX_GAP_M
                    and p_w[2] >= self.robot.table_z - 0.5 * EPIPOLAR_MAX_GAP_M
                    and rms_gap_m < best_gap
                ):
                    best_gap = rms_gap_m
                    p_clean = p_w.copy()
                    if p_clean[2] < self.robot.table_z:
                        p_clean[2] = float(self.robot.table_z)
                    best = _AttrDict({
                        "ok": True,
                        "xyz": p_clean.tolist(),
                        "gap_mm": float(rms_gap_m * M_TO_MM),
                        "parallax_deg": float(par_deg),
                        "baseline_mm": float(b_mm),
                        "matched_uv": [u1, v1],
                        "method": meth,
                        "steps": int(steps_total),
                    })
            results.append(best)

        if is_dict:
            return _AttrDict({k: r for k, r in zip(dict_keys, results)})
        return results[0] if single else results

    def scan_scene(
        self,
        targets: list[str] | str | None = None,
        cams: tuple[str, ...] = ("head", "left_wrist", "right_wrist"),
        *,
        queue_view: bool = False,
    ) -> dict[str, Any]:
        """Fuse SAM3 segmentation and 2-view LoMa/SAM3 DLT rays into 3D summaries + Markdown metric digest."""
        snap, cam_models = self._snap_and_cams()

        nodes_summary: dict[str, dict[str, Any]] = {}
        som_markers: list[tuple[int, str, tuple[int, int]]] = []
        prim_cam = cams[0] if cams[0] in snap.images else "head"
        prim_mask = self._robot_mask_for(self.robot, prim_cam, cam_models[prim_cam], snap)
        if isinstance(targets, str):
            prompt_list = [targets]
            single_target = True
        elif targets:
            prompt_list = list(targets)
            single_target = True
        else:
            prompt_list = ["object"]
            single_target = False
        for prompt in prompt_list:
            segs = self.sam3.segment(snap.images[prim_cam], text=prompt, max_masks=8 if not single_target else 4)
            valid_segs = []
            for seg in segs:
                clean = filter_non_robot_segment(seg.mask, prim_mask, MIN_SEG_AREA_PX)
                if clean is not None:
                    valid_segs.append((seg, clean))
            if not valid_segs:
                continue
            chosen_segs = valid_segs if not single_target else [max(valid_segs, key=lambda x: x[0].score)]
            for idx_s, (_seg, clean_mask) in enumerate(chosen_segs):
                ys, xs = np.nonzero(clean_mask)
                uv_a = (float(np.mean(xs)), float(np.mean(ys)))
                uid = f"{prompt.replace(' ', '_')}_{idx_s}" if not single_target else prompt.replace(" ", "_")

                o_a, d_a = cam_models[prim_cam].ray(uv_a)
                rays = [(o_a, d_a)]
                focals = [cam_models[prim_cam].fx]
                sigma_est = 0.5
                denom_a = float(d_a[2]) if abs(float(d_a[2])) > 1e-9 else -1e-9
                pt_seed = o_a + ((float(self.robot.table_z) - float(o_a[2])) / denom_a) * d_a
                for sec_cam in [c for c in cams if c != prim_cam and c in snap.images]:
                    sec_arm_mask = self._robot_mask_for(self.robot, sec_cam, cam_models[sec_cam], snap)
                    candidates: list[tuple[tuple[float, float], float]] = []
                    res = self.loma.match_pair(snap.images[prim_cam], snap.images[sec_cam], {"q": uv_a})
                    uv_loma = ((res.get("queries") or {}).get("q") or {}).get("uv")
                    if uv_loma is not None:
                        candidates.append(((float(uv_loma[0]), float(uv_loma[1])), 0.5))
                    uv_seed = cam_models[sec_cam].pixel(pt_seed, in_frame=True)
                    if uv_seed is not None:
                        c_b = self._sam3_point_centroid(snap.images[sec_cam], sec_arm_mask, uv_seed)
                        if c_b is not None:
                            candidates.append((c_b, 2.0))
                    accepted = False
                    for (u_b, v_b), sig_cand in candidates:
                        ix_b, iy_b = int(round(u_b)), int(round(v_b))
                        if not (0 <= iy_b < sec_arm_mask.shape[0] and 0 <= ix_b < sec_arm_mask.shape[1]) or sec_arm_mask[iy_b, ix_b]:
                            continue
                        ok_ep, p_cand, _, _, _ = validate_stereo_rays(cam_models[prim_cam], uv_a, cam_models[sec_cam], (u_b, v_b))
                        if not ok_ep or p_cand[2] < self.robot.table_z - 0.5 * EPIPOLAR_MAX_GAP_M:
                            continue
                        rays.append(cam_models[sec_cam].ray((u_b, v_b)))
                        focals.append(cam_models[sec_cam].fx)
                        sigma_est = sig_cand
                        accepted = True
                        break
                    if accepted:
                        break

                if len(rays) >= 2:
                    p_w, cov_m2, _, _ = triangulate_rays(rays, focal_px=float(np.mean(focals)))
                    if p_w[2] < self.robot.table_z:
                        p_w = p_w.copy()
                        p_w[2] = float(self.robot.table_z)
                    if sigma_est > 0.5:
                        cov_m2 = cov_m2 * ((sigma_est / 0.5) ** 2)
                else:
                    p_w = pt_seed
                    cov_m2 = np.diag([POS_TOL_M ** 2, POS_TOL_M ** 2, self.robot.arm_len_m ** 2])

                T = np.eye(4, dtype=np.float64)
                T[:3, 3] = p_w
                stride = max(1, len(xs) // 256)
                px_sub = np.column_stack([xs[::stride], ys[::stride]])
                o_c = cam_models[prim_cam].position
                dirs = cam_models[prim_cam].rays(px_sub)
                valid_d = dirs[:, 2] < -1e-4
                if int(np.count_nonzero(valid_d)) >= 4:
                    t_hit = (float(p_w[2]) - float(o_c[2])) / dirs[valid_d, 2]
                    pts_xy = o_c[:2] + t_hit[:, None] * dirs[valid_d, :2]
                    centered = pts_xy - np.mean(pts_xy, axis=0)
                    _, _, vt = np.linalg.svd(centered, full_matrices=False)
                    ax_x = vt[0]
                    ax_y = np.array([-ax_x[1], ax_x[0]], dtype=np.float64)
                    proj_x = centered @ ax_x
                    proj_y = centered @ ax_y
                    lx_est = max(float(np.max(proj_x) - np.min(proj_x)), POS_TOL_M)
                    ly_est = max(float(np.max(proj_y) - np.min(proj_y)), POS_TOL_M)
                    lz_est = max(float(p_w[2]) - float(self.robot.table_z), POS_TOL_M)
                    T[:2, 0] = ax_x
                    T[:2, 1] = ax_y
                    params = {"lx": lx_est, "ly": ly_est, "lz": lz_est}
                else:
                    dist_m = max(float(np.linalg.norm(p_w - o_c)), POS_TOL_M)
                    extent_m = math.sqrt(float(len(xs)) / math.pi) * (dist_m / max(cam_models[prim_cam].fx, 1.0))
                    params = {"lx": max(extent_m, POS_TOL_M), "ly": max(extent_m, POS_TOL_M), "lz": max(extent_m, POS_TOL_M)}
                lx = float(params.get("lx", 0.0))
                ly = float(params.get("ly", 0.0))
                lz = float(params.get("lz", 0.0))
                ax_minor_xy = T[:2, 0] if lx <= ly else T[:2, 1]
                minor_m = min(lx, ly)
                grasp_yaw_r = self._minor_axis_grasp_yaw(ax_minor_xy, arm="right")
                grasp_yaw_l = self._minor_axis_grasp_yaw(ax_minor_xy, arm="left")
                self.graph.nodes[uid] = StereoPoint(
                    uid=uid,
                    xyz=np.asarray(T[:3, 3], dtype=np.float64),
                    T_world=T.copy(),
                    cov_mm=np.sqrt(np.maximum(np.linalg.eigvalsh(cov_m2), 0.0)) * M_TO_MM,
                    params=dict(params),
                )
                nodes_summary[uid] = {
                    "xyz": T[:3, 3].tolist(),
                    "size": [lx, ly, lz],
                    "top_z": float(T[2, 3] + 0.5 * lz),
                    "yaw_rad": float(math.atan2(T[1, 0], T[0, 0])),
                    "grasp_yaw_rad": round(grasp_yaw_r, 4),
                    "grip_yaw_rad": round(grasp_yaw_r, 4),
                    "grasp_yaw_by_arm": {"left": round(grasp_yaw_l, 4), "right": round(grasp_yaw_r, 4)},
                    "minor_mm": round(minor_m * M_TO_MM, 1),
                }
                size_str = f"{int(round(lx * M_TO_MM))}x{int(round(ly * M_TO_MM))}x{int(round(lz * M_TO_MM))}"
                self._record_entity(uid, T[:3, 3].tolist(), size_mm=size_str, top_z=nodes_summary[uid]["top_z"])
                som_markers.append((len(nodes_summary), uid, (int(round(uv_a[0])), int(round(uv_a[1])))))

        md_lines = [
            "| ID | 3D xyz (m) | size_mm | minor_mm | top_z (m) | grasp_deg | yaw_deg |",
            "|---|---|---|---|---|---|---|",
        ]
        for uid_k, info_k in nodes_summary.items():
            xyz_k = info_k["xyz"]
            sz_k = info_k["size"]
            sz_mm = f"{int(round(sz_k[0] * M_TO_MM))}x{int(round(sz_k[1] * M_TO_MM))}x{int(round(sz_k[2] * M_TO_MM))}"
            yaw_deg = math.degrees(float(info_k["yaw_rad"]))
            grasp_deg = math.degrees(float(info_k["grasp_yaw_rad"]))
            md_lines.append(
                f"| {uid_k} | ({xyz_k[0]:+.3f}, {xyz_k[1]:+.3f}, {xyz_k[2]:+.3f}) | {sz_mm} | {info_k['minor_mm']:.0f} | {info_k['top_z']:+.3f} | {grasp_deg:+.1f} | {yaw_deg:+.1f} |"
            )
        digest_md = "\n".join(md_lines)

        if queue_view and som_markers and self.runtime is not None and prim_cam in snap.images:
            vis = snap.images[prim_cam].copy()
            for idx_m, uid_m, (ux, uy) in som_markers:
                cv2.circle(vis, (ux, uy), ZOOM_RETICLE_PX, (0, 245, 255), 2, cv2.LINE_AA)
                cv2.putText(
                    vis,
                    f"{idx_m}:{uid_m}",
                    (max(2, ux + ZOOM_RETICLE_PX), max(14, uy - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    SOM_BADGE_FONT_SCALE,
                    (255, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
            self.runtime.queue_image(vis, f"scan_{prim_cam}", caption=f"scan_scene ({len(som_markers)} objs)")

        return {
            "upserted": list(nodes_summary.keys()),
            "total_nodes": len(nodes_summary),
            "nodes": nodes_summary,
            "digest_md": digest_md,
        }

    def _minor_axis_grasp_yaw(self, ax_minor_xy: np.ndarray, arm: str = "right") -> float:
        """Compute top-down yaw_rad aligning URDF jaw-closing axis (column 1) with `ax_minor_xy`."""
        v = np.asarray(ax_minor_xy, dtype=np.float64).reshape(2)
        nv = float(np.linalg.norm(v))
        if nv <= POS_TOL_M * POS_TOL_M:
            return 0.0
        u = v / nv
        close0 = np.asarray(self.robot.top_down_rotation(arm, yaw_rad=0.0)[:2, 1], dtype=np.float64)
        n0 = float(np.linalg.norm(close0))
        a0 = math.atan2(float(close0[1]), float(close0[0])) if n0 > POS_TOL_M else 0.0
        am = math.atan2(float(u[1]), float(u[0]))
        best_yaw = 0.0
        best_score = -1.0
        for raw in (am - a0, am - a0 + math.pi, a0 - am, a0 - am + math.pi):
            y = (raw + math.pi) % (2.0 * math.pi) - math.pi
            c_vec = np.asarray(self.robot.top_down_rotation(arm, yaw_rad=y)[:2, 1], dtype=np.float64)
            cn = float(np.linalg.norm(c_vec))
            if cn <= POS_TOL_M:
                continue
            align = abs(float(np.dot(c_vec / cn, u)))
            score = align - POS_TOL_M * abs(y)
            if score > best_score:
                best_score = score
                best_yaw = float(y)
        return float(best_yaw)

    def _clean_sam3_mask(
        self,
        snap: Snapshot,
        cam_name: str,
        cam_model: CameraModel,
        *,
        text: str | None = None,
        uv: tuple[float, float] | None = None,
    ) -> np.ndarray | None:
        rgb = snap.images.get(cam_name)
        if rgb is None:
            return None
        arm_mask = self._robot_mask_for(self.robot, cam_name, cam_model, snap)
        if text is not None:
            segs = self.sam3.segment(rgb, text=text, max_masks=4)
        elif uv is not None:
            segs = self.sam3.segment(rgb, points=[uv], max_masks=2)
        else:
            return None
        best_mask: np.ndarray | None = None
        best_score = -1.0
        for seg in segs:
            clean = filter_non_robot_segment(seg.mask, arm_mask, MIN_SEG_AREA_PX)
            if clean is None:
                continue
            if uv is not None:
                h_img, w_img = clean.shape[:2]
                ux = min(max(int(round(uv[0])), 0), max(0, w_img - 1))
                uy = min(max(int(round(uv[1])), 0), max(0, h_img - 1))
                inside = bool(clean[uy, ux])
                ys, xs = np.nonzero(clean)
                d_px = float(math.hypot(float(xs.mean()) - uv[0], float(ys.mean()) - uv[1])) if xs.size else float(w_img + h_img)
                sc = (2.0 if inside else 1.0) - POS_TOL_M * d_px + float(getattr(seg, "score", 0.0))
            else:
                sc = float(getattr(seg, "score", 0.0))
            if sc > best_score:
                best_score = sc
                best_mask = np.asarray(clean, dtype=bool)
        return best_mask

    @staticmethod
    def _mask_interior_uv(mask: np.ndarray) -> tuple[float, float]:
        """Return mask pixel closest to centroid, guaranteed inside foreground mask."""
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            h_m, w_m = mask.shape[:2]
            return (0.5 * float(w_m), 0.5 * float(h_m))
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        idx = int(np.argmin((xs.astype(np.float64) - cx) ** 2 + (ys.astype(np.float64) - cy) ** 2))
        return (float(xs[idx]), float(ys[idx]))

    @staticmethod
    def _mask_keep_points(
        cm_s: CameraModel,
        m_base: np.ndarray,
        pts_cand: np.ndarray,
        dilate_px: int,
    ) -> np.ndarray:
        """Project 3D sample points into a camera mask (optionally dilated) and return boolean in-mask flags."""
        m_s = m_base
        if dilate_px > 0:
            k_sz = 2 * dilate_px + 1
            m_s = cv2.dilate(m_base.astype(np.uint8), np.ones((k_sz, k_sz), dtype=np.uint8)) > 0
        uvs, depths = cm_s.project(pts_cand)
        ui = np.rint(uvs[:, 0]).astype(np.int64)
        vi = np.rint(uvs[:, 1]).astype(np.int64)
        in_b = (
            (depths > MIN_RAY_DEPTH_M)
            & (ui >= 0)
            & (ui < int(cm_s.width))
            & (vi >= 0)
            & (vi < int(cm_s.height))
        )
        ui_c = np.clip(ui, 0, max(0, int(cm_s.width) - 1))
        vi_c = np.clip(vi, 0, max(0, int(cm_s.height) - 1))
        return in_b & m_s[vi_c, ui_c]

    def measure(
        self,
        target: Any,
        *,
        cams: tuple[str, ...] = ("head", "left_wrist", "right_wrist"),
    ) -> _AttrDict:
        """0-step multi-view ray-carved 3D hull giving rim_center_xyz, top_z, size_mm, and minor-axis grasp_yaw_rad."""
        snap, cam_models = self._snap_and_cams()
        xyz_seed: np.ndarray | None = None
        uv_seed_head: tuple[float, float] | None = None
        text_prompt: str | None = None

        if isinstance(target, str):
            t_key = target.strip()
            if t_key in self.graph.nodes:
                xyz_seed = np.asarray(self.graph.nodes[t_key].xyz, dtype=np.float64).reshape(3)
            else:
                text_prompt = t_key
        elif isinstance(target, dict):
            if target.get("xyz") is not None:
                xyz_seed = np.asarray(target["xyz"], dtype=np.float64).reshape(3)
            elif target.get("uv") is not None:
                uv_a = np.asarray(target["uv"], dtype=np.float64).reshape(2)
                uv_seed_head = (float(uv_a[0]), float(uv_a[1]))
            elif target.get("uv_head") is not None:
                uv_a = np.asarray(target["uv_head"], dtype=np.float64).reshape(2)
                uv_seed_head = (float(uv_a[0]), float(uv_a[1]))
        else:
            arr = np.asarray(target, dtype=np.float64).reshape(-1)
            if arr.shape == (3,):
                xyz_seed = arr.copy()
            elif arr.shape == (2,):
                uv_seed_head = (float(arr[0]), float(arr[1]))
            else:
                raise ValueError(f"Unsupported measure target {target!r}")

        avail_cams = [c for c in cams if c in snap.images and c in cam_models]
        if not avail_cams:
            return _AttrDict({
                "ok": False,
                "steps": 0,
                "views_used": [],
                "reason": "no_foreground_mask",
            })

        if xyz_seed is None and uv_seed_head is not None and "head" in cam_models:
            loc = self.locate_3d(uv_seed_head, cam="head", cams=tuple(avail_cams))
            if loc.get("ok") and loc.get("xyz") is not None:
                xyz_seed = np.asarray(loc["xyz"], dtype=np.float64).reshape(3)

        masks_by_cam: dict[str, np.ndarray] = {}
        if text_prompt is not None:
            prim_order = (["head"] if "head" in avail_cams else []) + [c for c in avail_cams if c != "head"]
            prim_found: str | None = None
            for p_cam in prim_order:
                m_p = self._clean_sam3_mask(snap, p_cam, cam_models[p_cam], text=text_prompt)
                if m_p is not None and float(np.count_nonzero(m_p)) >= MIN_SEG_AREA_PX:
                    masks_by_cam[p_cam] = m_p
                    prim_found = p_cam
                    uv_p = self._mask_interior_uv(m_p)
                    loc = self.locate_3d(uv_p, cam=p_cam, cams=tuple(avail_cams))
                    if loc.get("ok") and loc.get("xyz") is not None:
                        xyz_seed = np.asarray(loc["xyz"], dtype=np.float64).reshape(3)
                    break
            if prim_found is not None:
                for cname in avail_cams:
                    if cname == prim_found:
                        continue
                    cm = cam_models[cname]
                    m_c: np.ndarray | None = None
                    if xyz_seed is not None:
                        uv_c = cm.pixel(xyz_seed, in_frame=True)
                        if uv_c is not None:
                            m_c = self._clean_sam3_mask(snap, cname, cm, uv=uv_c)
                    elif xyz_seed is None:
                        m_c = self._clean_sam3_mask(snap, cname, cm, text=text_prompt)
                    if m_c is not None and float(np.count_nonzero(m_c)) >= MIN_SEG_AREA_PX:
                        masks_by_cam[cname] = m_c
        else:
            cam_order = (["head"] if "head" in avail_cams else []) + [c for c in avail_cams if c != "head"]
            for cname in cam_order:
                cm = cam_models[cname]
                uv_c: tuple[float, float] | None = None
                if xyz_seed is not None:
                    uv_c = cm.pixel(xyz_seed, in_frame=True)
                elif cname == "head" and uv_seed_head is not None:
                    uv_c = uv_seed_head
                if uv_c is None:
                    continue
                m_c = self._clean_sam3_mask(snap, cname, cm, uv=uv_c)
                if m_c is not None and float(np.count_nonzero(m_c)) >= MIN_SEG_AREA_PX:
                    masks_by_cam[cname] = m_c
                    if xyz_seed is None and cname == "head":
                        uv_p = self._mask_interior_uv(m_c)
                        loc = self.locate_3d(uv_p, cam="head", cams=tuple(avail_cams))
                        if loc.get("ok") and loc.get("xyz") is not None:
                            xyz_seed = np.asarray(loc["xyz"], dtype=np.float64).reshape(3)

        if not masks_by_cam:
            return _AttrDict({
                "ok": False,
                "steps": 0,
                "views_used": [],
                "reason": "no_foreground_mask",
            })

        if "head" in masks_by_cam:
            prim_cam = "head"
        else:
            prim_cam = max(masks_by_cam.keys(), key=lambda k: int(np.count_nonzero(masks_by_cam[k])))

        m0 = masks_by_cam[prim_cam]
        cm0 = cam_models[prim_cam]
        uv0 = self._mask_interior_uv(m0)
        m0_u8 = (m0.astype(np.uint8) * 255)
        contours, _ = cv2.findContours(m0_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        b_pts = [c.reshape(-1, 2) for c in contours if len(c) > 0]
        uv_boundary = np.concatenate(b_pts, axis=0) if b_pts else np.zeros((0, 2), dtype=np.float64)
        ys_i, xs_i = np.nonzero(m0)
        uv_interior = np.stack([xs_i, ys_i], axis=1).astype(np.float64)
        half_cap = max(1, HULL_MAX_RAYS // 2)
        if len(uv_boundary) > half_cap:
            idx_b = np.linspace(0, len(uv_boundary) - 1, half_cap, dtype=np.int64)
            uv_boundary = uv_boundary[idx_b]
        rem_cap = max(1, HULL_MAX_RAYS - len(uv_boundary))
        if len(uv_interior) > rem_cap:
            idx_i = np.linspace(0, len(uv_interior) - 1, rem_cap, dtype=np.int64)
            uv_interior = uv_interior[idx_i]
        uv_rays = (
            np.concatenate([uv_boundary.astype(np.float64), uv_interior], axis=0)
            if len(uv_boundary)
            else uv_interior
        )
        dirs0 = cm0.rays(uv_rays)
        o_0 = cm0.position
        z_lo = float(self.robot.table_z) - POS_TOL_M
        z_hi = float(self.robot.table_z) + float(self.robot.arm_len_m)

        sec_cams = [c for c in masks_by_cam.keys() if c != prim_cam]
        pts_cand = np.zeros((0, 3), dtype=np.float64)
        if sec_cams and len(dirs0) > 0:
            if xyz_seed is not None:
                d_seed = max(MIN_RAY_DEPTH_M, float(np.linalg.norm(xyz_seed - o_0)))
                half_w = 0.5 * float(self.robot.arm_len_m)
                t_lo_g = max(MIN_RAY_DEPTH_M, d_seed - half_w)
                t_hi_g = min(2.0 * float(self.robot.arm_len_m), d_seed + half_w)
            else:
                t_lo_g = MIN_RAY_DEPTH_M
                t_hi_g = 2.0 * float(self.robot.arm_len_m)
            n_steps = min(HULL_MAX_STEPS, max(16, int(math.ceil((t_hi_g - t_lo_g) / POS_TOL_M))))
            ts = np.linspace(t_lo_g, t_hi_g, n_steps, dtype=np.float64)
            pts_all = o_0[None, None, :] + dirs0[:, None, :] * ts[None, :, None]
            pts_flat = pts_all.reshape(-1, 3)
            z_keep = (pts_flat[:, 2] >= z_lo) & (pts_flat[:, 2] <= z_hi)
            pts_cand = pts_flat[z_keep]

        pts_hull = np.zeros((0, 3), dtype=np.float64)
        views_used_out: list[str] = [prim_cam]

        # Tier 1: All secondary silhouette intersection
        if sec_cams and len(pts_cand) > 0:
            for dilate_px in (0, MASK_DILATE_PX):
                keep_mask = np.ones(len(pts_cand), dtype=bool)
                for sc in sec_cams:
                    keep_mask &= self._mask_keep_points(cam_models[sc], masks_by_cam[sc], pts_cand, dilate_px)
                if int(np.count_nonzero(keep_mask)) >= MAX_TRACKED_ENTITIES:
                    pts_hull = pts_cand[keep_mask]
                    views_used_out = [prim_cam] + list(sec_cams)
                    break

        # Tier 2: Best pairwise 2-camera silhouette intersection
        if len(pts_hull) < MAX_TRACKED_ENTITIES and len(sec_cams) >= 2 and len(pts_cand) > 0:
            best_pair_pts = np.zeros((0, 3), dtype=np.float64)
            best_sc = ""
            for sc in sec_cams:
                for dilate_px in (0, MASK_DILATE_PX):
                    km = self._mask_keep_points(cam_models[sc], masks_by_cam[sc], pts_cand, dilate_px)
                    cnt = int(np.count_nonzero(km))
                    if cnt >= MAX_TRACKED_ENTITIES:
                        if cnt > len(best_pair_pts):
                            best_pair_pts = pts_cand[km]
                            best_sc = sc
                        break
            if len(best_pair_pts) >= MAX_TRACKED_ENTITIES and best_sc:
                pts_hull = best_pair_pts
                views_used_out = [prim_cam, best_sc]

        # Tier 3: Dense RoMaV2 stereo triangulation inside m0
        other_cams = [c for c in avail_cams if c != prim_cam]
        if len(pts_hull) < MAX_TRACKED_ENTITIES and other_cams and len(uv_rays) > 0:
            n_q = min(2 * MAX_TRACKED_ENTITIES, len(uv_rays))
            idx_q = np.linspace(0, len(uv_rays) - 1, n_q, dtype=np.int64)
            queries = {f"q{i}": (float(uv_rays[k, 0]), float(uv_rays[k, 1])) for i, k in enumerate(idx_q)}
            stereo_pts: list[np.ndarray] = []
            stereo_cams: list[str] = []
            for sc in other_cams:
                try:
                    m_res = self.loma.match_pair(snap.images[prim_cam], snap.images[sc], queries)
                except Exception:
                    continue
                q_out = m_res.get("queries") or {}
                if not q_out:
                    continue
                smask = self._robot_mask_for(self.robot, sc, cam_models[sc], snap)
                sc_ok = False
                for qkey, uv_q in queries.items():
                    uv_b_raw = (q_out.get(qkey) or {}).get("uv")
                    if uv_b_raw is None:
                        continue
                    u_b, v_b = float(uv_b_raw[0]), float(uv_b_raw[1])
                    ix_b, iy_b = int(round(u_b)), int(round(v_b))
                    if not (0 <= iy_b < smask.shape[0] and 0 <= ix_b < smask.shape[1]) or smask[iy_b, ix_b]:
                        continue
                    ok_ep, p_w, _, gap_m, _ = validate_stereo_rays(cm0, uv_q, cam_models[sc], (u_b, v_b))
                    if ok_ep and gap_m <= 0.5 * EPIPOLAR_MAX_GAP_M and z_lo <= float(p_w[2]) <= z_hi:
                        stereo_pts.append(p_w)
                        sc_ok = True
                if sc_ok and sc not in stereo_cams:
                    stereo_cams.append(sc)
            if len(stereo_pts) >= MAX_TRACKED_ENTITIES:
                pts_hull = np.asarray(stereo_pts, dtype=np.float64)
                views_used_out = [prim_cam] + stereo_cams

        # Honest single-view abstention (never fabricate 2 mm pancake)
        if len(pts_hull) < MAX_TRACKED_ENTITIES:
            o_p, d_p = cm0.ray(uv0)
            ray_xy: list[float] | None = None
            if abs(float(d_p[2])) > POS_TOL_M:
                t_tbl = (float(self.robot.table_z) - float(o_p[2])) / float(d_p[2])
                if t_tbl > MIN_RAY_DEPTH_M:
                    p_tbl = o_p + t_tbl * d_p
                    ray_xy = [round(float(p_tbl[0]), 5), round(float(p_tbl[1]), 5)]
            return _AttrDict({
                "ok": False,
                "steps": 0,
                "views_used": [prim_cam],
                "prim_cam": prim_cam,
                "prim_uv": [round(float(uv0[0]), 2), round(float(uv0[1]), 2)],
                "uv_head": [round(float(uv0[0]), 2), round(float(uv0[1]), 2)] if prim_cam == "head" else None,
                "ray_table_xy": ray_xy,
                "top_z": None,
                "min_z": None,
                "height_mm": None,
                "size_mm": None,
                "single_view_fallback": False,
                "reason": "single_view_unobservable_depth_call_active_observe_or_wrist_stereo_3d",
                "advisory": "Depth and height_mm are unobservable from a single view; call cad.active_observe(target) or cad.wrist_stereo_3d(arm, uv) for 2-view 3D grounding.",
            })

        p_min = np.min(pts_hull, axis=0)
        p_max = np.max(pts_hull, axis=0)
        balance_xyz = np.mean(pts_hull, axis=0)
        top_z = float(p_max[2])
        min_z = float(p_min[2])
        lz_m = max(POS_TOL_M, top_z - min_z)
        rim_slab_m = min(4.0 * POS_TOL_M, 0.5 * lz_m)
        rim_pts = pts_hull[pts_hull[:, 2] >= (top_z - rim_slab_m)]
        rim_center = np.mean(rim_pts, axis=0) if len(rim_pts) >= 3 else balance_xyz

        xy = pts_hull[:, :2] - balance_xyz[None, :2]
        cov2 = (xy.T @ xy) / max(float(len(xy)), 1.0)
        _, eigvecs = np.linalg.eigh(cov2)
        ax_minor = eigvecs[:, 0]
        ax_major = eigvecs[:, 1]
        proj_maj = xy @ ax_major
        proj_min = xy @ ax_minor
        major_m = max(POS_TOL_M, float(np.max(proj_maj) - np.min(proj_maj)))
        minor_m = max(POS_TOL_M, float(np.max(proj_min) - np.min(proj_min)))
        if minor_m > major_m:
            major_m, minor_m = minor_m, major_m
            ax_major, ax_minor = ax_minor, ax_major

        self._record_entity(
            text_prompt or "measured",
            balance_xyz.tolist(),
            size_mm=f"{round(major_m * M_TO_MM)}x{round(minor_m * M_TO_MM)}x{round(lz_m * M_TO_MM)}",
            top_z=top_z,
        )
        grasp_yaw_r = self._minor_axis_grasp_yaw(ax_minor, arm="right")
        grasp_yaw_l = self._minor_axis_grasp_yaw(ax_minor, arm="left")
        return _AttrDict({
            "ok": True,
            "xyz": [round(float(v), 5) for v in balance_xyz],
            "center_xyz": [round(float(v), 5) for v in balance_xyz],
            "balance_xyz": [round(float(v), 5) for v in balance_xyz],
            "rim_center_xyz": [round(float(v), 5) for v in rim_center],
            "top_z": round(top_z, 5),
            "min_z": round(min_z, 5),
            "size_mm": [round(major_m * M_TO_MM, 1), round(minor_m * M_TO_MM, 1), round(lz_m * M_TO_MM, 1)],
            "major_mm": round(major_m * M_TO_MM, 1),
            "minor_mm": round(minor_m * M_TO_MM, 1),
            "height_mm": round(lz_m * M_TO_MM, 1),
            "grasp_yaw_rad": round(grasp_yaw_r, 4),
            "grip_yaw_rad": round(grasp_yaw_r, 4),
            "grasp_yaw_by_arm": {"left": round(grasp_yaw_l, 4), "right": round(grasp_yaw_r, 4)},
            "minor_axis_xy": [round(float(ax_minor[0]), 4), round(float(ax_minor[1]), 4)],
            "major_axis_xy": [round(float(ax_major[0]), 4), round(float(ax_major[1]), 4)],
            "views_used": views_used_out,
            "n_hull_pts": int(len(pts_hull)),
            "single_view_fallback": False,
            "steps": 0,
            "reason": "",
        })

    @staticmethod
    def track_patch_ncc(
        img_prev: np.ndarray,
        img_next: np.ndarray,
        uv: tuple[float, float] | list[float],
    ) -> _AttrDict:
        """Abstention-safe local patch NCC tracker (zero synthetic drift fallback)."""
        return track_patch_ncc(img_prev, img_next, uv)

    def _resolve_cal_point(
        self,
        cam_models: dict[str, Any],
        c1: str,
        oc: str,
        uv1: Any,
        uv2: Any,
        xyz_in: Any,
    ) -> tuple[bool, np.ndarray | None, dict[str, Any]]:
        if xyz_in is not None:
            p_w = np.asarray(xyz_in, dtype=np.float64).reshape(3)
            return True, p_w, {"source": "explicit_xyz", "observer_cam": oc, "gap_mm": 0.0, "parallax_deg": 0.0}
        if uv1 is not None and uv2 is not None:
            if c1 not in cam_models or oc not in cam_models:
                return False, None, {"reason": "camera_unavailable", "observer_cam": oc}
            ok_ep, p_w, _, gap_m, par_deg = validate_stereo_rays(
                cam_models[c1], (float(uv1[0]), float(uv1[1])), cam_models[oc], (float(uv2[0]), float(uv2[1]))
            )
            if not ok_ep or gap_m > EPIPOLAR_MAX_GAP_M:
                return False, None, {
                    "reason": "epipolar_gap_too_large",
                    "observer_cam": oc,
                    "gap_mm": round(float(gap_m * M_TO_MM), 2) if math.isfinite(gap_m) else None,
                    "parallax_deg": round(float(par_deg), 2),
                }
            return True, np.asarray(p_w, dtype=np.float64).reshape(3), {
                "source": "two_view_triangulation",
                "observer_cam": oc,
                "gap_mm": round(float(gap_m * M_TO_MM), 2),
                "parallax_deg": round(float(par_deg), 2),
            }
        if uv1 is not None:
            loc = self.locate_3d((float(uv1[0]), float(uv1[1])), cam=c1, cams=(c1, oc))
            if not loc.get("ok") or loc.get("xyz") is None:
                return False, None, {"reason": "locate_3d_failed", "observer_cam": oc, "gap_mm": loc.get("gap_mm")}
            return True, np.asarray(loc["xyz"], dtype=np.float64).reshape(3), {
                "source": "loma_triangulation",
                "observer_cam": str(loc.get("matched_cam") or oc),
                "gap_mm": loc.get("gap_mm"),
            }
        return False, None, {"reason": "missing_pixel_or_cached_offset", "observer_cam": oc}

    def calibrate_held_tip(
        self,
        arm: str,
        head_uv: tuple[float, float] | list[float] | None = None,
        obs_uv: tuple[float, float] | list[float] | None = None,
        observer_cam: str | None = None,
        *,
        head_tip_uv: tuple[float, float] | list[float] | None = None,
        obs_tip_uv: tuple[float, float] | list[float] | None = None,
        observer_arm: str | None = None,
        xyz: Any = None,
        cam1: str = "head",
        far_head_uv: Any = None,
        far_obs_uv: Any = None,
        far_xyz: Any = None,
    ) -> _AttrDict:
        """Zero-step triangulation & flange-local binding of held primary (+ optional far) distal feature."""
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        snap, cam_models = self._snap_and_cams()
        other_arm = "right" if arm == "left" else "left"
        if observer_cam is not None:
            oc = str(observer_cam).strip()
        elif observer_arm is not None:
            oa = str(observer_arm).strip()
            oc = oa if oa.endswith("_wrist") else f"{oa}_wrist"
        else:
            oc = f"{other_arm}_wrist"
        c1 = str(cam1 or "head").strip()

        h_uv = head_uv if head_uv is not None else head_tip_uv
        o_uv = obs_uv if obs_uv is not None else obs_tip_uv

        q_arm = np.asarray(snap.arms[arm].joints, dtype=np.float64).reshape(6)
        T_fl = self.robot.fk(arm, q_arm)
        T_gr = self.robot.fk(arm, q_arm, offset_local=self.robot.grasp_offset_xyz)
        p_gr = T_gr[:3, 3]

        ok_p, p_w, meta_p = self._resolve_cal_point(cam_models, c1, oc, h_uv, o_uv, xyz)
        if not ok_p or p_w is None:
            if h_uv is None and o_uv is None and xyz is None and self._held_tip_local.get(arm) is not None:
                cached = self._held_tip_local[arm]
                p_w = T_fl[:3, 3] + T_fl[:3, :3] @ cached
                local_off = cached.copy()
                meta_p = {"source": "se3_propagated", "observer_cam": oc, "gap_mm": 0.0}
            else:
                return _AttrDict({
                    "ok": False,
                    "arm": arm,
                    "frame": "held",
                    "observer_cam": meta_p.get("observer_cam", oc),
                    "gap_mm": meta_p.get("gap_mm"),
                    **({"parallax_deg": meta_p["parallax_deg"]} if "parallax_deg" in meta_p else {}),
                    "tip_xyz": None,
                    "tip_offset_xyz": None,
                    "local_offset_xyz": None,
                    "steps": 0,
                    "reason": str(meta_p.get("reason", "calibration_failed")),
                })
        else:
            local_off = T_fl[:3, :3].T @ (p_w - T_fl[:3, 3])
            self._held_tip_local[arm] = local_off.copy()
            if self.act_engine is not None and hasattr(self.act_engine, "_held_tip_local"):
                self.act_engine._held_tip_local[arm] = local_off.copy()

        p_far_w: np.ndarray | None = None
        far_local: np.ndarray | None = None
        if far_xyz is not None or far_head_uv is not None:
            ok_f, pf_w, _ = self._resolve_cal_point(cam_models, c1, oc, far_head_uv, far_obs_uv, far_xyz)
            if ok_f and pf_w is not None:
                p_far_w = pf_w
                far_local = T_fl[:3, :3].T @ (p_far_w - T_fl[:3, 3])
                self._held_far_local[arm] = far_local.copy()
                if self.act_engine is not None and hasattr(self.act_engine, "_held_far_local"):
                    self.act_engine._held_far_local[arm] = far_local.copy()
        elif self._held_far_local.get(arm) is not None and str(meta_p.get("source")) == "se3_propagated":
            far_local = self._held_far_local[arm].copy()
            p_far_w = T_fl[:3, 3] + T_fl[:3, :3] @ far_local

        ext = self.workspace_field.held_extent.get(arm)
        if isinstance(ext, dict):
            pts_ext = [p_w] + ([p_far_w] if p_far_w is not None else [])
            max_drop = float(ext.get("drop_m", 0.0))
            max_rad = float(ext.get("radius_m", 0.0))
            for pt_e in pts_ext:
                max_drop = max(max_drop, max(0.0, float(p_gr[2] - pt_e[2])))
                max_rad = max(max_rad, float(math.hypot(float(pt_e[0] - p_gr[0]), float(pt_e[1] - p_gr[1]))))
            ext["drop_m"] = round(max_drop, 4)
            ext["radius_m"] = round(max_rad, 4)

        out: dict[str, Any] = {
            "ok": True,
            "arm": arm,
            "frame": "held",
            "observer_cam": str(meta_p.get("observer_cam", oc)),
            "gap_mm": meta_p.get("gap_mm"),
            "tip_xyz": [round(float(v), 5) for v in p_w],
            "tip_offset_xyz": [round(float(v), 5) for v in (p_w - p_gr)],
            "local_offset_xyz": [round(float(v), 5) for v in local_off],
            "held_extent": dict(ext) if isinstance(ext, dict) else None,
            "source": str(meta_p.get("source", "")),
            "steps": 0,
            "reason": "",
        }
        if "parallax_deg" in meta_p:
            out["parallax_deg"] = meta_p["parallax_deg"]
        if p_far_w is not None and far_local is not None:
            v_ax = p_far_w - p_w
            span_m = float(np.linalg.norm(v_ax))
            out["far_xyz"] = [round(float(v), 5) for v in p_far_w]
            out["far_local_offset_xyz"] = [round(float(v), 5) for v in far_local]
            out["span_mm"] = round(span_m * M_TO_MM, 1)
            if span_m > POS_TOL_M:
                u_ax = v_ax / span_m
                out["axis_world"] = [round(float(v), 4) for v in u_ax]
                out["edge_pitch_deg"] = round(math.degrees(math.asin(max(-1.0, min(1.0, abs(float(u_ax[2])))))), 2)
        return _AttrDict(out)

    def zoom(
        self,
        cam: str = "head",
        uv_or_box: Any = None,
        scale: float = 2.0,
        size_px: tuple[int, int] | None = None,
        queue_view: bool = True,
    ) -> _AttrDict:
        """Zero-step conditional ROI crop & zoom on the latest live camera snapshot."""
        snap, _ = self._snap_and_cams()
        if cam not in snap.images:
            return _AttrDict({"ok": False, "cam": cam, "steps": 0, "reason": "camera_unavailable"})
        rgb = np.ascontiguousarray(snap.images[cam][:, :, :3], dtype=np.uint8)
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        sc = max(ZOOM_MIN_SCALE, min(ZOOM_MAX_SCALE, float(scale)))

        focus_uv: tuple[float, float] | None = None
        if uv_or_box is None:
            cx, cy = 0.5 * float(w), 0.5 * float(h)
            hw = max(float(ZOOM_MIN_CROP_PX), 0.5 * float(w) / sc)
            hh = max(float(ZOOM_MIN_CROP_PX), 0.5 * float(h) / sc)
            x0, y0 = int(round(cx - hw)), int(round(cy - hh))
            x1, y1 = int(round(cx + hw)), int(round(cy + hh))
        else:
            arr = np.asarray(uv_or_box, dtype=np.float64).reshape(-1)
            if arr.size == 2:
                cx, cy = float(arr[0]), float(arr[1])
                focus_uv = (cx, cy)
                hw = max(float(ZOOM_MIN_CROP_PX), 0.5 * float(w) / sc)
                hh = max(float(ZOOM_MIN_CROP_PX), 0.5 * float(h) / sc)
                x0, y0 = int(round(cx - hw)), int(round(cy - hh))
                x1, y1 = int(round(cx + hw)), int(round(cy + hh))
            elif arr.size == 4:
                x0, y0, x1, y1 = int(round(arr[0])), int(round(arr[1])), int(round(arr[2])), int(round(arr[3]))
                if x1 < x0:
                    x0, x1 = x1, x0
                if y1 < y0:
                    y0, y1 = y1, y0
            else:
                raise ValueError(f"uv_or_box must have 2 or 4 numbers, got {uv_or_box!r}")

        x0 = max(0, min(w - ZOOM_MIN_CROP_PX, x0))
        y0 = max(0, min(h - ZOOM_MIN_CROP_PX, y0))
        x1 = max(x0 + ZOOM_MIN_CROP_PX, min(w, x1))
        y1 = max(y0 + ZOOM_MIN_CROP_PX, min(h, y1))

        crop = rgb[y0:y1, x0:x1]
        out_w, out_h = (int(size_px[0]), int(size_px[1])) if size_px is not None else (ZOOM_DEFAULT_W_PX, ZOOM_DEFAULT_H_PX)
        interp = cv2.INTER_CUBIC if out_w > crop.shape[1] or out_h > crop.shape[0] else cv2.INTER_AREA
        resized = cv2.resize(crop, (out_w, out_h), interpolation=interp)

        if focus_uv is not None:
            sx = float(out_w) / float(max(1, x1 - x0))
            sy = float(out_h) / float(max(1, y1 - y0))
            px = int(round((focus_uv[0] - float(x0)) * sx))
            py = int(round((focus_uv[1] - float(y0)) * sy))
            if 0 <= px < out_w and 0 <= py < out_h:
                cv2.circle(resized, (px, py), ZOOM_RETICLE_PX, (0, 245, 255), 2, cv2.LINE_AA)

        hdr = np.full((ZOOM_HDR_H_PX, out_w, 3), ZOOM_HDR_BG, dtype=np.uint8)
        cv2.putText(
            hdr,
            f"zoom {cam} [{x0}..{x1}]x[{y0}..{y1}] x{sc:.1f}",
            (6, ZOOM_HDR_H_PX - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            ZOOM_FONT_SCALE,
            (238, 242, 246),
            1,
            cv2.LINE_AA,
        )
        panel = np.vstack([hdr, resized])
        obs_dir = Path(self.runtime.rec.obs_dir)
        obs_dir.mkdir(parents=True, exist_ok=True)
        out_path = obs_dir / f"zoom_{cam}.jpg"
        out_path.write_bytes(encode_jpeg(panel, ZOOM_JPEG_QUALITY))
        if queue_view:
            self.runtime.queue_image(panel, f"zoom_{cam}", caption=f"zoom {cam} [{x0}..{x1}]x[{y0}..{y1}]")

        return _AttrDict({
            "ok": True,
            "cam": cam,
            "box": [x0, y0, x1, y1],
            "scale": round(sc, 2),
            "width": out_w,
            "height": out_h,
            "path": str(out_path),
            "steps": 0,
            "reason": "",
        })

    def _resolve_observe_target(
        self,
        target: Any,
        head_cam: CameraModel,
        snap: Snapshot | None = None,
    ) -> tuple[np.ndarray, tuple[float, float] | None]:
        """Resolve 3D point, 2D head pixel, measure/node dict, or label for active_observe."""
        if isinstance(target, str):
            t_key = target.strip()
            if t_key in self.graph.nodes:
                return self._resolve_observe_target(self.graph.nodes[t_key].xyz, head_cam, snap=snap)
            for ent in reversed(self.last_entities):
                if ent.get("id") == t_key and ent.get("xyz") is not None:
                    return self._resolve_observe_target(ent["xyz"], head_cam, snap=snap)
            if snap is not None and "head" in snap.images:
                m_h = self._clean_sam3_mask(snap, "head", head_cam, text=t_key)
                if m_h is not None and float(np.count_nonzero(m_h)) >= MIN_SEG_AREA_PX:
                    uv0 = self._mask_interior_uv(m_h)
                    return self._resolve_observe_target(uv0, head_cam, snap=snap)
            raise ValueError(f"active_observe target {target!r} not visible or grounded")
        if isinstance(target, dict):
            if target.get("xyz") is not None:
                return self._resolve_observe_target(target["xyz"], head_cam, snap=snap)
            if target.get("uv") is not None:
                return self._resolve_observe_target(target["uv"], head_cam, snap=snap)
            if target.get("uv_head") is not None:
                return self._resolve_observe_target(target["uv_head"], head_cam, snap=snap)
            if target.get("prim_cam", "head") == "head" and target.get("prim_uv") is not None:
                return self._resolve_observe_target(target["prim_uv"], head_cam, snap=snap)
            if target.get("ray_table_xy") is not None:
                xy_t = np.asarray(target["ray_table_xy"], dtype=np.float64).reshape(-1)
                if xy_t.size >= 2:
                    return self._resolve_observe_target(
                        [float(xy_t[0]), float(xy_t[1]), float(self.robot.table_z)], head_cam, snap=snap
                    )
            raise ValueError(f"active_observe dict target missing coordinates: {list(target.keys())}")
        arr = np.asarray(target, dtype=np.float64).reshape(-1)
        if arr.size == 3:
            p_tgt = arr.copy()
            h_uv = head_cam.pixel(p_tgt, in_frame=True)
            return p_tgt, h_uv
        if arr.size == 2:
            h_uv = (float(arr[0]), float(arr[1]))
            r_o, r_d = head_cam.ray(h_uv)
            z_est = float(self.robot.table_z)
            dz = float(r_d[2])
            if abs(dz) <= 1e-6:
                raise ValueError("Head pixel ray parallel to tabletop; pass 3D xyz to active_observe")
            p_tgt = r_o + r_d * max(MIN_RAY_DEPTH_M, (z_est - float(r_o[2])) / dz)
            for _ in range(3):
                t_ray = (z_est - float(r_o[2])) / dz
                if t_ray <= MIN_RAY_DEPTH_M:
                    break
                p_cand = r_o + r_d * t_ray
                p_tgt = p_cand
                if self.workspace_field is not None:
                    z_field = float(self.workspace_field.height_at(float(p_cand[0]), float(p_cand[1])))
                    z_est = max(float(self.robot.table_z), z_field)
            return p_tgt, h_uv
        raise ValueError(f"active_observe expects 3D xyz, 2D head pixel, dict, or label, got shape {arr.shape}")

    @staticmethod
    def _lookat_cam_pose(p_cam: np.ndarray, p_tgt: np.ndarray) -> np.ndarray | None:
        """Build 4x4 Isaac cam-to-world pose (+X right, +Y up, -Z forward toward p_tgt)."""
        fwd = np.asarray(p_tgt, dtype=np.float64) - np.asarray(p_cam, dtype=np.float64)
        fn = float(np.linalg.norm(fwd))
        if fn <= 1e-6:
            return None
        fwd /= fn
        z_cam = -fwd
        ref_up = (
            np.array([0.0, 1.0, 0.0], dtype=np.float64)
            if abs(float(z_cam[2])) >= OBSERVE_UP_DOT_LIMIT
            else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        )
        x_cam = np.cross(ref_up, z_cam)
        xn = float(np.linalg.norm(x_cam))
        if xn <= 1e-6:
            return None
        x_cam /= xn
        y_cam = np.cross(z_cam, x_cam)
        y_cam /= max(float(np.linalg.norm(y_cam)), 1e-9)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.column_stack([x_cam, y_cam, z_cam])
        T[:3, 3] = np.asarray(p_cam, dtype=np.float64)
        return T

    def active_observe(
        self,
        target: Any,
        *,
        observer_arm: str | None = None,
        working_arm: str | None = None,
        dist_m: float | None = None,
        height_m: float | None = None,
        zoom: float = 2.0,
        queue_view: bool = True,
    ) -> _AttrDict:
        """Move the free wrist camera to an unoccluded oblique vantage aimed at target and lock 2-view 3D."""
        if self.runtime is None or self.act_engine is None:
            raise RuntimeError("Episode runtime and act_engine must be bound before calling active_observe")

        snap0, cams0 = self._snap_and_cams()
        if "head" not in cams0:
            return _AttrDict({"ok": False, "status": "UNCERTAIN", "steps": 0, "reason": "head_camera_unavailable"})

        try:
            p_tgt, head_uv = self._resolve_observe_target(target, cams0["head"], snap=snap0)
        except ValueError:
            return _AttrDict({"ok": False, "status": "UNCERTAIN", "steps": 0, "reason": "target_not_resolved"})

        if observer_arm in ARMS:
            oa = str(observer_arm)
        elif working_arm in ARMS:
            oa = "right" if str(working_arm) == "left" else "left"
        else:
            pref = "left" if float(p_tgt[0]) < 0.0 else "right"
            opp = "right" if pref == "left" else "left"
            pref_held = False
            opp_held = False
            if hasattr(self.act_engine, "_jaw_status"):
                pref_held = bool(self.act_engine._jaw_status(snap0, pref)[1])
                opp_held = bool(self.act_engine._jaw_status(snap0, opp)[1])
            oa = opp if (pref_held and not opp_held) else pref

        other_arm = "right" if oa == "left" else "left"
        oc = f"{oa}_wrist"
        if oc not in cams0:
            return _AttrDict({"ok": False, "status": "UNCERTAIN", "observer_arm": oa, "cam": oc, "steps": 0, "reason": "observer_camera_unavailable"})

        sx = -1.0 if oa == "left" else 1.0
        d = max(self.robot.jaw_max_m, self.robot.tip_reach if dist_m is None else float(dist_m))
        h = max(self.robot.jaw_max_m, self.robot.tip_reach if height_m is None else float(height_m))
        d_far = d + float(self.robot.jaw_max_m)
        z_floor = float(self.robot.table_z) + self.robot.grasp_reach
        other_clear = 2.0 * self.robot.jaw_max_m
        p_other = np.asarray(snap0.arms[other_arm].flange[:3, 3], dtype=np.float64)
        p_cur_oa = np.asarray(snap0.arms[oa].flange[:3, 3], dtype=np.float64)
        T_cam_l6_inv = np.linalg.inv(self.robot.T_link6_wrist_cam_isaac)
        w_cam0 = cams0[oc]
        border = OBSERVE_FOV_BORDER_FRAC

        offsets = (
            (sx * d, -d, h),
            (sx * d_far, -0.5 * d, h),
            (sx * d_far, 0.5 * d, h),
            (sx * d, -d_far, h + self.robot.jaw_max_m),
            (0.0, -d_far, h + self.robot.jaw_max_m),
            (-sx * d, -d_far, h + self.robot.jaw_max_m),
        )
        candidates: list[tuple[float, np.ndarray]] = []
        for dx, dy, dz in offsets:
            p_cam = np.array(
                [float(p_tgt[0]) + dx, float(p_tgt[1]) + dy, max(z_floor, float(p_tgt[2]) + dz)],
                dtype=np.float64,
            )
            if float(np.linalg.norm(p_cam - p_other)) < other_clear:
                continue
            T_w_cam = self._lookat_cam_pose(p_cam, p_tgt)
            if T_w_cam is None:
                continue
            T_fl_cand = T_w_cam @ T_cam_l6_inv
            if float(np.linalg.norm(T_fl_cand[:3, 3] - p_other)) < other_clear:
                continue
            cm_virtual = CameraModel(oc, w_cam0.K, T_w_cam, w_cam0.width, w_cam0.height)
            uv_v = cm_virtual.pixel(p_tgt, in_frame=True)
            if uv_v is None:
                continue
            nx = float(uv_v[0]) / float(max(1, w_cam0.width))
            ny = float(uv_v[1]) / float(max(1, w_cam0.height))
            if nx < border or nx > 1.0 - border or ny < border or ny > 1.0 - border:
                continue
            dry = self.act_engine.move_to(oa, T_fl_cand, frame="flange", dry_run=True, capture_views=False)
            if bool(getattr(dry, "ok", False)):
                candidates.append((float(np.linalg.norm(T_fl_cand[:3, 3] - p_cur_oa)), T_fl_cand))

        if not candidates:
            # Fallback oblique top-down wrist orientations around target
            for dx, dy, dz in offsets[:4]:
                v = np.array(
                    [float(p_tgt[0]) + dx, float(p_tgt[1]) + dy, max(z_floor, float(p_tgt[2]) + dz)],
                    dtype=np.float64,
                )
                if float(np.linalg.norm(v - p_other)) < other_clear:
                    continue
                yaw_toward = math.atan2(float(p_tgt[1] - v[1]), float(p_tgt[0] - v[0]))
                for pitch_r in (OBSERVE_PITCH_MID_RAD, OBSERVE_PITCH_LOW_RAD, OBSERVE_PITCH_HIGH_RAD):
                    for yaw_r in (yaw_toward, yaw_toward + sx * GRAZING_MIN_RAD):
                        T_td = self.robot.top_down_pose(oa, v, yaw_rad=yaw_r, pitch_rad=pitch_r)
                        dry = self.act_engine.move_to(oa, T_td, frame="flange", dry_run=True, capture_views=False)
                        if bool(getattr(dry, "ok", False)):
                            candidates.append((float(np.linalg.norm(T_td[:3, 3] - p_cur_oa)), T_td))
                            break
                    if candidates:
                        break

        candidates.sort(key=lambda item: item[0])
        steps_used = 0
        mv_ok = False
        last_reason = "no_clear_vantage"
        for _, T_best in candidates[:OBSERVE_MAX_POOL]:
            rep = self.act_engine.move_to(oa, T_best, frame="flange", capture_views=False, gentle=True)
            steps_used += int(getattr(rep, "steps", 0))
            if bool(getattr(rep, "ok", False)):
                mv_ok = True
                break
            last_reason = str(getattr(rep, "reason", "") or last_reason)

        if not mv_ok:
            return _AttrDict({
                "ok": False,
                "status": "UNCERTAIN",
                "observer_arm": oa,
                "cam": oc,
                "xyz": [round(float(v), 5) for v in p_tgt],
                "gap_mm": None,
                "target_uv": None,
                "head_uv": [round(float(v), 1) for v in head_uv] if head_uv is not None else None,
                "steps": steps_used,
                "reason": last_reason,
            })

        _, cams_after = self._snap_and_cams()
        head_uv_after = cams_after["head"].pixel(p_tgt, in_frame=True) if "head" in cams_after else head_uv
        head_uv_query = head_uv if head_uv is not None else head_uv_after

        loc_res: dict[str, Any] = {}
        if head_uv_query is not None:
            loc_res = dict(self.locate_3d(head_uv_query, cam="head", cams=("head", oc)))

        gap_mm = loc_res.get("gap_mm")
        loc_ok = bool(loc_res.get("ok")) and loc_res.get("xyz") is not None and (
            gap_mm is None or float(gap_mm) <= OBSERVE_MAX_EP_GAP_MM
        )
        xyz_out = loc_res["xyz"] if loc_ok else [round(float(v), 5) for v in p_tgt]
        p_zoom = np.asarray(xyz_out, dtype=np.float64).reshape(3)
        uv_w_after = cams_after[oc].pixel(p_zoom, in_frame=True) if oc in cams_after else None
        if loc_ok and "head" in cams_after:
            h_proj = cams_after["head"].pixel(p_zoom, in_frame=True)
            if h_proj is not None:
                head_uv_after = h_proj
        zres = self.zoom(cam=oc, uv_or_box=uv_w_after, scale=zoom, queue_view=queue_view)
        if loc_ok:
            self._record_entity("active_observe", xyz_out)
        return _AttrDict({
            "ok": True,
            "status": "LOCKED" if loc_ok else "UNCERTAIN",
            "observer_arm": oa,
            "cam": oc,
            "xyz": xyz_out,
            "gap_mm": round(float(gap_mm), 2) if gap_mm is not None else None,
            "target_uv": [round(float(v), 1) for v in uv_w_after] if uv_w_after is not None else None,
            "head_uv": [round(float(v), 1) for v in head_uv_after] if head_uv_after is not None else None,
            "zoom_path": zres.get("path"),
            "steps": steps_used,
            "reason": "",
        })
