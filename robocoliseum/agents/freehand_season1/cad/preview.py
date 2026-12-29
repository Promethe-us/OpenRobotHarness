"""0-step URDF IK, RCM, opposite-arm OBB clearance & multi-candidate numeric scoring (`cad.preview`)."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from core_hw.state import ARMS, Snapshot
from core_hw.urdf_spec import MIN_RAY_DEPTH_M, POS_TOL_M, CameraModel, RobotSpec
from .perceive import M_TO_MM, _AttrDict
from .tx_guard import arm_obb_signed_gap

MAX_PREVIEW_CANDS = 16  # ALG: candidate limit per 0-step preview matching cuRobo goalset cap
PREVIEW_MAX_RENDER = 4  # ALG: maximum candidates rendered into optional collage image
PREVIEW_PANEL_W = 320  # ALG: preview panel width (px)
PREVIEW_PANEL_H = 240  # ALG: preview panel height (px)
PREVIEW_HDR_H = 22  # ALG: dark header strip height on preview panels (px)
PREVIEW_FONT_SCALE = 0.42  # ALG: OpenCV Hershey font scale for preview banner
CROP_PAD_FACTOR = 1.55  # ALG: padding factor around projected stick-figure crop
MIN_CROP_HALF_PX = 64.0  # ALG: minimum half-width crop radius around preview target (px)
MIN_WRIST_PARALLAX_DEG = 10.0  # KIN: minimum viewing angle offset for auto wrist camera selection
DASH_SEG_LEN_PX = 6  # ALG: dashed approach line segment pitch (px)
JPEG_PREVIEW_QUALITY = 90  # SENSOR: JPEG compression quality for preview candidate collage
HDR_BG_VAL = 24  # ALG: dark preview header background intensity
RING_HELD_PX = 5  # ALG: open ring radius for transformed held points (px)
RING_TARGET_PX = 6  # ALG: open reticle radius for target coordinate (px)
MIN_TIP_SAFETY_MM = -2.0  # KIN: negative tabletop clearance threshold (-POS_TOL_M in mm)
ARROW_TIP_FRAC = 0.2  # ALG: OpenCV arrowedLine tip length fraction
SCORE_ROT_WEIGHT = 0.1  # ALG: rotation-to-position tiebreak weight in candidate scoring
CLEARANCE_CAP_MM = 100.0  # KIN: opposite-arm clearance reward saturation radius (mm)
CLEARANCE_REWARD_WEIGHT = 0.1  # ALG: opposite-arm clearance preference weight
COLLISION_PENALTY_SCORE = 1000.0  # ALG: fallback score penalty if OBB gap < 0
PREVIEW_OBSTACLE_SAMPLES = 12  # ALG: swept segment sample count for H_t obstacle precheck

_CYAN_RGB = (0, 245, 255)
_LIME_RGB = (70, 255, 80)
_MAGENTA_RGB = (255, 70, 235)
_RED_RGB = (255, 45, 45)
_TEXT_RGB = (238, 242, 246)
_FAIL_RGB = (255, 110, 110)


def _transform_points(pts: np.ndarray, T_delta: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    return (arr @ T_delta[:3, :3].T) + T_delta[:3, 3]


def _draw_dashed_line(
    img: np.ndarray,
    p0: tuple[int, int],
    p1: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    n_seg = max(1, int(dist / float(DASH_SEG_LEN_PX)))
    for i in range(0, n_seg, 2):
        t0 = float(i) / float(n_seg)
        t1 = min(1.0, float(i + 1) / float(n_seg))
        q0 = (int(round(p0[0] + t0 * dx)), int(round(p0[1] + t0 * dy)))
        q1 = (int(round(p0[0] + t1 * dx)), int(round(p0[1] + t1 * dy)))
        cv2.line(img, q0, q1, color, thickness, cv2.LINE_AA)


class CADPreviewEngine:
    """Zero-step multi-candidate numeric scorer & optional counterfactual visual overlay."""

    def __init__(self, robot: RobotSpec, act: Any):
        self.robot = robot
        self.act = act

    @staticmethod
    def _normalize_candidates(candidates: Any) -> list[tuple[str, Any]]:
        if isinstance(candidates, dict):
            single_keys = ("xyz", "T", "point_xyz", "target_xyz")
            if any(k in candidates for k in single_keys):
                return [("A", candidates)]
            items = list(candidates.items())[:MAX_PREVIEW_CANDS]
            if not items:
                raise ValueError("candidates dict must not be empty")
            return [(str(k), v) for k, v in items]

        try:
            arr = np.asarray(candidates, dtype=np.float64)
            if arr.shape in ((3,), (4, 4)):
                return [("A", candidates)]
        except Exception:
            pass

        if isinstance(candidates, (list, tuple)):
            if not candidates:
                raise ValueError("candidates list must not be empty")
            out: list[tuple[str, Any]] = []
            for idx, item in enumerate(candidates[:MAX_PREVIEW_CANDS]):
                out.append((chr(ord("A") + idx), item))
            return out

        return [("A", candidates)]

    @staticmethod
    def _parse_held_points(held_points: Any) -> tuple[str, list[str], np.ndarray]:
        if held_points is None:
            return "none", [], np.zeros((0, 3), dtype=np.float64)
        if isinstance(held_points, dict):
            names = [str(k) for k in held_points.keys()]
            pts = np.asarray([np.asarray(v, dtype=np.float64).reshape(3) for v in held_points.values()], dtype=np.float64)
            return "dict", names, pts.reshape(-1, 3)
        arr = np.asarray(held_points, dtype=np.float64)
        if arr.shape == (3,):
            return "single", ["pt0"], arr.reshape(1, 3)
        pts = arr.reshape(-1, 3)
        return "list", [f"pt{i}" for i in range(len(pts))], pts

    @staticmethod
    def _format_held_points(kind: str, names: list[str], pts_after: np.ndarray) -> Any:
        if kind == "none":
            return None
        if kind == "single":
            return [round(float(v), 5) for v in pts_after[0]]
        if kind == "list":
            return [[round(float(v), 5) for v in row] for row in pts_after]
        return {nm: [round(float(v), 5) for v in row] for nm, row in zip(names, pts_after)}

    def _arm_clearance_points(self, arm: str, q6: np.ndarray, g_val: float) -> np.ndarray:
        _ = g_val
        poses = self.robot.link_poses_world(arm, q6, gripper=g_val)
        pts: list[np.ndarray] = []
        for lname in ("link4", "link5", "link6"):
            if lname in poses:
                pts.append(poses[lname][:3, 3])
        return np.asarray(pts, dtype=np.float64).reshape(-1, 3)

    def _eval_candidate(
        self,
        *,
        label: str,
        spec: Any,
        arm: str,
        snap: Snapshot,
        q_cur: np.ndarray,
        T_fl_now: np.ndarray,
        q_other: np.ndarray,
        g_other: float,
        other_pts: np.ndarray,
        default_frame: str,
        default_pitch: float,
        default_gap_m: float | None,
        held_pts: np.ndarray,
    ) -> dict[str, Any]:
        g_cur = float(self.act._latched_g(arm, snap))
        gap_req = default_gap_m
        yaw_c = 0.0
        pitch_c = default_pitch
        frame_c = default_frame
        is_rcm = False
        rcm_point_w: np.ndarray | None = None

        if isinstance(spec, dict):
            gap_req = spec.get("gap_m", default_gap_m)
            yaw_c = float(spec.get("yaw_rad", 0.0))
            pitch_c = float(spec.get("pitch_rad", default_pitch))
            frame_c = str(spec.get("frame", default_frame))
            is_rcm = "point_xyz" in spec
            if is_rcm:
                rcm_point_w = np.asarray(spec["point_xyz"], dtype=np.float64).reshape(3)
                p_loc = T_fl_now[:3, :3].T @ (rcm_point_w - T_fl_now[:3, 3])
                p_tgt = (
                    rcm_point_w.copy()
                    if spec.get("target_xyz") is None
                    else np.asarray(spec["target_xyz"], dtype=np.float64).reshape(3)
                )
                if spec.get("target_R") is not None:
                    R_des = np.asarray(spec["target_R"], dtype=np.float64).reshape(3, 3)
                elif spec.get("axis") is not None and abs(float(spec.get("angle_rad", 0.0))) > 1e-9:
                    ax = np.asarray(spec["axis"], dtype=np.float64).reshape(3)
                    ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
                    R_des = Rotation.from_rotvec(ax * float(spec.get("angle_rad", 0.0))).as_matrix() @ T_fl_now[:3, :3]
                else:
                    R_des = T_fl_now[:3, :3].copy()

                T_pt_des = np.eye(4, dtype=np.float64)
                T_pt_des[:3, :3] = R_des
                T_pt_des[:3, 3] = p_tgt
                q_cand, ik_ok, pe, re = self.robot.solve_ik(arm, T_pt_des, q_cur, offset_local=p_loc)
                if not ik_ok:
                    qc, okc, pec, rec = self.robot.solve_ik_position_priority(
                        arm, p_tgt, R_des, q_cur, offset_local=p_loc, max_rot_rad=math.pi / 6
                    )
                    if okc or pec < pe:
                        q_cand, ik_ok, pe, re = qc, okc, pec, rec
                T_fl_cand = self.robot.fk(arm, q_cand).copy()
                p_start_ref = rcm_point_w.copy()
                p_des_ref = p_tgt.copy()
                p_act_ref = T_fl_cand[:3, 3] + T_fl_cand[:3, :3] @ p_loc
                pos_err_mm = float(pe) * M_TO_MM
                rot_err_deg = math.degrees(float(re))
                tip_z = float(self.robot.fk(arm, q_cand, offset_local=self.robot.tip_offset_xyz)[2, 3])
                ok_cand = bool(
                    ik_ok
                    and pe <= 2.0 * POS_TOL_M
                    and float(re) <= math.pi / 6
                    and tip_z >= self.robot.table_z - POS_TOL_M
                )
                reason = "" if ok_cand else ("below_table_floor" if (ik_ok and tip_z < self.robot.table_z - POS_TOL_M) else "ik_unreachable")
                if ok_cand and (abs(float(spec.get("angle_rad", 0.0))) > 1e-9 or spec.get("target_R") is not None):
                    rot_dist = float(np.linalg.norm(Rotation.from_matrix(T_fl_cand[:3, :3] @ T_fl_now[:3, :3].T).as_rotvec()))
                    if rot_dist > math.pi / 90.0:
                        tr = self.act._linear_flange_traj(arm, q_cur, T_fl_cand, 4, offset_vec=p_loc)
                        if tr is None:
                            ok_cand = False
                            reason = "rcm_path_blocked"
            else:
                tgt_val = spec["T"] if "T" in spec else spec["xyz"]
        else:
            tgt_val = spec

        if not is_rcm:
            off_vec = self.act._frame_offset(frame_c, arm)
            arr_t = np.asarray(tgt_val, dtype=np.float64)
            is_pt = arr_t.shape == (3,)
            T0_tgt = (
                self.robot.top_down_pose(arm, arr_t, yaw_rad=yaw_c, pitch_rad=pitch_c)
                if is_pt
                else arr_t.reshape(4, 4)
            )
            p_des_ref = T0_tgt[:3, 3].copy()
            p_start_ref = T_fl_now[:3, 3] + T_fl_now[:3, :3] @ off_vec
            T_fl_cand, q_cand, ik_ok = self.act._resolve_target_flange_pose(
                arm, tgt_val, q_cur, yaw_rad=yaw_c, pitch_rad=pitch_c, frame=frame_c
            )
            T_fl_cand = self.robot.fk(arm, q_cand).copy()
            p_act_ref = T_fl_cand[:3, 3] + T_fl_cand[:3, :3] @ off_vec
            wild, wild_err_m, rot_err_deg = self.act._is_wild_unreachable(arm, q_cand, T0_tgt, off_vec, is_pt, ik_ok)
            pos_err_mm = (
                wild_err_m * M_TO_MM
                if wild
                else float(np.linalg.norm(p_act_ref - p_des_ref)) * M_TO_MM
            )
            tip_z = float(self.robot.fk(arm, q_cand, offset_local=self.robot.tip_offset_xyz)[2, 3])
            below_floor = bool(tip_z < self.robot.table_z - POS_TOL_M)
            ok_cand = bool(ik_ok and not wild and not below_floor)
            reason = "" if ok_cand else ("below_table_floor" if (ik_ok and not wild and below_floor) else "ik_unreachable")

        g_cand = self.robot.opening_for_gap(float(gap_req)) if gap_req is not None else g_cur
        jaw_gap = float(gap_req) if gap_req is not None else float(self.act._jaw_status(snap, arm)[0])
        cand_pts = self._arm_clearance_points(arm, q_cand, g_cand)
        dists_m = np.linalg.norm(cand_pts[:, None, :] - other_pts[None, :, :], axis=2)
        inter_arm_dist_mm = float(np.min(dists_m)) * M_TO_MM
        ql = q_cand if arm == "left" else q_other
        qr = q_cand if arm == "right" else q_other
        gl = g_cand if arm == "left" else g_other
        gr = g_cand if arm == "right" else g_other
        obb_gap_m = arm_obb_signed_gap(self.robot, ql, gl, qr, gr, include_fingers=False)
        if ok_cand and obb_gap_m < 0.0:
            ok_cand = False
            reason = "collision_precheck"
        ws_field = getattr(getattr(self.act, "perceive", None), "workspace_field", None)
        if ok_cand and ws_field is not None and ws_field.has_obstacles():
            p_start_fl = T_fl_now[:3, 3].copy()
            p_act_fl = T_fl_cand[:3, 3].copy()
            held_drop, held_rad = ws_field.get_held_extent(arm)
            seg_pts = np.array(
                [
                    (1.0 - float(k) / float(PREVIEW_OBSTACLE_SAMPLES)) * p_start_fl
                    + (float(k) / float(PREVIEW_OBSTACLE_SAMPLES)) * p_act_fl
                    for k in range(PREVIEW_OBSTACLE_SAMPLES + 1)
                ],
                dtype=np.float64,
            )
            collides, _, _ = ws_field.check_trajectory_collision(
                seg_pts,
                p_start_fl,
                p_act_fl,
                held_drop_m=held_drop,
                held_radius_m=held_rad,
            )
            if collides:
                ok_cand = False
                reason = "workspace_obstacle_collision"
        tip_clearance_mm = (tip_z - self.robot.table_z) * M_TO_MM

        T_delta = T_fl_cand @ np.linalg.inv(T_fl_now)
        held_after = _transform_points(held_pts, T_delta) if len(held_pts) > 0 else np.zeros((0, 3), dtype=np.float64)

        score = (
            pos_err_mm
            + SCORE_ROT_WEIGHT * rot_err_deg
            - CLEARANCE_REWARD_WEIGHT * min(inter_arm_dist_mm, CLEARANCE_CAP_MM)
            + (COLLISION_PENALTY_SCORE if not ok_cand else 0.0)
        )

        return {
            "label": label,
            "ok": ok_cand,
            "reason": reason,
            "score": round(float(score), 3),
            "pos_err_mm": round(float(pos_err_mm), 2),
            "rot_err_deg": round(float(rot_err_deg), 2),
            "tip_clearance_mm": round(float(tip_clearance_mm), 2),
            "inter_arm_dist_mm": round(float(inter_arm_dist_mm), 2),
            "obb_gap_mm": round(float(obb_gap_m * M_TO_MM), 2),
            "jaw_gap_m": round(float(jaw_gap), 4),
            "held_after_arr": held_after,
            "T_fl_cand": T_fl_cand,
            "p_start_ref": p_start_ref,
            "p_des_ref": p_des_ref,
            "p_act_ref": p_act_ref,
        }

    def _select_views(
        self,
        cams_req: tuple[str, ...],
        arm: str,
        snap: Snapshot,
        cam_models: dict[str, CameraModel],
        p_focus: np.ndarray,
    ) -> list[str]:
        selected: list[str] = []
        head_dir = cam_models["head"].axis if "head" in cam_models else np.array([0.0, 0.0, -1.0])
        for req in cams_req:
            if len(selected) >= 2:
                break
            if req == "auto_wrist":
                other_w = "left_wrist" if arm == "right" else "right_wrist"
                own_w = f"{arm}_wrist"
                best_w: str | None = None
                best_score = -1.0
                for wc in (other_w, own_w):
                    if wc not in snap.images or wc not in cam_models or wc in selected:
                        continue
                    cm = cam_models[wc]
                    uv = cm.pixel(p_focus, in_frame=True)
                    depth = float(np.dot(p_focus - cm.position, cm.axis))
                    if depth <= MIN_RAY_DEPTH_M:
                        continue
                    cos_a = max(-1.0, min(1.0, float(np.dot(cm.axis, head_dir))))
                    par_deg = math.degrees(math.acos(cos_a))
                    in_bonus = 2.0 if uv is not None else 0.0
                    pref_bonus = 1.0 if wc == other_w else 0.0
                    par_bonus = 1.0 if par_deg >= MIN_WRIST_PARALLAX_DEG else 0.0
                    sc = in_bonus + pref_bonus + par_bonus
                    if sc > best_score:
                        best_score = sc
                        best_w = wc
                if best_w is not None:
                    selected.append(best_w)
            elif req in snap.images and req in cam_models and req not in selected:
                selected.append(req)
        if not selected and "head" in snap.images and "head" in cam_models:
            selected.append("head")
        return selected

    def _render_candidate_tile(
        self,
        rgb: np.ndarray,
        cam: CameraModel,
        ev: dict[str, Any],
        held_kind: str,
    ) -> np.ndarray:
        T_fl = ev["T_fl_cand"]
        half_j = max(0.5 * float(ev["jaw_gap_m"]), POS_TOL_M)
        tip_x = self.robot.tip_reach
        wrist_x = float(getattr(self.robot, "finger_base_x", self.robot.grasp_reach))
        jaw_pts_loc = np.array(
            [
                [tip_x, half_j, 0.0],
                [wrist_x, half_j, 0.0],
                [wrist_x, -half_j, 0.0],
                [tip_x, -half_j, 0.0],
            ],
            dtype=np.float64,
        )
        jaw_pts_w = _transform_points(jaw_pts_loc, T_fl)
        held_after = ev["held_after_arr"]

        world_pts = [ev["p_des_ref"].reshape(1, 3), ev["p_act_ref"].reshape(1, 3), jaw_pts_w]
        if len(held_after) > 0:
            world_pts.append(held_after)
        stack_w = np.vstack(world_pts)
        uv_all, d_all = cam.project(stack_w)
        valid_uv = uv_all[d_all > MIN_RAY_DEPTH_M]
        if len(valid_uv) == 0:
            valid_uv = np.array([[0.5 * float(cam.width), 0.5 * float(cam.height)]], dtype=np.float64)

        umin, vmin = float(np.min(valid_uv[:, 0])), float(np.min(valid_uv[:, 1]))
        umax, vmax = float(np.max(valid_uv[:, 0])), float(np.max(valid_uv[:, 1]))
        uc = 0.5 * (umin + umax)
        vc = 0.5 * (vmin + vmax)
        half_w = max(MIN_CROP_HALF_PX, 0.5 * CROP_PAD_FACTOR * max(umax - umin, (vmax - vmin) * (PREVIEW_PANEL_W / float(PREVIEW_PANEL_H))))
        half_h = half_w * (PREVIEW_PANEL_H / float(PREVIEW_PANEL_W))
        x0 = max(0, int(round(uc - half_w)))
        y0 = max(0, int(round(vc - half_h)))
        x1 = min(cam.width, int(round(uc + half_w)))
        y1 = min(cam.height, int(round(vc + half_h)))
        if x1 - x0 < 8 or y1 - y0 < 8:
            x0, y0, x1, y1 = 0, 0, cam.width, cam.height

        crop = rgb[y0:y1, x0:x1, :3]
        tile = cv2.resize(crop, (PREVIEW_PANEL_W, PREVIEW_PANEL_H), interpolation=cv2.INTER_AREA)
        sx = PREVIEW_PANEL_W / float(max(1, x1 - x0))
        sy = PREVIEW_PANEL_H / float(max(1, y1 - y0))

        def _to_px(pt_w: np.ndarray) -> tuple[int, int] | None:
            uv_p = cam.pixel(pt_w, in_frame=False)
            if uv_p is None:
                return None
            return (int(round((uv_p[0] - x0) * sx)), int(round((uv_p[1] - y0) * sy)))

        p_st = _to_px(ev["p_start_ref"])
        p_ac = _to_px(ev["p_act_ref"])
        if p_st is not None and p_ac is not None:
            _draw_dashed_line(tile, p_st, p_ac, _LIME_RGB, 1)
            cv2.arrowedLine(tile, p_st, p_ac, _LIME_RGB, 1, cv2.LINE_AA, tipLength=ARROW_TIP_FRAC)

        jaw_px = [_to_px(pt) for pt in jaw_pts_w]
        if all(p is not None for p in jaw_px):
            poly = np.asarray(jaw_px, dtype=np.int32)
            cv2.polylines(tile, [poly], False, _CYAN_RGB, 2, cv2.LINE_AA)

        if len(held_after) > 0:
            hp_px = [p for p in (_to_px(row) for row in held_after) if p is not None]
            if len(hp_px) >= 2:
                closed = held_kind in ("dict", "list") and len(hp_px) >= 3
                cv2.polylines(tile, [np.asarray(hp_px, dtype=np.int32)], closed, _MAGENTA_RGB, 2, cv2.LINE_AA)
            for p_h in hp_px:
                cv2.circle(tile, p_h, RING_HELD_PX, _MAGENTA_RGB, 2, cv2.LINE_AA)

        p_tg = _to_px(ev["p_des_ref"])
        if p_tg is not None:
            cv2.circle(tile, p_tg, RING_TARGET_PX, _RED_RGB, 2, cv2.LINE_AA)

        hdr = np.full((PREVIEW_HDR_H, PREVIEW_PANEL_W, 3), HDR_BG_VAL, dtype=np.uint8)
        if ev["ok"]:
            title = f"{ev['label']} | err {ev['pos_err_mm']:.1f}mm | arm {ev['inter_arm_dist_mm']:.0f}mm"
            col_t = _TEXT_RGB
        else:
            title = f"{ev['label']} [{ev['reason'] or 'IK_FAIL'}]"
            col_t = _FAIL_RGB
        cv2.putText(
            hdr,
            title,
            (6, PREVIEW_HDR_H - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            PREVIEW_FONT_SCALE,
            col_t,
            1,
            cv2.LINE_AA,
        )
        return np.vstack([hdr, tile])

    def preview(
        self,
        arm: str,
        candidates: Any,
        *,
        held_points: Any = None,
        frame: str = "grasp",
        pitch_rad: float = math.pi * 0.5,
        gap_m: float | None = None,
        cams: tuple[str, ...] = ("head", "auto_wrist"),
        queue_views: bool = False,
    ) -> _AttrDict:
        """Evaluate 1..6 pose/RCM candidates in 0 sim steps with numeric scoring & optional visual collage."""
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if self.act.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")

        snap = self.act.runtime.latest_snapshot()
        q_cur = self.act._clamp_q(snap.arms[arm].joints)
        T_fl_now = self.robot.fk(arm, q_cur)
        other_arm = "right" if arm == "left" else "left"
        q_other = self.act._clamp_q(snap.arms[other_arm].joints)
        g_other = float(self.act._latched_g(other_arm, snap))
        other_pts = self._arm_clearance_points(other_arm, q_other, g_other)

        held_kind, held_names, held_arr = self._parse_held_points(held_points)
        cand_specs = self._normalize_candidates(candidates)
        evaluated: list[dict[str, Any]] = []
        cand_out: dict[str, _AttrDict] = {}

        for label, spec in cand_specs:
            ev = self._eval_candidate(
                label=label,
                spec=spec,
                arm=arm,
                snap=snap,
                q_cur=q_cur,
                T_fl_now=T_fl_now,
                q_other=q_other,
                g_other=g_other,
                other_pts=other_pts,
                default_frame=frame,
                default_pitch=float(pitch_rad),
                default_gap_m=gap_m,
                held_pts=held_arr,
            )
            evaluated.append(ev)
            cand_out[label] = _AttrDict({
                "ok": bool(ev["ok"]),
                "reason": str(ev["reason"]),
                "score": ev["score"],
                "pos_err_mm": ev["pos_err_mm"],
                "rot_err_deg": ev["rot_err_deg"],
                "tip_clearance_mm": ev["tip_clearance_mm"],
                "inter_arm_dist_mm": ev["inter_arm_dist_mm"],
                "obb_gap_mm": ev["obb_gap_mm"],
                "held_points_after": self._format_held_points(held_kind, held_names, ev["held_after_arr"]),
            })

        viable = [ev for ev in evaluated if ev["ok"] and ev["tip_clearance_mm"] >= MIN_TIP_SAFETY_MM]
        pool = viable if viable else [ev for ev in evaluated if ev["ok"]]
        if pool:
            best_ev = min(pool, key=lambda e: e["score"])
            best_label: str | None = best_ev["label"]
        else:
            best_label = None

        preview_path: str | None = None
        if queue_views:
            cam_models = self.robot.cameras_for(snap)
            focus_ev = next((e for e in evaluated if e["label"] == best_label), evaluated[0])
            view_cams = self._select_views(cams, arm, snap, cam_models, focus_ev["p_des_ref"])
            render_evs = evaluated[:PREVIEW_MAX_RENDER]
            rows = [
                cv2.hconcat([self._render_candidate_tile(snap.images[cn], cam_models[cn], ev, held_kind) for ev in render_evs])
                for cn in view_cams
            ]
            if rows:
                collage = cv2.vconcat(rows) if len(rows) > 1 else rows[0]
                obs_dir = Path(os.environ.get("OBS_DIR") or self.act.runtime.rec.obs_dir)
                obs_dir.mkdir(parents=True, exist_ok=True)
                out_p = obs_dir / "preview_candidates.jpg"
                bgr = cv2.cvtColor(collage, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(out_p), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_PREVIEW_QUALITY])
                self.act.runtime.queue_image(collage, "preview", caption=f"preview arm={arm} cams={','.join(view_cams)}")
                preview_path = str(out_p)

        return _AttrDict({
            "ok": best_label is not None,
            "best_label": best_label,
            "candidates": _AttrDict(cand_out),
            "preview_path": preview_path,
            "steps": 0,
        })
