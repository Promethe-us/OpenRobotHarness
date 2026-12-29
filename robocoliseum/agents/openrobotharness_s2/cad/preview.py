"""Zero-dispatch multi-candidate IK, collision, and visual collage preview engine for Season II."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..core_hw.state import ARMS, Snapshot, canon_cam_name
from ..core_hw.urdf_spec import MIN_DEPTH_M, CameraModel, RobotSpec
from .tx_guard import arm_obb_signed_gap
from .workspace_field import _is_blank_rgb, draw_dex_hand_overlay, render_depth_relief_rgb

PREVIEW_PANEL_W = 360
PREVIEW_PANEL_H = 270
PREVIEW_HDR_H = 22
PREVIEW_MAX_RENDER = 4
MIN_TIP_SAFETY_MM = -5.0
OBSTACLE_SAMPLES = 8


class _AttrDict(dict):
    def __getattr__(self, k: str) -> Any:
        try:
            return self[k]
        except KeyError as exc:
            raise AttributeError(k) from exc


class CADPreviewEngine:
    """Evaluates candidate target poses via IK + inter-arm clearance + H_t(x,y) without stepping sim."""

    def __init__(self, robot: RobotSpec, act_engine: Any):
        self.robot = robot
        self.act = act_engine

    @staticmethod
    def _normalize_candidates(candidates: Any) -> list[tuple[str, Any]]:
        if isinstance(candidates, dict):
            if any(k in candidates for k in ("xyz", "T", "pose", "point_xyz")):
                return [("c0", candidates)]
            return [(str(k), v) for k, v in candidates.items()][:6]
        if isinstance(candidates, (list, tuple, np.ndarray)):
            if isinstance(candidates, np.ndarray):
                if (candidates.ndim == 1 and candidates.size == 3) or candidates.shape == (4, 4):
                    return [("c0", candidates)]
            elif len(candidates) == 3 and all(isinstance(x, (int, float, np.integer, np.floating)) for x in candidates):
                return [("c0", candidates)]
            elif (
                len(candidates) == 4
                and all(isinstance(r, (list, tuple, np.ndarray)) and np.shape(r) == (4,) for r in candidates)
            ):
                return [("c0", candidates)]
            return [(f"c{i}", v) for i, v in enumerate(candidates)][:6]
        return [("c0", candidates)]

    @staticmethod
    def _parse_held_points(held_points: Any) -> list[tuple[str, np.ndarray]]:
        if held_points is None:
            return []
        if isinstance(held_points, dict):
            return [(str(k), np.asarray(v, dtype=np.float64).reshape(3)) for k, v in held_points.items()]
        arr = np.asarray(held_points, dtype=np.float64)
        if arr.size == 0:
            return []
        if arr.ndim == 1 and arr.size == 3:
            return [("h0", arr.reshape(3))]
        pts = arr.reshape(-1, 3)
        return [(f"h{i}", pts[i]) for i in range(pts.shape[0])]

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
        default_frame: str,
        default_pitch: float | None,
        default_approach: str,
        default_free_roll: bool,
        default_gap_m: float | None,
        held_pts: list[tuple[str, np.ndarray]],
        default_yaw: float | None = None,
        default_allow_yaw_flip: bool | None = None,
    ) -> dict[str, Any]:
        g_cur = float(snap.arms[arm].grip)
        gap_req = default_gap_m
        yaw_c: float | None = default_yaw
        pitch_c: float | None = default_pitch
        app_c = default_approach
        free_c = default_free_roll
        align_c = None
        frame_c = default_frame
        allow_flip_c: bool | None = default_allow_yaw_flip

        if isinstance(spec, dict):
            gap_req = spec.get("gap_m", default_gap_m)
            if spec.get("yaw_rad") is not None:
                yaw_c = float(spec["yaw_rad"])
            if spec.get("pitch_rad") is not None:
                pitch_c = float(spec["pitch_rad"])
            app_c = str(spec.get("approach", default_approach))
            free_c = bool(spec.get("free_roll", default_free_roll))
            align_c = spec.get("align_axis")
            frame_c = str(spec.get("frame", default_frame))
            if spec.get("allow_yaw_flip") is not None:
                allow_flip_c = bool(spec["allow_yaw_flip"])
            tgt_val = next(spec[k] for k in ("T", "pose", "xyz", "point_xyz") if k in spec)
        else:
            tgt_val = spec

        hand_c = snap.arms[arm].raw_effector
        if isinstance(spec, dict):
            requested = self.act._resolve_eff_target(
                arm, snap, hand=spec.get("hand"), grip=spec.get("grip"), gap_m=gap_req,
            )
            if requested is not None:
                hand_c = requested
                g_cur = self.robot.wire_to_open_frac(arm, requested)
                gap_req = None
        off_vec = self.act._frame_offset(frame_c, arm, snap=snap, hand_q=hand_c)
        arr_t = np.asarray(tgt_val, dtype=np.float64)
        is_pt = arr_t.shape == (3,)
        if is_pt:
            p_des_ref = arr_t.copy()
            q_cand, T_fl_cand, ik_ok, pe, re, chosen_p_deg, chosen_y_deg = self.robot.solve_ik_adaptive(
                arm,
                p_des_ref,
                q_cur,
                offset_local=off_vec,
                yaw_rad=yaw_c,
                pitch_rad=pitch_c,
                approach=app_c,
                free_roll=free_c,
                align_axis=align_c,
                allow_yaw_flip=allow_flip_c,
            )
        else:
            T0_tgt = arr_t.reshape(4, 4)
            p_des_ref = T0_tgt[:3, 3].copy()
            q_cand, ik_ok, pe, re = self.robot.solve_ik(arm, T0_tgt, q_cur, offset_local=off_vec)
            if not ik_ok:
                qc, okc, pec, rec = self.robot.solve_ik_position_priority(
                    arm, p_des_ref, T0_tgt[:3, :3], q_cur, offset_local=off_vec, max_rot_rad=math.pi / 4
                )
                if okc or pec < pe:
                    q_cand, ik_ok, pe, re = qc, okc, pec, rec
            T_fl_cand = self.robot.fk(arm, q_cand)
            chosen_p_deg, chosen_y_deg = 0.0, 0.0

        p_start_ref = T_fl_now[:3, 3] + T_fl_now[:3, :3] @ self.act._frame_offset(frame_c, arm, snap=snap)
        p_act_ref = T_fl_cand[:3, 3] + T_fl_cand[:3, :3] @ off_vec
        pos_err_mm = float(np.linalg.norm(p_act_ref - p_des_ref)) * 1000.0
        rot_err_deg = math.degrees(float(re))
        tip_z = float(self.robot.fk(arm, q_cand, offset_local=self.robot.tip_offset_xyz)[2, 3])
        if self.robot.cfg_spec.is_dex_hand:
            tips = self.robot.finger_tips_fk(arm, q_cand, hand_c)
            tip_z = min((float(p[2]) for p in tips.values()), default=tip_z)
        below_floor = bool(tip_z < self.robot.table_z - 0.015)

        held_out: dict[str, list[float]] = {}
        held_min_z: float | None = None
        if held_pts:
            T_rel = T_fl_cand @ np.linalg.inv(T_fl_now)
            R_rel = T_rel[:3, :3]
            t_rel = T_rel[:3, 3]
            for hname, hpt in held_pts:
                p_tr = R_rel @ hpt + t_rel
                held_out[hname] = [round(float(x), 4) for x in p_tr]
                hz = float(p_tr[2])
                held_min_z = hz if held_min_z is None else min(held_min_z, hz)
            if held_min_z is not None and held_min_z < self.robot.table_z - 0.015:
                below_floor = True

        ok_cand = bool(ik_ok and pos_err_mm <= 15.0 and not below_floor)
        reason = "" if ok_cand else ("below_table_floor" if (ik_ok and below_floor) else "ik_unreachable")

        g_cand = self.robot.open_frac_for_gap(float(gap_req)) if gap_req is not None else g_cur
        ql = q_cand if arm == "left" else q_other
        qr = q_cand if arm == "right" else q_other
        gl = g_cand if arm == "left" else g_other
        gr = g_cand if arm == "right" else g_other
        obb_gap_m = arm_obb_signed_gap(
            self.robot,
            ql,
            gl,
            qr,
            gr,
            include_fingers=bool(self.robot.cfg_spec.is_dex_hand),
            q_hand_left=hand_c if arm == "left" else snap.arms["left"].raw_effector,
            q_hand_right=hand_c if arm == "right" else snap.arms["right"].raw_effector,
        )
        min_gap_req = 0.010 if self.robot.cfg_spec.is_dex_hand else 0.0
        if ok_cand and obb_gap_m < min_gap_req:
            ok_cand = False
            reason = "collision_precheck"

        ws_field = getattr(getattr(self.act, "perceive", None), "workspace_field", None)
        portal_needed = False
        if ok_cand and ws_field is not None and ws_field.has_obstacles():
            p_start_fl = T_fl_now[:3, 3].copy()
            p_act_fl = T_fl_cand[:3, 3].copy()
            held_drop, held_rad = ws_field.get_held_extent(arm)
            seg_pts = np.array(
                [(1.0 - float(k) / OBSTACLE_SAMPLES) * p_start_fl + (float(k) / OBSTACLE_SAMPLES) * p_act_fl for k in range(OBSTACLE_SAMPLES + 1)],
                dtype=np.float64,
            )
            collides, _, _ = ws_field.check_trajectory_collision(
                seg_pts, p_start_fl, p_act_fl, held_drop_m=held_drop, held_radius_m=held_rad
            )
            portal_needed = bool(collides)

        tip_clearance_mm = (tip_z - self.robot.table_z) * 1000.0
        if held_min_z is not None:
            tip_clearance_mm = min(tip_clearance_mm, (held_min_z - self.robot.table_z) * 1000.0)
        score = pos_err_mm + 0.1 * rot_err_deg - 0.1 * min(obb_gap_m * 1000.0, 200.0) + (5.0 if portal_needed else 0.0) + (500.0 if not ok_cand else 0.0)
        return {
            "label": label,
            "ok": ok_cand,
            "reason": reason,
            "portal_needed": portal_needed,
            "score": round(float(score), 3),
            "pos_err_mm": round(float(pos_err_mm), 2),
            "rot_err_deg": round(float(rot_err_deg), 2),
            "tip_clearance_mm": round(float(tip_clearance_mm), 2),
            "obb_gap_mm": round(float(obb_gap_m * 1000.0), 2),
            "held_points": held_out,
            "p_start_ref": p_start_ref,
            "p_des_ref": p_des_ref,
            "p_act_ref": p_act_ref,
            "T_fl_cand": T_fl_cand,
            "q_cand": q_cand,
            "hand_cand": hand_c,
            "g_cand": g_cand,
        }

    def preview(
        self,
        arm: str,
        candidates: Any,
        *,
        frame: str = "grasp",
        yaw_rad: float | None = None,
        pitch_rad: float | None = None,
        approach: str = "auto",
        free_roll: bool = False,
        allow_yaw_flip: bool | None = None,
        gap_m: float | None = None,
        grip: Any = None,
        hand: Any = None,
        cams: tuple[str, ...] = ("head", "auto_wrist"),
        queue_views: bool = False,
        held_points: Any = None,
    ) -> _AttrDict:
        """Evaluate 1..6 candidates in 0 dispatches with optional calibrated visual overlay."""
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if self.act.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")

        snap = self.act.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap)
        q_cur = self.robot.clamp_q(arm, snap.arms[arm].joints)
        T_fl_now = self.robot.fk(arm, q_cur)
        other_arm = "right" if arm == "left" else "left"
        q_other = self.robot.clamp_q(other_arm, snap.arms[other_arm].joints)
        g_other = float(snap.arms[other_arm].grip)
        held_pts = self._parse_held_points(held_points)

        cand_specs = self._normalize_candidates(candidates)
        evaluated: list[dict[str, Any]] = []
        cand_out: dict[str, _AttrDict] = {}
        for label, spec in cand_specs:
            if grip is not None or hand is not None:
                spec = dict(spec) if isinstance(spec, dict) else {"xyz": spec}
                if not any(k in spec for k in ("hand", "grip", "gap_m")):
                    spec.update(hand=hand, grip=grip)
            ev = self._eval_candidate(
                label=label,
                spec=spec,
                arm=arm,
                snap=snap,
                q_cur=q_cur,
                T_fl_now=T_fl_now,
                q_other=q_other,
                g_other=g_other,
                default_frame=frame,
                default_pitch=(float(pitch_rad) if pitch_rad is not None else None),
                default_approach=approach,
                default_free_roll=free_roll,
                default_gap_m=gap_m,
                held_pts=held_pts,
                default_yaw=(float(yaw_rad) if yaw_rad is not None else None),
                default_allow_yaw_flip=allow_yaw_flip,
            )
            evaluated.append(ev)
            cand_out[label] = _AttrDict(
                {
                    "ok": bool(ev["ok"]),
                    "reason": str(ev["reason"]),
                    "portal_needed": bool(ev.get("portal_needed", False)),
                    "score": ev["score"],
                    "pos_err_mm": ev["pos_err_mm"],
                    "rot_err_deg": ev["rot_err_deg"],
                    "tip_clearance_mm": ev["tip_clearance_mm"] if self.robot.measured_table_z is not None else None,
                    "obb_gap_mm": ev["obb_gap_mm"],
                    "held_points": ev["held_points"],
                }
            )

        viable = [ev for ev in evaluated if ev["ok"] and ev["tip_clearance_mm"] >= MIN_TIP_SAFETY_MM]
        pool = viable if viable else [ev for ev in evaluated if ev["ok"]]
        best_label: str | None = min(pool, key=lambda e: e["score"])["label"] if pool else None

        preview_path: str | None = None
        if queue_views and evaluated:
            if "cameras_for" in getattr(self.robot, "__dict__", {}) or not hasattr(self.robot, "all_cameras_for"):
                cam_models = self.robot.cameras_for(snap)
            else:
                cam_models = self.robot.all_cameras_for(snap)
            use_cams: list[str] = []
            for req in cams:
                rn = f"{'right' if arm == 'left' else 'left'}_wrist" if req == "auto_wrist" else canon_cam_name(req)
                if rn in cam_models and rn in snap.images and rn not in use_cams:
                    use_cams.append(rn)
            if not use_cams and "head" in cam_models and "head" in snap.images:
                use_cams = ["head"]
            if use_cams:
                panels: list[np.ndarray] = []
                for cam_n in use_cams[:2]:
                    cm = cam_models[cam_n]
                    raw_rgb = snap.images[cam_n][:, :, :3]
                    used_depth_relief = False
                    if _is_blank_rgb(raw_rgb) and hasattr(snap, "depth"):
                        d_rel = render_depth_relief_rgb(snap.depth(cam_n))
                        if d_rel is not None:
                            vis = np.ascontiguousarray(d_rel, dtype=np.uint8).copy()
                            used_depth_relief = True
                        else:
                            vis = np.ascontiguousarray(raw_rgb, dtype=np.uint8).copy()
                    else:
                        vis = np.ascontiguousarray(raw_rgb, dtype=np.uint8).copy()
                    for ev in evaluated[:PREVIEW_MAX_RENDER]:
                        uv_t = cm.pixel(ev["p_des_ref"], in_frame=True)
                        uv_s = cm.pixel(ev["p_start_ref"], in_frame=True)
                        col = (0, 230, 120) if ev["ok"] else (230, 70, 70)
                        if uv_t is not None:
                            cv2.circle(vis, (int(round(uv_t[0])), int(round(uv_t[1]))), 7, col, 2, cv2.LINE_AA)
                            cv2.putText(vis, ev["label"], (int(round(uv_t[0])) + 8, int(round(uv_t[1]))), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
                        if uv_s is not None and uv_t is not None:
                            cv2.arrowedLine(vis, (int(round(uv_s[0])), int(round(uv_s[1]))), (int(round(uv_t[0])), int(round(uv_t[1]))), col, 1, cv2.LINE_AA)
                        if self.robot.cfg_spec.is_dex_hand and ev["ok"] and ev.get("q_cand") is not None:
                            draw_dex_hand_overlay(
                                vis,
                                cm,
                                self.robot,
                                snap,
                                arms=(arm,),
                                arm_overrides={arm: (ev["q_cand"], ev["hand_cand"])},
                                draw_tip_labels=True,
                                draw_legend=True,
                                line_thickness=2,
                                fingertips_only=True,
                            )
                        elif (not self.robot.cfg_spec.is_dex_hand) and ev["ok"] and ev.get("T_fl_cand") is not None:
                            try:
                                import sys as _sys
                                from pathlib import Path as _Path
                                _repo_root = str(_Path(__file__).resolve().parents[4])
                                if _repo_root not in _sys.path:
                                    _sys.path.insert(0, _repo_root)
                                from robot_compiler.effector_profiles import make_gripper_inner_wall_3d  # type: ignore
                                from robot_compiler.adapters.openrobotharness_s2 import _detect_jaw_mirror, _pad_advance_m  # type: ignore
                                T_fl_c = ev["T_fl_cand"]
                                R_fl_c = T_fl_c[:3, :3]
                                p_grasp_c = T_fl_c[:3, 3] + R_fl_c @ self.robot.grasp_offset_xyz
                                u_fwd_c = R_fl_c @ self.robot.u_fwd
                                u_jaw_c = R_fl_c @ self.robot.u_jaw
                                u_side_c = np.cross(u_jaw_c, u_fwd_c)
                                u_side_c = u_side_c / max(1e-9, float(np.linalg.norm(u_side_c)))
                                rot_w_c = np.column_stack([u_side_c, u_jaw_c, u_fwd_c])
                                ee_kind = str(getattr(self.robot.cfg_spec, "ee_type", "") or getattr(self.robot, "robot_config", "") or "")
                                gap_m_c = float(self.robot.gap_for_open_frac(float(ev.get("g_cand", 1.0))))
                                adv_m_c = _pad_advance_m(self.robot, arm, ev.get("hand_cand"))
                                g_geo = make_gripper_inner_wall_3d(
                                    arm,
                                    p_grasp_c,
                                    profile_name=ee_kind,
                                    rot_world=rot_w_c,
                                    jaw_gap_m=gap_m_c,
                                    pad_advance_m=adv_m_c,
                                    jaw_mirror=_detect_jaw_mirror(self.robot, arm),
                                    include_rear_yoke=True,
                                )
                                fill_ov = vis.copy()
                                polys_c: list[np.ndarray] = []
                                for lp in g_geo.inner_wall_loops:
                                    uv_l, z_l = cm.project(np.asarray(lp, dtype=np.float64).reshape(-1, 3))
                                    if np.all(np.isfinite(z_l) & (z_l > MIN_DEPTH_M) & np.all(np.isfinite(uv_l), axis=1)):
                                        pi32 = np.round(uv_l).astype(np.int32).reshape(-1, 1, 2)
                                        cv2.fillPoly(fill_ov, [pi32], col, cv2.LINE_AA)
                                        polys_c.append(pi32)
                                if polys_c:
                                    cv2.addWeighted(fill_ov, 0.18, vis, 0.82, 0.0, dst=vis)
                                    for pi32 in polys_c:
                                        cv2.polylines(vis, [pi32], True, (15, 15, 15), 4, cv2.LINE_AA)
                                        cv2.polylines(vis, [pi32], True, col, 2, cv2.LINE_AA)
                            except Exception:
                                pass
                        for hname, hxyz in (ev.get("held_points") or {}).items():
                            uv_h = cm.pixel(np.asarray(hxyz, dtype=np.float64), in_frame=True)
                            if uv_h is not None:
                                hx, hy = int(round(uv_h[0])), int(round(uv_h[1]))
                                pts_d = np.array([[hx, hy - 6], [hx + 6, hy], [hx, hy + 6], [hx - 6, hy]], dtype=np.int32)
                                cv2.polylines(vis, [pts_d], True, (0, 220, 255), 2, cv2.LINE_AA)
                                cv2.putText(vis, f"{ev['label']}:{hname}", (hx + 6, hy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 220, 255), 1)
                    cam_tag = f"{cam_n} [DEPTH]" if used_depth_relief else cam_n
                    if len(use_cams[:2]) > 1:
                        vis_r = cv2.resize(vis, (PREVIEW_PANEL_W, PREVIEW_PANEL_H), interpolation=cv2.INTER_AREA)
                        cv2.putText(vis_r, cam_tag, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        panels.append(vis_r)
                    else:
                        if used_depth_relief:
                            cv2.putText(vis, cam_tag, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                        panels.append(vis)
                vis_out = np.hstack(panels) if len(panels) > 1 else panels[0]
                if getattr(self.act.runtime, "rec", None) is not None:
                    p_out = Path(self.act.runtime.rec.obs_dir) / "preview_candidates.jpg"
                    self.act.runtime.rec.save_image(vis_out, p_out.name, quality=90)
                    preview_path = str(p_out)
                if hasattr(self.act.runtime, "queue_image"):
                    self.act.runtime.queue_image(vis_out, "preview", caption=f"preview arm={arm} cams={'+'.join(use_cams[:2])} best={best_label}")

        return _AttrDict(
            {
                "ok": best_label is not None,
                "best_label": best_label,
                "candidates": _AttrDict(cand_out),
                "preview_path": preview_path,
                "steps": 0,
            }
        )
