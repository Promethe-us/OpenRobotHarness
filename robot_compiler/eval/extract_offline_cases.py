"""Extract real pure-RGB multi-stage offline benchmark cases from `local_run/scores/`.

Strictly PURE RGB + calibration JSON + proprioception logs:
- NEVER reads `*_depth.npy`.
- Enforces `d < first_move_waist` so `head` camera extrinsics are 100% exact.
- Includes `own_wrist(t0)` close-up context (projects onto wrist ONLY when t0 pose
  is guaranteed exact, i.e. `d0 == 0` or verified `< 4mm` stationary).
- Outputs all rendered filmstrips and `manifest.json` under
  `local_run/scores/robot_compiler_eval/`.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robot_compiler.adapters.mock_rig import MockCameraRig
from robot_compiler.adapters.openrobotharness_s2 import (
    _detect_jaw_mirror,
    _pad_advance_m,
    _sample_fk_paths,
    _wireframe_for_robot,
    project_camera_model,
)
from robot_compiler.contracts import (
    CameraMeta,
    EffectorGeometry3D,
    PlannedRollout,
    SourceSpan,
    StageKinState,
    StageOp,
)
from robot_compiler.effector_profiles import (
    DEX_FINGER_COLORS_RGB,
    fingertips_from_links_map,
    make_dex_fingertips_3d,
    make_dex_skeleton_3d,
    make_gripper_inner_wall_3d,
)
from robot_compiler.ir_passes import annotate_intents_and_contact
from robot_compiler.zoom_renderer import ZoomRendererConfig, encode_rgb_jpeg, render_multi_view_zoom

_ROBOCOL_DIR = str(REPO_ROOT / "robocoliseum")
if _ROBOCOL_DIR not in sys.path:
    sys.path.insert(0, _ROBOCOL_DIR)
from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel, RobotSpec, normalize_camera_calibration  # type: ignore

EVAL_ROOT = REPO_ROOT / "local_run/scores/robot_compiler_eval"
FILM_DIR = EVAL_ROOT / "filmstrips"

_ROBOT_SPEC_CACHE: dict[str, Any] = {}


def _get_robot_spec(robot_config: str) -> Any | None:
    rc = str(robot_config or "").strip()
    if not rc:
        return None
    if rc in _ROBOT_SPEC_CACHE:
        return _ROBOT_SPEC_CACHE[rc]
    robocol_dir = str(REPO_ROOT / "robocoliseum")
    if robocol_dir not in sys.path:
        sys.path.insert(0, robocol_dir)
    try:
        from agents.openrobotharness_s2.core_hw.urdf_spec import RobotSpec  # type: ignore

        spec = RobotSpec(rc)
    except Exception as exc:
        print(f"WARN: failed to load RobotSpec({rc}): {exc}")
        spec = None
    _ROBOT_SPEC_CACHE[rc] = spec
    return spec


def _effector_geo_from_fk(
    robot: Any,
    arm: str,
    q_arm: np.ndarray,
    xyz_exact: np.ndarray,
    g_val: float,
    *,
    is_hold: bool,
    grip_transition: str,
) -> EffectorGeometry3D:
    """Build CAD-accurate geometry anchored strictly at logged `xyz_exact`."""
    xyz = np.asarray(xyz_exact, dtype=np.float64).reshape(3)
    T_fl = robot.fk(arm, q_arm)
    R_fl = T_fl[:3, :3]
    p_grasp_fk = T_fl[:3, 3] + R_fl @ robot.grasp_offset_xyz
    shift = xyz - p_grasp_fk

    if getattr(robot.cfg_spec, "is_dex_hand", False):
        g_clamped = float(np.clip(g_val, 0.0, 1.0))
        q_h20 = robot._wuji_base_from_val(arm, g_clamped)
        if hasattr(robot, "finger_links_xyz"):
            links_fk = robot.finger_links_xyz(arm, q_arm, q_h20, include_pad=True)
            tips_shifted = {
                k: np.asarray(v, dtype=np.float64).reshape(3) + shift
                for k, v in fingertips_from_links_map(links_fk).items()
            }
        else:
            tips_fk = robot.finger_tips_fk(arm, q_arm, q_h20)
            tips_shifted = {k: np.asarray(v, dtype=np.float64).reshape(3) + shift for k, v in tips_fk.items()}
        return make_dex_fingertips_3d(
            arm,
            xyz,
            tips_shifted,
            effector_kind=str(getattr(robot.cfg_spec, "ee_type", "wuji") or "wuji"),
            is_holding=is_hold,
            grip_transition=grip_transition,
            held_box_size=None,
        )

    u_fwd = R_fl @ robot.u_fwd
    u_jaw = R_fl @ robot.u_jaw
    u_side = np.cross(u_jaw, u_fwd)
    n_s = float(np.linalg.norm(u_side))
    u_side = u_side / max(1e-9, n_s)
    rot_w = np.column_stack([u_side, u_jaw, u_fwd])
    g_clamped = float(np.clip(g_val, 0.0, 1.0))
    gap_m = max(0.008, float(robot.gap_for_open_frac(g_clamped)))
    w_cl = float(getattr(robot.cfg_spec, "wire_closed", 0.0))
    w_op = float(getattr(robot.cfg_spec, "wire_open", 0.0))
    eff_vec = np.array([w_cl + g_clamped * (w_op - w_cl)], dtype=np.float64)
    adv_m = _pad_advance_m(robot, arm, eff_vec)
    ee_kind = str(getattr(robot.cfg_spec, "ee_type", "") or getattr(robot, "robot_config", "") or "ctek90d")
    return make_gripper_inner_wall_3d(
        arm,
        xyz,
        profile_name=ee_kind,
        rot_world=rot_w,
        jaw_gap_m=gap_m,
        pad_advance_m=adv_m,
        jaw_mirror=_detect_jaw_mirror(robot, arm),
        is_holding=is_hold,
        grip_transition=grip_transition,
        held_box_size=None,
    )


def _solve_offline_q(robot: Any, arm: str, xyz: np.ndarray, q_seed: np.ndarray) -> np.ndarray:
    """Fast position-priority IK preserving real wrist orientation (translation anchored separately)."""
    xyz_v = np.asarray(xyz, dtype=np.float64).reshape(3)
    try:
        T_seed = robot.fk(arm, q_seed)
        q_sol, ok, pe, _re = robot.solve_ik_position_priority(
            arm,
            xyz_v,
            T_seed[:3, :3],
            q_seed,
            offset_local=robot.grasp_offset_xyz,
            max_rot_rad=0.95,
        )
        if ok or pe <= 0.035:
            return np.asarray(q_sol, dtype=np.float64).copy()
        q_best, pe_best = np.asarray(q_sol, dtype=np.float64).copy(), float(pe)
    except Exception:
        q_best, pe_best = np.asarray(q_seed, dtype=np.float64).copy(), 1.0
    try:
        q_ad, _T_fl, ok_ad, pe_ad, _re_ad, _p_deg, _y_deg = robot.solve_ik_adaptive(
            arm,
            xyz_v,
            q_seed,
            free_roll=True,
        )
        if ok_ad or pe_ad < pe_best:
            return np.asarray(q_ad, dtype=np.float64).copy()
    except Exception:
        pass
    return q_best


def _render_gripper_profiles_gallery(out_path: Path) -> None:
    """Render a side-by-side showcase of all 4 gripper inner-wall shapes + Wuji fingertip dots."""
    rig = MockCameraRig(table_z=0.73, object_xyz=(0.60, 0.08, 0.75))
    cam_id = "head"
    cam_meta = next(c for c in rig.list_cameras() if c.cam_id == cam_id)
    base_rgb = rig.get_rgb(cam_id)
    assert base_rgb is not None

    # Use canonical top-down pose rotated 30 deg in yaw so pad width & taper read clearly
    yaw = np.deg2rad(28.0)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    R_base = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    R_show = Rz @ R_base
    # Tilt slightly so 3D inner pad height & taper are unmistakable from head camera
    tilt = np.deg2rad(22.0)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(tilt), -np.sin(tilt)], [0.0, np.sin(tilt), np.cos(tilt)]])
    R_show = R_show @ Rx

    p_c = np.array([0.60, 0.08, 0.79], dtype=np.float64)
    specs: list[tuple[str, EffectorGeometry3D]] = [
        ("ctek90d (flat 23x42)", make_gripper_inner_wall_3d("right", p_c, profile_name="ctek90d", rot_world=R_show, jaw_gap_m=0.068)),
        ("omnipicker (asym paddle)", make_gripper_inner_wall_3d("right", p_c, profile_name="omnipicker", rot_world=R_show, jaw_gap_m=0.082)),
        ("arx (V-tweezer 35->10)", make_gripper_inner_wall_3d("right", p_c, profile_name="arx", rot_world=R_show, jaw_gap_m=0.062)),
        ("agilex (trapezoid 36->23)", make_gripper_inner_wall_3d("right", p_c, profile_name="agilex", rot_world=R_show, jaw_gap_m=0.060)),
    ]
    robot_w = _get_robot_spec("G2_crsB_wuji")
    if robot_w is not None:
        q_seed = np.zeros(robot_w.arm_dof, dtype=np.float64)
        q_h = robot_w._wuji_base_from_val("right", "open")
        links_w = robot_w.finger_links_xyz("right", q_seed, q_h, include_pad=True)
        T_fl = robot_w.fk("right", q_seed)
        R_inv = T_fl[:3, :3].T
        p_fl = T_fl[:3, 3]
        # Orient Wuji palm facing camera slightly tilted so all 5 articulated fingers fan out clearly
        R_hand_show = R_show @ np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        tips_show = {
            k: (R_hand_show @ (R_inv @ (np.asarray(pt, dtype=np.float64).reshape(3) - p_fl) - robot_w.grasp_offset_xyz)) + p_c
            for k, pt in fingertips_from_links_map(links_w).items()
        }
        specs.append(("wuji (5-fingertip dots)", make_dex_fingertips_3d("right", p_c, tips_show, effector_kind="wuji")))

    from robot_compiler.zoom_renderer import _render_stage_tile, compute_locked_roi, _crop_and_resize

    rc = ZoomRendererConfig(tile_w=320, tile_h=240, jpeg_quality=92)
    tiles: list[np.ndarray] = []
    for title, geo in specs:
        pts_roi = np.vstack([geo.all_points(), np.array([[0.60, 0.08, 0.73]])])
        roi_info = compute_locked_roi(rig, cam_meta, pts_roi, margin_m=0.05, min_crop_w=120, min_crop_h=90)
        roi, px_per_m = roi_info if roi_info is not None else ((0, 0, cam_meta.width, cam_meta.height), 400.0)
        px_per_m_tile = px_per_m * (float(rc.tile_w) / max(1.0, float(roi[2] - roi[0])))
        base_tile = _crop_and_resize(base_rgb, roi, rc.tile_w, rc.tile_h, cam_wh=(cam_meta.width, cam_meta.height))
        op = StageOp(
            op_id=1,
            span=SourceSpan(stage_id=title, lineno=1, end_lineno=1, snippet=title),
            kind="single_arm",
            arm="right",
            intent=("GRASP_CLOSE" if "omnipicker" in title else ("LIFT" if "agilex" in title else "APPROACH")),
            target_xyz=p_c,
        )
        st = StageKinState(stage_id=title, arm="right", tick_idx=25, geometries={"right": geo}, target_xyz=p_c)
        tile, _ = _render_stage_tile(base_tile, rig, cam_meta, roi, px_per_m_tile, op, st, None, None, 0.73, rc)
        # Re-stamp clean crisp title banner at top
        cv2.rectangle(tile, (0, 0), (rc.tile_w, 22), (18, 22, 28), -1)
        cv2.putText(tile, title, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 245), 1, cv2.LINE_AA)
        tiles.append(tile)

    sep = np.full((rc.tile_h, 4, 3), 24, dtype=np.uint8)
    parts: list[np.ndarray] = []
    for i, t in enumerate(tiles):
        if i > 0:
            parts.append(sep)
        parts.append(t)
    row = np.hstack(parts)
    hdr = np.full((30, row.shape[1], 3), 18, dtype=np.uint8)
    cv2.putText(
        hdr,
        "ROBOT_COMPILER EFFECTOR PROFILES | Embodiment Inner-Wall Clamping Pads & 5-Fingertip Contact Dots (T/I/M/R/P)",
        (12, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )
    out_path.write_bytes(encode_rgb_jpeg(np.vstack([hdr, row]), quality=92))
    print(f"Saved gallery -> {out_path}")

TARGET_TASKS = (
    # Frequently failing medium-hard tasks
    "insert_ethernet_cable",
    "plug_charging_cable_into_phone",
    "install_bearing_shaft_seat5mm",
    "pick_up_a_package",
    "take_the_book",
    # Clean long-chunk controls
    "stack_bowls",
    "stack_bowls_wuji",
    "phone_packaging",
    "insert_building_block",
    "cover_cup_lid",
)


class _HistoricalCam:
    """Thin exception-safe wrapper around real `CameraModel` (pinhole + wide-angle fisheye)."""

    def __init__(self, meta: CameraMeta, cal: dict[str, Any]) -> None:
        self.meta = meta
        self.cm: Any = None
        self.valid_model = False
        try:
            cm = CameraModel(meta.cam_id, normalize_camera_calibration(cal))
            if (
                int(cm.width) > 0
                and int(cm.height) > 0
                and np.isfinite(float(cm.fx))
                and float(cm.fx) > 0.0
                and np.all(np.isfinite(cm.T_opt_base))
            ):
                self.cm = cm
                self.valid_model = True
        except Exception:
            self.cm = None
            self.valid_model = False

    def project(self, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.valid_model or self.cm is None:
            return project_camera_model(None, pts_world)
        return project_camera_model(self.cm, pts_world)


class _HistoricalRig:
    def __init__(
        self,
        cams: dict[str, _HistoricalCam],
        rgbs: dict[str, np.ndarray],
    ) -> None:
        self.cams = cams
        self.rgbs = rgbs

    def list_cameras(self) -> list[CameraMeta]:
        return [c.meta for c in self.cams.values()]

    def get_rgb(self, cam_id: str) -> np.ndarray | None:
        return self.rgbs.get(cam_id)

    def project(self, cam_id: str, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.cams[cam_id].project(pts_world)


def _render_step0_projection_proof(episodes: list[dict[str, Any]], out_path: Path) -> None:
    """Render 2x3 ground-truth step0 proof sheet (ctek90d + wuji across head, L/R wrist incl. fisheye)."""
    rows_img: list[np.ndarray] = []
    for rc in ("G2_crsB_90d", "G2_crsB_wuji"):
        def _has_full_cal(e: dict[str, Any]) -> bool:
            cams_e = e.get("s0_cams") or {}
            for ck in ("head", "hand_left", "hand_right"):
                c = (cams_e.get(ck) or {}).get("calibration")
                if not isinstance(c, dict) or c.get("width") is None or c.get("fx") is None or c.get("optical_to_frame") is None:
                    return False
            return True

        ep = next(
            (e for e in episodes if e.get("robot") == rc and e.get("step0_paths") and _has_full_cal(e)),
            None,
        )
        if ep is None:
            continue
        r = _get_robot_spec(rc)
        if r is None:
            continue
        st = ep["s0_states"]
        arms = r.decode_arms(st["arm_joint_states"], st["gripper_states"], st["waist_joint_states"], st["head_joint_states"])
        sp = ep["step0_paths"]
        panels: list[np.ndarray] = []
        for ck, dst in (("head", "head"), ("hand_left", "left_wrist"), ("hand_right", "right_wrist")):
            p_str = sp.get(dst)
            cal_raw = (ep["s0_cams"].get(ck) or {}).get("calibration")
            if not p_str or not cal_raw:
                panels.append(np.full((320, 426, 3), 30, dtype=np.uint8))
                continue
            rgb = _load_rgb(Path(p_str))
            if rgb is None:
                panels.append(np.full((320, 426, 3), 30, dtype=np.uint8))
                continue
            cm = CameraModel(ck, normalize_camera_calibration(cal_raw))
            sx, sy = rgb.shape[1] / float(cm.width), rgb.shape[0] / float(cm.height)
            vis = rgb.copy()
            for arm, col in (("left", (0, 235, 255)), ("right", (255, 165, 40))):
                geo = _wireframe_for_robot(r, arm, arms[arm].joints, arms[arm].raw_effector)
                for lp in geo.inner_wall_loops:
                    uv, _d, ok = project_camera_model(cm, lp, min_dist_m=0.02)
                    if np.all(ok):
                        pts = np.round(np.column_stack([uv[:, 0] * sx, uv[:, 1] * sy])).astype(np.int32).reshape(-1, 1, 2)
                        cv2.polylines(vis, [pts], True, (15, 15, 15), 4, cv2.LINE_AA)
                        cv2.polylines(vis, [pts], True, col, 2, cv2.LINE_AA)
                for a, b in geo.segments:
                    uv, _d, ok = project_camera_model(cm, np.vstack([a, b]), min_dist_m=0.02)
                    if np.all(ok):
                        p0 = (int(round(uv[0, 0] * sx)), int(round(uv[0, 1] * sy)))
                        p1 = (int(round(uv[1, 0] * sx)), int(round(uv[1, 1] * sy)))
                        cv2.line(vis, p0, p1, col, 1, cv2.LINE_AA)
                for ci_pt, cp_pt in enumerate(geo.contact_pts):
                    if geo.render_mode != "fingertips":
                        break
                    uv, _d, ok = project_camera_model(cm, np.asarray(cp_pt, dtype=np.float64).reshape(1, 3), min_dist_m=0.02)
                    if ok[0]:
                        pt = (int(round(uv[0, 0] * sx)), int(round(uv[0, 1] * sy)))
                        fcol = geo.contact_colors[ci_pt] if ci_pt < len(geo.contact_colors) else col
                        cv2.circle(vis, pt, 7, (15, 15, 15), -1, cv2.LINE_AA)
                        cv2.circle(vis, pt, 5, fcol, -1, cv2.LINE_AA)
                        cv2.circle(vis, pt, 5, (255, 255, 255), 1, cv2.LINE_AA)
                        if ci_pt < len(geo.contact_labels):
                            cv2.putText(vis, geo.contact_labels[ci_pt], (pt[0] + 7, pt[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (15, 15, 15), 2, cv2.LINE_AA)
                            cv2.putText(vis, geo.contact_labels[ci_pt], (pt[0] + 7, pt[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
            vis_r = cv2.resize(vis, (426, 320), interpolation=cv2.INTER_AREA)
            cv2.rectangle(vis_r, (0, 0), (426, 22), (18, 22, 28), -1)
            cv2.putText(vis_r, f"{rc} | {ck} ({cm.distortion_model} {rgb.shape[1]}x{rgb.shape[0]})", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 245), 1, cv2.LINE_AA)
            panels.append(vis_r)
        sep = np.full((320, 3, 3), 24, dtype=np.uint8)
        rows_img.append(np.hstack([panels[0], sep, panels[1], sep, panels[2]]))
    if rows_img:
        if len(rows_img) == 2:
            sheet = np.vstack([rows_img[0], np.full((3, rows_img[0].shape[1], 3), 24, dtype=np.uint8), rows_img[1]])
        else:
            sheet = rows_img[0]
        hdr = np.full((28, sheet.shape[1], 3), 18, dtype=np.uint8)
        cv2.putText(
            hdr,
            "STEP-0 GROUND-TRUTH PROJECTION PROOF | Exact URDF FK + CameraModel (pinhole & fisheye) on step0 frames",
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )
        out_path.write_bytes(encode_rgb_jpeg(np.vstack([hdr, sheet]), quality=92))
        print(f"Saved step0 proof -> {out_path}")


def _load_rgb(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _parse_episode(ep_dir: Path) -> dict[str, Any] | None:
    rf = ep_dir / "result.json"
    s0p = ep_dir / "step0_payload_summary.json"
    mfp = ep_dir / "media/manifest.jsonl"
    blobs = list(ep_dir.glob("actor/ep_*/.session.trace/blobs.jsonl"))
    cts = list(ep_dir.glob("actor/ep_*/calltrace.jsonl"))
    if not (rf.is_file() and s0p.is_file() and mfp.is_file() and blobs and cts):
        return None
    res = json.loads(rf.read_text())
    sub = str(res.get("sub_task_name") or "")
    if sub not in TARGET_TASKS:
        return None
    s0 = json.loads(s0p.read_text())

    # Track ANY head/waist/whole_body/chassis/body motion AND map
    # exact calltrace dispatch ordinals -> manifest.jsonl dispatch_index (handles skipped dispatches).
    first_cam_move: int | None = None
    disp_to_mf: dict[int, int] = {1: 0}
    ord_i = 0
    for ln in cts[0].read_text().splitlines():
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        if obj.get("event") != "dispatch":
            continue
        ord_i += 1
        da = obj.get("dispatch_after")
        if isinstance(da, int):
            disp_to_mf[da] = ord_i
            tag_l = str(obj.get("tag", "")).lower()
            if any(k in tag_l for k in ("waist", "head", "whole_body", "chassis", "body")):
                first_cam_move = da if first_cam_move is None else min(first_cam_move, da)

    states: dict[int, dict[str, Any]] = {}
    alerts: dict[int, list[str]] = {}
    for ln in blobs[0].read_text(errors="ignore").splitlines():
        m = re.search(
            r"\[live_obs dispatch=(\d+)\s+sim_steps=(\d+)\s+table_z=([0-9.]+)m\s*\|\s*left_grasp=(\[[^\]]+\])\s+g=([0-9.]+)\(([^)]+)\)\s*\|\s*right_grasp=(\[[^\]]+\])\s+g=([0-9.]+)\(([^)]+)\)",
            ln,
        )
        if not m:
            continue
        di = int(m.group(1))
        if di not in states:
            states[di] = {
                "steps": int(m.group(2)),
                "table_z": float(m.group(3)),
                "left": np.asarray(json.loads(m.group(4)), dtype=np.float64),
                "lg": float(m.group(5)),
                "ls": m.group(6),
                "right": np.asarray(json.loads(m.group(7)), dtype=np.float64),
                "rg": float(m.group(8)),
                "rs": m.group(9),
            }
        for tag in ("HOLD_LOST", "SLIP_EMPTY", "GRASP_SHIFT", "CONTACT_STALL"):
            if tag in ln:
                alerts.setdefault(di, [])
                if tag not in alerts[di]:
                    alerts[di].append(tag)

    frames_by_disp: dict[int, dict[str, str]] = {}
    step0_paths: dict[str, str] = {}
    for ln in mfp.read_text().splitlines():
        row = json.loads(ln)
        di = row.get("dispatch_index")
        cams = row.get("cameras") or {}
        paths = {}
        for ck, dst in (("head", "head"), ("hand_left", "left_wrist"), ("hand_right", "right_wrist")):
            p = (cams.get(ck) or {}).get("path")
            if p:
                paths[dst] = str(ep_dir / "media" / p)
        if di is None:
            step0_paths = paths
        else:
            frames_by_disp[int(di)] = paths

    # Detect hidden head/waist camera movement (e.g. move_whole_body logged as
    # move_both_chain) directly from static top-left & top-right background corners vs step0.
    ref_head_path = step0_paths.get("head") or (frames_by_disp.get(0) or {}).get("head")
    if ref_head_path:
        ref_head = _load_rgb(Path(ref_head_path))
        if ref_head is not None and ref_head.shape[0] >= 40 and ref_head.shape[1] >= 240:
            tl0 = ref_head[:40, :120].astype(np.float32)
            tr0 = ref_head[:40, -120:].astype(np.float32)
            for da in sorted(disp_to_mf.keys()):
                if first_cam_move is not None and da >= first_cam_move:
                    break
                mf_idx = disp_to_mf[da]
                f_h_str = (frames_by_disp.get(mf_idx) or {}).get("head")
                if not f_h_str:
                    continue
                im_h = _load_rgb(Path(f_h_str))
                if im_h is None or im_h.shape[0] < 40 or im_h.shape[1] < 240:
                    continue
                if im_h.shape[:2] != ref_head.shape[:2]:
                    im_h = cv2.resize(im_h, (ref_head.shape[1], ref_head.shape[0]), interpolation=cv2.INTER_AREA)
                dl = float(np.mean(np.abs(im_h[:40, :120].astype(np.float32) - tl0)))
                dr = float(np.mean(np.abs(im_h[:40, -120:].astype(np.float32) - tr0)))
                if min(dl, dr) > 4.0:
                    first_cam_move = da if first_cam_move is None else min(first_cam_move, da)
                    break

    # Decode exact step0 arm grasp positions via RobotSpec FK for other_wrist stationarity guard
    # and clean early-episode stationary Wuji windows starting at d0=1.
    s0_states = s0.get("states") or {}
    robot_cfg = str(res.get("robot_config", "") or "")
    step0_arms_fk: dict[str, np.ndarray] = {}
    step0_arms_g: dict[str, float] = {}
    robot_spec = _get_robot_spec(robot_cfg)
    if robot_spec is not None and s0_states.get("arm_joint_states") is not None:
        try:
            arms0 = robot_spec.decode_arms(
                s0_states["arm_joint_states"],
                s0_states["gripper_states"],
                s0_states["waist_joint_states"],
                s0_states["head_joint_states"],
            )
            for a_k in ("left", "right"):
                T_fl0 = robot_spec.fk(a_k, arms0[a_k].joints)
                step0_arms_fk[a_k] = (T_fl0[:3, 3] + T_fl0[:3, :3] @ robot_spec.grasp_offset_xyz).astype(np.float64)
                try:
                    step0_arms_g[a_k] = float(np.clip(robot_spec.wire_to_open_frac(a_k, arms0[a_k].raw_effector), 0.0, 1.0))
                except Exception:
                    step0_arms_g[a_k] = 1.0
        except Exception:
            step0_arms_fk = {}

    if 1 not in states and "left" in step0_arms_fk and "right" in step0_arms_fk:
        ref_tz = states[min(states.keys())]["table_z"] if states else 0.75
        states[1] = {
            "steps": 0,
            "table_z": float(ref_tz),
            "left": step0_arms_fk["left"].copy(),
            "lg": step0_arms_g.get("left", 1.0),
            "ls": "OPEN",
            "right": step0_arms_fk["right"].copy(),
            "rg": step0_arms_g.get("right", 1.0),
            "rs": "OPEN",
        }

    return {
        "ep_dir": ep_dir,
        "config": res.get("config_name", ""),
        "task": sub,
        "robot": robot_cfg,
        "e2e": res.get("e2e"),
        "instruction": res.get("instruction", ""),
        "first_cam_move": first_cam_move,
        "disp_to_mf": disp_to_mf,
        "s0_cams": s0.get("cameras") or {},
        "s0_states": s0_states,
        "step0_arms_fk": step0_arms_fk,
        "states": states,
        "alerts": alerts,
        "frames_by_disp": frames_by_disp,
        "step0_paths": step0_paths,
    }


def _is_other_wrist_stationary(ep: dict[str, Any], seq: list[int], other_arm: str) -> bool:
    """Compare other_arm strictly against TRUE step0 FK + step0 wrist RGB."""
    s0_fk = ep.get("step0_arms_fk") or {}
    if other_arm not in s0_fk:
        return False
    p0 = np.asarray(s0_fk[other_arm], dtype=np.float64).reshape(3)
    for d in seq:
        st_d = ep["states"].get(d)
        if st_d is None:
            return False
        if float(np.linalg.norm(st_d[other_arm] - p0)) >= 0.004:
            return False
    w_key = f"{other_arm}_wrist"
    p_ref = (ep.get("step0_paths") or {}).get(w_key)
    mf0 = ep["disp_to_mf"].get(seq[0])
    p_cur = (ep["frames_by_disp"].get(mf0) or {}).get(w_key) if mf0 is not None else None
    if not p_ref or not p_cur:
        return False
    im0 = _load_rgb(Path(p_ref))
    im1 = _load_rgb(Path(p_cur))
    if im0 is None or im1 is None:
        return False
    if im0.shape[:2] != im1.shape[:2]:
        im1 = cv2.resize(im1, (im0.shape[1], im0.shape[0]), interpolation=cv2.INTER_AREA)
    diff = float(np.mean(np.abs(im1.astype(np.float32) - im0.astype(np.float32))))
    return diff < 5.0


def _active_arm(states: dict[int, dict[str, Any]], d_seq: list[int]) -> str:
    dl = 0.0
    dr = 0.0
    for a, b in zip(d_seq[:-1], d_seq[1:]):
        dl += float(np.linalg.norm(states[b]["left"] - states[a]["left"]))
        dr += float(np.linalg.norm(states[b]["right"] - states[a]["right"]))
    return "left" if dl >= dr else "right"


def _build_rollout_and_ops(
    ep: dict[str, Any],
    d0: int,
    traj_points: list[tuple[str, np.ndarray, float, bool]],  # (arm, xyz, grip, is_hold)
    *,
    injected_err_note: dict[int, str] | None = None,
) -> tuple[list[StageOp], PlannedRollout]:
    injected_err_note = injected_err_note or {}
    st0 = ep["states"][d0]
    arm_main = traj_points[0][0]
    g_key0 = "lg" if arm_main == "left" else "rg"

    robot = _get_robot_spec(str(ep.get("robot") or ""))
    q_cur: dict[str, np.ndarray] = {}
    if robot is not None:
        s0_st = ep.get("s0_states") or {}
        if s0_st.get("waist_joint_states"):
            robot._set_joint_vector(robot._q_ref, robot.waist_joint_names, s0_st["waist_joint_states"])
        if s0_st.get("head_joint_states"):
            robot._set_joint_vector(robot._q_ref, robot.head_joint_names, s0_st["head_joint_states"])
        aj = np.asarray(s0_st.get("arm_joint_states") or [], dtype=np.float64)
        n_a = int(robot.arm_dof)
        is_dex = bool(getattr(robot.cfg_spec, "is_dex_hand", False))
        for idx_a, a in enumerate(("left", "right")):
            if aj.size >= (idx_a + 1) * n_a:
                q_seed = aj[idx_a * n_a : (idx_a + 1) * n_a].copy()
            else:
                q_seed = np.zeros(n_a, dtype=np.float64)
            if d0 <= 1:
                q_cur[a] = q_seed
            elif not is_dex:
                # For parallel jaws at d0 > 1, run adaptive IK ONCE so we avoid step0's sideways home pose
                try:
                    q_ad, _T_fl, ok_ad, pe_ad, _re_ad, _pd, _yd = robot.solve_ik_adaptive(
                        a,
                        np.asarray(st0[a], dtype=np.float64).reshape(3),
                        q_seed,
                        free_roll=True,
                    )
                    q_cur[a] = np.asarray(q_ad, dtype=np.float64).copy() if (ok_ad or pe_ad < 0.08) else _solve_offline_q(robot, a, st0[a], q_seed)
                except Exception:
                    q_cur[a] = _solve_offline_q(robot, a, st0[a], q_seed)
            else:
                q_cur[a] = _solve_offline_q(robot, a, st0[a], q_seed)

        t0_geos = {
            a: _effector_geo_from_fk(
                robot,
                a,
                q_cur[a],
                st0[a],
                float(st0["lg" if a == "left" else "rg"]),
                is_hold=("HOLD" in str(st0["ls" if a == "left" else "rs"])),
                grip_transition="none",
            )
            for a in ("left", "right")
        }
    else:
        t0_geos = {
            a: make_gripper_inner_wall_3d(
                a,
                st0[a],
                profile_name=str(ep.get("robot") or "ctek90d"),
                jaw_gap_m=0.02 + 0.065 * float(st0["lg" if a == "left" else "rg"]),
                is_holding=("HOLD" in str(st0["ls" if a == "left" else "rs"])),
            )
            for a in ("left", "right")
        }

    ops: list[StageOp] = []
    stage_states: list[StageKinState] = []
    prev_g = float(st0[g_key0])
    prev_xyz = st0[arm_main].copy()
    for i, (arm, xyz, g_val, is_hold) in enumerate(traj_points, start=1):
        tr = "closing" if g_val < prev_g - 0.12 else ("opening" if g_val > prev_g + 0.12 else "none")
        path_dict: dict[str, np.ndarray] = {}
        tip_paths_dict: dict[str, list[tuple[tuple[int, int, int], np.ndarray]]] = {}
        if robot is not None:
            q_prev_a = q_cur[arm].copy()
            q_cur[arm] = _solve_offline_q(robot, arm, xyz, q_cur[arm])
            geo_arm = _effector_geo_from_fk(
                robot,
                arm,
                q_cur[arm],
                xyz,
                g_val,
                is_hold=is_hold,
                grip_transition=tr,
            )
            is_dex_r = bool(getattr(robot.cfg_spec, "is_dex_hand", False))
            eff_a = robot._wuji_base_from_val(arm, float(np.clip(prev_g, 0.0, 1.0))) if is_dex_r else None
            eff_b = robot._wuji_base_from_val(arm, float(np.clip(g_val, 0.0, 1.0))) if is_dex_r else None
            p_raw, t_raw = _sample_fk_paths(robot, arm, q_prev_a, q_cur[arm], eff_a, eff_b, n_samples=10)
            # Linearly anchor endpoints exactly to logged prev_xyz -> xyz (zero IK residual jump)
            n_pts = p_raw.shape[0]
            res_0 = prev_xyz.reshape(3) - p_raw[0]
            res_1 = xyz.reshape(3) - p_raw[-1]
            al = np.linspace(0.0, 1.0, n_pts)[:, None]
            corr = (1.0 - al) * res_0[None, :] + al * res_1[None, :]
            path_dict[arm] = p_raw + corr
            if t_raw:
                tip_paths_dict[arm] = [(c_rgb, arr + corr) for c_rgb, arr in t_raw]
        else:
            gap_m = 0.015 + 0.07 * float(np.clip(g_val, 0.0, 1.0))
            geo_arm = make_gripper_inner_wall_3d(
                arm,
                xyz,
                profile_name=str(ep.get("robot") or "ctek90d"),
                jaw_gap_m=gap_m,
                is_holding=is_hold,
                grip_transition=tr,
                held_box_size=None,
            )
            path_dict[arm] = np.linspace(prev_xyz, xyz, 8)
        geos = {a: (geo_arm if a == arm else t0_geos[a]) for a in ("left", "right")}
        dz = float(xyz[2] - prev_xyz[2])
        dxy = float(np.linalg.norm(xyz[:2] - prev_xyz[:2]))
        is_true_close = (tr == "closing" and float(g_val) <= 0.55)
        if is_true_close:
            intent = "GRASP_CLOSE"
        elif tr == "opening":
            intent = "PLACE_OPEN"
        elif dz > 0.035 and dxy < 0.09:
            intent = "LIFT"
        elif dxy > 0.14:
            intent = "TRANSIT"
        elif is_hold:
            intent = "LIFT"
        else:
            intent = "APPROACH"
        note = injected_err_note.get(i, "")
        summ = f"move {arm} to [{xyz[0]:.3f},{xyz[1]:.3f},{xyz[2]:.3f}] g={g_val:.2f}" + (f" ({note})" if note else "")
        op = StageOp(
            op_id=i,
            span=SourceSpan(stage_id=f"S{i}", lineno=i + 1, end_lineno=i + 1, snippet=summ),
            kind="single_arm",
            arm=arm,
            intent=intent,
            kwargs={"_open_frac": float(np.clip(g_val, 0.0, 1.0))},
            summary=summ,
            target_xyz=xyz.copy(),
        )
        ops.append(op)
        stage_states.append(
            StageKinState(
                stage_id=f"S{i}",
                arm=arm,
                tick_idx=i * 25,
                geometries=geos,
                target_xyz=xyz.copy(),
                path_xyz=path_dict,
                tip_paths_xyz=tip_paths_dict,
            )
        )
        prev_g = g_val
        prev_xyz = xyz.copy()

    init_hold = {"left": "HOLD" in str(st0["ls"]), "right": "HOLD" in str(st0["rs"])}
    annotate_intents_and_contact(ops, initially_holding=init_hold)
    rollout = PlannedRollout(
        ok_prefix_len=len(ops),
        total_ops=len(ops),
        stage_states=stage_states,
        t0_geometries=t0_geos,
        planned_steps=len(ops) * 25,
    )
    return ops, rollout


def _make_rig(ep: dict[str, Any], d0: int, arm_main: str, other_stationary: bool) -> _HistoricalRig | None:
    # Only allow exact step0-backed frames (d0==1 uses step0_paths directly if mf_idx==0)
    mf_idx = 0 if d0 == 1 else ep["disp_to_mf"].get(d0)
    if mf_idx is None:
        return None
    f_paths = ep["frames_by_disp"].get(mf_idx) or (ep["step0_paths"] if d0 == 1 else None)
    if not f_paths or "head" not in f_paths:
        return None
    s0c = ep["s0_cams"]
    cams: dict[str, _HistoricalCam] = {}
    rgbs: dict[str, np.ndarray] = {}

    def _add(src_key: str, cam_id: str, role: str, attached: str | None, proj_ok: bool) -> None:
        if cam_id not in f_paths:
            return
        cal = (s0c.get(src_key) or {}).get("calibration")
        rgb = _load_rgb(Path(f_paths[cam_id]))
        if rgb is None:
            return
        h_img, w_img = rgb.shape[:2]
        has_cal = (
            isinstance(cal, dict)
            and cal.get("width") is not None
            and cal.get("fx") is not None
            and cal.get("optical_to_frame") is not None
        )
        if role == "head" and not has_cal:
            return
        use_proj = bool(proj_ok and has_cal)
        if not has_cal:
            cal_safe = {
                "width": w_img,
                "height": h_img,
                "fx": float(w_img) * 0.6,
                "fy": float(w_img) * 0.6,
                "cx": w_img * 0.5,
                "cy": h_img * 0.5,
                "optical_to_frame": np.eye(4).tolist(),
                "distortion": [],
            }
        else:
            cal_safe = cal
        meta = CameraMeta(
            cam_id=cam_id,
            role=role,
            attached_arm=attached,
            width=int(cal_safe["width"]),
            height=int(cal_safe["height"]),
            fx=float(cal_safe["fx"]),
            project_enabled=use_proj,
        )
        cam_obj = _HistoricalCam(meta, cal_safe)
        if role == "head" and not cam_obj.valid_model:
            return
        if not cam_obj.valid_model:
            meta = CameraMeta(
                cam_id=meta.cam_id,
                role=meta.role,
                attached_arm=meta.attached_arm,
                width=meta.width,
                height=meta.height,
                fx=meta.fx,
                project_enabled=False,
            )
        cams[cam_id] = cam_obj
        rgbs[cam_id] = rgb

    other_arm = "right" if arm_main == "left" else "left"
    _add("head", "head", "head", None, True)
    # Moving arm's own wrist ALWAYS gives Clean(t0) reference ONLY (never projects future S1..SM)
    _add(f"hand_{arm_main}", f"{arm_main}_wrist", "wrist", arm_main, proj_ok=False)
    _add(f"hand_{other_arm}", f"{other_arm}_wrist", "wrist", other_arm, proj_ok=(d0 <= 1 or other_stationary))
    if "head" not in cams:
        return None
    return _HistoricalRig(cams, rgbs)


def _save_case(
    cases: list[dict[str, Any]],
    *,
    case_id: str,
    track: str,
    ep: dict[str, Any],
    d0: int,
    ops: list[StageOp],
    rollout: PlannedRollout,
    rig: _HistoricalRig,
    k_true: int,
    error_type: str = "",
) -> bool:
    # Enforce clean head FOV margin >= 24px for all stage targets
    head_cam = rig.cams.get("head")
    if head_cam is None or not head_cam.valid_model:
        return False
    hw, hh = float(head_cam.meta.width), float(head_cam.meta.height)
    tgt_pts = [np.asarray(op.target_xyz, dtype=np.float64).reshape(3) for op in ops if op.target_xyz is not None]
    if tgt_pts:
        uv_h, _z_h, ok_h = head_cam.project(np.vstack(tgt_pts))
        if not np.all(
            ok_h
            & (uv_h[:, 0] >= 24.0)
            & (uv_h[:, 0] <= hw - 24.0)
            & (uv_h[:, 1] >= 24.0)
            & (uv_h[:, 1] <= hh - 24.0)
        ):
            return False

    table_z = float(ep["states"][d0]["table_z"])
    cfg = ZoomRendererConfig(tile_w=448, tile_h=336, jpeg_quality=92, max_zones=2)
    zones = render_multi_view_zoom(rig, ops, rollout, table_z=table_z, cfg=cfg)
    if not zones:
        return False
    dec_dir = FILM_DIR / "decision_inputs"
    dec_dir.mkdir(parents=True, exist_ok=True)
    film_paths: list[str] = []
    decision_image_paths: list[str] = []
    decision_image_labels: list[str] = []
    seen_wrist_lbls: set[str] = set()
    eff_modes: set[str] = set()
    for z in zones:
        fp = FILM_DIR / f"{case_id}_z{z.zone_idx}.jpg"
        fp.write_bytes(z.filmstrip_jpeg)
        film_paths.append(str(fp))
        if z.effector_mode:
            eff_modes.add(z.effector_mode)
        for ji, (jb, jlbl) in enumerate(zip(z.decision_jpegs, z.decision_image_labels)):
            if jlbl.startswith("BASELINE — ") or jlbl.endswith("Clean(t0) close-up"):
                if jlbl in seen_wrist_lbls:
                    continue
                seen_wrist_lbls.add(jlbl)
            dp = dec_dir / f"{case_id}_z{z.zone_idx}_i{ji}.jpg"
            dp.write_bytes(jb)
            decision_image_paths.append(str(dp))
            decision_image_labels.append(jlbl)
    eff_mode = next(iter(eff_modes)) if len(eff_modes) == 1 else ("mixed" if eff_modes else "")

    other_arm = "right" if ops[0].arm == "left" else "left"
    other_proj_enabled = bool(rig.cams[f"{other_arm}_wrist"].meta.project_enabled) if f"{other_arm}_wrist" in rig.cams else False
    cases.append(
        {
            "case_id": case_id,
            "track": track,
            "task": ep["task"],
            "config": ep["config"],
            "ep_dir": str(ep["ep_dir"]),
            "robot": ep["robot"],
            "e2e": ep["e2e"],
            "instruction": ep["instruction"],
            "d0": d0,
            "seq_end": d0 + len(ops),
            "first_cam_move": ep["first_cam_move"],
            "other_wrist_proj_enabled": other_proj_enabled,
            "k_true": k_true,
            "error_type": error_type,
            "table_z": round(table_z, 4),
            "cameras_used": zones[0].cameras_used,
            "zone_descriptions": [z.description for z in zones],
            "filmstrip_paths": film_paths,
            "decision_image_paths": decision_image_paths,
            "decision_image_labels": decision_image_labels,
            "effector_mode": eff_mode,
            "has_t0_arm_check": True,
            "stages": [
                {
                    "id": op.span.stage_id,
                    "line": op.span.lineno,
                    "kind": op.kind,
                    "arm": op.arm,
                    "intent": op.intent,
                    "after_contact": op.after_contact,
                    "summary": op.short_summary(),
                    "target_xyz": [round(float(x), 4) for x in op.target_xyz] if op.target_xyz is not None else None,
                }
                for op in ops
            ],
        }
    )
    return True


def main() -> None:
    FILM_DIR.mkdir(parents=True, exist_ok=True)
    roots = [
        REPO_ROOT / "local_run/scores",
    ]
    episodes: list[dict[str, Any]] = []
    for r in roots:
        if not r.is_dir():
            continue
        for rf in sorted(r.glob("**/result.json")):
            ep = _parse_episode(rf.parent)
            if ep is not None:
                episodes.append(ep)
    print(f"Loaded {len(episodes)} target episodes.")

    cases: list[dict[str, Any]] = []
    used_a_keys: set[tuple[str, int]] = set()
    used_b_keys: set[tuple[str, int]] = set()

    # Clean old filmstrips & decision inputs so stale files do not linger
    if FILM_DIR.is_dir():
        for old_f in FILM_DIR.glob("*.jpg"):
            old_f.unlink()
        old_dec = FILM_DIR / "decision_inputs"
        if old_dec.is_dir():
            for old_f in old_dec.glob("*.jpg"):
                old_f.unlink()

    # ---- Track A: Real historical failure windows (GRASP_SHIFT / CONTACT_STALL / HOLD_LOST / SLIP_EMPTY) ----
    for ep in episodes:
        if sum(1 for c in cases if c["track"] == "A") >= 12:
            break
        fcm = ep["first_cam_move"]
        sorted_al = sorted(ep["alerts"].items())
        for d_bad, tags in sorted_al:
            if d_bad < 3:
                continue
            if fcm is not None and d_bad >= fcm:
                continue
            d0 = max(1, d_bad - 3)
            seq = [d for d in range(d0, d_bad + 1) if d in ep["states"]]
            if len(seq) < 3:
                continue
            if fcm is not None and seq[-1] >= fcm:
                continue
            if any(d in ep["alerts"] for d in seq[:-1]):
                continue
            key = (ep["task"], d_bad)
            if sum(1 for c in cases if c["track"] == "A" and c["task"] == ep["task"]) >= 3:
                continue
            arm = _active_arm(ep["states"], seq)
            other = "right" if arm == "left" else "left"
            other_stat = _is_other_wrist_stationary(ep, seq, other)
            rig = _make_rig(ep, seq[0], arm, other_stat)
            if rig is None:
                continue
            traj = [
                (
                    arm,
                    ep["states"][d][arm].copy(),
                    float(ep["states"][d]["lg" if arm == "left" else "rg"]),
                    "HOLD" in str(ep["states"][d]["ls" if arm == "left" else "rs"]),
                )
                for d in seq[1:]
            ]
            ops, rollout = _build_rollout_and_ops(ep, seq[0], traj)
            cid = f"A_{ep['task'][:18]}_d{d_bad}_{sum(1 for c in cases if c['track']=='A'):02d}"
            # Clean Track A case labeling: note what real runtime event fired at the final dispatch
            if _save_case(cases, case_id=cid, track="A", ep=ep, d0=seq[0], ops=ops, rollout=rollout, rig=rig, k_true=len(ops) - 1, error_type="+".join(tags)):
                used_a_keys.add(key)
                break

    # ---- Track B: Clean long-chunk windows (M=4 consecutive dispatches, 2x chunk length!) ----
    for ep in episodes:
        if sum(1 for c in cases if c["track"] == "B") >= 12:
            break
        if ep["e2e"] != 1:
            continue
        if sum(1 for c in cases if c["track"] == "B" and c["task"] == ep["task"]) >= 3:
            continue
        fcm = ep["first_cam_move"]
        max_d = (fcm - 1) if fcm is not None else max(ep["states"].keys(), default=0)
        ds = sorted(d for d in ep["states"].keys() if 1 <= d <= max_d)
        picked = False
        for idx in range(0, max(0, len(ds) - 4)):
            seq = ds[idx : idx + 5]
            if len(seq) < 5 or seq[-1] - seq[0] != 4:
                continue
            if fcm is not None and seq[-1] >= fcm:
                continue
            if any(d in ep["alerts"] for d in seq):
                continue
            arm = _active_arm(ep["states"], seq)
            # Require meaningful motion (> 4cm total travel)
            travel = sum(float(np.linalg.norm(ep["states"][b][arm] - ep["states"][a][arm])) for a, b in zip(seq[:-1], seq[1:]))
            if travel < 0.04:
                continue
            other = "right" if arm == "left" else "left"
            other_stat = _is_other_wrist_stationary(ep, seq, other)
            rig = _make_rig(ep, seq[0], arm, other_stat)
            if rig is None:
                continue
            traj = [
                (
                    arm,
                    ep["states"][d][arm].copy(),
                    float(ep["states"][d]["lg" if arm == "left" else "rg"]),
                    "HOLD" in str(ep["states"][d]["ls" if arm == "left" else "rs"]),
                )
                for d in seq[1:]
            ]
            ops, rollout = _build_rollout_and_ops(ep, seq[0], traj)
            cid = f"B_{ep['task'][:18]}_d{seq[0]}_{sum(1 for c in cases if c['track']=='B'):02d}"
            if _save_case(cases, case_id=cid, track="B", ep=ep, d0=seq[0], ops=ops, rollout=rollout, rig=rig, k_true=len(ops), error_type="CLEAN_LONG"):
                used_b_keys.add((ep["task"], seq[0]))
                picked = True
                break
        if picked:
            continue

    # ---- Track C: Exact counterfactual error injections on real clean scenes ----
    injections = [
        ("MISS_LATERAL_8CM", np.array([0.0, 0.09, 0.0]), None, 2),
        ("MISS_HIGH_10CM", np.array([0.0, 0.0, 0.11]), 0.05, 3),
        ("COLLIDE_LOW_TABLE", np.array([0.08, -0.06, -0.07]), None, 2),
        ("WRONG_SPOT_15CM", np.array([0.12, -0.11, 0.0]), None, 3),
    ]
    b_refs = [c for c in cases if c["track"] == "B"]
    for ci, b_case in enumerate(b_refs[:12]):
        err_name, delta_xyz, force_g, bad_stage_1idx = injections[ci % len(injections)]
        ep = next((e for e in episodes if str(e["ep_dir"]) == b_case.get("ep_dir") and b_case["d0"] in e["states"]), None)
        if ep is None:
            continue
        d0 = b_case["d0"]
        seq = [d for d in range(d0, d0 + 5) if d in ep["states"]]
        if len(seq) < 5:
            continue
        arm = b_case["stages"][0]["arm"]
        other = "right" if arm == "left" else "left"
        other_stat = _is_other_wrist_stationary(ep, seq, other)
        rig = _make_rig(ep, seq[0], arm, other_stat)
        if rig is None:
            continue
        table_z = float(ep["states"][d0]["table_z"])
        traj = []
        notes: dict[int, str] = {}
        for step_i, d in enumerate(seq[1:], start=1):
            xyz = ep["states"][d][arm].copy()
            g_val = float(ep["states"][d]["lg" if arm == "left" else "rg"])
            is_hold = "HOLD" in str(ep["states"][d]["ls" if arm == "left" else "rs"])
            if step_i >= bad_stage_1idx:
                if err_name == "COLLIDE_LOW_TABLE":
                    xyz = xyz + np.array([delta_xyz[0], delta_xyz[1], 0.0])
                    xyz[2] = table_z - 0.015
                else:
                    xyz = xyz + delta_xyz
                if force_g is not None:
                    g_val = force_g
                if step_i == bad_stage_1idx:
                    notes[step_i] = ""  # keep summary honest (no leaking ground truth label to decision model!)
            traj.append((arm, xyz, g_val, is_hold))
        ops, rollout = _build_rollout_and_ops(ep, seq[0], traj, injected_err_note=notes)
        cid = f"C_{err_name[:12]}_{ep['task'][:12]}_{ci:02d}"
        _save_case(
            cases,
            case_id=cid,
            track="C",
            ep=ep,
            d0=seq[0],
            ops=ops,
            rollout=rollout,
            rig=rig,
            k_true=bad_stage_1idx - 1,
            error_type=err_name,
        )

    manifest = {
        "n_cases": len(cases),
        "track_counts": {t: sum(1 for c in cases if c["track"] == t) for t in ("A", "B", "C")},
        "cases": cases,
    }
    m_path = EVAL_ROOT / "manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2))
    print(f"Saved {len(cases)} cases -> {m_path}")
    print("Track counts:", manifest["track_counts"])
    _render_gripper_profiles_gallery(EVAL_ROOT / "gripper_profiles_gallery.jpg")
    _render_step0_projection_proof(episodes, EVAL_ROOT / "step0_projection_proof.jpg")


if __name__ == "__main__":
    main()
