"""Thread-safe CoRobot observation/action-chunk bridge between WebSocket BaseAgent and VLM EpisodeRunner."""

from __future__ import annotations

import os
import threading
import time
from typing import Any

import cv2
import numpy as np

from rc.corobot import Image, Observation, hold_result, validate_result

from .core_hw.state import CANON_TO_WIRE_CAM, Snapshot, canon_cam_name
from .core_hw.urdf_spec import RobotSpec, infer_robot_config, normalize_camera_calibration

TERMINAL_HOLD_HORIZON = 540  # Post-finish hold horizon for physical settling
FIXED_BODY_RUNTIMES = frozenset({"mujoco", "libuipc", "newton"})
INTERVAL_HISTORY_RUNTIMES = frozenset({"libuipc", "newton"})


def _default_step_chunk_timeout_s() -> float:
    """Default wall-clock timeout waiting for next simulation observation after dispatch."""
    raw = os.environ.get("GENIESIM_INFER_RECV_TIMEOUT_SEC", "600")
    try:
        base = float(raw)
    except (TypeError, ValueError):
        base = 600.0
    return float(min(540.0, max(360.0, base - 45.0)))


class EpisodeClosedError(RuntimeError):
    """Raised in EpisodeRunner thread when the simulator closed or advanced to terminal state."""

    def __init__(self, message: str = "Episode closed", *, delivered_at: int | None = None):
        super().__init__(message)
        self.delivered_at = delivered_at


class StaleObservationAfterHoldError(RuntimeError):
    """Raised when a pre-hold planned action would execute against a materially changed scene."""

    def __init__(self, reason: str, latest_snap: Snapshot):
        super().__init__(reason)
        self.reason = reason
        self.latest_snap = latest_snap


_FINE_CONTACT_TAGS = (
    "insert",
    "seat",
    "grasp",
    "pinch",
    "close",
    "release",
    "open",
    "place",
    "press",
    "push",
    "pull",
    "hook",
    "hang",
    "pour",
    "scoop",
    "scrape",
    "wipe",
    "flip",
    "handoff",
    "align_opposing",
    "intercept",
)


def verify_post_hold_consistency(
    base_snap: Snapshot,
    latest_snap: Snapshot,
    chunk: dict[str, Any],
    robot: RobotSpec,
    *,
    hold_delta: int = 1,
    tag: str = "",
    held_eff_cmd: dict[str, np.ndarray] | None = None,
) -> tuple[bool, str]:
    """Validate that a pre-hold planned chunk is still safe to dispatch on `latest_snap`."""
    if getattr(latest_snap, "episode_done", False):
        return False, "episode_done"
    if int(hold_delta) > 3:
        return False, f"too_many_holds({int(hold_delta)})"

    max_arm_dq = 0.0
    max_grip_dg = 0.0
    max_hand_de = 0.0
    for arm in ("left", "right"):
        if arm not in base_snap.arms or arm not in latest_snap.arms:
            continue
        q0 = np.asarray(base_snap.arms[arm].joints, dtype=np.float64)
        q1 = np.asarray(latest_snap.arms[arm].joints, dtype=np.float64)
        if q0.shape == q1.shape and q0.size:
            dq = float(np.max(np.abs(q1 - q0)))
            max_arm_dq = max(max_arm_dq, dq)
            if dq > 0.020:
                return False, f"{arm}_arm_drifted({dq:.4f}rad)"
        dg = abs(float(latest_snap.arms[arm].grip) - float(base_snap.arms[arm].grip))
        max_grip_dg = max(max_grip_dg, dg)
        if dg > 0.04:
            return False, f"{arm}_grip_drifted({dg:.3f})"
        if robot.eff_dim > 1:
            e0 = np.asarray(base_snap.arms[arm].raw_effector, dtype=np.float64)
            e1 = np.asarray(latest_snap.arms[arm].raw_effector, dtype=np.float64)
            if e0.shape == e1.shape and e0.size:
                de = float(np.max(np.abs(e1 - e0)))
                max_hand_de = max(max_hand_de, de)
                if de > 0.08:
                    return False, f"{arm}_hand_drifted({de:.3f})"
        arm_cmd = chunk.get(f"{arm}_arm") or {}
        vals = arm_cmd.get("values") or []
        if vals and arm_cmd.get("kind") == "JOINT_ABS":
            qc0 = np.asarray(vals[0], dtype=np.float64)
            if qc0.shape == q1.shape and qc0.size:
                jump = float(np.max(np.abs(qc0 - q1)))
                if jump > 0.12:
                    return False, f"{arm}_chunk_start_jump({jump:.4f}rad)"

    max_aux_da = 0.0
    for attr in ("waist", "head"):
        a0 = np.asarray(getattr(base_snap, attr, ()), dtype=np.float64)
        a1 = np.asarray(getattr(latest_snap, attr, ()), dtype=np.float64)
        if a0.size and a0.shape == a1.shape:
            da = float(np.max(np.abs(a1 - a0)))
            max_aux_da = max(max_aux_da, da)
            if da > 0.020:
                return False, f"{attr}_drifted({da:.4f}rad)"

    wheels = chunk.get("wheels") or {}
    w_vals = wheels.get("values") or []
    if w_vals:
        w_arr = np.asarray(w_vals, dtype=np.float64)
        if w_arr.size and float(np.max(np.abs(w_arr))) > 1e-5 and int(hold_delta) >= 2:
            return False, f"wheel_delta_too_many_holds({int(hold_delta)})"

    # Require non-empty consistent camera views and depth availability before releasing pre-hold motion.
    cams0 = {k for k, v in (base_snap.images or {}).items() if isinstance(v, np.ndarray) and v.size > 0}
    cams1 = {k for k, v in (latest_snap.images or {}).items() if isinstance(v, np.ndarray) and v.size > 0}
    if not cams0 or not cams1:
        return False, "missing_camera_images"
    if cams0 != cams1:
        return False, f"camera_set_changed({sorted(cams0)}->{sorted(cams1)})"
    depths0 = {k for k, v in (base_snap.depths or {}).items() if isinstance(v, np.ndarray) and v.size > 0}
    depths1 = {k for k, v in (latest_snap.depths or {}).items() if isinstance(v, np.ndarray) and v.size > 0}
    if depths0 - depths1:
        return False, f"missing_depth_cameras({sorted(depths0 - depths1)})"

    strict_rgb_ok = True
    for cname in sorted(cams0):
        im0 = base_snap.images[cname]
        im1 = latest_snap.images[cname]
        if im0.shape != im1.shape:
            return False, f"{cname}_rgb_resized"
        if float(np.std(im0)) > 2.0 and float(np.std(im1)) < 0.5:
            return False, f"{cname}_rgb_blanked"
        f0 = cv2.GaussianBlur(np.ascontiguousarray(im0[:, :, :3], dtype=np.float32), (3, 3), 0)
        f1 = cv2.GaussianBlur(np.ascontiguousarray(im1[:, :, :3], dtype=np.float32), (3, 3), 0)
        px_diff = np.max(np.abs(f1 - f0), axis=2)
        mean_d = float(np.mean(px_diff))
        if mean_d > 4.5:
            return False, f"{cname}_rgb_changed(mean={mean_d:.1f})"
        h, w = px_diff.shape
        gh = max(4, min(h, h // 8 if h >= 32 else h))
        gw = max(4, min(w, w // 8 if w >= 32 else w))
        patch_d = cv2.resize(px_diff, (gw, gh), interpolation=cv2.INTER_AREA)
        max_patch = float(np.max(patch_d))
        active_px = int(np.count_nonzero(px_diff > 18.0))
        min_cluster_px = max(12, min(48, (h * w) // 5000))
        if max_patch > 14.0 or active_px >= min_cluster_px:
            return False, f"{cname}_local_rgb_changed(max_patch={max_patch:.1f},active_px={active_px})"
        if mean_d > 2.5 or max_patch > 9.0 or active_px >= max(6, min_cluster_px // 2):
            strict_rgb_ok = False

    strict_depth_ok = True
    for cname in ("head", "left_wrist", "right_wrist"):
        d0 = base_snap.depth(cname)
        d1 = latest_snap.depth(cname)
        if isinstance(d0, np.ndarray) and isinstance(d1, np.ndarray) and d0.ndim >= 2 and d1.ndim >= 2:
            if d0.shape != d1.shape:
                return False, f"{cname}_depth_resized"
            step = 2 if max(d0.shape[:2]) >= 960 else 1
            d0s = d0[::step, ::step]
            d1s = d1[::step, ::step]
            v0 = np.isfinite(d0s) & (d0s >= 0.04) & (d0s <= 2.5)
            v1 = np.isfinite(d1s) & (d1s >= 0.04) & (d1s <= 2.5)
            valid = v0 & v1
            dz_map = np.where(valid, np.abs(d1s - d0s), 0.0).astype(np.float32)
            if int(np.count_nonzero(valid)) >= 200:
                p98_z = float(np.percentile(dz_map[valid], 98.0))
                if p98_z > 0.015:
                    return False, f"{cname}_depth_changed(p98={p98_z:.3f}m)"
            dh, dw = dz_map.shape[:2]
            patch_dz = cv2.resize(dz_map, (max(4, dw // 6), max(4, dh // 6)), interpolation=cv2.INTER_AREA)
            active_dz = int(np.count_nonzero(dz_map > 0.010))
            min_dz_px = max(10, min(36, (dh * dw) // 6000))
            max_patch_dz = float(np.max(patch_dz))
            if max_patch_dz > 0.008 or active_dz >= min_dz_px:
                return False, f"{cname}_local_depth_changed(max_patch={max_patch_dz:.3f}m,active_px={active_dz})"
            xor_v = (v0 ^ v1).astype(np.float32)
            patch_xor = cv2.resize(xor_v, (max(4, dw // 6), max(4, dh // 6)), interpolation=cv2.INTER_AREA)
            max_patch_xor = float(np.max(patch_xor))
            if max_patch_xor > 0.45:
                return False, f"{cname}_depth_silhouette_changed(max_patch={max_patch_xor:.2f})"
            if max_patch_dz > 0.005 or active_dz >= max(5, min_dz_px // 2) or max_patch_xor > 0.25:
                strict_depth_ok = False

    strict_static = (
        int(hold_delta) == 1
        and max_arm_dq <= 0.008
        and max_grip_dg <= 0.02
        and max_hand_de <= 0.03
        and max_aux_da <= 0.008
        and strict_rgb_ok
        and strict_depth_ok
    )

    # Fine-contact, grasp, effector actuation, or tight surface/bimanual approaches must re-confirm
    # unless a single hold left the entire robot and multi-camera scene strictly static.
    tag_l = str(tag or "").strip().lower()
    is_pure_wait = tag_l == "wait"
    if not is_pure_wait:
        if "intercept" in tag_l:
            return False, f"fine_contact_requires_reconfirm({tag_l})"
        if not strict_static:
            if any(tok in tag_l for tok in _FINE_CONTACT_TAGS):
                return False, f"fine_contact_requires_reconfirm({tag_l})"

            for arm, eff_key in (("left", "left_effector"), ("right", "right_effector")):
                if arm not in latest_snap.arms or not chunk.get(eff_key):
                    continue
                e_arr = np.asarray(chunk[eff_key], dtype=np.float64)
                e_cur = np.asarray(latest_snap.arms[arm].raw_effector, dtype=np.float64).reshape(-1)
                eff_thresh = 0.06 if robot.eff_dim > 1 else 0.03
                if e_arr.ndim == 2 and e_arr.shape[1] == e_cur.size and e_cur.size > 0 and e_arr.shape[0] > 0:
                    e_ref = None
                    if held_eff_cmd and arm in held_eff_cmd:
                        cand = np.asarray(held_eff_cmd[arm], dtype=np.float64).reshape(-1)
                        if cand.shape == e_cur.shape:
                            e_ref = cand
                    if e_ref is None:
                        e_ref = e_cur
                    eff_delta = max(
                        float(np.max(np.abs(e_arr - e_ref[None, :]))),
                        float(np.max(np.abs(e_arr[-1] - e_arr[0]))),
                    )
                    if eff_delta > eff_thresh:
                        return False, f"{arm}_effector_actuation_requires_reconfirm({eff_delta:.3f})"

            q_waist_cur = (
                np.asarray(latest_snap.waist, dtype=np.float64)
                if getattr(latest_snap, "waist", None) is not None and latest_snap.waist.size
                else None
            )
            moving_end_q: dict[str, np.ndarray] = {}
            for arm in ("left", "right"):
                if arm not in latest_snap.arms:
                    continue
                q_cur = np.asarray(latest_snap.arms[arm].joints, dtype=np.float64).reshape(-1)
                arm_cmd = chunk.get(f"{arm}_arm") or {}
                vals = arm_cmd.get("values") or []
                if not vals or arm_cmd.get("kind", "JOINT_ABS") != "JOINT_ABS":
                    continue
                q_arr = np.asarray(vals, dtype=np.float64)
                if q_arr.ndim != 2 or q_arr.shape[0] == 0 or q_arr.shape[1] != q_cur.size:
                    continue
                if float(np.max(np.abs(q_arr - q_cur[None, :]))) <= 0.005:
                    continue
                q_end = q_arr[-1]
                moving_end_q[arm] = q_end
                p_g0 = robot.fk(arm, q_cur, offset_local=robot.grasp_offset_xyz, q_waist=q_waist_cur)[:3, 3]
                p_g1 = robot.fk(arm, q_end, offset_local=robot.grasp_offset_xyz, q_waist=q_waist_cur)[:3, 3]
                p_t0 = robot.fk(arm, q_cur, offset_local=robot.tip_offset_xyz, q_waist=q_waist_cur)[:3, 3]
                p_t1 = robot.fk(arm, q_end, offset_local=robot.tip_offset_xyz, q_waist=q_waist_cur)[:3, 3]
                stroke_m = max(float(np.linalg.norm(p_g1 - p_g0)), float(np.linalg.norm(p_t1 - p_t0)))
                if 0.001 <= stroke_m <= 0.045:
                    return False, f"{arm}_fine_servo_requires_reconfirm(stroke={stroke_m * 1000.0:.1f}mm)"
                if bool(getattr(robot, "_table_z_locked", False)) and min(float(p_g1[2]), float(p_t1[2])) <= float(robot.table_z) + 0.065:
                    return False, f"{arm}_near_surface_contact_requires_reconfirm"

            if moving_end_q and "left" in latest_snap.arms and "right" in latest_snap.arms:
                ql_end = moving_end_q.get("left", np.asarray(latest_snap.arms["left"].joints, dtype=np.float64).reshape(-1))
                qr_end = moving_end_q.get("right", np.asarray(latest_snap.arms["right"].joints, dtype=np.float64).reshape(-1))
                p_l_end = robot.fk("left", ql_end, offset_local=robot.grasp_offset_xyz, q_waist=q_waist_cur)[:3, 3]
                p_r_end = robot.fk("right", qr_end, offset_local=robot.grasp_offset_xyz, q_waist=q_waist_cur)[:3, 3]
                if float(np.linalg.norm(p_l_end - p_r_end)) <= 0.14:
                    return False, "bimanual_close_contact_requires_reconfirm"

    return True, "verified_consistent"


def parse_action_contract(obs: Observation, *, runtime: str = "isaac") -> dict[str, Any]:
    """Infer live backend channel allowances, chunk cap, and joint bounds from an observation."""
    contract = obs.raw.get("action_contract")
    has_contract = isinstance(contract, dict)
    rt = str(runtime or "isaac").strip().lower()

    allow_waist = len(obs.waist_joints) > 0
    allow_head = len(obs.head_joints) > 0
    allow_chassis = len(obs.chassis) > 0
    allow_history = not has_contract
    max_chunk_size: int | None = 256 if rt == "mujoco" else None
    action_time_scale = 2.0 if rt == "mujoco" else 1.0
    substep_quintic = rt == "mujoco" and not has_contract
    bounds: tuple[np.ndarray, np.ndarray] | None = None

    if has_contract:
        order = contract.get("order")
        if isinstance(order, (list, tuple)) and order:
            order_l = [str(item).lower() for item in order]
            allow_waist = any("waist" in item or "torso" in item for item in order_l)
            allow_head = any("head" in item for item in order_l)
            allow_chassis = any("wheel" in item or "chassis" in item for item in order_l)
            allow_history = any("history" in item for item in order_l)
        if "history" in contract or "hist_frame_interval" in contract:
            allow_history = True
        mc = contract.get("max_chunk_size")
        if isinstance(mc, (int, np.integer)) and int(mc) > 0:
            max_chunk_size = int(mc)
        ats = contract.get("action_time_scale")
        if isinstance(ats, (int, float, np.integer, np.floating)) and np.isfinite(float(ats)) and float(ats) > 0.0:
            action_time_scale = max(1.0, float(ats))
        if "interpolation" in contract:
            substep_quintic = "quintic" in str(contract.get("interpolation") or "").lower()
        raw_bounds = contract.get("bounds")
        if isinstance(raw_bounds, (list, tuple)) and raw_bounds:
            try:
                b_arr = np.asarray(raw_bounds, dtype=np.float64)
                if b_arr.ndim == 2 and b_arr.shape[1] == 2 and np.all(np.isfinite(b_arr)):
                    bounds = (b_arr[:, 0], b_arr[:, 1])
            except Exception:
                bounds = None

    if rt in FIXED_BODY_RUNTIMES:
        # Fixed body does not imply fixed sensing. Some backends accept a
        # scalar capture interval and return head-only JPEG sequences.
        if not has_contract:
            allow_waist = False
            allow_head = False
            allow_chassis = False
            allow_history = rt in INTERVAL_HISTORY_RUNTIMES

    return {
        "has_contract": has_contract,
        "runtime": rt,
        "allow_waist": allow_waist,
        "allow_head": allow_head,
        "allow_chassis": allow_chassis,
        "allow_history": allow_history,
        "max_chunk_size": max_chunk_size,
        "action_time_scale": action_time_scale,
        "substep_quintic": substep_quintic,
        "bounds": bounds,
    }


def _resample_2d(rows: list[list[float]], target_len: int) -> list[list[float]]:
    n = len(rows)
    if n <= target_len or target_len <= 0:
        return rows
    idx = np.round(np.linspace(0, n - 1, target_len)).astype(int)
    return [list(rows[int(i)]) for i in idx]


def _clip_rows(rows: list[list[float]], lo: np.ndarray, hi: np.ndarray) -> list[list[float]]:
    arr = np.asarray(rows, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != lo.size:
        return rows
    return np.clip(arr, lo[None, :], hi[None, :]).astype(float).tolist()


def sanitize_chunk_for_caps(
    chunk: dict[str, Any],
    caps: dict[str, Any],
    *,
    arm_dof: int,
    eff_dim: int,
) -> dict[str, Any]:
    """Enforce live backend capability gating (optional channels, history, chunk cap, joint bounds)."""
    out = dict(chunk)
    previous_interval = out.pop("hist_frame_interval", 0)
    if not caps.get("allow_waist", True):
        out.pop("waist", None)
    if not caps.get("allow_head", True):
        out.pop("head", None)
    if not caps.get("allow_chassis", True):
        out.pop("wheels", None)
    if not caps.get("allow_history", True):
        out.pop("history", None)
    elif caps.get("runtime") in INTERVAL_HISTORY_RUNTIMES:
        # Keep an already converted chunk valid if it is sanitized again.
        history = out.pop("history", None)
        interval = history.get("interval", 0) if isinstance(history, dict) else previous_interval
        if type(interval) is int and interval > 0:
            out["hist_frame_interval"] = interval

    max_h = caps.get("max_chunk_size")
    if isinstance(max_h, int) and max_h > 0:
        for key in ("left_arm", "right_arm", "waist", "head", "wheels"):
            blk = out.get(key)
            if isinstance(blk, dict) and isinstance(blk.get("values"), list) and len(blk["values"]) > max_h:
                nb = dict(blk)
                nb["values"] = _resample_2d(blk["values"], max_h)
                out[key] = nb
        for key in ("left_effector", "right_effector"):
            vals = out.get(key)
            if isinstance(vals, list) and len(vals) > max_h:
                out[key] = _resample_2d(vals, max_h)

    bounds = caps.get("bounds")
    if bounds is not None:
        lo, hi = bounds
        lo = np.asarray(lo, dtype=np.float64).copy()
        hi = np.asarray(hi, dtype=np.float64).copy()
        if lo.size == 2 * arm_dof + 2 * eff_dim:
            if caps.get("runtime") == "mujoco":
                eps = np.minimum(0.015, 0.02 * np.maximum(hi - lo, 0.0))
                margin_mask = (hi - lo) > 0.04
                lo = np.where(margin_mask, lo + eps, lo)
                hi = np.where(margin_mask, hi - eps, hi)
            s_la = slice(0, arm_dof)
            s_ra = slice(arm_dof, 2 * arm_dof)
            s_le = slice(2 * arm_dof, 2 * arm_dof + eff_dim)
            s_re = slice(2 * arm_dof + eff_dim, 2 * arm_dof + 2 * eff_dim)
            for key, sl in (("left_arm", s_la), ("right_arm", s_ra)):
                blk = out.get(key)
                if isinstance(blk, dict) and blk.get("kind", "JOINT_ABS") == "JOINT_ABS" and isinstance(blk.get("values"), list):
                    nb = dict(blk)
                    nb["values"] = _clip_rows(blk["values"], lo[sl], hi[sl])
                    out[key] = nb
            for key, sl in (("left_effector", s_le), ("right_effector", s_re)):
                vals = out.get(key)
                if isinstance(vals, list):
                    out[key] = _clip_rows(vals, lo[sl], hi[sl])
    return out


def snapshot_from_observation(
    obs: Observation,
    robot: RobotSpec,
    *,
    seq: int,
    dispatch_count: int,
    runtime: str = "isaac",
    sim_steps: int | None = None,
) -> Snapshot:
    """Convert raw `rc.corobot.Observation` into normalized `Snapshot` in `base_link`."""
    arms = robot.decode_arms(
        arm_joints=obs.arm_joints,
        grippers=obs.grippers,
        waist=obs.waist_joints,
        head=obs.head_joints,
    )
    images: dict[str, np.ndarray] = {}
    depths: dict[str, np.ndarray] = {}
    calibrations: dict[str, dict[str, Any]] = {}

    for cname in ("head", "left_wrist", "right_wrist"):
        wire = CANON_TO_WIRE_CAM[cname]
        if wire in obs.images:
            images[cname] = obs.rgb(wire)
            cal = obs.calibration(wire)
            if cal is not None:
                calibrations[cname] = normalize_camera_calibration(cal)
        dm = obs.depth(wire)
        if dm is not None:
            depths[cname] = dm

    waist = np.asarray(obs.waist_joints, dtype=np.float64)
    head = np.asarray(obs.head_joints, dtype=np.float64)
    chassis = np.asarray(obs.chassis, dtype=np.float64)
    end_pose_bl = (obs.states.get("end_pose") or {}).get("base_link") or {}
    caps = parse_action_contract(obs, runtime=runtime)

    hist_frames: list[dict[str, np.ndarray]] = []
    raw_hist = obs.history or {}
    if isinstance(raw_hist, dict):
        for frame_entry in raw_hist.get("images") or ():
            if not isinstance(frame_entry, dict):
                continue
            decoded: dict[str, np.ndarray] = {}
            for cname in ("head", "left_wrist", "right_wrist"):
                rec = frame_entry.get(CANON_TO_WIRE_CAM[cname])
                if isinstance(rec, dict) and rec.get("image_data") is not None:
                    try:
                        img_obj = Image(
                            encoding=str(rec.get("encoding", "JPEG")),
                            data=bytes(rec["image_data"]),
                            height=int(rec.get("height", 0)),
                            width=int(rec.get("width", 0)),
                        )
                        decoded[cname] = img_obj.to_rgb()
                    except Exception:
                        pass
            if decoded:
                hist_frames.append(decoded)

    actual_steps = (dispatch_count * 30) if sim_steps is None else int(sim_steps)
    return Snapshot(
        seq=seq,
        step=actual_steps,
        dispatch_count=dispatch_count,
        sim_time_s=round(actual_steps / 30.0, 3),
        arms=arms,
        waist=waist,
        head=head,
        chassis=chassis,
        images=images,
        depths=depths,
        calibrations=calibrations,
        end_pose_bl=end_pose_bl,
        task_name=str(obs.task_name or ""),
        prompt=str(obs.prompt or ""),
        segments=list(obs.segments or []),
        timestamps=dict(obs.timestamps or {}),
        robot_type=str(obs.robot_type or ""),
        ee_type=str(obs.ee_type or ""),
        runtime=str(runtime or "isaac").strip().lower(),
        episode_done=bool(obs.episode_done),
        history_frames=hist_frames,
        allow_waist=bool(caps["allow_waist"]),
        allow_head=bool(caps["allow_head"]),
        allow_chassis=bool(caps["allow_chassis"] and robot.cfg_spec.chassis_dim > 0),
        max_chunk_size=caps["max_chunk_size"],
        action_time_scale=float(caps["action_time_scale"]),
        substep_quintic=bool(caps["substep_quintic"]),
    )


class CoRobotBridge:
    """Two-way rendezvous connecting synchronous `BaseAgent.decide()` to the VLM worker thread."""

    def __init__(
        self,
        robot: RobotSpec,
        *,
        runtime: str = "isaac",
        action_budget_s: float | None = None,
        preserve_session_on_deadline: bool = False,
    ):
        self.robot = robot
        self.runtime = str(runtime or "isaac")
        self.action_budget_s = float(action_budget_s) if action_budget_s else None
        self.preserve_session_on_deadline = bool(preserve_session_on_deadline)
        self.reply_deadline: float | None = None
        self.model_reply_received = threading.Event()
        rt_l = self.runtime.lower()
        fixed_rt = rt_l in FIXED_BODY_RUNTIMES
        self._caps: dict[str, Any] = {
            "has_contract": False,
            "runtime": rt_l,
            "allow_waist": (not fixed_rt) and robot.cfg_spec.waist_dim > 0,
            "allow_head": (not fixed_rt) and robot.cfg_spec.head_dim > 0,
            "allow_chassis": (not fixed_rt) and robot.cfg_spec.chassis_dim > 0,
            "allow_history": not fixed_rt or self.runtime in INTERVAL_HISTORY_RUNTIMES,
            "max_chunk_size": 256 if rt_l == "mujoco" else None,
            "action_time_scale": 2.0 if rt_l == "mujoco" else 1.0,
            "substep_quintic": rt_l == "mujoco",
            "bounds": None,
        }
        self._cond = threading.Condition()
        self._latest_obs: Observation | None = None
        self._latest_snap: Snapshot | None = None
        self._model_observed_snap: Snapshot | None = None
        self._obs_seq = 0
        self._observed_seq = 0
        self._min_action_seq = 0
        self._timeout_holds = 0
        self._observed_hold_gen = 0
        self._sim_steps = 0
        self._delivered_chunks = 0
        self._last_delivered_on_seq = -1
        self._last_delivered_eff: dict[str, np.ndarray] = {}
        self.last_step_post_hold_verified = False
        self._pending_chunk: dict[str, Any] | None = None
        self._waiting_for_chunk = False
        self._transient_outage: Any = None
        self._outage_waiting_for_retry = False
        self._finished = False
        self._finish_summary = ""
        self._closed = False
        self._aborted_error: Exception | None = None

    @classmethod
    def from_observation(
        cls,
        obs: Observation,
        robot_config: str | None = None,
        *,
        runtime: str = "isaac",
        action_budget_s: float | None = None,
        preserve_session_on_deadline: bool = False,
    ) -> "CoRobotBridge":
        rc = robot_config or infer_robot_config(
            robot_type=obs.robot_type,
            ee_type=obs.ee_type,
            arm_len=len(obs.arm_joints),
            waist_len=len(obs.waist_joints),
            grip_len=len(obs.grippers),
            chassis_len=len(obs.chassis),
        )
        return cls(
            RobotSpec(robot_config=rc),
            runtime=runtime,
            action_budget_s=action_budget_s,
            preserve_session_on_deadline=preserve_session_on_deadline,
        )

    def _update_caps(self, obs: Observation) -> None:
        self._caps = parse_action_contract(obs, runtime=self.runtime)
        self._caps["allow_chassis"] = bool(self._caps["allow_chassis"] and self.robot.cfg_spec.chassis_dim > 0)

    def _terminal_hold_chunk(self, obs: Observation) -> dict[str, Any]:
        max_h = self._caps.get("max_chunk_size")
        term_h = min(TERMINAL_HOLD_HORIZON, int(max_h)) if isinstance(max_h, int) and max_h > 0 else TERMINAL_HOLD_HORIZON
        out = hold_result(obs, horizon=term_h)
        out["need_depth"] = True
        out["episode_done"] = True
        return sanitize_chunk_for_caps(
            out,
            self._caps,
            arm_dof=self.robot.arm_dof,
            eff_dim=self.robot.eff_dim,
        )

    def set_reply_deadline(self, deadline: float | None) -> None:
        """Thread-safely update the per-dispatch reply deadline and wake waiters."""
        with self._cond:
            self.reply_deadline = deadline
            self.model_reply_received.clear()
            self._cond.notify_all()

    def prime_initial_observation(self, obs: Observation, *, dispatch_count: int = 0) -> Snapshot:
        """Populate initial step-0 snapshot for task card setup without bumping wait sequence."""
        self._update_caps(obs)
        snap = snapshot_from_observation(
            obs, self.robot, seq=0, dispatch_count=dispatch_count, runtime=self.runtime, sim_steps=0
        )
        with self._cond:
            self._sim_steps = 0
            self._observed_seq = 0
            self._min_action_seq = 0
            self._observed_hold_gen = self._timeout_holds
            self._latest_obs = obs
            self._latest_snap = snap
            self._model_observed_snap = snap
            for arm in ("left", "right"):
                if arm in snap.arms:
                    self._last_delivered_eff[arm] = np.asarray(
                        snap.arms[arm].raw_effector, dtype=np.float64
                    ).reshape(-1).copy()
            self._cond.notify_all()
        return snap

    def record_observed_snapshot(self, snap: Snapshot | None = None) -> Snapshot | None:
        """Record the latest snapshot observed by the active VLM/REPL reasoning step."""
        with self._cond:
            target = snap if snap is not None else self._latest_snap
            if target is None:
                return None
            target_seq = int(getattr(target, "seq", -1))
            if self.preserve_session_on_deadline and target_seq < int(self._min_action_seq):
                if self._model_observed_snap is None:
                    self._model_observed_snap = target
                    self._observed_seq = target_seq
                return self._model_observed_snap
            self._model_observed_snap = target
            self._observed_seq = target_seq
            self._observed_hold_gen = self._timeout_holds
            return target

    def has_unobserved_timeout_hold(self) -> bool:
        """True when a timeout hold happened and its post-hold snapshot has not been observed yet."""
        with self._cond:
            return bool(
                self.preserve_session_on_deadline
                and (
                    self._timeout_holds > self._observed_hold_gen
                    or int(self._min_action_seq) > int(self._observed_seq)
                )
            )

    def await_post_hold_snapshot(self, *, timeout_s: float = 2.0) -> Snapshot:
        """Block briefly until a post-hold observation (`seq >= _min_action_seq`) arrives."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            while (
                not self._closed
                and not self._finished
                and self._aborted_error is None
                and (self._latest_snap is None or int(self._obs_seq) < int(self._min_action_seq))
            ):
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                self._cond.wait(timeout=min(0.1, rem))
            if self._aborted_error is not None:
                raise self._aborted_error
            if self._latest_snap is None:
                raise EpisodeClosedError("Episode closed before post-hold snapshot")
            return self._latest_snap

    def push_observation(self, obs: Observation, *, dispatch_count: int) -> Snapshot:
        """Called on server asyncio thread when a new CoRobot request arrives."""
        self._update_caps(obs)
        with self._cond:
            sim_steps_now = int(self._sim_steps)
        snap = snapshot_from_observation(
            obs,
            self.robot,
            seq=self._obs_seq,
            dispatch_count=dispatch_count,
            runtime=self.runtime,
            sim_steps=sim_steps_now,
        )
        with self._cond:
            self._obs_seq += 1
            snap.seq = self._obs_seq
            self._latest_obs = obs
            self._latest_snap = snap
            if self._model_observed_snap is None and self._timeout_holds == 0:
                self._model_observed_snap = snap
                self._observed_seq = int(snap.seq)
            if self.action_budget_s is not None and self.reply_deadline is None:
                self.reply_deadline = time.monotonic() + self.action_budget_s
                self.model_reply_received.clear()
            self._waiting_for_chunk = True
            self._cond.notify_all()
        return snap

    def latest_snapshot(self) -> Snapshot:
        with self._cond:
            while self._latest_snap is None and not self._closed:
                self._cond.wait(timeout=0.5)
            if self._latest_snap is None:
                raise EpisodeClosedError("Episode closed before first snapshot")
            return self._latest_snap

    def await_action_chunk(self, obs: Observation, *, dispatch_count: int, timeout_s: float = 540.0) -> dict[str, Any]:
        """Called on BaseAgent thread inside `decide()`: waits for EpisodeRunner to submit chunk or finish."""
        self.push_observation(obs, dispatch_count=dispatch_count)
        with self._cond:
            self._check_relay_deadline_locked()
            self._check_transient_outage_locked()
            if self._aborted_error is not None:
                raise self._aborted_error
            if self._closed:
                raise EpisodeClosedError("Bridge closed before an action response")
            if self._finished:
                chunk = self._terminal_hold_chunk(obs)
                self._sim_steps += len((chunk.get("left_arm") or {}).get("values") or ())
                return chunk

            if self._transient_outage is None and self._outage_waiting_for_retry:
                self._outage_waiting_for_retry = False
                self._cond.notify_all()

            deadline = time.monotonic() + float(timeout_s)
            if self.reply_deadline is not None:
                deadline = min(deadline, self.reply_deadline)
            while self._pending_chunk is None and not self._finished and not self._closed:
                if self._aborted_error is not None:
                    raise self._aborted_error
                self._check_transient_outage_locked()
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    self._check_relay_deadline_locked()
                    raise TimeoutError(f"EpisodeRunner timed out waiting for action chunk ({timeout_s}s)")
                self._cond.wait(timeout=min(1.0, rem))

            self._check_relay_deadline_locked()
            self._check_transient_outage_locked()
            if self._aborted_error is not None:
                raise self._aborted_error
            if self._closed:
                raise EpisodeClosedError("Bridge closed during await_action_chunk")
            if self._finished and self._pending_chunk is None:
                chunk = self._terminal_hold_chunk(obs)
                self._sim_steps += len((chunk.get("left_arm") or {}).get("values") or ())
                return chunk

            chunk = sanitize_chunk_for_caps(
                dict(self._pending_chunk),
                self._caps,
                arm_dof=self.robot.arm_dof,
                eff_dim=self.robot.eff_dim,
            )
            self._pending_chunk = None
            self._waiting_for_chunk = False
            self._delivered_chunks += 1
            self._last_delivered_on_seq = int(self._obs_seq)
            for arm, eff_key in (("left", "left_effector"), ("right", "right_effector")):
                if chunk.get(eff_key):
                    e_tail = np.asarray(chunk[eff_key][-1], dtype=np.float64).reshape(-1)
                    if e_tail.size:
                        self._last_delivered_eff[arm] = e_tail.copy()
            self._sim_steps += len((chunk.get("left_arm") or {}).get("values") or ())
            self._cond.notify_all()
            chunk.setdefault("need_depth", True)
            return chunk

    def _check_transient_outage_locked(self) -> None:
        if self._transient_outage is not None:
            outage = self._transient_outage
            self._transient_outage = None
            self._pending_chunk = None
            self._waiting_for_chunk = False
            if self.preserve_session_on_deadline:
                self._timeout_holds += 1
                self._min_action_seq = max(int(self._min_action_seq), int(self._obs_seq) + 1)
                self._sim_steps += 1
            else:
                self._closed = True
            self._cond.notify_all()
            raise outage

    def allow_transient_retry(self) -> None:
        """Clear backoff gate so the suspended runner can immediately retry its API call."""
        with self._cond:
            self._outage_waiting_for_retry = False
            self._cond.notify_all()

    def note_backoff_hold(self, obs: Observation, *, dispatch_count: int) -> Snapshot:
        """Record a transport-level retry_backoff 1-step hold without waking or dropping EpisodeRunner."""
        self._update_caps(obs)
        with self._cond:
            sim_steps_now = int(self._sim_steps)
            seq_now = self._obs_seq
        snap = snapshot_from_observation(
            obs,
            self.robot,
            seq=seq_now,
            dispatch_count=dispatch_count,
            runtime=self.runtime,
            sim_steps=sim_steps_now,
        )
        with self._cond:
            self._obs_seq += 1
            snap.seq = self._obs_seq
            self._latest_obs = obs
            self._latest_snap = snap
            self._waiting_for_chunk = False
            self._timeout_holds += 1
            self._min_action_seq = max(int(self._min_action_seq), int(self._obs_seq) + 1)
            self._sim_steps += 1
            self._cond.notify_all()
            return snap

    def yield_for_transient_outage(self, outage: Any, *, max_wait_s: float = 600.0) -> None:
        """Hand current decide() a 1-step hold on transient API outage and pause runner until backoff clears."""
        deadline = time.monotonic() + float(max_wait_s)
        with self._cond:
            if self._aborted_error is not None:
                raise self._aborted_error
            if self._closed or self._finished:
                raise EpisodeClosedError("Episode ended before transient outage hold")
            self._transient_outage = outage
            self._outage_waiting_for_retry = True
            self._cond.notify_all()
            while not self._closed and not self._finished and self._aborted_error is None:
                if (
                    self._transient_outage is None
                    and not self._outage_waiting_for_retry
                    and int(self._obs_seq) >= int(self._min_action_seq)
                ):
                    return
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise outage
                self._cond.wait(timeout=min(0.25, rem))
            if self._aborted_error is not None:
                raise self._aborted_error
            raise EpisodeClosedError("Episode ended during transient outage recovery")

    def _check_relay_deadline_locked(self) -> None:
        if self.reply_deadline is not None and time.monotonic() >= self.reply_deadline:
            self._pending_chunk = None
            self._waiting_for_chunk = False
            if self.preserve_session_on_deadline:
                self._timeout_holds += 1
                self._min_action_seq = max(int(self._min_action_seq), int(self._obs_seq) + 1)
                self._sim_steps += 1
            else:
                self._closed = True
            self._cond.notify_all()
            from .recovery import TemporaryInferenceUnavailable
            raise TemporaryInferenceUnavailable("relay_reply_deadline")

    def step_chunk(
        self,
        chunk: dict[str, Any],
        *,
        timeout_s: float | None = None,
        base_snap: Snapshot | None = None,
        tag: str = "",
    ) -> Snapshot:
        """Called on EpisodeRunner/CAD thread: delivers chunk to simulator and blocks for next Snapshot."""
        eff_timeout = (
            min(135.0, _default_step_chunk_timeout_s())
            if (timeout_s is None and self.action_budget_s is not None)
            else (_default_step_chunk_timeout_s() if timeout_s is None else float(timeout_s))
        )
        out_chunk = sanitize_chunk_for_caps(
            dict(chunk),
            self._caps,
            arm_dof=self.robot.arm_dof,
            eff_dim=self.robot.eff_dim,
        )
        out_chunk.setdefault("need_depth", True)
        validate_result(out_chunk, arm_dof=self.robot.arm_dof, effector_dim=self.robot.eff_dim)
        self.last_step_post_hold_verified = False

        with self._cond:
            deadline = time.monotonic() + eff_timeout
            delivered_before = self._delivered_chunks
            ref_snap = base_snap if base_snap is not None else self._model_observed_snap

            while self._delivered_chunks == delivered_before:
                while not self._closed and not self._finished and self._aborted_error is None:
                    if self.preserve_session_on_deadline:
                        near_expiry = (
                            self.reply_deadline is not None
                            and time.monotonic() >= self.reply_deadline - 0.05
                        )
                        ready = (
                            self._waiting_for_chunk
                            and self._obs_seq >= self._min_action_seq
                            and not near_expiry
                        )
                    else:
                        ready = self._waiting_for_chunk
                    if ready:
                        break
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        if self.action_budget_s is not None:
                            self._closed = True
                            self._cond.notify_all()
                            raise EpisodeClosedError("Relay simulator stopped sending observations")
                        raise TimeoutError("Timed out waiting for simulator readiness in step_chunk")
                    wait_s = (
                        min(0.05, rem)
                        if (self.preserve_session_on_deadline and self._waiting_for_chunk)
                        else min(0.5, rem)
                    )
                    self._cond.wait(timeout=wait_s)
                if self._aborted_error is not None:
                    raise self._aborted_error
                if self._closed:
                    raise EpisodeClosedError("Episode closed before step_chunk could dispatch")
                if self._finished:
                    raise EpisodeClosedError("Episode already finished; no motion dispatched")

                unobserved_holds = int(self._timeout_holds) - int(self._observed_hold_gen)
                ref_predates_hold = (
                    ref_snap is not None and int(self._min_action_seq) > int(getattr(ref_snap, "seq", -1))
                )
                if self.preserve_session_on_deadline and (unobserved_holds > 0 or ref_predates_hold):
                    eff_hold_delta = max(1, unobserved_holds)
                    if ref_snap is not None and self._latest_snap is not None:
                        ok, reason = verify_post_hold_consistency(
                            ref_snap,
                            self._latest_snap,
                            out_chunk,
                            self.robot,
                            hold_delta=eff_hold_delta,
                            tag=tag,
                            held_eff_cmd=self._last_delivered_eff,
                        )
                        if not ok:
                            raise StaleObservationAfterHoldError(reason, self._latest_snap)
                        self.last_step_post_hold_verified = True
                elif not self.preserve_session_on_deadline:
                    self._check_relay_deadline_locked()

                dispatch_at = self._latest_snap.dispatch_count if self._latest_snap is not None else 0
                self._pending_chunk = out_chunk
                self._waiting_for_chunk = False
                self._cond.notify_all()

                while not self._closed and not self._finished and self._aborted_error is None:
                    if self._delivered_chunks > delivered_before:
                        if self._obs_seq > self._last_delivered_on_seq:
                            break
                    elif self._pending_chunk is None:
                        # Deadline expired before await_action_chunk consumed out_chunk.
                        break
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        raise TimeoutError(f"Timed out waiting for next observation after chunk ({eff_timeout}s)")
                    self._cond.wait(timeout=min(0.5, rem))

                if self._aborted_error is not None:
                    raise self._aborted_error
                if self._delivered_chunks == delivered_before:
                    if self._closed:
                        raise EpisodeClosedError("Episode closed before chunk could be delivered", delivered_at=None)
                    if self._finished:
                        raise EpisodeClosedError("Episode finished before chunk could be delivered", delivered_at=None)
                    continue
                if self._closed and (self.reply_deadline is not None or self._latest_snap is None):
                    raise EpisodeClosedError("Episode closed after chunk", delivered_at=dispatch_at)

            assert self._delivered_chunks > delivered_before and self._latest_snap is not None
            self._model_observed_snap = self._latest_snap
            self._observed_seq = int(self._latest_snap.seq)
            self._observed_hold_gen = self._timeout_holds
            return self._latest_snap

    def mark_finished(self, summary: str = "") -> None:
        with self._cond:
            self._finished = True
            self._finish_summary = str(summary)
            self._cond.notify_all()

    def mark_terminal(self, obs: Observation) -> None:
        """Record final terminal observation and wake any thread waiting in step_chunk."""
        self._update_caps(obs)
        with self._cond:
            sim_steps_now = int(self._sim_steps)
            disp_now = int(getattr(self._latest_snap, "dispatch_count", 0)) if self._latest_snap is not None else 0
            next_seq = self._obs_seq + 1
        snap = snapshot_from_observation(
            obs,
            self.robot,
            seq=next_seq,
            dispatch_count=disp_now,
            runtime=self.runtime,
            sim_steps=sim_steps_now,
        )
        snap.episode_done = True
        with self._cond:
            self._obs_seq = max(self._obs_seq + 1, next_seq)
            snap.seq = self._obs_seq
            self._latest_obs = obs
            self._latest_snap = snap
            self._finished = True
            self._waiting_for_chunk = False
            self._cond.notify_all()

    def mark_aborted(self, error: Any) -> None:
        with self._cond:
            self._aborted_error = error if isinstance(error, Exception) else RuntimeError(str(error))
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
