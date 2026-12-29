"""Sub-millimeter same-frame relative visual servoing using exact distorted image Jacobians.

Because both `tip_uv` (actual held tool/object working end) and `target_uv` (hole/hook/slot)
are measured in the SAME image frame, `e_px = target_uv - tip_uv` cancels camera extrinsic
bias AND in-jaw grasp slip. The numerical Jacobian is evaluated through `CameraModel.project`
so OpenCV pinhole and fisheye distortion are handled exactly.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import numpy as np

from ..core_hw.state import ARMS, canon_cam_name
from ..core_hw.urdf_spec import CameraModel
from .perceive import triangulate_rays


def _orthonormal_perp_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u_ax = axis / max(float(np.linalg.norm(axis)), 1e-9)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(float(u_ax[2])) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    b1 = np.cross(u_ax, ref)
    b1 /= max(float(np.linalg.norm(b1)), 1e-9)
    b2 = np.cross(u_ax, b1)
    return b1, b2


def _numerical_cam_jacobian(cam: CameraModel, p_world: np.ndarray, eps: float = 1e-3) -> np.ndarray | None:
    """Exact 2x3 image Jacobian d(u,v)/d(x,y,z) via central finite differences through CameraModel.project."""
    pts = np.repeat(p_world.reshape(1, 3), 6, axis=0)
    for i in range(3):
        pts[2 * i, i] += eps
        pts[2 * i + 1, i] -= eps
    uv, z = cam.project(pts)
    if uv.shape != (6, 2) or not np.all(np.isfinite(uv)) or np.any(z <= 0.02):
        return None
    J = np.zeros((2, 3), dtype=np.float64)
    for i in range(3):
        J[:, i] = (uv[2 * i] - uv[2 * i + 1]) / (2.0 * eps)
    return J


def _crop_template(rgb: np.ndarray, uv: np.ndarray, radius: int = 18) -> np.ndarray | None:
    if rgb is None or rgb.ndim < 2 or rgb.size == 0:
        return None
    h, w = rgb.shape[:2]
    cx, cy = int(round(float(uv[0]))), int(round(float(uv[1])))
    x0, y0 = cx - radius, cy - radius
    x1, y1 = cx + radius + 1, cy + radius + 1
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    patch = rgb[y0:y1, x0:x1]
    gray = cv2.cvtColor(patch[:, :, :3], cv2.COLOR_RGB2GRAY) if patch.ndim == 3 else patch
    if float(np.std(gray)) < 2.0:
        return None
    return gray


def _track_template(rgb: np.ndarray, tpl: np.ndarray, pred_uv: np.ndarray, search_r: int = 24) -> tuple[np.ndarray | None, float]:
    """Locate `tpl` near `pred_uv` via normalized cross-correlation; returns `(uv, score)`."""
    if rgb is None or tpl is None or rgb.size == 0 or tpl.size == 0:
        return None, 0.0
    h, w = rgb.shape[:2]
    th, tw = tpl.shape[:2]
    cx, cy = int(round(float(pred_uv[0]))), int(round(float(pred_uv[1])))
    x0 = max(0, cx - search_r - tw // 2)
    y0 = max(0, cy - search_r - th // 2)
    x1 = min(w, cx + search_r + (tw - tw // 2))
    y1 = min(h, cy + search_r + (th - th // 2))
    if (x1 - x0) < tw or (y1 - y0) < th:
        return None, 0.0
    win = rgb[y0:y1, x0:x1]
    gray = cv2.cvtColor(win[:, :, :3], cv2.COLOR_RGB2GRAY) if win.ndim == 3 else win
    res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if not np.isfinite(max_val):
        return None, 0.0
    uv_hit = np.array(
        [float(x0 + max_loc[0] + tw * 0.5 - 0.5), float(y0 + max_loc[1] + th * 0.5 - 0.5)],
        dtype=np.float64,
    )
    return uv_hit, float(max_val)


def _solve_step(
    cams_used: list[tuple[str, CameraModel, np.ndarray, np.ndarray]],
    p_anchor: np.ndarray,
    *,
    axis_world: np.ndarray | None,
    lateral_only: bool,
    gain: float,
    max_step_m: float,
    damping: float,
) -> dict[str, Any]:
    """Compute one damped least-squares 3D or 2D-lateral relative servo delta."""
    J_blocks: list[np.ndarray] = []
    e_blocks: list[np.ndarray] = []
    ray_dirs: list[np.ndarray] = []
    for cname, cam, tip_uv, tgt_uv in cams_used:
        J_i = _numerical_cam_jacobian(cam, p_anchor)
        if J_i is None:
            return {"ok": False, "reason": f"invalid_jacobian:{cname}"}
        J_blocks.append(J_i)
        e_blocks.append(tgt_uv - tip_uv)
        _, d = cam.ray(tip_uv)
        dn = float(np.linalg.norm(d))
        if dn > 1e-9:
            ray_dirs.append(d / dn)

    J = np.vstack(J_blocks)
    e_px = np.concatenate(e_blocks)
    init_err_px = float(np.linalg.norm(e_px) / math.sqrt(len(cams_used)))

    parallax_deg = 0.0
    if len(ray_dirs) >= 2:
        max_sin = 0.0
        for i in range(len(ray_dirs)):
            for j in range(i + 1, len(ray_dirs)):
                max_sin = max(max_sin, float(np.linalg.norm(np.cross(ray_dirs[i], ray_dirs[j]))))
        parallax_deg = float(math.degrees(math.asin(min(1.0, max_sin))))

    # Constrain to 2D subspace orthogonal to axis_world (or primary viewing ray for 1-view mode)
    u_constrain: np.ndarray | None = None
    if lateral_only:
        if axis_world is not None:
            u_constrain = axis_world / max(float(np.linalg.norm(axis_world)), 1e-9)
        elif len(cams_used) == 1 and ray_dirs:
            u_constrain = ray_dirs[0]

    if u_constrain is not None:
        b1, b2 = _orthonormal_perp_basis(u_constrain)
        B = np.column_stack([b1, b2])  # 3x2
        J_eff = J @ B
        # Scale damping relative to J^T J magnitude (px/m)^2 so step is well-conditioned
        diag_scale = max(1.0, float(np.mean(np.diag(J_eff.T @ J_eff))))
        lam = max(float(damping), 1e-6 * diag_scale)
        A = J_eff.T @ J_eff + lam * np.eye(2, dtype=np.float64)
        sol_2d = np.linalg.solve(A, J_eff.T @ e_px)
        dp_raw = B @ sol_2d
        mode = "lateral_2d"
    else:
        if len(cams_used) < 2 or parallax_deg < 5.0:
            return {
                "ok": False,
                "reason": "insufficient_parallax_for_3d" if len(cams_used) >= 2 else "need_two_views_or_axis_world_for_3d",
                "parallax_deg": round(parallax_deg, 2),
            }
        diag_scale = max(1.0, float(np.mean(np.diag(J.T @ J))))
        lam = max(float(damping), 1e-6 * diag_scale)
        A = J.T @ J + lam * np.eye(3, dtype=np.float64)
        dp_raw = np.linalg.solve(A, J.T @ e_px)
        mode = "full_3d"

    dp = float(gain) * dp_raw
    dp_norm = float(np.linalg.norm(dp))
    clamped = False
    if dp_norm > float(max_step_m) and dp_norm > 1e-9:
        dp = dp * (float(max_step_m) / dp_norm)
        clamped = True

    e_pred = e_px - J @ dp
    pred_err_px = float(np.linalg.norm(e_pred) / math.sqrt(len(cams_used)))
    j_sv = np.linalg.svd(J, compute_uv=False)
    mm_per_px = float(1000.0 / max(1e-6, float(j_sv[-1] if len(cams_used) >= 2 and u_constrain is None else j_sv[0])))
    if u_constrain is not None:
        j_eff_sv = np.linalg.svd(J_eff, compute_uv=False)
        mm_per_px = float(1000.0 / max(1e-6, float(j_eff_sv[0])))

    if axis_world is not None:
        ua = axis_world / max(float(np.linalg.norm(axis_world)), 1e-9)
        lat_vec = dp - float(np.dot(dp, ua)) * ua
    else:
        lat_vec = dp

    return {
        "ok": True,
        "mode": mode,
        "dp": dp,
        "dp_raw": dp_raw,
        "clamped": clamped,
        "initial_err_px": round(init_err_px, 3),
        "expected_residual_px": round(pred_err_px, 3),
        "mm_per_px": round(mm_per_px, 3),
        "parallax_deg": round(parallax_deg, 2),
        "delta_xyz_mm": np.round(dp * 1000.0, 3).tolist(),
        "lateral_delta_mm": np.round(lat_vec * 1000.0, 3).tolist(),
        "per_cam_err_px": {
            cname: np.round(tgt_uv - tip_uv, 2).tolist() for cname, _, tip_uv, tgt_uv in cams_used
        },
    }


def relative_servo_align(
    ctx: Any,
    arm: str,
    observations: dict[str, dict[str, Sequence[float]]],
    *,
    axis_world: Sequence[float] | None = None,
    lateral_only: bool = True,
    frame: str = "auto",
    gain: float = 0.85,
    max_step_m: float = 0.025,
    tol_px: float = 1.5,
    damping: float = 1e-4,
    execute: bool = True,
    auto_track: bool = False,
    max_iters: int = 2,
    ncc_min_score: float = 0.65,
    speed_scale: float = 0.45,
    gentle: bool = True,
    hold_ticks: int = 4,
    capture_views: bool = True,
) -> dict[str, Any]:
    """Align actual held tip to target using same-frame multi-view relative pixel error.

    Parameters
    ----------
    observations : dict
        `{cam_name: {"tip_uv": [u, v], "target_uv": [u, v]}}` for 1 or more cameras.
    axis_world : optional 3-vector
        When `lateral_only=True`, constrains correction strictly orthogonal to `axis_world`.
    auto_track : bool
        When True and `execute=True`, performs bounded NCC template tracking across up to
        `max_iters` (<= 3) iterations without extra VLM turns, aborting cleanly if NCC drops
        below `ncc_min_score`, error fails to decrease, or a contact/slip fault fires.
    """
    if arm not in ARMS:
        return {"ok": False, "reason": f"unknown_arm:{arm!r}", "steps": 0, "dispatches": 0}
    if not isinstance(observations, dict) or not observations:
        return {"ok": False, "reason": "empty_observations", "steps": 0, "dispatches": 0}
    if ctx.runtime is None:
        return {"ok": False, "reason": "runtime_not_bound", "steps": 0, "dispatches": 0}

    ax: np.ndarray | None = None
    if axis_world is not None:
        ax_arr = np.asarray(axis_world, dtype=np.float64).reshape(-1)
        if ax_arr.size != 3 or not np.all(np.isfinite(ax_arr)) or float(np.linalg.norm(ax_arr)) < 1e-9:
            return {"ok": False, "reason": "invalid_axis_world", "steps": 0, "dispatches": 0}
        ax = ax_arr / float(np.linalg.norm(ax_arr))

    snap = ctx.runtime.latest_snapshot()
    ctx.robot.update_reference_joints(snap)
    cams = ctx.robot.all_cameras_for(snap)

    eff_frame = (
        ("held" if arm in ctx.act._held_tip_local else "tip")
        if str(frame).strip().lower() == "auto"
        else str(frame)
    )
    off = ctx.act._frame_offset(eff_frame, arm, snap=snap)
    q0 = ctx.robot.clamp_q(arm, snap.arms[arm].joints)
    T0 = ctx.robot.fk(arm, q0, offset_local=off)
    R0 = T0[:3, :3].copy()
    p_fk = T0[:3, 3].copy()

    # Parse and validate observations
    cams_used: list[tuple[str, CameraModel, np.ndarray, np.ndarray]] = []
    for raw_name, entry in observations.items():
        cname = canon_cam_name(str(raw_name))
        if cname not in cams:
            return {"ok": False, "reason": f"camera_unavailable:{cname}", "steps": 0, "dispatches": 0}
        if not isinstance(entry, dict) or "tip_uv" not in entry or "target_uv" not in entry:
            return {"ok": False, "reason": f"missing_uv_pair:{cname}", "steps": 0, "dispatches": 0}
        tip_uv = np.asarray(entry["tip_uv"], dtype=np.float64).reshape(-1)
        tgt_uv = np.asarray(entry["target_uv"], dtype=np.float64).reshape(-1)
        if tip_uv.size != 2 or tgt_uv.size != 2 or not (np.all(np.isfinite(tip_uv)) and np.all(np.isfinite(tgt_uv))):
            return {"ok": False, "reason": f"invalid_uv:{cname}", "steps": 0, "dispatches": 0}
        cams_used.append((cname, cams[cname], tip_uv, tgt_uv))

    # Optional triangulation of actual observed tip when >=2 views agree (robust to in-jaw slip!)
    p_anchor = p_fk.copy()
    anchor_source = eff_frame
    if len(cams_used) >= 2:
        rays = [cam.ray(tip_uv) for _, cam, tip_uv, _ in cams_used]
        tri = triangulate_rays(rays)
        if tri is not None:
            p_tri, _, gap_m, par_deg = tri
            if np.all(np.isfinite(p_tri)) and par_deg >= 8.0 and gap_m <= 0.025 and float(np.linalg.norm(p_tri - p_fk)) <= 0.15:
                p_anchor = p_tri
                anchor_source = "triangulated_tip"

    step_info = _solve_step(
        cams_used,
        p_anchor,
        axis_world=ax,
        lateral_only=lateral_only,
        gain=gain,
        max_step_m=max_step_m,
        damping=damping,
    )
    if not step_info["ok"]:
        return {**step_info, "frame_used": eff_frame, "anchor_source": anchor_source, "steps": 0, "dispatches": 0}

    dp = step_info.pop("dp")
    step_info.pop("dp_raw", None)
    T_tgt = T0.copy()
    T_tgt[:3, 3] = p_fk + dp
    converged = bool(step_info["initial_err_px"] <= float(tol_px))

    out: dict[str, Any] = {
        **step_info,
        "frame_used": eff_frame,
        "anchor_source": anchor_source,
        "target_T": T_tgt.tolist(),
        "converged": converged,
        "iters": 0,
        "steps": 0,
        "dispatches": 0,
        "stopped_reason": "already_converged" if converged else "dry_run",
    }
    if (not execute) or converged:
        return out

    # Prepare NCC templates before moving when closed-loop auto_track is enabled
    tpl_tip: dict[str, np.ndarray] = {}
    tpl_tgt: dict[str, np.ndarray] = {}
    if auto_track:
        for cname, _, tip_uv, tgt_uv in cams_used:
            img = snap.image(cname)
            if img is not None:
                tt = _crop_template(img, tip_uv, radius=18)
                tg = _crop_template(img, tgt_uv, radius=18)
                if tt is not None and tg is not None:
                    tpl_tip[cname] = tt
                    tpl_tgt[cname] = tg

    n_iters_max = max(1, min(3, int(max_iters))) if auto_track else 1
    total_steps = 0
    total_dispatches = 0
    prev_err_px = float(out["initial_err_px"])
    cur_cams = list(cams_used)
    cur_anchor = p_anchor.copy()
    cur_p_fk = p_fk.copy()
    cur_dp = dp.copy()
    iter_log: list[dict[str, Any]] = []
    last_report = None

    for it in range(n_iters_max):
        Tw = np.eye(4, dtype=np.float64)
        Tw[:3, :3] = R0
        Tw[:3, 3] = cur_p_fk + cur_dp
        rep = ctx.act.move_chain(
            arm,
            [{"T": Tw, "frame": eff_frame, "linear": True, "speed_scale": float(speed_scale), "hold_ticks": int(hold_ticks)}],
            measured_start=True,
            gentle=gentle,
            capture_views=capture_views,
            raise_on_fault=False,
        )
        last_report = rep
        total_steps += int(rep.steps)
        total_dispatches += int(rep.dispatches)

        snap_after = ctx.runtime.latest_snapshot()
        ctx.robot.update_reference_joints(snap_after)
        q_after = ctx.robot.clamp_q(arm, snap_after.arms[arm].joints)
        p_after = ctx.robot.fk(arm, q_after, offset_local=off)[:3, 3].copy()
        dp_act = p_after - cur_p_fk
        cur_p_fk = p_after
        cur_anchor = cur_anchor + dp_act

        iter_log.append({
            "iter": it + 1,
            "cmd_delta_mm": np.round(cur_dp * 1000.0, 2).tolist(),
            "act_delta_mm": np.round(dp_act * 1000.0, 2).tolist(),
            "err_px_before": round(prev_err_px, 2),
            "ok": bool(rep.ok),
            "settled": bool(rep.settled),
        })

        if (
            not rep.ok
            or rep.extra.get("contact_stall_mm")
            or rep.extra.get("jaw_delta_mm")
            or rep.held_transition in ("hold_lost", "close_lag_or_miss")
        ):
            out["stopped_reason"] = "motion_fault_or_slip"
            break

        if not auto_track or it + 1 >= n_iters_max:
            out["stopped_reason"] = "single_step_done" if not auto_track else "max_iters_reached"
            break

        if len(tpl_tip) < len(cur_cams):
            out["stopped_reason"] = "template_unavailable"
            break

        # Re-observe tip and target via bounded NCC tracking
        cams_after = ctx.robot.all_cameras_for(snap_after)
        next_cams: list[tuple[str, CameraModel, np.ndarray, np.ndarray]] = []
        ncc_scores: dict[str, dict[str, float]] = {}
        ncc_ok = True
        for cname, _, old_tip_uv, old_tgt_uv in cur_cams:
            img_a = snap_after.image(cname)
            cam_a = cams_after.get(cname)
            if img_a is None or cam_a is None:
                ncc_ok = False
                break
            pred_tip_uv, _ = cam_a.project(cur_anchor.reshape(1, 3))
            tip_hit, tip_sc = _track_template(img_a, tpl_tip[cname], pred_tip_uv[0])
            tgt_hit, tgt_sc = _track_template(img_a, tpl_tgt[cname], old_tgt_uv)
            ncc_scores[cname] = {"tip": round(tip_sc, 3), "target": round(tgt_sc, 3)}
            if tip_hit is None or tgt_hit is None or min(tip_sc, tgt_sc) < float(ncc_min_score):
                ncc_ok = False
                break
            next_cams.append((cname, cam_a, tip_hit, tgt_hit))

        iter_log[-1]["ncc"] = ncc_scores
        if not ncc_ok:
            out["stopped_reason"] = "ncc_below_threshold"
            break

        next_info = _solve_step(
            next_cams,
            cur_anchor,
            axis_world=ax,
            lateral_only=lateral_only,
            gain=gain,
            max_step_m=max_step_m,
            damping=damping,
        )
        if not next_info["ok"]:
            out["stopped_reason"] = str(next_info.get("reason", "solve_failed"))
            break

        new_err_px = float(next_info["initial_err_px"])
        iter_log[-1]["err_px_after"] = round(new_err_px, 2)
        out["final_err_px"] = round(new_err_px, 3)
        if new_err_px <= float(tol_px):
            out["converged"] = True
            out["stopped_reason"] = "converged"
            break
        if new_err_px >= prev_err_px - 0.1:
            out["stopped_reason"] = "error_not_decreasing"
            break

        prev_err_px = new_err_px
        cur_cams = next_cams
        cur_dp = next_info["dp"]
        T_next = np.eye(4, dtype=np.float64)
        T_next[:3, :3] = R0
        T_next[:3, 3] = cur_p_fk + cur_dp
        out["target_T"] = T_next.tolist()

    out["iters"] = len(iter_log)
    out["iter_log"] = iter_log
    out["steps"] = total_steps
    out["dispatches"] = total_dispatches
    out["ok"] = bool(last_report.ok) if last_report is not None else out["ok"]
    out["final_pos_xyz"] = np.round(cur_p_fk, 5).tolist()
    if last_report is not None:
        out["advisory"] = last_report.advisory
        out["settled"] = bool(last_report.settled)
    return out
