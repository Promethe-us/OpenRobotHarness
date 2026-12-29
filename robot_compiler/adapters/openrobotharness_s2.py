"""Full pure-RGB adapter connecting `robot_compiler` to `openrobotharness_s2`.

Strictly zero depth reads (`snap.depth` NEVER called) and zero 2.5D heightfield
reads (`workspace_field.H_t` NEVER called). Supports ALL fusable Season II
primitives (`move_to`, `move_chain`, `move_both`, `move_both_chain`, `grip`,
`hand`, `wait`, `step_hand_segments`, `step_hand_path`), unrolls multi-waypoint
chains into per-waypoint speculative stages, and lowers approved prefixes back
through `ActionBatchCompiler` into minimal fused dispatches.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

from ..compiler import CompilerConfig, SpeculativeDeferredReport, SpeculativeRobotCompiler
from ..contracts import (
    CameraMeta,
    CommitReceipt,
    CommitResult,
    DecisionModelClient,
    EffectorGeometry3D,
    PlannedRollout,
    SourceSpan,
    StageKinState,
    StageOp,
)
from ..effector_profiles import (
    DEX_FINGER_COLORS_RGB,
    fingertips_from_links_map,
    make_dex_fingertips_3d,
    make_gripper_inner_wall_3d,
)

_JAW_MIRROR_CACHE: dict[tuple[str, str], bool] = {}


def compute_head_self_occlusion_frac(
    cam_head: Any,
    spheres_t0: list[tuple[np.ndarray, float]],
    target_pts_world: np.ndarray,
    *,
    depth_margin_m: float = 0.015,
    radius_scale: float = 1.05,
) -> float:
    """Fraction of target 3D points occluded by static t0 arm link spheres from head(t0)."""
    if cam_head is None or not spheres_t0:
        return 0.0
    try:
        T_ob = np.asarray(getattr(cam_head, "T_opt_base", None), dtype=np.float64)
        if T_ob.shape != (4, 4) or not np.all(np.isfinite(T_ob)):
            return 0.0
        pts = np.asarray(target_pts_world, dtype=np.float64).reshape(-1, 3)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if pts.shape[0] == 0:
            return 0.0
        hom_p = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
        p_cam = (T_ob @ hom_p.T).T[:, :3]
        d_tgt = np.linalg.norm(p_cam, axis=1)
        valid = d_tgt > 0.05
        if not np.any(valid):
            return 0.0
        p_cam = p_cam[valid]
        d_tgt = d_tgt[valid]
        u = p_cam / d_tgt[:, None]  # (N, 3) unit rays

        centers = np.asarray([c for c, _r in spheres_t0], dtype=np.float64).reshape(-1, 3)
        radii = np.asarray([float(r) * float(radius_scale) for _c, r in spheres_t0], dtype=np.float64)
        fin_s = np.all(np.isfinite(centers), axis=1) & np.isfinite(radii) & (radii > 0.0)
        if not np.any(fin_s):
            return 0.0
        centers = centers[fin_s]
        radii = radii[fin_s]
        hom_c = np.hstack([centers, np.ones((centers.shape[0], 1), dtype=np.float64)])
        c_cam = (T_ob @ hom_c.T).T[:, :3]  # (M, 3)

        # Ray-sphere forward occlusion check: sphere sits strictly closer than target along ray
        proj = u @ c_cam.T  # (N, M)
        c_norm2 = np.sum(c_cam * c_cam, axis=1)[None, :]  # (1, M)
        perp2 = np.maximum(0.0, c_norm2 - proj * proj)  # (N, M)
        hit = (
            (proj > 0.04)
            & (proj < (d_tgt[:, None] - float(depth_margin_m)))
            & (perp2 <= (radii[None, :] ** 2))
        )
        return float(np.mean(np.any(hit, axis=1)))
    except Exception:
        return 0.0


def _annotate_self_occlusion(
    op: StageOp,
    cam_head: Any,
    t0_arm_spheres: dict[str, list[tuple[np.ndarray, float]]],
    geos: dict[str, EffectorGeometry3D],
    active_arms: list[str],
    table_z: float | None,
) -> None:
    if not active_arms or cam_head is None or not t0_arm_spheres:
        return
    try:
        spheres: list[tuple[np.ndarray, float]] = []
        pts_list: list[np.ndarray] = []
        min_z = float("inf")
        for a in active_arms:
            if a in t0_arm_spheres:
                spheres.extend(t0_arm_spheres[a])
            if a in geos:
                pts_list.append(geos[a].all_points())
                min_z = min(min_z, float(geos[a].grasp_xyz[2]))
        if not spheres or not pts_list:
            return
        occ_frac = compute_head_self_occlusion_frac(cam_head, spheres, np.vstack(pts_list))
        if table_z is not None and occ_frac >= 0.30 and min_z >= table_z - 0.025:
            op.kwargs["_head_self_occluded"] = True
            op.kwargs["_head_self_occ_frac"] = round(float(occ_frac), 3)
    except Exception:
        return


def project_camera_model(
    cm: Any,
    pts_world: np.ndarray,
    *,
    min_dist_m: float = 0.02,
    max_fisheye_deg: float = 105.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exception-safe CameraModel projection supporting wide-angle fisheye (<= 105 deg)."""
    try:
        pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    except Exception:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=bool)
    n = pts.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=bool)

    uv_out = np.full((n, 2), np.nan, dtype=np.float64)
    depth_out = np.full((n,), np.nan, dtype=np.float64)
    valid_out = np.zeros((n,), dtype=bool)

    if cm is None:
        return uv_out, depth_out, valid_out
    try:
        w = int(getattr(cm, "width", 0))
        h = int(getattr(cm, "height", 0))
        fx = float(getattr(cm, "fx", 0.0))
        if w <= 0 or h <= 0 or not np.isfinite(fx) or fx <= 0.0:
            return uv_out, depth_out, valid_out
        T_ob = getattr(cm, "T_opt_base", None)
        if T_ob is not None:
            T_ob_arr = np.asarray(T_ob, dtype=np.float64)
            if T_ob_arr.shape != (4, 4) or not np.all(np.isfinite(T_ob_arr)):
                return uv_out, depth_out, valid_out
        else:
            T_ob_arr = None
    except Exception:
        return uv_out, depth_out, valid_out

    fin_in = np.all(np.isfinite(pts), axis=1)
    if not np.any(fin_in):
        return uv_out, depth_out, valid_out

    pts_f = pts[fin_in]
    try:
        uv_f, z_f = cm.project(pts_f)
        uv_f = np.asarray(uv_f, dtype=np.float64).reshape(-1, 2)
        z_f = np.asarray(z_f, dtype=np.float64).reshape(-1)
    except Exception:
        return uv_out, depth_out, valid_out

    dist_model = str(getattr(cm, "distortion_model", "pinhole") or "pinhole").strip().lower()
    if dist_model == "fisheye" and T_ob_arr is not None:
        hom = np.hstack([pts_f, np.ones((pts_f.shape[0], 1), dtype=np.float64)])
        cam_pts = (T_ob_arr @ hom.T).T[:, :3]
        dist_f = np.linalg.norm(cam_pts, axis=1)
        cos_lim = float(np.cos(np.deg2rad(float(max_fisheye_deg))))
        ok_f = (
            np.isfinite(dist_f)
            & (dist_f > float(min_dist_m))
            & (cam_pts[:, 2] >= cos_lim * dist_f)
            & np.all(np.isfinite(uv_f), axis=1)
        )
        uv_out[fin_in] = uv_f
        depth_out[fin_in] = dist_f
        valid_out[fin_in] = ok_f
    else:
        ok_f = np.isfinite(z_f) & (z_f > float(min_dist_m)) & np.all(np.isfinite(uv_f), axis=1)
        uv_out[fin_in] = uv_f
        depth_out[fin_in] = z_f
        valid_out[fin_in] = ok_f
    return uv_out, depth_out, valid_out


def _detect_jaw_mirror(robot: Any, arm: str) -> bool:
    """Detect whether an asymmetric gripper (e.g. G1_omnipicker right) mirrors inner/outer jaws."""
    arm_s = str(arm or "").strip().lower()
    rc_name = str(getattr(robot, "robot_config", "") or getattr(getattr(robot, "cfg_spec", None), "ee_type", "") or "")
    key = (rc_name, arm_s)
    if key in _JAW_MIRROR_CACHE:
        return _JAW_MIRROR_CACHE[key]
    mirrored = False
    try:
        ee_low = (str(getattr(getattr(robot, "cfg_spec", None), "ee_type", "") or "") + " " + rc_name).lower()
        model = getattr(robot, "model", None)
        data = getattr(robot, "data", None)
        if ("omnipicker" in ee_low) and model is not None and data is not None:
            side = "l" if arm_s == "left" else "r"
            inner_name = f"gripper_{side}_inner_link4"
            if model.existFrame(inner_name):
                import pinocchio as pin  # type: ignore

                q0 = pin.neutral(model)
                pin.forwardKinematics(model, data, q0)
                pin.updateFramePlacements(model, data)
                fid_in = model.getFrameId(inner_name)
                fl_fid = None
                if hasattr(robot, "flange_frame_id") and isinstance(robot.flange_frame_id, dict):
                    fl_fid = robot.flange_frame_id.get(arm_s)
                if fl_fid is None and hasattr(robot, "flange_frame_names") and isinstance(robot.flange_frame_names, dict):
                    fn = robot.flange_frame_names.get(arm_s)
                    if fn and model.existFrame(fn):
                        fl_fid = model.getFrameId(fn)
                if fl_fid is None and hasattr(robot, "cfg_spec"):
                    fn = getattr(robot.cfg_spec, "left_flange_frame" if arm_s == "left" else "right_flange_frame", None)
                    if fn and model.existFrame(fn):
                        fl_fid = model.getFrameId(fn)
                if fl_fid is not None:
                    T_fl = data.oMf[fl_fid].homogeneous
                    p_in_fl = np.linalg.inv(T_fl)[:3, :] @ np.append(data.oMf[fid_in].translation, 1.0)
                    dot_j = float(np.dot(p_in_fl, np.asarray(robot.u_jaw, dtype=np.float64).reshape(3)))
                    mirrored = dot_j < -1e-4
    except Exception:
        mirrored = False
    if rc_name:
        _JAW_MIRROR_CACHE[key] = mirrored
    return mirrored


def _sample_fk_paths(
    robot: Any,
    arm: str,
    q_a: np.ndarray,
    q_b: np.ndarray,
    eff_a: np.ndarray | None,
    eff_b: np.ndarray | None,
    *,
    n_samples: int = 10,
) -> tuple[np.ndarray, list[tuple[tuple[int, int, int], np.ndarray]]]:
    """Sample dense joint-space interpolated URDF FK trajectory (grasp + dex tips)."""
    qa = np.asarray(q_a, dtype=np.float64)
    qb = np.asarray(q_b, dtype=np.float64)
    is_dex = bool(getattr(robot.cfg_spec, "is_dex_hand", False))
    ea = np.asarray(eff_a, dtype=np.float64) if eff_a is not None else None
    eb = np.asarray(eff_b, dtype=np.float64) if eff_b is not None else None
    grasp_pts: list[np.ndarray] = []
    th_pts: list[np.ndarray] = []
    ix_pts: list[np.ndarray] = []
    for alpha in np.linspace(0.0, 1.0, max(2, int(n_samples))):
        qi = (1.0 - alpha) * qa + alpha * qb
        T_fl = robot.fk(arm, qi)
        grasp_pts.append(T_fl[:3, 3] + T_fl[:3, :3] @ robot.grasp_offset_xyz)
        if is_dex and ea is not None and eb is not None and ea.size == eb.size:
            ei = (1.0 - alpha) * ea + alpha * eb
            tips_i = robot.finger_tips_fk(arm, qi, ei)
            if "thumb_tip" in tips_i:
                th_pts.append(np.asarray(tips_i["thumb_tip"], dtype=np.float64).reshape(3))
            if "index_tip" in tips_i:
                ix_pts.append(np.asarray(tips_i["index_tip"], dtype=np.float64).reshape(3))
    tip_paths: list[tuple[tuple[int, int, int], np.ndarray]] = []
    if len(th_pts) >= 2:
        tip_paths.append((DEX_FINGER_COLORS_RGB["thumb"], np.vstack(th_pts)))
    if len(ix_pts) >= 2:
        tip_paths.append((DEX_FINGER_COLORS_RGB["index"], np.vstack(ix_pts)))
    return np.vstack(grasp_pts), tip_paths


def _pad_advance_m(robot: Any, arm: str, eff_cmd: np.ndarray | None) -> float:
    """Compute forward 4-bar arc pad advance in meters (pure kinematics, zero depth)."""
    if eff_cmd is None or getattr(eff_cmd, "size", 0) < 1:
        return 0.0
    try:
        from agents.openrobotharness_s2.cad.jaw_geometry import _gripper_pivot_fn  # type: ignore
    except Exception:
        try:
            from robocoliseum.agents.openrobotharness_s2.cad.jaw_geometry import _gripper_pivot_fn  # type: ignore
        except Exception:
            return 0.0
    try:
        kin = _gripper_pivot_fn(robot, arm)
        if kin is None:
            return 0.0
        pivot, zero, _, _ = kin
        return float((pivot(float(eff_cmd[0])) - zero) @ robot.u_fwd)
    except Exception:
        return 0.0


def _wireframe_for_robot(
    robot: Any,
    arm: str,
    q_arm: np.ndarray,
    eff_cmd: np.ndarray | None,
    *,
    is_holding: bool = False,
    grip_transition: str = "none",
) -> EffectorGeometry3D:
    """Build embodiment-accurate 3D geometry (inner clamping walls OR 5 fingertip dots)."""
    T_fl = robot.fk(arm, q_arm)
    R_fl = T_fl[:3, :3]
    p_grasp = T_fl[:3, 3] + R_fl @ robot.grasp_offset_xyz
    ee_kind = str(getattr(robot.cfg_spec, "ee_type", "") or getattr(robot, "robot_config", "") or "")

    if getattr(robot.cfg_spec, "is_dex_hand", False):
        eff_use = eff_cmd
        if eff_use is None and hasattr(robot, "_wuji_base_from_val"):
            try:
                eff_use = robot._wuji_base_from_val(arm, "open")
            except Exception:
                eff_use = None
        tips: dict[str, np.ndarray] = {}
        if eff_use is not None and hasattr(robot, "finger_links_xyz"):
            try:
                links = robot.finger_links_xyz(arm, q_arm, eff_use, include_pad=True)
                if links:
                    tips = fingertips_from_links_map(links)
            except Exception:
                tips = {}
        if not tips and eff_use is not None:
            tips = robot.finger_tips_fk(arm, q_arm, eff_use)
        return make_dex_fingertips_3d(
            arm,
            p_grasp,
            tips,
            effector_kind=(ee_kind or "wuji"),
            is_holding=is_holding,
            grip_transition=grip_transition,
        )

    open_frac = 1.0
    if eff_cmd is not None:
        try:
            open_frac = float(robot.wire_to_open_frac(arm, eff_cmd))
        except Exception:
            open_frac = 1.0
    gap_m = float(robot.gap_for_open_frac(open_frac))
    adv_m = _pad_advance_m(robot, arm, eff_cmd)
    u_fwd = R_fl @ robot.u_fwd
    u_jaw = R_fl @ robot.u_jaw
    u_side = np.cross(u_jaw, u_fwd)
    n_s = float(np.linalg.norm(u_side))
    u_side = u_side / max(1e-9, n_s)
    rot_w = np.column_stack([u_side, u_jaw, u_fwd])
    return make_gripper_inner_wall_3d(
        arm,
        p_grasp,
        profile_name=ee_kind,
        rot_world=rot_w,
        jaw_gap_m=gap_m,
        pad_advance_m=adv_m,
        jaw_mirror=_detect_jaw_mirror(robot, arm),
        is_holding=is_holding,
        grip_transition=grip_transition,
        held_box_size=((0.045, 0.045, 0.06) if is_holding else None),
        include_rear_yoke=True,
    )


def _import_batch_compiler() -> Any:
    try:
        from agents.openrobotharness_s2.cad import batch_compiler as bc  # type: ignore
        return bc
    except Exception:
        from robocoliseum.agents.openrobotharness_s2.cad import batch_compiler as bc  # type: ignore
        return bc


def _import_arm_obb_gap() -> Any:
    try:
        from agents.openrobotharness_s2.cad.tx_guard import arm_obb_signed_gap  # type: ignore
        return arm_obb_signed_gap
    except Exception:
        try:
            from robocoliseum.agents.openrobotharness_s2.cad.tx_guard import arm_obb_signed_gap  # type: ignore
            return arm_obb_signed_gap
        except Exception:
            return None


def _eff_transition(prev_eff: np.ndarray | None, new_eff: np.ndarray | None, robot: Any, arm: str) -> str:
    if prev_eff is None or new_eff is None:
        return "none"
    try:
        p0 = float(robot.wire_to_open_frac(arm, prev_eff))
        p1 = float(robot.wire_to_open_frac(arm, new_eff))
        if p1 < p0 - 0.10:
            return "closing"
        if p1 > p0 + 0.10:
            return "opening"
    except Exception:
        pass
    return "none"


def _extract_wp_target(wp: dict[str, Any]) -> Any:
    if "T" in wp and wp["T"] is not None:
        return wp["T"]
    if "xyz" in wp and wp["xyz"] is not None:
        return wp["xyz"]
    if "xyz_or_T" in wp and wp["xyz_or_T"] is not None:
        return wp["xyz_or_T"]
    return None


def _to_xyz(tgt: Any) -> np.ndarray | None:
    if tgt is None:
        return None
    try:
        arr = np.asarray(tgt, dtype=np.float64)
        if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
            return arr[:3, 3].copy()
        if arr.size == 3 and np.all(np.isfinite(arr)):
            return arr.reshape(3).copy()
    except Exception:
        return None
    return None


class ORHS2CameraRigAdapter:
    """Pure-RGB CameraRigAdapter wrapping `CADTwinContext` (zero depth access)."""

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx

    def _cams(self) -> tuple[Any, dict[str, Any]]:
        snap = self.ctx.runtime.latest_snapshot()
        if hasattr(self.ctx.robot, "all_cameras_for"):
            models = self.ctx.robot.all_cameras_for(snap)
        else:
            models = self.ctx.robot.cameras_for(snap)
        return snap, models

    def list_cameras(self) -> list[CameraMeta]:
        snap, models = self._cams()
        out: list[CameraMeta] = []
        for name, cm in models.items():
            if name not in snap.images:
                continue
            try:
                w = int(cm.width)
                h = int(cm.height)
                fx = float(cm.fx)
                if w <= 0 or h <= 0 or not np.isfinite(fx) or fx <= 0.0:
                    continue
                if hasattr(cm, "T_opt_base"):
                    T_ob = np.asarray(cm.T_opt_base, dtype=np.float64)
                    if T_ob.shape != (4, 4) or not np.all(np.isfinite(T_ob)):
                        continue
            except Exception:
                continue
            role = "head" if name == "head" else "wrist"
            attached = "left" if name == "left_wrist" else ("right" if name == "right_wrist" else None)
            out.append(
                CameraMeta(
                    cam_id=str(name),
                    role=role,
                    attached_arm=attached,
                    width=w,
                    height=h,
                    fx=fx,
                    project_enabled=True,
                )
            )
        return out

    def get_rgb(self, cam_id: str) -> np.ndarray | None:
        snap = self.ctx.runtime.latest_snapshot()
        img = snap.images.get(cam_id)
        if img is None:
            return None
        return np.ascontiguousarray(img[:, :, :3], dtype=np.uint8)

    def project(self, cam_id: str, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        try:
            _, models = self._cams()
        except Exception:
            return project_camera_model(None, pts_world)
        cm = models.get(cam_id)
        return project_camera_model(cm, pts_world)


class ORHS2KinematicAdapter:
    """KinematicAdapter dry-planning ALL Season II motion primitives (zero depth/2.5D)."""

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx

    def table_z(self) -> float | None:
        return self.ctx.robot.measured_table_z

    def state_fingerprint(self) -> str:
        snap = self.ctx.runtime.latest_snapshot()
        ql = np.round(snap.arms["left"].joints, 3).tolist()
        qr = np.round(snap.arms["right"].joints, 3).tolist()
        return f"s{int(getattr(snap, 'seq', 0))}_d{int(getattr(snap, 'dispatch_count', 0))}_{ql}_{qr}"

    def initially_holding(self) -> dict[str, bool]:
        hold = getattr(self.ctx.act, "_expected_holding", {}) or {}
        return {"left": bool(hold.get("left", False)), "right": bool(hold.get("right", False))}

    def _resolve_arm_pose(
        self,
        arm: str,
        tgt: Any,
        q_seed: np.ndarray,
        kw: dict[str, Any],
        snap: Any,
        *,
        hand_q: np.ndarray | None = None,
    ) -> tuple[np.ndarray, bool, float]:
        if isinstance(tgt, dict):
            merged = dict(kw)
            merged.update(tgt)
            tgt_val = _extract_wp_target(merged)
        else:
            merged = kw
            tgt_val = tgt
        if tgt_val is None:
            return q_seed.copy(), True, 0.0
        if not isinstance(tgt_val, (str, dict)):
            try:
                arr_q = np.asarray(tgt_val, dtype=np.float64)
            except (TypeError, ValueError):
                arr_q = None
            if (
                arr_q is not None
                and arr_q.ndim == 1
                and arr_q.size == int(self.ctx.robot.arm_dof)
                and np.all(np.isfinite(arr_q))
            ):
                lo_a, hi_a = self.ctx.robot.q_min[arm], self.ctx.robot.q_max[arm]
                return np.clip(arr_q, lo_a, hi_a).astype(np.float64).copy(), True, 0.0
        _, _, q_g, ik_ok, pe, _ = self.ctx.act._resolve_target_pose(
            arm,
            tgt_val,
            q_seed,
            yaw_rad=merged.get("yaw_rad"),
            pitch_rad=merged.get("pitch_rad"),
            approach=merged.get("approach", "auto"),
            free_roll=bool(merged.get("free_roll", False)),
            align_axis=merged.get("align_axis"),
            frame=merged.get("frame", "grasp"),
            snap=snap,
            hand_q=hand_q,
        )
        return np.asarray(q_g, dtype=np.float64).copy(), bool(ik_ok), float(pe)

    def dry_plan(self, ops: list[StageOp]) -> PlannedRollout:
        snap = self.ctx.runtime.latest_snapshot()
        robot = self.ctx.robot
        robot.update_reference_joints(snap)
        bc = _import_batch_compiler()
        obb_fn = _import_arm_obb_gap()
        hold_map = self.initially_holding()
        t0_geos = {
            arm: _wireframe_for_robot(
                robot,
                arm,
                snap.arms[arm].joints,
                snap.arms[arm].raw_effector,
                is_holding=hold_map[arm],
            )
            for arm in ("left", "right")
        }
        cur_q = {arm: np.asarray(snap.arms[arm].joints, dtype=np.float64).copy() for arm in ("left", "right")}
        cur_eff = {arm: np.asarray(snap.arms[arm].raw_effector, dtype=np.float64).copy() for arm in ("left", "right")}
        cur_hold = dict(hold_map)
        states: list[StageKinState] = []
        total_ticks = 0
        explicit_ticks = 0
        max_chain_ticks = int(getattr(bc, "MAX_CHAIN_EXPLICIT_TICKS", 150))
        is_dex = bool(getattr(robot.cfg_spec, "is_dex_hand", False))
        try:
            cam_head_t0 = robot.all_cameras_for(snap).get("head")
        except Exception:
            cam_head_t0 = None
        t0_arm_spheres: dict[str, list[tuple[np.ndarray, float]]] = {}
        if cam_head_t0 is not None and hasattr(robot, "arm_chain_spheres"):
            for a in ("left", "right"):
                try:
                    t0_arm_spheres[a] = robot.arm_chain_spheres(a, snap.arms[a].joints)
                except Exception:
                    pass
        table_z_val = self.table_z()

        saved_q_ref = (
            robot._q_ref.copy()
            if getattr(robot, '_q_ref', None) is not None
            else None
        )
        try:
            for idx, op in enumerate(ops):
                kw = dict(op.kwargs)
                wp_ticks = int(kw.get("steps") or 0) + int(kw.get("hold_ticks") or 0)
                if idx > 0 and wp_ticks > 0 and explicit_ticks + wp_ticks > max_chain_ticks:
                    return PlannedRollout(
                        ok_prefix_len=idx,
                        total_ops=len(ops),
                        stage_states=states,
                        t0_geometries=t0_geos,
                        planned_steps=total_ticks,
                        failure_reason=f"{op.span.stage_id}_tick_budget_overflow",
                        can_bisect=True,
                    )
                explicit_ticks += wp_ticks

                if op.kind == "wait":
                    total_ticks += int(kw.get("steps", 15))
                    geos = {a: _wireframe_for_robot(robot, a, cur_q[a], cur_eff[a], is_holding=cur_hold[a]) for a in ("left", "right")}
                    states.append(StageKinState(op.span.stage_id, op.arm or "right", total_ticks, geos))
                    continue

                if op.kind == "effector":
                    arm = op.arm or "right"
                    prev_eff_a = cur_eff[arm].copy()
                    req = self.ctx.act._resolve_eff_target(
                        arm,
                        snap,
                        grip=kw.get("grip", kw.get("val")),
                        hand=kw.get("hand"),
                        gap_m=kw.get("gap_m"),
                    )
                    open_frac_cur = 1.0
                    if req is not None:
                        cur_eff[arm] = np.asarray(req, dtype=np.float64).copy()
                        try:
                            open_frac_cur = float(robot.wire_to_open_frac(arm, cur_eff[arm]))
                            op.kwargs["_open_frac"] = open_frac_cur
                        except Exception:
                            pass
                    tr = _eff_transition(prev_eff_a, cur_eff[arm], robot, arm)
                    is_true_close = (tr == "closing" and open_frac_cur <= 0.55)
                    if op.intent == "GRASP_CLOSE" or is_true_close:
                        cur_hold[arm] = True
                    elif op.intent == "PLACE_OPEN" or tr == "opening":
                        cur_hold[arm] = False
                    total_ticks += int(kw.get("steps", 14))
                    p_path, t_paths = _sample_fk_paths(robot, arm, cur_q[arm], cur_q[arm], prev_eff_a, cur_eff[arm], n_samples=10)
                    geos = {
                        a: _wireframe_for_robot(
                            robot, a, cur_q[a], cur_eff[a], is_holding=cur_hold[a], grip_transition=(tr if a == arm else "none")
                        )
                        for a in ("left", "right")
                    }
                    states.append(
                        StageKinState(
                            op.span.stage_id,
                            arm,
                            total_ticks,
                            geos,
                            target_xyz=geos[arm].grasp_xyz.copy(),
                            path_xyz={arm: p_path},
                            tip_paths_xyz=({arm: t_paths} if t_paths else {}),
                        )
                    )
                    continue

                if op.kind == "dual_arm":
                    wp = kw.get("_dual_wp") or kw
                    chain_kw = kw.get("_chain_kw") or kw
                    raw_w = wp.get("waist", wp.get("q_waist"))
                    if raw_w is not None:
                        if (
                            robot.cfg_spec.waist_dim <= 0
                            or snap.waist.size != robot.cfg_spec.waist_dim
                            or not getattr(snap, "allow_waist", True)
                        ):
                            return PlannedRollout(
                                ok_prefix_len=idx,
                                total_ops=len(ops),
                                stage_states=states,
                                t0_geometries=t0_geos,
                                planned_steps=total_ticks,
                                failure_reason=f"{op.span.stage_id}_waist_unavailable",
                                can_bisect=False,
                            )
                        lo_w, hi_w = robot.waist_bounds
                        q_w_wp = np.clip(
                            np.asarray(raw_w, dtype=np.float64).reshape(robot.cfg_spec.waist_dim),
                            lo_w,
                            hi_w,
                        )
                        robot._set_joint_vector(robot._q_ref, robot.waist_joint_names, q_w_wp)
                    active_a: list[str] = []
                    prev_q = {a: cur_q[a].copy() for a in ("left", "right")}
                    prev_eff = {a: cur_eff[a].copy() for a in ("left", "right")}
                    tr_map: dict[str, str] = {"left": "none", "right": "none"}

                    for a in ("left", "right"):
                        arm_tgt = wp.get(a)
                        arm_changed = False
                        req = self.ctx.act._resolve_eff_target(
                            a,
                            snap,
                            grip=wp.get(f"{a}_grip", wp.get("grip")),
                            hand=wp.get(f"{a}_hand"),
                            gap_m=wp.get(f"{a}_gap_m"),
                        )
                        hand_q_a = np.asarray(req, dtype=np.float64).copy() if req is not None else cur_eff[a]
                        if arm_tgt is not None:
                            arm_kw = dict(chain_kw)
                            if wp.get(f"{a}_yaw_rad") is not None:
                                arm_kw["yaw_rad"] = float(wp[f"{a}_yaw_rad"])
                            if wp.get(f"{a}_pitch_rad") is not None:
                                arm_kw["pitch_rad"] = float(wp[f"{a}_pitch_rad"])
                            elif wp.get("pitch_rad") is not None:
                                arm_kw["pitch_rad"] = float(wp["pitch_rad"])
                            if wp.get(f"{a}_frame") is not None:
                                arm_kw["frame"] = str(wp[f"{a}_frame"])
                            elif wp.get("frame") is not None:
                                arm_kw["frame"] = str(wp["frame"])
                            if wp.get("approach") is not None:
                                arm_kw["approach"] = wp["approach"]
                            if wp.get("free_roll") is not None:
                                arm_kw["free_roll"] = wp["free_roll"]
                            q_g, ik_ok, pe = self._resolve_arm_pose(a, arm_tgt, cur_q[a], arm_kw, snap, hand_q=hand_q_a)
                            if not ik_ok or pe * 1000.0 > 22.0:
                                return PlannedRollout(
                                    ok_prefix_len=idx,
                                    total_ops=len(ops),
                                    stage_states=states,
                                    t0_geometries=t0_geos,
                                    planned_steps=total_ticks,
                                    failure_reason=f"{op.span.stage_id}_{a}_ik_unreachable ({pe * 1000.0:.1f}mm)",
                                    alternatives=[f"adjust {a} target/pitch/yaw or try free_roll=True"],
                                    can_bisect=False,
                                )
                            cur_q[a] = q_g
                            arm_changed = True
                        if req is not None:
                            cur_eff[a] = hand_q_a.copy()
                            tr_map[a] = _eff_transition(prev_eff[a], cur_eff[a], robot, a)
                            try:
                                of_a = float(robot.wire_to_open_frac(a, cur_eff[a]))
                                op.kwargs[f"_open_frac_{a}"] = of_a
                            except Exception:
                                of_a = 1.0
                            if tr_map[a] == "closing" and of_a <= 0.55:
                                cur_hold[a] = True
                            elif tr_map[a] == "opening":
                                cur_hold[a] = False
                            arm_changed = True
                        if arm_changed:
                            active_a.append(a)

                    if obb_fn is not None and len(active_a) >= 1:
                        try:
                            gl = float(robot.wire_to_open_frac("left", cur_eff["left"]))
                            gr = float(robot.wire_to_open_frac("right", cur_eff["right"]))
                            obb_gap = obb_fn(
                                robot,
                                cur_q["left"],
                                gl,
                                cur_q["right"],
                                gr,
                                include_fingers=is_dex,
                                q_hand_left=cur_eff["left"],
                                q_hand_right=cur_eff["right"],
                            )
                            min_gap = self.ctx.act._resolve_clr_thresh(
                                chain_kw.get("min_clearance_m"),
                                default_non_dex=-0.005,
                            )
                            if obb_gap < min_gap:
                                return PlannedRollout(
                                    ok_prefix_len=idx,
                                    total_ops=len(ops),
                                    stage_states=states,
                                    t0_geometries=t0_geos,
                                    planned_steps=total_ticks,
                                    failure_reason=f"{op.span.stage_id}_bimanual_collision_precheck ({obb_gap * 1000.0:.1f}mm)",
                                    alternatives=["increase inter-arm separation", "execute left and right sequentially"],
                                    can_bisect=(idx > 0),
                                )
                        except Exception:
                            pass

                    st_arm = "both" if len(active_a) == 2 else (active_a[0] if active_a else "right")
                    path_map: dict[str, np.ndarray] = {}
                    tip_map: dict[str, list[tuple[tuple[int, int, int], np.ndarray]]] = {}
                    for a in active_a:
                        p_a, t_a = _sample_fk_paths(robot, a, prev_q[a], cur_q[a], prev_eff[a], cur_eff[a], n_samples=10)
                        path_map[a] = p_a
                        if t_a:
                            tip_map[a] = t_a
                    total_ticks += int(wp.get("steps", 25))
                    geos = {
                        a: _wireframe_for_robot(robot, a, cur_q[a], cur_eff[a], is_holding=cur_hold[a], grip_transition=tr_map[a])
                        for a in ("left", "right")
                    }
                    _annotate_self_occlusion(op, cam_head_t0, t0_arm_spheres, geos, active_a, table_z_val)
                    states.append(
                        StageKinState(
                            op.span.stage_id,
                            st_arm,
                            total_ticks,
                            geos,
                            target_xyz=geos[active_a[0] if active_a else "right"].grasp_xyz.copy(),
                            path_xyz=path_map,
                            tip_paths_xyz=tip_map,
                        )
                    )
                    continue

                if op.kind in ("dex_segments", "dex_path"):
                    seg = kw.get("_segment") or {}
                    active_a = []
                    prev_q = {a: cur_q[a].copy() for a in ("left", "right")}
                    prev_eff = {a: cur_eff[a].copy() for a in ("left", "right")}
                    tr_map = {"left": "none", "right": "none"}
                    if op.kind == "dex_segments" and isinstance(seg, dict):
                        for a in ("left", "right"):
                            arm_tgt = seg.get(f"{a}_arm", seg.get(a))
                            changed_a = False
                            req = None
                            if seg.get(f"{a}_hand") is not None:
                                req = self.ctx.act._resolve_eff_target(a, snap, hand=seg.get(f"{a}_hand"))
                            hand_q_a = np.asarray(req, dtype=np.float64).copy() if req is not None else cur_eff[a]
                            if arm_tgt is not None:
                                seg_kw = dict(kw)
                                if seg.get(f"{a}_frame") is not None:
                                    seg_kw["frame"] = seg[f"{a}_frame"]
                                elif seg.get("frame") is not None:
                                    seg_kw["frame"] = seg["frame"]
                                if seg.get(f"{a}_approach") is not None:
                                    seg_kw["approach"] = seg[f"{a}_approach"]
                                elif seg.get("approach") is not None:
                                    seg_kw["approach"] = seg["approach"]
                                if seg.get("free_roll") is not None:
                                    seg_kw["free_roll"] = seg["free_roll"]
                                if seg.get(f"{a}_yaw_rad") is not None:
                                    seg_kw["yaw_rad"] = float(seg[f"{a}_yaw_rad"])
                                elif seg.get("yaw_rad") is not None:
                                    seg_kw["yaw_rad"] = float(seg["yaw_rad"])
                                if seg.get(f"{a}_pitch_rad") is not None:
                                    seg_kw["pitch_rad"] = float(seg[f"{a}_pitch_rad"])
                                elif seg.get("pitch_rad") is not None:
                                    seg_kw["pitch_rad"] = float(seg["pitch_rad"])
                                q_g, ik_ok, pe = self._resolve_arm_pose(a, arm_tgt, cur_q[a], seg_kw, snap, hand_q=hand_q_a)
                                if not ik_ok or pe * 1000.0 > 22.0:
                                    return PlannedRollout(
                                        ok_prefix_len=idx,
                                        total_ops=len(ops),
                                        stage_states=states,
                                        t0_geometries=t0_geos,
                                        planned_steps=total_ticks,
                                        failure_reason=f"{op.span.stage_id}_{a}_ik_unreachable ({pe * 1000.0:.1f}mm)",
                                        can_bisect=False,
                                    )
                                cur_q[a] = q_g
                                changed_a = True
                            if req is not None:
                                cur_eff[a] = hand_q_a.copy()
                                tr_map[a] = _eff_transition(prev_eff[a], cur_eff[a], robot, a)
                                changed_a = True
                            if changed_a:
                                active_a.append(a)
                    st_arm = "both" if len(active_a) == 2 else (active_a[0] if active_a else (op.arm or "right"))
                    path_map = {}
                    tip_map = {}
                    for a in active_a:
                        p_a, t_a = _sample_fk_paths(robot, a, prev_q[a], cur_q[a], prev_eff[a], cur_eff[a], n_samples=10)
                        path_map[a] = p_a
                        if t_a:
                            tip_map[a] = t_a
                    total_ticks += int(seg.get("steps", 15)) if isinstance(seg, dict) else 15
                    geos = {
                        a: _wireframe_for_robot(robot, a, cur_q[a], cur_eff[a], is_holding=cur_hold[a], grip_transition=tr_map[a])
                        for a in ("left", "right")
                    }
                    _annotate_self_occlusion(op, cam_head_t0, t0_arm_spheres, geos, active_a, table_z_val)
                    states.append(
                        StageKinState(
                            op.span.stage_id,
                            st_arm,
                            total_ticks,
                            geos,
                            target_xyz=geos[active_a[0] if active_a else "right"].grasp_xyz.copy(),
                            path_xyz=path_map,
                            tip_paths_xyz=tip_map,
                        )
                    )
                    continue

                # single_arm (move_to or unrolled move_chain waypoint)
                arm = op.arm or "right"
                wp_dict = kw.get("_single_wp")
                if isinstance(wp_dict, dict) and wp_dict.get("hold_current"):
                    prev_eff_a = cur_eff[arm].copy()
                    req = self.ctx.act._resolve_eff_target(
                        arm,
                        snap,
                        grip=wp_dict.get("grip"),
                        hand=wp_dict.get("hand"),
                        gap_m=wp_dict.get("gap_m"),
                    )
                    if req is not None:
                        cur_eff[arm] = np.asarray(req, dtype=np.float64).copy()
                    tr = _eff_transition(prev_eff_a, cur_eff[arm], robot, arm)
                    if tr == "closing":
                        cur_hold[arm] = True
                    elif tr == "opening":
                        cur_hold[arm] = False
                    total_ticks += int(wp_dict.get("steps", 14))
                    p_path, t_paths = _sample_fk_paths(robot, arm, cur_q[arm], cur_q[arm], prev_eff_a, cur_eff[arm], n_samples=10)
                    geos = {
                        a: _wireframe_for_robot(
                            robot, a, cur_q[a], cur_eff[a], is_holding=cur_hold[a], grip_transition=(tr if a == arm else "none")
                        )
                        for a in ("left", "right")
                    }
                    states.append(
                        StageKinState(
                            op.span.stage_id,
                            arm,
                            total_ticks,
                            geos,
                            target_xyz=geos[arm].grasp_xyz.copy(),
                            path_xyz={arm: p_path},
                            tip_paths_xyz=({arm: t_paths} if t_paths else {}),
                        )
                    )
                    continue

                tgt = op.target_xyz if op.target_xyz is not None else kw.get("xyz_or_T")
                if isinstance(wp_dict, dict):
                    _wt = _extract_wp_target(wp_dict)
                    tgt = _wt if _wt is not None else tgt
                    kw_pose = dict(kw)
                    kw_pose.update(wp_dict)
                else:
                    kw_pose = kw
                if tgt is None:
                    continue
                req_eff = self.ctx.act._resolve_eff_target(
                    arm,
                    snap,
                    grip=kw_pose.get("grip"),
                    hand=kw_pose.get("hand"),
                    gap_m=kw_pose.get("gap_m"),
                )
                hand_q_a = np.asarray(req_eff, dtype=np.float64).copy() if req_eff is not None else cur_eff[arm]
                q_g, ik_ok, pe = self._resolve_arm_pose(arm, tgt, cur_q[arm], kw_pose, snap, hand_q=hand_q_a)
                if not ik_ok or pe * 1000.0 > 22.0:
                    return PlannedRollout(
                        ok_prefix_len=idx,
                        total_ops=len(ops),
                        stage_states=states,
                        t0_geometries=t0_geos,
                        planned_steps=total_ticks,
                        failure_reason=f"{op.span.stage_id}_ik_unreachable ({pe * 1000.0:.1f}mm)",
                        alternatives=["try free_roll=True", "adjust pitch/yaw or intermediate waypoint"],
                        can_bisect=False,
                    )
                prev_q_a = cur_q[arm].copy()
                prev_eff_a = cur_eff[arm].copy()
                cur_q[arm] = q_g
                open_frac_cur = 1.0
                if req_eff is not None:
                    cur_eff[arm] = hand_q_a.copy()
                    try:
                        open_frac_cur = float(robot.wire_to_open_frac(arm, cur_eff[arm]))
                        op.kwargs["_open_frac"] = open_frac_cur
                    except Exception:
                        pass
                tr = _eff_transition(prev_eff_a, cur_eff[arm], robot, arm)
                is_true_close = (tr == "closing" and open_frac_cur <= 0.55)
                if op.intent == "GRASP_CLOSE" or is_true_close:
                    cur_hold[arm] = True
                elif op.intent == "PLACE_OPEN" or tr == "opening":
                    cur_hold[arm] = False
                total_ticks += int(kw_pose.get("steps", 25))
                p_path, t_paths = _sample_fk_paths(robot, arm, prev_q_a, cur_q[arm], prev_eff_a, cur_eff[arm], n_samples=10)
                geos = {
                    a: _wireframe_for_robot(
                        robot, a, cur_q[a], cur_eff[a], is_holding=cur_hold[a], grip_transition=(tr if a == arm else "none")
                    )
                    for a in ("left", "right")
                }
                _annotate_self_occlusion(op, cam_head_t0, t0_arm_spheres, geos, [arm], table_z_val)
                states.append(
                    StageKinState(
                        op.span.stage_id,
                        arm,
                        total_ticks,
                        geos,
                        target_xyz=geos[arm].grasp_xyz.copy(),
                        path_xyz={arm: p_path},
                        tip_paths_xyz=({arm: t_paths} if t_paths else {}),
                    )
                )
        finally:
            if saved_q_ref is not None and getattr(robot, '_q_ref', None) is not None:
                robot._q_ref[:] = saved_q_ref

        return PlannedRollout(
            ok_prefix_len=len(ops),
            total_ops=len(ops),
            stage_states=states,
            t0_geometries=t0_geos,
            planned_steps=total_ticks,
        )

    def effector_wireframe_3d(self, stage_state: StageKinState, arm: str) -> EffectorGeometry3D:
        return stage_state.geometries[arm]


class ORHS2ActionHostAdapter:
    """ActionHostAdapter lowering approved prefixes through `ActionBatchCompiler` (1 fused dispatch)."""

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx

    def task_text(self) -> str:
        snap = self.ctx.runtime.latest_snapshot()
        return str(getattr(snap, "prompt", "") or getattr(snap, "task_name", "") or "manipulation task")

    def _stage_to_batch_op(self, op: StageOp, bc: Any) -> Any:
        kw = dict(op.kwargs)
        post_hook = kw.pop("_post_hook", None)
        if op.kind == "single_arm":
            wp_dict = kw.pop("_single_wp", None)
            if isinstance(wp_dict, dict):
                wps = [deepcopy(wp_dict)]
                from_move_to = bool(kw.pop("_from_move_to", False))
            else:
                wps = [bc._norm_move_to_wp(kw)]
                from_move_to = True
            op_kw: dict[str, Any] = {
                "arm": op.arm or kw.get("arm", "right"),
                "waypoints": wps,
                "gentle": bool(kw.get("gentle", False)),
                "dynamic": bool(op.dynamic or kw.get("dynamic", False)),
                "portal": bool(kw.get("portal", True if from_move_to else False)),
                "portal_explicit": bool(kw.get("portal_explicit", False)),
                "from_move_to": from_move_to,
                "min_clearance_m": kw.get("min_clearance_m"),
                "capture_views": bool(kw.get("capture_views", True)),
                "capture_history": kw.get("capture_history"),
                "raise_on_fault": bool(kw.get("raise_on_fault", False)),
                "measured_start": bool(kw.get("measured_start", False)),
            }
            return bc.BatchOp(op_id=op.op_id, kind="single_arm", kwargs=op_kw, post_hook=post_hook)

        if op.kind == "dual_arm":
            wp = deepcopy(kw.get("_dual_wp") or {})
            chain_kw = {
                k: deepcopy(v)
                for k, v in (kw.get("_chain_kw") or {}).items()
                if k in (
                    "approach", "free_roll", "frame", "gentle", "dynamic", "speed_scale",
                    "capture_views", "capture_history", "min_clearance_m", "maintain_squeeze", "raise_on_fault",
                )
            }
            return bc.BatchOp(op_id=op.op_id, kind="dual_arm", kwargs={"waypoints": [wp], **chain_kw}, post_hook=post_hook)

        if op.kind == "effector":
            ek = {k: deepcopy(v) for k, v in kw.items() if not k.startswith("_")}
            ek["arm"] = op.arm or ek.get("arm", "right")
            return bc.BatchOp(op_id=op.op_id, kind="effector", kwargs=ek, post_hook=post_hook)

        if op.kind == "wait":
            wk = {k: deepcopy(v) for k, v in kw.items() if not k.startswith("_")}
            return bc.BatchOp(op_id=op.op_id, kind="wait", kwargs=wk, post_hook=post_hook)

        if op.kind == "dex_segments":
            dk = {k: deepcopy(v) for k, v in kw.items() if not k.startswith("_")}
            seg = deepcopy(kw.get("_segment"))
            dk["segments"] = [seg] if seg is not None else deepcopy(dk.get("segments") or [])
            return bc.BatchOp(op_id=op.op_id, kind="dex_segments", kwargs=dk, post_hook=post_hook)

        if op.kind == "dex_path":
            pk = {k: deepcopy(v) for k, v in kw.items() if not k.startswith("_")}
            return bc.BatchOp(op_id=op.op_id, kind="dex_path", kwargs=pk, post_hook=post_hook)

        raise ValueError(f"Unsupported StageOp kind {op.kind!r}")

    def _fuse_dual_arm_chain(self, batch_ops: list[Any], bc: Any) -> list[Any]:
        """Coalesce adjacent dual_arm waypoints into one move_both_chain dispatch."""
        if len(batch_ops) <= 1:
            return batch_ops
        out: list[Any] = []
        for bop in batch_ops:
            if (
                out
                and out[-1].kind == "dual_arm"
                and bop.kind == "dual_arm"
                and not out[-1].kwargs.get("dynamic")
                and not bop.kwargs.get("dynamic")
                and len(out[-1].kwargs["waypoints"]) + len(bop.kwargs["waypoints"]) <= getattr(bc, "MAX_DUAL_WAYPOINTS", 8)
            ):
                prev = out[-1]
                prev_keys = {k: v for k, v in prev.kwargs.items() if k not in ("waypoints", "_fallback_ops")}
                cur_keys = {k: v for k, v in bop.kwargs.items() if k not in ("waypoints", "_fallback_ops")}
                if prev_keys == cur_keys:
                    prev.kwargs["waypoints"].extend(deepcopy(bop.kwargs["waypoints"]))
                    prev.source_ids.extend(bop.source_ids)
                    prev.rules = list(prev.rules) + ["F4:dual_chain_merge"]
                    continue
            out.append(bop)
        return out

    def commit_prefix(
        self,
        ops_prefix: list[StageOp],
        cached_plan: Any,
        *,
        on_op_committed: Any = None,
    ) -> CommitResult:
        _ = cached_plan
        bc = _import_batch_compiler()
        batch_ops = [self._stage_to_batch_op(op, bc) for op in ops_prefix]

        max_ticks = int(getattr(bc, "MAX_HAND_PATH_TICKS", 160))
        if getattr(self.ctx.robot.cfg_spec, "is_dex_hand", False):
            try:
                max_ticks = int(self.ctx.act.hand_state(_record=False).get("max_ticks") or max_ticks)
            except Exception:
                pass
        ws_field = getattr(self.ctx, "workspace_field", None)
        has_obs = bool(ws_field is not None and ws_field.has_obstacles())

        compiled = bc.compile_ops(batch_ops, max_ticks=max_ticks, has_obstacles=has_obs)
        compiled = self._fuse_dual_arm_chain(compiled, bc)

        all_rules: list[str] = []
        for cop in compiled:
            all_rules.extend(cop.rules)

        # Execute each fused BatchOp through ActionBatchCompiler._exec_single_op
        reps_by_src: dict[int, Any] = {}
        ordered_reps: list[Any] = []
        total_dispatches = 0
        total_steps = 0
        last_rep: Any = None
        ops_in = len(ops_prefix)
        pred_dispatches = len(compiled)
        for cop in compiled:
            rep, n_disp = self.ctx.batch_compiler._exec_single_op(cop)
            last_rep = rep
            total_dispatches += int(n_disp)
            total_steps += int(getattr(rep, "steps", 0) or 0)
            ordered_reps.append(rep)
            if int(n_disp) < len(cop.source_ids) and hasattr(rep, "extra") and isinstance(rep.extra, dict):
                rep.extra["batch_compiled"] = {
                    "ops_in": ops_in,
                    "dispatches_out": int(n_disp),
                    "rules": list(all_rules),
                }
            for sid in cop.source_ids:
                reps_by_src[sid] = rep
            if callable(on_op_committed):
                try:
                    on_op_committed(set(cop.source_ids), {sid: rep for sid in cop.source_ids})
                except Exception:
                    pass
            if not getattr(rep, "ok", True):
                break

        if total_dispatches < ops_in:
            for rep in ordered_reps:
                if hasattr(rep, "extra") and isinstance(rep.extra, dict):
                    rep.extra["batch_compiled"] = {
                        "ops_in": ops_in,
                        "dispatches_out": total_dispatches,
                        "rules": list(all_rules),
                    }
            rec = getattr(self.ctx, "rec", None)
            if rec is not None and hasattr(rec, "append_trace"):
                rec.append_trace(
                    {
                        "event": "batch_compile",
                        "ops_in": ops_in,
                        "dispatches_out": total_dispatches,
                        "rules": all_rules,
                        "dispatches_after": int(getattr(last_rep, "dispatches", 0) or 0),
                    }
                )

        aligned_reports = [reps_by_src.get(op.op_id, last_rep) for op in ops_prefix]
        ok_all = bool(last_rep is None or getattr(last_rep, "ok", True))
        err_msg = "" if ok_all else str(getattr(last_rep, "reason", ""))
        return CommitResult(ok=ok_all, dispatches=total_dispatches, steps=total_steps, reports=aligned_reports, error=err_msg)

    def queue_visual_feedback(self, img_rgb: np.ndarray, tag: str, caption: str) -> None:
        if hasattr(self.ctx.runtime, "queue_image"):
            self.ctx.runtime.queue_image(img_rgb, tag, caption=caption)

    def is_dynamic_op(self, op: StageOp) -> bool:
        return bool(op.kwargs.get("dynamic", False))


class ORHS2SpeculativeCompilerBridge:
    """Ergonomic facade on `CADTwinContext` integrating unrolling, Pass 1/2/3, and `ActionBatchCompiler`."""

    def __init__(
        self,
        ctx: Any,
        *,
        enabled: bool = True,
        enable_decision_pass: bool = True,
        decision_client: DecisionModelClient | None = None,
        config: CompilerConfig | None = None,
    ) -> None:
        self.ctx = ctx
        self.kin = ORHS2KinematicAdapter(ctx)
        self.cameras = ORHS2CameraRigAdapter(ctx)
        self.host = ORHS2ActionHostAdapter(ctx)
        self.compiler = SpeculativeRobotCompiler(
            self.kin,
            self.cameras,
            self.host,
            decision_client=decision_client,
            config=config
            or CompilerConfig(
                enabled=bool(enabled),
                enable_decision_pass=bool(enable_decision_pass),
                verify_min_stages=2,
                verify_min_displacement_m=0.06,
                raise_on_truncate_mid_cell=True,
            ),
            on_receipt=self._trace_receipt,
        )
        self._camera_dirty_in_queue = False

    @property
    def cfg(self) -> CompilerConfig:
        return self.compiler.cfg

    @property
    def active(self) -> bool:
        return self.compiler.active

    @property
    def last_receipt(self) -> CommitReceipt | None:
        return self.compiler.last_receipt

    def set_enabled(self, enabled: bool) -> dict[str, Any]:
        if self.compiler._queue:
            self.flush()
        prev = self.compiler.cfg.enabled
        self.compiler.cfg.enabled = bool(enabled)
        return {"ok": True, "prev_enabled": prev, "enabled": self.compiler.cfg.enabled}

    def cell_scope(self):
        self._camera_dirty_in_queue = False
        return self.compiler.cell_scope()

    def run_stage(self, lineno: int, end_lineno: int, snippet: str, thunk: Any) -> Any:
        return self.compiler.run_stage(lineno, end_lineno, snippet, thunk)

    def defer_print(self, fn: Any) -> None:
        self.compiler.defer_print(fn)

    def barrier(self) -> CommitReceipt | None:
        try:
            return self.compiler.barrier()
        finally:
            self._camera_dirty_in_queue = False

    def flush(self) -> CommitReceipt | None:
        try:
            return self.compiler.flush()
        finally:
            self._camera_dirty_in_queue = False

    def _trace_receipt(self, rec: CommitReceipt | None) -> None:
        if rec is None:
            return
        tr = getattr(self.ctx, "rec", None)
        if tr is not None and hasattr(tr, "append_trace"):
            tr.append_trace(
                {
                    "event": "speculative_compile",
                    "k_star": len(rec.executed_stages),
                    "stages_executed": list(rec.executed_stages),
                    "stopped_before": rec.stopped_before_stage,
                    "stopped_line": rec.stopped_before_line,
                    "stop_reason": rec.stop_reason,
                    "tail_prob": round(float(rec.tail_prob), 4),
                    "dispatches": int(rec.dispatches),
                    "latency_ms": round(float(rec.latency_ms), 1),
                    "fallback": str(rec.fallback or ""),
                }
            )

    def _sync_camera_dirty(self) -> None:
        if not self.compiler._queue:
            self._camera_dirty_in_queue = False

    def enqueue_move_to(
        self,
        arm: str,
        xyz_or_T: Any,
        *,
        post_hook: Any = None,
        portal_explicit: bool = False,
        **kwargs: Any,
    ) -> SpeculativeDeferredReport:
        self._sync_camera_dirty()
        kw = dict(kwargs)
        v_mode = str(kw.pop("verify_mode", "auto") or "auto")
        if self._camera_dirty_in_queue:
            kw["_moves_camera"] = True
            v_mode = "skip"
        kw["xyz_or_T"] = deepcopy(xyz_or_T)
        kw["portal_explicit"] = bool(portal_explicit)
        kw["_from_move_to"] = True
        if post_hook is not None:
            kw["_post_hook"] = post_hook
        tgt_xyz = _to_xyz(xyz_or_T)
        g_s = f" g={kw['grip']}" if kw.get("grip") is not None else (f" h={kw['hand']}" if kw.get("hand") is not None else "")
        summ = f"move {arm}{g_s}" + (f" to [{tgt_xyz[0]:.3f},{tgt_xyz[1]:.3f},{tgt_xyz[2]:.3f}]" if tgt_xyz is not None else "")
        return self.compiler.enqueue(
            "single_arm",
            arm=arm,
            kwargs=kw,
            dynamic=bool(kw.get("dynamic", False)),
            verify_mode=v_mode,
            summary=summ,
            target_xyz=tgt_xyz,
        )

    def enqueue_move_chain(
        self,
        arm: str,
        waypoints: list[Any],
        *,
        post_hook: Any = None,
        **kwargs: Any,
    ) -> SpeculativeDeferredReport:
        self._sync_camera_dirty()
        kw_clean = dict(kwargs)
        chain_v_mode = str(kw_clean.pop("verify_mode", "auto") or "auto")
        raw_wps: list[Any] = []
        wp_v_modes: list[str | None] = []
        for w in list(waypoints or []):
            if isinstance(w, dict):
                w_copy = deepcopy(w)
                vm = w_copy.pop("verify_mode", None)
                raw_wps.append(w_copy)
                wp_v_modes.append(str(vm) if vm is not None else None)
            else:
                raw_wps.append(deepcopy(w))
                wp_v_modes.append(None)
        bc = _import_batch_compiler()
        fake_op = bc.BatchOp(op_id=0, kind="single_arm", kwargs={"arm": arm, "waypoints": raw_wps, **deepcopy(kw_clean)})
        wps = bc._norm_single_waypoints(fake_op)
        if not wps:
            return self.enqueue_wait(steps=0)
        last_proxy: SpeculativeDeferredReport | None = None
        for wi, wp in enumerate(wps):
            v_mode = wp_v_modes[wi] if (wi < len(wp_v_modes) and wp_v_modes[wi] is not None) else chain_v_mode
            op_kw = {
                "gentle": bool(kw_clean.get("gentle", False)),
                "dynamic": bool(kw_clean.get("dynamic", False) or wp.get("dynamic", False)),
                "portal": False,
                "portal_explicit": False,
                "min_clearance_m": kw_clean.get("min_clearance_m"),
                "capture_views": bool(kw_clean.get("capture_views", True)),
                "capture_history": kw_clean.get("capture_history"),
                "raise_on_fault": bool(kw_clean.get("raise_on_fault", False)),
                "measured_start": bool(kw_clean.get("measured_start", False) if wi == 0 else False),
                "_single_wp": wp,
                "_from_move_to": False,
            }
            if self._camera_dirty_in_queue:
                op_kw["_moves_camera"] = True
                v_mode = "skip"
            if wi == len(wps) - 1 and post_hook is not None:
                op_kw["_post_hook"] = post_hook
            tgt = _to_xyz(_extract_wp_target(wp))
            g_s = f" g={wp['grip']}" if wp.get("grip") is not None else (f" h={wp['hand']}" if wp.get("hand") is not None else "")
            summ = (
                f"hold {arm}{g_s}"
                if wp.get("hold_current")
                else f"chain {arm}#{wi + 1}/{len(wps)}{g_s}" + (f" [{tgt[0]:.3f},{tgt[1]:.3f},{tgt[2]:.3f}]" if tgt is not None else "")
            )
            last_proxy = self.compiler.enqueue(
                "single_arm",
                arm=arm,
                kwargs=op_kw,
                dynamic=bool(op_kw["dynamic"]),
                verify_mode=v_mode,
                summary=summ,
                target_xyz=tgt,
            )
        assert last_proxy is not None
        return last_proxy

    def enqueue_move_both(self, left: Any = None, right: Any = None, **kwargs: Any) -> SpeculativeDeferredReport:
        wp: dict[str, Any] = {}
        if left is not None:
            wp["left"] = deepcopy(left)
        if right is not None:
            wp["right"] = deepcopy(right)
        for k_src in (
            "left_grip", "right_grip", "left_hand", "right_hand", "grip",
            "left_gap_m", "right_gap_m",
            "left_yaw_rad", "right_yaw_rad", "left_pitch_rad", "right_pitch_rad", "pitch_rad",
            "left_frame", "right_frame",
            "waist", "q_waist", "head", "q_head",
            "steps", "hold_ticks", "linear", "speed_scale", "dynamic",
        ):
            if kwargs.get(k_src) is not None:
                wp[k_src] = deepcopy(kwargs[k_src])
        return self.enqueue_move_both_chain([wp], **kwargs)

    def enqueue_move_both_chain(self, waypoints: list[dict[str, Any]], **kwargs: Any) -> SpeculativeDeferredReport:
        self._sync_camera_dirty()
        kw_clean = dict(kwargs)
        chain_v_mode = str(kw_clean.pop("verify_mode", "auto") or "auto")
        wps = [deepcopy(w) for w in list(waypoints or [])]
        if not wps:
            return self.enqueue_wait(steps=0)
        chain_kw = {
            k: deepcopy(kw_clean[k])
            for k in (
                "approach", "free_roll", "frame", "gentle", "dynamic", "speed_scale",
                "capture_views", "capture_history", "min_clearance_m", "maintain_squeeze", "raise_on_fault",
            )
            if k in kw_clean
        }
        last_proxy: SpeculativeDeferredReport | None = None
        for wi, wp in enumerate(wps):
            wp_v_mode = wp.pop("verify_mode", None)
            v_mode = str(wp_v_mode) if wp_v_mode is not None else chain_v_mode
            moves_cam = any(wp.get(ck) is not None for ck in ("waist", "q_waist", "head", "q_head"))
            if moves_cam:
                self._camera_dirty_in_queue = True
            l_act = wp.get("left") is not None or wp.get("left_grip") is not None or wp.get("left_hand") is not None
            r_act = wp.get("right") is not None or wp.get("right_grip") is not None or wp.get("right_hand") is not None
            arm_lbl = "both" if (l_act and r_act) else ("left" if l_act else "right")
            tgt = _to_xyz(wp.get("left") if l_act else wp.get("right"))
            op_kw: dict[str, Any] = {
                "_dual_wp": wp,
                "_chain_kw": chain_kw,
                "dynamic": bool(chain_kw.get("dynamic") or wp.get("dynamic")),
            }
            if self._camera_dirty_in_queue:
                op_kw["_moves_camera"] = True
                v_mode = "skip"
            last_proxy = self.compiler.enqueue(
                "dual_arm",
                arm=arm_lbl,
                kwargs=op_kw,
                dynamic=bool(op_kw["dynamic"]),
                verify_mode=v_mode,
                summary=f"dual({arm_lbl})#{wi + 1}/{len(wps)}",
                target_xyz=tgt,
            )
        assert last_proxy is not None
        return last_proxy

    def enqueue_effector(self, arm: str, **kwargs: Any) -> SpeculativeDeferredReport:
        self._sync_camera_dirty()
        kw = deepcopy(kwargs)
        kw.pop("verify_mode", None)
        val = kw.get("grip", kw.get("hand", kw.get("val")))
        return self.compiler.enqueue(
            "effector",
            arm=arm,
            kwargs=kw,
            verify_mode="skip",
            summary=f"effector {arm} {val}",
        )

    def enqueue_wait(self, steps: int = 15, **kwargs: Any) -> SpeculativeDeferredReport:
        self._sync_camera_dirty()
        kw = {"steps": int(steps), **deepcopy(kwargs)}
        kw.pop("verify_mode", None)
        return self.compiler.enqueue(
            "wait",
            arm=None,
            intent="WAIT",
            kwargs=kw,
            verify_mode="skip",
            summary=f"wait({int(steps)})",
        )

    def enqueue_dex_segments(self, seq: int, segments: list[dict[str, Any]], **kwargs: Any) -> SpeculativeDeferredReport:
        self._sync_camera_dirty()
        segs = [deepcopy(s) for s in list(segments or [])]
        if not segs:
            return self.enqueue_wait(steps=0)
        last_proxy: SpeculativeDeferredReport | None = None
        for si, seg in enumerate(segs):
            raw_l = seg.get("left_arm", seg.get("left"))
            raw_r = seg.get("right_arm", seg.get("right"))
            l_act = raw_l is not None or seg.get("left_hand") is not None
            r_act = raw_r is not None or seg.get("right_hand") is not None
            arm_lbl = "both" if (l_act and r_act) else ("left" if l_act else "right")
            op_kw = {"seq": int(seq), "_segment": seg, **deepcopy(kwargs)}
            op_kw.pop("verify_mode", None)
            raw_tgt = raw_l if l_act else raw_r
            is_joint_vec = False
            if raw_tgt is not None and not isinstance(raw_tgt, (str, dict)):
                try:
                    arr_t = np.asarray(raw_tgt, dtype=np.float64)
                    if arr_t.ndim == 1 and arr_t.size == int(self.ctx.robot.arm_dof):
                        is_joint_vec = True
                except (TypeError, ValueError):
                    pass
            last_proxy = self.compiler.enqueue(
                "dex_segments",
                arm=arm_lbl,
                kwargs=op_kw,
                verify_mode="skip",
                summary=f"dex_seg({arm_lbl})#{si + 1}/{len(segs)}",
                target_xyz=(None if is_joint_vec else _to_xyz(raw_tgt)),
            )
        assert last_proxy is not None
        return last_proxy

    def enqueue_dex_path(self, seq: int, **kwargs: Any) -> SpeculativeDeferredReport:
        self._sync_camera_dirty()
        kw = {"seq": int(seq), **deepcopy(kwargs)}
        kw.pop("verify_mode", None)
        return self.compiler.enqueue(
            "dex_path",
            arm=None,
            kwargs=kw,
            verify_mode="skip",
            summary=f"dex_path(seq={int(seq)})",
        )
