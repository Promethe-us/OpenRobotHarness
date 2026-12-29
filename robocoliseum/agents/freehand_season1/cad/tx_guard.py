"""Pre-commit physical consistency gate: 15-axis URDF OBB SAT, homotopy, ledger & abstract+ban advisories."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from core_hw.state import ARMS, Snapshot
from core_hw.urdf_spec import POS_TOL_M, RobotSpec

# Strictly grounded kinematic & algorithmic constants (zero empirical task parameters)
CART_STALL_TOL_M = 0.01  # KIN: 10 mm Cartesian arrival/stall tolerance (5x POS_TOL_M)
LEDGER_MATCH_TOL_M = 10.0 * POS_TOL_M  # KIN: 20 mm pose clustering radius for falsification ledger & tabu
MAX_LOCAL_JOINT_JUMP_RAD = math.pi * 0.5  # KIN: pi/2 rad local homotopy branch continuity ceiling
ALT_YAW_INNER_RAD = math.pi / 6  # KIN: pi/6 rad primary yaw recovery neighbor
ALT_YAW_OUTER_RAD = math.pi / 4  # KIN: pi/4 rad secondary yaw recovery neighbor
HOMOTOPY_YAW_TOL_RAD = math.pi / 6  # KIN: orientation tolerance for falsification ledger matching
MIN_CROSS_AXIS_NORM = 1e-6  # ALG: parallel edge cross-product norm floor in 15-axis SAT
SAT_EPS_M = 1e-9  # ALG: separating axis numerical stability tolerance
MAX_ALT_HINTS = 4  # ALG: maximum non-falsified IK recovery suggestions returned per warning
LOCAL_SEED_IK_ITERS = 36  # ALG: fast branch-continuation IK refinement iterations
M_TO_MM = 1000.0  # KIN: metric-to-millimeter conversion factor
TABU_NUDGE_AT = 2  # ALG: Glover tabu advisory threshold on near-identical repeated failures
TABU_VETO_AT = 3  # ALG: Glover tabu strong-ban threshold on repeated near-identical failures
FIELD_CHECK_SAMPLES = 12  # ALG: dense joint interpolation samples for workspace obstacle precheck


def arm_obbs(
    robot: RobotSpec,
    arm: str,
    q6: np.ndarray,
    grip: float = 1.0,
    *,
    include_fingers: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute world-space OBB (centers, rotation matrices, half_extents) for moving URDF links."""
    poses = robot.link_poses_world(arm, q6, grip)
    centers: list[np.ndarray] = []
    rots: list[np.ndarray] = []
    halves: list[np.ndarray] = []
    for lname, c_loc, h_loc in getattr(robot, "link_aabbs", []):
        if not include_fingers and lname in ("link7", "link8"):
            continue
        tf = poses.get(lname)
        if tf is None:
            continue
        rot = tf[:3, :3]
        centers.append(tf[:3, 3] + rot @ c_loc)
        rots.append(rot)
        halves.append(h_loc)
    if not centers:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 3, 3), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
        )
    return np.asarray(centers, dtype=np.float64), np.asarray(rots, dtype=np.float64), np.asarray(halves, dtype=np.float64)


def _arm_sphere_clouds(
    robot: RobotSpec,
    arm: str,
    q6: np.ndarray,
    grip: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world-space (centers, radii) for collision_X5A.yml spheres (link2..link6 only)."""
    spheres = getattr(robot, "collision_spheres", None) or []
    if not spheres:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    poses = robot.link_poses_world(arm, q6, grip)
    centers: list[np.ndarray] = []
    radii: list[float] = []
    for lname, c_loc, rad in spheres:
        tf = poses.get(lname)
        if tf is None:
            continue
        centers.append(tf[:3, 3] + tf[:3, :3] @ c_loc)
        radii.append(float(rad))
    if not centers:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    return np.asarray(centers, dtype=np.float64), np.asarray(radii, dtype=np.float64)


def arm_obb_signed_gap(
    robot: RobotSpec,
    q_left: np.ndarray,
    g_left: float,
    q_right: np.ndarray,
    g_right: float,
    *,
    include_fingers: bool = False,
) -> float:
    """Exact inter-arm signed surface gap (m) using collision_X5A.yml spheres (link2..link6) or 15-axis OBB SAT."""
    if not include_fingers and getattr(robot, "collision_spheres", None):
        cA, rA = _arm_sphere_clouds(robot, "left", q_left, g_left)
        cB, rB = _arm_sphere_clouds(robot, "right", q_right, g_right)
        if cA.shape[0] > 0 and cB.shape[0] > 0:
            dist = np.linalg.norm(cB[None, :, :] - cA[:, None, :], axis=2)
            return float(np.min(dist - (rA[:, None] + rB[None, :])))
    cA, RA, hA = arm_obbs(robot, "left", q_left, g_left, include_fingers=include_fingers)
    cB, RB, hB = arm_obbs(robot, "right", q_right, g_right, include_fingers=include_fingers)
    if cA.shape[0] == 0 or cB.shape[0] == 0:
        return 1.0
    d = cB[None, :, :] - cA[:, None, :]
    rot_rel = np.einsum("mia,nib->mnab", RA, RB)
    abs_rel = np.abs(rot_rel) + SAT_EPS_M
    tA = np.einsum("mni,mia->mna", d, RA)
    tB = np.einsum("mni,nib->mnb", d, RB)
    sepA = np.abs(tA) - (hA[:, None, :] + np.einsum("mnab,nb->mna", abs_rel, hB))
    sepB = np.abs(tB) - (np.einsum("mnab,ma->mnb", abs_rel, hA) + hB[None, :, :])
    max_sep = np.maximum(sepA.max(axis=2), sepB.max(axis=2))
    axes = (0, 1, 2)
    n_axes = len(axes)
    for a in axes:
        a1, a2 = (a + 1) % n_axes, (a + 2) % n_axes
        for b in axes:
            b1, b2 = (b + 1) % n_axes, (b + 2) % n_axes
            cross = np.cross(RA[:, None, :, a], RB[None, :, :, b])
            ln = np.linalg.norm(cross, axis=2)
            valid = ln > MIN_CROSS_AXIS_NORM
            if not np.any(valid):
                continue
            proj_d = np.abs(tA[:, :, a2] * rot_rel[:, :, a1, b] - tA[:, :, a1] * rot_rel[:, :, a2, b])
            rA = hA[:, None, a1] * abs_rel[:, :, a2, b] + hA[:, None, a2] * abs_rel[:, :, a1, b]
            rB = hB[None, :, b1] * abs_rel[:, :, a, b2] + hB[None, :, b2] * abs_rel[:, :, a, b1]
            sep_cross = np.where(valid, (proj_d - (rA + rB)) / np.where(valid, ln, 1.0), -M_TO_MM)
            max_sep = np.maximum(max_sep, sep_cross)
    return float(max_sep.min())


def _pose_delta(T_a: np.ndarray, T_b: np.ndarray) -> tuple[float, float]:
    pos_d = float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]))
    rot_d = float(np.linalg.norm(Rotation.from_matrix(T_a[:3, :3] @ T_b[:3, :3].T).as_rotvec()))
    return pos_d, rot_d


@dataclass
class FalsificationEntry:
    arm: str
    T_flange: np.ndarray
    reason: str
    step: int


class FalsificationLedger:
    """Episode-scoped failed pose ledger preventing repeated blind retries."""

    def __init__(self) -> None:
        self.entries: list[FalsificationEntry] = []

    def clear(self) -> None:
        self.entries.clear()

    def record_failure(self, arm: str, T_flange: np.ndarray, reason: str, step: int) -> None:
        self.entries.append(
            FalsificationEntry(
                arm=str(arm),
                T_flange=np.asarray(T_flange, dtype=np.float64).reshape(4, 4).copy(),
                reason=str(reason),
                step=int(step),
            )
        )

    def count_matches(self, arm: str, T_flange: np.ndarray) -> int:
        T_arr = np.asarray(T_flange, dtype=np.float64).reshape(4, 4)
        cnt = 0
        for ent in self.entries:
            if ent.arm != arm:
                continue
            pos_d, rot_d = _pose_delta(T_arr, ent.T_flange)
            if pos_d <= LEDGER_MATCH_TOL_M and rot_d <= HOMOTOPY_YAW_TOL_RAD:
                cnt += 1
        return cnt

    def _matches(self, arm: str, T_flange: np.ndarray) -> FalsificationEntry | None:
        for ent in reversed(self.entries):
            if ent.arm != arm:
                continue
            pos_d, rot_d = _pose_delta(T_flange, ent.T_flange)
            if pos_d <= LEDGER_MATCH_TOL_M and rot_d <= HOMOTOPY_YAW_TOL_RAD:
                return ent
        return None

    def check(
        self,
        robot: RobotSpec,
        arm: str,
        T_fl_des: np.ndarray,
        q_seed: np.ndarray,
        *,
        offset_vec: np.ndarray | None = None,
    ) -> tuple[bool, list[dict[str, Any]]]:
        """Strictly read-only check returning (prior_failure, alt_hints) for an incoming pose."""
        if os.environ.get("CLEANPLUS_NO_LEDGER") == "1":
            return False, []
        T_arr = np.asarray(T_fl_des, dtype=np.float64).reshape(4, 4)
        hit = self._matches(arm, T_arr)
        if hit is None:
            return False, []
        off = np.zeros(3, dtype=np.float64) if offset_vec is None else np.asarray(offset_vec, dtype=np.float64).reshape(3)
        p_tgt = T_arr[:3, 3] + T_arr[:3, :3] @ off
        hints: list[dict[str, Any]] = []
        for dy in (-ALT_YAW_INNER_RAD, ALT_YAW_INNER_RAD, -ALT_YAW_OUTER_RAD, ALT_YAW_OUTER_RAD):
            if len(hints) >= MAX_ALT_HINTS:
                break
            Rz = Rotation.from_euler("z", dy, degrees=False).as_matrix()
            T_cand = np.eye(4, dtype=np.float64)
            T_cand[:3, :3] = Rz @ T_arr[:3, :3]
            T_cand[:3, 3] = p_tgt
            qc, okc, pec, _ = robot.solve_ik(arm, T_cand, q_seed, offset_local=off, max_iters=LOCAL_SEED_IK_ITERS)
            if not okc:
                continue
            T_fl_c = robot.fk(arm, qc).copy()
            T_fl_c[:3, 3] = p_tgt - T_fl_c[:3, :3] @ off
            if self._matches(arm, T_fl_c) is not None:
                continue
            hints.append(
                {
                    "delta_yaw_deg": round(math.degrees(dy), 1),
                    "err_mm": round(float(pec) * M_TO_MM, 2),
                }
            )
        return True, hints


_CAUSAL_BAN_MESSAGES: dict[str, str] = {
    "ik_unreachable": (
        "Target pose lies outside reachable workspace or orientation envelope; "
        "shift target >= 25 mm inside workspace, adjust yaw >= 30 deg, or switch arm."
    ),
    "below_table_floor": (
        "Distal fingertip breaches tabletop safety floor along planned trajectory; "
        "raise target Z above tabletop plane or use touch_probe for surface contact."
    ),
    "collision_precheck": (
        "Inter-arm URDF OBB collision predicted along planned path; "
        "retract opposite arm first or widen lateral clearance by >= 30 mm."
    ),
    "homotopy_branch_flip": (
        "Local IK solution flips wrist/joint branch (> 90 deg discontinuity); "
        "insert intermediate transit waypoint or rotate yaw >= 30 deg."
    ),
    "rcm_path_blocked": (
        "SE(3) pivot trajectory leaves reachable envelope or fails linear continuity; "
        "split pivot into smaller angular increments or adjust pivot center."
    ),
    "stalled_before_target": (
        "Arm stalled short of target due to physical contact or obstruction; "
        "capture live views, re-ground 3D target, or use touch_probe / mode='compliant'."
    ),
    "workspace_obstacle_collision": (
        "Planned transit intersects elevated workspace obstacle H_t(x,y); "
        "raise transit Z above obstacle height or set linear=None for automatic 3-leg portal lift."
    ),
    "rigid_contact_stop": (
        "Compliant overdrive hit a rigid stop without yielding; "
        "retract and re-ground target or shift lateral alignment by >= 20 mm."
    ),
    "hold_lost": (
        "Jaw gap collapsed unexpectedly during transit; "
        "verify grasp closure and object alignment before lifting."
    ),
}


def format_abstract_ban_error(
    reason: str,
    *,
    repeated_count: int = 0,
    low_clearance_mm: float | None = None,
) -> str:
    """Format causal physics error WITHOUT echoing failed target coordinates or raw call arguments."""
    if not reason:
        if low_clearance_mm is not None:
            return f"Low inter-arm clearance ({low_clearance_mm:.1f} mm); widen arm separation on next move."
        return ""
    base = _CAUSAL_BAN_MESSAGES.get(
        reason,
        f"Motion blocked ({reason}); inspect live camera views and alter approach by >= 25 mm.",
    )
    if repeated_count >= TABU_VETO_AT:
        return (
            f"{base} [Tabu ban: {repeated_count} consecutive failures near this pose; "
            "change strategy, re-triangulate from 2 views, or shift >= 30 mm / >= 30 deg yaw.]"
        )
    if repeated_count >= TABU_NUDGE_AT:
        return (
            f"{base} [Tabu advisory: repeated failure near this pose; "
            "shift target >= 25 mm or adjust yaw >= 30 deg rather than retrying.]"
        )
    return base


@dataclass
class TxPrecommitResult:
    ok: bool
    reason: str = ""
    obb_gap_m: float = 1.0
    homotopy_jump_rad: float = 0.0
    floor_clear_m: float = 1.0
    obstacle_clear_m: float = 1.0
    low_clearance_mm: float | None = None
    prior_failure: bool = False
    alt_hint: list[dict[str, Any]] = field(default_factory=list)
    q_goal_map: dict[str, np.ndarray] = field(default_factory=dict)


def _sample_indices(length: int) -> list[int]:
    if length <= 0:
        return []
    if length <= 5:
        return list(range(length))
    mid = length // 2
    q1 = length // 4
    q3 = (mid + length - 1) // 2
    return sorted({0, q1, mid, q3, length - 1})


def check_motion_precommit(
    robot: RobotSpec,
    active_arms: list[str],
    q_start_map: dict[str, np.ndarray],
    q_traj_map: dict[str, list[np.ndarray] | None],
    q_goal_map: dict[str, np.ndarray],
    g_cmd_map: dict[str, float | None],
    snap: Snapshot,
    *,
    handoff: bool = False,
    T_fl_des_map: dict[str, np.ndarray] | None = None,
    offset_map: dict[str, np.ndarray] | None = None,
    local_only_map: dict[str, bool] | None = None,
    workspace_field: Any = None,
) -> TxPrecommitResult:
    """Validate homotopy continuity, table floor clearance, and 15-axis URDF OBB clearance."""
    q_out = {a: np.asarray(q_goal_map[a], dtype=np.float64).copy() for a in ARMS if a in q_goal_map}
    use_homotopy = os.environ.get("CLEANPLUS_NO_HOMOTOPY") != "1"
    use_obb = os.environ.get("CLEANPLUS_NO_OBB") != "1"
    max_jump = 0.0
    min_floor = 1.0

    # 1. Local homotopy branch continuity check (try local seed continuation before rejecting flip)
    if use_homotopy and local_only_map:
        for arm in active_arms:
            if not local_only_map.get(arm, False):
                continue
            jump = float(np.max(np.abs(q_out[arm] - q_start_map[arm])))
            if jump > MAX_LOCAL_JOINT_JUMP_RAD and T_fl_des_map and arm in T_fl_des_map:
                off = offset_map[arm] if (offset_map and arm in offset_map) else None
                T_tgt = robot.fk(arm, q_out[arm], offset_local=off)
                qc, okc, _pe, _re = robot._run_ik_seed(
                    arm, T_tgt, q_start_map[arm], off, LOCAL_SEED_IK_ITERS, POS_TOL_M, HOMOTOPY_YAW_TOL_RAD
                )
                if okc and float(np.max(np.abs(qc - q_start_map[arm]))) <= MAX_LOCAL_JOINT_JUMP_RAD:
                    q_out[arm] = qc
                    if q_traj_map.get(arm):
                        q_traj_map[arm] = None
                    jump = float(np.max(np.abs(qc - q_start_map[arm])))
            max_jump = max(max_jump, jump)
            if jump > MAX_LOCAL_JOINT_JUMP_RAD:
                return TxPrecommitResult(
                    ok=False,
                    reason="homotopy_branch_flip",
                    homotopy_jump_rad=jump,
                    q_goal_map=q_out,
                )

    # 2. Sample trajectory states across start / interpolated / end
    traj_samples: dict[str, list[np.ndarray]] = {}
    max_samples = 1
    for arm in ARMS:
        tr = q_traj_map.get(arm)
        if arm in active_arms and tr:
            idxs = _sample_indices(len(tr))
            pts = [q_start_map[arm]] + [tr[i] for i in idxs] + [q_out[arm]]
        elif arm in active_arms:
            q_mid = 0.5 * (q_start_map[arm] + q_out[arm])
            pts = [q_start_map[arm], q_mid, q_out[arm]]
        else:
            pts = [q_start_map[arm]]
        traj_samples[arm] = pts
        max_samples = max(max_samples, len(pts))

    # 3. Table floor clearance check on active arm samples
    for arm in active_arms:
        for q_s in traj_samples[arm]:
            tip_z = float(robot.fk(arm, q_s, offset_local=robot.tip_offset_xyz)[2, 3])
            clr = tip_z - float(robot.table_z)
            min_floor = min(min_floor, clr)
            if clr < -POS_TOL_M:
                return TxPrecommitResult(
                    ok=False,
                    reason="below_table_floor",
                    homotopy_jump_rad=max_jump,
                    floor_clear_m=clr,
                    q_goal_map=q_out,
                )

    # 3b. Workspace elevation field H_t(x, y) obstacle clearance check (link6 flange/wrist only; zero finger checks)
    min_obs_clr = 1.0
    if workspace_field is not None and workspace_field.has_obstacles():
        for arm in active_arms:
            tr_full = q_traj_map.get(arm)
            if tr_full:
                q_seq = [q_start_map[arm]] + list(tr_full)
            else:
                q_seq = [
                    (1.0 - float(k) / float(FIELD_CHECK_SAMPLES)) * q_start_map[arm]
                    + (float(k) / float(FIELD_CHECK_SAMPLES)) * q_out[arm]
                    for k in range(FIELD_CHECK_SAMPLES + 1)
                ]
            pts_w = [robot.fk(arm, q_s)[:3, 3] for q_s in q_seq]
            p_s0 = pts_w[0]
            p_e0 = pts_w[-1]
            hd_m, hr_m = workspace_field.get_held_extent(arm)
            collides, clr_obs, _ = workspace_field.check_trajectory_collision(
                np.asarray(pts_w, dtype=np.float64),
                p_s0,
                p_e0,
                held_drop_m=hd_m,
                held_radius_m=hr_m,
            )
            min_obs_clr = min(min_obs_clr, clr_obs)
            if collides:
                return TxPrecommitResult(
                    ok=False,
                    reason="workspace_obstacle_collision",
                    homotopy_jump_rad=max_jump,
                    floor_clear_m=min_floor,
                    obstacle_clear_m=clr_obs,
                    q_goal_map=q_out,
                )

    # 4. 15-axis inter-arm URDF OBB SAT check (link2..link6 only; zero gripper finger collision)
    min_gap = 1.0
    if use_obb:
        g_l = float(g_cmd_map["left"]) if g_cmd_map.get("left") is not None else float(snap.arms["left"].gripper)
        g_r = float(g_cmd_map["right"]) if g_cmd_map.get("right") is not None else float(snap.arms["right"].gripper)
        _ = handoff
        for idx in range(max_samples):
            ql = traj_samples["left"][min(idx, len(traj_samples["left"]) - 1)]
            qr = traj_samples["right"][min(idx, len(traj_samples["right"]) - 1)]
            gap = arm_obb_signed_gap(robot, ql, g_l, qr, g_r, include_fingers=False)
            min_gap = min(min_gap, gap)
            if gap < 0.0:
                return TxPrecommitResult(
                    ok=False,
                    reason="collision_precheck",
                    obb_gap_m=gap,
                    homotopy_jump_rad=max_jump,
                    floor_clear_m=min_floor,
                    q_goal_map=q_out,
                )

    low_clr = round(min_gap * M_TO_MM, 2) if 0.0 <= min_gap < LEDGER_MATCH_TOL_M else None
    return TxPrecommitResult(
        ok=True,
        obb_gap_m=min_gap,
        homotopy_jump_rad=max_jump,
        floor_clear_m=min_floor,
        obstacle_clear_m=min_obs_clr,
        low_clearance_mm=low_clr,
        q_goal_map=q_out,
    )
