"""Orthogonal FreeHand action engine with strict mode='free', full dry_run parity, and stationary CoTracker3 servo."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from core_hw.state import ARMS, Snapshot
from core_hw.urdf_spec import (
    DT_CONTROL_S,
    GRAZING_MIN_RAD,
    MIN_RAY_DEPTH_M,
    POS_TOL_M,
    SETTLE_STILL_RAD,
    SETTLE_TOL_RAD,
    STEP_JOINT_CLAMP_RAD,
    CameraModel,
    RobotSpec,
    validate_stereo_rays,
)
from .commit_witness import CommitWitnessRing
from .curobo_client import CuroboClient, opposite_arm_cuboids, resolve_planner_mode
from .perceive import CADPerception, M_TO_MM, _AttrDict, track_patch_ncc
from .tx_guard import (
    CART_STALL_TOL_M,
    LEDGER_MATCH_TOL_M,
    FalsificationLedger,
    check_motion_precommit,
    format_abstract_ban_error,
)

# Strictly grounded kinematic / control constants (zero empirical task parameters)
MAX_CART_STEP_M = 10.0 * POS_TOL_M  # KIN: 20 mm nominal per-tick Cartesian ramp span
MAX_ROT_STEP_RAD = DT_CONTROL_S * math.pi * 0.5  # KIN: nominal 90 deg/s Cartesian angular step (rad/tick)
MAX_JOINT_STEP_RAD = 3.0 * DT_CONTROL_S  # KIN: nominal 3.0 rad/s smooth joint step (rad/tick)
STALL_SETTLE_STEPS = 2  # KIN: consecutive stationary ticks confirming contact stall
AUTO_SETTLE_STEPS = 3  # KIN: closed-loop PD settling ticks at target pose
MIN_AUTO_RAMP_STEPS = 3  # KIN: minimum smooth ramp ticks when steps=None
MAX_AUTO_RAMP_STEPS = 28  # KIN: upper bound on auto-scaled ramp ticks
DEFAULT_GRIP_STEPS = 8  # KIN: discrete grip stroke frames
WAYPOINT_IK_ITERS = 24  # ALG: per-waypoint IK refinement iterations for linear SE(3)
SERVO_GAIN = 0.6  # ALG: damped Image-Jacobian proportional feedback gain
SERVO_DAMP_PX = 0.02  # ALG: Levenberg-Marquardt Jacobian damping factor (px/m scale)
SERVO_MAX_STEP_M = 4.0 * POS_TOL_M  # KIN: max 8 mm Cartesian step per visual servo tick
SERVO_DEFAULT_RADIUS_M = 4.0 * MAX_CART_STEP_M  # KIN: max 80 mm excursion radius guard during servo
SERVO_DEFAULT_TOL_PX = 3.0  # SENSOR: default pixel convergence tolerance for stationary head servo
SERVO_MIN_TOL_PX = 0.25  # SENSOR: minimum pixel convergence tolerance floor
SERVO_ROT_TOL_RAD = math.pi / 90.0  # KIN: 2 deg orientation lock tolerance during visual servo
SERVO_IK_POS_TOL_M = 2.0 * POS_TOL_M  # KIN: 4 mm IK step tolerance during visual servo
SERVO_CONF_MIN = 0.4  # SENSOR: minimum CoTracker3 confidence score to accept tracked pixel
VISUAL_ALIGN_TOL_MM = 1.5  # KIN: 1.5 mm lateral centering convergence tolerance
VISUAL_ALIGN_TOL_PX = 3.5  # SENSOR: 3.5 px static-frame centering convergence tolerance
VISUAL_ALIGN_MAX_HOPS = 5  # ALG: max static-wrist micro-hop iterations
VISUAL_ALIGN_GAIN = 0.7  # ALG: damped lateral feedback gain per visual_align micro-hop
MIN_TRIANG_PARALLAX_DEG = 2.0  # KIN: minimum baseline parallax for multi-hop 3D refinement
ALIGN_MAX_EP_GAP_M = 0.010  # KIN: 10 mm epipolar ray-gap floor for visual_align 3D refinement
CUROBO_RESAMPLE_CLAMP_FRAC = 0.8  # ALG: joint-step headroom fraction when resampling dense cuRobo paths


def _coerce_grip_val(val: Any) -> float:
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("open", "release"):
            return 1.0
        if s in ("close", "closed", "grasp"):
            return 0.0
    return float(val)


def _smoothstep(tau: float) -> float:
    """C1 zero-endpoint-velocity cosine smoothstep on [0, 1]."""
    return 0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, tau))))


def _plan_step_schedule(
    max_dq: float, cart_dist_m: float, rot_dist_rad: float, steps: int | None, gentle: bool = False, impulse: bool = False
) -> tuple[int, int, int]:
    """Compute (ramp_steps, min_budget, max_budget) from linear, angular, and joint spans."""
    if max_dq <= SETTLE_TOL_RAD and cart_dist_m <= POS_TOL_M and rot_dist_rad <= SETTLE_TOL_RAD:
        if steps is None:
            return 1, 2, 2
        req0 = max(1, int(steps))
        return 1, min(2, req0), min(2, req0)
    if impulse:
        j_ramp = int(math.ceil(max_dq / (0.5 * STEP_JOINT_CLAMP_RAD)))
        c_ramp = int(math.ceil(cart_dist_m / (2.0 * MAX_CART_STEP_M)))
        r_ramp = int(math.ceil(rot_dist_rad / MAX_ROT_STEP_RAD))
        imp_ramp = min(MAX_AUTO_RAMP_STEPS, max(2, j_ramp, c_ramp, r_ramp))
        imp_total = imp_ramp + STALL_SETTLE_STEPS
        return imp_ramp, imp_total, imp_total
    scale = 0.5 if gentle else 1.0
    c_step = scale * MAX_CART_STEP_M
    r_step = scale * MAX_ROT_STEP_RAD
    j_step = scale * MAX_JOINT_STEP_RAD
    min_r = MIN_AUTO_RAMP_STEPS + 1 if gentle else MIN_AUTO_RAMP_STEPS
    j_ramp = int(math.ceil(max_dq / j_step))
    c_ramp = int(math.ceil(cart_dist_m / c_step))
    r_ramp = int(math.ceil(rot_dist_rad / r_step))
    auto_ramp = min(MAX_AUTO_RAMP_STEPS, max(min_r, j_ramp, c_ramp, r_ramp))
    auto_total = auto_ramp + DEFAULT_GRIP_STEPS
    if steps is None:
        return auto_ramp, auto_total, auto_total
    req = max(1, int(steps))
    hold_n = min(AUTO_SETTLE_STEPS, req // 4)
    ramp_cap = auto_ramp * 2 if gentle else max(auto_ramp, min(req - hold_n, auto_ramp + DEFAULT_GRIP_STEPS))
    return min(max(1, req - hold_n), ramp_cap), req, max(req, auto_total)


@dataclass
class CADActReport:
    ok: bool
    steps: int
    final_err_mm: float
    jaw_gap_m: float = 0.0
    grasped: bool = False
    settled: bool = False
    contact_seated: bool = False
    rot_err_deg: float = 0.0
    reason: str = ""
    mode: str = "free"
    yielded: bool = False
    yield_mm: float = 0.0
    depressed_mm: float = 0.0
    portal_lift: bool = False
    yield_axis_dot: float = 0.0
    residual_err_mm: float = 0.0
    stiffness_class: str = "free"
    cmd_delta_mm: float = 0.0
    fk_delta_mm: float = 0.0
    peak_speed_mps: float = 0.0
    impact_speed_mps: float = 0.0
    held_transition: str = "none"
    planner_used: str = "linear"
    planner_latency_ms: float = 0.0
    prior_failure: bool = False
    alt_hint: list[dict[str, Any]] = field(default_factory=list)
    advisory: str = ""
    trace_ee: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64), repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "steps": int(self.steps),
            "final_err_mm": float(self.final_err_mm),
            "residual_err_mm": float(self.residual_err_mm),
            "jaw_gap_m": float(self.jaw_gap_m),
            "grasped": bool(self.grasped),
            "settled": self.settled,
            "contact_seated": bool(self.contact_seated),
            "rot_err_deg": float(self.rot_err_deg),
            "reason": str(self.reason),
            "mode": str(self.mode),
            "yielded": bool(self.yielded),
            "yield_mm": float(self.yield_mm),
            "depressed_mm": float(self.depressed_mm),
            "portal_lift": bool(self.portal_lift),
            "yield_axis_dot": float(self.yield_axis_dot),
            "stiffness_class": str(self.stiffness_class),
            "cmd_delta_mm": float(self.cmd_delta_mm),
            "fk_delta_mm": float(self.fk_delta_mm),
            "peak_speed_mps": float(self.peak_speed_mps),
            "impact_speed_mps": float(self.impact_speed_mps),
            "held_transition": str(self.held_transition),
            "planner_used": str(self.planner_used),
            "planner_latency_ms": float(self.planner_latency_ms),
            "prior_failure": bool(self.prior_failure),
            "alt_hint": list(self.alt_hint),
            "advisory": str(self.advisory),
        }


class CADActionEngine:
    """Orthogonal execution primitives with strict mode='free', full dry_run parity, and visual servo."""

    def __init__(self, robot: RobotSpec, perceive: CADPerception, runtime: Any = None):
        self.robot = robot
        self.perceive = perceive
        self.runtime = runtime
        self._q_home: np.ndarray | None = None
        self._q_cmd: dict[str, np.ndarray] = {}
        self._g_cmd: dict[str, float] = {"left": 1.0, "right": 1.0}
        self._held_tip_local: dict[str, np.ndarray] = getattr(perceive, "_held_tip_local", {})
        self._held_far_local: dict[str, np.ndarray] = getattr(perceive, "_held_far_local", {})
        self._expected_holding: dict[str, bool] = {"left": False, "right": False}
        self._nominal_hold_jaw_m: dict[str, float] = {}
        self.workspace_field = perceive.workspace_field
        self.commit_witness = CommitWitnessRing(robot)
        self.curobo = CuroboClient()
        self.ledger = FalsificationLedger()
        self._unresolved_fault: dict[str, Any] | None = None
        self._moves_ok: int = 0
        self._moves_total: int = 0
        self.last_report: CADActReport | None = None
        self._servo_seq = 0

    def bind_runtime(self, runtime: Any) -> None:
        self.runtime = runtime
        self.commit_witness.bind_session_dir(getattr(runtime, "session_dir", None))
        self.commit_witness.reset()
        self.workspace_field.reset()
        snap = self.runtime.latest_snapshot()
        ql0 = self._clamp_q(snap.arms["left"].joints)
        qr0 = self._clamp_q(snap.arms["right"].joints)
        self._q_home = np.concatenate([ql0, qr0])
        self._q_cmd = {"left": ql0.copy(), "right": qr0.copy()}
        self._g_cmd = {
            "left": float(snap.arms["left"].gripper),
            "right": float(snap.arms["right"].gripper),
        }
        self.ledger.clear()
        self._held_tip_local.clear()
        self._held_far_local.clear()
        self._expected_holding = {"left": False, "right": False}
        self._nominal_hold_jaw_m.clear()
        self._unresolved_fault = None
        self._moves_ok = 0
        self._moves_total = 0

    @staticmethod
    def _validate_mode(mode: str) -> str:
        m = str(mode or "free").strip().lower()
        if m not in ("free", "compliant"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'free' or 'compliant'")
        return m

    def _latched_q(self, arm: str, snap: Snapshot) -> np.ndarray:
        return self._q_cmd[arm].copy() if arm in self._q_cmd else self._clamp_q(snap.arms[arm].joints)

    def _latched_g(self, arm: str, snap: Snapshot) -> float:
        return float(self._g_cmd[arm]) if arm in self._g_cmd else float(snap.arms[arm].gripper)

    def _latch_end_q(self, arm: str, q_goal: np.ndarray, q_end: np.ndarray, stalled: bool = False) -> None:
        self._q_cmd[arm] = self._clamp_q(q_end) if stalled else self._clamp_q(q_goal)

    def _step_joint_cmd(self, q_meas: np.ndarray, q_des: np.ndarray) -> np.ndarray:
        """Compute single-step joint setpoint within STEP_JOINT_CLAMP_RAD and physical limits."""
        q_act = np.asarray(q_meas, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(q_act)):
            q_act = np.zeros(6, dtype=np.float64)
        q_tgt = self._clamp_q(q_des)
        in_limits = bool(
            np.all(q_act >= self.robot.q_min - STEP_JOINT_CLAMP_RAD)
            and np.all(q_act <= self.robot.q_max + STEP_JOINT_CLAMP_RAD)
        )
        if in_limits:
            return self._clamp_q(q_act + np.clip(q_tgt - q_act, -STEP_JOINT_CLAMP_RAD, STEP_JOINT_CLAMP_RAD))
        two_pi = 2.0 * math.pi
        q_near = q_act + np.remainder(q_tgt - q_act + math.pi, two_pi) - math.pi
        return q_act + np.clip(q_near - q_act, -STEP_JOINT_CLAMP_RAD, STEP_JOINT_CLAMP_RAD)

    def _frame_offset(self, frame: str, arm: str | None = None) -> np.ndarray:
        f = str(frame or "grasp").strip().lower()
        if f == "grasp":
            return self.robot.grasp_offset_xyz
        if f == "pad":
            return self.robot.pad_offset_xyz
        if f == "tip":
            return self.robot.tip_offset_xyz
        if f == "held":
            if arm is None or arm not in self._held_tip_local:
                raise ValueError(
                    f"frame='held' requires prior cad.calibrate_held_tip({arm!r}, ...) for active arm"
                )
            return np.asarray(self._held_tip_local[arm], dtype=np.float64).reshape(3)
        if f == "flange":
            return np.zeros(3, dtype=np.float64)
        raise ValueError(f"Unknown frame {frame!r}; expected 'grasp', 'pad', 'tip', 'held', or 'flange'")

    def _jaw_status(self, snap: Snapshot, arm: str) -> tuple[float, bool]:
        g_cmd = self._latched_g(arm, snap)
        g_now = float(snap.arms[arm].gripper)
        g_touch = float(getattr(self.robot, "g_touch", 0.0))
        squeezing = bool(g_cmd <= 0.5 * g_touch)
        jaw_m = float(self.robot.jaw_gap_m(g_now, squeezing=squeezing))
        if squeezing:
            grasped = bool(
                g_now < 1.0 - SETTLE_TOL_RAD
                and g_now > g_cmd + 3.0 * SETTLE_STILL_RAD
            )
        else:
            cmd_jaw_m = float(self.robot.jaw_gap_m(g_cmd, squeezing=False))
            grasped = bool(
                g_cmd < 0.5
                and g_now < 1.0 - SETTLE_TOL_RAD
                and jaw_m > cmd_jaw_m + POS_TOL_M
            )
        return jaw_m, grasped

    def _resolve_gap_grip(
        self,
        arm: str,
        grip: Any,
        gap_m: float | None,
        snap: Snapshot | None = None,
    ) -> Any:
        """Preserve latched squeeze force when gap_m does not exceed current held jaw width."""
        if gap_m is None:
            return grip
        g_f = float(gap_m)
        if snap is None and self.runtime is not None:
            snap = self.runtime.latest_snapshot()
        if snap is not None and arm in snap.arms:
            jm_cur, grasped_cur = self._jaw_status(snap, arm)
            g_latched = self._latched_g(arm, snap)
            g_touch = float(getattr(self.robot, "g_touch", 0.0))
            if grasped_cur and g_latched <= 0.5 * g_touch and g_f <= jm_cur + POS_TOL_M:
                return g_latched
        return self.robot.opening_for_gap(g_f)

    def _combined_jaw_status(self, snap: Snapshot, arms: list[str] | tuple[str, ...]) -> tuple[float, bool]:
        check = list(arms) if arms else ["left"]
        if len(check) == 1:
            return self._jaw_status(snap, check[0])
        statuses = [self._jaw_status(snap, a) for a in check]
        return min(s[0] for s in statuses), any(s[1] for s in statuses)

    def _should_use_linear(self, T_fl_start: np.ndarray, T_fl_des: np.ndarray, linear: bool | None) -> bool:
        if linear is not None:
            return bool(linear)
        cart_d = float(np.linalg.norm(T_fl_des[:3, 3] - T_fl_start[:3, 3]))
        rot_d = float(np.linalg.norm(Rotation.from_matrix(T_fl_des[:3, :3] @ T_fl_start[:3, :3].T).as_rotvec()))
        return bool(cart_d <= 2.0 * self.robot.grasp_reach and rot_d <= math.pi * 0.5)

    def _clamp_q(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=np.float64).reshape(6), self.robot.q_min, self.robot.q_max)

    def _resolve_target_flange_pose(
        self,
        arm: str,
        xyz_or_T: Any,
        q_seed: np.ndarray,
        yaw_rad: float = 0.0,
        pitch_rad: float = math.pi * 0.5,
        frame: str = "grasp",
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        offset_vec = self._frame_offset(frame, arm)
        q_seed_c = self._clamp_q(q_seed)
        arr = np.asarray(xyz_or_T, dtype=np.float64)
        is_point = arr.shape == (3,)
        T0 = (
            self.robot.top_down_pose(arm, arr, yaw_rad=yaw_rad, pitch_rad=pitch_rad)
            if is_point
            else arr.reshape(4, 4).copy()
        )
        p_tgt = T0[:3, 3].copy()
        R_pref = T0[:3, :3]
        min_tip_z = self.robot.table_z + 0.5 * POS_TOL_M
        # Protect distal fingertip only when caller targets on/above tabletop with non-tip/non-held frame
        frame_norm = str(frame or "grasp").strip().lower()
        target_above_table = bool(p_tgt[2] >= self.robot.table_z - POS_TOL_M)
        if target_above_table and frame_norm not in ("tip", "held"):
            p_tip_nom = p_tgt + R_pref @ (self.robot.tip_offset_xyz - offset_vec)
            if p_tip_nom[2] < min_tip_z:
                p_tgt[2] += min_tip_z - float(p_tip_nom[2])
                T0[:3, 3] = p_tgt
        q0, ok0, pe0, _ = self.robot.solve_ik(arm, T0, q_seed_c, offset_local=offset_vec)
        if ok0:
            T_fl0 = self.robot.fk(arm, q0).copy()
            T_fl0[:3, 3] = p_tgt - T_fl0[:3, :3] @ offset_vec
            return T_fl0, q0, True

        rot_cap = math.pi / 3.0 if is_point else math.pi / 6
        qc, okc, pec, rec = self.robot.solve_ik_position_priority(
            arm, p_tgt, R_pref, q_seed_c, offset_local=offset_vec, max_rot_rad=rot_cap
        )
        if okc and target_above_table and frame_norm not in ("tip", "held"):
            tip_z_c = float(self.robot.fk(arm, qc, offset_local=self.robot.tip_offset_xyz)[2, 3])
            if tip_z_c < min_tip_z:
                p_tgt[2] += min_tip_z - tip_z_c
                qc, okc, pec, rec = self.robot.solve_ik_position_priority(
                    arm, p_tgt, R_pref, q_seed_c, offset_local=offset_vec, max_rot_rad=rot_cap
                )
        T_fl_c = self.robot.fk(arm, qc).copy()
        T_fl_c[:3, 3] = p_tgt - T_fl_c[:3, :3] @ offset_vec
        if okc and pec <= POS_TOL_M and rec <= rot_cap:
            return T_fl_c, qc, True
        if is_point and pec < pe0:
            return T_fl_c, qc, False
        T_fl_f = np.eye(4, dtype=np.float64)
        T_fl_f[:3, :3] = R_pref
        T_fl_f[:3, 3] = p_tgt - R_pref @ offset_vec
        return T_fl_f, q0, False

    def _is_wild_unreachable(
        self, arm: str, q_goal: np.ndarray, T_target_frame: np.ndarray, offset_vec: np.ndarray, is_point: bool, ik_ok: bool
    ) -> tuple[bool, float, float]:
        T_fk = self.robot.fk(arm, q_goal, offset_local=offset_vec)
        frame_err_m = float(np.linalg.norm(T_fk[:3, 3] - T_target_frame[:3, 3]))
        rot_err_rad = float(np.linalg.norm(Rotation.from_matrix(T_target_frame[:3, :3] @ T_fk[:3, :3].T).as_rotvec()))
        rot_err_deg = math.degrees(rot_err_rad)
        tip_z = float(self.robot.fk(arm, q_goal, offset_local=self.robot.tip_offset_xyz)[2, 3])
        rot_limit = math.pi / 3.0 if is_point else math.pi / 6
        rot_wild = bool(rot_err_rad > rot_limit)
        wild = bool(
            not ik_ok
            and (frame_err_m > MAX_CART_STEP_M or rot_wild or tip_z < self.robot.table_z - MAX_CART_STEP_M)
        )
        return wild, frame_err_m, rot_err_deg

    def _grip_is_settled(
        self, snap_prev: Snapshot, snap_now: Snapshot, arm: str, g_cmd: float | None, idx: int
    ) -> bool:
        if g_cmd is None:
            return True
        g_prev = snap_prev.arms[arm].gripper
        g_now = snap_now.arms[arm].gripper
        if idx < 2 and abs(g_prev - g_cmd) > SETTLE_TOL_RAD:
            return False
        if abs(g_now - g_prev) > SETTLE_STILL_RAD:
            return False
        jaw_m, grasped = self._jaw_status(snap_now, arm)
        return bool(
            abs(g_now - g_cmd) <= SETTLE_TOL_RAD
            or grasped
            or (g_cmd >= 0.5 and jaw_m >= self.robot.jaw_max_m - 0.5 * POS_TOL_M)
        )

    def _step_grip_loop(
        self, snap: Snapshot, arm: str, val_f: float, n_steps: int
    ) -> tuple[Snapshot, int, bool]:
        self._g_cmd[arm] = float(val_f)
        q_l = self._latched_q("left", snap)
        q_r = self._latched_q("right", snap)
        g_l = float(val_f) if arm == "left" else self._latched_g("left", snap)
        g_r = float(val_f) if arm == "right" else self._latched_g("right", snap)
        g_start = float(snap.arms[arm].gripper)
        g_touch = float(getattr(self.robot, "g_touch", 0.0))
        closing = bool(val_f <= 0.5 * g_touch and abs(g_start - val_f) > 2.0 * SETTLE_TOL_RAD)
        opening = bool(val_f > g_start + 0.5 * g_touch)
        min_ticks = max(n_steps, DEFAULT_GRIP_STEPS) if closing else n_steps
        max_ticks = max(min_ticks, DEFAULT_GRIP_STEPS + 2 * STALL_SETTLE_STEPS)
        req_still = STALL_SETTLE_STEPS + 1 if closing else STALL_SETTLE_STEPS
        idx = 0
        still_ticks = 0
        for idx in range(1, max_ticks + 1):
            snap_prev = snap
            snap = self.runtime.act_and_step(q_l, g_l, q_r, g_r)
            g_prev = snap_prev.arms[arm].gripper
            g_now = snap.arms[arm].gripper
            jaw_still = abs(g_now - g_prev) <= SETTLE_STILL_RAD
            still_ticks = still_ticks + 1 if jaw_still else 0
            if self._grip_is_settled(snap_prev, snap, arm, val_f, idx):
                at_goal = bool(
                    abs(g_now - val_f) <= SETTLE_TOL_RAD
                    or (val_f >= 1.0 - SETTLE_TOL_RAD and g_now >= 1.0 - SETTLE_TOL_RAD)
                )
                ready_close = not closing or at_goal or idx >= MIN_AUTO_RAMP_STEPS + 1
                if at_goal or (still_ticks >= req_still and ready_close):
                    if opening and g_prev < val_f - SETTLE_TOL_RAD:
                        for _ in range(STALL_SETTLE_STEPS):
                            snap = self.runtime.act_and_step(q_l, g_l, q_r, g_r)
                            idx += 1
                    return snap, idx, True
            if idx >= min_ticks and still_ticks >= req_still:
                break
        return snap, idx, False

    def _linear_flange_traj(
        self,
        arm: str,
        q_cur: np.ndarray,
        T_fl_des: np.ndarray,
        n_waypoints: int,
        offset_vec: np.ndarray | None = None,
        uniform: bool = False,
    ) -> list[np.ndarray] | None:
        """Compute verified SE(3) straight-line task-frame joint trajectory."""
        if n_waypoints < 2:
            return None
        off = np.zeros(3, dtype=np.float64) if offset_vec is None else np.asarray(offset_vec, dtype=np.float64).reshape(3)
        T_fl_start = self.robot.fk(arm, q_cur)
        p_start = T_fl_start[:3, 3] + T_fl_start[:3, :3] @ off
        p_end = T_fl_des[:3, 3] + T_fl_des[:3, :3] @ off
        tip_z_start = float(self.robot.fk(arm, q_cur, offset_local=self.robot.tip_offset_xyz)[2, 3])
        tip_z_end = float((T_fl_des[:3, 3] + T_fl_des[:3, :3] @ self.robot.tip_offset_xyz)[2])
        tip_z_floor = min(tip_z_start, tip_z_end, self.robot.table_z) - POS_TOL_M
        key_rots = Rotation.concatenate([
            Rotation.from_matrix(T_fl_start[:3, :3]),
            Rotation.from_matrix(T_fl_des[:3, :3]),
        ])
        slerp = Slerp([0.0, 1.0], key_rots)
        q_prev = q_cur.copy()
        w_r = MAX_CART_STEP_M
        cand: list[np.ndarray] = []
        for idx in range(1, n_waypoints + 1):
            frac = min(1.0, max(0.0, idx / n_waypoints)) if uniform else _smoothstep(idx / n_waypoints)
            p_wp = (1.0 - frac) * p_start + frac * p_end
            R_wp = slerp([frac])[0].as_matrix()
            q_wp = q_prev.copy()
            for _ in range(WAYPOINT_IK_ITERS):
                T_cur, J = self.robot.fk_and_jacobian(arm, q_wp, off)
                ep = p_wp - T_cur[:3, 3]
                er = Rotation.from_matrix(R_wp @ T_cur[:3, :3].T).as_rotvec()
                if float(np.linalg.norm(ep)) <= 2.0 * POS_TOL_M and float(np.linalg.norm(er)) <= math.pi / 90.0:
                    break
                Jw = np.vstack([J[:3, :], w_r * J[3:, :]])
                ew = np.concatenate([ep, w_r * er])
                dq = np.linalg.solve(Jw.T @ Jw + 1e-6 * np.eye(6), Jw.T @ ew)
                sn = float(np.max(np.abs(dq)))
                if sn > STEP_JOINT_CLAMP_RAD:
                    dq *= STEP_JOINT_CLAMP_RAD / sn
                q_next = self._clamp_q(q_wp + dq)
                if float(np.max(np.abs(q_next - q_wp))) <= 1e-6:
                    q_wp = q_next
                    break
                q_wp = q_next
            for _ in range(4):
                T_cur, J = self.robot.fk_and_jacobian(arm, q_wp, off)
                ep = p_wp - T_cur[:3, 3]
                if float(np.linalg.norm(ep)) <= 2.0 * POS_TOL_M:
                    break
                Jp = J[:3, :]
                dq = Jp.T @ np.linalg.solve(Jp @ Jp.T + 1e-6 * np.eye(3), ep)
                q_wp = self._clamp_q(q_wp + dq)
            T_cur, _ = self.robot.fk_and_jacobian(arm, q_wp, off)
            pos_err = float(np.linalg.norm(p_wp - T_cur[:3, 3]))
            rot_err = float(np.linalg.norm(Rotation.from_matrix(R_wp @ T_cur[:3, :3].T).as_rotvec()))
            tip_z = float(self.robot.fk(arm, q_wp, offset_local=self.robot.tip_offset_xyz)[2, 3])
            if (
                pos_err > 3.0 * POS_TOL_M
                or rot_err > math.pi / 3.0
                or tip_z < tip_z_floor
                or float(np.max(np.abs(q_wp - q_prev))) > STEP_JOINT_CLAMP_RAD
            ):
                return None
            cand.append(q_wp)
            q_prev = q_wp
        return cand

    def _safe_joint_via_traj(
        self,
        arm: str,
        q_cur: np.ndarray,
        q_goal: np.ndarray,
        T_fl_start: np.ndarray,
        T_fl_des: np.ndarray,
        p_tgt: np.ndarray,
        ramp_n: int,
        offset_vec: np.ndarray,
    ) -> list[np.ndarray] | None:
        if ramp_n < 2:
            return None
        q_mid = 0.5 * (q_cur + q_goal)
        tip_z_start = float(self.robot.fk(arm, q_cur, offset_local=self.robot.tip_offset_xyz)[2, 3])
        tip_z_end = float(self.robot.fk(arm, q_goal, offset_local=self.robot.tip_offset_xyz)[2, 3])
        tip_z_floor = min(tip_z_start, tip_z_end, self.robot.table_z) - POS_TOL_M
        tip_z_mid = float(self.robot.fk(arm, q_mid, offset_local=self.robot.tip_offset_xyz)[2, 3])
        if tip_z_mid >= tip_z_floor:
            return None
        dip_m = tip_z_floor - tip_z_mid
        p_start = T_fl_start[:3, 3] + T_fl_start[:3, :3] @ offset_vec
        p_via = 0.5 * (p_start + p_tgt)
        p_via[2] = max(float(p_start[2]), float(p_tgt[2])) + dip_m + POS_TOL_M
        q_via, ok_via, _, _ = self.robot.solve_ik_position_priority(
            arm, p_via, T_fl_des[:3, :3], q_mid, offset_local=offset_vec, max_rot_rad=math.pi / 3.0
        )
        if not ok_via or float(self.robot.fk(arm, q_via, offset_local=self.robot.tip_offset_xyz)[2, 3]) < tip_z_floor:
            return None
        half = max(1, ramp_n // 2)
        rem = max(1, ramp_n - half)
        traj: list[np.ndarray] = []
        for idx in range(1, ramp_n + 1):
            if idx <= half:
                s = _smoothstep(idx / half)
                traj.append((1.0 - s) * q_cur + s * q_via)
            else:
                s = _smoothstep((idx - half) / rem)
                traj.append((1.0 - s) * q_via + s * q_goal)
        return traj

    def _portal_flange_traj(
        self,
        arm: str,
        q_cur: np.ndarray,
        q_goal: np.ndarray,
        T_fl_start: np.ndarray,
        T_fl_des: np.ndarray,
        offset_vec: np.ndarray,
    ) -> list[np.ndarray] | None:
        """Synthesize 3-segment Portal on link6 flange/wrist over H_t (zero gripper-finger collision checks)."""
        _ = offset_vec
        if not self.workspace_field.has_obstacles():
            return None
        p_start = T_fl_start[:3, 3].copy()
        p_tgt = T_fl_des[:3, 3].copy()
        held_drop, held_rad = self.workspace_field.get_held_extent(arm)
        needed, z_clear = self.workspace_field.needs_portal_lift(
            p_start, p_tgt, held_drop_m=held_drop, held_radius_m=held_rad
        )
        if not needed:
            return None

        R_start = T_fl_start[:3, :3]
        R_des = T_fl_des[:3, :3]
        p_up = np.array([p_start[0], p_start[1], max(float(p_start[2]), float(z_clear))], dtype=np.float64)
        p_acr = np.array([p_tgt[0], p_tgt[1], max(float(p_tgt[2]), float(z_clear))], dtype=np.float64)

        T_up = np.eye(4, dtype=np.float64)
        T_up[:3, :3] = R_start
        T_up[:3, 3] = p_up
        q_up, ok_up, pe_up, _ = self.robot.solve_ik(arm, T_up, q_cur, offset_local=None)
        if not ok_up:
            q_up, ok_up, pe_up, _ = self.robot.solve_ik_position_priority(
                arm, p_up, R_start, q_cur, offset_local=None, max_rot_rad=math.pi / 4.0
            )
        if not ok_up and pe_up > 4.0 * POS_TOL_M:
            return None

        T_acr = np.eye(4, dtype=np.float64)
        T_acr[:3, :3] = R_des
        T_acr[:3, 3] = p_acr
        q_acr, ok_acr, pe_acr, _ = self.robot.solve_ik(arm, T_acr, q_up, offset_local=None)
        if not ok_acr:
            q_acr, ok_acr, pe_acr, _ = self.robot.solve_ik_position_priority(
                arm, p_acr, R_des, q_up, offset_local=None, max_rot_rad=math.pi / 4.0
            )
        if not ok_acr and pe_acr > 4.0 * POS_TOL_M:
            return None

        T_fl_up = self.robot.fk(arm, q_up).copy()
        T_fl_up[:3, 3] = p_up
        T_fl_acr = self.robot.fk(arm, q_acr).copy()
        T_fl_acr[:3, 3] = p_acr

        traj: list[np.ndarray] = []
        q_seg_start = q_cur.copy()
        dz1 = float(p_up[2] - p_start[2])
        if dz1 > POS_TOL_M:
            dq1 = float(np.max(np.abs(q_up - q_seg_start)))
            n1 = max(MIN_AUTO_RAMP_STEPS, int(math.ceil(max(dz1 / MAX_CART_STEP_M, dq1 / MAX_JOINT_STEP_RAD))))
            leg1 = self._linear_flange_traj(arm, q_seg_start, T_fl_up, n1, offset_vec=None)
            if leg1 is None:
                leg1 = [(1.0 - _smoothstep(k / n1)) * q_seg_start + _smoothstep(k / n1) * q_up for k in range(1, n1 + 1)]
            traj.extend(leg1)
            q_seg_start = traj[-1].copy()

        dxy2 = float(np.hypot(p_acr[0] - p_up[0], p_acr[1] - p_up[1]))
        dq2 = float(np.max(np.abs(q_acr - q_seg_start)))
        if dxy2 > POS_TOL_M or dq2 > SETTLE_TOL_RAD:
            n2 = max(MIN_AUTO_RAMP_STEPS, int(math.ceil(max(dxy2 / MAX_CART_STEP_M, dq2 / MAX_JOINT_STEP_RAD))))
            leg2 = self._linear_flange_traj(arm, q_seg_start, T_fl_acr, n2, offset_vec=None)
            if leg2 is None:
                leg2 = [(1.0 - _smoothstep(k / n2)) * q_seg_start + _smoothstep(k / n2) * q_acr for k in range(1, n2 + 1)]
            traj.extend(leg2)
            q_seg_start = traj[-1].copy()

        dz3 = float(p_acr[2] - p_tgt[2])
        dq3 = float(np.max(np.abs(q_goal - q_seg_start)))
        if dz3 > POS_TOL_M or dq3 > SETTLE_TOL_RAD:
            n3 = max(MIN_AUTO_RAMP_STEPS, int(math.ceil(max(abs(dz3) / MAX_CART_STEP_M, dq3 / MAX_JOINT_STEP_RAD))))
            leg3 = self._linear_flange_traj(arm, q_seg_start, T_fl_des, n3, offset_vec=None)
            if leg3 is None:
                leg3 = [(1.0 - _smoothstep(k / n3)) * q_seg_start + _smoothstep(k / n3) * q_goal for k in range(1, n3 + 1)]
            traj.extend(leg3)

        return traj if traj else None

    def _subdivide_joint_traj(self, q_start: np.ndarray, wps: list[np.ndarray]) -> list[np.ndarray]:
        """Ensure joint waypoints obey STEP_JOINT_CLAMP_RAD step-to-step."""
        out: list[np.ndarray] = []
        q_prev = self._clamp_q(q_start)
        for q_raw in wps:
            q_wp = self._clamp_q(q_raw)
            dq = float(np.max(np.abs(q_wp - q_prev)))
            n_sub = max(1, int(math.ceil(dq / STEP_JOINT_CLAMP_RAD)))
            for k in range(1, n_sub + 1):
                frac = float(k) / float(n_sub)
                out.append(self._clamp_q((1.0 - frac) * q_prev + frac * q_wp))
            q_prev = q_wp
        return out

    def _resample_curobo_traj(self, q_start: np.ndarray, wps: list[Any], ramp_n: int) -> list[np.ndarray]:
        """Uniformly resample dense cuRobo waypoints along joint path length while respecting STEP_JOINT_CLAMP_RAD."""
        q0 = self._clamp_q(q_start)
        raw_wps = [self._clamp_q(w) for w in wps]
        if not raw_wps:
            return []
        poly = [q0] + raw_wps
        cum_s: list[float] = [0.0]
        for k in range(1, len(poly)):
            seg_d = float(np.max(np.abs(poly[k] - poly[k - 1])))
            cum_s.append(cum_s[-1] + seg_d)
        path_q_max = cum_s[-1]
        if path_q_max <= 1e-9:
            return [raw_wps[-1]]
        step_bound = int(math.ceil(path_q_max / (CUROBO_RESAMPLE_CLAMP_FRAC * STEP_JOINT_CLAMP_RAD)))
        target_n = min(len(raw_wps), max(max(1, int(ramp_n)), step_bound))
        if target_n >= len(raw_wps):
            return self._subdivide_joint_traj(q0, raw_wps)
        sampled: list[np.ndarray] = []
        seg_idx = 1
        for i in range(1, target_n + 1):
            s_i = path_q_max * (float(i) / float(target_n))
            while seg_idx < len(cum_s) - 1 and cum_s[seg_idx] < s_i:
                seg_idx += 1
            s0 = cum_s[seg_idx - 1]
            s1 = cum_s[seg_idx]
            span = s1 - s0
            alpha = min(1.0, max(0.0, (s_i - s0) / span)) if span > 1e-12 else 1.0
            sampled.append(self._clamp_q((1.0 - alpha) * poly[seg_idx - 1] + alpha * poly[seg_idx]))
        sampled[-1] = raw_wps[-1].copy()
        return self._subdivide_joint_traj(q0, sampled)

    def _plan_with_curobo(
        self,
        arm: str,
        snap: Snapshot,
        q_cur: np.ndarray,
        T_fl_start: np.ndarray,
        T_fl_des: np.ndarray,
        p_start_ref: np.ndarray,
        p_tgt_ref: np.ndarray,
        q_hold_other: np.ndarray,
        g_other: float,
        *,
        ramp_n: int = MIN_AUTO_RAMP_STEPS,
    ) -> tuple[list[np.ndarray] | None, float]:
        """Query :18395 cuRobo when ABLATION_1214_PLANNER=curobo and server is healthy, else return (None, 0.0)."""
        if resolve_planner_mode() != "curobo" or not self.curobo.available():
            return None, 0.0
        other_arm = "right" if arm == "left" else "left"
        cuboids = self.workspace_field.to_curobo_cuboids(exclude_xy_cylinders=[p_start_ref, p_tgt_ref])
        cuboids.extend(opposite_arm_cuboids(self.robot, other_arm, q_hold_other, g_other))
        cone_r = self.workspace_field.terminal_cone_radius_m
        carve_cyls = [
            {"xy": [float(p_start_ref[0]), float(p_start_ref[1])], "r": cone_r, "z_min": float(self.robot.table_z) + POS_TOL_M},
            {"xy": [float(p_tgt_ref[0]), float(p_tgt_ref[1])], "r": cone_r, "z_min": float(self.robot.table_z) + POS_TOL_M},
        ]
        _, grasped = self._jaw_status(snap, arm)
        held_drop, held_rad = self.workspace_field.get_held_extent(arm)
        is_holding = bool(grasped or held_drop > 0.0 or held_rad > 0.0)
        if is_holding:
            spheres = self.curobo.cloud_to_attachment(
                arm, None, T_fl_start, held_extent=self.workspace_field.held_extent.get(arm), robot=self.robot
            )
            res = self.curobo.plan_with_grasped_object(
                arm,
                self.robot.base_poses[arm],
                q_cur,
                T_fl_des,
                cuboids=cuboids,
                attached_spheres=spheres,
                carve_cylinders=carve_cyls,
            )
        else:
            res = self.curobo.plan_to_pose(
                arm,
                self.robot.base_poses[arm],
                q_cur,
                T_fl_des,
                cuboids=cuboids,
                carve_cylinders=carve_cyls,
            )
        lat_ms = float(res.get("latency_ms", 0.0))
        raw_traj = res.get("trajectory_q")
        if not res.get("ok") or not raw_traj:
            return None, lat_ms
        for wp in raw_traj:
            w_arr = np.asarray(wp, dtype=np.float64).reshape(6)
            if np.any(w_arr < self.robot.q_min - SETTLE_TOL_RAD) or np.any(w_arr > self.robot.q_max + SETTLE_TOL_RAD):
                return None, lat_ms
        tr_res = self._resample_curobo_traj(q_cur, raw_traj, ramp_n)
        if not tr_res:
            return None, lat_ms
        T_end = self.robot.fk(arm, tr_res[-1])
        pos_err_m = float(np.linalg.norm(T_end[:3, 3] - T_fl_des[:3, 3]))
        rot_err_rad = float(np.linalg.norm(Rotation.from_matrix(T_end[:3, :3] @ T_fl_des[:3, :3].T).as_rotvec()))
        if pos_err_m > CART_STALL_TOL_M or rot_err_rad > 2.0 * SERVO_ROT_TOL_RAD:
            return None, lat_ms
        return tr_res, lat_ms

    def _plan_arm_traj(
        self,
        arm: str,
        snap: Snapshot,
        q_cur: np.ndarray,
        q_goal: np.ndarray,
        T_start: np.ndarray,
        T_fl_des: np.ndarray,
        p_tgt: np.ndarray,
        ramp_n: int,
        offset_vec: np.ndarray,
        q_hold_other: np.ndarray,
        g_cmd_map: dict[str, float | None],
        *,
        linear: bool | None,
        handoff: bool,
        local_only: bool,
        allow_avoidance: bool = True,
        allow_joint_via: bool = True,
        uniform: bool = False,
    ) -> tuple[list[np.ndarray] | None, np.ndarray, str, float, bool, bool]:
        """Unobstructed Cartesian SE(3) straight-line first; invoke cuRobo/Portal only if blocked or non-linear."""
        other_a = "right" if arm == "left" else "left"
        g_other = (
            float(g_cmd_map[other_a])
            if g_cmd_map.get(other_a) is not None
            else self._latched_g(other_a, snap)
        )
        q_out = q_goal.copy()
        held_drop, held_rad = (
            self.workspace_field.get_held_extent(arm) if self.workspace_field is not None else (0.0, 0.0)
        )
        eff_avoid = bool(allow_avoidance and (not uniform))
        needs_lift = False
        if eff_avoid and linear is None and self.workspace_field is not None and self.workspace_field.has_obstacles():
            needs_lift, _ = self.workspace_field.needs_portal_lift(
                T_start[:3, 3], T_fl_des[:3, 3], held_drop_m=held_drop, held_radius_m=held_rad
            )

        use_lin = self._should_use_linear(T_start, T_fl_des, linear)
        if use_lin and (not needs_lift or linear is True):
            n_lin = ramp_n if uniform else max(2, ramp_n)
            tr_lin = self._linear_flange_traj(arm, q_cur, T_fl_des, n_lin, offset_vec=offset_vec, uniform=uniform)
            if tr_lin is not None:
                if linear is not None or not eff_avoid:
                    return tr_lin, tr_lin[-1].copy(), "linear", 0.0, False, False
                pre_lin = check_motion_precommit(
                    self.robot,
                    [arm],
                    {arm: q_cur, other_a: q_hold_other},
                    {arm: tr_lin},
                    {arm: tr_lin[-1], other_a: q_hold_other},
                    g_cmd_map,
                    snap,
                    handoff=handoff,
                    T_fl_des_map={arm: T_fl_des},
                    offset_map={arm: offset_vec},
                    local_only_map={arm: local_only},
                    workspace_field=self.workspace_field,
                )
                if pre_lin.ok:
                    return tr_lin, pre_lin.q_goal_map[arm], "linear", 0.0, False, False

        latency_ms = 0.0
        if eff_avoid and linear is None:
            tr_curobo, lat_c = self._plan_with_curobo(
                arm,
                snap,
                q_cur,
                T_start,
                T_fl_des,
                T_start[:3, 3],
                T_fl_des[:3, 3],
                q_hold_other,
                g_other,
                ramp_n=ramp_n,
            )
            latency_ms += lat_c
            if tr_curobo is not None:
                return tr_curobo, tr_curobo[-1].copy(), "curobo", latency_ms, False, True
            tr_portal = self._portal_flange_traj(arm, q_cur, q_out, T_start, T_fl_des, offset_vec)
            if tr_portal is not None:
                return tr_portal, tr_portal[-1].copy(), "portal", latency_ms, True, False

        if allow_joint_via:
            tr_jv = self._safe_joint_via_traj(arm, q_cur, q_out, T_start, T_fl_des, p_tgt, ramp_n, offset_vec)
            return tr_jv, q_out, "joint_via", latency_ms, False, False
        return None, q_out, "", latency_ms, False, False

    def _run_compliant_overdrive(
        self,
        arm: str,
        snap: Snapshot,
        p_loc: np.ndarray,
        u_axis: np.ndarray,
        R_des: np.ndarray,
        q_ref_contact: np.ndarray,
        contact_onset_p: np.ndarray | None,
        g_l: float,
        g_r: float,
        q_hold_other: np.ndarray,
        *,
        max_overdrive_m: float,
        target_depress_m: float = 0.0,
    ) -> tuple[Snapshot, int, str, float, float, bool]:
        """Single-pass kinematic compliant advance after stationary onset settling (zero heuristic retries)."""
        steps_used = 0
        q_hold = self._clamp_q(q_ref_contact)
        for _ in range(STALL_SETTLE_STEPS):
            q_step = self._step_joint_cmd(snap.arms[arm].joints, q_hold)
            ql = q_step if arm == "left" else q_hold_other
            qr = q_step if arm == "right" else q_hold_other
            snap = self.runtime.act_and_step(ql, g_l, qr, g_r)
            steps_used += 1

        p_settled = self.robot.fk(arm, snap.arms[arm].joints, offset_local=p_loc)[:3, 3]
        if contact_onset_p is not None:
            p_cand_on = np.asarray(contact_onset_p, dtype=np.float64).reshape(3)
            p_onset = p_cand_on if float(np.dot(p_settled - p_cand_on, u_axis)) > POS_TOL_M else p_settled
        else:
            p_onset = p_settled

        req_m = max(POS_TOL_M, float(target_depress_m if target_depress_m > 0.0 else max_overdrive_m))
        max_cmd_m = min(float(self.robot.jaw_max_m), req_m + MAX_CART_STEP_M)
        n_max = max(2, int(math.ceil(max_cmd_m / POS_TOL_M)) + STALL_SETTLE_STEPS)
        q_cmd_prev = snap.arms[arm].joints.copy()
        p_prev_k = p_settled.copy()
        p_peak = p_settled.copy()
        yield_m = max(0.0, float(np.dot(p_settled - p_onset, u_axis)))
        still_ticks = 0

        for k in range(1, n_max + 1):
            cmd_m = float(k) * POS_TOL_M
            if cmd_m > max_cmd_m + POS_TOL_M:
                break
            p_des = p_onset + cmd_m * u_axis
            T_des = np.eye(4, dtype=np.float64)
            T_des[:3, :3] = R_des
            T_des[:3, 3] = p_des
            q_cmd, _, pe_k, _ = self.robot._run_ik_seed(
                arm, T_des, q_cmd_prev, p_loc, WAYPOINT_IK_ITERS, 0.5 * POS_TOL_M, SERVO_ROT_TOL_RAD
            )
            if pe_k > CART_STALL_TOL_M:
                break
            q_meas_prev = snap.arms[arm].joints.copy()
            q_step = self._step_joint_cmd(q_meas_prev, q_cmd)
            ql = q_step if arm == "left" else q_hold_other
            qr = q_step if arm == "right" else q_hold_other
            snap = self.runtime.act_and_step(ql, g_l, qr, g_r)
            steps_used += 1
            q_cmd_prev = q_cmd.copy()

            p_after = self.robot.fk(arm, snap.arms[arm].joints, offset_local=p_loc)[:3, 3]
            axial_step_k = float(np.dot(p_after - p_prev_k, u_axis))
            p_prev_k = p_after.copy()
            y_k = float(np.dot(p_after - p_onset, u_axis))
            if y_k > yield_m:
                yield_m = y_k
                p_peak = p_after.copy()
            q_err = float(np.max(np.abs(q_cmd - snap.arms[arm].joints)))
            q_still = bool(
                float(np.max(np.abs(snap.arms[arm].joints - q_meas_prev))) <= SETTLE_STILL_RAD
                and abs(axial_step_k) <= 0.5 * POS_TOL_M
            )
            if target_depress_m > 0.0 and yield_m >= target_depress_m:
                break
            rigid_preload_done = bool(cmd_m >= MAX_CART_STEP_M and yield_m <= POS_TOL_M)
            bottomed_after_yield = bool(yield_m > 2.0 * POS_TOL_M and cmd_m >= yield_m + 2.0 * POS_TOL_M)
            if q_still and (
                rigid_preload_done
                or bottomed_after_yield
                or q_err >= 0.5 * STEP_JOINT_CLAMP_RAD
                or cmd_m >= max_cmd_m
            ):
                still_ticks += 1
                if still_ticks >= STALL_SETTLE_STEPS:
                    break
            else:
                still_ticks = 0

        p_ref_disp = p_peak if yield_m > POS_TOL_M else self.robot.fk(arm, snap.arms[arm].joints, offset_local=p_loc)[:3, 3]
        disp_vec = p_ref_disp - p_onset
        disp_norm = float(np.linalg.norm(disp_vec))
        yield_axis_dot = float(np.dot(disp_vec, u_axis) / disp_norm) if disp_norm > 1e-6 else 0.0
        yield_mm = float(yield_m * M_TO_MM)
        is_compliant = bool(yield_axis_dot > 0.0 and yield_m > POS_TOL_M)
        if is_compliant:
            self.commit_witness.record(snap, arm, "press_peak", offset_local=p_loc, extra={"yield_mm": yield_mm})
        self._latch_end_q(arm, snap.arms[arm].joints, snap.arms[arm].joints, stalled=not is_compliant)
        return snap, steps_used, ("compliant" if is_compliant else "rigid"), yield_mm, yield_axis_dot, is_compliant

    @staticmethod
    def _impact_speed_from_trace(
        step_speeds: list[float], ramp_n: int, contact_or_impulse: bool
    ) -> tuple[float, float]:
        """Extract (peak_speed_mps, impact_speed_mps), stripping trailing zero-motion settle ticks."""
        peak_v = round(max(step_speeds, default=0.0), 3)
        if not step_speeds:
            return peak_v, 0.0
        if contact_or_impulse:
            still_v_thr = 0.5 * POS_TOL_M / DT_CONTROL_S
            nz = list(step_speeds)
            while len(nz) > 1 and nz[-1] <= still_v_thr:
                nz.pop()
            win = nz[-2:] if len(nz) >= 2 else nz[-1:]
            return peak_v, round(max(win), 3)
        return peak_v, round(step_speeds[min(ramp_n, len(step_speeds)) - 1], 3)

    def _planned_frame_speeds_mps(
        self,
        arm: str,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        tr: list[np.ndarray] | None,
        ramp_n: int,
        offset_vec: np.ndarray,
        impulse: bool,
    ) -> tuple[float, float]:
        """Compute planned peak and final-tick task-frame speeds (m/s) along a command ramp."""
        rn = max(1, int(ramp_n))
        p_prev = self.robot.fk(arm, q_start, offset_local=offset_vec)[:3, 3]
        q_prev = q_start.copy()
        max_v = 0.0
        last_v = 0.0
        for k in range(1, rn + 1):
            s_k = min(1.0, k / rn) if impulse else _smoothstep(k / rn)
            q_ref = tr[k - 1] if (tr is not None and k - 1 < len(tr)) else (1.0 - s_k) * q_start + s_k * q_goal
            q_cmd = self._step_joint_cmd(q_prev, q_ref)
            p_k = self.robot.fk(arm, q_cmd, offset_local=offset_vec)[:3, 3]
            v_k = float(np.linalg.norm(p_k - p_prev)) / DT_CONTROL_S
            max_v = max(max_v, v_k)
            last_v = v_k
            p_prev = p_k
            q_prev = q_cmd
        return round(max_v, 3), round(last_v, 3)

    def _record_fault(self, arm: str, T_fl_des: np.ndarray, reason: str, step: int) -> str:
        self.ledger.record_failure(arm, T_fl_des, reason, step)
        rep_cnt = self.ledger.count_matches(arm, T_fl_des)
        self._unresolved_fault = {"arm": arm, "reason": reason, "step": int(step)}
        return format_abstract_ban_error(reason, repeated_count=rep_cnt)

    def _execute_arms(
        self,
        targets: dict[str, tuple[Any, float]],
        grips: dict[str, Any],
        steps: int | None,
        capture_views: bool,
        pitch_rad: float,
        frame: str,
        linear: bool | None,
        view_cams: tuple[str, ...],
        view_tag: str,
        dry_run: bool = False,
        gentle: bool = False,
        mode: str = "free",
        handoff: bool = False,
        contact: bool = False,
        impulse: bool = False,
    ) -> CADActReport:
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        mode_norm = self._validate_mode(mode)
        snap = self.runtime.latest_snapshot()
        q_cur_map = {a: self._clamp_q(snap.arms[a].joints) for a in ARMS}
        T_start_map = {a: self.robot.fk(a, q_cur_map[a]) for a in ARMS}
        offset_map: dict[str, np.ndarray] = {}
        q_goal_map: dict[str, np.ndarray] = {}
        T_fl_des_map: dict[str, np.ndarray] = {}
        p_tgt_map: dict[str, np.ndarray] = {}
        ik_ok = True
        active_arms: list[str] = []
        any_wild = False
        max_wild_err_m = 0.0
        max_rot_err_deg = 0.0

        for arm in ARMS:
            tgt, yaw_val = targets.get(arm, (None, 0.0))
            if tgt is None:
                q_goal_map[arm] = q_cur_map[arm].copy()
                continue
            off_a = self._frame_offset(frame, arm)
            offset_map[arm] = off_a
            arr_t = np.asarray(tgt, dtype=np.float64)
            is_pt = arr_t.shape == (3,)
            T0_target = (
                self.robot.top_down_pose(arm, arr_t, yaw_rad=yaw_val, pitch_rad=pitch_rad)
                if is_pt
                else arr_t.reshape(4, 4)
            )
            p_tgt = T0_target[:3, 3].copy()
            T_fl_des, q_goal, ok_a = self._resolve_target_flange_pose(
                arm, tgt, q_cur_map[arm], yaw_rad=yaw_val, pitch_rad=pitch_rad, frame=frame
            )
            q_goal_map[arm] = q_goal
            T_fl_des_map[arm] = T_fl_des
            p_tgt_map[arm] = (T_fl_des[:3, 3] + T_fl_des[:3, :3] @ off_a) if ok_a else p_tgt
            ik_ok = ik_ok and bool(ok_a)
            active_arms.append(arm)
            wild_a, err_a, rot_deg_a = self._is_wild_unreachable(arm, q_goal, T0_target, off_a, is_pt, ok_a)
            max_rot_err_deg = max(max_rot_err_deg, rot_deg_a)
            if wild_a:
                any_wild = True
                max_wild_err_m = max(max_wild_err_m, err_a)

        # Read-only ledger check (safe for both dry_run=True and live)
        prior_fail = False
        alt_hints: list[dict[str, Any]] = []
        for a in active_arms:
            if a in T_fl_des_map:
                pf, hints = self.ledger.check(self.robot, a, T_fl_des_map[a], q_cur_map[a], offset_vec=offset_map[a])
                if pf:
                    prior_fail = True
                    alt_hints.extend(hints)

        p_init_map = {a: self.robot.fk(a, q_cur_map[a], offset_local=offset_map[a])[:3, 3] for a in active_arms}
        held_before_map = {a: self._jaw_status(snap, a)[1] for a in active_arms}
        cmd_delta_mm = max(
            (float(np.linalg.norm(p_tgt_map[a] - p_init_map[a])) * M_TO_MM for a in active_arms),
            default=0.0,
        )

        # Compute requested grip commands WITHOUT mutating self._g_cmd yet (dry_run purity!)
        g_cmd_map: dict[str, float | None] = {}
        for a in ARMS:
            gv = grips.get(a)
            g_cmd_map[a] = float(_coerce_grip_val(gv)) if gv is not None else None

        slip_arms = [
            a
            for a in active_arms
            if self._expected_holding.get(a, False)
            and (not held_before_map[a])
            and (not handoff)
            and (g_cmd_map[a] is None or float(g_cmd_map[a]) < 0.5)
        ]
        if slip_arms:
            if not dry_run:
                self._moves_total += 1
            jaw_m0, grasped0 = self._combined_jaw_status(snap, active_arms)
            adv_sl = ""
            if not dry_run:
                for a in slip_arms:
                    adv_sl = self._record_fault(
                        a, T_fl_des_map[a], "empty_jaw_after_slip_regrasp_required", int(snap.step or 0)
                    )
                if capture_views:
                    self.runtime.queue_current_views(view_cams, tag=f"{view_tag}_empty_jaw_after_slip")
            else:
                rep_cnt = max((self.ledger.count_matches(a, T_fl_des_map[a]) for a in slip_arms), default=0)
                adv_sl = format_abstract_ban_error("empty_jaw_after_slip_regrasp_required", repeated_count=rep_cnt)
            rep_sl = CADActReport(
                ok=False,
                steps=0,
                final_err_mm=cmd_delta_mm,
                residual_err_mm=cmd_delta_mm,
                jaw_gap_m=jaw_m0,
                grasped=grasped0,
                settled=False,
                rot_err_deg=max_rot_err_deg,
                reason="empty_jaw_after_slip_regrasp_required",
                mode=mode_norm,
                cmd_delta_mm=cmd_delta_mm,
                fk_delta_mm=0.0,
                held_transition="slipped",
                prior_failure=prior_fail,
                alt_hint=alt_hints,
                advisory=adv_sl,
            )
            if not dry_run:
                self.last_report = rep_sl
            return rep_sl

        if any_wild or not ik_ok:
            if not dry_run:
                self._moves_total += 1
            jaw_m, grasped = self._combined_jaw_status(snap, active_arms)
            err_mm_bad = max_wild_err_m * M_TO_MM if any_wild else max(
                (
                    float(np.linalg.norm(self.robot.fk(a, q_goal_map[a], offset_local=offset_map[a])[:3, 3] - p_tgt_map[a])) * M_TO_MM
                    for a in active_arms
                ),
                default=0.0,
            )
            adv = ""
            if not dry_run:
                for a in active_arms:
                    adv = self._record_fault(a, T_fl_des_map[a], "ik_unreachable", int(snap.step or 0))
                if capture_views:
                    self.runtime.queue_current_views(view_cams, tag=f"{view_tag}_unreachable")
            else:
                rep_cnt = max((self.ledger.count_matches(a, T_fl_des_map[a]) for a in active_arms), default=0)
                adv = format_abstract_ban_error("ik_unreachable", repeated_count=rep_cnt)
            rep = CADActReport(
                ok=False,
                steps=0,
                final_err_mm=err_mm_bad,
                residual_err_mm=err_mm_bad,
                jaw_gap_m=jaw_m,
                grasped=grasped,
                settled=False,
                rot_err_deg=max_rot_err_deg,
                reason="ik_unreachable",
                mode=mode_norm,
                cmd_delta_mm=cmd_delta_mm,
                fk_delta_mm=0.0,
                held_transition="holding" if any(held_before_map.values()) else "none",
                prior_failure=prior_fail,
                alt_hint=alt_hints,
                advisory=adv,
            )
            if not dry_run:
                self.last_report = rep
            return rep

        g_l = g_cmd_map["left"] if g_cmd_map["left"] is not None else self._latched_g("left", snap)
        g_r = g_cmd_map["right"] if g_cmd_map["right"] is not None else self._latched_g("right", snap)
        q_hold_map = {a: self._latched_q(a, snap) for a in ARMS}

        max_dq = max((float(np.max(np.abs(q_goal_map[a] - q_cur_map[a]))) for a in active_arms), default=0.0)
        cart_dist_m = max(
            (float(np.linalg.norm(T_fl_des_map[a][:3, 3] - T_start_map[a][:3, 3])) for a in active_arms),
            default=0.0,
        )
        rot_dist_rad = max(
            (
                float(np.linalg.norm(Rotation.from_matrix(T_fl_des_map[a][:3, :3] @ T_start_map[a][:3, :3].T).as_rotvec()))
                for a in active_arms
            ),
            default=0.0,
        )
        holding = bool((not impulse) and (gentle or any(self._jaw_status(snap, a)[1] for a in active_arms)))
        ramp_n, total_n, max_n = _plan_step_schedule(
            max_dq, cart_dist_m, rot_dist_rad, steps, gentle=holding, impulse=impulse
        )
        try:
            self.workspace_field.update(snap, self.robot.cameras_for(snap), self.perceive.loma)
        except Exception:
            pass
        traj_map: dict[str, list[np.ndarray] | None] = {}
        local_only_map: dict[str, bool] = {}
        portal_used = False
        curobo_used = False
        planner_used = ""
        planner_latency_ms = 0.0
        for a in active_arms:
            cd_a = float(np.linalg.norm(T_fl_des_map[a][:3, 3] - T_start_map[a][:3, 3]))
            local_only_map[a] = bool(cd_a <= 2.0 * MAX_CART_STEP_M)
            other_a = "right" if a == "left" else "left"
            tr, q_goal_a, p_name, lat_a, p_used, c_used = self._plan_arm_traj(
                a,
                snap,
                q_cur_map[a],
                q_goal_map[a],
                T_start_map[a],
                T_fl_des_map[a],
                p_tgt_map[a],
                ramp_n,
                offset_map[a],
                q_hold_map[other_a],
                g_cmd_map,
                linear=linear,
                handoff=handoff,
                local_only=local_only_map[a],
                uniform=impulse,
            )
            planner_latency_ms += lat_a
            q_goal_map[a] = q_goal_a
            if p_used:
                portal_used = True
            if c_used:
                curobo_used = True
            if p_name and not planner_used:
                planner_used = p_name
            traj_map[a] = tr

        if portal_used or curobo_used:
            max_tr = max((len(traj_map[a]) for a in active_arms if traj_map.get(a)), default=ramp_n)
            if max_tr > ramp_n:
                ramp_n = max_tr
                total_n = max(total_n, ramp_n + AUTO_SETTLE_STEPS)
                max_n = max(max_n, total_n)
            for a in active_arms:
                tr_a = traj_map.get(a)
                if tr_a is not None and len(tr_a) < ramp_n:
                    tr_a.extend([q_goal_map[a].copy() for _ in range(ramp_n - len(tr_a))])

        # Full pre-commit parity check (table floor, workspace field H_t, homotopy jump, 15-axis URDF OBB SAT)
        pre = check_motion_precommit(
            self.robot,
            active_arms,
            q_cur_map,
            traj_map,
            q_goal_map,
            g_cmd_map,
            snap,
            handoff=handoff,
            T_fl_des_map=T_fl_des_map,
            offset_map=offset_map,
            local_only_map=local_only_map,
            workspace_field=self.workspace_field,
        )
        q_goal_map.update(pre.q_goal_map)
        if not pre.ok:
            if not dry_run:
                self._moves_total += 1
            jaw_m0, grasped0 = self._combined_jaw_status(snap, active_arms)
            err_mm_pre = float(cart_dist_m * M_TO_MM)
            adv = ""
            if not dry_run:
                for a in active_arms:
                    adv = self._record_fault(a, T_fl_des_map[a], pre.reason, int(snap.step or 0))
                if capture_views:
                    self.runtime.queue_current_views(view_cams, tag=f"{view_tag}_{pre.reason}")
            else:
                rep_cnt = max((self.ledger.count_matches(a, T_fl_des_map[a]) for a in active_arms), default=0)
                adv = format_abstract_ban_error(pre.reason, repeated_count=rep_cnt)
            rep = CADActReport(
                ok=False,
                steps=0,
                final_err_mm=err_mm_pre,
                residual_err_mm=err_mm_pre,
                jaw_gap_m=jaw_m0,
                grasped=grasped0,
                settled=False,
                rot_err_deg=max_rot_err_deg,
                reason=pre.reason,
                mode=mode_norm,
                portal_lift=portal_used,
                cmd_delta_mm=cmd_delta_mm,
                fk_delta_mm=0.0,
                held_transition="holding" if any(held_before_map.values()) else "none",
                planner_used=planner_used,
                planner_latency_ms=planner_latency_ms,
                prior_failure=prior_fail,
                alt_hint=alt_hints,
                advisory=adv,
            )
            if not dry_run:
                self.last_report = rep
            return rep

        if dry_run:
            jaw_m0, grasped0 = self._combined_jaw_status(snap, active_arms)
            dry_err_mm = max(
                (
                    float(np.linalg.norm(self.robot.fk(a, q_goal_map[a], offset_local=offset_map[a])[:3, 3] - p_tgt_map[a])) * M_TO_MM
                    for a in active_arms
                ),
                default=0.0,
            )
            dry_peak_v = 0.0
            dry_imp_v = 0.0
            for a in active_arms:
                pv_a, iv_a = self._planned_frame_speeds_mps(
                    a, q_cur_map[a], q_goal_map[a], traj_map.get(a), ramp_n, offset_map[a], impulse
                )
                dry_peak_v = max(dry_peak_v, pv_a)
                dry_imp_v = max(dry_imp_v, iv_a)
            dry_adv = format_abstract_ban_error("", low_clearance_mm=pre.low_clearance_mm)
            if contact and (not impulse):
                imp_hint = (
                    "Smoothstep brakes to low impact_speed_mps at endpoint (quasi-static seating); "
                    "pass impulse=True if dynamic percussive impact is intended."
                )
                dry_adv = f"{dry_adv} {imp_hint}".strip() if dry_adv else imp_hint
            return CADActReport(
                ok=True,
                steps=0,
                final_err_mm=dry_err_mm,
                residual_err_mm=dry_err_mm,
                jaw_gap_m=jaw_m0,
                grasped=grasped0,
                settled=False,
                rot_err_deg=max_rot_err_deg,
                reason="",
                mode=mode_norm,
                portal_lift=portal_used,
                cmd_delta_mm=cmd_delta_mm,
                fk_delta_mm=0.0,
                peak_speed_mps=dry_peak_v,
                impact_speed_mps=dry_imp_v,
                held_transition="holding" if any(held_before_map.values()) else "none",
                planner_used=planner_used,
                planner_latency_ms=planner_latency_ms,
                prior_failure=prior_fail,
                alt_hint=alt_hints,
                advisory=dry_adv,
            )

        # Live execution begins: archive pre-release witness if fingers are opening, and commit grip setpoints
        for a in ARMS:
            g_req_a = g_cmd_map[a]
            if g_req_a is not None:
                if g_req_a >= 0.5 and float(snap.arms[a].gripper) < 1.0 - SETTLE_TOL_RAD:
                    self.commit_witness.record(
                        snap, a, "pre_release", offset_local=offset_map.get(a, self.robot.grasp_offset_xyz)
                    )
                self._g_cmd[a] = float(g_req_a)

        ee_pts: list[np.ndarray] = []
        step_speeds: list[float] = []
        executed = 0
        settled = False
        still_ticks = 0
        g_eff_map = {
            a: (float(g_cmd_map[a]) if g_cmd_map[a] is not None else self._latched_g(a, snap))
            for a in active_arms
        }
        jaw_ref_map = {
            a: max(self._jaw_status(snap, a)[0], self._nominal_hold_jaw_m.get(a, 0.0))
            for a in active_arms
        }
        wedge_ticks: dict[str, int] = {a: 0 for a in active_arms}
        slip_ticks: dict[str, int] = {a: 0 for a in active_arms}
        wedge_arm: str | None = None
        contact_jaw_stop = False
        hold_lost_arm: str | None = None
        push_axis_map: dict[str, np.ndarray] = {}
        p_tick_prev_map: dict[str, np.ndarray] = {}
        for a in active_arms:
            p0_a = self.robot.fk(a, q_cur_map[a], offset_local=offset_map[a])[:3, 3]
            p_tick_prev_map[a] = p0_a.copy()
            d_a = p_tgt_map[a] - p0_a
            dn = float(np.linalg.norm(d_a))
            push_axis_map[a] = (d_a / dn) if dn > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)

        impulse_impact = False
        for idx in range(1, max_n + 1):
            snap_prev = snap
            q_prev_map = {a: snap.arms[a].joints.copy() for a in ARMS}
            for a in active_arms:
                p_tick_prev_map[a] = self.robot.fk(a, q_prev_map[a], offset_local=offset_map[a])[:3, 3]
            cmd: dict[str, np.ndarray] = {}
            q_ref_map: dict[str, np.ndarray] = {}
            s_frac = (min(1.0, idx / ramp_n) if impulse else _smoothstep(idx / ramp_n)) if idx <= ramp_n else 1.0
            for a in ARMS:
                if a not in active_arms:
                    cmd[a] = q_hold_map[a]
                    continue
                if idx <= ramp_n:
                    tr = traj_map.get(a)
                    q_ref = tr[idx - 1] if tr is not None else (1.0 - s_frac) * q_cur_map[a] + s_frac * q_goal_map[a]
                else:
                    q_ref = q_goal_map[a]
                q_ref_map[a] = q_ref
                cmd[a] = self._step_joint_cmd(q_prev_map[a], q_ref)
            snap = self.runtime.act_and_step(cmd["left"], g_l, cmd["right"], g_r)
            executed += 1
            if active_arms:
                ee_pts.append(self.robot.fk(active_arms[0], snap.arms[active_arms[0]].joints)[:3, 3])
                tick_v = max(
                    (
                        float(
                            np.linalg.norm(
                                self.robot.fk(a, snap.arms[a].joints, offset_local=offset_map[a])[:3, 3]
                                - p_tick_prev_map[a]
                            )
                        )
                        / DT_CONTROL_S
                        for a in active_arms
                    ),
                    default=0.0,
                )
                step_speeds.append(tick_v)
                for a in active_arms:
                    if held_before_map[a] and g_eff_map[a] <= 0.5 * self.robot.g_touch:
                        jm_now, gr_now = self._jaw_status(snap, a)
                        if jm_now > jaw_ref_map[a] + 2.0 * POS_TOL_M:
                            wedge_ticks[a] += 1
                            if wedge_ticks[a] >= STALL_SETTLE_STEPS:
                                if contact:
                                    contact_jaw_stop = True
                                else:
                                    wedge_arm = a
                                break
                        else:
                            wedge_ticks[a] = 0
                        if (not gr_now) and jm_now <= self.robot.jaw_min_m + POS_TOL_M:
                            slip_ticks[a] += 1
                            if slip_ticks[a] >= STALL_SETTLE_STEPS + 1:
                                hold_lost_arm = a
                                break
                        else:
                            slip_ticks[a] = 0
                if wedge_arm is not None or hold_lost_arm is not None or contact_jaw_stop:
                    break

                arm_still = all(float(np.max(np.abs(snap.arms[a].joints - q_prev_map[a]))) <= SETTLE_STILL_RAD for a in active_arms)
                if impulse and idx >= 2:
                    for a in active_arms:
                        p_ref_a = self.robot.fk(a, q_ref_map[a], offset_local=offset_map[a])[:3, 3]
                        p_now_a = self.robot.fk(a, snap.arms[a].joints, offset_local=offset_map[a])[:3, 3]
                        ax_lag_a = float(np.dot(p_ref_a - p_now_a, push_axis_map[a]))
                        ax_step_a = float(np.dot(p_now_a - p_tick_prev_map[a], push_axis_map[a]))
                        if ax_lag_a > 2.0 * POS_TOL_M and (arm_still or ax_step_a <= POS_TOL_M):
                            impulse_impact = True
                            break
                    if impulse_impact:
                        break
                q_converged = all(float(np.max(np.abs(q_goal_map[a] - snap.arms[a].joints))) <= SETTLE_TOL_RAD for a in active_arms)
                grips_ok = all(self._grip_is_settled(snap_prev, snap, a, g_cmd_map[a], idx) for a in ARMS)
                if idx >= ramp_n and q_converged and grips_ok and (not holding or arm_still or idx >= total_n):
                    settled = True
                    break
                if idx > ramp_n and arm_still and grips_ok:
                    still_ticks += 1
                    if still_ticks >= STALL_SETTLE_STEPS or idx >= total_n:
                        settled = False
                        break
                elif idx >= total_n and arm_still and grips_ok:
                    settled = False
                    break
                else:
                    still_ticks = 0
            elif idx >= total_n:
                settled = True
                break

        if wedge_arm is not None:
            for a in active_arms:
                self._latch_end_q(a, q_goal_map[a], snap.arms[a].joints, stalled=True)
            if capture_views:
                self.runtime.queue_current_views(view_cams, tag=f"{view_tag}_wedged")
            err_mm_wd = max(
                (
                    float(np.linalg.norm(self.robot.fk(a, snap.arms[a].joints, offset_local=offset_map[a])[:3, 3] - p_tgt_map[a])) * M_TO_MM
                    for a in active_arms
                ),
                default=0.0,
            )
            fk_delta_wd = max(
                (
                    float(np.linalg.norm(self.robot.fk(a, snap.arms[a].joints, offset_local=offset_map[a])[:3, 3] - p_init_map[a])) * M_TO_MM
                    for a in active_arms
                ),
                default=0.0,
            )
            jaw_m_wd, grasped_wd = self._combined_jaw_status(snap, active_arms)
            adv_wd = self._record_fault(
                wedge_arm, T_fl_des_map[wedge_arm], "held_object_wedged_jaw_widened", int(snap.step or 0)
            )
            self._moves_total += 1
            rep_wd = CADActReport(
                ok=False,
                steps=executed,
                final_err_mm=err_mm_wd,
                residual_err_mm=err_mm_wd,
                jaw_gap_m=jaw_m_wd,
                grasped=grasped_wd,
                settled=False,
                rot_err_deg=max_rot_err_deg,
                reason="held_object_wedged_jaw_widened",
                mode=mode_norm,
                portal_lift=portal_used,
                cmd_delta_mm=cmd_delta_mm,
                fk_delta_mm=fk_delta_wd,
                held_transition="holding" if grasped_wd else "released",
                planner_used=planner_used,
                planner_latency_ms=planner_latency_ms,
                prior_failure=prior_fail,
                alt_hint=alt_hints,
                advisory=adv_wd,
                trace_ee=np.stack(ee_pts, axis=0) if ee_pts else np.zeros((0, 3), dtype=np.float64),
            )
            self.last_report = rep_wd
            return rep_wd

        if hold_lost_arm is not None:
            for a in active_arms:
                self._latch_end_q(a, q_goal_map[a], snap.arms[a].joints, stalled=True)
                if held_before_map[a] and not self._jaw_status(snap, a)[1]:
                    self.workspace_field.clear_held_extent(a)
                    self._held_tip_local.pop(a, None)
                    self._held_far_local.pop(a, None)
                    self._nominal_hold_jaw_m.pop(a, None)
            self._expected_holding[hold_lost_arm] = True
            if capture_views:
                self.runtime.queue_current_views(view_cams, tag=f"{view_tag}_hold_lost")
            err_mm_hl = max(
                (
                    float(np.linalg.norm(self.robot.fk(a, snap.arms[a].joints, offset_local=offset_map[a])[:3, 3] - p_tgt_map[a])) * M_TO_MM
                    for a in active_arms
                ),
                default=0.0,
            )
            fk_delta_hl = max(
                (
                    float(np.linalg.norm(self.robot.fk(a, snap.arms[a].joints, offset_local=offset_map[a])[:3, 3] - p_init_map[a])) * M_TO_MM
                    for a in active_arms
                ),
                default=0.0,
            )
            jaw_m_hl, grasped_hl = self._combined_jaw_status(snap, active_arms)
            adv_hl = self._record_fault(hold_lost_arm, T_fl_des_map[hold_lost_arm], "hold_lost", int(snap.step or 0))
            self._moves_total += 1
            rep_hl = CADActReport(
                ok=False,
                steps=executed,
                final_err_mm=err_mm_hl,
                residual_err_mm=err_mm_hl,
                jaw_gap_m=jaw_m_hl,
                grasped=grasped_hl,
                settled=False,
                rot_err_deg=max_rot_err_deg,
                reason="hold_lost",
                mode=mode_norm,
                portal_lift=portal_used,
                cmd_delta_mm=cmd_delta_mm,
                fk_delta_mm=fk_delta_hl,
                held_transition="slipped",
                planner_used=planner_used,
                planner_latency_ms=planner_latency_ms,
                prior_failure=prior_fail,
                alt_hint=alt_hints,
                advisory=adv_hl,
                trace_ee=np.stack(ee_pts, axis=0) if ee_pts else np.zeros((0, 3), dtype=np.float64),
            )
            self.last_report = rep_hl
            return rep_hl

        axial_step_pre_m = max(
            (
                abs(float(np.dot(
                    self.robot.fk(a, snap.arms[a].joints, offset_local=offset_map[a])[:3, 3] - p_tick_prev_map[a],
                    push_axis_map[a],
                )))
                for a in active_arms
            ),
            default=0.0,
        )
        cart_stopped_pre = bool(still_ticks >= 1 or (executed >= 2 and axial_step_pre_m <= POS_TOL_M))
        stalled_move = bool(not settled and still_ticks >= STALL_SETTLE_STEPS)
        stiffness_class = "free"
        yield_mm = 0.0
        yield_axis_dot = 0.0
        yielded = False
        comp_ok_override: bool | None = None

        # Compliant overdrive is STRICTLY forbidden in mode="free"
        if (
            (not settled)
            and (not contact_jaw_stop)
            and (not impulse_impact)
            and (stalled_move or cart_stopped_pre)
            and len(active_arms) == 1
            and mode_norm == "compliant"
        ):
            a0 = active_arms[0]
            p_now_a = self.robot.fk(a0, snap.arms[a0].joints, offset_local=offset_map[a0])[:3, 3]
            res_m = float(np.linalg.norm(p_now_a - p_tgt_map[a0]))
            if res_m > POS_TOL_M:
                other = "right" if a0 == "left" else "left"
                snap, st_c, sc, y_c, dot_c, c_ok = self._run_compliant_overdrive(
                    a0,
                    snap,
                    offset_map[a0],
                    push_axis_map[a0],
                    T_fl_des_map[a0][:3, :3],
                    q_goal_map[a0],
                    p_now_a,
                    g_l,
                    g_r,
                    q_hold_map[other],
                    max_overdrive_m=res_m,
                )
                executed += st_c
                stiffness_class = sc
                yield_mm = y_c
                yield_axis_dot = dot_c
                yielded = bool(c_ok)
                comp_ok_override = c_ok
                if c_ok:
                    settled = True
        else:
            for a in active_arms:
                self._latch_end_q(a, q_goal_map[a], snap.arms[a].joints, stalled=stalled_move)

        if stalled_move and comp_ok_override is None:
            for a in active_arms:
                self._latch_end_q(a, q_goal_map[a], snap.arms[a].joints, stalled=True)

        err_mm = max(
            (
                float(np.linalg.norm(self.robot.fk(a, snap.arms[a].joints, offset_local=offset_map[a])[:3, 3] - p_tgt_map[a])) * M_TO_MM
                for a in active_arms
            ),
            default=0.0,
        )
        moved_m = max(
            (
                float(np.linalg.norm(self.robot.fk(a, snap.arms[a].joints, offset_local=offset_map[a])[:3, 3] - p_init_map[a]))
                for a in active_arms
            ),
            default=0.0,
        )
        jaw_m, grasped = self._combined_jaw_status(snap, active_arms)
        dropped_arms = [
            a
            for a in active_arms
            if held_before_map[a] and g_eff_map[a] <= 0.5 * self.robot.g_touch and (not self._jaw_status(snap, a)[1])
        ]
        for a in ARMS:
            if g_cmd_map[a] is not None and g_cmd_map[a] >= 0.5:
                self._expected_holding[a] = False
                self._held_tip_local.pop(a, None)
                self._held_far_local.pop(a, None)
                self.workspace_field.clear_held_extent(a)
                self._nominal_hold_jaw_m.pop(a, None)
        for a in active_arms:
            jm_a, gr_a = self._jaw_status(snap, a)
            if gr_a:
                p_gr_a = self.robot.fk(a, snap.arms[a].joints, offset_local=self.robot.grasp_offset_xyz)[:3, 3]
                self.workspace_field.capture_held_extent(a, p_gr_a, jaw_gap_m=jm_a)
                self._expected_holding[a] = True
                if g_cmd_map[a] is not None and float(g_cmd_map[a]) < 0.5:
                    self._nominal_hold_jaw_m[a] = max(float(jm_a), self._nominal_hold_jaw_m.get(a, 0.0))
                else:
                    self._nominal_hold_jaw_m.setdefault(a, float(jm_a))
            elif a in dropped_arms:
                self.workspace_field.clear_held_extent(a)
                self._held_tip_local.pop(a, None)
                self._held_far_local.pop(a, None)
                self._expected_holding[a] = True
                self._nominal_hold_jaw_m.pop(a, None)

        if capture_views:
            self.runtime.queue_current_views(view_cams, tag=view_tag)

        contact_seated_flag = bool(contact and comp_ok_override is True)
        axial_step_last_m = max(
            (
                abs(float(np.dot(
                    self.robot.fk(a, snap.arms[a].joints, offset_local=offset_map[a])[:3, 3] - p_tick_prev_map[a],
                    push_axis_map[a],
                )))
                for a in active_arms
            ),
            default=0.0,
        )
        cart_stopped = bool(still_ticks >= 1 or (executed >= 2 and axial_step_last_m <= POS_TOL_M))
        if dropped_arms:
            ok_final = False
            reason = "hold_lost"
        elif (
            (contact or impulse)
            and (not settled)
            and (cart_stopped or impulse_impact or contact_jaw_stop)
            and comp_ok_override is None
            and moved_m >= POS_TOL_M
        ):
            for a in active_arms:
                self._latch_end_q(a, snap.arms[a].joints, snap.arms[a].joints, stalled=True)
            contact_lim_mm = 0.5 * float(self.robot.jaw_max_m) * M_TO_MM
            ok_final = bool(err_mm <= contact_lim_mm)
            contact_seated_flag = ok_final
            settled = bool(ok_final)
            reason = "contact_seated" if ok_final else "blocked_far_before_contact_target"
        elif mode_norm == "free":
            ok_final = bool(
                ik_ok and ((settled and err_mm <= 2.0 * CART_STALL_TOL_M * M_TO_MM) or err_mm <= CART_STALL_TOL_M * M_TO_MM)
            )
            reason = "" if ok_final else "stalled_before_target"
        elif comp_ok_override is not None:
            ok_final = bool(comp_ok_override)
            reason = "" if ok_final else ("rigid_contact_stop" if stiffness_class == "rigid" else "stalled_before_target")
        else:
            ok_final = bool(
                ik_ok and ((settled and err_mm <= 2.0 * CART_STALL_TOL_M * M_TO_MM) or err_mm <= CART_STALL_TOL_M * M_TO_MM)
            )
            reason = "" if ok_final else "stalled_before_target"

        adv = ""
        if not ok_final:
            for a in active_arms:
                adv = self._record_fault(a, T_fl_des_map[a], reason, int(snap.step or 0))
        else:
            self._unresolved_fault = None
            adv = format_abstract_ban_error("", low_clearance_mm=pre.low_clearance_mm)
            if contact and (not contact_seated_flag):
                nc_msg = (
                    "Nominal target reached without physical resistance (contact_seated=False); "
                    "advance further along seating axis or verify surface contact before opening gripper."
                )
                adv = f"{adv} {nc_msg}".strip() if adv else nc_msg

        fk_delta_mm = max(
            (
                float(np.linalg.norm(self.robot.fk(a, snap.arms[a].joints, offset_local=offset_map[a])[:3, 3] - p_init_map[a])) * M_TO_MM
                for a in active_arms
            ),
            default=0.0,
        )
        held_after_map = {a: self._jaw_status(snap, a)[1] for a in active_arms}
        if dropped_arms:
            held_transition = "slipped"
        elif any((not held_before_map[a]) and held_after_map[a] for a in active_arms):
            held_transition = "acquired"
        elif any(held_before_map[a] and (not held_after_map[a]) for a in active_arms):
            held_transition = "released"
        elif any(held_after_map[a] for a in active_arms):
            held_transition = "holding"
        else:
            held_transition = "none"

        self._moves_total += 1
        if ok_final:
            self._moves_ok += 1

        peak_v_live, imp_v_live = self._impact_speed_from_trace(
            step_speeds, ramp_n, bool(contact_seated_flag or impulse)
        )

        rep = CADActReport(
            ok=ok_final,
            steps=executed,
            final_err_mm=err_mm,
            residual_err_mm=err_mm,
            jaw_gap_m=jaw_m,
            grasped=grasped,
            settled=settled,
            contact_seated=contact_seated_flag,
            rot_err_deg=max_rot_err_deg,
            reason=reason,
            mode=mode_norm,
            yielded=yielded,
            yield_mm=yield_mm,
            depressed_mm=yield_mm,
            portal_lift=portal_used,
            yield_axis_dot=yield_axis_dot,
            stiffness_class=stiffness_class,
            cmd_delta_mm=cmd_delta_mm,
            fk_delta_mm=fk_delta_mm,
            peak_speed_mps=peak_v_live,
            impact_speed_mps=imp_v_live,
            held_transition=held_transition,
            planner_used=planner_used,
            planner_latency_ms=planner_latency_ms,
            prior_failure=prior_fail,
            alt_hint=alt_hints,
            advisory=adv,
            trace_ee=np.stack(ee_pts, axis=0) if ee_pts else np.zeros((0, 3), dtype=np.float64),
        )
        self.last_report = rep
        return rep

    def move_to(
        self,
        arm: str,
        xyz_or_T: Any,
        grip: Any = None,
        steps: int | None = None,
        capture_views: bool = True,
        yaw_rad: float = 0.0,
        pitch_rad: float = math.pi * 0.5,
        frame: str = "grasp",
        linear: bool | None = None,
        dry_run: bool = False,
        gentle: bool = False,
        gap_m: float | None = None,
        mode: str = "free",
        handoff: bool = False,
        contact: bool = False,
        impulse: bool = False,
    ) -> CADActReport:
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        g_req = self._resolve_gap_grip(arm, grip, gap_m)
        return self._execute_arms(
            targets={arm: (xyz_or_T, yaw_rad)},
            grips={arm: g_req},
            steps=steps,
            capture_views=capture_views,
            pitch_rad=pitch_rad,
            frame=frame,
            linear=linear,
            view_cams=("head", f"{arm}_wrist"),
            view_tag=f"cad_move_{arm}",
            dry_run=dry_run,
            gentle=gentle,
            mode=mode,
            handoff=handoff,
            contact=contact,
            impulse=impulse,
        )

    def move_both(
        self,
        left: Any = None,
        right: Any = None,
        left_grip: Any = None,
        right_grip: Any = None,
        steps: int | None = None,
        capture_views: bool = True,
        left_yaw_rad: float = 0.0,
        right_yaw_rad: float = 0.0,
        pitch_rad: float = math.pi * 0.5,
        frame: str = "grasp",
        linear: bool | None = None,
        dry_run: bool = False,
        gentle: bool = False,
        left_gap_m: float | None = None,
        right_gap_m: float | None = None,
        mode: str = "free",
        handoff: bool = False,
        contact: bool = False,
        impulse: bool = False,
    ) -> CADActReport:
        snap_cur = (
            self.runtime.latest_snapshot()
            if (self.runtime is not None and (left_gap_m is not None or right_gap_m is not None))
            else None
        )
        lg_req = self._resolve_gap_grip("left", left_grip, left_gap_m, snap=snap_cur)
        rg_req = self._resolve_gap_grip("right", right_grip, right_gap_m, snap=snap_cur)
        return self._execute_arms(
            targets={"left": (left, left_yaw_rad), "right": (right, right_yaw_rad)},
            grips={"left": lg_req, "right": rg_req},
            steps=steps,
            capture_views=capture_views,
            pitch_rad=pitch_rad,
            frame=frame,
            linear=linear,
            view_cams=("head", "left_wrist", "right_wrist"),
            view_tag="cad_move_both",
            dry_run=dry_run,
            gentle=gentle,
            mode=mode,
            handoff=handoff,
            contact=contact,
            impulse=impulse,
        )

    def move_point(
        self,
        arm: str,
        point_xyz: Any,
        target_xyz: Any = None,
        axis: Any = None,
        angle_rad: float = 0.0,
        target_R: Any = None,
        grip: Any = None,
        gap_m: float | None = None,
        steps: int | None = None,
        capture_views: bool = True,
        dry_run: bool = False,
        gentle: bool = True,
        mode: str = "free",
        linear: bool | None = None,
        contact: bool = False,
        impulse: bool = False,
    ) -> CADActReport:
        """Translate or RCM-pivot any flange-fixed 3D world point `point_xyz` to `target_xyz` along SE(3)."""
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        mode_norm = self._validate_mode(mode)
        snap = self.runtime.latest_snapshot()
        q_cur = self._clamp_q(snap.arms[arm].joints)
        T_fl0 = self.robot.fk(arm, q_cur)
        p_pt0 = np.asarray(point_xyz, dtype=np.float64).reshape(3)
        p_loc = T_fl0[:3, :3].T @ (p_pt0 - T_fl0[:3, 3])
        p_tgt = p_pt0.copy() if target_xyz is None else np.asarray(target_xyz, dtype=np.float64).reshape(3)
        if target_R is not None:
            R_des = np.asarray(target_R, dtype=np.float64).reshape(3, 3)
        elif axis is not None and abs(float(angle_rad)) > 1e-9:
            ax = np.asarray(axis, dtype=np.float64).reshape(3)
            ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
            R_des = Rotation.from_rotvec(ax * float(angle_rad)).as_matrix() @ T_fl0[:3, :3]
        else:
            R_des = T_fl0[:3, :3].copy()

        T_pt_des = np.eye(4, dtype=np.float64)
        T_pt_des[:3, :3] = R_des
        T_pt_des[:3, 3] = p_tgt
        q_goal, ik_ok, pe, re = self.robot.solve_ik(arm, T_pt_des, q_cur, offset_local=p_loc)
        if not ik_ok:
            qc, okc, pec, rec = self.robot.solve_ik_position_priority(
                arm, p_tgt, R_des, q_cur, offset_local=p_loc, max_rot_rad=math.pi / 6
            )
            if okc or pec < pe:
                q_goal, ik_ok, pe, re = qc, okc, pec, rec
        rot_err_deg = math.degrees(float(re))
        reachable = bool(
            ik_ok
            and pe <= 2.0 * POS_TOL_M
            and float(re) <= math.pi / 6
        )
        T_fl_des = self.robot.fk(arm, q_goal).copy()
        T_fl_des[:3, 3] = p_tgt - T_fl_des[:3, :3] @ p_loc

        prior_fail, alt_hints = self.ledger.check(self.robot, arm, T_fl_des, q_cur, offset_vec=p_loc)
        jaw_m0, grasped0 = self._jaw_status(snap, arm)
        g_req = self._resolve_gap_grip(arm, grip, gap_m, snap=snap)
        g_cmd_val: float | None = float(_coerce_grip_val(g_req)) if g_req is not None else None
        cart_dist_m = float(np.linalg.norm(p_tgt - p_pt0))
        cmd_delta_mm = float(cart_dist_m * M_TO_MM)

        if self._expected_holding.get(arm, False) and (not grasped0) and (g_cmd_val is None or g_cmd_val < 0.5):
            if not dry_run:
                self._moves_total += 1
                adv_sl = self._record_fault(
                    arm, T_fl_des, "empty_jaw_after_slip_regrasp_required", int(snap.step or 0)
                )
                if capture_views:
                    self.runtime.queue_current_views(("head", f"{arm}_wrist"), tag=f"cad_move_point_{arm}_empty_jaw_after_slip")
            else:
                adv_sl = format_abstract_ban_error(
                    "empty_jaw_after_slip_regrasp_required", repeated_count=self.ledger.count_matches(arm, T_fl_des)
                )
            rep_sl = CADActReport(
                ok=False,
                steps=0,
                final_err_mm=cmd_delta_mm,
                residual_err_mm=cmd_delta_mm,
                jaw_gap_m=jaw_m0,
                grasped=grasped0,
                settled=False,
                rot_err_deg=rot_err_deg,
                reason="empty_jaw_after_slip_regrasp_required",
                mode=mode_norm,
                cmd_delta_mm=cmd_delta_mm,
                fk_delta_mm=0.0,
                held_transition="slipped",
                prior_failure=prior_fail,
                alt_hint=alt_hints,
                advisory=adv_sl,
            )
            if not dry_run:
                self.last_report = rep_sl
            return rep_sl

        if not reachable:
            err_bad = float(pe) * M_TO_MM
            if not dry_run:
                self._moves_total += 1
                adv = self._record_fault(arm, T_fl_des, "ik_unreachable", int(snap.step or 0))
                if capture_views:
                    self.runtime.queue_current_views(("head", f"{arm}_wrist"), tag=f"cad_move_point_{arm}_unreachable")
            else:
                adv = format_abstract_ban_error("ik_unreachable", repeated_count=self.ledger.count_matches(arm, T_fl_des))
            rep = CADActReport(
                ok=False,
                steps=0,
                final_err_mm=err_bad,
                residual_err_mm=err_bad,
                jaw_gap_m=jaw_m0,
                grasped=grasped0,
                settled=False,
                rot_err_deg=rot_err_deg,
                reason="ik_unreachable",
                mode=mode_norm,
                cmd_delta_mm=cmd_delta_mm,
                fk_delta_mm=0.0,
                held_transition="holding" if grasped0 else "none",
                prior_failure=prior_fail,
                alt_hint=alt_hints,
                advisory=adv,
            )
            if not dry_run:
                self.last_report = rep
            return rep

        g_l = (g_cmd_val if g_cmd_val is not None else self._latched_g("left", snap)) if arm == "left" else self._latched_g("left", snap)
        g_r = (g_cmd_val if g_cmd_val is not None else self._latched_g("right", snap)) if arm == "right" else self._latched_g("right", snap)
        other_arm = "right" if arm == "left" else "left"
        q_hold_other = self._latched_q(other_arm, snap)

        max_dq = float(np.max(np.abs(q_goal - q_cur)))
        rot_dist_rad = float(np.linalg.norm(Rotation.from_matrix(T_fl_des[:3, :3] @ T_fl0[:3, :3].T).as_rotvec()))
        holding = bool((not impulse) and (gentle or grasped0))
        ramp_n, total_n, max_n = _plan_step_schedule(
            max_dq, cart_dist_m, rot_dist_rad, steps, gentle=holding, impulse=impulse
        )
        try:
            self.workspace_field.update(snap, self.robot.cameras_for(snap), self.perceive.loma)
        except Exception:
            pass
        is_pivot = bool(abs(float(angle_rad)) > 1e-9 or target_R is not None)
        held_before = bool(grasped0)
        cmd_delta_mm = float(cart_dist_m * M_TO_MM)
        g_cmd_map_mp = {arm: g_cmd_val, other_arm: None}
        tr, q_goal, planner_used, planner_latency_ms, portal_used, curobo_used = self._plan_arm_traj(
            arm,
            snap,
            q_cur,
            q_goal,
            T_fl0,
            T_fl_des,
            p_tgt,
            ramp_n,
            p_loc,
            q_hold_other,
            g_cmd_map_mp,
            linear=linear,
            handoff=False,
            local_only=bool(cart_dist_m <= 2.0 * MAX_CART_STEP_M),
            allow_avoidance=not is_pivot,
            allow_joint_via=False,
            uniform=impulse,
        )
        if (portal_used or curobo_used) and tr is not None:
            if len(tr) > ramp_n:
                ramp_n = len(tr)
                total_n = max(total_n, ramp_n + AUTO_SETTLE_STEPS)
                max_n = max(max_n, total_n)
            elif len(tr) < ramp_n:
                tr.extend([q_goal.copy() for _ in range(ramp_n - len(tr))])
        if tr is None and is_pivot and rot_dist_rad > SETTLE_TOL_RAD:
            if not dry_run:
                self._moves_total += 1
            err_blk = float(pe) * M_TO_MM
            if not dry_run:
                adv = self._record_fault(arm, T_fl_des, "rcm_path_blocked", int(snap.step or 0))
                if capture_views:
                    self.runtime.queue_current_views(("head", f"{arm}_wrist"), tag=f"cad_move_point_{arm}_blocked")
            else:
                adv = format_abstract_ban_error("rcm_path_blocked", repeated_count=self.ledger.count_matches(arm, T_fl_des))
            rep = CADActReport(
                ok=False,
                steps=0,
                final_err_mm=err_blk,
                residual_err_mm=err_blk,
                jaw_gap_m=jaw_m0,
                grasped=grasped0,
                settled=False,
                rot_err_deg=rot_err_deg,
                reason="rcm_path_blocked",
                mode=mode_norm,
                cmd_delta_mm=cmd_delta_mm,
                fk_delta_mm=0.0,
                held_transition="holding" if held_before else "none",
                planner_used=planner_used,
                planner_latency_ms=planner_latency_ms,
                prior_failure=prior_fail,
                alt_hint=alt_hints,
                advisory=adv,
            )
            if not dry_run:
                self.last_report = rep
            return rep
        if tr is not None:
            q_goal = tr[-1].copy()
        else:
            tr = self._safe_joint_via_traj(arm, q_cur, q_goal, T_fl0, T_fl_des, p_tgt, ramp_n, p_loc)
            if not planner_used:
                planner_used = "joint_via"

        q_start_map = {arm: q_cur, other_arm: q_hold_other}
        q_goal_map = {arm: q_goal, other_arm: q_hold_other}
        pre = check_motion_precommit(
            self.robot,
            [arm],
            q_start_map,
            {arm: tr},
            q_goal_map,
            {arm: g_cmd_val, other_arm: None},
            snap,
            handoff=False,
            T_fl_des_map={arm: T_fl_des},
            offset_map={arm: p_loc},
            local_only_map={arm: bool(cart_dist_m <= 2.0 * MAX_CART_STEP_M)},
            workspace_field=self.workspace_field,
        )
        q_goal = pre.q_goal_map[arm]
        if not pre.ok:
            if not dry_run:
                self._moves_total += 1
            err_pre = float(cart_dist_m * M_TO_MM)
            if not dry_run:
                adv = self._record_fault(arm, T_fl_des, pre.reason, int(snap.step or 0))
                if capture_views:
                    self.runtime.queue_current_views(("head", f"{arm}_wrist"), tag=f"cad_move_point_{arm}_{pre.reason}")
            else:
                adv = format_abstract_ban_error(pre.reason, repeated_count=self.ledger.count_matches(arm, T_fl_des))
            rep = CADActReport(
                ok=False,
                steps=0,
                final_err_mm=err_pre,
                residual_err_mm=err_pre,
                jaw_gap_m=jaw_m0,
                grasped=grasped0,
                settled=False,
                rot_err_deg=rot_err_deg,
                reason=pre.reason,
                mode=mode_norm,
                portal_lift=portal_used,
                cmd_delta_mm=cmd_delta_mm,
                fk_delta_mm=0.0,
                held_transition="holding" if held_before else "none",
                planner_used=planner_used,
                planner_latency_ms=planner_latency_ms,
                prior_failure=prior_fail,
                alt_hint=alt_hints,
                advisory=adv,
            )
            if not dry_run:
                self.last_report = rep
            return rep

        if dry_run:
            dry_err = float(np.linalg.norm(self.robot.fk(arm, q_goal, offset_local=p_loc)[:3, 3] - p_tgt)) * M_TO_MM
            dry_peak_v, dry_imp_v = self._planned_frame_speeds_mps(
                arm, q_cur, q_goal, tr, ramp_n, p_loc, impulse
            )
            dry_adv = format_abstract_ban_error("", low_clearance_mm=pre.low_clearance_mm)
            if contact and (not impulse):
                imp_hint = (
                    "Smoothstep brakes to low impact_speed_mps at endpoint (quasi-static seating); "
                    "pass impulse=True if dynamic percussive impact is intended."
                )
                dry_adv = f"{dry_adv} {imp_hint}".strip() if dry_adv else imp_hint
            return CADActReport(
                ok=True,
                steps=0,
                final_err_mm=dry_err,
                residual_err_mm=dry_err,
                jaw_gap_m=jaw_m0,
                grasped=grasped0,
                settled=False,
                rot_err_deg=rot_err_deg,
                reason="",
                mode=mode_norm,
                portal_lift=portal_used,
                cmd_delta_mm=cmd_delta_mm,
                fk_delta_mm=0.0,
                peak_speed_mps=dry_peak_v,
                impact_speed_mps=dry_imp_v,
                held_transition="holding" if held_before else "none",
                planner_used=planner_used,
                planner_latency_ms=planner_latency_ms,
                prior_failure=prior_fail,
                alt_hint=alt_hints,
                advisory=dry_adv,
            )

        if g_cmd_val is not None:
            if g_cmd_val >= 0.5 and float(snap.arms[arm].gripper) < 1.0 - SETTLE_TOL_RAD:
                self.commit_witness.record(snap, arm, "pre_release", offset_local=p_loc)
            self._g_cmd[arm] = g_cmd_val

        ee_pts: list[np.ndarray] = []
        step_speeds_mp: list[float] = []
        executed = 0
        settled = False
        still_ticks = 0
        g_eff_mp = float(g_cmd_val) if g_cmd_val is not None else self._latched_g(arm, snap)
        jaw_ref_mp = max(float(jaw_m0), self._nominal_hold_jaw_m.get(arm, 0.0))
        wedge_ticks_mp = 0
        slip_ticks_mp = 0
        wedge_mp = False
        contact_jaw_stop_mp = False
        hold_lost_mp = False
        d_p = p_tgt - p_pt0
        dn_p = float(np.linalg.norm(d_p))
        u_push = (d_p / dn_p) if dn_p > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)
        p_tick_prev_mp = p_pt0.copy()
        impulse_impact = False

        for idx in range(1, max_n + 1):
            snap_prev = snap
            q_prev = snap.arms[arm].joints.copy()
            p_tick_prev_mp = self.robot.fk(arm, q_prev, offset_local=p_loc)[:3, 3]
            s_frac = (min(1.0, idx / ramp_n) if impulse else _smoothstep(idx / ramp_n)) if idx <= ramp_n else 1.0
            if idx <= ramp_n:
                q_ref = tr[idx - 1] if tr is not None else (1.0 - s_frac) * q_cur + s_frac * q_goal
            else:
                q_ref = q_goal
            q_step = self._step_joint_cmd(q_prev, q_ref)
            ql = q_step if arm == "left" else q_hold_other
            qr = q_step if arm == "right" else q_hold_other
            snap = self.runtime.act_and_step(ql, g_l, qr, g_r)
            executed += 1
            ee_pts.append(self.robot.fk(arm, snap.arms[arm].joints)[:3, 3])
            p_now_mp = self.robot.fk(arm, snap.arms[arm].joints, offset_local=p_loc)[:3, 3]
            step_speeds_mp.append(float(np.linalg.norm(p_now_mp - p_tick_prev_mp)) / DT_CONTROL_S)
            if held_before and g_eff_mp <= 0.5 * self.robot.g_touch:
                jm_now, gr_now = self._jaw_status(snap, arm)
                if jm_now > jaw_ref_mp + 2.0 * POS_TOL_M:
                    wedge_ticks_mp += 1
                    if wedge_ticks_mp >= STALL_SETTLE_STEPS:
                        if contact:
                            contact_jaw_stop_mp = True
                        else:
                            wedge_mp = True
                        break
                else:
                    wedge_ticks_mp = 0
                if (not gr_now) and jm_now <= self.robot.jaw_min_m + POS_TOL_M:
                    slip_ticks_mp += 1
                    if slip_ticks_mp >= STALL_SETTLE_STEPS + 1:
                        hold_lost_mp = True
                        break
                else:
                    slip_ticks_mp = 0
            arm_still = float(np.max(np.abs(snap.arms[arm].joints - q_prev))) <= SETTLE_STILL_RAD
            if impulse and idx >= 2:
                p_ref_mp = self.robot.fk(arm, q_ref, offset_local=p_loc)[:3, 3]
                ax_lag_mp = float(np.dot(p_ref_mp - p_now_mp, u_push))
                ax_step_mp = float(np.dot(p_now_mp - p_tick_prev_mp, u_push))
                if ax_lag_mp > 2.0 * POS_TOL_M and (arm_still or ax_step_mp <= POS_TOL_M):
                    impulse_impact = True
                    break
            q_conv = float(np.max(np.abs(q_goal - snap.arms[arm].joints))) <= SETTLE_TOL_RAD
            grip_ok = self._grip_is_settled(snap_prev, snap, arm, g_cmd_val, idx)
            if idx >= ramp_n and q_conv and grip_ok and (not holding or arm_still or idx >= total_n):
                settled = True
                break
            if idx > ramp_n and arm_still and grip_ok:
                still_ticks += 1
                if still_ticks >= STALL_SETTLE_STEPS or idx >= total_n:
                    settled = False
                    break
            elif idx >= total_n and arm_still and grip_ok:
                settled = False
                break
            else:
                still_ticks = 0

        if wedge_mp:
            self._latch_end_q(arm, q_goal, snap.arms[arm].joints, stalled=True)
            if capture_views:
                self.runtime.queue_current_views(("head", f"{arm}_wrist"), tag=f"cad_move_point_{arm}_wedged")
            p_end_wd = self.robot.fk(arm, snap.arms[arm].joints, offset_local=p_loc)[:3, 3]
            err_mm_wd = float(np.linalg.norm(p_end_wd - p_tgt)) * M_TO_MM
            fk_delta_wd = float(np.linalg.norm(p_end_wd - p_pt0)) * M_TO_MM
            jaw_m_wd, grasped_wd = self._jaw_status(snap, arm)
            adv_wd = self._record_fault(arm, T_fl_des, "held_object_wedged_jaw_widened", int(snap.step or 0))
            self._moves_total += 1
            rep_wd = CADActReport(
                ok=False,
                steps=executed,
                final_err_mm=err_mm_wd,
                residual_err_mm=err_mm_wd,
                jaw_gap_m=jaw_m_wd,
                grasped=grasped_wd,
                settled=False,
                rot_err_deg=rot_err_deg,
                reason="held_object_wedged_jaw_widened",
                mode=mode_norm,
                portal_lift=portal_used,
                cmd_delta_mm=cmd_delta_mm,
                fk_delta_mm=fk_delta_wd,
                held_transition="holding" if grasped_wd else "released",
                planner_used=planner_used,
                planner_latency_ms=planner_latency_ms,
                prior_failure=prior_fail,
                alt_hint=alt_hints,
                advisory=adv_wd,
                trace_ee=np.stack(ee_pts, axis=0) if ee_pts else np.zeros((0, 3), dtype=np.float64),
            )
            self.last_report = rep_wd
            return rep_wd

        if hold_lost_mp:
            self._latch_end_q(arm, q_goal, snap.arms[arm].joints, stalled=True)
            self.workspace_field.clear_held_extent(arm)
            self._held_tip_local.pop(arm, None)
            self._held_far_local.pop(arm, None)
            self._expected_holding[arm] = True
            self._nominal_hold_jaw_m.pop(arm, None)
            if capture_views:
                self.runtime.queue_current_views(("head", f"{arm}_wrist"), tag=f"cad_move_point_{arm}_hold_lost")
            p_end_hl = self.robot.fk(arm, snap.arms[arm].joints, offset_local=p_loc)[:3, 3]
            err_mm_hl = float(np.linalg.norm(p_end_hl - p_tgt)) * M_TO_MM
            fk_delta_hl = float(np.linalg.norm(p_end_hl - p_pt0)) * M_TO_MM
            jaw_m_hl, grasped_hl = self._jaw_status(snap, arm)
            adv_hl = self._record_fault(arm, T_fl_des, "hold_lost", int(snap.step or 0))
            self._moves_total += 1
            rep_hl = CADActReport(
                ok=False,
                steps=executed,
                final_err_mm=err_mm_hl,
                residual_err_mm=err_mm_hl,
                jaw_gap_m=jaw_m_hl,
                grasped=grasped_hl,
                settled=False,
                rot_err_deg=rot_err_deg,
                reason="hold_lost",
                mode=mode_norm,
                portal_lift=portal_used,
                cmd_delta_mm=cmd_delta_mm,
                fk_delta_mm=fk_delta_hl,
                held_transition="slipped",
                planner_used=planner_used,
                planner_latency_ms=planner_latency_ms,
                prior_failure=prior_fail,
                alt_hint=alt_hints,
                advisory=adv_hl,
                trace_ee=np.stack(ee_pts, axis=0) if ee_pts else np.zeros((0, 3), dtype=np.float64),
            )
            self.last_report = rep_hl
            return rep_hl

        axial_step_pre_mp = abs(float(np.dot(
            self.robot.fk(arm, snap.arms[arm].joints, offset_local=p_loc)[:3, 3] - p_tick_prev_mp,
            u_push,
        )))
        cart_stopped_pre_mp = bool(still_ticks >= 1 or (executed >= 2 and axial_step_pre_mp <= POS_TOL_M))
        stalled_move = bool(not settled and still_ticks >= STALL_SETTLE_STEPS)
        stiffness_class = "free"
        yield_mm = 0.0
        yield_axis_dot = 0.0
        yielded = False
        comp_ok_override: bool | None = None

        if (
            (not settled)
            and (not contact_jaw_stop_mp)
            and (not impulse_impact)
            and (stalled_move or cart_stopped_pre_mp)
            and mode_norm == "compliant"
        ):
            p_now = self.robot.fk(arm, snap.arms[arm].joints, offset_local=p_loc)[:3, 3]
            res_m = float(np.linalg.norm(p_now - p_tgt))
            if res_m > POS_TOL_M:
                snap, st_c, sc, y_c, dot_c, c_ok = self._run_compliant_overdrive(
                    arm,
                    snap,
                    p_loc,
                    u_push,
                    T_fl_des[:3, :3],
                    q_goal,
                    p_now,
                    g_l,
                    g_r,
                    q_hold_other,
                    max_overdrive_m=res_m,
                )
                executed += st_c
                stiffness_class = sc
                yield_mm = y_c
                yield_axis_dot = dot_c
                yielded = bool(c_ok)
                comp_ok_override = c_ok
                if c_ok:
                    settled = True
        else:
            self._latch_end_q(arm, q_goal, snap.arms[arm].joints, stalled=stalled_move)

        if stalled_move and comp_ok_override is None:
            self._latch_end_q(arm, q_goal, snap.arms[arm].joints, stalled=True)

        p_end_mp = self.robot.fk(arm, snap.arms[arm].joints, offset_local=p_loc)[:3, 3]
        err_mm = float(np.linalg.norm(p_end_mp - p_tgt)) * M_TO_MM
        moved_m = float(np.linalg.norm(p_end_mp - p_pt0))
        jaw_m, grasped = self._jaw_status(snap, arm)
        dropped_mp = bool(held_before and g_eff_mp <= 0.5 * self.robot.g_touch and (not grasped))
        if g_cmd_val is not None and g_cmd_val >= 0.5:
            self._expected_holding[arm] = False
            self._held_tip_local.pop(arm, None)
            self._held_far_local.pop(arm, None)
            self.workspace_field.clear_held_extent(arm)
            self._nominal_hold_jaw_m.pop(arm, None)
        elif grasped:
            p_gr_mp = self.robot.fk(arm, snap.arms[arm].joints, offset_local=self.robot.grasp_offset_xyz)[:3, 3]
            self.workspace_field.capture_held_extent(arm, p_gr_mp, jaw_gap_m=jaw_m)
            self._expected_holding[arm] = True
            if g_cmd_val is not None and float(g_cmd_val) < 0.5:
                self._nominal_hold_jaw_m[arm] = max(float(jaw_m), self._nominal_hold_jaw_m.get(arm, 0.0))
            else:
                self._nominal_hold_jaw_m.setdefault(arm, float(jaw_m))
        elif dropped_mp:
            self.workspace_field.clear_held_extent(arm)
            self._held_tip_local.pop(arm, None)
            self._held_far_local.pop(arm, None)
            self._expected_holding[arm] = True
            self._nominal_hold_jaw_m.pop(arm, None)

        if capture_views:
            self.runtime.queue_current_views(("head", f"{arm}_wrist"), tag=f"cad_move_point_{arm}")

        contact_seated_flag = bool(contact and comp_ok_override is True)
        axial_step_last_mp = abs(float(np.dot(p_end_mp - p_tick_prev_mp, u_push)))
        cart_stopped_mp = bool(still_ticks >= 1 or (executed >= 2 and axial_step_last_mp <= POS_TOL_M))
        if dropped_mp:
            ok_final = False
            reason = "hold_lost"
        elif (
            (contact or impulse)
            and (not settled)
            and (cart_stopped_mp or impulse_impact or contact_jaw_stop_mp)
            and comp_ok_override is None
            and moved_m >= POS_TOL_M
        ):
            self._latch_end_q(arm, snap.arms[arm].joints, snap.arms[arm].joints, stalled=True)
            contact_lim_mm = 0.5 * float(self.robot.jaw_max_m) * M_TO_MM
            ok_final = bool(err_mm <= contact_lim_mm)
            contact_seated_flag = ok_final
            settled = bool(ok_final)
            reason = "contact_seated" if ok_final else "blocked_far_before_contact_target"
        elif mode_norm == "free":
            ok_final = bool(settled or err_mm <= CART_STALL_TOL_M * M_TO_MM)
            reason = "" if ok_final else "stalled_before_target"
        elif comp_ok_override is not None:
            ok_final = bool(comp_ok_override)
            reason = "" if ok_final else ("rigid_contact_stop" if stiffness_class == "rigid" else "stalled_before_target")
        else:
            ok_final = bool(settled or err_mm <= CART_STALL_TOL_M * M_TO_MM)
            reason = "" if ok_final else "stalled_before_target"

        adv = ""
        if not ok_final:
            adv = self._record_fault(arm, T_fl_des, reason, int(snap.step or 0))
        else:
            self._unresolved_fault = None
            adv = format_abstract_ban_error("", low_clearance_mm=pre.low_clearance_mm)
            if contact and (not contact_seated_flag):
                nc_msg = (
                    "Nominal target reached without physical resistance (contact_seated=False); "
                    "advance further along seating axis or verify surface contact before opening gripper."
                )
                adv = f"{adv} {nc_msg}".strip() if adv else nc_msg

        fk_delta_mm = float(np.linalg.norm(p_end_mp - p_pt0)) * M_TO_MM
        if dropped_mp:
            held_transition = "slipped"
        elif (not held_before) and grasped:
            held_transition = "acquired"
        elif held_before and (not grasped):
            held_transition = "released"
        elif grasped:
            held_transition = "holding"
        else:
            held_transition = "none"

        self._moves_total += 1
        if ok_final:
            self._moves_ok += 1

        peak_v_mp, imp_v_mp = self._impact_speed_from_trace(
            step_speeds_mp, ramp_n, bool(contact_seated_flag or impulse)
        )

        rep = CADActReport(
            ok=ok_final,
            steps=executed,
            final_err_mm=err_mm,
            residual_err_mm=err_mm,
            jaw_gap_m=jaw_m,
            grasped=grasped,
            settled=settled,
            contact_seated=contact_seated_flag,
            rot_err_deg=rot_err_deg,
            reason=reason,
            mode=mode_norm,
            yielded=yielded,
            yield_mm=yield_mm,
            depressed_mm=yield_mm,
            portal_lift=portal_used,
            yield_axis_dot=yield_axis_dot,
            stiffness_class=stiffness_class,
            cmd_delta_mm=cmd_delta_mm,
            fk_delta_mm=fk_delta_mm,
            peak_speed_mps=peak_v_mp,
            impact_speed_mps=imp_v_mp,
            held_transition=held_transition,
            planner_used=planner_used,
            planner_latency_ms=planner_latency_ms,
            prior_failure=prior_fail,
            alt_hint=alt_hints,
            advisory=adv,
            trace_ee=np.stack(ee_pts, axis=0) if ee_pts else np.zeros((0, 3), dtype=np.float64),
        )
        self.last_report = rep
        return rep

    @staticmethod
    def _tangent_recenter_offsets(u_axis: np.ndarray) -> list[np.ndarray]:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(u_axis[0])) < 0.5 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        e1 = np.cross(u_axis, ref)
        n1 = float(np.linalg.norm(e1))
        e1 = e1 / n1 if n1 > POS_TOL_M * POS_TOL_M else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        e2 = np.cross(u_axis, e1)
        n2 = float(np.linalg.norm(e2))
        e2 = e2 / n2 if n2 > POS_TOL_M * POS_TOL_M else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        lat_m = 2.0 * POS_TOL_M
        return [lat_m * e1, -lat_m * e1, lat_m * e2, -lat_m * e2]

    def _move_probe_pose(
        self,
        arm: str,
        snap: Snapshot,
        p_tgt: np.ndarray,
        R_des: np.ndarray,
        p_loc: np.ndarray,
        g_l: float,
        g_r: float,
        q_hold_other: np.ndarray,
        *,
        allow_td_fallback: bool = False,
    ) -> tuple[Snapshot, int, bool, float, np.ndarray, np.ndarray]:
        q_cur = self._clamp_q(snap.arms[arm].joints)
        T_pre = np.eye(4, dtype=np.float64)
        T_pre[:3, :3] = R_des
        T_pre[:3, 3] = p_tgt
        q_pre, ok_pre, pe_pre, _ = self.robot.solve_ik(arm, T_pre, q_cur, offset_local=p_loc)
        if (not ok_pre) and allow_td_fallback:
            T_td = T_pre.copy()
            T_td[:3, :3] = self.robot.top_down_rotation(arm)
            qt, okt, pet, _ = self.robot.solve_ik(arm, T_td, q_cur, offset_local=p_loc)
            if not okt:
                qt, okt, pet, _ = self.robot.solve_ik_position_priority(
                    arm, p_tgt, T_td[:3, :3], q_cur, offset_local=p_loc, max_rot_rad=math.pi / 3.0
                )
            if okt or pet < pe_pre:
                q_pre, ok_pre, pe_pre = qt, okt, pet
        if not ok_pre and pe_pre > MAX_CART_STEP_M:
            return snap, 0, False, float(pe_pre), q_cur, R_des
        R_out = self.robot.fk(arm, q_pre)[:3, :3].copy()
        T_fl_pre = self.robot.fk(arm, q_pre).copy()
        p_cur0 = self.robot.fk(arm, q_cur, offset_local=p_loc)[:3, 3]
        max_dq_pre = float(np.max(np.abs(q_pre - q_cur)))
        cart_pre = float(np.linalg.norm(p_tgt - p_cur0))
        ramp_pre = max(
            MIN_AUTO_RAMP_STEPS,
            min(
                MAX_AUTO_RAMP_STEPS,
                int(math.ceil(max(max_dq_pre / (0.5 * MAX_JOINT_STEP_RAD), cart_pre / (0.5 * MAX_CART_STEP_M)))),
            ),
        )
        tr_pre = self._linear_flange_traj(arm, q_cur, T_fl_pre, ramp_pre, offset_vec=p_loc)
        if tr_pre is not None:
            q_pre = tr_pre[-1].copy()
        steps_used = 0
        for idx in range(1, ramp_pre + 1):
            s_frac = _smoothstep(idx / ramp_pre)
            q_ref = tr_pre[idx - 1] if tr_pre is not None else (1.0 - s_frac) * q_cur + s_frac * q_pre
            q_step = self._step_joint_cmd(snap.arms[arm].joints, q_ref)
            ql = q_step if arm == "left" else q_hold_other
            qr = q_step if arm == "right" else q_hold_other
            snap = self.runtime.act_and_step(ql, g_l, qr, g_r)
            steps_used += 1
        return snap, steps_used, True, float(pe_pre), q_pre.copy(), R_out

    def _probe_forward_to_contact(
        self,
        arm: str,
        snap: Snapshot,
        p_start: np.ndarray,
        u_axis: np.ndarray,
        R_des: np.ndarray,
        p_loc: np.ndarray,
        q_hold_start: np.ndarray,
        e_grav: np.ndarray,
        g_l: float,
        g_r: float,
        q_hold_other: np.ndarray,
        *,
        stroke_m: float,
        probe_step_m: float,
        impulse: bool,
    ) -> tuple[Snapshot, int, bool, np.ndarray | None, float, np.ndarray, str]:
        n_ticks = max(2, int(math.ceil(stroke_m / probe_step_m)))
        q_cmd_prev = q_hold_start.copy()
        p_meas_prev = p_start.copy()
        stall_streak = 0
        contact = False
        p_contact: np.ndarray | None = None
        peak_axial_lag_m = 0.0
        fail_reason = "no_contact"
        steps_used = 0
        min_k = 1 if impulse else 2
        req_streak = 1 if impulse else STALL_SETTLE_STEPS
        q_lag_thr = 0.5 * STEP_JOINT_CLAMP_RAD if impulse else STEP_JOINT_CLAMP_RAD

        for k in range(1, n_ticks + 1):
            p_des = p_start + (k * probe_step_m) * u_axis
            T_des = np.eye(4, dtype=np.float64)
            T_des[:3, :3] = R_des
            T_des[:3, 3] = p_des
            q_cmd, _, pe_k, _ = self.robot._run_ik_seed(
                arm, T_des, q_cmd_prev, p_loc, WAYPOINT_IK_ITERS, 0.5 * POS_TOL_M, SERVO_ROT_TOL_RAD
            )
            if pe_k > CART_STALL_TOL_M:
                fail_reason = "ik_limit"
                break
            q_prev_meas = snap.arms[arm].joints.copy()
            q_step = self._step_joint_cmd(q_prev_meas, q_cmd)
            ql = q_step if arm == "left" else q_hold_other
            qr = q_step if arm == "right" else q_hold_other
            snap = self.runtime.act_and_step(ql, g_l, qr, g_r)
            steps_used += 1
            q_cmd_prev = q_cmd.copy()

            p_meas = self.robot.fk(arm, snap.arms[arm].joints, offset_local=p_loc)[:3, 3]
            axial_lag_m = float(np.dot(p_des - p_meas, u_axis))
            axial_step_m = float(np.dot(p_meas - p_meas_prev, u_axis))
            q_still = float(np.max(np.abs(snap.arms[arm].joints - q_prev_meas))) <= SETTLE_STILL_RAD
            q_lag_max = float(np.max(np.abs((q_cmd - snap.arms[arm].joints) - e_grav)))
            peak_axial_lag_m = max(peak_axial_lag_m, axial_lag_m)
            p_meas_prev = p_meas

            if k >= min_k and (
                (axial_lag_m > POS_TOL_M and (q_still or axial_step_m <= 0.5 * probe_step_m))
                or q_lag_max >= q_lag_thr
            ):
                stall_streak += 1
                if stall_streak >= req_streak:
                    contact = True
                    p_contact = p_meas.copy()
                    fail_reason = ""
                    break
            else:
                stall_streak = 0

        return snap, steps_used, contact, p_contact, peak_axial_lag_m, q_cmd_prev, fail_reason

    def touch_probe(
        self,
        arm: str,
        xyz_hint: Any,
        axis: Any = (0.0, 0.0, -1.0),
        point_xyz: Any = None,
        frame: str = "tip",
        max_travel_m: float | None = None,
        max_travel: float | None = None,
        depress_m: float = 0.0,
        retract_m: float | None = None,
        search_radius_m: float = 0.0,
        insert_depth_m: float = 0.0,
        impulse: bool = False,
        capture_views: bool = False,
    ) -> dict[str, Any]:
        """25 Hz proprioceptive contact probe, Jacobian compliant yield with tangent recenter, and impulse strikes."""
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")

        _ = search_radius_m, insert_depth_m
        ax = np.asarray(axis, dtype=np.float64).reshape(3)
        ax_n = float(np.linalg.norm(ax))
        if ax_n <= 1e-9:
            raise ValueError("Probe axis must be non-zero")
        u_axis = ax / ax_n
        arr_hint = np.asarray(xyz_hint, dtype=np.float64)
        explicit_R_hint: np.ndarray | None = None
        if arr_hint.shape == (4, 4):
            p_hint = arr_hint[:3, 3].copy()
            explicit_R_hint = arr_hint[:3, :3].copy()
        else:
            p_hint = arr_hint.reshape(3).copy()
        travel_arg = max_travel_m if max_travel_m is not None else max_travel
        finger_span_m = max(POS_TOL_M, float(self.robot.tip_reach) - float(self.robot.grasp_reach))
        max_travel_v = finger_span_m if travel_arg is None else max(POS_TOL_M, float(travel_arg))
        depress_req_m = max(0.0, float(depress_m))
        if retract_m is not None:
            retract = max(0.0, float(retract_m))
        elif impulse:
            retract = MAX_CART_STEP_M
        elif depress_req_m > 0.0:
            retract = 2.0 * POS_TOL_M
        else:
            retract = POS_TOL_M

        snap = self.runtime.latest_snapshot()
        q_cur = self._clamp_q(snap.arms[arm].joints)
        T_fl0 = self.robot.fk(arm, q_cur)
        if point_xyz is not None:
            p_pt0 = np.asarray(point_xyz, dtype=np.float64).reshape(3)
            p_loc = T_fl0[:3, :3].T @ (p_pt0 - T_fl0[:3, 3])
        else:
            p_loc = self._frame_offset(frame, arm)
        R_des = explicit_R_hint.copy() if explicit_R_hint is not None else T_fl0[:3, :3].copy()

        other_arm = "right" if arm == "left" else "left"
        q_hold_other = self._latched_q(other_arm, snap)
        g_l = self._latched_g("left", snap)
        g_r = self._latched_g("right", snap)
        steps_used = 0

        p_cur0 = T_fl0[:3, 3] + T_fl0[:3, :3] @ p_loc
        d_up = float(np.dot(p_hint - p_cur0, u_axis))
        d_lat = float(np.linalg.norm((p_hint - p_cur0) - d_up * u_axis))
        q_hold_start = q_cur.copy()

        pre_span_m = 2.0 * MAX_CART_STEP_M if impulse else MAX_CART_STEP_M
        rot_aligned = (
            explicit_R_hint is None
            or float(np.linalg.norm(Rotation.from_matrix(explicit_R_hint @ T_fl0[:3, :3].T).as_rotvec())) <= SERVO_ROT_TOL_RAD
        )
        if not (0.0 <= d_up <= pre_span_m and d_lat <= 2.0 * POS_TOL_M and rot_aligned):
            p_pre = p_hint - pre_span_m * u_axis
            snap, st_pre, ok_mv, _, q_pre_out, R_des = self._move_probe_pose(
                arm,
                snap,
                p_pre,
                R_des,
                p_loc,
                g_l,
                g_r,
                q_hold_other,
                allow_td_fallback=(point_xyz is None and explicit_R_hint is None),
            )
            steps_used += st_pre
            if not ok_mv:
                return _AttrDict({
                    "ok": False,
                    "contact": False,
                    "inserted": False,
                    "actuated": False,
                    "depressed_mm": 0.0,
                    "contact_xyz": None,
                    "surface_coord": None,
                    "final_xyz": p_cur0.tolist(),
                    "axial_lag_mm": 0.0,
                    "impulse": bool(impulse),
                    "recentered": False,
                    "steps": 0,
                    "reason": "ik_unreachable",
                    "advisory": format_abstract_ban_error("ik_unreachable"),
                })
            q_hold_start = q_pre_out

        # Hold briefly to measure static gravity-deflection baseline e_grav before advancing
        for _ in range(STALL_SETTLE_STEPS):
            q_prev = snap.arms[arm].joints.copy()
            q_step = self._step_joint_cmd(q_prev, q_hold_start)
            ql = q_step if arm == "left" else q_hold_other
            qr = q_step if arm == "right" else q_hold_other
            snap = self.runtime.act_and_step(ql, g_l, qr, g_r)
            steps_used += 1
        e_grav = q_hold_start - snap.arms[arm].joints
        p_start = self.robot.fk(arm, snap.arms[arm].joints, offset_local=p_loc)[:3, 3]

        min_stroke_m = 2.0 * MAX_CART_STEP_M if impulse else 2.0 * POS_TOL_M
        stroke_m = max(min_stroke_m, float(np.dot(p_hint - p_start, u_axis)) + max_travel_v)
        probe_step_m = MAX_CART_STEP_M if impulse else (2.0 * POS_TOL_M if stroke_m > float(self.robot.jaw_max_m) else POS_TOL_M)

        snap, st_pr, contact, p_contact, peak_axial_lag_m, q_cmd_prev, fail_reason = self._probe_forward_to_contact(
            arm, snap, p_start, u_axis, R_des, p_loc, q_hold_start, e_grav, g_l, g_r, q_hold_other,
            stroke_m=stroke_m, probe_step_m=probe_step_m, impulse=bool(impulse),
        )
        steps_used += st_pr

        actuated = False
        depressed_mm = 0.0
        recentered = False
        stroke_mode = ("impulse_strike" if impulse else "probe_only") if contact else "no_contact"
        if contact and depress_req_m > 0.0 and p_contact is not None and not impulse:
            snap, st_d, _, y_d, _, ok_d = self._run_compliant_overdrive(
                arm, snap, p_loc, u_axis, R_des, q_cmd_prev, p_contact, g_l, g_r, q_hold_other,
                max_overdrive_m=depress_req_m, target_depress_m=depress_req_m,
            )
            steps_used += st_d
            depressed_mm = y_d
            actuated = bool(ok_d)
            stroke_mode = "compliant_actuated" if actuated else "rigid_blocked"

            if not actuated:
                p_orig_contact = p_contact.copy()
                for lat_off in self._tangent_recenter_offsets(u_axis):
                    p_try_pre = p_orig_contact - (2.0 * POS_TOL_M) * u_axis + lat_off
                    snap, st_lat, ok_lat, _, q_try_hold, R_try = self._move_probe_pose(
                        arm, snap, p_try_pre, R_des, p_loc, g_l, g_r, q_hold_other, allow_td_fallback=False
                    )
                    steps_used += st_lat
                    if not ok_lat:
                        continue
                    p_try_start = self.robot.fk(arm, snap.arms[arm].joints, offset_local=p_loc)[:3, 3]
                    snap, st_pt, c_try, pc_try, lag_try, q_cmd_try, _ = self._probe_forward_to_contact(
                        arm, snap, p_try_start, u_axis, R_try, p_loc, q_try_hold, e_grav, g_l, g_r, q_hold_other,
                        stroke_m=4.0 * POS_TOL_M + max_travel_v, probe_step_m=POS_TOL_M, impulse=False,
                    )
                    steps_used += st_pt
                    peak_axial_lag_m = max(peak_axial_lag_m, lag_try)
                    if not c_try or pc_try is None:
                        continue
                    snap, st_dt, _, y_try, _, ok_try = self._run_compliant_overdrive(
                        arm, snap, p_loc, u_axis, R_try, q_cmd_try, pc_try, g_l, g_r, q_hold_other,
                        max_overdrive_m=depress_req_m, target_depress_m=depress_req_m,
                    )
                    steps_used += st_dt
                    if ok_try:
                        p_contact = pc_try
                        R_des = R_try
                        depressed_mm = y_try
                        actuated = True
                        recentered = True
                        stroke_mode = "compliant_actuated"
                        break
        elif contact and p_contact is not None:
            self.commit_witness.record(snap, arm, "press_peak", offset_local=p_loc, extra={"contact": True, "impulse": bool(impulse)})

        if contact and retract > 0.0 and p_contact is not None:
            p_ret = p_contact - retract * u_axis
            T_ret = np.eye(4, dtype=np.float64)
            T_ret[:3, :3] = R_des
            T_ret[:3, 3] = p_ret
            q_ret, _, pe_ret, _ = self.robot._run_ik_seed(
                arm, T_ret, snap.arms[arm].joints, p_loc, WAYPOINT_IK_ITERS, POS_TOL_M, SERVO_ROT_TOL_RAD
            )
            if pe_ret <= CART_STALL_TOL_M:
                q_from = snap.arms[arm].joints.copy()
                ramp_ret = 1 if impulse else MIN_AUTO_RAMP_STEPS
                for idx in range(1, ramp_ret + 1):
                    s_r = _smoothstep(idx / ramp_ret)
                    q_step = self._step_joint_cmd(snap.arms[arm].joints, (1.0 - s_r) * q_from + s_r * q_ret)
                    ql = q_step if arm == "left" else q_hold_other
                    qr = q_step if arm == "right" else q_hold_other
                    snap = self.runtime.act_and_step(ql, g_l, qr, g_r)
                    steps_used += 1
                self._latch_end_q(arm, q_ret, snap.arms[arm].joints, stalled=False)
            else:
                self._latch_end_q(arm, snap.arms[arm].joints, snap.arms[arm].joints, stalled=True)
        else:
            self._latch_end_q(arm, snap.arms[arm].joints, snap.arms[arm].joints, stalled=True)

        if capture_views:
            self.runtime.queue_current_views(("head", f"{arm}_wrist"), tag=f"cad_touch_probe_{arm}")
        p_final = self.robot.fk(arm, snap.arms[arm].joints, offset_local=p_loc)[:3, 3]
        ok_probe = bool(contact and actuated) if (depress_req_m > 0.0 and not impulse) else bool(contact)
        if not ok_probe and contact and depress_req_m > 0.0 and not actuated:
            fail_reason = "rigid_blocked"
        if ok_probe:
            self._unresolved_fault = None
        return _AttrDict({
            "ok": ok_probe,
            "contact": bool(contact),
            "actuated": bool(actuated),
            "yielded": bool(actuated),
            "depressed_mm": float(depressed_mm),
            "stroke_mode": stroke_mode,
            "contact_xyz": p_contact.tolist() if p_contact is not None else None,
            "surface_coord": float(np.dot(p_contact, u_axis)) if p_contact is not None else None,
            "final_xyz": p_final.tolist(),
            "axial_lag_mm": float(peak_axial_lag_m * M_TO_MM),
            "impulse": bool(impulse),
            "recentered": bool(recentered),
            "steps": int(steps_used),
            "reason": "" if ok_probe else fail_reason,
        })

    @staticmethod
    def _image_jacobian_world(cam_model: CameraModel, uv: tuple[float, float] | np.ndarray, depth_m: float) -> np.ndarray:
        """Exact 2x3 world-translation Image Jacobian d(u,v)/d(p_world) for Isaac -Z-forward cameras."""
        d = max(MIN_RAY_DEPTH_M, float(depth_m))
        u, v = float(uv[0]), float(uv[1])
        j_cam = np.array(
            [
                [cam_model.fx / d, 0.0, (u - cam_model.cx) / d],
                [0.0, -cam_model.fy / d, (v - cam_model.cy) / d],
            ],
            dtype=np.float64,
        )
        return j_cam @ cam_model.pose_isaac[:3, :3].T

    def servo_to_pixel(
        self,
        arm: str,
        target_uv: tuple[float, float] | list[float],
        tip_uv: tuple[float, float] | list[float] | None = None,
        *,
        cam: str = "head",
        depth_m: float | None = None,
        tol_px: float = SERVO_DEFAULT_TOL_PX,
        max_steps: int = 24,
        max_radius_m: float | None = None,
        capture_views: bool = True,
    ) -> _AttrDict:
        """Closed-loop visual servoing strictly on stationary camera ('head') using CoTracker3_Online (:18315)."""
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        cam_norm = str(cam or "head").strip().lower()
        if cam_norm != "head":
            return _AttrDict({
                "ok": False,
                "converged": False,
                "steps": 0,
                "cam": cam_norm,
                "err_px_before": 0.0,
                "err_px_after": 0.0,
                "disp_mm": 0.0,
                "method": "rejected_moving_cam",
                "reason": "moving_wrist_cam_forbidden_for_cotracker",
                "advisory": "CoTracker3_Online visual servoing requires stationary 'head' camera.",
            })

        snap = self.runtime.latest_snapshot()
        cams = self.robot.cameras_for(snap)
        if "head" not in snap.images or "head" not in cams:
            return _AttrDict({
                "ok": False,
                "converged": False,
                "steps": 0,
                "cam": "head",
                "err_px_before": 0.0,
                "err_px_after": 0.0,
                "disp_mm": 0.0,
                "method": "none",
                "reason": "camera_unavailable",
                "advisory": "Stationary head camera unavailable.",
            })

        cm = cams["head"]
        tgt_uv = np.asarray(target_uv, dtype=np.float64).reshape(2)
        q_now0 = self._clamp_q(snap.arms[arm].joints)
        tip_loc = self._held_tip_local.get(arm, self.robot.tip_offset_xyz)
        T_fl0 = self.robot.fk(arm, q_now0)
        if tip_uv is not None:
            cur_uv = np.asarray(tip_uv, dtype=np.float64).reshape(2)
        else:
            p_tip0 = T_fl0[:3, 3] + T_fl0[:3, :3] @ tip_loc
            proj0 = cm.pixel(p_tip0, in_frame=False)
            if proj0 is None:
                return _AttrDict({
                    "ok": False,
                    "converged": False,
                    "steps": 0,
                    "cam": "head",
                    "err_px_before": 0.0,
                    "err_px_after": 0.0,
                    "disp_mm": 0.0,
                    "method": "none",
                    "reason": "tip_out_of_view",
                    "advisory": "Held tip projects outside stationary head camera view.",
                })
            cur_uv = np.asarray(proj0, dtype=np.float64)

        conv_tol = max(SERVO_MIN_TOL_PX, float(tol_px))
        err_before_px = float(np.linalg.norm(tgt_uv - cur_uv))
        if err_before_px <= conv_tol:
            return _AttrDict({
                "ok": True,
                "converged": True,
                "steps": 0,
                "cam": "head",
                "err_px_before": err_before_px,
                "err_px_after": err_before_px,
                "disp_mm": 0.0,
                "method": "already_converged",
                "reason": "",
            })

        other_arm = "right" if arm == "left" else "left"
        q_hold_other = self._latched_q(other_arm, snap)
        g_l = self._latched_g("left", snap)
        g_r = self._latched_g("right", snap)

        flange0 = snap.arms[arm].flange[:3, 3].copy()
        rot_lock = T_fl0[:3, :3].copy()
        q_seed = q_now0.copy()
        rad_lim = SERVO_DEFAULT_RADIUS_M if max_radius_m is None else max(POS_TOL_M, float(max_radius_m))
        budget = max(1, int(max_steps))

        p_tip_est = T_fl0[:3, 3] + T_fl0[:3, :3] @ tip_loc
        d_est = max(MIN_RAY_DEPTH_M, float(depth_m) if depth_m is not None else float(np.dot(p_tip_est - cm.position, cm.axis)))

        cotracker = self.perceive.cotracker
        use_ct = bool(cotracker.available())
        ct_sid: str | None = None
        method = "fk_fallback"
        if use_ct:
            self._servo_seq += 1
            cand_sid = f"srv_{os.getpid()}_{self._servo_seq}"
            init_res = cotracker.init_session(cand_sid, snap.images["head"], [[float(cur_uv[0]), float(cur_uv[1])]])
            if init_res.get("ok"):
                ct_sid = cand_sid
                method = "cotracker3"

        steps_used = 0
        err_now_px = err_before_px
        stop_reason = ""
        try:
            while steps_used < budget:
                err_uv = tgt_uv - cur_uv
                err_now_px = float(np.linalg.norm(err_uv))
                if err_now_px <= conv_tol:
                    stop_reason = "converged"
                    break

                j_world = self._image_jacobian_world(cm, cur_uv, d_est)
                j2 = j_world[:, :2]
                jj2 = j2.T @ j2 + (SERVO_DAMP_PX * SERVO_DAMP_PX) * np.eye(2, dtype=np.float64)
                dx_xy = SERVO_GAIN * np.linalg.solve(jj2, j2.T @ err_uv)
                dx_w = np.array([float(dx_xy[0]), float(dx_xy[1]), 0.0], dtype=np.float64)
                dx_n = float(np.linalg.norm(dx_w))
                if dx_n > SERVO_MAX_STEP_M:
                    dx_w *= SERVO_MAX_STEP_M / dx_n

                flange_meas = snap.arms[arm].flange[:3, 3].copy()
                flange_tgt = flange_meas + dx_w
                rel = flange_tgt - flange0
                rel_n = float(np.linalg.norm(rel))
                if rel_n > rad_lim:
                    flange_tgt = flange0 + rel * (rad_lim / rel_n)
                    if float(np.linalg.norm(flange_tgt - flange_meas)) < 0.5 * POS_TOL_M:
                        stop_reason = "max_radius"
                        break

                T_fl_goal = np.eye(4, dtype=np.float64)
                T_fl_goal[:3, :3] = rot_lock
                T_fl_goal[:3, 3] = flange_tgt
                tip_z_goal = float((flange_tgt + rot_lock @ self.robot.tip_offset_xyz)[2])
                min_tip_z = self.robot.table_z + 0.5 * POS_TOL_M
                if tip_z_goal < min_tip_z:
                    T_fl_goal[2, 3] += min_tip_z - tip_z_goal

                q_cmd, ok_ik, pe_ik, _ = self.robot._run_ik_seed(
                    arm, T_fl_goal, q_seed, None, WAYPOINT_IK_ITERS, SERVO_IK_POS_TOL_M, SERVO_ROT_TOL_RAD
                )
                if not ok_ik and pe_ik > SERVO_MAX_STEP_M:
                    stop_reason = "ik_unreachable"
                    break

                q_step = self._step_joint_cmd(snap.arms[arm].joints, q_cmd)
                ql = q_step if arm == "left" else q_hold_other
                qr = q_step if arm == "right" else q_hold_other
                snap = self.runtime.act_and_step(ql, g_l, qr, g_r)
                steps_used += 1
                q_seed = q_cmd.copy()

                cm = self.robot.cameras_for(snap)["head"]
                if ct_sid is not None and "head" in snap.images:
                    st_res = cotracker.step_session(ct_sid, [snap.images["head"]], return_all=False)
                    pts_p = st_res.get("points") or []
                    scr_p = st_res.get("scores") or []
                    vis_p = st_res.get("visible") or []
                    if (
                        st_res.get("ok")
                        and pts_p
                        and (not scr_p or float(scr_p[0]) >= SERVO_CONF_MIN)
                        and (not vis_p or bool(vis_p[0]))
                    ):
                        cur_uv = np.asarray(pts_p[0], dtype=np.float64).reshape(2)
                    else:
                        T_fl_now = self.robot.fk(arm, snap.arms[arm].joints)
                        proj_n = cm.pixel(T_fl_now[:3, 3] + T_fl_now[:3, :3] @ tip_loc, in_frame=False)
                        if proj_n is not None:
                            cur_uv = np.asarray(proj_n, dtype=np.float64)
                else:
                    T_fl_now = self.robot.fk(arm, snap.arms[arm].joints)
                    proj_n = cm.pixel(T_fl_now[:3, 3] + T_fl_now[:3, :3] @ tip_loc, in_frame=False)
                    if proj_n is not None:
                        cur_uv = np.asarray(proj_n, dtype=np.float64)

                err_now_px = float(np.linalg.norm(tgt_uv - cur_uv))
                if err_now_px <= conv_tol:
                    stop_reason = "converged"
                    break
        finally:
            if ct_sid is not None:
                try:
                    cotracker.close_session(ct_sid)
                except Exception:
                    pass

        if not stop_reason:
            stop_reason = "max_steps"

        self._latch_end_q(arm, q_seed, snap.arms[arm].joints, stalled=False)
        if capture_views:
            self.runtime.queue_current_views(("head",), tag=f"servo_to_pixel_{arm}")

        disp_mm = float(np.linalg.norm(snap.arms[arm].flange[:3, 3] - flange0)) * M_TO_MM
        converged = bool(stop_reason == "converged" or err_now_px <= conv_tol)
        ok_servo = bool(converged or err_now_px < 0.5 * err_before_px)
        if ok_servo:
            self._unresolved_fault = None
        return _AttrDict({
            "ok": ok_servo,
            "converged": converged,
            "steps": int(steps_used),
            "cam": "head",
            "err_px_before": round(err_before_px, 2),
            "err_px_after": round(err_now_px, 2),
            "final_uv": [round(float(cur_uv[0]), 2), round(float(cur_uv[1]), 2)],
            "disp_mm": round(disp_mm, 2),
            "method": method,
            "reason": "" if ok_servo else stop_reason,
        })

    def visual_align(
        self,
        arm: str,
        target_uv: tuple[float, float] | list[float] | None = None,
        *,
        cam: str = "head",
        target_xyz: Any = None,
        frame: str = "grasp",
        tol_mm: float = VISUAL_ALIGN_TOL_MM,
        tol_px: float = VISUAL_ALIGN_TOL_PX,
        max_hops: int = VISUAL_ALIGN_MAX_HOPS,
        capture_views: bool = True,
    ) -> _AttrDict:
        """Closed-loop static-snapshot micro-hop lateral centering (< 1.5 mm / <= 3.5 px) via RoMaV2/SAM3/NCC."""
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if target_uv is None and target_xyz is None:
            return _AttrDict({"ok": False, "converged": False, "hops": 0, "steps": 0, "reason": "missing_target"})

        cam_req = str(cam or "head").strip().lower()
        cam_name = f"{arm}_wrist" if cam_req == "wrist" else cam_req
        snap = self.runtime.latest_snapshot()
        cams = self.robot.cameras_for(snap)
        if cam_name not in snap.images or cam_name not in cams:
            if "head" in snap.images and "head" in cams:
                cam_name = "head"
            else:
                return _AttrDict({"ok": False, "converged": False, "hops": 0, "steps": 0, "reason": "camera_unavailable"})

        frame_norm = str(frame or "grasp").strip().lower()
        offset_vec = (
            self._frame_offset("held", arm)
            if frame_norm == "held"
            else (
                self._held_tip_local.get(arm, self._frame_offset(frame_norm, arm))
                if frame_norm == "tip"
                else self._frame_offset(frame_norm, arm)
            )
        )
        q_cur0 = self._clamp_q(snap.arms[arm].joints)
        T_fl0 = self.robot.fk(arm, q_cur0)
        R_lock = T_fl0[:3, :3].copy()
        p_tcp0 = T_fl0[:3, 3] + R_lock @ offset_vec

        cm0 = cams[cam_name]
        if target_xyz is not None:
            p_tgt_est = np.asarray(target_xyz, dtype=np.float64).reshape(3)
            uv0_proj = cm0.pixel(p_tgt_est, in_frame=False)
            ref_uv = (float(uv0_proj[0]), float(uv0_proj[1])) if uv0_proj is not None else None
        else:
            ref_uv = (float(target_uv[0]), float(target_uv[1]))
            p_tgt_est = None
            if cam_name == "head":
                try:
                    loc = self.perceive.locate_3d(ref_uv, cam="head")
                    if loc.get("ok") and loc.get("xyz") is not None:
                        p_tgt_est = np.asarray(loc["xyz"], dtype=np.float64).reshape(3)
                except Exception:
                    pass
                wrist_cam = f"{arm}_wrist"
                if wrist_cam in snap.images and wrist_cam in cams:
                    try:
                        m_res = self.perceive.loma.match_pair(snap.images["head"], snap.images[wrist_cam], {"t": ref_uv})
                        w_uv = ((m_res.get("queries") or {}).get("t") or {}).get("uv")
                        if w_uv is not None:
                            ok_ep, pw_ep, _, gap_ep, _ = validate_stereo_rays(
                                cm0, ref_uv, cams[wrist_cam], (float(w_uv[0]), float(w_uv[1]))
                            )
                            if ok_ep and gap_ep <= ALIGN_MAX_EP_GAP_M:
                                p_tgt_est = pw_ep
                            cam_name = wrist_cam
                            cm0 = cams[wrist_cam]
                            ref_uv = (float(w_uv[0]), float(w_uv[1]))
                    except Exception:
                        pass
            if p_tgt_est is None:
                o_r, d_r = cm0.ray(ref_uv)
                z_plane = float(self.workspace_field.height_at(p_tcp0[0], p_tcp0[1]))
                if z_plane <= self.robot.table_z + POS_TOL_M:
                    z_plane = float(self.robot.table_z)
                den = float(d_r[2]) if abs(float(d_r[2])) > 1e-6 else -1e-6
                t_ray = (z_plane - float(o_r[2])) / den
                if t_ray <= MIN_RAY_DEPTH_M:
                    t_ray = max(MIN_RAY_DEPTH_M, float(np.linalg.norm(p_tcp0 - o_r)))
                p_tgt_est = o_r + t_ray * d_r

        ref_img = snap.images[cam_name].copy()
        other_arm = "right" if arm == "left" else "left"
        q_hold_other = self._latched_q(other_arm, snap)
        g_l = self._latched_g("left", snap)
        g_r = self._latched_g("right", snap)

        hops_budget = max(1, int(max_hops))
        steps_used = 0
        hops_done = 0
        err_mm_before = 0.0
        err_px_before = 0.0
        err_mm_now = 0.0
        err_px_now = 0.0
        converged = False
        stop_reason = ""
        cur_uv = ref_uv

        for hop in range(hops_budget + 1):
            cams = self.robot.cameras_for(snap)
            cm_now = cams[cam_name]
            p_tcp = self.robot.fk(arm, snap.arms[arm].joints, offset_local=offset_vec)[:3, 3]

            if hop > 0 and ref_uv is not None:
                matched_uv: tuple[float, float] | None = None
                pred_uv = cm_now.pixel(p_tgt_est, in_frame=False)
                if cam_name == "head":
                    matched_uv = (float(ref_uv[0]), float(ref_uv[1]))
                else:
                    try:
                        m_res = self.perceive.loma.match_pair(ref_img, snap.images[cam_name], {"t": ref_uv})
                        q_uv = ((m_res.get("queries") or {}).get("t") or {}).get("uv")
                        if q_uv is not None:
                            matched_uv = (float(q_uv[0]), float(q_uv[1]))
                    except Exception:
                        matched_uv = None
                    if matched_uv is None and pred_uv is not None:
                        ncc_res = track_patch_ncc(ref_img, snap.images[cam_name], pred_uv)
                        if ncc_res.get("ok") and ncc_res.get("confident"):
                            uv_n = ncc_res["uv"]
                            matched_uv = (float(uv_n[0]), float(uv_n[1]))
                    if matched_uv is None and pred_uv is not None:
                        try:
                            w_mask = self.perceive._robot_mask_for(self.robot, cam_name, cm_now, snap)
                            c_s = self.perceive._sam3_point_centroid(snap.images[cam_name], w_mask, pred_uv)
                            if c_s is not None:
                                matched_uv = c_s
                        except Exception:
                            pass
                if matched_uv is not None:
                    cur_uv = matched_uv
                    if cam_name != "head":
                        r0 = cm0.ray(ref_uv)
                        rk = cm_now.ray(cur_uv)
                        cos_p = max(-1.0, min(1.0, float(np.dot(r0[1], rk[1]))))
                        par_deg = math.degrees(math.acos(cos_p))
                        ok_ep, pw_ep, _, gap_ep, _ = validate_stereo_rays(cm0, ref_uv, cm_now, cur_uv)
                        if ok_ep and par_deg >= MIN_TRIANG_PARALLAX_DEG and gap_ep <= ALIGN_MAX_EP_GAP_M:
                            p_tgt_est = pw_ep
                        else:
                            den_k = float(rk[1][2]) if abs(float(rk[1][2])) > 1e-6 else -1e-6
                            t_k = (float(p_tgt_est[2]) - float(rk[0][2])) / den_k
                            if t_k > MIN_RAY_DEPTH_M:
                                p_tgt_est = rk[0] + t_k * rk[1]
                elif pred_uv is not None:
                    cur_uv = (float(pred_uv[0]), float(pred_uv[1]))

            err_xy = p_tgt_est[:2] - p_tcp[:2]
            err_mm_now = float(np.linalg.norm(err_xy)) * M_TO_MM
            p_tcp_at_z = np.array([p_tcp[0], p_tcp[1], p_tgt_est[2]], dtype=np.float64)
            uv_tcp = cm_now.pixel(p_tcp_at_z, in_frame=False)
            if cur_uv is not None and uv_tcp is not None:
                err_px_now = float(math.hypot(cur_uv[0] - uv_tcp[0], cur_uv[1] - uv_tcp[1]))
            else:
                depth_z = max(MIN_RAY_DEPTH_M, float(np.dot(p_tgt_est - cm_now.position, cm_now.axis)))
                err_px_now = float((cm_now.fx / depth_z) * np.linalg.norm(err_xy))

            if hop == 0:
                err_mm_before = err_mm_now
                err_px_before = err_px_now

            if err_mm_now <= float(tol_mm) or err_px_now <= float(tol_px):
                converged = True
                stop_reason = "converged"
                break
            if hop >= hops_budget:
                stop_reason = "max_hops"
                break

            step_xy = VISUAL_ALIGN_GAIN * err_xy
            step_n = float(np.linalg.norm(step_xy))
            if step_n > MAX_CART_STEP_M:
                step_xy *= MAX_CART_STEP_M / step_n
            p_next = np.array([p_tcp[0] + float(step_xy[0]), p_tcp[1] + float(step_xy[1]), p_tcp[2]], dtype=np.float64)
            T_next = np.eye(4, dtype=np.float64)
            T_next[:3, :3] = R_lock
            T_next[:3, 3] = p_next
            q_cur_h = self._clamp_q(snap.arms[arm].joints)
            q_next, ok_ik, pe_ik, _ = self.robot._run_ik_seed(
                arm, T_next, q_cur_h, offset_vec, WAYPOINT_IK_ITERS, POS_TOL_M, SERVO_ROT_TOL_RAD
            )
            if not ok_ik and pe_ik > MAX_CART_STEP_M:
                q_next, ok_ik, pe_ik, _ = self.robot.solve_ik_position_priority(
                    arm, p_next, R_lock, q_cur_h, offset_local=offset_vec, max_rot_rad=GRAZING_MIN_RAD
                )
            if not ok_ik and pe_ik > MAX_CART_STEP_M:
                stop_reason = "ik_unreachable"
                break

            for idx in range(1, MIN_AUTO_RAMP_STEPS + 1):
                s_h = _smoothstep(idx / MIN_AUTO_RAMP_STEPS)
                q_step = self._step_joint_cmd(snap.arms[arm].joints, (1.0 - s_h) * q_cur_h + s_h * q_next)
                ql = q_step if arm == "left" else q_hold_other
                qr = q_step if arm == "right" else q_hold_other
                snap = self.runtime.act_and_step(ql, g_l, qr, g_r)
                steps_used += 1
            for _ in range(STALL_SETTLE_STEPS):
                q_step = self._step_joint_cmd(snap.arms[arm].joints, q_next)
                ql = q_step if arm == "left" else q_hold_other
                qr = q_step if arm == "right" else q_hold_other
                snap = self.runtime.act_and_step(ql, g_l, qr, g_r)
                steps_used += 1
            hops_done += 1

        self._latch_end_q(arm, snap.arms[arm].joints, snap.arms[arm].joints, stalled=False)
        if capture_views:
            self.runtime.queue_current_views(("head", f"{arm}_wrist"), tag=f"visual_align_{arm}")
        ok_align = bool(converged or (err_mm_before > 0.0 and err_mm_now < 0.5 * err_mm_before))
        if ok_align:
            self._unresolved_fault = None
        return _AttrDict({
            "ok": ok_align,
            "converged": converged,
            "hops": int(hops_done),
            "steps": int(steps_used),
            "cam": cam_name,
            "err_mm_before": round(err_mm_before, 2),
            "err_mm_after": round(err_mm_now, 2),
            "err_px_before": round(err_px_before, 2),
            "err_px_after": round(err_px_now, 2),
            "target_xyz": [round(float(v), 5) for v in p_tgt_est],
            "reason": "" if ok_align else stop_reason,
        })

    def grip(
        self,
        arm: str,
        val: Any = None,
        steps: int = DEFAULT_GRIP_STEPS,
        capture_views: bool = False,
        gap_m: float | None = None,
    ) -> CADActReport:
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        if gap_m is not None:
            val_f = self.robot.opening_for_gap(gap_m)
        elif val is not None:
            val_f = _coerce_grip_val(val)
        else:
            raise ValueError("grip() requires either val or gap_m")
        snap = self.runtime.latest_snapshot()
        _, grasped_before = self._jaw_status(snap, arm)
        if val_f >= 0.5 and float(snap.arms[arm].gripper) < 1.0 - SETTLE_TOL_RAD:
            self.commit_witness.record(snap, arm, "pre_release", offset_local=self.robot.grasp_offset_xyz)
        n_steps = max(1, int(steps))
        snap, exec_steps, settled = self._step_grip_loop(snap, arm, val_f, n_steps)
        jaw_m, grasped = self._jaw_status(snap, arm)
        if val_f >= 0.5:
            self._expected_holding[arm] = False
            self._held_tip_local.pop(arm, None)
            self._held_far_local.pop(arm, None)
            self.workspace_field.clear_held_extent(arm)
            self._nominal_hold_jaw_m.pop(arm, None)
        elif grasped:
            p_gr = self.robot.fk(arm, snap.arms[arm].joints, offset_local=self.robot.grasp_offset_xyz)[:3, 3]
            self.workspace_field.capture_held_extent(arm, p_gr, jaw_gap_m=jaw_m)
            self._expected_holding[arm] = True
            self._nominal_hold_jaw_m[arm] = float(jaw_m)
        if capture_views:
            self.runtime.queue_current_views(("head", f"{arm}_wrist"), tag=f"cad_grip_{arm}")
        self._unresolved_fault = None
        if (not grasped_before) and grasped:
            held_trans = "acquired"
        elif grasped_before and (not grasped):
            held_trans = "released"
        elif grasped:
            held_trans = "holding"
        else:
            held_trans = "none"
        rep = CADActReport(
            ok=True,
            steps=exec_steps,
            final_err_mm=0.0,
            jaw_gap_m=jaw_m,
            grasped=grasped,
            settled=settled,
            held_transition=held_trans,
            planner_used="grip",
        )
        self.last_report = rep
        return rep

    def wait(self, steps: int = DEFAULT_GRIP_STEPS, capture_views: bool = False) -> CADActReport:
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        n_steps = max(1, int(steps))
        snap = self.runtime.latest_snapshot()
        q_l = self._latched_q("left", snap)
        q_r = self._latched_q("right", snap)
        g_l = self._latched_g("left", snap)
        g_r = self._latched_g("right", snap)
        for _ in range(n_steps):
            snap = self.runtime.act_and_step(q_l, g_l, q_r, g_r)
        jl, gl = self._jaw_status(snap, "left")
        jr, gr = self._jaw_status(snap, "right")
        if capture_views:
            self.runtime.queue_current_views(("head",), tag="cad_wait")
        rep = CADActReport(
            ok=True,
            steps=n_steps,
            final_err_mm=0.0,
            jaw_gap_m=min(jl, jr),
            grasped=bool(gl or gr),
            settled=True,
        )
        self.last_report = rep
        return rep

    def handoff(
        self,
        from_arm: str,
        to_arm: str,
        steps: int = DEFAULT_GRIP_STEPS,
        capture_views: bool = True,
    ) -> CADActReport:
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        if from_arm not in ARMS or to_arm not in ARMS or from_arm == to_arm:
            raise ValueError(f"Invalid handoff arms: from_arm={from_arm!r}, to_arm={to_arm!r}")
        n_steps = max(1, int(steps))
        snap = self.runtime.latest_snapshot()
        _, from_held_before = self._jaw_status(snap, from_arm)
        snap, close_steps, close_settled = self._step_grip_loop(
            snap, to_arm, 0.0, max(n_steps, DEFAULT_GRIP_STEPS + 2 * STALL_SETTLE_STEPS)
        )
        jaw_m, grasped = self._jaw_status(snap, to_arm)
        if not grasped:
            if capture_views:
                self.runtime.queue_current_views(("head", f"{to_arm}_wrist", f"{from_arm}_wrist"), tag="cad_handoff_miss")
            rep = CADActReport(
                ok=False,
                steps=close_steps,
                final_err_mm=0.0,
                jaw_gap_m=jaw_m,
                grasped=False,
                settled=close_settled,
                reason="handoff_not_grasped",
                held_transition="holding" if from_held_before else "none",
                planner_used="handoff",
            )
            self.last_report = rep
            return rep
        self.commit_witness.record(snap, from_arm, "pre_release_handoff", offset_local=self.robot.grasp_offset_xyz)
        snap, open_steps, open_settled = self._step_grip_loop(snap, from_arm, 1.0, n_steps)
        self.workspace_field.clear_held_extent(from_arm)
        self._expected_holding[from_arm] = False
        self._held_tip_local.pop(from_arm, None)
        self._held_far_local.pop(from_arm, None)
        self._nominal_hold_jaw_m.pop(from_arm, None)
        p_gr_to = self.robot.fk(to_arm, snap.arms[to_arm].joints, offset_local=self.robot.grasp_offset_xyz)[:3, 3]
        self.workspace_field.capture_held_extent(to_arm, p_gr_to, jaw_gap_m=jaw_m)
        self._expected_holding[to_arm] = True
        self._nominal_hold_jaw_m[to_arm] = float(jaw_m)
        total_steps = close_steps + open_steps
        if capture_views:
            self.runtime.queue_current_views(("head", f"{to_arm}_wrist", f"{from_arm}_wrist"), tag="cad_handoff_ok")
        self._unresolved_fault = None
        rep = CADActReport(
            ok=True,
            steps=total_steps,
            final_err_mm=0.0,
            jaw_gap_m=jaw_m,
            grasped=True,
            settled=open_settled,
            held_transition="holding",
            planner_used="handoff",
        )
        self.last_report = rep
        return rep

    def home(
        self,
        arms: tuple[str, ...] | str = ("left", "right"),
        steps: int | None = None,
        grip: Any = None,
        capture_views: bool = False,
    ) -> CADActReport:
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        arm_set = (arms,) if isinstance(arms, str) else tuple(arms)
        active = [a for a in ARMS if a in arm_set]
        snap = self.runtime.latest_snapshot()
        q_cur = np.concatenate([self._clamp_q(snap.arms["left"].joints), self._clamp_q(snap.arms["right"].joints)])
        q_tgt = self._q_home.copy() if self._q_home is not None else np.zeros(12, dtype=np.float64)
        g_cmd = None if grip is None else float(_coerce_grip_val(grip))
        if g_cmd is not None:
            for a in active:
                self._g_cmd[a] = g_cmd
                if g_cmd >= 0.5:
                    self._expected_holding[a] = False
                    self._held_tip_local.pop(a, None)
                    self._held_far_local.pop(a, None)
                    self.workspace_field.clear_held_extent(a)
                    self._nominal_hold_jaw_m.pop(a, None)
        g_l = self._latched_g("left", snap)
        g_r = self._latched_g("right", snap)
        g_cmd_map = {
            "left": g_cmd if (g_cmd is not None and "left" in arm_set) else None,
            "right": g_cmd if (g_cmd is not None and "right" in arm_set) else None,
        }

        pre_steps = 0
        q_lift_tgt = q_cur.copy()
        need_lift = False
        for a in active:
            sl = slice(0, 6) if a == "left" else slice(6, 12)
            T_c = self.robot.fk(a, q_cur[sl])
            z_h = float(self.robot.fk(a, q_tgt[sl])[2, 3])
            if float(T_c[2, 3]) < z_h - 2.0 * MAX_CART_STEP_M:
                T_up = T_c.copy()
                T_up[2, 3] = z_h
                q_up, _, pe_up, _ = self.robot._run_ik_seed(
                    a, T_up, q_cur[sl], None, WAYPOINT_IK_ITERS, POS_TOL_M * 4.0, math.pi / 6
                )
                if pe_up <= MAX_CART_STEP_M:
                    q_lift_tgt[sl] = self._clamp_q(q_up)
                    need_lift = True
        if need_lift:
            q_hold_l0 = self._latched_q("left", snap)
            q_hold_r0 = self._latched_q("right", snap)
            lift_n = MIN_AUTO_RAMP_STEPS + 1
            for l_idx in range(1, lift_n + 1):
                s_l = _smoothstep(l_idx / lift_n)
                q_d = (1.0 - s_l) * q_cur + s_l * q_lift_tgt
                ql0 = self._step_joint_cmd(snap.arms["left"].joints, q_d[:6]) if "left" in arm_set else q_hold_l0
                qr0 = self._step_joint_cmd(snap.arms["right"].joints, q_d[6:]) if "right" in arm_set else q_hold_r0
                snap = self.runtime.act_and_step(ql0, g_l, qr0, g_r)
                pre_steps += 1
            q_cur = np.concatenate([self._clamp_q(snap.arms["left"].joints), self._clamp_q(snap.arms["right"].joints)])

        max_dq = max(
            (float(np.max(np.abs(q_tgt[(0 if a == "left" else 6):(6 if a == "left" else 12)] - q_cur[(0 if a == "left" else 6):(6 if a == "left" else 12)]))) for a in active),
            default=0.0,
        )
        cart_dist_m = max(
            (
                float(np.linalg.norm(
                    self.robot.fk(a, q_tgt[(0 if a == "left" else 6):(6 if a == "left" else 12)])[:3, 3]
                    - self.robot.fk(a, q_cur[(0 if a == "left" else 6):(6 if a == "left" else 12)])[:3, 3]
                ))
                for a in active
            ),
            default=0.0,
        )
        j_home = max(1, int(math.ceil(max_dq / (0.5 * STEP_JOINT_CLAMP_RAD))))
        auto_home_total = j_home + DEFAULT_GRIP_STEPS
        if max_dq <= SETTLE_TOL_RAD and cart_dist_m <= POS_TOL_M:
            ramp_n = 1
            total_n = 2 if steps is None else min(2, max(1, int(steps)))
            max_n = total_n
        elif steps is None:
            ramp_n = j_home
            total_n = auto_home_total
            max_n = auto_home_total
        else:
            req = max(1, int(steps))
            hold_n = min(AUTO_SETTLE_STEPS, req // 4)
            ramp_n = min(max(1, req - hold_n), j_home)
            total_n = req
            max_n = max(req, auto_home_total)

        executed = pre_steps
        settled = False
        still_ticks = 0
        q_hold_l = self._latched_q("left", snap)
        q_hold_r = self._latched_q("right", snap)
        for idx in range(1, max_n + 1):
            snap_prev = snap
            q_prev_l, q_prev_r = snap.arms["left"].joints.copy(), snap.arms["right"].joints.copy()
            frac = _smoothstep(min(1.0, idx / ramp_n))
            q_des = (1.0 - frac) * q_cur + frac * q_tgt
            ql = self._step_joint_cmd(q_prev_l, q_des[:6]) if "left" in arm_set else q_hold_l
            qr = self._step_joint_cmd(q_prev_r, q_des[6:]) if "right" in arm_set else q_hold_r
            snap = self.runtime.act_and_step(ql, g_l, qr, g_r)
            executed += 1
            if active:
                arm_still = all(
                    float(np.max(np.abs(snap.arms[a].joints - (q_prev_l if a == "left" else q_prev_r)))) <= SETTLE_STILL_RAD
                    for a in active
                )
                q_converged = all(
                    float(np.max(np.abs(q_tgt[(0 if a == "left" else 6):(6 if a == "left" else 12)] - snap.arms[a].joints))) <= SETTLE_TOL_RAD
                    for a in active
                )
                grips_ok = all(self._grip_is_settled(snap_prev, snap, a, g_cmd_map[a], idx + pre_steps) for a in active)
                if idx >= ramp_n and q_converged and grips_ok:
                    settled = True
                    break
                if idx > ramp_n and arm_still and grips_ok:
                    still_ticks += 1
                    if still_ticks >= STALL_SETTLE_STEPS or idx >= total_n:
                        settled = False
                        break
                elif idx >= total_n and arm_still and grips_ok:
                    settled = False
                    break
                else:
                    still_ticks = 0
            elif idx >= total_n:
                settled = True
                break

        for a in active:
            sl = slice(0, 6) if a == "left" else slice(6, 12)
            self._latch_end_q(a, q_tgt[sl], snap.arms[a].joints)
        max_err_mm = 0.0
        for a in active:
            sl = slice(0, 6) if a == "left" else slice(6, 12)
            p_end = self.robot.fk(a, snap.arms[a].joints)[:3, 3]
            p_tgt = self.robot.fk(a, q_tgt[sl])[:3, 3]
            max_err_mm = max(max_err_mm, float(np.linalg.norm(p_end - p_tgt)) * M_TO_MM)
        jaw_m, grasped = self._combined_jaw_status(snap, active)
        if capture_views:
            self.runtime.queue_current_views(("head",), tag="cad_home")
        self._unresolved_fault = None
        rep = CADActReport(ok=True, steps=executed, final_err_mm=max_err_mm, jaw_gap_m=jaw_m, grasped=grasped, settled=settled)
        self.last_report = rep
        return rep
