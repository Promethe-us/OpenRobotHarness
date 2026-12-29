"""Single-chunk-per-dispatch 30 Hz multi-embodiment SE(3) + effector + WBC controller."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterator, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from rc.corobot import validate_result

from ..core_hw.state import ARMS, Snapshot
from ..core_hw.urdf_spec import RobotSpec
from .dex_control import MAX_HAND_PATH_TICKS, PadGeometry, PadGeometryUnavailable, command_limits
from .held_face import held_face, face_shift
from .mobile_support import MobileSupport
from .jaw_geometry import open_pad_reach, pad_projection
try:
    from .jaw_geometry import nominal_open_pad_reach
except ImportError:  # pragma: no cover - parallel build fallback
    nominal_open_pad_reach = None
from .motion_estimate import predict_motion
from .opposition import center_pinch, opposition_drift, pad_contact, plan_opposition
from .support_shift import plane_change
from .transfer import level_transfer
from .tx_guard import MotionLedger, _append_dex_spheres, arm_obb_signed_gap, arm_scene_signed_gap
from .workspace_field import FIELD_RES_M, _is_blank_rgb

CTRL_HZ = 30
MAX_JOINT_STEP_RAD = 0.105  # Smooth joint slew limit avoiding high-jerk slip at 60 Hz physics
MUJOCO_ARM_SLEW_CAP_RAD = 0.10  # Per-row arm slew cap on MuJoCo runtime
MIN_MOVE_TICKS = 4
MAX_MOVE_TICKS = 80
MAX_CHAIN_TICKS = 220
DEFAULT_SETTLE_TICKS = 4
DEFAULT_GRIP_TICKS = 14
DEFAULT_GRIP_CLOSE_TICKS = 16
DEFAULT_GRIP_OPEN_TICKS = 8


def _split_trial(strokes: list[np.ndarray], length: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """End the test on the first stroke. Keep the exact split point on both sides."""
    first = strokes[0]
    dist = np.cumsum(np.linalg.norm(np.diff(first, axis=0), axis=1))
    if not len(dist) or dist[-1] <= length + 1e-6:
        return strokes[:1], strokes[1:]
    j = int(np.searchsorted(dist, length))
    if abs(dist[j] - length) <= 1e-6:
        return [first[:j+2]], [first[j+1:], *strokes[1:]]
    start = dist[j-1] if j else 0.
    mid = first[j] + (first[j+1] - first[j]) * ((length - start) / (dist[j] - start))
    return [np.vstack([first[:j+1], mid])], [np.vstack([mid, first[j+1:]]), *strokes[1:]]


def _simplify_polyline_3d(pts: np.ndarray, tol_m: float = 0.0012) -> np.ndarray:
    """Iterative Ramer-Douglas-Peucker simplification preserving curves/reversals within `tol_m`."""
    n = int(pts.shape[0])
    if n <= 2 or tol_m <= 0.0:
        return pts
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        s, e = stack.pop()
        if e - s <= 1:
            continue
        p0 = pts[s]
        v = pts[e] - p0
        chord_len = float(np.linalg.norm(v))
        sub = pts[s + 1 : e] - p0
        if chord_len < 1e-9:
            dists = np.linalg.norm(sub, axis=1)
        else:
            u = v / chord_len
            t = np.clip(sub @ u, 0.0, chord_len)
            proj = t[:, None] * u[None, :]
            dists = np.linalg.norm(sub - proj, axis=1)
        rel_idx = int(np.argmax(dists))
        if float(dists[rel_idx]) > tol_m:
            mid = s + 1 + rel_idx
            keep[mid] = True
            stack.append((s, mid))
            stack.append((mid, e))
    return pts[keep]


def _smooth_s(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _waist_ramp_ticks(angle: float, holding: bool, gentle: bool) -> int:
    # The peak derivative of the quintic ramp is 1.875 at the midpoint.
    peak_step = (0.032 if gentle else 0.040) if holding else 0.060
    return math.ceil(1.875 * angle / peak_step)


def _estimate_chassis_ticks(
    dx_m: float,
    dy_m: float,
    dyaw_rad: float,
    *,
    high_waist_delta: bool = False,
    gentle: bool = False,
    holding: bool = False,
    holding_both: bool = False,
) -> int:
    """Budget one anchored pose command, including steering and braking.

    The base servo can reach 1 m/s and 1.57 rad/s. Keep the *average* below
    half those rates, with more slack for loads and large changes of posture.
    The servo has one deadline for the entire chunk, including settling rows.
    """
    trans_m = math.hypot(float(dx_m), float(dy_m))
    rot_r = abs(float(dyaw_rad))
    if holding_both:
        v_lin, v_rot, brake_pad = (0.25, 0.36, 22) if gentle else (0.30, 0.44, 20)
    elif holding:
        v_lin, v_rot, brake_pad = (0.30, 0.44, 20) if gentle else (0.36, 0.54, 18)
    elif gentle or high_waist_delta:
        v_lin, v_rot, brake_pad = (0.34, 0.50, 18) if gentle else (0.40, 0.62, 17)
    else:
        v_lin, v_rot, brake_pad = 0.48, 0.75, 15
    t_trans = trans_m / v_lin
    t_rot = rot_r / v_rot
    t_need = max(t_trans, t_rot, 0.40)
    if trans_m > 0.03 and rot_r > 0.08:
        t_need += 0.5 * min(t_trans, t_rot)
    ticks = int(math.ceil(t_need * CTRL_HZ)) + brake_pad
    return max(20, min(MAX_CHAIN_TICKS, ticks))


def _effective_max_ticks(snap: Snapshot | None, limit: int = MAX_CHAIN_TICKS) -> int:
    mc = getattr(snap, "max_chunk_size", None) if snap is not None else None
    if isinstance(mc, (int, np.integer)) and int(mc) > 0:
        return min(int(limit), int(mc))
    return int(limit)


@dataclass(frozen=True)
class _PalmLoad:
    seq: int
    inset: float
    toe: dict[str, float]
    initial_span: float


@dataclass
class CADActReport:
    ok: bool = True
    steps: int = 0
    dispatches: int = 0
    final_err_mm: float = 0.0
    residual_err_mm: float = 0.0
    rot_err_deg: float = 0.0
    jaw_gap_m: float = 0.0
    grasped: bool = False
    settled: bool = True
    held_transition: str = "none"
    planner_used: str = ""
    reason: str = ""
    advisory: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def pose_errors(self) -> dict[str, Any]:
        return dict(self.extra.get("pose_errors") or {})

    @property
    def message(self) -> str:
        """Backward-compatible alias for reason/advisory text."""
        return self.reason or self.advisory

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "steps": self.steps,
            "dispatches": self.dispatches,
            "final_err_mm": self.final_err_mm,
            "residual_err_mm": self.residual_err_mm,
            "rot_err_deg": self.rot_err_deg,
            "jaw_gap_m": self.jaw_gap_m,
            "grasped": self.grasped,
            "settled": self.settled,
            "held_transition": self.held_transition,
            "planner_used": self.planner_used,
            "reason": self.reason,
            "advisory": self.advisory,
            **self.extra,
        }


class CADMotionFault(RuntimeError):
    def __init__(self, report: CADActReport):
        self.report = report
        super().__init__(report.reason or "CAD motion fault")


class _LinearIKFailed(RuntimeError):
    """Raised internally when explicit `linear=True` cannot be solved without joint-space fallback."""


class CADActionEngine:
    """Compiles high-level CAD motions into validated 30 Hz CoRobot chunks (1 call = 1 dispatch)."""

    def __init__(self, robot: RobotSpec, perceive: Any, runtime: Any = None):
        self.robot = robot
        self.perceive = perceive
        self.runtime = runtime
        self.ledger = MotionLedger()
        self._open_pads: dict[str, float] = {}
        self._q_home: dict[str, np.ndarray] = {}
        self._latched_q_cmd: dict[str, np.ndarray] = {}
        self._latched_eff_cmd: dict[str, np.ndarray] = {}
        self._paired_lift: _PalmLoad | None = None
        self._stationary_squeeze: _PalmLoad | None = None
        self._opposed_rise: tuple[int, _PalmLoad] | None = None
        self._last_submit_seq: int = -1
        self._last_submit_flange: dict[str, np.ndarray] = {}
        self._last_submit_eff: dict[str, np.ndarray] = {}
        self._last_hand_state_seq: int = -1
        self._last_hand_state_joints: dict[str, np.ndarray] = {}
        self._last_hand_state_flange: dict[str, np.ndarray] = {}
        self._last_hand_state_eff: dict[str, np.ndarray] = {}
        self._held_tip_local: dict[str, np.ndarray] = {}
        self._expected_holding: dict[str, bool] = {"left": False, "right": False}
        self._rigid_transfer: dict[str, tuple[int, int]] = {}
        self._loaded_jaw: dict[str, tuple[float, float]] = {}  # command fraction, measured gap (m)
        self._gap_samples: dict[str, tuple[float, ...]] = {}
        self._loaded_descent: set[str] = set()
        self._steady_empty: set[str] = set()
        self._history_interval: int = 0
        self._history_last_n: int = 3
        self._dispatches_total = 0
        self._has_non_wait_motion: bool = False
        self._stationary_steps_since_motion: int = 0
        self._last_contact_stall: dict[str, float] = {}
        self._last_free_err: dict[str, np.ndarray] = {
            "left": np.zeros(3, dtype=np.float64),
            "right": np.zeros(3, dtype=np.float64),
        }
        self._cum_chassis_cmd = np.zeros(3, dtype=np.float64)
        self._mobile_support: MobileSupport | None = None
        self._last_articulation_lockup: bool = False
        self._waist_ever_actuated: bool = False
        self._face_anchor: dict[str, dict[str, Any]] = {}
        self._pad_contact: dict[str, dict[str, Any]] = {}
        self._last_grip_diag: dict[str, dict[str, Any]] = {}
        self._pad_geometry = PadGeometry(robot)
        self._plane_change: dict[str, Any] | None = None
        self._last_history_diag: dict[str, Any] = {}
        self._recent_follow_confirmed: dict[str, int] = {}
        self.last_report: CADActReport | None = None
        self._last_execution: CADActReport | None = None

    def set_history_capture(self, interval: int = 0, last_n: int = 3) -> dict[str, int]:
        """Configure CoRobot mid-chunk RGB history capture (`interval=0` disables)."""
        self._history_interval = max(0, int(interval))
        self._history_last_n = max(1, min(6, int(last_n)))
        return {"interval": self._history_interval, "last_n": self._history_last_n}

    def bind_runtime(self, runtime: Any) -> None:
        self._paired_lift = None
        self._stationary_squeeze = None
        self._opposed_rise = None
        self._last_submit_seq = -1
        self._last_submit_flange = {}
        self._last_submit_eff = {}
        self._last_hand_state_seq = -1
        self._last_hand_state_joints = {}
        self._last_hand_state_flange = {}
        self._last_hand_state_eff = {}
        self.runtime = runtime
        self._face_anchor.clear()
        self._pad_contact.clear()
        self._rigid_transfer.clear()
        self._loaded_jaw.clear()
        self._gap_samples.clear()
        self._loaded_descent.clear()
        self._steady_empty.clear()
        self._open_pads.clear()
        self._recent_follow_confirmed.clear()
        if runtime is not None:
            snap = runtime.latest_snapshot()
            self.robot.update_reference_joints(snap)
            for arm in ARMS:
                reach = open_pad_reach(self.robot, snap, arm)
                if reach is not None:
                    self._open_pads[arm] = reach
                self._q_home[arm] = self.robot.clamp_q(arm, snap.arms[arm].joints)
                self._latched_q_cmd[arm] = self._q_home[arm].copy()
                self._latched_eff_cmd[arm] = snap.arms[arm].raw_effector.copy()

    def _latched_q(self, arm: str, snap: Snapshot) -> np.ndarray:
        if arm in self._latched_q_cmd:
            return self._latched_q_cmd[arm].copy()
        return self.robot.clamp_q(arm, snap.arms[arm].joints)

    def _stationary_q(self, arm: str, snap: Snapshot) -> np.ndarray:
        """Hold idle arm without fighting external contact compliance or gravity sag (> 0.025 rad)."""
        q_meas = self.robot.clamp_q(arm, snap.arms[arm].joints)
        if arm in self._latched_q_cmd:
            if float(np.max(np.abs(self._latched_q_cmd[arm] - q_meas))) <= 0.025:
                return self._latched_q_cmd[arm].copy()
        return q_meas

    def _is_mujoco(self, snap: Snapshot | None = None) -> bool:
        s = snap
        if s is None and self.runtime is not None:
            try:
                s = self.runtime.latest_snapshot()
            except Exception:
                s = None
        return str(getattr(s, "runtime", "")).strip().lower() == "mujoco"

    def _substep_retiming(self, snap: Snapshot | None = None) -> tuple[bool, float]:
        s = snap
        if s is None and self.runtime is not None:
            try:
                s = self.runtime.latest_snapshot()
            except Exception:
                s = None
        is_mj = self._is_mujoco(s)
        has_sub = bool(getattr(s, "substep_quintic", False))
        is_rt = has_sub or is_mj
        raw_ats = getattr(s, "action_time_scale", 2.0 if is_rt else 1.0)
        try:
            ats = float(raw_ats)
        except (TypeError, ValueError):
            ats = 2.0 if is_rt else 1.0
        if is_mj and (not has_sub) and ats <= 1.0:
            ats = 2.0
        return is_rt, max(1.0, ats)

    def _resolve_clr_thresh(self, min_clearance_m: float | None = None, *, default_non_dex: float = -0.010) -> float:
        is_dex = bool(self.robot.cfg_spec.is_dex_hand)
        if min_clearance_m is not None:
            return max(0.002, float(min_clearance_m)) if is_dex else float(min_clearance_m)
        return 0.008 if is_dex else float(default_non_dex)

    def _resolve_speed_scale(
        self,
        speed_scale: float | None,
        *,
        gentle: bool = False,
        dynamic: bool = False,
        snap: Snapshot | None = None,
    ) -> float:
        if speed_scale is not None:
            spd = float(speed_scale)
        elif dynamic:
            spd = 2.4
        elif gentle:
            spd = 0.72
        else:
            spd = 1.35 if self._is_mujoco(snap) else 1.0
        return max(0.2, min(3.0, spd))

    def _settle_ticks(self, *, dynamic: bool = False, snap: Snapshot | None = None) -> int:
        if self._substep_retiming(snap)[0]:
            return 1
        return 2 if dynamic else DEFAULT_SETTLE_TICKS

    def _waist_reach_hint(self, snap: Snapshot | None) -> str:
        if (
            self.robot.cfg_spec.waist_dim > 0
            and snap is not None
            and snap.waist.size > 0
            and getattr(snap, "allow_waist", True)
        ):
            if self.robot.cfg_spec.chassis_dim > 0 and getattr(snap, "allow_chassis", False):
                return "; adjust torso via cad.set_torso(height_dz=..., pitch_deg=...) or move_whole_body(dx_m=...)"
            return "; adjust torso via cad.set_torso(height_dz=..., pitch_deg=...) to shift reach"
        return ""

    def _check_inter_arm_clearance(
        self,
        q_l: np.ndarray,
        g_l: float,
        q_r: np.ndarray,
        g_r: float,
        *,
        snap: Snapshot | None = None,
        min_clearance_m: float | None = None,
        q_hand_left: np.ndarray | None = None,
        q_hand_right: np.ndarray | None = None,
        witness: dict | None = None,
    ) -> tuple[bool, float]:
        """Check URDF sphere-chain clearance between arms; stricter for dexterous hands."""
        snap_eff = snap
        if snap_eff is None and self.runtime is not None:
            try:
                snap_eff = self.runtime.latest_snapshot()
            except Exception:
                snap_eff = None
        if q_hand_left is not None:
            qh_l = q_hand_left
        elif snap_eff is not None:
            qh_l = snap_eff.arms["left"].raw_effector
        else:
            qh_l = self._latched_eff_cmd.get("left")
        if q_hand_right is not None:
            qh_r = q_hand_right
        elif snap_eff is not None:
            qh_r = snap_eff.arms["right"].raw_effector
        else:
            qh_r = self._latched_eff_cmd.get("right")
        ws = getattr(self.perceive, "workspace_field", None)
        pad_l = ws.get_held_extent("left")[1] if ws is not None else 0.0
        pad_r = ws.get_held_extent("right")[1] if ws is not None else 0.0
        gap = arm_obb_signed_gap(
            self.robot,
            q_l,
            g_l,
            q_r,
            g_r,
            include_fingers=bool(self.robot.cfg_spec.is_dex_hand),
            q_hand_left=qh_l,
            q_hand_right=qh_r,
            held_pad_l_m=pad_l,
            held_pad_r_m=pad_r,
            witness=witness,
        )
        thresh = self._resolve_clr_thresh(min_clearance_m, default_non_dex=-0.005)
        return bool(gap >= thresh), gap

    def _check_effector_inter_arm_clearance(
        self,
        arm: str,
        q_l: np.ndarray,
        q_r: np.ndarray,
        eff_traj: np.ndarray,
        eff_other: np.ndarray,
        snap: Snapshot,
        *,
        min_clearance_m: float | None = None,
    ) -> tuple[bool, float]:
        """Verify dexterous finger sweep across an effector trajectory against the opposite arm/hand."""
        if not self.robot.cfg_spec.is_dex_hand:
            return True, 1.0
        el = eff_traj if arm == "left" else eff_other
        er = eff_other if arm == "left" else eff_traj
        m = int(el.shape[0])
        if m <= 0 or er.shape[0] <= 0:
            return True, 1.0
        idxs = sorted(set(np.round(np.linspace(0, m - 1, min(5, m))).astype(int).tolist()))
        gl = float(snap.arms["left"].grip)
        gr = float(snap.arms["right"].grip)
        start_ok, start_gap = self._check_inter_arm_clearance(
            q_l,
            gl,
            q_r,
            gr,
            snap=snap,
            min_clearance_m=min_clearance_m,
            q_hand_left=el[0],
            q_hand_right=er[0],
        )
        min_gap = float(start_gap)
        prev_gap = float(start_gap)
        for i in idxs:
            ok_i, gap_i = self._check_inter_arm_clearance(
                q_l,
                gl,
                q_r,
                gr,
                snap=snap,
                min_clearance_m=min_clearance_m,
                q_hand_left=el[min(i, el.shape[0] - 1)],
                q_hand_right=er[min(i, er.shape[0] - 1)],
            )
            min_gap = min(min_gap, float(gap_i))
            if not ok_i:
                if not start_ok and (i == 0 or (float(gap_i) > prev_gap + 0.001 and float(gap_i) > float(start_gap))):
                    prev_gap = float(gap_i)
                    continue
                return False, float(gap_i)
            prev_gap = float(gap_i)
        return True, float(min_gap)

    def _check_segment_inter_arm_clearance(
        self,
        seg_l: np.ndarray,
        seg_r: np.ndarray,
        g_l: float,
        g_r: float,
        *,
        snap: Snapshot | None = None,
        min_clearance_m: float | None = None,
        n_samples: int = 12,
        eff_l_traj: np.ndarray | None = None,
        eff_r_traj: np.ndarray | None = None,
        witness: dict | None = None,
    ) -> tuple[bool, float]:
        """Verify inter-arm and dexterous-hand clearance across sampled ticks along a bimanual segment."""
        sl = np.asarray(seg_l, dtype=np.float64).reshape(-1, self.robot.arm_dof)
        sr = np.asarray(seg_r, dtype=np.float64).reshape(-1, self.robot.arm_dof)
        m = max(int(sl.shape[0]), int(sr.shape[0]))
        if m <= 0 or sl.shape[0] == 0 or sr.shape[0] == 0:
            return True, 1.0
        el = (
            np.asarray(eff_l_traj, dtype=np.float64).reshape(-1, self.robot.eff_dim)
            if eff_l_traj is not None
            else None
        )
        er = (
            np.asarray(eff_r_traj, dtype=np.float64).reshape(-1, self.robot.eff_dim)
            if eff_r_traj is not None
            else None
        )
        if m <= n_samples:
            idxs = list(range(m))
        else:
            idxs = sorted(set(np.round(np.linspace(0, m - 1, max(3, int(n_samples)))).astype(int).tolist()))
        qhl0 = el[0] if (el is not None and el.shape[0] > 0) else None
        qhr0 = er[0] if (er is not None and er.shape[0] > 0) else None
        start_ok, start_gap = self._check_inter_arm_clearance(
            sl[0],
            g_l,
            sr[0],
            g_r,
            snap=snap,
            min_clearance_m=min_clearance_m,
            q_hand_left=qhl0,
            q_hand_right=qhr0,
        )
        min_gap = float(start_gap)
        prev_gap = float(start_gap)
        for i in idxs:
            ql = sl[min(i, sl.shape[0] - 1)]
            qr = sr[min(i, sr.shape[0] - 1)]
            qhli = el[min(i, el.shape[0] - 1)] if (el is not None and el.shape[0] > 0) else None
            qhri = er[min(i, er.shape[0] - 1)] if (er is not None and er.shape[0] > 0) else None
            ok_i, gap_i = self._check_inter_arm_clearance(
                ql,
                g_l,
                qr,
                g_r,
                snap=snap,
                min_clearance_m=min_clearance_m,
                q_hand_left=qhli,
                q_hand_right=qhri,
                witness=witness,
            )
            min_gap = min(min_gap, float(gap_i))
            if not ok_i:
                # Allow retreat trajectories that monotonically expand clearance out of an already-close state
                if not start_ok and (i == 0 or (float(gap_i) > prev_gap + 0.001 and float(gap_i) > float(start_gap))):
                    prev_gap = float(gap_i)
                    continue
                if witness is not None:
                    witness["tick"] = i + 1
                return False, float(gap_i)
            prev_gap = float(gap_i)
        return True, float(min_gap)

    def _check_single_arm_traj_clearance(
        self,
        arm: str,
        arm_traj: np.ndarray,
        q_other: np.ndarray,
        snap: Snapshot,
        min_clearance_m: float | None,
        *,
        eff_traj: np.ndarray | None = None,
        eff_other: np.ndarray | None = None,
        witness: dict | None = None,
    ) -> tuple[bool, float]:
        """Check sampled ticks along a single-arm chunk against the stationary opposite arm."""
        qo = np.asarray(q_other, dtype=np.float64).reshape(1, self.robot.arm_dof)
        seg_l = arm_traj if arm == "left" else qo
        seg_r = qo if arm == "left" else arm_traj
        et = (
            np.asarray(eff_traj, dtype=np.float64).reshape(-1, self.robot.eff_dim)
            if eff_traj is not None
            else None
        )
        eo = (
            np.asarray(eff_other, dtype=np.float64).reshape(-1, self.robot.eff_dim)
            if eff_other is not None
            else None
        )
        return self._check_segment_inter_arm_clearance(
            seg_l,
            seg_r,
            snap.arms["left"].grip,
            snap.arms["right"].grip,
            snap=snap,
            min_clearance_m=min_clearance_m,
            eff_l_traj=(et if arm == "left" else eo),
            eff_r_traj=(eo if arm == "left" else et),
            witness=witness,
        )

    def _sweep_samples(
        self, arm: str, arm_traj: np.ndarray, eff_traj: np.ndarray, snap: Snapshot,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Fill gaps between command ticks, including arcs made by wrist rotation."""
        q0, h0 = self._latched_q(arm, snap), self._latched_eff(arm, snap)
        T0 = self.robot.fk(arm, q0)
        for q, hand in zip(arm_traj, eff_traj):
            if np.array_equal(q, q0):
                h0 = hand
                continue
            T = self.robot.fk(arm, q)
            translation = np.linalg.norm(T[:3, 3] - T0[:3, 3])
            swing = self.robot.tip_reach * np.linalg.norm(T[:3, :3] - T0[:3, :3]) / math.sqrt(2)
            count = max(1, math.ceil((translation + swing) / FIELD_RES_M))
            for k in range(1, count):
                f = k / count
                qi = q0 + f * (q - q0)
                yield qi, h0 + f * (hand - h0), self.robot.fk(arm, qi)
            yield q, hand, T
            q0, h0, T0 = q, hand, T

    def _sweep_obstruction(
        self, arm: str, arm_traj: np.ndarray, eff_traj: np.ndarray, snap: Snapshot,
    ) -> str:
        """Check lateral transport against live 3D returns, exempting local contact and retreat."""
        ws = getattr(self.perceive, "workspace_field", None)
        if ws is None or not ws.has_live_surface(snap):
            return ""
        # Do not treat a stationary grasp/release in the middle of a chain as transit.
        dwell_changes = np.flatnonzero(
            (np.max(np.abs(np.diff(eff_traj, axis=0)), axis=1) > 1e-3)
            & (np.max(np.abs(np.diff(arm_traj, axis=0)), axis=1) < 1e-6)
        )
        anchors = [self._latched_q(arm, snap), arm_traj[-1]]
        anchors.extend(np.unique(arm_traj[dwell_changes], axis=0))
        ends = np.asarray([self.robot.fk(arm, q, offset_local=self.robot.grasp_offset_xyz)[:2, 3] for q in anchors])
        cone = max(ws.terminal_cone_radius_m, 0.05)
        spheres = []
        for q, hand, T in self._sweep_samples(arm, arm_traj, eff_traj, snap):
            grasp = T[:3, 3] + T[:3, :3] @ self.robot.grasp_offset_xyz
            if np.min(np.linalg.norm(ends - grasp[:2], axis=1)) <= cone:
                continue
            # Do not use the broad parallel-jaw proxy around an open hand: it fills
            # the empty space between fingers and rejects legitimate straddles.
            chain = self.robot.arm_chain_spheres(arm, q)
            spheres.extend((p, min(r, 0.035)) for p, r in chain[-6:-2])
            if self.robot.cfg_spec.is_dex_hand:
                spheres.extend(_append_dex_spheres([], self.robot, arm, q, hand))
            else:
                gap = self.robot.gap_for_open_frac(self.robot.wire_to_open_frac(arm, hand))
                half = (0.5 * gap + 0.006) * (T[:3, :3] @ self.robot.u_jaw)
                for side in (-1, 1):
                    spheres.append((grasp + side * half, 0.013))
                    spheres.append((grasp + side * half - 0.025 * (T[:3, :3] @ self.robot.u_fwd), 0.013))
        hit = ws.surface_crossing(spheres)
        if hit is None:
            return ""
        gap, xyz = hit
        return (f"SCENE_TRANSIT_BLOCKED(arm={arm}, gap={gap*1000:.1f}mm, at={xyz.round(3).tolist()}); "
                "lift above the obstruction or split intended contact into short, observed moves")

    def _check_arm_scene_clearance(
        self,
        arm: str,
        arm_traj: np.ndarray,
        snap: Snapshot,
        *,
        target_xy: tuple[float, float] | None = None,
        ignore_radius_m: float = 0.05,
        margin_m: float = 0.010,
        q_waist_traj: np.ndarray | None = None,
        eff_traj: np.ndarray | None = None,
        n_samples: int = 8,
    ) -> tuple[bool, float, str]:
        """Check distal forearm/wrist-cuff/gripper along `arm_traj` against static scene `H_t(x, y)`."""
        ws = getattr(self.perceive, "workspace_field", None)
        if ws is None or not ws.has_obstacles():
            return True, 1.0, ""
        traj = np.asarray(arm_traj, dtype=np.float64).reshape(-1, self.robot.arm_dof)
        m = int(traj.shape[0])
        if m <= 0:
            return True, 1.0, ""
        idxs = list(range(m)) if m <= n_samples else sorted(set(np.round(np.linspace(0, m - 1, max(3, int(n_samples)))).astype(int).tolist()))
        held_d, _ = ws.get_held_extent(arm)
        tip_loc = self._held_tip_local.get(arm)
        tip_ext = float(np.linalg.norm(tip_loc - self.robot.tip_offset_xyz)) if tip_loc is not None else 0.0
        held_ext = max(0.0, float(held_d), tip_ext)
        inc_dex = bool(self.robot.cfg_spec.is_dex_hand)
        eff_q_hand = self._latched_eff(arm, snap) if inc_dex else None
        if self._expected_holding.get(arm) and target_xy is not None:
            ignore_radius_m = max(float(ignore_radius_m), 0.085)

        def _qw_at(i_t: int) -> np.ndarray | None:
            if q_waist_traj is not None and q_waist_traj.shape[0] > 0:
                return q_waist_traj[min(i_t, q_waist_traj.shape[0] - 1)]
            return snap.waist if snap.waist.size else None

        start_ok, start_gap, _ = arm_scene_signed_gap(
            self.robot,
            traj[0],
            arm,
            ws,
            q_waist=_qw_at(0),
            held_extent_m=held_ext,
            margin_m=margin_m,
            ignore_target_xy=target_xy,
            ignore_radius_m=ignore_radius_m,
            include_fingers=inc_dex,
            q_hand=eff_traj[0] if inc_dex and eff_traj is not None else eff_q_hand,
        )
        min_gap = float(start_gap)
        prev_gap = float(start_gap)
        for i in idxs:
            ok_i, gap_i, reason_i = arm_scene_signed_gap(
                self.robot,
                traj[i],
                arm,
                ws,
                q_waist=_qw_at(i),
                held_extent_m=held_ext,
                margin_m=margin_m,
                ignore_target_xy=target_xy,
                ignore_radius_m=ignore_radius_m,
                include_fingers=inc_dex,
                q_hand=eff_traj[i] if inc_dex and eff_traj is not None else eff_q_hand,
            )
            min_gap = min(min_gap, float(gap_i))
            if not ok_i:
                if not start_ok and (i == 0 or (float(gap_i) > float(start_gap) + 0.001 and float(gap_i) >= prev_gap - 0.0005)):
                    prev_gap = float(gap_i)
                    continue
                return False, float(gap_i), reason_i
            prev_gap = float(gap_i)
        return True, float(min_gap), ""

    @staticmethod
    def _retime_waypoint(
        start: np.ndarray, seg: np.ndarray, ticks: int,
    ) -> np.ndarray:
        """Resample from the previous command (t=0), keeping the waypoint at the last tick."""
        if len(seg) == ticks:
            return seg
        if not len(seg):
            return np.repeat(start[None, :], ticks, axis=0)
        rows = np.vstack((start, seg))
        phase = np.linspace(0.0, len(seg), ticks + 1)[1:]
        t = np.arange(len(rows))
        return np.column_stack([np.interp(phase, t, col) for col in rows.T])

    def _transfer_tick_floor(self, arm: str, start: np.ndarray, path: np.ndarray,
                             snap: Snapshot, dynamic: bool) -> int:
        """Minimum duration of an open-hand approach at the URDF peak speed."""
        if (dynamic or not self.robot.cfg_spec.is_dex_hand or self._substep_retiming(snap)[0]
                or self._expected_holding.get(arm) or snap.arms[arm].grip < .8
                or not len(path)):
            return 0
        limits = self.robot.model.velocityLimit[self.robot.arm_v_idx[arm]]
        if not np.all(np.isfinite(limits) & (limits > 0)):
            return 0
        # Linear resampling can advance by at most len(path)/ticks original
        # intervals per tick. Include the interval before the first command.
        hz = 60 if snap.runtime == "newton" else CTRL_HZ
        peak = np.max(np.abs(np.diff(np.vstack((start, path)), axis=0)) * hz / limits)
        return min(MAX_CHAIN_TICKS + 1, math.ceil(len(path) * float(peak)))

    def _open_hand_phase_floor(self, arm, snap, start, path, hand, ticks):
        """Slow a clear approach if a small wrist/arm timing error could hit depth returns.

        Only used while the fingers stay in one open shape. This is a
        sensitivity check, not a claim to have measured actuator delay.
        """
        ws = getattr(self.perceive, 'workspace_field', None)
        if not ws or not ws.has_live_surface(snap) or self.robot.arm_dof <= 3:
            return ticks
        spheres = _append_dex_spheres([], self.robot, arm, start, hand)
        if not spheres or ticks < 5:
            return ticks
        centers, radii = map(np.asarray, zip(*spheres))
        flange = self.robot.fk(arm, start)
        local = (centers - flange[:3, 3]) @ flange[:3, :3]
        reach = float(np.max(radii))

        def touches(qs):
            poses = np.stack([self.robot.fk(arm, q)[:3] for q in qs])
            xyz = poses[:, :, :3] @ local.T + poses[:, :, 3:]
            distance, _ = ws._surface.query(xyz.transpose(0,2,1), k=3, distance_upper_bound=reach)
            return np.any(distance[:, :, -1] <= radii)

        def sensitive(qs):
            # Keep the delayed side moving through its final settling ticks.
            lag = 3
            full = np.vstack([qs, np.repeat(qs[-1:], lag, axis=0)])
            for delay in range(lag, 0, -1):
                early = full[np.maximum(np.arange(len(full)) - delay, 0)]
                if (touches(np.column_stack([early[:,:-3], full[:,-3:]]))
                        or touches(np.column_stack([full[:,:-3], early[:,-3:]]))):
                    return True
            return False

        current = np.vstack([start, self._retime_waypoint(start, path, ticks)])
        if touches(current) or not sensitive(current):
            return ticks
        for scale in (1.25, 1.5, 1.75, 2.):
            new_ticks = math.ceil(ticks*scale)
            if new_ticks > _effective_max_ticks(snap):
                break
            trial = np.vstack([start, self._retime_waypoint(start, path, new_ticks)])
            if not touches(trial) and not sensitive(trial):
                return new_ticks
        return ticks

    def _waypoint_ticks(
        self, steps: int | None, segments: list[tuple[np.ndarray, np.ndarray]], *,
        dynamic: bool, speed_scale: float, is_rt: bool,
    ) -> int:
        """Explicit transfer duration in command ticks, subject to the planner's joint slew floor."""
        nominal = max(len(seg) for _, seg in segments)
        if steps is None or int(steps) <= 0 or not nominal:
            return nominal
        # Keep allocations bounded. Oversize explicit schedules fail the chain
        # limit check rather than silently dropping a waypoint or shortening a hold.
        ticks = min(int(steps), MAX_CHAIN_TICKS + 1)
        if not dynamic:
            is_mj = self._is_mujoco()
            slew_floor = MUJOCO_ARM_SLEW_CAP_RAD if is_mj else MAX_JOINT_STEP_RAD
            if not is_rt and ticks < nominal:
                step = 0.055 if self.robot.arm_dof <= 6 else MAX_JOINT_STEP_RAD
                slew = min(slew_floor, step * max(1.0, speed_scale))
                ticks = max(ticks, min(nominal, MIN_MOVE_TICKS))
            else:
                slew = slew_floor
            for start, seg in segments:
                path = np.diff(np.vstack((start, seg)), axis=0)
                travel = float(np.max(np.sum(np.abs(path), axis=0)))
                if travel > 1e-6:
                    ticks = max(ticks, min(MAX_CHAIN_TICKS + 1, math.ceil(travel / slew)))
        return ticks

    @staticmethod
    def _compress_chain_entries(
        entries: list[dict[str, Any]],
        max_chain: int,
    ) -> tuple[bool, list[dict[str, Any]]]:
        """Compress ONLY transit blocks proportionally down to safe min ticks, preserving dwell blocks intact."""
        total = sum(int(e["len"]) for e in entries)
        if total <= max_chain:
            return True, entries
        dwell_total = sum(int(e["len"]) for e in entries if e["is_dwell"])
        transit = [e for e in entries if not e["is_dwell"]]
        avail_transit = int(max_chain) - int(dwell_total)
        min_transit = sum(int(e["min_len"]) for e in transit)
        if dwell_total > int(max_chain) or avail_transit < min_transit:
            return False, entries
        slack_list = [max(0, int(e["len"]) - int(e["min_len"])) for e in transit]
        total_slack = sum(slack_list)
        extra_avail = avail_transit - min_transit
        out_entries: list[dict[str, Any]] = []
        t_pos = 0
        rem_extra = extra_avail
        for e in entries:
            if e["is_dwell"]:
                out_entries.append(e)
                continue
            cur_len = int(e["len"])
            min_len = int(e["min_len"])
            sl = slack_list[t_pos]
            t_pos += 1
            if t_pos == len(transit):
                new_len = min_len + max(0, rem_extra)
            elif total_slack > 0:
                add_s = int(math.floor(float(extra_avail) * float(sl) / float(total_slack)))
                add_s = min(sl, rem_extra, add_s)
                rem_extra -= add_s
                new_len = min_len + add_s
            else:
                new_len = min_len
            new_len = max(1, min(cur_len, int(new_len)))
            if new_len < cur_len:
                # A one-tick native segment must still finish on its target.
                idx_s = np.round(np.linspace(0, cur_len - 1, new_len)).astype(int) if new_len > 1 else [-1]
                ne = dict(e)
                for k_arr in ("arm", "arm_l", "arm_r", "eff", "eff_l", "eff_r", "waist"):
                    if k_arr in e and e[k_arr] is not None and e[k_arr].shape[0] > 0:
                        ne[k_arr] = e[k_arr][idx_s]
                ne["len"] = new_len
                out_entries.append(ne)
            else:
                out_entries.append(e)
        return True, out_entries

    def _latched_eff(self, arm: str, snap: Snapshot) -> np.ndarray:
        if arm in self._latched_eff_cmd:
            return self._latched_eff_cmd[arm].copy()
        return snap.arms[arm].raw_effector.copy()

    def _frame_offset(
        self, frame: str, arm: str, snap: Snapshot | None = None, *, hand_q: np.ndarray | None = None,
    ) -> np.ndarray:
        f = str(frame).strip().lower()
        if f in ("flange", "end_link", "wrist"):
            return np.zeros(3, dtype=np.float64)
        if f in ("grasp", "center", "ee"):
            return self.robot.grasp_offset_xyz.copy()
        if f in ("tip", "fingers"):
            return self.robot.tip_offset_xyz.copy()
        if f == "held":
            if arm in self._held_tip_local:
                return self._held_tip_local[arm].copy()
            return self.robot.tip_offset_xyz.copy()
        if f in ("palm", "pinch", "pinch_center", "thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"):
            if hand_q is None:
                hand_q = snap.arms[arm].raw_effector if snap is not None else self._latched_eff_cmd.get(arm)
            return self.robot.hand_frame_offset(arm, f, q_hand20=hand_q)
        raise ValueError(
            f"Unknown frame {frame!r}; expected 'grasp'|'flange'|'tip'|'held'|'palm'|'pinch'|'thumb_tip'|'index_tip'|'middle_tip'"
        )

    def _resolve_eff_target(
        self,
        arm: str,
        snap: Snapshot,
        *,
        grip: Any = None,
        hand: Any = None,
        gap_m: float | None = None,
    ) -> np.ndarray | None:
        if self.robot.cfg_spec.is_dex_hand and hand is None and isinstance(grip, (str, dict)):
            hand, grip = grip, None
        if isinstance(hand, dict) and self.robot.cfg_spec.is_dex_hand:
            base_q = snap.arms[arm].raw_effector if snap.arms[arm].raw_effector.size == self.robot.eff_dim else None
            return self.robot.build_wuji_hand_pose(
                arm,
                hand.get("val", hand.get("preset")),
                curl=hand.get("curl"),
                thumb=hand.get("thumb"),
                index=hand.get("index"),
                middle=hand.get("middle"),
                ring=hand.get("ring"),
                pinky=hand.get("pinky"),
                spread=hand.get("spread"),
                base_q20=base_q,
            )
        val = hand if hand is not None else grip
        if val is None and gap_m is not None:
            val = self.robot.open_frac_for_gap(float(gap_m))
        if val is None:
            return None
        return self.robot.coerce_effector_cmd(arm, val)

    def _resolve_target_pose(
        self,
        arm: str,
        xyz_or_T: Any,
        q_seed: np.ndarray,
        *,
        yaw_rad: float | None = None,
        pitch_rad: float | None = None,
        approach: str = "auto",
        free_roll: bool = False,
        align_axis: Sequence[float] | np.ndarray | None = None,
        allow_yaw_flip: bool | None = None,
        frame: str = "grasp",
        snap: Snapshot | None = None,
        hand_q: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, float, float]:
        """Resolve user target -> `(T_ref_des, T_fl_des, q_goal, ik_ok, pos_err_m, rot_err_rad)`."""
        if isinstance(xyz_or_T, dict):
            frame = str(xyz_or_T.get("frame", frame))
            if xyz_or_T.get("yaw_rad") is not None:
                yaw_rad = float(xyz_or_T["yaw_rad"])
            if xyz_or_T.get("pitch_rad") is not None:
                pitch_rad = float(xyz_or_T["pitch_rad"])
            approach = str(xyz_or_T.get("approach", approach))
            if "free_roll" in xyz_or_T:
                free_roll = bool(xyz_or_T["free_roll"])
            if "align_axis" in xyz_or_T:
                align_axis = xyz_or_T["align_axis"]
            if xyz_or_T.get("allow_yaw_flip") is not None:
                allow_yaw_flip = bool(xyz_or_T["allow_yaw_flip"])
            val = xyz_or_T["T"] if "T" in xyz_or_T else xyz_or_T["xyz"]
        elif isinstance(xyz_or_T, str):
            loc = self.perceive.locate_3d(xyz_or_T)
            if not loc.get("ok"):
                T_cur = self.robot.fk(arm, q_seed)
                return T_cur, T_cur, q_seed.copy(), False, 1.0, 0.0
            val = loc.get("grasp_xyz") or loc["xyz"]
        else:
            val = xyz_or_T

        off = self._frame_offset(frame, arm, snap=snap, hand_q=hand_q)
        arr = np.asarray(val, dtype=np.float64)
        if arr.shape == (4, 4):
            T_ref = arr.copy()
            # Refine a specific tool pose, never re-rank automatic approach candidates.
            q_goal, ik_ok, pe, re = self.robot.solve_ik(arm, T_ref, q_seed, offset_local=off, refine=True)
            if not ik_ok:
                q_p, ok_p, pe_p, re_p = self.robot.solve_ik_position_priority(
                    arm, T_ref[:3, 3], T_ref[:3, :3], q_seed, offset_local=off, max_rot_rad=math.pi / 4
                )
                if ok_p or (pe_p < pe - 0.002):
                    q_goal, ik_ok, pe, re = q_p, ok_p, pe_p, re_p
            T_fl_des = self.robot.fk(arm, q_goal)
        elif arr.size == 3:
            p3 = arr.reshape(3)
            q_goal, T_fl_des, ik_ok, pe, re, _, _ = self.robot.solve_ik_adaptive(
                arm,
                p3,
                q_seed,
                offset_local=off,
                yaw_rad=yaw_rad,
                pitch_rad=pitch_rad,
                approach=approach,
                free_roll=free_roll,
                align_axis=align_axis,
                allow_yaw_flip=allow_yaw_flip,
            )
            T_ref = T_fl_des.copy()
            T_ref[:3, 3] = p3
        elif arr.ndim == 1 and arr.size == self.robot.arm_dof and np.all(np.isfinite(arr)):
            lo_a, hi_a = self.robot.q_min[arm], self.robot.q_max[arm]
            q_goal = np.clip(arr, lo_a, hi_a).astype(np.float64).copy()
            T_fl_des = self.robot.fk(arm, q_goal)
            T_ref = self.robot.fk(arm, q_goal, offset_local=off)
            ik_ok, pe, re = True, 0.0, 0.0
        else:
            raise ValueError(f"Expected 3D point, 4x4 pose matrix, dict, or label; got shape {arr.shape}")

        return T_ref, T_fl_des, q_goal, ik_ok, pe, re

    def _lift_before_swing(
        self, arm: str, start: np.ndarray, goal: np.ndarray, target: np.ndarray,
        *, snap: Snapshot, speed_scale: float,
    ) -> np.ndarray | None:
        """Lift an extended empty hand before combining a large turn with an upward transfer."""
        if (not self.robot.cfg_spec.is_dex_hand or self._substep_retiming(snap)[0]
                or self._expected_holding.get(arm, False) or snap.arms[arm].grip < 0.80):
            return None
        initial = self.robot.fk(arm, start)
        delta = target[:3, 3] - initial[:3, 3]
        reach = self.robot.tip_reach
        turn = Rotation.from_matrix(target[:3, :3] @ initial[:3, :3].T).magnitude()
        if turn < math.pi / 2 or np.linalg.norm(delta[:2]) < reach or delta[2] < 0.5 * reach:
            return None
        via = initial.copy()
        via[2, 3] += min(0.75 * reach, float(delta[2]))
        q_mid, ok, _, _ = self.robot.solve_ik(arm, via, start)
        if not ok or np.max(np.abs(q_mid - start)) > math.pi / 2:
            return None
        try:
            up = self._plan_segment_joints(arm, start, via, q_mid, linear=True, speed_scale=speed_scale)
            across = self._plan_segment_joints(arm, up[-1], target, goal, linear=False, speed_scale=speed_scale)
        except _LinearIKFailed:
            return None
        # Bound the actual peak joint delta, not the average of the quintic ramp.
        hz = 60 if snap.runtime == "newton" else CTRL_HZ
        limits = self.robot.model.velocityLimit[self.robot.arm_v_idx[arm]]
        if not np.all(np.isfinite(limits) & (limits > 0)):
            return None
        segments = []
        for q0, seg in ((start, up), (up[-1], across)):
            peak = np.max(np.abs(np.diff(np.vstack((q0, seg)), axis=0)) * hz / limits)
            ticks = math.ceil(len(seg) * max(1.0, float(peak)))
            if ticks > _effective_max_ticks(snap):
                return None
            segments.append(self._retime_waypoint(q0, seg, ticks))
        return np.vstack(segments)

    def _plan_segment_joints(
        self,
        arm: str,
        q_start: np.ndarray,
        T_fl_end: np.ndarray,
        q_end: np.ndarray,
        *,
        linear: bool | None = None,
        speed_scale: float | None = None,
        dynamic: bool = False,
        automatic_duration: bool = True,
    ) -> np.ndarray:
        """Build smooth `(M, arm_dof)` segment from `q_start` to `q_end`."""
        is_rt, _ = self._substep_retiming()
        is_mj = self._is_mujoco()
        snap_rt = None
        if self.runtime is not None:
            try:
                snap_rt = self.runtime.latest_snapshot()
            except Exception:
                snap_rt = None
        max_ticks_cap = min(MAX_MOVE_TICKS, _effective_max_ticks(snap_rt, MAX_MOVE_TICKS))
        T_fl_start = self.robot.fk(arm, q_start)
        cart_dist = float(np.linalg.norm(T_fl_end[:3, 3] - T_fl_start[:3, 3]))
        dq_max = float(np.max(np.abs(q_end - q_start))) if q_end.size else 0.0

        spd_raw = (1.35 if (not dynamic and self._is_mujoco()) else 1.0) if speed_scale is None else float(speed_scale)
        spd = max(0.2, min(3.0, spd_raw))
        is_6dof = int(self.robot.arm_dof) <= 6
        if cart_dist < 0.006 and dq_max < 0.035:
            min_ticks = 1
        elif cart_dist < 0.015 and dq_max < 0.08:
            min_ticks = 2
        else:
            min_ticks = 3 if dynamic else MIN_MOVE_TICKS
        use_lin = bool(linear) if linear is not None else (0.005 < cart_dist <= 0.30)
        base_step_rad = 0.055 if (not dynamic and is_6dof) else MAX_JOINT_STEP_RAD
        step_rad = max(0.015, base_step_rad * spd)
        n_ticks = max(
            min_ticks,
            int(math.ceil(dq_max / step_rad)),
            int(math.ceil(cart_dist / (0.048 * max(0.25, spd)))),
        )
        # A small joint delta can still fling an extracted part. Give a slow,
        # straight pull under jaw load a Cartesian speed budget too. Use only
        # for short deliberate strokes, never rapid impulses or free travel.
        load = self._loaded_jaw.get(arm)
        if (automatic_duration and not dynamic and not is_rt and use_lin and spd < 0.8
                and load is not None and self._expected_holding.get(arm)
                and (arm in self._loaded_descent or (arm not in self._held_tip_local
                                                     and len(self._gap_samples.get(arm, ())) < 3))
                and self.robot.cfg_spec.chassis_dim == 0 and 0.002 < cart_dist <= self.robot.tip_reach
                and T_fl_end[2, 3] - T_fl_start[2, 3] > 0.98 * cart_dist
                and np.linalg.norm(T_fl_end[:3, :3] - T_fl_start[:3, :3]) < 0.04):
            # Aim to traverse about one measured jaw opening in a fraction
            # of a second, with an absolute ceiling for wide loads.
            rate = np.clip(6.0 * load[1], 0.10 if arm in self._loaded_descent else 0.06, 0.16) * spd
            n_ticks = max(n_ticks, math.ceil(cart_dist * CTRL_HZ / rate))
        n_ticks = min(MAX_MOVE_TICKS, n_ticks)

        # At a joint limit even a short fixed-orientation shift can switch
        # elbow branches. Follow a local solution through every knot instead
        # of interpolating between independent endpoint solutions.
        local_path = False
        if (linear is not False and not dynamic and not is_rt and self.robot.arm_dof >= 6
                and self.robot.tip_reach < cart_dist < self.robot.arm_len_m
                and np.linalg.norm(T_fl_end[:3, :3] - T_fl_start[:3, :3]) < 0.04):
            lo, hi = self.robot.q_min[arm], self.robot.q_max[arm]
            local_path = any(np.min(np.minimum(q - lo, hi - q)) < 0.08 for q in (q_start, q_end))
        if (use_lin or local_path) and cart_dist > 0.005:
            n_knots = max(4, min(28, int(math.ceil(cart_dist / 0.008))))
            R_s = Rotation.from_matrix(T_fl_start[:3, :3])
            R_e = Rotation.from_matrix(T_fl_end[:3, :3])
            rot_delta_rad = float(np.linalg.norm((R_e * R_s.inv()).as_rotvec()))
            q_knots = [q_start.copy()]
            ok_lin = True
            for k in range(1, n_knots):
                s = float(k) / float(n_knots)
                T_k = np.eye(4, dtype=np.float64)
                T_k[:3, 3] = (1.0 - s) * T_fl_start[:3, 3] + s * T_fl_end[:3, 3]
                R_k = Rotation.from_rotvec(s * (R_e * R_s.inv()).as_rotvec()) * R_s
                T_k[:3, :3] = R_k.as_matrix()
                if local_path:
                    qk, pe, re = self.robot._bounded_ik(arm, T_k, q_knots[-1], local=True)
                    if pe > 0.0025 or re > 0.035:
                        ok_lin = False
                        break
                    q_knots.append(qk)
                    continue
                qk, okk, _, _ = self.robot.solve_ik(arm, T_k, q_knots[-1], pos_tol_m=0.0025, rot_tol_rad=0.035)
                if not okk or float(np.max(np.abs(qk - q_knots[-1]))) > 0.45:
                    q_pp, ok_pp, pe_pp, _ = self.robot.solve_ik_position_priority(
                        arm, T_k[:3, 3], T_k[:3, :3], q_knots[-1], max_rot_rad=0.25
                    )
                    if (ok_pp or pe_pp < 0.004) and float(np.max(np.abs(q_pp - q_knots[-1]))) <= 0.45:
                        qk, okk = q_pp, True
                    else:
                        ok_lin = False
                        break
                q_knots.append(qk)
            if ok_lin:
                q_end_use: np.ndarray | None = None
                if local_path:
                    q_ec, pe_ec, re_ec = self.robot._bounded_ik(arm, T_fl_end, q_knots[-1], local=True)
                    if pe_ec <= 0.0025 and re_ec <= 0.035:
                        q_end_use = q_ec
                elif float(np.max(np.abs(q_end - q_knots[-1]))) <= 0.45:
                    q_end_use = q_end.copy()
                else:
                    q_ec, ok_ec, pe_ec, _ = self.robot.solve_ik(
                        arm, T_fl_end, q_knots[-1], pos_tol_m=0.003, rot_tol_rad=0.05
                    )
                    if (ok_ec or pe_ec < 0.004) and float(np.max(np.abs(q_ec - q_knots[-1]))) <= 0.45:
                        q_end_use = q_ec
                if q_end_use is not None:
                    q_knots.append(q_end_use)
                    knots_arr = np.asarray(q_knots, dtype=np.float64)
                    t_orig = np.linspace(0.0, 1.0, knots_arr.shape[0])
                    if is_rt:
                        n_ticks = max(1, min(4, int(math.ceil(cart_dist / 0.045))))
                        if is_mj:
                            path_dq_max = float(
                                np.sum(np.abs(np.diff(np.vstack([q_start, knots_arr]), axis=0)), axis=0).max()
                            )
                            n_ticks = min(
                                max_ticks_cap,
                                max(n_ticks, int(math.ceil(path_dq_max / MUJOCO_ARM_SLEW_CAP_RAD))),
                            )
                        t_samp = np.linspace(1.0 / float(n_ticks), 1.0, n_ticks, dtype=np.float64)
                    else:
                        path_dq_max = float(np.sum(np.abs(np.diff(knots_arr, axis=0)), axis=0).max())
                        n_ticks = min(MAX_MOVE_TICKS, max(n_ticks, int(math.ceil(path_dq_max / step_rad))))
                        t_samp = np.array([_smooth_s(float(i + 1) / float(n_ticks)) for i in range(n_ticks)], dtype=np.float64)
                    traj = np.column_stack([np.interp(t_samp, t_orig, knots_arr[:, j]) for j in range(self.robot.arm_dof)])
                    if is_mj:
                        for _ in range(5):
                            actual_max_dq = float(np.max(np.abs(np.diff(np.vstack([q_start, traj]), axis=0))))
                            if actual_max_dq <= MUJOCO_ARM_SLEW_CAP_RAD + 1e-6 or n_ticks >= max_ticks_cap:
                                break
                            n_next = int(math.ceil(float(n_ticks) * actual_max_dq / MUJOCO_ARM_SLEW_CAP_RAD))
                            n_ticks = min(max_ticks_cap, max(n_ticks + 1, n_next))
                            t_samp = np.linspace(1.0 / float(n_ticks), 1.0, n_ticks, dtype=np.float64)
                            traj = np.column_stack(
                                [np.interp(t_samp, t_orig, knots_arr[:, j]) for j in range(self.robot.arm_dof)]
                            )
                    return traj
            if linear is True and (local_path or (cart_dist <= 0.20 and rot_delta_rad <= math.radians(35.0))):
                raise _LinearIKFailed(f"linear_ik_failed ({arm}, dist={cart_dist * 1000.0:.1f}mm)")

        if is_rt:
            n_rt = max(1, min(3, int(math.ceil(dq_max / 0.45))))
            if is_mj:
                n_rt = min(max_ticks_cap, max(n_rt, int(math.ceil(dq_max / MUJOCO_ARM_SLEW_CAP_RAD))))
            taus = np.linspace(1.0 / float(n_rt), 1.0, n_rt, dtype=np.float64)
        else:
            taus = np.array([_smooth_s(float(i + 1) / float(n_ticks)) for i in range(n_ticks)], dtype=np.float64)
            if (self.robot.cfg_spec.is_dex_hand and not dynamic and not self._expected_holding.get(arm)
                    and self.runtime is not None and dq_max > .7):
                snap = self.runtime.latest_snapshot()
                measured = snap.arms[arm]
                if measured.grip >= .8:
                    adjusted = level_transfer(self.robot, arm, measured, q_start, q_end, taus,
                                              60 if snap.runtime == 'newton' else CTRL_HZ)
                    if adjusted is not None and len(adjusted) <= _effective_max_ticks(snap):
                        return adjusted
        return q_start[None, :] + taus[:, None] * (q_end - q_start)[None, :]

    def _arm_schedule(self, arm: str, q0: np.ndarray, path: np.ndarray, snap: Snapshot) -> dict:
        """Report slew and available joint travel for a candidate, before dispatch."""
        limits = self.robot.model.velocityLimit[self.robot.arm_v_idx[arm]]
        if not len(path) or self._substep_retiming(snap)[0] or not np.all(np.isfinite(limits) & (limits > 0)):
            return {}
        hz = 60 if snap.runtime == "newton" else CTRL_HZ
        velocity = np.abs(np.diff(np.vstack((q0, path)), axis=0)) * hz
        margin = np.minimum(path - self.robot.q_min[arm], self.robot.q_max[arm] - path)
        return {"peak_speed_ratio": round(float(np.max(velocity / limits)), 3),
                "joint_margin_deg": round(math.degrees(float(margin.min())), 2)}

    def _jaw_schedule(self, arm: str, start: np.ndarray, trajectory: np.ndarray) -> dict:
        """One-based ticks and nominal gaps during closure, after all retiming.

        A command crossing the width of the object is a timing estimate,
        not evidence of contact. Hold ticks after closing are not transit.
        """
        if self.robot.cfg_spec.is_dex_hand:
            return {}
        prior = self.robot.wire_to_open_frac(arm, start)
        closing = []
        for tick, command in enumerate(trajectory, 1):
            opening = self.robot.wire_to_open_frac(arm, command)
            if opening < prior - 1e-6:
                closing.append([tick, round(self.robot.gap_for_open_frac(opening) * 1000, 3)])
            prior = opening
        return {"closing_ticks_mm": closing} if closing else {}

    def _build_effector_traj(
        self,
        arm: str,
        eff_start: np.ndarray,
        eff_end: np.ndarray | None,
        arm_move_len: int,
        settle_ticks: int,
    ) -> tuple[np.ndarray, int]:
        """Build synchronized `(H, eff_dim)` trajectory with open-during-transit vs close-at-target."""
        if eff_end is None:
            total_len = arm_move_len + settle_ticks
            return np.repeat(eff_start[None, :], total_len, axis=0), settle_ticks

        open_0 = self.robot.wire_to_open_frac(arm, eff_start)
        open_1 = self.robot.wire_to_open_frac(arm, eff_end)
        closing = open_1 < open_0 - 0.05

        is_rt, _ = self._substep_retiming()
        if not closing:
            # Opening or pre-shaping fingers: on dexterous hands during longer transits, hold compact shape briefly
            # during initial lift/departure so splaying fingers do not sweep nearby tabletop neighbors.
            eff_ramp = 2 if is_rt else min(10, max(6, settle_ticks))
            total_len = arm_move_len + settle_ticks
            delay_open = (
                int(round(0.35 * arm_move_len))
                if (not is_rt and self.robot.cfg_spec.is_dex_hand and arm_move_len >= 12 and (open_1 - open_0) > 0.20)
                else 0
            )
            rows = []
            ramp_eff = max(1, min(eff_ramp, total_len - delay_open))
            for t in range(total_len):
                if t < delay_open:
                    rows.append(eff_start.copy())
                else:
                    k_open = t - delay_open + 1
                    s = (
                        min(1.0, float(k_open) / float(ramp_eff))
                        if is_rt
                        else _smooth_s(float(k_open) / float(ramp_eff))
                    )
                    rows.append((1.0 - s) * eff_start + s * eff_end)
            return np.asarray(rows, dtype=np.float64), settle_ticks

        # Closing / grasping: keep open until arm arrives, then ramp closed and hold firm contact before lifting
        eff_ramp = 2 if is_rt else min(9, max(7, settle_ticks))
        close_hold = max(settle_ticks, eff_ramp + 1) if is_rt else max(settle_ticks, eff_ramp + 4)
        total_len = arm_move_len + close_hold
        rows = []
        for t in range(total_len):
            if t < arm_move_len:
                rows.append(eff_start.copy())
            else:
                k = t - arm_move_len + 1
                s = min(1.0, float(k) / float(eff_ramp)) if is_rt else _smooth_s(float(k) / float(eff_ramp))
                rows.append((1.0 - s) * eff_start + s * eff_end)
        return np.asarray(rows, dtype=np.float64), close_hold

    def _open_before_depart_params(
        self,
        arm: str,
        eff_cur: np.ndarray,
        eff_tgt: np.ndarray | None,
        move_len: int,
        cart_dist_m: float,
        *,
        dynamic: bool,
        holding_est: bool,
    ) -> tuple[bool, int, int]:
        """Return `(enabled, lead_ticks, ramp_ticks)` to open jaws before moving held parts."""
        is_rt, _ = self._substep_retiming()
        if (
            dynamic
            or is_rt
            or self.robot.cfg_spec.is_dex_hand
            or eff_tgt is None
            or int(move_len) < 4
            or float(cart_dist_m) < 0.005
        ):
            return False, 0, 0
        open_0 = self.robot.wire_to_open_frac(arm, eff_cur)
        open_1 = self.robot.wire_to_open_frac(arm, eff_tgt)
        if (open_1 >= open_0 + 0.25) and (open_0 < 0.70) and (holding_est or open_0 >= 0.05):
            lead_ramp = min(8, max(6, int(DEFAULT_GRIP_OPEN_TICKS)))
            return True, lead_ramp + 2, lead_ramp
        return False, 0, 0

    @staticmethod
    def _build_open_lead(
        eff_cur: np.ndarray,
        eff_tgt: np.ndarray,
        lead_n: int,
        lead_ramp: int,
    ) -> np.ndarray:
        """Build stationary pre-open + dwell effector rows before arm departure."""
        rows = []
        denom = float(max(1, lead_ramp))
        for k in range(int(lead_n)):
            s = _smooth_s(min(1.0, float(k + 1) / denom))
            rows.append((1.0 - s) * eff_cur + s * eff_tgt)
        return np.asarray(rows, dtype=np.float64)

    def _assemble_arm_and_effector(
        self,
        arm: str,
        q_start: np.ndarray,
        arm_traj: np.ndarray,
        q_goal: np.ndarray,
        eff_cur: np.ndarray,
        eff_tgt: np.ndarray | None,
        settle: int,
        *,
        dynamic: bool = False,
        max_total_ticks: int = MAX_CHAIN_TICKS,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Synchronize arm trajectory with effector motion, opening in place before departure when releasing."""
        # A continuous Cartesian solve can reach the same pose on a different
        # joint branch. Dwell at its actual endpoint, not an earlier IK seed.
        q_goal = arm_traj[-1]
        cart_dist = float(np.linalg.norm(self.robot.fk(arm, q_goal)[:3, 3] - self.robot.fk(arm, q_start)[:3, 3]))
        rel_in_place, lead_n, lead_ramp = self._open_before_depart_params(
            arm,
            eff_cur,
            eff_tgt,
            int(arm_traj.shape[0]),
            cart_dist,
            dynamic=dynamic,
            holding_est=bool(self._expected_holding.get(arm, False)),
        )
        if rel_in_place and eff_tgt is not None:
            if lead_n + arm_traj.shape[0] + settle > max_total_ticks:
                avail_move = int(max_total_ticks) - lead_n - int(settle)
                if avail_move >= 6:
                    t_old = np.linspace(0.0, 1.0, arm_traj.shape[0])
                    t_new = np.linspace(0.0, 1.0, avail_move)
                    arm_traj = np.column_stack(
                        [np.interp(t_new, t_old, arm_traj[:, j]) for j in range(self.robot.arm_dof)]
                    )
                else:
                    lead_n = max(6, int(max_total_ticks) - int(arm_traj.shape[0]) - int(settle))
                    lead_ramp = max(4, lead_n - 2)
            lead_arm = np.repeat(q_start[None, :], lead_n, axis=0)
            lead_eff = self._build_open_lead(eff_cur, eff_tgt, lead_n, lead_ramp)
            tail_arm = np.repeat(q_goal[None, :], settle, axis=0) if settle > 0 else np.zeros((0, self.robot.arm_dof))
            arm_out = np.vstack([lead_arm, arm_traj, tail_arm])
            eff_out = np.vstack([lead_eff, np.repeat(eff_tgt[None, :], int(arm_traj.shape[0]) + int(settle), axis=0)])
            return arm_out, eff_out, settle

        eff_traj, tail_len = self._build_effector_traj(arm, eff_cur, eff_tgt, arm_traj.shape[0], settle)
        H = arm_traj.shape[0] + tail_len
        if arm_traj.shape[0] < H:
            arm_traj = np.vstack([arm_traj, np.repeat(q_goal[None, :], tail_len, axis=0)])
        return arm_traj, eff_traj, tail_len

    def _submit_chunk(
        self,
        *,
        left_arm_traj: np.ndarray,
        right_arm_traj: np.ndarray,
        left_eff_traj: np.ndarray,
        right_eff_traj: np.ndarray,
        waist_traj: np.ndarray | None = None,
        head_traj: np.ndarray | None = None,
        wheels_traj: np.ndarray | None = None,
        planner_used: str = "",
        capture_views: bool = True,
        capture_history: bool | None = None,
        view_cams: tuple[str, ...] = ("head", "left_wrist", "right_wrist"),
    ) -> Snapshot:
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        H = int(left_arm_traj.shape[0])
        assert right_arm_traj.shape == (H, self.robot.arm_dof)
        assert left_eff_traj.shape == (H, self.robot.eff_dim)
        assert right_eff_traj.shape == (H, self.robot.eff_dim)

        prev_snap = self.runtime.latest_snapshot()
        chunk: dict[str, Any] = {
            "left_arm": {"kind": "JOINT_ABS", "values": left_arm_traj.astype(float).tolist()},
            "right_arm": {"kind": "JOINT_ABS", "values": right_arm_traj.astype(float).tolist()},
            "left_effector": left_eff_traj.astype(float).tolist(),
            "right_effector": right_eff_traj.astype(float).tolist(),
            "need_depth": True,
        }
        waist_hold_row: np.ndarray | None = None
        if waist_traj is not None:
            chunk["waist"] = {"kind": "JOINT_ABS", "values": waist_traj.astype(float).tolist()}
            self._waist_ever_actuated = True
            if waist_traj.shape[0] > 0:
                waist_hold_row = waist_traj[-1:].astype(float)
        elif (
            self._waist_ever_actuated
            and self.robot.cfg_spec.waist_dim > 0
            and prev_snap.waist.size == self.robot.cfg_spec.waist_dim
            and getattr(prev_snap, "allow_waist", True)
            and str(getattr(prev_snap, "runtime", "isaac")).strip().lower() == "isaac"
        ):
            waist_hold_row = np.asarray(prev_snap.waist, dtype=np.float64).reshape(1, self.robot.cfg_spec.waist_dim)
            waist_hold = np.repeat(waist_hold_row, H, axis=0)
            chunk["waist"] = {"kind": "JOINT_ABS", "values": waist_hold.astype(float).tolist()}
        if head_traj is not None:
            chunk["head"] = {"kind": "JOINT_ABS", "values": head_traj.astype(float).tolist()}
        if wheels_traj is not None:
            # Broadcast terminal pose delta across chunk matching corobotpolicy.py contract
            final_delta = wheels_traj[-1:].astype(float)
            chunk["wheels"] = {
                "kind": "POSE_DELTA",
                "values": np.repeat(final_delta, H, axis=0).tolist(),
            }

        hist_iv = 0
        if capture_history is True:
            hist_iv = self._history_interval if self._history_interval > 0 else max(1, H // 3)
        elif capture_history is None and self._history_interval > 0 and H >= 24:
            hist_iv = self._history_interval
        elif capture_history is None and H >= 55:
            hist_iv = max(18, H // 3)
        # The bridge translates to the history format supported by the backend.
        caps = getattr(getattr(self.runtime, "bridge", None), "_caps", {})
        default_history = str(getattr(prev_snap, "runtime", "isaac")).lower() in ("isaac", "libuipc", "newton")
        history_allowed = caps.get("allow_history", default_history)
        if hist_iv > 0 and history_allowed:
            chunk["history"] = {
                "interval": int(hist_iv),
                "last_n": int(self._history_last_n),
                "resolution": {
                    "head": [320, 200],
                    "hand_left": [320, 240],
                    "hand_right": [320, 240],
                },
            }

        def _snap_dof_vec(s_in: Snapshot) -> np.ndarray:
            parts = [
                np.asarray(s_in.arms["left"].joints, dtype=np.float64).reshape(-1),
                np.asarray(s_in.arms["right"].joints, dtype=np.float64).reshape(-1),
                np.asarray(s_in.arms["left"].raw_effector, dtype=np.float64).reshape(-1),
                np.asarray(s_in.arms["right"].raw_effector, dtype=np.float64).reshape(-1),
            ]
            if getattr(s_in, "waist", None) is not None and np.asarray(s_in.waist).size:
                parts.append(np.asarray(s_in.waist, dtype=np.float64).reshape(-1))
            if getattr(s_in, "head", None) is not None and np.asarray(s_in.head).size:
                parts.append(np.asarray(s_in.head, dtype=np.float64).reshape(-1))
            return np.concatenate(parts)

        self._last_grip_diag = {}
        self._last_articulation_lockup = False
        prev_step = int(getattr(prev_snap, "step", 0))
        prev_dc = int(getattr(prev_snap, "dispatch_count", 0))
        prev_seq = int(getattr(prev_snap, "seq", 0))
        prev_all = _snap_dof_vec(prev_snap)
        cmd_deltas = [
            float(np.max(np.abs(left_arm_traj[-1] - np.asarray(prev_snap.arms["left"].joints, dtype=np.float64).reshape(-1)))) if left_arm_traj.shape[0] else 0.0,
            float(np.max(np.abs(right_arm_traj[-1] - np.asarray(prev_snap.arms["right"].joints, dtype=np.float64).reshape(-1)))) if right_arm_traj.shape[0] else 0.0,
        ]
        for side, eff in (("left", left_eff_traj), ("right", right_eff_traj)):
            # A loaded hand holding its previous setpoint is *supposed* to
            # resist closure; it does not imply a frozen robot on a drive.
            if self._expected_holding.get(side) and np.allclose(eff, self._latched_eff(side, prev_snap)):
                continue
            if len(eff):
                cmd_deltas.append(float(np.max(np.abs(eff[-1] - prev_snap.arms[side].raw_effector))))
        if waist_traj is not None and waist_traj.shape[0] and prev_snap.waist.size:
            cmd_deltas.append(float(np.max(np.abs(waist_traj[-1] - np.asarray(prev_snap.waist, dtype=np.float64).reshape(-1)))))
        if head_traj is not None and head_traj.shape[0] and prev_snap.head.size:
            cmd_deltas.append(float(np.max(np.abs(head_traj[-1] - np.asarray(prev_snap.head, dtype=np.float64).reshape(-1)))))
        max_cmd_delta = max(cmd_deltas)

        validate_result(chunk, arm_dof=self.robot.arm_dof, effector_dim=self.robot.eff_dim)
        snap = self.runtime.step_chunk(chunk, tag=planner_used)
        self._last_history_diag = {}
        if capture_history is True:
            n_history = len(getattr(snap, "history_frames", ()) or ())
            status = "received" if n_history else ("not_returned" if history_allowed else "unsupported")
            self._last_history_diag = {"history_frames": n_history, "history_status": status}
        if wheels_traj is not None and wheels_traj.shape[0] > 0:
            dx_c, dy_c, dyaw_c = [float(x) for x in wheels_traj[-1]]
            cy, sy = math.cos(float(self._cum_chassis_cmd[2])), math.sin(float(self._cum_chassis_cmd[2]))
            self._cum_chassis_cmd[0] += cy * dx_c - sy * dy_c
            self._cum_chassis_cmd[1] += sy * dx_c + cy * dy_c
            self._cum_chassis_cmd[2] += dyaw_c

        # Retry only on a good -> blank transition of this camera. A healthy
        # wrist says nothing about whether head RGB was ever available.
        prev_head = prev_snap.images.get("head")
        if (
            planner_used != "blank_frame_recover"
            and str(getattr(snap, "runtime", "isaac")).strip().lower() == "isaac"
            and prev_head is not None and not _is_blank_rgb(prev_head)
            and "head" in (getattr(snap, "images", None) or {})
            and _is_blank_rgb(snap.images.get("head"))
        ):
            rec_h = 12
            rec_chunk: dict[str, Any] = {
                "left_arm": {"kind": "JOINT_ABS", "values": np.repeat(left_arm_traj[-1:], rec_h, axis=0).astype(float).tolist()},
                "right_arm": {"kind": "JOINT_ABS", "values": np.repeat(right_arm_traj[-1:], rec_h, axis=0).astype(float).tolist()},
                "left_effector": np.repeat(left_eff_traj[-1:], rec_h, axis=0).astype(float).tolist(),
                "right_effector": np.repeat(right_eff_traj[-1:], rec_h, axis=0).astype(float).tolist(),
                "need_depth": True,
            }
            if waist_traj is not None:
                rec_chunk["waist"] = {"kind": "JOINT_ABS", "values": np.repeat(waist_traj[-1:], rec_h, axis=0).astype(float).tolist()}
            elif waist_hold_row is not None:
                rec_chunk["waist"] = {"kind": "JOINT_ABS", "values": np.repeat(waist_hold_row, rec_h, axis=0).astype(float).tolist()}
            if head_traj is not None:
                rec_chunk["head"] = {"kind": "JOINT_ABS", "values": np.repeat(head_traj[-1:], rec_h, axis=0).astype(float).tolist()}
            snap = self.runtime.step_chunk(rec_chunk, tag="blank_frame_recover")
        self.robot.update_reference_joints(snap)
        sim_advanced = (
            int(getattr(snap, "step", 0)) > prev_step
            or int(getattr(snap, "dispatch_count", 0)) > prev_dc
            or int(getattr(snap, "seq", 0)) > prev_seq
        )
        self._plane_change = None
        if sim_advanced and self.robot.cfg_spec.chassis_dim > 0 and wheels_traj is None:
            self._plane_change = plane_change(self.robot, prev_snap, snap)
        if str(planner_used) == "wait":
            self._last_contact_stall.clear()
            self._stationary_steps_since_motion += H
            self._latched_q_cmd["left"] = left_arm_traj[-1].copy()
            self._latched_q_cmd["right"] = right_arm_traj[-1].copy()
            self._last_articulation_lockup = False
        else:
            self._has_non_wait_motion = True
            trailing_still = 0
            if wheels_traj is None and H >= 10:
                tail_arrays = [left_arm_traj, right_arm_traj, left_eff_traj, right_eff_traj]
                if waist_traj is not None:
                    tail_arrays.append(waist_traj)
                if head_traj is not None:
                    tail_arrays.append(head_traj)
                valid_tails = [np.asarray(arr, dtype=np.float64) for arr in tail_arrays if arr is not None]
                if valid_tails and all(a.shape[0] == H for a in valid_tails):
                    ref_rows = [a[-1] for a in valid_tails]
                    cnt = 1
                    for r_idx in range(H - 2, -1, -1):
                        if all(
                            a[r_idx].size == 0
                            or float(np.max(np.abs(a[r_idx] - ref))) <= 1e-6
                            for a, ref in zip(valid_tails, ref_rows)
                        ):
                            cnt += 1
                        else:
                            break
                    trailing_still = cnt
            self._stationary_steps_since_motion = trailing_still if trailing_still >= 10 else 0
            if sim_advanced:
                cur_all = _snap_dof_vec(snap)
                all_dof_delta = float(np.max(np.abs(cur_all - prev_all))) if cur_all.shape == prev_all.shape and cur_all.size else 1.0
                self._last_articulation_lockup = bool(max_cmd_delta > 0.02 and all_dof_delta < 1e-4)
            else:
                self._last_articulation_lockup = False
            bilat_comp = (
                self._bilateral_palm_compression(snap, left_arm_traj[-1], right_arm_traj[-1])
                if (
                    sim_advanced
                    and planner_used in ("move_both", "move_both_chain", "move_whole_body")
                    and wheels_traj is None
                )
                else None
            )
            if bilat_comp is not None:
                for a_chk in ("left", "right"):
                    self._latched_q_cmd[a_chk] = bilat_comp[a_chk][0].copy()
                    self._last_contact_stall.pop(a_chk, None)
            else:
                for a_chk, q_cmd_end in (("left", left_arm_traj[-1]), ("right", right_arm_traj[-1])):
                    if sim_advanced:
                        q_act = self.robot.clamp_q(a_chk, snap.arms[a_chk].joints)
                        err_vec = self.robot.fk(a_chk, q_act)[:3, 3] - self.robot.fk(a_chk, q_cmd_end)[:3, 3]
                        track_err_m = float(np.linalg.norm(err_vec))
                        dq_err = float(np.max(np.abs(q_act - q_cmd_end))) if q_act.size else 0.0
                        if track_err_m > 0.015 or dq_err > 0.09:
                            self._latched_q_cmd[a_chk] = q_act.copy()
                            self._last_contact_stall[a_chk] = round(track_err_m * 1000.0, 1)
                        else:
                            self._latched_q_cmd[a_chk] = q_cmd_end.copy()
                            self._last_contact_stall.pop(a_chk, None)
                            if not str(planner_used).startswith(("trace_surface", "compliant_insert")):
                                self._last_free_err[a_chk] = err_vec.copy()
                    else:
                        self._latched_q_cmd[a_chk] = q_cmd_end.copy()
                        self._last_contact_stall.pop(a_chk, None)
        if sim_advanced and self.robot.cfg_spec.is_dex_hand:
            for arm, eff in (("left", left_eff_traj), ("right", right_eff_traj)):
                previous = self._pad_contact.pop(arm, None)
                contact = pad_contact(self.robot, arm, snap.arms[arm], self._latched_eff(arm, prev_snap), eff[-1], previous)
                if contact:
                    self._pad_contact[arm] = contact
        # A held tool can engage a new load even when its jaw gap has been
        # constant for many moves. Remember only the last measured descent
        # under continuous closing force, never a requested or dry-run pose.
        self._loaded_descent.clear()
        self._steady_empty.clear()
        self._rigid_transfer.clear()
        for a, eff in (("left", left_eff_traj), ("right", right_eff_traj)):
            steady = np.allclose(eff, self._latched_eff(a, prev_snap), atol=1e-5)
            if sim_advanced and self.robot.eff_dim == 1:
                if steady and a in self._loaded_jaw and (wheels_traj is None or not np.any(wheels_traj)):
                    self._rigid_transfer[a] = (prev_snap.seq, snap.seq)
                if (steady and prev_snap.arms[a].grip <= .03 and not self._expected_holding.get(a)
                        and planner_used.startswith(("move_chain_", "move_to_", "move_point_", "move_both"))):
                    self._steady_empty.add(a)
                if not steady and a in self._loaded_jaw and np.allclose(eff[-1], self._latched_eff(a, prev_snap)):
                    # Opening and closing in one chain breaks load continuity
                    # even when the first and final effort commands match.
                    self._loaded_jaw.pop(a)
                    self._gap_samples.pop(a, None)
                    self._held_tip_local.pop(a, None)
            if (sim_advanced and self.robot.cfg_spec.chassis_dim == 0 and a in self._loaded_jaw
                    and planner_used in (f"move_point_{a}", f"move_to_{a}", f"move_chain_{a}")
                    and steady):
                command, gap = self._loaded_jaw[a]
                old, new = prev_snap.arms[a], snap.arms[a]
                down = old.grasp[:3, 3] - new.grasp[:3, 3]
                if (new.grip > command + 0.03 and 0.15 * gap < down[2] < self.robot.tip_reach
                        and down[2] > 0.96 * np.linalg.norm(down)
                        and np.linalg.norm(old.grasp[:3, :3] - new.grasp[:3, :3]) < 0.04):
                    self._loaded_descent.add(a)
            if a in self._face_anchor and (not self._expected_holding.get(a)
                    or not np.allclose(eff, self._latched_eff(a, prev_snap), atol=1e-5)):
                self._face_anchor.pop(a)
        self._latched_eff_cmd["left"] = left_eff_traj[-1].copy()
        self._latched_eff_cmd["right"] = right_eff_traj[-1].copy()
        # Keep only the inward component of a just-observed bilateral load.
        # Never retain a stalled arm command as a general motion setpoint.
        self._paired_lift = None
        self._stationary_squeeze = None
        self._opposed_rise = None
        self._last_submit_seq = -1
        self._last_submit_flange = {}
        self._last_submit_eff = {}
        if (sim_advanced and self.robot.cfg_spec.is_dex_hand
                and planner_used in ("move_both", "move_both_chain", "move_whole_body")
                and wheels_traj is None):
            self._paired_lift = self._lift_squeeze(prev_snap, snap, left_arm_traj[-1], right_arm_traj[-1])
            if self._paired_lift is None and planner_used in ("move_both", "move_both_chain"):
                candidate = self._palm_candidate(prev_snap, snap, left_arm_traj[-1], right_arm_traj[-1])
                if candidate is not None:
                    self._opposed_rise = (prev_snap.seq, candidate)
            if (
                self._paired_lift is None
                and self._opposed_rise is None
                and bilat_comp is not None
                and max(float(snap.arms[a].flange[2, 3] - prev_snap.arms[a].flange[2, 3]) for a in ARMS) < 0.015
            ):
                axis_s = snap.arms["left"].flange[:3, 3] - snap.arms["right"].flange[:3, 3]
                span_s = float(np.linalg.norm(axis_s[:2]))
                inset_s = min(0.005, 0.04 * span_s, 0.5 * min(bilat_comp["left"][1], bilat_comp["right"][1]))
                if inset_s > 0.002:
                    self._stationary_squeeze = _PalmLoad(
                        int(snap.seq), float(inset_s), {"left": 0.0, "right": 0.0}, span_s
                    )
        if sim_advanced and self.robot.eff_dim == 1:
            for a_pad in ARMS:
                if a_pad not in self._open_pads:
                    r_pad = open_pad_reach(self.robot, snap, a_pad)
                    if r_pad is not None:
                        self._open_pads[a_pad] = r_pad
        self._dispatches_total += 1
        self._last_submit_seq = int(getattr(snap, "seq", -1))
        self._last_submit_flange = {a: snap.arms[a].flange[:3, 3].copy() for a in ARMS}
        self._last_submit_eff = {a: snap.arms[a].raw_effector.copy() for a in ARMS}
        if capture_views and hasattr(self.runtime, "queue_current_views"):
            self.runtime.queue_current_views(view_cams, tag=planner_used)
        return snap

    def _pad_feedback(self, arm: str, joints: np.ndarray, q_cmd: np.ndarray, q_meas: np.ndarray) -> dict[str, Any]:
        """Compare at ONE wrist pose. Opposite deviations support a pinch; common motion does not."""
        target = self.robot.finger_array(arm, joints, q_cmd)[:, -2:]
        actual = self.robot.finger_array(arm, joints, q_meas)[:, -2:]
        best_mm, best_digit = 0.0, ""
        inward_mm, inward_digit = 0.0, ""
        delta_mm = {}
        for i, digit in enumerate(("index", "middle", "ring", "pinky"), start=1):
            # Contact can be at the distal joint while the pad pivots freely beyond the opening.
            for j in (-1, -2):
                axis = target[0, j] - target[i, j]
                span = float(np.linalg.norm(axis))
                if not np.isfinite(span) or span < 1e-6:
                    continue
                axis /= span
                dt = 1000.0 * float(axis @ (actual[0, j] - target[0, j]))
                df = 1000.0 * float(axis @ (target[i, j] - actual[i, j]))
                if j == -1:
                    delta_mm[digit] = round(1000.0 * (float(np.linalg.norm(actual[0,j] - actual[i,j])) - span), 1)
                    if min(dt, df) > 1.0 and dt + df > max(3.0, best_mm):
                        best_mm, best_digit = dt + df, digit
                if max(dt, df) < -1.0 and -dt - df > max(3.0, inward_mm):
                    inward_mm, inward_digit = -dt - df, digit
        return {"span_delta_mm": delta_mm, "opposed": best_digit or None, "spread_resisted": inward_digit or None}

    def jaw_load_uncertain(self, arm: str) -> bool:
        """A partial setpoint can match an empty jaw even after a previous hold."""
        load = self._loaded_jaw.get(arm)
        if load is None:
            return False
        command, gap = load
        return command > .03 and gap / self.robot.jaw_max_m - command <= min(.04, .2 * command)

    def _eval_grip_state(
        self,
        arm: str,
        snap_after: Snapshot,
        eff_tgt: np.ndarray | None = None,
    ) -> tuple[bool, str, str]:
        """Update expected holding state and detect live acquire / release / SLIP_EMPTY / GRIP_UNCLOSED transitions."""
        was_holding = bool(self._expected_holding.get(arm, False))
        g_after = float(snap_after.arms[arm].grip)
        if self.robot.cfg_spec.is_dex_hand and eff_tgt is None and was_holding:
            # Carrying a partial hand pose is not a command to close to a fist.
            eff_tgt = self._latched_eff(arm, snap_after)
        previous = self._loaded_jaw.pop(arm, None)
        baseline = self._gap_samples.pop(arm, ())
        if eff_tgt is not None:
            tgt_open = self.robot.wire_to_open_frac(arm, eff_tgt)
        elif previous is not None and was_holding:
            tgt_open = previous[0]
        else:
            tgt_open = 0.0 if was_holding else 1.0
        jaw_lag = abs(g_after - tgt_open)
        if self.robot.cfg_spec.is_dex_hand and eff_tgt is not None and tgt_open >= 0.70 and g_after < 0.55:
            # The requested opening was not reached. Retain conservative carry
            # margins until the hand actually opens or the state is re-observed.
            self._last_grip_diag[arm] = {"grip_converged": False, "jaw_lag_rad": round(jaw_lag, 4)}
            return False, "release_unconfirmed", f"HAND_OPEN_LAG: {arm} did not open; inspect before withdrawing"
        if eff_tgt is not None:
            now_expect = bool(tgt_open < 0.70)
            self._expected_holding[arm] = now_expect
            if not now_expect:
                self._held_tip_local.pop(arm, None)
                self._recent_follow_confirmed.pop(arm, None)
                if getattr(self.perceive, "workspace_field", None) is not None:
                    self.perceive.workspace_field.clear_held_extent(arm)

        if self.robot.cfg_spec.is_dex_hand:
            if eff_tgt is not None and tgt_open >= 0.70:
                self._last_grip_diag[arm] = {"grip_converged": bool(g_after >= 0.55), "jaw_lag_rad": round(jaw_lag, 4)}
                return False, ("released" if was_holding else "none"), ""
            if self._expected_holding.get(arm, False):
                q_meas = np.asarray(snap_after.arms[arm].raw_effector, dtype=np.float64).reshape(-1)
                q_cmd = np.asarray(eff_tgt if eff_tgt is not None else self._latched_eff(arm, snap_after), dtype=np.float64).reshape(-1)
                if q_meas.size == 20 and q_cmd.size == 20:
                    curl_idx = np.array([i for i in range(20) if i not in {1, 5, 9, 13, 17}], dtype=np.int64)
                    active = curl_idx[q_cmd[curl_idx] > 0.25]
                    if active.size > 0:
                        res = q_cmd[active] - q_meas[active]
                        p75_res = float(np.percentile(res, 75))
                        max_res = float(np.max(res))
                        mean_meas = float(np.mean(q_meas[active]))
                        self._last_grip_diag[arm] = {
                            "grip_converged": bool(mean_meas > 0.15),
                            "jaw_lag_rad": round(max(0.0, float(np.mean(np.abs(res)))), 4),
                        }
                        pad = self._pad_feedback(arm, snap_after.arms[arm].joints, q_cmd, q_meas)
                        self._last_grip_diag[arm]["pad_feedback"] = pad
                        if pad["opposed"] or ((p75_res > 0.04 or max_res > 0.07) and mean_meas > 0.15):
                            # Angular resistance alone can be table pressure, tracking
                            # lag, or a whole-hand wrap. Do not infer the object moved.
                            note = (f"HOLDING: {arm} thumb/{pad['opposed']} opposed" if pad["opposed"] else
                                    f"HOLDING_UNCONFIRMED: {arm} resistance; verify object follows a short lift")
                            return True, ("maintained" if was_holding else "acquired"), note
                        if pad["spread_resisted"]:
                            self._expected_holding[arm] = was_holding
                            return False, "contact", (f"SPREAD_RESISTED: {arm} thumb/{pad['spread_resisted']}; "
                                                      "check engagement and support before applying more travel")
                        if tgt_open < 0.15 and max_res < 0.02 and mean_meas > 0.45:
                            self._expected_holding[arm] = False
                            self._held_tip_local.pop(arm, None)
                            if getattr(self.perceive, "workspace_field", None) is not None:
                                self.perceive.workspace_field.clear_held_extent(arm)
                            return False, "closed_empty", "CLOSED_EMPTY: dexterous fingers closed with zero contact residual"
                if not was_holding:
                    self._expected_holding[arm] = False
                    return False, "none", f"PRE_SHAPED: {arm} no clear resistance; check contact before lifting"
                return False, "unverified", f"LOAD_UNCONFIRMED: {arm} low resistance; verify visually"
            self._last_grip_diag[arm] = {"grip_converged": True, "jaw_lag_rad": round(jaw_lag, 4)}
            return False, "none", ""

        if eff_tgt is not None and tgt_open >= 0.70:
            open_ok = bool(g_after >= 0.85)
            self._last_grip_diag[arm] = {"grip_converged": open_ok, "jaw_lag_rad": round(jaw_lag, 4)}
            adv_open = "GRIP_OPEN_LAG: jaws not yet wide open" if (was_holding and not open_ok) else ""
            return False, ("released" if was_holding else "none"), adv_open
        if self._expected_holding.get(arm, False):
            jaw_gap_m = g_after * float(self.robot.jaw_max_m)
            if g_after <= 0.03 or jaw_gap_m <= min(0.003, 0.04 * float(self.robot.jaw_max_m)):
                has_follow = arm in self._recent_follow_confirmed
                if was_holding and (g_after > tgt_open + 1e-4 or has_follow):
                    self._expected_holding[arm] = True
                    self._last_grip_diag[arm] = {"grip_converged": True, "jaw_lag_rad": round(jaw_lag, 4)}
                    return (
                        True,
                        "unverified",
                        f"THIN_PINCH_UNVERIFIED: {arm} jaws near 0 mm; verify thin-object follow visually",
                    )
                self._expected_holding[arm] = False
                self._held_tip_local.pop(arm, None)
                self._recent_follow_confirmed.pop(arm, None)
                if getattr(self.perceive, "workspace_field", None) is not None:
                    self.perceive.workspace_field.clear_held_extent(arm)
                self._last_grip_diag[arm] = {"grip_converged": True, "jaw_lag_rad": round(jaw_lag, 4)}
                if arm in self._steady_empty and not was_holding and tgt_open <= .03:
                    return False, "closed_empty", "CLOSED_EMPTY: jaws remained closed; verify contact in the view"
                return False, "hold_lost", "SLIP_EMPTY: jaws closed empty; inspect and open before re-grasping"
            if eff_tgt is not None and (
                (tgt_open <= 0.30 and g_after >= 0.90)
                or (tgt_open < 0.70 and g_after > max(0.90, tgt_open + 0.25))
            ):
                self._expected_holding[arm] = False
                self._held_tip_local.pop(arm, None)
                if getattr(self.perceive, "workspace_field", None) is not None:
                    self.perceive.workspace_field.clear_held_extent(arm)
                self._last_grip_diag[arm] = {"grip_converged": False, "jaw_lag_rad": round(jaw_lag, 4)}
                return (
                    False,
                    "close_lag_or_miss",
                    "GRIP_UNCLOSED: gripper remained wide open despite close command; verify jaw lag or target alignment",
                )
            self._last_grip_diag[arm] = {"grip_converged": True, "jaw_lag_rad": round(jaw_lag, 4)}
            # Following a partial opening command in free space does not
            # demonstrate contact. A load resists closing (positive residual).
            # Never discard an established hold just for following a new setpoint.
            if not was_holding and tgt_open > 0.03 and g_after - tgt_open <= min(0.04, 0.20 * tgt_open):
                self._expected_holding[arm] = False
                return False, "none", "PRE_SHAPED: no closing resistance; verify contact before lifting"
            self._loaded_jaw[arm] = (tgt_open, jaw_gap_m)
            self._gap_samples[arm] = (jaw_gap_m,)
            if was_holding and previous is not None and abs(tgt_open - previous[0]) < 0.01:
                gap_delta = jaw_gap_m - previous[1]
                # A sudden squeeze or widening may indicate slip or a new
                # obstruction. Keep carrying conservatively until loss is confirmed.
                shifted = abs(gap_delta) > max(0.0025, 0.25 * previous[1])
                # Small, stable loads can move substantially before the absolute
                # jump threshold trips. Learn a local noise floor at fixed effort.
                if abs(tgt_open - previous[0]) < 1e-6:
                    if not shifted and len(baseline) == 3:
                        median = sorted(baseline)[1]
                        noise = max(baseline) - min(baseline)
                        gap_delta = jaw_gap_m - median
                        shifted = abs(gap_delta) > max(0.001, 0.08 * median, 4 * noise)
                    if not shifted:
                        self._gap_samples[arm] = (*baseline[-2:], jaw_gap_m)
                if shifted:
                    self._last_grip_diag[arm]["jaw_delta_mm"] = round(gap_delta * 1000, 2)
                    return (True, "maintained", f"GRASP_SHIFT: {arm} gap {gap_delta * 1000:+.1f}mm "
                            "at unchanged command; inspect for slip or interference before continuing")
            if self.jaw_load_uncertain(arm):
                # Keep conservative carry margins, but do not claim a verified grasp.
                return False, "unverified", (f"LOAD_UNCONFIRMED: {arm} little closing resistance; "
                                             "check whether the load still follows")
            return True, ("maintained" if was_holding else "acquired"), "HOLDING"
        self._last_grip_diag[arm] = {"grip_converged": True, "jaw_lag_rad": round(jaw_lag, 4)}
        return False, "none", ""

    def _measured_errors(self, snap: Snapshot, goals: dict[str, tuple[str, np.ndarray]],
                         **extra: Any) -> dict[str, Any]:
        """Report actual endpoint errors only for commanded targets in base coordinates."""
        pose_errors = {}
        for arm, (frame, target) in goals.items():
            offset = self._frame_offset(frame, arm, snap=snap)
            actual = self.robot.fk(arm, snap.arms[arm].joints, offset_local=offset, q_waist=snap.waist)
            delta = 1000. * (actual[:3, 3] - target[:3, 3])
            rotation = Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3])
            pose_errors[arm] = dict(delta_mm=delta.round(2).tolist(),
                                    distance_mm=round(float(np.linalg.norm(delta)), 2),
                                    angle_deg=round(math.degrees(rotation.magnitude()), 2))
        if pose_errors:
            extra["pose_errors"] = pose_errors
        distance = max((e["distance_mm"] for e in pose_errors.values()), default=0.)
        angle = max((e["angle_deg"] for e in pose_errors.values()), default=0.)
        return dict(final_err_mm=distance, residual_err_mm=distance, rot_err_deg=angle, extra=extra)

    def _finish_report(
        self,
        rep: CADActReport,
        *,
        raise_on_fault: bool = False,
    ) -> CADActReport:
        if self.runtime is not None and "sim_steps" not in rep.extra:
            try:
                snap = self.runtime.latest_snapshot()
                rep.extra["sim_steps"] = int(getattr(snap, "step", 0))
            except Exception:
                pass
        # Single-arm actions can still disturb the stationary arm's load.
        # The per-chunk diagnostics tell us which hands were evaluated already.
        if rep.dispatches > 0 and self.runtime is not None:
            for arm in ARMS:
                if arm in self._last_grip_diag or not self._expected_holding.get(arm):
                    continue
                _, transition, note = self._eval_grip_state(arm, self.runtime.latest_snapshot())
                if transition in ('hold_lost', 'close_lag_or_miss'):
                    rep.ok, rep.reason, rep.held_transition = False, f'{arm}_{transition}', transition
                elif 'GRASP_SHIFT' not in note:
                    continue
                rep.advisory = '; '.join(filter(None, (rep.advisory, f'{arm}: {note}')))
        if self._last_contact_stall and "contact_stall_mm" not in rep.extra:
            rep.extra["contact_stall_mm"] = dict(self._last_contact_stall)
        if rep.dispatches > 0 and self._opposed_rise is not None and self._paired_lift is None:
            rep.extra["confirm_bilateral_lift"] = True
        if rep.dispatches > 0 and self._paired_lift is not None and "squeeze_available_mm" not in rep.extra:
            rep.extra["squeeze_available_mm"] = round(self._paired_lift.inset * 1000, 2)
            note = ("PALM_SUPPORT: both arms resisted inward pressure during lift. If the load followed, "
                    "turn with move_whole_body(q_waist=..., maintain_squeeze=True) before any single-arm "
                    "adjustment; a measured wrist pose can unload the grasp.")
            rep.advisory = f"{rep.advisory}; {note}" if rep.advisory else note
        elif rep.dispatches > 0 and self._stationary_squeeze is not None and "squeeze_available_mm" not in rep.extra:
            rep.extra["squeeze_available_mm"] = round(self._stationary_squeeze.inset * 1000, 2)
            rep.extra["bilateral_squeeze_ready"] = True
            note = (
                "BILATERAL_SQUEEZE_READY: both palms resisted symmetric inward squeeze; "
                "lift with move_both_chain(..., maintain_squeeze=True) or move_whole_body(q_waist=..., maintain_squeeze=True)."
            )
            rep.advisory = f"{rep.advisory}; {note}" if rep.advisory else note
        if rep.dispatches > 0 and self._last_history_diag:
            rep.extra.update(self._last_history_diag)
        if rep.dispatches > 0 and self._last_grip_diag:
            pads = {arm: v["pad_feedback"] for arm, v in self._last_grip_diag.items() if "pad_feedback" in v}
            if pads:
                rep.extra["pad_feedback"] = pads
            if "grip_converged" not in rep.extra:
                rep.extra["grip_converged"] = all(bool(d.get("grip_converged", True)) for d in self._last_grip_diag.values())
            if "jaw_lag_rad" not in rep.extra:
                rep.extra["jaw_lag_rad"] = max(float(d.get("jaw_lag_rad", 0.0)) for d in self._last_grip_diag.values())
            shifts = {arm: d["jaw_delta_mm"] for arm, d in self._last_grip_diag.items() if "jaw_delta_mm" in d}
            if shifts:
                # Retain conservative carry protection, but do not certify a
                # stable landmark-to-gripper transform for a dependent move.
                rep.extra["jaw_delta_mm"] = shifts
                rep.settled = False
        if rep.dispatches > 0 and self._plane_change and 'work_plane_change' not in rep.extra:
            rep.extra['work_plane_change'] = self._plane_change
            note = 'WORK_PLANE_SHIFT: remeasure both sides before approaching; base may have rocked'
            rep.advisory = '; '.join(filter(None, (rep.advisory, note)))
        if rep.dispatches > 0 and self._pad_contact:
            for arm, contact in self._pad_contact.items():
                pads = rep.extra.setdefault("pad_feedback", {}).setdefault(arm, {})
                pads.setdefault("opposed", None)
                pads.update(contact)
                if contact['shifted']:
                    note = f"PAD_SHIFT: {arm} {contact['pair']} lost balance; check support before rotating farther"
                    rep.advisory = '; '.join(filter(None, (rep.advisory, note)))
        if rep.dispatches > 0 and self.robot.cfg_spec.is_dex_hand and rep.extra.get("pad_feedback"):
            current = self.runtime.latest_snapshot()
            for arm, pad in rep.extra["pad_feedback"].items():
                pair = pad.get("pair") or (f"thumb/{pad['opposed']}" if pad.get("opposed") else None)
                if pair is None:
                    continue
                try:
                    pad["surface_gap"] = self.pad_geometry(arm, pairs=[pair.split("/")])["pairs"][pair]
                    pad["commanded_surface_gap"] = self.pad_geometry(
                        arm, hand=self._latched_eff(arm, current), pairs=[pair.split("/")],
                    )["pairs"][pair]
                except PadGeometryUnavailable:
                    pass  # Proprioceptive feedback remains available without the meshes.
        if rep.dispatches > 0 and self._last_articulation_lockup:
            rep.extra["articulation_lockup"] = True
            msg_lk = "ARTICULATION_LOCKUP: all robot DOFs frozen despite nonzero command; retract/clear obstacle"
            if "ARTICULATION_LOCKUP" not in rep.advisory:
                rep.advisory = f"{rep.advisory}; {msg_lk}" if rep.advisory else msg_lk
        stall_vals = rep.extra.get("contact_stall_mm") or {}
        # A dispatched command is not evidence of reaching the requested pose.
        # Keep ok for callers that deliberately probe a surface, but surface a
        # missed approach even on an open hand. Never flag a stale dry run.
        if rep.dispatches and (rep.extra.get("articulation_lockup") or rep.held_transition == "release_unconfirmed"):
            rep.settled = False
        # A fingertip may miss its intended approach without a large flange
        # stall. Keep this distinct from a confirmed mechanical obstruction.
        clean_bilateral_sq = bool(
            self._stationary_squeeze is not None
            and not stall_vals
            and not rep.extra.get("articulation_lockup")
            and rep.rot_err_deg <= 6.0
        )
        if rep.dispatches and rep.extra.get("pose_errors") and (not clean_bilateral_sq) and (rep.final_err_mm > 10. or rep.rot_err_deg > 6.):
            rep.settled = False
            if "POSE_MISS" not in rep.advisory:
                rep.advisory = "; ".join(filter(None, (rep.advisory, "POSE_MISS: check measured pose before proceeding")))
        if rep.dispatches and any(float(v) > 35.0 for v in stall_vals.values()):
            rep.settled = False
            msg = ("CONTACT_STALL: high resistance; retract along surface normal and reduce press depth"
                   if rep.grasped else "CONTACT_STALL: pose not reached; inspect before closing or withdrawing")
            if self.runtime is not None:
                try:
                    snap_st = self.runtime.latest_snapshot()
                    near_lim = False
                    for a_st, st_mm in stall_vals.items():
                        if float(st_mm) > 35.0 and a_st in snap_st.arms:
                            q_m = self.robot.clamp_q(a_st, snap_st.arms[a_st].joints)
                            if q_m.size and float(np.min(np.minimum(q_m - self.robot.q_min[a_st], self.robot.q_max[a_st] - q_m))) < 0.12:
                                near_lim = True
                                break
                    if near_lim:
                        w_hint = self._waist_reach_hint(snap_st)
                        if w_hint:
                            msg = f"{msg}{w_hint}"
                except Exception:
                    pass
            if "CONTACT_STALL" not in rep.advisory:
                rep.advisory = f"{rep.advisory}; {msg}" if rep.advisory else msg
        self.last_report = rep
        if rep.dispatches > 0:
            self._last_execution = rep
        if rep.dispatches > 0 and hasattr(self.runtime, "on_motion_report"):
            self.runtime.on_motion_report(rep)
        if (not rep.ok) and raise_on_fault:
            raise CADMotionFault(rep)
        return rep

    def move_to(
        self,
        arm: str,
        xyz_or_T: Any,
        grip: Any = None,
        steps: int | None = None,
        capture_views: bool = True,
        yaw_rad: float | None = None,
        pitch_rad: float | None = None,
        approach: str = "auto",
        free_roll: bool = False,
        align_axis: Sequence[float] | np.ndarray | None = None,
        frame: str = "grasp",
        linear: bool | None = None,
        dry_run: bool = False,
        gentle: bool = False,
        gap_m: float | None = None,
        hand: Any = None,
        portal: bool = True,
        speed_scale: float | None = None,
        dynamic: bool = False,
        min_clearance_m: float | None = None,
        capture_history: bool | None = None,
        raise_on_fault: bool = False,
    ) -> CADActReport:
        """Move `arm` smoothly to target pose (plus optional portal lift & grip/hand) in 1 dispatch."""
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")

        snap = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap)
        q_cur = self._latched_q(arm, snap)
        other_arm = "right" if arm == "left" else "left"
        q_other = self._stationary_q(other_arm, snap)
        eff_cur = self._latched_eff(arm, snap)
        eff_other = self._latched_eff(other_arm, snap)
        eff_tgt = self._resolve_eff_target(arm, snap, grip=grip, hand=hand, gap_m=gap_m)
        eff_frame = str(xyz_or_T.get("frame", frame)) if isinstance(xyz_or_T, dict) else frame

        T_ref_des, T_fl_des, q_goal, ik_ok, pe, re = self._resolve_target_pose(
            arm,
            xyz_or_T,
            q_cur,
            yaw_rad=yaw_rad,
            pitch_rad=pitch_rad,
            approach=approach,
            free_roll=free_roll,
            align_axis=align_axis,
            frame=eff_frame,
            snap=snap,
            hand_q=eff_tgt,
        )
        pos_err_mm = float(pe) * 1000.0
        rot_err_deg = math.degrees(float(re))
        if not ik_ok or pos_err_mm > 20.0:
            self.ledger.record(arm, T_fl_des[:3, 3], "ik_unreachable")
            return self._finish_report(
                CADActReport(
                    ok=False,
                    steps=0,
                    final_err_mm=round(pos_err_mm, 2),
                    rot_err_deg=round(rot_err_deg, 2),
                    planner_used=f"move_to_{arm}",
                    reason=f"ik_unreachable (pos_err={pos_err_mm:.1f}mm, rot_err={rot_err_deg:.1f}deg){self._waist_reach_hint(snap)}",
                ),
                raise_on_fault=raise_on_fault,
            )

        # Inter-arm collision pre-check (includes Wuji finger capsules & held-object margin)
        g_cur = snap.arms[arm].grip
        g_other = snap.arms[other_arm].grip
        clr_thresh = self._resolve_clr_thresh(min_clearance_m)
        eff_pre = eff_tgt if eff_tgt is not None else eff_cur
        clr_ok, obb_gap = self._check_inter_arm_clearance(
            q_goal if arm == "left" else q_other,
            g_cur if arm == "left" else g_other,
            q_goal if arm == "right" else q_other,
            g_cur if arm == "right" else g_other,
            snap=snap,
            min_clearance_m=clr_thresh,
            q_hand_left=(eff_pre if arm == "left" else eff_other),
            q_hand_right=(eff_pre if arm == "right" else eff_other),
        )
        if not clr_ok:
            return self._finish_report(
                CADActReport(
                    ok=False,
                    steps=0,
                    final_err_mm=round(pos_err_mm, 2),
                    rot_err_deg=round(rot_err_deg, 2),
                    planner_used=f"move_to_{arm}",
                    reason=f"inter_arm_collision_precheck (gap={obb_gap*1000:.1f}mm)",
                ),
                raise_on_fault=raise_on_fault,
            )

        # Check workspace elevation portal lift (lift -> transit -> descend in the same single chunk!)
        spd = self._resolve_speed_scale(speed_scale, gentle=gentle, dynamic=dynamic, snap=snap)
        T_fl_start = self.robot.fk(arm, q_cur)
        ws = getattr(self.perceive, "workspace_field", None)
        segs: list[np.ndarray] = []

        need_portal = False
        z_clear = 0.0
        eff_d_min = 0.0
        if portal and ws is not None:
            ws.has_live_surface(snap)
            held_d, held_r = ws.get_held_extent(arm)
            eff_d_min, eff_r_min = held_d, held_r
            # Account for physical gripper/5-finger hand drop below flange + wide open finger XY span
            for q_chk, T_chk, eff_chk in ((q_cur, T_fl_start, eff_cur), (q_goal, T_fl_des, eff_pre)):
                p_tip_chk = T_chk[:3, 3] + T_chk[:3, :3] @ self.robot.tip_offset_xyz
                eff_d_min = max(eff_d_min, float(T_chk[2, 3] - p_tip_chk[2]))
                if self.robot.cfg_spec.is_dex_hand:
                    for p_ft in self.robot.finger_tips_fk(arm, q_chk, eff_chk).values():
                        eff_d_min = max(eff_d_min, float(T_chk[2, 3] - p_ft[2]))
                        eff_r_min = max(eff_r_min, float(math.hypot(p_ft[0] - T_chk[0, 3], p_ft[1] - T_chk[1, 3])) + 0.012)
            need_portal, z_clear = ws.needs_portal_lift(
                T_fl_start[:3, 3], T_fl_des[:3, 3], held_drop_m=eff_d_min, held_radius_m=eff_r_min
            )

        try:
            if need_portal and z_clear > max(T_fl_start[2, 3], T_fl_des[2, 3]) + 0.02:
                T_w1 = T_fl_start.copy()
                T_w1[2, 3] = max(T_w1[2, 3], z_clear)
                q_w1, ok1, _, _ = self.robot.solve_ik(arm, T_w1, q_cur)
                T_w2 = T_fl_des.copy()
                T_w2[2, 3] = max(T_w2[2, 3], z_clear)
                q_w2, ok2, _, _ = self.robot.solve_ik(arm, T_w2, q_w1 if ok1 else q_goal)
                if ok1 and ok2:
                    try:
                        segs = [
                            self._plan_segment_joints(arm, q_cur, self.robot.fk(arm, q_w1), q_w1, linear=True, speed_scale=spd, dynamic=dynamic),
                            self._plan_segment_joints(arm, q_w1, self.robot.fk(arm, q_w2), q_w2, linear=False, speed_scale=spd, dynamic=dynamic),
                            self._plan_segment_joints(arm, q_w2, T_fl_des, q_goal, linear=True, speed_scale=spd, dynamic=dynamic),
                        ]
                    except _LinearIKFailed:
                        # The auxiliary portal failed, not necessarily the commanded
                        # motion. The direct proposal still passes both sweep checks.
                        segs = []
            if not segs:
                segs.append(self._plan_segment_joints(arm, q_cur, T_fl_des, q_goal, linear=linear, speed_scale=spd, dynamic=dynamic))
        except _LinearIKFailed as exc:
            return self._finish_report(
                CADActReport(
                    ok=False,
                    steps=0,
                    final_err_mm=round(pos_err_mm, 2),
                    rot_err_deg=round(rot_err_deg, 2),
                    planner_used=f"move_to_{arm}",
                    reason=str(exc),
                ),
                raise_on_fault=raise_on_fault,
            )

        arm_traj = np.vstack(segs)
        max_chain = _effective_max_ticks(snap)
        if steps is not None and int(steps) > (1 if dynamic else 4):
            # Resample arm trajectory to caller-requested duration if specified
            min_req = 2 if dynamic else 6
            n_req = max(min_req, min(max_chain - 10, int(steps)))
            arm_traj = self._retime_waypoint(q_cur, arm_traj, n_req)

        floor = self._transfer_tick_floor(arm, q_cur, arm_traj, snap, dynamic)
        if floor > len(arm_traj):
            arm_traj = self._retime_waypoint(q_cur, arm_traj, floor)
        settle = self._settle_ticks(dynamic=dynamic, snap=snap)
        arm_traj, eff_traj, tail_len = self._assemble_arm_and_effector(
            arm, q_cur, arm_traj, q_goal, eff_cur, eff_tgt, settle, dynamic=dynamic, max_total_ticks=max_chain
        )
        H = arm_traj.shape[0]

        eff_other_traj = np.repeat(eff_other[None, :], H, axis=0)
        mid_ok, mid_gap = self._check_single_arm_traj_clearance(
            arm,
            arm_traj,
            q_other,
            snap,
            clr_thresh,
            eff_traj=eff_traj,
            eff_other=eff_other_traj,
        )
        if not mid_ok:
            return self._finish_report(
                CADActReport(
                    ok=False,
                    steps=0,
                    final_err_mm=round(pos_err_mm, 2),
                    rot_err_deg=round(rot_err_deg, 2),
                    planner_used=f"move_to_{arm}",
                    reason=f"mid_trajectory_inter_arm_collision ({mid_gap*1000:.1f}mm)",
                ),
                raise_on_fault=raise_on_fault,
            )

        tgt_xy_sc = (float(T_ref_des[0, 3]), float(T_ref_des[1, 3]))
        blocked = "" if dynamic else self._sweep_obstruction(arm, arm_traj, eff_traj, snap)
        sc_ok, _, sc_reason = self._check_arm_scene_clearance(arm, arm_traj, snap, target_xy=tgt_xy_sc, eff_traj=eff_traj)
        arc_dips_low = False
        arc_hits_ws = False
        min_tip_z_orig = 1e9
        arc_xy_pts: list[tuple[float, float]] = []
        move_ticks_orig = int(arm_traj.shape[0]) - int(tail_len)
        z_tip_start = float(T_fl_start[2, 3] + (T_fl_start[:3, :3] @ self.robot.tip_offset_xyz)[2])
        z_tip_goal = float(T_fl_des[2, 3] + (T_fl_des[:3, :3] @ self.robot.tip_offset_xyz)[2])
        used_portal = len(segs) > 1
        if portal and not used_portal and (not dynamic) and (linear is not True) and move_ticks_orig >= 4:
            z_min_end = min(z_tip_start, z_tip_goal)
            dip_floor = (
                max(float(self.robot.table_z) + 0.015, z_min_end - 0.020)
                if z_min_end >= float(self.robot.table_z) + 0.015
                else (z_min_end - 0.015)
            )
            arc_idxs = np.round(np.linspace(0, move_ticks_orig - 1, 9)).astype(int)[1:-1]
            for idx_a in arc_idxs:
                T_s = self.robot.fk(arm, arm_traj[int(idx_a)])
                p_g = T_s[:3, 3] + T_s[:3, :3] @ self.robot.grasp_offset_xyz
                p_t = T_s[:3, 3] + T_s[:3, :3] @ self.robot.tip_offset_xyz
                z_low = min(float(p_g[2]), float(p_t[2]))
                min_tip_z_orig = min(min_tip_z_orig, z_low)
                pt_x, pt_y, pt_z = float(p_t[0]), float(p_t[1]), float(p_t[2])
                arc_xy_pts.append((pt_x, pt_y))
                if z_low < dip_floor:
                    arc_dips_low = True
                if ws is not None and ws.has_obstacles():
                    if (
                        math.hypot(pt_x - tgt_xy_sc[0], pt_y - tgt_xy_sc[1]) > 0.06
                        and math.hypot(pt_x - float(T_fl_start[0, 3]), pt_y - float(T_fl_start[1, 3])) > 0.06
                    ):
                        if pt_z < ws.query_box_max_z(pt_x - 0.04, pt_y - 0.04, pt_x + 0.04, pt_y + 0.04) + 0.035:
                            arc_hits_ws = True

        # Height-only warnings during local contact should not add a detour. A
        # confirmed 3D crossing warrants replanning even if the first portal ran.
        lateral = float(np.linalg.norm(T_fl_start[:2, 3] - T_fl_des[:2, 3]))
        warn_transit = not sc_ok and not need_portal and lateral > self.robot.jaw_max_m
        if portal and not dynamic and (blocked or (not used_portal and (warn_transit or arc_dips_low or arc_hits_ws))):
            if ws is not None and ws.has_obstacles():
                xs_box = [float(T_fl_start[0, 3]), float(T_fl_des[0, 3])] + [p[0] for p in arc_xy_pts]
                ys_box = [float(T_fl_start[1, 3]), float(T_fl_des[1, 3])] + [p[1] for p in arc_xy_pts]
                ws_pk = ws.query_box_max_z(min(xs_box) - 0.08, min(ys_box) - 0.08, max(xs_box) + 0.08, max(ys_box) + 0.08)
            else:
                ws_pk = float(self.robot.table_z)
            held_d_r = float(ws.get_held_extent(arm)[0]) if ws is not None else 0.0
            z_cands = (
                max(float(T_fl_start[2, 3]) + 0.06, float(T_fl_des[2, 3]) + 0.12, float(ws_pk) + max(held_d_r, 0.12)),
                max(float(T_fl_start[2, 3]) + 0.04, float(T_fl_des[2, 3]) + 0.08, float(ws_pk) + 0.08),
                max(float(T_fl_start[2, 3]) + 0.04, float(T_fl_des[2, 3]) + 0.04, float(ws_pk) + 0.04),
                max(float(T_fl_start[2, 3]), float(T_fl_des[2, 3]), float(ws_pk) + 0.02),
            )
            if blocked:
                z_cands = (max(T_fl_start[2, 3], T_fl_des[2, 3], ws_pk + eff_d_min + ws.portal_margin_m), *z_cands)
            for z_retry in z_cands:
                T_w1r = T_fl_start.copy()
                T_w1r[2, 3] = max(float(T_w1r[2, 3]), float(z_retry))
                q_w1r, ok1r, _, _ = self.robot.solve_ik(arm, T_w1r, q_cur)
                T_w2r = T_fl_des.copy()
                T_w2r[2, 3] = max(float(T_w2r[2, 3]), float(z_retry))
                q_w2r, ok2r, _, _ = self.robot.solve_ik(arm, T_w2r, q_w1r if ok1r else q_goal)
                if not (ok1r and ok2r):
                    continue
                if float(np.max(np.abs(q_w1r - q_cur))) >= 1.8 or float(np.max(np.abs(q_w2r - q_goal))) >= 1.8:
                    continue
                try:
                    segs_r = [
                        self._plan_segment_joints(arm, q_cur, self.robot.fk(arm, q_w1r), q_w1r, linear=True, speed_scale=spd, dynamic=dynamic),
                        self._plan_segment_joints(arm, q_w1r, self.robot.fk(arm, q_w2r), q_w2r, linear=False, speed_scale=spd, dynamic=dynamic),
                        self._plan_segment_joints(arm, q_w2r, T_fl_des, q_goal, linear=True, speed_scale=spd, dynamic=dynamic),
                    ]
                    arm_traj_r = np.vstack(segs_r)
                    arm_traj_r, eff_traj_r, tail_r = self._assemble_arm_and_effector(
                        arm, q_cur, arm_traj_r, q_goal, eff_cur, eff_tgt, settle, dynamic=dynamic, max_total_ticks=max_chain
                    )
                    H_r = arm_traj_r.shape[0]
                    eff_other_r = np.repeat(eff_other[None, :], H_r, axis=0)
                    m_ok_r, _ = self._check_single_arm_traj_clearance(
                        arm, arm_traj_r, q_other, snap, clr_thresh, eff_traj=eff_traj_r, eff_other=eff_other_r
                    )
                    if not m_ok_r:
                        continue
                    if self._sweep_obstruction(arm, arm_traj_r, eff_traj_r, snap):
                        continue
                    sc_ok_r, _, sc_reason_r = self._check_arm_scene_clearance(
                        arm, arm_traj_r, snap, target_xy=tgt_xy_sc, eff_traj=eff_traj_r,
                    )
                    move_r = max(1, int(arm_traj_r.shape[0]) - int(tail_r))
                    idxs_r = np.round(np.linspace(0, move_r - 1, 9)).astype(int)[1:-1] if move_r >= 4 else range(move_r)
                    min_tip_z_retry = min(
                        min(
                            float((T_r[:3, 3] + T_r[:3, :3] @ self.robot.grasp_offset_xyz)[2]),
                            float((T_r[:3, 3] + T_r[:3, :3] @ self.robot.tip_offset_xyz)[2]),
                        )
                        for T_r in (self.robot.fk(arm, arm_traj_r[int(ir)]) for ir in idxs_r)
                    )
                    accept_retry = (
                        (min_tip_z_retry > min_tip_z_orig + 0.015 or (arc_hits_ws and sc_ok_r))
                        if (arc_dips_low or arc_hits_ws)
                        else bool(sc_ok_r)
                    )
                    if accept_retry or (blocked and not arc_dips_low):
                        arm_traj, eff_traj, tail_len, H, eff_other_traj = arm_traj_r, eff_traj_r, tail_r, H_r, eff_other_r
                        sc_ok, sc_reason, blocked = sc_ok_r, sc_reason_r, ""
                        break
                except _LinearIKFailed:
                    pass
        if blocked:
            return self._finish_report(
                CADActReport(ok=False, planner_used=f"move_to_{arm}", reason=blocked), raise_on_fault=raise_on_fault,
            )
        sc_warn = f"SCENE_CLEARANCE_WARN({sc_reason})" if not sc_ok else ""

        if dry_run:
            arm_sched = self._arm_schedule(arm, q_cur, arm_traj, snap)
            dry_adv = sc_warn
            if arm_sched.get("joint_margin_deg", 99.0) < 5.0:
                w_hint = self._waist_reach_hint(snap)
                if w_hint:
                    lim_note = f"NEAR_JOINT_LIMIT ({arm_sched['joint_margin_deg']:.1f}deg){w_hint}"
                    dry_adv = f"{dry_adv}; {lim_note}" if dry_adv else lim_note
            return self._finish_report(
                CADActReport(
                    ok=True,
                    steps=0,
                    dispatches=0,
                    final_err_mm=round(pos_err_mm, 2),
                    rot_err_deg=round(rot_err_deg, 2),
                    jaw_gap_m=round(self.robot.gap_for_open_frac(self.robot.wire_to_open_frac(arm, eff_tgt if eff_tgt is not None else eff_cur)), 4),
                    advisory=dry_adv,
                    planner_used=f"dry_move_to_{arm}",
                    extra={"planned_steps": int(H), **arm_sched,
                           **self._jaw_schedule(arm, eff_cur, eff_traj)},
                )
            )

        q_other_traj = np.repeat(q_other[None, :], H, axis=0)
        snap_after = self._submit_chunk(
            left_arm_traj=arm_traj if arm == "left" else q_other_traj,
            right_arm_traj=arm_traj if arm == "right" else q_other_traj,
            left_eff_traj=eff_traj if arm == "left" else eff_other_traj,
            right_eff_traj=eff_traj if arm == "right" else eff_other_traj,
            planner_used=f"move_to_{arm}",
            capture_views=capture_views,
            capture_history=capture_history,
            view_cams=("head", f"{arm}_wrist"),
        )
        errors = self._measured_errors(snap_after, {arm: (eff_frame, T_ref_des)})
        g_after = float(snap_after.arms[arm].grip)
        grasped, h_trans, h_adv = self._eval_grip_state(arm, snap_after, eff_tgt)
        report = CADActReport(
            ok=True,
            steps=H,
            dispatches=1,
            **errors,
            jaw_gap_m=round(self.robot.gap_for_open_frac(g_after), 4),
            grasped=grasped,
            settled=True,
            held_transition=h_trans,
            advisory="; ".join(x for x in (h_adv, sc_warn) if x),
            planner_used=f"move_to_{arm}",
        )
        # A single stroke can change the grip before a later chain starts.
        # Only monitor loads for which a broad tool face was already seen.
        if arm in self._face_anchor and np.allclose(eff_traj, eff_cur, atol=1e-5):
            self._face_feedback(arm, snap, snap_after, report)
        return self._finish_report(report)

    def jaw_extent(self, arm: str, T=None, grip=None) -> dict[str, Any]:
        """Estimate distal inner points for a grasp-frame pose and 0..1 opening, in base_link.

        Uses open wrist depth plus the URDF linkage, falling back to nominal URDF pad reach
        when wrist depth is unavailable. Defaults to measured pose and opening.
        """
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        snap = self.runtime.latest_snapshot()
        state = snap.arms[arm]
        if arm not in self._open_pads:
            reach = open_pad_reach(self.robot, snap, arm)
            if reach is not None:
                self._open_pads[arm] = reach
        reach_use = self._open_pads.get(arm)
        source = "wrist_depth"
        if reach_use is None and not self.robot.cfg_spec.is_dex_hand and self.robot.eff_dim == 1:
            reach_use = (
                float(nominal_open_pad_reach(self.robot))
                if nominal_open_pad_reach is not None
                else max(0.012, float((self.robot.tip_offset_xyz - self.robot.grasp_offset_xyz) @ self.robot.u_fwd))
            )
            source = "nominal_urdf"
        if reach_use is not None:
            pose = state.grasp if T is None else np.asarray(T, dtype=float).reshape(4, 4)
            eff = state.raw_effector if grip is None else self.robot.coerce_effector_cmd(arm, grip)
            projection = pad_projection(self.robot, arm, eff, reach_use, pose)
            if projection is not None:
                out = dict(ok=True, steps=0, **projection)
                if source != "wrist_depth":
                    out["source"] = source
                return out
        return dict(ok=False, steps=0, reason="no_open_pad_depth_or_unsupported_linkage")

    def move_both(
        self,
        left: Any = None,
        right: Any = None,
        left_grip: Any = None,
        right_grip: Any = None,
        steps: int | None = None,
        capture_views: bool = True,
        left_yaw_rad: float | None = None,
        right_yaw_rad: float | None = None,
        pitch_rad: float | None = None,
        approach: str = "auto",
        free_roll: bool = False,
        frame: str = "grasp",
        linear: bool | None = None,
        dry_run: bool = False,
        gentle: bool = False,
        left_gap_m: float | None = None,
        right_gap_m: float | None = None,
        left_hand: Any = None,
        right_hand: Any = None,
        min_clearance_m: float | None = None,
        capture_history: bool | None = None,
        raise_on_fault: bool = False,
        left_pitch_rad: float | None = None,
        right_pitch_rad: float | None = None,
    ) -> CADActReport:
        """Execute coordinated bimanual left+right motion and effector targets in ONE dispatch."""
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        snap = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap)

        tgt_specs = {"left": (left, left_yaw_rad), "right": (right, right_yaw_rad)}
        q_cur_map = {
            arm: (self._latched_q(arm, snap) if tgt_specs[arm][0] is not None else self._stationary_q(arm, snap))
            for arm in ARMS
        }
        eff_cur_map = {arm: self._latched_eff(arm, snap) for arm in ARMS}
        eff_frames = {
            arm: (str(tgt_specs[arm][0].get("frame", frame)) if isinstance(tgt_specs[arm][0], dict) else frame)
            for arm in ARMS
        }
        eff_tgts = {
            "left": self._resolve_eff_target("left", snap, grip=left_grip, hand=left_hand, gap_m=left_gap_m),
            "right": self._resolve_eff_target("right", snap, grip=right_grip, hand=right_hand, gap_m=right_gap_m),
        }

        q_goals: dict[str, np.ndarray] = {}
        T_fl_goals: dict[str, np.ndarray] = {}
        T_ref_goals: dict[str, np.ndarray] = {}
        errs_mm: list[float] = []
        spd = self._resolve_speed_scale(None, gentle=gentle, snap=snap)

        for arm in ARMS:
            raw_t, yaw_a = tgt_specs[arm]
            pitch_a = left_pitch_rad if arm == 'left' else right_pitch_rad
            if raw_t is None:
                q_goals[arm] = q_cur_map[arm].copy()
                T_fl_goals[arm] = self.robot.fk(arm, q_goals[arm])
                T_ref_goals[arm] = self.robot.fk(arm, q_goals[arm], offset_local=self._frame_offset(eff_frames[arm], arm, snap=snap))
                continue
            T_ref, T_fl, q_g, ik_ok, pe, re = self._resolve_target_pose(
                arm,
                raw_t,
                q_cur_map[arm],
                yaw_rad=yaw_a,
                pitch_rad=pitch_rad if pitch_a is None else pitch_a,
                approach=approach,
                free_roll=free_roll,
                frame=eff_frames[arm],
                snap=snap,
                hand_q=eff_tgts[arm],
            )
            if (not ik_ok) or (pe * 1000.0 > 20.0):
                return self._finish_report(
                    CADActReport(
                        ok=False,
                        steps=0,
                        final_err_mm=round(pe * 1000.0, 2),
                        rot_err_deg=round(math.degrees(re), 2),
                        planner_used="move_both",
                        reason=f"{arm}_ik_unreachable ({pe*1000:.1f}mm){self._waist_reach_hint(snap)}",
                    ),
                    raise_on_fault=raise_on_fault,
                )
            q_goals[arm] = q_g
            T_fl_goals[arm] = T_fl
            T_ref_goals[arm] = T_ref
            errs_mm.append(float(pe * 1000.0))

        clr_thresh = self._resolve_clr_thresh(min_clearance_m)
        eff_l_pre = eff_tgts["left"] if eff_tgts["left"] is not None else eff_cur_map["left"]
        eff_r_pre = eff_tgts["right"] if eff_tgts["right"] is not None else eff_cur_map["right"]
        clr_ok, obb_gap = self._check_inter_arm_clearance(
            q_goals["left"],
            snap.arms["left"].grip,
            q_goals["right"],
            snap.arms["right"].grip,
            snap=snap,
            min_clearance_m=clr_thresh,
            q_hand_left=eff_l_pre,
            q_hand_right=eff_r_pre,
        )
        if not clr_ok:
            return self._finish_report(
                CADActReport(ok=False, planner_used="move_both", reason=f"bimanual_collision ({obb_gap*1000:.1f}mm)"),
                raise_on_fault=raise_on_fault,
            )

        try:
            seg_l = self._plan_segment_joints("left", q_cur_map["left"], T_fl_goals["left"], q_goals["left"], linear=linear, speed_scale=spd) if left is not None else q_cur_map["left"][None, :]
            seg_r = self._plan_segment_joints("right", q_cur_map["right"], T_fl_goals["right"], q_goals["right"], linear=linear, speed_scale=spd) if right is not None else q_cur_map["right"][None, :]
        except _LinearIKFailed as exc:
            return self._finish_report(
                CADActReport(ok=False, steps=0, planner_used="move_both", reason=str(exc)),
                raise_on_fault=raise_on_fault,
            )
        move_len = max(seg_l.shape[0], seg_r.shape[0], MIN_MOVE_TICKS if (left is not None or right is not None) else 4)
        if steps is not None and int(steps) > 4:
            move_len = max(6, min(MAX_CHAIN_TICKS - 10, int(steps)))

        for arm, seg in (("left", seg_l), ("right", seg_r)):
            move_len = max(move_len, self._transfer_tick_floor(arm, q_cur_map[arm], seg, snap, False))

        # Segments omit the starting command. Include that sample during
        # retiming so both arms reach their goals at the same time, even
        # when one segment contains just a single control point.
        seg_l = self._retime_waypoint(q_cur_map["left"], seg_l, move_len)
        seg_r = self._retime_waypoint(q_cur_map["right"], seg_r, move_len)
        # A linear flange path can sweep the held pads sideways during a turn.
        # Refine only a maintained bilateral pinch, before both clearance checks.
        if (linear and left is not None and right is not None and self._substep_retiming(snap)[0]
                and all(a in self._pad_contact and min(self._pad_contact[a]['outward_mm']) > 0
                        and (eff_tgts[a] is None or np.allclose(eff_tgts[a], eff_cur_map[a])) for a in ARMS)):
            seg_l, seg_r = (center_pinch(self.robot, a, snap.arms[a], self._pad_contact[a]['pair'],
                                         q_cur_map[a], seg, MAX_JOINT_STEP_RAD)
                            for a, seg in zip(ARMS, (seg_l, seg_r)))
        settle_mb = self._settle_ticks(snap=snap)
        eff_l, tail_l = self._build_effector_traj("left", eff_cur_map["left"], eff_tgts["left"], move_len, settle_mb)
        eff_r, tail_r = self._build_effector_traj("right", eff_cur_map["right"], eff_tgts["right"], move_len, settle_mb)
        tail = max(tail_l, tail_r)
        H = move_len + tail
        if eff_l.shape[0] < H:
            eff_l = np.vstack([eff_l, np.repeat(eff_l[-1:], H - eff_l.shape[0], axis=0)])
        if eff_r.shape[0] < H:
            eff_r = np.vstack([eff_r, np.repeat(eff_r[-1:], H - eff_r.shape[0], axis=0)])
        arm_l = np.vstack([seg_l, np.repeat(seg_l[-1:], tail, axis=0)])
        arm_r = np.vstack([seg_r, np.repeat(seg_r[-1:], tail, axis=0)])
        mid_ok, mid_gap = self._check_segment_inter_arm_clearance(
            arm_l,
            arm_r,
            snap.arms["left"].grip,
            snap.arms["right"].grip,
            snap=snap,
            min_clearance_m=clr_thresh,
            eff_l_traj=eff_l,
            eff_r_traj=eff_r,
        )
        if not mid_ok:
            return self._finish_report(
                CADActReport(
                    ok=False,
                    planner_used="move_both",
                    reason=f"mid_trajectory_bimanual_collision ({mid_gap*1000:.1f}mm)",
                ),
                raise_on_fault=raise_on_fault,
            )
        sc_warns: list[str] = []
        for a_sc, tr_sc in (("left", arm_l), ("right", arm_r)):
            if tgt_specs[a_sc][0] is None:
                continue
            eff_sc = eff_l if a_sc == "left" else eff_r
            blocked = self._sweep_obstruction(a_sc, tr_sc, eff_sc, snap)
            if blocked:
                return self._finish_report(
                    CADActReport(ok=False, planner_used="move_both", reason=blocked), raise_on_fault=raise_on_fault,
                )
            sc_ok, _, sc_reason = self._check_arm_scene_clearance(
                a_sc, tr_sc, snap, target_xy=(float(T_ref_goals[a_sc][0, 3]), float(T_ref_goals[a_sc][1, 3])), eff_traj=eff_sc,
            )
            if not sc_ok:
                sc_warns.append(f"SCENE_CLEARANCE_WARN({sc_reason})")

        # A steeply rolled gripper can touch the support before the
        # nominal TCP arrives. Report projections only; intentional contact
        # and a held object can both invalidate a commanded opening.
        pad_targets = {}
        for arm in self._open_pads:
            T = T_fl_goals[arm].copy()
            if tgt_specs[arm][0] is None or self._expected_holding.get(arm) or abs(T[2, :3] @ self.robot.u_jaw) < 0.5:
                continue
            T[:3, 3] += T[:3, :3] @ self.robot.grasp_offset_xyz
            eff = eff_l[-1] if arm == "left" else eff_r[-1]
            target = pad_projection(self.robot, arm, eff, self._open_pads[arm], T)
            if target is not None:
                pad_targets[arm] = target

        if dry_run:
            return self._finish_report(
                CADActReport(ok=True, final_err_mm=round(max(errs_mm or [0.0]), 2), planner_used="dry_move_both",
                             advisory="; ".join(sc_warns), extra={"planned_pads": pad_targets} if pad_targets else {})
            )

        snap_after = self._submit_chunk(
            left_arm_traj=arm_l,
            right_arm_traj=arm_r,
            left_eff_traj=eff_l,
            right_eff_traj=eff_r,
            planner_used="move_both",
            capture_views=capture_views,
            capture_history=capture_history,
        )
        errors = self._measured_errors(
            snap_after, {a: (eff_frames[a], T_ref_goals[a]) for a in ARMS if tgt_specs[a][0] is not None},
            **({"planned_pads": pad_targets} if pad_targets else {}),
        )
        ev_l = self._eval_grip_state("left", snap_after, eff_tgts["left"])
        ev_r = self._eval_grip_state("right", snap_after, eff_tgts["right"])
        grasped_any = bool(ev_l[0] or ev_r[0])
        h_trans = ev_l[1] if ev_l[1] != "none" else ev_r[1]
        h_adv = "; ".join(x for x in ([ev_l[2], ev_r[2]] + sc_warns) if x)
        if pad_targets and self._last_contact_stall:
            note = "Check lower pad clearance via cad.jaw_extent(arm, T, grip); retract before retrying"
            h_adv = f"{note}; {h_adv}" if h_adv else note
        return self._finish_report(
            CADActReport(
                ok=True,
                steps=H,
                dispatches=1,
                **errors,
                grasped=grasped_any,
                settled=True,
                held_transition=h_trans,
                advisory=h_adv,
                planner_used="move_both",
            )
        )

    def bimanual_pull(
        self,
        delta_m: float,
        *,
        axis: Any = None,
        lift_m: float = 0.0,
        frame: str = "auto",
        linear: bool = True,
        gentle: bool = True,
        steps: int | None = None,
        dry_run: bool = False,
        capture_views: bool = True,
        capture_history: bool | None = None,
        raise_on_fault: bool = False,
    ) -> CADActReport:
        """Symmetrically separate (delta_m > 0) or converge (delta_m < 0) both hands in ONE synchronized dispatch.

        Preserves current arm orientations and effector states (grip/hand) while shifting left and right
        hands by +/-0.5*delta_m along the current inter-hand separation axis (or custom base-frame unit
        `axis`) plus optional vertical `lift_m`. Defaults `frame='auto'` to `'pinch'` on dexterous hands
        and `'grasp'` on parallel-jaw grippers.
        """
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        snap = self.runtime.latest_snapshot()
        if "left" not in snap.arms or "right" not in snap.arms:
            return self._finish_report(
                CADActReport(ok=False, planner_used="bimanual_pull", reason="requires_dual_arm_robot"),
                raise_on_fault=raise_on_fault,
            )
        self.robot.update_reference_joints(snap)
        eff_frame = (
            ("pinch" if self.robot.cfg_spec.is_dex_hand else "grasp")
            if str(frame).strip().lower() == "auto"
            else str(frame)
        )
        T_l = self.robot.fk(
            "left",
            self._latched_q("left", snap),
            offset_local=self._frame_offset(eff_frame, "left", snap=snap),
        ).copy()
        T_r = self.robot.fk(
            "right",
            self._latched_q("right", snap),
            offset_local=self._frame_offset(eff_frame, "right", snap=snap),
        ).copy()
        sep_before = float(np.linalg.norm(T_l[:3, 3] - T_r[:3, 3]))
        if axis is None:
            diff = T_l[:3, 3] - T_r[:3, 3]
            norm = float(np.linalg.norm(diff))
            u = (diff / norm) if norm > 1e-4 else np.array([0.0, 1.0, 0.0], dtype=float)
        else:
            vec = np.asarray(axis, dtype=float).reshape(3)
            norm = float(np.linalg.norm(vec))
            if not np.isfinite(vec).all() or norm <= 1e-6:
                raise ValueError("axis must be a finite nonzero 3D vector")
            u = vec / norm
        half = 0.5 * float(delta_m)
        lift = np.array([0.0, 0.0, float(lift_m)], dtype=float)
        T_l[:3, 3] = T_l[:3, 3] + half * u + lift
        T_r[:3, 3] = T_r[:3, 3] - half * u + lift
        rep = self.move_both(
            left=T_l,
            right=T_r,
            frame=eff_frame,
            linear=linear,
            gentle=gentle,
            steps=steps,
            dry_run=dry_run,
            capture_views=capture_views,
            capture_history=capture_history,
            raise_on_fault=raise_on_fault,
        )
        if not dry_run and rep.ok:
            snap_after = self.runtime.latest_snapshot()
            p_l_a = self.robot.fk(
                "left",
                snap_after.arms["left"].joints,
                offset_local=self._frame_offset(eff_frame, "left", snap=snap_after),
            )[:3, 3]
            p_r_a = self.robot.fk(
                "right",
                snap_after.arms["right"].joints,
                offset_local=self._frame_offset(eff_frame, "right", snap=snap_after),
            )[:3, 3]
            sep_after = float(np.linalg.norm(p_l_a - p_r_a))
        else:
            sep_after = float(np.linalg.norm(T_l[:3, 3] - T_r[:3, 3]))
        rep.extra["frame_used"] = eff_frame
        rep.extra["separation_before_mm"] = round(sep_before * 1000.0, 2)
        rep.extra["separation_after_mm"] = round(sep_after * 1000.0, 2)
        rep.extra["delta_m"] = round(float(delta_m), 4)
        return rep

    def _face_feedback(self, arm: str, before: Snapshot, after: Snapshot, report: CADActReport) -> CADActReport:
        """A load can slide along the jaws without changing their opening."""
        if (self.robot.eff_dim != 1 or not report.grasped or report.held_transition != 'maintained'
                or self.robot.gap_for_open_frac(before.arms[arm].grip) <= 0):
            return report
        initial = held_face(self.robot, before, arm)
        if not initial['ok']:
            return report
        latest = held_face(self.robot, after, arm)
        if not latest['ok']:
            return report
        # Track slow creep as well as abrupt slips. Rebase after a warning
        # so a stationary face won't keep triggering on subsequent strokes.
        gap = self.robot.gap_for_open_frac(before.arms[arm].grip)
        anchor = self._face_anchor.setdefault(arm, initial)
        shift = face_shift(initial, latest, gap)
        cumulative = shift is None
        if cumulative:
            shift = face_shift(anchor, latest, gap)
        if shift is not None:
            self._face_anchor[arm] = latest
            report.extra['tool_face_shift'] = {'arm': arm, 'cumulative': cumulative, **shift}
            when = 'since reference' if cumulative else 'this step'
            if cumulative:
                report.extra['tool_face_shift']['this_step'] = face_shift(initial, latest, gap, include_small=True)
            note = (f"TOOL_FACE_SHIFT {when}: {arm} back {shift['back_delta_mm']:+.1f}mm, tilt {shift['tilt_deg']:.1f}deg; "
                    "inspect the held face and recheck contact before continuing")
            report.advisory = '; '.join(filter(None, (note, report.advisory)))
        return report

    def move_chain(
        self,
        arm: str,
        waypoints: list[Any],
        *,
        grip: Any = None,
        hand: Any = None,
        yaw_rad: float | None = None,
        pitch_rad: float | None = None,
        approach: str = "auto",
        free_roll: bool = False,
        align_axis: Sequence[float] | np.ndarray | None = None,
        frame: str = "grasp",
        gentle: bool = False,
        dynamic: bool = False,
        speed_scale: float | None = None,
        capture_views: bool = True,
        capture_history: bool | None = None,
        min_clearance_m: float | None = None,
        dry_run: bool = False,
        raise_on_fault: bool = False,
        measured_start: bool = False,
    ) -> CADActReport:
        """One dispatch. Each waypoint may set dynamic, speed_scale and transit steps before hold_ticks.

        When hand=None (and grip=None), the exact latched hand_state() 20-DOF
        finger command is locked and held unchanged across the entire chain.
        Multi-waypoint or grip/hand chains default capture_history=True.

        For a moving target only, track_close=True on the final linear grasp
        waypoint closes during a short sideways follow-through. Descend open
        first. Use dry_run and check closing_xyz at the measured width tick.
        """
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        wps = list(waypoints or [])
        tracking = False
        if not wps:
            raise ValueError("move_chain requires >= 1 waypoint")
        if not measured_start and len(wps) == 1 and not (isinstance(wps[0], dict) and any(
            k in wps[0] for k in ("grip", "hand", "gap_m", "steps", "hold_ticks", "track_close", "hold_current")
        )):
            w0_dyn = bool(wps[0].get("dynamic", dynamic)) if isinstance(wps[0], dict) else dynamic
            w0_spd = wps[0].get("speed_scale", speed_scale) if isinstance(wps[0], dict) else speed_scale
            return self.move_to(
                arm,
                wps[0],
                grip=grip,
                hand=hand,
                yaw_rad=yaw_rad,
                pitch_rad=pitch_rad,
                approach=approach,
                free_roll=free_roll,
                align_axis=align_axis,
                frame=frame,
                gentle=gentle,
                speed_scale=w0_spd,
                dry_run=dry_run,
                dynamic=w0_dyn,
                linear=wps[0].get("linear") if isinstance(wps[0], dict) else None,
                min_clearance_m=min_clearance_m,
                capture_views=capture_views,
                capture_history=True if w0_dyn and capture_history is None else capture_history,
                raise_on_fault=raise_on_fault,
            )

        snap = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap)
        is_rt, _ = self._substep_retiming(snap)
        q_cur = self.robot.clamp_q(arm, snap.arms[arm].joints) if measured_start else self._latched_q(arm, snap)
        eff_cur = self._latched_eff(arm, snap)
        other_arm = "right" if arm == "left" else "left"
        q_other = self._stationary_q(other_arm, snap)
        eff_other = self._latched_eff(other_arm, snap)
        has_eff_change = (
            grip is not None or hand is not None
            or any(isinstance(wp, dict) and any(wp.get(k) is not None for k in ("grip", "hand", "gap_m")) for wp in wps)
        )
        if capture_history is None and (len(wps) >= 2 or has_eff_change or any(
            wp.get("dynamic", dynamic) if isinstance(wp, dict) else dynamic for wp in wps
        )):
            capture_history = True

        # Auto-splice clean vertical escape (+0.06 m) when opening jaws right before lateral transit
        norm_wps: list[dict[str, Any]] = []
        last_xyz_est = self.robot.fk(arm, q_cur, offset_local=self._frame_offset(frame, arm, snap=snap))[:3, 3].copy()
        was_closed_chain = bool(self.robot.wire_to_open_frac(arm, eff_cur) < 0.50)
        for idx_raw, raw_wp in enumerate(wps):
            wdict = dict(raw_wp) if isinstance(raw_wp, dict) else {"xyz": raw_wp}
            if idx_raw == len(wps) - 1 and wdict.get("grip") is None and wdict.get("hand") is None and wdict.get("gap_m") is None:
                if grip is not None or hand is not None:
                    wdict["grip"] = grip
                    wdict["hand"] = hand
            raw_pt = wdict.get("T") if "T" in wdict else wdict.get("xyz")
            cur_pt = None
            if raw_pt is not None and not isinstance(raw_pt, str):
                arr_p = np.asarray(raw_pt, dtype=np.float64)
                if arr_p.shape == (4, 4):
                    cur_pt = arr_p[:3, 3].copy()
                elif arr_p.size == 3:
                    cur_pt = arr_p.reshape(3).copy()
            if cur_pt is not None:
                last_xyz_est = cur_pt
            norm_wps.append(wdict)

        def _set_wp_z(wd_tgt: dict[str, Any], new_z: float) -> None:
            if "T" in wd_tgt:
                Tm = np.asarray(wd_tgt["T"], dtype=np.float64).copy()
                if Tm.shape == (4, 4):
                    Tm[2, 3] = max(float(Tm[2, 3]), float(new_z))
                    wd_tgt["T"] = Tm
            elif "xyz" in wd_tgt:
                xyz_l = [float(v) for v in np.asarray(wd_tgt["xyz"], dtype=np.float64).reshape(3)]
                xyz_l[2] = max(xyz_l[2], float(new_z))
                wd_tgt["xyz"] = xyz_l

        ws_chain = getattr(self.perceive, "workspace_field", None)
        chain_advisories: list[str] = []
        expanded_wps: list[dict[str, Any]] = []
        cur_p_track = self.robot.fk(arm, q_cur, offset_local=self._frame_offset(frame, arm, snap=snap))[:3, 3].copy()
        held_flag = was_closed_chain
        for idx_n, wd in enumerate(norm_wps):
            raw_pt = wd.get("T") if "T" in wd else wd.get("xyz")
            if raw_pt is not None and not isinstance(raw_pt, str):
                arr_p = np.asarray(raw_pt, dtype=np.float64)
                if arr_p.shape == (4, 4):
                    cur_p_track = arr_p[:3, 3].copy()
                elif arr_p.size == 3:
                    cur_p_track = arr_p.reshape(3).copy()
            eff_req_n = self._resolve_eff_target(arm, snap, grip=wd.get("grip"), hand=wd.get("hand"), gap_m=wd.get("gap_m"))
            opened_now = eff_req_n is not None and self.robot.wire_to_open_frac(arm, eff_req_n) >= 0.80 and held_flag
            if eff_req_n is not None:
                held_flag = bool(self.robot.wire_to_open_frac(arm, eff_req_n) < 0.65)
            if opened_now and idx_n + 1 < len(norm_wps):
                nxt = norm_wps[idx_n + 1]
                if nxt.get("auto_escape", True):
                    if not is_rt:
                        wd["hold_ticks"] = max(int(wd.get("hold_ticks", 0)), 18)
                    nxt_pt_raw = nxt.get("T") if "T" in nxt else nxt.get("xyz")
                    if nxt_pt_raw is not None and not isinstance(nxt_pt_raw, str):
                        arr_nxt = np.asarray(nxt_pt_raw, dtype=np.float64)
                        p_nxt = arr_nxt[:3, 3] if arr_nxt.shape == (4, 4) else (arr_nxt.reshape(3) if arr_nxt.size == 3 else None)
                        if p_nxt is not None:
                            dxy = math.hypot(float(p_nxt[0] - cur_p_track[0]), float(p_nxt[1] - cur_p_track[1]))
                            if dxy > 0.030:
                                drop_m, rad_m = ws_chain.get_held_extent(arm) if ws_chain is not None else (0.0, 0.0)
                                tip_loc = self._held_tip_local.get(arm)
                                tip_norm_m = float(np.linalg.norm(tip_loc)) if tip_loc is not None else 0.0
                                held_ext = max(float(drop_m), float(rad_m), tip_norm_m, 0.10)
                                ws_local_z = (
                                    ws_chain.query_box_max_z(
                                        float(cur_p_track[0]) - 0.06,
                                        float(cur_p_track[1]) - 0.06,
                                        float(cur_p_track[0]) + 0.06,
                                        float(cur_p_track[1]) + 0.06,
                                    )
                                    if (ws_chain is not None and ws_chain.has_obstacles())
                                    else float(self.robot.table_z)
                                )
                                esc_z = max(float(cur_p_track[2]) + max(0.08, held_ext + 0.04), float(ws_local_z) + 0.05)
                                expanded_wps.append(wd)
                                esc_wp = {
                                    "xyz": [float(cur_p_track[0]), float(cur_p_track[1]), float(esc_z)],
                                    "frame": str(wd.get("frame", frame)),
                                    "approach": str(wd.get("approach", approach)),
                                    "free_roll": bool(wd.get("free_roll", free_roll)),
                                    "linear": True,
                                    "hold_ticks": 0,
                                }
                                if wd.get("yaw_rad", yaw_rad) is not None:
                                    esc_wp["yaw_rad"] = float(wd.get("yaw_rad", yaw_rad))
                                if wd.get("pitch_rad", pitch_rad) is not None:
                                    esc_wp["pitch_rad"] = float(wd.get("pitch_rad", pitch_rad))
                                expanded_wps.append(esc_wp)
                                if float(p_nxt[2]) < esc_z:
                                    if "POST_RELEASE_CLEARANCE_CLAMP" not in chain_advisories:
                                        chain_advisories.append("POST_RELEASE_CLEARANCE_CLAMP")
                                    if idx_n + 1 < len(norm_wps) - 1:
                                        _set_wp_z(nxt, esc_z)
                                    else:
                                        transit_wp = {
                                            "xyz": [float(p_nxt[0]), float(p_nxt[1]), float(esc_z)],
                                            "frame": str(nxt.get("frame", wd.get("frame", frame))),
                                            "approach": str(nxt.get("approach", wd.get("approach", approach))),
                                            "free_roll": bool(nxt.get("free_roll", wd.get("free_roll", free_roll))),
                                            "hold_ticks": 0,
                                        }
                                        if nxt.get("yaw_rad", wd.get("yaw_rad", yaw_rad)) is not None:
                                            transit_wp["yaw_rad"] = float(nxt.get("yaw_rad", wd.get("yaw_rad", yaw_rad)))
                                        if nxt.get("pitch_rad", wd.get("pitch_rad", pitch_rad)) is not None:
                                            transit_wp["pitch_rad"] = float(nxt.get("pitch_rad", wd.get("pitch_rad", pitch_rad)))
                                        expanded_wps.append(transit_wp)
                                continue
            expanded_wps.append(wd)
        wps = expanded_wps

        chain_entries: list[dict[str, Any]] = []
        q_prev = q_cur.copy()
        eff_prev = eff_cur.copy()
        holding_est = bool(self._expected_holding.get(arm, False))
        last_eff_tgt: np.ndarray | None = None
        T_last_ref = self.robot.fk(arm, q_prev)
        has_pose = False
        last_frame = frame

        for idx_w, wp in enumerate(wps):
            is_last = idx_w == len(wps) - 1
            q_seg_start = q_prev.copy()
            cart_dist_w = 0.0
            w_frame = str(wp.get("frame", frame))
            w_yaw = float(wp["yaw_rad"]) if wp.get("yaw_rad") is not None else yaw_rad
            w_pitch = float(wp["pitch_rad"]) if wp.get("pitch_rad") is not None else pitch_rad
            w_app = str(wp.get("approach", approach))
            w_free = bool(wp.get("free_roll", free_roll))
            w_align = wp.get("align_axis", align_axis)
            w_lin = wp.get("linear")
            w_hold = int(wp.get("hold_ticks", 0))
            w_dyn = bool(wp.get("dynamic", dynamic))
            w_spd = self._resolve_speed_scale(wp.get("speed_scale", speed_scale), gentle=gentle, dynamic=w_dyn, snap=snap)
            w_steps = wp.get("steps")
            lift_before_swing = False
            w_eff = self._resolve_eff_target(
                arm, snap, grip=wp.get("grip"), hand=wp.get("hand"), gap_m=wp.get("gap_m")
            )
            w_tgt = None if wp.get("hold_current") else wp.get("T", wp.get("xyz"))

            if is_last and w_eff is None:
                w_eff = self._resolve_eff_target(arm, snap, grip=grip, hand=hand)
            if w_eff is not None:
                last_eff_tgt = w_eff.copy()

            if w_tgt is not None:
                T_ref, T_fl, q_g, ik_ok, pe, re = self._resolve_target_pose(
                    arm,
                    w_tgt,
                    q_prev,
                    yaw_rad=w_yaw,
                    pitch_rad=w_pitch,
                    approach=w_app,
                    free_roll=w_free,
                    align_axis=w_align,
                    allow_yaw_flip=wp.get("allow_yaw_flip"),
                    frame=w_frame,
                    snap=snap,
                    hand_q=last_eff_tgt,
                )
                if (not ik_ok) or (pe * 1000.0 > 22.0):
                    return self._finish_report(
                        CADActReport(
                            ok=False,
                            planner_used=f"move_chain_{arm}",
                            final_err_mm=round(pe * 1000.0, 2),
                            rot_err_deg=round(math.degrees(re), 2),
                            reason=f"waypoint_{idx_w}_ik_unreachable ({pe*1000:.1f}mm){self._waist_reach_hint(snap)}",
                        ),
                        raise_on_fault=raise_on_fault,
                    )
                eff_wp_cur = w_eff if w_eff is not None else eff_prev
                pair: dict[str, Any] = {}
                clr_ok, clr_gap = self._check_inter_arm_clearance(
                    q_g if arm == "left" else q_other,
                    snap.arms["left"].grip,
                    q_g if arm == "right" else q_other,
                    snap.arms["right"].grip,
                    snap=snap,
                    min_clearance_m=min_clearance_m,
                    witness=pair,
                    q_hand_left=(eff_wp_cur if arm == "left" else eff_other),
                    q_hand_right=(eff_wp_cur if arm == "right" else eff_other),
                )
                if not clr_ok:
                    return self._finish_report(
                        CADActReport(
                            ok=False,
                            planner_used=f"move_chain_{arm}",
                            final_err_mm=round(pe * 1000.0, 2),
                            rot_err_deg=round(math.degrees(re), 2),
                            extra={"nearest_pair": dict(pair, waypoint=idx_w)},
                            reason=f"waypoint_{idx_w}_inter_arm_collision (gap={clr_gap*1000:.1f}mm)",
                        ),
                        raise_on_fault=raise_on_fault,
                    )
                seg_q = None
                if idx_w == 0 and w_lin is None and w_steps is None and not w_dyn:
                    seg_q = self._lift_before_swing(arm, q_prev, q_g, T_fl, snap=snap, speed_scale=w_spd)
                    if seg_q is not None:
                        lift_before_swing = True
                        chain_advisories.append("LIFT_BEFORE_SWING")
                try:
                    if seg_q is None:
                        seg_q = self._plan_segment_joints(
                            arm, q_prev, T_fl, q_g, linear=w_lin, speed_scale=w_spd, dynamic=w_dyn,
                            automatic_duration=not w_steps or int(w_steps) <= 0,
                        )
                except _LinearIKFailed as exc:
                    return self._finish_report(
                        CADActReport(ok=False, planner_used=f"move_chain_{arm}", reason=str(exc)),
                        raise_on_fault=raise_on_fault,
                    )
                cart_dist_w = float(np.linalg.norm(T_fl[:3, 3] - self.robot.fk(arm, q_seg_start)[:3, 3]))
                n_wp = self._waypoint_ticks(
                    w_steps, [(q_seg_start, seg_q)], dynamic=w_dyn, speed_scale=w_spd, is_rt=is_rt,
                )
                floor = self._transfer_tick_floor(arm, q_seg_start, seg_q, snap, w_dyn)
                if (idx_w == 0 and floor and not holding_est and w_steps is None and not dynamic
                        and (w_eff is None or np.max(abs(eff_prev-w_eff)) <= 1e-3
                             or self.robot.wire_to_open_frac(arm, w_eff) < self.robot.wire_to_open_frac(arm, eff_prev)-.05)):
                    # The first open transfer holds the measured initial hand
                    # shape until arrival. Keep later timing and grips intact.
                    initial = max(n_wp, floor)
                    safe = self._open_hand_phase_floor(arm, snap, q_seg_start, seg_q, eff_prev, initial)
                    if safe > initial:
                        floor = safe
                        chain_advisories.append(f'WRIST_LAG_MARGIN: approach slowed {initial}->{safe} ticks')
                seg_q = self._retime_waypoint(q_seg_start, seg_q, max(n_wp, floor))
                q_prev = seg_q[-1].copy()
                T_last_ref = T_ref
                has_pose = True
                last_frame = w_frame
            else:
                seg_q = np.zeros((0, self.robot.arm_dof), dtype=np.float64)

            dyn_settle = self._settle_ticks(dynamic=w_dyn, snap=snap)
            w_hold_orig = int(w_hold)
            eff_changed = (w_eff is not None) and (float(np.max(np.abs(w_eff - eff_prev))) > 1e-3)
            track_close = wp.get('track_close', False)
            if track_close:
                # A closing ramp normally starts only AFTER reaching a pose.
                # Overlap it only with a deliberate lateral tracking segment,
                # never the preceding descent or a motion with a loaded hand.
                if (not is_last or not w_lin or not eff_changed or not len(seg_q) or is_rt or holding_est
                        or w_frame != 'grasp' or self.robot.cfg_spec.is_dex_hand
                        or self.robot.wire_to_open_frac(arm, eff_prev)
                        - self.robot.wire_to_open_frac(arm, w_eff) <= .05):
                    raise ValueError('track_close needs final linear grasp-frame slide with empty closing jaws')
                start_t = self.robot.fk(arm, q_seg_start, self.robot.grasp_offset_xyz)
                path_t = np.stack([self.robot.fk(arm, q, self.robot.grasp_offset_xyz) for q in seg_q])
                delta = path_t[:, :3, 3] - start_t[:3, 3]
                forward = start_t[:3, :3] @ self.robot.u_fwd
                span = float(np.linalg.norm(delta[-1]))
                angle = Rotation.from_matrix(start_t[:3,:3].T @ path_t[:,:3,:3]).magnitude()
                if (span > self.robot.jaw_max_m or span < 1e-4 or np.max(angle) > .04
                        or np.max(abs(delta @ forward)) > .10 * span):
                    raise ValueError('track_close requires a short lateral slide with fixed orientation')
                tracking = True
            if eff_changed and w_eff is not None:
                open_prev_w = self.robot.wire_to_open_frac(arm, eff_prev)
                open_next_w = self.robot.wire_to_open_frac(arm, w_eff)
                is_closing = open_next_w < open_prev_w - 0.05
                rel_in_place_w, lead_n_w, lead_ramp_w = self._open_before_depart_params(
                    arm,
                    eff_prev,
                    w_eff,
                    int(seg_q.shape[0]),
                    cart_dist_w,
                    dynamic=w_dyn,
                    holding_est=holding_est,
                )
                if rel_in_place_w:
                    lead_eff_w = self._build_open_lead(eff_prev, w_eff, lead_n_w, lead_ramp_w)
                    chain_entries.append(
                        {
                            "is_dwell": True,
                            "len": lead_n_w,
                            "min_len": lead_n_w,
                            "arm": np.repeat(q_seg_start[None, :], lead_n_w, axis=0),
                            "eff": lead_eff_w,
                        }
                    )
                    eff_prev = w_eff.copy()
                    tail_n = max(w_hold_orig, dyn_settle if is_last else 0)
                    eff_seg = np.repeat(eff_prev[None, :], int(seg_q.shape[0]) + tail_n, axis=0)
                else:
                    if w_hold <= 0:
                        if w_dyn or is_rt:
                            w_hold = 2
                        elif self.robot.cfg_spec.is_dex_hand:
                            w_hold = 10
                        else:
                            w_hold = DEFAULT_GRIP_CLOSE_TICKS if is_closing else DEFAULT_GRIP_OPEN_TICKS
                    eff_seg, tail_n = self._build_effector_traj(
                        arm, eff_prev, w_eff, seg_q.shape[0], max(w_hold, dyn_settle if is_last else w_hold)
                    )
                    if track_close:
                        overlap = min(7, len(seg_q))
                        eff_seg = eff_seg[overlap:]
                        tail_n -= overlap
                    eff_prev = w_eff.copy()
                if is_closing:
                    holding_est = True
                elif open_next_w >= 0.70:
                    holding_est = False
            else:
                tail_n = max(w_hold, dyn_settle if is_last else 0)
                eff_seg = np.repeat(eff_prev[None, :], seg_q.shape[0] + tail_n, axis=0)

            m_len = int(seg_q.shape[0])
            if m_len > 0:
                if track_close or floor or lift_before_swing or (w_steps is not None and int(w_steps) > 0):
                    min_m = m_len
                elif is_rt or m_len <= MIN_MOVE_TICKS:
                    min_m = m_len if m_len <= MIN_MOVE_TICKS else 1
                else:
                    step_floor = MUJOCO_ARM_SLEW_CAP_RAD if self._is_mujoco() else MAX_JOINT_STEP_RAD
                    dq_sum = float(np.sum(np.abs(np.diff(seg_q, axis=0)), axis=0).max()) if m_len >= 2 else 0.0
                    min_m = min(m_len, max(MIN_MOVE_TICKS, int(math.ceil(dq_sum / step_floor))))
                chain_entries.append({"is_dwell": False, "len": m_len, "min_len": min_m, "arm": seg_q, "eff": eff_seg[:m_len]})
            if tail_n > 0:
                chain_entries.append(
                    {"is_dwell": True, "len": tail_n, "min_len": tail_n, "arm": np.repeat(q_prev[None, :], tail_n, axis=0), "eff": eff_seg[m_len : m_len + tail_n]}
                )

        max_chain = min(_effective_max_ticks(snap, MAX_CHAIN_TICKS), MAX_CHAIN_TICKS)
        ok_comp, comp_entries = self._compress_chain_entries(chain_entries, max_chain)
        if not ok_comp:
            return self._finish_report(
                CADActReport(
                    ok=False,
                    steps=0,
                    planner_used=f"move_chain_{arm}",
                    reason="chain_exceeds_max_ticks: split into 2 move_chain calls",
                ),
                raise_on_fault=raise_on_fault,
            )
        arm_traj = np.vstack([e["arm"] for e in comp_entries])
        eff_traj = np.vstack([e["eff"] for e in comp_entries])
        H = arm_traj.shape[0]
        eff_other_traj = np.repeat(eff_other[None, :], H, axis=0)
        witness: dict[str, Any] = {}
        mid_ok, mid_gap = self._check_single_arm_traj_clearance(
            arm,
            arm_traj,
            q_other,
            snap,
            min_clearance_m,
            eff_traj=eff_traj,
            eff_other=eff_other_traj,
            witness=witness,
        )
        if not mid_ok:
            return self._finish_report(
                CADActReport(
                    ok=False,
                    steps=0,
                    planner_used=f"move_chain_{arm}",
                    extra={"nearest_pair": witness},
                    reason=f"mid_trajectory_inter_arm_collision ({mid_gap*1000:.1f}mm)",
                ),
                raise_on_fault=raise_on_fault,
            )
        if not any(wp.get("dynamic", dynamic) for wp in wps):
            blocked = self._sweep_obstruction(arm, arm_traj, eff_traj, snap)
            if blocked:
                return self._finish_report(
                    CADActReport(ok=False, planner_used=f"move_chain_{arm}", reason=blocked), raise_on_fault=raise_on_fault,
                )
        sc_ok_c, _, sc_reason_c = self._check_arm_scene_clearance(
            arm, arm_traj, snap, target_xy=(float(T_last_ref[0, 3]), float(T_last_ref[1, 3])), eff_traj=eff_traj,
        )
        if not sc_ok_c:
            chain_advisories.append(f"SCENE_CLEARANCE_WARN({sc_reason_c})")

        if dry_run:
            arm_sched = self._arm_schedule(arm, q_cur, arm_traj, snap)
            if arm_sched.get("joint_margin_deg", 99.0) < 5.0:
                w_hint = self._waist_reach_hint(snap)
                if w_hint:
                    chain_advisories.append(f"NEAR_JOINT_LIMIT ({arm_sched['joint_margin_deg']:.1f}deg){w_hint}")
            jaw = self._jaw_schedule(arm, eff_cur, eff_traj)
            if tracking:
                jaw['closing_xyz'] = [self.robot.fk(arm, arm_traj[k-1], self.robot.grasp_offset_xyz)[:3, 3]
                                      .round(6).tolist() for k, _ in jaw.get('closing_ticks_mm', ())]
            return CADActReport(
                planner_used=f"dry_move_chain_{arm}", advisory="; ".join(chain_advisories),
                extra={"planned_steps": int(H), "inter_arm_gap_m": float(mid_gap),
                       **arm_sched,
                       **jaw},
            )

        snap_after = self._submit_chunk(
            left_arm_traj=arm_traj if arm == "left" else np.repeat(q_other[None, :], H, axis=0),
            right_arm_traj=arm_traj if arm == "right" else np.repeat(q_other[None, :], H, axis=0),
            left_eff_traj=eff_traj if arm == "left" else eff_other_traj,
            right_eff_traj=eff_traj if arm == "right" else eff_other_traj,
            planner_used=f"move_chain_{arm}",
            capture_views=capture_views,
            capture_history=capture_history,
            view_cams=("head", f"{arm}_wrist"),
        )
        errors = self._measured_errors(snap_after, {arm: (last_frame, T_last_ref)} if has_pose else {})
        grasped, h_trans, h_adv = self._eval_grip_state(arm, snap_after, last_eff_tgt)
        adv_all = "; ".join(x for x in ([h_adv] + chain_advisories) if x)
        report = CADActReport(
            ok=True,
            steps=H,
            dispatches=1,
            **errors,
            jaw_gap_m=round(self.robot.gap_for_open_frac(float(snap_after.arms[arm].grip)), 4),
            grasped=grasped,
            settled=True,
            held_transition=h_trans,
            advisory=adv_all,
            planner_used=f"move_chain_{arm}",
        )
        # Repeating a close command at each waypoint still maintains the
        # same load. An open/reclose within the chain breaks that reference.
        if capture_views and self.robot.eff_dim == 1 and np.allclose(eff_traj, eff_cur, atol=1e-5):
            self._face_feedback(arm, snap, snap_after, report)
        return self._finish_report(report)

    def move_both_chain(
        self,
        waypoints: list[dict[str, Any]],
        *,
        approach: str = "auto",
        free_roll: bool = False,
        frame: str = "grasp",
        gentle: bool = False,
        dynamic: bool = False,
        speed_scale: float | None = None,
        capture_views: bool = True,
        capture_history: bool | None = None,
        min_clearance_m: float | None = None,
        maintain_squeeze: bool = False,
        measured_start: bool = False,
        dry_run: bool = False,
        raise_on_fault: bool = False,
    ) -> CADActReport:
        """One dispatch compiling left/right arms, grip/hand, waist/q_waist, dynamic, speed_scale, steps and hold_ticks.

        When left_hand/right_hand (and grips) are omitted/None, the exact latched
        hand_state() 20-DOF finger commands are locked and held unchanged across
        the entire chain. Multi-waypoint, grip/hand, or waist chains default
        capture_history=True for free mid-chunk inspection.
        """
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        wps = list(waypoints or [])
        if not wps:
            raise ValueError("move_both_chain requires >= 1 waypoint")

        snap = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap)
        is_rt, _ = self._substep_retiming(snap)
        moved_arms = {a for a in ARMS if any(wp.get(a) is not None for wp in wps)}
        sq_load = (
            (self._paired_lift or self._stationary_squeeze)
            if (maintain_squeeze and self.robot.cfg_spec.is_dex_hand)
            else None
        )
        sq_active = sq_load is not None and self._seq_unchanged_since(sq_load.seq, snap)
        q_prev = {
            a: (
                (self.robot.clamp_q(a, snap.arms[a].joints) if measured_start else self._latched_q(a, snap))
                if (a in moved_arms or sq_active)
                else self._stationary_q(a, snap)
            )
            for a in ARMS
        }
        eff_prev = {a: self._latched_eff(a, snap) for a in ARMS}
        has_waist_chain = any(wp.get("waist") is not None or wp.get("q_waist") is not None for wp in wps)
        if has_waist_chain:
            if (
                self.robot.cfg_spec.waist_dim <= 0
                or snap.waist.size != self.robot.cfg_spec.waist_dim
                or not getattr(snap, "allow_waist", True)
            ):
                return self._finish_report(
                    CADActReport(ok=False, steps=0, planner_used="move_both_chain", reason="waist_unavailable"),
                    raise_on_fault=raise_on_fault,
                )
            lo_w, hi_w = self.robot.waist_bounds
            q_w_prev = np.clip(
                np.asarray(snap.waist, dtype=np.float64).reshape(self.robot.cfg_spec.waist_dim),
                lo_w,
                hi_w,
            )
        else:
            lo_w = hi_w = q_w_prev = None
        has_mbc_eff_or_waist = has_waist_chain or any(
            any(wp.get(k) is not None for k in ("grip", "left_grip", "right_grip", "left_hand", "right_hand", "left_gap_m", "right_gap_m"))
            for wp in wps
        )
        if capture_history is None and (len(wps) >= 2 or has_mbc_eff_or_waist or any(wp.get("dynamic", dynamic) for wp in wps)):
            capture_history = True

        mbc_sq_inset = 0.0
        if maintain_squeeze and self.robot.cfg_spec.is_dex_hand:
            mbc_sq_inset = min(0.005, float(sq_load.inset)) if sq_active else 0.005
        released_sq = False
        applied_sq_inset = 0.0

        chain_entries: list[dict[str, Any]] = []
        T_last_ref = {a: self.robot.fk(a, q_prev[a]) for a in ARMS}
        last_frame = {"left": frame, "right": frame}
        last_eff = {"left": None, "right": None}

        for idx_w, wp in enumerate(wps):
            is_last = idx_w == len(wps) - 1
            w_app = str(wp.get("approach", approach))
            w_free = bool(wp.get("free_roll", free_roll))
            w_lin = wp.get("linear")
            w_hold = int(wp.get("hold_ticks", 0))
            w_dyn = bool(wp.get("dynamic", dynamic))
            w_spd = self._resolve_speed_scale(wp.get("speed_scale", speed_scale), gentle=gentle, dynamic=w_dyn, snap=snap)
            w_steps = wp.get("steps")
            if has_waist_chain:
                assert lo_w is not None and hi_w is not None and q_w_prev is not None
                raw_w = wp.get("waist", wp.get("q_waist"))
                if raw_w is not None:
                    q_w_wp = np.clip(
                        np.asarray(raw_w, dtype=np.float64).reshape(self.robot.cfg_spec.waist_dim),
                        lo_w,
                        hi_w,
                    )
                else:
                    q_w_wp = q_w_prev.copy()
                self.robot._set_joint_vector(self.robot._q_ref, self.robot.waist_joint_names, q_w_wp)
            else:
                q_w_wp = None
            eff_req = {
                "left": self._resolve_eff_target(
                    "left", snap, grip=wp.get("left_grip", wp.get("grip")), hand=wp.get("left_hand"), gap_m=wp.get("left_gap_m")
                ),
                "right": self._resolve_eff_target(
                    "right", snap, grip=wp.get("right_grip", wp.get("grip")), hand=wp.get("right_hand"), gap_m=wp.get("right_gap_m")
                ),
            }
            segs_raw: dict[str, np.ndarray] = {}
            q_wp = {a: q_prev[a].copy() for a in ARMS}
            if any(
                eff_req[a] is not None
                and self.robot.wire_to_open_frac(a, eff_req[a]) >= 0.70
                and (
                    self.robot.wire_to_open_frac(a, eff_prev[a]) < 0.70
                    or self.robot.wire_to_open_frac(a, eff_req[a]) > self.robot.wire_to_open_frac(a, eff_prev[a]) + 0.02
                    or str(wp.get(f"{a}_hand", "")).strip().lower() == "open"
                    or wp.get(f"{a}_grip") in (1, 1.0, "open")
                )
                for a in ARMS
            ):
                released_sq = True
            resolved: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, bool, float, float, str]] = {}
            for a in ARMS:
                tgt = wp.get(a)
                if tgt is None:
                    continue
                fr_a = str(wp.get(f"{a}_frame", wp.get("frame", frame)))
                y_a = float(wp[f"{a}_yaw_rad"]) if wp.get(f"{a}_yaw_rad") is not None else None
                p_a = float(wp[f"{a}_pitch_rad"]) if wp.get(f"{a}_pitch_rad") is not None else (
                    float(wp["pitch_rad"]) if wp.get("pitch_rad") is not None else None
                )
                T_r, T_fl, q_g, ik_ok, pe, re = self._resolve_target_pose(
                    a, tgt, q_prev[a], yaw_rad=y_a, pitch_rad=p_a, approach=w_app, free_roll=w_free, frame=fr_a, snap=snap,
                    hand_q=eff_req[a] if eff_req[a] is not None else last_eff[a],
                )
                resolved[a] = (T_r, T_fl, q_g, ik_ok, pe, re, fr_a)
            mbc_inward: dict[str, np.ndarray] = {}
            if (
                mbc_sq_inset > 0.0
                and (not released_sq)
                and "left" in resolved
                and "right" in resolved
                and resolved["left"][3]
                and resolved["left"][4] * 1000.0 <= 22.0
                and resolved["right"][3]
                and resolved["right"][4] * 1000.0 <= 22.0
            ):
                ax_sq = resolved["left"][1][:3, 3] - resolved["right"][1][:3, 3]
                sp_sq = float(np.linalg.norm(ax_sq[:2]))
                if sp_sq >= 0.12 and abs(ax_sq[2]) <= 0.30 * sp_sq:
                    u_sq = np.array([ax_sq[0] / sp_sq, ax_sq[1] / sp_sq, 0.0], dtype=np.float64)
                    mbc_inward = {"left": -u_sq * mbc_sq_inset, "right": u_sq * mbc_sq_inset}
            for a in ARMS:
                tgt = wp.get(a)
                if tgt is not None:
                    T_r, T_fl, q_g, ik_ok, pe, re, fr_a = resolved[a]
                    if a in mbc_inward and ik_ok and pe * 1000.0 <= 22.0:
                        T_fl_sq = T_fl.copy()
                        T_fl_sq[:3, 3] = T_fl_sq[:3, 3] + mbc_inward[a]
                        q_sq, ok_sq, pe_sq, re_sq = self.robot.solve_ik(a, T_fl_sq, q_g, q_waist=q_w_wp)
                        if ok_sq and pe_sq * 1000.0 <= 22.0:
                            T_fl, q_g, pe, re = T_fl_sq, q_sq, pe_sq, re_sq
                            T_r = T_r.copy()
                            T_r[:3, 3] = T_r[:3, 3] + mbc_inward[a]
                            applied_sq_inset = mbc_sq_inset
                    if (not ik_ok) or (pe * 1000.0 > 22.0):
                        if has_waist_chain:
                            self.robot.update_reference_joints(snap)
                        return self._finish_report(
                            CADActReport(
                                ok=False,
                                final_err_mm=round(pe * 1000.0, 2),
                                rot_err_deg=round(math.degrees(re), 2),
                                planner_used="move_both_chain",
                                reason=f"waypoint_{idx_w}_{a}_ik_unreachable ({pe*1000:.1f}mm){self._waist_reach_hint(snap)}",
                            ),
                            raise_on_fault=raise_on_fault,
                        )
                    try:
                        segs_raw[a] = self._plan_segment_joints(
                            a, q_prev[a], T_fl, q_g, linear=w_lin, speed_scale=w_spd, dynamic=w_dyn,
                            automatic_duration=not w_steps or int(w_steps) <= 0,
                        )
                    except _LinearIKFailed as exc:
                        if has_waist_chain:
                            self.robot.update_reference_joints(snap)
                        return self._finish_report(
                            CADActReport(ok=False, steps=0, planner_used="move_both_chain", reason=str(exc)),
                            raise_on_fault=raise_on_fault,
                        )
                    q_wp[a] = segs_raw[a][-1].copy()
                    T_last_ref[a] = T_r
                    last_frame[a] = str(tgt.get("frame", fr_a)) if isinstance(tgt, dict) else fr_a
                else:
                    segs_raw[a] = np.zeros((0, self.robot.arm_dof), dtype=np.float64)

            if wp.get("left") is not None or wp.get("right") is not None:
                pair: dict[str, Any] = {}
                clr_ok, clr_gap = self._check_inter_arm_clearance(
                    q_wp["left"],
                    snap.arms["left"].grip,
                    q_wp["right"],
                    snap.arms["right"].grip,
                    snap=snap,
                    min_clearance_m=min_clearance_m,
                    witness=pair,
                    q_hand_left=(eff_req["left"] if eff_req["left"] is not None else eff_prev["left"]),
                    q_hand_right=(eff_req["right"] if eff_req["right"] is not None else eff_prev["right"]),
                )
                if not clr_ok:
                    if has_waist_chain:
                        self.robot.update_reference_joints(snap)
                    return self._finish_report(
                        CADActReport(
                            ok=False,
                            planner_used="move_both_chain",
                            extra={"nearest_pair": dict(pair, waypoint=idx_w)},
                            reason=f"waypoint_{idx_w}_bimanual_collision (gap={clr_gap*1000:.1f}mm)",
                        ),
                        raise_on_fault=raise_on_fault,
                    )
            move_len = self._waypoint_ticks(
                w_steps, [(q_prev[a], segs_raw[a]) for a in ARMS], dynamic=w_dyn, speed_scale=w_spd, is_rt=is_rt,
            )
            floor = max(self._transfer_tick_floor(a, q_prev[a], segs_raw[a], snap, w_dyn) for a in ARMS)
            w_ticks = 0
            if has_waist_chain and q_w_wp is not None and q_w_prev is not None:
                dw_max = float(np.max(np.abs(q_w_wp - q_w_prev)))
                if dw_max > 1e-4:
                    w_ticks = max(MIN_MOVE_TICKS, int(math.ceil(dw_max / 0.045)))
            move_len = max(move_len, floor, w_ticks)
            seg_l = self._retime_waypoint(q_prev["left"], segs_raw["left"], move_len)
            seg_r = self._retime_waypoint(q_prev["right"], segs_raw["right"], move_len)
            if has_waist_chain and q_w_wp is not None and q_w_prev is not None:
                if move_len > 0:
                    u_w = np.linspace(1.0 / move_len, 1.0, move_len)
                    e_w = (3.0 * u_w * u_w - 2.0 * u_w * u_w * u_w)[:, None]
                    waist_seg = q_w_prev[None, :] + e_w * (q_w_wp - q_w_prev)[None, :]
                else:
                    waist_seg = np.zeros((0, self.robot.cfg_spec.waist_dim), dtype=np.float64)
            else:
                waist_seg = None
            q_prev = q_wp

            changed = {
                a: (eff_req[a] is not None) and (float(np.max(np.abs(eff_req[a] - eff_prev[a]))) > 1e-3)
                for a in ARMS
            }
            for a in ARMS:
                if eff_req[a] is not None:
                    last_eff[a] = eff_req[a].copy()
            settle_mbc = self._settle_ticks(dynamic=w_dyn, snap=snap)
            per_hold: dict[str, int] = {}
            for a in ARMS:
                if changed[a]:
                    is_cl = self.robot.wire_to_open_frac(a, eff_req[a]) < self.robot.wire_to_open_frac(a, eff_prev[a]) - 0.05
                    if w_hold > 0:
                        g_h = w_hold
                    elif is_rt or w_dyn:
                        g_h = 2
                    elif self.robot.cfg_spec.is_dex_hand:
                        g_h = 10
                    else:
                        g_h = DEFAULT_GRIP_CLOSE_TICKS if is_cl else DEFAULT_GRIP_OPEN_TICKS
                    per_hold[a] = max(w_hold, g_h, settle_mbc if is_last else 0)
                else:
                    per_hold[a] = max(w_hold, settle_mbc if is_last else 0)

            el_seg, tail_l = self._build_effector_traj(
                "left", eff_prev["left"], eff_req["left"] if changed["left"] else None, move_len, per_hold["left"]
            )
            er_seg, tail_r = self._build_effector_traj(
                "right", eff_prev["right"], eff_req["right"] if changed["right"] else None, move_len, per_hold["right"]
            )
            tail = max(tail_l, tail_r)
            if el_seg.shape[0] < move_len + tail:
                el_seg = np.vstack([el_seg, np.repeat(el_seg[-1:], move_len + tail - el_seg.shape[0], axis=0)])
            if er_seg.shape[0] < move_len + tail:
                er_seg = np.vstack([er_seg, np.repeat(er_seg[-1:], move_len + tail - er_seg.shape[0], axis=0)])
            for a in ARMS:
                if changed[a] and eff_req[a] is not None:
                    eff_prev[a] = eff_req[a].copy()

            if move_len > 0:
                if floor or w_ticks or (w_steps is not None and int(w_steps) > 0):
                    min_m = move_len
                elif is_rt or move_len <= MIN_MOVE_TICKS:
                    min_m = move_len if move_len <= MIN_MOVE_TICKS else 1
                else:
                    dq_l = float(np.sum(np.abs(np.diff(seg_l, axis=0)), axis=0).max()) if move_len >= 2 else 0.0
                    dq_r = float(np.sum(np.abs(np.diff(seg_r, axis=0)), axis=0).max()) if move_len >= 2 else 0.0
                    min_m = min(move_len, max(MIN_MOVE_TICKS, int(math.ceil(max(dq_l, dq_r) / MAX_JOINT_STEP_RAD))))
                ent_m: dict[str, Any] = {
                    "is_dwell": False, "len": move_len, "min_len": min_m,
                    "arm_l": seg_l, "arm_r": seg_r, "eff_l": el_seg[:move_len], "eff_r": er_seg[:move_len],
                }
                if waist_seg is not None:
                    ent_m["waist"] = waist_seg
                chain_entries.append(ent_m)
            if tail > 0:
                ent_d: dict[str, Any] = {
                    "is_dwell": True,
                    "len": tail,
                    "min_len": tail,
                    "arm_l": np.repeat(q_prev["left"][None, :], tail, axis=0),
                    "arm_r": np.repeat(q_prev["right"][None, :], tail, axis=0),
                    "eff_l": el_seg[move_len : move_len + tail],
                    "eff_r": er_seg[move_len : move_len + tail],
                }
                if has_waist_chain and q_w_wp is not None:
                    ent_d["waist"] = np.repeat(q_w_wp[None, :], tail, axis=0)
                chain_entries.append(ent_d)
            if has_waist_chain and q_w_wp is not None:
                q_w_prev = q_w_wp

        if has_waist_chain:
            self.robot.update_reference_joints(snap)

        max_chain = min(_effective_max_ticks(snap, MAX_CHAIN_TICKS), MAX_CHAIN_TICKS)
        ok_comp, comp_entries = self._compress_chain_entries(chain_entries, max_chain)
        if not ok_comp:
            return self._finish_report(
                CADActReport(
                    ok=False,
                    steps=0,
                    planner_used="move_both_chain",
                    reason="chain_exceeds_max_ticks: split into 2 move_both_chain calls",
                ),
                raise_on_fault=raise_on_fault,
            )
        arm_l = np.vstack([e["arm_l"] for e in comp_entries])
        arm_r = np.vstack([e["arm_r"] for e in comp_entries])
        eff_l = np.vstack([e["eff_l"] for e in comp_entries])
        eff_r = np.vstack([e["eff_r"] for e in comp_entries])
        waist_traj = np.vstack([e["waist"] for e in comp_entries]) if has_waist_chain else None
        witness: dict[str, Any] = {}
        mid_ok, mid_gap = self._check_segment_inter_arm_clearance(
            arm_l,
            arm_r,
            snap.arms["left"].grip,
            snap.arms["right"].grip,
            snap=snap,
            min_clearance_m=min_clearance_m,
            eff_l_traj=eff_l,
            eff_r_traj=eff_r,
            witness=witness,
        )
        if not mid_ok:
            return self._finish_report(
                CADActReport(
                    ok=False,
                    planner_used="move_both_chain",
                    extra={"nearest_pair": witness},
                    reason=f"mid_trajectory_bimanual_collision ({mid_gap*1000:.1f}mm)",
                ),
                raise_on_fault=raise_on_fault,
            )
        sc_warns: list[str] = []
        for a_sc in moved_arms:
            tr_sc = arm_l if a_sc == "left" else arm_r
            eff_sc = eff_l if a_sc == "left" else eff_r
            blocked = self._sweep_obstruction(a_sc, tr_sc, eff_sc, snap)
            if blocked:
                return self._finish_report(
                    CADActReport(ok=False, planner_used="move_both_chain", reason=blocked), raise_on_fault=raise_on_fault,
                )
            sc_ok, _, sc_reason = self._check_arm_scene_clearance(
                a_sc, tr_sc, snap, target_xy=(float(T_last_ref[a_sc][0, 3]), float(T_last_ref[a_sc][1, 3])), eff_traj=eff_sc,
            )
            if not sc_ok:
                sc_warns.append(f"SCENE_CLEARANCE_WARN({sc_reason})")
        H = int(arm_l.shape[0])

        final_sq_inset = (
            applied_sq_inset
            if applied_sq_inset > 0.0
            else (mbc_sq_inset if (sq_active and has_waist_chain and not released_sq) else 0.0)
        )
        if dry_run:
            dry_extra: dict[str, Any] = {"planned_steps": int(H), "inter_arm_gap_m": float(mid_gap)}
            if final_sq_inset > 0.0:
                dry_extra["squeeze_inset_mm"] = round(final_sq_inset * 1000.0, 2)
            return CADActReport(
                planner_used="dry_move_both_chain", advisory="; ".join(sc_warns),
                extra=dry_extra,
            )

        snap_after = self._submit_chunk(
            left_arm_traj=arm_l,
            right_arm_traj=arm_r,
            left_eff_traj=eff_l,
            right_eff_traj=eff_r,
            waist_traj=waist_traj,
            planner_used="move_both_chain",
            capture_views=capture_views,
            capture_history=capture_history,
        )
        errors = self._measured_errors(snap_after, {a: (last_frame[a], T_last_ref[a]) for a in moved_arms})
        if final_sq_inset > 0.0:
            errors.setdefault("extra", {})["squeeze_inset_mm"] = round(final_sq_inset * 1000.0, 2)
        ev_l = self._eval_grip_state("left", snap_after, last_eff["left"])
        ev_r = self._eval_grip_state("right", snap_after, last_eff["right"])
        return self._finish_report(
            CADActReport(
                ok=True,
                steps=H,
                dispatches=1,
                **errors,
                grasped=bool(ev_l[0] or ev_r[0]),
                settled=True,
                held_transition=(ev_l[1] if ev_l[1] != "none" else ev_r[1]),
                advisory="; ".join(x for x in ([ev_l[2], ev_r[2]] + sc_warns) if x),
                planner_used="move_both_chain",
            )
        )

    def rotate_ee(
        self,
        arm: str,
        axis: Any,
        angle_rad: float,
        *,
        local_axis: bool = True,
        pivot_xyz: Any = None,
        delta_xyz: Sequence[float] = (0.0, 0.0, 0.0),
        frame: str = "grasp",
        grip: Any = None,
        hand: Any = None,
        gap_m: float | None = None,
        gentle: bool = True,
        speed_scale: float | None = None,
        dynamic: bool = False,
        return_after_ticks: int | None = None,
        settle_ticks: int | None = None,
        pivot_tolerance_m: float | None = None,
        min_clearance_m: float | None = None,
        capture_views: bool = True,
        capture_history: bool | None = None,
        raise_on_fault: bool = False,
    ) -> CADActReport:
        """Rotate around a local or world axis, optionally about a measured `pivot_xyz`.

        For a rigid pivot, `extra` reports its FK location (`actual_pivot_xyz`)
        and signed error (`pivot_delta_mm` = observed minus requested endpoint).
        Set return_after_ticks=N for a single out-and-back pulse. Retrace the
        same path after N EXTRA ticks at the peak (0 for immediate reversal).
        Start in a stable no-flow pose; use a small angle and preserve the grip.
        The final measurement is of the return, not of the peak or fluid flow.
        pivot_tolerance_m bounds planned FK drift for a stationary pivot;
        it cannot bound physical lag or in-hand slip.
        """
        pivot_tol_adv = ""
        eff_pivot_tol: float | None = None
        if pivot_tolerance_m is not None:
            try:
                pt_val = float(pivot_tolerance_m)
            except (TypeError, ValueError):
                pt_val = float("nan")
            if (
                pivot_xyz is None
                or not np.isfinite(pt_val)
                or pt_val <= 0.0
                or np.any(np.asarray(delta_xyz, dtype=np.float64) != 0.0)
            ):
                pivot_tol_adv = (
                    "PIVOT_TOLERANCE_IGNORED: pivot_tolerance_m applies only to a stationary "
                    "pivot_xyz with positive tolerance and zero delta_xyz"
                )
            else:
                eff_pivot_tol = pt_val
        pulse = return_after_ticks is not None
        if pulse and (not isinstance(return_after_ticks, (int, np.integer))
                      or isinstance(return_after_ticks, bool)
                      or not 0 <= return_after_ticks <= MAX_CHAIN_TICKS):
            raise ValueError('return_after_ticks must be a nonnegative integer within one chunk')
        if settle_ticks is not None and (
            not isinstance(settle_ticks, (int, np.integer))
            or isinstance(settle_ticks, bool)
            or not 0 <= int(settle_ticks) <= MAX_CHAIN_TICKS
        ):
            raise ValueError('settle_ticks must be a nonnegative integer within one chunk')
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        snap = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap)
        q_cur = self._latched_q(arm, snap)
        off = self._frame_offset(frame, arm, snap=snap)
        # A world pivot was observed at the measured pose, not at the last
        # command. Keep the command as the first interpolation knot so the
        # controller does not abruptly release a preloaded contact. For an
        # in-place turn with no explicit pivot, preserve the commanded center.
        q_ref = self.robot.clamp_q(arm, snap.arms[arm].joints) if pivot_xyz is not None else q_cur
        T_fl_start = self.robot.fk(arm, q_ref)
        T_start = self.robot.fk(arm, q_ref, offset_local=off)

        ax = np.asarray(axis, dtype=np.float64).reshape(3)
        ax_n = float(np.linalg.norm(ax))
        if ax_n < 1e-9:
            raise ValueError("rotate_ee requires a non-zero axis vector")
        ax = ax / ax_n
        ax_w = (T_start[:3, :3] @ ax) if local_axis else ax

        ang = float(angle_rad)
        dxyz = np.asarray(delta_xyz, dtype=np.float64).reshape(3)
        pv = np.asarray(pivot_xyz, dtype=np.float64).reshape(3) if pivot_xyz is not None else None
        # Anchor IK directly on the flange-fixed pivot point (e.g. vessel spout) when pivot_xyz is given
        # so 6-DoF position-priority fallback pins the world pivot <6mm rather than swinging it 3-5cm laterally.
        ik_off = (T_fl_start[:3, :3].T @ (pv - T_fl_start[:3, 3])) if pv is not None else off
        n_knots = max(4, min(16, int(math.ceil(abs(ang) / 0.15))))
        q_knots = [q_cur.copy()]
        last_pe, last_re, last_ok = 0.0, 0.0, True
        max_anchor_pe = 0.0
        T_ref_end = T_start.copy()

        for k in range(1, n_knots + 1):
            s = float(k) / float(n_knots)
            dR = Rotation.from_rotvec(ax_w * (ang * s)).as_matrix()
            T_k = np.eye(4, dtype=np.float64)
            T_k[:3, :3] = dR @ T_start[:3, :3]
            if pv is not None:
                T_k[:3, 3] = pv + s * dxyz
            else:
                T_k[:3, 3] = T_start[:3, 3] + s * dxyz
            qk, okk, pek, rek = self.robot.solve_ik(arm, T_k, q_knots[-1], offset_local=ik_off)
            if not okk:
                max_r_pv = 0.30 if pv is not None else (math.pi / 4)
                q_p, ok_p, pe_p, re_p = self.robot.solve_ik_position_priority(
                    arm, T_k[:3, 3], T_k[:3, :3], q_knots[-1], offset_local=ik_off, max_rot_rad=max_r_pv
                )
                if ok_p or pe_p < pek:
                    qk, okk, pek, rek = q_p, ok_p, pe_p, re_p
            if pv is not None and self.robot.arm_dof == 6:
                def _jmargin(q_v: np.ndarray) -> float:
                    return float(np.min(np.minimum(q_v - self.robot.q_min[arm], self.robot.q_max[arm] - q_v)))

                if (not okk) or _jmargin(qk) < math.radians(2.0):
                    best_key = (bool(okk), round(_jmargin(qk), 4))
                    u_fwd_k = T_k[:3, :3] @ self.robot.u_fwd
                    cands_r: list[tuple[np.ndarray, bool, float, float]] = []
                    cands_r.append(
                        self.robot.solve_ik_position_priority(
                            arm, T_k[:3, 3], T_k[:3, :3], q_knots[-1], offset_local=ik_off, max_rot_rad=0.38
                        )
                    )
                    for r_deg in (-8.0, 8.0, -16.0, 16.0):
                        R_rel = Rotation.from_rotvec(u_fwd_k * math.radians(r_deg)).as_matrix() @ T_k[:3, :3]
                        cands_r.append(
                            self.robot.solve_ik_position_priority(
                                arm, T_k[:3, 3], R_rel, q_knots[-1], offset_local=ik_off, max_rot_rad=0.38
                            )
                        )
                    for q_c, ok_c, pe_c, re_c in cands_r:
                        if pe_c <= 0.008 and float(np.max(np.abs(q_c - q_knots[-1]))) <= 0.45:
                            key_c = (bool(ok_c), round(_jmargin(q_c), 4))
                            if key_c > best_key:
                                qk, okk, pek, rek = q_c, ok_c, pe_c, re_c
                                best_key = key_c
            q_knots.append(qk)
            max_anchor_pe = max(max_anchor_pe, float(pek))
            last_pe, last_re, last_ok = pek, rek, okk
            if pv is not None:
                T_ref_end = np.eye(4, dtype=np.float64)
                T_ref_end[:3, :3] = T_k[:3, :3]
                T_ref_end[:3, 3] = pv + dR @ (T_start[:3, 3] - pv) + s * dxyz
            else:
                T_ref_end = T_k

        err_cap_mm = 14.0 if pv is not None else 24.0
        chk_pe = max_anchor_pe if pv is not None else last_pe
        if (not last_ok) or (chk_pe * 1000.0 > err_cap_mm):
            return self._finish_report(
                CADActReport(
                    ok=False,
                    final_err_mm=round(chk_pe * 1000.0, 2),
                    rot_err_deg=round(math.degrees(last_re), 2),
                    planner_used=f"rotate_ee_{arm}",
                    reason=f"rotate_ee_ik_unreachable ({chk_pe*1000:.1f}mm, rot={math.degrees(last_re):.1f}deg)",
                ),
                raise_on_fault=raise_on_fault,
            )

        is_rt, _ = self._substep_retiming(snap)
        knots_arr = np.asarray(q_knots, dtype=np.float64)
        dq_step = float(np.max(np.abs(np.diff(knots_arr, axis=0)).sum(axis=0)))
        spd = self._resolve_speed_scale(speed_scale, gentle=gentle, dynamic=dynamic, snap=snap)
        min_ticks = 3 if dynamic else MIN_MOVE_TICKS
        step_rad = max(0.015, MAX_JOINT_STEP_RAD * spd)
        if is_rt:
            n_ticks = max(2, min(6, int(math.ceil(abs(ang) / 0.35))))
            taus = np.linspace(1.0 / float(n_ticks), 1.0, n_ticks, dtype=np.float64)
        else:
            n_ticks = min(MAX_MOVE_TICKS, max(min_ticks, int(math.ceil(dq_step / step_rad)), int(math.ceil(abs(ang) / (0.04 * spd)))))
            taus = np.array([_smooth_s(float(i + 1) / float(n_ticks)) for i in range(n_ticks)], dtype=np.float64)
        t0 = np.linspace(0.0, 1.0, knots_arr.shape[0])
        seg_q = np.column_stack([np.interp(taus, t0, knots_arr[:, j]) for j in range(self.robot.arm_dof)])

        other_arm = "right" if arm == "left" else "left"
        q_other = self._stationary_q(other_arm, snap)
        eff_cur = self._latched_eff(arm, snap)
        eff_other = self._latched_eff(other_arm, snap)
        eff_tgt = self._resolve_eff_target(arm, snap, grip=grip, hand=hand, gap_m=gap_m)
        pulse_info: dict[str, Any] = {}
        if pivot_tol_adv:
            pulse_info["pivot_tolerance_ignored"] = True
        if eff_pivot_tol is not None:
            # Knot residuals can miss a bowed path between IK solutions. Test
            # each commanded sample; reversal will reuse exactly these rows.
            drift = max(float(np.linalg.norm(self.robot.fk(arm, q, offset_local=ik_off)[:3, 3] - pv))
                        for q in np.vstack([q_cur, seg_q]))
            pulse_info['planned_pivot_drift_mm'] = round(1000.*drift, 3)
            if drift > eff_pivot_tol:
                return self._finish_report(CADActReport(
                    ok=False, planner_used=f'rotate_ee_{arm}', reason='pivot_drift_exceeds_tolerance',
                    extra=pulse_info), raise_on_fault=raise_on_fault)
        if pulse:
            if eff_tgt is not None and not np.allclose(eff_cur, eff_tgt, atol=1e-6):
                raise ValueError('set the grip before a rotation pulse')
            # The original end is now a turning point. Settle only AFTER
            # reversal, keeping the original IK branch and grip preload.
            peak_q = seg_q[-1:]
            peak_fk = self.robot.fk(arm, peak_q[0], offset_local=ik_off)
            rotation = Rotation.from_matrix(peak_fk[:3, :3] @ T_start[:3, :3].T)
            pulse_info.update(peak_tick=n_ticks, peak_extra_ticks=int(return_after_ticks),
                              planned_peak_deg=round(math.degrees(float(rotation.as_rotvec() @ ax_w)), 3),
                              planned_peak_xyz=peak_fk[:3, 3].round(6).tolist())
            seg_q = np.vstack([seg_q, np.repeat(peak_q, return_after_ticks, axis=0),
                               seg_q[-2::-1], q_cur])
            T_ref_end = T_start
        tail_req = (
            int(settle_ticks)
            if settle_ticks is not None
            else (2 if (dynamic or is_rt) else max(10, self._settle_ticks(dynamic=dynamic, snap=snap)))
        )
        eff_traj, tail = self._build_effector_traj(arm, eff_cur, eff_tgt, seg_q.shape[0], tail_req)
        arm_traj = np.vstack([seg_q, np.repeat(seg_q[-1:], tail, axis=0)])
        H = arm_traj.shape[0]
        if pulse:
            bound = getattr(snap, 'max_chunk_size', None) or MAX_CHAIN_TICKS
            if H > min(MAX_CHAIN_TICKS, bound):
                return self._finish_report(CADActReport(
                    ok=False, planner_used=f'rotate_ee_{arm}', reason='pulse_exceeds_chunk',
                    extra=dict(pulse_info, planned_steps=H)), raise_on_fault=raise_on_fault)
        rot_clr = self._resolve_clr_thresh(min_clearance_m)
        eff_other_traj = np.repeat(eff_other[None, :], H, axis=0)
        mid_ok, mid_gap = self._check_single_arm_traj_clearance(
            arm,
            arm_traj,
            q_other,
            snap,
            rot_clr,
            eff_traj=eff_traj,
            eff_other=eff_other_traj,
        )
        if not mid_ok:
            return self._finish_report(
                CADActReport(
                    ok=False,
                    steps=0,
                    planner_used=f"rotate_ee_{arm}",
                    reason=f"mid_trajectory_inter_arm_collision ({mid_gap*1000:.1f}mm)",
                ),
                raise_on_fault=raise_on_fault,
            )

        snap_after = self._submit_chunk(
            left_arm_traj=arm_traj if arm == "left" else np.repeat(q_other[None, :], H, axis=0),
            right_arm_traj=arm_traj if arm == "right" else np.repeat(q_other[None, :], H, axis=0),
            left_eff_traj=eff_traj if arm == "left" else eff_other_traj,
            right_eff_traj=eff_traj if arm == "right" else eff_other_traj,
            planner_used=f"rotate_ee_{arm}",
            capture_views=capture_views,
            capture_history=capture_history,
            view_cams=("head", f"{arm}_wrist"),
        )
        T_act = self.robot.fk(arm, snap_after.arms[arm].joints, offset_local=ik_off)
        tgt_end_xyz = (pv if pulse else pv + dxyz) if pv is not None else T_ref_end[:3, 3]
        err_xyz_mm = (T_act[:3, 3] - tgt_end_xyz) * 1000.0
        res_mm = float(np.linalg.norm(err_xyz_mm))
        rot_err = Rotation.from_matrix(T_act[:3, :3] @ T_ref_end[:3, :3].T).magnitude()
        grasped, h_trans, h_adv = self._eval_grip_state(arm, snap_after, eff_tgt)
        rot_extra: dict[str, Any] = pulse_info
        if pv is not None:
            rot_extra["max_pivot_ik_err_mm"] = round(max_anchor_pe * 1000.0, 2)
            rot_extra["actual_pivot_xyz"] = np.round(T_act[:3, 3], 6).tolist()
            rot_extra["pivot_delta_mm"] = np.round(err_xyz_mm, 3).tolist()
        return self._finish_report(
            CADActReport(
                ok=True,
                steps=H,
                dispatches=1,
                final_err_mm=round(res_mm, 2),
                residual_err_mm=round(res_mm, 2),
                rot_err_deg=round(math.degrees(rot_err), 2),
                jaw_gap_m=round(self.robot.gap_for_open_frac(float(snap_after.arms[arm].grip)), 4),
                grasped=grasped,
                settled=True,
                held_transition=h_trans,
                advisory="; ".join(filter(None, [h_adv, pivot_tol_adv])),
                planner_used=f"rotate_ee_{arm}",
                extra=rot_extra,
            )
        )

    def handoff(
        self,
        from_arm: str,
        to_arm: str,
        *,
        meet_xyz: Any = None,
        grip_to: Any = "close",
        grip_from: Any = "open",
        hand_to: Any = "power",
        hand_from: Any = "open",
        retreat_offset: Sequence[float] = (0.0, 0.0, 0.10),
        capture_views: bool = True,
        gentle: bool = True,
        raise_on_fault: bool = False,
    ) -> CADActReport:
        """Meet, close the receiver, then release and withdraw only after contact.

        Up to three dispatches. Check extra['transfer'] and verify the load
        visually. For fragile or flexible items perform each step manually.
        """
        if from_arm not in ARMS or to_arm not in ARMS or from_arm == to_arm:
            raise ValueError(f"handoff requires distinct arms in {ARMS}, got {from_arm!r} -> {to_arm!r}")
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        m_xyz = (
            np.asarray(meet_xyz, dtype=np.float64).reshape(3)
            if meet_xyz is not None
            else np.array([0.48, 0.0, max(float(self.robot.table_z) + 0.22, 0.96)], dtype=np.float64)
        )
        side_off = np.array([0.0, 0.025 if from_arm == "left" else -0.025, 0.0], dtype=np.float64)
        p_from = (m_xyz + side_off).tolist()
        p_to = (m_xyz - side_off).tolist()
        is_dex = bool(self.robot.cfg_spec.is_dex_hand)
        kw_open_to = {f"{to_arm}_hand": "open"} if is_dex else {f"{to_arm}_grip": 1.0}
        r1 = self.move_both(
            **{
                from_arm: {"xyz": p_from, "approach": "front", "free_roll": True},
                to_arm: {"xyz": p_to, "approach": "front", "free_roll": True},
                **kw_open_to,
                "gentle": gentle,
                "capture_views": False,
                "raise_on_fault": raise_on_fault,
            }
        )
        if not r1.ok or not r1.settled:
            r1.extra['transfer'] = 'approach_failed'
            return r1

        # The holder alone can make a bimanual report look grasped. Evaluate
        # the receiving hand in isolation before releasing the other hand.
        r2 = self.grip(to_arm, hand=hand_to, capture_views=False) if is_dex else self.grip(
            to_arm, grip_to, capture_views=False)
        r2.dispatches += r1.dispatches
        r2.steps += r1.steps
        pad = r2.extra.get('pad_feedback', {}).get(to_arm, {})
        if (not r2.ok or not r2.settled or not r2.grasped
                or (is_dex and (not pad.get('opposed') or pad.get('shifted')))):
            r2.extra['transfer'] = 'unconfirmed'
            r2.settled = False
            r2.advisory = '; '.join(filter(None, (r2.advisory,
                f'RECEIVER_UNCONFIRMED: {from_arm} not released; check support on both sides')))
            if capture_views:
                self.runtime.queue_current_views(tag='handoff_check')
            if not r2.ok and raise_on_fault:
                raise CADMotionFault(r2)
            return r2

        p_ret = m_xyz + side_off + np.asarray(retreat_offset, dtype=np.float64).reshape(3)
        release = {'hand': hand_from} if is_dex else {'grip': grip_from}
        r3 = self.move_chain(from_arm, [release, dict(xyz=p_ret, approach='front', free_roll=True)],
                             gentle=gentle, capture_views=capture_views, raise_on_fault=raise_on_fault)
        r3.dispatches += r2.dispatches
        r3.steps += r2.steps
        r3.planner_used = 'handoff'
        r3.extra['transfer'] = 'verify_load' if r3.ok and r3.settled else 'check_release'
        return r3

    def move_point(
        self,
        arm: str,
        point_xyz: Any,
        target_xyz: Any = None,
        *,
        axis: Any = None,
        angle_rad: float = 0.0,
        target_R: Any = None,
        grip: Any = None,
        hand: Any = None,
        gap_m: float | None = None,
        dry_run: bool = False,
        gentle: bool = True,
        speed_scale: float | None = None,
        dynamic: bool = False,
        min_clearance_m: float | None = None,
        capture_views: bool = True,
        raise_on_fault: bool = False,
    ) -> CADActReport:
        """Translate or RCM-pivot any flange-fixed 3D point (`point_xyz`) to `target_xyz` in 1 dispatch."""
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        snap = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap)
        q_cur = self._latched_q(arm, snap)
        # point_xyz is measured in the current frame. Use the previous
        # setpoint only for trajectory continuity, not to infer a rigid offset.
        q_obs = self.robot.clamp_q(arm, snap.arms[arm].joints)
        T_fl0 = self.robot.fk(arm, q_obs)
        p_pt0 = np.asarray(point_xyz, dtype=np.float64).reshape(3)
        p_loc = T_fl0[:3, :3].T @ (p_pt0 - T_fl0[:3, 3])
        p_tgt = p_pt0.copy() if target_xyz is None else np.asarray(target_xyz, dtype=np.float64).reshape(3)

        if target_R is not None:
            R_des = np.asarray(target_R, dtype=np.float64).reshape(3, 3)
        elif axis is not None and abs(float(angle_rad)) > 1e-9:
            ax = np.asarray(axis, dtype=np.float64).reshape(3)
            ax /= max(float(np.linalg.norm(ax)), 1e-9)
            R_des = Rotation.from_rotvec(ax * float(angle_rad)).as_matrix() @ T_fl0[:3, :3]
        else:
            R_des = T_fl0[:3, :3].copy()

        T_pt_des = np.eye(4, dtype=np.float64)
        T_pt_des[:3, :3] = R_des
        T_pt_des[:3, 3] = p_tgt
        q_goal, ik_ok, pe, re = self.robot.solve_ik(arm, T_pt_des, q_obs, offset_local=p_loc, refine=True)
        if not ik_ok:
            q_p, ok_p, pe_p, re_p = self.robot.solve_ik_position_priority(
                arm, p_tgt, R_des, q_obs, offset_local=p_loc, max_rot_rad=math.pi / 4
            )
            if ok_p or pe_p < pe:
                q_goal, ik_ok, pe, re = q_p, ok_p, pe_p, re_p
        if not ik_ok or pe * 1000.0 > 20.0:
            return self._finish_report(
                CADActReport(
                    ok=False,
                    final_err_mm=round(pe * 1000.0, 2),
                    rot_err_deg=round(math.degrees(re), 2),
                    planner_used=f"move_point_{arm}",
                    reason=f"move_point_ik_unreachable ({pe*1000:.1f}mm)",
                ),
                raise_on_fault=raise_on_fault,
            )

        T_fl_des = self.robot.fk(arm, q_goal)
        other_arm = "right" if arm == "left" else "left"
        q_other = self._stationary_q(other_arm, snap)
        eff_cur = self._latched_eff(arm, snap)
        eff_other = self._latched_eff(other_arm, snap)
        eff_tgt = self._resolve_eff_target(arm, snap, grip=grip, hand=hand, gap_m=gap_m)
        clr_thresh = self._resolve_clr_thresh(min_clearance_m)
        eff_chk = eff_tgt if eff_tgt is not None else eff_cur
        end_ok, end_gap = self._check_inter_arm_clearance(
            q_goal if arm == "left" else q_other,
            snap.arms["left"].grip,
            q_goal if arm == "right" else q_other,
            snap.arms["right"].grip,
            snap=snap,
            min_clearance_m=min_clearance_m,
            q_hand_left=(eff_chk if arm == "left" else eff_other),
            q_hand_right=(eff_chk if arm == "right" else eff_other),
        )
        if not end_ok:
            return self._finish_report(
                CADActReport(
                    ok=False,
                    steps=0,
                    final_err_mm=round(pe * 1000.0, 2),
                    rot_err_deg=round(math.degrees(re), 2),
                    planner_used=f"move_point_{arm}",
                    reason=f"move_point_inter_arm_collision (gap={end_gap*1000:.1f}mm)",
                ),
                raise_on_fault=raise_on_fault,
            )

        spd = self._resolve_speed_scale(speed_scale, gentle=gentle, dynamic=dynamic, snap=snap)
        try:
            seg_q = self._plan_segment_joints(arm, q_cur, T_fl_des, q_goal, linear=True, speed_scale=spd, dynamic=dynamic)
        except _LinearIKFailed as exc:
            return self._finish_report(
                CADActReport(ok=False, steps=0, planner_used=f"move_point_{arm}", reason=str(exc)),
                raise_on_fault=raise_on_fault,
            )
        settle = self._settle_ticks(dynamic=dynamic, snap=snap)
        eff_traj, tail_n = self._build_effector_traj(arm, eff_cur, eff_tgt, seg_q.shape[0], settle)
        arm_traj = np.vstack([seg_q, np.repeat(seg_q[-1:], tail_n, axis=0)])
        H = arm_traj.shape[0]
        eff_other_traj = np.repeat(eff_other[None, :], H, axis=0)
        mid_ok, mid_gap = self._check_single_arm_traj_clearance(
            arm,
            arm_traj,
            q_other,
            snap,
            clr_thresh,
            eff_traj=eff_traj,
            eff_other=eff_other_traj,
        )
        if not mid_ok:
            return self._finish_report(
                CADActReport(
                    ok=False,
                    steps=0,
                    final_err_mm=round(pe * 1000.0, 2),
                    rot_err_deg=round(math.degrees(re), 2),
                    planner_used=f"move_point_{arm}",
                    reason=f"mid_trajectory_inter_arm_collision ({mid_gap*1000:.1f}mm)",
                ),
                raise_on_fault=raise_on_fault,
            )
        if not dynamic:
            blocked = self._sweep_obstruction(arm, arm_traj, eff_traj, snap)
            if blocked:
                return self._finish_report(
                    CADActReport(ok=False, planner_used=f"move_point_{arm}", reason=blocked),
                    raise_on_fault=raise_on_fault,
                )
        if dry_run:
            return self._finish_report(CADActReport(
                ok=True, final_err_mm=round(pe * 1000.0, 2), planner_used=f"dry_move_point_{arm}",
                extra={"planned_steps": H},
            ))
        snap_after = self._submit_chunk(
            left_arm_traj=arm_traj if arm == "left" else np.repeat(q_other[None, :], H, axis=0),
            right_arm_traj=arm_traj if arm == "right" else np.repeat(q_other[None, :], H, axis=0),
            left_eff_traj=eff_traj if arm == "left" else eff_other_traj,
            right_eff_traj=eff_traj if arm == "right" else eff_other_traj,
            planner_used=f"move_point_{arm}",
            capture_views=capture_views,
            view_cams=("head", f"{arm}_wrist"),
        )
        T_act = self.robot.fk(arm, snap_after.arms[arm].joints, offset_local=p_loc)
        delta_mm = (T_act[:3, 3] - p_tgt) * 1000.0
        res_mm = float(np.linalg.norm(delta_mm))
        rot_err = Rotation.from_matrix(R_des.T @ T_act[:3, :3]).magnitude()
        grasped, h_trans, h_adv = self._eval_grip_state(arm, snap_after, eff_tgt)
        return self._finish_report(
            CADActReport(
                ok=True,
                steps=H,
                dispatches=1,
                final_err_mm=round(res_mm, 2),
                residual_err_mm=round(res_mm, 2),
                rot_err_deg=round(math.degrees(rot_err), 2),
                extra={"actual_point_xyz": T_act[:3, 3].tolist(), "point_delta_mm": delta_mm.round(3).tolist()},
                jaw_gap_m=round(self.robot.gap_for_open_frac(float(snap_after.arms[arm].grip)), 4),
                grasped=grasped,
                settled=True,
                held_transition=h_trans,
                advisory=h_adv,
                planner_used=f"move_point_{arm}",
            )
        )

    def grip(
        self,
        arm: str,
        val: Any = None,
        *,
        gap_m: float | None = None,
        hand: Any = None,
        steps: int = DEFAULT_GRIP_TICKS,
        min_clearance_m: float | None = None,
        capture_views: bool = True,
    ) -> CADActReport:
        """Actuate gripper or 20-DoF Wuji hand to openness/preset/target in 1 smooth chunk."""
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        snap = self.runtime.latest_snapshot()
        eff_cur = self._latched_eff(arm, snap)
        eff_tgt = self._resolve_eff_target(arm, snap, grip=val, hand=hand, gap_m=gap_m)
        if eff_tgt is None:
            raise ValueError("grip() requires scalar/preset, gap_m, or hand vector")

        return self._grip_ramp(arm, snap, eff_cur, eff_tgt, steps, min_clearance_m, capture_views)

    def _grip_ramp(self, arm, snap, eff_cur, eff_tgt, steps, min_clearance_m, capture_views, *, dry_run=False, capture_history=None):

        is_rt, ats = self._substep_retiming(snap)
        if is_rt:
            H = 4 if int(steps) == DEFAULT_GRIP_TICKS else max(3, int(round(max(3, int(steps)) / max(1.0, ats))))
            ramp = max(1, H - 1)
            rows = [
                (1.0 - min(1.0, float(t + 1) / float(ramp))) * eff_cur
                + min(1.0, float(t + 1) / float(ramp)) * eff_tgt
                for t in range(H)
            ]
        else:
            H = max(12, int(steps))
            ramp = min(11, max(6, H - 5))
            rows = []
            for t in range(H):
                s = _smooth_s(float(t + 1) / float(ramp))
                rows.append((1.0 - s) * eff_cur + s * eff_tgt)
        eff_traj = np.asarray(rows, dtype=np.float64)

        other_arm = "right" if arm == "left" else "left"
        q_ls = self._stationary_q("left", snap)
        q_rs = self._stationary_q("right", snap)
        q_l = np.repeat(q_ls[None, :], H, axis=0)
        q_r = np.repeat(q_rs[None, :], H, axis=0)
        eff_other = np.repeat(self._latched_eff(other_arm, snap)[None, :], H, axis=0)
        clr_ok, clr_gap = self._check_effector_inter_arm_clearance(
            arm, q_ls, q_rs, eff_traj, eff_other, snap, min_clearance_m=min_clearance_m
        )
        if not clr_ok:
            return self._finish_report(
                CADActReport(
                    ok=False,
                    steps=0,
                    planner_used=f"grip_{arm}",
                    reason=f"hand_inter_arm_collision ({clr_gap*1000:.1f}mm)",
                )
            )
        if dry_run:
            return self._finish_report(CADActReport(planner_used=f"dry_grip_{arm}", extra={"planned_steps": H}))

        snap_after = self._submit_chunk(
            left_arm_traj=q_l,
            right_arm_traj=q_r,
            left_eff_traj=eff_traj if arm == "left" else eff_other,
            right_eff_traj=eff_traj if arm == "right" else eff_other,
            planner_used=f"grip_{arm}",
            capture_views=capture_views,
            capture_history=capture_history,
            view_cams=("head", f"{arm}_wrist"),
        )
        g_after = float(snap_after.arms[arm].grip)
        grasped, h_trans, h_adv = self._eval_grip_state(arm, snap_after, eff_tgt)
        return self._finish_report(
            CADActReport(
                ok=True,
                steps=H,
                dispatches=1,
                jaw_gap_m=round(self.robot.gap_for_open_frac(g_after), 4),
                grasped=grasped,
                settled=True,
                held_transition=h_trans,
                advisory=h_adv,
                planner_used=f"grip_{arm}",
            )
        )

    def hand_state(self, *, _record: bool = True) -> dict[str, Any]:
        """Read the observation sequence, held commands, and limits for scripting; no dispatch."""
        if self.runtime is None or not self.robot.cfg_spec.is_dex_hand:
            raise ValueError("hand_state requires a live dexterous hand")
        snap = self.runtime.latest_snapshot()
        limit = _effective_max_ticks(snap, MAX_HAND_PATH_TICKS)
        if snap.steps_left is not None:
            limit = max(0, min(limit, snap.steps_left))
        channels = command_limits(self, snap)
        if _record:
            self._last_hand_state_seq = int(snap.seq)
            self._last_hand_state_joints = {a: np.asarray(snap.arms[a].joints, dtype=np.float64).copy() for a in ARMS}
            self._last_hand_state_flange = {a: np.asarray(snap.arms[a].flange[:3, 3], dtype=np.float64).copy() for a in ARMS}
            self._last_hand_state_eff = {a: np.asarray(snap.arms[a].raw_effector, dtype=np.float64).copy() for a in ARMS}
        return dict(seq=snap.seq, max_ticks=limit, max_step_rad=MAX_JOINT_STEP_RAD,
                    channels={name: dict(command=q, lower=lo, upper=hi) for name, (q, lo, hi) in channels.items()},
                    hand_joint_names={arm: list(self.robot.gripper_joint_names[arm]) for arm in ARMS})

    def _hand_seq_current(self, seq: Any, snap: Snapshot) -> bool:
        """True if seq matches snap.seq, or only a single stationary hold bumped seq since hand_state()."""
        if isinstance(seq, (bool, np.bool_)) or not isinstance(seq, (int, np.integer)):
            return False
        seq_i, cur_i = int(seq), int(snap.seq)
        if seq_i == cur_i:
            return True
        if cur_i != seq_i + 1:
            return False
        if int(self._last_submit_seq) > seq_i or int(self._last_hand_state_seq) != seq_i:
            return False
        for a in ARMS:
            q0 = self._last_hand_state_joints.get(a)
            p0 = self._last_hand_state_flange.get(a)
            e0 = self._last_hand_state_eff.get(a)
            if q0 is None or p0 is None or e0 is None:
                return False
            q1 = np.asarray(snap.arms[a].joints, dtype=np.float64)
            p1 = np.asarray(snap.arms[a].flange[:3, 3], dtype=np.float64)
            e1 = np.asarray(snap.arms[a].raw_effector, dtype=np.float64)
            if q0.shape != q1.shape or p0.shape != p1.shape or e0.shape != e1.shape:
                return False
            if q0.size and float(np.max(np.abs(q1 - q0))) > 0.008:
                return False
            if float(np.linalg.norm(p1 - p0)) > 0.008:
                return False
            if e0.size and float(np.max(np.abs(e1 - e0))) > 0.03:
                return False
        return True

    def pad_geometry(self, arm: str, contacts: dict | None = None, *, pairs=(), hand=None, joints=None) -> dict:
        """Query distal surfaces at measured or candidate joints, in the current base_link.

        contacts maps finger names to observed XYZ points; returns the closest point
        on that finger's collision mesh. pairs is a sequence like [('thumb','index')].
        Mesh separation is modeled geometry, not measured force or object contact.
        """
        if self.runtime is None or arm not in ARMS:
            raise ValueError("pad_geometry requires a live left or right hand")
        snap = self.runtime.latest_snapshot()
        state = snap.arms[arm]
        if hand is None:
            hand_q: Any = state.raw_effector
        elif isinstance(hand, (str, dict)):
            resolved = self._resolve_eff_target(arm, snap, hand=hand)
            hand_q = resolved if resolved is not None else self.robot.build_wuji_hand_pose(arm, hand)
        else:
            hand_q = hand
        return self._pad_geometry.query(arm, state.joints if joints is None else joints,
                                        hand_q, snap.waist,
                                        contacts, pairs)

    def step_hand_path(
        self, seq: int, *, left_hand=None, right_hand=None, left_arm=None, right_arm=None,
        dry_run: bool = False, min_clearance_m: float | None = None,
        capture_views: bool = True, capture_history: bool = True, pad_pairs: dict | None = None,
    ) -> CADActReport:
        """Preview or execute one scripted chunk of absolute joint rows in radians.

        Plan from snap() and hand_state(). Supply at least one hand path (H x 20).
        Optional arm paths (H x arm_dof) run on exactly the same ticks. Omitted
        channels hold their current commands. Use a fresh seq after each chunk.
        Rows are checked and sent as supplied; no IK, clipping or interpolation
        here. The backend may interpolate between ticks as usual. Inspect
        snap(), pose and pad feedback and verify object motion before continuing.
        pad_pairs={'right': [('thumb','index')]} reports the minimum same-hand
        mesh gap on the requested path and the measured gap after execution.
        """
        if self.runtime is None or not self.robot.cfg_spec.is_dex_hand:
            raise ValueError("step_hand_path requires a live dexterous hand")
        if min_clearance_m is not None and not np.isfinite(min_clearance_m):
            raise ValueError("min_clearance_m must be finite")
        snap = self.runtime.latest_snapshot()
        tag = "step_hand_path"

        def reject(reason, **extra):
            return CADActReport(ok=False, settled=False, planner_used=tag, reason=reason, extra=extra)

        if snap.episode_done:
            return reject("episode_ended")
        if not self._hand_seq_current(seq, snap):
            return reject("stale_observation", current_seq=snap.seq)
        if left_hand is None and right_hand is None:
            raise ValueError("supply at least one hand path")
        inputs = dict(left_arm=left_arm, right_arm=right_arm, left_hand=left_hand, right_hand=right_hand)
        state = self.hand_state(_record=False)
        paths = {}
        ticks = None
        for name, value in inputs.items():
            if value is None:
                continue
            bounds = state["channels"][name]
            rows = np.asarray(value, dtype=np.float64)
            if rows.ndim != 2 or rows.shape[1] != len(bounds["command"]) or not len(rows) or not np.isfinite(rows).all():
                raise ValueError(f"{name} needs finite (ticks, {len(bounds['command'])}) rows")
            if ticks is not None and ticks != len(rows):
                raise ValueError("all supplied paths must have the same number of rows")
            ticks = len(rows)
            if ticks > state["max_ticks"]:
                return reject("hand_path_exceeds_tick_limit", max_ticks=state["max_ticks"])
            violations = np.argwhere((rows < bounds["lower"]) | (rows > bounds["upper"]))
            if len(violations):
                tick, joint = map(int, violations[0])
                return reject("hand_path_joint_limit", channel=name, tick=tick + 1, joint=joint)
            dq = np.abs(np.diff(np.vstack([bounds["command"], rows]), axis=0))
            violations = np.argwhere(dq > MAX_JOINT_STEP_RAD + 1e-9)
            if len(violations):
                tick, joint = map(int, violations[0])
                return reject("hand_path_slew_limit", channel=name, tick=tick + 1, joint=joint,
                              delta_rad=round(float(dq[tick, joint]), 5))
            paths[name] = rows.copy()
        for name, bounds in state["channels"].items():
            if name not in paths:
                paths[name] = np.repeat(bounds["command"][None, :], ticks, axis=0)

        self.robot.update_reference_joints(snap)
        witness = {}
        # Include the measured starting configuration, not only the first requested row.
        arms = {a: np.vstack([snap.arms[a].joints, paths[f"{a}_arm"]]) for a in ARMS}
        hands = {a: np.vstack([snap.arms[a].raw_effector, paths[f"{a}_hand"]]) for a in ARMS}
        clear, gap = self._check_segment_inter_arm_clearance(
            arms["left"], arms["right"], snap.arms["left"].grip, snap.arms["right"].grip,
            snap=snap, min_clearance_m=min_clearance_m, n_samples=ticks + 1, witness=witness,
            eff_l_traj=hands["left"], eff_r_traj=hands["right"],
        )
        if not clear:
            return reject("hand_path_inter_arm_collision", nearest_pair=witness)
        notices, goals = [], {}
        for arm in ARMS:
            arm_moves = inputs[f"{arm}_arm"] is not None
            if not arm_moves and inputs[f"{arm}_hand"] is None:
                continue
            blocked = self._sweep_obstruction(arm, arms[arm], hands[arm], snap) if arm_moves else ""
            if blocked:
                return reject(blocked)
            if arm_moves:
                goals[arm] = ("flange", self.robot.fk(arm, paths[f"{arm}_arm"][-1]))
            scene_ok, _, why = self._check_arm_scene_clearance(
                arm, arms[arm], snap, eff_traj=hands[arm], n_samples=ticks + 1,
            )
            if not scene_ok:
                notices.append(f"SCENE_CLEARANCE_WARN({why})")
        details = dict(planned_steps=ticks, inter_arm_gap_m=gap, observation_seq=seq)
        pairs_by_arm = {}
        for arm, pairs in (pad_pairs or {}).items():
            if arm not in ARMS:
                raise ValueError("pad_pairs keys must be left or right")
            pairs_by_arm[arm] = tuple(pairs)
        if pairs_by_arm:
            planned = {}
            for arm, pairs in pairs_by_arm.items():
                gaps = {}
                for tick, (q, shape) in enumerate(zip(arms[arm][1:], hands[arm][1:]), 1):
                    preview = self._pad_geometry.query(arm, q, shape, snap.waist, None, pairs)
                    for name, distance in preview["pairs"].items():
                        if name not in gaps or distance["mesh_gap_mm"] < gaps[name]["mesh_gap_mm"]:
                            gaps[name] = dict(distance, tick=tick)
                planned[arm] = gaps
            details["planned_pad_gaps"] = planned
        if dry_run:
            return CADActReport(planner_used=f"dry_{tag}", advisory="; ".join(notices), extra=details)

        current = self.runtime.latest_snapshot()
        if current.seq != snap.seq or current.dispatch_count != snap.dispatch_count:
            stationary_ok = (
                int(current.seq) == int(snap.seq) + 1
                and int(current.seq) - int(seq) <= 1
                and int(self._last_submit_seq) <= int(snap.seq)
            )
            if stationary_ok:
                for a in ARMS:
                    q0 = np.asarray(snap.arms[a].joints, dtype=np.float64)
                    q1 = np.asarray(current.arms[a].joints, dtype=np.float64)
                    p0 = np.asarray(snap.arms[a].flange[:3, 3], dtype=np.float64)
                    p1 = np.asarray(current.arms[a].flange[:3, 3], dtype=np.float64)
                    e0 = np.asarray(snap.arms[a].raw_effector, dtype=np.float64)
                    e1 = np.asarray(current.arms[a].raw_effector, dtype=np.float64)
                    if (
                        q0.shape != q1.shape or p0.shape != p1.shape or e0.shape != e1.shape
                        or (q0.size and float(np.max(np.abs(q1 - q0))) > 0.008)
                        or float(np.linalg.norm(p1 - p0)) > 0.008
                        or (e0.size and float(np.max(np.abs(e1 - e0))) > 0.03)
                    ):
                        stationary_ok = False
                        break
            if not stationary_ok:
                return reject("stale_observation", current_seq=current.seq)
        after = self._submit_chunk(
            left_arm_traj=paths["left_arm"], right_arm_traj=paths["right_arm"],
            left_eff_traj=paths["left_hand"], right_eff_traj=paths["right_hand"],
            planner_used=tag, capture_views=capture_views, capture_history=capture_history,
        )
        advanced = after.seq != current.seq and after.dispatch_count > current.dispatch_count
        details["observed_seq"] = after.seq
        details["observed_steps"] = after.step - current.step
        details["hand_tracking_rad"] = {
            a: np.abs(after.arms[a].raw_effector - paths[f"{a}_hand"][-1]).round(5).tolist() for a in ARMS
        }
        if advanced and pairs_by_arm:
            details["observed_pad_gaps"] = {
                a: self.pad_geometry(a, pairs=pairs)["pairs"] for a, pairs in pairs_by_arm.items()
            }
        estimates = [self._eval_grip_state(a, after, paths[f"{a}_hand"][-1]
                                          if inputs[f"{a}_hand"] is not None else None) for a in ARMS] if advanced else []
        transitions = [t for _, t, _ in estimates]
        transition = next((t for t in ("hold_lost", "release_unconfirmed", "acquired", "released",
                                       "closed_empty", "contact", "unverified", "maintained") if t in transitions), "none")
        return self._finish_report(CADActReport(
            ok=advanced, settled=advanced, steps=ticks, dispatches=1, planner_used=tag,
            reason="" if advanced else "hand_path_no_fresh_observation",
            grasped=any(g for g, _, _ in estimates), held_transition=transition,
            advisory="; ".join(notices + [note for _, _, note in estimates if note]),
            **self._measured_errors(after, goals, **details),
        ))

    def step_hand_segments(
        self,
        seq: int,
        segments: list[dict[str, Any]],
        *,
        frame: str = "grasp",
        approach: str = "auto",
        free_roll: bool = False,
        dry_run: bool = False,
        min_clearance_m: float | None = None,
        capture_views: bool = True,
        capture_history: bool = True,
        pad_pairs: dict | None = None,
    ) -> CADActReport:
        """Compile multiple dexterous-hand/arm segments into ONE smooth step_hand_path chunk.

        Each dict in `segments` may include:
          - `left_hand` / `right_hand`: 20-DOF joint vector, preset name, or dict spec
          - `left_arm` / `right_arm` (or aliases `left` / `right`): arm_dof joint vector, XYZ, 4x4 T, or pose dict
          - `steps`: optional desired transit ticks (auto-raised to satisfy MAX_JOINT_STEP_RAD)
          - `hold_ticks`: optional dwell ticks at the end of the segment
        Uses smooth cubic-Hermite easing and delegates to step_hand_path for full bounds,
        slew, collision, scene clearance, pad_pairs, and mid-chunk history checks.
        """
        if self.runtime is None or not self.robot.cfg_spec.is_dex_hand:
            raise ValueError("step_hand_segments requires a live dexterous hand")
        segs = list(segments or [])
        if not segs or not all(isinstance(sg, dict) for sg in segs):
            raise ValueError("step_hand_segments requires a non-empty list of dicts")
        snap = self.runtime.latest_snapshot()
        tag = "step_hand_segments"

        def reject(reason: str, **extra: Any) -> CADActReport:
            return CADActReport(ok=False, settled=False, planner_used=tag, reason=reason, extra=extra)

        if snap.episode_done:
            return reject("episode_ended")
        if not self._hand_seq_current(seq, snap):
            return reject("stale_observation", current_seq=snap.seq)

        state = self.hand_state(_record=False)
        self.robot.update_reference_joints(snap)
        chans = state["channels"]
        q_cur = {ch: chans[ch]["command"].copy() for ch in ("left_arm", "right_arm", "left_hand", "right_hand")}
        bufs: dict[str, list[np.ndarray]] = {ch: [] for ch in q_cur}
        used_channels: set[str] = set()

        for idx_s, seg in enumerate(segs):
            q_tgt = {ch: v.copy() for ch, v in q_cur.items()}
            for arm in ARMS:
                h_key = f"{arm}_hand"
                if seg.get(h_key) is not None:
                    hv = seg[h_key]
                    if isinstance(hv, (str, dict)):
                        resolved = self._resolve_eff_target(arm, snap, hand=hv)
                        if resolved is None:
                            return reject(f"segment_{idx_s}_{arm}_hand_invalid")
                        q_h = np.asarray(resolved, dtype=np.float64).reshape(-1)
                    else:
                        q_h = np.asarray(hv, dtype=np.float64)
                        if q_h.ndim != 1 or q_h.size != self.robot.eff_dim or not np.isfinite(q_h).all():
                            raise ValueError(f"segment {idx_s} {h_key} needs {self.robot.eff_dim} finite values or preset")
                    q_tgt[h_key] = np.clip(q_h, chans[h_key]["lower"], chans[h_key]["upper"])
                    used_channels.add(h_key)

            for arm in ARMS:
                a_key = f"{arm}_arm"
                raw_arm = seg.get(a_key, seg.get(arm))
                if raw_arm is not None:
                    is_joint_vec = False
                    if not isinstance(raw_arm, (str, dict)):
                        arr_a = np.asarray(raw_arm, dtype=np.float64)
                        if arr_a.ndim == 1 and arr_a.size == self.robot.arm_dof and np.isfinite(arr_a).all():
                            q_tgt[a_key] = np.clip(arr_a, chans[a_key]["lower"], chans[a_key]["upper"])
                            is_joint_vec = True
                    if not is_joint_vec:
                        fr_s = str(seg.get(f"{arm}_frame", seg.get("frame", frame)))
                        app_s = str(seg.get(f"{arm}_approach", seg.get("approach", approach)))
                        free_s = bool(seg.get("free_roll", free_roll))
                        y_s = float(seg[f"{arm}_yaw_rad"]) if seg.get(f"{arm}_yaw_rad") is not None else (
                            float(seg["yaw_rad"]) if seg.get("yaw_rad") is not None else None
                        )
                        p_s = float(seg[f"{arm}_pitch_rad"]) if seg.get(f"{arm}_pitch_rad") is not None else (
                            float(seg["pitch_rad"]) if seg.get("pitch_rad") is not None else None
                        )
                        _, _, q_g, ik_ok, pe, _ = self._resolve_target_pose(
                            arm, raw_arm, q_cur[a_key], yaw_rad=y_s, pitch_rad=p_s,
                            approach=app_s, free_roll=free_s, frame=fr_s, snap=snap,
                            hand_q=q_tgt[f"{arm}_hand"],
                        )
                        if (not ik_ok) or (pe * 1000.0 > 22.0):
                            return CADActReport(
                                ok=False,
                                settled=False,
                                planner_used=tag,
                                final_err_mm=round(pe * 1000.0, 2),
                                reason=f"segment_{idx_s}_{arm}_ik_unreachable ({pe*1000:.1f}mm)",
                            )
                        q_tgt[a_key] = np.clip(q_g, chans[a_key]["lower"], chans[a_key]["upper"])
                    used_channels.add(a_key)

            max_dq = max(float(np.max(np.abs(q_tgt[ch] - q_cur[ch]))) for ch in q_cur)
            min_slew_ticks = int(math.ceil(1.55 * max_dq / MAX_JOINT_STEP_RAD)) if max_dq > 1e-6 else 0
            req_steps = int(seg["steps"]) if seg.get("steps") is not None else 0
            seg_ticks = max(req_steps, min_slew_ticks, 4 if max_dq > 1e-6 else 0)
            if seg_ticks > 0:
                u = np.linspace(1.0 / seg_ticks, 1.0, seg_ticks)
                w = (3.0 * u * u - 2.0 * u * u * u)[:, None]
                for ch in q_cur:
                    rows = q_cur[ch][None, :] + w * (q_tgt[ch] - q_cur[ch])[None, :]
                    bufs[ch].append(np.clip(rows, chans[ch]["lower"], chans[ch]["upper"]))
            hold_t = max(0, int(seg.get("hold_ticks", 0)))
            if hold_t > 0:
                for ch in q_cur:
                    bufs[ch].append(np.repeat(q_tgt[ch][None, :], hold_t, axis=0))
            q_cur = q_tgt

        if not bufs["left_hand"]:
            return reject("empty_hand_segments")
        total_ticks = sum(len(b) for b in bufs["left_hand"])
        if total_ticks > state["max_ticks"]:
            return reject("hand_path_exceeds_tick_limit", planned_steps=total_ticks, max_ticks=state["max_ticks"])
        if "left_hand" not in used_channels and "right_hand" not in used_channels:
            used_channels.add("left_hand")
        kwargs_hp: dict[str, Any] = {
            ch: (np.vstack(bufs[ch]) if ch in used_channels else None)
            for ch in ("left_hand", "right_hand", "left_arm", "right_arm")
        }
        rep = self.step_hand_path(
            int(snap.seq),
            **kwargs_hp,
            dry_run=dry_run,
            min_clearance_m=min_clearance_m,
            capture_views=capture_views,
            capture_history=capture_history,
            pad_pairs=pad_pairs,
        )
        rep.planner_used = f"dry_{tag}" if dry_run else tag
        rep.extra["observation_seq"] = int(seq)
        rep.extra["compiled_segments"] = len(segs)
        return rep

    def hand(
        self,
        arm: str,
        val: Any = None,
        *,
        curl: float | None = None,
        thumb: float | None = None,
        index: float | None = None,
        middle: float | None = None,
        ring: float | None = None,
        pinky: float | None = None,
        spread: float | None = None,
        steps: int = DEFAULT_GRIP_TICKS,
        min_clearance_m: float | None = None,
        capture_views: bool = True,
    ) -> CADActReport:
        """Control Wuji 20-DoF hand (`curl` & per-finger kwargs: `0.0=open..1.0=closed`; presets: `'open'|'pinch'|'oppose_ready'|...`)."""
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        snap = self.runtime.latest_snapshot()
        if self.robot.cfg_spec.is_dex_hand and any(x is not None for x in (curl, thumb, index, middle, ring, pinky, spread)):
            base_q = snap.arms[arm].raw_effector if snap.arms[arm].raw_effector.size == self.robot.eff_dim else None
            q20 = self.robot.build_wuji_hand_pose(
                arm,
                val,
                curl=curl,
                thumb=thumb,
                index=index,
                middle=middle,
                ring=ring,
                pinky=pinky,
                spread=spread,
                base_q20=base_q,
            )
            return self.grip(arm, hand=q20, steps=steps, min_clearance_m=min_clearance_m, capture_views=capture_views)
        return self.grip(arm, hand=val, steps=steps, min_clearance_m=min_clearance_m, capture_views=capture_views)

    def drive_opposition(
        self, arm: str, delta_m: float, *, finger: str = "index", pivot_xyz=None, plane_normal=None,
        steps: int = DEFAULT_GRIP_TICKS, dry_run: bool = False, min_clearance_m: float | None = None,
        capture_views: bool = True, return_delta_m: float | None = None, cycles: int = 1,
        hold_ticks: int = 4, capture_history: bool | None = None,
    ) -> CADActReport:
        """Move two engaged fingers apart (+) or together (-) in metres; keep the wrist and other digits fixed."""
        if not self.robot.cfg_spec.is_dex_hand or arm not in ARMS:
            raise ValueError("select a dexterous hand")
        n_cyc = max(1, min(6, int(cycles)))
        n_hold = max(1, int(hold_ticks))
        if return_delta_m is not None and (not np.isfinite(return_delta_m) or abs(float(return_delta_m)) < 1e-6):
            raise ValueError("return_delta_m must be nonzero and finite")
        s = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(s)
        cmd = self._latched_eff(arm, s)
        state = s.arms[arm]
        goal, pair, n, start, progress = plan_opposition(
            self.robot, arm, state, cmd, finger, delta_m, plane_normal, pivot_xyz,
        )
        # Start from the measured position of the active digits: a resisting
        # mechanism may have stopped them well short of the last setpoint.
        cmd.reshape(5, 4)[pair] = state.raw_effector.reshape(5, 4)[pair]
        cmd = np.clip(cmd, *self.robot.hand_bounds[arm])
        def distal(st, hand):
            return self.robot.finger_array(arm, st.joints, hand)[pair, -2:]
        planned = progress(distal(state, goal))
        sweep = [distal(state, cmd + t * (goal - cmd)) for t in np.linspace(0, 1, 9)]
        drift = float(np.max(np.abs((np.asarray(sweep) - start) @ n)))
        was_clipped = bool(getattr(progress, "clipped", False))
        eff_d = float(getattr(progress, "effective_delta_m", delta_m))
        extra = {"planned_delta_mm": round(1000 * planned, 2), "depth_drift_mm": round(1000 * drift, 2)}
        if was_clipped:
            extra["clipped_to_pivot_arc"] = True
            extra["effective_delta_mm"] = round(1000.0 * eff_d, 2)
        planner = f"drive_opposition_{arm}"
        if was_clipped and (eff_d * float(delta_m) <= 0.0 or abs(eff_d) < 5e-4):
            return self._finish_report(
                CADActReport(
                    ok=False,
                    planner_used=planner,
                    extra=extra,
                    reason="at_pivot_arc_limit; reverse stroke direction or re-measure pivot_xyz",
                )
            )
        if planned / eff_d < 0.5 or drift > 0.5 * np.min(np.linalg.norm(start[:, 1] - start[:, 0], axis=1)):
            return self._finish_report(CADActReport(ok=False, planner_used=planner, extra=extra,
                                       reason="reduce span step or re-seat before driving"))
        if n_cyc == 1 and return_delta_m is None:
            report = self._grip_ramp(
                arm, s, cmd, goal, steps, min_clearance_m, capture_views,
                dry_run=dry_run, capture_history=capture_history,
            )
            report.planner_used = ("dry_" if dry_run else "") + planner
            report.extra.update(extra)
            if was_clipped and report.ok:
                report.advisory = "; ".join(filter(None, (
                    report.advisory,
                    "PIVOT_ARC_CLIPPED: requested span clamped to reachable pivot arc",
                )))
            if report.ok and not dry_run:
                end = self.runtime.latest_snapshot().arms[arm]
                actual = distal(end, end.raw_effector)
                measured = progress(actual)
                offsets = opposition_drift(start, actual, n, pivot_xyz)
                report.extra.update(offsets)
                if np.max(np.abs(list(offsets.values()))) > 500 * np.min(np.linalg.norm(start[:, 1] - start[:, 0], axis=1)):
                    report.settled = False
                    report.advisory = "; ".join(filter(None, (report.advisory,
                        "PAD_DRIFT: check the pivot and both contact points before the return stroke")))
                report.extra["measured_delta_mm"] = round(1000 * measured, 2)
                report.extra["remaining_mm"] = round(1000 * (eff_d - measured), 2)
            return report

        if return_delta_m is None:
            ret_d = -float(eff_d)
            goal_ret = cmd.copy()
        else:
            from ..core_hw.state import ArmState
            ret_d = float(return_delta_m)
            state_goal = ArmState(
                joints=state.joints.copy(),
                flange=state.flange.copy(),
                grasp=state.grasp.copy(),
                tip=state.tip.copy(),
                grip=self.robot.wire_to_open_frac(arm, goal),
                raw_effector=goal.copy(),
                finger_tips=dict(state.finger_tips),
            )
            goal_ret, _, _, start_ret, progress_ret = plan_opposition(
                self.robot, arm, state_goal, goal, finger, ret_d, plane_normal, pivot_xyz,
            )
            eff_ret_d = float(getattr(progress_ret, "effective_delta_m", ret_d))
            planned_ret = progress_ret(distal(state_goal, goal_ret))
            sweep_ret = [distal(state_goal, goal + t * (goal_ret - goal)) for t in np.linspace(0, 1, 9)]
            drift_ret = float(np.max(np.abs((np.asarray(sweep_ret) - start_ret) @ n)))
            if (abs(eff_ret_d) < 5e-4) or (eff_ret_d * ret_d <= 0.0) or planned_ret / eff_ret_d < 0.5 or drift_ret > 0.5 * np.min(np.linalg.norm(start_ret[:, 1] - start_ret[:, 0], axis=1)):
                return self._finish_report(
                    CADActReport(
                        ok=False,
                        planner_used=planner,
                        extra={
                            **extra,
                            "return_delta_mm": round(1000.0 * ret_d, 2),
                            "return_planned_delta_mm": round(1000.0 * planned_ret, 2),
                        },
                        reason="reduce return span step or re-seat before driving",
                    )
                )

        is_rt, ats = self._substep_retiming(s)
        if is_rt:
            ramp_ticks = 4 if int(steps) == DEFAULT_GRIP_TICKS else max(3, int(round(max(3, int(steps)) / max(1.0, ats))))
        else:
            ramp_ticks = max(4, int(steps))
        max_chain = _effective_max_ticks(s)
        est_total = n_cyc * 2 * (ramp_ticks + n_hold)
        if est_total > max_chain:
            scale = float(max_chain) / float(max(1, est_total))
            r_use = max(2, int(math.floor(ramp_ticks * scale)))
            h_use = max(1, int(math.floor(n_hold * scale)))
        else:
            r_use = ramp_ticks
            h_use = n_hold

        def _build_opp_rows(r_t: int, h_t: int) -> list[np.ndarray]:
            rows_out: list[np.ndarray] = []

            def _ramp_hold(p0: np.ndarray, p1: np.ndarray) -> None:
                for t in range(r_t):
                    u = _smooth_s(float(t + 1) / float(r_t))
                    rows_out.append((1.0 - u) * p0 + u * p1)
                for _ in range(h_t):
                    rows_out.append(p1.copy())

            _ramp_hold(cmd, goal)
            _ramp_hold(goal, goal_ret)
            for _ in range(1, n_cyc):
                _ramp_hold(goal_ret, goal)
                _ramp_hold(goal, goal_ret)
            return rows_out

        eff_traj = np.asarray(_build_opp_rows(r_use, h_use), dtype=np.float64)
        if eff_traj.shape[0] > max_chain:
            idx_s = np.round(np.linspace(0, eff_traj.shape[0] - 1, max_chain)).astype(int)
            eff_traj = eff_traj[idx_s]
        H = int(eff_traj.shape[0])

        other_arm = "right" if arm == "left" else "left"
        q_ls = self._stationary_q("left", s)
        q_rs = self._stationary_q("right", s)
        q_l = np.repeat(q_ls[None, :], H, axis=0)
        q_r = np.repeat(q_rs[None, :], H, axis=0)
        eff_other = np.repeat(self._latched_eff(other_arm, s)[None, :], H, axis=0)
        clr_ok, clr_gap = self._check_effector_inter_arm_clearance(
            arm, q_ls, q_rs, eff_traj, eff_other, s, min_clearance_m=min_clearance_m
        )
        if not clr_ok:
            return self._finish_report(
                CADActReport(
                    ok=False,
                    steps=0,
                    planner_used=planner,
                    reason=f"hand_inter_arm_collision ({clr_gap*1000:.1f}mm)",
                )
            )
        if dry_run:
            return self._finish_report(
                CADActReport(
                    ok=True,
                    planner_used=f"dry_{planner}",
                    extra={
                        **extra,
                        "planned_steps": H,
                        "cycles": n_cyc,
                        "return_delta_mm": round(1000.0 * ret_d, 2),
                    },
                )
            )

        hist_flag = True if (capture_history is None and n_cyc > 1) else capture_history
        snap_after = self._submit_chunk(
            left_arm_traj=q_l,
            right_arm_traj=q_r,
            left_eff_traj=eff_traj if arm == "left" else eff_other,
            right_eff_traj=eff_traj if arm == "right" else eff_other,
            planner_used=planner,
            capture_views=capture_views,
            capture_history=hist_flag,
            view_cams=("head", f"{arm}_wrist"),
        )
        g_after = float(snap_after.arms[arm].grip)
        grasped, h_trans, h_adv = self._eval_grip_state(arm, snap_after, goal_ret)
        end = snap_after.arms[arm]
        actual = distal(end, end.raw_effector)
        measured = progress(actual)
        offsets = opposition_drift(start, actual, n, pivot_xyz)
        report = CADActReport(
            ok=True,
            steps=H,
            dispatches=1,
            jaw_gap_m=round(self.robot.gap_for_open_frac(g_after), 4),
            grasped=grasped,
            settled=True,
            held_transition=h_trans,
            advisory="; ".join(filter(None, (
                h_adv,
                "PIVOT_ARC_CLIPPED: requested span clamped to reachable pivot arc" if was_clipped else "",
            ))),
            planner_used=planner,
            extra={
                **extra,
                **offsets,
                "cycles": n_cyc,
                "return_delta_mm": round(1000.0 * ret_d, 2),
                "measured_delta_mm": round(1000.0 * measured, 2),
            },
        )
        if np.max(np.abs(list(offsets.values()))) > 500 * np.min(np.linalg.norm(start[:, 1] - start[:, 0], axis=1)):
            report.settled = False
            report.advisory = "; ".join(filter(None, (report.advisory,
                "PAD_DRIFT: check the pivot and both contact points before the return stroke")))
        return self._finish_report(report)

    def hand_actuate(
        self,
        arm: str,
        pose_a: Any,
        pose_b: Any,
        *,
        cycles: int = 2,
        step_ticks: int = 14,
        hold_ticks: int = 8,
        min_clearance_m: float | None = None,
        capture_views: bool = True,
        capture_history: bool | None = True,
    ) -> CADActReport:
        """Articulate dexterous Wuji hand through rhythmic alternating poses (e.g., opposing-finger cyclic actuation) in ONE dispatch."""
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        snap = self.runtime.latest_snapshot()
        eff_cur = self._latched_eff(arm, snap)
        q_a = self._resolve_eff_target(arm, snap, hand=pose_a)
        q_b = self._resolve_eff_target(arm, snap, hand=pose_b)
        if q_a is None or q_b is None:
            raise ValueError("hand_actuate requires valid pose_a and pose_b")

        n_step = max(6, int(step_ticks))
        n_hold = max(2, int(hold_ticks))
        n_cyc = max(1, min(6, int(cycles)))

        def _ramp_hold(p0: np.ndarray, p1: np.ndarray, steps_n: int, hold_n: int) -> list[np.ndarray]:
            seg = [
                (1.0 - _smooth_s(float(t + 1) / float(steps_n))) * p0 + _smooth_s(float(t + 1) / float(steps_n)) * p1
                for t in range(steps_n)
            ]
            seg.extend(p1.copy() for _ in range(hold_n))
            return seg

        rows: list[np.ndarray] = _ramp_hold(eff_cur, q_a, n_step, n_hold)
        for c in range(n_cyc):
            if c > 0:
                rows.extend(_ramp_hold(q_b, q_a, n_step, n_hold))
            rows.extend(_ramp_hold(q_a, q_b, n_step, n_hold))

        eff_traj = np.asarray(rows, dtype=np.float64)
        max_chain = _effective_max_ticks(snap)
        if eff_traj.shape[0] > max_chain:
            idx_s = np.round(np.linspace(0, eff_traj.shape[0] - 1, max_chain)).astype(int)
            eff_traj = eff_traj[idx_s]
        H = int(eff_traj.shape[0])

        other_arm = "right" if arm == "left" else "left"
        q_ls = self._stationary_q("left", snap)
        q_rs = self._stationary_q("right", snap)
        q_l = np.repeat(q_ls[None, :], H, axis=0)
        q_r = np.repeat(q_rs[None, :], H, axis=0)
        eff_other = np.repeat(self._latched_eff(other_arm, snap)[None, :], H, axis=0)
        clr_ok, clr_gap = self._check_effector_inter_arm_clearance(
            arm, q_ls, q_rs, eff_traj, eff_other, snap, min_clearance_m=min_clearance_m
        )
        if not clr_ok:
            return self._finish_report(
                CADActReport(
                    ok=False,
                    steps=0,
                    planner_used=f"hand_actuate_{arm}",
                    reason=f"hand_inter_arm_collision ({clr_gap*1000:.1f}mm)",
                )
            )

        snap_after = self._submit_chunk(
            left_arm_traj=q_l,
            right_arm_traj=q_r,
            left_eff_traj=eff_traj if arm == "left" else eff_other,
            right_eff_traj=eff_traj if arm == "right" else eff_other,
            planner_used=f"hand_actuate_{arm}",
            capture_views=capture_views,
            capture_history=capture_history,
            view_cams=("head", f"{arm}_wrist"),
        )
        g_after = float(snap_after.arms[arm].grip)
        grasped, transition, advisory = self._eval_grip_state(arm, snap_after, q_b)
        return self._finish_report(
            CADActReport(
                ok=True,
                steps=H,
                dispatches=1,
                jaw_gap_m=round(self.robot.gap_for_open_frac(g_after), 4),
                settled=True,
                planner_used=f"hand_actuate_{arm}",
                grasped=grasped,
                held_transition=transition,
                advisory=advisory,
                extra={"cycles": n_cyc},
            )
        )

    def finger_tips_3d(
        self,
        arm: str,
        *,
        hand: Any = None,
        q_arm: Sequence[float] | np.ndarray | None = None,
    ) -> dict[str, list[float]]:
        """Return `base_link` 3D coordinates of Wuji palm and all 5 fingertips for current state or candidate `hand` pose."""
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        snap = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap)
        qa = np.asarray(q_arm, dtype=np.float64) if q_arm is not None else snap.arms[arm].joints
        q20 = (
            self._resolve_eff_target(arm, snap, hand=hand)
            if hand is not None
            else snap.arms[arm].raw_effector
        )
        return self.robot.finger_tips_xyz(arm, qa, q20)

    def align_opposing_tips(
        self,
        arm: str,
        thumb_xyz: Sequence[float] | np.ndarray,
        finger_xyz: Sequence[float] | np.ndarray,
        *,
        approach_axis: Sequence[float] | np.ndarray | None = None,
        finger: str = "index",
        insert_depth_m: float = 0.015,
        pre_offset_m: float = 0.045,
        dry_run: bool = False,
        gentle: bool = True,
        min_clearance_m: float | None = None,
        capture_views: bool = True,
        raise_on_fault: bool = False,
    ) -> CADActReport:
        """Pre-shape Wuji opposition aperture and advance `thumb_tip` + `finger_tip` simultaneously into two separate targets/loops in 1 dispatch."""
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if not self.robot.cfg_spec.is_dex_hand:
            return self._finish_report(
                CADActReport(ok=False, planner_used=f"align_opposing_tips_{arm}", reason="requires_dexterous_hand"),
                raise_on_fault=raise_on_fault,
            )
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        snap = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap)
        q_cur = self._latched_q(arm, snap)
        p_th = np.asarray(thumb_xyz, dtype=np.float64).reshape(3)
        p_fg = np.asarray(finger_xyz, dtype=np.float64).reshape(3)

        q_ins, q_hand20, ok_ins, err_ins = self.robot.solve_opposition_pose(
            arm,
            p_th,
            p_fg,
            q_cur,
            approach_axis=approach_axis,
            finger=finger,
            insert_depth_m=float(insert_depth_m),
        )
        if not ok_ins:
            return self._finish_report(
                CADActReport(
                    ok=False,
                    final_err_mm=round(err_ins * 1000.0, 2),
                    planner_used=f"align_opposing_tips_{arm}",
                    reason=f"opposition_ik_unreachable (tip_err={err_ins*1000.0:.1f}mm){self._waist_reach_hint(snap)}",
                ),
                raise_on_fault=raise_on_fault,
            )

        T_fl_ins = self.robot.fk(arm, q_ins)
        tips_ins = self.robot.finger_tips_fk(arm, q_ins, q_hand20)
        f_key = f"{str(finger).strip().lower().replace('_tip', '')}_tip"
        d_fwd_act = 0.5 * (tips_ins["thumb_tip"] + tips_ins[f_key]) - tips_ins["palm"]
        # Match the approach basis used by the solver. Unequal finger lengths
        # should not introduce a lateral drift during the insertion stroke.
        pair_axis = tips_ins[f_key] - tips_ins["thumb_tip"]
        pair_axis /= max(float(np.linalg.norm(pair_axis)), 1e-9)
        d_fwd_act -= float(np.dot(d_fwd_act, pair_axis)) * pair_axis
        d_fwd_act /= max(float(np.linalg.norm(d_fwd_act)), 1e-9)
        T_fl_pre = T_fl_ins.copy()
        T_fl_pre[:3, 3] = T_fl_ins[:3, 3] - (max(0.015, float(pre_offset_m)) + max(0.0, float(insert_depth_m))) * d_fwd_act

        if dry_run:
            return self._finish_report(
                CADActReport(
                    ok=True,
                    steps=0,
                    dispatches=0,
                    final_err_mm=round(err_ins * 1000.0, 2),
                    planner_used=f"dry_align_opposing_tips_{arm}",
                    extra={
                        "tip_err_mm": round(err_ins * 1000.0, 2),
                        "thumb_tip_xyz": [round(float(x), 4) for x in tips_ins["thumb_tip"]],
                        "finger_tip_xyz": [round(float(x), 4) for x in tips_ins[f_key]],
                    },
                )
            )

        rep = self.move_chain(
            arm,
            [
                {"T": T_fl_pre, "frame": "flange", "hand": q_hand20, "hold_ticks": 6},
                {"T": T_fl_ins, "frame": "flange", "hand": q_hand20, "linear": True, "hold_ticks": 8},
            ],
            gentle=gentle,
            min_clearance_m=min_clearance_m,
            capture_views=capture_views,
            raise_on_fault=raise_on_fault,
        )
        rep.planner_used = f"align_opposing_tips_{arm}"
        snap_end = self.runtime.latest_snapshot()
        tips_end = self.robot.finger_tips_xyz(arm, snap_end.arms[arm].joints, snap_end.arms[arm].raw_effector)
        rep.extra["planned_tip_err_mm"] = round(err_ins * 1000.0, 2)
        err_live = min(
            max(float(np.linalg.norm(tips_end[k] - p - float(insert_depth_m) * d_fwd_act))
                for k, p in zip(("thumb_tip", f_key), pair))
            for pair in ((p_th, p_fg), (p_fg, p_th))
        )
        rep.extra["tip_err_mm"] = round(err_live * 1000.0, 2)
        if err_live * 1000.0 > 10.0:
            tip_msg = f"HIGH_TIP_OPPOSITION_ERR({err_live * 1000.0:.1f}mm)"
            rep.advisory = f"{rep.advisory}; {tip_msg}" if rep.advisory else tip_msg
        rep.extra["thumb_tip_xyz"] = tips_end.get("thumb_tip")
        rep.extra["finger_tip_xyz"] = tips_end.get(f_key)
        return self._finish_report(rep, raise_on_fault=raise_on_fault)

    def set_torso(
        self,
        *,
        height_dz: float = 0.0,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        preset: str | None = None,
        hold_ee_world: bool | str = False,
        duration_s: float = 0.8,
        capture_views: bool = True,
    ) -> CADActReport:
        """Adjust WBC waist semantically (`height_dz`, `pitch_deg`, `yaw_deg`, or preset) in 1 dispatch."""
        if self.robot.cfg_spec.waist_dim <= 0:
            return self._finish_report(CADActReport(ok=False, reason="embodiment has no waist joints", planner_used="set_torso"))
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        snap = self.runtime.latest_snapshot()
        if snap.waist.size == 0 or not getattr(snap, "allow_waist", True):
            return self._finish_report(CADActReport(ok=False, reason="live runtime disallows waist actuation", planner_used="set_torso"))
        q_w = self.robot.solve_torso_waist(
            snap.waist,
            height_dz=height_dz,
            pitch_deg=pitch_deg,
            yaw_deg=yaw_deg,
            preset=preset,
        )
        return self.move_waist(q_w, hold_ee_world=hold_ee_world, duration_s=duration_s, capture_views=capture_views)

    def look_at(
        self,
        xyz: Sequence[float] | np.ndarray,
        *,
        duration_s: float = 0.45,
        capture_views: bool = True,
    ) -> CADActReport:
        """Point robot head camera smoothly toward 3D `xyz` in `base_link` in 1 dispatch."""
        if self.robot.cfg_spec.head_dim <= 0:
            return self._finish_report(CADActReport(ok=False, reason="embodiment has no head joints", planner_used="look_at"))
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        snap = self.runtime.latest_snapshot()
        if snap.head.size == 0 or not getattr(snap, "allow_head", True):
            return self._finish_report(CADActReport(ok=False, reason="live runtime disallows head actuation", planner_used="look_at"))
        q_h = self.robot.solve_head_look_at(xyz, snap=snap)
        return self.move_head(q_h, duration_s=duration_s, capture_views=capture_views)

    def _support(self) -> MobileSupport:
        if self._mobile_support is None:
            self._mobile_support = MobileSupport(self.robot)
        return self._mobile_support

    def _limit_approach(self, snap, delta, arms, waist, remaining=1, *, carrying=False, prior=None):
        """Check the wheel sweep, and also hands and torso during free approach."""
        support = self._support()
        witness = {}
        limit = support.wheel_limit(snap, delta, evidence=witness)
        if not carrying:
            approach = support.approach_limit(snap, delta, arms, waist)
            if approach is not None and (limit is None or approach[0] < limit[0]):
                limit = approach
                witness.clear()
        if prior is not None and (limit is None or prior[0] < limit[0]):
            limit = prior
            witness = {"earlier_observation": True}
        if limit is None:
            return delta, {}
        t, link, gap = limit
        command = np.asarray(delta) * t
        c, s = math.cos(command[2]), math.sin(command[2])
        # POSE_DELTA is re-anchored after each drive. Report the rest of the
        # original request expressed in the new nominal base frame.
        rest = np.asarray(delta) * (remaining - t)
        rest[:2] = [[c, s], [-s, c]] @ rest[:2]
        return command, {**witness, "link": link, "estimated_gap_mm": gap,
                         "commanded_delta": command.round(5).tolist(), "remaining_delta": rest.round(5).tolist()}

    @staticmethod
    def _approach_note(rep: CADActReport, info: dict) -> None:
        rep.extra["approach_limit"] = info
        rep.settled = False
        note = (f"APPROACH_LIMIT: stopped short for {info['link']} clearance; "
                "re-localize from depth, tuck or change heading before continuing")
        rep.advisory = '; '.join(filter(None, (note, rep.advisory)))

    def _observed_base_delta(self, before: Snapshot, after: Snapshot) -> np.ndarray | None:
        """Estimate base motion from static scene features; anchored chassis readings are not odometry."""
        import cv2

        if before.image("head") is after.image("head"):
            return None  # reused buffer; no independent observation
        features = []
        try:
            for s in (before, after):
                cam = self.robot.cameras_for(s).get("head")
                image, depth = s.image("head"), s.depth("head")
                if cam is None or depth is None or _is_blank_rgb(image):
                    return None
                if depth.shape != (cam.height, cam.width) or image.shape[:2] != depth.shape:
                    return None
                free = ~self.robot.render_robot_mask(cam, s)
                free &= (depth > 0.2) & (depth < 4.0)
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                keys, desc = cv2.SIFT_create(nfeatures=700).detectAndCompute(gray, free.astype(np.uint8))
                if desc is None or len(keys) < 12:
                    return None
                uv = np.asarray([k.pt for k in keys])
                pts = cam.unproject_pixels(uv[:, 0], uv[:, 1], depth)
                if len(pts) != len(keys):
                    return None
                features.append((pts, desc))
        except cv2.error:
            return None  # optional telemetry must not interrupt an executed motion
        finally:
            # The self-mask uses FK and may leave the robot at the old pose.
            self.robot.update_reference_joints(after)

        (p0, d0), (p1, d1) = features
        # A static feature transforms from the final frame to the initial one
        # by exactly the displacement of the base. Reject height changes and
        # require distributed support to avoid fitting a moving object.
        pairs = [(a.queryIdx, a.trainIdx) for a, b in cv2.BFMatcher().knnMatch(d1, d0, k=2)
                 if a.distance < 0.70 * b.distance and abs(p1[a.queryIdx, 2] - p0[a.trainIdx, 2]) < 0.025]
        if len(pairs) < 12:
            return None
        i, j = np.asarray(pairs).T
        src, dst = p1[i, :2], p0[j, :2]
        mat, mask = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=0.018)
        if mat is None or np.count_nonzero(mask) < max(12, 0.6 * len(pairs)):
            return None
        good = mask.ravel().astype(bool)
        src, dst = src[good], dst[good]
        if np.linalg.norm(np.std(src, axis=0)) < 0.15 or abs(np.linalg.norm(mat[0, :2]) - 1) > 0.035:
            return None
        # Fit only rigid planar motion, never scale, after removing outliers.
        cov = (src - src.mean(axis=0)).T @ (dst - dst.mean(axis=0))
        yaw = math.atan2(cov[0, 1] - cov[1, 0], np.trace(cov))
        c, s = math.cos(yaw), math.sin(yaw)
        delta = dst - src @ np.array([[c, s], [-s, c]])
        return np.r_[np.median(delta, axis=0), yaw]

    def _body_feedback(
        self,
        before: Snapshot,
        after: Snapshot,
        report: CADActReport,
        *,
        drive: Sequence[float] | None = None,
        targets: dict[str, np.ndarray | None] | None = None,
    ) -> CADActReport:
        """Check both hands after a coordinated action, including intermediate carry chunks."""
        notes = [report.advisory] if report.advisory else []
        for arm in ARMS:
            was_holding = self._expected_holding.get(arm, False)
            target = targets.get(arm) if targets else None
            if not was_holding and target is None:
                continue
            grasped, transition, note = self._eval_grip_state(arm, after, target)
            report.grasped |= grasped
            if note:
                notes.append(f"{arm}: {note}")
            if report.held_transition == "none" or transition == "hold_lost":
                report.held_transition = transition
            if was_holding and transition in ("hold_lost", "close_lag_or_miss"):
                report.ok, report.reason = False, f"{arm}_{transition}"

        if drive is not None:
            support = self._support()
            old_floor = support.floor(before)
            floor = support.floor(after)
            if floor is not None:
                up = floor[0]
                tilt = math.degrees(math.acos(np.clip(up[2], -1.0, 1.0)))
                report.extra["base_tilt_deg"] = round(tilt, 2)
                if tilt > 8.0:
                    report.extra["floor_normal_in_base"] = up.round(3).tolist()
                    report.settled = False
                    notes.append("BASE_TRACKING_ERROR: base tilted relative to floor; recheck support, "
                                 "retract the load gently before turning; avoid large torso corrections")
            # Planar odometry assumes a level chassis at both endpoints.
            planar = report.settled and (old_floor is None or old_floor[0][2] >= math.cos(math.radians(8)))
            observed = self._observed_base_delta(before, after) if planar else None
            if observed is not None:
                report.extra["visual_base_delta"] = np.round(observed, 4).tolist()
                err = np.asarray(drive) - observed
                if np.linalg.norm(err[:2]) > 0.05 or abs(math.remainder(err[2], 2 * math.pi)) > 0.08:
                    report.settled = False
                    notes.append("BASE_TRACKING_ERROR: re-localize from live depth before continuing")
        report.advisory = "; ".join(notes)
        return report

    def _both_jaws_loaded(self, snap: Snapshot, targets: dict[str, np.ndarray | None]) -> bool:
        """Require measured closing resistance on both sides, not just a close command."""
        for arm in ARMS:
            load = self._loaded_jaw.get(arm)
            if not self._expected_holding.get(arm) or load is None:
                return False
            cmd = targets[arm]
            opening = load[0] if cmd is None else self.robot.wire_to_open_frac(arm, cmd)
            if float(snap.arms[arm].grip) <= max(load[0], opening) + 0.03:
                return False
        return True

    def _carry_waist(
        self, snap: Snapshot, requested: np.ndarray,
    ) -> tuple[np.ndarray | None, dict[str, float]]:
        """Keep the grasp pair's original tilt while allowing lift and yaw in the base frame."""
        from scipy.optimize import least_squares

        start = np.asarray(snap.waist, dtype=float)
        # With stationary arm joints both wrists undergo the same rigid torso
        # transform. Solve for the waist alone to preserve the grasp spacing.
        q = snap.arms["left"].joints
        inv_start = np.linalg.inv(self.robot.fk("left", q, q_waist=start))
        center = 0.5 * (snap.arms["left"].xyz + snap.arms["right"].xyz)

        def motion(w: np.ndarray) -> np.ndarray:
            return self.robot.fk("left", q, q_waist=w) @ inv_start

        def peak_tilt(w: np.ndarray) -> float:
            # The executed waist ramp is monotone along this joint segment.
            min_cos = min(motion(start + u * (w - start))[2, 2] for u in np.linspace(0, 1, 33))
            return math.degrees(math.acos(np.clip(min_cos, -1.0, 1.0)))

        initial = peak_tilt(requested)
        if initial <= 3.0:
            return requested, {}
        goal = motion(requested)
        # Closest pure yaw to the requested relative rotation. Preserve its
        # vertical intent where reachable; discourage large horizontal sweeps.
        yaw = math.atan2(goal[1, 0] - goal[0, 1], goal[0, 0] + goal[1, 1])
        level = Rotation.from_rotvec([0, 0, yaw]).as_matrix()
        xy = (level @ center)[:2]
        z = goal[2, :3] @ center + goal[2, 3]

        def cost(w: np.ndarray) -> np.ndarray:
            delta = motion(w)
            orient = Rotation.from_matrix(delta[:3, :3] @ level.T).as_rotvec()
            p = delta[:3, :3] @ center + delta[:3, 3]
            return np.r_[10 * orient, p[2] - z, 0.4 * (p[:2] - xy), 0.08 * (w - requested)]

        lo_wb, hi_wb = self.robot.waist_bounds
        x0_wb = np.clip(np.asarray(requested, dtype=np.float64), lo_wb, hi_wb)
        solved = least_squares(cost, x0_wb, bounds=(lo_wb, hi_wb), max_nfev=40).x
        peak = peak_tilt(solved)
        info = {"requested_load_tilt_deg": round(initial, 2), "planned_load_tilt_deg": round(peak, 2)}
        error = Rotation.from_matrix(motion(solved)[:3, :3] @ level.T).magnitude()
        if peak > 3.0 or error > math.radians(3.0):
            return None, info
        return solved, info

    def _palm_candidate(self, before: Snapshot, after: Snapshot, left_q: np.ndarray, right_q: np.ndarray):
        """A vertical squeeze can load flat palms without noticeably flexing digits.

        Geometry alone never authorizes carrying: require a subsequent
        observation of the object moving with *both* hands during this lift.
        """
        prior, actual, desired = [], [], []
        for a, q in (("left", left_q), ("right", right_q)):
            p = before.arms[a].flange[:3, 3]
            wrist = after.arms[a].flange[:3, 3]
            goal = self.robot.fk(a, q, q_waist=after.waist)[:3, 3]
            rise = wrist[2] - p[2]
            if (rise < .015 or np.linalg.norm((wrist - p)[:2]) > .3 * rise
                    or np.linalg.norm(wrist - goal) > .025):
                return None
            prior.append(p)
            actual.append(wrist)
            desired.append(goal)
        axis = actual[0] - actual[1]
        span = np.linalg.norm(axis)
        if span < 1e-6 or abs(axis[2]) > .15 * span:
            return None
        axis /= span
        blocked = float(span - (desired[0] - desired[1]) @ axis)
        closure = float((prior[0] - prior[1] - desired[0] + desired[1]) @ axis)
        if not (.003 < blocked < .12 * span and .5 * closure <= blocked <= 1.5 * closure):
            return None
        for i, (a, inward) in enumerate((("left", -axis), ("right", axis))):
            if (desired[i] - prior[i]) @ inward <= 0:
                return None
            hand = after.arms[a]
            # Estimate the palm's inward direction by flexing the four bases
            # in FK only. Both palms must face each other, not the ground.
            curl = hand.raw_effector.copy()
            curl[4::4] += .1
            def pads(shape):
                return self.robot.finger_array(a, hand.joints, shape, q_waist=after.waist)[1:, -1]
            motion = pads(curl) - pads(hand.raw_effector)
            if np.count_nonzero(motion @ inward > .8 * np.linalg.norm(motion, axis=1)) < 3:
                return None
        return _PalmLoad(after.seq, min(.003, .25 * blocked), dict.fromkeys(ARMS, 0.), float(span))

    def _bilateral_palm_compression(
        self, snap: Snapshot, q_left_cmd: np.ndarray, q_right_cmd: np.ndarray,
    ) -> dict[str, tuple[np.ndarray, float]] | None:
        """Detect symmetric inward bilateral palm squeeze so preload is preserved without CONTACT_STALL."""
        if not self.robot.cfg_spec.is_dex_hand:
            return None
        q_act = {a: self.robot.clamp_q(a, snap.arms[a].joints) for a in ARMS}
        q_cmd = {"left": np.asarray(q_left_cmd, dtype=np.float64), "right": np.asarray(q_right_cmd, dtype=np.float64)}
        p_act = {a: self.robot.fk(a, q_act[a], q_waist=snap.waist)[:3, 3] for a in ARMS}
        p_cmd = {a: self.robot.fk(a, q_cmd[a], q_waist=snap.waist)[:3, 3] for a in ARMS}
        axis = p_act["left"] - p_act["right"]
        span = float(math.hypot(float(axis[0]), float(axis[1])))
        if span < 0.12 or abs(float(axis[2])) > 0.30 * span:
            return None
        u_axis = np.array([float(axis[0]) / span, float(axis[1]) / span, 0.0], dtype=np.float64)
        out: dict[str, tuple[np.ndarray, float]] = {}
        for a, inward in (("left", -u_axis), ("right", u_axis)):
            err = p_cmd[a] - p_act[a]
            norm = float(np.linalg.norm(err))
            inward_comp = float(err @ inward)
            if abs(float(err[2])) > 0.018 or inward_comp < 0.010 or norm > 0.045 or inward_comp < 0.55 * norm:
                return None
            scale = min(1.0, 0.025 / max(1e-6, norm))
            q_clamped = q_act[a] + scale * (q_cmd[a] - q_act[a])
            out[a] = (q_clamped, inward_comp)
        if min(out["left"][1], out["right"][1]) < 0.35 * max(out["left"][1], out["right"][1]):
            return None
        return out

    def _lift_squeeze(
        self, before: Snapshot, after: Snapshot, left_q: np.ndarray, right_q: np.ndarray,
        *, continuing: bool = False,
    ) -> _PalmLoad | None:
        """Estimate bilateral preload on lift, or remeasure it after a supported turn."""
        axis = after.arms["left"].flange[:3, 3] - after.arms["right"].flange[:3, 3]
        span = float(np.linalg.norm(axis[:2]))
        if span < 1e-6 or abs(axis[2]) > 0.25 * span:
            return None
        axis[2] = 0.0
        axis /= span
        inset = min(0.005, 0.04 * span)
        toe = {}
        for arm, commanded, inward in (("left", left_q, -axis), ("right", right_q, axis)):
            state = after.arms[arm]
            p = state.flange[:3, 3]
            if not continuing and p[2] - before.arms[arm].flange[2, 3] < 0.01:
                return None
            # Side support can use nearly straight fingers. Require resistance
            # on multiple fingers and the pads to be inside the wrist span.
            hand = self._latched_eff_cmd[arm]
            if hand.size != 20 or state.raw_effector.size != 20:
                return None
            flex = np.abs(hand - state.raw_effector).reshape(5, 4)[1:, [0, 2, 3]].max(axis=1)
            if np.count_nonzero(flex > 0.01) < 2:
                return None
            offsets = [xyz - p for k, xyz in state.finger_tips.items() if k.endswith("_tip") and k != "thumb_tip"]
            if not offsets or np.median(np.asarray(offsets) @ inward) <= 0:
                return None
            target = self.robot.fk(arm, commanded, q_waist=after.waist)
            err = target[:3, 3] - p
            pressure = float(err @ inward)
            if np.linalg.norm(err) > 0.040:
                return None
            if pressure < max(0.002, 0.35 * np.linalg.norm(err)):
                # Common wrist drift can disguise a loaded open palm. Measure
                # pad flexion at the *same* wrist pose, independent of arm lag.
                # Require two resisted fingers on that side and a corresponding
                # shortfall in the commanded reach of those same pads.
                pads = self.robot.finger_array
                actual = pads(arm, state.joints, state.raw_effector, q_waist=after.waist)[1:, -1]
                unblocked = pads(arm, state.joints, hand, q_waist=after.waist)[1:, -1]
                target_pads = pads(arm, commanded, hand, q_waist=after.waist)[1:, -1]
                outward = np.minimum((unblocked - actual) @ inward, (target_pads - actual) @ inward)
                supported = outward[flex > 0.035]
                if supported.size < 2 or np.sort(supported)[-2] < 0.008:
                    return None
                # Retain only a fraction of the measured compliance. Do not
                # repeat a vertical stall or amplify it at each subsequent turn.
                inset = min(inset, 0.003, 0.12 * float(np.sort(supported)[-2]))
                toe[arm] = 0.0
                continue
            if np.count_nonzero(flex > 0.035) < 2:
                # An extended hand can transmit most of the load through the
                # wrist. Require the same fingers to show inward pad error,
                # comparing both configurations at the measured torso pose.
                desired = self.robot.finger_array(arm, commanded, hand, q_waist=after.waist)[1:, -1]
                actual = self.robot.finger_array(arm, state.joints, state.raw_effector, q_waist=after.waist)[1:, -1]
                blocked = (desired - actual) @ inward
                if np.count_nonzero((flex > 0.01) & (blocked > max(0.003, 0.5 * pressure))) < 2:
                    return None
            inset = min(inset, 0.9 * pressure)
            # The old wrist yaw can supply additional inward pad deflection.
            # Preserve only yaw that acts inward, at most half the observed
            # angle and at most 3 mm of additional travel at the longest pad.
            yaw = float(Rotation.from_matrix(target[:3, :3] @ state.flange[:3, :3].T).as_rotvec()[2])
            lever = np.cross([0., 0., 1.], offsets) @ inward
            cap = min(0.015, 0.003 / max(1e-6, np.linalg.norm(offsets, axis=1).max()))
            toe[arm] = float(np.clip(0.5 * yaw, -cap, cap)) if np.min(lever * yaw) > 0 else 0.0
        return _PalmLoad(after.seq, inset, toe, float(np.linalg.norm(after.arms["left"].flange[:3, 3] - after.arms["right"].flange[:3, 3])))

    def _seq_unchanged_since(self, ref_seq: int, snap: Snapshot) -> bool:
        """True if snap is at ref_seq, or only stationary timeout hold(s) advanced seq without motion."""
        cur_seq = int(getattr(snap, "seq", -1))
        if cur_seq == int(ref_seq):
            return True
        if cur_seq < int(ref_seq) or self._last_submit_seq != int(ref_seq):
            return False
        for a in ARMS:
            p0 = self._last_submit_flange.get(a)
            e0 = self._last_submit_eff.get(a)
            if p0 is None or e0 is None:
                return False
            if float(np.linalg.norm(snap.arms[a].flange[:3, 3] - p0)) > 0.008:
                return False
            if e0.shape != snap.arms[a].raw_effector.shape or (
                e0.size and float(np.max(np.abs(snap.arms[a].raw_effector - e0))) > 0.04
            ):
                return False
        return True

    def _squeeze_turn(
        self, snap: Snapshot, waist: np.ndarray, q_goals: dict[str, np.ndarray],
        targets: dict[str, np.ndarray | None], explicit: bool,
    ) -> tuple[dict[str, np.ndarray], float] | None:
        """Retain existing bilateral compression through a rigid torso lift or turn."""
        load = self._paired_lift or self._stationary_squeeze
        if load is None or not self._seq_unchanged_since(load.seq, snap):
            return None
        inset, toe = load.inset, load.toe
        nominal = {a: self.robot.fk(a, snap.arms[a].joints, q_waist=waist) for a in ARMS}
        delta = nominal["left"][:3, :3] @ snap.arms["left"].flange[:3, :3].T
        vertical = [nominal[a][2, 3] - snap.arms[a].flange[2, 3] for a in ARMS]
        translation = min(vertical) > 0.01 or max(vertical) < -0.01
        yaw = math.atan2(delta[1, 0], delta[0, 0])
        if delta[2, 2] < math.cos(math.radians(6)) or (abs(yaw) < 0.08 and not translation):
            return None
        axis = nominal["left"][:3, 3] - nominal["right"][:3, 3]
        # Preload is relative to the original supported span. Rigid waist
        # motion does not change it. Reapply only the amount lost to flex,
        # never a fresh inward displacement on every segment of a turn.
        remaining = float(np.linalg.norm(axis)) - (load.initial_span - 2 * inset)
        adjust = min(inset, max(0.0, 0.5 * remaining))
        axis[2] = 0.0
        axis /= max(float(np.linalg.norm(axis)), 1e-9)
        solved = {}
        for a, inward in (("left", -axis), ("right", axis)):
            if targets[a] is not None and not np.allclose(targets[a], self._latched_eff_cmd[a], atol=1e-5):
                return None  # release or reshape
            initial = nominal[a]
            goal = self.robot.fk(a, q_goals[a], q_waist=waist) if explicit else initial.copy()
            shift = goal[:3, 3] - initial[:3, 3]
            if (np.linalg.norm(shift) > 0.002 or abs(shift @ inward) > min(0.002, 0.5 * inset)
                    or np.linalg.norm(goal[:3, :3] - initial[:3, :3]) > 0.02):
                return None  # intentional arm motion
            goal[:3, 3] += inward * (adjust - max(0.0, shift @ inward))
            goal[:3, :3] = Rotation.from_rotvec([0., 0., toe[a]]).as_matrix() @ goal[:3, :3]
            measured = snap.arms[a].joints
            q, ok, _, _ = self.robot.solve_ik(a, goal, measured, q_waist=waist, pos_tol_m=0.0008, rot_tol_rad=0.008)
            if not ok or np.max(np.abs(q - measured)) > 0.10:
                return None
            solved[a] = q
        return solved, inset

    def move_waist_chain(self, arm, waypoints, *, tolerance_m, frame='grasp', gentle=False,
                         dry_run=False, capture_views=True, capture_history=True):
        """Follow (q_waist, XYZ or pose) knots with a steady single-hand grasp.

        No base travel, regrip, release or change of contact. XYZ keeps the
        preceding orientation. tolerance_m bounds planned point deviation from
        each line segment, not observed contact. Verify the load before and after.
        """
        from .waist_path import plan_path
        if arm not in ARMS:
            raise ValueError('expected left or right arm')
        other = 'right' if arm == 'left' else 'left'
        snap = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap)
        label = 'move_waist_chain_' + arm

        def reject(reason, **details):
            return self._finish_report(CADActReport(ok=False, settled=False, reason=reason,
                                                    planner_used=label, extra=details))

        if self._substep_retiming(snap)[0] or self.robot.cfg_spec.is_dex_hand:
            return reject('requires_joint_waypoints_and_parallel_jaws')
        if not self._expected_holding.get(arm) or self._expected_holding.get(other):
            return reject('requires_stable_single_grasp')
        if self._last_execution and (not self._last_execution.ok or not self._last_execution.settled):
            return reject('check_grasp_and_pose_before_chaining')
        offset = self._frame_offset(frame, arm, snap=snap)
        try:
            path = plan_path(self.robot, snap, arm, waypoints, offset, tolerance_m,
                             _effective_max_ticks(snap), 60 if snap.runtime == 'newton' else CTRL_HZ,
                             lambda angle: _waist_ramp_ticks(angle, True, gentle))
        finally:
            self.robot.update_reference_joints(snap)
        if 'reason' in path:
            return reject(**path)
        n = len(path['arm'])
        qs = {arm: path['arm'], other: np.repeat(self._stationary_q(other, snap)[None, :], n, axis=0)}
        eff = {a: np.repeat(self._latched_eff(a, snap)[None, :], n, axis=0) for a in ARMS}
        ok, gap = self._check_segment_inter_arm_clearance(
            qs['left'], qs['right'], snap.arms['left'].grip, snap.arms['right'].grip,
            snap=snap, n_samples=n, eff_l_traj=eff['left'], eff_r_traj=eff['right'])
        if not ok:
            return reject('inter_arm_clearance', gap_mm=round(1000*gap, 2))
        field = self.perceive.workspace_field
        if field.has_live_surface(snap):
            # Only the working fingertips are in intentional contact. Check
            # the free hand and both forearms throughout the torso sweep.
            spheres = []
            for i, waist in enumerate(path['waist']):
                for side in ARMS:
                    links = self.robot.arm_chain_spheres(side, qs[side][i], q_waist=waist)
                    spheres.extend(links[-6:-2] if side == arm else links[-6:])
            if field.surface_crossing(spheres) is not None:
                return reject('SCENE_TRANSIT_BLOCKED: inspect both arms during waist motion')
        stats = path['metrics']
        stats.update(self._arm_schedule(arm, snap.arms[arm].joints, path['arm'], snap))
        stats['inter_arm_gap_m'] = round(float(gap), 5)
        if dry_run:
            return self._finish_report(CADActReport(planner_used='dry_' + label, extra=stats))
        after = self._submit_chunk(left_arm_traj=qs['left'], right_arm_traj=qs['right'],
                                   left_eff_traj=eff['left'], right_eff_traj=eff['right'], waist_traj=path['waist'],
                                   planner_used=label, capture_views=capture_views, capture_history=capture_history)
        field.reset()
        errors = self._measured_errors(after, {arm: (frame, path['target'])}, **stats)
        report = CADActReport(steps=n, dispatches=1, planner_used=label, **errors)
        if report.final_err_mm > 1000 * tolerance_m:
            report.settled = False
        return self._finish_report(self._body_feedback(snap, after, report))

    def move_whole_body(
        self,
        *,
        dx_m: float = 0.0,
        dy_m: float = 0.0,
        dyaw_rad: float = 0.0,
        waist_preset: str | None = None,
        height_dz: float = 0.0,
        waist_pitch_deg: float = 0.0,
        waist_yaw_deg: float = 0.0,
        q_waist: Sequence[float] | np.ndarray | None = None,
        keep_load_level: bool = True,
        maintain_squeeze: bool = False,
        look_at_xyz: Sequence[float] | np.ndarray | None = None,
        q_head: Sequence[float] | np.ndarray | None = None,
        left: Any = None,
        right: Any = None,
        left_grip: Any = None,
        right_grip: Any = None,
        left_hand: Any = None,
        right_hand: Any = None,
        yaw_rad: float | None = None,
        pitch_rad: float | None = None,
        approach: str = "auto",
        frame: str = "grasp",
        steps: int | None = None,
        duration_s: float | None = None,
        gentle: bool = False,
        min_clearance_m: float | None = None,
        capture_views: bool = True,
        capture_history: bool | None = None,
        raise_on_fault: bool = False,
    ) -> CADActReport:
        """Drive relative to start; arm and gaze targets use the final base frame.

        One dispatch except for pre-lifts and long carries. Chassis readings
        are zero-anchored; visual_base_delta, when available, estimates travel.
        On an unloaded two-arm approach, APPROACH_LIMIT can shorten the drive
        for torso clearance. Re-localize before closing the jaws.
        When driving with both jaws loaded and no arm targets, preserve the
        starting tilt. Set keep_load_level=False to intentionally tip the load.
        Immediately after a visually confirmed two-hand side lift, use
        maintain_squeeze=True with unchanged hands and no arm targets to keep
        bounded inward pressure during a rigid waist turn or lift.
        """
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        snap = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap)

        has_wheels_req = (abs(float(dx_m)) > 1e-6) or (abs(float(dy_m)) > 1e-6) or (abs(float(dyaw_rad)) > 1e-6)
        if has_wheels_req and (self.robot.cfg_spec.chassis_dim <= 0 or snap.chassis.size == 0 or not getattr(snap, "allow_chassis", True)):
            return self._finish_report(
                CADActReport(ok=False, reason="fixed_base_embodiment_no_chassis_wheels", planner_used="move_whole_body"),
                raise_on_fault=raise_on_fault,
            )

        has_waist_req = (
            q_waist is not None
            or waist_preset is not None
            or abs(float(height_dz)) > 1e-6
            or abs(float(waist_pitch_deg)) > 1e-6
            or abs(float(waist_yaw_deg)) > 1e-6
        )
        if has_waist_req and (self.robot.cfg_spec.waist_dim <= 0 or snap.waist.size == 0 or not getattr(snap, "allow_waist", True)):
            return self._finish_report(
                CADActReport(ok=False, reason="embodiment has no waist joints", planner_used="move_whole_body"),
                raise_on_fault=raise_on_fault,
            )

        has_head_req = (q_head is not None) or (look_at_xyz is not None)
        if has_head_req and (self.robot.cfg_spec.head_dim <= 0 or snap.head.size == 0 or not getattr(snap, "allow_head", True)):
            return self._finish_report(
                CADActReport(ok=False, reason="embodiment has no head joints", planner_used="move_whole_body"),
                raise_on_fault=raise_on_fault,
            )

        # Solve waist/head target first and project into _q_ref before solving arm IK so arms compensate torso motion
        q_w0 = np.asarray(snap.waist, dtype=np.float64)
        q_w1: np.ndarray | None = None
        eff_tgts = {
            "left": self._resolve_eff_target("left", snap, grip=left_grip, hand=left_hand),
            "right": self._resolve_eff_target("right", snap, grip=right_grip, hand=right_hand),
        }
        level_info: dict[str, float] = {}
        loaded_drive = (keep_load_level and has_wheels_req and left is None and right is None
                        and self._both_jaws_loaded(snap, eff_tgts))
        if loaded_drive:
            risk, margin = self._support().carry_risk(snap)
            if risk:
                gentle = True
        else:
            risk, margin = False, {}
        # A yaw joint on a pitched torso also rolls the load. Correct the
        # trajectory only for an explicit, confirmed rigid carry, never for
        # release, reshaping, or a request to move a wrist independently.
        active_sq = self._paired_lift or self._stationary_squeeze
        preserve_pair = (maintain_squeeze and has_waist_req and not has_wheels_req
                         and active_sq is not None and self._seq_unchanged_since(active_sq.seq, snap)
                         and left_grip is None and right_grip is None
                         and all(target is None or np.allclose(target, self._latched_eff_cmd[a], atol=1e-5)
                                 for a, target in eff_tgts.items()))
        rigid_turn = preserve_pair and left is None and right is None
        if has_waist_req:
            lo_w, hi_w = self.robot.waist_bounds
            if q_waist is not None:
                q_w1 = np.clip(np.asarray(q_waist, dtype=np.float64).reshape(self.robot.cfg_spec.waist_dim), lo_w, hi_w)
            else:
                q_w1 = self.robot.solve_torso_waist(
                    q_w0,
                    height_dz=height_dz,
                    pitch_deg=waist_pitch_deg,
                    yaw_deg=waist_yaw_deg,
                    preset=waist_preset,
                )
            if loaded_drive or (rigid_turn and keep_load_level):
                q_w1, level_info = self._carry_waist(snap, q_w1)
                if q_w1 is None:
                    return self._finish_report(
                        CADActReport(
                            ok=False, planner_used="move_whole_body", extra=level_info,
                            reason="load_tilt_unsafe: drive without changing waist or request a smaller lift/turn",
                        ),
                        raise_on_fault=raise_on_fault,
                    )
            self.robot._set_joint_vector(self.robot._q_ref, self.robot.waist_joint_names, q_w1)

        q_h0 = np.asarray(snap.head, dtype=np.float64)
        q_h1: np.ndarray | None = None
        if has_head_req:
            lo_h, hi_h = self.robot.head_bounds
            if q_head is not None:
                q_h1 = np.clip(np.asarray(q_head, dtype=np.float64).reshape(self.robot.cfg_spec.head_dim), lo_h, hi_h)
            else:
                q_h1 = self.robot.solve_head_look_at(look_at_xyz, snap=None)

        q_cur_map = {
            arm: (self._latched_q(arm, snap) if tgt is not None else self._stationary_q(arm, snap))
            for arm, tgt in (("left", left), ("right", right))
        }
        eff_cur_map = {arm: self._latched_eff(arm, snap) for arm in ARMS}

        arm_tgts = {"left": left, "right": right}
        pose_goals = {}
        q_goals: dict[str, np.ndarray] = {}
        T_fl_goals: dict[str, np.ndarray] = {}
        for arm in ARMS:
            raw_t = arm_tgts[arm]
            if raw_t is None:
                q_goals[arm] = q_cur_map[arm].copy()
                T_fl_goals[arm] = self.robot.fk(arm, q_goals[arm])
                continue
            ref, T_fl_g, q_g, ik_ok, pe, re = self._resolve_target_pose(
                arm,
                raw_t,
                q_cur_map[arm],
                yaw_rad=yaw_rad,
                pitch_rad=pitch_rad,
                approach=approach,
                frame=frame,
                snap=snap,
                hand_q=eff_tgts[arm],
            )
            if (not ik_ok) or (pe * 1000.0 > 24.0):
                self.robot.update_reference_joints(snap)
                return self._finish_report(
                    CADActReport(
                        ok=False,
                        final_err_mm=round(pe * 1000.0, 2),
                        rot_err_deg=round(math.degrees(re), 2),
                        planner_used="move_whole_body",
                        reason=f"{arm}_ik_unreachable ({pe*1000:.1f}mm){self._waist_reach_hint(snap)}",
                    ),
                    raise_on_fault=raise_on_fault,
                )
            target_frame = str(raw_t.get("frame", frame)) if isinstance(raw_t, dict) else frame
            pose_goals[arm] = (target_frame, ref)
            q_goals[arm] = q_g
            T_fl_goals[arm] = T_fl_g

        previous_support = active_sq
        squeeze = None
        if preserve_pair and q_w1 is not None and (left is None) == (right is None):
            squeeze = self._squeeze_turn(snap, q_w1, q_goals, eff_tgts, left is not None)
            if squeeze is not None:
                q_goals, inset = squeeze
                # Restore the bounded preload at the start, never ramp from a
                # relaxed wrist over the entire turn. No vertical stall replay.
                for arm in ARMS:
                    q_cur_map[arm] = q_goals[arm].copy()
                    T_fl_goals[arm] = self.robot.fk(arm, q_goals[arm], q_waist=q_w1)
            elif rigid_turn:
                self.robot.update_reference_joints(snap)
                return self._finish_report(CADActReport(
                    ok=False, planner_used="move_whole_body", extra=level_info,
                    reason="squeeze_turn_unavailable: adjust the turn angle or plan a supported set-down",
                ), raise_on_fault=raise_on_fault)

        # Auto lift-before-drive guard & bimanual carry chunking so low arms clear furniture before base travel
        holding_left = bool(self._expected_holding.get("left"))
        holding_right = bool(self._expected_holding.get("right"))
        holding_any = holding_left or holding_right
        holding_both = holding_left and holding_right
        trans_req_wb = math.hypot(float(dx_m), float(dy_m))
        rot_req_wb = abs(float(dyaw_rad))

        long_drive = has_wheels_req and (abs(float(dx_m)) > 0.25 or abs(float(dy_m)) > 0.15)
        approach_info = {}

        def _finish_drive(rep: CADActReport) -> CADActReport:
            if approach_info:
                self._approach_note(rep, approach_info)
            rep.extra.update(margin)
            if risk:
                note = "LOAD_LEVERAGE: gentle drive; bring load closer before the next turn"
                rep.advisory = f"{rep.advisory}; {note}" if rep.advisory else note
            if level_info:
                rep.extra.update(level_info)
                note = "LOAD_LEVEL: adjusted torso to preserve grasp orientation; check actual height before placement"
                rep.advisory = f"{rep.advisory}; {note}" if rep.advisory else note
            return self._finish_report(rep, raise_on_fault=raise_on_fault)

        arm_waist_kwargs = dict(
            dx_m=0.0,
            dy_m=0.0,
            dyaw_rad=0.0,
            waist_preset=waist_preset,
            height_dz=height_dz,
            waist_pitch_deg=waist_pitch_deg,
            waist_yaw_deg=waist_yaw_deg,
            q_waist=q_w1,
            look_at_xyz=look_at_xyz,
            q_head=q_head,
            left=left,
            right=right,
            left_grip=left_grip,
            right_grip=right_grip,
            left_hand=left_hand,
            right_hand=right_hand,
            yaw_rad=yaw_rad,
            pitch_rad=pitch_rad,
            approach=approach,
            frame=frame,
            gentle=gentle,
            min_clearance_m=min_clearance_m,
            capture_views=False,
            capture_history=False,
            raise_on_fault=raise_on_fault,
        )

        if (
            has_wheels_req
            and (trans_req_wb > 0.08 or rot_req_wb > 0.12)
            and (left is not None or right is not None or q_w1 is not None)
        ):
            low_thresh = max(0.70, float(self.robot.table_z) + 0.05)
            qw_start = q_w0 if q_w0.size else None
            qw_end = q_w1 if q_w1 is not None else q_w0
            qw_end_arg = qw_end if qw_end.size else None
            needs_pre_lift = False
            for arm_k in ARMS:
                p_c = self.robot.fk(arm_k, q_cur_map[arm_k], offset_local=self.robot.grasp_offset_xyz, q_waist=qw_start)[:3, 3]
                p_g = self.robot.fk(arm_k, q_goals[arm_k], offset_local=self.robot.grasp_offset_xyz, q_waist=qw_end_arg)[:3, 3]
                if float(p_c[2]) < low_thresh and float(p_c[0]) > 0.42 and (
                    float(p_g[2] - p_c[2]) >= 0.05 or float(p_c[0] - p_g[0]) >= 0.12
                ):
                    needs_pre_lift = True
                    break
            if needs_pre_lift:
                self.robot.update_reference_joints(snap)
                rep_l1 = self.move_whole_body(**arm_waist_kwargs)
                if not rep_l1.ok:
                    return rep_l1
                rep_l2 = self.move_whole_body(
                    dx_m=dx_m,
                    dy_m=dy_m,
                    dyaw_rad=dyaw_rad,
                    steps=steps,
                    duration_s=duration_s,
                    gentle=gentle,
                    min_clearance_m=min_clearance_m,
                    capture_views=capture_views,
                    capture_history=capture_history,
                    raise_on_fault=raise_on_fault,
                )
                lbd_msg = "AUTO_LIFT_BEFORE_DRIVE: lifted low arm(s) clear before driving chassis"
                rep_l2.steps = int(rep_l1.steps) + int(rep_l2.steps)
                rep_l2.dispatches = int(rep_l1.dispatches) + int(rep_l2.dispatches)
                rep_l2.planner_used = "move_whole_body"
                rep_l2.advisory = f"{rep_l2.advisory}; {lbd_msg}" if rep_l2.advisory else lbd_msg
                return _finish_drive(rep_l2)

        if (
            has_wheels_req
            and holding_both
            and steps is None
            and duration_s is None
            and (trans_req_wb > 0.55 or rot_req_wb > 0.65)
        ):
            if (loaded_drive and q_w1 is None and q_h1 is not None and dx_m > 0 and abs(dy_m) <= dx_m
                    and rot_req_wb <= 0.08
                    and _waist_ramp_ticks(float(np.linalg.norm(q_h1-q_h0)), holding=True, gentle=True) <= 12
                    and all(t is None for t in eff_tgts.values()) and self._steady_pair(snap)
                    and _effective_max_ticks(snap) >= 16):
                report = self._drive_chunks(snap, dx_m, dy_m, dyaw_rad, gentle=True, head_target=q_h1,
                                            capture_views=capture_views, capture_history=capture_history)
                report.planner_used = "move_whole_body"
                return _finish_drive(report)
            if (left is not None or right is not None or q_w1 is not None or q_h1 is not None
                    or any(t is not None for t in eff_tgts.values())):
                self.robot.update_reference_joints(snap)
                rep_pre = self.move_whole_body(**arm_waist_kwargs)
                if not rep_pre.ok:
                    return rep_pre
                rep_drv = self.move_chassis(dx_m, dy_m, dyaw_rad, gentle=True, capture_views=capture_views)
                rep_drv.steps = int(rep_pre.steps) + int(rep_drv.steps)
                rep_drv.dispatches = int(rep_pre.dispatches) + int(rep_drv.dispatches)
                rep_drv.planner_used = "move_whole_body"
                return _finish_drive(rep_drv)
            rep_drv = self.move_chassis(dx_m, dy_m, dyaw_rad, gentle=True, capture_views=capture_views)
            rep_drv.planner_used = "move_whole_body"
            return self._finish_report(rep_drv, raise_on_fault=raise_on_fault)

        if has_wheels_req and not holding_any and left is not None and right is not None:
            # A reach coupled to driving and closing cannot safely be
            # shortened: its arm targets would no longer match the scene.
            # Give the caller the clear part for a separate base approach.
            drive = (dx_m, dy_m, dyaw_rad)
            witness = {}
            limit = self._support().wheel_limit(snap, drive, evidence=witness)
            if limit is not None:
                fraction, link, gap = limit
                self.robot.update_reference_joints(snap)
                return self._finish_report(CADActReport(
                    ok=False, settled=False, planner_used="move_whole_body",
                    reason=f"wheel_path_obstructed: {link}; shift sideways and remeasure before reaching",
                    extra={"wheel_path": {**witness, "link": link, "estimated_gap_mm": gap,
                                          "shorter_base_delta": (np.asarray(drive)*fraction).round(5).tolist()}},
                ), raise_on_fault=raise_on_fault)

        if (has_wheels_req and not holding_any and left is None and right is None
                and all(t is None for t in eff_tgts.values())):
            (dx_m, dy_m, dyaw_rad), approach_info = self._limit_approach(
                snap, (dx_m, dy_m, dyaw_rad), q_goals, q_w1 if q_w1 is not None else q_w0)

        elif (has_wheels_req and not holding_any and dx_m > 0 and q_w1 is None
              and left is not None and right is not None and all(t is None for t in eff_tgts.values())):
            # A hand target may intentionally touch a surface. Only shorten
            # the drive for a newly occupied torso endpoint, not a near miss.
            command, info = self._limit_approach(snap, (dx_m, dy_m, dyaw_rad), q_goals, q_w0)
            if info.get('link') == 'torso' and info['estimated_gap_mm'] < 0:
                dx_m, dy_m, dyaw_rad = command
                approach_info = info

        elif (loaded_drive and q_w1 is None and not self.robot.cfg_spec.is_dex_hand
              and all(t is None for t in eff_tgts.values())):
            (dx_m, dy_m, dyaw_rad), approach_info = self._limit_approach(
                snap, (dx_m, dy_m, dyaw_rad), q_goals, q_w0, carrying=True)
            if approach_info and not any((dx_m, dy_m, dyaw_rad)):
                self.robot.update_reference_joints(snap)
                return _finish_drive(CADActReport(ok=False, reason="approach_limited", planner_used="move_whole_body"))

        # Determine unified chunk horizon H with conservative swerve-chassis / waist pacing
        max_dq_w = float(np.max(np.abs(q_w1 - q_w0))) if (q_w1 is not None and q_w1.size) else 0.0
        settle_wb = self._settle_ticks(snap=snap)
        if max_dq_w > 0.03:
            settle_wb = max(settle_wb, 12 if holding_any or max_dq_w > 0.35 else 7)
        base_ticks = MIN_MOVE_TICKS
        chassis_req_ticks = 0
        if has_wheels_req:
            chassis_req_ticks = _estimate_chassis_ticks(
                dx_m,
                dy_m,
                dyaw_rad,
                high_waist_delta=(max_dq_w > 0.35),
                gentle=gentle,
                holding=holding_any,
                holding_both=holding_both,
            )
            # Steering and braking run through the settle rows. Count those
            # only once, except when the jaws need to close after arrival.
            closing = any(t is not None and self.robot.wire_to_open_frac(a, t) <
                          self.robot.wire_to_open_frac(a, eff_cur_map[a]) - 0.05
                          for a, t in eff_tgts.items())
            if not closing:
                chassis_req_ticks -= settle_wb
            base_ticks = max(base_ticks, chassis_req_ticks)
        if q_w1 is not None:
            w_ticks = min(110 if (holding_any and gentle) else 90, max(20, _waist_ramp_ticks(max_dq_w, holding_any, gentle)))
            base_ticks = max(base_ticks, w_ticks)
        if q_h1 is not None:
            base_ticks = max(base_ticks, 12)

        spd_wb = self._resolve_speed_scale(None, gentle=gentle, snap=snap)
        seg_l = self._plan_segment_joints("left", q_cur_map["left"], T_fl_goals["left"], q_goals["left"], speed_scale=spd_wb) if left is not None else q_cur_map["left"][None, :]
        seg_r = self._plan_segment_joints("right", q_cur_map["right"], T_fl_goals["right"], q_goals["right"], speed_scale=spd_wb) if right is not None else q_cur_map["right"][None, :]
        max_cap = _effective_max_ticks(snap, MAX_CHAIN_TICKS if has_wheels_req else (150 if (holding_any and q_w1 is not None) else 130))
        move_len = min(max_cap, max(base_ticks, int(seg_l.shape[0]), int(seg_r.shape[0])))
        if steps is not None and int(steps) > 4:
            # Never truncate requested chassis horizon below safe swerve braking budget unless clamped by max_cap
            req_s = max(6, min(max_cap - 10, int(steps)))
            move_len = max(req_s, min(max_cap, chassis_req_ticks)) if has_wheels_req else req_s
        elif duration_s is not None:
            req_d = max(10, min(max_cap, int(math.ceil(float(duration_s) * CTRL_HZ))))
            move_len = max(req_d, min(max_cap, chassis_req_ticks)) if has_wheels_req else req_d
        if level_info:
            move_len = max(move_len, min(max_cap, _waist_ramp_ticks(max_dq_w, True, gentle)))
        if squeeze is not None:
            # Bound peak angular speed of the quintic torso ramp.
            required = math.ceil(1.875 * max_dq_w / 0.024)
            if required + settle_wb > max_cap:
                self.robot.update_reference_joints(snap)
                return self._finish_report(CADActReport(ok=False, planner_used="move_whole_body",
                    reason="loaded_turn_too_long: request a shorter angle"), raise_on_fault=raise_on_fault)
            move_len = max(move_len, required)

        # Preserve the IK solution in the *final* waist frame when avoiding
        # a mid-arc dip. Solving the same Cartesian target again at the initial
        # waist and then bending would shift the goal by the torso motion.
        def _sample_arm(arm: str, seg: np.ndarray, progress: np.ndarray) -> np.ndarray:
            knots = np.vstack((q_cur_map[arm], seg))
            t = np.linspace(0, 1, len(knots))
            return np.column_stack([np.interp(progress, t, col) for col in knots.T])

        def _phase(u: np.ndarray, lead: int) -> tuple[np.ndarray, np.ndarray]:
            # Positive lead: tuck arms before bending. Negative: lift first.
            arm_u = np.clip(1.5 * u - (0.5 if lead < 0 else 0), 0, 1) if lead else u
            waist_u = 1.5 * u - (0.5 if lead > 0 else 0) if lead else u
            return arm_u, np.array([_smooth_s(v) for v in waist_u])

        phase = 0
        if q_w1 is not None and max_dq_w > 0.03 and not has_wheels_req and (left is not None or right is not None):
            ws = getattr(self.perceive, "workspace_field", None)
            def _clearance(lead: int) -> float:
                arm_u, waist_u = _phase(np.arange(1, 9) / 9, lead)
                margin = 0.0
                for a, seg in (("left", seg_l), ("right", seg_r)):
                    if arm_tgts[a] is None:
                        continue
                    offset = self.robot.grasp_offset_xyz
                    p0 = self.robot.fk(a, q_cur_map[a], offset, q_waist=q_w0)[:3, 3]
                    p1 = self.robot.fk(a, q_goals[a], offset, q_waist=q_w1)[:3, 3]
                    # A floor-level reach can be below the estimated table
                    # throughout. Only an excursion below both ends is a dip.
                    floor = min(self.robot.table_z + 0.02, p0[2], p1[2])
                    for qa, t in zip(_sample_arm(a, seg, arm_u), waist_u):
                        qw = q_w0 + t * (q_w1 - q_w0)
                        p = self.robot.fk(a, qa, offset, q_waist=qw)[:3, 3]
                        margin = min(margin, p[2] - floor)
                        if floor >= self.robot.table_z and ws is not None and ws.has_obstacles():
                            _, gap, _ = arm_scene_signed_gap(
                                self.robot, qa, a, ws, q_waist=qw, margin_m=0.010,
                                ignore_target_xy=(float(p1[0]), float(p1[1])), ignore_radius_m=0.05,
                            )
                            margin = min(margin, gap)
                return margin

            baseline = _clearance(0)
            if baseline < -0.005:
                phase_margin, lead = max((_clearance(k), k) for k in (-1, 1))
                if phase_margin > baseline + 0.003:
                    phase = lead
                    move_len = min(max_cap, math.ceil(move_len * 1.5))

        arm_u, waist_u = _phase(np.arange(1, move_len + 1) / move_len, phase)
        seg_l = _sample_arm("left", seg_l, arm_u)
        seg_r = _sample_arm("right", seg_r, arm_u)
        eff_l, tail_l = self._build_effector_traj("left", eff_cur_map["left"], eff_tgts["left"], move_len, settle_wb)
        eff_r, tail_r = self._build_effector_traj("right", eff_cur_map["right"], eff_tgts["right"], move_len, settle_wb)
        tail = max(tail_l, tail_r)
        H = move_len + tail
        if eff_l.shape[0] < H:
            eff_l = np.vstack([eff_l, np.repeat(eff_l[-1:], H - eff_l.shape[0], axis=0)])
        if eff_r.shape[0] < H:
            eff_r = np.vstack([eff_r, np.repeat(eff_r[-1:], H - eff_r.shape[0], axis=0)])
        arm_l = np.vstack([seg_l, np.repeat(seg_l[-1:], tail, axis=0)])
        arm_r = np.vstack([seg_r, np.repeat(seg_r[-1:], tail, axis=0)])

        if squeeze is not None or left is not None or right is not None or left_hand is not None or right_hand is not None:
            wb_clr = self._resolve_clr_thresh(min_clearance_m)
            mid_ok, mid_gap = self._check_segment_inter_arm_clearance(
                arm_l,
                arm_r,
                snap.arms["left"].grip,
                snap.arms["right"].grip,
                snap=snap,
                min_clearance_m=wb_clr,
                eff_l_traj=eff_l,
                eff_r_traj=eff_r,
            )
            if not mid_ok:
                self.robot.update_reference_joints(snap)
                return self._finish_report(
                    CADActReport(
                        ok=False,
                        planner_used="move_whole_body",
                        reason=f"mid_trajectory_bimanual_collision ({mid_gap*1000:.1f}mm)",
                    ),
                    raise_on_fault=raise_on_fault,
                )

        drive_adv = ""
        if long_drive:
            low_z = max(0.70, float(self.robot.table_z) + 0.04)
            low_arms = []
            for a_chk in ARMS:
                p_chk = self.robot.fk(a_chk, q_goals[a_chk], offset_local=self.robot.grasp_offset_xyz)[:3, 3]
                if float(p_chk[2]) < low_z and float(p_chk[0]) > 0.52:
                    low_arms.append(a_chk)
            if low_arms:
                drive_adv = (
                    "LOW_ARMS_DURING_DRIVE: arm(s) below table height may snag under furniture and tip base; "
                    "lift/tuck arms clear before driving"
                )

        taus_h = np.array([_smooth_s(min(1.0, float(t + 1) / float(max(6, move_len)))) for t in range(H)], dtype=np.float64)
        waist_traj = (q_w0 + np.pad(waist_u, (0, tail), mode="edge")[:, None] * (q_w1 - q_w0)) if q_w1 is not None else None
        head_traj = (q_h0[None, :] + taus_h[:, None] * (q_h1 - q_h0)[None, :]) if q_h1 is not None else None
        wheels_traj = np.repeat(np.array([[float(dx_m), float(dy_m), float(dyaw_rad)]], dtype=np.float64), H, axis=0) if has_wheels_req else None

        if squeeze is not None:
            ws = getattr(self.perceive, "workspace_field", None)
            if ws is not None and ws.has_live_surface(snap):
                # In this mode the arm joints are fixed and the torso sweeps
                # both hands through the scene. Test the full arc in base_link.
                spheres = []
                try:
                    for waist in waist_traj[:move_len]:
                        self.robot._set_joint_vector(self.robot._q_ref, self.robot.waist_joint_names, waist)
                        for a in ARMS:
                            spheres.extend(self.robot.arm_chain_spheres(a, q_goals[a])[-6:-2])
                            spheres.extend(_append_dex_spheres([], self.robot, a, q_goals[a], eff_cur_map[a]))
                finally:
                    self.robot.update_reference_joints(snap)
                if ws.surface_crossing(spheres) is not None:
                    return self._finish_report(CADActReport(ok=False, planner_used="move_whole_body",
                        reason="SCENE_TRANSIT_BLOCKED: recheck the turn clearance"), raise_on_fault=raise_on_fault)

        after = self._submit_chunk(
            left_arm_traj=arm_l,
            right_arm_traj=arm_r,
            left_eff_traj=eff_l,
            right_eff_traj=eff_r,
            waist_traj=waist_traj,
            head_traj=head_traj,
            wheels_traj=wheels_traj,
            planner_used="move_whole_body",
            capture_views=capture_views,
            capture_history=capture_history,
        )
        if (has_wheels_req or q_w1 is not None) and getattr(self.perceive, "workspace_field", None) is not None:
            self.perceive.workspace_field.reset()
        report = self._body_feedback(
            snap, after, CADActReport(steps=H, dispatches=1, advisory=drive_adv, planner_used="move_whole_body",
                                      **self._measured_errors(after, pose_goals)),
            targets=eff_tgts, drive=(dx_m, dy_m, dyaw_rad) if has_wheels_req else None,
        )
        if has_wheels_req:
            tow_adv = self._tow_shear_advisory(snap, dx_m, dy_m, dyaw_rad)
            if tow_adv and "TOW_LATERAL_SHEAR" not in report.advisory:
                report.advisory = f"{report.advisory}; {tow_adv}" if report.advisory else tow_adv
        if maintain_squeeze:
            report.extra["squeeze_inset_mm"] = round(inset * 1000, 2) if squeeze is not None else 0.0
            if squeeze is not None and previous_support is not None and after.seq != snap.seq:
                renewed = self._paired_lift or self._lift_squeeze(snap, after, arm_l[-1], arm_r[-1], continuing=True)
                if renewed is not None:
                    self._paired_lift = _PalmLoad(after.seq, min(inset, renewed.inset),
                                                  dict.fromkeys(ARMS, 0.0), previous_support.initial_span)
            if squeeze is None or self._paired_lift is None:
                report.advisory = '; '.join(filter(None, (report.advisory,
                    'SUPPORT_UNCONFIRMED: inspect both palms and load before further motion')))
        return _finish_drive(report)

    def _tow_shear_advisory(self, snap: Snapshot, dx_m: float, dy_m: float, dyaw_rad: float) -> str:
        """Detect lateral shear or excessive yaw when towing a held load via wheeled chassis motion."""
        dist = math.hypot(float(dx_m), float(dy_m))
        if dist <= 0.02:
            return ""
        held_arms = [a for a in ARMS if a in snap.arms and self._expected_holding.get(a)]
        if not held_arms:
            return ""
        if abs(float(dyaw_rad)) > 0.45 or (abs(float(dy_m)) > 0.65 * max(0.02, abs(float(dx_m))) and abs(float(dy_m)) > 0.05):
            return (
                "TOW_LATERAL_SHEAR: large lateral/yaw base motion while towing can twist or unseat the grasp; "
                "pull/push axially along the grip axis"
            )
        d_xy = np.array([float(dx_m), float(dy_m)], dtype=np.float64) / dist
        for a in held_arms:
            fwd_xy = (snap.arms[a].grasp[:3, :3] @ self.robot.u_fwd)[:2]
            fn = float(np.linalg.norm(fwd_xy))
            if fn > 0.35 and abs(float(np.dot(d_xy, fwd_xy / fn))) < 0.35:
                return (
                    f"TOW_LATERAL_SHEAR: {a} chassis motion is nearly orthogonal to grip axis; "
                    "re-orient base or pull axially"
                )
        return ""

    def move_waist(
        self,
        q_waist: Sequence[float] | np.ndarray,
        *,
        hold_ee_world: bool | str = False,
        duration_s: float = 0.8,
        gentle: bool = False,
        capture_views: bool = True,
        capture_history: bool | None = None,
    ) -> CADActReport:
        """Move waist joints smoothly in 1 dispatch (optionally holding arm EE fixed in `base_link`)."""
        if self.robot.cfg_spec.waist_dim <= 0:
            return self._finish_report(CADActReport(ok=False, reason="embodiment has no waist joints", planner_used="move_waist"))
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        snap = self.runtime.latest_snapshot()
        if snap.waist.size == 0 or not getattr(snap, "allow_waist", True):
            return self._finish_report(CADActReport(ok=False, reason="live runtime disallows waist actuation", planner_used="move_waist"))
        self.robot.update_reference_joints(snap)
        lo, hi = self.robot.waist_bounds
        q0 = np.asarray(snap.waist, dtype=np.float64).reshape(self.robot.cfg_spec.waist_dim)
        q1 = np.clip(np.asarray(q_waist, dtype=np.float64).reshape(self.robot.cfg_spec.waist_dim), lo, hi)
        max_dq_w = float(np.max(np.abs(q1 - q0))) if q1.size else 0.0
        holding_any = bool(self._expected_holding.get("left") or self._expected_holding.get("right") or hold_ee_world)
        w_cap_max = 96 if (holding_any and gentle) else 72
        settle_w = 12
        move_w = min(w_cap_max, max(16, math.ceil(duration_s * CTRL_HZ), _waist_ramp_ticks(max_dq_w, holding_any, gentle)))
        H = min(115, move_w + settle_w)
        ramp = max(6, H - settle_w)
        taus = np.array([_smooth_s(min(1.0, float(t + 1) / float(ramp))) for t in range(H)], dtype=np.float64)
        w_traj = q0[None, :] + taus[:, None] * (q1 - q0)[None, :]

        q_l = np.repeat(self._stationary_q("left", snap)[None, :], H, axis=0)
        q_r = np.repeat(self._stationary_q("right", snap)[None, :], H, axis=0)
        hold_arms: tuple[str, ...] = ()
        if hold_ee_world is True:
            hold_arms = ARMS
        elif isinstance(hold_ee_world, str) and hold_ee_world in ARMS:
            hold_arms = (hold_ee_world,)
        if hold_arms:
            n_k = max(5, min(18, H // 4))
            k_idx = np.round(np.linspace(0, H - 1, n_k)).astype(int)
            for arm_h in hold_arms:
                q_a0 = self._latched_q(arm_h, snap)
                T_hold = self.robot.fk(arm_h, q_a0, q_waist=q0)
                q_sols = [q_a0.copy()]
                for ti in k_idx[1:]:
                    self.robot._set_joint_vector(self.robot._q_ref, self.robot.waist_joint_names, w_traj[int(ti)])
                    qk, okk, _, _ = self.robot.solve_ik(arm_h, T_hold, q_sols[-1])
                    if not okk:
                        q_p, ok_p, pe_p, _ = self.robot.solve_ik_position_priority(
                            arm_h, T_hold[:3, 3], T_hold[:3, :3], q_sols[-1]
                        )
                        if ok_p or pe_p < 0.02:
                            qk = q_p
                    q_sols.append(qk)
                self.robot.update_reference_joints(snap)
                arr_s = np.asarray(q_sols, dtype=np.float64)
                t_all = np.linspace(0.0, 1.0, H)
                t_kn = np.linspace(0.0, 1.0, arr_s.shape[0])
                arm_interp = np.column_stack([np.interp(t_all, t_kn, arr_s[:, j]) for j in range(self.robot.arm_dof)])
                if arm_h == "left":
                    q_l = arm_interp
                else:
                    q_r = arm_interp
        e_l = np.repeat(self._latched_eff("left", snap)[None, :], H, axis=0)
        e_r = np.repeat(self._latched_eff("right", snap)[None, :], H, axis=0)

        after = self._submit_chunk(
            left_arm_traj=q_l,
            right_arm_traj=q_r,
            left_eff_traj=e_l,
            right_eff_traj=e_r,
            waist_traj=w_traj,
            planner_used="move_waist",
            capture_views=capture_views,
            view_cams=("head",),
            capture_history=capture_history,
        )
        if getattr(self.perceive, "workspace_field", None) is not None:
            self.perceive.workspace_field.reset()
        report = CADActReport(steps=H, dispatches=1, planner_used="move_waist")
        return self._finish_report(self._body_feedback(snap, after, report))

    def move_head(
        self,
        q_head: Sequence[float] | np.ndarray,
        *,
        duration_s: float = 0.45,
        capture_views: bool = True,
        capture_history: bool | None = None,
    ) -> CADActReport:
        """Pan/tilt robot head smoothly in 1 dispatch."""
        if self.robot.cfg_spec.head_dim <= 0:
            return self._finish_report(CADActReport(ok=False, reason="embodiment has no head joints", planner_used="move_head"))
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        snap = self.runtime.latest_snapshot()
        if snap.head.size == 0 or not getattr(snap, "allow_head", True):
            return self._finish_report(CADActReport(ok=False, reason="live runtime disallows head actuation", planner_used="move_head"))
        lo, hi = self.robot.head_bounds
        q0 = np.asarray(snap.head, dtype=np.float64).reshape(self.robot.cfg_spec.head_dim)
        q1 = np.clip(np.asarray(q_head, dtype=np.float64).reshape(self.robot.cfg_spec.head_dim), lo, hi)
        H = min(60, max(10, int(math.ceil(float(duration_s) * CTRL_HZ))))
        ramp = max(5, H - 5)
        taus = np.array([_smooth_s(float(t + 1) / float(ramp)) for t in range(H)], dtype=np.float64)
        h_traj = q0[None, :] + taus[:, None] * (q1 - q0)[None, :]

        q_l = np.repeat(self._stationary_q("left", snap)[None, :], H, axis=0)
        q_r = np.repeat(self._stationary_q("right", snap)[None, :], H, axis=0)
        e_l = np.repeat(self._latched_eff("left", snap)[None, :], H, axis=0)
        e_r = np.repeat(self._latched_eff("right", snap)[None, :], H, axis=0)

        after = self._submit_chunk(
            left_arm_traj=q_l,
            right_arm_traj=q_r,
            left_eff_traj=e_l,
            right_eff_traj=e_r,
            head_traj=h_traj,
            planner_used="move_head",
            capture_views=capture_views,
            view_cams=("head",),
            capture_history=capture_history,
        )
        report = CADActReport(steps=H, dispatches=1, planner_used="move_head")
        return self._finish_report(self._body_feedback(snap, after, report))

    def move_chassis(
        self,
        dx_m: float = 0.0,
        dy_m: float = 0.0,
        dyaw_rad: float = 0.0,
        *,
        duration_s: float | None = None,
        gentle: bool = False,
        capture_views: bool = True,
        capture_history: bool | None = None,
    ) -> CADActReport:
        """Move relative to the initial base frame; inspect the grasp between long carry segments."""
        if self.robot.cfg_spec.chassis_dim <= 0:
            return self._finish_report(CADActReport(ok=False, reason="embodiment has no wheeled chassis", planner_used="move_chassis"))
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        snap = self.runtime.latest_snapshot()
        if snap.chassis.size == 0 or not getattr(snap, "allow_chassis", True):
            return self._finish_report(CADActReport(ok=False, reason="live runtime disallows chassis actuation", planner_used="move_chassis"))
        return self._drive_chunks(snap, dx_m, dy_m, dyaw_rad, duration_s=duration_s, gentle=gentle,
                                  capture_views=capture_views, capture_history=capture_history)

    def _steady_pair(self, snap: Snapshot) -> bool:
        """Only extend travel between checks for a stable pair of loaded jaws."""
        if (self.robot.cfg_spec.is_dex_hand or self._last_contact_stall or self._last_articulation_lockup
                or not self._both_jaws_loaded(snap, {a: None for a in ARMS})):
            return False
        for arm in ARMS:
            gaps = self._gap_samples.get(arm, ())
            if len(gaps) < 3 or max(gaps) - min(gaps) > min(.001, .08 * min(gaps)):
                return False
        floor = self._support().floor(snap)
        return (floor is not None and floor[0][2] >= math.cos(math.radians(3))
                and not self._support().carry_risk(snap)[0])

    def _drive_chunks(self, snap, dx_m, dy_m, dyaw_rad, *, duration_s=None, gentle,
                      capture_views, capture_history, head_target=None):
        holding_left = bool(self._expected_holding.get("left"))
        holding_right = bool(self._expected_holding.get("right"))
        holding_any = holding_left or holding_right
        holding_both = holding_left and holding_right
        # A free turn need not be split into short stop/start motions. During
        # a carry, use shorter segments and inspect both jaws between them.
        if holding_both and self._both_jaws_loaded(snap, {a: None for a in ARMS}):
            risk, _ = self._support().carry_risk(snap)
            gentle = gentle or risk
        distance = math.hypot(dx_m, dy_m)
        turn = abs(dyaw_rad)
        max_distance, max_turn = (1.8, math.pi)
        if holding_any:
            max_distance, max_turn = (0.55, 0.65) if holding_both else (0.65, 0.75)
        n = min(6, max(1, math.ceil(distance / max_distance), math.ceil(turn / max_turn)))
        # Keep a mid-route check and all steering/braking margins. Straight
        # stable carries can pair adjacent segments, never skipping a turn.
        can_pair = (holding_both and duration_s is None and n >= 3 and distance / n <= max_distance
                    and dx_m > 0 and abs(dy_m) <= dx_m and turn <= 0.08)
        total_steps = dispatches = i = 0
        # An obstacle visible now may disappear beneath the hands on a
        # later segment. Retain this bound only within this request; each
        # segment still checks its own observation and measured progress.
        sweep = None
        if (n > 1 and holding_both and not self.robot.cfg_spec.is_dex_hand
                and self._both_jaws_loaded(snap, {a: None for a in ARMS})):
            sweep = self._support().wheel_limit(snap, (dx_m, dy_m, dyaw_rad))
        while i < n:
            # Every POSE_DELTA is expressed in its *own* start frame. Keep
            # translation straight in the original frame even as we turn.
            yaw = dyaw_rad * i / n
            c, s = math.cos(yaw), math.sin(yaw)
            delta = np.array([c * dx_m + s * dy_m, -s * dx_m + c * dy_m, dyaw_rad]) / n
            hop = 1
            if (can_pair and i + 1 < n and self._steady_pair(snap)
                    and _estimate_chassis_ticks(*(2 * delta), gentle=True, holding=True, holding_both=True)
                    <= _effective_max_ticks(snap)):
                hop = 2
                delta *= hop
            approach_info = {}
            if not holding_any:
                arms = {a: self._stationary_q(a, snap) for a in ARMS}
                delta, approach_info = self._limit_approach(snap, delta, arms, snap.waist, n-i)
            elif (holding_both and not self.robot.cfg_spec.is_dex_hand
                  and self._both_jaws_loaded(snap, {a: None for a in ARMS})):
                prior = None
                if sweep is not None and sweep[0] * n <= i + hop:
                    prior = (max(0., (sweep[0] * n - i) / hop), *sweep[1:])
                delta, approach_info = self._limit_approach(
                    snap, delta, None, snap.waist, (n-i)/hop, carrying=True, prior=prior)
            if approach_info and not np.any(delta):
                report = CADActReport(ok=False, steps=total_steps, dispatches=dispatches,
                                      planner_used="move_chassis", reason="approach_limited")
                self._approach_note(report, approach_info)
                if i and capture_views and hasattr(self.runtime, "queue_current_views"):
                    self.runtime.queue_current_views(("head", "left_wrist", "right_wrist"), tag="carry_interrupted")
                break
            ticks = _estimate_chassis_ticks(
                *delta, gentle=gentle or (n > 1 and holding_any),
                holding=holding_any, holding_both=holding_both,
            )
            if duration_s is not None:
                ticks = max(ticks, math.ceil(duration_s * CTRL_HZ / n))
            ticks = min(_effective_max_ticks(snap), ticks)
            head_traj = None
            if i == 0 and head_target is not None:
                # Same head ramp as a standalone gaze change. Hold it for
                # the rest of this drive instead of idling the wheels first.
                blend = np.array([_smooth_s((k + 1) / 12) for k in range(ticks)])
                head_traj = snap.head + blend[:, None] * (head_target - snap.head)
            after = self._submit_chunk(
                left_arm_traj=np.repeat(self._stationary_q("left", snap)[None, :], ticks, axis=0),
                right_arm_traj=np.repeat(self._stationary_q("right", snap)[None, :], ticks, axis=0),
                left_eff_traj=np.repeat(self._latched_eff("left", snap)[None, :], ticks, axis=0),
                right_eff_traj=np.repeat(self._latched_eff("right", snap)[None, :], ticks, axis=0),
                head_traj=head_traj,
                wheels_traj=np.repeat(delta[None, :], ticks, axis=0),
                planner_used="move_chassis",
                capture_views=(i + hop == n and capture_views),
                view_cams=("head",),
                capture_history=capture_history,
            )
            i += hop
            dispatches += 1
            total_steps += ticks
            report = self._body_feedback(
                snap, after, CADActReport(steps=total_steps, dispatches=dispatches, planner_used="move_chassis"),
                drive=delta,
            )
            if n > 1 and "visual_base_delta" in report.extra:
                report.extra["last_segment_visual_delta"] = report.extra.pop("visual_base_delta")
            if approach_info:
                self._approach_note(report, approach_info)
            if i < n and (not report.ok or not report.settled):
                report.ok = False
                report.reason = report.reason or ("approach_limited" if approach_info else "base_tracking_error")
                if capture_views and hasattr(self.runtime, "queue_current_views"):
                    self.runtime.queue_current_views(("head", "left_wrist", "right_wrist"), tag="carry_interrupted")
                break
            snap = after
        if getattr(self.perceive, "workspace_field", None) is not None:
            self.perceive.workspace_field.reset()
        tow_adv = self._tow_shear_advisory(snap, dx_m, dy_m, dyaw_rad)
        if tow_adv and "TOW_LATERAL_SHEAR" not in report.advisory:
            report.advisory = f"{report.advisory}; {tow_adv}" if report.advisory else tow_adv
        return self._finish_report(report)

    def touch_probe(
        self,
        arm: str,
        xyz_hint: Any,
        axis: Any = (0.0, 0.0, -1.0),
        *,
        frame: str = "tip",
        max_travel_m: float = 0.06,
        depress_m: float = 0.015,
        retract_m: float = 0.04,
        capture_views: bool = True,
        raise_on_fault: bool = False,
    ) -> dict[str, Any]:
        """Single-dispatch approach -> press along `axis` -> retract probe using `move_chain`."""
        p0 = np.asarray(xyz_hint, dtype=np.float64).reshape(3)
        ax = np.asarray(axis, dtype=np.float64).reshape(3)
        ax /= max(float(np.linalg.norm(ax)), 1e-9)
        p_pre = p0 - ax * max(0.02, float(retract_m))
        p_press = p0 + ax * min(float(max_travel_m), max(0.0, float(depress_m)))
        rep = self.move_chain(
            arm,
            [
                {"xyz": p_pre, "frame": frame},
                {"xyz": p_press, "frame": frame, "linear": True, "hold_ticks": 10},
                {"xyz": p_pre, "frame": frame, "linear": True},
            ],
            gentle=True,
            capture_views=capture_views,
            raise_on_fault=raise_on_fault,
        )
        return rep.to_dict()

    def compliant_insert(
        self,
        arm: str,
        axis: Sequence[float] | np.ndarray,
        advance_m: float = 0.025,
        *,
        search_radius_m: float = 0.006,
        search_pattern: str = "spiral",
        tilt_search_deg: float = 0.0,
        adaptive_center: bool = True,
        frame: str = "auto",
        grip: Any = None,
        speed_scale: float = 0.55,
        gentle: bool = True,
        capture_views: bool = True,
        capture_history: bool = True,
        hold_ticks: int = 10,
        max_phases: int = 2,
        raise_on_fault: bool = False,
    ) -> CADActReport:
        """Advance along axis with locked orientation. Zero radius requests one straight seating stroke.

        Defaults frame='auto' to 'held' when a held tool tip is calibrated, else 'grasp'.
        For a nonzero search radius, only attempt recovery with stable grasp geometry.
        """
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        ax = np.asarray(axis, dtype=np.float64).reshape(3)
        ax_n = float(np.linalg.norm(ax))
        if not np.isfinite(ax_n) or ax_n < 1e-9:
            raise ValueError("compliant_insert requires a non-zero axis vector")
        ax = ax / ax_n
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(float(ax[2])) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        u = np.cross(ax, ref)
        u /= max(float(np.linalg.norm(u)), 1e-9)
        v = np.cross(ax, u)

        snap = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap)
        eff_frame = (
            ("held" if arm in self._held_tip_local else "grasp")
            if str(frame).strip().lower() == "auto"
            else str(frame)
        )
        off = self._frame_offset(eff_frame, arm, snap=snap)
        # Contact may have prevented the previous command from reaching its
        # goal. A retreat and relative advance both start at the observed pose.
        T0 = self.robot.fk(arm, self.robot.clamp_q(arm, snap.arms[arm].joints), offset_local=off)
        R0 = T0[:3, :3].copy()
        p0 = T0[:3, 3].copy()

        # A specified clearance is a ceiling, especially for close fits.
        # Never expand a small request to a typical stroke or search radius.
        if not np.isfinite(advance_m) or advance_m <= 0 or not np.isfinite(search_radius_m) or search_radius_m < 0:
            raise ValueError("advance_m must be positive and search_radius_m nonnegative, both finite")
        adv = min(0.08, float(advance_m))
        rad = min(0.012, float(search_radius_m))
        spd = max(0.2, min(3.0, float(speed_scale)))
        tilt_deg = max(0.0, min(5.0, float(tilt_search_deg)))
        tilt_rad = math.radians(tilt_deg)
        pat_mode = str(search_pattern or "spiral").strip().lower()
        retract_m = min(0.0015, 0.25 * adv)
        wps: list[dict[str, Any]] = []
        Tw_ret = np.eye(4, dtype=np.float64)
        Tw_ret[:3, :3] = R0
        Tw_ret[:3, 3] = p0 - retract_m * ax
        wps.append({"T": Tw_ret, "frame": eff_frame, "linear": True, "speed_scale": spd})
        spiral_pts: list[tuple[float, float, float, float]] = []
        if not rad:
            # No lateral search requested. A back-off or several short dwell
            # segments can unseat a partly engaged tip or allow a load to slip.
            wps.clear()
            pattern_rows: list[tuple[float, float, float, np.ndarray]] = [(1.00, 0.0, 0.0, R0)]
        elif pat_mode == "cross":
            cross_pat = [
                (0.00, 0.35, 0.0),
                (0.24, 0.35, 0.0),
                (0.02, -0.45, 0.0),
                (0.28, -0.45, 0.0),
                (0.04, 0.0, 0.45),
                (0.32, 0.0, 0.45),
                (0.06, 0.0, -0.45),
                (0.35, 0.0, -0.45),
                (0.68, 0.0, 0.0),
                (1.00, 0.0, 0.0),
            ]
            pattern_rows = [(fa, ku, kv, R0) for fa, ku, kv in cross_pat]
        else:
            # 6-point golden-angle Archimedes spiral covering all quadrants & diagonals evenly
            golden_angle = 2.399963229728653
            dip_frac = min(0.35, max(0.08, 0.004 / max(1e-6, adv)))
            pattern_rows = []
            for k_sp in range(6):
                frac_r = float(k_sp + 1) / 6.0
                theta_sp = float(k_sp) * golden_angle
                ku = frac_r * math.cos(theta_sp)
                kv = frac_r * math.sin(theta_sp)
                spiral_pts.append((ku, kv, math.cos(theta_sp), math.sin(theta_sp)))
                if tilt_rad > 1e-5 and k_sp >= 2:
                    t_sign = 1.0 if (k_sp % 2 == 0) else -1.0
                    t_axis = math.cos(theta_sp) * u + math.sin(theta_sp) * v
                    R_probe = Rotation.from_rotvec(t_sign * tilt_rad * t_axis).as_matrix() @ R0
                else:
                    R_probe = R0
                # Lateral shift at retracted height, then bounded axial engagement dip
                pattern_rows.append((-retract_m / max(1e-6, adv), ku, kv, R_probe))
                pattern_rows.append((dip_frac, ku, kv, R_probe))
            pattern_rows.append((0.68, 0.0, 0.0, R0))
            pattern_rows.append((1.00, 0.0, 0.0, R0))
        for idx_p, (fa, ku, kv, R_wp) in enumerate(pattern_rows):
            Tw = np.eye(4, dtype=np.float64)
            Tw[:3, :3] = R_wp
            Tw[:3, 3] = p0 + (fa * adv) * ax + (ku * rad) * u + (kv * rad) * v
            wp_i: dict[str, Any] = {"T": Tw, "frame": eff_frame, "linear": True, "speed_scale": spd}
            if idx_p == len(pattern_rows) - 1:
                wp_i["hold_ticks"] = max(0, int(hold_ticks))
            wps.append(wp_i)

        rep = self.move_chain(
            arm,
            wps,
            measured_start=True,
            grip=grip,
            gentle=gentle,
            capture_views=capture_views,
            capture_history=capture_history,
            raise_on_fault=False,
        )
        rep.planner_used = f"compliant_insert_{arm}"
        snap_end = self.runtime.latest_snapshot()
        p_end_act = self.robot.fk(arm, self.robot.clamp_q(arm, snap_end.arms[arm].joints), offset_local=off)[:3, 3]
        dp_act = p_end_act - p0
        ax_prog = float(np.dot(dp_act, ax))
        lat_err = float(np.linalg.norm(dp_act - ax_prog * ax))

        # Phase 2 automatic 1-dispatch adaptive re-centered spiral recovery if coaxial advance stalled early
        shifted = (rep.extra.get('jaw_delta_mm') or rep.extra.get('work_plane_change')
                   or any(pad.get('shifted') for pad in rep.extra.get('pad_feedback', {}).values()))
        entry_detected = bool(ax_prog >= 0.15 * adv)
        best_lat_vec = dp_act - ax_prog * ax
        recentered = False
        if int(max_phases) >= 2 and rep.ok and rep.grasped and rad > 0.0 and ax_prog < 0.55 * adv and not shifted:
            self.robot.update_reference_joints(snap_end)
            p_cur_act = p_end_act.copy()
            # Re-center around the least-resistance lateral position when partial entry occurred
            if adaptive_center and 0.12 * adv <= ax_prog < 0.80 * adv:
                p_center2 = p0 + best_lat_vec
                rad2 = 0.55 * rad
                recentered = True
            else:
                p_center2 = p0
                rad2 = rad
            p_target2 = p_center2 + adv * ax
            T_back = np.eye(4, dtype=np.float64)
            T_back[:3, :3] = R0
            # Retract cleanly along -ax BEFORE any lateral shift to avoid dragging across a rim
            T_back[:3, 3] = p_cur_act - min(0.003, 0.5 * adv) * ax
            wps2: list[dict[str, Any]] = [
                {"T": T_back, "frame": eff_frame, "linear": True, "speed_scale": spd, "hold_ticks": 2}
            ]
            for k_ang in range(9):
                theta = float(k_ang) * (math.pi * 0.25)
                fa2 = 0.15 + 0.85 * (float(k_ang) / 8.0)
                Tw2 = np.eye(4, dtype=np.float64)
                Tw2[:3, :3] = R0
                # Return to the active insertion axis, not a point one radius off it.
                Tw2[:3, 3] = (1.0 - fa2) * T_back[:3, 3] + fa2 * p_target2
                if k_ang < 8:
                    Tw2[:3, 3] += rad2 * (math.cos(theta) * u + math.sin(theta) * v)
                wp2: dict[str, Any] = {"T": Tw2, "frame": eff_frame, "linear": True, "speed_scale": spd}
                if k_ang == 8:
                    wp2["hold_ticks"] = max(0, int(hold_ticks))
                wps2.append(wp2)
            rep2 = self.move_chain(
                arm,
                wps2,
                measured_start=True,
                grip=grip,
                gentle=gentle,
                capture_views=capture_views,
                capture_history=capture_history,
                raise_on_fault=False,
            )
            rep = CADActReport(
                ok=rep2.ok,
                steps=int(rep.steps) + int(rep2.steps),
                dispatches=int(rep.dispatches) + int(rep2.dispatches),
                final_err_mm=rep2.final_err_mm,
                residual_err_mm=rep2.residual_err_mm,
                rot_err_deg=rep2.rot_err_deg,
                jaw_gap_m=rep2.jaw_gap_m,
                grasped=rep2.grasped,
                settled=rep2.settled,
                held_transition=rep2.held_transition,
                reason=rep2.reason,
                advisory=rep2.advisory,
                planner_used=f"compliant_insert_{arm}",
                extra=dict(rep2.extra),
            )
            rep.extra["search_phase"] = 2
            rep.extra["phase2_recentered"] = recentered
            rep.extra["phase2_center_xyz"] = np.round(p_center2, 5).tolist()
            snap_end = self.runtime.latest_snapshot()
            p_end_act = self.robot.fk(arm, self.robot.clamp_q(arm, snap_end.arms[arm].joints), offset_local=off)[:3, 3]
            dp_act = p_end_act - p0
            ax_prog = float(np.dot(dp_act, ax))
            lat_err = float(np.linalg.norm(dp_act - ax_prog * ax))
            entry_detected = bool(entry_detected or ax_prog >= 0.15 * adv)
        rep.extra["search_pattern"] = pat_mode if rad > 0 else "straight"
        rep.extra["entry_detected"] = entry_detected
        rep.extra["best_lateral_offset_mm"] = np.round(1000.0 * best_lat_vec, 2).tolist()
        if tilt_deg > 0.0:
            rep.extra["tilt_search_deg"] = round(tilt_deg, 2)

        if rep.dispatches and ax_prog < 0.55 * adv:
            rep.settled = False
            msg_ins = "INSERTION_BLOCKED: low axial progress; verify seating or obstruction before retrying"
            rep.advisory = f"{rep.advisory}; {msg_ins}" if rep.advisory else msg_ins

        lat_limit = max(float(rad), 0.0025)
        if rep.ok and lat_err > lat_limit:
            rep.settled = False
            lateral = np.round(1000 * (dp_act - ax_prog * ax), 2).tolist()
            rep.extra["lateral_drift_mm"] = lateral
            lim_label = "search radius" if rad > 0 else "2.5mm lateral tolerance"
            note = f"OFF_AXIS: drift {lateral} mm exceeds {lim_label}; check actual seating before turning or advancing"
            rep.advisory = f"{note}; {rep.advisory}" if rep.advisory else note
        rep.extra["axial_progress_mm"] = round(ax_prog * 1000.0, 2)
        rep.extra["axial_progress_frac"] = round(float(ax_prog / max(1e-6, adv)), 3)
        rep.extra["lateral_err_mm"] = round(lat_err * 1000.0, 2)
        if not rep.ok and not rep.dispatches:
            stall_type = "ik_or_collision"
        elif (
            shifted
            or rep.held_transition in ("hold_lost", "close_lag_or_miss")
            or "GRASP_SHIFT" in rep.advisory
            or "SLIP_EMPTY" in rep.advisory
        ):
            stall_type = "jaw_slip"
        elif lat_err > lat_limit:
            stall_type = "off_axis"
        elif rep.dispatches and ax_prog < 0.55 * adv:
            stall_type = "axial_blocked"
        elif not rep.ok:
            stall_type = "ik_or_collision"
        else:
            stall_type = "none"
        rep.extra["stall_type"] = stall_type
        rep.extra["lateral_offset_3d_mm"] = np.round(1000.0 * (dp_act - ax_prog * ax), 2).tolist()
        rep.extra["tip_start_xyz"] = np.round(p0, 4).tolist()
        rep.extra["tip_end_xyz"] = np.round(p_end_act, 4).tolist()
        if stall_type == "none":
            if ax_prog >= 0.90 * adv and bool(rep.settled):
                rep.extra["recommended_action"] = "seated"
            else:
                rep.extra["recommended_action"] = "verify_seating_visually_or_finish_stroke"
        elif stall_type == "jaw_slip":
            rep.extra["recommended_action"] = "re_grasp"
        elif stall_type in ("axial_blocked", "off_axis"):
            rep.extra["recommended_action"] = "realign_lateral_or_tilt"
        else:
            rep.extra["recommended_action"] = "adjust_approach"
        return self._finish_report(rep, raise_on_fault=raise_on_fault)

    def seat_and_tug_check(
        self,
        arm: str,
        pull_axis: Sequence[float] | np.ndarray,
        *,
        pull_m: float = 0.008,
        frame: str = "grasp",
        gentle: bool = True,
        capture_views: bool = True,
        capture_history: bool | None = None,
        raise_on_fault: bool = False,
    ) -> CADActReport:
        """Execute a short gentle 5-15 mm linear tug to verify tool/part engagement before full extraction."""
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        if not np.isfinite(pull_m):
            raise ValueError("pull_m must be finite")
        ax = np.asarray(pull_axis, dtype=np.float64).reshape(3)
        ax_n = float(np.linalg.norm(ax))
        if not np.isfinite(ax_n) or ax_n < 1e-9:
            raise ValueError("seat_and_tug_check requires a non-zero finite pull_axis")
        ax = ax / ax_n
        pull_d = max(0.005, min(0.015, float(pull_m)))

        snap0 = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap0)
        off = self._frame_offset(frame, arm, snap=snap0)
        T0 = self.robot.fk(arm, self.robot.clamp_q(arm, snap0.arms[arm].joints), offset_local=off)
        T_tgt = T0.copy()
        T_tgt[:3, 3] = T0[:3, 3] + pull_d * ax

        rep = self.move_chain(
            arm,
            [{"T": T_tgt, "frame": frame, "linear": True, "speed_scale": 0.45, "hold_ticks": 4}],
            measured_start=True,
            gentle=gentle,
            capture_views=capture_views,
            capture_history=capture_history,
            raise_on_fault=False,
        )
        snap1 = self.runtime.latest_snapshot()
        p1 = self.robot.fk(arm, self.robot.clamp_q(arm, snap1.arms[arm].joints), offset_local=off)[:3, 3]
        tug_delta_m = float(np.dot(p1 - T0[:3, 3], ax))
        rep.planner_used = f"seat_and_tug_{arm}"
        rep.extra["tug_delta_mm"] = round(tug_delta_m * 1000.0, 2)
        rep.extra["grasped_after"] = bool(rep.grasped)
        rep.extra["jaw_delta_mm"] = round(
            (float(snap1.arms[arm].grip) - float(snap0.arms[arm].grip)) * float(self.robot.jaw_max_m) * 1000.0,
            2,
        )
        return self._finish_report(rep, raise_on_fault=raise_on_fault)

    def guarded_hang_release(
        self,
        arm: str,
        inward_axis: Any,
        *,
        advance_m: float = 0.035,
        drop_m: float = 0.008,
        crack_grip: float = 0.06,
        retract_m: float = 0.25,
        clear_other_m: float = 0.25,
        frame: str = "grasp",
        speed_scale: float = 0.45,
        capture_views: bool = True,
        raise_on_fault: bool = False,
    ) -> CADActReport:
        """Coaxial hang advance -> guarded drop + grip crack catch -> full open -> clear both wrists."""
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        ax = np.asarray(inward_axis, dtype=np.float64).reshape(3)
        ax_n = float(np.linalg.norm(ax))
        if not np.isfinite(ax).all() or ax_n < 1e-9:
            raise ValueError("guarded_hang_release requires a finite non-zero inward_axis")
        ax = ax / ax_n
        adv = max(0.0, min(0.12, float(advance_m)))
        drp = max(0.0, min(0.05, float(drop_m)))
        crk = max(0.01, min(0.25, float(crack_grip)))
        ret = max(0.05, float(retract_m))
        clr_o = max(0.0, float(clear_other_m))
        spd = max(0.2, min(1.5, float(speed_scale)))

        snap0 = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap0)
        off = self._frame_offset(frame, arm, snap=snap0)
        T0 = self.robot.fk(arm, self._latched_q(arm, snap0), offset_local=off).copy()
        T_adv = T0.copy()
        T_adv[:3, 3] = T0[:3, 3] + adv * ax
        T_drop = T_adv.copy()
        T_drop[:3, 3] = T_adv[:3, 3] - np.array([0.0, 0.0, drp], dtype=np.float64)

        is_dex = bool(self.robot.cfg_spec.is_dex_hand)
        if is_dex:
            eff_cur = self._latched_eff(arm, snap0)
            eff_open = self.robot.coerce_effector_cmd(arm, "open")
            crack_eff = eff_cur + min(0.30, 2.0 * crk) * (eff_open - eff_cur)
            wp_drop: dict[str, Any] = {
                "T": T_drop,
                "frame": frame,
                "linear": True,
                "speed_scale": spd,
                "hand": crack_eff,
                "hold_ticks": 4,
            }
            open_arg: Any = "open"
        else:
            crack_val = min(0.42, float(snap0.arms[arm].grip) + crk)
            wp_drop = {
                "T": T_drop,
                "frame": frame,
                "linear": True,
                "speed_scale": spd,
                "grip": crack_val,
                "hold_ticks": 4,
            }
            open_arg = 1.0

        u_fwd_w = T_drop[:3, :3] @ self.robot.u_fwd
        u_fwd_w = u_fwd_w / max(1e-9, float(np.linalg.norm(u_fwd_w)))
        q_seed_drop, _, _, _ = self.robot.solve_ik(arm, T_drop, self._latched_q(arm, snap0), offset_local=off)

        wps1: list[dict[str, Any]] = []
        if adv > 1e-4:
            wps1.append({"T": T_adv, "frame": frame, "linear": True, "speed_scale": spd})
        wps1.append(wp_drop)
        # Straight linear -u_fwd extraction at cracked grip BEFORE full 1.0 open so jaws clear narrow loops
        for d_ext in (0.078, 0.065, 0.052):
            T_cand = T_drop.copy()
            T_cand[:3, 3] = T_drop[:3, 3] - d_ext * u_fwd_w
            _, ok_e, pe_e, _ = self.robot.solve_ik(arm, T_cand, q_seed_drop, offset_local=off)
            if ok_e and pe_e <= 0.015:
                wps1.append({"T": T_cand, "frame": frame, "linear": True, "speed_scale": spd})
                break
        rep1 = self.move_chain(
            arm,
            wps1,
            gentle=True,
            capture_views=False,
            raise_on_fault=False,
        )
        total_steps = int(rep1.steps)
        total_dispatches = int(rep1.dispatches)
        if not rep1.ok:
            rep1.planner_used = f"guarded_hang_release_{arm}"
            rep1.extra["released_ok"] = False
            rep1.extra["cleared_arms"] = []
            return self._finish_report(rep1, raise_on_fault=raise_on_fault)

        # Full open in place before tangentially/safely withdrawing clear
        rep_open = self.grip(arm, open_arg, capture_views=False)
        total_steps += int(rep_open.steps)
        total_dispatches += int(rep_open.dispatches)
        if not rep_open.ok:
            rep_open.steps = total_steps
            rep_open.dispatches = total_dispatches
            rep_open.planner_used = f"guarded_hang_release_{arm}"
            rep_open.extra["released_ok"] = False
            rep_open.extra["cleared_arms"] = []
            return self._finish_report(rep_open, raise_on_fault=raise_on_fault)

        snap_mid = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap_mid)
        p_drop = T_drop[:3, 3]

        def _pick_clear_target(a_name: str, min_dist: float) -> Any:
            side_y = 1.0 if a_name == "left" else -1.0
            q_s = self._latched_q(a_name, snap_mid)
            off_a = self._frame_offset(frame, a_name, snap=snap_mid)
            q_hm = self._q_home.get(a_name, q_s)
            p_hm = self.robot.fk(a_name, q_hm, offset_local=off_a)[:3, 3]
            d_hm = p_hm - p_drop
            n_hm = float(np.linalg.norm(d_hm))
            cands: list[np.ndarray] = []
            if a_name == arm:
                dv_back = -0.85 * u_fwd_w + np.array([0.0, 0.25 * side_y, 0.35], dtype=np.float64)
                dv_back /= max(1e-9, float(np.linalg.norm(dv_back)))
                cands.append(p_drop + (min_dist + 0.03) * dv_back)
            if n_hm >= min_dist:
                cands.append(p_hm)
            elif n_hm > 1e-4:
                cands.append(p_drop + (min_dist + 0.03) * (d_hm / n_hm))
            for dv in (
                np.array([-0.14, 0.24 * side_y, 0.14], dtype=np.float64),
                np.array([-0.22, 0.16 * side_y, 0.10], dtype=np.float64),
                np.array([0.0, 0.28 * side_y, 0.12], dtype=np.float64),
            ):
                u_dv = dv / max(1e-9, float(np.linalg.norm(dv)))
                cands.append(p_drop + (min_dist + 0.03) * u_dv)
            for p_cand in cands:
                _, _, q_sol, ok_sol, pe_sol, _ = self._resolve_target_pose(
                    a_name, p_cand, q_s, frame=frame, snap=snap_mid
                )
                if ok_sol and pe_sol <= 0.025:
                    p_sol = self.robot.fk(a_name, q_sol, offset_local=off_a)[:3, 3]
                    if float(np.linalg.norm(p_sol - p_drop)) >= min_dist - 0.015:
                        return p_cand
            return p_hm

        other_arm = "right" if arm == "left" else "left"
        need_other_clear = False
        other_open_arg: Any = None
        if other_arm in snap_mid.arms and clr_o > 0.0:
            p_og = snap_mid.arms[other_arm].grasp[:3, 3]
            p_ot = snap_mid.arms[other_arm].tip[:3, 3]
            d_other = min(float(np.linalg.norm(p_og - p_drop)), float(np.linalg.norm(p_ot - p_drop)))
            if d_other < clr_o + 0.02:
                need_other_clear = True
                if not self._expected_holding.get(other_arm, False) and float(snap_mid.arms[other_arm].grip) < 0.85:
                    other_open_arg = "open" if is_dex else 1.0

        p_clear_work = _pick_clear_target(arm, ret)
        if need_other_clear:
            p_clear_other = _pick_clear_target(other_arm, clr_o)
            mb_kw: dict[str, Any] = {
                arm: p_clear_work,
                other_arm: p_clear_other,
                "frame": frame,
                "gentle": True,
                "capture_views": capture_views,
                "raise_on_fault": False,
            }
            if other_open_arg is not None:
                if is_dex:
                    mb_kw[f"{other_arm}_hand"] = other_open_arg
                else:
                    mb_kw[f"{other_arm}_grip"] = other_open_arg
            rep_clr = self.move_both(**mb_kw)
        else:
            rep_clr = self.move_to(
                arm,
                p_clear_work,
                frame=frame,
                gentle=True,
                capture_views=capture_views,
                raise_on_fault=False,
            )

        total_steps += int(rep_clr.steps)
        total_dispatches += int(rep_clr.dispatches)
        snap_end = self.runtime.latest_snapshot()
        cleared_arms: list[str] = []
        for a_chk, req_d in ((arm, ret), (other_arm, clr_o)):
            if a_chk not in snap_end.arms:
                continue
            d_end = float(np.linalg.norm(snap_end.arms[a_chk].grasp[:3, 3] - p_drop))
            if d_end >= req_d - 0.02:
                cleared_arms.append(a_chk)
        released_ok = bool(rep_clr.ok and (float(snap_end.arms[arm].grip) >= 0.70) and (arm in cleared_arms))
        out = CADActReport(
            ok=released_ok,
            steps=total_steps,
            dispatches=total_dispatches,
            final_err_mm=rep_clr.final_err_mm,
            residual_err_mm=rep_clr.residual_err_mm,
            rot_err_deg=rep_clr.rot_err_deg,
            jaw_gap_m=rep_clr.jaw_gap_m,
            grasped=False,
            settled=bool(rep_clr.settled and released_ok),
            held_transition="released" if released_ok else rep_clr.held_transition,
            planner_used=f"guarded_hang_release_{arm}",
            reason=("" if released_ok else (rep_clr.reason or "hang_release_incomplete")),
            advisory=rep_clr.advisory,
            extra={
                **rep_clr.extra,
                "released_ok": released_ok,
                "cleared_arms": cleared_arms,
                "drop_xyz": np.round(p_drop, 4).tolist(),
            },
        )
        return self._finish_report(out, raise_on_fault=raise_on_fault)

    def intercept_moving(
        self,
        arm: str,
        samples: Sequence[tuple[Snapshot, Sequence[float] | np.ndarray]],
        *,
        target_width_m: float | None = None,
        yaw_rad: float | None = None,
        co_moving: Sequence[Any] = (),
        clearance_m: float = 0.015,
        pre_hover_dz_m: float = 0.07,
        lift_dz_m: float = 0.0,
        dry_run: bool = False,
        capture_views: bool = True,
        raise_on_fault: bool = False,
    ) -> CADActReport:
        """Predict moving-target position at intercept time and execute hover + lateral track_close in 1 dispatch."""
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        rows = list(samples)
        if len(rows) < 2:
            return self._finish_report(
                CADActReport(ok=False, planner_used=f"intercept_moving_{arm}", reason="need_at_least_two_samples"),
                raise_on_fault=raise_on_fault,
            )

        import inspect
        import time as _time
        supports_two = "allow_two_sample" in inspect.signature(predict_motion).parameters

        def _predict(after_ticks: int, after_s: float | None, err_s: float) -> dict[str, Any]:
            kw: dict[str, Any] = {
                "after_ticks": after_ticks,
                "after_s": after_s,
                "co_moving": co_moving,
                "clearance_m": clearance_m,
                "timing_error_s": err_s,
            }
            if supports_two and len(rows) == 2:
                kw["allow_two_sample"] = True
            return predict_motion(rows, **kw)

        def _est_dur(ticks: int) -> tuple[float | None, float]:
            hist = [(n, t) for idle, n, t in getattr(self.runtime, "motion_times", ()) if not idle][-32:]
            if len(hist) >= 3:
                arr = np.asarray(hist, dtype=float)
                n_arr, dt_arr = arr[:, 0], arr[:, 1]
                i_u, j_u = np.triu_indices(len(n_arr), 1)
                diff = np.abs(n_arr[j_u] - n_arr[i_u]) >= max(2.0, 0.25 * float(np.median(n_arr)))
                if diff.any():
                    rate = float(np.median((dt_arr[j_u] - dt_arr[i_u])[diff] / (n_arr[j_u] - n_arr[i_u])[diff]))
                    if rate > 0:
                        durs = dt_arr + rate * (ticks - n_arr)
                        est = float(np.median(durs))
                        jit = float(np.quantile(np.abs(durs - est), 0.9 if len(durs) >= 5 else 1.0))
                        if est > 2.0 * jit:
                            return est, jit
            return None, 0.0

        snap = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap)
        is_rt, _ = self._substep_retiming(snap)
        is_dex = bool(self.robot.cfg_spec.is_dex_hand)

        has_ts = all(isinstance(s.timestamps.get("head", s.timestamps.get("states")), (int, np.integer)) for s, _ in rows)
        span_s = 0.0
        is_epoch_ns = False
        t1_ns = 0
        if has_ts:
            t0_ns = int(rows[0][0].timestamps.get("head", rows[0][0].timestamps.get("states")))
            t1_ns = int(rows[-1][0].timestamps.get("head", rows[-1][0].timestamps.get("states")))
            span_s = max(1e-3, float(t1_ns - t0_ns) * 1e-9)
            now_ns_hi = int((_time.time() + 10.0) * 1e9)
            is_epoch_ns = 1_500_000_000_000_000_000 < t1_ns <= now_ns_hi

        def _wall_horizon_s(ticks_exec: int) -> tuple[float | None, float, float, float]:
            if not has_ts:
                return None, 0.0, 0.0, 0.0
            dt_since = max(0.0, _time.time() - float(t1_ns) * 1e-9) if is_epoch_ns else 0.0
            est_e, err_e = _est_dur(ticks_exec)
            if est_e is not None:
                exec_s = float(est_e)
                jit_s = float(err_e)
            elif is_epoch_ns and str(getattr(snap, "runtime", "")).lower() == "isaac":
                raw_hist = [(max(1, int(n)), float(t)) for idle, n, t in getattr(self.runtime, "motion_times", ()) if not idle and float(t) > 0.0][-32:]
                if raw_hist:
                    per_tick = float(np.median([t / n for n, t in raw_hist]))
                    exec_s = max(float(ticks_exec) / float(CTRL_HZ), per_tick * float(ticks_exec))
                else:
                    exec_s = max(float(ticks_exec) / float(CTRL_HZ), 0.16 * float(ticks_exec))
                jit_s = 0.0
            else:
                exec_s = float(ticks_exec) / float(CTRL_HZ)
                jit_s = 0.0
            return (dt_since + exec_s), jit_s, dt_since, exec_s

        def _solve_prediction(ticks_exec: int) -> dict[str, Any]:
            # On live epoch-ns streams, add wall-clock delay since the last sample plus execution time.
            total_s, err_s, dt_since, exec_s = _wall_horizon_s(ticks_exec)
            probe_s = min(span_s, total_s) if (is_epoch_ns and total_s is not None) else total_s
            pm_out = _predict(ticks_exec, probe_s, err_s if is_epoch_ns else (err_s if total_s is not None else 0.0))
            if (not pm_out.get("ok")) and pm_out.get("reason") == "supply_horizon_in_seconds" and has_ts:
                fb_s = total_s if total_s is not None else (float(ticks_exec) / float(CTRL_HZ))
                pm_out = _predict(ticks_exec, min(span_s, fb_s) if is_epoch_ns else fb_s, 0.0)
            if is_epoch_ns and total_s is not None and pm_out.get("clock") == "seconds" and "velocity" in pm_out:
                sec_rmse_mm = float(pm_out.get("prediction_rmse_mm", {}).get("seconds", 999.0))
                rmse_lim_mm = max(12.0, 1000.0 * float(clearance_m))
                if (pm_out.get("ok") or pm_out.get("reason") in ("horizon_outside_observed_duration", "prediction_exceeds_clearance")) and sec_rmse_mm <= rmse_lim_mm:
                    p_last = np.asarray(rows[-1][1], dtype=np.float64).reshape(3)
                    v_sec = np.asarray(pm_out["velocity"], dtype=np.float64).reshape(3)
                    p_ext = p_last + v_sec * float(total_s)
                    pm_out = dict(pm_out)
                    pm_out["ok"] = True
                    pm_out["predicted_xyz"] = np.round(p_ext, 6).tolist()
                    pm_out["wall_lead_s"] = {
                        "dt_since_last_s": round(float(dt_since), 3),
                        "exec_s": round(float(exec_s), 3),
                        "total_s": round(float(total_s), 3),
                    }
                    pm_out.pop("reason", None)
            elif total_s is not None and pm_out.get("ok"):
                pm_out = dict(pm_out)
                pm_out["wall_lead_s"] = {
                    "dt_since_last_s": round(float(dt_since), 3),
                    "exec_s": round(float(exec_s), 3),
                    "total_s": round(float(total_s), 3),
                }
            return pm_out

        span_ticks = max(1, int(rows[-1][0].step) - int(rows[0][0].step))
        est_ticks = min(22, span_ticks)
        pm = _solve_prediction(est_ticks)
        if not pm.get("ok"):
            return self._finish_report(
                CADActReport(
                    ok=False,
                    planner_used=f"intercept_moving_{arm}",
                    reason=str(pm.get("reason", "motion_prediction_failed")),
                    extra={"prediction": pm},
                ),
                raise_on_fault=raise_on_fault,
            )

        def _build_wps(pred: dict[str, Any]) -> tuple[list[dict[str, Any]], np.ndarray]:
            p_pred = np.asarray(pred["predicted_xyz"], dtype=np.float64).reshape(3)
            v_pred = np.asarray(pred.get("velocity", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
            vn2 = float(np.linalg.norm(v_pred[:2]))
            u_slide = (np.array([v_pred[0], v_pred[1], 0.0], dtype=np.float64) / vn2) if vn2 > 1e-4 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

            if is_dex:
                open_cmd: Any = "pinch_ready"
                close_cmd: Any = "pinch"
                slide_len = 0.03
            else:
                if target_width_m is not None and np.isfinite(target_width_m) and target_width_m > 0:
                    open_frac = min(1.0, max(0.35, self.robot.open_frac_for_gap(float(target_width_m) + 2.0 * float(clearance_m))))
                else:
                    open_frac = 1.0
                open_cmd = open_frac
                close_cmd = 0.0
                slide_len = min(0.65 * float(self.robot.jaw_max_m), 0.045)

            p_pre_close = p_pred - slide_len * u_slide
            p_hover = p_pre_close + np.array([0.0, 0.0, max(0.03, float(pre_hover_dz_m))], dtype=np.float64)

            R_fix: np.ndarray | None = None
            q_seed = self._latched_q(arm, snap)
            cand_yaws = [float(yaw_rad)] if yaw_rad is not None else [
                math.atan2(u_slide[1], u_slide[0]) + math.pi * 0.5,
                math.atan2(u_slide[1], u_slide[0]) - math.pi * 0.5,
                0.0,
                math.pi * 0.5,
                -math.pi * 0.5,
                math.pi,
            ]
            # Search all preferred_pitches_deg (plus 35 deg on 7-DOF arms) so far lanes stay reachable.
            cand_pitches = list(tuple(self.robot.cfg_spec.preferred_pitches_deg))
            if self.robot.arm_dof >= 7 and 35.0 not in cand_pitches:
                cand_pitches.append(35.0)
            for p_deg in cand_pitches:
                for y_cand in cand_yaws:
                    T_cand = self.robot.top_down_pose(arm, p_pre_close, yaw_rad=y_cand, pitch_rad=math.radians(float(p_deg)))
                    fwd_w = T_cand[:3, :3] @ self.robot.u_fwd
                    if yaw_rad is None and abs(float(np.dot(u_slide, fwd_w))) > 0.08:
                        continue
                    q_ok_c, ok_c, pe_c, re_c = self.robot.solve_ik(
                        arm, T_cand, q_seed, offset_local=self.robot.grasp_offset_xyz, pos_tol_m=0.005, rot_tol_rad=0.02
                    )
                    if ok_c and pe_c <= 0.008 and re_c <= 0.025:
                        T_end_c = T_cand.copy()
                        T_end_c[:3, 3] = p_pred
                        q_ok_e, ok_e, pe_e, re_e = self.robot.solve_ik(
                            arm, T_end_c, q_ok_c, offset_local=self.robot.grasp_offset_xyz, pos_tol_m=0.005, rot_tol_rad=0.02
                        )
                        if ok_e and pe_e <= 0.008 and re_e <= 0.025:
                            T_hov_c = T_cand.copy()
                            T_hov_c[:3, 3] = p_hover
                            _, ok_h, pe_h, re_h = self.robot.solve_ik(
                                arm, T_hov_c, q_seed, offset_local=self.robot.grasp_offset_xyz, pos_tol_m=0.006, rot_tol_rad=0.03
                            )
                            if ok_h and pe_h <= 0.008 and re_h <= 0.035:
                                if float(lift_dz_m) > 0.0:
                                    T_l_c = T_cand.copy()
                                    T_l_c[:3, 3] = p_pred + np.array([0.0, 0.0, float(lift_dz_m)], dtype=np.float64)
                                    _, ok_l, pe_l, _ = self.robot.solve_ik(
                                        arm, T_l_c, q_ok_e, offset_local=self.robot.grasp_offset_xyz, pos_tol_m=0.008, rot_tol_rad=0.04
                                    )
                                    if not (ok_l and pe_l <= 0.012):
                                        continue
                                R_fix = T_cand[:3, :3].copy()
                                break
                if R_fix is not None:
                    break

            def _make_wp(pt: np.ndarray, **kw: Any) -> dict[str, Any]:
                if R_fix is not None:
                    T_w = np.eye(4, dtype=np.float64)
                    T_w[:3, :3] = R_fix
                    T_w[:3, 3] = pt
                    return {"T": T_w, "frame": "grasp", **kw}
                d_w: dict[str, Any] = {"xyz": pt, "frame": "grasp", **kw}
                if yaw_rad is not None:
                    d_w["yaw_rad"] = float(yaw_rad)
                return d_w

            eff_key = "hand" if is_dex else "grip"
            wp0 = _make_wp(p_hover, **{eff_key: open_cmd})
            wp1 = _make_wp(p_pre_close, linear=True)
            close_kw: dict[str, Any] = {"linear": True, eff_key: close_cmd}
            if (not is_dex) and (not is_rt) and (R_fix is not None):
                close_kw["track_close"] = True
            wp2 = _make_wp(p_pred, **close_kw)
            out_wps = [wp0, wp1, wp2]
            if float(lift_dz_m) > 0.0:
                p_lift = p_pred + np.array([0.0, 0.0, float(lift_dz_m)], dtype=np.float64)
                out_wps.append(_make_wp(p_lift, linear=True, hold_ticks=6, **{eff_key: close_cmd}))
            return out_wps, p_pred

        def _dry_plan_wps(wps_in: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], CADActReport]:
            try:
                return wps_in, self.move_chain(arm, wps_in, capture_views=False, dry_run=True, raise_on_fault=False)
            except ValueError:
                fb_wps = [dict(w) for w in wps_in]
                changed = False
                for w_it in fb_wps:
                    if w_it.pop("track_close", None) is not None:
                        changed = True
                if changed:
                    return fb_wps, self.move_chain(arm, fb_wps, capture_views=False, dry_run=True, raise_on_fault=False)
                raise

        wps, p_pred = _build_wps(pm)
        wps, dry_rep = _dry_plan_wps(wps)
        if dry_rep.ok and int(dry_rep.extra.get("planned_steps", 0)) > 0:
            ticks_plan = int(dry_rep.extra["planned_steps"])
            ticks_hit = max(4, ticks_plan - 4)
            ct_mm = dry_rep.extra.get("closing_ticks_mm") or []
            if ct_mm:
                if target_width_m is not None and np.isfinite(target_width_m) and target_width_m > 0:
                    goal_mm = float(target_width_m) * 1000.0
                    ticks_hit = int(min(ct_mm, key=lambda pair: abs(float(pair[1]) - goal_mm))[0])
                else:
                    ticks_hit = int(ct_mm[len(ct_mm) // 2][0])
                ticks_hit = max(4, min(ticks_plan, ticks_hit))
            pm2 = _solve_prediction(ticks_hit)
            if pm2.get("ok"):
                pm = pm2
                wps, p_pred = _build_wps(pm)
                wps, dry_rep = _dry_plan_wps(wps)

        if dry_run or not dry_rep.ok:
            dry_rep.planner_used = ("dry_" if dry_run else "") + f"intercept_moving_{arm}"
            dry_rep.extra["prediction"] = pm
            dry_rep.extra["predicted_xyz"] = p_pred.round(4).tolist()
            return self._finish_report(dry_rep, raise_on_fault=raise_on_fault)

        rep = self.move_chain(arm, wps, capture_views=capture_views, raise_on_fault=False)
        rep.planner_used = f"intercept_moving_{arm}"
        rep.extra["prediction"] = pm
        rep.extra["predicted_xyz"] = p_pred.round(4).tolist()
        return self._finish_report(rep, raise_on_fault=raise_on_fault)

    def trace_surface_3d(
        self,
        arm: str,
        strokes_3d: Any,
        *,
        surface_normal: Sequence[float] | None = None,
        frame: str = "held",
        press_depth_m: float = 0.0020,
        lift_m: float = 0.025,
        approach: str = "top",
        yaw_rad: float | None = None,
        pitch_rad: float | None = None,
        target_R: Sequence[Sequence[float]] | np.ndarray | None = None,
        keep_orientation: bool = False,
        probe_contact: bool = True,
        trial: bool | None = None,
        contact_speed_m_s: float | None = None,
        max_wps_per_chunk: int = 32,
        gentle: bool = True,
        capture_views: bool = True,
        raise_on_fault: bool = False,
    ) -> CADActReport:
        """Trace a curve or strokes, lifting between disjoint strokes.

        A loaded slender tool with positive pressure and probing defaults to
        a light test of the first stroke. If incomplete, ok=False with reason
        'inspect_trial'; extra['remaining_strokes_3d'] starts at the split.
        Inspect the mark, recheck tip, adjust pressure, then set trial=False
        for a verified path. trial=True requests a test on a calibrated long tip.

        Set contact_speed_m_s to cap average speed along a held stroke. Hover,
        touchdown, travel between strokes and lift use separate timing.
        A negative press_depth_m offsets the contact path outward if a light
        test pass left marks above the visually estimated surface.
        """
        if arm not in ARMS:
            raise KeyError(f"Unknown arm {arm!r}")
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")

        if isinstance(strokes_3d, dict):
            surface_normal = surface_normal if surface_normal is not None else strokes_3d.get("surface_normal")
            paths = strokes_3d.get("polylines_3d")
            strokes_3d = paths if paths is not None and len(paths) else strokes_3d.get("points_3d")
        raw_strokes = list(strokes_3d) if strokes_3d is not None else []
        if raw_strokes and np.asarray(raw_strokes[0]).shape == (3,):
            raw_strokes = [raw_strokes]

        is_held_frame = str(frame).strip().lower() == "held"
        fine_contact = gentle and is_held_frame
        if contact_speed_m_s is not None and (not np.isfinite(contact_speed_m_s) or contact_speed_m_s <= 0):
            raise ValueError("contact_speed_m_s must be positive and finite")
        clean_strokes: list[np.ndarray] = []
        for st in raw_strokes:
            pts_s = np.asarray(st, dtype=np.float64)
            if pts_s.ndim == 2 and pts_s.shape[0] >= 2 and pts_s.shape[1] == 3 and np.all(np.isfinite(pts_s)):
                clean_strokes.append(_simplify_polyline_3d(pts_s, tol_m=0.0006 if fine_contact else 0.0012))
        if not clean_strokes:
            return self._finish_report(
                CADActReport(ok=False, steps=0, dispatches=0, planner_used=f"trace_surface_{arm}", reason="empty_strokes"),
                raise_on_fault=raise_on_fault,
            )

        p0 = clean_strokes[0][0]
        n_hat = np.asarray(surface_normal if surface_normal is not None else (0.0, 0.0, 1.0), dtype=np.float64).reshape(3)
        n_norm = float(np.linalg.norm(n_hat))
        n_hat = (n_hat / n_norm) if n_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(n_hat[2])) >= 0.7:
            if float(n_hat[2]) < 0.0:
                n_hat = -n_hat
        elif float(np.dot(n_hat[:2], p0[:2])) > 0.0:
            n_hat = -n_hat

        snap0 = self.runtime.latest_snapshot()
        self.robot.update_reference_joints(snap0)
        # A long, thin tool magnifies both twist in the jaws and dynamic
        # tracking lag. Give the loaded point time to follow the wrist.
        slender = False
        if fine_contact and arm in self._held_tip_local and self.robot.eff_dim == 1:
            lever = np.linalg.norm(self._held_tip_local[arm] - self.robot.grasp_offset_xyz)
            gap = self.robot.gap_for_open_frac(snap0.arms[arm].grip)
            slender = bool(gap > 0 and lever > max(3 * gap, .5 * self.robot.jaw_max_m))
            if slender and contact_speed_m_s is None:
                contact_speed_m_s = .025
        if trial is True and not slender:
            raise ValueError('trial needs a calibrated slender tool in a gentle held trace')
        testing = slender and (trial if trial is not None else
                               probe_contact and press_depth_m > 0 and self._expected_holding.get(arm, False))
        remaining = []
        if testing:
            # Bound initial dragging by the measured grip and lever. Do not
            # cross a lift or jump to an unrelated stroke within the test.
            clean_strokes, remaining = _split_trial(clean_strokes, min(1.5 * gap, .2 * lever))
        R_fixed: np.ndarray | None = None
        if target_R is not None:
            R_fixed = np.asarray(target_R, dtype=np.float64).reshape(3, 3).copy()
        elif keep_orientation or str(approach).strip().lower() == "keep":
            R_fixed = self.robot.fk(arm, self._latched_q(arm, snap0))[:3, :3].copy()

        align_ax = (
            (-n_hat)
            if (R_fixed is None and abs(float(n_hat[2])) < 0.6 and yaw_rad is None and pitch_rad is None)
            else None
        )

        if not np.isfinite(press_depth_m):
            raise ValueError("press_depth_m must be finite")
        press_d = float(np.clip(press_depth_m, -0.010, 0.0065))
        if testing:
            press_d = min(press_d, .025 * gap)
        lift_d = max(0.015, float(lift_m))

        def _wp_entry(pt: np.ndarray, *, hold_ticks: int = 0, speed_scale: float | None = None) -> dict[str, Any]:
            d_wp: dict[str, Any] = {"frame": frame, "linear": True}
            if R_fixed is not None:
                T_wp = np.eye(4, dtype=np.float64)
                T_wp[:3, :3] = R_fixed
                T_wp[:3, 3] = pt
                d_wp["T"] = T_wp
            else:
                d_wp["xyz"] = pt
            if hold_ticks:
                d_wp["hold_ticks"] = int(hold_ticks)
            if speed_scale is not None:
                d_wp["speed_scale"] = float(speed_scale)
            return d_wp

        def _eval_pose_chk(pt_v: np.ndarray, q_seed_v: np.ndarray, R_try: np.ndarray | None) -> tuple[bool, np.ndarray, float, float]:
            wp_v: Any = pt_v
            if R_try is not None:
                T_v = np.eye(4, dtype=np.float64)
                T_v[:3, :3] = R_try
                T_v[:3, 3] = pt_v
                wp_v = T_v
            _, _, q_sol_v, ik_ok_v, pe_v, re_v = self._resolve_target_pose(
                arm,
                wp_v,
                q_seed_v,
                yaw_rad=yaw_rad,
                pitch_rad=pitch_rad,
                approach=approach,
                align_axis=align_ax,
                frame=frame,
                snap=snap0,
            )
            ok_v = ik_ok_v and (pe_v * 1000.0 <= 6.0) and (R_try is None or re_v <= 0.05)
            return ok_v, q_sol_v, pe_v, re_v

        def _check_dense_strokes(R_try: np.ndarray | None) -> tuple[bool, int, int, float, float, float]:
            q_chk = self._latched_q(arm, snap0)
            for idx_s, st in enumerate(clean_strokes):
                ok_in, q_in, pe_in, re_in = _eval_pose_chk(st[0] + lift_d * n_hat, q_chk, R_try)
                if not ok_in:
                    return False, idx_s, -1, pe_in, re_in, 0.0
                q_chk = q_in
                dense_pts = [st[0]]
                for j_pt in range(len(st) - 1):
                    seg_len = float(np.linalg.norm(st[j_pt + 1] - st[j_pt]))
                    n_sub = max(2, min(20, int(math.ceil(seg_len / 0.025))))
                    for k_sub in range(1, n_sub + 1):
                        dense_pts.append(
                            st[j_pt] + (float(k_sub) / float(n_sub)) * (st[j_pt + 1] - st[j_pt])
                        )
                for pt_idx, pt_chk in enumerate(dense_pts):
                    ok_pt, q_sol_chk, pe_chk, re_chk = _eval_pose_chk(pt_chk - press_d * n_hat, q_chk, R_try)
                    dq_chk = float(np.max(np.abs(q_sol_chk - q_chk))) if (pt_idx > 0 and q_sol_chk.size) else 0.0
                    if (not ok_pt) or (pt_idx > 0 and dq_chk > 0.65):
                        return False, idx_s, pt_idx, pe_chk, re_chk, dq_chk
                    q_chk = q_sol_chk
                ok_out, q_out, pe_out, re_out = _eval_pose_chk(st[-1] + lift_d * n_hat, q_chk, R_try)
                if not ok_out:
                    return False, idx_s, len(dense_pts), pe_out, re_out, 0.0
                q_chk = q_out
            return True, 0, 0, 0.0, 0.0, 0.0

        # Auto-lock consistent surface orientation across the stroke when caller left yaw/pitch unconstrained
        cand_validated = False
        if R_fixed is None and yaw_rad is None and pitch_rad is None:
            cand_Rs: list[np.ndarray] = []
            _, _, q0_lock, ok0_lock, pe0_lock, _ = self._resolve_target_pose(
                arm,
                p0,
                self._latched_q(arm, snap0),
                approach=approach,
                align_axis=align_ax,
                frame=frame,
                snap=snap0,
            )
            if ok0_lock and pe0_lock * 1000.0 <= 6.0:
                cand_Rs.append(self.robot.fk(arm, q0_lock)[:3, :3].copy())
            cand_Rs.append(self.robot.fk(arm, self._latched_q(arm, snap0))[:3, :3].copy())
            if abs(float(n_hat[2])) >= 0.6:
                for p_deg in tuple(self.robot.cfg_spec.preferred_pitches_deg)[:2]:
                    for y_rad in (0.0, math.pi * 0.5, -math.pi * 0.5, math.pi):
                        cand_Rs.append(
                            self.robot.top_down_pose(arm, p0, yaw_rad=y_rad, pitch_rad=math.radians(float(p_deg)))[:3, :3]
                        )
            else:
                all_pts = np.vstack(clean_strokes)
                p_mid = 0.5 * (np.min(all_pts, axis=0) + np.max(all_pts, axis=0))
                _, _, q_mid, okm, pem, _ = self._resolve_target_pose(
                    arm,
                    p_mid,
                    self._latched_q(arm, snap0),
                    approach=approach,
                    align_axis=align_ax,
                    frame=frame,
                    snap=snap0,
                )
                if okm and pem * 1000.0 <= 6.0:
                    R_mid = self.robot.fk(arm, q_mid)[:3, :3].copy()
                    for ang in (0.0, math.pi * 0.5, -math.pi * 0.5, math.pi):
                        cand_Rs.append(Rotation.from_rotvec(ang * (-n_hat)).as_matrix() @ R_mid)
            for R_cand in cand_Rs:
                if _check_dense_strokes(R_cand)[0]:
                    R_fixed = R_cand
                    cand_validated = True
                    break

        # 0-dispatch full-stroke dense IK pre-validation (vertices + segment midpoints + lifted entry/exit)
        if not cand_validated:
            ok_pre, idx_fail, pt_fail, pe_fail, re_fail, dq_fail = _check_dense_strokes(R_fixed)
            if not ok_pre:
                return self._finish_report(
                    CADActReport(
                        ok=False,
                        steps=0,
                        dispatches=0,
                        final_err_mm=round(pe_fail * 1000.0, 2),
                        rot_err_deg=round(math.degrees(re_fail), 2),
                        planner_used=f"trace_surface_{arm}",
                        reason=(
                            f"trace_stroke_{idx_fail}_pt_{pt_fail}_unreachable "
                            f"(err={pe_fail*1000.0:.1f}mm, rot={math.degrees(re_fail):.1f}deg, dq={dq_fail:.2f}rad)"
                        ),
                    ),
                    raise_on_fault=raise_on_fault,
                )

        total_steps = 0
        total_dispatches = 0
        last_rep = CADActReport(ok=True, planner_used=f"trace_surface_{arm}")
        comp_vec = np.zeros(3, dtype=np.float64)
        def _compute_pd_comp(
            e_vec: np.ndarray | None,
            *,
            allow_tan: bool,
            max_tan_m: float,
            max_down_m: float,
        ) -> np.ndarray:
            if e_vec is None:
                return np.zeros(3, dtype=np.float64)
            ev = np.asarray(e_vec, dtype=np.float64).reshape(3)
            if (not np.all(np.isfinite(ev))) or float(np.linalg.norm(ev)) > 0.025:
                return np.zeros(3, dtype=np.float64)
            # Compensate strictly downward (-n_hat) gravity droop; never press deeper on +n_hat.
            e_n = float(np.dot(ev, n_hat))
            droop_n = min(0.0, e_n)
            comp_n = max(-max_down_m, droop_n) if (-0.015 <= droop_n < -0.001) else 0.0
            comp_t = np.zeros(3, dtype=np.float64)
            if allow_tan:
                e_t = ev - e_n * n_hat
                t_norm = float(np.linalg.norm(e_t))
                if 0.0008 <= t_norm <= 0.015:
                    comp_t = e_t * (min(max_tan_m, 0.75 * t_norm) / t_norm)
            return comp_t + comp_n * n_hat

        probe_stats = {'trial': True, 'requested_press_mm': round(press_depth_m * 1000., 3)} if testing else {}
        if probe_contact:
            p_pre = p0 + max(0.015, lift_d) * n_hat
            pre_hold = 4 if (fine_contact or gentle) else 1
            pre_spd = 1.0 if (fine_contact or gentle) else 1.35
            rep_p = self.move_chain(
                arm,
                [_wp_entry(p_pre, hold_ticks=pre_hold, speed_scale=pre_spd)],
                approach=approach,
                yaw_rad=yaw_rad,
                pitch_rad=pitch_rad,
                align_axis=align_ax,
                gentle=False,
                capture_views=False,
                raise_on_fault=raise_on_fault,
            )
            total_steps += int(rep_p.steps)
            total_dispatches += int(rep_p.dispatches)
            last_rep = rep_p
            if not rep_p.ok or rep_p.held_transition == "hold_lost":
                return self._finish_report(
                    CADActReport(
                        ok=False,
                        steps=total_steps,
                        dispatches=total_dispatches,
                        grasped=rep_p.grasped,
                        held_transition=rep_p.held_transition,
                        planner_used=f"trace_surface_{arm}",
                        reason=rep_p.reason or "contact_probe_failed",
                    ),
                    raise_on_fault=raise_on_fault,
                )
            snap_p = self.runtime.latest_snapshot()
            q_act_p = self.robot.clamp_q(arm, snap_p.arms[arm].joints)
            p_act_pre = self.robot.fk(arm, q_act_p, offset_local=self._frame_offset(frame, arm, snap=snap_p))[:3, 3]
            e_free = p_act_pre - p_pre
            if np.all(np.isfinite(e_free)) and float(np.linalg.norm(e_free)) <= 0.025:
                self._last_free_err[arm] = e_free.copy()
            comp_vec = _compute_pd_comp(
                e_free, allow_tan=is_held_frame, max_tan_m=0.006, max_down_m=0.008
            )
            # A hover measures free-space bias, not contact. For a tool under
            # load, sample the start of the actual path before moving sideways.
            if fine_contact and rep_p.grasped and arm in self._held_tip_local and press_d > 0:
                p_touch = p0 - press_d * n_hat - comp_vec
                sample = self.move_chain(
                    arm, [_wp_entry(p_touch, hold_ticks=4, speed_scale=0.65)],
                    approach=approach, yaw_rad=yaw_rad, pitch_rad=pitch_rad,
                    align_axis=align_ax, gentle=True, capture_views=False,
                )
                total_steps += sample.steps
                total_dispatches += sample.dispatches
                now_s = self.runtime.latest_snapshot()
                measured = self.robot.fk(arm, now_s.arms[arm].joints, offset_local=self._held_tip_local.get(arm))[:3, 3]
                load = measured - p_touch - e_free
                normal = float(load @ n_hat)
                tangent = load - normal * n_hat
                probe_stats["contact_deflection_mm"] = np.round(1000 * load, 2).tolist()
                if (not sample.ok or not sample.grasped or "GRASP_SHIFT" in sample.advisory
                        or not np.isfinite(load).all() or np.linalg.norm(load) > 0.008):
                    if capture_views:
                        self.runtime.queue_current_views(tag="trace_recheck")
                    return self._finish_report(CADActReport(
                        ok=False, steps=total_steps, dispatches=total_dispatches,
                        planner_used=f"trace_surface_{arm}", reason=sample.reason or "inspect tool and re-zero tip before tracing",
                        advisory=sample.advisory, held_transition=sample.held_transition,
                        grasped=sample.grasped, extra=probe_stats,
                    ), raise_on_fault=raise_on_fault)
                # Limit preload adjustments to a fraction of the requested
                # depth. Uncertain tracking must not drive repeated presses.
                bound = min(0.001, 0.5 * press_d)
                adj = float(np.clip(0.5 * (0.5 * press_d - normal), -bound, bound))
                if testing:
                    # Tracking deflection is not force. Back off if it exceeds
                    # the light preload; never deepen a test on weak evidence.
                    relief = np.clip(normal - press_d, 0., min(.003, .25 * gap))
                    press_d -= float(relief)
                else:
                    press_d = min(0.0065, press_d + adj)
                comp_vec += tangent * min(0.5, 0.0015 / max(1e-8, np.linalg.norm(tangent)))
        else:
            e_prev = self._last_free_err.get(arm)
            if e_prev is not None:
                comp_vec = _compute_pd_comp(
                    e_prev, allow_tan=is_held_frame, max_tan_m=0.005, max_down_m=0.006
                )

        # Reserve the slower contact speed for an offset tool susceptible to slip.
        if fine_contact:
            stroke_spd = 0.62
        else:
            stroke_spd = 0.82 if gentle else 1.45
        step_wp = max(4, int(max_wps_per_chunk))

        def _contact_knots(st: np.ndarray) -> np.ndarray:
            # A long Cartesian segment may be executed in only a few ticks.
            # Sample held contact evenly so the tip cannot skip fine features
            # at peak velocity. Leave free-air transits and broad sweeps alone.
            if not fine_contact:
                return st
            pieces = [st[:1]]
            for a, b in zip(st, st[1:]):
                spacing = 0.006 if contact_speed_m_s is not None else 0.012
                n = min(32, max(1, int(math.ceil(np.linalg.norm(b - a) / spacing))))
                pieces.append(np.linspace(a, b, n + 1)[1:])
            return np.vstack(pieces)

        def _build_stroke_wps(idx_s: int, st: np.ndarray) -> list[dict[str, Any]]:
            swps: list[dict[str, Any]] = []
            if idx_s > 0 or not probe_contact:
                swps.append(_wp_entry(st[0] + lift_d * n_hat - comp_vec, speed_scale=1.0 if gentle else stroke_spd))
            for pt_i, pt in enumerate(st):
                hold = (2 if fine_contact else 0) if pt_i == 0 else 0
                if fine_contact and 0 < pt_i < len(st) - 1:
                    incoming, outgoing = pt - st[pt_i - 1], st[pt_i + 1] - pt
                    if incoming @ outgoing < 0.5 * np.linalg.norm(incoming) * np.linalg.norm(outgoing):
                        hold = self._settle_ticks(snap=snap0) if slender else 1
                swps.append(
                    _wp_entry(
                        pt - comp_vec,
                        hold_ticks=hold,
                        speed_scale=stroke_spd,
                    )
                )
                swps[-1]["_in_contact"] = True
                if pt_i and contact_speed_m_s is not None:
                    distance = float(np.linalg.norm(pt - st[pt_i - 1]))
                    swps[-1]['steps'] = math.ceil(distance * CTRL_HZ / contact_speed_m_s)
            end_hold_min = 3 if fine_contact else 1
            swps[-1]["hold_ticks"] = max(end_hold_min, int(swps[-1].get("hold_ticks", 0)))
            swps.append(_wp_entry(st[-1] + lift_d * n_hat - comp_vec, speed_scale=stroke_spd))
            return swps

        # Group strokes along natural free-air lift boundaries whenever possible so inter-chunk pauses
        # never snag mid-stroke and allow 0-dispatch held-tip slip recalibration in free air.
        stroke_groups: list[list[tuple[int, np.ndarray]]] = []
        cur_grp: list[tuple[int, np.ndarray]] = []
        cur_cnt = 0
        for idx_s, stroke in enumerate(clean_strokes):
            st = _contact_knots(stroke)
            n_w = int(len(st)) + (2 if (idx_s > 0 or not probe_contact) else 1)
            if cur_grp and (cur_cnt + n_w > step_wp):
                stroke_groups.append(cur_grp)
                cur_grp = []
                cur_cnt = 0
            cur_grp.append((idx_s, st))
            cur_cnt += n_w
        if cur_grp:
            stroke_groups.append(cur_grp)

        def _try_recal_held() -> float:
            if str(frame).strip().lower() != "held" or arm not in self._held_tip_local:
                return 0.0
            cal_fn = getattr(self.perceive, "calibrate_held_tip", None)
            if not callable(cal_fn):
                return 0.0
            prev_tip = self._held_tip_local[arm].copy()
            try:
                res_cal = cal_fn(arm, force=True)
            except Exception:
                return 0.0
            if not (isinstance(res_cal, dict) and res_cal.get("ok")):
                self._held_tip_local[arm] = prev_tip
                return 0.0
            new_tip = self._held_tip_local.get(arm, prev_tip)
            shift_m = float(np.linalg.norm(new_tip - prev_tip))
            if shift_m > 0.085:
                # Reject spurious background jump (>8.5cm) during auto mid-trace refresh
                self._held_tip_local[arm] = prev_tip
                return 0.0
            return shift_m

        cur_press_d = press_d
        tip_recal_mm = 0.0
        wps_all: list[dict[str, Any]] = []
        for gi, grp in enumerate(stroke_groups):
            grp_wps: list[dict[str, Any]] = []
            for idx_s, st in grp:
                grp_wps.extend(_build_stroke_wps(idx_s, st))
            sub_chunks = []
            chunk: list[dict[str, Any]] = []
            reserved = 0
            limit = _effective_max_ticks(snap0) - self._settle_ticks(snap=snap0)
            for wp in grp_wps:
                # Explicit slide durations may not be compressed by move_chain.
                # Reserve time for the approach and lift as well as contact.
                cost = int(wp.get('steps', 14)) + int(wp.get('hold_ticks', 0))
                if chunk and (len(chunk) >= step_wp or
                              (contact_speed_m_s is not None and reserved + cost > limit)):
                    sub_chunks.append(chunk)
                    chunk, reserved = [], 0
                chunk.append(wp)
                reserved += cost
            if chunk:
                sub_chunks.append(chunk)
            for si, ch_wps in enumerate(sub_chunks):
                # A prior chunk may have reported drag mid-stroke. Apply
                # the latest press only to contact points, never hover/lift.
                for wp in ch_wps:
                    if wp.pop("_in_contact", False):
                        point = wp["T"][:3, 3] if "T" in wp else wp["xyz"]
                        point -= cur_press_d * n_hat
                wps_all.extend(ch_wps)
                is_final = (gi == len(stroke_groups) - 1) and (si == len(sub_chunks) - 1)
                rep_c = self.move_chain(
                    arm,
                    ch_wps,
                    approach=approach,
                    yaw_rad=yaw_rad,
                    pitch_rad=pitch_rad,
                    align_axis=align_ax,
                    gentle=gentle,
                    capture_views=(is_final and capture_views),
                    raise_on_fault=raise_on_fault,
                )
                total_steps += int(rep_c.steps)
                total_dispatches += int(rep_c.dispatches)
                last_rep = rep_c
                if (not rep_c.ok) or rep_c.held_transition == "hold_lost":
                    return self._finish_report(
                        CADActReport(
                            ok=False,
                            steps=total_steps,
                            dispatches=total_dispatches,
                            final_err_mm=rep_c.final_err_mm,
                            residual_err_mm=rep_c.residual_err_mm,
                            grasped=rep_c.grasped,
                            settled=rep_c.settled,
                            held_transition=rep_c.held_transition,
                            advisory=rep_c.advisory,
                            planner_used=f"trace_surface_{arm}",
                            reason=rep_c.reason or ("hold_lost" if rep_c.held_transition == "hold_lost" else "trace_chunk_failed"),
                        ),
                        raise_on_fault=raise_on_fault,
                    )
                stall_mm = float((rep_c.extra.get("contact_stall_mm") or {}).get(arm, 0.0))
                if stall_mm > 15.0:
                    last_tgt = (
                        ch_wps[-1]["T"][:3, 3]
                        if "T" in ch_wps[-1]
                        else np.asarray(ch_wps[-1]["xyz"], dtype=np.float64)
                    )
                    retreat_wp = _wp_entry(last_tgt + lift_d * n_hat, speed_scale=0.8)
                    rep_ret = self.move_to(
                        arm,
                        retreat_wp["T"] if "T" in retreat_wp else retreat_wp["xyz"],
                        frame=frame,
                        approach=approach,
                        yaw_rad=yaw_rad,
                        pitch_rad=pitch_rad,
                        align_axis=align_ax,
                        linear=True,
                        portal=False,
                        gentle=True,
                        capture_views=capture_views,
                        raise_on_fault=False,
                    )
                    total_steps += int(rep_ret.steps)
                    total_dispatches += int(rep_ret.dispatches)
                    shift_st = _try_recal_held()
                    extra_out = dict(rep_c.extra)
                    extra_out["pd_comp_mm"] = [round(float(v) * 1000.0, 2) for v in comp_vec]
                    extra_out["press_depth_mm"] = round(cur_press_d * 1000.0, 2)
                    if shift_st > 0.002:
                        extra_out["held_tip_recal_mm"] = round(shift_st * 1000.0, 2)
                    return self._finish_report(
                        CADActReport(
                            ok=False,
                            steps=total_steps,
                            dispatches=total_dispatches,
                            final_err_mm=rep_c.final_err_mm,
                            residual_err_mm=rep_c.residual_err_mm,
                            grasped=rep_ret.grasped,
                            settled=rep_ret.settled,
                            held_transition=rep_ret.held_transition,
                            advisory=rep_c.advisory,
                            planner_used=f"trace_surface_{arm}",
                            reason=f"trace_contact_stall ({stall_mm:.1f}mm)",
                            extra=extra_out,
                        ),
                        raise_on_fault=raise_on_fault,
                    )
                if stall_mm > 8.5 and cur_press_d > 0.0012:
                    # Moderate drag: ease normal press depth by 35% so held pen/eraser does not twist out of jaws
                    cur_press_d = max(0.0012, 0.65 * cur_press_d)
                if (not is_final) and (si == len(sub_chunks) - 1):
                    # At free-air inter-stroke boundary: re-zero held tool tip in 0 dispatches if it slipped
                    tip_recal_mm = max(tip_recal_mm, _try_recal_held() * 1000.0)

        snap_end = self.runtime.latest_snapshot()
        p_end_act = self.robot.fk(arm, self.robot.clamp_q(arm, snap_end.arms[arm].joints), offset_local=self._frame_offset(frame, arm, snap=snap_end))[:3, 3]
        p_last_cmd = (
            wps_all[-1]["T"][:3, 3]
            if "T" in wps_all[-1]
            else np.asarray(wps_all[-1]["xyz"], dtype=np.float64)
        )
        e_end_free = p_end_act - p_last_cmd
        if np.all(np.isfinite(e_end_free)) and float(np.linalg.norm(e_end_free)) <= 0.015:
            self._last_free_err[arm] = e_end_free.copy()
        end_n_lag = float(np.dot(e_end_free, n_hat))
        if self.perceive is not None:
            self.perceive.last_surface_path = [st.copy() for st in clean_strokes]
        report = CADActReport(
            ok=True,
            steps=total_steps,
            dispatches=total_dispatches,
            final_err_mm=last_rep.final_err_mm,
            residual_err_mm=last_rep.residual_err_mm,
            jaw_gap_m=last_rep.jaw_gap_m,
            grasped=last_rep.grasped,
            settled=last_rep.settled,
            held_transition=last_rep.held_transition,
            advisory=last_rep.advisory,
            planner_used=f"trace_surface_{arm}",
            extra={
                "num_strokes": len(clean_strokes),
                "pd_comp_mm": [round(float(v) * 1000.0, 2) for v in comp_vec],
                "press_depth_mm": round(cur_press_d * 1000.0, 2),
                "contact_speed_m_s": contact_speed_m_s,
                "end_normal_lag_mm": round(end_n_lag * 1000.0, 2),
                **probe_stats,
                **({"held_tip_recal_mm": round(tip_recal_mm, 2)} if tip_recal_mm > 2.0 else {}),
            },
        )
        if remaining:
            report.ok, report.reason = False, 'inspect_trial'
            report.extra['remaining_strokes_3d'] = [st.tolist() for st in remaining]
            note = ('TRIAL ONLY: lifted after a short test. Check the mark and tip. If aligned, '
                    'resume remaining_strokes_3d with trial=False and verified pressure.')
            report.advisory = '; '.join(filter(None, (note, report.advisory)))
        if is_held_frame:
            self._face_feedback(arm, snap0, snap_end, report)
        return self._finish_report(report)

    def wait(self, steps: int = 15, capture_views: bool = True, *, capture_history: bool | None = None) -> CADActReport:
        """Hold current robot pose smoothly for `steps` ticks (1 dispatch)."""
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        snap = self.runtime.latest_snapshot()
        is_rt, ats = self._substep_retiming(snap)
        if is_rt:
            H = max(2, min(_effective_max_ticks(snap, MAX_CHAIN_TICKS), int(round(max(1, int(steps)) / max(1.0, ats)))))
        else:
            H = max(5, min(_effective_max_ticks(snap, MAX_CHAIN_TICKS), int(steps)))
        after = self._submit_chunk(
            left_arm_traj=np.repeat(self._stationary_q("left", snap)[None, :], H, axis=0),
            right_arm_traj=np.repeat(self._stationary_q("right", snap)[None, :], H, axis=0),
            left_eff_traj=np.repeat(self._latched_eff("left", snap)[None, :], H, axis=0),
            right_eff_traj=np.repeat(self._latched_eff("right", snap)[None, :], H, axis=0),
            planner_used="wait",
            capture_views=capture_views,
            view_cams=("head",),
            capture_history=capture_history,
        )
        report = CADActReport(steps=H, dispatches=1, planner_used="wait")
        return self._finish_report(self._body_feedback(snap, after, report))

    def home(
        self,
        arms: tuple[str, ...] | str = ("left", "right"),
        *,
        grip: Any = None,
        hand: Any = None,
        capture_views: bool = True,
        capture_history: bool | None = None,
    ) -> CADActReport:
        """Return specified arm(s) back to episode step-0 neutral joint configuration in 1 dispatch."""
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADActionEngine")
        arm_set = {arms} if isinstance(arms, str) else set(arms)
        snap = self.runtime.latest_snapshot()
        q_cur = {a: (self._latched_q(a, snap) if a in arm_set else self._stationary_q(a, snap)) for a in ARMS}
        q_tgt = {a: (self._q_home.get(a, snap.arms[a].joints).copy() if a in arm_set else q_cur[a].copy()) for a in ARMS}
        seg_l = self._plan_segment_joints("left", q_cur["left"], self.robot.fk("left", q_tgt["left"]), q_tgt["left"]) if "left" in arm_set else q_cur["left"][None, :]
        seg_r = self._plan_segment_joints("right", q_cur["right"], self.robot.fk("right", q_tgt["right"]), q_tgt["right"]) if "right" in arm_set else q_cur["right"][None, :]
        move_len = max(seg_l.shape[0], seg_r.shape[0], MIN_MOVE_TICKS)

        seg_l = self._retime_waypoint(q_cur["left"], seg_l, move_len)
        seg_r = self._retime_waypoint(q_cur["right"], seg_r, move_len)
        tail = DEFAULT_SETTLE_TICKS
        H = move_len + tail
        arm_l = np.vstack([seg_l, np.repeat(q_tgt["left"][None, :], tail, axis=0)])
        arm_r = np.vstack([seg_r, np.repeat(q_tgt["right"][None, :], tail, axis=0)])

        eff_l_req = self._resolve_eff_target("left", snap, grip=grip if "left" in arm_set else None, hand=hand if "left" in arm_set else None)
        eff_r_req = self._resolve_eff_target("right", snap, grip=grip if "right" in arm_set else None, hand=hand if "right" in arm_set else None)
        eff_l = self._build_effector_traj("left", self._latched_eff("left", snap), eff_l_req, move_len, tail)[0][:H]
        eff_r = self._build_effector_traj("right", self._latched_eff("right", snap), eff_r_req, move_len, tail)[0][:H]

        after = self._submit_chunk(
            left_arm_traj=arm_l,
            right_arm_traj=arm_r,
            left_eff_traj=eff_l,
            right_eff_traj=eff_r,
            planner_used="home",
            capture_views=capture_views,
            view_cams=("head",),
            capture_history=capture_history,
        )
        report = CADActReport(steps=H, dispatches=1, planner_used="home")
        return self._finish_report(self._body_feedback(snap, after, report, targets={"left": eff_l_req, "right": eff_r_req}))
