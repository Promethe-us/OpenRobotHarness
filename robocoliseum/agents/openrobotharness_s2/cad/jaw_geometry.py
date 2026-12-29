"""Measure parallel-jaw reach in wrist depth; project a linked pad for a requested opening."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares

_LOOP_META_CACHE: dict[tuple[str, str], tuple[int, int, int, int, int, np.ndarray, np.ndarray] | None] = {}
_KIN_SIG_CACHE: dict[tuple[str, str, str], tuple[bool, np.ndarray, np.ndarray, float]] = {}


def _joint_children(model, jid: int) -> list[int]:
    """Return child joint IDs across Pinocchio 2 and 3."""
    if hasattr(model, "children"):
        return [int(c) for c in model.children[int(jid)]]
    return [j for j in range(1, model.njoints) if int(model.parents[j]) == int(jid)]


def _resolve_loop_meta(robot, arm: str, jname: str, driver: int):
    """Parse and cache closed-loop 4-bar joint metadata from URDF once per (urdf_path, jname)."""
    key = (str(getattr(robot, "urdf_path", "")), jname)
    if key in _LOOP_META_CACHE:
        return _LOOP_META_CACHE[key]
    children = _joint_children(robot.model, driver)
    if len(children) != 1:
        _LOOP_META_CACHE[key] = None
        return None
    c3 = int(children[0])
    gc = _joint_children(robot.model, c3)
    if len(gc) != 1:
        _LOOP_META_CACHE[key] = None
        return None
    c4 = int(gc[0])
    urdf_path = getattr(robot, "urdf_path", None)
    if urdf_path is None:
        _LOOP_META_CACHE[key] = None
        return None
    try:
        root = ET.parse(urdf_path).getroot()
    except Exception:
        _LOOP_META_CACHE[key] = None
        return None
    joints_xml = {el.attrib["name"]: el for el in root.findall("joint") if "name" in el.attrib}
    j4_el = joints_xml.get(robot.model.names[c4])
    if j4_el is None or j4_el.find("child") is None:
        _LOOP_META_CACHE[key] = None
        return None
    l4_name = j4_el.find("child").attrib["link"]
    lp_match = None
    for lp in root.findall("loop_joint"):
        l1 = lp.find("link1")
        l2 = lp.find("link2")
        if l1 is None or l2 is None:
            continue
        if l2.attrib.get("link") == l4_name:
            lp_match = (
                l1.attrib["link"],
                np.fromstring(l1.attrib["xyz"], sep=" ", dtype=np.float64),
                np.fromstring(l2.attrib["xyz"], sep=" ", dtype=np.float64),
            )
            break
        if l1.attrib.get("link") == l4_name:
            lp_match = (
                l2.attrib["link"],
                np.fromstring(l2.attrib["xyz"], sep=" ", dtype=np.float64),
                np.fromstring(l1.attrib["xyz"], sep=" ", dtype=np.float64),
            )
            break
    if lp_match is None:
        _LOOP_META_CACHE[key] = None
        return None
    rocker_link, p_rocker_loc, p_pad_loc = lp_match
    j2_id = None
    for cand_jid in range(1, robot.model.njoints):
        jel = joints_xml.get(robot.model.names[cand_jid])
        if jel is not None and jel.find("child") is not None and jel.find("child").attrib.get("link") == rocker_link:
            j2_id = cand_jid
            break
    if (
        j2_id is None
        or not robot.model.existFrame(l4_name)
        or not robot.model.existFrame(rocker_link)
        or any(robot.model.joints[j].nq != 1 for j in (driver, c3, c4, j2_id))
    ):
        _LOOP_META_CACHE[key] = None
        return None
    meta = (
        c3,
        c4,
        int(j2_id),
        int(robot.model.getFrameId(l4_name)),
        int(robot.model.getFrameId(rocker_link)),
        p_rocker_loc,
        p_pad_loc,
    )
    _LOOP_META_CACHE[key] = meta
    return meta


def nominal_open_pad_reach(robot) -> float:
    """Nominal forward overhang from grasp_offset_xyz to tip_offset_xyz along u_fwd."""
    return max(
        0.012,
        float(
            (np.asarray(robot.tip_offset_xyz, dtype=np.float64) - np.asarray(robot.grasp_offset_xyz, dtype=np.float64))
            @ np.asarray(robot.u_fwd, dtype=np.float64)
        ),
    )


def _linear_jaw_pivot_fn(robot):
    """Linear jaw-axis kinematic fallback along u_jaw scaled by jaw_max_m."""
    if int(getattr(robot, "eff_dim", 0)) != 1 or float(getattr(robot, "jaw_max_m", 0.0)) <= 0.0:
        return None
    w_open = float(robot.cfg_spec.wire_open)
    w_closed = float(robot.cfg_spec.wire_closed)
    u_jaw = np.asarray(robot.u_jaw, dtype=np.float64)
    grasp_off = np.asarray(robot.grasp_offset_xyz, dtype=np.float64)
    zero = grasp_off + 0.5 * float(robot.jaw_max_m) * u_jaw
    closed = grasp_off.copy()
    span = float((zero - closed) @ u_jaw)
    if abs(span) < 1e-6:
        return None
    denom = w_open - w_closed

    def pivot(wire: float) -> np.ndarray:
        frac = float(np.clip((float(wire) - w_closed) / denom, 0.0, 1.0)) if abs(denom) > 1e-9 else 0.0
        return closed + frac * (zero - closed)

    return pivot, zero, closed, span


def _gripper_pivot_fn(robot, arm: str):
    """Build flange-frame linkage evaluator supporting prismatic, 4-bar crank, closed-loop, and multi-joint grippers."""
    if int(getattr(robot, "eff_dim", 0)) != 1:
        return None
    names = list((getattr(robot, "gripper_joint_names", {}) or {}).get(arm, ()))
    if len(names) < 1:
        return _linear_jaw_pivot_fn(robot)

    resolved: list[tuple[str, int]] = []
    for raw_jn in names:
        jn = str(raw_jn)
        if not robot.model.existJointName(jn) and jn.endswith("active_joint"):
            jn = jn.replace("active_joint", "inner_joint")
        if robot.model.existJointName(jn):
            jid = int(robot.model.getJointId(jn))
            if robot.model.joints[jid].nq == 1:
                resolved.append((jn, jid))
    if not resolved:
        return _linear_jaw_pivot_fn(robot)

    jname, driver = resolved[0]
    scale = float(robot.cfg_reg.get("gripper_scale", 1.0) or 1.0)
    offset = float(robot.cfg_reg.get("gripper_offset", 0.0) or 0.0)
    children = _joint_children(robot.model, driver)
    data = robot.model.createData()
    flange_id = robot.flange_frame_id[arm]
    driver_indices = [int(robot.model.joints[jid].idx_q) for _, jid in resolved]

    def _wire_to_urdf(wire: float) -> float:
        return float(wire) / scale + offset

    def _set_drivers(q: np.ndarray, wire: float) -> None:
        val = _wire_to_urdf(wire)
        for idx_j in driver_indices:
            q[idx_j] = val

    if len(children) == 0:
        is_loop = False

        def pivot(wire: float) -> np.ndarray:
            q = robot._q_ref.copy()
            _set_drivers(q, wire)
            pin.forwardKinematics(robot.model, data, q)
            pin.updateFramePlacements(robot.model, data)
            flange = data.oMf[flange_id]
            return flange.actInv(data.oMi[driver].translation)

    elif len(children) == 1 and len(_joint_children(robot.model, children[0])) == 0:
        is_loop = False
        c0 = int(children[0])

        def pivot(wire: float) -> np.ndarray:
            q = robot._q_ref.copy()
            _set_drivers(q, wire)
            pin.forwardKinematics(robot.model, data, q)
            pin.updateFramePlacements(robot.model, data)
            flange = data.oMf[flange_id]
            return flange.actInv(data.oMi[c0].translation)

    else:
        meta = _resolve_loop_meta(robot, arm, jname, driver)
        if meta is None:
            return _linear_jaw_pivot_fn(robot)
        is_loop = True
        c3, c4, j2_id, f4, f2, p_rocker_loc, p_pad_loc = meta
        idx_c3 = robot.model.joints[c3].idx_q
        idx_c4 = robot.model.joints[c4].idx_q
        idx_j2 = robot.model.joints[j2_id].idx_q
        se_pad = pin.SE3(np.eye(3), p_pad_loc)
        se_rocker = pin.SE3(np.eye(3), p_rocker_loc)

        def pivot(wire: float) -> np.ndarray:
            q1 = _wire_to_urdf(wire)
            q_base = robot._q_ref.copy()
            _set_drivers(q_base, wire)

            def res(x: np.ndarray) -> np.ndarray:
                q_base[idx_c3] = float(x[0])
                q_base[idx_c4] = float(x[1])
                q_base[idx_j2] = float(x[2])
                pin.forwardKinematics(robot.model, data, q_base)
                pin.updateFramePlacements(robot.model, data)
                t4 = data.oMf[f4].act(se_pad).translation
                t2 = data.oMf[f2].act(se_rocker).translation
                return np.concatenate([(t4 - t2) * 100.0, [float(x[0] + x[1] + q1)]])

            sol = least_squares(res, np.array([-q1, 0.0, q1], dtype=np.float64), max_nfev=30)
            q_base[idx_c3] = float(sol.x[0])
            q_base[idx_c4] = float(sol.x[1])
            q_base[idx_j2] = float(sol.x[2])
            pin.forwardKinematics(robot.model, data, q_base)
            pin.updateFramePlacements(robot.model, data)
            flange = data.oMf[flange_id]
            return flange.actInv(data.oMf[f4].translation)

    sig_key = (
        str(getattr(robot, "urdf_path", "")),
        str(robot.robot_config),
        arm,
        tuple(jn for jn, _ in resolved),
        float(robot.jaw_max_m),
    )
    cached = _KIN_SIG_CACHE.get(sig_key)
    if cached is not None:
        ok_sig, zero, closed, span = cached
        return (pivot, zero, closed, span) if ok_sig else _linear_jaw_pivot_fn(robot)

    zero = pivot(robot.cfg_spec.wire_open)
    closed = pivot(robot.cfg_spec.wire_closed)
    span = float((zero - closed) @ robot.u_jaw)
    if is_loop:
        ok_sig = bool(0.25 * robot.jaw_max_m <= abs(span) <= 0.65 * robot.jaw_max_m)
    else:
        ok_sig = bool(abs(abs(span) - 0.5 * robot.jaw_max_m) <= 0.08 * robot.jaw_max_m)
    _KIN_SIG_CACHE[sig_key] = (ok_sig, zero, closed, span)
    if not ok_sig:
        return _linear_jaw_pivot_fn(robot)
    return pivot, zero, closed, span


def open_pad_reach(robot, snap, arm: str) -> float | None:
    """Forward overhang from the grasp frame at full-open, with both pads visible."""
    state = snap.arms[arm]
    if robot.eff_dim != 1 or state.grip < 0.55:
        return None
    name = arm + "_wrist"
    depth = snap.depth(name)
    cam = robot.cameras_for(snap).get(name)
    if cam is None or depth is None or depth.shape != (cam.height, cam.width):
        return None

    width = float(robot.jaw_max_m)
    kin = _gripper_pivot_fn(robot, arm)
    adv_now = 0.0
    if kin is not None and getattr(state, "raw_effector", None) is not None and state.raw_effector.size >= 1:
        pivot, zero, _, _ = kin
        adv_now = float((pivot(float(state.raw_effector[0])) - zero) @ robot.u_fwd)

    # Pass 1: exact distal overhang check when wide open and fingers extend cleanly ahead of grasp frame.
    is_omni = "omnipicker" in str(getattr(robot, "robot_config", ""))
    pass1_min_grip = 0.88 if is_omni else 0.94
    asym_tol = 0.11 if is_omni else 0.05
    if state.grip >= pass1_min_grip:
        v, u = np.mgrid[: cam.height : 4, : cam.width : 4]
        local = (cam.unproject_pixels(u, v, depth) - state.xyz) @ state.grasp[:3, :3]
        if local.size:
            f, j, b = (local @ robot.R_canon).T
            half_w = 0.5 * float(state.grip) * width
            near = (abs(b) < 0.18 * width) & (f > 0) & (f < 0.60 * width)
            if np.count_nonzero(near & (abs(j) < 0.25 * width)) <= 10:
                lengths = []
                for sign in (-1, 1):
                    same = near & (abs(sign * j - half_w) < 0.17 * width)
                    if same.sum() < 32:
                        lengths = []
                        break
                    edge = float(np.percentile(f[same], 98))
                    if np.ptp(b[same]) < 0.10 * width or np.percentile(f[same], 5) > 0.3 * edge:
                        lengths = []
                        break
                    lengths.append(edge)
                if len(lengths) == 2 and abs(lengths[0] - lengths[1]) <= asym_tol * width:
                    return float(np.mean(lengths) - adv_now)

    # Pass 2: recessed finger-strip pass when grasp_offset_xyz sits near/ahead of open fingertips.
    v2, u2 = np.mgrid[: cam.height : 2, : cam.width : 2]
    local2 = (cam.unproject_pixels(u2, v2, depth) - state.xyz) @ state.grasp[:3, :3]
    if not local2.size:
        return None
    f2, j2, b2 = (local2 @ robot.R_canon).T
    f_lo = max(-0.045, float(robot.finger_base_x - (robot.grasp_offset_xyz @ robot.u_fwd)) + 0.008)
    half_exp = 0.5 * float(state.grip) * width
    near2 = (abs(b2) < 0.24 * width) & (f2 > f_lo) & (f2 < 0.60 * width)
    if np.count_nonzero(near2 & (abs(j2) < 0.45 * half_exp)) > 10:
        return None
    lengths2 = []
    for sign in (-1, 1):
        same2 = near2 & (abs(sign * j2 - half_exp) < 0.28 * half_exp + 0.006)
        if same2.sum() < 64:
            return None
        if np.ptp(b2[same2]) < 0.008 or np.ptp(f2[same2]) < 0.010:
            return None
        edge2 = float(np.median(np.sort(f2[same2])[-24:]))
        lengths2.append(edge2)
    if abs(lengths2[0] - lengths2[1]) > (0.11 if is_omni else 0.065) * width:
        return None
    return float(np.mean(lengths2) - adv_now)


def pad_projection(robot, arm: str, eff, open_reach: float, grasp: np.ndarray, *, source: str | None = None) -> dict | None:
    """Project parallel-jaw inner pad tips and forward arc advance for a requested opening."""
    kin = _gripper_pivot_fn(robot, arm)
    if kin is None:
        return None
    pivot, zero, closed, span = kin
    now = pivot(float(eff[0]))
    adv = float((now - zero) @ robot.u_fwd)
    reach = float(open_reach) + adv
    fraction = float(np.clip((now - closed) @ robot.u_jaw / span, 0.0, 1.0))
    shift = 0.5 * fraction * robot.jaw_max_m * robot.u_jaw
    tips = np.stack([reach * robot.u_fwd - shift, reach * robot.u_fwd + shift])
    points = grasp[:3, 3] + tips @ grasp[:3, :3].T
    out = dict(
        forward_mm=round(reach * 1000.0, 1),
        pad_advance_mm=round(adv * 1000.0, 1),
        inner_xyz=points.round(5).tolist(),
        min_inner_z=round(float(points[:, 2].min()), 5),
    )
    if source is not None:
        out["source"] = str(source)
    return out
