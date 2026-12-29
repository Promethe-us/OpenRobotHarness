"""Small relative strokes of an already engaged pair of fingers."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..core_hw.urdf_spec import WUJI_FINGER_SLICES


def plan_opposition(robot, arm, state, held, finger, delta_m, plane_normal=None, pivot_xyz=None):
    """Fit one step of coupled motion, keeping both distal phalanges at their measured depths."""
    name = str(finger).removesuffix('_tip')
    if name not in WUJI_FINGER_SLICES or name == 'thumb':
        raise ValueError('select a finger opposing the thumb')
    if not np.isfinite(delta_m) or delta_m == 0:
        raise ValueError('delta_m must be a nonzero signed change in span')
    ids = np.r_[WUJI_FINGER_SLICES['thumb'], WUJI_FINGER_SLICES[name]]
    pair = [0, ids[-1] // 4]
    initial = state.raw_effector.copy()
    q0 = initial[ids]

    def points(q):
        hand = initial.copy()
        hand[ids] = q
        return robot.finger_array(arm, state.joints, hand)[pair, -2:]

    P = points(q0)
    if not np.isfinite(P).all():
        raise ValueError('contact frames unavailable')
    center = P.mean(axis=1)
    n = (P[:, 1] - P[:, 0]).mean(axis=0) if plane_normal is None else np.asarray(plane_normal, dtype=float).reshape(3)
    norm = np.linalg.norm(n)
    if norm < 1e-6 or not np.isfinite(norm):
        raise ValueError('provide the motion plane normal')
    n = n / norm
    planar = np.eye(3) - np.outer(n, n)
    across = planar @ (center[1] - center[0])
    old_gap = float(np.linalg.norm(across))
    if old_gap < 1e-6:
        raise ValueError('invalid requested span')
    req_span = old_gap + float(delta_m)
    was_clipped = False
    eff_delta_m = float(delta_m)
    if pivot_xyz is None:
        eff_span = max(0.002, req_span)
        was_clipped = abs(eff_span - req_span) > 1e-6
        eff_delta_m = eff_span - old_gap
        step = (0.5 * eff_delta_m / old_gap) * across
        goal = P + np.stack([-step, step])[:, None, :]
    else:
        pivot = np.asarray(pivot_xyz, dtype=float).reshape(3)
        a, b = (center - pivot) @ planar
        ra, rb = np.linalg.norm(a), np.linalg.norm(b)
        if min(ra, rb) < 1e-6:
            eff_span = max(0.002, req_span)
            was_clipped = abs(eff_span - req_span) > 1e-6
            eff_delta_m = eff_span - old_gap
            step = (0.5 * eff_delta_m / old_gap) * across
            goal = P + np.stack([-step, step])[:, None, :]
        else:
            arc_lo = abs(ra - rb) + 1e-4
            arc_hi = max(arc_lo + 1e-4, ra + rb - 1e-4)
            eff_span = float(np.clip(req_span, arc_lo, arc_hi))
            was_clipped = abs(eff_span - req_span) > 1e-6
            eff_delta_m = eff_span - old_gap
            before = np.arctan2(n @ np.cross(a, b), a @ b)
            after = np.arccos(np.clip((ra*ra + rb*rb - eff_span**2) / (2*ra*rb), -1, 1))
            angle = (np.copysign(after, before) - before) / 2
            turns = Rotation.from_rotvec(np.stack([-angle*n, angle*n])).as_matrix()
            goal = pivot + (P - pivot) @ turns.transpose(0, 2, 1)

    def loss(q):
        diff = points(q) - goal
        return np.r_[diff.ravel(), (diff @ n).ravel(), 0.004 * (q - q0)]

    # finger_array rounds to 10 micrometres. Use finite differences above that resolution.
    lo, hi = (bound[ids] for bound in robot.hand_bounds[arm])
    def jac(q):
        eps = np.eye(len(q)) * 0.002
        right, left = np.minimum(hi, q + eps), np.maximum(lo, q - eps)
        return np.column_stack([(loss(h) - loss(l)) / (h[i] - l[i]) for i, (h, l) in enumerate(zip(right, left))])

    fit = least_squares(loss, np.clip(q0, lo, hi), bounds=(lo, hi), jac=jac, max_nfev=24)
    hand = held.copy()
    hand[ids] = fit.x
    def progress(x):
        p = x.mean(axis=1)
        return float(np.linalg.norm(planar @ (p[1] - p[0])) - old_gap)
    progress.clipped = bool(was_clipped)  # type: ignore[attr-defined]
    progress.effective_delta_m = float(eff_delta_m)  # type: ignore[attr-defined]
    return hand, pair, n, P, progress


def opposition_drift(start, end, normal, pivot=None):
    """Compare distal-segment centers in a fixed reference plane; thumb first."""
    before = np.mean(start, axis=1)
    after = np.mean(end, axis=1)
    normal = np.asarray(normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    depth = (after - before) @ normal
    result = {"normal_delta_mm": (1000 * depth).round(2).tolist()}
    if pivot is not None:
        planar = np.eye(3) - np.outer(normal, normal)
        a = (before - np.asarray(pivot).reshape(3)) @ planar
        b = (after - np.asarray(pivot).reshape(3)) @ planar
        radial = np.linalg.norm(b, axis=1) - np.linalg.norm(a, axis=1)
        result["radial_delta_mm"] = (1000 * radial).round(2).tolist()
    return result


def pad_contact(robot, arm, state, before, command, previous=None):
    """Track a resisted pad pair in wrist coordinates. Openness misses sideways pinches."""
    names = tuple(WUJI_FINGER_SLICES)
    measured = np.asarray(state.raw_effector, dtype=float)
    if measured.size != command.size or not np.isfinite(measured).all():
        return None
    unchanged = np.allclose(command, before, atol=1e-5)
    if unchanged and previous is None and np.max(np.abs(measured - command)) < .01:
        return None
    target = robot.finger_array(arm, state.joints, command)[:, -1] * 1000
    actual = robot.finger_array(arm, state.joints, measured)[:, -1] * 1000
    start = target if unchanged else robot.finger_array(arm, state.joints, before)[:, -1] * 1000
    best, strength = None, 0.
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pair = f'{names[i]}/{names[j]}'
            tracking = unchanged and previous is not None and previous['pair'] == pair
            axis = target[i] - target[j]
            span = np.linalg.norm(axis)
            if not np.isfinite(span) or span < 1e-6:
                continue
            axis /= span
            # A lateral squeeze needs a deliberate inward motion on both sides;
            # common rotation, a single blocked finger or spreading is insufficient.
            approach = ((start[i] - target[i]) @ axis, (target[j] - start[j]) @ axis)
            if not tracking and ((i and min(approach) < 1.) or sum(approach) < -1.):
                continue
            delta = actual[[i, j]] - target[[i, j]]
            outward = (delta @ axis) * [1., -1.]
            if not np.isfinite(outward).all():
                continue
            load = float(outward.sum())
            opposed = bool(min(outward) > 1. and load > 3.)
            if not tracking and (not opposed or load <= strength):
                continue
            transverse = np.linalg.norm(delta - np.outer(delta @ axis, axis), axis=1)
            if tracking and previous['shifted'] and max(abs(outward)) < 1.:
                return None
            shifted = tracking and (not opposed or max(transverse) > max(6., .2 * span))
            result = dict(pair=pair, outward_mm=outward.round(1).tolist(),
                          transverse_mm=transverse.round(1).tolist(), shifted=bool(shifted))
            if tracking:
                return result
            best, strength = result, load
    return best


def center_pinch(robot, arm, state, pair, start, path, slew):
    """Keep a loaded pad midpoint on its chord during a short in-place turn."""
    if len(path) < 2 or len(path) > 12:
        return path
    ids = [tuple(WUJI_FINGER_SLICES).index(name) for name in pair.split('/')]
    pads = robot.finger_array(arm, state.joints, state.raw_effector, local=True)[ids, -1]
    if not np.isfinite(pads).all():
        return path
    offset = pads.mean(axis=0)
    begin = robot.fk(arm, start, offset_local=offset)
    end = robot.fk(arm, path[-1], offset_local=offset)
    turn = Rotation.from_matrix(end[:3, :3] @ begin[:3, :3].T).as_rotvec()
    travel = end[:3, 3] - begin[:3, 3]
    if not .05 < np.linalg.norm(turn) < .6 or np.linalg.norm(travel) > np.linalg.norm(pads[0] - pads[1]) / 2:
        return path
    candidate = path.copy()
    for j, q in enumerate(path[:-1]):
        u = (j + 1) / len(path)
        pose = begin.copy()
        pose[:3, 3] += u * travel
        pose[:3, :3] = Rotation.from_rotvec(u * turn).as_matrix() @ begin[:3, :3]
        q_new, pe, re = robot._single_ik_solve(arm, pose, q, offset_local=offset, max_iters=8)
        if not (pe <= .001 and re <= .01 and np.max(np.abs(q_new - q)) <= slew / 2):
            return path
        candidate[j] = q_new
    if np.max(np.abs(np.diff(np.vstack([start, candidate]), axis=0))) > slew:
        return path
    return candidate
