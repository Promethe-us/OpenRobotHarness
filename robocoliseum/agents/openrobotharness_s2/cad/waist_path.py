"""Stationary-base path planning for a single rigidly held contact point."""
from __future__ import annotations

import math
import numpy as np


def plan_path(robot, snap, arm, waypoints, offset, tolerance_m, max_ticks, hz, waist_ticks):
    """Preserve all solved knots and cap the deviation of the contact point on every tick."""
    knots = list(waypoints)
    if not knots or not np.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError('need waypoints and a positive lateral tolerance')
    w = np.asarray(snap.waist, float)
    q = robot.clamp_q(arm, snap.arms[arm].joints)
    lo, hi = robot.waist_bounds
    if not len(w) or len(w) != len(lo) or not snap.allow_waist:
        return {'reason': 'waist_unavailable'}
    rates = robot.model.velocityLimit[robot.arm_v_idx[arm]]
    if not np.all(np.isfinite(rates) & (rates > 0)):
        return {'reason': 'arm_velocity_limits_unavailable'}
    pose = robot.fk(arm, q, offset, q_waist=w)
    arm_rows, waist_rows, knot_ticks = [], [], []
    peak_error = 0.
    for index, (waist, target) in enumerate(knots):
        w1 = np.asarray(waist, float).reshape(w.shape)
        if not np.all(np.isfinite(w1) & (w1 >= lo) & (w1 <= hi)):
            return dict(reason='waist_out_of_bounds', waypoint=index)
        goal = np.asarray(target, float)
        if goal.shape == (3,):
            xyz = goal
            goal = pose.copy()
            goal[:3, 3] = xyz
        if (goal.shape != (4, 4) or not np.isfinite(goal).all() or not np.allclose(goal[3], [0,0,0,1])
                or not np.allclose(goal[:3,:3].T @ goal[:3,:3], np.eye(3), atol=1e-5)
                or np.linalg.det(goal[:3,:3]) < 0):
            raise ValueError('targets must be XYZ or rigid transforms')
        q1, ok, err, angle = robot.solve_ik(arm, goal, q, offset_local=offset, q_waist=w1, refine=True)
        if (not ok or not np.isfinite([err, angle]).all() or err > tolerance_m or angle > .03
                or not np.all(np.isfinite(q1) & (q1 >= robot.q_min[arm]) & (q1 <= robot.q_max[arm]))):
            return dict(reason='arm_ik_outside_tolerance', waypoint=index, error_mm=round(1000 * err, 2))
        # Quintic peak derivative = 1.875. Keep the same loaded torso ramp
        # and the settling interval at every knot, even inside one dispatch.
        ticks = max(20, waist_ticks(float(np.max(np.abs(w1-w)))),
                    math.ceil(1.875 * hz * float(np.max(np.abs(q1-q) / rates))))
        total = (knot_ticks[-1] if knot_ticks else 0) + ticks + 12
        if total > max_ticks:
            return dict(reason='split_at_previous_waypoint', waypoint=index, required_ticks=total)
        u = np.arange(1, ticks+1, dtype=float) / ticks
        phase = np.pad(u**3 * (10 - 15*u + 6*u**2), (0, 12), mode='edge')[:, None]
        qs, ws = q + phase*(q1-q), w + phase*(w1-w)
        points = np.array([robot.fk(arm, qa, offset, q_waist=wa)[:3, 3] for qa, wa in zip(qs[:ticks], ws[:ticks])])
        origin = pose[:3, 3]
        vector = goal[:3, 3] - origin
        progress = ((points-origin) @ vector) / max(1e-15, float(vector @ vector))
        closest = origin + np.clip(progress, 0., 1.)[:, None] * vector
        drift = np.max(np.linalg.norm(points - closest, axis=1))
        backslide = np.max(np.maximum.accumulate(progress) - progress) * np.linalg.norm(vector)
        peak_error = max(peak_error, float(drift), float(backslide))
        if not np.isfinite(points).all() or peak_error > tolerance_m:
            return dict(reason='contact_path_excursion', waypoint=index, deviation_mm=round(1000*peak_error, 3))
        arm_rows.append(qs)
        waist_rows.append(ws)
        knot_ticks.append(total)
        q, w, pose = q1, w1, goal
    return dict(arm=np.vstack(arm_rows), waist=np.vstack(waist_rows), target=pose,
                metrics=dict(planned_steps=knot_ticks[-1], end_ticks=knot_ticks, deviation_mm=round(1000*peak_error, 3)))
