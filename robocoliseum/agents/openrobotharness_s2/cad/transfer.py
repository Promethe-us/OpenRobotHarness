"""Rephase a free joint interpolation when its hand swings below both endpoints."""
from __future__ import annotations

import numpy as np


def level_transfer(robot, arm, measured, start, end, phases, hz):
    """Alter joint timing, preserving limits and endpoints. Returns None for an ordinary arc.

    Assumes the open hand is unchanged until arrival. This is not obstacle
    clearance; both the inter-arm and scene checks must still inspect the path.
    """
    delta = end - start
    if np.max(abs(delta)) < .7 or np.max(abs(measured.joints - start)) > .03:
        return None
    points = robot.finger_array(arm, start, measured.raw_effector, local=True).reshape(-1, 3)
    if not np.isfinite(points).all():
        return None
    points = np.vstack([points, np.zeros(3)])
    u = np.linspace(0., 1., 17)[:, None]

    def path(t, offset):
        # t+d*t*(1-t) is monotone on [0,1] for |d|<=1, so a shifted
        # joint never reverses direction or goes outside its endpoints.
        return start + (t + t*(1.-t)*offset) * delta

    def low(qs):
        z = np.array([robot.fk(arm, q)[2] for q in qs])
        return np.min(z[:, :3] @ points.T + z[:, 3:4], axis=1)

    initial = low(path(u, 0.))
    floor = min(initial[0], initial[-1])
    if initial.min() > floor - .025:
        return None
    offset = np.zeros_like(start)
    best = initial.min()
    for j in range(len(start)):
        if abs(delta[j]) < .05:
            continue
        candidate = offset.copy()
        for direction in (1., -1.):
            candidate[j] = direction
            margin = low(path(u, candidate)).min()
            if margin > best + .001:
                best, offset = margin, candidate.copy()
        if best > floor - .001:
            break
    if best < floor - .01:
        return None
    adjusted = path(phases[:, None], offset)
    # Resample the shifted path to respect the actual peak joint velocity.
    limits = robot.model.velocityLimit[robot.arm_v_idx[arm]]
    if not np.all(np.isfinite(limits) & (limits > 0)):
        return None
    peak = np.max(np.abs(np.diff(np.vstack((start, adjusted)), axis=0)) * hz / limits)
    n = int(np.ceil(len(adjusted)*max(1., float(peak))))
    if n > len(adjusted):
        t = np.linspace(0, len(adjusted), n+1)[1:]
        samples = np.vstack([start, adjusted])
        adjusted = np.column_stack([np.interp(t, np.arange(len(samples)), column) for column in samples.T])
    if low(adjusted).min() < floor - .01:
        return None
    return adjusted
