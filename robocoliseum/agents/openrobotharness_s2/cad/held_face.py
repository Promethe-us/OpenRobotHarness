"""Track the visible back of a flat tool relative to the jaws, not the scene."""
from __future__ import annotations

import math
import numpy as np
from scipy.spatial.transform import Rotation

from .face_fit import fit_face


def held_face(robot, snap, arm, *, surface_normal=None):
    """Estimate an in-grasp plane. A hidden working face need not be parallel."""
    reject = dict(ok=False, steps=0, reason='no_broad_held_face')
    hand = snap.arms[arm]
    if robot.eff_dim != 1 or not 0 < hand.grip < 1:
        return reject
    name = arm + '_wrist'
    cam = robot.cameras_for(snap).get(name)
    depth = snap.depth(name)
    if cam is None or depth is None or depth.shape != (cam.height, cam.width):
        return reject
    gap = robot.gap_for_open_frac(hand.grip)
    stride = max(1, min(cam.height, cam.width) // 200)
    v, u = np.mgrid[:cam.height:stride, :cam.width:stride]
    # In the gripper frame keep only material well inside the jaws. A
    # vertical plane ahead of the tool must not become the tracked face.
    points = cam.unproject_pixels(u, v, depth, keep_invalid=True)
    local = ((points - hand.xyz) @ hand.grasp[:3, :3]).reshape(v.shape + (3,))
    f, j, b = np.moveaxis(local @ robot.R_canon, -1, 0)
    visible = (abs(j) < .4*gap) & (abs(f) < .7*gap) & (abs(b) < 2*gap)
    if visible.sum() < 80:
        return reject
    local[~visible] = np.nan
    # A small relief or a dark patch can break the center depth. Try
    # neighbouring seeds, requiring a broad connected face across the jaw.
    for lateral in (0., -.5, .5):
        d2 = np.where(visible, j*j + (b - lateral*gap)**2, np.inf)
        row, col = np.unravel_index(d2.argmin(), v.shape)
        face = fit_face(local, (col, row), normal_hint=robot.u_fwd)
        if not face['ok']:
            continue
        corners = np.asarray(face['corners'])
        if (np.ptp(corners @ robot.u_jaw) < .6*gap or np.ptp(corners @ robot.u_norm) < gap
                or face['visible_size_m'][1] < .5*gap or face['residual_mm'] > 1000*.04*gap):
            continue
        n = np.asarray(face['normal'])
        n /= np.linalg.norm(n)
        offset = float(n @ face['center_xyz']) / float(n @ robot.u_fwd)
        if abs(offset) >= .6*gap:
            continue
        plane_axes = np.column_stack((robot.u_norm, robot.u_jaw))
        slopes = -(n @ plane_axes) / (n @ robot.u_fwd)
        xy = corners @ plane_axes
        result = dict(ok=True, steps=0, normal_local=n.round(6).tolist(), back_mm=round(offset*1000, 2),
                      slopes=slopes.round(6).tolist(), bounds_m=[xy.min(0).tolist(), xy.max(0).tolist()],
                      visible_size_m=face['visible_size_m'], residual_mm=face['residual_mm'])
        if surface_normal is not None:
            target = -np.asarray(surface_normal, float).reshape(3)
            if not np.isfinite(target).all() or np.linalg.norm(target) < 1e-8:
                raise ValueError('need a finite nonzero outward normal')
            target /= np.linalg.norm(target)
            start = hand.grasp[:3, :3]
            axis = np.cross(start @ n, target)
            angle = math.atan2(np.linalg.norm(axis), (start @ n) @ target)
            result['misalignment_deg'] = round(math.degrees(angle), 2)
            if angle < math.pi/2:
                adjust = Rotation.from_rotvec(axis * (angle / max(np.linalg.norm(axis), 1e-10)))
                result['target_R'] = (adjust.as_matrix() @ start).tolist()
        return result
    return reject


def face_shift(before, after, gap, *, include_small=False):
    """Report material face changes only, with room for plane noise."""
    if not before['ok'] or not after['ok']:
        return None
    lo, hi = np.asarray(before['bounds_m'])
    lo2, hi2 = np.asarray(after['bounds_m'])
    span = np.minimum(hi, hi2) - np.maximum(lo, lo2)
    if span.min() <= 0:
        return None
    a, b = np.asarray(before['normal_local']), np.asarray(after['normal_local'])
    delta = after['back_mm'] - before['back_mm']
    theta = math.atan2(np.linalg.norm(np.cross(a, b)), a @ b)
    # Measure the effect of tilt across the shared visible footprint.
    delta_slope = np.asarray(before['slopes']) - np.asarray(after['slopes'])
    tilt_mm = 500 * (span @ abs(delta_slope))
    tolerance = max(1000*.08*gap, 4*math.hypot(before['residual_mm'], after['residual_mm']))
    if not include_small and max(abs(delta), tilt_mm) < tolerance:
        return None
    return dict(back_delta_mm=round(delta, 2), tilt_deg=round(math.degrees(theta), 2))
