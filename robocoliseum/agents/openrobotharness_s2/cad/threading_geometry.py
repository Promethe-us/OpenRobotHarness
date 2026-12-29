"""Clearance of a round shaft through a moving convex loop."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull


def _order_convex_2d(xy: np.ndarray, pts3: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Deduplicate, CCW-sort, and extract 2D convex hull vertices."""
    kept_xy: list[np.ndarray] = []
    kept_3d: list[np.ndarray] = []
    for p2, p3 in zip(xy, pts3):
        if all(float(np.linalg.norm(p2 - k)) > 1e-5 for k in kept_xy):
            kept_xy.append(p2)
            kept_3d.append(p3)
    if len(kept_xy) < 3:
        return None
    xy_u = np.asarray(kept_xy, dtype=float)
    p3_u = np.asarray(kept_3d, dtype=float)
    c = xy_u.mean(axis=0)
    angles = np.arctan2(xy_u[:, 1] - c[1], xy_u[:, 0] - c[0])
    order = np.argsort(angles)
    xy_s, p3_s = xy_u[order], p3_u[order]
    edges_s = np.roll(xy_s, -1, axis=0) - xy_s
    len_s = np.linalg.norm(edges_s, axis=1)
    if len_s.min() >= 1e-6:
        ins_s = np.column_stack([-edges_s[:, 1], edges_s[:, 0]]) / len_s[:, None]
        if np.sum(ins_s * xy_s) > 0:
            ins_s = -ins_s
        lim_s = np.sum(ins_s * xy_s, axis=1)
        if np.min(ins_s @ xy_s.T - lim_s[:, None]) >= -1e-7:
            return xy_s, p3_s
    try:
        hull = ConvexHull(xy_u)
        idx = hull.vertices
        if len(idx) >= 3:
            return xy_u[idx], p3_u[idx]
    except Exception:
        pass
    return None


def thread_loop(inner_xyz, tip_xyz, inward_axis, radius_m, thickness_m, *, margin_m=0.,
                depth_m=None, down=(0., 0., -1.), auto_order=False):
    """Find a line of maximum clearance and check engagement, in metres.

    In ONE frame supply ordered vertices of a convex polygon INSIDE the
    opening at its mid-plane, the shaft tip and axis pointing toward its root.
    thickness_m is full loop thickness normal to the plane. Use a fresh fit
    after any slip or tilt. Deltas translate the held loop at fixed orientation
    FROM THIS POSE. Realign only outside the shaft; check other obstacles,
    support length and jaw sweep separately. Negative clearance means overlap.
    ok means a path fits, NOT that the shaft has crossed. Approach and thread
    deltas are alternatives from the same initial pose, not cumulative.
    """
    def reject(reason, **extra):
        return dict(ok=False, reason=reason, **extra)

    pts = np.asarray(inner_xyz, float)
    tip, axis, gravity = [np.asarray(x, float) for x in (tip_xyz, inward_axis, down)]
    if (pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3 or not np.isfinite(pts).all()
            or any(x.shape != (3,) or not np.isfinite(x).all() for x in (tip, axis, gravity))
            or min(np.linalg.norm(axis), np.linalg.norm(gravity)) < 1e-8
            or not np.isfinite([radius_m, thickness_m, margin_m]).all()
            or min(thickness_m, margin_m) < 0 or radius_m <= 0):
        return reject('invalid_geometry')
    axis = axis / np.linalg.norm(axis)
    gravity = gravity / np.linalg.norm(gravity)
    origin = pts.mean(axis=0)
    _, scale, basis = np.linalg.svd(pts-origin, full_matrices=False)
    planar_tol = .22 if auto_order else .1
    if scale[1] < 1e-8 or scale[2] > planar_tol*scale[1]:
        return reject('need_planar_opening')
    n = basis[2]
    if n @ axis < 0:
        n = -n
    cosine = n @ axis
    if cosine < .05:
        return reject('shaft_parallel_to_opening')
    xy = (pts-origin) @ basis[:2].T
    edges = np.roll(xy, -1, axis=0) - xy
    lengths = np.linalg.norm(edges, axis=1)
    needs_order = lengths.min() < 1e-8
    if not needs_order:
        inside = np.column_stack([-edges[:, 1], edges[:, 0]]) / lengths[:, None]
        if np.sum(inside*xy) > 0:
            inside = -inside
        limits = np.sum(inside*xy, axis=1)
        needs_order = np.min(inside @ xy.T - limits[:, None]) < -1e-7
    convexified = False
    if needs_order:
        ordered = _order_convex_2d(xy, pts)
        if not auto_order:
            extra = dict(suggested_inner_xyz=ordered[1].round(6).tolist()) if ordered is not None else {}
            return reject('repeated_vertex' if lengths.min() < 1e-8 else 'need_ordered_convex_inner_polygon', **extra)
        if ordered is None:
            return reject('repeated_vertex' if lengths.min() < 1e-8 else 'need_ordered_convex_inner_polygon')
        xy, pts = ordered
        origin = pts.mean(axis=0)
        xy = (pts - origin) @ basis[:2].T
        edges = np.roll(xy, -1, axis=0) - xy
        lengths = np.linalg.norm(edges, axis=1)
        inside = np.column_stack([-edges[:, 1], edges[:, 0]]) / lengths[:, None]
        if np.sum(inside * xy) > 0:
            inside = -inside
        limits = np.sum(inside * xy, axis=1)
        convexified = True
    # A tilted shaft cuts an ellipse. Extrude it through both faces of the
    # opening, including the actual measured plate thickness along its normal.
    slope = (inside @ basis[:2] @ axis) / cosine
    support = radius_m*np.hypot(1., slope) + .5*thickness_m*abs(slope)
    bounds = limits + support
    opt = linprog([0., 0., -1.], A_ub=np.c_[-inside, np.ones(len(pts))], b_ub=-bounds,
                  bounds=(None, None), method='highs')
    if not opt.success:
        return reject('unresolved_aperture')
    best = opt.x[2]
    # Pick the middle of any flat optimum (long straight-sided opening).
    q = opt.x[:2]
    # A limiting wall has a nonzero dual weight. Slacks alone would also
    # select an end wall at the corner returned for a rectangular aperture.
    active = inside[np.argmin(opt.ineqlin.marginals)]
    tangent = np.array([-active[1], active[0]])
    rate = inside @ tangent
    residual = inside @ q - bounds - best
    if (rate > 1e-8).any() and (rate < -1e-8).any():
        lo = np.max(-residual[rate > 1e-8] / rate[rate > 1e-8])
        hi = np.min(-residual[rate < -1e-8] / rate[rate < -1e-8])
        q = q + .5*(lo+hi)*tangent
    center = origin + q @ basis[:2]
    depth = (origin-tip) @ n / cosine
    crossing = tip + axis*depth
    current = inside @ (basis[:2] @ (crossing-origin)) - bounds
    # Entire distal cap must clear the far face before lowering for support.
    minimum = (.5*thickness_m + radius_m*np.sqrt(max(0., 1.-cosine**2)) + margin_m) / cosine

    def point(x):
        return x.round(6).tolist()

    out = dict(ok=bool(best >= margin_m), center_xyz=point(center),
               best_clearance_m=float(best), current_clearance_m=float(current.min()),
               depth_m=float(depth), min_depth_m=float(minimum),
               align_delta_m=point(crossing-center),
               outside=bool(depth <= -minimum),
               crossed=bool(depth > minimum and current.min() >= margin_m))
    if convexified:
        out['convexified'] = True
    if best < margin_m:
        return dict(out, reason='insufficient_clearance')
    out['approach_delta_m'] = point(tip - minimum*axis - center)
    if depth_m is not None:
        if not np.isfinite(depth_m) or depth_m <= minimum:
            return dict(out, ok=False, reason='insufficient_target_depth')
        out['thread_delta_m'] = point(tip + depth_m*axis-center)
    if out['crossed']:
        # First support contact along gravity; a tilted shaft can also leave
        # the opening during descent, so check the remaining engagement.
        change = (gravity @ n) / cosine
        rate = inside @ basis[:2] @ (axis*change-gravity)
        closes = rate < -1e-8
        if closes.any():
            drop = np.min(-current[closes]/rate[closes])
            out['drop_to_touch_m'] = float(drop)
            out['retained_at_touch'] = bool(depth+drop*change >= minimum)
    return out


def hanging_poses(inner_xyz, tip_xyz, inward_axis, radius_m, thickness_m, grasp, *,
                  margin_m, depth_m, down, load_xyz=None, pads=None):
    """Rigid pose candidates in free space, not trajectories or IK guarantees.

    Align either opening normal to the shaft and hang the observed load as
    far below the grip as possible without changing that alignment. The pad
    check uses just two inner tips, not fingers, wrists or other obstacles.
    """
    pts, tip, axis, gravity, hand = (np.asarray(x, float) for x in (inner_xyz, tip_xyz, inward_axis, down, grasp))
    if (pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 3 or hand.shape != (4,4)
            or not np.isfinite(pts).all() or not np.isfinite(hand).all()
            or any(x.shape != (3,) or not np.isfinite(x).all() for x in (tip, axis, gravity))
            or min(np.linalg.norm(axis), np.linalg.norm(gravity)) < 1e-8):
        return dict(ok=False, reason='invalid_geometry')
    axis = axis / np.linalg.norm(axis)
    gravity = gravity / np.linalg.norm(gravity)
    origin = pts.mean(axis=0)
    n = np.linalg.svd(pts - origin, full_matrices=False)[2][-1]
    normal_fit = thread_loop(pts, origin, n, radius_m, thickness_m, margin_m=margin_m, depth_m=depth_m, auto_order=True)
    if not normal_fit['ok']:
        return dict(ok=False, reason=normal_fit['reason'])
    center = np.asarray(normal_fit['center_xyz'])
    mass = center if load_xyz is None else np.asarray(load_xyz, float)
    if mass.shape != (3,) or not np.isfinite(mass).all():
        return dict(ok=False, reason='invalid_load_point')
    grip = hand[:3, 3]
    offset = mass - grip
    lever = offset - (offset @ n)*n
    if np.linalg.norm(lever) <= margin_m + 1e-7 or np.linalg.norm(np.cross(axis, gravity)) < .05:
        return dict(ok=False, reason='unresolved_hanging_direction')

    def frame(direction, normal):
        first = direction - (direction @ normal)*normal
        first /= np.linalg.norm(first)
        return np.column_stack([first, np.cross(normal, first), normal])

    def tilt(v):
        return round(float(np.degrees(np.arccos(np.clip(v @ gravity / np.linalg.norm(v), -1., 1.)))), 2)

    aligned = []
    for target in (axis, -axis):
        rotation = frame(gravity, target) @ frame(offset, n).T
        outside = hand.copy()
        outside[:3, :3] = rotation @ hand[:3, :3]
        anchor = tip + rotation @ (grip - center)
        outside[:3, 3] = anchor - normal_fit['min_depth_m'] * axis
        candidate = dict(approach_T=outside.tolist(), tilt_deg=tilt(rotation @ offset),
                         turn_deg=round(float(np.rad2deg(np.arccos(np.clip((np.trace(rotation)-1)/2,-1.,1.)))), 2))
        if depth_m is not None:
            inside = outside.copy()
            inside[:3, 3] = anchor + depth_m * axis
            candidate['thread_T'] = inside.tolist()
        aligned.append(candidate)
    aligned.sort(key=lambda c: (c['tilt_deg'], c['turn_deg']))
    out = dict(ok=True, current_tilt_deg=tilt(offset), candidates=aligned,
               load_reference='observed' if load_xyz is not None else 'opening_center_proxy',
               scope='rotate well outside shaft; dry-plan and check finger and body clearance separately')
    if pads is not None:
        if isinstance(pads, dict):
            pads = list(pads.values())
        # For either alignment the shaft maps to the same infinite line in
        # hand coordinates. A roll around that line cannot cure interference.
        vectors = np.asarray(pads, dtype=float) - center
        radial = vectors - (vectors @ n)[:, None] * n
        gap = float(np.linalg.norm(radial, axis=1).min()) - radius_m
        out['inner_tip_clearance_m'] = gap
        if gap <= margin_m:
            out.update(ok=False, candidates=[], reason='pad_near_shaft_line_regrasp')
    return out
