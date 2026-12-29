"""Cover measured planar marks with a parallel rectangular working face."""
from __future__ import annotations

import numpy as np


def surface_passes(points_xyz, normal, stroke_axis, size_m, *, margin_m, prior_rows=None, start_xyz=None):
    """Plan lines for a face center, using only one clear, unobstructed planar patch.

    Supply points on the marks, the plane normal, travel direction, and tool
    dimensions (along, across). margin_m is the minimum overlap on each edge.
    Convert centerlines to actual grasp poses using fresh tool calibration.
    prior_rows: optional earlier swept face-center endpoints in the SAME frame
    to identify persistent marks inside the nominal footprint. Not a contact
    sensor. Inspect clearance of all corners and dry-plan before executing.
    """
    p = np.asarray(points_xyz, float)
    size = np.asarray(size_m, float).reshape(2)
    n, x = (np.asarray(v, float).reshape(3) for v in (normal, stroke_axis))
    if (p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all()
            or not np.isfinite([*size, margin_m, *n, *x]).all() or np.linalg.norm(n) < 1e-9
            or margin_m < 0 or min(size) <= 2*margin_m):
        return dict(ok=False, reason='need_points_and_positive_effective_footprint')
    n = n / np.linalg.norm(n)
    x = x - np.dot(x, n) * n
    if np.linalg.norm(x) < 1e-9:
        return dict(ok=False, reason='stroke_direction_normal_to_plane')
    x /= np.linalg.norm(x)
    basis = np.column_stack([x, np.cross(n, x)])
    center = np.mean(p, axis=0)
    half = size/2 - margin_m
    if np.max(np.abs((p - center) @ n)) > .25*half.min():
        return dict(ok=False, reason='nonplanar_region_project_onto_measured_surface')
    uv = (p - center) @ basis
    extra = {}
    if prior_rows is not None:
        rows = np.asarray(prior_rows, float)
        if (rows.ndim != 3 or rows.shape[1:] != (2,3) or not len(rows) or not np.isfinite(rows).all()
                or np.max(abs((rows-center) @ n)) > .25*half.min()):
            return dict(ok=False, reason='prior_rows_not_on_current_plane')
        covered = np.zeros(len(p), bool)
        for a, b in (rows - center) @ basis:
            if abs(a[1] - b[1]) > .01 * half[1]:
                return dict(ok=False, reason='prior_stroke_direction_changed')
            covered |= ((abs(uv[:,1] - a[1]) <= half[1]+1e-9)
                        & (uv[:,0] >= min(a[0],b[0])-half[0]-1e-9)
                        & (uv[:,0] <= max(a[0],b[0])+half[0]+1e-9))
        extra['inside_prior_sweep'] = int(covered.sum())
        extra['outside_prior_sweep'] = int((~covered).sum())
    # On a single patch greedily cover the extreme remaining row, then
    # recenter within the slack. Alternate travel to reduce deadheading.
    start = center if start_xyz is None else np.asarray(start_xyz, float).reshape(3)
    if not np.isfinite(start).all():
        raise ValueError('need a finite starting point')
    at = (start - center) @ basis
    sign = -1 if at[1] > np.mean([uv[:,1].min(), uv[:,1].max()]) else 1
    ordered = uv[np.argsort(sign*uv[:,1])]
    lines = []
    while len(ordered):
        if len(lines) >= 128:
            return dict(ok=False, reason='split_into_local_patches')
        count = np.searchsorted(sign*ordered[:,1], sign*ordered[0,1] + 2*half[1] + 1e-9, side='right')
        row, ordered = ordered[:count], ordered[count:]
        y = .5 * (row[0,1] + row[-1,1])
        lo, hi = row[:,0].min(), row[:,0].max()
        inset = min(half[0], .5 * (hi-lo))
        first, last = np.array([lo + inset, y]), np.array([hi - inset, y])
        if at[0] > (lo+hi)/2:
            first, last = last, first
        lines.append(center + np.stack([first, last]) @ basis.T)
        at = last
    return dict(ok=True, rows_xyz=np.asarray(lines).tolist(), row_count=len(lines),
                effective_size_m=(2*half).tolist(), **extra)
