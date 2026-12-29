"""Estimate the visible footprint of one connected planar surface in aligned depth."""
from __future__ import annotations

import cv2
import numpy as np


def _smooth_range(p, u, v, normal, tolerance):
    """Estimate local high-frequency noise; avoid smoothing crisp or sparse depth."""
    local = p[max(0, v-12):v+13, max(0, u-12):u+13] @ normal
    # A planar gradient cancels in the second difference. The three
    # independent noise terms (1,-2,1) have total variance 6 sigma².
    residuals = np.concatenate([np.diff(local, n=2, axis=k).ravel() for k in (0, 1)])
    residuals = residuals[np.isfinite(residuals)]
    if len(residuals) < 80:
        return p, tolerance, 0.
    sigma = float(np.median(abs(residuals)) / (np.sqrt(6.) * .67449))
    if sigma < .45 * tolerance:
        return p, tolerance, sigma
    invalid = ~np.isfinite(p).all(axis=2)
    clean = np.where(invalid[..., None], 1e3, p).astype(np.float32)
    clean = cv2.medianBlur(clean, 5)
    # A joint color distance treats XYZ discontinuities as boundaries.
    clean = cv2.bilateralFilter(clean, 9, 3*sigma, 2.3)
    clean[invalid | (clean[..., 0] > 500)] = np.nan
    return clean.astype(float), max(tolerance, .7*sigma), sigma


def fit_face(xyz_map, uv, normal_hint=(0, 0, 1), reference=None, *, tolerance_m=.002):
    """Seed inside a flat face, away from its edges. Distances are in base-frame meters.

    Returns the normal, tight visible rectangle, axes and edge midpoints. Use a
    prior unobstructed fit of the SAME face at similar orientation as reference
    for relative height; an occluded fit does not recover its hidden extents.
    """
    p = np.asarray(xyz_map, float)
    hint = np.asarray(normal_hint, float)
    if p.ndim != 3 or p.shape[2] != 3 or hint.shape != (3,) or not np.isfinite(hint).all() or np.linalg.norm(hint) < 1e-8:
        return dict(ok=False, reason='need_xyz_map_and_normal')
    hint = hint / np.linalg.norm(hint)
    h, w = p.shape[:2]
    u, v = np.rint(uv).astype(int)
    if not (0 <= u < w and 0 <= v < h) or not np.isfinite(p[v, u]).all():
        return dict(ok=False, reason='invalid_depth_at_seed')
    if not np.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError('tolerance_m must be positive')
    p, tolerance_m, sigma = _smooth_range(p, u, v, hint, tolerance_m)
    if not np.isfinite(p[v, u]).all():
        return dict(ok=False, reason='insufficient_neighbours')
    patch = p[max(v-3, 0):v+4, max(u-3, 0):u+4].reshape(-1, 3)
    patch = patch[np.isfinite(patch).all(axis=1)]
    if len(patch) < 12:
        return dict(ok=False, reason='sparse_seed')
    # A small patch can straddle a depth discontinuity. Keep only contiguous
    # pixels around the seed and refine the plane on expanding neighbourhoods.
    scale = np.nanmedian(np.linalg.norm(np.diff(patch, axis=0), axis=1))
    center = p[v, u]
    local = patch[np.linalg.norm(patch - center, axis=1) < max(4.5*scale, 2*tolerance_m)]
    if len(local) < 12:
        return dict(ok=False, reason='seed_near_discontinuity')
    normal = hint
    for radius in (12, 48, max(h, w)):
        centroid = np.mean(local, axis=0)
        _, vals, basis = np.linalg.svd(local - centroid, full_matrices=False)
        if vals[1] < 1e-6:
            return dict(ok=False, reason='insufficient_surface_area')
        if abs(basis[2] @ hint) > .80:
            normal = basis[2] * np.sign(basis[2] @ hint)
        offset = np.median(local @ normal)
        if abs(center @ normal - offset) > tolerance_m:
            return dict(ok=False, reason='seed_off_plane')
        x0, y0 = max(0, u-radius), max(0, v-radius)
        region = p[y0:v+radius+1, x0:u+radius+1]
        mask = (np.abs(region @ normal - offset) <= tolerance_m).astype('uint8')
        cv2.floodFill(mask, None, (int(u-x0), int(v-y0)), 2, flags=4)
        local = region[mask == 2]
        if len(local) < 20:
            return dict(ok=False, reason='surface_not_connected')
    # Use a minimum-area rectangle, not the mean of visible points. The latter
    # is biased toward closer surfaces under perspective projection.
    centroid = np.mean(local, axis=0)
    _, vals, basis = np.linalg.svd(local - centroid, full_matrices=False)
    if abs(basis[2] @ hint) < .80 or vals[2] > .12 * vals[1]:
        return dict(ok=False, reason='plane_normal_or_residual')
    normal = basis[2] * np.sign(basis[2] @ hint)
    plane = basis[:2]
    xy = ((local - centroid) @ plane.T).astype('float32')
    hull = cv2.convexHull(xy)
    corners = cv2.boxPoints(cv2.minAreaRect(hull)).astype(float) @ plane + centroid
    edges = np.diff(corners[:3], axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.min() < max(2 * scale, 5 * sigma):
        return dict(ok=False, reason='underresolved_extent')
    direction = edges[np.argmax(lengths)] / lengths.max()
    if direction[np.argmax(np.abs(direction))] < 0:
        direction = -direction
    transverse = np.cross(normal, direction)
    mid = corners.mean(axis=0)
    sizes = np.sort(lengths)[::-1]
    opposing = mid + np.array([[-.5], [.5]]) * transverse * sizes[1]
    out = dict(ok=True, noise_mm=round(sigma*1000, 2), center_xyz=mid.round(6).tolist(), normal=normal.round(6).tolist(),
               axis=direction.round(6).tolist(), visible_size_m=sizes.round(6).tolist(),
               side_midpoints=opposing.round(6).tolist(), corners=corners.round(6).tolist(),
               hull_fill=round(float(cv2.contourArea(hull) / np.prod(lengths)), 3), n_pixels=len(local),
               residual_mm=round(float(vals[2]) * 1000 / np.sqrt(len(local)), 3))
    if reference is not None:
        n0 = np.asarray(reference['normal'], float)
        tilt = np.arccos(np.clip(normal @ n0 / np.linalg.norm(n0), -1, 1))
        out['tilt_deg'] = round(float(np.degrees(tilt)), 2)
        out['visible_ratio'] = (sizes / reference['visible_size_m']).round(3).tolist()
        out['delta_z_m'] = round(float(mid[2] - reference['center_xyz'][2]), 5)
    return out
