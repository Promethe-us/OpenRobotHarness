"""Project a narrow marking in an arbitrary face into the robot frame."""
from __future__ import annotations

import cv2
import numpy as np


def fit_slot_3d(camera, rgb, box, surface_point, surface_normal, tip_xyz=None, *, reference=None):
    """Measure one isolated dark slit in an unobstructed bright planar patch.

    Box is inside the face surrounding the slit with a clear margin. Use a
    point ON THE FACE, not inside the recess. Axis is undirected. Normal is
    oriented toward camera; positive tip_standoff_mm means still outside.
    Compare reference angles only in the same base frame. A projected mark by
    itself is not evidence of insertion: use a separate measured tip_xyz.
    plane_gain is the lateral motion of the estimated center per unit error
    in the face offset, assuming a fixed normal and camera. across_gain is
    the component across the slit. Neither accounts for pixel or angle noise.
    """
    def reject(reason):
        return dict(ok=False, reason=reason)

    img = np.asarray(rgb)
    c = np.asarray(surface_point, float)
    n = np.asarray(surface_normal, float)
    bounds = np.asarray(box, float)
    if (c.shape != (3, ) or n.shape != (3, ) or bounds.shape != (4, )
            or not np.isfinite([*c, *n, *bounds]).all() or np.linalg.norm(n) < 1e-8):
        return reject('invalid_geometry')
    if img.ndim != 3 or img.shape[2] < 3 or img.dtype != np.uint8:
        return reject('need_uint8_rgb')
    x, y, r, b = np.rint(bounds).astype(int)
    if min(x, y) < 0 or r > img.shape[1] or b > img.shape[0] or min(r-x, b-y) < 6:
        return reject('need_clear_patch')
    gray = cv2.cvtColor(img[y:b, x:r, :3], cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    clipped = 0
    for k, (i, j, w, h, count) in enumerate(stats[1:], 1):
        if min(i, j) == 0 or i+w >= r-x or j+h >= b-y:
            clipped = max(clipped, int(count))
        elif count >= 8:
            candidates.append((count, k))
    candidates.sort(reverse=True)
    if not candidates:
        return reject('no_isolated_slit')
    # A larger dark component touching the patch boundary is likely to
    # be the intended feature. Do not substitute an isolated speck.
    if clipped >= candidates[0][0]:
        return reject('dominant_region_clipped: recenter or expand box')
    if len(candidates) > 1 and candidates[1][0] > .33*candidates[0][0]:
        return reject('ambiguous_slits')
    inside = labels == candidates[0][1]
    if np.median(gray[~inside]) - np.median(gray[inside]) < 15:
        return reject('weak_contrast')
    vs, us = np.nonzero(inside)
    uv = np.column_stack([us+x, vs+y])
    rays = camera.rays(uv)
    origin = camera.position
    n = n / np.linalg.norm(n)
    if (origin-c)@n < 0:
        n = -n
    cos = rays@n
    if (origin-c) @ n < 1e-8:
        return reject('invalid_face_plane')
    if not np.isfinite(cos).all() or np.any(cos > -.15):
        return reject('grazing_view')
    pts = origin + rays * (((c-origin)@n)/cos)[:, None]
    center = np.mean(pts, axis=0)
    _, s, V = np.linalg.svd(pts-center, full_matrices=False)
    if s[0] < 1.8*s[1] or s[1] < 1e-9:
        return reject('not_elongated')
    axis, side = V[:2]
    extent = np.ptp((pts-center) @ V[:2].T, axis=0)
    lateral_gain = np.mean(rays / cos[:, None], axis=0) - n
    out = dict(ok=True, center_xyz=center.round(6).tolist(), axis_3d=axis.round(5).tolist(),
               plane_gain=round(float(np.linalg.norm(lateral_gain)), 3),
               across_gain=round(abs(float(lateral_gain @ side)), 3),
               insertion_axis=(-n).round(5).tolist(), visible_size_m=extent.round(5).tolist(),
               center_uv=uv.mean(axis=0).round(2).tolist(), n_pixels=len(pts))
    if tip_xyz is not None:
        tip = np.asarray(tip_xyz, float)
        if tip.shape != (3, ) or not np.isfinite(tip).all():
            return reject('invalid_tip')
        gap = float((tip-center)@n)
        error = center-tip+gap*n
        out.update(tip_standoff_mm=round(1000*gap, 2),
                   lateral_correction_m=error.round(6).tolist(),
                   along_slot_mm=round(float(abs(error@axis))*1000, 2),
                   across_slot_mm=round(float(abs(error@side))*1000, 2))
    if reference is not None:
        if not isinstance(reference, dict):
            return reject('invalid_reference')
        prev = np.asarray(reference.get('axis_3d'), float)
        if prev.shape != (3, ) or not np.isfinite(prev).all() or np.linalg.norm(prev) < 1e-9:
            return reject('invalid_reference')
        prev = prev - (prev @ n)*n
        if np.linalg.norm(prev) < 1e-8:
            return reject('reference_normal_to_face')
        a = np.arctan2(n @ np.cross(prev, axis), prev @ axis)
        out['turn_deg'] = round(float((np.degrees(a)+90)%180-90), 2)
    return out
