"""Inspect the visible end profiles of a slender object before grasping it."""
from __future__ import annotations

import cv2
import numpy as np


def end_profile(mask, *, occluders=None):
    """Compare end slopes in one isolated silhouette. Confirm from an oblique view.

    Supply a mask of nearby occluders if present. A straight-edged occluder
    cannot be distinguished from a sloping cut from a silhouette alone.
    The more oblique visible cut can suggest a leading end. Foreshortening,
    occlusion and perspective can imitate a bevel; this does not infer function.
    """
    src = np.asarray(mask)
    if src.ndim != 2:
        raise ValueError('provide a binary object mask')
    src = (src != 0).astype(np.uint8)
    if occluders is not None:
        other = np.asarray(occluders, bool)
        if other.shape != src.shape:
            raise ValueError('occluders must be a mask in the same image')
        if np.any(other & (cv2.dilate(src, np.ones((3, 3), np.uint8)) != 0)):
            return dict(ok=False, reason='possible_occlusion')
    v, u = np.nonzero(src)
    if (len(u) < 120 or u.min() == 0 or v.min() == 0 or u.max() == src.shape[1]-1
            or v.max() == src.shape[0]-1):
        return dict(ok=False, reason='need_complete_silhouette')
    patch = src[v.min():v.max()+1, u.min():u.max()+1]
    if cv2.connectedComponents(patch)[0] != 2:
        return dict(ok=False, reason='need_single_connected_object')
    p = np.column_stack((u, v)).astype(float)
    center = p.mean(axis=0)
    local = p - center
    _, axes = np.linalg.eigh(local.T @ local)
    along, across = (local @ axes).T[::-1]
    middle = abs(along) < .25*np.ptp(along)
    if middle.sum() < 60:
        return dict(ok=False, reason='insufficient_shaft_pixels')
    left, right = np.percentile(across[middle], [1,99])
    width = right - left
    length = np.ptp(along)
    if width < 10 or length < 4*width or len(p) < .6*length*width:
        return dict(ok=False, reason='need_resolved_slender_object')
    mid = (right+left)/2
    edges = np.linspace(-.36, .36, 8)*width + mid
    profiles = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        band = along[(across >= lo) & (across < hi)]
        if len(band) < .45*length*(hi-lo):
            return dict(ok=False, reason='interrupted_shaft')
        profiles.append([band.min(),band.max()])
    samples = .5*(edges[1:] + edges[:-1]) - mid
    # In an oblique view even a square cut on a round shaft has a curved
    # outline. Fit the symmetric bow separately from the antisymmetric slope.
    bow = np.sqrt(np.maximum(0., (.5*width)**2 - samples**2)) - .5*width
    design = np.column_stack([np.ones(len(samples)), samples, bow])
    positions, slopes, curvature = np.linalg.lstsq(design, profiles, rcond=None)[0]
    residuals = np.asarray(profiles) - design @ np.array([positions, slopes, curvature])
    if np.abs(residuals).max() > max(1.5, .045 * width):
        return dict(ok=False, reason='irregular_or_occluded_end')
    errors = np.linalg.norm(residuals, axis=0) / np.linalg.norm(samples)
    tips = center + positions[:,None] * axes[:,1] + mid * axes[:,0]
    scores = abs(slopes)
    index = int(scores.argmax())
    result = dict(ends_uv=tips.round(2).tolist(), obliquity_deg=np.rad2deg(np.arctan(scores)).round(2).tolist(),
                  width_px=round(float(width),2))
    if scores[index] > 1.5 or np.ptp(scores) < max(.15, 3/width, 1.5 * np.linalg.norm(errors)):
        return dict(result, ok=False, reason='end_shapes_ambiguous')
    return dict(result, ok=True, oblique_uv=result['ends_uv'][index], other_uv=result['ends_uv'][1-index],
                scope='projected silhouette only; verify both cuts from the side')
