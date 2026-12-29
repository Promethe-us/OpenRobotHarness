"""Check a projected contact path against visible changes on a stationary surface."""
from __future__ import annotations

import cv2
import numpy as np


def trace_gaps(camera, strokes, before, current, valid, origin, scale, *, bright=False, threshold=20):
    """Report long visibly unchanged stretches in the original surface coordinates.

    Use a strip across the path, not just its center pixel: thin guides move
    by fractions of a pixel and a dragged tip can mark beside the guide. Don't
    suggest retracing what is occluded or already marked off-center.
    """
    if isinstance(strokes, dict):
        strokes = strokes.get('polylines_3d', strokes.get('points_3d'))
    if strokes is None or not len(strokes):
        return None
    if np.asarray(strokes[0]).shape == (3,):
        strokes = [strokes]
    # Higher contrast against the background is positive for either polarity.
    sign = 1. if bright else -1.
    old = sign * before.astype(np.float32)
    change = sign * current.astype(np.float32) - old
    if not np.any(valid):
        return None
    bg = np.median(old[valid])
    bias = np.median(change[valid])
    noise = 1.4826 * np.median(np.abs(change[valid] - bias))
    gate = max(float(threshold), 4 * noise)
    offsets = np.arange(-4., 4.1, .5)
    gaps, summary = [], []
    for i, stroke in enumerate(strokes):
        path = np.asarray(stroke, dtype=float)
        if path.ndim != 2 or path.shape[1] != 3 or not np.isfinite(path).all():
            continue
        uv, z = camera.project(path)
        uv = uv * scale - origin
        for j, (a, b) in enumerate(zip(path, path[1:])):
            delta = uv[j+1] - uv[j]
            size = np.linalg.norm(delta)
            if min(z[j:j+2]) <= 0 or not 7 <= size <= 4096:
                continue
            normal = np.array([-delta[1], delta[0]]) / size
            t = np.linspace(0, 1, int(np.ceil(size)) + 1)
            xyz = a + t[:, None] * (b-a)
            line = camera.project(xyz)[0] * scale - origin
            coords = (line[:, None, :] + offsets[None, :, None] * normal).astype(np.float32)

            def profile(field):
                return cv2.remap(field, coords, None, cv2.INTER_LINEAR)

            clear = profile(valid.astype(np.float32)).min(axis=1) > .99
            strip = profile(old) - bg
            nearby = np.abs(offsets) <= 2
            guide = (strip[:, nearby].max(axis=1) > .5 * gate) & clear
            if guide.sum() < .6 * len(t):
                continue
            diff = profile(change) - bias
            # Motion of an existing edge creates adjacent positive and
            # negative lobes; require net contrast gain as well as a peak.
            gain = np.trapezoid(diff, offsets, axis=1)
            marked = (diff.max(axis=1) >= gate) & (gain > .5 * gate)
            missing = guide & ~marked
            # Reject isolated flicker. Never bridge an invalid strip or corner.
            edges = np.diff(np.r_[0, missing.astype(int), 0])
            for lo, hi in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                if hi - lo >= 5:
                    gaps.append((np.linalg.norm(xyz[hi-1]-xyz[lo]), np.round(xyz[[lo,hi-1]], 6).tolist()))
            summary.append([i, j, round(float(marked[guide].mean()), 2)])
    if not summary:
        return None
    gaps.sort(reverse=True)
    return {'visible_change_by_segment': summary[:24], 'unchanged_strokes_3d': [x[1] for x in gaps[:8]]}
