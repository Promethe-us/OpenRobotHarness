"""Short, fixed-view movements of independently chosen image regions."""
from __future__ import annotations

import cv2
import numpy as np


def region_motion(before, after, regions, background, robot_masks):
    """Track visible features forward and backward, using a stationary reference."""
    if before.shape != after.shape or before.ndim != 3 or before.shape[2] != 3:
        return dict(ok=False, reason='need_matching_rgb_views')
    frames = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (before, after)]
    h, w = before.shape[:2]
    excluded = [cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0 for m in robot_masks]
    if not regions or not isinstance(regions, dict):
        raise ValueError('provide a dict of named regions')

    def select(region):
        arr = np.asarray(region)
        if arr.shape == (h, w):
            return arr.astype(bool), None
        if arr.shape == (2, h, w):
            return arr[0].astype(bool), arr[1].astype(bool)
        if arr.shape != (4,) or not np.isfinite(arr).all():
            raise ValueError('each region needs a box or image mask(s)')
        x, y, u, v = np.rint(arr).astype(int)
        if not (0 <= x < u <= w and 0 <= y < v <= h):
            raise ValueError('region outside image')
        mask = np.zeros((h, w), bool)
        mask[y:v, x:u] = True
        return mask, None

    def track(region):
        src, dst = select(region)
        allowed = (src & ~excluded[0]).astype(np.uint8)
        p = cv2.goodFeaturesToTrack(frames[0], 100, .001, 6, mask=allowed, blockSize=6)
        if p is None or len(p) < 4:
            return None
        params = dict(winSize=(17, 17), maxLevel=2)
        q, fwd, err = cv2.calcOpticalFlowPyrLK(frames[0], frames[1], p, None, **params)
        reverse, back, _ = cv2.calcOpticalFlowPyrLK(frames[1], frames[0], q, None, **params)
        valid = (fwd[:,0] > 0) & (back[:,0] > 0) & (err[:,0] < 13)
        valid &= np.linalg.norm((reverse-p)[:,0], axis=1) < 1.
        xy = q[:,0]
        valid &= np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1) & (xy < [w-.5, h-.5]).all(axis=1)
        ii = np.flatnonzero(valid)
        x, y = np.rint(xy[ii]).astype(int).T
        visible = ~excluded[1][y, x]
        if dst is not None:
            visible &= dst[y, x]
        indices = ii[visible]
        if len(indices) < 4 or len(indices) < .2 * len(p):
            return None
        return (q-p)[indices, 0].astype(float)

    reference = track(background)
    if reference is None:
        return dict(ok=False, reason='stationary_reference_untracked')
    shift = np.median(reference, axis=0)
    noise = float(np.percentile(np.linalg.norm(reference - shift, axis=1), 90))
    if np.linalg.norm(shift) > 1.5 or noise > 1.5:
        return dict(ok=False, reason='reference_moved_or_ambiguous')
    out = {}
    for label, region in regions.items():
        flow = track(region)
        if flow is None:
            out[label] = dict(ok=False, reason='region_untracked')
            continue
        flow -= shift
        magnitudes = np.linalg.norm(flow, axis=1)
        out[label] = dict(ok=True, tracked=len(flow), median_delta_px=np.median(flow, axis=0).round(2).tolist(),
                          median_motion_px=round(float(np.median(magnitudes)), 2),
                          moving_fraction=round(float(np.mean(magnitudes > max(1.5, 3 * noise))), 3))
    return dict(ok=all(item['ok'] for item in out.values()), regions=out, reference_noise_px=round(noise, 2),
                scope='visible image motion only; check depth to confirm lifting')
