"""Measure a visible transverse edge or position mark along a straight scale."""
from __future__ import annotations

import cv2
import numpy as np


def read_gauge_2d(rgb, start_uv, end_uv, width_px, marks=None, *, feature="edge", reference=None):
    """Read along a gauge centerline, in native RGB pixels, at any image rotation.

    Draw start_uv -> end_uv *inside* the gauge, bracketing the expected reading.
    width_px is its full transverse width. Use a square-on view. Optional marks
    are (u, v, value) at labeled ticks; no units or object dimensions are assumed.
    feature='edge' detects an interface, 'line' a thin contrasting indicator.
    'fill' measures a contrasting, contiguous fill from start_uv (inside base)
    toward end_uv (top); width_px is full internal width. It requires an empty
    reference. Extend the window up to the mouth. inlet_band_px describes
    a changed band reaching from that end toward the surface. Check the
    movement of inlet_front_uv across frames; this is not a flow sensor.
    Inspect surface_rough/change_above/change_outside before using
    the apparent level. brightness_normalized means the empty background
    strongly affected the raw estimate; confirm against an independent view.
    A strong transverse reference edge near a candidate level can mimic
    a stable reading. Reframe and take a new reference before filling.
    neutral_change may indicate a shadow. No one frame establishes settling.
    An optional reference is the same camera's empty view at the same pose.
    Confidence measures visual consistency, not absolute calibration or settling.
    """
    out = dict(ok=False, confidence=0.0, value=None)

    def reject(reason):
        return {**out, 'reason': reason}

    img = np.asarray(rgb)
    if img.ndim != 3 or img.shape[2] < 3 or img.dtype != np.uint8:
        return reject('need_uint8_rgb')
    if feature not in ('edge', 'line', 'fill'):
        return reject('unknown_feature')
    a, b = np.asarray(start_uv, float), np.asarray(end_uv, float)
    if a.shape != (2,) or b.shape != (2,) or not np.isfinite([*a, *b, width_px]).all():
        return reject('invalid_window')
    length = float(np.linalg.norm(b - a))
    if length < 24 or width_px < 12:
        return reject('undersampled')
    h, w = img.shape[:2]
    if length > np.hypot(h, w) or width_px > np.hypot(h, w):
        return reject('window_clipped')
    axis = (b - a) / length
    side = np.array([-axis[1], axis[0]])
    # Preserve both flanks as negative controls: e.g. a table edge visible
    # through a transparent wall continues outside the measurement window.
    offsets = np.linspace(-0.8, 0.8, 101)
    uv = a + np.arange(int(length))[:, None, None] * axis + width_px * offsets[None, :, None] * side
    if np.any(uv < 0) or np.any(uv >= [w-1, h-1]):
        return reject('window_clipped')
    core = abs(offsets) < 0.31
    flanks = abs(offsets) > 0.60
    coords = uv.astype(np.float32)

    def sample(frame):
        patch = cv2.remap(frame[:, :, :3], coords, None, cv2.INTER_LINEAR)
        return cv2.GaussianBlur(patch.astype(np.float32), (5, 5), 1.0)

    strip = sample(img)
    empty = None
    if feature == 'fill' and reference is None:
        return reject('need_empty_reference')
    if reference is not None:
        ref = np.asarray(reference)
        if ref.shape != img.shape or ref.dtype != img.dtype:
            return reject('incompatible_reference')
        empty = sample(ref)
        strip -= empty
        if feature == 'fill':
            fit = _fill_profile(strip, offsets, width_px)
            if fit.get('reason') == 'contrast_sensitive_fill':
                # For transmission through a transparent wall the same fill
                # can attenuate a bright patch more than a dark patch. Try
                # fractional change, bounding the gain in deep shadows.
                brightness = np.sqrt(np.mean(empty**2, axis=2, keepdims=True))
                relative = strip * (128. / np.maximum(brightness, 64.))
                alt = _fill_profile(relative, offsets, width_px)
                if 'reason' not in alt:
                    alt['raw_range_px'] = fit['contrast_range_px']
                    alt['brightness_normalized'] = True
                    alt['change_outside'] |= fit['change_outside']
                    fit = alt
            if 'reason' not in fit:
                # A weak, nearly achromatic change can be a passing shadow.
                # Clear liquids can also be neutral: report, never veto it.
                patch = strip[:int(fit['position_px']), core]
                amplitude = np.linalg.norm(patch, axis=2)
                color = np.linalg.norm(patch - patch.mean(axis=2, keepdims=True), axis=2)
                row_tint = np.median(color / np.maximum(amplitude, 1.), axis=1)
                fit['neutral_change'] = bool(np.percentile(row_tint, 90) < .08)
            if fit.get('reason') != 'reference_misaligned':
                # Even if there is no connected fill yet, report a visible
                # incoming band before its leading edge reaches the bottom.
                front = _inlet_change(strip, offsets, width_px, fit.get('position_px', 0))
                if front is not None:
                    fit['inlet_band_px'] = int(len(strip) - front)
                    fit['inlet_front_uv'] = np.round(a + axis * front, 2).tolist()
                    fit['change_above'] = True
            boundary = _reference_step(empty[:, core], width_px, fit.get('position_px'))
            if boundary is not None:
                row, jump, coincident = boundary
                fit['reference_edge_uv'] = np.round(a + axis * row, 2).tolist()
                fit['background_step'] = round(jump, 1)
                if coincident:
                    # All columns can agree on the same table edge. Never
                    # use this to meter the remaining dose automatically.
                    fit.update(confidence=0., reason='level_near_reference_edge')
            out.update(fit)
            if 'reason' in out:
                return out
            return _calibrate(out, a, axis, marks, out['position_px'], out['spread_px'], out['confidence'])
        residual = np.mean(np.abs(strip), axis=2)
        if np.median(residual[:, flanks]) > 14:
            return reject('reference_misaligned')
        if np.max(np.median(residual[:, core], axis=1)) < 12:
            return reject('no_visible_change')

    r = max(2, round(0.04 * width_px))
    lo, hi = max(4*r, round(0.12 * width_px)), len(strip) - 3*r
    if hi <= lo:
        return reject('window_too_short')
    if feature == 'line':
        contrast = strip[r:-r] - 0.5 * (strip[2*r:] + strip[:-2*r])
    else:
        contrast = strip[2*r:] - strip[:-2*r]
    response = np.zeros(strip.shape[:2])
    response[r:-r] = np.sqrt(np.mean(contrast**2, axis=2))
    central = response[:, core]
    profile = np.median(central, axis=1)
    peak = lo + int(np.argmax(profile[lo:hi]))
    strength = float(profile[peak])
    noise = float(np.median(profile[lo:hi]))
    bg = float(np.max(np.median(response[peak-3*r:peak+3*r+1, flanks], axis=1)))
    out.update(contrast=round(strength, 2), background=round(bg, 2))
    if strength < max(22, 4*noise):
        return reject('weak_edge')
    if bg >= 0.55 * strength:
        return reject('background_edge')
    # Use per-column maxima, not a single central scanline. A narrow jet,
    # tilted surface or multiple unrelated edges will disagree across columns.
    peaks = lo + np.argmax(central[lo:hi], axis=0)
    p10, position, p90 = np.percentile(peaks, [10, 50, 90])
    spread = float(p90 - p10)
    out['spread_px'] = round(spread, 2)
    tolerance = max(4*r, 0.15 * width_px)
    if spread > tolerance or abs(position - peak) > tolerance:
        return reject('unstable_or_obstructed')
    other = profile[lo:hi].copy()
    other[np.abs(np.arange(lo, hi) - position) < tolerance] = 0
    if other.max() > 0.8 * strength:
        return reject('multiple_edges')
    if empty is not None:
        boundary = _reference_step(empty[:, core], width_px, position)
        if boundary is not None:
            row, jump, coincident = boundary
            out['reference_edge_uv'] = np.round(a + axis * row, 2).tolist()
            out['background_step'] = round(jump, 1)
            if coincident:
                return reject('level_near_reference_edge')
    agreement = max(0., 1. - 0.5 * spread / tolerance)
    confidence = min(1., strength / max(50., 7*noise)) * agreement * (1. - bg / strength)
    return _calibrate(out, a, axis, marks, position, spread, confidence)


def _calibrate(out, a, axis, marks, position, spread, confidence):
    def reject(reason):
        return {**out, 'reason': reason, 'confidence': 0.0}

    point = a + axis * position
    out.update(position_px=float(position), position_uv=np.round(point, 2).tolist())
    if marks is not None:
        ticks = np.asarray(marks, dtype=float)
        if ticks.ndim != 2 or ticks.shape[1] != 3 or len(ticks) < 2 or not np.isfinite(ticks).all():
            return reject('need_two_labeled_ticks')
        heights = (ticks[:, :2] - a) @ axis
        order = np.argsort(heights)
        heights, values = heights[order], ticks[order, 2]
        if np.min(np.diff(heights)) < 4 or not (np.all(np.diff(values)>0) or np.all(np.diff(values)<0)):
            return reject('ambiguous_ticks')
        if not heights[0] <= position <= heights[-1]:
            return reject('outside_labeled_range')
        i = int(np.clip(np.searchsorted(heights, position), 1, len(values)-1))
        slope = (values[i] - values[i-1]) / (heights[i] - heights[i-1])
        out['value'] = round(float(np.interp(position, heights, values)), 3)
        out['spread_units'] = round(float(abs(slope) * spread), 3)
    out.update(ok=True, confidence=round(float(confidence), 3))
    return out


def _fill_profile(strip, offsets, width_px):
    """Apparent fill from the base. A single frame cannot establish flow stopped."""
    flank_mask = abs(offsets) > .59
    core_mask = abs(offsets) < .39
    delta_raw = np.sqrt(np.mean(strip**2, axis=2))
    bg_raw = float(np.median(delta_raw[:, flank_mask]))
    if bg_raw > 16:
        return dict(reason='reference_misaligned')

    # Bounded row-wise flank median subtraction: remove localized stationary
    # horizontal table/shelf edges visible behind transparent vessels without
    # masking broad scene-wide background changes or one-sided flank streaks.
    flank_med = np.median(strip[:, flank_mask, :], axis=1, keepdims=True)
    flank_mag = np.sqrt(np.mean(flank_med[:, 0, :] ** 2, axis=1))
    med_l = np.median(strip[:, offsets < -0.59, :], axis=1)
    med_r = np.median(strip[:, offsets > 0.59, :], axis=1)
    asym_mag = np.sqrt(np.mean((med_l - med_r) ** 2, axis=1))
    step_rows = flank_mag > max(10.0, 2.5 * bg_raw)
    n_step = int(np.count_nonzero(step_rows))
    max_band_rows = max(12, int(round(0.30 * len(strip))))
    strip_eff = strip
    parallax_corrected = False
    if (
        0 < n_step <= max_band_rows
        and float(np.mean(delta_raw[:, flank_mask] > max(17.0, 3.0 * bg_raw))) <= 0.35
    ):
        strip_eff = strip.copy()
        strip_eff[step_rows] -= np.clip(flank_med[step_rows], -120.0, 120.0)
        parallax_corrected = bool(np.any(asym_mag[step_rows] > max(8.0, 2.0 * bg_raw)) or n_step > 0)

    delta = np.sqrt(np.mean(strip_eff**2, axis=2))
    center = delta[:, core_mask]
    outside = delta[:, flank_mask]
    bg = float(np.median(outside))
    if bg > 16:
        return dict(reason='reference_misaligned')
    contrast = float(np.max(np.median(center, axis=1)))
    threshold = max(17., 3*bg, .34 * contrast)
    outside_frac = np.mean(outside > threshold, axis=1)

    def streak(frac):
        return bool(len(frac) >= 3 and np.max(np.convolve(frac, np.ones(3)/3, 'valid')) > .10)

    out = dict(change_above=streak(np.mean(center > threshold, axis=1)),
               change_outside=streak(outside_frac))
    if parallax_corrected:
        out['parallax_corrected'] = True
        out['parallax_corrected_rows'] = n_step
    if contrast < max(25., 5*bg):
        return dict(out, reason='no_broad_visible_change')
    # Fit one contiguous prefix of changed pixels per column. Detached drops
    # must outweigh the intervening unchanged pixels. Clip glints and ticks.
    def prefix(cut, row_limit=None):
        c_sub = center if row_limit is None else center[:row_limit]
        support = np.clip((c_sub - cut) / (.65 * cut), -1., 1.)
        score = np.vstack([np.zeros((1, support.shape[1])), support.cumsum(axis=0)])
        return support, score.argmax(axis=0)

    support, heights = prefix(threshold)
    lo, pos, hi = np.percentile(heights, [15, 50, 85])
    if pos < 3 or np.mean(heights >= 3) < .65:
        return dict(out, reason='no_bottom_connected_change')
    if pos >= len(strip_eff) - 2:
        return dict(out, reason='scale_saturated')

    margin = max(3, round(width_px * .10))
    pool_limit = None
    if np.mean(support[:int(pos)] > 0) < .61:
        row_fill = np.mean(support > 0, axis=1)
        pos_bot = 0
        for r_i in range(len(row_fill)):
            if row_fill[r_i] >= 0.50:
                pos_bot = r_i + 1
            elif r_i >= 3 and (r_i + 1 >= len(row_fill) or row_fill[r_i + 1] < 0.50):
                break
        upper_slice = row_fill[pos_bot:int(pos)]
        narrow_upper = (
            upper_slice.size > 0
            and float(np.mean(upper_slice < 0.55)) >= 0.75
            and float(np.median(upper_slice)) < 0.45
        )
        if (
            pos_bot >= 3
            and pos_bot < int(pos)
            and float(np.mean(row_fill[:pos_bot])) >= 0.72
            and np.any(np.median(support[:min(pos_bot, margin)], axis=1) > 0)
            and narrow_upper
        ):
            pool_limit = min(len(strip_eff), pos_bot + max(2, round(width_px * .05)))
            _, heights = prefix(threshold, row_limit=pool_limit)
            lo, pos, hi = np.percentile(heights, [15, 50, 85])
            if pos < 3 or np.mean(heights >= 3) < .65:
                return dict(out, reason='interrupted_fill')
            if np.mean(support[:int(pos)] > 0) < .61:
                return dict(out, reason='interrupted_fill')
        else:
            return dict(out, reason='interrupted_fill')

    if np.mean(outside_frac[:int(pos)] > .65) > .5:
        return dict(out, reason='background_change')
    spread = float(hi - lo)
    # A long detached band can outweigh an unchanged base in the prefix
    # score. Allow a printed tick at the start, but not just a narrow jet.
    if not np.any(np.median(support[:min(int(pos), margin)], axis=1) > 0):
        return dict(out, reason='no_bottom_connected_change')
    # A dark background behind part of a transparent column can make all
    # scanlines agree on the wrong level. Perturb the relative threshold
    # without lowering the noise floor. Treat a large common shift as
    # ambiguous even when the nominal cross-column spread is small.
    levels = [float(np.median(prefix(max(17., 3*bg, threshold * k), row_limit=pool_limit)[1])) for k in (.75, 1.25)]
    low, high = min(pos, *levels), max(pos, *levels)
    out['contrast_range_px'] = [float(low), float(high)]
    if high - low > margin:
        return dict(out, reason='contrast_sensitive_fill', change_above=True)
    spread = max(spread, float(high - low))
    above = support[int(pos) + margin:] > 0
    out.update(position_px=float(pos), spread_px=round(spread, 2),
               contrast=round(contrast, 2), background=round(bg, 2),
               surface_rough=bool(spread > margin), change_above=streak(above.mean(axis=1)),
               confidence=round(float(np.mean(heights>=3) * min(1., contrast/65.) / (1+spread/margin)), 3))
    return out


def _inlet_change(strip, offsets, width_px, level):
    """Longest narrow change connected to the top, against an empty reference."""
    margin = max(3, round(.1 * width_px))
    lower = int(level) + margin
    if len(strip) - lower < margin:
        return None
    delta = np.sqrt(np.mean(strip[lower:] ** 2, axis=2))
    bg = float(np.median(delta[:, abs(offsets) > .59]))
    change = delta[:, abs(offsets) < .39] >= max(17., 3 * bg)
    # Exclude broad scene changes and thin isolated reflections. Bridge
    # small interruptions by tick marks and inspect the connected extent.
    change[np.mean(change, axis=1) > .8] = False
    mask = cv2.morphologyEx(change.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates = [int(y) for x, y, w, h, area in stats[1:]
                  if y + h >= len(mask) - 2 and h >= margin and area >= h * mask.shape[1] * .06]
    return lower + min(candidates) if candidates else None


def _reference_step(empty, width_px, level):
    """Measure a persistent background step across the gauge, not a thin tick."""
    window = max(3, int(round(.1 * width_px)))
    if len(empty) < 2 * window:
        return None
    # Compare mean colors on both sides at each row. Require agreement
    # across most central columns; narrow print or a reflection is local.
    sums = np.concatenate([np.zeros_like(empty[:1]), empty.cumsum(axis=0)])
    means = (sums[window:] - sums[:-window]) / window
    jump = np.sqrt(np.mean((means[window:] - means[:-window])**2, axis=2))
    strength = np.percentile(jump, 25, axis=1)
    rows = np.flatnonzero(strength > 32.) + window
    if not len(rows):
        return None
    if level is None:
        row = int(np.argmax(strength)) + window
        return row, float(strength[row-window]), False
    close = rows[abs(rows-level) <= max(4, window)]
    if len(close):
        row = int(close[np.argmax(strength[close-window])])
        return row, float(strength[row-window]), True
    return None
