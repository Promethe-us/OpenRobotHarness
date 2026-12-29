"""Short-horizon predictions from repeated, associated measurements in one static frame."""
from __future__ import annotations

import numpy as np


def predict_motion(samples, *, after_s=None, after_ticks=None, cam='head', co_moving=(),
                   clearance_m=None, timing_error_s=0., allow_two_sample: bool = False,
                   min_samples: int = 3):
    """Predict a constant-velocity center after the LAST sample, never after model inference.

    samples: chronological (snapshot, xyz) pairs for ONE object and a fixed base.
    Include several distinct action lengths, preferably in a single cell. When both
    horizons are given, compare the two clocks on held-out observations first.
    co_moving: optional list of separate tracks from this episode of objects
    on the same moving support. Never concatenate unrelated positions.
    With clearance_m, a longer, independently verified track can support a
    short extension beyond the current observation span. Include estimated
    timing_error_s for a time-based intercept, including planning jitter.
    """
    if (clearance_m is not None and (not np.isfinite(clearance_m) or clearance_m <= 0)
            or not np.isfinite(timing_error_s) or timing_error_s < 0):
        return dict(ok=False, reason='invalid_motion_tolerance')
    eff_min = 2 if (allow_two_sample or int(min_samples) == 2) else max(3, int(min_samples))
    rows = list(samples)[-12:]
    if len(rows) < eff_min:
        return dict(ok=False, reason='need_two_samples' if eff_min == 2 else 'need_three_samples')
    snaps, points = zip(*rows)
    xyz = np.asarray(points, dtype=float)
    if xyz.shape != (len(rows), 3) or not np.isfinite(xyz).all():
        return dict(ok=False, reason='need_finite_xyz')
    steps = np.asarray([s.step for s in snaps], float)
    clocks = {}
    if np.all(np.diff(steps) > 0):
        clocks['ticks'] = (steps - steps[-1], after_ticks)
    stamps = [s.timestamps.get(cam, s.timestamps.get('states')) for s in snaps]
    ts = None
    if all(isinstance(t, (int, np.integer)) for t in stamps):
        ts = np.array([int(t) - int(stamps[-1]) for t in stamps], float) * 1e-9
        if np.all(np.diff(ts) > 0):
            clocks['seconds'] = (ts, after_s)
    if not clocks:
        return dict(ok=False, reason='non_increasing_samples')
    if len(rows) == 2:
        if 'ticks' in clocks and float(steps[-1] - steps[0]) < 3.0:
            return dict(ok=False, reason='two_sample_span_too_short')
        if 'seconds' in clocks and ts is not None and float(ts[-1] - ts[0]) <= 0.05:
            return dict(ok=False, reason='two_sample_span_too_short')
    def fit(t, p):
        # Median of pairwise secants limits the effect of a single bad box.
        i, j = np.triu_indices(len(t), 1)
        v = np.median((p[j] - p[i]) / (t[j] - t[i])[:, None], axis=0)
        return v, np.median(p - t[:, None] * v, axis=0)

    # Compare the fitted velocity with displacements on other parts of the
    # same moving support. Different origins, never a jump between tracks.
    references = []
    independent = []
    for track in co_moving:
        track = list(track)[-12:]
        if len(track) < 2:
            continue
        poses, coords = zip(*track)
        coords = np.asarray(coords, float)
        if coords.shape != (len(track), 3) or not np.isfinite(coords).all():
            return dict(ok=False, reason='invalid_reference_track')
        ticks = np.asarray([s.step for s in poses], float)
        stamps = [s.timestamps.get(cam, s.timestamps.get('states')) for s in poses]
        if not all(isinstance(t, (int, np.integer)) for t in stamps):
            continue
        times = np.asarray([int(t)-int(stamps[0]) for t in stamps], float)*1e-9
        if (np.all(np.diff(times)>0) and np.all(np.diff(ticks)>0)
                and ticks[-1] <= steps[-1]):
            references.append((coords[-1]-coords[0], {'seconds':times[-1], 'ticks':ticks[-1]-ticks[0]}))
            if 'seconds' in clocks and len(track) >= 3 and ticks[-1] < steps[0] and stamps[-1] < snaps[0].timestamps.get(
                    cam, snaps[0].timestamps.get('states', 0)):
                independent.append((coords, {'seconds': times, 'ticks': ticks - ticks[0]}))

    models = {}
    for unit, (t, horizon) in clocks.items():
        # Predict each new sample from earlier samples; variable intervals
        # distinguish a wall-time drift from a per-command displacement.
        residuals = []
        for k in range(2, len(rows)):
            v, c = fit(t[:k], xyz[:k])
            residuals.append(float(np.linalg.norm(c + t[k] * v - xyz[k])))
        velocity, origin = fit(t, xyz)
        if references:
            # The same motion must explain both the recent samples and
            # displacements from different-duration observation intervals.
            consistency = [np.linalg.norm(dx - velocity * dt[unit]) for dx, dt in references]
            residuals.append(max(consistency))
        err_val = float(np.sqrt(np.mean(np.square(residuals)))) if residuals else 0.002
        models[unit] = (err_val, velocity, origin, horizon)
    if len(rows) == 2:
        winner = min(models, key=lambda name: (models[name][0], 0 if models[name][3] is not None else 1))
    else:
        winner = min(models, key=lambda name: models[name][0])
    error, velocity, origin, horizon = models[winner]
    out = dict(ok=False, clock=winner, velocity=velocity.round(7).tolist(),
               prediction_rmse_mm={name: round(v[0] * 1000, 2) for name, v in models.items()})
    if len(rows) == 2:
        out['two_sample'] = True
    if references:
        out['reference_tracks'] = len(references)
        for dx, dt in references:
            if np.linalg.norm(dx - velocity * dt[winner]) > max(.006, .12*np.linalg.norm(dx)):
                return {**out, 'reason': 'reference_velocity_mismatch'}
    duration = -clocks[winner][0][0]
    out['observed_span'] = round(float(duration), 5)
    speed = float(np.linalg.norm(velocity))
    cutoff = max(0.003, 0.08 * speed * duration)
    if error > cutoff or np.linalg.norm(origin - xyz[-1]) > cutoff:
        return {**out, 'reason': 'motion_inconsistent_or_identity_changed'}
    if horizon is None:
        return {**out, 'reason': f'supply_horizon_in_{winner}'}
    if not np.isfinite(horizon) or horizon < 0:
        return {**out, 'reason': 'invalid_horizon'}
    # Use earlier motion to bound a projection, never to assign the new
    # object's position. Reject non-uniform motion even if endpoints agree.
    projection_error = error + (speed * timing_error_s if winner == 'seconds' else 0.)
    if horizon > duration:
        out['extra_span_needed'] = round(float(horizon-duration), 5)
        support = []
        if clearance_m is not None and horizon <= 2 * duration:
            for coords, axes in independent:
                stamp = axes[winner]
                if stamp[-1] < horizon:
                    continue
                prior_v, prior_c = fit(stamp, coords)
                residual = np.linalg.norm(coords - prior_c - stamp[:, None] * prior_v, axis=1)
                support.append(float(residual.max() + np.linalg.norm(prior_v - velocity) * horizon))
        if not support:
            return {**out, 'reason': 'horizon_outside_observed_duration'}
        projection_error += max(support)
        out['supporting_tracks'] = len(support)
    out['estimated_error_mm'] = round(float(1000 * projection_error), 2)
    if clearance_m is not None:
        if len(rows) == 2:
            if projection_error > 0.5 * float(clearance_m):
                return {**out, 'reason': 'prediction_exceeds_clearance'}
        elif projection_error >= clearance_m:
            return {**out, 'reason': 'prediction_exceeds_clearance'}
    target = origin + velocity * horizon
    for other, (err, v, c, dt) in models.items():
        if other == winner or dt is None or err > 1.5 * error + .001:
            continue
        if np.linalg.norm(target - (c + v * dt)) > max(.004, 2 * error):
            return {**out, 'reason': 'ambiguous_clock_vary_sample_intervals'}
    out.update(ok=True, predicted_xyz=target.round(6).tolist())
    return out


def measure_follow(start_pose, end_pose, point_before, point_after, *, axis=None, axis_after=None, noise_m=.002):
    """Compare measured landmark motion to a rigid carry at a stationary base.

    Optional axis treats a landmark as a line and ignores sliding along it, e.g.
    re-detecting a different portion of a long edge after a change of viewpoint.
    Only a geometric consistency measurement; neither force nor grip is inferred.
    """
    def direction(value):
        v = np.asarray(value, float).reshape(3)
        if not np.isfinite(v).all() or np.linalg.norm(v) < 1e-8:
            raise ValueError('invalid axis')
        return v / np.linalg.norm(v)

    a, b = (np.asarray(x, float).reshape(4, 4) for x in (start_pose, end_pose))
    source, dest = (np.asarray(x, float).reshape(3) for x in (point_before, point_after))
    if not np.isfinite([*a.flat, *b.flat, *source, *dest, noise_m]).all() or noise_m <= 0:
        return dict(ok=False, reason='invalid_observation')
    turn = b[:3, :3] @ a[:3, :3].T
    extra = {}
    if axis is not None:
        d = direction(axis)
        source = source + d * ((a[:3, 3] - source) @ d)
    elif axis_after is not None:
        raise ValueError('axis_after requires a starting axis')
    expected = b[:3, 3] + turn @ (source - a[:3, 3])
    move = expected - source
    observed = dest - source
    if axis is not None:
        following = turn @ d
        current = direction(axis_after) if axis_after is not None else following
        extra['axis_error_deg'] = round(float(np.rad2deg(np.arccos(np.clip(abs(current @ following),0,1)))),2) if axis_after is not None else None
        move -= current * (move @ current)
        observed -= current * (observed @ current)
    distance = float(np.linalg.norm(move))
    mismatch = float(np.linalg.norm(observed - move))
    out = dict(expected_mm=np.round(1000*move, 2).tolist(), observed_mm=np.round(1000*observed, 2).tolist(),
               mismatch_mm=round(mismatch*1000, 2), **extra)
    if distance < 3 * noise_m:
        return dict(**out, ok=False, reason='motion_too_small_for_noise')
    # The difference of two observed locations can include error from
    # both. With overlapping uncertainty balls a small motion is ambiguous.
    tol = 2 * noise_m
    moved = float(np.linalg.norm(observed)) > tol
    near = mismatch <= tol
    if near and moved:
        motion = 'consistent'
    elif near:
        motion = 'ambiguous'
    elif not moved:
        motion = 'stationary'
    else:
        motion = 'mismatch'
    return dict(**out, ok=True, landmark_motion=motion, follow_ratio=round(float(observed @ move)/distance**2, 3),
                scope='measured point only' if axis is None else 'measured line, axial slip unobserved')


def check_pivot(before, after, *, noise_m=.003):
    """Measure the turn of a rigid edge from two [pivot, far] XYZ pairs.

    Use corresponding points on the object, not on the hand. noise_m bounds
    the position error of each landmark. Only the swing of the observed edge
    is observable: this does not measure rotation around that edge.
    """
    x = np.asarray([before, after], dtype=float)
    if x.shape != (2, 2, 3) or not np.isfinite(x).all() or not np.isfinite(noise_m) or noise_m <= 0:
        return dict(ok=False, reason='need_two_pairs_of_finite_xyz')
    edges = x[:, 1] - x[:, 0]
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.min() <= 4 * noise_m:
        return dict(ok=False, reason='landmarks_too_close')
    if abs(lengths[1] - lengths[0]) > 4 * noise_m:
        return dict(ok=False, reason='landmark_separation_changed')
    directions = edges / lengths[:, None]
    swing = np.cross(*directions)
    sine = np.linalg.norm(swing)
    angle = np.arctan2(sine, directions[0] @ directions[1])
    # Either endpoint may err in any direction. A change below this
    # combined cone angle cannot be distinguished from translation alone.
    uncertainty = np.arcsin(2 * noise_m / lengths).sum()
    delta = x[1] - x[0]
    shifts = np.linalg.norm(delta, axis=1)
    turning = bool(angle > uncertainty)
    return dict(ok=True, turning=turning, angle_deg=round(float(np.degrees(angle)), 2),
                uncertainty_deg=round(float(np.degrees(uncertainty)), 2),
                swing_axis=(swing / sine).round(5).tolist() if turning and np.pi-angle > uncertainty else None,
                pivot_stationary=bool(shifts[0] <= 2 * noise_m),
                pivot_shift_mm=round(float(shifts[0] * 1000), 2),
                far_shift_mm=round(float(shifts[1] * 1000), 2),
                relative_delta_mm=((delta[1] - delta[0]) * 1000).round(2).tolist())


def edge_follow(before, after, uv, expected_px, masks, radius=8):
    """Measure motion of a visible material patch along a short projected pull."""
    import cv2

    point = np.asarray(uv, dtype=float).reshape(2)
    shift = np.asarray(expected_px, dtype=float).reshape(2)
    distance = np.linalg.norm(shift)
    r = int(radius)
    if not np.isfinite(point).all() or not 3 <= r <= 32:
        raise ValueError('provide a finite [u,v] and patch radius from 3 to 32 pixels')
    if not np.isfinite(distance) or distance < 5:
        return dict(ok=False, reason='projection_too_short')
    h, w = before.shape[:2]
    center = np.rint(point).astype(int)
    bound = np.array([w, h]) - 1 - r
    if before.shape != after.shape or np.any(center < r) or np.any(center > bound):
        return dict(ok=False, reason='point_out_of_view')
    x, y = center
    patch = before[y-r:y+r+1, x-r:x+r+1]
    if masks[0][y-r:y+r+1, x-r:x+r+1].any():
        return dict(ok=False, reason='source_occluded')
    if np.mean(np.std(patch, axis=(0, 1))) < 6:
        return dict(ok=False, reason='flat_source')

    # Allow transverse deformation, but reject repetitive structure along the pull.
    half = min(r, 2 + .15*distance)
    x0, y0 = np.maximum(r, np.floor(center + np.minimum(-.3*shift, 1.4*shift) - half)).astype(int)
    x1, y1 = np.minimum(bound, np.ceil(center + np.maximum(-.3*shift, 1.4*shift) + half)).astype(int)
    window = np.s_[y0-r:y1+r+1, x0-r:x1+r+1]
    scores = cv2.matchTemplate(after[window], patch, cv2.TM_CCOEFF_NORMED)
    yy, xx = np.mgrid[y0:y1+1, x0:x1+1]
    ux, uy = shift / distance
    along = (xx-x)*ux + (yy-y)*uy
    cross = (xx-x)*uy - (yy-y)*ux
    covered = cv2.dilate(masks[1][window].astype(np.uint8), np.ones((2*r+1, 2*r+1), np.uint8))
    visible = (covered[r:-r, r:-r] == 0) & (abs(cross) <= half) & (along >= -.3*distance) & (along <= 1.4*distance)
    # Never accept a static match solely because a moving patch would be hidden, or vice versa.
    if not all(np.any(visible & (abs(along-pos) < 2)) for pos in (0, distance)):
        return dict(ok=False, reason='search_occluded')
    scores[~visible] = -1
    row, col = np.unravel_index(np.argmax(scores), scores.shape)
    peak = float(scores[row, col])
    rivals = scores[visible & (abs(along - along[row, col]) > max(.4*distance, 3))]
    if (peak < .75 or not rivals.size or peak - np.max(rivals) < .08
            or not -.2 * distance <= along[row, col] <= 1.3 * distance):
        return dict(ok=False, reason='ambiguous_or_deformed', similarity=round(peak, 3))
    return dict(ok=True, uv_after=[int(xx[row, col]), int(yy[row, col])], similarity=round(peak, 3),
                expected_px=shift.round(2).tolist(), follow_ratio=round(float(along[row, col] / distance), 2))


def slide_window(footprint_xy, opening_xy, delta_xy, *, margin_m=0., coast_m=0.):
    """Check a proposed straight translation of a measured footprint, in metres.

    Supply the object's full outline (or enclosing points), ordered vertices
    INSIDE a convex receiving area and the proposed OBJECT displacement, all in
    one XY frame. Exclude any covered part of the opening. Reserve margin_m on
    all sides and coast_m along the travel direction after stopping. Assumes
    fixed orientation; remeasure after rotation or slip. No motion is issued.
    """
    shape, area, delta = (np.asarray(x, float) for x in (footprint_xy, opening_xy, delta_xy))
    if (any(x.ndim != 2 or x.shape[1] != 2 or len(x) < 3 or not np.isfinite(x).all()
            for x in (shape, area)) or delta.shape != (2,) or not np.isfinite(delta).all()
            or not np.isfinite([margin_m, coast_m]).all() or min(margin_m, coast_m) < 0
            or np.linalg.norm(delta) < 1e-9):
        return dict(ok=False, reason='invalid_geometry')
    if any(np.linalg.matrix_rank(x - x.mean(axis=0), tol=1e-9) < 2 for x in (shape, area)):
        return dict(ok=False, reason='need_full_outline')
    edges = np.roll(area, -1, axis=0) - area
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.min() < 1e-9:
        return dict(ok=False, reason='repeated_vertex')
    inward = np.column_stack([-edges[:, 1], edges[:, 0]]) / lengths[:, None]
    if np.sum(inward * (area - area.mean(axis=0))) > 0:
        inward = -inward
    limits = np.sum(inward * area, axis=1)
    if (inward @ area.T - limits[:, None]).min() < -1e-9:
        return dict(ok=False, reason='need_ordered_convex_area')

    # Each wall supplies one linear constraint on travel. On the far side
    # check the full coast as well; the worst case on the near side is zero.
    travel = np.linalg.norm(delta)
    direction = delta / travel
    rate = inward @ direction
    slack = (inward @ shape.T).min(axis=1) - limits - margin_m + coast_m * np.minimum(rate, 0.)
    out = dict(ok=False, proposed_margin_m=float((slack + travel * rate).min()))
    rising, falling = rate > 1e-10, rate < -1e-10
    if not rising.any() or not falling.any() or np.any((~rising & ~falling) & (slack < -1e-9)):
        return dict(out, reason='lateral_overlap')
    lo = max(0., float(np.max(-slack[rising] / rate[rising])))
    hi = float(np.min(-slack[falling] / rate[falling]))
    if hi < lo - 1e-9:
        return dict(out, reason='no_forward_fit')
    out.update(entry_m=lo, exit_m=max(lo, hi), entry_delta_xy=(direction * lo).tolist())
    if travel < lo - 1e-9 or travel > hi + 1e-9:
        return dict(out, reason='short' if travel < lo else 'overshoot')
    return dict(out, ok=True)


def drop_clearance(rim_xy, center_xy, radius_m, *, margin_m=0., alternate_rims=()):
    """Check one vertical passage against ordered, possibly concave inner outlines.

    Use XY in the same level frame. Bound the full projected load by a disk.
    Supply alternative measured rims for uncertain depth or deformation. A
    positive margin only clears the opening, not the fingers or interior.
    """
    import cv2

    center = np.asarray(center_xy, float)
    if (center.shape != (2,) or not np.isfinite(center).all() or
            not np.isfinite([radius_m, margin_m]).all() or radius_m <= 0 or margin_m < 0):
        return dict(ok=False, reason='invalid_footprint')
    contours = []
    for rim in (rim_xy, *alternate_rims):
        p = np.asarray(rim, float)
        if p.ndim != 2 or p.shape[1] != 2 or not 3 <= len(p) <= 256 or not np.isfinite(p).all():
            return dict(ok=False, reason='need_ordered_inner_outline')
        p = p - center
        d = np.roll(p, -1, axis=0) - p
        if np.min(np.linalg.norm(d, axis=1)) < 1e-8 or np.linalg.matrix_rank(d, tol=1e-8) < 2:
            return dict(ok=False, reason='degenerate_rim')
        # A convex hull would fill folds in a soft rim. Reject ambiguous
        # crossings instead of inventing a free region between the edges.
        i, j = np.triu_indices(len(p), k=2)
        i, j = i[(j-i) < len(p)-1], j[(j-i) < len(p)-1]
        def side(a, b):
            return a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]
        ab = p[j] - p[i]
        intersects = ((side(d[i], ab) * side(d[i], ab+d[j]) <= 0) &
                      (side(d[j], -ab) * side(d[j], d[i]-ab) <= 0))
        low, high = np.minimum(p, p+d), np.maximum(p, p+d)
        overlap = (np.maximum(low[i], low[j]) <= np.minimum(high[i], high[j])).all(axis=1)
        if np.any(intersects & overlap):
            return dict(ok=False, reason='crossing_rim')
        contours.append(p.astype(np.float32))

    def clearance(delta):
        return min(cv2.pointPolygonTest(c, tuple(delta), True) for c in contours) - radius_m - margin_m

    best = np.zeros(2)
    initial = score = clearance(best)
    lo = np.max([c.min(axis=0) for c in contours], axis=0).astype(float)
    hi = np.min([c.max(axis=0) for c in contours], axis=0).astype(float)
    if np.all(hi > lo):
        # Search supplies a candidate, not a proof of infeasibility. Every
        # reported offset is rechecked against the actual polygon edges.
        for _ in range(4):
            for x in np.linspace(lo[0], hi[0], 17):
                for y in np.linspace(lo[1], hi[1], 17):
                    gap = clearance((x, y))
                    if gap > score:
                        best, score = np.array([x, y]), gap
            step = (hi-lo) / 16
            lo, hi = best-step, best+step
    out = dict(ok=bool(initial > 0), clearance_m=initial, candidate_clearance_m=score)
    if score > 0:
        out.update(candidate_delta_xy=best.tolist(), candidate_xy=(center + best).tolist())
    else:
        out.update(reason='no_common_clear_candidate')
    return out
