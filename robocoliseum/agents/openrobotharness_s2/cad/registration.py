"""Local agreement of two observations on a shared working plane."""
import numpy as np
from scipy.spatial import ConvexHull


def transfer_point(source_xy, target_xy, query_xy, *, check_pair, clearance_m, plane_error_m=0.):
    """Transfer one point between two local plane estimates by translation.

    Use corresponding stationary XY landmarks in the same metric plane axes.
    check_pair is an independently identified, distinctive (source,target)
    landmark excluded from fitting. Include the projected depth uncertainty in
    plane_error_m. The result is local to these two views, not a calibration.
    """
    src, dst, q, check = [np.asarray(v, dtype=float) for v in (source_xy, target_xy, query_xy, check_pair)]
    if (src.ndim != 2 or src.shape[1] != 2 or src.shape != dst.shape or len(src) < 3
            or q.shape != (2,) or check.shape != (2, 2)
            or not np.isfinite([*src.flat, *dst.flat, *q, *check.flat, clearance_m, plane_error_m]).all()
            or clearance_m <= 0 or plane_error_m < 0):
        return dict(ok=False, reason='need_three_correspondences_and_distinct_check')
    for points, anchor in zip((src, dst), check):
        if np.min(np.linalg.norm(points - anchor, axis=1)) <= clearance_m:
            return dict(ok=False, reason='check_not_independent')
        spread = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
        if spread[1] < max(.08 * spread[0], clearance_m):
            return dict(ok=False, reason='landmarks_too_narrow')
    delta = dst - src
    translation = delta.mean(axis=0)
    # Exact errors for predictions from all but one correspondence.
    leave_one = np.linalg.norm(delta - translation, axis=1) * len(src) / (len(src) - 1)
    check_error = float(np.linalg.norm(check[1] - check[0] - translation))
    err = float(max(check_error, leave_one.max()) + plane_error_m)
    report = dict(ok=False, max_loo_mm=round(float(1000 * leave_one.max()), 3),
                  check_mm=round(1000 * check_error, 3), estimated_error_mm=round(1000 * err, 3))
    if err >= clearance_m:
        return dict(report, reason='view_disagreement_exceeds_clearance')
    # A repeated pattern can shift every match (even the check pair) by
    # one pitch and still have tiny residuals. Reject the correspondence
    # if a different pairing already agrees without the proposed shift.
    a = np.vstack((src, check[0]))
    b = np.vstack((dst, check[1]))
    separations = np.linalg.norm(a[:, None] - b, axis=2)
    np.fill_diagonal(separations, np.inf)
    if np.linalg.norm(translation) > clearance_m and np.min(separations) <= clearance_m:
        return dict(report, reason='alternative_correspondence_nearby')
    boundary = ConvexHull(src).equations
    if np.max(boundary[:, :2] @ q + boundary[:, 2]) > 1e-9:
        return dict(report, reason='outside_observed_patch')
    return dict(report, ok=True, target_xy=(q + translation).tolist(),
                scope='local in-plane comparison only; verify depth separately')
