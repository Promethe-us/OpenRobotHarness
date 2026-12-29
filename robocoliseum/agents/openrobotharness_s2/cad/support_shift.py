"""Observe large changes in a shared work plane in mobile base coordinates."""
from __future__ import annotations

import numpy as np


def broad_plane(points, scale):
    """Robust estimate of z = ax + by + c on a broad, nearly level patch."""
    if len(points) < 90 or scale <= 0:
        return None
    rng = np.random.default_rng(9)
    if len(points) > 2200:
        points = points[rng.choice(len(points), 2200, replace=False)]
    a, b, c = points[rng.integers(len(points), size=(3, 160))]
    n = np.cross(b-a, c-a)
    select = np.abs(n[:,2]) > np.maximum(.01*scale**2, .94 * np.linalg.norm(n, axis=1))
    if not select.any():
        return None
    norm = n[select] / n[select,2:]
    residual = np.einsum('ij,kj->ik', points, norm) - np.sum(norm*a[select], axis=1)
    tol = .012
    dist = residual[:, np.argmax((np.abs(residual)<tol).sum(0))]
    for _ in range(3):
        pts = points[np.abs(dist) < tol]
        if len(pts) < max(90, .18*len(points)):
            return None
        axes = np.linalg.svd(pts[:,:2] - pts[:,:2].mean(axis=0), compute_uv=False)
        if axes[1] / np.sqrt(len(pts)) < .12 * scale:
            return None
        plane = np.linalg.lstsq(np.c_[pts[:,:2], np.ones(len(pts))], pts[:,2], rcond=None)[0]
        dist = points[:,2] - points[:,:2] @ plane[:2] - plane[2]
        tol = .009
    return plane


def plane_change(robot, before, after):
    """Compare the patch under the current hands, without assuming it is a floor."""
    plane = []
    hands = np.array([after.arms[a].grasp[:3,3] for a in ('left','right')])
    scale = robot.arm_len_m
    for snap in (before, after):
        depth = snap.depth('head')
        if depth is None:
            return None
        cam = robot.cameras_for(snap).get('head')
        if cam is None:
            return None
        v, u = np.mgrid[:cam.height:max(1, cam.height//60), :cam.width:max(1, cam.width//90)]
        pts = cam.unproject_pixels(u, v, depth)
        # Look near the work area, reject remote scenery. Avoid extrapolating
        # from a far wall, a small held face, or a narrow stripe of depth.
        pts = pts[np.linalg.norm(pts - hands.mean(axis=0), axis=1) < scale]
        fit = broad_plane(pts, scale)
        if fit is None:
            return None
        plane.append(fit)
    old, new = plane
    heights = np.c_[hands[:,:2], np.ones(len(hands))] @ (new-old)
    normals = np.array([[-p[0], -p[1], 1.] for p in plane])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    angle = np.rad2deg(np.arccos(np.clip(normals[0] @ normals[1], -1., 1.)))
    # A dominant plane changing to another parallel plane isn't a tilt signal.
    if angle < 1. or np.max(np.abs(heights)) < .012 or abs(new[2] - old[2]) > .2*scale:
        return None
    return {'angle_deg':round(float(angle),2), 'delta_z_mm':np.round(heights*1000,1).tolist()}


def local_work_plane(points, origin, normal, radius_m):
    """Estimate a surrounding support, excluding the tool and the center of contact."""
    center = np.asarray(origin, float).reshape(3)
    z = np.asarray(normal, float).reshape(3)
    if (not np.isfinite([*center, *z, radius_m]).all() or np.linalg.norm(z) < 1e-8 or radius_m <= 0):
        raise ValueError('need finite origin, nonzero outward normal and positive radius')
    z = z / np.linalg.norm(z)
    x = np.cross(np.eye(3)[np.argmin(abs(z))], z)
    x /= np.linalg.norm(x)
    basis = np.column_stack((x, np.cross(z, x), z))
    delta = np.asarray(points, float).reshape(-1, 3) - center
    local = delta[np.isfinite(delta).all(axis=1)] @ basis
    radius = np.linalg.norm(local[:, :2], axis=1)
    local = local[(radius > .30 * radius_m) & (radius < radius_m)
                  & (local[:, 2] <= 0.) & (local[:, 2] > -radius_m)]
    fit = broad_plane(local, radius_m)
    if fit is None:
        return dict(ok=False, reason='no_broad_surface')
    # Refine and require support on several sides. A piece of background
    # beyond a table edge cannot establish the plane under an occluded jaw.
    for _ in range(2):
        residual = local[:,2] - local[:,:2] @ fit[:2] - fit[2]
        keep = abs(residual) <= min(.008, .035 * radius_m)
        if keep.sum() < max(90, .55 * len(local)):
            return dict(ok=False, reason='conflicting_or_noisy_surfaces')
        patch = local[keep]
        fit = np.linalg.lstsq(np.c_[patch[:,:2], np.ones(len(patch))], patch[:,2], rcond=None)[0]
    angles = np.sort(np.arctan2(patch[:,1], patch[:,0]))
    gaps = np.diff(np.r_[angles, angles[0] + 2*np.pi])
    if gaps.max() >= np.pi or np.linalg.norm(fit[:2]) > .35:
        return dict(ok=False, reason='support_not_surrounding_contact')
    # Two individually coherent layers are not a single working surface.
    if np.count_nonzero(abs(residual) > .05 * radius_m) > .24 * len(local):
        return dict(ok=False, reason='multiple_depth_layers')
    # A slanted plane can bridge two parallel steps with small global
    # residuals. Require independent sectors to agree under the tool.
    # Don't reuse only inliers of the combined fit: it can preferentially
    # keep points lying between both true layers. Avoid samples along each
    # sector boundary so an oblique step also gets an independent check.
    near = local[abs(residual) < .14 * radius_m]
    r = np.linalg.norm(near[:, :2], axis=1)
    for theta in np.arange(8) * (np.pi / 8):
        axis = near[:, 0] * np.cos(theta) + near[:, 1] * np.sin(theta)
        intercepts = []
        for side in (-1., 1.):
            half = near[side * axis > .21 * r]
            if len(half) < max(30, .12 * len(near)):
                return dict(ok=False, reason='insufficient_opposite_support')
            matrix = np.c_[half[:,:2], np.ones(len(half))]
            sector = np.linalg.lstsq(matrix, half[:,2], rcond=None)[0]
            intercepts.append(sector[2])
        if abs(intercepts[1] - intercepts[0]) > min(.006, .03 * radius_m):
            return dict(ok=False, reason='surface_discontinuity')
    n = basis @ np.array([-fit[0], -fit[1], 1.])
    norm = np.linalg.norm(n)
    distance = -float(fit[2]) / norm
    n /= norm
    if not 0 < distance < radius_m:
        return dict(ok=False, reason='support_outside_view')
    return dict(ok=True, normal=n.round(6).tolist(), plane_xyz=(center - distance*n).round(6).tolist(),
                grasp_plane_gap_mm=round(1000 * distance, 2),
                scatter_mm=round(float(1000*np.percentile(abs(residual[keep]), 90) / norm), 2))
