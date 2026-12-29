"""Use two transverse silhouette rays and one observed near surface point."""
import numpy as np


def cylinder_section(camera, edges_uv, surface_xyz, axis_3d):
    """Recover the axis center of a round shaft instead of its visible skin.

    The two silhouette rays are tangent to the same straight circular cylinder.
    surface_xyz must be a valid measured front point near mid-width. The
    returned axis center lies at that axial station; never assume that a
    shaft is clear near its ends or mounting brackets.
    """
    pts = np.asarray(edges_uv, float)
    p = np.asarray(surface_xyz, float)
    a = np.asarray(axis_3d, float)
    if (pts.shape != (2, 2) or p.shape != (3,) or a.shape != (3,)
            or not np.isfinite([*pts.ravel(), *p, *a]).all() or np.linalg.norm(a) < 1e-8):
        return dict(ok=False, reason='invalid_section')
    a = a / np.linalg.norm(a)
    rays = camera.rays(pts)
    rays -= np.outer(rays @ a, a)
    norms = np.linalg.norm(rays, axis=1)
    if np.min(norms) < .15:
        return dict(ok=False, reason='end_on_view')
    left, right = rays / norms[:, None]
    sine = .5*np.linalg.norm(left-right)
    if not .001 < sine < .95:
        return dict(ok=False, reason='invalid_angular_width')
    bisector = (left+right) / np.linalg.norm(left+right)
    radial = p - camera.position
    radial -= a*(a @ radial)
    depth = float(radial @ bisector)
    side = radial-depth*bisector
    if depth <= 0 or np.linalg.norm(side) > .85*sine*np.linalg.norm(radial):
        return dict(ok=False, reason='need_midwidth_surface')
    # If D is center distance in the transverse plane, r=D*sin(half angle).
    # Use the larger root because the measurement is on the near surface.
    cos2 = 1 - sine**2
    distance = (depth + np.sqrt(depth**2 - cos2*(radial @ radial))) / cos2
    center = p + distance*bisector - radial
    return dict(ok=True, center_xyz=center.round(6).tolist(),
                radius_m=round(float(distance*sine), 6),
                surface_to_axis_m=(center-p).round(6).tolist())
