"""Estimate wheel support and static carrying margins from the current robot and depth."""

from __future__ import annotations

import math
from xml.etree import ElementTree

import numpy as np
import pinocchio as pin
from scipy.spatial import ConvexHull

from ..core_hw.state import Snapshot
from ..core_hw.urdf_spec import RobotSpec


class MobileSupport:
    """No scene prior. Unknown floor or unsupported wheel geometry yields no tilt estimate."""

    def __init__(self, robot: RobotSpec):
        self.robot = robot
        centers, radii = [], []
        for link in ElementTree.parse(robot.urdf_path).iterfind("link"):
            name = link.get("name", "")
            if "wheel" not in name.lower():
                continue
            for coll in link.iterfind("collision"):
                cyl = coll.find("geometry/cylinder")
                if cyl is None:
                    continue
                T = robot.fk_link(name)
                if T is None:
                    continue
                origin = coll.find("origin")
                xyz = origin.get("xyz", "0 0 0") if origin is not None else "0 0 0"
                centers.append(T[:3, :3] @ np.fromstring(xyz, sep=" ") + T[:3, 3])
                radii.append(float(cyl.attrib["radius"]))
        self.wheels = np.asarray(centers)
        self.radii = np.asarray(radii)
        self.edges = None
        if len(centers) >= 3:
            xy = self.wheels[:, :2]
            if np.linalg.matrix_rank(xy - xy.mean(axis=0)) == 2:
                self.edges = ConvexHull(xy).equations
        self._key = None
        self._floor = None

    def floor(self, snap: Snapshot) -> tuple[np.ndarray, float] | None:
        depth = snap.depth("head")
        if self.edges is None or depth is None:
            return None
        key = (snap.seq, id(depth))
        if key != self._key:
            self._key, self._floor = key, None
            cam = self.robot.cameras_for(snap).get("head")
            if cam is not None and depth.shape == (cam.height, cam.width):
                # Fixed sampling budget independent of image resolution.
                vs, us = np.mgrid[:cam.height:max(1, cam.height // 48), :cam.width:max(1, cam.width // 80)]
                self._floor = self.fit_plane(cam.unproject_pixels(us, vs, depth))
        return self._floor

    def fit_plane(self, pts: np.ndarray) -> tuple[np.ndarray, float] | None:
        """Robust support plane n·p+d=0. Check tangency to the wheels, not just planarity."""
        if self.edges is None:
            return None
        scale = float(np.median(self.radii))
        pts = pts[np.linalg.norm(pts[:, :2], axis=1) > np.linalg.norm(self.wheels[:, :2], axis=1).max()]
        if len(pts) < 36:
            return None
        rng = np.random.default_rng(0)
        if len(pts) > 1400:
            pts = pts[rng.choice(len(pts), 1400, replace=False)]
        # Small floor patches under furniture are useful. Also fit across the
        # full image: if the base tips forward, floor points need not be low.
        low = pts[np.abs(pts[:, 2]) < 2.5 * scale]
        # Prefer an ordinary floor. A badly tipped base may see the floor
        # almost side-on. Check that hypothesis separately, with stricter
        # wheel tangency, area and one-sided support to reject nearby walls.
        for pool, steep in ((low, False), (pts, False), (pts, True)):
            if len(pool) < 36:
                continue
            a, b, c = pool[rng.integers(len(pool), size=(3, 160))]
            normal = np.cross(b-a, c-a)
            normal *= np.sign(normal[:, 2:]) / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-10)
            offset = -np.sum(normal * a, axis=1)
            touch = (self.radii - normal @ self.wheels.T).max(axis=1)
            eps = (.25 if steep else .65) * scale
            zmin = .27 if steep else .5
            possible = (normal[:, 2] > zmin) & (np.abs(offset - touch) < eps)
            if not possible.any():
                continue
            # Point-to-plane residuals in the entire field: few points can
            # be below a floor. Reject narrow strips and vertical surfaces.
            dist = np.einsum('ij,kj->ik', pts, normal[possible]) + offset[possible]
            scores = (np.abs(dist) < scale * 0.3).sum(0) - 4 * (dist < -scale * 0.6).sum(0)
            residual = dist[:, np.argmax(scores)]
            for _ in range(2):
                plane = pts[np.abs(residual) < scale * 0.3]
                if len(plane) < max(32, 0.025 * len(pts)):
                    break
                center = plane.mean(axis=0)
                _, s, axes = np.linalg.svd(plane - center, full_matrices=False)
                n = axes[-1] * np.sign(axes[-1, 2])
                d = -float(center @ n)
                residual = pts @ n + d
            else:
                edge = (self.radii - self.wheels @ n).max()
                if steep and (n[2] > .5 or len(plane) < .12 * len(pts)
                              or s[1] < 2 * scale * math.sqrt(len(plane))
                              or np.count_nonzero(plane[:,2] < -scale) < max(8, .03*len(plane))
                              or np.median(np.abs(residual[np.abs(residual) < scale * .3])) > .15*scale):
                    continue
                if (n[2] > zmin and abs(d - edge) < eps and s[1] > scale * math.sqrt(len(plane))
                        and np.mean(residual < -scale * 0.6) < 0.04):
                    return n, d
        return None

    def carry_risk(self, snap: Snapshot) -> tuple[bool, dict[str, float]]:
        """Project the robot CoM along gravity and test load leverage at the grasp midpoint.

        With no floor evidence this is an upright planning estimate, never a
        measured tilt. The support polygon is an optimistic bound if tipped.
        """
        if self.edges is None:
            return False, {}
        plane = self.floor(snap)
        if plane is None:
            plane = np.array([0., 0., 1.]), float(np.max(self.radii - self.wheels[:, 2]))
        n, d = plane
        robot = self.robot
        q = robot._build_q("left", snap.arms["left"].joints, q_other_arm=snap.arms["right"].joints,
                           q_waist=snap.waist, q_head=snap.head)
        # The fixed-root Pinocchio model excludes the chassis mass from
        # centerOfMass. Recombine it before projecting onto the support plane.
        body = pin.centerOfMass(robot.model, robot.data, q)
        mass, root = pin.computeTotalMass(robot.model), robot.model.inertias[0]
        com = (body * mass + root.mass * root.lever) / (mass + root.mass)
        pin.updateFramePlacements(robot.model, robot.data)
        com = robot.data.oMf[robot.base_frame_id].actInv(com)
        midpoint = (snap.arms["left"].xyz + snap.arms["right"].xyz) / 2

        def clearance(p):
            xy = (p - n * (n @ p + d))[:2]
            return -(self.edges[:, :2] @ xy + self.edges[:, 2])

        reserve = clearance(com)
        lever = np.maximum(0., -clearance(midpoint))
        # Speed precaution, not a payload mass estimate. Never auto-rotate
        # a held load on the basis of an inferred ground plane.
        risk = bool(np.any(reserve < 0.30 * lever))
        return risk, {"support_margin_mm": round(float(reserve.min()) * 1000, 1)}

    def approach_limit(self, snap, delta, arms, waist):
        """Limit a hands-free approach only on a newly occupied endpoint.

        Estimate wrist/link and trunk clearance against *current* head depth.
        Use the requested terminal posture throughout the short backoff search.
        Not a path planner: explicit manipulation and retreat are caller-led.
        """
        from scipy.spatial import cKDTree

        if self.edges is None:
            return None
        width = float(np.ptp(self.wheels[:, :2], axis=0).min())
        step = float(np.median(self.radii))
        distance = math.hypot(*delta[:2])
        if distance < 2 * step or not np.isfinite(delta).all():
            return None
        robot = self.robot
        cam = robot.cameras_for(snap).get('head')
        depth = snap.depth('head')
        if cam is None or depth is None or depth.shape != (cam.height, cam.width):
            return None
        saved = robot._q_ref.copy()
        try:
            free = ~robot.render_robot_mask(cam, snap)
            v, u = np.nonzero(free)
            points = cam.unproject_pixels(u, v, depth)
            # Ignore the floor; the chassis may roll underneath a work surface.
            points = points[points[:, 2] > (self.wheels[:, 2]+self.radii).max()]
            if len(points) < 8:
                return None
            spheres, names = [], []
            for arm, q in arms.items():
                # Exclude the broad proxy in the opening between the fingers.
                links = robot.arm_chain_spheres(arm, q, q_waist=waist)[:-2]
                spheres.extend(links)
                names.extend([arm] * len(links))
            # The waist can hit a projecting table edge even if the wheels
            # and both forearms clear it. Use a compact central trunk envelope.
            base = robot.data.oMf[robot.base_frame_id]
            prev = None
            for name in robot.waist_joint_names:
                frame = robot.data.oMi[robot.model.getJointId(name)]
                point = base.actInv(frame.translation)
                if prev is None:
                    prev = point
                n = max(1, math.ceil(np.linalg.norm(point - prev) / (step / 2)))
                spheres.extend((p, width / 4) for p in np.linspace(prev, point, n+1)[1:])
                names.extend(['torso'] * n)
                prev = point
        finally:
            robot._q_ref[:] = saved

        centers = np.asarray([c for c, _ in spheres])
        radii = np.asarray([r for _, r in spheres])
        tree = cKDTree(points)

        def gaps(t):
            yaw = delta[2] * t
            c, s = math.cos(yaw), math.sin(yaw)
            pos = centers.copy()
            pos[:, :2] = centers[:, :2] @ [[c, s], [-s, c]] + np.asarray(delta[:2]) * t
            return tree.query(pos, k=8)[0][:, -1] - radii

        end = gaps(1.)
        # Keep a half-wheel-radius allowance for perception error and
        # tracking lag. Do not prevent retreat from an existing close pose.
        margin = step / 2
        if end.min() >= margin:
            return None
        free_start = gaps(0.) > margin
        approaching = (end < margin) & free_start
        if not approaching.any():
            return None
        # Back off by geometric clearance, not a fixed fraction of travel.
        span = distance + abs(delta[2]) * np.linalg.norm(centers[:, :2], axis=1).max()
        samples = min(256, math.ceil(span / (margin / 2)))
        for k in range(1, samples):
            t = 1 - k / samples
            if np.min(gaps(t)[free_start]) > margin:
                i = np.where(approaching, end, np.inf).argmin()
                return t, names[i], round(float(end[i])*1000, 1)
        return None

    def wheel_limit(self, snap, delta, *, evidence=None):
        """Check the full low chassis sweep of a loaded turn against visible depth.

        An elevated load can clear an obstacle while the outer wheel sweeps
        through it. This is a planar clearance envelope, not contact sensing.
        """
        if self.edges is None:
            return None
        scale = float(np.median(self.radii))
        reach = np.linalg.norm(self.wheels[:, :2], axis=1).max()
        if math.hypot(*delta[:2]) + reach * abs(delta[2]) < 2 * scale or not np.isfinite(delta).all():
            return None
        floor = self.floor(snap)
        if floor is None or floor[0][2] < math.cos(math.radians(8)):
            return None
        n, d = floor
        patches, lips = [], []
        saved = self.robot._q_ref.copy()
        try:
            # A carried item often hides the near edge from the head but
            # leaves it visible beside a wrist. Fuse only calibrated depth
            # from this same observation, never estimated camera mounts.
            for name, cam in self.robot.cameras_for(snap).items():
                if name not in ("head", "left_wrist", "right_wrist"):
                    continue
                depth = snap.depth(name)
                if depth is None or depth.shape != (cam.height, cam.width):
                    continue
                arm = name.removesuffix("_wrist") if name.endswith("_wrist") else None
                free = ~self.robot.render_robot_mask(cam, snap, exclude_wrist_arm=arm)
                stride = max(1, int(math.sqrt(free.size / 250000)))
                v, u = np.nonzero(free[::stride, ::stride])
                points = cam.unproject_pixels(u * stride, v * stride, depth, keep_invalid=True)
                height = points @ n + d
                band = (height > 1.5 * scale) & (height < 3.5 * scale)
                mask = np.zeros(free[::stride, ::stride].shape, np.uint8)
                mask[v[band], u[band]] = 1
                observed = self._connected_returns(mask)
                near = points[observed[v, u], :2]
                if len(near) >= 8:
                    patches.append(near)
                if name == 'head':
                    # A thin foot can catch a rolling wheel well below the
                    # chassis. Require a dense patch with an observed step
                    # above adjacent floor; isolated pixels are not enough.
                    lip = self._low_step(cam, depth, free, n, d, scale)
                    if len(lip) >= 8:
                        lips.append(lip)
        finally:
            self.robot._q_ref[:] = saved
        # A low lip can pass under the base. Only the higher band also
        # needs clearance between wheels, across the chassis perimeter.
        best = None
        for layer, upper in ((patches, True), (lips, False)):
            if not layer:
                continue
            witness = {}
            bound = self._wheel_sweep(np.vstack(layer), delta, body=upper, evidence=witness)
            if bound is not None and (best is None or bound[0] < best[0]):
                best = bound
                if evidence is not None:
                    evidence.update(witness, height_band='body' if upper else 'lip',
                                    observed_dispatch=snap.dispatch_count)
        return best

    @staticmethod
    def _connected_returns(mask):
        """Reject scattered floor noise, preserving contiguous narrow uprights."""
        import cv2
        _, component, counts, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        # Require adjacency in a single view as well as the later 3D density
        # check. Keep thin lines and their endpoints; erosion would erase them.
        supported = counts[:, cv2.CC_STAT_AREA] >= 5
        supported[0] = False
        keep = supported[component]
        # Narrow rails can be broken into isolated pieces by invalid depth.
        # Preserve collinear returns on either side of a small hole, but do
        # not fill the hole with a made-up 3D point.
        if np.any(mask & ~keep):
            line = np.ones((1, 9), np.uint8)
            diagonal = np.eye(9, dtype=np.uint8)
            for kernel in (line, line.T, diagonal, diagonal[::-1]):
                votes = cv2.filter2D(mask, -1, kernel, borderType=cv2.BORDER_CONSTANT)
                keep |= (mask > 0) & (votes >= 5)
        return keep

    @staticmethod
    def _low_step(cam, depth, free, normal, offset, scale):
        import cv2

        p = cam.xyz_map(depth)
        height = p @ normal + offset
        floor = free & (np.abs(height) < .08 * scale)
        elevated = free & (height > .22 * scale) & (height <= 1.5 * scale)
        if not elevated.any() or not floor.any():
            return np.empty((0, 2))
        # Keep only dense interior pixels close to a measured floor edge.
        neighbors = cv2.boxFilter(elevated.astype(np.uint8), -1, (3, 3), normalize=False)
        floor_edge = cv2.dilate(floor.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        candidates = (elevated & (neighbors >= 7) & floor_edge).astype(np.uint8)
        _, components, stats, _ = cv2.connectedComponentsWithStats(candidates)
        dense = stats[:, cv2.CC_STAT_AREA] >= 8
        dense[0] = False
        return p[dense[components], :2]

    def _wheel_sweep(self, near, delta, *, body=False, evidence=None):
        """Planar wheel clearance for one pose delta in its starting frame."""
        from scipy.spatial import cKDTree

        if len(near) < 8:
            return None
        scale = float(np.median(self.radii))
        travel, yaw = math.hypot(*delta[:2]), float(delta[2])
        outside = np.max(near @ self.edges[:, :2].T + self.edges[:, 2], axis=1)
        near = near[outside > scale]
        if len(near) < 8:
            return None
        tree = cKDTree(near)
        reach = np.linalg.norm(self.wheels[:, :2], axis=1).max()
        arc_bound = travel + reach * abs(yaw)
        count = min(512, max(1, math.ceil(arc_bound / (scale / 4))))
        t = np.linspace(0., 1., count + 1)
        c, s = np.cos(yaw*t), np.sin(yaw*t)
        rot = np.stack((c, -s, s, c), axis=-1).reshape(-1, 2, 2)
        centers, radii = self.wheels[:, :2], self.radii
        if body:
            # Use the axle polygon plus half a wheel radius between axles.
            # The whole tire protrusion is unsupported by body geometry;
            # including it would lock even a shallow turn near a flat edge.
            hull = centers[ConvexHull(centers).vertices]
            spans = []
            for a, b in zip(hull, np.roll(hull, -1, axis=0)):
                steps = max(1, math.ceil(np.linalg.norm(a-b) / (.5 * scale)))
                spans.append(np.linspace(a, b, steps, endpoint=False)[1:])
            centers = np.vstack([centers, *spans])
            radii = np.r_[radii, np.full(len(centers)-len(radii), .5 * radii.min())]
        track = rot @ centers.T + t[:, None, None] * np.asarray(delta[:2])[None, :, None]
        dist, ids = tree.query(track.transpose(0, 2, 1), k=8)
        # Use the nearest edge if supported by a local cluster. Using
        # the eighth distance systematically rounds away convex corners.
        neighbors = near[ids]
        compact = np.linalg.norm(neighbors - neighbors[..., :1, :], axis=-1).max(axis=-1) < scale / 2
        gap = np.where(compact, dist[..., 0], dist[..., -1]) - radii
        # A sample can be half an interval away from the closest point
        # of a continuous sweep. Bound this error even on pure turns.
        margin = scale / 2 + arc_bound / (2 * count)
        # Ignore a wheel already near an obstacle if it is moving clear.
        blocked = gap < np.minimum(gap[0], margin)
        hit = np.flatnonzero(blocked.any(axis=1))
        if not hit.size:
            return None
        first = hit[0]
        wheel = np.argmin(np.where(blocked[first], gap[first], np.inf))
        clear = np.flatnonzero(gap[:first, wheel] > scale)
        stop = int(clear[-1]) if clear.size else max(0, first - 1)
        if evidence is not None:
            obstacle = neighbors[first, wheel, 0 if compact[first,wheel] else -1]
            away = track[first, :, wheel] - obstacle
            evidence.update(obstacle_xy=obstacle.round(4).tolist(),
                            first_risk_fraction=round(float(t[first]), 3))
            distance = np.linalg.norm(away)
            if distance > .1 * scale:
                evidence['away_xy'] = (away / distance).round(4).tolist()
        if wheel < len(self.wheels):
            label = ('left' if self.wheels[wheel, 1] > 0 else 'right') + ' wheel path'
        else:
            label = 'chassis between wheels'
        return float(t[stop]), label, round(float(gap[:, wheel].min()) * 1000, 1)
