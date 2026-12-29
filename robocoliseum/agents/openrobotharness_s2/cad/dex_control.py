"""Geometry and command limits for scripts controlling dexterous hands."""

from functools import cached_property, lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ..core_hw.state import ARMS
from ..core_hw.urdf_spec import WUJI_FINGER_SLICES

MAX_HAND_PATH_TICKS = 160


class PadGeometryUnavailable(RuntimeError):
    """The local robot description does not provide queryable collision meshes."""


@lru_cache(maxsize=4)
def _robot_links(path):
    return {link.attrib['name']: link for link in ET.parse(path).getroot().findall('link')}


@lru_cache(maxsize=20)
def _distal_mesh(urdf_path, link_name):
    try:
        import coal
    except ImportError as exc:
        raise PadGeometryUnavailable('Coal is unavailable') from exc
    link = _robot_links(urdf_path).get(link_name)
    collisions = [] if link is None else link.findall('collision')
    if len(collisions) != 1:
        raise PadGeometryUnavailable(f'Expected one distal collision mesh on {link_name}')
    collision = collisions[0]
    mesh = collision.find('geometry/mesh')
    prefix = 'package://genie_sim_robot_model/'
    uri = '' if mesh is None else mesh.attrib.get('filename', '')
    if not uri.startswith(prefix):
        raise PadGeometryUnavailable(f'Unsupported distal collision geometry on {link_name}')
    source = next((p for p in urdf_path.parents if p.name == 'source'), None)
    if source is None:
        raise PadGeometryUnavailable('Cannot locate robot mesh package')
    path = (source / 'geniesim_ros/src/ros_ws/src/genie_sim_robot_model') / uri[len(prefix):]
    if not path.is_file():
        raise PadGeometryUnavailable(f'Missing collision mesh on {link_name}')
    scale = np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
    origin = collision.find('origin')
    xyz = np.fromstring(origin.get('xyz', '0 0 0') if origin is not None else '0 0 0', sep=' ')
    rpy = np.fromstring(origin.get('rpy', '0 0 0') if origin is not None else '0 0 0', sep=' ')
    return coal.MeshLoader().load(str(path), scale), Rotation.from_euler('xyz', rpy).as_matrix(), xyz


def _vec(value, size, name):
    v = np.asarray(value, dtype=float)
    if v.shape != (size,) or not np.isfinite(v).all():
        raise ValueError(f'{name} needs {size} finite values')
    return v


class PadGeometry:
    def __init__(self, robot):
        self.robot = robot

    @cached_property
    def coal(self):
        try:
            import coal
        except ImportError as exc:
            raise PadGeometryUnavailable('Coal is unavailable') from exc
        return coal

    def query(self, arm, q, hand, waist, contacts, pairs):
        robot = self.robot
        if not robot.cfg_spec.is_dex_hand or arm not in ARMS:
            raise ValueError('select a dexterous left or right hand')
        q = _vec(q, robot.arm_dof, 'arm joints')
        hand = _vec(hand, robot.eff_dim, 'hand joints')
        points = {name: _vec(point, 3, name) for name, point in (contacts or {}).items()}
        pairs = tuple(tuple(pair) for pair in pairs)
        if any(len(pair) != 2 or pair[0] == pair[1] for pair in pairs):
            raise ValueError('pairs must contain two distinct finger names')
        names = set(points).union(name for pair in pairs for name in pair)
        if names.difference(WUJI_FINGER_SLICES):
            raise ValueError('use thumb, index, middle, ring or pinky')

        tips = robot.finger_tips_fk(arm, q, hand, q_waist=waist)
        report = dict(pad_xyz={name: tip.tolist() for name, tip in tips.items()},
                      contacts={}, pairs={})
        if not names:
            return report
        coal = self.coal
        base = np.linalg.inv(robot.data.oMf[robot.base_frame_id].homogeneous)
        shapes = {}
        for digit in sorted(names):
            link = f'hand_{arm[0]}_{digit}_link4'
            if not robot.model.existFrame(link):
                raise PadGeometryUnavailable(f'Missing distal frame for {digit}')
            mesh, rotation, translation = _distal_mesh(Path(robot.urdf_path), link)
            pose = base @ robot.data.oMf[robot.model.getFrameId(link)].homogeneous
            shapes[digit] = mesh, coal.Transform3s(pose[:3, :3] @ rotation,
                                                  pose[:3, :3] @ translation + pose[:3, 3])

        request = coal.DistanceRequest()
        request.enable_signed_distance = False
        point_shape = coal.Sphere(0.)
        for name, point in points.items():
            d = coal.DistanceResult()
            gap = coal.distance(*shapes[name], point_shape, coal.Transform3s(np.eye(3), point), request, d)
            report['contacts'][name] = dict(distance_mm=1000 * max(0., gap),
                                            surface_xyz=d.getNearestPoint1().tolist())
        for a, b in pairs:
            d = coal.DistanceResult()
            gap = coal.distance(*shapes[a], *shapes[b], request, d)
            ref_gap = np.linalg.norm(tips[a + '_tip'] - tips[b + '_tip'])
            report['pairs'][f'{a}/{b}'] = dict(mesh_gap_mm=1000 * max(0., gap),
                                             pad_point_gap_mm=1000 * ref_gap)
        return report


def command_limits(engine, snap):
    """Intersect the robot and active wire bounds in the wire's channel order."""
    robot = engine.robot
    caps = getattr(getattr(engine.runtime, 'bridge', None), '_caps', {})
    bounds = caps.get('bounds')
    widths = (robot.arm_dof, robot.arm_dof, robot.eff_dim, robot.eff_dim)
    bounds_valid = bounds is not None and all(x.shape == (sum(widths),) for x in bounds)
    is_mujoco = str(caps.get('runtime') or getattr(snap, 'runtime', '')).strip().lower() == 'mujoco'
    command = {}
    offset = 0
    for kind in ('arm', 'hand'):
        for arm in ARMS:
            if kind == 'arm':
                low, high = robot.q_min[arm].copy(), robot.q_max[arm].copy()
                q = engine._stationary_q(arm, snap)
            else:
                low, high = robot.hand_bounds[arm][0].copy(), robot.hand_bounds[arm][1].copy()
                q = engine._latched_eff(arm, snap)
            size = len(low)
            if bounds_valid:
                sl = slice(offset, offset + size)
                low, high = np.maximum(low, bounds[0][sl]), np.minimum(high, bounds[1][sl])
            if is_mujoco:
                eps = np.minimum(0.015, 0.02 * np.maximum(high - low, 0.0))
                margin_mask = (high - low) > 0.04
                low = np.where(margin_mask, low + eps, low)
                high = np.where(margin_mask, high - eps, high)
            if np.any(low > high):
                raise ValueError(f'conflicting live bounds for {arm}_{kind}')
            command[f'{arm}_{kind}'] = (np.clip(q, low, high), low.copy(), high.copy())
            offset += size
    return command
