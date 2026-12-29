"""Pure NumPy G2 FK/geometric Jacobian and bounded seven-DoF DLS IK.

Geometry comes only from the official robot URDF. The base transform uses the
current observed waist joints, never a task pose or a hard-coded home posture.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from rc.embodiment import G2_LEFT, G2_RIGHT, G2_WAIST

DEFAULT_URDF = Path(__file__).resolve().parents[2] / "third_party/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/G2_omnipicker/G2_omnipicker.urdf"


def vector(value, n):
    a = np.asarray(value, dtype=float)
    if a.shape != (n,) or not np.all(np.isfinite(a)):
        raise ValueError(f"expected {n} finite numbers")
    return a


def skew(a):
    x, y, z = a
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def rotation(axis, angle):
    axis = vector(axis, 3)
    axis = axis / np.linalg.norm(axis)
    K = skew(axis)
    return np.eye(3) + np.sin(angle)*K + (1-np.cos(angle))*(K@K)


def rotation_log(R):
    c = np.clip((np.trace(R)-1)/2, -1., 1.)
    angle = np.arccos(c)
    v = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])
    if angle < 1e-7:
        return v/2
    if np.pi-angle < 1e-5:
        # Stable axis near pi; the skew part establishes its sign when observable.
        vals, vecs = np.linalg.eigh((R+R.T)/2)
        axis = vecs[:, np.argmax(vals)]
        if np.dot(axis, v) < 0:
            axis = -axis
        return axis*angle
    return v*angle/(2*np.sin(angle))


def checked_rotation(value):
    R = np.asarray(value, float)
    if R.shape != (3,3) or not np.isfinite(R).all() or not np.allclose(R.T@R, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(R), 1., atol=1e-6):
        raise ValueError("rotation must be a proper 3x3 rotation matrix")
    return R


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    velocity: float


class G2Kinematics:
    def __init__(self, urdf=DEFAULT_URDF, side="right"):
        if side not in ("left", "right"):
            raise ValueError("side must be left or right")
        data = Path(urdf).read_bytes()
        root = ET.fromstring(data)
        self.source_sha256 = hashlib.sha256(data).hexdigest()
        self.side = side
        self.names = G2_LEFT if side == "left" else G2_RIGHT
        self.tip = f"gripper_{side[0]}_center_link"
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain, link = [], self.tip
        while link != "base_link":
            if link not in by_child:
                raise ValueError("URDF lacks the expected G2 base-to-gripper chain")
            j = by_child[link]
            origin = j.find("origin")
            attrs = {} if origin is None else origin.attrib
            r, p, y = map(float, attrs.get("rpy", "0 0 0").split())
            T = np.eye(4)
            T[:3,:3] = rotation([0,0,1], y) @ rotation([0,1,0], p) @ rotation([1,0,0], r)
            T[:3,3] = list(map(float, attrs.get("xyz", "0 0 0").split()))
            axis, limit = j.find("axis"), j.find("limit")
            lim = {} if limit is None else limit.attrib
            a = np.array(list(map(float, axis.get("xyz").split()))) if axis is not None else np.array([0.,0.,1.])
            chain.append(Joint(j.get("name"), j.get("type"), T, a,
                               float(lim.get("lower", "-inf")), float(lim.get("upper", "inf")), float(lim.get("velocity", "0"))))
            link = j.find("parent").get("link")
        self.chain = tuple(reversed(chain))
        if tuple(j.name for j in self.chain if j.name in self.names) != self.names:
            raise ValueError("URDF does not match all seven official arm joint names")
        if any(j.kind != "fixed" and j.name not in self.names+G2_WAIST for j in self.chain):
            raise ValueError("unmapped moving joint in robot chain")
        arm = [j for j in self.chain if j.name in self.names]
        self.lower = np.array([j.lower for j in arm])
        self.upper = np.array([j.upper for j in arm])
        self.velocity = np.array([j.velocity for j in arm])

    def fk(self, q, waist):
        values = dict(zip(self.names, vector(q, 7)))
        values.update(zip(G2_WAIST, vector(waist, 5)))
        T = np.eye(4)
        positions, axes = [], []
        for joint in self.chain:
            T = T @ joint.origin
            if joint.name in self.names:
                positions.append(T[:3,3].copy())
                axes.append(T[:3,:3] @ joint.axis)
            if joint.kind != "fixed":
                motion = np.eye(4)
                if joint.kind != "revolute":
                    raise ValueError("unsupported G2 joint kind")
                motion[:3,:3] = rotation(joint.axis, values[joint.name])
                T = T @ motion
        return T, np.array(positions), np.array(axes)

    def jacobian(self, q, waist):
        T, p, a = self.fk(q, waist)
        return np.vstack((np.cross(a, T[:3,3]-p).T, a.T))

    def solve(self, xyz, q0, waist, target_rotation=None, iterations=180, damping=0.02):
        target = vector(xyz, 3)
        q = np.clip(vector(q0, 7), self.lower, self.upper)
        R = None if target_rotation is None else checked_rotation(target_rotation)
        for _ in range(iterations):
            T = self.fk(q, waist)[0]
            dp = target-T[:3,3]
            dr = np.zeros(3) if R is None else rotation_log(R@T[:3,:3].T)
            if np.linalg.norm(dp) < 0.001 and (R is None or np.linalg.norm(dr) < 0.01):
                return q, True
            J = self.jacobian(q, waist)
            if R is None:
                J, error = J[:3], dp
            else:
                J = J.copy(); J[3:] *= 0.3
                error = np.r_[dp, dr*0.3]
            # J is 6x7 (or 3x7); the damping matrix is in task space.
            dq = J.T @ np.linalg.solve(J@J.T + damping**2*np.eye(J.shape[0]), error)
            dq *= min(1., 0.15/max(np.max(np.abs(dq)), 1e-12))
            q = np.clip(q+dq, self.lower, self.upper)
        return q, False

    def ik_position(self, target, q0, waist, **kwargs):
        return self.solve(target, q0, waist, **kwargs)
