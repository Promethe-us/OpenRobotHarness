"""Immutable, allowlisted protocol snapshots. No raw request reaches the actor."""
from dataclasses import dataclass
import hashlib
import json
import math
import numpy as np
from rc.corobot import CAMERAS

CALIBRATION_FIELDS = ("available", "model", "width", "height", "fx", "fy", "cx", "cy", "distortion", "frame", "units", "optical_to_frame", "depth_kind", "depth_scale_m", "rgb_depth_aligned", "snapshot_id")


@dataclass(frozen=True)
class CameraSnapshot:
    name: str
    rgb: bytes
    width: int
    height: int
    rgb_id: str | None
    depth: bytes | None
    depth_width: int
    depth_height: int
    depth_id: str | None
    calibration_json: str

    def locate(self, uv):
        c = json.loads(self.calibration_json)
        if not c.get("available") or not self.depth:
            raise ValueError("unknown: depth or calibration unavailable")
        if not self.rgb_id or self.rgb_id != self.depth_id or self.rgb_id != c.get("snapshot_id"):
            raise ValueError("unknown: RGB/depth/calibration snapshot IDs do not match")
        if (self.width, self.height) != (self.depth_width, self.depth_height) or (c.get("width"), c.get("height")) != (self.width, self.height):
            raise ValueError("unknown: image and calibration sizes disagree")
        if c.get("model") != "pinhole" or c.get("frame") != "base_link" or c.get("units") != "m" or c.get("rgb_depth_aligned") is not True or c.get("depth_kind") != "distance_to_image_plane":
            raise ValueError("unknown: unsupported calibration convention")
        if any(float(d) != 0 for d in c.get("distortion", [])):
            raise ValueError("unknown: nonzero distortion requires rectification")
        uv = np.asarray(uv, float)
        if uv.shape != (2,) or not np.isfinite(uv).all():
            raise ValueError("uv must contain two finite pixels")
        u, v = np.rint(uv).astype(int)
        if not (0 <= u < self.width and 0 <= v < self.height):
            raise ValueError("pixel outside image")
        depth = np.frombuffer(self.depth, dtype="<u2").reshape(self.height, self.width)
        scale = float(c.get("depth_scale_m", 0.))
        fx, fy, cx, cy = (float(c[k]) for k in ("fx", "fy", "cx", "cy"))
        z = float(depth[v,u])*scale
        if not all(math.isfinite(x) for x in (z,fx,fy,cx,cy,scale)) or min(z,fx,fy,scale) <= 0:
            raise ValueError("unknown: invalid depth or intrinsics")
        T = np.asarray(c.get("optical_to_frame"), float)
        if T.shape != (4,4) or not np.isfinite(T).all() or not np.allclose(T[3], [0,0,0,1]) or not np.allclose(T[:3,:3].T@T[:3,:3], np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(T[:3,:3]), 1., atol=1e-5):
            raise ValueError("unknown: invalid optical transform")
        return {"xyz": (T@np.array([(u-cx)*z/fx, (v-cy)*z/fy, z, 1.]))[:3].tolist(), "frame": "base_link", "snapshot_id": self.rgb_id, "pixel": [int(u),int(v)]}


@dataclass(frozen=True)
class Snapshot:
    token: str
    timestamp: float | None
    instruction: str
    joints: tuple
    grippers: tuple
    waist: tuple
    head: tuple
    cameras: tuple[CameraSnapshot, ...]

    @classmethod
    def capture(cls, obs):
        cameras = []
        h = hashlib.sha256()
        for name in CAMERAS:
            image = obs.images.get(name)
            if image is None:
                continue
            depth = obs.images.get(name+"_depth")
            calibration = image.calibration or {}
            c = {key: calibration[key] for key in CALIBRATION_FIELDS if key in calibration}
            text = json.dumps(c, allow_nan=False, sort_keys=True)
            cameras.append(CameraSnapshot(name, bytes(image.data), image.width, image.height,
                                          image.snapshot_id, bytes(depth.data) if depth and depth.encoding == "RAW_UINT16" else None,
                                          depth.width if depth else 0, depth.height if depth else 0,
                                          depth.snapshot_id if depth else None, text))
            h.update(bytes(image.data)); h.update(text.encode())
            if depth: h.update(bytes(depth.data))
            h.update(str(image.snapshot_id).encode())
        arrays = tuple(tuple(float(v) for v in a) for a in (obs.arm_joints, obs.grippers, obs.waist_joints, obs.head_joints))
        if len(arrays[0]) != 14 or len(arrays[1]) != 2 or len(arrays[2]) != 5 or any(not math.isfinite(x) for a in arrays for x in a):
            raise ValueError("G2 requires finite 14 arm, 2 effector, and 5 waist joints")
        timestamp = obs.timestamps.get("states", obs.timestamps.get("head"))
        timestamp = float(timestamp) if isinstance(timestamp, (float, int)) and math.isfinite(timestamp) else None
        h.update(json.dumps([timestamp, arrays]).encode())
        return cls(h.hexdigest(), timestamp, str(obs.prompt), *arrays, tuple(cameras))

    def after(self, before):
        # No progression claim from changed commands, or repeated/stale timestamps.
        if self.timestamp is not None and before.timestamp is not None:
            return self.timestamp > before.timestamp
        return False  # changed opaque IDs alone do not prove monotonic freshness

    def state(self):
        return {"snapshot": self.token, "instruction": self.instruction,
                "joints": list(self.joints), "grippers_wire": list(self.grippers),
                "waist": list(self.waist), "head": list(self.head),
                "cameras": {c.name: {"snapshot_id":c.rgb_id, "width":c.width, "height":c.height,
                                     "calibration":json.loads(c.calibration_json)} for c in self.cameras}}

    def camera(self, name):
        for c in self.cameras:
            if c.name == name:
                return c
        raise ValueError("camera unavailable")
