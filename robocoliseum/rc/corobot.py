"""CoRobot MessagePack codec: simulator observation request in, action chunk out.

Mirrors genie_sim `benchmark/policy/corobotpolicy.py` (get_payload / _parse_result) and
`utils/eef_control.py`. The simulator blocks on every inference round-trip and accepts
exactly one response per request, so encoding must never raise on the hot path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import msgpack
import numpy as np

CAMERAS = ("head", "hand_left", "hand_right")  # wire camera names (payload keys)
DEPTH_SCALE_M = 0.001  # depth is uint16 millimetres


class ProtocolError(ValueError):
    """The request or response violates the CoRobot contract."""


def _unpack_ndarray(obj: Any) -> Any:
    # The simulator packs plain MessagePack; the bundled check_inference.py probe may
    # send numpy-tagged arrays instead. Accept both.
    if isinstance(obj, dict) and b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if isinstance(obj, dict) and b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


def _to_native(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot MessagePack-encode {type(value).__name__}")


@dataclass
class Image:
    encoding: str  # "JPEG" or "RAW_UINT16"
    data: bytes
    height: int
    width: int
    calibration: dict | None = None
    snapshot_id: str | None = None

    def to_rgb(self) -> np.ndarray:
        import cv2  # local import: keep module import cheap

        bgr = cv2.imdecode(np.frombuffer(self.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ProtocolError(f"cannot decode {self.encoding} image {self.width}x{self.height}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def to_depth_m(self) -> np.ndarray:
        if self.encoding != "RAW_UINT16":
            raise ProtocolError(f"not a depth record: {self.encoding}")
        depth = np.frombuffer(self.data, dtype="<u2").reshape(self.height, self.width)
        return depth.astype(np.float32) * DEPTH_SCALE_M


@dataclass
class Observation:
    """One `infer` request. Field presence follows the main Isaac client."""

    raw: dict[str, Any]
    timestamps: dict[str, int]
    images: dict[str, Image]
    prompt: str
    robot_type: str
    ee_type: str
    task_name: str
    episode_idx: int
    episode_done: bool
    segments: list[str] = field(default_factory=list)
    history: dict | None = None
    payload_size: int = 0

    # -- states (may be empty lists for unsupported groups) --
    @property
    def states(self) -> dict[str, Any]:
        return self.raw.get("states") or {}

    @property
    def arm_joints(self) -> list[float]:
        return [float(v) for v in (self.states.get("arm_joint_states") or [])]

    @property
    def grippers(self) -> list[float]:
        return [float(v) for v in (self.states.get("gripper_states") or [])]

    @property
    def head_joints(self) -> list[float]:
        return [float(v) for v in (self.states.get("head_joint_states") or [])]

    @property
    def waist_joints(self) -> list[float]:
        return [float(v) for v in (self.states.get("waist_joint_states") or [])]

    @property
    def chassis(self) -> list[float]:
        return [float(v) for v in (self.states.get("chassis_states") or [])]

    def arm(self, side: str, arm_dof: int = 7) -> list[float]:
        arm = self.arm_joints
        return arm[:arm_dof] if side == "left" else arm[arm_dof : 2 * arm_dof]

    def gripper(self, side: str) -> float:
        g = self.grippers
        return g[0] if side == "left" else g[-1]

    def eef_pose(self, side: str, frame: str = "base_link") -> tuple[list[float], list[float]] | None:
        """EEF [x,y,z] + [qx,qy,qz,qw] in `frame` ("base_link" or "arm_base_link"), or None."""
        end_pose = self.states.get("end_pose") or {}
        arm_frame = end_pose.get(frame) or {}
        pose = arm_frame.get(f"{side}_arm")
        if not pose:
            return None
        return list(map(float, pose["position"])), list(map(float, pose["orientation"]))

    def rgb(self, camera: str) -> np.ndarray:
        return self.images[camera].to_rgb()

    def depth(self, camera: str) -> np.ndarray | None:
        depth = self.images.get(f"{camera}_depth")
        return None if depth is None else depth.to_depth_m()

    def calibration(self, camera: str) -> dict | None:
        calibration = self.images[camera].calibration
        if not calibration or not calibration.get("available"):
            return None
        return calibration


def decode_request(payload: bytes) -> Observation:
    """Decode one binary `{"method": "infer", "params": {...}}` request."""
    try:
        envelope = msgpack.unpackb(payload, raw=False, object_hook=_unpack_ndarray)
    except Exception as exc:  # noqa: BLE001
        raise ProtocolError(f"cannot decode request: {exc}") from exc
    if not isinstance(envelope, dict) or envelope.get("method") != "infer":
        raise ProtocolError(f"unexpected envelope: {envelope if not isinstance(envelope, dict) else envelope.get('method')}")
    params = envelope.get("params") or {}
    images: dict[str, Image] = {}
    for name, record in (params.get("images") or {}).items():
        if not isinstance(record, dict) or "image_data" not in record:
            continue
        data = record["image_data"]
        if not isinstance(data, bytes):
            data = bytes(data)
        images[name] = Image(
            encoding=str(record.get("encoding", "JPEG")),
            data=data,
            height=int(record.get("height", 0)),
            width=int(record.get("width", 0)),
            calibration=record.get("calibration"),
            snapshot_id=record.get("snapshot_id"),
        )
    return Observation(
        raw=params,
        timestamps=dict(params.get("timestamps") or {}),
        images=images,
        prompt=str(params.get("prompt") or ""),
        robot_type=str(params.get("robot_type") or ""),
        ee_type=str(params.get("ee_type") or ""),
        task_name=str(params.get("task_name") or ""),
        episode_idx=int(params.get("episode_idx") or 0),
        episode_done=bool(params.get("episode_done", False)),
        segments=[str(s) for s in (params.get("segments") or [])],
        history=params.get("history"),
        payload_size=len(payload),
    )


def encode_result(result: dict[str, Any]) -> bytes:
    """Encode `{"result": {...}}`. Lists of Python floats only; numpy is converted."""
    try:
        return msgpack.packb({"result": result}, use_bin_type=True, default=_to_native)
    except Exception as exc:  # noqa: BLE001
        raise ProtocolError(f"cannot encode result: {exc}") from exc


def encode_error(message: str) -> bytes:
    return msgpack.packb({"error": str(message)}, use_bin_type=True)


def joint_chunk(values: list[float], horizon: int) -> dict[str, Any]:
    """`{kind: JOINT_ABS, values: H x values}`."""
    row = [float(v) for v in values]
    return {"kind": "JOINT_ABS", "values": [list(row) for _ in range(horizon)]}


def hold_result(obs: Observation, horizon: int = 30) -> dict[str, Any]:
    """Hold-still chunk at the observed joint state (same shape as scripts/fake_infer_server.py)."""
    arm, grip = obs.arm_joints, obs.grippers
    half_arm, half_grip = len(arm) // 2, max(len(grip) // 2, 1)
    return {
        "left_arm": joint_chunk(arm[:half_arm], horizon),
        "right_arm": joint_chunk(arm[half_arm:], horizon),
        "left_effector": [[*grip[:half_grip]]] * horizon if grip else [[0.0]] * horizon,
        "right_effector": [[*grip[half_grip : 2 * half_grip]]] * horizon if grip else [[0.0]] * horizon,
    }


def _chunk(values: Any, label: str, width: int | None) -> int:
    """Validate a rectangular finite numeric [H, W] chunk; return H."""
    if not isinstance(values, list) or not values or not isinstance(values[0], list) or not values[0]:
        raise ProtocolError(f"{label}: expected a nonempty 2D chunk")
    w = len(values[0])
    if width is not None and w != width:
        raise ProtocolError(f"{label}: expected width {width}, got {w}")
    for row in values:
        if not isinstance(row, list) or len(row) != w:
            raise ProtocolError(f"{label}: ragged chunk")
        for v in row:
            if type(v) not in (int, float) or not math.isfinite(v):
                raise ProtocolError(f"{label}: non-finite or non-numeric value {v!r}")
    return len(values)


def validate_result(result: dict[str, Any], arm_dof: int = 7, effector_dim: int = 1) -> int:
    """Enforce everything `CoRobotPolicy._parse_result` and the official relay reject. Returns H."""
    horizon: int | None = None
    kinds = []
    for key in ("left_arm", "right_arm"):
        block = result.get(key)
        if not isinstance(block, dict) or "values" not in block:
            raise ProtocolError(f"{key}: required action block with 'values'")
        kind = block.get("kind", "JOINT_ABS")
        if kind not in ("JOINT_ABS", "EEF_ABS"):
            raise ProtocolError(f"{key}: unsupported kind {kind!r}")
        kinds.append(kind)
        h = _chunk(block["values"], key, 7 if kind == "EEF_ABS" else arm_dof)
        if horizon is None:
            horizon = h
        elif h != horizon:
            raise ProtocolError(f"{key}: horizon {h} != {horizon}")
    if kinds[0] != kinds[1]:
        raise ProtocolError("left/right arm kinds must match")
    for key in ("left_effector", "right_effector"):
        h = _chunk(result.get(key), key, effector_dim)
        if h != horizon:
            raise ProtocolError(f"{key}: horizon {h} != {horizon}")
    for key in ("waist", "head", "wheels"):
        if key in result and result[key] is not None:
            block = result[key]
            h = _chunk(block["values"] if isinstance(block, dict) else block, key, None)
            if h != horizon:
                raise ProtocolError(f"{key}: horizon {h} != {horizon}")
    assert horizon is not None
    return horizon
