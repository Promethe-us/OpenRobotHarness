"""Embodiment registry: joint layout and gripper conventions per wire (robot_type, ee_type).

Ported from genie_sim `utils/name_utils.py` and `utils/infer_post_process.py` so the agent
can convert between wire values and semantic units exactly like the simulator does.
`arm_joint_states` concatenates left then right arm; `gripper_states` left then right.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .corobot import Observation, ProtocolError

G2_LEFT = tuple(f"idx2{i}_arm_l_joint{i}" for i in range(1, 8))
G2_RIGHT = tuple(f"idx6{i}_arm_r_joint{i}" for i in range(1, 8))
G2_WAIST = tuple(f"idx0{i}_body_joint{i}" for i in range(1, 6))
G2_HEAD = tuple(f"idx1{i}_head_joint{i}" for i in range(1, 4))
G1_LEFT = tuple(f"idx2{i}_arm_l_joint{i}" for i in range(1, 8))
G1_RIGHT = tuple(f"idx6{i}_arm_r_joint{i}" for i in range(1, 8))
G1_WAIST = ("idx02_body_joint2", "idx01_body_joint1")
G1_HEAD = ("idx11_head_joint1", "idx12_head_joint2")
ARX_LEFT = tuple(f"arm_l_joint{i}" for i in range(1, 7))
ARX_RIGHT = tuple(f"arm_r_joint{i}" for i in range(1, 7))
AGILEX_LEFT = tuple(f"arm_fl_joint{i}" for i in range(1, 7))
AGILEX_RIGHT = tuple(f"arm_fr_joint{i}" for i in range(1, 7))
WUJI_FINGERS = ("thumb", "index", "middle", "ring", "pinky")
WUJI_LEFT = tuple(f"hand_l_{f}_joint{j}" for f in WUJI_FINGERS for j in range(1, 5))
WUJI_RIGHT = tuple(f"hand_r_{f}_joint{j}" for f in WUJI_FINGERS for j in range(1, 5))


@dataclass(frozen=True)
class Embodiment:
    key: str
    robot_type: str
    ee_type: str
    arm_dof: int  # per side
    effector_dim: int  # per side
    arm_joint_names: tuple[str, ...]  # left then right
    waist_joint_names: tuple[str, ...]
    head_joint_names: tuple[str, ...]
    gripper_open_wire: float  # wire value = fully open
    gripper_closed_wire: float  # wire value = fully closed
    movable_arms: tuple[str, ...] = ("left", "right")  # ARX/Agilex: left arm is decorative
    supports_eef_abs: bool = True

    # -- gripper unit <-> wire (unit: 1.0 open .. 0.0 closed) --
    def _span(self) -> float:
        if not math.isfinite(self.gripper_open_wire) or not math.isfinite(self.gripper_closed_wire):
            raise ProtocolError(f"gripper convention unknown for embodiment {self.key!r}")
        return self.gripper_open_wire - self.gripper_closed_wire

    def unit_from_wire(self, v: float) -> float:
        """Semantic openness in [0, 1]; equals the simulator's raw joint / limit for the G2 omnipicker."""
        span = self._span()
        return min(max((v - self.gripper_closed_wire) / span, 0.0), 1.0)

    def wire_from_unit(self, unit: float) -> float:
        """Inverse of unit_from_wire; the simulator maps the wire value back with its own scale."""
        span = self._span()
        unit = min(max(float(unit), 0.0), 1.0)
        return self.gripper_closed_wire + unit * span

    def wire_is_closed(self, v: float, unit_threshold: float = 0.15) -> bool:
        return self.unit_from_wire(v) < unit_threshold


_EMBODIMENTS: dict[tuple[str, str], Embodiment] = {
    ("g2a_sim", "zhiyuan_gripper_omnipicker"): Embodiment(
        "G2_omnipicker", "g2a_sim", "zhiyuan_gripper_omnipicker", 7, 1, G2_LEFT + G2_RIGHT, G2_WAIST, G2_HEAD,
        # raw joint 0.785 rad = open, 0 = closed, sent sign-flipped (scale -1.0): -0.785 open .. 0 closed
        gripper_open_wire=-0.785, gripper_closed_wire=0.0,
    ),
    ("g2a_sim", "zhiyuan_gripper_ctek90d"): Embodiment(
        "G2_crsB_90d", "g2a_sim", "zhiyuan_gripper_ctek90d", 7, 1, G2_LEFT + G2_RIGHT, G2_WAIST, G2_HEAD,
        gripper_open_wire=1.0, gripper_closed_wire=0.0,  # passthrough, limit 0.78
    ),
    ("g2a_sim", "wuji"): Embodiment(
        "G2_crsB_wuji", "g2a_sim", "wuji", 7, 20, G2_LEFT + G2_RIGHT, G2_WAIST, G2_HEAD,
        gripper_open_wire=0.0, gripper_closed_wire=1.0,  # 20 finger joints per hand; unit conversion not meaningful
    ),
    ("a2d_sim", "zhiyuan_gripper_omnipicker"): Embodiment(
        "G1_omnipicker", "a2d_sim", "zhiyuan_gripper_omnipicker", 7, 1, G1_LEFT + G1_RIGHT, G1_WAIST, G1_HEAD,
        gripper_open_wire=-0.785, gripper_closed_wire=0.0,
    ),
    ("arx_sim", "arx_gripper"): Embodiment(
        "arx", "arx_sim", "arx_gripper", 6, 1, ARX_LEFT + ARX_RIGHT, (), (),
        gripper_open_wire=-3.5, gripper_closed_wire=0.0,  # travel 0.044 m, scale -3.5/0.044
        movable_arms=("right",), supports_eef_abs=False,  # registered for joint replay only
    ),
    ("agilex_sim", "agilex_gripper"): Embodiment(
        "agilex", "agilex_sim", "agilex_gripper", 6, 1, AGILEX_LEFT + AGILEX_RIGHT, (), (),
        gripper_open_wire=-3.5, gripper_closed_wire=0.0,  # travel 0.04 m, scale -3.5/0.04
        movable_arms=("right",), supports_eef_abs=False,
    ),
}
_BY_NAME = {e.key: e for e in _EMBODIMENTS.values()}
_ROBOT_TYPES = {e.robot_type for e in _EMBODIMENTS.values()}


def detect(obs: Observation) -> Embodiment:
    """Resolve the embodiment from the request tags.

    Current simulators send wire tags (`robot_type="g2a_sim"`, `ee_type=...`); real-probe requests drop a
    trailing `_sim`; legacy payloads carry the raw configuration name instead (e.g. the bundled
    `corobot_payload.pkl` says `G1_omnipicker` with an empty `ee_type`).
    """
    robot_type = obs.robot_type
    if robot_type not in _ROBOT_TYPES and robot_type.endswith("_sim"):
        robot_type = robot_type[: -len("_sim")]
    by_tags = _EMBODIMENTS.get((robot_type, obs.ee_type))
    if by_tags is not None:
        return by_tags
    if obs.robot_type in _BY_NAME:
        return _BY_NAME[obs.robot_type]
    # Unregistered configuration: derive the layout from the state vectors; the gripper convention stays unknown.
    arm, grip = obs.arm_joints, obs.grippers
    if not arm or len(arm) % 2 or not grip or len(grip) % 2:
        raise ProtocolError(f"unknown embodiment {obs.robot_type!r}/{obs.ee_type!r} and inconsistent state layout")
    half = len(arm) // 2
    return Embodiment(
        obs.robot_type, obs.robot_type, obs.ee_type, half, len(grip) // 2,
        tuple(f"left_{i}" for i in range(half)) + tuple(f"right_{i}" for i in range(half)),
        tuple(f"waist_{i}" for i in obs.waist_joints), tuple(f"head_{i}" for i in obs.head_joints),
        gripper_open_wire=float("nan"), gripper_closed_wire=float("nan"), supports_eef_abs=False,
    )


SEASON_I_EMBODIMENT = _EMBODIMENTS[("g2a_sim", "zhiyuan_gripper_omnipicker")]
