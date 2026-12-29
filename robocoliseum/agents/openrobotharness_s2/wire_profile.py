"""Public wire routing and latency guidance for an official relay deployment."""
from dataclasses import dataclass

from rc.corobot import ProtocolError
from rc.embodiment import detect

from .core_hw.urdf_spec import EMBODIMENT_SPECS

OFFICIAL_RELAY_ACTION_BUDGET_S: float = 80.0
MUJOCO_RELAY_ACTION_BUDGET_S: float = 50.0
OFFICIAL_RELAY_PROMPT_MODE: str = "default"


def resolve_runtime_relay_budget_s(base_budget_s: float, runtime: str | None) -> float:
    """Cap MuJoCo episodes to 50.0s (under its 60.0s native recv timeout) while keeping 80.0s on Isaac/libuipc/Newton."""
    b = float(base_budget_s or 0.0)
    if b <= 0.0:
        return 0.0
    if str(runtime or "").strip().lower() == "mujoco":
        return min(b, MUJOCO_RELAY_ACTION_BUDGET_S)
    return b


RELAY_PROMPT = """Official run: the relay enforces a wall-clock reply window per observation. Initial views and the task card are already queued—act on them immediately without idle narration or `inspect.signature` probing turns. First localize via 0-dispatch `cad.locate_3d(..., cam='auto')` / depth geometry (avoid brittle ad-hoc RGB color thresholds on dark or patterned surfaces), check IK, and batch a coherent 2-4 step local phase (`>= 10 mm` clearance, e.g. approach -> descend -> grasp with `hold_ticks`, or verified free-space carry to hover) in one Python cell so the pre-execution batch compiler checks kinematics/OBB clearance and fuses safe stages into 1 dispatch (on `KINEMATIC_ERROR`, inspect fresh views and resume from the stopped stage). Keep post-grasp lift checks (`check_follow`) and `< 10 mm` tight mating/insertion hover, uncalibrated RGB contact, or in-hand re-indexing in short closed-loop cells using `cad.relative_servo_align` / `cad.compliant_insert`; when an object starts inverted upside-down, prefer a controlled bimanual handoff/re-grasp over a single-arm 180-deg mid-air wrist twist. Call finish() immediately once verified, and never send dummy waits or blind replay guesses."""

_FIXED_RUNTIMES = frozenset(("libuipc", "newton", "mujoco"))
_RUNTIMES = _FIXED_RUNTIMES | {"isaac"}
_90D = frozenset(("G2_crsB_90d", "G2_crsB_90d_wbc"))

@dataclass(frozen=True)
class WireRoute:
    runtime: str
    robot_config: str
    explicit_config: bool = False

def _alias(name):
    return str(name or "").strip().casefold().removesuffix(".yaml")

def infer_wire_route(obs):
    """Resolve runtime and robot_config strictly from live wire metadata."""
    emb = detect(obs)
    if len(obs.arm_joints) != 2*emb.arm_dof or len(obs.grippers) != 2*emb.effector_dim:
        raise ProtocolError(f"Inconsistent arm or effector layout for {emb.key!r}")
    if emb.key not in EMBODIMENT_SPECS:
        raise ProtocolError(f"Unregistered robot tags {obs.robot_type!r}/{obs.ee_type!r}")

    compatible = _90D if emb.key in _90D else {emb.key}
    hint = next((_alias(obs.raw[k]) for k in ("runtime","backend")
                 if k in obs.raw and _alias(obs.raw[k]) in _RUNTIMES), None)
    action = obs.raw.get("action_contract")
    if isinstance(action, dict) and "hand_target_limit_policy" in action and "physics_hz" in action:
        if hint and hint != "mujoco":
            raise ProtocolError("Conflicting native backend metadata")
        hint = "mujoco"
    explicit = obs.raw.get("robot_config")
    if explicit is not None:
        if explicit not in compatible:
            raise ProtocolError(f"Robot config {explicit!r} conflicts with wire embodiment {emb.key!r}")
    # Both G2 90D wire layouts expose the same placeholder chassis vector.
    # Only an explicit compatible config can enable WBC.
    return WireRoute(hint or "isaac", explicit or ("G2_crsB_90d" if emb.key in _90D else emb.key), explicit is not None)
