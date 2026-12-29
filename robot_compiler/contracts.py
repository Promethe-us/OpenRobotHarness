"""Pure contracts and dataclasses for `robot_compiler`.

Zero robot-specific, simulator-specific, depth-sensor, or harness-specific imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

IntentKind = Literal[
    "TRANSIT",
    "APPROACH",
    "GRASP_CLOSE",
    "LIFT",
    "PLACE_OPEN",
    "INSERT",
    "EFFECTOR",
    "WAIT",
]

GripTransition = Literal["none", "closing", "opening"]

StopReason = Literal[
    "ALL_SAFE",
    "MISALIGNED",
    "WRONG_TARGET",
    "BAD_ORIENTATION",
    "COLLISION_RISK",
    "CALIBRATION_DRIFT",
    "OCCLUDED_UNCERTAIN",
    "POST_CONTACT_VERIFY",
    "KINEMATIC_ERROR",
]

STOP_REASONS: tuple[str, ...] = (
    "ALL_SAFE",
    "MISALIGNED",
    "WRONG_TARGET",
    "BAD_ORIENTATION",
    "COLLISION_RISK",
    "CALIBRATION_DRIFT",
    "OCCLUDED_UNCERTAIN",
    "POST_CONTACT_VERIFY",
)


@dataclass(frozen=True)
class SourceSpan:
    """Source location tying a compiled IR stage back to the agent's Python cell."""

    stage_id: str
    lineno: int
    end_lineno: int
    snippet: str
    iteration: int | None = None

    @property
    def label(self) -> str:
        base = f"{self.stage_id} [L{self.lineno}]"
        if self.iteration is not None:
            return f"{base}#{self.iteration}"
        return base


@dataclass
class StageOp:
    """Normalized IR operation queued inside a speculative compiler block."""

    op_id: int
    span: SourceSpan
    kind: str  # single_arm | dual_arm | effector | wait | dex_segments | custom
    arm: str | None = None
    intent: str = "TRANSIT"
    kwargs: dict[str, Any] = field(default_factory=dict)
    after_contact: bool = False
    dynamic: bool = False
    verify_mode: str = "auto"  # auto | skip | force
    summary: str = ""
    target_xyz: np.ndarray | None = None

    def short_summary(self) -> str:
        if self.summary:
            return self.summary
        if self.span.snippet:
            return self.span.snippet[:96]
        return f"{self.kind}({self.arm or ''})"


@dataclass
class EffectorGeometry3D:
    """Pure 3D geometry abstracting gripper inner walls, dex fingertips, and held objects."""

    arm: str
    grasp_xyz: np.ndarray  # shape (3,)
    segments: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    contact_pts: list[np.ndarray] = field(default_factory=list)
    held_box_segments: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    is_holding: bool = False
    grip_transition: str = "none"  # none | closing | opening
    inner_wall_loops: list[np.ndarray] = field(default_factory=list)
    contact_labels: list[str] = field(default_factory=list)
    contact_colors: list[tuple[int, int, int]] = field(default_factory=list)
    palm_xyz: np.ndarray | None = None
    finger_chains: list[tuple[str, tuple[int, int, int], np.ndarray]] = field(default_factory=list)
    render_mode: str = "inner_wall"  # inner_wall | dex_skeleton | fingertips | wireframe
    effector_kind: str = ""

    def all_points(self) -> np.ndarray:
        pts: list[np.ndarray] = [np.asarray(self.grasp_xyz, dtype=np.float64).reshape(3)]
        if self.palm_xyz is not None:
            pts.append(np.asarray(self.palm_xyz, dtype=np.float64).reshape(3))
        for _lbl, _col, chain in self.finger_chains:
            arr_c = np.asarray(chain, dtype=np.float64).reshape(-1, 3)
            for row in arr_c:
                pts.append(row)
        for loop in self.inner_wall_loops:
            arr = np.asarray(loop, dtype=np.float64).reshape(-1, 3)
            for row in arr:
                pts.append(row)
        for a, b in self.segments:
            pts.append(np.asarray(a, dtype=np.float64).reshape(3))
            pts.append(np.asarray(b, dtype=np.float64).reshape(3))
        for p in self.contact_pts:
            pts.append(np.asarray(p, dtype=np.float64).reshape(3))
        for a, b in self.held_box_segments:
            pts.append(np.asarray(a, dtype=np.float64).reshape(3))
            pts.append(np.asarray(b, dtype=np.float64).reshape(3))
        return np.vstack(pts)


@dataclass
class StageKinState:
    """Predicted 3D wireframe state at the end (and optional midpoint) of one stage."""

    stage_id: str
    arm: str
    tick_idx: int
    geometries: dict[str, EffectorGeometry3D]
    midpoint_geometries: dict[str, EffectorGeometry3D] | None = None
    target_xyz: np.ndarray | None = None
    path_xyz: dict[str, np.ndarray] = field(default_factory=dict)
    tip_paths_xyz: dict[str, list[tuple[tuple[int, int, int], np.ndarray]]] = field(default_factory=dict)


@dataclass
class PlannedRollout:
    """Result of Pass 1 deterministic kinematic dry-run planning (0 dispatches)."""

    ok_prefix_len: int
    total_ops: int
    stage_states: list[StageKinState]
    t0_geometries: dict[str, EffectorGeometry3D]
    planned_steps: int = 0
    cached_plan: Any = None
    failure_reason: str = ""
    alternatives: list[str] = field(default_factory=list)
    can_bisect: bool = False
    stage_tick_ranges: list[tuple[int, int]] = field(default_factory=list)


@dataclass(frozen=True)
class CameraMeta:
    """Calibrated RGB camera metadata (no depth fields)."""

    cam_id: str
    role: str  # "head" | "wrist"
    attached_arm: str | None
    width: int
    height: int
    fx: float
    project_enabled: bool = True


@dataclass
class DecisionResult:
    """Calibrated output from one System-1 decision model forward pass."""

    commit_probs: dict[int, float]
    stage_safe_probs: dict[int, float] = field(default_factory=dict)
    calibration_ok_prob: float = 1.0
    stop_reason: str = "ALL_SAFE"
    stop_reason_probs: dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    input_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict)
    fallback: str = ""


@dataclass
class CommitDecision:
    """Risk-controlled prefix selection computed from a DecisionResult."""

    k_star: int
    total_stages: int
    tail_prob: float
    threshold_used: float
    stop_reason: str
    calibration_ok: bool = True
    decision: DecisionResult | None = None
    advisory: str = ""


@dataclass
class CommitResult:
    """Result returned by ActionHostAdapter after physically executing a prefix."""

    ok: bool
    dispatches: int
    steps: int = 0
    reports: list[Any] = field(default_factory=list)
    error: str = ""


@dataclass
class CommitReceipt:
    """GDB-style breakpoint receipt returned to the coding agent after flush."""

    executed_stages: list[str]
    executed_lines: list[int]
    stopped_before_stage: str | None = None
    stopped_before_line: int | None = None
    stopped_snippet: str = ""
    stop_reason: str = "ALL_SAFE"
    tail_prob: float = 1.0
    dispatches: int = 0
    alternatives: list[str] = field(default_factory=list)
    conflict_image: np.ndarray | None = None
    summary_text: str = ""
    fallback: str = ""
    latency_ms: float = 0.0


class SpeculativeStop(BaseException):
    """Raised on mid-cell speculative truncation so dependent statements do not run."""

    def __init__(self, receipt: CommitReceipt) -> None:
        super().__init__(receipt.summary_text)
        self.receipt = receipt


@runtime_checkable
class KinematicAdapter(Protocol):
    """Embodiment-agnostic kinematics, dry-run planning, and 3D wireframe contract."""

    def table_z(self) -> float | None: ...

    def state_fingerprint(self) -> str: ...

    def initially_holding(self) -> dict[str, bool]: ...

    def dry_plan(self, ops: list[StageOp]) -> PlannedRollout: ...

    def effector_wireframe_3d(self, stage_state: StageKinState, arm: str) -> EffectorGeometry3D: ...


@runtime_checkable
class CameraRigAdapter(Protocol):
    """Pure RGB calibrated camera contract (zero depth dependency)."""

    def list_cameras(self) -> list[CameraMeta]: ...

    def get_rgb(self, cam_id: str) -> np.ndarray | None: ...

    def project(self, cam_id: str, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project (N, 3) world points -> (uv (N,2), z_cam (N,), in_front (N,))."""
        ...


@runtime_checkable
class ActionHostAdapter(Protocol):
    """Method-agnostic commit and visual feedback contract."""

    def task_text(self) -> str: ...

    def commit_prefix(self, ops_prefix: list[StageOp], cached_plan: Any) -> CommitResult: ...

    def queue_visual_feedback(self, img_rgb: np.ndarray, tag: str, caption: str) -> None: ...

    def is_dynamic_op(self, op: StageOp) -> bool: ...


@runtime_checkable
class DecisionModelClient(Protocol):
    """Pluggable System-1 multimodal decision model client."""

    def evaluate(
        self,
        *,
        filmstrip_jpegs: list[bytes],
        task_text: str,
        stage_manifest: list[dict[str, Any]],
        zone_descriptions: list[str],
        has_t0_arm_check: bool = False,
    ) -> DecisionResult: ...
