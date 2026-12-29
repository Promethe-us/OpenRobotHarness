"""Embodiment- and method-agnostic speculative robot action compiler.

Pure RGB + URDF kinematics + deterministic IR compilation + calibrated
System-1 decision model prefix commit (zero 2.5D heightfields, zero depth).
"""

from .compiler import CompilerConfig, SpeculativeRobotCompiler
from .contracts import (
    ActionHostAdapter,
    CameraMeta,
    CameraRigAdapter,
    CommitDecision,
    CommitReceipt,
    CommitResult,
    DecisionModelClient,
    DecisionResult,
    EffectorGeometry3D,
    KinematicAdapter,
    PlannedRollout,
    SourceSpan,
    SpeculativeStop,
    StageKinState,
    StageOp,
)

from .effector_profiles import (
    DEX_FINGER_COLORS_RGB,
    GRIPPER_INNER_WALL_PROFILES,
    GripperInnerWallProfile,
    JawInnerWallSpec,
    make_dex_fingertips_3d,
    make_dex_skeleton_3d,
    make_gripper_inner_wall_3d,
    register_gripper_profile,
    resolve_gripper_profile,
)

__all__ = [
    "ActionHostAdapter",
    "CameraMeta",
    "CameraRigAdapter",
    "CommitDecision",
    "CommitReceipt",
    "CommitResult",
    "CompilerConfig",
    "DEX_FINGER_COLORS_RGB",
    "DecisionModelClient",
    "DecisionResult",
    "EffectorGeometry3D",
    "GRIPPER_INNER_WALL_PROFILES",
    "GripperInnerWallProfile",
    "JawInnerWallSpec",
    "KinematicAdapter",
    "PlannedRollout",
    "SourceSpan",
    "SpeculativeRobotCompiler",
    "SpeculativeStop",
    "StageKinState",
    "StageOp",
    "make_dex_fingertips_3d",
    "make_dex_skeleton_3d",
    "make_gripper_inner_wall_3d",
    "register_gripper_profile",
    "resolve_gripper_profile",
]
