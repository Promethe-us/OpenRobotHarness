"""Synthetic pure-RGB robot rig (pinhole + fisheye) for fast unit testing."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from ..contracts import (
    CameraMeta,
    CommitResult,
    EffectorGeometry3D,
    PlannedRollout,
    StageKinState,
    StageOp,
)


from ..effector_profiles import make_gripper_inner_wall_3d


def make_jaw_wireframe_3d(
    arm: str,
    grasp_xyz: np.ndarray,
    *,
    rot_world: np.ndarray | None = None,
    jaw_gap_m: float = 0.08,
    finger_len_m: float = 0.055,
    wrist_back_m: float = 0.045,
    is_holding: bool = False,
    grip_transition: str = "none",
    held_box_size: tuple[float, float, float] | None = None,
    profile_name: str = "ctek90d",
    pad_advance_m: float = 0.0,
) -> EffectorGeometry3D:
    """Delegate to embodiment-specific inner-wall contours (default `ctek90d`)."""
    _ = (finger_len_m, wrist_back_m)
    return make_gripper_inner_wall_3d(
        arm,
        grasp_xyz,
        profile_name=profile_name,
        rot_world=rot_world,
        jaw_gap_m=jaw_gap_m,
        pad_advance_m=pad_advance_m,
        is_holding=is_holding,
        grip_transition=grip_transition,
        held_box_size=held_box_size,
    )


def _look_at_T_opt_world(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """Return 4x4 world->optical-camera transform (OpenCV: +X right, +Y down, +Z forward)."""
    fwd = target - eye
    fwd = fwd / max(1e-9, float(np.linalg.norm(fwd)))
    right = np.cross(fwd, up)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    right = right / float(np.linalg.norm(right))
    down = np.cross(fwd, right)
    R_w2o = np.vstack([right, down, fwd])
    t = -R_w2o @ eye
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_w2o
    T[:3, 3] = t
    return T


class MockCamera:
    """Synthetic pinhole or fisheye camera matching OpenCV distortion math."""

    def __init__(
        self,
        meta: CameraMeta,
        T_opt_world: np.ndarray,
        rgb: np.ndarray,
        *,
        fy: float | None = None,
        cx: float | None = None,
        cy: float | None = None,
        distortion_model: str = "pinhole",
        dist_coeffs: np.ndarray | None = None,
    ) -> None:
        self.meta = meta
        self.T_opt_world = np.asarray(T_opt_world, dtype=np.float64).reshape(4, 4)
        self.rgb = np.asarray(rgb, dtype=np.uint8)
        self.fx = float(meta.fx)
        self.fy = float(meta.fx if fy is None else fy)
        self.cx = float(meta.width * 0.5 if cx is None else cx)
        self.cy = float(meta.height * 0.5 if cy is None else cy)
        self.distortion_model = distortion_model
        self.dist_coeffs = None if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64).ravel()

    def project(self, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
        if pts.shape[0] == 0:
            return np.zeros((0, 2)), np.zeros((0,)), np.zeros((0,), dtype=bool)
        cam = (self.T_opt_world[:3, :3] @ pts.T).T + self.T_opt_world[:3, 3]
        z = cam[:, 2]
        in_front = z > 1e-4
        if self.distortion_model == "fisheye" and self.dist_coeffs is not None and self.dist_coeffs.size == 4:
            k1, k2, k3, k4 = [float(x) for x in self.dist_coeffs]
            rho = np.hypot(cam[:, 0], cam[:, 1])
            theta = np.arctan2(rho, np.maximum(z, 1e-6))
            t2 = theta * theta
            theta_d = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
            safe_rho = np.where(rho > 1e-9, rho, 1.0)
            scale = np.where(rho > 1e-9, theta_d / safe_rho, 1.0)
            u = self.fx * cam[:, 0] * scale + self.cx
            v = self.fy * cam[:, 1] * scale + self.cy
            return np.column_stack([u, v]), z, in_front
        safe_z = np.where(np.abs(z) > 1e-6, z, 1e-6)
        u = self.fx * (cam[:, 0] / safe_z) + self.cx
        v = self.fy * (cam[:, 1] / safe_z) + self.cy
        return np.column_stack([u, v]), z, in_front


class MockCameraRig:
    """Synthetic multi-view camera rig with head + own_wrist + other_wrist."""

    def __init__(
        self,
        *,
        table_z: float = 0.73,
        object_xyz: tuple[float, float, float] = (0.60, 0.08, 0.75),
        include_other_wrist: bool = True,
        fisheye_wrist: bool = False,
        own_wrist_project_enabled: bool = True,
    ) -> None:
        self.cams: dict[str, MockCamera] = {}
        obj_p = np.asarray(object_xyz, dtype=np.float64)

        def _make_bg(cam_id: str, w: int, h: int, T_ow: np.ndarray, fx: float, dmodel: str = "pinhole", dcoef: np.ndarray | None = None) -> MockCamera:
            img = np.full((h, w, 3), 210, dtype=np.uint8)
            img[: h // 3, :] = (165, 175, 190)  # backdrop
            cam_tmp = MockCamera(
                CameraMeta(cam_id, "head" if cam_id == "head" else "wrist", None, w, h, fx),
                T_ow,
                img,
                distortion_model=dmodel,
                dist_coeffs=dcoef,
            )
            uv_o, z_o, f_o = cam_tmp.project(obj_p.reshape(1, 3))
            if f_o[0] and z_o[0] > 0.05:
                r_px = max(6, int(round(fx * 0.03 / float(z_o[0]))))
                cv2.circle(img, (int(round(uv_o[0, 0])), int(round(uv_o[0, 1]))), r_px, (215, 65, 55), -1)
            return MockCamera(
                CameraMeta(
                    cam_id,
                    "head" if cam_id == "head" else "wrist",
                    ("left" if cam_id == "left_wrist" else ("right" if cam_id == "right_wrist" else None)),
                    w,
                    h,
                    fx,
                    project_enabled=(own_wrist_project_enabled if cam_id == "right_wrist" else True),
                ),
                T_ow,
                img,
                distortion_model=dmodel,
                dist_coeffs=dcoef,
            )

        self.cams["head"] = _make_bg(
            "head", 640, 400, _look_at_T_opt_world(np.array([0.05, 0.0, 1.35]), np.array([0.60, 0.0, table_z])), fx=480.0
        )
        self.cams["right_wrist"] = _make_bg(
            "right_wrist",
            640,
            480,
            _look_at_T_opt_world(np.array([0.52, -0.14, 1.02]), obj_p),
            fx=420.0,
            dmodel=("fisheye" if fisheye_wrist else "pinhole"),
            dcoef=(np.array([-0.05, 0.01, 0.0, 0.0]) if fisheye_wrist else None),
        )
        if include_other_wrist:
            self.cams["left_wrist"] = _make_bg(
                "left_wrist",
                640,
                480,
                _look_at_T_opt_world(np.array([0.48, 0.36, 1.02]), obj_p),
                fx=420.0,
            )

    def list_cameras(self) -> list[CameraMeta]:
        return [c.meta for c in self.cams.values()]

    def get_rgb(self, cam_id: str) -> np.ndarray | None:
        c = self.cams.get(cam_id)
        return None if c is None else c.rgb

    def project(self, cam_id: str, pts_world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.cams[cam_id].project(pts_world)


class MockKinematicAdapter:
    """Analytic mock kinematic adapter supporting IK failure, tick overflow, and cache checks."""

    def __init__(
        self,
        *,
        table_z: float = 0.73,
        max_ticks_per_batch: int = 160,
        ticks_per_op: int = 25,
        fail_at_op_index: int | None = None,
        t0_right_xyz: tuple[float, float, float] = (0.52, -0.12, 0.92),
        t0_left_xyz: tuple[float, float, float] = (0.48, 0.32, 0.92),
    ) -> None:
        self._table_z = float(table_z)
        self.max_ticks_per_batch = int(max_ticks_per_batch)
        self.ticks_per_op = int(ticks_per_op)
        self.fail_at_op_index = fail_at_op_index
        self.t0_xyz = {
            "left": np.asarray(t0_left_xyz, dtype=np.float64),
            "right": np.asarray(t0_right_xyz, dtype=np.float64),
        }
        self._holding = {"left": False, "right": False}
        self._seq = 1
        self.dry_plan_calls = 0

    def table_z(self) -> float:
        return self._table_z

    def state_fingerprint(self) -> str:
        return f"mock_seq_{self._seq}"

    def initially_holding(self) -> dict[str, bool]:
        return dict(self._holding)

    def dry_plan(self, ops: list[StageOp]) -> PlannedRollout:
        self.dry_plan_calls += 1
        t0_geos = {
            arm: make_jaw_wireframe_3d(arm, xyz, jaw_gap_m=0.08, is_holding=self._holding[arm])
            for arm, xyz in self.t0_xyz.items()
        }
        states: list[StageKinState] = []
        tick_ranges: list[tuple[int, int]] = []
        cur_xyz = {a: v.copy() for a, v in self.t0_xyz.items()}
        cur_hold = dict(self._holding)
        total_ticks = 0

        for idx, op in enumerate(ops):
            arm = op.arm or "right"
            if self.fail_at_op_index is not None and idx == self.fail_at_op_index:
                return PlannedRollout(
                    ok_prefix_len=idx,
                    total_ops=len(ops),
                    stage_states=states,
                    t0_geometries=t0_geos,
                    planned_steps=total_ticks,
                    failure_reason=f"ik_unreachable_at_{op.span.stage_id}",
                    alternatives=["try yaw+30deg", "lower target z by 2cm"],
                    can_bisect=False,
                    stage_tick_ranges=tick_ranges,
                )
            op_ticks = int(op.kwargs.get("steps", self.ticks_per_op))
            if total_ticks + op_ticks > self.max_ticks_per_batch and len(ops) > 1:
                return PlannedRollout(
                    ok_prefix_len=idx,
                    total_ops=len(ops),
                    stage_states=states,
                    t0_geometries=t0_geos,
                    planned_steps=total_ticks + op_ticks,
                    failure_reason="chain_exceeds_max_ticks",
                    can_bisect=True,
                    stage_tick_ranges=tick_ranges,
                )
            tgt = op.target_xyz if op.target_xyz is not None else cur_xyz[arm]
            gap = 0.03 if op.intent == "GRASP_CLOSE" else (0.085 if op.intent == "PLACE_OPEN" else (0.03 if cur_hold[arm] else 0.08))
            tr = "closing" if op.intent == "GRASP_CLOSE" else ("opening" if op.intent == "PLACE_OPEN" else "none")
            if op.intent == "GRASP_CLOSE":
                cur_hold[arm] = True
            elif op.intent == "PLACE_OPEN":
                cur_hold[arm] = False
            prev_arm_xyz = cur_xyz[arm].copy()
            cur_xyz[arm] = np.asarray(tgt, dtype=np.float64).reshape(3)
            geos = {
                a: make_jaw_wireframe_3d(
                    a,
                    cur_xyz[a],
                    jaw_gap_m=(gap if a == arm else 0.08),
                    is_holding=cur_hold[a],
                    grip_transition=(tr if a == arm else "none"),
                    held_box_size=((0.04, 0.04, 0.05) if cur_hold[a] else None),
                )
                for a in ("left", "right")
            }
            path_arm = np.linspace(prev_arm_xyz, cur_xyz[arm], 8)
            tick_ranges.append((total_ticks, total_ticks + op_ticks))
            total_ticks += op_ticks
            states.append(
                StageKinState(
                    stage_id=op.span.stage_id,
                    arm=arm,
                    tick_idx=total_ticks,
                    geometries=geos,
                    target_xyz=cur_xyz[arm].copy(),
                    path_xyz={arm: path_arm},
                )
            )
        return PlannedRollout(
            ok_prefix_len=len(ops),
            total_ops=len(ops),
            stage_states=states,
            t0_geometries=t0_geos,
            planned_steps=total_ticks,
            cached_plan={"ticks": total_ticks, "count": len(ops)},
            stage_tick_ranges=tick_ranges,
        )

    def effector_wireframe_3d(self, stage_state: StageKinState, arm: str) -> EffectorGeometry3D:
        return stage_state.geometries[arm]


class MockActionHost:
    """Mock execution host tracking committed prefixes and feedback images."""

    def __init__(self, task: str = "Pick up the red mug") -> None:
        self._task = task
        self.committed: list[list[StageOp]] = []
        self.cached_plans: list[Any] = []
        self.visual_feedback: list[tuple[np.ndarray, str, str]] = []

    def task_text(self) -> str:
        return self._task

    def commit_prefix(self, ops_prefix: list[StageOp], cached_plan: Any) -> CommitResult:
        self.committed.append(list(ops_prefix))
        self.cached_plans.append(cached_plan)
        reps = [{"ok": True, "stage": op.span.stage_id} for op in ops_prefix]
        return CommitResult(ok=True, dispatches=1, steps=len(ops_prefix) * 20, reports=reps)

    def queue_visual_feedback(self, img_rgb: np.ndarray, tag: str, caption: str) -> None:
        self.visual_feedback.append((img_rgb, tag, caption))

    def is_dynamic_op(self, op: StageOp) -> bool:
        return bool(op.kwargs.get("dynamic", False))
