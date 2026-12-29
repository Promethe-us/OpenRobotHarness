"""Freehand_1214_F_WorldFirst episode context & clean module exports."""

from __future__ import annotations

import math
from typing import Any

from core_hw.records import Records
from core_hw.urdf_spec import RobotSpec
from .act import (
    CADActReport,
    CADActionEngine,
    SERVO_DEFAULT_TOL_PX,
    VISUAL_ALIGN_MAX_HOPS,
    VISUAL_ALIGN_TOL_MM,
    VISUAL_ALIGN_TOL_PX,
)
from .commit_witness import CommitWitnessRing
from .curobo_client import CuroboClient
from .perceive import CADPerception, StereoPoint
from .preview import CADPreviewEngine
from .workspace_field import WorkspaceElevationField

_ACTIVE_CTX: CADTwinContext | None = None


class CADTwinContext:
    """Episode-scoped `cad` runtime bound to `EpisodeKernelServer`."""

    def __init__(self, robot: RobotSpec, cfg: dict[str, Any], rec: Records):
        self.robot = robot
        self.cfg = cfg
        self.rec = rec
        self.perceive = CADPerception(robot)
        self.graph = self.perceive.graph
        self.act = CADActionEngine(robot, self.perceive)
        self.curobo = self.act.curobo
        self.perceive.act_engine = self.act
        self.preview_engine = CADPreviewEngine(robot, self.act)
        self.runtime: Any = None

    def bind_runtime(self, runtime: Any) -> None:
        global _ACTIVE_CTX
        _ACTIVE_CTX = self
        self.runtime = runtime
        self.perceive.bind_runtime(runtime)
        self.act.bind_runtime(runtime)
        g = globals()
        g["graph"] = self.graph
        g["perceive"] = self.perceive
        g["act"] = self.act
        g["curobo"] = self.curobo
        g["robot"] = self.robot

    def state(self) -> dict[str, Any]:
        import json
        p = self.rec.obs_dir / "state.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

    def snapshot(self) -> Any:
        if self.runtime is None:
            raise RuntimeError("Episode runtime not bound to CADTwinContext")
        return self.runtime.latest_snapshot()

    def cameras(self) -> dict[str, Any]:
        return self.robot.cameras_for(self.snapshot())

    def top_down_pose(self, arm: str, xyz: Any, yaw_rad: float = 0.0, pitch_rad: float = math.pi * 0.5) -> Any:
        return self.robot.top_down_pose(arm, xyz, yaw_rad=yaw_rad, pitch_rad=pitch_rad)

    def locate_3d(
        self,
        uv: Any,
        cam: str = "head",
        cams: tuple[str, ...] = ("head", "left_wrist", "right_wrist"),
    ) -> Any:
        return self.perceive.locate_3d(uv, cam=cam, cams=cams)

    def workspace_height(self, xy: Any = None, *, refresh: bool = True) -> Any:
        return self.perceive.workspace_height(xy=xy, refresh=refresh)

    def triangulate(
        self,
        cam1: str,
        uv1: list[float] | tuple[float, float],
        cam2: str,
        uv2: list[float] | tuple[float, float],
        uid: str | None = None,
        kind: str = "point",
    ) -> StereoPoint:
        return self.perceive.triangulate(cam1, uv1, cam2, uv2, uid=uid, kind=kind)

    def scan_scene(
        self,
        targets: list[str] | str | None = None,
        cams: tuple[str, ...] = ("head", "left_wrist", "right_wrist"),
        queue_view: bool = False,
    ) -> dict[str, Any]:
        return self.perceive.scan_scene(targets=targets, cams=cams, queue_view=queue_view)

    def wrist_stereo_3d(
        self,
        arm: str,
        uv: Any,
        baseline_m: float | None = None,
        return_back: bool = True,
    ) -> Any:
        return self.perceive.wrist_stereo_3d(arm, uv, baseline_m=baseline_m, return_back=return_back)

    def calibrate_held_tip(
        self,
        arm: str,
        head_uv: tuple[float, float] | list[float] | None = None,
        obs_uv: tuple[float, float] | list[float] | None = None,
        observer_cam: str | None = None,
        *,
        head_tip_uv: tuple[float, float] | list[float] | None = None,
        obs_tip_uv: tuple[float, float] | list[float] | None = None,
        observer_arm: str | None = None,
        obs_cam: str | None = None,
        xyz: Any = None,
        cam1: str = "head",
        far_head_uv: Any = None,
        far_obs_uv: Any = None,
        far_xyz: Any = None,
    ) -> Any:
        return self.perceive.calibrate_held_tip(
            arm,
            head_uv=head_uv,
            obs_uv=obs_uv,
            observer_cam=observer_cam if observer_cam is not None else obs_cam,
            head_tip_uv=head_tip_uv,
            obs_tip_uv=obs_tip_uv,
            observer_arm=observer_arm,
            xyz=xyz,
            cam1=cam1,
            far_head_uv=far_head_uv,
            far_obs_uv=far_obs_uv,
            far_xyz=far_xyz,
        )

    def zoom(
        self,
        cam: str = "head",
        uv_or_box: Any = None,
        scale: float = 2.0,
        size_px: tuple[int, int] | None = None,
        queue_view: bool = True,
    ) -> Any:
        return self.perceive.zoom(cam=cam, uv_or_box=uv_or_box, scale=scale, size_px=size_px, queue_view=queue_view)

    def active_observe(
        self,
        target: Any,
        *,
        observer_arm: str | None = None,
        working_arm: str | None = None,
        dist_m: float | None = None,
        height_m: float | None = None,
        zoom: float = 2.0,
        queue_view: bool = True,
    ) -> Any:
        return self.perceive.active_observe(
            target,
            observer_arm=observer_arm,
            working_arm=working_arm,
            dist_m=dist_m,
            height_m=height_m,
            zoom=zoom,
            queue_view=queue_view,
        )

    def measure(
        self,
        target: Any,
        *,
        cams: tuple[str, ...] = ("head", "left_wrist", "right_wrist"),
    ) -> Any:
        return self.perceive.measure(target=target, cams=cams)

    def preview(
        self,
        arm: str,
        candidates: Any,
        *,
        held_points: Any = None,
        frame: str = "grasp",
        pitch_rad: float = math.pi * 0.5,
        gap_m: float | None = None,
        cams: tuple[str, ...] = ("head", "auto_wrist"),
        queue_views: bool = False,
    ) -> Any:
        return self.preview_engine.preview(
            arm,
            candidates,
            held_points=held_points,
            frame=frame,
            pitch_rad=pitch_rad,
            gap_m=gap_m,
            cams=cams,
            queue_views=queue_views,
        )

    def servo_to_pixel(
        self,
        arm: str,
        target_uv: tuple[float, float] | list[float],
        tip_uv: tuple[float, float] | list[float] | None = None,
        *,
        cam: str = "head",
        depth_m: float | None = None,
        tol_px: float = SERVO_DEFAULT_TOL_PX,
        max_steps: int = 24,
        max_radius_m: float | None = None,
        capture_views: bool = True,
    ) -> Any:
        return self.act.servo_to_pixel(
            arm,
            target_uv,
            tip_uv=tip_uv,
            cam=cam,
            depth_m=depth_m,
            tol_px=tol_px,
            max_steps=max_steps,
            max_radius_m=max_radius_m,
            capture_views=capture_views,
        )

    def visual_align(
        self,
        arm: str,
        target_uv: tuple[float, float] | list[float] | None = None,
        *,
        cam: str = "head",
        target_xyz: Any = None,
        frame: str = "grasp",
        tol_mm: float = VISUAL_ALIGN_TOL_MM,
        tol_px: float = VISUAL_ALIGN_TOL_PX,
        max_hops: int = VISUAL_ALIGN_MAX_HOPS,
        capture_views: bool = True,
    ) -> Any:
        return self.act.visual_align(
            arm,
            target_uv=target_uv,
            cam=cam,
            target_xyz=target_xyz,
            frame=frame,
            tol_mm=tol_mm,
            tol_px=tol_px,
            max_hops=max_hops,
            capture_views=capture_views,
        )

    def touch_probe(
        self,
        arm: str,
        xyz_hint: Any,
        axis: Any = (0.0, 0.0, -1.0),
        point_xyz: Any = None,
        frame: str = "tip",
        max_travel_m: float | None = None,
        max_travel: float | None = None,
        depress_m: float = 0.0,
        retract_m: float | None = None,
        search_radius_m: float = 0.0,
        insert_depth_m: float = 0.0,
        impulse: bool = False,
        capture_views: bool = False,
    ) -> dict[str, Any]:
        return self.act.touch_probe(
            arm,
            xyz_hint,
            axis=axis,
            point_xyz=point_xyz,
            frame=frame,
            max_travel_m=max_travel_m,
            max_travel=max_travel,
            depress_m=depress_m,
            retract_m=retract_m,
            search_radius_m=search_radius_m,
            insert_depth_m=insert_depth_m,
            impulse=impulse,
            capture_views=capture_views,
        )


def build_episode_context(robot: RobotSpec, cfg: dict[str, Any], rec: Records) -> CADTwinContext:
    return CADTwinContext(robot=robot, cfg=cfg, rec=rec)


def __getattr__(name: str) -> Any:
    if _ACTIVE_CTX is not None and hasattr(_ACTIVE_CTX, name):
        return getattr(_ACTIVE_CTX, name)
    raise AttributeError(f"module 'cad' has no attribute {name!r}")


__all__ = [
    "CADActReport",
    "CADActionEngine",
    "CADPerception",
    "CADPreviewEngine",
    "CADTwinContext",
    "CommitWitnessRing",
    "CuroboClient",
    "StereoPoint",
    "WorkspaceElevationField",
    "build_episode_context",
]
