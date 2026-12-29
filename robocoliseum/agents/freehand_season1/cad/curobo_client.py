"""HTTP client for persistent warmed cuRobo v0.8 server (:18395) with seamless portal fallback."""

from __future__ import annotations

import json
import os
from typing import Any
import urllib.request

import numpy as np

from core_hw.urdf_spec import POS_TOL_M, RobotSpec, xyzwxyz_from_pose
from .tx_guard import arm_obbs

# Strictly grounded planner & attachment constants
DEFAULT_CUROBO_URL = "http://127.0.0.1:18395"
CUROBO_HEALTH_TIMEOUT_S = 1.0  # ALG: fast health probe timeout for cuRobo daemon
CUROBO_PLAN_TIMEOUT_S = 10.0  # ALG: HTTP RPC timeout for warm cuRobo trajectory planning
CUROBO_MAX_GOALSET = 16  # ALG: max goalset poses per GoalToolPose query
CUROBO_ATTACH_MAX_SPHERES = 16  # ALG: max downsampled attachment spheres per grasped object
CUROBO_DEFAULT_CLEARANCE_MM = 20.0  # KIN: nominal obstacle clearance reported on feasible plan
CUROBO_MAX_ATTEMPTS = 5  # ALG: default cuRobo TrajOpt planning attempts


def resolve_planner_mode() -> str:
    raw = os.environ.get("ABLATION_1214_PLANNER", "portal").strip().lower()
    return "curobo" if raw == "curobo" else "portal"


def _pose_to_pose7(pose_val: Any) -> list[float]:
    arr = np.asarray(pose_val, dtype=np.float64)
    if arr.shape == (4, 4):
        return [float(v) for v in xyzwxyz_from_pose(arr)]
    flat = arr.reshape(-1)
    if flat.size == 16:
        return [float(v) for v in xyzwxyz_from_pose(flat.reshape(4, 4))]
    if flat.size == 7:
        return [float(v) for v in flat]
    raise ValueError(f"Expected 4x4 SE(3) or 7-element pose, got shape {arr.shape}")


def opposite_arm_cuboids(
    robot: RobotSpec,
    other_arm: str,
    q_other: np.ndarray,
    grip_other: float = 1.0,
) -> list[dict[str, Any]]:
    """Export the inactive opposite arm's current collision spheres/OBBs (link2..link6 only) as world-frame cuRobo cuboids."""
    spheres = getattr(robot, "collision_spheres", None) or []
    if spheres:
        poses = robot.link_poses_world(other_arm, q_other, grip_other)
        out_s: list[dict[str, Any]] = []
        for idx, (lname, c_loc, rad) in enumerate(spheres):
            tf = poses.get(lname)
            if tf is None or float(rad) <= 0.0:
                continue
            mat = np.eye(4, dtype=np.float64)
            mat[:3, 3] = tf[:3, 3] + tf[:3, :3] @ c_loc
            side = max(float(2.0 * rad), POS_TOL_M)
            out_s.append({
                "name": f"other_arm_{idx}",
                "dims": [round(side, 5), round(side, 5), round(side, 5)],
                "pose": [round(float(v), 5) for v in xyzwxyz_from_pose(mat)],
            })
        if out_s:
            return out_s
    centers, rots, halves = arm_obbs(robot, other_arm, q_other, grip_other, include_fingers=False)
    out: list[dict[str, Any]] = []
    for idx in range(centers.shape[0]):
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = rots[idx]
        mat[:3, 3] = centers[idx]
        dims = [max(float(2.0 * halves[idx, k]), POS_TOL_M) for k in range(3)]
        out.append({
            "name": f"other_arm_{idx}",
            "dims": [round(d, 5) for d in dims],
            "pose": [round(float(v), 5) for v in xyzwxyz_from_pose(mat)],
        })
    return out


class CuroboClient:
    """Thin HTTP+JSON client for persistent warmed cuRobo v0.8 planner (`127.0.0.1:18395`)."""

    def __init__(self, url: str | None = None):
        env_url = os.environ.get("CUROBO_URL")
        self.url = (url or env_url or DEFAULT_CUROBO_URL).rstrip("/")
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._last_available: bool | None = None

    def available(self, *, force: bool = False) -> bool:
        if resolve_planner_mode() != "curobo":
            return False
        if self._last_available is not None and not force:
            return self._last_available
        try:
            with self._opener.open(f"{self.url}/health", timeout=CUROBO_HEALTH_TIMEOUT_S) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                ok = bool(data.get("ok") and data.get("ready", True))
                self._last_available = ok
                return ok
        except Exception:
            self._last_available = False
            return False

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.url}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=CUROBO_PLAN_TIMEOUT_S) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            self._last_available = False
            return {"ok": False, "status": f"ConnectionError:{exc}", "goalset_index": -1, "q_waypoints": [], "latency_ms": 0.0}

    def cloud_to_attachment(
        self,
        arm: str,
        pts_world: Any,
        T_fl_now: Any,
        *,
        held_extent: dict[str, float] | None = None,
        robot: RobotSpec | None = None,
    ) -> list[dict[str, Any]]:
        """Convert world-frame pre-grasp cluster points or held_extent into link6-frame spheres."""
        _ = arm
        T_fl = np.asarray(T_fl_now, dtype=np.float64).reshape(4, 4)
        R_inv = T_fl[:3, :3].T
        t_fl = T_fl[:3, 3]
        spheres: list[dict[str, Any]] = []

        max_r = (
            0.5 * float(robot.jaw_max_m)
            if robot is not None
            else max(POS_TOL_M, float((held_extent or {}).get("radius_m", POS_TOL_M)))
        )

        if pts_world is not None:
            pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
            if pts.shape[0] > 0:
                stride = max(1, int(np.ceil(pts.shape[0] / CUROBO_ATTACH_MAX_SPHERES)))
                sub = pts[::stride][:CUROBO_ATTACH_MAX_SPHERES]
                rad = POS_TOL_M
                if held_extent is not None:
                    rad = max(POS_TOL_M, min(max_r, float(held_extent.get("radius_m", POS_TOL_M))))
                for p_w in sub:
                    c_loc = R_inv @ (p_w - t_fl)
                    spheres.append({
                        "center": [round(float(v), 5) for v in c_loc],
                        "radius": round(float(rad), 4),
                    })
                return spheres

        ext = held_extent or {}
        drop_m = max(0.0, float(ext.get("drop_m", 0.0)))
        rad_m = max(0.0, float(ext.get("radius_m", 0.0)))
        if drop_m <= 0.0 and rad_m <= 0.0:
            return []
        grasp_x = float(robot.grasp_reach) if robot is not None else 0.0
        rad_s = max(POS_TOL_M, min(max_r, rad_m if rad_m > 0.0 else POS_TOL_M))
        center_w = t_fl + T_fl[:3, :3] @ np.array([grasp_x, 0.0, 0.0], dtype=np.float64) - np.array([0.0, 0.0, 0.5 * drop_m], dtype=np.float64)
        c_loc = R_inv @ (center_w - t_fl)
        spheres.append({"center": [round(float(v), 5) for v in c_loc], "radius": round(float(rad_s), 4)})
        if drop_m > 2.0 * rad_s:
            bot_w = t_fl + T_fl[:3, :3] @ np.array([grasp_x, 0.0, 0.0], dtype=np.float64) - np.array([0.0, 0.0, drop_m], dtype=np.float64)
            b_loc = R_inv @ (bot_w - t_fl)
            spheres.append({"center": [round(float(v), 5) for v in b_loc], "radius": round(float(rad_s), 4)})
        return spheres

    def plan_to_grasp_poses(
        self,
        arm: str,
        arm_base_T: Any,
        q_cur: Any,
        T_fl_goals: list[Any],
        cuboids: list[dict[str, Any]] | None = None,
        *,
        carve_cylinders: list[dict[str, Any]] | None = None,
        attached_spheres: list[dict[str, Any]] | None = None,
        max_goalset: int = CUROBO_MAX_GOALSET,
        max_attempts: int = CUROBO_MAX_ATTEMPTS,
    ) -> dict[str, Any]:
        """Plan collision-free trajectory to 1..16 goal poses using persistent warmed cuRobo (:18395)."""
        _ = arm
        cap = min(CUROBO_MAX_GOALSET, max(1, int(max_goalset)))
        goals = [_pose_to_pose7(g) for g in list(T_fl_goals)[:cap]]
        if not goals:
            return {
                "ok": False,
                "status": "EmptyGoalset",
                "reason": "empty_goalset",
                "goalset_index": -1,
                "trajectory_q": [],
                "q_waypoints": [],
                "clearance_mm": 0.0,
                "latency_ms": 0.0,
                "planner": "curobo",
            }
        q_arr = [float(v) for v in np.asarray(q_cur, dtype=np.float64).reshape(6)]
        body = {
            "arm_base_pose": _pose_to_pose7(arm_base_T),
            "q_current": q_arr,
            "goal_poses": goals,
            "cuboids": list(cuboids or []),
            "carve_cylinders": list(carve_cylinders or []),
            "attached_spheres": list(attached_spheres or []),
            "max_attempts": max(1, int(max_attempts)),
        }
        raw = self._post("/plan_pose", body)
        ok = bool(raw.get("ok"))
        wps_raw = list(raw.get("q_waypoints") or [])
        traj_q = [np.asarray(q, dtype=np.float64).reshape(6) for q in wps_raw]
        return {
            "ok": ok,
            "status": str(raw.get("status") or ("Success" if ok else "PlanFailed")),
            "reason": "" if ok else str(raw.get("status") or "curobo_plan_failed"),
            "goalset_index": int(raw.get("goalset_index", 0 if ok else -1)),
            "trajectory_q": traj_q,
            "q_waypoints": wps_raw,
            "clearance_mm": float(raw.get("clearance_mm", CUROBO_DEFAULT_CLEARANCE_MM if ok else 0.0)),
            "latency_ms": float(raw.get("latency_ms", 0.0)),
            "planner": "curobo",
        }

    def plan_to_pose(
        self,
        arm: str,
        arm_base_T: Any,
        q_cur: Any,
        T_fl_goal: Any,
        cuboids: list[dict[str, Any]] | None = None,
        *,
        attached_spheres: list[dict[str, Any]] | None = None,
        carve_cylinders: list[dict[str, Any]] | None = None,
        max_attempts: int = CUROBO_MAX_ATTEMPTS,
    ) -> dict[str, Any]:
        return self.plan_to_grasp_poses(
            arm,
            arm_base_T,
            q_cur,
            [T_fl_goal],
            cuboids=cuboids,
            carve_cylinders=carve_cylinders,
            attached_spheres=attached_spheres,
            max_goalset=1,
            max_attempts=max_attempts,
        )

    def plan_with_grasped_object(
        self,
        arm: str,
        arm_base_T: Any,
        q_cur: Any,
        T_fl_goal: Any,
        cuboids: list[dict[str, Any]] | None = None,
        *,
        attached_spheres: list[dict[str, Any]] | None = None,
        carve_cylinders: list[dict[str, Any]] | None = None,
        max_attempts: int = CUROBO_MAX_ATTEMPTS,
    ) -> dict[str, Any]:
        return self.plan_to_pose(
            arm,
            arm_base_T,
            q_cur,
            T_fl_goal,
            cuboids=cuboids,
            attached_spheres=attached_spheres,
            carve_cylinders=carve_cylinders,
            max_attempts=max_attempts,
        )
