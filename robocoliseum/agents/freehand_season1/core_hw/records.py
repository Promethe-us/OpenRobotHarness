"""Episode logging, JPEG encoding, and live obs/state.json writer."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any

import cv2
import numpy as np

JPEG_OBS_QUALITY = 90  # SENSOR: JPEG compression quality for causal visual context


def encode_jpeg(rgb: np.ndarray, quality: int = JPEG_OBS_QUALITY) -> bytes:
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("Failed to encode JPEG")
    return buf.tobytes()


def _clean(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(text)).strip("-") or "x"


def _plain(val: Any) -> Any:
    if isinstance(val, dict):
        return {str(k): _plain(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_plain(v) for v in val]
    if isinstance(val, np.ndarray):
        return _plain(val.tolist())
    if isinstance(val, np.floating):
        return float(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, (str, int, float, bool)) or val is None:
        return val
    return repr(val)


class Records:
    def __init__(self, root: Path, name: str):
        stamp = time.strftime("%Y%m%dT%H%M%S")
        folder = f"{_clean(name)}-{stamp}"
        root.mkdir(parents=True, exist_ok=True)
        path = root / folder
        n = 1
        while path.exists():
            n += 1
            path = root / f"{folder}-{n}"
        self.dir = path
        for sub in ("pictures", "frames", "workspace", "obs"):
            (path / sub).mkdir(parents=True)
        self.workspace = path / "workspace"
        self.obs_dir = path / "obs"
        self._lock = threading.Lock()
        self._files: dict[str, Any] = {}
        self.t0 = time.time()

    def _append(self, filename: str, rec: dict[str, Any]) -> None:
        line = json.dumps(_plain(rec), ensure_ascii=False)
        with self._lock:
            f = self._files.get(filename)
            if f is None:
                f = self._files[filename] = open(self.dir / filename, "a", encoding="utf-8")
            f.write(line + "\n")
            f.flush()

    def event(self, rec: dict[str, Any]) -> None:
        self._append("events.jsonl", {"t": round(time.time() - self.t0, 3), **rec})

    def state(self, rec: dict[str, Any]) -> None:
        self._append("states.jsonl", rec)

    def write_obs_files(self, snap: Any, cams: dict[str, Any], robot: Any) -> None:
        for cname, img in snap.images.items():
            (self.obs_dir / f"{cname}.jpg").write_bytes(encode_jpeg(img, JPEG_OBS_QUALITY))
        arms_json = {}
        for arm in ("left", "right"):
            r = snap.arms[arm]
            T_grasp = robot.fk(arm, r.joints, np.array([robot.grasp_reach, 0.0, 0.0]), r.gripper)
            T_tip = robot.fk(arm, r.joints, np.array([robot.tip_reach, 0.0, 0.0]), r.gripper)
            g_cmd_arm = float(getattr(robot, "last_g_cmd", {}).get(arm, r.gripper))
            g_touch = float(getattr(robot, "g_touch", 0.0))
            is_sq = bool(g_cmd_arm <= 0.5 * g_touch)
            jaw_mm = round(1000.0 * robot.jaw_gap_m(r.gripper, squeezing=is_sq), 2)
            r.grasp_xyz = T_grasp[:3, 3].copy()
            r.tip_xyz = T_tip[:3, 3].copy()
            r.jaw_mm = jaw_mm
            arms_json[arm] = {
                "joints": r.joints.tolist(),
                "flange": r.flange.tolist(),
                "grasp_xyz": T_grasp[:3, 3].tolist(),
                "tip_xyz": T_tip[:3, 3].tolist(),
                "gripper": float(r.gripper),
                "jaw_mm": jaw_mm,
            }
        cams_json = {
            cname: {
                "width": c.width,
                "height": c.height,
                "K": c.K.tolist(),
                "T_cam_world": c.T_cam_world_cv.tolist(),
                "T_cam_world_cv": c.T_cam_world_cv.tolist(),
                "T_world_cam_cv": c.T_world_cam_cv.tolist(),
                "T_world_cam_isaac": c.pose_isaac.tolist(),
            }
            for cname, c in cams.items()
        }
        snap.table_z = float(robot.table_z)
        snap.cameras = cams_json
        payload = {
            "seq": snap.seq,
            "step": snap.step,
            "step_limit": snap.step_limit,
            "steps_left": snap.steps_left,
            "table_z": robot.table_z,
            "arms": arms_json,
            "cameras": cams_json,
        }
        tmp = self.obs_dir / "state.json.tmp"
        tmp.write_text(json.dumps(_plain(payload), indent=2), encoding="utf-8")
        os.replace(tmp, self.obs_dir / "state.json")

    def save_picture(self, idx: int, kind: str, data: bytes) -> Path:
        p = self.dir / "pictures" / f"{idx:03d}_{_clean(kind)}.jpg"
        p.write_bytes(data)
        return p

    def write_json(self, name: str, data: Any) -> None:
        tmp = self.dir / f"{name}.tmp"
        tmp.write_text(json.dumps(_plain(data), ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.dir / name)

    def write_text(self, name: str, text: str) -> None:
        (self.dir / name).write_text(text, encoding="utf-8")

    def close(self) -> None:
        with self._lock:
            for f in self._files.values():
                f.close()
            self._files.clear()
