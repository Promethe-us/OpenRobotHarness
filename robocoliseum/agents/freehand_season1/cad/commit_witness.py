"""Silently archive pre-retract & peak-actuation close-up witness JPEGs without polluting Actor context."""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core_hw.records import encode_jpeg
from core_hw.state import ARMS, Snapshot
from core_hw.urdf_spec import RobotSpec

# Strictly grounded witness archival constants
WITNESS_RING_MAX = 16  # ALG: bounded pre-retract witness ring capacity
WITNESS_CROP_HALF_PX = 120  # SENSOR: half-width ROI crop radius around TCP in head frame (px)
WITNESS_JPEG_QUALITY = 90  # SENSOR: JPEG quality for out-of-band commit witness archival


class CommitWitnessRing:
    """Bounded disk-backed ring of pre-release and press-peak close-ups (0 images injected into Actor)."""

    def __init__(self, robot: RobotSpec, session_dir: Path | str | None = None):
        self.robot = robot
        self._session_dir = Path(session_dir) if session_dir is not None else None
        self._entries: deque[dict[str, Any]] = deque(maxlen=WITNESS_RING_MAX)
        self._seq = 0

    def bind_session_dir(self, session_dir: Path | str | None) -> None:
        if session_dir is not None:
            self._session_dir = Path(session_dir)

    def witness_dir(self) -> Path | None:
        base = self._session_dir
        if base is None:
            env_s = os.environ.get("FREEHAND_SESSION", "").strip()
            if env_s:
                base = Path(env_s)
        if base is None:
            return None
        d = base / "commit_witness"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def reset(self) -> None:
        self._entries.clear()
        self._seq = 0

    def _crop_head_around_tcp(
        self,
        head_rgb: np.ndarray,
        snap: Snapshot,
        arm: str,
        offset_local: np.ndarray | None = None,
    ) -> np.ndarray:
        rgb = np.ascontiguousarray(head_rgb[:, :, :3], dtype=np.uint8)
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        try:
            cams = self.robot.cameras_for(snap)
            cm = cams.get("head")
            if cm is not None and arm in ARMS:
                off = self.robot.tip_offset_xyz if offset_local is None else offset_local
                p_tcp = self.robot.fk(arm, snap.arms[arm].joints, offset_local=off)[:3, 3]
                uv = cm.pixel(p_tcp, in_frame=True)
                if uv is not None:
                    cx, cy = int(round(uv[0])), int(round(uv[1]))
                    x0 = max(0, cx - WITNESS_CROP_HALF_PX)
                    y0 = max(0, cy - WITNESS_CROP_HALF_PX)
                    x1 = min(w, cx + WITNESS_CROP_HALF_PX)
                    y1 = min(h, cy + WITNESS_CROP_HALF_PX)
                    if x1 - x0 >= 32 and y1 - y0 >= 32:
                        return rgb[y0:y1, x0:x1]
        except Exception:
            pass
        return rgb

    def record(
        self,
        snap: Snapshot,
        arm: str,
        event: str,
        *,
        offset_local: np.ndarray | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Silently write {arm}_wrist and head close-up JPEGs; never touches obs_queue."""
        wdir = self.witness_dir()
        if wdir is None:
            return None
        self._seq += 1
        step_i = int(snap.step or 0)
        tag = f"w{self._seq:03d}_s{step_i:04d}_{arm}_{event}"
        saved_paths: dict[str, str] = {}

        wrist_cam = f"{arm}_wrist"
        if wrist_cam in snap.images:
            p_w = wdir / f"{tag}_{wrist_cam}.jpg"
            p_w.write_bytes(encode_jpeg(snap.images[wrist_cam], WITNESS_JPEG_QUALITY))
            saved_paths[wrist_cam] = str(p_w)

        if "head" in snap.images:
            crop_h = self._crop_head_around_tcp(snap.images["head"], snap, arm, offset_local=offset_local)
            p_h = wdir / f"{tag}_head_closeup.jpg"
            p_h.write_bytes(encode_jpeg(crop_h, WITNESS_JPEG_QUALITY))
            saved_paths["head_closeup"] = str(p_h)

        if not saved_paths:
            return None

        # Evict oldest files on disk if ring capacity exceeded
        if len(self._entries) >= WITNESS_RING_MAX:
            oldest = self._entries[0]
            for old_p in (oldest.get("paths") or {}).values():
                try:
                    Path(old_p).unlink(missing_ok=True)
                except Exception:
                    pass

        entry = {
            "seq": self._seq,
            "step": step_i,
            "arm": arm,
            "event": str(event),
            "paths": saved_paths,
            "extra": dict(extra or {}),
        }
        self._entries.append(entry)
        try:
            manifest = wdir / "manifest.json"
            tmp = wdir / "manifest.json.tmp"
            tmp.write_text(json.dumps(list(self._entries), indent=1), encoding="utf-8")
            os.replace(tmp, manifest)
        except Exception:
            pass
        return entry

    def latest_paths(self, max_entries: int = 2) -> list[tuple[str, Path]]:
        """Return recent (label, Path) witness close-up pairs for stateless terminal completion audit."""
        out: list[tuple[str, Path]] = []
        items = list(self._entries)[-max(1, int(max_entries)):]
        for ent in items:
            lbl_base = f"{ent['event']}@{ent['step']}({ent['arm']})"
            for cam_k, p_str in (ent.get("paths") or {}).items():
                p = Path(p_str)
                if p.is_file():
                    out.append((f"{lbl_base}:{cam_k}", p))
        return out
