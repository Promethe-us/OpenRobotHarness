"""On-disk episode artifact writer for OpenRobotHarness Season II (never logs API keys)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .state import Snapshot


class Records:
    """Writes annotated views, call traces, and CAD reports into the actor output directory."""

    def __init__(self, root_dir: str | Path, episode_tag: str = "ep_0000"):
        self.root = Path(root_dir)
        self.ep_dir = self.root / episode_tag
        self.obs_dir = self.ep_dir / "obs"
        self.debug_dir = self.ep_dir / "debug"
        self.ep_dir.mkdir(parents=True, exist_ok=True)
        self.obs_dir.mkdir(parents=True, exist_ok=True)
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        self.calls_path = self.ep_dir / "calltrace.jsonl"
        self.report_path = self.ep_dir / "cad_report.json"

    def save_image(self, rgb: np.ndarray, name: str, *, quality: int = 90) -> Path:
        out = self.obs_dir / name
        out.parent.mkdir(parents=True, exist_ok=True)
        arr = np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return out

    def append_trace(self, rec: dict[str, Any]) -> None:
        with self.calls_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

    def write_report(self, data: dict[str, Any]) -> None:
        tmp = self.report_path.with_name(self.report_path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        os.replace(tmp, self.report_path)
