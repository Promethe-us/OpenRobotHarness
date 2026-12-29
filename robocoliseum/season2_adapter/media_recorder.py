"""Evaluator-side original camera keyframes; no rendering or synthetic substitutes.

Usage: recorder = MediaRecorder(local_run / "run_name/media", source="task_camera")
       recorder.record(observation_or_payload, dispatch_index=dispatch_index)
Each instance owns a fresh recording directory. Single-writer API.
"""
from __future__ import annotations

import io
import json
import math
import time
from pathlib import Path
from typing import Any

import msgpack
from PIL import Image as PILImage
from rc.corobot import CAMERAS, Observation, decode_request

OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "local_run"
CAMERA_LABELS = {"head": "HEAD", "hand_left": "LEFT WRIST", "hand_right": "RIGHT WRIST"}


def _timestamp(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    return None


class MediaRecorder:
    """Copy JPEG/PNG bytes unchanged, retaining source dimensions and timestamps.

    Callers explicitly declare provenance: ``task_camera``, ``generic_probe``, or
    ``test_fixture``. Only known CoRobot camera keys are saved. Invalid/missing views
    receive manifest entries, never substitute images. Video assembly is intentionally
    left to downstream consumers; keyframes and timestamps are the primary evidence.
    """

    def __init__(self, output_dir: str | Path, *, source: str):
        if source not in {"task_camera", "generic_probe", "test_fixture"}:
            raise ValueError("source must be task_camera, generic_probe, or test_fixture")
        self.output_dir = Path(output_dir).expanduser().resolve()
        self._confined(self.output_dir)
        # Refuse reuse so restarted recorders cannot overwrite prior evidence.
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.source = source
        self.manifest_path = self.output_dir / "manifest.jsonl"
        self._frame_index = 0

    @staticmethod
    def _confined(path: Path) -> Path:
        resolved = path.resolve()
        resolved.relative_to(OUTPUT_ROOT.resolve())
        if resolved == OUTPUT_ROOT.resolve():
            raise ValueError("use a recording subdirectory under local_run")
        return resolved

    def record(self, observation_or_payload: Any, *, dispatch_index: int | None = None) -> dict:
        """Return the JSONL entry after writing available cameras at original quality.

        Input: rc Observation, MessagePack infer request, or CoRobot params/envelope
        dict. Protocol errors raise; corrupt individual images are marked invalid.
        Source timestamp units are preserved, not inferred. ``recorded_at_unix_s``
        is the separate wall-clock receipt time.
        """
        if dispatch_index is not None and (type(dispatch_index) is not int or dispatch_index < 0):
            raise ValueError("dispatch_index must be a nonnegative integer or None")
        value = observation_or_payload
        if isinstance(value, dict):
            envelope = value if "method" in value else {"method": "infer", "params": value}
            value = msgpack.packb(envelope, use_bin_type=True)
        if isinstance(value, (bytes, bytearray, memoryview)):
            value = decode_request(bytes(value))
        if not isinstance(value, Observation):
            raise TypeError("expected rc Observation, packed CoRobot request, or dict")
        self._confined(self.output_dir)
        entry = {
            "frame_index": self._frame_index, "dispatch_index": dispatch_index,
            "recorded_at_unix_s": time.time(), "source": self.source,
            "timestamp": _timestamp(value.timestamps.get("states")),
            "timestamp_units": "source protocol units (unchanged)",
            "cameras": {},
        }
        self._frame_index += 1
        for camera in CAMERAS:
            image = value.images.get(camera)
            info = {"label": CAMERA_LABELS[camera], "timestamp": _timestamp(value.timestamps.get(camera)),
                    "status": "missing", "path": None}
            entry["cameras"][camera] = info
            if image is None:
                continue
            try:
                data = bytes(image.data)
                with PILImage.open(io.BytesIO(data)) as decoded:
                    kind = decoded.format
                    width, height = decoded.size
                    if kind not in {"JPEG", "PNG"}:
                        raise ValueError("not JPEG or PNG")
                    decoded.verify()
                # verify() alone does not fully decode JPEG pixel data.
                with PILImage.open(io.BytesIO(data)) as decoded:
                    decoded.load()
            except Exception:
                info["status"] = "invalid"
                info["reason"] = "camera payload is not a decodable JPEG or PNG"
                continue
            suffix = ".jpg" if kind == "JPEG" else ".png"
            path = self._confined(self.output_dir / f"frame_{entry['frame_index']:06d}_{camera}{suffix}")
            with path.open("xb") as stream:
                stream.write(data)
            info.update(status="saved", path=str(path.relative_to(self.output_dir)),
                        encoding=kind, width=width, height=height, byte_length=len(data),
                        declared_width=image.width, declared_height=image.height,
                        dimensions_match=(image.width == width and image.height == height))
        manifest = self._confined(self.manifest_path)
        with manifest.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
        return entry
