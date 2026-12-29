"""Synthetic image TEST FIXTURES only, written exclusively in temporary directories."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import msgpack
from PIL import Image
from rc.corobot import decode_request
from season2_adapter.media_recorder import MediaRecorder


def fixture_image(kind="PNG"):
    buffer = io.BytesIO()
    Image.new("RGB", (31, 19), (10, 40, 80)).save(buffer, format=kind)
    return buffer.getvalue()


def fixture_payload():
    return {"images": {
        "head": {"image_data": fixture_image("JPEG"), "width": 31, "height": 19},
        "hand_left": {"image_data": fixture_image(), "width": 31, "height": 19},
        "hand_right": {"image_data": fixture_image(), "width": 31, "height": 19},
    }, "timestamps": {"states": 12345, "head": 12346, "hand_left": 12347, "hand_right": 12348}}


class MediaRecorderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="media_recorder_test_fixtures_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.patch = patch("season2_adapter.media_recorder.OUTPUT_ROOT", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def recorder(self, name="test_fixture_recording", source="test_fixture"):
        return MediaRecorder(self.root / name, source=source)

    def test_exact_bytes_dimensions_labels_and_timestamps(self):
        params = fixture_payload()
        recorder = self.recorder()
        entry = recorder.record(params, dispatch_index=7)
        self.assertEqual(entry["source"], "test_fixture")
        self.assertEqual(entry["timestamp"], 12345)
        self.assertEqual(entry["dispatch_index"], 7)
        for camera, label in (("head", "HEAD"), ("hand_left", "LEFT WRIST"), ("hand_right", "RIGHT WRIST")):
            info = entry["cameras"][camera]
            self.assertEqual(info["label"], label)
            self.assertEqual((info["width"], info["height"]), (31, 19))
            self.assertEqual(info["timestamp"], params["timestamps"][camera])
            self.assertEqual((recorder.output_dir / info["path"]).read_bytes(), params["images"][camera]["image_data"])
        self.assertEqual(json.loads(recorder.manifest_path.read_text()), entry)

    def test_bytes_observation_and_envelope_inputs(self):
        envelope = {"method": "infer", "params": fixture_payload()}
        packed = msgpack.packb(envelope, use_bin_type=True)
        recorder = self.recorder()
        for index, value in enumerate((packed, decode_request(packed), envelope)):
            entry = recorder.record(value)
            self.assertEqual(entry["frame_index"], index)
            self.assertEqual(entry["cameras"]["head"]["status"], "saved")
        self.assertEqual(len(recorder.manifest_path.read_text().splitlines()), 3)

    def test_missing_corrupt_and_generic_images_have_no_substitutes(self):
        recorder = self.recorder(source="generic_probe")
        entry = recorder.record({"images": {
            "head": {"image_data": b"\xff\xd8\xffnot-a-jpeg"},
            "generic_probe_camera": {"image_data": fixture_image()},
        }})
        self.assertEqual(entry["source"], "generic_probe")
        self.assertEqual(entry["cameras"]["head"]["status"], "invalid")
        for camera in ("hand_left", "hand_right"):
            self.assertEqual(entry["cameras"][camera]["status"], "missing")
        self.assertEqual(list(recorder.output_dir.iterdir()), [recorder.manifest_path])

    def test_actual_dimensions_preserved_when_metadata_is_wrong(self):
        params = fixture_payload()
        params["images"]["head"]["width"] = 999
        info = self.recorder().record(params)["cameras"]["head"]
        self.assertEqual(info["width"], 31)
        self.assertEqual(info["declared_width"], 999)
        self.assertFalse(info["dimensions_match"])

    def test_output_confinement_and_reuse(self):
        with self.assertRaises(ValueError):
            MediaRecorder(self.root / ".." / "outside", source="test_fixture")
        with self.assertRaises(ValueError):
            MediaRecorder(self.root, source="test_fixture")
        self.recorder()
        with self.assertRaises(FileExistsError):
            self.recorder()
        (self.root / "escape").symlink_to(self.root.parent, target_is_directory=True)
        with self.assertRaises(ValueError):
            MediaRecorder(self.root / "escape" / "outside", source="test_fixture")

    def test_symlink_escape_after_initialization(self):
        recorder = self.recorder()
        with tempfile.TemporaryDirectory(prefix="media_recorder_test_outside_") as other:
            recorder.manifest_path.symlink_to(Path(other) / "manifest.jsonl")
            with self.assertRaises(ValueError):
                recorder.record({})
            self.assertFalse((Path(other) / "manifest.jsonl").exists())

    def test_invalid_timestamps_and_explicit_provenance(self):
        recorder = self.recorder()
        entry = recorder.record({"timestamps": {"states": float("nan"), "head": float("inf")}})
        self.assertIsNone(entry["timestamp"])
        self.assertIsNone(entry["cameras"]["head"]["timestamp"])
        with self.assertRaises(TypeError):
            MediaRecorder(self.root / "no_source")
        with self.assertRaises(ValueError):
            recorder.record({}, dispatch_index=-1)


if __name__ == "__main__":
    unittest.main()
