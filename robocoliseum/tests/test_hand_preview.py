"""Headless CPU validation for the persistent hand preview artifact."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scripts.preview_hand_control import generate_trace, validate_trace, write_artifacts


class HandPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace = generate_trace(frames=7, duration=.7)

    def test_shapes_finite_order_limits_and_residuals(self):
        trace = validate_trace(self.trace)
        self.assertEqual(trace["finger_order"], ["thumb", "index", "middle", "ring", "pinky"])
        for side, hand in trace["hands"].items():
            self.assertEqual(len(hand["frames"]), 7)
            self.assertEqual(hand["frames"][0]["time_s"], 0)
            self.assertEqual(hand["frames"][-1]["time_s"], .7)
            self.assertEqual(np.asarray(hand["frames"][0]["skeleton_m"]).shape, (5, 6, 3))
            self.assertLess(max(hand["frames"][-1]["residual_m"]), .00005)
            self.assertGreater(max(hand["frames"][0]["residual_m"]), .001)
            self.assertGreater(np.linalg.norm(np.asarray(hand["frames"][-1]["tips_m"])-hand["frames"][0]["tips_m"]), .001)
            self.assertEqual(hand["solver_report"]["emitted_chunks"], [])
            self.assertTrue(hand["solver_report"]["preview"])
        self.assertFalse(trace["dispatched"])

    def test_rejects_bad_trace(self):
        for mutation in ("shape", "finite", "order", "time", "residual"):
            trace = copy.deepcopy(self.trace)
            hand = trace["hands"]["left"]
            if mutation == "shape": hand["frames"][0]["tips_m"].pop()
            if mutation == "finite": hand["frames"][0]["joints_rad"][0] = float("nan")
            if mutation == "order": hand["joint_names"].reverse()
            if mutation == "time": hand["frames"][1]["time_s"] = 0
            if mutation == "residual": hand["frames"][0]["residual_m"][0] = 10
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_trace(trace)

    def test_standalone_artifact_generation_without_gui(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_artifacts(self.trace, tmp)
            html = path.read_text()
            self.assertEqual(json.loads((Path(tmp)/"trace.json").read_text()), self.trace)
            embedded = html.split('<script id="trace" type="application/json">', 1)[1].split('</script>', 1)[0]
            self.assertEqual(json.loads(embedded), self.trace)
            self.assertIn("MODEL KINEMATIC PREVIEW", html)
            self.assertIn('id="play"', html)
            self.assertIn('id="scrub"', html)
            self.assertIn('id="side"', html)
            self.assertNotIn('<script src=', html)
            self.assertNotIn('https://', html)
            self.assertNotIn('__TRACE__', html)


if __name__ == "__main__":
    unittest.main()
