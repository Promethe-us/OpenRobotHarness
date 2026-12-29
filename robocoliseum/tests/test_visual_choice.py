import copy
import io
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from agents.freehand_season1.freehand_runtime.agent import image_part
from season1_adapter.context import ContextBudgetExceeded, fingerprint
from season1_adapter.runtime import FreehandActor as BaseActor
from season2_adapter.visual_choice import VisualChoiceActor, project_base_point


def calibration(**updates):
    value = {"available": True, "model": "pinhole", "frame": "base_link", "units": "m",
             "rgb_depth_aligned": True, "depth_kind": "distance_to_image_plane", "distortion": [],
             "optical_to_frame": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
             "fx": 100., "fy": 100., "cx": 50., "cy": 50., "width": 100, "height": 100}
    value.update(updates)
    return value


def png_bytes(color="white"):
    stream = io.BytesIO()
    Image.new("RGB", (100, 100), color).save(stream, format="PNG")
    return stream.getvalue()


class Camera:
    name = "head"
    rgb = png_bytes()
    rgb_id = "rgb-1"
    calibration_json = json.dumps({**calibration(), "snapshot_id": "rgb-1"})


class Snap:
    joints = tuple([0.] * 14)
    grippers = tuple([0.] * 40)
    waist = tuple([0.] * 3)
    cameras = (Camera(),)
    def __init__(self, token="snapshot-token"):
        self.token = token
    def camera(self, name):
        assert name == "head"
        return self.cameras[0]
    def state(self):
        return {"snapshot": self.token, "instruction": "test", "joints": list(self.joints),
                "grippers_wire": list(self.grippers), "waist": list(self.waist), "head": [], "cameras": {}}


class FakeControl:
    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.pending = self.queued = self.dispatched = None
        self.condition = __import__("threading").Condition()
        self.records = []
        self.sent = []
        self.plan_calls = []
        self.config = SimpleNamespace(identity="G2_crsB_wuji", runtime="isaac")
    def log(self, row): self.records.append(row)
    def close(self): pass
    def validate(self, rows):
        assert set(rows) == {"left_arm", "right_arm", "left_effector", "right_effector"}
        return 1
    def plan(self, command):
        self.plan_calls.append(copy.deepcopy(command))
        hand = 0.01 if command["op"] in {"hand", "coordinated"} else 0.
        arm = 0.01 if command["op"] in {"joints", "coordinated", "move"} else 0.
        return {
            "left_arm": {"kind": "JOINT_ABS", "values": [[arm] * 7]},
            "right_arm": {"kind": "JOINT_ABS", "values": [[0.] * 7]},
            "left_effector": [[hand] * 20],
            "right_effector": [[0.] * 20],
        }
    def execute_chunk(self, rows):
        self.sent.append(copy.deepcopy(rows))
        self.snapshot = Snap(f"feedback-{len(self.sent)}")
        return {"report": {"status": "tracked"}, "observation": {"snapshot": self.snapshot.token}}
    def observe(self):
        return {"snapshot": self.snapshot.token, "joints": list(self.snapshot.joints), "grippers_wire": list(self.snapshot.grippers)}
    def command(self, command):
        self.sent.append(copy.deepcopy(command))
        return {"dispatched": True, "observation": self.observe()}


def args(command):
    return {"command": json.dumps(command), "description": "visual experiment"}


def call(command, call_id="c"):
    return {"name": "bash", "call_id": call_id, "arguments": json.dumps(args(command))}


def response(calls=(), text=""):
    return {"status": "completed", "output": [
        *({"type": "function_call", **item} for item in calls),
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]},
    ]}


def proposal():
    return {"op": "propose", "candidates": {
        "A": {"op": "joints", "side": "left", "values": [0.01] * 7, "horizon": 1},
        "B": {"op": "hand", "side": "left", "values": [0.01] * 20, "horizon": 1},
        "C": {"op": "coordinated", "left_arm": [0.01] * 7, "right_arm": [0.] * 7,
              "left_hand": [0.01] * 20, "right_hand": [0.] * 20, "horizon": 1},
    }}


def test_verified_projection_and_failure_paths():
    assert project_base_point([0, 0, 2], calibration()) == [50., 50.]
    with pytest.raises(ValueError, match="nonzero distortion"):
        project_base_point([0, 0, 2], calibration(distortion=[.1]))
    with pytest.raises(ValueError, match="front of camera"):
        project_base_point([0, 0, -1], calibration())
    with pytest.raises(ValueError, match="outside image"):
        project_base_point([4, 0, 2], calibration())
    with pytest.raises(ValueError, match="unsupported calibration"):
        project_base_point([0, 0, 2], calibration(rgb_depth_aligned=False))


def actor_for_choice(snapshot=None):
    snap = snapshot or Snap()
    value = VisualChoiceActor.__new__(VisualChoiceActor)
    value.choice_done = False
    value.choice_phase = "choose"
    value.choice_snapshot = snap
    value.candidates = {"A": {"valid": True, "command": {"op": "hand"}, "rows": FakeControl(snap).plan({"op": "hand"})}}
    value.control = FakeControl(snap)
    value._visual_dispatch_index = 0
    return value


def test_choice_dispatches_exact_cached_rows_without_replanning():
    value = actor_for_choice()
    cached = copy.deepcopy(value.candidates["A"]["rows"])
    before_plan_calls = list(value.control.plan_calls)
    result = json.loads(value.tool_bash(args({"op": "choose", "id": "A"}), 1))
    assert result["dispatched"] is True and result["dispatch_index"] == 0
    assert value.control.sent == [cached]
    assert value.control.plan_calls == before_plan_calls
    assert value.choice_done and value.choice_phase == "done"


def test_none_invalid_and_stale_choices_never_dispatch():
    value = actor_for_choice()
    result = json.loads(value.tool_bash(args({"op": "choose", "id": "none"}), 1))
    assert result == {"selected": "none", "dispatched": False}
    assert value.control.sent == []

    value = actor_for_choice()
    value.candidates["A"]["valid"] = False
    assert json.loads(value.tool_bash(args({"op": "choose", "id": "A"}), 1))["error"] == "candidate_unavailable"
    assert value.control.sent == []

    value = actor_for_choice()
    value.control.snapshot = Snap()
    assert json.loads(value.tool_bash(args({"op": "choose", "id": "A"}), 1))["error"] == "choice_snapshot_stale_or_action_outstanding"
    assert value.control.sent == []


def test_proposal_contract_rejects_invalid_or_non_single_row_without_dispatch():
    snap = Snap()
    control = FakeControl(snap)
    value = VisualChoiceActor.__new__(VisualChoiceActor)
    value.choice_phase = "propose"
    value.choice_done = False
    value.choice_snapshot = snap
    value.control = control
    value._camera_calibration = calibration()
    value.candidates = {}
    value._validated_proposals = None
    value.control.hand_models = {"left": SimpleNamespace(), "right": SimpleNamespace()}

    bad = proposal(); bad["candidates"]["A"]["horizon"] = 2
    status, detail = value.response_contract([call(bad)], "")
    assert status == "retry" and json.loads(detail)["dispatched"] is False
    assert control.sent == []


def test_synthetic_provider_proposes_then_second_request_carries_png_and_choice_dispatches(tmp_path, monkeypatch):
    snap = Snap()
    control = FakeControl(snap)
    control.hand_models = {"left": object(), "right": object()}
    value = VisualChoiceActor.__new__(VisualChoiceActor)
    BaseActor.__init__(value, tmp_path, control, connection=("https://unused.invalid", ["test"]))
    value.contract_errors = 0
    value.choice_done = False
    value.choice_phase = "propose"
    value.choice_snapshot = snap
    value.candidates = {}
    value._validated_proposals = None
    value._camera_calibration = calibration()
    value.choice_images = ()
    value.visual_dir = tmp_path / "visual_choice"
    value._visual_dispatch_index = 0
    value.prompt = "test"
    value.account = lambda response: None

    rows_by_option = {
        "A": control.plan(proposal()["candidates"]["A"]),
        "B": control.plan(proposal()["candidates"]["B"]),
        "C": control.plan(proposal()["candidates"]["C"]),
    }
    control.plan_calls.clear()
    def fake_plans(proposals):
        assert set(proposals) == {"A", "B", "C"}
        return {k: {"valid": True, "command": copy.deepcopy(proposals[k]), "rows": copy.deepcopy(rows_by_option[k]),
                    "pixels": {"left": {f: [20 + i * 5, 30 + i * 5] for i, f in enumerate(("thumb","index","middle","ring","pinky"))},
                               "right": {f: [55 + i * 5, 30 + i * 5] for i, f in enumerate(("thumb","index","middle","ring","pinky"))}},
                    "extrapolation": "predicted from final emitted arm and hand joints"} for k in ("A", "B", "C")}
    value._proposal_plans = fake_plans

    sent_bodies = []
    def post(agent, url, headers, body, consume):
        sent_bodies.append(copy.deepcopy(body))
        if len(sent_bodies) == 1:
            return response([call(proposal(), "p")])
        if len(sent_bodies) == 2:
            return response([call({"op": "choose", "id": "B"}, "s")])
        if len(sent_bodies) == 3:
            return response([call(proposal(), "repeat")])
        if len(sent_bodies) == 4:
            return response([call({"op": "joints", "side": "left", "values": [0.02] * 7, "horizon": 1}, "ordinary")])
        return response([call({"finish": {"status": "completed", "reason": "ordinary action completed", "task_success": True}}, "finish")])

    from agents.freehand_season1.freehand_runtime import providers
    value.items = [value.provider.user([{"type": "input_text", "text": json.dumps(snap.state())}, image_part(Camera.rgb)])]
    value.call_model = lambda: value.provider.send(value, None, "api_key")
    with monkeypatch.context() as patch:
        patch.setattr(providers, "_post", post)
        run_result = value.run_turn(interactive=True)
        assert run_result[0] == "replied", (run_result, value.choice_phase, len(sent_bodies), control.records[-5:])

    assert len(sent_bodies) >= 2
    second_images = [part for item in sent_bodies[1]["input"] for part in item.get("content", [])
                     if isinstance(part, dict) and part.get("type") == "input_image"]
    assert len(second_images) >= 2
    assert any("base64" in part.get("image_url", "") for part in second_images)
    assert (value.visual_dir / "A.png").is_file()
    assert (value.visual_dir / "B.png").is_file()
    assert (value.visual_dir / "C.png").is_file()
    assert (value.visual_dir / "comparison.png").is_file()
    assert control.sent[0] == rows_by_option["B"]
    assert control.sent[1]["op"] == "joints"
    assert len(control.sent) == 2
    third_request = json.dumps(sent_bodies[3])
    assert "visual_choice_round_already_completed" in third_request
    assert "Do not send propose or choose again" in third_request
    assert "feedback-1" in third_request
    assert not any(row.get("event") == "output_contract_error" for row in control.records)
    assert sum(row.get("event") == "visual_choice_proposals" for row in control.records) == 1


def test_choice_images_stay_pinned_and_budget_failure_happens_before_send(tmp_path):
    control = FakeControl(Snap())
    value = VisualChoiceActor.__new__(VisualChoiceActor)
    BaseActor.__init__(value, tmp_path, control, connection=("https://unused.invalid", ["test"]))
    value.choice_done = False
    value.choice_phase = "choose"
    original = image_part(png_bytes("red"))
    comparison = image_part(png_bytes("blue"))
    value.choice_images = (fingerprint(original), fingerprint(comparison))
    value.items = [value.provider.user([{"type": "input_text", "text": "choose"}, original, comparison])]
    body = {"input": copy.deepcopy(value.items)}
    value.sending(body, "input")
    sent_images = [part for item in body["input"] for part in item.get("content", [])
                   if isinstance(part, dict) and part.get("type") == "input_image"]
    assert len(sent_images) == 2

    value._req = None
    value.cfg["context_image_bytes"] = 1
    with pytest.raises(ContextBudgetExceeded):
        value.sending({"input": copy.deepcopy(value.items)}, "input")
    assert value._req is None
