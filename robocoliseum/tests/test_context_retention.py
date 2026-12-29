"""Synthetic CPU regressions; no inference, simulator, or image resizing."""
import copy
import json
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from season1_adapter.context import DEFAULTS, ContextBudgetExceeded, retain, size
from season1_adapter.runtime import FreehandActor
from season2_adapter.runtime import FreehandActor as Season2Actor
from agents.freehand_season1.freehand_runtime import providers


def image(n, length=100):
    return {"type": "input_image", "image_url": "data:image/png;base64," + str(n) + "A" * length}


def frame(n, length=100):
    return {"role": "user", "content": [{"type": "input_text", "text": f"state {n}"}, image(n, length)]}


def images(body):
    return [p for it in body["input"] for p in it.get("content", [])
            if isinstance(p, dict) and p.get("type") == "input_image"]


def test_long_history_preserves_pairs_instruction_and_originals():
    calls = [{"type": "function_call", "call_id": "x", "name": "bash", "arguments": "{}"},
             {"type": "function_call_output", "call_id": "x", "output": "result"}]
    original = {"instructions": "original task", "input": [frame(i) for i in range(100)] + calls}
    saved = copy.deepcopy(original)
    bounded, meta = retain(original, "input", DEFAULTS)
    assert original == saved
    assert bounded["input"][-2:] == calls
    assert bounded["instructions"] == "original task"
    assert images(bounded) == [image(i) for i in range(97, 100)]
    assert meta["pruned_images"] == 97
    assert meta["request_bytes"] == size(bounded)
    assert all(a["content"][0] == b["content"][0] for a, b in zip(original["input"][:-2], bounded["input"][:-2]))


def test_duplicate_latest_pinned_and_byte_cap():
    body = {"input": [frame(0), frame(1), frame(1), frame(2)]}
    bounded, meta = retain(body, "input", {**DEFAULTS, "context_recent_frames": 2}, pinned=(0,))
    assert images(bounded) == [image(0), image(1), image(2)]
    assert meta["duplicate_images_pruned"] == 1
    cap = size(image(2))
    bounded, _ = retain(body, "input", {**DEFAULTS, "context_image_bytes": cap})
    assert images(bounded) == [image(2)]
    for cfg in ({"context_image_bytes": cap - 1}, {"context_request_bytes": 1}, {"context_recent_frames": 0}):
        with pytest.raises(ContextBudgetExceeded):
            retain(body, "input", {**DEFAULTS, **cfg})
    with pytest.raises(ContextBudgetExceeded):
        retain(body, "input", {**DEFAULTS, "context_image_bytes": cap}, pinned=(0,))


def actor(tmp_path, cls=FreehandActor):
    # Base initialization avoids requiring season-two kinematics for queue tests.
    obj = cls.__new__(cls)
    control = SimpleNamespace(log=lambda rec: None, close=lambda: None,
                              snapshot=SimpleNamespace(cameras=[]))
    FreehandActor.__init__(obj, tmp_path, control, connection=("https://unused.invalid", ["test"]))
    return obj


@pytest.mark.parametrize("cls", [FreehandActor, Season2Actor])
def test_repeat_observe_readonly_preview_and_new_frames(tmp_path, cls):
    a = actor(tmp_path, cls)
    current = [image(0)]
    a.images = lambda: copy.deepcopy(current)
    a.control.snapshot.state = lambda: {"instruction": "task"}
    a.control.observe = lambda: {"instruction": "task"}
    a.control.fk = lambda cmd: {}
    a.control.command = lambda cmd: {"dispatched": False}
    a.control.snapshot.camera = lambda name: SimpleNamespace(locate=lambda uv: {})
    for _ in range(100):
        assert "error" not in json.loads(a.tool_bash({"command": '{"op":"observe"}', "description":"observe"}, 1))
        if cls is Season2Actor:
            for cmd in ({"op":"fk","side":"left"}, {"op":"locate","uv":[0,0]},
                        {"op":"hand_targets","side":"left","targets":{},"preview":True}):
                a.tool_bash({"command": json.dumps(cmd)}, 1)
    assert sum(len(parts) for _, parts in a.take_pending()) == 1
    current[:] = [image(1)]
    a.queue_snapshot("fresh")
    assert len(a.take_pending()) == 1
    assert a.fresh_images() == []
    other = actor(tmp_path / "other", cls)
    other.images = a.images
    assert other.fresh_images() == [image(1)]


def test_prepared_provider_request_after_real_queue_drain_and_retry(tmp_path):
    a = actor(tmp_path)
    a.items = [frame(0)]
    for i in range(1, 12):
        a.queue_message("new camera", [image(i)])
    records = []
    a.control.log = records.append
    sent = []
    def post(agent, url, headers, body, consume):
        sent.append(copy.deepcopy(body))
        return {"status":"completed", "output":[{"type":"message", "role":"assistant",
                 "content":[{"type":"output_text", "text":"done"}]}]}
    # Keep the real Agent.run_turn inbox drain and real provider body/send hooks.
    a.call_model = lambda: a.provider.send(a, None, "api_key")
    a.account = lambda response: None
    with patch.object(providers, "_post", post):
        assert a.run_turn(interactive=True)[0] == "replied"
        a.provider.send(a, None, "api_key")
    assert len(images(sent[0])) == 3
    assert images(sent[0]) == images(sent[1])
    assert images({"input":a.items}) == images(sent[0])
    assert records[0]["pruned_images"] == 9
    assert records[0]["request_bytes"] == size(sent[0])
    assert size(sent[0]) <= DEFAULTS["context_request_bytes"]
    assert not any(k in records[0] for k in ("prompt", "reasoning", "image_url"))
    a.cfg["context_image_bytes"] = 1
    with patch.object(providers, "_post", post), pytest.raises(ContextBudgetExceeded):
        a.provider.send(a, None, "api_key")
    assert len(sent) == 2


@pytest.mark.parametrize("cls", [FreehandActor, Season2Actor])
def test_adapter_deadline_config_and_episode_cap(tmp_path, cls):
    import time
    a = actor(tmp_path, cls)
    assert a.cfg["request_timeout_s"] == 180
    assert a.cfg["model_call_timeout_s"] == 360
    assert a.cfg["stream_idle_timeout_ms"] == 60000
    assert a.cfg["retry_budget_s"] == 90
    assert a.cfg["request_max_retries"] == 2
    assert a.cfg["stream_max_retries"] == 2
    assert a.cfg["episode_deadline_monotonic"] == a.started_at + 1500
    assert a.episode_deadline_monotonic == a.cfg["episode_deadline_monotonic"]
    assert a.episode_deadline_monotonic > time.monotonic()
    assert a.credentials() == ("test", "api_key")
    assert all(a.cfg[k] == v for k, v in DEFAULTS.items())
