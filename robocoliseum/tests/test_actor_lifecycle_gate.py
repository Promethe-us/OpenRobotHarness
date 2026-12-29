import contextlib
import json
from pathlib import Path
import tempfile
import threading
import time
from unittest.mock import Mock, patch
import pytest
from season1_adapter.runtime import FreehandActor
from agents.freehand_season1.freehand_runtime.agent import Cancelled
from test_provider_deadlines import server

@contextlib.contextmanager
def actor(url="http://127.0.0.1:1"):
    with tempfile.TemporaryDirectory() as root:
        control = Mock()
        a = FreehandActor(Path(root), control, connection=(url, ["fake-one", "fake-two"]))
        a.sending = lambda *args: None
        a._outcome = lambda *args, **kwargs: None
        a._on_stream = lambda *args: None
        a.log = lambda *args: None
        yield a, control


def test_actual_constructor_ignores_poisoned_proxy():
    with server(["slow"]) as (_, url), patch.dict("os.environ", {"HTTP_PROXY":"http://127.0.0.1:1", "http_proxy":"http://127.0.0.1:1", "NO_PROXY":"", "no_proxy":""}), actor(url) as (a, control):
        assert a.cfg["trust_env"] is False
        assert a.cfg["proxy_url"] == "direct"
        assert a.cfg["request_timeout_s"] == 180
        assert a.cfg["model_call_timeout_s"] == 360
        assert a.episode_deadline_monotonic == a.started_at + 1500
        assert a.call_model()["status"] == "completed"
        assert any(c.args[0].get("event") == "request_timing" for c in control.log.call_args_list)


def test_timing_sink_rejects_content_and_untyped_fields():
    with actor() as (a, control):
        a.observe("request_timing", start_monotonic=1.0, end_monotonic="SECRET", attempt=1,
                  error="SECRET", body="SECRET", reasoning="SECRET", tool_args="SECRET")
        record = control.log.call_args.args[0]
        assert "SECRET" not in json.dumps(record)
        assert record["error"] == "other"
        assert record["start_monotonic"] == 1.0
        control.log.reset_mock()
        a.observe("tool", arguments="SECRET")
        control.log.assert_not_called()


def prepare_empty(a):
    a.provider.send = lambda *args: {"status":"completed", "output":[], "usage":{}}
    a.save_transcript = lambda: None
    a.save_meta = lambda: None
    a.flush_notes = lambda: None
    a.account = lambda *args: None
    a.handle_refusal = lambda *args: None


@pytest.mark.parametrize("episode", [False, True])
def test_empty_retry_wait_is_bounded(episode):
    with actor() as (a, _):
        prepare_empty(a)
        if episode:
            a.episode_deadline_monotonic = time.monotonic()+.07
        else:
            a.cfg["model_call_timeout_s"] = .07
        start = time.monotonic()
        status, summary = a.run_turn(interactive=True)
        assert status == "error"
        assert "model_call_deadline_exceeded" in summary
        assert time.monotonic()-start < .5
        assert a.key_index == 1


def test_empty_retry_preserves_absolute_budget_across_calls():
    with actor() as (a, _):
        prepare_empty(a)
        a.cfg["model_call_timeout_s"] = .08
        with patch("agents.freehand_season1.freehand_runtime.agent.retry_delay", return_value=.03):
            status, summary = a.run_turn(interactive=True)
        assert status == "error"
        assert "budget exhausted" in summary
        assert a.meta["turn"] >= 2


def test_empty_retry_cancellation():
    with actor() as (a, _):
        prepare_empty(a)
        timer = threading.Timer(.05, a.cancel)
        timer.start()
        try:
            with pytest.raises(Cancelled):
                a.run_turn(interactive=True)
        finally:
            timer.cancel()
            timer.join()


def test_non_network_worker_teardown_retains_keys_and_blocks_reuse():
    with actor() as (a, control):
        release = threading.Event()
        worker = threading.Thread(target=release.wait, daemon=True)
        worker.start()
        a.thread = worker
        try:
            # Exercise the alive-after-join branch without adding five seconds to the suite.
            with patch.object(worker, "join", return_value=None):
                with pytest.raises(RuntimeError, match="teardown incomplete"):
                    a.close()
            assert worker.is_alive()
            assert a.keys == ["fake-one", "fake-two"]
            assert control.log.call_args.args[0]["event"] == "actor_teardown_incomplete"
            with pytest.raises(RuntimeError, match="restarted or reused"):
                a.start_episode()
        finally:
            release.set()
            worker.join(1)
        a.close()
        assert a.keys == []
