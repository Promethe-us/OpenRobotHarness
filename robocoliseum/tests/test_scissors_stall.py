import logging
import threading
from types import SimpleNamespace
import pytest

from rc import mock, tunnel
from rc.agent_base import BaseAgent
from rc.corobot import hold_result


class DiagnosticAgent(BaseAgent):
    def __init__(self):
        super().__init__(max_wait_s=2)
        self.release = threading.Event()

    def decide(self, ep, obs, emb):
        assert self.release.wait(2)
        return hold_result(obs, 1)


def test_reply_lease_diagnostics_exclude_payload(caplog):
    world = mock.MockWorld()
    world.reset()
    agent = DiagnosticAgent()
    agent.release.set()
    caplog.set_level(logging.INFO, logger="rc.agent")
    pending = agent.prepare_ws_reply("diagnostic-session", world.payload())
    agent.finish_ws_reply("diagnostic-session", pending, sent=True)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "event=compute_start" in text
    assert "event=compute_end" in text
    assert "event=lease" in text
    assert "bytes=" in text
    assert "arm_joint_states" not in text
    assert "left_arm" not in text
    agent.on_drain()
    agent._executor.shutdown()


def test_control_transition_diagnostics_are_bounded_metadata():
    from season2_adapter.control import EpisodeControl

    world = mock.MockWorld()
    world.reset()
    rows = []
    control = EpisodeControl(object(), SimpleNamespace(identity="arx", runtime="newton"), log=rows.append)
    with pytest.raises(TimeoutError):
        control.take_chunk(timeout=0)
    assert rows[-1]["event"] == "control_transition"
    assert rows[-1]["phase"] == "command_wait_timeout"
    assert set(rows[-1]) <= {
        "event", "phase", "unix_s", "monotonic_s", "elapsed_s",
        "queued", "pending", "dispatched", "closed", "finished",
    }


def test_diagnostic_sink_failure_preserves_timeout():
    from season2_adapter.control import EpisodeControl
    def broken(row):
        raise OSError("private sink failure")
    control = EpisodeControl(object(), SimpleNamespace(identity="arx", runtime="newton"), log=broken)
    with pytest.raises(TimeoutError, match="model did not produce"):
        control.take_chunk(timeout=0)
