"""Deterministic local transport regressions; no models, simulator or GPUs."""
import asyncio
import hashlib
import threading
import uuid

import pytest
import websockets

from rc import mock, tunnel
from rc.agent_base import BaseAgent, ReplyWithheld
from rc.corobot import hold_result


class GatedAgent(BaseAgent):
    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        self.closed = set()
        self.results = 0

    def decide(self, ep, obs, emb):
        self.calls += 1
        # Emulate the strict observation freshness guard, never relaxed by transport.
        previous = ep.meta.get("last_head")
        stamp = obs.timestamps["head"]
        assert previous is None or stamp > previous, "stale observation"
        ep.meta["last_head"] = stamp
        self.entered.set()
        assert self.release.wait(5), "test failed to release decision"
        return hold_result(obs, 7)

    def on_result(self, *args):
        self.results += 1

    def on_session_close(self, sid):
        super().on_session_close(sid)
        self.closed.add(sid)


async def eventually(predicate):
    async def wait():
        while not predicate():
            await asyncio.sleep(.005)
    await asyncio.wait_for(wait(), 3)


def fixture():
    world = mock.MockWorld()
    world.reset()
    return world, world.payload(), GatedAgent()


@pytest.mark.parametrize("reconnect_before_answer", [True, False])
def test_delayed_decision_survives_disconnect(reconnect_before_answer):
    world, payload, agent = fixture()

    async def scenario():
        async with websockets.serve(lambda ws: tunnel._serve_ws_handler(agent, ws), "127.0.0.1", 0) as server:
            url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            try:
                async with websockets.connect(url) as old:
                    await old.send(payload)
                    await eventually(agent.entered.is_set)
                    # A scaled receive timeout, not a 120-second wall-clock sleep.
                    with pytest.raises(asyncio.TimeoutError):
                        await asyncio.wait_for(old.recv(), .03)
                await eventually(lambda: len(agent.closed) == 1)
                pending = agent._ws_pending[hashlib.sha256(payload).digest()]
                assert not pending.ready.is_set()
                if not reconnect_before_answer:
                    agent.release.set()
                    await eventually(pending.ready.is_set)
                async with websockets.connect(url) as live:
                    await live.send(payload)
                    # Coalesce repeated requests also queued on the same socket.
                    await live.send(payload)
                    if reconnect_before_answer:
                        await eventually(lambda: len(agent._sessions) == 1)
                        assert agent.calls == 1
                        agent.release.set()
                    answer = await asyncio.wait_for(live.recv(), 3)
                    assert answer == pending.data
                    await eventually(lambda: pending.sent)
                    with pytest.raises(asyncio.TimeoutError):
                        await asyncio.wait_for(live.recv(), .05)
                    assert (agent.calls, agent.results, agent.totals["dispatches"], agent.totals["steps"]) == (1, 1, 1, 7)
                    # A fresh capture releases old bytes, and queued old captures
                    # never re-enter decide or the monotonic observation guard.
                    await live.send(world.payload())
                    await asyncio.wait_for(live.recv(), 3)
                    assert pending.retired
                    assert hashlib.sha256(payload).digest() not in agent._ws_pending
                    await live.send(payload)
                    with pytest.raises(asyncio.TimeoutError):
                        await asyncio.wait_for(live.recv(), .05)
                    assert (agent.calls, agent.results, agent.totals["dispatches"], agent.totals["errors"]) == (2, 2, 2, 0)
                    await live.send(world.terminal_payload())
                    await asyncio.wait_for(live.recv(), 3)
                    assert agent.totals["dispatches"] == 2
                await eventually(lambda: len(agent.closed) == 2)
                assert not agent._ws_pending
                assert not agent._orphans
                assert len(agent.closed) == 2
                for sid in agent.closed:
                    assert uuid.UUID(sid[3:]).version == 4
            finally:
                agent.release.set()
                agent.on_drain()
    asyncio.run(scenario())
    agent._executor.shutdown()


def test_send_failure_retains_identical_response():
    _, payload, agent = fixture()
    agent.release.set()
    attempts, sent = [], []

    class FailOnceSocket:
        def __init__(self, ws):
            self.ws = ws
        def __aiter__(self):
            return self.ws.__aiter__()
        async def wait_closed(self):
            await self.ws.wait_closed()
        async def send(self, data):
            attempts.append(data)
            if len(attempts) == 1:
                raise OSError("injected send failure before delivery")
            await self.ws.send(data)
            sent.append(data)

    async def scenario():
        async with websockets.serve(lambda ws: tunnel._serve_ws_handler(agent, FailOnceSocket(ws)), "127.0.0.1", 0) as server:
            url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            async with websockets.connect(url) as old:
                await old.send(payload)
                with pytest.raises(websockets.exceptions.ConnectionClosed):
                    await asyncio.wait_for(old.recv(), 3)
            assert len(attempts) == 1 and not sent
            async with websockets.connect(url) as live:
                await live.send(payload)
                assert await asyncio.wait_for(live.recv(), 3) == attempts[0]
                await live.send(payload)
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(live.recv(), .05)
            assert attempts == [attempts[0]] * 2
            assert sent == [attempts[0]]
            assert (agent.calls, agent.results, agent.totals["dispatches"], agent.totals["errors"]) == (1, 1, 1, 0)
        agent.on_drain()
        assert not agent._ws_pending
    asyncio.run(scenario())
    agent._executor.shutdown()


def test_concurrent_retries_have_one_lease_and_disconnect_reclaims():
    _, payload, agent = fixture()

    async def scenario():
        owner = asyncio.create_task(asyncio.to_thread(agent.prepare_ws_reply, "one", payload))
        await eventually(agent.entered.is_set)
        retry = asyncio.create_task(asyncio.to_thread(agent.prepare_ws_reply, "two", payload))
        await eventually(lambda: len(agent._sessions) == 2)
        agent.release.set()
        done, _ = await asyncio.wait([owner, retry], timeout=3, return_when=asyncio.FIRST_COMPLETED)
        assert len(done) == 1
        first = next(iter(done))
        sid = "one" if first is owner else "two"
        other = retry if first is owner else owner
        pending = first.result()
        agent.finish_ws_reply(sid, pending, sent=True)
        assert not other.done()
        # send success alone is NOT an execution acknowledgement. Replay is
        # allowed only after that socket closes, for the exact same request.
        agent.on_session_close(sid)
        reclaimed = await asyncio.wait_for(other, 3)
        assert reclaimed is pending
        assert agent.calls == agent.results == agent.totals["dispatches"] == 1
        assert agent.totals["sessions"] == 1
        agent.on_drain()
    asyncio.run(scenario())
    agent._executor.shutdown()


def test_exact_payload_identity_not_rounded_state_key():
    import msgpack
    _, payload, agent = fixture()
    agent.release.set()
    pending = agent.prepare_ws_reply("s", payload)
    agent.finish_ws_reply("s", pending, sent=True)
    changed = msgpack.unpackb(payload, raw=False)
    changed["params"]["states"]["arm_joint_states"][0] += 1e-8
    changed = msgpack.packb(changed, use_bin_type=True)
    # Do not replay a previous action for a merely similar request; controller
    # validation must still get the changed payload (and rejects its stale time).
    agent.prepare_ws_reply("s", changed)
    assert pending.retired and agent.calls == 2 and agent.totals["errors"] == 1
    with pytest.raises(ReplyWithheld):
        agent.prepare_ws_reply("s", payload)
    with pytest.raises(ReplyWithheld):
        agent.prepare_ws_reply("late-new-socket", payload)
    assert agent.calls == 2
    agent.on_drain()
    agent._executor.shutdown()
