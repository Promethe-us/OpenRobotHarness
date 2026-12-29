"""Tests for the rc layer: real fixture round-trip, official validators, mock world, tunnel.

Run:  .venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import importlib
import importlib.util
import socket
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import msgpack
import numpy as np

from rc import corobot, mock, tunnel
from rc.agent_base import BaseAgent
from rc.corobot import ProtocolError, decode_request, encode_result, hold_result, validate_result
from rc.embodiment import SEASON_I_EMBODIMENT, detect

HERE = Path(__file__).resolve().parent
WS_ROOT = HERE.parents[1]
PKG = WS_ROOT / "third_party" / "genie_sim" / "source" / "geniesim_benchmark" / "src" / "geniesim_benchmark"
FIXTURE_PKL = PKG / "scripts" / "corobot_payload.pkl"


def official_validate(raw: bytes) -> None:
    """The platform relay's own response validator (challenge-route-inference/scripts)."""
    scripts = tunnel.skills_dir() / "challenge-route-inference" / "scripts"
    spec = importlib.util.spec_from_file_location("rc_test_route_inference", scripts / "route_inference.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(scripts))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(scripts))
    module.validate_response(raw, {})


def simulator_parse(result: dict) -> list[dict]:
    """Reference port of CoRobotPolicy._parse_result for ordinary JOINT_ABS chunks."""
    left, right = result.get("left_arm", {}), result.get("right_arm", {})
    kinds = (left.get("kind", "JOINT_ABS"), right.get("kind", "JOINT_ABS"))
    assert kinds[0] == kinds[1] and kinds[0] in ("JOINT_ABS", "EEF_ABS"), "Unsupported action kind"
    left_vals, right_vals = np.array(left["values"]), np.array(right["values"])
    left_eff, right_eff = np.array(result["left_effector"]), np.array(result["right_effector"])
    assert left_vals.shape[0] == right_vals.shape[0] == left_eff.shape[0] == right_eff.shape[0]
    return [{"arm": np.concatenate([left_vals[i], right_vals[i]]),
             "gripper": np.concatenate([left_eff[i], right_eff[i]])} for i in range(left_vals.shape[0])]


# ---------------------------------------------------------------------- agents
class OracleAgent(BaseAgent):
    """Scripted 3-dispatch pick that knows the mock world's joint map (not a real policy)."""

    name = "oracle"

    def __init__(self, world_of, **kw):
        super().__init__(**kw)
        self.world_of = world_of
        self.seen: list[dict] = []

    def decide(self, ep, obs, emb):
        w = self.world_of()
        self.seen.append({"arm": obs.arm_joints, "grip": obs.grippers, "prompt": obs.prompt, "dispatch": ep.dispatches})
        block = np.array(w.target_block.xyz)

        def q_of(p):
            return np.linalg.pinv(w.jmap) @ (p - w.base)

        open_w, closed_w = emb.wire_from_unit(1.0), emb.wire_from_unit(0.0)
        if ep.dispatches == 1:
            q, grip, h = q_of(block + [0.0, 0.0, 0.04]), open_w, 30  # above the block: passes Follow
        elif ep.dispatches == 2:
            q, grip, h = q_of(block), closed_w, 60  # descend and close
        else:
            q, grip, h = q_of(block + [0.0, 0.0, 0.12]), closed_w, 60  # lift
        return {"left_arm": corobot.joint_chunk(obs.arm("left"), h), "right_arm": corobot.joint_chunk(list(q), h),
                "left_effector": [[open_w]] * h, "right_effector": [[grip]] * h}


class SlowAgent(BaseAgent):
    name = "slow"

    def __init__(self, delay, **kw):
        super().__init__(**kw)
        self.delay, self.calls = delay, 0

    def decide(self, ep, obs, emb):
        self.calls += 1
        deadline = time.monotonic() + self.delay
        while time.monotonic() < deadline and not ep.meta.get("stale"):
            time.sleep(0.01)
        return hold_result(obs, 7)


class BrokenAgent(BaseAgent):
    name = "broken"

    def decide(self, ep, obs, emb):
        raise RuntimeError("boom")


@contextlib.asynccontextmanager
async def gateway_server(gateway: mock.TunnelGateway):
    import websockets

    async with websockets.serve(gateway.handler, "127.0.0.1", 0, process_request=gateway.process_request) as server:
        gateway.url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/api/challenge/tunnel"
        yield


# ----------------------------------------------------------------------- tests
class FixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = msgpack.packb(mock.load_fixture_payload(str(FIXTURE_PKL)), use_bin_type=True)
        cls.obs = decode_request(cls.payload)

    def test_fixture_decodes(self):
        # genie_sim's bundled sample is a LEGACY payload: raw config name, no ee_type, x120 gripper relabel,
        # and not a Season I task. It validates the envelope, not the current embodiment tags.
        obs = self.obs
        self.assertEqual((obs.robot_type, obs.ee_type), ("G1_omnipicker", ""))
        self.assertEqual((len(obs.arm_joints), len(obs.grippers)), (14, 2))
        self.assertEqual(sorted(obs.images), ["hand_left", "hand_right", "head"])
        for cam in corobot.CAMERAS:
            self.assertEqual(obs.rgb(cam).shape, (obs.images[cam].height, obs.images[cam].width, 3))
        self.assertEqual(detect(obs).key, "G1_omnipicker")  # legacy name resolves through the registry

    def test_hold_result_passes_official_and_simulator_validation(self):
        raw = encode_result(hold_result(self.obs, 30))
        official_validate(raw)
        entries = simulator_parse(msgpack.unpackb(raw, raw=False)["result"])
        self.assertEqual(len(entries), 30)
        np.testing.assert_allclose(entries[0]["arm"], self.obs.arm_joints)
        np.testing.assert_allclose(entries[0]["gripper"], self.obs.grippers)

    def test_gripper_convention_matches_simulator(self):
        emb = SEASON_I_EMBODIMENT
        scale, limit, shift = -1.0, 0.785, 0.0  # ROBOT_CONFIGS["G2_omnipicker"]
        simulator = lambda v: max(0.0, min(float(v) / scale - shift, limit))  # process_gripper_action_crsb
        self.assertAlmostEqual(simulator(emb.wire_from_unit(1.0)), 0.785)  # fully open
        self.assertAlmostEqual(simulator(emb.wire_from_unit(0.0)), 0.0)  # closed
        self.assertAlmostEqual(emb.unit_from_wire(-0.785 * 0.5), 0.5)  # label_state_crsb: raw * -1.0
        self.assertAlmostEqual(emb.unit_from_wire(emb.wire_from_unit(0.3)), 0.3)
        world = mock.MockWorld()
        world.reset()
        self.assertIs(detect(decode_request(world.payload())), emb)  # wire tags resolve by (robot_type, ee_type)
        unknown = dataclasses.replace(decode_request(world.payload()), robot_type="custom_bot", ee_type="")
        with self.assertRaises(ProtocolError):  # unregistered embodiment: never guess a gripper scale
            detect(unknown).wire_from_unit(1.0)

    def test_validator_rejects_what_the_simulator_rejects(self):
        bad = hold_result(self.obs, 5)
        bad["right_arm"]["values"] = bad["right_arm"]["values"][:4]  # horizon mismatch
        with self.assertRaises(ProtocolError):
            validate_result(bad)
        bad = hold_result(self.obs, 3)
        bad["left_arm"]["values"][1][0] = float("nan")
        with self.assertRaises(ProtocolError):
            validate_result(bad)
        bad = hold_result(self.obs, 3)
        bad["left_arm"]["values"][0] = bad["left_arm"]["values"][0][:6]  # 6-DoF row on a 7-DoF robot
        with self.assertRaises(ProtocolError):
            validate_result(bad)
        bad = hold_result(self.obs, 3)
        bad["right_arm"]["kind"] = "EEF_ABS"  # arm kinds must match
        with self.assertRaises(ProtocolError):
            validate_result(bad)

    def test_budget_formula_matches_genie_sim(self):
        self.assertEqual(mock.budget_baseline(200), 4)
        self.assertEqual(mock.budget_baseline(1500), 40)
        self.assertEqual(mock.budget_factor(200, 4), 1.0)
        self.assertEqual(mock.budget_factor(200, 5), 0.5)
        self.assertEqual(mock.budget_factor(200, 6), 0.0)
        self.assertAlmostEqual(mock.budget_factor(1500, 41), 38 / 40)


class MockWorldTests(unittest.TestCase):
    def test_full_episode_over_websocket(self):
        import websockets

        world = mock.MockWorld()
        agent = OracleAgent(lambda: world)

        async def scenario():
            ready = asyncio.get_running_loop().create_future()
            real_serve = websockets.serve
            # Keep the ephemeral port reserved until the real server takes ownership.
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen()
                listener.setblocking(False)
                port = listener.getsockname()[1]

                @contextlib.asynccontextmanager
                async def serve_reserved(handler, host, requested_port, **kwargs):
                    self.assertEqual((host, requested_port), ("127.0.0.1", port))
                    async with real_serve(handler, sock=listener, **kwargs) as ws_server:
                        ready.set_result(ws_server)  # accepting connections, not merely bound
                        yield ws_server

                # Exercise serve_ws unchanged, including its handler and context-manager cleanup.
                with patch.object(websockets, "serve", serve_reserved):
                    server = asyncio.create_task(tunnel.serve_ws(agent, "127.0.0.1", port))
                    try:
                        done, _ = await asyncio.wait({server, ready}, timeout=10,
                                                     return_when=asyncio.FIRST_COMPLETED)
                        if server in done:
                            await server  # propagate startup errors rather than timing out or retrying
                            self.fail("WebSocket server exited before the episode")
                        self.assertIn(ready, done, "WebSocket server did not acknowledge readiness")
                        summaries = await asyncio.to_thread(
                            mock.run_against_ws, world, f"ws://127.0.0.1:{port}", 2)
                    finally:
                        server.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await asyncio.wait_for(server, timeout=10)
                        ready.cancel()
                    self.assertTrue(server.cancelled())
                    self.assertFalse(ready.result().is_serving())
                    self.assertFalse(ready.result().sockets)
                    self.assertEqual(listener.fileno(), -1)
                    return summaries

        summaries = asyncio.run(scenario())
        self.assertEqual(len(summaries), 2)
        for s in summaries:
            self.assertEqual([st["name"] for st in s["stages"]], ["Follow", "PickUpOnGripper"])
            self.assertEqual([st["score"] for st in s["stages"]], [1, 1], s)
            self.assertEqual(s["dispatches"], 3, s)
            self.assertTrue(s["bonus_eligible"], s)
        self.assertEqual((agent.totals["episodes"], agent.totals["dispatches"]), (2, 6))


class AgentLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.world = mock.MockWorld()
        self.world.reset()
        self.payload = self.world.payload()

    @staticmethod
    def _ask(agent, session_id, payload, out):
        """`handle()` as the tunnel client sees it: a return is sent, an exception means no reply."""
        try:
            out.append(agent.handle(session_id, payload))
        except Exception as exc:  # noqa: BLE001 - the client logs it and sends nothing
            out.append(type(exc).__name__)

    def test_repeated_request_coalesces(self):
        agent = SlowAgent(0.6, warn_after_s=0.2)
        results, threads = [], []
        for _ in range(3):  # the same observation arrives three times while the first decision runs
            threads.append(threading.Thread(target=lambda: self._ask(agent, "s", self.payload, results)))
        threads[0].start()
        time.sleep(0.15)
        for t in threads[1:]:
            t.start()
        for t in threads:
            t.join(10)
        self.assertEqual(len(results), 3)
        self.assertEqual(len([r for r in results if isinstance(r, bytes)]), 1, results)  # one reply on the wire
        self.assertEqual(results.count("ReplyWithheld"), 2)
        self.assertEqual(agent.calls, 1)
        self.assertEqual(agent._sessions["s"].episodes[0].dispatches, 1)

    def test_reply_goes_to_the_live_resend_only(self):
        """The relay drops the asking session at its response timeout; the simulator re-sends under a NEW id."""
        agent = SlowAgent(0.6)
        late = []
        owner = threading.Thread(target=self._ask, args=(agent, "s-old", self.payload, late))
        owner.start()
        time.sleep(0.15)
        agent.on_session_close("s-old")  # relay closed the upstream connection
        resend = agent.handle("s-new", self.payload)  # blocks until the running decision completes
        owner.join(10)
        self.assertEqual(late, ["ReplyWithheld"], "a reply for a closed session must not be sent")
        self.assertTrue(resend, "the live re-send carries the chunk")
        self.assertEqual(agent.calls, 1)
        self.assertIn("s-new", agent._sessions)

    def test_parked_reply_is_claimed_by_a_late_resend(self):
        """Every session closed before the decision finished: the chunk waits for the next re-send."""
        agent = SlowAgent(0.4)
        late = []
        owner = threading.Thread(target=self._ask, args=(agent, "s-old", self.payload, late))
        owner.start()
        time.sleep(0.1)
        agent.on_session_close("s-old")
        owner.join(10)
        self.assertEqual(late, ["ReplyWithheld"])
        self.assertEqual(agent.calls, 1)
        resend = agent.handle("s-new", self.payload)
        self.assertTrue(resend)
        self.assertEqual(agent.calls, 1)  # claimed from the parked entry: no second decision

    def test_withheld_replies_are_metered(self):
        """The client closes the tunnel after 5 consecutive handler errors: a burst of stale waiters is throttled."""
        from rc.agent_base import CLAIM_GRACE_S, WITHHOLD_BURST

        agent = SlowAgent(0.8)
        out, threads = [], []
        owner = threading.Thread(target=self._ask, args=(agent, "s0", self.payload, out))
        owner.start()
        time.sleep(0.1)
        for i in range(1, 8):  # seven re-sends, each superseded before the decision completes
            t = threading.Thread(target=self._ask, args=(agent, f"s{i}", self.payload, out))
            t.start()
            threads.append(t)
            time.sleep(0.05)
            agent.on_session_close(f"s{i-1}")
        agent.on_session_close("s7")  # the newest one too: nobody is left to answer
        try:
            owner.join(10)
            time.sleep(0.3)
            # only WITHHOLD_BURST - 1 go out at once; the rest park until a live reply resets the count
            self.assertEqual(out, ["ReplyWithheld"] * (WITHHOLD_BURST - 1), out)
            live = agent.handle("s-live", self.payload)  # claims the parked chunk: a reply goes out
            self.assertTrue(live)
            time.sleep(CLAIM_GRACE_S + 1.0)
            self.assertEqual(out, ["ReplyWithheld"] * 2 * (WITHHOLD_BURST - 1), out)
            self.assertEqual(agent.calls, 1)  # the parked reply was claimed: no second decision
        finally:
            agent.on_drain()  # releases whoever is still parked
        for t in threads:
            t.join(10)
        self.assertEqual(out, ["ReplyWithheld"] * 8, out)

    def test_deadline_fallback(self):
        agent = SlowAgent(5.0, max_wait_s=0.3, hold_horizon=1)
        result = msgpack.unpackb(agent.handle("s", self.payload), raw=False)["result"]
        self.assertEqual(validate_result(result), 1)  # 1-step hold-still fallback
        self.assertEqual(agent._sessions["s"].episodes[0].deadline_misses, 1)

    def test_error_fallback_then_cap(self):
        agent = BrokenAgent(max_consecutive_errors=2)
        validate_result(msgpack.unpackb(agent.handle("s", self.payload), raw=False)["result"])
        with self.assertRaises(RuntimeError):  # second consecutive failure stops answering
            agent.handle("s", self.payload)

    def test_same_index_reset_on_live_session(self):
        class Probe(BaseAgent):
            def decide(self, ep, obs, emb):
                return hold_result(obs, 1)

        def frame(t, **flags):
            packet = msgpack.unpackb(self.payload, raw=False)
            packet["params"].update(simulation_time=t, **flags)
            return msgpack.packb(packet, use_bin_type=True)

        agent = Probe()
        agent.handle("s", frame(2.0))
        episodes = agent._sessions["s"].episodes
        episodes[0].meta["recovery_notebook"] = "old"
        agent.handle("s", frame(2.1))
        self.assertEqual(episodes[0].dispatches, 2)
        agent.handle("s", frame(2.2, episode_start=True))
        self.assertEqual(len(episodes), 2)
        self.assertNotIn("recovery_notebook", episodes[-1].meta)
        agent.handle("s", frame(0.0))
        agent.handle("s", frame(0.0))
        agent.handle("s", frame(0.0, episode_done=True))
        self.assertEqual([ep.dispatches for ep in episodes], [2, 1, 2])
        self.assertTrue(episodes[-1].terminal_seen)

    def test_episode_boundaries_on_one_session(self):
        world, agent = mock.MockWorld(), OracleAgent(lambda: mock.MockWorld())
        world.reset()
        agent.handle("s", world.payload())
        validate_result(msgpack.unpackb(agent.handle("s", world.terminal_payload()), raw=False)["result"])
        episode = agent._sessions["s"].episodes
        self.assertEqual((len(episode), episode[0].dispatches, episode[0].terminal_seen), (1, 1, True))
        agent.handle("s", world.payload(episode_idx=1))
        self.assertEqual((len(episode), episode[1].episode_idx, episode[1].dispatches), (2, 1, 1))


class TunnelTests(unittest.TestCase):
    def run_tunnel(self, agent, gateway, token=None):
        async def scenario():
            async with gateway_server(gateway):
                return await tunnel.run_tunnel(agent, tunnel_url=gateway.url, token=token or gateway.token,
                                               job_uuid=gateway.job_uuid, slot="test", state_dir=tempfile.mkdtemp())

        return asyncio.run(scenario())

    def test_tunnel_end_to_end(self):
        worlds = []

        def make_world():
            worlds.append(mock.MockWorld())
            return worlds[-1]

        gateway = mock.TunnelGateway(token="tok", job_uuid=str(uuid.uuid4()), episodes_per_session=2, log=lambda *_: None,
                                     make_world=make_world)
        agent = OracleAgent(lambda: worlds[-1])
        self.assertEqual(self.run_tunnel(agent, gateway), 0)  # drain -> exit 0
        self.assertEqual(len(gateway.summaries), 2)
        self.assertTrue(all(s["bonus_eligible"] for s in gateway.summaries), gateway.summaries)
        self.assertEqual(agent.totals["dispatches"], 6)

    def test_bad_token_is_rejected(self):
        gateway = mock.TunnelGateway(token="tok", job_uuid=str(uuid.uuid4()))
        agent = OracleAgent(lambda: mock.MockWorld())
        self.assertEqual(self.run_tunnel(agent, gateway, token="wrong"), tunnel.ExitCode.REJECTED)


if __name__ == "__main__":
    unittest.main()
