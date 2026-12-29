"""Actual local websocket reconnect with a scaled native receive timeout."""
import asyncio
import threading
import tempfile
import time
import msgpack
import pytest
import websockets
from rc.tunnel import _serve_ws_handler
from season2_adapter.transport import Season2Agent, LOCAL_RUN
from season2_adapter.control import EpisodeClosed
from test_season2_adapter import payload

class SlowActor:
    created=[]
    def __init__(self,root,control):
        self.control=control;self.release=threading.Event();self.started=threading.Event()
        self.thread=None;self.errors=[];self.created.append(self)
        control.deadline=time.monotonic()+3
    def start_episode(self):
        def work():
            self.started.set();self.release.wait(2)
            try:
                self.control.command({"op":"wait","horizon":1})
                self.control.command({"op":"wait","horizon":1})
            except EpisodeClosed:pass
            except BaseException as exc:self.errors.append(exc)
        self.thread=threading.Thread(target=work,daemon=True);self.thread.start()
    def close(self):
        self.control.close();self.release.set()
        if self.thread and self.thread is not threading.current_thread():self.thread.join(1)


def test_real_ws_timeout_reconnect_same_request_one_computation():
    async def run():
        SlowActor.created=[]
        with tempfile.TemporaryDirectory(dir=LOCAL_RUN) as directory:
            agent=Season2Agent(robot_config="G2_crsB_wuji",runtime="isaac",output_root=directory,actor_factory=SlowActor,max_wait_s=2)
            async with websockets.serve(lambda ws:_serve_ws_handler(agent,ws),"127.0.0.1",0,max_size=None) as server:
                uri="ws://127.0.0.1:"+str(server.sockets[0].getsockname()[1]);request=payload(agent.contract)
                try:
                    async with websockets.connect(uri) as ws:
                        await ws.send(request)
                        with pytest.raises(asyncio.TimeoutError):await asyncio.wait_for(ws.recv(),.12)
                    for _ in range(100):
                        if agent._orphans:break
                        await asyncio.sleep(.005)
                    assert len(SlowActor.created)==1
                    actor=SlowActor.created[0];deadline=actor.control.deadline
                    assert not actor.control.closed and not actor.errors
                    # The original computation may finish with no live socket.
                    actor.release.set()
                    async with websockets.connect(uri) as ws:
                        await ws.send(request)
                        result=msgpack.unpackb(await asyncio.wait_for(ws.recv(),1),raw=False)["result"]
                        assert len(result["left_effector"])==1
                        assert len(SlowActor.created)==1 and agent.totals["dispatches"]==1
                        assert actor.control.deadline==deadline
                        await ws.send(payload(agent.contract,t=2))
                        await asyncio.wait_for(ws.recv(),1)
                        assert agent.totals["dispatches"]==2 and not actor.errors
                finally:
                    agent.on_drain();agent._executor.shutdown(wait=True)
    asyncio.run(run())


def test_orphan_expiry_no_late_reply_and_cancel():
    async def run():
        SlowActor.created=[]
        with tempfile.TemporaryDirectory(dir=LOCAL_RUN) as directory:
            agent=Season2Agent(robot_config="G2_crsB_wuji",runtime="isaac",output_root=directory,actor_factory=SlowActor,max_wait_s=.35)
            async with websockets.serve(lambda ws:_serve_ws_handler(agent,ws),"127.0.0.1",0,max_size=None) as server:
                uri="ws://127.0.0.1:"+str(server.sockets[0].getsockname()[1])
                try:
                    async with websockets.connect(uri) as ws:
                        await ws.send(payload(agent.contract))
                        for _ in range(400):
                            if SlowActor.created and SlowActor.created[0].started.is_set():break
                            await asyncio.sleep(.005)
                        assert SlowActor.created and SlowActor.created[0].started.is_set()
                        with pytest.raises(asyncio.TimeoutError):await asyncio.wait_for(ws.recv(),.06)
                    actor=SlowActor.created[0]
                    for _ in range(150):
                        if actor.control.closed:break
                        await asyncio.sleep(.005)
                    assert actor.control.closed
                    actor.release.set()
                    assert agent.totals["dispatches"]==0
                    assert actor.control.queued is None and actor.control.pending is None
                finally:agent.on_drain();agent._executor.shutdown(wait=True)
    asyncio.run(run())


def test_explicit_orphan_expiry_retires_pending_computation():
    from concurrent.futures import ThreadPoolExecutor
    from rc.agent_base import ReplyWithheld,AgentError
    SlowActor.created=[]
    with tempfile.TemporaryDirectory(dir=LOCAL_RUN) as directory:
        agent=Season2Agent(robot_config="G2_crsB_wuji",runtime="isaac",output_root=directory,actor_factory=SlowActor,max_wait_s=2)
        pool=ThreadPoolExecutor(max_workers=1)
        future=pool.submit(agent.prepare_ws_reply,"old",payload(agent.contract))
        try:
            for _ in range(200):
                if SlowActor.created and SlowActor.created[0].started.is_set():break
                time.sleep(.005)
            actor=SlowActor.created[0];sess=agent._sessions["old"]
            agent.on_session_close("old")
            assert not actor.control.closed
            agent._expire_orphan(sess)
            assert actor.control.closed and sess.meta["reconnect_expired"]
            with pytest.raises((ReplyWithheld,AgentError,EpisodeClosed)):future.result(timeout=2)
            with pytest.raises((ReplyWithheld,AgentError)):agent.prepare_ws_reply("new",payload(agent.contract))
            assert agent.totals["dispatches"]==0
        finally:agent.on_drain();pool.shutdown(wait=True);agent._executor.shutdown(wait=True)


def test_ambiguous_dispatched_reply_cannot_replay_or_authorize_recovery():
    from rc.agent_base import AgentError
    from season2_adapter.control import RecoveryRejected
    SlowActor.created=[]
    with tempfile.TemporaryDirectory(dir=LOCAL_RUN) as directory:
        class Immediate(SlowActor):
            def __init__(self,*args):super().__init__(*args);self.release.set()
        agent=Season2Agent(robot_config="G2_crsB_wuji",runtime="isaac",output_root=directory,actor_factory=Immediate,max_wait_s=2)
        try:
            pending=agent.prepare_ws_reply("old",payload(agent.contract))
            actor=SlowActor.created[0]
            # A reply leased to a socket may have reached the simulator: this
            # is deliberately different from a computation with no action yet.
            agent.on_session_close("old")
            assert actor.control.closed
            with pytest.raises(RecoveryRejected):actor.control.recovery_plan()
            with pytest.raises(AgentError):agent.prepare_ws_reply("new",payload(agent.contract))
            assert agent.totals["dispatches"]==1
        finally:agent.on_drain();agent._executor.shutdown(wait=True)


def test_drain_cancels_orphan_without_late_command():
    from concurrent.futures import ThreadPoolExecutor
    SlowActor.created=[]
    with tempfile.TemporaryDirectory(dir=LOCAL_RUN) as directory:
        agent=Season2Agent(robot_config="G2_crsB_wuji",runtime="isaac",output_root=directory,actor_factory=SlowActor,max_wait_s=2)
        pool=ThreadPoolExecutor(max_workers=1);future=pool.submit(agent.prepare_ws_reply,"old",payload(agent.contract))
        try:
            for _ in range(200):
                if SlowActor.created and SlowActor.created[0].started.is_set():break
                time.sleep(.005)
            agent.on_session_close("old");agent.on_drain()
            with pytest.raises(Exception):future.result(timeout=2)
            c=SlowActor.created[0].control
            assert c.closed and c.queued is None and agent.totals["dispatches"]==0
        finally:agent.on_drain();pool.shutdown(wait=True);agent._executor.shutdown(wait=True)
