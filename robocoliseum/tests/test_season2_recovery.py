"""CPU recovery contract tests; no claims about native physical safety."""
import dataclasses
import json
import threading
import time
from types import SimpleNamespace
import numpy as np
import pytest
from season2_adapter.control import RecoveryRejected, EpisodeClosed
from test_season2_output_contract import real_actor, call, response, FINISH


def prepared(tmp_path):
    a=real_actor(tmp_path);c=a.control
    hand=list(c.snapshot.grippers);hand[36]=-.031309064477682114
    c.snapshot=dataclasses.replace(c.snapshot,grippers=tuple(hand))
    out=c.plan({"op":"wait","horizon":1})
    c.queued=out;c.sent(c.take_chunk(timeout=.1));c.delivery_succeeded(out)
    hand[36]=-.1650436520576477
    c.update(dataclasses.replace(c.snapshot,timestamp=c.snapshot.timestamp+1,token="invalid",grippers=tuple(hand)))
    return a,c


def feed(c, valid=True):
    out=c.take_chunk(timeout=2);c.sent(out);c.delivery_succeeded(out)
    hand=out["left_effector"][-1]+out["right_effector"][-1] if valid else c.snapshot.grippers
    c.update(dataclasses.replace(c.snapshot,timestamp=c.snapshot.timestamp+1,token="new",grippers=tuple(hand)))
    return out


def test_feasible_pure_plan_and_normal_guard(tmp_path):
    a,c=prepared(tmp_path);before=c.snapshot
    out=c.recovery_plan()
    assert c.snapshot is before and not c.recovery_used and c.queued is None
    assert c.validate(out)>=4
    assert out["right_effector"][-1][16]==pytest.approx(-.031309064477682114)
    with pytest.raises(ValueError,match="measured state"):c.plan({"op":"wait"})


@pytest.mark.parametrize("failure",["severe","missing","pending","used","stale","nonfinite","expired","waist","wheels"])
def test_refusals_never_dispatch(tmp_path,failure):
    a,c=prepared(tmp_path)
    if failure=="severe":
        h=list(c.snapshot.grippers);h[36]=-.49855
        c.snapshot=dataclasses.replace(c.snapshot,grippers=tuple(h));c.confirmed=(c.confirmed[0],c.snapshot)
    elif failure=="missing":c.confirmed=None
    elif failure=="pending":c.pending=(None,)
    elif failure=="used":c.recovery_used=True
    elif failure=="stale":c.snapshot=dataclasses.replace(c.snapshot,token="other")
    elif failure=="nonfinite":
        c.snapshot=dataclasses.replace(c.snapshot,head=(float("nan"),));c.confirmed=(c.confirmed[0],c.snapshot)
    elif failure=="expired":c.deadline=time.monotonic()-1
    elif failure=="waist":
        c.snapshot=dataclasses.replace(c.snapshot,waist=());c.confirmed=(c.confirmed[0],c.snapshot)
    elif failure=="wheels":c.confirmed[0]["wheels"]={"kind":"POSE_DELTA","values":[[0,0,0]]}
    with pytest.raises(RecoveryRejected):c.recovery_plan()
    assert c.queued is None


def test_sent_alone_not_confirmed(tmp_path):
    a=real_actor(tmp_path);c=a.control
    c.sent(c.plan({"op":"wait"}))
    c.update(dataclasses.replace(c.snapshot,timestamp=2,token="second"))
    assert c.confirmed is None


@pytest.mark.parametrize("valid",[True,False])
def test_provider_loop_recovery_fresh_feedback(tmp_path,valid):
    a,c=prepared(tmp_path)
    replies=iter([response([call({"op":"wait"})]),response([call(FINISH)])])
    a.call_model=lambda:next(replies)
    result=[];errors=[]
    def run():
        try:result.append(a.run_turn(interactive=True))
        except BaseException as e:errors.append(e)
    t=threading.Thread(target=run);t.start()
    try:
        out=feed(c,valid);t.join(3)
        assert not t.is_alive() and not errors
        assert result[0][0]==("replied" if valid else "aborted_invalid_state")
        assert c.recovery_used and c.queued is None
        if not valid:assert json.loads(result[0][1])["recovery_reason"]=="recovery_persistent_invalid_state"
        with pytest.raises(RecoveryRejected):c.recovery_plan()
    finally:c.close();t.join(2)


@pytest.mark.parametrize("cancel",[True,False])
def test_timeout_cancel_and_no_late_dispatch(tmp_path,cancel):
    a,c=prepared(tmp_path);errors=[]
    def run():
        try:c.recover(time.monotonic()+(.5 if cancel else .04))
        except (RecoveryRejected,EpisodeClosed) as e:errors.append(e)
    t=threading.Thread(target=run);t.start()
    with c.condition:assert c.condition.wait_for(lambda:c.queued is not None,timeout=1)
    if cancel:c.close()
    t.join(2)
    assert not t.is_alive() and errors and c.queued is None
    with pytest.raises((RuntimeError,EpisodeClosed,RecoveryRejected)):c.sent({})


def test_all_arm_hand_and_native_rows_checked(tmp_path):
    a,c=prepared(tmp_path)
    q=list(c.snapshot.joints);q[0]=c.config.arm_bounds[0,0]-.001
    c.snapshot=dataclasses.replace(c.snapshot,joints=tuple(q));c.confirmed=(c.confirmed[0],c.snapshot)
    # Large return to prior midpoint may have no single common feasible horizon.
    try:out=c.recovery_plan()
    except RecoveryRejected:return
    c.validate(out)
    assert np.max(np.abs(np.diff(np.vstack([q,np.c_[out["left_arm"]["values"],out["right_arm"]["values"]]]),axis=0)))<=.025+1e-10
    c.native_bounds=np.r_[c.config.arm_bounds,c.config.grip_bounds].copy()
    c.native_bounds[50,0]=0
    with pytest.raises(RecoveryRejected):c.recovery_plan()


def test_stale_feedback_cannot_finish_recovery(tmp_path):
    a,c=prepared(tmp_path);before=c.snapshot
    with pytest.raises(ValueError,match="stale observation"):c.update(before)
    assert c.snapshot is before


def test_transport_disconnect_rejects_history(tmp_path):
    from season2_adapter.transport import Season2Agent
    a,c=prepared(tmp_path)
    agent=Season2Agent.__new__(Season2Agent)
    agent._lock=threading.Lock();agent._ws_changed=threading.Condition(agent._lock)
    sess=SimpleNamespace(episodes=[SimpleNamespace(meta={"control":c},terminal_seen=False,episode_idx=0,dispatches=1)],meta={"task_name":"test"})
    agent.max_wait_s=1
    agent._sessions={"s":sess};agent._closed=set();agent._ws_pending={};agent._orphans={};agent._ws_retired=set()
    agent.on_session_close("s")
    assert not c.closed and c.confirmed is None
    with pytest.raises(RecoveryRejected):c.recovery_plan()
    agent._expire_orphan(sess)
    assert c.closed


def test_old_committed_state_rejected(tmp_path):
    a,c=prepared(tmp_path);c.snapshot_committed_at-=31
    with pytest.raises(RecoveryRejected,match="stale"):c.recovery_plan()


def test_waist_channel_bounds_and_first_step(tmp_path):
    a,c=prepared(tmp_path)
    prior,feedback=c.confirmed
    prior["waist"]={"kind":"JOINT_ABS","values":[list(feedback.waist)]}
    waist=list(feedback.waist);waist[0]+=.2
    c.snapshot=dataclasses.replace(feedback,waist=tuple(waist));c.confirmed=(prior,c.snapshot)
    out=c.recovery_plan()
    assert np.max(np.abs(np.diff(np.vstack([waist,out["waist"]["values"]]),axis=0)))<=.025+1e-10
    assert out["waist"]["values"][-1]==pytest.approx(feedback.waist)


def test_local_transport_provider_recovery_then_next_episode(tmp_path):
    import tempfile
    from season2_adapter.transport import Season2Agent,LOCAL_RUN
    from season2_adapter.runtime import FreehandActor
    from test_season2_adapter import payload
    import msgpack
    actors=[]
    class LocalActor(FreehandActor):
        def __init__(self,root,control):
            super().__init__(root,control,connection=("https://unused.invalid",["test"]))
            self.account=lambda x:None;self.queue_snapshot=lambda x:None
            self.fresh_images=lambda:[]
            replies=iter([response([call({"op":"wait","horizon":1})]),response([call({"op":"wait","horizon":1})]),response([call(FINISH)])])
            self.call_model=lambda:next(replies)
            actors.append(self)
    with tempfile.TemporaryDirectory(dir=LOCAL_RUN) as directory:
        agent=Season2Agent(robot_config="G2_crsB_wuji",runtime="isaac",output_root=directory,actor_factory=LocalActor,max_wait_s=5)
        c=agent.contract
        hand=np.mean(c.grip_bounds,axis=1);hand[36]=-.031309064477682114
        def request(t,hand,episode=0,done=False):
            pending=agent.prepare_ws_reply("s",payload(c,t=t,grip=hand,episode=episode,done=done))
            agent.finish_ws_reply("s",pending,sent=True)
            return msgpack.unpackb(pending.data,raw=False)["result"]
        try:
            first=request(1,hand)
            assert actors[0].control.confirmed is None
            invalid=hand.copy();invalid[36]=-.1650436520576477
            recovered=request(2,invalid)
            assert actors[0].control.recovery_used
            assert len(recovered["left_effector"])>1
            valid=recovered["left_effector"][-1]+recovered["right_effector"][-1]
            end=request(3,valid)
            assert end["episode_done"] is True and end["left_effector"]==[valid[:20]]
            ack=request(4,valid,done=True)
            assert ack["episode_done"] is True and actors[0].control.termination["status"]=="native_terminal"
            next_chunk=request(5,hand,episode=1)
            assert "left_arm" in next_chunk and len(actors)==2
            assert not actors[1].control.recovery_used
        finally:
            agent.on_drain();agent._executor.shutdown(wait=True)


def test_failed_send_closes_recovery_provenance(tmp_path):
    from season2_adapter.transport import Season2Agent
    a,c=prepared(tmp_path)
    agent=Season2Agent.__new__(Season2Agent)
    agent._lock=threading.Lock();agent._ws_changed=threading.Condition(agent._lock)
    pending=SimpleNamespace(owner="s",sent=False,request_id="test",session=SimpleNamespace(episodes=[SimpleNamespace(meta={"control":c})]))
    agent.finish_ws_reply("s",pending,sent=False)
    assert c.closed and c.confirmed is None


def test_dispatched_but_unacknowledged_send_cannot_confirm(tmp_path):
    a=real_actor(tmp_path);c=a.control
    out=c.plan({"op":"wait"});c.queued=out;c.sent(c.take_chunk(timeout=.1))
    c.update(dataclasses.replace(c.snapshot,timestamp=c.snapshot.timestamp+1,token="unacknowledged"))
    assert c.confirmed is None
    with pytest.raises(RecoveryRejected,match="unconfirmed"):c.recovery_plan()


@pytest.mark.parametrize("end",["close","finish"])
def test_native_terminal_after_close_or_finish(tmp_path,end):
    from season2_adapter.transport import Season2Agent
    from test_season2_adapter import payload
    from rc.corobot import decode_request
    a,c=prepared(tmp_path)
    getattr(c,end)()
    agent=Season2Agent.__new__(Season2Agent);agent.contract=c.config
    ep=SimpleNamespace(meta={"control":c,"actor":a})
    result=agent.terminal_result(ep,decode_request(payload(c.config,t=3,done=True)),None)
    assert result["episode_done"] is True
    assert c.termination["status"]=="native_terminal"
    assert c.confirmed is None and ep.meta=={}


def test_failed_send_then_newer_observation_cannot_confirm(tmp_path):
    from season2_adapter.transport import Season2Agent
    a=real_actor(tmp_path);c=a.control
    out=c.plan({"op":"wait"});c.queued=out;c.sent(c.take_chunk(timeout=.1))
    agent=Season2Agent.__new__(Season2Agent)
    agent._lock=threading.Lock();agent._ws_changed=threading.Condition(agent._lock)
    pending=SimpleNamespace(owner="s",sent=False,request_id="failed",session=SimpleNamespace(episodes=[SimpleNamespace(meta={"control":c})]))
    agent.finish_ws_reply("s",pending,sent=False)
    with pytest.raises(EpisodeClosed):c.update(dataclasses.replace(c.snapshot,timestamp=c.snapshot.timestamp+1))
    assert c.confirmed is None


@pytest.mark.parametrize("boundary",["enqueue","take","send"])
def test_absolute_deadline_prevents_ordinary_late_dispatch(tmp_path,boundary):
    a=real_actor(tmp_path);c=a.control
    out=c.plan({"op":"wait","horizon":1})
    if boundary in ("take","send"):c.queued=out
    if boundary=="send":out=c.take_chunk(timeout=.1)
    c.deadline=time.monotonic()-1
    with pytest.raises(EpisodeClosed):
        if boundary=="enqueue":c.execute_chunk(out)
        elif boundary=="take":c.take_chunk(timeout=.1)
        else:c.sent(out)
    assert c.queued is None and c.pending is None and c.dispatched is None
    assert c.termination["reason"]=="episode_wall_timeout"


def test_delayed_provider_return_with_unscheduled_timer_cannot_dispatch(tmp_path):
    a=real_actor(tmp_path);c=a.control
    def model():
        c.deadline=time.monotonic()-1
        return response([call({"op":"wait","horizon":1})])
    a.call_model=model
    from agents.freehand_season1.freehand_runtime.agent import Cancelled
    with pytest.raises(Cancelled):a.run_turn(interactive=True)
    assert c.queued is None and c.pending is None and c.dispatched is None
