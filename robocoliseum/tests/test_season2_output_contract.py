"""Exercise the Season2 contract through the retained provider loop, CPU only."""
import json
from types import SimpleNamespace
import pytest
from season2_adapter.runtime import FreehandActor
from season1_adapter.runtime import FreehandActor as BaseActor
from agents.freehand_season1.freehand_runtime.agent import Cancelled


def actor(tmp_path):
    a=FreehandActor.__new__(FreehandActor)
    dispatched=[]
    control=SimpleNamespace(config=SimpleNamespace(runtime="isaac"), log=lambda row:None, snapshot=SimpleNamespace(cameras=[]),
        plan=lambda cmd:{}, observe=lambda:{}, fk=lambda cmd:{},
        command=lambda cmd:dispatched.append(cmd) or {})
    BaseActor.__init__(a,tmp_path,control,connection=("https://unused.invalid",["test"]))
    a.contract_errors=0
    a.account=lambda response:None
    a.queue_snapshot=lambda text:None
    return a,dispatched


def call(obj):
    return {"name":"bash","call_id":"c","arguments":json.dumps({"command":json.dumps(obj),"description":"robot command"})}


def response(calls=(),text=""):
    return {"status":"completed","output":[*({"type":"function_call",**c} for c in calls),
        {"type":"message","role":"assistant","content":[{"type":"output_text","text":text}]}]}


HOLD={"code":{"op":"wait","horizon":1},"hand_targets":{"mode":"hold","source":"measured"}}
FINISH={"finish":{"status":"completed","reason":"Objective observed","task_success":True}}

@pytest.mark.parametrize("obj",[
    {"op":"unknown"},{"code":{"op":"wait"}},
    {"code":"print(1)","hand_targets":{}},
    {"code":{"op":"hand","side":"left","values":[0]*20},"hand_targets":{"mode":"hold","source":"measured"}},
    {**HOLD,"extra":1},
    {"code":{"op":"wait","horizon":float("nan")},"hand_targets":HOLD["hand_targets"]},
])
def test_invalid_no_dispatch(tmp_path,obj):
    a,sent=actor(tmp_path)
    decision,detail=a.response_contract([call(obj)],"")
    assert decision=="retry" and json.loads(detail)["error"]=="output_contract_error"
    assert sent==[]

@pytest.mark.parametrize("xyz",[[1,2],[1,2,3,4],[True,0,0],[0,float("inf"),0],["0",0,0]])
def test_bad_coordinates_before_solver(tmp_path,xyz):
    a,sent=actor(tmp_path)
    points={f:[0,0,0] for f in ("thumb","index","middle","ring","pinky")}
    points["thumb"]=xyz
    obj={"code":{"op":"hand_targets","side":"left"},"hand_targets":{"side":"left","frame":"hand_base","targets":points}}
    assert a.response_contract([call(obj)],"")[0]=="retry"
    assert sent==[]


def test_prose_then_valid_real_loop(tmp_path):
    a,sent=actor(tmp_path)
    responses=iter([response(text="I am done"),response([call(HOLD)]),response([call(FINISH)])])
    a.call_model=lambda:next(responses)
    status,detail=a.run_turn(interactive=True)
    assert status=="replied" and json.loads(detail)["finish"]==FINISH["finish"]
    assert sent==[HOLD["code"]]
    assert a.contract_errors==0
    assert any("output_contract_error" in json.dumps(x) for x in a.items)


def test_invalid_exhaustion_real_loop(tmp_path):
    a,sent=actor(tmp_path)
    a.call_model=lambda:response(text="done")
    status,detail=a.run_turn(interactive=True)
    assert status=="output_contract_error"
    assert a.meta["turn"]==3 and sent==[]
    assert json.loads(detail)["dispatched"] is False


@pytest.mark.parametrize("reported",[{}, {"task_success":"unknown"}, {"task_success":False}])
def test_unconfirmed_completion_reassesses_without_dispatch(tmp_path,reported):
    a,sent=actor(tmp_path)
    finish={"finish":{"status":"completed","reason":"Stopped before meeting objective",**reported}}
    result,detail=a.response_contract([call(finish)], "")
    feedback=json.loads(detail)
    assert result=="retry" and feedback["reason"]=="actor_completion_unconfirmed"
    assert feedback["task_success"]=="unknown" and feedback["dispatched"] is False
    assert a.contract_errors==0 and sent==[]


def test_cancel(tmp_path):
    a,sent=actor(tmp_path)
    a.cancel()
    with pytest.raises(Cancelled):a.run_turn(interactive=True)
    assert sent==[]


def test_readonly_and_multi_call_atomicity(tmp_path):
    a,sent=actor(tmp_path)
    assert a.response_contract([call({"op":"observe"})],"")[0]=="accept"
    assert a.response_contract([call({"op":"fk","side":"left","frame":"base_link","link":"tip"})],"")[0]=="accept"
    a.control.snapshot.camera=lambda name:SimpleNamespace(locate=lambda uv:{})
    assert a.response_contract([call({"op":"locate","uv":[0,0]})],"")[0]=="accept"
    assert a.response_contract([call(HOLD),call({"op":"wait"})],"")[0]=="retry"
    assert sent==[]


def test_hand_targets_reuses_ik_without_dispatch_during_validation(tmp_path):
    a,sent=actor(tmp_path)
    points={f:[0.01,0.02,0.03] for f in ("thumb","index","middle","ring","pinky")}
    obj={"code":{"op":"hand_targets","side":"right"},"hand_targets":{"side":"right","frame":"hand_base","targets":points}}
    checked=[]
    a.control.command=lambda cmd:checked.append(cmd) or {}
    assert a.response_contract([call(obj)],"")[0]=="accept"
    assert checked[0]["preview"] is True
    args=json.loads(call(obj)["arguments"])
    assert "error" not in json.loads(a.tool_bash(args,1))
    assert checked[-1]=={"op":"hand_targets",**obj["hand_targets"]}
    obj["hand_targets"]["side"]="left"
    checked.clear()
    assert a.response_contract([call(obj)],"")[0]=="retry" and checked==[]


def test_initial_observation_contains_both_measured_hands(tmp_path):
    from season2_adapter.contracts import RobotContract
    from season2_adapter.control import EpisodeControl
    from test_season2_adapter import snap
    config=RobotContract("G2_crsB_wuji","isaac")
    control=EpisodeControl(snap(config),config)
    a=FreehandActor(tmp_path,control,connection=("https://unused.invalid",["test"]))
    observation=a.initial_observation()
    assert set(observation["hands"])=={"left","right"}
    for hand in observation["hands"].values():
        assert len(hand["hand_base"])==5
        assert "measured joints" in hand["source"]
    assert control.queued is None and control.pending is None


def test_legacy_actions_validate_atomically(tmp_path):
    from season2_adapter.contracts import RobotContract
    from season2_adapter.control import EpisodeControl
    from test_season2_adapter import snap
    config=RobotContract("G2_crsB_wuji","isaac")
    control=EpisodeControl(snap(config),config)
    a=FreehandActor(tmp_path,control,connection=("https://unused.invalid",["test"]))
    s=control.snapshot
    commands=[
        {"op":"wait","horizon":1},
        {"op":"joints","side":"left","values":list(s.joints[:7])},
        {"op":"hand","side":"right","values":list(s.grippers[20:])},
        {"op":"coordinated","left_arm":list(s.joints[:7]),"right_arm":list(s.joints[7:]),
         "left_hand":list(s.grippers[:20]),"right_hand":list(s.grippers[20:])},
    ]
    for cmd in commands:
        assert a.response_contract([call(cmd)],"")[0]=="accept"
        assert control.queued is None and control.pending is None
    invalid={**commands[-1],"right_hand":[100]*20}
    assert a.response_contract([call(invalid)],"")[0]=="retry"
    assert control.queued is None and control.pending is None
    config=RobotContract("G2_omnipicker","isaac")
    control=EpisodeControl(snap(config),config)
    a.control=control
    assert a.response_contract([call({"op":"grip","side":"left","opening":0.5})],"")[0]=="accept"
    assert a.response_contract([call({"op":"grip","side":"left","opening":2})],"")[0]=="retry"
    assert control.queued is None


def test_legacy_action_real_provider_loop(tmp_path):
    a,sent=actor(tmp_path)
    cmd={"op":"wait","horizon":1}
    responses=iter([response(text="I am done"),response([call(cmd)]),response([call(FINISH)])])
    a.call_model=lambda:next(responses)
    assert a.run_turn(interactive=True)[0]=="replied"
    assert sent==[cmd]


@pytest.mark.parametrize("reason",["Wuji requires 20 absolute hand joint values", "requested motion exceeds bounded horizon"])
def test_specific_validation_reason_and_no_dispatch(tmp_path,reason):
    a,sent=actor(tmp_path)
    def reject(cmd): raise ValueError(reason)
    a.control.plan=reject
    decision,detail=a.response_contract([call({"op":"wait"})],"")
    assert decision=="retry" and json.loads(detail)["reason"]==reason
    assert sent==[]


def test_exception_diagnostics_do_not_echo_untrusted_values():
    for exc in (ValueError("secret-token-abc"),KeyError("secret-token-abc"),TypeError("private payload")):
        assert "secret" not in FreehandActor.rejection_reason(exc)
        assert "private" not in FreehandActor.rejection_reason(exc)


def real_actor(tmp_path, runtime="isaac"):
    from season2_adapter.contracts import RobotContract
    from season2_adapter.control import EpisodeControl
    from test_season2_adapter import snap
    c=RobotContract("G2_crsB_wuji",runtime)
    control=EpisodeControl(snap(c),c)
    a=FreehandActor(tmp_path,control,connection=("https://unused.invalid",["test"]))
    a.account=lambda response:None
    a.queue_snapshot=lambda text:None
    return a


def test_rejected_commands_recover_in_provider_loop(tmp_path):
    a=real_actor(tmp_path)
    c=a.control
    joints=list(c.snapshot.joints[:7]);joints[0]+=.5
    commands=[
        {"op":"joints","side":"left","values":joints,"horizon":1},
        {"op":"move","side":"left","frame":"base_link","link":c.models["left"].tip,
         "xyz":[0,0,0],"rotation":[[0,0,0]]*3},
        {"op":"locate","camera":"head","uv":[0,0]},
    ]
    responses=iter([response(text="done"),*[response([call(cmd)]) for cmd in commands],
                    response([call({"op":"observe"})]),response([call(FINISH)])])
    a.call_model=lambda:next(responses)
    deadline=a.episode_deadline_monotonic
    status,detail=a.run_turn(interactive=True)
    assert status=="replied" and json.loads(detail)["finish"]==FINISH["finish"]
    outputs=[json.loads(x["output"]) for x in a.items if x.get("type")=="function_call_output"]
    rejected=[x for x in outputs if x.get("error")=="command_rejected"]
    assert len(rejected)==3
    assert rejected[0]["motion_bounds"]["arm_allowed_delta"]==.025
    assert rejected[0]["motion_bounds"]["arm_max_delta"]==pytest.approx(.5)
    assert a.contract_errors==0 and a.episode_deadline_monotonic==deadline
    assert c.queued is None and c.pending is None


def test_invalid_measured_state_aborts_without_dispatch(tmp_path):
    import dataclasses
    a=real_actor(tmp_path,"mujoco")
    c=a.control
    hand=list(c.snapshot.grippers);hand[0]=c.config.grip_bounds[0,1]+.01
    c.snapshot=dataclasses.replace(c.snapshot,grippers=tuple(hand))
    a.call_model=lambda:response([call({"op":"wait","horizon":1})])
    status,detail=a.run_turn(interactive=True)
    assert status=="aborted_invalid_state" and json.loads(detail)["status"]=="aborted"
    assert c.queued is None and c.snapshot.grippers[0]==hand[0]


@pytest.mark.parametrize("finish",[False,True])
@pytest.mark.parametrize("sent",[False,True])
def test_cancellation_or_finish_releases_feedback_wait(tmp_path,finish,sent):
    import threading
    a=real_actor(tmp_path)
    c=a.control;errors=[]
    def work():
        try:a.tool_bash(json.loads(call({"op":"wait","horizon":1})["arguments"]),1)
        except Cancelled:errors.append("cancelled")
    t=threading.Thread(target=work,daemon=True);t.start()
    try:
        with c.condition:
            assert c.condition.wait_for(lambda:c.queued is not None,timeout=2)
        if sent:
            chunk=c.take_chunk(timeout=1);c.sent(chunk)
        if finish:c.finish("blocked")
        else:a.cancel()
        t.join(2)
        assert not t.is_alive() and errors==["cancelled"]
        assert c.queued is None and c.pending is None and c.dispatched is None
        if finish:
            with pytest.raises(RuntimeError,match="requires a validated final action"):
                c.take_chunk(timeout=.01)
    finally:
        c.close();t.join(2)


def test_malformed_schema_still_consumes_counter(tmp_path):
    a=real_actor(tmp_path)
    for n in range(1,4):
        decision,detail=a.response_contract([call({"op":"joints","side":"left","values":[0]})],"")
        assert json.loads(detail)["error"]=="output_contract_error"
        assert a.contract_errors==n
    assert decision=="output_contract_error"


def test_rotation_shape_is_schema_error(tmp_path):
    a=real_actor(tmp_path)
    cmd={"op":"move","side":"left","frame":"base_link","link":a.control.models["left"].tip,
         "xyz":[0,0,0],"rotation":[0,0,0]}
    decision,detail=a.response_contract([call(cmd)],"")
    assert decision=="retry" and json.loads(detail)["error"]=="output_contract_error"
    assert a.contract_errors==1


def test_blocked_reassess_more_than_eight_controller_chunks(tmp_path):
    import dataclasses
    import threading
    a=real_actor(tmp_path)
    c=a.control
    blocked={"finish":{"status":"blocked","reason":"Failed grasp; movement unconfirmed"}}
    replies=iter([response([call(blocked)]),*[response([call({"op":"wait","horizon":2})]) for _ in range(10)],response([call(FINISH)])])
    calls=[]
    def model():
        calls.append(1)
        return next(replies)
    a.call_model=model
    deadline=a.episode_deadline_monotonic
    result=[]
    t=threading.Thread(target=lambda:result.append(a.run_turn(interactive=True)),daemon=True)
    t.start()
    chunks=[]
    try:
        for _ in range(10):
            chunk=c.take_chunk(timeout=3);chunks.append(chunk);c.sent(chunk)
            c.update(dataclasses.replace(c.snapshot,timestamp=(c.snapshot.timestamp or 0)+1,token=str(len(chunks))))
        t.join(3)
        assert not t.is_alive()
        assert result[0][0]=="replied" and json.loads(result[0][1])["task_success"]=="unknown"
        assert len(calls)==12 and len(chunks)==10
        assert sum(len(chunk["left_arm"]["values"]) for chunk in chunks)==20
        assert a.episode_deadline_monotonic==deadline
        assert "continue_planning" in json.dumps(a.items)
    finally:
        c.close();t.join(3)


def test_wall_timeout_typed_and_deadline_not_reset(tmp_path):
    a=real_actor(tmp_path)
    deadline=a.episode_deadline_monotonic
    assert (a.cfg["request_timeout_s"],a.cfg["model_call_timeout_s"])==(180,360)
    assert deadline-a.started_at==1500
    a.expire()
    assert a.control.termination=={"status":"aborted","reason":"episode_wall_timeout","task_success":"unknown"}
    a.end_planning("aborted","cancelled")
    assert a.control.termination["reason"]=="episode_wall_timeout"
    assert a.episode_deadline_monotonic==deadline


@pytest.mark.parametrize("failure",["cancelled","provider_timeout","runtime_failure","output_contract_error"])
def test_technical_abort_never_becomes_terminal_completion(tmp_path,failure):
    a=real_actor(tmp_path,"mujoco")
    a.end_planning("aborted",failure)
    with pytest.raises(RuntimeError,match="Season2 aborted"):
        a.control.take_chunk(timeout=.01)


def test_native_terminal_is_authoritative_and_survives_cancel(tmp_path):
    a=real_actor(tmp_path)
    c=a.control
    c.termination={"status":"native_terminal","reason":"protocol_episode_done","task_success":"unknown"}
    a.cancel()
    a.end_planning("aborted","cancelled")
    assert c.termination["status"]=="native_terminal"
    assert c.termination["task_success"]=="unknown"


def test_invalid_pinky_abort_retains_exact_numeric_evidence(tmp_path):
    import dataclasses
    a=real_actor(tmp_path)
    c=a.control
    hand=list(c.snapshot.grippers)
    k=c.config.grip_names.index("hand_r_pinky_joint1")
    hand[k]=-.16499948501586914
    c.snapshot=dataclasses.replace(c.snapshot,grippers=tuple(hand))
    before=c.snapshot
    status,detail=a.response_contract([call({"op":"wait","horizon":1})],"")
    evidence=json.loads(detail)
    assert status=="aborted_invalid_state"
    assert evidence["validator"]=="measured state outside official joint limits"
    assert evidence["joint_violations"]==[{"joint":"hand_r_pinky_joint1",
        "measured":hand[k],"lower":-.1626,"upper":1.5585,
        "units":"radians","bounds_source":"official",
        "violation":-.1626-hand[k],"measured_bound_tolerance":1e-4,"status":"invalid"}]
    assert c.snapshot is before and c.queued is None and c.pending is None
    # A new in-bounds native observation can be planned without changing limits.
    hand[k]=-.15
    c.snapshot=dataclasses.replace(before,grippers=tuple(hand))
    assert c.measured_limit_violations()==[]
    c.plan({"op":"wait","horizon":1})


@pytest.fixture
def native_isaac_protocol():
    """Use the native wire checks without importing the simulator/GPU runtime."""
    import ast
    from collections import deque
    from copy import deepcopy
    from pathlib import Path
    import numpy as np
    source=Path(__file__).resolve().parents[2]/("third_party/genie_sim/source/geniesim_benchmark/src/"
                                              "geniesim_benchmark/benchmark/policy/corobotpolicy.py")
    if not source.is_file():
        pytest.skip("native CoRobot checkout unavailable")
    tree=ast.parse(source.read_text())
    policy=next(node for node in tree.body if isinstance(node,ast.ClassDef) and node.name=="CoRobotPolicy")
    names={"_accept_no_action_termination","_update_server_episode_done","_parse_result"}
    policy.bases=[]
    policy.body=[node for node in policy.body if isinstance(node,ast.FunctionDef) and node.name in names]
    scope={"np":np,"deepcopy":deepcopy}
    exec(compile(ast.Module(body=[policy],type_ignores=[]),str(source),"exec"),scope)
    parser=scope["CoRobotPolicy"]()
    parser.action_buffer=deque()
    parser.server_episode_done=False
    parser.server_episode_termination=None

    def receive(result):
        if parser._accept_no_action_termination(result):
            return []
        parser._update_server_episode_done(result)
        return parser._parse_result(result)

    return parser,receive


def test_isaac_completion_and_native_ack_via_local_transport(native_isaac_protocol):
    import msgpack
    import tempfile
    from season2_adapter.transport import LOCAL_RUN, Season2Agent
    from test_season2_adapter import payload

    parser,receive=native_isaac_protocol
    actors=[]
    unconfirmed={"finish":{"status":"completed","reason":"Objective unconfirmed","task_success":"unknown"}}
    blocked={"finish":{"status":"blocked","reason":"Need another view","task_success":True}}
    class Actor(FreehandActor):
        def __init__(self,root,control):
            super().__init__(root,control,connection=("https://unused.invalid",["test"]))
            self.account=lambda response:None
            self.fresh_images=lambda:[]
            self.queue_snapshot=lambda text:None
            self.replies=iter([unconfirmed,blocked,unconfirmed,{"op":"joints","side":"left",
                "values":[control.snapshot.joints[0]+.01,*control.snapshot.joints[1:7]],"horizon":1},FINISH])
            self.call_model=lambda:response([call(next(self.replies))])
            actors.append(self)

    with tempfile.TemporaryDirectory(dir=LOCAL_RUN) as directory:
        agent=Season2Agent(robot_config="G2_crsB_wuji",runtime="isaac",output_root=directory,actor_factory=Actor,max_wait_s=5)
        def request(t,arm=None,done=False):
            pending=agent.prepare_ws_reply("s",payload(agent.contract,t=t,arm=None if arm is None else arm.tolist(),done=done))
            agent.finish_ws_reply("s",pending,sent=True)
            return msgpack.unpackb(pending.data,raw=False)["result"]
        try:
            first=request(1)
            first_action,=receive(first)
            assert not parser.server_episode_done and "episode_done" not in first
            control=actors[0].control
            assert first_action["arm"][0]==pytest.approx(control.snapshot.joints[0]+.01)
            details=[json.loads(x["output"]) for x in actors[0].items if x.get("type")=="function_call_output"]
            assert [d["reason"] for d in details[:3]]==["actor_completion_unconfirmed","actor_reported_blocked","actor_completion_unconfirmed"]
            final=request(2,first_action["arm"])
            final_action,=receive(final)
            assert parser.server_episode_done and parser.server_episode_termination is None
            assert final_action["arm"].tolist()==first_action["arm"].tolist()
            assert control.delivery_sent and control.termination["task_success"]=="unknown"
            assert not agent._sessions["s"].episodes[-1].terminal_seen
            with pytest.raises(RuntimeError,match="expected native episode_done"):
                request(3,final_action["arm"])
            ack=request(4,final_action["arm"],done=True)
            assert len(receive(ack))==1
            assert control.termination=={"status":"native_terminal","reason":"protocol_episode_done","task_success":"unknown"}
            assert agent.totals["dispatches"]==agent.totals["steps"]==2
        finally:
            agent.on_drain();agent._executor.shutdown(wait=True)


def test_isaac_completion_without_legal_hold_reassesses_then_native_cap(tmp_path,native_isaac_protocol):
    import dataclasses
    from rc.corobot import decode_request
    from season2_adapter.transport import Season2Agent
    from test_season2_adapter import payload

    parser,receive=native_isaac_protocol
    a=real_actor(tmp_path)
    c=a.control
    grip=list(c.snapshot.grippers)
    grip[0]=c.config.grip_bounds[0,0]-.01
    c.snapshot=dataclasses.replace(c.snapshot,grippers=tuple(grip))
    decision,detail=a.response_contract([call(FINISH)],"")
    assert decision=="retry" and json.loads(detail)["reason"]=="no_valid_completion_hold"
    assert c.termination is None and c.queued is None and c.snapshot.grippers==tuple(grip)
    native=Season2Agent.__new__(Season2Agent)
    native.contract=c.config
    ep=SimpleNamespace(meta={"control":c,"actor":a})
    ack=native.terminal_result(ep,decode_request(payload(c.config,t=2,grip=grip,done=True)),None)
    assert receive(ack)==[]
    assert parser.server_episode_termination["termination_reason"]=="no_valid_hold"
    assert c.termination["status"]=="native_terminal" and c.closed


@pytest.mark.parametrize("cancel",[False,True])
def test_queued_isaac_completion_cannot_dispatch_after_deadline_or_cancel(tmp_path,cancel):
    import time
    from season1_adapter.control import EpisodeClosed

    a=real_actor(tmp_path)
    c=a.control
    a.end_planning("completed","explicit_completed")
    assert c.queued is not None
    if cancel:
        a.cancel()
    else:
        c.deadline=time.monotonic()-1
    with pytest.raises(EpisodeClosed):
        c.take_chunk(timeout=.01)
    assert c.queued is None and c.dispatched is None
    if not cancel:
        assert c.termination["reason"]=="episode_wall_timeout"
