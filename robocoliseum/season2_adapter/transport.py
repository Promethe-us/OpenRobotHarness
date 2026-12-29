"""Season II per-episode transport factory."""
import json,uuid,time,threading
import msgpack
import numpy as np
from pathlib import Path
from rc.agent_base import BaseAgent, AgentError
from rc.corobot import decode_request,encode_result
from .observation import Snapshot
from .contracts import RobotContract
from .control import EpisodeControl
from .runtime import FreehandActor

LOCAL_RUN=Path(__file__).resolve().parents[2]/"local_run"
class Season2Agent(BaseAgent):
 name="freehand-season2"; model="gpt-6.2-astra"
 def __init__(self,*,robot_config,runtime,output_root=None,actor_factory=None,hand_settings=None,**kwargs):
  super().__init__(**kwargs); self.contract=RobotContract(robot_config,runtime); self.output_root=Path(output_root or LOCAL_RUN/"episodes").resolve()
  if not self.output_root.is_relative_to(LOCAL_RUN.resolve()):raise ValueError("outputs must be inside workspace local_run")
  self.actor_factory=actor_factory or FreehandActor
  self.hand_settings=hand_settings
 def _session_for(self,session_id,obs,adopt=None):
  sess,fresh=super()._session_for(session_id,obs,adopt)
  with self._lock:
   if sess.meta.get("reconnect_expired"):
    self._sessions.pop(session_id,None)
    raise AgentError("reconnect grace expired")
   timer=sess.meta.pop("reconnect_timer",None)
   if timer is not None:timer.cancel()
  return sess,fresh
 def _expire_orphan(self,sess,generation=None):
  with self._lock:
   if generation is not None and sess.meta.get("reconnect_generation") is not generation:return
   if any(s is sess for s in self._sessions.values()):return
   sess.meta["reconnect_expired"]=True
   for pending in self._ws_pending.values():
    if pending.session is sess:pending.retired=True
   self._ws_changed.notify_all()
  for ep in sess.episodes:
   c=ep.meta.get("control")
   if c is not None:
    with c.condition:
     c.termination={"status":"aborted","reason":"reconnect_timeout","task_success":"unknown"}
     c.close()
   actor=ep.meta.get("actor")
   if actor is not None:actor.close()
 def on_session_close(self,session_id):
  with self._lock:sess=self._sessions.get(session_id)
  # BaseAgent retains the exact request computation and immutable reply lease.
  # Losing a socket before an action exists does not invalidate that computation.
  super().on_session_close(session_id)
  if sess is None:return
  for ep in sess.episodes:
   c=ep.meta.get("control")
   if c is None:continue
   with c.condition:
    c.confirmed=None
    safe=c.pending is None and c.dispatched is None and not c.closed and not c.finished
    if not safe:
     c.confirmed=None;c.inflight_plan=None;c.close()
     continue
    grace=max(0.,min(self.max_wait_s,c.deadline-time.monotonic()))
   with self._lock:
    if any(s is sess for s in self._sessions.values()):continue
    old=sess.meta.pop("reconnect_timer",None)
    if old is not None:old.cancel()
    generation=object();sess.meta["reconnect_generation"]=generation
    timer=threading.Timer(grace,self._expire_orphan,args=(sess,generation))
    timer.daemon=True;sess.meta["reconnect_timer"]=timer;timer.start()
 def prepare_ws_reply(self,session_id,payload):
  pending=super().prepare_ws_reply(session_id,payload)
  # An immutable cached response is replayable only while its controller is
  # still live. An ambiguous send, cancellation, or expiry cannot revive it.
  for ep in pending.session.episodes:
   c=ep.meta.get("control")
   if c is not None:
    with c.condition:
     if c.closed or c.finished:raise AgentError("episode closed before reply delivery")
     c._check_recovery_deadline()
  return pending
 def finish_ws_reply(self,session_id,pending,*,sent):
  super().finish_ws_reply(session_id,pending,sent=sent)
  for ep in pending.session.episodes:
   c=ep.meta.get("control")
   if c is not None:
    if sent:
     result=msgpack.unpackb(pending.data,raw=False)["result"]
     result.pop("episode_done",None)
     c.delivery_succeeded(result)
    else:
     with c.condition:
      c.confirmed=None;c.inflight_plan=None;c.close()
 def _validate(self,obs):
  self.contract.validate_observation(obs); return Snapshot.capture(obs,self.contract)
 def handle(self,sid,payload):
  if payload:self._validate(decode_request(payload))
  return super().handle(sid,payload)
 def _request_key(self,sid,obs):
  s=self._validate(obs); return (self.contract.identity,self.contract.runtime,obs.task_name,obs.episode_idx,obs.episode_done,s.token,s.instruction)
 def _episode_for(self,sess,obs):
  if sess.episodes:
   old=sess.episodes[-1]
   if old.episode_idx!=obs.episode_idx or old.terminal_seen:
    if (a:=old.meta.get("actor")) is not None:a.close()
    old.meta.clear()
  return super()._episode_for(sess,obs)
 def on_episode_start(self,ep,obs):
  s=self._validate(obs); directory=self.output_root/uuid.uuid4().hex; directory.mkdir(parents=True,exist_ok=False)
  def log(row):
   with (directory/"events.jsonl").open("a") as f:f.write(json.dumps(row,allow_nan=False)+"\n")
  native=None
  if self.contract.runtime=="mujoco":native=self.contract.native_bounds(obs.raw.get("action_contract"))
  control=EpisodeControl(s,self.contract,log,native,self.hand_settings); actor=None if obs.episode_done else self.actor_factory(directory/"runtime",control)
  ep.meta.update(control=control,actor=actor,directory=directory,log=log,started=False)
  log({"event":"episode_start","model":self.model,**self.contract.provenance(),"runtime_termination":"runtime-specific; task success unknown"})
 def decide(self,ep,obs,emb):
  if ep.meta.get("stale"):ep.meta["actor"].close();raise RuntimeError("timed-out actor closed")
  s=self._validate(obs); c,a=ep.meta["control"],ep.meta["actor"]
  if not ep.meta["started"]:ep.meta["started"]=True;a.start_episode()
  else:c.update(s)
  return c.take_chunk(timeout=max(1.,self.max_wait_s-10))
 def on_result(self,ep,obs,result,horizon):
  ep.meta["control"].sent(result)
 def _infer(self,sess,obs):
  # Override BaseAgent's fallback path: an unsupported contract or model failure
  # must never become an apparently successful hold-only policy.
  self._validate(obs)
  ep=self._episode_for(sess,obs)
  c=ep.meta["control"]
  if self.contract.runtime=="mujoco" and not np.array_equal(c.native_bounds,self.contract.native_bounds(obs.raw.get("action_contract"))):
   ep.meta["actor"].close()
   raise ValueError("native action bounds changed inside an episode")
  if obs.episode_done:
   ep.terminal_seen=True
   return encode_result(self.terminal_result(ep,obs,None))
  future=self._executor.submit(self.decide,ep,obs,None)
  try:
   result=future.result(timeout=min(self.max_wait_s,max(.01,1500-ep.elapsed_s)))
   if result.get("episode_done") is True:
    if self.contract.runtime=="isaac":raise ValueError("Isaac active request requires action channels")
    expected=c.terminal()
    if result!=expected:raise ValueError("unsupported terminal envelope")
    ep.terminal_seen=True;ep.meta["actor"].close()
    ep.meta["log"]({"event":"planning_exhausted","task_success":"unknown"})
    ep.meta.clear()
    return encode_result(result)
   # An Isaac completion is an action-bearing episode_done response. Run it
   # through the same validator/send bookkeeping as every other action chunk;
   # the native evaluator then owns final scoring and episode acknowledgement.
   horizon=c.validate(result)
   final_action=c.sent(result)
   ep.dispatches+=1;ep.steps+=horizon
   self.totals["dispatches"]+=1;self.totals["steps"]+=horizon
   return encode_result({**result,"episode_done":True} if final_action else result)
  except Exception as exc:
   ep.meta["log"]({"event":"transport_termination","status":"aborted","reason":"transport_timeout" if isinstance(exc,TimeoutError) else "transport_failure","task_success":"unknown"})
   ep.meta["stale"]=True
   if (actor:=ep.meta.get("actor")) is not None:actor.close()
   raise
 def terminal_result(self,ep,obs,emb):
  c=ep.meta["control"]; s=self._validate(obs)
  with c.condition:
   # Native terminal is authoritative even after timeout/cancellation closes
   # the ordinary feedback path. Do not promote outstanding action history.
   if s.after(c.snapshot):c.snapshot=s
   c.confirmed=None;c.inflight_plan=None
   c.termination={"status":"native_terminal","reason":"protocol_episode_done","task_success":"unknown"}
   c.log({"event":"terminal","source":"protocol_episode_done","task_success":"unknown"})
   try:
    # libuipc still parses action channels on terminal notifications. Use one
    # checked measured-state hold only as acknowledgement, never a policy loop.
    result=c.plan({"op":"wait","horizon":1}) if self.contract.runtime=="libuipc" else c.terminal()
   finally:c.close()
  if (actor:=ep.meta.get("actor")) is not None:actor.close()
  ep.meta.clear()
  return result
 def on_drain(self):
  super().on_drain()
  for sess in list(self._sessions.values())+list(self._orphans.values()):
   timer=sess.meta.pop("reconnect_timer",None)
   if timer is not None:timer.cancel()
   for ep in sess.episodes:
    if (a:=ep.meta.get("actor")) is not None:a.close()

def make_agent(*,robot_config,runtime,**kwargs):
 """Build an isolated per-episode adapter; robot_config identity is mandatory."""
 return Season2Agent(robot_config=robot_config,runtime=runtime,**kwargs)
