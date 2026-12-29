"""G2-only Season I entrypoint for scripts/rc run --serve.

Retains rc/BaseAgent's reconnect/terminal lifecycle. Each EpisodeCtx owns a fresh
AutoFrame runtime and controller; only the robot models are shared read-only.
"""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import uuid
from rc.agent_base import BaseAgent
from rc.corobot import decode_request, encode_result, hold_result, validate_result
from .control import EpisodeControl
from .kinematics import G2Kinematics, DEFAULT_URDF
from .observation import Snapshot
from .runtime import FreehandActor

LOCAL_RUN = Path(__file__).resolve().parents[2]/"local_run"


import concurrent.futures

class PlanningEnded(Exception):
    def __init__(self, result):
        self.result = result


class Season1Agent(BaseAgent):
    name = "freehand-season1"
    model = "gpt-6.2-astra"

    def __init__(self, *, output_root=None, actor_factory=None, **kwargs):
        super().__init__(**kwargs)
        self.output_root = Path(output_root or LOCAL_RUN/"episodes").resolve()
        if not self.output_root.is_relative_to(LOCAL_RUN.resolve()):
            raise ValueError("all persistent outputs must be inside workspace local_run")
        self.models = {s:G2Kinematics(DEFAULT_URDF, s) for s in ("left","right")}
        self.actor_factory = actor_factory or FreehandActor

    def _validate(self, obs):
        if (obs.robot_type, obs.ee_type) != ("g2a_sim", "zhiyuan_gripper_omnipicker"):
            raise ValueError("Season I adapter requires g2a_sim / zhiyuan_gripper_omnipicker")
        return Snapshot.capture(obs)

    def handle(self, session_id, payload):
        # Reject malformed/other-embodiment payloads before BaseAgent's fallback
        # can silently turn an unsupported robot into a hold policy.
        if payload:
            self._validate(decode_request(payload))
        return super().handle(session_id, payload)

    def _request_key(self, session_id, obs):
        # Includes all permitted image/state content and states timestamp. The
        # inherited head-only fingerprint could coalesce different depth frames.
        snap = self._validate(obs)
        return (obs.task_name, obs.episode_idx, obs.episode_done, snap.token, snap.instruction)

    def _episode_for(self, sess, obs):
        if sess.episodes:
            old = sess.episodes[-1]
            if old.episode_idx != obs.episode_idx or old.terminal_seen:
                actor = old.meta.get("actor")
                if actor is not None:
                    actor.close()
                old.meta.clear()
        return super()._episode_for(sess, obs)

    def on_episode_start(self, ep, obs):
        snap = self._validate(obs)
        directory = self.output_root/uuid.uuid4().hex
        directory.mkdir(parents=True, exist_ok=False)
        def log(row):
            with (directory/"events.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, allow_nan=False)+"\n")
        control = EpisodeControl(snap, self.models, log)
        # Runtime lives in a child so its sibling trace also stays inside local_run.
        actor = self.actor_factory(directory/"runtime", control)
        ep.meta.update(control=control, actor=actor, directory=directory, log=log, started=False)
        log({"event":"episode_start", "model":self.model,
             "robot_urdf_sha256":self.models["left"].source_sha256,
             "protocol_input_boundary":"RGB/depth/calibration/joints/instruction/robot_model"})

    def decide(self, ep, obs, emb):
        control, actor = ep.meta["control"], ep.meta["actor"]
        if ep.meta.get("stale"):
            actor.close()
            raise RuntimeError("timed-out episode actor is closed")
        snap = self._validate(obs)
        if not ep.meta["started"]:
            ep.meta["started"] = True
            actor.start_episode()
        else:
            control.update(snap)
        return control.take_chunk(timeout=max(1., self.max_wait_s-10))

    def _decide_with_deadline(self, ep, obs, emb):
        future = self._executor.submit(self.decide, ep, obs, emb)
        try:
            result = future.result(timeout=min(self.max_wait_s, max(.01, 1500-ep.elapsed_s)))
        except Exception:
            ep.meta["actor"].close()
            raise
        if result.get("episode_done") is True:
            expected = {"protocol_version":1, "action_issued":False, "episode_terminal":True,
                        "status":"planning_exhausted", "termination_reason":"no_valid_hold"}
            metadata = result.get("agent2act", {})
            if set(result) != {"episode_done", "agent2act"} or any(metadata.get(k) != v for k,v in expected.items()) or not isinstance(metadata.get("error"), str) or not metadata["error"].strip():
                raise ValueError("invalid no-action terminal envelope")
            raise PlanningEnded(result)
        validate_result(result, emb.arm_dof, emb.effector_dim)
        return result, False

    def _infer(self, sess, obs):
        try:
            return super()._infer(sess, obs)
        except PlanningEnded as ended:
            ep = sess.episodes[-1]
            ep.dispatches -= 1
            self.totals["dispatches"] -= 1
            ep.meta["log"]({"event":"planning_exhausted", "task_success":"unknown"})
            ep.meta["actor"].close()
            return encode_result(ended.result)

    def on_result(self, ep, obs, result, horizon):
        if ep.meta.get("stale"):
            ep.meta["actor"].close()
            return
        validate_result(result, 7, 1)
        ep.meta["control"].sent(result)

    def terminal_result(self, ep, obs, emb):
        control = ep.meta["control"]
        snap = self._validate(obs)
        # Publish the final post-dispatch evidence before releasing blocked tools.
        with control.condition:
            if snap.after(control.snapshot):
                report = control.feedback.observe(snap)
                control.snapshot = snap
                control.log({"event":"physical_report", **asdict(report)})
            control.log({"event":"terminal", "source":"protocol_episode_done"})
            control.close()
        ep.meta["actor"].close()
        # Drop all behavior-affecting episode objects, not just transcript text.
        ep.meta.clear()
        return hold_result(obs, 1)

    def on_drain(self):
        super().on_drain()
        for session in list(self._sessions.values()):
            for ep in session.episodes:
                actor = ep.meta.get("actor")
                if actor is not None:
                    actor.close()


def make_agent(**kwargs):
    return Season1Agent(**kwargs)
