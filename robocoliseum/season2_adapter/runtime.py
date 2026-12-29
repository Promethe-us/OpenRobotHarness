"""Retained Freehand provider loop, with only JSON robot capabilities exposed."""
import json
import math
import threading
import time
from season1_adapter.context import ContextBudgetExceeded
from season1_adapter.runtime import FreehandActor as BaseActor
from season1_adapter.control import EpisodeClosed
from agents.freehand_season1.freehand_runtime.agent import Cancelled
from .control import FIELDS, MotionRejected, RecoveryRejected

# Exact internal validator messages only: never echo arbitrary exception payloads.
COMMAND_REJECTIONS = {
    "requested motion exceeds bounded horizon", "waist motion exceeds bounded horizon",
    "chassis target exceeds conservative chunk bound", "target violates official joint limits",
    "measured hand outside official bounds", "observed seed outside URDF limits",
    "measured state outside official joint limits", "measured state outside native joint limits",
    "full-pose IK did not converge; no command dispatched",
    "rotation must be a proper 3x3 rotation matrix",
    "arm per-row displacement bound exceeded", "hand per-row displacement bound exceeded",
    "gripper wire target would saturate", "only one command may be in flight",
    "EEF unavailable: joint-only robot or native USD equivalence unverified",
    "Cartesian hand model unavailable for side/runtime",
    "movable waist unavailable; native welds cannot move", "chassis requires Isaac WBC",
    "side is not movable for this configuration", "arm is not movable",
    "Wuji requires 20 absolute hand joint values", "hand requires Wuji", "coordinated dexmanip requires Wuji 7+7+20+20",
    "camera unavailable", "pixel outside image",
    "unknown: depth or calibration unavailable",
    "unknown: RGB/depth/calibration snapshot IDs do not match",
    "unknown: image and calibration sizes disagree",
    "unknown: unsupported calibration convention",
    "unknown: nonzero distortion requires rectification",
    "unknown: invalid depth or intrinsics", "unknown: invalid optical transform",
}

class FreehandActor(BaseActor):
    def __init__(self,root,control,connection=None):
        super().__init__(root,control,connection)
        self.control.deadline=self.episode_deadline_monotonic
        self.contract_errors = 0
        self.prompt = """Use only the bash JSON robot interface, never shell or Python.
command is a JSON object. Readonly observe/fk/locate use their ordinary op objects.
Actions use ordinary op objects, including coordinated, hand, and grip, subject
to configured joint limits and motion bounds. An optional code + hand_targets
envelope is also accepted. code is a restricted JSON
robot command object. For hand motion code is {"op":"hand_targets","side":"left"}
(optional duration/preview); hand_targets is {"side":"left","frame":"hand_base",
"targets":{"thumb":[x,y,z],"index":[x,y,z],"middle":[x,y,z],"ring":[x,y,z],"pinky":[x,y,z]}}.
All five points are finite numeric metres at official pad-link origins.
Inside the optional envelope, for arm/waist/chassis/wait actions hand_targets must be exactly
{"mode":"hold","source":"measured"}; measured hand joints are preserved.
Five-point hand_targets is available alongside the original joint interfaces.
Only one tool call per response. No prose can finish an episode. Explicit finish:
{"finish":{"status":"completed","reason":"...","task_success":true}}.
On Isaac, use task_success=true only if permitted observations support that the
objective was met. Missing, false, or "unknown" task_success requests reassessment,
as does blocked. An affirmative report requests one checked final measured hold;
the evaluator owns episode termination and physical success.
Three consecutive malformed responses abort with a contract failure, never completion.
Valid commands rejected by motion, measured-state or availability checks return
command_rejected and do not consume that counter. Use the specific diagnostic to
recover within the same remaining episode deadline. Blocked reports continue planning.
No provider-turn or action-chunk count is a native step cap; the evaluator owns that cap.
Never invent calibration or clamp invalid measured state. Arm/waist motion is
bounded to .025 radians per row, hand motion to .04 wire units per row; use
smaller intermediate targets within official limits and horizon at most 32.
Observe for measured state and model-derived hand points. FK/move require explicit
base_link frame and configured endpoint link; move also requires xyz and rotation.
No privileged truth, shell, files, network, collision or grasp guarantees exist.
Commands: joints(side,values,horizon); hand(side,values,horizon); grip(side,opening,horizon);
coordinated(left_arm,right_arm,left_hand,right_hand,horizon);
hand_targets(side,targets,frame,duration,preview); move(side,frame,link,xyz,rotation,horizon);
waist(values,horizon); chassis(values,horizon); wait(horizon); observe;
fk(side,frame,link); locate(camera,uv). horizon is an integer 1..32, default 16.
Arm/waist values are absolute radians. chassis is an Isaac WBC relative chunk
anchor target [dx metres,dy metres,dyaw radians]. Hand duration is positive finite
seconds; preview is boolean. Commands wait for later measured feedback.
Hand targets use bounded regularized IK and joint interpolation, not straight
Cartesian paths. Native Cartesian hand equivalence is unverified.
Configuration: """ + json.dumps({**control.config.provenance(),
            "kinematics":{side:m.metadata() for side,m in control.models.items()},
            "arm_names":control.config.arm_names,"hand_names":control.config.grip_names,
            "arm_bounds":control.config.arm_bounds.tolist(),
            "hand_physical_bounds":control.config.grip_bounds.tolist()})
    @property
    def tools(self):
        return [{"type":"function","name":"bash","description":"JSON-only robot capability interface; no shell execution. See system prompt.","parameters":{"type":"object","properties":{"command":{"type":"string"},"description":{"type":"string"}},"required":["command","description"],"additionalProperties":False}}]
    def initial_observation(self):
        return self.control.observe()

    @staticmethod
    def decode(text):
        def pairs(items):
            out = {}
            for key, value in items:
                if key in out: raise ValueError("duplicate JSON field")
                out[key] = value
            return out
        def finite(value):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("nonfinite number")
            if isinstance(value, dict):
                for child in value.values(): finite(child)
            elif isinstance(value, list):
                for child in value: finite(child)
        obj = json.loads(text, object_pairs_hook=pairs)
        finite(obj)
        if not isinstance(obj, dict): raise ValueError("JSON object required")
        return obj

    def validate_envelope(self, args):
        if not isinstance(args, dict) or set(args) != {"command", "description"} or not all(isinstance(v,str) for v in args.values()):
            raise ValueError("command and description strings required")
        envelope = self.decode(args["command"])
        if set(envelope) == {"finish"}:
            end = envelope["finish"]
            if (not isinstance(end,dict) or not {"status","reason"}<=set(end) or set(end)-{"status","reason","task_success"}
                    or end["status"] not in ("completed","blocked") or not isinstance(end["reason"],str) or not end["reason"].strip()):
                raise ValueError("finish requires completed/blocked and a reason")
            success=end.get("task_success","unknown")
            if type(success) is not bool and success!="unknown":
                raise ValueError("task_success must be boolean or unknown")
            return "finish", end
        if "op" in envelope:
            cmd=envelope
            op=cmd.get("op")
            if op not in FIELDS or set(cmd)-FIELDS[op]: raise ValueError("command outside capability allowlist")
            if op=="hand_targets":
                self.control.command({**cmd,"preview":True})
            elif op not in ("observe","fk","locate"):
                self.control.plan(cmd)
        else:
            if set(envelope)!={"code","hand_targets"}: raise ValueError("action requires code and hand_targets")
            cmd=envelope["code"]
            if not isinstance(cmd,dict): raise ValueError("code must be a restricted JSON command object")
            hand=envelope["hand_targets"]
            if cmd.get("op")=="hand_targets":
                if set(cmd)-{"op","side","duration","preview"}: raise ValueError("conflicting hand command fields")
                if not isinstance(hand,dict) or set(hand)!={"side","frame","targets"} or hand["side"] not in ("left","right") or hand["side"]!=cmd.get("side") or hand["frame"]!="hand_base":
                    raise ValueError("selected side and explicit hand_base required")
                targets=hand["targets"]
                if not isinstance(targets,dict) or set(targets)!={"thumb","index","middle","ring","pinky"}: raise ValueError("five named hand points required")
                for xyz in targets.values():
                    if not isinstance(xyz,list) or len(xyz)!=3 or any(type(v) not in (int,float) or not math.isfinite(v) for v in xyz): raise ValueError("each hand point requires three finite numbers")
                cmd={**cmd,**hand}
                # Preview uses the same solver and validation without dispatch.
                self.control.command({**cmd,"preview":True})
            else:
                if cmd.get("op") not in ("move","joints","waist","chassis","wait"): raise ValueError("conflicting or unsupported action operation")
                if hand!={"mode":"hold","source":"measured"}: raise ValueError("explicit measured hold required")
                self.control.plan(cmd)
        op=cmd.get("op")
        if op not in FIELDS or set(cmd)-FIELDS[op]: raise ValueError("command outside capability allowlist")
        if op=="fk": self.control.fk(cmd)
        if op=="locate":
            uv=cmd.get("uv")
            if not isinstance(uv,list) or len(uv)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in uv): raise ValueError("finite uv pair required")
            self.control.snapshot.camera(cmd.get("camera","head")).locate(uv)
        return "command",cmd

    @staticmethod
    def rejection_reason(exc):
        # Fixed allowlist prevents exception text from echoing arbitrary input.
        known = {
            "Wuji requires 20 absolute hand joint values",
            "requested motion exceeds bounded horizon",
            "measured hand outside official bounds",
            "target violates official joint limits",
            "full-pose IK did not converge; no command dispatched",
            "rotation must be a proper 3x3 rotation matrix",
            "one structured bash call required; prose cannot finish",
            "command outside capability allowlist",
            "command and description strings required",
            "conflicting or unsupported action operation",
            "action requires code and hand_targets",
            "unknown: depth or calibration unavailable",
            "pixel outside image",
        }
        if str(exc) in known | COMMAND_REJECTIONS: return str(exc)
        if isinstance(exc, json.JSONDecodeError): return "malformed JSON"
        if isinstance(exc, KeyError): return "required command field missing"
        return "command validation failed; check fields, dimensions, frame and limits"

    def cancel(self):
        # Provider cancellation alone cannot wake the robot feedback condition.
        super().cancel()
        close = getattr(self.control, "close", None)
        if close is not None: close()

    def command_rejection(self, exc):
        result = {"error":"command_rejected", "dispatched":False,
                  "reason":self.rejection_reason(exc),
                  "correction":"Use measured state and available capabilities to correct the command, and reassess safely; episode deadline is unchanged."}
        if isinstance(exc, MotionRejected): result["motion_bounds"] = exc.details
        return json.dumps(result, allow_nan=False)

    def reassess_feedback(self, reason):
        self.queue_snapshot("Current permitted measured views for reassessment")
        return json.dumps({"status":"continue_planning", "dispatched":False, "reason":reason,
            "task_success":"unknown", "observation":self.control.observe(),
            "report":getattr(self.control,"last_report",None),
            "correction":"Reassess using available measured observations and capabilities. Failed grasp or unconfirmed movement is not completion. Choose safe observation or replanning; never force unsafe motion. Do not repeat a finish or issue a hold just to advance time. The evaluator owns the native step budget. The absolute episode deadline is unchanged."}, allow_nan=False)

    def finish_response(self, cmd):
        if cmd["status"]=="blocked":
            return "retry",self.reassess_feedback("actor_reported_blocked")
        if self.control.config.runtime=="isaac":
            if cmd.get("task_success") is not True:
                return "retry",self.reassess_feedback("actor_completion_unconfirmed")
            try:
                self.control.plan({"op":"wait","horizon":1})
            except ValueError:
                return "retry",self.reassess_feedback("no_valid_completion_hold")
        return "replied",json.dumps({"finish":cmd,"task_success":"unknown"})

    def response_contract(self,calls,reply):
        try:
            if len(calls)!=1 or calls[0].get("name")!="bash" or calls[0].get("invalid"):
                raise ValueError("one structured bash call required; prose cannot finish")
            kind,cmd=self.validate_envelope(self.decode(calls[0].get("arguments") or "{}"))
        except MotionRejected as exc:
            self.contract_errors=0
            return "retry", self.command_rejection(exc)
        except (ValueError,KeyError,TypeError,OverflowError) as exc:
            if str(exc) in {"measured state outside official joint limits", "measured state outside native joint limits", "measured hand outside official bounds", "observed seed outside URDF limits"}:
                try:
                    result=self.control.recover(self.episode_deadline_monotonic)
                except EpisodeClosed:raise Cancelled()
                except RecoveryRejected as recovery:
                    return "aborted_invalid_state", json.dumps({"status":"aborted","reason":"invalid_measured_state","recovery_reason":str(recovery),"validator":str(exc),"joint_violations":self.control.measured_limit_violations(),"task_success":"unknown","dispatched":bool(self.control.recovery_used)})
                self.queue_snapshot("New measured feedback after bounded recovery")
                return "retry",json.dumps({"status":"continue_planning","recovery":result,"task_success":"unknown"})
            if str(exc) in COMMAND_REJECTIONS:
                self.contract_errors=0
                return "retry", self.command_rejection(exc)
            self.contract_errors+=1
            # Expose only the sanitized validator class/message; never model
            # text, private trace data, credentials, or input payloads.
            reason=self.rejection_reason(exc)
            message=json.dumps({"error":"output_contract_error","dispatched":False,"consecutive_errors":self.contract_errors,"reason":reason,"correction":"Supply one valid JSON robot op command (or optional code plus hand_targets envelope), or explicit finish with reason."})
            self.control.log({"event":"output_contract_error","consecutive_errors":self.contract_errors,"reason":reason})
            return ("output_contract_error" if self.contract_errors>=3 else "retry"),message
        self.contract_errors=0
        if kind=="finish":return self.finish_response(cmd)
        return "accept",""

    def tool_bash(self,args,n):
        try:
            kind,cmd=self.validate_envelope(args)
            if kind=="finish":return self.finish_response(cmd)[1]
            if cmd["op"]=="observe":result=self.control.observe()
            elif cmd["op"]=="fk":result=self.control.fk(cmd)
            elif cmd["op"]=="locate":result=self.control.snapshot.camera(cmd.get("camera","head")).locate(cmd["uv"])
            else:result=self.control.command(cmd)
            self.queue_snapshot("Current permitted protocol RGB images")
            return json.dumps(result,allow_nan=False)
        except EpisodeClosed:raise Cancelled()
        except MotionRejected as exc:
            return self.command_rejection(exc)
        except (ValueError,KeyError,TypeError,OverflowError) as exc:
            if str(exc) in COMMAND_REJECTIONS:
                return self.command_rejection(exc)
            reason=self.rejection_reason(exc)
            return json.dumps({"error":"output_contract_error","dispatched":False,"reason":reason})

    def end_planning(self, status, reason):
        # First terminal cause wins: cancellation during cleanup must not erase it.
        with self.control.condition:
            if self.control.termination is not None:
                return
            if status=="completed" and self.control.config.runtime=="isaac":
                try:
                    self.control.request_completion()
                    return
                except EpisodeClosed:
                    if self.control.termination is not None:return
                    status,reason="aborted","cancelled"
                except ValueError:
                    status,reason="aborted","no_valid_completion_hold"
            self.control.termination={"status":status,"reason":reason,"task_success":"unknown"}
            self.control.log({"event":"actor_termination",**self.control.termination})
            self.control.finish(None if status=="completed" else reason)

    def start_episode(self):
        self._last_camera_batch=None
        self.take_pending()
        self.wall_timer=threading.Timer(max(.01,self.episode_deadline_monotonic-time.monotonic()),self.expire)
        self.wall_timer.daemon=True
        self.wall_timer.start()
        def work():
            try:
                self.items=[self.provider.user([{"type":"input_text","text":json.dumps(self.initial_observation(),allow_nan=False)},*self.fresh_images()])]
                self.save_transcript()
                while True:
                    status,summary=self.run_turn(interactive=True)
                    # Provider turns are bookkeeping, not native executed steps.
                    if status=="stopped_max_turns":
                        self._check_cancel()
                        continue
                    break
                self.save_meta()
                self.control.log({"event":"actor_finished","status":status,"summary":summary})
                self.end_planning("completed" if status=="replied" else "aborted",
                                  "explicit_completed" if status=="replied" else status)
            except ContextBudgetExceeded:
                self.end_planning("aborted","context_budget_exceeded")
            except Cancelled:
                self.end_planning("aborted","cancelled")
            except TimeoutError:
                self.end_planning("aborted","provider_timeout")
            except Exception as exc:
                self.control.log({"event":"actor_error","type":type(exc).__name__})
                self.end_planning("aborted","runtime_failure")
        self.thread=threading.Thread(target=work,daemon=True,name="freehand-season2")
        self.thread.start()

    def expire(self):
        self.end_planning("aborted","episode_wall_timeout")
        self.cancel()
