"""One-episode command queue; predictions never masquerade as measured feedback."""
from dataclasses import dataclass
import copy
import threading
import time
import numpy as np
from rc.corobot import validate_result
from .kinematics import ModelKinematics, measured_bound_diagnostics, MEASURED_BOUND_TOLERANCE
from .hand import HandModel, HandSettings, hand_observation, hand_targets
from season1_adapter.control import EpisodeClosed
from season1_adapter.kinematics import vector

FIELDS = {
    "hand_targets":{"op","side","targets","frame","duration","preview"},
    "fk":{"op","side","frame","link"},
    "move":{"op","side","frame","link","xyz","rotation","horizon"},
    "observe":{"op"}, "locate":{"op","camera","uv"},
    "joints":{"op","side","values","horizon"},
    "coordinated":{"op","left_arm","right_arm","left_hand","right_hand","horizon"},
    "hand":{"op","side","values","horizon"},
    "grip":{"op","side","opening","horizon"},
    "waist":{"op","values","horizon"},
    "chassis":{"op","values","horizon"}, "wait":{"op","horizon"}}

class MotionRejected(ValueError):
    """Bounded numeric diagnostics from the controller, never arbitrary input text."""
    def __init__(self, reason, details):
        super().__init__(reason)
        self.details = details

class RecoveryRejected(ValueError):
    """Typed bounded recovery refusal; never an implicit completion."""

class EpisodeControl:
    def __init__(self,snapshot,config,log=lambda row:None,native_bounds=None,hand_settings=None):
        self.snapshot,self.config,self.log=snapshot,config,log
        self.native_bounds=native_bounds
        self.hand_settings=hand_settings or HandSettings()
        self.hand_models={side:HandModel(config,side) for side in ("left","right")} if config.identity=="G2_crsB_wuji" and config.runtime=="isaac" else {}
        self.models={side:ModelKinematics(config,side) for side in ("left","right")} if config.runtime=="isaac" and config.identity not in ("arx","agilex") else {}
        self.condition=threading.Condition()
        self.pending=None; self.queued=None; self.dispatched=None; self.last_sent=None
        self.confirmed=None; self.inflight_plan=None; self.delivery_sent=False; self.recovery_used=False
        self.snapshot_committed_at=time.monotonic()
        self.recovery_deadline=None; self.deadline=float("inf")
        self.closed=False; self.finished=False; self.error=None; self.last_report=None; self.termination=None
    def _transition(self, phase, started=None):
        # Fixed-size metadata only; diagnostics must not change controller behavior.
        try:
            row={"event":"control_transition","phase":phase,"unix_s":time.time(),
                 "monotonic_s":time.monotonic(),"queued":self.queued is not None,
                 "pending":self.pending is not None,"dispatched":self.dispatched is not None,
                 "closed":self.closed,"finished":self.finished}
            if started is not None:row["elapsed_s"]=time.monotonic()-started
            self.log(row)
        except Exception:
            pass
    def update(self,s):
        with self.condition:
            if self.closed or self.finished:raise EpisodeClosed("episode ended")
            if self.awaiting_native_terminal:
                raise RuntimeError("Season2 completion sent; expected native episode_done")
            if not s.after(self.snapshot): raise ValueError("stale observation: monotonic protocol timestamp required")
            if self.pending is not None:
                before,target,waist_target,chassis=self.pending
                actual=np.r_[s.joints,s.grippers]; old=np.r_[before.joints,before.grippers]
                requested=float(np.max(np.abs(target-old)))
                error=float(np.max(np.abs(actual-target))); delta=float(np.max(np.abs(actual-old)))
                if waist_target is not None:
                    if not s.waist: error=float("inf")
                    else:
                        error=max(error,float(np.max(np.abs(np.array(s.waist)-waist_target))))
                        requested=max(requested,float(np.max(np.abs(waist_target-np.array(before.waist)))))
                        delta=max(delta,float(np.max(np.abs(np.array(s.waist)-np.array(before.waist)))))
                status="unknown" if chassis else ("neutral" if requested<=1e-9 else "tracked" if error<=.025 else "moved_unconfirmed" if delta>1e-6 else "no_observed_motion")
                self.last_report={"status":status,"evidence":"later committed protocol joint feedback","target_error_max":error if np.isfinite(error) else None,"joint_delta_max":delta,"task_success":"unknown","contact":"unknown","hold":"unknown","slip":"unknown","grasp":"unknown","chassis":"unknown" if chassis else "not_commanded"}
                self.log({"event":"physical_report",**self.last_report})
                self.confirmed=(copy.deepcopy(self.inflight_plan),s) if self.inflight_plan is not None and self.delivery_sent else None
                self.inflight_plan=None
                self.pending=None; self.dispatched=None
            else:self.confirmed=None
            self.snapshot=s; self.snapshot_committed_at=time.monotonic(); self.condition.notify_all()
            self._transition("feedback_committed")
    def close(self):
        with self.condition:
            self.closed=True; self.queued=None; self.pending=None; self.dispatched=None; self.condition.notify_all()
            self._transition("closed")
    def finish(self,error=None):
        with self.condition:
            self.finished=True; self.error=error; self.queued=None; self.pending=None; self.dispatched=None; self.condition.notify_all()
            self._transition("finished")
    def model(self,args):
        model=self.models.get(args.get("side"))
        if model is None:raise ValueError("EEF unavailable: joint-only robot or native USD equivalence unverified")
        if args.get("frame")!=model.frame or args.get("link")!=model.tip:
            raise ValueError("explicit frame=base_link and configured endpoint link required")
        return model
    def fk(self,args):
        if set(args)-FIELDS["fk"]:raise ValueError("arguments outside capability allowlist")
        m=self.model(args);k=0 if m.side=="left" else self.config.arm_dof
        T,_=m.fk(self.snapshot.joints[k:k+self.config.arm_dof],self.snapshot.waist,self.snapshot.grippers)
        return {**m.metadata(),"pose":T.tolist()}
    def measured_limit_violations(self, include_near_limit=False):
        """Sanitized numeric evidence; never modify measured state or limits."""
        c=self.config; s=self.snapshot
        physical=np.r_[s.joints,s.grippers if c.effector_dim==20 else c.to_physical(s.grippers)]
        names=c.arm_names+c.grip_names
        sources=[("official",physical,np.r_[c.arm_bounds,c.grip_bounds])]
        if self.native_bounds is not None:
            sources.append(("native",np.r_[s.joints,s.grippers],self.native_bounds))
        violations=[]
        for source,values,bounds in sources:
            violations.extend(d for d in measured_bound_diagnostics(values,bounds,names,source)
                              if include_near_limit or d["status"]=="invalid")
        return violations

    def _check_recovery_deadline(self):
        # Check the absolute episode budget under the controller condition at
        # every enqueue/take/send boundary; timer scheduling is not a guard.
        if time.monotonic()>=self.deadline:
            self.termination={"status":"aborted","reason":"episode_wall_timeout","task_success":"unknown"}
            self.finish("episode_wall_timeout")
            raise EpisodeClosed("episode deadline exceeded")
        if self.recovery_deadline is not None and time.monotonic()>=self.recovery_deadline:
            self.queued=None
            raise RecoveryRejected("recovery_timeout")

    def recovery_plan(self):
        """Pure candidate construction; normal planning and IK guards remain intact."""
        if self.closed or self.finished:raise RecoveryRejected("recovery_closed")
        if self.recovery_used:raise RecoveryRejected("recovery_already_used")
        if time.monotonic()>=self.deadline:raise RecoveryRejected("recovery_timeout")
        if any(x is not None for x in (self.pending,self.queued,self.dispatched)):
            raise RecoveryRejected("recovery_outstanding_delivery")
        if self.confirmed is None or self.confirmed[1] is not self.snapshot:
            raise RecoveryRejected("recovery_unconfirmed_delivery")
        previous,s=self.confirmed; c=self.config
        if c.identity!="G2_crsB_wuji" or c.runtime!="isaac" or "wheels" in previous:
            raise RecoveryRejected("recovery_unsupported_channels")
        if s.timestamp is None or not np.isfinite(s.timestamp):raise RecoveryRejected("recovery_missing_timestamp")
        if time.monotonic()-self.snapshot_committed_at>30.:raise RecoveryRejected("recovery_stale_state")
        if len(s.joints)!=2*c.arm_dof or len(s.grippers)!=2*c.effector_dim or len(s.waist)!=len(c.waist_names):
            raise RecoveryRejected("recovery_missing_state")
        if not np.isfinite(np.r_[s.joints,s.grippers,s.waist,s.head]).all():
            raise RecoveryRejected("recovery_nonfinite_state")
        # Auxiliary channels not present in the prior plan cannot be invented.
        if "waist" not in previous and (np.any(np.array(s.waist)<c.waist_bounds[:,0]-1e-8) or np.any(np.array(s.waist)>c.waist_bounds[:,1]+1e-8)):
            raise RecoveryRejected("recovery_invalid_uncommanded_waist")
        if not self.measured_limit_violations():raise RecoveryRejected("recovery_not_required")
        starts={"left_arm":s.joints[:c.arm_dof],"right_arm":s.joints[c.arm_dof:],
                "left_effector":s.grippers[:c.effector_dim],"right_effector":s.grippers[c.effector_dim:]}
        if "waist" in previous:starts["waist"]=s.waist
        for h in range(1,33):
            out={}
            for key,start in starts.items():
                structured=key.endswith("arm") or key=="waist"
                endpoint=np.asarray(previous[key]["values"][-1] if structured else previous[key][-1],float)
                start=np.asarray(start,float)
                vals=start+np.arange(1,h+1)[:,None]/h*(endpoint-start)
                out[key]={"kind":"JOINT_ABS","values":vals.tolist()} if structured else vals.tolist()
            try:
                self.validate(out)
                if "waist" in out and np.any(np.abs(np.diff(np.vstack([s.waist,out["waist"]["values"]]),axis=0))>.025+1e-10):continue
            except (ValueError,TypeError,OverflowError):continue
            return out
        raise RecoveryRejected("recovery_no_bounded_path")

    def recover(self, deadline):
        with self.condition:
            self.deadline=min(self.deadline,deadline)
            out=self.recovery_plan()
            before=self.snapshot
            self.recovery_used=True
            self.recovery_deadline=min(self.deadline,time.monotonic()+30.)
            self.log({"event":"recovery_started","source":"confirmed_dispatch_endpoint",
                      "snapshot":before.token,"horizon":len(out["left_effector"])})
            try:
                result=self.execute_chunk(out)
                self._check_recovery_deadline()
                if not self.snapshot.after(before) or self.confirmed is None or self.confirmed[1] is not self.snapshot:
                    raise RecoveryRejected("recovery_unconfirmed_feedback")
                if not np.isfinite(np.r_[self.snapshot.joints,self.snapshot.grippers,self.snapshot.waist,self.snapshot.head]).all():
                    raise RecoveryRejected("recovery_nonfinite_state")
                if self.measured_limit_violations():raise RecoveryRejected("recovery_persistent_invalid_state")
                waist=np.asarray(self.snapshot.waist)
                if waist.shape!=(len(self.config.waist_names),) or np.any(waist<self.config.waist_bounds[:,0]-1e-8) or np.any(waist>self.config.waist_bounds[:,1]+1e-8):
                    raise RecoveryRejected("recovery_invalid_waist_feedback")
                self.log({"event":"recovery_completed","snapshot":self.snapshot.token,"task_success":"unknown"})
                return result
            except (RecoveryRejected,EpisodeClosed):
                self.finish("recovery_aborted")
                raise
            finally:self.recovery_deadline=None

    def bounded_measured_hold(self):
        """Legal command copy only; raw snapshot/FK/feedback are never overwritten."""
        if self.measured_limit_violations():
            source=self.measured_limit_violations()[0]["bounds_source"]
            raise ValueError("measured state outside "+source+" joint limits")
        c=self.config
        arm=np.clip(self.snapshot.joints,c.arm_bounds[:,0],c.arm_bounds[:,1])
        physical=np.asarray(self.snapshot.grippers) if c.effector_dim==20 else c.to_physical(self.snapshot.grippers)
        grip=np.clip(physical,c.grip_bounds[:,0],c.grip_bounds[:,1])
        if c.effector_dim!=20:grip=c.to_wire(grip)
        if self.native_bounds is not None:
            bounds=self.native_bounds
            official=np.r_[c.arm_bounds,c.grip_bounds]
            if np.any(np.maximum(bounds[:,0],official[:,0])>np.minimum(bounds[:,1],official[:,1])):
                raise ValueError("measured state outside native joint limits")
            wire=np.clip(np.r_[arm,grip],np.maximum(bounds[:,0],official[:,0]),np.minimum(bounds[:,1],official[:,1]))
            arm,grip=wire[:len(arm)],wire[len(arm):]
        return arm,grip

    def plan(self,args):
        if not isinstance(args,dict) or args.get("op") not in FIELDS or set(args)-FIELDS[args["op"]]:
            raise ValueError("command or arguments outside robot capability allowlist")
        c=self.config; s=self.snapshot; op=args["op"]; h=args.get("horizon",16)
        if op not in ("move","joints","hand","grip","coordinated","waist","chassis","wait"): raise ValueError("not an action operation")
        if type(h) is not int or not 1<=h<=32: raise ValueError("horizon must be an integer in 1..32")
        arm=np.array(s.joints); grip=np.array(s.grippers); waist=None; wheels=None
        measured=np.r_[arm, grip if c.effector_dim==20 else c.to_physical(grip)]
        official=np.r_[c.arm_bounds,c.grip_bounds]
        diagnostics=self.measured_limit_violations(include_near_limit=True)
        if diagnostics:self.log({"event":"measured_bounds","diagnostics":diagnostics})
        for source in ("official","native"):
            if any(d["status"]=="invalid" and d["bounds_source"]==source for d in diagnostics):
                raise ValueError("measured state outside "+source+" joint limits")
        arm,grip=self.bounded_measured_hold()
        if op=="coordinated":
            if c.arm_dof != 7 or c.effector_dim != 20: raise ValueError("coordinated dexmanip requires Wuji 7+7+20+20")
            for side,key,n in (("left","left_arm",c.arm_dof),("right","right_arm",c.arm_dof)):
                if side not in c.movable_arms: raise ValueError("arm is not movable")
                arm[(0 if side=="left" else c.arm_dof):(1 if side=="left" else 2)*c.arm_dof]=vector(args[key],n)
            for side,key in (("left","left_hand"),("right","right_hand")):
                k=0 if side=="left" else c.effector_dim
                grip[k:k+c.effector_dim]=vector(args[key],c.effector_dim)
        elif op in ("move","joints","hand","grip"):
            side=args.get("side")
            if side not in c.movable_arms: raise ValueError("side is not movable for this configuration")
            k=0 if side=="left" else 1
            if op=="move":
                rotation_matrix=np.asarray(args["rotation"],dtype=float)
                if rotation_matrix.shape!=(3,3) or not np.isfinite(rotation_matrix).all():
                    raise ValueError("rotation requires three rows of three finite numbers")
                m=self.model(args);start=k*c.arm_dof
                q,ok=m.solve(args["xyz"],args["rotation"],s.joints[start:start+c.arm_dof],s.waist,s.grippers)
                if not ok:raise ValueError("full-pose IK did not converge; no command dispatched")
                arm[start:start+c.arm_dof]=q
            elif op=="joints": arm[k*c.arm_dof:(k+1)*c.arm_dof]=vector(args["values"],c.arm_dof)
            elif op=="hand":
                if c.effector_dim!=20: raise ValueError("hand requires Wuji")
                grip[k*20:(k+1)*20]=vector(args["values"],20)
            else:
                opening=float(args["opening"])
                if not np.isfinite(opening) or not 0<=opening<=1: raise ValueError("opening must be finite in 0..1")
                grip[k]=c.wire_from_unit(opening)
        elif op=="waist":
            if c.runtime!="isaac" or not s.waist: raise ValueError("movable waist unavailable; native welds cannot move")
            waist=vector(args["values"],len(c.waist_names))
            waist_delta=float(np.max(np.abs(waist-np.array(s.waist))))
            if waist_delta>.025*h:
                raise MotionRejected("waist motion exceeds bounded horizon", {
                    "horizon":h, "max_horizon":32,
                    "waist_max_delta":waist_delta, "waist_allowed_delta":.025*h})
        elif op=="chassis":
            if not c.supports_wheels: raise ValueError("chassis requires Isaac WBC")
            wheels=vector(args["values"],3)
            if np.any(np.abs(wheels)>[.1,.1,.2]): raise ValueError("chassis target exceeds conservative chunk bound")
        # Check requested endpoint before generating any bounded interpolation.
        self.validate({"left_arm":{"kind":"JOINT_ABS","values":[arm[:c.arm_dof].tolist()]},"right_arm":{"kind":"JOINT_ABS","values":[arm[c.arm_dof:].tolist()]},"left_effector":[grip[:c.effector_dim].tolist()],"right_effector":[grip[c.effector_dim:].tolist()]}, check_displacement=False)
        d=arm-np.array(s.joints); gd=grip-np.array(s.grippers)
        if np.max(np.abs(d))>.025*h+1e-10 or np.max(np.abs(gd))>.04*h+1e-10:
            raise MotionRejected("requested motion exceeds bounded horizon", {
                "horizon":h, "max_horizon":32,
                "arm_max_delta":float(np.max(np.abs(d))), "arm_allowed_delta":.025*h,
                "hand_max_delta":float(np.max(np.abs(gd))), "hand_allowed_delta":.04*h,
                "correction":"Choose smaller intermediate absolute targets from measured state within official limits; never exceed horizon 32."})
        fractions=np.arange(1,h+1)[:,None]/h
        rows=np.array(s.joints)+fractions*d; gr=np.array(s.grippers)+fractions*gd
        # Interpolate from a separate legal hold command, not a fabricated observation.
        start_arm,start_grip=self.bounded_measured_hold()
        rows=start_arm+fractions*(arm-start_arm);gr=start_grip+fractions*(grip-start_grip)
        rows[-1]=arm;gr[-1]=grip
        out={"left_arm":{"kind":"JOINT_ABS","values":rows[:,:c.arm_dof].tolist()},"right_arm":{"kind":"JOINT_ABS","values":rows[:,c.arm_dof:].tolist()},"left_effector":gr[:,:c.effector_dim].tolist(),"right_effector":gr[:,c.effector_dim:].tolist()}
        if waist is not None:out["waist"]={"kind":"JOINT_ABS","values":(np.array(s.waist)+fractions*(waist-np.array(s.waist))).tolist()}
        # Official parser executes only the last POSE_DELTA target, relative to
        # chunk-start anchor. Repeating it avoids implying incremental motion.
        if wheels is not None:out["wheels"]={"kind":"POSE_DELTA","values":np.repeat(wheels[None,:],h,0).tolist()}
        self.validate(out)
        return out
    def validate(self,out, check_displacement=True):
        c=self.config; h=validate_result(out,c.arm_dof,c.effector_dim)
        if set(out)-{"left_arm","right_arm","left_effector","right_effector","waist","wheels"}:
            raise ValueError("action fields outside capability allowlist")
        if any(out[side+"_arm"].get("kind")!="JOINT_ABS" for side in ("left","right")):
            raise ValueError("only checked absolute joint targets are supported")
        if h>32: raise ValueError("chunk too long")
        arms=np.c_[out["left_arm"]["values"],out["right_arm"]["values"]]
        grips=np.c_[out["left_effector"],out["right_effector"]]
        def check(a,b):
            if not np.isfinite(a).all() or np.any(a<b[:,0]) or np.any(a>b[:,1]):raise ValueError("target violates official joint limits")
        if check_displacement and np.any(np.abs(np.diff(np.vstack([self.snapshot.joints,arms]),axis=0))>.025+1e-10):
            raise ValueError("arm per-row displacement bound exceeded")
        if check_displacement and np.any(np.abs(np.diff(np.vstack([self.snapshot.grippers,grips]),axis=0))>.04+1e-10):
            raise ValueError("hand per-row displacement bound exceeded")
        check(arms,c.arm_bounds)
        if c.effector_dim==20:check(grips,c.grip_bounds)
        else:
            physical=np.array([c.to_physical(row) for row in grips]); check(physical,c.grip_bounds)
            # Reject out-of-range wire values rather than relying on runtime clipping.
            canonical=np.array([c.to_wire(row) for row in physical])
            if not np.allclose(canonical,grips,atol=1e-8): raise ValueError("gripper wire target would saturate")
        if self.native_bounds is not None:check(np.c_[arms,grips],self.native_bounds)
        if "waist" in out:
            if c.runtime!="isaac":raise ValueError("native torso is fixed")
            check(np.array(out["waist"]["values"]),c.waist_bounds)
        if "wheels" in out and (not c.supports_wheels or out["wheels"].get("kind")!="POSE_DELTA"): raise ValueError("unsupported chassis")
        return h
    def observe(self):
        return {**self.snapshot.state(),"hands":hand_observation(self),"measured_bound_tolerance":MEASURED_BOUND_TOLERANCE,"measured_bounds":self.measured_limit_violations(include_near_limit=True)}
    def execute_chunk(self,out,emitted=None):
        with self.condition:
            if self.closed or self.finished:raise EpisodeClosed("episode ended")
            self._check_recovery_deadline()
            if self.pending is not None or self.queued is not None or self.dispatched is not None:raise ValueError("only one command may be in flight")
            self.validate(out);self.queued=out;before=self.snapshot;self.condition.notify_all()
            started=time.monotonic();self._transition("feedback_wait_start")
            while self.snapshot is before and not self.closed and not self.finished:
                self._check_recovery_deadline()
                self.condition.wait(min(1.,max(.001,min(self.deadline,self.recovery_deadline or float("inf"))-time.monotonic())))
            self._transition("feedback_wait_end",started)
            if emitted is not None and self.last_sent is out:emitted.append(copy.deepcopy(out))
            if self.closed or self.finished:raise EpisodeClosed("episode ended")
            return {"report":self.last_report,"observation":self.observe()}
    def command(self,args):
        if not isinstance(args,dict) or args.get("op") not in FIELDS or set(args)-FIELDS[args["op"]]:raise ValueError("command outside capability allowlist")
        if args["op"]=="hand_targets":return hand_targets(self,args)
        return self.execute_chunk(self.plan(args))
    def request_completion(self):
        """Queue exactly one checked Isaac final action; await native episode_done."""
        with self.condition:
            if self.closed or self.finished or self.termination is not None:
                raise EpisodeClosed("episode ended")
            self._check_recovery_deadline()
            if any(x is not None for x in (self.pending,self.queued,self.dispatched)):
                raise ValueError("only one command may be in flight")
            out=self.plan({"op":"wait","horizon":1})
            self._check_recovery_deadline()
            self.termination={"status":"completion_requested","reason":"explicit_completed","task_success":"unknown"}
            self.queued=out
            self.condition.notify_all()
            self.log({"event":"actor_termination",**self.termination})
    def take_chunk(self,timeout=540):
        with self.condition:
            self._check_recovery_deadline()
            started=time.monotonic();self._transition("command_wait_start")
            end=started+timeout
            while self.queued is None and not self.closed and not self.finished:
                if self.awaiting_native_terminal:
                    raise RuntimeError("Season2 completion sent; expected native episode_done")
                self._check_recovery_deadline()
                left=min(end,self.deadline)-time.monotonic()
                if left<=0:
                    self._transition("command_wait_timeout",started)
                    raise TimeoutError("model did not produce a command")
                self.condition.wait(left)
            self._transition("command_wait_end",started)
            if self.closed:raise EpisodeClosed("episode ended")
            if self.finished or self.queued is None:return self.terminal()
            self._check_recovery_deadline()
            r,self.queued=self.queued,None; self.dispatched=r
            self._transition("chunk_taken")
            return copy.deepcopy(r)
    @property
    def awaiting_native_terminal(self):
        return (self.termination or {}).get("status")=="completion_requested"
    def terminal(self):
        if self.termination and self.termination["status"]=="aborted":
            raise RuntimeError("Season2 aborted: "+self.termination["reason"])
        if self.config.runtime=="libuipc":raise RuntimeError("libuipc requires action channels; no supported no-action termination")
        if self.config.runtime in ("newton","mujoco"):return {"episode_done":True}
        if (self.termination or {}).get("status")!="native_terminal":
            raise RuntimeError("Isaac terminal reply requires a validated final action or native episode_done")
        try:
            return {**self.plan({"op":"wait","horizon":1}),"episode_done":True}
        except ValueError:
            # The evaluator has already ended the episode. Its reserved no-action
            # envelope is truthful here: no checked measured hold is available.
            return {"episode_done":True,"agent2act":{"protocol_version":1,"action_issued":False,"episode_terminal":True,"status":"planning_exhausted","termination_reason":"no_valid_hold","error":"no legal measured hold for native terminal acknowledgement"}}
    def delivery_succeeded(self,result):
        # Local transport send completion is necessary, not sufficient: only
        # subsequent newer protocol feedback may promote this to confirmed.
        with self.condition:
            if not self.closed and not self.finished and self.pending is not None and self.inflight_plan==result:
                self.delivery_sent=True

    def sent(self,result):
        with self.condition:
            if self.closed or self.finished:raise EpisodeClosed("episode ended")
            self._check_recovery_deadline()
            self.validate(result)
            self.inflight_plan=copy.deepcopy(result) if self.dispatched is not None and result==self.dispatched else None
            self.delivery_sent=False
            self.confirmed=None
            target=np.r_[result["left_arm"]["values"][-1],result["right_arm"]["values"][-1],result["left_effector"][-1],result["right_effector"][-1]]
            waist=np.array(result["waist"]["values"][-1]) if "waist" in result else None
            self.last_sent=self.dispatched if self.dispatched is not None else result
            self.pending=(self.snapshot,target,waist,"wheels" in result)
            self._transition("prediction_pending")
            self.log({"event":"command_prediction","result":result}); self.condition.notify_all()
            return self.awaiting_native_terminal
