"""Wuji pad-reference position IK. Estimates from measured joints, never truth.

Official fixed *_pad_joint offsets define reference points; these are pad-link
origins, not claimed surface contact points. 15 objectives / 20 joint variables
are redundant, not a unique solution; no orientation, force or collision control.
"""
from dataclasses import dataclass, asdict
import xml.etree.ElementTree as ET
import numpy as np
from .kinematics import ModelKinematics, measured_bound_diagnostics, MEASURED_BOUND_TOLERANCE
from season1_adapter.kinematics import vector
from season1_adapter.control import EpisodeClosed

FINGERS=("thumb","index","middle","ring","pinky")
@dataclass(frozen=True)
class HandSettings:
    reached_m: float = .001
    approximate_m: float = .005
    regularization: float = 1e-7
    damping: float = .002
    iterations: int = 160
    nominal_row_s: float = .01
    max_chunks: int = 16
    def __post_init__(self):
        vals=(self.reached_m,self.approximate_m,self.regularization,self.damping,self.nominal_row_s)
        if not np.isfinite(vals).all() or min(vals)<=0 or self.reached_m>self.approximate_m:
            raise ValueError("invalid hand solver settings")
        if type(self.iterations) is not int or not 1<=self.iterations<=500 or type(self.max_chunks) is not int or not 1<=self.max_chunks<=64:
            raise ValueError("invalid hand solver budget")

class HandModel:
    def __init__(self,c,side):
        if c.identity!="G2_crsB_wuji" or c.runtime!="isaac":raise ValueError("Cartesian hand control unavailable: native model equivalence unverified")
        self.c,self.side=c,side; self.offset=0 if side=="left" else 20
        self.base=f"hand_{side[0]}_base_link"
        self.links=[f"hand_{side[0]}_{f}_pad_link" for f in FINGERS]
        self.models=[ModelKinematics(c,side,tip=link,hand_only=True) for link in self.links]
        self.base_model=ModelKinematics(c,side,tip=self.base)
        self.lower,self.upper=c.grip_bounds[self.offset:self.offset+20].T
        joints={j.get("name"):j for j in ET.parse(c.urdf_path).getroot().findall("joint")}
        self.velocity=np.array([float(joints[n].find("limit").get("velocity")) for n in c.grip_names[self.offset:self.offset+20]])
        if not np.isfinite(self.velocity).all() or np.any(self.velocity<=0):raise ValueError("invalid hand velocity limits")
    def fk(self,q,s):
        poses=[m.fk(q,s.waist,s.grippers) for m in self.models]
        return np.array([T[:3,3] for T,J in poses]),np.vstack([J[:3] for T,J in poses])
    def transform(self,s):
        k=0 if self.side=="left" else 7
        return self.base_model.fk(s.joints[k:k+7],s.waist,s.grippers)[0]
    def observation(self,s):
        q=np.array(s.grippers[self.offset:self.offset+20]);points,_=self.fk(q,s);T=self.transform(s)
        world=points@T[:3,:3].T+T[:3,3]
        return {"source":"model-derived estimate from measured joints; not simulator truth","units":"m","reference":"official pad-link origins, not verified contact surface points","links":dict(zip(FINGERS,self.links)),"hand_frame":self.base,"hand_base_to_base_link":T.tolist(),"hand_base":dict(zip(FINGERS,points.tolist())),"base_link":dict(zip(FINGERS,world.tolist())),"robot_urdf_sha256":self.c.urdf_sha256}
    def solve(self,target,s,settings):
        target=np.asarray(target,dtype=float)
        if target.shape!=(5,3) or not np.isfinite(target).all():raise ValueError("expected five finite 3D hand targets")
        q0=vector(s.grippers[self.offset:self.offset+20],20);q=np.clip(q0,self.lower,self.upper)
        self.seed_diagnostics=measured_bound_diagnostics(q0,np.c_[self.lower,self.upper],self.c.grip_names[self.offset:self.offset+20])
        if any(d["status"]=="invalid" for d in self.seed_diagnostics):raise ValueError("measured hand outside official bounds")
        best=q.copy(); best_cost=float("inf")
        for _ in range(settings.iterations):
            points,J=self.fk(q,s);e=(target-points).ravel()
            cost=float(e@e)
            if np.isfinite(cost) and cost<best_cost: best=q.copy();best_cost=cost
            if np.max(np.linalg.norm(target-points,axis=1))<=settings.reached_m:break
            reg=settings.regularization
            dq=np.linalg.solve(J.T@J+(settings.damping**2+reg)*np.eye(20),J.T@e-reg*(q-q0))
            dq*=min(1.,.12/max(np.max(np.abs(dq)),1e-12))
            dq=vector(dq,20)
            q=np.clip(q+dq,self.lower,self.upper)
        points,_=self.fk(q,s);cost=float(np.sum((target-points)**2))
        if np.isfinite(q).all() and np.isfinite(cost) and cost<best_cost:best=q.copy()
        return np.clip(vector(best,20),self.lower,self.upper)

def hand_observation(control):
    if not control.hand_models:return {"available":False,"reason":"Cartesian hand model unavailable; native equivalence unverified"}
    return {side:m.observation(control.snapshot) for side,m in control.hand_models.items()}

def hand_targets(control,args):
    side=args.get("side");m=control.hand_models.get(side)
    if m is None:raise ValueError("Cartesian hand model unavailable for side/runtime")
    settings=control.hand_settings
    frame=args.get("frame","hand_base")
    if frame not in ("hand_base",m.base):raise ValueError("hand-only IK requires hand_base frame; base_link input needs a separately measured transform")
    targets=args.get("targets")
    if not isinstance(targets,dict) or set(targets)!=set(FINGERS):raise ValueError("targets must name exactly thumb,index,middle,ring,pinky")
    target=np.array([vector(targets[f],3) for f in FINGERS]);s=control.snapshot
    if type(args.get("preview",False)) is not bool:raise ValueError("preview must be boolean")
    duration=args.get("duration")
    if duration is not None and (isinstance(duration,bool) or not isinstance(duration,(int,float)) or not np.isfinite(duration) or duration<=0):raise ValueError("duration must be positive finite seconds")
    diagnostics=control.measured_limit_violations(include_near_limit=True) if hasattr(control,"measured_limit_violations") else measured_bound_diagnostics(np.r_[s.joints,s.grippers],np.r_[m.c.arm_bounds,m.c.grip_bounds],m.c.arm_names+m.c.grip_names)
    if diagnostics and hasattr(control,"log"):control.log({"event":"measured_bounds","diagnostics":diagnostics})
    for source in ("official","native"):
        if any(d["status"]=="invalid" and d["bounds_source"]==source for d in diagnostics):
            raise ValueError("measured state outside "+source+" joint limits")
    q0=np.array(s.grippers[m.offset:m.offset+20]);goal=m.solve(target,s,settings)
    predicted,_=m.fk(goal,s);res=np.linalg.norm(predicted-target,axis=1)
    result={"source":"model-derived pad-reference estimate","frame":m.base,"units":"m","requested":dict(zip(FINGERS,target.tolist())),"predicted":dict(zip(FINGERS,predicted.tolist())),"predicted_residual_m":dict(zip(FINGERS,res.tolist())),"threshold_config":asdict(settings),"joint_delta":(goal-q0).tolist(),"emitted_chunks":[],"completed":False,"contact":"unknown","hold":"unknown","slip":"unknown","collision_checked":False}
    result["measured_bound_tolerance"]=MEASURED_BOUND_TOLERANCE
    result["seed_diagnostics"]=m.seed_diagnostics
    result["status"]="reached" if max(res)<=settings.reached_m else "approximate" if max(res)<=settings.approximate_m else "unreachable"
    initial_points,_=m.fk(q0,s)
    result["achieved"]=dict(zip(FINGERS,initial_points.tolist()))
    result["residual_m"]=dict(zip(FINGERS,np.linalg.norm(initial_points-target,axis=1).tolist()))
    result["predicted_target_reached"]=bool(max(res)<=settings.reached_m)
    result["target_reached"]=bool(max(result["residual_m"].values())<=settings.reached_m)
    initial_cost=float(np.sum((initial_points-target)**2));predicted_cost=float(np.sum(res**2))
    result["initial_objective_m2"]=initial_cost;result["predicted_objective_m2"]=predicted_cost
    result["solution_claim"]="closest found bounded iterate; no global optimality guarantee"
    if predicted_cost>=initial_cost-1e-15:
        result.update(completed=True,motion="no_op",reason="no improving bounded solution",trajectory_execution_complete=True)
        return result
    if result["status"]=="unreachable":result["status"]="approximate"
    # Smooth joint interpolation, not straight Cartesian fingertip paths.
    step=np.minimum(.04,m.velocity*settings.nominal_row_s)
    n=max(1,int(np.ceil(1.5*np.max(np.abs(goal-q0)/step))))
    if duration is not None:n=max(n,int(np.ceil(duration/settings.nominal_row_s)))
    result["planned_rows"]=n;result["interpolation"]="joint-space cubic smoothstep; nominal timing is not verified runtime timing"
    if n>settings.max_chunks*32:result["reason"]="motion exceeds internal chunk budget; no truncation or dispatch";return result
    if args.get("preview",False):result["preview"]=True;return result
    if np.max(np.abs(goal-q0))<=1e-10:
        result["completed"]=True;result["motion"]="no_op"
    else:
        t=np.arange(1,n+1)/n;seed=np.clip(q0,m.lower,m.upper);rows=seed+(3*t*t-2*t*t*t)[:,None]*(goal-seed)
        # Each chunk begins from new committed observation. If the hand failed
        # to track, stop rather than hide a jump or exceed the motion budget.
        for start in range(0,n,32):
            chunk=rows[start:start+32];now=control.snapshot
            actual=np.array(now.grippers[m.offset:m.offset+20])
            if np.any(np.abs(np.diff(np.vstack([actual,chunk]),axis=0))>step+1e-9):
                result["reason"]="observed hand did not track next bounded chunk";break
            h=len(chunk);c=control.config
            hold_arm,hold_grip=control.bounded_measured_hold()
            out={"left_arm":{"kind":"JOINT_ABS","values":[hold_arm[:7].tolist()]*h},"right_arm":{"kind":"JOINT_ABS","values":[hold_arm[7:].tolist()]*h},"left_effector":[hold_grip[:20].tolist()]*h,"right_effector":[hold_grip[20:].tolist()]*h}
            out[side+"_effector"]=chunk.tolist()
            try:control.execute_chunk(out,result["emitted_chunks"])
            except EpisodeClosed:result["reason"]="episode cancelled before completed feedback";break
        else:result["completed"]=True
    actual_s=control.snapshot;achieved,_=m.fk(np.array(actual_s.grippers[m.offset:m.offset+20]),actual_s)
    result["achieved"]=dict(zip(FINGERS,achieved.tolist()));result["residual_m"]=dict(zip(FINGERS,np.linalg.norm(achieved-target,axis=1).tolist()))
    result["achieved_source"]="model-derived from latest committed measured joints"
    result["motion"]=result.get("motion", "completed" if result["completed"] else "incomplete")
    worst=max(result["residual_m"].values())
    result["trajectory_execution_complete"]=result["completed"]
    result["target_reached"]=bool(worst<=settings.reached_m)
    result["achieved_status"]="reached" if worst<=settings.reached_m else "approximate" if worst<=settings.approximate_m else "unreached"
    return result
