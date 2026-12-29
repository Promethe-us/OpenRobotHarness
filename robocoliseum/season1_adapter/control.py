"""One episode's synchronized command/observation exchange; no simulator access."""
from dataclasses import asdict
import copy
import threading
import time
import numpy as np
from .feedback import ObservationFeedback
from .kinematics import vector


class EpisodeClosed(RuntimeError):
    pass


class EpisodeControl:
    def __init__(self, snapshot, models, log):
        self.snapshot = snapshot
        self.models = models
        self.log = log
        self.feedback = ObservationFeedback()
        self.condition = threading.Condition()
        self.queued = None
        self.dispatched = None
        self.last_report = None
        self.closed = False
        self.finished = False
        self.error = None

    def update(self, snapshot):
        with self.condition:
            if not snapshot.after(self.snapshot):
                raise ValueError("stale observation: monotonic protocol timestamp required")
            report = self.feedback.observe(snapshot)
            self.snapshot = snapshot
            self.last_report = asdict(report)
            self.log({"event":"physical_report", **self.last_report})
            if self.feedback.pending is None:
                self.dispatched = None
            self.condition.notify_all()

    def close(self):
        with self.condition:
            self.closed = True
            self.queued = None
            self.condition.notify_all()

    def finish(self, error=None):
        with self.condition:
            self.finished = True
            self.error = error
            self.condition.notify_all()

    def take_chunk(self, timeout=540):
        deadline = time.monotonic()+timeout
        with self.condition:
            while self.queued is None and not self.closed and not self.finished:
                left = deadline-time.monotonic()
                if left <= 0:
                    raise TimeoutError("Freehand did not produce a command before deadline")
                self.condition.wait(left)
            if self.closed:
                raise EpisodeClosed("episode ended")
            if self.queued is None:
                return {"episode_done":True, "agent2act":{"protocol_version":1,
                    "action_issued":False, "episode_terminal":True,
                    "status":"planning_exhausted", "termination_reason":"no_valid_hold",
                    "error":self.error or "Actor planning ended; physical task success is unknown"}}
            result, self.queued = self.queued, None
            self.dispatched = result
            return copy.deepcopy(result)

    def sent(self, result):
        with self.condition:
            target = result["left_arm"]["values"][-1]+result["right_arm"]["values"][-1]
            grip = result["left_effector"][-1]+result["right_effector"][-1]
            pending = self.feedback.dispatch(self.snapshot, target, grip)
            self.log({"event":"command_prediction", "command_id":pending.command_id, "result":result})
            self.condition.notify_all()

    def plan(self, args):
        snap = self.snapshot
        op = args["op"]
        horizon = args.get("horizon", 16)
        if type(horizon) is not int or not 1 <= horizon <= 32:
            raise ValueError("horizon must be an integer in 1..32")
        source = np.array(snap.joints)
        target = source.copy()
        grip = np.array(snap.grippers)
        if op != "wait":
            side = args.get("side")
            if side not in ("left", "right"):
                raise ValueError("side must be left or right")
            i = 0 if side == "left" else 7
            model = self.models[side]
            if op == "joints":
                q = vector(args["values"], 7)
                if np.any(q < model.lower) or np.any(q > model.upper):
                    raise ValueError("joint target violates official URDF limits")
                target[i:i+7] = q
            elif op == "move":
                R = args.get("rotation", model.fk(source[i:i+7], snap.waist)[0][:3,:3])
                q, ok = model.solve(args["xyz"], source[i:i+7], snap.waist, R)
                if not ok:
                    raise ValueError("IK target not reached; no motion dispatched")
                target[i:i+7] = q
            elif op == "grip":
                opening = float(args["opening"])
                if not np.isfinite(opening) or not 0 <= opening <= 1:
                    raise ValueError("opening must be finite in 0..1")
                grip[i//7] = -0.785*opening
            else:
                raise ValueError("unsupported motion command")
        # Fixed conservative per-row bound; never infer a simulator time step.
        # URDF limits are enforced on every row. Trajectory is prediction only.
        delta = target-source
        if np.max(np.abs(delta)) > 0.025*horizon+1e-10:
            raise ValueError("requested move exceeds bounded horizon; request a nearer waypoint or larger horizon (maximum 32); no motion dispatched")
        rows = source + np.arange(1,horizon+1)[:,None]/horizon*delta
        grip_delta = grip-np.array(snap.grippers)
        if np.max(np.abs(grip_delta)) > 0.04*horizon+1e-10:
            raise ValueError("requested grip exceeds bounded horizon; increase horizon or request intermediate opening; no motion dispatched")
        gr = np.array(snap.grippers)+np.arange(1,horizon+1)[:,None]/horizon*grip_delta
        return {"left_arm":{"kind":"JOINT_ABS", "values":rows[:,:7].tolist()},
                "right_arm":{"kind":"JOINT_ABS", "values":rows[:,7:].tolist()},
                "left_effector":gr[:,:1].tolist(), "right_effector":gr[:,1:].tolist()}

    def command(self, args):
        with self.condition:
            if self.closed:
                raise EpisodeClosed("episode ended")
            if self.queued is not None or self.dispatched is not None:
                raise RuntimeError("only one command may be in flight")
            result = self.plan(args)
            before = self.snapshot
            self.queued = result
            self.condition.notify_all()
            # The tool cannot return a physical report until the simulator commits
            # another protocol observation after this returned action chunk.
            while not self.closed and not self.finished and self.snapshot is before:
                self.condition.wait()
            if self.closed or self.finished:
                raise EpisodeClosed("episode ended")
            return {"report":self.last_report, "observation":self.snapshot.state()}
