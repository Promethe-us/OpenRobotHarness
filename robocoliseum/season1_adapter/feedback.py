"""Conservative joint tracking reports, derived only from post-dispatch snapshots."""
from dataclasses import dataclass
import numpy as np
from .observation import Snapshot
from .kinematics import vector


@dataclass(frozen=True)
class PhysicalReport:
    status: str
    evidence: str
    joint_delta_max: float | None = None
    gripper_delta_max: float | None = None
    command_id: int | None = None
    target_error_max: float | None = None
    grasp: str = "unknown"
    contact: str = "unknown"
    task_success: str = "unknown"


@dataclass(frozen=True)
class PendingCommand:
    command_id: int
    source: Snapshot
    target: tuple
    gripper_target: tuple


class ObservationFeedback:
    def __init__(self):
        self.pending = None
        self.next_id = 1

    def dispatch(self, snapshot, target, gripper_target):
        if self.pending is not None:
            raise RuntimeError("previous dispatch has no post-dispatch observation")
        vector(snapshot.joints, 14)
        vector(snapshot.grippers, 2)
        target = tuple(vector(target, 14))
        grip = tuple(vector(gripper_target, 2))
        self.pending = PendingCommand(self.next_id, snapshot, target, grip)
        self.next_id += 1
        return self.pending

    def observe(self, now):
        vector(now.joints, 14)
        vector(now.grippers, 2)
        p = self.pending
        if p is None:
            return PhysicalReport("unknown", "no pending dispatched command")
        if not now.after(p.source):
            return PhysicalReport("unknown", "no provably later committed observation", command_id=p.command_id)
        self.pending = None
        before = np.r_[p.source.joints, p.source.grippers]
        target = np.r_[p.target, p.gripper_target]
        actual = np.r_[now.joints, now.grippers]
        delta, error, requested = np.abs(actual-before), np.abs(actual-target), np.abs(target-before)
        if error.max() <= 0.025:
            status, evidence = "reached", "post-dispatch measured joints reached chunk endpoint; real_settled" if delta.max() <= 0.015 else "post-dispatch measured joints reached chunk endpoint"
        elif delta.max() <= 0.01:
            status, evidence = "unchanged", "post-dispatch measured joints unchanged; physical cause unknown"
        else:
            status, evidence = "target_not_reached", "post-dispatch measured target residual exceeds tolerance; physical cause unknown"
        return PhysicalReport(status, evidence, float(delta[:14].max()), float(delta[14:].max()), p.command_id, float(error.max()))
