"""CPU feedback tolerance regression tests; commands remain strict."""
import dataclasses
import copy
import numpy as np
import pytest
from test_season2_adapter import snap
from season2_adapter.contracts import RobotContract
from season2_adapter.control import EpisodeControl
from season2_adapter.hand import HandSettings, hand_targets, FINGERS


def control(delta):
    c=RobotContract("G2_crsB_wuji","isaac")
    s=snap(c);g=list(s.grippers)
    index=0
    g[index]=c.grip_bounds[index,0]+delta
    return EpisodeControl(dataclasses.replace(s,grippers=tuple(g)),c),index


def test_small_feedback_and_truthful_hand_seed():
    ctl,i=control(-3.34e-5);before=ctl.snapshot
    assert ctl.measured_limit_violations()==[]
    assert ctl.observe()["grippers_wire"]==list(before.grippers)
    d=ctl.measured_limit_violations(True)[0]
    assert d["status"]=="near_limit" and d["violation"]==pytest.approx(3.34e-5)
    assert d["measured_bound_tolerance"]==1e-4
    m=ctl.hand_models["left"];target,_=m.fk(before.grippers[:20],before)
    report=hand_targets(ctl,{"side":"left","preview":True,"targets":dict(zip(FINGERS,target.tolist()))})
    assert report["seed_diagnostics"][0]["status"]=="near_limit"
    assert max(report["residual_m"].values())==0
    assert ctl.snapshot is before and before.grippers[i]==ctl.config.grip_bounds[i,0]-3.34e-5
    goal=m.solve(target,before,HandSettings())
    assert np.all(goal>=m.lower) and np.all(goal<=m.upper)
    pred,_=m.fk(goal,before)
    np.testing.assert_allclose(list(report["predicted_residual_m"].values()),np.linalg.norm(pred-target,axis=1))


@pytest.mark.parametrize("delta",[-1e-3,float("nan"),float("inf")])
def test_invalid_feedback(delta):
    ctl,i=control(delta)
    assert ctl.measured_limit_violations()[0]["status"]=="invalid"
    with pytest.raises(ValueError):ctl.plan({"op":"wait"})


def test_commands_and_every_row_strict():
    ctl,i=control(-3.34e-5)
    target=list(ctl.snapshot.grippers[:20]);target[i]=ctl.config.grip_bounds[i,0]+.001
    out=ctl.plan({"op":"hand","side":"left","values":target,"horizon":4})
    assert min(row[i] for row in out["left_effector"])>=ctl.config.grip_bounds[i,0]
    for row in range(4):
        bad=copy.deepcopy(out);bad["left_effector"][row][i]=ctl.config.grip_bounds[i,0]-1e-12
        with pytest.raises(ValueError):ctl.validate(bad)
    target[i]=ctl.config.grip_bounds[i,0]-1e-12
    with pytest.raises(ValueError):ctl.plan({"op":"hand","side":"left","values":target,"horizon":1})
    hold=ctl.plan({"op":"wait"})
    assert all(row[i]>=ctl.config.grip_bounds[i,0] for row in hold["left_effector"])
    assert ctl.observe()["grippers_wire"][i]==ctl.config.grip_bounds[i,0]-3.34e-5


def test_native_mismatch_stays_invalid():
    ctl,i=control(-3.34e-5)
    ctl.native_bounds=np.r_[ctl.config.arm_bounds,ctl.config.grip_bounds].copy()
    ctl.native_bounds[14+i,0]=ctl.config.grip_bounds[i,0]+.001
    assert ctl.measured_limit_violations()[0]["bounds_source"]=="native"
    with pytest.raises(ValueError,match="native"):ctl.plan({"op":"wait"})


def test_arm_seed_is_unmodified_and_output_bounded():
    ctl,i=control(0.)
    m=ctl.models["left"];q=np.array(ctl.snapshot.joints[:7]);q[0]=m.lower[0]-3.34e-5
    before=q.copy();T,_=m.fk(q,ctl.snapshot.waist,ctl.snapshot.grippers)
    result,ok=m.solve(T[:3,3],T[:3,:3],q,ctl.snapshot.waist,ctl.snapshot.grippers)
    np.testing.assert_array_equal(q,before)
    assert m.seed_diagnostics[0]["status"]=="near_limit"
    assert np.all(result>=m.lower) and np.all(result<=m.upper)
    actual,_=m.fk(result,ctl.snapshot.waist,ctl.snapshot.grippers)
    from season1_adapter.kinematics import rotation_log
    assert ok==bool(np.linalg.norm(actual[:3,3]-T[:3,3])<1e-4 and np.linalg.norm(rotation_log(T[:3,:3]@actual[:3,:3].T))<1e-3)
    q[0]=m.lower[0]-.001
    with pytest.raises(ValueError):m.solve(T[:3,3],T[:3,:3],q,ctl.snapshot.waist,ctl.snapshot.grippers)
