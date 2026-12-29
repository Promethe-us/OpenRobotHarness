"""CPU-only Season II contract tests: no models, GPU or simulator launches."""
import dataclasses
import json
import tempfile
import threading
import unittest
import msgpack
import numpy as np
from rc.corobot import decode_request, validate_result
from season2_adapter.contracts import RobotContract
from season2_adapter.observation import Snapshot
from season2_adapter.control import EpisodeControl, EpisodeClosed
from season2_adapter.transport import make_agent, LOCAL_RUN

CONFIGS=("G1_omnipicker","G2_omnipicker","G2_crsB_omnipicker","G2_crsB_90d","G2_crsB_90d_wbc","G2_crsB_wuji","arx","agilex")

def payload(c,t=1,episode=0,done=False,arm=None,grip=None):
    arm=np.mean(c.arm_bounds,axis=1) if arm is None else arm
    grip=c.to_wire(np.mean(c.grip_bounds,axis=1)) if grip is None else grip
    params={"robot_type":c.cfg["robot_type"],"ee_type":c.cfg["ee_type"],"episode_idx":episode,"episode_done":done,"task_name":"hidden_task","prompt":"move right arm","timestamps":{"states":t},"images":{},"states":{"arm_joint_states":list(arm),"gripper_states":list(grip),"waist_joint_states":np.mean(c.waist_bounds,axis=1).tolist(),"head_joint_states":[],"checker":"SECRET"},"task_progress":["SECRET"],"demo":"SECRET"}
    if c.runtime=="mujoco":params["action_contract"]={"version":1,"kind":"JOINT_ABS","units":"radians","dimension":54,"joint_names":list(c.arm_names+c.grip_names),"bounds":np.r_[c.arm_bounds,c.grip_bounds].tolist()}
    return msgpack.packb({"method":"infer","params":params},use_bin_type=True)

def snap(c,**kw):return Snapshot.capture(decode_request(payload(c,**kw)),c)

class Actor:
    created=[]
    def __init__(self,root,control):self.control=control;self.closed=False;self.thread=None;self.reports=[];self.created.append(self)
    def start_episode(self):
        def work():
            try:
                c=self.control.config
                q=list(self.control.snapshot.joints[c.arm_dof:]);q[0]+=.05
                self.reports.append(self.control.command({"op":"joints","side":"right","values":q,"horizon":4}))
                self.control.command({"op":"wait","horizon":1})
            except EpisodeClosed:pass
            finally:self.control.finish()
        self.thread=threading.Thread(target=work,daemon=True);self.thread.start()
    def close(self):
        self.closed=True;self.control.close()
        if self.thread:self.thread.join(1)

class Season2Tests(unittest.TestCase):
    def test_shapes_limits_and_urdf_hashes(self):
        for name in CONFIGS:
            with self.subTest(name=name):
                c=RobotContract(name,"isaac");ctl=EpisodeControl(snap(c),c)
                r=ctl.plan({"op":"wait","horizon":2})
                self.assertEqual(validate_result(r,c.arm_dof,c.effector_dim),2)
                self.assertEqual(len(c.urdf_sha256),64)
                self.assertEqual(c.effector_dim,20 if name.endswith("wuji") else 1)
                for target in ([float("nan")]*c.arm_dof,[float("inf")]*c.arm_dof,[100]*c.arm_dof,[0]*(c.arm_dof-1)):
                    with self.assertRaises(ValueError):ctl.plan({"op":"joints","side":"right","values":target})
    def test_canonical_conversion_vectors_and_identity(self):
        vectors={"G1_omnipicker":(.4,-.4),"G2_omnipicker":(.4,-.4),"G2_crsB_omnipicker":(.4,-.314),"arx":(.022,-1.75),"agilex":(.02,-1.75),"G2_crsB_90d":(-.455,-.455)}
        for name,(raw,wire) in vectors.items():
            c=RobotContract(name,"isaac")
            np.testing.assert_allclose(c.to_wire([raw]*2),[wire]*2)
            np.testing.assert_allclose(c.to_physical([wire]*2),[raw]*2)
        with self.assertRaises(TypeError):make_agent(runtime="isaac")
        with self.assertRaises(ValueError):RobotContract("g2a_sim","isaac")
    def test_neutral_real_feedback_and_no_success_claim(self):
        c=RobotContract("G2_omnipicker","isaac");ctl=EpisodeControl(snap(c),c)
        ctl.sent(ctl.plan({"op":"wait","horizon":1}))
        self.assertIsNone(ctl.last_report)
        with self.assertRaises(ValueError):ctl.update(snap(c))
        ctl.update(snap(c,t=2));self.assertEqual(ctl.last_report["status"],"neutral")
        self.assertEqual(ctl.last_report["task_success"],"unknown")
        self.assertEqual(ctl.last_report["grasp"],"unknown")
    def test_right_only_and_wuji_hand(self):
        for name in ("arx","agilex"):
            c=RobotContract(name,"isaac");ctl=EpisodeControl(snap(c),c)
            with self.assertRaises(ValueError):ctl.plan({"op":"joints","side":"left","values":[0]*6})
            with self.assertRaises(ValueError):ctl.plan({"op":"grip","side":"left","opening":.5})
        c=RobotContract("G2_crsB_wuji","isaac");ctl=EpisodeControl(snap(c),c)
        r=ctl.plan({"op":"hand","side":"right","values":list(ctl.snapshot.grippers[20:])})
        self.assertEqual(len(r["right_effector"][0]),20)
        with self.assertRaises(ValueError):ctl.plan({"op":"grip","side":"right","opening":.5})
    def test_wbc_last_row_semantics_and_native_rejection(self):
        c=RobotContract("G2_crsB_90d_wbc","isaac");ctl=EpisodeControl(snap(c),c)
        r=ctl.plan({"op":"chassis","values":[.02,0,.1],"horizon":4})
        self.assertEqual(r["wheels"],{"kind":"POSE_DELTA","values":[[.02,0,.1]]*4})
        for runtime in ("newton","libuipc","mujoco"):
            c=RobotContract("G2_crsB_wuji",runtime);ctl=EpisodeControl(snap(c),c)
            with self.assertRaises(ValueError):ctl.plan({"op":"chassis","values":[0,0,0]})
            with self.assertRaises(ValueError):ctl.plan({"op":"waist","values":[0]*5})
    def test_runtime_termination_and_native_contract(self):
        for runtime in ("isaac","newton","libuipc","mujoco"):
            c=RobotContract("G2_crsB_wuji",runtime);ctl=EpisodeControl(snap(c),c)
            if runtime=="libuipc":
                with self.assertRaisesRegex(RuntimeError,"no-action"):ctl.terminal()
            elif runtime=="isaac":
                with self.assertRaisesRegex(RuntimeError,"requires a validated final action"):ctl.terminal()
            else:self.assertEqual(ctl.terminal(),{"episode_done":True})
        with self.assertRaises(ValueError):RobotContract("arx","newton")
        with self.assertRaises(ValueError):c.native_bounds({})
    def test_immutable_permission_boundary_and_absent_calibration(self):
        c=RobotContract("G2_crsB_wuji","newton");s=snap(c)
        self.assertNotIn("SECRET",json.dumps(s.state()));self.assertNotIn("hidden_task",json.dumps(s.state()))
        with self.assertRaises(ValueError):s.camera("head").locate([0,0])
        with self.assertRaises(dataclasses.FrozenInstanceError):s.joints=()
        ctl=EpisodeControl(s,c)
        with self.assertRaises(ValueError):ctl.plan({"op":"wait","file":"/tmp/private"})
    def test_episode_transport_moves_feedback_terminal_reset(self):
        LOCAL_RUN.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=LOCAL_RUN,prefix="s2-cpu-") as root:
            Actor.created=[]
            agent=make_agent(robot_config="G2_omnipicker",runtime="isaac",actor_factory=Actor,output_root=root,max_wait_s=3)
            c=agent.contract
            first=msgpack.unpackb(agent.handle("session",payload(c)),raw=False)["result"]
            q=first["left_arm"]["values"][-1]+first["right_arm"]["values"][-1]
            second=msgpack.unpackb(agent.handle("session",payload(c,t=2,arm=q)),raw=False)["result"]
            self.assertEqual(second["right_arm"]["values"][-1],q[7:])
            self.assertEqual(Actor.created[0].reports[0]["report"]["status"],"tracked")
            terminal=msgpack.unpackb(agent.handle("session",payload(c,t=3,arm=q,done=True)),raw=False)["result"]
            self.assertTrue(terminal["episode_done"]);self.assertTrue(Actor.created[0].closed)
            agent.handle("session",payload(c,t=4,episode=1))
            self.assertEqual(len(Actor.created),2)
            self.assertIsNot(Actor.created[0].control,Actor.created[1].control)
            self.assertIsNone(Actor.created[1].control.last_report)
            agent.on_drain();agent._executor.shutdown(wait=True)
    def test_per_model_full_pose_jacobian_roundtrip_and_limits(self):
        from season2_adapter.kinematics import ModelKinematics
        from season1_adapter.kinematics import rotation_log
        for name in CONFIGS:
            if name in ("arx","agilex"):continue
            c=RobotContract(name,"isaac")
            for side in ("left","right"):
                with self.subTest(robot=name,side=side):
                    m=ModelKinematics(c,side);q=(m.lower+m.upper)/2
                    waist=np.mean(c.waist_bounds,axis=1);hand=np.mean(c.grip_bounds,axis=1)
                    T,J=m.fk(q,waist,hand)
                    for i in range(7):
                        qp=q.copy();qp[i]+=1e-6;Tp=m.fk(qp,waist,hand)[0]
                        fd=np.r_[(Tp[:3,3]-T[:3,3])/1e-6,rotation_log(Tp[:3,:3]@T[:3,:3].T)/1e-6]
                        np.testing.assert_allclose(J[:,i],fd,atol=3e-6)
                    goal=q+np.array([.05,-.03,.02,-.04,.03,.02,-.01])
                    target=m.fk(goal,waist,hand)[0]
                    solved,ok=m.solve(target[:3,3],target[:3,:3],q,waist,hand)
                    self.assertTrue(ok)
                    actual=m.fk(solved,waist,hand)[0]
                    self.assertLess(np.linalg.norm(actual[:3,3]-target[:3,3]),1e-4)
                    self.assertLess(np.linalg.norm(rotation_log(target[:3,:3]@actual[:3,:3].T)),1e-3)
                    self.assertTrue(np.all(solved>=m.lower) and np.all(solved<=m.upper))
                    failed,ok=m.solve([100,100,100],np.eye(3),q,waist,hand,iterations=10)
                    self.assertFalse(ok);self.assertTrue(np.all(failed>=m.lower) and np.all(failed<=m.upper))
                    changed=waist.copy();changed[0]+=.03
                    self.assertGreater(np.linalg.norm(m.fk(q,changed,hand)[0]-T),.001)
                    self.assertEqual(m.source_sha256,c.urdf_sha256)
                    with self.assertRaises(ValueError):m.solve([0,0,0],np.zeros((3,3)),q,waist,hand)
                    with self.assertRaises(ValueError):m.fk(q,[],hand)
    def test_pose_tool_dispatch_and_disabled_contracts(self):
        c=RobotContract("G2_crsB_wuji","isaac");ctl=EpisodeControl(snap(c),c)
        m=ctl.models["right"];args={"op":"fk","side":"right","frame":"base_link","link":m.tip}
        self.assertEqual(ctl.fk(args)["link"],"hand_r_index_link4")
        q=np.array(ctl.snapshot.joints[7:]);q[0]+=.03
        T=m.fk(q,ctl.snapshot.waist,ctl.snapshot.grippers)[0]
        result=ctl.plan({**args,"op":"move","xyz":T[:3,3].tolist(),"rotation":T[:3,:3].tolist(),"horizon":16})
        self.assertEqual(result["right_arm"]["kind"],"JOINT_ABS")
        for frame in ("world","arm_base_link",None):
            with self.assertRaises(ValueError):ctl.fk({**args,"frame":frame})
        hand=np.array(ctl.snapshot.grippers);hand[24]+=.1
        self.assertGreater(np.linalg.norm(m.fk(q,ctl.snapshot.waist,hand)[0]-T),.001)
        for name,runtime in (("arx","isaac"),("agilex","isaac"),("G2_crsB_wuji","newton"),("G2_crsB_wuji","libuipc"),("G2_crsB_wuji","mujoco")):
            c=RobotContract(name,runtime);ctl=EpisodeControl(snap(c),c)
            self.assertEqual(ctl.models,{})
            with self.assertRaises(ValueError):ctl.fk(args)

    def test_wuji_coordinated_four_runtime_contracts(self):
        expected=tuple(f"hand_{side}_{finger}_joint{j}" for side in ("l","r") for finger in ("thumb","index","middle","ring","pinky") for j in range(1,5))
        for runtime in ("isaac","newton","libuipc","mujoco"):
            c=RobotContract("G2_crsB_wuji",runtime); initial=snap(c)
            native=np.r_[c.arm_bounds,c.grip_bounds] if runtime=="mujoco" else None
            ctl=EpisodeControl(initial,c,native_bounds=native)
            self.assertEqual(c.grip_names,expected)
            arm=np.array(initial.joints);hand=np.array(initial.grippers)
            arm[:7]+=.02;arm[7:]-=.01
            hand+=np.arange(40)*.0005
            cmd={"op":"coordinated","left_arm":arm[:7].tolist(),"right_arm":arm[7:].tolist(),"left_hand":hand[:20].tolist(),"right_hand":hand[20:].tolist(),"horizon":4}
            out=ctl.plan(cmd)
            np.testing.assert_allclose(out["left_effector"][-1],hand[:20])
            np.testing.assert_allclose(out["right_effector"][-1],hand[20:])
            ctl.sent(out);self.assertIsNone(ctl.last_report)
            ctl.update(snap(c,t=2,arm=arm,grip=hand))
            for key in ("contact","hold","slip","grasp","task_success"):self.assertEqual(ctl.last_report[key],"unknown")
            ctl.sent(ctl.plan({"op":"wait","horizon":1}))
            ctl.update(snap(c,t=3,arm=arm,grip=hand));self.assertEqual(ctl.last_report["status"],"neutral")
            for horizon in (0,33,True):
                with self.assertRaises(ValueError):ctl.plan({**cmd,"horizon":horizon})
            bad=list(hand[:20]);bad[0]+=.1
            with self.assertRaises(ValueError):ctl.plan({**cmd,"left_hand":bad,"horizon":1})
            with self.assertRaises(ValueError):ctl.plan({**cmd,"right_hand":[0]*19})
            bad=list(hand[:20]);bad[1]=c.grip_bounds[1,1]+1
            with self.assertRaises(ValueError):ctl.plan({**cmd,"left_hand":bad})
            if runtime=="mujoco":
                narrowed=native.copy();narrowed[14,1]=initial.grippers[0]-.001
                with self.assertRaises(ValueError):EpisodeControl(initial,c,native_bounds=narrowed).plan({"op":"wait"})
    def test_wuji_cancel_releases_blocked_command_and_reset_is_fresh(self):
        c=RobotContract("G2_crsB_wuji","isaac");ctl=EpisodeControl(snap(c),c);ended=threading.Event()
        def worker():
            try:ctl.command({"op":"wait","horizon":1})
            except EpisodeClosed:ended.set()
        thread=threading.Thread(target=worker,daemon=True);thread.start()
        chunk=ctl.take_chunk(timeout=2);ctl.sent(chunk);ctl.close();thread.join(2)
        self.assertFalse(thread.is_alive());self.assertTrue(ended.is_set())
        self.assertIsNone(ctl.pending);self.assertIsNone(ctl.dispatched)
        with self.assertRaises(EpisodeClosed):ctl.sent(chunk)
        fresh=EpisodeControl(snap(c,episode=1),c)
        self.assertIsNone(fresh.last_report);self.assertIsNone(fresh.pending);self.assertFalse(fresh.closed)
        frames=fresh.models["right"].metadata()["semantic_frames"]
        self.assertEqual(frames["palm_centre"],"undefined")
        self.assertNotEqual(frames["wrist_link"],frames["configured_fingertip_link"])

    def test_pad_hand_fk_jacobians_roundtrip_and_preview(self):
        from season2_adapter.hand import FINGERS,HandSettings
        c=RobotContract("G2_crsB_wuji","isaac");ctl=EpisodeControl(snap(c),c,hand_settings=HandSettings(reached_m=.00005))
        for side,m in ctl.hand_models.items():
            state=ctl.snapshot;q=np.array(state.grippers[m.offset:m.offset+20]);points,J=m.fk(q,state)
            for j in range(20):
                qp=q.copy();qp[j]+=1e-6
                np.testing.assert_allclose((m.fk(qp,state)[0]-points).ravel()/1e-6,J[:,j],atol=2e-7)
            targets=m.fk(q+.015,state)[0]
            report=ctl.command({"op":"hand_targets","side":side,"targets":dict(zip(FINGERS,targets.tolist())),"preview":True})
            self.assertIn(report["status"],("reached","approximate"));self.assertEqual(report["emitted_chunks"],[])
            self.assertLess(max(report["predicted_residual_m"].values()),.001)
            self.assertIsNone(ctl.queued)
            obs=ctl.observe()["hands"][side];T=np.array(obs["hand_base_to_base_link"])
            np.testing.assert_allclose(list(obs["base_link"].values()),points@T[:3,:3].T+T[:3,3])
            self.assertTrue(all("pad_link" in x for x in obs["links"].values()))
            self.assertNotIn("SECRET",json.dumps(obs))
            neutral=ctl.command({"op":"hand_targets","side":side,"targets":dict(zip(FINGERS,points.tolist()))})
            self.assertTrue(neutral["completed"]);self.assertEqual(neutral["motion"],"no_op")
            self.assertEqual(neutral["emitted_chunks"],[])
            gross=ctl.command({"op":"hand_targets","side":side,"targets":{f:[99,99,99] for f in FINGERS},"preview":True})
            self.assertEqual(gross["status"],"approximate");self.assertIsNone(ctl.queued)
            self.assertFalse(gross["target_reached"])
            self.assertLess(gross["predicted_objective_m2"],gross["initial_objective_m2"])
            candidate=q+np.array(gross["joint_delta"])
            self.assertTrue(np.all(candidate>=m.lower));self.assertTrue(np.all(candidate<=m.upper))
            for change in ({"frame":"base_link"},{"targets":{f:[float("nan"),0,0] for f in FINGERS}},{"targets":[[0,0,0]]*5},{"horizon":8},{"duration":-1}):
                with self.assertRaises(ValueError):ctl.command({"op":"hand_targets","side":side,"targets":dict(zip(FINGERS,points.tolist())),**change})
    def test_hand_internal_chunks_feedback_and_fixed_other_groups(self):
        from season2_adapter.hand import FINGERS,HandSettings
        c=RobotContract("G2_crsB_wuji","isaac");initial=snap(c)
        ctl=EpisodeControl(initial,c,hand_settings=HandSettings(reached_m=.00005))
        m=ctl.hand_models["right"];q=np.array(initial.grippers[20:]);target=m.fk(q+.02,initial)[0];reports=[]
        def worker():reports.append(ctl.command({"op":"hand_targets","side":"right","targets":dict(zip(FINGERS,target.tolist())),"duration":.65}))
        thread=threading.Thread(target=worker,daemon=True);thread.start()
        for index in range(3):
            chunk=ctl.take_chunk(timeout=4);self.assertLessEqual(len(chunk["right_effector"]),32)
            for row in chunk["left_arm"]["values"]:self.assertEqual(row,list(initial.joints[:7]))
            for row in chunk["right_arm"]["values"]:self.assertEqual(row,list(initial.joints[7:]))
            for row in chunk["left_effector"]:self.assertEqual(row,list(initial.grippers[:20]))
            ctl.sent(chunk)
            grip=chunk["left_effector"][-1]+chunk["right_effector"][-1]
            ctl.update(snap(c,t=index+2,grip=grip))
        thread.join(3);self.assertFalse(thread.is_alive())
        report=reports[0];self.assertTrue(report["completed"]);self.assertEqual(len(report["emitted_chunks"]),3)
        self.assertEqual(report["achieved_status"],"reached")
        self.assertEqual(report["contact"],"unknown")
        np.testing.assert_allclose(list(report["achieved"].values()),m.fk(np.array(ctl.snapshot.grippers[20:]),ctl.snapshot)[0])
        for runtime in ("newton","libuipc","mujoco"):
            native=RobotContract("G2_crsB_wuji",runtime);other=EpisodeControl(snap(native),native)
            self.assertFalse(other.observe()["hands"]["available"])
            with self.assertRaises(ValueError):other.command({"op":"hand_targets","side":"right","targets":dict(zip(FINGERS,target.tolist()))})

    def test_timestamp_nanosecond_progress(self):
        c=RobotContract("G2_omnipicker","isaac");a=snap(c,t=1800000000000000000);b=snap(c,t=1800000000000000001)
        self.assertTrue(b.after(a))

if __name__=="__main__":unittest.main()
