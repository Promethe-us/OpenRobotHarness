"""CPU contract tests. No network, model calls, or simulator imports."""
import dataclasses
import json
from pathlib import Path
import tempfile
import threading
import unittest
import msgpack
import numpy as np
from rc.corobot import decode_request, validate_result
from season1_adapter.observation import Snapshot
from season1_adapter.feedback import ObservationFeedback
from season1_adapter.kinematics import G2Kinematics, rotation_log
from season1_adapter.control import EpisodeControl, EpisodeClosed
from season1_adapter.runtime import FreehandActor
from season1_adapter.transport import Season1Agent, LOCAL_RUN


def payload(t=1, q=None, grip=None, done=False, episode=0, images=None):
    return msgpack.packb({"method":"infer", "params":{
        "robot_type":"g2a_sim", "ee_type":"zhiyuan_gripper_omnipicker",
        "prompt":"move the right arm", "task_name":"hidden_task_name", "episode_idx":episode,
        "episode_done":done, "timestamps":{"states":t,"head":t},
        "states":{"arm_joint_states":list(q if q is not None else [0.]*14),
                  "gripper_states":list(grip if grip is not None else [0.,0.]),
                  "waist_joint_states":[0.]*5, "head_joint_states":[0.]*3,
                  "checker":"SECRET_CHECKER", "end_pose":{"truth":"SECRET_POSE"}},
        "images":images or {}, "history":{"prior":"SECRET_MEMORY"}, "seed":666,
        "task_path":"SECRET_PATH", "segments":["SECRET_SEGMENTS"]}}, use_bin_type=True)


def snap(t=1, **kw):
    return Snapshot.capture(decode_request(payload(t, **kw)))


def camera(t="capture-1", x=0., depth_id=None):
    T = np.eye(4); T[0,3] = x
    cal = {"available":True, "snapshot_id":t, "width":2,"height":2,"fx":1.,"fy":1.,"cx":0.,"cy":0.,
           "model":"pinhole","frame":"base_link","units":"m","optical_to_frame":T.tolist(),
           "depth_kind":"distance_to_image_plane","depth_scale_m":.001,"rgb_depth_aligned":True,"distortion":[0.]*8}
    return {"head":{"encoding":"JPEG","image_data":b"fake-jpeg","width":2,"height":2,"snapshot_id":t,"calibration":cal},
            "head_depth":{"encoding":"RAW_UINT16","image_data":np.full((2,2),1000,dtype='<u2').tobytes(),"width":2,"height":2,"snapshot_id":depth_id or t}}


class ScriptedActor:
    """Exercises the exact blocking motion-tool/transport path without an LLM."""
    created = []
    def __init__(self, root, control):
        self.control=control; self.thread=None; self.reports=[]; self.closed=False
        self.created.append(self)
    def start_episode(self):
        def work():
            try:
                self.reports.append(self.control.command({"op":"joints","side":"right","values":[.1]*7,"horizon":4}))
                self.reports.append(self.control.command({"op":"wait","horizon":2}))
            except EpisodeClosed:
                pass
            finally:
                self.control.finish()
        self.thread=threading.Thread(target=work,daemon=True);self.thread.start()
    def close(self):
        self.closed=True;self.control.close()
        if self.thread:self.thread.join(1)


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models={s:G2Kinematics(side=s) for s in ('left','right')}
        LOCAL_RUN.mkdir(exist_ok=True)
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='cpu-tests-',dir=LOCAL_RUN)
        self.addCleanup(self.tmp.cleanup)
    def test_full_seven_dof_jacobian_matches_finite_difference(self):
        for k in self.models.values():
            q=(k.lower+k.upper)/2+np.array([.1,-.2,.1,-.1,.1,.1,-.1]); waist=[.05]*5
            J=k.jacobian(q,waist); T=k.fk(q,waist)[0]
            self.assertEqual(J.shape,(6,7))
            for i in range(7):
                qp=q.copy();qp[i]+=1e-6;Tp=k.fk(qp,waist)[0]
                measured=np.r_[(Tp[:3,3]-T[:3,3])/1e-6,rotation_log(Tp[:3,:3]@T[:3,:3].T)/1e-6]
                np.testing.assert_allclose(J[:,i],measured,atol=2e-6)
    def test_full_pose_ik_nontrivial_goal_and_limits(self):
        for k in self.models.values():
            q=(k.lower+k.upper)/2; goal=q+np.array([.1,-.05,.04,-.06,.03,.02,-.08]); waist=[.05]*5
            T=k.fk(goal,waist)[0]; result,ok=k.solve(T[:3,3],q,waist,T[:3,:3]);self.assertTrue(ok)
            self.assertLess(np.linalg.norm(k.fk(result,waist)[0][:3,3]-T[:3,3]),.001)
            self.assertTrue(np.all(result>=k.lower) and np.all(result<=k.upper))
            _,ok=k.solve([100,100,100],q,waist,iterations=8);self.assertFalse(ok)
    def test_current_waist_changes_pose(self):
        k=self.models['right'];q=(k.lower+k.upper)/2
        self.assertGreater(np.linalg.norm(k.fk(q,[0]*5)[0]-k.fk(q,[.1]*5)[0]),.1)
    def test_snapshot_immutable_and_filters_private_metadata(self):
        obs=decode_request(payload(images=camera()));s=Snapshot.capture(obs)
        obs.raw['states']['arm_joint_states'][0]=123
        obs.images['head'].calibration['fx']=44
        self.assertEqual(s.joints[0],0.)
        self.assertEqual(json.loads(s.cameras[0].calibration_json)['fx'],1.)
        self.assertNotIn('SECRET',json.dumps(s.state()))
        self.assertNotIn('hidden_task_name',json.dumps(s.state()))
        with self.assertRaises(dataclasses.FrozenInstanceError):s.joints=(1,)
    def test_current_calibration_and_matching_depth(self):
        a=snap(images=camera(x=0.));b=snap(2,images=camera('capture-2',x=2.))
        np.testing.assert_allclose(a.camera('head').locate([0,0])['xyz'],[0,0,1])
        np.testing.assert_allclose(b.camera('head').locate([0,0])['xyz'],[2,0,1])
        with self.assertRaisesRegex(ValueError,'IDs'):
            snap(images=camera(depth_id='stale')).camera('head').locate([0,0])
    def test_missing_depth_or_invalid_calibration_is_unknown(self):
        im=camera();del im['head_depth']
        with self.assertRaisesRegex(ValueError,'unknown'):snap(images=im).camera('head').locate([0,0])
        im=camera();im['head']['calibration']['fx']=0
        with self.assertRaises(ValueError):snap(images=im).camera('head').locate([0,0])
    def test_finite_states_and_widths_required(self):
        for kw in ({'q':[float('nan')]*14},{'grip':[float('inf'),0.]},{'grip':[0.]},{'q':[0.]*12}):
            with self.assertRaises(ValueError):snap(**kw)
    def report(self, initial, target, actual):
        f=ObservationFeedback();f.dispatch(snap(q=initial),target,[0,0]);return f.observe(snap(2,q=actual))
    def test_hold_is_real_settled_and_no_grasp_claim(self):
        r=self.report([0.]*14,[0.]*14,[0.]*14)
        self.assertEqual(r.status,'reached');self.assertIn('real_settled',r.evidence)
        self.assertEqual((r.grasp,r.contact,r.task_success),('unknown',)*3)
    def test_blocked_and_slip_hypotheses_remain_unknown(self):
        r=self.report([0.]*14,[.3]*14,[0.]*14)
        self.assertEqual(r.status,'unchanged');self.assertEqual(r.contact,'unknown')
        r=self.report([0.]*14,[.3]*14,[.1]*14)
        self.assertEqual(r.status,'target_not_reached');self.assertEqual(r.grasp,'unknown')
        r=self.report([0.]*14,[0.]*14,[.1]*14)
        self.assertEqual(r.status,'target_not_reached');self.assertNotIn('slip',r.evidence)
    def test_stale_or_opaque_id_change_cannot_confirm_motion(self):
        f=ObservationFeedback();f.dispatch(snap(3),[.1]*14,[0,0])
        for t in (2,3):self.assertEqual(f.observe(snap(t,q=[.1]*14)).status,'unknown')
        self.assertIsNotNone(f.pending)
        self.assertEqual(f.observe(snap(4,q=[.1]*14)).status,'reached')
        a=dataclasses.replace(snap(images=camera()),timestamp=None)
        b=dataclasses.replace(snap(2,images=camera('different')),timestamp=None)
        self.assertFalse(b.after(a))
    def test_plan_rejects_silent_truncation(self):
        c=EpisodeControl(snap(),self.models,lambda r:None)
        with self.assertRaisesRegex(ValueError,'exceeds bounded horizon'):
            c.plan({'op':'joints','side':'right','values':[1.]*7,'horizon':4})
        chunk=c.plan({'op':'joints','side':'right','values':[.1]*7,'horizon':4})
        self.assertEqual(validate_result(chunk),4)
        self.assertLessEqual(np.max(np.abs(np.diff(np.vstack(([0.]*7,chunk['right_arm']['values'])),axis=0))),.02500001)
    def agent(self):
        a=Season1Agent(output_root=self.tmp.name,actor_factory=ScriptedActor,max_wait_s=20)
        self.addCleanup(a.on_drain);self.addCleanup(a._executor.shutdown,False)
        return a
    def test_actual_transport_motion_reconnect_and_terminal(self):
        a=self.agent();first=msgpack.unpackb(a.handle('first',payload()),raw=False)['result']
        self.assertEqual(first['right_arm']['values'][-1],[.1]*7)
        ep=a._sessions['first'].episodes[-1];actor=ep.meta['actor']
        self.assertEqual(actor.reports,[])
        a.on_session_close('first')
        q=[0.]*7+[.1]*7
        reply=msgpack.unpackb(a.handle('reconnect',payload(2,q=q)),raw=False)['result']
        self.assertIs(a._sessions['reconnect'].episodes[-1],ep)
        self.assertEqual(actor.reports[0]['report']['status'],'reached')
        self.assertEqual(reply['right_arm']['values'][-1],[.1]*7)
        a.handle('reconnect',payload(3,q=q,done=True))
        self.assertTrue(actor.closed);self.assertTrue(ep.terminal_seen);self.assertEqual(ep.meta,{})
    def test_episode_change_resets_actor_memory(self):
        a=self.agent();a.handle('s',payload());old=a._sessions['s'].episodes[-1].meta['actor']
        a.handle('s',payload(2,episode=1))
        new=a._sessions['s'].episodes[-1].meta['actor']
        self.assertIsNot(old,new);self.assertTrue(old.closed);self.assertEqual(new.reports,[])
    def test_wrong_embodiment_rejected_without_hold_fallback(self):
        a=self.agent();p=msgpack.unpackb(payload(),raw=False);p['params']['robot_type']='arx_sim'
        with self.assertRaisesRegex(ValueError,'requires'):a.handle('s',msgpack.packb(p,use_bin_type=True))
        self.assertEqual(a.totals['dispatches'],0)
    def test_restricted_runtime_rejects_shell_and_private_paths(self):
        c=EpisodeControl(snap(),self.models,lambda r:None)
        actor=FreehandActor(Path(self.tmp.name)/'runtime',c,connection=('https://unused.invalid/v1',['unused-test-token']))
        self.addCleanup(actor.close)
        for text in ('cat /etc/passwd','{"op":"read","path":"third_party/task.json"}','{"op":"observe","path":"../season1_eval/manifest.json"}'):
            result=json.loads(actor.tool_bash({'command':text},1));self.assertIn('error',result)
        result=json.loads(actor.tool_bash({'command':'{"op":"observe"}'},1))
        self.assertNotIn('SECRET',json.dumps(result))
        self.assertEqual(actor.cfg['model'],'gpt-6.2-astra')
    def test_planning_exhaustion_no_action_not_counted(self):
        a=self.agent()
        a.handle('s',payload())
        q=[0.]*7+[.1]*7
        a.handle('s',payload(2,q=q))
        ep=a._sessions['s'].episodes[-1]
        reply=msgpack.unpackb(a.handle('s',payload(3,q=q)),raw=False)['result']
        self.assertEqual(set(reply),{'episode_done','agent2act'})
        self.assertIs(reply['agent2act']['action_issued'],False)
        self.assertEqual(reply['agent2act']['status'],'planning_exhausted')
        self.assertEqual(ep.dispatches,2)
        self.assertEqual(a.totals['dispatches'],2)
        a.handle('s',payload(4,q=q,done=True))
        self.assertTrue(ep.terminal_seen)

    def test_wall_expiry_cancels_blocked_tool(self):
        c=EpisodeControl(snap(),self.models,lambda r:None)
        actor=FreehandActor(Path(self.tmp.name)/'runtime',c,connection=('https://unused.invalid/v1',['unused-test-token']))
        self.addCleanup(actor.close)
        errors=[]
        def work():
            try:c.command({'op':'wait','horizon':1})
            except EpisodeClosed:errors.append('closed')
        thread=threading.Thread(target=work,daemon=True);thread.start()
        c.take_chunk(timeout=1)
        actor.expire();thread.join(1)
        self.assertFalse(thread.is_alive());self.assertEqual(errors,['closed'])
        self.assertTrue(actor._cancel.is_set())
        self.assertEqual(c.take_chunk()['agent2act']['status'],'planning_exhausted')

    def test_output_boundary(self):
        with self.assertRaisesRegex(ValueError,'local_run'):Season1Agent(output_root='/tmp/forbidden')


if __name__ == '__main__':unittest.main()
