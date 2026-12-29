import datetime,importlib.util,json,os,subprocess,sys
from pathlib import Path
import pytest
SPEC=importlib.util.spec_from_file_location("experimental",Path(__file__).parents[1]/"scripts/experimental_dex_eval.py")
runner=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(runner)

def test_timestamp_collision_and_identity(tmp_path):
 tz=datetime.timezone(datetime.timedelta(hours=8),"UTC+08")
 first=datetime.datetime(2026,12,15,22,0,0,tzinfo=tz)
 old=tmp_path/"take_the_scissors_20261215_220000";old.mkdir();(old/"keep").write_text("preserve")
 ticks=iter([first,first+datetime.timedelta(seconds=1)])
 result=runner.create_run_directory(tmp_path,"take_the_scissors","internal-uuid",clock=lambda:next(ticks),wait=lambda _:None)
 assert result.name=="take_the_scissors_20261215_220001"
 metadata=json.loads((result/"run_metadata.json").read_text())
 assert metadata["run_id"]=="internal-uuid" and metadata["utc_offset_seconds"]==28800
 assert (old/"keep").read_text()=="preserve"

def test_collision_exhaustion_and_invalid_name(tmp_path):
 now=datetime.datetime.now().astimezone()
 runner.create_run_directory(tmp_path,"task","one",clock=lambda:now)
 with pytest.raises(RuntimeError,match="collision"):
  runner.create_run_directory(tmp_path,"task","two",clock=lambda:now,wait=lambda _:None)
 with pytest.raises(ValueError):runner.create_run_directory(tmp_path,"../escape","x")

PROBE="import fcntl,sys; f=open(sys.argv[1],'a+'); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)"
def probe(path):return subprocess.run([sys.executable,"-c",PROBE,str(path)],capture_output=True).returncode

def test_lock_contends_across_process_and_releases(tmp_path):
 path=tmp_path/"serial.lock"
 with runner.serial_lock(path):
  assert probe(path)!=0
 assert probe(path)==0
 assert path.exists()

def test_inherited_child_keeps_lock_after_parent_scope(tmp_path):
 path=tmp_path/"serial.lock"
 with runner.serial_lock(path) as fd:
  child=subprocess.Popen([sys.executable,"-c","import sys;sys.stdin.read()"],stdin=subprocess.PIPE,pass_fds=(fd,))
 try:
  assert probe(path)!=0
 finally:
  child.communicate(timeout=5)
 assert probe(path)==0

def test_entry_locks_before_any_runtime_work(tmp_path,monkeypatch):
 monkeypatch.setattr(runner,"ROOT",tmp_path)
 calls=[]
 def run(fd):
  calls.append(fd)
  assert probe(tmp_path/"local_run/season2_dexmanip_eval/.serial.lock")!=0
  return 7
 monkeypatch.setattr(runner,"run_serial",run)
 assert runner.main()==7 and len(calls)==1

class FakeProcess:
 def __init__(self,codes):self.codes=iter(codes);self.code=None;self.pid=99999999
 def poll(self):
  self.code=next(self.codes,self.code)
  return self.code

def test_startup_exit_and_timeout(tmp_path):
 life=runner.Lifecycle(tmp_path,'test')
 with pytest.raises(ChildProcessError,match='before valid payload: 7'):
  runner.wait_payload(FakeProcess([7]),tmp_path,life)
 ticks=iter([0,600])
 with pytest.raises(TimeoutError,match='600'):
  runner.wait_payload(FakeProcess([None]),tmp_path,life,clock=lambda:next(ticks),sleep=lambda _:None)

def test_actor_exit_and_timeout(tmp_path):
 life=runner.Lifecycle(tmp_path,'test')
 with pytest.raises(ChildProcessError,match='actor exited'):
  runner.wait_actor(FakeProcess([None]),FakeProcess([2]),life)
 ticks=iter([0,1500])
 with pytest.raises(TimeoutError,match='1500'):
  runner.wait_actor(FakeProcess([None]),FakeProcess([None]),life,clock=lambda:next(ticks),sleep=lambda _:None)

def test_voluntary_no_action_finish_waits_for_simulator(tmp_path):
 life=runner.Lifecycle(tmp_path,'test')
 actor=tmp_path/'actor';actor.mkdir()
 (actor/'events.jsonl').write_text(json.dumps({'event':'actor_finished','status':'replied','summary':'blocked'})+'\n')
 runner.wait_actor(FakeProcess([None,0]),FakeProcess([0]),life,sleep=lambda _:None)
 assert life.state['phase']=='waiting_simulator_completion'
 assert life.actor_finished['status']=='replied'

def test_terminal_precedes_cleanup_and_survives_cleanup_failure(tmp_path,monkeypatch):
 life=runner.Lifecycle(tmp_path,'test')
 def terminate(process):
  state=json.loads((tmp_path/'runtime_diagnosis.json').read_text())
  assert state['phase']=='terminal' and state['runner_alive'] is False
  assert state['cleanup']['status']=='in_progress'
  assert json.loads((tmp_path/'result.json').read_text())['status']=='failed'
  raise RuntimeError('cleanup test')
 monkeypatch.setattr(runner.s1,'terminate',terminate)
 def gone(*args):raise ProcessLookupError()
 monkeypatch.setattr(runner.os,'killpg',gone)
 life.terminal({'status':'failed'},[FakeProcess([0])],[])
 state=json.loads((tmp_path/'runtime_diagnosis.json').read_text())
 assert state['cleanup']['status']=='failed'
 assert state['cleanup']['errors'][0]['error']=='cleanup test'
 assert not state['runner_alive']

def test_partial_event_and_feedback_phase(tmp_path):
 life=runner.Lifecycle(tmp_path,'test');actor=tmp_path/'actor';actor.mkdir()
 path=actor/'events.jsonl'
 row=json.dumps({'event':'control_transition','phase':'prediction_pending'})
 path.write_text(row)
 life.refresh();assert life.state['phase']=='startup'
 with path.open('a') as f:f.write('\n')
 life.refresh();assert life.state['phase']=='action_awaiting_feedback'
 progress=life.state['last_progress_unix_s']
 life.refresh();assert life.state['last_progress_unix_s']==progress
 with path.open('a') as f:f.write(json.dumps({'event':'control_transition','phase':'feedback_committed'})+'\n')
 life.refresh();assert life.state['phase']=='waiting_actor'


@pytest.mark.parametrize("status", ["aborted_invalid_state", "transport_failure", "output_contract_error"])
def test_real_sentinels_abort_cleanup_and_next_serial_run(tmp_path,status):
 import time
 lock=tmp_path/'serial.lock'
 script=r"""import json, pathlib, signal, sys, time
root=pathlib.Path(sys.argv[1]); role=sys.argv[2]; status=sys.argv[3]
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
(root/(role+'.ready')).touch()
if role=='actor':
 event=({'event':'transport_termination','status':'aborted','reason':status} if status=='transport_failure' else {'event':'actor_finished','status':status,'summary':'invalid_measured_state'})
 with (root/'actor'/'events.jsonl').open('w') as f:
  f.write(json.dumps(event)+'\n'); f.flush()
 try: raise RuntimeError('synthetic transport handler failure')
 except RuntimeError: (root/'handler_error').write_text('RuntimeError')
time.sleep(30)
"""
 for index in range(2):
  directory=tmp_path/str(index);(directory/'actor').mkdir(parents=True)
  life=runner.Lifecycle(directory,str(index));processes=[]
  with runner.serial_lock(lock) as fd:
   try:
    for role in ('simulator','actor'):
     processes.append(subprocess.Popen([sys.executable,'-c',script,str(directory),role,status],start_new_session=True,pass_fds=(fd,)))
    deadline=time.monotonic()+5
    while not all((directory/name).exists() for name in ('simulator.ready','handler_error')):
     assert time.monotonic()<deadline
     time.sleep(.01)
    assert probe(lock)!=0
    start=time.monotonic()
    with pytest.raises(runner.ActorTerminalError) as caught:
     runner.wait_actor(*processes,life)
    assert time.monotonic()-start<1
    assert all(p.poll() is None for p in processes)
    assert life.state['phase']=='actor_aborted'
    result={'status':caught.value.status,'strategy_score':None}
   finally:
    life.terminal(locals().get('result',{'status':'failed'}),processes,[])
   state=json.loads((directory/'runtime_diagnosis.json').read_text())
   assert state['result']==json.loads((directory/'result.json').read_text())
   assert state['phase']=='terminal' and not state['runner_alive']
   assert state['cleanup']['status']=='completed'
   assert state['cleanup']['owned_process_groups_remaining']==[]
  assert probe(lock)==0


def test_abort_beats_simulator_success_and_later_completion(tmp_path):
 (tmp_path/'actor').mkdir()
 (tmp_path/'actor'/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in [
  {'event':'actor_finished','status':'aborted_invalid_state'},
  {'event':'transport_termination','status':'aborted','reason':'transport_failure'},
  {'event':'actor_finished','status':'replied'},
  {'event':'control_transition','phase':'finished'}]))
 life=runner.Lifecycle(tmp_path,'race')
 with pytest.raises(runner.ActorTerminalError) as error:
  runner.wait_actor(FakeProcess([0]),FakeProcess([0]),life)
 assert error.value.status=='aborted_invalid_state'
 assert life.state['phase']=='actor_aborted'


def test_actor_terminal_flushed_during_poll(tmp_path):
 (tmp_path/'actor').mkdir()
 life=runner.Lifecycle(tmp_path,'race')
 class FlushingActor(FakeProcess):
  def poll(self):
   (tmp_path/'actor/events.jsonl').write_text(json.dumps({'event':'actor_finished','status':'aborted_invalid_state'})+'\n')
   return 0
 with pytest.raises(runner.ActorTerminalError,match='aborted_invalid_state'):
  runner.wait_actor(FakeProcess([0]),FlushingActor([0]),life)


def test_non_object_and_partial_final_events(tmp_path):
 (tmp_path/'actor').mkdir()
 (tmp_path/'actor/events.jsonl').write_text('null\n[]\ninvalid\n'+json.dumps({'event':'actor_finished','status':'replied'})+'\n{"event":')
 life=runner.Lifecycle(tmp_path,'partial')
 runner.wait_actor(FakeProcess([0]),FakeProcess([0]),life)
 assert life.actor_finished['status']=='replied'


@pytest.mark.parametrize('artifact',['runtime_diagnosis.json','result.json'])
def test_publication_failure_cleans_children_and_next_serial_start(tmp_path,monkeypatch,artifact):
 lock=tmp_path/'serial.lock'
 original=runner.atomic_json
 for index in range(2):
  directory=tmp_path/str(index);directory.mkdir()
  life=runner.Lifecycle(directory,str(index))
  failed=[]
  def write(path,value):
   if index==0 and Path(path).name==artifact and not failed:
    failed.append(True)
    raise OSError('injected publication failure')
   original(path,value)
  with runner.serial_lock(lock) as fd:
   child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'],start_new_session=True,pass_fds=(fd,),stderr=subprocess.DEVNULL)
   result={'status':'completed'}
   with monkeypatch.context() as patch:
    patch.setattr(runner,'atomic_json',write)
    life.terminal(result,[child],[])
   assert child.poll() is not None
   state=json.loads((directory/'runtime_diagnosis.json').read_text())
   assert state['result']==json.loads((directory/'result.json').read_text())
   assert result['status']==('failed' if index==0 else 'completed')
   assert state['cleanup']['owned_process_groups_remaining']==[]
  assert probe(lock)==0


@pytest.mark.parametrize('cancel_signal',['SIGINT','SIGTERM'])
def test_run_serial_cancellation_and_cleanup_signal_guard(tmp_path,cancel_signal):
 script=r"""
import importlib.util,json,os,pathlib,signal,sys,types
spec=importlib.util.spec_from_file_location('runner',sys.argv[1]);r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
root=pathlib.Path(sys.argv[2]);r.ROOT=root
row={'config_name':'test','sub_task_name':'task'}
os.environ['DEX_CONFIG']='test'
r.load_manifest=lambda:{'entries':[row]}
r.verify_sources=lambda *a:None
source=root/'third_party/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark/benchmark'
source.mkdir(parents=True);(source/'task_benchmark.py').write_text('stub')
import season1_eval.adapter
season1_eval.adapter.adapted_method=lambda *a:None
r.subprocess.check_output=lambda *a,**kw:'0,0'
def create(*a):
 directory=root/'run';directory.mkdir();return directory
r.create_run_directory=create
import shutil
def cancel(*a,**kw):os.kill(os.getpid(),getattr(signal,sys.argv[3]))
shutil.copy2=cancel
original=r.Lifecycle.terminal
def terminal(self,*args):
 os.kill(os.getpid(),signal.SIGINT)
 os.kill(os.getpid(),signal.SIGTERM)
 return original(self,*args)
r.Lifecycle.terminal=terminal
assert r.main()==1
result=json.loads((root/'run/result.json').read_text())
assert result['failure_kind']=='interrupted'
assert result==json.loads((root/'run/runtime_diagnosis.json').read_text())['result']
with r.serial_lock(root/'local_run/season2_dexmanip_eval/.serial.lock'):pass
"""
 completed=subprocess.run([sys.executable,'-c',script,str(Path(runner.__file__)),str(tmp_path),cancel_signal],capture_output=True,text=True,timeout=10)
 assert completed.returncode==0,completed.stderr


def test_solver_style_descendant_cleanup_releases_next_start(tmp_path):
 import signal,time
 lock=tmp_path/'serial.lock'
 script=r"""
import os,pathlib,signal,subprocess,sys,time
root=pathlib.Path(sys.argv[1]);fd=int(sys.argv[2])
child=subprocess.Popen([sys.executable,'-c',"import signal,time;signal.signal(signal.SIGINT,signal.SIG_IGN);time.sleep(30)"],pass_fds=(fd,))
def stop(*args):
 child.terminate();child.wait(timeout=3);sys.exit(0)
signal.signal(signal.SIGINT,stop)
(root/'descendant.pid').write_text(str(child.pid))
time.sleep(30)
"""
 with runner.serial_lock(lock) as fd:
  process=subprocess.Popen([sys.executable,'-c',script,str(tmp_path),str(fd)],start_new_session=True,pass_fds=(fd,))
  life=runner.Lifecycle(tmp_path,'descendant')
  try:
   deadline=time.monotonic()+5
   while not (tmp_path/'descendant.pid').exists():
    assert time.monotonic()<deadline
    time.sleep(.01)
   descendant=int((tmp_path/'descendant.pid').read_text())
   assert os.getpgid(descendant)==process.pid
   assert probe(lock)!=0
  finally:life.terminal({'status':'failed'},[process],[])
  with pytest.raises(ProcessLookupError):os.kill(descendant,0)
  assert life.state['cleanup']['status']=='completed'
 assert probe(lock)==0
 with runner.serial_lock(lock):pass
