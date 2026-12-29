#!/usr/bin/env python3
"""One exploratory Wuji episode, model gated on validated native observation."""
import importlib.util,json,os,signal,subprocess,sys,time,uuid
import contextlib,datetime,fcntl,re
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parent
sys.path.insert(0,str(HERE))
from season2_eval.core import load_manifest,verify_sources,parse_directory
spec=importlib.util.spec_from_file_location('s1runner',HERE/'scripts/season1_eval.py')
s1=importlib.util.module_from_spec(spec);spec.loader.exec_module(s1)


@contextlib.contextmanager
def serial_lock(path):
 """Nonblocking process lock, inherited by children until their cleanup.

 Never unlink the lock file or explicitly unlock the shared open description:
 surviving children keep the lease even if the runner exits unexpectedly.
 """
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 fd=os.open(path,os.O_RDWR|os.O_CREAT,0o600)
 try:
  try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:raise RuntimeError('another experimental evaluation still owns the serial lock') from None
  os.ftruncate(fd,0);os.write(fd,json.dumps({'runner_pid':os.getpid()}).encode())
  yield fd
 finally:os.close(fd)

def create_run_directory(root,task_name,run_id,clock=None,wait=time.sleep):
 """Atomically allocate task_localtimestamp; retry real clock on collision."""
 if not re.fullmatch(r'[A-Za-z0-9_-]+',task_name):raise ValueError('invalid task name')
 root=Path(root);root.mkdir(parents=True,exist_ok=True)
 clock=clock or (lambda:datetime.datetime.now().astimezone())
 for attempt in range(100):
  now=clock()
  if now.utcoffset() is None:raise ValueError('creation clock must have timezone')
  directory=root/(task_name+'_'+now.strftime('%Y%m%d_%H%M%S'))
  try:directory.mkdir(exist_ok=False)
  except FileExistsError:
   wait(.1);continue
  (directory/'run_metadata.json').write_text(json.dumps({
   'run_id':run_id,'task_name':task_name,'created_at_local':now.isoformat(),
   'timezone_name':now.tzname(),'utc_offset_seconds':int(now.utcoffset().total_seconds()),
   'directory_naming':'task_name_YYYYMMDD_HHMMSS',
   'collision_policy':'retry current local clock; never overwrite or suffix; fail after 100 collisions'
  },indent=2))
  return directory
 raise RuntimeError('timestamp directory collision retry budget exhausted')

def atomic_json(path, value):
 """Readers see either the old complete document or the new complete document."""
 path=Path(path); temporary=path.with_name(path.name+'.tmp')
 temporary.write_text(json.dumps(value,indent=2))
 os.replace(temporary,path)

class ActorTerminalError(ChildProcessError):
 def __init__(self,status,summary):
  self.status=status;self.summary=summary
  super().__init__('actor terminal abnormality '+status+': '+summary)

class Lifecycle:
 def __init__(self,directory,run_id):
  self.directory=Path(directory);self.offsets={};self.actor_finished=None;self.actor_abort=None

  now=time.time()
  self.state=dict(run_id=run_id,runner_pid=os.getpid(),runner_alive=True,
   phase='startup',phase_since_unix_s=now,last_progress_unix_s=now,
   startup_budget_s=600,actor_budget_s=1500,cleanup={'status':'not_started'})
  self.write()
 def actor_terminal(self):
  """Technical actor aborts are terminal; only voluntary replies await the simulator."""
  event=self.actor_finished
  if not event:return None
  status=str(event.get('status',''))
  if status != 'replied':
   return ActorTerminalError(status,str(event.get('summary','actor failure')))
  return None

 def write(self):
  self.state['checked_unix_s']=time.time()
  atomic_json(self.directory/'runtime_diagnosis.json',self.state)
 def phase(self,name,evidence=None):
  if self.state['phase']!=name:
   self.state.update(phase=name,phase_since_unix_s=time.time())
  if evidence is not None:
   self.state.update(last_progress_unix_s=time.time(),evidence=evidence)
 def refresh(self):
  # Only complete event records are consumed; a concurrent partial line is retried.
  for path in sorted((self.directory/'actor').rglob('events.jsonl')):
   with path.open() as stream:
    stream.seek(self.offsets.get(path,0))
    while True:
     line=stream.readline()
     if not line or not line.endswith('\n'):break
     self.offsets[path]=stream.tell()
     try:event=json.loads(line)
     except ValueError:continue
     self.state['last_progress_unix_s']=time.time()
     if not isinstance(event,dict):continue
     kind=event.get('event');phase=event.get('phase')
     if kind=='actor_finished':
      self.actor_finished=event
      self.actor_abort=self.actor_abort or self.actor_terminal()
      self.phase('actor_aborted' if self.actor_abort else 'waiting_simulator_completion','actor_finished')
     elif kind in {'actor_termination','transport_termination'} and event.get('status')=='aborted':
      self.actor_abort=self.actor_abort or ActorTerminalError(str(event.get('reason','transport_failure')),'technical termination')
      self.phase('actor_aborted',kind)
     elif kind=='control_transition' and not self.actor_finished and not self.actor_abort:
      mapped={'feedback_wait_start':'action_awaiting_feedback',
       'prediction_pending':'action_awaiting_feedback','feedback_committed':'waiting_actor',
       'command_wait_start':'waiting_actor'}.get(phase)
      if mapped:self.phase(mapped,'control_transition:'+phase)
  self.write()
 def terminal(self,result,processes,logs):
  self.phase('terminal','runner_finalized')
  self.state.update(runner_alive=False,result=dict(result),cleanup={'status':'in_progress'})
  # Publish terminal diagnosis BEFORE result and before potentially slow cleanup.
  errors=[]
  for publish in (self.write,lambda:atomic_json(self.directory/'result.json',result)):
   try:publish()
   except Exception as error:errors.append({'publication_error':str(error)})
  for process in reversed(processes):
   try:s1.terminate(process)
   except BaseException as error:errors.append({'pid':process.pid,'error':str(error)})
  for log in logs:
   try:log.close()
   except Exception as error:errors.append({'log':str(log),'error':str(error)})
  remaining=[]
  for process in processes:
   try:os.killpg(process.pid,0)
   except ProcessLookupError:continue
   except OSError as error:errors.append({'pid':process.pid,'error':str(error)})
   remaining.append(process.pid)
  self.state['cleanup']={'status':'failed' if errors or remaining else 'completed',
   'errors':errors,'owned_process_groups_remaining':remaining,'finished_unix_s':time.time()}
  if errors or remaining:
   result['cleanup_failed']=True
   if result.get('status')=='completed':
    result.update(status='failed',failure_kind='cleanup_failed',strategy_score=None,task_outcome='unknown')
   self.state['result']=dict(result)
  # Cleanup must run even when terminal artifacts cannot be written.
  try:atomic_json(self.directory/'result.json',result)
  finally:self.write()

def wait_payload(sim,directory,lifecycle,clock=time.monotonic,sleep=time.sleep):
 start=clock();lifecycle.phase('waiting_payload','simulator_started')
 while True:
  code=sim.poll()
  if code is not None:raise ChildProcessError('simulator exited before valid payload: '+str(code))
  if (directory/'payload_ready.msgpack').exists():return
  lifecycle.refresh()
  if clock()-start>=600:raise TimeoutError('startup exceeded 600 seconds')
  sleep(.2)

def wait_actor(sim,actor,lifecycle,clock=time.monotonic,sleep=time.sleep):
 start=clock();lifecycle.phase('waiting_actor','actor_started')
 while True:
  lifecycle.refresh()
  if lifecycle.actor_abort:raise lifecycle.actor_abort
  actor_code=actor.poll()
  if actor_code is not None:
   # The actor may flush its terminal event between refresh and poll.
   lifecycle.refresh()
   if lifecycle.actor_abort:raise lifecycle.actor_abort
  if actor_code is not None and (actor_code!=0 or not lifecycle.actor_finished):
   raise ChildProcessError('actor exited before simulator completion: '+str(actor_code))
  code=sim.poll()
  if code is not None:
   if code:raise ChildProcessError('simulator exit '+str(code))
   return
  # A voluntary finish is evidence of completion of planning, not a deadlock.
  # Give the simulator the remainder of the existing independent actor budget.
  if clock()-start>=1500:raise TimeoutError('actor exceeded independent 1500-second budget')
  sleep(.2)

def main():
 with serial_lock(ROOT/'local_run/season2_dexmanip_eval/.serial.lock') as lock_fd:
  return run_serial(lock_fd)

def run_serial(lock_fd):
 target=os.environ.get('DEX_CONFIG','g2crsbwuji_dexmanip_take_the_book')
 row=next(r for r in load_manifest()['entries'] if r['config_name']==target)
 source=ROOT/'third_party/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark'
 verify_sources(source,[row])
 from season1_eval.adapter import adapted_method
 adapted_method((source/'benchmark/task_benchmark.py').read_text())
 gpu_id=int(os.environ.get('DEX_GPU','6'))
 gpu=subprocess.check_output(['nvidia-smi','--id='+str(gpu_id),'--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 used,util=map(int,gpu.strip().split(','))
 if used>1024 or util:raise RuntimeError(f'GPU{gpu_id} occupied')
 run_id=uuid.uuid4().hex
 directory=create_run_directory(ROOT/'local_run/season2_dexmanip_eval',row['sub_task_name'],run_id)
 processes=[];logs=[];result={'run_id':run_id,'status':'failed','official_equivalent':False,'startup_budget_s':600,'actor_budget_s':1500,'wrist_metric_calibration':'unavailable; RGB only'}
 lifecycle=Lifecycle(directory,run_id)
 def interrupted(*args):raise InterruptedError('termination requested')
 previous={sig:signal.signal(sig,interrupted) for sig in (signal.SIGTERM,signal.SIGINT)}
 try:
  (directory/'selection.json').write_text(json.dumps(row,indent=2))
  compat=ROOT/'local_run/runtime_compat'
  import shutil,hashlib
  isolated=directory/'runtime_compat';isolated.mkdir()
  (isolated/'site').symlink_to(compat/'site',target_is_directory=True)
  shutil.copy2(compat/'capture_hook.py',isolated/'capture_hook.py')
  solver=isolated/'solver_work';solver.mkdir();shutil.copytree(compat/'solver_work/proxy',solver/'proxy')
  shutil.copy2(compat/'solver_work/ik_sidecar_server.py',solver/'ik_sidecar_server.py')
  (solver/'site_cp312').symlink_to(compat/'solver_work/site_cp312',target_is_directory=True)
  config=isolated/'benchmark_config';config.mkdir();(config/'llm_task').mkdir()
  original=source/'benchmark/config'
  for item in original.iterdir():
   if item.name!='llm_task':(config/item.name).symlink_to(item,target_is_directory=item.is_dir())
  selected=row['sub_task_name']
  shutil.copytree(original/'llm_task'/selected,config/'llm_task'/selected)
  changes=[]
  for file in (config/'llm_task'/selected).rglob('*.usda'):
   before=file.read_bytes();file.write_text(before.decode().replace('/geniesim_assets/',str(ROOT/'local_run/assets/season1-season2')+'/'))
   changes.append({'path':str(file),'baseline':hashlib.sha256(before).hexdigest(),'patched':hashlib.sha256(file.read_bytes()).hexdigest()})
  (directory/'compatibility.json').write_text(json.dumps({'relocations':changes,'gpu':gpu_id,'port':os.environ.get('DEX_PORT','8999'),'boot_hash':hashlib.sha256((compat/'boot_task.py').read_bytes()).hexdigest()},indent=2))
  (isolated/'tmp').mkdir()
  env=os.environ.copy()
  env.update(DEX_PORT=os.environ.get('DEX_PORT','8999'),DEX_GPU=str(gpu_id),DEX_RUN_DIR=str(directory),DEX_COMPAT_ROOT=str(directory/'runtime_compat'),DEX_RUN_ID=run_id,DEX_SELECTION=str(directory/'selection.json'),GENIESIM_BENCHMARK_OUTPUT_ROOT=str(directory/'benchmark_output'),PYTHONPATH='/isaac-sim/exts/isaacsim.ros2.bridge/humble/rclpy',ROS_DISTRO='humble',RMW_IMPLEMENTATION='rmw_fastrtps_cpp',PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME=str(isolated/'cache'),CUDA_CACHE_PATH=str(isolated/'cuda_cache'),TMPDIR=str(isolated/'tmp'),LLM_MODEL='gpt-6.2-astra')
  env['LD_LIBRARY_PATH']='/isaac-sim/exts/isaacsim.ros2.bridge/humble/lib:'+env.get('LD_LIBRARY_PATH','')
  cmd=['/isaac-sim/python.sh',str(compat/'boot_task.py'),'--config',str(source/'config'/ (row['config_name']+'.yaml')),'--benchmark.instance_ids','0','--benchmark.num_episode','1','--app.headless','true','--benchmark.infer_host','127.0.0.1:'+os.environ.get('DEX_PORT','8999')]
  print('RUN_DIR',directory,flush=True)
  log=(directory/'simulator.log').open('w');logs.append(log)
  sim=subprocess.Popen(cmd,cwd=compat,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock_fd,));processes.append(sim)
  (directory/'processes.json').write_text(json.dumps({'simulator_pid':sim.pid,'gpu':gpu_id,'port':os.environ.get('DEX_PORT','8999')}))
  wait_payload(sim,directory,lifecycle)
  actor_env=os.environ.copy();actor_env.update(LLM_MODEL='gpt-6.2-astra',PYTHONDONTWRITEBYTECODE='1',LLM_PROXY='off',LLM_TRUST_ENV='0')
  for key in list(actor_env):
   if key.lower() in ('http_proxy','https_proxy','all_proxy'):actor_env.pop(key)
  actor_cmd=[str(HERE/'.venv-fh/bin/python'),str(compat/'direct_actor.py'),'run','--agent','season2_adapter.transport:make_agent','--serve','ws://127.0.0.1:'+os.environ.get('DEX_PORT','8999'),'--agent-kv','robot_config="G2_crsB_wuji"','--agent-kv','runtime="isaac"','--agent-kv','output_root='+json.dumps(str(directory/'actor'))]
  log=(directory/'actor.log').open('w');logs.append(log)
  actor=subprocess.Popen(actor_cmd,cwd=HERE,env=actor_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock_fd,));processes.append(actor)
  print('MODEL_ENABLED_AFTER_VALID_PAYLOAD',flush=True)
  wait_actor(sim,actor,lifecycle)
  lifecycle.refresh()
  if lifecycle.actor_abort:raise lifecycle.actor_abort
  result.update(parse_directory(directory/'benchmark_output'/row['task_name']/row['sub_task_name'],run_id,row),status='completed')
  # Process completion and task outcome are separate facts.
  result['task_outcome']='success' if result.get('e2e') else 'failure'

 except BaseException as error:
  result.update(error=str(error),failure_kind=('interrupted' if isinstance(error,(InterruptedError,KeyboardInterrupt)) else 'budget_exceeded' if isinstance(error,TimeoutError) else 'process_exit' if isinstance(error,ChildProcessError) else 'runner_error'),exception_type=type(error).__name__)
  if isinstance(error,ActorTerminalError):
   result.update(status=error.status,failure_kind='actor_technical_abort',strategy_score=None,task_outcome='unknown')
  result['failure_phase']=lifecycle.state['phase']
 finally:
  for sig in previous:signal.signal(sig,signal.SIG_IGN)
  try:lifecycle.terminal(result,processes,logs)
  finally:
   for sig,handler in previous.items():signal.signal(sig,handler)
  print(json.dumps(result),flush=True)
 return 0 if result['status']=='completed' else 1
if __name__=='__main__':raise SystemExit(main())
