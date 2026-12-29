"""CPU-only validation: no simulator/model startup is performed."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from season2_eval.core import COUNTS, digest, load_manifest, parse_result, read_json, summarize, verify_sources


def runner_module():
    path = Path(__file__).resolve().parents[1] / 'scripts/dual_season_eval.py'
    spec = importlib.util.spec_from_file_location('dual_runner_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(runtime='isaac'):
    selection = next(copy.deepcopy(r) for r in load_manifest()['entries'] if r['season'] == 2 and r['runtime'] == runtime)
    coord = {k: selection[k] for k in ('instance_id', 'file_idx', 'episode_id')}
    row = {'episode_coord': coord, 'sub_task_name': selection['sub_task_name'], 'result': {'code': 0, 'scores': {'E2E': 1}}}
    key = 'season1_selection' if runtime == 'isaac' else 'season2_selection'
    cp = {'version': 1, 'run_id': 'owned', 'identity': {key: selection}, 'plan': [{'episode_idx': 0, **coord}],
          'completed': [{'episode_idx': 0, **coord, 'result_digest': digest(row)}], 'skipped': []}
    result = {'details': [row], 'checkpoint': {'planned': 1, 'committed': 1, 'skipped': 0, 'remaining': 0, 'finished': True},
              'statistics': {'run_complete': True, 'episode_counts': {'attempted': 1, 'completed': 1, 'failed': 0, 'invalid': 0},
                             'average': 1, 'average_e2e': 1}}
    return selection, cp, result


def test_manifest_counts_and_routing():
    rows = load_manifest()['entries']
    for season, groups in COUNTS.items():
        assert {g: sum(r['season'] == season and r['group'] == g for r in rows) for g in groups} == groups
    assert sum(r['runtime'] == 'isaac' for r in rows) == 123
    assert sum(r['runtime'] == 'libuipc' for r in rows) == 3
    assert sum(r['runtime'] == 'newton' for r in rows) == 1
    assert sum(r['runtime'] == 'mujoco' for r in rows) == 1
    assert all(r['official_track'] == 'instruction' for r in rows if r['group'] == 'if')
    assert not any(r['config_name'].startswith('_') for r in rows)


def test_sources_and_drift(tmp_path):
    runner = runner_module()
    verify_sources(runner.SOURCE, load_manifest()['entries'])
    (tmp_path / 'config.yaml').write_text('changed')
    with pytest.raises(ValueError, match='source changed'):
        verify_sources(tmp_path, [{'source_sha256': {'config.yaml': 'wrong'}}])
    from season1_eval.adapter import adapted_method
    source = (runner.SOURCE / 'benchmark/task_benchmark.py').read_text()
    adapted_method(source)
    with pytest.raises(RuntimeError, match='source changed'):
        adapted_method(source + '\n')


@pytest.mark.parametrize('runtime', ['isaac', 'libuipc', 'newton', 'mujoco'])
def test_strict_result(runtime):
    selection, cp, result = fixture(runtime)
    if runtime != 'isaac':
        with pytest.raises(ValueError, match='native'):
            parse_result(result, cp, run_id='owned', selection=selection)
        return
    assert parse_result(result, cp, run_id='owned', selection=selection)['e2e'] == 1
    mutations = [lambda c, r: c.update(run_id='stale'), lambda c, r: c.update(completed=[]),
                 lambda c, r: c['plan'].append(c['plan'][0]), lambda c, r: c['identity'].clear(),
                 lambda c, r: c['completed'][0].update(result_digest='wrong'),
                 lambda c, r: r['statistics'].update(run_complete=1),
                 lambda c, r: r['statistics'].update(average=float('nan')),
                 lambda c, r: r['details'].append(r['details'][0])]
    for mutation in mutations:
        c, r = copy.deepcopy(cp), copy.deepcopy(result)
        mutation(c, r)
        with pytest.raises(ValueError):
            parse_result(r, c, run_id='owned', selection=selection)


@pytest.mark.parametrize('text', ['{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'])
def test_strict_json(tmp_path, text):
    p = tmp_path / 'bad.json'
    p.write_text(text)
    with pytest.raises(ValueError):
        read_json(p)


def args():
    return SimpleNamespace(gpu=6, isaac_python='/bin/true', actor_python='/bin/true', infer_host='127.0.0.1:8999',
                           verified_runtime=['isaac', 'libuipc', 'newton', 'mujoco'],
                           runtime_commands={k: ['/bin/true', '{config}', '{selection}', '{result_dir}'] for k in ('libuipc', 'newton', 'mujoco')})


def test_commands_route_and_bind_selection(tmp_path):
    runner = runner_module()
    for runtime in ('isaac', 'libuipc', 'newton', 'mujoco'):
        row = fixture(runtime)[0]
        if runtime == 'isaac':
            command = runner.make_command(args(), row, tmp_path, 'owned')
            assert '--benchmark.instance_ids' in command
            assert 'season1_eval.adapter' in command[2]
        else:
            command = runner.make_command(args(), row, tmp_path, 'owned')
            assert 'season2_eval.native' in command[command.index('-c') + 1]
        actor = runner.actor_command(args(), row, tmp_path)
        assert 'season2_adapter.transport:make_agent' in actor
    first = load_manifest()['entries'][0]
    assert 'season1_adapter.transport:make_agent' in runner.actor_command(args(), first, tmp_path)


def test_blocker_no_launch_and_persistent_record(tmp_path, monkeypatch):
    runner = runner_module()
    monkeypatch.setattr(runner, 'LOCAL_RUN', tmp_path)
    def forbidden(*a, **k):
        pytest.fail('must not spawn before runtime verification')
    monkeypatch.setattr(runner.subprocess, 'Popen', forbidden)
    a = args()
    a.verified_runtime = []
    a.isaac_python = None
    result = runner.run_one(a, fixture()[0], tmp_path / 'runs')
    assert result['status'] == 'blocked'
    assert result['phase'] == 'preflight'
    assert read_json(next(tmp_path.rglob('result.json'))) == result
    with pytest.raises(ValueError, match='persistent'):
        runner.output_root('/tmp/outside-local-run')


def test_status_does_not_hide_failures():
    report = summarize([{'status': 'completed', 'e2e': 0}, {'status': 'completed', 'e2e': 1},
                        {'status': 'failed'}, {'status': 'blocked'}])
    assert report == {'total': 4, 'completed': 2, 'failed': 1, 'blocked': 1, 'e2e_successes': 1, 'e2e_completed_mean': .5}
    assert summarize([])['e2e_completed_mean'] is None


def test_runtime_commands_are_argv_not_shell():
    runner = runner_module()
    assert runner.runtime_commands(['newton=["/bin/true", "{config}"]'])['newton'][0] == '/bin/true'
    for value in ['isaac=["/bin/true"]', 'newton="sh -c true"', 'newton=[]']:
        with pytest.raises(ValueError):
            runner.runtime_commands([value])


def test_actual_transport_factories_bind_without_actor_startup():
    import importlib
    runner = runner_module()
    def forbidden_actor(*a, **kw):
        pytest.fail('factory binding must not start actor')
    seen = set()
    for row in load_manifest()['entries']:
        key = row['season'], row['robot_config'], row['runtime']
        if key in seen:
            continue
        seen.add(key)
        command = runner.actor_command(args(), row, runner.LOCAL_RUN / 'factory-binding')
        kwargs = {}
        for index, arg in enumerate(command):
            if arg == '--agent-kv':
                name, value = command[index+1].split('=', 1)
                kwargs[name] = json.loads(value)
        module = importlib.import_module(f"season{row['season']}_adapter.transport")
        agent = module.make_agent(actor_factory=forbidden_actor, **kwargs)
        try:
            if row['season'] == 2:
                assert agent.contract.identity == row['robot_config']
                assert agent.contract.runtime == row['runtime']
        finally:
            agent.on_drain()


def test_manifest_identity_cannot_be_overridden(tmp_path):
    runner = runner_module()
    row = fixture()[0]
    row['runtime'] = 'mujoco'
    with pytest.raises(ValueError, match='frozen manifest'):
        runner.make_command(args(), row, tmp_path, 'owned')
    with pytest.raises(ValueError, match='frozen manifest'):
        runner.actor_command(args(), row, tmp_path)


def test_pinned_native_adapters_and_ownership(tmp_path):
    import ast
    import types
    from season2_eval import native
    runner = runner_module()
    native.verify_native_sources(runner.SOURCE)
    for name in native.PINS:
        source = (runner.SOURCE / name).read_text()
        adapted = native.adapted_source(name, source)
        with pytest.raises(RuntimeError, match='source changed'):
            native.adapted_source(name, source + '\n')
        if name in native.REPLACEMENTS:
            for old, new in native.REPLACEMENTS[name]:
                assert old not in adapted and new in adapted
    for runtime in ('libuipc', 'newton', 'mujoco'):
        selection, cp, result = fixture(runtime)
        detail = result['details'][0]
        detail.update(task_name=selection['task_name'], valid=True,
                      execution={'execution_status': 'completed', 'scoring_status': 'scored'})
        cp['completed'][0]['result_digest'] = digest(detail)
        assert native.parse_result(result, cp, selection=selection, run_id='owned')['e2e'] == 1
        for key in ('completed', 'plan'):
            bad = copy.deepcopy(cp); bad[key] = []
            with pytest.raises(ValueError):
                native.parse_result(result, bad, selection=selection, run_id='owned')
        event = tmp_path / (runtime + '.json')
        sentinel = object()
        module = types.SimpleNamespace(run_episode=lambda *a, **kw: sentinel)
        name = {'libuipc': 'libuipc/runner.py', 'newton': 'newton/runner.py', 'mujoco': 'backends/mujoco/rubik/runner.py'}[runtime]
        native.bind_module(module, name, selection, 'owned', event)
        assert module.run_episode() is sentinel
        assert read_json(event) == {'run_id': 'owned', 'event': 'episode_start'}
        with pytest.raises(RuntimeError, match='second'):
            module.run_episode()
    class Checkpoint:
        state = None
        def __enter__(self):
            return self
        def close(self):
            self.closed = True
        def prepare(self, identity, plan, files, config):
            return identity, plan, files, config
    module = types.SimpleNamespace(EvaluationCheckpoint=Checkpoint)
    native.bind_module(module, 'plugins/output_system/checkpoint.py', selection, 'owned', event)
    cp = Checkpoint()
    identity, plan, files, config = cp.prepare({'runtime': 'native'}, native.PLAN, [], {'unchanged': True})
    assert cp.run_id == 'owned' and identity['season2_selection'] == selection
    assert config == {'unchanged': True}
    with pytest.raises(ValueError):
        cp.prepare({}, native.PLAN * 2, [], {})


def test_track_selector_and_dex_default():
    runner = runner_module()
    parser = runner.parser()
    args = parser.parse_args(['--track', 'dexmanip', '--dry-run'])
    assert args.track == 'dexmanip' and args.output_root is None
    selected = [r for r in load_manifest()['entries'] if r['group'] == args.track]
    assert len(selected) == 10 and {r['runtime'] for r in selected} == {'isaac', 'libuipc', 'newton', 'mujoco'}


def test_native_iteration_uses_first_original_coordinate_without_regeneration():
    import ast
    from types import SimpleNamespace
    from season2_eval import native
    runner = runner_module()
    for name, target in [('libuipc/runner.py', 'plan'),
                         ('backends/mujoco/rubik/checkpoint.py', 'self.plan')]:
        source = (runner.SOURCE / name).read_text()
        def plan(text):
            tree = ast.parse(text)
            node = next(n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                        and any(ast.unparse(x) == target for x in n.targets))
            return eval(compile(ast.Expression(node.value), '<isolated plan>', 'eval'),
                        {'benchmark': {'num_instances': 10, 'num_episode': 1},
                         'cfg': SimpleNamespace(benchmark=SimpleNamespace(num_instances=10, num_episode=1))})
        original = plan(source)
        selected = plan(native.adapted_source(name, source))
        assert len(original) == 10 and selected == original[:1] == native.PLAN
    name = 'newton/checkpoint.py'
    tree = ast.parse(native.adapted_source(name, (runner.SOURCE / name).read_text()))
    method = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run_checkpointed')
    prefix = []
    for statement in method.body:
        if isinstance(statement, ast.Assign) and ast.unparse(statement.targets[0]) == 'source':
            break
        prefix.append(statement)
    module = ast.fix_missing_locations(ast.Module(body=prefix, type_ignores=[]))
    plans = [SimpleNamespace(layout_id=i) for i in range(10)]
    config = {'episodes': 1, 'benchmark': {'num_instances': 10, 'seed': 1398484294}}
    ns = {'plans': plans, 'config': config, 'output': '/unused', 'Path': Path}
    exec(compile(module, '<isolated Newton plan>', 'exec'), ns)
    assert ns['plan'] == native.PLAN and ns['plans'] == plans[:1]
    assert len(plans) == 10 and config['benchmark']['seed'] == 1398484294


def test_native_command_keeps_generation_and_mujoco_override_syntax():
    runner = runner_module()
    for runtime in ('libuipc', 'newton', 'mujoco'):
        command = runner.make_command(args(), fixture(runtime)[0], runner.LOCAL_RUN/'unused', 'owned')
        assert '--benchmark.num_instances' not in command
        assert '--benchmark.seed' not in command
        if runtime == 'mujoco':
            assert '--benchmark.resume=false' in command
            assert '--benchmark.resume' not in command


def test_local_readiness_ignores_attestation_and_checks_driver(monkeypatch):
    runner = runner_module()
    monkeypatch.setattr(runner.shutil, 'which', lambda _: '/usr/bin/nvidia-smi')
    seen = []
    def probe(command, **kwargs):
        seen.append(command)
        return SimpleNamespace(returncode=0, stdout='550.54.15, 45584, 0\n')
    monkeypatch.setattr(runner.subprocess, 'run', probe)
    with pytest.raises(runner.RuntimeBlocked, match='driver 550.54.15'):
        runner.check_local_readiness(args(), fixture('isaac')[0])
    assert len(seen) == 1 and '--id=6' in seen[0]


def test_local_gate_replaces_remote_choice(tmp_path, monkeypatch):
    runner = runner_module()
    monkeypatch.setattr(runner, 'LOCAL_RUN', tmp_path)
    checked = []
    def check(a, row):
        checked.append(row)
        raise runner.RuntimeBlocked('missing local runtime')
    monkeypatch.setattr(runner, 'check_local_readiness', check)
    result = runner.run_one(args(), fixture('isaac')[0], tmp_path / 'runs')
    assert checked and result['status'] == 'blocked'
    assert result['error'] == 'RuntimeBlocked: missing local runtime'


def test_fake_interpreter_fails_runtime_probe(monkeypatch, tmp_path):
    runner = runner_module()
    monkeypatch.setattr(runner.shutil, 'which', lambda _: '/usr/bin/nvidia-smi')
    (tmp_path / 'pyproject.toml').touch()
    monkeypatch.setenv('GENIESIM_ASSETS_PATH', str(tmp_path))
    def probe(command, **kwargs):
        return SimpleNamespace(returncode=0, stdout='595.58.03, 45584, 0\n' if '--id=6' in command else '')
    monkeypatch.setattr(runner.subprocess, 'run', probe)
    with pytest.raises(runner.RuntimeBlocked, match='import probe'):
        runner.check_local_readiness(args(), fixture('isaac')[0])


def _harness_eval_module():
    path = Path(__file__).resolve().parents[1] / 'scripts/season2_harness_eval.py'
    spec = importlib.util.spec_from_file_location('season2_harness_eval_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_eval_gpu_util_and_cpu_load_gate(monkeypatch):
    he = _harness_eval_module()
    monkeypatch.setattr(he.subprocess, 'check_output', lambda *a, **kw: '4000, 44800, 45\n')
    ok_u, msg_u = he.check_gpu_ready(4, min_free_mib=20000, max_gpu_util=15, max_cpu_load=None)
    assert ok_u is False and 'util 45% > 15%' in msg_u

    # Empty/idle GPU with <1500 MiB used ignores transient util flicker
    monkeypatch.setattr(he.subprocess, 'check_output', lambda *a, **kw: '207, 45259, 20\n')
    ok_flk, _ = he.check_gpu_ready(6, min_free_mib=20000, max_gpu_util=15, max_cpu_load=None)
    assert ok_flk is True

    monkeypatch.setattr(he.subprocess, 'check_output', lambda *a, **kw: '32000, 12000, 0\n')
    ok_m, msg_m = he.check_gpu_ready(4, min_free_mib=20000, max_gpu_util=15, max_cpu_load=None)
    assert ok_m is False and '12000 MiB < 20000 MiB' in msg_m

    monkeypatch.setattr(he.subprocess, 'check_output', lambda *a, **kw: '600, 44800, 0\n')
    monkeypatch.setattr(he.os, 'getloadavg', lambda: (180.0, 160.0, 140.0))
    ok_l, msg_l = he.check_gpu_ready(6, min_free_mib=20000, max_gpu_util=15, max_cpu_load=100.0)
    assert ok_l is False and 'host load1=180.0 > 100.0' in msg_l

    monkeypatch.setattr(he.os, 'getloadavg', lambda: (14.0, 14.0, 14.0))
    ok_pass, _ = he.check_gpu_ready(6, min_free_mib=20000, max_gpu_util=15, max_cpu_load=100.0)
    assert ok_pass is True


def test_eval_transient_infra_error_classifier():
    he = _harness_eval_module()
    for msg in (
        'RuntimeError: simulator exited with code -9',
        'RuntimeError: transient_isaac_render_call_timeout',
        'RuntimeError: simulator exited before payload_ready (code=-9)',
        'TimeoutError: simulator startup exceeded 600.0s',
        'RuntimeError: simulator exited with code 1: IPC ROS response timed out',
    ):
        assert he.is_transient_infra_error({'status': 'failed', 'error': msg}) is True
    assert he.is_transient_infra_error({'status': 'failed', 'error': 'ValueError: bad config'}) is False
    assert he.is_transient_infra_error({'status': 'completed', 'error': 'simulator exited with code -9'}) is False


def test_eval_terminate_proc_group_kills_grandchildren():
    import os
    import subprocess
    import time

    he = _harness_eval_module()
    proc = subprocess.Popen(
        ['bash', '-c', 'sleep 60 & echo $!; wait'],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )
    grandchild_pid = int(proc.stdout.readline().strip())
    proc.stdout.close()
    assert grandchild_pid > 0
    he.terminate_proc_group(proc, grace=(0.3, 0.3, 0.3))
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            break
    else:
        pytest.fail(f'grandchild pid {grandchild_pid} survived terminate_proc_group')


def test_eval_geniesim4_ros_domain_isolation(tmp_path):
    he = _harness_eval_module()
    env = he._build_geniesim4_env(
        gpu_id=2,
        port=9163,
        run_dir=tmp_path,
        slot_dir=tmp_path / 'slot',
        warp_cache_dir=tmp_path / 'warp',
    )
    dom = int(env['ROS_DOMAIN_ID'])
    assert 10 <= dom <= 98
    assert env['RMW_IMPLEMENTATION'] == 'rmw_cyclonedds_cpp'
    assert env['ROS_AUTOMATIC_DISCOVERY_RANGE'] == 'LOCALHOST'
