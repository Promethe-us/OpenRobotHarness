"""Pinned native iteration/ownership adapters; no changes to policy or scoring."""
import ast
import functools
import hashlib
import importlib.abc
import importlib.machinery
import json
from pathlib import Path
import sys
from .core import digest, read_json, validate_selection

PREFIX = "geniesim_benchmark."
PINS = read_json(Path(__file__).with_name("native_sources.json"))
MODULES = {name[:-3].replace("/", "."): name for name in PINS}
PLAN = [{"episode_idx": 0, "instance_id": 0, "file_idx": 0, "episode_id": 0}]
REPLACEMENTS = {
 "libuipc/runner.py": [("range(benchmark.get(\"num_instances\", 1) * benchmark[\"num_episode\"])", "range(1)")],
 "backends/mujoco/rubik/runner.py": [("for index in range(cfg.benchmark.num_instances * cfg.benchmark.num_episode):", "for index in range(1):")],
 "backends/mujoco/rubik/checkpoint.py": [("range(cfg.benchmark.num_instances * cfg.benchmark.num_episode)", "range(1)")],
}


def adapted_source(name, source):
    if hashlib.sha256(source.encode()).hexdigest() != PINS[name]:
        raise RuntimeError("native source changed: " + name)
    for old, new in REPLACEMENTS.get(name, []):
        if source.count(old) != 1:
            raise RuntimeError("native iteration structure changed: " + name)
        source = source.replace(old, new)
    if name == "newton/checkpoint.py":
        old = '    output = Path(output).resolve()'
        if source.count(old) != 1:
            raise RuntimeError("Newton checkpoint entry changed")
        source = source.replace(old, '    plans = [p for p in plans if p.layout_id == 0]\n    if len(plans) != 1 or config.get("episodes", 1) != 1:\n        raise ValueError("expected native layout zero and one episode")\n' + old)
    compile(source, name, "exec")
    return source


def verify_native_sources(root):
    for name in PINS:
        adapted_source(name, (Path(root) / name).read_text())


def bind_module(module, name, selection, run_id, event_path):
    """Bind ownership at checkpoint prepare and event at actual native episode entry."""
    if name == "plugins/output_system/checkpoint.py":
        base = module.EvaluationCheckpoint
        enter = base.__enter__
        @functools.wraps(enter)
        def fresh_enter(self):
            entered = enter(self)
            if self.state is not None:
                self.close()
                raise ValueError("native owned run cannot resume stale checkpoint")
            return entered
        base.__enter__ = fresh_enter
        original = base.prepare
        @functools.wraps(original)
        def prepare(self, identity, plan, task_files, task_config):
            if self.state is not None or plan != PLAN:
                raise ValueError("native owned run requires fresh single-coordinate checkpoint")
            self.run_id = run_id
            return original(self, {**identity, "season2_selection": selection}, plan, task_files, task_config)
        base.prepare = prepare
    if name in ("libuipc/runner.py", "newton/runner.py", "backends/mujoco/rubik/runner.py"):
        original = module.run_episode
        @functools.wraps(original)
        def episode(*args, **kwargs):
            path = Path(event_path)
            if path.exists():
                raise RuntimeError("unexpected second native episode")
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps({"run_id": run_id, "event": "episode_start"}))
            temp.replace(path)
            return original(*args, **kwargs)
        module.run_episode = episode


def install(selection, run_id, event_path, source_root):
    validate_selection(selection)
    if selection["runtime"] not in ("libuipc", "newton", "mujoco"):
        raise ValueError("native runtime required")
    verify_native_sources(source_root)
    if any(PREFIX + module in sys.modules for module in MODULES):
        raise RuntimeError("install native adapter before native imports")
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            name = MODULES.get(fullname.removeprefix(PREFIX)) if fullname.startswith(PREFIX) else None
            if name is None:
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None:
                raise ImportError(fullname)
            expected = (Path(source_root) / name).resolve()
            if Path(spec.origin).resolve() != expected:
                raise RuntimeError("native module resolved outside pinned checkout")
            class Loader(importlib.abc.Loader):
                def create_module(self, spec):
                    return None
                def exec_module(self, module):
                    exec(compile(adapted_source(name, expected.read_text()), str(expected), "exec"), module.__dict__)
                    bind_module(module, name, selection, run_id, event_path)
            spec.loader = Loader()
            return spec
    sys.meta_path.insert(0, Finder())


def parse_result(result, checkpoint, *, selection, run_id):
    validate_selection(selection)
    if checkpoint.get("version") != 1 or checkpoint.get("run_id") != run_id:
        raise ValueError("native run identity mismatch")
    if checkpoint.get("identity", {}).get("season2_selection") != selection:
        raise ValueError("native selection mismatch")
    completed = checkpoint.get("completed")
    if checkpoint.get("plan") != PLAN or checkpoint.get("skipped") != [] or not isinstance(completed, list) or len(completed) != 1:
        raise ValueError("native checkpoint incomplete or extra episodes")
    if any(completed[0].get(k) != v for k, v in PLAN[0].items()):
        raise ValueError("native committed coordinate mismatch")
    details = result.get("details")
    if not isinstance(details, list) or len(details) != 1:
        raise ValueError("expected one native canonical detail")
    detail = details[0]
    if detail.get("episode_coord") != {k: 0 for k in ("instance_id", "file_idx", "episode_id")} or completed[0].get("result_digest") != digest(detail):
        raise ValueError("native result coordinate/digest mismatch")
    if detail.get("task_name") != selection["task_name"] or detail.get("valid") is not True:
        raise ValueError("native task mismatch or invalid outcome")
    if selection["runtime"] == "libuipc":
        execution = detail.get("execution", {})
        if execution.get("execution_status") != "completed" or execution.get("scoring_status") != "scored":
            raise ValueError("native libuipc execution not completed/scored")
    native = detail.get("result", {})
    e2e = native.get("scores", {}).get("E2E")
    if type(native.get("code")) is not int or native["code"] != 0 or type(e2e) not in (int, float) or e2e not in (0, 1):
        raise ValueError("invalid native canonical outcome")
    stats = result.get("statistics", {})
    counts = {"attempted": 1, "completed": int(e2e), "failed": 1-int(e2e), "invalid": 0}
    import math
    if stats.get("run_complete") is not True or stats.get("episode_counts") != counts or any(type(v) is not int for v in stats.get("episode_counts", {}).values()):
        raise ValueError("invalid native aggregate counts")
    average = stats.get("average")
    if type(average) not in (int, float) or not math.isfinite(average) or not 0 <= average <= 1 or stats.get("average_e2e") != e2e:
        raise ValueError("invalid native aggregate scores")
    return {"run_id": run_id, "config_name": selection["config_name"], "e2e": e2e, "average": average, "episode_counts": counts}
