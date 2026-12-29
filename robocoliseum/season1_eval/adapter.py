"""Local serial iteration adapter; upstream files and task/checker data stay intact.

GenieSim exposes instance_ids, but no generated-file/instruction selector.
This source-version-guarded adapter changes ONLY the iteration domain and its
checkpoint plan/count validation. It deliberately supports coordinate (0,0,0)
only. Instructions, targets, generator, policy, scoring and task data are native.
"""
import ast
import hashlib
import importlib.abc
import importlib.machinery
import inspect
import json
import os
from pathlib import Path
import sys
import textwrap

SOURCE_SHA256 = "f4aa7495fdcde7e3f31ed91e146e350e17402105bff98bc77827d87be9edf653"

REPLACEMENTS = {
    'files = sorted(Path(task_folder).glob("*.json"))': 'files = _season1_files(sorted(Path(task_folder).glob("*.json")))',
    'plan = build_episode_plan(scene_instance_ids, files, counts, self.args.num_episode)': 'plan = _season1_plan(build_episode_plan(scene_instance_ids, files, counts, self.args.num_episode))',
    'specific_task_files = sorted(glob.glob(task_folder + "/*.json"))': 'specific_task_files = _season1_files(sorted(glob.glob(task_folder + "/*.json")))',
    'self.args.num_episode * episode_count != planned_count': '1 != planned_count',
    'range(self.args.num_episode * episode_count)': 'range(1)',
}


def adapted_method(source):
    if hashlib.sha256(source.encode()).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("GenieSim iteration source changed; adapter review required")
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TaskBenchmark")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_evaluate_task")
    code = textwrap.dedent(ast.get_source_segment(source, method))
    for old, new in REPLACEMENTS.items():
        if code.count(old) != 1:
            raise RuntimeError("unsupported GenieSim selection structure")
        code = code.replace(old, new)
    compile(code, "<season1 serial selection>", "exec")
    return code


def install_module(module, selection, run_id, event_path):
    source = Path(module.__file__).read_text()
    code = adapted_method(source)
    original = module.TaskBenchmark
    checkpoint_base = module.EvaluationCheckpoint

    def files(paths):
        if not paths or Path(paths[0]).name != selection["generated_file"]:
            raise RuntimeError("selected generated filename changed")
        return paths[:1]

    def plan(rows):
        chosen = [r for r in rows if r["instance_id"] == 0 and r["file_idx"] == 0 and r["episode_id"] == 0]
        if len(chosen) != 1:
            raise RuntimeError("selected coordinate missing from native plan")
        return [{**chosen[0], "episode_idx": 0}]

    class OwnedCheckpoint(checkpoint_base):
        def __enter__(self):
            super().__enter__()
            if self.state is not None:
                self.close()
                raise RuntimeError("fresh evaluator does not resume old checkpoints")
            self.run_id = run_id
            return self

    namespace = {**vars(module), "_season1_files": files, "_season1_plan": plan}
    exec(compile(code, "<season1 serial selection>", "exec"), namespace)

    class SelectedBenchmark(original):
        _evaluate_task = namespace["_evaluate_task"]

        def __init__(self, args, api_core):
            if (args.task_name, args.sub_task_name) != (selection["task_name"], selection["sub_task_name"]):
                raise RuntimeError("launch config does not match manifest")
            if args.preview or args.interactive or args.model_arc != "corobot" or (args.enable_vec or 0) > 1:
                raise RuntimeError("only serial noninteractive Corobot evaluation is supported")
            args.instance_ids, args.num_episode, args.seed, args.resume = "0", 1, 1, False
            super().__init__(args, api_core)

        def _checkpoint_identity(self, instance_ids):
            return {**super()._checkpoint_identity(instance_ids), "season1_selection": selection}

        def evaluate_episode(self, *args, **kwargs):
            # Startup ends only when the native episode loop actually starts.
            path = Path(event_path)
            if path.exists():
                raise RuntimeError("unexpected second episode")
            path.write_text(json.dumps({"run_id": run_id, "event": "episode_start"}))
            return super().evaluate_episode(*args, **kwargs)

    # The original checkpoint-session method resolves this module global.
    module.EvaluationCheckpoint = OwnedCheckpoint
    module.TaskBenchmark = SelectedBenchmark


def install(selection, run_id, event_path):
    target = "geniesim_benchmark.benchmark.task_benchmark"
    if target in sys.modules:
        raise RuntimeError("adapter must install before the benchmark import")

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target_module=None):
            if fullname != target:
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None:
                raise ImportError(fullname)
            base = spec.loader
            class Loader(importlib.abc.Loader):
                def create_module(self, spec):
                    return base.create_module(spec)
                def exec_module(self, module):
                    base.exec_module(module)
                    install_module(module, selection, run_id, event_path)
            spec.loader = Loader()
            return spec
    sys.meta_path.insert(0, Finder())
