import copy
import json
from pathlib import Path
import unittest

from season1_eval.core import COUNTS, digest, load_manifest, parse_result


def test_manifest_is_frozen_and_balanced():
    manifest = load_manifest()
    assert len(manifest["entries"]) == 78
    assert {k: sum(r["group"] == k for r in manifest["entries"]) for k in COUNTS} == COUNTS
    assert all((r["instance_id"], r["file_idx"], r["episode_id"], r["instruction_index"]) == (0, 0, 0, 0) for r in manifest["entries"])


def fixture():
    selection = copy.deepcopy(load_manifest()["entries"][0])
    coordinate = {k: selection[k] for k in ("instance_id", "file_idx", "episode_id")}
    row = {"episode_coord": coordinate, "sub_task_name": selection["sub_task_name"],
           "result": {"code": 0, "scores": {"E2E": 1}}}
    checkpoint = {"version": 1, "run_id": "a" * 32,
                  "identity": {"season1_selection": selection},
                  "plan": [{"episode_idx": 0, **coordinate}],
                  "completed": [{"episode_idx": 0, **coordinate, "result_digest": digest(row)}],
                  "skipped": []}
    result = {"details": [row], "checkpoint": {"planned": 1, "committed": 1, "skipped": 0, "remaining": 0, "finished": True},
              "statistics": {"run_complete": True, "episode_counts": {"attempted": 1, "completed": 1, "failed": 0, "invalid": 0}, "average": 1.0, "average_e2e": 1.0}}
    return selection, checkpoint, result


def test_parser_accepts_owned_complete_result():
    selection, checkpoint, result = fixture()
    assert parse_result(result, checkpoint, run_id="a" * 32, selection=selection)["e2e"] == 1


class ParserTests(unittest.TestCase):
    def test_manifest(self):
        test_manifest_is_frozen_and_balanced()

    def test_complete(self):
        test_parser_accepts_owned_complete_result()

    def test_rejections(self):
        mutations = [
            lambda c, r: r["statistics"].pop("run_complete"),
            lambda c, r: r["statistics"].update(run_complete=False),
            lambda c, r: r["statistics"].update(run_complete=1),
            lambda c, r: r["statistics"]["episode_counts"].update(attempted=2),
            lambda c, r: r["details"].append(r["details"][0]),
            lambda c, r: c.update(run_id="wrong"),
            lambda c, r: c.update(completed=[]),
            lambda c, r: c["plan"].append(c["plan"][0]),
            lambda c, r: c["completed"][0].update(result_digest="wrong"),
            lambda c, r: r["statistics"].update(average=float("nan")),
            lambda c, r: r["checkpoint"].update(finished=False),
        ]
        for mutate in mutations:
            selection, checkpoint, result = fixture()
            mutate(checkpoint, result)
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                parse_result(result, checkpoint, run_id="a" * 32, selection=selection)

    def test_adapter_compiles_and_rejects_source_drift(self):
        from season1_eval.adapter import adapted_method
        root = Path(__file__).resolve().parents[2]
        source = root / "third_party/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark/benchmark/task_benchmark.py"
        code = adapted_method(source.read_text())
        self.assertIn("for episode_id in range(1)", code)
        self.assertIn("self.env.set_current_task(episode_id)", code)
        with self.assertRaises(RuntimeError):
            adapted_method(source.read_text() + "\n")

    def test_source_hashes(self):
        from season1_eval.core import verify_sources
        root = Path(__file__).resolve().parents[2]
        verify_sources(root / "third_party/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark", load_manifest()["entries"])

if __name__ == "__main__":
    unittest.main()


def runner_module():
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "scripts/season1_eval.py"
    spec = importlib.util.spec_from_file_location("season1_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runner_commands_and_environment(tmp_path, monkeypatch):
    from types import SimpleNamespace
    runner = runner_module()
    args = SimpleNamespace(isaac_python="/verified/python", actor_python="/actor/python", infer_host="127.0.0.1:9888")
    command = runner.make_command(args, load_manifest()["entries"][0], tmp_path, "a"*32)
    assert command[0] == "/verified/python"
    assert command[-4:] == ["--benchmark.infer_host", args.infer_host, "--app.headless", "true"]
    monkeypatch.setenv("GENIESIM_BENCHMARK_OUTPUT_ROOT", "/stale")
    monkeypatch.setenv("OUTPUT_DIR", "/other")
    monkeypatch.setenv("LLM_MODEL", "wrong")
    env = runner.child_environment(tmp_path)
    assert env["GENIESIM_BENCHMARK_OUTPUT_ROOT"] == str(tmp_path / "benchmark_output")
    assert "OUTPUT_DIR" not in env
    assert env["LLM_MODEL"] == "gpt-6.2-astra"


def test_startup_error_persists_result(tmp_path, monkeypatch):
    from types import SimpleNamespace
    runner = runner_module()
    def fail(*args, **kwargs):
        raise OSError("synthetic spawn failure")
    monkeypatch.setattr(runner.subprocess, "Popen", fail)
    args = SimpleNamespace(isaac_python="/verified/python", actor_python="/actor/python", infer_host="127.0.0.1:9888")
    result = runner.run_one(args, load_manifest()["entries"][0], tmp_path)
    assert result["status"] == "failed"
    assert result["phase"] == "startup"
    stored = list(tmp_path.rglob("result.json"))
    assert len(stored) == 1
    assert json.loads(stored[0].read_text()) == result


def test_teardown_signals_exited_leader_group(monkeypatch):
    runner = runner_module()
    calls = []
    class Process:
        pid = 987654
        def poll(self): return 0
        def wait(self, timeout): calls.append("wait")
    monkeypatch.setattr(runner.os, "killpg", lambda pid, sig: calls.append(sig))
    runner.terminate(Process(), grace=(0, 0, 0))
    assert calls == [runner.signal.SIGINT, runner.signal.SIGTERM, runner.signal.SIGKILL, "wait"]
