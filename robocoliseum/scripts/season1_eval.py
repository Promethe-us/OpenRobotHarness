#!/usr/bin/env python3
"""Run the fresh Season I local evaluator (does not run unless explicitly invoked)."""
from __future__ import annotations
import argparse, json, os, secrets, signal, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PKG = HERE / "season1_eval"
SIM = HERE.parent / "third_party/genie_sim/source/geniesim_benchmark/src"
CONFIGS = SIM / "geniesim_benchmark/config"
MODEL = "gpt-6.2-astra"
STARTUP_DEADLINE = 10 * 60
EPISODE_DEADLINE = 25 * 60

def load_manifest():
    sys.path.insert(0, str(HERE))
    from season1_eval.core import load_manifest
    return load_manifest()

def make_command(args, row, run_dir, run_id):
    if not args.isaac_python:
        raise RuntimeError("explicit verified compatible --isaac-python is required")
    cfg = CONFIGS / (row["config_name"] + ".yaml")
    if not cfg.is_file():
        raise RuntimeError(f"missing GenieSim config: {cfg}")
    event = run_dir / "episode_start.json"
    code = (
        "import sys,runpy; "
        f"sys.path.insert(0,{str(HERE)!r}); "
        f"from season1_eval.adapter import install; "
        f"install({row!r},{run_id!r},{str(event)!r}); "
        f"sys.path.insert(0,{str(SIM)!r}); "
        f"runpy.run_path({str(SIM / 'geniesim_benchmark/app/app.py')!r},run_name='__main__')"
    )
    return [args.isaac_python, "-c", code, "--config", str(cfg),
            "--benchmark.task_name", row["task_name"],
            "--benchmark.sub_task_name", row["sub_task_name"],
            "--benchmark.instance_ids", "0", "--benchmark.num_episode", "1",
            "--benchmark.seed", "1", "--benchmark.model_arc", "corobot",
            "--benchmark.infer_host", args.infer_host, "--app.headless", "true"]

def terminate(proc, grace=(30, 15, 5)):
    """Signal the owned session group even when its leader has exited."""
    for sig, seconds in zip((signal.SIGINT, signal.SIGTERM, signal.SIGKILL), grace):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            proc.poll()  # Reap the leader, but do not confuse it with the group.
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            continue
        break
    proc.wait(timeout=5)


def child_environment(run_dir):
    env = os.environ.copy()
    env["GENIESIM_BENCHMARK_OUTPUT_ROOT"] = str(run_dir / "benchmark_output")
    env.pop("OUTPUT_DIR", None)
    env["LLM_MODEL"] = MODEL
    return env


def actor_command(args, run_dir):
    return [args.actor_python, "-m", "rc.cli", "run",
            "--agent", "season1_adapter.transport:make_agent", "--serve", "ws://" + args.infer_host,
            "--agent-kv", "output_root=" + json.dumps(str(run_dir / "actor"))]


def run_one(args, row, root):
    run_id = secrets.token_hex(16)
    run_dir = root / run_id / row["config_name"]
    run_dir.mkdir(parents=True, exist_ok=False)
    result = {"run_id": run_id, "config_name": row["config_name"], "status": "failed", "phase": "startup"}
    processes, logs = [], []
    previous = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        raise InterruptedError("runner received SIGTERM")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        (run_dir / "selection.json").write_text(json.dumps(row, indent=2) + "\n")
        from season1_eval.core import verify_sources
        verify_sources(SIM / "geniesim_benchmark", [row])
        env = child_environment(run_dir)
        started = time.monotonic()
        for name, command in (("actor", actor_command(args, run_dir)),
                              ("simulator", make_command(args, row, run_dir, run_id))):
            log = (run_dir / (name + ".log")).open("w")
            logs.append(log)
            processes.append(subprocess.Popen(command, cwd=str(HERE), env=env,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        actor, proc = processes
        while not (run_dir / "episode_start.json").exists():
            if proc.poll() is not None or actor.poll() is not None:
                raise RuntimeError("child exited during startup")
            if time.monotonic() - started > STARTUP_DEADLINE:
                raise TimeoutError("startup deadline (10 minutes) exceeded")
            time.sleep(0.2)
        event = json.loads((run_dir / "episode_start.json").read_text())
        if event != {"run_id": run_id, "event": "episode_start"}:
            raise ValueError("episode start identity mismatch")
        result["phase"] = "episode"
        episode_started = time.monotonic()
        while proc.poll() is None:
            if actor.poll() is not None:
                raise RuntimeError("actor exited during episode")
            if time.monotonic() - episode_started > EPISODE_DEADLINE:
                raise TimeoutError("episode deadline (25 minutes) exceeded")
            time.sleep(0.2)
        if proc.returncode != 0:
            raise RuntimeError(f"simulator exited with code {proc.returncode}")
        from season1_eval.core import parse_directory
        result.update(parse_directory(run_dir / "benchmark_output" / row["task_name"] / row["sub_task_name"], run_id, row))
        result.update(status="completed", phase="complete")
    except (Exception, KeyboardInterrupt) as error:
        result["error"] = f"{type(error).__name__}: {error}"
    finally:
        # A second SIGTERM must not interrupt bounded cleanup and result publication.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for proc in reversed(processes):
            try:
                terminate(proc)
            except Exception as error:
                result.update(status="failed")
                result.setdefault("cleanup_errors", []).append(str(error))
        for log in logs:
            log.close()
        temporary = run_dir / "result.json.tmp"
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(run_dir / "result.json")
        signal.signal(signal.SIGTERM, previous)
    return result

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--isaac-python", help="explicit interpreter from a verified compatible runtime")
    p.add_argument("--actor-python", default=str(HERE / ".venv-fh/bin/python"))
    p.add_argument("--infer-host", default="127.0.0.1:8999")
    p.add_argument("--output-root", default=str(HERE.parent / "local_run/season1_eval"))
    p.add_argument("--config", action="append", help="config name; repeatable (default: all 78)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    manifest = load_manifest()
    wanted = set(args.config or [r["config_name"] for r in manifest["entries"]])
    rows = [r for r in manifest["entries"] if r["config_name"] in wanted]
    if len(rows) != len(wanted): raise SystemExit("unknown config in --config")
    if args.dry_run:
        print(json.dumps({"model": MODEL, "count": len(rows), "output_root": str(Path(args.output_root).resolve()), "status": "manifest/source validation only; transport integration pending"}, indent=2)); return 0
    raise SystemExit("BLOCKED: compatible runtime verification and full actor implementation remain pending. No simulator or model started.")
    from season1_eval.core import verify_sources
    verify_sources(SIM / "geniesim_benchmark", rows)
    root = Path(args.output_root).resolve(); root.mkdir(parents=True, exist_ok=True)
    for row in rows: print(json.dumps(run_one(args, row, root), sort_keys=True), flush=True)
    return 0

if __name__ == "__main__": raise SystemExit(main())
