#!/usr/bin/env python3
"""Serial local evaluation; dry-run checks sources without loading a simulator.

Native interpreter prefixes are explicit JSON argv arrays. Pinned import
adapters restrict native iteration to coordinate zero while preserving the
original generation population, native seeds, task/scoring and observations.
Execution remains blocked pending independent GPU runtime verification.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import secrets
import signal
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from season2_eval.core import load_manifest, parse_directory, read_json, summarize, verify_sources, validate_selection

_spec = importlib.util.spec_from_file_location("_season1_runner", HERE / "scripts/season1_eval.py")
_s1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_s1)
SIM = _s1.SIM
SOURCE = SIM / "geniesim_benchmark"
LOCAL_RUN = HERE.parent / "local_run"
STARTUP_DEADLINE = 600
EPISODE_DEADLINE = 1500
MODEL = "gpt-6.2-astra"


class RuntimeBlocked(RuntimeError):
    pass


def output_root(value):
    root = Path(value).expanduser().resolve()
    if root != LOCAL_RUN.resolve() and LOCAL_RUN.resolve() not in root.parents:
        raise ValueError("outputs must be persistent under " + str(LOCAL_RUN))
    return root


def executable(path, label):
    if not path or not Path(path).is_absolute() or not Path(path).is_file() or not os.access(path, os.X_OK):
        raise RuntimeBlocked(f"explicit executable absolute {label} is required")
    return str(Path(path).resolve())


def runtime_commands(values):
    commands = {}
    for value in values or []:
        runtime, sep, encoded = value.partition("=")
        if not sep or runtime not in ("libuipc", "newton", "mujoco") or runtime in commands:
            raise ValueError("--runtime-command requires unique libuipc|newton|mujoco=JSON_ARGV")
        argv = json.loads(encoded)
        if not isinstance(argv, list) or not argv or not all(isinstance(v, str) and v for v in argv):
            raise ValueError("runtime command must be a nonempty JSON argv array")
        commands[runtime] = argv
    return commands


def check_local_readiness(args, row):
    """Bounded local checks; an operator flag is never runtime evidence."""
    validate_selection(row)
    if row["runtime"] != "isaac":
        raise RuntimeBlocked(f"{row['runtime']} local compatibility probe is not implemented; runtime attestation cannot authorize launch")
    interpreter = executable(args.isaac_python, "--isaac-python")
    if str(Path(interpreter).resolve()).startswith("/isaac-sim4.5/"):
        raise RuntimeBlocked("production Isaac Sim 4.5 is excluded; this checkout requires isolated Isaac Sim 6.2")
    smi = shutil.which("nvidia-smi")
    if not smi:
        raise RuntimeBlocked("nvidia-smi unavailable; local GPU readiness cannot be verified")
    try:
        gpu = subprocess.run([smi, "--id=" + str(args.gpu),
                              "--query-gpu=driver_version,memory.free,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        if gpu.returncode:
            raise RuntimeBlocked("selected local GPU is unavailable")
        driver, free, utilization = [v.strip() for v in gpu.stdout.strip().split(",")]
        # NVIDIA's current Linux x86_64 tested baseline, not a claim that all
        # older drivers are incompatible. Fail closed until qualified locally.
        if tuple(int(v) for v in driver.split(".")) < (595, 58, 3):
            raise RuntimeBlocked(f"driver {driver} is below the published tested Linux baseline 595.58.03; Isaac 6.2 compatibility is unqualified (no driver-check override)")
        if int(utilization) != 0 or int(free) < 32000:
            raise RuntimeBlocked(f"GPU {args.gpu} is busy or has less than the reserved 32000 MiB launch budget")
        assets = Path(os.environ.get("GENIESIM_ASSETS_PATH", ""))
        if not os.environ.get("GENIESIM_ASSETS_PATH") or not (assets / "pyproject.toml").is_file():
            raise RuntimeBlocked("GENIESIM_ASSETS_PATH must point to prepared task assets")
        probe = ("import sys,json,importlib.metadata as m; "
                 "assert sys.version_info[:2] == (3,12); "
                 "assert m.version('isaacsim').startswith('6.2.'); "
                 "import isaacsim, rclpy, geniesim_assets, ik_solver; "
                 "print('LOCAL_RUNTIME_IMPORTS_OK')")
        checked = subprocess.run([interpreter, "-c", probe], capture_output=True, text=True, timeout=30)
        if checked.returncode or "LOCAL_RUNTIME_IMPORTS_OK" not in checked.stdout.splitlines():
            raise RuntimeBlocked("local interpreter failed Isaac 6.2/Python 3.12/ROS/assets/IK import probe")
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        raise RuntimeBlocked(f"local readiness probe failed: {type(error).__name__}") from error


def make_command(args, row, run_dir, run_id):
    validate_selection(row)
    runtime = row["runtime"]
    if runtime == "isaac":
        executable(args.isaac_python, "--isaac-python")
        return _s1.make_command(args, row, run_dir, run_id)
    from season2_eval.native import verify_native_sources
    verify_native_sources(SOURCE)
    prefix = args.runtime_commands.get(runtime)
    if not prefix:
        raise RuntimeBlocked(f"missing explicit --runtime-command {runtime}=JSON_ARGV interpreter prefix")
    executable(prefix[0], runtime + " interpreter")
    module = {"libuipc": "libuipc.runner", "newton": "newton.runner", "mujoco": "backends.mujoco.rubik.runner"}[runtime]
    code = ("import sys,importlib; "
            f"sys.path.insert(0,{str(HERE)!r}); sys.path.insert(0,{str(SIM)!r}); "
            "from season2_eval.native import install; "
            f"install({row!r},{run_id!r},{str(run_dir / 'episode_start.json')!r},{str(SOURCE)!r}); "
            f"raise SystemExit(importlib.import_module('geniesim_benchmark.{module}').main())")
    output_flag = "--output-dir" if runtime == "newton" else "--benchmark.output_dir"
    infer_flag = "--infer-host" if runtime == "newton" else "--benchmark.infer_host"
    overrides = ([f"--benchmark.output_dir={run_dir / 'native_result'}",
                  f"--benchmark.infer_host={args.infer_host}", "--benchmark.resume=false"]
                 if runtime == "mujoco" else
                 [output_flag, str(run_dir / "native_result"), infer_flag, args.infer_host,
                  "--benchmark.resume", "false"])
    return [*prefix, "-c", code, "--config", str(SOURCE / "config" / (row["config_name"] + ".yaml")), *overrides]


def actor_command(args, row, run_dir):
    validate_selection(row)
    executable(args.actor_python, "--actor-python")
    command = [args.actor_python, "-m", "rc.cli", "run", "--agent",
               f'season{row["season"]}_adapter.transport:make_agent',
               "--serve", "ws://" + args.infer_host,
               "--agent-kv", "output_root=" + json.dumps(str(run_dir / "actor"))]
    if row["season"] == 2:
        for key in ("robot_config", "runtime"):
            command.extend(["--agent-kv", key + "=" + json.dumps(row[key])])
    return command


def child_environment(row, run_dir, run_id):
    env = _s1.child_environment(run_dir)
    env.update(DUAL_SEASON_SELECTION=str(run_dir / "selection.json"),
               DUAL_SEASON_RUN_ID=run_id, DUAL_SEASON_RUNTIME=row["runtime"],
               DUAL_SEASON_EVENT_PATH=str(run_dir / "episode_start.json"),
               DUAL_SEASON_RESULT_DIR=str(run_dir / "native_result"))
    return env


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def run_one(args, row, root):
    root = output_root(root)
    run_id = secrets.token_hex(16)
    run_dir = root / run_id / row["config_name"]
    run_dir.mkdir(parents=True, exist_ok=False)
    result = {"run_id": run_id, "config_name": row["config_name"], "season": row["season"],
              "runtime": row["runtime"], "status": "failed", "phase": "preflight"}
    processes, logs = [], []
    previous = signal.getsignal(signal.SIGTERM)
    def interrupted(signum, frame):
        raise InterruptedError("runner received SIGTERM")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        atomic_json(run_dir / "selection.json", row)
        verify_sources(SOURCE, [row])
        check_local_readiness(args, row)
        # Construct and validate BOTH commands before launching either child.
        sim_command = make_command(args, row, run_dir, run_id)
        agent_command = actor_command(args, row, run_dir)
        atomic_json(run_dir / "commands.json", {"actor": agent_command, "simulator": sim_command})
        env = child_environment(row, run_dir, run_id)
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        result["phase"] = "startup"
        started = time.monotonic()
        for name, command in (("actor", agent_command), ("simulator", sim_command)):
            log = (run_dir / (name + ".log")).open("w")
            logs.append(log)
            processes.append(subprocess.Popen(command, cwd=str(HERE), env=env, stdout=log,
                                              stderr=subprocess.STDOUT, start_new_session=True))
        actor, simulator = processes
        event_path = run_dir / "episode_start.json"
        while not event_path.exists():
            if actor.poll() is not None or simulator.poll() is not None:
                raise RuntimeError("child exited during startup")
            if time.monotonic() - started >= STARTUP_DEADLINE:
                raise TimeoutError("startup deadline (10 minutes) exceeded")
            time.sleep(0.2)
        if event_path.is_symlink() or read_json(event_path) != {"run_id": run_id, "event": "episode_start"}:
            raise ValueError("episode start identity mismatch")
        result["phase"] = "episode"
        episode_started = time.monotonic()
        while simulator.poll() is None:
            if actor.poll() is not None:
                raise RuntimeError("actor exited during episode")
            if time.monotonic() - started >= EPISODE_DEADLINE:
                raise TimeoutError("total run deadline (25 minutes including startup) exceeded")
            time.sleep(0.2)
        if simulator.returncode != 0:
            raise RuntimeError(f"simulator exited with code {simulator.returncode}")
        directory = (run_dir / "benchmark_output" / row["task_name"] / row["sub_task_name"]
                     if row["runtime"] == "isaac" else run_dir / "native_result")
        result.update(parse_directory(directory, run_id, row), status="completed", phase="complete")
    except (Exception, KeyboardInterrupt) as error:
        result["error"] = f"{type(error).__name__}: {error}"
        if isinstance(error, RuntimeBlocked):
            result["status"] = "blocked"
        if isinstance(error, (KeyboardInterrupt, InterruptedError)):
            result["interrupted"] = True
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for process in reversed(processes):
            try:
                _s1.terminate(process)
            except Exception as error:
                result["status"] = "failed"
                result.setdefault("cleanup_errors", []).append(str(error))
        for log in logs:
            log.close()
        try:
            atomic_json(run_dir / "result.json", result)
        finally:
            signal.signal(signal.SIGTERM, previous)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--season", choices=("1", "2", "all"), default="all")
    p.add_argument("--track", choices=("if", "spatial", "manip", "robust", "finemanip", "crsemb", "wbc", "dexmanip", "all"), default="all", help="optional official track filter")
    p.add_argument("--config", action="append")
    p.add_argument("--gpu", type=int, default=6, help="local GPU index; rechecked before launch")
    p.add_argument("--isaac-python", help="absolute interpreter from a verified compatible Isaac runtime")
    p.add_argument("--actor-python", default=str(HERE / ".venv-fh/bin/python"))
    p.add_argument("--infer-host", default="127.0.0.1:8999")
    p.add_argument("--verified-runtime", action="append", default=[], choices=("isaac", "libuipc", "newton", "mujoco"),
                   help="deprecated compatibility flag; never bypasses local readiness checks")
    p.add_argument("--runtime-command", action="append", help="RUNTIME=JSON_ARGV; verified Python interpreter prefix for pinned native adapter")
    p.add_argument("--output-root", default=None)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.output_root is None:
            args.output_root = str(LOCAL_RUN / ("season2_dexmanip_eval" if args.track == "dexmanip" else "dual_season_eval"))
        root = output_root(args.output_root)
        args.runtime_commands = runtime_commands(args.runtime_command)
        rows = [r for r in load_manifest()["entries"] if (args.season == "all" or r["season"] == int(args.season)) and (args.track == "all" or r["group"] == args.track)]
        if args.config:
            wanted = set(args.config)
            rows = [r for r in rows if r["config_name"] in wanted]
            if {r["config_name"] for r in rows} != wanted:
                raise ValueError("unknown config for selected season")
        if args.dry_run:
            verify_sources(SOURCE, rows)
            if any(r["runtime"] != "isaac" for r in rows):
                from season2_eval.native import verify_native_sources
                verify_native_sources(SOURCE)
            blockers = []
            if any(r["runtime"] == "mujoco" for r in rows):
                blockers.append("MuJoCo release prerequisite missing: bundled native release README/package must be supplied before verification.")
            for runtime in sorted({r["runtime"] for r in rows}):
                row = next(r for r in rows if r["runtime"] == runtime)
                try:
                    check_local_readiness(args, row)
                    make_command(args, row, root / "dry-run", "dry-run")
                    actor_command(args, row, root / "dry-run")
                except RuntimeBlocked as error:
                    blockers.append(str(error))
            print(json.dumps({"model": MODEL, "count": len(rows), "status": "sources_validated",
                              "runtime_blockers": blockers, "output_root": str(root)}, indent=2))
            return 0
        results = []
        for row in rows:
            result = run_one(args, row, root)
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
            if result.get("interrupted"):
                break
        print(json.dumps({"summary": summarize(results)}, sort_keys=True))
        return int(any(r["status"] != "completed" for r in results))
    except (ValueError, OSError) as error:
        p.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
