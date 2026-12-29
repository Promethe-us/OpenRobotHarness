#!/usr/bin/env python3
"""Generalized multi-GPU Season II local evaluator across Isaac, MuJoCo, libuipc, and Newton.

Preserves upstream GenieSim physics/scoring and existing season2_adapter untouched.
Reads LLM credentials purely in memory (never writes API keys to disk or logs).
"""
from __future__ import annotations

import argparse
import atexit
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid

HERE = Path(__file__).resolve().parents[1]  # robocoliseum/
ROOT = HERE.parent  # openrobotharness_pr_robocoliseum/
SIM_PKG = ROOT / "third_party/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark"
ASSETS_ROOT = ROOT / "local_run/assets/season1-season2"
COMPAT_ROOT = ROOT / "local_run/runtime_compat"
GPU_CACHE_ROOT = ROOT / "local_run/runtime_compat_gpu_cache"
GENIESIM4_ENV = HERE / ".env-geniesim4"
GENIESIM4_DEVEL = ROOT / "third_party/genie_sim/devel"
GENIESIM4_BRINGUP_CFG = (
    ROOT / "third_party/genie_sim/source/geniesim_ros/src/ros_ws/src/genie_sim_bringup/config"
)
GENIESIM4_SEED_KIT_CACHE = Path(
    os.environ.get("GENIESIM4_SEED_KIT_CACHE")
    or (ROOT / "local_run/cache/ov_home_seed/kit_portable/cache")
)
GENIESIM4_WARP_CACHE = ROOT / "local_run/cache/warp"
GENIESIM4_WARP_CACHE_NONROOT = ROOT / "local_run/cache/warp_nonroot"

sys.path.insert(0, str(HERE))
from season2_eval.core import load_manifest, parse_directory, verify_sources  # noqa: E402

_s1_spec = importlib.util.spec_from_file_location("s1runner", HERE / "scripts/season1_eval.py")
_s1 = importlib.util.module_from_spec(_s1_spec)
_s1_spec.loader.exec_module(_s1)

NON_ISAAC_BLOCKERS: dict[str, str] = {}

DEFAULT_LLM_BASE_URL = "https://bedrock-mantle.us-east-1.api.aws/openai/v1"
DEFAULT_LLM_MODEL = "openai.gpt-6.3-astra"
DEFAULT_LLM_EFFORT = "xhigh"
DEFAULT_LLM_API = "responses"
DEFAULT_PROXY = ""

_ACTIVE_PROCS: set[subprocess.Popen] = set()
_ACTIVE_PROCS_LOCK = threading.Lock()
_TRANSIENT_INFRA_TOKENS = (
    "transient_isaac_render_call_timeout",
    "RenderCallTimeout",
    "simulator startup exceeded",
    "simulator exited before payload_ready",
    "simulator exited with code -9",
    "simulator exited with code -11",
    "IPC ROS response timed out",
    "already in use",
)


def _register_proc(proc: subprocess.Popen) -> subprocess.Popen:
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.add(proc)
    return proc


def terminate_proc_group(
    proc: subprocess.Popen,
    grace: tuple[float, float, float] = (6.0, 5.0, 3.0),
) -> None:
    """Terminate a child process and its entire session group cleanly."""
    try:
        for sig, seconds in zip((signal.SIGINT, signal.SIGTERM, signal.SIGKILL), grace):
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                break
            deadline = time.monotonic() + float(seconds)
            while time.monotonic() < deadline:
                proc.poll()
                try:
                    os.killpg(proc.pid, 0)
                except (ProcessLookupError, PermissionError):
                    break
                time.sleep(0.05)
            else:
                continue
            break
        try:
            proc.wait(timeout=5)
        except (subprocess.TimeoutExpired, OSError):
            pass
    finally:
        with _ACTIVE_PROCS_LOCK:
            _ACTIVE_PROCS.discard(proc)


def _cleanup_all_active_procs() -> None:
    with _ACTIVE_PROCS_LOCK:
        procs = list(_ACTIVE_PROCS)
    for proc in reversed(procs):
        try:
            terminate_proc_group(proc, grace=(2.0, 2.0, 2.0))
        except Exception:
            pass


atexit.register(_cleanup_all_active_procs)


def _tail_log_snippet(path: Path, max_bytes: int = 8192) -> str:
    if not path.is_file():
        return ""
    try:
        with path.open("rb") as lf:
            lf.seek(0, os.SEEK_END)
            sz = lf.tell()
            lf.seek(max(0, sz - max_bytes), os.SEEK_SET)
            return lf.read().decode("utf-8", errors="ignore")
    except OSError:
        return ""


def _sim_exit_error(sim_code: int, sim_log_path: Path) -> RuntimeError:
    tail = _tail_log_snippet(sim_log_path)
    if "IPC ROS response timed out" in tail:
        return RuntimeError(f"simulator exited with code {sim_code}: IPC ROS response timed out")
    if "RenderCallTimeout" in tail or "Cleaned up task result file after abort" in tail:
        return RuntimeError(f"simulator exited with code {sim_code}: transient_isaac_render_call_timeout")
    return RuntimeError(f"simulator exited with code {sim_code}")


def is_transient_infra_error(rec: dict) -> bool:
    if rec.get("status") != "failed":
        return False
    err = str(rec.get("error", ""))
    return any(tok in err for tok in _TRANSIENT_INFRA_TOKENS)


def _await_episode_procs(
    sim_proc: subprocess.Popen,
    actor_proc: subprocess.Popen,
    run_dir: Path,
    episode_timeout: float,
    stop_event: threading.Event,
) -> None:
    ep_start = time.monotonic()
    while True:
        if stop_event.is_set():
            raise InterruptedError("evaluation interrupted during episode")
        sim_code = sim_proc.poll()
        if sim_code is not None:
            if sim_code != 0:
                raise _sim_exit_error(sim_code, run_dir / "simulator.log")
            break
        actor_code = actor_proc.poll()
        if actor_code is not None:
            raise RuntimeError(f"actor exited prematurely with code {actor_code}")
        if time.monotonic() - ep_start >= episode_timeout:
            raise TimeoutError(f"episode exceeded {episode_timeout}s")
        time.sleep(0.5)


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def resolve_api_key() -> str:
    keys = [k.strip() for k in os.environ.get("LLM_API_KEYS", "").split(",") if k.strip()]
    if keys:
        return keys[0]
    key = os.environ.get("LLM_API_KEY", "").strip()
    if key:
        return key
    return ""


def check_task_assets(row: dict) -> list[str]:
    if row["runtime"] != "isaac":
        return []
    missing: list[str] = []
    inst0 = SIM_PKG / "benchmark/config/llm_task" / row["sub_task_name"] / "0"
    if not inst0.is_dir():
        return [f"missing llm_task dir: {inst0}"]
    for usda in inst0.rglob("*.usda"):
        txt = usda.read_text(errors="ignore")
        for ref in re.findall(r"@(/geniesim_assets/[^@]+)@", txt):
            rel = ref.removeprefix("/geniesim_assets/")
            if not (ASSETS_ROOT / rel).exists():
                missing.append(rel)
    return sorted(set(missing))


def check_gpu_ready(
    gpu_id: int,
    min_free_mib: int = 20000,
    max_gpu_util: int | None = 15,
    max_cpu_load: float | None = None,
) -> tuple[bool, str]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_id}",
                "--query-gpu=memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        used, free, util = [int(x.strip()) for x in out.strip().split(",")]
        if free < min_free_mib:
            return False, f"GPU{gpu_id} free {free} MiB < {min_free_mib} MiB (used={used})"
        if max_gpu_util is not None and int(max_gpu_util) > 0 and used >= 1500 and util > int(max_gpu_util):
            return False, f"GPU{gpu_id} util {util}% > {int(max_gpu_util)}% (used={used} free={free})"
        if max_cpu_load is not None and float(max_cpu_load) > 0:
            load1 = float(os.getloadavg()[0])
            if load1 > float(max_cpu_load):
                return False, f"host load1={load1:.1f} > {float(max_cpu_load):.1f} (GPU{gpu_id} free={free} util={util}%)"
        return True, f"GPU{gpu_id} free={free} MiB used={used} MiB util={util}%"
    except Exception as exc:
        return False, f"GPU{gpu_id} check failed: {exc}"


def check_port_free(port: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def ensure_gpu_shader_caches(gpus: list[int], host_tag: str) -> Path:
    """Seed one persistent pre-warmed shader/cache tree per (host, GPU) before parallel workers start."""
    GPU_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    for g in sorted(set(gpus)):
        g_dir = GPU_CACHE_ROOT / f"{host_tag}_gpu_{g}"
        if not g_dir.exists() and (GPU_CACHE_ROOT / f"gpu_{g}").exists():
            # Reuse legacy unprefixed cache on local host if already warmed
            legacy = GPU_CACHE_ROOT / f"gpu_{g}"
            try:
                g_dir.symlink_to(legacy, target_is_directory=True)
                continue
            except OSError:
                pass
        g_dir.mkdir(parents=True, exist_ok=True)
        marker = g_dir / ".seeded"
        kit_dst = g_dir / "kit_cache"
        xdg_dst = g_dir / "xdg_cache"
        cuda_dst = g_dir / "cuda_cache"
        if not marker.exists():
            src_kit = COMPAT_ROOT / "kit/cache"
            if src_kit.is_dir():
                shutil.copytree(src_kit, kit_dst, dirs_exist_ok=True)
            else:
                kit_dst.mkdir(parents=True, exist_ok=True)
            src_xdg = COMPAT_ROOT / "cache"
            if src_xdg.is_dir():
                shutil.copytree(src_xdg, xdg_dst, dirs_exist_ok=True)
            else:
                xdg_dst.mkdir(parents=True, exist_ok=True)
            src_cuda = COMPAT_ROOT / "cuda_cache"
            if src_cuda.is_dir():
                shutil.copytree(src_cuda, cuda_dst, dirs_exist_ok=True)
            else:
                cuda_dst.mkdir(parents=True, exist_ok=True)
            marker.write_text("seeded\n", encoding="utf-8")
        else:
            kit_dst.mkdir(parents=True, exist_ok=True)
            xdg_dst.mkdir(parents=True, exist_ok=True)
            cuda_dst.mkdir(parents=True, exist_ok=True)
    return GPU_CACHE_ROOT


def prepare_isolated_compat(run_dir: Path, row: dict, gpu_id: int, host_tag: str, port: int = 0) -> tuple[Path, list[dict]]:
    isolated = run_dir / "runtime_compat"
    isolated.mkdir(parents=True, exist_ok=True)
    for sub in ("kit", "Documents", "tmp", "task_output", "generated_benchmark"):
        (isolated / sub).mkdir(parents=True, exist_ok=True)
    g_dir = GPU_CACHE_ROOT / f"{host_tag}_gpu_{gpu_id}"
    slot_kit_cache = GPU_CACHE_ROOT / f"{host_tag}_gpu_{gpu_id}_p{port}_kit_cache"
    if not slot_kit_cache.exists():
        base_kit = g_dir / "kit_cache"
        if base_kit.is_dir():
            shutil.copytree(base_kit, slot_kit_cache, dirs_exist_ok=True)
        else:
            slot_kit_cache.mkdir(parents=True, exist_ok=True)
    (isolated / "kit/cache").symlink_to(slot_kit_cache, target_is_directory=True)
    (isolated / "cache").symlink_to(g_dir / "xdg_cache", target_is_directory=True)
    (isolated / "cuda_cache").symlink_to(g_dir / "cuda_cache", target_is_directory=True)
    site_src = (
        (COMPAT_ROOT / "site_py311")
        if (Path("/isaac-sim/kit/python/lib/python3.11").is_dir() and (COMPAT_ROOT / "site_py311").is_dir())
        else (COMPAT_ROOT / "site")
    )
    (isolated / "site").symlink_to(site_src, target_is_directory=True)
    shutil.copy2(COMPAT_ROOT / "capture_hook_s2.py", isolated / "capture_hook_s2.py")

    solver = isolated / "solver_work"
    solver.mkdir(parents=True, exist_ok=True)
    shutil.copytree(COMPAT_ROOT / "solver_work/proxy", solver / "proxy")
    shutil.copy2(COMPAT_ROOT / "solver_work/ik_sidecar_server.py", solver / "ik_sidecar_server.py")
    (solver / "site_cp312").symlink_to(COMPAT_ROOT / "solver_work/site_cp312", target_is_directory=True)

    cfg_dir = isolated / "benchmark_config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "llm_task").mkdir(parents=True, exist_ok=True)
    original = SIM_PKG / "benchmark/config"
    for item in original.iterdir():
        if item.name != "llm_task":
            (cfg_dir / item.name).symlink_to(item, target_is_directory=item.is_dir())
    selected = row["sub_task_name"]
    shutil.copytree(original / "llm_task" / selected, cfg_dir / "llm_task" / selected)

    relocations = []
    asset_prefix = str(ASSETS_ROOT) + "/"
    for file in (cfg_dir / "llm_task" / selected).rglob("*.usda"):
        before = file.read_bytes()
        text = before.decode()
        if "/geniesim_assets/" in text:
            file.write_text(text.replace("/geniesim_assets/", asset_prefix))
            relocations.append(
                {
                    "path": str(file.relative_to(run_dir)),
                    "baseline": hashlib.sha256(before).hexdigest(),
                    "patched": hashlib.sha256(file.read_bytes()).hexdigest(),
                }
            )
    return isolated, relocations


def extract_native_details(bench_dir: Path) -> dict:
    cp_path = bench_dir / "checkpoint_manifest.json"
    if not cp_path.is_file():
        return {}
    cp = json.loads(cp_path.read_text(encoding="utf-8"))
    res_name = cp.get("result_file")
    if not res_name or not (bench_dir / res_name).is_file():
        return {}
    raw = json.loads((bench_dir / res_name).read_text(encoding="utf-8"))
    details = (raw.get("details") or [{}])[0]
    stats = raw.get("statistics") or {}
    scores = (details.get("result") or {}).get("scores") or {}
    progress = (details.get("result") or {}).get("progress") or []
    stages = []
    for item in progress:
        if item.get("class_name") == "PolicyDispatchBudget":
            pb = (item.get("progress") or {}).get("POLICY_BUDGET")
            if isinstance(pb, dict):
                stages.append(pb)
    return {
        "policy_dispatch_count": details.get("policy_dispatch_count", stats.get("policy_dispatch_count")),
        "policy_budget_weighted": stats.get("policy_budget_weighted", scores.get("POLICY_BUDGET_WEIGHTED")),
        "policy_budget_process": stats.get("policy_budget_process", scores.get("POLICY_BUDGET_PROCESS")),
        "policy_budget_completion_bonus": stats.get(
            "policy_budget_completion_bonus", scores.get("POLICY_BUDGET_COMPLETION_BONUS")
        ),
        "policy_budget_completion_rate": stats.get("policy_budget_completion_rate"),
        "weighted_step_scores": stats.get("weighted_step_scores"),
        "stage_budgets": stages,
        "e2e": scores.get("E2E"),
        "timecost_s": stats.get("timecost", details.get("duration")),
    }


def check_mujoco_blocker(row: dict) -> str | None:
    if row["runtime"] != "mujoco":
        return None
    rubik_py = HERE / ".venv-rubik/bin/python"
    if not rubik_py.is_file():
        return "missing .venv-rubik/bin/python"
    manifest_p = ASSETS_ROOT / "mujoco/rubik_cube/MANIFEST.json"
    if not manifest_p.is_file():
        return f"missing MuJoCo asset manifest: {manifest_p}"
    return None


def check_libuipc_blocker(row: dict) -> str | None:
    if row["runtime"] != "libuipc":
        return None
    if not (GENIESIM4_ENV / "bin/python").is_file():
        return f"missing GenieSim 4 Python/ROS2 env: {GENIESIM4_ENV / 'bin/python'}"
    if not (GENIESIM4_DEVEL / "setup.bash").is_file():
        return f"missing compiled ROS2 overlay: {GENIESIM4_DEVEL / 'setup.bash'}"
    for pkg in ("genie_sim_engine_libuipc", "genie_sim_robot_model", "genie_sim_render", "genie_sim_bringup"):
        if not (GENIESIM4_DEVEL / "share" / pkg).is_dir():
            return f"missing compiled ROS2 package in devel/share: {pkg}"
    robot_usd = ASSETS_ROOT / "robot/G2_crsB_wuji/robot.usda"
    if not robot_usd.is_file():
        return f"missing robot USD asset: {robot_usd}"
    cfg_path = SIM_PKG / "config" / f"{row['config_name']}.yaml"
    if not cfg_path.is_file():
        return f"missing libuipc config: {cfg_path}"
    scene_yaml = GENIESIM4_BRINGUP_CFG / f"scene_flat_g2_wuji_ipc_{row['task_name']}_eval.yaml"
    if not scene_yaml.is_file():
        return f"missing libuipc scene config: {scene_yaml}"
    return None


def check_newton_blocker(row: dict) -> str | None:
    if row["runtime"] != "newton":
        return None
    if not (GENIESIM4_ENV / "bin/python").is_file():
        return f"missing GenieSim 4 Python/ROS2 env: {GENIESIM4_ENV / 'bin/python'}"
    if not (GENIESIM4_DEVEL / "setup.bash").is_file():
        return f"missing compiled ROS2 overlay: {GENIESIM4_DEVEL / 'setup.bash'}"
    for pkg in ("genie_sim_engine_newton", "genie_sim_robot_model", "genie_sim_bringup"):
        if not (GENIESIM4_DEVEL / "share" / pkg).is_dir():
            return f"missing compiled ROS2 package in devel/share: {pkg}"
    robot_usd = ASSETS_ROOT / "robot/G2_crsB_wuji/robot.usda"
    if not robot_usd.is_file():
        return f"missing robot USD asset: {robot_usd}"
    cfg_path = SIM_PKG / "config" / f"{row['config_name']}.yaml"
    if not cfg_path.is_file():
        return f"missing newton config: {cfg_path}"
    scene_yaml = GENIESIM4_BRINGUP_CFG / "scene_flat_g2_sp_chef_wuji_eval.yaml"
    if not scene_yaml.is_file():
        return f"missing newton scene config: {scene_yaml}"
    return None


def check_runtime_blocker(row: dict) -> str | None:
    rt = row["runtime"]
    if rt == "isaac":
        return None
    if rt == "mujoco":
        return check_mujoco_blocker(row)
    if rt == "libuipc":
        return check_libuipc_blocker(row)
    if rt == "newton":
        return check_newton_blocker(row)
    return NON_ISAAC_BLOCKERS.get(rt, f"unsupported runtime {rt}")


def _resolve_nonroot_ugid(path: Path) -> tuple[int, int] | None:
    """Match genie_sim_engine_isaacsim's non-root cache owner guard when invoked as UID 0."""
    if os.geteuid() != 0:
        return None
    cur = path.resolve()
    for p in (cur, *cur.parents):
        try:
            st = p.stat()
        except OSError:
            continue
        if st.st_uid != 0:
            return (st.st_uid, st.st_gid)
    return None


def _chown_tree(path: Path, uid: int, gid: int) -> None:
    try:
        st = path.lstat()
        if st.st_uid != uid or st.st_gid != gid:
            os.chown(path, uid, gid, follow_symlinks=False)
    except OSError:
        pass
    if path.is_dir() and not path.is_symlink():
        for root, dirs, files in os.walk(path, followlinks=False):
            r = Path(root)
            for name in (*dirs, *files):
                p = r / name
                try:
                    st = p.lstat()
                    if st.st_uid != uid or st.st_gid != gid:
                        os.chown(p, uid, gid, follow_symlinks=False)
                except OSError:
                    pass


def _prepare_geniesim4_slot(
    host_tag: str,
    gpu_id: int,
    port: int,
    runtime: str,
    ugid: tuple[int, int] | None = None,
) -> Path:
    """Create and pre-seed a persistent per-(host, runtime, GPU) Isaac Sim 6.2 Kit portable root."""
    _ = port
    GPU_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    slot = GPU_CACHE_ROOT / f"{host_tag}_gs4_{runtime}_gpu_{gpu_id}"
    kp = slot / "kit_portable"
    for sub in (kp / "cache", kp / "data", kp / "logs", slot / "xdg_cache", slot / "xdg_config", slot / "xdg_data"):
        sub.mkdir(parents=True, exist_ok=True)
    marker = kp / ".seeded"
    if not marker.exists():
        legacy_caches = [
            cand / "kit_portable/cache"
            for cand in sorted(GPU_CACHE_ROOT.glob(f"{host_tag}_gs4_{runtime}_gpu_{gpu_id}_p*"))
            if (cand / "kit_portable/cache").is_dir()
        ]
        src_cache = legacy_caches[-1] if legacy_caches else GENIESIM4_SEED_KIT_CACHE
        if src_cache.is_dir():
            shutil.copytree(src_cache, kp / "cache", dirs_exist_ok=True)
        marker.write_text("seeded\n", encoding="utf-8")
    if ugid is not None:
        _chown_tree(slot, ugid[0], ugid[1])
    return slot


def _make_short_dir(prefix: str, port: int, run_id: str, ugid: tuple[int, int] | None = None) -> Path:
    """Create a short local NVMe directory (<32 chars) for NVCC TMPDIR and CPFS-free benchmark I/O."""
    short_dir = Path(f"/tmp/{prefix}_{int(port)}_{str(run_id)[:8]}")
    short_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(short_dir, 0o1777)
    except OSError:
        pass
    if ugid is not None:
        try:
            os.chown(short_dir, ugid[0], ugid[1])
        except OSError:
            pass
    return short_dir


def _sync_dir_to_cpfs(src: Path, dst: Path) -> None:
    """Copy staged local NVMe benchmark output back into run_dir without leaving special files."""
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True, symlinks=True, ignore_dangling_symlinks=True)


def _build_geniesim4_env(
    *,
    gpu_id: int,
    port: int,
    run_dir: Path,
    slot_dir: Path,
    warp_cache_dir: Path,
    tmp_dir: Path | None = None,
) -> dict[str, str]:
    """Direct ROS 2 Jazzy + Isaac Sim 6.2 environment (avoids slow conda activate hooks)."""
    env = os.environ.copy()
    env.pop("OUTPUT_DIR", None)
    env_bin = str(GENIESIM4_ENV / "bin")
    base_path = env.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
    # Keep ROS_DOMAIN_ID strictly within CycloneDDS's safe Linux range (10..98)
    domain_id = str(10 + (int(port) % 89))
    env.update(
        PATH=f"{env_bin}:{base_path}",
        CONDA_PREFIX=str(GENIESIM4_ENV),
        AMENT_PREFIX_PATH=f"{GENIESIM4_DEVEL}:{GENIESIM4_ENV}",
        COLCON_PREFIX_PATH=str(GENIESIM4_DEVEL),
        CMAKE_PREFIX_PATH=f"{GENIESIM4_DEVEL}:{GENIESIM4_ENV}",
        ROS_DISTRO="jazzy",
        ROS_VERSION="2",
        ROS_PYTHON_VERSION="3",
        RMW_IMPLEMENTATION="rmw_cyclonedds_cpp",
        ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",
        ROS_DOMAIN_ID=domain_id,
        LD_LIBRARY_PATH=f"{GENIESIM4_DEVEL / 'lib'}:{GENIESIM4_ENV / 'lib'}",
        PYTHONPATH=f"{HERE}:{GENIESIM4_ENV / 'lib/ros2_pure.zip'}:{GENIESIM4_DEVEL / 'lib/python3.12/site-packages'}",
        GENIESIM_PY_CMD=str(GENIESIM4_ENV / "bin/python"),
        GENIESIM_ASSETS_PATH=str(ASSETS_ROOT),
        SIM_ASSETS=str(ASSETS_ROOT),
        CUDA_VISIBLE_DEVICES=str(gpu_id),
        OMNI_KIT_ACCEPT_EULA="YES",
        HOME=str(slot_dir),
        TMPDIR=str(tmp_dir or (run_dir / "tmp")),
        XDG_CACHE_HOME=str(slot_dir / "xdg_cache"),
        XDG_CONFIG_HOME=str(slot_dir / "xdg_config"),
        XDG_DATA_HOME=str(slot_dir / "xdg_data"),
        KIT_PORTABLE_ROOT=str(slot_dir / "kit_portable"),
        WARP_CACHE_PATH=str(warp_cache_dir),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="4",
        PYTHONDONTWRITEBYTECODE="1",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
        LC_ALL="C",
    )
    return env


def _build_native_actor_cmd_env(
    row: dict,
    *,
    run_dir: Path,
    port: int,
    agent_spec: str,
    agent_kvs: list[str],
    infer_recv_timeout: float,
    llm_cfg: dict[str, str],
) -> tuple[list[str], dict[str, str]]:
    actor_cmd = [
        str(HERE / ".venv-fh/bin/python"),
        "-m",
        "rc.cli",
        "run",
        "--agent",
        agent_spec,
        "--serve",
        f"ws://127.0.0.1:{port}",
    ]
    if agent_spec != "hold":
        actor_cmd.extend(
            [
                "--agent-kv",
                f"robot_config={json.dumps(row['robot_config'])}",
                "--agent-kv",
                f"runtime={json.dumps(row['runtime'])}",
                "--agent-kv",
                f"output_root={json.dumps(str(run_dir / 'actor'))}",
            ]
        )
    for kv in agent_kvs:
        actor_cmd.extend(["--agent-kv", kv])

    actor_env = os.environ.copy()
    actor_env.pop("CUDA_VISIBLE_DEVICES", None)
    actor_env.update(
        PYTHONDONTWRITEBYTECODE="1",
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
        GENIESIM_INFER_RECV_TIMEOUT_SEC=str(infer_recv_timeout),
        PYTHONPATH=str(HERE) + (":" + actor_env["PYTHONPATH"] if actor_env.get("PYTHONPATH") else ""),
    )
    if agent_spec != "hold":
        actor_env.update(
            LLM_API=llm_cfg["api"],
            LLM_BASE_URL=llm_cfg["base_url"],
            LLM_MODEL=llm_cfg["model"],
            LLM_REASONING_EFFORT=llm_cfg["effort"],
        )
        if llm_cfg["api_key"]:
            actor_env["LLM_API_KEY"] = llm_cfg["api_key"]
        if llm_cfg["proxy"]:
            actor_env.update(
                LLM_PROXY=llm_cfg["proxy"],
                http_proxy=llm_cfg["proxy"],
                https_proxy=llm_cfg["proxy"],
                HTTP_PROXY=llm_cfg["proxy"],
                HTTPS_PROXY=llm_cfg["proxy"],
            )
        else:
            for k in ("LLM_PROXY", "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
                actor_env.pop(k, None)
    return actor_cmd, actor_env


def _merge_parsed_result(result: dict, parsed: dict, native_details: dict) -> None:
    result.update(parsed)
    for k, v in native_details.items():
        if k == "e2e" and v is None and parsed.get("e2e") is not None:
            continue
        result[k] = v


def wait_port_open(host: str, port: int, proc: subprocess.Popen, timeout_s: float, stop_event: threading.Event) -> None:
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        if stop_event.is_set():
            raise InterruptedError("evaluation interrupted waiting for actor port")
        code = proc.poll()
        if code is not None:
            raise RuntimeError(f"actor exited during startup (code={code})")
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.5)
        try:
            s.connect((host, int(port)))
            return
        except OSError:
            time.sleep(0.25)
        finally:
            s.close()
    raise TimeoutError(f"actor failed to bind {host}:{port} within {timeout_s}s")


def run_mujoco_task(
    row: dict,
    *,
    run_id: str,
    run_dir: Path,
    port: int,
    agent_spec: str,
    agent_kvs: list[str],
    startup_timeout: float,
    episode_timeout: float,
    infer_recv_timeout: float,
    llm_cfg: dict[str, str],
    stop_event: threading.Event,
    result: dict,
) -> dict:
    cn = row["config_name"]
    t0 = time.monotonic()
    processes: list[subprocess.Popen] = []
    logs = []
    short_tmp: Path | None = None
    local_bench_parent: Path | None = None
    local_bench_dir: Path | None = None
    bench_dir = run_dir / "benchmark_output"
    synced_bench = False
    try:
        verify_sources(SIM_PKG, [row])
        if not check_port_free(port):
            raise RuntimeError(f"Port 127.0.0.1:{port} already in use")

        actor_cmd = [
            str(HERE / ".venv-fh/bin/python"),
            "-m",
            "rc.cli",
            "run",
            "--agent",
            agent_spec,
            "--serve",
            f"ws://127.0.0.1:{port}",
        ]
        if agent_spec != "hold":
            actor_cmd.extend(
                [
                    "--agent-kv",
                    f"robot_config={json.dumps(row['robot_config'])}",
                    "--agent-kv",
                    f"runtime={json.dumps(row['runtime'])}",
                    "--agent-kv",
                    f"output_root={json.dumps(str(run_dir / 'actor'))}",
                ]
            )
        for kv in agent_kvs:
            actor_cmd.extend(["--agent-kv", kv])

        bench_dir = run_dir / "benchmark_output"
        (run_dir / "tmp").mkdir(parents=True, exist_ok=True)
        boot_code = (
            "import json, sys; "
            "from season2_eval.native import install; "
            "install(json.loads(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]); "
            "from geniesim_benchmark.backends.mujoco.rubik.runner import main; "
            "raise SystemExit(main(sys.argv[5:]))"
        )
        sim_cmd = [
            str(HERE / ".venv-rubik/bin/python"),
            "-c",
            boot_code,
            json.dumps(row),
            run_id,
            str(run_dir / "native_event.json"),
            str(SIM_PKG),
            "--config",
            str(SIM_PKG / "config" / f"{cn}.yaml"),
            f"--benchmark.infer_host=127.0.0.1:{port}",
            "--benchmark.num_instances=1",
            "--benchmark.num_episode=1",
            "--benchmark.record=false",
            f"--benchmark.output_dir={bench_dir}",
            "--rubik.renderer=mujoco",
            f"--rubik.inference_timeout_seconds={max(120, int(infer_recv_timeout))}",
        ]
        atomic_json(run_dir / "commands.json", {"actor": actor_cmd, "simulator": sim_cmd})

        actor_env = os.environ.copy()
        actor_env.pop("CUDA_VISIBLE_DEVICES", None)
        actor_env.update(
            PYTHONDONTWRITEBYTECODE="1",
            NO_PROXY="127.0.0.1,localhost",
            no_proxy="127.0.0.1,localhost",
            GENIESIM_INFER_RECV_TIMEOUT_SEC=str(infer_recv_timeout),
            PYTHONPATH=str(HERE) + (":" + actor_env["PYTHONPATH"] if actor_env.get("PYTHONPATH") else ""),
        )
        if agent_spec != "hold":
            actor_env.update(
                LLM_API=llm_cfg["api"],
                LLM_BASE_URL=llm_cfg["base_url"],
                LLM_MODEL=llm_cfg["model"],
                LLM_REASONING_EFFORT=llm_cfg["effort"],
            )
            if llm_cfg["api_key"]:
                actor_env["LLM_API_KEY"] = llm_cfg["api_key"]
            if llm_cfg["proxy"]:
                actor_env.update(
                    LLM_PROXY=llm_cfg["proxy"],
                    http_proxy=llm_cfg["proxy"],
                    https_proxy=llm_cfg["proxy"],
                    HTTP_PROXY=llm_cfg["proxy"],
                    HTTPS_PROXY=llm_cfg["proxy"],
                )
            else:
                for k in ("LLM_PROXY", "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
                    actor_env.pop(k, None)

        result["phase"] = "startup"
        actor_log = (run_dir / "actor.log").open("w", encoding="utf-8")
        logs.append(actor_log)
        actor_proc = _register_proc(
            subprocess.Popen(
                actor_cmd,
                cwd=str(HERE),
                env=actor_env,
                stdout=actor_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )
        processes.append(actor_proc)
        wait_port_open("127.0.0.1", port, actor_proc, min(startup_timeout, 60.0), stop_event)

        sim_env = os.environ.copy()
        sim_env.pop("CUDA_VISIBLE_DEVICES", None)
        sim_env.pop("OUTPUT_DIR", None)
        sim_env.update(
            MUJOCO_GL="egl",
            GENIESIM_ASSETS_PATH=str(ASSETS_ROOT),
            PYTHONPATH=f"{HERE}:{SIM_PKG.parent}",
            TMPDIR=str(run_dir / "tmp"),
            PYTHONDONTWRITEBYTECODE="1",
            NO_PROXY="127.0.0.1,localhost",
            no_proxy="127.0.0.1,localhost",
        )
        sim_log = (run_dir / "simulator.log").open("w", encoding="utf-8")
        logs.append(sim_log)
        sim_proc = _register_proc(
            subprocess.Popen(
                sim_cmd,
                cwd=str(run_dir),
                env=sim_env,
                stdout=sim_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )
        processes.append(sim_proc)

        result["phase"] = "episode"
        _await_episode_procs(sim_proc, actor_proc, run_dir, episode_timeout, stop_event)

        parsed = parse_directory(bench_dir, run_id, row)
        native_details = extract_native_details(bench_dir)
        result.update(parsed)
        result.update(native_details)
        result["status"] = "completed"
        result["phase"] = "complete"
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, (InterruptedError, KeyboardInterrupt)):
            result["status"] = "interrupted"
    finally:
        for proc in reversed(processes):
            try:
                terminate_proc_group(proc)
            except Exception as err:
                result.setdefault("cleanup_errors", []).append(str(err))
        for f in logs:
            try:
                f.close()
            except Exception:
                pass
        result["elapsed_s"] = round(time.monotonic() - t0, 2)
    return result


def run_libuipc_task(
    row: dict,
    *,
    gpu_id: int,
    port: int,
    host_tag: str,
    min_free_mib: int,
    max_gpu_util: int | None,
    max_cpu_load: float | None,
    run_id: str,
    run_dir: Path,
    agent_spec: str,
    agent_kvs: list[str],
    startup_timeout: float,
    episode_timeout: float,
    infer_recv_timeout: float,
    llm_cfg: dict[str, str],
    stop_event: threading.Event,
    result: dict,
) -> dict:
    cn = row["config_name"]
    t0 = time.monotonic()
    processes: list[subprocess.Popen] = []
    logs = []
    short_tmp: Path | None = None
    local_bench_parent: Path | None = None
    local_bench_dir: Path | None = None
    bench_dir = run_dir / "benchmark_output"
    synced_bench = False
    try:
        verify_sources(SIM_PKG, [row])
        ok_gpu, gpu_msg = check_gpu_ready(
            gpu_id, min_free_mib=min_free_mib, max_gpu_util=max_gpu_util, max_cpu_load=max_cpu_load
        )
        if not ok_gpu:
            raise RuntimeError(gpu_msg)
        if not check_port_free(port):
            raise RuntimeError(f"Port 127.0.0.1:{port} already in use")

        actor_cmd, actor_env = _build_native_actor_cmd_env(
            row,
            run_dir=run_dir,
            port=port,
            agent_spec=agent_spec,
            agent_kvs=agent_kvs,
            infer_recv_timeout=infer_recv_timeout,
            llm_cfg=llm_cfg,
        )

        bench_dir = run_dir / "benchmark_output"
        (run_dir / "tmp").mkdir(parents=True, exist_ok=True)
        GENIESIM4_WARP_CACHE.mkdir(parents=True, exist_ok=True)
        slot_dir = _prepare_geniesim4_slot(host_tag, gpu_id, port, "libuipc", ugid=None)
        short_tmp = _make_short_dir("gs4_tmp", port, run_id, ugid=None)
        local_bench_dir = _make_short_dir("gs4_out", port, run_id, ugid=None)

        boot_code = (
            "import json, sys; "
            "from season2_eval.native import install; "
            "install(json.loads(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]); "
            "from geniesim_benchmark.libuipc.runner import main; "
            "raise SystemExit(main(sys.argv[5:]))"
        )
        sim_cmd = [
            str(GENIESIM4_ENV / "bin/python"),
            "-c",
            boot_code,
            json.dumps(row),
            run_id,
            str(run_dir / "native_event.json"),
            str(SIM_PKG),
            "--config",
            str(SIM_PKG / "config" / f"{cn}.yaml"),
            "--repo-root",
            str(ROOT / "third_party/genie_sim"),
            "--assets-root",
            str(ASSETS_ROOT),
            f"--benchmark.infer_host=127.0.0.1:{port}",
            f"--benchmark.output_dir={local_bench_dir}",
            "--benchmark.num_instances=1",
            "--benchmark.num_episode=1",
            "--benchmark.resume=false",
            "--benchmark.record=false",
            "--app.headless=true",
            f"--wait-timeout={max(900, int(startup_timeout))}",
            f"--infer-timeout={max(120, int(infer_recv_timeout))}",
        ]
        atomic_json(run_dir / "commands.json", {"actor": actor_cmd, "simulator": sim_cmd})

        result["phase"] = "startup"
        actor_log = (run_dir / "actor.log").open("w", encoding="utf-8")
        logs.append(actor_log)
        actor_proc = _register_proc(
            subprocess.Popen(
                actor_cmd,
                cwd=str(HERE),
                env=actor_env,
                stdout=actor_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )
        processes.append(actor_proc)
        wait_port_open("127.0.0.1", port, actor_proc, min(startup_timeout, 60.0), stop_event)

        sim_env = _build_geniesim4_env(
            gpu_id=gpu_id,
            port=port,
            run_dir=run_dir,
            slot_dir=slot_dir,
            warp_cache_dir=GENIESIM4_WARP_CACHE,
            tmp_dir=short_tmp,
        )
        sim_log = (run_dir / "simulator.log").open("w", encoding="utf-8")
        logs.append(sim_log)
        sim_proc = _register_proc(
            subprocess.Popen(
                sim_cmd,
                cwd=str(run_dir),
                env=sim_env,
                stdout=sim_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )
        processes.append(sim_proc)

        result["phase"] = "episode"
        _await_episode_procs(sim_proc, actor_proc, run_dir, episode_timeout, stop_event)

        if local_bench_dir is not None and local_bench_dir.exists():
            _sync_dir_to_cpfs(local_bench_dir, bench_dir)
            synced_bench = True
        parsed = parse_directory(bench_dir, run_id, row)
        native_details = extract_native_details(bench_dir)
        _merge_parsed_result(result, parsed, native_details)
        result["status"] = "completed"
        result["phase"] = "complete"
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, (InterruptedError, KeyboardInterrupt)):
            result["status"] = "interrupted"
    finally:
        for proc in reversed(processes):
            try:
                terminate_proc_group(proc)
            except Exception as err:
                result.setdefault("cleanup_errors", []).append(str(err))
        for f in logs:
            try:
                f.close()
            except Exception:
                pass
        if local_bench_dir is not None:
            if not synced_bench and local_bench_dir.exists():
                try:
                    _sync_dir_to_cpfs(local_bench_dir, bench_dir)
                except Exception as err:
                    result.setdefault("cleanup_errors", []).append(f"bench_sync: {err}")
            shutil.rmtree(local_bench_parent or local_bench_dir, ignore_errors=True)
        if short_tmp is not None:
            shutil.rmtree(short_tmp, ignore_errors=True)
        result["elapsed_s"] = round(time.monotonic() - t0, 2)
    return result


def run_newton_task(
    row: dict,
    *,
    gpu_id: int,
    port: int,
    host_tag: str,
    min_free_mib: int,
    max_gpu_util: int | None,
    max_cpu_load: float | None,
    run_id: str,
    run_dir: Path,
    agent_spec: str,
    agent_kvs: list[str],
    startup_timeout: float,
    episode_timeout: float,
    infer_recv_timeout: float,
    llm_cfg: dict[str, str],
    stop_event: threading.Event,
    result: dict,
) -> dict:
    cn = row["config_name"]
    t0 = time.monotonic()
    processes: list[subprocess.Popen] = []
    logs = []
    short_tmp: Path | None = None
    local_bench_parent: Path | None = None
    local_bench_dir: Path | None = None
    bench_dir = run_dir / "benchmark_output"
    synced_bench = False
    try:
        verify_sources(SIM_PKG, [row])
        ok_gpu, gpu_msg = check_gpu_ready(
            gpu_id, min_free_mib=min_free_mib, max_gpu_util=max_gpu_util, max_cpu_load=max_cpu_load
        )
        if not ok_gpu:
            raise RuntimeError(gpu_msg)
        if not check_port_free(port):
            raise RuntimeError(f"Port 127.0.0.1:{port} already in use")

        actor_cmd, actor_env = _build_native_actor_cmd_env(
            row,
            run_dir=run_dir,
            port=port,
            agent_spec=agent_spec,
            agent_kvs=agent_kvs,
            infer_recv_timeout=infer_recv_timeout,
            llm_cfg=llm_cfg,
        )

        # Clean stale chef scene assembly dir before launch to avoid CPFS ESTALE during manifest polling
        scenes_dir = ASSETS_ROOT / "scenes"
        scenes_dir.mkdir(parents=True, exist_ok=True)
        for stale in scenes_dir.glob("scene_wuji_chef_reset_*"):
            shutil.rmtree(stale, ignore_errors=True)

        ugid = _resolve_nonroot_ugid(scenes_dir)
        bench_dir = run_dir / "benchmark_output"
        (run_dir / "tmp").mkdir(parents=True, exist_ok=True)
        warp_dir = GENIESIM4_WARP_CACHE_NONROOT if ugid is not None else GENIESIM4_WARP_CACHE
        warp_dir.mkdir(parents=True, exist_ok=True)
        slot_dir = _prepare_geniesim4_slot(host_tag, gpu_id, port, "newton", ugid=ugid)
        short_tmp = _make_short_dir("gs4_tmp", port, run_id, ugid=ugid)
        local_bench_parent = _make_short_dir("gs4_out", port, run_id, ugid=ugid)
        local_bench_dir = local_bench_parent / "run"
        if ugid is not None:
            uid, gid = ugid
            _chown_tree(run_dir, uid, gid)
            try:
                os.chmod(run_dir, 0o775)
                os.chmod(run_dir / "tmp", 0o775)
            except OSError:
                pass
            try:
                if warp_dir.stat().st_uid != uid:
                    _chown_tree(warp_dir, uid, gid)
            except OSError:
                pass
            try:
                if scenes_dir.stat().st_gid != gid:
                    os.chown(scenes_dir, -1, gid)
                os.chmod(scenes_dir, 0o2775)
            except OSError:
                pass

        boot_code = (
            "import json, sys; "
            "from season2_eval.native import install; "
            "install(json.loads(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]); "
            "from geniesim_benchmark.newton.runner import main; "
            "raise SystemExit(main(sys.argv[5:]))"
        )
        sim_cmd = []
        if ugid is not None:
            sim_cmd.extend(["setpriv", f"--reuid={ugid[0]}", f"--regid={ugid[1]}", "--clear-groups"])
        # Note: keep YAML's headless: false so Newton starts its headless Isaac Sim snapshot renderer.
        sim_cmd.extend(
            [
                str(GENIESIM4_ENV / "bin/python"),
                "-c",
                boot_code,
                json.dumps(row),
                run_id,
                str(run_dir / "native_event.json"),
                str(SIM_PKG),
                "--config",
                str(SIM_PKG / "config" / f"{cn}.yaml"),
                "--assets-root",
                str(ASSETS_ROOT),
                "--infer-host",
                f"127.0.0.1:{port}",
                "--output-dir",
                str(local_bench_dir),
                "--episodes",
                "1",
                "--benchmark.num_instances",
                "1",
                "--benchmark.resume",
                "false",
                "--benchmark.record",
                "false",
            ]
        )
        atomic_json(run_dir / "commands.json", {"actor": actor_cmd, "simulator": sim_cmd})

        result["phase"] = "startup"
        actor_log = (run_dir / "actor.log").open("w", encoding="utf-8")
        logs.append(actor_log)
        actor_proc = _register_proc(
            subprocess.Popen(
                actor_cmd,
                cwd=str(HERE),
                env=actor_env,
                stdout=actor_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )
        processes.append(actor_proc)
        wait_port_open("127.0.0.1", port, actor_proc, min(startup_timeout, 60.0), stop_event)

        sim_env = _build_geniesim4_env(
            gpu_id=gpu_id,
            port=port,
            run_dir=run_dir,
            slot_dir=slot_dir,
            warp_cache_dir=warp_dir,
            tmp_dir=short_tmp,
        )
        sim_log = (run_dir / "simulator.log").open("w", encoding="utf-8")
        logs.append(sim_log)
        sim_proc = _register_proc(
            subprocess.Popen(
                sim_cmd,
                cwd=str(run_dir),
                env=sim_env,
                stdout=sim_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )
        processes.append(sim_proc)

        result["phase"] = "episode"
        _await_episode_procs(sim_proc, actor_proc, run_dir, episode_timeout, stop_event)

        if local_bench_dir is not None and local_bench_dir.exists():
            _sync_dir_to_cpfs(local_bench_dir, bench_dir)
            synced_bench = True
        parsed = parse_directory(bench_dir, run_id, row)
        native_details = extract_native_details(bench_dir)
        _merge_parsed_result(result, parsed, native_details)
        result["status"] = "completed"
        result["phase"] = "complete"
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, (InterruptedError, KeyboardInterrupt)):
            result["status"] = "interrupted"
    finally:
        for proc in reversed(processes):
            try:
                terminate_proc_group(proc)
            except Exception as err:
                result.setdefault("cleanup_errors", []).append(str(err))
        for f in logs:
            try:
                f.close()
            except Exception:
                pass
        if local_bench_dir is not None:
            if not synced_bench and local_bench_dir.exists():
                try:
                    _sync_dir_to_cpfs(local_bench_dir, bench_dir)
                except Exception as err:
                    result.setdefault("cleanup_errors", []).append(f"bench_sync: {err}")
            shutil.rmtree(local_bench_parent or local_bench_dir, ignore_errors=True)
        if short_tmp is not None:
            shutil.rmtree(short_tmp, ignore_errors=True)
        result["elapsed_s"] = round(time.monotonic() - t0, 2)
    return result


def make_run_dir(runs_root: Path, config_name: str) -> Path:
    runs_root.mkdir(parents=True, exist_ok=True)
    for _ in range(100):
        stamp = datetime.datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        cand = runs_root / f"{config_name}_{stamp}"
        try:
            cand.mkdir(exist_ok=False)
            return cand
        except FileExistsError:
            time.sleep(0.15)
    raise RuntimeError(f"Could not allocate unique run directory for {config_name}")


def run_single_task(
    row: dict,
    *,
    gpu_id: int,
    port: int,
    output_root: Path,
    agent_spec: str,
    agent_kvs: list[str],
    startup_timeout: float,
    episode_timeout: float,
    infer_recv_timeout: float,
    llm_cfg: dict[str, str],
    stop_event: threading.Event,
    host_tag: str = "local",
    min_free_mib: int = 20000,
    max_gpu_util: int | None = 15,
    max_cpu_load: float | None = None,
) -> dict:
    cn = row["config_name"]
    run_id = uuid.uuid4().hex
    run_dir = make_run_dir(output_root / "runs", cn)
    t0 = time.monotonic()

    result = {
        "run_id": run_id,
        "config_name": cn,
        "group": row["group"],
        "robot_config": row["robot_config"],
        "runtime": row["runtime"],
        "sub_task_name": row["sub_task_name"],
        "task_name": row["task_name"],
        "host": host_tag,
        "gpu": gpu_id,
        "port": port,
        "agent": agent_spec,
        "run_dir": str(run_dir),
        "status": "failed",
        "phase": "preflight",
        "e2e": None,
        "policy_budget_weighted": None,
    }
    atomic_json(run_dir / "selection.json", row)

    if row["runtime"] == "mujoco":
        result = run_mujoco_task(
            row,
            run_id=run_id,
            run_dir=run_dir,
            port=port,
            agent_spec=agent_spec,
            agent_kvs=agent_kvs,
            startup_timeout=startup_timeout,
            episode_timeout=episode_timeout,
            infer_recv_timeout=infer_recv_timeout,
            llm_cfg=llm_cfg,
            stop_event=stop_event,
            result=result,
        )
        atomic_json(run_dir / "result.json", result)
        atomic_json(output_root / "results" / f"{cn}.json", result)
        return result

    if row["runtime"] == "libuipc":
        result = run_libuipc_task(
            row,
            gpu_id=gpu_id,
            port=port,
            host_tag=host_tag,
            min_free_mib=min_free_mib,
            max_gpu_util=max_gpu_util,
            max_cpu_load=max_cpu_load,
            run_id=run_id,
            run_dir=run_dir,
            agent_spec=agent_spec,
            agent_kvs=agent_kvs,
            startup_timeout=startup_timeout,
            episode_timeout=episode_timeout,
            infer_recv_timeout=infer_recv_timeout,
            llm_cfg=llm_cfg,
            stop_event=stop_event,
            result=result,
        )
        atomic_json(run_dir / "result.json", result)
        atomic_json(output_root / "results" / f"{cn}.json", result)
        return result

    if row["runtime"] == "newton":
        result = run_newton_task(
            row,
            gpu_id=gpu_id,
            port=port,
            host_tag=host_tag,
            min_free_mib=min_free_mib,
            max_gpu_util=max_gpu_util,
            max_cpu_load=max_cpu_load,
            run_id=run_id,
            run_dir=run_dir,
            agent_spec=agent_spec,
            agent_kvs=agent_kvs,
            startup_timeout=startup_timeout,
            episode_timeout=episode_timeout,
            infer_recv_timeout=infer_recv_timeout,
            llm_cfg=llm_cfg,
            stop_event=stop_event,
            result=result,
        )
        atomic_json(run_dir / "result.json", result)
        atomic_json(output_root / "results" / f"{cn}.json", result)
        return result

    processes: list[subprocess.Popen] = []
    logs = []
    try:
        verify_sources(SIM_PKG, [row])
        ok_gpu, gpu_msg = check_gpu_ready(
            gpu_id, min_free_mib=min_free_mib, max_gpu_util=max_gpu_util, max_cpu_load=max_cpu_load
        )
        if not ok_gpu:
            raise RuntimeError(gpu_msg)
        if not check_port_free(port):
            raise RuntimeError(f"Port 127.0.0.1:{port} already in use")

        isolated, relocations = prepare_isolated_compat(run_dir, row, gpu_id, host_tag, port=port)
        atomic_json(
            run_dir / "compatibility.json",
            {
                "gpu": gpu_id,
                "port": port,
                "relocations_count": len(relocations),
                "boot_hash": hashlib.sha256((COMPAT_ROOT / "boot_task_s2.py").read_bytes()).hexdigest(),
                "hook_hash": hashlib.sha256((COMPAT_ROOT / "capture_hook_s2.py").read_bytes()).hexdigest(),
            },
        )

        # Simulator environment: NEVER set CUDA_VISIBLE_DEVICES (Isaac 4.5 uses active_gpu=DEX_GPU).
        sim_env = os.environ.copy()
        sim_env.pop("CUDA_VISIBLE_DEVICES", None)
        sim_env.pop("OUTPUT_DIR", None)
        sim_env.update(
            DEX_PORT=str(port),
            DEX_GPU=str(gpu_id),
            DEX_RUN_DIR=str(run_dir),
            DEX_COMPAT_ROOT=str(isolated),
            DEX_RUN_ID=run_id,
            DEX_SELECTION=str(run_dir / "selection.json"),
            GENIESIM_BENCHMARK_OUTPUT_ROOT=str(run_dir / "benchmark_output"),
            GENIESIM_INFER_RECV_TIMEOUT_SEC=str(infer_recv_timeout),
            ISAAC_LIMIT_CPU_THREADS="10",
            OMP_NUM_THREADS="4",
            IK_SIDECAR_TIMEOUT=os.environ.get("IK_SIDECAR_TIMEOUT", "60"),
            PYTHONPATH="/isaac-sim/exts/isaacsim.ros2.bridge/humble/rclpy",
            ROS_DISTRO="humble",
            RMW_IMPLEMENTATION="rmw_fastrtps_cpp",
            ROS_DOMAIN_ID=str(10 + (int(port) % 89)),
            ROS_LOCALHOST_ONLY="1",
            PYTHONDONTWRITEBYTECODE="1",
            XDG_CACHE_HOME=str(isolated / "cache"),
            CUDA_CACHE_PATH=str(isolated / "cuda_cache"),
            TMPDIR=str(isolated / "tmp"),
            NO_PROXY="127.0.0.1,localhost",
            no_proxy="127.0.0.1,localhost",
        )
        ld_parts = ["/isaac-sim/exts/isaacsim.ros2.bridge/humble/lib"]
        site_resolved = (isolated / "site").resolve()
        if site_resolved.name == "site_py311":
            rtree_libs = site_resolved / "rtree.libs"
            if rtree_libs.is_dir():
                spatial_libs = sorted(rtree_libs.glob("libspatialindex*.so*"))
                if spatial_libs:
                    sim_env["SPATIALINDEX_C_LIBRARY"] = str(spatial_libs[0])
                ld_parts.append(str(rtree_libs))
        ld_path = sim_env.get("LD_LIBRARY_PATH", "")
        if ld_path:
            ld_parts.append(ld_path)
        sim_env["LD_LIBRARY_PATH"] = ":".join(ld_parts)

        sim_cmd = [
            "/isaac-sim/python.sh",
            str(COMPAT_ROOT / "boot_task_s2.py"),
            "--config",
            str(SIM_PKG / "config" / f"{cn}.yaml"),
            "--benchmark.instance_ids",
            "0",
            "--benchmark.num_episode",
            "1",
            "--app.headless",
            "true",
            "--benchmark.infer_host",
            f"127.0.0.1:{port}",
        ]

        actor_cmd = [
            str(HERE / ".venv-fh/bin/python"),
            "-m",
            "rc.cli",
            "run",
            "--agent",
            agent_spec,
            "--serve",
            f"ws://127.0.0.1:{port}",
        ]
        if agent_spec != "hold":
            actor_cmd.extend(
                [
                    "--agent-kv",
                    f"robot_config={json.dumps(row['robot_config'])}",
                    "--agent-kv",
                    f"runtime={json.dumps(row['runtime'])}",
                    "--agent-kv",
                    f"output_root={json.dumps(str(run_dir / 'actor'))}",
                ]
            )
        for kv in agent_kvs:
            actor_cmd.extend(["--agent-kv", kv])

        atomic_json(run_dir / "commands.json", {"simulator": sim_cmd, "actor": actor_cmd})

        result["phase"] = "startup"
        sim_log = (run_dir / "simulator.log").open("w", encoding="utf-8")
        logs.append(sim_log)
        sim_proc = _register_proc(
            subprocess.Popen(
                sim_cmd,
                cwd=str(COMPAT_ROOT),
                env=sim_env,
                stdout=sim_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )
        processes.append(sim_proc)

        # Wait for valid payload_ready.msgpack before launching actor (saves VLM calls on boot errors).
        payload_path = run_dir / "payload_ready.msgpack"
        last_log_check = time.monotonic()
        while not payload_path.exists():
            if stop_event.is_set():
                raise InterruptedError("evaluation interrupted during startup")
            code = sim_proc.poll()
            if code is not None:
                err_exit = _sim_exit_error(code, run_dir / "simulator.log")
                if "transient_isaac_render_call_timeout" in str(err_exit):
                    raise RuntimeError("transient_isaac_render_call_timeout")
                raise RuntimeError(f"simulator exited before payload_ready (code={code})")
            now_t = time.monotonic()
            if now_t - last_log_check >= 5.0:
                last_log_check = now_t
                tail_txt = _tail_log_snippet(run_dir / "simulator.log")
                if "RenderCallTimeout" in tail_txt or "Cleaned up task result file after abort" in tail_txt:
                    raise RuntimeError("transient_isaac_render_call_timeout")
            if now_t - t0 >= startup_timeout:
                raise TimeoutError(f"simulator startup exceeded {startup_timeout}s")
            time.sleep(0.3)

        actor_env = os.environ.copy()
        actor_env.pop("CUDA_VISIBLE_DEVICES", None)
        actor_env.update(
            PYTHONDONTWRITEBYTECODE="1",
            NO_PROXY="127.0.0.1,localhost",
            no_proxy="127.0.0.1,localhost",
            PYTHONPATH=str(HERE) + (":" + actor_env["PYTHONPATH"] if actor_env.get("PYTHONPATH") else ""),
        )
        if agent_spec != "hold":
            actor_env.update(
                LLM_API=llm_cfg["api"],
                LLM_BASE_URL=llm_cfg["base_url"],
                LLM_MODEL=llm_cfg["model"],
                LLM_REASONING_EFFORT=llm_cfg["effort"],
            )
            if llm_cfg["api_key"]:
                actor_env["LLM_API_KEY"] = llm_cfg["api_key"]
            if llm_cfg["proxy"]:
                actor_env.update(
                    LLM_PROXY=llm_cfg["proxy"],
                    http_proxy=llm_cfg["proxy"],
                    https_proxy=llm_cfg["proxy"],
                    HTTP_PROXY=llm_cfg["proxy"],
                    HTTPS_PROXY=llm_cfg["proxy"],
                )
            else:
                for k in ("LLM_PROXY", "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
                    actor_env.pop(k, None)

        actor_log = (run_dir / "actor.log").open("w", encoding="utf-8")
        logs.append(actor_log)
        actor_proc = _register_proc(
            subprocess.Popen(
                actor_cmd,
                cwd=str(HERE),
                env=actor_env,
                stdout=actor_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        )
        processes.append(actor_proc)

        result["phase"] = "episode"
        _await_episode_procs(sim_proc, actor_proc, run_dir, episode_timeout, stop_event)

        bench_dir = run_dir / "benchmark_output" / row["task_name"] / row["sub_task_name"]
        parsed = parse_directory(bench_dir, run_id, row)
        native_details = extract_native_details(bench_dir)
        result.update(parsed)
        result.update(native_details)
        result["status"] = "completed"
        result["phase"] = "complete"
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, (InterruptedError, KeyboardInterrupt)):
            result["status"] = "interrupted"
    finally:
        for proc in reversed(processes):
            try:
                terminate_proc_group(proc)
            except Exception as err:
                result.setdefault("cleanup_errors", []).append(str(err))
        for f in logs:
            try:
                f.close()
            except Exception:
                pass
        result["elapsed_s"] = round(time.monotonic() - t0, 2)
        atomic_json(run_dir / "result.json", result)
        atomic_json(output_root / "results" / f"{cn}.json", result)
    return result


def build_summary(all_rows: list[dict], results_by_cfg: dict[str, dict]) -> tuple[dict, str]:
    records = [results_by_cfg[r["config_name"]] for r in all_rows if r["config_name"] in results_by_cfg]
    completed = [r for r in records if r.get("status") == "completed"]
    failed = [r for r in records if r.get("status") == "failed"]
    blocked = [r for r in records if r.get("status") == "blocked"]

    def _agg(sub: list[dict]) -> dict:
        comp = [x for x in sub if x.get("status") == "completed"]
        e2es = [float(x["e2e"]) for x in comp if x.get("e2e") is not None]
        pbs = [
            float(x["policy_budget_weighted"])
            for x in comp
            if x.get("policy_budget_weighted") is not None
        ]
        return {
            "total": len(sub),
            "completed": len(comp),
            "failed": sum(x.get("status") == "failed" for x in sub),
            "blocked": sum(x.get("status") == "blocked" for x in sub),
            "e2e_successes": int(sum(e2es)),
            "e2e_completed_mean": (sum(e2es) / len(e2es)) if e2es else None,
            "e2e_all_mean": (sum(e2es) / len(sub)) if sub else None,
            "policy_budget_weighted_mean": (sum(pbs) / len(pbs)) if pbs else None,
        }

    by_group = {}
    for g in ("finemanip", "crsemb", "wbc", "dexmanip"):
        sub = [r for r in records if r.get("group") == g]
        if sub:
            by_group[g] = _agg(sub)

    by_robot = {}
    for rc in sorted({r.get("robot_config", "") for r in records}):
        sub = [r for r in records if r.get("robot_config") == rc]
        by_robot[rc] = _agg(sub)

    summary = {
        "updated_at": datetime.datetime.now().astimezone().isoformat(),
        "overall": _agg(records),
        "by_group": by_group,
        "by_robot": by_robot,
        "counts": {"completed": len(completed), "failed": len(failed), "blocked": len(blocked)},
        "results": records,
    }

    lines = [
        "# RoboColiseum Season II Evaluation Summary",
        "",
        f"Updated: `{summary['updated_at']}`",
        "",
        "## Overall",
        "",
        "| Scope | Total | Completed | Failed | Blocked | E2E Pass | E2E (Completed) | E2E (All) | PolicyBudget Mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def _fmt_row(name: str, a: dict) -> str:
        e2e_c = f"{100.0 * a['e2e_completed_mean']:.1f}%" if a["e2e_completed_mean"] is not None else "-"
        e2e_a = f"{100.0 * a['e2e_all_mean']:.1f}%" if a["e2e_all_mean"] is not None else "-"
        pb_m = f"{a['policy_budget_weighted_mean']:.4f}" if a["policy_budget_weighted_mean"] is not None else "-"
        return f"| {name} | {a['total']} | {a['completed']} | {a['failed']} | {a['blocked']} | {a['e2e_successes']} | {e2e_c} | {e2e_a} | {pb_m} |"

    lines.append(_fmt_row("**ALL**", summary["overall"]))
    for g, a in by_group.items():
        lines.append(_fmt_row(f"track:{g}", a))
    lines.extend(["", "## By Embodiment", "", "| Robot Config | Total | Completed | Failed | Blocked | E2E Pass | E2E (Completed) | E2E (All) | PolicyBudget Mean |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for rc, a in by_robot.items():
        lines.append(_fmt_row(rc, a))

    lines.extend(["", "## Per-Task Results", "", "| Config | Track | Robot | Status | E2E | Weighted | Dispatches (Stage Budgets) | Time(s) | Note |", "|---|---|---|---|---:|---:|---|---:|---|"])
    for r in records:
        e2e_s = str(r.get("e2e")) if r.get("e2e") is not None else "-"
        pb_s = f"{r['policy_budget_weighted']:.4f}" if r.get("policy_budget_weighted") is not None else "-"
        sb = r.get("stage_budgets") or []
        disp = r.get("policy_dispatch_count")
        if disp is not None or sb:
            b_str = ",".join(f"{s.get('count')}/{s.get('baseline')}" for s in sb)
            d_str = f"{disp} [{b_str}]"
        else:
            d_str = "-"
        note = str(r.get("error") or r.get("reason") or "")[:120].replace("\n", " ")
        lines.append(
            f"| `{r['config_name']}` | {r['group']} | {r['robot_config']} | {r['status']} | {e2e_s} | {pb_s} | {d_str} | {r.get('elapsed_s', '-')} | {note} |"
        )
    return summary, "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", choices=("all", "finemanip", "crsemb", "wbc", "dexmanip"), default="all")
    ap.add_argument("--config", action="append", help="specific Season II config_name (repeatable)")
    ap.add_argument("--agent", default="agents.openrobotharness_s2.transport:make_agent")
    ap.add_argument("--agent-kv", action="append", default=[])
    ap.add_argument("--gpus", default="0,1,2,3,4,5")
    ap.add_argument("--allow-gpu7", action="store_true", help="allow scheduling workers onto GPU 7 (e.g. slave hosts)")
    ap.add_argument("--distributed", action="store_true", help="coordinate tasks via atomic NFS claims across multiple hosts")
    ap.add_argument("--min-free-mib", type=int, default=20000, help="minimum free GPU memory (MiB) required per worker")
    ap.add_argument("--max-gpu-util", type=int, default=15, help="max GPU utilization (%) allowed before starting a task; <=0 disables")
    ap.add_argument("--max-cpu-load", type=float, default=0.0, help="optional max 1-min host CPU load before starting a task; <=0 disables")
    ap.add_argument("--base-port", type=int, default=8990)
    ap.add_argument("--output-root", default=str(ROOT / "local_run/season2_harness_eval"))
    ap.add_argument("--startup-timeout", type=float, default=600.0)
    ap.add_argument("--startup-retries", type=int, default=1, help="retries for transient simulator startup failures")
    ap.add_argument("--infra-retries", type=int, default=2, help="max automatic retries/requeues per task for transient infra failures")
    ap.add_argument("--episode-timeout", type=float, default=3600.0)
    ap.add_argument("--infer-recv-timeout", type=float, default=600.0)
    ap.add_argument("--stagger-s", type=float, default=8.0, help="per-worker startup delay (seconds) before first launch")
    ap.add_argument("--resume", action="store_true", help="skip tasks already completed or blocked in output-root/results")
    ap.add_argument("--force-missing-assets", action="store_true")
    ap.add_argument("--include-blocked", action="store_true", help="write blocked entries for non-Isaac/missing-asset tasks in selected scope")
    args = ap.parse_args(argv)

    output_root = Path(args.output_root).expanduser().resolve()
    if not output_root.is_relative_to((ROOT / "local_run").resolve()):
        raise ValueError("output-root must live inside local_run")
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "results").mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()["entries"]
    rows = [
        r
        for r in manifest
        if r["season"] == 2 and (args.track == "all" or r["group"] == args.track)
    ]
    if args.config:
        wanted = set(args.config)
        rows = [r for r in rows if r["config_name"] in wanted]
        if {r["config_name"] for r in rows} != wanted:
            missing_cfgs = sorted(wanted - {r["config_name"] for r in rows})
            raise ValueError(f"Unknown Season II config(s): {missing_cfgs}")

    gpus = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    if not gpus or (not args.allow_gpu7 and any(g == 7 for g in gpus)):
        raise ValueError("GPUs must be non-empty and never include GPU 7 without --allow-gpu7 (perception services)")
    host_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", socket.gethostname())
    ensure_gpu_shader_caches(gpus, host_tag)

    llm_cfg = {
        "api": os.environ.get("LLM_API") or DEFAULT_LLM_API,
        "base_url": os.environ.get("LLM_BASE_URL") or DEFAULT_LLM_BASE_URL,
        "model": os.environ.get("LLM_MODEL") or DEFAULT_LLM_MODEL,
        "effort": os.environ.get("LLM_REASONING_EFFORT") or DEFAULT_LLM_EFFORT,
        "proxy": os.environ.get("LLM_PROXY")
        if "LLM_PROXY" in os.environ
        else (os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or DEFAULT_PROXY),
        "api_key": resolve_api_key(),
    }
    if args.agent != "hold" and not llm_cfg["api_key"]:
        raise RuntimeError("LLM_API_KEY / LLM_API_KEYS not found in environment")

    results_by_cfg: dict[str, dict] = {}
    if args.resume:
        for rf in (output_root / "results").glob("*.json"):
            try:
                rec = json.loads(rf.read_text(encoding="utf-8"))
                if rec.get("status") in ("completed", "blocked"):
                    results_by_cfg[rec["config_name"]] = rec
            except Exception:
                pass

    runnable: list[dict] = []
    for row in rows:
        cn = row["config_name"]
        if cn in results_by_cfg:
            continue
        runtime_err = check_runtime_blocker(row)
        if runtime_err is not None:
            rec = {
                "config_name": cn,
                "group": row["group"],
                "robot_config": row["robot_config"],
                "runtime": row["runtime"],
                "sub_task_name": row["sub_task_name"],
                "task_name": row["task_name"],
                "status": "blocked",
                "reason": runtime_err,
                "e2e": None,
                "policy_budget_weighted": None,
            }
            results_by_cfg[cn] = rec
            atomic_json(output_root / "results" / f"{cn}.json", rec)
            continue
        missing_assets = check_task_assets(row)
        if missing_assets and not args.force_missing_assets:
            rec = {
                "config_name": cn,
                "group": row["group"],
                "robot_config": row["robot_config"],
                "runtime": row["runtime"],
                "sub_task_name": row["sub_task_name"],
                "task_name": row["task_name"],
                "status": "blocked",
                "reason": "missing_asset: " + ", ".join(missing_assets),
                "e2e": None,
                "policy_budget_weighted": None,
            }
            results_by_cfg[cn] = rec
            atomic_json(output_root / "results" / f"{cn}.json", rec)
            continue
        runnable.append(row)

    summary_lock = threading.Lock()
    wanted_cfgs = {r["config_name"] for r in rows}

    def write_summary_locked() -> None:
        with summary_lock:
            merged = dict(results_by_cfg)
            for rf in (output_root / "results").glob("*.json"):
                try:
                    rec = json.loads(rf.read_text(encoding="utf-8"))
                    cn_r = rec.get("config_name")
                    if cn_r in wanted_cfgs and (cn_r not in merged or rec.get("status") == "completed"):
                        merged[cn_r] = rec
                except Exception:
                    pass
            s, md = build_summary(rows, merged)
            atomic_json(output_root / "summary.json", s)
            md_path = output_root / "summary.md"
            md_tmp = md_path.with_name(f".{md_path.name}.{host_tag}.{os.getpid()}.tmp")
            md_tmp.write_text(md, encoding="utf-8")
            os.replace(md_tmp, md_path)

    write_summary_locked()
    print(
        f"[eval] host={host_tag} distributed={args.distributed} total={len(rows)} "
        f"cached_or_blocked={len(results_by_cfg)} runnable={len(runnable)} "
        f"gpus={gpus} max_gpu_util={args.max_gpu_util}% max_cpu_load={args.max_cpu_load} "
        f"infra_retries={max(0, int(args.startup_retries), int(args.infra_retries))} "
        f"agent={args.agent} model={llm_cfg['model']}",
        flush=True,
    )

    stop_event = threading.Event()
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sig(signum, frame):
        stop_event.set()

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    task_q: queue.Queue[dict] = queue.Queue()
    for row in runnable:
        task_q.put(row)

    claims_dir = output_root / "claims"
    if args.distributed:
        claims_dir.mkdir(parents=True, exist_ok=True)
    lock_ttl_s = float(args.startup_timeout) + float(args.episode_timeout) + 120.0

    def _try_claim(cn: str) -> bool:
        if not args.distributed:
            return True
        if (output_root / "results" / f"{cn}.json").is_file() and args.resume:
            return False
        lock_path = claims_dir / f"{cn}.lock"
        for attempt in range(2):
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                try:
                    os.write(fd, f"{host_tag} pid={os.getpid()} ts={time.time():.3f}\n".encode("utf-8"))
                finally:
                    os.close(fd)
                return True
            except FileExistsError:
                try:
                    age = time.time() - lock_path.stat().st_mtime
                except FileNotFoundError:
                    continue
                if age > lock_ttl_s and attempt == 0:
                    try:
                        lock_path.unlink(missing_ok=True)
                        continue
                    except OSError:
                        return False
                return False
        return False

    infra_attempts: dict[str, int] = {}
    max_infra_retries = max(0, int(args.startup_retries), int(args.infra_retries))

    def worker(worker_idx: int, gpu_id: int) -> None:
        port = args.base_port + worker_idx
        stagger = max(0.0, float(args.stagger_s)) * float(worker_idx)
        if stagger > 0.0:
            deadline = time.monotonic() + stagger
            while time.monotonic() < deadline:
                if stop_event.wait(min(0.5, max(0.0, deadline - time.monotonic()))):
                    return
        while not stop_event.is_set():
            ok_gpu, gpu_msg = check_gpu_ready(
                gpu_id,
                min_free_mib=args.min_free_mib,
                max_gpu_util=args.max_gpu_util,
                max_cpu_load=args.max_cpu_load,
            )
            wait_rounds = 0
            while not ok_gpu and not stop_event.is_set():
                if task_q.empty() or wait_rounds >= 20:
                    print(f"[worker {worker_idx} {host_tag} gpu={gpu_id}] RETIRE {gpu_msg}", flush=True)
                    return
                print(
                    f"[worker {worker_idx} {host_tag} gpu={gpu_id}] PAUSE {gpu_msg}; retry in 30s",
                    flush=True,
                )
                if stop_event.wait(30.0):
                    return
                wait_rounds += 1
                ok_gpu, gpu_msg = check_gpu_ready(
                    gpu_id,
                    min_free_mib=args.min_free_mib,
                    max_gpu_util=args.max_gpu_util,
                    max_cpu_load=args.max_cpu_load,
                )

            try:
                row = task_q.get_nowait()
            except queue.Empty:
                return
            cn = row["config_name"]
            if not _try_claim(cn):
                task_q.task_done()
                continue
            print(f"[worker {worker_idx} {host_tag} gpu={gpu_id} port={port}] START {cn}", flush=True)
            rec: dict = {}
            local_budget = (max_infra_retries + 1) if len(gpus) <= 1 else 1
            for retry_idx in range(local_budget):
                with summary_lock:
                    prior_att = infra_attempts.get(cn, 0)
                cur_port = port + 100 * (retry_idx + prior_att)
                while (retry_idx > 0 or prior_att > 0) and (not check_port_free(cur_port)):
                    cur_port += 1
                rec = run_single_task(
                    row,
                    gpu_id=gpu_id,
                    port=cur_port,
                    output_root=output_root,
                    agent_spec=args.agent,
                    agent_kvs=args.agent_kv,
                    startup_timeout=args.startup_timeout,
                    episode_timeout=args.episode_timeout,
                    infer_recv_timeout=args.infer_recv_timeout,
                    llm_cfg=llm_cfg,
                    stop_event=stop_event,
                    host_tag=host_tag,
                    min_free_mib=args.min_free_mib,
                    max_gpu_util=args.max_gpu_util,
                    max_cpu_load=args.max_cpu_load,
                )
                if len(gpus) <= 1 and is_transient_infra_error(rec) and not stop_event.is_set():
                    with summary_lock:
                        att_now = infra_attempts.get(cn, 0)
                        can_retry = att_now < max_infra_retries
                        if can_retry:
                            infra_attempts[cn] = att_now + 1
                            results_by_cfg.pop(cn, None)
                    if can_retry:
                        print(
                            f"[worker {worker_idx} {host_tag} gpu={gpu_id}] RETRY {cn} ({att_now + 1}/{max_infra_retries}) "
                            f"after transient infra error: {str(rec.get('error', ''))[:120]}",
                            flush=True,
                        )
                        (output_root / "results" / f"{cn}.json").unlink(missing_ok=True)
                        if stop_event.wait(10.0):
                            break
                        continue
                break

            err_msg = str(rec.get("error", ""))
            if (
                rec.get("status") == "failed"
                and rec.get("phase") == "preflight"
                and ("GPU" in err_msg or "host load1" in err_msg)
            ):
                print(
                    f"[worker {worker_idx} {host_tag} gpu={gpu_id}] REQUEUE {cn} after preflight gate: {err_msg}",
                    flush=True,
                )
                with summary_lock:
                    results_by_cfg.pop(cn, None)
                (output_root / "results" / f"{cn}.json").unlink(missing_ok=True)
                if args.distributed:
                    (claims_dir / f"{cn}.lock").unlink(missing_ok=True)
                task_q.put(row)
                task_q.task_done()
                if stop_event.wait(30.0):
                    return
                continue

            if len(gpus) > 1 and is_transient_infra_error(rec) and not stop_event.is_set():
                with summary_lock:
                    att_now = infra_attempts.get(cn, 0)
                    can_requeue = att_now < max_infra_retries
                    if can_requeue:
                        infra_attempts[cn] = att_now + 1
                        results_by_cfg.pop(cn, None)
                if can_requeue:
                    print(
                        f"[worker {worker_idx} {host_tag} gpu={gpu_id}] REQUEUE {cn} ({att_now + 1}/{max_infra_retries}) "
                        f"after transient infra error: {err_msg[:120]}",
                        flush=True,
                    )
                    (output_root / "results" / f"{cn}.json").unlink(missing_ok=True)
                    if args.distributed:
                        (claims_dir / f"{cn}.lock").unlink(missing_ok=True)
                    task_q.put(row)
                    task_q.task_done()
                    if stop_event.wait(15.0):
                        return
                    continue

            with summary_lock:
                results_by_cfg[cn] = rec
            write_summary_locked()
            print(
                f"[worker {worker_idx} {host_tag} gpu={gpu_id}] DONE {cn} status={rec['status']} "
                f"e2e={rec.get('e2e')} pb={rec.get('policy_budget_weighted')} "
                f"disp={rec.get('policy_dispatch_count')} elapsed={rec.get('elapsed_s')}s "
                f"err={err_msg[:100]}",
                flush=True,
            )
            task_q.task_done()

    try:
        n_workers = min(len(gpus), max(1, len(runnable)))
        if runnable:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [pool.submit(worker, i, gpus[i]) for i in range(n_workers)]
                for fut in as_completed(futs):
                    fut.result()
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        write_summary_locked()

    final_summary = json.loads((output_root / "summary.json").read_text(encoding="utf-8"))
    print("=== FINAL SUMMARY ===", flush=True)
    print(json.dumps(final_summary["overall"], indent=2), flush=True)
    return 1 if final_summary["counts"]["failed"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
