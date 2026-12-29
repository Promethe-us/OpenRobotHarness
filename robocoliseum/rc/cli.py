"""Command-line entry point: `scripts/rc <command>`.

  rc env                     what is installed / reachable / missing
  rc login                   e-mail + password -> CHALLENGE_TOKEN in the state file (0600)
  rc whoami | rc quota       account profile and today's submission quota
  rc boards | rc top5        public Season I leaderboards
  rc submit --board B        create a job (consumes one daily slot; asks first unless --yes)
  rc jobs | rc result | rc log
  rc run --agent NAME        dial the tunnel for the job in the state file
  rc mock --agent NAME       drive an agent with the local mock world (no platform, no quota)
  rc gateway                 standalone mock tunnel gateway to rehearse `rc run`
  rc selfcheck               official check_inference.py against an agent served locally
  rc test                    unit tests

Secrets are read from the environment (CHALLENGE_EMAIL/CHALLENGE_PASSWORD, LLM_API_KEY, ...) or
a 0600 credentials file; they are never accepted as command-line arguments.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # robocoliseum/
WORKSPACE = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rc import mock, platform, tunnel  # noqa: E402
from rc.corobot import decode_request, encode_error, encode_result  # noqa: E402

log = logging.getLogger("rc")

AGENTS = {  # name -> (module, factory)
    "hold": ("agents.hold", "HoldAgent"),
}
BOARDS = platform.SEASON_I_BOARDS


def make_agent(spec: str, **kw):
    """`hold` or `path/to/file.py:Factory` (keyword args come from --agent-kv key=value)."""
    module_name, _, factory = spec.partition(":")
    if not factory:
        module_name, factory = AGENTS[spec]
        module = importlib.import_module(module_name)
    elif module_name.endswith(".py"):
        path = Path(module_name).resolve()
        loaded = importlib.util.spec_from_file_location("rc_agent_" + path.stem, path)
        module = importlib.util.module_from_spec(loaded)
        sys.path.insert(0, str(path.parent))
        loaded.loader.exec_module(module)
    else:
        module = importlib.import_module(module_name)
    return getattr(module, factory)(**kw)


def parse_kv(items: list[str] | None) -> dict:
    out = {}
    for item in items or []:
        key, _, value = item.partition("=")
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(threadName)s %(name)s %(message)s")


# ------------------------------------------------------------------------- env
def cmd_env(args) -> int:
    def yes(no): return "ok  " if no else "MISSING"
    print(f"{yes((ROOT / '.venv' / 'bin' / 'python').exists())} venv: {ROOT / '.venv'} ({sys.version.split()[0]})")
    try:
        skills = tunnel.skills_dir()
        print(f"ok   official skills: {skills}")
    except FileNotFoundError as exc:
        print(f"MISSING official skills: {exc}")
    pkg = WORKSPACE / "third_party" / "genie_sim" / "source" / "geniesim_benchmark" / "src" / "geniesim_benchmark"
    version = (WORKSPACE / "third_party" / "genie_sim" / "VERSION").read_text().strip() if (WORKSPACE / "third_party" / "genie_sim" / "VERSION").is_file() else None
    print(f"{yes(pkg.is_dir())} genie_sim checkout: {WORKSPACE / 'third_party' / 'genie_sim'} (VERSION {version})")
    print(f"{yes(shutil.which('docker'))} docker (required only for a LOCAL Genie Sim; hosted evaluation runs on the platform)")
    state = platform.read_state()
    print(f"{yes(bool(state.get('CHALLENGE_TOKEN')))} CHALLENGE_TOKEN in {platform.STATE_FILE}")
    job = state.get("JOB_ID"), state.get("JOB_BOARD"), state.get("JOB_UUID", "")[:8], state.get("PARALLELISM")
    print(f"     job in state: id={job[0]} board={job[1]} uuid={job[2]}… parallelism={job[3]}")
    for var in ("http_proxy", "https_proxy", "no_proxy"):
        print(f"     {var}={os.environ.get(var, '')}")
    for port, name in ((18300, "SAM3"), (18310, "LoMa (optional)"), (18315, "CoTracker3"), (18320, "RoMaV2"), (18395, "cuRobo")):
        try:
            import socket

            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                ok = True
        except OSError:
            ok = False
        print(f"{yes(ok)} perception service {name} on 127.0.0.1:{port}")
    return 0


# ---------------------------------------------------------------------- auth
def cmd_login(args) -> int:
    email, password = platform.load_credentials()
    try:
        reply = platform.login(email, password)
    except platform.PlatformError as exc:
        print(f"login failed: {exc}", file=sys.stderr)
        return 1
    if reply.get("status") != "ok" or not reply.get("token"):
        print(f"login failed: {json.dumps(reply)[:300]}", file=sys.stderr)
        return 1
    platform.save_var("CHALLENGE_TOKEN", reply["token"])
    print(f"CHALLENGE_TOKEN saved to {platform.STATE_FILE} (len {len(reply['token'])})")
    return cmd_whoami(args)


def cmd_whoami(args) -> int:
    tok = platform.token()
    user = platform.current_user(tok)
    keep = ("name", "email", "organization", "model_name", "model_name_approved", "model_type", "pending_change", "max_concurrent_cases", "role")
    print(json.dumps({k: user.get(k) for k in keep}, indent=2, ensure_ascii=False))
    ready = user.get("model_name_approved") is True and user.get("model_type") in ("policy", "agent")
    print(f"\nsubmission allowed: {ready}" + ("" if ready else "  (needs an approved model name and a model_type of policy/agent)"))
    return 0


def cmd_quota(args) -> int:
    print(json.dumps(platform.submission_quota(platform.token()), indent=2))
    return 0


# ----------------------------------------------------------------- leaderboard
def cmd_boards(args) -> int:
    for board in BOARDS:
        data = platform.leaderboard(board, args.type, per_page=args.top)
        print(f"\n== {board} [{args.type}] users={data.get('total')}")
        for item in data.get("items", [])[: args.top]:
            print(f"  #{item.get('rank'):>2} {item.get('model_name')!r:36} score={item.get('score')} org={item.get('organization')!r}")
    return 0


def cmd_top5(args) -> int:
    print(json.dumps(platform.top5(args.season, args.type), indent=1, ensure_ascii=False))
    return 0


# ------------------------------------------------------------------ jobs
def cmd_submit(args) -> int:
    tok = platform.token()
    quota = platform.submission_quota(tok)
    user = platform.current_user(tok)
    print(f"profile: model_name={user.get('model_name')!r} approved={user.get('model_name_approved')} model_type={user.get('model_type')!r}")
    print(f"quota today: {json.dumps(quota)}")
    if user.get("model_name_approved") is not True or user.get("model_type") not in ("policy", "agent"):
        print("stop: the account profile is not ready for submission (see challenge-submit-job Step 1b).", file=sys.stderr)
        return 2
    if quota.get("remaining") == 0:
        print("stop: no submission slot left today (resets at Beijing midnight).", file=sys.stderr)
        return 2
    state = platform.read_state()
    if state.get("JOB_ID"):
        try:
            previous = platform.find_job(tok, int(state["JOB_ID"]), int(state.get("JOB_SEASON", "1")))
            print(f"note: state file holds job {state['JOB_ID']} ({previous.get('board')}, {previous.get('detailed_status')}); "
                  f"submitting overwrites it — it stays queryable under `rc jobs`.")
        except platform.PlatformError:
            print(f"note: state file holds job {state['JOB_ID']}, which is no longer listed.")
    body = {"name": args.name, "config": {"board": args.board}}
    print(f"\nPOST /api/challenge/job  {json.dumps(body)}  (one daily slot: {quota.get('used')} used / {quota.get('remaining')} remaining)")
    if not args.yes and input("type 'yes' to submit: ").strip().lower() != "yes":
        print("cancelled")
        return 3
    job = platform.submit_job(tok, name=args.name, board=args.board)
    fields = platform.record_job(job)
    print(f"\njob {fields['JOB_ID']} uuid={fields['JOB_UUID']} board={fields['JOB_BOARD']} parallelism={fields['PARALLELISM']}")
    print(f"tunnel endpoint: {fields['TUNNEL_ENDPOINT'] or '(empty: retry `rc endpoint` in a few seconds)'}")
    print(f"next: rc run --agent <name>   (starts {fields['PARALLELISM']} tunnel process(es) at most)")
    return 0


def cmd_endpoint(args) -> int:
    print(json.dumps(platform.tunnel_endpoint(platform.token())))
    return 0


def cmd_jobs(args) -> int:
    listing = platform.list_jobs(platform.token(), args.season, per_page=args.top)
    print(f"season={args.season} total={listing.get('total')}")
    for item in listing.get("items", [])[: args.top]:
        progress = item.get("progress") or {}
        print(f"  id={item.get('id'):<5} {item.get('board'):<12} {item.get('detailed_status'):<22} "
              f"{progress.get('done')}/{progress.get('total')} score={item.get('score')} {item.get('name')!r} {item.get('created_at')}")
    return 0


def cmd_result(args) -> int:
    print(json.dumps(platform.job_result(platform.token(), args.job_id), indent=1, ensure_ascii=False))
    return 0


def cmd_log(args) -> int:
    data = platform.job_log(platform.token(), args.job_id)
    print(json.dumps({k: data.get(k) for k in ("failure_reason", "status", "case_id", "run_instance_id", "result")}, indent=1)[:4000])
    return 0


# -------------------------------------------------------------------- run
def cmd_run(args) -> int:
    if args.serve:
        # plain CoRobot server for a simulator that dials us directly (local benchmark): no platform state involved
        return _serve(args)
    state = platform.read_state(Path(args.state_file) if args.state_file else None)
    for key in ("JOB_UUID",):
        if not state.get(key):
            print(f"{key} missing from the state file; run `rc submit` first", file=sys.stderr)
            return 2
    endpoint = state.get("TUNNEL_ENDPOINT") or platform.tunnel_endpoint(platform.token()).get("url", "")
    if not endpoint.startswith(("ws://", "wss://")):
        print("no tunnel endpoint returned by the platform; retry later", file=sys.stderr)
        return 2
    token = state.get("JOB_TOKEN") or state.get("CHALLENGE_TOKEN")
    slots = [str(s) for s in args.slots.split(",")] if args.slots else [str(i) for i in range(args.parallel)]
    state_dir = ROOT / "state" / "agents"
    log_dir = ROOT / "runs" / time.strftime("%Y%m%dT%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    children = []
    for slot in slots:
        cmd = [sys.executable, "-m", "rc.cli", "run", "--agent", args.agent, "--slot-only", slot,
               "--state-file", str(Path(args.state_file).resolve() if args.state_file else platform.STATE_FILE)]
        for kv in args.agent_kv or []:
            cmd += ["--agent-kv", kv]
        out = open(log_dir / f"agent_{slot}.log", "w")
        env = dict(os.environ, PYTHONPATH=str(ROOT) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""))
        children.append((subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=ROOT, env=env), out, slot))
        print(f"slot {slot}: pid {children[-1][0].pid} log {log_dir / f'agent_{slot}.log'}")
    print("agents launched; keep them running until the job reaches completed/failed (`rc jobs`). Ctrl-C stops them.")
    try:
        codes = [child.wait() for child, _, _ in children]
    except KeyboardInterrupt:
        for child, _, _ in children:
            child.terminate()
        codes = [child.wait() for child, _, _ in children]
    finally:
        for _, out, _ in children:
            out.close()
    print("exit codes:", dict(zip(slots, codes)), "(0 drain, 1 failure, 2 rejected by gateway)")
    return max(codes)


def _serve(args) -> int:
    """`run --serve ws://HOST:PORT`: the agent as a CoRobot inference server a local simulator dials directly."""
    agent = make_agent(args.agent, **parse_kv(args.agent_kv))
    setup_logging(args.verbose)
    print(f"serving {agent.name} on {args.serve}", flush=True)
    asyncio.run(tunnel.serve_ws(agent, *(args.serve.split("://", 1)[1].rsplit(":", 1))))
    return 0


def run_slot(args) -> int:
    state_file = Path(args.state_file) if args.state_file else platform.STATE_FILE
    state = platform.read_state(state_file)
    endpoint = state.get("TUNNEL_ENDPOINT") or platform.tunnel_endpoint(platform.token()).get("url", "")
    token = state.get("JOB_TOKEN") or state.get("CHALLENGE_TOKEN")
    setup_logging(args.verbose)
    agent = make_agent(args.agent, **parse_kv(args.agent_kv))
    print(f"agent={agent.name} slot={args.slot_only} job={state.get('JOB_ID')} board={state.get('JOB_BOARD')}", flush=True)
    return tunnel.run(agent, tunnel_url=endpoint, token=token, job_uuid=state["JOB_UUID"], slot=args.slot_only,
                      state_dir=ROOT / "state" / "agents")


# -------------------------------------------------------------------- mock
def world_factory(args):
    """Create the local protocol-test world."""
    def make_toy():
        return mock.MockWorld(fixture_images=mock.fixture_images(args.fixture) if args.fixture else None)

    return make_toy


def cmd_mock(args) -> int:
    setup_logging(args.verbose)
    agent = make_agent(args.agent, **parse_kv(args.agent_kv))
    base_world = world_factory(args)
    worlds = []

    def make_world():  # every session gets its own world; the summaries below are read back from them
        worlds.append(base_world())
        return worlds[-1]

    gateway = mock.TunnelGateway(token="mock-token", job_uuid="00000000-0000-4000-8000-000000000000",
                                 episodes_per_session=args.episodes, make_world=make_world,
                                 infer_timeout=args.timeout, resend=not args.no_resend)

    async def scenario():
        import contextlib

        import websockets

        async with websockets.serve(gateway.handler, "127.0.0.1", 0, process_request=gateway.process_request) as server:
            gateway.url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/api/challenge/tunnel"
            code = await tunnel.run_tunnel(agent, tunnel_url=gateway.url, token="mock-token", job_uuid=gateway.job_uuid,
                                           slot="mock", state_dir=tempfile.mkdtemp())
        return code

    code = asyncio.run(scenario())
    for i, s in enumerate(gateway.summaries):
        stages = ", ".join(f"{st['name']}={st['score']} ({st['dispatches']} dispatches, x{st['factor']:.2f})" for st in s["stages"])
        print(f"episode {i}: {stages} | dispatches={s['dispatches']} steps={s['steps']} e2e={s['e2e']} "
              f"process={s['process']:.2f} bonus_eligible={s['bonus_eligible']}")
    print(f"agent totals: {agent.totals}  exit={code}")
    return code


def cmd_gateway(args) -> int:
    """Standalone mock tunnel gateway, so `rc run` can be rehearsed without the platform."""
    import websockets

    make_world = world_factory(args)

    gateway = mock.TunnelGateway(token=args.token, job_uuid=args.job_uuid, parallelism=args.parallelism,
                                 episodes_per_session=args.episodes, make_world=make_world, infer_timeout=args.timeout)

    async def serve():
        async with websockets.serve(gateway.handler, "127.0.0.1", args.port, process_request=gateway.process_request) as server:
            url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/api/challenge/tunnel"
            state = ROOT / "state" / "mock-job.env"
            platform.save_var("JOB_ID", 0, state)
            platform.save_var("JOB_UUID", args.job_uuid, state)
            platform.save_var("PARALLELISM", args.parallelism, state)
            platform.save_var("TUNNEL_ENDPOINT", url, state)
            platform.save_var("JOB_TOKEN", args.token, state)
            platform.save_var("JOB_SEASON", "1", state)
            platform.save_var("JOB_BOARD", "mock", state)
            print(f"mock gateway on {url}  parallelism={args.parallelism}  episodes/session={args.episodes}\n"
                  f"`rc run --agent <name> --state-file {state}`  (Ctrl-C to stop)", flush=True)
            await asyncio.Future()

    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass
    for i, s in enumerate(gateway.summaries):
        print(f"session {i}: dispatches={s['dispatches']} steps={s['steps']} e2e={s['e2e']} bonus_eligible={s['bonus_eligible']}")
    return 0


# --------------------------------------------------------------- selfcheck
def cmd_selfcheck(args) -> int:
    """Serve the agent as a plain CoRobot WebSocket server and run genie_sim's own probe against it."""
    agent = make_agent(args.agent, **parse_kv(args.agent_kv))
    fixture = args.fixture or str(ROOT / "fixtures" / "g2op_pick_block_color.pkl")  # check_inference.py takes pickle
    if not Path(fixture).is_file():
        print(f"fixture missing: {fixture}; run `scripts/make_fixture.py` first", file=sys.stderr)
        return 2

    async def scenario():
        server = asyncio.create_task(tunnel.serve_ws(agent, "127.0.0.1", args.port))
        await asyncio.sleep(0.4)
        try:
            return await asyncio.to_thread(subprocess.run, [sys.executable, str(PKG() / "scripts" / "check_inference.py"), fixture,
                                                            "--host", "127.0.0.1", "--port", str(args.port), "--iters", str(args.iters)],
                                           capture_output=True, text=True, timeout=120)
        finally:
            server.cancel()

    probe = asyncio.run(scenario())
    tail = "\n".join((probe.stdout or "").strip().splitlines()[-6:])
    print(tail)
    if probe.returncode:
        print(probe.stderr[-1500:], file=sys.stderr)
    return probe.returncode


def PKG() -> Path:
    return WORKSPACE / "third_party" / "genie_sim" / "source" / "geniesim_benchmark" / "src" / "geniesim_benchmark"


def cmd_test(args) -> int:
    return subprocess.call([sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-v"], cwd=ROOT)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env").set_defaults(fn=cmd_env)
    sub.add_parser("login").set_defaults(fn=cmd_login)
    sub.add_parser("whoami").set_defaults(fn=cmd_whoami)
    sub.add_parser("quota").set_defaults(fn=cmd_quota)
    b = sub.add_parser("boards"); b.add_argument("--type", default="all", choices=["agent", "policy", "all"]); b.add_argument("--top", type=int, default=8); b.set_defaults(fn=cmd_boards)
    t = sub.add_parser("top5"); t.add_argument("--season", type=int, default=1); t.add_argument("--type", default="all"); t.set_defaults(fn=cmd_top5)
    s = sub.add_parser("submit"); s.add_argument("--board", required=True, choices=list(BOARDS)); s.add_argument("--name", required=True); s.add_argument("--yes", action="store_true"); s.set_defaults(fn=cmd_submit)
    sub.add_parser("endpoint").set_defaults(fn=cmd_endpoint)
    j = sub.add_parser("jobs"); j.add_argument("--season", type=int, default=1); j.add_argument("--top", type=int, default=30); j.set_defaults(fn=cmd_jobs)
    r = sub.add_parser("result"); r.add_argument("job_id", type=int); r.set_defaults(fn=cmd_result)
    l = sub.add_parser("log"); l.add_argument("job_id", type=int); l.set_defaults(fn=cmd_log)
    run_p = sub.add_parser("run")
    run_p.add_argument("--agent", required=True, help="'hold' or path/to/file.py:Factory")
    run_p.add_argument("--agent-kv", action="append", help="key=json-value passed to the agent factory")
    run_p.add_argument("--state-file")
    run_p.add_argument("--parallel", type=int, default=1, help="number of tunnel processes (<= the job's PARALLELISM)")
    run_p.add_argument("--slots", help="comma-separated slot ids instead of 0..parallel-1")
    run_p.add_argument("--serve", help="ws://HOST:PORT plain CoRobot server mode instead of the tunnel (local benchmark: no platform state needed)")
    run_p.add_argument("--slot-only", help=argparse.SUPPRESS)
    run_p.set_defaults(fn=cmd_run)
    m = sub.add_parser("mock")
    m.add_argument("--agent", default="hold"); m.add_argument("--agent-kv", action="append"); m.add_argument("--episodes", type=int, default=1)
    m.add_argument("--timeout", type=float, default=mock.SIM_INFER_TIMEOUT_S); m.add_argument("--no-resend", action="store_true")
    m.add_argument("--fixture", help="pkl with real images to replay (the bundled corobot_payload.pkl)")
    m.add_argument("--world", choices=("toy",), default="toy", help="mock simulator: toy joint map")
    m.set_defaults(fn=cmd_mock)
    g = sub.add_parser("gateway", help="standalone mock tunnel gateway (rehearse `rc run` without the platform)")
    g.add_argument("--port", type=int, default=18777); g.add_argument("--parallelism", type=int, default=2); g.add_argument("--episodes", type=int, default=2)
    g.add_argument("--timeout", type=float, default=mock.SIM_INFER_TIMEOUT_S); g.add_argument("--fixture")
    g.add_argument("--token", default="mock-token"); g.add_argument("--job-uuid", default="00000000-0000-4000-8000-000000000000")
    g.add_argument("--world", choices=("toy",), default="toy")
    g.set_defaults(fn=cmd_gateway)
    c = sub.add_parser("selfcheck"); c.add_argument("--agent", default="hold"); c.add_argument("--agent-kv", action="append")
    c.add_argument("--fixture"); c.add_argument("--port", type=int, default=8999); c.add_argument("--iters", type=int, default=3); c.set_defaults(fn=cmd_selfcheck)
    sub.add_parser("test").set_defaults(fn=cmd_test)
    args = parser.parse_args(argv)
    if getattr(args, "slot_only", None):
        return run_slot(args)
    try:
        return args.fn(args)
    except platform.PlatformError as exc:
        print(f"platform error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
