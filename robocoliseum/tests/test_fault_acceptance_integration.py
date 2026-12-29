"""CPU-only subprocess acceptance; execute with pytest or --worker/--peer.

Fault seams: loopback Responses HTTP server controls wire completion; a loopback
WebSocket peer supplies synthetic timestamped observations. The real provider,
Season2 actor/control, experimental Lifecycle, wait_actor and serial_lock execute.
The hardware/GPU bootstrap in run_serial and physics are explicitly not covered.
"""
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import uuid

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
SPEC = importlib.util.spec_from_file_location("fault_runner", HERE / "scripts/experimental_dex_eval.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
CASES = ("rejected_recovery", "timeout_headers", "timeout_heartbeat", "cancel_model", "cancel_feedback")
EVIDENCE = Path(os.environ.get("FAULT_ACCEPTANCE_ROOT", ROOT / "local_run" / ("fault_acceptance_" + time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])))


def write(path, obj):
    runner.atomic_json(path, obj)


def worker(directory, case):
    import http.server
    from websockets.sync.server import serve
    from websockets.sync.client import connect
    from rc.corobot import decode_request, encode_result
    from season2_adapter.contracts import RobotContract
    from season2_adapter.control import EpisodeControl
    from season2_adapter.observation import Snapshot
    from season2_adapter.runtime import FreehandActor
    from test_season2_adapter import payload, snap
    from test_season2_output_contract import call, response, FINISH

    started = time.monotonic()
    actor_dir = directory / "actor" / "episode"
    actor_dir.mkdir(parents=True)
    events = []
    guard = threading.Lock()
    def log(row):
        row = {**row, "acceptance_monotonic": time.monotonic()}
        with guard:
            events.append(row)
            with (actor_dir / "events.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
    config = RobotContract("G2_crsB_wuji", "isaac")
    control = EpisodeControl(snap(config), config, log)
    joints = list(control.snapshot.joints[:7]); joints[0] += .5
    rejected = {"op": "joints", "side": "left", "values": joints, "horizon": 1}
    wait = {"op": "wait", "horizon": 1}
    commands = [rejected, wait, FINISH] if case == "rejected_recovery" else [wait, FINISH]
    request_started = threading.Event()
    release_late = threading.Event()
    request_finished = threading.Event()
    cancelled = threading.Event()
    server_records = []
    inflight = set()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            index = len(server_records)
            record = {"request": index, "started": time.monotonic(), "body": body}
            server_records.append(record)
            inflight.add(self.connection.fileno())
            fd = self.connection.fileno()
            request_started.set()
            try:
                if case == "timeout_headers":
                    self.connection.settimeout(3)
                    record["peer_eof"] = self.connection.recv(1) == b""
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                command = commands[min(index, len(commands)-1)]
                complete = response([call(command)])
                if case in ("timeout_heartbeat", "cancel_model"):
                    # A real partial tool item must never be dispatched without completion.
                    item = {"type": "function_call", **call(wait)}
                    self.wfile.write(("event: response.output_item.done\ndata: " + json.dumps({"type": "response.output_item.done", "item": item}) + "\n\n").encode())
                    self.wfile.flush()
                    deadline = time.monotonic() + 2
                    while time.monotonic() < deadline and not release_late.is_set():
                        self.wfile.write(b": heartbeat\n\n"); self.wfile.flush()
                        record["heartbeats"] = record.get("heartbeats", 0) + 1
                        time.sleep(.01)
                    record["late_completion_attempted"] = time.monotonic()
                self.wfile.write(("event: response.completed\ndata: " + json.dumps({"type": "response.completed", "response": complete}) + "\n\n").encode())
                self.wfile.flush()
            except (OSError, ValueError) as exc:
                record["disconnect"] = type(exc).__name__
            finally:
                record["finished"] = time.monotonic()
                inflight.discard(fd)
                request_finished.set()

    http = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http.daemon_threads = False
    http_thread = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": .01})
    http_thread.start()
    actor = FreehandActor(actor_dir / "runtime", control, connection=(f"http://127.0.0.1:{http.server_port}", ["local-test-key"]))
    actor.cfg.update(request_timeout_s=.35, model_call_timeout_s=.8,
                     request_max_retries=0, stream_max_retries=0, trust_env=False,
                     proxy_url="direct", prompt_cache_key=False, stream_idle_timeout_ms=3000)
    # Keep accounting, retention, run_turn, provider parsing and dispatch intact.
    observed = []
    original_observe = actor.observe
    def observe(kind, **data):
        observed.append({"event": kind, **data})
        original_observe(kind, **data)
    actor.observe = observe
    ws_records = []
    ws_closed = threading.Event()
    def peer(ws):
        try:
            ws.send(payload(config))
            raw = ws.recv(timeout=5)
            ws_records.append({"received": time.monotonic(), "bytes": len(raw)})
            if case == "cancel_feedback":
                # Withhold the later measured observation after receiving the command.
                cancelled.wait(3)
            else:
                ws.send(payload(config, t=2))
            while True:
                ws.recv(timeout=3)
        except Exception as exc:
            ws_records.append({"closed": time.monotonic(), "type": type(exc).__name__})
        finally:
            ws_closed.set()
    ws_server = serve(peer, "127.0.0.1", 0)
    ws_port = ws_server.socket.getsockname()[1]
    ws_thread = threading.Thread(target=ws_server.serve_forever)
    ws_thread.start()
    cancel_at = None
    error = None
    try:
        with connect(f"ws://127.0.0.1:{ws_port}", open_timeout=2) as ws:
            initial = Snapshot.capture(decode_request(ws.recv(timeout=2)), config)
            assert initial.token == control.snapshot.token
            actor.start_episode()
            if case == "cancel_model":
                assert request_started.wait(2)
                # Wait until a partial item/heartbeat has reached the wire.
                deadline = time.monotonic() + 2
                while not server_records[0].get("heartbeats") and time.monotonic() < deadline:
                    time.sleep(.005)
                assert server_records[0].get("heartbeats")
                cancel_at = time.monotonic(); actor.cancel(); cancelled.set(); release_late.set()
            elif case in ("rejected_recovery", "healthy", "cancel_feedback"):
                chunk = control.take_chunk(timeout=3)
                assert not chunk.get("episode_done")
                control.sent(chunk)
                ws.send(encode_result(chunk))
                if case == "cancel_feedback":
                    deadline = time.monotonic() + 2
                    while not ws_records and time.monotonic() < deadline: time.sleep(.005)
                    assert ws_records and control.pending is not None
                    cancel_at = time.monotonic(); actor.cancel(); cancelled.set()
                else:
                    control.update(Snapshot.capture(decode_request(ws.recv(timeout=2)), config))
            actor.thread.join(3)
            assert not actor.thread.is_alive(), "actor failed bounded termination"
            release_late.set()
            assert request_finished.wait(2)
            time.sleep(.12)  # Observe possible late dispatch after completion/cancel.
            predictions = [e for e in events if e.get("event") == "command_prediction"]
            expected = 1 if case in ("healthy", "rejected_recovery", "cancel_feedback") else 0
            assert len(predictions) == expected
            assert cancel_at is None or all(e["acceptance_monotonic"] < cancel_at for e in predictions)
            assert actor._resp is None and actor._abort is None
            if case == "rejected_recovery":
                outputs = [json.loads(x["output"]) for x in actor.items if x.get("type") == "function_call_output"]
                rejected_outputs = [x for x in outputs if x.get("error") == "command_rejected"]
                assert len(rejected_outputs) == 1 and rejected_outputs[0]["dispatched"] is False
                assert actor.contract_errors == 0
                assert any(e.get("event") == "physical_report" for e in events)
                assert any(e.get("event") == "actor_finished" and e["status"] == "replied" for e in events)
            if case.startswith("timeout"):
                timings = [e for e in observed if e["event"] == "request_timing"]
                assert timings and timings[-1]["error"] == "RequestDeadline"
            if case == "cancel_feedback":
                assert not any(e.get("event") == "physical_report" for e in events)
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        release_late.set(); cancelled.set(); actor.close()
        http.shutdown(); http.server_close(); http_thread.join(2)
        ws_server.shutdown(); ws_thread.join(2)
        assert ws_closed.wait(3)
        state = {"case": case, "pid": os.getpid(), "elapsed_s": time.monotonic()-started,
                 "error": error, "actor_thread_alive": actor.thread.is_alive() if actor.thread else False,
                 "active_http_requests": len(inflight), "http_thread_alive": http_thread.is_alive(),
                 "ws_thread_alive": ws_thread.is_alive(), "ws_closed": ws_closed.is_set(),
                 "ports": [http.server_port, ws_port], "cancel_monotonic": cancel_at,
                 "requests": server_records, "provider_events": observed, "websocket": ws_records,
                 "predictions": [e for e in events if e.get("event") == "command_prediction"],
                 "physics_validated": False}
        write(directory / "worker_evidence.json", state)
        assert not inflight and not http_thread.is_alive() and not ws_thread.is_alive()
        assert not state["actor_thread_alive"]
        (directory / "worker_finished").touch()


def run_one(base, case, lock):
    run_id = uuid.uuid4().hex
    with runner.serial_lock(lock) as fd:
        directory = runner.create_run_directory(base, case, run_id)
        lifecycle = runner.Lifecycle(directory, run_id)
        write(directory / "started.json", {"run_id": run_id, "pid": os.getpid(), "monotonic": time.monotonic()})
        processes, logs = [], []
        result = {"run_id": run_id, "case": case, "status": "failed", "physics_validated": False}
        began = time.monotonic()
        try:
            # This peer stands in only for simulator process lifetime, never physics.
            for role, args in (("peer", ["--peer", str(directory)]), ("actor", ["--worker", str(directory), case])):
                log = (directory / (role + ".log")).open("w"); logs.append(log)
                processes.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()), *args],
                    cwd=HERE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(fd,)))
            write(directory / "processes.json", {"owned_pids": [p.pid for p in processes]})
            probe = subprocess.run([sys.executable, "-c", "import fcntl,sys;f=open(sys.argv[1],'a+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)", str(lock)], capture_output=True)
            assert probe.returncode != 0, "serial lease failed to exclude another process"
            try:
                # Scale only the runner's independent 1500s watchdog to 10s.
                runner.wait_actor(processes[0], processes[1], lifecycle, clock=lambda: time.monotonic()*150)
            except ChildProcessError as exc:
                result["runner_observed_exception"] = str(exc)
            processes[1].wait(timeout=3)
            evidence = json.loads((directory / "worker_evidence.json").read_text())
            assert processes[1].returncode == 0 and evidence["error"] is None
            result.update(status="completed" if case in ("healthy", "rejected_recovery") else "cancelled" if case.startswith("cancel") else "model_timeout",
                          elapsed_s=time.monotonic()-began, worker_evidence=str(directory / "worker_evidence.json"))
        except BaseException as exc:
            result["error"] = repr(exc)
            raise
        finally:
            lifecycle.terminal(result, processes, logs)
    diagnosis = json.loads((directory / "runtime_diagnosis.json").read_text())
    assert diagnosis["phase"] == "terminal" and diagnosis["cleanup"]["status"] == "completed"
    assert diagnosis["runner_alive"] is False
    assert all(p.poll() is not None for p in processes)
    for port in evidence["ports"]:
        with socket.socket() as sock:
            assert sock.connect_ex(("127.0.0.1", port)) != 0
    assert result["elapsed_s"] < 12
    return directory, result


@pytest.mark.parametrize("case", CASES)
def test_fault_then_real_second_serial_start(case):
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    base = EVIDENCE / case; base.mkdir(exist_ok=True)
    lock = base / ".serial.lock"
    first, result = run_one(base, case, lock)
    second, next_result = run_one(base, "healthy", lock)
    assert result["run_id"] != next_result["run_id"]
    assert next_result["status"] == "completed"
    assert json.loads((second / "started.json").read_text())["monotonic"] > json.loads((first / "runtime_diagnosis.json").read_text())["cleanup"]["finished_unix_s"] - (time.time()-time.monotonic())
    write(base / "acceptance.json", {"case": case, "outcome": "passed", "first": result,
          "second": next_result, "first_directory": str(first), "second_directory": str(second),
          "seams": ["loopback HTTP Responses SSE", "synthetic WebSocket observations", "runner watchdog clock scaled 150x", "simulator lifetime sentinel subprocess"],
          "uncovered": ["run_serial hardware/assets/GPU bootstrap", "Season2Agent/CLI WebSocket dispatch wiring", "real simulator physics", "OS signal cancellation of runner; cancellation here invokes actual actor.cancel"]})


if __name__ == "__main__":
    sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "tests"))
    if sys.argv[1] == "--worker":
        worker(Path(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "--peer":
        directory = Path(sys.argv[2])
        end = time.monotonic() + 15
        while not (directory / "worker_finished").exists() and time.monotonic() < end:
            time.sleep(.02)
        raise SystemExit(0 if (directory / "worker_finished").exists() else 2)
