"""Local-only request lifecycle regressions; no provider credentials or external calls."""
from pathlib import Path
import contextlib
import http.server
import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from agents.freehand_season1.freehand_runtime import providers as p
from agents.freehand_season1.freehand_runtime.agent import Agent, Cancelled, ModelError

COMPLETE = b'event: response.completed\ndata: {"type":"response.completed","response":{"status":"completed","output":[]}}\n\n'
PARTIAL = b'event: response.output_item.done\ndata: {"type":"response.output_item.done","item":{"type":"function_call","name":"bash","arguments":"{}","call_id":"partial"}}\n\n'

@contextlib.contextmanager
def server(modes):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            index = self.server.requests
            self.server.requests += 1
            self.server.started.set()
            mode = modes[min(index, len(modes)-1)]
            try:
                if mode == "headers":
                    self.connection.settimeout(2)
                    self.connection.recv(1)
                    return
                if mode == "error_body":
                    self.send_response(503)
                    self.send_header("Content-Length", "1000")
                    self.end_headers()
                    self.wfile.flush()
                    self.connection.settimeout(2)
                    self.connection.recv(1)
                    return
                if mode == "bad":
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b'{"error":{"code":"invalid_request_error"}}')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if mode in ("drop", "late"):
                    self.wfile.write(PARTIAL)
                    self.wfile.flush()
                    if mode == "drop":
                        return
                if mode in ("heartbeat", "late"):
                    for _ in range(100):
                        self.wfile.write(b": heartbeat\n\n")
                        self.wfile.flush()
                        time.sleep(.01)
                    if mode == "heartbeat":
                        return
                if mode == "slow":
                    for _ in range(5):
                        self.wfile.write(b": heartbeat\n\n")
                        self.wfile.flush()
                        time.sleep(.01)
                self.wfile.write(COMPLETE)
                self.wfile.flush()
            except (OSError, ValueError):
                pass
            finally:
                self.server.finished.set()
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.requests = 0
    httpd.finished = threading.Event()
    httpd.started = threading.Event()
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    thread.start()
    try:
        yield httpd, "http://127.0.0.1:%s" % httpd.server_port
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(2)

class Deadlines(unittest.TestCase):
    @contextlib.contextmanager
    def actor(self, url, **cfg):
        with tempfile.TemporaryDirectory() as root:
            a = Agent(Path(root))
            a.cfg.update(api_base=url, request_timeout_s=.15, model_call_timeout_s=.6,
                         request_max_retries=1, stream_max_retries=1,
                         trust_env=False, proxy_url="direct", prompt_cache_key=False,
                         stream_idle_timeout_ms=2000, unbounded_connection_retries=False)
            a.cfg.update(cfg)
            a.prompt = "test"
            a.items = []
            a.credentials = lambda *_: (None, "none")
            a.sending = lambda *args: None
            a._outcome = lambda *args, **kwargs: None
            a._on_stream = lambda *args: None
            a.log = lambda *args: None
            events = []
            a.observe = lambda kind, **data: events.append((kind, data))
            a.events = events
            a.rotations = []
            a.on_transient_retry = lambda *args: a.rotations.append(args)
            yield a

    def test_no_headers_heartbeat_and_late_partial_cleanup(self):
        for mode in ("headers", "heartbeat", "late", "error_body"):
            with self.subTest(mode=mode), server([mode]) as (srv, url), self.actor(url, stream_max_retries=0) as a:
                start = time.monotonic()
                with self.assertRaises(ModelError):
                    a.call_model()
                self.assertLess(time.monotonic()-start, .8)
                self.assertTrue(srv.finished.wait(.5))
                self.assertIsNone(a._resp)
                self.assertIsNone(a._abort)
                self.assertEqual(a.items, [])
                timing = [d for k,d in a.events if k == "request_timing"]
                self.assertEqual(len(timing), 1)
                self.assertEqual(timing[0]["error"], "RequestDeadline")
                self.assertNotIn("body", timing[0])

    def test_drop_retries_without_retaining_partial_calls(self):
        with server(["drop", "slow"]) as (srv, url), self.actor(url, request_timeout_s=.5) as a:
            with patch("agents.freehand_season1.freehand_runtime.agent.retry_delay", return_value=.01):
                result = a.call_model()
            self.assertEqual(result["output"], [])
            self.assertEqual(srv.requests, 2)
            self.assertEqual(len(a.rotations), 1)

    def test_normal_slow_stream(self):
        with server(["slow"]) as (_, url), self.actor(url, request_timeout_s=.5) as a:
            self.assertEqual(a.call_model()["status"], "completed")
            timing = [d for k,d in a.events if k == "request_timing"][0]
            self.assertGreater(timing["last_activity_monotonic"], timing["first_activity_monotonic"])

    def test_logical_budget_includes_backoff_and_episode_remaining(self):
        for episode in (False, True):
            with self.subTest(episode=episode), server(["heartbeat"]) as (srv, url), self.actor(url) as a:
                if episode:
                    a.cfg["episode_deadline_monotonic"] = time.monotonic()+.1
                else:
                    a.cfg["model_call_timeout_s"] = .25
                start = time.monotonic()
                with self.assertRaises(ModelError) as caught:
                    a.call_model()
                self.assertEqual(caught.exception.code, "model_call_deadline_exceeded")
                self.assertLess(time.monotonic()-start, .6)
                self.assertTrue(srv.finished.wait(.5))

    def test_cancel_retry_sleep(self):
        with server(["drop"]) as (_, url), self.actor(url, request_timeout_s=.5) as a:
            timer = threading.Timer(.12, a.cancel)
            timer.start()
            try:
                with self.assertRaises(Cancelled):
                    a.call_model()
            finally:
                timer.cancel()
                timer.join()
            self.assertIsNone(a._abort)

    def test_nontransient_input_no_retry(self):
        with server(["bad"]) as (srv, url), self.actor(url) as a:
            with self.assertRaises(ModelError) as caught:
                a.call_model()
            self.assertEqual(caught.exception.status, 400)
            self.assertEqual(srv.requests, 1)

    def test_direct_ignores_environment_proxy(self):
        with server(["slow"]) as (_, url), self.actor(url, request_timeout_s=.5) as a:
            with patch.dict("os.environ", {"HTTP_PROXY":"http://127.0.0.1:1", "http_proxy":"http://127.0.0.1:1", "NO_PROXY":"", "no_proxy":""}):
                self.assertEqual(a.call_model()["status"], "completed")

    def test_dns_deadline_kills_and_reaps_resolver(self):
        real = subprocess.Popen
        children = []
        def delayed(*args, **kwargs):
            child = real([sys.executable, "-I", "-c", "import time; time.sleep(10)"], **kwargs)
            children.append(child)
            return child
        with self.actor("http://unresolved.invalid", stream_max_retries=0) as a:
            with patch.object(p.subprocess, "Popen", side_effect=delayed):
                with self.assertRaises(ModelError):
                    a.call_model()
            self.assertEqual(len(children), 1)
            self.assertIsNotNone(children[0].poll())
            self.assertIsNone(a._abort)

    def test_cancel_active_request_and_fresh_call(self):
        with server(["late", "slow"]) as (srv, url), self.actor(url, request_timeout_s=2, model_call_timeout_s=3) as a:
            def cancel_active():
                if srv.started.wait(2):
                    a.cancel()
            timer = threading.Thread(target=cancel_active, daemon=True)
            timer.start()
            try:
                with self.assertRaises(Cancelled):
                    a.call_model()
            finally:
                timer.join()
            self.assertTrue(srv.finished.wait(.5))
            self.assertIsNone(a._abort)
            a.reset_cancel()
            self.assertEqual(a.call_model()["output"], [])

    def test_attempt_timeout_then_success(self):
        with server(["heartbeat", "slow"]) as (srv, url), self.actor(url) as a:
            with patch("agents.freehand_season1.freehand_runtime.agent.retry_delay", return_value=.01):
                self.assertEqual(a.call_model()["output"], [])
            self.assertEqual(srv.requests, 2)
            self.assertEqual(len(a.rotations), 1)

    def test_connect_socket_tracked_before_blocking(self):
        with self.actor("http://local.invalid", stream_max_retries=0) as a:
            closed = threading.Event()
            class Socket:
                def settimeout(self, timeout):
                    pass
                def connect(self, address):
                    closed.wait(2)
                    raise OSError("closed")
                def shutdown(self, how):
                    closed.set()
                def close(self):
                    closed.set()
            with patch.object(p._SocketTracker, "resolve", return_value=[(2, 1, 6, "", ["127.0.0.1", 80])]), patch.object(p.socket, "socket", return_value=Socket()):
                start = time.monotonic()
                with self.assertRaises(ModelError):
                    a.call_model()
            self.assertLess(time.monotonic()-start, .5)
            self.assertTrue(closed.is_set())
            self.assertIsNone(a._abort)

    def test_chat_partial_tool_done_without_finish_is_rejected(self):
        chunk = {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"bash","arguments":"{"}}]}}]}
        lines = [("data: " + json.dumps(chunk) + "\n").encode(), b"\n", b"data: [DONE]\n", b"\n"]
        with self.actor("http://127.0.0.1") as a:
            with self.assertRaises(p.StreamInterrupted):
                p.Chat().read_stream(lines, a)

    def test_tls_handshake_deadline(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        finished = threading.Event()
        def accept():
            conn, _ = sock.accept()
            with conn:
                conn.settimeout(2)
                try:
                    while conn.recv(65536):
                        pass
                except OSError:
                    pass
            finished.set()
        thread = threading.Thread(target=accept, daemon=True)
        thread.start()
        try:
            with self.actor("https://127.0.0.1:%s" % sock.getsockname()[1], stream_max_retries=0) as a:
                with self.assertRaises(ModelError):
                    a.call_model()
                self.assertTrue(finished.wait(.5))
                self.assertIsNone(a._abort)
        finally:
            sock.close()
            thread.join(2)

if __name__ == "__main__":
    unittest.main()
