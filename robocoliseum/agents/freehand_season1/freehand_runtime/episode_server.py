"""In-process Episode Kernel Server enabling both stateful `py` cells and transparent `python` RPC."""

from __future__ import annotations

import contextlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import sys
import threading
import traceback
from typing import Any

import cv2
import numpy as np

from core_hw.records import encode_jpeg
from core_hw.state import Snapshot, parse_obs
from xpl_bridge.bridge import EpisodeOver

_JSON_FALLBACK_INSTALLED = False


def _install_json_serializer_hook() -> None:
    global _JSON_FALLBACK_INSTALLED
    if _JSON_FALLBACK_INSTALLED:
        return
    orig_default = json.JSONEncoder.default

    def _json_default(self_enc: json.JSONEncoder, obj: Any) -> Any:
        if hasattr(obj, "to_dict") and callable(obj.to_dict):
            return obj.to_dict()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        return orig_default(self_enc, obj)

    json.JSONEncoder.default = _json_default  # type: ignore[method-assign]
    _JSON_FALLBACK_INSTALLED = True


class EpisodeKernelServer:
    """Hosts the live Robot/Bridge state, persistent Python namespace, and JSON RPC endpoints."""

    def __init__(
        self,
        *,
        bridge: Any,
        robot: Any,
        rec: Any,
        session_dir: Path,
        method_pkg_name: str,
        method_ctx: Any,
    ):
        self.bridge = bridge
        self.robot = robot
        self.rec = rec
        self.session_dir = session_dir
        self.obs_queue = session_dir / ".pending_obs.jsonl"
        self.method_pkg_name = method_pkg_name
        self.method_ctx = method_ctx
        self._lock = threading.RLock()
        self._seq_seen = 0
        self._prev_snap: Snapshot | None = None
        self._cur_snap: Snapshot | None = None
        self._img_counter = 0
        self.cell_count = 0
        self.rpc_calls: dict[str, int] = {}

        # Sync initial observation & calibrate step-0 bases
        _install_json_serializer_hook()
        self.sync_snapshot()
        self.ns: dict[str, Any] = {
            "np": np,
            "math": __import__("math"),
            "cv2": cv2,
            "fh_view": self._py_fh_view,
            method_pkg_name: method_ctx,
        }
        if hasattr(method_ctx, "bind_runtime"):
            method_ctx.bind_runtime(self)

        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def sync_snapshot(self) -> Snapshot:
        with self._lock:
            seq, obs = self.bridge.latest()
            if obs is None:
                raise RuntimeError("No observation available from Bridge")
            if self._cur_snap is None or seq != self._seq_seen:
                snap = parse_obs(obs, seq, previous=self._prev_snap)
                if not getattr(self.robot, "_calibrated", False):
                    self.robot.calibrate_from_snapshot(snap)
                self._prev_snap = self._cur_snap
                self._cur_snap = snap
                self._seq_seen = seq
                cams = self.robot.cameras_for(snap)
                self.rec.write_obs_files(snap, cams, self.robot)
                self.rec.state({
                    "seq": snap.seq,
                    "step": snap.step,
                    "left_q": snap.arms["left"].joints.tolist(),
                    "right_q": snap.arms["right"].joints.tolist(),
                    "left_grip": float(snap.arms["left"].gripper),
                    "right_grip": float(snap.arms["right"].gripper),
                })
            return self._cur_snap

    def latest_snapshot(self) -> Snapshot:
        return self.sync_snapshot()

    def act_and_step(self, q_left: np.ndarray, grip_left: float, q_right: np.ndarray, grip_right: float) -> Snapshot:
        """Send one 25 Hz joint target through Bridge and update Snapshot + obs files."""
        action = {
            "left_arm_joint_state": [float(v) for v in np.asarray(q_left, dtype=np.float64).reshape(6)],
            "left_ee_joint_state": [float(grip_left)],
            "right_arm_joint_state": [float(v) for v in np.asarray(q_right, dtype=np.float64).reshape(6)],
            "right_ee_joint_state": [float(grip_right)],
        }
        if hasattr(self.robot, "last_g_cmd"):
            self.robot.last_g_cmd = {"left": float(grip_left), "right": float(grip_right)}
        self.bridge.act(action)
        return self.sync_snapshot()

    def queue_image(self, image_rgb: np.ndarray, cam: str, caption: str | None = None) -> Path:
        with self._lock:
            self._img_counter += 1
            snap = self.latest_snapshot()
            out_path = self.rec.obs_dir / f"queued_{self._img_counter:04d}_{cam}.jpg"
            out_path.write_bytes(encode_jpeg(image_rgb))
            rec = {
                "path": str(out_path),
                "step": snap.step,
                "cam": cam,
                "caption": caption or f"step={snap.step} cam={cam}",
            }
            with self.obs_queue.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            return out_path

    def queue_current_views(self, cams: tuple[str, ...] = ("head", "left_wrist", "right_wrist"), tag: str = "obs") -> None:
        snap = self.latest_snapshot()
        for c in cams:
            if c in snap.images:
                self.queue_image(snap.images[c], c, caption=f"{tag} step={snap.step} cam={c}")

    def _py_fh_view(self, *items: Any) -> None:
        tokens: list[Any] = []
        for it in items:
            if isinstance(it, (list, tuple, set)):
                tokens.extend(list(it))
            elif isinstance(it, str):
                parts = [p.strip() for p in it.replace(",", " ").split() if p.strip()]
                tokens.extend(parts)
            elif it is not None:
                tokens.append(it)
        if not tokens:
            tokens = ["head", "left_wrist", "right_wrist"]

        snap = self.latest_snapshot()
        queued = 0
        for tok in tokens:
            if isinstance(tok, Path):
                p_cand: Path | None = tok
            else:
                s_tok = str(tok).strip()
                if s_tok in snap.images:
                    self.queue_image(snap.images[s_tok], s_tok, caption=f"fh_view step={snap.step} cam={s_tok}")
                    queued += 1
                    continue
                p_cand = Path(s_tok) if (s_tok.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) or Path(s_tok).is_file()) else None
            if p_cand is not None and p_cand.is_file():
                bgr = cv2.imread(str(p_cand), cv2.IMREAD_COLOR)
                if bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    self.queue_image(rgb, p_cand.stem, caption=f"fh_view {p_cand.name}")
                    queued += 1
        print(f"queued {queued} image(s)")

    def exec_python(self, code: str) -> dict[str, Any]:
        with self._lock:
            self.cell_count += 1
            buf = io.StringIO()
            ep_over = False
            ok = True
            err_txt = ""
            ws_dir = Path(self.rec.workspace)
            ws_str = str(ws_dir)
            prev_cwd = os.getcwd()
            prev_obs = os.environ.get("OBS_DIR")
            prev_sess = os.environ.get("FREEHAND_SESSION")
            added_path = False
            try:
                if ws_str not in sys.path:
                    sys.path.insert(0, ws_str)
                    added_path = True
                os.environ["OBS_DIR"] = str(self.rec.obs_dir)
                os.environ["FREEHAND_SESSION"] = str(self.session_dir)
                if ws_dir.is_dir():
                    os.chdir(ws_dir)
                self.sync_snapshot()
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    exec(compile(code, f"<py_cell_{self.cell_count:03d}>", "exec"), self.ns)
            except EpisodeOver as exc:
                ep_over = True
                err_txt = str(exc)
            except Exception:
                ok = False
                err_txt = traceback.format_exc()
            finally:
                try:
                    os.chdir(prev_cwd)
                except Exception:
                    pass
                if added_path and ws_str in sys.path:
                    sys.path.remove(ws_str)
                if prev_obs is None:
                    os.environ.pop("OBS_DIR", None)
                else:
                    os.environ["OBS_DIR"] = prev_obs
                if prev_sess is None:
                    os.environ.pop("FREEHAND_SESSION", None)
                else:
                    os.environ["FREEHAND_SESSION"] = prev_sess
                try:
                    self.sync_snapshot()
                except Exception:
                    pass
            return {
                "ok": ok,
                "stdout": buf.getvalue(),
                "error": err_txt or None,
                "episode_over": ep_over or self.bridge.over,
            }

    def start(self) -> str:
        srv_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: object) -> None:
                return

            def _send(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    self._send(200, {"ok": True, "pkg": srv_ref.method_pkg_name, "over": srv_ref.bridge.over})
                    return
                self._send(404, {"ok": False, "error": "not_found"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                if self.path == "/exec":
                    self._send(200, srv_ref.exec_python(str(body.get("code") or "")))
                    return
                if self.path == "/queue_image":
                    p = Path(str(body.get("path") or ""))
                    if not p.is_file():
                        self._send(400, {"ok": False, "error": f"missing image {p}"})
                        return
                    arr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                    if arr is None:
                        self._send(400, {"ok": False, "error": f"invalid image {p}"})
                        return
                    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                    out = srv_ref.queue_image(rgb, str(body.get("cam") or "view"), caption=body.get("caption"))
                    self._send(200, {"ok": True, "path": str(out)})
                    return
                self._send(404, {"ok": False, "error": "not_found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{port}"

    def close(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
