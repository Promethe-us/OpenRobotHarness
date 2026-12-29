"""Retained AutoFrame ReAct/provider runtime with a closed robot capability interface.

No shell, eval, exec, filesystem or arbitrary URL tool is exposed to the actor.
This is an application capability boundary, not an OS process sandbox.
"""
from pathlib import Path
import json
import math
import os
import shlex
import threading
import time
from agents.freehand_season1.freehand_runtime.agent import Agent, Cancelled, image_part
from agents.freehand_season1.freehand_runtime import providers
from .control import EpisodeClosed
from .context import DEFAULTS, ContextBudgetExceeded, fingerprint, retain

POLICY = Path(__file__).resolve().parents[1]/"agents/freehand_season1"
MODEL = "gpt-6.2-astra"


def load_connection():
    # Same env-file grammar as scripts/llm_smoke.py, read only at runtime startup.
    # Credential values stay in memory; never saved to config, logs or tools.
    path = Path(__file__).resolve().parents[1]/"state/llm.env"
    values = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip().removeprefix("export ")
            if "=" in line and not line.startswith("#"):
                key, _, value = line.partition("=")
                if key in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEYS"):
                    values[key] = " ".join(shlex.split(value))
    values.update({k:os.environ[k] for k in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEYS") if k in os.environ})
    values["LLM_MODEL"] = MODEL  # fixed recorded system overrides inherited env-file model
    keys = [k.strip() for k in values.get("LLM_API_KEYS", "").split(",") if k.strip()]
    if not values.get("LLM_BASE_URL") or not keys:
        raise ValueError("LLM connection is missing; configure existing state/llm.env or environment")
    return values["LLM_BASE_URL"], keys


class FreehandActor(Agent):
    def __init__(self, root, control, connection=None):
        super().__init__(root)
        self.control = control
        self.cfg.update(DEFAULTS)
        self._last_camera_batch = None
        self.base, self.keys = connection if connection is not None else load_connection()
        self.key_index = 0
        self.cfg.update(model=MODEL, api_base=self.base, provider="openai-responses", auth="api_key",
                        parallel_tool_calls=False, max_turns=1000, status_line=False,
                        reasoning_effort="high", unbounded_connection_retries=False,
                        retry_budget_s=90, request_max_retries=2, stream_max_retries=2,
                        stream_idle_timeout_ms=60000, request_timeout_s=180,
                        model_call_timeout_s=360, trust_env=False, proxy_url="direct")
        self.prompt = (POLICY/"components/prompt.md").read_text()
        self.provider = providers.get("openai-responses")
        self.log_to_stderr = False
        self.thread = None
        self._closed = False
        self.started_at = time.monotonic()
        self.episode_deadline_monotonic = self.started_at + 1500
        self.cfg["episode_deadline_monotonic"] = self.episode_deadline_monotonic

    @property
    def tools(self):
        return [{"type":"function", "name":"bash",
                 "description":"Restricted robot command interface. command is a JSON object with op observe, locate, fk, move, joints, grip, or wait. No shell/Python/filesystem/network commands execute. See system prompt for arguments.",
                 "parameters":{"type":"object", "properties":{"command":{"type":"string"},"description":{"type":"string"}}, "required":["command","description"], "additionalProperties":False}}]

    def credentials(self, force_refresh=False):
        return self.keys[self.key_index], "api_key"

    def on_transient_retry(self, attempt, reason):
        self.key_index = (self.key_index+1)%len(self.keys)

    def load_transcript_if_edited(self, *args, **kwargs):
        # No external transcript edits, old sessions, memory directories or logs
        # are adopted. A fresh Agent is constructed for every EpisodeCtx.
        return False

    def images(self):
        return [part for c in self.control.snapshot.cameras if (part := image_part(c.rgb))]

    def fresh_images(self):
        parts = self.images()
        batch = tuple(fingerprint(p) for p in parts)
        if batch == self._last_camera_batch:
            return []
        self._last_camera_batch = batch
        return parts

    def queue_snapshot(self, text):
        parts = self.fresh_images()
        if parts:
            self.queue_message(text, parts)

    def sending(self, body, key, cache_points=None):
        # Provider hook is after the inbox drain and body preparation, on EVERY
        # attempt including retries. Never reattach images here.
        bounded, metadata = retain(body, key, self.cfg)
        # Bound retained transcript too; copy-on-write preserves saved raw frames.
        self.items = retain({"input": self.items}, "input", self.cfg)[0]["input"]
        body.clear()
        body.update(bounded)
        self.control.log(metadata)
        super().sending(body, key, cache_points)

    def observe(self, kind, **data):
        """Persist only the allowlisted request lifecycle fields; never content or errors."""
        if kind == "request_timing":
            allowed = {}
            for key in ("start_monotonic", "first_activity_monotonic",
                        "last_activity_monotonic", "end_monotonic", "attempt"):
                value = data.get(key)
                if value is None or (type(value) in (int, float) and math.isfinite(value)):
                    allowed[key] = value
            error = data.get("error")
            allowed["error"] = error if error is None or error in (
                "RequestDeadline", "Cancelled", "HTTPStatusError", "StreamInterrupted",
                "StreamFailure", "TimeoutError", "URLError", "OSError", "JSONDecodeError") else "other"
            self.control.log({"event": "request_timing", **allowed})
        super().observe(kind, **data)

    def tool_bash(self, args, n):
        try:
            cmd = json.loads(args["command"])
            if not isinstance(cmd, dict):
                raise ValueError("command must be a JSON object")
            fields = {
                "observe":{"op"}, "locate":{"op","camera","uv"},
                "fk":{"op","side"}, "move":{"op","side","xyz","rotation","horizon"},
                "joints":{"op","side","values","horizon"},
                "grip":{"op","side","opening","horizon"}, "wait":{"op","horizon"}}
            op = cmd.get("op")
            if op not in fields or set(cmd)-fields[op]:
                raise ValueError("command or arguments are not in the robot capability allowlist")
            snap = self.control.snapshot
            if op == "observe":
                result = snap.state()
                self.queue_snapshot("Current protocol RGB camera order: "+", ".join(c.name for c in snap.cameras))
            elif op == "locate":
                result = snap.camera(cmd.get("camera", "head")).locate(cmd["uv"])
            elif op == "fk":
                side = cmd["side"]
                if side not in ("left","right"):
                    raise ValueError("invalid side")
                i = 0 if side == "left" else 7
                model = self.control.models[side]
                result = {"pose":model.fk(snap.joints[i:i+7], snap.waist)[0].tolist(), "frame":"base_link", "link":model.tip, "source":"URDF plus observed joints"}
            else:
                result = self.control.command(cmd)
                self.queue_snapshot("Post-dispatch protocol RGB camera order: "+", ".join(c.name for c in self.control.snapshot.cameras))
            return json.dumps(result, allow_nan=False)
        except EpisodeClosed:
            raise Cancelled()
        except (ValueError, KeyError, TypeError) as exc:
            return json.dumps({"error":str(exc), "dispatched":False})

    def initial_observation(self):
        return self.control.snapshot.state()

    def start_episode(self):
        if self._closed or self.thread is not None:
            raise RuntimeError("actor cannot be restarted or reused")
        self._last_camera_batch = None
        self.take_pending()
        self.wall_timer = threading.Timer(max(.01, self.episode_deadline_monotonic-time.monotonic()), self.expire)
        self.wall_timer.daemon = True
        self.wall_timer.start()
        def work():
            try:
                self.items = [self.provider.user([{"type":"input_text", "text":json.dumps(self.initial_observation(), allow_nan=False)}, *self.fresh_images()])]
                self.save_transcript()
                status, summary = self.run_turn(interactive=True)
                self.save_meta()
                self.control.log({"event":"actor_finished", "status":status})
                self.control.finish(None if status == "replied" else f"Freehand ended with {status}")
            except ContextBudgetExceeded:
                self.control.log({"event":"actor_error", "type":"ContextBudgetExceeded"})
                self.control.finish("Local context budget exceeded; latest camera batch and text preserved, request not sent")
            except Cancelled:
                self.control.finish()
            except Exception as exc:
                # Avoid persisting arbitrary provider error bodies/credential echoes.
                self.control.log({"event":"actor_error", "type":type(exc).__name__})
                self.control.finish("Freehand runtime failed; inspect local runtime diagnostics")
        self.thread = threading.Thread(target=work, daemon=True, name="freehand-season1")
        self.thread.start()

    def expire(self):
        self.control.finish("episode wall-clock limit reached")
        self.cancel()

    def close(self):
        self._closed = True
        if hasattr(self, "wall_timer"):
            self.wall_timer.cancel()
        self.control.close()
        self.cancel()
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=5)
        if self.thread and self.thread.is_alive():
            self.control.log({"event": "actor_teardown_incomplete", "type": "worker_still_alive"})
            raise RuntimeError("actor teardown incomplete: worker still alive")
        if hasattr(self.provider, "close"):
            self.provider.close()
        self.keys = []
