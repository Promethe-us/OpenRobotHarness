"""Episode lifecycle runner wiring CoRobotBridge, CADTwinContext, KernelServer, and EmbodiedAgent."""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

import yaml

from ..cad import build_episode_context
from ..corobot_bridge import CoRobotBridge, EpisodeClosedError
from ..core_hw.demo_context import build_task_card
from ..core_hw.records import Records
from ..recovery import TemporaryInferenceUnavailable
from ..wire_profile import OFFICIAL_RELAY_PROMPT_MODE
from .agent import Cancelled
from .cli_tools import install_workspace_tools
from .embodied_agent import EmbodiedAgent
from .episode_server import EpisodeKernelServer

LOG = logging.getLogger("openrobotharness_s2.runner")
PKG_DIR = Path(__file__).resolve().parents[1]


def _as_bool(v: Any, default: bool = True) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("false", "0", "no", "off", ""):
            return False
        if s in ("true", "1", "yes", "on"):
            return True
        return default
    return bool(v)


class EpisodeRunner:
    """Runs one full Season II episode in a background thread controlled via `CoRobotBridge`."""

    def __init__(
        self,
        *,
        bridge: CoRobotBridge,
        output_root: Path,
        episode_tag: str,
        cfg_overrides: dict[str, Any] | None = None,
        ep_meta: dict[str, Any] | None = None,
    ):
        self.bridge = bridge
        self.output_root = Path(output_root)
        self.episode_tag = str(episode_tag)
        self.cfg_overrides = dict(cfg_overrides or {})
        self.ep_meta = ep_meta
        self._agent: EmbodiedAgent | None = None
        self._server: EpisodeKernelServer | None = None
        self._stop_requested = threading.Event()

    def _build_runtime_cfg(self) -> dict[str, Any]:
        deploy_p = PKG_DIR / "deploy.yml"
        cfg = yaml.safe_load(deploy_p.read_text(encoding="utf-8")) if deploy_p.is_file() else {}
        if not isinstance(cfg, dict):
            cfg = {}
        cfg.update(self.cfg_overrides)

        api_kind = str(cfg.get("api") or os.environ.get("LLM_API") or "responses").strip().lower()
        provider = "openai-chat" if "chat" in api_kind else "openai-responses"
        api_base = str(cfg.get("api_base") or os.environ.get("LLM_BASE_URL") or "").strip()
        if not api_base:
            api_base = "https://bedrock-mantle.us-east-1.api.aws/openai/v1"
        model = str(cfg.get("model") or os.environ.get("LLM_MODEL") or "openai.gpt-6.3-astra").strip()
        require_xhigh = _as_bool(cfg.get("require_xhigh_effort"), False)
        effort = (
            "xhigh"
            if require_xhigh
            else str(cfg.get("reasoning_effort") or os.environ.get("LLM_REASONING_EFFORT") or "xhigh").strip()
        )
        proxy_url = cfg.get("proxy_url")
        if proxy_url is None:
            proxy_url = os.environ.get("LLM_PROXY") or os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")

        raw_relay_mode = str(cfg.get("relay_prompt_mode") or OFFICIAL_RELAY_PROMPT_MODE).strip().lower()
        if raw_relay_mode == "legacy":
            LOG.warning(
                "relay_prompt_mode='legacy' is removed; normalizing to '%s'",
                OFFICIAL_RELAY_PROMPT_MODE,
            )
            raw_relay_mode = OFFICIAL_RELAY_PROMPT_MODE
        return {
            "provider": provider,
            "api_base": api_base,
            "model": model,
            "reasoning_effort": effort,
            "require_xhigh_effort": require_xhigh,
            "use_relay_prompt": _as_bool(cfg.get("use_relay_prompt"), True),
            "relay_prompt_mode": raw_relay_mode,
            "relay_max_output_tokens": int(cfg.get("relay_max_output_tokens") or 4200),
            "reasoning_summary": cfg.get("reasoning_summary"),
            "api_key_env": "LLM_API_KEY",  # resolved strictly from env in memory; never written to config.json
            "auth": "api_key",
            "stream": bool(cfg.get("stream", True)),
            "prompt_cache_key": bool(cfg.get("prompt_cache_key", True)),
            "max_output_tokens": max(16384, int(cfg.get("max_tokens") or 32000)),
            "parallel_tool_calls": False,
            "proxy_url": str(proxy_url).strip() if proxy_url else None,
            "trust_env": False,  # honor explicit proxy_url only; keep localhost services direct
            "max_turns": int(cfg.get("max_turns") or 220),
            "bash_timeout_s": int(cfg.get("cell_idle_s") or 180),
            "stream_idle_timeout_ms": int(float(cfg.get("stream_idle_timeout_ms") or 300000)),
            "images_max": int(cfg.get("images_max") or 20),
            "images_low": int(cfg.get("images_low") or 10),
            "budget_s": float(cfg.get("budget_s") or 3600),
            "startup_elapsed_s": float(cfg.get("startup_elapsed_s") or 0),
            "images_bytes_max": int(cfg.get("images_bytes_max") or 4_500_000),
            "jpeg_quality": int(cfg.get("jpeg_quality") or 82),
            "tool_output_max_chars": int(cfg.get("tool_output_max_chars") or 12000),
            "max_finish_redirects": int(cfg.get("max_finish_redirects") or 2),
            "sam3_url": str(os.environ.get("SAM3_URL") or cfg.get("sam3_url") or "http://127.0.0.1:18300"),
            "romav2_url": str(os.environ.get("ROMAV2_URL") or cfg.get("romav2_url") or "http://127.0.0.1:18320"),
            "batch_compiler": _as_bool(cfg.get("batch_compiler"), True),
            "speculative_compiler": _as_bool(cfg.get("speculative_compiler"), True),
            "decision_timeout_s": float(cfg.get("decision_timeout_s") or 6.5),
            "enable_decision_pass": _as_bool(cfg.get("enable_decision_pass"), False),
        }

    def request_stop(self) -> None:
        self._stop_requested.set()
        if self._agent is not None:
            try:
                self._agent.cancel()
            except Exception:
                pass
        if self._server is not None:
            self._server.stop()

    def run_safe(self) -> None:
        try:
            self._run_impl()
        except (EpisodeClosedError, Cancelled):
            LOG.info("EpisodeRunner %s closed during setup", self.episode_tag)
        except Exception as exc:
            LOG.exception("EpisodeRunner %s failed during setup", self.episode_tag)
            self.bridge.mark_aborted(f"{type(exc).__name__}: {exc}")

    def _run_impl(self) -> None:
        rec = Records(self.output_root, episode_tag=self.episode_tag)
        cfg = self._build_runtime_cfg()
        session_dir = rec.ep_dir / "session"
        workdir = session_dir / "workspace"
        bin_dir = session_dir / "bin"
        lib_dir = session_dir / "lib"
        tmp_dir = session_dir / "tmp"
        for d in (session_dir, workdir, bin_dir, lib_dir, tmp_dir):
            d.mkdir(parents=True, exist_ok=True)
        install_workspace_tools(bin_dir, lib_dir, "cad")

        ctx = build_episode_context(self.bridge.robot, cfg, rec)
        server = EpisodeKernelServer(
            self.bridge,
            ctx,
            rec,
            verify_active_on_finish=False,
            ep_meta=self.ep_meta,
        )
        ctx.bind_runtime(server)
        self._server = server

        try:
            if self._stop_requested.is_set():
                raise Cancelled()
            kernel_url = server.start()
            snap0 = self.bridge.latest_snapshot()
            self.bridge.robot.update_reference_joints(snap0)
            cams0 = self.bridge.robot.cameras_for(snap0)
            ctx.workspace_field.update(
                snap0,
                cams0,
                ctx.romav2,
                all_cam_models=self.bridge.robot.all_cameras_for(snap0),
                force=True,
            )
            if self.ep_meta is not None and self.bridge.robot._table_z_locked:
                self.ep_meta["verified_table_z"] = float(self.bridge.robot.table_z)
            server.queue_current_views(("head", "left_wrist", "right_wrist"), tag="step0")

            prompt_src = PKG_DIR / "components/prompt.md"
            prompt_text = prompt_src.read_text(encoding="utf-8")
            if self.bridge.reply_deadline is not None and cfg.get("use_relay_prompt"):
                from ..wire_profile import RELAY_PROMPT
                prompt_text = RELAY_PROMPT + "\n\n" + prompt_text
            (session_dir / "prompt.md").write_text(prompt_text, encoding="utf-8")
            task_text = build_task_card(self.bridge.robot, snap0)
            (session_dir / "task.md").write_text(task_text, encoding="utf-8")

            robocoliseum_dir = str(PKG_DIR.parents[1])
            agent_cfg = {
                "provider": cfg["provider"],
                "api_base": cfg["api_base"],
                "model": cfg["model"],
                "reasoning_effort": cfg["reasoning_effort"],
                "require_xhigh_effort": cfg["require_xhigh_effort"],
                "reasoning_summary": cfg["reasoning_summary"],
                "api_key_env": cfg["api_key_env"],
                "auth": cfg["auth"],
                "stream": cfg["stream"],
                "prompt_cache_key": cfg["prompt_cache_key"],
                "max_output_tokens": cfg["max_output_tokens"],
                "relay_max_output_tokens": cfg["relay_max_output_tokens"],
                "parallel_tool_calls": cfg["parallel_tool_calls"],
                "proxy_url": cfg["proxy_url"],
                "trust_env": cfg["trust_env"],
                "max_turns": cfg["max_turns"],
                "budget_s": cfg["budget_s"],
                "startup_elapsed_s": cfg["startup_elapsed_s"],
                "tool_output_max_chars": cfg["tool_output_max_chars"],
                "bash_timeout_s": cfg["bash_timeout_s"],
                "stream_idle_timeout_ms": cfg["stream_idle_timeout_ms"],
                "workdir": str(workdir),
                "shell_environment_policy": {
                    "inherit": "all",
                    "ignore_default_excludes": False,
                    "set": {
                        "FREEHAND_SESSION": str(session_dir),
                        "TRANSCRIPT_PATH": str(session_dir / "transcript.json"),
                        "FH_KERNEL_URL": kernel_url,
                        "OBS_DIR": str(rec.obs_dir),
                        "TMPDIR": str(tmp_dir),
                        "TMP": str(tmp_dir),
                        "TEMP": str(tmp_dir),
                        "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                        "PYTHONPATH": f"{PKG_DIR}:{robocoliseum_dir}",
                        "NO_PROXY": "127.0.0.1,localhost",
                        "no_proxy": "127.0.0.1,localhost",
                    },
                },
            }
            if self.bridge.reply_deadline is not None:
                agent_cfg.update(unbounded_connection_retries=False, stream_max_retries=1, request_max_retries=0)
            (session_dir / "config.json").write_text(json.dumps(agent_cfg, indent=2), encoding="utf-8")

            agent = EmbodiedAgent(
                root=session_dir,
                server=server,
                images_max=cfg["images_max"],
                images_low=cfg["images_low"],
                images_bytes_max=cfg["images_bytes_max"],
                jpeg_quality=cfg["jpeg_quality"],
                max_finish_redirects=cfg["max_finish_redirects"],
            )
            self._agent = agent
            if self._stop_requested.is_set():
                raise Cancelled()
            status, summary = agent.run_episode()
            rec.write_report(
                {
                    "status": status,
                    "summary": summary,
                    "robot_config": self.bridge.robot.robot_config,
                    "dispatches": ctx.act._dispatches_total,
                    "workspace": ctx.workspace_field.summary(),
                    "meta": {k: v for k, v in agent.meta.items() if k != "auth"},
                }
            )
            if not server.episode_over:
                if status == "error":
                    LOG.error("EpisodeRunner error: %s", summary)
                    # Mark finished cleanly with current summary if VLM exhausted retries, or abort on startup error
                    if self.bridge.reply_deadline is not None:
                        self.bridge.mark_aborted(str(summary))
                    else:
                        self.bridge.mark_finished(f"error: {summary}")
                else:
                    self.bridge.mark_finished(summary or status)
        except (EpisodeClosedError, Cancelled):
            LOG.info("EpisodeRunner %s closed by the relay", self.episode_tag)
        except TemporaryInferenceUnavailable as exc:
            LOG.warning("EpisodeRunner %s temporary inference outage: %s", self.episode_tag, exc.reason)
            self.bridge.mark_aborted(exc)
        except Exception as exc:
            LOG.exception("Unhandled error in EpisodeRunner %s", self.episode_tag)
            try:
                rec.write_report({"status": "crashed", "error": f"{type(exc).__name__}: {exc}"})
            except Exception:
                pass
            self.bridge.mark_aborted(f"{type(exc).__name__}: {exc}")
        finally:
            server.stop()
