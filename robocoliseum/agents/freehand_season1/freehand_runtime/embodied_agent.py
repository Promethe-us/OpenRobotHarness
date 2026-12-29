"""Minimal embodied FreeHand Agent adapter (Zero-Noise Context, Modulo Key Rotation, Zero-Token Finish Check)."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
from urllib.parse import urlparse

import numpy as np

from core_hw.records import JPEG_OBS_QUALITY, encode_jpeg
from core_hw.state import ARMS
from core_hw.urdf_spec import POS_TOL_M, SETTLE_STILL_RAD, SETTLE_TOL_RAD
from . import providers as _providers
from .agent import Agent, DEFAULT_CONFIG, IMAGE_TYPES, ModelError, image_payload, retry_delay
from .commit_auditor import CommitAuditor

OMITTED_IMAGE_NOTE = "[earlier camera frame omitted; kept on disk]"
DEFAULT_IMAGES_MAX = 64  # ALG: batch hysteresis ceiling for non-pinned images
DEFAULT_IMAGES_LOW = 40  # ALG: batch hysteresis target count after pruning
MAX_FINISH_REDIRECTS = 2  # ALG: bounded deterministic + stateless finish redirects
EST_HOME_STEPS = 16  # KIN: nominal steps to return arms home before completion
M_TO_MM = 1000.0  # KIN: metric-to-millimeter unit scale factor
MIN_POOL_SWEEP_ATTEMPTS = 8  # ALG: minimum bounded transient retry sweep across API key pool
BAD_KEY_RETRY_WAIT_S = 0.25  # ALG: brief pause after dropping a forbidden key from rotation pool


class _EpisodeEnded(Exception):
    """Internal control-flow signal raised before any extra LLM call once Bridge terminates."""


def _map_provider(api_name: str | None) -> str:
    raw = (api_name or os.environ.get("LLM_API") or "responses").strip().lower()
    if raw in ("openai", "chat", "chat-completions", "chat_completions"):
        return _providers.CHAT
    return _providers.RESPONSES


def build_freehand_config(
    *,
    deploy_cfg: dict[str, Any],
    workspace_dir: Path,
    bin_dir: Path,
    lib_dir: Path,
    session_dir: Path,
    obs_dir: Path,
    kernel_url: str,
) -> dict[str, Any]:
    provider = _map_provider(deploy_cfg.get("api"))
    model = os.environ.get("LLM_MODEL") or deploy_cfg.get("model") or "openai.gpt-6.3-astra"
    api_base = os.environ.get("LLM_BASE_URL") or deploy_cfg.get("api_base") or "https://api.openai.com/v1"
    effort = os.environ.get("LLM_REASONING_EFFORT") or deploy_cfg.get("reasoning_effort") or "xhigh"
    raw_proxy = os.environ.get("LLM_PROXY")
    if raw_proxy is None:
        raw_proxy = deploy_cfg.get("proxy_url")
    trust_env_raw = os.environ.get("LLM_TRUST_ENV")
    if trust_env_raw is not None:
        trust_env = trust_env_raw.strip().lower() not in ("0", "false", "no", "off")
    else:
        trust_env = bool(deploy_cfg.get("trust_env", True))

    host = (urlparse(str(api_base)).hostname or "").lower()
    is_cache_host = host == "api.openai.com" or "tars" in host
    py_bin = str(Path(sys.executable).resolve().parent)
    policy_root = str(Path(__file__).resolve().parents[1])
    cur_path = os.environ.get("PATH", "")
    new_path = f"{bin_dir}:{py_bin}:{cur_path}" if cur_path else f"{bin_dir}:{py_bin}"
    new_pypath = f"{lib_dir}:{policy_root}"

    cfg = dict(DEFAULT_CONFIG)
    cfg.update({
        "model": str(model),
        "api_base": str(api_base),
        "provider": provider,
        "api_key_env": "LLM_API_KEY",
        "auth": "api_key" if os.environ.get("LLM_API_KEY") else "none",
        "stream": bool(deploy_cfg.get("stream", True)),
        "prompt_cache_key": bool(deploy_cfg.get("prompt_cache_key", is_cache_host)),
        "reasoning_effort": str(effort),
        "reasoning_summary": None,
        "max_output_tokens": int(deploy_cfg.get("max_tokens") or 32000),
        "parallel_tool_calls": False,
        "keep_reasoning_items": True,
        "workdir": str(workspace_dir),
        "bash_timeout_s": int(deploy_cfg.get("cell_total_s") or 1800),
        "max_turns": int(deploy_cfg.get("max_turns") or 220),
        "status_line": True,
        "proxy_url": raw_proxy,
        "trust_env": trust_env,
        "request_max_retries": 4,
        "stream_max_retries": 5,
        "shell_environment_policy": {
            "inherit": "all",
            "ignore_default_excludes": False,
            "set": {
                "PATH": new_path,
                "PYTHONPATH": new_pypath,
                "FREEHAND_SESSION": str(session_dir),
                "OBS_DIR": str(obs_dir),
                "FH_KERNEL_URL": kernel_url,
                "NO_PROXY": "127.0.0.1,localhost",
                "no_proxy": "127.0.0.1,localhost",
            },
        },
    })
    return cfg


def _jpeg_part(provider_name: str, jpg_bytes: bytes) -> dict[str, Any]:
    url = "data:image/jpeg;base64," + base64.b64encode(jpg_bytes).decode("ascii")
    if provider_name == _providers.CHAT:
        return {"type": "image_url", "image_url": {"url": url, "detail": "auto"}}
    return {"type": "input_image", "image_url": url, "detail": "auto"}


def proprioceptive_finish_check(
    robot: Any,
    snap: Any,
    prev_snap: Any | None,
    act_eng: Any | None,
) -> tuple[bool, list[str]]:
    """Deterministic zero-token proprioceptive completion check (0 VLM calls, 0 extra images)."""
    reasons: list[str] = []

    if prev_snap is not None and snap.step is not None and prev_snap.step is not None and snap.step != prev_snap.step:
        for arm in ARMS:
            dq = float(np.max(np.abs(snap.arms[arm].joints - prev_snap.arms[arm].joints)))
            if dq > SETTLE_STILL_RAD:
                reasons.append(f"{arm} arm joints unsettled (max_dq={dq:.4f} rad > {SETTLE_STILL_RAD:.4f})")

    if act_eng is not None:
        fault = getattr(act_eng, "_unresolved_fault", None)
        if isinstance(fault, dict) and fault.get("reason"):
            reasons.append(
                f"unresolved motion fault on {fault.get('arm', 'arm')}: {fault['reason']} (step={fault.get('step')})"
            )

        for arm in ARMS:
            jaw_m, grasped = act_eng._jaw_status(snap, arm)
            g_cmd = act_eng._latched_g(arm, snap)
            g_touch = float(getattr(robot, "g_touch", 0.0))
            in_hold_band = bool(
                jaw_m >= float(robot.jaw_min_m) + POS_TOL_M
                and jaw_m <= float(robot.jaw_max_m) - POS_TOL_M
                and (g_cmd <= 0.5 * g_touch or float(snap.arms[arm].gripper) < 1.0 - SETTLE_TOL_RAD)
            )
            if grasped or in_hold_band:
                reasons.append(
                    f"{arm} gripper still appears to hold an item (jaw_gap={jaw_m * M_TO_MM:.1f} mm)"
                )

    return len(reasons) == 0, reasons


class EmbodiedAgent(Agent):
    """Pure FreeHand Agent with causal observation delivery, modulo key rotation, and zero-token finish check."""

    def __init__(
        self,
        *,
        session_dir: Path,
        bridge: Any,
        kernel_server: Any,
        rec: Any,
        deploy_cfg: dict[str, Any],
        prompt_text: str,
        task_text: str,
        start_pictures: list[tuple[str, Any]],
        card_used: dict[str, Any] | None = None,
    ):
        super().__init__(session_dir)
        self.log_to_stderr = False
        self.bridge = bridge
        self.kernel_server = kernel_server
        self.rec = rec
        self.deploy_cfg = dict(deploy_cfg)
        self.prompt_text = prompt_text
        self.task_text = task_text
        self.start_pictures = list(start_pictures)
        self.card_used = dict(card_used or {})
        self.obs_queue = session_dir / ".pending_obs.jsonl"
        self.images_max = int(deploy_cfg.get("images_max") or DEFAULT_IMAGES_MAX)
        self.images_low = int(deploy_cfg.get("images_low") or DEFAULT_IMAGES_LOW)
        self.jpeg_quality = int(deploy_cfg.get("jpeg_quality") or JPEG_OBS_QUALITY)
        raw_redirects = deploy_cfg.get("max_finish_redirects", MAX_FINISH_REDIRECTS)
        self.max_finish_redirects = min(MAX_FINISH_REDIRECTS, max(0, int(raw_redirects)))
        self.nudges_used = 0
        self.pinned_urls: set[str] = set()
        self.images_shown = 0
        self.images_dropped = 0
        self.final_end = "unknown"
        self.final_summary = ""
        self.errors: list[str] = []
        self._last_step = 0
        self._api_keys = [k.strip() for k in os.environ.get("LLM_API_KEYS", "").split(",") if k.strip()]
        if not self._api_keys:
            single = os.environ.get("LLM_API_KEY", "").strip()
            if single:
                self._api_keys = [single]
        self._key_idx = 0
        self.commit_auditor = CommitAuditor(self.deploy_cfg, api_keys=self._api_keys)

    def setup_session(self, fh_cfg: dict[str, Any]) -> None:
        (self.h / "config.json").write_text(json.dumps(fh_cfg, indent=2) + "\n", encoding="utf-8")
        (self.h / "prompt.md").write_text(self.prompt_text, encoding="utf-8")
        (self.h / "task.md").write_text(self.task_text, encoding="utf-8")

    def _rotate_api_key(self) -> None:
        if len(self._api_keys) > 1:
            self._key_idx = (self._key_idx + 1) % len(self._api_keys)
            os.environ["LLM_API_KEY"] = self._api_keys[self._key_idx]

    def _drop_bad_api_key(self) -> bool:
        if len(self._api_keys) <= 1:
            return False
        idx = self._key_idx % len(self._api_keys)
        self._api_keys.pop(idx)
        self._key_idx = idx % len(self._api_keys)
        os.environ["LLM_API_KEY"] = self._api_keys[self._key_idx]
        return True

    def on_transient_retry(self, attempt: int, reason: str) -> None:
        self._rotate_api_key()

    def _build_turn0_message(self) -> dict[str, Any]:
        parts: list[dict[str, Any]] = [{"type": "input_text", "text": self.task_text}]
        for label, img in self.start_pictures:
            jpg = encode_jpeg(img, self.jpeg_quality)
            self.images_shown += 1
            self.rec.save_picture(self.images_shown, f"turn0_{label}", jpg)
            part = _jpeg_part(self.provider.name, jpg)
            self.pinned_urls.add(image_payload(part))
            parts.append({"type": "input_text", "text": f"[Turn-0 {label}]"})
            parts.append(part)
        return self.provider.user(parts)

    def _count_and_prune_images(self) -> tuple[int, int]:
        """Batch hysteresis pruning of non-pinned images to protect KV cache and stay under token limits."""
        slots: list[tuple[int, int, str]] = []
        for i, it in enumerate(self.items):
            content = it.get("content")
            if not isinstance(content, list):
                continue
            for j, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") in IMAGE_TYPES:
                    payload = image_payload(part)
                    if payload and payload not in self.pinned_urls:
                        slots.append((i, j, payload))
        total_imgs = len(slots) + len(self.pinned_urls)
        if len(slots) <= self.images_max:
            return total_imgs, 0
        to_drop = max(0, len(slots) - self.images_low)
        dropped = 0
        for i, j, _ in slots[:to_drop]:
            self.items[i]["content"][j] = {"type": "input_text", "text": OMITTED_IMAGE_NOTE}
            dropped += 1
        if dropped:
            self.images_dropped += dropped
            self.save_transcript(good=False)
        return total_imgs - dropped, dropped

    def flush_notes(self) -> None:
        """Append ONLY explicitly queued images strictly AFTER function_call_output and transcript edits."""
        super().flush_notes()
        if not self.obs_queue.is_file():
            return
        raw_lines = [ln.strip() for ln in self.obs_queue.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.obs_queue.unlink(missing_ok=True)
        if not raw_lines:
            return
        parts: list[dict[str, Any]] = []
        for ln in raw_lines:
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            p = Path(str(rec.get("path") or ""))
            if not p.is_file():
                continue
            raw_bytes = p.read_bytes()
            if not raw_bytes[:3] == b"\xff\xd8\xff":
                import cv2

                arr = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if arr is None:
                    continue
                rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
                raw_bytes = encode_jpeg(rgb, self.jpeg_quality)
            self.images_shown += 1
            self.rec.save_picture(self.images_shown, str(rec.get("cam") or "view"), raw_bytes)
            cap = str(rec.get("caption") or f"step={rec.get('step')} cam={rec.get('cam')}")
            parts.append({"type": "input_text", "text": f"[{cap}]"})
            parts.append(_jpeg_part(self.provider.name, raw_bytes))
        if parts:
            self.items.append(self.provider.user(parts))

    def status_line(self) -> str:
        snap = self.kernel_server.latest_snapshot()
        robot = self.kernel_server.robot
        step = snap.step or 0
        limit = snap.step_limit or 0
        dstep = step - self._last_step
        self._last_step = step
        rem = max(0, limit - step) if limit else 0
        arm_strs = []
        for arm in ("left", "right"):
            r = snap.arms[arm]
            gap_mm = 1000.0 * robot.jaw_gap_m(r.gripper)
            pos = robot.fk(arm, r.joints, offset_local=robot.grasp_offset_xyz)[:3, 3]
            arm_strs.append(f"{arm[0].upper()}=({pos[0]:+.3f},{pos[1]:+.3f},{pos[2]:+.3f},{gap_mm:.1f}mm)")
        elapsed_s = max(0.0, time.time() - float(self.meta.get("t0") or time.time()))
        tok = self.context_est or self.meta.get("last_context_tokens") or 0
        method_ctx = getattr(self.kernel_server, "method_ctx", None)
        wm_suffix = ""
        if method_ctx is not None:
            act_eng = getattr(method_ctx, "act", None)
            per_eng = getattr(method_ctx, "perceive", None)
            hold_bits: list[str] = []
            if act_eng is not None and hasattr(act_eng, "_jaw_status") and hasattr(act_eng, "workspace_field"):
                for arm in ("left", "right"):
                    _, held = act_eng._jaw_status(snap, arm)
                    drop_m, _ = act_eng.workspace_field.get_held_extent(arm)
                    slip_flag = bool(
                        not held
                        and getattr(act_eng, "_expected_holding", {}).get(arm, False)
                    )
                    q_home = getattr(act_eng, "_q_home", None)
                    at_home = bool(
                        q_home is not None
                        and arm in snap.arms
                        and float(
                            np.max(
                                np.abs(
                                    np.asarray(snap.arms[arm].joints, dtype=np.float64)
                                    - np.asarray(q_home[(0 if arm == "left" else 6):(6 if arm == "left" else 12)], dtype=np.float64)
                                )
                            )
                        )
                        <= 2.0 * SETTLE_TOL_RAD
                    )
                    home_sfx = "@home" if at_home else ""
                    if held:
                        hold_bits.append(f"{arm[0].upper()}:HOLD({int(round(1000.0 * drop_m))}mm){home_sfx}")
                    elif slip_flag:
                        hold_bits.append(f"{arm[0].upper()}:SLIP_EMPTY{home_sfx}")
                    else:
                        hold_bits.append(f"{arm[0].upper()}:open{home_sfx}")
            ent_str = ""
            if per_eng is not None:
                ents = list(getattr(per_eng, "last_entities", []) or [])[-3:]
                if ents:
                    ent_parts = [
                        f"{e.get('id', '?')}@{e['xyz'][0]:+.2f},{e['xyz'][1]:+.2f},{e['xyz'][2]:+.2f}"
                        for e in ents
                        if isinstance(e, dict) and e.get("xyz") is not None
                    ]
                    if ent_parts:
                        ent_str = " | seen " + ",".join(ent_parts)
            ms_str = ""
            if act_eng is not None:
                ok_n = int(getattr(act_eng, "_moves_ok", 0))
                tot_n = int(getattr(act_eng, "_moves_total", 0))
                fault = getattr(act_eng, "_unresolved_fault", None)
                f_txt = str(fault.get("reason") or "fault") if isinstance(fault, dict) else "clean"
                w_ring = getattr(act_eng, "commit_witness", None)
                w_n = len(getattr(w_ring, "_entries", [])) if w_ring is not None else 0
                ms_str = f" | moves={ok_n}/{tot_n} {f_txt} w={w_n}"
            wm_suffix = f" | wm[{' '.join(hold_bits)}{ent_str}{ms_str}]"
        return (
            f"[harness] turn {self.meta['turn']} | step {step}/{limit} (+{dstep} this turn, rem {rem}) | "
            f"{' '.join(arm_strs)} | tok {tok} | {elapsed_s:.0f}s{wm_suffix}"
        )

    def call_model(self) -> dict[str, Any]:
        if self.bridge.over:
            raise _EpisodeEnded()
        self._count_and_prune_images()
        max_attempts = max(MIN_POOL_SWEEP_ATTEMPTS, len(self._api_keys) * 2)
        attempt = 0
        while True:
            if self.bridge.over:
                raise _EpisodeEnded()
            try:
                resp = super().call_model()
                self.rec.event({"kind": "reply", "turn": int(self.meta.get("turn") or 0) + 1})
                return resp
            except ModelError as exc:
                body_low = (exc.body or "").lower()
                if (exc.status == 403 or "no_default_group" in body_low) and len(self._api_keys) > 1 and attempt < max_attempts:
                    attempt += 1
                    self._drop_bad_api_key()
                    self._sleep(BAD_KEY_RETRY_WAIT_S)
                    continue
                retryable = (
                    exc.status in (429, 502, 503, 504)
                    or "rate" in body_low
                    or "temporarily unavailable" in body_low
                    or "overloaded" in body_low
                )
                if not retryable or attempt >= max_attempts:
                    raise
                attempt += 1
                self._rotate_api_key()
                wait_s = retry_delay(attempt - 1)
                self._sleep(wait_s)

    def run(self) -> int:
        with self._session_lock():
            resumed = self.start()
            if not resumed:
                self.items = [self._build_turn0_message()]
                self.save_transcript()
            status, summary = "done", ""
            last_redirect_step: int | None = None
            while True:
                try:
                    status, summary = self.run_turn(interactive=False)
                except _EpisodeEnded:
                    status, summary = "episode_over", "Episode terminated by RoboDojo evaluator."
                    break
                if self.bridge.over:
                    status = "episode_over"
                    break
                if status == "done" and self.nudges_used < self.max_finish_redirects:
                    method_ctx = getattr(self.kernel_server, "method_ctx", None)
                    act_eng = getattr(method_ctx, "act", None) if method_ctx is not None else None
                    snap_now = self.kernel_server.latest_snapshot()
                    if last_redirect_step is not None and snap_now.step == last_redirect_step:
                        break
                    ok_finish, reasons = proprioceptive_finish_check(
                        self.kernel_server.robot,
                        snap_now,
                        getattr(self.kernel_server, "_prev_snap", None),
                        act_eng,
                    )
                    if not ok_finish and reasons:
                        self.nudges_used += 1
                        last_redirect_step = snap_now.step
                        msg = (
                            "[proprioceptive completion check] Before ending, verify these physical states: "
                            + "; ".join(reasons)
                            + ". Inspect live views or resolve if unintended, otherwise confirm completion."
                        )
                        self.items.append(self.provider.user([{"type": "input_text", "text": msg}]))
                        self.save_transcript(good=True)
                        if int(self.meta.get("turn") or 0) < int(self.cfg.get("max_turns") or 220):
                            continue

                    rem_steps = getattr(snap_now, "steps_left", None)
                    enough_steps = rem_steps is None or int(rem_steps) >= 2 * EST_HOME_STEPS
                    if ok_finish and enough_steps and os.environ.get("ABLATION_1214_COMMIT_AUDIT", "0") != "0":
                        witness_ring = getattr(act_eng, "commit_witness", None) if act_eng is not None else None
                        audit = self.commit_auditor.verify_completion(snap_now, witness_ring=witness_ring)
                        if not audit.skipped and not audit.passed:
                            self.nudges_used += 1
                            last_redirect_step = snap_now.step
                            if audit.auditor_unparsed:
                                self.errors.append(audit.warning)
                                self.rec.event({
                                    "kind": "commit_audit_unparsed",
                                    "warning": audit.warning,
                                    "attempts": audit.attempts,
                                })
                                audit_msg = (
                                    f"[commit audit warning] {audit.warning} "
                                    "Inspect live camera views and verify every instruction clause before finishing."
                                )
                            else:
                                self.rec.event({
                                    "kind": "commit_audit_redirect",
                                    "missing_clauses": audit.missing_clauses,
                                    "reason": audit.reason,
                                })
                                detail_str = "; ".join(audit.missing_clauses) if audit.missing_clauses else audit.reason
                                audit_msg = (
                                    f"[commit audit] Completion audit flagged missing/unverified requirement(s): {detail_str}. "
                                    "Inspect live camera views and resolve before finishing."
                                )
                            self.items.append(self.provider.user([{"type": "input_text", "text": audit_msg}]))
                            self.save_transcript(good=True)
                            if int(self.meta.get("turn") or 0) < int(self.cfg.get("max_turns") or 220):
                                continue
                break
            self.final_end = "finish" if status == "done" else status
            self.final_summary = str(summary or "")
            self.finish(self.final_end, self.final_summary)
            return 0
