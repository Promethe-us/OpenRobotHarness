"""Stateless out-of-band multi-view completion auditor (no demo goal frame comparison, non-fail-open)."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import ssl
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

from core_hw.records import JPEG_OBS_QUALITY, encode_jpeg
from core_hw.state import CAMERAS
from . import providers as _providers

# Strictly grounded auditor constants
AUDITOR_REASONING_EFFORT = "medium"  # ALG: stateless out-of-band auditor reasoning effort
AUDITOR_MAX_OUTPUT_TOKENS = 4096  # ALG: minimum output token budget preventing reasoning truncation
AUDITOR_TIMEOUT_S = 120.0  # ALG: HTTP request timeout for stateless completion audit (s)
AUDITOR_MAX_PARSE_RETRIES = 1  # ALG: single clean retry on truncated/unparseable auditor JSON
AUDITOR_MAX_WITNESS_IMGS = 4  # ALG: max pre-retract witness close-up images attached to audit
AUDITOR_SYSTEM_PROMPT = (
    "You are an independent robot manipulation completion auditor. "
    "Compare ONLY the task instruction against the live multi-view camera frames "
    "(head, left_wrist, right_wrist) and the pre-retract close-up witness frames. "
    "Do NOT assume success if an object is still unmoved, misaligned, tilted, unseated, "
    "or if a target clause is unverified. "
    "Return ONLY valid JSON with keys: "
    '{"pass": boolean, "missing_clauses": string[], "reason": string}.'
)


@dataclass
class CommitAuditResult:
    passed: bool
    missing_clauses: list[str] = field(default_factory=list)
    reason: str = ""
    auditor_unparsed: bool = False
    warning: str = ""
    skipped: bool = False
    attempts: int = 0
    raw_text: str = ""


def _resolve_instruction(snap: Any, fallback_text: str = "") -> str:
    info = getattr(snap, "info", None)
    if isinstance(info, dict):
        extra = info.get("extra_info")
        if isinstance(extra, dict):
            det = extra.get("detailed_instruction")
            if isinstance(det, str) and det.strip():
                return det.strip()
        det_top = info.get("detailed_instruction")
        if isinstance(det_top, str) and det_top.strip():
            return det_top.strip()
    instr = getattr(snap, "instruction", "")
    if isinstance(instr, str) and instr.strip():
        return instr.strip()
    return str(fallback_text or "").strip()


def _parse_verdict_json(raw_text: str) -> dict[str, Any] | None:
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    cand = fenced.group(1) if fenced else txt
    if not cand.startswith("{"):
        m_obj = re.search(r"\{.*\}", cand, flags=re.DOTALL)
        if not m_obj:
            return None
        cand = m_obj.group(0)
    try:
        parsed = json.loads(cand)
    except Exception:
        return None
    if not isinstance(parsed, dict) or "pass" not in parsed or not isinstance(parsed["pass"], bool):
        return None
    missing_raw = parsed.get("missing_clauses") or []
    missing = [str(x).strip() for x in missing_raw if str(x).strip()] if isinstance(missing_raw, list) else []
    reason = str(parsed.get("reason") or "").strip()
    return {"pass": bool(parsed["pass"]), "missing_clauses": missing, "reason": reason}


def _extract_response_text(resp: dict[str, Any], provider_name: str) -> tuple[str, bool]:
    """Return (assistant_text, is_truncated) from normalized or raw API response."""
    status = str(resp.get("status") or "completed").lower()
    if provider_name == _providers.CHAT and "choices" in resp:
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        text = str(msg.get("content") or "")
        trunc = choice.get("finish_reason") == "length"
        return text, trunc

    trunc = status == "incomplete"
    out_items = resp.get("output")
    if isinstance(out_items, list):
        chunks: list[str] = []
        for it in out_items:
            if not isinstance(it, dict):
                continue
            if it.get("type") == "message":
                for p in it.get("content") or []:
                    if isinstance(p, dict) and p.get("type") in ("output_text", "text"):
                        chunks.append(str(p.get("text") or ""))
        return "".join(chunks), trunc
    if isinstance(out_items, dict):
        return str(out_items.get("content") or ""), trunc
    return str(resp.get("output_text") or ""), trunc


class CommitAuditor:
    """Stateless multi-view completion verifier using live views + pre-retract witness close-ups."""

    def __init__(
        self,
        deploy_cfg: dict[str, Any],
        *,
        api_keys: list[str] | None = None,
        call_fn: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
    ):
        self.deploy_cfg = dict(deploy_cfg or {})
        self.model = str(os.environ.get("LLM_MODEL") or self.deploy_cfg.get("model") or "openai.gpt-6.3-astra")
        self.api_base = str(os.environ.get("LLM_BASE_URL") or self.deploy_cfg.get("api_base") or "").strip()
        raw_api = str(self.deploy_cfg.get("api") or os.environ.get("LLM_API") or "responses").strip().lower()
        self.provider_name = _providers.CHAT if raw_api in ("openai", "chat", "chat-completions", "chat_completions") else _providers.RESPONSES
        self.max_output_tokens = max(
            AUDITOR_MAX_OUTPUT_TOKENS,
            int(self.deploy_cfg.get("auditor_max_output_tokens") or AUDITOR_MAX_OUTPUT_TOKENS),
        )
        self.reasoning_effort = AUDITOR_REASONING_EFFORT
        self._api_keys = list(api_keys or [])
        if not self._api_keys:
            env_keys = [k.strip() for k in os.environ.get("LLM_API_KEYS", "").split(",") if k.strip()]
            if env_keys:
                self._api_keys = env_keys
            elif os.environ.get("LLM_API_KEY", "").strip():
                self._api_keys = [os.environ["LLM_API_KEY"].strip()]
        self._key_idx = 0
        self._call_fn = call_fn

    def is_configured(self) -> bool:
        return self._call_fn is not None or bool(self.api_base)

    def _next_key(self) -> str | None:
        if not self._api_keys:
            return os.environ.get("LLM_API_KEY")
        k = self._api_keys[self._key_idx % len(self._api_keys)]
        self._key_idx = (self._key_idx + 1) % len(self._api_keys)
        return k

    def _build_request_body(
        self,
        instruction: str,
        live_images: list[tuple[str, bytes]],
        witness_images: list[tuple[str, bytes]],
        retry_hint: str = "",
    ) -> dict[str, Any]:
        text_header = (
            f"Instruction to verify:\n{instruction}\n\n"
            "Inspect the live camera views (head, left_wrist, right_wrist) and the pre-retract close-up "
            "commit witness views below. Verify every spatial, alignment, containment, and actuation clause. "
            "Respond ONLY with JSON: "
            '{"pass": true|false, "missing_clauses": [...], "reason": "..."}.'
        )
        if retry_hint:
            text_header += f"\n\n[RETRY NOTICE]: {retry_hint}"

        if self.provider_name == _providers.CHAT:
            content: list[dict[str, Any]] = [{"type": "text", "text": text_header}]
            for lbl, jpg in live_images + witness_images:
                url = "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")
                content.append({"type": "text", "text": f"[{lbl}]"})
                content.append({"type": "image_url", "image_url": {"url": url, "detail": "auto"}})
            return {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": AUDITOR_SYSTEM_PROMPT},
                    {"role": "user", "content": content},
                ],
                "max_completion_tokens": self.max_output_tokens,
                "reasoning_effort": self.reasoning_effort,
                "stream": False,
            }

        parts: list[dict[str, Any]] = [{"type": "input_text", "text": text_header}]
        for lbl, jpg in live_images + witness_images:
            url = "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")
            parts.append({"type": "input_text", "text": f"[{lbl}]"})
            parts.append({"type": "input_image", "image_url": url, "detail": "auto"})
        return {
            "model": self.model,
            "instructions": AUDITOR_SYSTEM_PROMPT,
            "input": [{"type": "message", "role": "user", "content": parts}],
            "reasoning": {"effort": self.reasoning_effort},
            "max_output_tokens": self.max_output_tokens,
            "store": False,
            "stream": False,
        }

    def _default_http_call(self, body: dict[str, Any], provider_name: str) -> dict[str, Any]:
        suffix = "/chat/completions" if provider_name == _providers.CHAT else "/responses"
        url = self.api_base.rstrip("/") + suffix
        raw_proxy = os.environ.get("LLM_PROXY")
        if raw_proxy is None:
            raw_proxy = self.deploy_cfg.get("proxy_url")
        trust_env_raw = os.environ.get("LLM_TRUST_ENV")
        trust_env = (
            trust_env_raw.strip().lower() not in ("0", "false", "no", "off")
            if trust_env_raw is not None
            else bool(self.deploy_cfg.get("trust_env", True))
        )
        handlers: list[Any] = []
        if raw_proxy and str(raw_proxy).strip().lower() not in ("off", "none", "direct", "false", "0"):
            p = str(raw_proxy).strip()
            handlers.append(urllib.request.ProxyHandler({"http": p, "https": p}))
        elif (raw_proxy and str(raw_proxy).strip().lower() in ("off", "none", "direct", "false", "0")) or not trust_env:
            handlers.append(urllib.request.ProxyHandler({}))
        handlers.extend([urllib.request.HTTPHandler(), urllib.request.HTTPSHandler(context=ssl.create_default_context())])
        opener = urllib.request.build_opener(*handlers)

        attempts = max(2, len(self._api_keys) + 1)
        last_exc: Exception | None = None
        for _ in range(attempts):
            headers = {"Content-Type": "application/json"}
            tok = self._next_key()
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
            req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
            try:
                with opener.open(req, timeout=AUDITOR_TIMEOUT_S) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code not in (401, 403, 429, 502, 503, 504):
                    raise
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"CommitAuditor HTTP call failed: {last_exc}")

    def verify_completion(
        self,
        snap: Any,
        *,
        instruction: str | None = None,
        witness_ring: Any = None,
        witness_paths: list[tuple[str, Path]] | None = None,
    ) -> CommitAuditResult:
        """Run stateless multi-view completion audit (zero demo images, non-fail-open)."""
        if not self.is_configured():
            return CommitAuditResult(passed=True, skipped=True, reason="no_auditor_endpoint")

        instr = str(instruction or _resolve_instruction(snap)).strip()
        if not instr:
            instr = "Complete the requested manipulation task cleanly."

        live_images: list[tuple[str, bytes]] = []
        imgs = getattr(snap, "images", {}) or {}
        for cam in CAMERAS:
            if cam in imgs and imgs[cam] is not None:
                live_images.append((f"live_{cam}", encode_jpeg(imgs[cam], JPEG_OBS_QUALITY)))

        witness_images: list[tuple[str, bytes]] = []
        w_list = list(witness_paths or [])
        if not w_list and witness_ring is not None:
            w_list = witness_ring.latest_paths(max_entries=2)
        for lbl, wp in w_list[-AUDITOR_MAX_WITNESS_IMGS:]:
            p = Path(wp)
            if p.is_file():
                witness_images.append((f"witness_{lbl}", p.read_bytes()))

        retry_hint = ""
        last_raw = ""
        for attempt in range(1, AUDITOR_MAX_PARSE_RETRIES + 2):
            body = self._build_request_body(instr, live_images, witness_images, retry_hint=retry_hint)
            try:
                resp = (
                    self._call_fn(body, self.provider_name)
                    if self._call_fn is not None
                    else self._default_http_call(body, self.provider_name)
                )
            except Exception as exc:
                return CommitAuditResult(
                    passed=False,
                    auditor_unparsed=True,
                    reason="auditor_transport_error",
                    warning=f"auditor_unparsed: transport error ({exc})",
                    attempts=attempt,
                )

            txt, is_trunc = _extract_response_text(resp, self.provider_name)
            last_raw = txt
            parsed = _parse_verdict_json(txt)
            if parsed is not None and not is_trunc:
                return CommitAuditResult(
                    passed=parsed["pass"],
                    missing_clauses=parsed["missing_clauses"],
                    reason=parsed["reason"],
                    auditor_unparsed=False,
                    attempts=attempt,
                    raw_text=txt,
                )
            retry_hint = (
                "Previous output was truncated or invalid JSON. "
                'Reply concisely with ONLY a single valid JSON object: {"pass": bool, "missing_clauses": [...], "reason": "..."}.'
            )

        return CommitAuditResult(
            passed=False,
            auditor_unparsed=True,
            reason="auditor_unparsed",
            warning="auditor_unparsed: response truncated or invalid JSON after retry; refusing fail-open pass.",
            attempts=AUDITOR_MAX_PARSE_RETRIES + 1,
            raw_text=last_raw,
        )
