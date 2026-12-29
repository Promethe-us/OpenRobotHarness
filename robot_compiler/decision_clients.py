"""System-1 multimodal decision model clients (`gemini-decision-2` + deterministic mock)."""

from __future__ import annotations

import base64
import os
import time
from typing import Any

import httpx

from .contracts import STOP_REASONS, DecisionModelClient, DecisionResult

DEFAULT_GEMINI_DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
DEFAULT_GEMINI_DECISION_MODEL = "gemini-decision-2"

_DEFAULT_STOP_CRITERIA: dict[str, str] = {
    "ALL_SAFE": "All stages S1..SM look visually coherent, on-target, and collision-free.",
    "MISALIGNED": "A stage misses its target into empty air or is offset by >~3 cm.",
    "WRONG_TARGET": "A stage moves away from the task target or aims at the wrong object.",
    "BAD_ORIENTATION": "Gripper/hand orientation is clearly incompatible with the target.",
    "COLLISION_RISK": "Trajectory plunges into the table or sweeps through an obstacle.",
    "CALIBRATION_DRIFT": "White dashed t0 outline in head Clean(t0) is >~5 cm off the real gripper/hand.",
    "OCCLUDED_UNCERTAIN": "Target geometry is completely occluded across all views.",
    "POST_CONTACT_VERIFY": "Blind fine mating/insertion genuinely needs a fresh frame after contact.",
}


def _overlay_legend(effector_mode: str) -> str:
    mode = str(effector_mode or "").strip().lower()
    if mode == "dex_skeleton":
        eff_line = (
            "EFFECTOR: Full color-coded 5-finger articulated skeleton (T=red I=green M=blue R=yellow P=magenta; "
            "palm -> joints -> white-ringed fingertip pads) marks the predicted END STATE at S_k."
        )
    elif mode == "inner_wall":
        eff_line = (
            "EFFECTOR: Paired colored inner clamping-wall pad polygons (no outer frame clutter) mark the END STATE at S_k; "
            "the open space between the two inner walls is the physical clamping region. "
            "CYAN=open transit/approach, YELLOW=grasp close/insert, ORANGE=holding/lift/place."
        )
    elif mode == "fingertips":
        eff_line = (
            "EFFECTOR: 5 color-coded fingertip contact dots (T=red thumb, I=green index, M=blue middle, R=yellow ring, P=magenta pinky) "
            "mark the predicted distal fingertip pad centers at S_k (no arm bone clutter). "
            "For thin rims/walls/handles (bowls, lids, boxes, books), a valid pinch places T on one side/interior and I/M opposing the "
            "outer rim/face (hand center is naturally offset to the rim, NOT over the bowl centroid). "
            "Judge safety by whether fingertips bracket/contact the target at plausible h_table without >3cm empty-air miss or table plunge (h_table < 0)."
        )
    else:
        eff_line = (
            "EFFECTOR: Colored gripper inner-wall pads or 5-finger skeleton (T/I/M/R/P) marks the END STATE at S_k; "
            "CYAN=open transit/approach, YELLOW=grasp close/insert, ORANGE=holding/lift/place."
        )
    return "\n".join(
        [
            eff_line,
            (
                "HEIGHT & TABLE CUES: Green dashed vertical pin drops straight down from fingertips/jaws to table_z "
                "(crosshair = tabletop footprint) and each stage caption reports kinematic h_table = height above table_z in cm. "
                "A LONG vertical pin / high h_table during GRASP_CLOSE means hovering far above the object in empty air; "
                "h_table < 0cm or missing/upward pin means plunging below the table surface! "
                "Matching green dashed ground-shadow curve shows the path projected onto table_z."
            ),
            (
                "TRAIL & CHECK: Muted grey dashed curve = prior stages; bold stage-colored arrowed curve = swept path S_{k-1}->S_k; "
                "faint white dashed outline in head Clean(t0) = t0 self-check; bottom-left bar = 2cm."
            ),
            (
                "STATIC-t0 REMINDER: Every stage is rendered onto the static t0 RGB background. "
                "After grasping an object (LIFT/CARRY/PLACE_OPEN or [POST_CONTACT]), the object still appears at its old t0 location "
                "even though the hand is carrying it — do NOT flag valid post-grasp carries or wide-rim dexterous hand grasps as misaligned."
            ),
        ]
    )


def build_decision_prompt_and_questions(
    *,
    task_text: str,
    stage_manifest: list[dict[str, Any]],
    zone_descriptions: list[str],
    has_t0_arm_check: bool = False,
    custom_rubric: str = "",
    effector_mode: str = "",
    image_labels: list[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build high-SNR interleaved context text + typed `gemini-decision-2` questions."""
    m = len(stage_manifest)
    lines = [
        f"TASK: {task_text}",
        "GOAL: Commit the longest safe prefix S1..Sk in one chunk; stop strictly before any clear error (>3cm miss into empty air, hovering high above target on close, wrong target, bad orientation, or table_z plunge / obstacle hit).",
    ]
    if image_labels:
        lines.append(f"IMAGES: {len(image_labels)} sequential full-resolution view/stage images shown above with matching labels.")
    else:
        lines.append("IMAGES: Locked pure-RGB zoom crops [Clean(t0) | S1..SM] plus optional wrist Clean(t0) close-up.")
    lines.append(_overlay_legend(effector_mode))
    if zone_descriptions and not image_labels:
        lines.append("ZONES: " + " | ".join(zone_descriptions))
    lines.append("STAGES:")
    for st in stage_manifest:
        ac = " [POST_CONTACT]" if st.get("after_contact") else ""
        lines.append(f"  - {st['id']} [L{st['line']}] {st['intent']}{ac}: {st.get('summary', '')}")
    if custom_rubric:
        lines.append(custom_rubric)
    context_text = "\n".join(lines)

    commit_criteria: dict[str, str] = {
        "COMMIT_0": (
            "Stop before S1: S1 itself misses >3cm into empty air, hovers high above target on close, "
            "aims at wrong object, or plunges below table_z / into obstacle."
        )
    }
    for k in range(1, m):
        done = f"S1..S{k}" if k > 1 else "S1"
        nxt = stage_manifest[k]
        commit_criteria[f"COMMIT_{k}"] = (
            f"Commit {done}, stop before {nxt['id']} [L{nxt['line']}] ({nxt['intent']}): "
            f"{done} are safe, whereas {nxt['id']} misses >3cm into empty air, hovers high above target on close, "
            "aims at wrong object, or plunges below table_z / into obstacle."
        )
    commit_criteria[f"COMMIT_{m}"] = (
        f"Commit ALL {m} stages (S1..S{m}): coherent on-target trajectory (including normal close, lift, "
        "or post-grasp carry on static t0 background) with no >3cm miss, high-hover close, or table/obstacle plunge."
    )

    questions: dict[str, Any] = {
        "commit_prefix": {
            "type": "choice",
            "instructions": (
                "Choose the longest safe prefix S1..Sk. Prefer COMMIT_M when every stage follows a coherent, "
                "plausible trajectory toward/with the task target (do NOT stop just because a stage is a normal grasp close, "
                "wide-rim hand grasp, lift, or post-grasp carry on a static t0 background). DO stop strictly before any stage "
                "that visibly misses >3cm into empty air, hovers far above target during GRASP_CLOSE (long green pin / high h_table), "
                "veers to the wrong object/spot, or plunges below table_z (h_table < 0cm) / into a solid obstacle."
            ),
            "criteria": commit_criteria,
        },
        "stop_reason": {
            "type": "choice",
            "instructions": "Select the primary verdict matching your prefix decision.",
            "criteria": {k: _DEFAULT_STOP_CRITERIA[k] for k in STOP_REASONS},
        },
    }
    for idx, st in enumerate(stage_manifest, start=1):
        questions[f"stage_{idx}_safe"] = {
            "type": "noul",
            "instructions": (
                f"Inspecting the full-resolution image(s) for {st['id']} [L{st['line']}] ({st['intent']}), "
                "its tabletop green vertical pin, h_table, and wrist view(s), is "
                f"{st['id']} visually free of gross error (no >3cm empty-air miss, no high-hover close, "
                "no wrong-target jump, no table plunge h_table<0 or obstacle hit)? "
                "Answer Yes for normal on-target approaches, closes, lifts, and post-grasp carries."
            ),
        }
    if has_t0_arm_check:
        questions["calibration_ok"] = {
            "type": "noul",
            "instructions": (
                "Does the faint white dashed t0 outline roughly align with the visible gripper/hand in head Clean(t0) "
                "(within ~5cm), or is it out of view? Answer Yes unless severely shifted."
            ),
        }
    return context_text, questions


class GeminiDecisionClient(DecisionModelClient):
    """REST client for Google AI Studio `gemini-decision-2` (env `GEMINI_API_KEY` only)."""

    def __init__(
        self,
        *,
        api_key_env: str = "GEMINI_API_KEY",
        model: str = DEFAULT_GEMINI_DECISION_MODEL,
        endpoint: str = DEFAULT_GEMINI_DECISIONS_URL,
        timeout_s: float = 6.5,
        custom_rubric: str = "",
    ) -> None:
        self.api_key_env = str(api_key_env)
        self.model = str(model)
        self.endpoint = str(endpoint)
        self.timeout_s = float(timeout_s)
        self.custom_rubric = str(custom_rubric)
        self._client: httpx.Client | None = None

    def _get_client(self) -> httpx.Client:
        if self._client is None or self._client.is_closed:
            client_kw: dict[str, Any] = {
                "timeout": self.timeout_s,
                "limits": httpx.Limits(max_keepalive_connections=4, max_connections=8),
            }
            if not any(
                os.environ.get(k, "").strip()
                for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy")
            ):
                llm_proxy = os.environ.get("LLM_PROXY", "").strip()
                if llm_proxy:
                    client_kw["proxy"] = llm_proxy
            self._client = httpx.Client(**client_kw)
        return self._client

    def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            self._client.close()
            self._client = None

    def evaluate(
        self,
        *,
        filmstrip_jpegs: list[bytes],
        task_text: str,
        stage_manifest: list[dict[str, Any]],
        zone_descriptions: list[str],
        has_t0_arm_check: bool = False,
        effector_mode: str = "",
        image_labels: list[str] | None = None,
    ) -> DecisionResult:
        m = len(stage_manifest)
        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key:
            return DecisionResult(
                commit_probs={m: 1.0},
                fallback=f"missing_env:{self.api_key_env}",
            )

        context_text, questions = build_decision_prompt_and_questions(
            task_text=task_text,
            stage_manifest=stage_manifest,
            zone_descriptions=zone_descriptions,
            has_t0_arm_check=has_t0_arm_check,
            custom_rubric=self.custom_rubric,
            effector_mode=effector_mode,
            image_labels=image_labels,
        )
        input_parts: list[dict[str, Any]] = []
        if image_labels and len(image_labels) == len(filmstrip_jpegs):
            input_parts.append(
                {
                    "type": "text",
                    "text": (
                        f"TASK: {task_text}\n"
                        "Evaluate the sequential full-resolution robot stage projections below "
                        "(each image is preceded by its exact view/stage label):"
                    ),
                }
            )
            for lbl, jpeg_bytes in zip(image_labels, filmstrip_jpegs):
                input_parts.append({"type": "text", "text": str(lbl)})
                b64 = base64.b64encode(jpeg_bytes).decode("ascii")
                input_parts.append({"type": "image", "data": b64, "mime_type": "image/jpeg"})
        else:
            for jpeg_bytes in filmstrip_jpegs:
                b64 = base64.b64encode(jpeg_bytes).decode("ascii")
                input_parts.append({"type": "image", "data": b64, "mime_type": "image/jpeg"})
        input_parts.append({"type": "text", "text": context_text})

        payload = {
            "model": self.model,
            "input": input_parts,
            "questions": questions,
        }
        headers = {
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        }
        t0 = time.monotonic()
        try:
            resp = self._get_client().post(self.endpoint, headers=headers, json=payload)
            dt_ms = (time.monotonic() - t0) * 1000.0
        except httpx.TimeoutException:
            return DecisionResult(
                commit_probs={m: 1.0},
                latency_ms=(time.monotonic() - t0) * 1000.0,
                fallback="timeout",
            )
        except Exception as exc:
            return DecisionResult(
                commit_probs={m: 1.0},
                latency_ms=(time.monotonic() - t0) * 1000.0,
                fallback=f"transport_error:{type(exc).__name__}",
            )

        if resp.status_code >= 400:
            return DecisionResult(
                commit_probs={m: 1.0},
                latency_ms=dt_ms,
                fallback=f"http_{resp.status_code}",
                raw={"status_code": resp.status_code, "body": resp.text[:400]},
            )

        data = resp.json()
        answers = data.get("answers") or {}
        usage = data.get("usage") or {}
        cp_ans = answers.get("commit_prefix") or {}
        cp_raw = cp_ans.get("probabilities") or {}
        commit_probs: dict[int, float] = {}
        for k in range(m + 1):
            commit_probs[k] = float(cp_raw.get(f"COMMIT_{k}", 0.0))

        stage_safe_probs: dict[int, float] = {}
        for k in range(1, m + 1):
            sa = answers.get(f"stage_{k}_safe") or {}
            if "noul" in sa:
                stage_safe_probs[k] = float(sa["noul"])

        calib_prob = 1.0
        if "calibration_ok" in answers and "noul" in answers["calibration_ok"]:
            calib_prob = float(answers["calibration_ok"]["noul"])

        sr_ans = answers.get("stop_reason") or {}
        sr_choice = str(sr_ans.get("choice") or "ALL_SAFE")
        sr_probs = {str(k): float(v) for k, v in (sr_ans.get("probabilities") or {}).items()}

        return DecisionResult(
            commit_probs=commit_probs,
            stage_safe_probs=stage_safe_probs,
            calibration_ok_prob=calib_prob,
            stop_reason=sr_choice,
            stop_reason_probs=sr_probs,
            latency_ms=dt_ms,
            input_tokens=int(usage.get("total_input_tokens") or usage.get("total_tokens") or 0),
            raw=data,
        )


class MockDecisionClient(DecisionModelClient):
    """Deterministic test client returning configured probabilities (0 network calls)."""

    def __init__(
        self,
        *,
        commit_probs: dict[int, float] | None = None,
        stage_safe_probs: dict[int, float] | None = None,
        calibration_ok_prob: float = 0.99,
        stop_reason: str = "ALL_SAFE",
        fallback: str = "",
        fn: Any = None,
    ) -> None:
        self.commit_probs = commit_probs
        self.stage_safe_probs = stage_safe_probs
        self.calibration_ok_prob = calibration_ok_prob
        self.stop_reason = stop_reason
        self.fallback = fallback
        self.fn = fn
        self.calls: list[dict[str, Any]] = []

    def evaluate(
        self,
        *,
        filmstrip_jpegs: list[bytes],
        task_text: str,
        stage_manifest: list[dict[str, Any]],
        zone_descriptions: list[str],
        has_t0_arm_check: bool = False,
        effector_mode: str = "",
        image_labels: list[str] | None = None,
    ) -> DecisionResult:
        self.calls.append(
            {
                "num_images": len(filmstrip_jpegs),
                "image_bytes": [len(x) for x in filmstrip_jpegs],
                "task_text": task_text,
                "stage_manifest": stage_manifest,
                "zone_descriptions": zone_descriptions,
                "has_t0_arm_check": has_t0_arm_check,
                "effector_mode": effector_mode,
                "image_labels": image_labels,
            }
        )
        if callable(self.fn):
            return self.fn(
                filmstrip_jpegs=filmstrip_jpegs,
                task_text=task_text,
                stage_manifest=stage_manifest,
                zone_descriptions=zone_descriptions,
                has_t0_arm_check=has_t0_arm_check,
            )
        m = len(stage_manifest)
        probs = dict(self.commit_probs) if self.commit_probs is not None else {m: 1.0}
        safe = dict(self.stage_safe_probs) if self.stage_safe_probs is not None else {k: 0.98 for k in range(1, m + 1)}
        return DecisionResult(
            commit_probs=probs,
            stage_safe_probs=safe,
            calibration_ok_prob=self.calibration_ok_prob,
            stop_reason=self.stop_reason,
            latency_ms=1.0,
            input_tokens=100,
            fallback=self.fallback,
        )
