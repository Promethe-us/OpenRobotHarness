"""Embodied VLM agent subclass adding live image feedback, sliding visual memory, and finish hooks."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import os
import re
import shlex
import threading
from typing import Any

import cv2
import numpy as np

from .agent import Agent, ModelError, image_part, now, truncate_middle
from ..recovery import TemporaryInferenceUnavailable, from_model_error
from .episode_server import EpisodeKernelServer

_INLINE_PY_RE = re.compile(
    r"^\s*py\s+<<\s*(?P<q>['\"]?)(?P<delim>[A-Za-z_][A-Za-z0-9_]*)(?P=q)\s*\r?\n"
    r"(?:(?P<body>[\s\S]*?)\r?\n)?\s*(?P=delim)\s*$"
)


def _extract_inline_py(cmd: str) -> str | None:
    """Return raw Python body when `cmd` is a single clean `py <<'EOF' ... EOF` invocation."""
    m = _INLINE_PY_RE.match(str(cmd or ""))
    if not m:
        return None
    return m.group("body") or ""


_SHELL_META_RE = re.compile(r"[\r\n;|&`<>]|\$\(")


def _extract_fh_view_args(cmd: str) -> list[str] | None:
    """Return image args when `cmd` is a single clean `fh_view <img1> [...]` call without shell operators."""
    raw = str(cmd or "").strip()
    if not raw or _SHELL_META_RE.search(raw):
        return None
    try:
        tokens = shlex.split(raw, posix=True)
    except ValueError:
        return None
    if len(tokens) >= 2 and tokens[0] == "fh_view":
        return tokens[1:]
    return None


class _EpisodeFinishedSignal(Exception):
    """Raised cleanly before calling the model again once `finish()` has ended the episode."""


class RotatingKeyPool:
    """Thread-safe pool of API keys loaded from LLM_API_KEYS / LLM_API_KEY with rotation on retries."""

    def __init__(self, keys: list[str]) -> None:
        uniq: list[str] = []
        seen: set[str] = set()
        for raw in keys:
            k = str(raw or "").strip()
            if k and k not in seen:
                seen.add(k)
                uniq.append(k)
        self._keys = uniq
        self._idx = 0
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, env_name: str | None = None) -> "RotatingKeyPool":
        parts: list[str] = []
        for name in ("LLM_API_KEYS", str(env_name or "").strip(), "LLM_API_KEY"):
            if not name:
                continue
            val = os.environ.get(name, "")
            if val:
                parts.extend(re.split(r"[\s,;]+", val))
        return cls(parts)

    @property
    def size(self) -> int:
        return len(self._keys)

    def current(self) -> str | None:
        with self._lock:
            if not self._keys:
                return None
            return self._keys[self._idx % len(self._keys)]

    def rotate(self) -> str | None:
        with self._lock:
            if not self._keys:
                return None
            self._idx = (self._idx + 1) % len(self._keys)
            return self._keys[self._idx]


def _encode_jpeg_bytes(rgb: np.ndarray, quality: int = 90) -> bytes:
    arr = np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("Failed to encode RGB image to JPEG")
    return buf.tobytes()


def _hold_tag(is_dex_hand: bool, grip: float, holding: bool) -> str:
    if is_dex_hand:
        return "HAND_OPEN" if grip >= 0.70 else "HAND_CLOSED"
    if grip >= 0.70:
        return "OPEN"
    if grip <= 0.03:
        return "CLOSED_EMPTY"
    return "HOLDING" if holding else "PRE_SHAPED"


def _is_blank_rgb(arr: Any) -> bool:
    if arr is None:
        return False
    rgb = np.asarray(arr)
    if rgb.size == 0:
        return True
    ch = rgb[:, :, :3] if rgb.ndim == 3 else rgb
    return bool(float(np.mean(ch)) < 1.5 and float(np.max(ch)) < 8.0)


class EmbodiedAgent(Agent):
    """Subclass of FreeHand `Agent` wired to Season II `EpisodeKernelServer`."""

    def __init__(
        self,
        root: Path,
        server: EpisodeKernelServer,
        *,
        images_max: int = 20,
        images_low: int = 10,
        images_bytes_max: int = 4_500_000,
        jpeg_quality: int = 82,
        max_finish_redirects: int = 2,
    ):
        super().__init__(root=root)
        self.server = server
        self.images_max = int(images_max)
        self.images_low = int(images_low)
        self.images_bytes_max = int(images_bytes_max)
        self.jpeg_quality = int(jpeg_quality)
        self.max_finish_redirects = int(max_finish_redirects)
        self._pinned_urls: set[str] = set()
        self._key_pool = RotatingKeyPool.from_env(str(self.cfg.get("api_key_env") or ""))
        self._last_obs_dispatches: int = 0
        self._turns_since_dispatch: int = 0
        self._passive_deadline_refreshes_since_motion: int = 0
        self._decision_times: deque[float] = deque(maxlen=13)
        self._episode_t0: float = now()
        self._preferred_effort: str | None = None
        self._last_alert_dispatch: int = -1
        self._last_blank_alert_key: tuple[int, tuple[str, ...]] | None = None

    def credentials(self, force_refresh: bool = False) -> tuple[str | None, str]:
        mode = str(self.cfg.get("auth") or "auto")
        if mode in ("auto", "api_key") and self._key_pool.size > 0:
            key = self._key_pool.rotate() if force_refresh else self._key_pool.current()
            if key:
                return key, "api_key"
        return super().credentials(force_refresh=force_refresh)

    def on_transient_retry(self, attempt: int, reason: str) -> None:
        _ = attempt, reason
        if self._key_pool.size > 1:
            self._key_pool.rotate()

    def _backoff(
        self,
        wait: float,
        reason: str,
        attempt: int,
        status: int | None = None,
        detail: str = "",
        *,
        layer: str = "stream",
        max_retries: int | None = None,
    ) -> bool:
        deadline = getattr(getattr(self.server, "bridge", None), "reply_deadline", None)
        if deadline is not None:
            from time import monotonic
            if deadline - monotonic() < max(0.0, wait) + 8.0:
                return False
        self.on_transient_retry(attempt, reason)
        return super()._backoff(wait, reason, attempt, status, detail, layer=layer, max_retries=max_retries)

    def _check_sensor_health(self, snap: Any) -> list[str]:
        """Flag completely black RGB frames or calibrated cameras with zero valid depth samples."""
        alerts: list[str] = []
        imgs = getattr(snap, "images", None) or {}
        for cam_n, arr in imgs.items():
            if _is_blank_rgb(arr):
                dm_b = snap.depth(cam_n) if hasattr(snap, "depth") else None
                valid_b = 0
                if dm_b is not None:
                    d_b = np.asarray(dm_b, dtype=np.float64)
                    valid_b = int(np.count_nonzero(np.isfinite(d_b) & (d_b >= 0.02) & (d_b <= 4.0)))
                alerts.append(f"BLANK_RGB_DEPTH_VIEW({cam_n})" if valid_b > 32 else f"BLANK_RGB({cam_n})")
        robot = getattr(self.server, "robot", None)
        if robot is not None and hasattr(robot, "cameras_for") and hasattr(snap, "depth"):
            try:
                cams = robot.cameras_for(snap)
            except Exception:
                cams = {}
            for cam_n in cams:
                dm = snap.depth(cam_n)
                if dm is None:
                    continue
                d_arr = np.asarray(dm, dtype=np.float64)
                valid_cnt = int(np.count_nonzero(np.isfinite(d_arr) & (d_arr >= 0.05) & (d_arr <= 5.0)))
                if valid_cnt == 0:
                    alerts.append(f"ZERO_DEPTH({cam_n})")
        return alerts

    def _enforce_image_bytes_ceiling(self) -> int:
        """Hard transport safety valve: trim oldest unpinned images ONLY if raw image bytes exceed images_bytes_max."""
        locs: list[tuple[int, int, str, int]] = []
        for ii, item in enumerate(self.items):
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for pi, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") == "input_image":
                    url = str(part.get("image_url") or "")
                    locs.append((ii, pi, url, len(url)))
        total_bytes = sum(x[3] for x in locs)
        if total_bytes <= self.images_bytes_max:
            return 0
        unpinned = [x for x in locs if x[2] not in self._pinned_urls]
        dropped = 0
        for ii, pi, _, b_len in unpinned:
            if total_bytes <= self.images_bytes_max:
                break
            self.items[ii]["content"][pi] = {"type": "input_text", "text": "[earlier view omitted: image payload ceiling]"}
            total_bytes -= b_len
            dropped += 1
        if dropped:
            self.journal("image_bytes_ceiling", dropped=dropped, remaining_bytes=total_bytes)
        return dropped

    def _motion_phase(self) -> str:
        """Use only proprioception and the measured workspace, never hidden stage state."""
        ctx = getattr(self.server, "ctx", None)
        report = getattr(getattr(ctx, "act", None), "last_report", None)
        if report is None:
            return "PLAN"
        if (not report.ok or not getattr(report, "settled", True) or report.extra.get("contact_stall_mm") or report.extra.get("articulation_lockup")
                or report.held_transition in ("hold_lost", "close_lag_or_miss")):
            return "RECOVER"
        if report.grasped or report.held_transition != "none":
            return "CONTACT"
        field = ctx.workspace_field
        for arm in self.server.latest_snapshot().arms.values():
            x, y, z = arm.tip[:3, 3]
            if z < field.height_at(x, y) + field.portal_margin_m or arm.grip < 0.70:
                return "CONTACT"
        return "TRANSIT"

    def _budget_line(self) -> str:
        elapsed = max(0.0, now() - self._episode_t0)
        budget = float(self.cfg.get("budget_s") or 3600)
        s = self.server.latest_snapshot()
        ticks = getattr(self.server, "motion_ticks", 0)
        pace = f", execution={self.server.motion_seconds / ticks:.2f}s/tick" if ticks else ""
        recent = list(getattr(self.server, 'motion_log', ()))[-12:]
        waits = sum(label.split(' ', 1)[0] == 'wait' for _, label in recent)
        if waits >= 6 and waits * 3 >= len(recent) * 2:
            pace += (f", waits={waits}/{len(recent)} recent actions. If the view repeats, "
                     "change viewpoint or use a longer measured interval; refresh moving targets before acting")
        else:
            log_all = list(getattr(self.server, 'motion_log', ()))
            recent8 = recent[-8:]
            waste_n = sum(
                (label.split(' ', 1)[0] == 'wait' or label.split(' ', 1)[0].startswith(('grip_', 'hand_')))
                for _, label in recent8
            )
            total_waits = sum(label.split(' ', 1)[0] == 'wait' for _, label in log_all)
            disp_cnt = int(getattr(s, 'dispatch_count', 0))
            if waste_n >= 2 or (disp_cnt >= 8 and total_waits >= 2):
                if waste_n >= 2 and disp_cnt >= 8 and total_waits >= 2:
                    detail = f"{waste_n}/{len(recent8)} standalone grip/hand/wait, total_waits={total_waits}"
                elif waste_n >= 2:
                    detail = f"{waste_n}/{len(recent8)} standalone grip/hand/wait"
                else:
                    detail = f"total_waits={total_waits} standalone wait"
                pace += (f", dispatch_waste={detail}"
                         "—merge grip/hand & hold_ticks into move_chain/move_both_chain")
        recent_times = list(getattr(self.server, 'motion_times', ()))[-6:]
        short_n = sum(1 for is_w, h_t, _ in recent_times if (not is_w) and int(h_t) <= 15)
        if int(getattr(s, 'dispatch_count', 0)) >= 10 and len(recent_times) >= 5 and short_n >= 5:
            pace += (f", micro_steps={short_n}/{len(recent_times)} recent actions <=15t"
                     "—stop grinding tiny steps; remeasure with 0-dispatch multi-view/zoom, "
                     "use cad.compliant_insert for tight insertion, or batch checked multi-waypoint chains")
        if len(self._decision_times) >= 5:
            period = (self._decision_times[-1] - self._decision_times[0]) / (len(self._decision_times) - 1)
            if period > 0:
                # Start-to-start includes tool execution and simulation. A trend,
                # not a fixed action cap, and independent of hidden task progress.
                remaining = max(0, int((budget - elapsed) / period))
                if self.cfg.get('max_turns'):
                    turns_left = int(self.cfg['max_turns']) - int(self.meta.get('turn', 0))
                    remaining = min(remaining, max(0, turns_left))
                pace += f", recent={period:.1f}s/turn, ~{remaining} turns at this pace"
        return (f"[budget] {elapsed:.0f}/{budget:.0f}s, dispatches={s.dispatch_count}, "
                f"ticks={getattr(s, 'step', 0)}{pace}, phase={self._motion_phase()}")

    def _check_dispatch_cadence(self) -> str:
        """Track consecutive tool calls without motion dispatch and nudge if spinning."""
        try:
            disp_now = int(getattr(self.server.latest_snapshot(), "dispatch_count", 0))
        except Exception:
            return ""
        if disp_now > self._last_obs_dispatches:
            self._last_obs_dispatches = disp_now
            self._turns_since_dispatch = 0
            self._passive_deadline_refreshes_since_motion = 0
            return ""
        self._turns_since_dispatch += 1
        on_relay = getattr(getattr(self.server, "bridge", None), "reply_deadline", None) is not None
        thresh = 2 if on_relay else 3
        if self._turns_since_dispatch >= thresh:
            return (
                f"\n[harness cadence] 0 new action dispatches over the last {self._turns_since_dispatch} tool calls; "
                "reuse measured geometry. If uncertain, change viewpoint or approach instead of repeating the same query."
            )
        return ""

    def _grasp_tag(self, arm: str, is_dex: bool, grip: float) -> str:
        engine = getattr(getattr(self.server, "ctx", None), "act", None)
        holding = getattr(engine, "_expected_holding", {}).get(arm, False)
        contact = getattr(engine, '_pad_contact', {}).get(arm)
        if is_dex and contact:
            return ('UNBALANCED ' if contact['shifted'] else 'OPPOSED ') + contact['pair']
        if not is_dex and holding and getattr(engine, "jaw_load_uncertain", lambda _: False)(arm):
            return "LOAD_UNCONFIRMED"
        return _hold_tag(is_dex, grip, holding)

    def proprioceptive_finish_check(self) -> str:
        """Summarize live dispatch count and end-effector state when the model pauses without `finish()`."""
        try:
            snap = self.server.latest_snapshot()
        except Exception:
            return "proprioception=unavailable"
        robot = getattr(self.server, "robot", None)
        is_dex = bool(getattr(getattr(robot, "cfg_spec", None), "is_dex_hand", False))
        l_arm = snap.arms["left"]
        r_arm = snap.arms["right"]
        l_tag = self._grasp_tag('left', is_dex, float(l_arm.grip))
        r_tag = self._grasp_tag('right', is_dex, float(r_arm.grip))
        disp = int(getattr(snap, "dispatch_count", 0))
        steps = int(getattr(snap, "step", 0))
        warn = " | WARNING: 0 action dispatches sent so far" if disp == 0 else ""
        return f"dispatches={disp}, sim_steps={steps}, left={l_tag}(g={float(l_arm.grip):.2f}), right={r_tag}(g={float(r_arm.grip):.2f}){warn}"

    def status_line(self) -> str:
        base = super().status_line()
        n_imgs = 0
        img_bytes = 0
        for item in self.items:
            content = item.get("content")
            if isinstance(content, list):
                for p in content:
                    if isinstance(p, dict) and p.get("type") == "input_image":
                        n_imgs += 1
                        img_bytes += len(str(p.get("image_url") or ""))
        disp = 0
        steps = 0
        try:
            snap = self.server.latest_snapshot()
            disp = int(getattr(snap, "dispatch_count", 0))
            steps = int(getattr(snap, "step", 0))
        except Exception:
            disp = 0
            steps = 0
        return f"{base} | disp {disp} steps {steps} | imgs {n_imgs} ({img_bytes / 1_000_000:.1f}MB)"

    def _queue_pending_views(self) -> None:
        views = self.server.pop_pending_views()
        if not views:
            return
        img_parts: list[dict[str, Any]] = []
        captions: list[str] = []
        for arr, tag, cap in views[-6:]:
            raw = _encode_jpeg_bytes(arr, quality=self.jpeg_quality)
            part = image_part(raw)
            if part is not None:
                img_parts.append(part)
                captions.append(cap or tag)
        if not img_parts:
            return
        snap = self.server.latest_snapshot()
        l_arm = snap.arms["left"]
        r_arm = snap.arms["right"]
        is_dex = bool(self.server.robot.cfg_spec.is_dex_hand)

        disp_now = int(getattr(snap, "dispatch_count", 0))
        is_fresh_dispatch = disp_now > int(self._last_alert_dispatch)
        act_eng = getattr(getattr(self.server, "ctx", None), "act", None)
        last_rep = getattr(act_eng, "last_report", None)
        hold_alert = ""
        if (
            is_fresh_dispatch
            and last_rep is not None
            and (
                getattr(last_rep, "held_transition", "") == "hold_lost"
                or "SLIP_EMPTY" in str(getattr(last_rep, "advisory", ""))
            )
        ):
            hold_alert = " | ALERT: HOLD_LOST (jaws closed empty — re-open & re-grasp)"

        raw_health_alerts = self._check_sensor_health(snap)
        blank_depth_cams = tuple(
            sorted(a for a in raw_health_alerts if a.startswith("BLANK_RGB_DEPTH_VIEW("))
        )
        cur_blank_key = (disp_now, blank_depth_cams)
        health_alerts: list[str] = []
        for ha in raw_health_alerts:
            if ha.startswith("BLANK_RGB_DEPTH_VIEW("):
                if cur_blank_key != self._last_blank_alert_key:
                    health_alerts.append(ha)
            else:
                health_alerts.append(ha)
        self._last_blank_alert_key = cur_blank_key if blank_depth_cams else None
        health_str = f" | SENSOR_ALERT: {','.join(health_alerts)}" if health_alerts else ""

        extra_map = (getattr(last_rep, "extra", None) or {}) if (is_fresh_dispatch and last_rep is not None) else {}
        stall_str = ""
        stall_map = extra_map.get("contact_stall_mm")
        if isinstance(stall_map, dict) and stall_map:
            st_items = ", ".join(f"{ak}={mv}mm" for ak, mv in sorted(stall_map.items()))
            stall_str = f" | CONTACT_STALL({st_items}, latch synced to actual pose)"
        lockup_str = (
            " | ALERT: ARTICULATION_LOCKUP (all joints frozen — stop pushing, retract clear, inspect wrist/head views)"
            if extra_map.get("articulation_lockup")
            else ""
        )
        unclosed_str = (
            " | ALERT: GRIP_UNCLOSED (jaws did not close onto target — inspect & re-grasp)"
            if (
                is_fresh_dispatch
                and last_rep is not None
                and (not hold_alert)
                and (
                    "GRIP_UNCLOSED" in str(getattr(last_rep, "advisory", ""))
                    or getattr(last_rep, "held_transition", "") == "close_lag_or_miss"
                )
            )
            else ""
        )
        if "POSE_MISS" in str(getattr(last_rep, "advisory", "")):
            for arm, err in extra_map.get("pose_errors", {}).items():
                hold_alert += (f" | POSE_MISS {arm}: measured minus target {err['delta_mm']}mm, "
                               f"angle error {err['angle_deg']}deg. Check contact before continuing.")
        if extra_map.get('approach_limit'):
            limit = extra_map['approach_limit']
            hold_alert += (f" | APPROACH_LIMIT near {limit['link']}: commanded {limit['commanded_delta']}. "
                           "Remeasure before moving; tuck arms clear or adjust heading.")
        if extra_map.get('work_plane_change'):
            delta = extra_map['work_plane_change']['delta_z_mm']
            hold_alert += (f" | WORK_PLANE_SHIFT: apparent height change near left/right hands {delta}mm. "
                           "Relocate from fresh depth before contact; do not add this delta blindly.")
        for arm, pad in extra_map.get('pad_feedback', {}).items():
            if pad.get('shifted'):
                hold_alert += (f" | PAD_SHIFT: {arm} {pad['pair']} outward {pad['outward_mm']}mm, "
                               f"transverse {pad['transverse_mm']}mm. Check support and recenter before turning farther.")
        if extra_map.get("jaw_delta_mm"):
            hold_alert += (f" | GRASP_SHIFT {extra_map['jaw_delta_mm']} mm: prior grasp geometry may be stale. "
                           "Pause and remeasure the held object before continuing or unloading.")
        if extra_map.get('confirm_bilateral_lift'):
            hold_alert += (" | Check bilateral lift: use cad.check_follow on the visible load center before/after "
                           "this lift. Only use maintain_squeeze with verified support.")
        if extra_map.get("bilateral_squeeze_ready"):
            hold_alert += (
                f" | BILATERAL_SQUEEZE_READY ({extra_map.get('squeeze_available_mm')}mm): "
                "symmetric inward palm compression held; translate over table interior with "
                "move_both_chain(..., maintain_squeeze=True) (keep x inside support, lift >= 10-14 cm, lower to 2-3 cm before opening; "
                "use q_waist only if target exceeds arm lateral reach)."
            )
        elif extra_map.get("squeeze_available_mm"):
            hold_alert += (
                " | PALM_SUPPORT: verify lift. Preserve bilateral pressure during tabletop translation via "
                "move_both_chain(..., maintain_squeeze=True) (use q_waist only if target exceeds arm lateral reach)."
            )
        if extra_map.get("tool_face_shift"):
            hold_alert += f" | TOOL_FACE_SHIFT {extra_map['tool_face_shift']}: inspect before pressing again"
        if hold_alert or stall_str or lockup_str or unclosed_str:
            self._last_alert_dispatch = disp_now

        tz = self.server.robot.measured_table_z
        tz_text = f"{tz:.3f}m" if tz is not None else "unknown"
        summary_line = (
            f"[live_obs dispatch={snap.dispatch_count} sim_steps={int(getattr(snap, 'step', 0))} table_z={tz_text} | "
            f"left_grasp={[round(float(x),4) for x in l_arm.grasp[:3,3]]} g={l_arm.grip:.2f}({self._grasp_tag('left', is_dex, l_arm.grip)}) | "
            f"right_grasp={[round(float(x),4) for x in r_arm.grasp[:3,3]]} g={r_arm.grip:.2f}({self._grasp_tag('right', is_dex, r_arm.grip)}) | "
            f"views={', '.join(captions)}{hold_alert}{unclosed_str}{lockup_str}{health_str}{stall_str}]"
        )
        self.queue_message(summary_line, img_parts)
        record = getattr(getattr(self.server, "bridge", None), "record_observed_snapshot", None)
        if callable(record):
            record(snap)

    def _sync_reasoning_effort(self) -> str:
        """Honor explicit VLM `cad.set_effort(...)` choice; lock to xhigh only when `require_xhigh_effort=True`."""
        ctx = getattr(self.server, "ctx", None)
        if self.cfg.get("require_xhigh_effort"):
            self._preferred_effort = self.cfg["reasoning_effort"] = "xhigh"
            if ctx is not None:
                if getattr(ctx, "_effort_override", None) is not None:
                    ctx._effort_override = None
                if isinstance(getattr(ctx, "cfg", None), dict):
                    ctx.cfg["reasoning_effort"] = "xhigh"
            return "xhigh"
        levels = ("low", "medium", "high", "xhigh")
        prev = str(self.cfg.get("reasoning_effort") or "xhigh").lower()
        override = getattr(ctx, "_effort_override", None)
        if override in levels:
            self._preferred_effort = override
            ctx._effort_override = None
        if self._preferred_effort not in levels:
            self._preferred_effort = prev if prev in levels else "xhigh"
        curr = self._preferred_effort
        if curr != prev:
            turn = int(self.meta.get("turn", 0))
            elapsed_s = max(0.0, now() - self._episode_t0)
            self.log(f"[effort] reasoning_effort {prev} -> {curr} (model, turn={turn}, elapsed={elapsed_s:.0f}s)")
            self.journal("reasoning_effort", source="model", prev=prev, effort=curr, turn=turn, elapsed_s=round(elapsed_s, 1))
        self.cfg["reasoning_effort"] = curr
        if ctx is not None and isinstance(getattr(ctx, "cfg", None), dict):
            ctx.cfg["reasoning_effort"] = curr
        return curr

    def call_model(self) -> dict[str, Any]:
        self._decision_times.append(now())
        if not hasattr(self, "_base_max_output_tokens"):
            raw_base = self.cfg.get("max_output_tokens")
            self._base_max_output_tokens = (
                max(16384, int(raw_base)) if raw_base is not None else 32000
            )
        relay_token_cap = int(self.cfg.get("relay_max_output_tokens") or 4200)
        bumped_tokens = False
        while True:
            if self.server.episode_over:
                raise _EpisodeFinishedSignal()
            bridge = getattr(self.server, "bridge", None)
            reply_deadline = getattr(bridge, "reply_deadline", None)
            preserve = bool(getattr(bridge, "preserve_session_on_deadline", False))
            remaining_s: float | None = None
            if reply_deadline is not None:
                from time import monotonic
                remaining_s = reply_deadline - monotonic()
            if preserve:
                self.cfg["stream_idle_timeout_ms"] = max(90_000, int(self.cfg.get("stream_idle_timeout_ms") or 90_000))
                if bool(getattr(bridge, "has_unobserved_timeout_hold", lambda: False)()):
                    await_fn = getattr(bridge, "await_post_hold_snapshot", None)
                    try:
                        snap_cur = (
                            await_fn(timeout_s=float(self.cfg.get("post_hold_wait_s", 2.0)))
                            if callable(await_fn)
                            else self.server.latest_snapshot()
                        )
                    except Exception:
                        snap_cur = None
                    min_seq = int(getattr(bridge, "_min_action_seq", 0))
                    if snap_cur is not None and int(getattr(snap_cur, "seq", -1)) >= min_seq:
                        if getattr(self.server, "_panel_dispatch", -1) != int(getattr(snap_cur, "dispatch_count", -2)):
                            self.server.queue_current_views(tag="post_hold_obs")
                        self._queue_pending_views()
                        for text_q, images_q in self.take_pending():
                            self.items.append(self.provider.user([{"type": "input_text", "text": text_q}, *images_q]))
                            self.journal("user", text=text_q, queued=True, images=len(images_q))
                            self.observe("delivered", text=text_q, images=images_q)
                        record = getattr(bridge, "record_observed_snapshot", None)
                        if callable(record):
                            record(snap_cur)
            elif reply_deadline is not None:
                assert remaining_s is not None
                if remaining_s < 1:
                    raise TemporaryInferenceUnavailable("relay_reply_deadline")
                # A single socket operation can use the remaining reply window. The
                # bridge independently enforces the wall-clock deadline for all calls.
                self.cfg["stream_idle_timeout_ms"] = max(1000, int(1000 * max(1.0, remaining_s - 2.0)))
            reply_deadline = getattr(bridge, "reply_deadline", None)
            if reply_deadline is not None:
                from time import monotonic
                remaining_s = reply_deadline - monotonic()
            else:
                remaining_s = None
            relay_notice = ""
            if reply_deadline is not None:
                assert remaining_s is not None
                self.cfg["max_output_tokens"] = relay_token_cap
                rem_val = max(0.0, float(remaining_s))
                if rem_val > 25.0 and self._turns_since_dispatch < 1:
                    relay_notice = (
                        f" Relay window: {rem_val:.1f}s left. Plan and batch a complete checked phase cleanly "
                        "in one cell (avoid splitting rigid travel/grasp/place into tiny moves)."
                    )
                elif rem_val > 25.0:
                    relay_notice = (
                        f" Relay window: {rem_val:.1f}s left ({self._turns_since_dispatch} passive tool call(s) "
                        "without dispatch—do NOT spend another turn inspecting/printing; dispatch your checked motion chunk in THIS cell now)."
                    )
                else:
                    cadence_note = (
                        f" ({self._turns_since_dispatch} passive tool call(s) without dispatch—do NOT spend another turn inspecting/printing; dispatch your checked motion chunk in THIS cell now)"
                        if self._turns_since_dispatch >= 1
                        else ""
                    )
                    relay_notice = (
                        f" Relay window: {rem_val:.1f}s left. Low relay time{cadence_note}—use one concise cell now to "
                        "execute the next safe task-directed motion or useful sensing move."
                    )
            else:
                self.cfg["max_output_tokens"] = max(16384, int(self._base_max_output_tokens))
            self._sync_reasoning_effort()
            budget_item = self.provider.user([{"type": "input_text", "text": self._budget_line() + relay_notice}])
            self.items.append(budget_item)
            self._enforce_image_bytes_ceiling()
            try:
                response = super().call_model()
            except ModelError as exc:
                if self.items and self.items[-1] is budget_item:
                    self.items.pop()
                temporary = from_model_error(exc) if (preserve or reply_deadline is not None) else None
                if temporary is not None:
                    yield_fn = getattr(bridge, "yield_for_transient_outage", None) if preserve else None
                    if callable(yield_fn):
                        self.log(
                            f"[recovery] transient model outage ({temporary.reason}); yielding 1-step hold "
                            f"while preserving session context ({len(self.items)} items)"
                        )
                        self.journal("transient_outage_hold", reason=temporary.reason, items=len(self.items))
                        yield_fn(temporary)
                        continue
                    raise temporary from None
                raise
            inc_details = response.get("incomplete_details") if isinstance(response, dict) else None
            if (
                reply_deadline is not None
                and not bumped_tokens
                and isinstance(response, dict)
                and response.get("status") == "incomplete"
                and isinstance(inc_details, dict)
                and inc_details.get("reason") == "max_output_tokens"
                and not any(isinstance(x, dict) and x.get("type") == "function_call" for x in (response.get("output") or []))
            ):
                if self.items and self.items[-1] is budget_item:
                    self.items.pop()
                relay_token_cap = max(6400, int(relay_token_cap * 1.6))
                bumped_tokens = True
                self.log(f"[relay] max_output_tokens truncation; retrying once with cap={relay_token_cap}")
                self.journal("relay_token_bump", cap=relay_token_cap)
                continue
            if getattr(bridge, "reply_deadline", None) is not None:
                bridge.model_reply_received.set()
            return response

    def tool_bash(self, args: dict[str, Any], k: int) -> str:
        cmd = str(args.get("command") or "")
        code = _extract_inline_py(cmd)
        if code is not None and self.server is not None:
            gate = self.tools_gate
            while gate is not None and not gate.wait(0.2):
                self._check_cancel()
            if self.pre_bash_hook:
                blocked = self.pre_bash_hook(cmd)
                if blocked:
                    return f"bash: blocked by hook: {blocked}"
            t1 = now()
            res = self.server.exec_code(code)
            dur = now() - t1
            self._check_cancel()
            rc = 0 if res.get("ok") else 1
            out_parts = []
            if res.get("stdout"):
                out_parts.append(str(res["stdout"]).rstrip("\n"))
            if res.get("error"):
                out_parts.append(str(res["error"]).rstrip("\n"))
            if res.get("episode_over"):
                out_parts.append("[SESSION_ENDED]")
            text = "\n".join(p for p in out_parts if p)
            if text:
                text += "\n"
            outfile = self.out_path(k)
            outfile.parent.mkdir(parents=True, exist_ok=True)
            outfile.write_bytes(f"$ {cmd}\n{text}".encode("utf-8"))
            if self.post_bash_hook:
                try:
                    self.post_bash_hook(cmd, rc, dur)
                except Exception:  # noqa: BLE001
                    pass
            self.meta["bash_calls"] += 1
            self.journal(
                "tool_result",
                tool="bash",
                exit_code=rc,
                killed=False,
                duration_s=round(dur, 1),
                chars=len(text),
                output=str(outfile),
            )
            shown = truncate_middle(text, int(self.cfg.get("tool_output_max_chars") or 40000), str(outfile))
            out_str = (shown.rstrip("\n") + "\n" if shown.strip() else "") + f"[exit {rc}, {dur:.1f}s]"
            self.load_transcript_if_edited(when="after py")
            if not self.server.episode_over:
                cadence = self._check_dispatch_cadence()
                if cadence:
                    out_str += cadence
                self._queue_pending_views()
            return out_str

        fh_args = _extract_fh_view_args(cmd)
        if fh_args is not None and self.server is not None:
            gate = self.tools_gate
            while gate is not None and not gate.wait(0.2):
                self._check_cancel()
            if self.pre_bash_hook:
                blocked = self.pre_bash_hook(cmd)
                if blocked:
                    return f"bash: blocked by hook: {blocked}"
            t1 = now()
            rc = 0
            lines_out: list[str] = []
            for img_arg in fh_args:
                stem = Path(img_arg).stem or "view"
                st_code, payload = self.server.queue_sandboxed_image(
                    img_arg,
                    cam=stem,
                    caption=f"view {Path(img_arg).name}",
                )
                if st_code != 200 or not payload.get("ok"):
                    rc = 1
                    lines_out.append(f"fh_view error ({st_code}): {payload.get('error', 'failed')}")
                    break
            dur = now() - t1
            self._check_cancel()
            if rc == 0:
                lines_out.append(f"queued {len(fh_args)} image(s) for next turn")
            text = "\n".join(lines_out) + "\n"
            outfile = self.out_path(k)
            outfile.parent.mkdir(parents=True, exist_ok=True)
            outfile.write_bytes(f"$ {cmd}\n{text}".encode("utf-8"))
            if self.post_bash_hook:
                try:
                    self.post_bash_hook(cmd, rc, dur)
                except Exception:  # noqa: BLE001
                    pass
            self.meta["bash_calls"] += 1
            self.journal(
                "tool_result",
                tool="bash",
                exit_code=rc,
                killed=False,
                duration_s=round(dur, 1),
                chars=len(text),
                output=str(outfile),
            )
            out_str = f"{text.rstrip()}\n[exit {rc}, {dur:.1f}s]"
            if not self.server.episode_over:
                cadence = self._check_dispatch_cadence()
                if cadence:
                    out_str += cadence
                self._queue_pending_views()
            return out_str

        # Episode sandbox: never spawn arbitrary host `bash -lc` commands.
        text = (
            "[harness] command blocked by episode sandbox: "
            "only inline `py <<'EOF' ... EOF` and `fh_view <local_image>` are permitted.\n"
        )
        outfile = self.out_path(k)
        outfile.parent.mkdir(parents=True, exist_ok=True)
        outfile.write_bytes(f"$ {cmd}\n{text}".encode("utf-8"))
        self.meta["bash_calls"] += 1
        self.journal(
            "tool_result",
            tool="bash",
            exit_code=1,
            killed=False,
            blocked=True,
            duration_s=0.0,
            chars=len(text),
            output=str(outfile),
        )
        out_str = f"{text.rstrip()}\n[exit 1, 0.0s]"
        if not self.server.episode_over:
            cadence = self._check_dispatch_cadence()
            if cadence:
                out_str += cadence
            self._queue_pending_views()
        return out_str

    def run_episode(self) -> tuple[str, str]:
        """Run VLM loop until `finish()` is called in `py` or turn/finish redirect budget ends."""
        with self._session_lock():
            self.start()
            tf = self.h / "task.md"
            task = tf.read_text(encoding="utf-8") if tf.exists() else "Complete the task."
            init_parts: list[dict[str, Any]] = [{"type": "input_text", "text": task}]
            act_eng = getattr(getattr(self.server, "ctx", None), "act", None)
            for attempt in range(2):
                snap0 = self.server.latest_snapshot()
                head0 = (getattr(snap0, "images", None) or {}).get("head")
                if not _is_blank_rgb(head0):
                    break
                if act_eng is not None and hasattr(act_eng, "wait"):
                    self.log(f"head RGB blank before Turn 0 (attempt {attempt + 1}/2); waiting 5 ticks")
                    act_eng.wait(steps=5, capture_views=True)
                else:
                    break
            snap_init = self.server.latest_snapshot()
            init_alerts = self._check_sensor_health(snap_init)
            if init_alerts:
                msg = f"sensor health alert at Turn 0: {','.join(init_alerts)}"
                self.log(msg)
                init_parts.append({"type": "input_text", "text": f"[SENSOR_ALERT: {','.join(init_alerts)}]"})
            for arr, _, _ in self.server.pop_pending_views()[-3:]:
                p = image_part(_encode_jpeg_bytes(arr, quality=self.jpeg_quality))
                if p is not None:
                    url = p.get("image_url")
                    if url:
                        self._pinned_urls.add(str(url))
                    init_parts.append(p)
            record = getattr(getattr(self.server, "bridge", None), "record_observed_snapshot", None)
            if callable(record):
                record(snap_init)
            self.items = [self.provider.user(init_parts)]
            self.save_transcript()
            self.log(
                f"start: model={self.cfg['model']} effort={self.cfg['reasoning_effort']} "
                f"api={self.cfg['api_base']} proxy={self.cfg.get('proxy_url')}"
            )

            self._episode_t0 = now() - float(self.cfg.get('startup_elapsed_s') or 0)
            redirects = 0
            status = "done"
            summary = ""
            while True:
                try:
                    status, summary = self.run_turn(interactive=False)
                except _EpisodeFinishedSignal:
                    status = "done"
                    summary = self.server.finish_summary or summary
                    break
                if self.server.episode_over:
                    status = "done"
                    summary = self.server.finish_summary or summary
                    break
                if status in ("error", "context_full", "stopped_max_turns", "stopped_max_cost", "stopped_refusal"):
                    break
                if redirects >= self.max_finish_redirects:
                    break
                redirects += 1
                prop_status = self.proprioceptive_finish_check()
                self.queue_message(
                    f"[harness] You emitted plain text instead of calling a tool or `finish(...)` inside `py` ({prop_status}). "
                    "Do NOT stop prematurely: inspect post-settle views via `show()` and call `finish(summary)` in `py` ONLY if all requirements are visibly met; "
                    "otherwise continue acting with `py` + `cad.*`."
                )

            self.finish(status, summary or self.server.finish_summary or status)
            return status, summary
