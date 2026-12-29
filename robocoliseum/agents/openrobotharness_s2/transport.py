"""BaseAgent WebSocket adapter and factory for RoboColiseum Season II (`--agent agents.openrobotharness_s2.transport:make_agent`)."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

from rc.agent_base import BaseAgent, EpisodeCtx
from rc.corobot import Observation, hold_result, joint_chunk
from rc.embodiment import Embodiment

from .core_hw.urdf_spec import EMBODIMENT_SPECS
from .corobot_bridge import (
    TERMINAL_HOLD_HORIZON,
    CoRobotBridge,
    EpisodeClosedError,
    parse_action_contract,
    sanitize_chunk_for_caps,
)
from .freehand_runtime.episode_runner import EpisodeRunner
from .recovery import RecoveryWindow, TemporaryInferenceUnavailable
from .wire_profile import (
    MUJOCO_RELAY_ACTION_BUDGET_S,
    OFFICIAL_RELAY_ACTION_BUDGET_S,
    OFFICIAL_RELAY_PROMPT_MODE,
    infer_wire_route,
    resolve_runtime_relay_budget_s,
)

LOG = logging.getLogger("openrobotharness_s2")


class OpenRobotHarnessS2Agent(BaseAgent):
    """Stateful multi-embodiment OpenRobotHarness agent running inside `rc.cli` WebSocket server."""

    def __init__(
        self,
        *,
        robot_config: str | None = None,
        runtime: str = "auto",
        output_root: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        api: str | None = None,
        api_base: str | None = None,
        proxy_url: str | None = None,
        max_wait_s: float = 600.0,
        **extra_cfg: Any,
    ):
        super().__init__(
            hold_horizon=1,
            warn_after_s=90.0,
            max_wait_s=float(max_wait_s),
            max_consecutive_errors=3,
        )
        raw_sim_rt = extra_cfg.pop("sim_runtime", None)
        if runtime == "auto" and raw_sim_rt is not None:
            runtime = str(raw_sim_rt)
        self.robot_config = str(robot_config) if robot_config else None
        self.sim_runtime = str(runtime)
        raw_budget = extra_cfg.pop("relay_action_budget_s", 0.0)
        if isinstance(raw_budget, str) and raw_budget.strip().lower() in ("official", "default", "auto"):
            self.relay_action_budget_s = float(OFFICIAL_RELAY_ACTION_BUDGET_S)
        else:
            self.relay_action_budget_s = float(raw_budget)
        if not (0.0 <= self.relay_action_budget_s <= 95.0):
            raise ValueError("Local action budget must leave margin under the relay deadline")
        # Native backends start their episode clock while the first scene
        # loads. Track that wait once; a reused actor can serve later resets.
        self._awaiting_first_frame_since: float | None = time.monotonic()
        self.output_root = Path(output_root) if output_root else Path("outputs/openrobotharness_s2")
        self.cfg_overrides = {
            k: v
            for k, v in {
                "model": model,
                "reasoning_effort": reasoning_effort,
                "api": api,
                "api_base": api_base,
                "proxy_url": proxy_url,
                **extra_cfg,
            }.items()
            if v is not None
        }
        resolved_mode = str(self.cfg_overrides.get("relay_prompt_mode") or OFFICIAL_RELAY_PROMPT_MODE).strip().lower()
        LOG.info(
            "OpenRobotHarnessS2Agent config: relay_action_budget_s=%.1f use_relay_prompt=%s relay_prompt_mode=%s",
            self.relay_action_budget_s,
            self.cfg_overrides.get("use_relay_prompt", True),
            resolved_mode,
        )
        if 0.0 < self.relay_action_budget_s < 65.0:
            LOG.warning(
                "relay_action_budget_s=%.1f is below 65s (possible stale template override; official default is %.1f)",
                self.relay_action_budget_s,
                OFFICIAL_RELAY_ACTION_BUDGET_S,
            )
        if resolved_mode == "legacy":
            LOG.warning(
                "relay_prompt_mode='legacy' is removed; normalizing to '%s'",
                OFFICIAL_RELAY_PROMPT_MODE,
            )
            resolved_mode = OFFICIAL_RELAY_PROMPT_MODE
            self.cfg_overrides["relay_prompt_mode"] = OFFICIAL_RELAY_PROMPT_MODE
        self._bridge: CoRobotBridge | None = None
        self._runner: EpisodeRunner | None = None
        self._thread: threading.Thread | None = None
        self._active_episode: EpisodeCtx | None = None
        self._lifecycle_lock = threading.Lock()
        self._cleanup_threads: list[threading.Thread] = []
        self._ep_tag = "ep_0000"
        self._recovery = RecoveryWindow()

    def _stop_episode_thread(
        self,
        *,
        expected_bridge: CoRobotBridge | None = None,
        expected_episode: EpisodeCtx | None = None,
        wait: bool = False,
    ) -> None:
        with self._lifecycle_lock:
            if expected_bridge is not None and expected_bridge is not self._bridge:
                return
            if expected_episode is not None and expected_episode is not self._active_episode:
                return
            bridge, runner, old_thread = self._bridge, self._runner, self._thread
            self._thread = None
            self._runner = None
            self._bridge = None
            self._active_episode = None
        if bridge is not None:
            bridge.close()

        def cleanup() -> None:
            if runner is not None:
                runner.request_stop()
            if old_thread is not None and old_thread.is_alive():
                old_thread.join(timeout=10.0)

        if runner is not None or old_thread is not None:
            if wait or not self.relay_action_budget_s:
                cleanup()
            else:
                # A slow kernel shutdown must not block the tunnel's receive loop or pongs.
                cleanup_thread = threading.Thread(target=cleanup, name="orh_s2_cleanup", daemon=True)
                with self._lifecycle_lock:
                    self._cleanup_threads = [t for t in self._cleanup_threads if t.is_alive()]
                    self._cleanup_threads.append(cleanup_thread)
                    cleanup_thread.start()
        if wait:
            deadline = time.monotonic() + 12.0
            with self._lifecycle_lock:
                outstanding = list(self._cleanup_threads)
            for thread in outstanding:
                thread.join(timeout=max(0.0, deadline - time.monotonic()))
            if any(thread.is_alive() for thread in outstanding):
                LOG.error("Timed out reaping cancelled episode threads after the relay drained")

    def on_episode_start(self, ep: EpisodeCtx, obs: Observation) -> None:
        if int(getattr(ep, "dispatches", 0)) == 0:
            self._recovery = RecoveryWindow()
            ep.meta.pop("recovery_notebook", None)
            ep.meta.pop("verified_table_z", None)
        with self._lock:
            live_sessions = set(id(s) for s in self._sessions.values())
            for key_o, orphan_s in list(self._orphans.items()):
                if id(orphan_s) not in live_sessions:
                    self._orphans.pop(key_o, None)
                    if orphan_s.episodes:
                        orphan_s.episodes[-1].terminal_seen = True
                    self._retire_session_pending_locked(orphan_s)
        self._stop_episode_thread()
        if self.relay_action_budget_s and self._recovery.snapshot()[0]:
            return  # delay the model retry until decide() has accounted for the live reply budget
        self._start_episode(ep, obs, time.monotonic())

    def _effective_relay_budget_s(self, runtime: str | None) -> float:
        return resolve_runtime_relay_budget_s(self.relay_action_budget_s, runtime)

    def _start_episode(self, ep: EpisodeCtx, obs: Observation, received_at: float) -> None:
        ep_tag = f"ep_{int(ep.episode_idx):04d}_{time.time_ns()}"
        runtime, robot_config = self._wire_route(obs)
        ep_budget_s = self._effective_relay_budget_s(runtime)
        bridge = CoRobotBridge.from_observation(
            obs,
            robot_config=robot_config,
            runtime=runtime,
            action_budget_s=(ep_budget_s or None),
            preserve_session_on_deadline=bool(ep_budget_s),
        )
        saved_tz = ep.meta.get("verified_table_z") if int(getattr(ep, "dispatches", 0)) > 0 else None
        if (
            isinstance(saved_tz, (int, float))
            and not isinstance(saved_tz, bool)
            and math.isfinite(float(saved_tz))
        ):
            bridge.robot.table_z = float(saved_tz)
            bridge.robot._table_z_locked = True
        if ep_budget_s:
            bridge.reply_deadline = received_at + ep_budget_s
        # Prime snapshot before launching VLM thread without advancing await sequence
        bridge.prime_initial_observation(obs, dispatch_count=int(ep.dispatches))

        config = dict(self.cfg_overrides)
        if self._awaiting_first_frame_since is not None:
            if not ep_budget_s and runtime in ("libuipc", "newton", "mujoco"):
                config["startup_elapsed_s"] = max(0.0, time.monotonic() - self._awaiting_first_frame_since)
            self._awaiting_first_frame_since = None
        runner = EpisodeRunner(
            bridge=bridge,
            output_root=self.output_root,
            episode_tag=ep_tag,
            cfg_overrides=config,
            ep_meta=ep.meta,
        )
        th = threading.Thread(target=runner.run_safe, name=f"orh_s2_{ep_tag}", daemon=True)
        with self._lock:
            if (
                ep.session_id in self._closed
                and not any(s.episodes and s.episodes[-1] is ep for s in self._sessions.values())
            ):
                bridge.close()
                raise EpisodeClosedError("Session closed while preparing the episode")
            with self._lifecycle_lock:
                self._ep_tag = ep_tag
                self._bridge = bridge
                self._runner = runner
                self._thread = th
                self._active_episode = ep
                th.start()
        LOG.info(
            "Started OpenRobotHarnessS2 episode=%s robot_config=%s runtime=%s task=%s relay_budget_s=%.1f",
            ep_tag,
            bridge.robot.robot_config,
            runtime,
            obs.task_name,
            ep_budget_s,
        )

    def _wire_route(self, obs: Observation) -> tuple[str, str | None]:
        if self.sim_runtime.lower() != "auto":
            return self.sim_runtime.lower(), self.robot_config
        route = infer_wire_route(obs)
        if self.robot_config is not None and self.robot_config != route.robot_config:
            compatible = (
                {"G2_crsB_90d", "G2_crsB_90d_wbc"}
                if route.robot_config in {"G2_crsB_90d", "G2_crsB_90d_wbc"}
                else {route.robot_config}
            )
            if (
                route.explicit_config
                or self.robot_config not in EMBODIMENT_SPECS
                or self.robot_config not in compatible
            ):
                raise ValueError("Explicit agent embodiment conflicts with the live route")
            return route.runtime, self.robot_config
        return route.runtime, route.robot_config

    def _wait_to_retry(
        self,
        ep: EpisodeCtx,
        received_at: float,
        probe_at: float,
        budget_s: float | None = None,
    ) -> bool:
        # Don't flood the simulator with holds while waiting, and reserve time for a real API call.
        eff_b = self.relay_action_budget_s if budget_s is None else float(budget_s)
        cutoff = received_at + min(24.0, eff_b * 0.45)
        until = min(cutoff, probe_at)
        while (remaining := until - time.monotonic()) > 0:
            with self._lock:
                if (
                    ep.session_id in self._closed
                    and not any(s.episodes and s.episodes[-1] is ep for s in self._sessions.values())
                ):
                    raise EpisodeClosedError("Session closed during inference backoff")
            time.sleep(min(remaining, 0.10))
        return time.monotonic() >= probe_at

    def _api_hold(self, ep: EpisodeCtx, obs: Observation, emb: Embodiment, reason: str) -> dict[str, Any]:
        runtime, config = self._wire_route(obs)
        caps = parse_action_contract(obs, runtime=runtime)
        result = hold_result(obs, horizon=1)
        for group, measured in (("head", obs.head_joints), ("waist", obs.waist_joints)):
            if caps[f"allow_{group}"] and measured:
                result[group] = joint_chunk(measured, 1)
        chassis = EMBODIMENT_SPECS[config].chassis_dim if config in EMBODIMENT_SPECS else 0
        if caps["allow_chassis"] and chassis:
            result["wheels"] = {"kind": "POSE_DELTA", "values": [[0.0] * chassis]}
        result["need_depth"] = True
        result = sanitize_chunk_for_caps(result, caps, arm_dof=emb.arm_dof, eff_dim=emb.effector_dim)
        ep.meta["api_hold_dispatch"] = ep.dispatches
        self.totals["api_hold_replies"] = self.totals.get("api_hold_replies", 0) + 1
        LOG.warning("api_recovery_hold task=%s dispatch=%d reason=%s", obs.task_name, ep.dispatches, reason)
        return result

    def _decide_with_deadline(self, ep: EpisodeCtx, obs: Observation, emb: Embodiment) -> tuple[dict, bool]:
        result, degraded = super()._decide_with_deadline(ep, obs, emb)
        marked = ep.meta.pop("api_hold_dispatch", None) == ep.dispatches
        return result, degraded or marked

    def decide(self, ep: EpisodeCtx, obs: Observation, emb: Embodiment) -> dict[str, Any]:
        received_at = time.monotonic()
        with self._lifecycle_lock:
            bridge = self._bridge if self._active_episode is ep else None
        if bridge is not None and getattr(bridge, "action_budget_s", None):
            ep_budget_s = float(bridge.action_budget_s)
        else:
            ep_budget_s = self._effective_relay_budget_s(self._wire_route(obs)[0])
        started_here = bridge is None
        # A late reply from this decision must not update a later episode's window.
        recovery = self._recovery
        failures, probe_at = recovery.snapshot()
        if bridge is None:
            if ep_budget_s and failures and not self._wait_to_retry(ep, received_at, probe_at, budget_s=ep_budget_s):
                return self._api_hold(ep, obs, emb, "retry_backoff")
            self._stop_episode_thread()
            self._start_episode(ep, obs, received_at)
            with self._lifecycle_lock:
                bridge = self._bridge if self._active_episode is ep else None
                if bridge is not None and getattr(bridge, "action_budget_s", None):
                    ep_budget_s = float(bridge.action_budget_s)
        elif ep_budget_s and failures:
            if not self._wait_to_retry(ep, received_at, probe_at, budget_s=ep_budget_s):
                note_hold = getattr(bridge, "note_backoff_hold", None)
                if callable(note_hold):
                    note_hold(obs, dispatch_count=int(ep.dispatches))
                return self._api_hold(ep, obs, emb, "retry_backoff")
            allow_fn = getattr(bridge, "allow_transient_retry", None)
            if callable(allow_fn):
                allow_fn()
        if bridge is None:
            raise EpisodeClosedError("Episode closed during action setup")
        timeout = min(540.0, max(60.0, float(os.environ.get("GENIESIM_INFER_RECV_TIMEOUT_SEC", "600")) - 45.0))
        if ep_budget_s:
            if not started_here:
                setter = getattr(bridge, "set_reply_deadline", None)
                if callable(setter):
                    setter(received_at + ep_budget_s)
                else:
                    bridge.reply_deadline = received_at + ep_budget_s
                    bridge.model_reply_received.clear()
            assert bridge.reply_deadline is not None
            timeout = min(timeout, max(0.001, bridge.reply_deadline - time.monotonic()))
        try:
            result = bridge.await_action_chunk(
                obs,
                dispatch_count=int(ep.dispatches),
                timeout_s=timeout,
            )
            ep.meta["consecutive_deadline_holds"] = 0
            ep.meta["consecutive_transient_outages"] = 0
        except TemporaryInferenceUnavailable as exc:
            if not self.relay_action_budget_s:
                raise
            with self._lifecycle_lock:
                alive = (
                    self._bridge is bridge
                    and self._thread is not None
                    and self._thread.is_alive()
                    and not getattr(bridge, "_closed", True)
                    and getattr(bridge, "_aborted_error", None) is None
                )
            if exc.reason == "relay_reply_deadline":
                holds = int(ep.meta.get("consecutive_deadline_holds", 0)) + 1
                ep.meta["consecutive_deadline_holds"] = holds
                if (not alive) or holds >= 4:
                    self._stop_episode_thread(expected_bridge=bridge)
                    ep.meta["consecutive_deadline_holds"] = 0
                return self._api_hold(ep, obs, emb, exc.reason)
            recovery.failed(time.monotonic(), exc.retry_after_s)
            if alive and bool(getattr(bridge, "preserve_session_on_deadline", False)):
                ep.meta["consecutive_transient_outages"] = int(ep.meta.get("consecutive_transient_outages", 0)) + 1
                return self._api_hold(ep, obs, emb, exc.reason)
            self._stop_episode_thread(expected_bridge=bridge)
            return self._api_hold(ep, obs, emb, exc.reason)
        except (RuntimeError, TimeoutError):
            if self.relay_action_budget_s:
                self._stop_episode_thread(expected_bridge=bridge)
            raise
        if recovery.snapshot()[0] and bridge.model_reply_received.is_set():
            failures = recovery.recovered()
            LOG.info("api_recovered task=%s after_failed_attempts=%d", obs.task_name, failures)
        return result

    def terminal_result(self, ep: EpisodeCtx, obs: Observation, emb: Embodiment) -> dict[str, Any]:
        _ = ep
        if self._bridge is not None:
            self._bridge.mark_terminal(obs)
            return self._bridge._terminal_hold_chunk(obs)
        runtime, robot_config = self._wire_route(obs)
        caps = parse_action_contract(obs, runtime=runtime)
        if robot_config is not None and robot_config in EMBODIMENT_SPECS and not EMBODIMENT_SPECS[robot_config].chassis_dim:
            caps["allow_chassis"] = False
        max_h = caps.get("max_chunk_size")
        term_h = (
            min(TERMINAL_HOLD_HORIZON, int(max_h))
            if isinstance(max_h, int) and max_h > 0
            else TERMINAL_HOLD_HORIZON
        )
        out = hold_result(obs, horizon=term_h)
        out["need_depth"] = True
        out["episode_done"] = True
        return sanitize_chunk_for_caps(
            out,
            caps,
            arm_dof=int(getattr(emb, "arm_dof", 7)),
            eff_dim=int(getattr(emb, "effector_dim", 1)),
        )

    def on_session_close(self, session_id: str) -> None:
        with self._lock:
            sess = self._sessions.get(session_id)
            closing = sess.episodes[-1] if sess is not None and sess.episodes else None
        super().on_session_close(session_id)
        with self._lock:
            still_aliased = sess is not None and (
                any(s is sess for s in self._sessions.values())
                or any(s is sess for s in self._orphans.values())
            )
        if closing is not None and not still_aliased:
            self._stop_episode_thread(expected_episode=closing)

    def on_drain(self) -> None:
        super().on_drain()
        self._stop_episode_thread(wait=True)


def make_agent(**kw: Any) -> OpenRobotHarnessS2Agent:
    """Entry point for `rc.cli --agent agents.openrobotharness_s2.transport:make_agent`."""
    return OpenRobotHarnessS2Agent(**kw)
