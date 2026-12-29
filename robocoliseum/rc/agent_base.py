"""Agent base class for the RoboColiseum tunnel.

What this layer guarantees on top of `corobot.py`:
  * session / episode lifecycle without a reset RPC (session_open, terminal `episode_done`,
    `episode_idx` changes);
  * request coalescing keyed on the observation itself: the relay drops its upstream connection at
    its own response timeout (90 s by default) and the simulator then re-sends the byte-identical
    request under a NEW session id, so an identical in-flight request joins the running decision and
    the new session id is aliased onto the episode's existing context;
  * a decision deadline with a hold-still fallback, and a cap on consecutive failures;
  * every response is validated against what `CoRobotPolicy._parse_result` accepts before
    it is encoded, so a malformed chunk can never reach the simulator.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import math
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

from .corobot import Observation, ProtocolError, decode_request, encode_result, hold_result, validate_result
from .embodiment import Embodiment, detect

log = logging.getLogger("rc.agent")

# The simulator waits at most this long for one answer (CoRobotPolicy / get_recv_timeout).
SIM_INFER_TIMEOUT_S = 120.0


class AgentError(RuntimeError):
    pass


class ReplyWithheld(RuntimeError):
    """The asking session is gone (relay timeout, request re-sent under a new id): this frame gets no reply.

    The official tunnel client sends whatever `on_frame` returns - even b"" - and skips the reply only when the
    handler raises, so raising is the one way not to answer a session the gateway has closed."""


WITHHOLD_BURST = 4  # the client closes the tunnel after 5 consecutive handler errors (reset by each reply sent)
CLAIM_GRACE_S = 1.5  # no withheld reply may raise within this of a live one going out


@dataclass
class EpisodeCtx:
    session_id: str
    episode_idx: int
    dispatches: int = 0  # computed chunks, NOT acknowledgement of simulator execution
    steps: int = 0  # computed action rows, likewise not execution evidence
    started_at: float = field(default_factory=time.monotonic)
    terminal_seen: bool = False
    deadline_misses: int = 0
    meta: dict[str, Any] = field(default_factory=dict)  # subclass scratch, reset every episode

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self.started_at


@dataclass
class SessionCtx:
    session_id: str
    opened_at: float
    episodes: list[EpisodeCtx] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class PendingReply:
    session: SessionCtx
    request_id: str = ""
    ready: threading.Event = field(default_factory=threading.Event)
    data: bytes | None = None
    error: BaseException | None = None
    owner: str | None = None
    sent: bool = False
    retired: bool = False


class BaseAgent:
    """Subclasses implement `decide()`; everything else can be overridden via hooks."""

    name = "base"

    def __init__(
        self,
        *,
        hold_horizon: int = 1,
        warn_after_s: float = 90.0,
        max_wait_s: float = 600.0,
        max_consecutive_errors: int = 5,
    ) -> None:
        self.hold_horizon = int(hold_horizon)
        self.warn_after_s = float(warn_after_s)
        self.max_wait_s = float(max_wait_s)
        self.max_consecutive_errors = int(max_consecutive_errors)
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionCtx] = {}  # session id -> context (several ids may alias one)
        self._orphans: dict[tuple, SessionCtx] = {}  # closed sessions whose episode is still running
        self._inflight: dict[tuple, list] = {}
        self._ws_pending: dict[bytes, PendingReply] = {}
        self._ws_retired: set[bytes] = set()  # tombstones only; never old response/image bytes
        self._ws_register_lock = threading.Lock()
        self._ws_changed = threading.Condition(self._lock)
        self._withheld = 0  # replies withheld since the last one went out (see _withhold)
        self._claim_gen = 0
        self._last_claim_at = -1e9
        self._claim_event = threading.Event()
        self._draining = False
        self._closed: set[str] = set()  # every sid the gateway closed, even one that never registered a request
        self._consecutive_errors = 0
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="rc-decide")
        self.totals = {"sessions": 0, "episodes": 0, "dispatches": 0, "steps": 0, "errors": 0}

    # ------------------------------------------------------------------ hooks
    def on_warmup(self) -> None:  # gateway `warmup` control frame: load what must be resident
        pass

    def on_drain(self) -> None:
        with self._lock:
            self._draining = True
            self._claim_gen += 1
            for pending in self._ws_pending.values():
                pending.retired = True
            self._ws_pending.clear()
            self._ws_retired.clear()
            self._ws_changed.notify_all()
        self._claim_event.set()  # release waiters parked by _withhold: the connection is closing anyway

    def on_session_open(self, sess: SessionCtx) -> None:
        pass

    def _retire_session_pending_locked(self, sess: SessionCtx) -> None:
        """Retire parked WS replies belonging to `sess` (caller holds `self._lock`)."""
        for key, pending in list(self._ws_pending.items()):
            if pending.session is sess:
                pending.retired = True
                self._ws_pending.pop(key)
                self._ws_retired.add(key)

    @staticmethod
    def _episode_restarted(last: EpisodeCtx, obs: Observation) -> bool:
        """Reset signals valid even when a live socket reuses the same episode index."""
        if obs.episode_done or not last.dispatches:
            return False
        if obs.raw.get("episode_start") is True or last.meta.get("_outbound_episode_done"):
            return True
        now = obs.raw.get("simulation_time")
        prev = last.meta.get("_last_sim_time")
        return (prev is not None and isinstance(now, (int, float)) and not isinstance(now, bool)
                and math.isfinite(now) and now < prev - 1e-4)

    def _is_fresh_episode_after_close(self, last: EpisodeCtx, orphan: SessionCtx, obs: Observation) -> bool:
        """True when a new session reusing `(wire_identity, episode_idx)` is a brand-new episode reset."""
        if self._episode_restarted(last, obs):
            return True
        prev_prompt = last.meta.get("_last_prompt")
        if obs.prompt and prev_prompt and obs.prompt != prev_prompt:
            return True
        raw_head_ts = obs.timestamps.get("head")
        if isinstance(raw_head_ts, (int, float)) and not isinstance(raw_head_ts, bool) and math.isfinite(float(raw_head_ts)):
            head_ts = float(raw_head_ts)
            prev_ts = last.meta.get("_last_head_ts")
            if prev_ts is not None and head_ts < float(prev_ts):
                return True
        raw_st = obs.raw.get("simulation_time")
        if isinstance(raw_st, (int, float)) and not isinstance(raw_st, bool) and math.isfinite(float(raw_st)):
            sim_t = float(raw_st)
            if sim_t == 0.0 and last.dispatches > 0:
                return True
        closed_at = orphan.meta.get("orphan_closed_at")
        if closed_at is not None and (time.monotonic() - float(closed_at)) > 45.0:
            return True
        if (not obs.episode_done) and obs.arm_joints and last.meta.get("_last_obs_arm"):
            try:
                q_new = [float(v) for v in obs.arm_joints]
                q_obs = list(last.meta["_last_obs_arm"])
                q_cmd_raw = last.meta.get("_last_cmd_arm")
                q_cmd = list(q_cmd_raw) if (q_cmd_raw and len(q_cmd_raw) == len(q_obs)) else q_obs
                if len(q_new) == len(q_obs):
                    seg_jump = max(
                        0.0 if min(a, b) <= x <= max(a, b) else min(abs(x - a), abs(x - b))
                        for x, a, b in zip(q_new, q_obs, q_cmd)
                    )
                    if seg_jump > 0.35:
                        return True
            except (TypeError, ValueError):
                pass
        return False

    def on_session_close(self, session_id: str) -> None:
        with self._lock:
            self._closed.add(session_id)
            if len(self._closed) > 512:
                for old in list(self._closed)[: len(self._closed) - 512]:
                    self._closed.discard(old)
            for pending in self._ws_pending.values():
                if pending.owner == session_id:
                    pending.owner = None
            self._ws_changed.notify_all()
            sess = self._sessions.pop(session_id, None)
            still_aliased = sess is not None and any(s is sess for s in self._sessions.values())
            if sess is not None and not still_aliased:
                last = sess.episodes[-1] if sess.episodes else None
                if last is not None and not last.terminal_seen and last.meta.get("_outbound_episode_done"):
                    last.terminal_seen = True
                    self._retire_session_pending_locked(sess)
                elif last is not None and not last.terminal_seen:
                    # keep the episode context: a re-sent request continues it under a new session id
                    sess.meta["orphan_closed_at"] = time.monotonic()
                    self._orphans[(sess.meta.get("wire_identity"), last.episode_idx)] = sess
                    while len(self._orphans) > 8:
                        self._orphans.pop(next(iter(self._orphans)))
                elif last is not None and last.terminal_seen:
                    self._retire_session_pending_locked(sess)
        if sess is not None:
            log.info("[%s] session closed episodes=%d dispatches=%d", session_id[:8], len(sess.episodes),
                     sum(e.dispatches for e in sess.episodes))

    def on_episode_start(self, ep: EpisodeCtx, obs: Observation) -> None:
        pass

    def decide(self, ep: EpisodeCtx, obs: Observation, emb: Embodiment) -> dict[str, Any]:
        """Return the `result` dict for one ordinary request. Must not raise on expected failures."""
        raise NotImplementedError

    def terminal_result(self, ep: EpisodeCtx, obs: Observation, emb: Embodiment) -> dict[str, Any]:
        """Reply to the simulator's `episode_done: true` notification (not counted as a dispatch)."""
        return hold_result(obs, 1)

    def on_result(self, ep: EpisodeCtx, obs: Observation, result: dict[str, Any], horizon: int) -> None:
        pass

    # --------------------------------------------------------------- plumbing
    @staticmethod
    def _wire_episode_identity(obs: Observation) -> tuple[str, str, str]:
        return (obs.task_name, obs.robot_type, obs.ee_type)

    def _request_key(self, session_id: str, obs: Observation) -> tuple:
        """Identity of one request: episode, capture timestamp, size and proprioception (never the session id)."""
        try:
            arm = tuple(round(float(v), 6) for v in obs.arm_joints)
            grip = tuple(round(float(v), 6) for v in obs.grippers)
        except (TypeError, ValueError):
            arm, grip = (), ()
        return (self._wire_episode_identity(obs), obs.episode_idx, obs.timestamps.get("head"),
                obs.payload_size, obs.episode_done, arm, grip)

    def _session_for(self, session_id: str, obs: Observation, adopt: SessionCtx | None = None) -> tuple[SessionCtx, bool]:
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is not None:
                return sess, False
            if adopt is not None:
                adopt.meta.pop("orphan_closed_at", None)
                self._sessions[session_id] = adopt
                self._orphans.pop((adopt.meta.get("wire_identity"), obs.episode_idx), None)
                return adopt, False
            identity = self._wire_episode_identity(obs)
            orphan = self._orphans.get((identity, obs.episode_idx))
            if orphan is not None:
                last = orphan.episodes[-1] if orphan.episodes else None
                if last is not None and not last.terminal_seen and last.episode_idx == obs.episode_idx:
                    if self._is_fresh_episode_after_close(last, orphan, obs):
                        self._orphans.pop((identity, obs.episode_idx), None)
                        last.terminal_seen = True
                        self._retire_session_pending_locked(orphan)
                        log.info(
                            "[%s] discarding closed orphan episode idx=%d (was %s) on fresh episode reset",
                            session_id[:8], obs.episode_idx, orphan.session_id[:8],
                        )
                    else:
                        orphan.meta.pop("orphan_closed_at", None)
                        self._sessions[session_id] = orphan
                        self._orphans.pop((identity, obs.episode_idx), None)
                        return orphan, False
            sess = SessionCtx(session_id, time.monotonic())
            sess.meta["wire_identity"] = identity
            if obs.task_name:
                sess.meta["task_name"] = obs.task_name
            self._sessions[session_id] = sess
            self.totals["sessions"] += 1
            return sess, True

    def prepare_ws_reply(self, session_id: str, payload: bytes) -> PendingReply:
        """Local transport only: compute once, then lease the immutable response.

        send() success isn't an execution acknowledgement. Keep the response until
        a different observation arrives; only byte-identical requests may reclaim
        it after disconnect. A live socket gets at most one copy. Hosted callbacks
        retain their existing handle()/ReplyWithheld contract.
        """
        obs = decode_request(payload)
        key = hashlib.sha256(payload).digest()
        log.info("local_reply event=request session=%s request=%s bytes=%d head=%s",
                 session_id, key.hex()[:16], len(payload), obs.timestamps.get("head"))
        with self._ws_register_lock:
            with self._lock:
                if session_id in self._closed or self._draining or key in self._ws_retired:
                    raise ReplyWithheld(session_id)
                pending = self._ws_pending.get(key)
            sess, fresh = self._session_for(session_id, obs, adopt=pending.session if pending else None)
            with self._lock:
                if session_id in self._closed or self._draining:
                    self._sessions.pop(session_id, None)
                    raise ReplyWithheld(session_id)
                owner = pending is None
                if owner:
                    for old_key, old in list(self._ws_pending.items()):
                        if old.session is sess:
                            if not old.ready.is_set() or (old.owner is not None and not old.sent):
                                raise AgentError("different observation while a response is in flight")
                            old.retired = True
                            self._ws_retired.add(old_key)
                            self._ws_pending.pop(old_key)
                    pending = PendingReply(sess, request_id=key.hex()[:16])
                    self._ws_pending[key] = pending
                    self._ws_changed.notify_all()
        started = time.monotonic()
        log.info("local_reply event=%s session=%s request=%s ready=%s",
                 "compute_start" if owner else "join", session_id, key.hex()[:16], pending.ready.is_set())
        if owner:
            try:
                if fresh:
                    self.on_session_open(sess)
                pending.data = self._infer(sess, obs)
            except BaseException as exc:
                # Never advance the controller again for this exact observation,
                # even if inference failed after mutating controller state.
                pending.error = exc
            finally:
                pending.ready.set()
                log.info("local_reply event=compute_end session=%s request=%s elapsed_s=%.6f error_type=%s",
                         session_id, key.hex()[:16], time.monotonic() - started,
                         type(pending.error).__name__ if pending.error else "none")
        elif not pending.ready.wait(self.max_wait_s + 30.0):
            raise AgentError("coalesced request did not complete")
        with self._ws_changed:
            while True:
                if pending.retired or session_id in self._closed or self._draining:
                    raise ReplyWithheld(session_id)
                if pending.error is not None:
                    raise pending.error
                if pending.owner == session_id:
                    raise ReplyWithheld(session_id)
                if pending.owner is None:
                    pending.owner, pending.sent = session_id, False
                    log.info("local_reply event=lease session=%s request=%s elapsed_s=%.6f",
                             session_id, key.hex()[:16], time.monotonic() - started)
                    return pending
                self._ws_changed.wait(1.0)

    def finish_ws_reply(self, session_id: str, pending: PendingReply, *, sent: bool) -> None:
        """Commit a local send, or release its lease without losing its bytes."""
        with self._ws_changed:
            if pending.owner == session_id:
                pending.sent = sent
                if not sent:
                    pending.owner = None
            self._ws_changed.notify_all()
        log.info("local_reply event=send_complete session=%s request=%s sent=%s unix_s=%.6f",
                 session_id, pending.request_id, sent, time.time())

    def handle(self, session_id: str, payload: bytes) -> bytes:
        """`on_frame` for the official TunnelClient. Runs in a worker thread."""
        if not payload:
            self.on_warmup()
            return b""  # tunnel warmup no-op; never synthesize an action for an empty frame
        obs = decode_request(payload)
        key = self._request_key(session_id, obs)
        with self._lock:
            now = time.monotonic()
            for k_old, e_old in list(self._inflight.items()):  # parked replies nobody will claim any more
                if e_old[2] and now - e_old[4] > self.max_wait_s + 60.0:
                    self._inflight.pop(k_old, None)
            entry = self._inflight.get(key)
            owner = entry is None
            if owner:
                entry = [threading.Event(), None, False, None, now]
                self._inflight[key] = entry
        if not owner:
            adopt = entry[3]
            if not entry[2]:
                log.info("[%s] identical request re-sent while in flight; waiting on the running decision",
                         session_id[:8])
                entry[0].wait(self.max_wait_s + 30.0)
            if not entry[2]:
                raise AgentError("coalesced request did not complete")
            # the answer may belong to a session the gateway has since closed: bind the new id to it
            if adopt is not None:
                self._session_for(session_id, obs, adopt=adopt)
            return self._claim_reply(session_id, entry, key)
        sess, fresh = self._session_for(session_id, obs)
        if fresh:
            log.info("[%s] session open (first data frame)", session_id[:8])
            self.on_session_open(sess)
        elif sess.session_id != session_id:
            log.info("[%s] session id bound to the running episode idx=%d (was %s)", session_id[:8], obs.episode_idx,
                     sess.session_id[:8])
        entry[3] = sess
        try:
            data = self._infer(sess, obs)
        except BaseException as exc:  # noqa: BLE001
            entry[1], entry[2] = None, True
            entry[0].set()
            with self._lock:
                self._inflight.pop(key, None)
            raise
        entry[1], entry[2] = data, True
        entry[0].set()
        return self._claim_reply(session_id, entry, key)

    def _claim_reply(self, session_id: str, entry: list, key: tuple) -> bytes:
        """Hand one decision's reply to exactly one LIVE session; closed sessions get no reply.

        The relay drops a request at its response timeout and the simulator re-sends it under a new session id,
        so by the time the decision completes the session that asked first is usually gone. Its reply must not
        be sent (the gateway has no such session): the first live re-send takes the chunk instead, and an
        unclaimed reply stays parked until one arrives.
        """
        with self._lock:
            if entry[1] is not None and session_id in self._sessions and session_id not in self._closed:
                data, entry[1] = entry[1], None
                self._inflight.pop(key, None)
                self._withheld = 0
                self._claim_gen += 1
                self._last_claim_at = time.monotonic()
                self._claim_event.set()
                return data
        self._withhold(session_id)
        log.info("[%s] reply for a session the gateway already closed is withheld (chunk stays parked for a re-send)",
                 session_id[:8])
        raise ReplyWithheld(session_id)

    def _withhold(self, session_id: str) -> None:
        """Meter the raises: every waiter of one decision wakes together, and the client would count a burst of
        them as consecutive failures. At most WITHHOLD_BURST - 1 go out between two live replies, and none in
        the CLAIM_GRACE_S after one - the client resets its counter only once that reply's send has run."""
        while True:
            with self._lock:
                if self._draining:
                    return
                since_claim = time.monotonic() - self._last_claim_at
                if self._withheld < WITHHOLD_BURST - 1 and since_claim >= CLAIM_GRACE_S:
                    self._withheld += 1
                    return
                gen = self._claim_gen
            log.debug("[%s] reply withheld; waiting for a live reply before raising", session_id[:8])
            self._claim_event.wait(min(2.0, max(0.2, CLAIM_GRACE_S - since_claim)))
            with self._lock:  # a fresh success: let its send land before counting against it
                if self._claim_gen != gen:
                    self._claim_event.clear()
            time.sleep(0.05)

    def _episode_for(self, sess: SessionCtx, obs: Observation) -> EpisodeCtx:
        last = sess.episodes[-1] if sess.episodes else None
        identity = self._wire_episode_identity(obs)
        if (last is not None and not last.terminal_seen and last.episode_idx == obs.episode_idx
                and last.meta.get("wire_identity") == identity and not self._episode_restarted(last, obs)):
            return last
        self._consecutive_errors = 0
        ep = EpisodeCtx(sess.session_id, obs.episode_idx)
        ep.meta["wire_identity"] = identity
        sess.meta["wire_identity"] = identity
        sess.meta["task_name"] = obs.task_name
        sess.episodes.append(ep)
        self.totals["episodes"] += 1
        log.info("[%s] episode start idx=%d task=%s (%d dispatches in previous episode)",
                 sess.session_id[:8], obs.episode_idx, obs.task_name, last.dispatches if last else 0)
        self.on_episode_start(ep, obs)
        return ep

    def _infer(self, sess: SessionCtx, obs: Observation) -> bytes:
        ep = self._episode_for(sess, obs)
        emb = detect(obs)
        if obs.episode_done:
            ep.terminal_seen = True
            with self._lock:
                self._orphans.pop((sess.meta.get("wire_identity"), ep.episode_idx), None)
            log.info("[%s] episode %d done after %d dispatches / %d steps (%.0fs)",
                     sess.session_id[:8], ep.episode_idx, ep.dispatches, ep.steps, ep.elapsed_s)
            result = self.terminal_result(ep, obs, emb)
            return encode_result(result)
        ep.dispatches += 1
        self.totals["dispatches"] += 1
        result, degraded = self._decide_with_deadline(ep, obs, emb)
        horizon = validate_result(result, emb.arm_dof, emb.effector_dim)
        if isinstance(result, dict) and result.get("episode_done") is True:
            ep.meta["_outbound_episode_done"] = True
        if obs.prompt:
            ep.meta["_last_prompt"] = obs.prompt
        raw_head_ts = obs.timestamps.get("head")
        if isinstance(raw_head_ts, (int, float)) and not isinstance(raw_head_ts, bool) and math.isfinite(float(raw_head_ts)):
            ep.meta["_last_head_ts"] = float(raw_head_ts)
        raw_st = obs.raw.get("simulation_time")
        if isinstance(raw_st, (int, float)) and not isinstance(raw_st, bool) and math.isfinite(float(raw_st)):
            ep.meta["_last_sim_time"] = float(raw_st)
        if obs.arm_joints:
            ep.meta["_last_obs_arm"] = tuple(float(v) for v in obs.arm_joints)
        if (
            isinstance(result, dict)
            and isinstance(result.get("left_arm"), dict)
            and isinstance(result.get("right_arm"), dict)
            and result["left_arm"].get("kind") == "JOINT_ABS"
            and result["right_arm"].get("kind") == "JOINT_ABS"
        ):
            lv = result["left_arm"].get("values") or []
            rv = result["right_arm"].get("values") or []
            if lv and rv:
                ep.meta["_last_cmd_arm"] = tuple(float(v) for v in lv[-1]) + tuple(float(v) for v in rv[-1])
        ep.steps += horizon
        self.totals["steps"] += horizon
        log.info("[%s] ep=%d dispatch=%d steps=%d horizon=%d kind=%s %s", sess.session_id[:8], ep.episode_idx,
                 ep.dispatches, ep.steps, horizon, result["left_arm"].get("kind"), "DEGRADED" if degraded else "")
        try:
            self.on_result(ep, obs, result, horizon)
        except Exception:  # noqa: BLE001
            log.warning("on_result hook failed:\n%s", traceback.format_exc())
        return encode_result(result)

    def _decide_with_deadline(self, ep: EpisodeCtx, obs: Observation, emb: Embodiment) -> tuple[dict, bool]:
        t0 = time.monotonic()
        future = self._executor.submit(self.decide, ep, obs, emb)
        warned = False
        while True:
            try:
                result = future.result(timeout=1.0)
                break
            except concurrent.futures.TimeoutError:
                # A completed future can raise the same TimeoutError as result(timeout=...).
                if future.done():
                    try:
                        result = future.result()
                    except Exception as exc:
                        return self._failed_decision(ep, obs, exc)
                    break
                elapsed = time.monotonic() - t0
                if elapsed >= self.max_wait_s:
                    ep.deadline_misses += 1
                    ep.meta["stale"] = True  # cooperative decide() loops may poll this and abort
                    log.error("[%s] decision exceeded %.0fs; emitting hold-still fallback", ep.session_id[:8], elapsed)
                    self._note_error()
                    return hold_result(obs, self.hold_horizon), True
                if not warned and elapsed >= self.warn_after_s:
                    warned = True
                    log.warning("[%s] decision running for %.0fs (simulator re-sends at %.0fs)",
                                ep.session_id[:8], elapsed, SIM_INFER_TIMEOUT_S)
            except Exception as exc:  # noqa: BLE001
                return self._failed_decision(ep, obs, exc)
        if not isinstance(result, dict):
            self._note_error()
            log.error("decide() returned %s; emitting hold-still fallback", type(result).__name__)
            return hold_result(obs, self.hold_horizon), True
        try:
            validate_result(result, emb.arm_dof, emb.effector_dim)
        except ProtocolError as exc:
            self._note_error()
            log.error("decide() produced an invalid chunk (%s); emitting hold-still fallback", exc)
            return hold_result(obs, self.hold_horizon), True
        self._consecutive_errors = 0
        return result, False

    def _failed_decision(self, ep: EpisodeCtx, obs: Observation, exc: Exception) -> tuple[dict, bool]:
        self._note_error()
        log.error("decide() failed", exc_info=exc)
        if self._consecutive_errors >= self.max_consecutive_errors:
            raise exc
        return hold_result(obs, self.hold_horizon), True

    def _note_error(self) -> None:
        self._consecutive_errors += 1
        self.totals["errors"] += 1
