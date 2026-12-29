"""Thread-safe rendezvous between XPolicyLab RPCs and the episode worker thread."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

DEFAULT_POLL_S = 1800.0  # ALG: bridge action wait timeout (s)
DEFAULT_RPC_SLICE_S = 45.0  # ALG: XPolicyLab RPC poll slice (s)


class EpisodeOver(Exception):
    """Raised immediately inside the episode thread when RoboDojo terminates."""

    def __init__(self, verdict: dict[str, Any] | None = None):
        self.verdict = dict(verdict or {})
        super().__init__(f"Episode over: {self.verdict}")


class Bridge:
    def __init__(self, poll_s: float = DEFAULT_POLL_S, rpc_slice_s: float = DEFAULT_RPC_SLICE_S):
        self.poll_s = float(poll_s or DEFAULT_POLL_S)
        self.rpc_slice_s = float(rpc_slice_s or DEFAULT_RPC_SLICE_S)
        self._cv = threading.Condition()
        self._obs: dict[str, Any] | None = None
        self._obs_seq = 0
        self._pending: dict[str, list[float]] | None = None
        self._finished = False
        self._verdict: dict[str, Any] | None = None
        self._abandoned = False
        self._wait_started_at: float | None = None
        self.actions_out = 0
        self.waits = 0

    def offer_obs(self, obs: dict[str, Any]) -> int:
        with self._cv:
            self._obs = obs
            self._obs_seq += 1
            self._wait_started_at = None
            self._cv.notify_all()
            return self._obs_seq

    def next_actions(self, hold_fn: Callable[[], dict[str, list[float]]] | None = None) -> list:
        with self._cv:
            now = time.monotonic()
            if self._wait_started_at is None:
                self._wait_started_at = now
            total_deadline = self._wait_started_at + self.poll_s
            slice_deadline = now + self.rpc_slice_s
            while True:
                if self._pending is not None:
                    action, self._pending = self._pending, None
                    self._wait_started_at = None
                    self.actions_out += 1
                    self._cv.notify_all()
                    return [action]
                if self._finished or self._verdict is not None or self._abandoned:
                    self._wait_started_at = None
                    if hold_fn is not None:
                        self.actions_out += 1
                        return [hold_fn()]
                    return []
                now = time.monotonic()
                total_left = total_deadline - now
                if total_left <= 0:
                    self._wait_started_at = None
                    raise TimeoutError(f"Episode worker did not produce an action within {self.poll_s:.0f}s")
                slice_left = slice_deadline - now
                if slice_left <= 0:
                    self.waits += 1
                    return []
                self._cv.wait(min(total_left, slice_left))

    def conclude(self, verdict: dict[str, Any]) -> None:
        with self._cv:
            if self._verdict is None:
                self._verdict = dict(verdict or {})
            else:
                self._verdict.update(verdict or {})
            self._cv.notify_all()

    def abandon(self) -> None:
        with self._cv:
            self._abandoned = True
            self._cv.notify_all()

    @property
    def verdict(self) -> dict[str, Any] | None:
        with self._cv:
            return None if self._verdict is None else dict(self._verdict)

    @property
    def over(self) -> bool:
        with self._cv:
            return self._verdict is not None or self._abandoned

    def latest(self) -> tuple[int, dict[str, Any] | None]:
        with self._cv:
            return self._obs_seq, self._obs

    def _raise_if_over(self) -> None:
        if self._abandoned:
            raise EpisodeOver({"abandoned": True})
        if self._verdict is not None:
            raise EpisodeOver(self._verdict)

    def act(self, action: dict[str, list[float]]) -> tuple[int, dict[str, Any]]:
        with self._cv:
            self._raise_if_over()
            seq = self._obs_seq
            self._pending = action
            self._cv.notify_all()
            while self._obs_seq == seq:
                self._raise_if_over()
                self._cv.wait(1.0)
            return self._obs_seq, self._obs

    def finish(self) -> None:
        with self._cv:
            self._finished = True
            self._pending = None
            self._cv.notify_all()

    def wait_verdict(self, timeout: float) -> dict[str, Any] | None:
        end = time.monotonic() + timeout
        with self._cv:
            while self._verdict is None and not self._abandoned:
                left = end - time.monotonic()
                if left <= 0:
                    break
                self._cv.wait(left)
            return None if self._verdict is None else dict(self._verdict)
