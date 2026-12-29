"""Transient model-availability signals and per-worker retry timing."""
from math import isfinite
import threading


class TemporaryInferenceUnavailable(RuntimeError):
    def __init__(self, reason: str, *, retry_after_s: float | None = None):
        super().__init__(reason)
        self.reason = reason
        self.retry_after_s = retry_after_s


PERMANENT_ERROR_CODES = frozenset({
    "invalid_api_key",
    "authentication_error",
    "insufficient_quota",
    "quota_exceeded",
    "usage_limit_reached",
    "billing_hard_limit_reached",
    "model_not_found",
    "invalid_request_error",
    "validation_error",
    "permission_denied",
    "permission_error",
    "context_length_exceeded",
    "content_policy_violation",
})

TRANSIENT_STREAM_CODES = frozenset({
    "capacity_exceeded",
    "overloaded_error",
    "server_overloaded",
    "policy_capacity_unavailable",
    "service_unavailable",
    "server_error",
    "internal_error",
    "rate_limit_exceeded",
    "rate_limit_error",
    "throttling_exception",
    "throttled",
    "too_many_requests",
    "model_not_ready",
})


def from_model_error(exc) -> TemporaryInferenceUnavailable | None:
    status = int(getattr(exc, "status", 0) or 0)
    code = str(getattr(exc, "code", "") or "").strip()
    body = str(getattr(exc, "body", "") or "")
    retry_after = getattr(exc, "retry_after", None)
    if code in PERMANENT_ERROR_CODES:
        return None
    if status in {408, 409, 425, 429, 500, 502, 503, 504, 529}:
        return TemporaryInferenceUnavailable(f"http_{status}", retry_after_s=retry_after)
    if status == 200:
        detail = body.casefold()
        if any(x in detail for x in (
            "invalid_image",
            "input_image image_url normalization error",
            "no tool call found for function call output",
        )):
            return None
        if code in TRANSIENT_STREAM_CODES:
            return TemporaryInferenceUnavailable(code, retry_after_s=retry_after)
        if any(x in detail for x in (
            "capacity_exceeded",
            "model capacity is unavailable",
            "overloaded_error",
            "server_overloaded",
            "policy_capacity_unavailable",
            "service unavailable",
            "temporarily unavailable",
            "rate limit",
            "too many requests",
        )):
            return TemporaryInferenceUnavailable(code or "capacity_exceeded", retry_after_s=retry_after)
    if status == 0:
        detail = body.casefold()
        if any(x in detail for x in ("certificate", "invalid url", "configuration")):
            return None
        if any(x in detail for x in (
            "did not answer in time",
            "connection was cut",
            "connection failed",
            "connection was refused",
            "could not reach the service",
            "connection reset",
            "timed out",
            "temporarily unavailable",
            "unexpected_eof",
            "eof occurred",
        )):
            return TemporaryInferenceUnavailable("provider_connection", retry_after_s=retry_after)
    return None


class RecoveryWindow:
    """Retry state for one episode, including any reconnects within it."""
    def __init__(self):
        self._lock = threading.Lock()
        self._failures = 0
        self._next_probe = 0.0

    def snapshot(self) -> tuple[int, float]:
        with self._lock:
            return self._failures, self._next_probe

    def failed(self, now_s: float, hint_s: float | None) -> None:
        with self._lock:
            self._failures = min(self._failures + 1, 5)
            delay = float(min(12, 2 ** self._failures))
            if hint_s is not None and isfinite(hint_s):
                delay = max(delay, hint_s)
            self._next_probe = now_s + delay

    def recovered(self) -> int:
        with self._lock:
            n = self._failures
            self._failures = 0
            self._next_probe = 0.0
            return n
