"""Deterministic Pass 1 IR annotations, Plan Cache, and auto-bisect planner."""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from typing import Any

import numpy as np

from .contracts import KinematicAdapter, PlannedRollout, StageOp


def _extract_target_xyz(op: StageOp) -> np.ndarray | None:
    if op.target_xyz is not None:
        arr = np.asarray(op.target_xyz, dtype=np.float64)
        if arr.size == 3 and np.all(np.isfinite(arr)):
            return arr.reshape(3)
    kw = op.kwargs
    raw = kw.get("xyz_or_T")
    if raw is None:
        raw = kw.get("xyz")
    if raw is None:
        raw = kw.get("T")
    if isinstance(raw, dict):
        if "T" in raw:
            arr = np.asarray(raw["T"], dtype=np.float64)
            if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
                return arr[:3, 3].copy()
        if "xyz" in raw:
            arr = np.asarray(raw["xyz"], dtype=np.float64)
            if arr.size == 3 and np.all(np.isfinite(arr)):
                return arr.reshape(3)
    elif raw is not None:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
            return arr[:3, 3].copy()
        if arr.size == 3 and np.all(np.isfinite(arr)):
            return arr.reshape(3)
    wps = kw.get("waypoints")
    if isinstance(wps, (list, tuple)) and wps:
        last = wps[-1]
        if isinstance(last, dict):
            if "T" in last:
                arr = np.asarray(last["T"], dtype=np.float64)
                if arr.shape == (4, 4) and np.all(np.isfinite(arr)):
                    return arr[:3, 3].copy()
            if "xyz" in last:
                arr = np.asarray(last["xyz"], dtype=np.float64)
                if arr.size == 3 and np.all(np.isfinite(arr)):
                    return arr.reshape(3)
        else:
            arr = np.asarray(last, dtype=np.float64)
            if arr.size == 3 and np.all(np.isfinite(arr)):
                return arr.reshape(3)
    return None


def _grip_val(op: StageOp) -> float | None:
    kw = op.kwargs
    if kw.get("_open_frac") is not None:
        try:
            return float(kw["_open_frac"])
        except Exception:
            pass
    g = kw.get("grip")
    if g is None:
        g = kw.get("val")
    if g is None:
        wps = kw.get("waypoints")
        if isinstance(wps, (list, tuple)) and wps and isinstance(wps[-1], dict):
            g = wps[-1].get("grip")
    if isinstance(g, str):
        low = g.strip().lower()
        if low in ("close", "closed", "shut"):
            return 0.0
        if low in ("open", "opened"):
            return 1.0
        return None
    if isinstance(g, (int, float, np.floating, np.integer)):
        return float(g)
    return None


def annotate_intents_and_contact(
    ops: list[StageOp],
    *,
    initially_holding: dict[str, bool] | None = None,
) -> list[StageOp]:
    """Infer semantic intent and flag stages crossing an uncertain contact boundary."""
    holding = dict(initially_holding or {})
    contact_seen: dict[str, bool] = {}
    prev_xyz: dict[str, np.ndarray] = {}

    for op in ops:
        arm_key = op.arm or "both"
        xyz = _extract_target_xyz(op)
        if xyz is not None and op.target_xyz is None:
            op.target_xyz = xyz.copy()

        # Preserve explicit non-default intent if already provided by caller/extractor
        has_explicit = bool(op.intent and op.intent != "AUTO")
        inferred = op.intent

        if op.kind == "wait":
            inferred = "WAIT"
        elif op.kind == "effector":
            g = _grip_val(op)
            if g is not None and g <= 0.52:
                inferred = "GRASP_CLOSE"
            elif g is not None and g >= 0.70:
                inferred = "PLACE_OPEN"
            else:
                inferred = "EFFECTOR"
        elif not has_explicit or inferred == "TRANSIT":
            g = _grip_val(op)
            snip_low = (op.span.snippet or "").lower()
            if "insert" in snip_low or "compliant_insert" in snip_low:
                inferred = "INSERT"
            elif g is not None and g <= 0.52 and not holding.get(arm_key, False):
                inferred = "GRASP_CLOSE"
            elif g is not None and g >= 0.70 and holding.get(arm_key, False):
                inferred = "PLACE_OPEN"
            elif xyz is not None and arm_key in prev_xyz:
                delta = xyz - prev_xyz[arm_key]
                horiz = float(np.linalg.norm(delta[:2]))
                dz = float(delta[2])
                if dz > 0.04 and horiz < 0.08:
                    inferred = "LIFT"
                elif dz < -0.025 and horiz < 0.08:
                    inferred = "APPROACH"
                elif horiz >= 0.14:
                    inferred = "TRANSIT"
                else:
                    inferred = "APPROACH"
            elif xyz is not None:
                inferred = "APPROACH"

        op.intent = inferred
        # Track contact boundary per arm (and mark after_contact for stages AFTER a close/insert)
        if contact_seen.get(arm_key, False) or (
            arm_key == "both" and any(contact_seen.values())
        ):
            op.after_contact = True

        if inferred == "GRASP_CLOSE":
            if not holding.get(arm_key, False):
                contact_seen[arm_key] = True
            holding[arm_key] = True
        elif inferred == "INSERT":
            contact_seen[arm_key] = True
        elif inferred == "PLACE_OPEN":
            holding[arm_key] = False
            contact_seen[arm_key] = False

        if xyz is not None:
            prev_xyz[arm_key] = xyz.copy()

    return ops


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return np.round(obj, 5).tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in sorted(obj.items(), key=lambda x: str(x[0]))}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


def ops_signature(ops: list[StageOp]) -> str:
    payload = [
        {
            "kind": op.kind,
            "arm": op.arm,
            "intent": op.intent,
            "kwargs": _json_safe(op.kwargs),
        }
        for op in ops
    ]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


class PlanCache:
    """Bounded LRU cache so Pass 1 dry-run plans are reused directly at commit time."""

    def __init__(self, max_entries: int = 32) -> None:
        self.max_entries = max(1, int(max_entries))
        self._store: OrderedDict[tuple[str, str], PlannedRollout] = OrderedDict()

    def get(self, state_fp: str, ops: list[StageOp]) -> PlannedRollout | None:
        key = (str(state_fp), ops_signature(ops))
        hit = self._store.get(key)
        if hit is not None:
            self._store.move_to_end(key)
        return hit

    def put(self, state_fp: str, ops: list[StageOp], rollout: PlannedRollout) -> None:
        key = (str(state_fp), ops_signature(ops))
        self._store[key] = rollout
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()


def plan_with_auto_bisect(
    kin: KinematicAdapter,
    ops: list[StageOp],
    cache: PlanCache | None = None,
    *,
    max_bisect_depth: int = 3,
) -> tuple[PlannedRollout, list[list[StageOp]]]:
    """Run deterministic Pass 1 dry-plan; auto-bisect only on batch-level overflow/collision."""
    if not ops:
        empty = PlannedRollout(
            ok_prefix_len=0,
            total_ops=0,
            stage_states=[],
            t0_geometries={},
            planned_steps=0,
        )
        return empty, []

    fp = kin.state_fingerprint()
    if cache is not None:
        hit = cache.get(fp, ops)
        if hit is not None:
            return hit, [list(ops)]

    rollout = kin.dry_plan(ops)
    if cache is not None and rollout.ok_prefix_len == len(ops) and not rollout.can_bisect:
        cache.put(fp, ops, rollout)

    if not rollout.can_bisect or len(ops) <= 1 or max_bisect_depth <= 0:
        return rollout, [list(ops)]

    # Deterministic balanced bisection when fusion itself exceeds chunk ticks or bimanual clash.
    mid = max(1, len(ops) // 2)
    left_ops = list(ops[:mid])
    right_ops = list(ops[mid:])
    left_rollout, left_chunks = plan_with_auto_bisect(
        kin, left_ops, cache=cache, max_bisect_depth=max_bisect_depth - 1
    )
    if left_rollout.ok_prefix_len < len(left_ops):
        # Stop at first genuine kinematic failure inside left half
        return (
            PlannedRollout(
                ok_prefix_len=left_rollout.ok_prefix_len,
                total_ops=len(ops),
                stage_states=left_rollout.stage_states,
                t0_geometries=left_rollout.t0_geometries,
                planned_steps=left_rollout.planned_steps,
                cached_plan=left_rollout.cached_plan,
                failure_reason=left_rollout.failure_reason,
                alternatives=left_rollout.alternatives,
                can_bisect=False,
                stage_tick_ranges=left_rollout.stage_tick_ranges,
            ),
            left_chunks,
        )

    return left_rollout, [*left_chunks, right_ops]
