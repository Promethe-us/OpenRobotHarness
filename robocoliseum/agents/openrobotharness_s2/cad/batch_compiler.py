"""Deterministic pre-execution action batch compiler for OpenRobotHarness Season II.

Two-layer compiler invoked automatically around every `py` cell inside `EpisodeKernelServer`:
  Layer A (`preprocess_cell_ast`): static AST pass that hoists pure `print(...)` calls
      sitting between consecutive barrier-free motion calls into `__orh_defer_print__`
      so logging a report attribute (`print(r1.ok)`) never forces a premature flush.
  Layer B (`ActionBatchCompiler`): runtime IR queue with fixed-point lowering rules
      (F1 Wait->hold_ticks, F2 Pose+Effector, F3 Same-arm chain, F4 Dual-arm parallel
      with dry-run collision fallback, F5 Dex-hand segment merge) and hard barriers on
      any observation, perception, report inspection, dry_run, or non-fusable motion.
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

import numpy as np

from .dex_control import MAX_HAND_PATH_TICKS

MAX_WAIT_MERGE_TICKS = 90
MAX_CHAIN_WAYPOINTS = 12
MAX_DUAL_WAYPOINTS = 8
MAX_CHAIN_EXPLICIT_TICKS = 150

_FUSABLE_CAD_METHODS = frozenset({
    "move_to",
    "move_chain",
    "move_both",
    "move_both_chain",
    "grip",
    "hand",
    "wait",
    "step_hand_segments",
    "step_hand_path",
})

_BARRIER_FREE_NAMES = frozenset({
    "snap",
    "state",
    "show",
    "finish",
    "input",
    "open",
})

_PURE_BUILTIN_CALLS = frozenset({
    "print",
    "bool",
    "int",
    "float",
    "str",
    "repr",
    "len",
    "round",
    "abs",
    "min",
    "max",
    "sum",
    "list",
    "tuple",
    "dict",
    "set",
    "sorted",
    "enumerate",
    "zip",
})


# ---- Layer A: Pre-execution static AST pass -------------------------------------------------


def _is_fusable_motion_expr(node: ast.AST | None) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    if (
        isinstance(fn, ast.Attribute)
        and isinstance(fn.value, ast.Name)
        and fn.value.id == "cad"
        and fn.attr in _FUSABLE_CAD_METHODS
    ):
        for kw in node.keywords:
            if kw.arg == "dry_run" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                return False
        return True
    if isinstance(fn, ast.Name) and fn.id == "wait":
        return True
    return False


def _stmt_is_fusable_motion(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Expr):
        return _is_fusable_motion_expr(stmt.value)
    if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
        return _is_fusable_motion_expr(stmt.value)
    if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        return _is_fusable_motion_expr(stmt.value)
    return False


def _is_pure_deferrable_print(stmt: ast.stmt) -> bool:
    """True if `stmt` is a bare `print(...)` free of observation/perception/mutation calls."""
    if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
        return False
    call = stmt.value
    if not (isinstance(call.func, ast.Name) and call.func.id == "print"):
        return False
    for node in ast.walk(call):
        if isinstance(node, (ast.NamedExpr, ast.Await, ast.Yield, ast.YieldFrom)):
            return False
        if isinstance(node, ast.Lambda):
            return False
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                if fn.id in _BARRIER_FREE_NAMES:
                    return False
                if fn.id not in _PURE_BUILTIN_CALLS:
                    return False
            elif isinstance(fn, ast.Attribute):
                if isinstance(fn.value, ast.Name) and fn.value.id == "cad":
                    return False
                # Only allow pure dict/str/report read helpers
                if fn.attr not in ("get", "keys", "values", "items", "to_dict", "round", "tolist", "strip", "lower", "upper", "format"):
                    return False
            else:
                return False
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return False
    return True


def _collect_load_names(call: ast.Call) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for arg in list(call.args) + [kw.value for kw in call.keywords]:
        for node in ast.walk(arg):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                nm = node.id
                if nm in _PURE_BUILTIN_CALLS or nm == "cad":
                    continue
                if nm not in seen:
                    seen.add(nm)
                    names.append(nm)
    return names


def _build_deferred_print_stmt(stmt: ast.Expr) -> ast.Expr:
    call = stmt.value
    assert isinstance(call, ast.Call)
    bound_names = _collect_load_names(call)
    defaults = [ast.Name(id=nm, ctx=ast.Load()) for nm in bound_names]
    lam_args = ast.arguments(
        posonlyargs=[],
        args=[ast.arg(arg=nm) for nm in bound_names],
        vararg=None,
        kwonlyargs=[],
        kw_defaults=[],
        kwarg=None,
        defaults=defaults,
    )
    lam = ast.Lambda(args=lam_args, body=call)
    wrapped = ast.Expr(
        value=ast.Call(
            func=ast.Name(id="__orh_defer_print__", ctx=ast.Load()),
            args=[lam],
            keywords=[],
        )
    )
    return ast.copy_location(wrapped, stmt)


def _stmt_is_hard_barrier(stmt: ast.stmt) -> bool:
    if isinstance(stmt, (ast.If, ast.While, ast.For, ast.AsyncFor, ast.With, ast.AsyncWith, ast.Try, ast.Assert, ast.Return, ast.Raise, ast.Break, ast.Continue, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return True
    for node in ast.walk(stmt):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in _BARRIER_FREE_NAMES:
                return True
            if (
                isinstance(fn, ast.Attribute)
                and isinstance(fn.value, ast.Name)
                and fn.value.id == "cad"
                and fn.attr not in _FUSABLE_CAD_METHODS
            ):
                return True
    return False


class _PrintHoistTransformer(ast.NodeTransformer):
    def _rewrite_body(self, body: list[ast.stmt]) -> list[ast.stmt]:
        # First recurse into nested compound statements
        out = [self.visit(st) for st in body]
        n = len(out)
        result: list[ast.stmt] = []
        seen_motion = False
        for idx, stmt in enumerate(out):
            if _stmt_is_fusable_motion(stmt):
                seen_motion = True
                result.append(stmt)
                continue
            if seen_motion and _is_pure_deferrable_print(stmt):
                # Only hoist if another fusable motion follows before any hard barrier
                has_later_motion = False
                for j in range(idx + 1, n):
                    nxt = out[j]
                    if _stmt_is_fusable_motion(nxt):
                        has_later_motion = True
                        break
                    if _is_pure_deferrable_print(nxt):
                        continue
                    if _stmt_is_hard_barrier(nxt):
                        break
                if has_later_motion:
                    assert isinstance(stmt, ast.Expr)
                    result.append(_build_deferred_print_stmt(stmt))
                    continue
            if _stmt_is_hard_barrier(stmt):
                seen_motion = False
            result.append(stmt)
        return result

    def visit_Module(self, node: ast.Module) -> ast.Module:
        node.body = self._rewrite_body(node.body)
        return node

    def visit_For(self, node: ast.For) -> ast.For:
        node.body = self._rewrite_body(node.body)
        node.orelse = self._rewrite_body(node.orelse)
        return node

    def visit_If(self, node: ast.If) -> ast.If:
        node.body = self._rewrite_body(node.body)
        node.orelse = self._rewrite_body(node.orelse)
        return node

    def visit_With(self, node: ast.With) -> ast.With:
        node.body = self._rewrite_body(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        node.body = self._rewrite_body(node.body)
        return node


def preprocess_cell_ast(code: str) -> str:
    """Apply safe pre-execution AST rewrites; return original source on syntax error."""
    if not code or "print(" not in code:
        return code
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    tx = _PrintHoistTransformer()
    new_tree = tx.visit(tree)
    ast.fix_missing_locations(new_tree)
    try:
        return ast.unparse(new_tree)
    except Exception:
        return code


# ---- Layer B: Runtime IR Queue & Fixed-Rule Lowering ----------------------------------------


@dataclass
class BatchOp:
    op_id: int
    kind: str  # single_arm | dual_arm | effector | wait | dex_segments | dex_path
    kwargs: dict[str, Any]
    post_hook: Callable[[Any], Any] | None = None
    source_ids: list[int] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.source_ids:
            self.source_ids = [self.op_id]


class DeferredActReport:
    """Lazy proxy returned by buffered motion calls; flushes compiler on any inspection."""

    __slots__ = ("_compiler", "_op_id", "_resolved")

    def __init__(self, compiler: "ActionBatchCompiler", op_id: int) -> None:
        object.__setattr__(self, "_compiler", compiler)
        object.__setattr__(self, "_op_id", op_id)
        object.__setattr__(self, "_resolved", None)

    def _materialize(self) -> Any:
        resolved = object.__getattribute__(self, "_resolved")
        if resolved is None:
            compiler: ActionBatchCompiler = object.__getattribute__(self, "_compiler")
            compiler.flush()
            resolved = object.__getattribute__(self, "_resolved")
        if resolved is None:
            raise RuntimeError("DeferredActReport was not materialized after batch flush")
        return resolved

    def _set_resolved(self, report: Any) -> None:
        object.__setattr__(self, "_resolved", report)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._materialize(), name)

    def __bool__(self) -> bool:
        return bool(self._materialize())

    def __repr__(self) -> str:
        return repr(self._materialize())

    def __str__(self) -> str:
        return str(self._materialize())

    def __dir__(self) -> list[str]:
        return dir(self._materialize())

    def to_dict(self) -> dict[str, Any]:
        return self._materialize().to_dict()


def _wp_has_effector(wp: dict[str, Any]) -> bool:
    return any(wp.get(k) is not None for k in ("grip", "hand", "gap_m"))


def _wp_explicit_ticks(wp: dict[str, Any]) -> int:
    s = wp.get("steps")
    h = wp.get("hold_ticks")
    return (int(s) if s is not None else 0) + (int(h) if h is not None else 0)


def _norm_move_to_wp(kwargs: dict[str, Any]) -> dict[str, Any]:
    raw_tgt = kwargs.get("xyz_or_T")
    if isinstance(raw_tgt, dict):
        wp = deepcopy(raw_tgt)
    elif isinstance(raw_tgt, np.ndarray) and raw_tgt.shape == (4, 4):
        wp = {"T": raw_tgt.copy()}
    else:
        wp = {"xyz": deepcopy(raw_tgt)}
    for k in (
        "grip",
        "hand",
        "gap_m",
        "steps",
        "yaw_rad",
        "pitch_rad",
        "approach",
        "free_roll",
        "align_axis",
        "frame",
        "linear",
        "dynamic",
        "speed_scale",
    ):
        v = kwargs.get(k)
        if v is not None and k not in wp:
            wp[k] = v.copy() if isinstance(v, np.ndarray) else deepcopy(v)
    return wp


def _norm_single_waypoints(op: BatchOp) -> list[dict[str, Any]]:
    raw_wps = op.kwargs["waypoints"]
    base_frame = op.kwargs.get("frame", "grasp")
    base_app = op.kwargs.get("approach", "auto")
    base_free = op.kwargs.get("free_roll", False)
    base_yaw = op.kwargs.get("yaw_rad")
    base_pitch = op.kwargs.get("pitch_rad")
    base_align = op.kwargs.get("align_axis")
    base_dyn = op.kwargs.get("dynamic", False)
    base_spd = op.kwargs.get("speed_scale")
    out: list[dict[str, Any]] = []
    for raw in raw_wps:
        wd = deepcopy(raw) if isinstance(raw, dict) else {"xyz": deepcopy(raw)}
        if "frame" not in wd and base_frame is not None:
            wd["frame"] = base_frame
        if "approach" not in wd and base_app is not None:
            wd["approach"] = base_app
        if "free_roll" not in wd and base_free:
            wd["free_roll"] = base_free
        if "yaw_rad" not in wd and base_yaw is not None:
            wd["yaw_rad"] = base_yaw
        if "pitch_rad" not in wd and base_pitch is not None:
            wd["pitch_rad"] = base_pitch
        if "align_axis" not in wd and base_align is not None:
            wd["align_axis"] = base_align
        if "dynamic" not in wd and base_dyn:
            wd["dynamic"] = base_dyn
        if "speed_scale" not in wd and base_spd is not None:
            wd["speed_scale"] = base_spd
        out.append(wd)
    # Attach chain-level grip/hand onto last waypoint if unset
    if out and not _wp_has_effector(out[-1]):
        for k in ("grip", "hand", "gap_m"):
            if op.kwargs.get(k) is not None:
                out[-1][k] = op.kwargs[k]
    return out


def _single_to_dual_wp(arm: str, wp: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not wp.get("hold_current"):
        tgt = wp.get("T") if "T" in wp else wp.get("xyz")
        if tgt is not None:
            tgt_entry: dict[str, Any] = {"T": tgt} if "T" in wp else {"xyz": tgt}
            for k in ("frame", "yaw_rad", "pitch_rad", "approach", "free_roll", "align_axis", "linear"):
                if wp.get(k) is not None:
                    tgt_entry[k] = wp[k]
            out[arm] = tgt_entry
    for k_src, k_dst in (("grip", f"{arm}_grip"), ("hand", f"{arm}_hand"), ("gap_m", f"{arm}_gap_m")):
        if wp.get(k_src) is not None:
            out[k_dst] = wp[k_src]
    for k in ("steps", "hold_ticks", "speed_scale", "linear", "dynamic"):
        if wp.get(k) is not None:
            out[k] = wp[k]
    return out


def _merge_dual_wp_lists(arm_a: str, wps_a: list[dict[str, Any]], arm_b: str, wps_b: list[dict[str, Any]]) -> list[dict[str, Any]]:
    n = max(len(wps_a), len(wps_b))
    merged: list[dict[str, Any]] = []
    for i in range(n):
        d: dict[str, Any] = {}
        da = _single_to_dual_wp(arm_a, wps_a[i]) if i < len(wps_a) else {}
        db = _single_to_dual_wp(arm_b, wps_b[i]) if i < len(wps_b) else {}
        d.update(da)
        for k, v in db.items():
            if k == "steps":
                d[k] = max(int(d.get(k, 0)), int(v))
            elif k == "hold_ticks":
                d[k] = max(int(d.get(k, 0)), int(v))
            elif k == "speed_scale":
                d[k] = min(float(d.get(k, v)), float(v))
            elif k == "linear":
                d[k] = bool(d.get(k, False)) or bool(v)
            elif k == "dynamic":
                d[k] = bool(d.get(k, False)) or bool(v)
            else:
                d[k] = v
        merged.append(d)
    return merged


def _effector_dict(op: BatchOp) -> dict[str, Any]:
    d: dict[str, Any] = {}
    for k in ("grip", "hand", "gap_m"):
        if op.kwargs.get(k) is not None:
            d[k] = op.kwargs[k]
    return d


def _estimate_dex_ticks(segments: list[dict[str, Any]]) -> int:
    total = 0
    for sg in segments:
        total += max(0, int(sg.get("steps") or 0))
        total += max(0, int(sg.get("hold_ticks") or 0))
    return total


def _can_fuse_portal(op1: BatchOp, op2: BatchOp, *, has_obstacles: bool = False) -> bool:
    if not has_obstacles:
        return True
    return (not bool(op1.kwargs.get("portal_explicit", False))) and (not bool(op2.kwargs.get("portal_explicit", False)))


def _clone_op(op: BatchOp) -> BatchOp:
    """Copy a BatchOp's pure data without deepcopying bound method `post_hook` (may hold SSLContext)."""
    return BatchOp(
        op_id=op.op_id,
        kind=op.kind,
        kwargs={k: (deepcopy(v) if k != "_fallback_ops" else [_clone_op(x) for x in v]) for k, v in op.kwargs.items()},
        post_hook=op.post_hook,
        source_ids=list(op.source_ids),
        rules=list(op.rules),
    )


def _fuse_pair(a: BatchOp, b: BatchOp, max_ticks: int, *, has_obstacles: bool = False) -> BatchOp | None:
    """Apply fixed-point lowering rules F1..F5 to adjacent IR ops; return merged op or None."""
    # Rule F1: Motion + Wait -> hold_ticks
    if b.kind == "wait":
        w_steps = max(0, min(MAX_WAIT_MERGE_TICKS, int(b.kwargs.get("steps", 15))))
        if a.kind == "single_arm" and a.kwargs["waypoints"]:
            out = _clone_op(a)
            last = out.kwargs["waypoints"][-1]
            if not isinstance(last, dict):
                last = {"xyz": last}
                out.kwargs["waypoints"][-1] = last
            last["hold_ticks"] = int(last.get("hold_ticks", 0)) + w_steps
            out.source_ids = a.source_ids + b.source_ids
            out.rules = a.rules + b.rules + ["F1:wait_to_hold"]
            return out
        if a.kind == "dual_arm" and a.kwargs["waypoints"]:
            out = _clone_op(a)
            last = out.kwargs["waypoints"][-1]
            last["hold_ticks"] = int(last.get("hold_ticks", 0)) + w_steps
            out.source_ids = a.source_ids + b.source_ids
            out.rules = a.rules + b.rules + ["F1:wait_to_hold"]
            return out
        if a.kind == "dex_segments":
            segs = deepcopy(a.kwargs["segments"])
            if _estimate_dex_ticks(segs) + w_steps <= max_ticks:
                segs[-1]["hold_ticks"] = int(segs[-1].get("hold_ticks", 0)) + w_steps
                out = BatchOp(
                    op_id=a.op_id,
                    kind="dex_segments",
                    kwargs={**deepcopy(a.kwargs), "segments": segs},
                    post_hook=a.post_hook,
                    source_ids=a.source_ids + b.source_ids,
                    rules=a.rules + b.rules + ["F1:dex_wait_to_hold"],
                )
                return out
        return None

    # Rule F2: SingleArmWaypoints + Effector (same arm)
    if a.kind == "single_arm" and b.kind == "effector" and a.kwargs["arm"] == b.kwargs["arm"]:
        eff = _effector_dict(b)
        if not eff or b.kwargs.get("steps") not in (None, 12, 14):
            # Preserve explicit custom-duration effector calls unless standard
            if b.kwargs.get("steps") is not None and int(b.kwargs["steps"]) > 30:
                return None
        wps = _norm_single_waypoints(a)
        if not wps or len(wps) >= MAX_CHAIN_WAYPOINTS:
            return None
        if not _wp_has_effector(wps[-1]):
            wps[-1].update(eff)
        else:
            wps.append({"hold_current": True, **eff})
        out = BatchOp(
            op_id=a.op_id,
            kind="single_arm",
            kwargs={
                **{k: deepcopy(v) for k, v in a.kwargs.items() if k not in ("grip", "hand", "gap_m", "waypoints")},
                "waypoints": wps,
                "portal": False,
                "capture_history": True if a.kwargs.get("capture_history") is None else a.kwargs["capture_history"],
            },
            post_hook=a.post_hook or b.post_hook,
            source_ids=a.source_ids + b.source_ids,
            rules=a.rules + b.rules + ["F2:pose_plus_effector"],
        )
        return out

    # Rule F2b: Effector + SingleArmWaypoints (same arm)
    if a.kind == "effector" and b.kind == "single_arm" and a.kwargs["arm"] == b.kwargs["arm"]:
        if b.kwargs.get("measured_start"):
            return None
        eff = _effector_dict(a)
        if not eff:
            return None
        wps = _norm_single_waypoints(b)
        if not wps or len(wps) + 1 > MAX_CHAIN_WAYPOINTS:
            return None
        new_wps = [{"hold_current": True, **eff}, *wps]
        out = BatchOp(
            op_id=a.op_id,
            kind="single_arm",
            kwargs={
                **{k: deepcopy(v) for k, v in b.kwargs.items() if k not in ("grip", "hand", "gap_m", "waypoints")},
                "waypoints": new_wps,
                "portal": False,
                "capture_history": True if b.kwargs.get("capture_history") is None else b.kwargs["capture_history"],
            },
            post_hook=b.post_hook or a.post_hook,
            source_ids=a.source_ids + b.source_ids,
            rules=a.rules + b.rules + ["F2:effector_plus_pose"],
        )
        return out

    # Rule F3: Same-arm sequential chain fusion
    if a.kind == "single_arm" and b.kind == "single_arm" and a.kwargs["arm"] == b.kwargs["arm"]:
        if a.kwargs.get("dynamic") or b.kwargs.get("dynamic"):
            return None
        if b.kwargs.get("measured_start"):
            return None
        if not _can_fuse_portal(a, b, has_obstacles=has_obstacles):
            return None
        wps_a = _norm_single_waypoints(a)
        wps_b = _norm_single_waypoints(b)
        if any(w.get("dynamic") for w in wps_a + wps_b):
            return None
        if len(wps_a) + len(wps_b) > MAX_CHAIN_WAYPOINTS:
            return None
        if sum(_wp_explicit_ticks(w) for w in wps_a + wps_b) > MAX_CHAIN_EXPLICIT_TICKS:
            return None
        merged_mc = a.kwargs.get("min_clearance_m")
        if b.kwargs.get("min_clearance_m") is not None:
            merged_mc = (
                b.kwargs["min_clearance_m"]
                if merged_mc is None
                else min(float(merged_mc), float(b.kwargs["min_clearance_m"]))
            )
        out = BatchOp(
            op_id=a.op_id,
            kind="single_arm",
            kwargs={
                "arm": a.kwargs["arm"],
                "waypoints": wps_a + wps_b,
                "gentle": bool(a.kwargs.get("gentle")) or bool(b.kwargs.get("gentle")),
                "dynamic": False,
                "portal": False,
                "min_clearance_m": merged_mc,
                "capture_views": bool(a.kwargs.get("capture_views", True)) or bool(b.kwargs.get("capture_views", True)),
                "capture_history": True,
                "raise_on_fault": bool(a.kwargs.get("raise_on_fault")) or bool(b.kwargs.get("raise_on_fault")),
                "measured_start": bool(a.kwargs.get("measured_start", False)),
            },
            post_hook=b.post_hook or a.post_hook,
            source_ids=a.source_ids + b.source_ids,
            rules=a.rules + b.rules + ["F3:same_arm_chain"],
        )
        return out

    # Rule F4: Independent dual-arm parallel fusion (with safe dry-run fallback at execution time)
    if a.kind == "single_arm" and b.kind == "single_arm" and a.kwargs["arm"] != b.kwargs["arm"]:
        if a.kwargs.get("dynamic") or b.kwargs.get("dynamic"):
            return None
        if a.kwargs.get("measured_start") or b.kwargs.get("measured_start"):
            return None
        if not _can_fuse_portal(a, b, has_obstacles=has_obstacles):
            return None
        wps_a = _norm_single_waypoints(a)
        wps_b = _norm_single_waypoints(b)
        if any(w.get("dynamic") for w in wps_a + wps_b):
            return None
        if max(len(wps_a), len(wps_b)) > MAX_DUAL_WAYPOINTS:
            return None
        merged_wps = _merge_dual_wp_lists(a.kwargs["arm"], wps_a, b.kwargs["arm"], wps_b)
        merged_mc = a.kwargs.get("min_clearance_m")
        if b.kwargs.get("min_clearance_m") is not None:
            merged_mc = (
                b.kwargs["min_clearance_m"]
                if merged_mc is None
                else min(float(merged_mc), float(b.kwargs["min_clearance_m"]))
            )
        out = BatchOp(
            op_id=a.op_id,
            kind="dual_arm",
            kwargs={
                "waypoints": merged_wps,
                "gentle": bool(a.kwargs.get("gentle")) or bool(b.kwargs.get("gentle")),
                "dynamic": False,
                "min_clearance_m": merged_mc,
                "capture_views": bool(a.kwargs.get("capture_views", True)) or bool(b.kwargs.get("capture_views", True)),
                "capture_history": True,
                "raise_on_fault": bool(a.kwargs.get("raise_on_fault")) or bool(b.kwargs.get("raise_on_fault")),
                "_fallback_ops": [_clone_op(a), _clone_op(b)],
            },
            post_hook=b.post_hook or a.post_hook,
            source_ids=a.source_ids + b.source_ids,
            rules=a.rules + b.rules + ["F4:dual_arm_parallel"],
        )
        return out

    # Rule F5: Dexterous hand segment fusion
    if a.kind == "dex_segments" and b.kind == "dex_segments":
        if (
            a.kwargs.get("frame", "grasp") != b.kwargs.get("frame", "grasp")
            or a.kwargs.get("approach", "auto") != b.kwargs.get("approach", "auto")
            or bool(a.kwargs.get("free_roll", False)) != bool(b.kwargs.get("free_roll", False))
            or a.kwargs.get("min_clearance_m") != b.kwargs.get("min_clearance_m")
            or a.kwargs.get("pad_pairs") != b.kwargs.get("pad_pairs")
        ):
            return None
        segs_m = deepcopy(a.kwargs["segments"]) + deepcopy(b.kwargs["segments"])
        if _estimate_dex_ticks(segs_m) > max_ticks:
            return None
        return BatchOp(
            op_id=a.op_id,
            kind="dex_segments",
            kwargs={**deepcopy(a.kwargs), "segments": segs_m, "capture_history": True},
            post_hook=b.post_hook or a.post_hook,
            source_ids=a.source_ids + b.source_ids,
            rules=a.rules + b.rules + ["F5:dex_segments_merge"],
        )

    if a.kind == "dex_segments" and b.kind == "effector" and b.kwargs.get("hand") is not None:
        arm_b = b.kwargs["arm"]
        seg_new: dict[str, Any] = {f"{arm_b}_hand": deepcopy(b.kwargs["hand"])}
        if b.kwargs.get("steps") is not None:
            seg_new["steps"] = int(b.kwargs["steps"])
        segs_m = deepcopy(a.kwargs["segments"]) + [seg_new]
        if _estimate_dex_ticks(segs_m) > max_ticks:
            return None
        return BatchOp(
            op_id=a.op_id,
            kind="dex_segments",
            kwargs={**deepcopy(a.kwargs), "segments": segs_m, "capture_history": True},
            post_hook=b.post_hook or a.post_hook,
            source_ids=a.source_ids + b.source_ids,
            rules=a.rules + b.rules + ["F5:dex_plus_hand"],
        )

    return None


def compile_ops(
    ops: list[BatchOp],
    *,
    max_ticks: int = MAX_HAND_PATH_TICKS,
    has_obstacles: bool = False,
) -> list[BatchOp]:
    """Fixed-point deterministic lowering of buffered motion IR ops."""
    if len(ops) <= 1:
        return list(ops)
    cur = list(ops)
    changed = True
    while changed and len(cur) > 1:
        changed = False
        nxt: list[BatchOp] = []
        i = 0
        while i < len(cur):
            if i + 1 < len(cur):
                merged = _fuse_pair(cur[i], cur[i + 1], max_ticks, has_obstacles=has_obstacles)
                if merged is not None:
                    nxt.append(merged)
                    i += 2
                    changed = True
                    continue
            nxt.append(cur[i])
            i += 1
        cur = nxt
    return cur


class ActionBatchCompiler:
    """Episode-scoped runtime IR queue compiling sequential motion calls into minimal dispatches."""

    def __init__(self, ctx: Any, *, enabled: bool = True) -> None:
        self.ctx = ctx
        self.enabled = bool(enabled)
        self._depth = 0
        self._flushing = False
        self._next_id = 1
        self._queue: list[BatchOp] = []
        self._proxies: dict[int, DeferredActReport] = {}
        self._deferred_prints: list[tuple[int, Callable[[], Any]]] = []

    @property
    def active(self) -> bool:
        return self.enabled and self._depth > 0 and not self._flushing

    def set_enabled(self, enabled: bool) -> dict[str, Any]:
        if self._queue:
            self.flush()
        prev = self.enabled
        self.enabled = bool(enabled)
        return {"ok": True, "prev_enabled": prev, "enabled": self.enabled}

    @contextmanager
    def cell_scope(self) -> Iterator[None]:
        self._depth += 1
        try:
            yield
        except BaseException:
            # Discard unexecuted buffered ops on error so partial failing code never dispatches.
            self._queue.clear()
            self._proxies.clear()
            self._deferred_prints.clear()
            raise
        else:
            if self._depth == 1:
                self.flush()
        finally:
            self._depth = max(0, self._depth - 1)

    def defer_print(self, fn: Callable[[], Any]) -> None:
        if self._queue:
            self._deferred_prints.append((self._queue[-1].op_id, fn))
        else:
            fn()

    def _enqueue(self, kind: str, kwargs: dict[str, Any], *, post_hook: Callable[[Any], Any] | None = None) -> DeferredActReport:
        op_id = self._next_id
        self._next_id += 1
        op = BatchOp(op_id=op_id, kind=kind, kwargs=kwargs, post_hook=post_hook)
        proxy = DeferredActReport(self, op_id)
        self._queue.append(op)
        self._proxies[op_id] = proxy
        return proxy

    def enqueue_move_to(
        self,
        arm: str,
        xyz_or_T: Any,
        *,
        post_hook: Callable[[Any], Any] | None = None,
        portal_explicit: bool = False,
        **kwargs: Any,
    ) -> DeferredActReport:
        wp = _norm_move_to_wp({"xyz_or_T": xyz_or_T, **kwargs})
        op_kwargs: dict[str, Any] = {
            "arm": arm,
            "waypoints": [wp],
            "gentle": bool(kwargs.get("gentle", False)),
            "dynamic": bool(kwargs.get("dynamic", False)),
            "portal": bool(kwargs.get("portal", True)),
            "portal_explicit": bool(portal_explicit),
            "from_move_to": True,
            "min_clearance_m": kwargs.get("min_clearance_m"),
            "capture_views": bool(kwargs.get("capture_views", True)),
            "capture_history": kwargs.get("capture_history"),
            "raise_on_fault": bool(kwargs.get("raise_on_fault", False)),
            "measured_start": False,
        }
        return self._enqueue("single_arm", op_kwargs, post_hook=post_hook)

    def enqueue_move_chain(
        self,
        arm: str,
        waypoints: list[Any],
        *,
        post_hook: Callable[[Any], Any] | None = None,
        **kwargs: Any,
    ) -> DeferredActReport:
        op_kwargs: dict[str, Any] = {"arm": arm, "waypoints": deepcopy(list(waypoints or [])), "portal": False, **deepcopy(kwargs)}
        return self._enqueue("single_arm", op_kwargs, post_hook=post_hook)

    def enqueue_move_both(self, left: Any = None, right: Any = None, **kwargs: Any) -> DeferredActReport:
        wp: dict[str, Any] = {}
        if left is not None:
            wp["left"] = deepcopy(left)
        if right is not None:
            wp["right"] = deepcopy(right)
        for k_src, k_dst in (
            ("left_grip", "left_grip"),
            ("right_grip", "right_grip"),
            ("left_hand", "left_hand"),
            ("right_hand", "right_hand"),
            ("grip", "grip"),
            ("left_gap_m", "left_gap_m"),
            ("right_gap_m", "right_gap_m"),
            ("left_yaw_rad", "left_yaw_rad"),
            ("right_yaw_rad", "right_yaw_rad"),
            ("left_pitch_rad", "left_pitch_rad"),
            ("right_pitch_rad", "right_pitch_rad"),
            ("pitch_rad", "pitch_rad"),
            ("left_frame", "left_frame"),
            ("right_frame", "right_frame"),
            ("steps", "steps"),
            ("hold_ticks", "hold_ticks"),
            ("linear", "linear"),
            ("speed_scale", "speed_scale"),
            ("dynamic", "dynamic"),
        ):
            if kwargs.get(k_src) is not None:
                wp[k_dst] = deepcopy(kwargs[k_src])
        chain_kw = {
            k: deepcopy(kwargs[k])
            for k in ("approach", "free_roll", "frame", "gentle", "dynamic", "speed_scale", "capture_views", "capture_history", "min_clearance_m", "maintain_squeeze", "raise_on_fault")
            if k in kwargs
        }
        return self._enqueue("dual_arm", {"waypoints": [wp], **chain_kw})

    def enqueue_move_both_chain(self, waypoints: list[dict[str, Any]], **kwargs: Any) -> DeferredActReport:
        return self._enqueue("dual_arm", {"waypoints": deepcopy(list(waypoints or [])), **deepcopy(kwargs)})

    def enqueue_effector(self, arm: str, **kwargs: Any) -> DeferredActReport:
        return self._enqueue("effector", {"arm": arm, **deepcopy(kwargs)})

    def enqueue_wait(self, steps: int = 15, **kwargs: Any) -> DeferredActReport:
        return self._enqueue("wait", {"steps": int(steps), **deepcopy(kwargs)})

    def enqueue_dex_segments(self, seq: int, segments: list[dict[str, Any]], **kwargs: Any) -> DeferredActReport:
        return self._enqueue("dex_segments", {"seq": int(seq), "segments": deepcopy(list(segments or [])), **deepcopy(kwargs)})

    def enqueue_dex_path(self, seq: int, **kwargs: Any) -> DeferredActReport:
        return self._enqueue("dex_path", {"seq": int(seq), **deepcopy(kwargs)})

    def _exec_single_op(self, op: BatchOp) -> tuple[Any, int]:
        act = self.ctx.act
        kw = dict(op.kwargs)
        if op.kind == "single_arm":
            arm = kw.pop("arm")
            wps = kw.pop("waypoints")
            portal = bool(kw.pop("portal", False))
            kw.pop("portal_explicit", None)
            from_move_to = bool(kw.pop("from_move_to", False))
            measured_start = bool(kw.pop("measured_start", False))
            if (
                from_move_to
                and len(op.source_ids) == 1
                and len(wps) == 1
                and isinstance(wps[0], dict)
                and not wps[0].get("hold_current")
                and wps[0].get("hold_ticks") is None
            ):
                wp0 = dict(wps[0])
                tgt = wp0.pop("T", wp0.pop("xyz", None))
                move_kw: dict[str, Any] = {
                    "portal": portal,
                    "gentle": kw.get("gentle", False),
                    "dynamic": kw.get("dynamic", False),
                    "min_clearance_m": kw.get("min_clearance_m"),
                    "capture_views": kw.get("capture_views", True),
                    "capture_history": kw.get("capture_history"),
                    "raise_on_fault": kw.get("raise_on_fault", False),
                }
                for mk in ("grip", "hand", "gap_m", "steps", "yaw_rad", "pitch_rad", "approach", "free_roll", "align_axis", "frame", "linear", "speed_scale"):
                    if mk in wp0:
                        move_kw[mk] = wp0[mk]
                rep = act.move_to(arm, tgt, **move_kw)
            else:
                chain_kw = {k: v for k, v in kw.items() if k in (
                    "grip", "hand", "yaw_rad", "pitch_rad", "approach", "free_roll", "align_axis",
                    "frame", "gentle", "dynamic", "speed_scale", "capture_views", "capture_history",
                    "min_clearance_m", "raise_on_fault",
                )}
                chain_kw["measured_start"] = measured_start
                rep = act.move_chain(arm, wps, **chain_kw)
            return (op.post_hook(rep) if op.post_hook is not None else rep), 1

        if op.kind == "dual_arm":
            fallback_ops: list[BatchOp] | None = kw.pop("_fallback_ops", None)
            if fallback_ops:
                dry_kw = {k: v for k, v in kw.items() if k != "raise_on_fault"}
                dry_rep = act.move_both_chain(**dry_kw, dry_run=True)
                if not getattr(dry_rep, "ok", False):
                    # Safe fallback to original sequential single-arm ops
                    reps = []
                    n_disp = 0
                    for fop in fallback_ops:
                        r_f, d_f = self._exec_single_op(fop)
                        reps.append((fop, r_f))
                        n_disp += d_f
                        if not getattr(r_f, "ok", True):
                            break
                    for fop, r_f in reps:
                        for sid in fop.source_ids:
                            prx = self._proxies.get(sid)
                            if prx is not None:
                                prx._set_resolved(r_f)
                    if reps:
                        reps[-1][1].extra.setdefault("batch_compile_fallback", str(getattr(dry_rep, "reason", "dual_dry_run_failed")))
                    return (reps[-1][1] if reps else dry_rep), n_disp
            rep = act.move_both_chain(**kw)
            return (op.post_hook(rep) if op.post_hook is not None else rep), 1

        if op.kind == "effector":
            arm = kw.pop("arm")
            if "hand" in kw and kw.get("grip") is None and kw.get("gap_m") is None and len(kw) <= 3:
                return act.hand(arm, kw.pop("hand"), **kw), 1
            val = kw.pop("grip", None)
            return act.grip(arm, val=val, **kw), 1

        if op.kind == "wait":
            return act.wait(**kw), 1

        if op.kind == "dex_segments":
            seq = kw.pop("seq")
            segs = kw.pop("segments")
            return act.step_hand_segments(seq, segs, **kw), 1

        if op.kind == "dex_path":
            seq = kw.pop("seq")
            return act.step_hand_path(seq, **kw), 1

        raise ValueError(f"Unknown BatchOp kind {op.kind!r}")

    def flush(self) -> None:
        if not self._queue or self._flushing:
            return
        self._flushing = True
        ops = list(self._queue)
        prints = list(self._deferred_prints)
        proxies = dict(self._proxies)
        self._queue.clear()
        self._deferred_prints.clear()
        self._proxies.clear()
        try:
            max_ticks = int(MAX_HAND_PATH_TICKS)
            if self.ctx.robot.cfg_spec.is_dex_hand:
                try:
                    max_ticks = int(self.ctx.act.hand_state(_record=False).get("max_ticks") or MAX_HAND_PATH_TICKS)
                except Exception:
                    max_ticks = int(MAX_HAND_PATH_TICKS)
            ws_field = getattr(self.ctx, "workspace_field", None)
            has_obs = bool(ws_field is not None and ws_field.has_obstacles())
            compiled = compile_ops(ops, max_ticks=max_ticks, has_obstacles=has_obs)
            ops_in = len(ops)
            dispatches_out = len(compiled)
            all_rules: list[str] = []
            for cop in compiled:
                all_rules.extend(cop.rules)
            # Re-bind proxies temporarily in case fallback writes directly
            self._proxies = proxies
            last_rep: Any = None
            executed_results: list[tuple[BatchOp, Any]] = []
            remaining_prints = list(prints)
            actual_dispatches = 0
            for cop in compiled:
                rep, n_disp = self._exec_single_op(cop)
                last_rep = rep
                actual_dispatches += int(n_disp)
                executed_results.append((cop, rep))
                for sid in cop.source_ids:
                    prx = proxies.get(sid)
                    if prx is not None and object.__getattribute__(prx, "_resolved") is None:
                        prx._set_resolved(rep)
                # Run deferred prints attached to this compiled op immediately in exact order
                src_set = set(cop.source_ids)
                still_pending: list[tuple[int, Callable[[], Any]]] = []
                for after_id, pf in remaining_prints:
                    if after_id in src_set:
                        pf()
                    else:
                        still_pending.append((after_id, pf))
                remaining_prints = still_pending
            if actual_dispatches < ops_in:
                for cop, rep in executed_results:
                    if hasattr(rep, "extra") and isinstance(rep.extra, dict):
                        rep.extra["batch_compiled"] = {
                            "ops_in": ops_in,
                            "dispatches_out": actual_dispatches,
                            "rules": list(cop.rules or all_rules),
                        }
                rec = getattr(self.ctx, "rec", None)
                if rec is not None and hasattr(rec, "append_trace"):
                    rec.append_trace(
                        {
                            "event": "batch_compile",
                            "ops_in": ops_in,
                            "dispatches_out": actual_dispatches,
                            "rules": all_rules,
                            "dispatches_after": int(getattr(last_rep, "dispatches", 0) or 0),
                        }
                    )
            for _, pf in remaining_prints:
                pf()
        finally:
            self._proxies.clear()
            self._flushing = False
