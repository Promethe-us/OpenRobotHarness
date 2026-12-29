"""Main orchestrator for the embodiment- and method-agnostic speculative robot compiler."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import sys
from typing import Any, Callable, Iterator

import numpy as np

from .contracts import (
    ActionHostAdapter,
    CameraRigAdapter,
    CommitDecision,
    CommitReceipt,
    CommitResult,
    DecisionModelClient,
    PlannedRollout,
    SourceSpan,
    SpeculativeStop,
    StageOp,
)
from .ir_passes import PlanCache, annotate_intents_and_contact, plan_with_auto_bisect
from .prefix_policy import DeadlockTracker, PrefixPolicyConfig, select_commit_prefix
from .zoom_renderer import ZoomRendererConfig, render_conflict_card, render_multi_view_zoom


@dataclass
class CompilerConfig:
    enabled: bool = True
    enable_decision_pass: bool = False
    policy: PrefixPolicyConfig = field(default_factory=PrefixPolicyConfig)
    renderer: ZoomRendererConfig = field(default_factory=ZoomRendererConfig)
    plan_cache_size: int = 32
    raise_on_truncate_mid_cell: bool = False
    verify_min_stages: int = 1
    verify_min_displacement_m: float = 0.0


class SpeculativeDeferredReport:
    """Lazy proxy returned by buffered stage calls; flushes compiler when inspected."""

    __slots__ = ("_compiler", "_op_id", "_resolved")

    def __init__(self, compiler: "SpeculativeRobotCompiler", op_id: int) -> None:
        object.__setattr__(self, "_compiler", compiler)
        object.__setattr__(self, "_op_id", op_id)
        object.__setattr__(self, "_resolved", None)

    def _materialize(self) -> Any:
        resolved = object.__getattribute__(self, "_resolved")
        if resolved is None:
            compiler: SpeculativeRobotCompiler = object.__getattribute__(self, "_compiler")
            compiler.flush()
            resolved = object.__getattribute__(self, "_resolved")
        if resolved is None:
            raise RuntimeError("Stage was truncated before execution")
        return resolved

    def _set_resolved(self, val: Any) -> None:
        object.__setattr__(self, "_resolved", val)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._materialize(), name)

    def __bool__(self) -> bool:
        return bool(self._materialize())

    def __repr__(self) -> str:
        return repr(self._materialize())


def _infer_caller_span(default_snippet: str) -> tuple[int, int, str]:
    """Walk stack frames to recover `<py>` cell line number when AST span is absent."""
    fallback: tuple[int, int, str] | None = None
    try:
        frame = sys._getframe(1)
        while frame is not None:
            fn = str(frame.f_code.co_filename or "")
            if fn in ("<py>", "<cell>", "<string>"):
                ln = int(frame.f_lineno or 0)
                return (ln, ln, default_snippet)
            norm = fn.replace("\\", "/")
            if (
                fallback is None
                and "robot_compiler/" not in norm
                and "openrobotharness_s2/cad/" not in norm
            ):
                ln = int(frame.f_lineno or 0)
                if ln > 0:
                    fallback = (ln, ln, default_snippet)
            frame = frame.f_back
    except Exception:
        pass
    return fallback if fallback is not None else (0, 0, default_snippet)


def _rollout_displacement_m(rollout: PlannedRollout, count: int) -> float:
    """Compute cumulative 3D grasp displacement across `rollout.stage_states[:count]`."""
    n = min(max(0, int(count)), len(rollout.stage_states))
    if n <= 0:
        return 0.0
    prev_pos: dict[str, np.ndarray] = {
        a: np.asarray(g.grasp_xyz, dtype=np.float64).reshape(3)
        for a, g in rollout.t0_geometries.items()
    }
    total = 0.0
    for st in rollout.stage_states[:n]:
        arms = ("left", "right") if str(st.arm or "").lower() == "both" else (st.arm,)
        step_max = 0.0
        for a in arms:
            if not a or a not in st.geometries:
                continue
            cur = np.asarray(st.geometries[a].grasp_xyz, dtype=np.float64).reshape(3)
            if a in prev_pos:
                step_max = max(step_max, float(np.linalg.norm(cur - prev_pos[a])))
            prev_pos[a] = cur
        total += step_max
    return total


def _pack_decision_inputs(zones: list[Any]) -> tuple[list[bytes], list[str], str]:
    """Collect slim decision JPEGs & deduplicate repeated wrist Clean(t0) close-ups."""
    jpegs: list[bytes] = []
    labels: list[str] = []
    seen_wrist_clean: set[str] = set()
    modes: set[str] = set()
    for z in zones:
        em = str(getattr(z, "effector_mode", "") or "")
        if em:
            modes.add(em)
        z_jpegs = getattr(z, "decision_jpegs", None) or []
        z_lbls = getattr(z, "decision_image_labels", None) or []
        if z_jpegs:
            for idx, jb in enumerate(z_jpegs):
                lbl = str(z_lbls[idx]) if idx < len(z_lbls) else f"Zone {z.zone_idx + 1} img {idx + 1}"
                if lbl.startswith("BASELINE — ") or lbl.endswith("Clean(t0) close-up"):
                    if lbl in seen_wrist_clean:
                        continue
                    seen_wrist_clean.add(lbl)
                jpegs.append(jb)
                labels.append(lbl)
        else:
            jpegs.append(z.filmstrip_jpeg)
            labels.append(z.description)
    eff_mode = next(iter(modes)) if len(modes) == 1 else ("mixed" if modes else "")
    return jpegs, labels, eff_mode


class SpeculativeRobotCompiler:
    """Two-layer speculative compiler: Pass 1 kinematics + Pass 2 RGB Zoom-In Decision Model."""

    def __init__(
        self,
        kinematics: Any,
        cameras: CameraRigAdapter,
        host: ActionHostAdapter,
        decision_client: DecisionModelClient | None = None,
        *,
        config: CompilerConfig | None = None,
        on_receipt: Callable[[CommitReceipt], None] | None = None,
    ) -> None:
        self.kin = kinematics
        self.cameras = cameras
        self.host = host
        self.decision_client = decision_client
        self.cfg = config or CompilerConfig()
        self.on_receipt = on_receipt
        self.cache = PlanCache(max_entries=self.cfg.plan_cache_size)
        self.deadlock = DeadlockTracker()

        self._depth = 0
        self._flushing = False
        self._next_id = 1
        self._stage_counter = 0
        self._line_iters: dict[int, int] = {}
        self._queue: list[StageOp] = []
        self._proxies: dict[int, SpeculativeDeferredReport] = {}
        self._deferred_prints: list[tuple[int, Callable[[], Any]]] = []
        self._active_span: tuple[int, int, str] | None = None
        self.last_receipt: CommitReceipt | None = None
        self.receipts: list[CommitReceipt] = []

    @property
    def active(self) -> bool:
        return self.cfg.enabled and self._depth > 0 and not self._flushing

    @contextmanager
    def cell_scope(self) -> Iterator[None]:
        self._depth += 1
        if self._depth == 1:
            self._stage_counter = 0
            self._line_iters.clear()
        try:
            yield
        except SpeculativeStop:
            self._queue.clear()
            self._proxies.clear()
            self._deferred_prints.clear()
            raise
        except BaseException:
            self._queue.clear()
            self._proxies.clear()
            self._deferred_prints.clear()
            raise
        else:
            if self._depth == 1:
                self.flush()
        finally:
            self._depth = max(0, self._depth - 1)

    def run_stage(self, lineno: int, end_lineno: int, snippet: str, thunk: Callable[[], Any]) -> Any:
        prev = self._active_span
        self._active_span = (int(lineno), int(end_lineno), str(snippet))
        try:
            return thunk()
        finally:
            self._active_span = prev

    def defer_print(self, fn: Callable[[], Any]) -> None:
        if self._queue:
            self._deferred_prints.append((self._queue[-1].op_id, fn))
        else:
            fn()

    def enqueue(
        self,
        kind: str,
        *,
        arm: str | None = None,
        intent: str = "AUTO",
        kwargs: dict[str, Any] | None = None,
        dynamic: bool = False,
        verify_mode: str = "auto",
        summary: str = "",
        span: SourceSpan | None = None,
        target_xyz: np.ndarray | None = None,
    ) -> SpeculativeDeferredReport:
        op_id = self._next_id
        self._next_id += 1
        self._stage_counter += 1
        stage_id = f"S{self._stage_counter}"
        if span is None:
            if self._active_span is not None:
                ln, end_ln, snip = self._active_span
                cnt = self._line_iters.get(ln, 0) + 1
                self._line_iters[ln] = cnt
                span = SourceSpan(
                    stage_id=stage_id,
                    lineno=ln,
                    end_lineno=end_ln,
                    snippet=snip,
                    iteration=(cnt if cnt > 1 else None),
                )
            else:
                ln, end_ln, snip = _infer_caller_span(summary or kind)
                cnt = self._line_iters.get(ln, 0) + 1 if ln > 0 else 1
                if ln > 0:
                    self._line_iters[ln] = cnt
                span = SourceSpan(
                    stage_id=stage_id,
                    lineno=ln,
                    end_lineno=end_ln,
                    snippet=snip,
                    iteration=(cnt if cnt > 1 else None),
                )
        op = StageOp(
            op_id=op_id,
            span=span,
            kind=kind,
            arm=arm,
            intent=intent,
            kwargs=dict(kwargs or {}),
            dynamic=bool(dynamic),
            verify_mode=verify_mode,
            summary=summary,
            target_xyz=target_xyz,
        )
        proxy = SpeculativeDeferredReport(self, op_id)
        self._queue.append(op)
        self._proxies[op_id] = proxy
        return proxy

    def _build_receipt(
        self,
        all_ops: list[StageOp],
        executed_ops: list[StageOp],
        stopped_op: StageOp | None,
        *,
        stop_reason: str,
        tail_prob: float,
        dispatches: int,
        alternatives: list[str],
        conflict_image: np.ndarray | None,
        fallback: str = "",
        latency_ms: float = 0.0,
        advisory: str = "",
    ) -> CommitReceipt:
        exec_ids = [o.span.stage_id for o in executed_ops]
        exec_lines = [o.span.lineno for o in executed_ops]
        if stopped_op is None:
            txt = (
                f"[SPECULATIVE COMMIT] Executed {exec_ids[0]}..{exec_ids[-1]} "
                f"({len(executed_ops)}/{len(all_ops)} stages, {dispatches} dispatch(es))"
                if executed_ops
                else "[SPECULATIVE COMMIT] No stages queued."
            )
        elif executed_ops:
            txt = (
                f"[SPECULATIVE COMMIT] Executed {exec_ids[0]}..{exec_ids[-1]} "
                f"(L{exec_lines[0]}-L{exec_lines[-1]}, {dispatches} dispatch(es)); "
                f"stopped before {stopped_op.span.label}: {stopped_op.short_summary()} "
                f"| reason={stop_reason} (tail_p={tail_prob:.2f})"
            )
        else:
            if stop_reason == "KINEMATIC_ERROR":
                txt = (
                    f"[SPECULATIVE BLOCK] 0 stages executed (0 dispatches); "
                    f"blocked before {stopped_op.span.label}: {stopped_op.short_summary()} "
                    f"| reason=KINEMATIC_ERROR"
                )
            else:
                txt = (
                    f"[SPECULATIVE BLOCK] 0 stages executed (0 dispatches); "
                    f"blocked before {stopped_op.span.label}: {stopped_op.short_summary()} "
                    f"| reason={stop_reason} (p_commit0={tail_prob:.2f})"
                )
        if alternatives:
            txt += f" | alternatives={alternatives[:3]}"
        if advisory:
            txt += f" | {advisory}"
        return CommitReceipt(
            executed_stages=exec_ids,
            executed_lines=exec_lines,
            stopped_before_stage=(stopped_op.span.stage_id if stopped_op else None),
            stopped_before_line=(stopped_op.span.lineno if stopped_op else None),
            stopped_snippet=(stopped_op.short_summary() if stopped_op else ""),
            stop_reason=stop_reason,
            tail_prob=tail_prob,
            dispatches=dispatches,
            alternatives=list(alternatives),
            conflict_image=conflict_image,
            summary_text=txt,
            fallback=fallback,
            latency_ms=latency_ms,
        )

    def _run_deferred_prints(
        self,
        prints: list[tuple[int, Callable[[], Any]]],
        executed_ids: set[int],
    ) -> None:
        for op_id, fn in prints:
            if op_id in executed_ids:
                fn()

    def _record_receipt(self, rec: CommitReceipt) -> CommitReceipt:
        self.last_receipt = rec
        self.receipts.append(rec)
        if self.on_receipt is not None:
            try:
                self.on_receipt(rec)
            except Exception:
                pass
        return rec

    def compile_and_commit(
        self,
        ops: list[StageOp],
        *,
        pending_prints: list[tuple[int, Callable[[], Any]]] | None = None,
        executed_print_ids: set[int] | None = None,
    ) -> CommitReceipt:
        """Compile an explicit list of StageOps without needing AST scope."""
        annotate_intents_and_contact(ops, initially_holding=self.kin.initially_holding())
        rollout, chunks = plan_with_auto_bisect(self.kin, ops, self.cache)
        primary_ops = chunks[0] if chunks else ops
        m_kin = min(rollout.ok_prefix_len, len(primary_ops))
        kin_stopped_op = ops[m_kin] if m_kin < len(ops) else None

        # Kinematic-only failure on S1: skip Decision Model (0 network, 0 dispatch).
        if m_kin == 0:
            rec = self._build_receipt(
                ops,
                [],
                kin_stopped_op,
                stop_reason="KINEMATIC_ERROR",
                tail_prob=0.0,
                dispatches=0,
                alternatives=rollout.alternatives,
                conflict_image=None,
            )
            return self._record_receipt(rec)

        cand_ops = primary_ops[:m_kin]
        # Never project stages at or after a waist/head camera move onto stale head(t0).
        cam_cut = len(cand_ops)
        for ci, cop in enumerate(cand_ops):
            if bool(cop.kwargs.get("_moves_camera", False)):
                cam_cut = ci
                break
        visual_cand_ops = cand_ops[:cam_cut]
        total_disp_m = _rollout_displacement_m(rollout, len(visual_cand_ops))
        has_force_verify = any(op.verify_mode == "force" for op in visual_cand_ops)
        should_verify = (
            bool(visual_cand_ops)
            and self.cfg.enable_decision_pass
            and self.decision_client is not None
            and (
                has_force_verify
                or (
                    len(visual_cand_ops) >= self.cfg.verify_min_stages
                    and total_disp_m >= self.cfg.verify_min_displacement_m
                )
            )
            and not any(self.host.is_dynamic_op(op) or op.dynamic for op in visual_cand_ops)
            and not all(
                op.verify_mode == "skip" or bool(op.kwargs.get("_head_self_occluded", False))
                for op in visual_cand_ops
            )
        )

        k_star = len(cand_ops)
        stop_reason = "ALL_SAFE" if kin_stopped_op is None else "KINEMATIC_ERROR"
        tail_prob = 1.0
        conflict_img: np.ndarray | None = None
        fallback = ""
        latency_ms = 0.0
        advisory = ""

        if should_verify and self.decision_client is not None:
            zones = render_multi_view_zoom(
                self.cameras,
                visual_cand_ops,
                rollout,
                table_z=self.kin.table_z(),
                cfg=self.cfg.renderer,
            )
            if zones:
                manifest = [
                    {
                        "id": op.span.stage_id,
                        "line": op.span.lineno,
                        "intent": op.intent,
                        "after_contact": op.after_contact,
                        "summary": (
                            op.short_summary()
                            + (" [SELF_OCCLUDED_BY_t0_ARM]" if bool(op.kwargs.get("_head_self_occluded", False)) else "")
                        ),
                    }
                    for op in visual_cand_ops
                ]
                jpegs_in, img_labels, eff_mode = _pack_decision_inputs(zones)
                eval_kwargs: dict[str, Any] = {
                    "filmstrip_jpegs": jpegs_in,
                    "task_text": self.host.task_text(),
                    "stage_manifest": manifest,
                    "zone_descriptions": [z.description for z in zones],
                    "has_t0_arm_check": bool(rollout.t0_geometries),
                }
                try:
                    dec_raw = self.decision_client.evaluate(
                        **eval_kwargs,
                        effector_mode=eff_mode,
                        image_labels=img_labels,
                    )
                except TypeError:
                    dec_raw = self.decision_client.evaluate(**eval_kwargs)
                dec: CommitDecision = select_commit_prefix(
                    visual_cand_ops, dec_raw, config=self.cfg.policy
                )
                dl_key = f"{self.kin.state_fingerprint()}:{visual_cand_ops[0].arm or 'any'}"
                dec = self.deadlock.resolve(dl_key, dec, visual_cand_ops, self.cfg.policy)
                k_star_vis = dec.k_star
                tail_prob = dec.tail_prob
                fallback = dec_raw.fallback
                latency_ms = dec_raw.latency_ms
                advisory = dec.advisory
                if k_star_vis < len(visual_cand_ops):
                    k_star = k_star_vis
                    stop_reason = dec.stop_reason
                    conflict_img = render_conflict_card(zones, k_star, reason=stop_reason)
                else:
                    k_star = len(cand_ops)
                    if kin_stopped_op is not None:
                        stop_reason = "KINEMATIC_ERROR"

        exec_ops = cand_ops[:k_star]
        # Auto-bisect continuation: if Pass 1 split a clean long chunk into sub-chunks and
        # the decision model approved ALL of chunk 0, commit chunk 0 now (and leave tail if caller handles it).
        total_dispatches = 0
        if exec_ops:
            done_print_ids = executed_print_ids if executed_print_ids is not None else set()

            def _on_op_committed(src_ids: set[int], reps_map: dict[int, Any]) -> None:
                for sid, r_val in reps_map.items():
                    prx = self._proxies.get(sid)
                    if prx is not None and object.__getattribute__(prx, "_resolved") is None:
                        prx._set_resolved(r_val)
                if pending_prints:
                    new_ids = src_ids - done_print_ids
                    if new_ids:
                        self._run_deferred_prints(pending_prints, new_ids)
                        done_print_ids.update(new_ids)

            try:
                res: CommitResult = self.host.commit_prefix(
                    exec_ops, rollout.cached_plan, on_op_committed=_on_op_committed
                )
            except TypeError:
                res = self.host.commit_prefix(exec_ops, rollout.cached_plan)
            total_dispatches = res.dispatches
            for idx_op, op in enumerate(exec_ops):
                prx = self._proxies.get(op.op_id)
                if prx is not None and object.__getattribute__(prx, "_resolved") is None:
                    if idx_op < len(res.reports):
                        prx._set_resolved(res.reports[idx_op])
                    elif res.reports:
                        prx._set_resolved(res.reports[-1])

        stopped_op = (
            cand_ops[k_star]
            if k_star < len(cand_ops)
            else (kin_stopped_op if kin_stopped_op is not None else None)
        )
        if conflict_img is not None and stopped_op is not None:
            self.host.queue_visual_feedback(
                conflict_img,
                f"compiler_block_{stopped_op.span.stage_id}",
                f"Blocked before {stopped_op.span.label}: {stop_reason}",
            )

        rec = self._build_receipt(
            ops,
            exec_ops,
            stopped_op,
            stop_reason=stop_reason,
            tail_prob=tail_prob,
            dispatches=total_dispatches,
            alternatives=(rollout.alternatives if stopped_op is kin_stopped_op else []),
            conflict_image=conflict_img,
            fallback=fallback,
            latency_ms=latency_ms,
            advisory=advisory,
        )
        return self._record_receipt(rec)

    def barrier(self) -> CommitReceipt | None:
        """Runtime perception/control-flow barrier: flush prior actions before reading state.

        Zero-overhead no-op on pure-perception cells where the queue is empty.
        """
        if not self._queue or self._flushing:
            return None
        return self.flush()

    def flush(self) -> CommitReceipt | None:
        if not self._queue or self._flushing:
            return None
        self._flushing = True
        ops = list(self._queue)
        prints = list(self._deferred_prints)
        self._queue.clear()
        self._deferred_prints.clear()
        self._stage_counter = 0
        try:
            done_print_ids: set[int] = set()
            rec = self.compile_and_commit(
                ops, pending_prints=prints, executed_print_ids=done_print_ids
            )
            exec_count = len(rec.executed_stages)
            exec_ids = {op.op_id for op in ops[:exec_count]} - done_print_ids
            if exec_ids:
                self._run_deferred_prints(prints, exec_ids)
            if self.cfg.raise_on_truncate_mid_cell and rec.stopped_before_stage is not None:
                raise SpeculativeStop(rec)
            return rec
        finally:
            self._proxies.clear()
            self._flushing = False
