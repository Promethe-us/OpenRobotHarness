"""Local HTTP Python REPL server binding `cad`, `robot`, `snap`, `show`, `finish` for `py` tool calls."""

from __future__ import annotations

import contextlib
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import math
import os
from pathlib import Path
import pydoc
import sys
import threading
import time
from typing import Any

_PROCESS_CWD_LOCK = threading.Lock()

import cv2
import numpy as np
from PIL import Image

from ..cad import CADActReport, CADTwinContext, preprocess_cell_ast
from ..cad.workspace_field import _is_blank_rgb, draw_dex_hand_overlay, render_depth_relief_rgb
from ..corobot_bridge import CoRobotBridge, EpisodeClosedError, StaleObservationAfterHoldError
from ..core_hw.records import Records
from ..core_hw.state import ARMS, Snapshot, canon_cam_name
from ..core_hw.urdf_spec import RobotSpec


def render_multicam_panel(snap: Snapshot, robot: RobotSpec) -> np.ndarray:
    """Compose labeled multi-camera RGB panel (head wide top, left+right wrist bottom) with state bar."""
    def _cam_tile_src(cam_name: str, base_label: str) -> tuple[np.ndarray | None, str]:
        raw_img = snap.image(cam_name)
        if raw_img is None or _is_blank_rgb(raw_img):
            relief = render_depth_relief_rgb(snap.depth(cam_name))
            if relief is not None:
                return relief, f"{base_label} [DEPTH]"
        return raw_img, base_label

    dex_cams: dict[str, Any] = {}
    if getattr(robot.cfg_spec, "is_dex_hand", False):
        try:
            if hasattr(robot, "all_cameras_for"):
                dex_cams = robot.all_cameras_for(snap)
            else:
                dex_cams = robot.cameras_for(snap)
        except Exception:
            dex_cams = {}

    head_rgb, head_lbl = _cam_tile_src("head", "HEAD")
    if head_rgb is None:
        head_rgb = np.zeros((400, 640, 3), dtype=np.uint8)
    head_w, head_h = 640, 400
    head_rs = cv2.resize(np.ascontiguousarray(head_rgb[:, :, :3], dtype=np.uint8), (head_w, head_h), interpolation=cv2.INTER_AREA)
    if dex_cams.get("head") is not None:
        draw_dex_hand_overlay(head_rs, dex_cams["head"], robot, snap, draw_tip_labels=True, line_thickness=2)
    cv2.putText(head_rs, head_lbl, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 245, 255), 2, cv2.LINE_AA)

    lw_rgb, lw_lbl = _cam_tile_src("left_wrist", "LEFT_WRIST")
    rw_rgb, rw_lbl = _cam_tile_src("right_wrist", "RIGHT_WRIST")
    tile_w, tile_h = 320, 240
    tiles = []
    for cam_k, arm_k, label, raw in (("left_wrist", "left", lw_lbl, lw_rgb), ("right_wrist", "right", rw_lbl, rw_rgb)):
        if raw is None:
            t = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        else:
            t = cv2.resize(np.ascontiguousarray(raw[:, :, :3], dtype=np.uint8), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            if dex_cams.get(cam_k) is not None:
                draw_dex_hand_overlay(
                    t,
                    dex_cams[cam_k],
                    robot,
                    snap,
                    arms=(arm_k,),
                    draw_tip_labels=False,
                    draw_legend=False,
                    line_thickness=1,
                )
        cv2.putText(t, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 160), 1, cv2.LINE_AA)
        tiles.append(t)
    bottom = np.hstack(tiles)
    body = np.vstack([head_rs, bottom])

    l_arm = snap.arms["left"]
    r_arm = snap.arms["right"]
    hdr_h = 26
    hdr = np.full((hdr_h, head_w, 3), 24, dtype=np.uint8)
    tz = robot.measured_table_z
    tz_text = f"{tz:.3f}" if tz is not None else "unknown"
    status_txt = (
        f"disp={snap.dispatch_count} steps={int(getattr(snap, 'step', 0))} tz={tz_text} | "
        f"L:{np.round(l_arm.grasp[:3,3],3).tolist()} g={l_arm.grip:.2f} | "
        f"R:{np.round(r_arm.grasp[:3,3],3).tolist()} g={r_arm.grip:.2f}"
    )
    cv2.putText(hdr, status_txt[:115], (6, hdr_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (235, 240, 245), 1, cv2.LINE_AA)
    return np.vstack([hdr, body])


def render_history_strip(history_frames: list[dict[str, np.ndarray]]) -> np.ndarray | None:
    """Render up to 3 evenly spaced mid-chunk RGB frames into one compact horizontal strip."""
    if not history_frames:
        return None
    n = len(history_frames)
    idxs = sorted({0, n // 2, n - 1}) if n > 2 else list(range(n))
    tiles: list[np.ndarray] = []
    tw, th = 320, 200
    for idx in idxs[:3]:
        fr = history_frames[idx]
        raw = fr.get("head")
        if raw is None:
            raw = fr.get("left_wrist")
        if raw is None:
            raw = fr.get("right_wrist")
        if raw is None:
            continue
        tile = cv2.resize(np.ascontiguousarray(raw[:, :, :3], dtype=np.uint8), (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"HIST #{idx}/{n}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 210, 60), 2, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return None
    return np.hstack(tiles) if len(tiles) > 1 else tiles[0]


class _MotionPause(BaseException):
    """Yield control to the observer even inside a cell's retry loop."""


class EpisodeKernelServer:
    """In-process Python REPL state and HTTP IPC endpoint backing `bin/py` and `bin/fh_view`."""

    def __init__(
        self,
        bridge: CoRobotBridge,
        ctx: CADTwinContext,
        rec: Records,
        *,
        verify_active_on_finish: bool = False,
        ep_meta: dict[str, Any] | None = None,
    ):
        self.bridge = bridge
        self.ctx = ctx
        self.robot = bridge.robot
        self.rec = rec
        self.ep_meta = ep_meta
        self.verify_active_on_finish = False
        _ = verify_active_on_finish
        self.workdir = self.rec.ep_dir / "session" / "workspace"
        self.workdir.mkdir(parents=True, exist_ok=True)
        tmp_dir = self.rec.ep_dir / "session" / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        import tempfile
        tempfile.tempdir = str(tmp_dir)
        self._finish_verify_attempts = 0
        self._last_finish_verify_disp: int = -1
        self._consecutive_unprogressed_finishes: int = 0
        self._exec_lock = threading.Lock()
        self._cell_active = False
        self._pause_reason = ""
        self._panel_dispatch = -1
        self.motion_seconds = 0.0
        self.motion_ticks = 0
        self.motion_log: deque[tuple[int, str]] = deque(maxlen=256)
        self.motion_times: deque[tuple[bool, int, float]] = deque(maxlen=128)
        self._view_lock = threading.Lock()
        self._pending_views: list[tuple[np.ndarray, str, str]] = []
        self.episode_over = False
        self.finish_summary = ""
        self._httpd: HTTPServer | None = None
        self._srv_thread: threading.Thread | None = None
        self.port = 0

        self.ns: dict[str, Any] = self._build_namespace()
        self._register_module_aliases()

    @staticmethod
    def _register_module_aliases() -> None:
        """Share singletons cleanly if user code inside `py` runs `import cad` or `import core_hw`."""
        pkg_root = "agents.openrobotharness_s2"
        for short, full in (
            ("cad", f"{pkg_root}.cad"),
            ("cad.act", f"{pkg_root}.cad.act"),
            ("cad.perceive", f"{pkg_root}.cad.perceive"),
            ("cad.preview", f"{pkg_root}.cad.preview"),
            ("cad.tx_guard", f"{pkg_root}.cad.tx_guard"),
            ("cad.workspace_field", f"{pkg_root}.cad.workspace_field"),
            ("core_hw", f"{pkg_root}.core_hw"),
            ("core_hw.state", f"{pkg_root}.core_hw.state"),
            ("core_hw.urdf_spec", f"{pkg_root}.core_hw.urdf_spec"),
            ("core_hw.records", f"{pkg_root}.core_hw.records"),
            ("core_hw.service_clients", f"{pkg_root}.core_hw.service_clients"),
        ):
            mod = sys.modules.get(full)
            if mod is not None and short not in sys.modules:
                sys.modules[short] = mod

    def _build_namespace(self) -> dict[str, Any]:
        server = self

        def snap() -> Snapshot:
            server.ctx._flush_batch()
            return server.latest_snapshot()

        def state() -> dict[str, Any]:
            server.ctx._flush_batch()
            s = server.latest_snapshot()
            cams_cal = [c for c in ("head", "left_wrist", "right_wrist") if s.calibration(c) is not None]
            arms_out: dict[str, Any] = {}
            for arm in ARMS:
                entry: dict[str, Any] = {
                    "grasp_xyz": [round(float(v), 4) for v in s.arms[arm].grasp[:3, 3]],
                    "tip_xyz": [round(float(v), 4) for v in s.arms[arm].tip[:3, 3]],
                    "flange_xyz": [round(float(v), 4) for v in s.arms[arm].flange[:3, 3]],
                    "grip": round(float(s.arms[arm].grip), 3),
                    "joints": [round(float(v), 4) for v in s.arms[arm].joints],
                }
                if server.robot.cfg_spec.is_dex_hand:
                    entry["raw_effector"] = [round(float(v), 4) for v in s.arms[arm].raw_effector]
                    entry["finger_tips"] = server.robot.finger_tips_xyz(arm, s.arms[arm].joints, s.arms[arm].raw_effector)
                arms_out[arm] = entry
            out_state: dict[str, Any] = {
                "dispatch_count": s.dispatch_count,
                "sim_steps": int(getattr(s, "step", 0)),
                "table_z": server.robot.measured_table_z,
                "arms": arms_out,
                "waist": [round(float(v), 4) for v in s.waist],
                "head": [round(float(v), 4) for v in s.head],
                "chassis": [round(float(v), 4) for v in s.chassis],
                "cams_calibrated": cams_cal,
            }
            if server.robot.cfg_spec.chassis_dim > 0 and getattr(s, "allow_chassis", True):
                cmd_odom = getattr(server.ctx.act, "_cum_chassis_cmd", np.zeros(3, dtype=np.float64))
                out_state["chassis_cmd_odom"] = [round(float(v), 4) for v in cmd_odom]
                out_state["chassis_odom_from_sim"] = bool(s.chassis.size > 0 and np.any(np.abs(s.chassis) > 1e-6))
            blank_cams = [c for c in ("head", "left_wrist", "right_wrist") if c in s.images and _is_blank_rgb(s.images.get(c))]
            if blank_cams:
                out_state["blank_cams"] = blank_cams
            return out_state

        def show(target: Any = None, scale: float = 2.0, cams: tuple[str, ...] = ("head", "left_wrist", "right_wrist")) -> dict[str, Any]:
            server.ctx._flush_batch()
            if target is not None:
                return dict(server.ctx.zoom(cam=canon_cam_name(str(target)) if isinstance(target, str) and canon_cam_name(target) in ("head", "left_wrist", "right_wrist") else "head", uv_or_box=(None if isinstance(target, str) else target), scale=scale, queue_view=True))
            server.queue_current_views(cams, tag="manual_show")
            return {"ok": True, "queued": list(cams)}

        def finish(
            summary: str = "Task completed.",
            *,
            settle_steps: int | None = None,
            force: bool = False,
        ) -> dict[str, Any]:
            server.ctx._flush_batch()
            self._check_motion_allowed()
            if settle_steps is not None:
                target_settle = int(settle_steps)
                min_still = int(settle_steps)
            else:
                target_settle = 60
                min_still = 30
            already_still = int(getattr(server.ctx.act, "_stationary_steps_since_motion", 0))
            has_motion = bool(getattr(server.ctx.act, "_has_non_wait_motion", False))
            rem = 0 if (not has_motion or already_still >= min_still) else max(0, target_settle - already_still)
            settled_now = 0
            if not server.episode_over and rem > 0:
                last_rep = getattr(server.ctx.act, "last_report", None)
                if last_rep is not None:
                    while rem > 0 and not server.episode_over:
                        step_n = min(60, rem)
                        try:
                            server.ctx.act.wait(steps=step_n, capture_views=False)
                        except Exception:
                            break
                        settled_now += step_n
                        rem -= step_n
                        try:
                            snap_mid = server.latest_snapshot()
                        except Exception:
                            snap_mid = None
                        if server.episode_over or (
                            snap_mid is not None and bool(getattr(snap_mid, "episode_done", False))
                        ):
                            break
            if (not server.episode_over) and (not force) and bool(getattr(server.bridge, "has_unobserved_timeout_hold", lambda: False)()):
                await_fn = getattr(server.bridge, "await_post_hold_snapshot", None)
                try:
                    snap_chk = (
                        await_fn(timeout_s=float(os.environ.get("ORH_POST_HOLD_WAIT_S", "2.0")))
                        if callable(await_fn)
                        else server.latest_snapshot()
                    )
                except Exception:
                    snap_chk = None
                min_seq = int(getattr(server.bridge, "_min_action_seq", 0))
                disp_now = int(getattr(snap_chk, "dispatch_count", 0)) if snap_chk is not None else 0
                server._finish_verify_attempts += 1
                server._last_finish_verify_disp = disp_now
                if snap_chk is not None and int(getattr(snap_chk, "seq", -1)) >= min_seq:
                    if server._panel_dispatch != disp_now:
                        server.queue_current_views(tag="finish_verify")
                    record = getattr(server.bridge, "record_observed_snapshot", None)
                    if callable(record):
                        record(snap_chk)
                return {
                    "ok": False,
                    "episode_over": False,
                    "episode_done": False,
                    "verify_required": True,
                    "sim_steps": int(getattr(snap_chk, "step", 0)) if snap_chk is not None else 0,
                    "dispatch_count": disp_now,
                    "message": (
                        "relay timeout hold advanced observation while episode was active; "
                        "inspect the refreshed finish_verify views before calling finish() again."
                    ),
                }
            server.episode_over = True
            server.finish_summary = str(summary)
            server.bridge.mark_finished(server.finish_summary)
            return {"ok": True, "episode_over": True, "summary": server.finish_summary}

        def _safe_help(obj: Any = None) -> None:
            """Render non-interactive plain-text docs so help() never touches closed stdin."""
            if obj is None:
                print("Pass an object to help(obj) or use inspect.signature(obj).")
                return
            print(pydoc.render_doc(obj, renderer=pydoc.plaintext))

        sess_dir = str(self.rec.ep_dir / "session")
        tr_path = str(self.rec.ep_dir / "session" / "transcript.json")
        os.environ["FREEHAND_SESSION"] = sess_dir
        os.environ["TRANSCRIPT_PATH"] = tr_path

        return {
            "__name__": "__main__",
            "cad": self.ctx,
            "robot": self.robot,
            "rec": self.rec,
            "np": np,
            "cv2": cv2,
            "math": math,
            "json": json,
            "PIL": Image,
            "snap": snap,
            "state": state,
            "show": show,
            "finish": finish,
            "wait": self.ctx.wait,
            "help": _safe_help,
            "FREEHAND_SESSION": self.rec.ep_dir / "session",
            "TRANSCRIPT_PATH": self.rec.ep_dir / "session" / "transcript.json",
            "__orh_defer_print__": self.ctx.batch_compiler.defer_print,
            "__rc_stage__": (
                self.ctx.speculative_compiler.run_stage
                if getattr(self.ctx, "speculative_compiler", None) is not None
                else (lambda _l, _e, _s, fn: fn())
            ),
            "__rc_defer_print__": (
                self.ctx.speculative_compiler.defer_print
                if getattr(self.ctx, "speculative_compiler", None) is not None
                else self.ctx.batch_compiler.defer_print
            ),
            "__rc_barrier__": (
                self.ctx.speculative_compiler.barrier
                if getattr(self.ctx, "speculative_compiler", None) is not None
                else self.ctx._flush_batch
            ),
        }

    # ---- Runtime Interface Expected by CADTwinContext / CADActionEngine / CADPerception ----

    def latest_snapshot(self) -> Snapshot:
        return self.bridge.latest_snapshot()

    def on_motion_report(self, report: CADActReport) -> None:
        """Invalidate a cell's remaining open-loop plan on unexpected contact."""
        if not self._cell_active:
            return
        if report.dispatches and self.motion_log:
            dispatch, event = self.motion_log[-1]
            if dispatch == self.latest_snapshot().dispatch_count:
                details = []
                if not report.ok:
                    details.append(report.reason[:80] or 'failed')
                if not report.settled:
                    details.append('unsettled')
                    for side, pose in report.extra.get('pose_errors', {}).items():
                        details.append(f"{side} {pose['distance_mm']:.1f}mm/{pose['angle_deg']:.1f}deg")
                if report.held_transition not in ('none', 'maintained'):
                    details.append(report.held_transition)
                if details:
                    self.motion_log[-1] = dispatch, event.split(' (', 1)[0] + ' (' + ', '.join(details) + ')'
        stall = report.extra.get("contact_stall_mm") or {}
        if report.held_transition == "hold_lost" or "SLIP_EMPTY" in report.advisory:
            why = "SLIP_EMPTY: inspect jaws and reopen before regrasping"
        elif report.extra.get("articulation_lockup") or any(mm > 40 for mm in stall.values()):
            why = f"CONTACT_STALL {stall} mm: inspect contact and retract before replanning"
        elif "BASE_TRACKING_ERROR" in report.advisory:
            why = f"BASE_TRACKING_ERROR: observed delta {report.extra.get('visual_base_delta')}; re-localize from depth"
        else:
            return
        if self._panel_dispatch != self.latest_snapshot().dispatch_count:
            self.queue_current_views(tag="motion_pause")
        self._pause_reason = f"{report.planner_used}: {why}. Remaining motion cancelled; use snap() to replan."

    def _check_motion_allowed(self) -> None:
        # Reading the report and inspecting the current frame must still work.
        if self.episode_over:
            raise _MotionPause('Episode ended; no further motion allowed')
        if self._pause_reason:
            raise _MotionPause(self._pause_reason)

    def step_chunk(self, chunk: dict[str, Any], *, tag: str = "") -> Snapshot:
        self._check_motion_allowed()
        t0 = time.monotonic()
        post_hold_verified = bool(getattr(self.bridge, "has_unobserved_timeout_hold", lambda: False)())
        try:
            snap_after = self.bridge.step_chunk(chunk, tag=tag)
        except StaleObservationAfterHoldError as exc:
            self.rec.append_trace(
                {
                    "event": "stale_action_rejected",
                    "tag": tag,
                    "reason": exc.reason,
                    "latest_seq": int(exc.latest_snap.seq),
                }
            )
            record = getattr(self.bridge, "record_observed_snapshot", None)
            if callable(record):
                record(exc.latest_snap)
            self.queue_current_views(tag="post_hold_replan")
            self._pause_reason = (
                f"STALE_OBSERVATION_AFTER_HOLD ({exc.reason}): relay window elapsed "
                "(1-step hold sent) and live observation changed; stale action blocked. "
                "Replan using fresh snap() and latest views."
            )
            raise _MotionPause(self._pause_reason) from None
        except EpisodeClosedError as exc:
            if exc.delivered_at is not None:
                self.rec.append_trace(
                    {
                        "event": "dispatch",
                        "tag": tag,
                        "horizon": len(chunk["left_arm"]["values"]),
                        "dispatch_after": exc.delivered_at,
                        "feedback": "session_closed",
                        "elapsed_s": round(time.monotonic() - t0, 3),
                    }
                )
            raise
        post_hold_verified = bool(
            post_hold_verified or getattr(self.bridge, "last_step_post_hold_verified", False)
        )
        if getattr(snap_after, 'episode_done', False):
            self.episode_over = True
        elapsed = time.monotonic() - t0
        self.motion_log.append((int(snap_after.dispatch_count), tag or 'motion'))
        self.motion_seconds += elapsed
        self.motion_ticks += len(chunk["left_arm"]["values"])
        self.motion_times.append((tag == 'wait', len(chunk["left_arm"]["values"]), elapsed))
        trace_ev: dict[str, Any] = {
            "event": "dispatch",
            "tag": tag,
            "horizon": len(chunk["left_arm"]["values"]),
            "dispatch_after": snap_after.dispatch_count,
            "elapsed_s": round(elapsed, 3),
        }
        if post_hold_verified:
            trace_ev["post_hold_verified"] = True
        self.rec.append_trace(trace_ev)
        return snap_after

    def queue_image(self, rgb: np.ndarray, tag: str, *, caption: str = "") -> None:
        arr = np.ascontiguousarray(rgb[:, :, :3], dtype=np.uint8)
        with self._view_lock:
            self._pending_views.append((arr, str(tag), str(caption or tag)))
        try:
            self.rec.save_image(arr, f"disp_{self.latest_snapshot().dispatch_count:03d}_{tag}.jpg")
        except Exception:
            pass

    def queue_current_views(self, cams: tuple[str, ...] = ("head", "left_wrist", "right_wrist"), *, tag: str = "obs") -> None:
        _ = cams
        snap = self.latest_snapshot()
        hist_strip = render_history_strip(snap.history_frames)
        if hist_strip is not None:
            self.queue_image(hist_strip, f"{tag}_hist", caption=f"disp={snap.dispatch_count} mid_chunk_history")
        panel = render_multicam_panel(snap, self.robot)
        cap = f"disp={snap.dispatch_count} tag={tag}"
        self.queue_image(panel, tag, caption=cap)
        self._panel_dispatch = snap.dispatch_count

    def queue_sandboxed_image(
        self,
        raw_path: str,
        *,
        cam: str | None = None,
        caption: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Queue an image file strictly restricted to this episode's workdir/obs_dir/debug_dir."""
        allowed_roots = [
            self.workdir.resolve(),
            self.rec.obs_dir.resolve(),
            self.rec.debug_dir.resolve(),
        ]
        arg = str(raw_path or "").strip()
        if not arg:
            return 400, {"ok": False, "error": "empty image path"}
        p_raw = Path(arg)
        candidates: list[Path]
        if p_raw.is_absolute():
            candidates = [p_raw]
        else:
            candidates = [
                self.workdir / arg,
                self.rec.obs_dir / arg,
                self.rec.obs_dir / f"{arg}.jpg",
                self.workdir / f"{arg}.jpg",
                self.rec.debug_dir / arg,
                self.rec.debug_dir / f"{arg}.jpg",
            ]
        resolved_hit: Path | None = None
        saw_outside = False
        for cand in candidates:
            try:
                res = cand.resolve(strict=False)
            except OSError:
                continue
            in_scope = any(res.is_relative_to(root) for root in allowed_roots)
            if not in_scope:
                saw_outside = True
                continue
            if res.is_file():
                resolved_hit = res
                break
        if resolved_hit is None:
            if saw_outside:
                return 403, {"ok": False, "error": f"path outside episode sandbox: {arg}"}
            return 404, {"ok": False, "error": f"not found: {arg}"}
        bgr = cv2.imread(str(resolved_hit), cv2.IMREAD_COLOR)
        if bgr is None:
            return 400, {"ok": False, "error": f"unreadable image: {resolved_hit.name}"}
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        stem = resolved_hit.stem or "view"
        self.queue_image(rgb, str(cam or stem), caption=str(caption or resolved_hit.name))
        return 200, {"ok": True, "path": resolved_hit.name}

    def pop_pending_views(self) -> list[tuple[np.ndarray, str, str]]:
        with self._view_lock:
            items = list(self._pending_views)
            self._pending_views.clear()
            return items

    # ---- HTTP REPL Endpoints ----

    def exec_code(self, code: str, *, cwd: str | None = None) -> dict[str, Any]:
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        ok = True
        err_msg = ""
        if sys.stdin is None or getattr(sys.stdin, "closed", False):
            sys.stdin = open(os.devnull, "r")
        target_cwd = Path(cwd) if (cwd and Path(cwd).is_dir()) else self.workdir
        with self._exec_lock, _PROCESS_CWD_LOCK:
            checks_before = self._finish_verify_attempts
            self._cell_active = True
            try:
                prev_cwd = os.getcwd()
            except OSError:
                prev_cwd = ""
            try:
                os.chdir(target_cwd)
                spec_comp = getattr(self.ctx, "speculative_compiler", None)
                use_spec = bool(spec_comp is not None and spec_comp.cfg.enabled)
                if use_spec:
                    repo_root = str(Path(__file__).resolve().parents[4])
                    if repo_root not in sys.path:
                        sys.path.insert(0, repo_root)
                    from robot_compiler.contracts import SpeculativeStop  # type: ignore
                    from robot_compiler.frontend_ast import instrument_cell_ast  # type: ignore

                    compiled_code = instrument_cell_ast(
                        code,
                        target_objects=("cad",),
                        barrier_fn="__rc_barrier__",
                    )
                    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                        try:
                            with spec_comp.cell_scope():
                                exec(compile(compiled_code, "<py>", "exec"), self.ns, self.ns)
                        except SpeculativeStop as stop_exc:
                            rec = stop_exc.receipt
                            if rec.dispatches > 0 and self._panel_dispatch != self.latest_snapshot().dispatch_count:
                                self.queue_current_views(tag="speculative_stop")
                            stdout_buf.write(
                                f"\n{rec.summary_text}\n"
                                f"Remaining statements in this cell were skipped at "
                                f"{rec.stopped_before_stage} [L{rec.stopped_before_line}]; "
                                f"inspect fresh views + conflict card and continue from that stage.\n"
                            )
                else:
                    compiled_code = preprocess_cell_ast(code)
                    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                        with self.ctx.batch_compiler.cell_scope():
                            exec(compile(compiled_code, "<py>", "exec"), self.ns, self.ns)
            except BaseException as exc:
                ok = False
                err_msg = f"{type(exc).__name__}: {exc}"
            finally:
                if prev_cwd:
                    try:
                        os.chdir(prev_cwd)
                    except OSError:
                        pass
                # exec() discards a bare finish() return. Surface unobserved-hold
                # refresh notice even if the caller did not print its result.
                if (not self.episode_over and self._finish_verify_attempts > checks_before
                        and 'verify_required' not in stdout_buf.getvalue()):
                    stdout_buf.write(
                        "\nRelay timeout hold updated the view; inspect the refreshed panel before finishing.\n"
                    )
                self._cell_active = False
                self._pause_reason = ""
        out_txt = stdout_buf.getvalue()
        err_txt = stderr_buf.getvalue()
        if err_txt:
            out_txt = (out_txt + "\n" + err_txt).strip()
        return {
            "ok": ok,
            "stdout": out_txt,
            "error": err_msg,
            "episode_over": bool(self.episode_over),
        }

    def start(self) -> str:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _reply(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(n) if n > 0 else b"{}"
                try:
                    data = json.loads(body.decode("utf-8"))
                except Exception as exc:
                    self._reply(400, {"ok": False, "error": f"bad json: {exc}"})
                    return

                if self.path == "/exec":
                    self._reply(
                        200,
                        server.exec_code(
                            str(data.get("code") or ""),
                            cwd=str(data.get("cwd") or "") or None,
                        ),
                    )
                elif self.path == "/queue_image":
                    code_st, body_obj = server.queue_sandboxed_image(
                        str(data.get("path") or ""),
                        cam=str(data.get("cam") or "") or None,
                        caption=str(data.get("caption") or "") or None,
                    )
                    self._reply(code_st, body_obj)
                else:
                    self._reply(404, {"ok": False, "error": f"unknown path {self.path}"})

        self._httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._httpd.server_address[1])
        self._srv_thread = threading.Thread(target=self._httpd.serve_forever, name="orh_s2_kernel", daemon=True)
        self._srv_thread.start()
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
