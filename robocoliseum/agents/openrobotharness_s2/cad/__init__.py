"""CAD geometry, depth-first 3D perception, and single-chunk CoRobot control package for Season II."""

from __future__ import annotations

from copy import deepcopy
import functools
import math
import os
from pathlib import Path
import sys
import numpy as np
from typing import Any

from ..core_hw.records import Records
from ..core_hw.service_clients import RoMaV2Client, Sam3Client
from ..core_hw.urdf_spec import RobotSpec
from .act import CADActReport, CADActionEngine, CADMotionFault
from .axis_correct import cylinder_section
from .batch_compiler import ActionBatchCompiler, preprocess_cell_ast
from .end_profile import end_profile
from .face_fit import fit_face
from .held_face import held_face
from .gauge import read_gauge_2d
from .motion_estimate import check_pivot, drop_clearance, edge_follow, measure_follow, predict_motion, slide_window
from .perceive import CADPerception, _AttrDict
from .preview import CADPreviewEngine
from .registration import transfer_point
from .region_motion import region_motion
from .slot_fit import fit_slot_3d
from .support_shift import local_work_plane
from .surface_passes import surface_passes
from .threading_geometry import hanging_poses, thread_loop
from .tip_tracking import locate_tapered_tip
from .visual_servo import relative_servo_align as _relative_servo_align
from .workspace_field import WorkspaceElevationField

_ACTIVE_CTX: "CADTwinContext | None" = None


class CADTwinContext:
    """Episode-scoped container wiring RobotSpec, SAM3/RoMaV2, H_t, CADPerception, and CADActionEngine."""

    read_gauge_2d = staticmethod(read_gauge_2d)
    transfer_point = staticmethod(transfer_point)
    surface_passes = staticmethod(surface_passes)
    cylinder_section = staticmethod(cylinder_section)
    fit_face = staticmethod(fit_face)
    end_profile = staticmethod(end_profile)
    fit_slot_3d = staticmethod(fit_slot_3d)
    predict_motion = staticmethod(predict_motion)
    check_pivot = staticmethod(check_pivot)
    slide_window = staticmethod(slide_window)
    drop_clearance = staticmethod(drop_clearance)

    def thread_loop(self, inner_xyz, tip_xyz, inward_axis, radius_m, thickness_m, *, margin_m=0.,
                    depth_m=None, down=(0.,0.,-1.), arm=None, load_xyz=None):
        """Test a convex opening around the tip, with axis pointing toward the root.

        In the current base frame supply ordered inner corners, full thickness,
        shaft radius and uncertainty margin. ok only means a translation can
        fit. Compare current_clearance_m with margin_m; crossed and retained_at_touch
        concern this pose, not the proposed path. Use approach_delta_m and
        thread_delta_m separately from this pose (depth_m for the latter).
        With arm, use only CURRENT observed geometry: also suggest gravity-aligned
        poses for planning in free space. load_xyz can indicate the center of
        the suspended body. The next move_to or move_chain reports a transfer
        check when it uses one dispatch. Always confirm visually before lowering.
        """
        args = inner_xyz, tip_xyz, inward_axis, radius_m, thickness_m
        fit = thread_loop(*args, margin_m=margin_m, depth_m=depth_m, down=down, auto_order=True)
        if arm is None:
            return fit
        snap = self.runtime.latest_snapshot()
        self._thread_observation = None
        if arm not in snap.arms:
            raise ValueError(f'unknown arm {arm!r} for hanging poses')
        if 'center_xyz' not in fit and fit.get('reason') != 'shaft_parallel_to_opening':
            return fit
        if self.robot.cfg_spec.is_dex_hand:
            tips = self.robot.finger_tips_xyz(arm, snap.arms[arm].joints, snap.arms[arm].raw_effector)
            if 'thumb_tip' in tips and 'index_tip' in tips:
                th_p = np.asarray(tips['thumb_tip'], dtype=float)
                ix_p = np.asarray(tips['index_tip'], dtype=float)
                grasp_pose = snap.arms[arm].grasp.copy()
                grasp_pose[:3, 3] = 0.5 * (th_p + ix_p)
                pads = [th_p.tolist(), ix_p.tolist()]
            else:
                grasp_pose = snap.arms[arm].grasp
                pads = None
        else:
            grasp_pose = snap.arms[arm].grasp
            pads = self.jaw_extent(arm).get('inner_xyz')
        fit['hanging'] = hanging_poses(*args, grasp_pose, down=down, margin_m=margin_m,
                                       depth_m=depth_m, load_xyz=load_xyz, pads=pads)
        self._thread_observation = (arm, snap, deepcopy(args), margin_m, deepcopy(down))
        return fit

    def _thread_feedback(self, report):
        if self._thread_observation is None or not report.dispatches:
            return report
        arm, before, args, margin, down = self._thread_observation
        self._thread_observation = None
        if self.runtime.latest_snapshot().dispatch_count != before.dispatch_count + 1:
            return report
        status = self.check_thread(arm, before, *args, margin_m=margin, down=down)
        report.extra['thread_check'] = status
        if status.get('remeasure') or not status.get('ok'):
            advice = 'reobserve the opening and grip before proceeding'
        elif not status.get('crossed'):
            advice = 'crossing unconfirmed; keep support and check lateral clearance before advancing'
        elif not status.get('retained_at_touch'):
            advice = 'retention at support uncertain; keep holding'
        else:
            advice = 'predicted crossing; confirm from the side before unloading'
        report.advisory = '; '.join(filter(None, (report.advisory, 'THREAD: '+advice)))
        return report

    def check_thread(self, arm, before, inner_xyz, tip_xyz, inward_axis, radius_m, thickness_m, *,
                     margin_m=0., down=(0., 0., -1.)):
        """Recheck one fixed-base jaw transfer against a stationary shaft.

        Supply the opening measured immediately BEFORE moving. Predict its
        current pose from measured wrist motion, not the target. Reject stale
        geometry on grip changes. Even a good prediction needs a fresh view:
        rotation within a steady grasp cannot be observed from FK alone.
        """
        flush = getattr(self, "_flush_batch", None)
        if callable(flush):
            flush()
        after = self.runtime.latest_snapshot()
        def invalid(reason, **details):
            return dict(ok=False, crossed=False, reason=reason, remeasure=True, **details)
        if arm not in after.arms:
            return invalid('invalid_arm')
        if before.seq == after.seq or before.dispatch_count + 1 != after.dispatch_count:
            return invalid('need_immediately_preceding_observation')
        a, b = before.arms[arm], after.arms[arm]
        if self.robot.cfg_spec.is_dex_hand:
            if not self.act._expected_holding.get(arm):
                return invalid('load_not_confirmed')
            if before.chassis.size and after.chassis.size and not np.allclose(before.chassis, after.chassis, atol=1e-4):
                return invalid('need_stationary_base_and_continuous_grip')
            if max(a.grip, b.grip) >= 0.70:
                return invalid('insufficient_grip_resistance')
            tips_a = self.robot.finger_tips_xyz(arm, a.joints, a.raw_effector)
            tips_b = self.robot.finger_tips_xyz(arm, b.joints, b.raw_effector)
            if 'thumb_tip' in tips_a and 'index_tip' in tips_a and 'thumb_tip' in tips_b and 'index_tip' in tips_b:
                start = float(np.linalg.norm(np.asarray(tips_a['thumb_tip']) - np.asarray(tips_a['index_tip'])))
                end = float(np.linalg.norm(np.asarray(tips_b['thumb_tip']) - np.asarray(tips_b['index_tip'])))
            else:
                start = end = 0.0
            shift = abs(end - start)
            if shift > max(0.008, 0.25 * start) or self.act._pad_contact.get(arm, {}).get('shifted'):
                return invalid('grasp_shift', gap_change_mm=round((end - start) * 1000, 3))
        else:
            start, end = (self.robot.gap_for_open_frac(hand.grip) for hand in (a, b))
            shift = abs(end - start)
            load = self.act._loaded_jaw.get(arm)
            if load is None or not self.act._expected_holding.get(arm) or self.act.jaw_load_uncertain(arm):
                return invalid('load_not_confirmed')
            if self.act._rigid_transfer.get(arm) != (before.seq, after.seq):
                return invalid('need_stationary_base_and_continuous_grip')
            if min(a.grip, b.grip) <= load[0] + .03:
                return invalid('insufficient_grip_resistance')
            if shift > max(.001, .08 * start) or 'jaw_delta_mm' in self.act._last_grip_diag.get(arm, {}):
                return invalid('grasp_shift', gap_change_mm=round((end - start) * 1000, 3))
        dR = b.grasp[:3, :3] @ a.grasp[:3, :3].T
        rot_deg = float(np.degrees(np.arccos(np.clip(0.5 * (np.trace(dR) - 1.0), -1.0, 1.0))))
        if rot_deg > 32.0:
            return invalid('large_wrist_rotation_remeasure_opening', wrist_rot_deg=round(rot_deg, 1))
        pts = np.asarray(inner_xyz, float)
        if pts.ndim != 2 or pts.shape[-1] != 3:
            return invalid('need_inner_xyz')
        moved = (pts - a.grasp[:3, 3]) @ a.grasp[:3, :3] @ b.grasp[:3, :3].T + b.grasp[:3, 3]
        check = thread_loop(moved, tip_xyz, inward_axis, radius_m, thickness_m,
                            margin_m=margin_m + shift, down=down)
        check.update(basis='measured_wrist_assuming_rigid_hold', gap_change_mm=round((end - start) * 1000, 3))
        return check

    def check_edge_follow(self, arm, before, uv, *, cam='head', finger='index_tip', radius=8):
        """Check a nearby visible patch before and after a short straight pull at a fixed base.

        uv is the material pixel in the BEFORE view, not a point on the hand.
        Reports only projected motion; different parts of soft material can move independently.
        """
        flush = getattr(self, "_flush_batch", None)
        if callable(flush):
            flush()
        after = self.runtime.latest_snapshot()
        points, masks, cameras = [], [], []
        try:
            for snap in (before, after):
                view = self.robot.all_cameras_for(snap).get(cam)
                if view is None or cam not in snap.images or snap.images[cam].shape[:2] != (view.height, view.width):
                    return dict(ok=False, reason='view_unavailable')
                state = snap.arms[arm]
                tip = state.finger_tips.get(finger) if self.robot.cfg_spec.is_dex_hand else state.xyz
                if tip is None:
                    return dict(ok=False, reason='finger_unavailable')
                points.append(tip)
                masks.append(self.robot.render_robot_mask(view, snap))
                cameras.append(view)
        finally:
            self.robot.update_reference_joints(after)
        old, new = cameras
        projected, depth = old.project(points)
        current, depth_now = new.project(points)
        if min(depth.min(), depth_now.min()) <= 0 or np.max(np.linalg.norm(current - projected, axis=1)) > 1:
            return dict(ok=False, reason='use_a_stationary_view')
        return edge_follow(before.images[cam], after.images[cam], uv, projected[1] - projected[0], masks, radius)

    def region_motion(self, before, regions, background=None, *, cam='head'):
        """Measure short motion of many patches in one stationary RGB view.

        regions maps names to BEFORE [x0,y0,x1,y1] boxes, masks, or pairs of
        masks (before, after). Supply a textured static background box (or omit
        to auto-use pixels outside all dilated regions). This measures visible
        image motion, not contact or depth. Large deformations or occlusion can
        leave too few reliable features in a region.
        """
        flush = getattr(self, "_flush_batch", None)
        if callable(flush):
            flush()
        after = self.runtime.latest_snapshot()
        masks = []
        poses = []
        try:
            for snap in (before, after):
                camera = self.robot.all_cameras_for(snap).get(cam)
                if camera is None or cam not in snap.images or snap.images[cam].shape[:2] != (camera.height, camera.width):
                    return _AttrDict(ok=False, reason='view_unavailable')
                poses.append(camera.T_base_opt.copy())
                masks.append(self.robot.render_robot_mask(camera, snap))
        finally:
            self.robot.update_reference_joints(after)
        if not np.allclose(*poses, atol=.001, rtol=0.):
            return _AttrDict(ok=False, reason='use_a_stationary_view')
        bg_use = background
        if bg_use is None:
            import cv2 as _cv2

            img_b = before.images[cam]
            h_b, w_b = img_b.shape[:2]
            excl = np.zeros((h_b, w_b), dtype=np.uint8)
            for reg in (regions.values() if isinstance(regions, dict) else ()):
                arr = np.asarray(reg)
                if arr.shape == (h_b, w_b):
                    excl[arr.astype(bool)] = 1
                elif arr.shape == (2, h_b, w_b):
                    excl[arr[0].astype(bool)] = 1
                elif arr.shape == (4,) and np.isfinite(arr).all():
                    x0, y0, x1, y1 = np.rint(arr).astype(int)
                    x0, y0 = max(0, x0), max(0, y0)
                    x1, y1 = min(w_b, x1), min(h_b, y1)
                    if x1 > x0 and y1 > y0:
                        excl[y0:y1, x0:x1] = 1
            bg_mask = ~(_cv2.dilate(excl, np.ones((29, 29), dtype=np.uint8)) > 0)
            if int(np.count_nonzero(bg_mask)) < 64:
                return _AttrDict(ok=False, reason='provide_explicit_background_box')
            bg_use = bg_mask
        return _AttrDict(region_motion(before.images[cam], after.images[cam], regions, bg_use, masks))

    def check_follow(self, arm, before, point_before, point_after, *, axis=None, axis_after=None, noise_m=.002):
        """Compare measured landmark motion to a rigid grasp without moving.

        Immediately after an opposed lift, testing an independent central
        landmark also updates eligibility for explicit maintain_squeeze.
        """
        flush = getattr(self, "_flush_batch", None)
        if callable(flush):
            flush()
        after = self.runtime.latest_snapshot()
        result = measure_follow(before.arms[arm].grasp, after.arms[arm].grasp, point_before, point_after,
                                axis=axis, axis_after=axis_after, noise_m=noise_m)
        if result.get('ok') and result.get('landmark_motion') == 'consistent':
            self.act._recent_follow_confirmed[arm] = int(getattr(after, 'dispatch_count', 0))
        candidate = self.act._opposed_rise
        if (candidate is not None and axis is None and result.get('ok') and before.seq == candidate[0]
                and self.act._seq_unchanged_since(candidate[1].seq, after) and before.seq != after.seq):
            observed = np.asarray(point_after).reshape(3) - np.asarray(point_before).reshape(3)
            # A point on a moving hand would pass a follow check trivially.
            # Require a distinct landmark well inside the observed wrist span.
            for state, point in ((before, point_before), (after, point_after)):
                left, right = (state.arms[a].flange[:3, 3] for a in ('left', 'right'))
                line = left - right
                offset = np.asarray(point).reshape(3) - right
                fraction = offset @ line / max(1e-9, line @ line)
                if not .2 < fraction < .8:
                    return result
                pads = [xyz for hand in state.arms.values() for xyz in hand.finger_tips.values()]
                if not pads or np.min(np.linalg.norm(np.asarray(pads) - np.asarray(point).reshape(3), axis=1)) < 3 * noise_m:
                    return result
                reach = max(np.linalg.norm(xyz - hand.flange[:3, 3])
                            for hand in state.arms.values() for xyz in hand.finger_tips.values())
                if np.linalg.norm(offset - fraction * line) > max(reach, np.linalg.norm(line)):
                    return result
            # A second valid central landmark may contradict the first.
            # Revoke only pressure based on this same visual candidate.
            if self.act._paired_lift is candidate[1]:
                self.act._paired_lift = None
            if observed[2] < 4 * noise_m or np.linalg.norm(observed[:2]) > .3 * observed[2]:
                return result
            for side in ('left', 'right'):
                test = measure_follow(before.arms[side].grasp, after.arms[side].grasp, point_before, point_after,
                                      noise_m=noise_m)
                if (not test.get('ok') or not .8 <= test['follow_ratio'] <= 1.2
                        or test['mismatch_mm'] > 250 * observed[2]):
                    return result
            self.act._paired_lift = candidate[1]
            result['squeeze_available_mm'] = round(candidate[1].inset * 1000, 2)
        return result

    @property
    def table_z(self) -> float | None:
        """Measured support height in the base frame, or None until observed."""
        return self.robot.measured_table_z

    def held_face(self, arm: str, *, surface_normal=None, reset_reference=False, radius_m: float | None = None) -> dict[str, Any]:
        """Measure a broad back face in the grasp frame without moving.

        With a base-frame outward surface_normal, target_R aligns the visible
        face parallel to that plane. Use only if the working side is parallel;
        back_mm is NOT working depth. A missing fit gives ok=False.
        Set reset_reference after measuring a new stable grasp in free air.
        """
        flush = getattr(self, "_flush_batch", None)
        if callable(flush):
            flush()
        snap = self.runtime.latest_snapshot()
        result = held_face(self.robot, snap, arm, surface_normal=surface_normal)
        if result['ok'] and self.act._expected_holding.get(arm):
            if reset_reference or arm not in self.act._face_anchor:
                self.act._face_anchor[arm] = deepcopy(result)
        if result['ok'] and surface_normal is not None:
            if radius_m is not None and np.isfinite(radius_m) and float(radius_m) > 0.0:
                radius = float(radius_m)
            else:
                radius = 2. * max(result['visible_size_m'])
            result['work_plane'] = self.work_plane(arm, surface_normal, radius)
        return result

    def work_plane(self, arm, surface_normal, radius_m):
        """Fit head depth surrounding the grasp. Returned gap is to the grasp, NOT the tool tip.

        Set radius_m to cover a visible patch around the entire tool and the
        reach from the hand. Refit after travel. Validate this is the intended face.
        """
        flush = getattr(self, "_flush_batch", None)
        if callable(flush):
            flush()
        snap = self.runtime.latest_snapshot()
        cam = self.robot.cameras_for(snap).get('head')
        depth = snap.depth('head')
        if cam is None or depth is None or depth.shape != (cam.height, cam.width):
            return dict(ok=False, reason='head_depth_unavailable')
        stride = max(1, min(cam.height, cam.width)//200)
        v, u = np.mgrid[:cam.height:stride, :cam.width:stride]
        points = cam.unproject_pixels(u, v, depth)
        result = local_work_plane(points, snap.arms[arm].xyz, surface_normal, radius_m)
        result['dispatch'] = snap.dispatch_count
        return result

    def estimate_duration(self, ticks: int, *, waiting: bool = False) -> dict[str, Any]:
        """Estimate command-to-observation seconds from recent whole chunks, excluding deliberation."""
        history = [(n, t) for idle, n, t in getattr(self.runtime, 'motion_times', ()) if idle == waiting][-32:]
        if len(history) < 3 or ticks <= 0:
            return {'ok': False, 'reason': 'need_prior_motion_and_positive_ticks'}
        n, dt = np.asarray(history, dtype=float).T
        exact = dt[n == ticks][-4:]
        i, j = np.triu_indices(len(n), 1)
        different = np.abs(n[j] - n[i]) >= max(2, .25 * np.median(n))
        if len(exact) >= 3:
            durations = exact
        elif not different.any():
            if abs(np.median(n) - ticks) > .2 * ticks:
                return {'ok': False, 'reason': 'need_varied_chunk_lengths'}
            durations = dt
        else:
            rate = np.median((dt[j] - dt[i])[different] / (n[j] - n[i])[different])
            if rate <= 0:
                return {'ok': False, 'reason': 'timing_unstable'}
            durations = dt + rate * (ticks - n)
        estimate = float(np.median(durations))
        spread = float(np.median(np.abs(durations - estimate)))
        # Two endpoints fix a slope exactly. With few samples the median
        # deviation can vanish despite a large discrepancy on the third.
        jitter = float(np.quantile(np.abs(durations - estimate), .9 if len(durations) >= 5 else 1.))
        return dict(ok=estimate > 2 * jitter, seconds=round(estimate, 3), mad_s=round(spread, 3),
                    timing_error_s=round(jitter, 3),
                    matching_samples=len(exact), extrapolating=bool(ticks < n.min() or ticks > n.max()))

    def H_t(self, x: float, y: float) -> float:
        """Current workspace height at one base-frame (x, y), in meters."""
        return self.workspace_field.height_at(x, y)

    def track_tool_tip(self, arm, predicted_xyz=None, *, cams=None, surface_point=None,
                       surface_normal=None, assume_contact=False, **kwargs):
        """Inspect a tapered tip without changing its free-air calibration or dispatching a motion."""
        flush = getattr(self, "_flush_batch", None)
        if callable(flush):
            flush()
        snap = self.runtime.latest_snapshot()
        state = snap.arms[arm]
        if predicted_xyz is None:
            offset = self.act._held_tip_local.get(arm)
            if offset is None:
                return _AttrDict(ok=False, reason='provide_prediction_or_calibrate_in_air', steps=0)
            predicted_xyz = state.flange[:3, 3] + state.flange[:3, :3] @ offset
        models = self.robot.all_cameras_for(snap)
        other = 'left' if arm == 'right' else 'right'
        names = cams or ('head', other + '_wrist')
        views = {name: dict(image=snap.images[name], camera=models[name])
                 for name in names if name in snap.images and name in models}
        return _AttrDict(locate_tapered_tip(views, predicted_xyz, state.grasp[:3, 3], surface_point=surface_point,
                                            surface_normal=surface_normal, assume_contact=assume_contact, **kwargs))

    def __init__(self, robot: RobotSpec, cfg: dict[str, Any], rec: Records, runtime: Any = None):
        self.robot = robot
        self.cfg = cfg
        self.rec = rec
        self._effort_override: str | None = None
        self.sam3 = Sam3Client(cfg.get("sam3_url"))
        self.romav2 = RoMaV2Client(cfg.get("romav2_url"))
        self.workspace_field = WorkspaceElevationField(robot)
        self.perceive = CADPerception(robot, self.sam3, self.romav2, self.workspace_field)
        self.act = CADActionEngine(robot, self.perceive, runtime=runtime)
        self.preview_engine = CADPreviewEngine(robot, self.act)
        self.batch_compiler = ActionBatchCompiler(self, enabled=bool(cfg.get("batch_compiler", True)))
        self.speculative_compiler = self._build_speculative_compiler(cfg)
        self.perceive.bind(runtime, self.act)
        self.bind_runtime(runtime)

    def _build_speculative_compiler(self, cfg: dict[str, Any]) -> Any:
        try:
            repo_root = str(Path(__file__).resolve().parents[4])
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from robot_compiler.adapters.openrobotharness_s2 import ORHS2SpeculativeCompilerBridge  # type: ignore
            from robot_compiler.decision_clients import GeminiDecisionClient  # type: ignore

            enabled = bool(cfg.get("speculative_compiler", True))
            if "enable_decision_pass" in cfg:
                enable_dec = bool(cfg["enable_decision_pass"])
            else:
                enable_dec = False
            timeout_s = float(cfg.get("decision_timeout_s", 6.5))
            client = GeminiDecisionClient(timeout_s=timeout_s) if enable_dec else None
            return ORHS2SpeculativeCompilerBridge(
                self,
                enabled=enabled,
                enable_decision_pass=enable_dec,
                decision_client=client,
            )
        except Exception:
            return None

    def set_speculative_compiler(self, enabled: bool) -> dict[str, Any]:
        """Enable or disable the speculative kinematic+RGB prefix compiler."""
        if self.speculative_compiler is None:
            return {"ok": False, "enabled": False, "reason": "speculative_compiler_unavailable"}
        return self.speculative_compiler.set_enabled(enabled)

    def set_batch_compiler(self, enabled: bool) -> dict[str, Any]:
        """Enable or disable the deterministic pre-execution action batch compiler."""
        return self.batch_compiler.set_enabled(enabled)

    def _flush_batch(self) -> None:
        if getattr(self, "speculative_compiler", None) is not None:
            self.speculative_compiler.flush()
        if getattr(self, "batch_compiler", None) is not None:
            self.batch_compiler.flush()

    def bind_runtime(self, runtime: Any) -> None:
        global _ACTIVE_CTX
        self.runtime = runtime
        self._thread_observation = None
        self.act.bind_runtime(runtime)
        self.perceive.bind(runtime, self.act)
        _ACTIVE_CTX = self

    @functools.wraps(CADPerception.scan_scene)
    def scan_scene(self, *args: Any, **kwargs: Any) -> Any:
        self._flush_batch()
        return self.perceive.scan_scene(*args, **kwargs)

    @functools.wraps(CADPerception.locate_3d)
    def locate_3d(self, *args: Any, **kwargs: Any) -> Any:
        self._flush_batch()
        return self.perceive.locate_3d(*args, **kwargs)

    @functools.wraps(CADPerception.fit_axis_3d)
    def fit_axis_3d(self, *args: Any, **kwargs: Any) -> Any:
        self._flush_batch()
        return self.perceive.fit_axis_3d(*args, **kwargs)

    @functools.wraps(CADPerception.find_cavity_3d)
    def find_cavity_3d(self, *args: Any, **kwargs: Any) -> Any:
        self._flush_batch()
        return self.perceive.find_cavity_3d(*args, **kwargs)

    @functools.wraps(CADPerception.extract_surface_curve_3d)
    def extract_surface_curve_3d(self, *args: Any, **kwargs: Any) -> Any:
        self._flush_batch()
        return self.perceive.extract_surface_curve_3d(*args, **kwargs)

    @functools.wraps(CADPerception.triangulate)
    def triangulate(self, *args: Any, **kwargs: Any) -> Any:
        self._flush_batch()
        return self.perceive.triangulate(*args, **kwargs)

    @functools.wraps(CADPerception.wrist_stereo_3d)
    def wrist_stereo_3d(self, *args: Any, **kwargs: Any) -> Any:
        self._flush_batch()
        return self.perceive.wrist_stereo_3d(*args, **kwargs)

    @functools.wraps(CADPerception.calibrate_held_tip)
    def calibrate_held_tip(self, *args: Any, **kwargs: Any) -> Any:
        self._flush_batch()
        return self.perceive.calibrate_held_tip(*args, **kwargs)

    @functools.wraps(CADPerception.zoom)
    def zoom(self, *args: Any, **kwargs: Any) -> Any:
        self._flush_batch()
        return self.perceive.zoom(*args, **kwargs)

    @functools.wraps(CADPerception.active_observe)
    def active_observe(self, *args: Any, **kwargs: Any) -> Any:
        self._flush_batch()
        return self.perceive.active_observe(*args, **kwargs)

    @functools.wraps(CADPerception.measure)
    def measure(self, *args: Any, **kwargs: Any) -> Any:
        self._flush_batch()
        return self.perceive.measure(*args, **kwargs)

    @functools.wraps(CADPerception.compare_views)
    def compare_views(self, *args: Any, **kwargs: Any) -> Any:
        self._flush_batch()
        return self.perceive.compare_views(*args, **kwargs)

    @functools.wraps(CADPerception.align_held_to_target)
    def align_held_to_target(self, *args: Any, **kwargs: Any) -> Any:
        self._flush_batch()
        return self.perceive.align_held_to_target(*args, **kwargs)

    def relative_servo_align(
        self,
        arm: str,
        observations: dict[str, dict[str, Any]],
        *,
        axis_world: Any = None,
        lateral_only: bool = True,
        frame: str = "auto",
        gain: float = 0.85,
        max_step_m: float = 0.025,
        tol_px: float = 1.5,
        damping: float = 1e-4,
        execute: bool = True,
        auto_track: bool = False,
        max_iters: int = 2,
        ncc_min_score: float = 0.65,
        speed_scale: float = 0.45,
        gentle: bool = True,
        hold_ticks: int = 4,
        capture_views: bool = True,
    ) -> dict[str, Any]:
        """Same-frame multi-view relative visual servoing using exact distorted image Jacobians."""
        self._flush_batch()
        return _relative_servo_align(
            self,
            arm,
            observations,
            axis_world=axis_world,
            lateral_only=lateral_only,
            frame=frame,
            gain=gain,
            max_step_m=max_step_m,
            tol_px=tol_px,
            damping=damping,
            execute=execute,
            auto_track=auto_track,
            max_iters=max_iters,
            ncc_min_score=ncc_min_score,
            speed_scale=speed_scale,
            gentle=gentle,
            hold_ticks=hold_ticks,
            capture_views=capture_views,
        )

    @functools.wraps(CADPreviewEngine.preview)
    def preview(self, *args: Any, **kwargs: Any) -> Any:
        self._flush_batch()
        return self.preview_engine.preview(*args, **kwargs)

    @functools.wraps(CADActionEngine.move_to)
    def move_to(self, *args: Any, **kwargs: Any) -> Any:
        rem_kw = dict(kwargs)
        verify_mode = rem_kw.pop("verify_mode", None)
        if not rem_kw.get("dry_run", False):
            arm = args[0] if len(args) >= 1 else rem_kw["arm"]
            xyz_or_T = args[1] if len(args) >= 2 else rem_kw["xyz_or_T"]
            rem_kw.pop("arm", None)
            rem_kw.pop("xyz_or_T", None)
            if len(args) >= 3:
                rem_kw["grip"] = args[2]
            if len(args) >= 4:
                rem_kw["steps"] = args[3]
            if len(args) >= 5:
                rem_kw["capture_views"] = args[4]
            portal_explicit = "portal" in rem_kw
            if self.speculative_compiler is not None and self.speculative_compiler.active:
                if verify_mode is not None:
                    rem_kw["verify_mode"] = verify_mode
                return self.speculative_compiler.enqueue_move_to(
                    arm,
                    xyz_or_T,
                    post_hook=self._thread_feedback,
                    portal_explicit=portal_explicit,
                    **rem_kw,
                )
            if self.batch_compiler.active:
                return self.batch_compiler.enqueue_move_to(
                    arm,
                    xyz_or_T,
                    post_hook=self._thread_feedback,
                    portal_explicit=portal_explicit,
                    **rem_kw,
                )
        self._flush_batch()
        call_kw = {k: v for k, v in kwargs.items() if k != "verify_mode"}
        return self._thread_feedback(self.act.move_to(*args, **call_kw))

    @functools.wraps(CADActionEngine.jaw_extent)
    def jaw_extent(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self._flush_batch()
        return self.act.jaw_extent(*args, **kwargs)

    @functools.wraps(CADActionEngine.move_both)
    def move_both(self, *args: Any, **kwargs: Any) -> Any:
        verify_mode = kwargs.get("verify_mode")
        clean_kw = {k: v for k, v in kwargs.items() if k != "verify_mode"}
        if not clean_kw.get("dry_run", False):
            left = args[0] if len(args) >= 1 else clean_kw.get("left")
            right = args[1] if len(args) >= 2 else clean_kw.get("right")
            rem_kw = {k: v for k, v in clean_kw.items() if k not in ("left", "right")}
            if self.speculative_compiler is not None and self.speculative_compiler.active:
                if verify_mode is not None:
                    rem_kw["verify_mode"] = verify_mode
                return self.speculative_compiler.enqueue_move_both(left, right, **rem_kw)
            if self.batch_compiler.active:
                return self.batch_compiler.enqueue_move_both(left, right, **rem_kw)
        self._flush_batch()
        return self.act.move_both(*args, **clean_kw)

    @functools.wraps(CADActionEngine.bimanual_pull)
    def bimanual_pull(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.bimanual_pull(*args, **kwargs)

    @staticmethod
    def _strip_wp_verify_mode(wps: Any) -> list[Any]:
        out: list[Any] = []
        for w in list(wps or []):
            if isinstance(w, dict) and "verify_mode" in w:
                out.append({k: v for k, v in w.items() if k != "verify_mode"})
            else:
                out.append(w)
        return out

    @functools.wraps(CADActionEngine.move_both_chain)
    def move_both_chain(self, *args: Any, **kwargs: Any) -> Any:
        verify_mode = kwargs.get("verify_mode")
        clean_kw = {k: v for k, v in kwargs.items() if k != "verify_mode"}
        if not clean_kw.get("dry_run", False):
            wps = args[0] if len(args) >= 1 else clean_kw["waypoints"]
            rem_kw = {k: v for k, v in clean_kw.items() if k != "waypoints"}
            if self.speculative_compiler is not None and self.speculative_compiler.active:
                if verify_mode is not None:
                    rem_kw["verify_mode"] = verify_mode
                return self.speculative_compiler.enqueue_move_both_chain(wps, **rem_kw)
            if self.batch_compiler.active:
                return self.batch_compiler.enqueue_move_both_chain(self._strip_wp_verify_mode(wps), **rem_kw)
        self._flush_batch()
        if len(args) >= 1:
            call_args = (self._strip_wp_verify_mode(args[0]), *args[1:])
        else:
            call_args = args
            if "waypoints" in clean_kw:
                clean_kw["waypoints"] = self._strip_wp_verify_mode(clean_kw["waypoints"])
        return self.act.move_both_chain(*call_args, **clean_kw)

    @functools.wraps(CADActionEngine.move_chain)
    def move_chain(self, *args: Any, **kwargs: Any) -> Any:
        verify_mode = kwargs.get("verify_mode")
        clean_kw = {k: v for k, v in kwargs.items() if k != "verify_mode"}
        if not clean_kw.get("dry_run", False):
            arm = args[0] if len(args) >= 1 else clean_kw["arm"]
            wps = args[1] if len(args) >= 2 else clean_kw["waypoints"]
            rem_kw = {k: v for k, v in clean_kw.items() if k not in ("arm", "waypoints")}
            if self.speculative_compiler is not None and self.speculative_compiler.active:
                if verify_mode is not None:
                    rem_kw["verify_mode"] = verify_mode
                return self.speculative_compiler.enqueue_move_chain(
                    arm,
                    wps,
                    post_hook=self._thread_feedback,
                    **rem_kw,
                )
            if self.batch_compiler.active:
                return self.batch_compiler.enqueue_move_chain(
                    arm,
                    self._strip_wp_verify_mode(wps),
                    post_hook=self._thread_feedback,
                    **rem_kw,
                )
        self._flush_batch()
        if len(args) >= 2:
            call_args = (args[0], self._strip_wp_verify_mode(args[1]), *args[2:])
        else:
            call_args = args
            if "waypoints" in clean_kw:
                clean_kw["waypoints"] = self._strip_wp_verify_mode(clean_kw["waypoints"])
        return self._thread_feedback(self.act.move_chain(*call_args, **clean_kw))

    @functools.wraps(CADActionEngine.rotate_ee)
    def rotate_ee(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.rotate_ee(*args, **kwargs)

    @functools.wraps(CADActionEngine.handoff)
    def handoff(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.handoff(*args, **kwargs)

    @functools.wraps(CADActionEngine.move_point)
    def move_point(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.move_point(*args, **kwargs)

    @functools.wraps(CADActionEngine.trace_surface_3d)
    def trace_surface_3d(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.trace_surface_3d(*args, **kwargs)

    @functools.wraps(CADActionEngine.touch_probe)
    def touch_probe(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self._flush_batch()
        return self.act.touch_probe(*args, **kwargs)

    @functools.wraps(CADActionEngine.compliant_insert)
    def compliant_insert(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.compliant_insert(*args, **kwargs)

    @functools.wraps(CADActionEngine.seat_and_tug_check)
    def seat_and_tug_check(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.seat_and_tug_check(*args, **kwargs)

    @functools.wraps(CADActionEngine.guarded_hang_release)
    def guarded_hang_release(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.guarded_hang_release(*args, **kwargs)

    @functools.wraps(CADActionEngine.intercept_moving)
    def intercept_moving(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.intercept_moving(*args, **kwargs)

    @functools.wraps(CADActionEngine.grip)
    def grip(self, *args: Any, **kwargs: Any) -> Any:
        arm = args[0] if len(args) >= 1 else kwargs["arm"]
        rem_kw = dict(kwargs)
        rem_kw.pop("verify_mode", None)
        rem_kw.pop("arm", None)
        if len(args) >= 2:
            rem_kw["grip"] = args[1]
        elif "val" in rem_kw:
            rem_kw["grip"] = rem_kw.pop("val")
        if self.speculative_compiler is not None and self.speculative_compiler.active:
            return self.speculative_compiler.enqueue_effector(arm, **rem_kw)
        if self.batch_compiler.active:
            return self.batch_compiler.enqueue_effector(arm, **rem_kw)
        self._flush_batch()
        clean_kw = {k: v for k, v in kwargs.items() if k != "verify_mode"}
        return self.act.grip(*args, **clean_kw)

    @functools.wraps(CADActionEngine.hand)
    def hand(self, *args: Any, **kwargs: Any) -> Any:
        arm = args[0] if len(args) >= 1 else kwargs["arm"]
        val = args[1] if len(args) >= 2 else kwargs.get("val")
        rem_kw = {k: v for k, v in kwargs.items() if k not in ("arm", "val", "verify_mode")}
        rem_kw["hand"] = val
        if self.speculative_compiler is not None and self.speculative_compiler.active:
            return self.speculative_compiler.enqueue_effector(arm, **rem_kw)
        if self.batch_compiler.active:
            return self.batch_compiler.enqueue_effector(arm, **rem_kw)
        self._flush_batch()
        clean_kw = {k: v for k, v in kwargs.items() if k != "verify_mode"}
        return self.act.hand(*args, **clean_kw)

    @functools.wraps(CADActionEngine.hand_state)
    def hand_state(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self._flush_batch()
        return self.act.hand_state(*args, **kwargs)

    @functools.wraps(CADActionEngine.pad_geometry)
    def pad_geometry(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self._flush_batch()
        return self.act.pad_geometry(*args, **kwargs)

    @functools.wraps(CADActionEngine.step_hand_path)
    def step_hand_path(self, *args: Any, **kwargs: Any) -> Any:
        if not kwargs.get("dry_run", False):
            seq = args[0] if len(args) >= 1 else kwargs["seq"]
            rem_kw = {k: v for k, v in kwargs.items() if k != "seq"}
            if self.speculative_compiler is not None and self.speculative_compiler.active:
                return self.speculative_compiler.enqueue_dex_path(seq, **rem_kw)
            if self.batch_compiler.active:
                return self.batch_compiler.enqueue_dex_path(seq, **rem_kw)
        self._flush_batch()
        return self.act.step_hand_path(*args, **kwargs)

    @functools.wraps(CADActionEngine.step_hand_segments)
    def step_hand_segments(self, *args: Any, **kwargs: Any) -> Any:
        if not kwargs.get("dry_run", False):
            seq = args[0] if len(args) >= 1 else kwargs["seq"]
            segs = args[1] if len(args) >= 2 else kwargs["segments"]
            rem_kw = {k: v for k, v in kwargs.items() if k not in ("seq", "segments")}
            if self.speculative_compiler is not None and self.speculative_compiler.active:
                return self.speculative_compiler.enqueue_dex_segments(seq, segs, **rem_kw)
            if self.batch_compiler.active:
                return self.batch_compiler.enqueue_dex_segments(seq, segs, **rem_kw)
        self._flush_batch()
        return self.act.step_hand_segments(*args, **kwargs)

    @functools.wraps(CADActionEngine.hand_actuate)
    def hand_actuate(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.hand_actuate(*args, **kwargs)

    @functools.wraps(CADActionEngine.drive_opposition)
    def drive_opposition(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.drive_opposition(*args, **kwargs)

    @functools.wraps(CADActionEngine.finger_tips_3d)
    def finger_tips_3d(self, *args: Any, **kwargs: Any) -> dict[str, list[float]]:
        self._flush_batch()
        return self.act.finger_tips_3d(*args, **kwargs)

    @functools.wraps(CADActionEngine.align_opposing_tips)
    def align_opposing_tips(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.align_opposing_tips(*args, **kwargs)

    @functools.wraps(CADActionEngine.move_waist)
    def move_waist(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.move_waist(*args, **kwargs)

    @functools.wraps(CADActionEngine.set_torso)
    def set_torso(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.set_torso(*args, **kwargs)

    @functools.wraps(CADActionEngine.move_head)
    def move_head(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.move_head(*args, **kwargs)

    @functools.wraps(CADActionEngine.look_at)
    def look_at(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.look_at(*args, **kwargs)

    @functools.wraps(CADActionEngine.move_chassis)
    def move_chassis(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.move_chassis(*args, **kwargs)

    @functools.wraps(CADActionEngine.move_waist_chain)
    def move_waist_chain(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.move_waist_chain(*args, **kwargs)

    @functools.wraps(CADActionEngine.move_whole_body)
    def move_whole_body(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.move_whole_body(*args, **kwargs)

    @functools.wraps(CADActionEngine.set_history_capture)
    def set_history_capture(self, *args: Any, **kwargs: Any) -> dict[str, int]:
        return self.act.set_history_capture(*args, **kwargs)

    @functools.wraps(CADActionEngine.wait)
    def wait(self, *args: Any, **kwargs: Any) -> Any:
        steps = args[0] if len(args) >= 1 else kwargs.get("steps", 15)
        rem_kw = {k: v for k, v in kwargs.items() if k not in ("steps", "verify_mode")}
        if len(args) >= 2:
            rem_kw["capture_views"] = args[1]
        if self.speculative_compiler is not None and self.speculative_compiler.active:
            return self.speculative_compiler.enqueue_wait(steps=steps, **rem_kw)
        if self.batch_compiler.active:
            return self.batch_compiler.enqueue_wait(steps=steps, **rem_kw)
        self._flush_batch()
        clean_kw = {k: v for k, v in kwargs.items() if k != "verify_mode"}
        return self.act.wait(*args, **clean_kw)

    @functools.wraps(CADActionEngine.home)
    def home(self, *args: Any, **kwargs: Any) -> CADActReport:
        self._flush_batch()
        return self.act.home(*args, **kwargs)

    def get_effort(self) -> str:
        """Return the currently active or queued LLM reasoning effort level."""
        raw = self._effort_override if self._effort_override is not None else self.cfg.get("reasoning_effort")
        return str(raw or "high").strip().lower()

    def set_effort(self, effort: str) -> dict[str, Any]:
        """Switch LLM reasoning_effort for subsequent turns ('low', 'medium', 'high', 'xhigh')."""
        eff = str(effort or "").strip().lower()
        if eff not in ("low", "medium", "high", "xhigh"):
            raise ValueError(f"Unsupported reasoning effort {effort!r}; expected one of low, medium, high, xhigh")
        prev = self.get_effort()
        self.cfg["reasoning_effort"] = eff
        self._effort_override = eff
        return {"ok": True, "prev_effort": prev, "effort": eff}


def build_episode_context(robot: RobotSpec, cfg: dict[str, Any], rec: Records, runtime: Any = None) -> CADTwinContext:
    return CADTwinContext(robot=robot, cfg=cfg, rec=rec, runtime=runtime)


def __getattr__(name: str) -> Any:
    if _ACTIVE_CTX is not None and hasattr(_ACTIVE_CTX, name):
        return getattr(_ACTIVE_CTX, name)
    raise AttributeError(f"module 'cad' has no attribute {name!r}")


__all__ = [
    "CADActReport",
    "CADActionEngine",
    "CADMotionFault",
    "CADPerception",
    "CADPreviewEngine",
    "CADTwinContext",
    "WorkspaceElevationField",
    "build_episode_context",
]
