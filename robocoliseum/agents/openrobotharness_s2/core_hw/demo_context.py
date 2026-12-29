"""Season II task + embodiment capability card builder for the VLM actor (no demo video)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from .state import ARMS, Snapshot
from .urdf_spec import RobotSpec


def _r3(vals: Any) -> list[float]:
    return [round(float(x), 4) for x in vals]


def build_task_card(robot: RobotSpec, snap: Snapshot) -> str:
    """Build the initial Season II scene brief + multi-embodiment hardware card."""
    spec = robot.cfg_spec
    views = [c for c in ("head", "left_wrist", "right_wrist") if c in snap.images]
    calibrated = robot.cameras_for(snap)
    cal_cams = [c for c in views if c in calibrated and snap.depth(c) is not None]
    uncal_cams = [c for c in views if c not in calibrated]
    all_cam_models = robot.all_cameras_for(snap)
    stereo_cams = [c for c in views if c in all_cam_models]

    arms_info: dict[str, Any] = {}
    for arm in ARMS:
        st = snap.arms[arm]
        a_entry: dict[str, Any] = {
            "grasp_xyz": _r3(st.grasp[:3, 3]),
            "tip_xyz": _r3(st.tip[:3, 3]),
            "flange_xyz": _r3(st.flange[:3, 3]),
            "grip_open_frac": round(float(st.grip), 3),
        }
        if spec.is_dex_hand:
            a_entry["finger_tips_xyz"] = robot.finger_tips_xyz(arm, st.joints, st.raw_effector)
        arms_info[arm] = a_entry

    emb_info: dict[str, Any] = {
        "robot_config": robot.robot_config,
        "robot_type": snap.robot_type or spec.robot_type,
        "ee_type": snap.ee_type or spec.ee_type,
        "frame": "base_link (+X forward, +Y left, +Z up)",
        "arm_dof": spec.arm_dof,
        "movable_arms": list(spec.movable_arms),
        "effector_dim": spec.eff_dim,
        "is_dex_hand": spec.is_dex_hand,
        "preferred_pitches_deg": list(spec.preferred_pitches_deg),
        "symmetric_jaw_180deg": bool(spec.symmetric_jaw),
        "jaw_max_m": round(robot.jaw_max_m, 4),
        "grasp_offset_from_flange": _r3(robot.grasp_offset_xyz),
        "waist_dof": spec.waist_dim if getattr(snap, "allow_waist", True) else 0,
        "head_dof": spec.head_dim if getattr(snap, "allow_head", True) else 0,
        "has_chassis_wheels": (spec.chassis_dim > 0) and bool(getattr(snap, "allow_chassis", True)),
        "table_z_m": round(robot.measured_table_z, 4) if robot.measured_table_z is not None else None,
        "calibrated_depth_cams": cal_cams,
        "calibrated_rgb_only_cams": [c for c in views if c in calibrated and c not in cal_cams],
        "native_image_wh": {c: list(snap.images[c].shape[1::-1]) for c in views},
        "rgb_only_uncalibrated_cams": uncal_cams,
        "stereo_3d_cams": stereo_cams if len(stereo_cams) >= 2 else [],
        "api_signatures": {
            "locate_3d": "cad.locate_3d(target, cam='auto', cams=None, min_score=0.0, queue_view=False, erode_px=2, foreground_bias=False)",
            "solve_ik": "robot.solve_ik(arm, T_des, q_seed, offset_local=None, *, q_waist=None, refine=False, bounded=True, pos_tol_m=0.005, rot_tol_rad=0.08)",
            "fk": "robot.fk(arm, q, offset_local=None, *, q_waist=None)",
        },
    }
    if not spec.is_dex_hand:
        emb_info["grip_polarity"] = (
            "0.0 = fully closed/clamped, 1.0 = fully open "
            "(omit left_grip/right_grip during carry/body moves to preserve latched grasp)"
        )
        if spec.arm_dof == 6 and spec.waist_dim == 0 and spec.chassis_dim == 0:
            emb_info["fixed_base_6dof_note"] = (
                "Fixed-base 6-DOF arm reach limit: keep targets within x <= 0.78 m "
                "(objects pushed past 0.80 m or off table edges cannot be recovered by waist/chassis). "
                "Press/actuate controls strictly along their surface normal without outward horizontal shear. "
                "On elevated work surfaces, avoid pitch > 75 deg and prefer keep_orientation=True in trace_surface_3d."
            )
        if robot.robot_config == "agilex":
            emb_info["jaw_geometry_note"] = (
                "23.4 mm wide flat trapezoidal finger pads: in tight spacing (adjacent parts/slots), "
                "pre-close jaws before descending and align u_jaw along the wide clearance channel."
            )
        elif "omnipicker" in robot.robot_config:
            emb_info["jaw_geometry_note"] = (
                "140 mm wide asymmetric jaws (19 mm narrow inner finger vs 59 mm wide curved outer scoop): "
                "pre-shape to grip=0.35..0.55 before descending into cluttered/tightly spaced fixtures instead of inserting fully open."
            )
    if emb_info["has_chassis_wheels"]:
        # Concise mobile-manipulation physics note gated strictly to wheeled embodiments.
        emb_info["mobile_base_note"] = (
            "Wheeled whole-body coordination notes: "
            "(1) Real-time moving streams advance in wall-clock time even during deliberation: "
            "sample 2-3 frames in ONE cell and call cad.intercept_moving(arm, samples, lift_dz_m=0.14) "
            "within central reach, using distinct visible features when top surfaces look uniform. "
            "(2) Distant fixtures + nearby items: FIRST finish and settle the base approach facing the fixture "
            "BEFORE picking up nearby items to carry or insert; clamp firmly (grip=0.0), lift clear before entry, "
            "and rotate strictly about the measured shaft/slot pivot via cad.rotate_ee(arm, axis, angle_rad, local_axis=False, pivot_xyz=..., speed_scale=0.5), never around the wrist flange. "
            "(3) Elevated carry & tight placement: wheel_limit checks low floor obstacles (z < 0.30 m), NOT upper counter edges or tall vertical structures. "
            "Tuck loaded arms high and close while driving or working with the other arm. "
            "Verify tight openings from an orthogonal wrist view before straight vertical entry and partial-open withdrawal. "
            "(4) Mobile/wheeled platforms: approach squarely clear of vertical frames/handles, hover and release loads gently just above the wheel-supported center "
            "without pressing downward or loading overhanging edges, and push symmetrically along the rolling axis. "
            "(5) Vertical surface wiping: clamp flat tools firmly (grip=0.0), keep light normal press (2-5 mm past contact), and on TOOL_FACE_SHIFT retract along the surface normal to reduce press depth or re-seat grip before continuing."
        )
    if spec.is_dex_hand:
        emb_info["api_signatures"].update(
            {
                "build_wuji_hand_pose": "robot.build_wuji_hand_pose(arm, val=None, *, curl=None, thumb=None, index=None, middle=None, ring=None, pinky=None, spread=None, base_q20=None)",
                "pad_geometry": "cad.pad_geometry(arm, contacts=None, *, pairs=(), hand=None, joints=None)  # hand accepts preset str/dict or 20-DOF vector",
                "step_hand_segments": "cad.step_hand_segments(seq, segments, *, frame='grasp', approach='auto', free_roll=False, dry_run=False, min_clearance_m=None, capture_views=True, capture_history=True, pad_pairs=None)",
            }
        )
        emb_info["hand_presets"] = [
            "open",
            "power",
            "pinch",
            "pinch_ready",
            "tripod",
            "scoop",
            "oppose_ready",
            "oppose_wide",
            "oppose_close",
        ]
        emb_info["finger_frames"] = ["palm", "pinch", "thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"]
        emb_info["scripted_hand_control"] = (
            "Use cad.move_to / cad.move_chain / cad.move_both_chain with chiral hand presets, frame='pinch', and merged "
            "hand= / hold_ticks= (or cad.bimanual_pull for synchronized two-arm tensioning) for standard reach, grasp, "
            "lift, transport, and bimanual layer turning—when hand=None, move_chain/move_both_chain LOCK and hold the "
            "exact latched hand_state() 20-DOF finger command unchanged so you can safely carry after a custom grasp in 1 dispatch. "
            "For opposing-finger insertion or dual-opening hinged mechanisms, use cad.align_opposing_tips + cad.drive_opposition. "
            "Reserve cad.step_hand_segments(seq, segments, dry_run=True) (up to hand_state()['max_ticks']<=160 ticks—on "
            "flexible/deformable materials, batch full multi-waypoint strokes 40-160 ticks per dispatch to stay well under "
            "episode dispatch-penalty cliffs, "
            "default capture_history=True) / cad.step_hand_path for multi-digit in-hand re-indexing or sliding that "
            "presets and chains cannot express: read s=snap() for measured joints and "
            "h=cad.hand_state() for held commands, joint order, bounds and tick limit. "
            "cad.pad_geometry(arm, {'thumb': observed_xyz}, pairs=[('thumb','index')], hand=q20, joints=qa) "
            "returns the nearest modeled distal surface and mesh separation in base_link; omit joints and hand to measure current geometry. "
            "Design a short contact phase in Python (separate supporting and moving digits). Interpolate from held commands within max_step_rad. "
            "cad.step_hand_path(h['seq'], right_hand=H_by_20, right_arm=H_by_arm_dof, dry_run=True) "
            "checks your exact joint samples. Left channels are analogous; omit any channel you want to keep at its command. "
            "Execute the checked phase and inspect the new snapshot, pad_feedback and visible object motion before replanning."
        )
        emb_info["finger_kinematics_note"] = (
            "Opposing grip / dual-opening insertion: thread THUMB + ONE opposing finger "
            "(index/middle) of the SAME hand into distinct openings along the opening-plane normal via "
            "cad.align_opposing_tips(arm, thumb_xyz, finger_xyz, approach_axis=..., finger='index', "
            "insert_depth_m=..., pre_offset_m=...) (never insert one digit through both openings). "
            "If a helper hand elevates or stabilizes a loose hinged object in free air for unobstructed access, "
            "OPEN and retract the helper hand clear of moving parts BEFORE calling cad.drive_opposition(...) "
            "so the helper hand does not block actuation. cad.finger_tips_3d(arm) measures "
            "live contact pads; use hand= for candidate poses. For a numeric (5,4,3) array use "
            "robot.finger_array(arm,q_arm,q_hand20,local=True) in flange coordinates; "
            "rows thumb through pinky, columns link2/3/4/pad. In robot.finger_links_xyz(arm, "
            "q_arm, q_hand20, include_pad=True), values are nested dicts, not vectors. "
            "After engaging, cad.drive_opposition(arm, delta_m, finger='index', pivot_xyz=None, "
            "plane_normal=None, return_delta_m=None, cycles=1, hold_ticks=4, capture_history=None, dry_run=False) "
            "changes distal span in short strokes (+spread/-close); pass cycles>1 (with optional return_delta_m) "
            "to execute repeated open/close strokes in ONE dispatch with mid-chunk history capture. "
            "Give a measured pivot and normal for a hinged arc. Check extra measured_delta_mm, "
            "normal_delta_mm and radial_delta_mm (thumb then finger) against visible mechanism motion. "
            "Finger spread alone cannot verify actuation. If blocked, free the moving part from the supporting hand. "
            "On a cycling mechanism, motion while seating fingers is not the working stroke. "
            "Once both fingers are secure, verify a full working cycle between distinct extremes "
            "while maintaining engagement. Use fresh views at each reversal; re-seat if one side slips."
        )

    card = {
        "task_name": snap.task_name,
        "instruction": snap.prompt,
        "segments": list(snap.segments or []),
        "embodiment": emb_info,
        "current_state": {
            "arms": arms_info,
            "waist_q": _r3(snap.waist) if snap.waist.size else [],
            "head_q": _r3(snap.head) if snap.head.size else [],
            "chassis_delta": _r3(snap.chassis) if snap.chassis.size else [],
        },
        "dispatch_economy": (
            "Stage budgets can be tight (12-16 dispatches). Each simulator action call (`move_to`/`move_both`/`bimanual_pull`/"
            "`move_chain`/`move_point`/`grip`/`hand`/`hand_actuate`/`rotate_ee`/`compliant_insert`/`seat_and_tug_check`/"
            "`guarded_hang_release`/`intercept_moving`/`set_torso`/`look_at`/`move_waist`/`move_head`/`move_chassis`/"
            "`move_whole_body`) executes one or more action chunks. Use dry_run on chains for planned ticks. "
            "Avoid standalone `cad.grip`, `cad.hand`, or `cad.wait` dispatches: merge grip/hand changes, `waist`, and contact/grasp/release/final settle `hold_ticks` "
            "into `cad.move_chain(...)` / `cad.move_both_chain(...)` (skip `hold_ticks` on empty-air hovers; locks exact custom 20-DOF `hand_state()` fingers when `hand=None` "
            "and defaults `capture_history=True` on multi-waypoint/grip/waist chains), omit explicit `steps=` in free space. "
            "For clear rigid grasps and placements with calibrated depth (`>= 10 mm` clearance), batch travel, pre-shape, grasp and test-lift (and carry, place, release and clear) into 1-2 checked chains (`3-5` dispatches per cycle); on flexible/deformable materials, batch `40-120` tick multi-waypoint phases (`move_both_chain`/`bimanual_pull`/`step_hand_segments` up to `160` ticks) to avoid `60+` micro-dispatch budget cliffs; reserve short closed-loop `< 5 cm` segments strictly for tight-clearance (`< 10 mm`) mating/insertion, uncalibrated RGB-only contact, or multi-finger in-hand re-indexing. "
            "For bilateral palm loads, translate cleanly over the table interior via `cad.move_both_chain(..., maintain_squeeze=True)` (keep `x` inside support, lift `>= 10-14 cm`, lower to `2-3 cm` above target before opening; use `q_waist` only if target exceeds arm lateral reach) after confirming `squeeze_available_mm > 0`. Pair helper camera/waist motion with the main arm via "
            "`move_both` / `move_whole_body`, combine mobile-base + torso + gaze + arms into `cad.move_whole_body(...)`, "
            "prefer ONE `cad.compliant_insert(...)` (defaults `capture_history=True`, returns `lateral_offset_3d_mm` + `recommended_action`) over repeated short manual insertion nudges, "
            "use `cad.rotate_ee(..., settle_ticks=...)` to pour and settle in 1 dispatch, "
            "`cad.guarded_hang_release(...)` to drop/catch/open/clear both wrists, `cad.seat_and_tug_check(...)` for gentle "
            "5-15 mm engagement checks, `cad.intercept_moving(...)` for velocity-lead moving grasp, and `capture_history=True` "
            "to inspect mid-chunk frames at 0 extra dispatches. Call `finish()` immediately once all physical goals are verified. "
            "Perception (`scan_scene`, `locate_3d(..., cam='auto')`, `fit_axis_3d`, `find_cavity_3d`, `extract_surface_curve_3d`, "
            "`align_held_to_target`, `measure`, `zoom`, `preview`, `robot.solve_ik_adaptive`) uses 0 dispatches."
        ),
    }
    return (
        "TASK BRIEF & EMBODIMENT CARD (RoboColiseum Season II — Live Scene Only, Zero Demo Prior)\n"
        "```json\n"
        + json.dumps(card, indent=2, ensure_ascii=False)
        + "\n```"
    )
