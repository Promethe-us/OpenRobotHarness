"""Unit tests for standalone `robot_compiler` (pure RGB, zero 2.5D, zero network)."""

from __future__ import annotations

import numpy as np
import pytest

from robot_compiler import (
    CompilerConfig,
    DecisionResult,
    SourceSpan,
    SpeculativeRobotCompiler,
    SpeculativeStop,
    StageOp,
    make_dex_fingertips_3d,
    make_dex_skeleton_3d,
    make_gripper_inner_wall_3d,
    resolve_gripper_profile,
)
from robot_compiler.contracts import PlannedRollout, StageKinState
from robot_compiler.adapters.mock_rig import (
    MockActionHost,
    MockCameraRig,
    MockKinematicAdapter,
    make_jaw_wireframe_3d,
)
from robot_compiler.adapters.openrobotharness_s2 import ORHS2CameraRigAdapter, project_camera_model
from robot_compiler.decision_clients import MockDecisionClient, build_decision_prompt_and_questions
from robot_compiler.frontend_ast import instrument_cell_ast
from robot_compiler.ir_passes import PlanCache, annotate_intents_and_contact, plan_with_auto_bisect
from robot_compiler.prefix_policy import DeadlockTracker, PrefixPolicyConfig, compute_tail_probs, select_commit_prefix
from robot_compiler.zoom_renderer import (
    ZoomRendererConfig,
    _crop_and_resize,
    compute_locked_roi,
    partition_stage_zones,
    render_conflict_card,
    render_multi_view_zoom,
)


def _mk_ops(points: list[tuple[float, float, float]], *, grip_at: dict[int, float] | None = None, arm: str = "right") -> list[StageOp]:
    grip_at = grip_at or {}
    ops: list[StageOp] = []
    for i, xyz in enumerate(points, start=1):
        kw: dict = {"xyz_or_T": list(xyz)}
        if i in grip_at:
            kw["grip"] = grip_at[i]
        ops.append(
            StageOp(
                op_id=i,
                span=SourceSpan(stage_id=f"S{i}", lineno=i + 1, end_lineno=i + 1, snippet=f"cad.move_to('{arm}', p{i})"),
                kind="single_arm",
                arm=arm,
                intent="AUTO",
                kwargs=kw,
                target_xyz=np.asarray(xyz, dtype=np.float64),
            )
        )
    return ops


def test_ast_instrumentation_and_deferred_print_truncation() -> None:
    code = (
        "p1, p2, p3 = [1,0,0], [2,0,0], [3,0,0]\n"
        "r1 = cad.move_to('right', p1)\n"
        "print('after1', r1)\n"
        "r2 = cad.move_to('right', p2)\n"
        "print('after2', r2)\n"
        "cad.move_to('right', p3)\n"
        "print('after_all')\n"
    )
    out = instrument_cell_ast(code)
    assert "__rc_stage__" in out
    assert "__rc_defer_print__" in out
    assert "cad.move_to('right', p1)" in out

    # Run inside a tiny mock compiler that truncates after S2
    rig = MockCameraRig()
    kin = MockKinematicAdapter()
    host = MockActionHost()
    client = MockDecisionClient(
        commit_probs={0: 0.0, 1: 0.0, 2: 0.92, 3: 0.08},
        stage_safe_probs={1: 0.96, 2: 0.94, 3: 0.12},
        stop_reason="MISALIGNED",
    )
    comp = SpeculativeRobotCompiler(kin, rig, host, client, config=CompilerConfig(enable_decision_pass=True, raise_on_truncate_mid_cell=False))

    printed: list[str] = []

    class _FakeCad:
        def move_to(self, arm, xyz):
            return comp.enqueue("single_arm", arm=arm, kwargs={"xyz_or_T": xyz}, target_xyz=np.array([0.6, 0.08, 0.78]))

    ns = {
        "cad": _FakeCad(),
        "__rc_stage__": comp.run_stage,
        "__rc_defer_print__": comp.defer_print,
        "print": lambda *a: printed.append(" ".join(str(x) for x in a)),
    }
    with comp.cell_scope():
        exec(compile(out, "<cell>", "exec"), ns, ns)
    assert printed == ["after1 {'ok': True, 'stage': 'S1'}", "after2 {'ok': True, 'stage': 'S2'}"]
    assert "after_all" not in printed
    assert comp.last_receipt is not None
    assert comp.last_receipt.executed_stages == ["S1", "S2"]
    assert comp.last_receipt.stopped_before_stage == "S3"
    assert comp.last_receipt.stopped_before_line == 6

    # Full commit prints trailing `after_all` in exact order
    printed.clear()
    client_all = MockDecisionClient(
        commit_probs={0: 0.0, 1: 0.0, 2: 0.0, 3: 1.0},
        stage_safe_probs={1: 0.96, 2: 0.94, 3: 0.92},
        stop_reason="ALL_SAFE",
    )
    comp_all = SpeculativeRobotCompiler(kin, rig, MockActionHost(), client_all, config=CompilerConfig(raise_on_truncate_mid_cell=False))

    class _FakeCadAll:
        def move_to(self, arm, xyz):
            return comp_all.enqueue("single_arm", arm=arm, kwargs={"xyz_or_T": xyz}, target_xyz=np.array([0.6, 0.08, 0.78]))

    ns_all = {
        "cad": _FakeCadAll(),
        "__rc_stage__": comp_all.run_stage,
        "__rc_defer_print__": comp_all.defer_print,
        "print": lambda *a: printed.append(" ".join(str(x) for x in a)),
    }
    with comp_all.cell_scope():
        exec(compile(out, "<cell>", "exec"), ns_all, ns_all)
    assert printed[-1] == "after_all"


def test_ir_intent_annotation_and_auto_bisect_and_plan_cache() -> None:
    ops = _mk_ops(
        [(0.60, 0.08, 0.85), (0.60, 0.08, 0.76), (0.60, 0.08, 0.76), (0.60, 0.08, 0.90), (0.60, 0.35, 0.82)],
        grip_at={3: 0.0},
    )
    annotate_intents_and_contact(ops, initially_holding={"right": False})
    assert ops[2].intent == "GRASP_CLOSE"
    assert ops[2].after_contact is False
    assert ops[3].after_contact is True
    assert ops[4].after_contact is True

    # Plan cache hit avoids redundant dry_plan call
    kin = MockKinematicAdapter(max_ticks_per_batch=300, ticks_per_op=25)
    cache = PlanCache()
    r1, c1 = plan_with_auto_bisect(kin, ops, cache)
    r2, c2 = plan_with_auto_bisect(kin, ops, cache)
    assert r1.ok_prefix_len == 5 and len(c1) == 1
    assert r2 is r1 and len(c2) == 1
    assert kin.dry_plan_calls == 1

    # Auto-bisect triggers on batch tick overflow
    kin_tight = MockKinematicAdapter(max_ticks_per_batch=70, ticks_per_op=25)
    r_bi, chunks = plan_with_auto_bisect(kin_tight, ops, PlanCache())
    assert r_bi.ok_prefix_len == 2
    assert len(chunks) == 2 and len(chunks[0]) == 2 and len(chunks[1]) == 3


def test_zoom_renderer_locked_roi_oov_and_fisheye() -> None:
    rig = MockCameraRig(fisheye_wrist=True)
    kin = MockKinematicAdapter()
    ops = _mk_ops([(0.60, 0.08, 0.86), (0.60, 0.08, 0.77), (0.60, 0.08, 0.76)], grip_at={3: 0.0})
    annotate_intents_and_contact(ops, initially_holding={"right": False})
    rollout = kin.dry_plan(ops)
    zones = render_multi_view_zoom(rig, ops, rollout, table_z=kin.table_z(), cfg=ZoomRendererConfig(tile_w=320, tile_h=240))
    assert len(zones) == 1
    z = zones[0]
    assert "head" in z.cameras_used
    assert "right_wrist" in z.cameras_used
    assert "left_wrist" in z.cameras_used
    # Head ROI must be tighter than full 640x400 image
    u0, v0, u1, v1 = z.rois["head"]
    assert (u1 - u0) < 640 or (v1 - v0) < 400
    assert z.filmstrip_rgb.shape[0] > 240 and len(z.filmstrip_jpeg) > 1000
    unknown = render_multi_view_zoom(rig, ops, rollout, table_z=None)
    heights = [s for s in unknown[0].decision_image_labels if "h_table=" in s]
    assert heights and all("h_table=unknown" in s for s in heights)

    # Out-of-view stage in stationary opposite wrist marks OOV cleanly; moving own_wrist is ALWAYS ref-only
    assert all(zones[0].oov_flags.get(("right_wrist", col), False) for col in (1, 2, 3))
    assert any("BASELINE — right_wrist Clean(t0)" in lbl for lbl in z.decision_image_labels)
    assert all("right_wrist" not in lbl for lbl in z.decision_image_labels if "STAGE " in lbl)
    ops_far = _mk_ops([(0.60, 0.08, 0.76), (0.35, -0.35, 1.15)])
    rollout_far = kin.dry_plan(ops_far)
    zones_far = render_multi_view_zoom(
        rig,
        ops_far,
        rollout_far,
        table_z=kin.table_z(),
        cfg=ZoomRendererConfig(zone_split_dist_m=1.0),
    )
    assert any(zones_far[0].oov_flags.get(("right_wrist", col), False) for col in (1, 2))

    # Pinhole / fisheye projection check: projecting point & verifying finite pixel
    cam_w = rig.cams["right_wrist"]
    uv, zc, front = rig.project("right_wrist", np.array([[0.60, 0.08, 0.75]]))
    assert front[0] and zc[0] > 0.1 and np.all(np.isfinite(uv))


def test_prefix_policy_tail_prob_contact_deadlock_and_fallback() -> None:
    ops = _mk_ops([(0.6, 0.08, 0.85), (0.6, 0.08, 0.77), (0.6, 0.08, 0.76), (0.6, 0.08, 0.90)], grip_at={3: 0.0})
    annotate_intents_and_contact(ops, initially_holding={"right": False})

    tails = compute_tail_probs({0: 0.02, 1: 0.05, 2: 0.03, 3: 0.35, 4: 0.55}, 4)
    assert abs(tails[3] - 0.90) < 1e-6
    assert abs(tails[4] - 0.55) < 1e-6

    # Tail(3)=0.90 >= 0.85, Tail(4)=0.55 < 0.92 => commit S1..S3
    dec = DecisionResult(
        commit_probs={0: 0.02, 1: 0.05, 2: 0.03, 3: 0.35, 4: 0.55},
        stage_safe_probs={1: 0.97, 2: 0.95, 3: 0.91, 4: 0.40},
        calibration_ok_prob=0.95,
        stop_reason="POST_CONTACT_VERIFY",
    )
    cd = select_commit_prefix(ops, dec, config=PrefixPolicyConfig(policy_mode="tail_prob", tau_base=0.85, tau_post_contact=0.92))
    assert cd.k_star == 3 and cd.stop_reason == "POST_CONTACT_VERIFY"

    # Calibration drift overrides to k*=0
    dec_drift = DecisionResult(commit_probs={4: 1.0}, calibration_ok_prob=0.10, stop_reason="ALL_SAFE")
    cd_d = select_commit_prefix(ops, dec_drift)
    assert cd_d.k_star == 0 and cd_d.stop_reason == "CALIBRATION_DRIFT"

    # Timeout fallback gracefully passes Pass-1 verified prefix
    dec_to = DecisionResult(commit_probs={4: 1.0}, fallback="timeout")
    cd_to = select_commit_prefix(ops, dec_to)
    assert cd_to.k_star == 4 and "timeout" in cd_to.advisory

    # Anti-deadlock triggers on second consecutive occluded k*=0
    dl = DeadlockTracker()
    occ = select_commit_prefix(ops, DecisionResult(commit_probs={0: 1.0}, stop_reason="OCCLUDED_UNCERTAIN"))
    assert dl.record("k1", occ) == ""
    assert "ANTI_DEADLOCK" in dl.record("k1", occ)

    # Relative noul cliff detector stops cleanly even when absolute noul >= floor
    dec_cliff = DecisionResult(
        commit_probs={4: 0.90, 3: 0.10},
        stage_safe_probs={1: 0.88, 2: 0.85, 3: 0.45, 4: 0.40},
        calibration_ok_prob=0.95,
        stop_reason="ALL_SAFE",
    )
    cd_cliff = select_commit_prefix(
        ops,
        dec_cliff,
        config=PrefixPolicyConfig(
            policy_mode="tail_prob",
            tau_base=0.55,
            tau_post_contact=0.60,
            stage_noul_floor=0.35,
            use_noul_cliff=True,
            noul_drop_delta=0.28,
            noul_drop_ceiling=0.55,
        ),
    )
    assert cd_cliff.k_star == 2
    cd_nocliff = select_commit_prefix(
        ops,
        dec_cliff,
        config=PrefixPolicyConfig(
            policy_mode="tail_prob",
            tau_base=0.55,
            tau_post_contact=0.60,
            stage_noul_floor=0.35,
            use_noul_cliff=False,
        ),
    )
    assert cd_nocliff.k_star == 4


def test_end_to_end_speculative_truncate_and_clean_commit() -> None:
    rig = MockCameraRig()
    kin = MockKinematicAdapter()
    host = MockActionHost()
    ops = _mk_ops(
        [(0.60, 0.08, 0.85), (0.60, 0.08, 0.80), (0.60, 0.08, 0.76), (0.60, 0.20, 0.76), (0.60, 0.20, 0.85), (0.60, 0.20, 0.90)],
        grip_at={3: 0.0},
    )

    # 1) Truncation at S4: commits S1..S3 in 1 dispatch, queues 1 conflict image
    client_trunc = MockDecisionClient(
        commit_probs={0: 0.0, 1: 0.0, 2: 0.0, 3: 0.92, 4: 0.05, 5: 0.02, 6: 0.01},
        stage_safe_probs={1: 0.98, 2: 0.96, 3: 0.94, 4: 0.15, 5: 0.20, 6: 0.40},
        stop_reason="MISALIGNED",
    )
    comp = SpeculativeRobotCompiler(kin, rig, host, client_trunc, config=CompilerConfig(enable_decision_pass=True))
    rec = comp.compile_and_commit(ops)
    assert rec.executed_stages == ["S1", "S2", "S3"]
    assert rec.stopped_before_stage == "S4"
    assert rec.stopped_before_line == 5
    assert rec.dispatches == 1
    assert rec.conflict_image is not None
    assert len(host.visual_feedback) == 1

    # 2) Clean commit: all 6 stages execute in 1 dispatch with 0 extra images pushed
    host2 = MockActionHost()
    client_ok = MockDecisionClient(commit_probs={6: 0.96, 5: 0.04}, stage_safe_probs={k: 0.97 for k in range(1, 7)})
    comp2 = SpeculativeRobotCompiler(kin, rig, host2, client_ok, config=CompilerConfig(enable_decision_pass=True))
    rec2 = comp2.compile_and_commit(ops)
    assert rec2.executed_stages == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert rec2.stopped_before_stage is None
    assert rec2.conflict_image is None
    assert len(host2.visual_feedback) == 0

    # 3) Kinematic failure at S1 skips Decision Model completely
    kin_fail = MockKinematicAdapter(fail_at_op_index=0)
    client_spy = MockDecisionClient()
    host3 = MockActionHost()
    comp3 = SpeculativeRobotCompiler(kin_fail, rig, host3, client_spy, config=CompilerConfig(enable_decision_pass=True))
    rec3 = comp3.compile_and_commit(ops)
    assert rec3.stop_reason == "KINEMATIC_ERROR" and rec3.dispatches == 0
    assert len(client_spy.calls) == 0
    assert rec3.alternatives


def test_decision_prompt_schema_and_orhs2_camera_adapter() -> None:
    txt, qs = build_decision_prompt_and_questions(
        task_text="Insert plug",
        stage_manifest=[
            {"id": "S1", "line": 2, "intent": "APPROACH", "after_contact": False, "summary": "move above"},
            {"id": "S2", "line": 3, "intent": "GRASP_CLOSE", "after_contact": False, "summary": "close"},
        ],
        zone_descriptions=["Zone 1 (tight)"],
        has_t0_arm_check=True,
    )
    assert "S1 [L2]" in txt and "S2 [L3]" in txt
    assert qs["commit_prefix"]["type"] == "choice"
    assert set(qs["commit_prefix"]["criteria"].keys()) == {"COMMIT_0", "COMMIT_1", "COMMIT_2"}
    assert qs["stage_1_safe"]["type"] == "noul"
    assert qs["calibration_ok"]["type"] == "noul"
    assert qs["stop_reason"]["type"] == "choice"

    # Smoke test ORHS2CameraRigAdapter with synthetic ctx confirming zero depth calls
    class _StubCam:
        width, height, fx = 640, 400, 450.0
        def project(self, pts):
            return np.zeros((len(pts), 2)), np.ones((len(pts),))

    class _StubSnap:
        images = {"head": np.zeros((400, 640, 3), dtype=np.uint8)}
        def depth(self, cam):
            raise AssertionError("ORHS2CameraRigAdapter must NEVER call snap.depth!")

    class _StubRobot:
        def cameras_for(self, snap):
            return {"head": _StubCam()}

    class _StubRT:
        def latest_snapshot(self):
            return _StubSnap()

    class _StubCtx:
        robot = _StubRobot()
        runtime = _StubRT()

    adapter = ORHS2CameraRigAdapter(_StubCtx())
    metas = adapter.list_cameras()
    assert len(metas) == 1 and metas[0].cam_id == "head"
    assert adapter.get_rgb("head").shape == (400, 640, 3)
    uv, zc, f = adapter.project("head", np.array([[0.5, 0.0, 0.8]]))
    assert uv.shape == (1, 2) and f[0]


def test_embodiment_inner_wall_profiles_and_dex_fingertips() -> None:
    p_ctek = resolve_gripper_profile("zhiyuan_gripper_ctek90d")
    p_omni = resolve_gripper_profile("G2_omnipicker")
    p_arx = resolve_gripper_profile("arx_gripper")
    p_agilex = resolve_gripper_profile("agilex_gripper")

    # ctek90d: symmetric 4-vertex flat rectangular inner walls
    assert p_ctek.name == "ctek90d"
    assert len(p_ctek.jaws[0].contour_f_s_r) == 4
    assert len(p_ctek.jaws[1].contour_f_s_r) == 4

    # omnipicker: asymmetric narrow +1 jaw vs wide ~59mm -1 paddle
    assert p_omni.name == "omnipicker"
    w_pos = max(v[1] for v in p_omni.jaws[0].contour_f_s_r) - min(v[1] for v in p_omni.jaws[0].contour_f_s_r)
    w_neg = max(v[1] for v in p_omni.jaws[1].contour_f_s_r) - min(v[1] for v in p_omni.jaws[1].contour_f_s_r)
    assert w_neg > 2.2 * w_pos and w_neg >= 0.055

    # arx & agilex: tapered contours distinct from ctek90d
    assert p_arx.name == "arx" and len(p_arx.jaws[0].contour_f_s_r) == 8
    assert p_agilex.name == "agilex" and len(p_agilex.jaws[0].contour_f_s_r) == 6

    g_omni = make_gripper_inner_wall_3d("right", np.array([0.60, 0.08, 0.78]), profile_name="omnipicker", jaw_gap_m=0.07)
    assert g_omni.render_mode == "inner_wall"
    assert len(g_omni.inner_wall_loops) == 2
    assert len(g_omni.contact_pts) == 2
    assert len(g_omni.segments) >= 5  # default: inner-wall contours + thin rear connecting bridge
    assert g_omni.all_points().shape[0] > 14

    # All 4 gripper profiles emit inner-wall loops + thin rear bridge by default; bridge can be omitted
    for gp in ("ctek90d", "omnipicker", "arx", "agilex"):
        gg = make_gripper_inner_wall_3d("right", np.array([0.60, 0.08, 0.78]), profile_name=gp, jaw_gap_m=0.065)
        assert gg.effector_kind == gp and len(gg.inner_wall_loops) == 2 and len(gg.segments) >= 5
        gg_no_y = make_gripper_inner_wall_3d("right", np.array([0.60, 0.08, 0.78]), profile_name=gp, jaw_gap_m=0.065, include_rear_yoke=False)
        assert len(gg_no_y.segments) == 2

    # Full 5-finger articulated skeleton (matches user's color-coded skeleton spec)
    links_5 = {
        "palm": {"base": [0.55, 0.08, 0.85]},
        "thumb": {"link2": [0.57, 0.05, 0.83], "link3": [0.59, 0.04, 0.81], "link4": [0.61, 0.04, 0.79], "pad": [0.62, 0.04, 0.78]},
        "index": {"link2": [0.58, 0.07, 0.82], "link3": [0.60, 0.07, 0.80], "link4": [0.62, 0.07, 0.79], "pad": [0.63, 0.07, 0.78]},
        "middle": {"link2": [0.58, 0.09, 0.82], "link3": [0.60, 0.09, 0.80], "link4": [0.62, 0.09, 0.79], "pad": [0.63, 0.09, 0.78]},
        "ring": {"link2": [0.57, 0.11, 0.82], "link3": [0.59, 0.11, 0.80], "link4": [0.61, 0.11, 0.79], "pad": [0.62, 0.11, 0.79]},
        "pinky": {"link2": [0.56, 0.12, 0.83], "link3": [0.58, 0.12, 0.81], "link4": [0.59, 0.12, 0.80], "pad": [0.60, 0.12, 0.80]},
    }
    g_skel = make_dex_skeleton_3d("right", np.array([0.60, 0.08, 0.78]), links_5)
    assert g_skel.render_mode == "dex_skeleton"
    assert g_skel.palm_xyz is not None
    assert len(g_skel.finger_chains) == 5
    assert [c[0] for c in g_skel.finger_chains] == ["T", "I", "M", "R", "P"]
    assert g_skel.inner_wall_loops == [] and g_skel.segments == []

    tips = {
        "palm": np.array([0.58, 0.08, 0.88]),
        "thumb_tip": np.array([0.62, 0.05, 0.78]),
        "index_tip": np.array([0.62, 0.11, 0.78]),
        "middle_tip": np.array([0.60, 0.12, 0.79]),
        "ring_tip": np.array([0.57, 0.11, 0.80]),
        "pinky_tip": np.array([0.55, 0.10, 0.81]),
    }
    g_wuji = make_dex_fingertips_3d("right", np.array([0.60, 0.08, 0.78]), tips)
    assert g_wuji.render_mode == "fingertips"
    assert g_wuji.inner_wall_loops == []
    assert g_wuji.segments == []
    assert g_wuji.contact_labels == ["T", "I", "M", "R", "P"]
    assert len(g_wuji.contact_pts) == 5

    # Render inner-wall gripper shape, 5-finger dex skeleton, and fingertip fallback cleanly
    rig = MockCameraRig()
    ops_w = _mk_ops([(0.60, 0.08, 0.80), (0.60, 0.08, 0.77)], grip_at={2: 0.0})
    annotate_intents_and_contact(ops_w, initially_holding={"right": False})
    ro_omni = PlannedRollout(
        ok_prefix_len=2,
        total_ops=2,
        stage_states=[
            StageKinState("S1", "right", 25, {"right": g_omni}),
            StageKinState("S2", "right", 50, {"right": g_omni}),
        ],
        t0_geometries={"right": g_omni},
    )
    z_omni = render_multi_view_zoom(rig, ops_w, ro_omni, table_z=0.73)
    assert len(z_omni) == 1 and len(z_omni[0].filmstrip_jpeg) > 1000

    ro_skel = PlannedRollout(
        ok_prefix_len=2,
        total_ops=2,
        stage_states=[
            StageKinState(
                "S1",
                "right",
                25,
                {"right": g_skel},
                path_xyz={"right": np.linspace([0.56, 0.04, 0.84], [0.60, 0.08, 0.78], 8)},
                tip_paths_xyz={
                    "right": [
                        ((255, 55, 55), np.linspace([0.58, 0.02, 0.84], [0.62, 0.04, 0.78], 8)),
                        ((45, 235, 85), np.linspace([0.58, 0.06, 0.84], [0.63, 0.07, 0.78], 8)),
                    ]
                },
            ),
            StageKinState(
                "S2",
                "right",
                50,
                {"right": g_skel},
                path_xyz={"right": np.linspace([0.60, 0.08, 0.78], [0.61, 0.08, 0.86], 8)},
                tip_paths_xyz={
                    "right": [
                        ((255, 55, 55), np.linspace([0.62, 0.04, 0.78], [0.63, 0.04, 0.86], 8)),
                    ]
                },
            ),
        ],
        t0_geometries={"right": g_skel},
    )
    z_skel = render_multi_view_zoom(rig, ops_w, ro_skel, table_z=0.73)
    assert len(z_skel) == 1 and len(z_skel[0].filmstrip_jpeg) > 1000


def test_fisheye_wide_angle_and_error_safety() -> None:
    class _StubFisheye:
        width = 1920
        height = 1536
        fx = 726.2
        distortion_model = "fisheye"
        T_opt_base = np.eye(4, dtype=np.float64)

        def project(self, pts):
            # Return finite synthetic pixel coordinates + raw z_opt
            uv = np.column_stack([960.0 + 400.0 * pts[:, 0], 768.0 + 400.0 * pts[:, 1]])
            return uv, pts[:, 2]

    cm = _StubFisheye()
    # Point at theta=98 deg (z_opt < 0), point at theta=115 deg (outside 105 deg), and NaN point
    pts = np.array(
        [
            [np.sin(np.deg2rad(98.0)), 0.0, np.cos(np.deg2rad(98.0))],
            [np.sin(np.deg2rad(115.0)), 0.0, np.cos(np.deg2rad(115.0))],
            [np.nan, 0.0, 0.5],
        ],
        dtype=np.float64,
    )
    uv, dist, valid = project_camera_model(cm, pts, min_dist_m=0.02, max_fisheye_deg=105.0)
    assert valid[0] and dist[0] > 0.9 and np.all(np.isfinite(uv[0]))
    assert not valid[1]
    assert not valid[2]

    # Empty, malformed, and missing camera must never raise
    uv_e, d_e, v_e = project_camera_model(cm, np.zeros((0, 3)))
    assert uv_e.shape == (0, 2) and d_e.shape == (0,) and v_e.shape == (0,)

    class _BadCam:
        width = 0
        height = -1
        fx = float("nan")
        distortion_model = "fisheye"
        T_opt_base = np.eye(4)

    class _StubSnap:
        images = {"bad": np.zeros((10, 10, 3), dtype=np.uint8)}

    class _StubRobot:
        def cameras_for(self, snap):
            return {"bad": _BadCam()}

    class _StubRT:
        def latest_snapshot(self):
            return _StubSnap()

    class _StubCtx:
        robot = _StubRobot()
        runtime = _StubRT()

    adapter = ORHS2CameraRigAdapter(_StubCtx())
    assert adapter.list_cameras() == []
    uv_m, z_m, v_m = adapter.project("missing_cam", np.array([[0.5, 0.0, 0.8]]))
    assert uv_m.shape == (1, 2) and not v_m[0]


def test_crop_and_resize_resolution_mismatch_and_jaw_mirror() -> None:
    # Quadrant image: TL=red, TR=green, BL=blue, BR=yellow
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    img[:120, :160] = (255, 0, 0)
    img[:120, 160:] = (0, 255, 0)
    img[120:, :160] = (0, 0, 255)
    img[120:, 160:] = (255, 255, 0)
    # ROI in 640x480 calibration coordinates for bottom-right quadrant
    crop = _crop_and_resize(img, (320, 240, 640, 480), 80, 60, cam_wh=(640, 480))
    assert crop.shape == (60, 80, 3)
    assert float(crop[:, :, 0].mean()) > 240.0 and float(crop[:, :, 1].mean()) > 240.0 and float(crop[:, :, 2].mean()) < 15.0

    p = np.array([0.60, 0.08, 0.78], dtype=np.float64)
    g_norm = make_gripper_inner_wall_3d("right", p, profile_name="omnipicker", jaw_gap_m=0.07, jaw_mirror=False)
    g_flip = make_gripper_inner_wall_3d("right", p, profile_name="omnipicker", jaw_gap_m=0.07, jaw_mirror=True)
    # OmniPicker loop 0 (narrow) and loop 1 (wide) flip across grasp Y center
    y0_norm = float(np.mean(g_norm.inner_wall_loops[0][:, 1]) - p[1])
    y0_flip = float(np.mean(g_flip.inner_wall_loops[0][:, 1]) - p[1])
    assert y0_norm * y0_flip < 0.0


def test_pure_perception_and_mid_cell_perception_barrier() -> None:
    rig = MockCameraRig()
    kin = MockKinematicAdapter()

    # Cell 1: pure perception (0 actions) -> zero compiler receipts, zero decision calls
    host1 = MockActionHost()
    client1 = MockDecisionClient()
    comp1 = SpeculativeRobotCompiler(kin, rig, host1, client1)
    events1: list[str] = []

    def _snap1():
        comp1.barrier()
        events1.append("snap")
        return {"p": [0.60, 0.08, 0.78]}

    code1 = "obs = snap()\np = obs['p']\nx = p[0] + 0.01\n"
    inst1 = instrument_cell_ast(code1, barrier_fn="__rc_barrier__")
    ns1 = {"snap": _snap1, "__rc_barrier__": comp1.barrier, "__rc_stage__": comp1.run_stage, "__rc_defer_print__": comp1.defer_print}
    with comp1.cell_scope():
        exec(compile(inst1, "<cell1>", "exec"), ns1, ns1)
    assert events1 == ["snap"]
    assert comp1.receipts == [] and client1.calls == []

    # Cell 2: action1 -> snap()/perception -> action2(perceived_p)
    events2: list[str] = []

    class _OrderHost(MockActionHost):
        def commit_prefix(self, ops_prefix, cached_plan):
            events2.append("commit:" + ",".join(o.span.stage_id for o in ops_prefix))
            return super().commit_prefix(ops_prefix, cached_plan)

    host2 = _OrderHost()
    client2 = MockDecisionClient(fn=lambda **kw: DecisionResult(commit_probs={len(kw["stage_manifest"]): 1.0}))
    comp2 = SpeculativeRobotCompiler(kin, rig, host2, client2, config=CompilerConfig(enable_decision_pass=True))

    class _FakeCad:
        def move_to(self, arm, xyz):
            return comp2.enqueue("single_arm", arm=arm, kwargs={"xyz_or_T": xyz}, target_xyz=np.asarray(xyz, dtype=np.float64))

    def _snap2():
        events2.append("snap")
        return [0.62, 0.10, 0.77]

    code2 = (
        "cad.move_to('right', [0.60, 0.08, 0.85])\n"
        "p = snap()\n"
        "cad.move_to('right', p)\n"
    )
    inst2 = instrument_cell_ast(code2, barrier_fn="__rc_barrier__")
    ns2 = {
        "cad": _FakeCad(),
        "snap": _snap2,
        "__rc_barrier__": comp2.barrier,
        "__rc_stage__": comp2.run_stage,
        "__rc_defer_print__": comp2.defer_print,
    }
    with comp2.cell_scope():
        exec(compile(inst2, "<cell2>", "exec"), ns2, ns2)
    assert events2 == ["commit:S1", "snap", "commit:S1"]
    assert len(comp2.receipts) == 2
    assert comp2.receipts[0].executed_lines == [1]
    assert comp2.receipts[1].executed_lines == [3]

    # Cell 3: action1 truncated before snap() raises SpeculativeStop so snap() & action2 never run
    events3: list[str] = []

    class _StopHost(MockActionHost):
        def commit_prefix(self, ops_prefix, cached_plan):
            events3.append("commit:" + ",".join(o.span.stage_id for o in ops_prefix))
            return super().commit_prefix(ops_prefix, cached_plan)

    client3 = MockDecisionClient(
        commit_probs={0: 0.95, 1: 0.05},
        stage_safe_probs={1: 0.10},
        stop_reason="MISALIGNED",
    )
    comp3 = SpeculativeRobotCompiler(kin, rig, _StopHost(), client3, config=CompilerConfig(enable_decision_pass=True, raise_on_truncate_mid_cell=True))

    class _FakeCad3:
        def move_to(self, arm, xyz):
            return comp3.enqueue("single_arm", arm=arm, kwargs={"xyz_or_T": xyz}, target_xyz=np.asarray(xyz, dtype=np.float64))

    def _snap3():
        events3.append("snap")
        return [0.62, 0.10, 0.77]

    ns3 = {
        "cad": _FakeCad3(),
        "snap": _snap3,
        "__rc_barrier__": comp3.barrier,
        "__rc_stage__": comp3.run_stage,
        "__rc_defer_print__": comp3.defer_print,
    }
    with pytest.raises(SpeculativeStop):
        with comp3.cell_scope():
            exec(compile(inst2, "<cell3>", "exec"), ns3, ns3)
    assert events3 == []


def test_slim_decision_jpegs_and_prompt_tailoring() -> None:
    import cv2

    # Make own_wrist unprojected (project_enabled=False) to verify no giant grey card strip
    class _UnprojRig(MockCameraRig):
        def list_cameras(self):
            cams = super().list_cameras()
            return [
                type(c)(
                    cam_id=c.cam_id,
                    role=c.role,
                    attached_arm=c.attached_arm,
                    width=c.width,
                    height=c.height,
                    fx=c.fx,
                    project_enabled=(c.cam_id != "right_wrist"),
                )
                for c in cams
            ]

    rig = _UnprojRig()
    kin = MockKinematicAdapter()
    ops = _mk_ops([(0.60, 0.08, 0.85), (0.60, 0.08, 0.79), (0.60, 0.08, 0.76)], grip_at={3: 0.0})
    annotate_intents_and_contact(ops, initially_holding={"right": False})
    rollout = kin.dry_plan(ops)
    zones = render_multi_view_zoom(rig, ops, rollout, table_z=kin.table_z(), cfg=ZoomRendererConfig(tile_w=320, tile_h=240))
    assert len(zones) == 1
    z = zones[0]
    assert len(z.decision_jpegs) >= len(ops) + 1
    assert len(z.decision_jpegs) == len(z.decision_image_labels)
    assert any("BASELINE — head Clean(t0)" in lbl for lbl in z.decision_image_labels)
    assert any("BASELINE — right_wrist Clean(t0)" in lbl for lbl in z.decision_image_labels)
    assert any("STAGE S1 [L2]" in lbl and "h_table=" in lbl for lbl in z.decision_image_labels)
    h_idx = next(i for i, lbl in enumerate(z.decision_image_labels) if "BASELINE — head Clean(t0)" in lbl)
    h_img = cv2.imdecode(np.frombuffer(z.decision_jpegs[h_idx], dtype=np.uint8), cv2.IMREAD_COLOR)
    assert h_img is not None and h_img.shape[:2] == (240, 320)

    txt_dex, _ = build_decision_prompt_and_questions(
        task_text="Pick box",
        stage_manifest=[{"id": "S1", "line": 2, "intent": "APPROACH", "after_contact": False, "summary": "move"}],
        zone_descriptions=["Zone 1 (tight)"],
        has_t0_arm_check=True,
        effector_mode="dex_skeleton",
        image_labels=["Zone 1 BASELINE — head Clean(t0)", "Zone 1 STAGE S1 [L2] APPROACH (head): move | h_table=+12.0cm"],
    )
    assert "5-finger articulated skeleton" in txt_dex
    assert "h_table" in txt_dex
    assert "STATIC-t0 REMINDER" in txt_dex
    assert "ctek90d" not in txt_dex and "omnipicker" not in txt_dex


def test_noul_monotonic_tail_immunity_bimanual_and_trigger_gate() -> None:
    # 1) Late-stage uncertainty inflating COMMIT_0=0.55 MUST NOT poison clean S1..S3 in noul_monotonic mode!
    ops = _mk_ops(
        [(0.60, 0.08, 0.85), (0.60, 0.08, 0.78), (0.60, 0.08, 0.76), (0.60, 0.08, 0.90)],
        grip_at={3: 0.0},
    )
    annotate_intents_and_contact(ops, initially_holding={"right": False})
    dec_tail = DecisionResult(
        commit_probs={0: 0.55, 1: 0.02, 2: 0.02, 3: 0.02, 4: 0.39},
        stage_safe_probs={1: 0.72, 2: 0.68, 3: 0.61, 4: 0.22},
        calibration_ok_prob=0.95,
        stop_reason="MISALIGNED",
    )
    cd = select_commit_prefix(ops, dec_tail, config=PrefixPolicyConfig(policy_mode="noul_monotonic"))
    assert cd.k_star == 3 and cd.stop_reason == "MISALIGNED"

    # 2) Post-contact INSERT automatically pauses at hover for closed-loop visual servoing
    ops_ins = _mk_ops([(0.60, 0.08, 0.82), (0.60, 0.08, 0.76), (0.60, 0.08, 0.74)], grip_at={1: 0.0})
    ops_ins[2].intent = "INSERT"
    annotate_intents_and_contact(ops_ins, initially_holding={"right": False})
    dec_ok = DecisionResult(
        commit_probs={3: 0.95},
        stage_safe_probs={1: 0.95, 2: 0.90, 3: 0.88},
        calibration_ok_prob=0.95,
        stop_reason="ALL_SAFE",
    )
    cd_ins = select_commit_prefix(ops_ins, dec_ok, config=PrefixPolicyConfig(auto_break_fine_insert=True))
    assert cd_ins.k_star == 2 and cd_ins.stop_reason == "POST_CONTACT_VERIFY"

    # 3) Bimanual stage marks BOTH wrists unprojected & renders both arms cleanly on head
    rig = MockCameraRig()
    g_l = make_gripper_inner_wall_3d("left", np.array([0.60, 0.16, 0.80]), profile_name="ctek90d")
    g_r = make_gripper_inner_wall_3d("right", np.array([0.60, 0.00, 0.80]), profile_name="ctek90d")
    op_bi = StageOp(
        op_id=1,
        span=SourceSpan("S1", 2, 2, "move_both"),
        kind="dual_arm",
        arm="both",
        intent="LIFT",
        target_xyz=np.array([0.60, 0.08, 0.86]),
    )
    ro_bi = PlannedRollout(
        ok_prefix_len=1,
        total_ops=1,
        stage_states=[StageKinState("S1", "both", 25, {"left": g_l, "right": g_r})],
        t0_geometries={"left": g_l, "right": g_r},
    )
    z_bi = render_multi_view_zoom(rig, [op_bi], ro_bi, table_z=0.73)
    assert len(z_bi) == 1
    assert all("left_wrist" not in lbl and "right_wrist" not in lbl for lbl in z_bi[0].decision_image_labels if "STAGE " in lbl)
    assert any("h_table=(L=" in lbl and "R=" in lbl for lbl in z_bi[0].decision_image_labels)

    # 4) Trigger gate skips Pass 3 for short single-step micro-adjusts (M < 2 or disp < 0.06m)
    kin = MockKinematicAdapter()
    t0_r = kin.dry_plan(_mk_ops([(0.60, 0.08, 0.78)])).t0_geometries["right"].grasp_xyz
    host = MockActionHost()
    spy = MockDecisionClient()
    comp_gate = SpeculativeRobotCompiler(
        kin, rig, host, spy,
        config=CompilerConfig(enable_decision_pass=True, verify_min_stages=2, verify_min_displacement_m=0.06),
    )
    rec_1 = comp_gate.compile_and_commit(_mk_ops([(0.60, 0.08, 0.78)]))
    assert rec_1.executed_stages == ["S1"] and len(spy.calls) == 0
    rec_short = comp_gate.compile_and_commit(
        _mk_ops([
            (float(t0_r[0]), float(t0_r[1]), float(t0_r[2]) + 0.01),
            (float(t0_r[0]), float(t0_r[1]), float(t0_r[2]) + 0.02),
        ])
    )
    assert rec_short.executed_stages == ["S1", "S2"] and len(spy.calls) == 0
    rec_long = comp_gate.compile_and_commit(_mk_ops([(0.60, 0.08, 0.78), (0.60, 0.22, 0.90)]))
    assert rec_long.executed_stages == ["S1", "S2"] and len(spy.calls) == 1


def test_deadlock_line_numbers_and_on_receipt() -> None:
    """Covers repeated k*=0 deadlock recovery, [L0] line numbers, and on_receipt hook."""
    # 1) phone_packaging_s1 4x COLLISION_RISK k*=0 deadlock reproduction
    kin = MockKinematicAdapter()
    rig = MockCameraRig()
    host = MockActionHost()
    probs_seq = [0.58, 0.75]
    idx_call = {"i": 0}

    def _risky_fn(**_kw):
        p0 = probs_seq[min(idx_call["i"], len(probs_seq) - 1)]
        idx_call["i"] += 1
        return DecisionResult(
            commit_probs={0: p0, 1: 1.0 - p0},
            stage_safe_probs={1: 0.22, 2: 0.20},
            calibration_ok_prob=0.95,
            stop_reason="COLLISION_RISK",
        )

    receipts_seen: list[Any] = []
    comp = SpeculativeRobotCompiler(
        kin,
        rig,
        host,
        MockDecisionClient(fn=_risky_fn),
        config=CompilerConfig(enable_decision_pass=True, verify_min_stages=2, verify_min_displacement_m=0.01),
        on_receipt=receipts_seen.append,
    )
    ops_2 = _mk_ops([(0.60, 0.08, 0.78), (0.60, 0.22, 0.88)])
    r1 = comp.compile_and_commit(ops_2)
    assert r1.executed_stages == []
    assert "p_commit0=0.58" in r1.summary_text and "tail_p=" not in r1.summary_text
    assert len(receipts_seen) == 1

    # 2nd identical k*=0 at same state_fingerprint with p_commit0=0.75 < 0.85 auto-releases S1!
    ops_2b = _mk_ops([(0.60, 0.08, 0.78), (0.60, 0.22, 0.88)])
    r2 = comp.compile_and_commit(ops_2b)
    assert r2.executed_stages == ["S1"]
    assert "ANTI_DEADLOCK" in r2.summary_text
    assert len(receipts_seen) == 2

    # Extreme p_commit0=0.92 >= 0.85 stays k*=0 with ANTI_DEADLOCK advisory
    comp_hi = SpeculativeRobotCompiler(
        kin,
        rig,
        MockActionHost(),
        MockDecisionClient(
            commit_probs={0: 0.92, 1: 0.08},
            stage_safe_probs={1: 0.15, 2: 0.10},
            stop_reason="COLLISION_RISK",
        ),
        config=CompilerConfig(enable_decision_pass=True, verify_min_stages=2, verify_min_displacement_m=0.01),
    )
    rh1 = comp_hi.compile_and_commit(_mk_ops([(0.60, 0.08, 0.78), (0.60, 0.22, 0.88)]))
    assert rh1.executed_stages == []
    rh2 = comp_hi.compile_and_commit(_mk_ops([(0.60, 0.08, 0.78), (0.60, 0.22, 0.88)]))
    assert rh2.executed_stages == [] and "ANTI_DEADLOCK" in rh2.summary_text

    # Per-stage verify_mode='skip' commits S1 even when stage_safe_probs[1] is low
    ops_skip = _mk_ops([(0.60, 0.08, 0.78), (0.60, 0.22, 0.88)])
    ops_skip[0].verify_mode = "skip"
    cd_skip = select_commit_prefix(
        ops_skip,
        DecisionResult(commit_probs={0: 0.90, 2: 0.10}, stage_safe_probs={1: 0.10, 2: 0.90}, stop_reason="COLLISION_RISK"),
    )
    assert cd_skip.k_star == 2

    # 2) AST line numbers inside try/except/finally, while, and nested reps.append(...)
    code = (
        "reps = []\n"
        "try:\n"
        "    reps.append(cad.move_chain('right', [[0.5, 0.0, 0.8]]))\n"
        "except Exception:\n"
        "    cad.move_to('right', [0.5, 0.1, 0.8])\n"
        "finally:\n"
        "    cad.move_to('right', [0.5, 0.2, 0.8])\n"
        "while False:\n"
        "    cad.move_to('right', [0.5, 0.3, 0.8])\n"
    )
    inst = instrument_cell_ast(code, target_objects=("cad",), barrier_fn="__rc_barrier__")
    assert "__rc_stage__(3, 3," in inst
    assert "__rc_stage__(5, 5," in inst
    assert "__rc_stage__(7, 7," in inst
    assert "__rc_stage__(9, 9," in inst

    # Uninstrumented exec("<py>") frame fallback recovers nonzero line number
    ns: dict[str, Any] = {"comp": comp}
    uninst_src = "with comp.cell_scope():\n    comp.enqueue('wait', summary='w')\n"
    exec(compile(uninst_src, "<py>", "exec"), ns, ns)
    assert comp.receipts[-1].executed_lines == [2]

    # 3) on_receipt fires EXACTLY ONCE for cell_scope clean exit, SpeculativeStop, m_kin==0, and _materialize()
    events: list[Any] = []
    comp_tr = SpeculativeRobotCompiler(
        kin,
        rig,
        MockActionHost(),
        MockDecisionClient(commit_probs={0: 0.95, 2: 0.05}, stage_safe_probs={1: 0.90, 2: 0.10}, stop_reason="MISALIGNED"),
        config=CompilerConfig(enable_decision_pass=True, verify_min_stages=2, verify_min_displacement_m=0.01, raise_on_truncate_mid_cell=True),
        on_receipt=events.append,
    )
    # (a) cell_scope clean exit
    with comp_tr.cell_scope():
        comp_tr.enqueue("single_arm", arm="right", target_xyz=np.array([0.60, 0.08, 0.78]))
    assert len(events) == 1
    # (b) SpeculativeStop truncation inside cell_scope
    raised = False
    try:
        with comp_tr.cell_scope():
            comp_tr.enqueue("single_arm", arm="right", target_xyz=np.array([0.60, 0.08, 0.78]))
            comp_tr.enqueue("single_arm", arm="right", target_xyz=np.array([0.60, 0.22, 0.88]))
    except SpeculativeStop:
        raised = True
    assert raised and len(events) == 2
    # (c) m_kin == 0
    bad_kin = MockKinematicAdapter(fail_at_op_index=0)
    comp_kin = SpeculativeRobotCompiler(bad_kin, rig, MockActionHost(), on_receipt=events.append)
    rec_kin = comp_kin.compile_and_commit(_mk_ops([(0.60, 0.08, 0.78)]))
    assert rec_kin.stop_reason == "KINEMATIC_ERROR" and "p_commit0=" not in rec_kin.summary_text
    assert len(events) == 3
    # (d) SpeculativeDeferredReport._materialize()
    comp_mat = SpeculativeRobotCompiler(kin, rig, MockActionHost(), on_receipt=events.append)
    prx = comp_mat.enqueue("single_arm", arm="right", target_xyz=np.array([0.60, 0.08, 0.78]))
    assert bool(prx) is True
    assert len(events) == 4


def test_head_t0_self_occlusion_exemption() -> None:
    """Verify FK t0 forearm self-occlusion check exempts COLLISION_RISK false positives."""
    from types import SimpleNamespace
    from robot_compiler.adapters.openrobotharness_s2 import compute_head_self_occlusion_frac

    # Camera at origin looking along +X (optical +Z = world +X)
    T_ob = np.array([
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    cam = SimpleNamespace(T_opt_base=T_ob)
    spheres = [(np.array([0.45, -0.15, 0.88]), 0.06)]
    # Target directly behind sphere along camera sightline (ray from origin through [0.45, -0.15, 0.88])
    tgt_behind = np.array([0.90, -0.30, 1.76]) + np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.01, 0.0],
        [0.0, -0.01, 0.0],
    ])
    assert compute_head_self_occlusion_frac(cam, spheres, tgt_behind) > 0.5
    # Unoccluded side target -> 0.0
    tgt_side = np.array([[0.60, 0.40, 0.85], [0.62, 0.40, 0.85]])
    assert compute_head_self_occlusion_frac(cam, spheres, tgt_side) == 0.0
    # Sphere BEHIND the target (closer target) -> 0.0
    tgt_front = np.array([[0.22, -0.075, 0.44]])
    assert compute_head_self_occlusion_frac(cam, spheres, tgt_front) == 0.0

    # select_commit_prefix exempts _head_self_occluded=True from COLLISION_RISK -> k_star == 1
    ops_occ = _mk_ops([(0.60, 0.08, 0.78)])
    ops_occ[0].kwargs["_head_self_occluded"] = True
    cd_occ = select_commit_prefix(
        ops_occ,
        DecisionResult(commit_probs={0: 0.92, 1: 0.08}, stage_safe_probs={1: 0.08}, stop_reason="COLLISION_RISK"),
    )
    assert cd_occ.k_star == 1 and "head_t0_self_occlusion_exempt" in cd_occ.advisory

    # Still pauses at POST_CONTACT_VERIFY when after_contact=True and intent=INSERT
    ops_ins = _mk_ops([(0.60, 0.08, 0.78)])
    ops_ins[0].after_contact = True
    ops_ins[0].intent = "INSERT"
    ops_ins[0].kwargs["_head_self_occluded"] = True
    cd_ins = select_commit_prefix(
        ops_ins,
        DecisionResult(commit_probs={1: 0.95}, stage_safe_probs={1: 0.95}, stop_reason="ALL_SAFE"),
        config=PrefixPolicyConfig(auto_break_fine_insert=True),
    )
    assert cd_ins.k_star == 0 and cd_ins.stop_reason == "POST_CONTACT_VERIFY"

    # When ALL visual stages are self-occluded, compiler skips Decision API call completely (0 ms, 0 false block)
    ops_2 = _mk_ops([(0.60, 0.08, 0.78), (0.60, 0.22, 0.88)])
    for o in ops_2:
        o.kwargs["_head_self_occluded"] = True
    spy = MockDecisionClient(commit_probs={0: 0.99}, stage_safe_probs={1: 0.01, 2: 0.01}, stop_reason="COLLISION_RISK")
    comp = SpeculativeRobotCompiler(
        MockKinematicAdapter(),
        MockCameraRig(),
        MockActionHost(),
        spy,
        config=CompilerConfig(enable_decision_pass=True, verify_min_stages=2, verify_min_displacement_m=0.01),
    )
    rec = comp.compile_and_commit(ops_2)
    assert rec.executed_stages == ["S1", "S2"] and len(spy.calls) == 0
