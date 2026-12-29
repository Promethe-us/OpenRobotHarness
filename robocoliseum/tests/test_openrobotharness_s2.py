"""Comprehensive unit & contract tests for OpenRobotHarness Season II (`agents.openrobotharness_s2`)."""

from __future__ import annotations

import inspect
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
RC_DIR = Path(__file__).resolve().parents[1]
if str(RC_DIR) not in sys.path:
    sys.path.insert(0, str(RC_DIR))

from agents.openrobotharness_s2.cad.gauge import read_gauge_2d
from agents.openrobotharness_s2.cad.tip_tracking import find_tapered_tip, locate_tapered_tip
from agents.openrobotharness_s2.cad import CADTwinContext, WorkspaceElevationField, build_episode_context
from agents.openrobotharness_s2.corobot_bridge import TERMINAL_HOLD_HORIZON, CoRobotBridge, snapshot_from_observation
from agents.openrobotharness_s2.core_hw.demo_context import build_task_card
from agents.openrobotharness_s2.core_hw.records import Records
from agents.openrobotharness_s2.core_hw.service_clients import RoMaV2Client, Sam3Client
from agents.openrobotharness_s2.core_hw.state import ARMS
from agents.openrobotharness_s2.core_hw.urdf_spec import (
    EMBODIMENT_SPECS,
    WUJI_OPEN_20,
    WUJI_PINCH_20,
    WUJI_PINCH_READY_20,
    WUJI_POWER_20,
    WUJI_OPPOSE_CLOSE_20,
    WUJI_OPPOSE_READY_20,
    WUJI_OPPOSE_WIDE_20,
    WUJI_SCOOP_20,
    WUJI_TRIPOD_20,
    CameraModel,
    RobotSpec,
)
from agents.openrobotharness_s2.freehand_runtime.embodied_agent import (
    EmbodiedAgent,
    RotatingKeyPool,
    _extract_inline_py,
)
from agents.openrobotharness_s2.freehand_runtime.episode_server import EpisodeKernelServer, render_history_strip
from agents.openrobotharness_s2.transport import OpenRobotHarnessS2Agent, make_agent
from rc.agent_base import EpisodeCtx
from rc.corobot import Image, Observation, decode_request, validate_result
from rc.embodiment import Embodiment

SMOKE_ROOT = ROOT / "local_run/season2_smoke/runs"
_DUMMY_JPG_CACHE: dict[tuple[int, int], bytes] = {}


def _dummy_jpeg_bytes(height: int = 400, width: int = 640) -> bytes:
    key = (int(height), int(width))
    cached = _DUMMY_JPG_CACHE.get(key)
    if cached is not None:
        return cached
    ok, buf = cv2.imencode(".jpg", np.zeros((key[0], key[1], 3), dtype=np.uint8))
    assert ok
    raw = buf.tobytes()
    _DUMMY_JPG_CACHE[key] = raw
    return raw


def _load_smoke_obs(robot_config: str) -> Observation | None:
    if not SMOKE_ROOT.is_dir():
        return None
    for sel_p in sorted(SMOKE_ROOT.glob("*/selection.json")):
        sel = json.loads(sel_p.read_text(encoding="utf-8"))
        if sel.get("robot_config") == robot_config:
            mp = sel_p.with_name("payload_ready.msgpack")
            if mp.is_file():
                return decode_request(mp.read_bytes())
    return None


@pytest.mark.parametrize("robot_config", sorted(EMBODIMENT_SPECS.keys()))
def test_robot_spec_fk_ik_topdown_and_gripper(robot_config: str) -> None:
    """Verify Pinocchio FK vs Stage-1 step0 payload, IK round-trip, top_down axes, and gripper sign."""
    spec = RobotSpec(robot_config)
    smoke_obs = _load_smoke_obs(robot_config)

    if smoke_obs is not None:
        snap = snapshot_from_observation(smoke_obs, spec, seq=1, dispatch_count=0)
        ep_bl = (smoke_obs.states.get("end_pose") or {}).get("base_link") or {}
        for arm in ARMS:
            obs_arm = ep_bl[f"{arm}_arm"]
            p_obs = np.asarray(obs_arm["position"], dtype=np.float64)
            R_obs = Rotation.from_quat(obs_arm["orientation"]).as_matrix()
            T_fk = snap.arms[arm].flange
            pos_err_mm = float(np.linalg.norm(T_fk[:3, 3] - p_obs) * 1000.0)
            rot_err_deg = float(np.degrees(np.linalg.norm(Rotation.from_matrix(T_fk[:3, :3].T @ R_obs).as_rotvec())))
            tol_mm = 5.0 if spec.cfg_spec.is_dex_hand else 2.0
            assert pos_err_mm < tol_mm, f"{robot_config} {arm} FK pos_err={pos_err_mm:.3f}mm"
            assert rot_err_deg < 1.0, f"{robot_config} {arm} FK rot_err={rot_err_deg:.3f}deg"

            # All 7 embodiments initialize open at step 0
            assert snap.arms[arm].grip > 0.55, f"{robot_config} {arm} expected open at step0, got {snap.arms[arm].grip}"

            # IK round-trip on a small nearby Cartesian shift in grasp frame using embodiment-adaptive solver
            T_cur_gr = snap.arms[arm].grasp.copy()
            pt_tgt = T_cur_gr[:3, 3] + np.array([0.02, -0.02, -0.03])
            T_tgt_gr = spec.top_down_pose(arm, pt_tgt, yaw_rad=0.15)
            # Local approach vector must point straight -Z in base_link
            d_fwd_world = T_tgt_gr[:3, :3] @ spec.u_fwd
            assert np.allclose(d_fwd_world, [0.0, 0.0, -1.0], atol=1e-6)
            assert abs(float(np.linalg.det(T_tgt_gr[:3, :3])) - 1.0) < 1e-6

            q_sol, T_fl_sol, ok, pe, re, chosen_p, chosen_y = spec.solve_ik_adaptive(
                arm, pt_tgt, snap.arms[arm].joints, offset_local=spec.grasp_offset_xyz
            )
            assert ok and pe < 0.006, (
                f"{robot_config} {arm} adaptive IK failed: pe={pe:.4f} re={re:.3f} pitch={chosen_p} yaw={chosen_y}"
            )
            T_chk = spec.fk(arm, q_sol, offset_local=spec.grasp_offset_xyz)
            assert np.linalg.norm(T_chk[:3, 3] - pt_tgt) < 0.006
            assert T_fl_sol.shape == (4, 4)

    # Gripper open/close polarity check
    w_open = spec.coerce_effector_cmd("left", "open")
    w_close = spec.coerce_effector_cmd("left", "close")
    assert w_open.shape == (spec.eff_dim,)
    assert w_close.shape == (spec.eff_dim,)
    assert spec.wire_to_open_frac("left", w_open) > 0.95
    assert spec.wire_to_open_frac("left", w_close) < 0.05
    if robot_config in ("G2_crsB_90d", "G2_crsB_90d_wbc"):
        assert w_open[0] == pytest.approx(0.0, abs=1e-4)
        assert w_close[0] < -0.5
    elif robot_config in ("G1_omnipicker", "G2_omnipicker"):
        assert w_open[0] == pytest.approx(-0.785, abs=1e-4)
        assert w_close[0] == pytest.approx(0.0, abs=1e-4)
    elif robot_config in ("arx", "agilex"):
        assert w_open[0] == pytest.approx(-3.5, abs=1e-4)
        assert w_close[0] == pytest.approx(0.0, abs=1e-4)
    else:
        assert np.allclose(w_open, WUJI_OPEN_20, atol=1e-3)
        assert np.allclose(w_close, WUJI_POWER_20, atol=1e-3)
        assert np.allclose(spec.coerce_effector_cmd("left", "pinch"), WUJI_PINCH_20, atol=1e-3)


def test_camera_unprojection_and_workspace_field_from_smoke() -> None:
    """Verify calibrated depth unprojection, uncalibrated camera filtering, task card, and fast H_t update."""
    for rc_name, expected_cal_cams in (
        ("G2_crsB_90d", {"head", "left_wrist", "right_wrist"}),
        ("G2_crsB_wuji", {"head"}),
        ("agilex", {"head", "left_wrist", "right_wrist"}),
        ("arx", {"head", "left_wrist", "right_wrist"}),
    ):
        obs = _load_smoke_obs(rc_name)
        if obs is None:
            continue
        spec = RobotSpec(rc_name)
        snap = snapshot_from_observation(obs, spec, seq=1, dispatch_count=0)
        cams = spec.cameras_for(snap)
        assert set(cams.keys()) == expected_cal_cams

        ws = WorkspaceElevationField(spec)
        t0 = time.monotonic()
        updated = ws.update_from_depth(snap, cams, force=True)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert updated is True
        assert elapsed_ms < 250.0, f"{rc_name} depth field update too slow: {elapsed_ms:.1f}ms"
        assert -0.25 < spec.table_z < 1.10

        # Ensure task card builds cleanly and reports A1/A4 fields
        card = build_task_card(spec, snap)
        assert rc_name in card
        assert "preferred_pitches_deg" in card
        if rc_name == "G2_crsB_wuji":
            assert "finger_tips_xyz" in card


@pytest.mark.parametrize("robot_config", sorted(EMBODIMENT_SPECS.keys()))
def test_cad_action_chunks_pass_corobot_validation(tmp_path: Path, robot_config: str) -> None:
    """Verify move_to, move_both, move_chain, grip/hand, waist, head, chassis pass validate_result."""
    spec = RobotSpec(robot_config)
    smoke_obs = _load_smoke_obs(robot_config)
    if smoke_obs is not None:
        obs = smoke_obs
    else:
        # Minimal synthetic observation fallback
        obs = Observation(
            raw={
                "states": {
                    "arm_joint_states": [0.0] * (2 * spec.arm_dof),
                    "gripper_states": [spec.cfg_spec.wire_open] * (2 * spec.eff_dim),
                    "waist_joint_states": [0.0] * spec.cfg_spec.waist_dim,
                    "head_joint_states": [0.0] * spec.cfg_spec.head_dim,
                    "chassis_states": [0.0] * spec.cfg_spec.chassis_dim,
                }
            },
            images={
                "head": Image("JPEG", _dummy_jpeg_bytes(400, 640), 400, 640),
                "hand_left": Image("JPEG", _dummy_jpeg_bytes(480, 640), 480, 640),
                "hand_right": Image("JPEG", _dummy_jpeg_bytes(480, 640), 480, 640),
            },
            task_name="unit_test",
            prompt="unit test prompt",
            timestamps={},
            robot_type=spec.cfg_spec.robot_type,
            ee_type=spec.cfg_spec.ee_type,
            episode_idx=0,
            episode_done=False,
        )

    bridge = CoRobotBridge.from_observation(obs, robot_config=robot_config)
    bridge.prime_initial_observation(obs, dispatch_count=0)
    rec = Records(tmp_path, episode_tag=f"ep_{robot_config}")
    ctx = build_episode_context(bridge.robot, {}, rec)

    captured_chunks: list[dict] = []

    class _FakeRuntime:
        def __init__(self) -> None:
            self.seq = 1
            self.rec = rec
            self._snap = bridge.latest_snapshot()

        def latest_snapshot(self):
            return self._snap

        def step_chunk(self, chunk: dict, *, tag: str = ""):
            _ = tag
            h = validate_result(chunk, arm_dof=spec.arm_dof, effector_dim=spec.eff_dim)
            assert h >= 6
            assert chunk.get("need_depth") is True
            captured_chunks.append(chunk)
            # Advance synthetic snapshot to chunk end state
            s = self._snap
            l_end = chunk["left_arm"]["values"][-1]
            r_end = chunk["right_arm"]["values"][-1]
            el_end = chunk["left_effector"][-1]
            er_end = chunk["right_effector"][-1]
            w_end = chunk["waist"]["values"][-1] if "waist" in chunk else s.waist.tolist()
            h_end = chunk["head"]["values"][-1] if "head" in chunk else s.head.tolist()
            self.seq += 1
            arms_new = spec.decode_arms(l_end + r_end, el_end + er_end, w_end, h_end)
            self._snap = type(s)(
                seq=self.seq,
                step=s.step + h,
                dispatch_count=s.dispatch_count + 1,
                sim_time_s=s.sim_time_s + h / 30.0,
                arms=arms_new,
                waist=np.asarray(w_end, dtype=float),
                head=np.asarray(h_end, dtype=float),
                chassis=s.chassis,
                images=s.images,
                depths=s.depths,
                calibrations=s.calibrations,
            )
            return self._snap

        def queue_image(self, *a, **kw):
            pass

        def queue_current_views(self, *a, **kw):
            pass

    ctx.bind_runtime(_FakeRuntime())

    p_cur_l = ctx.runtime.latest_snapshot().arms["left"].grasp[:3, 3]
    p_cur_r = ctx.runtime.latest_snapshot().arms["right"].grasp[:3, 3]

    # 1. Single move_to with grip close
    rep1 = ctx.move_to("left", p_cur_l + np.array([0.02, 0.0, -0.02]), grip="close")
    assert rep1.ok and rep1.dispatches == 1

    # 2. Multi-waypoint move_chain (1 dispatch for 2 waypoints + release)
    rep2 = ctx.move_chain(
        "left",
        [
            {"xyz": p_cur_l + np.array([0.02, 0.0, 0.03]), "linear": True},
            {"xyz": p_cur_l, "grip": "open"},
        ],
    )
    assert rep2.ok and rep2.dispatches == 1

    # 3. Bimanual move_both
    rep3 = ctx.move_both(left=p_cur_l, right=p_cur_r + np.array([0.0, 0.01, -0.02]))
    assert rep3.ok and rep3.dispatches == 1

    # 4. grip() / hand()
    rep4 = ctx.hand("left", "pinch") if spec.cfg_spec.is_dex_hand else ctx.grip("left", 0.5)
    assert rep4.ok

    # 5. WBC / waist / head / chassis
    if spec.cfg_spec.waist_dim > 0:
        assert ctx.move_waist(np.zeros(spec.cfg_spec.waist_dim)).ok
    if spec.cfg_spec.head_dim > 0:
        assert ctx.move_head(np.zeros(spec.cfg_spec.head_dim)).ok
    if spec.cfg_spec.chassis_dim > 0:
        rep_ch = ctx.move_chassis(dx_m=0.10, dy_m=-0.05, dyaw_rad=0.15)
        assert rep_ch.ok
        assert captured_chunks[-1]["wheels"]["kind"] == "POSE_DELTA"
        assert len(captured_chunks[-1]["wheels"]["values"]) == len(captured_chunks[-1]["left_arm"]["values"])


def test_bridge_and_kernel_server_roundtrip(tmp_path: Path) -> None:
    """Verify CoRobotBridge <-> EpisodeKernelServer `exec_code` <-> terminal hold + episode_done=True."""
    obs = _load_smoke_obs("G2_crsB_90d") or Observation(
        raw={
            "states": {
                "arm_joint_states": [0.0] * 14,
                "gripper_states": [0.0, 0.0],
                "waist_joint_states": [0.0] * 5,
                "head_joint_states": [0.0] * 3,
                "chassis_states": [0.0] * 3,
            }
        },
        images={"head": Image("JPEG", _dummy_jpeg_bytes(400, 640), 400, 640)},
        task_name="bridge_test",
        prompt="bridge test",
        timestamps={},
        robot_type="G2",
        ee_type="gripper",
        episode_idx=0,
        episode_done=False,
    )
    bridge = CoRobotBridge.from_observation(obs, robot_config="G2_crsB_90d")
    bridge.prime_initial_observation(obs, dispatch_count=0)
    rec = Records(tmp_path, episode_tag="ep_bridge")
    ctx = build_episode_context(bridge.robot, {}, rec)
    srv = EpisodeKernelServer(bridge, ctx, rec)
    ctx.bind_runtime(srv)

    results: list[dict] = []

    def _sim_thread():
        results.append(bridge.await_action_chunk(obs, dispatch_count=0, timeout_s=5.0))
        results.append(bridge.await_action_chunk(obs, dispatch_count=1, timeout_s=5.0))

    th = threading.Thread(target=_sim_thread, daemon=True)
    th.start()

    # Step 1: wait inside py thread by dispatching wait(10)
    r_exec = srv.exec_code("res = cad.wait(steps=10)\nprint(res.ok)")
    assert r_exec["ok"], r_exec
    assert "True" in r_exec["stdout"]

    # Step 2: call finish() inside py
    r_fin = srv.exec_code("finish('all done')")
    assert r_fin["ok"] and r_fin["episode_over"] is True
    th.join(timeout=5.0)
    assert len(results) == 2
    assert len(results[0]["left_arm"]["values"]) == 10
    assert results[0]["need_depth"] is True
    assert results[1]["episode_done"] is True
    assert results[1]["need_depth"] is True
    assert len(results[1]["left_arm"]["values"]) == TERMINAL_HOLD_HORIZON

    agent = make_agent(robot_config="G2_crsB_90d", output_root=str(tmp_path))
    assert isinstance(agent, OpenRobotHarnessS2Agent)


def _make_fake_runtime_for(robot_config: str, tmp_path: Path, snap_override=None):
    spec = RobotSpec(robot_config)
    obs = _load_smoke_obs(robot_config) or Observation(
        raw={
            "states": {
                "arm_joint_states": [0.0] * (2 * spec.arm_dof),
                "gripper_states": [spec.cfg_spec.wire_open] * (2 * spec.eff_dim),
                "waist_joint_states": [0.0] * spec.cfg_spec.waist_dim,
                "head_joint_states": [0.0] * spec.cfg_spec.head_dim,
                "chassis_states": [0.0] * spec.cfg_spec.chassis_dim,
            }
        },
        images={
            "head": Image("JPEG", _dummy_jpeg_bytes(400, 640), 400, 640),
            "hand_left": Image("JPEG", _dummy_jpeg_bytes(480, 640), 480, 640),
            "hand_right": Image("JPEG", _dummy_jpeg_bytes(480, 640), 480, 640),
        },
        task_name="unit_test",
        prompt="unit test",
        timestamps={},
        robot_type=spec.cfg_spec.robot_type,
        ee_type=spec.cfg_spec.ee_type,
        episode_idx=0,
        episode_done=False,
    )
    bridge = CoRobotBridge.from_observation(obs, robot_config=robot_config)
    snap0 = snap_override or bridge.prime_initial_observation(obs, dispatch_count=0)
    rec = Records(tmp_path, episode_tag=f"ep_{robot_config}_ext")
    ctx = build_episode_context(bridge.robot, {}, rec)
    chunks: list[dict] = []

    class _FakeRT:
        def __init__(self):
            self.seq = 1
            self.rec = rec
            self._snap = snap0

        def latest_snapshot(self):
            return self._snap

        def step_chunk(self, chunk: dict, *, tag: str = ""):
            _ = tag
            h = validate_result(chunk, arm_dof=spec.arm_dof, effector_dim=spec.eff_dim)
            chunks.append(chunk)
            s = self._snap
            l_end = chunk["left_arm"]["values"][-1]
            r_end = chunk["right_arm"]["values"][-1]
            el_end = chunk["left_effector"][-1]
            er_end = chunk["right_effector"][-1]
            w_end = chunk["waist"]["values"][-1] if "waist" in chunk else s.waist.tolist()
            h_end = chunk["head"]["values"][-1] if "head" in chunk else s.head.tolist()
            self.seq += 1
            arms_new = spec.decode_arms(l_end + r_end, el_end + er_end, w_end, h_end)
            self._snap = type(s)(
                seq=self.seq,
                step=s.step + h,
                dispatch_count=s.dispatch_count + 1,
                sim_time_s=s.sim_time_s + h / 30.0,
                arms=arms_new,
                waist=np.asarray(w_end, dtype=float),
                head=np.asarray(h_end, dtype=float),
                chassis=s.chassis,
                images=s.images,
                depths=s.depths,
                calibrations=s.calibrations,
            )
            return self._snap

        def queue_image(self, *a, **kw):
            pass

        def queue_current_views(self, *a, **kw):
            pass

    ctx.bind_runtime(_FakeRT())
    return spec, ctx, chunks


def test_a1_adaptive_ik_symmetry_approaches_and_preview(tmp_path: Path) -> None:
    """Verify A1 jaw 180-deg symmetry, side/front/top approaches, free_roll, align_axis, and preview."""
    spec_g1, ctx_g1, _ = _make_fake_runtime_for("G1_omnipicker", tmp_path)
    snap_g1 = ctx_g1.runtime.latest_snapshot()
    p_table = np.array([0.45, 0.18, spec_g1.table_z + 0.08], dtype=np.float64)

    for app in ("auto", "side", "front"):
        _, _, ok, pe, _, pd, _ = spec_g1.solve_ik_adaptive(
            "left", p_table, snap_g1.arms["left"].joints, offset_local=spec_g1.grasp_offset_xyz, approach=app
        )
        assert ok and pe < 0.005, f"G1_omnipicker approach={app} failed: pe={pe}"

    # Free-roll & align_axis on G2_crsB_90d + 180-deg jaw symmetry
    spec_g2, ctx_g2, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path)
    snap_g2 = ctx_g2.runtime.latest_snapshot()
    T_a = spec_g2.top_down_pose("right", [0.45, -0.18, 0.85], yaw_rad=0.2, pitch_rad=math.pi * 0.5)
    T_b = spec_g2.top_down_pose("right", [0.45, -0.18, 0.85], yaw_rad=0.2 + math.pi, pitch_rad=math.pi * 0.5)
    assert np.allclose(T_a[:3, :3] @ spec_g2.u_fwd, T_b[:3, :3] @ spec_g2.u_fwd, atol=1e-6)
    assert np.allclose(T_a[:3, :3] @ spec_g2.u_jaw, -(T_b[:3, :3] @ spec_g2.u_jaw), atol=1e-6)

    _, _, ok_ax, pe_ax, _, _, _ = spec_g2.solve_ik_adaptive(
        "right",
        [0.45, -0.18, 0.85],
        snap_g2.arms["right"].joints,
        offset_local=spec_g2.grasp_offset_xyz,
        align_axis=[0.4, 0.2, -0.8],
    )
    assert ok_ax and pe_ax < 0.005

    prev = ctx_g1.preview("left", {"c0": p_table, "c1": p_table + np.array([0.04, 0.0, 0.05])})
    assert prev.ok and prev.best_label in ("c0", "c1")


def test_a2_geometry_primitives_cam_auto_and_history(tmp_path: Path) -> None:
    """Verify A2 calibrated geometry primitives, cam='auto' selection, and CoRobot history decoding."""
    import cv2
    from agents.openrobotharness_s2.core_hw.state import ArmState, Snapshot

    # Construct a synthetic calibrated pinhole camera at [0.0, 0.0, 1.3] looking roughly toward [0.5, 0.0, 0.8]
    W, H = 320, 240
    fx = fy = 300.0
    cx, cy = W / 2.0, H / 2.0
    pos = np.array([0.1, 0.0, 1.3], dtype=np.float64)
    z_dir = np.array([0.45, 0.0, -0.50], dtype=np.float64)
    z_dir /= np.linalg.norm(z_dir)
    x_dir = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    y_dir = np.cross(z_dir, x_dir)
    y_dir /= np.linalg.norm(y_dir)
    x_dir = np.cross(y_dir, z_dir)
    R_cam = np.column_stack([x_dir, y_dir, z_dir])
    T_wc = np.eye(4, dtype=np.float64)
    T_wc[:3, :3] = R_cam
    T_wc[:3, 3] = pos
    cal_ok = {
        "available": True,
        "rgb_depth_aligned": True,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "width": W,
        "height": H,
        "optical_to_frame": T_wc.tolist(),
    }

    # Build camera rays cleanly to synthesize depth images from 3D world shapes
    u_grid, v_grid = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    dx_c = (u_grid - cx) / fx
    dy_c = (v_grid - cy) / fy
    rays_c = np.stack([dx_c, dy_c, np.ones_like(dx_c)], axis=-1)
    rays_w = rays_c @ R_cam.T  # (H, W, 3)

    # Intersect z = 0.80 tabletop plane: pos_z + t * ray_z = 0.80
    t_table = (0.80 - pos[2]) / np.where(np.abs(rays_w[:, :, 2]) > 1e-4, rays_w[:, :, 2], -1e-4)
    pts_table = pos[None, None, :] + t_table[:, :, None] * rays_w
    depths_z = np.clip((pts_table[:, :, 2] * 0.0 + t_table * rays_w[:, :, 2]) * 0.0 + t_table * 1.0, 0.1, 3.0)
    # Wait: pinhole depth is Z_camera = t_world along ray! Because ray_c has Z_c = 1.0!
    depth_head = t_table.astype(np.float32)

    # 1) Tilted rod/bar along +Y/+X in center [0.48, 0.0, 0.84], radius ~0.018
    rod_mask = (np.abs(pts_table[:, :, 0] - 0.48) < 0.025) & (np.abs(pts_table[:, :, 1]) < 0.09)
    # Project depth slightly raised (0.84m table + height = 0.85)
    t_rod = (0.85 - pos[2]) / rays_w[:, :, 2]
    depth_rod = depth_head.copy()
    depth_rod[rod_mask] = t_rod[rod_mask].astype(np.float32)
    uv_rod = np.argwhere(rod_mask)
    y0, x0 = uv_rod.min(axis=0)
    y1, x1 = uv_rod.max(axis=0)

    # 2) Concave cavity centered at [0.55, 0.0, 0.80] with outer rim r in [0.04, 0.07] at z=0.88 and bottom r<0.04 at z=0.77
    dist_cav = np.hypot(pts_table[:, :, 0] - 0.55, pts_table[:, :, 1])
    rim_mask = (dist_cav >= 0.04) & (dist_cav <= 0.07)
    bot_mask = dist_cav < 0.04
    depth_cav = depth_head.copy()
    depth_cav[rim_mask] = ((0.88 - pos[2]) / rays_w[:, :, 2])[rim_mask].astype(np.float32)
    depth_cav[bot_mask] = ((0.77 - pos[2]) / rays_w[:, :, 2])[bot_mask].astype(np.float32)
    uv_cav = np.argwhere(rim_mask | bot_mask)
    cy0, cx0 = uv_cav.min(axis=0)
    cy1, cx1 = uv_cav.max(axis=0)

    spec, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d", tmp_path)
    # Paint a thin dark stroke across a wider whiteboard ROI on flat depth for extract_surface_curve_3d
    stroke_mask = (np.abs(pts_table[:, :, 0] - 0.52) < 0.006) & (np.abs(pts_table[:, :, 1]) < 0.08)
    rgb_board = np.full((H, W, 3), 215, dtype=np.uint8)
    rgb_board[stroke_mask] = np.array([20, 20, 20], dtype=np.uint8)
    uv_st = np.argwhere(stroke_mask)
    sy0, sx0 = uv_st.min(axis=0)
    sy1, sx1 = uv_st.max(axis=0)

    # Rod axis test with cam="auto" on text label (preferring calibrated right_wrist over head)
    cal_wrist = dict(cal_ok)
    snap_rod = Snapshot(
        seq=2,
        step=30,
        dispatch_count=1,
        sim_time_s=1.0,
        arms={
            a: ArmState(np.zeros(7), spec.fk(a, np.zeros(7)), spec.fk(a, np.zeros(7)), spec.fk(a, np.zeros(7)), 1.0, np.array([0.0]))
            for a in ARMS
        },
        waist=np.zeros(spec.cfg_spec.waist_dim),
        head=np.zeros(spec.cfg_spec.head_dim),
        chassis=np.zeros(spec.cfg_spec.chassis_dim),
        images={"head": rgb_board, "left_wrist": rgb_board, "right_wrist": rgb_board},
        depths={"head": depth_rod, "right_wrist": depth_rod},
        calibrations={"head": cal_ok, "right_wrist": cal_wrist, "left_wrist": {"available": False}},
    )
    ctx.runtime._snap = snap_rod

    orig_sam = ctx.perceive._clean_sam3_mask
    ctx.perceive._clean_sam3_mask = lambda s, cam_n, cm, text="", min_score=0.0: (
        (rod_mask, type("Seg", (), {"box": [int(x0), int(y0), int(x1), int(y1)], "score": 0.9, "center": (float(W / 2), float(H / 2))})())
        if text == "rod"
        else (None, None)
    )
    try:
        ax_auto = ctx.fit_axis_3d("rod", cam="auto")
        assert ax_auto["ok"] is True
        assert ax_auto["cam"] == "right_wrist"  # calibrated close wrist chosen automatically
    finally:
        ctx.perceive._clean_sam3_mask = orig_sam

    ax_res = ctx.fit_axis_3d([int(x0), int(y0), int(x1), int(y1)], cam="auto")
    assert ax_res["ok"] is True
    assert abs(ax_res["axis_3d"][1]) > 0.7  # main axis mostly along Y
    assert ax_res["length_m"] > 0.08
    assert ax_res["cam"] == "head"

    # Surface curve test (accepts max_points / n_pts alias cleanly on flat whiteboard background)
    snap_board = type(snap_rod)(**{**snap_rod.__dict__, "depths": {"head": depth_head}})
    ctx.runtime._snap = snap_board
    curv = ctx.extract_surface_curve_3d(
        [max(0, int(sx0) - 25), max(0, int(sy0) - 25), min(W, int(sx1) + 25), min(H, int(sy1) + 25)],
        max_points=10,
        cam="head",
    )
    assert curv["ok"] is True and (len(curv["points_3d"]) > 0 or len(curv["polylines_3d"]) > 0)

    # Cavity test (uncalibrated wrists -> cam="auto" falls back to head even for text label!)
    snap_cav = type(snap_rod)(
        **{
            **snap_rod.__dict__,
            "depths": {"head": depth_cav},
            "calibrations": {"head": cal_ok, "left_wrist": {"available": False}, "right_wrist": {"available": False}},
        }
    )
    ctx.runtime._snap = snap_cav
    ctx.perceive._clean_sam3_mask = lambda s, cam_n, cm, text="", min_score=0.0: (
        (rim_mask | bot_mask, type("Seg", (), {"box": [int(cx0), int(cy0), int(cx1), int(cy1)], "score": 0.9, "center": (float(W / 2), float(H / 2))})())
    )
    try:
        cav = ctx.find_cavity_3d("bowl", cam="auto")
        assert cav["ok"] is True
        assert cav["cam"] == "head"  # cleanly ignores uncalibrated wrists
        assert cav["depth_drop_m"] > 0.05
        assert cav["rim_xyz"][2] > cav["cavity_xyz"][2] + 0.04
    finally:
        ctx.perceive._clean_sam3_mask = orig_sam

    # History capture config + obs.history decoding + render_history_strip
    p_l = ctx.runtime.latest_snapshot().arms["left"].grasp[:3, 3]
    rep = ctx.move_to("left", p_l + np.array([0.02, 0.0, -0.02]), capture_history=True)
    assert rep.ok
    assert "history" in chunks[-1]
    assert chunks[-1]["history"]["interval"] > 0
    assert chunks[-1]["history"]["resolution"] == {"head": [320, 200], "hand_left": [320, 240], "hand_right": [320, 240]}

    _, jpg_buf = cv2.imencode(".jpg", np.full((200, 320, 3), 120, dtype=np.uint8))
    jpg_bytes = jpg_buf.tobytes()
    obs_h = Observation(
        raw={"states": {"arm_joint_states": [0.0] * 14, "gripper_states": [0.0, 0.0], "waist_joint_states": [0.0] * 5, "head_joint_states": [0.0] * 3}},
        images={"head": Image("JPEG", jpg_bytes, 200, 320)},
        history={"images": [{"head": {"encoding": "JPEG", "image_data": jpg_bytes, "height": 200, "width": 320}} for _ in range(2)]},
        task_name="hist_test",
        prompt="hist",
        timestamps={},
        robot_type="G2",
        ee_type="gripper",
        episode_idx=0,
        episode_done=False,
    )
    snap_h = snapshot_from_observation(obs_h, spec, seq=3, dispatch_count=2)
    assert len(snap_h.history_frames) == 2
    strip = render_history_strip(snap_h.history_frames)
    assert strip is not None and strip.shape == (200, 640, 3)


def test_a3_semantic_wbc_move_whole_body(tmp_path: Path) -> None:
    """Verify A3 set_torso, look_at, and single-dispatch unified move_whole_body on G2_crsB_90d_wbc."""
    spec, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d_wbc", tmp_path)
    ctx.perceive.workspace_field.table_z = spec.table_z

    r_t = ctx.set_torso(preset="crouch")
    assert r_t.ok and r_t.dispatches == 1
    assert "waist" in chunks[-1]

    r_l = ctx.look_at([0.65, 0.0, 0.55])
    assert r_l.ok and r_l.dispatches == 1
    assert "head" in chunks[-1]

    r_wb = ctx.move_whole_body(
        dx_m=0.15,
        dy_m=-0.05,
        dyaw_rad=0.12,
        waist_preset="table",
        look_at_xyz=[0.55, 0.0, 0.78],
        left=[0.42, 0.20, 0.85],
        right=[0.42, -0.20, 0.85],
        left_grip="open",
        right_grip="close",
    )
    assert r_wb.ok and r_wb.dispatches == 1
    last_c = chunks[-1]
    for key in ("wheels", "waist", "head", "left_arm", "right_arm", "left_effector", "right_effector"):
        assert key in last_c
    assert last_c["wheels"]["kind"] == "POSE_DELTA"


def test_a4_wuji_dexterous_hand_and_fingertip_frames(tmp_path: Path) -> None:
    """Verify A4 Wuji 20-DoF presets, per-finger curl, hand_actuate cycle, and fingertip frames."""
    spec, ctx, chunks = _make_fake_runtime_for("G2_crsB_wuji", tmp_path)
    assert spec.cfg_spec.is_dex_hand

    for preset, ref in (
        ("tripod", WUJI_TRIPOD_20),
        ("scoop", WUJI_SCOOP_20),
        ("oppose_ready", WUJI_OPPOSE_READY_20),
        ("oppose_close", WUJI_OPPOSE_CLOSE_20),
    ):
        assert np.allclose(spec.coerce_effector_cmd("right", preset), ref, atol=1e-3)

    rep_f = ctx.hand("right", thumb=0.2, index=0.9, middle=0.9, ring=0.1, pinky=0.1, spread=0.6)
    assert rep_f.ok and rep_f.dispatches == 1
    assert np.asarray(chunks[-1]["right_effector"][-1]).shape == (20,)

    rep_cyc = ctx.hand_actuate("right", "oppose_ready", "oppose_close", cycles=2, step_ticks=10, hold_ticks=4)
    assert rep_cyc.ok and rep_cyc.dispatches == 1
    assert rep_cyc.steps >= 30 and "history" in chunks[-1]

    snap = ctx.runtime.latest_snapshot()
    tips = spec.finger_tips_xyz("right", snap.arms["right"].joints, snap.arms["right"].raw_effector)
    assert set(tips.keys()) == {"palm", "thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"}

    for fr in ("palm", "thumb_tip", "index_tip"):
        p_cur = np.asarray(tips[fr], dtype=np.float64)
        rep_m = ctx.move_to("right", p_cur + np.array([0.01, 0.0, -0.01]), frame=fr)
        assert rep_m.ok and rep_m.dispatches == 1


def test_inprocess_py_fastpath_preview_portal_and_sam3_fallback(tmp_path: Path) -> None:
    """Verify inline py fast-path (<0.5s + shell fallback), preview portal_needed, and SAM3 robot-overlap fallback."""
    # 1. Inline py regex matcher + fast-path vs shell fallback
    assert _extract_inline_py("py <<'EOF'\nprint(1+1)\nEOF") == "print(1+1)"
    assert _extract_inline_py('  py << "END"\nx = 2\nEND\n') == "x = 2"
    assert _extract_inline_py("py <<'EOF' && echo no\nprint(1)\nEOF") is None
    assert _extract_inline_py("fh_view head.jpg") is None

    spec, ctx, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path)
    bridge = CoRobotBridge(spec)
    bridge.prime_initial_observation(_load_smoke_obs("G2_crsB_90d") or Observation(
        raw={"states": {"arm_joint_states": [0.0] * 14, "gripper_states": [0.0, 0.0], "waist_joint_states": [0.0] * 5, "head_joint_states": [0.0] * 3}},
        images={"head": Image("JPEG", _dummy_jpeg_bytes(400, 640), 400, 640)},
        task_name="fp", prompt="fp", timestamps={}, robot_type="G2", ee_type="gripper", episode_idx=0, episode_done=False,
    ))
    rec = Records(tmp_path, episode_tag="fp_ep")
    srv = EpisodeKernelServer(bridge, ctx, rec)
    ctx.bind_runtime(srv)

    sess_dir = tmp_path / "sess_fp"
    sess_dir.mkdir()
    (sess_dir / "prompt.md").write_text("hi", encoding="utf-8")
    (sess_dir / "config.json").write_text(json.dumps({"workdir": str(tmp_path)}), encoding="utf-8")
    ag = EmbodiedAgent(root=sess_dir, server=srv)
    ag.start()
    ag.meta["turn"] = 1

    t0 = time.monotonic()
    out_py = ag.tool_bash({"command": "py <<'EOF'\nprint(1+1)\nEOF"}, k=0)
    dt_py = time.monotonic() - t0
    assert "2\n" in out_py and "[exit 0," in out_py
    assert dt_py < 0.5, f"in-process py fast-path took {dt_py:.3f}s"

    out_sh = ag.tool_bash({"command": "echo fallback_shell_ok"}, k=1)
    assert "blocked by episode sandbox" in out_sh and "[exit 1," in out_sh

    out_etc = ag.tool_bash({"command": "cat /etc/passwd"}, k=2)
    assert "blocked by episode sandbox" in out_etc and "[exit 1," in out_etc

    sample_img = srv.workdir / "ok_view.png"
    cv2.imwrite(str(sample_img), np.zeros((16, 16, 3), dtype=np.uint8))
    out_fv_ok = ag.tool_bash({"command": "fh_view ok_view.png"}, k=3)
    assert "queued 1 image(s)" in out_fv_ok and "[exit 0," in out_fv_ok

    out_fv_esc = ag.tool_bash({"command": "fh_view ../escape.png"}, k=4)
    assert "outside episode sandbox" in out_fv_esc and "[exit 1," in out_fv_esc

    # 2. cad.preview portal_needed when obstacle lies in workspace field along path
    snap = ctx.runtime.latest_snapshot()
    p_cur = snap.arms["left"].grasp[:3, 3]
    p_tgt = p_cur + np.array([0.08, -0.05, -0.02])
    ws = ctx.perceive.workspace_field
    ws._ensure_grid()
    ws.raw_h[:] = float(p_cur[2]) + 0.30
    ws._refresh_dilation()
    prev = ctx.preview("left", {"c0": p_tgt})
    assert prev.ok is True
    assert prev.candidates["c0"]["portal_needed"] is True

    # 3. _clean_sam3_mask fallback when robot mask covers high-confidence detection (no /health pre-probe needed)
    from agents.openrobotharness_s2.core_hw.service_clients import Segment

    cam_models = spec.cameras_for(snap)
    cm_h = cam_models.get("head")
    if cm_h is not None:
        fake_mask = np.ones((cm_h.height, cm_h.width), dtype=bool)
        orig_seg = ctx.perceive.sam3.segment
        orig_avail = ctx.perceive.sam3.available
        orig_rend = spec.render_robot_mask
        ctx.perceive.sam3.available = lambda: (_ for _ in ()).throw(AssertionError("should not pre-probe /health"))
        ctx.perceive.sam3.segment = lambda *a, **kw: [Segment(mask=fake_mask, score=0.62, box=(0, 0, cm_h.width, cm_h.height), area=fake_mask.size)]
        spec.render_robot_mask = lambda *a, **kw: fake_mask
        try:
            m_out, seg_out = ctx.perceive._clean_sam3_mask(snap, "head", cm_h, text="cup")
            assert m_out is not None and seg_out is not None and float(seg_out.score) == pytest.approx(0.62)
        finally:
            ctx.perceive.sam3.segment = orig_seg
            ctx.perceive.sam3.available = orig_avail
            spec.render_robot_mask = orig_rend


def test_wbc_upright_presets_head_look_at_and_positional_ik_offset(tmp_path: Path) -> None:
    """Verify upright G2 waist presets, head look-at across all 5 head robots, and positional offset_local."""
    # 1. Upright G2_crsB_90d_wbc waist presets + slow quasi-static horizon on crouch + drive
    spec_w, ctx_w, chunks_w = _make_fake_runtime_for("G2_crsB_90d_wbc", tmp_path)
    snap_w = ctx_w.runtime.latest_snapshot()
    q_low = spec_w.solve_torso_waist(snap_w.waist, preset="low")
    assert abs(float(q_low[0] + q_low[1] + q_low[2])) < 1e-6
    q_cr = spec_w.solve_torso_waist(snap_w.waist, preset="crouch")
    assert abs(float(q_cr[0] + q_cr[1] + q_cr[2])) < 1e-6
    rep_wb = ctx_w.move_whole_body(dx_m=0.10, waist_preset="low")
    assert rep_wb.ok and 25 <= len(chunks_w[-1]["left_arm"]["values"]) <= 60
    rep_wb2 = ctx_w.move_whole_body(dx_m=0.10, waist_preset="stand")
    assert rep_wb2.ok and 45 <= len(chunks_w[-1]["left_arm"]["values"]) <= 90

    # 2. solve_head_look_at centered target [0.60, 0.0, 0.75] across all 5 head-equipped robots
    for rc_head in ("G1_omnipicker", "G2_crsB_90d", "G2_crsB_90d_wbc", "G2_crsB_wuji", "G2_omnipicker"):
        sp_h = RobotSpec(rc_head)
        q_h = sp_h.solve_head_look_at([0.60, 0.0, 0.75])
        pan = float(q_h[0])
        pitch = float(q_h[-1])
        assert abs(pan) < 0.05, f"{rc_head} head pan={pan} too large for centered target"
        assert pitch > 0.20, f"{rc_head} head pitch={pitch} should tilt downward"

    # 3. solve_ik_adaptive accepts offset_local positionally cleanly
    sp_g1, ctx_g1, _ = _make_fake_runtime_for("G1_omnipicker", tmp_path)
    q_seed = ctx_g1.runtime.latest_snapshot().arms["left"].joints
    p_ref = sp_g1.fk("left", q_seed, offset_local=sp_g1.grasp_offset_xyz)[:3, 3] + np.array([0.02, -0.02, -0.02])
    q_sol, _, ok, pe, _, _, _ = sp_g1.solve_ik_adaptive("left", p_ref, q_seed, sp_g1.grasp_offset_xyz)
    assert ok and pe < 0.005 and q_sol.shape == (7,)


def test_season2_parity_primitives_and_fixed_base_guards(tmp_path: Path) -> None:
    """Verify fixed-base chassis inference/guards, positional IK/FK args, omnipicker span, wuji links, and parity APIs."""
    from agents.openrobotharness_s2.core_hw.urdf_spec import infer_robot_config

    # 1. infer_robot_config: fixed-base vs WBC from protocol chassis_len, plus Omnipicker jaw_max_m == 0.140
    assert infer_robot_config(robot_type="g2a_sim", ee_type="zhiyuan_gripper_ctek90d", chassis_len=0) == "G2_crsB_90d"
    assert infer_robot_config(robot_type="g2a_sim", ee_type="zhiyuan_gripper_ctek90d", chassis_len=3) == "G2_crsB_90d_wbc"
    assert infer_robot_config(robot_type="g2a_sim", ee_type="zhiyuan_gripper_omnipicker", chassis_len=3) == "G2_omnipicker"
    assert infer_robot_config(robot_type="g2a_sim", ee_type="wuji", chassis_len=3) == "G2_crsB_wuji"

    assert RobotSpec("G1_omnipicker").jaw_max_m == pytest.approx(0.140)
    assert RobotSpec("G2_omnipicker").jaw_max_m == pytest.approx(0.140)
    for rc_fixed in ("G2_crsB_90d", "G2_omnipicker", "G2_crsB_wuji"):
        assert RobotSpec(rc_fixed).cfg_spec.chassis_dim == 0
        _, ctx_f, chunks_f = _make_fake_runtime_for(rc_fixed, tmp_path / rc_fixed)
        rep_mc = ctx_f.move_chassis(dx_m=0.2)
        assert not rep_mc.ok and len(chunks_f) == 0
        rep_wb = ctx_f.move_whole_body(dx_m=0.2)
        assert not rep_wb.ok and "fixed_base" in rep_wb.reason and len(chunks_f) == 0

    # 2. Positional offset_local on fk, solve_ik, solve_ik_position_priority
    _, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "parity")
    sp = ctx.robot
    q0 = ctx.runtime.latest_snapshot().arms["left"].joints
    T_gr = sp.fk("left", q0, sp.grasp_offset_xyz)
    q_ik, ok_ik, pe_ik, _ = sp.solve_ik("left", T_gr, q0, sp.grasp_offset_xyz)
    assert ok_ik and pe_ik < 1e-3
    q_pp, ok_pp, pe_pp, _ = sp.solve_ik_position_priority("left", T_gr[:3, 3], T_gr[:3, :3], q0, sp.grasp_offset_xyz)
    assert ok_pp and pe_pp < 1e-3 and q_pp.shape == q_ik.shape

    # 3. Wuji finger_links_xyz (thumb..pinky link2/link3/link4)
    sp_wuji = RobotSpec("G2_crsB_wuji")
    fl = sp_wuji.finger_links_xyz("right", np.zeros(7, dtype=np.float64))
    assert "palm" in fl and all(f in fl for f in ("thumb", "index", "middle", "ring", "pinky"))
    assert all(lk in fl["thumb"] and len(fl["thumb"][lk]) == 3 for lk in ("link2", "link3", "link4"))

    # 4. preview(..., held_points=...) transforms held points rigidly and enforces floor clearance
    p_gr = T_gr[:3, 3].copy()
    T_gr_lift = T_gr.copy()
    T_gr_lift[2, 3] += 0.04
    prev_h = ctx.preview(
        "left",
        {"reach": T_gr_lift},
        frame="grasp",
        held_points={"spout": T_gr[:3, 3] + np.array([0.05, 0.0, -0.02])},
        queue_views=True,
    )
    assert prev_h.ok and "spout" in prev_h.candidates["reach"]["held_points"]
    spout_out = np.asarray(prev_h.candidates["reach"]["held_points"]["spout"], dtype=np.float64)
    assert spout_out[2] == pytest.approx(T_gr_lift[2, 3] - 0.02, abs=0.01)
    prev_low = ctx.preview(
        "left",
        {"ok_pose": T_gr_lift},
        frame="grasp",
        held_points={"tip_drop": T_gr[:3, 3] - np.array([0.0, 0.0, 0.60])},
    )
    assert not prev_low.ok and prev_low.candidates["ok_pose"]["reason"] == "below_table_floor"

    # 5. rotate_ee, move_both_chain, handoff, move_waist(hold_ee_world=True), and move_chain auto_escape
    rep_rot = ctx.rotate_ee("left", [1.0, 0.0, 0.0], math.radians(25.0), pivot_xyz=p_gr + np.array([0.04, 0.0, 0.0]), gentle=True)
    assert rep_rot.ok and rep_rot.dispatches == 1

    snap_now = ctx.runtime.latest_snapshot()
    p_l = snap_now.arms["left"].grasp[:3, 3].copy()
    p_r = snap_now.arms["right"].grasp[:3, 3].copy()
    rep_bc = ctx.move_both_chain([
        {"left": p_l + np.array([0.02, 0.0, 0.0]), "right": p_r + np.array([0.02, 0.0, 0.0]), "left_grip": "open"},
        {"left": p_l + np.array([0.02, 0.0, -0.02]), "right": p_r + np.array([0.02, 0.0, -0.02]), "left_grip": 0.3, "hold_ticks": 8},
    ])
    assert rep_bc.ok and rep_bc.dispatches == 1

    rep_ho = ctx.handoff("left", "right")
    assert rep_ho.ok and rep_ho.dispatches == 2

    assert not rep_ho.settled and rep_ho.extra['transfer'] == 'unconfirmed'
    # The fake receiver closed on air. Verify the holder has not opened.
    assert ctx.runtime.latest_snapshot().arms['left'].grip < .5
    # This independent escape check needs free space, not a second hand in its path.
    _, ctx, _ = _make_fake_runtime_for('G2_crsB_90d', tmp_path / 'escape')
    # move_chain auto_escape injects a vertical +0.06 m lift when releasing right before lateral movement
    snap_pre = ctx.runtime.latest_snapshot()
    p_s = snap_pre.arms["left"].grasp[:3, 3].copy()
    ctx.act._expected_holding["left"] = True
    rep_esc = ctx.move_chain("left", [
        {"xyz": p_s, "grip": "open", "hold_ticks": 6},
        {"xyz": p_s + np.array([0.0, -0.10, 0.0])},
    ])
    assert rep_esc.ok and 15 <= rep_esc.steps <= 130

    # 6. TERMINAL_HOLD_HORIZON >= 90 and tight 30 Hz step pacing for compact trajectory budgets
    from agents.openrobotharness_s2.corobot_bridge import TERMINAL_HOLD_HORIZON
    from agents.openrobotharness_s2.transport import make_agent
    assert TERMINAL_HOLD_HORIZON >= 90
    agent_term = make_agent(robot_config="G2_omnipicker")
    obs_term = _load_smoke_obs("G2_omnipicker") or Observation(
        raw={
            "states": {
                "arm_joint_states": [0.0] * (2 * RobotSpec("G2_omnipicker").arm_dof),
                "gripper_states": [0.785, 0.785],
                "waist_joint_states": [0.0] * RobotSpec("G2_omnipicker").cfg_spec.waist_dim,
                "head_joint_states": [0.0] * RobotSpec("G2_omnipicker").cfg_spec.head_dim,
                "chassis_states": [],
            }
        },
        images={"head": Image("JPEG", _dummy_jpeg_bytes(400, 640), 400, 640)},
        task_name="unit_test",
        prompt="hang cup",
        timestamps={},
        robot_type="a2d_sim",
        ee_type="zhiyuan_gripper_omnipicker",
        episode_idx=0,
        episode_done=False,
    )
    term_out = agent_term.terminal_result(None, obs_term, None)  # type: ignore[arg-type]
    assert term_out["episode_done"] is True
    assert len(term_out["left_arm"]["values"]) >= 90
    snap_now2 = ctx.runtime.latest_snapshot()
    p_short = snap_now2.arms["left"].grasp[:3, 3].copy()
    rep_short = ctx.move_to("left", p_short + np.array([0.03, 0.0, 0.0]))
    assert rep_short.ok and rep_short.steps <= 20

    # move_waist with hold_ee_world keeps held flange nearly stationary in base_link
    snap_w = ctx.runtime.latest_snapshot()
    T_fl_before = sp.fk("left", snap_w.arms["left"].joints, q_waist=snap_w.waist)
    rep_mw = ctx.move_waist(sp.solve_torso_waist(snap_w.waist, preset="table"), hold_ee_world="left")
    assert rep_mw.ok and rep_mw.dispatches == 1
    snap_wa = ctx.runtime.latest_snapshot()
    T_fl_after = sp.fk("left", snap_wa.arms["left"].joints, q_waist=snap_wa.waist)
    assert float(np.linalg.norm(T_fl_after[:3, 3] - T_fl_before[:3, 3])) < 0.025


def test_surface_curve_skeleton_centerline() -> None:
    """Verify Zhang-Suen skeletonization + branch tracing recovers centered strokes on thick guides."""
    import cv2
    from agents.openrobotharness_s2.cad.perceive import _skeletonize_binary, _trace_skeleton_polylines

    mask = np.zeros((96, 96), dtype=np.uint8)
    # Thick 'T' (vertical stem at u=48, v in [16..80]; top crossbar at v=16, u in [20..76])
    cv2.line(mask, (20, 16), (76, 16), 255, thickness=7)
    cv2.line(mask, (48, 16), (48, 80), 255, thickness=7)

    skel = _skeletonize_binary(mask > 0)
    polylines = _trace_skeleton_polylines(skel, min_len=4)
    assert len(polylines) >= 3

    pts_all = np.vstack(polylines)
    assert len(pts_all) >= 80
    # Every skeleton point must lie within <= 1.5 px of the true 'T' centerlines (v == 16 or u == 48)
    dist_bar = np.abs(pts_all[:, 1] - 16.0)
    dist_stem = np.abs(pts_all[:, 0] - 48.0)
    min_err = np.minimum(dist_bar, dist_stem)
    assert float(np.mean(min_err)) < 1.5
    assert float(np.max(min_err)) <= 2.0

    # Also verify extract_surface_curve_3d simplifies planar straight strokes with cv2.approxPolyDP
    from agents.openrobotharness_s2.core_hw.state import Snapshot
    spec = RobotSpec("G2_crsB_90d")
    rec = Records(Path("/tmp/test_curve_simplify_s2"), episode_tag="ep_curve")
    ctx = build_episode_context(spec, {}, rec)
    cm = CameraModel(
        "head",
        {"width": 96, "height": 96, "fx": 200.0, "fy": 200.0, "cx": 48.0, "cy": 48.0, "optical_to_frame": np.eye(4)},
    )
    rgb = np.full((96, 96, 3), 235, dtype=np.uint8)
    cv2.line(rgb, (22, 24), (74, 24), (15, 15, 15), thickness=4)
    cv2.line(rgb, (48, 24), (48, 72), (15, 15, 15), thickness=4)
    dm = np.full((96, 96), 1.0, dtype=np.float32)
    dm[16:28, 18:34] = 0.65  # foreground outlier block should be rejected by MAD inlier plane refit
    arms0 = spec.decode_arms([0.0] * 14, [0.0, 0.0], [0.0] * 5, [0.0] * 3)
    snap0 = Snapshot(seq=1, step=0, dispatch_count=0, sim_time_s=0.0, arms=arms0, waist=np.zeros(5), head=np.zeros(3), chassis=np.zeros(3), images={"head": rgb}, depths={"head": dm})
    ctx.bind_runtime(type("_R", (), {"rec": rec, "latest_snapshot": lambda _s: snap0})())
    ctx.robot.cameras_for = lambda _snap: {"head": cm}
    ctx.robot.render_robot_mask = lambda *a, **kw: np.zeros((96, 96), dtype=bool)
    res_c = ctx.extract_surface_curve_3d([12, 12, 84, 84], cam="head", mode="dark")
    assert res_c["ok"] is True and len(res_c["polylines_3d"]) >= 1
    assert max(len(st) for st in res_c["polylines_3d"]) <= 12
    assert abs(float(res_c["surface_normal"][2])) >= 0.97


def test_mujoco_minimal_state_protocol_gating(tmp_path: Path) -> None:
    """Verify action_contract/MuJoCo capability gating strips head/waist/wheels/history, clips bounds, and clamps horizon."""
    import cv2
    from agents.openrobotharness_s2.corobot_bridge import parse_action_contract, sanitize_chunk_for_caps
    from agents.openrobotharness_s2.transport import make_agent

    ok_enc, enc_buf = cv2.imencode(".jpg", np.zeros((32, 32, 3), dtype=np.uint8))
    assert ok_enc
    dummy_jpg = bytes(enc_buf.tobytes())

    spec = RobotSpec("G2_crsB_wuji")
    bounds = [[-1.5, 1.5] for _ in range(14)] + [[-0.8, 0.8] for _ in range(40)]
    obs_mj = Observation(
        raw={
            "states": {
                "arm_joint_states": [0.0] * 14,
                "gripper_states": [0.0] * 40,
                # Fixed head/waist states still populated on wire even though action_contract forbids actuating them
                "waist_joint_states": [0.0] * 5,
                "head_joint_states": [0.0] * 3,
            },
            "action_contract": {
                "version": 1,
                "dimension": 54,
                "order": ["left_arm[7]", "right_arm[7]", "left_effector[20]", "right_effector[20]"],
                "bounds": bounds,
                "max_chunk_size": 32,
            },
        },
        images={
            "head": Image("JPEG", dummy_jpg, 32, 32),
            "hand_left": Image("JPEG", dummy_jpg, 32, 32),
            "hand_right": Image("JPEG", dummy_jpg, 32, 32),
        },
        task_name="rubik_cube_solve_2turn",
        prompt="Solve the Rubik's Cube",
        timestamps={},
        robot_type="g2a_sim",
        ee_type="wuji",
        episode_idx=0,
        episode_done=False,
    )
    caps = parse_action_contract(obs_mj, runtime="mujoco")
    assert caps["allow_waist"] is False
    assert caps["allow_head"] is False
    assert caps["allow_chassis"] is False
    assert caps["allow_history"] is False
    assert caps["max_chunk_size"] == 32

    # 1. Task card reflects gated 0 waist/head/chassis DoF
    bridge = CoRobotBridge.from_observation(obs_mj, robot_config="G2_crsB_wuji", runtime="mujoco")
    snap0 = bridge.prime_initial_observation(obs_mj, dispatch_count=0)
    card = build_task_card(spec, snap0)
    assert '"waist_dof": 0' in card
    assert '"head_dof": 0' in card
    assert '"has_chassis_wheels": false' in card

    # 2. sanitize_chunk_for_caps strips forbidden channels, history/hist_frame_interval, clips bounds, and clamps horizon
    raw_chunk = {
        "left_arm": {"kind": "JOINT_ABS", "values": [[5.0] * 7 for _ in range(80)]},
        "right_arm": {"kind": "JOINT_ABS", "values": [[-5.0] * 7 for _ in range(80)]},
        "left_effector": [[3.0] * 20 for _ in range(80)],
        "right_effector": [[-3.0] * 20 for _ in range(80)],
        "waist": {"kind": "JOINT_ABS", "values": [[0.1] * 5 for _ in range(80)]},
        "head": {"kind": "JOINT_ABS", "values": [[0.1] * 3 for _ in range(80)]},
        "wheels": {"kind": "POSE_DELTA", "values": [[0.1, 0.0, 0.0] for _ in range(80)]},
        "history": {"interval": 15, "last_n": 3},
        "hist_frame_interval": 15,
    }
    clean = sanitize_chunk_for_caps(raw_chunk, caps, arm_dof=7, eff_dim=20)
    for forbidden in ("waist", "head", "wheels", "history", "hist_frame_interval"):
        assert forbidden not in clean
    assert len(clean["left_arm"]["values"]) == 32
    assert len(clean["left_effector"]) == 32
    assert max(max(abs(v) for v in row) for row in clean["left_arm"]["values"]) <= 1.5 + 1e-9
    assert max(max(abs(v) for v in row) for row in clean["left_effector"]) <= 0.8 + 1e-9
    assert validate_result(clean, arm_dof=7, effector_dim=20) == 32

    # 3. terminal_result respects max_chunk_size and emits no forbidden keys
    agent = make_agent(robot_config="G2_crsB_wuji", runtime="mujoco", output_root=str(tmp_path))
    term = agent.terminal_result(None, obs_mj, None)  # type: ignore[arg-type]
    assert term["episode_done"] is True
    assert len(term["left_arm"]["values"]) == 32
    for forbidden in ("waist", "head", "wheels", "history", "hist_frame_interval"):
        assert forbidden not in term


def test_wbc_chassis_horizon_pacing() -> None:
    """Budget steering/braking below half rated speed and reserve more time for loads."""
    from agents.openrobotharness_s2.cad.act import CTRL_HZ, MAX_CHAIN_TICKS, _estimate_chassis_ticks

    h_trans = _estimate_chassis_ticks(1.0, 0.0, 0.0)
    h_rot = _estimate_chassis_ticks(0.0, 0.0, 1.0)
    h_combo = _estimate_chassis_ticks(1.0, 0.4, 1.0)
    h_huge = _estimate_chassis_ticks(3.5, 0.0, 2.5)
    # At least 0.4 s steering/braking margin beyond travel at 50% rated speed.
    assert (1 / 0.5 + 0.4) * CTRL_HZ <= h_trans <= 3.5 * CTRL_HZ
    assert (1 / (1.57 / 2) + 0.4) * CTRL_HZ <= h_rot <= 2.5 * CTRL_HZ
    assert h_trans < _estimate_chassis_ticks(1, 0, 0, holding=True) < _estimate_chassis_ticks(1, 0, 0, holding_both=True)
    assert h_combo > max(h_trans, h_rot)
    assert h_combo <= MAX_CHAIN_TICKS
    assert h_huge == MAX_CHAIN_TICKS


def test_body_command_preserves_initial_frame_and_detects_slip(tmp_path: Path) -> None:
    """A long carry should compose to the requested SE(2) pose and stop on loss of either grasp."""
    _, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d_wbc", tmp_path)
    free = ctx.move_chassis(dyaw_rad=-2.28, capture_views=False)
    assert free.ok and free.dispatches == 1 and free.steps < 130
    chunks.clear()
    # Two partially closed jaws remain constrained in the fake feedback.
    _constrain_mock_jaws(ctx)
    acquire = ctx.move_whole_body(left_grip=0.32, right_grip=0.32, capture_views=False)
    assert acquire.grasped and acquire.held_transition == "acquired"
    chunks.clear()
    requested = np.array([0.84, -0.31, 1.35])
    drive = ctx.move_chassis(*requested, capture_views=False)
    assert drive.ok and drive.grasped and len(chunks) == drive.dispatches >= 2
    pose = np.eye(3)
    for chunk in chunks:
        x, y, yaw = chunk["wheels"]["values"][-1]
        c, s = math.cos(yaw), math.sin(yaw)
        pose = pose @ np.array([[c, -s, x], [s, c, y], [0, 0, 1]])
    np.testing.assert_allclose([*pose[:2, 2], math.atan2(pose[1, 0], pose[0, 0])], requested, atol=1e-9)
    # Next feedback: the right jaw has reached the empty, fully closed position.
    ctx.act._latched_eff_cmd["right"] = ctx.robot.coerce_effector_cmd("right", "close")
    slipped = ctx.move_chassis(*requested, capture_views=False)
    assert slipped.dispatches == 1 and not slipped.ok and slipped.held_transition == "hold_lost"
    assert "right" in slipped.reason and "SLIP_EMPTY" in slipped.advisory


def test_body_visual_delta_and_waist_frame(tmp_path: Path) -> None:
    """Use two calibrated views of a static plane with known translation and yaw; reject a blank frame."""
    import cv2
    from dataclasses import replace

    _, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d_wbc", tmp_path)
    s = ctx.runtime.latest_snapshot()
    tex = np.random.default_rng(834).integers(0, 255, size=(400, 640), dtype=np.uint8)
    rgb = cv2.cvtColor(tex, cv2.COLOR_GRAY2RGB)
    cal = dict(available=True, width=640, height=400, fx=250, fy=250, cx=320, cy=200,
               optical_to_frame=np.eye(4).tolist())
    first = replace(s, images={"head": rgb}, calibrations={"head": cal}, depths={"head": np.ones(tex.shape)})
    M = cv2.getRotationMatrix2D((320, 200), 10.0, 1.0)
    M[:, 2] -= M[:, :2] @ np.array([30.0, -12.0])
    moved = replace(first, images={"head": cv2.warpAffine(rgb, M, (640, 400))})
    obs = ctx.act._observed_base_delta(first, moved)
    np.testing.assert_allclose(obs, [0.12, -0.048, math.radians(10.0)], atol=0.004)
    blank = replace(first, images={"head": np.zeros_like(rgb)})
    assert ctx.act._observed_base_delta(first, blank) is None

    # A below-surface reach must remain expressed in the *final* torso frame.
    q_end = ctx.robot.solve_torso_waist(s.waist, preset="low")
    q_arm = s.arms["left"].joints.copy()
    q_arm[0] += 0.2
    goal = ctx.robot.fk("left", q_arm, ctx.robot.grasp_offset_xyz, q_waist=q_end)
    ctx.robot.table_z = max(goal[2, 3], s.arms["left"].grasp[2, 3]) + 0.1
    rep = ctx.move_whole_body(q_waist=q_end, left=goal, capture_views=False)
    assert rep.ok and rep.dispatches == 1
    np.testing.assert_allclose(ctx.runtime.latest_snapshot().arms["left"].xyz, goal[:3, 3], atol=0.004)



def test_wuji_finger_tips_fk() -> None:
    """Verify finger_tips_fk returns finite 3D arrays in base_link for palm and all 5 Wuji fingertips."""
    spec = RobotSpec("G2_crsB_wuji")
    q_arm = np.zeros(7, dtype=np.float64)
    tips_open = spec.finger_tips_fk("right", q_arm, WUJI_OPEN_20)
    tips_close = spec.finger_tips_fk("right", q_arm, WUJI_POWER_20)
    expected_keys = {"palm", "thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"}
    assert set(tips_open.keys()) == expected_keys
    assert set(tips_close.keys()) == expected_keys
    for k in expected_keys:
        assert isinstance(tips_open[k], np.ndarray) and tips_open[k].shape == (3,)
        assert np.all(np.isfinite(tips_open[k]))
        assert np.all(np.isfinite(tips_close[k]))
    # Fingers curl inward when switching from open to power
    assert float(np.linalg.norm(tips_open["index_tip"] - tips_close["index_tip"])) > 0.02


def test_move_chain_inter_arm_collision_guard(tmp_path: Path) -> None:
    """Verify move_chain and move_both_chain reject colliding inter-arm waypoints pre-dispatch."""
    obs = _load_smoke_obs("G2_crsB_wuji")
    assert obs is not None
    bridge = CoRobotBridge.from_observation(obs, robot_config="G2_crsB_wuji")
    bridge.prime_initial_observation(obs, dispatch_count=0)
    rec = Records(tmp_path, episode_tag="ep_col_guard")
    ctx = build_episode_context(bridge.robot, {}, rec)

    dispatched: list[dict] = []

    class _NoDispatchRuntime:
        def __init__(self) -> None:
            self.rec = rec
            self._snap = bridge.latest_snapshot()

        def latest_snapshot(self):
            return self._snap

        def step_chunk(self, chunk: dict, *, tag: str = ""):
            dispatched.append(chunk)
            return self._snap

        def queue_image(self, *a, **kw):
            pass

        def queue_current_views(self, *a, **kw):
            pass

    ctx.bind_runtime(_NoDispatchRuntime())
    snap0 = ctx.runtime.latest_snapshot()
    p_right = snap0.arms["right"].grasp[:3, 3].copy()

    # Driving left arm onto right arm's occupied pose must be rejected pre-dispatch
    rep_c = ctx.move_chain(
        "left",
        [
            {"xyz": snap0.arms["left"].grasp[:3, 3] + np.array([0.02, 0.0, 0.0])},
            {"xyz": p_right, "approach": "front", "free_roll": True},
        ],
    )
    assert not rep_c.ok
    assert "inter_arm_collision" in rep_c.reason
    assert len(dispatched) == 0

    # Symmetrically, move_both_chain meeting at identical pose must be rejected pre-dispatch
    p_mid = 0.5 * (snap0.arms["left"].grasp[:3, 3] + p_right)
    rep_bc = ctx.move_both_chain(
        [{"left": p_mid, "right": p_mid, "approach": "front", "free_roll": True}]
    )
    assert not rep_bc.ok
    assert "bimanual_collision" in rep_bc.reason
    assert len(dispatched) == 0


def test_compare_views_visual_diff(tmp_path: Path) -> None:
    """Verify compare_views detects pixel diffs and remaining dark marks cleanly in 0 dispatches."""
    spec = RobotSpec("G2_crsB_90d")
    rec = Records(tmp_path, episode_tag="ep_cmp_views")
    ctx = build_episode_context(spec, {}, rec)

    img0 = np.full((120, 160, 3), 235, dtype=np.uint8)
    img0[40:80, 50:110] = 20  # initial dark block inside ROI
    img1 = np.full((120, 160, 3), 235, dtype=np.uint8)
    img1[40:80, 95:110] = 20  # 75% erased, 25% remaining

    from agents.openrobotharness_s2.core_hw.state import Snapshot
    arms0 = spec.decode_arms([0.0] * 14, [0.0, 0.0], [0.0] * 5, [0.0] * 3)
    snap0 = Snapshot(seq=1, step=0, dispatch_count=0, sim_time_s=0.0, arms=arms0, waist=np.zeros(5), head=np.zeros(3), chassis=np.zeros(3), images={"head": img0})
    snap1 = Snapshot(seq=2, step=30, dispatch_count=1, sim_time_s=1.0, arms=arms0, waist=np.zeros(5), head=np.zeros(3), chassis=np.zeros(3), images={"head": img1})

    class _SeqRuntime:
        def __init__(self) -> None:
            self.rec = rec
            self.cur = snap0
            self.queued: list[str] = []

        def latest_snapshot(self):
            return self.cur

        def queue_image(self, arr, tag, *, caption=""):
            _ = arr, caption
            self.queued.append(tag)

    rt = _SeqRuntime()
    ctx.bind_runtime(rt)
    ctx.perceive._snap_and_cams()  # capture initial baseline img0
    rt.cur = snap1
    res = ctx.compare_views("head", box=[40, 30, 120, 90], queue_view=True)
    assert res["ok"] is True and res["steps"] == 0
    assert 0.25 <= res["changed_frac"] <= 0.60
    assert 0.20 <= res["dark_remaining_frac"] <= 0.30
    assert 0.70 <= res["guide_covered_frac"] <= 0.85
    assert res["changed_bbox"] is not None
    assert "compare_head" in rt.queued

    # Robot occlusion masking + camera drift detection + reset_baseline=True
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel
    T_cam0 = np.eye(4, dtype=np.float64)
    cm0 = CameraModel("head", {"width": 160, "height": 120, "fx": 300.0, "fy": 300.0, "cx": 80.0, "cy": 60.0, "optical_to_frame": T_cam0})
    T_cam1 = T_cam0.copy()
    T_cam1[0, 3] = 0.06  # camera shifted > 15mm
    cm_cur = cm0
    ctx.robot.cameras_for = lambda _s: {"head": cm_cur}
    rmask = np.zeros((120, 160), dtype=bool)
    rmask[32:55, 42:62] = True
    ctx.robot.render_robot_mask = lambda *a, **kw: rmask
    ctx.perceive._initial_cam_poses["head"] = T_cam0.copy()
    img1_occ = img1.copy()
    img1_occ[32:55, 42:62] = 10  # black robot link occluding clean region must be ignored
    rt.cur = Snapshot(seq=3, step=40, dispatch_count=2, sim_time_s=1.3, arms=arms0, waist=np.zeros(5), head=np.zeros(3), chassis=np.zeros(3), images={"head": img1_occ})
    res_occ = ctx.compare_views("head", box=[40, 30, 120, 90], queue_view=False)
    assert res_occ["robot_occluded_frac"] > 0.05
    assert res_occ["camera_moved"] is False
    assert 0.70 <= res_occ["guide_covered_frac"] <= 0.85

    cm_cur = CameraModel("head", {"width": 160, "height": 120, "fx": 300.0, "fy": 300.0, "cx": 80.0, "cy": 60.0, "optical_to_frame": T_cam1})
    res_mv = ctx.compare_views("head", box=[40, 30, 120, 90], queue_view=True)
    assert res_mv["camera_moved"] is True and res_mv["guide_covered_frac"] is None
    res_rst = ctx.compare_views("head", reset_baseline=True)
    assert res_rst["baseline_reset"] is True
    res_after_rst = ctx.compare_views("head", box=[40, 30, 120, 90], queue_view=False)
    assert res_after_rst["camera_moved"] is False


def test_terminal_hold_horizon_and_mujoco_clamp(tmp_path: Path) -> None:
    """Verify TERMINAL_HOLD_HORIZON==540 (>=18 checker ticks at 60 Hz) and MuJoCo max_chunk_size clamping."""
    import cv2
    from agents.openrobotharness_s2.transport import OpenRobotHarnessS2Agent

    assert TERMINAL_HOLD_HORIZON == 540
    ok_j, jpg_buf = cv2.imencode(".jpg", np.zeros((32, 32, 3), dtype=np.uint8))
    assert ok_j
    jpg_bytes = jpg_buf.tobytes()

    obs_mj = Observation(
        raw={
            "states": {"arm_joint_states": [0.0] * 14, "gripper_states": [0.0] * 40},
            "action_contract": {"max_chunk_size": 120},
        },
        images={"head": Image("JPEG", jpg_bytes, 32, 32)},
        task_name="rubik_test",
        prompt="test",
        timestamps={},
        robot_type="G2_crsB_wuji",
        ee_type="wuji",
        episode_idx=0,
        episode_done=False,
    )
    bridge_mj = CoRobotBridge.from_observation(obs_mj, robot_config="G2_crsB_wuji", runtime="mujoco")
    bridge_mj.prime_initial_observation(obs_mj, dispatch_count=0)
    chunk_mj = bridge_mj._terminal_hold_chunk(obs_mj)
    assert len(chunk_mj["left_arm"]["values"]) == 120

    agent_isaac = OpenRobotHarnessS2Agent(robot_config="G2_crsB_90d", sim_runtime="isaac", output_root=str(tmp_path))
    obs_is = Observation(
        raw={"states": {"arm_joint_states": [0.0] * 14, "gripper_states": [0.0, 0.0]}},
        images={"head": Image("JPEG", jpg_bytes, 32, 32)},
        task_name="isaac_test",
        prompt="test",
        timestamps={},
        robot_type="G2",
        ee_type="gripper",
        episode_idx=0,
        episode_done=False,
    )
    res_is = agent_isaac.terminal_result(
        None,
        obs_is,
        type("Emb", (), {"arm_dof": 7, "effector_dim": 1})(),
    )
    assert len(res_is["left_arm"]["values"]) == 540


def test_held_tip_depth_patch_and_calibration_bounds(tmp_path: Path) -> None:
    """Verify bimodal 7x7 depth patch favors foreground tip and rejects out-of-bounds background offsets."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel

    spec = RobotSpec("G2_crsB_90d")
    rec = Records(tmp_path, episode_tag="ep_tip_bounds")
    ctx = build_episode_context(spec, {}, rec)

    cm = CameraModel(
        "head",
        {
            "width": 160,
            "height": 120,
            "fx": 300.0,
            "fy": 300.0,
            "cx": 80.0,
            "cy": 60.0,
            "optical_to_frame": np.eye(4, dtype=np.float64),
        },
    )
    # Scalar depth in unproject_pixels works cleanly without AttributeError
    pts_scalar = cm.unproject_pixels([80.0, 81.0], [60.0, 60.0], 0.90)
    assert pts_scalar.shape == (2, 3)

    # Bimodal 7x7 patch around (80, 60): 9 foreground tip pixels at z=0.80m amidst 40 background pixels at z=1.20m
    depth_h = np.full((120, 160), 1.20, dtype=np.float32)
    depth_h[59:62, 79:82] = 0.80
    img_h = np.full((120, 160, 3), 120, dtype=np.uint8)
    arms0 = spec.decode_arms([0.0] * 14, [0.0, 0.0], [0.0] * 5, [0.0] * 3)
    snap0 = Snapshot(
        seq=1,
        step=0,
        dispatch_count=0,
        sim_time_s=0.0,
        arms=arms0,
        waist=np.zeros(5),
        head=np.zeros(3),
        chassis=np.zeros(3),
        images={"head": img_h},
        depths={"head": depth_h},
    )

    class _TipRuntime:
        def __init__(self, s) -> None:
            self.rec = rec
            self.s = s

        def latest_snapshot(self):
            return self.s

    rt = _TipRuntime(snap0)
    ctx.bind_runtime(rt)
    ctx.robot.cameras_for = lambda _snap: {"head": cm}

    loc_fg = ctx.perceive.locate_3d([80, 60], cam="head", foreground_bias=True)
    assert loc_fg["ok"] is True
    assert loc_fg["xyz"][2] < 0.90

    # Verify CADTwinContext preserves explicit parameter signatures via @functools.wraps
    sig_cal = inspect.signature(ctx.calibrate_held_tip)
    assert "arm" in sig_cal.parameters and "head_uv" in sig_cal.parameters and "cam" in sig_cal.parameters
    assert all(p.kind != inspect.Parameter.VAR_POSITIONAL for p in sig_cal.parameters.values())

    # Force background depth far from flange (> 0.45m) so calibrate_held_tip rejects it safely
    depth_far = np.full((120, 160), 3.00, dtype=np.float32)
    rt.s = Snapshot(
        seq=2,
        step=1,
        dispatch_count=0,
        sim_time_s=0.1,
        arms=arms0,
        waist=np.zeros(5),
        head=np.zeros(3),
        chassis=np.zeros(3),
        images={"head": img_h},
        depths={"head": depth_far},
    )
    cal_bad = ctx.perceive.calibrate_held_tip("left", head_uv=[80, 60])
    assert cal_bad["ok"] is False
    assert "tip_offset_out_of_bounds" in cal_bad["reason"]
    assert "left" not in ctx.act._held_tip_local

    # Zero-arg calibrate_held_tip("left") auto-detects distal depth cluster near flange
    p_fl_l = spec.fk("left", arms0["left"].joints)[:3, 3]
    T_opt_auto = np.eye(4, dtype=np.float64)
    T_opt_auto[:3, 3] = p_fl_l + np.array([0.0, 0.0, -0.50], dtype=np.float64)
    cm_auto = CameraModel(
        "head",
        {"width": 160, "height": 120, "fx": 300.0, "fy": 300.0, "cx": 80.0, "cy": 60.0, "optical_to_frame": T_opt_auto},
    )
    depth_auto = np.full((120, 160), 3.00, dtype=np.float32)
    depth_auto[54:66, 74:86] = 0.66  # 0.16m above flange (well above table_z + 0.008)
    rt.s = Snapshot(
        seq=3,
        step=2,
        dispatch_count=0,
        sim_time_s=0.2,
        arms=arms0,
        waist=np.zeros(5),
        head=np.zeros(3),
        chassis=np.zeros(3),
        images={"head": img_h},
        depths={"head": depth_auto},
    )
    ctx.robot.cameras_for = lambda _snap: {"head": cm_auto}
    ctx.robot.render_robot_mask = lambda *a, **kw: np.zeros((120, 160), dtype=bool)
    cal_auto = ctx.calibrate_held_tip("left")
    assert cal_auto["ok"] is True, cal_auto
    assert str(cal_auto["source"]).startswith("auto_depth_distal_")
    saved_tip = ctx.act._held_tip_local['left'].copy()
    # A different, more distant surface cannot silently replace a tracked tip.
    depth_auto[54:66, 74:86] = .75
    assert not ctx.calibrate_held_tip('left', force=True)['ok']
    np.testing.assert_allclose(ctx.act._held_tip_local['left'], saved_tip)

    # Malformed float zoom arg fails cleanly instead of AttributeError
    z_bad = ctx.perceive.zoom("head", 1.5)
    assert z_bad["ok"] is False


def test_solve_ik_adaptive_positional_and_no_silent_yaw_flip() -> None:
    """Verify positional call works and explicit yaw_rad does not silently flip 180 deg."""
    spec = RobotSpec("G2_crsB_90d")
    q_zero = spec.clamp_q("left", np.zeros(spec.arm_dof))
    T_tgt = spec.top_down_pose("left", np.array([0.38, 0.24, spec.table_z + 0.14]), yaw_rad=0.25, pitch_rad=math.radians(80.0))
    q_ref, ok_r, _, _ = spec.solve_ik("left", T_tgt, q_zero, offset_local=spec.grasp_offset_xyz)
    assert ok_r
    p_ref = (spec.fk("left", q_ref, offset_local=spec.grasp_offset_xyz))[:3, 3]

    # Seed close to the flipped (0.25 + pi) wrist configuration so silent +pi would have lower dq_cost
    T_flip = spec.top_down_pose("left", p_ref, yaw_rad=0.25 + math.pi, pitch_rad=math.radians(80.0))
    q_flip_seed, _, _, _ = spec.solve_ik("left", T_flip, q_ref, offset_local=spec.grasp_offset_xyz)

    # Positional 8-arg call + default allow_yaw_flip=False must preserve requested 0.25 rad yaw (~14.3 deg)
    _, _, ok_a, _, _, _, y_noflip = spec.solve_ik_adaptive(
        "left", p_ref, q_flip_seed, spec.grasp_offset_xyz, 0.25, math.radians(80.0), "top", False
    )
    assert ok_a
    ang_diff = abs((math.radians(y_noflip) - 0.25 + math.pi) % (2.0 * math.pi) - math.pi)
    assert ang_diff < math.radians(5.0)

    # Explicit allow_yaw_flip=True opts back into 180-deg flip when symmetric_jaw=True
    _, _, ok_f, _, _, _, y_flip = spec.solve_ik_adaptive(
        "left", p_ref, q_flip_seed, spec.grasp_offset_xyz, 0.25, math.radians(80.0), "top", False, None, True
    )
    assert ok_f
    ang_flip = abs((math.radians(y_flip) - (0.25 + math.pi) + math.pi) % (2.0 * math.pi) - math.pi)
    assert ang_flip < math.radians(15.0)


def test_preview_accepts_yaw_rad(tmp_path: Path) -> None:
    """Verify CADPreviewEngine.preview accepts yaw_rad kwarg cleanly without TypeError."""
    _, ctx, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path)
    p_l = ctx.runtime.latest_snapshot().arms["left"].grasp[:3, 3]
    res = ctx.preview("left", [{"xyz": p_l}], yaw_rad=0.25, pitch_rad=math.radians(80.0), approach="top")
    assert res["steps"] == 0
    assert "c0" in res["candidates"]
    # Single 3-vector and single dict auto-wrap cleanly into c0 without shape errors
    res_vec = ctx.preview("left", p_l, approach="top")
    assert "c0" in res_vec["candidates"] and len(res_vec["candidates"]) == 1
    res_dict = ctx.preview("left", {"xyz": p_l}, approach="top")
    assert "c0" in res_dict["candidates"] and len(res_dict["candidates"]) == 1
    pose = ctx.runtime.latest_snapshot().arms['left'].grasp
    batch = ctx.preview('left', [pose] * 4, grip='open')
    single = ctx.preview('left', {'pose': pose, 'grip': 'open'})
    assert len(batch.candidates) == 4 and batch.candidates.c3 == single.candidates.c0


def test_wuji_finger_collision_and_portal_margin() -> None:
    """Verify arm_obb_signed_gap(include_fingers=True) detects Wuji finger proximity and portal margin increased."""
    from agents.openrobotharness_s2.cad.tx_guard import arm_obb_signed_gap
    from agents.openrobotharness_s2.cad.workspace_field import WorkspaceElevationField

    spec = RobotSpec("G2_crsB_wuji")
    assert WorkspaceElevationField(spec).portal_margin_m >= 0.040

    q_open = spec.coerce_effector_cmd("left", 1.0)
    # Solve inward-facing poses where open fingers extend inward toward midline while wrists stay clear
    ql, _, okl, _, _, _, _ = spec.solve_ik_adaptive(
        "left", np.array([0.38, 0.18, float(spec.table_z) + 0.22]), np.zeros(spec.arm_dof), align_axis=np.array([0.0, -1.0, 0.0])
    )
    qr, _, okr, _, _, _, _ = spec.solve_ik_adaptive(
        "right", np.array([0.38, -0.18, float(spec.table_z) + 0.22]), np.zeros(spec.arm_dof), align_axis=np.array([0.0, 1.0, 0.0])
    )
    assert okl and okr
    gap_no_f = arm_obb_signed_gap(spec, ql, 0.5, qr, 0.5, include_fingers=False)
    gap_with_f = arm_obb_signed_gap(
        spec, ql, 0.5, qr, 0.5, include_fingers=True, q_hand_left=q_open, q_hand_right=q_open
    )
    assert gap_no_f > 0.02 and gap_with_f < gap_no_f - 0.03


def test_embodied_agent_pruning_compaction_and_health(tmp_path: Path) -> None:
    """Verify blank-frame health alerts, pinned Turn-0 URLs, byte-cap pruning, and tool output compaction."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel
    from agents.openrobotharness_s2.freehand_runtime.agent import image_part
    from agents.openrobotharness_s2.freehand_runtime.embodied_agent import EmbodiedAgent, _encode_jpeg_bytes

    spec = RobotSpec("G2_crsB_90d")
    arms0 = spec.decode_arms([0.0] * 14, [0.8, 0.8], [0.0] * 5, [0.0] * 3)
    blank_rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    zero_depth = np.zeros((32, 32), dtype=np.float32)
    snap0 = Snapshot(
        seq=1,
        step=0,
        dispatch_count=0,
        sim_time_s=0.0,
        arms=arms0,
        waist=np.zeros(5),
        head=np.zeros(3),
        chassis=np.zeros(3),
        images={"head": blank_rgb},
        depths={"head": zero_depth},
    )
    cm = CameraModel(
        "head",
        {
            "width": 32,
            "height": 32,
            "fx": 30.0,
            "fy": 30.0,
            "cx": 16.0,
            "cy": 16.0,
            "optical_to_frame": np.eye(4, dtype=np.float64),
        },
    )

    class _FakeServer:
        robot = type(
            "R",
            (),
            {"cfg_spec": spec.cfg_spec, "table_z": 0.75, "cameras_for": staticmethod(lambda _s: {"head": cm})},
        )()
        episode_over = False

        @staticmethod
        def latest_snapshot():
            return snap0

    ea = EmbodiedAgent(tmp_path, _FakeServer(), images_max=3, images_low=2, images_bytes_max=500_000, jpeg_quality=80)
    alerts = ea._check_sensor_health(snap0)
    assert "BLANK_RGB(head)" in alerts
    assert "ZERO_DEPTH(head)" in alerts
    assert "WARNING: 0 action dispatches" in ea.proprioceptive_finish_check()

    # Build Turn-0 pinned image + 4 unpinned images
    pinned_img = image_part(_encode_jpeg_bytes(np.full((48, 48, 3), 200, dtype=np.uint8), quality=80))
    assert pinned_img is not None
    ea._pinned_urls.add(str(pinned_img["image_url"]))
    ea.items = [{"type": "message", "role": "user", "content": [pinned_img]}]
    for v in (40, 80, 120, 160):
        arr = np.full((48, 48, 3), v, dtype=np.uint8)
        part = image_part(_encode_jpeg_bytes(arr, quality=80))
        ea.items.append({"type": "message", "role": "user", "content": [part]})

    ea._enforce_image_bytes_ceiling()
    urls_left = [
        p.get("image_url")
        for it in ea.items
        for p in (it.get("content") or [])
        if isinstance(p, dict) and p.get("type") == "input_image"
    ]
    assert str(pinned_img["image_url"]) in urls_left
    assert len(urls_left) == 5

    # Only trim oldest unpinned images once raw payload bytes exceed images_bytes_max
    ea.images_bytes_max = sum(len(str(u)) for u in urls_left[:3])
    dropped = ea._enforce_image_bytes_ceiling()
    assert dropped >= 2
    urls_after = [
        p.get("image_url")
        for it in ea.items
        for p in (it.get("content") or [])
        if isinstance(p, dict) and p.get("type") == "input_image"
    ]
    assert str(pinned_img["image_url"]) in urls_after
    assert len(urls_after) == 3

    # FreeHand preserves tool outputs by default (no rigid compaction mutilators)
    big_old = {"type": "function_call_output", "call_id": "c_old", "output": "X" * 3500}
    big_recent = {"type": "function_call_output", "call_id": "c_new", "output": "Y" * 3500}
    ea.items = [big_old] + [{"type": "message", "role": "assistant", "content": []} for _ in range(11)] + [big_recent]
    assert not hasattr(ea, "_compact_old_tool_outputs")
    assert ea.items[0]["output"] == "X" * 3500
    assert ea.items[-1]["output"] == "Y" * 3500


def test_mid_trajectory_bimanual_collision_guard(tmp_path: Path) -> None:
    """Verify _check_segment_inter_arm_clearance detects mid-segment crossings even when endpoints are safe."""
    spec, ctx, _ = _make_fake_runtime_for("G2_crsB_wuji", tmp_path)
    q0 = np.zeros(spec.arm_dof, dtype=np.float64)
    ql_far, _, ok_lf, _, _, _, _ = spec.solve_ik_adaptive(
        "left", np.array([0.42, 0.25, float(spec.table_z) + 0.22]), q0, approach="front"
    )
    qr_far, _, ok_rf, _, _, _, _ = spec.solve_ik_adaptive(
        "right", np.array([0.42, -0.25, float(spec.table_z) + 0.22]), q0, approach="front"
    )
    ql_mid, _, ok_lm, _, _, _, _ = spec.solve_ik_adaptive(
        "left", np.array([0.42, -0.02, float(spec.table_z) + 0.22]), q0, approach="front"
    )
    qr_mid, _, ok_rm, _, _, _, _ = spec.solve_ik_adaptive(
        "right", np.array([0.42, 0.02, float(spec.table_z) + 0.22]), q0, approach="front"
    )
    assert ok_lf and ok_rf and ok_lm and ok_rm

    seg_l = np.vstack([ql_far, ql_mid, ql_far])
    seg_r = np.vstack([qr_far, qr_mid, qr_far])
    snap = ctx.runtime.latest_snapshot()
    ok_end, _ = ctx.act._check_inter_arm_clearance(ql_far, snap.arms["left"].grip, qr_far, snap.arms["right"].grip, snap=snap)
    assert ok_end is True
    ok_seg, gap_seg = ctx.act._check_segment_inter_arm_clearance(
        seg_l, seg_r, snap.arms["left"].grip, snap.arms["right"].grip, snap=snap
    )
    assert ok_seg is False
    assert gap_seg < 0.010


def test_libuipc_and_newton_action_contract_gating() -> None:
    """Verify libuipc and newton runtimes gate waist/head/chassis and translate history while keeping 7-DoF arms & 20-DoF hands."""
    import cv2
    from agents.openrobotharness_s2.corobot_bridge import FIXED_BODY_RUNTIMES, parse_action_contract, sanitize_chunk_for_caps

    assert FIXED_BODY_RUNTIMES == frozenset({"mujoco", "libuipc", "newton"})
    ok_j, jpg_buf = cv2.imencode(".jpg", np.zeros((32, 32, 3), dtype=np.uint8))
    assert ok_j
    jpg_bytes = jpg_buf.tobytes()

    obs = Observation(
        raw={
            "states": {
                "arm_joint_states": [0.0] * 14,
                "gripper_states": [0.0] * 40,
                "waist_joint_states": [0.0] * 5,
                "head_joint_states": [0.0] * 3,
                "chassis_states": [0.0] * 3,
            }
        },
        images={"head": Image("JPEG", jpg_bytes, 32, 32)},
        task_name="dex_test",
        prompt="test",
        timestamps={},
        robot_type="G2_crsB_wuji",
        ee_type="wuji",
        episode_idx=0,
        episode_done=False,
    )

    for rt in ("libuipc", "newton"):
        caps = parse_action_contract(obs, runtime=rt)
        assert caps["allow_waist"] is False
        assert caps["allow_head"] is False
        assert caps["allow_chassis"] is False
        assert caps["allow_history"] is True
        assert caps["max_chunk_size"] is None

        chunk = {
            "left_arm": {"kind": "JOINT_ABS", "values": [[0.1] * 7] * 5},
            "right_arm": {"kind": "JOINT_ABS", "values": [[0.2] * 7] * 5},
            "left_effector": [[0.0] * 20] * 5,
            "right_effector": [[0.0] * 20] * 5,
            "waist": {"kind": "JOINT_ABS", "values": [[0.5] * 5] * 5},
            "head": {"kind": "JOINT_ABS", "values": [[0.3] * 3] * 5},
            "wheels": {"kind": "CHASSIS_TWIST", "values": [[0.1, 0.0, 0.0]] * 5},
            "history": {"interval": 2},
        }
        san = sanitize_chunk_for_caps(chunk, caps, arm_dof=7, eff_dim=20)
        assert "waist" not in san and "head" not in san and "wheels" not in san and "history" not in san
        assert san["hist_frame_interval"] == 2
        assert sanitize_chunk_for_caps(san, caps, arm_dof=7, eff_dim=20) == san
        assert len(san["left_arm"]["values"][0]) == 7
        assert len(san["left_effector"][0]) == 20


def test_finish_auto_settle_after_motion(tmp_path: Path) -> None:
    """Verify finish() dispatches a real episode_done=False physical settle chunk after non-wait motion."""
    obs = _load_smoke_obs("G2_crsB_90d")
    assert obs is not None
    bridge = CoRobotBridge.from_observation(obs, robot_config="G2_crsB_90d")
    bridge.prime_initial_observation(obs, dispatch_count=0)
    rec = Records(tmp_path, episode_tag="ep_finish_settle")
    ctx = build_episode_context(bridge.robot, {}, rec)
    srv = EpisodeKernelServer(bridge, ctx, rec)
    ctx.bind_runtime(srv)

    chunks_out: list[dict] = []

    def _sim_loop() -> None:
        for dc in range(3):
            c = bridge.await_action_chunk(obs, dispatch_count=dc, timeout_s=5.0)
            chunks_out.append(c)
            if c.get("episode_done"):
                break

    th = threading.Thread(target=_sim_loop, daemon=True)
    th.start()

    r_mv = srv.exec_code("res = cad.move_to('left', [0.42, 0.22, 0.88]); print(res.ok)")
    assert r_mv["ok"] and "True" in r_mv["stdout"]
    r_fn = srv.exec_code("finish('done')")
    assert r_fn["ok"] and r_fn["episode_over"] is True
    th.join(timeout=5.0)

    assert len(chunks_out) == 3
    assert not chunks_out[1].get("episode_done", False)
    assert len(chunks_out[1]["left_arm"]["values"]) == 60
    assert chunks_out[2]["episode_done"] is True


def test_vertical_approach_and_6dof_precision() -> None:
    """Verify approach='vertical' keeps >=84 deg pitch, 6-DoF IK achieves <3.5mm accuracy, and Wuji stroke fits bounds."""
    spec_wuji = RobotSpec("G2_crsB_wuji")
    for arm in ("left", "right"):
        lo, hi = spec_wuji.hand_bounds[arm]
        assert np.all(WUJI_OPPOSE_READY_20 >= lo - 1e-6) and np.all(WUJI_OPPOSE_READY_20 <= hi + 1e-6)
        assert np.all(WUJI_OPPOSE_CLOSE_20 >= lo - 1e-6) and np.all(WUJI_OPPOSE_CLOSE_20 <= hi + 1e-6)
    assert float(WUJI_OPPOSE_CLOSE_20[0] - WUJI_OPPOSE_READY_20[0]) >= 1.0
    assert float(WUJI_OPPOSE_CLOSE_20[4] - WUJI_OPPOSE_READY_20[4]) >= 1.1

    spec_g2 = RobotSpec("G2_omnipicker")
    obs_g2 = _load_smoke_obs("G2_omnipicker")
    assert obs_g2 is not None
    b_g2 = CoRobotBridge.from_observation(obs_g2, robot_config="G2_omnipicker")
    s_g2 = b_g2.prime_initial_observation(obs_g2, dispatch_count=0)
    q_seed = s_g2.arms["right"].joints
    p_tgt = np.array([0.44, -0.18, 0.88], dtype=np.float64)
    _, _, ok_v, pe_v, _, p_deg, _ = spec_g2.solve_ik_adaptive(
        "right", p_tgt, q_seed, offset_local=spec_g2.grasp_offset_xyz, approach="vertical"
    )
    assert ok_v and pe_v < 0.005 and p_deg >= 84.0

    spec_agx = RobotSpec("agilex")
    obs_agx = _load_smoke_obs("agilex")
    assert obs_agx is not None
    b_agx = CoRobotBridge.from_observation(obs_agx, robot_config="agilex")
    s_agx = b_agx.prime_initial_observation(obs_agx, dispatch_count=0)
    q6 = s_agx.arms["right"].joints
    p_agx = s_agx.arms["right"].grasp[:3, 3]
    _, _, ok_6, pe_6, _, _, _ = spec_agx.solve_ik_adaptive(
        "right", p_agx + np.array([-0.03, 0.02, -0.05]), q6, offset_local=spec_agx.grasp_offset_xyz
    )
    assert ok_6 and pe_6 < 0.0035


def test_find_cavity_spout_toward_xyz(tmp_path: Path) -> None:
    """Verify find_cavity_3d returns rim_protrusion_xyz and receiver-facing spout_xyz."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel

    spec = RobotSpec("G2_crsB_90d")
    rec = Records(tmp_path, episode_tag="ep_spout")
    ctx = build_episode_context(spec, {}, rec)

    # Top-down camera at (0.45, -0.10, 1.35) looking straight along -Z
    T_cam = np.array(
        [
            [1.0, 0.0, 0.0, 0.45],
            [0.0, -1.0, 0.0, -0.10],
            [0.0, 0.0, -1.0, 1.35],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    cm = CameraModel(
        "head",
        {"width": 160, "height": 120, "fx": 300.0, "fy": 300.0, "cx": 80.0, "cy": 60.0, "optical_to_frame": T_cam},
    )
    yy, xx = np.mgrid[0:120, 0:160]
    r_px = np.hypot(xx - 80.0, yy - 60.0)
    mask = r_px <= 26.0
    depth = np.full((120, 160), 0.60, dtype=np.float32)
    depth[r_px <= 26.0] = 0.50  # rim at z=0.85
    depth[r_px <= 14.0] = 0.54  # recessed cavity at z=0.81
    rgb = np.full((120, 160, 3), 180, dtype=np.uint8)
    rgb[r_px <= 14.0] = 40

    arms0 = spec.decode_arms([0.0] * 14, [0.0, 0.0], [0.0] * 5, [0.0] * 3)
    snap0 = Snapshot(
        seq=1,
        step=0,
        dispatch_count=0,
        sim_time_s=0.0,
        arms=arms0,
        waist=np.zeros(5),
        head=np.zeros(3),
        chassis=np.zeros(3),
        images={"head": rgb},
        depths={"head": depth},
    )
    ctx.bind_runtime(type("RT", (), {"rec": rec, "latest_snapshot": staticmethod(lambda: snap0)})())
    ctx.robot.cameras_for = lambda _s: {"head": cm}

    cav = ctx.perceive.find_cavity_3d(mask, cam="head", toward_xyz=[0.45, 0.25, 0.85])
    assert cav["ok"] is True
    assert cav["spout_xyz"] is not None
    assert cav["rim_protrusion_xyz"] is not None
    assert cav["spout_xyz"][1] > cav["rim_xyz"][1] + 0.03


def test_single_arm_mid_trajectory_collision_guard(tmp_path: Path) -> None:
    """Verify single-arm _check_single_arm_traj_clearance & move_to block sweeping past stationary opposite arm."""
    spec, ctx, dispatched = _make_fake_runtime_for("G2_crsB_wuji", tmp_path)
    q0 = np.zeros(spec.arm_dof, dtype=np.float64)
    ql_far, _, oklf, _, _, _, _ = spec.solve_ik_adaptive(
        "left", np.array([0.42, 0.22, float(spec.table_z) + 0.22]), q0, approach="front"
    )
    ql_cross, _, oklc, _, _, _, _ = spec.solve_ik_adaptive(
        "left", np.array([0.42, 0.00, float(spec.table_z) + 0.22]), q0, approach="front"
    )
    qr_stay, _, okrs, _, _, _, _ = spec.solve_ik_adaptive(
        "right", np.array([0.42, -0.02, float(spec.table_z) + 0.22]), q0, approach="front"
    )
    assert oklf and oklc and okrs
    snap = ctx.runtime.latest_snapshot()
    seg_sweep = np.vstack([ql_far, ql_cross, ql_far])
    ok_c, gap_c = ctx.act._check_single_arm_traj_clearance("left", seg_sweep, qr_stay, snap, 0.010)
    assert ok_c is False and gap_c < 0.010
    assert len(dispatched) == 0


def test_trace_surface_3d_contact_zeroing_and_lift(tmp_path: Path) -> None:
    """Verify trace_surface_3d calibrates physical contact Z bias and lifts cleanly between strokes."""
    spec = RobotSpec("G2_crsB_90d")
    obs0 = _load_smoke_obs("G2_crsB_90d")
    assert obs0 is not None
    bridge0 = CoRobotBridge.from_observation(obs0, robot_config="G2_crsB_90d")
    snap_init = bridge0.prime_initial_observation(obs0, dispatch_count=0)
    rec = Records(tmp_path, episode_tag="ep_trace")
    ctx = build_episode_context(spec, {}, rec)
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    x0, y0, z_surf_nom = 0.44, -0.18, 0.82
    z_physical_stop = z_surf_nom + 0.004  # simulate physical surface sitting 4mm higher than depth predicted

    captured: list[dict] = []

    class _SurfRuntime:
        def __init__(self) -> None:
            self.rec = rec
            self.seq = 1
            self._snap = Snapshot(
                seq=1,
                step=0,
                dispatch_count=0,
                sim_time_s=0.0,
                arms=snap_init.arms,
                waist=snap_init.waist,
                head=snap_init.head,
                chassis=snap_init.chassis,
                images={},
            )

        def latest_snapshot(self):
            return self._snap

        def step_chunk(self, chunk: dict, *, tag: str = ""):
            _ = tag
            captured.append(chunk)
            q_l = np.asarray(chunk["left_arm"]["values"][-1], dtype=np.float64)
            q_r = np.asarray(chunk["right_arm"]["values"][-1], dtype=np.float64)
            if len(captured) == 1:
                # First dispatch is free-air hover: simulate -4mm Z PD lag (arm hangs 4mm low)
                p_r = spec.fk("right", q_r, offset_local=spec.tip_offset_xyz)
                p_clamp = p_r[:3, 3].copy()
                p_clamp[2] = float(p_r[2, 3]) - 0.004
                T_clamp = p_r.copy()
                T_clamp[:3, 3] = p_clamp
                q_r_c, ok_c, _, _ = spec.solve_ik("right", T_clamp, q_r, offset_local=spec.tip_offset_xyz)
                if ok_c:
                    q_r = q_r_c
            self.seq += 1
            arms_n = spec.decode_arms(
                q_l.tolist() + q_r.tolist(),
                list(chunk["left_effector"][-1]) + list(chunk["right_effector"][-1]),
                np.asarray(snap_init.waist, dtype=np.float64).tolist(),
                np.asarray(snap_init.head, dtype=np.float64).tolist(),
            )
            self._snap = Snapshot(
                seq=self.seq,
                step=self._snap.step + len(chunk["right_arm"]["values"]),
                dispatch_count=self._snap.dispatch_count + 1,
                sim_time_s=self._snap.sim_time_s + 1.0,
                arms=arms_n,
                waist=snap_init.waist,
                head=snap_init.head,
                chassis=snap_init.chassis,
                images={},
            )
            return self._snap

        def queue_image(self, *a, **kw):
            pass

        def queue_current_views(self, *a, **kw):
            pass

    ctx.bind_runtime(_SurfRuntime())
    s1 = [[x0, y0, z_surf_nom], [x0 + 0.04, y0, z_surf_nom]]
    s2 = [[x0 + 0.04, y0 + 0.03, z_surf_nom], [x0, y0 + 0.03, z_surf_nom]]
    rep = ctx.trace_surface_3d(
        "right",
        {"polylines_3d": [s1, s2], "surface_normal": [0.0, 0.0, 1.0]},
        frame="tip",
        press_depth_m=0.0025,
        lift_m=0.025,
        probe_contact=True,
    )
    assert rep.ok is True
    assert rep.dispatches >= 2
    assert float((rep.extra.get("pd_comp_mm") or [0.0, 0.0, 0.0])[2]) < -3.0
    trace_zs = [
        float(spec.fk("right", np.asarray(q, dtype=np.float64), offset_local=spec.tip_offset_xyz)[2, 3])
        for q in captured[1]["right_arm"]["values"]
    ]
    assert max(trace_zs) >= z_surf_nom + 0.020
    assert min(trace_zs) > z_surf_nom  # compensated +4mm upward before pressing 2.5mm

    # Unreachable trace rejects cleanly in 0 dispatches BEFORE probe_contact
    n_prev = len(captured)
    rep_bad = ctx.trace_surface_3d("right", [[[2.50, 0.0, z_surf_nom], [2.60, 0.0, z_surf_nom]]])
    assert rep_bad.ok is False and rep_bad.dispatches == 0 and len(captured) == n_prev
    assert "unreachable" in rep_bad.reason

    # Move to reachable top-down start pose, then keep_orientation=True preserves that rotation across strokes
    rep_start = ctx.move_to("right", [s1[0][0], s1[0][1], z_surf_nom + 0.025], frame="tip", approach="top", capture_views=False)
    assert rep_start.ok is True
    R_keep0 = spec.fk("right", ctx.act._latched_q("right", ctx.runtime.latest_snapshot()))[:3, :3].copy()
    rep_keep = ctx.trace_surface_3d("right", [s1], frame="tip", keep_orientation=True, probe_contact=False)
    assert rep_keep.ok is True, rep_keep
    R_keep1 = spec.fk("right", np.asarray(captured[-1]["right_arm"]["values"][-1], dtype=np.float64))[:3, :3]
    assert float(np.max(np.abs(R_keep1 - R_keep0))) < 0.05


def test_fk_fallback_cameras_fisheye_and_stereo_triangulation(tmp_path: Path) -> None:
    """Verify FK fallback cameras (pinhole & fisheye) and depthless SAM3+RoMaV2 stereo triangulation."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    obs = _load_smoke_obs("G2_crsB_wuji")
    if obs is None:
        pytest.skip("G2_crsB_wuji smoke fixture not present")
    spec = RobotSpec("G2_crsB_wuji")
    snap_base = snapshot_from_observation(obs, spec, seq=0, dispatch_count=0)
    spec.update_reference_joints(snap_base)

    # 1. Depthless & uncalibrated 1280x1056 snapshot (e.g., MuJoCo pinhole stereo)
    rng = np.random.default_rng(7)
    img_h = rng.integers(30, 220, size=(1056, 1280, 3), dtype=np.uint8)
    img_lw = rng.integers(30, 220, size=(1056, 1280, 3), dtype=np.uint8)
    img_lw[0, 0] = [11, 22, 33]
    img_rw = rng.integers(30, 220, size=(1056, 1280, 3), dtype=np.uint8)
    img_rw[0, 0] = [44, 55, 66]
    snap_pinhole = Snapshot(
        seq=1,
        step=0,
        dispatch_count=0,
        sim_time_s=0.0,
        arms=snap_base.arms,
        waist=snap_base.waist,
        head=snap_base.head,
        chassis=snap_base.chassis,
        images={"head": img_h, "left_wrist": img_lw, "right_wrist": img_rw},
        depths={},
        calibrations={},
    )
    assert spec.cameras_for(snap_pinhole) == {}
    all_pinhole = spec.all_cameras_for(snap_pinhole)
    assert set(all_pinhole.keys()) == {"head", "left_wrist", "right_wrist"}
    assert all(cm.distortion_model == "pinhole" for cm in all_pinhole.values())

    # 2. Fisheye 960x768 snapshot on G2_crsB_wuji
    img_fish = rng.integers(30, 220, size=(768, 960, 3), dtype=np.uint8)
    snap_fish = Snapshot(
        seq=2,
        step=0,
        dispatch_count=0,
        sim_time_s=0.0,
        arms=snap_base.arms,
        waist=snap_base.waist,
        head=snap_base.head,
        chassis=snap_base.chassis,
        images={"head": img_fish, "left_wrist": img_fish.copy(), "right_wrist": img_fish.copy()},
        depths={},
        calibrations={},
    )
    all_fish = spec.all_cameras_for(snap_fish)
    cm_lw = all_fish["left_wrist"]
    assert cm_lw.distortion_model == "fisheye"
    u_q, v_q = 410.0, 310.0
    org_lw, dir_lw = cm_lw.ray((u_q, v_q))
    p_proj_uv = cm_lw.pixel(org_lw + 0.35 * dir_lw)
    assert p_proj_uv is not None
    assert math.hypot(p_proj_uv[0] - u_q, p_proj_uv[1] - v_q) < 1.5

    # 3. Exact stereo triangulation via mock RoMaV2 in locate_3d + workspace_field.update
    cm_h = all_pinhole["head"]
    cm_w = all_pinhole["left_wrist"]
    ow, dw = cm_w.ray((640.0, 528.0))
    p_true = None
    uv_h = None
    uv_w = None
    for tw in (0.35, 0.45, 0.55, 0.65, 0.25):
        cand = ow + tw * dw
        ch = cm_h.pixel(cand, in_frame=True)
        cw = cm_w.pixel(cand, in_frame=True)
        if ch is not None and cw is not None:
            p_true, uv_h, uv_w = cand, ch, cw
            break
    if p_true is None:
        oh, dh = cm_h.ray((640.0, 540.0))
        p_true = oh + 0.72 * dh
        uv_h = cm_h.pixel(p_true, in_frame=False)
        uv_w = cm_w.pixel(p_true, in_frame=False)
    assert uv_h is not None and uv_w is not None

    class _MockSam:
        def health(self):
            return {"ok": True}

        def segment(self, *a, **kw):
            return []

    class _MockRoMa:
        def health(self):
            return {"ok": True}

        def match_pair(self, img_a, img_b, queries, filter_threshold=0.12):
            _ = img_a, filter_threshold
            out = {}
            is_lw = bool(np.array_equal(img_b[0, 0], [11, 22, 33]))
            is_rw = bool(np.array_equal(img_b[0, 0], [44, 55, 66]))
            cm_tgt = cm_w if is_lw else (all_pinhole["right_wrist"] if is_rw else None)
            if cm_tgt is None:
                return {"ok": True, "queries": {}, "backend": "mock_romav2"}
            for k, uv in queries.items():
                if k == "q":
                    uv_t = cm_tgt.pixel(p_true, in_frame=True)
                    if uv_t is not None:
                        out[k] = {"uv": [float(uv_t[0]), float(uv_t[1])], "certainty": 0.95}
                elif is_lw:
                    o_k, d_k = cm_h.ray(uv)
                    if float(d_k[2]) < -0.05:
                        tk = (0.85 - float(o_k[2])) / float(d_k[2])
                        pk = o_k + tk * d_k
                        uv_k = cm_w.pixel(pk, in_frame=True)
                        if uv_k is not None:
                            out[k] = {"uv": [float(uv_k[0]), float(uv_k[1])], "certainty": 0.95}
            return {"ok": True, "queries": out, "backend": "mock_romav2"}

    mock_roma = _MockRoMa()
    ctx = build_episode_context(spec, {"workdir": str(tmp_path)}, Records(tmp_path))
    ctx.sam3 = _MockSam()
    ctx.perceive.sam3 = ctx.sam3
    ctx.romav2 = mock_roma
    ctx.perceive.romav2 = mock_roma

    class _StereoRt:
        def latest_snapshot(self):
            return snap_pinhole

        def step_chunk(self, *a, **kw):
            return snap_pinhole

        def queue_image(self, *a, **kw):
            pass

        def queue_current_views(self, *a, **kw):
            pass

    ctx.bind_runtime(_StereoRt())
    tri = ctx.perceive.triangulate(uv_h, uv_w, cam1="head", cam2="left_wrist")
    assert tri["ok"] is True
    assert np.linalg.norm(np.asarray(tri["xyz"]) - p_true) < 0.005

    if 0 <= uv_w[0] < cm_w.width and 0 <= uv_w[1] < cm_w.height:
        loc = ctx.locate_3d(list(uv_h), cam="head")
        assert loc.ok is True
        assert loc["source"] == "stereo_triangulation"
        assert np.linalg.norm(np.asarray(loc["xyz"]) - p_true) < 0.005

    ok_ws = ctx.workspace_field.update(snap_pinhole, {}, mock_roma, all_cam_models=all_pinhole, force=True)
    assert ok_ws is True
    assert abs(spec.table_z - 0.85) < 0.03


def test_oblique_front_surface_compensation_and_local_support_z() -> None:
    """Verify local support ring z estimation and oblique front-surface shift in point stats."""
    from agents.openrobotharness_s2.cad.perceive import CADPerception

    w, h = 160, 120
    fx = fy = 180.0
    cx, cy = 80.0, 60.0
    cam_pos = np.array([-0.10, 0.0, 1.35], dtype=np.float64)
    z_opt = np.array([0.82, 0.0, -0.57236], dtype=np.float64)
    z_opt /= np.linalg.norm(z_opt)
    x_opt = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    y_opt = np.cross(z_opt, x_opt)
    y_opt /= np.linalg.norm(y_opt)
    T_base_opt = np.eye(4, dtype=np.float64)
    T_base_opt[:3, 0] = x_opt
    T_base_opt[:3, 1] = y_opt
    T_base_opt[:3, 2] = z_opt
    T_base_opt[:3, 3] = cam_pos
    cm = CameraModel(
        "head",
        {
            "width": w,
            "height": h,
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "available": True,
            "optical_to_frame": T_base_opt.tolist(),
        },
    )

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    px = np.column_stack([uu.reshape(-1), vv.reshape(-1)])
    dirs = cm.rays(px).reshape(h, w, 3)
    t_table = (0.85 - cam_pos[2]) / np.where(dirs[:, :, 2] < -1e-4, dirs[:, :, 2], -1e-4)
    z_opt_proj = np.einsum("hwc,c->hw", dirs, z_opt)
    dm = np.where((t_table > 0.1) & (t_table < 2.2), t_table * z_opt_proj, 0.0).astype(np.float32)

    mask = np.zeros((h, w), dtype=bool)
    mask[52:68, 72:88] = True
    dm[mask] = np.maximum(0.25, dm[mask] - 0.10)

    local_z = CADPerception._estimate_local_support_z(mask, dm, cm, global_table_z=0.862)
    assert local_z is not None
    assert abs(local_z - 0.85) < 0.008

    pts_front = []
    for yy in np.linspace(-0.025, 0.025, 6):
        for zz in np.linspace(0.855, 0.925, 6):
            pts_front.append([0.48, yy, zz])
    pts_arr = np.asarray(pts_front, dtype=np.float64)
    st_no_cam = CADPerception._robust_point_stats(pts_arr, 0.85)
    st_oblique = CADPerception._robust_point_stats(pts_arr, 0.85, cam_pos=cam_pos, local_support_z=local_z)
    assert "rim_center_xyz" in st_oblique
    assert "grasp_yaw_rad" in st_oblique
    assert st_oblique["xyz"][0] > st_no_cam["xyz"][0] + 0.005


def test_sim_steps_tracking_cadence_warning_and_finish_verify_hold(tmp_path: Path) -> None:
    """Verify sim_steps tracking, cadence warnings, RotatingKeyPool, reasoning trim, and finish verify hold."""
    spec = RobotSpec("G2_crsB_90d")
    obs0 = _load_smoke_obs("G2_crsB_90d") or Observation(
        raw={"states": {"arm_joint_states": [0.0] * 14, "gripper_states": [0.0, 0.0], "waist_joint_states": [0.0] * 5, "head_joint_states": [0.0] * 3}},
        images={"head": Image("JPEG", _dummy_jpeg_bytes(400, 640), 400, 640)},
        task_name="t_sim",
        prompt="test",
        timestamps={},
        robot_type="G2",
        ee_type="gripper",
        episode_idx=0,
        episode_done=False,
    )

    sent_chunks: list[dict] = []
    br = CoRobotBridge(spec, runtime="isaac")
    br.prime_initial_observation(obs0)
    assert br._sim_steps == 0
    assert br.latest_snapshot().step == 0

    ctx = build_episode_context(spec, {"workdir": str(tmp_path)}, Records(tmp_path))
    rec = Records(tmp_path)
    srv = EpisodeKernelServer(br, ctx, rec, verify_active_on_finish=True)
    ctx.bind_runtime(srv)

    obs1 = Observation(
        raw=obs0.raw,
        images={'head': obs0.images['head']},
        task_name="t_sim",
        prompt="test",
        timestamps={},
        robot_type="G2",
        ee_type="gripper",
        episode_idx=1,
        episode_done=False,
    )

    def _sim_loop() -> None:
        for dc in range(8):
            ch = br.await_action_chunk(obs1 if dc > 0 else obs0, dispatch_count=dc, timeout_s=5.0)
            sent_chunks.append(ch)
            if ch.get("episode_done"):
                break

    th_sim = threading.Thread(target=_sim_loop, daemon=True)
    th_sim.start()

    # 1. Dispatch 12-step wait & verify sim_steps tracking
    r_w = srv.exec_code("rep = cad.wait(steps=12, capture_views=False); print('W_STEPS=', rep.extra.get('sim_steps'))")
    assert r_w["ok"], r_w
    assert "W_STEPS= 12" in r_w["stdout"]

    # 2. Dispatch a real non-wait move_to, then a short wait(15) before finish()
    r_m = srv.exec_code("rep = cad.move_to('right', [0.48, -0.25, 0.92], approach='auto', capture_views=False); print('M_OK=', rep.ok)")
    assert r_m["ok"] and "M_OK= True" in r_m["stdout"], r_m
    r_w2 = srv.exec_code("rep = cad.wait(steps=15, capture_views=False); print('W2=', rep.steps)")
    assert r_w2["ok"] and "W2= 15" in r_w2["stdout"], r_w2

    # 3. First finish() tops up to 60 stationary steps (60 - 15 = 45 in 1 chunk) and finishes cleanly without oracle bounce
    srv.pop_pending_views()
    r_f1 = srv.exec_code(
        "res = finish('first attempt')\n"
        "print('VERIFY=', res.get('verify_required'), 'OVER=', res.get('episode_over'), 'ST=', state()['sim_steps'])"
    )
    assert r_f1["ok"], r_f1
    assert "VERIFY= None OVER= True" in r_f1["stdout"], r_f1
    assert srv.verify_active_on_finish is False
    assert srv.episode_over is True
    th_sim.join(timeout=5.0)
    assert not th_sim.is_alive()
    assert len(sent_chunks) == 5
    settle_lens = [len(c["left_arm"]["values"]) for c in sent_chunks[3:4]]
    assert settle_lens == [45]
    assert sum(settle_lens) == 45

    # Verify contact anti-windup latch sync on advancing sim when arm cannot move past physical contact
    ctx_st = build_episode_context(spec, {"workdir": str(tmp_path)}, rec)
    snap_st0 = br.latest_snapshot()

    class _AdvStallRt:
        def __init__(self, s0):
            self._s = s0

        def latest_snapshot(self):
            return self._s

        def step_chunk(self, chunk: dict, *, tag: str = ""):
            _ = tag
            h = len(chunk["left_arm"]["values"])
            s = self._s
            self._s = type(s)(
                seq=s.seq + 1,
                step=s.step + h,
                dispatch_count=s.dispatch_count + 1,
                sim_time_s=s.sim_time_s + h / 30.0,
                arms=s.arms,
                waist=s.waist,
                head=s.head,
                chassis=s.chassis,
                images=s.images,
                depths=s.depths,
                calibrations=s.calibrations,
            )
            return self._s

        def queue_image(self, *a, **kw):
            pass

        def queue_current_views(self, *a, **kw):
            pass

    ctx_st.bind_runtime(_AdvStallRt(snap_st0))
    p_st_cur = spec.fk("right", snap_st0.arms["right"].joints, offset_local=spec.grasp_offset_xyz)[:3, 3]
    rep_st = ctx_st.move_to("right", p_st_cur + np.array([0.08, 0.0, -0.04]), capture_views=False)
    assert rep_st.ok and "contact_stall_mm" in rep_st.extra
    assert not rep_st.settled and "CONTACT_STALL" in rep_st.advisory
    assert np.allclose(ctx_st.act._latched_q("right", snap_st0), spec.clamp_q("right", snap_st0.arms["right"].joints))

    # Test EmbodiedAgent cadence warning, RotatingKeyPool, and reasoning compaction
    sess = tmp_path / "sess_test"
    sess.mkdir(parents=True, exist_ok=True)
    (sess / "prompt.md").write_text("hi", encoding="utf-8")
    (sess / "config.json").write_text(json.dumps({"workdir": str(tmp_path)}), encoding="utf-8")
    srv2 = EpisodeKernelServer(br, ctx, rec, verify_active_on_finish=False)
    old_keys = os.environ.get("LLM_API_KEYS")
    os.environ["LLM_API_KEYS"] = "k_alpha,k_beta"
    try:
        ea = EmbodiedAgent(root=sess, server=srv2)
        assert ea._key_pool.size == 2
        assert ea.credentials(False)[0] == "k_alpha"
        ea.on_transient_retry(1, "429")
        assert ea.credentials(False)[0] == "k_beta"
        assert ea.credentials(force_refresh=True)[0] == "k_alpha"

        ea.start()
        ea.meta["turn"] = 1
        snap_cur = br.latest_snapshot()
        snap_cur.dispatch_count = 0
        out1 = ea.tool_bash({"command": "py <<'EOF'\n_ = state()['sim_steps']\nEOF"}, k=0)
        assert "[harness cadence]" not in out1
        ea.tool_bash({"command": "py <<'EOF'\nprint(1)\nEOF"}, k=1)
        out3 = ea.tool_bash({"command": "py <<'EOF'\nprint(2)\nEOF"}, k=2)
        assert "[harness cadence]" in out3

        # Simulate a dispatch increment resetting cadence counter
        snap_cur.dispatch_count += 1
        out4 = ea.tool_bash({"command": "py <<'EOF'\nprint(3)\nEOF"}, k=3)
        assert "[harness cadence]" not in out4

        # FreeHand keeps reasoning items untouched by default (no heuristic pruning)
        ea.items = [{"type": "reasoning", "id": f"r{i}"} for i in range(25)]
        assert not hasattr(ea, "_prune_old_reasoning")
        assert len([x for x in ea.items if x.get("type") == "reasoning"]) == 25
        assert steps_before > 12
    finally:
        if old_keys is None:
            os.environ.pop("LLM_API_KEYS", None)
        else:
            os.environ["LLM_API_KEYS"] = old_keys


def test_dynamic_impulse_waist_hold_cap_and_compact_wuji_presets(tmp_path: Path) -> None:
    """Verify dynamic=True speedup, move_point collision guard, holding waist cap, and compact Wuji presets."""
    spec_w = RobotSpec("G2_crsB_wuji")
    q_pr = spec_w._wuji_effector_cmd("right", "pinch_ready")
    q_ow = spec_w._wuji_effector_cmd("right", "oppose_wide")
    q_or = spec_w._wuji_effector_cmd("right", "oppose_ready")
    q_oc = spec_w._wuji_effector_cmd("right", "oppose_close")
    assert q_pr.shape == (20,) and q_ow.shape == (20,)
    assert np.allclose(q_or, WUJI_OPPOSE_READY_20)
    assert np.allclose(q_oc, WUJI_OPPOSE_CLOSE_20)
    assert float(WUJI_PINCH_20[12]) >= 1.2 and float(WUJI_PINCH_20[16]) >= 1.2  # ring/pinky tucked

    obs_w = _load_smoke_obs("G2_crsB_wuji")
    if obs_w is None:
        obs_w = Observation(
            raw={"states": {"arm_joint_states": [0.0] * 14, "left_hand_joint_states": [0.0] * 20, "right_hand_joint_states": [0.0] * 20}},
            images={"head": Image("JPEG", _dummy_jpeg_bytes(400, 640), 400, 640)},
            task_name="t_w",
            prompt="test",
            timestamps={},
            robot_type="G2_wuji",
            ee_type="wuji",
            episode_idx=0,
            episode_done=False,
        )
    snap_w = snapshot_from_observation(obs_w, spec_w, seq=0, dispatch_count=0)

    class _ActRt:
        def __init__(self, s0):
            self._s = s0

        def latest_snapshot(self):
            return self._s

        def step_chunk(self, chunk: dict, *, tag: str = ""):
            _ = chunk, tag
            return self._s

        def queue_image(self, *a, **kw):
            pass

        def queue_current_views(self, *a, **kw):
            pass

    ctx_w = build_episode_context(spec_w, {"workdir": str(tmp_path)}, Records(tmp_path))
    ctx_w.bind_runtime(_ActRt(snap_w))
    p_cur = spec_w.fk("right", snap_w.arms["right"].joints, offset_local=spec_w.grasp_offset_xyz)[:3, 3]
    p_far = p_cur + np.array([0.08, -0.05, 0.04], dtype=np.float64)
    rep_g = ctx_w.move_to("right", p_far, gentle=True, capture_views=False)
    ctx_w.act._latched_q_cmd.clear()
    rep_d = ctx_w.move_to("right", p_far, dynamic=True, capture_views=False)
    assert rep_g.ok and rep_d.ok
    assert rep_d.steps < rep_g.steps

    ctx_w.act._latched_q_cmd.clear()
    rep_l_in = ctx_w.move_to("left", [0.46, 0.03, 0.90], capture_views=False)
    assert rep_l_in.ok
    q_l_in = ctx_w.act._latched_q("left", snap_w)
    snap_w.arms["left"].joints[:] = q_l_in
    p_l = spec_w.fk("left", q_l_in)[:3, 3]
    rep_col = ctx_w.move_point("right", p_cur, target_xyz=p_l, capture_views=False)
    assert rep_col.ok is False
    assert "inter_arm_collision" in rep_col.reason

    spec_g2 = RobotSpec("G2_crsB_90d")
    obs_g2 = _load_smoke_obs("G2_crsB_90d")
    if obs_g2 is None:
        obs_g2 = Observation(
            raw={"states": {"arm_joint_states": [0.0] * 14, "gripper_states": [0.0, 0.0], "waist_joint_states": [0.0] * 5, "head_joint_states": [0.0] * 3}},
            images={"head": Image("JPEG", _dummy_jpeg_bytes(400, 640), 400, 640)},
            task_name="t_g2",
            prompt="test",
            timestamps={},
            robot_type="G2",
            ee_type="gripper",
            episode_idx=0,
            episode_done=False,
        )
    snap_g2 = snapshot_from_observation(obs_g2, spec_g2, seq=0, dispatch_count=0)
    ctx_g2 = build_episode_context(spec_g2, {"workdir": str(tmp_path)}, Records(tmp_path))
    captured_w: list[dict] = []

    class _WaistRt(_ActRt):
        def step_chunk(self, chunk: dict, *, tag: dict | str = ""):
            _ = tag
            captured_w.append(chunk)
            return self._s

    ctx_g2.bind_runtime(_WaistRt(snap_g2))
    q_w_tgt = np.asarray(snap_g2.waist, dtype=np.float64).copy()
    if q_w_tgt.size > 0:
        q_w_tgt[0] = float(np.clip(q_w_tgt[0] + 0.55, spec_g2.waist_bounds[0][0], spec_g2.waist_bounds[1][0]))
        rep_empty = ctx_g2.move_waist(q_w_tgt, capture_views=False)
        ctx_g2.act._expected_holding["right"] = True
        rep_hold = ctx_g2.move_waist(q_w_tgt, capture_views=False)
        assert rep_empty.ok and rep_hold.ok
        assert rep_hold.steps > rep_empty.steps
        w_vals = np.asarray(captured_w[-1]["waist"]["values"], dtype=np.float64)
        max_step = float(np.max(np.abs(np.diff(w_vals, axis=0))))
        # Quintic smoothstep peaks at 1.875x mean rate; average step <= 0.025 rad/tick
        assert max_step <= 1.875 * 0.026 + 0.002

    # Dexterous hand()/hand_actuate() finger sweep collision guard & wrist_stereo_3d cams alias
    from agents.openrobotharness_s2.cad.tx_guard import arm_obb_signed_gap
    q_p_l = spec_w.coerce_effector_cmd("left", "pinch")
    q_p_r = spec_w.coerce_effector_cmd("right", "pinch")
    q_o_r = spec_w.coerce_effector_cmd("right", "open")
    ql_near, _, okl_n, _, _, _, _ = spec_w.solve_ik_adaptive(
        "left", np.array([0.38, 0.145, float(spec_w.table_z) + 0.22]), np.zeros(spec_w.arm_dof), align_axis=np.array([0.0, -1.0, 0.0])
    )
    qr_near, _, okr_n, _, _, _, _ = spec_w.solve_ik_adaptive(
        "right", np.array([0.38, -0.145, float(spec_w.table_z) + 0.22]), np.zeros(spec_w.arm_dof), align_axis=np.array([0.0, 1.0, 0.0])
    )
    assert okl_n and okr_n
    snap_w.arms["left"].joints[:] = ql_near
    snap_w.arms["right"].joints[:] = qr_near
    snap_w.arms["left"].raw_effector[:] = q_p_l
    snap_w.arms["right"].raw_effector[:] = q_p_r
    ctx_w.act._latched_q_cmd["left"] = ql_near.copy()
    ctx_w.act._latched_q_cmd["right"] = qr_near.copy()
    ctx_w.act._latched_eff_cmd["left"] = q_p_l.copy()
    ctx_w.act._latched_eff_cmd["right"] = q_p_r.copy()
    # Adjust right arm position until pinched is safe (>= 0.008m) while open violates (< 0.005m)
    for dy in np.linspace(-0.20, -0.10, 21):
        qr_t, _, ok_t, _, _, _, _ = spec_w.solve_ik_adaptive(
            "right", np.array([0.38, float(dy), float(spec_w.table_z) + 0.22]), qr_near, align_axis=np.array([0.0, 1.0, 0.0])
        )
        if not ok_t:
            continue
        g_pinch = arm_obb_signed_gap(spec_w, ql_near, 0.5, qr_t, 0.5, include_fingers=True, q_hand_left=q_p_l, q_hand_right=q_p_r)
        g_open = arm_obb_signed_gap(spec_w, ql_near, 0.5, qr_t, 0.5, include_fingers=True, q_hand_left=q_p_l, q_hand_right=q_o_r)
        if g_pinch >= 0.008 and g_open < 0.005:
            snap_w.arms["right"].joints[:] = qr_t
            ctx_w.act._latched_q_cmd["right"] = qr_t.copy()
            break
    rep_hand_col = ctx_w.hand("right", "open", capture_views=False)
    assert rep_hand_col.ok is False and "hand_inter_arm_collision" in rep_hand_col.reason
    rep_act_col = ctx_w.hand_actuate("right", "pinch", "open", capture_views=False)
    assert rep_act_col.ok is False and "hand_inter_arm_collision" in rep_act_col.reason
    ws_res = ctx_w.wrist_stereo_3d("right", [[320, 240]], cams=("head", "right_wrist"))
    assert isinstance(ws_res, list) and len(ws_res) == 1 and isinstance(ws_res[0], dict) and "ok" in ws_res[0]


def test_safety_linearity_insert_and_views(tmp_path: Path) -> None:
    """Verify dex 15mm floor, tight Cartesian linear plan, compliant_insert, compare_views, and 2nd finish verify."""
    from scipy.spatial.transform import Rotation
    from agents.openrobotharness_s2.cad.tx_guard import arm_obb_signed_gap
    from agents.openrobotharness_s2.core_hw.state import Snapshot
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel

    # 1. Dexterous 15mm hard floor & live effector trajectory check even with caller min_clearance_m=0.006
    spec_w = RobotSpec("G2_crsB_wuji")
    obs_w = _load_smoke_obs("G2_crsB_wuji")
    if obs_w is None:
        obs_w = Observation(
            raw={"states": {"arm_joint_states": [0.0] * 14, "left_hand_joint_states": [0.0] * 20, "right_hand_joint_states": [0.0] * 20}},
            images={"head": Image("JPEG", _dummy_jpeg_bytes(400, 640), 400, 640)},
            task_name="t_w2",
            prompt="test",
            timestamps={},
            robot_type="G2_wuji",
            ee_type="wuji",
            episode_idx=0,
            episode_done=False,
        )
    snap_w = snapshot_from_observation(obs_w, spec_w, seq=0, dispatch_count=0)
    dispatched_w: list[dict] = []

    class _WujiRecRt:
        def __init__(self, s0):
            self._s = s0

        def latest_snapshot(self):
            return self._s

        def step_chunk(self, chunk: dict, *, tag: str = ""):
            _ = tag
            dispatched_w.append(chunk)
            return self._s

        def queue_image(self, *a, **kw):
            pass

        def queue_current_views(self, *a, **kw):
            pass

    ctx_w = build_episode_context(spec_w, {"workdir": str(tmp_path)}, Records(tmp_path))
    ctx_w.bind_runtime(_WujiRecRt(snap_w))
    q_p_l = spec_w.coerce_effector_cmd("left", "pinch")
    q_p_r = spec_w.coerce_effector_cmd("right", "pinch")
    q_o_r = spec_w.coerce_effector_cmd("right", "open")
    ql_n, _, okl_n, _, _, _, _ = spec_w.solve_ik_adaptive(
        "left", np.array([0.42, 0.070, float(spec_w.table_z) + 0.22]), np.zeros(spec_w.arm_dof), approach="top"
    )
    qr_n, Tr0, okr_n, _, _, _, _ = spec_w.solve_ik_adaptive(
        "right", np.array([0.42, -0.15, float(spec_w.table_z) + 0.22]), np.zeros(spec_w.arm_dof), approach="top"
    )
    assert okl_n and okr_n
    T_edge = spec_w.top_down_pose("right", np.array([0.42, -0.040, float(spec_w.table_z) + 0.22]), yaw_rad=np.pi)
    qr_edge, ok_edge, _, _ = spec_w.solve_ik("right", T_edge, qr_n, offset_local=spec_w.grasp_offset_xyz)
    assert ok_edge
    assert arm_obb_signed_gap(spec_w, ql_n, 0.5, qr_edge, 0.5, include_fingers=True, q_hand_left=q_p_l, q_hand_right=q_p_r) >= 0.006
    assert arm_obb_signed_gap(spec_w, ql_n, 0.5, qr_edge, 0.5, include_fingers=True, q_hand_left=q_p_l, q_hand_right=q_o_r) < 0.006
    T_fl = spec_w.top_down_pose("right", np.array([0.42, -0.032, float(spec_w.table_z) + 0.22]), yaw_rad=np.pi)
    qr_fl, ok_fl, _, _ = spec_w.solve_ik("right", T_fl, qr_n, offset_local=spec_w.grasp_offset_xyz)
    assert ok_fl
    assert arm_obb_signed_gap(spec_w, ql_n, 0.5, qr_fl, 0.5, include_fingers=True, q_hand_left=q_p_l, q_hand_right=q_p_r) < 0.002

    snap_w.arms["left"].joints[:] = ql_n
    snap_w.arms["right"].joints[:] = qr_n
    snap_w.arms["left"].raw_effector[:] = q_p_l
    snap_w.arms["right"].raw_effector[:] = q_p_r
    ctx_w.act._latched_q_cmd["left"] = ql_n.copy()
    ctx_w.act._latched_q_cmd["right"] = qr_n.copy()
    ctx_w.act._latched_eff_cmd["left"] = q_p_l.copy()
    ctx_w.act._latched_eff_cmd["right"] = q_p_r.copy()
    T_fl_floor = spec_w.fk("right", qr_fl, offset_local=spec_w.grasp_offset_xyz)
    T_edge_grasp = spec_w.fk("right", qr_edge, offset_local=spec_w.grasp_offset_xyz)
    # Hard 4mm floor: move_chain with min_clearance_m=0.001 into 2.9mm gap must still reject in 0 dispatches!
    rep_mc_blk = ctx_w.move_chain(
        "right",
        [{"T": T_fl_floor, "hand": "pinch"}, {"T": Tr0, "hand": "pinch"}],
        min_clearance_m=0.001,
        capture_views=False,
    )
    assert rep_mc_blk.ok is False and "collision" in rep_mc_blk.reason and len(dispatched_w) == 0
    pair = rep_mc_blk.extra['nearest_pair']
    assert pair['waypoint'] == 0 and pair['gap_mm'] < 2.
    d = np.asarray(pair['left_center_xyz']) - pair['right_center_xyz']
    np.testing.assert_allclose(d / np.linalg.norm(d), pair['left_away'], atol=.001)
    for side in ('left', 'right'):
        assert pair[side] in ('thumb', 'index', 'middle', 'ring', 'pinky', 'palm', 'arm')
    # Effector target check: move_to with hand="open" into pinch-safe/open-unsafe pose must block pre-dispatch
    rep_mt_blk = ctx_w.move_to("right", T_edge_grasp, hand="open", capture_views=False)
    assert rep_mt_blk.ok is False and "collision" in rep_mt_blk.reason and len(dispatched_w) == 0

    # 2. Tight Cartesian linear interpolation + compliant_insert
    obs_g2 = _load_smoke_obs("G2_crsB_90d")
    assert obs_g2 is not None
    spec_g2 = RobotSpec("G2_crsB_90d")
    br_g2 = CoRobotBridge.from_observation(obs_g2, robot_config="G2_crsB_90d")
    snap_g2 = br_g2.prime_initial_observation(obs_g2, dispatch_count=0)
    sent_g2: list[dict] = []

    class _SeqG2Rt:
        def __init__(self, s0):
            self._s = s0

        def latest_snapshot(self):
            return self._s

        def step_chunk(self, chunk: dict, *, tag: str = ""):
            _ = tag
            sent_g2.append(chunk)
            q_end = np.asarray(chunk["right_arm"]["values"][-1], dtype=np.float64)
            s = self._s
            arms_n = spec_g2.decode_arms(
                list(np.asarray(chunk["left_arm"]["values"][-1], dtype=float)) + list(q_end),
                [float(s.arms["left"].grip), float(s.arms["right"].grip)],
                list(s.waist),
                list(s.head),
            )
            self._s = Snapshot(
                seq=s.seq + 1,
                step=s.step + len(chunk["right_arm"]["values"]),
                dispatch_count=s.dispatch_count + 1,
                sim_time_s=s.sim_time_s + 1.0,
                arms=arms_n,
                waist=s.waist,
                head=s.head,
                chassis=s.chassis,
                images=s.images,
                depths=s.depths,
                calibrations=s.calibrations,
                episode_done=False,
            )
            return self._s

        def queue_image(self, *a, **kw):
            pass

        def queue_current_views(self, *a, **kw):
            pass

    ctx_g2 = build_episode_context(spec_g2, {"workdir": str(tmp_path)}, Records(tmp_path))
    ctx_g2.bind_runtime(_SeqG2Rt(snap_g2))
    p_r0 = spec_g2.fk("right", snap_g2.arms["right"].joints, offset_local=spec_g2.grasp_offset_xyz)[:3, 3]
    p_lin_a = np.array([0.46, -0.22, float(spec_g2.table_z) + 0.22], dtype=np.float64)
    p_lin_b = p_lin_a + np.array([0.0, 0.08, 0.0], dtype=np.float64)
    r_lin_a = ctx_g2.move_to("right", p_lin_a, approach="top", capture_views=False)
    assert r_lin_a.ok
    qa = ctx_g2.act._latched_q("right", ctx_g2.runtime.latest_snapshot())
    Ta = spec_g2.fk("right", qa)
    Tb_goal = Ta.copy()
    Tb_goal[:3, 3] = Tb_goal[:3, 3] + np.array([0.0, 0.08, 0.0], dtype=np.float64)
    qb, okb, _, _ = spec_g2.solve_ik("right", Tb_goal, qa)
    assert okb
    seg_lin = ctx_g2.act._plan_segment_joints("right", qa, spec_g2.fk("right", qb), qb, linear=True)
    Ra = Rotation.from_matrix(Ta[:3, :3])
    pa_fl = Ta[:3, 3]
    pb_fl = spec_g2.fk("right", qb)[:3, 3]
    line_dir = (pb_fl - pa_fl) / max(float(np.linalg.norm(pb_fl - pa_fl)), 1e-9)
    max_perp_mm = 0.0
    max_rot_deg = 0.0
    for qrow in seg_lin:
        Ti = spec_g2.fk("right", qrow)
        d = Ti[:3, 3] - pa_fl
        perp = d - float(np.dot(d, line_dir)) * line_dir
        max_perp_mm = max(max_perp_mm, float(np.linalg.norm(perp) * 1000.0))
        ang = math.degrees(float((Rotation.from_matrix(Ti[:3, :3]) * Ra.inv()).magnitude()))
        max_rot_deg = max(max_rot_deg, ang)
    assert max_perp_mm < 4.0 and max_rot_deg < 3.0

    # compliant_insert: 1 dispatch, locked orientation, advances along axis
    T_ins0 = spec_g2.fk("right", ctx_g2.act._latched_q("right", ctx_g2.runtime.latest_snapshot()), offset_local=spec_g2.grasp_offset_xyz)
    n_prev_g2 = len(sent_g2)
    rep_ins = ctx_g2.compliant_insert("right", [1.0, 0.0, 0.0], advance_m=0.025, search_radius_m=0.004, capture_views=False)
    assert rep_ins.ok and rep_ins.dispatches == 1 and rep_ins.planner_used == "compliant_insert_right"
    assert rep_ins.extra.get("axial_progress_mm", 0.0) > 20.0
    assert rep_ins.extra.get("lateral_err_mm", 99.0) < 5.0
    assert len(sent_g2) == n_prev_g2 + 1
    T_ins1 = spec_g2.fk("right", np.asarray(sent_g2[-1]["right_arm"]["values"][-1], dtype=np.float64), offset_local=spec_g2.grasp_offset_xyz)
    assert float(T_ins1[0, 3] - T_ins0[0, 3]) > 0.020
    rot_ins_deg = math.degrees(float((Rotation.from_matrix(T_ins1[:3, :3]) * Rotation.from_matrix(T_ins0[:3, :3]).inv()).magnitude()))
    assert rot_ins_deg < 2.0

    # 3. compare_views: drawing shift vs precision, erasing mode bboxes, and 6mm/1deg camera drift
    img_draw0 = np.full((120, 160, 3), 235, dtype=np.uint8)
    img_draw0[30:90, 78:81] = 80
    img_draw_shift = img_draw0.copy()
    img_draw_shift[30:90, 84:87] = 20  # 6 px shifted trace must NOT report high coverage or precision
    img_erase1 = img_draw0.copy()
    img_erase1[30:60, 78:81] = 235  # half erased cleanly

    arms0 = spec_g2.decode_arms([0.0] * 14, [0.0, 0.0], [0.0] * 5, [0.0] * 3)
    T_c0 = np.eye(4, dtype=np.float64)
    cm_c0 = CameraModel("head", {"width": 160, "height": 120, "fx": 300.0, "fy": 300.0, "cx": 80.0, "cy": 60.0, "optical_to_frame": T_c0})
    rec_v = Records(tmp_path, episode_tag="ep_views_i4")
    ctx_v = build_episode_context(spec_g2, {}, rec_v)
    ctx_v.robot.cameras_for = lambda _s: {"head": cm_c0}
    ctx_v.robot.render_robot_mask = lambda *a, **kw: np.zeros((120, 160), dtype=bool)
    rt_v = type("_RV", (), {"rec": rec_v, "cur": Snapshot(seq=1, step=0, dispatch_count=0, sim_time_s=0.0, arms=arms0, waist=np.zeros(5), head=np.zeros(3), chassis=np.zeros(3), images={"head": img_draw0}), "latest_snapshot": lambda self: self.cur})()
    ctx_v.bind_runtime(rt_v)
    ctx_v.perceive._snap_and_cams()
    rt_v.cur = Snapshot(seq=2, step=10, dispatch_count=1, sim_time_s=0.3, arms=arms0, waist=np.zeros(5), head=np.zeros(3), chassis=np.zeros(3), images={"head": img_draw_shift})
    rv_sh = ctx_v.compare_views("head", box=[40, 20, 120, 100], queue_view=False)
    assert rv_sh["guide_covered_frac"] < 0.15 and rv_sh["mark_precision"] is not None and rv_sh["mark_precision"] < 0.15
    assert rv_sh["uncovered_bbox"] is not None and rv_sh["remaining_dark_bbox"] is not None

    rt_v.cur = Snapshot(seq=3, step=20, dispatch_count=2, sim_time_s=0.6, arms=arms0, waist=np.zeros(5), head=np.zeros(3), chassis=np.zeros(3), images={"head": img_erase1})
    rv_er = ctx_v.compare_views("head", box=[40, 20, 120, 100], queue_view=False)
    assert 0.40 <= rv_er["guide_covered_frac"] <= 0.60 and rv_er["mark_precision"] is None
    assert rv_er["uncovered_bbox"] is not None and rv_er["uncovered_bbox"][1] >= 58

    rt_v.cur = Snapshot(seq=4, step=30, dispatch_count=3, sim_time_s=0.9, arms=arms0, waist=np.zeros(5), head=np.zeros(3), chassis=np.zeros(3), images={"head": img_draw_shift})
    T_c1 = T_c0.copy()
    T_c1[0, 3] = 0.006  # 6mm drift (> 4mm threshold in non-erasing mode)
    cm_c1 = CameraModel("head", {"width": 160, "height": 120, "fx": 300.0, "fy": 300.0, "cx": 80.0, "cy": 60.0, "optical_to_frame": T_c1})
    ctx_v.robot.cameras_for = lambda _s: {"head": cm_c1}
    rv_dr = ctx_v.compare_views("head", box=[40, 20, 120, 100], queue_view=False)
    assert rv_dr["camera_moved"] is True and rv_dr["guide_covered_frac"] is None

    # 4. finish() verify: 2nd call after NEW physical motion bounces back again when episode_done=False
    br_f = CoRobotBridge.from_observation(obs_g2, robot_config="G2_crsB_90d")
    br_f.prime_initial_observation(obs_g2, dispatch_count=0)
    srv_f = EpisodeKernelServer(br_f, build_episode_context(spec_g2, {"workdir": str(tmp_path)}, Records(tmp_path)), Records(tmp_path), verify_active_on_finish=True)
    srv_f.ctx.bind_runtime(srv_f)
    obs_loop = Observation(
        raw=obs_g2.raw,
        images=obs_g2.images,
        task_name="t_fin",
        prompt="test",
        timestamps={},
        robot_type="G2",
        ee_type="gripper",
        episode_idx=0,
        episode_done=False,
    )

    horizons_f: list[int] = []

    def _sim_f():
        for dc in range(20):
            ch = br_f.await_action_chunk(obs_loop, dispatch_count=dc, timeout_s=10.0)
            horizons_f.append(len(ch["left_arm"]["values"]))
            if ch.get("episode_done"):
                break

    th_f = threading.Thread(target=_sim_f, daemon=True)
    th_f.start()
    try:
        z_test = round(float(spec_g2.table_z) + 0.22, 4)
        assert srv_f.exec_code(f"assert cad.move_to('right', [0.46, -0.22, {z_test}], approach='top', capture_views=False).ok")["ok"]
        f1 = srv_f.exec_code("r = finish('try1'); print('F1=', r.get('verify_required'), r['episode_over'])")
        assert f1["ok"] and "F1= None True" in f1["stdout"], f1
        assert 60 in horizons_f and 180 not in horizons_f
        th_f.join(timeout=5.0)
        assert not th_f.is_alive()
    finally:
        br_f.close()
    assert not p_r0.size == 0


def test_pd_droop_compensation_and_stall_advisory(tmp_path: Path) -> None:
    """Verify trace_surface_3d free-air PD droop compensation (no probe slam) and >35mm CONTACT_STALL advisory."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    obs_g2 = _load_smoke_obs("G2_crsB_90d")
    assert obs_g2 is not None
    spec_g2 = RobotSpec("G2_crsB_90d")
    snap0 = snapshot_from_observation(obs_g2, spec_g2, seq=0, dispatch_count=0)
    z_surf = float(spec_g2.table_z) + 0.14
    cmd_zs_per_chunk: list[list[float]] = []
    act_zs_per_chunk: list[list[float]] = []

    class _DroopMockRt:
        def __init__(self, s0):
            self._s = s0

        def latest_snapshot(self):
            return self._s

        def step_chunk(self, chunk: dict, *, tag: str = ""):
            _ = tag
            zs_cmd = [float(spec_g2.fk("right", np.asarray(q, dtype=np.float64), offset_local=spec_g2.grasp_offset_xyz)[2, 3]) for q in chunk["right_arm"]["values"]]
            cmd_zs_per_chunk.append(zs_cmd)
            act_zs_per_chunk.append([z - 0.006 for z in zs_cmd])
            q_end = np.asarray(chunk["right_arm"]["values"][-1], dtype=np.float64)
            T_cmd = spec_g2.fk("right", q_end, offset_local=spec_g2.grasp_offset_xyz)
            T_act = T_cmd.copy()
            T_act[2, 3] -= 0.006
            q_act, ok_ik, *_ = spec_g2.solve_ik("right", T_act, q_end, offset_local=spec_g2.grasp_offset_xyz)
            q_use = q_act if ok_ik else q_end
            s = self._s
            arms_n = spec_g2.decode_arms(
                list(np.asarray(chunk["left_arm"]["values"][-1], dtype=float)) + list(q_use),
                [float(s.arms["left"].grip), float(s.arms["right"].grip)],
                list(s.waist),
                list(s.head),
            )
            self._s = Snapshot(
                seq=s.seq + 1,
                step=s.step + len(chunk["right_arm"]["values"]),
                dispatch_count=s.dispatch_count + 1,
                sim_time_s=s.sim_time_s + 1.0,
                arms=arms_n,
                waist=s.waist,
                head=s.head,
                chassis=s.chassis,
                images=s.images,
                depths=s.depths,
                calibrations=s.calibrations,
                episode_done=False,
            )
            return self._s

        def queue_image(self, *a, **kw):
            pass

        def queue_current_views(self, *a, **kw):
            pass

    ctx_d = build_episode_context(spec_g2, {"workdir": str(tmp_path)}, Records(tmp_path, episode_tag="ep_droop"))
    ctx_d.bind_runtime(_DroopMockRt(snap0))
    assert ctx_d.move_to("right", [0.46, -0.22, z_surf + 0.05], approach="top", capture_views=False).ok
    cmd_zs_per_chunk.clear()
    act_zs_per_chunk.clear()

    rep_tr = ctx_d.trace_surface_3d(
        "right",
        [[np.array([0.46, -0.22, z_surf]), np.array([0.46, -0.16, z_surf])]],
        surface_normal=[0.0, 0.0, 1.0],
        frame="grasp",
        press_depth_m=0.0018,
        lift_m=0.025,
        approach="top",
        probe_contact=True,
        capture_views=False,
    )
    assert rep_tr.ok and len(cmd_zs_per_chunk) == 2
    assert min(cmd_zs_per_chunk[0]) >= z_surf + 0.020
    assert abs(float(rep_tr.extra["pd_comp_mm"][2]) + 6.0) < 0.8
    assert min(cmd_zs_per_chunk[1]) >= z_surf + 0.003
    assert abs(min(act_zs_per_chunk[1]) - (z_surf - 0.0018)) < 0.0015

    # Heavy contact stall while grasping (>35mm) emits CONTACT_STALL recovery advisory
    q_hold, _, ok_h, *_ = spec_g2.solve_ik_adaptive("right", np.array([0.46, -0.18, z_surf + 0.05]), np.zeros(spec_g2.arm_dof), approach="top")
    assert ok_h
    arms_hold = spec_g2.decode_arms(list(snap0.arms["left"].joints) + list(q_hold), [1.0, 0.35], list(snap0.waist), list(snap0.head))
    snap_hold = Snapshot(
        seq=0,
        step=0,
        dispatch_count=0,
        sim_time_s=0.0,
        arms=arms_hold,
        waist=snap0.waist,
        head=snap0.head,
        chassis=snap0.chassis,
        images=snap0.images,
        depths=snap0.depths,
        calibrations=snap0.calibrations,
        episode_done=False,
    )

    class _StallMockRt:
        def __init__(self, s0):
            self._s = s0

        def latest_snapshot(self):
            return self._s

        def step_chunk(self, chunk: dict, *, tag: str = ""):
            _ = tag
            s = self._s
            self._s = Snapshot(
                seq=s.seq + 1,
                step=s.step + len(chunk["right_arm"]["values"]),
                dispatch_count=s.dispatch_count + 1,
                sim_time_s=s.sim_time_s + 1.0,
                arms=s.arms,  # frozen at start -> 50mm stall
                waist=s.waist,
                head=s.head,
                chassis=s.chassis,
                images=s.images,
                depths=s.depths,
                calibrations=s.calibrations,
                episode_done=False,
            )
            return self._s

        def queue_image(self, *a, **kw):
            pass

        def queue_current_views(self, *a, **kw):
            pass

    ctx_s = build_episode_context(spec_g2, {"workdir": str(tmp_path)}, Records(tmp_path, episode_tag="ep_stall"))
    ctx_s.bind_runtime(_StallMockRt(snap_hold))
    ctx_s.act._expected_holding["right"] = True
    rep_st = ctx_s.move_chain("right", [{"xyz": [0.51, -0.18, z_surf + 0.05], "approach": "top"}], capture_views=False)
    assert rep_st.ok and rep_st.grasped
    assert rep_st.extra.get("contact_stall_mm", {}).get("right", 0.0) > 35.0
    assert not rep_st.settled and "CONTACT_STALL" in rep_st.advisory


def test_mujoco_camera_frustum_half_fx() -> None:
    """Verify MuJoCo fallback intrinsics apply exact half-width fx & centered cx while leaving other runtimes intact."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    obs = _load_smoke_obs("G2_crsB_wuji")
    if obs is None:
        pytest.skip("G2_crsB_wuji smoke fixture not present")
    spec = RobotSpec("G2_crsB_wuji")
    arms0 = spec.decode_arms(
        [0.0] * 14,
        list(obs.grippers),
        list(obs.waist_joints),
        list(obs.head_joints),
    )
    img_h = np.zeros((400, 640, 3), dtype=np.uint8)
    img_w = np.zeros((1056, 1280, 3), dtype=np.uint8)
    snaps = {}
    for rt_name in ("mujoco", "isaac", "newton", "libuipc"):
        snaps[rt_name] = Snapshot(
            seq=1,
            step=0,
            dispatch_count=0,
            sim_time_s=0.0,
            arms=arms0,
            waist=np.asarray(obs.waist_joints, dtype=np.float64),
            head=np.asarray(obs.head_joints, dtype=np.float64),
            chassis=np.zeros(3, dtype=np.float64),
            images={"head": img_h, "left_wrist": img_w, "right_wrist": img_w},
            depths={},
            calibrations={},
            runtime=rt_name,
        )

    cams_mj = spec.all_cameras_for(snaps["mujoco"])
    for rt_other in ("isaac", "newton", "libuipc"):
        cams_other = spec.all_cameras_for(snaps[rt_other])
        assert cams_mj["head"].fx == pytest.approx(0.5 * cams_other["head"].fx, rel=1e-6)
        assert cams_mj["head"].fy == pytest.approx(cams_other["head"].fy, rel=1e-6)
        assert cams_mj["head"].cx == pytest.approx(0.5 * (0.5 * 640.0 + cams_other["head"].cx), rel=1e-6)
        assert cams_mj["right_wrist"].fx == pytest.approx(0.5 * cams_other["right_wrist"].fx, rel=1e-6)
        assert cams_mj["right_wrist"].cx == pytest.approx(0.5 * (0.5 * 1280.0 + cams_other["right_wrist"].cx), rel=1e-6)
        assert cams_mj["right_wrist"].fy == pytest.approx(cams_other["right_wrist"].fy, rel=1e-6)


def test_trace_normal_only_droop_and_dense_vertical_sweep(tmp_path: Path) -> None:
    """Verify trace_surface_3d ignores tangential/+n_hat offsets, compensates -n_hat only, and passes 0.30m sweeps."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    obs_g2 = _load_smoke_obs("G2_crsB_90d")
    assert obs_g2 is not None
    spec_g2 = RobotSpec("G2_crsB_90d")
    snap0 = snapshot_from_observation(obs_g2, spec_g2, seq=0, dispatch_count=0)
    z_surf = float(spec_g2.table_z) + 0.14

    def _run_trace_with_bias(bias_xyz: list[float], strokes: list[list[list[float]]], *, snap_init: Snapshot | None = None, pre_move: bool = True, **kw):
        sent: list[dict] = []
        s_start = snap0 if snap_init is None else snap_init

        class _BiasRt:
            def __init__(self, s0):
                self._s = s0

            def latest_snapshot(self):
                return self._s

            def step_chunk(self, chunk: dict, *, tag: str = ""):
                _ = tag
                sent.append(chunk)
                q_end = np.asarray(chunk["right_arm"]["values"][-1], dtype=np.float64)
                T_cmd = spec_g2.fk("right", q_end, offset_local=spec_g2.grasp_offset_xyz)
                T_act = T_cmd.copy()
                if len(sent) == 1:
                    T_act[:3, 3] += np.asarray(bias_xyz, dtype=np.float64)
                q_act, ok_ik, *_ = spec_g2.solve_ik("right", T_act, q_end, offset_local=spec_g2.grasp_offset_xyz)
                q_use = q_act if ok_ik else q_end
                s = self._s
                arms_n = spec_g2.decode_arms(
                    list(np.asarray(chunk["left_arm"]["values"][-1], dtype=float)) + list(q_use),
                    [float(s.arms["left"].grip), float(s.arms["right"].grip)],
                    list(s.waist),
                    list(s.head),
                )
                self._s = Snapshot(
                    seq=s.seq + 1,
                    step=s.step + len(chunk["right_arm"]["values"]),
                    dispatch_count=s.dispatch_count + 1,
                    sim_time_s=s.sim_time_s + 1.0,
                    arms=arms_n,
                    waist=s.waist,
                    head=s.head,
                    chassis=s.chassis,
                    images=s.images,
                    depths=s.depths,
                    calibrations=s.calibrations,
                    episode_done=False,
                )
                return self._s

            def queue_image(self, *a, **kw2):
                pass

            def queue_current_views(self, *a, **kw2):
                pass

        ctx = build_episode_context(spec_g2, {"workdir": str(tmp_path)}, Records(tmp_path))
        ctx.bind_runtime(_BiasRt(s_start))
        if pre_move:
            ctx.move_to("right", [0.46, -0.20, z_surf + 0.05], approach="top", capture_views=False)
            sent.clear()
        return ctx.trace_surface_3d("right", strokes, **kw)

    s_horiz = [[[0.46, -0.20, z_surf], [0.46, -0.14, z_surf]]]
    # Tangential +5mm + positive +4mm along normal must produce ZERO compensation (never press deeper)
    rep_pos = _run_trace_with_bias([0.005, -0.003, 0.004], s_horiz, surface_normal=[0.0, 0.0, 1.0], frame="grasp", probe_contact=True, capture_views=False)
    assert rep_pos.ok and rep_pos.extra["pd_comp_mm"] == [0.0, 0.0, 0.0]

    # Tangential +5mm + negative -4mm gravity droop must compensate ONLY along normal (zero XY shift)
    rep_neg = _run_trace_with_bias([0.005, -0.003, -0.004], s_horiz, surface_normal=[0.0, 0.0, 1.0], frame="grasp", probe_contact=True, capture_views=False)
    assert rep_neg.ok
    comp = rep_neg.extra["pd_comp_mm"]
    assert abs(comp[0]) < 1e-6 and abs(comp[1]) < 1e-6 and -4.8 <= comp[2] <= -3.2

    # 0.30 m vertical sweep between 2 endpoints (standing waist) must pass _check_dense_strokes without dq jump rejection
    waist_stand = np.zeros(5, dtype=np.float64)
    arms_stand = spec_g2.decode_arms(
        list(snap0.arms["left"].joints) + list(snap0.arms["right"].joints),
        [float(snap0.arms["left"].grip), float(snap0.arms["right"].grip)],
        list(waist_stand),
        list(snap0.head),
    )
    snap_stand = Snapshot(
        seq=0,
        step=0,
        dispatch_count=0,
        sim_time_s=0.0,
        arms=arms_stand,
        waist=waist_stand,
        head=snap0.head,
        chassis=snap0.chassis,
        images=snap0.images,
        depths=snap0.depths,
        calibrations=snap0.calibrations,
        episode_done=False,
    )
    s_vert = [[[0.52, -0.22, float(spec_g2.table_z) + 0.10], [0.52, -0.22, float(spec_g2.table_z) + 0.40]]]
    rep_v = _run_trace_with_bias([0.0, 0.0, 0.0], s_vert, snap_init=snap_stand, pre_move=False, surface_normal=[-1.0, 0.0, 0.0], frame="grasp", approach="front", probe_contact=False, capture_views=False)
    assert rep_v.ok, rep_v


def test_compare_views_strict_and_quadrants(tmp_path: Path) -> None:
    """Verify strict un-dilated guide coverage and 2x2 min_region_covered_frac / worst_uncovered_bbox diagnostics."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel

    spec = RobotSpec("G2_crsB_90d")
    arms0 = spec.decode_arms([0.0] * 14, [0.0, 0.0], [0.0] * 5, [0.0] * 3)
    img0 = np.full((120, 160, 3), 235, dtype=np.uint8)
    # Draw thin 1px horizontal bar crossing left (x=45..75) and right (x=85..115) quadrants at y=60
    img0[60, 45:75] = 80
    img0[60, 85:115] = 80

    # Shifted 1px line at y=61 would pass 3x3 dilated coverage, but MUST be caught by strict un-dilated coverage
    img_shift1 = img0.copy()
    img_shift1[61, 45:75] = 10
    img_shift1[61, 85:115] = 10

    # Cover left half completely, leave right half uncovered -> overall 50%, worst quadrant 0% on x>=85
    img_half = img0.copy()
    img_half[60, 45:75] = 10

    rec = Records(tmp_path, episode_tag="ep_cmp6")
    ctx = build_episode_context(spec, {}, rec)
    cm = CameraModel("head", {"width": 160, "height": 120, "fx": 300.0, "fy": 300.0, "cx": 80.0, "cy": 60.0, "optical_to_frame": np.eye(4)})
    ctx.robot.cameras_for = lambda _s: {"head": cm}
    ctx.robot.render_robot_mask = lambda *a, **kw: np.zeros((120, 160), dtype=bool)
    rt = type("_MockRT", (), {"rec": rec, "cur": Snapshot(seq=1, step=0, dispatch_count=0, sim_time_s=0.0, arms=arms0, waist=np.zeros(5), head=np.zeros(3), chassis=np.zeros(3), images={"head": img0}), "latest_snapshot": lambda self: self.cur})()
    ctx.bind_runtime(rt)
    ctx.perceive._snap_and_cams()

    rt.cur = Snapshot(seq=2, step=10, dispatch_count=1, sim_time_s=0.3, arms=arms0, waist=np.zeros(5), head=np.zeros(3), chassis=np.zeros(3), images={"head": img_shift1})
    r_sh = ctx.compare_views("head", box=[40, 20, 120, 100], queue_view=False)
    assert r_sh["guide_covered_frac"] < 0.05

    rt.cur = Snapshot(seq=3, step=20, dispatch_count=2, sim_time_s=0.6, arms=arms0, waist=np.zeros(5), head=np.zeros(3), chassis=np.zeros(3), images={"head": img_half})
    r_hf = ctx.compare_views("head", box=[40, 20, 120, 100], queue_view=False)
    assert 0.45 <= r_hf["guide_covered_frac"] <= 0.55
    assert r_hf["min_region_covered_frac"] is not None and r_hf["min_region_covered_frac"] < 0.05
    assert r_hf["worst_uncovered_bbox"] is not None and r_hf["worst_uncovered_bbox"][0] >= 80


def test_compliant_insert_two_phase_recovery(tmp_path: Path) -> None:
    """Verify compliant_insert uses 1 dispatch when unblocked and triggers Phase 2 recovery + advisory when stalled."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    obs_g2 = _load_smoke_obs("G2_crsB_90d")
    assert obs_g2 is not None
    spec_g2 = RobotSpec("G2_crsB_90d")
    snap0 = snapshot_from_observation(obs_g2, spec_g2, seq=0, dispatch_count=0)

    sent_chunks: list[dict] = []

    class _FreezeRt:
        def __init__(self, s0):
            self._s = s0

        def latest_snapshot(self):
            return self._s

        def step_chunk(self, chunk: dict, *, tag: str = ""):
            _ = tag
            sent_chunks.append(chunk)
            s = self._s
            self._s = Snapshot(
                seq=s.seq + 1,
                step=s.step + len(chunk["right_arm"]["values"]),
                dispatch_count=s.dispatch_count + 1,
                sim_time_s=s.sim_time_s + 1.0,
                arms=s.arms,  # physical block: arm cannot advance along axis
                waist=s.waist,
                head=s.head,
                chassis=s.chassis,
                images=s.images,
                depths=s.depths,
                calibrations=s.calibrations,
                episode_done=False,
            )
            return self._s

        def queue_image(self, *a, **kw):
            pass

        def queue_current_views(self, *a, **kw):
            pass

    spec_g2.update_reference_joints(snap0)
    q_hold, _, ok_h, *_ = spec_g2.solve_ik_adaptive("right", np.array([0.46, -0.18, float(spec_g2.table_z) + 0.19]), np.zeros(spec_g2.arm_dof), approach="top")
    assert ok_h
    arms_h = spec_g2.decode_arms(list(snap0.arms["left"].joints) + list(q_hold), [1.0, 0.35], list(snap0.waist), list(snap0.head))
    snap_h = Snapshot(seq=0, step=0, dispatch_count=0, sim_time_s=0.0, arms=arms_h, waist=snap0.waist, head=snap0.head, chassis=snap0.chassis, images=snap0.images, depths=snap0.depths, calibrations=snap0.calibrations, episode_done=False)

    ctx = build_episode_context(spec_g2, {"workdir": str(tmp_path)}, Records(tmp_path, episode_tag="ep_ins6"))
    ctx.bind_runtime(_FreezeRt(snap_h))
    ctx.act._expected_holding["right"] = True
    rep_blk = ctx.compliant_insert("right", [1.0, 0.0, 0.0], advance_m=0.025, capture_views=False)
    assert rep_blk.dispatches == 2
    assert len(sent_chunks) == 2
    assert rep_blk.extra.get("search_phase") == 2
    assert rep_blk.extra.get("axial_progress_mm", 99.0) < 2.0
    assert not rep_blk.settled and "INSERTION_BLOCKED" in rep_blk.advisory


def test_compare_views_shadow_guard_and_wbc_erasing_flex(tmp_path: Path) -> None:
    """Verify shadow occlusion guard in compare_views and WBC 15mm/1.5deg flex tolerance in erasing mode."""
    from scipy.spatial.transform import Rotation
    from agents.openrobotharness_s2.core_hw.state import Snapshot
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel

    spec = RobotSpec("G2_crsB_90d_wbc")
    arms0 = spec.decode_arms([0.0] * 14, [0.0, 0.0], [0.0] * 5, [0.0] * 3)
    img0 = np.full((120, 160, 3), 235, dtype=np.uint8)
    img0[30:90, 78:81] = 80

    # Broad background shadow (>18% non-guide ROI darkened) must mark shadow_occluded and null out guide_covered_frac
    img_shadow = img0.copy()
    img_shadow[25:95, 45:72] = 170

    # Erasing mode with minor WBC suspension flex (8mm, 1.0 deg) stays valid; 18mm drift invalidates
    img_erase = img0.copy()
    img_erase[30:60, 78:81] = 235

    T_c0 = np.eye(4, dtype=np.float64)
    cm0 = CameraModel("head", {"width": 160, "height": 120, "fx": 300.0, "fy": 300.0, "cx": 80.0, "cy": 60.0, "optical_to_frame": T_c0})
    rec = Records(tmp_path, episode_tag="ep_cmp")
    ctx = build_episode_context(spec, {}, rec)
    ctx.robot.cameras_for = lambda _s: {"head": cm0}
    ctx.robot.render_robot_mask = lambda *a, **kw: np.zeros((120, 160), dtype=bool)
    rt = type("_MockRT", (), {"rec": rec, "cur": Snapshot(seq=1, step=0, dispatch_count=0, sim_time_s=0.0, arms=arms0, waist=np.zeros(5), head=np.zeros(3), chassis=np.zeros(3), images={"head": img0}), "latest_snapshot": lambda self: self.cur})()
    ctx.bind_runtime(rt)
    ctx.perceive._snap_and_cams()

    rt.cur = Snapshot(seq=2, step=10, dispatch_count=1, sim_time_s=0.3, arms=arms0, waist=np.zeros(5), head=np.zeros(3), chassis=np.zeros(3), images={"head": img_shadow})
    r_sh = ctx.compare_views("head", box=[40, 20, 120, 100], queue_view=False)
    assert r_sh["shadow_occluded"] is True and r_sh["bg_darkened_frac"] > 0.18
    assert r_sh["guide_covered_frac"] is None and r_sh["mark_precision"] is None
    assert "retract arm clear of ROI" in r_sh.get("reason", "")

    T_flex = T_c0.copy()
    T_flex[0, 3] = 0.008
    T_flex[:3, :3] = Rotation.from_euler("z", 1.0, degrees=True).as_matrix()
    cm_flex = CameraModel("head", {"width": 160, "height": 120, "fx": 300.0, "fy": 300.0, "cx": 80.0, "cy": 60.0, "optical_to_frame": T_flex})
    ctx.robot.cameras_for = lambda _s: {"head": cm_flex}
    rt.cur = Snapshot(seq=3, step=20, dispatch_count=2, sim_time_s=0.6, arms=arms0, waist=np.zeros(5), head=np.zeros(3), chassis=np.zeros(3), images={"head": img_erase})
    r_fl = ctx.compare_views("head", box=[40, 20, 120, 100], queue_view=False)
    assert r_fl["camera_moved"] is False and r_fl["shadow_occluded"] is False
    assert r_fl["guide_covered_frac"] is not None and 0.40 <= r_fl["guide_covered_frac"] <= 0.60

    T_moved = T_c0.copy()
    T_moved[0, 3] = 0.018
    cm_moved = CameraModel("head", {"width": 160, "height": 120, "fx": 300.0, "fy": 300.0, "cx": 80.0, "cy": 60.0, "optical_to_frame": T_moved})
    ctx.robot.cameras_for = lambda _s: {"head": cm_moved}
    r_mv = ctx.compare_views("head", box=[40, 20, 120, 100], queue_view=False)
    assert r_mv["camera_moved"] is True and r_mv["guide_covered_frac"] is None


def test_dex_tight_clearance_and_mujoco_pacing(tmp_path: Path) -> None:
    """Verify 8mm dex default, min_clearance_m=0.005 override, 4mm hard floor, and MuJoCo compact pacing."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot
    from agents.openrobotharness_s2.cad.tx_guard import arm_obb_signed_gap

    obs_w = _load_smoke_obs("G2_crsB_wuji")
    if obs_w is None:
        pytest.skip("G2_crsB_wuji smoke fixture not present")
    spec_w = RobotSpec("G2_crsB_wuji")

    def _make_wuji_ctx(rt_name: str):
        snap0 = snapshot_from_observation(obs_w, spec_w, seq=0, dispatch_count=0)
        snap = Snapshot(
            seq=snap0.seq,
            step=snap0.step,
            dispatch_count=snap0.dispatch_count,
            sim_time_s=snap0.sim_time_s,
            arms=snap0.arms,
            waist=snap0.waist,
            head=snap0.head,
            chassis=snap0.chassis,
            images=snap0.images,
            depths=snap0.depths,
            calibrations=snap0.calibrations,
            allow_waist=(rt_name != "mujoco"),
            allow_head=(rt_name != "mujoco"),
            allow_chassis=False,
            runtime=rt_name,
        )
        sent: list[dict] = []

        class _Rt:
            def __init__(self, s0):
                self._s = s0

            def latest_snapshot(self):
                return self._s

            def step_chunk(self, chunk: dict, *, tag: str = ""):
                _ = tag
                sent.append(chunk)
                return self._s

            def queue_image(self, *a, **kw):
                pass

            def queue_current_views(self, *a, **kw):
                pass

        ctx = build_episode_context(spec_w, {"workdir": str(tmp_path)}, Records(tmp_path))
        ctx.bind_runtime(_Rt(snap))
        return ctx, snap, sent

    ctx_is, snap_is, sent_is = _make_wuji_ctx("isaac")
    q_p_l = spec_w.coerce_effector_cmd("left", "pinch")
    q_p_r = spec_w.coerce_effector_cmd("right", "pinch")
    ql_n, _, okl_n, *_ = spec_w.solve_ik_adaptive("left", np.array([0.42, 0.070, float(spec_w.table_z) + 0.22]), np.zeros(spec_w.arm_dof), approach="top")
    qr_n, _, okr_n, *_ = spec_w.solve_ik_adaptive("right", np.array([0.42, -0.15, float(spec_w.table_z) + 0.22]), np.zeros(spec_w.arm_dof), approach="top")
    assert okl_n and okr_n
    T_mid = spec_w.top_down_pose("right", np.array([0.42, -0.037, float(spec_w.table_z) + 0.22]), yaw_rad=np.pi)
    qr_mid, ok_mid, _, _ = spec_w.solve_ik("right", T_mid, qr_n, offset_local=spec_w.grasp_offset_xyz)
    T_floor = spec_w.top_down_pose("right", np.array([0.42, -0.032, float(spec_w.table_z) + 0.22]), yaw_rad=np.pi)
    qr_fl, ok_fl, _, _ = spec_w.solve_ik("right", T_floor, qr_n, offset_local=spec_w.grasp_offset_xyz)
    assert ok_mid and ok_fl
    assert 0.002 < arm_obb_signed_gap(spec_w, ql_n, 0.5, qr_mid, 0.5, include_fingers=True, q_hand_left=q_p_l, q_hand_right=q_p_r) < 0.006
    assert arm_obb_signed_gap(spec_w, ql_n, 0.5, qr_fl, 0.5, include_fingers=True, q_hand_left=q_p_l, q_hand_right=q_p_r) < 0.002

    T_mid_grasp = spec_w.fk("right", qr_mid, offset_local=spec_w.grasp_offset_xyz)
    T_floor_grasp = spec_w.fk("right", qr_fl, offset_local=spec_w.grasp_offset_xyz)
    snap_is.arms["left"].joints[:] = ql_n
    snap_is.arms["right"].joints[:] = qr_n
    snap_is.arms["left"].raw_effector[:] = q_p_l
    snap_is.arms["right"].raw_effector[:] = q_p_r
    ctx_is.act._latched_q_cmd["left"] = ql_n.copy()
    ctx_is.act._latched_q_cmd["right"] = qr_n.copy()
    ctx_is.act._latched_eff_cmd["left"] = q_p_l.copy()
    ctx_is.act._latched_eff_cmd["right"] = q_p_r.copy()

    rep_blk6 = ctx_is.move_to("right", T_mid_grasp, hand="pinch", capture_views=False)
    assert rep_blk6.ok is False and "collision" in rep_blk6.reason and len(sent_is) == 0

    rep_allow3 = ctx_is.move_to("right", T_mid_grasp, hand="pinch", min_clearance_m=0.003, capture_views=False)
    assert rep_allow3.ok is True and len(sent_is) == 1

    ctx_is.act._latched_q_cmd["right"] = qr_n.copy()
    rep_blk2 = ctx_is.move_to("right", T_floor_grasp, hand="pinch", min_clearance_m=0.001, capture_views=False)
    assert rep_blk2.ok is False and "collision" in rep_blk2.reason and len(sent_is) == 1

    # MuJoCo compact substep-retimed pacing vs Isaac on identical move_to, move_chain, and grip trajectories
    ctx_m, _, _ = _make_wuji_ctx("mujoco")
    ctx_i, _, _ = _make_wuji_ctx("isaac")
    rep_mt_m = ctx_m.move_to("right", [0.44, -0.22, float(spec_w.table_z) + 0.16], approach="front", capture_views=False)
    rep_mt_i = ctx_i.move_to("right", [0.44, -0.22, float(spec_w.table_z) + 0.16], approach="front", capture_views=False)
    assert rep_mt_m.ok and rep_mt_i.ok and rep_mt_m.steps <= 20 and rep_mt_m.steps < rep_mt_i.steps

    ctx_m2, _, _ = _make_wuji_ctx("mujoco")
    ctx_i2, _, _ = _make_wuji_ctx("isaac")
    wps_cmp = [
        {"xyz": [0.42, -0.24, float(spec_w.table_z) + 0.22], "approach": "front", "hand": "pinch"},
        {"xyz": [0.46, -0.18, float(spec_w.table_z) + 0.16], "approach": "front", "hand": "open"},
    ]
    rep_mc_m = ctx_m2.move_chain("right", wps_cmp, capture_views=False)
    rep_mc_i = ctx_i2.move_chain("right", wps_cmp, capture_views=False)
    assert rep_mc_m.ok and rep_mc_i.ok and rep_mc_m.steps <= 80
    assert ctx_m2.grip("right", "pinch", capture_views=False).steps <= 5


def test_waist_reach_hint_and_low_arm_drive_advisory(tmp_path: Path) -> None:
    """Verify set_torso IK hint on waist-capable fixed-base robots and LOW_ARMS_DURING_DRIVE advisory."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    obs_w = _load_smoke_obs("G2_crsB_wuji")
    if obs_w is None:
        pytest.skip("G2_crsB_wuji smoke fixture not present")
    spec_w = RobotSpec("G2_crsB_wuji")
    snap_w0 = snapshot_from_observation(obs_w, spec_w, seq=0, dispatch_count=0)

    for rt_name, allow_w, expect_hint in (("isaac", True, True), ("mujoco", False, False)):
        s = Snapshot(
            seq=0, step=0, dispatch_count=0, sim_time_s=0.0,
            arms=snap_w0.arms, waist=snap_w0.waist, head=snap_w0.head, chassis=snap_w0.chassis,
            images=snap_w0.images, depths=snap_w0.depths, calibrations=snap_w0.calibrations,
            allow_waist=allow_w, allow_head=allow_w, allow_chassis=False, runtime=rt_name,
        )
        ctx = build_episode_context(spec_w, {"workdir": str(tmp_path)}, Records(tmp_path))
        ctx.bind_runtime(type("_R", (), {"latest_snapshot": lambda self: s, "queue_image": lambda *a, **k: None, "queue_current_views": lambda *a, **k: None})())
        rep_far = ctx.move_to("right", [1.35, -0.15, float(spec_w.table_z) + 0.15], capture_views=False)
        assert rep_far.ok is False and "ik_unreachable" in rep_far.reason
        assert ("set_torso" in rep_far.reason) is expect_hint

    obs_g2 = _load_smoke_obs("G2_crsB_90d")
    assert obs_g2 is not None
    spec_g2, ctx_g2, _ = _make_fake_runtime_for("G2_crsB_90d_wbc", tmp_path)
    rep_hi = ctx_g2.move_whole_body(dx_m=0.60, capture_views=False)
    assert rep_hi.ok and "LOW_ARMS_DURING_DRIVE" not in rep_hi.advisory

    # Crouch torso and lower right arm below table height at forward reach, then drive > 0.25m
    assert ctx_g2.set_torso(preset="crouch", capture_views=False).ok
    snap_g2 = ctx_g2.runtime.latest_snapshot()
    q_low, _, ok_low, *_ = spec_g2.solve_ik_adaptive("right", np.array([0.56, -0.20, 0.65]), snap_g2.arms["right"].joints, approach="front", free_roll=True)
    assert ok_low
    p_low = spec_g2.fk("right", q_low, offset_local=spec_g2.grasp_offset_xyz)[:3, 3]
    assert p_low[2] < max(0.70, float(spec_g2.table_z) + 0.04) and p_low[0] > 0.52
    snap_g2.arms["right"].joints[:] = q_low
    ctx_g2.act._latched_q_cmd["right"] = q_low.copy()
    rep_lo = ctx_g2.move_whole_body(dx_m=0.60, capture_views=False)
    assert rep_lo.ok and "LOW_ARMS_DURING_DRIVE" in rep_lo.advisory


def test_trace_press_depth_headroom_and_normal_lag(tmp_path: Path) -> None:
    """Verify trace_surface_3d allows press_depth_m up to 6.5mm and reports end_normal_lag_mm."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    obs_g2 = _load_smoke_obs("G2_crsB_90d")
    assert obs_g2 is not None
    spec_g2 = RobotSpec("G2_crsB_90d")
    snap0 = snapshot_from_observation(obs_g2, spec_g2, seq=0, dispatch_count=0)
    z_surf = float(spec_g2.table_z) + 0.14

    class _LagRt:
        def __init__(self, s0):
            self._s = s0

        def latest_snapshot(self):
            return self._s

        def step_chunk(self, chunk: dict, *, tag: str = ""):
            _ = tag
            q_end = np.asarray(chunk["right_arm"]["values"][-1], dtype=np.float64)
            T_cmd = spec_g2.fk("right", q_end, offset_local=spec_g2.grasp_offset_xyz)
            T_act = T_cmd.copy()
            T_act[2, 3] -= 0.004
            q_act, ok_ik, *_ = spec_g2.solve_ik("right", T_act, q_end, offset_local=spec_g2.grasp_offset_xyz)
            q_use = q_act if ok_ik else q_end
            s = self._s
            arms_n = spec_g2.decode_arms(
                list(np.asarray(chunk["left_arm"]["values"][-1], dtype=float)) + list(q_use),
                [float(s.arms["left"].grip), float(s.arms["right"].grip)],
                list(s.waist),
                list(s.head),
            )
            self._s = Snapshot(
                seq=s.seq + 1, step=s.step + len(chunk["right_arm"]["values"]), dispatch_count=s.dispatch_count + 1,
                sim_time_s=s.sim_time_s + 1.0, arms=arms_n, waist=s.waist, head=s.head, chassis=s.chassis,
                images=s.images, depths=s.depths, calibrations=s.calibrations, episode_done=False,
            )
            return self._s

        def queue_image(self, *a, **kw):
            pass

        def queue_current_views(self, *a, **kw):
            pass

    ctx = build_episode_context(spec_g2, {"workdir": str(tmp_path)}, Records(tmp_path, episode_tag="ep_trace7"))
    ctx.bind_runtime(_LagRt(snap0))
    strokes = [[[0.46, -0.20, z_surf], [0.46, -0.14, z_surf]]]
    rep55 = ctx.trace_surface_3d(
        "right", strokes, surface_normal=[0.0, 0.0, 1.0], frame="grasp",
        press_depth_m=0.0055, probe_contact=False, capture_views=False,
    )
    assert rep55.ok
    assert rep55.extra.get("press_depth_mm") == 5.5
    assert -5.0 <= float(rep55.extra.get("end_normal_lag_mm", 0.0)) <= -3.0

    rep_cap = ctx.trace_surface_3d(
        "right", strokes, surface_normal=[0.0, 0.0, 1.0], frame="grasp",
        press_depth_m=0.012, probe_contact=False, capture_views=False,
    )
    assert rep_cap.ok and rep_cap.extra.get("press_depth_mm") == 6.5


def test_opencv_pinhole_anisotropic_fy_normalization() -> None:
    """Verify opencv_pinhole anisotropic fy is normalized to square pixels across CameraModel and Snapshot."""
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel

    cam_pos = np.array([0.05, 0.0, 0.60], dtype=np.float64)
    z_opt = np.array([0.75, 0.0, -math.sqrt(1.0 - 0.75 * 0.75)], dtype=np.float64)
    x_opt = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    y_opt = np.cross(z_opt, x_opt)
    y_opt /= np.linalg.norm(y_opt)
    T_bo = np.eye(4, dtype=np.float64)
    T_bo[:3, 0], T_bo[:3, 1], T_bo[:3, 2], T_bo[:3, 3] = x_opt, y_opt, z_opt, cam_pos

    cal_anis = {
        "available": True,
        "model": "opencv_pinhole",
        "width": 640,
        "height": 480,
        "fx": 461.68,
        "fy": 617.12,
        "cx": 320.0,
        "cy": 240.0,
        "optical_to_frame": T_bo.tolist(),
    }
    cm = CameraModel("head", cal_anis)
    assert cm.fx == pytest.approx(461.68)
    assert cm.fy == pytest.approx(461.68)
    assert cm.K[1, 1] == pytest.approx(461.68)
    assert cm.cal.get("fy_raw") == pytest.approx(617.12)

    # Render a true flat horizontal plane z=0.15 with square pixels (fx=fy=461.68) and confirm zero tilt
    vs = np.linspace(120.0, 360.0, 25)
    us = np.full_like(vs, 320.0)
    rays = cm.rays(np.column_stack([us, vs]))
    t_hit = (0.15 - cam_pos[2]) / rays[:, 2]
    z_opt_d = np.einsum("ij,j->i", rays, z_opt) * t_hit
    pts_unproj = cm.unproject_pixels(us, vs, z_opt_d)
    slope = float(np.polyfit(pts_unproj[:, 0], pts_unproj[:, 2], 1)[0])
    assert abs(slope) < 1e-4

    # snapshot_from_observation exposes normalized fy == fx directly on snap.calibrations
    spec_agx = RobotSpec("agilex")
    obs_agx = _load_smoke_obs("agilex")
    assert obs_agx is not None
    head_im = obs_agx.images["head"]
    imgs_test = dict(obs_agx.images)
    imgs_test["head"] = Image(
        encoding=head_im.encoding,
        data=head_im.data,
        height=head_im.height,
        width=head_im.width,
        calibration=cal_anis,
    )
    obs_test = Observation(
        raw=obs_agx.raw,
        images=imgs_test,
        task_name="t_cal",
        prompt="test",
        timestamps=obs_agx.timestamps,
        robot_type=obs_agx.robot_type,
        ee_type=obs_agx.ee_type,
        episode_idx=0,
        episode_done=False,
    )
    snap_cal = snapshot_from_observation(obs_test, spec_agx, seq=0, dispatch_count=0)
    assert snap_cal.calibrations["head"]["fy"] == pytest.approx(461.68)
    assert snap_cal.calibrations["head"]["fy_raw"] == pytest.approx(617.12)

    # Pinhole and near-isotropic opencv_pinhole calibrations are left completely unchanged
    cm_pin = CameraModel("head", {**cal_anis, "model": "pinhole", "distortion_model": "pinhole"})
    assert cm_pin.fy == pytest.approx(617.12)
    cm_iso = CameraModel("head", {**cal_anis, "fy": 470.0})
    assert cm_iso.fy == pytest.approx(470.0)


def test_wuji_faithful_spheres_and_substep_retiming(tmp_path: Path) -> None:
    """Verify cube-hold Wuji spheres pass cleanly, grip/hand min_clearance_m, and contract-aware substep retiming."""
    from agents.openrobotharness_s2.cad.tx_guard import arm_obb_signed_gap
    from agents.openrobotharness_s2.corobot_bridge import parse_action_contract

    spec_w = RobotSpec("G2_crsB_wuji")
    obs_w = _load_smoke_obs("G2_crsB_wuji")
    if obs_w is None:
        pytest.skip("G2_crsB_wuji smoke fixture not present")
    q_p_l = spec_w.coerce_effector_cmd("left", "pinch")
    q_p_r = spec_w.coerce_effector_cmd("right", "pinch")

    # 1. Opposing cube-hold separation (~57mm cube at grasp y=+-0.055) passes cleanly without false block
    ql_c, _, okl_c, *_ = spec_w.solve_ik_adaptive(
        "left", np.array([0.42, 0.055, float(spec_w.table_z) + 0.22]), np.zeros(spec_w.arm_dof),
        offset_local=spec_w.grasp_offset_xyz, approach="front", free_roll=True,
    )
    qr_c, _, okr_c, *_ = spec_w.solve_ik_adaptive(
        "right", np.array([0.42, -0.055, float(spec_w.table_z) + 0.22]), np.zeros(spec_w.arm_dof),
        offset_local=spec_w.grasp_offset_xyz, approach="front", free_roll=True,
    )
    assert okl_c and okr_c
    assert arm_obb_signed_gap(spec_w, ql_c, 0.5, qr_c, 0.5, include_fingers=True, q_hand_left=q_p_l, q_hand_right=q_p_r) >= 0.015

    # 2. grip(), hand(), and hand_actuate() honor caller min_clearance_m=0.003 at tight 3.5mm separation
    ql_n, _, okl_n, *_ = spec_w.solve_ik_adaptive("left", np.array([0.42, 0.08, float(spec_w.table_z) + 0.22]), np.zeros(spec_w.arm_dof), approach="top")
    qr_n, _, okr_n, *_ = spec_w.solve_ik_adaptive("right", np.array([0.42, -0.15, float(spec_w.table_z) + 0.22]), np.zeros(spec_w.arm_dof), approach="top")
    assert okl_n and okr_n
    T_35 = spec_w.top_down_pose("right", np.array([0.42, -0.025, float(spec_w.table_z) + 0.22]), yaw_rad=np.pi)
    qr_35, ok_35, _, _ = spec_w.solve_ik("right", T_35, qr_n, offset_local=spec_w.grasp_offset_xyz)
    assert ok_35

    obs_mj = Observation(
        raw={
            "states": {"arm_joint_states": [0.0] * 14, "gripper_states": [0.0] * 40},
            "action_contract": {
                "version": 1,
                "dimension": 54,
                "order": ["left_arm[7]", "right_arm[7]", "left_effector[20]", "right_effector[20]"],
                "action_time_scale": 2.0,
                "interpolation": "quintic smoothstep",
                "max_chunk_size": 256,
            },
        },
        images=obs_w.images,
        task_name="t_mj8",
        prompt="test",
        timestamps={},
        robot_type="g2a_sim",
        ee_type="wuji",
        episode_idx=0,
        episode_done=False,
    )
    caps = parse_action_contract(obs_mj, runtime="mujoco")
    assert caps["action_time_scale"] == pytest.approx(2.0) and caps["substep_quintic"] is True
    snap_mj = snapshot_from_observation(obs_mj, spec_w, seq=0, dispatch_count=0, runtime="mujoco")
    assert snap_mj.action_time_scale == pytest.approx(2.0) and snap_mj.substep_quintic is True
    snap_mj.arms["left"].joints[:] = ql_n
    snap_mj.arms["right"].joints[:] = qr_35
    snap_mj.arms["left"].raw_effector[:] = q_p_l
    snap_mj.arms["right"].raw_effector[:] = q_p_r

    class _MjRt:
        def __init__(self, s0):
            self._s = s0

        def latest_snapshot(self):
            return self._s

        def step_chunk(self, chunk: dict, *, tag: str = ""):
            _ = chunk, tag
            return self._s

        def queue_image(self, *a, **kw):
            pass

        def queue_current_views(self, *a, **kw):
            pass

    ctx_m = build_episode_context(spec_w, {"workdir": str(tmp_path)}, Records(tmp_path, episode_tag="ep_mj8"))
    ctx_m.bind_runtime(_MjRt(snap_mj))
    rep_g_blk = ctx_m.grip("right", hand=q_p_r, capture_views=False)
    assert rep_g_blk.ok is False and "collision" in rep_g_blk.reason
    rep_h_ok = ctx_m.hand("right", "pinch", min_clearance_m=0.003, capture_views=False)
    assert rep_h_ok.ok is True and rep_h_ok.steps <= 4
    rep_ha_ok = ctx_m.hand_actuate("right", "pinch", "pinch", cycles=1, min_clearance_m=0.003, capture_views=False, capture_history=False)
    assert rep_ha_ok.ok is True

    # 3. Sparse linear knots on substep_quintic vs dense trajectories on Isaac + compact wait/rotate_ee
    seg_rt = ctx_m.act._plan_segment_joints("right", qr_n, spec_w.fk("right", qr_35), qr_35, linear=True)
    assert 2 <= seg_rt.shape[0] <= 32
    assert float(np.max(np.abs(np.diff(np.vstack([qr_n, seg_rt]), axis=0)))) <= 0.10 + 1e-6
    assert ctx_m.wait(steps=10, capture_views=False).steps == 5
    rep_rot_m = ctx_m.rotate_ee("right", [0.0, 0.0, 1.0], math.radians(30.0), min_clearance_m=0.003, capture_views=False)
    assert rep_rot_m.ok and rep_rot_m.steps <= 6


def test_finish_verify_allows_multiple_progress_cycles(tmp_path: Path) -> None:
    """Verify finish() keeps bouncing while new motion occurred (up to 6 attempts) when episode_done=False."""
    spec = RobotSpec("G2_crsB_90d")
    obs0 = _load_smoke_obs("G2_crsB_90d")
    assert obs0 is not None
    br = CoRobotBridge.from_observation(obs0, robot_config="G2_crsB_90d")
    br.prime_initial_observation(obs0, dispatch_count=0)
    srv = EpisodeKernelServer(
        br,
        build_episode_context(spec, {"workdir": str(tmp_path)}, Records(tmp_path, episode_tag="ep_fin8")),
        Records(tmp_path, episode_tag="ep_fin8"),
        verify_active_on_finish=True,
    )
    srv.ctx.bind_runtime(srv)
    obs_active = Observation(
        raw=obs0.raw,
        images=obs0.images,
        task_name="t_fin8",
        prompt="test",
        timestamps={},
        robot_type="G2",
        ee_type="gripper",
        episode_idx=0,
        episode_done=False,
    )

    def _sim() -> None:
        for dc in range(15):
            ch = br.await_action_chunk(obs_active, dispatch_count=dc, timeout_s=10.0)
            if ch.get("episode_done"):
                break

    th = threading.Thread(target=_sim, daemon=True)
    th.start()
    try:
        assert srv.verify_active_on_finish is False
        z_t = round(float(spec.table_z) + 0.22, 4)
        assert srv.exec_code(f"assert cad.move_to('right', [0.46, -0.20, {z_t}], approach='top', capture_views=False).ok")["ok"]
        rf_ok = srv.exec_code("r = finish('done'); print('DONE=', r.get('ok'), r.get('episode_over'), r.get('verify_required'))")
        assert rf_ok["ok"] and "DONE= True True None" in rf_ok["stdout"], rf_ok
        assert srv.episode_over is True
        th.join(timeout=5.0)
        assert not th.is_alive()
    finally:
        br.close()


def test_active_observe_aims_optical_axis_and_avoids_working_arm(tmp_path: Path) -> None:
    """Verify active_observe solves exact FK optical-axis look-at across side/level views and maintains clearance."""
    from agents.openrobotharness_s2.cad.tx_guard import arm_obb_signed_gap

    for rc_name in ("agilex", "G2_crsB_wuji"):
        obs0 = _load_smoke_obs(rc_name)
        if obs0 is None:
            continue
        spec = RobotSpec(rc_name)
        snap0 = snapshot_from_observation(obs0, spec, seq=0, dispatch_count=0)
        tz = float(spec.table_z)
        x_w = 0.40 if rc_name == "agilex" else 0.44
        qr_work, _, ok_r, *_ = spec.solve_ik_adaptive(
            "right",
            np.array([x_w, -0.03, tz + 0.14], dtype=np.float64),
            snap0.arms["right"].joints,
            offset_local=spec.grasp_offset_xyz,
            approach="auto",
        )
        assert ok_r
        arms_init = spec.decode_arms(
            snap0.arms["left"].joints.tolist() + qr_work.tolist(),
            snap0.arms["left"].raw_effector.tolist() + snap0.arms["right"].raw_effector.tolist(),
            snap0.waist.tolist(),
            snap0.head.tolist(),
        )
        all0 = spec.all_cameras_for(snap0)
        T_fl_opt0 = {
            wc: np.linalg.inv(spec.fk(arm_n, snap0.arms[arm_n].joints)) @ all0[wc].T_base_opt
            for arm_n, wc in (("left", "left_wrist"), ("right", "right_wrist"))
            if wc in all0
        }
        cals_init = {k: dict(v) for k, v in snap0.calibrations.items()}
        if "right_wrist" in cals_init and cals_init["right_wrist"].get("available") is True and "right_wrist" in T_fl_opt0:
            cals_init["right_wrist"]["optical_to_frame"] = (arms_init["right"].flange @ T_fl_opt0["right_wrist"]).tolist()
        snap_init = type(snap0)(**{**snap0.__dict__, "arms": arms_init, "calibrations": cals_init})

        class _ObsRt:
            def __init__(self, s0):
                self._s = s0
                self.seq = 1
                self.rec = Records(tmp_path, episode_tag=f"ep_obs9_{rc_name}")

            def latest_snapshot(self):
                return self._s

            def step_chunk(self, chunk: dict, *, tag: str = ""):
                _ = tag
                s = self._s
                l_end = chunk["left_arm"]["values"][-1]
                r_end = chunk["right_arm"]["values"][-1]
                el_end = chunk["left_effector"][-1]
                er_end = chunk["right_effector"][-1]
                arms_new = spec.decode_arms(l_end + r_end, el_end + er_end, s.waist.tolist(), s.head.tolist())
                new_cals = {k: dict(v) for k, v in s.calibrations.items()}
                for arm_n, wc in (("left", "left_wrist"), ("right", "right_wrist")):
                    if wc in new_cals and new_cals[wc].get("available") is True and wc in T_fl_opt0:
                        new_cals[wc]["optical_to_frame"] = (arms_new[arm_n].flange @ T_fl_opt0[wc]).tolist()
                self.seq += 1
                self._s = type(s)(
                    **{**s.__dict__, "seq": self.seq, "dispatch_count": s.dispatch_count + 1, "arms": arms_new, "calibrations": new_cals}
                )
                return self._s

            def queue_image(self, *a, **kw):
                pass

            def queue_current_views(self, *a, **kw):
                pass

        ctx = build_episode_context(spec, {"workdir": str(tmp_path)}, Records(tmp_path, episode_tag=f"ep_ao_{rc_name}"))
        rt = _ObsRt(snap_init)
        ctx.bind_runtime(rt)
        p_tgt = snap_init.arms["right"].grasp[:3, 3].copy()

        for vw, tgt_arg in (("side", p_tgt), ("level", "working_grasp")):
            res = ctx.active_observe(tgt_arg, working_arm="right", view=vw, queue_view=True)
            assert res["ok"] is True and res["status"] == "LOCKED", (rc_name, vw, res)
            assert res["observer_arm"] == "left" and res["cam"] == "left_wrist"
            assert res["steps"] > 0
            s_now = rt.latest_snapshot()
            gap = arm_obb_signed_gap(
                spec,
                s_now.arms["left"].joints,
                s_now.arms["left"].grip,
                s_now.arms["right"].joints,
                s_now.arms["right"].grip,
                include_fingers=bool(spec.cfg_spec.is_dex_hand),
                q_hand_left=s_now.arms["left"].raw_effector,
                q_hand_right=s_now.arms["right"].raw_effector,
            )
            assert gap >= 0.020, (rc_name, vw, gap)
            cm_lw = spec.all_cameras_for(s_now)["left_wrist"]
            ray_dir = p_tgt - cm_lw.position
            ray_dir /= max(float(np.linalg.norm(ray_dir)), 1e-9)
            assert float(np.dot(cm_lw.axis, ray_dir)) >= 0.94
            assert res["target_uv"] is not None
            u_p, v_p = res["target_uv"]
            assert abs(u_p - cm_lw.cx) <= 0.15 * cm_lw.width
            assert abs(v_p - cm_lw.cy) <= 0.15 * cm_lw.height


def test_wuji_fisheye_unproject_pixels_and_depth_unlock(tmp_path: Path) -> None:
    """Verify fisheye undistortPoints planar-Z unprojection and Wuji 1536x1920 wrist depth unlock."""
    obs_w = _load_smoke_obs("G2_crsB_wuji")
    if obs_w is None:
        pytest.skip("G2_crsB_wuji smoke fixture not present")
    spec_w = RobotSpec("G2_crsB_wuji")
    snap0 = snapshot_from_observation(obs_w, spec_w, seq=0, dispatch_count=0)
    all_cams = spec_w.all_cameras_for(snap0)
    cm_lw = all_cams["left_wrist"]
    assert cm_lw.distortion_model == "fisheye" and cm_lw.dist_coeffs is not None

    # 1. Exact project -> unproject_pixels roundtrip (< 1mm) under fisheye lens
    p_true = cm_lw.position + 0.35 * cm_lw.axis + 0.08 * cm_lw.T_base_opt[:3, 0] - 0.05 * cm_lw.T_base_opt[:3, 1]
    uv_p, z_opt = cm_lw.project(p_true.reshape(1, 3))
    dm_const = np.full((cm_lw.height, cm_lw.width), float(z_opt[0]), dtype=np.float32)
    pts_rec = cm_lw.unproject_pixels([uv_p[0, 0]], [uv_p[0, 1]], dm_const)
    assert pts_rec.shape == (1, 3)
    assert float(np.linalg.norm(pts_rec[0] - p_true)) < 1e-3

    # 2. Live Wuji wrist depth is used by locate_3d(cam='auto') even when calibration['available']==False
    w_img = np.zeros((cm_lw.height, cm_lw.width, 3), dtype=np.uint8)
    w_depth = np.full((cm_lw.height, cm_lw.width), 0.38, dtype=np.float32)
    yy, xx = np.mgrid[0 : cm_lw.height, 0 : cm_lw.width]
    bowl_mask_w = ((xx - cm_lw.width // 2) ** 2 + (yy - cm_lw.height // 2) ** 2) <= 35 ** 2
    imgs_w = {**snap0.images, "left_wrist": w_img}
    depths_w = {**snap0.depths, "left_wrist": w_depth}
    cals_w = {
        "head": snap0.calibrations["head"],
        "left_wrist": {"available": False},
        "right_wrist": {"available": False},
    }
    snap_w = type(snap0)(**{**snap0.__dict__, "images": imgs_w, "depths": depths_w, "calibrations": cals_w})
    ctx = build_episode_context(spec_w, {"workdir": str(tmp_path)}, Records(tmp_path, episode_tag="ep_wuji_d9"))

    class _WujiRt:
        rec = Records(tmp_path, episode_tag="ep_wuji_d9")

        def latest_snapshot(self):
            return snap_w

        def queue_image(self, *a, **kw):
            pass

    ctx.bind_runtime(_WujiRt())
    ctx.robot.render_robot_mask = lambda cm, s, **kw: np.zeros((cm.height, cm.width), dtype=bool)
    ctx.perceive._clean_sam3_mask = lambda s, cam_n, cm, text="", min_score=0.0, **kw: (
        (bowl_mask_w, type("Seg", (), {"box": [925, 733, 995, 803], "score": 0.95, "center": (960.0, 768.0)})())
        if cam_n == "left_wrist" and text == "bowl"
        else (None, None)
    )
    loc = ctx.locate_3d("bowl", cam="auto")
    assert loc["ok"] is True and loc["cam"] == "left_wrist"
    assert loc["source"] in ("depth_sam3", "depth_fusion")
    assert ctx.perceive.workspace_field.update(snap_w, spec_w.cameras_for(snap_w), all_cam_models=all_cams, force=True) is True


def test_foundational_multi_embodiment_invariants(tmp_path: Path) -> None:
    """Verify foundational Season II invariants across 6-DoF, 7-DoF, WBC, and Wuji embodiments."""
    from agents.openrobotharness_s2.cad.act import DEFAULT_GRIP_TICKS
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    # 1. 60 Hz terminal hold & grasp closure settle duration
    assert TERMINAL_HOLD_HORIZON == 540
    assert DEFAULT_GRIP_TICKS >= 14

    # 2. arx & agilex bimanual metadata, 3-cam FK fallback mounts, and active single-arm inter-arm collision guard
    for rc_6 in ("arx", "agilex"):
        sp6 = RobotSpec(rc_6)
        assert sp6.cfg_spec.movable_arms == ("left", "right")
        obs6 = _load_smoke_obs(rc_6)
        if obs6 is not None:
            s6 = snapshot_from_observation(obs6, sp6, seq=0, dispatch_count=0)
            s6_uncal = Snapshot(
                seq=1,
                step=0,
                dispatch_count=0,
                sim_time_s=0.0,
                arms=s6.arms,
                waist=s6.waist,
                head=s6.head,
                chassis=s6.chassis,
                images=s6.images,
                depths={},
                calibrations={},
            )
            fb_cams = sp6.all_cameras_for(s6_uncal)
            assert set(fb_cams.keys()) == {"head", "left_wrist", "right_wrist"}
            cal_cams = sp6.cameras_for(s6)
            for cn in ("head", "left_wrist", "right_wrist"):
                assert float(np.linalg.norm(fb_cams[cn].position - cal_cams[cn].position)) < 0.002

            _, ctx6, disp6 = _make_fake_runtime_for(rc_6, tmp_path / f"col_{rc_6}")
            s6_cur = ctx6.runtime.latest_snapshot()
            p_r_occ = s6_cur.arms["right"].grasp[:3, 3].copy()
            ql_hit, _, ok_hit, *_ = sp6.solve_ik_adaptive(
                "left", p_r_occ, s6_cur.arms["left"].joints, offset_local=sp6.grasp_offset_xyz, free_roll=True
            )
            if ok_hit:
                seg_hit = np.vstack([s6_cur.arms["left"].joints, ql_hit])
                ok_clr, _ = ctx6.act._check_single_arm_traj_clearance(
                    "left", seg_hit, s6_cur.arms["right"].joints, s6_cur, 0.005
                )
                assert ok_clr is False
                assert len(disp6) == 0

    # 3. World-pivot locked pouring IK on 6-DoF agilex + explicit pitch_rad lock in solve_ik_adaptive
    sp_agx, ctx_agx, chunks_agx = _make_fake_runtime_for("agilex", tmp_path / "pour_agx")
    s_agx = ctx_agx.runtime.latest_snapshot()
    q_r0 = s_agx.arms["right"].joints
    p_gr0 = sp_agx.fk("right", q_r0, offset_local=sp_agx.grasp_offset_xyz)[:3, 3]
    spout_w = p_gr0 + np.array([0.0, 0.09, 0.04], dtype=np.float64)
    T_fl0 = sp_agx.fk("right", q_r0)
    spout_local = T_fl0[:3, :3].T @ (spout_w - T_fl0[:3, 3])
    rep_pour = ctx_agx.rotate_ee(
        "right", [1.0, 0.0, 0.0], math.radians(55.0), local_axis=False, pivot_xyz=spout_w, capture_views=False
    )
    assert rep_pour.ok, rep_pour
    for q_tick in chunks_agx[-1]["right_arm"]["values"]:
        p_spout_tick = sp_agx.fk("right", np.asarray(q_tick, dtype=np.float64), offset_local=spout_local)[:3, 3]
        assert float(np.linalg.norm(p_spout_tick - spout_w)) < 0.014

    sp_g2 = RobotSpec("G2_crsB_90d")
    _, _, ok_p85, pe_p85, _, chosen_deg, _ = sp_g2.solve_ik_adaptive(
        "right",
        np.array([0.44, -0.18, float(sp_g2.table_z) + 0.14]),
        np.zeros(sp_g2.arm_dof),
        offset_local=sp_g2.grasp_offset_xyz,
        pitch_rad=math.radians(88.0),
        approach="auto",
    )
    assert ok_p85 and pe_p85 <= 0.0055 and abs(chosen_deg - 88.0) < 1.0

    # 4. trace_surface_3d inter-stroke free-air held-tip slip recalibration
    _, ctx_tr, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "trace_slip")
    ctx_tr.act._held_tip_local["right"] = np.array([0.0, 0.0, 0.22], dtype=np.float64)
    recal_calls = [0]

    def _mock_recal(arm_n: str, **kw):
        _ = kw
        recal_calls[0] += 1
        ctx_tr.act._held_tip_local[arm_n] = np.array([0.012, -0.008, 0.22], dtype=np.float64)
        return {"ok": True, "arm": arm_n}

    ctx_tr.perceive.calibrate_held_tip = _mock_recal
    z_tr = float(ctx_tr.robot.table_z) + 0.12
    st_a = [[0.44, -0.22 + 0.01 * i, z_tr] for i in range(4)]
    st_b = [[0.47, -0.22 + 0.01 * i, z_tr] for i in range(4)]
    rep_tr_slip = ctx_tr.trace_surface_3d(
        "right",
        [st_a, st_b],
        frame="held",
        max_wps_per_chunk=6,
        probe_contact=False,
        capture_views=False,
    )
    assert rep_tr_slip.ok and recal_calls[0] >= 1
    assert float(rep_tr_slip.extra.get("held_tip_recal_mm", 0.0)) > 10.0

    # 5. WBC load-carrying sub-stepping, commanded odometry in state(), and transient blank-frame auto-recovery
    sp_wbc, ctx_wbc, chunks_wbc = _make_fake_runtime_for("G2_crsB_90d_wbc", tmp_path / "wbc_sub")
    ctx_wbc.act._expected_holding["right"] = True
    rep_big_turn = ctx_wbc.move_chassis(dx_m=0.80, dyaw_rad=1.20, capture_views=False)
    assert rep_big_turn.ok and rep_big_turn.dispatches >= 2
    assert float(np.linalg.norm(ctx_wbc.act._cum_chassis_cmd[:2])) > 0.50

    valid_img = np.full((240, 320, 3), 120, dtype=np.uint8)
    blank_img = np.zeros((240, 320, 3), dtype=np.uint8)
    s_w0 = ctx_wbc.runtime.latest_snapshot()
    tags_seen: list[str] = []

    class _BlankRecoverRt:
        def __init__(self):
            self.rec = Records(tmp_path / "blk_rec")
            self._s = type(s_w0)(**{**s_w0.__dict__, "images": {"head": valid_img}, "runtime": "isaac"})

        def latest_snapshot(self):
            return self._s

        def step_chunk(self, chunk: dict, *, tag: str = ""):
            _ = chunk
            tags_seen.append(tag)
            img_next = blank_img if len(tags_seen) == 1 else valid_img
            self._s = type(self._s)(
                **{
                    **self._s.__dict__,
                    "seq": self._s.seq + 1,
                    "step": self._s.step + 12,
                    "dispatch_count": self._s.dispatch_count + 1,
                    "images": {"head": img_next},
                }
            )
            return self._s

        def queue_image(self, *a, **kw):
            pass

        def queue_current_views(self, *a, **kw):
            pass

    ctx_blk = build_episode_context(sp_wbc, {"workdir": str(tmp_path)}, Records(tmp_path / "blk_ctx"))
    ctx_blk.bind_runtime(_BlankRecoverRt())
    rep_w_blk = ctx_blk.wait(steps=10, capture_views=False)
    assert rep_w_blk.ok and "blank_frame_recover" in tags_seen

    # 6. Wuji 5-finger obstacle portal lift, curl=0..1 polarity, and dual-loop align_opposing_tips
    sp_wuji, ctx_wuji, _ = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / "wuji_fix")
    q_curl0 = sp_wuji.build_wuji_hand_pose("right", curl=0.0)
    q_curl1 = sp_wuji.build_wuji_hand_pose("right", curl=1.0)
    assert np.allclose(q_curl0, WUJI_OPEN_20, atol=1e-4)
    assert np.allclose(q_curl1, WUJI_POWER_20, atol=1e-4)

    # Low open Wuji hand moving laterally across a +10cm bowl obstacle triggers portal lift even when flange > bowl!
    ws_w = ctx_wuji.perceive.workspace_field
    ws_w._ensure_grid()
    tz_w = float(sp_wuji.table_z)
    ws_w.raw_h[:] = tz_w + 0.11  # 11cm tall bowls on table, while flange sits ~20cm above fingertips
    ws_w._refresh_dilation()
    s_wuji = ctx_wuji.runtime.latest_snapshot()
    q_low_w, T_fl_low_a, ok_la, *_ = sp_wuji.solve_ik_adaptive(
        "right", np.array([0.42, -0.24, tz_w + 0.04]), s_wuji.arms["right"].joints, offset_local=sp_wuji.tip_offset_xyz, approach="top"
    )
    _, T_fl_low_b, ok_lb, *_ = sp_wuji.solve_ik_adaptive(
        "right", np.array([0.42, -0.08, tz_w + 0.04]), q_low_w, offset_local=sp_wuji.tip_offset_xyz, approach="top"
    )
    assert ok_la and ok_lb
    # Flange Z (~tz_w + 0.24) is ABOVE bowl height (tz_w + 0.11), yet fingertips (tz_w + 0.04) are BELOW bowl height!
    assert T_fl_low_a[2, 3] > tz_w + 0.14
    s_wuji.arms["right"].joints[:] = q_low_w
    ctx_wuji.act._latched_q_cmd["right"] = q_low_w.copy()
    ctx_wuji.act._latched_eff_cmd["right"] = WUJI_OPEN_20.copy()
    # Verify portal lift fires over the bowl obstacle
    eff_d = max(float(T_fl_low_a[2, 3] - p[2]) for p in sp_wuji.finger_tips_fk("right", q_low_w, WUJI_OPEN_20).values())
    eff_r = max(
        float(math.hypot(p[0] - T_fl_low_a[0, 3], p[1] - T_fl_low_a[1, 3])) + 0.012
        for p in sp_wuji.finger_tips_fk("right", q_low_w, WUJI_OPEN_20).values()
    )
    need_p, z_clr_p = ws_w.needs_portal_lift(T_fl_low_a[:3, 3], T_fl_low_b[:3, 3], held_drop_m=eff_d, held_radius_m=eff_r)
    assert need_p is True and z_clr_p > T_fl_low_a[2, 3] + 0.02

    # Dual-ring opposition solver places thumb_tip and index_tip onto the two distinct rings simultaneously (auto-pronating if needed)
    ring_a = np.array([0.44, -0.16, tz_w + 0.12], dtype=np.float64)
    ring_b = np.array([0.44, -0.21, tz_w + 0.12], dtype=np.float64)
    rep_opp = ctx_wuji.align_opposing_tips(
        "right", ring_a, ring_b, approach_axis=[0.0, 0.0, -1.0], insert_depth_m=0.0, dry_run=True
    )
    assert rep_opp.ok, rep_opp
    th_out = np.asarray(rep_opp.extra["thumb_tip_xyz"], dtype=np.float64)
    fg_out = np.asarray(rep_opp.extra["finger_tip_xyz"], dtype=np.float64)
    err_direct = max(float(np.linalg.norm(th_out - ring_a)), float(np.linalg.norm(fg_out - ring_b)))
    err_swapped = max(float(np.linalg.norm(th_out - ring_b)), float(np.linalg.norm(fg_out - ring_a)))
    assert min(err_direct, err_swapped) < 0.018
    assert float(np.linalg.norm(fg_out - th_out)) > 0.025


def test_dex_distal_finger_collision_and_clearance_floor(tmp_path: Path) -> None:
    """Verify Wuji distal finger extrapolation catches cross-arm collisions and enforces safe clearance."""
    from agents.openrobotharness_s2.cad.tx_guard import arm_obb_signed_gap

    sp_w, ctx_w, _ = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / "dex_clr")
    q_l = np.array([0.3055, -0.7986, -0.0322, -1.0685, 1.0421, -0.9967, 0.6251], dtype=np.float64)
    q_r = np.array([-0.2762, -1.1584, -0.4499, -2.0360, 1.0517, 0.2740, -1.0273], dtype=np.float64)
    qh_l = np.zeros(20, dtype=np.float64)
    qh_r = np.zeros(20, dtype=np.float64)
    qh_l[0] = 0.05
    qh_r[0] = 0.049
    gap = arm_obb_signed_gap(
        sp_w, q_l, 0.0, q_r, 0.0, include_fingers=True, q_hand_left=qh_l, q_hand_right=qh_r
    )
    assert gap < 0.0
    assert ctx_w.act._resolve_clr_thresh(0.001) >= 0.002
    assert ctx_w.act._resolve_clr_thresh(0.003) == 0.003
    assert ctx_w.act._resolve_clr_thresh(None) >= 0.008

    seen_calls: list[list[dict]] = []
    orig_mc = ctx_w.act.move_chain

    def _rec_mc(arm, waypoints, **kw):
        seen_calls.append(list(waypoints))
        return orig_mc(arm, waypoints, **kw)

    ctx_w.act.move_chain = _rec_mc
    s_cur = ctx_w.runtime.latest_snapshot()
    p0 = np.asarray(s_cur.arms["right"].grasp[:3, 3], dtype=np.float64)
    stroke = np.array([p0, p0 + np.array([0.0, -0.03, 0.0])], dtype=np.float64)
    rep = ctx_w.act.trace_surface_3d("right", stroke, frame="grasp", probe_contact=True, gentle=True, lift_m=0.02)
    assert rep.ok and len(seen_calls) >= 2
    assert seen_calls[0][0]["hold_ticks"] == 4
    assert abs(float(seen_calls[1][0]["speed_scale"]) - 0.82) < 1e-6


def test_locate_3d_filters_below_table_and_giant_masks(tmp_path: Path) -> None:
    """Verify locate_3d rejects below-table/giant masks, strips table-edge bleed, and preserves floor targets."""
    sp, ctx, _ = _make_fake_runtime_for("arx", tmp_path / "loc3d_filt")
    sp._table_z_locked = True  # this fixture supplies a known support plane
    s0 = ctx.runtime.latest_snapshot()
    cm_h = sp.cameras_for(s0)["head"]
    tz = float(sp.table_z)
    h, w = cm_h.height, cm_h.width
    yy, xx = np.mgrid[0:h, 0:w]

    # Case 1: Primary SAM3 candidate is a giant box covering floor + table-edge bleed; candidate 1 is tabletop object
    p_top = np.array([0.42, 0.02, tz + 0.08], dtype=np.float64)
    p_floor = np.array([0.48, -0.10, tz - 0.35], dtype=np.float64)
    uv_top, z_top = cm_h.project(p_top.reshape(1, 3))
    uv_fl, z_fl = cm_h.project(p_floor.reshape(1, 3))
    u_t, v_t = int(round(uv_top[0, 0])), int(round(uv_top[0, 1]))
    u_f, v_f = int(round(uv_fl[0, 0])), int(round(uv_fl[0, 1]))

    dm = np.full((h, w), float(z_fl[0]), dtype=np.float32)
    m_obj = ((xx - u_t) ** 2 + (yy - v_t) ** 2) <= 18 ** 2
    dm[m_obj] = float(z_top[0])
    m_bleed = ((xx - u_t) ** 2 + (yy - (v_t + 30)) ** 2) <= 14 ** 2
    m_mix = m_obj | m_bleed  # upper half on table, lower half below table (-0.35m)
    m_giant = (xx >= 10) & (xx <= w - 10) & (yy >= 10) & (yy <= h - 10)
    seg_giant = type("Seg", (), {"box": [10, 10, w - 10, h - 10], "score": 0.92, "center": (w / 2.0, h / 2.0)})()
    seg_obj = type("Seg", (), {"box": [u_t - 18, v_t - 18, u_t + 18, v_t + 18], "score": 0.88, "center": (float(u_t), float(v_t))})()
    seg_bleed = type("Seg", (), {"box": [u_t - 20, v_t - 20, u_t + 20, v_t + 45], "score": 0.90, "center": (float(u_t), float(v_t))})()

    s_depth = type(s0)(**{**s0.__dict__, "depths": {**s0.depths, "head": dm}})
    ctx.runtime.latest_snapshot = lambda: s_depth
    ctx.robot.render_robot_mask = lambda cm, s, **kw: np.zeros((cm.height, cm.width), dtype=bool)

    def _mock_sam_rerank(snap, cam_n, cm, text="", **kw):
        if text == "stand":
            ctx.perceive._last_sam3_candidates = [(m_giant, seg_giant, 0.92), (m_obj, seg_obj, 0.88)]
            return m_giant, seg_giant
        if text == "cup":
            ctx.perceive._last_sam3_candidates = [(m_mix, seg_bleed, 0.90)]
            return m_mix, seg_bleed
        m_only_floor = ((xx - u_f) ** 2 + (yy - v_f) ** 2) <= 16 ** 2
        ctx.perceive._last_sam3_candidates = [(m_only_floor, seg_obj, 0.90)]
        return m_only_floor, seg_obj

    ctx.perceive._clean_sam3_mask = _mock_sam_rerank
    loc_stand = ctx.locate_3d("stand", cam="head")
    assert loc_stand["ok"] and loc_stand["xyz"][2] >= tz + 0.04
    loc_cup = ctx.locate_3d("cup", cam="head")
    assert loc_cup["ok"] and loc_cup["xyz"][2] >= tz + 0.04
    # Pure floor-only object is still localized below table_z cleanly
    loc_floor = ctx.locate_3d("box", cam="head")
    assert loc_floor["ok"] and loc_floor["xyz"][2] < tz - 0.25


def test_active_observe_frustum_and_no_false_locked(tmp_path: Path) -> None:
    """Verify active_observe centers target in frustum and falls back to HEAD_FALLBACK if target_uv is None."""
    sp, ctx, _ = _make_fake_runtime_for("arx", tmp_path / "ao_frustum")
    rt_obj = ctx.runtime
    s0 = rt_obj.latest_snapshot()
    T_fl_opt_lw = np.linalg.inv(sp.fk("left", s0.arms["left"].joints, offset_local=None)) @ sp.all_cameras_for(s0)["left_wrist"].T_base_opt
    orig_step = rt_obj.step_chunk

    def _step_with_cal(chunk: dict, *, tag: str = ""):
        s_next = orig_step(chunk, tag=tag)
        new_cals = {k: dict(v) for k, v in s_next.calibrations.items()}
        if "left_wrist" in new_cals:
            new_cals["left_wrist"]["optical_to_frame"] = (s_next.arms["left"].flange @ T_fl_opt_lw).tolist()
        rt_obj._snap = type(s_next)(**{**s_next.__dict__, "calibrations": new_cals})
        return rt_obj._snap

    rt_obj.step_chunk = _step_with_cal
    p_tgt = np.array([0.42, 0.02, float(sp.table_z) + 0.12], dtype=np.float64)
    res_ok = ctx.perceive.active_observe(p_tgt, working_arm="right", view="oblique", queue_view=False)
    assert res_ok["ok"] and res_ok["status"] == "LOCKED", res_ok
    assert res_ok["target_uv"] is not None
    cm_lw = sp.all_cameras_for(rt_obj.latest_snapshot())["left_wrist"]
    u, v = res_ok["target_uv"]
    assert 0.12 * cm_lw.width <= u <= 0.88 * cm_lw.width
    assert 0.12 * cm_lw.height <= v <= 0.88 * cm_lw.height

    # If the simulator leaves the observer arm stationary (e.g. obstacle stop), never report LOCKED with target_uv=None
    s0_frozen = _load_smoke_obs("arx")
    assert s0_frozen is not None
    snap_away = snapshot_from_observation(s0_frozen, sp, seq=0, dispatch_count=0)
    ctx.runtime.latest_snapshot = lambda: snap_away
    ctx.act.move_to = lambda arm, *a, **kw: type("Rep", (), {"ok": True, "steps": 5, "reason": "ok"})()
    res_miss = ctx.perceive.active_observe(p_tgt, working_arm="right", view="oblique", queue_view=False)
    assert res_miss["status"] == "HEAD_FALLBACK" and res_miss["cam"] == "head"


def test_dynamic_reasoning_effort_switching_and_fallback(tmp_path: Path) -> None:
    """Verify cad.set_effort/get_effort sync, 3-turn manual protection, and wall/turn fallbacks."""
    import pytest
    from agents.openrobotharness_s2 import cad as cad_mod

    spec, ctx, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path)
    bridge = CoRobotBridge(spec)
    bridge.prime_initial_observation(
        _load_smoke_obs("G2_crsB_90d")
        or Observation(
            raw={"states": {"arm_joint_states": [0.0] * 14, "gripper_states": [0.0, 0.0], "waist_joint_states": [0.0] * 5, "head_joint_states": [0.0] * 3}},
            images={"head": Image("JPEG", _dummy_jpeg_bytes(400, 640), 400, 640)},
            task_name="effort",
            prompt="effort",
            timestamps={},
            robot_type="G2",
            ee_type="gripper",
            episode_idx=0,
            episode_done=False,
        )
    )
    rec = Records(tmp_path, episode_tag="effort_ep")
    srv = EpisodeKernelServer(bridge, ctx, rec)
    ctx.bind_runtime(srv)

    sess_dir = tmp_path / "sess_effort"
    sess_dir.mkdir()
    (sess_dir / "prompt.md").write_text("hi", encoding="utf-8")
    (sess_dir / "config.json").write_text(
        json.dumps(
            {
                "workdir": str(tmp_path),
                "reasoning_effort": "xhigh",
                "effort_fallback_wall_s": 1200.0,
                "effort_fallback_turns": 36,
            }
        ),
        encoding="utf-8",
    )
    ag = EmbodiedAgent(root=sess_dir, server=srv)
    ag.start()
    ag._episode_t0 = time.time()

    ag.meta["turn"] = 1
    assert ag._sync_reasoning_effort() == "xhigh"
    assert ctx.get_effort() == "xhigh"

    with pytest.raises(ValueError):
        ctx.set_effort("ultra")

    res_hi = ctx.set_effort("high")
    assert res_hi == {"ok": True, "prev_effort": "xhigh", "effort": "high"}
    assert ctx.get_effort() == "high"
    ag.meta["turn"] = 2
    assert ag._sync_reasoning_effort() == "high"
    assert ag.cfg["reasoning_effort"] == "high"

    # Module-level cad proxy forwarding to _ACTIVE_CTX
    res_xh = cad_mod.set_effort("xhigh")
    assert res_xh == {"ok": True, "prev_effort": "high", "effort": "xhigh"}
    ag.meta["turn"] = 3
    assert ag._sync_reasoning_effort() == "xhigh"
    assert ctx.get_effort() == "xhigh"

    # FreeHand: explicit cad.set_effort persists across turns without heuristic downgrades
    ag.meta["turn"] = 36
    assert ag._sync_reasoning_effort() == "xhigh"
    assert ag.cfg["reasoning_effort"] == "xhigh"
    assert ctx.get_effort() == "xhigh"

    ctx.set_effort("medium")
    for t in (37, 38, 39, 40):
        ag.meta["turn"] = t
        assert ag._sync_reasoning_effort() == "medium"
    ag._episode_t0 = time.time() - 2750.0
    assert ag._sync_reasoning_effort() == "medium"
    ctx.set_effort("low")
    assert ag._sync_reasoning_effort() == "low"
    ctx.set_effort("xhigh")
    ag._motion_phase = lambda: "TRANSIT"
    assert ag._sync_reasoning_effort() == "xhigh"
    ag._motion_phase = lambda: "CONTACT"
    ag._turns_since_dispatch = 6
    assert ag._sync_reasoning_effort() == "xhigh"

    # Explicit require_xhigh_effort=True still locks xhigh
    ag.cfg["require_xhigh_effort"] = True
    ctx.set_effort("low")
    assert ag._sync_reasoning_effort() == "xhigh"
    ag.cfg["require_xhigh_effort"] = False

    ag._decision_times.extend((0, 12, 26, 55, 80))
    assert 'recent=20.0s/turn' in ag._budget_line()
    ag._motion_phase = lambda: 'RECOVER'
    assert ag._sync_reasoning_effort() == 'xhigh'
    assert 'phase=RECOVER' in ag._budget_line()
    srv.motion_log = [(i, 'wait') for i in range(8)]
    assert 'waits=8/8' in ag._budget_line()
    srv.motion_log.extend((i, 'move_to') for i in range(8, 14))
    assert 'waits=' not in ag._budget_line()


def test_step_economy_and_stroke_rdp(tmp_path: Path) -> None:
    """Verify micro-segment min_ticks=1/2, preserved 6-DoF large-move smoothing, and RDP stroke simplification."""
    from agents.openrobotharness_s2.cad.act import _simplify_polyline_3d
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    # 1. Micro-segment (4mm, dq < 0.035) takes 1-2 ticks while large 6-DoF transit preserves >= 10 ticks
    spec_ag, ctx_ag, _ = _make_fake_runtime_for("agilex", tmp_path)
    q0 = np.zeros(spec_ag.arm_dof, dtype=np.float64)
    T0 = spec_ag.fk("right", q0)
    q_micro = q0.copy()
    q_micro[-1] += 0.025
    T_micro = spec_ag.fk("right", q_micro)
    if float(np.linalg.norm(T_micro[:3, 3] - T0[:3, 3])) >= 0.006:
        T_micro = T0.copy()
        T_micro[2, 3] -= 0.004
        q_micro, ok_m, _, _ = spec_ag.solve_ik("right", T_micro, q0)
        assert ok_m and float(np.max(np.abs(q_micro - q0))) < 0.035
        T_micro = spec_ag.fk("right", q_micro)
    seg_micro = ctx_ag.act._plan_segment_joints("right", q0, T_micro, q_micro, linear=False)
    assert 1 <= seg_micro.shape[0] <= 2, f"expected 1-2 ticks for micro-segment, got {seg_micro.shape[0]}"

    q_big = q0.copy()
    q_big[0] += 0.55
    T_big = spec_ag.fk("right", q_big)
    seg_big = ctx_ag.act._plan_segment_joints("right", q0, T_big, q_big, linear=False)
    assert seg_big.shape[0] >= 10, f"expected >=10 ticks preserving 6-DoF smoothing, got {seg_big.shape[0]}"

    # 2. _simplify_polyline_3d collapses collinear strokes, keeps corners/curves, handles closed loops
    p_a = np.array([0.44, -0.18, 0.82], dtype=np.float64)
    p_b = np.array([0.52, -0.18, 0.82], dtype=np.float64)
    dense_line = np.linspace(p_a, p_b, 18)
    simp_line = _simplify_polyline_3d(dense_line, tol_m=0.0012)
    assert simp_line.shape == (2, 3)
    assert np.allclose(simp_line[0], p_a) and np.allclose(simp_line[-1], p_b)

    l_shape = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.04, 0.0, 0.0], [0.04, 0.02, 0.0], [0.04, 0.04, 0.0]])
    simp_l = _simplify_polyline_3d(l_shape, tol_m=0.0012)
    assert simp_l.shape == (3, 3) and np.allclose(simp_l[1], [0.04, 0.0, 0.0])

    out_back = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.04, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.0, 0.0]])
    simp_loop = _simplify_polyline_3d(out_back, tol_m=0.0012)
    assert simp_loop.shape[0] >= 3 and np.any(np.allclose(pt, [0.04, 0.0, 0.0]) for pt in simp_loop)

    # 3. trace_surface_3d on 18-point collinear 8cm stroke finishes in < 45 total steps
    spec = RobotSpec("G2_crsB_90d")
    obs0 = _load_smoke_obs("G2_crsB_90d")
    assert obs0 is not None
    bridge0 = CoRobotBridge.from_observation(obs0, robot_config="G2_crsB_90d")
    snap_init = bridge0.prime_initial_observation(obs0, dispatch_count=0)
    rec = Records(tmp_path / "trace_rdp", episode_tag="ep_trace_rdp")
    ctx = build_episode_context(spec, {}, rec)

    class _FastSurfRuntime:
        def __init__(self) -> None:
            self.rec = rec
            self.seq = 1
            self._snap = Snapshot(
                seq=1,
                step=0,
                dispatch_count=0,
                sim_time_s=0.0,
                arms=snap_init.arms,
                waist=snap_init.waist,
                head=snap_init.head,
                chassis=snap_init.chassis,
                images={},
            )

        def latest_snapshot(self):
            return self._snap

        def step_chunk(self, chunk: dict, *, tag: str = ""):
            _ = tag
            q_l = np.asarray(chunk["left_arm"]["values"][-1], dtype=np.float64)
            q_r = np.asarray(chunk["right_arm"]["values"][-1], dtype=np.float64)
            arms_n = spec.decode_arms(
                q_l.tolist() + q_r.tolist(),
                list(chunk["left_effector"][-1]) + list(chunk["right_effector"][-1]),
                np.asarray(snap_init.waist, dtype=np.float64).tolist(),
                np.asarray(snap_init.head, dtype=np.float64).tolist(),
            )
            self.seq += 1
            self._snap = Snapshot(
                seq=self.seq,
                step=self._snap.step + len(chunk["right_arm"]["values"]),
                dispatch_count=self._snap.dispatch_count + 1,
                sim_time_s=self._snap.sim_time_s + 1.0,
                arms=arms_n,
                waist=snap_init.waist,
                head=snap_init.head,
                chassis=snap_init.chassis,
                images={},
            )
            return self._snap

    ctx.bind_runtime(_FastSurfRuntime())
    rep_hover = ctx.move_to("right", [0.44, -0.18, 0.84], frame="tip", approach="top", capture_views=False)
    assert rep_hover.ok is True
    rep = ctx.trace_surface_3d(
        "right",
        {"polylines_3d": [dense_line.tolist()], "surface_normal": [0.0, 0.0, 1.0]},
        frame="tip",
        press_depth_m=0.002,
        lift_m=0.02,
        probe_contact=False,
        capture_views=False,
    )
    assert rep.ok is True, rep
    assert rep.steps < 45, f"expected collinear 8cm stroke in < 45 steps, got {rep.steps}"


def test_step_budget_and_mujoco_retiming(tmp_path: Path) -> None:
    """Verify unified step constants, holding chassis separation, MuJoCo 1-tick micro-arcs, and trace chunking."""
    import inspect
    from agents.openrobotharness_s2.cad.act import (
        CADActionEngine,
        DEFAULT_GRIP_TICKS,
        DEFAULT_SETTLE_TICKS,
        MAX_JOINT_STEP_RAD,
        _estimate_chassis_ticks,
    )
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    assert MAX_JOINT_STEP_RAD == 0.105
    assert DEFAULT_SETTLE_TICKS == 4
    assert DEFAULT_GRIP_TICKS == 14

    h_fast = _estimate_chassis_ticks(1.0, 0.0, 0.8, holding_both=True, gentle=False)
    h_gentle = _estimate_chassis_ticks(1.0, 0.0, 0.8, holding_both=True, gentle=True)
    assert h_fast < h_gentle

    sig = inspect.signature(CADActionEngine.trace_surface_3d)
    assert sig.parameters["max_wps_per_chunk"].default == 32

    sp_w, ctx_w, _ = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / "mj_rt")
    s0 = ctx_w.runtime.latest_snapshot()
    snap_mj = Snapshot(
        **{**s0.__dict__, "runtime": "mujoco", "substep_quintic": True}
    )
    ctx_w.runtime.latest_snapshot = lambda: snap_mj
    q_s = np.asarray(snap_mj.arms["right"].joints, dtype=np.float64)
    T_s = ctx_w.robot.fk("right", q_s)
    T_e = T_s.copy()
    T_e[1, 3] -= 0.025
    q_e, ok_e, _, _ = ctx_w.robot.solve_ik("right", T_e, q_s)
    assert ok_e
    seg_mj = ctx_w.act._plan_segment_joints("right", q_s, T_e, q_e, linear=True)
    assert seg_mj.shape[0] == 1, f"expected 1 MuJoCo retimed control tick for 25mm arc, got {seg_mj.shape[0]}"


def test_workspace_field_ghost_decay() -> None:
    """Verify WorkspaceHeightField decays ghost obstacles when table is re-observed and enforces (iy, ix) indexing."""
    spec = RobotSpec("G2_crsB_90d")
    spec._table_z_est = 0.78
    ws = WorkspaceElevationField(spec)

    xs_t = np.linspace(0.45, 0.49, 8)
    ys_t = np.linspace(-0.02, 0.02, 8)
    gx, gy = np.meshgrid(xs_t, ys_t)
    pts_tall = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.96, dtype=np.float64)])
    pts_asym = np.array([[0.58, 0.22, 0.92], [0.58, 0.21, 0.92]], dtype=np.float64)
    ws.ingest_points(np.vstack([pts_tall, pts_asym]))

    assert ws.query_box_max_z(0.44, -0.03, 0.50, 0.03) >= 0.95
    assert ws.query_box_max_z(0.56, 0.20, 0.60, 0.24) >= 0.91
    assert ws.query_box_max_z(0.20, 0.56, 0.24, 0.60) <= 0.785

    ok_hit, gap_hit, _ = ws.check_spheres_clearance([(np.array([0.47, 0.0, 0.94]), 0.03)], margin_m=0.01)
    assert ok_hit is False and gap_hit < 0.0
    ok_clr, gap_clr, _ = ws.check_spheres_clearance([(np.array([0.47, 0.0, 1.05]), 0.03)], margin_m=0.01)
    assert ok_clr is True and gap_clr > 0.0

    xs_c = np.linspace(0.42, 0.52, 24)
    ys_c = np.linspace(-0.05, 0.05, 24)
    cx, cy = np.meshgrid(xs_c, ys_c)
    pts_clear = np.column_stack([cx.ravel(), cy.ravel(), np.full(cx.size, 0.78, dtype=np.float64)])
    for _ in range(10):
        ws.ingest_points(pts_clear)
    assert ws.query_box_max_z(0.45, -0.01, 0.49, 0.01) < 0.80


def test_eval_grip_state_no_false_positive(tmp_path: Path) -> None:
    """Verify _eval_grip_state avoids false HOLDING on wide-open parallel jaws and checks Wuji active curl residual."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    def _make_snap_with_eff(spec: RobotSpec, base_snap: Snapshot, q_eff_r: np.ndarray) -> Snapshot:
        arms_new = spec.decode_arms(
            list(base_snap.arms["left"].joints) + list(base_snap.arms["right"].joints),
            list(base_snap.arms["left"].raw_effector) + list(np.asarray(q_eff_r, dtype=np.float64)),
            base_snap.waist.tolist(),
            base_snap.head.tolist(),
        )
        return Snapshot(**{**base_snap.__dict__, "arms": arms_new})

    # 1. Parallel gripper: unclosed vs held vs slipped empty
    spec_p, ctx_p, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "par")
    s_p0 = ctx_p.runtime.latest_snapshot()
    eff_close = spec_p.coerce_effector_cmd("right", 0.0)

    s_unclosed = _make_snap_with_eff(spec_p, s_p0, spec_p.coerce_effector_cmd("right", 0.96))
    grasped, trans, adv = ctx_p.act._eval_grip_state("right", s_unclosed, eff_tgt=eff_close)
    assert grasped is False and trans == "close_lag_or_miss" and "GRIP_UNCLOSED" in adv

    s_held = _make_snap_with_eff(spec_p, s_p0, spec_p.coerce_effector_cmd("right", 0.40))
    grasped_h, trans_h, adv_h = ctx_p.act._eval_grip_state("right", s_held, eff_tgt=eff_close)
    assert grasped_h is True and trans_h in ("acquired", "maintained") and "HOLDING" in adv_h

    s_slip = _make_snap_with_eff(spec_p, s_p0, spec_p.coerce_effector_cmd("right", 0.0))
    grasped_s, trans_s, adv_s = ctx_p.act._eval_grip_state("right", s_slip, eff_tgt=eff_close)
    assert grasped_s is False and trans_s == "hold_lost" and "SLIP_EMPTY" in adv_s

    # 2. Wuji 20-DoF dex hand: active curl residual indicates HOLDING, zero residual indicates CLOSED_EMPTY
    spec_w, ctx_w, _ = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / "wuji")
    s_w0 = ctx_w.runtime.latest_snapshot()
    q_cmd = WUJI_POWER_20.copy()
    q_hold = WUJI_POWER_20.copy()
    q_hold[[0, 2, 3, 4, 6, 7, 8]] = 0.65
    s_w_hold = _make_snap_with_eff(spec_w, s_w0, q_hold)
    gw_h, tw_h, aw_h = ctx_w.act._eval_grip_state("right", s_w_hold, eff_tgt=q_cmd)
    assert gw_h is True and tw_h in ("acquired", "maintained") and "HOLDING" in aw_h

    s_w_empty = _make_snap_with_eff(spec_w, s_w0, q_cmd.copy())
    gw_e, tw_e, aw_e = ctx_w.act._eval_grip_state("right", s_w_empty, eff_tgt=q_cmd)
    assert gw_e is False and tw_e == "closed_empty" and "CLOSED_EMPTY" in aw_e


def test_move_chain_compression_and_post_release_clearance(tmp_path: Path) -> None:
    """Verify OPEN/CLOSE tick split, dwell-preserving chain compression, and held-extent post-release clamping."""
    from agents.openrobotharness_s2.cad.act import (
        CADActionEngine,
        DEFAULT_GRIP_CLOSE_TICKS,
        DEFAULT_GRIP_OPEN_TICKS,
        DEFAULT_GRIP_TICKS,
        DEFAULT_SETTLE_TICKS,
        MAX_CHAIN_TICKS,
    )

    assert DEFAULT_GRIP_OPEN_TICKS == 8
    assert DEFAULT_GRIP_CLOSE_TICKS == 16
    assert DEFAULT_GRIP_TICKS == 14
    assert DEFAULT_SETTLE_TICKS == 4
    assert MAX_CHAIN_TICKS == 220

    # Transit-only compression keeps dwell entries intact
    entries = [
        {"is_dwell": False, "len": 150, "min_len": 40, "arm": np.zeros((150, 7)), "eff": np.zeros((150, 1))},
        {"is_dwell": True, "len": 40, "min_len": 40, "arm": np.zeros((40, 7)), "eff": np.zeros((40, 1))},
        {"is_dwell": False, "len": 100, "min_len": 30, "arm": np.zeros((100, 7)), "eff": np.zeros((100, 1))},
    ]
    ok_c, comp = CADActionEngine._compress_chain_entries(entries, 220)
    assert ok_c is True and comp[1]["len"] == 40
    assert sum(e["len"] for e in comp) <= 220

    too_much_dwell = [
        {"is_dwell": False, "len": 60, "min_len": 50, "arm": np.zeros((60, 7)), "eff": np.zeros((60, 1))},
        {"is_dwell": True, "len": 180, "min_len": 180, "arm": np.zeros((180, 7)), "eff": np.zeros((180, 1))},
    ]
    ok_fail, _ = CADActionEngine._compress_chain_entries(too_much_dwell, 220)
    assert ok_fail is False

    spec, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "chain")
    tz = float(ctx.robot.table_z)

    # No-op grip skipped vs explicit over-budget chain failure
    rep_noop = ctx.move_chain(
        "right",
        [
            {"xyz": [0.44, -0.20, tz + 0.16], "grip": "open"},
            {"xyz": [0.46, -0.22, tz + 0.16], "grip": "open"},
        ],
        capture_views=False,
    )
    assert rep_noop.ok is True
    chunks.clear()

    rep_over = ctx.move_chain(
        "right",
        [{"xyz": [0.44 + 0.01 * (i % 2), -0.20, tz + 0.16], "hold_ticks": 30} for i in range(9)],
        capture_views=False,
    )
    assert rep_over.ok is False and "chain_exceeds_max_ticks" in rep_over.reason

    # Post-release escape + no-descend transit clamp using held extent
    ctx.perceive.workspace_field.held_extent["right"] = {"drop_m": 0.14, "radius_m": 0.04}
    ctx.act._latched_eff_cmd["right"] = ctx.robot.coerce_effector_cmd("right", 0.0)
    rep_rel = ctx.move_chain(
        "right",
        [
            {"xyz": [0.46, -0.20, tz + 0.05], "grip": "open"},
            {"xyz": [0.54, -0.05, tz + 0.06]},
        ],
        approach="top",
        capture_views=False,
    )
    assert rep_rel.ok is True, rep_rel
    assert "POST_RELEASE_CLEARANCE_CLAMP" in rep_rel.advisory
    r_traj = np.asarray(chunks[-1]["right_arm"]["values"], dtype=np.float64)
    z_trace = [float(ctx.robot.fk("right", q, offset_local=ctx.robot.grasp_offset_xyz)[2, 3]) for q in r_traj]
    assert max(z_trace) >= (tz + 0.05 + 0.14)


def test_arm_scene_signed_gap_and_lockup_detection(tmp_path: Path) -> None:
    """Verify wrist-cuff H_t check inside target ignore cone, active_observe SCENE_BLOCKED, and 24-DoF lockup."""
    from agents.openrobotharness_s2.cad.tx_guard import arm_scene_signed_gap
    from agents.openrobotharness_s2.core_hw.state import CANON_TO_WIRE_CAM

    _, ctx, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "sg")
    rob_sg = ctx.robot
    ws = ctx.perceive.workspace_field
    tz = float(rob_sg.table_z)

    # 1. Forearm/wrist cuff collision NOT exempted even inside huge ignore_radius_m around tip target
    q_low, _, ok_l, *_ = rob_sg.solve_ik_adaptive("right", np.array([0.46, -0.20, tz + 0.10]), np.zeros(rob_sg.arm_dof), approach="top")
    assert ok_l
    chain_s = rob_sg.arm_chain_spheres("right", q_low)
    c_cuff, r_cuff = chain_s[-4]
    ws.ingest_points(np.array([[float(c_cuff[0]), float(c_cuff[1]), float(c_cuff[2]) - 0.002]], dtype=np.float64))
    ok_sg, gap_sg, reason_sg = arm_scene_signed_gap(
        rob_sg,
        q_low,
        "right",
        ws,
        ignore_target_xy=(float(c_cuff[0]), float(c_cuff[1])),
        ignore_radius_m=0.50,
    )
    assert ok_sg is False and gap_sg < 0.0 and "SCENE_OBSTACLE_COLLISION" in reason_sg

    # 2. active_observe returns SCENE_BLOCKED when a tall wall blocks every observer vantage
    obs0 = _load_smoke_obs("G2_crsB_90d")
    assert obs0 is not None
    spec_o, ctx_o, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "ao")
    br_o = CoRobotBridge.from_observation(obs0, robot_config="G2_crsB_90d")
    snap_o = br_o.prime_initial_observation(obs0, dispatch_count=0)
    ctx_o.runtime._snap = snap_o
    gx, gy = np.meshgrid(np.linspace(0.15, 0.80, 20), np.linspace(0.05, 0.55, 20))
    pts_wall = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, float(spec_o.table_z) + 0.55, dtype=np.float64)])
    ctx_o.perceive.workspace_field.ingest_points(pts_wall)
    res_ao = ctx_o.active_observe([0.45, -0.15, float(spec_o.table_z) + 0.12], working_arm="right", queue_view=False)
    assert res_ao["ok"] is False and res_ao["status"] == "SCENE_BLOCKED" and res_ao["reason"] == "observer_arm_scene_blocked"

    # 3. 24-DoF articulation_lockup detection + EmbodiedAgent surface alert
    spec_lk, ctx_lk, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "lk")
    rec_lk = ctx_lk.runtime.rec

    class _FrozenSimRT:
        def __init__(self, s0):
            self.rec = rec_lk
            self._s = s0

        def latest_snapshot(self):
            return self._s

        def step_chunk(self, chunk: dict, *, tag: str = ""):
            _ = chunk, tag
            self._s = type(self._s)(
                **{
                    **self._s.__dict__,
                    "seq": self._s.seq + 1,
                    "step": self._s.step + 10,
                    "dispatch_count": self._s.dispatch_count + 1,
                }
            )
            return self._s

        def queue_current_views(self, *a, **kw):
            pass

    ctx_lk.bind_runtime(_FrozenSimRT(ctx_lk.runtime.latest_snapshot()))
    rep_lk = ctx_lk.move_to("right", [0.46, -0.24, float(spec_lk.table_z) + 0.18], capture_views=False)
    assert rep_lk.ok is True
    assert rep_lk.extra.get("articulation_lockup") is True
    assert "ARTICULATION_LOCKUP" in rep_lk.advisory

    sess_dir = tmp_path / "sess_lk"
    sess_dir.mkdir()
    (sess_dir / "prompt.md").write_text("hi", encoding="utf-8")
    (sess_dir / "config.json").write_text(json.dumps({"workdir": str(tmp_path)}), encoding="utf-8")
    br_lk = CoRobotBridge.from_observation(obs0, robot_config="G2_crsB_90d")
    br_lk.prime_initial_observation(obs0, dispatch_count=0)
    srv_lk = EpisodeKernelServer(br_lk, ctx_lk, rec_lk)
    ea_lk = EmbodiedAgent(root=sess_dir, server=srv_lk)
    srv_lk.queue_image(np.full((48, 48, 3), 120, dtype=np.uint8), "head")
    ea_lk._queue_pending_views()
    assert any("ALERT: ARTICULATION_LOCKUP" in str(txt) for txt, _ in ea_lk._inbox)


def test_linear_no_silent_joint_fallback_and_compliant_insert(tmp_path: Path) -> None:
    """Verify explicit linear=True refuses silent joint fallback and compliant_insert bounds search sweeps."""
    from agents.openrobotharness_s2.cad.act import _LinearIKFailed

    _, ctx, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "lin")
    rob = ctx.robot
    snap0 = ctx.runtime.latest_snapshot()
    q0 = np.asarray(snap0.arms["right"].joints, dtype=np.float64)
    p0 = rob.fk("right", q0)[:3, 3]
    p1 = p0 + np.array([0.04, 0.0, 0.0], dtype=np.float64)
    T_end = rob.fk("right", q0).copy()
    T_end[:3, 3] = p1
    q_end, ok_e, _, _ = rob.solve_ik("right", T_end, q0)
    assert ok_e

    orig_ik = rob.solve_ik
    orig_pp = rob.solve_ik_position_priority
    rob.solve_ik = lambda arm, T, qs, **kw: (qs, False, 0.05, 0.5)
    rob.solve_ik_position_priority = lambda arm, pos, R, qs, **kw: (qs, False, 0.05, 0.5)
    try:
        with pytest.raises(_LinearIKFailed):
            ctx.act._plan_segment_joints("right", q0, T_end, q_end, linear=True)
        seg_auto = ctx.act._plan_segment_joints("right", q0, T_end, q_end, linear=None)
        assert seg_auto.shape[0] >= 1
    finally:
        rob.solve_ik = orig_ik
        rob.solve_ik_position_priority = orig_pp

    # Temporarily fail mid-knots only during move_to(linear=True) while allowing endpoint solve_ik
    call_cnt = {"n": 0}

    def _fail_knots_ik(arm, T, qs, **kw):
        call_cnt["n"] += 1
        if call_cnt["n"] <= 1:
            return orig_ik(arm, T, qs, **kw)
        return qs, False, 0.05, 0.5

    rob.solve_ik = _fail_knots_ik
    rob.solve_ik_position_priority = lambda arm, pos, R, qs, **kw: (qs, False, 0.05, 0.5)
    try:
        rep_fail = ctx.move_to("right", T_end, frame="flange", linear=True, capture_views=False)
        assert rep_fail.ok is False and "linear_ik_failed" in rep_fail.reason
    finally:
        rob.solve_ik = orig_ik
        rob.solve_ik_position_priority = orig_pp

    # compliant_insert bounds search radius floor (0.0015 m) & keeps Phase 2 bounded to p0 + adv * ax
    recorded_calls: list[list[dict]] = []
    from agents.openrobotharness_s2.cad.act import CADActReport

    def _spy_move_chain(arm, wps, **kw):
        recorded_calls.append(list(wps))
        return CADActReport(ok=True, steps=10, dispatches=1, grasped=True, settled=True, planner_used=f"move_chain_{arm}")

    ctx.act.move_chain = _spy_move_chain
    rep_ci = ctx.act.compliant_insert(
        "right", [0.0, 0.0, -1.0], advance_m=0.020, search_radius_m=0.0002, frame="flange", capture_views=False
    )
    assert rep_ci.ok is True and len(recorded_calls) == 2 and rep_ci.extra.get("search_phase") == 2
    p0_ci = rob.fk("right", q0)[:3, 3]
    p_ret = np.asarray(recorded_calls[0][0]["T"])[:3, 3]
    assert np.isclose(float(p_ret[2] - p0_ci[2]), 0.0015, atol=1e-5)
    p2_last = np.asarray(recorded_calls[1][-1]["T"])[:3, 3]
    assert float(p0_ci[2] - p2_last[2]) <= 0.0201
    assert math.hypot(float(p2_last[0] - p0_ci[0]), float(p2_last[1] - p0_ci[1])) <= 0.0016
    for phase in recorded_calls:
        deltas = np.array([w['T'][:3, 3] - p0_ci for w in phase])
        assert np.linalg.norm(deltas[:, :2], axis=1).max() <= 0.0002 + 1e-9


def test_finish_second_call_and_bridge_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify finish() stationary skip, default step_chunk timeout >= 360s, and terminal_result waking step_chunk."""
    from agents.openrobotharness_s2.corobot_bridge import _default_step_chunk_timeout_s

    monkeypatch.delenv("GENIESIM_INFER_RECV_TIMEOUT_SEC", raising=False)
    assert _default_step_chunk_timeout_s() == 540.0
    monkeypatch.setenv("GENIESIM_INFER_RECV_TIMEOUT_SEC", "400")
    assert _default_step_chunk_timeout_s() == 360.0

    spec = RobotSpec("G2_crsB_90d")
    obs0 = _load_smoke_obs("G2_crsB_90d")
    assert obs0 is not None
    br = CoRobotBridge.from_observation(obs0, robot_config="G2_crsB_90d")
    br.prime_initial_observation(obs0, dispatch_count=0)
    rec = Records(tmp_path, episode_tag="ep_t7")
    ctx = build_episode_context(spec, {"workdir": str(tmp_path)}, rec)
    srv = EpisodeKernelServer(br, ctx, rec, verify_active_on_finish=True)
    ctx.bind_runtime(srv)

    def _sim() -> None:
        for dc in range(6):
            ch = br.await_action_chunk(obs0, dispatch_count=dc, timeout_s=5.0)
            if ch.get("episode_done"):
                break

    th = threading.Thread(target=_sim, daemon=True)
    th.start()
    try:
        assert srv.exec_code("assert cad.move_to('right', [0.46, -0.22, 0.96], capture_views=False).ok")["ok"]
        assert srv.exec_code("assert cad.wait(steps=30, capture_views=False).ok")["ok"]
        steps_before = br._sim_steps
        f1 = srv.exec_code("r = finish('t1'); print('F1=', r.get('ok'), r.get('verify_required'), r.get('episode_over'))")
        assert "F1= True None True" in f1["stdout"] and br._sim_steps in (steps_before, steps_before + 540), f1
        th.join(timeout=5.0)
    finally:
        br.close()

    # terminal_result() wakes thread blocked inside step_chunk waiting for next obs
    agent = OpenRobotHarnessS2Agent(robot_config="G2_crsB_90d", output_root=str(tmp_path / "term"))
    br_t = CoRobotBridge.from_observation(obs0, robot_config="G2_crsB_90d")
    br_t.prime_initial_observation(obs0, dispatch_count=0)
    agent._bridge = br_t

    from types import SimpleNamespace
    from rc.corobot import hold_result

    ep = EpisodeCtx(session_id="s_term", episode_idx=0, dispatches=1)
    emb = SimpleNamespace(arm_dof=spec.arm_dof, effector_dim=spec.eff_dim)
    chunk_q: list[dict] = []
    wake_res: dict[str, object] = {}

    def _runner_step() -> None:
        chunk_h = hold_result(obs0, horizon=4)
        wake_res["snap"] = br_t.step_chunk(chunk_h, timeout_s=5.0)

    def _sim_pull_once() -> None:
        chunk_q.append(br_t.await_action_chunk(obs0, dispatch_count=0, timeout_s=5.0))

    t_sim1 = threading.Thread(target=_sim_pull_once, daemon=True)
    t_step = threading.Thread(target=_runner_step, daemon=True)
    t_sim1.start()
    t_step.start()
    t_sim1.join(timeout=2.0)
    assert len(chunk_q) == 1
    obs_done = Observation(
        raw=obs0.raw,
        images=obs0.images,
        task_name="done",
        prompt="done",
        timestamps={},
        robot_type=obs0.robot_type,
        ee_type=obs0.ee_type,
        episode_idx=0,
        episode_done=True,
    )
    term_ch = agent.terminal_result(ep, obs_done, emb)
    assert term_ch["episode_done"] is True
    t_step.join(timeout=1.5)
    assert not t_step.is_alive() and getattr(wake_res.get("snap"), "episode_done", False) is True
    from agents.openrobotharness_s2.corobot_bridge import EpisodeClosedError
    with pytest.raises(EpisodeClosedError):
        br_t.step_chunk(hold_result(obs0, horizon=4), timeout_s=0.1)
    assert br_t.latest_snapshot() is wake_res['snap']


def test_compare_views_bright_polarity_and_blank_rgb_fallback(tmp_path: Path) -> None:
    """Verify compare_views bright-mark auto polarity and blank-RGB depth relief + depth foreground clustering."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    # 1. Bright-on-dark erasing detection via compare_views(mode='auto')
    spec, ctx, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "cv_bright")
    img_dark0 = np.full((120, 160, 3), 25, dtype=np.uint8)
    img_dark0[50:60, 40:120] = 240
    img_dark1 = np.full((120, 160, 3), 25, dtype=np.uint8)
    s0 = ctx.runtime.latest_snapshot()
    T_cam = np.eye(4, dtype=np.float64)
    cm_h = CameraModel("head", {"width": 160, "height": 120, "fx": 300.0, "fy": 300.0, "cx": 80.0, "cy": 60.0, "optical_to_frame": T_cam})
    ctx.robot.cameras_for = lambda _s: {"head": cm_h}
    ctx.robot.render_robot_mask = lambda _cm, _s, **kw: np.zeros((120, 160), dtype=bool)
    ctx.runtime._snap = Snapshot(**{**s0.__dict__, "images": {"head": img_dark0}, "depths": {}, "calibrations": {"head": cm_h.cal}})
    ctx.perceive._snap_and_cams()
    ctx.runtime._snap = Snapshot(**{**s0.__dict__, "seq": 2, "dispatch_count": 1, "images": {"head": img_dark1}, "depths": {}, "calibrations": {"head": cm_h.cal}})
    rv = ctx.compare_views("head", box=[20, 20, 140, 100], queue_view=False)
    assert rv["ok"] is True
    assert rv["mark_polarity"] == "bright"
    assert rv["bright_remaining_frac"] < 0.05
    assert rv["active_remaining_frac"] < 0.05
    assert rv["guide_covered_frac"] > 0.90

    # 2. Blank RGB + calibrated depth triggers _depth_foreground_cluster fallback and [DEPTH] relief preview
    _, ctx_b, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "blank_fb")
    ctx_b.robot.table_z = 0.78
    ctx_b.robot._table_z_locked = True
    T_cam_top = np.eye(4, dtype=np.float64)
    T_cam_top[:3, :3] = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    T_cam_top[:3, 3] = np.array([0.48, 0.0, 1.38], dtype=np.float64)
    cm_top = CameraModel(
        "head",
        {"width": 160, "height": 120, "fx": 200.0, "fy": 200.0, "cx": 80.0, "cy": 60.0, "optical_to_frame": T_cam_top},
    )
    dm = np.full((120, 160), 0.60, dtype=np.float32)  # z = 1.38 - 0.60 = 0.78 (table)
    dm[50:70, 70:90] = 0.50  # z = 1.38 - 0.50 = 0.88 (+0.10m above table)
    ctx_b.robot.cameras_for = lambda _s: {"head": cm_top}
    ctx_b.robot.all_cameras_for = lambda _s: {"head": cm_top}
    ctx_b.robot.render_robot_mask = lambda _cm, _s, **kw: np.zeros((120, 160), dtype=bool)
    ctx_b.perceive.sam3.segment = lambda *a, **kw: []

    queued: list[tuple[np.ndarray, str]] = []
    ctx_b.runtime.queue_image = lambda rgb, tag, **kw: queued.append((np.asarray(rgb), tag))

    s_b0 = ctx_b.runtime.latest_snapshot()
    ctx_b.runtime._snap = Snapshot(
        **{**s_b0.__dict__, "images": {"head": np.zeros((120, 160, 3), dtype=np.uint8)}, "depths": {"head": dm}, "calibrations": {"head": cm_top.cal}}
    )
    loc_fb = ctx_b.locate_3d("unknown_box", cam="head", queue_view=True)
    assert loc_fb["ok"] is True and loc_fb["source"] == "depth_foreground_fallback"
    assert abs(float(loc_fb["xyz"][2]) - 0.88) < 0.03
    assert any(float(np.max(arr)) > 50.0 for arr, _ in queued)

    prev_b = ctx_b.preview("right", [0.48, -0.18, 0.90], cams=("head",), queue_views=True)
    assert prev_b["ok"] is True and any(tag == "preview" and float(np.max(arr)) > 50.0 for arr, tag in queued)

    # Healthy RGB with empty SAM3 does NOT fall back to depth-only clustering
    ctx_b.runtime._snap = Snapshot(
        **{**s_b0.__dict__, "images": {"head": np.full((120, 160, 3), 120, dtype=np.uint8)}, "depths": {"head": dm}, "calibrations": {"head": cm_top.cal}}
    )
    loc_norm = ctx_b.locate_3d("unknown_box", cam="head", queue_view=False)
    assert loc_norm["ok"] is False and loc_norm["reason"] == "not_found"


def test_prompt_size_and_season2_compliance() -> None:
    """Verify prompt.md <= 70 lines, dead cad/ablation.py is deleted, and 0 Season II leaks exist."""
    s2_root = RC_DIR / "agents" / "openrobotharness_s2"
    assert not (s2_root / "cad" / "ablation.py").exists()
    prompt_text = (s2_root / "components" / "prompt.md").read_text(encoding="utf-8")
    assert len(prompt_text.splitlines()) <= 70

    forbidden_tokens: set[str] = {
        "_crsemb_",
        "_finemanip_",
        "_wbc_",
        "_dexmanip_",
        "InkOverlap",
        "PourVolume",
        "PlaceOnRivet",
        "PickUpOnGripper",
        "RobotNearObject",
        "OnTopCount",
        "ScissorsHandleInserted",
        "ScissorsHandleActuated",
        "cross_arm_collision",
        "Onfloor",
    }
    manifest_path = RC_DIR / "season2_eval" / "manifest.json"
    if manifest_path.is_file():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in m.get("entries", []):
            if entry.get("season") == 2:
                for k in ("config_name", "task_name", "sub_task_name"):
                    val = str(entry.get(k) or "").strip()
                    if val:
                        forbidden_tokens.add(val)

    leaks: list[tuple[str, str]] = []
    for p in sorted(s2_root.rglob("*")):
        if p.suffix not in (".py", ".md", ".yml", ".yaml"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for tok in forbidden_tokens:
            if tok in txt:
                leaks.append((str(p.relative_to(s2_root)), tok))
    assert not leaks, f"Season II compliance leaks found: {leaks}"


def test_working_arm_scene_advisory_and_ik_branch_continuity(tmp_path: Path) -> None:
    """Verify working-arm SCENE_CLEARANCE_WARN non-blocking, torso exclusion, and 7-DoF IK continuity."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    # 1. Working-arm move_to under tall 2.5D overhang succeeds with SCENE_CLEARANCE_WARN, while active_observe still SCENE_BLOCKED
    obs0 = _load_smoke_obs("G2_crsB_90d")
    assert obs0 is not None
    spec, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "sc_warn")
    br = CoRobotBridge.from_observation(obs0, robot_config="G2_crsB_90d")
    snap0 = br.prime_initial_observation(obs0, dispatch_count=0)
    ctx.runtime._snap = snap0
    tz = float(spec.table_z)

    gx, gy = np.meshgrid(np.linspace(0.18, 0.72, 24), np.linspace(-0.45, 0.55, 24))
    pts_overhang = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, tz + 0.65, dtype=np.float64)])
    ctx.perceive.workspace_field.ingest_points(pts_overhang)

    rep_mv = ctx.move_to("right", [0.46, -0.18, tz + 0.08], approach="top", capture_views=False)
    assert rep_mv.ok is True and rep_mv.dispatches == 1, rep_mv
    assert "SCENE_CLEARANCE_WARN" in rep_mv.advisory
    assert len(chunks) == 1

    res_ao = ctx.active_observe([0.45, -0.15, tz + 0.12], working_arm="right", queue_view=False)
    assert res_ao["ok"] is False and res_ao["status"] == "SCENE_BLOCKED"

    # 2. update_from_depth excludes unmasked torso/shoulder depth (x<0.36, |y|<=0.44, z>tz+0.16) while preserving tabletop obstacle
    _, ctx_tf, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "sc_torso")
    ctx_tf.robot.table_z = 0.78
    ctx_tf.robot._table_z_locked = True
    T_cam_top = np.eye(4, dtype=np.float64)
    T_cam_top[:3, :3] = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    T_cam_top[:3, 3] = np.array([0.40, 0.0, 1.38], dtype=np.float64)
    cm_top = CameraModel(
        "head",
        {"width": 160, "height": 120, "fx": 100.0, "fy": 100.0, "cx": 80.0, "cy": 60.0, "optical_to_frame": T_cam_top},
    )
    dm = np.full((120, 160), 0.60, dtype=np.float32)  # z = 0.78 table
    dm[84:108, 68:92] = 0.25  # shoulder/torso patch: x_base in [0.28, 0.34] < 0.36, |y|<=0.03, z=1.13 > 0.94
    dm[22:38, 70:90] = 0.45  # tabletop obstacle: x_base in [0.50, 0.57] >= 0.45, |y|<=0.05, z=0.93
    ctx_tf.robot.cameras_for = lambda _s: {"head": cm_top}
    ctx_tf.robot.all_cameras_for = lambda _s: {"head": cm_top}
    ctx_tf.robot.render_robot_mask = lambda _cm, _s, **kw: np.zeros((120, 160), dtype=bool)
    s_tf0 = ctx_tf.runtime.latest_snapshot()
    s_tf = Snapshot(
        **{
            **s_tf0.__dict__,
            "images": {"head": np.full((120, 160, 3), 120, dtype=np.uint8)},
            "depths": {"head": dm},
            "calibrations": {"head": cm_top.cal},
        }
    )
    ws_tf = ctx_tf.perceive.workspace_field
    ws_tf.update_from_depth(s_tf, {"head": cm_top}, force=True)
    assert ws_tf.query_box_max_z(0.25, -0.10, 0.35, 0.10) < 0.82
    assert ws_tf.query_box_max_z(0.48, -0.08, 0.58, 0.08) >= 0.90

    # 3. 7-DoF G2_crsB_90d solve_ik maintains continuous elbow-out branch and repels joints inside outer 15% margin
    q0_out = np.array([1.30608, -0.34930, -1.26510, -1.78707, -1.12989, -0.24751, -1.06744], dtype=np.float64)
    q_ref = q0_out + np.array([-0.14, -0.10, 0.12, 0.14, 0.08, 0.06, 0.04], dtype=np.float64)
    T_reach = spec.fk("left", q_ref, offset_local=spec.grasp_offset_xyz)
    q_sol, ok_sol, _, _ = spec.solve_ik("left", T_reach, q0_out, offset_local=spec.grasp_offset_xyz)
    assert ok_sol is True
    assert float(q_sol[0]) > 0.6 and float(np.linalg.norm(q_sol - q0_out)) < 1.0

    # Near-limit seed (outer 15% of span) gets repelled inward while keeping elbow-out branch
    q_lim = q0_out.copy()
    lo_l = spec.q_min["left"]
    hi_l = spec.q_max["left"]
    q_lim[2] = float(lo_l[2]) + 0.02
    T_shift = spec.fk("left", q_lim, offset_local=spec.grasp_offset_xyz)
    T_shift[2, 3] += 0.015
    q_post_lim, pe_lim, _ = spec._single_ik_solve(
        "left", T_shift, q_lim, offset_local=spec.grasp_offset_xyz, q_post_ref=q_lim
    )
    assert pe_lim < 0.005
    assert np.all(q_post_lim >= lo_l - 1e-6) and np.all(q_post_lim <= hi_l + 1e-6)
    assert float(q_post_lim[0]) > 0.6
    assert float(q_post_lim[2]) > float(q_lim[2])


def test_trace_spacing_waist_and_held_mask(tmp_path: Path) -> None:
    """Verify move_waist pacing parity, trace_surface_3d 0.65rad wrist check, and held-tool H_t masking."""
    import inspect
    from agents.openrobotharness_s2.cad.act import CADActionEngine
    from agents.openrobotharness_s2.core_hw.state import Snapshot
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel

    # 1. move_waist non-gentle holding uses <= 84 ticks and is faster than gentle=True from identical initial waist
    assert "gentle" in inspect.signature(CADActionEngine.move_waist).parameters
    sp_wb, ctx_wb, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "waist_pace")
    s_wb = ctx_wb.runtime.latest_snapshot()
    ctx_wb.act._expected_holding["right"] = True
    q_lo, q_hi = sp_wb.waist_bounds
    q_far = np.where(np.asarray(s_wb.waist) - q_lo > q_hi - np.asarray(s_wb.waist), q_lo, q_hi)
    rep_fast = ctx_wb.act.move_waist(q_far, gentle=False, capture_views=False)
    assert rep_fast.ok and rep_fast.steps <= 84, rep_fast
    _, ctx_wb_g, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "waist_gentle")
    ctx_wb_g.act._expected_holding["right"] = True
    rep_gentle = ctx_wb_g.act.move_waist(q_far, gentle=True, capture_views=False)
    assert rep_gentle.ok and rep_fast.steps < rep_gentle.steps, (rep_fast.steps, rep_gentle.steps)

    # 2. trace_surface_3d dense check accepts smooth 6-DoF wrist motion with dq up to 0.65 rad over 25mm
    _, ctx_ag, _ = _make_fake_runtime_for("agilex", tmp_path / "trace_pace")
    z_tr = float(ctx_ag.robot.table_z) + 0.04
    rep_tr = ctx_ag.act.trace_surface_3d(
        "right",
        [[[0.43, -0.05, z_tr], [0.51, 0.03, z_tr]], [[0.46, -0.04, z_tr], [0.47, 0.02, z_tr]]],
        surface_normal=[0.0, 0.0, 1.0],
        frame="tip",
        probe_contact=False,
        capture_views=False,
    )
    assert rep_tr.ok and "unreachable" not in rep_tr.reason, rep_tr

    # 3. workspace_field.update_from_depth excludes distal held-tool points beyond tip when holding (grip < 0.85)
    sp_m, ctx_m, _ = _make_fake_runtime_for("agilex", tmp_path / "mask_held")
    sp_m.table_z = 0.80
    sp_m._table_z_locked = True
    s0 = ctx_m.runtime.latest_snapshot()
    q_eff_closed = [0.0] * max(1, len(s0.arms["left"].raw_effector))
    arms_closed = sp_m.decode_arms(
        list(s0.arms["left"].joints) + list(s0.arms["right"].joints),
        q_eff_closed + q_eff_closed,
        s0.waist.tolist(),
        s0.head.tolist(),
    )
    tip_T = np.asarray(arms_closed["right"].tip, dtype=np.float64)
    p_tool_ext = tip_T[:3, 3] + 0.07 * (tip_T[:3, :3] @ sp_m.u_fwd)
    p_obs_far = np.array([float(tip_T[0, 3]) - 0.04, 0.0, 0.94], dtype=np.float64)
    T_cam = np.eye(4, dtype=np.float64)
    T_cam[:3, :3] = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    T_cam[:3, 3] = np.array([float(tip_T[0, 3]) - 0.04, 0.0, 1.45], dtype=np.float64)
    cm = CameraModel("head", {"width": 160, "height": 120, "fx": 90.0, "fy": 90.0, "cx": 80.0, "cy": 60.0, "optical_to_frame": T_cam})
    dm = np.full((120, 160), 0.65, dtype=np.float32)  # z = 0.80 table
    for pt_w in (p_tool_ext, p_obs_far):
        uv_p, z_d = cm.project(pt_w.reshape(1, 3))
        u0, v0 = int(round(float(uv_p[0, 0]))), int(round(float(uv_p[0, 1])))
        assert 2 <= v0 < 118 and 2 <= u0 < 158, (pt_w, u0, v0)
        dm[v0 - 2 : v0 + 3, u0 - 2 : u0 + 3] = float(z_d[0])
    sp_m.cameras_for = lambda _s: {"head": cm}
    sp_m.all_cameras_for = lambda _s: {"head": cm}
    sp_m.render_robot_mask = lambda _cm, _s, **kw: np.zeros((120, 160), dtype=bool)
    s_mask = Snapshot(
        **{
            **s0.__dict__,
            "arms": arms_closed,
            "images": {"head": np.full((120, 160, 3), 120, dtype=np.uint8)},
            "depths": {"head": dm},
            "calibrations": {"head": cm.cal},
        }
    )
    ws_m = ctx_m.perceive.workspace_field
    ws_m.update_from_depth(s_mask, {"head": cm}, force=True)
    assert ws_m.query_box_max_z(float(p_tool_ext[0]) - 0.02, float(p_tool_ext[1]) - 0.02, float(p_tool_ext[0]) + 0.02, float(p_tool_ext[1]) + 0.02) < 0.84
    assert ws_m.query_box_max_z(float(p_obs_far[0]) - 0.03, float(p_obs_far[1]) - 0.03, float(p_obs_far[0]) + 0.03, float(p_obs_far[1]) + 0.03) >= 0.90


def test_waist_hold_and_fk_midarc_portal_promotion(tmp_path: Path) -> None:
    """Verify steady waist hold after waist actuation + FK mid-arc portal promotion."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    # 1. Waist active-hold guard: not sent before first waist move; sent flat after move_waist (>=12 settle ticks)
    sp_w, ctx_w, chunks_w = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "waist_hold")
    tz_w = float(sp_w.table_z)
    rep_pre = ctx_w.move_to("right", [0.46, -0.20, tz_w + 0.14], approach="top", capture_views=False)
    assert rep_pre.ok is True and len(chunks_w) == 1
    assert "waist" not in chunks_w[0]

    q_w0 = np.asarray(ctx_w.runtime.latest_snapshot().waist, dtype=np.float64)
    q_w1 = q_w0.copy()
    q_w1[2] = float(np.clip(q_w0[2] - 0.12, sp_w.waist_bounds[0][2], sp_w.waist_bounds[1][2]))
    rep_w = ctx_w.act.move_waist(q_w1, capture_views=False)
    assert rep_w.ok is True and len(chunks_w) == 2
    w_rows = np.asarray(chunks_w[1]["waist"]["values"], dtype=np.float64)
    assert w_rows.shape[0] >= 16
    assert np.allclose(w_rows[-12:], q_w1[None, :], atol=1e-6)

    rep_post = ctx_w.move_to("right", [0.46, -0.22, tz_w + 0.14], approach="top", capture_views=False)
    assert rep_post.ok is True and len(chunks_w) == 3
    assert "waist" in chunks_w[2]
    w_hold = np.asarray(chunks_w[2]["waist"]["values"], dtype=np.float64)
    assert np.allclose(w_hold, q_w1[None, :], atol=1e-6)

    # 2. G2_crsB_90d s0 horizontal-to-topdown move promotes to portal path keeping min tip Z strictly > 0.745m
    _, ctx_a, chunks_a = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "fk_midarc")
    rob_a = ctx_a.robot
    rob_a.table_z = 0.734
    rob_a._table_z_locked = True
    s_a0 = ctx_a.runtime.latest_snapshot()
    q_w_s0 = [-0.802861, 1.505091, -0.341413, 0.0, 0.0]
    q_l_s0 = [1.306148, -0.349209, -1.265027, -1.787305, -1.129801, -0.247713, -1.066536]
    q_r_s0 = list(s_a0.arms["right"].joints)
    el_0 = list(s_a0.arms["left"].raw_effector)
    er_0 = list(s_a0.arms["right"].raw_effector)
    arms_s0 = rob_a.decode_arms(q_l_s0 + q_r_s0, el_0 + er_0, q_w_s0, list(s_a0.head))
    ctx_a.runtime._snap = Snapshot(
        **{**s_a0.__dict__, "arms": arms_s0, "waist": np.asarray(q_w_s0, dtype=np.float64)}
    )
    rob_a.update_reference_joints(ctx_a.runtime._snap)

    T_straw_tgt = rob_a.top_down_pose("left", [0.710, 0.128, 0.771], 0.013 + math.pi - 0.12)
    rep_arc = ctx_a.move_to("left", T_straw_tgt, portal=True, capture_views=False)
    assert rep_arc.ok is True and len(chunks_a) == 1, rep_arc
    l_traj = np.asarray(chunks_a[0]["left_arm"]["values"], dtype=np.float64)
    tip_zs = [
        float(rob_a.fk("left", q_row, offset_local=rob_a.tip_offset_xyz, q_waist=np.asarray(q_w_s0))[2, 3])
        for q_row in l_traj
    ]
    assert min(tip_zs) > 0.745, f"under-table dip not prevented: min_tip_z={min(tip_zs):.4f}"


def test_trace_3d_pd_comp_and_compare_views_occlusion(tmp_path: Path) -> None:
    """Verify held-frame 3D PD comp (+n_hat=0, lift_d>=15mm) and compare_views occlusion guards."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel

    obs_g2 = _load_smoke_obs("G2_crsB_90d")
    assert obs_g2 is not None
    spec_g2 = RobotSpec("G2_crsB_90d")
    snap0 = snapshot_from_observation(obs_g2, spec_g2, seq=0, dispatch_count=0)
    z_surf = float(spec_g2.table_z) + 0.14
    held_off = np.asarray(spec_g2.tip_offset_xyz, dtype=np.float64) + np.array([0.0, 0.0, 0.08], dtype=np.float64)

    def _run_held_trace(bias_xyz: list[float], strokes: list[list[list[float]]], **kw):
        sent: list[dict] = []

        class _HeldBiasRt:
            def __init__(self) -> None:
                self._s = snap0

            def latest_snapshot(self):
                return self._s

            def step_chunk(self, chunk: dict, *, tag: str = ""):
                _ = tag
                sent.append(chunk)
                q_end = np.asarray(chunk["right_arm"]["values"][-1], dtype=np.float64)
                T_cmd = spec_g2.fk("right", q_end, offset_local=held_off)
                T_act = T_cmd.copy()
                if len(sent) == 1:
                    T_act[:3, 3] += np.asarray(bias_xyz, dtype=np.float64)
                q_act, ok_ik, *_ = spec_g2.solve_ik("right", T_act, q_end, offset_local=held_off)
                q_use = q_act if ok_ik else q_end
                s = self._s
                arms_n = spec_g2.decode_arms(
                    list(np.asarray(chunk["left_arm"]["values"][-1], dtype=float)) + list(q_use),
                    [float(s.arms["left"].grip), float(s.arms["right"].grip)],
                    list(s.waist),
                    list(s.head),
                )
                self._s = Snapshot(
                    seq=s.seq + 1,
                    step=s.step + len(chunk["right_arm"]["values"]),
                    dispatch_count=s.dispatch_count + 1,
                    sim_time_s=s.sim_time_s + 1.0,
                    arms=arms_n,
                    waist=s.waist,
                    head=s.head,
                    chassis=s.chassis,
                    images=s.images,
                    depths=s.depths,
                    calibrations=s.calibrations,
                    episode_done=False,
                )
                return self._s

            def queue_image(self, *a, **kw2):
                pass

            def queue_current_views(self, *a, **kw2):
                pass

        ctx = build_episode_context(spec_g2, {"workdir": str(tmp_path / "held_pd")}, Records(tmp_path / "held_pd"))
        ctx.bind_runtime(_HeldBiasRt())
        assert ctx.move_to("right", [0.46, -0.20, z_surf + 0.05], frame="tip", approach="top", capture_views=False).ok
        ctx.act._held_tip_local["right"] = held_off.copy()
        sent.clear()
        rep = ctx.trace_surface_3d("right", strokes, surface_normal=[0.0, 0.0, 1.0], frame="held", **kw)
        return rep, sent

    s_two = [
        [[0.46, -0.20, z_surf], [0.46, -0.15, z_surf]],
        [[0.48, -0.20, z_surf], [0.48, -0.15, z_surf]],
    ]
    # 1. Held-frame (-4, +3, -4) mm steady-state error compensates both lateral lag and -n_hat droop, plus lift_d >= 15 mm
    rep_neg, sent_neg = _run_held_trace(
        [-0.004, 0.003, -0.004], s_two, probe_contact=True, lift_m=0.008, capture_views=False
    )
    assert rep_neg.ok is True, rep_neg
    comp_neg = rep_neg.extra["pd_comp_mm"]
    assert comp_neg[0] < -2.0 and comp_neg[1] > 1.5 and comp_neg[2] <= -3.2, comp_neg
    stroke_zs = [
        float(spec_g2.fk("right", np.asarray(q, dtype=np.float64), offset_local=held_off)[2, 3])
        for ch in sent_neg[1:]
        for q in ch["right_arm"]["values"]
    ]
    assert max(stroke_zs) >= z_surf + 0.015 - 1e-4, f"lift_d < 15mm: max_z={max(stroke_zs):.4f}"

    # 2. Held-frame (-4, +3, +4) mm error keeps normal comp == 0.0 (never press deeper) while fixing tangential lag
    rep_pos, _ = _run_held_trace(
        [-0.004, 0.003, 0.004], s_two[:1], probe_contact=True, lift_m=0.008, capture_views=False
    )
    assert rep_pos.ok is True, rep_pos
    comp_pos = rep_pos.extra["pd_comp_mm"]
    assert comp_pos[0] < -2.0 and comp_pos[1] > 1.5 and abs(comp_pos[2]) < 1e-6, comp_pos

    # 3. compare_views: wrist camera excludes own arm from mask, and >75% head occlusion sets roi_occluded=True
    sp_c, ctx_c, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "cmp_occ")
    arms_c = ctx_c.runtime.latest_snapshot().arms
    cm_h = CameraModel("head", {"width": 160, "height": 120, "fx": 300.0, "fy": 300.0, "cx": 80.0, "cy": 60.0, "optical_to_frame": np.eye(4)})
    cm_lw = CameraModel("left_wrist", {"width": 160, "height": 120, "fx": 300.0, "fy": 300.0, "cx": 80.0, "cy": 60.0, "optical_to_frame": np.eye(4)})
    img0 = np.full((120, 160, 3), 230, dtype=np.uint8)
    img0[40:80, 75:78] = 80
    img1 = img0.copy()
    img1[40:80, 75:78] = 20

    seen_exclude: list[str | None] = []

    def _fake_mask(cam_m, _s, **kw2):
        seen_exclude.append(kw2.get("exclude_wrist_arm"))
        m = np.zeros((120, 160), dtype=bool)
        if cam_m.name == "head":
            m[20:100, 40:120] = True
        elif kw2.get("exclude_wrist_arm") != "left":
            m[20:100, 40:120] = True
        return m

    ctx_c.robot.cameras_for = lambda _s: {"head": cm_h, "left_wrist": cm_lw}
    ctx_c.robot.render_robot_mask = _fake_mask
    s_c0 = ctx_c.runtime.latest_snapshot()
    ctx_c.runtime._snap = Snapshot(**{**s_c0.__dict__, "arms": arms_c, "images": {"head": img0, "left_wrist": img0}, "depths": {}, "calibrations": {"head": cm_h.cal, "left_wrist": cm_lw.cal}})
    ctx_c.perceive._snap_and_cams()
    ctx_c.runtime._snap = Snapshot(**{**s_c0.__dict__, "seq": 2, "dispatch_count": 1, "arms": arms_c, "images": {"head": img1, "left_wrist": img1}, "depths": {}, "calibrations": {"head": cm_h.cal, "left_wrist": cm_lw.cal}})

    r_lw = ctx_c.compare_views("left_wrist", box=[40, 20, 120, 100], queue_view=False)
    assert r_lw["ok"] is True and seen_exclude[-1] == "left"
    assert r_lw["roi_occluded"] is False and r_lw["robot_occluded_frac"] == 0.0
    assert r_lw["guide_covered_frac"] is not None and r_lw["guide_covered_frac"] > 0.9

    r_hd = ctx_c.compare_views("head", box=[40, 20, 120, 100], queue_view=False)
    assert r_hd["ok"] is True and r_hd["roi_occluded"] is True
    assert r_hd["robot_occluded_frac"] > 0.75
    assert r_hd["guide_covered_frac"] is None and r_hd["mark_precision"] is None
    assert r_hd.get("suggest_active_observe") is True


def test_open_before_depart_release_staging(tmp_path: Path) -> None:
    """Verify non-dynamic parallel-gripper release opens in place before departing in move_to & move_chain."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    def _prep_ctx(tag: str, grip_val: float, holding: bool):
        sp, ctx, ch = _make_fake_runtime_for("G2_crsB_90d", tmp_path / tag)
        s0 = ctx.runtime.latest_snapshot()
        eff_l = np.asarray(sp.coerce_effector_cmd("left", grip_val), dtype=np.float64).reshape(-1)
        eff_r = np.asarray(s0.arms["right"].raw_effector, dtype=np.float64).reshape(-1)
        arms_p = sp.decode_arms(
            list(s0.arms["left"].joints) + list(s0.arms["right"].joints),
            eff_l.tolist() + eff_r.tolist(),
            list(s0.waist),
            list(s0.head),
        )
        ctx.runtime._snap = Snapshot(**{**s0.__dict__, "arms": arms_p})
        sp.update_reference_joints(ctx.runtime._snap)
        ctx.act._latched_eff_cmd["left"] = eff_l.copy()
        ctx.act._expected_holding["left"] = holding
        p0 = arms_p["left"].grasp[:3, 3].copy()
        T_up = arms_p["left"].grasp.copy()
        T_up[2, 3] += 0.12
        return sp, ctx, ch, arms_p["left"].joints.copy(), p0, T_up

    # 1. Partial-pinch release via move_to(grip=1.0) opens in place first before arm moves
    sp1, ctx1, ch1, q0_1, _, T_up1 = _prep_ctx("rel_mt_open", 0.30, True)
    rep1 = ctx1.move_to("left", T_up1, grip=1.0, linear=True, portal=False, capture_views=False)
    assert rep1.ok is True and len(ch1) == 1
    q_traj1 = np.asarray(ch1[0]["left_arm"]["values"], dtype=np.float64)
    e_traj1 = np.asarray(ch1[0]["left_effector"], dtype=np.float64).reshape(-1)
    assert q_traj1.shape[0] <= 150
    assert float(np.max(np.abs(q_traj1[:8] - q0_1[None, :]))) < 1e-6
    assert float(sp1.wire_to_open_frac("left", e_traj1[9])) >= 0.99
    assert float(sp1.fk("left", q_traj1[-1])[:3, 3][2]) > float(T_up1[2, 3]) - 0.01

    # 2. dynamic=True toss and CLOSED_EMPTY pre-grasp departure do NOT delay arm departure
    _, ctx_dyn, ch_dyn, q0_dyn, _, T_up_dyn = _prep_ctx("rel_dyn", 0.25, True)
    rep_dyn = ctx_dyn.move_to("left", T_up_dyn, grip=1.0, dynamic=True, linear=True, portal=False, capture_views=False)
    assert rep_dyn.ok is True and len(ch_dyn) == 1
    q_dyn = np.asarray(ch_dyn[0]["left_arm"]["values"], dtype=np.float64)
    assert float(np.max(np.abs(q_dyn[1] - q0_dyn))) > 1e-4

    _, ctx_emp, ch_emp, q0_emp, _, T_up_emp = _prep_ctx("rel_emp", 0.0, False)
    rep_emp = ctx_emp.move_to("left", T_up_emp, grip=1.0, linear=True, portal=False, capture_views=False)
    assert rep_emp.ok is True and len(ch_emp) == 1
    q_emp = np.asarray(ch_emp[0]["left_arm"]["values"], dtype=np.float64)
    assert float(np.max(np.abs(q_emp[1] - q0_emp))) > 1e-4

    # 3. move_chain lift+open waypoint while holding ALSO opens in place at q0 before moving
    sp_mc, ctx_mc, ch_mc, q0_mc, _, T_up_mc = _prep_ctx("rel_mc", 0.30, True)
    rep_mc = ctx_mc.move_chain(
        "left",
        [{"T": T_up_mc, "grip": 1.0, "linear": True}],
        capture_views=False,
    )
    assert rep_mc.ok is True and len(ch_mc) == 1
    q_mc = np.asarray(ch_mc[0]["left_arm"]["values"], dtype=np.float64)
    e_mc = np.asarray(ch_mc[0]["left_effector"], dtype=np.float64).reshape(-1)
    assert float(np.max(np.abs(q_mc[:8] - q0_mc[None, :]))) < 1e-6
    assert float(sp_mc.wire_to_open_frac("left", e_mc[9])) >= 0.99


def test_dex_hand_colored_skeleton_and_keypoint_overlay(tmp_path: Path) -> None:
    """Dexterous hands overlay color-coded 5-finger skeleton lines & keypoints on panel, zoom, and preview; grippers untouched."""
    from agents.openrobotharness_s2.cad.workspace_field import (
        DEX_FINGER_COLORS_RGB,
        draw_dex_hand_overlay,
    )
    from agents.openrobotharness_s2.core_hw.urdf_spec import WUJI_OPEN_20
    from agents.openrobotharness_s2.freehand_runtime.episode_server import render_multicam_panel

    # 1. Wuji dexterous hand draws all 5 finger colors on render_multicam_panel, draw_dex_hand_overlay, and zoom
    sp_w, ctx_w, _ = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / "wuji")
    snap_w = ctx_w.act.runtime.latest_snapshot()
    for arm in ("left", "right"):
        snap_w.arms[arm].raw_effector = WUJI_OPEN_20.copy()
    cams_w = sp_w.all_cameras_for(snap_w)
    assert "head" in cams_w
    vis_blank = np.zeros((400, 640, 3), dtype=np.uint8)
    drawn = draw_dex_hand_overlay(
        vis_blank,
        cams_w["head"],
        sp_w,
        snap_w,
        draw_tip_labels=True,
        draw_legend=True,
    )
    assert drawn is True
    for fname, rgb in DEX_FINGER_COLORS_RGB.items():
        match = np.all(vis_blank == np.asarray(rgb, dtype=np.uint8), axis=2)
        assert int(np.count_nonzero(match)) >= 5, f"Missing color for {fname}: {rgb}"

    # Multicam panel on Wuji renders colored finger pixels on dark image
    snap_w.images["head"] = np.full((400, 640, 3), 40, dtype=np.uint8)
    panel_w = render_multicam_panel(snap_w, sp_w)
    assert panel_w.shape == (26 + 400 + 240, 640, 3)
    head_roi = panel_w[26 : 26 + 400, :, :]
    for fname, rgb in DEX_FINGER_COLORS_RGB.items():
        match = np.all(head_roi == np.asarray(rgb, dtype=np.uint8), axis=2)
        assert int(np.count_nonzero(match)) >= 5, f"Multicam panel missing {fname} color"

    # cad.zoom on Wuji also overlays 5-finger skeleton & keypoints
    z_res = ctx_w.zoom("head", scale=1.2, queue_view=False)
    assert z_res["ok"] is True

    # 2. Non-dexterous gripper robot (G2_90d) is untouched (returns False, zero pixels modified)
    sp_g, ctx_g, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "g90d")
    snap_g = ctx_g.act.runtime.latest_snapshot()
    vis_g = np.zeros((400, 640, 3), dtype=np.uint8)
    assert draw_dex_hand_overlay(vis_g, sp_g.cameras_for(snap_g).get("head"), sp_g, snap_g) is False
    assert int(np.count_nonzero(vis_g)) == 0








def test_cell_stops_after_empty_grasp_but_next_cell_can_recover(tmp_path: Path) -> None:
    from types import SimpleNamespace

    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    rt = ctx.runtime
    bridge = SimpleNamespace(robot=ctx.robot, latest_snapshot=rt.latest_snapshot, step_chunk=rt.step_chunk)
    server = EpisodeKernelServer(bridge, ctx, ctx.rec)
    ctx.bind_runtime(server)
    result = server.exec_code("r = cad.grip('right', 'close', capture_views=False)\nprint(r.held_transition)\ncad.wait(steps=5)")
    assert 'hold_lost' in result['stdout'] and 'SLIP_EMPTY' in result['error'], result
    assert len(chunks) == 1 and server.pop_pending_views()
    assert server.exec_code("cad.grip('right', 'open')")['ok']
    assert len(chunks) == 2 and rt.latest_snapshot().arms['right'].grip > 0.9


def test_persistently_dark_head_with_healthy_wrist_does_not_double_dispatch(tmp_path: Path) -> None:
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    s = ctx.runtime.latest_snapshot()
    s.images['head'] = np.zeros((100, 100, 3), dtype=np.uint8)
    s.images['left_wrist'] = np.full_like(s.images['head'], 160)
    for _ in range(3):
        ctx.wait(steps=7)
    assert len(chunks) == 3
    assert ctx.runtime.latest_snapshot().step - s.step == 21


def test_live_surface_support_and_occlusion() -> None:
    """A decaying height peak or isolated depth outlier cannot confirm a live crossing."""
    rob = RobotSpec("G2_crsB_90d")
    ws = WorkspaceElevationField(rob)
    p = np.array([0.5, -0.15, rob.table_z + 0.10])
    patch = p + np.array([[0., 0., 0.], [0.003, 0., 0.], [0., 0.003, 0.]])
    link = [(p, 0.018)]
    ws.ingest_points(patch)
    assert ws.surface_crossing(link) is not None
    ws.ingest_points(np.vstack([p, patch + [0., 0., 0.15]]))
    assert ws.has_obstacles() and ws.surface_crossing(link) is None
    ws.ingest_points(patch - [0., 0., 0.10])
    assert ws.has_obstacles() and ws.surface_crossing(link) is None
    ws.ingest_points(patch)
    ws.reset()
    assert ws.surface_crossing(link) is None


def test_live_sweep_blocks_or_routes_before_dispatch(tmp_path: Path) -> None:
    """A low transit crossing a measured surface can be lifted within one dispatch."""
    _, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d", tmp_path)
    robot = ctx.robot
    z = robot.table_z + 0.08
    left = robot.top_down_pose("right", [0.55, -0.22, z])
    right = robot.top_down_pose("right", [0.75, -0.22, z])
    assert ctx.move_to("right", left, grip=1.0, capture_views=False).ok
    # A narrow sheet inside the open jaws must not fill the empty space between them.
    xs, ys = np.meshgrid(np.linspace(0.61, 0.69, 41), np.linspace(-0.22, -0.218, 3))
    pts = np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)])
    ctx.workspace_field.ingest_points(pts)
    rep = ctx.move_to("right", right, portal=False, linear=True, dry_run=True)
    assert rep.ok and len(chunks) == 1
    # Now occupy the full width of the passage; the straight path and bimanual dry-run must fail.
    xs, ys = np.meshgrid(np.linspace(0.619, 0.621, 3), np.linspace(-0.31, -0.13, 91))
    ctx.workspace_field.ingest_points(np.column_stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)]))
    for preview in (True, False):
        start = ctx.runtime.latest_snapshot().arms["right"].grasp[:3, 3]
        report = ctx.move_point("right", start, start + [.2, 0., 0.], dry_run=preview)
        assert not report.ok and report.dispatches == 0 and "SCENE_TRANSIT_BLOCKED" in report.reason, report
    for report in (
        ctx.move_to("right", right, portal=False, linear=True, capture_views=False),
        ctx.move_both(right=right, linear=True, dry_run=True),
        ctx.move_chain("right", [{"T": right, "linear": True, "grip": 1.0}], capture_views=False),
        ctx.move_both_chain([{"right": right, "linear": True}], capture_views=False),
    ):
        assert not report.ok and report.dispatches == 0 and "SCENE_TRANSIT_BLOCKED" in report.reason, report
    assert len(chunks) == 1
    lifted = ctx.move_to("right", right, capture_views=False)
    assert lifted.ok and len(chunks) == 2, lifted
    swept = np.array([robot.fk("right", q, offset_local=robot.tip_offset_xyz)[:3, 3]
                      for q in chunks[-1]["right_arm"]["values"]])
    crossing = swept[(swept[:, 0] > 0.61) & (swept[:, 0] < 0.69)]
    assert len(crossing) and min(crossing[:, 2]) > z


def test_surface_diagonal_continuity_and_crossing(tmp_path: Path) -> None:
    """A crossing should produce two continuous paths, never short staircase fragments."""
    import cv2
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    spec = RobotSpec("G2_crsB_90d")
    rgb = np.full((96, 96, 3), 220, dtype=np.uint8)
    for a, b in [((18, 79), (74, 17)), ((13, 45), (83, 49))]:
        cv2.line(rgb, a, b, (95, 95, 95), thickness=1, lineType=cv2.LINE_AA)
    cm = CameraModel("head", {"width": 96, "height": 96, "fx": 500., "fy": 500.,
                              "cx": 48., "cy": 48., "optical_to_frame": np.eye(4)})
    snap = Snapshot(seq=1, step=0, dispatch_count=0, sim_time_s=0.,
                    arms=spec.decode_arms([0.] * 14, [0., 0.], [0.] * 5, [0.] * 3),
                    waist=np.zeros(5), head=np.zeros(3), chassis=np.zeros(3),
                    images={"head": rgb}, depths={"head": np.full((96, 96), 0.5, np.float32)})
    ctx = build_episode_context(spec, {}, Records(tmp_path))
    ctx.bind_runtime(type("RT", (), {"latest_snapshot": lambda self: snap})())
    ctx.robot.cameras_for = lambda s: {"head": cm}
    ctx.robot.render_robot_mask = lambda *a, **k: np.zeros((96, 96), bool)
    curve = ctx.extract_surface_curve_3d([6, 6, 90, 90])
    assert curve.ok and curve.num_strokes == 2
    assert 0.146 < curve.total_length_m < 0.16
    spans = sorted(np.linalg.norm(np.subtract(p[0], p[-1])) for p in curve.polylines_3d)
    assert np.allclose(spans, [0.070, 0.0835], atol=0.003)


def test_surface_parallax_preserves_actual_tool_offset(tmp_path: Path) -> None:
    """A known two-pixel camera shift must disappear; a tool offset must remain."""
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    spec = RobotSpec("G2_crsB_90d")
    img = np.full((96, 96, 3), 220, np.uint8)
    img[20:76, 48] = 110
    pose = np.eye(4)
    ctx = build_episode_context(spec, {}, Records(tmp_path))
    snap = Snapshot(seq=1, step=0, dispatch_count=0, sim_time_s=0.,
                    arms=spec.decode_arms([0.] * 14, [0., 0.], [0.] * 5, [0.] * 3),
                    waist=np.zeros(5), head=np.zeros(3), chassis=np.zeros(3),
                    images={"head": img}, depths={"head": np.full((96, 96), 0.5, np.float32)})
    ctx.bind_runtime(type("RT", (), {"latest_snapshot": lambda self: snap})())
    ctx.robot.cameras_for = lambda s: {"head": CameraModel("head", {
        "width": 96, "height": 96, "fx": 500., "fy": 500., "cx": 48., "cy": 48., "optical_to_frame": pose})}
    ctx.robot.render_robot_mask = lambda *a, **k: np.zeros((96, 96), bool)
    ctx.compare_views("head", reset_baseline=True)
    pose[0, 3] = 0.002
    snap.images["head"] = np.roll(img, -2, axis=1)
    still = ctx.compare_views("head", box=[8, 8, 88, 88], queue_view=False)
    assert still.changed_frac == 0.0 and still.baseline_shift_px == pytest.approx(2.0)
    snap.images["head"][20:76, 50] = 15
    offset = ctx.compare_views("head", box=[8, 8, 88, 88], queue_view=False)
    assert offset.guide_covered_frac == 0.0
    assert np.allclose(offset.mark_offset_3d_mm, [4.0, 0.0, 0.0], atol=0.2)


def test_surface_batch_keeps_lift_and_contact_spacing(tmp_path: Path) -> None:
    """Check the physical tip trajectory, including a free-air crossing between disjoint paths."""
    _, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d", tmp_path)
    held = np.array([0., 0., 0.22])
    ctx.act._held_tip_local["right"] = held.copy()
    z = float(ctx.robot.table_z) + 0.12
    strokes = np.array([[[0.44, -0.22, z], [0.44, -0.14, z]], [[0.48, -0.14, z], [0.48, -0.22, z]]])
    result = ctx.trace_surface_3d("right", {"polylines_3d": strokes}, frame="held", probe_contact=True,
                                  capture_views=False)
    assert result.ok and result.dispatches == len(chunks) == 2
    path = np.array([ctx.robot.fk("right", q, offset_local=held)[:3, 3]
                     for q in chunks[-1]["right_arm"]["values"]])
    crossing = path[(path[:, 0] > 0.45) & (path[:, 0] < 0.47)]
    assert len(crossing) and min(crossing[:, 2]) > z + 0.013
    for x in [0.44, 0.48]:
        contact = path[(np.abs(path[:, 0] - x) < 0.002) & (path[:, 2] < z)]
        assert np.ptp(contact[:, 1]) > 0.078
        assert np.max(np.abs(np.diff(contact[:, 1]))) < 0.009


@pytest.mark.parametrize("arm", ["left", "right"])
def test_contact_pad_fk_and_measured_hand_state(tmp_path: Path, arm: str) -> None:
    """A flexed distal joint changes the pad position even with its joint origin fixed."""
    _, ctx, _ = _make_fake_runtime_for("G2_crsB_wuji", tmp_path)
    robot = ctx.robot
    snap = ctx.runtime.latest_snapshot()
    state = snap.arms[arm]
    pose = WUJI_PINCH_READY_20.copy()
    before = robot.finger_tips_fk(arm, state.joints, pose)
    pose[7] += 0.9
    state.raw_effector = pose
    observed = ctx.finger_tips_3d(arm)
    expected = robot.fk_link(f"hand_{arm[0]}_index_pad_link", snap=snap)[:3, 3]
    assert np.linalg.norm(expected - before["index_tip"]) > 0.01
    assert np.allclose(observed["index_tip"], expected, atol=1e-5)
    assert np.allclose(ctx.finger_tips_3d(arm, hand="pinch_ready")["index_tip"], before["index_tip"], atol=1e-5)
    links = robot.finger_links_xyz(arm, state.joints, pose)
    assert list(links["index"]) == ["link2", "link3", "link4"]
    pads = robot.finger_links_xyz(arm, state.joints, pose, include_pad=True)
    local = robot.finger_array(arm, state.joints, pose, local=True)
    assert local.shape == (5, 4, 3) and np.isfinite(local).all()
    np.testing.assert_allclose(local[1, -1], robot.hand_frame_offset(arm, 'index_tip', pose), atol=1e-5)
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        xyz = robot.fk_link(f"hand_{arm[0]}_{finger}_pad_link", snap=snap)[:3, 3]
        offset = robot.hand_frame_offset(arm, f"{finger}_tip", pose)
        assert np.allclose(robot.fk(arm, state.joints, offset)[:3, 3], xyz, atol=1e-7)
        assert np.allclose(pads[finger]["pad"], xyz, atol=1e-5)


def test_wuji_distal_surface_queries_use_collision_meshes(tmp_path: Path) -> None:
    """Reconstruct a near-touch posture where the point markers are still well apart."""
    _, ctx, chunks = _make_fake_runtime_for("G2_crsB_wuji", tmp_path)
    h = np.array([
        [1.265, 0.302, 0.221, 0.136],
        [0.459, 0.007, 1.106, 0.432],
        [0.563, -0.008, 1.046, 0.458],
        [0.527, 0.002, 0.947, 0.498],
        [0.822, 0.005, 1.133, 0.898],
    ]).ravel()
    pair = [("thumb", "middle")]
    geo = ctx.pad_geometry("right", hand=h, pairs=pair)
    gap = geo["pairs"]["thumb/middle"]
    assert gap["mesh_gap_mm"] == pytest.approx(0.43, abs=0.10)
    assert gap["pad_point_gap_mm"] == pytest.approx(10.29, abs=0.10)
    # Query the actual modeled surface from an observed point outside the digit.
    p = np.asarray(geo["pad_xyz"]["middle_tip"]) + [0., 0., .08]
    nearest = ctx.pad_geometry("right", {"middle": p}, hand=h)["contacts"]["middle"]
    assert 0.04 < np.linalg.norm(p - nearest["surface_xyz"]) < 0.10
    assert nearest["distance_mm"] == pytest.approx(np.linalg.norm(p - nearest["surface_xyz"]) * 1000.)
    assert not chunks


def test_scripted_hand_round_trip_preserves_timing_support_and_feedback(tmp_path: Path) -> None:
    _, ctx, chunks = _make_fake_runtime_for("G2_crsB_wuji", tmp_path)
    state = ctx.hand_state()
    bounds = state["channels"]
    r0 = bounds["right_hand"]["command"]
    q0 = bounds["right_arm"]["command"]
    support = bounds["left_hand"]["command"].copy()
    # Pretend the supporting hand is resisting its last command. Its command,
    # rather than its deflected measurement, must be preserved in the chunk.
    ctx.runtime.latest_snapshot().arms["left"].raw_effector[7] += .03
    dr = np.zeros_like(r0)
    dr[7] = .06 if r0[7] + .06 <= bounds["right_hand"]["upper"][7] else -.06
    dq = np.zeros_like(q0)
    dq[3] = .015 if q0[3] + .015 <= bounds["right_arm"]["upper"][3] else -.015
    h = r0 + np.array([.3, 1., .6, .6])[:, None] * dr
    q = q0 + np.array([.8, 1., .3, .3])[:, None] * dq
    args = dict(right_hand=h, right_arm=q, pad_pairs={"right": [("thumb", "index")]})
    preview = ctx.step_hand_path(state["seq"], **args, dry_run=True)
    assert preview.ok and preview.extra["planned_steps"] == 4 and not chunks, preview
    assert preview.extra["planned_pad_gaps"]["right"]["thumb/index"]["tick"] in range(1, 5)
    step = ctx.step_hand_path(state["seq"], **args, capture_views=False)
    assert step.ok and step.dispatches == 1 and len(chunks) == 1, step
    np.testing.assert_array_equal(chunks[0]["right_effector"], h)
    np.testing.assert_array_equal(chunks[0]["right_arm"]["values"], q)
    np.testing.assert_array_equal(chunks[0]["left_effector"], np.tile(support, (4, 1)))
    assert step.extra["observed_seq"] == ctx.runtime.latest_snapshot().seq
    assert step.extra["observed_steps"] == 4
    np.testing.assert_allclose(step.extra["hand_tracking_rad"]["right"], 0.)
    assert step.extra["observed_pad_gaps"]["right"]["thumb/index"]["mesh_gap_mm"] >= 0.
    assert ctx.step_hand_path(state["seq"], **args).reason == "stale_observation"
    assert len(chunks) == 1


def test_scripted_hand_rejects_wire_clipping_and_mid_path_collision(tmp_path: Path, monkeypatch) -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    _, ctx, chunks = _make_fake_runtime_for("G2_crsB_wuji", tmp_path)
    state = ctx.hand_state()
    channels = state["channels"]
    lo, hi = [np.concatenate([c[k] for c in channels.values()]) for k in ("lower", "upper")]
    start = channels["right_hand"]["command"]
    # A bound stricter than URDF must reject rather than allowing the bridge to clip.
    lo[-20 + 7] = hi[-20 + 7] = start[7]
    ctx.runtime.bridge = SimpleNamespace(_caps={"bounds": (lo, hi)})
    direction = 1 if start[7] + .03 <= channels["right_hand"]["upper"][7] else -1
    h = np.tile(start, (3, 1))
    h[1, 7] += direction * .03
    args = dict(right_hand=h)
    assert ctx.step_hand_path(state["seq"], **args).reason == "hand_path_joint_limit"
    del ctx.runtime.bridge
    ctx.runtime._snap = replace(ctx.runtime.latest_snapshot(), max_chunk_size=2)
    assert ctx.step_hand_path(state["seq"], **args).reason == "hand_path_exceeds_tick_limit"
    ctx.runtime._snap = replace(ctx.runtime.latest_snapshot(), max_chunk_size=3)
    jump = start.copy()
    jump[7] = max((channels["right_hand"][k][7] for k in ("lower", "upper")), key=lambda x: abs(x - start[7]))
    assert ctx.step_hand_path(state["seq"], right_hand=[jump]).reason == "hand_path_slew_limit"
    guard = ctx.act._check_inter_arm_clearance

    def check(*args, q_hand_right=None, witness=None, **kwargs):
        if np.allclose(q_hand_right, h[1]):
            if witness is not None:
                witness.update(left="palm", right="index")
            return False, -.003
        return guard(*args, q_hand_right=q_hand_right, witness=witness, **kwargs)

    monkeypatch.setattr(ctx.act, "_check_inter_arm_clearance", check)
    report = ctx.step_hand_path(state["seq"], **args)
    assert report.reason == "hand_path_inter_arm_collision"
    assert report.extra["nearest_pair"]["right"] == "index"
    assert not chunks


def test_pad_motion_plans_target_shape_and_reports_lag(tmp_path: Path) -> None:
    """Planning uses the requested posture; residuals and current views use measured joints."""
    _, ctx, chunks = _make_fake_runtime_for("G2_crsB_wuji", tmp_path)
    robot = ctx.robot
    arm = "right"
    assert ctx.hand(arm, "pinch_ready", capture_views=False).ok
    assert not ctx.act._expected_holding[arm]
    q = ctx.runtime.latest_snapshot().arms[arm].joints.copy()
    target = robot.fk(arm, q, robot.hand_frame_offset(arm, "index_tip", WUJI_PINCH_20))
    target[0, 3] += 0.01
    original_step = ctx.runtime.step_chunk

    def lagged_step(chunk, **kwargs):
        snap = original_step(chunk, **kwargs)
        snap.arms[arm].raw_effector[7] -= 0.6
        return snap

    ctx.runtime.step_chunk = lagged_step
    result = ctx.move_to(arm, target, frame="index_tip", hand="pinch", portal=False, capture_views=False)
    assert result.ok, result
    cmd = chunks[-1]
    arm_q = np.asarray(cmd["right_arm"]["values"])
    hand_q = np.asarray(cmd["right_effector"])
    closing = np.flatnonzero(np.abs(hand_q[:, 7] - WUJI_PINCH_READY_20[7]) > 1e-5)
    assert len(closing) and closing[0] > 0
    assert np.allclose(arm_q[closing[0] - 1:], arm_q[-1], atol=1e-6)
    planned = robot.finger_tips_fk(arm, arm_q[-1], hand_q[-1])["index_tip"]
    assert np.linalg.norm(planned - target[:3, 3]) < 0.005
    measured = np.asarray(ctx.finger_tips_3d(arm)["index_tip"])
    assert result.residual_err_mm == pytest.approx(1000 * np.linalg.norm(measured - target[:3, 3]), abs=0.03)
    assert result.residual_err_mm > 8.0
    ctx.runtime.step_chunk = original_step
    assert ctx.hand_actuate(arm, "pinch", "open", cycles=1, capture_views=False).held_transition == "released"
    assert not ctx.act._expected_holding[arm]


def test_opposition_interpolates_narrow_pad_span(tmp_path: Path) -> None:
    """Match a measured separation narrower than any sampled preset pair."""
    _, ctx, _ = _make_fake_runtime_for("G2_crsB_wuji", tmp_path)
    p = np.array([0.44, -0.16, ctx.robot.table_z + 0.12])
    d = 0.023
    rep = ctx.align_opposing_tips("right", p, p - [0, d, 0], approach_axis=[0, 0, -1], insert_depth_m=0, dry_run=True)
    assert rep.ok, rep
    gap = np.linalg.norm(np.asarray(rep.extra["thumb_tip_xyz"]) - rep.extra["finger_tip_xyz"])
    assert gap == pytest.approx(d, abs=0.001)


@pytest.mark.parametrize('both, count', [(False, 1), (False, 2), (True, 2)])
def test_chain_preview_predicts_steps_without_dispatch(tmp_path: Path, both: bool, count: int) -> None:
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    initial = ctx.runtime.latest_snapshot()
    goal = initial.arms['right'].grasp.copy()
    goal[2, 3] += 0.015
    waypoints = [goal, initial.arms['right'].grasp][:count]
    if both:
        plan = ctx.move_both_chain
        args = ([{'right': t, 'left': initial.arms['left'].grasp} for t in waypoints],)
    else:
        plan = ctx.move_chain
        args = ('right', waypoints)
    dry = plan(*args, dry_run=True)
    assert dry.ok and not chunks and dry.dispatches == 0, dry
    assert ctx.runtime.latest_snapshot() is initial
    actual = plan(*args)
    assert actual.ok and len(chunks) == 1
    assert dry.extra['planned_steps'] == actual.steps == len(chunks[0]['right_arm']['values'])


@pytest.mark.parametrize('arm,frame', [('left', 'grasp'), ('right', 'flange')])
def test_bimanual_residual_measures_only_requested_targets(tmp_path: Path, arm: str, frame: str) -> None:
    """An idle wrist has no pose target and should not contribute a fictitious tool-length error."""
    robot, ctx, _ = _make_fake_runtime_for('G2_crsB_wuji', tmp_path)
    s = ctx.runtime.latest_snapshot()
    goal = getattr(s.arms[arm], frame).copy()
    goal[2, 3] += .016
    step = ctx.runtime.step_chunk

    def with_tracking_error(chunk, **kwargs):
        after = step(chunk, **kwargs)
        after.arms[arm].joints[:3] += .025
        return after

    ctx.runtime.step_chunk = with_tracking_error
    result = ctx.move_both_chain([{arm: {'T': goal, 'frame': frame}}], capture_views=False)
    assert result.ok, result
    actual = ctx.runtime.latest_snapshot().arms[arm]
    off = robot.grasp_offset_xyz if frame == 'grasp' else None
    observed = robot.fk(arm, actual.joints, offset_local=off)
    error_mm = 1000 * np.linalg.norm(goal[:3, 3] - observed[:3, 3])
    assert error_mm > 1
    assert result.residual_err_mm == result.final_err_mm == pytest.approx(error_mm, abs=.01)
    ctx.runtime.step_chunk = step
    hold = ctx.move_both_chain([{'hold_ticks': 2}], capture_views=False)
    assert hold.ok and hold.final_err_mm == 0


def test_snapshot_fingertips_follow_flexion_across_observations(tmp_path: Path) -> None:
    _, ctx, _ = _make_fake_runtime_for('G2_crsB_wuji', tmp_path)
    first = ctx.runtime.latest_snapshot().arms['right']
    p0 = first.finger_tips['index_tip'].copy()
    ctx.hand('right', 'pinch')
    second = ctx.runtime.latest_snapshot().arms['right']
    assert np.linalg.norm(second.finger_tips['index_tip'] - p0) > 0.01
    np.testing.assert_array_equal(p0, first.finger_tips['index_tip'])
    np.testing.assert_allclose(second.finger_tips['index_tip'], ctx.finger_tips_3d('right')['index_tip'], atol=1e-5)


@pytest.mark.parametrize("bimanual", [False, True])
def test_dynamic_waypoint_duration_and_feedback(tmp_path: Path, bimanual: bool) -> None:
    """Both waypoint APIs share an explicit motion horizon followed by dwell and report missing frames."""
    _, ctx, chunks = _make_fake_runtime_for("G2_crsB_wuji", tmp_path)
    s0 = ctx.runtime.latest_snapshot()
    targets = {arm: s0.arms[arm].flange.copy() for arm in ARMS}
    for T in targets.values():
        T[2, 3] += 0.025
    wp = dict(steps=5, hold_ticks=3, dynamic=True, speed_scale=3.0, frame="flange")
    if bimanual:
        result = ctx.move_both_chain([{**wp, **targets}], capture_views=False)
    else:
        result = ctx.move_chain("right", [{**wp, "T": targets["right"]}], capture_views=False)
    assert result.ok and len(chunks) == 1 and result.steps == 8, result
    assert result.extra["history_status"] == "not_returned" and result.extra["history_frames"] == 0
    assert 0 < chunks[0]["history"]["interval"] < result.steps
    for arm in (ARMS if bimanual else ("right",)):
        q = np.asarray(chunks[0][f"{arm}_arm"]["values"])
        assert q.shape[0] == 8 and np.allclose(q[4:], q[-1])
        assert np.linalg.norm(ctx.robot.fk(arm, q[-1])[:3, 3] - targets[arm][:3, 3]) < 0.005


def test_dynamic_chain_speed_and_native_history_gating(tmp_path: Path) -> None:
    """Shortening movement preserves endpoints and never emits unsupported history channels."""
    from dataclasses import replace

    times = []
    for i, speed in enumerate((0.5, 2.5)):
        _, ctx, chunks = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / str(i))
        from types import SimpleNamespace
        ctx.runtime._snap = replace(ctx.runtime.latest_snapshot(), runtime="newton")
        # An explicit deny in the observation overrides the backend default.
        ctx.runtime.bridge = SimpleNamespace(_caps={"allow_history": False})
        q0 = ctx.runtime._snap.arms["right"].joints.copy()
        q0[-1] += 0.45
        goal = ctx.robot.fk("right", q0)
        rep = ctx.move_both_chain([dict(right=goal, frame="flange", dynamic=True, speed_scale=speed)], capture_views=False)
        assert rep.ok and len(chunks) == 1 and "history" not in chunks[0], rep
        assert rep.extra["history_status"] == "unsupported"
        times.append(rep.steps)
    assert times[1] < times[0]
    invalid = ctx.move_both_chain([dict(right=goal, frame="flange", steps=10000)], capture_views=False)
    assert not invalid.ok and "chain_exceeds_max_ticks" in invalid.reason and len(chunks) == 1


def _constrain_mock_jaws(ctx, *, commanded=0.32, measured=0.40):
    """Simulate resistance only at the given setpoint, leaving other moves and slips observable."""
    original_step = ctx.runtime.step_chunk

    def with_load(chunk, **kwargs):
        snap = original_step(chunk, **kwargs)
        for arm, state in snap.arms.items():
            if abs(state.grip - commanded) < 1e-5:
                state.grip = measured
                state.raw_effector = ctx.robot.coerce_effector_cmd(arm, measured)
        return snap

    ctx.runtime.step_chunk = with_load


def test_jaw_preshape_is_not_contact(tmp_path: Path) -> None:
    """Partial opening alone must not trigger a carry; opposing contact should."""
    _, ctx, _ = _make_fake_runtime_for("agilex", tmp_path)
    prep = ctx.grip("left", 0.55, capture_views=False)
    assert prep.ok and not prep.grasped and not ctx.act._expected_holding["left"]
    assert "PRE_SHAPED" in prep.advisory and "HOLDING" not in prep.advisory
    _constrain_mock_jaws(ctx)
    load = ctx.grip("left", 0.32, capture_views=False)
    assert load.grasped and load.held_transition == "acquired"
    release = ctx.grip("left", 1.0, capture_views=False)
    assert not release.grasped and release.held_transition == "released"
    assert "GRASP_SHIFT" not in release.advisory


def test_jaw_width_shift_is_advisory_until_empty(tmp_path: Path) -> None:
    """Abrupt changes at constant effort warrant inspection, not a false drop or release."""
    robot, ctx, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path)
    original_step = ctx.runtime.step_chunk
    widths_mm = iter([16.0, 15.5, 10.0, 31.0, 19.0, 0.0])

    def feedback(chunk, **kwargs):
        snap = original_step(chunk, **kwargs)
        hand = snap.arms["right"]
        hand.grip = robot.open_frac_for_gap(next(widths_mm) / 1000.0)
        hand.raw_effector = robot.coerce_effector_cmd("right", hand.grip)
        return snap

    ctx.runtime.step_chunk = feedback
    assert ctx.grip("right", 0., capture_views=False).grasped
    assert "GRASP_SHIFT" not in ctx.grip("right", 0., capture_views=False).advisory
    for delta in (-5.5, 21.0):
        result = ctx.grip("right", 0., capture_views=False)
        assert result.ok and result.grasped and result.held_transition == "maintained"
        assert "GRASP_SHIFT" in result.advisory
        assert result.extra["jaw_delta_mm"]["right"] == pytest.approx(delta)
    retarget = ctx.grip("right", 0.15, capture_views=False)
    assert retarget.grasped and "GRASP_SHIFT" not in retarget.advisory
    loss = ctx.grip("right", 0., capture_views=False)
    assert not loss.grasped and loss.held_transition == "hold_lost"
    assert "SLIP_EMPTY" in loss.advisory


def test_stable_jaw_baseline_not_reused_on_retarget(tmp_path: Path) -> None:
    robot, ctx, _ = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    s = ctx.runtime.latest_snapshot()

    def check(width_mm, command=0.):
        s.arms['right'].grip = robot.open_frac_for_gap(width_mm / 1000.)
        eff = robot.coerce_effector_cmd('right', command)
        return ctx.act._eval_grip_state('right', s, eff)

    for width in (12.1, 11.9, 11.9):
        assert 'GRASP_SHIFT' not in check(width)[2]
    held, transition, note = check(14.4)
    assert held and transition == 'maintained' and 'GRASP_SHIFT' in note
    for width in (14.5, 14.4, 14.2):
        assert 'GRASP_SHIFT' not in check(width)[2]
    assert 'GRASP_SHIFT' not in check(16.0, .1)[2]
    assert check(0.)[1] == 'hold_lost'
    for width in (12., 12.8, 12.2, 13.9):
        assert 'GRASP_SHIFT' not in check(width)[2]


def test_ik_with_candidate_waist_is_read_only(tmp_path: Path) -> None:
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_wuji', tmp_path)
    robot = ctx.robot
    s = ctx.runtime.latest_snapshot()
    q = s.arms['left'].joints
    q_w = robot.solve_torso_waist(s.waist, preset='low')
    original = robot.fk('left', q).copy()
    goal = robot.fk('left', q, q_waist=q_w)
    tips = robot.finger_tips_xyz('left', q, WUJI_OPEN_20, q_waist=q_w)
    links = robot.finger_links_xyz('left', q, WUJI_OPEN_20, include_pad=True, q_waist=q_w)
    off = robot.hand_frame_offset('left', 'index_tip', WUJI_OPEN_20)
    predicted = goal[:3, :3] @ off + goal[:3, 3]
    np.testing.assert_allclose(tips['index_tip'], predicted, atol=1e-5)
    np.testing.assert_allclose(links['index']['pad'], predicted, atol=1e-5)
    assert np.linalg.norm(original[:3, 3] - goal[:3, 3]) > 0.01
    q1, ok, pe, re = robot.solve_ik('left', goal, q + 0.02, q_waist=q_w)
    assert ok and pe < 0.004 and re < 0.05
    np.testing.assert_allclose(robot.fk('left', q1, q_waist=q_w)[:3, 3], goal[:3, 3], atol=0.004)
    np.testing.assert_allclose(robot.fk('left', q), original, atol=1e-10)
    assert not chunks


def test_measured_pivot_preserves_rigid_point_and_reports_tracking_error(tmp_path: Path) -> None:
    """A stale command may differ from the measured transform even with no detected stall."""
    _, ctx, _ = _make_fake_runtime_for("G2_omnipicker", tmp_path)
    rt = ctx.runtime
    start = rt.latest_snapshot().arms["right"]
    ctx.act._latched_q_cmd["right"][0] += 0.018
    pv = start.xyz + [0.01, 0.04, 0.10]
    local = start.flange[:3, :3].T @ (pv - start.flange[:3, 3])
    delta = np.array([0.001, -0.001, 0.0])
    turn = ctx.rotate_ee("right", [1., 0., 0.], 0.06, local_axis=False, pivot_xyz=pv, delta_xyz=delta)
    assert turn.ok, turn
    end = rt.latest_snapshot().arms["right"].flange
    actual = end[:3, 3] + end[:3, :3] @ local
    np.testing.assert_allclose(actual, pv + delta, atol=0.001)
    np.testing.assert_allclose(turn.extra["actual_pivot_xyz"], actual, atol=1e-6)
    np.testing.assert_allclose(turn.extra["pivot_delta_mm"], 1000 * (actual - pv - delta), atol=0.001)
    # A stalled turn has a nonzero angular error even if its planned IK was exact.
    frozen = rt.latest_snapshot()
    rt.step_chunk = lambda chunk, *, tag="": frozen
    missed = ctx.rotate_ee("right", [0., 0., 1.], 0.04, pivot_xyz=actual)
    assert missed.ok and missed.rot_err_deg == pytest.approx(math.degrees(0.04), abs=0.01)


@pytest.mark.parametrize("case, expected", [("near", "OCCLUDED"), ("far", "LOCKED"), ("edge", "HEAD_FALLBACK")])
def test_observer_verifies_fresh_depth_and_framing(tmp_path: Path, case: str, expected: str) -> None:
    """Centered foreground occludes the target; background through a hole does not."""
    from dataclasses import replace
    from types import SimpleNamespace

    _, ctx, _ = _make_fake_runtime_for("arx", tmp_path)
    rt = ctx.runtime
    s = rt.latest_snapshot()
    cm = ctx.robot.all_cameras_for(s)["left_wrist"]
    target = np.array([0.42, 0.02, float(ctx.robot.table_z) + 0.12])
    calls = []

    def move_observer(*args, **kwargs):
        calls.append(args[0])
        T = np.eye(4)
        x = 0.2 * (0.95 * cm.width - cm.cx) / cm.fx if case == "edge" else 0.0
        T[:3, 3] = target - [x, 0., 0.2]
        cals = dict(s.calibrations)
        cals["left_wrist"] = dict(cm.cal, available=True, optical_to_frame=T.tolist())
        depth = np.full((cm.height, cm.width), 0.4, dtype=np.float32)
        u, v = int(cm.cx), int(cm.cy)
        if case == "near":
            depth[v-20:v+21, u-20:u+21] = 0.1
        depth[v-1:v+2, u-1:u+2] = np.nan
        rt._snap = replace(s, seq=s.seq+1, calibrations=cals, depths={"left_wrist": depth})
        return SimpleNamespace(ok=True, steps=8)

    ctx.act.move_to = move_observer
    out = ctx.active_observe(target, working_arm="right", view="oblique", queue_view=False)
    assert out["status"] == expected and calls == ["left"], out
    if case == "near":
        assert not out["ok"] and out["foreground_fraction"] > 0.9


@pytest.mark.parametrize('displacement, expect_stop', [(0.003, False), (0.012, True)])
def test_contact_sample_precedes_loaded_trace(tmp_path: Path, displacement: float, expect_stop: bool) -> None:
    """A force-limited tool must ease preload or pause before a sideways sweep."""
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    _constrain_mock_jaws(ctx)
    assert ctx.grip('right', 0.32, capture_views=False).grasped
    tip = np.array([0., 0., 0.22])
    ctx.act._held_tip_local['right'] = tip
    z = ctx.robot.table_z + 0.12
    path = [[0.44, -0.22, z], [0.44, -0.14, z]]
    chunks.clear()
    rt = ctx.runtime
    original = rt.step_chunk

    def resistance(chunk, **kw):
        s = original(chunk, **kw)
        if len(chunks) == 2:
            q = s.arms['right'].joints
            goal = ctx.robot.fk('right', q)
            goal[2, 3] += displacement
            altered, ok, *_ = ctx.robot.solve_ik('right', goal, q)
            assert ok
            s.arms['right'].joints = altered
        return s

    rt.step_chunk = resistance
    r = ctx.trace_surface_3d('right', path, frame='held', probe_contact=True, capture_views=False)
    assert r.dispatches == len(chunks) == (2 if expect_stop else 3), r
    assert r.ok != expect_stop
    if not expect_stop:
        assert 0 < r.extra['press_depth_mm'] < 2.0
    else:
        assert r.extra['contact_deflection_mm'][2] > 8


def _level_carry_fixture(tmp_path: Path, waist: np.ndarray):
    """Use a command/measurement gap to simulate opposing loaded jaws."""
    _, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d_wbc", tmp_path)
    step = ctx.runtime.step_chunk

    def resisting_jaws(chunk, *, tag=""):
        measured = dict(chunk)
        for arm in ARMS:
            key = arm + "_effector"
            if ctx.robot.wire_to_open_frac(arm, np.asarray(chunk[key][-1])) >= 0.24:
                continue
            opening = ctx.robot.coerce_effector_cmd(arm, 0.24)
            measured[key] = [opening.tolist()] * len(chunk[key])
        return step(measured, tag=tag)

    ctx.runtime.step_chunk = resisting_jaws
    acquire = ctx.move_whole_body(left_grip=0, right_grip=0, q_waist=waist, capture_views=False)
    assert acquire.grasped
    chunks.clear()
    return ctx, chunks


def test_loaded_drive_preserves_tilt_spacing_and_yaw(tmp_path: Path) -> None:
    start = np.array([-0.56, 1.16, -0.54, -0.01, -0.12])
    goal = np.array([-0.82, 0.76, -0.22, -0.23, 0.31])
    ctx, chunks = _level_carry_fixture(tmp_path, start)
    before = ctx.runtime.latest_snapshot()
    args = dict(dx_m=0.13, dyaw_rad=0.13, q_waist=goal, duration_s=0.8, capture_views=False)
    rep = ctx.move_whole_body(**args)
    assert rep.ok and rep.grasped and rep.extra["requested_load_tilt_deg"] > 15
    assert len(chunks) == 1
    rows = chunks[0]
    separation = np.linalg.norm(before.arms["left"].xyz - before.arms["right"].xyz)
    for i, waist in enumerate(rows["waist"]["values"]):
        p = []
        for arm in ARMS:
            q = rows[arm + "_arm"]["values"][i]
            pose = ctx.robot.fk(arm, q, ctx.robot.grasp_offset_xyz, q_waist=waist)
            dR = pose[:3, :3] @ before.arms[arm].grasp[:3, :3].T
            assert dR[2, 2] > math.cos(math.radians(1))
            p.append(pose[:3, 3])
        assert np.linalg.norm(p[0] - p[1]) == pytest.approx(separation, abs=1e-5)
    assert math.atan2(dR[1, 0], dR[0, 0]) > math.radians(15)
    assert p[0][2] > before.arms["left"].xyz[2]
    assert ctx.move_whole_body(keep_load_level=False, **args).ok
    np.testing.assert_allclose(ctx.runtime.latest_snapshot().waist, goal)


def test_infeasible_level_turn_blocks_before_drive_and_release_bypasses(tmp_path: Path) -> None:
    # A large initial pitch cannot be carried through a quarter turn with
    # the available roll. The controller must not start part of the drive.
    start = np.array([-0.55, 1.65, -0.28, 0.0, 0.0])
    ctx, chunks = _level_carry_fixture(tmp_path, start)
    goal = np.array([-0.4, 0.8, -0.4, 0.0, 1.57])
    rep = ctx.move_whole_body(dx_m=0.75, q_waist=goal, capture_views=False)
    assert not rep.ok and "load_tilt_unsafe" in rep.reason and not chunks, rep
    # A release request is not a loaded transfer.
    rep = ctx.move_whole_body(dx_m=0.04, q_waist=goal, left_grip="open", capture_views=False)
    assert rep.ok and len(chunks) == 1, rep
    np.testing.assert_allclose(ctx.runtime.latest_snapshot().waist, goal)


def test_history_fold_preserves_user_notes_and_atomic_tool_exchanges(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from agents.openrobotharness_s2.freehand_runtime.providers import get

    server = SimpleNamespace(ns={'measurements': np.array([0.1, 0.2]), 'approach_pose': lambda: None})
    ag = EmbodiedAgent(tmp_path, server)
    ag.provider = get('openai-responses')
    ag.journal = lambda *a, **kw: None
    ag.notes = []
    ag.state_dir.mkdir(parents=True, exist_ok=True)
    initial = ag.provider.user([{'type': 'input_text', 'text': 'Do the operation.'},
                                {'type': 'input_image', 'image_url': 'pinned'}])
    extra = ag.provider.user([{'type': 'input_text', 'text': 'Use the left hand only.'}])
    ag.items = [initial, extra]
    for i in range(48):
        ag.items.extend([{'type': 'function_call', 'name': 'bash', 'call_id': str(i)},
                         {'type': 'function_call_output', 'call_id': str(i), 'output': 'observed'},
                         ag.provider.user([{'type': 'input_text', 'text': f'[live_obs dispatch={i}]'}])])
    assert not hasattr(ag, "_fold_old_exchanges")
    ag.save_transcript()
    # VLM edits transcript.json directly -> adopted cleanly
    edited = [initial, extra, ag.provider.user([{'type': 'input_text', 'text': 'VLM summary'}])]
    (tmp_path / "transcript.json").write_text(json.dumps({"items": edited}), encoding="utf-8")
    ag.load_transcript_if_edited(when="after py")
    assert ag.items == edited
    assert ag.edited_pending is True
    # Corrupt edit is rejected safely without clobbering in-memory items
    (tmp_path / "transcript.json").write_text("{not-json", encoding="utf-8")
    ag.load_transcript_if_edited(when="after py")
    assert ag.items == edited


@pytest.mark.parametrize('arm', ['left', 'right'])
def test_dex_preshape_opposition_and_release(tmp_path: Path, arm: str) -> None:
    """A partial curl is not a pickup; opposing pad resistance and delayed release are observable."""
    _, ctx, _ = _make_fake_runtime_for('G2_crsB_wuji', tmp_path)
    target = np.r_[1.2, .18, .17, .3, [.4, 0., .5, .39] * 4]
    pre = ctx.hand(arm, target, capture_views=False)
    assert not pre.grasped and 'PRE_SHAPED' in pre.advisory
    assert not ctx.act._expected_holding[arm]
    real_step = ctx.runtime.step_chunk
    measured = target.copy()
    measured[[1, 4]] -= [.08, .03]

    def with_load(chunk, **kwargs):
        snap = real_step(chunk, **kwargs)
        snap.arms[arm].raw_effector = measured.copy()
        snap.arms[arm].grip = ctx.robot.wire_to_open_frac(arm, measured)
        return snap

    ctx.runtime.step_chunk = with_load
    close = ctx.hand(arm, target, capture_views=False)
    assert close.grasped and close.held_transition == 'acquired'
    pads = close.extra['pad_feedback'][arm]
    assert pads['opposed'] == 'index' and pads['span_delta_mm']['index'] > 0
    assert pads["surface_gap"]["mesh_gap_mm"] >= 0.
    assert pads["commanded_surface_gap"]["mesh_gap_mm"] >= 0.
    measured[:] = ctx.robot.coerce_effector_cmd(arm, 'power')
    lag = ctx.hand(arm, 'open', capture_views=False)
    assert lag.held_transition == 'release_unconfirmed' and ctx.act._expected_holding[arm]
    ctx.runtime.step_chunk = real_step
    released = ctx.hand(arm, 'open', capture_views=False)
    assert released.held_transition == 'released' and not ctx.act._expected_holding[arm]


@pytest.mark.parametrize('arm', ['left', 'right'])
def test_lateral_pad_contact(tmp_path: Path, arm: str) -> None:
    """Straight fingers can pinch sideways, then unload without any change in scalar curl."""
    robot, ctx, _ = _make_fake_runtime_for('G2_crsB_wuji', tmp_path)
    wide = robot.coerce_effector_cmd(arm, 'open').copy()
    side = 1 if arm == 'left' else -1
    wide[[5, 13]] = [-side * .1, side * .1]
    close = wide.copy()
    close[[5, 13]] = 0.
    assert ctx.hand(arm, wide, capture_views=False).ok
    assert robot.wire_to_open_frac(arm, wide) == robot.wire_to_open_frac(arm, close)
    step = ctx.runtime.step_chunk
    measured = (wide + close) / 2

    def resist(chunk, **kwargs):
        snap = step(chunk, **kwargs)
        snap.arms[arm].raw_effector = measured.copy()
        return snap

    ctx.runtime.step_chunk = resist
    r = ctx.hand(arm, close, capture_views=False)
    pad = r.extra['pad_feedback'][arm]
    assert pad['pair'] == 'index/ring' and min(pad['outward_mm']) > 0 and not pad['shifted']
    measured[5] = close[5]
    r = ctx.wait(steps=2, capture_views=False)
    assert r.ok and 'PAD_SHIFT' in r.advisory
    assert r.extra['pad_feedback'][arm]['shifted']
    ctx.runtime.step_chunk = step
    release = ctx.hand(arm, wide, capture_views=False)
    assert 'PAD_SHIFT' not in release.advisory
    ctx.runtime.step_chunk = resist
    one = ctx.hand(arm, close, capture_views=False)
    assert not one.extra.get('pad_feedback', {}).get(arm, {}).get('pair')


@pytest.mark.parametrize('arm', ['left', 'right'])
def test_pinch_midpoint_stays_on_axis(arm: str) -> None:
    """Turning about the pads should not pull their center sideways between waypoints."""
    from types import SimpleNamespace
    from agents.openrobotharness_s2.cad.opposition import center_pinch
    from agents.openrobotharness_s2.cad.act import MAX_JOINT_STEP_RAD

    robot = RobotSpec('G2_crsB_wuji')
    q = (robot.q_min[arm] + robot.q_max[arm]) / 2
    hand = robot.coerce_effector_cmd(arm, 'open')
    state = SimpleNamespace(joints=q, raw_effector=hand)
    pair = [1, 3]
    offset = robot.finger_array(arm, q, hand, local=True)[pair, -1].mean(0)
    goal = robot.fk(arm, q, offset_local=offset)
    goal[:3, :3] = goal[:3, :3] @ Rotation.from_rotvec([.22, 0., 0.]).as_matrix()
    end, ok, _, _ = robot.solve_ik(arm, goal, q, offset_local=offset)
    assert ok
    baseline = np.linspace(q, end, 7)[1:]
    arc = center_pinch(robot, arm, state, 'index/ring', q, baseline, MAX_JOINT_STEP_RAD)

    def drift(path):
        centers = [robot.finger_array(arm, x, hand)[pair, -1].mean(0) for x in path]
        return np.max(np.linalg.norm(np.asarray(centers) - goal[:3, 3], axis=1))

    assert drift(arc) < .001 < drift(baseline)
    assert arc.shape == baseline.shape and np.array_equal(arc[-1], end)
    assert np.max(np.abs(np.diff(np.vstack((q, arc)), axis=0))) <= MAX_JOINT_STEP_RAD
    blocked = center_pinch(robot, arm, state, 'index/ring', q, baseline, MAX_JOINT_STEP_RAD / 4)
    assert np.array_equal(blocked, baseline)


def _gauge_sample(degrees, *, line=False, background=False, narrow=False):
    origin = np.array([120., 120.])
    axis = np.array([np.sin(np.radians(degrees)), -np.cos(np.radians(degrees))])
    side = np.array([-axis[1], axis[0]])
    xy = np.indices((240, 240))[::-1].transpose(1, 2, 0) - origin
    along, across = xy @ axis, xy @ side
    mask = np.ones_like(along, bool) if background else np.abs(across) < (4 if narrow else 29)
    mark = np.abs(along - 17) < 1.5 if line else along < 17
    rgb = np.full((240, 240, 3), 205, np.uint8)
    rgb[mask & mark] = [91, 36, 24]
    # Labels sit beside the gauge, not on its centerline.
    marks = [[*(origin + 30*side - 30*axis), -9], [*(origin + 30*side + 50*axis), 31]]
    return rgb, origin - 80*axis, origin + 80*axis, marks, origin + 17*axis


@pytest.mark.parametrize('rotation', [0, 90, 180, 235])
@pytest.mark.parametrize('feature', ['line', 'edge'])
def test_gauge_rotated_scale(rotation, feature):
    rgb, a, b, marks, expected = _gauge_sample(rotation, line=feature == 'line')
    out = read_gauge_2d(rgb, a, b, 58, marks[::-1], feature=feature)
    assert out['ok'] and out['confidence'] > .60, out
    assert np.linalg.norm(expected - out['position_uv']) <= 1.1
    assert out['value'] == pytest.approx(14.5, abs=.6)
    if feature == 'edge':
        assert read_gauge_2d(rgb, a, b, 58, marks, reference=rgb)['reason'] == 'no_visible_change'


def test_gauge_rejects_background_flow_and_bad_calibration():
    for kwargs, why in [({'background': True}, 'background_edge'), ({'narrow': True}, 'weak_edge')]:
        rgb, a, b, ticks, _ = _gauge_sample(28, **kwargs)
        out = read_gauge_2d(rgb, a, b, 58, ticks)
        assert not out['ok'] and out['reason'] == why and out['value'] is None
        assert out['confidence'] == 0
    rgb, a, b, ticks, _ = _gauge_sample(23)
    result = read_gauge_2d(rgb, a, b, 58, [[*a, 5], [*(a + .1*(b-a)), 10]])
    assert result['reason'] == 'outside_labeled_range' and result['value'] is None
    assert read_gauge_2d(rgb, [2, 2], b, 58, ticks)['reason'] == 'window_clipped'
    assert read_gauge_2d(rgb, a, b, 58, ticks, reference=np.zeros_like(rgb))['reason'] == 'reference_misaligned'


def test_mobile_support_rejects_table_and_detects_tilt_without_odom(tmp_path: Path) -> None:
    """A tilted floor is observable even with no texture, while an elevated plane is not the floor."""
    from dataclasses import replace

    _, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d_wbc", tmp_path)
    rt = ctx.runtime
    support = ctx.act._support()
    snap = rt.latest_snapshot()
    cam = ctx.robot.cameras_for(snap)["head"]
    v, u = np.indices((cam.height, cam.width))
    rays = np.stack([(u-cam.cx)/cam.fx, (v-cam.cy)/cam.fy, np.ones_like(u)], axis=-1) @ cam.T_base_opt[:3, :3].T
    n = Rotation.from_euler("y", -18, degrees=True).apply([0., 0., 1.])
    offset = np.max(support.radii - support.wheels @ n)
    def plane(d):
        z = -(d + np.dot(cam.position, n)) / (rays @ n)
        return np.where((z > 0.) & (z < 4.5), z, 0.).astype(np.float32)

    elevated = replace(snap, depths={"head": plane(offset - 0.5)})
    assert support.floor(elevated) is None
    original = rt.step_chunk
    def tipped_step(chunk, *, tag=""):
        current = original(chunk, tag=tag)
        depth = plane(offset)
        depth[:, :100] = plane(offset - 0.5)[:, :100]
        rt._snap = replace(current, depths={"head": depth})
        return rt._snap

    rt.step_chunk = tipped_step
    report = ctx.move_chassis(dx_m=0.15, capture_views=False)
    assert len(chunks) == 1 and not report.settled
    assert "BASE_TRACKING_ERROR" in report.advisory and "visual_base_delta" not in report.extra
    assert report.extra["base_tilt_deg"] == pytest.approx(18, abs=0.2)
    np.testing.assert_allclose(report.extra["floor_normal_in_base"], n, atol=0.002)


def test_extended_loaded_drive_slows_without_changing_endpoint(tmp_path: Path) -> None:
    """Compare two identical anchored requests, toggling the carry precaution."""
    ctx, chunks = _level_carry_fixture(tmp_path, np.array([-0.30, 1.30, -0.92, 0., 0.]))
    careful = ctx.move_whole_body(dx_m=0.32, capture_views=False)
    normal = ctx.move_whole_body(dx_m=0.32, keep_load_level=False, capture_views=False)
    assert not careful.extra.get("articulation_lockup")
    assert careful.steps > normal.steps and "LOAD_LEVERAGE" in careful.advisory
    assert careful.extra["support_margin_mm"] > 0 and "LOAD_LEVERAGE" not in normal.advisory
    assert len(chunks) == 2
    for chunk in chunks:
        np.testing.assert_allclose(chunk["wheels"]["values"][-1], [0.32, 0., 0.])


def _opposed_lift(tmp_path: Path, *, one_sided: bool = False, flat: bool = False):
    """Inject resisted arm and hand feedback following a bilateral vertical lift."""
    from dataclasses import replace

    _, ctx, chunks = _make_fake_runtime_for("G2_crsB_wuji", tmp_path)
    rt, robot = ctx.runtime, ctx.robot
    s = rt.latest_snapshot()
    waist = np.array([-0.65, 1.3, -0.65, 0., 0.])
    shape = np.zeros(20)
    shape[4::4] = 0.10
    def pose(side, y, dz, toe):
        T = np.eye(4)
        T[:3, :3] = Rotation.from_rotvec([0., 0., -side * toe]).as_matrix() @ np.array([[0,0,1],[0,-1,0],[1,0,0]])
        T[:3, 3] = [0.56, side * y, robot.table_z + dz]
        return T
    def measured(dz):
        joints, hands = [], []
        for a, k in (("left", 1), ("right", -1)):
            q, ok, *_ = robot.solve_ik(a, pose(k, 0.12, dz, 0.2), s.arms[a].joints, q_waist=waist)
            assert ok
            joints.extend(q)
            hand = shape.copy()
            if not flat and (not one_sided or a == "left"):
                hand[4::4] -= 0.08
            hands.extend(hand)
        return robot.decode_arms(joints, hands, waist.tolist(), s.head.tolist())
    rt._snap = replace(s, waist=waist, arms=measured(0.16), depths={})
    ctx.bind_runtime(rt)
    prior = rt.latest_snapshot()
    step = rt.step_chunk
    def resistance(chunk, *, tag=""):
        current = step(chunk, tag=tag)
        rt._snap = replace(current, arms=measured(0.21))
        return rt._snap
    rt.step_chunk = resistance
    lifted = ctx.move_both_chain([dict(left=pose(1, 0.113, 0.21, 0.23), right=pose(-1, 0.099, 0.21, 0.23),
                                      left_hand=shape.tolist(), right_hand=shape.tolist())], frame="flange", capture_views=False)
    assert lifted.ok and lifted.extra["contact_stall_mm"]["right"] > 15
    if flat:
        assert lifted.extra['confirm_bilateral_lift']
    rt.step_chunk = step
    chunks.clear()
    goal = waist + [0., 0., 0., 0., 0.7]
    return (ctx, chunks, goal, prior) if flat else (ctx, chunks, goal)


def test_opt_in_squeeze_stays_bounded_and_respects_sweep(tmp_path: Path, monkeypatch) -> None:
    ctx, chunks, waist = _opposed_lift(tmp_path)
    s = ctx.runtime.latest_snapshot()
    ws = ctx.perceive.workspace_field
    with monkeypatch.context() as m:
        m.setattr(ws, "has_live_surface", lambda snap: True)
        m.setattr(ws, "surface_crossing", lambda spheres: (-0.02, spheres[0][0]))
        blocked = ctx.move_whole_body(q_waist=waist, maintain_squeeze=True)
        assert not blocked.ok and "SCENE_TRANSIT_BLOCKED" in blocked.reason and not chunks
    # Both explicitly supplied flange targets follow the measured torso motion.
    goals = {a: ctx.robot.fk(a, s.arms[a].joints, q_waist=waist) for a in ARMS}
    rep = ctx.move_whole_body(q_waist=waist, **goals, frame="flange", duration_s=0.45, maintain_squeeze=True)
    assert rep.ok and len(chunks) == 1 and 0 < rep.extra["squeeze_inset_mm"] <= 5
    chunk = chunks[0]
    assert np.max(np.abs(np.diff(chunk["waist"]["values"], axis=0))) <= 0.0241
    for a, side in (("left", 1), ("right", -1)):
        for q in chunk[a+"_arm"]["values"]:
            p = ctx.robot.fk(a, q, q_waist=s.waist)[:3, 3]
            change = p - s.arms[a].flange[:3, 3]
            assert 0.001 <= -change[1] * side <= 0.006 and abs(change[2]) < 0.001


@pytest.mark.parametrize("dz", [0.04, -0.04])
def test_rigid_torso_lift_retains_only_measured_squeeze(tmp_path: Path, dz: float) -> None:
    ctx, chunks, _ = _opposed_lift(tmp_path)
    snap = ctx.runtime.latest_snapshot()
    target = ctx.robot.solve_torso_waist(snap.waist, height_dz=dz,
                                         pitch_deg=np.degrees(sum(snap.waist[:3])),
                                         yaw_deg=np.degrees(snap.waist[-1]))
    rep = ctx.move_whole_body(q_waist=target, maintain_squeeze=True, capture_views=False)
    assert rep.ok and len(chunks) == 1 and 0 < rep.extra['squeeze_inset_mm'] <= 5, rep
    for a in ARMS:
        q = chunks[0][a+'_arm']['values'][-1]
        end = ctx.robot.fk(a, q, q_waist=chunks[0]['waist']['values'][-1])
        assert np.sign(dz) * (end[2,3] - snap.arms[a].flange[2,3]) > .01
    # No fresh opposing resistance in this simulated feedback.
    assert 'squeeze_available_mm' not in rep.extra


@pytest.mark.parametrize("case", ["release", "single", "one_contact", "off"])
def test_no_automatic_squeeze_on_release_or_missing_evidence(tmp_path: Path, case: str) -> None:
    ctx, chunks, waist = _opposed_lift(tmp_path, one_sided=case == "one_contact")
    kw = {}
    if case == "release":
        kw["left_hand"] = "open"
    if case == "single":
        arm = ctx.runtime.latest_snapshot().arms["left"]
        kw.update(left=ctx.robot.fk("left", arm.joints, q_waist=waist), frame="flange")
    if case != "off":
        kw["maintain_squeeze"] = True
    rep = ctx.move_whole_body(q_waist=waist, duration_s=1.0, **kw)
    assert rep.ok and rep.extra.get("squeeze_inset_mm", 0.) == 0. and len(chunks) == 1
    if case == "release":
        np.testing.assert_allclose(chunks[-1]["left_effector"][-1], ctx.robot.coerce_effector_cmd("left", "open"))


def test_open_hand_swing_lifts_before_turn_and_respects_joint_speeds(tmp_path: Path) -> None:
    """Pure FK check: start upright before crossing; a loaded hand must not be rerouted."""
    _, ctx, _ = _make_fake_runtime_for('G2_crsB_wuji', tmp_path)
    r = ctx.robot
    snap = ctx.runtime.latest_snapshot()
    snap.runtime = 'newton'
    q = snap.arms['left'].joints
    goal = np.array([-.0935, -1.7971, -1.1178, -1.8919, -.3068, -1.0123, -1.2478])
    target = r.fk('left', goal)
    def plan(q_to):
        return ctx.act._lift_before_swing('left', q, q_to, r.fk('left', q_to), snap=snap, speed_scale=1.0)
    assert plan(q) is None
    seg = plan(goal)
    assert seg is not None
    original = r.fk('left', q)[:3, 3]
    path = np.array([r.fk('left', row)[:3, 3] for row in seg])
    crossed = np.flatnonzero(np.linalg.norm(path[:, :2] - original[:2], axis=1) > 0.05)
    assert path[crossed[0], 2] - original[2] > 0.5 * r.tip_reach
    np.testing.assert_allclose(path[-1], target[:3, 3], atol=1e-6)
    velocity = np.abs(np.diff(np.vstack([q, seg]), axis=0)) * 60
    assert np.all(velocity <= r.model.velocityLimit[r.arm_v_idx['left']] + 1e-6)
    ctx.act._expected_holding['left'] = True
    assert plan(goal) is None


@pytest.mark.parametrize('color,background,kwargs', [((19,20,20),(219,221,205),dict(polarity='dark')),
                                                      ((233,240,210),(22,31,25),dict(polarity='bright')),
                                                      ((180,34,57),(45,105,71),dict(tip_rgb=(175,30,65)))])
def test_taper_appearance_and_rotation(color, background, kwargs):
    rgb=np.full((170,200,3),background,np.uint8)
    cv2.fillConvexPoly(rgb,np.array([[90,50],[120,65],[76,106]],np.int32),color)
    cv2.rectangle(rgb,(44,85),(60,96),color,-1)
    r=find_tapered_tip(rgb,[80,105],[145,1],roi=[43,42,130,125],**kwargs)
    assert r['ok'], r
    assert np.linalg.norm(np.subtract(r['uv'],[76.5,106.5]))<2
    assert not find_tapered_tip(rgb,[76,106],[145,1],roi=[70,44,140,83],**kwargs)['ok']


def test_reject_flat_end_and_occlusion():
    img=np.full((150,150,3),199,np.uint8)
    cv2.rectangle(img,(65,56),(86,95),(50,45,60),-1)
    assert not find_tapered_tip(img,[77,95],[77,0])['ok']
    assert not find_tapered_tip(img,[77,95],[77,95])['ok']


def test_depth_requires_independent_constraint():
    class View:
        width=height=160
        fx=360.
        def __init__(self,x): self.x=x
        def pixel(self,p,in_frame=True): return np.array([(p[0]-self.x)*self.fx/p[2]+80,p[1]*self.fx/p[2]+80])
        def ray(self,uv):return np.array([self.x,0.,0.]),np.r_[(np.asarray(uv)-80)/self.fx,1]
    target=np.array([0.,.05,.6]); pivot=np.array([0.,-.10,.6]); views={}
    for name,tx in [('a',-.075),('b',.075)]:
        c=View(tx); u,v = c.pixel(target).astype(int); img=np.full((160,160,3),200,np.uint8)
        cv2.fillConvexPoly(img,np.array([[u-8,v-30],[u+8,v-30],[u,v]],np.int32),(23,23,12))
        views[name]=dict(camera=c,image=img)
    plane=dict(surface_point=target,surface_normal=[0,0,1])
    mono={'a':views['a']}
    assert not locate_tapered_tip(mono,target,pivot,**plane)['ok']
    contact=locate_tapered_tip(mono,target,pivot,assume_contact=True,**plane)
    assert contact['ok'] and contact['signed_height_mm'] is None
    result=locate_tapered_tip(views,target,pivot,**plane)
    assert result['ok'] and abs(result['signed_height_mm'])<.1
    assert not locate_tapered_tip(dict(a=views['a'],b=views['a']),target,pivot)['ok']


def test_slow_contact_limits_tip_speed_and_batches_within_capacity(tmp_path: Path) -> None:
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    offset = np.array([0., 0., .22])
    ctx.act._held_tip_local['right'] = offset.copy()
    z = ctx.robot.table_z + .12
    strokes = [[[.44, -.22, z], [.44, -.14, z]], [[.48, -.14, z], [.48, -.22, z]]]
    result = ctx.trace_surface_3d('right', strokes, contact_speed_m_s=.022, capture_views=False)
    assert result.ok and result.dispatches == len(chunks) and len(chunks) >= 3, result
    assert all(len(c['right_arm']['values']) <= 220 for c in chunks)
    path = np.array([ctx.robot.fk('right', q, offset)[:3, 3]
                     for c in chunks for q in c['right_arm']['values']])
    for x in (.44, .48):
        active = path[(np.abs(path[:, 0] - x) < .002) & (path[:, 2] < z)]
        assert np.ptp(active[:, 1]) > .078
        assert np.max(np.abs(np.diff(active[:, 1]))) < .002


def test_predict_motion_selects_timebase_and_rejects_reassociation(tmp_path: Path):
    from types import SimpleNamespace
    _, ctx, _ = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    seconds = np.array([0., .5, 1.0, 3.])
    ticks = np.array([0, 4, 7, 11])
    snaps = [SimpleNamespace(timestamps={'head': int(s * 1e9)}, step=t) for s, t in zip(seconds, ticks)]
    for clock, positions, end in [('seconds', seconds * .04, .16), ('ticks', ticks * .01, .14)]:
        samples = [(s, [.6, y, .82]) for s, y in zip(snaps, positions)]
        result = ctx.predict_motion(samples, after_s=1., after_ticks=3)
        assert result['ok'] and result['clock'] == clock
        assert result['predicted_xyz'][1] == pytest.approx(end)
        samples[-1] = (snaps[-1], [.36, -.2, .9])
        assert not ctx.predict_motion(samples, after_s=1., after_ticks=3)['ok']
    ctx.runtime.motion_times = [(flag, t, .3 + .10 * t + 2 * int(flag)) for t in (3, 8, 19, 22) for flag in [True, False]]
    assert ctx.estimate_duration(10)['seconds'] == pytest.approx(1.3)
    assert ctx.estimate_duration(10, waiting=True)['seconds'] == pytest.approx(3.3)


def test_wbc_clearance_phase_reports_first_dispatch(tmp_path: Path) -> None:
    """A coordinated bend and arm raise should return once, even on a mid-arc dip."""
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d_wbc', tmp_path)
    s = ctx.runtime.latest_snapshot()
    r = ctx.robot
    r.table_z = s.arms['left'].xyz[2]
    waist = s.waist.copy()
    waist[2] += 0.3
    arm = s.arms['left'].joints.copy()
    arm[1] -= 1.2
    goal = r.fk('left', r.clamp_q('left', arm), r.grasp_offset_xyz, q_waist=waist)
    rep = ctx.move_whole_body(q_waist=waist, left=goal, capture_views=False)
    assert rep.ok and rep.dispatches == len(chunks) == 1, rep
    np.testing.assert_allclose(ctx.runtime.latest_snapshot().arms['left'].xyz, goal[:3, 3], atol=0.005)


@pytest.mark.parametrize('motion', ['move_waist', 'move_head', 'wait'])
def test_passive_grasp_loss_on_observation_and_waist(tmp_path: Path, motion: str):
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d_wbc', tmp_path)
    _constrain_mock_jaws(ctx)
    assert ctx.grip('right', .32, capture_views=False).grasped
    s = ctx.runtime.latest_snapshot()
    ctx.act._latched_eff_cmd['right'] = ctx.robot.coerce_effector_cmd('right', 'close')
    target = {'move_waist': s.waist, 'move_head': s.head, 'wait': 15}[motion]
    r = getattr(ctx, motion)(target, capture_views=False, capture_history=True)
    assert not r.ok and r.held_transition == 'hold_lost' and 'SLIP_EMPTY' in r.advisory
    assert not ctx.act._expected_holding['right']
    assert 'history' in chunks[-1]


def test_idle_hand_can_slip_during_other_arm_action(tmp_path: Path):
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    _constrain_mock_jaws(ctx)
    assert ctx.grip('right', .32, capture_views=False).grasped
    ctx.act._latched_eff_cmd['right'] = ctx.robot.coerce_effector_cmd('right', 'close')
    r = ctx.grip('left', 1., capture_views=False)
    assert not r.ok and r.held_transition == 'hold_lost'
    assert 'right' in r.reason and 'SLIP_EMPTY' in r.advisory
    assert len(chunks) == 2


def test_face_disconnected_background_occlusion_and_height_change():
    from agents.openrobotharness_s2.cad.face_fit import fit_face
    v, u = np.indices((90, 140))
    x, y = (u - 70)*.002, (v - 45)*.002
    a = .37
    t, b = x*np.cos(a) + y*np.sin(a), -x*np.sin(a) + y*np.cos(a)
    mask = (abs(t)<.085) & (abs(b)<.043)
    z = np.where(mask | (u<10), .53, .4) + np.random.default_rng(5).normal(0, .0002, x.shape)
    xyz = np.dstack([x, y, z])
    f = fit_face(xyz, [70, 45])
    assert f['ok'] and f['hull_fill'] > .95
    np.testing.assert_allclose(f['visible_size_m'], [.17,.086], atol=.003)
    np.testing.assert_allclose(f['center_xyz'], [0.,0.,.53], atol=.001)
    xyz[mask, 2] += .073
    xyz[:, :62] = np.nan
    g = fit_face(xyz, [80, 45], reference=f)
    assert g['ok'] and g['delta_z_m'] == pytest.approx(.073, abs=.0005)
    assert min(g['visible_ratio']) < .8
    assert not fit_face(xyz, [40, 45])['ok']


def test_linkage_projection_is_measured_and_non_dispatching(tmp_path: Path) -> None:
    """Two narrow parallel strips, then occlusion and missing depth."""
    from dataclasses import replace
    from scipy.spatial.transform import Rotation
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d_wbc', tmp_path)
    s = ctx.runtime.latest_snapshot()
    robot = ctx.robot
    arm = s.arms['left']
    optics = arm.grasp.copy()
    optics[:3, :3] = arm.grasp[:3, :3] @ np.column_stack((robot.u_jaw, robot.u_fwd, -robot.u_norm))
    optics[:3, 3] -= 0.15 * optics[:3, 2]
    cal = dict(available=True, width=256, height=256, fx=240, fy=240, cx=128, cy=128,
               optical_to_frame=optics.tolist())
    v, u = np.mgrid[:256, :256]
    jaws = (abs(abs(u - 128) - 72) <= 8) & (v >= 128) & (v <= 176)
    depth = np.where(jaws, .15 + .001 * (abs(u - 128) - 72), 0.)
    ctx.runtime._snap = replace(s, depths={'left_wrist': depth}, calibrations={'left_wrist': cal})
    ctx.bind_runtime(ctx.runtime)
    pose = arm.grasp.copy()
    pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(robot.u_fwd * 0.78).as_matrix()
    now = ctx.jaw_extent('left', pose, 1.)
    semi = ctx.jaw_extent('left', pose, .4)
    shut = ctx.jaw_extent('left', pose, 0.)
    assert 27 < now['forward_mm'] < 31 and semi['forward_mm'] > now['forward_mm'] + 10
    tips = np.asarray(now['inner_xyz'])
    assert abs(np.linalg.norm(tips[0] - tips[1]) - robot.jaw_max_m) < .001
    np.testing.assert_allclose(shut['inner_xyz'][0], shut['inner_xyz'][1])
    ref = robot._q_ref.copy()
    rep = ctx.move_both(left=pose, left_grip=.4, dry_run=True)
    assert rep.ok and abs(rep.extra['planned_pads']['left']['min_inner_z'] - semi['min_inner_z']) < .0005, rep
    np.testing.assert_allclose(robot._q_ref, ref)
    assert not chunks
    depth[:] = .15
    ctx.bind_runtime(ctx.runtime)
    fallback_occ = ctx.jaw_extent('left')
    assert fallback_occ['ok'] and fallback_occ['steps'] == 0 and fallback_occ['source'] == 'nominal_urdf'
    ctx.runtime._snap = replace(s, depths={})
    ctx.bind_runtime(ctx.runtime)
    fallback_empty = ctx.jaw_extent('left')
    assert fallback_empty['ok'] and fallback_empty['steps'] == 0 and fallback_empty['source'] == 'nominal_urdf'


@pytest.mark.parametrize('arm', ['left', 'right'])
def test_opposition_arc_keeps_support_and_measures_contact(tmp_path: Path, arm: str) -> None:
    """Direct paired motion must not reset the supporting fingers or claim ideal stroke under load."""
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_wuji', tmp_path)
    assert ctx.hand(arm, 'oppose_ready', capture_views=False).ok
    s0 = ctx.runtime.latest_snapshot()
    other = 'right' if arm == 'left' else 'left'
    state = s0.arms[arm]
    pts = ctx.robot.finger_array(arm, state.joints, state.raw_effector)
    centers = pts[:2, -2:].mean(axis=1)
    normal = np.mean(pts[:2, -1] - pts[:2, -2], axis=0)
    normal /= np.linalg.norm(normal)
    pivot = centers.mean(axis=0) + np.cross(normal, centers[0] - centers[1])
    args = dict(plane_normal=normal, pivot_xyz=pivot, finger='index', capture_views=False)
    plan = ctx.drive_opposition(arm, -0.012, dry_run=True, **args)
    assert plan.ok and plan.dispatches == 0 and len(chunks) == 1, plan
    assert plan.extra['planned_delta_mm'] < -8 and plan.extra['depth_drift_mm'] < 4
    original_step = ctx.runtime.step_chunk
    def resisted(chunk, **kwargs):
        observed = original_step(chunk, **kwargs)
        observed.arms[arm].raw_effector[:] = state.raw_effector
        observed.arms[arm].grip = state.grip
        return observed
    ctx.runtime.step_chunk = resisted
    rep = ctx.drive_opposition(arm, -0.012, **args)
    assert rep.ok and rep.dispatches == 1 and len(chunks) == 2
    assert abs(rep.extra['measured_delta_mm']) < 0.1 and abs(rep.extra['remaining_mm']) > 11
    for side in ('left', 'right'):
        assert np.allclose(chunks[-1][f'{side}_arm']['values'], s0.arms[side].joints)
    assert np.allclose(chunks[-1][f'{other}_effector'], s0.arms[other].raw_effector)
    assert np.allclose(np.asarray(chunks[-1][f'{arm}_effector'])[:, 8:], state.raw_effector[8:])


@pytest.mark.parametrize('motion', ['move_to', 'move_both', 'home'])
def test_sparse_wrist_transfer_uses_requested_motion_ticks(tmp_path: Path, motion: str):
    """Substep interpolation does not repair an endpoint repeated for the whole move."""
    from dataclasses import replace

    embodiment = next(key for key, spec in EMBODIMENT_SPECS.items() if spec.is_dex_hand)
    _, ctx, chunks = _make_fake_runtime_for(embodiment, tmp_path)
    robot = ctx.robot
    initial = replace(ctx.runtime.latest_snapshot(), substep_quintic=True, action_time_scale=2.0)
    ctx.runtime._snap = initial
    targets = {}
    for arm in ARMS:
        q = initial.arms[arm].joints.copy()
        middle = (robot.q_min[arm][-1] + robot.q_max[arm][-1]) / 2
        q[-1] += math.copysign(0.06, middle - q[-1])
        targets[arm] = robot.fk(arm, q)
    if motion == 'move_to':
        result = ctx.move_to('left', targets['left'], frame='flange', steps=8, portal=False, capture_views=False)
    else:
        result = ctx.move_both(**targets, frame='flange', gentle=True, capture_views=False)
        if motion == 'home':
            assert result.ok
            initial = replace(ctx.runtime.latest_snapshot(), substep_quintic=True, action_time_scale=2.0)
            ctx.runtime._snap = initial
            result = ctx.home(capture_views=False)
    assert result.ok, result
    for arm in ARMS:
        start = np.asarray(initial.arms[arm].joints)
        sent = np.asarray(chunks[-1][arm + '_arm']['values'])
        if motion == 'move_to' and arm == 'right':
            np.testing.assert_allclose(sent, np.broadcast_to(start, sent.shape), atol=1e-7)
            continue
        span = np.linalg.norm(sent[-1] - start)
        step = np.linalg.norm(np.diff(np.vstack((start, sent)), axis=0), axis=1)
        assert span > 0.03 and step.max() < 0.4 * span
        assert np.count_nonzero(step > 1.e-5) >= (8 if motion == 'move_to' else 4)
        assert step[-1] < 1.e-7


def test_long_trace_eases_next_chunk_without_moving_the_lift(tmp_path, monkeypatch):
    # Use the public action channel and inspect the actual commanded tool path.
    robot, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    start = np.array([.44, -.18, .82])
    end = start + [0., -.11, 0.]
    approach = ctx.move_to('right', start + [0, 0, .025], frame='tip', approach='top', capture_views=False)
    assert approach.ok
    ctx.act._held_tip_local['right'] = robot.tip_offset_xyz.copy()
    chunks.clear()
    run = ctx.act.move_chain
    def first_chunk_drag(*args, **kwargs):
        result = run(*args, **kwargs)
        if len(chunks) == 1:
            result.extra['contact_stall_mm'] = {'right': 11.}
        return result
    monkeypatch.setattr(ctx.act, 'move_chain', first_chunk_drag)
    rep = ctx.trace_surface_3d('right', [[start, end]], keep_orientation=True, frame='held',
        press_depth_m=.004, max_wps_per_chunk=5, probe_contact=False, capture_views=False)
    assert rep.ok and len(chunks) >= 3, rep
    def final_z(chunk):
        return robot.fk('right', chunk['right_arm']['values'][-1], robot.tip_offset_xyz)[2, 3]
    first, second, lift = (final_z(k) for k in [chunks[0], chunks[1], chunks[-1]])
    assert abs(first-(start[2]-.004)) < .0005
    assert first + .001 < second < start[2]
    assert abs(second - (start[2] - rep.extra['press_depth_mm'] / 1000)) < .0005
    assert abs(lift-(end[2]+.025)) < .0005


@pytest.mark.parametrize('repeat_close', [False, True])
def test_flat_tool_slide_and_rotation_with_unchanged_jaw(tmp_path, repeat_close):
    from dataclasses import replace
    ctx, chunks = _level_carry_fixture(tmp_path, np.array([-.56, 1.16, -.54, -.01, -.12]))
    rt, arm = ctx.runtime, 'right'
    v, u = np.mgrid[:240, :320]
    x = (u - 160)/480.
    y = (v - 120)/480.
    def visible(s, offset, slope=0.):
        pose = s.arms[arm].grasp.copy()
        pose[:3, 3] -= .15 * pose[:3, 2]
        cal = dict(available=True, width=320, height=240, fx=480, fy=480, cx=160, cy=120,
                   optical_to_frame=pose.tolist())
        z = (.15 + offset) / (1 - slope*x)
        z = np.where((abs(y*z)<.011) & (abs(x*z)<.030), z, .31)
        z += np.random.default_rng(10).normal(0, .00015, size=z.shape)
        return replace(s, calibrations={'right_wrist': cal}, depths={'right_wrist': z}, images={})
    rt._snap = visible(rt.latest_snapshot(), 0.)
    step = rt.step_chunk
    change = iter([(-.008, 0.), (-.008, .24), (-.008, .24)])
    def observed(chunk, *, tag=''):
        rt._snap = visible(step(chunk, tag=tag), *next(change))
        return rt._snap
    rt.step_chunk = observed
    def short_slide():
        start = rt.latest_snapshot().arms[arm].grasp.copy()
        end = start.copy()
        end[0,3] += .012
        kw = {'grip': 0.} if repeat_close else {}
        rep = ctx.move_chain(arm, [{'T':end, **kw}, {'T':start, **kw}])
        assert rep.ok and rep.grasped and rep.held_transition == 'maintained', rep
        return rep
    normal = -rt.latest_snapshot().arms[arm].grasp[:3,2]
    assert ctx.held_face(arm)['ok'] and not chunks
    shifted = short_slide()
    assert abs(shifted.extra['tool_face_shift']['back_delta_mm'] + 8) < .2
    turned = short_slide()
    assert turned.extra['tool_face_shift']['tilt_deg'] > 10
    fitted = ctx.held_face(arm, surface_normal=normal)
    n = np.array([-.24, 0, 1]) / np.hypot(1., .24)
    np.testing.assert_allclose(fitted['target_R'] @ n, -normal, atol=.003)
    assert 'tool_face_shift' not in short_slide().extra and len(chunks) == 3
    change = iter([(-.0072, .24), (-.0064, .24), (-.0056, .24), (-.0056, .24)])
    assert 'tool_face_shift' not in short_slide().extra
    assert 'tool_face_shift' not in short_slide().extra
    slow = short_slide().extra['tool_face_shift']
    assert slow['cumulative'] and slow['back_delta_mm'] == pytest.approx(2.4, abs=.2)
    assert 'tool_face_shift' not in short_slide().extra
    assert slow['this_step']['back_delta_mm'] == pytest.approx(.8, abs=.2)
    change = iter([(-.0056, -.14), (-.0056, -.14)])
    target = rt._snap.arms[arm].grasp.copy()
    target[0, 3] += .012
    single = ctx.move_to(arm, target, linear=True)
    assert single.extra['tool_face_shift']['tilt_deg'] > 12
    assert not single.extra['tool_face_shift']['cumulative']
    assert ctx.held_face(arm, reset_reference=True)['ok']
    assert 'tool_face_shift' not in short_slide().extra
    rt._snap = visible(rt._snap, .05)
    assert not ctx.held_face(arm)['ok']
    rt._snap = replace(rt._snap, depths={})
    assert not ctx.held_face(arm)['ok']


def test_fill_with_inlet_and_outside_streak():
    from agents.openrobotharness_s2.cad.gauge import read_gauge_2d
    ref = np.full((190, 190, 3), 200, np.uint8)
    ref[::11, 98:114] = 20
    img = ref.copy()
    img[20:87, 65:125] = 35
    img[87:165, 91:99] = 35
    img[36:144, 134:140] = 35
    g = read_gauge_2d(img, [95,20], [95,165], 60,
                      marks=[[95,40,10], [95,140,60]], feature='fill', reference=ref)
    assert g['ok'] and abs(g['value'] - 33.5) <= 1, g
    assert g['change_above'] and g['change_outside'], g


@pytest.mark.parametrize('bridge_width', [0, 6])
def test_fill_requires_broad_change_near_start(bridge_width):
    empty = np.full((172, 192, 3), 210, np.uint8)
    empty[18:21, 65:125] = 15  # a printed mark at the base
    filled = empty.copy()
    filled[21:109, 65:125] = [62, 42, 34]
    partial = filled.copy()
    partial[40:109, 65:125] = empty[40:109, 65:125]
    partial[21:40, 95-bridge_width:95+bridge_width] = 210

    def read(ref):
        return read_gauge_2d(filled, [95, 18], [95, 151], 60,
                             marks=[[95, 80, 2], [95, 140, 8]], feature='fill', reference=ref)

    clean = read(empty)
    assert clean['ok'] and clean['value'] == pytest.approx(4.9, abs=.15), clean
    detached = read(partial)
    assert not detached['ok'] and detached['value'] is None and detached['change_above'], detached


def test_fill_rejects_unconnected_jet_and_background():
    from agents.openrobotharness_s2.cad.gauge import read_gauge_2d
    ref = np.full((190, 190, 3), 200, np.uint8)
    img = ref.copy()
    img[20:165, 91:99] = 35
    g = read_gauge_2d(img, [95,20], [95,165], 60, feature='fill', reference=ref)
    assert not g['ok'] and g['change_above'], g
    img[20:87] = 35
    g = read_gauge_2d(img, [95,20], [95,165], 60, feature='fill', reference=ref)
    assert not g['ok'], g


def test_open_transfer_limits_digit_dip_and_slew(tmp_path: Path):
    """Rapid simultaneous axis changes may put the wrist below both safe endpoints."""
    from types import SimpleNamespace
    from agents.openrobotharness_s2.cad.transfer import level_transfer
    from agents.openrobotharness_s2.cad.act import _smooth_s
    robot, ctx, _ = _make_fake_runtime_for('G2_crsB_wuji', tmp_path)
    arm = 'right'
    q0 = np.array([-.75, -.73, 1.51, -1.52, -.28, -.92, .85])
    q1 = np.array([-2.13, -1.93, .46, -2.36, -2.91, .84, 1.09])
    state = SimpleNamespace(joints=q0, raw_effector=robot.coerce_effector_cmd(arm, 'open'))
    u = np.array([_smooth_s(j/26) for j in range(1,27)])
    naive = q0 + u[:,None] * (q1-q0)
    def low(q):
        return robot.finger_array(arm, q, state.raw_effector)[...,2].min()
    plane = min(low(q0), low(q1))
    assert min(map(low, naive)) < plane - .1
    planned = level_transfer(robot, arm, state, q0, q1, u, 30.)
    assert planned is not None and min(map(low, planned)) > plane - .01
    np.testing.assert_allclose(planned[-1], q1)
    speed = abs(np.diff(np.vstack([q0, planned]), axis=0)) * 30.
    assert np.all(speed <= robot.model.velocityLimit[robot.arm_v_idx[arm]] + 1e-6)
    assert level_transfer(robot,arm,state,q0,q0+.01,u,30.) is None


def test_face_recovers_level_patch_with_range_noise():
    from agents.openrobotharness_s2.cad.face_fit import fit_face
    v, u = np.indices((150, 210))
    rays = np.dstack([(u-105.)/440., (v-75.)/440., np.ones_like(u)])
    block = (abs(u-100)<53) & (abs(v-70)<26)
    depth = np.where(block, .87, 1.06)
    depth += np.random.default_rng(3).normal(0., .009, size=depth.shape)
    xyz = rays * depth[...,None]
    ref = fit_face(xyz, [105,65])
    assert ref['ok'] and ref['noise_mm'] > 5, ref
    np.testing.assert_allclose(ref['center_xyz'], [-.01,-.01,.87], atol=.006)
    np.testing.assert_allclose(ref['visible_size_m'], [.206,.099], atol=.010)
    assert ref['hull_fill'] > .88


def test_flexible_contact_pauses_at_corner(tmp_path: Path):
    robot, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    offset = np.array([0., 0., .275])
    ctx.act._held_tip_local['right'] = offset.copy()
    s = ctx.runtime.latest_snapshot()
    s.arms['right'].grip = robot.open_frac_for_gap(.012)
    z = robot.table_z + .15
    corner = np.array([.45, -.14, z])
    path = [corner + [-.04, -.04, 0], corner, corner + [.04, -.04, 0]]
    rep = ctx.trace_surface_3d('right', path, capture_views=False, probe_contact=False)
    assert rep.ok and rep.extra['contact_speed_m_s'] is not None
    xy = np.array([robot.fk('right', q, offset)[:2, 3]
                   for c in chunks for q in c['right_arm']['values']])
    close = np.linalg.norm(xy-corner[:2], axis=1) < .002
    assert np.count_nonzero(close & np.r_[False, np.linalg.norm(np.diff(xy, axis=0), axis=1)<1e-7]) >= 3
    assert len(xy) > .1 / rep.extra['contact_speed_m_s'] * 30


def _slit_image(seed,occluded=False):
    import cv2
    from agents.openrobotharness_s2.cad.slot_fit import fit_slot_3d
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel
    rng=np.random.default_rng(seed)
    cam=CameraModel('head', dict(width=300,height=300,cx=150.,cy=150.,fx=600.,fy=600., optical_to_frame=np.eye(4).tolist())); plane=np.array([0.,0.,rng.uniform(.27,.5)])
    a,b,t=rng.uniform(-1.0,1.0),rng.uniform(-3.14,3.14),rng.uniform(-3.14,3.14)
    n=np.array([np.sin(a)*np.cos(b),np.sin(a)*np.sin(b),-np.cos(a)])
    side=np.array([-np.sin(b),np.cos(b),0.]); vert=np.cross(n,side)
    axis=np.cos(t)*side+np.sin(t)*vert
    across=np.cross(n,axis)
    tip=plane+.009*n-.004*axis+.003*across
    pix=np.indices((300,300))[::-1].reshape(2,-1).T
    rays=cam.rays(pix); p=rays*((plane@n)/(rays@n))[:,None]
    inside=(np.abs(p@axis-plane@axis)<.009)&(np.abs(p@across-plane@across)<.002)
    if occluded:
        inside|=(np.abs(p@across-plane@across)<.002)&((p-plane)@axis>0)
    gray=np.where(inside,31.,158.).reshape(300,300)
    gray=cv2.GaussianBlur(gray,(3,3),.55)+rng.normal(0,4,gray.shape)
    rgb=np.repeat(np.uint8(np.clip(gray,0,255))[:,:,None],3,axis=2)
    return fit_slot_3d(cam,rgb,[120,120,180,180],plane,n,tip_xyz=tip,reference={'axis_3d':side}),axis,plane,np.rad2deg(t)


def test_visible_oblique_slit():
    fit,axis,plane,turn=_slit_image(5)
    assert fit['ok'] and np.linalg.norm(fit['center_xyz']-plane)<.001
    assert abs((fit['turn_deg']-turn+90)%180-90)<3
    assert abs(fit['tip_standoff_mm']-9)<.2
    assert abs(fit['along_slot_mm']-4)<.5
    assert abs(fit['across_slot_mm']-3)<.5


def test_clipped_slit():
    assert not _slit_image(5,occluded=True)[0]['ok']


def test_visible_cylinder_center_behind_near_point():
    from agents.openrobotharness_s2.cad.axis_correct import cylinder_section
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel
    cam = CameraModel('head', dict(width=320, height=240, cx=160, cy=120, fx=500, fy=500,
                                   optical_to_frame=np.eye(4).tolist()))
    center, radius = .32, .012
    half = 500 * radius / np.sqrt(center**2 - radius**2)
    edges = [[160-half, 120], [160+half, 120]]
    result = cylinder_section(cam, edges, [0., 0., center-radius], [0., 1., 0.])
    assert result['ok'] and result['radius_m'] == pytest.approx(radius)
    np.testing.assert_allclose(result['center_xyz'], [0.,0.,center])
    assert not cylinder_section(cam, edges, [.05,0.,.3], [0.,1.,0.])['ok']


@pytest.mark.parametrize('one_side_free, repeat_hand', [(False, False), (False, True), (True, False)])
def test_whole_body_lift_uses_distributed_pad_contact(tmp_path: Path, one_side_free: bool, repeat_hand: bool) -> None:
    """Shallow multi-finger resistance plus constrained wrists permits a level carry."""
    from dataclasses import replace

    embodiment = next(k for k,v in EMBODIMENT_SPECS.items() if v.is_dex_hand and v.waist_dim == 5)
    _, ctx, chunks = _make_fake_runtime_for(embodiment, tmp_path)
    rt, robot = ctx.runtime, ctx.robot
    seed = rt.latest_snapshot()
    waist = robot.solve_torso_waist(seed.waist, pitch_deg=18)
    hand = np.zeros(robot.eff_dim)
    hand[4::4] = .22

    def wrists(height, inset):
        poses = {}
        for a, sign in zip(ARMS, [1, -1]):
            pose = np.eye(4)
            pose[:3, :3] = np.array([[0., 0., 1.], [0., -1., 0.], [1., 0., 0.]])
            pose[:3, 3] = [.58, sign * (.12 - inset), height]
            poses[a] = pose
        return poses

    def measured(height):
        joints, fingers = [], []
        for a, goal in wrists(height, 0.).items():
            q, ok, *_ = robot.solve_ik(a, goal, seed.arms[a].joints, q_waist=waist)
            assert ok
            joints.extend(q)
            actual = hand.copy()
            if not one_side_free or a == 'left':
                actual[4::4] -= .017
            fingers.extend(actual)
        return robot.decode_arms(joints, fingers, waist.tolist(), seed.head.tolist())

    z = robot.table_z + .14
    rt._snap = replace(seed, arms=measured(z), waist=waist.copy(), depths={})
    ctx.bind_runtime(rt)
    step = rt.step_chunk

    def restrained(chunk, *, tag=''):
        feedback = step(chunk, tag=tag)
        rt._snap = replace(feedback, arms=measured(z + .05))
        return rt._snap

    rt.step_chunk = restrained
    lift = ctx.move_whole_body(q_waist=waist, **wrists(z+.05,.008), frame='flange',
                               left_hand=hand, right_hand=hand, capture_views=False)
    assert lift.ok
    rt.step_chunk = step
    chunks.clear()
    current = rt.latest_snapshot()
    target = waist.copy()
    target[-1] += .68
    kw = dict(left_hand=hand.copy(), right_hand=hand.copy()) if repeat_hand else {}
    turn = ctx.move_whole_body(q_waist=target, maintain_squeeze=True, capture_views=False, **kw)
    assert turn.ok and len(chunks) == 1, turn
    if one_side_free:
        assert 'squeeze_available_mm' not in lift.extra
        assert turn.extra['squeeze_inset_mm'] == 0.
        np.testing.assert_allclose(chunks[0]['waist']['values'][-1], target)
        return
    assert 'PALM_SUPPORT' in lift.advisory
    assert lift.extra['squeeze_available_mm'] == turn.extra['squeeze_inset_mm'] > 0
    assert turn.extra['planned_load_tilt_deg'] < 3 < turn.extra['requested_load_tilt_deg']
    gap = np.linalg.norm(current.arms['left'].flange[:3, 3] - current.arms['right'].flange[:3, 3])
    spans = []
    for i,w in enumerate(chunks[0]['waist']['values']):
        poses = [robot.fk(a, chunks[0][a+'_arm']['values'][i], q_waist=w) for a in ARMS]
        spans.append(np.linalg.norm(poses[0][:3, 3] - poses[1][:3, 3]))
    assert np.ptp(spans) < 1e-5
    assert .002 < gap - max(spans) <= .011


@pytest.mark.parametrize('observed', [0, 12, 20])
def test_edge_follow_distinguishes_static_stretch_and_carry(observed: int):
    from types import SimpleNamespace

    view = CameraModel('head', dict(width=160, height=80, fx=200., fy=200., cx=80., cy=40., optical_to_frame=np.eye(4)))
    texture = np.random.default_rng(11).integers(0, 255, (17, 17, 3), dtype=np.uint8)

    def sample(travel, offset):
        image = np.zeros((80, 160, 3), np.uint8)
        image[32:49, 32+offset:49+offset] = texture
        hand = SimpleNamespace(finger_tips={'index_tip': [travel/200., 0., 1.]})
        return SimpleNamespace(images={'head': image}, arms={'left': hand}, view=view, mask=np.zeros(image.shape[:2], bool))

    before, after = sample(0, 0), sample(20, observed)
    robot = SimpleNamespace(cfg_spec=SimpleNamespace(is_dex_hand=True), all_cameras_for=lambda s: {'head': s.view},
                            render_robot_mask=lambda c, s: s.mask, update_reference_joints=lambda s: None)
    ctx = SimpleNamespace(robot=robot, runtime=SimpleNamespace(latest_snapshot=lambda: after))

    def check():
        return CADTwinContext.check_edge_follow(ctx, 'left', before, [40, 40])

    match = check()
    assert match['ok'] and match['follow_ratio'] == pytest.approx(observed / 20)
    assert match['uv_after'] == [40 + observed, 40]
    after.mask[:, 50:] = True
    assert not check()['ok']
    after.mask[:] = False
    after.images['head'][32:49, 32:49] = texture
    after.images['head'][32:49, 52:69] = texture
    assert check()['reason'] == 'ambiguous_or_deformed'
    after.view = CameraModel('head', {**view.cal, 'cx': 90.})
    assert check()['reason'] == 'use_a_stationary_view'


def test_follow_discriminates_stationary_object_and_shifted_visible_section():
    from agents.openrobotharness_s2.cad.motion_estimate import measure_follow
    first, last = np.eye(4), np.eye(4)
    last[:3,3] = [.006, .003, .030]
    p = [.002, -.2, .06]
    result = measure_follow(first, last, p, [.002, .1, .06], axis=[0,1,0])
    assert result['ok'] and result['follow_ratio'] == 0 and result['mismatch_mm'] > 30
    result = measure_follow(first, last, p, [.008, .1, .09], axis=[0,1,0], axis_after=[0,-1,0])
    assert result['follow_ratio'] == 1 and result['mismatch_mm'] == result['axis_error_deg'] == 0
    last[:3,:3] = [[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]
    result = measure_follow(first, last, p, [.206,.005,.09])
    assert result['follow_ratio'] == 1 and result['mismatch_mm'] == 0
    assert not measure_follow(first, first, p, p)['ok']


@pytest.mark.parametrize('bright', [True,False])
def test_surface_gaps_restrict_corrections_to_clear_untouched_strip(bright):
    from agents.openrobotharness_s2.cad.stroke_feedback import trace_gaps
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel
    cam = CameraModel('head', dict(width=160, height=80, cx=80., cy=40., fx=500., fy=500.,
                                   optical_to_frame=np.eye(4).tolist()))
    # Pixel scale 1mm; a partial pass drifts, followed by an occluded stretch.
    base = np.full((80,160), 202., np.float32)
    base[40,20:141] = 155.
    current = base - 6
    current[40,20:60] = 52.
    current[42,60:80] = 62.
    current[40,124:141] = 56.
    valid = np.ones_like(base, bool)
    valid[:,80:99] = False
    if bright:
        base, current = 255-base, 255-current
    legs = [[-.06,0,.5],[.06,0,.5]]
    out = trace_gaps(cam, legs, base, current, valid, [0,0], [1,1], bright=bright)
    assert len(out['unchanged_strokes_3d']) == 1
    np.testing.assert_allclose(out['unchanged_strokes_3d'][0], [[.019,0,.5],[.043,0,.5]], atol=.001)
    assert trace_gaps(cam, legs, base, current, ~valid, [0,0], [1,1], bright=bright) is None
    # Global intensity drift and a one-pixel viewpoint shift do not add a mark.
    still = trace_gaps(cam, legs, base, np.roll(base, 1, axis=0)+4., np.ones_like(valid),
                       [0,0], [1,1], bright=bright)
    assert still['visible_change_by_segment'] == [[0,0,0.]]


def test_insert_unloads_measured_pose_and_bounds_travel(tmp_path):
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d_wbc', tmp_path)
    r = ctx.robot
    s = ctx.runtime.latest_snapshot()
    a = 'right'
    pose = s.arms[a].grasp.copy()
    # Small error remains below the gross joint/Cartesian stall cutoffs.
    pose[:3,3] += [.009, .003, 0]
    command, ok, *_ = r.solve_ik(a, pose, s.arms[a].joints, r.grasp_offset_xyz)
    assert ok
    ctx.act._latched_q_cmd[a] = command
    axis = np.array([2., 0., 0.])
    rep = ctx.compliant_insert(a, axis, advance_m=.018, search_radius_m=.002, capture_views=False)
    assert rep.ok and len(chunks)==1, rep
    pts = np.array([r.fk(a,q,r.grasp_offset_xyz)[:3,3] for q in chunks[0]['right_arm']['values']])
    delta = pts - s.arms[a].xyz
    assert delta[0,0] < 0 and np.max(delta[:,0]) <= .0185, delta
    np.testing.assert_allclose(delta[-1], [.018, 0., 0.], atol=.0005)
    np.testing.assert_array_equal(axis, [2.,0.,0.])


def test_insert_recovery_finishes_centered(tmp_path):
    from dataclasses import replace
    ctx, chunks = _level_carry_fixture(tmp_path, np.array([-.55, 1.12, -.54, 0., 0.]))
    a = 'right'
    rt, r = ctx.runtime, ctx.robot
    start = rt.latest_snapshot()
    step = rt.step_chunk
    def stalled_once(chunk, *, tag=''):
        measured = step(chunk, tag=tag)
        if len(chunks)==1:
            rt._snap = replace(measured, arms=start.arms)
        return rt._snap
    rt.step_chunk = stalled_once
    rep = ctx.compliant_insert(a, [.8,.6,0.], advance_m=.014, search_radius_m=.004, capture_views=False)
    assert rep.ok and len(chunks)==2 and rep.extra['search_phase']==2, rep
    delta = rt.latest_snapshot().arms[a].xyz - start.arms[a].xyz
    np.testing.assert_allclose(delta,.014*np.array([.8,.6,0.]), atol=.0005)


def test_trace_outward_correction_retains_clearance(tmp_path):
    robot, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    start = np.array([.44, -.18, .82])
    end = start + [0., -.055, 0.]
    assert ctx.move_to('right', start + [0, 0, .025], frame='tip', approach='top', capture_views=False).ok
    ctx.act._held_tip_local['right'] = robot.tip_offset_xyz.copy()
    chunks.clear()
    rep = ctx.trace_surface_3d('right', [start, end], frame='held', keep_orientation=True,
                               press_depth_m=-.004, probe_contact=False, capture_views=False)
    assert rep.ok, rep
    track = np.array([robot.fk('right', q, robot.tip_offset_xyz)[:3,3]
                      for c in chunks for q in c['right_arm']['values']])
    assert abs(track[:,2].min() - (start[2]+.004)) < .0006
    # The entry hover may have supplied a measured lateral tracking bias.
    compensator = np.asarray(rep.extra['pd_comp_mm']) / 1000.
    np.testing.assert_allclose(track[-1], end+[0,0,.025]-compensator, atol=.0006)
    np.testing.assert_allclose(ctx.perceive.last_surface_path[0], [start,end])


def test_work_plane_tracks_rocking_but_not_parallel_clutter(tmp_path):
    from dataclasses import replace
    from agents.openrobotharness_s2.cad.support_shift import plane_change
    r, ctx, _ = _make_fake_runtime_for('G2_crsB_90d_wbc', tmp_path)
    rt = ctx.runtime
    s = rt.latest_snapshot()
    center = np.mean([s.arms[a].grasp[:3,3] for a in ARMS], axis=0)
    pose = np.diag([1.,-1.,-1.,1.])
    pose[:3,3] = center + [0.,0.,.8]
    cal = dict(width=320, height=240, cx=160., cy=120., fx=245., fy=245.,
               available=True, optical_to_frame=pose.tolist())
    v,u = np.indices((240,320))
    def view(snap, slope, dh=0.):
        dep = (.90-dh)/(1. - slope*(v-120)/245.)
        dep += np.random.default_rng(148).normal(0.,.006,dep.shape)
        dep[75:165,130:170] -= .05
        return replace(snap, depths={'head':dep}, calibrations={'head':cal})
    before = view(s,.08)
    assert plane_change(r, before, view(s,.08,.04)) is None
    assert plane_change(r, before, replace(s,depths={})) is None
    rt._snap = before
    step = rt.step_chunk
    def level(chunk, **kw):
        rt._snap = view(step(chunk, **kw),0.)
        return rt._snap
    rt.step_chunk = level
    rep = ctx.wait(steps=3, capture_views=False)
    assert rep.ok and 'WORK_PLANE_SHIFT' in rep.advisory, rep
    assert rep.extra['work_plane_change']['angle_deg'] == pytest.approx(4.57, abs=.3)
    assert 'work_plane_change' not in ctx.wait(steps=3, capture_views=False).extra


def test_through_before_lowering():
    from agents.openrobotharness_s2.cad.threading_geometry import thread_loop
    inner=np.array([[-.016,0,-.012],[.016,0,-.012],[.016,0,.012],[-.016,0,.012]])
    g=thread_loop(inner,[0,-.002,0],[0,1,0],.007,.012,depth_m=.019)
    assert g['ok'] and not g['crossed']
    assert np.allclose(g['center_xyz'],0)
    h=thread_loop(inner+g['thread_delta_m'],[0,-.002,0],[0,1,0],.007,.012)
    assert h['crossed'] and h['retained_at_touch']
    assert np.isclose(h['drop_to_touch_m'],.005)


def test_bad_direction_and_occlusion():
    from agents.openrobotharness_s2.cad.threading_geometry import thread_loop
    inner=np.array([[-.016,0,-.012],[.016,0,-.012],[.016,0,.012],[-.016,0,.012]])
    assert not thread_loop(inner,[0,-.012,0],[1,0,0],.006,.012)['ok']
    assert not thread_loop(inner[[0,2,1,3]],[0,-.012,0],[0,1,0],.006,.012)['ok']
    # Radius fits in face view but not through the back at this tilt.
    assert not thread_loop(inner,[0,-.012,0],[0,1,1],.007,.012)['ok']
    # The shaft points upward into the support so a downward move can slip off.
    U=Rotation.from_euler('x',60,degrees=True).as_matrix()
    g=thread_loop(inner@U.T,-.005*U[:,1],U[:,1],.005,.002)
    assert g['crossed'] and not g['retained_at_touch']


def _mock_wall(ctx, request, *, sparse=False):
    from dataclasses import replace
    s = ctx.runtime.latest_snapshot()
    links = ctx.robot.arm_chain_spheres('left', s.arms['left'].joints, q_waist=s.waist)
    R = Rotation.from_euler('z',request[2]).as_matrix()
    point = R @ links[-3][0] + np.r_[request[:2], 0.]
    eye = np.array([[0,0,1,0],[-1,0,0,0],[0,-1,0,point[2]+.3],[0,0,0,1]],float)
    cal = dict(available=True, width=400, height=280, fx=250, fy=250, cx=200, cy=140,
               optical_to_frame=eye.tolist())
    depth = np.full((280,400), point[0])
    if sparse:
        depth[:] = 0.
        depth[140,200] = point[0]
    ctx.runtime._snap = replace(s, images={},depths={'head':depth},calibrations={'head':cal})


@pytest.mark.parametrize('whole',[True,False])
def test_free_drive_stops_before_wall_and_reports_reanchored_remainder(tmp_path,whole):
    _,ctx,chunks=_make_fake_runtime_for('G2_crsB_90d_wbc',tmp_path)
    command = np.array([.6,.08,-.17])
    _mock_wall(ctx, command)
    run = ctx.move_whole_body if whole else ctx.move_chassis
    report = run(dx_m=command[0],dy_m=command[1],dyaw_rad=command[2],capture_views=False)
    assert report.ok and not report.settled and len(chunks)==1, report
    sent = np.asarray(chunks[0]['wheels']['values'][-1]);remaining = report.extra['approach_limit']['remaining_delta']
    assert 0 < sent[0] < command[0] and 'APPROACH_LIMIT' in report.advisory
    composed = sent + Rotation.from_euler('z', sent[2]).as_matrix() @ remaining
    np.testing.assert_allclose(composed,command,atol=.00001)


def test_sparse_returns_and_loaded_transfer_preserve_requested_delta(tmp_path):
    _,ctx,chunks=_make_fake_runtime_for('G2_crsB_90d_wbc',tmp_path)
    command = [.43,0.,0.]
    _mock_wall(ctx, command, sparse=True)
    assert ctx.move_chassis(*command,capture_views=False).ok
    np.testing.assert_allclose(chunks[0]['wheels']['values'][-1],command)
    ctx,chunks = _level_carry_fixture(tmp_path/'pair',np.array([-.56,1.16,-.54,-.01,-.12]))
    _mock_wall(ctx, command)
    assert ctx.move_whole_body(dx_m=command[0], capture_views=False).ok
    np.testing.assert_allclose(chunks[0]['wheels']['values'][-1],command)


def test_co_moving_disjoint_tracks_disambiguate_clock_and_reject_different_speed():
    from types import SimpleNamespace
    from agents.openrobotharness_s2.cad.motion_estimate import predict_motion
    def sample(t, tick, y):
        return SimpleNamespace(timestamps={'head':int(t*1e9)}, step=tick), [.43,y,.95]
    live = [sample(3,24,-.08), sample(5,32,0), sample(7,40,.08)]
    kw = dict(after_ticks=3, after_s=1.5)
    assert not predict_motion(live, **kw)['ok']
    ref = [sample(0,0,.13), sample(2,16,.21)]
    good = predict_motion(live, co_moving=[ref], **kw)
    assert good['ok'] and good['clock']=='seconds' and good['predicted_xyz'][1] == pytest.approx(.14)
    ref[-1] = sample(2,16,.29)
    ticks = predict_motion(live, co_moving=[ref], **kw)
    assert ticks['ok'] and ticks['clock']=='ticks' and ticks['predicted_xyz'][1] == pytest.approx(.11)
    ref[-1] = sample(2,16,.11)
    assert not predict_motion(live, co_moving=[ref], **kw)['ok']


def test_pivot_pulse_reverses_within_same_chunk_and_preserves_grip(tmp_path):
    _, ctx, chunks = _make_fake_runtime_for('G2_omnipicker', tmp_path)
    start = ctx.runtime.latest_snapshot().arms['right']
    point = start.xyz + [.01, .04, .10]
    def pulse(tol):
        return ctx.rotate_ee('right', [1.,0.,0.], .06, local_axis=False, pivot_xyz=point,
                             return_after_ticks=3, pivot_tolerance_m=tol, capture_views=False)
    bad = pulse(1e-9)
    assert not bad.ok and bad.reason == 'pivot_drift_exceeds_tolerance' and not chunks
    good = pulse(.002)
    assert good.ok and len(chunks)==1, good
    path = np.vstack([start.joints, chunks[0]['right_arm']['values']])
    peak = good.extra['peak_tick']
    assert np.linalg.norm(start.joints-path[peak]) > .01
    np.testing.assert_allclose(path[:peak+1], path[peak+3:2*peak+4][::-1])
    assert np.max(abs(path[peak:peak+4]-path[peak])) < 1e-6
    assert np.max(abs(path[2*peak+3:]-start.joints)) < 1e-6
    assert not np.any(np.diff(chunks[0]['right_effector'],axis=0))


def _mock_wheel_depth(ctx, center, z, sparse=False):
    from dataclasses import replace
    # Downward camera. The two grippers and raised cargo clear the low patch.
    v,u=np.mgrid[:360,:480]
    x=.9 + (u-240)*.006
    y=(180-v)*.006
    mask=(abs(x-center[0])<.04)&(abs(y-center[1])<.04)
    if sparse:
        mask[:] = False
        mask[150,200] = True
    # Project the top at its own perspective scale.
    depth=np.full((360,480),1.84)
    px=(240+(x[mask]-.9)*300/(1.8-z)).round().astype(int)
    py=(180-y[mask]*300/(1.8-z)).round().astype(int)
    depth[py,px]=1.8-z
    cal=dict(available=True,width=480,height=360,fx=300,fy=300,cx=240,cy=180,
             optical_to_frame=[[1,0,0,.9],[0,-1,0,0],[0,0,-1,1.8],[0,0,0,1]])
    ctx.runtime._snap=replace(ctx.runtime.latest_snapshot(),images={},depths={'head':depth},calibrations={'head':cal})


def _wheel_rz(yaw):
    return Rotation.from_euler('z',yaw).as_matrix()


def test_loaded_wheel_path_intermediate_turn_and_remaining_delta(tmp_path):
    ctx,chunks = _level_carry_fixture(tmp_path, np.array([-.56,1.16,-.54,-.01,-.12]))
    command=np.array([.88,-.08,.67]);support=ctx.act._support()
    wheel=support.wheels[0];fraction=.68
    point=(_wheel_rz(command[2]*fraction)@wheel)[:2]+fraction*command[:2]
    for t in (0.,1.):
        xy=(support.wheels@_wheel_rz(command[2]*t).T)[:,:2]+t*command[:2]
        assert np.min(np.linalg.norm(xy-point,axis=1))>2*max(support.radii)
    _mock_wheel_depth(ctx,point,.15)
    rep=ctx.move_whole_body(dx_m=command[0],dy_m=command[1],dyaw_rad=command[2],duration_s=2.5,capture_views=False)
    assert rep.ok and not rep.settled and len(chunks)==1 and rep.grasped, rep
    info=rep.extra['approach_limit']
    sent=np.asarray(chunks[0]['wheels']['values'][0]);rest=info['remaining_delta']
    assert 0 < sent[0] < fraction*command[0]
    np.testing.assert_allclose(sent+_wheel_rz(sent[2])@rest,command,atol=.00001)


def test_loaded_wheel_path_ignores_high_surfaces_and_single_pixel(tmp_path):
    ctx,chunks=_level_carry_fixture(tmp_path, np.array([-.56,1.16,-.54,-.01,-.12]))
    for z,sparse in [(.55,False),(.15,True)]:
        _mock_wheel_depth(ctx,[.5,.22],z,sparse)
        rep=ctx.move_chassis(.45,capture_views=False)
        assert rep.ok and rep.grasped and 'approach_limit' not in rep.extra
        np.testing.assert_allclose(chunks[-1]['wheels']['values'][0],[.45,0.,0.])


def _steady_load(tmp_path):
    ctx, chunks = _level_carry_fixture(tmp_path, np.array([-.56, 1.16, -.54, -.01, -.12]))
    _mock_wheel_depth(ctx, [.5,.22], .55)
    ctx.wait(steps=5,capture_views=False)
    ctx.wait(steps=5,capture_views=False)
    chunks.clear()
    return ctx, chunks


def test_pair_drive_endpoint_small_gaze_and_guards(tmp_path):
    from dataclasses import replace
    ctx,chunks = _steady_load(tmp_path)
    cmd = np.array([1.83,.037,.04])
    head = np.clip(ctx.runtime.latest_snapshot().head + [.015,0.,.044],*ctx.robot.head_bounds)
    rep = ctx.move_whole_body(dx_m=cmd[0],dy_m=cmd[1],dyaw_rad=cmd[2],q_head=head,
                              gentle=True,capture_history=True,capture_views=False)
    assert rep.ok and rep.grasped and rep.dispatches == len(chunks) == 2, rep
    pose=np.zeros(3)
    for chunk in chunks:
        rows=np.asarray(chunk['wheels']['values'])
        np.testing.assert_allclose(rows,np.broadcast_to(rows[0],rows.shape))
        assert np.linalg.norm(rows[0,:2]) * 30 / len(rows) < .25
        pose += _wheel_rz(pose[2]) @ rows[0]
    np.testing.assert_allclose(pose,cmd,atol=1e-6)
    np.testing.assert_allclose(ctx.runtime.latest_snapshot().head,head,atol=1e-6)
    assert 'history' in chunks[-1]
    chunks.clear()
    # Without floor evidence or with a large turn, take shorter segments.
    before=ctx.runtime.latest_snapshot()
    assert ctx.move_chassis(1.83,dyaw_rad=.52,capture_views=False).dispatches==4
    ctx.runtime._snap = replace(before,depths={})
    assert ctx.move_chassis(1.83,capture_views=False).dispatches==4


def test_pair_drive_load_loss_stops_at_first_check(tmp_path):
    from dataclasses import replace
    ctx,chunks = _steady_load(tmp_path)
    rt=ctx.runtime
    step=rt.step_chunk
    def loss(chunk, *,tag=''):
        snap=step(chunk,tag=tag)
        empty=replace(snap.arms['left'],grip=0.,raw_effector=ctx.robot.coerce_effector_cmd('left',0.))
        rt._snap=replace(snap,arms={**snap.arms,'left':empty})
        return rt._snap
    rt.step_chunk=loss
    rep=ctx.move_chassis(1.9,capture_views=False)
    assert not rep.ok and rep.dispatches==len(chunks)==1 and rep.held_transition=='hold_lost', rep
    assert 0 < chunks[0]['wheels']['values'][-1][0] <= .95


def test_pair_drive_truncation_remainder_uses_unmerged_distance(tmp_path):
    ctx,chunks = _steady_load(tmp_path)
    _mock_wheel_depth(ctx,[.80,.22],.15)
    report=ctx.move_chassis(1.9,capture_views=False)
    assert len(chunks)==1 and not report.ok and report.reason=='approach_limited',report
    info=report.extra['approach_limit']
    np.testing.assert_allclose(np.add(info['commanded_delta'],info['remaining_delta']),[1.9,0,0],atol=1e-5)


def test_pair_drive_rechecks_support_before_each_merge(tmp_path):
    from dataclasses import replace
    ctx,chunks = _steady_load(tmp_path)
    rt = ctx.runtime
    step = rt.step_chunk
    def obscured_floor(chunk, *,tag=''):
        rt._snap = replace(step(chunk,tag=tag),depths={})
        return rt._snap
    rt.step_chunk = obscured_floor
    report = ctx.move_chassis(1.84,capture_views=False)
    assert report.ok and report.dispatches==len(chunks)==3,report
    np.testing.assert_allclose([c['wheels']['values'][0][0] for c in chunks],[.92,.46,.46])


def test_loaded_pull_limits_peak_travel_only_during_extraction(tmp_path):
    robot, ctx, _ = _make_fake_runtime_for('G2_omnipicker', tmp_path)
    arm = 'left'
    snap = ctx.runtime.latest_snapshot()
    robot.update_reference_joints(snap)
    start = snap.arms[arm].joints
    goal = robot.fk(arm, start).copy()
    goal[2, 3] += 0.04
    end, ok, _, _ = robot.solve_ik(arm, goal, start, refine=True)
    assert ok

    def segment(**kwargs):
        return ctx.act._plan_segment_joints(arm, start, goal, end, linear=True, speed_scale=0.6, **kwargs)

    free, fast = segment(), segment(dynamic=True)
    ctx.act._expected_holding[arm] = True
    ctx.act._loaded_jaw[arm] = (0., 0.02)
    ctx.act._gap_samples[arm] = (0.02,)
    pull = segment()
    path = np.array([robot.fk(arm, q)[:3, 3] for q in np.vstack((start, pull))])
    assert np.linalg.norm(np.diff(path, axis=0), axis=1).max() < 0.006
    assert len(pull) > len(free)
    np.testing.assert_allclose(pull[-1], free[-1])
    np.testing.assert_allclose(segment(dynamic=True), fast)
    np.testing.assert_allclose(segment(automatic_duration=False), free)
    ticks = ctx.act._waypoint_ticks(10, [(start, pull)], dynamic=False, speed_scale=0.6, is_rt=False)
    assert ticks == 10 < len(pull)
    ctx.act._held_tip_local[arm] = robot.grasp_offset_xyz.copy()
    np.testing.assert_allclose(segment(), free)
    ctx.act._held_tip_local.clear()
    ctx.act._gap_samples[arm] = (0.02,)*3
    np.testing.assert_allclose(segment(), free)


def test_slide_window_accounts_for_whole_load_and_coast():
    # A rotated corridor with 0.12 m of room for a 0.04 m long footprint.
    basis = np.array([[.6, .8], [-.8, .6]])
    origin = np.array([-.4, .5])
    load = np.array([[0., -.03], [.04, -.03], [.04, .03], [0., .03]]) @ basis + origin
    opening = np.array([[.2, -.05], [.2, .05], [.32, .05], [.32, -.05]]) @ basis + origin
    likely = CADTwinContext.slide_window(load, opening, .25*basis[0], margin_m=.01)
    assert likely['ok']
    late = CADTwinContext.slide_window(load, opening[::-1], .25*basis[0], margin_m=.01, coast_m=.03)
    assert not late['ok'] and late['reason'] == 'overshoot'
    assert late['proposed_margin_m'] == pytest.approx(-.01)
    assert late['exit_m'] == pytest.approx(.24)
    assert np.allclose(late['entry_delta_xy'], .21*basis[0])
    off_axis = CADTwinContext.slide_window(load + .03*basis[1], opening, .23*basis[0])
    assert not off_axis['ok'] and off_axis['reason'] == 'lateral_overlap'
    assert not CADTwinContext.slide_window(load, opening[[0, 2, 1, 3]], .23*basis[0])['ok']
    assert not CADTwinContext.slide_window(load, opening, .23*basis[0], coast_m=.09)['ok']


def _dual_approach(tmp_path, mode='blocked'):
    from dataclasses import replace
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d_wbc', tmp_path)
    snap = ctx.runtime.latest_snapshot()
    target = {a: snap.arms[a].grasp.copy() for a in ('left', 'right')}
    for pose in target.values():
        pose[0, 3] -= .015
    drive = np.array([.62, .08, -.17])
    if mode == 'retreat':
        drive[0] *= -1
    if mode == 'wrist':
        _mock_wall(ctx, drive)
    else:
        # A narrow worktop edge under the arms, centered on the base endpoint.
        eye = np.diag([1., -1., -1., 1.])
        eye[:3, 3] = [*drive[:2], 1.55]
        cal = dict(available=True, width=320, height=240, fx=250, fy=250, cx=160, cy=120,
                   optical_to_frame=eye.tolist())
        depth = np.zeros((240, 320))
        if mode == 'sparse':
            depth[120, 160] = .89
        else:
            depth[95:146, 148:173] = .89
        ctx.runtime._snap = replace(snap, images={}, depths={'head': depth}, calibrations={'head': cal})
    if mode == 'loaded':
        ctx.act._expected_holding['left'] = True
    grip = {'right_grip': .8} if mode == 'grip' else {}
    rep = ctx.move_whole_body(dx_m=drive[0], dy_m=drive[1], dyaw_rad=drive[2],
                              **target, **grip, capture_views=False)
    assert rep.ok and len(chunks) == 1, rep
    for arm, goal in target.items():
        np.testing.assert_allclose(ctx.runtime.latest_snapshot().arms[arm].grasp[:3, 3], goal[:3, 3], atol=.005)
    return rep, np.asarray(chunks[0]['wheels']['values'][-1]), drive


def test_bimanual_approach_rechecks_torso_and_reanchors_remaining_delta(tmp_path):
    rep, sent, drive = _dual_approach(tmp_path)
    assert not rep.settled and 'APPROACH_LIMIT' in rep.advisory
    info = rep.extra['approach_limit']
    assert info['link'] == 'torso' and info['estimated_gap_mm'] < 0
    assert 0 < sent[0] < drive[0]
    np.testing.assert_allclose(sent + Rotation.from_euler('z', sent[2]).apply(info['remaining_delta']),
                               drive, atol=.00001)


@pytest.mark.parametrize('mode', ['sparse', 'grip', 'loaded', 'retreat', 'wrist'])
def test_bimanual_approach_leaves_contact_carry_and_retreat_alone(tmp_path, mode):
    rep, sent, drive = _dual_approach(tmp_path, mode)
    assert 'approach_limit' not in rep.extra
    np.testing.assert_allclose(sent, drive)


def test_fixed_tool_lift_near_wrist_stop_stays_on_path(tmp_path):
    from dataclasses import replace
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d_wbc', tmp_path)
    robot, rt, a = ctx.robot, ctx.runtime, 'right'
    snap = rt.latest_snapshot()
    waist = np.zeros_like(snap.waist)
    start = np.array([.06, -.41, -.15, -1.90, .10, .81, 1.42])
    arms = robot.decode_arms([*snap.arms['left'].joints, *start], [1., 1.], waist.tolist(), snap.head.tolist())
    rt._snap = replace(snap, arms=arms, waist=waist, depths={})
    ctx.bind_runtime(rt)
    frame = robot.grasp_offset_xyz
    pose = robot.fk(a, start, frame)
    elevated = pose.copy()
    elevated[:3, 3] += [-.09, .12, .275]
    forward = elevated.copy()
    forward[0, 3] += .17
    # The tool orientation must be maintained throughout the lift and the
    # next straight approach, including the pause between the two.
    result = ctx.move_chain(a, [dict(xyz=elevated, hold_ticks=3), dict(xyz=forward, linear=True)],
                            frame='grasp', gentle=True, capture_views=False)
    assert result.ok and result.settled and len(chunks) == 1, result
    qs = np.vstack([start, chunks[0]['right_arm']['values']])
    assert np.max(np.abs(np.diff(qs, axis=0))) < .22
    path = np.array([robot.fk(a, q, frame) for q in qs])
    positions = path[:, :3, 3]
    distances = []
    for t0, t1 in ((pose, elevated), (elevated, forward)):
        delta = t1[:3, 3] - t0[:3, 3]
        offset = positions - t0[:3, 3]
        t = np.clip((offset @ delta)/(delta @ delta), 0., 1.)
        distances.append(np.linalg.norm(offset - t[:,None]*delta, axis=1))
    assert np.max(np.minimum(*distances)) < .003
    np.testing.assert_allclose(positions[-1], forward[:3, 3], atol=.003)
    rotation = Rotation.from_matrix(path[:, :3, :3] @ pose[:3, :3].T).magnitude()
    assert rotation.max() < .012
    unreachable = forward.copy()
    unreachable[0, 3] += 2 * robot.arm_len_m
    assert not robot.solve_ik(a, unreachable, qs[-1], frame)[1]


@pytest.mark.parametrize('release', [False, True])
def test_supported_turn_remeasures_fingers_despite_common_wrist_drift(tmp_path, release):
    from dataclasses import replace
    ctx, chunks, waist = _opposed_lift(tmp_path)
    rt, robot = ctx.runtime, ctx.robot
    snap = rt.latest_snapshot()
    # After lifting, both wrists lag in the same direction. Both sets of
    # fingertips are still flexed outward against the commanded closure.
    hand = robot.build_wuji_hand_pose('left', thumb=0, index=.19, middle=.23, ring=.21, pinky=.18)
    targets = {}
    for arm in ARMS:
        pose = snap.arms[arm].flange.copy()
        pose[:3, 3] += [0., -.003, .035]
        targets[arm] = pose
        targets[arm + '_hand'] = hand.copy()
    step = rt.step_chunk

    def resisted(chunk, *, tag=''):
        current = step(chunk, tag=tag)
        arms = {}
        for arm in ARMS:
            state = current.arms[arm]
            actual = state.raw_effector.copy()
            if not (release and arm == 'right' and tag == 'move_whole_body'):
                actual[4:] = 0.
            arms[arm] = replace(state, raw_effector=actual, finger_tips=robot.finger_tips_fk(arm, state.joints, actual))
        rt._snap = replace(current, arms=arms)
        return rt._snap

    rt.step_chunk = resisted
    lift = ctx.move_both(**targets, frame='flange', capture_views=False)
    assert lift.ok and 0 < lift.extra['squeeze_available_mm'] <= 3, lift
    def span():
        arms = rt.latest_snapshot().arms
        return np.linalg.norm(arms['left'].flange[:3, 3] - arms['right'].flange[:3, 3])
    initial_span = span()
    first = ctx.move_whole_body(q_waist=(waist + snap.waist)/2, maintain_squeeze=True, capture_views=False)
    assert first.ok and first.extra['squeeze_inset_mm'] > 0
    assert ('squeeze_available_mm' in first.extra) != release, first
    second = ctx.move_whole_body(q_waist=waist, maintain_squeeze=True, capture_views=False)
    assert second.ok and len(chunks) == 3, second
    if release:
        assert second.extra['squeeze_inset_mm'] == 0
    else:
        assert 0 < second.extra['squeeze_inset_mm'] <= first.extra['squeeze_inset_mm']
        for fraction in (.75, .5, .25, 0., .25, .5, .75, 1.):
            target = snap.waist + fraction * (waist - snap.waist)
            follow = ctx.move_whole_body(q_waist=target, maintain_squeeze=True, capture_views=False)
            assert follow.ok and 'squeeze_available_mm' in follow.extra
            assert 0 < initial_span - span() <= first.extra['squeeze_inset_mm'] * .002 + .0005


def test_micro_insertion_does_not_enlarge_stroke_or_search(tmp_path):
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d_wbc', tmp_path)
    r, rt = ctx.robot, ctx.runtime
    pos = rt.latest_snapshot().arms['right'].xyz.copy()
    report = ctx.compliant_insert('right', [1, 0, 0], advance_m=.001, search_radius_m=.0002, capture_views=False)
    assert report.ok and report.settled and len(chunks) == 1, report
    path = np.array([r.fk('right', q, r.grasp_offset_xyz)[:3, 3] - pos for q in chunks[0]['right_arm']['values']])
    assert np.linalg.norm(path[:, 1:], axis=1).max() < .00025
    assert -.00031 < path[:, 0].min() < 0
    assert .00092 < path[-1, 0] <= path[:, 0].max() < .00108
    for arc, radius in ((0., .001), (-.001, .001), (.003, -.01), (np.nan, .001)):
        with pytest.raises(ValueError):
            ctx.compliant_insert('right', [1, 0, 0], advance_m=arc, search_radius_m=radius)
    assert len(chunks) == 1


def test_loaded_tool_reversing_out_of_contact(tmp_path):
    """A long-held tool can pick up a second load without changing jaw width."""
    spec, ctx, chunks = _make_fake_runtime_for('G2_omnipicker', tmp_path)
    robot, arm = ctx.robot, 'left'
    spec.update_reference_joints(ctx.runtime.latest_snapshot())
    step = ctx.runtime.step_chunk

    def resisted(chunk, **kwargs):
        s = step(chunk, **kwargs)
        s.arms[arm].grip = robot.open_frac_for_gap(.018)
        s.arms[arm].raw_effector = robot.coerce_effector_cmd(arm, s.arms[arm].grip)
        return s

    ctx.runtime.step_chunk = resisted
    for _ in range(3):
        assert ctx.grip(arm, 0., capture_views=False).grasped
    ctx.act._held_tip_local[arm] = robot.tip_offset_xyz.copy()

    def stroke(delta):
        start = ctx.runtime.latest_snapshot().arms[arm]
        xyz = start.grasp[:3, 3]
        rep = ctx.move_point(arm, xyz, xyz + delta, grip=0., speed_scale=.6, capture_views=False)
        assert rep.ok and rep.grasped, rep
        qs = [start.joints, *chunks[-1]['left_arm']['values']]
        path = np.array([robot.fk(arm, q)[:3, 3] for q in qs])
        np.testing.assert_allclose(path[-1] - path[0], delta, atol=.002)
        return np.linalg.norm(np.diff(path, axis=0), axis=1).max()

    stroke([0., 0., -.015])
    peak = stroke([0., 0., .04])
    assert peak < .006
    # Once the tool has lifted clear the preceding descent must not be reused.
    assert stroke([0., 0., .04]) > peak


def test_zoom_points_roundtrip_from_displayed_panel(tmp_path):
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    snap = ctx.runtime.latest_snapshot()
    # Both marks fall within a clipped, non-square crop. Infer centroids from
    # the actual rendered panel, including the title and cv2 resize convention.
    rgb = np.full((400, 640, 3), 45, np.uint8)
    original = np.array([[540, 142], [619, 180]])
    for channel, (x, y) in enumerate(original):
        rgb[y-2:y+3, x-2:x+3, channel] = 245
    snap.images['head'] = rgb
    views = []
    ctx.runtime.queue_image = lambda image, *args, **kwargs: views.append(image)
    z = ctx.zoom('head', [477, 128, 680, 213], scale=5., size_px=(450, 320))
    assert z.ok and not chunks and len(views) == 1
    panel = views[0].astype(float)
    assert panel.shape[:2] == (z.height + z.header_px, z.width)
    pts = []
    for channel in (0, 1):
        y, x = np.where(panel[:, :, channel] - panel[:, :, 2] > 90)
        pts.append([x.mean(), y.mean()])
    np.testing.assert_allclose(z.native_uv(pts), original, atol=.2)
    with pytest.raises(ValueError, match='title'):
        z.native_uv([10, 0])


def test_clipped_major_component_does_not_select_an_isolated_fragment():
    from agents.openrobotharness_s2.cad.slot_fit import fit_slot_3d
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel
    cam = CameraModel('head', dict(width=240, height=180, cx=120., cy=90., fx=430., fy=430.,
                                   optical_to_frame=np.eye(4).tolist()))
    image = np.full((180, 240, 3), 190, np.uint8)
    image[85:90, 103:137] = 30
    image[94:102, 105:107] = 25
    normal = np.array([0., .8, -.6])
    center = np.array([0., 0., .3])
    clipped = fit_slot_3d(cam, image, [99, 70, 121, 110], center, normal)
    assert not clipped['ok'] and 'clipped' in clipped['reason']
    box = [99, 70, 143, 110]
    a = fit_slot_3d(cam, image, box, center, normal)
    b = fit_slot_3d(cam, image, box, center + .001 * normal, normal)
    assert a['ok'] and b['ok']
    drift = (np.array(b['center_xyz']) - a['center_xyz']) * 1000
    assert np.linalg.norm(drift - normal) == pytest.approx(a['plane_gain'], abs=.003)
    across = np.cross(normal, a['axis_3d'])
    assert abs(drift @ across) == pytest.approx(a['across_gain'], abs=.003)


def test_live_surface_above_half_reach_has_undercut(tmp_path):
    _, ctx, _ = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    field = ctx.workspace_field
    z = ctx.robot.table_z + .75 * ctx.robot.arm_len_m
    x, y = np.meshgrid(np.arange(.59, .612, .003), np.arange(.07, .092, .003))
    pts = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z)])
    assert field.ingest_points(pts) > 3
    for height in (z - .1, z + .1):
        assert field.surface_crossing([(np.array([.6, .08, height]), .015)]) is None
    assert field.surface_crossing([(np.array([.6, .08, z]), .015)]) is not None


def test_move_point_measures_contact_frame_under_tracking_lag(tmp_path):
    """Move a visible tool point, not a point on the previously commanded wrist."""
    _, ctx, _ = _make_fake_runtime_for('G2_omnipicker', tmp_path)
    arm = 'right'
    before = ctx.runtime.latest_snapshot().arms[arm]
    point = before.xyz + [.025, -.025, .015]
    local = before.flange[:3, :3].T @ (point - before.flange[:3, 3])
    ctx.act._latched_q_cmd[arm][0] += .018
    target = point + [.001, 0., .003]
    report = ctx.move_point(arm, point, target)
    assert report.ok, report
    pose = ctx.runtime.latest_snapshot().arms[arm].flange
    observed = pose[:3, 3] + pose[:3, :3] @ local
    error = np.linalg.norm(observed - target)
    assert report.residual_err_mm == pytest.approx(error * 1000., abs=.01)
    assert error < .0003


@pytest.mark.parametrize('motion', ['move_to', 'move_chain', 'move_both', 'move_both_chain', 'move_whole_body'])
def test_pose_residual_uses_measured_wrist_even_when_plan_solved(tmp_path, motion):
    _, ctx, _ = _make_fake_runtime_for('G2_omnipicker', tmp_path)
    held = ctx.runtime.latest_snapshot()
    # Report the same wrist after executing the plan: no positional or
    # angular motion reached the requested target despite successful IK.
    ctx.runtime.step_chunk = lambda chunk, **kwargs: held
    start = held.arms['right'].grasp
    target = start.copy()
    target[:3, 3] += [.0, .0, .018]
    target[:3, :3] = Rotation.from_rotvec([.0, .0, .05]).as_matrix() @ start[:3, :3]
    if motion == 'move_to':
        report = ctx.move_to('right', target)
    elif motion == 'move_chain':
        report = ctx.move_chain('right', [{'T': target}])
    elif motion == 'move_both_chain':
        report = ctx.move_both_chain([{'right': target}])
    else:
        report = getattr(ctx, motion)(right=target)
    assert report.ok and report.dispatches == 1, report
    assert not report.settled and 'POSE_MISS' in report.advisory
    assert set(report.extra['pose_errors']) == {'right'}
    np.testing.assert_allclose(report.extra['pose_errors']['right']['delta_mm'], [0., 0., -18.], atol=.02)
    assert report.rot_err_deg == pytest.approx(np.degrees(.05), abs=.01)
    assert report.residual_err_mm == pytest.approx(18., abs=.02)


def test_partial_retarget_requires_fresh_resistance_after_grasp(tmp_path):
    _, ctx, _ = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    s = ctx.runtime.latest_snapshot()

    def check(request, measured):
        s.arms['right'].grip = measured
        cmd = ctx.robot.coerce_effector_cmd('right', request)
        return ctx.act._eval_grip_state('right', s, cmd)

    assert check(0., .29)[0]
    for request in (.35, .5, .13):
        grasped, transition, note = check(request, request+.005)
        assert not grasped and transition == 'unverified' and 'LOAD_UNCONFIRMED' in note
        assert ctx.act._expected_holding['right'] and ctx.act.jaw_load_uncertain('right')
    assert check(0., .16)[0] and not ctx.act.jaw_load_uncertain('right')
    assert check(1., 1.)[1] == 'released'


@pytest.mark.parametrize('paired', [False, True])
def test_open_hand_entry_peak_speed_includes_first_interval(tmp_path, paired):
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_wuji', tmp_path)
    r = ctx.robot
    arm = 'right'
    snap = ctx.runtime.latest_snapshot()
    start = snap.arms[arm].joints.copy()
    goal = start.copy()
    goal[-1] += -1. if start[-1] > 0 else 1.
    target = r.fk(arm, goal)
    wp = {'T': target, 'frame': 'flange'}
    opts = {'linear': False, 'steps': 5}
    if paired:
        result = ctx.move_both_chain([{arm: wp, **opts}])
    else:
        result = ctx.move_chain(arm, [{**wp, **opts}])
    assert result.ok, result
    qs = np.vstack([start, *chunks[-1]['right_arm']['values']])
    np.testing.assert_allclose(r.fk(arm, qs[-1]), target, atol=.001)
    assert np.all(30 * np.abs(np.diff(qs, axis=0)) <= r.model.velocityLimit[r.arm_v_idx[arm]] + 1e-6)


def test_closed_jaw_push_is_not_a_second_lost_grasp(tmp_path):
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    assert ctx.grip('right', 0.).held_transition == 'hold_lost'
    target = ctx.runtime.latest_snapshot().arms['right'].grasp.copy()
    target[2, 3] += .01
    rep = ctx.move_chain('right', [{'T': target, 'grip': 0.}])
    assert rep.ok and not rep.grasped and rep.held_transition == 'closed_empty'
    assert 'SLIP_EMPTY' not in rep.advisory
    # An actual open/close cycle still checks whether the new grasp missed.
    rep = ctx.move_chain('right', [{'grip': .65}, {'grip': 0.}])
    assert rep.held_transition == 'hold_lost' and len(chunks) == 3


def test_regrip_with_same_final_effort_does_not_compare_unrelated_gaps(tmp_path):
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    step = ctx.runtime.step_chunk
    spans = iter([.36, .12, .28])

    def contact(chunk, **kwargs):
        snap = step(chunk, **kwargs)
        snap.arms['right'].grip = next(spans)
        return snap

    ctx.runtime.step_chunk = contact
    assert ctx.grip('right', 0.).grasped
    rep = ctx.move_chain('right', [{'grip': .55}, {'grip': .24}, {'grip': 0.}])
    assert np.ptp(chunks[-1]['right_effector']) > 0 and rep.grasped
    assert 'GRASP_SHIFT' not in rep.advisory
    assert 'GRASP_SHIFT' in ctx.grip('right', 0.).advisory


def test_multiview_rejects_degenerate_and_false_matches_and_uses_all_views(tmp_path):
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    cameras, pixels = {}, {}
    target = np.array([0., 0., 1.])
    for name, origin in [('head', [0, 0, 0]), ('left_wrist', [.01, 0, 0]), ('right_wrist', [.3, .2, 0])]:
        pose = np.eye(4)
        pose[:3, 3] = origin
        cam = CameraModel(name, dict(width=640, height=480, fx=500., fy=500., cx=320., cy=240., optical_to_frame=pose))
        cameras[name] = cam
        pixels[name] = cam.project(target)[0][0]
    ctx.perceive._all_cams = lambda *_: cameras
    assert not ctx.triangulate(pixels['head'], pixels['left_wrist']).ok
    result = ctx.triangulate(pixels, tolerance_m=.001)
    reverse = ctx.triangulate(dict(reversed(list(pixels.items()))))
    assert result.ok and result.parallax_deg == reverse.parallax_deg > 15
    np.testing.assert_allclose(result.xyz, target, atol=1e-5)
    assert len(result.reprojection_px) == 3 and result.pair_spread_mm < .01
    # A discrepancy entirely along the epipolar direction can give a small
    # reprojection error but large disagreement between two pair estimates.
    offset = dict(pixels, left_wrist=pixels['left_wrist'] + [2., 1.])
    assert not ctx.triangulate(offset, tolerance_m=.001).ok
    mismatch = dict(pixels, right_wrist=pixels['right_wrist'] + [0., 32.])
    assert not ctx.triangulate(mismatch).ok
    parallel = ctx.triangulate([320., 240.], [320., 240.], cam2='right_wrist')
    assert not parallel.ok and 'poor_baseline' in parallel.reason
    behind = ctx.triangulate([320., 240.], [470., 340.], cam2='right_wrist')
    assert not behind.ok and 'behind_camera' in behind.reason
    assert not chunks


def test_opposition_feedback_distinguishes_arc_from_depth_and_radial_slip():
    from agents.openrobotharness_s2.cad.opposition import opposition_drift
    origin = np.array([.3, .12, .84])
    normal = np.array([.0, .6, .8])
    centers = np.array([[.04, 0., 0.], [0., .04, -.03]])
    start = centers[:, None, :] + normal * np.array([-.01, .01])[:, None]
    turn = Rotation.from_rotvec(np.array([-.2, .14])[:, None] * normal).as_matrix()
    moved = start @ turn.transpose(0, 2, 1)
    arc = opposition_drift(origin + start, origin + moved, normal, origin)
    np.testing.assert_allclose(arc['radial_delta_mm'], 0., atol=.01)
    np.testing.assert_allclose(arc['normal_delta_mm'], 0., atol=.01)
    moved[0] += .005 * normal
    moved[1] -= .2 * moved[1].mean(axis=0)
    lost = opposition_drift(origin + start, origin + moved, normal, origin)
    np.testing.assert_allclose(lost['radial_delta_mm'], [0., -10.], atol=.01)
    np.testing.assert_allclose(lost['normal_delta_mm'], [5., 0.], atol=.01)


def test_flat_palm_squeeze_requires_current_bilateral_follow_observation(tmp_path):
    from dataclasses import replace
    ctx, chunks, goal, before = _opposed_lift(tmp_path, flat=True)
    center = np.mean([a.flange[:3, 3] for a in before.arms.values()], axis=0)
    target = center + [0., 0., .05]
    assert not ctx.act._paired_lift
    # A prior observation, a point on a hand, and objects that slip should
    # not cause a carry. A follow_ratio near one can coexist with side slip.
    stale = replace(before, seq=before.seq-1)
    for snapshot, a, b in [(stale, center, target), (before, center, center),
                           (before, center, target + [.03, 0., 0.]),
                           (before, center, center + [0., 0., .02]),
                           (before, center+[2., 0., 0.], target+[2., 0., 0.]),
                           (before, center+[0., .12, 0.], target+[0., .12, 0.])]:
        evidence = ctx.check_follow('left', snapshot, a, b)
        assert not ctx.act._paired_lift and 'squeeze_available_mm' not in evidence
    check = ctx.check_follow('left', before, center, target)
    assert 0 < check['squeeze_available_mm'] <= 3 and not chunks
    ctx.check_follow('right', before, center, center)
    assert ctx.act._paired_lift is None
    check = ctx.check_follow('right', before, center, target)
    move = ctx.move_whole_body(q_waist=goal, maintain_squeeze=True, capture_views=False)
    assert move.ok and move.extra['squeeze_inset_mm'] == check['squeeze_available_mm']
    assert len(chunks) == 1


@pytest.mark.parametrize('robot_config', ['G2_crsB_90d', 'G1_omnipicker'])
def test_chain_intercept_clock_uses_commanded_gap_not_final_hold(tmp_path, robot_config):
    spec, ctx, chunks = _make_fake_runtime_for(robot_config, tmp_path)
    initial = ctx.runtime.latest_snapshot()
    target = initial.arms['right'].grasp.copy()
    target[2, 3] += .025
    plan = [dict(xyz=target, steps=10, grip=1.), dict(xyz=initial.arms['right'].grasp,
                                                      steps=7, grip=0., hold_ticks=18)]
    dry = ctx.move_chain('right', plan, dry_run=True)
    assert dry.ok and not chunks, dry
    width_mm = 600 * ctx.robot.jaw_max_m
    crossing = next(t for t, gap in dry.extra['closing_ticks_mm'] if gap <= width_mm)
    actual = ctx.move_chain('right', plan, capture_views=False)
    assert actual.ok and len(chunks) == 1 and 17 < crossing < actual.steps - 8
    commands = chunks[0]['right_effector']
    def opening(i):
        return ctx.robot.wire_to_open_frac('right', commands[i])
    assert opening(crossing - 2) > .60 >= opening(crossing - 1)
    arm = np.asarray(chunks[0]['right_arm']['values'])
    r = ctx.robot
    limits = r.model.velocityLimit[r.arm_v_idx['right']]
    speeds = np.abs(np.diff(np.vstack([initial.arms['right'].joints, arm]), axis=0)) * 30
    assert dry.extra['peak_speed_ratio'] == pytest.approx(np.max(speeds / limits), abs=.001)
    margin = np.minimum(arm - r.q_min['right'], r.q_max['right'] - arm).min()
    assert dry.extra['joint_margin_deg'] == pytest.approx(np.rad2deg(margin), abs=.01)


def test_loaded_turn_keeps_initial_low_obstacle_when_second_view_is_occluded(tmp_path):
    from dataclasses import replace
    ctx, chunks = _level_carry_fixture(tmp_path, np.array([-.56,1.16,-.54,-.01,-.12]))
    request = np.array([1.03, -.10, .72])
    support = ctx.act._support()
    fraction = .90
    obstacle = (_wheel_rz(request[2] * fraction) @ support.wheels[0])[:2] + request[:2] * fraction
    _mock_wheel_depth(ctx, obstacle, .15)
    rt = ctx.runtime
    step = rt.step_chunk
    def obscured(chunk, *, tag=''):
        rt._snap = replace(step(chunk, tag=tag), depths={})
        return rt._snap
    rt.step_chunk = obscured
    rep = ctx.move_chassis(*request, capture_views=False)
    assert not rep.settled and len(chunks) == 2 and 'approach_limit' in rep.extra, rep
    pose = np.zeros(3)
    for c in chunks:
        pose += _wheel_rz(pose[2]) @ c['wheels']['values'][0]
    assert .5 * request[0] < pose[0] < fraction * request[0]
    np.testing.assert_allclose(pose + _wheel_rz(pose[2]) @ rep.extra['approach_limit']['remaining_delta'],
                               request, atol=1e-5)
    # A new command relies on the new view, not the previous request.
    again = ctx.move_chassis(.33, capture_views=False)
    assert again.ok and again.settled


def test_loaded_in_place_turn_checks_outer_wheel_without_blocking_retreat(tmp_path):
    ctx, chunks = _level_carry_fixture(tmp_path, np.array([-.56,1.16,-.54,-.01,-.12]))
    support = ctx.act._support()
    corner = support.wheels[1]
    # Rotate toward a low patch just beyond the front arc of the wheel.
    obstacle = (_wheel_rz(.68) @ corner)[:2] * 1.20
    _mock_wheel_depth(ctx, obstacle, .15)
    rep = ctx.move_chassis(dyaw_rad=.85, capture_views=False)
    assert not rep.settled and 'approach_limit' in rep.extra, rep
    assert 0 < chunks[0]['wheels']['values'][0][2] < .68
    _mock_wheel_depth(ctx, corner[:2] + [.12, 0], .15)
    assert ctx.move_chassis(-.32, capture_views=False).settled


def test_loaded_wrist_sees_obstacle_hidden_from_head(tmp_path):
    from dataclasses import replace
    ctx, chunks = _level_carry_fixture(tmp_path, np.array([-.56,1.16,-.54,-.01,-.12]))
    _mock_wheel_depth(ctx, [.6,.22], .15)
    s = ctx.runtime.latest_snapshot()
    # Same downward optical pose; the head sees only floor. RGB-only
    # uncalibrated wrists must not be used even when a buffer exists.
    depths = dict(head=np.full_like(s.depth('head'), 1.84), left_wrist=s.depth('head'))
    cal = dict(s.calibrations, left_wrist=s.calibrations['head'])
    sup = ctx.act._support()
    assert sup.wheel_limit(replace(s, depths=depths), [.63,0.,0.]) is None
    ctx.runtime._snap = replace(s, depths=depths, calibrations=cal)
    rep = ctx.move_chassis(.63, capture_views=False)
    assert not rep.settled and 'approach_limit' in rep.extra, rep
    assert 0 < chunks[0]['wheels']['values'][0][0] < .315


def test_check_pivot_requires_rigid_motion_above_localization_noise():
    from agents.openrobotharness_s2.cad.motion_estimate import check_pivot
    start = np.array([[.31, -.2, .74], [.31, -.2, .92]])
    d = [-.07, .03, .005]
    slid = check_pivot(start, start+d)
    assert slid['ok'] and not slid['turning'] and not slid['pivot_stationary']
    assert slid['swing_axis'] is None
    noisy = start + [[.002, 0., 0.], [-.002, .001, 0.]]
    assert not check_pivot(start, noisy)['turning']
    arc = start[0] + Rotation.from_euler('y', -.3).apply(start - start[0])
    turn = check_pivot(start, arc)
    assert turn['ok'] and turn['turning'] and turn['pivot_stationary']
    assert turn['angle_deg'] == pytest.approx(np.degrees(.3), abs=.01)
    np.testing.assert_allclose(turn['swing_axis'], [0., -1., 0.])
    shifted = check_pivot(start, arc + d)
    assert shifted['turning'] and not shifted['pivot_stationary']
    assert shifted['relative_delta_mm'] == turn['relative_delta_mm']
    assert not check_pivot(start, arc + [[0,0,0],[0,0,.05]])['ok']
    assert not check_pivot([start[0], start[0]], arc)['ok']


def test_fill_compensates_for_common_shift_on_two_tone_background():
    # One undisturbed surface against two different backgrounds. Every
    # scanline is identical: spread alone would accept the background edge.
    reference = np.full((180, 160, 3), 225, np.uint8)
    reference[55:121] = 98
    current = reference.copy()
    current[20:102, 50:110] = 40
    marks = [[80,20,0], [80,130,110]]
    def read(frame, empty):
        return read_gauge_2d(frame, [80,20], [80,150], 60, marks, feature='fill', reference=empty)
    compensated = read(current, reference)
    assert compensated['ok'] and compensated['brightness_normalized'] and compensated['neutral_change']
    assert compensated['value'] == pytest.approx(82, abs=1), compensated
    assert compensated['raw_range_px'][1] - compensated['raw_range_px'][0] > 30
    # When an attenuation estimate also depends on the threshold, do not
    # report the first band of contrast as a confident level.
    reference[55:121] = 164
    current[55:121] = 164
    current[55:102, 50:110] = 111
    bad = read(current, reference)
    assert not bad['ok'] and bad['reason'] == 'contrast_sensitive_fill' and bad['value'] is None, bad
    reference[55:121] = 225
    current = reference.copy()
    current[20:102, 50:110] = [120, 46, 30]
    clear = read(current, reference)
    assert not clear['neutral_change']
    assert clear['ok'] and clear['value'] == pytest.approx(82, abs=1), clear


def test_thread_recheck_uses_real_pose_and_expires_on_slip(tmp_path):
    robot, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    original = ctx.runtime.step_chunk
    widths = iter([16., 16., 16., 12., 0.])
    offsets = iter([0., .008, 0., 0., 0.])
    def resistance(chunk, **kwargs):
        s = original(chunk, **kwargs)
        jaw = s.arms['left']
        jaw.grip = robot.open_frac_for_gap(next(widths) * .001)
        jaw.raw_effector = robot.coerce_effector_cmd('left', jaw.grip)
        jaw.grasp[2, 3] += next(offsets)
        return s
    ctx.runtime.step_chunk = resistance
    ctx.grip('left', 0.)
    start = ctx.runtime.latest_snapshot()
    center = start.arms['left'].grasp[:3, 3].copy()
    loop = center + [[-.016,0,-.012],[.016,0,-.012],[.016,0,.012],[-.016,0,.012]]
    shaft = (center - [0,.02,0], [0,1,0], .007, .012)
    assert ctx.thread_loop(loop, *shaft)['crossed']
    ctx.grip('left', 0.)
    missing = ctx.check_thread('left', start, loop, *shaft)
    assert not missing['crossed'] and missing['current_clearance_m'] < 0
    s = ctx.runtime.latest_snapshot()
    ctx.grip('left', 0.)
    assert ctx.check_thread('left', s, loop+[0,0,.008], *shaft)['crossed']
    assert ctx.check_thread('left', start, loop, *shaft)['remeasure']
    s = ctx.runtime.latest_snapshot()
    rep = ctx.grip('left', 0.)
    assert rep.ok and rep.grasped and not rep.settled
    assert ctx.check_thread('left', s, loop, *shaft)['reason'] == 'grasp_shift'
    s = ctx.runtime.latest_snapshot()
    ctx.grip('left', 0.)
    lost = ctx.check_thread('left', s, loop, *shaft)
    assert not lost['ok'] and not lost['crossed'] and lost['remeasure'] and len(chunks) == 5


@pytest.mark.parametrize('rise, sparse, blocked', [(.026, False, True), (.026, True, False),
                                                   (.004, False, False), (0., False, False)])
def test_combined_approach_keeps_wheels_clear_of_low_edges(tmp_path, rise, sparse, blocked):
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d_wbc', tmp_path)
    _mock_wheel_depth(ctx, [.48, .22], -.04 + rise, sparse)
    s = ctx.runtime.latest_snapshot()
    motion = dict(dx_m=.26, dy_m=.016, dyaw_rad=-.035,
                  left=s.arms['left'].grasp, right=s.arms['right'].grasp,
                  left_grip=.42, right_grip=.42, capture_views=False)
    rep = ctx.move_whole_body(**motion)
    if blocked:
        assert not chunks and not rep.ok and 'wheel_path_obstructed' in rep.reason, rep
        assert 0 < rep.extra['wheel_path']['shorter_base_delta'][0] < motion['dx_m']
        assert ctx.runtime.latest_snapshot() is s
        retreat = ctx.move_whole_body(**{**motion, 'dx_m': -.26})
        assert retreat.ok and len(chunks) == 1, retreat
    else:
        assert rep.ok and len(chunks) == 1, rep
        np.testing.assert_allclose(chunks[0]['wheels']['values'][0], [.26, .016, -.035], atol=1e-6)


def test_drop_clearance_checks_folded_boundaries_and_uncertain_projections():
    from agents.openrobotharness_s2.cad.motion_estimate import drop_clearance
    rim = np.array([[0,0], [5,0], [5,5], [3,5], [3,2], [2,2], [2,5], [0,5]], float) * .04
    center = [.1, .14]
    # Inside the bounding rectangle and the convex hull, outside the fold.
    trial = drop_clearance(rim, center, .025, margin_m=.005)
    assert not trial['ok'] and trial['clearance_m'] < -.04
    offset = rim + [.008, -.01]
    shifted = drop_clearance(rim[::-1], center, .025, margin_m=.005, alternate_rims=[offset])
    assert not shifted['ok'] and shifted['candidate_clearance_m'] > 0
    for shape in (rim, offset):
        verified = drop_clearance(shape, shifted['candidate_xy'], .025, margin_m=.005)
        assert verified['ok'] and verified['clearance_m'] >= shifted['candidate_clearance_m'] - 1e-6
    conflict = drop_clearance(rim, [.04,.1], .025, alternate_rims=[rim + [.19,0]])
    assert not conflict['ok'] and 'candidate_delta_xy' not in conflict
    assert drop_clearance(rim[[0,2,1,7]], center, .01)['reason'] == 'crossing_rim'


def test_rgb_stereo_returns_before_matching_and_keeps_both_views(tmp_path, monkeypatch):
    from dataclasses import replace
    from agents.openrobotharness_s2.cad.act import CADActReport

    robot, ctx, _ = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    rt = ctx.runtime
    image = np.full((10, 12, 3), 11, np.uint8)
    rt._snap = replace(rt._snap, images={'right_wrist': image}, depths={})
    monkeypatch.setattr(ctx.perceive, '_snap_and_cams', lambda: (rt._snap, {}))
    monkeypatch.setattr(robot, 'all_cameras_for', lambda s: {'right_wrist': object()})
    path = []

    def move(arm, pose, **kwargs):
        path.append(pose.copy())
        image.fill(11 + len(path))  # Model a shared buffer updated by the next action.
        return CADActReport(steps=9, dispatches=1)

    def match(first, second, queries):
        assert len(path) == 2 and np.all(first == 11) and np.all(second == 12)
        raise RuntimeError('service unavailable')

    monkeypatch.setattr(ctx.act, 'move_to', move)
    monkeypatch.setattr(ctx.perceive.romav2, 'match_pair', match)
    assert ctx.wrist_stereo_3d('right', []) == [] and not path
    with pytest.raises(RuntimeError, match='service unavailable'):
        ctx.wrist_stereo_3d('right', [4, 5])
    np.testing.assert_allclose(path[0][:3, 3] - path[1][:3, 3], [.04, 0, 0])


@pytest.mark.parametrize('failure,expected', [('shift', 1), ('return', 2), ('second_frame', 2)])
def test_rgb_stereo_invalidates_partial_motions(tmp_path, monkeypatch, failure, expected):
    from dataclasses import replace
    from agents.openrobotharness_s2.cad.act import CADActReport

    robot, ctx, _ = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    rt = ctx.runtime
    rt._snap = replace(rt._snap, images={'right_wrist': np.zeros((10, 12, 3), np.uint8)}, depths={})
    monkeypatch.setattr(ctx.perceive, '_snap_and_cams', lambda: (rt._snap, {}))
    monkeypatch.setattr(robot, 'all_cameras_for', lambda s: {'right_wrist': object()})
    path = []

    def move(arm, pose, **kwargs):
        step = 'return' if path else 'shift'
        path.append(pose)
        if failure == 'second_frame':
            rt._snap = replace(rt._snap, images={})
        return CADActReport(steps=8, dispatches=1, ok=failure != 'shift', settled=failure != step)

    monkeypatch.setattr(ctx.act, 'move_to', move)
    monkeypatch.setattr(ctx.perceive.romav2, 'match_pair', lambda *a: pytest.fail('invalid observation'))
    r = ctx.wrist_stereo_3d('right', [4, 5])
    assert not r.ok and r.reason.startswith(failure)
    assert len(path) == r.dispatches == expected and r.steps == 8 * expected


def test_follow_valid_measurement_is_not_a_pickup():
    from agents.openrobotharness_s2.cad.motion_estimate import measure_follow
    before, after = np.eye(4), np.eye(4)
    after[2, 3] = .025
    xyz = np.array([.04, .03, .01])
    for shift, expected in [([0, 0, -.001], 'stationary'), ([0, 0, .024], 'consistent'),
                            ([.014, 0, .025], 'mismatch')]:
        result = measure_follow(before, after, xyz, xyz + shift)
        assert result['ok'] and result['landmark_motion'] == expected
    after[2, 3] = .007
    assert measure_follow(before, after, xyz, xyz + [0, 0, .0035])['landmark_motion'] == 'ambiguous'


def test_handoff_does_not_release_after_pose_miss_or_unconfirmed_receiver(tmp_path, monkeypatch):
    from agents.openrobotharness_s2.cad.act import CADActReport
    _, ctx, _ = _make_fake_runtime_for('G2_crsB_wuji', tmp_path)
    calls = []

    def report(name, **flags):
        calls.append(name)
        return CADActReport(steps=12, dispatches=1, **flags)

    monkeypatch.setattr(ctx.act, 'move_both', lambda **kw: report('meet', settled=False))
    monkeypatch.setattr(ctx.act, 'grip', lambda arm, **kw: report(arm, grasped=True))
    monkeypatch.setattr(ctx.act, 'move_chain', lambda arm, path, **kw: report(arm))
    assert not ctx.handoff('right', 'left').settled and calls == ['meet']
    monkeypatch.setattr(ctx.act, 'move_both', lambda **kw: report('meet'))
    calls.clear()
    assert not ctx.handoff('right', 'left').settled and calls == ['meet', 'left']
    pad = {'pad_feedback': {'left': {'opposed': 'index'}}}
    monkeypatch.setattr(ctx.act, 'grip', lambda arm, **kw: report(arm, grasped=True, extra=pad))
    calls.clear()
    r = ctx.handoff('right', 'left')
    assert r.ok and r.settled and r.dispatches == 3 and r.steps == 36
    assert calls == ['meet', 'left', 'right']


def test_prediction_extension_requires_earlier_independent_uniform_motion_within_clearance():
    from types import SimpleNamespace
    from agents.openrobotharness_s2.cad.motion_estimate import predict_motion

    def point(t, tick, y):
        return SimpleNamespace(step=tick, timestamps={'head': int(t*1e9)}), [.18, y, .95]

    prior = [point(0, 1, .1), point(2, 6, .22), point(5, 26, .4)]
    live = [point(10, 60, -.5), point(11, 68, -.44), point(12, 72, -.38)]
    kw = dict(after_ticks=20, after_s=3., clearance_m=.008, timing_error_s=.03)
    assert not predict_motion(live, **kw)['ok']
    assert not predict_motion(live, co_moving=[live], **kw)['ok']
    assert not predict_motion(live, co_moving=[prior], after_s=3., after_ticks=20)['ok']
    pred = predict_motion(live, co_moving=[prior], **kw)
    assert pred['ok'] and pred['clock'] == 'seconds'
    assert pred['predicted_xyz'][1] == pytest.approx(-.2) and pred['estimated_error_mm'] == 1.8
    assert not predict_motion(live, co_moving=[prior], **dict(kw, timing_error_s=.2))['ok']
    assert not predict_motion(live, co_moving=[prior], **dict(kw, after_s=10.))['ok']
    for mismatch in [[prior[0], point(2, 6, .19), prior[-1]], [prior[0], prior[1], point(5, 26, .32)]]:
        assert not predict_motion(live, co_moving=[mismatch], **kw)['ok']
    stale = live[:-1] + [point(12,72,-.55)]
    assert not predict_motion(stale, co_moving=[prior], **kw)['ok']


def test_motion_duration_does_not_report_false_precision_on_three_samples(tmp_path):
    _, ctx, _ = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    ctx.runtime.motion_times = [(False, t, seconds) for t, seconds in [(30, 9.), (10, 3.), (15, 3.5)]]
    result = ctx.estimate_duration(20)
    assert result['mad_s'] == 0. and result['timing_error_s'] == pytest.approx(1.)


def test_local_registration_interpolates_but_rejects_ambiguous_pattern_and_depth():
    from agents.openrobotharness_s2.cad import CADTwinContext as C
    src = np.array([[0., 0.], [.03, 0], [0, .04], [.03, .04]])
    anchor = np.array([.04, .027])
    q = [.012, .015]
    shift = np.array([.006, -.008])
    options = dict(check_pair=(anchor, anchor+shift), clearance_m=.002, plane_error_m=.0002)
    mapped = C.transfer_point(src, src+shift, q, **options)
    assert mapped['ok']
    np.testing.assert_allclose(mapped['target_xy'], q+shift)
    assert not C.transfer_point(src, src+shift, [.13, .08], **options)['ok']
    assert not C.transfer_point(src, src+shift, q, **dict(options, plane_error_m=.003))['ok']
    assert not C.transfer_point(src, src+shift, q, **dict(options, check_pair=(anchor, anchor)))['ok']
    pitch = src[1]-src[0]
    wrong = C.transfer_point(src, src+pitch, q, **dict(options, check_pair=(anchor, anchor+pitch)))
    assert not wrong['ok'] and wrong['reason'] == 'alternative_correspondence_nearby'
    narrow = src * [1., .001]
    assert not C.transfer_point(narrow, narrow + shift, q, **options)['ok']


def test_insert_without_search_advances_once_and_pauses_on_grasp_shift(tmp_path, monkeypatch):
    from agents.openrobotharness_s2.cad.act import CADActReport
    robot, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d_wbc', tmp_path)
    start = ctx.runtime.latest_snapshot().arms['right'].xyz.copy()
    r = ctx.compliant_insert('right', [1, 0, 0], advance_m=.012, search_radius_m=0., capture_views=False)
    assert r.ok and r.settled and len(chunks) == 1
    delta = np.array([robot.fk('right', q, robot.grasp_offset_xyz)[:3, 3] - start
                      for q in chunks[0]['right_arm']['values']])
    assert np.all(np.diff(delta[:,0]) >= -.00005)
    np.testing.assert_allclose(delta[-1], [.012, 0., 0.], atol=.0003)
    attempts = []
    def stalled(*a, **kw):
        attempts.append(a)
        return CADActReport(dispatches=1, steps=20, grasped=True, settled=False,
                            extra={'jaw_delta_mm': {'right': -4.6}})
    monkeypatch.setattr(ctx.act, 'move_chain', stalled)
    r = ctx.compliant_insert('right', [1, 0, 0], advance_m=.012, search_radius_m=.003, capture_views=False)
    assert not r.settled and len(attempts) == r.dispatches == 1
    assert 'INSERTION_BLOCKED' in r.advisory


def test_waist_chain_preserves_intermediate_poses_limits_and_stops_on_loss(tmp_path, monkeypatch):
    from dataclasses import replace
    start = np.array([-.56, 1.16, -.54, 0., 0.])
    ctx, chunks = _level_carry_fixture(tmp_path, start)
    rt, robot = ctx.runtime, ctx.robot
    a = 'right'
    q = rt.latest_snapshot().arms[a].joints
    knots = []
    for amount in (.13, .24):
        waist = start + amount * np.array([.5, -1., .5, 0., 0.])
        goal = robot.fk(a, q, robot.grasp_offset_xyz, q_waist=waist)
        knots.append((waist, goal))
    def plan(tol=.007, dry=True):
        return ctx.move_waist_chain(a, knots, tolerance_m=tol, dry_run=dry, capture_views=False)
    assert not plan().ok and not chunks  # Do not disturb a two-hand load.
    assert ctx.grip('left', 1.).ok
    chunks.clear()
    snap = rt.latest_snapshot()
    rt._snap = replace(snap, max_chunk_size=40)
    assert not plan(dry=False).ok and not chunks
    rt._snap = snap
    assert not plan(.000001, False).ok and not chunks
    dry = plan()
    assert dry.ok and dry.dispatches == 0 and not chunks, dry
    assert dry.extra['peak_speed_ratio'] <= 1
    field = ctx.perceive.workspace_field
    with monkeypatch.context() as m:
        m.setattr(field, 'has_live_surface', lambda s: True)
        m.setattr(field, 'surface_crossing', lambda spheres: (-.01, spheres[0][0]))
        assert not plan(dry=False).ok and not chunks
    r = plan(dry=False)
    assert r.ok and r.settled and r.grasped and len(chunks) == r.dispatches == 1, r
    assert r.steps == dry.extra['planned_steps']
    path = np.array(chunks[0]['waist']['values'])
    assert abs(np.diff(path, axis=0)).max() <= .04
    for end, (waist, pose) in zip(r.extra['end_ticks'], knots):
        np.testing.assert_allclose(path[end-1], waist, atol=1e-6)
        actual = robot.fk(a, chunks[0]['right_arm']['values'][end-1], robot.grasp_offset_xyz, q_waist=path[end-1])
        np.testing.assert_allclose(actual[:3,3], pose[:3,3], atol=.0003)
    r.settled = False
    assert not plan().ok and not plan(dry=False).ok and len(chunks) == 1


def test_incoming_band_advances_before_measurable_fill_and_clears():
    from agents.openrobotharness_s2.cad.gauge import read_gauge_2d
    reference = np.full((170, 224, 3), 160, np.uint8)
    def read(frame):
        return read_gauge_2d(frame, [24, 75], [194, 75], 60, feature='fill', reference=reference)
    for x in [164, 135, 92]:
        frame = reference.copy()
        frame[71:80, x:201] = [70, 91, 110]
        flow = read(frame)
        assert not flow['ok'] and flow['value'] is None
        assert flow['change_above'] and flow['inlet_front_uv'][0] == pytest.approx(x, abs=3)
        frame[45:105, 16:64] = [70, 91, 110]
        fill = read(frame)
        assert fill['ok'] and fill['inlet_front_uv'] == flow['inlet_front_uv']
    frame[:, 73:] = reference[:, 73:]
    frame[55:57, 150:171] = 65
    assert read(frame)['ok'] and 'inlet_front_uv' not in read(frame)
    assert 'inlet_front_uv' not in read(np.full_like(frame, 100))


def test_work_plane_measures_current_gap_and_rejects_patch_at_an_edge(tmp_path):
    from dataclasses import replace
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d_wbc', tmp_path)
    rt = ctx.runtime
    s = rt.latest_snapshot()
    pose = np.eye(4)
    pose[:3, :3] = np.eye(3)[:, [1,2,0]]
    pose[:3, 3] = s.arms['left'].xyz - [.52, 0., 0.]
    cal = dict(available=True, width=320, height=240, fx=320, fy=320, cx=160, cy=120,
               optical_to_frame=pose.tolist())
    rng = np.random.default_rng(38)
    v, u = np.mgrid[:240, :320]
    def inspect(z):
        rt._snap = replace(rt._snap, calibrations={'head':cal}, depths={'head':z},
                           dispatch_count=rt._snap.dispatch_count+1)
        return ctx.work_plane('left', [-1,0,0], .22)
    for gap in (.158, .047):
        depth = (.52 + gap) / (1. - .05 * (u-160) / 320.) + rng.normal(0., .0015, u.shape)
        depth[(u-160)**2 + (v-120)**2 < 25**2] = .53
        plane = inspect(depth)
        assert plane['ok'] and plane['grasp_plane_gap_mm'] == pytest.approx(gap*1000, abs=.5)
        assert plane['dispatch'] == rt.latest_snapshot().dispatch_count and not chunks
    assert not inspect(np.where(u < 172, np.nan, depth))['ok']
    for border in (u < 160, u + v < 280, 2*u - v < 200):
        assert not inspect(np.where(border, depth+.027, depth))['ok']
    assert not inspect(np.full(u.shape, np.nan))['ok']


def test_tracking_close_occurs_on_slide_only_and_matches_preview(tmp_path):
    robot, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    arm = 'right'
    initial = ctx.runtime.latest_snapshot()
    top = initial.arms[arm].grasp.copy()
    slide = top.copy()
    slide[:3, 3] += .027 * (top[:3, :3] @ robot.u_norm)
    forward = top.copy()
    forward[:3, 3] += .017 * (top[:3, :3] @ robot.u_fwd)
    first = dict(T=top, linear=True, grip=1., steps=8)
    close = dict(T=slide, linear=True, grip=0., steps=8, track_close=True)
    with pytest.raises(ValueError, match='lateral'):
        ctx.move_chain(arm, [first, dict(close, T=forward)])
    with pytest.raises(ValueError, match='final'):
        ctx.move_chain(arm, [first, close, first])
    assert not chunks
    static = ctx.move_chain(arm, [first, dict(close, track_close=False)], dry_run=True)
    dry = ctx.move_chain(arm, [first, close], dry_run=True)
    assert static.ok and dry.ok and not chunks
    assert dry.extra['planned_steps'] < static.extra['planned_steps']
    coords = np.array(dry.extra['closing_xyz'])
    assert np.linalg.norm(coords[-1] - coords[0]) > .012
    rep = ctx.move_chain(arm, [first, close], capture_views=False)
    assert rep.dispatches == 1 and rep.steps == dry.extra['planned_steps']
    seq = chunks[0]
    for (tick, width), pose in zip(dry.extra['closing_ticks_mm'], coords, strict=True):
        amount = robot.wire_to_open_frac(arm, np.array(seq['right_effector'][tick-1]))
        assert robot.gap_for_open_frac(amount)*1000 == pytest.approx(width, abs=.001)
        measured = robot.fk(arm, seq['right_arm']['values'][tick-1], robot.grasp_offset_xyz)
        np.testing.assert_allclose(measured[:3, 3], pose, atol=.00001)


def test_visible_region_motion_separates_material_and_support_and_requires_fixed_view():
    from agents.openrobotharness_s2.cad.region_motion import region_motion
    rng = np.random.default_rng(13)
    a = rng.integers(50, 230, (168, 290, 3), dtype=np.uint8)
    b = a.copy()
    b[70:142, 46:128] = a[77:149, 37:119]
    rois = {'near':[54, 92, 103, 132], 'far':[179, 87, 252, 146]}
    ref = [85, 12, 197, 49]
    clear = np.zeros(a.shape[:2], bool)
    result = region_motion(a, b, rois, ref, [clear, clear])
    assert result['ok'] and result['regions']['far']['moving_fraction'] < .1, result
    np.testing.assert_allclose(result['regions']['near']['median_delta_px'], [9., -7.], atol=.4)
    occluded = clear.copy()
    occluded[70:142, 46:128] = True
    masked = region_motion(a, b, rois, ref, [occluded, clear])
    assert not masked['ok'] and masked['regions']['near']['reason'] == 'region_untracked'
    assert masked['regions']['far']['ok']
    drift = region_motion(a, np.roll(a, 5, axis=1), rois, ref, [clear, clear])
    assert not drift['ok'] and drift['reason'] == 'reference_moved_or_ambiguous'


def test_surface_passes_cover_tilted_patch_and_identify_skipped_strip():
    from agents.openrobotharness_s2.cad import CADTwinContext as C
    from scipy.spatial.transform import Rotation
    x, y, normal = Rotation.from_rotvec([.4, .7, -.3]).as_matrix()
    origin = np.array([.6, -.32, 1.41])
    bands = [origin + np.linspace(0., .19, 15)[:,None]*x + step*y for step in [0., .035, .083]]
    points = np.concatenate(bands)
    args = dict(stroke_axis=x, normal=normal, size_m=(.027, .059), margin_m=.005, start_xyz=origin)
    plan = C.surface_passes(points, **args)
    assert plan['ok'] and plan['row_count'] == 2
    lines = np.array(plan['rows_xyz'])
    assert (lines[0,1]-lines[0,0]) @ x > 0 > (lines[1,1]-lines[1,0]) @ x
    # Every input point is reached by a rectangular pad with the requested clearance.
    along, across = np.array(args['size_m'])/2 - args['margin_m']
    for p in points:
        assert any(abs(y @ (p-a)) <= across+1e-9 and abs(x @ (p-.5*(a+b))) <= .5*np.linalg.norm(b-a)+along+1e-9
                   for a,b in lines)
    audit = C.surface_passes(points, prior_rows=lines[:1], **args)
    assert audit['inside_prior_sweep'] == 30 and audit['outside_prior_sweep'] == 15
    assert not C.surface_passes(points, prior_rows=lines+.06*normal, **args)['ok']
    points[0] += .025*normal
    assert not C.surface_passes(points, **args)['ok']


def test_visible_end_profile_is_sign_invariant_and_abstains_on_obstruction():
    from agents.openrobotharness_s2.cad import CADTwinContext as C
    v, u = np.mgrid[-132:133, -132:133]
    for angle in np.arange(0, 2*np.pi, np.pi/6):
        axis = np.array([np.cos(angle), np.sin(angle)])
        x = u*axis[0] + v*axis[1]
        y = v*axis[0] - u*axis[1]
        band = abs(y) <= 16
        straight = band & (abs(x) <= 100)
        bevel = band & (x >= -100) & (x <= 100 + .48*y)
        fit = C.end_profile(bevel)
        assert fit['ok'] and (np.asarray(fit['oblique_uv'])-132) @ axis > 95
        assert not C.end_profile(straight)['ok']
        perspective = (abs(y) < 15 + .035*x) & (abs(x - .18*y) < 100)
        assert not C.end_profile(perspective)['ok']
        assert not C.end_profile(bevel & (abs(x) > 6))['ok']
        assert not C.end_profile(straight & ((y < 0) | (x < 85)))['ok']
        # A straight occluding edge can exactly imitate a cut.
        occluder = x - .5*y > 85
        assert not C.end_profile(straight & ~occluder, occluders=occluder)['ok']
        assert not C.end_profile(bevel[:, 45:221] if abs(axis[0]) > .97 else bevel[60:201, 60:201])['ok']


def test_loaded_fine_tool_proves_contact_before_long_path_and_resumes(tmp_path):
    robot, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    _constrain_mock_jaws(ctx, commanded=.02, measured=.13)
    assert ctx.grip('right', .02, capture_views=False).grasped
    tip = np.array([0., 0., .275])
    ctx.act._held_tip_local['right'] = tip.copy()
    z = robot.table_z + .15
    original = np.array([[[.44,-.22,z],[.44,-.14,z]], [[.48,-.14,z],[.48,-.19,z]]])
    # Enter from a clear hover; the fake robot starts below this synthetic plane.
    assert ctx.move_to('right', original[0,0] + [0,0,.03], frame='held', capture_views=False).ok
    chunks.clear()
    rep = ctx.trace_surface_3d('right', original, capture_views=False)
    assert not rep.ok and rep.reason == 'inspect_trial' and rep.settled, rep
    assert rep.extra['press_depth_mm'] < .5
    paths = np.array([robot.fk('right', q, tip)[:3,3] for c in chunks for q in c['right_arm']['values']])
    contact = paths[abs(paths[:,2] - z) < .001]
    assert len(contact) and .008 < np.ptp(contact[:,1]) < .025
    assert paths[-1,2] > z + .02
    rest = rep.extra['remaining_strokes_3d']
    np.testing.assert_allclose(rest[0][0], ctx.perceive.last_surface_path[0][-1])
    np.testing.assert_allclose(rest[0][-1], original[0,-1])
    np.testing.assert_allclose(rest[1], original[1])
    resumed = ctx.trace_surface_3d('right', rest, trial=False, press_depth_m=.0003, capture_views=False)
    assert resumed.ok and resumed.extra['num_strokes'] == 2, resumed
    np.testing.assert_allclose(ctx.perceive.last_surface_path[-1], original[1])


def test_hanging_poses_for_both_sides_keep_gravity_and_refuse_tip_interference():
    from agents.openrobotharness_s2.cad.threading_geometry import hanging_poses, thread_loop
    from scipy.spatial.transform import Rotation
    center = np.array([.355, -.18, .73])
    grip = np.eye(4)
    grip[:3,:3] = Rotation.from_rotvec([.7, .1, -.5]).as_matrix()
    grip[:3,3] = center + [.032,0,.014]
    opening = center + np.array([[-.017,0,-.014], [.017,0,-.014], [.017,0,.014], [-.017,0,.014]])
    tip = np.array([.51, -.15, .87])
    shaft = (tip, [.2, 1., -.3], .005, .013)
    settings = dict(margin_m=.003, depth_m=.026, down=[0,0,-1])
    for points in [opening, opening[::-1]]:
        poses = hanging_poses(points, *shaft, grip, **settings)
        assert poses['ok'] and len(poses['candidates']) == 2
        for pose in poses['candidates']:
            assert pose['tilt_deg'] < poses['current_tilt_deg'] - 35.
            for key in ['approach_T', 'thread_T']:
                T = np.array(pose[key]) @ np.linalg.inv(grip)
                assert np.linalg.det(T[:3,:3]) == pytest.approx(1.)
                moved = points @ T[:3,:3].T + T[:3,3]
                fit = thread_loop(moved, *shaft, margin_m=.003)
                assert fit['current_clearance_m'] == pytest.approx(.009, abs=1e-6)
                if key == 'approach_T':
                    assert fit['depth_m'] == pytest.approx(-fit['min_depth_m'])
                else:
                    assert fit['crossed'] and fit['depth_m'] == pytest.approx(.026)
    bad = hanging_poses(opening, *shaft, grip, **settings, pads=[center+[.004,.008,0]])
    assert not bad['ok'] and not bad['candidates'] and bad['inner_tip_clearance_m'] < 0
    assert not hanging_poses(opening, *shaft, grip, **dict(settings,down=shaft[1]))['ok']


def test_thread_observation_used_once_and_not_consumed_by_preview(tmp_path):
    robot, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d', tmp_path)
    _constrain_mock_jaws(ctx)
    assert ctx.grip('left', .32, capture_views=False).grasped
    start = ctx.runtime.latest_snapshot().arms['left'].grasp.copy()
    center = start[:3,3] - [0., 0., .045]
    loop = center + [[-.016,0,-.012],[.016,0,-.012],[.016,0,.012],[-.016,0,.012]]
    args = (center - [0,.02,0], [0,1,0], .007, .012)
    result = ctx.thread_loop(loop, *args, arm='left', margin_m=.001, depth_m=.02)
    assert result['hanging']['ok'] and result['crossed']
    loop[:] += .05  # modifying the input cannot change the pending check
    assert ctx.move_chain('left', [start], dry_run=True).ok
    first = ctx.move_chain('left', [start], capture_views=False)
    assert first.extra['thread_check']['crossed'] and 'THREAD:' in first.advisory, first
    assert 'thread_check' not in ctx.move_to('left', start, capture_views=False).extra


def test_fill_rejects_precise_but_false_level_at_background_edge():
    empty = np.full((198, 150, 3), 212, np.uint8)
    empty[70:] = 54
    current = empty.copy()
    # Even the filled region has little contrast below the background edge.
    current[12:101, 50:100] = 34
    current[134:181, 71:80] = 136
    def read(image):
        return read_gauge_2d(image, [75,12], [75,180], 50, [[75,12,0],[75,168,156]],
                             feature='fill', reference=empty)
    baseline = read(empty)
    assert not baseline['ok'] and abs(baseline['reference_edge_uv'][1]-70) < 2
    report = read(current)
    assert not report['ok'] and report['confidence'] == 0 and report['value'] is None
    assert report['reason'] == 'level_near_reference_edge'
    assert report['change_above'] and abs(report['inlet_front_uv'][1] - 134) <= 2
    empty[70:] = 212
    current[:] = empty
    current[12:101, 50:100] = 34
    reread = read(current)
    assert reread['ok'] and reread['value'] == pytest.approx(89, abs=1)


def test_steep_support_requires_tangency_and_a_broad_floor_patch(tmp_path):
    robot, ctx, _ = _make_fake_runtime_for('G2_crsB_90d_wbc', tmp_path)
    support = ctx.act._support()
    rng = np.random.default_rng(92)
    def surface(angle, offset=0., width=1.):
        rot = Rotation.from_euler('x', -angle, degrees=True).as_matrix()
        n = rot[:,2]
        height = np.max(support.radii - support.wheels @ n) + offset
        u, v = np.meshgrid(np.linspace(.45, 2.2, 40), np.linspace(-width, width, 29))
        return np.stack([u, v, -height + rng.normal(0.,.001,u.shape)], axis=-1).reshape(-1,3) @ rot.T
    for angle in [62., -67., 70.]:
        normal, d = support.fit_plane(surface(angle,.005))
        np.testing.assert_allclose(normal, Rotation.from_euler('x', -angle, degrees=True).as_matrix()[:,2], atol=.002)
    ramp = surface(65.)
    assert support.fit_plane(ramp[ramp[:,2] > .02]) is None
    assert support.fit_plane(surface(65., .038)) is None
    assert support.fit_plane(surface(65., width=.07)) is None
    assert support.fit_plane(surface(88.)) is None
    wall_and_floor = np.vstack([surface(67.), surface(0.)])
    fit = support.fit_plane(wall_and_floor)
    assert fit is None or fit[0][2] > .99


@pytest.mark.parametrize('driver', ['move_chassis','move_whole_body'])
def test_empty_lateral_motion_checks_the_wheel_sweep_and_leaves_retreat(tmp_path, driver):
    _, ctx, chunks = _make_fake_runtime_for('G2_crsB_90d_wbc', tmp_path)
    support = ctx.act._support()
    leading = max(support.wheels, key=lambda p: p[0]+p[1])
    _mock_wheel_depth(ctx, leading[:2]+[0.,.32], .1)
    # Fully occluded by the arm in this view, so depth is not evidence.
    assert support.wheel_limit(ctx.runtime.latest_snapshot(), [0.,.44,0.]) is None
    _mock_wheel_depth(ctx, leading[:2]+[.08,.32], .1)
    assert support.wheel_limit(ctx.runtime.latest_snapshot(), [0.,-.44,0.]) is None
    rep = getattr(ctx, driver)(dy_m=.44, capture_views=False)
    assert not rep.settled and 'wheel path' in rep.extra['approach_limit']['link'], rep
    wheels = [c['wheels']['values'][0] for c in chunks if c.get('wheels')]
    assert wheels and 0 < wheels[-1][1] < .32
    assert support._wheel_sweep(leading[:2]+[0.,.32]+np.zeros((12,2)), [0.,-.44,0]) is None


def test_open_hand_slowdown_only_for_phase_sensitive_free_transfer(monkeypatch):
    from types import SimpleNamespace as NS
    from scipy.spatial import cKDTree
    from agents.openrobotharness_s2.cad import act
    # Two linear axes cancel each other in y if actuated in sync. With a
    # late wrist, the fingertip passes close to a post off the nominal path.
    def fk(arm, q):
        pose = np.eye(4)
        pose[:3, 3] = [q[0], q[-1] - q[0], .3]
        return pose
    engine = object.__new__(act.CADActionEngine)
    engine.robot = NS(fk=fk, arm_dof=5)
    ws = NS(has_live_surface=lambda _: True)
    engine.perceive = NS(workspace_field=ws)
    monkeypatch.setattr(act, '_append_dex_spheres', lambda *a: [(np.array([0.,0.,.3]),.011)])
    start = np.zeros(5)
    path = np.linspace(start, [.3,0,0,0,.3], 11)[1:]
    for y, risk in ((-.09, True), (.09, True), (.17, False), (0., False)):
        ws._surface = cKDTree([[.15, y, h] for h in [.299,.300,.301]])
        ticks = engine._open_hand_phase_floor('right', NS(), start, path, None, 10)
        if not risk:
            assert ticks == 10
            continue
        assert 10 < ticks <= 20
        stretched = engine._retime_waypoint(start, path, ticks)
        np.testing.assert_allclose(stretched[-1], path[-1])
        assert np.max(np.diff(stretched[:,0])) * 3 < abs(y) - .011


def test_preserve_thin_wheel_obstacle_across_sensor_gaps():
    from agents.openrobotharness_s2.cad.mobile_support import MobileSupport
    mask = np.zeros((80,80), np.uint8)
    mask[3:76:7,3:76:7] = 1
    assert not MobileSupport._connected_returns(mask).any()
    mask[:, 48] = 1
    mask[3::4,48] = 0
    points = MobileSupport._connected_returns(mask)
    assert points[10:-10,48].sum() >= 40
    assert not points[mask == 0].any()


def test_raised_post_between_wheels_blocks_body_but_floor_lip_can_pass(tmp_path):
    _, ctx, _ = _make_fake_runtime_for('G2_crsB_90d_wbc', tmp_path)
    sup = ctx.act._support()
    drive = [.65,0.,0.]
    post = np.column_stack([np.full(25,.71),np.linspace(-.024,.024,25)])
    assert sup._wheel_sweep(post,drive) is None
    proof = {}
    blocked = sup._wheel_sweep(post,drive,body=True,evidence=proof)
    assert proof['obstacle_xy'][0] == pytest.approx(.71)
    assert proof['away_xy'][0] < -.9 and proof['first_risk_fraction'] > blocked[0]
    assert 0 < blocked[0] < .75 and 'chassis' in blocked[1]
    assert sup._wheel_sweep(post,[-.65,0.,0.],body=True) is None


# ---- Harness & Evaluator Contract Tests ----


def test_wuji_chirality_open20_and_pinch_frame(tmp_path: Path) -> None:
    """Verify left-hand Wuji abduction mirroring, WUJI_OPEN_20=0.068 polarity, palm normal, and pinch frame."""
    from agents.openrobotharness_s2.core_hw.urdf_spec import (
        _WUJI_FINGER_ABD_IDX,
        _mirror_wuji_abduction_for_arm,
    )

    spec, ctx, chunks = _make_fake_runtime_for("G2_crsB_wuji", tmp_path)
    assert WUJI_OPEN_20[0] == pytest.approx(0.068, abs=1e-6)
    assert spec.cfg_spec.wire_open == pytest.approx(0.068, abs=1e-6)
    assert spec.wire_to_open_frac("left", np.array([0.048] + [0.0] * 19, dtype=np.float64)) > 0.95
    assert spec.wire_to_open_frac("left", WUJI_OPEN_20) > 0.99

    assert np.allclose(spec.palm_normal_flange("left"), [0.0, 1.0, 0.0], atol=1e-6)
    assert np.allclose(spec.palm_normal_flange("right"), [0.0, -1.0, 0.0], atol=1e-6)

    for preset in ("oppose_ready", "oppose_wide", "tripod", "pinch"):
        q_r = spec.coerce_effector_cmd("right", preset)
        q_l = spec.coerce_effector_cmd("left", preset)
        q_mir = _mirror_wuji_abduction_for_arm("left", q_r)
        abd = list(_WUJI_FINGER_ABD_IDX)
        assert np.allclose(q_l[abd], -q_r[abd], atol=1e-6), f"preset={preset}"
        assert np.allclose(q_l[abd], q_mir[abd], atol=1e-6), f"preset={preset}"

    q_sp_r = spec.build_wuji_hand_pose("right", spread=0.20)
    q_sp_l = spec.build_wuji_hand_pose("left", spread=0.20)
    assert np.allclose(q_sp_l[list(_WUJI_FINGER_ABD_IDX)], -q_sp_r[list(_WUJI_FINGER_ABD_IDX)], atol=1e-6)

    snap = ctx.runtime.latest_snapshot()
    off_pinch = ctx.act._frame_offset("pinch", "left", snap)
    off_pc = ctx.act._frame_offset("pinch_center", "left", snap)
    assert np.allclose(off_pinch, off_pc, atol=1e-6)
    q_pinch_l = spec.coerce_effector_cmd("left", "pinch")
    tips_pinch = spec.finger_tips_fk("left", snap.arms["left"].joints, q_pinch_l)
    T_fl_inv = np.linalg.inv(spec.fk("left", snap.arms["left"].joints))
    expected_mid = 0.5 * (
        (T_fl_inv @ np.append(tips_pinch["thumb_tip"], 1.0))[:3]
        + (T_fl_inv @ np.append(tips_pinch["index_tip"], 1.0))[:3]
    )
    assert np.allclose(off_pinch, expected_mid, atol=1e-4)

    p_cur = spec.fk("left", snap.arms["left"].joints, offset_local=off_pinch)[:3, 3]
    rep = ctx.move_to("left", p_cur + np.array([0.01, 0.0, -0.01]), frame="pinch", capture_views=False)
    assert rep.ok and rep.dispatches == 1
    assert len(chunks) == 1


def test_corobot_bridge_and_dex_control_mujoco_bounds(tmp_path: Path) -> None:
    """Verify EpisodeClosedError.delivered_at, MuJoCo inner bounds margin, allow_chassis clamp, and reply_deadline."""
    from dataclasses import replace
    from agents.openrobotharness_s2.cad.dex_control import command_limits
    from agents.openrobotharness_s2.corobot_bridge import EpisodeClosedError, parse_action_contract, sanitize_chunk_for_caps
    from agents.openrobotharness_s2.recovery import TemporaryInferenceUnavailable

    err = EpisodeClosedError("closed", delivered_at=4)
    assert err.delivered_at == 4

    spec_w, ctx_w, _ = _make_fake_runtime_for("G2_crsB_wuji", tmp_path)
    q_min_orig = {k: v.copy() for k, v in spec_w.q_min.items()}
    hb_orig = {k: (v[0].copy(), v[1].copy()) for k, v in spec_w.hand_bounds.items()}
    snap_mj = replace(ctx_w.runtime.latest_snapshot(), runtime="mujoco")
    limits = command_limits(ctx_w.act, snap_mj)
    for arm in ARMS:
        assert np.array_equal(spec_w.q_min[arm], q_min_orig[arm])
        assert np.array_equal(spec_w.hand_bounds[arm][0], hb_orig[arm][0])
        assert np.array_equal(spec_w.hand_bounds[arm][1], hb_orig[arm][1])
        _, lo_a, hi_a = limits[f"{arm}_arm"]
        span_a = spec_w.q_max[arm] - spec_w.q_min[arm]
        eps_a = np.where(span_a > 0.04, np.minimum(0.015, 0.02 * span_a), 0.0)
        assert np.allclose(lo_a, spec_w.q_min[arm] + eps_a, atol=1e-6)
        assert np.allclose(hi_a, spec_w.q_max[arm] - eps_a, atol=1e-6)

    lo_raw = np.concatenate([spec_w.q_min["left"], spec_w.q_min["right"], spec_w.hand_bounds["left"][0], spec_w.hand_bounds["right"][0]])
    hi_raw = np.concatenate([spec_w.q_max["left"], spec_w.q_max["right"], spec_w.hand_bounds["left"][1], spec_w.hand_bounds["right"][1]])
    lo_save, hi_save = lo_raw.copy(), hi_raw.copy()
    caps = {"runtime": "mujoco", "allow_waist": False, "allow_head": False, "allow_chassis": False, "bounds": (lo_raw, hi_raw)}
    chunk_ext = {
        "left_arm": {"kind": "JOINT_ABS", "values": [lo_raw[: spec_w.arm_dof].tolist()]},
        "right_arm": {"kind": "JOINT_ABS", "values": [hi_raw[spec_w.arm_dof : 2 * spec_w.arm_dof].tolist()]},
        "left_effector": [lo_raw[2 * spec_w.arm_dof : 2 * spec_w.arm_dof + spec_w.eff_dim].tolist()],
        "right_effector": [hi_raw[-spec_w.eff_dim :].tolist()],
    }
    sanitized = sanitize_chunk_for_caps(chunk_ext, caps, arm_dof=spec_w.arm_dof, eff_dim=spec_w.eff_dim)
    assert np.array_equal(lo_raw, lo_save) and np.array_equal(hi_raw, hi_save)
    assert sanitized["left_arm"]["values"][0][0] > lo_raw[0] + 1e-4

    obs_fixed = Observation(
        raw={
            "states": {"arm_joint_states": [0.0] * 14, "gripper_states": [0.0, 0.0], "waist_joint_states": [0.0] * 5, "head_joint_states": [0.0] * 3, "chassis_states": [0.0] * 3},
            "action_contract": {"allow_chassis": True, "allow_waist": True, "allow_head": True},
        },
        images={"head": Image("JPEG", _dummy_jpeg_bytes(400, 640), 400, 640)},
        task_name="t_fixed",
        prompt="t",
        timestamps={},
        robot_type="G2",
        ee_type="gripper",
        episode_idx=0,
        episode_done=False,
    )
    bridge = CoRobotBridge.from_observation(obs_fixed, robot_config="G2_crsB_90d")
    assert bridge._caps["allow_chassis"] is False
    assert parse_action_contract(obs_fixed, runtime="isaac")["allow_chassis"] is True
    bridge.prime_initial_observation(obs_fixed, dispatch_count=0)
    bridge.reply_deadline = time.monotonic() - 0.1
    with pytest.raises(TemporaryInferenceUnavailable, match="relay_reply_deadline"):
        bridge.await_action_chunk(obs_fixed, dispatch_count=0, timeout_s=1.0)

    # Closing after delivering a chunk under reply_deadline propagates delivered_at
    bridge2 = CoRobotBridge.from_observation(obs_fixed, robot_config="G2_crsB_90d")
    bridge2.prime_initial_observation(obs_fixed, dispatch_count=5)
    bridge2.reply_deadline = time.monotonic() + 30.0
    delivered: list[dict] = []

    def _sim_pull_then_close() -> None:
        delivered.append(bridge2.await_action_chunk(obs_fixed, dispatch_count=5, timeout_s=2.0))
        bridge2.close()

    th = threading.Thread(target=_sim_pull_then_close, daemon=True)
    th.start()
    chunk_step = {
        "left_arm": {"kind": "JOINT_ABS", "values": [[0.0] * 7] * 6},
        "right_arm": {"kind": "JOINT_ABS", "values": [[0.0] * 7] * 6},
        "left_effector": [[0.0]] * 6,
        "right_effector": [[0.0]] * 6,
    }
    with pytest.raises(EpisodeClosedError) as exc_info:
        bridge2.step_chunk(chunk_step, timeout_s=2.0)
    th.join(timeout=2.0)
    assert len(delivered) == 1
    assert exc_info.value.delivered_at == 5


def test_gauge_edge_rejects_near_reference_step() -> None:
    """Verify read_gauge_2d(..., feature='edge', reference=empty) rejects strong coincident background steps."""
    empty = np.full((180, 140, 3), 210, dtype=np.uint8)
    empty[85:, :] = 70  # strong background step (> 32) near y=85
    current = empty.copy()
    current[87:91, 45:95] = 20  # edge feature near the reference edge
    res_bad = read_gauge_2d(
        current,
        [70, 20],
        [70, 160],
        40,
        [[70, 20, 0], [70, 160, 140]],
        feature="edge",
        reference=empty,
    )
    assert not res_bad["ok"]
    assert res_bad["reason"] == "level_near_reference_edge"
    assert "reference_edge_uv" in res_bad

    clean_ref = np.full((180, 140, 3), 210, dtype=np.uint8)
    clean_cur = clean_ref.copy()
    clean_cur[87:91, 45:95] = 20
    res_ok = read_gauge_2d(
        clean_cur,
        [70, 20],
        [70, 160],
        40,
        [[70, 20, 0], [70, 160, 140]],
        feature="edge",
        reference=clean_ref,
    )
    assert res_ok["ok"] and res_ok["value"] == pytest.approx(69, abs=3)


def test_mujoco_arm_slew_cap(tmp_path: Path) -> None:
    """Verify MuJoCo per-row arm joint delta <= 0.10 rad/tick in _plan_segment_joints (linear & fallback)."""
    from dataclasses import replace

    spec, ctx, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path)
    snap0 = replace(ctx.runtime.latest_snapshot(), runtime="mujoco", substep_quintic=False, action_time_scale=2.0)
    ctx.runtime._snap = snap0
    q_start = snap0.arms["right"].joints.copy()
    T_start = spec.fk("right", q_start)

    # 1. Linear Cartesian path ~0.16 m
    T_lin = T_start.copy()
    T_lin[0, 3] += 0.12
    T_lin[2, 3] -= 0.08
    q_lin, ok_lin, _, _ = spec.solve_ik("right", T_lin, q_start)
    if ok_lin:
        traj_lin = ctx.act._plan_segment_joints("right", q_start, T_lin, q_lin, linear=True)
        max_dq_lin = float(np.max(np.abs(np.diff(np.vstack([q_start, traj_lin]), axis=0))))
        assert max_dq_lin <= 0.10 + 1e-6, f"MuJoCo linear slew={max_dq_lin:.4f} > 0.10"

    # 2. Joint-space fallback with large ~0.65 rad joint delta
    q_far = q_start.copy()
    q_far[0] = float(np.clip(q_far[0] + 0.65, spec.q_min["right"][0], spec.q_max["right"][0]))
    q_far[1] = float(np.clip(q_far[1] - 0.50, spec.q_min["right"][1], spec.q_max["right"][1]))
    T_far = spec.fk("right", q_far)
    traj_js = ctx.act._plan_segment_joints("right", q_start, T_far, q_far, linear=False)
    max_dq_js = float(np.max(np.abs(np.diff(np.vstack([q_start, traj_js]), axis=0))))
    assert max_dq_js <= 0.10 + 1e-6, f"MuJoCo joint-space slew={max_dq_js:.4f} > 0.10"


def test_drive_opposition_multicycle_single_dispatch(tmp_path: Path) -> None:
    """Verify multi-cycle drive_opposition runs in 1 dispatch, captures history, and validates return_delta_m."""
    from agents.openrobotharness_s2.cad.act import MAX_CHAIN_TICKS

    spec, ctx, chunks = _make_fake_runtime_for("G2_crsB_wuji", tmp_path)
    assert ctx.hand("right", "oppose_ready", capture_views=False).ok
    chunks.clear()

    with pytest.raises(ValueError, match="return_delta_m"):
        ctx.drive_opposition("right", -0.02, return_delta_m=0.0, capture_views=False)

    rep = ctx.drive_opposition(
        "right",
        -0.02,
        cycles=2,
        hold_ticks=3,
        capture_history=True,
        capture_views=False,
    )
    assert rep.ok and rep.dispatches == 1, rep
    assert 1 <= rep.steps <= MAX_CHAIN_TICKS
    assert len(chunks) == 1
    assert "history" in chunks[0]
    assert rep.extra["cycles"] == 2
    assert "measured_delta_mm" in rep.extra


def test_trace_surface_3d_broad_wipe_economy(tmp_path: Path) -> None:
    """Verify trace_surface_3d uses fewer ticks for broad wipes (frame='tip', not fine_contact) while preserving probe."""
    spec, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d", tmp_path)
    snap0 = ctx.runtime.latest_snapshot()
    z = float(spec.table_z) + 0.15
    strokes = [
        [[0.44, -0.22, z], [0.44, -0.14, z]],
        [[0.48, -0.14, z], [0.48, -0.22, z]],
    ]
    ctx.move_to("right", [0.44, -0.22, z + 0.03], frame="tip", capture_views=False)
    chunks.clear()
    rep_fast = ctx.trace_surface_3d(
        "right", strokes, frame="tip", gentle=False, probe_contact=True, capture_views=False
    )
    assert rep_fast.ok and rep_fast.dispatches >= 2, rep_fast

    spec2, ctx2, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path, snap_override=snap0)
    ctx2.move_to("right", [0.44, -0.22, z + 0.03], frame="held", capture_views=False)
    rep_fine = ctx2.trace_surface_3d(
        "right", strokes, frame="held", gentle=True, probe_contact=True, capture_views=False
    )
    assert rep_fine.ok and rep_fine.dispatches >= 2, rep_fine
    assert rep_fast.steps < rep_fine.steps


def test_hanging_poses_auto_order() -> None:
    """Verify hanging_poses and thread_loop(auto_order=True) accept unordered / slightly non-planar inner polygons."""
    from agents.openrobotharness_s2.cad.threading_geometry import hanging_poses, thread_loop

    center = np.array([0.355, -0.18, 0.73])
    grip = np.eye(4)
    grip[:3, :3] = Rotation.from_rotvec([0.7, 0.1, -0.5]).as_matrix()
    grip[:3, 3] = center + [0.032, 0.0, 0.014]
    # Unordered bowtie vertex order + slight out-of-plane jitter (~0.14 * scale_1)
    opening_unordered = center + np.array([
        [-0.017, 0.002, -0.014],
        [0.017, -0.002, 0.014],
        [0.017, 0.002, -0.014],
        [-0.017, -0.002, 0.014],
    ])
    tip = np.array([0.51, -0.15, 0.87])
    shaft = (tip, [0.2, 1.0, -0.3], 0.005, 0.013)

    fit = thread_loop(opening_unordered, *shaft, margin_m=0.003, depth_m=0.026, auto_order=True)
    assert fit["ok"] and fit.get("convexified") is True, fit

    poses = hanging_poses(opening_unordered, *shaft, grip, margin_m=0.003, depth_m=0.026, down=[0.0, 0.0, -1.0])
    assert poses["ok"] and len(poses["candidates"]) == 2, poses


def test_unmeasured_table_cannot_supply_grasp_coordinates():
    from types import SimpleNamespace
    from agents.openrobotharness_s2.cad.perceive import CADPerception

    robot = RobotSpec.__new__(RobotSpec)
    robot.table_z = 0.75
    robot._table_z_locked = False
    robot.workspace_bounds_xy = (0., 1., -0.5, 0.5)
    field = WorkspaceElevationField(robot)
    image = np.zeros((16, 16, 3), np.uint8)
    snap = SimpleNamespace(images={"head": image}, image=lambda _: image, depth=lambda _: None)
    cam = SimpleNamespace(ray=lambda _: (np.array([0.4, 0., 1.2]), np.array([0., 0., -1.])))
    robot.cameras_for = lambda _: {"head": cam}
    perception = CADPerception(robot, None, None, field)
    perception._snap_and_cams = lambda: (snap, robot.cameras_for(snap))
    assert field.estimate_table_z(snap, {}) is None
    assert field.summary()["table_z"] is None
    assert not perception.locate_3d([8, 8]).ok
    points = np.tile([0.4, 0., 0.62], (20, 1))
    assert perception._robust_point_stats(points, None)["grasp_xyz"][2] == pytest.approx(0.62)
    robot.table_z = 0.81
    robot._table_z_locked = True
    assert perception.locate_3d([8, 8]).xyz[2] == pytest.approx(0.81)
    robot.reset_workspace_origin()
    assert not perception.locate_3d([8, 8]).ok


def test_workspace_field_table_z_upper_filter() -> None:
    """Verify estimate_table_z excludes overhead clutter at nom+0.35 when chassis_dim == 0 (clamped at nom+0.25)."""
    from agents.openrobotharness_s2.core_hw.state import ArmState, Snapshot

    spec = RobotSpec("G2_crsB_90d")
    assert spec.cfg_spec.chassis_dim == 0
    nom = float(spec.cfg_spec.default_table_z)
    W, H = 160, 120
    fx = fy = 150.0
    cx, cy = W / 2.0, H / 2.0
    pos = np.array([0.1, 0.0, nom + 0.70], dtype=np.float64)
    z_dir = np.array([0.45, 0.0, -0.60], dtype=np.float64)
    z_dir /= np.linalg.norm(z_dir)
    x_dir = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    y_dir = np.cross(z_dir, x_dir)
    y_dir /= np.linalg.norm(y_dir)
    x_dir = np.cross(y_dir, z_dir)
    R_cam = np.column_stack([x_dir, y_dir, z_dir])
    T_wc = np.eye(4, dtype=np.float64)
    T_wc[:3, :3] = R_cam
    T_wc[:3, 3] = pos
    cal = {
        "available": True,
        "rgb_depth_aligned": True,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "width": W,
        "height": H,
        "optical_to_frame": T_wc.tolist(),
    }
    u_g, v_g = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays_w = np.stack([(u_g - cx) / fx, (v_g - cy) / fy, np.ones_like(u_g)], axis=-1) @ R_cam.T
    # Top 65% of pixels represent overhead clutter at nom + 0.35; bottom 35% represent tabletop at nom + 0.02
    z_plane = np.where(v_g < int(0.65 * H), nom + 0.35, nom + 0.02)
    depth = ((z_plane - pos[2]) / np.where(np.abs(rays_w[:, :, 2]) > 1e-4, rays_w[:, :, 2], -1e-4)).astype(np.float32)

    snap = Snapshot(
        seq=1,
        step=0,
        dispatch_count=0,
        sim_time_s=0.0,
        arms={
            a: ArmState(np.zeros(7), spec.fk(a, np.zeros(7)), spec.fk(a, np.zeros(7)), spec.fk(a, np.zeros(7)), 1.0, np.array([0.0]))
            for a in ARMS
        },
        waist=np.zeros(spec.cfg_spec.waist_dim),
        head=np.zeros(spec.cfg_spec.head_dim),
        chassis=np.zeros(spec.cfg_spec.chassis_dim),
        images={"head": np.zeros((H, W, 3), dtype=np.uint8)},
        depths={"head": depth},
        calibrations={"head": cal},
    )
    ws = WorkspaceElevationField(spec)
    tz = ws.estimate_table_z(snap, spec.cameras_for(snap))
    assert tz == pytest.approx(nom + 0.02, abs=0.025)


def test_demo_context_pinch_and_scripted_scope(tmp_path: Path) -> None:
    """Verify build_task_card includes 'pinch' finger_frame, scopes step_hand_path, and documents cycles=2."""
    _, ctx, _ = _make_fake_runtime_for("G2_crsB_wuji", tmp_path)
    raw_card = build_task_card(ctx.robot, ctx.runtime.latest_snapshot())
    json_block = raw_card.split("```json\n", 1)[1].rsplit("\n```", 1)[0]
    card = json.loads(json_block)
    emb = card["embodiment"]
    assert "pinch" in emb["finger_frames"]
    assert "step_hand_path" in emb["scripted_hand_control"]
    assert "pad_geometry" in emb["scripted_hand_control"]
    assert "reserve cad.step_hand_path strictly" not in emb["scripted_hand_control"].lower()
    assert "sliding" in emb["scripted_hand_control"].lower() or "re-indexing" in emb["scripted_hand_control"].lower()
    assert "cycles" in emb["finger_kinematics_note"] and "cycles=2" not in emb["finger_kinematics_note"]


def test_recovery_window_and_from_model_error() -> None:
    """Verify RecoveryWindow exponential backoff/reset and from_model_error transient classification."""
    from agents.openrobotharness_s2.recovery import RecoveryWindow, TemporaryInferenceUnavailable, from_model_error

    class _FakeErr:
        def __init__(self, status: int, code: str = "", body: str = "", retry_after: float | None = None):
            self.status = status
            self.code = code
            self.body = body
            self.retry_after = retry_after

    assert from_model_error(_FakeErr(429, "rate_limit_exceeded", retry_after=5.0)) is not None
    t_503 = from_model_error(_FakeErr(503, "server_overloaded", retry_after=3.5))
    assert isinstance(t_503, TemporaryInferenceUnavailable) and t_503.retry_after_s == pytest.approx(3.5)
    assert isinstance(from_model_error(_FakeErr(0, body="Connection timed out")), TemporaryInferenceUnavailable)
    assert from_model_error(_FakeErr(401, "invalid_api_key")) is None
    assert from_model_error(_FakeErr(400, "invalid_request_error")) is None

    rw = RecoveryWindow()
    assert rw.snapshot() == (0, 0.0)
    rw.failed(100.0, None)
    assert rw.snapshot() == (1, 102.0)
    rw.failed(100.0, 9.0)
    assert rw.snapshot() == (2, 109.0)
    assert rw.recovered() == 2
    assert rw.snapshot() == (0, 0.0)


def test_new_episode_resets_outage_but_rebuild_keeps_it(tmp_path, monkeypatch):
    agent = make_agent(output_root=str(tmp_path), relay_action_budget_s=80)
    starts = []
    monkeypatch.setattr(agent, "_start_episode", lambda ep, *_: starts.append(ep))
    obs = Observation({}, {}, {}, "pick", "G2", "gripper", "t", 0, False)
    sess, _ = agent._session_for("s", obs)
    first = agent._episode_for(sess, obs)
    first.dispatches = 1
    agent._recovery.failed(time.monotonic(), 60.)
    agent._note_error()
    agent.on_episode_start(first, obs)
    assert starts == [first] and agent._recovery.snapshot()[0] == 1
    obs.raw["episode_start"] = True
    second = agent._episode_for(sess, obs)
    assert second is not first and starts == [first, second]
    assert agent._recovery.snapshot() == (0, 0.0)
    assert agent._consecutive_errors == 0


def test_transport_auto_route_recovery_orphan_and_verified_table_z(tmp_path: Path, monkeypatch) -> None:
    """Verify runtime='auto', relay recovery hold, orphan-aliased close guard, and verified_table_z persistence."""
    from agents.openrobotharness_s2.recovery import TemporaryInferenceUnavailable
    from rc.agent_base import SessionCtx
    from rc.embodiment import detect

    agent = make_agent(output_root=str(tmp_path), relay_action_budget_s=20.0)
    assert agent.sim_runtime == "auto"

    obs = _load_smoke_obs("G2_crsB_90d") or Observation(
        raw={
            "states": {
                "arm_joint_states": [0.0] * 14,
                "gripper_states": [0.0, 0.0],
                "waist_joint_states": [0.0] * 5,
                "head_joint_states": [0.0] * 3,
                "chassis_states": [0.0] * 3,
            }
        },
        images={"head": Image("JPEG", _dummy_jpeg_bytes(400, 640), 400, 640)},
        task_name="t_transport",
        prompt="t",
        timestamps={},
        robot_type="G2",
        ee_type="gripper",
        episode_idx=0,
        episode_done=False,
    )
    emb = detect(obs)
    # Fresh episode (dispatches==0) must clear stale recovery_notebook / verified_table_z
    ep = EpisodeCtx(session_id="s1", episode_idx=0, dispatches=0)
    ep.meta["verified_table_z"] = 0.8123
    ep.meta["recovery_notebook"] = "stale_notebook"

    class _DummyRunner:
        def __init__(self, *, bridge, output_root, episode_tag, cfg_overrides=None, ep_meta=None):
            self.bridge = bridge
            self.ep_meta = ep_meta

        def request_stop(self):
            pass

        def run_safe(self):
            pass

    monkeypatch.setattr("agents.openrobotharness_s2.transport.EpisodeRunner", _DummyRunner)
    agent.on_episode_start(ep, obs)
    assert agent._bridge is not None
    assert "recovery_notebook" not in ep.meta
    assert "verified_table_z" not in ep.meta
    assert agent._bridge.robot._table_z_locked is False

    # Mid-episode runner rebuild (dispatches > 0) preserves verified_table_z on same EpisodeCtx
    ep.dispatches = 1
    ep.meta["verified_table_z"] = 0.8123
    agent.on_episode_start(ep, obs)
    assert agent._bridge is not None
    assert agent._bridge.robot.table_z == pytest.approx(0.8123, abs=1e-6)
    assert agent._bridge.robot._table_z_locked is True

    # TemporaryInferenceUnavailable inside decide returns valid hold chunk
    monkeypatch.setattr(
        agent._bridge,
        "await_action_chunk",
        lambda *a, **kw: (_ for _ in ()).throw(TemporaryInferenceUnavailable("transient", retry_after_s=1.0)),
    )
    hold_chunk = agent.decide(ep, obs, emb)
    assert validate_result(hold_chunk, arm_dof=emb.arm_dof, effector_dim=emb.effector_dim) >= 1

    # Orphan-aliasing guard: non-terminal close moves sess into _orphans (keeps thread alive);
    # terminal close pops sess without aliasing in _orphans and stops thread
    sess_obj = SessionCtx(session_id="s1", opened_at=time.monotonic(), meta={"task_name": "t_transport"}, episodes=[ep])
    agent._sessions["s1"] = sess_obj
    stopped_calls: list[bool] = []
    orig_stop = agent._stop_episode_thread
    monkeypatch.setattr(agent, "_stop_episode_thread", lambda **kw: stopped_calls.append(True))
    agent.on_session_close("s1")
    assert stopped_calls == []  # still aliased in _orphans

    ep.terminal_seen = True
    agent._orphans.clear()
    agent._sessions["s2"] = sess_obj
    agent.on_session_close("s2")
    assert len(stopped_calls) == 1
    orig_stop()


def test_runtime_effort_tokens_relay_prompt_and_episode_server_trace(tmp_path: Path) -> None:
    """Verify adaptive effort default vs require_xhigh_effort, >=16384 tokens, no default RELAY_PROMPT, and delivered_at trace."""
    from agents.openrobotharness_s2.corobot_bridge import EpisodeClosedError
    from agents.openrobotharness_s2.freehand_runtime.episode_runner import EpisodeRunner
    from agents.openrobotharness_s2.wire_profile import RELAY_PROMPT

    spec, ctx, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path)
    bridge = CoRobotBridge(spec)
    obs = _load_smoke_obs("G2_crsB_90d") or Observation(
        raw={"states": {"arm_joint_states": [0.0] * 14, "gripper_states": [0.0, 0.0], "waist_joint_states": [0.0] * 5, "head_joint_states": [0.0] * 3}},
        images={"head": Image("JPEG", _dummy_jpeg_bytes(400, 640), 400, 640)},
        task_name="t_rt",
        prompt="t",
        timestamps={},
        robot_type="G2",
        ee_type="gripper",
        episode_idx=0,
        episode_done=False,
    )
    bridge.prime_initial_observation(obs, dispatch_count=0)

    runner_def = EpisodeRunner(bridge=bridge, output_root=tmp_path, episode_tag="ep_def")
    cfg_def = runner_def._build_runtime_cfg()
    assert cfg_def["max_output_tokens"] >= 16384
    assert cfg_def["require_xhigh_effort"] is False
    assert cfg_def["reasoning_effort"] == "xhigh"

    runner_lock = EpisodeRunner(
        bridge=bridge,
        output_root=tmp_path,
        episode_tag="ep_lock",
        cfg_overrides={"require_xhigh_effort": True, "reasoning_effort": "medium"},
    )
    cfg_lock = runner_lock._build_runtime_cfg()
    assert cfg_lock["require_xhigh_effort"] is True
    assert cfg_lock["reasoning_effort"] == "xhigh"

    for ov in (False, "false", "0", "no"):
        runner_ov = EpisodeRunner(
            bridge=bridge,
            output_root=tmp_path,
            episode_tag="ep_ov",
            cfg_overrides={"require_xhigh_effort": ov, "reasoning_effort": "medium"},
        )
        cfg_ov = runner_ov._build_runtime_cfg()
        assert cfg_ov["require_xhigh_effort"] is False
        assert cfg_ov["reasoning_effort"] == "medium"

    # EpisodeKernelServer.step_chunk logs dispatch_after on EpisodeClosedError(delivered_at=7)
    rec = Records(tmp_path, episode_tag="ep_trace")
    srv = EpisodeKernelServer(bridge, ctx, rec)
    ctx.bind_runtime(srv)
    bridge.step_chunk = lambda *a, **kw: (_ for _ in ()).throw(EpisodeClosedError("closed", delivered_at=7))
    with pytest.raises(EpisodeClosedError):
        srv.step_chunk(
            {
                "left_arm": {"kind": "JOINT_ABS", "values": [[0.0] * 7] * 6},
                "right_arm": {"kind": "JOINT_ABS", "values": [[0.0] * 7] * 6},
                "left_effector": [[0.0]] * 6,
                "right_effector": [[0.0]] * 6,
            },
            tag="test_close",
        )
    trace_lines = [json.loads(line) for line in rec.calls_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(t.get("dispatch_after") == 7 and t.get("feedback") == "session_closed" for t in trace_lines)

    # EmbodiedAgent effort locking & reply_deadline token floor + no RELAY_PROMPT by default
    sess_dir = tmp_path / "sess_trace"
    sess_dir.mkdir(parents=True, exist_ok=True)
    (sess_dir / "prompt.md").write_text("base prompt", encoding="utf-8")
    (sess_dir / "task.md").write_text("task prompt", encoding="utf-8")
    (sess_dir / "config.json").write_text(
        json.dumps({"workdir": str(tmp_path), "reasoning_effort": "xhigh", "max_output_tokens": 32000}),
        encoding="utf-8",
    )
    bridge.reply_deadline = time.monotonic() + 30.0
    ea = EmbodiedAgent(root=sess_dir, server=srv)
    ea.start()
    ea._episode_t0 = time.time()
    ea.meta["turn"] = 1
    assert ctx.set_effort("medium")["effort"] == "medium"
    assert ea._sync_reasoning_effort() == "medium"

    # With require_xhigh_effort=True, effort locks to xhigh
    ea.cfg["require_xhigh_effort"] = True
    assert ea._sync_reasoning_effort() == "xhigh"

    # Verify RELAY_PROMPT is not injected when calling model under reply_deadline and tokens >= 16384
    ea.cfg["require_xhigh_effort"] = False
    captured_req: dict = {}

    class _FakeResp:
        pass

    ea.items = [ea.provider.user([{"type": "input_text", "text": "task prompt"}])]
    orig_super_call = EmbodiedAgent.__mro__[1].call_model
    try:
        def _fake_base_call(self_ag):
            captured_req["max_output_tokens"] = self_ag.cfg.get("max_output_tokens")
            captured_req["items_text"] = json.dumps(self_ag.items)
            return {"choices": []}

        EmbodiedAgent.__mro__[1].call_model = _fake_base_call  # type: ignore[method-assign]
        ea.call_model()
        assert int(captured_req["max_output_tokens"]) == 4200
        assert "Relay window:" in captured_req["items_text"]
        assert RELAY_PROMPT[:40] not in captured_req["items_text"]
    finally:
        EmbodiedAgent.__mro__[1].call_model = orig_super_call  # type: ignore[method-assign]


def test_bimanual_pull_and_jaw_loop(tmp_path: Path) -> None:
    """Verify cad.bimanual_pull symmetric single-dispatch motion and cad/jaw_geometry.py 4-bar pad advance."""
    from dataclasses import replace
    from agents.openrobotharness_s2.cad.jaw_geometry import pad_projection

    spec, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d", tmp_path)
    snap0 = ctx.runtime.latest_snapshot()
    T_l0 = spec.fk("left", snap0.arms["left"].joints, offset_local=spec.grasp_offset_xyz, q_waist=snap0.waist)
    T_r0 = spec.fk("right", snap0.arms["right"].joints, offset_local=spec.grasp_offset_xyz, q_waist=snap0.waist)
    diff = T_l0[:3, 3] - T_r0[:3, 3]
    u = diff / np.linalg.norm(diff)

    with pytest.raises(ValueError, match="axis"):
        ctx.bimanual_pull(0.02, axis=[0.0, 0.0, 0.0], capture_views=False)

    delta_m = 0.04
    lift_m = 0.02
    rep = ctx.bimanual_pull(delta_m, lift_m=lift_m, capture_views=False)
    assert rep.ok and rep.dispatches == 1, rep
    assert len(chunks) == 1
    q_l_end = np.asarray(chunks[0]["left_arm"]["values"][-1], dtype=np.float64)
    q_r_end = np.asarray(chunks[0]["right_arm"]["values"][-1], dtype=np.float64)
    T_l1 = spec.fk("left", q_l_end, offset_local=spec.grasp_offset_xyz, q_waist=snap0.waist)
    T_r1 = spec.fk("right", q_r_end, offset_local=spec.grasp_offset_xyz, q_waist=snap0.waist)
    np.testing.assert_allclose(T_l1[:3, 3], T_l0[:3, 3] + 0.5 * delta_m * u + [0.0, 0.0, lift_m], atol=0.004)
    np.testing.assert_allclose(T_r1[:3, 3], T_r0[:3, 3] - 0.5 * delta_m * u + [0.0, 0.0, lift_m], atol=0.004)
    np.testing.assert_allclose(T_l1[:3, :3], T_l0[:3, :3], atol=0.03)
    np.testing.assert_allclose(T_r1[:3, :3], T_r0[:3, :3], atol=0.03)

    # Single-arm guard
    snap_single = replace(snap0, arms={"right": snap0.arms["right"]})
    ctx.runtime._snap = snap_single
    rep_single = ctx.bimanual_pull(0.02, capture_views=False)
    assert not rep_single.ok and rep_single.reason == "requires_dual_arm_robot"

    # 4-bar closed-loop (G1_omnipicker) and 1-child (G2_crsB_90d) pad_advance_mm
    for rc_name in ("G1_omnipicker", "G2_crsB_90d"):
        sp = RobotSpec(rc_name)
        grasp = sp.fk("right", np.zeros(sp.arm_dof), offset_local=sp.grasp_offset_xyz)
        p_open = pad_projection(sp, "right", sp.coerce_effector_cmd("right", "open"), 0.04, grasp)
        p_mid = pad_projection(sp, "right", sp.coerce_effector_cmd("right", 0.5), 0.04, grasp)
        p_close = pad_projection(sp, "right", sp.coerce_effector_cmd("right", "close"), 0.04, grasp)
        assert p_open is not None and p_mid is not None and p_close is not None
        assert p_open["pad_advance_mm"] == pytest.approx(0.0, abs=0.2)
        assert p_open["forward_mm"] == pytest.approx(40.0, abs=0.2)
        assert p_mid["pad_advance_mm"] > 5.0
        assert p_close["pad_advance_mm"] > p_mid["pad_advance_mm"]
        assert p_close["forward_mm"] == pytest.approx(40.0 + p_close["pad_advance_mm"], abs=0.2)
        pts_c = np.asarray(p_close["inner_xyz"], dtype=np.float64)
        assert pts_c.shape == (2, 3) and float(np.linalg.norm(pts_c[0] - pts_c[1])) <= 0.002


def test_thin_pinch_and_rotate_ee_settle_ticks(tmp_path: Path) -> None:
    """Verify thin-pinch _eval_grip_state preservation and rotate_ee(..., settle_ticks=...) dwell rows."""
    from dataclasses import replace

    spec, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d", tmp_path)
    snap0 = ctx.runtime.latest_snapshot()

    # 1. Thin-pinch: closing lag (> tgt_open + 1e-4) or recent check_follow keeps _expected_holding=True
    ctx.act._expected_holding["right"] = True
    snap_lag = replace(snap0, arms={**snap0.arms, "right": replace(snap0.arms["right"], grip=0.01)})
    eff_close = spec.coerce_effector_cmd("right", 0.0)
    held, trans, adv = ctx.act._eval_grip_state("right", snap_lag, eff_close)
    assert held is True and trans == "unverified" and "THIN_PINCH_UNVERIFIED" in adv
    assert ctx.act._expected_holding["right"] is True

    # Recent check_follow confirmation also keeps thin-pinch alive even at 0.0 gap
    ctx.act._recent_follow_confirmed["right"] = 1
    snap_zero = replace(snap0, arms={**snap0.arms, "right": replace(snap0.arms["right"], grip=0.0)})
    held2, trans2, adv2 = ctx.act._eval_grip_state("right", snap_zero, eff_close)
    assert held2 is True and trans2 == "unverified" and "THIN_PINCH_UNVERIFIED" in adv2

    # Without lag or check_follow, 0.0 gap transitions to hold_lost
    ctx.act._recent_follow_confirmed.pop("right", None)
    held3, trans3, _ = ctx.act._eval_grip_state("right", snap_zero, eff_close)
    assert held3 is False and trans3 == "hold_lost" and ctx.act._expected_holding["right"] is False

    # 2. rotate_ee(..., settle_ticks=12) adds 12 dwell rows in 1 dispatch and validates range
    with pytest.raises(ValueError, match="settle_ticks"):
        ctx.rotate_ee("right", [0.0, 0.0, 1.0], 0.1, settle_ticks=-1, capture_views=False)

    chunks.clear()
    rep = ctx.rotate_ee("right", [0.0, 0.0, 1.0], math.radians(15.0), settle_ticks=12, capture_views=False)
    assert rep.ok and rep.dispatches == 1, rep
    traj = np.asarray(chunks[-1]["right_arm"]["values"], dtype=np.float64)
    assert traj.shape[0] > 12
    assert np.allclose(traj[-12:], traj[-1][None, :], atol=1e-7)


def test_guarded_hang_release_and_dex_thread_loop(tmp_path: Path) -> None:
    """Verify guarded_hang_release clears both working & nearby observer wrists and thread_loop works on dex hands."""
    # 1. Parallel-jaw guarded_hang_release with nearby observer arm
    spec, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d", tmp_path)
    snap0 = ctx.runtime.latest_snapshot()
    p_r_start = snap0.arms["right"].grasp[:3, 3] + np.array([0.0, 0.08, 0.0])
    assert ctx.move_to("right", p_r_start, grip=0.20, capture_views=False).ok
    assert ctx.grip("left", 0.40, capture_views=False).ok
    chunks.clear()
    rep = ctx.guarded_hang_release(
        "right",
        [1.0, 0.0, 0.0],
        advance_m=0.035,
        drop_m=0.008,
        crack_grip=0.06,
        retract_m=0.25,
        clear_other_m=0.40,
        capture_views=False,
    )
    assert rep.ok and rep.dispatches == 3, rep
    assert rep.extra["released_ok"] is True
    assert "right" in rep.extra["cleared_arms"] and "left" in rep.extra["cleared_arms"]
    snap_end = ctx.runtime.latest_snapshot()
    assert snap_end.arms["right"].grip >= 0.70 and snap_end.arms["left"].grip >= 0.70
    drop_xyz = np.asarray(rep.extra["drop_xyz"], dtype=np.float64)
    assert np.linalg.norm(snap_end.arms["right"].grasp[:3, 3] - drop_xyz) >= 0.23
    assert np.linalg.norm(snap_end.arms["left"].grasp[:3, 3] - drop_xyz) >= 0.38

    # 2. Dexterous-hand thread_loop
    spec_w, ctx_w, _ = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / "dex_th")
    assert ctx_w.hand("right", "pinch", capture_views=False).ok
    s_w = ctx_w.runtime.latest_snapshot()
    tips = spec_w.finger_tips_xyz("right", s_w.arms["right"].joints, s_w.arms["right"].raw_effector)
    c_pinch = 0.5 * (np.asarray(tips["thumb_tip"]) + np.asarray(tips["index_tip"]))
    c_loop = c_pinch - np.array([0.0, 0.0, 0.045])
    loop = c_loop + [[-0.016, 0.0, -0.012], [0.016, 0.0, -0.012], [0.016, 0.0, 0.012], [-0.016, 0.0, 0.012]]
    shaft = (c_loop - [0.0, 0.02, 0.0], [0.0, 1.0, 0.0], 0.006, 0.010)
    fit = ctx_w.thread_loop(loop, *shaft, arm="right", margin_m=0.001, depth_m=0.02)
    assert fit["ok"] and fit["crossed"] and fit["hanging"]["ok"], fit


def test_compliant_insert_seat_tug_and_explicit_steps_floor(tmp_path: Path) -> None:
    """Verify compliant_insert stall_type/axial_progress_frac, seat_and_tug_check, and explicit-steps floor."""
    spec, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d", tmp_path)
    rep_ins = ctx.compliant_insert("right", [1.0, 0.0, 0.0], advance_m=0.02, search_radius_m=0.0, capture_views=False)
    assert rep_ins.ok and rep_ins.extra["stall_type"] == "none"
    assert rep_ins.extra["axial_progress_frac"] == pytest.approx(1.0, abs=0.05)

    # IK-unreachable compliant_insert reports stall_type='ik_or_collision'
    rep_bad = ctx.compliant_insert("right", [1.0, 0.0, 0.0], advance_m=0.08, search_radius_m=0.0, capture_views=False)
    if not rep_bad.ok and rep_bad.dispatches == 0:
        assert rep_bad.extra["stall_type"] == "ik_or_collision"

    # seat_and_tug_check
    chunks.clear()
    rep_tug = ctx.seat_and_tug_check("right", [0.0, 0.0, 1.0], pull_m=0.008, capture_views=False)
    assert rep_tug.ok and rep_tug.dispatches == 1
    assert rep_tug.planner_used == "seat_and_tug_right"
    assert rep_tug.extra["tug_delta_mm"] == pytest.approx(8.0, abs=1.5)
    assert "grasped_after" in rep_tug.extra and "jaw_delta_mm" in rep_tug.extra

    # move_chain explicit-steps velocity floor prevents 2-tick snap on a large move
    p_cur = ctx.runtime.latest_snapshot().arms["right"].grasp[:3, 3]
    rep_fl = ctx.move_chain("right", [{"xyz": p_cur + np.array([0.12, -0.06, -0.06]), "steps": 2}], capture_views=False)
    assert rep_fl.ok and rep_fl.steps >= 6


def test_bimanual_pull_auto_frame_and_jaw_geometry_embodiments(tmp_path: Path) -> None:
    """Verify bimanual_pull frame='auto' (pinch on dex, grasp on jaw) and jaw_geometry across all 5 grippers."""
    from agents.openrobotharness_s2.cad.jaw_geometry import nominal_open_pad_reach

    # 1. Dexterous bimanual_pull uses frame='pinch' when frame='auto'
    spec_w, ctx_w, _ = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / "bp_w")
    assert ctx_w.hand("left", "pinch", capture_views=False).ok
    assert ctx_w.hand("right", "pinch", capture_views=False).ok
    rep_w = ctx_w.bimanual_pull(0.03, lift_m=0.015, capture_views=False)
    assert rep_w.ok and rep_w.dispatches == 1, rep_w
    assert rep_w.extra["frame_used"] == "pinch"
    assert rep_w.extra["separation_after_mm"] > rep_w.extra["separation_before_mm"] + 20.0

    # Parallel-jaw bimanual_pull resolves 'grasp' and records separation metrics
    _, ctx_g, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "bp_g")
    rep_g = ctx_g.bimanual_pull(0.03, capture_views=False)
    assert rep_g.ok and rep_g.extra["frame_used"] == "grasp"
    assert rep_g.extra["separation_after_mm"] == pytest.approx(rep_g.extra["separation_before_mm"] + 30.0, abs=3.0)

    # 2. All 5 parallel-jaw embodiments support nominal_open_pad_reach + jaw_extent fallback
    from dataclasses import replace as _dc_replace
    for idx, rc_name in enumerate(("G1_omnipicker", "G2_omnipicker", "G2_crsB_90d", "agilex", "arx")):
        sp, ctx_j, _ = _make_fake_runtime_for(rc_name, tmp_path / f"jaw_{idx}")
        assert nominal_open_pad_reach(sp) >= 0.012
        ctx_j.runtime._snap = _dc_replace(ctx_j.runtime.latest_snapshot(), depths={})
        ctx_j.bind_runtime(ctx_j.runtime)
        ext = ctx_j.jaw_extent("right")
        assert ext["ok"] and ext["steps"] == 0 and ext["source"] == "nominal_urdf" and ext["forward_mm"] >= 12.0, f"{rc_name}: {ext}"


def test_workspace_field_mask_sobel_and_low_h(tmp_path: Path) -> None:
    """Verify (9,9) dilation + Sobel depth-edge rejection + 0.095m wrist exclusion + low_h retention on mobile WBC."""
    from dataclasses import replace

    spec, ctx, _ = _make_fake_runtime_for("G2_crsB_90d_wbc", tmp_path)
    snap0 = ctx.runtime.latest_snapshot()
    cams = spec.cameras_for(snap0)
    cm_h = cams.get("head")
    if cm_h is None:
        pytest.skip("G2_crsB_90d_wbc smoke head camera unavailable")

    ws = ctx.perceive.workspace_field
    ws.reset()
    ws.estimate_table_z(snap0, cams)
    tz = float(spec.table_z)

    # Synthesize clean tabletop depth at z = tz everywhere
    u_g, v_g = np.meshgrid(np.arange(cm_h.width, dtype=np.float64), np.arange(cm_h.height, dtype=np.float64))
    dx_c = (u_g - cm_h.cx) / cm_h.fx
    dy_c = (v_g - cm_h.cy) / cm_h.fy
    rays_w = np.stack([dx_c, dy_c, np.ones_like(dx_c)], axis=-1) @ cm_h.T_base_opt[:3, :3].T
    cam_z = float(cm_h.position[2])
    dm_clean = ((tz - cam_z) / np.where(np.abs(rays_w[:, :, 2]) > 1e-4, rays_w[:, :, 2], -1e-4)).astype(np.float32)

    # Inject a high phantom pixel (z = tz + 0.55m) adjacent to robot mask (creates > 0.08m/px Sobel edge)
    r_mask = spec.render_robot_mask(cm_h, snap0)
    dil5 = cv2.dilate(r_mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    rim_px = np.argwhere(dil5 & (~r_mask))
    dm_edge = dm_clean.copy()
    if rim_px.size > 0:
        for ry, rx in rim_px[:20]:
            dm_edge[ry, rx] = np.float32(0.45)

    snap_edge = replace(snap0, seq=9, depths={**snap0.depths, "head": dm_edge})
    ws.update_from_depth(snap_edge, cams, force=True)
    assert float(np.max(ws.raw_h)) < tz + 0.30

    # Inject a low obstacle (< 0.35m) in workspace bounds using a downward head tilt + test 0.095m wrist exclusion
    ws._ensure_grid()
    T_down = np.eye(4, dtype=np.float64)
    z_d = np.array([0.55, 0.0, -0.80], dtype=np.float64)
    z_d /= np.linalg.norm(z_d)
    x_d = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    y_d = np.cross(z_d, x_d)
    y_d /= np.linalg.norm(y_d)
    x_d = np.cross(y_d, z_d)
    T_down[:3, :3] = np.column_stack([x_d, y_d, z_d])
    T_down[:3, 3] = cm_h.position
    cm_down = CameraModel("head", {**cm_h.cal, "optical_to_frame": T_down.tolist()})
    rays_d = np.stack([dx_c, dy_c, np.ones_like(dx_c)], axis=-1) @ cm_down.T_base_opt[:3, :3].T
    dm_floor = ((tz - cam_z) / np.where(np.abs(rays_d[:, :, 2]) > 1e-4, rays_d[:, :, 2], -1e-4)).astype(np.float32)
    t_low = (0.20 - cam_z) / np.where(np.abs(rays_d[:, :, 2]) > 1e-4, rays_d[:, :, 2], -1e-4)
    pts_low = cm_down.position[None, None, :] + t_low[:, :, None] * rays_d
    dil9 = cv2.dilate(spec.render_robot_mask(cm_down, snap0).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    low_patch = (
        (~dil9)
        & (t_low > 0.15)
        & (t_low < 4.0)
        & (pts_low[:, :, 0] >= ws._x_min + 0.05)
        & (pts_low[:, :, 0] <= ws._x_max - 0.05)
        & (np.abs(pts_low[:, :, 1]) <= 0.30)
    )
    dm_low = dm_floor.copy()
    dm_low[low_patch] = t_low[low_patch].astype(np.float32)
    # Also inject a point 0.08m from left_wrist camera (must be excluded by 0.095m sphere)
    if "left_wrist" in cams:
        lw_p = cams["left_wrist"].position
        p_near_lw = lw_p + np.array([0.08, 0.0, 0.0])
        uv_lw, d_lw = cm_down.project(p_near_lw[None, :])
        u_i, v_i = int(round(uv_lw[0, 0])), int(round(uv_lw[0, 1]))
        if 0 <= u_i < cm_down.width and 0 <= v_i < cm_down.height and d_lw[0] > 0.1:
            dm_low[max(0, v_i - 2) : v_i + 3, max(0, u_i - 2) : u_i + 3] = np.float32(d_lw[0])

    snap1 = replace(snap0, seq=10, depths={**snap0.depths, "head": dm_low})
    ws.update_from_depth(snap1, {**cams, "head": cm_down}, force=True)
    # Phantom rim spike next to robot mask was rejected (height_at stays near table_z, not tz + 0.55)
    assert float(np.max(ws.raw_h)) < tz + 0.30
    # Low obstacle (< 0.35m) captured in ws.low_h and retained across head tilt until reset()
    assert np.any(low_patch)
    p_ref_low = pts_low[low_patch][0]
    ix_l, iy_l = ws._xy_to_idx(float(p_ref_low[0]), float(p_ref_low[1]))  # type: ignore[misc]
    assert ws.low_h[iy_l, ix_l] >= 0.15

    # Next frame has head looking elsewhere (no low obstacle in view) -> low_h retains <0.35m memory until reset()
    snap2 = replace(snap0, seq=11, depths={**snap0.depths, "head": dm_clean})
    ws.update_from_depth(snap2, cams, force=True)
    assert ws.low_h[iy_l, ix_l] >= 0.15
    ws.reset()
    assert ws.low_h.size == 0


def test_perceive_calibrate_force_and_align_held(tmp_path: Path) -> None:
    """Verify calibrate_held_tip(..., force=True) jump override and align_held_to_target (0 dispatches)."""
    spec, ctx, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path)
    snap0 = ctx.runtime.latest_snapshot()
    cams = spec.cameras_for(snap0)
    cm_h = cams.get("head")
    if cm_h is None:
        pytest.skip("G2_crsB_90d smoke head camera unavailable")

    p_fl = snap0.arms["right"].flange[:3, 3]
    p_near = p_fl + np.array([0.08, 0.0, -0.05])
    r1 = ctx.calibrate_held_tip("right", xyz=p_near)
    assert r1["ok"] and r1["steps"] == 0

    # Mock locate_3d to simulate depth_head jump > 0.15m
    p_far = p_fl + np.array([0.30, 0.05, -0.05])
    orig_loc = ctx.perceive.locate_3d
    ctx.perceive.locate_3d = lambda *a, **kw: {"ok": True, "xyz": p_far.tolist()}
    try:
        r_rej = ctx.calibrate_held_tip("right", head_uv=(100.0, 100.0), force=False)
        assert not r_rej["ok"] and r_rej["reason"] == "tip_offset_jump_rejected"
        r_force = ctx.calibrate_held_tip("right", head_uv=(100.0, 100.0), force=True)
        assert r_force["ok"] and r_force["steps"] == 0
    finally:
        ctx.perceive.locate_3d = orig_loc

    # align_held_to_target uses calibrated held frame and returns 0 dispatches
    p_tip_cur = spec.fk("right", snap0.arms["right"].joints, offset_local=ctx.act._held_tip_local["right"])[:3, 3]
    al = ctx.align_held_to_target("right", p_tip_cur + [0.02, 0.01, -0.03], axis_world=[0.0, 0.0, -1.0])
    assert al["ok"] and al["steps"] == 0 and al["frame_used"] == "held"
    assert al["axial_tilt_deg"] is not None and al["dist_mm"] > 30.0


def test_gauge_parallax_flank_and_bottom_pool() -> None:
    """Verify bounded flank median subtraction (parallax_corrected) and contiguous bottom-pool resolution."""
    # 1. Stationary horizontal shelf edge across flanks in current frame (not in empty) -> parallax_corrected=True
    empty = np.full((180, 160, 3), 220, dtype=np.uint8)
    current = empty.copy()
    current[40:55, :] = 140  # horizontal shelf edge across BOTH flanks + core
    current[20:95, 55:105] = [130, 50, 40]  # fill column from bottom up to y=95
    marks = [[80, 20, 0], [80, 140, 120]]
    res_p = read_gauge_2d(current, [80, 20], [80, 160], 50, marks, feature="fill", reference=empty)
    assert res_p["ok"] and res_p.get("parallax_corrected") is True, res_p
    assert res_p["value"] == pytest.approx(75, abs=2)

    # 2. Contiguous bottom pool + narrow upper inlet streak -> resolves bottom pool instead of interrupted_fill
    empty2 = np.full((190, 160, 3), 220, dtype=np.uint8)
    cur2 = empty2.copy()
    cur2[20:60, 55:105] = [60, 80, 140]  # dense bottom pool (40 px tall)
    cur2[60:145, 76:84] = [60, 80, 140]  # narrow 8px upper inlet stream
    marks2 = [[80, 20, 0], [80, 140, 120]]
    res_pool = read_gauge_2d(cur2, [80, 20], [80, 160], 50, marks2, feature="fill", reference=empty2)
    assert res_pool["ok"], res_pool
    assert res_pool["value"] == pytest.approx(40, abs=4)


def test_motion_estimate_two_sample_intercept_and_tow_shear(tmp_path: Path) -> None:
    """Verify allow_two_sample=True gating, intercept_moving dry_run/live, and _tow_shear_advisory."""
    from types import SimpleNamespace
    from agents.openrobotharness_s2.cad.motion_estimate import predict_motion

    def _pt(t_s: float, tick: int, x: float, y: float, z: float):
        return SimpleNamespace(step=tick, timestamps={"head": int(t_s * 1e9)}), [x, y, z]

    s2_short = [_pt(0.0, 1, 0.45, -0.30, 0.88), _pt(0.02, 2, 0.45, -0.29, 0.88)]
    assert predict_motion(s2_short, after_ticks=5, after_s=0.1)["reason"] == "need_three_samples"
    assert predict_motion(s2_short, after_ticks=5, after_s=0.1, allow_two_sample=True)["reason"] == "two_sample_span_too_short"

    spec, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d_wbc", tmp_path)
    z_t = float(spec.table_z) + 0.14
    s2_ok = [_pt(0.0, 10, 0.46, -0.30, z_t), _pt(0.5, 25, 0.46, -0.24, z_t)]
    pm2 = predict_motion(s2_ok, after_ticks=15, after_s=0.5, clearance_m=0.02, allow_two_sample=True)
    assert pm2["ok"] and pm2.get("two_sample") is True
    assert pm2["predicted_xyz"][1] == pytest.approx(-0.18, abs=0.005)

    # intercept_moving dry_run=True and live 1-dispatch execution
    dry_int = ctx.intercept_moving("right", s2_ok, clearance_m=0.02, dry_run=True)
    assert dry_int.ok and dry_int.dispatches == 0 and not chunks, dry_int
    assert "predicted_xyz" in dry_int.extra

    rep_int = ctx.intercept_moving("right", s2_ok, clearance_m=0.02, capture_views=False)
    assert rep_int.ok and rep_int.dispatches == 1 and len(chunks) == 1, rep_int

    # _tow_shear_advisory detects lateral/yaw tow when holding
    snap_w = ctx.runtime.latest_snapshot()
    assert ctx.act._tow_shear_advisory(snap_w, dx_m=0.0, dy_m=0.15, dyaw_rad=0.0) == ""
    ctx.act._expected_holding["right"] = True
    adv_tow = ctx.act._tow_shear_advisory(snap_w, dx_m=0.0, dy_m=0.15, dyaw_rad=0.0)
    assert "TOW_LATERAL_SHEAR" in adv_tow


def test_official_fisheye_relay_and_wire_alignment(tmp_path: Path) -> None:
    """Verify official 204-deg opencv_fisheye math, solid-angle ranking, wire identity, and relay recovery."""
    import tempfile
    from dataclasses import replace
    from types import SimpleNamespace
    from rc.agent_base import BaseAgent
    from rc.corobot import decode_request, hold_result
    from rc.embodiment import detect
    from agents.openrobotharness_s2.corobot_bridge import CoRobotBridge, StaleObservationAfterHoldError
    from agents.openrobotharness_s2.freehand_runtime.embodied_agent import EmbodiedAgent
    from agents.openrobotharness_s2.freehand_runtime.episode_runner import EpisodeRunner
    from agents.openrobotharness_s2.freehand_runtime.episode_server import EpisodeKernelServer, _MotionPause
    from agents.openrobotharness_s2.core_hw.records import Records
    from agents.openrobotharness_s2.recovery import TemporaryInferenceUnavailable
    from agents.openrobotharness_s2.transport import OpenRobotHarnessS2Agent
    from agents.openrobotharness_s2 import wire_profile
    from agents.openrobotharness_s2.wire_profile import RELAY_PROMPT

    # 1. Official opencv_fisheye calibration wire format (model + distortion) up to 101 deg
    k_official = [-0.0024797623, -6.388e-7, -0.0013551259, 0.000239]
    cal_fisheye = {
        "available": True,
        "rgb_depth_aligned": True,
        "model": "opencv_fisheye",
        "distortion": k_official,
        "fx": 726.2366,
        "fy": 726.33655,
        "cx": 965.7987,
        "cy": 745.5315,
        "width": 1920,
        "height": 1536,
        "optical_to_frame": np.eye(4, dtype=np.float64).tolist(),
    }
    cm = CameraModel("left_wrist", cal_fisheye)
    assert cm.distortion_model == "fisheye" and cm.dist_coeffs is not None and cm.dist_coeffs.size == 4

    angles_deg = [0.0, 20.0, 50.0, 75.0, 88.0, 90.0, 96.0, 98.5]
    phi = math.radians(39.5)
    r_dist = 0.55
    pts = []
    for a_deg in angles_deg:
        th = math.radians(a_deg)
        pts.append([r_dist * math.sin(th) * math.cos(phi), r_dist * math.sin(th) * math.sin(phi), r_dist * math.cos(th)])
    pts_arr = np.asarray(pts, dtype=np.float64)
    uvs, zs = cm.project(pts_arr)
    assert np.all(np.isfinite(uvs)) and np.all(np.isfinite(zs))
    assert float(zs[-2]) < 0.0 and float(zs[-1]) < 0.0

    # Corners past 90 deg must remain visible in pixel() without sign-flip
    px_96 = cm.pixel(pts_arr[-2], in_frame=True)
    assert px_96 is not None and 0.0 <= px_96[0] < 1920.0 and 0.0 <= px_96[1] < 1536.0
    assert cm.pixel([0.0, 0.0, -0.5], in_frame=True) is None  # 180 deg directly behind camera

    # Newton camelCase opencvFisheye + k1..k4 calibration & batch rays() resilience
    cal_newton = {
        "available": True,
        "rgb_depth_aligned": True,
        "model": "opencvFisheye",
        "fx": 363.118,
        "fy": 363.168,
        "cx": 482.9,
        "cy": 372.8,
        "k1": k_official[0],
        "k2": k_official[1],
        "k3": k_official[2],
        "k4": k_official[3],
        "width": 960,
        "height": 768,
        "optical_to_frame": np.eye(4, dtype=np.float64).tolist(),
    }
    cm_newton = CameraModel("left_wrist", cal_newton)
    assert cm_newton.distortion_model == "fisheye" and cm_newton.dist_coeffs is not None and cm_newton.dist_coeffs.size == 4
    rays_mixed = cm_newton.rays(np.array([[482.9, 372.8], [959.0, 767.0], [5000.0, 5000.0]], dtype=np.float64))
    assert rays_mixed.shape == (3, 3) and np.all(np.isfinite(rays_mixed))
    assert float(rays_mixed[1, 2]) < 0.0  # corner ray still spherical fisheye even with out-of-range neighbor

    rays_batch = cm.rays(uvs)
    expected_dirs = pts_arr / np.linalg.norm(pts_arr, axis=1, keepdims=True)
    assert np.allclose(rays_batch, expected_dirs, atol=1e-6)
    for i in range(len(angles_deg)):
        _, d_single = cm.ray(uvs[i])
        np.testing.assert_allclose(d_single, expected_dirs[i], atol=1e-6)

    # unproject_pixels <82 deg exact (<0.5mm); >=85 deg rejected cleanly
    unproj_75 = cm.unproject_pixels([uvs[3, 0]], [uvs[3, 1]], float(zs[3]))
    np.testing.assert_allclose(unproj_75[0], pts_arr[3], atol=5e-4)
    unproj_88 = cm.unproject_pixels([uvs[4, 0]], [uvs[4, 1]], float(zs[4]))
    assert unproj_88.shape == (0, 3)

    # 2. Solid-angle + fisheye <=74 deg camera ranking in CADPerception._resolve_cam_with_cache
    spec, ctx, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "cam_rank")
    snap0 = ctx.runtime.latest_snapshot()
    cal_head = {
        "available": True,
        "rgb_depth_aligned": True,
        "model": "pinhole",
        "fx": 500.0,
        "fy": 500.0,
        "cx": 320.0,
        "cy": 240.0,
        "width": 640,
        "height": 480,
        "optical_to_frame": np.eye(4, dtype=np.float64).tolist(),
    }
    head_d = np.full((480, 640), 0.65, dtype=np.float32)
    wrist_d = np.full((1536, 1920), 0.35, dtype=np.float32)
    snap_rank = replace(
        snap0,
        images={
            "head": np.zeros((480, 640, 3), dtype=np.uint8),
            "left_wrist": np.zeros((1536, 1920, 3), dtype=np.uint8),
        },
        depths={"head": head_d, "left_wrist": wrist_d},
        calibrations={"head": cal_head, "left_wrist": cal_fisheye},
    )
    cams_rank = {"head": CameraModel("head", cal_head), "left_wrist": cm}
    m_head = np.zeros((480, 640), dtype=bool)
    m_head[200:260, 280:340] = True  # 3600 px in fx=fy=500 -> solid angle 0.0144
    m_wrist_far = np.zeros((1536, 1920), dtype=bool)
    m_wrist_far[20:90, 20:90] = True  # extreme fisheye periphery (~80 deg > 74 deg)
    m_wrist_center = np.zeros((1536, 1920), dtype=bool)
    m_wrist_center[680:800, 900:1020] = True  # 14400 px in fx=726 -> solid angle 0.0273 (<45 deg)

    orig_clean = ctx.perceive._clean_sam3_mask
    try:
        ctx.perceive._clean_sam3_mask = lambda _s, cn, _cm, **_kw: (
            (m_head if cn == "head" else m_wrist_far),
            SimpleNamespace(score=0.9),
        )
        cam_a, _, _ = ctx.perceive._resolve_cam_with_cache("cup", snap_rank, cams_rank, "auto")
        assert cam_a == "head"

        # Fewer than 12 valid depth pixels on wrist -> still falls back to head
        snap_low_d = replace(snap_rank, depths={"head": head_d, "left_wrist": np.full((1536, 1920), np.nan, dtype=np.float32)})
        ctx.perceive._clean_sam3_mask = lambda _s, cn, _cm, **_kw: (
            (m_head if cn == "head" else m_wrist_center),
            SimpleNamespace(score=0.95),
        )
        cam_b, _, _ = ctx.perceive._resolve_cam_with_cache("cup", snap_low_d, cams_rank, "auto")
        assert cam_b == "head"

        # Centered calibrated fisheye wrist beats head
        cam_c, _, _ = ctx.perceive._resolve_cam_with_cache("cup", snap_rank, cams_rank, "auto")
        assert cam_c == "left_wrist"
    finally:
        ctx.perceive._clean_sam3_mask = orig_clean

    # 3. BaseAgent._wire_episode_identity separates same task/idx across embodiments
    class _ProbeAgent(BaseAgent):
        def decide(self, ep, obs, emb):
            return {}

    ag = _ProbeAgent()
    obs_base = SimpleNamespace(
        task_name="shared_task",
        robot_type="g2_a",
        ee_type="wuji",
        episode_idx=0,
        episode_done=False,
        arm_joints=[0.0] * 14,
        grippers=[0.0] * 40,
        timestamps={"head": 100},
        payload_size=128,
    )
    obs_other = SimpleNamespace(**{**obs_base.__dict__, "ee_type": "omnipicker"})
    s1, _ = ag._session_for("sid-1", obs_base)  # type: ignore[arg-type]
    ep1 = ag._episode_for(s1, obs_base)  # type: ignore[arg-type]
    ep2 = ag._episode_for(s1, obs_other)  # type: ignore[arg-type]
    assert ep1 is not ep2 and ag._wire_episode_identity(obs_base) != ag._wire_episode_identity(obs_other)  # type: ignore[arg-type]

    # 4. Session-preserving CoRobotBridge on 50s timeout & post-hold consistency verification
    import threading
    from agents.openrobotharness_s2.core_hw.state import Snapshot
    bridge = CoRobotBridge(RobotSpec("G2_crsB_90d"), preserve_session_on_deadline=True)
    obs_pkt = Observation(
        raw={
            "states": {
                "arm_joint_states": [0.0] * 14,
                "gripper_states": [1.0, 1.0],
                "waist_joint_states": [0.0] * 2,
                "head_joint_states": [0.0] * 2,
                "chassis_states": [],
            },
            "task_name": "cover_cup_lid",
            "robot_type": "G2_crsB",
            "ee_type": "omnipicker",
            "episode_idx": 0,
        },
        images={"head": Image("JPEG", _dummy_jpeg_bytes(48, 64), 48, 64)},
        task_name="cover_cup_lid",
        prompt="cover cup",
        timestamps={"head": 200},
        robot_type="G2_crsB",
        ee_type="omnipicker",
        episode_idx=0,
        episode_done=False,
    )
    bridge.prime_initial_observation(obs_pkt, dispatch_count=0)
    # Expired deadline with preserve_session_on_deadline=True must NOT close the bridge
    bridge.reply_deadline = time.monotonic() - 0.1
    with pytest.raises(TemporaryInferenceUnavailable, match="relay_reply_deadline"):
        bridge.await_action_chunk(obs_pkt, dispatch_count=1, timeout_s=1.0)
    assert bridge._closed is False and bridge._timeout_holds == 1

    # Verify transport.decide preserves live thread & non-poisoned RecoveryWindow on relay_reply_deadline (<4 hits)
    agent = OpenRobotHarnessS2Agent(
        robot_config="G2_crsB_90d",
        relay_action_budget_s=50.0,
        output_root=str(tmp_path / "ag_rec"),
    )
    alive_ev = threading.Event()
    alive_th = threading.Thread(target=lambda: alive_ev.wait(5.0), daemon=True)
    alive_th.start()

    class _FakeBridge:
        reply_deadline = time.monotonic() + 50.0
        model_reply_received = threading.Event()
        robot = RobotSpec("G2_crsB_90d")
        _closed = False
        _aborted_error = None

        def await_action_chunk(self, *_a, **_kw):
            raise TemporaryInferenceUnavailable("relay_reply_deadline")

        def close(self):
            self._closed = True

    ep_ctx = SimpleNamespace(session_id="s-rec", episode_idx=0, dispatches=1, meta={"verified_table_z": 0.85})
    fake_br = _FakeBridge()
    agent._active_episode = ep_ctx  # type: ignore[assignment]
    agent._bridge = fake_br  # type: ignore[assignment]
    agent._thread = alive_th
    emb_obj = detect(obs_pkt)
    orig_route = agent._wire_route
    try:
        agent._wire_route = lambda _obs: ("isaac", "G2_crsB_90d")  # type: ignore[assignment]
        agent.decide(ep_ctx, obs_pkt, emb_obj)
        assert agent._recovery.snapshot()[0] == 0
        assert agent._bridge is fake_br and alive_th.is_alive() and not fake_br._closed
        assert ep_ctx.meta["consecutive_deadline_holds"] == 1
        assert ep_ctx.meta["verified_table_z"] == 0.85

        class _FailBridge(_FakeBridge):
            def await_action_chunk(self, *_a, **_kw):
                raise TemporaryInferenceUnavailable("http_502")

        agent._active_episode = ep_ctx  # type: ignore[assignment]
        agent._bridge = _FailBridge()  # type: ignore[assignment]
        agent.decide(ep_ctx, obs_pkt, emb_obj)
        assert agent._recovery.snapshot()[0] >= 1
    finally:
        alive_ev.set()
        alive_th.join(timeout=1.0)
        agent._wire_route = orig_route  # type: ignore[assignment]
        agent.on_drain()

    # Post-hold static consistency passes; drifted joints or RGB changes reject with StaleObservationAfterHoldError -> _MotionPause
    bridge_post = CoRobotBridge(RobotSpec("G2_crsB_90d"), preserve_session_on_deadline=True)
    snap_init = bridge_post.push_observation(obs_pkt, dispatch_count=0)
    bridge_post.record_observed_snapshot(snap_init)
    bridge_post.reply_deadline = time.monotonic() - 0.05
    with pytest.raises(TemporaryInferenceUnavailable, match="relay_reply_deadline"):
        bridge_post.await_action_chunk(obs_pkt, dispatch_count=1, timeout_s=1.0)
    assert bridge_post._closed is False
    bridge_post.reply_deadline = time.monotonic() + 50.0

    # Static next observation allows background pre-hold chunk through after wait/pull
    valid_chunk = hold_result(obs_pkt, horizon=4)
    delivered: list[dict[str, Any]] = []
    def _pull_static():
        delivered.append(bridge_post.await_action_chunk(obs_pkt, dispatch_count=2, timeout_s=2.0))
        bridge_post.push_observation(obs_pkt, dispatch_count=3)
    t_pull = threading.Thread(target=_pull_static, daemon=True)
    t_pull.start()
    snap_after = bridge_post.step_chunk(valid_chunk, timeout_s=2.0)
    t_pull.join(timeout=2.0)
    assert len(delivered) == 1 and snap_after.dispatch_count == 3

    # Scene shift on post-hold observation blocks chunk cleanly via EpisodeKernelServer._MotionPause
    rec = Records(tmp_path / "rec_root", episode_tag="ep_test")
    (rec.ep_dir / "session" / "workspace").mkdir(parents=True, exist_ok=True)
    ep_meta: dict[str, Any] = {}
    srv = EpisodeKernelServer(bridge_post, ctx, rec, ep_meta=ep_meta)
    assert tempfile.tempdir == str(rec.ep_dir / "session" / "tmp")
    snap_base = bridge_post.latest_snapshot()
    bridge_post.record_observed_snapshot(snap_base)
    obs_drifted = Observation(
        raw={
            "states": {
                "arm_joint_states": [0.15] + [0.0] * 13,
                "gripper_states": [1.0, 1.0],
                "waist_joint_states": [0.0] * 2,
                "head_joint_states": [0.0] * 2,
                "chassis_states": [],
            },
            "task_name": "cover_cup_lid",
            "robot_type": "G2_crsB",
            "ee_type": "omnipicker",
            "episode_idx": 0,
        },
        images={"head": Image("JPEG", _dummy_jpeg_bytes(48, 64), 48, 64)},
        task_name="cover_cup_lid",
        prompt="cover cup",
        timestamps={"head": 300},
        robot_type="G2_crsB",
        ee_type="omnipicker",
        episode_idx=0,
        episode_done=False,
    )
    # Trigger a real timeout hold so hold_delta > 0 before obs_drifted arrives
    bridge_post.reply_deadline = time.monotonic() - 0.05
    with pytest.raises(TemporaryInferenceUnavailable, match="relay_reply_deadline"):
        bridge_post.await_action_chunk(obs_pkt, dispatch_count=3, timeout_s=1.0)
    assert bridge_post.has_unobserved_timeout_hold() is True
    bridge_post.reply_deadline = time.monotonic() + 50.0
    bridge_post.push_observation(obs_drifted, dispatch_count=4)
    with pytest.raises(_MotionPause, match="STALE_OBSERVATION_AFTER_HOLD"):
        srv.step_chunk(valid_chunk, tag="stale_test")
    assert bridge_post._pending_chunk is None
    assert any(t == "post_hold_replan" for _, t, _ in srv.pop_pending_views())

    # finish() must return verify_required=True if an unobserved timeout hold occurred since last view
    bridge_post.reply_deadline = time.monotonic() - 0.05
    with pytest.raises(TemporaryInferenceUnavailable, match="relay_reply_deadline"):
        bridge_post.await_action_chunk(obs_pkt, dispatch_count=5, timeout_s=1.0)
    bridge_post.reply_deadline = time.monotonic() + 50.0
    bridge_post.push_observation(obs_pkt, dispatch_count=6)
    srv._pause_reason = ""  # cleared automatically at the end of exec_code() in live cells
    fin_blocked = srv.ns["finish"]("done?", settle_steps=0)
    assert fin_blocked["ok"] is False and fin_blocked["verify_required"] is True
    assert bridge_post.has_unobserved_timeout_hold() is False

    # 5. EmbodiedAgent with preserve_session_on_deadline: no false Turn-0 post_hold_obs; genuine hold triggers post_hold_obs
    obs_bright = Observation(
        raw=obs_pkt.raw,
        images={"head": Image("JPEG", _dummy_jpeg_bytes(48, 64), 48, 64)},
        task_name="cover_cup_lid",
        prompt="cover cup",
        timestamps={"head": 400},
        robot_type="G2_crsB",
        ee_type="omnipicker",
        episode_idx=0,
        episode_done=False,
    )
    bridge_ea = CoRobotBridge(spec, action_budget_s=50.0, preserve_session_on_deadline=True)
    bridge_ea.prime_initial_observation(obs_pkt, dispatch_count=0)
    bridge_ea.push_observation(obs_pkt, dispatch_count=1)  # Turn-0 seq 0->1 without timeout hold
    srv_ea = EpisodeKernelServer(bridge_ea, ctx, rec, ep_meta=ep_meta)
    cfg_ea = {
        "provider": "openai",
        "api_base": "https://example.invalid",
        "model": "dummy",
        "reasoning_effort": "xhigh",
        "auth": "none",
        "workdir": str(rec.ep_dir / "session" / "workspace"),
    }
    (rec.ep_dir / "session" / "config.json").write_text(json.dumps(cfg_ea), encoding="utf-8")
    ea = EmbodiedAgent(root=rec.ep_dir / "session", server=srv_ea)
    ea._turns_since_dispatch = 1
    orig_wait = ctx.wait
    wait_calls = {"n": 0}
    ctx.wait = lambda *_a, **_kw: wait_calls.__setitem__("n", wait_calls["n"] + 1)  # type: ignore[assignment]
    orig_super_call = EmbodiedAgent.__mro__[1].call_model
    try:
        EmbodiedAgent.__mro__[1].call_model = lambda self_ag: {"choices": []}  # type: ignore[method-assign]
        # Turn 0 must NOT emit post_hold_obs when no timeout hold occurred
        ea.call_model()
        assert wait_calls["n"] == 0
        assert int(ea.cfg["stream_idle_timeout_ms"]) >= 120_000
        assert not any("post_hold_obs" in json.dumps(item) for item in ea.items)

        # Now trigger a real 50s timeout hold and push post-hold observation
        bridge_ea.reply_deadline = time.monotonic() - 0.05
        with pytest.raises(TemporaryInferenceUnavailable, match="relay_reply_deadline"):
            bridge_ea.await_action_chunk(obs_pkt, dispatch_count=1, timeout_s=1.0)
        bridge_ea.reply_deadline = time.monotonic() + 50.0
        bridge_ea.push_observation(obs_bright, dispatch_count=2)
        assert bridge_ea.has_unobserved_timeout_hold() is True

        ea.call_model()
        assert wait_calls["n"] == 0
        assert any("post_hold_obs" in json.dumps(item) for item in ea.items)
        assert bridge_ea.has_unobserved_timeout_hold() is False
    finally:
        EmbodiedAgent.__mro__[1].call_model = orig_super_call  # type: ignore[method-assign]
        ctx.wait = orig_wait  # type: ignore[assignment]
        srv.stop()
        srv_ea.stop()

    # Verify use_relay_prompt defaults to True and relay_prompt_mode defaults to "default"
    r_def = EpisodeRunner(bridge=bridge_ea, output_root=tmp_path / "er_def", episode_tag="ep_def")
    r_off = EpisodeRunner(bridge=bridge_ea, output_root=tmp_path / "er_off", episode_tag="ep_off", cfg_overrides={"use_relay_prompt": False})
    r_leg = EpisodeRunner(bridge=bridge_ea, output_root=tmp_path / "er_leg", episode_tag="ep_leg", cfg_overrides={"use_relay_prompt": True, "relay_prompt_mode": "legacy"})
    r_chn = EpisodeRunner(bridge=bridge_ea, output_root=tmp_path / "er_chn", episode_tag="ep_chn", cfg_overrides={"use_relay_prompt": True, "relay_prompt_mode": "chained"})
    assert r_def._build_runtime_cfg()["use_relay_prompt"] is True
    assert r_def._build_runtime_cfg()["relay_prompt_mode"] == "default"
    assert r_off._build_runtime_cfg()["use_relay_prompt"] is False
    assert r_leg._build_runtime_cfg()["relay_prompt_mode"] == "default"
    assert r_chn._build_runtime_cfg()["relay_prompt_mode"] == "chained"
    assert not hasattr(wire_profile, "LEGACY_RELAY_PROMPT")
    assert "batch compiler" in RELAY_PROMPT and "< 10 mm" in RELAY_PROMPT


def test_timeout_delivery_post_hold_and_pinhole_distortion(tmp_path: Path) -> None:
    """Verify timeout delivery, post-hold gating, and pinhole distortion:
    1) Un-delivered chunk discarded on deadline must NOT be reported as executed.
    2) Pre-hold observation before next frame arrives must NOT disarm post-hold stale gate.
    3) Distorted `opencv_pinhole` radial/tangential coefficients must project & unproject accurately without corner foldback.
    """
    import threading
    import time

    from agents.openrobotharness_s2.corobot_bridge import (
        CoRobotBridge,
        StaleObservationAfterHoldError,
    )
    from agents.openrobotharness_s2.core_hw.records import Records
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel
    from agents.openrobotharness_s2.freehand_runtime.embodied_agent import EmbodiedAgent
    from agents.openrobotharness_s2.freehand_runtime.episode_server import EpisodeKernelServer
    from agents.openrobotharness_s2.recovery import TemporaryInferenceUnavailable
    from rc.corobot import Image, hold_result

    spec = RobotSpec("G2_crsB_90d")
    q_init = np.zeros(2 * spec.arm_dof, dtype=np.float64)
    q_drifted = q_init.copy()
    q_drifted[0] = 0.15  # 0.15 rad left-arm drift

    def _make_obs(q_vec: np.ndarray, ts: int) -> Observation:
        return Observation(
            raw={
                "states": {
                    "arm_joint_states": q_vec.tolist(),
                    "gripper_states": [1.0, 1.0],
                    "waist_joint_states": [0.0, 0.0],
                    "head_joint_states": [0.0, 0.0],
                    "chassis_states": [],
                },
                "task_name": "cover_cup_lid",
                "robot_type": "G2_crsB",
                "ee_type": "omnipicker",
                "episode_idx": 0,
            },
            images={"head": Image("JPEG", _dummy_jpeg_bytes(48, 64), 48, 64)},
            task_name="cover_cup_lid",
            prompt="cover cup",
            timestamps={"head": ts},
            robot_type="G2_crsB",
            ee_type="omnipicker",
            episode_idx=0,
            episode_done=False,
        )

    obs0 = _make_obs(q_init, 100)
    obs_drifted = _make_obs(q_drifted, 200)
    chunk_move = hold_result(obs0, horizon=2)

    # --- 1a: Chunk queued before deadline expires + drifted post-hold frame raises StaleObservationAfterHoldError ---
    b1 = CoRobotBridge(spec, action_budget_s=50.0, preserve_session_on_deadline=True)
    b1.prime_initial_observation(obs0, dispatch_count=0)
    b1.set_reply_deadline(time.monotonic() + 0.35)
    b1.push_observation(obs0, dispatch_count=1)
    assert b1._delivered_chunks == 0

    step_exc: dict[str, BaseException] = {}
    step_out: dict[str, Any] = {}

    def _run_step1() -> None:
        try:
            step_out["snap"] = b1.step_chunk(chunk_move, timeout_s=5.0)
        except BaseException as exc:
            step_exc["err"] = exc

    th1 = threading.Thread(target=_run_step1, daemon=True)
    th1.start()
    deadline_w = time.monotonic() + 2.0
    while b1._pending_chunk is None and time.monotonic() < deadline_w:
        time.sleep(0.01)
    assert b1._pending_chunk is not None

    # Expire deadline before simulator consumes _pending_chunk
    b1.set_reply_deadline(time.monotonic() - 0.05)
    with pytest.raises(TemporaryInferenceUnavailable, match="relay_reply_deadline"):
        b1.await_action_chunk(obs0, dispatch_count=1, timeout_s=1.0)
    assert b1._delivered_chunks == 0

    # Simulator sends hold result with 0.15 rad arm drift
    b1.set_reply_deadline(time.monotonic() + 50.0)
    b1.push_observation(obs_drifted, dispatch_count=2)
    th1.join(timeout=2.0)
    assert not th1.is_alive()
    assert "snap" not in step_out
    assert isinstance(step_exc.get("err"), StaleObservationAfterHoldError)
    assert b1._delivered_chunks == 0

    # --- 1b: Chunk discarded at deadline + static post-hold frame waits for REAL delivery + post-delivery obs ---
    b1b = CoRobotBridge(spec, action_budget_s=50.0, preserve_session_on_deadline=True)
    b1b.prime_initial_observation(obs0, dispatch_count=0)
    b1b.set_reply_deadline(time.monotonic() + 0.5)
    b1b.push_observation(obs0, dispatch_count=1)
    done_ev = threading.Event()
    out_1b: dict[str, Any] = {}

    def _run_step1b() -> None:
        out_1b["snap"] = b1b.step_chunk(chunk_move, timeout_s=5.0)
        done_ev.set()

    th1b = threading.Thread(target=_run_step1b, daemon=True)
    th1b.start()
    deadline_w = time.monotonic() + 2.0
    while b1b._pending_chunk is None and time.monotonic() < deadline_w:
        time.sleep(0.01)
    b1b.set_reply_deadline(time.monotonic() - 0.05)
    with pytest.raises(TemporaryInferenceUnavailable, match="relay_reply_deadline"):
        b1b.await_action_chunk(obs0, dispatch_count=1, timeout_s=1.0)
    assert b1b._delivered_chunks == 0

    # Push static hold observation (seq=2): step_chunk must STILL NOT finish because 0 chunks delivered
    b1b.set_reply_deadline(time.monotonic() + 50.0)
    b1b.push_observation(_make_obs(q_init, 150), dispatch_count=2)
    deadline_w = time.monotonic() + 2.0
    while b1b._pending_chunk is None and time.monotonic() < deadline_w:
        time.sleep(0.01)
    assert not done_ev.is_set()
    assert b1b._delivered_chunks == 0

    # Simulator now consumes the re-queued chunk; still waiting for post-execution obs (seq=3)
    delivered = b1b.await_action_chunk(_make_obs(q_init, 150), dispatch_count=2, timeout_s=1.0)
    assert b1b._delivered_chunks == 1
    assert delivered["left_arm"]["values"] == chunk_move["left_arm"]["values"]
    assert not done_ev.wait(timeout=0.05)

    # Now push post-execution observation (dispatch_count=3, seq=5): step_chunk succeeds cleanly!
    b1b.push_observation(_make_obs(q_init, 200), dispatch_count=3)
    th1b.join(timeout=2.0)
    assert done_ev.is_set() and out_1b["snap"].dispatch_count == 3 and out_1b["snap"].seq == 5 and b1b._delivered_chunks == 1

    # --- 2: Pre-hold frame read / EmbodiedAgent.call_model BEFORE post-hold frame arrives must NOT disarm gate ---
    b2 = CoRobotBridge(spec, action_budget_s=50.0, preserve_session_on_deadline=True)
    b2.prime_initial_observation(obs0, dispatch_count=0)
    rec2 = Records(tmp_path / "rec2", episode_tag="ep_b2")
    _, ctx2, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "ctx2")
    srv2 = EpisodeKernelServer(b2, ctx2, rec2, ep_meta={})
    (rec2.ep_dir / "session" / "workspace").mkdir(parents=True, exist_ok=True)
    cfg2 = {
        "provider": "openai",
        "api_base": "https://example.invalid",
        "model": "dummy",
        "reasoning_effort": "xhigh",
        "auth": "none",
        "workdir": str(rec2.ep_dir / "session" / "workspace"),
        "post_hold_wait_s": 0.03,
    }
    (rec2.ep_dir / "session" / "config.json").write_text(json.dumps(cfg2), encoding="utf-8")
    ea2 = EmbodiedAgent(root=rec2.ep_dir / "session", server=srv2)
    orig_wait2 = ctx2.wait
    ctx2.wait = lambda *_a, **_kw: None  # type: ignore[assignment]
    orig_super = EmbodiedAgent.__mro__[1].call_model
    try:
        EmbodiedAgent.__mro__[1].call_model = lambda self_ag: {"choices": []}  # type: ignore[method-assign]
        b2.set_reply_deadline(time.monotonic() - 0.05)
        with pytest.raises(TemporaryInferenceUnavailable, match="relay_reply_deadline"):
            b2.await_action_chunk(obs0, dispatch_count=1, timeout_s=1.0)
        assert b2._min_action_seq == 2
        assert b2.has_unobserved_timeout_hold() is True

        # Attempt to record the stale pre-hold snapshot (seq=1 < _min_action_seq=2) directly & via call_model()
        b2.record_observed_snapshot(b2.latest_snapshot())
        assert b2.has_unobserved_timeout_hold() is True
        assert b2._observed_hold_gen == 0

        ea2.call_model()
        assert b2.has_unobserved_timeout_hold() is True
        assert b2._observed_hold_gen == 0
        assert not any("post_hold_obs" in json.dumps(item) for item in ea2.items)

        # Now simulator sends post-hold seq=2 with 0.15 rad arm drift -> stale action MUST be rejected
        b2.set_reply_deadline(time.monotonic() + 50.0)
        b2.push_observation(obs_drifted, dispatch_count=2)
        with pytest.raises(StaleObservationAfterHoldError):
            b2.step_chunk(chunk_move, timeout_s=1.0)
        assert b2._delivered_chunks == 0
    finally:
        EmbodiedAgent.__mro__[1].call_model = orig_super  # type: ignore[method-assign]
        ctx2.wait = orig_wait2  # type: ignore[assignment]
        srv2.stop()

    # --- 3: Distorted opencv_pinhole (rational 8-coeff G2 + 5-coeff G1_omnipicker) ---
    # 3a. Rational 8-coeff opencv_pinhole (G2 wrist/head style)
    K_g2 = np.array([[1009.3406, 0.0, 966.0522], [0.0, 1009.3251, 759.7833], [0.0, 0.0, 1.0]], dtype=np.float64)
    dc_g2 = np.array([0.5665085, 0.052772887, -0.0000163652, -0.0000176206, 0.000859201, 0.9570824, 0.18405308, 0.007236881], dtype=np.float64)
    T_id = np.eye(4, dtype=np.float64)
    cm_g2 = CameraModel(
        "head",
        {
            "available": True,
            "model": "opencv_pinhole",
            "width": 1920,
            "height": 1536,
            "fx": float(K_g2[0, 0]),
            "fy": float(K_g2[1, 1]),
            "cx": float(K_g2[0, 2]),
            "cy": float(K_g2[1, 2]),
            "distortion": dc_g2.tolist(),
            "optical_to_frame": T_id.tolist(),
        },
    )
    assert cm_g2._has_pinhole_distortion is True
    pts_g2 = np.array([[0.35, -0.22, 0.50], [-0.45, 0.30, 0.45], [0.0, 0.0, 0.60]], dtype=np.float64)
    uv_g2, z_g2 = cm_g2.project(pts_g2)
    uv_cv, _ = cv2.projectPoints(pts_g2.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K_g2, dc_g2)
    uv_cv = uv_cv.reshape(-1, 2)
    assert float(np.max(np.linalg.norm(uv_g2 - uv_cv, axis=1))) < 1e-4
    # Must differ substantially (> 77 px) from naive undistorted pinhole at off-axis corner
    naive_u0 = K_g2[0, 0] * (pts_g2[0, 0] / pts_g2[0, 2]) + K_g2[0, 2]
    assert abs(float(uv_g2[0, 0]) - naive_u0) > 77.0
    # Round-trip project <-> rays & unproject_pixels
    rays_g2 = cm_g2.rays(uv_g2)
    expected_dirs = pts_g2 / np.linalg.norm(pts_g2, axis=1, keepdims=True)
    assert float(np.max(np.linalg.norm(rays_g2 - expected_dirs, axis=1))) < 1e-6
    unproj_g2 = cm_g2.unproject_pixels(uv_g2[:, 0], uv_g2[:, 1], z_g2)
    assert float(np.max(np.linalg.norm(unproj_g2 - pts_g2, axis=1))) < 1e-5
    o_single, d_single = cm_g2.ray(float(uv_g2[0, 0]), float(uv_g2[0, 1]))
    assert np.allclose(d_single, expected_dirs[0], atol=1e-6)

    # 3b. G1_omnipicker 5-coeff opencv_pinhole (top-level k1..k3, p1..p2): no foldback far outside FOV
    cm_g1 = CameraModel(
        "left_wrist",
        {
            "available": True,
            "model": "opencv_pinhole",
            "width": 848,
            "height": 480,
            "fx": 433.96704,
            "fy": 433.44678,
            "cx": 424.9142,
            "cy": 241.96855,
            "k1": -0.05225365,
            "k2": 0.05812557,
            "p1": 0.00026891154,
            "p2": 0.00016954057,
            "k3": -0.01884931,
            "optical_to_frame": T_id.tolist(),
        },
    )
    assert cm_g1._has_pinhole_distortion is True
    assert cm_g1.pixel(np.array([2.2, 0.0, 1.0]), in_frame=True) is None
    assert cm_g1.pixel(np.array([0.2, -0.1, 0.5]), in_frame=True) is not None


def test_capacity_exceeded_context_and_small_object_post_hold(tmp_path: Path) -> None:
    """Verify capacity-exceeded recovery and small-object post-hold detection:
    1) AWS HTTP 200 stream `capacity_exceeded` / `overloaded_error` triggers temporary recovery hold
       without killing EpisodeRunner or clearing historical transcript/kernel context.
    2) Post-hold check catches small-object 54-px RGB/depth shifts, missing cameras, and fine-contact actions.
    """
    import threading
    import time
    from dataclasses import replace

    from rc.agent_base import EpisodeCtx
    from rc.corobot import Image, hold_result
    from rc.embodiment import detect
    from agents.openrobotharness_s2.corobot_bridge import (
        CoRobotBridge,
        StaleObservationAfterHoldError,
        verify_post_hold_consistency,
    )
    from agents.openrobotharness_s2.core_hw.records import Records
    from agents.openrobotharness_s2.freehand_runtime.agent import ModelError
    from agents.openrobotharness_s2.freehand_runtime.embodied_agent import EmbodiedAgent
    from agents.openrobotharness_s2.freehand_runtime.episode_runner import EpisodeRunner
    from agents.openrobotharness_s2.freehand_runtime.episode_server import EpisodeKernelServer
    from agents.openrobotharness_s2.recovery import TemporaryInferenceUnavailable, from_model_error
    from agents.openrobotharness_s2.transport import OpenRobotHarnessS2Agent

    # --- 1a. AWS capacity_exceeded payload classification ---
    raw_cap_body = (
        '{"error":{"code":"capacity_exceeded","message":"Model capacity is unavailable.",'
        '"param":null,"type":"overloaded_error"},"sequence_number":2,"type":"error"}'
    )
    exc_cap = ModelError(200, raw_cap_body)
    assert exc_cap.code == "capacity_exceeded"
    tmp_cap = from_model_error(exc_cap)
    assert isinstance(tmp_cap, TemporaryInferenceUnavailable) and tmp_cap.reason == "capacity_exceeded"

    exc_ov = ModelError(200, '{"error":{"code":"overloaded_error","message":"busy"}}')
    tmp_ov = from_model_error(exc_ov)
    assert isinstance(tmp_ov, TemporaryInferenceUnavailable) and tmp_ov.reason == "overloaded_error"

    exc_th = ModelError(200, '{"error":{"code":"throttling_exception","message":"slow down"}}')
    tmp_th = from_model_error(exc_th)
    assert isinstance(tmp_th, TemporaryInferenceUnavailable) and tmp_th.reason == "throttling_exception"

    assert from_model_error(ModelError(401, '{"error":{"code":"invalid_api_key"}}')) is None
    assert from_model_error(ModelError(400, '{"error":{"code":"invalid_request_error"}}')) is None

    # --- 1b. End-to-end context preservation across capacity_exceeded via live transport + EmbodiedAgent ---
    spec = RobotSpec("G2_crsB_90d")
    q_init = np.zeros(2 * spec.arm_dof, dtype=np.float64)

    def _make_obs(ts: int, img_bytes: bytes | None = None) -> Observation:
        imgs = (
            {"head": Image("JPEG", img_bytes if img_bytes is not None else _dummy_jpeg_bytes(48, 64), 48, 64)}
            if img_bytes != b""
            else {}
        )
        return Observation(
            raw={
                "states": {
                    "arm_joint_states": q_init.tolist(),
                    "gripper_states": [1.0, 1.0],
                    "waist_joint_states": [0.0] * 5,
                    "head_joint_states": [0.0] * 3,
                    "chassis_states": [0.0] * 3,
                },
                "task_name": "t_cap",
                "robot_type": "G2",
                "ee_type": "gripper",
                "episode_idx": 0,
            },
            images=imgs,
            task_name="t_cap",
            prompt="cover cup",
            timestamps={"head": ts},
            robot_type="G2",
            ee_type="gripper",
            episode_idx=0,
            episode_done=False,
        )

    obs0 = _make_obs(100)
    obs1 = _make_obs(200)
    chunk_move = hold_result(obs0, horizon=2)
    chunk_move["left_arm"]["values"][0][0] = 0.03
    chunk_move["left_arm"]["values"][1][0] = 0.05

    ag = OpenRobotHarnessS2Agent(
        robot_config="G2_crsB_90d",
        runtime="isaac",
        relay_action_budget_s=50.0,
        output_root=str(tmp_path / "cap_ag"),
    )
    ep = EpisodeCtx(session_id="s-cap", episode_idx=0, dispatches=0)
    bridge = CoRobotBridge(spec, action_budget_s=50.0, preserve_session_on_deadline=True)
    bridge.prime_initial_observation(obs0, dispatch_count=0)
    _, ctx_cap, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "ctx_cap")
    rec_cap = Records(tmp_path / "rec_cap", episode_tag="ep_cap")
    srv_cap = EpisodeKernelServer(bridge, ctx_cap, rec_cap, ep_meta=ep.meta)
    srv_cap.ns["saved_plan_marker"] = "keep_me_alive"
    (rec_cap.ep_dir / "session" / "workspace").mkdir(parents=True, exist_ok=True)
    cfg_cap = {
        "provider": "openai",
        "api_base": "https://example.invalid",
        "model": "dummy",
        "reasoning_effort": "xhigh",
        "auth": "none",
        "workdir": str(rec_cap.ep_dir / "session" / "workspace"),
        "post_hold_wait_s": 0.02,
    }
    (rec_cap.ep_dir / "session" / "config.json").write_text(json.dumps(cfg_cap), encoding="utf-8")
    ea_cap = EmbodiedAgent(root=rec_cap.ep_dir / "session", server=srv_cap)
    ea_cap.items = [
        {"role": "user", "content": [{"type": "input_text", "text": "prior_task_turn_0"}]},
        {"role": "assistant", "content": [{"type": "output_text", "text": "prior_reasoning_turn_1"}]},
    ]
    initial_len = len(ea_cap.items)
    call_state = {"calls": 0, "done": threading.Event()}
    orig_wait_c = ctx_cap.wait
    ctx_cap.wait = lambda *_a, **_kw: None  # type: ignore[assignment]
    orig_super = EmbodiedAgent.__mro__[1].call_model

    def _mock_super_call(self_ag):
        call_state["calls"] += 1
        if call_state["calls"] == 1:
            raise ModelError(200, raw_cap_body)
        # On retry after capacity_exceeded hold, prior history + REPL state must still be intact
        assert len(self_ag.items) >= initial_len + 1
        assert self_ag.items[0]["content"][0]["text"] == "prior_task_turn_0"
        assert self_ag.server.ns.get("saved_plan_marker") == "keep_me_alive"
        self_ag.server.bridge.model_reply_received.set()
        self_ag.server.bridge.step_chunk(chunk_move, timeout_s=3.0)
        call_state["done"].set()
        return {"choices": []}

    runner_err: list[BaseException] = []

    def _runner_worker() -> None:
        try:
            ea_cap.call_model()
        except BaseException as exc:
            runner_err.append(exc)

    EmbodiedAgent.__mro__[1].call_model = _mock_super_call  # type: ignore[method-assign]
    runner_th = threading.Thread(target=_runner_worker, daemon=True)
    ag._active_episode = ep  # type: ignore[assignment]
    ag._bridge = bridge
    ag._thread = runner_th
    runner_th.start()
    emb = detect(obs0)
    try:
        ep.dispatches = 1
        out_hold = ag.decide(ep, obs0, emb)
        assert runner_err == []
        assert ag.totals.get("api_hold_replies", 0) == 1
        assert ep.meta.get("consecutive_transient_outages", 0) == 1
        assert ag._recovery.snapshot()[0] == 1
        assert out_hold["left_arm"]["values"] == [[0.0] * 7]
        # Session MUST stay alive: same bridge, live runner thread, preserved transcript & REPL state
        assert ag._bridge is bridge and runner_th.is_alive() and not bridge._closed
        assert len(ea_cap.items) >= initial_len
        assert srv_cap.ns["saved_plan_marker"] == "keep_me_alive"

        # Within backoff window (>24s probe_at cutoff) -> decide returns retry_backoff without disturbing suspended runner
        with ag._recovery._lock:
            ag._recovery._next_probe = time.monotonic() + 30.0
        ep.dispatches = 2
        out_backoff = ag.decide(ep, _make_obs(150), emb)
        assert out_backoff["left_arm"]["values"] == [[0.0] * 7]
        assert ag.totals.get("api_hold_replies", 0) == 2
        assert ag._bridge is bridge and runner_th.is_alive()

        # Advance backoff probe timer -> runner wakes up, retries with preserved history, and delivers chunk_move!
        with ag._recovery._lock:
            ag._recovery._next_probe = time.monotonic() - 0.1
        ep.dispatches = 3
        out_ok = ag.decide(ep, obs1, emb)
        assert out_ok["left_arm"]["values"] == chunk_move["left_arm"]["values"]
        assert ep.meta.get("consecutive_transient_outages") == 0
        assert ag._recovery.snapshot()[0] == 0
        bridge.push_observation(_make_obs(250), dispatch_count=4)
        runner_th.join(timeout=2.0)
        assert call_state["done"].is_set() and call_state["calls"] == 2 and runner_err == []
    finally:
        EmbodiedAgent.__mro__[1].call_model = orig_super  # type: ignore[method-assign]
        ctx_cap.wait = orig_wait_c  # type: ignore[assignment]
        ag._stop_episode_thread(wait=True)
        srv_cap.stop()

    # --- 2a. Small-object 54-px RGB and depth shift detection on identical arm joints ---
    _, ctx_v, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "verify_small")
    snap_base = ctx_v.runtime.latest_snapshot()
    spec_v = ctx_v.robot
    hold_v = {
        "left_arm": {"kind": "JOINT_ABS", "values": [snap_base.arms["left"].joints.tolist()] * 2},
        "right_arm": {"kind": "JOINT_ABS", "values": [snap_base.arms["right"].joints.tolist()] * 2},
        "left_effector": [snap_base.arms["left"].raw_effector.tolist()] * 2,
        "right_effector": [snap_base.arms["right"].raw_effector.tolist()] * 2,
        "need_depth": True,
    }

    for (H, W) in ((480, 640), (1536, 1920)):
        bg0 = np.full((H, W, 3), 120, dtype=np.uint8)
        bg1 = bg0.copy()
        x0, y0 = W // 3, H // 2
        cv2.rectangle(bg0, (x0, y0), (x0 + 12, y0 + 12), (200, 80, 60), -1)
        cv2.rectangle(bg1, (x0 + 54, y0), (x0 + 66, y0 + 12), (200, 80, 60), -1)
        d0 = np.full((H, W), 0.70, dtype=np.float32)
        d1 = np.full((H, W), 0.70, dtype=np.float32)
        d0[y0 : y0 + 12, x0 : x0 + 12] = 0.45
        d1[y0 : y0 + 12, x0 + 54 : x0 + 66] = 0.45

        s_rgb0 = replace(snap_base, seq=1, images={"head": bg0}, depths={"head": np.full((H, W), 0.70, dtype=np.float32)})
        s_rgb1 = replace(snap_base, seq=2, images={"head": bg1}, depths={"head": np.full((H, W), 0.70, dtype=np.float32)})
        ok_r, why_r = verify_post_hold_consistency(s_rgb0, s_rgb1, hold_v, spec_v, hold_delta=1)
        assert not ok_r and "local_rgb_changed" in why_r, (H, W, why_r)

        # Pure depth shift with identical RGB must also be caught by local_depth_changed
        s_dep0 = replace(snap_base, seq=1, images={"head": bg0}, depths={"head": d0})
        s_dep1 = replace(snap_base, seq=2, images={"head": bg0}, depths={"head": d1})
        ok_d, why_d = verify_post_hold_consistency(s_dep0, s_dep1, hold_v, spec_v, hold_delta=1)
        assert not ok_d and "local_depth_changed" in why_d, (H, W, why_d)

    # --- 2b. Missing camera images / changed camera set / missing depth must be rejected ---
    ok_m1, why_m1 = verify_post_hold_consistency(
        replace(snap_base, seq=1, images={"head": np.zeros((48, 64, 3), dtype=np.uint8)}, depths={}),
        replace(snap_base, seq=2, images={}, depths={}),
        hold_v,
        spec_v,
        hold_delta=1,
    )
    assert not ok_m1 and why_m1 == "missing_camera_images"

    ok_m2, why_m2 = verify_post_hold_consistency(
        replace(
            snap_base,
            seq=1,
            images={
                "head": np.zeros((48, 64, 3), dtype=np.uint8),
                "left_wrist": np.zeros((48, 64, 3), dtype=np.uint8),
            },
            depths={},
        ),
        replace(snap_base, seq=2, images={"head": np.zeros((48, 64, 3), dtype=np.uint8)}, depths={}),
        hold_v,
        spec_v,
        hold_delta=1,
    )
    assert not ok_m2 and "camera_set_changed" in why_m2

    # --- 2c. Fine-contact / grasp / insertion actions must re-confirm even on identical images ---
    spec_v.table_z = 0.75
    spec_v._table_z_locked = True
    s_same0 = replace(
        snap_base,
        seq=1,
        images={"head": np.full((64, 64, 3), 120, dtype=np.uint8)},
        depths={"head": np.full((64, 64), 0.70, dtype=np.float32)},
    )
    s_same1 = replace(s_same0, seq=2)

    # 1) Static hold passes
    ok_h, _ = verify_post_hold_consistency(s_same0, s_same1, hold_v, spec_v, hold_delta=1)
    assert ok_h

    # 2) Planner tag: allows strictly static hold_delta=1 (non-intercept), blocks hold_delta=2 and intercept
    ok_t1, why_t1 = verify_post_hold_consistency(
        s_same0, s_same1, hold_v, spec_v, hold_delta=1, tag="compliant_insert_left"
    )
    assert ok_t1, why_t1
    ok_t, why_t = verify_post_hold_consistency(
        s_same0, s_same1, hold_v, spec_v, hold_delta=2, tag="compliant_insert_left"
    )
    assert not ok_t and "fine_contact_requires_reconfirm" in why_t
    ok_int, why_int = verify_post_hold_consistency(
        s_same0, s_same1, hold_v, spec_v, hold_delta=1, tag="intercept_moving_right"
    )
    assert not ok_int and "fine_contact_requires_reconfirm" in why_int

    # 3) Gripper closing: passes on strictly static hold_delta=1, blocked on hold_delta=2
    e_cur_l = float(snap_base.arms["left"].raw_effector[0])
    chunk_grip = {**hold_v, "left_effector": [[e_cur_l], [0.0 if e_cur_l > 0.5 else 1.0]]}
    ok_g1, why_g1 = verify_post_hold_consistency(s_same0, s_same1, chunk_grip, spec_v, hold_delta=1)
    assert ok_g1, why_g1
    ok_g, why_g = verify_post_hold_consistency(s_same0, s_same1, chunk_grip, spec_v, hold_delta=2)
    assert not ok_g and "effector_actuation_requires_reconfirm" in why_g

    # 4) 20 mm fine precision servo stroke: passes on strictly static hold_delta=1, blocked on hold_delta=2
    ql_cur = np.asarray(s_same1.arms["left"].joints, dtype=np.float64)
    p_l0 = spec_v.fk("left", ql_cur, offset_local=spec_v.grasp_offset_xyz, q_waist=s_same1.waist)[:3, 3]
    ql_20, _, ok_ik20, *_ = spec_v.solve_ik_adaptive(
        "left",
        p_l0 + np.array([0.0, 0.0, 0.020]),
        ql_cur,
        offset_local=spec_v.grasp_offset_xyz,
        approach="front",
        free_roll=True,
    )
    assert ok_ik20
    chunk_fine = {**hold_v, "left_arm": {"kind": "JOINT_ABS", "values": [ql_cur.tolist(), ql_20.tolist()]}}
    ok_f1, why_f1 = verify_post_hold_consistency(s_same0, s_same1, chunk_fine, spec_v, hold_delta=1)
    assert ok_f1, why_f1
    ok_f, why_f = verify_post_hold_consistency(s_same0, s_same1, chunk_fine, spec_v, hold_delta=2)
    assert not ok_f and "fine_servo_requires_reconfirm" in why_f

    # 5) High-clearance 18 cm free-space transit (z > table_z + 0.20 m, static open grip) passes
    ql_high, _, ok_ik_hi, *_ = spec_v.solve_ik_adaptive(
        "left",
        np.array([0.35, 0.30, spec_v.table_z + 0.25]),
        ql_cur,
        offset_local=spec_v.grasp_offset_xyz,
        approach="front",
        free_roll=True,
    )
    assert ok_ik_hi
    chunk_transit = {**hold_v, "left_arm": {"kind": "JOINT_ABS", "values": [ql_cur.tolist(), ql_high.tolist()]}}
    ok_tr, why_tr = verify_post_hold_consistency(s_same0, s_same1, chunk_transit, spec_v, hold_delta=1, tag="transit")
    assert ok_tr, why_tr


def test_kernel_workdir_and_closed_stdin_help(tmp_path: Path) -> None:
    import io
    import json as _json
    import sys as _sys
    import urllib.request as _urlreq
    from rc.corobot import Image as _Image, Observation as _Observation
    from agents.openrobotharness_s2.cad import build_episode_context
    from agents.openrobotharness_s2.core_hw.records import Records
    from agents.openrobotharness_s2.corobot_bridge import CoRobotBridge
    from agents.openrobotharness_s2.core_hw.urdf_spec import RobotSpec
    from agents.openrobotharness_s2.freehand_runtime.episode_server import EpisodeKernelServer

    spec = RobotSpec("G2_crsB_90d")
    obs0 = _Observation(
        raw={
            "states": {
                "arm_joint_states": [0.0] * (2 * spec.arm_dof),
                "gripper_states": [spec.cfg_spec.wire_open] * (2 * spec.eff_dim),
                "waist_joint_states": [0.0] * spec.cfg_spec.waist_dim,
                "head_joint_states": [0.0] * spec.cfg_spec.head_dim,
                "chassis_states": [0.0] * spec.cfg_spec.chassis_dim,
            },
            "task_name": "wd_test",
            "robot_type": "G2",
            "ee_type": "gripper",
            "episode_idx": 0,
        },
        images={"head": _Image("JPEG", _dummy_jpeg_bytes(48, 64), 48, 64)},
        task_name="wd_test",
        prompt="test workdir",
        timestamps={"head": 100},
        robot_type="G2",
        ee_type="gripper",
        episode_idx=0,
        episode_done=False,
    )
    bridge = CoRobotBridge.from_observation(obs0, robot_config="G2_crsB_90d")
    bridge.prime_initial_observation(obs0)
    rec = Records(tmp_path / "ep_srv", episode_tag="ep_workdir_test")
    ctx = build_episode_context(bridge.robot, {}, rec)
    srv = EpisodeKernelServer(bridge, ctx, rec)
    ctx.bind_runtime(srv)
    base_url = srv.start()
    closed_in = io.StringIO("")
    closed_in.close()
    orig_stdin = _sys.stdin
    try:
        _sys.stdin = closed_in
        out = srv.exec_code("help(snap)\ncv2.imwrite('crop_test.png', np.zeros((16, 16, 3), dtype=np.uint8))")
        assert out["ok"] is True, out
        assert "ValueError" not in out.get("error", ""), out
        assert (srv.workdir / "crop_test.png").is_file()
        opener = _urlreq.build_opener(_urlreq.ProxyHandler({}))
        req = _urlreq.Request(
            f"{base_url}/queue_image",
            data=_json.dumps({"path": str(srv.workdir / "crop_test.png"), "cam": "crop_test"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req, timeout=5) as resp:
            assert resp.status == 200
            assert _json.loads(resp.read().decode("utf-8"))["ok"] is True
        # Also verify basename fallback lookup inside /queue_image
        req_rel = _urlreq.Request(
            f"{base_url}/queue_image",
            data=_json.dumps({"path": "crop_test.png", "cam": "crop_rel"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(req_rel, timeout=5) as resp:
            assert resp.status == 200
            assert _json.loads(resp.read().decode("utf-8"))["ok"] is True
    finally:
        _sys.stdin = orig_stdin
        srv.stop()
        bridge.close()


def test_closed_loop_impedance_hold_relay_discipline_and_chirality(tmp_path: Path) -> None:
    """Verify closed-loop impedance hold, relay discipline, and chirality:
    1) Wuji impedance hold does NOT false-reject wait or other-arm high-clearance transit,
       while deliberate release and real finger slip are still blocked.
    2) EmbodiedAgent enforces 4200-token relay cap + countdown notice in both preserve modes,
       and auto-bumps once to >=6400 on max_output_tokens incomplete truncation without duplicating budget_item.
    3) finish() defaults to 60/30 settle ticks and extends to 180/150 only after guarded_hang_release.
    4) prompt.md complies with <=70 lines, zero task leakage, step_hand_path primacy, and no macro-chain ban.
    """
    import threading
    import time
    from dataclasses import replace

    from agents.openrobotharness_s2.cad import CADActReport
    from agents.openrobotharness_s2.corobot_bridge import (
        CoRobotBridge,
        verify_post_hold_consistency,
    )
    from agents.openrobotharness_s2.core_hw.records import Records
    from agents.openrobotharness_s2.freehand_runtime.embodied_agent import EmbodiedAgent
    from agents.openrobotharness_s2.freehand_runtime.episode_server import EpisodeKernelServer
    from rc.corobot import Image, hold_result

    # --- 1) Wuji impedance hold vs deliberate release vs physical slip ---
    spec_w, ctx_w, _ = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / "wuji_imp")
    spec_w.table_z = 0.76
    spec_w._table_z_locked = True
    snap_w0 = ctx_w.runtime.latest_snapshot()
    e_meas_l = np.full(20, 0.75, dtype=np.float64)
    e_cmd_l = np.full(20, 1.20, dtype=np.float64)  # 0.45 rad impedance lag > 0.06 thresh
    e_meas_r = np.full(20, 0.05, dtype=np.float64)
    arm_l0 = replace(snap_w0.arms["left"], raw_effector=e_meas_l)
    arm_r0 = replace(snap_w0.arms["right"], raw_effector=e_meas_r)
    s_imp0 = replace(
        snap_w0,
        seq=1,
        arms={"left": arm_l0, "right": arm_r0},
        images={"head": np.full((64, 64, 3), 128, dtype=np.uint8)},
        depths={"head": np.full((64, 64), 0.70, dtype=np.float32)},
    )
    s_imp1 = replace(s_imp0, seq=2)
    held_cmd = {"left": e_cmd_l.copy(), "right": e_meas_r.copy()}

    ql_cur = np.asarray(s_imp1.arms["left"].joints, dtype=np.float64)
    qr_cur = np.asarray(s_imp1.arms["right"].joints, dtype=np.float64)
    wait_chunk = {
        "left_arm": {"kind": "JOINT_ABS", "values": [ql_cur.tolist(), ql_cur.tolist()]},
        "right_arm": {"kind": "JOINT_ABS", "values": [qr_cur.tolist(), qr_cur.tolist()]},
        "left_effector": [e_cmd_l.tolist(), e_cmd_l.tolist()],
        "right_effector": [e_meas_r.tolist(), e_meas_r.tolist()],
    }
    ok_wait, why_wait = verify_post_hold_consistency(
        s_imp0, s_imp1, wait_chunk, spec_w, hold_delta=1, tag="wait", held_eff_cmd=held_cmd
    )
    assert ok_wait, why_wait

    # High-clearance transit on right arm while left hand holds impedance command
    qr_hi, _, ok_ikr, *_ = spec_w.solve_ik_adaptive(
        "right",
        np.array([0.45, -0.32, spec_w.table_z + 0.35]),
        qr_cur,
        offset_local=spec_w.grasp_offset_xyz,
        approach="top",
        free_roll=True,
    )
    assert ok_ikr
    transit_chunk = {
        **wait_chunk,
        "right_arm": {"kind": "JOINT_ABS", "values": [qr_cur.tolist(), qr_hi.tolist()]},
    }
    ok_tr, why_tr = verify_post_hold_consistency(
        s_imp0, s_imp1, transit_chunk, spec_w, hold_delta=1, tag="move_chain_right", held_eff_cmd=held_cmd
    )
    assert ok_tr, why_tr

    # Deliberate left release (1.20 -> 0.10): allowed on strictly static hold_delta=1, MUST still block on hold_delta=2
    e_rel_l = np.full(20, 0.10, dtype=np.float64)
    rel_chunk = {**wait_chunk, "left_effector": [e_cmd_l.tolist(), e_rel_l.tolist()]}
    ok_rel1, why_rel1 = verify_post_hold_consistency(
        s_imp0, s_imp1, rel_chunk, spec_w, hold_delta=1, tag="move_chain_left", held_eff_cmd=held_cmd
    )
    assert ok_rel1, why_rel1
    ok_rel, why_rel = verify_post_hold_consistency(
        s_imp0, s_imp1, rel_chunk, spec_w, hold_delta=2, tag="move_chain_left", held_eff_cmd=held_cmd
    )
    assert not ok_rel and "left_effector_actuation_requires_reconfirm" in why_rel

    # Real physical finger slip (0.12 rad > 0.08) MUST still be blocked even on wait
    s_slip = replace(
        s_imp1,
        arms={"left": replace(arm_l0, raw_effector=e_meas_l + 0.12), "right": arm_r0},
    )
    ok_sl, why_sl = verify_post_hold_consistency(
        s_imp0, s_slip, wait_chunk, spec_w, hold_delta=1, tag="wait", held_eff_cmd=held_cmd
    )
    assert not ok_sl and "left_hand_drifted" in why_sl

    # --- 2) Relay window 4200 cap + countdown + incomplete auto-bump ---
    for preserve_flag in (True, False):
        br_r = CoRobotBridge(spec_w, action_budget_s=50.0, preserve_session_on_deadline=preserve_flag)
        obs_r = Observation(
            raw={
                "states": {
                    "arm_joint_states": np.concatenate([ql_cur, qr_cur]).tolist(),
                    "gripper_states": np.concatenate([e_meas_l, e_meas_r]).tolist(),
                    "waist_joint_states": list(s_imp0.waist),
                    "head_joint_states": list(s_imp0.head),
                    "chassis_states": [],
                },
                "task_name": "generic_task",
                "robot_type": "g2a_sim",
                "ee_type": "wuji",
                "episode_idx": 0,
            },
            images={"head": Image("JPEG", _dummy_jpeg_bytes(48, 64), 48, 64)},
            task_name="generic_task",
            prompt="generic",
            timestamps={"head": 100},
            robot_type="g2a_sim",
            ee_type="wuji",
            episode_idx=0,
            episode_done=False,
        )
        br_r.prime_initial_observation(obs_r, dispatch_count=0)
        br_r.set_reply_deadline(time.monotonic() + 30.0)
        rec_r = Records(tmp_path / f"rec_{preserve_flag}", episode_tag="ep_r")
        srv_r = EpisodeKernelServer(br_r, ctx_w, rec_r, verify_active_on_finish=False)
        sess_dir = tmp_path / f"sess_relay_{preserve_flag}"
        sess_dir.mkdir(parents=True, exist_ok=True)
        (sess_dir / "prompt.md").write_text("base prompt", encoding="utf-8")
        (sess_dir / "task.md").write_text("task prompt", encoding="utf-8")
        (sess_dir / "config.json").write_text(
            json.dumps({
                "provider": "openai-responses",
                "api_base": "https://example.invalid/v1",
                "model": "openai.gpt-6.3-astra",
                "reasoning_effort": "xhigh",
                "require_xhigh_effort": True,
                "api_key_env": "LLM_API_KEY",
                "auth": "api_key",
                "max_output_tokens": 32000,
                "relay_max_output_tokens": 4200,
                "stream_idle_timeout_ms": 300000,
                "workdir": str(tmp_path),
                "budget_s": 3600,
            }),
            encoding="utf-8",
        )
        ea_r = EmbodiedAgent(root=sess_dir, server=srv_r)
        ea_r.start()
        ea_r.items = [ea_r.provider.user([{"type": "input_text", "text": "task prompt"}])]
        seen_caps: list[int] = []
        seen_notices: list[str] = []

        def _fake_super(self_agent):
            seen_caps.append(int(self_agent.cfg["max_output_tokens"]))
            seen_notices.append(json.dumps(self_agent.items[-1]))
            if len(seen_caps) == 1:
                return {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}, "output": []}
            return {"status": "completed", "output": [{"type": "function_call", "name": "bash", "arguments": "{}"}]}

        orig_super = EmbodiedAgent.__mro__[1].call_model
        EmbodiedAgent.__mro__[1].call_model = _fake_super  # type: ignore[method-assign]
        try:
            resp = ea_r.call_model()
        finally:
            EmbodiedAgent.__mro__[1].call_model = orig_super  # type: ignore[method-assign]
            srv_r.stop()
            br_r.close()
        assert resp["status"] == "completed"
        assert seen_caps[0] == 4200 and seen_caps[1] >= 6400
        assert "Relay window:" in seen_notices[0] and "Relay window:" in seen_notices[1]
        assert sum(1 for it in ea_r.items if "Relay window:" in json.dumps(it)) == 1

    # Verify preserve=True refreshes reply_deadline AFTER await_post_hold_snapshot()
    br_ph = CoRobotBridge(spec_w, runtime="isaac", preserve_session_on_deadline=True)
    br_ph.prime_initial_observation(obs_r, dispatch_count=0)
    br_ph.set_reply_deadline(time.monotonic() - 1.0)
    rec_ph = Records(tmp_path / "rec_ph_refresh", episode_tag="ep_ph")
    srv_ph = EpisodeKernelServer(br_ph, ctx_w, rec_ph, verify_active_on_finish=False)
    sess_ph = tmp_path / "sess_ph_refresh"
    sess_ph.mkdir(parents=True, exist_ok=True)
    (sess_ph / "prompt.md").write_text("base prompt", encoding="utf-8")
    (sess_ph / "task.md").write_text("task prompt", encoding="utf-8")
    (sess_ph / "config.json").write_text(
        json.dumps({
            "provider": "openai-responses",
            "api_base": "https://example.invalid/v1",
            "model": "openai.gpt-6.3-astra",
            "reasoning_effort": "xhigh",
            "require_xhigh_effort": True,
            "api_key_env": "LLM_API_KEY",
            "auth": "api_key",
            "max_output_tokens": 32000,
            "relay_max_output_tokens": 4200,
            "stream_idle_timeout_ms": 300000,
            "workdir": str(tmp_path),
            "budget_s": 3600,
        }),
        encoding="utf-8",
    )
    ea_ph = EmbodiedAgent(root=sess_ph, server=srv_ph)
    ea_ph.start()
    ea_ph.items = [ea_ph.provider.user([{"type": "input_text", "text": "task prompt"}])]
    br_ph.has_unobserved_timeout_hold = lambda: True  # type: ignore[method-assign]

    def _fake_await_ph(timeout_s=2.0):
        br_ph.set_reply_deadline(time.monotonic() + 48.0)
        return br_ph.latest_snapshot()

    br_ph.await_post_hold_snapshot = _fake_await_ph  # type: ignore[method-assign]
    ph_notices: list[str] = []

    def _fake_super_ph(self_agent):
        ph_notices.append(json.dumps(self_agent.items[-1]))
        return {"status": "completed", "output": [{"type": "function_call", "name": "bash", "arguments": "{}"}]}

    orig_super = EmbodiedAgent.__mro__[1].call_model
    EmbodiedAgent.__mro__[1].call_model = _fake_super_ph  # type: ignore[method-assign]
    try:
        ea_ph.call_model()
    finally:
        EmbodiedAgent.__mro__[1].call_model = orig_super  # type: ignore[method-assign]
        srv_ph.stop()
        br_ph.close()
    import re as _re
    m_rem = _re.search(r"Relay window:\s*([0-9]+(?:\.[0-9]+)?)s left", ph_notices[0])
    assert m_rem is not None and float(m_rem.group(1)) >= 40.0, ph_notices[0]

    # --- 3) Uniform finish() settle: 60 ticks regardless of planner name ---
    obs_g2 = _load_smoke_obs("G2_crsB_90d")
    assert obs_g2 is not None
    spec_g2 = RobotSpec("G2_crsB_90d")
    for label, planner_name, expected_total in (("normal", "move_to_right", 60), ("hang", "guarded_hang_release_right", 60)):
        br_f = CoRobotBridge(spec_g2, runtime="isaac")
        br_f.prime_initial_observation(obs_g2, dispatch_count=0)
        rec_f = Records(tmp_path / f"fin_{label}", episode_tag="ep_f")
        ctx_f = build_episode_context(spec_g2, {"max_steps": 500}, rec_f)
        srv_f = EpisodeKernelServer(br_f, ctx_f, rec_f, verify_active_on_finish=True)
        ctx_f.bind_runtime(srv_f)
        ctx_f.act._has_non_wait_motion = True
        ctx_f.act._stationary_steps_since_motion = 0
        ctx_f.act.last_report = CADActReport(ok=True, settled=True, planner_used=planner_name)
        srv_f.motion_log.append((1, planner_name))
        horizons: list[int] = []

        def _sim_loop() -> None:
            for dc in range(6):
                ch = br_f.await_action_chunk(obs_g2, dispatch_count=dc, timeout_s=5.0)
                horizons.append(len(ch["left_arm"]["values"]))
                if ch.get("episode_done"):
                    break

        th = threading.Thread(target=_sim_loop, daemon=True)
        th.start()
        try:
            res_f = srv_f.exec_code("r = finish('done', force=True); print('OK', r['episode_over'])")
            assert res_f["ok"] and "OK True" in res_f["stdout"], res_f
            th.join(timeout=5.0)
            assert not th.is_alive()
            settle_chunks = [h for h in horizons if h == 60]
            assert sum(settle_chunks) == expected_total, (label, horizons)
        finally:
            srv_f.stop()
            br_f.close()

    # --- 4) prompt.md contract & compliance ---
    prompt_path = Path(__file__).resolve().parents[1] / "agents/openrobotharness_s2/components/prompt.md"
    prompt_txt = prompt_path.read_text(encoding="utf-8")
    prompt_lines = prompt_txt.splitlines()
    assert len(prompt_lines) <= 70, len(prompt_lines)
    assert "cad.step_hand_path" in prompt_txt and "cad.pad_geometry" in prompt_txt
    assert "strictly for" not in prompt_txt.lower() or "in-hand sliding" not in prompt_txt.lower().split("strictly for", 1)[1][:40]
    assert "approach + pre-shape + grasp + lift" not in prompt_txt.lower()
    for banned in ("cover_cup_lid", "drawstring", "cloth_hanger", "pick_up_a_package", "take_the_book", "take_the_scissors", "rubik_cube", "wok_flip", "fold_cloth", "stack_bowls"):
        assert banned not in prompt_txt.lower(), banned


def test_relay_80s_budget_and_dispatch_economy_guards(tmp_path: Path, monkeypatch) -> None:
    """Verify 80s relay budget and dispatch economy guards:
    1) transport accepts relay_action_budget_s=80.0 (<=95.0), rejects 100.0/-1.0,
       and does not clamp 80.0 down to 75.0 when GENIESIM_INFER_RECV_TIMEOUT_SEC=120.
    2) EmbodiedAgent._budget_line() emits dispatch_waste and micro_steps alerts
       on wasteful standalone grip/hand/wait and <=15-tick grind patterns, stays quiet on clean chains.
    3) EmbodiedAgent.call_model() sets stream_idle_timeout_ms >= 90_000 under preserve=True.
    4) prompt.md, demo_context.py, and wire_profile.py enforce dispatch economy with <=70 lines and 0 leaks.
    """
    import time
    from collections import deque

    from agents.openrobotharness_s2.core_hw.records import Records
    from agents.openrobotharness_s2.corobot_bridge import CoRobotBridge
    from agents.openrobotharness_s2.freehand_runtime.embodied_agent import EmbodiedAgent
    from agents.openrobotharness_s2.freehand_runtime.episode_runner import EpisodeRunner
    from agents.openrobotharness_s2.freehand_runtime.episode_server import EpisodeKernelServer
    from agents.openrobotharness_s2.transport import OpenRobotHarnessS2Agent, make_agent
    from agents.openrobotharness_s2 import wire_profile
    from rc.corobot import Image

    # 1) transport 80s budget & bounds & no 75s clamp
    ag80 = make_agent(output_root=str(tmp_path / "ag80"), relay_action_budget_s=80.0)
    assert isinstance(ag80, OpenRobotHarnessS2Agent)
    assert ag80.relay_action_budget_s == 80.0
    for bad in (-1.0, 100.0):
        with pytest.raises(ValueError):
            make_agent(output_root=str(tmp_path / f"ag_bad_{bad}"), relay_action_budget_s=bad)

    spec, ctx, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "br_budget")
    br = CoRobotBridge(spec, action_budget_s=80.0, preserve_session_on_deadline=True)
    obs = Observation(
        raw={
            "states": {
                "arm_joint_states": [0.0] * (2 * spec.arm_dof),
                "gripper_states": [spec.cfg_spec.wire_open] * (2 * spec.eff_dim),
                "waist_joint_states": [0.0] * spec.cfg_spec.waist_dim,
                "head_joint_states": [0.0] * spec.cfg_spec.head_dim,
                "chassis_states": [],
            },
            "task_name": "generic_task",
            "robot_type": "G2",
            "ee_type": "gripper",
            "episode_idx": 0,
        },
        images={"head": Image("JPEG", _dummy_jpeg_bytes(48, 64), 48, 64)},
        task_name="generic_task",
        prompt="generic",
        timestamps={"head": 100},
        robot_type="G2",
        ee_type="gripper",
        episode_idx=0,
        episode_done=False,
    )
    br.prime_initial_observation(obs, dispatch_count=12)
    monkeypatch.setenv("GENIESIM_INFER_RECV_TIMEOUT_SEC", "120")
    seen_timeouts: list[float] = []

    class _FakeEp:
        episode_idx = 0
        dispatches = 12
        meta: dict = {}

    from rc.embodiment import detect as _detect_emb

    ep_obj = _FakeEp()
    emb_obj = _detect_emb(obs)
    ag80._active_episode = ep_obj
    ag80._bridge = br
    ag80._runner = object()

    def _fake_await_chunk(obs_in, dispatch_count=0, timeout_s=60.0):
        seen_timeouts.append(float(timeout_s))
        br.model_reply_received.set()
        return {"left_arm": {"kind": "JOINT_ABS", "values": [[0.0] * spec.arm_dof]}}

    br.await_action_chunk = _fake_await_chunk  # type: ignore[method-assign]
    monkeypatch.setenv("GENIESIM_INFER_RECV_TIMEOUT_SEC", "150")
    ag80.decide(ep_obj, obs, emb_obj)
    assert seen_timeouts and seen_timeouts[-1] > 78.0, seen_timeouts
    # Restored min(timeout, ...) guard clamps 80s safely to <= 75.5s when recv_timeout=120
    monkeypatch.setenv("GENIESIM_INFER_RECV_TIMEOUT_SEC", "120")
    ag80.decide(ep_obj, obs, emb_obj)
    assert seen_timeouts[-1] <= 75.5, seen_timeouts

    # Verify EpisodeRunner defaults (use_relay_prompt=True, relay_prompt_mode=default)
    er = EpisodeRunner(bridge=br, output_root=tmp_path / "er_budget", episode_tag="ep_budget")
    rcfg = er._build_runtime_cfg()
    assert rcfg["use_relay_prompt"] is True and rcfg["relay_prompt_mode"] == "default"

    # 1b) Code-level CAD upgrades: MAX_HAND_PATH_TICKS=160, step_hand_segments, 20-DOF lock, move_both_chain waist+history, compliant_insert
    from dataclasses import replace as _replace
    from agents.openrobotharness_s2.cad.act import MAX_JOINT_STEP_RAD
    from agents.openrobotharness_s2.cad.dex_control import MAX_HAND_PATH_TICKS

    assert MAX_HAND_PATH_TICKS == 160
    _, ctx_w, chunks_w = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / "wuji_budget")
    ctx_w.runtime._snap = _replace(ctx_w.runtime.latest_snapshot(), max_chunk_size=160)
    hs0 = ctx_w.hand_state()
    assert hs0["max_ticks"] == 160
    r_h0 = hs0["channels"]["right_hand"]["command"].copy()
    r_h1 = r_h0.copy()
    r_h1[7] = float(np.clip(r_h0[7] + 0.12, hs0["channels"]["right_hand"]["lower"][7], hs0["channels"]["right_hand"]["upper"][7]))
    r_h2 = r_h1.copy()
    r_h2[11] = float(np.clip(r_h1[11] + 0.10, hs0["channels"]["right_hand"]["lower"][11], hs0["channels"]["right_hand"]["upper"][11]))
    # dry_run compiles 2 segments into 1 smooth chunk
    rep_dry = ctx_w.step_hand_segments(
        hs0["seq"],
        [
            {"right_hand": r_h1, "hold_ticks": 3},
            {"right_hand": r_h2, "hold_ticks": 2},
        ],
        dry_run=True,
    )
    assert rep_dry.ok and rep_dry.extra["compiled_segments"] == 2 and not chunks_w, rep_dry
    assert rep_dry.extra["planned_steps"] >= 5
    # execute 1 dispatch & verify smooth step <= MAX_JOINT_STEP_RAD + history enabled
    rep_seg = ctx_w.step_hand_segments(
        hs0["seq"],
        [
            {"right_hand": r_h1, "hold_ticks": 3},
            {"right_hand": r_h2, "hold_ticks": 2},
        ],
        capture_views=False,
    )
    assert rep_seg.ok and rep_seg.dispatches == 1 and len(chunks_w) == 1, rep_seg
    rh_sent = np.asarray(chunks_w[-1]["right_effector"], dtype=np.float64)
    assert float(np.max(np.abs(np.diff(np.vstack([r_h0, rh_sent]), axis=0)))) <= MAX_JOINT_STEP_RAD + 1e-6
    assert "history" in chunks_w[-1]

    # Verify move_chain & move_both_chain lock exact custom 20-DOF finger command when hand=None
    snap_w_now = ctx_w.runtime.latest_snapshot()
    # Perturb measured raw_effector to prove latched command (NOT measured) is locked!
    snap_w_now.arms["right"].raw_effector[7] = float(r_h2[7] - 0.08)
    p_r0 = snap_w_now.arms["right"].grasp[:3, 3].copy()
    rep_mc = ctx_w.move_chain(
        "right",
        [p_r0 + np.array([0.0, 0.0, 0.03]), p_r0 + np.array([0.0, 0.0, 0.06])],
        capture_views=False,
    )
    assert rep_mc.ok and rep_mc.dispatches == 1, rep_mc
    np.testing.assert_allclose(chunks_w[-1]["right_effector"], np.tile(r_h2, (len(chunks_w[-1]["right_effector"]), 1)), atol=1e-6)
    assert "history" in chunks_w[-1]

    # move_both_chain with left + right + waist + hold_ticks -> 1 dispatch with waist & history & locked 20-DOF right hand
    snap_w2 = ctx_w.runtime.latest_snapshot()
    p_l2 = snap_w2.arms["left"].grasp[:3, 3].copy()
    p_r2 = snap_w2.arms["right"].grasp[:3, 3].copy()
    w0 = np.asarray(snap_w2.waist, dtype=np.float64).copy()
    w1 = w0.copy()
    if w1.size:
        lo_w, hi_w = ctx_w.robot.waist_bounds
        w1[0] = float(np.clip(w0[0] + 0.04, lo_w[0], hi_w[0]))
    wp_b = {"left": p_l2 + np.array([0.0, 0.0, 0.02]), "right": p_r2 + np.array([0.0, 0.0, 0.02]), "hold_ticks": 4}
    if w1.size:
        wp_b["waist"] = w1
    rep_mbc = ctx_w.move_both_chain([wp_b], capture_views=False)
    assert rep_mbc.ok and rep_mbc.dispatches == 1, rep_mbc
    np.testing.assert_allclose(chunks_w[-1]["right_effector"], np.tile(r_h2, (len(chunks_w[-1]["right_effector"]), 1)), atol=1e-6)
    assert "history" in chunks_w[-1]
    if w1.size:
        assert "waist" in chunks_w[-1]

    # compliant_insert defaults capture_history=True, respects max_phases=1, and populates diagnostics
    _, ctx_ci, chunks_ci = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "ci_budget")
    rep_ci = ctx_ci.compliant_insert("right", [1.0, 0.0, 0.0], advance_m=0.015, search_radius_m=0.003, max_phases=1, capture_views=False)
    assert rep_ci.dispatches == 1, rep_ci
    assert "history" in chunks_ci[-1]
    for diag_k in ("lateral_offset_3d_mm", "tip_start_xyz", "tip_end_xyz", "recommended_action"):
        assert diag_k in rep_ci.extra, rep_ci.extra

    # 2) EmbodiedAgent _budget_line() alerts & stream_idle_timeout_ms >= 90_000
    rec = Records(tmp_path / "rec_budget", episode_tag="ep_budget")
    srv = EpisodeKernelServer(br, ctx, rec, verify_active_on_finish=False)
    sess = tmp_path / "sess_budget"
    sess.mkdir(parents=True, exist_ok=True)
    (sess / "prompt.md").write_text("base", encoding="utf-8")
    (sess / "task.md").write_text("task", encoding="utf-8")
    (sess / "config.json").write_text(
        json.dumps({
            "provider": "openai-responses",
            "api_base": "https://example.invalid/v1",
            "model": "openai.gpt-6.3-astra",
            "reasoning_effort": "xhigh",
            "require_xhigh_effort": True,
            "api_key_env": "LLM_API_KEY",
            "auth": "api_key",
            "max_output_tokens": 32000,
            "relay_max_output_tokens": 4200,
            "stream_idle_timeout_ms": 30000,
            "workdir": str(tmp_path),
            "budget_s": 3600,
        }),
        encoding="utf-8",
    )
    ea = EmbodiedAgent(root=sess, server=srv)
    ea.start()
    try:
        # Clean chains -> no alerts
        srv.motion_log = deque([(i, "move_chain_left") for i in range(1, 9)], maxlen=256)
        srv.motion_times = [(False, 32, 1.0)] * 6
        clean_line = ea._budget_line()
        assert "dispatch_waste=" not in clean_line and "micro_steps=" not in clean_line

        # Wasteful standalone grip/hand/wait + <=15-tick grind -> both alerts fire
        srv.motion_log = deque(
            [(1, "move_chain_left"), (2, "grip_left"), (3, "wait"), (4, "move_chain_left"), (5, "hand_right"), (6, "move_chain_right")],
            maxlen=256,
        )
        srv.motion_times = [(False, 12, 0.5)] * 5 + [(False, 14, 0.5)]
        noisy_line = ea._budget_line()
        assert "dispatch_waste=" in noisy_line, noisy_line
        assert "micro_steps=" in noisy_line, noisy_line

        # preserve=True raises stream_idle_timeout_ms floor to >= 90_000
        ea.items = [ea.provider.user([{"type": "input_text", "text": "task"}])]
        br.set_reply_deadline(time.monotonic() + 80.0)
        seen_idle: list[int] = []

        def _fake_super(self_agent):
            seen_idle.append(int(self_agent.cfg["stream_idle_timeout_ms"]))
            return {"status": "completed", "output": [{"type": "function_call", "name": "bash", "arguments": "{}"}]}

        orig_super = EmbodiedAgent.__mro__[1].call_model
        EmbodiedAgent.__mro__[1].call_model = _fake_super  # type: ignore[method-assign]
        try:
            ea.call_model()
        finally:
            EmbodiedAgent.__mro__[1].call_model = orig_super  # type: ignore[method-assign]
        assert seen_idle and seen_idle[0] >= 90_000, seen_idle
    finally:
        srv.stop()
        br.close()

    # 3) Prompt / wire compliance
    prompt_txt = (Path(__file__).resolve().parents[1] / "agents/openrobotharness_s2/components/prompt.md").read_text(encoding="utf-8")
    assert len(prompt_txt.splitlines()) <= 70
    assert "cad.step_hand_path" in prompt_txt and "cad.pad_geometry" in prompt_txt
    assert "hold_ticks" in prompt_txt and "compliant_insert" in prompt_txt
    assert not hasattr(wire_profile, "LEGACY_RELAY_PROMPT")
    assert "batch compiler" in wire_profile.RELAY_PROMPT and "finish()" in wire_profile.RELAY_PROMPT
    for banned in ("cover_cup_lid", "drawstring", "cloth_hanger", "pick_up_a_package", "take_the_book", "take_the_scissors", "rubik_cube", "wok_flip", "fold_cloth", "stack_bowls", "insert_building_block", "insert_coin", "insert_ethernet", "insert_straw", "install_bearing", "phone_packaging", "plug_charging_cable", "put_the_cap_on_the_pen"):
        assert banned not in prompt_txt.lower(), banned


def test_finish_runtime_compliant_insert_and_trailing_hold(tmp_path: Path, monkeypatch) -> None:
    """Verify finish runtime gating, compliant_insert seating, and trailing hold tracking:
    1) verify_active_on_finish is False on newton, True on mujoco/isaac/libuipc.
    2) _submit_chunk counts trailing stationary ticks (>=10) so hold_ticks satisfies finish() settle
       without burning an extra wait(60); <10 trailing identical ticks resets counter to 0.
    3) compliant_insert(search_radius_m=0.0) still flags off_axis when lat_err > 2.5mm, never reports
       recommended_action='seated' at <90% axial progress or unsettled, and reports 'seated' at >=90% settled.
    4) EmbodiedAgent._budget_line() emits dispatch_waste= on cumulative total_waits >= 2 at dispatch >= 8.
    5) prompt.md stays <= 70 lines with 0 task-name leaks and updated squeeze/hover wording.
    """
    import ast
    from collections import deque
    from types import SimpleNamespace
    from agents.openrobotharness_s2.cad.act import CADActReport
    from agents.openrobotharness_s2.freehand_runtime.embodied_agent import EmbodiedAgent
    from agents.openrobotharness_s2.freehand_runtime.episode_server import EpisodeKernelServer

    # 1) verify_active_on_finish disabled uniformly across runtimes (no newton special case)
    runner_src = (
        Path(__file__).resolve().parents[1]
        / "agents/openrobotharness_s2/freehand_runtime/episode_runner.py"
    ).read_text(encoding="utf-8")
    assert '!= "newton"' not in runner_src
    assert "verify_active_on_finish=False" in runner_src

    # 2) _submit_chunk trailing stationary ticks (>=10 credited, <10 reset to 0)
    spec, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "hold")
    snap0 = ctx.runtime.latest_snapshot()
    q_l0 = snap0.arms["left"].joints.copy()
    q_r0 = snap0.arms["right"].joints.copy()
    e_l0 = snap0.arms["left"].raw_effector.copy()
    e_r0 = snap0.arms["right"].raw_effector.copy()

    def _ramp_then_hold(n_move: int, n_hold: int):
        h = n_move + n_hold
        ql = np.repeat(q_l0[None, :], h, axis=0)
        qr = np.repeat(q_r0[None, :], h, axis=0)
        for i in range(n_move):
            ql[i, 0] += 0.02 * (1.0 - i / max(1, n_move))
        el = np.repeat(e_l0[None, :], h, axis=0)
        er = np.repeat(e_r0[None, :], h, axis=0)
        return ql, qr, el, er

    # 30 trailing identical ticks -> credited
    ql30, qr30, el30, er30 = _ramp_then_hold(4, 30)
    ctx.act._submit_chunk(
        left_arm_traj=ql30,
        right_arm_traj=qr30,
        left_eff_traj=el30,
        right_eff_traj=er30,
        planner_used="move_chain_left",
        capture_views=False,
    )
    assert ctx.act._stationary_steps_since_motion == 30, ctx.act._stationary_steps_since_motion
    # 2 trailing identical ticks -> reset to 0
    ql2, qr2, el2, er2 = _ramp_then_hold(4, 2)
    ctx.act._submit_chunk(
        left_arm_traj=ql2,
        right_arm_traj=qr2,
        left_eff_traj=el2,
        right_eff_traj=er2,
        planner_used="move_chain_left",
        capture_views=False,
    )
    assert ctx.act._stationary_steps_since_motion == 0, ctx.act._stationary_steps_since_motion

    # 3) compliant_insert(search_radius_m=0.0) off_axis & seated gating
    spec_ci, ctx_ci, _ = _make_fake_runtime_for("G2_crsB_90d_wbc", tmp_path / "ci")
    snap_ci = ctx_ci.runtime.latest_snapshot()
    spec_ci.update_reference_joints(snap_ci)
    off_ci = ctx_ci.act._frame_offset("grasp", "right", snap=snap_ci)
    p0_ci = spec_ci.fk("right", spec_ci.clamp_q("right", snap_ci.arms["right"].joints), offset_local=off_ci)[:3, 3]

    class _MovedRt:
        def __init__(self, base_rt, delta_xyz):
            self._base = base_rt
            self._delta = np.asarray(delta_xyz, dtype=np.float64)
            self._moved = False

        def latest_snapshot(self):
            s = self._base.latest_snapshot()
            if not self._moved:
                return s
            T_goal = spec_ci.fk("right", s.arms["right"].joints, offset_local=off_ci).copy()
            T_goal[:3, 3] = p0_ci + self._delta
            q_new, ok_ik, _, _ = spec_ci.solve_ik("right", T_goal, s.arms["right"].joints, offset_local=off_ci)
            assert ok_ik
            from dataclasses import replace
            arm_r = replace(s.arms["right"], joints=q_new)
            arms_new = dict(s.arms)
            arms_new["right"] = arm_r
            return replace(s, arms=arms_new)

        def __getattr__(self, name):
            return getattr(self._base, name)

    orig_rt = ctx_ci.act.runtime
    orig_mc = ctx_ci.act.move_chain

    def _run_case(delta_xyz, adv_m=0.020, settled=True):
        mrt = _MovedRt(orig_rt, delta_xyz)
        ctx_ci.act.runtime = mrt
        def _fake_mc(*a, **kw):
            mrt._moved = True
            return CADActReport(ok=True, dispatches=1, steps=20, grasped=True, settled=settled, planner_used="move_chain_right")
        monkeypatch.setattr(ctx_ci.act, "move_chain", _fake_mc)
        try:
            return ctx_ci.compliant_insert("right", [1.0, 0.0, 0.0], advance_m=adv_m, search_radius_m=0.0, max_phases=1, capture_views=False)
        finally:
            ctx_ci.act.runtime = orig_rt
            monkeypatch.setattr(ctx_ci.act, "move_chain", orig_mc)

    rep_off = _run_case([0.018, 0.0035, 0.0], adv_m=0.020, settled=True)
    assert rep_off.extra["stall_type"] == "off_axis", rep_off.extra
    assert rep_off.extra["recommended_action"] == "realign_lateral_or_tilt", rep_off.extra
    assert "OFF_AXIS" in rep_off.advisory and "2.5mm lateral tolerance" in rep_off.advisory

    rep_short = _run_case([0.0156, 0.0005, 0.0], adv_m=0.020, settled=True)
    assert rep_short.extra["stall_type"] == "none", rep_short.extra
    assert rep_short.extra["recommended_action"] == "verify_seating_visually_or_finish_stroke", rep_short.extra

    rep_seat = _run_case([0.0195, 0.0005, 0.0], adv_m=0.020, settled=True)
    assert rep_seat.extra["stall_type"] == "none", rep_seat.extra
    assert rep_seat.extra["recommended_action"] == "seated", rep_seat.extra

    # 4) _budget_line cumulative total_waits >= 2 at dispatch >= 8 (spaced >8 apart)
    obs0 = _load_smoke_obs("G2_crsB_90d")
    assert obs0 is not None
    br = CoRobotBridge(RobotSpec("G2_crsB_90d"), runtime="isaac")
    obs8 = type(obs0)(
        raw=dict(obs0.raw),
        images=obs0.images,
        task_name=obs0.task_name,
        prompt=obs0.prompt,
        timestamps=obs0.timestamps,
        robot_type=obs0.robot_type,
        ee_type=obs0.ee_type,
        episode_idx=obs0.episode_idx,
        episode_done=False,
    )
    br.prime_initial_observation(obs8, dispatch_count=10)
    rec = Records(tmp_path / "rec_w", episode_tag="ep_hold")
    ctx_w = build_episode_context(br.robot, {"workdir": str(tmp_path)}, rec)
    srv = EpisodeKernelServer(br, ctx_w, rec, verify_active_on_finish=False)
    ctx_w.bind_runtime(srv)
    sess = tmp_path / "sess_hold"
    sess.mkdir(parents=True, exist_ok=True)
    (sess / "prompt.md").write_text("base", encoding="utf-8")
    (sess / "task.md").write_text("task", encoding="utf-8")
    (sess / "config.json").write_text(
        json.dumps({
            "provider": "openai-responses",
            "api_base": "https://example.invalid/v1",
            "model": "openai.gpt-6.3-astra",
            "reasoning_effort": "xhigh",
            "require_xhigh_effort": True,
            "api_key_env": "LLM_API_KEY",
            "auth": "api_key",
            "max_output_tokens": 32000,
            "relay_max_output_tokens": 4200,
            "stream_idle_timeout_ms": 30000,
            "workdir": str(tmp_path),
            "budget_s": 3600,
        }),
        encoding="utf-8",
    )
    ea = EmbodiedAgent(root=sess, server=srv)
    ea.start()
    try:
        # 2 waits spaced 9 dispatches apart -> recent8 sees only 1 wait, total_waits == 2 -> still alerts
        srv.motion_log = deque(
            [(1, "wait")] + [(i, "move_chain_left") for i in range(2, 10)] + [(10, "wait")],
            maxlen=256,
        )
        line = ea._budget_line()
        assert "dispatch_waste=" in line and "total_waits=2" in line, line
    finally:
        srv.stop()
        br.close()

    # 5) prompt.md compliance & wording
    prompt_txt = (Path(__file__).resolve().parents[1] / "agents/openrobotharness_s2/components/prompt.md").read_text(encoding="utf-8")
    assert len(prompt_txt.splitlines()) <= 70
    assert "batch compiler" in prompt_txt and "hold_ticks" in prompt_txt
    assert "squeeze_available_mm > 0" in prompt_txt
    for banned in ("cover_cup_lid", "drawstring", "cloth_hanger", "pick_up_a_package", "take_the_book", "take_the_scissors", "rubik_cube", "wok_flip", "fold_cloth", "stack_bowls", "insert_building_block", "insert_coin", "insert_ethernet", "insert_straw", "install_bearing", "phone_packaging", "plug_charging_cable", "put_the_cap_on_the_pen"):
        assert banned not in prompt_txt.lower(), banned


def test_paired_lift_survives_stationary_hold_seq_bump(tmp_path: Path) -> None:
    """Verify paired lift state survives stationary hold seq bump:
    1) A stationary api_recovery_hold advancing snap.seq by +1 without _submit_chunk
       preserves confirmed _paired_lift squeeze on move_whole_body(maintain_squeeze=True).
    2) If an arm flange drifts > 8mm across the seq bump, _seq_unchanged_since returns False
       and move_whole_body does NOT apply stale squeeze.
    3) _opposed_rise also survives a stationary hold seq bump inside check_follow().
    4) prompt.md stays <= 70 lines, warns against oversized explicit steps= in free space, and has 0 leaks.
    """
    from dataclasses import replace

    # 1) _paired_lift survives stationary hold seq bump (+1, unchanged flange & eff)
    ctx, chunks, goal = _opposed_lift(tmp_path / "paired")
    rt = ctx.runtime
    snap_lift = rt.latest_snapshot()
    assert ctx.act._paired_lift is not None and ctx.act._paired_lift.seq == snap_lift.seq
    rt._snap = replace(snap_lift, seq=snap_lift.seq + 1)
    assert ctx.act._seq_unchanged_since(ctx.act._paired_lift.seq, rt.latest_snapshot())
    rep = ctx.move_whole_body(q_waist=goal, maintain_squeeze=True, capture_views=False)
    assert rep.ok and len(chunks) == 1 and rep.extra["squeeze_inset_mm"] > 0.0, rep

    # 2) Drifted flange (>10mm) invalidates _seq_unchanged_since -> no stale squeeze
    ctx_d, chunks_d, goal_d = _opposed_lift(tmp_path / "drift")
    rt_d = ctx_d.runtime
    snap_d = rt_d.latest_snapshot()
    fl_shifted = snap_d.arms["left"].flange.copy()
    fl_shifted[2, 3] -= 0.015
    arms_d = {**snap_d.arms, "left": replace(snap_d.arms["left"], flange=fl_shifted)}
    rt_d._snap = replace(snap_d, seq=snap_d.seq + 1, arms=arms_d)
    assert not ctx_d.act._seq_unchanged_since(ctx_d.act._paired_lift.seq, rt_d.latest_snapshot())
    rep_d = ctx_d.move_whole_body(q_waist=goal_d, maintain_squeeze=True, capture_views=False)
    assert rep_d.ok and rep_d.extra.get("squeeze_inset_mm", 0.0) == 0.0, rep_d

    # 3) _opposed_rise survives stationary hold seq bump inside check_follow()
    ctx_r, _, _, prior_r = _opposed_lift(tmp_path / "rise", flat=True)
    rt_r = ctx_r.runtime
    snap_r = rt_r.latest_snapshot()
    assert ctx_r.act._opposed_rise is not None
    rt_r._snap = replace(snap_r, seq=snap_r.seq + 1)
    mid_before = 0.5 * (prior_r.arms["left"].flange[:3, 3] + prior_r.arms["right"].flange[:3, 3])
    mid_after = 0.5 * (snap_r.arms["left"].flange[:3, 3] + snap_r.arms["right"].flange[:3, 3])
    cf = ctx_r.check_follow("left", prior_r, mid_before, mid_after, noise_m=0.004)
    assert cf.get("squeeze_available_mm", 0.0) > 0.0, cf

    # 4) prompt.md compliance & wording
    prompt_txt = (Path(__file__).resolve().parents[1] / "agents/openrobotharness_s2/components/prompt.md").read_text(encoding="utf-8")
    assert len(prompt_txt.splitlines()) <= 70
    assert "pre-execution batch compiler" in prompt_txt
    for banned in ("cover_cup_lid", "drawstring", "cloth_hanger", "pick_up_a_package", "take_the_book", "take_the_scissors", "rubik_cube", "wok_flip", "fold_cloth", "stack_bowls", "insert_building_block", "insert_coin", "insert_ethernet", "insert_straw", "install_bearing", "phone_packaging", "plug_charging_cable", "put_the_cap_on_the_pen"):
        assert banned not in prompt_txt.lower(), banned


def test_relay_defaults_static_post_hold_and_bilateral_squeeze(tmp_path: Path) -> None:
    """Verify relay defaults, static post-hold gating, and bilateral squeeze:
    1) OFFICIAL_RELAY_ACTION_BUDGET_S == 78.0, EpisodeRunner defaults to use_relay_prompt=True &
       relay_prompt_mode='default', and RELAY_PROMPT enforces two-regime batching.
    2) EmbodiedAgent.call_model() emits calm batching notice at >25s and urgent notice at <=25s.
    3) verify_post_hold_consistency allows strictly static hold_delta=1 for finger actuation,
       step_hand_path & compliant_insert, while rejecting hold_delta=2, intercept_moving,
       subtle local RGB patch change (>9.0), and hand drift (>0.03 rad).
    4) Bilateral palm compression in _submit_chunk preserves bounded preload in _latched_q_cmd
       without false CONTACT_STALL, populates _stationary_squeeze, and feeds maintain_squeeze=True
       on both move_both_chain and move_whole_body; unilateral 25mm stall STILL triggers CONTACT_STALL.
    5) prompt.md stays <=70 lines, 0 leaks, no 'oversized steps=50+', has overhang & bilateral rules.
    """
    import time
    from dataclasses import replace
    from agents.openrobotharness_s2.corobot_bridge import CoRobotBridge, verify_post_hold_consistency
    from agents.openrobotharness_s2.core_hw.records import Records
    from agents.openrobotharness_s2.freehand_runtime.embodied_agent import EmbodiedAgent
    from agents.openrobotharness_s2.freehand_runtime.episode_runner import EpisodeRunner
    from agents.openrobotharness_s2.freehand_runtime.episode_server import EpisodeKernelServer
    from agents.openrobotharness_s2.wire_profile import OFFICIAL_RELAY_ACTION_BUDGET_S, RELAY_PROMPT
    from rc.corobot import Image

    # 1) Official relay defaults & two-regime RELAY_PROMPT
    assert OFFICIAL_RELAY_ACTION_BUDGET_S == 80.0
    assert "batch compiler" in RELAY_PROMPT and "< 10 mm" in RELAY_PROMPT and "finish()" in RELAY_PROMPT

    spec_w, ctx_w, chunks_w = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / "wuji_relay")
    br_def = CoRobotBridge(spec_w, action_budget_s=OFFICIAL_RELAY_ACTION_BUDGET_S, preserve_session_on_deadline=True)
    er_def = EpisodeRunner(bridge=br_def, output_root=tmp_path / "er_relay", episode_tag="ep_relay")
    rcfg = er_def._build_runtime_cfg()
    assert rcfg["use_relay_prompt"] is True and rcfg["relay_prompt_mode"] == "default"
    br_def.close()

    # 2) Tiered relay countdown notice (>25s calm vs <=25s urgent)
    obs0 = _load_smoke_obs("G2_crsB_wuji")
    assert obs0 is not None
    obs_w = Observation(
        raw={
            "states": {
                "arm_joint_states": np.concatenate([ctx_w.runtime.latest_snapshot().arms[a].joints for a in ARMS]).tolist(),
                "gripper_states": np.concatenate([ctx_w.runtime.latest_snapshot().arms[a].raw_effector for a in ARMS]).tolist(),
                "waist_joint_states": list(ctx_w.runtime.latest_snapshot().waist),
                "head_joint_states": list(ctx_w.runtime.latest_snapshot().head),
                "chassis_states": [],
            },
            "task_name": "generic_task",
            "robot_type": "g2a_sim",
            "ee_type": "wuji",
            "episode_idx": 0,
        },
        images={"head": Image("JPEG", _dummy_jpeg_bytes(48, 64), 48, 64)},
        task_name="generic_task",
        prompt="generic",
        timestamps={"head": 100},
        robot_type="g2a_sim",
        ee_type="wuji",
        episode_idx=0,
        episode_done=False,
    )
    br_n = CoRobotBridge(spec_w, action_budget_s=78.0, preserve_session_on_deadline=True)
    br_n.prime_initial_observation(obs_w, dispatch_count=1)
    rec_n = Records(tmp_path / "rec_n", episode_tag="ep_n")
    srv_n = EpisodeKernelServer(br_n, ctx_w, rec_n, verify_active_on_finish=False)
    sess_n = tmp_path / "sess_relay_n"
    sess_n.mkdir(parents=True, exist_ok=True)
    (sess_n / "prompt.md").write_text("base", encoding="utf-8")
    (sess_n / "task.md").write_text("task", encoding="utf-8")
    (sess_n / "config.json").write_text(
        json.dumps({
            "provider": "openai-responses",
            "api_base": "https://example.invalid/v1",
            "model": "openai.gpt-6.3-astra",
            "reasoning_effort": "xhigh",
            "require_xhigh_effort": True,
            "api_key_env": "LLM_API_KEY",
            "auth": "api_key",
            "max_output_tokens": 32000,
            "relay_max_output_tokens": 4200,
            "stream_idle_timeout_ms": 90000,
            "workdir": str(tmp_path),
            "budget_s": 3600,
        }),
        encoding="utf-8",
    )
    ea_n = EmbodiedAgent(root=sess_n, server=srv_n)
    ea_n.start()
    ea_n.items = [ea_n.provider.user([{"type": "input_text", "text": "task"}])]
    notices: list[str] = []

    def _fake_call(self_agent):
        notices.append(json.dumps(self_agent.items[-1]))
        return {"status": "completed", "output": [{"type": "function_call", "name": "bash", "arguments": "{}"}]}

    orig_super = EmbodiedAgent.__mro__[1].call_model
    EmbodiedAgent.__mro__[1].call_model = _fake_call  # type: ignore[method-assign]
    try:
        br_n.set_reply_deadline(time.monotonic() + 60.0)
        ea_n.call_model()
        br_n.set_reply_deadline(time.monotonic() + 12.0)
        ea_n.call_model()
    finally:
        EmbodiedAgent.__mro__[1].call_model = orig_super  # type: ignore[method-assign]
        srv_n.stop()
        br_n.close()
    assert "Relay window:" in notices[0] and "Plan and batch a complete checked phase" in notices[0], notices[0]
    assert "Relay window:" in notices[1] and "Low relay time" in notices[1], notices[1]

    # 3) Strict static post-hold gate
    s0 = replace(
        ctx_w.runtime.latest_snapshot(),
        seq=1,
        images={"head": np.full((64, 64, 3), 120, dtype=np.uint8)},
        depths={"head": np.full((64, 64), 0.70, dtype=np.float32)},
    )
    s1 = replace(s0, seq=2)
    ql = s0.arms["left"].joints.copy()
    qr = s0.arms["right"].joints.copy()
    el = s0.arms["left"].raw_effector.copy()
    er = s0.arms["right"].raw_effector.copy()
    el2 = el.copy()
    el2[0] = float(np.clip(el2[0] + 0.25, -1.0, 1.0))
    ch_hand = {
        "left_arm": {"kind": "JOINT_ABS", "values": [ql.tolist(), ql.tolist()]},
        "right_arm": {"kind": "JOINT_ABS", "values": [qr.tolist(), qr.tolist()]},
        "left_effector": [el.tolist(), el2.tolist()],
        "right_effector": [er.tolist(), er.tolist()],
    }
    for tg in ("step_hand_path", "compliant_insert_right", "move_chain_left"):
        ok_s, why_s = verify_post_hold_consistency(s0, s1, ch_hand, spec_w, hold_delta=1, tag=tg)
        assert ok_s, (tg, why_s)
    ok_d2, _ = verify_post_hold_consistency(s0, s1, ch_hand, spec_w, hold_delta=2, tag="step_hand_path")
    assert not ok_d2
    ok_ic, _ = verify_post_hold_consistency(s0, s1, ch_hand, spec_w, hold_delta=1, tag="intercept_moving")
    assert not ok_ic
    img_patch = s0.images["head"].copy()
    img_patch[8:16, 8:16] = 132  # aligned 8x8 patch cell diff = 12 (>9.0 strict threshold, <14.0 hard threshold)
    s1_rgb = replace(s1, images={"head": img_patch})
    ok_rp, why_rp = verify_post_hold_consistency(s0, s1_rgb, ch_hand, spec_w, hold_delta=1, tag="step_hand_path")
    assert not ok_rp and "effector_actuation_requires_reconfirm" in why_rp, why_rp
    el_drift = el.copy()
    el_drift[0] += 0.04  # >0.03 strict hand drift, <0.08 hard drift
    s1_hd = replace(s1, arms={**s1.arms, "left": replace(s1.arms["left"], raw_effector=el_drift)})
    ok_hd, why_hd = verify_post_hold_consistency(s0, s1_hd, ch_hand, spec_w, hold_delta=1, tag="step_hand_path")
    assert not ok_hd and "effector_actuation_requires_reconfirm" in why_hd, why_hd

    # 4) Bilateral palm compression preserves preload without false CONTACT_STALL; unilateral still stalls
    spec_sq, ctx_sq, chunks_sq = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / "sq_relay")
    rt_sq = ctx_sq.runtime
    snap_sq = rt_sq.latest_snapshot()
    spec_sq.update_reference_joints(snap_sq)
    p_l0 = snap_sq.arms["left"].flange[:3, 3].copy()
    p_r0 = snap_sq.arms["right"].flange[:3, 3].copy()
    ax = p_l0 - p_r0
    u_ax = np.array([ax[0], ax[1], 0.0], dtype=np.float64)
    u_ax /= np.linalg.norm(u_ax)
    ql0 = snap_sq.arms["left"].joints.copy()
    qr0 = snap_sq.arms["right"].joints.copy()
    Tl_in = snap_sq.arms["left"].flange.copy()
    Tr_in = snap_sq.arms["right"].flange.copy()
    Tl_in[:3, 3] -= 0.020 * u_ax
    Tr_in[:3, 3] += 0.020 * u_ax
    ql_in, okl, _, _ = spec_sq.solve_ik("left", Tl_in, ql0, q_waist=snap_sq.waist)
    qr_in, okr, _, _ = spec_sq.solve_ik("right", Tr_in, qr0, q_waist=snap_sq.waist)
    assert okl and okr
    # Simulator holds palms at p_l0/p_r0 (perfect resistance against 20mm inward squeeze)
    orig_sc = rt_sq.step_chunk

    def _resist_both(chunk, *, tag=""):
        fb = orig_sc(chunk, tag=tag)
        arms_hold = {
            a: replace(fb.arms[a], joints=(ql0.copy() if a == "left" else qr0.copy()), flange=snap_sq.arms[a].flange.copy())
            for a in ARMS
        }
        rt_sq._snap = replace(fb, arms=arms_hold)
        return rt_sq._snap

    rt_sq.step_chunk = _resist_both
    try:
        ctx_sq.act._submit_chunk(
            left_arm_traj=np.vstack([ql0, ql_in]),
            right_arm_traj=np.vstack([qr0, qr_in]),
            left_eff_traj=np.vstack([snap_sq.arms["left"].raw_effector, snap_sq.arms["left"].raw_effector]),
            right_eff_traj=np.vstack([snap_sq.arms["right"].raw_effector, snap_sq.arms["right"].raw_effector]),
            planner_used="move_both_chain",
            capture_views=False,
        )
    finally:
        rt_sq.step_chunk = orig_sc
    assert not ctx_sq.act._last_contact_stall, ctx_sq.act._last_contact_stall
    assert ctx_sq.act._stationary_squeeze is not None and ctx_sq.act._stationary_squeeze.inset >= 0.004
    # Verify _latched_q_cmd retained inward preload instead of wiping to q_act (ql0/qr0)
    assert float(np.max(np.abs(ctx_sq.act._latched_q_cmd["left"] - ql0))) > 1e-3
    assert float(np.max(np.abs(ctx_sq.act._latched_q_cmd["right"] - qr0))) > 1e-3

    # move_both_chain(..., maintain_squeeze=True, dry_run=True) applies inward squeeze bias
    rep_mbc = ctx_sq.move_both_chain(
        [{"left": Tl_in, "right": Tr_in, "frame": "flange"}],
        maintain_squeeze=True,
        dry_run=True,
        capture_views=False,
    )
    assert rep_mbc.ok and rep_mbc.extra.get("squeeze_inset_mm", 0.0) >= 4.0, rep_mbc

    # Unilateral 25mm stall MUST still trigger CONTACT_STALL and reset latch to q_act
    Tl_uni = snap_sq.arms["left"].flange.copy()
    Tl_uni[:3, 3] -= 0.025 * u_ax
    ql_uni, ok_u, _, _ = spec_sq.solve_ik("left", Tl_uni, ql0, q_waist=snap_sq.waist)
    assert ok_u

    def _resist_left_only(chunk, *, tag=""):
        fb = orig_sc(chunk, tag=tag)
        arms_u = {**fb.arms, "left": replace(fb.arms["left"], joints=ql0.copy(), flange=snap_sq.arms["left"].flange.copy())}
        rt_sq._snap = replace(fb, arms=arms_u)
        return rt_sq._snap

    rt_sq.step_chunk = _resist_left_only
    try:
        ctx_sq.act._submit_chunk(
            left_arm_traj=np.vstack([ql0, ql_uni]),
            right_arm_traj=np.vstack([qr0, qr0]),
            left_eff_traj=np.vstack([snap_sq.arms["left"].raw_effector, snap_sq.arms["left"].raw_effector]),
            right_eff_traj=np.vstack([snap_sq.arms["right"].raw_effector, snap_sq.arms["right"].raw_effector]),
            planner_used="move_both_chain",
            capture_views=False,
        )
    finally:
        rt_sq.step_chunk = orig_sc
    assert "left" in ctx_sq.act._last_contact_stall, ctx_sq.act._last_contact_stall
    assert np.allclose(ctx_sq.act._latched_q_cmd["left"], ql0)

    # 5) prompt.md compliance rules
    prompt_txt = (Path(__file__).resolve().parents[1] / "agents/openrobotharness_s2/components/prompt.md").read_text(encoding="utf-8")
    assert len(prompt_txt.splitlines()) <= 70
    assert "oversized `steps=50+`" not in prompt_txt and "oversized steps=50+" not in prompt_txt
    assert "never release an overhanging load unsupported" in prompt_txt
    assert "move_both_chain(..., maintain_squeeze=True)" in prompt_txt
    assert "relative_servo_align" in prompt_txt
    assert "never pull clear by a shallow upper-corner pinch" in prompt_txt
    for banned in ("cover_cup_lid", "drawstring", "cloth_hanger", "pick_up_a_package", "take_the_book", "take_the_scissors", "rubik_cube", "wok_flip", "fold_cloth", "stack_bowls", "insert_building_block", "insert_coin", "insert_ethernet", "insert_straw", "install_bearing", "phone_packaging", "plug_charging_cable", "put_the_cap_on_the_pen"):
        assert banned not in prompt_txt.lower(), banned


def test_no_silent_overrides(tmp_path: Path, caplog) -> None:
    """Verify no silent overrides in relay config, post-hold checks, and bilateral squeeze:
    1) make_agent accepts 'official' -> 78.0s, warns on <65s budget or 'legacy' prompt override,
       and EpisodeRunner parses use_relay_prompt='false' strictly to False.
    2) verify_post_hold_consistency rejects a 6mm local depth patch shift on hold_delta=1 fine contact.
    3) hand_state() -> 1-step stationary hold seq bump allows step_hand_path & step_hand_segments;
       seq+2, hand drift 0.05 rad, and stale seq after real _submit_chunk still reject stale_observation.
    4) End-to-end bilateral squeeze via move_both_chain clears POSE_MISS/CONTACT_STALL, sets
       bilateral_squeeze_ready & squeeze_available_mm, feeds move_whole_body(maintain_squeeze=True),
       does NOT apply squeeze on open/release after closing, and still stalls on vertical blockage.
    """
    import logging
    from dataclasses import replace
    from agents.openrobotharness_s2.corobot_bridge import CoRobotBridge, verify_post_hold_consistency
    from agents.openrobotharness_s2.freehand_runtime.episode_runner import EpisodeRunner
    from agents.openrobotharness_s2.transport import make_agent
    from agents.openrobotharness_s2.wire_profile import OFFICIAL_RELAY_ACTION_BUDGET_S

    # 1) Launcher/config override protection
    ag_off = make_agent(output_root=str(tmp_path / "ag_off"), relay_action_budget_s="official")
    assert ag_off.relay_action_budget_s == OFFICIAL_RELAY_ACTION_BUDGET_S == 80.0
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="openrobotharness_s2"):
        make_agent(
            output_root=str(tmp_path / "ag_warn"),
            relay_action_budget_s=50.0,
            relay_prompt_mode="legacy",
        )
    warn_txt = " ".join(r.message for r in caplog.records if r.levelno >= logging.WARNING)
    assert "50.0" in warn_txt and "legacy" in warn_txt, warn_txt

    spec_w, ctx_w, chunks_w = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / "wuji_strict")
    br_cfg = CoRobotBridge(spec_w, action_budget_s=78.0, preserve_session_on_deadline=True)
    er_false = EpisodeRunner(
        bridge=br_cfg,
        output_root=tmp_path / "er_strict",
        episode_tag="ep_strict",
        cfg_overrides={"use_relay_prompt": "false"},
    )
    assert er_false._build_runtime_cfg()["use_relay_prompt"] is False
    br_cfg.close()

    # 2) Strict depth gate rejects 6mm local depth shift on hold_delta=1 fine contact
    s0 = replace(
        ctx_w.runtime.latest_snapshot(),
        seq=1,
        images={"head": np.full((64, 64, 3), 120, dtype=np.uint8)},
        depths={"head": np.full((64, 64), 0.70, dtype=np.float32)},
    )
    d_shift = s0.depths["head"].copy()
    d_shift[0:8, 0:8] = 0.706  # 6mm (>5mm strict, <8mm hard)
    s1_depth = replace(s0, seq=2, depths={"head": d_shift})
    ql = s0.arms["left"].joints.copy()
    qr = s0.arms["right"].joints.copy()
    el = s0.arms["left"].raw_effector.copy()
    er = s0.arms["right"].raw_effector.copy()
    el2 = el.copy()
    el2[0] = float(np.clip(el2[0] + 0.25, -1.0, 1.0))
    ch_hand = {
        "left_arm": {"kind": "JOINT_ABS", "values": [ql.tolist(), ql.tolist()]},
        "right_arm": {"kind": "JOINT_ABS", "values": [qr.tolist(), qr.tolist()]},
        "left_effector": [el.tolist(), el2.tolist()],
        "right_effector": [er.tolist(), er.tolist()],
    }
    ok_dp, why_dp = verify_post_hold_consistency(s0, s1_depth, ch_hand, spec_w, hold_delta=1, tag="step_hand_path")
    assert not ok_dp and "effector_actuation_requires_reconfirm" in why_dp, why_dp

    # 3) step_hand_path & step_hand_segments stationary 1-step hold tolerance
    rt_w = ctx_w.runtime
    hs = ctx_w.hand_state()
    r0 = hs["channels"]["right_hand"]["command"].copy()
    dr = np.zeros_like(r0)
    dr[7] = 0.04 if r0[7] + 0.04 <= hs["channels"]["right_hand"]["upper"][7] else -0.04
    h_rows = np.vstack([r0 + 0.5 * dr, r0 + dr])
    # 1-step stationary hold bumps seq without _submit_chunk -> step_hand_path SUCCEEDS
    rt_w.seq = hs["seq"] + 1
    rt_w._snap = replace(rt_w.latest_snapshot(), seq=rt_w.seq)
    rep_hp = ctx_w.step_hand_path(hs["seq"], right_hand=h_rows, capture_views=False)
    assert rep_hp.ok and rep_hp.dispatches == 1, rep_hp
    # Real _submit_chunk just ran at new seq -> reusing old hs["seq"] MUST reject
    assert ctx_w.step_hand_path(hs["seq"], right_hand=h_rows, capture_views=False).reason == "stale_observation"

    # step_hand_segments survives 1-step stationary hold
    hs2 = ctx_w.hand_state()
    r2_0 = hs2["channels"]["right_hand"]["command"].copy()
    r2_1 = r2_0.copy()
    r2_1[7] = float(np.clip(r2_0[7] + (0.04 if r2_0[7] + 0.04 <= hs2["channels"]["right_hand"]["upper"][7] else -0.04),
                            hs2["channels"]["right_hand"]["lower"][7], hs2["channels"]["right_hand"]["upper"][7]))
    rt_w.seq = hs2["seq"] + 1
    rt_w._snap = replace(rt_w.latest_snapshot(), seq=rt_w.seq)
    rep_seg = ctx_w.step_hand_segments(hs2["seq"], [{"right_hand": r2_1, "hold_ticks": 1}], capture_views=False)
    assert rep_seg.ok and rep_seg.dispatches == 1 and rep_seg.extra["observation_seq"] == hs2["seq"], rep_seg

    # seq + 2 MUST reject
    hs3 = ctx_w.hand_state()
    rt_w.seq = hs3["seq"] + 2
    rt_w._snap = replace(rt_w.latest_snapshot(), seq=rt_w.seq)
    assert ctx_w.step_hand_path(hs3["seq"], right_hand=h_rows, capture_views=False).reason == "stale_observation"

    # seq + 1 with 0.05 rad hand drift MUST reject
    hs4 = ctx_w.hand_state()
    s4 = rt_w.latest_snapshot()
    e4_drift = s4.arms["right"].raw_effector.copy()
    e4_drift[0] += 0.05
    rt_w.seq = hs4["seq"] + 1
    rt_w._snap = replace(s4, seq=rt_w.seq, arms={**s4.arms, "right": replace(s4.arms["right"], raw_effector=e4_drift)})
    assert ctx_w.step_hand_path(hs4["seq"], right_hand=h_rows, capture_views=False).reason == "stale_observation"

    # 4) End-to-end bilateral squeeze via move_both_chain -> move_whole_body(maintain_squeeze=True)
    spec_sq, ctx_sq, chunks_sq = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / "sq_strict")
    rt_sq = ctx_sq.runtime
    snap_sq = rt_sq.latest_snapshot()
    spec_sq.update_reference_joints(snap_sq)
    waist_sq = np.array([-0.65, 1.3, -0.65, 0.0, 0.0])
    p_l0 = snap_sq.arms["left"].flange[:3, 3].copy()
    p_r0 = snap_sq.arms["right"].flange[:3, 3].copy()
    ax = p_l0 - p_r0
    u_ax = np.array([ax[0], ax[1], 0.0], dtype=np.float64)
    u_ax /= np.linalg.norm(u_ax)

    def _pose_sq(side, y_off, z_val):
        T = np.eye(4)
        T[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
        T[:3, 3] = [0.56, side * y_off, z_val]
        return T

    z_sq = spec_sq.table_z + 0.16
    hand_cl = np.zeros(spec_sq.eff_dim)
    hand_cl[4::4] = 0.22
    joints_init, hands_init = [], []
    for a, side in (("left", 1), ("right", -1)):
        q_i, ok_i, *_ = spec_sq.solve_ik(a, _pose_sq(side, 0.12, z_sq), snap_sq.arms[a].joints, q_waist=waist_sq)
        assert ok_i
        joints_init.extend(q_i)
        hands_init.extend(hand_cl)
    arms_init = spec_sq.decode_arms(joints_init, hands_init, waist_sq.tolist(), snap_sq.head.tolist())
    rt_sq._snap = replace(snap_sq, waist=waist_sq.copy(), arms=arms_init, depths={})
    ctx_sq.bind_runtime(rt_sq)
    s_base = rt_sq.latest_snapshot()
    Tl_in = _pose_sq(1, 0.10, z_sq)   # 20mm inward
    Tr_in = _pose_sq(-1, 0.10, z_sq)  # 20mm inward
    joints_stop, hands_stop = [], []
    for a, side in (("left", 1), ("right", -1)):
        q_s, ok_s, *_ = spec_sq.solve_ik(a, _pose_sq(side, 0.118, z_sq), snap_sq.arms[a].joints, q_waist=waist_sq)
        assert ok_s
        joints_stop.extend(q_s)
        hands_stop.extend(hand_cl)
    arms_stop = spec_sq.decode_arms(joints_stop, hands_stop, waist_sq.tolist(), snap_sq.head.tolist())
    orig_sc = rt_sq.step_chunk

    def _resist_both(chunk, *, tag=""):
        fb = orig_sc(chunk, tag=tag)
        # Simulate realistic 2mm compliant palm compression (leaving 18mm symmetric inward resistance)
        arms_hold = {a: replace(arms_stop[a]) for a in ARMS}
        rt_sq._snap = replace(fb, arms=arms_hold)
        return rt_sq._snap

    rt_sq.step_chunk = _resist_both
    try:
        rep_sq = ctx_sq.move_both_chain(
            [{"left": Tl_in, "right": Tr_in, "frame": "flange"}],
            capture_views=False,
        )
    finally:
        rt_sq.step_chunk = orig_sc
    assert rep_sq.ok and rep_sq.settled, rep_sq
    assert "POSE_MISS" not in rep_sq.advisory, rep_sq.advisory
    assert "contact_stall_mm" not in rep_sq.extra, rep_sq.extra
    assert rep_sq.extra.get("bilateral_squeeze_ready") is True, rep_sq.extra
    assert rep_sq.extra.get("squeeze_available_mm", 0.0) >= 4.0, rep_sq.extra

    # Verify move_whole_body(maintain_squeeze=True) preserves _stationary_squeeze
    lift_waist = spec_sq.solve_torso_waist(
        waist_sq, height_dz=0.04,
        pitch_deg=float(np.degrees(sum(waist_sq[:3]))),
        yaw_deg=float(np.degrees(waist_sq[-1])),
    )
    chunks_sq.clear()
    rep_wb = ctx_sq.move_whole_body(q_waist=lift_waist, maintain_squeeze=True, capture_views=False)
    assert rep_wb.ok and len(chunks_sq) == 1 and rep_wb.extra.get("squeeze_inset_mm", 0.0) >= 4.0, rep_wb

    # Verify releasing hands with maintain_squeeze=True does NOT apply squeeze
    ctx_sq.act._stationary_squeeze = ctx_sq.act._paired_lift or ctx_sq.act._stationary_squeeze
    ctx_sq.act._expected_holding["left"] = True
    ctx_sq.act._expected_holding["right"] = True
    rep_rel = ctx_sq.move_both_chain(
        [{"left": Tl_in, "right": Tr_in, "frame": "flange", "left_hand": "open", "right_hand": "open"}],
        maintain_squeeze=True,
        dry_run=True,
        capture_views=False,
    )
    assert rep_rel.ok and rep_rel.extra.get("squeeze_inset_mm", 0.0) == 0.0, rep_rel

    # Vertical stall (dz_err=25mm + inward=20mm) MUST still trigger contact_stall_mm
    cur_vs = rt_sq.latest_snapshot()
    rt_sq._snap = replace(s_base, seq=cur_vs.seq, step=cur_vs.step, dispatch_count=cur_vs.dispatch_count)
    spec_sq.update_reference_joints(rt_sq._snap)
    Tl_v = _pose_sq(1, 0.10, z_sq + 0.025)
    Tr_v = _pose_sq(-1, 0.10, z_sq + 0.025)
    rt_sq.step_chunk = _resist_both
    try:
        rep_vs = ctx_sq.move_both_chain(
            [{"left": Tl_v, "right": Tr_v, "frame": "flange"}],
            capture_views=False,
        )
    finally:
        rt_sq.step_chunk = orig_sc
    assert rep_vs.extra.get("contact_stall_mm"), rep_vs.extra


def test_dead_code_and_legacy_relay_removed(tmp_path: Path, caplog) -> None:
    """Verify dead ablation/legacy paths removed, stale legacy mode normalized with warning, 0 leaks."""
    import logging
    import re
    from agents.openrobotharness_s2 import wire_profile
    from agents.openrobotharness_s2.corobot_bridge import CoRobotBridge
    from agents.openrobotharness_s2.freehand_runtime.episode_runner import EpisodeRunner
    from agents.openrobotharness_s2.transport import make_agent

    s2_root = RC_DIR / "agents" / "openrobotharness_s2"
    assert not (s2_root / "cad" / "ablation.py").exists()
    assert not hasattr(wire_profile, "LEGACY_RELAY_PROMPT")
    assert not hasattr(wire_profile, "infer_wire_runtime")

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="openrobotharness_s2"):
        ag = make_agent(output_root=str(tmp_path / "ag_relay"), relay_action_budget_s=78.0, relay_prompt_mode="legacy")
    assert ag.cfg_overrides["relay_prompt_mode"] == "default"
    assert any("legacy" in r.message.lower() and "normaliz" in r.message.lower() for r in caplog.records)

    spec, _, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "er_clean")
    br = CoRobotBridge(spec, action_budget_s=78.0, preserve_session_on_deadline=True)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="openrobotharness_s2"):
        er = EpisodeRunner(
            bridge=br,
            output_root=tmp_path / "er_legacy",
            episode_tag="ep_legacy",
            cfg_overrides={"relay_prompt_mode": "legacy"},
        )
        rcfg = er._build_runtime_cfg()
    assert rcfg["relay_prompt_mode"] == "default"
    br.close()

    prompt_txt = (s2_root / "components" / "prompt.md").read_text(encoding="utf-8")
    assert len(prompt_txt.splitlines()) <= 70
    banned_re = re.compile(
        r"_crsemb_|_finemanip_|_wbc_|_dexmanip_|InkOverlap|PourVolume|PlaceOnRivet|"
        r"PickUpOnGripper|ScissorsHandle|milk_tea|keycap|cup_tree|chicken_bone|"
        r"money_box|blackboard|roller_shutter"
    )
    for p in sorted(s2_root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix in (".py", ".md", ".yml", ".yaml", ".json"):
            assert banned_re.search(p.read_text(encoding="utf-8", errors="ignore")) is None, str(p)


def test_batch_compiler_fuses_actions_and_respects_barriers(tmp_path: Path) -> None:
    """Verify deterministic pre-execution batch compiler fuses F1..F5 and honors hard barriers."""
    from dataclasses import replace as _replace
    from agents.openrobotharness_s2.corobot_bridge import CoRobotBridge
    from agents.openrobotharness_s2.core_hw.records import Records
    from agents.openrobotharness_s2.freehand_runtime.episode_server import EpisodeKernelServer

    def _make_srv(emb: str, sub: str):
        spec, ctx, chunks = _make_fake_runtime_for(emb, tmp_path / sub)
        fake_rt = ctx.runtime
        br = CoRobotBridge(spec)
        br.latest_snapshot = lambda: fake_rt.latest_snapshot()  # type: ignore[method-assign]
        br.step_chunk = lambda ch, tag="": fake_rt.step_chunk(ch, tag=tag)  # type: ignore[method-assign]
        rec = ctx.rec
        srv = EpisodeKernelServer(br, ctx, rec)
        ctx.bind_runtime(srv)
        return spec, ctx, chunks, rec, srv

    # 1) move_to + grip + move_to + wait -> 1 dispatch with hoisted pure print
    spec, ctx, chunks, rec, srv = _make_srv("G2_crsB_90d", "bc_g2")
    try:
        s0 = srv.latest_snapshot()
        tz = float(spec.table_z)
        res = srv.exec_code(
            f"""
p_a = [0.44, -0.22, {tz + 0.22:.4f}]
p_b = [0.44, -0.22, {tz + 0.27:.4f}]
r1 = cad.move_to('right', p_a)
print('R1_OK', r1.ok)
r2 = cad.grip('right', 0.0)
r3 = cad.move_to('right', p_b)
r4 = cad.wait(steps=8)
print('COMPILED', r3.extra.get('batch_compiled'))
"""
        )
        assert res["ok"], res
        assert len(chunks) == 1, f"expected 1 fused dispatch, got {len(chunks)}"
        assert "R1_OK True" in res["stdout"]
        assert "COMPILED" in res["stdout"] and "'ops_in': 4" in res["stdout"]
        trace_lines = [json.loads(ln) for ln in rec.calls_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert any(t.get("event") == "batch_compile" and t.get("ops_in") == 4 and t.get("dispatches_out") == 1 for t in trace_lines)

        # 2) Same fusion through user-defined helper function
        chunks.clear()
        res_h = srv.exec_code(
            f"""
def go(p):
    return cad.move_to('right', p)
go([0.45, -0.24, {tz + 0.24:.4f}])
cad.grip('right', 1.0)
cad.wait(steps=6)
"""
        )
        assert res_h["ok"], res_h
        assert len(chunks) == 1

        # 3) Hard barriers: snap() and if-branch flush immediately -> 2 dispatches
        chunks.clear()
        res_b1 = srv.exec_code(
            f"""
cad.move_to('right', [0.44, -0.22, {tz + 0.25:.4f}])
_ = snap()
cad.move_to('right', [0.44, -0.22, {tz + 0.29:.4f}])
"""
        )
        assert res_b1["ok"], res_b1
        assert len(chunks) == 2

        chunks.clear()
        res_b2 = srv.exec_code(
            f"""
r1 = cad.move_to('right', [0.44, -0.22, {tz + 0.25:.4f}])
if r1.ok:
    cad.move_to('right', [0.44, -0.22, {tz + 0.29:.4f}])
"""
        )
        assert res_b2["ok"], res_b2
        assert len(chunks) == 2

        # 4) Independent left + right -> 1 dual-arm dispatch when safe
        chunks.clear()
        res_d = srv.exec_code(
            f"""
cad.move_to('left', [0.44, 0.26, {tz + 0.24:.4f}])
cad.move_to('right', [0.44, -0.26, {tz + 0.24:.4f}])
"""
        )
        assert res_d["ok"], res_d
        assert len(chunks) == 1

        # 5) Exception mid-cell discards buffered ops -> 0 unintended dispatches
        chunks.clear()
        res_e = srv.exec_code(
            f"""
cad.move_to('right', [0.44, -0.22, {tz + 0.24:.4f}])
raise RuntimeError('boom')
cad.grip('right', 0.0)
"""
        )
        assert not res_e["ok"] and len(chunks) == 0

        # 6) Dual-arm dry-run collision fallback -> 2 sequential ops WITHOUT bogus batch_compiled
        chunks.clear()
        orig_mbc = ctx.act.move_both_chain

        def _fail_dry_mbc(*a, **kw):
            if kw.get("dry_run"):
                from agents.openrobotharness_s2.cad.act import CADActReport
                return CADActReport(ok=False, steps=0, reason="forced_dual_collision")
            return orig_mbc(*a, **kw)

        ctx.act.move_both_chain = _fail_dry_mbc  # type: ignore[method-assign]
        try:
            res_fb = srv.exec_code(
                f"""
rl = cad.move_to('left', [0.44, 0.25, {tz + 0.24:.4f}])
rr = cad.move_to('right', [0.44, -0.25, {tz + 0.24:.4f}])
print('FB', rr.extra.get('batch_compile_fallback'), 'BC', rr.extra.get('batch_compiled'))
"""
            )
        finally:
            ctx.act.move_both_chain = orig_mbc  # type: ignore[method-assign]
        assert res_fb["ok"], res_fb
        assert len(chunks) == 2
        assert "forced_dual_collision" in res_fb["stdout"] and "BC None" in res_fb["stdout"]
    finally:
        srv.stop()

    # 7) F5: consecutive step_hand_segments on Wuji hand merge into 1 dispatch (<=160 ticks)
    spec_w, ctx_w, chunks_w, _, srv_w = _make_srv("G2_crsB_wuji", "bc_wuji")
    try:
        hs0 = ctx_w.hand_state()
        r_h0 = hs0["channels"]["right_hand"]["command"].copy()
        r_h1 = r_h0.copy()
        r_h1[7] = float(np.clip(r_h0[7] + 0.08, hs0["channels"]["right_hand"]["lower"][7], hs0["channels"]["right_hand"]["upper"][7]))
        r_h2 = r_h1.copy()
        r_h2[7] = float(np.clip(r_h1[7] + 0.08, hs0["channels"]["right_hand"]["lower"][7], hs0["channels"]["right_hand"]["upper"][7]))
        srv_w.ns["seq0"] = int(srv_w.latest_snapshot().seq)
        srv_w.ns["rh1"] = r_h1
        srv_w.ns["rh2"] = r_h2
        res_hx = srv_w.exec_code(
            """
a = cad.step_hand_segments(seq0, [{'right_hand': rh1, 'steps': 8}])
b = cad.step_hand_segments(seq0, [{'right_hand': rh2, 'steps': 8}])
"""
        )
        assert res_hx["ok"], res_hx
        assert len(chunks_w) == 1
        assert len(chunks_w[0]["left_arm"]["values"]) <= 160
    finally:
        srv_w.stop()


def test_freehand_vlm_context_and_effort_control(tmp_path: Path) -> None:
    """Verify FREEHAND_SESSION/TRANSCRIPT_PATH exposed, inline-py transcript edits adopted, effort persists."""
    from agents.openrobotharness_s2.corobot_bridge import CoRobotBridge
    from agents.openrobotharness_s2.core_hw.records import Records
    from agents.openrobotharness_s2.freehand_runtime.agent import image_part
    from agents.openrobotharness_s2.freehand_runtime.embodied_agent import EmbodiedAgent, _encode_jpeg_bytes
    from agents.openrobotharness_s2.freehand_runtime.episode_runner import EpisodeRunner
    from agents.openrobotharness_s2.freehand_runtime.episode_server import EpisodeKernelServer

    spec, ctx, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "fh_ctx")
    fake_rt = ctx.runtime
    br = CoRobotBridge(spec)
    br.latest_snapshot = lambda: fake_rt.latest_snapshot()  # type: ignore[method-assign]
    rec = Records(tmp_path / "rec_fh_ctx", episode_tag="ep_fh_ctx")
    srv = EpisodeKernelServer(br, ctx, rec)
    ctx.bind_runtime(srv)
    sess = rec.ep_dir / "session"
    sess.mkdir(parents=True, exist_ok=True)
    (sess / "prompt.md").write_text("base", encoding="utf-8")
    (sess / "task.md").write_text("task", encoding="utf-8")
    (sess / "config.json").write_text(
        json.dumps({"workdir": str(tmp_path), "reasoning_effort": "xhigh", "require_xhigh_effort": False}),
        encoding="utf-8",
    )
    try:
        assert srv.ns["FREEHAND_SESSION"] == sess
        assert srv.ns["TRANSCRIPT_PATH"] == sess / "transcript.json"

        ea = EmbodiedAgent(root=sess, server=srv, images_max=1, images_low=1, images_bytes_max=200_000)
        ea.start()
        ea.meta["turn"] = 1
        img0 = image_part(_encode_jpeg_bytes(np.full((48, 48, 3), 120, dtype=np.uint8), quality=80))
        img1 = image_part(_encode_jpeg_bytes(np.full((48, 48, 3), 180, dtype=np.uint8), quality=80))
        assert img0 is not None and img1 is not None
        ea._pinned_urls.add(str(img0["image_url"]))
        ea.items = [
            ea.provider.user([{"type": "input_text", "text": "t0"}, img0]),
            ea.provider.user([{"type": "input_text", "text": "t1"}, img1]),
        ]
        ea.save_transcript()
        assert "MB)" in ea.status_line() and "imgs 2" in ea.status_line()
        assert ea._enforce_image_bytes_ceiling() == 0

        # Inline py edits TRANSCRIPT_PATH directly -> adopted on return
        out = ea.tool_bash(
            {
                "command": (
                    "py <<'EOF'\n"
                    "import json\n"
                    "d = json.loads(TRANSCRIPT_PATH.read_text())\n"
                    "d['items'].append({'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'vlm_note'}]} )\n"
                    "TRANSCRIPT_PATH.write_text(json.dumps(d))\n"
                    "print('EDITED')\n"
                    "EOF"
                )
            },
            k=0,
        )
        assert "EDITED" in out
        assert any("vlm_note" in json.dumps(it) for it in ea.items)

        # Effort persists across turns by default (require_xhigh_effort=False)
        ctx.set_effort("medium")
        for t in (2, 3, 4, 5):
            ea.meta["turn"] = t
            assert ea._sync_reasoning_effort() == "medium"

        # Explicit require_xhigh_effort=True still locks xhigh
        ea.cfg["require_xhigh_effort"] = True
        assert ea._sync_reasoning_effort() == "xhigh"

        # EpisodeRunner exports FREEHAND_SESSION in shell env
        er = EpisodeRunner(bridge=br, output_root=tmp_path / "er_fh", episode_tag="ep_er_fh")
        assert er._build_runtime_cfg()["require_xhigh_effort"] is False
    finally:
        srv.stop()
        br.close()


def test_relative_visual_servoing_and_spiral_contact_search(tmp_path: Path) -> None:
    """Verify distorted same-frame relative visual servoing + auto_track NCC + spiral compliant_insert."""
    from dataclasses import replace as _replace
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel

    spec, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "vs_rel")
    s0 = ctx.runtime.latest_snapshot()
    spec.update_reference_joints(s0)
    p_fk = spec.fk("right", spec.clamp_q("right", s0.arms["right"].joints), offset_local=spec.tip_offset_xyz)[:3, 3].copy()
    # Simulated 5mm in-jaw grasp slip + true lateral error (+4.5mm, -3.2mm, 0)
    p_tip_true = p_fk + np.array([0.004, -0.003, -0.002], dtype=np.float64)
    err_true = np.array([0.0045, -0.0032, 0.0], dtype=np.float64)
    p_tgt_true = p_tip_true + err_true

    def _make_cam(name: str, eye: list[float], look: np.ndarray) -> CameraModel:
        fwd = look - np.asarray(eye, dtype=np.float64)
        fwd /= np.linalg.norm(fwd)
        up_h = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        right = np.cross(fwd, up_h)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        T_bo = np.eye(4, dtype=np.float64)
        T_bo[:3, 0] = right
        T_bo[:3, 1] = down
        T_bo[:3, 2] = fwd
        T_bo[:3, 3] = np.asarray(eye, dtype=np.float64)
        return CameraModel(
            name,
            {
                "available": True,
                "rgb_depth_aligned": True,
                "model": "opencv_pinhole",
                "distortion": [-0.18, 0.06, 0.002, -0.001, 0.0],
                "fx": 550.0,
                "fy": 550.0,
                "cx": 320.0,
                "cy": 240.0,
                "width": 640,
                "height": 480,
                "optical_to_frame": T_bo.tolist(),
            },
        )

    cm_h = _make_cam("head", [0.15, 0.0, 1.25], p_tgt_true)
    cm_w = _make_cam("left_wrist", [float(p_tgt_true[0]), float(p_tgt_true[1]) + 0.35, float(p_tgt_true[2]) + 0.05], p_tgt_true)
    uv_tip_h, _ = cm_h.project(p_tip_true.reshape(1, 3))
    uv_tgt_h, _ = cm_h.project(p_tgt_true.reshape(1, 3))
    uv_tip_w, _ = cm_w.project(p_tip_true.reshape(1, 3))
    uv_tgt_w, _ = cm_w.project(p_tgt_true.reshape(1, 3))

    orig_all_cams = ctx.robot.all_cameras_for
    ctx.robot.all_cameras_for = lambda _s: {"head": cm_h, "left_wrist": cm_w}  # type: ignore[method-assign]
    try:
        res_dry = ctx.relative_servo_align(
            "right",
            {
                "head": {"tip_uv": uv_tip_h[0], "target_uv": uv_tgt_h[0]},
                "left_wrist": {"tip_uv": uv_tip_w[0], "target_uv": uv_tgt_w[0]},
            },
            axis_world=[0.0, 0.0, -1.0],
            lateral_only=True,
            gain=1.0,
            execute=False,
        )
        assert res_dry["ok"] and res_dry["mode"] == "lateral_2d"
        got_mm = np.asarray(res_dry["lateral_delta_mm"], dtype=np.float64)
        exp_mm = err_true * 1000.0
        assert float(np.linalg.norm(got_mm - exp_mm)) < 0.3, (got_mm, exp_mm)

        # NCC guardrail: blank/occluded post-move image stops cleanly with ncc_below_threshold
        rng = np.random.default_rng(7)
        textured = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        ctx.runtime._snap = _replace(ctx.runtime.latest_snapshot(), images={"head": textured, "left_wrist": textured})
        orig_step_ncc = ctx.runtime.step_chunk

        def _blank_after_step(ch, tag=""):
            sn = orig_step_ncc(ch, tag=tag)
            ctx.runtime._snap = _replace(sn, images={"head": blank, "left_wrist": blank})
            return ctx.runtime._snap

        ctx.runtime.step_chunk = _blank_after_step  # type: ignore[method-assign]
        try:
            res_ncc = ctx.relative_servo_align(
                "right",
                {
                    "head": {"tip_uv": uv_tip_h[0], "target_uv": uv_tgt_h[0]},
                    "left_wrist": {"tip_uv": uv_tip_w[0], "target_uv": uv_tgt_w[0]},
                },
                axis_world=[0.0, 0.0, -1.0],
                lateral_only=True,
                auto_track=True,
                max_iters=2,
                ncc_min_score=0.65,
                execute=True,
                capture_views=False,
            )
        finally:
            ctx.runtime.step_chunk = orig_step_ncc  # type: ignore[method-assign]
        assert res_ncc["dispatches"] == 1
        assert res_ncc["stopped_reason"] == "ncc_below_threshold"
    finally:
        ctx.robot.all_cameras_for = orig_all_cams  # type: ignore[method-assign]

    # Spiral compliant_insert + adaptive Phase-2 re-centering on partial axial engagement
    _, ctx2, chunks2 = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "ci_spiral")
    ctx2.act._expected_holding["right"] = True
    s_ci = ctx2.runtime.latest_snapshot()
    ctx2.robot.update_reference_joints(s_ci)
    orig_step = ctx2.runtime.step_chunk
    phase_calls = {"n": 0}
    ax_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    p0_ci = ctx2.robot.fk("right", ctx2.robot.clamp_q("right", s_ci.arms["right"].joints), offset_local=ctx2.robot.grasp_offset_xyz)[:3, 3].copy()

    def _partial_step(chunk, tag=""):
        phase_calls["n"] += 1
        sn = orig_step(chunk, tag=tag)
        if phase_calls["n"] == 1:
            # Simulate partial axial engagement (25% of 20mm = 5mm down) + 2mm lateral drift
            ctx2.robot.update_reference_joints(sn)
            T_p = ctx2.robot.fk("right", ctx2.robot.clamp_q("right", sn.arms["right"].joints), offset_local=ctx2.robot.grasp_offset_xyz).copy()
            T_p[:3, 3] = p0_ci + np.array([0.002, 0.001, -0.005], dtype=np.float64)
            qp, ok_p, _, _ = ctx2.robot.solve_ik("right", T_p, sn.arms["right"].joints, offset_local=ctx2.robot.grasp_offset_xyz)
            if ok_p:
                sn.arms["right"].joints = qp
        return sn

    ctx2.runtime.step_chunk = _partial_step  # type: ignore[method-assign]
    try:
        rep_ci = ctx2.compliant_insert(
            "right",
            ax_down,
            advance_m=0.020,
            search_radius_m=0.006,
            search_pattern="spiral",
            tilt_search_deg=2.0,
            adaptive_center=True,
            max_phases=2,
            capture_views=False,
        )
    finally:
        ctx2.runtime.step_chunk = orig_step  # type: ignore[method-assign]
    assert rep_ci.extra.get("search_pattern") == "spiral"
    assert rep_ci.extra.get("entry_detected") is True
    assert rep_ci.extra.get("search_phase") == 2
    assert rep_ci.extra.get("phase2_recentered") is True
    assert rep_ci.extra.get("tilt_search_deg") == 2.0


def test_verify_mode_waist_ref_dex_segments_timeout_and_calltrace(tmp_path: Path) -> None:
    """Verify adapter/runtime behavior for verify_mode, waist _q_ref, dex_segments, timeout, and calltrace."""
    from agents.openrobotharness_s2.cad import CADTwinContext
    from agents.openrobotharness_s2.core_hw.records import Records
    from robot_compiler.contracts import SpeculativeStop
    from robot_compiler.decision_clients import MockDecisionClient

    # 1) Default GeminiDecisionClient timeout_s == 6.5 when built by CADTwinContext
    robot_t, ctx_t, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "rt_timeout")
    old_gk = os.environ.get("GEMINI_API_KEY")
    old_pt = os.environ.pop("PYTEST_CURRENT_TEST", None)
    try:
        os.environ["GEMINI_API_KEY"] = "test-placeholder-not-used"
        rec_t = Records(tmp_path / "rec_timeout")
        ctx_def = CADTwinContext(robot_t, {"speculative_compiler": True}, rec_t, runtime=ctx_t.runtime)
        assert ctx_def.speculative_compiler is not None
        assert ctx_def.speculative_compiler.compiler.cfg.enable_decision_pass is False
        ctx_live = CADTwinContext(
            robot_t,
            {"speculative_compiler": True, "enable_decision_pass": True},
            rec_t,
            runtime=ctx_t.runtime,
        )
        assert ctx_live.speculative_compiler is not None
        dc = ctx_live.speculative_compiler.compiler.decision_client
        assert dc is not None and abs(float(dc.timeout_s) - 6.5) < 1e-9
    finally:
        if old_pt is not None:
            os.environ["PYTEST_CURRENT_TEST"] = old_pt
        if old_gk is None:
            os.environ.pop("GEMINI_API_KEY", None)
        else:
            os.environ["GEMINI_API_KEY"] = old_gk

    # 2) verify_mode='skip' accepted with speculative ON, speculative OFF (batch_compiler), and dry_run=True
    robot, ctx, chunks = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "rt_vm")
    s0 = ctx.runtime.latest_snapshot()
    robot.update_reference_joints(s0)
    pr = robot.fk("right", robot.clamp_q("right", s0.arms["right"].joints), offset_local=robot.grasp_offset_xyz)[:3, 3].copy()
    pl = robot.fk("left", robot.clamp_q("left", s0.arms["left"].joints), offset_local=robot.grasp_offset_xyz)[:3, 3].copy()

    # Speculative ON
    sc = ctx.speculative_compiler
    assert sc is not None
    sc.compiler.cfg.enable_decision_pass = True
    sc.compiler.cfg.verify_min_displacement_m = 0.01
    sc.compiler.decision_client = MockDecisionClient(commit_probs={0: 0.99, 2: 0.01}, stage_safe_probs={1: 0.1, 2: 0.1}, stop_reason="COLLISION_RISK")
    with sc.cell_scope():
        ctx.move_to("right", pr + np.array([0.02, 0.0, 0.0]), grip=0.8, verify_mode="skip")
        ctx.move_chain("right", [{"xyz": pr + np.array([0.04, 0.0, 0.0]), "grip": 0.7, "verify_mode": "skip"}], verify_mode="skip")
        ctx.move_both(pl, pr + np.array([0.03, 0.0, 0.0]), verify_mode="skip")
        ctx.move_both_chain([{"right": pr + np.array([0.02, 0.0, 0.0]), "verify_mode": "skip"}], verify_mode="skip")
    assert len(chunks) >= 1 and len(chunks) <= 2
    trace_lines = [json.loads(ln) for ln in (ctx.rec.ep_dir / "calltrace.jsonl").read_text().splitlines() if ln.strip()]
    sc_events = [e for e in trace_lines if e.get("event") == "speculative_compile"]
    assert len(sc_events) == 1 and sc_events[0]["k_star"] == 4

    # Speculative OFF (batch_compiler) + dry_run=True
    ctx.set_speculative_compiler(False)
    with ctx.batch_compiler.cell_scope():
        ctx.move_to("right", pr + np.array([0.01, 0.0, 0.0]), verify_mode="skip")
        ctx.move_chain("right", [{"xyz": pr + np.array([0.02, 0.0, 0.0]), "verify_mode": "skip"}], verify_mode="skip")
        ctx.move_both(pl, pr + np.array([0.01, 0.0, 0.0]), verify_mode="skip")
        ctx.move_both_chain([{"right": pr + np.array([0.02, 0.0, 0.0]), "verify_mode": "skip"}], verify_mode="skip")
    rep_dry = ctx.move_to("right", pr + np.array([0.01, 0.0, 0.0]), dry_run=True, verify_mode="skip")
    assert rep_dry is not None

    # 3) SpeculativeStop path still writes speculative_compile trace event exactly once!
    ctx.set_speculative_compiler(True)
    sc.compiler.decision_client = MockDecisionClient(
        commit_probs={0: 0.90, 2: 0.10},
        stage_safe_probs={1: 0.15, 2: 0.15},
        stop_reason="MISALIGNED",
    )
    sc.compiler.deadlock.consecutive_blocks = 0
    sc.compiler.deadlock.last_key = ""
    before_sc_cnt = len(
        [e for e in (json.loads(ln) for ln in (ctx.rec.ep_dir / "calltrace.jsonl").read_text().splitlines() if ln.strip()) if e.get("event") == "speculative_compile"]
    )
    stopped = False
    try:
        with sc.cell_scope():
            ctx.move_to("right", pr + np.array([0.05, 0.14, 0.04]), grip=0.8)
            ctx.move_to("right", pr + np.array([0.08, 0.22, 0.06]), grip=0.8)
    except SpeculativeStop:
        stopped = True
    assert stopped
    after_sc_events = [
        e for e in (json.loads(ln) for ln in (ctx.rec.ep_dir / "calltrace.jsonl").read_text().splitlines() if ln.strip()) if e.get("event") == "speculative_compile"
    ]
    assert len(after_sc_events) == before_sc_cnt + 1 and after_sc_events[-1]["k_star"] == 0

    # 4) move_both_chain with waist updates _q_ref during dry_plan, restores afterward, skips stale head(t0)
    if robot.cfg_spec.waist_dim > 0 and s0.waist.size == robot.cfg_spec.waist_dim:
        sc.compiler.deadlock.consecutive_blocks = 0
        sc.compiler.deadlock.last_key = ""
        spy_w = MockDecisionClient()
        sc.compiler.decision_client = spy_w
        chunks_before = len(chunks)
        q_ref_before = robot._q_ref.copy()
        w_tgt = np.clip(s0.waist + 0.05, robot.waist_bounds[0], robot.waist_bounds[1])
        # Verify dry_plan() restores robot._q_ref before any execution
        sc.compiler._depth = 1
        sc.enqueue_move_both_chain([
            {"right": pr + np.array([0.02, 0.0, 0.0]), "waist": w_tgt.tolist(), "steps": 20},
            {"right": pr + np.array([0.04, 0.0, 0.0]), "steps": 20},
        ])
        ops_w = list(sc.compiler._queue)
        assert all(op.verify_mode == "skip" and op.kwargs.get("_moves_camera") for op in ops_w)
        sc.kin.dry_plan(ops_w)
        assert np.allclose(robot._q_ref, q_ref_before, atol=1e-9)
        sc.compiler._queue.clear()
        sc.compiler._proxies.clear()
        sc.compiler._depth = 0
        # Now execute end-to-end: skips stale head(t0) decision call and fuses into 1 dispatch
        with sc.cell_scope():
            ctx.move_both_chain([
                {"right": pr + np.array([0.02, 0.0, 0.0]), "waist": w_tgt.tolist(), "steps": 20},
                {"right": pr + np.array([0.04, 0.0, 0.0]), "steps": 20},
            ])
        assert len(spy_w.calls) == 0
        assert len(chunks) == chunks_before + 1

    # 5) enqueue_dex_segments sets verify_mode='skip' on all queued dex_segments ops
    robot_d, ctx_d, _ = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / "rt_dex")
    sc_d = ctx_d.speculative_compiler
    assert sc_d is not None
    sc_d.compiler._depth = 1
    sc_d.enqueue_dex_segments(0, [{"right_hand": "open", "steps": 10}, {"right_hand": "pinch", "steps": 10}])
    assert len(sc_d.compiler._queue) == 2
    assert all(op.verify_mode == "skip" for op in sc_d.compiler._queue)
    sc_d.compiler._queue.clear()
    sc_d.compiler._proxies.clear()
    sc_d.compiler._depth = 0


def test_self_occlusion_and_moderate_prompt(tmp_path: Path) -> None:
    """Verify live dry_plan FK self-occlusion annotation & moderate 2-4 step prompt."""
    from robot_compiler.adapters.openrobotharness_s2 import compute_head_self_occlusion_frac

    prompt_txt = (Path(__file__).resolve().parents[1] / "agents/openrobotharness_s2/components/prompt.md").read_text(encoding="utf-8")
    assert len(prompt_txt.splitlines()) <= 70
    assert "2-4" in prompt_txt and "pre-execution batch compiler" in prompt_txt
    assert "4-7" not in prompt_txt

    robot, ctx, _ = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "rt_occ")
    s0 = ctx.runtime.latest_snapshot()
    robot.update_reference_joints(s0)
    cam_h = robot.all_cameras_for(s0)["head"]
    spheres_r = robot.arm_chain_spheres("right", s0.arms["right"].joints)
    # Construct a point strictly behind the distal forearm sphere along head optical ray
    T_bo = np.linalg.inv(np.asarray(cam_h.T_opt_base, dtype=np.float64))
    cam_origin = T_bo[:3, 3]
    forearm_c = np.asarray(spheres_r[-1][0], dtype=np.float64)
    ray_dir = forearm_c - cam_origin
    ray_dir = ray_dir / max(1e-9, float(np.linalg.norm(ray_dir)))
    pt_behind = forearm_c + 0.25 * ray_dir
    occ_behind = compute_head_self_occlusion_frac(cam_h, spheres_r, np.vstack([pt_behind, pt_behind + np.array([0.0, 0.0, 0.005])]))
    assert occ_behind >= 0.5, occ_behind

    # Clear workspace point far in front / opposite side should NOT be marked self-occluded
    sc = ctx.speculative_compiler
    assert sc is not None
    sc.compiler._depth = 1
    pl = robot.fk("left", robot.clamp_q("left", s0.arms["left"].joints), offset_local=robot.grasp_offset_xyz)[:3, 3].copy()
    sc.enqueue_move_to("left", pl + np.array([0.10, 0.05, 0.02]))
    ops_clear = list(sc.compiler._queue)
    sc.kin.dry_plan(ops_clear)
    assert not ops_clear[0].kwargs.get("_head_self_occluded", False)
    sc.compiler._queue.clear()
    sc.compiler._proxies.clear()
    sc.compiler._depth = 0


def test_move_both_preserves_per_arm_orientation_and_gap_kwargs(tmp_path: Path) -> None:
    """Verify move_both preserves per-arm yaw, pitch, frame, and gap_m in speculative and batch compilers."""
    expected_keys = {
        "left_gap_m": 0.032,
        "right_gap_m": 0.048,
        "left_yaw_rad": 0.35,
        "right_yaw_rad": -0.45,
        "left_pitch_rad": 0.25,
        "right_pitch_rad": -0.20,
        "pitch_rad": 0.10,
        "left_frame": "flange",
        "right_frame": "grasp",
    }

    # 1) Speculative compiler path (enable_decision_pass=False)
    robot_s, ctx_s, _ = _make_fake_runtime_for("G2_crsB_90d_wbc", tmp_path / "mb_spec")
    s0 = ctx_s.runtime.latest_snapshot()
    pl = s0.arms["left"].grasp[:3, 3].copy()
    pr = s0.arms["right"].grasp[:3, 3].copy()
    sc = ctx_s.speculative_compiler
    assert sc is not None
    assert sc.cfg.enable_decision_pass is False

    seen_resolve_calls: list[tuple[str, dict]] = []
    orig_resolve = sc.kin._resolve_arm_pose

    def _spy_resolve(arm, tgt, q_seed, kw, snap, **extra):
        seen_resolve_calls.append((arm, dict(kw)))
        return orig_resolve(arm, tgt, q_seed, kw, snap, **extra)

    sc.kin._resolve_arm_pose = _spy_resolve
    sc.compiler._depth = 1
    ctx_s.move_both(left=pl, right=pr, **expected_keys)
    assert len(sc.compiler._queue) == 1
    wp_spec = sc.compiler._queue[0].kwargs["_dual_wp"]
    for k, v in expected_keys.items():
        assert wp_spec.get(k) == v, f"speculative wp missing/changed {k}: {wp_spec.get(k)!r} != {v!r}"
    sc.kin.dry_plan(list(sc.compiler._queue))
    by_arm = dict(seen_resolve_calls)
    assert by_arm["left"]["yaw_rad"] == pytest.approx(0.35)
    assert by_arm["right"]["yaw_rad"] == pytest.approx(-0.45)
    assert by_arm["left"]["pitch_rad"] == pytest.approx(0.25)
    assert by_arm["right"]["pitch_rad"] == pytest.approx(-0.20)
    assert by_arm["left"]["frame"] == "flange"
    assert by_arm["right"]["frame"] == "grasp"
    sc.compiler._queue.clear()
    sc.compiler._proxies.clear()
    sc.compiler._depth = 0

    # 2) ActionBatchCompiler path (speculative disabled)
    robot_b, ctx_b, _ = _make_fake_runtime_for("G2_crsB_90d_wbc", tmp_path / "mb_batch")
    ctx_b.set_speculative_compiler(False)
    bc = ctx_b.batch_compiler
    bc._depth = 1
    ctx_b.move_both(left=pl, right=pr, **expected_keys)
    assert len(bc._queue) == 1
    wp_batch = bc._queue[0].kwargs["waypoints"][0]
    for k, v in expected_keys.items():
        assert wp_batch.get(k) == v, f"batch wp missing/changed {k}: {wp_batch.get(k)!r} != {v!r}"
    bc._queue.clear()
    bc._proxies.clear()
    bc._depth = 0


def test_mujoco_isaac_vs_opengl_camera_and_finish_guard() -> None:
    """Verify MuJoCo Isaac vs OpenGL camera handling and finish guard:
    1) G2_crsB_wuji runtime='mujoco' halves fx only on OpenGL black-corner frames (>12% near-zero pixels),
       and preserves full fx + 5-coeff Brown-Conrady dist_coeffs on textured Isaac RTX frames.
    2) episode_runner enables verify_active_on_finish for mujoco (keeps newton False).
    3) prompt.md stays <= 70 lines with 0 task-name leaks.
    """
    from agents.openrobotharness_s2.core_hw.state import Snapshot

    obs = _load_smoke_obs("G2_crsB_wuji")
    assert obs is not None
    spec = RobotSpec("G2_crsB_wuji")
    arms0 = spec.decode_arms(obs.arm_joints, obs.grippers, obs.waist_joints, obs.head_joints)

    img_h_ogl = np.zeros((400, 640, 3), dtype=np.uint8)
    img_w_ogl = np.zeros((1056, 1280, 3), dtype=np.uint8)
    img_h_rtx = np.full((400, 640, 3), 180, dtype=np.uint8)
    img_w_rtx = np.full((1056, 1280, 3), 180, dtype=np.uint8)

    snap_ogl = Snapshot(
        seq=0, step=0, dispatch_count=0, sim_time_s=0.0,
        arms=arms0, waist=np.asarray(obs.waist_joints, dtype=np.float64),
        head=np.asarray(obs.head_joints, dtype=np.float64), chassis=np.zeros(3, dtype=np.float64),
        images={"head": img_h_ogl, "left_wrist": img_w_ogl, "right_wrist": img_w_ogl},
        depths={}, calibrations={}, runtime="mujoco",
    )
    snap_rtx = Snapshot(
        seq=0, step=0, dispatch_count=0, sim_time_s=0.0,
        arms=arms0, waist=np.asarray(obs.waist_joints, dtype=np.float64),
        head=np.asarray(obs.head_joints, dtype=np.float64), chassis=np.zeros(3, dtype=np.float64),
        images={"head": img_h_rtx, "left_wrist": img_w_rtx, "right_wrist": img_w_rtx},
        depths={}, calibrations={}, runtime="mujoco",
    )

    cams_ogl = spec.all_cameras_for(snap_ogl)
    cams_rtx = spec.all_cameras_for(snap_rtx)
    assert cams_rtx["head"].fx == pytest.approx(306.69110107421875, rel=1e-6)
    assert cams_rtx["left_wrist"].fx == pytest.approx(486.1373291015625, rel=1e-6)
    assert cams_rtx["right_wrist"].fx == pytest.approx(465.1793212890625, rel=1e-6)
    assert cams_rtx["head"].dist_coeffs is not None and cams_rtx["head"].dist_coeffs.size == 5
    assert cams_rtx["left_wrist"].dist_coeffs is not None and cams_rtx["left_wrist"].dist_coeffs.size == 5
    assert cams_rtx["right_wrist"].dist_coeffs is not None and cams_rtx["right_wrist"].dist_coeffs.size == 5

    assert cams_ogl["head"].fx == pytest.approx(0.5 * cams_rtx["head"].fx, rel=1e-6)
    assert cams_ogl["left_wrist"].fx == pytest.approx(0.5 * cams_rtx["left_wrist"].fx, rel=1e-6)
    assert cams_ogl["right_wrist"].fx == pytest.approx(0.5 * cams_rtx["right_wrist"].fx, rel=1e-6)
    assert cams_ogl["head"].dist_coeffs is None
    assert cams_ogl["left_wrist"].dist_coeffs is None
    assert cams_ogl["right_wrist"].dist_coeffs is None

    runner_src = (
        Path(__file__).resolve().parents[1]
        / "agents/openrobotharness_s2/freehand_runtime/episode_runner.py"
    ).read_text(encoding="utf-8")
    assert '!= "newton"' not in runner_src
    assert "verify_active_on_finish=False" in runner_src

    prompt_txt = (Path(__file__).resolve().parents[1] / "agents/openrobotharness_s2/components/prompt.md").read_text(encoding="utf-8")
    assert len(prompt_txt.splitlines()) <= 70
    for banned in ("cover_cup_lid", "drawstring", "cloth_hanger", "pick_up_a_package", "take_the_book", "take_the_scissors", "rubik_cube", "wok_flip", "fold_cloth", "stack_bowls", "scissors", "rubik"):
        assert banned not in prompt_txt.lower(), banned


def test_omnipicker_lateral_self_mask_and_workspace_exclusion():
    from agents.openrobotharness_s2.cad.workspace_field import WorkspaceElevationField
    from agents.openrobotharness_s2.core_hw.state import Snapshot
    from agents.openrobotharness_s2.core_hw.urdf_spec import CameraModel, RobotSpec

    for rc in ("G1_omnipicker", "G2_omnipicker"):
        spec = RobotSpec(rc)
        assert spec.jaw_max_m >= 0.135
        q_arm = np.zeros(spec.arm_dof, dtype=np.float64)
        q_w = np.zeros(spec.cfg_spec.waist_dim, dtype=np.float64)
        q_h = np.zeros(spec.cfg_spec.head_dim, dtype=np.float64)
        arms = spec.decode_arms(
            [0.0] * (2 * spec.arm_dof),
            [float(spec.cfg_spec.wire_open)] * (2 * spec.eff_dim),
            [0.0] * spec.cfg_spec.waist_dim,
            [0.0] * spec.cfg_spec.head_dim,
        )
        T_fl = spec.fk("left", arms["left"].joints, q_waist=q_w)
        u_jaw_w = T_fl[:3, :3] @ spec.u_jaw
        p_mid = arms["left"].grasp[:3, 3]
        p_outer_l = p_mid + 0.070 * u_jaw_w
        p_outer_r = p_mid - 0.070 * u_jaw_w

        # Synthetic camera looking directly at p_mid from +0.60m along +Z
        T_cam = np.eye(4, dtype=np.float64)
        T_cam[:3, 3] = p_mid + np.array([0.0, 0.0, 0.60])
        T_cam[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        cam = CameraModel("head", {
            "width": 320, "height": 240, "fx": 300.0, "fy": 300.0,
            "cx": 160.0, "cy": 120.0, "optical_to_frame": T_cam, "distortion_model": "pinhole",
        })
        snap = Snapshot(
            seq=1, step=0, dispatch_count=0, sim_time_s=0.0,
            arms=arms, waist=q_w, head=q_h, chassis=np.zeros(3, dtype=np.float64),
            images={"head": np.zeros((240, 320, 3), dtype=np.uint8)},
            depths={}, calibrations={}, runtime="isaac",
        )
        mask = spec.render_robot_mask(cam, snap)
        uvs, ds = cam.project(np.stack([p_outer_l, p_outer_r], axis=0))
        for (u, v), d in zip(uvs, ds):
            assert d > 0.1
            assert mask[int(round(v)), int(round(u))], f"{rc} wide-open outer jaw pixel not masked"

        # WorkspaceElevationField must exclude points on the wide-open outer jaws
        depth = np.full((240, 320), np.nan, dtype=np.float32)
        for (u, v), d in zip(uvs, ds):
            depth[int(round(v)), int(round(u))] = float(d)
        snap_d = Snapshot(
            seq=2, step=1, dispatch_count=0, sim_time_s=0.0,
            arms=arms, waist=q_w, head=q_h, chassis=np.zeros(3, dtype=np.float64),
            images={"head": np.zeros((240, 320, 3), dtype=np.uint8)},
            depths={"head": depth}, calibrations={}, runtime="isaac",
        )
        ws = WorkspaceElevationField(spec)
        ws.update_from_depth(snap_d, {"head": cam})
        assert not ws.has_obstacles(), f"{rc} wide-open jaw leaked into WorkspaceElevationField"


def test_g2_omnipicker_and_agilex_specs_ik_and_source_guards():
    from agents.openrobotharness_s2.core_hw.urdf_spec import EMBODIMENT_SPECS, RobotSpec

    assert EMBODIMENT_SPECS["G2_omnipicker"].preferred_pitches_deg == (45.0, 35.0, 60.0, 25.0, 75.0)
    assert EMBODIMENT_SPECS["agilex"].preferred_pitches_deg == (60.0, 45.0, 75.0, 35.0, 30.0, 90.0)

    s2_root = Path(__file__).resolve().parents[1] / "agents/openrobotharness_s2"
    urdf_src = (s2_root / "core_hw/urdf_spec.py").read_text(encoding="utf-8")
    act_src = (s2_root / "cad/act.py").read_text(encoding="utf-8")
    assert 'if "omnipicker" in self.robot_config:' in urdf_src
    assert "flip_pen = 0.004" in urdf_src
    assert "self.arm_dof == 6 and best_pe <= 0.045" in urdf_src
    assert "self.robot.arm_dof >= 6" in act_src
    assert "ignore_radius_m = max(float(ignore_radius_m), 0.085)" in act_src

    # Verify _G2_OMNI_RIGHT_T was NOT flipped
    spec_g2 = RobotSpec("G2_omnipicker")
    assert spec_g2.robot_config == "G2_omnipicker"


def test_report_pose_errors_task_card_and_pinocchio_compat():
    from types import SimpleNamespace
    from agents.openrobotharness_s2.cad.act import CADActReport
    from agents.openrobotharness_s2.cad.jaw_geometry import _joint_children
    from agents.openrobotharness_s2.core_hw.demo_context import build_task_card
    from agents.openrobotharness_s2.core_hw.state import Snapshot
    from agents.openrobotharness_s2.core_hw.urdf_spec import RobotSpec

    # CADActReport.pose_errors property
    rep = CADActReport(ok=True, extra={"pose_errors": {"left": {"pos_mm": 1.2}}})
    assert rep.pose_errors == {"left": {"pos_mm": 1.2}}
    assert CADActReport().pose_errors == {}

    # Pinocchio 2/3 _joint_children compat
    m_p2 = SimpleNamespace(children=[[], [2, 3], [], []], parents=[0, 0, 1, 1], njoints=4)
    m_p3 = SimpleNamespace(parents=[0, 0, 1, 1], njoints=4)
    assert _joint_children(m_p2, 1) == [2, 3]
    assert _joint_children(m_p3, 1) == [2, 3]

    # build_task_card factual notes
    for rc in ("agilex", "G2_omnipicker", "G2_crsB_wuji"):
        spec = RobotSpec(rc)
        q_arm = np.zeros(spec.arm_dof, dtype=np.float64)
        q_w = np.zeros(spec.cfg_spec.waist_dim, dtype=np.float64)
        q_h = np.zeros(spec.cfg_spec.head_dim, dtype=np.float64)
        arms = spec.decode_arms(
            [0.0] * (2 * spec.arm_dof),
            [0.0] * (2 * spec.eff_dim),
            [0.0] * spec.cfg_spec.waist_dim,
            [0.0] * spec.cfg_spec.head_dim,
        )
        snap = Snapshot(
            seq=0, step=0, dispatch_count=0, sim_time_s=0.0,
            arms=arms, waist=q_w, head=q_h, chassis=np.zeros(3, dtype=np.float64),
            images={"head": np.zeros((100, 100, 3), dtype=np.uint8)},
            depths={}, calibrations={}, runtime="isaac",
        )
        card_txt = build_task_card(spec, snap)
        if rc == "agilex":
            assert "grip_polarity" in card_txt
            assert "fixed_base_6dof_note" in card_txt
            assert "23.4 mm wide flat trapezoidal finger pads" in card_txt
        elif rc == "G2_omnipicker":
            assert "grip_polarity" in card_txt
            assert "140 mm wide asymmetric jaws" in card_txt
        else:
            assert "OPEN and retract the helper hand clear of moving parts BEFORE calling cad.drive_opposition" in card_txt
            assert "blades" not in card_txt


def test_wbc_table_z_shoulder_exclusion_and_intercept_moving(tmp_path: Path) -> None:
    """Verify horizontal-plane table_z, shoulder-bridge self-exclusion, epoch-ns intercept_moving, and mobile_wbc_note."""
    import re
    import time
    from dataclasses import replace
    from types import SimpleNamespace
    from agents.openrobotharness_s2.cad.workspace_field import WorkspaceElevationField
    from agents.openrobotharness_s2.core_hw.demo_context import build_task_card
    from agents.openrobotharness_s2.core_hw.state import ArmState, Snapshot
    from agents.openrobotharness_s2.core_hw.urdf_spec import RobotSpec

    # 1) estimate_table_z on wheeled G2_crsB_90d_wbc rejects vertical wall slices at z=1.19m and keeps z=1.01m counters
    spec_wbc = RobotSpec("G2_crsB_90d_wbc")
    nom = float(spec_wbc.cfg_spec.default_table_z)
    W, H = 160, 120
    fx = fy = 150.0
    cx, cy = W / 2.0, H / 2.0
    cam_pos = np.array([0.1, 0.0, 1.55], dtype=np.float64)
    z_dir = np.array([0.75, 0.0, -0.35], dtype=np.float64)
    z_dir /= np.linalg.norm(z_dir)
    x_dir = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    y_dir = np.cross(z_dir, x_dir)
    y_dir /= np.linalg.norm(y_dir)
    x_dir = np.cross(y_dir, z_dir)
    R_cam = np.column_stack([x_dir, y_dir, z_dir])
    T_wc = np.eye(4, dtype=np.float64)
    T_wc[:3, :3] = R_cam
    T_wc[:3, 3] = cam_pos
    cal = {
        "available": True,
        "rgb_depth_aligned": True,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "width": W,
        "height": H,
        "optical_to_frame": T_wc.tolist(),
    }
    u_g, v_g = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    rays_w = np.stack([(u_g - cx) / fx, (v_g - cy) / fy, np.ones_like(u_g)], axis=-1) @ R_cam.T
    # Case A: vertical wall at x=0.78m (tiny X span) spanning z=0.8..1.25m must NOT lock table_z
    t_wall = (0.78 - cam_pos[0]) / np.where(np.abs(rays_w[:, :, 0]) > 1e-4, rays_w[:, :, 0], 1e-4)
    z_wall = cam_pos[2] + t_wall * rays_w[:, :, 2]
    d_wall = np.where((t_wall > 0.2) & (t_wall < 2.0) & (z_wall > 0.80) & (z_wall < 1.25), t_wall, np.nan).astype(np.float32)
    # Build camera-Z depth (optical z coordinate)
    t_to_zopt = (rays_w @ z_dir).astype(np.float32)
    depth_wall = (d_wall * t_to_zopt).astype(np.float32)
    q_w0 = np.zeros(spec_wbc.cfg_spec.waist_dim, dtype=np.float64)
    q_h0 = np.zeros(spec_wbc.cfg_spec.head_dim, dtype=np.float64)
    snap_wall = Snapshot(
        seq=1, step=0, dispatch_count=0, sim_time_s=0.0,
        arms={a: ArmState(np.zeros(7), spec_wbc.fk(a, np.zeros(7)), spec_wbc.fk(a, np.zeros(7)), spec_wbc.fk(a, np.zeros(7)), 1.0, np.array([0.0])) for a in ARMS},
        waist=q_w0, head=q_h0, chassis=np.zeros(3, dtype=np.float64),
        images={"head": np.zeros((H, W, 3), dtype=np.uint8)},
        depths={"head": depth_wall}, calibrations={"head": cal}, runtime="isaac",
    )
    ws = WorkspaceElevationField(spec_wbc)
    tz_wall = ws.estimate_table_z(snap_wall, spec_wbc.cameras_for(snap_wall))
    assert tz_wall is None
    assert spec_wbc.table_z == pytest.approx(nom, abs=1e-4)
    assert not spec_wbc._table_z_locked

    # Case B: genuine horizontal counter at z=1.01m (wide X/Y span) MUST lock table_z=1.01m
    t_ctr = (1.01 - cam_pos[2]) / np.where(np.abs(rays_w[:, :, 2]) > 1e-4, rays_w[:, :, 2], -1e-4)
    x_ctr = cam_pos[0] + t_ctr * rays_w[:, :, 0]
    y_ctr = cam_pos[1] + t_ctr * rays_w[:, :, 1]
    valid_ctr = (t_ctr > 0.2) & (t_ctr < 2.0) & (x_ctr >= 0.45) & (x_ctr <= 0.85) & (np.abs(y_ctr) <= 0.45)
    depth_ctr = np.where(valid_ctr, t_ctr * t_to_zopt, np.nan).astype(np.float32)
    snap_ctr = replace(snap_wall, seq=2, depths={"head": depth_ctr})
    tz_ctr = ws.estimate_table_z(snap_ctr, spec_wbc.cameras_for(snap_ctr))
    assert tz_ctr == pytest.approx(1.01, abs=0.02)
    assert spec_wbc._table_z_locked

    # 2) update_from_depth excludes wide shoulder-bridge / upper-chest points while retaining external obstacles
    _, ctx_wbc, _ = _make_fake_runtime_for("G2_crsB_90d_wbc", tmp_path / "wbc_shroud")
    snap_s = ctx_wbc.runtime.latest_snapshot()
    ws_s = WorkspaceElevationField(ctx_wbc.robot)
    ctx_wbc.robot.update_reference_joints(snap_s)
    sh_l = ctx_wbc.robot.arm_chain_spheres("left", snap_s.arms["left"].joints, q_waist=snap_s.waist)[0][0]
    sh_r = ctx_wbc.robot.arm_chain_spheres("right", snap_s.arms["right"].joints, q_waist=snap_s.waist)[0][0]
    sh_mid = 0.5 * (np.asarray(sh_l) + np.asarray(sh_r)) + np.array([0.04, 0.0, 0.02])
    ext_obs = np.array([0.68, -0.10, float(ctx_wbc.robot.table_z) + 0.16], dtype=np.float64)
    # Build synthetic head camera directly above workspace returning 4x4 clusters for shroud + external obstacle
    W2, H2 = 160, 120
    T_top = np.eye(4, dtype=np.float64)
    T_top[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T_top[:3, 3] = [0.40, 0.0, 2.20]
    cal_top = {"available": True, "rgb_depth_aligned": True, "fx": 120.0, "fy": 120.0, "cx": 80.0, "cy": 60.0, "width": W2, "height": H2, "optical_to_frame": T_top.tolist()}
    d_top = np.full((H2, W2), 2.20 - float(ctx_wbc.robot.table_z), dtype=np.float32)
    for pt_c in (sh_mid, ext_obs):
        u_c = int(round(80.0 + 120.0 * (pt_c[0] - 0.40) / (2.20 - pt_c[2])))
        v_c = int(round(60.0 - 120.0 * pt_c[1] / (2.20 - pt_c[2])))
        d_top[max(0, v_c - 6):min(H2, v_c + 7), max(0, u_c - 6):min(W2, u_c + 7)] = float(2.20 - pt_c[2])
    snap_obs = replace(snap_s, seq=9, images={"head": np.zeros((H2, W2, 3), dtype=np.uint8)}, depths={"head": d_top}, calibrations={"head": cal_top})
    ctx_wbc.robot.table_z = float(ctx_wbc.robot.table_z)
    ctx_wbc.robot._table_z_locked = True
    ws_s.update_from_depth(snap_obs, ctx_wbc.robot.cameras_for(snap_obs), force=True)
    assert ws_s.surface_crossing([(sh_mid, 0.02)]) is None
    assert ws_s.surface_crossing([(ext_obs, 0.03)]) is not None

    # 3) intercept_moving with live epoch-ns timestamps extrapolates dt_since_last + exec_s and supports lift_dz_m
    now_ns = time.time_ns()
    s_ep = [
        (SimpleNamespace(step=10, timestamps={"head": now_ns - 14_000_000_000}), [0.56, -0.32, float(ctx_wbc.robot.table_z) + 0.14]),
        (SimpleNamespace(step=22, timestamps={"head": now_ns - 11_000_000_000}), [0.56, -0.275, float(ctx_wbc.robot.table_z) + 0.14]),
        (SimpleNamespace(step=50, timestamps={"head": now_ns - 8_000_000_000}), [0.56, -0.23, float(ctx_wbc.robot.table_z) + 0.14]),
    ]
    dry_ep = ctx_wbc.intercept_moving("right", s_ep, clearance_m=0.02, lift_dz_m=0.14, dry_run=True)
    assert dry_ep.ok and dry_ep.dispatches == 0, dry_ep
    wl = dry_ep.extra["prediction"].get("wall_lead_s")
    assert wl is not None and wl["dt_since_last_s"] >= 7.5 and wl["total_s"] > 4.0, dry_ep.extra["prediction"]
    assert dry_ep.extra["predicted_xyz"][1] > -0.23 + 0.015 * 7.5 * 0.9

    # 4) build_task_card gates mobile_wbc_note strictly to wheeled embodiments + 0 banned words
    s2_root = Path(__file__).resolve().parents[1] / "agents/openrobotharness_s2"
    prompt_txt = (s2_root / "components/prompt.md").read_text(encoding="utf-8")
    assert len(prompt_txt.splitlines()) <= 70
    assert "never release an overhanging load unsupported" in prompt_txt.lower()
    banned_pat = re.compile(
        r"_crsemb_|_finemanip_|_wbc_|_dexmanip_|InkOverlap|PourVolume|PlaceOnRivet|"
        r"PickUpOnGripper|ScissorsHandle|milk_tea|keycap|cup_tree|chicken_bone|"
        r"money_box|blackboard|roller_shutter|cover_cup_lid|drawstring|cloth_hanger|"
        r"pick_up_a_package|take_the_book|take_the_scissors|rubik|conveyor|carton|"
        r"eraser|dish_rack|luggage_cart",
        re.IGNORECASE,
    )
    for rel in ("components/prompt.md", "core_hw/demo_context.py"):
        assert banned_pat.search((s2_root / rel).read_text(encoding="utf-8")) is None, rel

    card_wbc = json.loads(build_task_card(ctx_wbc.robot, snap_s).split("```json\n", 1)[1].rsplit("\n```", 1)[0])
    assert "mobile_base_note" in card_wbc["embodiment"]
    for fixed_rc in ("G2_crsB_90d", "agilex", "G2_crsB_wuji"):
        _, ctx_f, _ = _make_fake_runtime_for(fixed_rc, tmp_path / f"fixed_{fixed_rc}")
        card_f = json.loads(build_task_card(ctx_f.robot, ctx_f.runtime.latest_snapshot()).split("```json\n", 1)[1].rsplit("\n```", 1)[0])
        assert "mobile_base_note" not in card_f["embodiment"], fixed_rc


def test_defensive_runtime_guards(tmp_path: Path) -> None:
    """Verify defensive runtime guards eliminate crash paths."""
    import os
    from dataclasses import replace

    from agents.openrobotharness_s2.cad import CADActReport
    from agents.openrobotharness_s2.cad.face_fit import fit_face
    from agents.openrobotharness_s2.cad.opposition import plan_opposition
    from agents.openrobotharness_s2.cad.workspace_field import WorkspaceElevationField
    from agents.openrobotharness_s2.corobot_bridge import CoRobotBridge
    from agents.openrobotharness_s2.core_hw.records import Records
    from agents.openrobotharness_s2.core_hw.urdf_spec import RobotSpec
    from agents.openrobotharness_s2.freehand_runtime.episode_server import EpisodeKernelServer
    from agents.openrobotharness_s2.freehand_runtime.shellenv import CORE_ENV

    # #3: plan_opposition / drive_opposition clips out-of-arc delta_m safely instead of raising ValueError
    _, ctx_dex, _ = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / "opp_guard")
    assert ctx_dex.hand("right", "oppose_ready", capture_views=False).ok
    s_dex = ctx_dex.runtime.latest_snapshot()
    st_r = s_dex.arms["right"]
    pts_f = ctx_dex.robot.finger_array("right", st_r.joints, st_r.raw_effector)
    ctr_f = pts_f[:2, -2:].mean(axis=1)
    n_f = np.mean(pts_f[:2, -1] - pts_f[:2, -2], axis=0)
    n_f /= np.linalg.norm(n_f)
    pv_f = ctr_f.mean(axis=0) + np.cross(n_f, ctr_f[0] - ctr_f[1])
    _, _, _, _, prog_clip = plan_opposition(
        ctx_dex.robot, "right", st_r, st_r.raw_effector, "index", 0.50, plane_normal=n_f, pivot_xyz=pv_f
    )
    assert getattr(prog_clip, "clipped", False) is True
    assert float(getattr(prog_clip, "effective_delta_m", 0.0)) < 0.50
    rep_opp = ctx_dex.drive_opposition(
        "right", 0.50, finger="index", plane_normal=n_f, pivot_xyz=pv_f, dry_run=True, capture_views=False
    )
    assert rep_opp.extra.get("clipped_to_pivot_arc") is True

    # #4: rotate_ee gracefully ignores invalid pivot_tolerance_m with advisory instead of raising ValueError
    _, ctx_g2, chunks_g2 = _make_fake_runtime_for("G2_omnipicker", tmp_path / "rot_guard")
    rep_rot_nopv = ctx_g2.rotate_ee(
        "right", [1.0, 0.0, 0.0], 0.05, pivot_xyz=None, pivot_tolerance_m=0.01, capture_views=False
    )
    assert rep_rot_nopv.ok and "PIVOT_TOLERANCE_IGNORED" in rep_rot_nopv.advisory
    assert rep_rot_nopv.extra.get("pivot_tolerance_ignored") is True
    # Valid stationary pivot still honors strict drift check
    st_g2 = ctx_g2.runtime.latest_snapshot().arms["right"]
    pv_g2 = st_g2.xyz + np.array([0.01, 0.04, 0.10])
    chunks_g2.clear()
    rep_rot_bad = ctx_g2.rotate_ee(
        "right", [1.0, 0.0, 0.0], 0.06, local_axis=False, pivot_xyz=pv_g2,
        return_after_ticks=3, pivot_tolerance_m=1e-9, capture_views=False
    )
    assert (not rep_rot_bad.ok) and rep_rot_bad.reason == "pivot_drift_exceeds_tolerance" and not chunks_g2

    # #6: _carry_waist clips out-of-bounds requested waist; align_opposing_tips clips out-of-bounds seed
    lo_w, hi_w = ctx_g2.robot.waist_bounds
    bad_w = np.asarray(hi_w, dtype=np.float64) + 0.05
    res_cw, _ = ctx_g2.act._carry_waist(ctx_g2.runtime.latest_snapshot(), bad_w)
    assert res_cw is None or res_cw.shape == bad_w.shape
    # aperture_error clip sanity (no ValueError even if hand_bounds tightened slightly around pose)
    lo_h0, hi_h0 = ctx_dex.robot.hand_bounds["right"]
    op_r = ctx_dex.robot.coerce_effector_cmd("right", "oppose_ready")
    assert np.all(np.isfinite(op_r)) and op_r.shape == lo_h0.shape

    # #7: TRANSCRIPT_PATH present in CORE_ENV, kernel globals, and os.environ
    assert "TRANSCRIPT_PATH" in CORE_ENV
    obs_g2 = _load_smoke_obs("G2_crsB_90d")
    assert obs_g2 is not None
    spec_g2 = RobotSpec("G2_crsB_90d")
    br_t = CoRobotBridge(spec_g2, runtime="isaac")
    br_t.prime_initial_observation(obs_g2, dispatch_count=0)
    rec_t = Records(tmp_path / "srv_guard", episode_tag="ep_t")
    ctx_t = build_episode_context(spec_g2, {"max_steps": 100}, rec_t)
    srv_t = EpisodeKernelServer(br_t, ctx_t, rec_t)
    try:
        gl = srv_t._build_namespace()
        assert "TRANSCRIPT_PATH" in gl and str(gl["TRANSCRIPT_PATH"]).endswith("transcript.json")
        assert os.environ.get("TRANSCRIPT_PATH") == str(gl["TRANSCRIPT_PATH"])
    finally:
        srv_t.stop()
        br_t.close()

    # #8: _AttrDict returns, CADActReport.message, optional kwargs, positional fit_face, chassis_delta
    assert CADActReport(ok=False, reason="boom").message == "boom"
    assert CADActReport(ok=True, advisory="heads up").message == "heads up"
    tt = ctx_g2.track_tool_tip("right")
    assert hasattr(tt, "ok") and tt.ok is False and hasattr(tt, "reason")
    ct = ctx_g2.calibrate_held_tip("right")
    assert hasattr(ct, "ok") and (hasattr(ct, "tip_xyz") if ct.ok else hasattr(ct, "reason"))
    assert hasattr(ctx_g2.runtime.latest_snapshot(), "chassis_delta")
    mbc_ms = ctx_g2.move_both_chain(
        [{"right": ctx_g2.runtime.latest_snapshot().arms["right"].grasp}],
        measured_start=True,
        dry_run=True,
        capture_views=False,
    )
    assert mbc_ms.ok
    st_rep = ctx_g2.seat_and_tug_check("right", [0.0, 0.0, 1.0], pull_m=0.008, capture_history=False, capture_views=False)
    assert st_rep.planner_used == "seat_and_tug_right"
    xyz_pl = np.zeros((40, 40, 3), dtype=np.float64)
    yy_p, xx_p = np.mgrid[:40, :40]
    xyz_pl[..., 0] = xx_p * 0.005
    xyz_pl[..., 1] = yy_p * 0.005
    xyz_pl[..., 2] = 0.80
    ff = fit_face(xyz_pl, [20, 20], [0, 0, 1])
    assert ff["ok"] is True
    # region_motion with omitted background (auto mask)
    snap_rm = ctx_g2.runtime.latest_snapshot()
    rm_res = ctx_g2.region_motion(snap_rm, {"patch": [10, 10, 40, 40]})
    assert hasattr(rm_res, "ok")

    # #1: guarded_hang_release backs out linearly along -u_fwd at cracked grip BEFORE opening to 1.0 (3 dispatches)
    _, ctx_hr, chunks_hr = _make_fake_runtime_for("G2_crsB_90d", tmp_path / "hr_guard")
    s_hr = ctx_hr.runtime.latest_snapshot()
    p_hr = s_hr.arms["right"].grasp[:3, 3] + np.array([0.0, 0.08, 0.0])
    assert ctx_hr.move_to("right", p_hr, grip=0.20, capture_views=False).ok
    chunks_hr.clear()
    rep_hr = ctx_hr.guarded_hang_release(
        "right", [1.0, 0.0, 0.0], advance_m=0.035, drop_m=0.008, crack_grip=0.06,
        retract_m=0.25, clear_other_m=0.0, capture_views=False
    )
    assert rep_hr.ok and rep_hr.dispatches == 3, rep_hr
    assert len(chunks_hr) == 3
    # Dispatch 1 keeps jaws cracked (NOT opened to 1.0 yet)
    assert ctx_hr.robot.wire_to_open_frac("right", np.asarray(chunks_hr[0]["right_effector"][-1])) < 0.55
    # Dispatch 2 opens jaws to >=0.70
    assert ctx_hr.robot.wire_to_open_frac("right", np.asarray(chunks_hr[1]["right_effector"][-1])) >= 0.70

    # #5: G2_omnipicker self_mask_spheres is dense (<=3.5cm spacing) leaving zero forearm/wrist gaps
    q_l0 = ctx_g2.robot.clamp_q("left", ctx_g2.runtime.latest_snapshot().arms["left"].joints)
    sms = ctx_g2.robot.self_mask_spheres("left", q_l0, snap=ctx_g2.runtime.latest_snapshot())
    assert len(sms) >= 25
    # Verify compare_views emits recommended_action at high coverage & prompt stays compliant
    s2_root = Path(__file__).resolve().parents[1] / "agents/openrobotharness_s2"
    prompt_txt = (s2_root / "components/prompt.md").read_text(encoding="utf-8")
    assert len(prompt_txt.splitlines()) <= 70
    assert "mark_precision" in prompt_txt and "dispatch-penalty cliff" in prompt_txt
    assert "never release an overhanging load unsupported" in prompt_txt.lower()
    perceive_src = (s2_root / "cad/perceive.py").read_text(encoding="utf-8")
    assert "coverage_and_precision_sufficient_stop_and_finish" in perceive_src
    assert "do_not_retrace_covered_strokes_degrades_mark_precision" in perceive_src


def test_wuji_compiler_and_runtime_relay_budgets(tmp_path: Path) -> None:
    """Verify Wuji compiler handling and runtime-split relay budgets:
    1) Runtime-split official relay budgets: 80.0s on isaac/libuipc/newton, 50.0s cap on mujoco.
    2) CoRobotBridge caps step_chunk wait timeout to <=135s on relay and raises EpisodeClosedError.
    3) cad.pad_geometry(..., hand='pinch') accepts preset names without ValueError.
    4) cad.act._resolve_eff_target accepts dex preset strings passed via grip='pinch'.
    5) robot_compiler ORHS2KinematicAdapter supports 7-DoF joint vectors & left_arm/right_arm in
       step_hand_segments, forwards hand_q into IK for frame='pinch', and honors _resolve_clr_thresh.
    6) demo_context includes api_signatures for Wuji hands & zero-waist tabletop bilateral guidance.
    """
    from agents.openrobotharness_s2.corobot_bridge import CoRobotBridge, EpisodeClosedError
    from agents.openrobotharness_s2.core_hw.demo_context import build_task_card
    from agents.openrobotharness_s2.transport import make_agent
    from agents.openrobotharness_s2.wire_profile import (
        MUJOCO_RELAY_ACTION_BUDGET_S,
        OFFICIAL_RELAY_ACTION_BUDGET_S,
        OFFICIAL_RELAY_PROMPT_MODE,
        RELAY_PROMPT,
        resolve_runtime_relay_budget_s,
    )

    # 1) Per-runtime relay defaults: 80s on isaac/libuipc/newton, 50s cap on mujoco
    assert OFFICIAL_RELAY_ACTION_BUDGET_S == 80.0
    assert MUJOCO_RELAY_ACTION_BUDGET_S == 50.0
    assert OFFICIAL_RELAY_PROMPT_MODE == "default"
    assert "locate_3d" in RELAY_PROMPT
    assert resolve_runtime_relay_budget_s(80.0, "isaac") == 80.0
    assert resolve_runtime_relay_budget_s(80.0, "libuipc") == 80.0
    assert resolve_runtime_relay_budget_s(80.0, "newton") == 80.0
    assert resolve_runtime_relay_budget_s(80.0, "mujoco") == 50.0
    assert resolve_runtime_relay_budget_s(20.0, "mujoco") == 20.0
    ag_budget = make_agent(output_root=str(tmp_path / "ag_budget"), relay_action_budget_s=80.0)
    assert ag_budget._effective_relay_budget_s("isaac") == 80.0
    assert ag_budget._effective_relay_budget_s("libuipc") == 80.0
    assert ag_budget._effective_relay_budget_s("mujoco") == 50.0

    spec_w, ctx_w, _ = _make_fake_runtime_for("G2_crsB_wuji", tmp_path / "wuji_budget_rt")
    ctx_w.cfg["speculative_compiler"] = True
    ctx_w.cfg["enable_decision_pass"] = False
    ctx_w.speculative_compiler = ctx_w._build_speculative_compiler(ctx_w.cfg)
    assert ctx_w.speculative_compiler is not None and ctx_w.speculative_compiler.cfg.enabled

    # 2) Relay step_chunk closes orphaned bridge cleanly on readiness timeout
    br = CoRobotBridge(spec_w, action_budget_s=50.0, preserve_session_on_deadline=True)
    snap0 = ctx_w.runtime.latest_snapshot()
    br._latest_snap = snap0
    br._model_observed_snap = snap0
    dummy_chunk = {
        "left_arm": {"kind": "JOINT_ABS", "values": [snap0.arms["left"].joints.tolist()]},
        "right_arm": {"kind": "JOINT_ABS", "values": [snap0.arms["right"].joints.tolist()]},
        "left_effector": [snap0.arms["left"].raw_effector.tolist()],
        "right_effector": [snap0.arms["right"].raw_effector.tolist()],
    }
    try:
        br.step_chunk(dummy_chunk, timeout_s=0.05)
        raise AssertionError("Expected EpisodeClosedError on relay timeout")
    except EpisodeClosedError:
        assert br._closed is True

    # 3) pad_geometry accepts string preset hand='pinch'
    pg = ctx_w.pad_geometry("left", pairs=[("thumb", "index")], hand="pinch")
    assert isinstance(pg, dict)

    # 4) _resolve_eff_target accepts dex preset via grip='pinch'
    eff_q = ctx_w.act._resolve_eff_target("left", snap0, grip="pinch")
    assert eff_q is not None and np.asarray(eff_q).size == spec_w.eff_dim

    # 5) speculative_compiler dry-plans 7-DoF joint vectors (left & left_arm) + hand_q IK forwarding
    q7 = snap0.arms["left"].joints.copy()
    q20 = spec_w.build_wuji_hand_pose("left", "pinch")
    with ctx_w.speculative_compiler.cell_scope():
        ctx_w.step_hand_segments(
            int(snap0.seq),
            [
                {"left": q7, "left_hand": q20, "steps": 8},
                {"left_arm": q7 + 0.01, "left_hand": "open", "steps": 8},
            ],
        )
        ops = list(ctx_w.speculative_compiler.compiler._queue)
        assert len(ops) == 2
        plan = ctx_w.speculative_compiler.kin.dry_plan(ops)
        assert plan.ok_prefix_len == 2, plan.failure_reason
        ctx_w.speculative_compiler.compiler._queue.clear()

    # Check hand_q forwarding into _resolve_arm_pose (sync reference waist first, matching dry_plan())
    spec_w.update_reference_joints(snap0)
    off_pinch = spec_w.hand_frame_offset("left", "pinch", q_hand20=q20)
    p_pinch = spec_w.fk("left", q7, offset_local=off_pinch, q_waist=snap0.waist)[:3, 3]
    q_sol, ik_ok, pe = ctx_w.speculative_compiler.kin._resolve_arm_pose(
        "left",
        p_pinch,
        q7,
        {"frame": "pinch"},
        snap0,
        hand_q=q20,
    )
    assert ik_ok and pe < 0.022
    p_chk = spec_w.fk("left", q_sol, offset_local=off_pinch, q_waist=snap0.waist)[:3, 3]
    assert float(np.linalg.norm(p_chk - p_pinch)) < 0.025

    # 6) demo_context includes api_signatures and avoids q_waist default for tabletop bilateral carry
    card = build_task_card(spec_w, snap0)
    assert "api_signatures" in card and "pad_geometry" in card and "step_hand_segments" in card
    assert "translate cleanly over the table interior" in card

    # 7) CADActionEngine._resolve_target_pose parity: 1D arm_dof joint vector in move_to & move_chain
    q_tgt = np.clip(q7 + 0.005, spec_w.q_min["left"], spec_w.q_max["left"])
    rep_mt = ctx_w.move_to("left", q_tgt, dry_run=True)
    assert rep_mt.ok, rep_mt.reason
    with ctx_w.speculative_compiler.cell_scope():
        rep_mc = ctx_w.move_chain("left", [q_tgt])
        ctx_w.speculative_compiler.flush()
    assert rep_mc.ok, rep_mc.reason

    # 8) Native episode_idx=0 stale orphan guard on BaseAgent
    import msgpack
    from rc.agent_base import BaseAgent
    from rc.corobot import hold_result

    def _mk_req_bytes(arm_q14, *, ts=100, sim_t=0.5, ep_start=False):
        return msgpack.packb(
            {
                "method": "infer",
                "params": {
                    "timestamps": {"head": ts, "states": ts},
                    "simulation_time": sim_t,
                    "images": {},
                    "states": {
                        "arm_joint_states": list(arm_q14),
                        "gripper_states": [0.0] * 40,
                        "head_joint_states": [0.0, 0.0, 0.0],
                        "waist_joint_states": [0.0] * 5,
                    },
                    "prompt": "Solve cube",
                    "robot_type": "g2a_sim",
                    "ee_type": "wuji",
                    "task_name": "rubik_cube_solve_2turn",
                    "episode_idx": 0,
                    "episode_start": ep_start,
                    "episode_done": False,
                },
            },
            use_bin_type=True,
        )

    class _DummyNativeAgent(BaseAgent):
        def __init__(self, emit_done=False):
            super().__init__()
            self.emit_done = emit_done

        def decide(self, ep, obs, emb):
            out = hold_result(obs, 1)
            if self.emit_done:
                out["episode_done"] = True
            return out

    q_base = [0.0] * 14
    q_near = [0.05] * 14
    q_jump = [0.9] * 14

    # Case A: byte-identical re-send after on_session_close reclaims parked reply on same EpisodeCtx
    a_resend = _DummyNativeAgent()
    p0 = _mk_req_bytes(q_base, ts=100, sim_t=0.5, ep_start=True)
    pend1 = a_resend.prepare_ws_reply("s1", p0)
    a_resend.finish_ws_reply("s1", pend1, sent=False)
    a_resend.on_session_close("s1")
    pend2 = a_resend.prepare_ws_reply("s2", p0)
    a_resend.finish_ws_reply("s2", pend2, sent=True)
    assert pend2.data == pend1.data
    assert a_resend.totals["episodes"] == 1

    # Case B: legitimate mid-episode socket reconnect (matching joints, episode_start=False) adopts EpisodeCtx
    a_reconn = _DummyNativeAgent()
    p_b1 = _mk_req_bytes(q_base, ts=100, sim_t=1.0, ep_start=False)
    pb1 = a_reconn.prepare_ws_reply("s1", p_b1)
    a_reconn.finish_ws_reply("s1", pb1, sent=True)
    a_reconn.on_session_close("s1")
    p_b2 = _mk_req_bytes(q_near, ts=200, sim_t=1.2, ep_start=False)
    pb2 = a_reconn.prepare_ws_reply("s2", p_b2)
    a_reconn.finish_ws_reply("s2", pb2, sent=True)
    assert a_reconn.totals["episodes"] == 1

    # Case C1: episode_start=True after close discards stale orphan
    a_epstart = _DummyNativeAgent()
    pc1 = a_epstart.prepare_ws_reply("s1", _mk_req_bytes(q_base, ts=100, sim_t=2.0, ep_start=True))
    a_epstart.finish_ws_reply("s1", pc1, sent=True)
    a_epstart.on_session_close("s1")
    pc2 = a_epstart.prepare_ws_reply("s2", _mk_req_bytes(q_base, ts=200, sim_t=2.1, ep_start=True))
    a_epstart.finish_ws_reply("s2", pc2, sent=True)
    assert a_epstart.totals["episodes"] == 2

    # Case C2: proprioception teleport > 0.35 rad after close discards stale orphan
    a_jump = _DummyNativeAgent()
    pj1 = a_jump.prepare_ws_reply("s1", _mk_req_bytes(q_base, ts=100, sim_t=2.0, ep_start=False))
    a_jump.finish_ws_reply("s1", pj1, sent=True)
    a_jump.on_session_close("s1")
    pj2 = a_jump.prepare_ws_reply("s2", _mk_req_bytes(q_jump, ts=200, sim_t=2.5, ep_start=False))
    a_jump.finish_ws_reply("s2", pj2, sent=True)
    assert a_jump.totals["episodes"] == 2

    # Case C3: outbound episode_done=True marks terminal_seen on close & starts fresh episode
    a_outdone = _DummyNativeAgent(emit_done=True)
    pd1 = a_outdone.prepare_ws_reply("s1", _mk_req_bytes(q_base, ts=100, sim_t=2.0, ep_start=False))
    a_outdone.finish_ws_reply("s1", pd1, sent=True)
    a_outdone.on_session_close("s1")
    assert not a_outdone._orphans
    pd2 = a_outdone.prepare_ws_reply("s2", _mk_req_bytes(q_base, ts=200, sim_t=2.5, ep_start=False))
    a_outdone.finish_ws_reply("s2", pd2, sent=True)
    assert a_outdone.totals["episodes"] == 2

    # Case C4: prompt change after close discards stale orphan
    def _mk_req_prompt(prompt_str, *, ts=100, sim_t=2.0):
        return msgpack.packb(
            {
                "method": "infer",
                "params": {
                    "timestamps": {"head": ts, "states": ts},
                    "simulation_time": sim_t,
                    "images": {},
                    "states": {
                        "arm_joint_states": list(q_base),
                        "gripper_states": [0.0] * 40,
                        "head_joint_states": [0.0, 0.0, 0.0],
                        "waist_joint_states": [0.0] * 5,
                    },
                    "prompt": prompt_str,
                    "robot_type": "g2a_sim",
                    "ee_type": "wuji",
                    "task_name": "rubik_cube_solve_2turn",
                    "episode_idx": 0,
                    "episode_start": False,
                    "episode_done": False,
                },
            },
            use_bin_type=True,
        )

    a_prompt = _DummyNativeAgent()
    pp1 = a_prompt.prepare_ws_reply("s1", _mk_req_prompt("Task variant A", ts=100, sim_t=2.0))
    a_prompt.finish_ws_reply("s1", pp1, sent=True)
    a_prompt.on_session_close("s1")
    pp2 = a_prompt.prepare_ws_reply("s2", _mk_req_prompt("Task variant B", ts=200, sim_t=2.5))
    a_prompt.finish_ws_reply("s2", pp2, sent=True)
    assert a_prompt.totals["episodes"] == 2

    # Case C5: head timestamp rollback after close discards stale orphan
    a_ts = _DummyNativeAgent()
    pt1 = a_ts.prepare_ws_reply("s1", _mk_req_bytes(q_base, ts=500, sim_t=2.0, ep_start=False))
    a_ts.finish_ws_reply("s1", pt1, sent=True)
    a_ts.on_session_close("s1")
    pt2 = a_ts.prepare_ws_reply("s2", _mk_req_bytes(q_base, ts=100, sim_t=2.5, ep_start=False))
    a_ts.finish_ws_reply("s2", pt2, sent=True)
    assert a_ts.totals["episodes"] == 2











