"""Local stand-ins for the platform, used to test an agent without spending submission quota.

  MockWorld   protocol-level stand-in for PiEnv + the checker tree: 30 Hz joint tracking,
              checkers every 30 steps, per-stage StepOut, and the official dispatch budget.
  build_payload  the simulator's `get_payload` (MessagePack, optional depth + calibration).
  SimClient   the simulator's WebSocket *client* side (CoRobotPolicy.infer) for an agent
              running in plain CoRobot *server* mode.
  TunnelGateway  the tunnel wire protocol (dial, warmup/ready, session_open/close, framing,
              120 s answer timeout with re-send, drain).

It is not a physics simulator: the arm is a fixed linear map from joints to a gripper point,
so scores here say nothing about manipulation quality. They do verify protocol, timing and
dispatch accounting end to end.
"""

from __future__ import annotations

import asyncio
import json
import math
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import msgpack
import numpy as np

from .corobot import CAMERAS, validate_result
from .embodiment import SEASON_I_EMBODIMENT, Embodiment

STEP_HZ = 30
STEP_DT = 1.0 / STEP_HZ
SIM_INFER_TIMEOUT_S = 120.0  # CoRobotPolicy: answer deadline, then the same request is re-sent
MAX_RESEND = 30
SETTLE_STEPS = 30  # PiEnv waits up to 1 s for the arm to settle before the next observation

# Season I instruction-following pick tasks: llm_task/<task>/<n>/problems.json
PICK_STAGES = (("Follow", 200), ("PickUpOnGripper", 200))


def budget_baseline(step_out: int) -> int:
    """geniesim_benchmark.plugins.output_system.policy_budget.policy_budget_baseline."""
    baseline = step_out // 30
    if baseline == 0:
        raise ValueError("policy budget baseline rounds to zero")
    return max(1, baseline * 4 // 5)


def budget_factor(step_out: int, count: int) -> float:
    """1.0 within budget, then twice-proportional excess, floored at 0 (assess_policy_budget)."""
    baseline = budget_baseline(step_out)
    return max(0, min(baseline, 3 * baseline - 2 * count)) / baseline


def _jpeg(rgb: np.ndarray, quality: int = 95) -> dict:
    import cv2

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return {"encoding": "JPEG", "image_data": buf.tobytes(), "height": rgb.shape[0], "width": rgb.shape[1]}


def _depth(depth_m: np.ndarray, seed: int = 0) -> dict:
    limit = np.where(depth_m <= 1.0, 0.02, 0.03)
    noisy = depth_m * (1.0 + np.random.default_rng(seed).uniform(-limit, limit, depth_m.shape))
    mm = np.clip(np.nan_to_num(noisy) * 1000.0, 0, np.iinfo(np.uint16).max).astype("<u2")
    return {"encoding": "RAW_UINT16", "image_data": mm.tobytes(), "height": mm.shape[0], "width": mm.shape[1]}


@dataclass
class Box:
    name: str
    xyz: list[float]  # world centre of the base
    size: list[float]
    color: tuple[int, int, int]


class ToyScene:
    """Analytic pinhole render of a table plane with axis-aligned boxes (plumbing tests only)."""

    def __init__(self, seed: int = 0, head_xyz=(0.0, 0.0, 1.55), width: int = 640, height: int = 400):
        rng = np.random.default_rng(seed)
        self.table_z = 0.80
        self.fx = self.fy = 400.0
        self.width, self.height = width, height
        self.grid = rng.integers(70, 110, size=(400, 400, 3), dtype=np.uint8)  # 1 px = 1 cm texture
        self.cam = np.array(head_xyz, dtype=float)  # optical centre, +z down, x right, y forward-away
        colors = [(200, 30, 30), (30, 160, 40), (40, 70, 200), (220, 190, 30)]
        self.boxes = [
            Box(f"block_{c}", [float(x), float(y), self.table_z + 0.02], [0.04, 0.04, 0.04], colors[i % 4])
            for i, (x, y) in enumerate([(-0.15, -0.10), (0.10, 0.05), (0.0, 0.20), (0.25, -0.15)])
            for c in [i]
        ]

    def render(self, cam_xyz=None, quat_wxyz=(1.0, 0.0, 0.0, 0.0), grippers=()) -> tuple[np.ndarray, np.ndarray]:
        """RGB + depth (m, distance to image plane) for a camera looking straight down (-z)."""
        cam = self.cam if cam_xyz is None else np.asarray(cam_xyz, dtype=float)
        u, v = np.meshgrid(np.arange(self.width) - self.width / 2, np.arange(self.height) - self.height / 2)
        x = cam[0] + u * (cam[2] - self.table_z) / self.fx
        y = cam[1] + v * (cam[2] - self.table_z) / self.fy
        depth = np.full(x.shape, cam[2] - self.table_z, dtype=np.float32)
        rgb = np.zeros(x.shape + (3,), dtype=np.uint8)
        xi = np.clip(((x + 2.0) * 100).astype(int), 0, self.grid.shape[1] - 1)
        yi = np.clip(((y + 2.0) * 100).astype(int), 0, self.grid.shape[0] - 1)
        rgb[:] = self.grid[yi, xi]
        for box in list(self.boxes) + list(grippers):
            top = box.xyz[2] + box.size[2] / 2
            scale = (cam[2] - top) / self.fx
            bx = cam[0] + u * scale
            by = cam[1] + v * scale
            inside = (np.abs(bx - box.xyz[0]) < box.size[0] / 2) & (np.abs(by - box.xyz[1]) < box.size[1] / 2) & (top < cam[2])
            depth[inside] = cam[2] - top
            rgb[inside] = box.color
        return rgb, depth

    def calibration(self, cam_xyz, base_xyz=(0.0, 0.0, 0.0)) -> dict:
        """Pinhole calibration in the base_link frame (optical axes +x right, +y down, +z forward)."""
        # optical (+x right, +y down, +z forward=down) -> base (x forward, y left, z up): fixed rotation
        optical_to_frame = np.array([[0.0, 0.0, 1.0, cam_xyz[0]], [1.0, 0.0, 0.0, cam_xyz[1]], [0.0, -1.0, 0.0, cam_xyz[2]], [0.0, 0.0, 0.0, 1.0]])
        return {
            "available": True, "model": "pinhole", "width": self.width, "height": self.height,
            "fx": self.fx, "fy": self.fy, "cx": self.width / 2, "cy": self.height / 2,
            "distortion": [0.0] * 8, "frame": "base_link", "units": "m",
            "optical_to_frame": optical_to_frame.tolist(), "depth_kind": "distance_to_image_plane",
            "depth_scale_m": 0.001, "rgb_depth_aligned": True,
        }


@dataclass
class StageResult:
    name: str
    step_out: int
    score: int  # 1 success, 0 fail
    dispatches: int
    steps: int
    factor: float


@dataclass
class MockWorld:
    """State of one episode plus the checker/budget bookkeeping of task_benchmark.evaluate_episode."""

    prompt: str = "Right arm picks up red block on the table"
    task_name: str = "pick_block_color"
    stages: tuple = PICK_STAGES
    emb: Embodiment = SEASON_I_EMBODIMENT
    scene: ToyScene = field(default_factory=ToyScene)
    track_alpha: float = 0.25  # first-order joint tracking per 1/30 s step
    max_joint_step: float = 0.10  # rad per step (~3 rad/s)
    fixture_images: dict | None = None  # real JPEGs from genie_sim's corobot_payload.pkl
    seed: int = 0

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self._layout = [list(box.xyz) for box in self.scene.boxes]
        self.base = np.array([0.0, 0.0, 1.05])  # right-gripper point at zero joints
        self.jmap = rng.normal(0.0, 1.5, size=(3, 7))  # crude joints -> gripper-point map (small joint moves)
        self.target_block = self.scene.boxes[0]
        self.reset()

    # ------------------------------------------------------------------ state
    def eef(self, side: str = "right") -> np.ndarray:
        q = self.arm[7:] if side == "right" else self.arm[:7]
        return self.base + self.jmap @ q

    def reset(self) -> None:
        self.arm = np.array([0.0] * 14)
        self.arm_target = self.arm.copy()
        self.grip_wire = [-0.785, -0.785]  # open on G2_omnipicker
        self.grip_target = list(self.grip_wire)
        self.waist, self.head = [0.0] * 5, [0.0] * 3
        self.current_step = 0
        self.dispatch_count = 0
        self.stage_index = 0
        self.stage_start_count = 0
        self.stage_start_step = 0
        self.stage_score: list[int] = []
        self.results: list[StageResult] = []
        self.terminal_sent = False
        self.done = False
        self.attached = False
        self.need_depth = True  # depth starts enabled; each reply decides the next request
        self.history: dict | None = None
        self.snapshot_id = 0
        for box, home in zip(self.scene.boxes, self._layout):  # every episode starts from the same scene
            box.xyz = list(home)
        self.initial_z = self.target_block.xyz[2]

    def _unit(self, side: int) -> float:
        return self.emb.unit_from_wire(self.grip_wire[side])

    # ------------------------------------------------------------------ checkers
    def _follow(self) -> bool:
        p, o = self.eef("right"), self.target_block.xyz
        return abs(p[0] - o[0]) <= 0.05 and abs(p[1] - o[1]) <= 0.10 and abs(p[2] - o[2]) <= 0.05

    def _pickup(self) -> bool:
        p, o = self.eef("right"), self.target_block.xyz
        if not self.attached and self._unit(1) < 0.15 and np.linalg.norm(p - o) < 0.08:
            self.attached = True
        if self.attached:
            self.target_block.xyz = list(p - np.array([0.0, 0.0, 0.03]))
        return self.target_block.xyz[2] - self.initial_z > 0.02 and np.linalg.norm(p - o) < 0.2

    def _check(self, name: str) -> bool:
        return {"Follow": self._follow, "PickUpOnGripper": self._pickup}.get(name, lambda: False)()

    def _tick(self) -> None:
        if self.done or self.stage_index >= len(self.stages):
            return
        name, step_out = self.stages[self.stage_index]
        passed = self._check(name)
        timed_out = self.current_step - self.stage_start_step >= step_out
        if passed or timed_out:
            count = self.dispatch_count - self.stage_start_count
            self.results.append(StageResult(name, step_out, int(passed), count, self.current_step - self.stage_start_step,
                                            budget_factor(step_out, count) if passed else 0.0))
            self.stage_score.append(int(passed))
            self.stage_index += 1
            self.stage_start_count = self.dispatch_count
            self.stage_start_step = self.current_step
            if self.stage_index >= len(self.stages):
                self.done = True

    # ------------------------------------------------------------------ stepping
    def apply(self, result: dict[str, Any]) -> int:
        """Consume one ordinary response like CoRobotPolicy.infer + _parse_result."""
        horizon = validate_result(result, self.emb.arm_dof, self.emb.effector_dim)
        left = np.asarray(result["left_arm"]["values"], dtype=float)
        if result["left_arm"].get("kind", "JOINT_ABS") == "EEF_ABS":
            raise ValueError("mock world only consumes JOINT_ABS")
        self._left_rows, self._right_rows = left, np.asarray(result["right_arm"]["values"], dtype=float)
        self._grip_rows = np.asarray(result["left_effector"], dtype=float)[:, 0], np.asarray(result["right_effector"], dtype=float)[:, 0]
        waist = result.get("waist")
        self._waist_rows = np.asarray(waist["values"] if isinstance(waist, dict) else waist, dtype=float) if waist else None
        self.need_depth = bool(result.get("need_depth", False))
        self.history = result.get("history") if isinstance(result.get("history"), dict) else None
        self.dispatch_count += 1
        return horizon

    def step(self, i: int) -> None:
        self.arm_target = np.concatenate([self._left_rows[i], self._right_rows[i]])
        self.grip_target = [float(self._grip_rows[0][i]), float(self._grip_rows[1][i])]
        delta = np.clip(self.arm_target - self.arm, -self.max_joint_step, self.max_joint_step)
        self.arm = self.arm + self.track_alpha * delta
        self.grip_wire = [g + 0.5 * (t - g) for g, t in zip(self.grip_wire, self.grip_target)]
        self.current_step += 1
        if self.current_step % 30 == 0:
            self._tick()
        if self.attached:  # keep the held box under the gripper between ticks
            self.target_block.xyz = list(self.eef("right") - np.array([0.0, 0.0, 0.03]))

    def settle(self) -> None:
        for _ in range(SETTLE_STEPS):  # not counted against StepOut (PiEnv._wait_arm_settled)
            if np.max(np.abs(self.arm - self.arm_target)) < 1e-2 and all(abs(g - t) < 1e-2 for g, t in zip(self.grip_wire, self.grip_target)):
                return
            self.arm = self.arm + self.track_alpha * np.clip(self.arm_target - self.arm, -self.max_joint_step, self.max_joint_step)
            self.grip_wire = [g + 0.5 * (t - g) for g, t in zip(self.grip_wire, self.grip_target)]

    def advance(self, result: dict[str, Any]) -> None:
        """Replay one accepted chunk exactly like the evaluate_episode loop."""
        horizon = self.apply(result)
        for i in range(horizon):
            self.step(i)
            if self.done:
                break
        self.settle()

    # ------------------------------------------------------------------ payloads
    def _images(self) -> dict[str, dict]:
        images: dict[str, dict] = {}
        if self.fixture_images:
            for cam in CAMERAS:
                images[cam] = {**self.scene_images_record(cam), "snapshot_id": f"cap-{self.snapshot_id}"}
        else:
            l, r = self.eef("left"), self.eef("right")
            gl = Box("grip_l", [float(l[0]), float(l[1]), float(l[2])], [0.08, 0.06, 0.02], (150, 150, 150))
            gr = Box("grip_r", [float(r[0]), float(r[1]), float(r[2])], [0.08, 0.06, 0.02], (90, 90, 90))
            rgb, depth = self.scene.render(grippers=(gl, gr))
            images["head"] = {**_jpeg(rgb), "snapshot_id": f"cap-{self.snapshot_id}"}
            for cam, g in (("hand_left", gl), ("hand_right", gr)):
                wrgb, wdepth = self.scene.render(cam_xyz=g.xyz[:2] + [g.xyz[2] + 0.25])
                images[cam] = {**_jpeg(wrgb), "snapshot_id": f"cap-{self.snapshot_id}"}
        if self.need_depth:
            for cam in CAMERAS:
                depth_img = self._depth_for(cam)
                if depth_img is not None:
                    images[cam + "_depth"] = {**depth_img, "snapshot_id": f"cap-{self.snapshot_id}"}
        return images

    def scene_images_record(self, cam: str) -> dict:
        rec = dict(self.fixture_images[cam])
        if self.need_depth:
            rec["calibration"] = self.scene.calibration(self.scene.cam)
        return rec

    def _depth_for(self, cam: str) -> dict | None:
        if self.fixture_images:
            _, depth = self.scene.render()
            return _depth(depth, self.seed + self.snapshot_id)
        return None

    def payload(self, episode_idx: int = 0) -> bytes:
        self.snapshot_id += 1
        ts = time.time_ns()
        images = self._images()
        l, r = self.eef("left"), self.eef("right")
        pose = lambda p: {"position": [float(v) for v in p], "orientation": [0.0, 0.0, 0.0, 1.0]}  # noqa: E731
        params = {
            "timestamps": {"head": ts, "states": ts},
            "images": images,
            "states": {
                "head_joint_states": list(self.head),
                "arm_joint_states": [float(v) for v in self.arm],
                "waist_joint_states": list(self.waist),
                "gripper_states": list(self.grip_wire),
                "end_pose": {"base_link": {"left_arm": pose(l), "right_arm": pose(r)},
                             "arm_base_link": {"left_arm": pose(l), "right_arm": pose(r)}},
            },
            "prompt": self.prompt,
            "robot_type": self.emb.robot_type,
            "ee_type": self.emb.ee_type,
            "task_name": self.task_name,
            "episode_idx": episode_idx,
            "episode_done": False,
        }
        return msgpack.packb({"method": "infer", "params": params}, use_bin_type=True)

    def terminal_payload(self, episode_idx: int = 0) -> bytes:
        raw = msgpack.unpackb(self.payload(episode_idx), raw=False)
        raw["params"]["episode_done"] = True
        return msgpack.packb(raw, use_bin_type=True)

    def summary(self) -> dict:
        e2e = int(all(self.stage_score) and len(self.stage_score) == len(self.stages))
        within = all(r.dispatches <= budget_baseline(r.step_out) for r in self.results)
        process = sum(r.score * r.factor for r in self.results)
        return {"stages": [r.__dict__ for r in self.results], "dispatches": self.dispatch_count,
                "steps": self.current_step, "e2e": e2e, "process": process, "bonus_eligible": bool(e2e and within)}


def load_fixture_payload(pkl_path: str) -> dict:
    """Read genie_sim's bundled scripts/corobot_payload.pkl (plain data; no numpy, no classes)."""
    import pickle

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)  # verified by pickletools: dicts/lists/bytes/floats only
    return data["payload"] if isinstance(data, dict) and "payload" in data else data


def fixture_images(pkl_path: str) -> dict:
    params = load_fixture_payload(pkl_path)["params"]
    return {cam: {"encoding": rec["encoding"], "image_data": rec["image_data"], "height": rec["height"], "width": rec["width"]}
            for cam, rec in params["images"].items()}


# ---------------------------------------------------------------- simulator-side client
class SimClient:
    """Drives one MockWorld against an agent over a plain CoRobot WebSocket (the simulator's side)."""

    def __init__(self, world: MockWorld, *, resend: bool = True, infer_timeout: float = SIM_INFER_TIMEOUT_S):
        self.world, self.resend, self.infer_timeout = world, resend, infer_timeout
        self.infer_latencies: list[float] = []

    def run(self, ws, episode_idx: int = 0) -> dict:
        w = self.world
        w.reset()
        while not w.done:
            payload = w.payload(episode_idx)
            t0 = time.monotonic()
            for attempt in range(MAX_RESEND):
                ws.send(payload)
                try:
                    raw = ws.recv(timeout=self.infer_timeout)
                    break
                except TimeoutError:
                    if not self.resend:
                        raise
                    print(f"[sim] no answer within {self.infer_timeout:.0f}s; re-sending the same observation")
            else:
                raise RuntimeError("inference unavailable after retries")
            self.infer_latencies.append(time.monotonic() - t0)
            envelope = msgpack.unpackb(raw, raw=False)
            if envelope.get("error"):
                raise RuntimeError(f"server error: {envelope['error']}")
            w.advance(envelope["result"])
        ws.send(w.terminal_payload(episode_idx))  # episode_done notification; reply is not a dispatch
        ws.recv(timeout=self.infer_timeout)
        return w.summary()


def run_against_ws(world: MockWorld, url: str, episodes: int = 1) -> list[dict]:
    from websockets.sync.client import connect

    summaries = []
    with connect(url, compression=None, max_size=None, open_timeout=15) as ws:
        client = SimClient(world)
        for episode_idx in range(episodes):
            summaries.append(client.run(ws, episode_idx))
    return summaries


# ------------------------------------------------------------------- tunnel gateway
def encode_frame(session_id: str, payload: bytes) -> bytes:
    sid = session_id.encode()
    return struct.pack(">I", len(sid)) + sid + payload


def decode_frame(frame: bytes) -> tuple[str, bytes]:
    (sid_len,) = struct.unpack(">I", frame[:4])
    if sid_len > len(frame) - 4:
        raise ValueError("tunnel: data frame malformed (sid_len out of bounds)")
    return frame[4 : 4 + sid_len].decode(), frame[4 + sid_len :]


class TunnelGateway:
    """WebSocket server speaking the challenge tunnel (see challenge-run-agent appendix A)."""

    def __init__(self, *, token: str, job_uuid: str, parallelism: int = 1, make_world: Callable[[], Any] | None = None,
                 episodes_per_session: int = 1, infer_timeout: float = SIM_INFER_TIMEOUT_S, resend: bool = True,
                 resend_new_sid: bool = True, log: Callable[[str], None] = print):
        self.token, self.job_uuid, self.parallelism = token, job_uuid, parallelism
        self.make_world = make_world or MockWorld
        self.episodes_per_session = episodes_per_session
        self.infer_timeout, self.resend, self.log = infer_timeout, resend, log
        # The real relay closes its upstream connection at its response timeout; the simulator then
        # reconnects and the gateway issues a NEW session id for the byte-identical request.
        self.resend_new_sid = resend_new_sid
        self.resends = 0
        self.live: set[str] = set()
        self.summaries: list[dict] = []
        self.url = ""

    @staticmethod
    def _query(request) -> dict[str, str]:
        from urllib.parse import parse_qs, urlsplit

        return {k: v[0] for k, v in parse_qs(urlsplit(request.path).query).items()}

    def process_request(self, connection, request):
        """HTTP-phase checks: a bad token/job is a 401 before the upgrade, as on the real gateway."""
        from http import HTTPStatus

        query = self._query(request)
        if request.headers.get("Authorization", "") != f"Bearer {self.token}" or query.get("job") != self.job_uuid:
            return connection.respond(HTTPStatus.UNAUTHORIZED, "unauthorized")
        return None

    async def handler(self, ws) -> None:
        agent_id = self._query(ws.request).get("agent", "")
        if agent_id in self.live or len(self.live) >= self.parallelism:
            # Capacity exhaustion cannot 429 after the upgrade: close at once.
            await ws.close(code=4409, reason="parallelism cap")
            return
        self.live.add(agent_id)
        self.log(f"[gw] agent {agent_id[:8]} connected ({len(self.live)}/{self.parallelism} slots)")
        try:
            await ws.send(json.dumps({"type": "warmup"}))
            if json.loads(await ws.recv()).get("type") != "ready":
                await ws.close(code=4001, reason="expected ready")
                return
            self.log("[gw] state RUNNING")
            for _ in range(self.episodes_per_session):
                sid = f"sess-{int(time.time() * 1000)}-{len(self.summaries)}"
                await ws.send(json.dumps({"type": "session_open", "session_id": sid}))
                summary = await self._serve_session(ws, sid)
                self.summaries.append(summary)
                await ws.send(json.dumps({"type": "session_close", "session_id": sid}))
                self.log(f"[gw] session done: {json.dumps(summary)}")
            await ws.send(json.dumps({"type": "drain"}))
            self.log("[gw] drain sent")
        finally:
            self.live.discard(agent_id)

    async def _serve_session(self, ws, sid: str) -> dict:
        world = self.make_world()
        world.reset()
        while not world.done:
            sid, raw = await self._roundtrip(ws, sid, world.payload())
            world.advance(msgpack.unpackb(raw, raw=False)["result"])
        await self._roundtrip(ws, sid, world.terminal_payload())
        return world.summary()

    async def _roundtrip(self, ws, sid: str, payload: bytes) -> tuple[str, bytes]:
        """Send one request, return (session id used for the answer, response bytes)."""
        for _ in range(MAX_RESEND):
            await ws.send(encode_frame(sid, payload))
            try:
                frame = await asyncio.wait_for(ws.recv(), self.infer_timeout)
                got_sid, got_payload = decode_frame(frame)  # the relay strips framing before the simulator sees it
                assert got_sid == sid, f"session id mismatch: {got_sid!r} != {sid!r}"
                return sid, got_payload
            except TimeoutError:
                if not self.resend:
                    raise
                self.resends += 1
                if self.resend_new_sid:
                    self.log(f"[gw] no answer within {self.infer_timeout:.0f}s; relay dropped the route, re-sending under a new session id")
                    await ws.send(json.dumps({"type": "session_close", "session_id": sid}))
                    sid = f"{sid}-r{self.resends}"
                    await ws.send(json.dumps({"type": "session_open", "session_id": sid}))
                else:
                    self.log(f"[gw] no answer within {self.infer_timeout:.0f}s; re-sending")
        raise RuntimeError("agent never answered")


async def serve_gateway(gateway: TunnelGateway, host: str = "127.0.0.1", port: int = 0):
    """`async with await serve_gateway(...).__anext__()` style: yields the gateway with `.url` set."""
    import websockets

    async with websockets.serve(gateway.handler, host, port, process_request=gateway.process_request) as server:
        gateway.url = f"ws://{host}:{server.sockets[0].getsockname()[1]}/api/challenge/tunnel"
        yield gateway
