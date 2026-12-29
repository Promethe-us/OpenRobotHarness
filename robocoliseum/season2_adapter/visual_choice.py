"""Opt-in visual three-way Wuji experiment. Proposals are VLM supplied, never dispatched here."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from agents.freehand_season1.freehand_runtime.agent import image_part
from season1_adapter.context import ContextBudgetExceeded, fingerprint, retain
from season1_adapter.runtime import FreehandActor as ImageActor
from .control import FIELDS
from .runtime import FreehandActor as Season2Actor

COLORS = {"A": (255, 70, 55), "B": (40, 220, 100), "C": (65, 130, 255)}
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
PROPOSAL_OPS = {"joints", "hand", "coordinated", "move"}


def project_base_point(point, calibration):
    """Project base_link xyz only under verified undistorted aligned pinhole data."""
    c = calibration
    if not c.get("available") or c.get("model") != "pinhole" or c.get("frame") != "base_link" or c.get("units") != "m":
        raise ValueError("unknown: unsupported calibration convention")
    if c.get("rgb_depth_aligned") is not True or c.get("depth_kind") != "distance_to_image_plane":
        raise ValueError("unknown: unsupported calibration convention")
    if any(float(d) != 0 for d in c.get("distortion", [])):
        raise ValueError("unknown: nonzero distortion requires rectification")
    T = np.asarray(c.get("optical_to_frame"), float)
    intr = np.asarray([c.get(k, np.nan) for k in ("fx", "fy", "cx", "cy")], float)
    if (T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1])
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1., atol=1e-5)
            or not np.isfinite(intr).all() or min(intr[:2]) <= 0):
        raise ValueError("unknown: invalid optical transform")
    optical = np.linalg.inv(T) @ np.r_[np.asarray(point, float), 1.]
    x, y, z = optical[:3]
    if not np.isfinite([x, y, z]).all() or z <= 0:
        raise ValueError("unknown: landmark is not in front of camera")
    fx, fy, cx, cy = intr
    uv = np.array([fx * x / z + cx, fy * y / z + cy])
    width, height = int(c.get("width", 0)), int(c.get("height", 0))
    if not np.isfinite(uv).all() or width <= 0 or height <= 0 or not (0 <= uv[0] < width and 0 <= uv[1] < height):
        raise ValueError("unknown: projected landmark outside image")
    return uv.tolist()


def _png(image):
    output = io.BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()


def _render_views(snapshot, candidates):
    camera = snapshot.camera("head")
    with Image.open(io.BytesIO(camera.rgb)) as src:
        original = src.convert("RGB")
    w, h = original.size
    views = {}
    for option in ("A", "B", "C"):
        view = original.copy()
        draw = ImageDraw.Draw(view)
        color = COLORS[option]
        candidate = candidates[option]
        label = f"{option} · PREDICTED, NOT OBSERVED"
        draw.rectangle((0, 0, min(w - 1, 270), 24), fill=(20, 20, 20))
        draw.text((7, 5), label, fill=color)
        if not candidate["valid"]:
            draw.text((10, 35), "INVALID · no action", fill=color)
        else:
            for side, points in candidate["pixels"].items():
                for finger, uv in points.items():
                    x, y = int(round(uv[0])), int(round(uv[1]))
                    r = 6
                    draw.ellipse((x-r, y-r, x+r, y+r), fill=color, outline="white", width=1)
                    draw.text((x + 7, y - 6), f"{side[0].upper()}{FINGERS.index(finger)+1}",
                              fill=color, stroke_width=1, stroke_fill="black")
        views[option] = _png(view)
    canvas = Image.new("RGB", (w * 2, h * 2), "#17191d")
    draw = ImageDraw.Draw(canvas)
    panels = [(0, 0, "Original RGB", None), (w, 0, "A · red prediction", "A"),
              (0, h, "B · green prediction", "B"), (w, h, "C · blue prediction", "C")]
    for ox, oy, title, option in panels:
        panel = original if option is None else Image.open(io.BytesIO(views[option]))
        canvas.paste(panel, (ox, oy))
        draw.rectangle((ox, oy, ox + min(w - 1, 220), oy + 24), fill=(20, 20, 20))
        draw.text((ox + 7, oy + 5), title, fill="white")
        if option is not None:
            draw.text((ox + 7, oy + 27), "PREDICTED · NOT OBSERVED", fill=COLORS[option])
        if option is not None:
            panel.close()
    return bytes(camera.rgb), views, _png(canvas)


class VisualChoiceActor(Season2Actor):
    """Two-turn proposal/choice stage followed by the ordinary Season II policy."""

    def __init__(self, root, control, connection=None):
        super().__init__(root, control, connection)
        self.choice_snapshot = None
        self.candidates = {}
        self.choice_phase = "propose"
        self.choice_done = False
        self.choice_images = ()
        self._validated_proposals = None
        self.visual_dir = Path(self.state_dir) / "visual_choice"
        self.prompt += "\n\nVISUAL MULTIPLE-CHOICE EXPERIMENT. First make exactly one bash call with JSON command {\"op\":\"propose\",\"candidates\":{\"A\":COMMAND,\"B\":COMMAND,\"C\":COMMAND}}. Each COMMAND must be one concrete action object using only joints, hand, coordinated, or move; horizon must be 1. Use the current measured state and official robot capabilities. No prose, extra fields, wait, waist, or chassis. These are proposals only and are not executed. After the tool returns the labeled image comparison, make exactly one bash call {\"op\":\"choose\",\"id\":\"A\"} (or B, C, none). This proposal/choice round is one-shot for the episode. After choose returns, NEVER propose or choose again. Continue only with ordinary Season II robot ops using fresh measured feedback, e.g. {\"op\":\"joints\",\"side\":\"left\",\"values\":[7 absolute radians],\"horizon\":1}, {\"op\":\"hand\",\"side\":\"left\",\"values\":[20 absolute hand values],\"horizon\":1}, coordinated(...), move(...), observe, fk, locate, wait, or an explicit finish. The points in images are FK model predictions from each validated emitted endpoint, not observed marks or simulator truth. The original RGB and predicted overlays are labeled separately.\n"
        self.control.log({"event": "visual_choice_actor", "mode": "opt_in", "proposal_source": "bounded_vlm_tool_call"})

    def _proposal_plans(self, proposals):
        if not isinstance(proposals, dict) or set(proposals) != {"A", "B", "C"}:
            raise ValueError("proposal must contain exactly A, B, and C")
        control, snap = self.control, self.control.snapshot
        if snap is not self.choice_snapshot:
            raise ValueError("proposal snapshot changed")
        cached = {}
        for option in ("A", "B", "C"):
            command = proposals[option]
            if not isinstance(command, dict) or command.get("op") not in PROPOSAL_OPS or set(command) - FIELDS[command["op"]]:
                raise ValueError("candidate command outside proposal capabilities")
            if command.get("horizon") != 1 or type(command.get("horizon")) is not int:
                raise ValueError("each candidate requires horizon 1")
            rows = control.plan(command)
            horizon = control.validate(rows)
            if horizon != 1 or any(len(rows[k]["values"] if isinstance(rows[k], dict) else rows[k]) != 1
                                    for k in ("left_arm", "right_arm", "left_effector", "right_effector")):
                raise ValueError("candidate must be exactly one validated row")
            if set(rows) != {"left_arm", "right_arm", "left_effector", "right_effector"}:
                raise ValueError("candidate cannot move waist or chassis")
            arms = np.r_[rows["left_arm"]["values"][-1], rows["right_arm"]["values"][-1]]
            hands = np.r_[rows["left_effector"][-1], rows["right_effector"][-1]]
            # All ten official pad-link FK points use the final emitted arm and hand joints.
            pixels = {}
            for side in ("left", "right"):
                arm_offset, hand_offset = (0, 0) if side == "left" else (7, 20)
                hand_model = control.hand_models[side]
                pad_local, _ = hand_model.fk(hands[hand_offset:hand_offset+20], snap)
                arm_transform = hand_model.base_model.fk(arms[arm_offset:arm_offset+7], snap.waist, hands)[0]
                base_points = pad_local @ arm_transform[:3, :3].T + arm_transform[:3, 3]
                pixels[side] = {finger: project_base_point(point, self._camera_calibration)
                                for finger, point in zip(FINGERS, base_points)}
            cached[option] = {"valid": True, "command": copy.deepcopy(command), "rows": copy.deepcopy(rows),
                             "pixels": pixels, "extrapolation": "predicted from final emitted arm and hand joints"}
        return cached

    def _post_choice_correction(self, reason):
        """Bounded state-aware handoff after the single visual round is complete."""
        observation = self.control.observe()
        correction = "The visual proposal/choice round is complete and cannot be repeated. Use one ordinary Season II operation from fresh measured feedback: {\"op\":\"joints\",\"side\":\"left\",\"values\":[7 absolute arm radians],\"horizon\":1}, {\"op\":\"hand\",\"side\":\"left\",\"values\":[20 absolute hand values],\"horizon\":1}, {\"op\":\"coordinated\",\"left_arm\":[7],\"right_arm\":[7],\"left_hand\":[20],\"right_hand\":[20],\"horizon\":1}, {\"op\":\"move\",\"side\":\"left\",\"frame\":\"base_link\",\"link\":\"configured_endpoint\",\"xyz\":[3],\"rotation\":[[3],[3],[3]],\"horizon\":1}, observe, fk, locate, wait, or explicit finish. Do not send propose or choose again."
        self.queue_message(correction, self.fresh_images())
        return json.dumps({"status": "continue_planning", "dispatched": False,
                           "reason": reason, "task_success": "unknown",
                           "observation": observation, "correction": correction}, allow_nan=False)

    def response_contract(self, calls, reply):
        try:
            if len(calls) != 1 or calls[0].get("name") != "bash" or calls[0].get("invalid"):
                raise ValueError("one structured call required")
            envelope = self.decode(calls[0].get("arguments") or "{}")
            if set(envelope) != {"command", "description"} or not isinstance(envelope["command"], str):
                raise ValueError("command envelope invalid")
            command = self.decode(envelope["command"])
            if self.choice_phase == "propose":
                if set(command) != {"op", "candidates"} or command.get("op") != "propose":
                    raise ValueError("propose A/B/C before choosing")
                self.candidates = self._proposal_plans(command["candidates"])
                self._validated_proposals = json.dumps(command, sort_keys=True, separators=(",", ":"))
                return "accept", ""
            if self.choice_phase == "choose":
                if set(command) != {"op", "id"} or command.get("op") != "choose" or command.get("id") not in ("A", "B", "C", "none"):
                    raise ValueError("choose exactly one ID A, B, C, or none")
                return "accept", ""
            # Once the single visual round is complete, a repeated proposal/choice is
            # a recoverable model-state error, not an output-contract failure.
            if command.get("op") in {"propose", "choose"}:
                return "retry", self._post_choice_correction("visual_choice_round_already_completed")
            return super().response_contract(calls, reply)
        except (ValueError, TypeError, KeyError, OverflowError, np.linalg.LinAlgError) as exc:
            return "retry", json.dumps({"error": "invalid_visual_choice_call", "dispatched": False,
                                         "reason": str(exc) if str(exc) in {"proposal snapshot changed", "candidate must be exactly one validated row", "candidate cannot move waist or chassis", "each candidate requires horizon 1"} else "use the required exact proposal/choice schema and valid robot limits"})

    def _make_visuals(self):
        camera = self.choice_snapshot.camera("head")
        raw, views, comparison = _render_views(self.choice_snapshot, self.candidates)
        self.visual_dir.mkdir(parents=True, exist_ok=True)
        (self.visual_dir / "original.png").write_bytes(raw)
        for option, data in views.items():
            (self.visual_dir / f"{option}.png").write_bytes(data)
        comparison_path = self.visual_dir / "comparison.png"
        comparison_path.write_bytes(comparison)
        parts = [image_part(raw), image_part(comparison)]
        if any(part is None for part in parts):
            raise ValueError("visual-choice image encoding unavailable")
        self.choice_images = tuple(fingerprint(part) for part in parts)
        self.control.log({"event": "visual_choice_proposals", "snapshot": self.choice_snapshot.token,
                          "candidates": {k: {"valid": v["valid"], "command": v["command"], "rows": v["rows"],
                                             "prediction_basis": v["extrapolation"]} for k, v in self.candidates.items()},
                          "original_png": str(self.visual_dir / "original.png"),
                          "candidate_pngs": {k: str(self.visual_dir / f"{k}.png") for k in views},
                          "comparison_png": str(comparison_path), "camera": "head", "wrist_views_used_for_projection": False,
                          "landmarks_are": "FK predictions, not observed camera marks"})
        self.choice_phase = "choose"
        self.queue_message("Validated A/B/C action proposals are shown in the attached original and comparison images. Choose one ID or none. Marks are predicted FK landmarks, not observed marks.", parts)

    def sending(self, body, key, cache_points=None):
        if self.choice_phase == "choose" and not self.choice_done and self.choice_images:
            indices = [i for i, item in enumerate(body.get(key, []))
                       if any(fingerprint(part) in self.choice_images for part in item.get("content", [])
                              if isinstance(part, dict) and part.get("type") == "input_image")]
            if not indices:
                raise ContextBudgetExceeded("protected current visual-choice image missing before send")
            bounded, metadata = retain(body, key, self.cfg, pinned=indices)
            self.items = retain({"input": self.items}, "input", self.cfg, pinned=indices)[0]["input"]
            kept = {fingerprint(part) for item in bounded[key] for part in item.get("content", [])
                    if isinstance(part, dict) and part.get("type") == "input_image"}
            if not set(self.choice_images).issubset(kept):
                raise ContextBudgetExceeded("protected current visual-choice image cannot fit; request not sent")
            body.clear(); body.update(bounded); self.control.log(metadata)
            return super(ImageActor, self).sending(body, key, cache_points)
        return super().sending(body, key, cache_points)

    def tool_bash(self, args, n):
        command = self.decode(args.get("command", "{}"))
        if self.choice_phase == "propose":
            canonical = json.dumps(command, sort_keys=True, separators=(",", ":"))
            if canonical != self._validated_proposals or command.get("op") != "propose":
                return json.dumps({"error": "proposal_not_validated", "dispatched": False})
            if self.control.snapshot is not self.choice_snapshot or any(x is not None for x in (self.control.pending, self.control.queued, self.control.dispatched)):
                return json.dumps({"error": "proposal_snapshot_stale_or_action_outstanding", "dispatched": False})
            self._make_visuals()
            return json.dumps({"proposals_validated": ["A", "B", "C"], "dispatched": False,
                               "next": "choose exactly one candidate ID or none"})
        if self.choice_phase == "done":
            if command.get("op") in {"propose", "choose"}:
                return self._post_choice_correction("visual_choice_round_already_completed")
            return super().tool_bash(args, n)
        if self.choice_phase == "choose":
            choice = command.get("id") if command.get("op") == "choose" else None
            if set(command) != {"op", "id"} or choice not in ("A", "B", "C", "none"):
                return json.dumps({"error": "invalid_choice", "dispatched": False})
            if choice == "none":
                self.choice_done = True; self.choice_phase = "done"
                self.control.log({"event": "visual_choice_selected", "snapshot": self.choice_snapshot.token,
                                  "selection": "none", "dispatch_index": None})
                return json.dumps({"selected": "none", "dispatched": False})
            candidate = self.candidates.get(choice)
            if candidate is None or not candidate["valid"]:
                return json.dumps({"error": "candidate_unavailable", "dispatched": False})
            c = self.control
            with c.condition:
                if c.snapshot is not self.choice_snapshot or any(x is not None for x in (c.pending, c.queued, c.dispatched)):
                    return json.dumps({"error": "choice_snapshot_stale_or_action_outstanding", "dispatched": False})
                rows = copy.deepcopy(candidate["rows"])
                c.validate(rows)
                dispatch_index = getattr(self, "_visual_dispatch_index", 0)
                self._visual_dispatch_index = dispatch_index + 1
                c.log({"event": "visual_choice_selected", "snapshot": c.snapshot.token,
                       "selection": choice, "dispatch_index": dispatch_index, "rows": rows,
                       "approved_proposal": candidate["command"]})
            self.choice_done = True; self.choice_phase = "done"
            result = c.execute_chunk(rows)
            return json.dumps({"selected": choice, "dispatched": True, "dispatch_index": dispatch_index,
                               "report": result.get("report"), "observation": result.get("observation")}, allow_nan=False)
        return super().tool_bash(args, n)

    def start_episode(self):
        try:
            control = self.control
            snap = control.snapshot
            if control.config.identity != "G2_crsB_wuji" or control.config.runtime != "isaac":
                raise ValueError("visual choice requires Isaac Wuji")
            if any(x is not None for x in (control.pending, control.queued, control.dispatched)):
                raise ValueError("visual choice requires no outstanding action")
            camera = snap.camera("head")
            calibration = json.loads(camera.calibration_json)
            if not camera.rgb or camera.rgb_id is None or calibration.get("snapshot_id") != camera.rgb_id:
                raise ValueError("unknown: RGB/calibration snapshot IDs do not match")
            self.choice_snapshot = snap
            self._camera_calibration = calibration
            self.visual_dir.mkdir(parents=True, exist_ok=True)
            (self.visual_dir / "original.png").write_bytes(bytes(camera.rgb))
            original = image_part(camera.rgb)
            if original is None:
                raise ValueError("head RGB image encoding unavailable")
        except Exception as exc:
            self.control.log({"event": "visual_choice_aborted", "type": type(exc).__name__})
            self.control.finish("visual choice proposal setup failed")
            return
        if self._closed or self.thread is not None:
            raise RuntimeError("actor cannot be restarted or reused")
        self._last_camera_batch = None
        self.take_pending()
        self.wall_timer = threading.Timer(max(.01, self.episode_deadline_monotonic-time.monotonic()), self.expire)
        self.wall_timer.daemon = True; self.wall_timer.start()
        def work():
            try:
                observation = {**self.initial_observation(), "visual_choice": "First propose three concrete validated candidate commands; no action has been dispatched"}
                self.items = [self.provider.user([{"type": "input_text", "text": json.dumps(observation, allow_nan=False)}, original])]
                self.save_transcript()
                while True:
                    status, summary = self.run_turn(interactive=True)
                    if status == "stopped_max_turns":
                        self._check_cancel(); continue
                    break
                self.save_meta()
                self.control.log({"event": "actor_finished", "status": status, "summary": summary})
                self.end_planning("completed" if status == "replied" else "aborted", "explicit_completed" if status == "replied" else status)
            except ContextBudgetExceeded:
                self.end_planning("aborted", "context_budget_exceeded")
            except Exception as exc:
                self.control.log({"event": "actor_error", "type": type(exc).__name__})
                self.end_planning("aborted", "runtime_failure")
        self.thread = threading.Thread(target=work, daemon=True, name="visual-choice-season2")
        self.thread.start()


def make_agent(*, robot_config, runtime, **kwargs):
    """Isolated opt-in Season II runner entry point; default factory is unchanged."""
    from .transport import Season2Agent
    from .media_recorder import MediaRecorder

    class VisualChoiceAgent(Season2Agent):
        def on_episode_start(self, ep, obs):
            super().on_episode_start(ep, obs)
            recorder = MediaRecorder(ep.meta["directory"] / "task_camera", source="task_camera")
            ep.meta["visual_recorder"] = recorder
            entry = recorder.record(obs, dispatch_index=None)
            ep.meta["log"]({"event": "visual_choice_camera_frame", "frame_index": entry["frame_index"],
                            "dispatch_index": None, "source": "task_camera"})

        def terminal_result(self, ep, obs, emb):
            dispatch_index = max(0, ep.dispatches - 1) if ep.dispatches else None
            entry = ep.meta["visual_recorder"].record(obs, dispatch_index=dispatch_index)
            ep.meta["log"]({"event": "visual_choice_camera_frame", "frame_index": entry["frame_index"],
                            "dispatch_index": dispatch_index, "source": "task_camera", "terminal": True})
            return super().terminal_result(ep, obs, emb)

        def decide(self, ep, obs, emb):
            if ep.dispatches > 1:
                dispatch_index = ep.dispatches - 2
                entry = ep.meta["visual_recorder"].record(obs, dispatch_index=dispatch_index)
                ep.meta["log"]({"event": "visual_choice_camera_frame", "frame_index": entry["frame_index"],
                                "dispatch_index": dispatch_index, "source": "task_camera"})
            return super().decide(ep, obs, emb)

    return VisualChoiceAgent(robot_config=robot_config, runtime=runtime,
                             actor_factory=VisualChoiceActor, **kwargs)
