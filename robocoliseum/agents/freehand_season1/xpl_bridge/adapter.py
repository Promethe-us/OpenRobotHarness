"""XPolicyLab host adapter (standard observation/action interface only)."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import traceback
from typing import Any

from core_hw.state import STATUS_KEY
from .bridge import Bridge

POLICY_ROOT = Path(__file__).resolve().parents[1]
ARM_DIM = [6, 6]
EE_DIM = [1, 1]
DEFAULT_POLL_S = 1800.0  # ALG: bridge action wait timeout (s)
DEFAULT_RPC_SLICE_S = 45.0  # ALG: XPolicyLab RPC poll slice (s)
DEFAULT_WRAP_UP_S = 30.0  # ALG: episode thread join timeout (s)


def hold_still(obs: dict[str, Any]) -> dict[str, list[float]]:
    state = obs.get("state") or {}
    action: dict[str, list[float]] = {}
    for key, value in state.items():
        if key.endswith("_arm_joint_state") or key.endswith("_ee_joint_state"):
            vals = value.tolist() if hasattr(value, "tolist") else list(value)
            action[key] = [float(v) for v in vals]
    return action


class PolicyHost:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = dict(cfg or {})
        self.poll_s = float(self.cfg.get("poll_s") or self.cfg.get("request_timeout_s") or DEFAULT_POLL_S)
        self.rpc_slice_s = float(self.cfg.get("rpc_slice_s") or DEFAULT_RPC_SLICE_S)
        self.wrap_up_s = float(self.cfg.get("wrap_up_s") or DEFAULT_WRAP_UP_S)
        env_res = (
            os.environ.get("OPENROBOTHARNESS_RESULT_DIR")
            or os.environ.get("ROBODOJO_RESULT_DIR")
            or self.cfg.get("result_dir")
            or "results"
        )
        root = Path(env_res).expanduser()
        self.result_dir = root if root.is_absolute() else POLICY_ROOT / root
        self.last_step_limit: int | None = None
        self.bridge = Bridge(self.poll_s, rpc_slice_s=self.rpc_slice_s)
        self.thread: threading.Thread | None = None
        self.last_obs: dict[str, Any] = {}
        self.cached_detail = ""
        self.episodes = 0

        action_type = self.cfg.get("action_type")
        if action_type not in (None, "", "joint"):
            raise ValueError(f"Expected joint action_type, got {action_type!r}")

    def _enrich_obs(self, obs: dict[str, Any]) -> tuple[dict[str, Any], int, int | None, dict[str, Any]]:
        raw_add = obs.get("additional_info")
        add_info = dict(raw_add) if isinstance(raw_add, dict) else {}
        status = dict(add_info.get(STATUS_KEY) or {})

        step = int(self.bridge.actions_out)
        status["step"] = step

        step_limit = status.get("step_limit")
        if step_limit is None:
            step_limit = self.last_step_limit
            if step_limit is not None:
                status["step_limit"] = step_limit
        else:
            step_limit = int(step_limit)
            self.last_step_limit = step_limit

        if "pictures_behind" not in status:
            status["pictures_behind"] = 1

        extra_info = obs.get("extra_info")
        detail = str(extra_info.get("detailed_instruction") or "").strip() if isinstance(extra_info, dict) else ""
        if detail:
            self.cached_detail = detail
        elif self.cached_detail:
            detail = self.cached_detail
        if detail:
            status["detailed_instruction"] = detail

        add_info[STATUS_KEY] = status
        enriched = dict(obs)
        enriched["additional_info"] = add_info

        rec_info: dict[str, Any] = {"step": step, "step_limit": step_limit, "pictures_behind": status["pictures_behind"]}
        for k in ("task_name", "seed", "eval_seed", "layout"):
            val = status.get(k) if status.get(k) is not None else self.cfg.get(k)
            if val is not None:
                rec_info[k] = val
        return enriched, step, step_limit, rec_info

    def reset(self) -> None:
        self.bridge.abandon()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(self.wrap_up_s)
        self.last_obs = {}
        self.last_step_limit = None
        self.cached_detail = ""
        self.bridge = Bridge(self.poll_s, rpc_slice_s=self.rpc_slice_s)
        self.thread = None

    def update_obs(self, obs: dict[str, Any]) -> None:
        self.last_obs = obs
        enriched, step, step_limit, rec_info = self._enrich_obs(obs)
        self.bridge.offer_obs(enriched)
        if step_limit is not None and step_limit > 0 and step >= step_limit:
            self.bridge.conclude({"step": step, "step_limit": step_limit, "ended_by_env": True})
        if self.thread is None:
            self.episodes += 1
            self.thread = threading.Thread(
                target=self._run_episode,
                args=(self.bridge, rec_info),
                name=f"freehand-episode-{self.episodes}",
                daemon=True,
            )
            self.thread.start()

    def get_action(self) -> list:
        return self.bridge.next_actions(hold_fn=lambda: hold_still(self.last_obs))

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
        payload = {
            "step": int(self.bridge.actions_out),
            "step_limit": self.last_step_limit,
            "ended_by_env": not self.bridge._finished,
            **dict(result or {}),
        }
        self.bridge.conclude(payload)
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(self.wrap_up_s)
        return True

    def _run_episode(self, bridge: Bridge, info: dict[str, Any]) -> None:
        try:
            from freehand_runtime.episode_runner import play

            play(bridge, info, self.cfg, self.result_dir)
        except Exception:  # noqa: BLE001
            print("[FreeHandPolicy] episode failed:\n" + traceback.format_exc(), flush=True)
        finally:
            bridge.finish()
