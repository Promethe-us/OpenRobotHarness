"""Minimal agent: holds the observed joint state. Smoke tests and protocol checks only."""

from __future__ import annotations

from rc.agent_base import BaseAgent, EpisodeCtx
from rc.corobot import Observation, hold_result
from rc.embodiment import Embodiment


class HoldAgent(BaseAgent):
    name = "hold"

    def __init__(self, horizon: int = 30, **kw):
        super().__init__(**kw)
        self.horizon = int(horizon)

    def decide(self, ep: EpisodeCtx, obs: Observation, emb: Embodiment) -> dict:
        return hold_result(obs, self.horizon)
