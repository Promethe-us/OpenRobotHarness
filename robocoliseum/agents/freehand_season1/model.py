"""XPolicyLab entry point for FreeHand embodied policies."""

from __future__ import annotations

import sys
from pathlib import Path

_POLICY_ROOT = Path(__file__).resolve().parent
if str(_POLICY_ROOT) not in sys.path:
    sys.path.insert(0, str(_POLICY_ROOT))

from XPolicyLab.model_template import ModelTemplate  # noqa: E402

from xpl_bridge.adapter import PolicyHost  # noqa: E402


class Model(ModelTemplate):
    """XPolicyLab policy adapter wrapping the FreeHand runtime."""

    def __init__(self, deploy_cfg):
        super().__init__()
        self.host = PolicyHost(dict(deploy_cfg))
        self.model = self.host

    def reset(self):
        return self.host.reset()

    def update_obs(self, obs):
        return self.host.update_obs(obs)

    def get_action(self):
        return self.host.get_action()

    def on_trial_end(self, result=None):
        return self.host.on_trial_end(result)

    def update_obs_batch(self, obs_list):
        if len(obs_list) != 1:
            raise ValueError("One environment per policy server (eval_batch: false)")
        return self.update_obs(obs_list[0])

    def get_action_batch(self, env_idx_list=None):
        if env_idx_list is not None and list(env_idx_list) != [0]:
            raise ValueError("Only environment index 0 is supported")
        return [self.get_action()]
