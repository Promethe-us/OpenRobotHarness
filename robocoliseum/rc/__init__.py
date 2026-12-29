"""RoboColiseum (Genie Sim CoRobot) integration layer for local inference agents.

Package layout:
  corobot.py     MessagePack CoRobot request/response codec + response validation
  embodiment.py  Per-embodiment joint layout and gripper conventions (wire <-> semantic)
  tunnel.py      Official challenge tunnel client, wired to an agent object
  agent_base.py  Agent base class: session/episode lifecycle, request coalescing, deadline
  platform.py    robocoliseum.ai HTTP API helpers (login / quota / submit / poll / ranking)

Sources of truth: genie_sim `benchmark/policy/corobotpolicy.py` and `utils/name_utils.py`
(pinned under third_party/genie_sim), and the official challenge skills.
"""

__version__ = "0.1.0"
