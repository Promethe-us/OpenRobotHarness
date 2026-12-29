<p align="right"><strong>English</strong> | <a href="README_zh.md">中文</a></p>

# OpenRobotHarness Season II (RoboColiseum)

> [!IMPORTANT]
> **This repository contains the evaluation code submitted to RoboColiseum. The full project and App will be open-sourced before 2027.**

A multi-embodiment, multi-backend generalist embodied agent (`openrobotharness_s2`) and pre-execution action compiler (`robot_compiler`) for **RoboColiseum Season II**.

## Results (RoboColiseum Season II)

![RoboColiseum Season II Leaderboard](assets/robocoliseum.png)

According to the [official report](https://mp.weixin.qq.com/s/SR2s4cyMzUyl_9gxZTH3xQ), OpenRobotHarness scored >50 on all four tracks with an overall average of **60.21** (surpassing GPT-Ada at 58.40). Across 50 tasks, 44 achieved at least one single-run 100 score and 31 reached ≥50% end-to-end success rate (E2E SR).

| Track (`--track`) | Configs | Embodiments | Score | E2E SR |
|---|---:|---|---:|---:|
| `finemanip` (Precision Manipulation) | 8 | `G2_crsB_90d` | **74.39** | **73.13%** |
| `wbc` (Whole-Body Control) | 8 | `G2_crsB_90d_wbc` | **60.14** | **46.88%** |
| `crsemb` (Cross-Embodiment) | 24 | `agilex` / `arx` / `G1_omnipicker` / `G2_omnipicker` | **54.39** | **46.67%** |
| `dexmanip` (Dexterous Manipulation) | 10 | `G2_crsB_wuji` | **51.91** | **44.67%** |
| **Overall** | **50** | **7 embodiments** | **60.21** | — |

## Method

![OpenRobotHarness Method & Architecture](assets/cover-paper.svg)

- **Persistent Python REPL (Code-as-Policy)**: Combines three-view RGB-D and proprioception via `cad.*` for grounding, planning, execution, and closed-loop verification.
- **Multi-embodiment Kinematics & Grounding**: Unifies FK/IK, grippers, 20-DoF dexterous hands, and whole-body control across 7 embodiments and 4 backends (`isaac` / `libuipc` / `mujoco` / `newton`), paired with depth geometry and `SAM3` / `RoMaV2` for 3D localization.
- **Pre-execution Batch Compiler & Relay Budget**: `robot_compiler` runs AST splitting, IK/OBB dry-run checks, and batch fusion before dispatch to lower dispatch counts; reply budgets are automatically set to `80s` (`50s` for MuJoCo).

## Reproduction & Usage

### 1. Install Dependencies

```bash
cd robocoliseum
uv venv .venv-fh --python 3.12   # or: python3.12 -m venv .venv-fh
source .venv-fh/bin/activate
pip install numpy scipy opencv-python-headless pillow pin msgpack websockets httpx pyyaml pytest
```

### 2. Environment Variables

```bash
export REPO_ROOT="$(cd .. && pwd)"
export PYTHONPATH="${REPO_ROOT}/robocoliseum:${REPO_ROOT}:${PYTHONPATH:-}"

export LLM_API="responses"
export LLM_BASE_URL="https://api.openai.com/v1"
export LLM_MODEL="<MODEL_NAME>"
export LLM_API_KEY="<YOUR_API_KEY>"
export LLM_REASONING_EFFORT="xhigh"

# Optional
export SAM3_URL="http://127.0.0.1:18300"
export ROMAV2_URL="http://127.0.0.1:18320"
# export LLM_PROXY="http://127.0.0.1:7890"
```

> Cloud tunnel evaluation does not require a local simulator. Before running local URDF/kinematics tests or local simulation, check out the matching upstream Genie Sim source under `third_party/genie_sim/`.

### 3. Run Evaluation

```bash
cd "${REPO_ROOT}/robocoliseum"

# Local evaluation (--output-root must be under <REPO_ROOT>/local_run/; --track: dexmanip/finemanip/crsemb/wbc/all)
.venv-fh/bin/python scripts/season2_harness_eval.py \
  --config g2crsbwuji_dexmanip_cover_cup_lid \
  --gpus 0 --base-port 9200 \
  --output-root "${REPO_ROOT}/local_run/s2_smoke"

.venv-fh/bin/python scripts/season2_harness_eval.py \
  --track all --gpus 0,1,2,3,4,5 --base-port 9300 --resume \
  --output-root "${REPO_ROOT}/local_run/s2_full_all50"

# Standalone WebSocket server
scripts/rc run --agent agents.openrobotharness_s2.transport:make_agent --serve ws://0.0.0.0:8999

# Official cloud tunnel evaluation
export CHALLENGE_EMAIL="<YOUR_EMAIL>" CHALLENGE_PASSWORD="<YOUR_PASSWORD>"
scripts/rc login && scripts/rc quota
scripts/rc run --agent agents.openrobotharness_s2.transport:make_agent
```

### 4. Unit Tests

```bash
cd "${REPO_ROOT}"
PY="${REPO_ROOT}/robocoliseum/.venv-fh/bin/python"
"$PY" -m pytest -q robot_compiler/tests/test_robot_compiler.py
"$PY" -m pytest -q robocoliseum/tests/test_openrobotharness_s2.py
```
