<p align="right"><a href="README.md">English</a> | <strong>中文</strong></p>

# OpenRobotHarness Season II（RoboColiseum）

> [!IMPORTANT]
> **本 repo 是 RoboColiseum 提交的测评代码，完整项目和 App 我们将在 2027 年前开源。**

面向 **RoboColiseum Season II** 的多本体、多后端通用具身推理代理（`openrobotharness_s2`）与预执行动作编译器（`robot_compiler`）。

## 效果（Season II 官方成绩）

![RoboColiseum Season II 官方榜单](assets/robocoliseum.png)

据[官方报道](https://mp.weixin.qq.com/s/SR2s4cyMzUyl_9gxZTH3xQ)，OpenRobotHarness 在四大赛道均分全部超过 50，总均分 **60.21**（超过 GPT-Ada 的 58.40）；50 个任务中 44 个至少取得一次单局 100 分，31 个端到端成功率（E2E SR）≥ 50%。

| 赛道 (`--track`) | 配置数 | 本体 | 得分 | E2E SR |
|---|---:|---|---:|---:|
| `finemanip`（精细操作） | 8 | `G2_crsB_90d` | **74.39** | **73.13%** |
| `wbc`（全身协同） | 8 | `G2_crsB_90d_wbc` | **60.14** | **46.88%** |
| `crsemb`（跨本体迁移） | 24 | `agilex` / `arx` / `G1_omnipicker` / `G2_omnipicker` | **54.39** | **46.67%** |
| `dexmanip`（灵巧手操作） | 10 | `G2_crsB_wuji` | **51.91** | **44.67%** |
| **总均分** | **50** | **7 种本体** | **60.21** | — |

## 方法

![OpenRobotHarness 方法与架构概览](assets/cover-paper.svg)

- **持久 Python REPL（Code-as-Policy）**：结合三视角 RGB-D 与本体状态调用 `cad.*` 完成测量、规划、执行与闭环校验。
- **多本体运动学与视觉定位**：统一封装 7 种本体及 4 类物理后端（`isaac` / `libuipc` / `mujoco` / `newton`）的 FK/IK、夹爪/20-DoF 灵巧手与全身协同，配合深度几何与 `SAM3` / `RoMaV2` 进行 3D 定位。
- **预执行批编译与 Relay 预算**：`robot_compiler` 在下发前完成 AST 分段、IK/OBB 干跑校验与动作批融合以降低 dispatch 次数；回包预算按后端自动设为 `80s`（MuJoCo `50s`）。

## 复现与运行

### 1. 安装依赖

```bash
cd robocoliseum
uv venv .venv-fh --python 3.12   # 或 python3.12 -m venv .venv-fh
source .venv-fh/bin/activate
pip install numpy scipy opencv-python-headless pillow pin msgpack websockets httpx pyyaml pytest
```

### 2. 配置环境变量

```bash
export REPO_ROOT="$(cd .. && pwd)"
export PYTHONPATH="${REPO_ROOT}/robocoliseum:${REPO_ROOT}:${PYTHONPATH:-}"

export LLM_API="responses"
export LLM_BASE_URL="https://api.openai.com/v1"
export LLM_MODEL="<MODEL_NAME>"
export LLM_API_KEY="<YOUR_API_KEY>"
export LLM_REASONING_EFFORT="xhigh"

# 可选
export SAM3_URL="http://127.0.0.1:18300"
export ROMAV2_URL="http://127.0.0.1:18320"
# export LLM_PROXY="http://127.0.0.1:7890"
```

> 云端隧道评测无需本地仿真器；本地运行 URDF/运动学测试或本地仿真前，需先在 `third_party/genie_sim/` 检出对应版本的上游 Genie Sim 源码。

### 3. 运行测评

```bash
cd "${REPO_ROOT}/robocoliseum"

# 本地测评（--output-root 须位于 <REPO_ROOT>/local_run/；--track 支持 dexmanip/finemanip/crsemb/wbc/all）
.venv-fh/bin/python scripts/season2_harness_eval.py \
  --config g2crsbwuji_dexmanip_cover_cup_lid \
  --gpus 0 --base-port 9200 \
  --output-root "${REPO_ROOT}/local_run/s2_smoke"

.venv-fh/bin/python scripts/season2_harness_eval.py \
  --track all --gpus 0,1,2,3,4,5 --base-port 9300 --resume \
  --output-root "${REPO_ROOT}/local_run/s2_full_all50"

# 独立 WebSocket 服务
scripts/rc run --agent agents.openrobotharness_s2.transport:make_agent --serve ws://0.0.0.0:8999

# 官方云端隧道评测
export CHALLENGE_EMAIL="<YOUR_EMAIL>" CHALLENGE_PASSWORD="<YOUR_PASSWORD>"
scripts/rc login && scripts/rc quota
scripts/rc run --agent agents.openrobotharness_s2.transport:make_agent
```

### 4. 单元测试

```bash
cd "${REPO_ROOT}"
PY="${REPO_ROOT}/robocoliseum/.venv-fh/bin/python"
"$PY" -m pytest -q robot_compiler/tests/test_robot_compiler.py
"$PY" -m pytest -q robocoliseum/tests/test_openrobotharness_s2.py
```
