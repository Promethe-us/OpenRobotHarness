# RoboColiseum × 本地推理 agent —— 评测环境

RoboColiseum（AgiBot Genie Sim 3.x）的通用协议、隧道与评测工具。
平台侧仿真在云端跑，本机只需要一个通过隧道回答观测的推理服务。

## 目录

| 路径 | 内容 |
|---|---|
| `.venv/` | Python 3.12：`websockets` `msgpack` `numpy` `opencv` `scipy` + 官方 `geniesim_cli` 3.6.0 |
| `rc/corobot.py` | CoRobot MessagePack 编解码、响应校验（与 `CoRobotPolicy._parse_result` 等价） |
| `rc/embodiment.py` | 机体注册表：关节布局、夹爪线上值 ↔ 语义开合度 |
| `rc/agent_base.py` | `BaseAgent`：session/episode 生命周期、重复请求合并、决策 deadline 兜底 |
| `rc/tunnel.py` | 官方隧道客户端（原样加载自 `challenge-route-inference` skill）+ 普通 CoRobot 服务模式 |
| `rc/platform.py` | `robocoliseum.ai/api/challenge` 封装，状态文件与官方 skills 通用 |
| `rc/mock.py` | 本地 mock 世界 + mock 隧道网关（验证协议/时序/dispatch 记账，不是物理仿真） |
| `rc/cli.py`, `scripts/rc` | 命令行入口 |
| `agents/hold.py` | 最小 agent（原地保持），用于冒烟与协议检查 |
| `fixtures/` | `.msgpack`（relay warm-up / 测试）与 `.pkl`（官方 `check_inference.py`）请求样本 |
| `tests/test_rc.py` | 12 个用例：官方 fixture 往返、官方校验器、夹爪约定、预算公式、生命周期、WS/隧道端到端 |
| `docs/platform-skills/` | 官方 skills 索引文档 |
| `state/`, `runs/` | 凭证/作业状态（0600）与 agent 日志 |
| `../.zcode/skills/` | 官方 `challenge-*` skills（工作区作用域，已可被 ZCode 发现） |
| `../third_party/genie_sim` | 官方仿真器源码，pinned `3e8c871`（v3.6.0），只读参考 |

## 快速开始

```bash
cd robocoliseum
scripts/rc env                      # 环境自检
scripts/rc test                     # 12 个用例
scripts/rc selfcheck --agent hold   # 官方 check_inference.py 探针
scripts/rc mock   --agent hold      # mock 世界跑一局（看 dispatch 记账）

# 真实提交（每次 = 1 个榜 = 1 个当日额度；提交前会二次确认）
export CHALLENGE_EMAIL=... CHALLENGE_PASSWORD=...      # 或 state/credentials.json（0600）
scripts/rc login && scripts/rc whoami && scripts/rc quota
scripts/rc submit --board instruction --name OpenRobotHarness
scripts/rc run --agent hold --parallel 1               # 日志在 runs/<时间>/agent_<slot>.log
scripts/rc jobs ; scripts/rc result <JOB_ID>           # 状态在 jobs 列表，分数在 result
```

接入自己的 agent：继承 `rc.agent_base.BaseAgent`，实现 `decide(ep, obs, emb) -> dict`，
用 `--agent path/to/file.py:Factory`（或 `--agent-kv key=json`）启动。

```bash
scripts/rc run --agent my_agent.py:MyAgent --parallel 2 --agent-kv reasoning_effort='"low"'
scripts/rc run --agent my_agent.py:MyAgent --serve ws://0.0.0.0:8999   # 普通 CoRobot 服务模式
```

## 协议要点（写 agent 前必读）

- **同步阻塞**：仿真器每发一帧观测就停下等回复，**单次回答硬超时 120 s**（含下载），超时会原样重发同一帧。
- **一次回复 = 一个 chunk = 一次 dispatch**。阶段预算 `B = max(1, (StepOut//30)·4/5)`；超出后分数乘
  `max(0, 3B−2N)/B`，并取消通关加分。IF/Robust 的 pick 任务每阶段只有 **4 次**。
- **30 Hz**，checker 每 30 步（1 s）评估一次；chunk 结束时仿真器会等机械臂收敛（≤1 s）再给下一帧。
- 机器人 **G2 + Omnipicker**：每臂 7 DoF，腰 5，头 3；`arm_joint_states` = 左 7 + 右 7。
  夹爪线上值 **−0.785 = 全开，0 = 全闭**（`rc.embodiment` 负责换算）。相机 `head` 640×400、`hand_left/right` 640×528，JPEG。
- 首帧带深度（uint16 毫米）与标定；回复里 `need_depth` 决定下一帧是否还带（约 +5 MB/帧）。
- 没有 reset RPC：以 `episode_done: true` 通知作为局末；下一个请求即新局（同一 session 可连续多局）。
- 回复可用 `JOINT_ABS`（本地 IK 后发关节）或 `EEF_ABS`（仿真器侧 IK，解不出会报错）；waist/head 可选。

## 合规提醒

平台《参赛须知》要求：固定系统版本、每局从同一初始状态开始且局末清空记忆；不得预载测试实例的坐标/路点；
Agent 需申报全部外部模型与服务；`model_type`（policy/agent）须与实际决策机制一致；禁止多账号规避限制。
一个账号同一时间只有一个 `model_name` / `model_type`（修改需管理员审核）。

## 已知限制

- 本机**没有 docker**，官方本地仿真（Isaac Sim 6.2 容器）跑不起来；官方预检其余项全过。本地只能用 `rc/mock`
  做协议级验证，真实画面上的调参需要真实提交或另一台有 docker 的机器。
- `fixtures/` 里的样本只验证报文结构：官方自带的 `corobot_payload.pkl` 是旧格式（`G1_omnipicker`、无 `ee_type`），
  像素与合成深度不对应。真实 Season I 观测要在正式作业中由 agent 落盘后才有。
