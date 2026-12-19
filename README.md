# Agent Harness Research

新增原生数据准备入口（“原生”指集成进本项目，非 SpreadsheetBench-2 upstream 原生实现）见 [SpreadsheetBench-v2 数据准备](docs/data_preparation/spreadsheetbench_v2.md)（2026-11-04）；移植来源归属见 [移植来源审计](docs/移植来源审计.md)；当前架构以文末最新日期记录为准。

项目位置：`/home/sujunhang/agent-harness-research`（`sujunhang@3090-server`）。

围绕固定基线 **Harbor 0.25.0 + mini-SWE-agent 2.4.6**（2026-11-04 由 0.22.0 升级） 研究 agent-harness 优化。当前阶段通过 Harbor Docker 容器运行 SpreadsheetBench-2 benchmark 试验：本地单任务、Docker smoke、单题真实运行、批量故障隔离与逐任务轨迹汇总均可用，并实现了可选的 SpreadsheetBench SWE harness baseline（见 `docs/baselines/spreadsheetbench_swe.md`）。OpenHands SDK、其余 Harness 优化方法、自定义指标及结果对比分析仍保留为空文件或空目录，不提前实现。

## 研究定位：因子化的处理效应

本项目研究 **agent harness 优化的处理效应如何随模型与基础 harness 变化**。模型与基础 harness 的组合构成一个实验单元（cell）。工具面扩展、文档注入、RSI 经验复用、GEPA 提示优化，以及未来引入的每一种优化，都作为可独立启用的实验干预。核心问题是：在同一评测协议下，同一优化对不同 cell 的影响是否存在系统性差异？

- **先在 cell 内估计效应。** 对同一批任务比较启用优化与对应对照，计算配对差 Δ = 指标（处理）− 指标（对照）。固定其他实验条件，并明确优化组合下的对照组。例如，估计 B 在已有 A 时的增量效应，应比较 A+B 与 A。
- **再比较不同 cell 的 Δ。** 绝对分数提供基线水平。跨模型或 harness 的处理效应比较使用各 cell 内的配对差，并报告不确定性、失败覆盖情况和实际成本。
- **记录剂量并隔离状态。** 有迭代次数、强度或预算等剂量参数时，预先定义取值和对照，记录 Δ 随剂量的变化。有学习状态的优化从各自声明的初始状态出发，经验与产物只在所属实验内复用。
- **上下文管理为 Harness 必要组件，API 上下文超限不在研究范围内。** `context_management` 属于构成有效基础 harness 的必要组件，不做“关闭上下文管理”的消融对照（比较可恢复观测截断或不同输入预算等子策略时，对照与处理两臂均须启用有效的上下文管理）。任何模型 API 上下文超限错误（context length / window exceeded 或 `ContextWindowExceededError`）均不在研究范围内，在任何有效实验中都不应该出现；一旦出现属于 harness 或模型预算配置缺陷，不得计入模型得分或配对差 Δ，须先修正配置并重跑。

RSI 是这一研究设计的一个应用，详见 [RSI 研究提案](docs/architecture/rsi_self_improvement.md)。

## 固定基线

| 组件 | 版本 / 来源 |
|---|---|
| Python | `3.13.15`（`.python-version`）；项目限制 `>=3.13,<3.14` |
| uv | 服务器当前 `0.12.19` |
| Harbor | `0.25.0`，独立安装到本项目 `.venv`（2026-11-04 由 0.22.0 升级，见文末） |
| mini-SWE-agent | `2.4.6`，Git 子模块 + editable 安装 |
| 子模块提交 | `a83fcae82d2a08f0ee0c688f9d137b3566c097f8`，官方标签 `v2.4.6` |
| LiteLLM / OpenAI | `1.99.0` / `2.54.0` |
| Pydantic / PyYAML | `2.13.5` / `6.0.3` |
| pytest | `8.4.2`，dev 依赖组 |
| Docker / Compose | 宿主机 `28.1.1` / `v2.35.1` |

其余 Python 依赖由 `uv.lock` 精确锁定。该组合是当前通过工程测试的固定基线，不声称各包都是最新版本。未安装 OpenHands，也未更新服务器原有全局 Harbor 或其他工程的虚拟环境。

## 研究目录

```text
agent-harness-research/
├── pyproject.toml
├── uv.lock                         # 固定基线依赖锁（2026-10-31 重建，见文末）
├── .python-version
├── .gitignore
├── .gitmodules                     # 固定 mini-SWE-agent 子模块
├── .env.example
├── README.md / CLAUDE.md / AGENTS.md / BENCHMARK_PROTOCOL.md
├── docs/
│   └── baselines/spreadsheetbench_swe.md   # 已实现：SWE baseline 用法、来源与验证边界
├── src/
│   ├── rsi/                          # 已实现：独立 RSI 策略包（L1/L2、ATIF 输入、结构化 AgentState；不依赖 agent_research）
│   └── agent_research/
│       ├── __init__.py
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── base.py                       # 空占位
│       │   ├── mini_swe/
│       │   │   ├── __init__.py
│       │   │   ├── adapter.py                # 已实现：上游 loop 薄适配、smoke、超时/重试与凭证安全传输
│       │   │   ├── extensions.py             # 已实现：可选 SpreadsheetBench SWE baseline（agent/model）
│       │   │   └── spreadsheet_tools.py      # 已实现：view_xlsx/submit 工具 schema、解析与环境分发
│       │   └── openhands/                    # 空占位（adapter.py / extensions.py）
│       ├── optimizations/
│       │   ├── __init__.py
│       │   ├── base.py                       # 空占位
│       │   ├── context_management.py         # 已实现：fork 移植的有状态摘要压缩 + upstream 最近 N 次观测
│       │   ├── self_improvement/             # 已实现：RSI 迭代轴（离线/在线调度）、Harbor 教练、AgentState 注入
│       │   ├── tool_feedback.py              # 空占位
│       │   ├── error_recovery.py             # 空占位
│       │   └── trajectory_selection.py       # 空占位
│       ├── benchmarks/
│       │   ├── __init__.py
│       │   ├── harbor_agent.py               # 已实现：Harbor 环境桥接、上下文及 ATIF
│       │   ├── harbor_dataset.py             # 已实现：通用本地 Harbor 数据集派发与命名 rewards 汇总
│       │   ├── adapters/spreadsheetbench_v2/   # 已实现：原始数据到 Harbor 任务的离线转换
│       │   └── metrics.py                    # 空占位
│       ├── prompts/
│       │   ├── __init__.py                   # 已实现：提示词配置加载、校验与应用
│       │   └── spreadsheetbench.py           # 已实现：任务可见路径与指令注入
│       ├── resources/
│       │   ├── spreadsheetbench_v2/           # 已实现：转换模板、评分快照、构建资源及来源
│       │   └── spreadsheetbench_swe/         # 已实现：view_xlsx.py、source_tools.json、
│       │                                     #   逐组件 provenance.json、LICENSE.SWE-agent
│       └── common/
│           ├── __init__.py
│           ├── config.py                     # 已实现：agent/model/prompt 配置组合
│           ├── output.py                     # 已实现：统一默认输出目录命名
│           ├── trajectory.py                 # 已实现：逐任务轨迹汇总导出
│           └── llm.py                        # 空占位
├── third_party/
│   ├── mini-swe-agent/              # 已固定的官方 Git 子模块，未修改源码
│   └── software-agent-sdk/          # 空占位（.gitkeep），暂不引入
├── configs/
│   ├── agents/
│   │   ├── mini_swe.yaml            # 已实现：本地/Docker smoke 默认（50 步、900 秒、命令 15 秒）
│   │   ├── mini_swe_harbor.yaml     # 已实现：Harbor 单题/批量默认（30 步、1200 秒、命令 60 秒）
│   │   ├── spreadsheetbench_swe.yaml # 已实现：SWE baseline（50 步、1700 秒、命令 60 秒 + harness）
│   │   └── openhands.yaml           # 空占位
│   ├── models/
│   │   ├── local_qwen38-27b.yaml    # 已实现：默认模型档案（openai/qwen3.8-27b，本地 8000）
│   │   ├── local_qwen35-9b.yaml     # 已实现：openai/qwen3.5-9b，本地 8001
│   │   ├── remote.yaml              # 已实现：全部回退环境变量 AGENT_MODEL/OPENAI_*
│   │   └── spreadsheetbench_qwen38-27b.yaml # 已实现：SWE baseline 用，声明上下文 token 上限
│   ├── prompts/
│   │   ├── mini_swe.yaml            # 已实现：默认 system/instance 模板
│   │   └── spreadsheetbench_swe.yaml # 已实现：SWE baseline 观测/摘要/错误模板
│   ├── experiments/
│   │   ├── baseline.yaml            # 已实现：单任务工程 smoke 配置（含固定镜像 ID）
│   │   └── combined/context_optimized/recovery_optimized.yaml  # 空占位
│   └── benchmarks/
│       ├── swe_bench.yaml / terminal_bench.yaml               # 空占位
│       └── datasets/                # 已清空（旧协议锁文件目录）
├── scripts/
│   ├── prepare_spreadsheetbench.py       # 显式原始数据/输出路径，离线转换
│   ├── build_spreadsheetbench_image.py   # 读取转换清单，一次构建共享镜像
│   ├── run_agent.py                 # 已实现：本地单任务 / 离线 smoke
│   ├── run_benchmark.py             # 已实现：本地 Harbor 数据集 / Docker smoke
│   ├── run_harbor_task.py           # 已实现：单题 / 本地 Harbor 数据集入口
│   ├── run_spreadsheetbench_full.sh # 已实现：批量运行与逐题故障隔离
│   ├── export_trajectories.py       # 已实现：轨迹汇总导出 CLI
│   └── compare_results.py           # 空占位
├── tests/
│   ├── unit/                        # 10 个文件；test_config.py、test_optimizations.py 为空占位
│   └── integration/                 # 含数据集 CLI 回归；test_openhands.py 为空占位
├── datasets/
│   ├── mini-dataset/                # 4 个 Harbor 任务
│   ├── spreadsheetbench-v2/         # 297 个转换后的 Harbor 任务 + conversion_manifest.json
│   └── test_datasets/               # fix-python-code（MCP 修复验证任务）
├── docker/
│   ├── agent-runner.Dockerfile      # 空占位
│   └── spreadsheetbench-v2/         # SpreadsheetBench-2 任务镜像 Dockerfile 与本地 wheels
└── results/                         # 实验产物不提交，保留 .gitkeep
```

除上面标注“已实现”的模块与工程配置外，规划文件均为空，包括统一 Agent 基类、OpenHands 适配、其余优化扩展点（`optimizations/base.py`、`tool_feedback.py`、`error_recovery.py`、`trajectory_selection.py`）、`common/llm.py`、`benchmarks/metrics.py`、`scripts/compare_results.py`、`docker/agent-runner.Dockerfile` 与对应空占位测试；不放置假实现。`.venv/`、`.cache/`、`.pytest_cache/` 为运行生成且忽略的目录。上游子模块内部文件属于第三方项目，不受本项目空占位约束。

## 安装与复现

已在服务器创建本项目独立 `.venv`。在项目根目录执行，使用现有 uv 的绝对路径或将其目录加入 PATH：

```bash
cd /home/sujunhang/agent-harness-research
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$PWD/.cache/uv"
git submodule update --init --recursive
uv sync --locked
uv lock --check
uv pip check
```

保留 `uv.lock` 和子模块的固定 gitlink；不要用 `git submodule update --remote` 更新研究基线。初始化了主项目 Git（`main`），本轮未创建提交或推送。后续提交项目时应一并包含 `.gitmodules`、子模块 gitlink、`.python-version` 和 `uv.lock`。

## 基本测试

```bash
# 单任务：真实 upstream DefaultAgent + 工具调用解析 + 临时工作目录，响应为本地确定性模拟。
uv run --locked python scripts/run_agent.py --smoke

# 不依赖 Docker 的测试；真实 Docker 项默认跳过。
uv run --locked pytest -q

# 全部基本测试，包含真实 Harbor Job → Docker → agent → verifier。
RUN_DOCKER_TESTS=1 uv run --locked pytest -q --junitxml=results/pytest.xml

# 单独复现 Harbor Docker smoke。
uv run --locked python scripts/run_benchmark.py --smoke
```

Smoke 任务要求创建 `smoke.txt`，内容为精确的 `harbor-mini-ok\n`。它使用本地确定性模型响应，但保留真实 mini-SWE-agent `DefaultAgent`、LiteLLM tool-call 解析、命令执行、结束判定、轨迹保存，以及 Harbor Job、Docker 和 verifier。**没有调用真实推理 API，也不构成模型能力分数。**

自定义 Harbor 类为 `agent_research.benchmarks.harbor_agent:ResearchMiniSweAgent`。mini loop 在宿主机项目 `.venv` 内运行，工具调用通过 `HarborEnvironmentBridge` 路由到任务容器，避免每次试验动态安装不同的 agent 版本。原生轨迹保存为 `mini-swe-agent.trajectory.json`，使用 Harbor 自带转换器生成 ATIF `trajectory.json`；本轮不实现 `common/trajectory.py` 或自研指标。

Docker smoke 使用服务器已存在的 `python:3.12-slim` 对应本地不可变 image ID：

```text
sha256:ec7d6c95cd3692a2e2d228a8b1ca74e4025b54121fcc4c5da6f09cfa473315ad
```

它在 `baseline.yaml` 中固定，Compose 设置 `pull_policy: never` 与 `network_mode: none`，无须构建或下载镜像，单任务、单并发，结束后由 Harbor 删除试验容器。Harbor 0.22.0 的 `task.toml network_mode="no-network"` 在该 Docker 初始化路径下被拒绝，因此此 smoke 的断网通过 Compose 原生配置实现，未修改 Harbor。迁移至另一服务器时须先提供同一镜像，或显式更新该配置并重做测试。

### 2026-10-26 验证记录

- `uv lock --check`：通过；`uv pip check`：110 个已安装包兼容。
- 完整测试：**9 passed in 18.76s**，含真实 Docker trial；JUnit 位于 `results/pytest.xml`。
- 单任务 CLI：`Submitted`，输出文件内容正确；Harbor / mini-SWE-agent CLI `--help` 均成功。
- 真实 Harbor trial：`exception_info=null`、`reward=1.0`、`exit_status=Submitted`、`engineering_smoke=true`，模拟 token / cost 为 0。
- 成功试验产物：`results/pytest-docker-50a16e46/summary.json` 与 `results/pytest-docker-50a16e46/jobs/smoke-a15c6f1e/mini-smoke__Gc9TWHP/`。
- 本轮测试的 `mini-smoke` 容器检查无残留；第三方子模块工作树未修改。

测试覆盖：固定版本、完整 mini loop 与真实文件写入、步数上限不会误判为成功、异常时仍保存轨迹、Harbor 动态发现自定义 agent、命令桥接、原生/ATIF 轨迹、非零退出码的提交标记拒绝、取消后拒绝执行新命令、真实 Docker verifier。

## 真实模型的入口与当前边界

需要真实推理时，将 `.env.example` 复制为 `.env` 并填写模型与 API 配置；凭证只通过环境传递，不写入代码或实验 YAML。单任务入口如下（模型必须支持 bash function calling）：

```bash
uv run --locked python scripts/run_agent.py \
  --task "你的任务" \
  --workdir /path/to/explicit-workspace \
  --output results/real-task/trajectory.json
```

该入口使用上游 `LocalEnvironment`，会在指定目录执行模型生成的 shell 命令；实际 benchmark 应通过 Harbor 容器路径。默认 8 次模型查询、60 秒 loop 时间、15 秒单命令超时；上游 `cost_limit=0.25` 在查询前检查累计成本，并非严格单次请求费用上限。未知模型需按 LiteLLM 要求配置成本信息。

本轮没有验证真实 Endpoint、API Key、模型工具调用能力、正式 Terminal-Bench/SWE-bench 数据集、批量试验或优化效果。Harbor 适配器当前要求任务工作目录 `/workspace`，正式 benchmark 的目录/权限适配留待后续实现。

服务器根分区在搭建前已用 96%、可用约 88G；后续并行容器、镜像、数据集与轨迹需要单独规划容量，本轮未清理已有项目或容器。

## 官方接口参考

- mini-SWE-agent v2.4.6 源码：https://github.com/SWE-agent/mini-swe-agent/tree/v2.4.6
- Harbor v0.22.0 自定义 agent 接口：https://github.com/harbor-framework/harbor/blob/v0.22.0/docs/content/docs/agents/index.mdx

接口已用 Context7 文档与本轮固定版本实际源码交叉核对，最终以锁定源码和通过的测试为准。


## 2026-10-29：Harbor 内置 mini-SWE-agent 的 MCP 导入修复

本节针对 `harbor run -a mini-swe-agent` 的容器内安装路径；与前面的宿主机自定义适配器分开。

- 上游问题：https://github.com/BerriAI/litellm/issues/46045 。普通 `tools=` 调用可能导入未安装的可选 MCP 模块。
- 单独在任务镜像预装 `mcp` 不可靠：Harbor 0.22.0 再执行 `uv tool install mini-swe-agent --with litellm --with orjson --with fastapi`，会重新解析并卸载不在本次依赖集合中的 MCP 包；agent 参数 `litellm=1.105.1` 也没有传递到这条安装命令。
- 修复位置：`datasets/test_datasets/fix-python-code/environment/Dockerfile`。新增 `UV_CONSTRAINT=/opt/mini-swe-constraints.txt`，约束 `mini-swe-agent==2.4.6` 与 `litellm==1.105.1`，使 Harbor 后续重新安装仍遵循约束。主项目 `uv.lock`、宿主机全局 Harbor 和第三方源码未修改。
- 构建验证镜像：`agent-harness-research/mini-mcp-fix:20261029`。需重建任务镜像后运行，旧镜像不会自动获得 ENV 修复；可在 Harbor 命令加 `--force-build`。
- 针对性验证：重放上面的原始安装命令，再向容器内本地 HTTP 模拟端点调用真正的 `litellm.completion(..., tools=...)`。在 MCP 已被卸载时，仍正确收到 bash tool call，验证通过；未调用真实外部 API。
- 验证脚本、构建日志与安装日志：`results/mcp-fix-20261029/`；修改前 Dockerfile 备份为该目录的 `Dockerfile.before`。

- 真实模型复测（2026-10-29）：`jobs/mini-mcp-fix-20261029/fix-python-code__hqtvSg9/`，mini-SWE-agent 2.4.6 + `openai/deepseek-flash`，原生 exit_status 为 `Submitted`，verifier 7 项测试全部通过、reward=1.0、exception_info=null，日志无 MCP 导入错误。模型 token 已记录；cost=0 是该路径的计费记录，不据此认定 API 免费。

## SpreadsheetBench-2 benchmark 控制

已实现命令超时传递、工作簿 artifact 收集和批量故障隔离。2026-10-30 起取消 benchmark 运行协议锁，可直接修改任务、镜像和超时配置后运行。使用与边界见 [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md)。

## mini-SWE-agent 模型配置

在 `configs/models/local.yaml` 或 `--model-config` 选择的配置文件的 `model` 中设置 `name`、`base_url`、`api_key`。
`--model` 覆盖 YAML 的 name；三个 YAML 字段分别为空或缺失时，回退到 `AGENT_MODEL`、`OPENAI_BASE_URL`、`OPENAI_API_KEY`。
项目 `.env` 通过 dotenv 加载，已有进程环境变量不被覆盖。API key 也可写成 `${ENV_VAR}` 引用。
本地运行、Harbor 单任务及全量 bash 入口使用同一解析规则。生成的 override YAML 仅保存临时环境变量引用，模型轨迹配置不序列化明文 key。
实际 key 不应提交到版本库；示例配置保留 null，通过 `.env` fallback 保持现有运行方式可用。

## 本地模型费用映射

`model.cost_tracking` 支持 `auto`、`default`、`ignore_errors`。默认 auto 对 loopback、私有 IP 和 host.docker.internal 地址使用 ignore_errors，公网服务保持严格费用统计。其他本地 DNS 名或自定义网关可显式设置 ignore_errors。该选项会传入实际 LitellmModel 构造器及 Harbor override 配置，不依赖 SDK 导入时读取环境变量。
价格未知时上游的 instance_cost=0 是占位值，轨迹与 Harbor context 的 cost_estimate_available=false 表示费用不可估算，并不代表实际推理成本为零。不会伪造价格，也不会修改上游子模块。已有失败任务需用新运行重新启动。

## 模型请求超时与重试（借鉴 SpreadsheetBench-2）

原项目 SWE-agent 的 RetryConfig 默认总尝试次数 20，wait_random_exponential(min=10,max=120)；模型请求不强制固定 30 秒，可通过 completion_kwargs 设置。工具命令另设 60 秒，连续 3 次命令超时后退出。
当前 mini 适配器借鉴独立模型请求配置与应用层随机指数退避，不直接照搬底层 SDK 的长默认超时。
model.request_timeout 默认 300 秒；model.retry 默认 retries=20、min_wait=10、max_wait=120，其中 retries 表示包括首次在内的总尝试次数。仅重试 Timeout、连接失败、限流和服务端内部错误；认证及参数错误立即失败。SDK num_retries=0，mini 上游外层重试在此扩展类禁用，避免重试层叠。
请求等待和退避均受 agent 剩余 wall_time 限制，耗尽后按 TimeExceeded 交给原有评分流程；不会修改 benchmark 的 bash 命令 60 秒协议。注意网络库的 timeout 并不等价于能强杀一切阻塞的进程级硬截止，Harbor 外层时间限制仍是最后约束。
原生轨迹 info.request_attempts 与 info.request_events 记录每次请求尝试及耗时；逻辑 agent.api_calls 不包含全部重试尝试。运行协议中另存 model_request 配置。需要重新启动任务，旧进程不会自动加载。
此次改动未修改上游 mini 子模块，也没有移植 SWE-agent 的工具超时反馈／连续超时终止机制，以免把 harness 策略变更混入本次 API 超时修复。


## 2026-10-30：探索阶段取消运行协议锁

单任务与批量入口不再生成、读取或验证 benchmark 锁；删除 `--benchmark-lock`、
锁生成脚本、协议锁模块和 `configs/benchmarks/` 下的旧 `.lock.json`。
任务集合、任务文件、资源、镜像与命令超时可直接调整，不再因相对旧协议的变化而拒绝运行。
批量 `--dry-run` 仅发现任务并显示配置，无需 Docker 镜像预检。
运行参数、模型与配置哈希记录、输出目录保护、预算、评分和单题故障隔离仍保留。
旧实验产物中的锁文件作为历史记录保留，不会被新入口读取。
依赖安装用的 `uv.lock` 和上游子模块版本固定保持不变。

不再冻结运行条件后，跨运行或同批任务的结果未必严格可比；
修改共享数据或镜像时应自行区分实验条件。具体命令见 `BENCHMARK_PROTOCOL.md`。

验证：`.venv/bin/pytest -q` 为 **32 passed, 1 skipped**（默认跳过真实 Docker trial）；
包括单任务无锁启动、运行中任务／镜像改动、不同命令超时，以及 297 个 stub 任务在
1／4 并发下注入故障后继续完成。`datasets/Debugging` 的 100 题 dry-run 在
`--command-timeout 120` 下通过；未调用真实模型 API。

## 2026-10-30：SpreadsheetBench 多指标 reward

转换后的 `verifier/reward.json` 包含 `reward`、`regression_accuracy` 和
`modification_accuracy`。`reward` 保留原评分器的二值 accuracy，仍用于通过率；
两项准确率保留原评分器数值，包括四位小数及 regression >= 0.998 归为 1.0。
不再输出 `reward.txt`，基础设施评分异常时清除两种旧 reward 文件并报错。

全量脚本的逐题 `status.json` 保留两项准确率；`summary.json.accuracy_metrics`
分别记录 `mean` 和 `scored_tasks`。只对正常评分且存在该指标的任务求均值；
旧版二值任务兼容运行，未记录的准确率不补成 0。所有任务仍在总题数分母中，
单题异常继续隔离。历史 results 不回写，现有共用 Docker 镜像无需重建。

已更新 `datasets/spreadsheetbench-v2`、`datasets/Debugging`、`datasets/mini-dataset`
中原转换器生成的 401 份评分脚本；原脚本及修改清单位于
`results/reward-schema-update-20261030-111638/`。
转换源码与可迁移 ZIP 在 SpreadsheetBench-2 仓库的
`harbor/adapters/spreadsheetbench-v2/` 和 `harbor/dist/`。

验证：本地转换与 reward 文件契约 8 项通过；真实工作簿完整修复得到 (1,1,1)，
漏改一处得到 (0,1,0.875)，缺失和损坏输出得到 (0,0,0)。服务器批量测试
5 项通过，覆盖旧版结果、部分准确率、异常指标、任意数据集与 297 题故障隔离；
以上均未调用模型 API。

真实 Harbor Oracle 部分修复试验同样读取到三项 reward (0,1,0.875)，无 exception；证据：`results/reward-json-check-20261030-111840/jobs/partial-reward/debugging-09-02__BbxqU6n/result.json`。


## 2026-10-30：逐任务汇总 Harbor trajectories

核心实现：`src/agent_research/common/trajectory.py`；CLI：`scripts/export_trajectories.py`。
仅传入已有结果目录，任务从该目录内的 `tasks/`、`tasks.nul` 和 Harbor trial 元数据提取，
不会重新读取数据集、调用模型或启动 Docker。

```bash
cd /home/sujunhang/agent-harness-research
.venv/bin/python scripts/export_trajectories.py --output results/qwen35-9b-full
# 同一功能也可通过模块入口执行：
.venv/bin/python -m agent_research.common.trajectory --output results/qwen35-9b-full
```

产物写在所选目录下：

```text
results/qwen35-9b-full/trajectories/
├── index.json
├── debugging-01-01.json
├── debugging-01-02.json
└── ...
```

每题 JSON 含 `task`、`attempts`、任务 `status`（有批量状态文件时）和 `issues`。
每次尝试保留 `trial`、相对源路径、格式、完整 `trajectory`、多指标 `rewards`、
`agent_result`、异常和时间；同题多次尝试均保留，不按最高 reward 或最后一次筛选。
优先使用 `agent/trajectory.json` 的 ATIF，缺失／损坏时回退到原生 mini-SWE-agent 轨迹。
未开始、缺失或损坏的任务仍记录在导出中，未知轨迹／reward 不伪造成成功或零分。
索引记录任务、trial、可用轨迹数量及逐题问题数。

支持项目批量目录、单题启动器输出、普通 Harbor job 目录和单个 trial 目录；
`--output` 同时指定来源与导出父目录。任务名含路径时编码成安全文件名，映射保留在索引。
重复运行会刷新当前任务文件与索引，并跳过 `trajectories/`，不会递归汇总自身或修改原始轨迹。
运行尚未结束时的导出只是当时快照，可在结束后重跑。被移除任务的旧导出文件不会自动清理，
读取本次任务集合应以 `index.json` 为准。

专项测试：`.venv/bin/pytest -q tests/unit/test_trajectory_export.py`。

验证：完整回归 **43 passed, 1 skipped**（默认跳过真实 Docker trial）。
实际 `results/qwen35-9b-full` 导出 **297 个任务、297 次尝试、297 份轨迹**，
逐份比对源 JSON 一致，567 个 ATIF／原生轨迹源文件哈希未改变；
`results/debugging-01-02` 的 1 个任务、2 次尝试同样成功导出。
以上汇总仅处理已有结果，未调用模型 API。


## 2026-10-31：agent／model／prompt 独立配置与组合

本次改变旧的“模型和提示词都内嵌在 agent YAML”约定，启用原先占位的
`common/config.py`，符合在固定上游 loop 外组合实验变量的方向。
`prompts/` 独立负责提示词配置校验和应用，渲染仍由未修改的 DefaultAgent 执行。
Python 依赖、上游版本、评分、重试语义和运行锁取消方针保持不变。
后续执行任务前先检查请求与当前开发方针是否一致；有实质差异先指出。

```text
configs/
├── agents/
│   ├── mini_swe.yaml          # 本地／Docker smoke 默认：50 步、900 秒、命令 15 秒
│   └── mini_swe_harbor.yaml   # Harbor 单题／批量默认：30 步、1200 秒、命令 60 秒
├── models/
│   ├── local.yaml            # 默认，迁移原有模型名、本地端点和请求／重试配置
│   └── remote.yaml           # 从 AGENT_MODEL、OPENAI_BASE_URL、OPENAI_API_KEY 回退取值
└── prompts/
    └── mini_swe.yaml          # 迁移原有 system_template 与 instance_template，文本不变
```

三个目录中的文件可独立复制、修改、组合；当前执行后端仍是 mini-SWE-agent，
不自动实现空占位的 OpenHands 或保证任意模型具备 bash tool calling 能力。
agent YAML 只含 `agent` 执行预算与 `environment`；model YAML 只含 `model`；
prompt YAML 只含 `prompts`，包含 `system_template` 和 `instance_template`。
Jinja 的 `{{ task }}` 等变量保留到上游运行时渲染，不在读取 YAML 时提前替换。

所有运行 CLI 接受三个独立选项，路径按调用时的工作目录解释：

```bash
# 本地离线 smoke；自选三类配置，无真实模型调用。
.venv/bin/python scripts/run_agent.py --smoke \
  --agent-config configs/agents/mini_swe.yaml \
  --model-config configs/models/local.yaml \
  --prompt-config configs/prompts/mini_swe.yaml

# Harbor 单题：仅选择配置文件即可，无需把模型参数再复制进 agent 文件。
.venv/bin/python scripts/run_harbor_task.py \
  --task datasets/mini-dataset/debugging-01-02 --output results/composed-single \
  --agent-config configs/agents/mini_swe_harbor.yaml \
  --model-config configs/models/remote.yaml \
  --prompt-config configs/prompts/mini_swe.yaml

# 批量预览组合；去掉 --dry-run 后才实际运行。
scripts/run_spreadsheetbench_full.sh --dataset datasets/spreadsheetbench-v2 --dry-run \
  --agent-config configs/agents/mini_swe_harbor.yaml \
  --model-config configs/models/local.yaml \
  --prompt-config configs/prompts/mini_swe.yaml
```

`run_benchmark.py --smoke` 也接受三个选项；smoke 固定使用脚本模型，不进行真实推理。
配置优先级：显式 `--model` 覆盖模型名；显式 `--steps/--wall-time/--command-timeout`
覆盖所选 agent 配置（这些预算选项用于 Harbor 单题／批量入口）。
其他模型字段继续按“所选 YAML 非空值 > 环境／.env > 内置默认”解析，
已有进程环境优先于 `.env`。model 的请求超时与 agent 的工具命令超时继续独立。

历史组合式 YAML 和 Harbor 生成的临时组合配置仍可读取；显式选定的 model／prompt
文件整体替换对应内嵌部分，避免旧端点或旧提示词悄悄渗入新组合。
新配置源路径和 SHA256 记录在本地轨迹、Harbor `run_protocol.json` 和批量配置中，
用于追溯，不比较哈希、不冻结文件，也不阻止探索性修改。
Harbor 的运行快照保留临时环境变量形式的 API key 引用，不将明文凭证写入产物。

验证：`RUN_DOCKER_TESTS=1 .venv/bin/pytest -q` 为 **54 passed**，
包括真实 Harbor Docker smoke、三类配置的交叉组合、提示词进入真实上游 loop、
调用者相对路径传递、CLI 预算覆盖、旧组合快照读取和凭证不落盘。
已逐项比较默认本地／Harbor 组合与重构前有效配置，完全一致；
现有 297 题数据集的三类配置组合 dry-run 与显式模型／预算覆盖通过。
未调用真实模型 API。完整回归同时清理了引用已删除拼写兼容入口的陈旧测试，未恢复该入口。


## 2026-10-31：mini 上的 SpreadsheetBench SWE harness baseline

新增可选 `spreadsheetbench_swe` baseline，复现服务器 SpreadsheetBench-2 的
`spreadsheet.yaml` + `spreadsheet_compact.yaml`：现有 bash 加 view_xlsx／submit 两个工具、
任务提示词注入、最近三次观测保留、80% 输入 token 预算触发的有状态摘要和紧急压缩。
复用项目内预留扩展位置，通过 mini 的 query hook／模型／环境接口接入；不修改上游源码，
原有普通 mini baseline 和评分逻辑保持不变。对应的开发约定已更新，后续仍先检查请求与方针是否一致。

配置分别为 `configs/agents/spreadsheetbench_swe.yaml`、
`configs/models/spreadsheetbench_qwen38-27b.yaml`、`configs/prompts/spreadsheetbench_swe.yaml`。
使用方法、源代码哈希、许可、指标记录和复现边界见
[baseline 说明](docs/baselines/spreadsheetbench_swe.md)。
默认模型引用也从已不存在的 local.yaml 修正为现有 local_qwen38-27b.yaml，
没有恢复已删除文件或覆盖用户的 Qwen3.5／Qwen3.8 模型配置。
摘要调用共享模型端点与预算并计入 token/cost；原始历史保留，只处理发给模型的视图。
当前仅承诺经验证的 harness 功能复现，不声称与原 SWE-agent 轨迹、历史评分或模型能力等价。

验证：完整回归 **74 passed**（含原 mini 与新 baseline 的真实 Docker 测试）。
源工具 schema 完全一致；5 组压缩、4 组历史处理场景与源实现对照一致。
真实容器 smoke 验证三个工具和 workbook artifact；脚本仅复制输入，reward=0，
属于工程验证而非模型能力分数。证据与完整边界见 baseline 说明；未调用真实模型 API。


## 2026-10-31：统一默认输出目录

四个运行入口未指定 `--output` 时，使用项目根目录下：

```text
results/<dataset>_<agent>_<model>_<YYYYMMDDHHmm>/
# 示例：
results/spreadsheetbench-v2_spreadsheetbench_swe_openai-qwen3.8-27b_202610311530/
```

统一实现为 `src/agent_research/common/output.py`，时间按 `Asia/Shanghai`、分钟精度生成。
`dataset` 为批量 `--dataset` 目录名，Harbor 单题为任务目录的父目录名；
`agent` 为所选 agent 配置文件名（去掉 `.yaml`），`model` 为优先级解析后的实际模型名。
模型名的 `/`、空格等不安全路径字符转为 `-`，超长字段截断并附短哈希；原值保留在运行记录中。

本地自由文本任务没有数据集目录，使用 `local`；本地／Harbor 生成的 smoke 分别用
`local-smoke`／`harbor-smoke`，模型名为实际的 `openai/harness-smoke`，避免标成真实模型实验。
本地默认轨迹写在新目录的 `trajectory.json`，默认 smoke workspace 也放在同一目录下。

显式 `--output` 优先：Harbor 单题／批量／Docker smoke 继续接受输出目录；
本地 `run_agent.py --output FILE` 继续接受轨迹文件，以兼容原用法。
轨迹汇总入口的 `--output` 表示已有结果来源，仍需显式提供，不生成新运行目录。

分钟精度不能区分同一分钟内相同 dataset/agent/model 的两次启动（也包括多个单题启动）。
自动目录已存在时直接报错并提示另选 `--output`，不会覆盖旧结果或添加额外随机后缀。
批量 `--dry-run` 显示 `output` 字段但不创建目录，正常批量配置也记录该字段。
这些只是命名和输出保护，不引入运行锁或修改评分、模型／agent 预算。

验证：命名相关 16 项通过；完整非 Docker 回归 **79 passed, 2 skipped**。
真实 spreadsheetbench-v2 的 297 题 dry-run 显示符合新格式的默认路径且未运行模型。
覆盖北京时间、路径字符处理、超长字段、同分钟防覆盖、单题／批量／smoke 默认路径、
显式轨迹文件与结果目录兼容，以及批量失败隔离；本次未重跑两个 Docker 测试。


## 2026-10-31：模型配置档案盘点与文档目录同步

本轮为纯文档同步：通读当前源码、配置与测试后，将 README 开头的研究目录树重写为实际实现状态，
未修改任何代码、配置或评分行为；各日期章节的历史记录保持原样。

- 模型配置档案现有四份：`local_qwen38-27b.yaml`（默认，`openai/qwen3.8-27b`，本地 8000 端点）、
  `local_qwen35-9b.yaml`（`openai/qwen3.5-9b`，本地 8001 端点）、
  `remote.yaml`（name/base_url/api_key 全空，回退 `AGENT_MODEL`、`OPENAI_BASE_URL`、`OPENAI_API_KEY`）、
  `spreadsheetbench_qwen38-27b.yaml`（SWE baseline 用，声明 `max_input_tokens`/`max_output_tokens`）。
  早期章节树中的 `configs/models/local.yaml` 已删除；`common/config.py` 的
  `DEFAULT_MODEL_CONFIG` 指向 `local_qwen38-27b.yaml`，与 CLAUDE.md 一致。
- 目录树新增此前漏记的条目：`docs/baselines/spreadsheetbench_swe.md`、
  `src/agent_research/prompts/`（含 `spreadsheetbench.py`）、
  `resources/spreadsheetbench_swe/`（授权查看器、provenance、MIT 许可）、
  `common/output.py`、`agents/mini_swe/spreadsheet_tools.py`、
  `scripts/run_harbor_task.py` 与 `run_spreadsheetbench_full.sh`、
  `docker/spreadsheetbench-v2/`（任务镜像 Dockerfile 与本地 wheels）。
  `configs/benchmarks/datasets/` 为已清空的旧协议锁目录；顶层 `jobs/` 目录已不存在。
- 发现 `uv.lock` 不在工作区（未被 `.gitignore` 忽略，也未进入 git 索引，项目内外均无副本），
  `uv run --locked`、`uv sync --locked` 与 `uv lock --check` 当前会失败。
  本轮未擅自重建锁文件：重新解析可能使传递依赖相对原基线悄悄漂移；
  恢复或重建前应先确认缺失原因。验证改用现有 `.venv` 直接执行。

验证：`.venv/bin/python -m pytest -q` 为 **79 passed, 2 skipped**（默认跳过真实 Docker trial），
与上一节记录一致，说明代码与文档记载的基线状态吻合。未调用真实模型 API。


## 2026-10-31：uv.lock 重建与标准命令路径恢复

上一节记录的 `uv.lock` 缺失已处理：通过 `uv lock` 重建锁文件（解析 113 个包），
`uv sync` 使项目 `.venv` 与新锁一致。标准命令路径（`uv run --locked`、`uv sync --locked`、
`uv lock --check`）恢复可用。

- 顶层精确 pin 全部不变：harbor 0.22.0、mini-swe-agent 2.4.6（third_party 固定子模块 editable）、
  litellm 1.99.0、openai 2.54.0、pydantic 2.13.5、pyyaml 6.0.3、pytest 8.4.2；
  Python 仍为 3.13.15。固定基线表无需修改。
- 边界说明：原锁文件没有备份，传递依赖为本次重新解析的结果，无法与丢失前的锁逐包比对；
  以本轮 `uv lock --check`、`uv pip check` 与完整回归通过作为当前基线证据。
  后续首次提交时应包含重建的 `uv.lock`（沿用既有提交约定）。

验证：`uv lock --check` 通过（Resolved 113 packages）；`uv pip check` 全部兼容；
`uv run --locked pytest -q` 为 **79 passed, 2 skipped**（默认跳过真实 Docker trial），
与本日早前 `.venv` 直跑结果一致。未调用真实模型 API。


## 2026-11-01：Python 运行入口支持本地 Harbor 数据集

`run_benchmark.py --dataset DIR` 可运行本地 Harbor
数据集目录；`DIR` 直接包含任务子目录（task.toml、instruction.md、environment/、tests/）。
忽略无 task.toml 的共享目录；预检发现空目录、无效任务或已有输出目录时在推理前报错。
目前 `--dataset` 接受本地路径，不解析 Harbor registry 的 `name@version`。

```bash
# 只检查任务发现、配置与预计输出路径；不创建运行目录，也不调用模型。
.venv/bin/python scripts/run_benchmark.py \
  --dataset datasets/spreadsheetbench-v2 --dry-run

# 运行 SWE harness baseline，可独立选择配置；未指定 --output 时使用统一默认目录。
.venv/bin/python scripts/run_benchmark.py \
  --dataset datasets/spreadsheetbench-v2 --workers 2 \
  --agent-config configs/agents/spreadsheetbench_swe.yaml \
  --model-config configs/models/spreadsheetbench_qwen38-27b.yaml \
  --prompt-config configs/prompts/spreadsheetbench_swe.yaml

# 单任务使用独立入口。
.venv/bin/python scripts/run_harbor_task.py --task datasets/mini-dataset/debugging-01-02
```

数据集入口使用 `src/agent_research/benchmarks/harbor_dataset.py`，通过独立子进程复用
原有单题启动器。`--workers` 默认 1；支持 `--model`、`--steps`、`--wall-time`、
`--command-timeout` 和三类独立配置。每题执行失败后继续派发，全部完成后，基础设施／
启动／评分文件错误导致退出码 1；正常低分或 0 分不导致非零退出。
任务日志／轨迹保存在 `output/tasks/<task>/`，根目录记录 `batch_config.json`、`tasks.nul`、
`summary.json` 和 `error_tasks.txt`，可直接使用原有轨迹汇总 CLI。

该通用入口保留各任务全部命名 rewards（包括连续值、自定义名称），
`summary.json.reward_metrics.<name>` 记录 mean 与 scored_tasks，仅统计正常评分且含该指标的任务。
`completed` 表示执行与评分完成，不表示任务通过；不为任意 Harbor 数据集推定通过阈值。
旧 `run_spreadsheetbench_full.sh` 继续保留 SpreadsheetBench 专用 passed/failed 与准确率汇总。

`run_benchmark.py` 的 `--dataset` 与生成任务的 `--smoke` 互斥；
`run_harbor_task.py` 必须传 `--task`，可加 `--smoke` 对该单题使用脚本模型做工程验证。
`--dataset`、`--workers`、`--dry-run` 仅属于 `run_benchmark.py` 的数据集模式。
原有单题和生成 smoke 的调用方式保持兼容。

适用条件沿用已有适配器：任务镜像需提供 `/workspace`，实际镜像构建／容器资源／网络由 Harbor
和任务配置处理。普通任务选 mini_swe_harbor；SpreadsheetBench SWE profile 的工作簿提示词
注入要求任务具有对应可见输入／输出路径。此次不更改评分器、依赖、上游子模块或添加运行锁。


本节验证：最终完整默认回归 **91 passed, 3 skipped**（三个真实 Docker 测试按默认设置跳过）；
新增数据集 Docker 测试单独启用后 **1 passed**，产物位于
`results/pytest-harbor-dataset-9ba328f1/`：1 题 completed、0 errors、reward=1，
轨迹导出 task/trial/trajectory 各 1，issue_count=0。该结果使用脚本模型，不是模型能力评估。
实际 297 题 baseline 配置 dry-run 通过，默认目录命名正确且未创建运行目录／调用推理 API。
回归覆盖两个 CLI、路径空格、互斥参数、独立配置与预算覆盖、并发上限、各类单题失败继续派发、
状态文件写入失败隔离、自定义连续／负值 rewards、零分与基础设施错误分离、输出防覆盖和轨迹导出。
上游 mini-SWE-agent 工作区保持干净；依赖和评分器未修改。


## 2026-11-01：Harbor 入口实时日志（按最终要求修订）

取消 heartbeat 和单题 Job／trial 阶段事件，不在无新输出时生成日志。
单题与批量采用以下不同格式，均无需额外参数：

- `run_harbor_task.py --task DIR`：原始运行输出实时写入所选输出目录的 `run.log`，
  同时打印到终端，不额外添加时间戳或生命周期事件。包含原有 LM retry、LiteLLM 提示、
  Harbor 进度、原生／子进程输出和最终 JSON；保留已有文本及 ANSI 颜色转义。
  最终 JSON 仍经 stdout 输出，过程输出经 stderr 输出。
- `run_benchmark.py --dataset DIR`：
  输出根目录 `run.log` 持续追加带北京时间／时区时间戳的日志，终端 stderr 同时输出相同日志。
  子任务输出实时转发，每条转发记录带任务名；任务开始／结束报告进度、耗时、rewards 和错误。
  静默等待模型时不周期打印日志。
- 批量每题仅保存原始 `tasks/<task>/run.log`，由父进程捕获完整子进程 stdout/stderr，
  包含导入／启动错误及最终 JSON；不添加时间戳／监控事件，不再生成 `launcher.log`。
  时间戳和任务名前缀只加在根目录及终端的汇总副本，不写回每题日志。
- `run_benchmark.py --smoke` 是单题工程检查，采用原始日志格式。
  `--dry-run` 仍不创建输出目录或日志；已有输出保护、任务失败隔离、评分及退出码语义沿用原实现。
  单题异常／取消时继续将 `run_protocol.json.run_status` 标记为 `error`／`cancelled`。

```bash
# 查看批量运行的全局实时日志（每行带时间戳）。
tail -F results/my-new-run/run.log

# 查看某题原始输出。
tail -F results/my-new-run/tasks/task-name/run.log

# 筛选批次进度及错误。
grep -E 'TASK_START|TASK_END|SUMMARY|RUN_ABORTED' results/my-new-run/run.log
```

根目录全局日志采用追加模式；单题显式输出路径和自动目录防覆盖规则保持原样。
若旧启动器已将输出重定向到同一 `run.log`，复用原流，避免重复写入。
历史日志不重写／删除，已启动进程不会热加载修改；新启动的运行完整生效。
本次未重启已有任务、未修改依赖／上游子模块／评分器，也未调用真实模型 API。

本节最终验证：完整默认回归 **97 passed, 3 skipped**；生成 smoke 和数据集 smoke 两个真实
Harbor→Docker 检查 **2 passed**。覆盖原始每题日志及最终 JSON、原生／子进程输出捕获、
运行中立即写入和转发、根日志逐行时间戳、追加写入、无周期日志、异常／取消后的标准流恢复，
以及已有配置／预算、并发、故障隔离和轨迹导出行为。全部使用离线脚本响应，无真实模型调用。


## 2026-11-02：统一命令超时反馈和每题资源统计

所有已实现的执行入口（本地 run_agent、Harbor 单题／数据集、生成 smoke 和 shell 批量）
使用公共 `common/execution.py`，不按 agent profile、模型名或 provider 特判：

- 命令超时返回 tool observation，包含超时说明和能取得的部分输出，允许模型调整后继续。
  支持 LocalEnvironment 的 TimeoutExpired 结果、TimeoutError，以及 Harbor 0.22 Docker
  实际抛出的 `RuntimeError("Command timed out after N seconds")`。
- 连续第 3 次命令超时才以 `TimeExceeded` 结束，保存第三次超时 observation，Harbor 继续评分已有输出。
  任一命令完成都会重置连续计数（即使该命令正常返回非零退出码）。
  单纯返回 124 不足以证明执行超时，不误分类；Docker／API／其他基础设施错误不笼统吞掉。
- 阈值统一为 3；历史 SWE harness 配置字段保留兼容，但只接受 3。
  模型 API 请求超时／重试、agent 总时限和 Harbor trial 总时限仍是独立限制，不延迟到三次命令超时。
- Spreadsheet 工具安装属于环境准备，不计入模型工具调用；正常 bash/view_xlsx/submit 均计数。
  原始轨迹仍保留完整消息，未修改上游 mini-SWE-agent、依赖或评分器。

公共 `common/task_metrics.py` 汇总实际产物，不调用模型，不假设任务为二值评分：

| 字段 | 口径 |
|---|---|
| input_tokens / output_tokens | 模型响应记录的输入／输出 token，包含上下文摘要请求 |
| cache_tokens | 已报告的缓存输入 token，是 input_tokens 的子集，不重复加到 total_tokens |
| total_tokens | input_tokens + output_tokens |
| rounds | 实际保存的 assistant 响应数，含格式错误响应，不把摘要当工具行动轮 |
| model_calls | agent 的模型调用计数，含摘要调用及失败的逻辑请求；传输重试仍属于同一次逻辑请求 |
| tool_calls / tool_calls_by_name | 实际尝试执行的工具调用总数／按工具名称计数，含超时、失败和提交 |
| command_timeouts | 命令超时总次数（区别于连续计数） |
| agent_elapsed_seconds | agent 循环的单调时钟耗时，含模型等待和工具执行 |
| tool_elapsed_seconds | 工具执行累计耗时 |
| elapsed_seconds | 每题启动器耗时；只有 trial 产物时使用 trial 起止时间；本地模式使用 agent 耗时 |

Python 数据集和 shell 批量的 `summary.json.tasks[*].metrics` 保存每题统计，
根 `summary.json.metrics` 为全部任务累计；单题及生成 smoke 使用 `summary.json.metrics`，
本地 run_agent 在轨迹文件同目录写 `summary.json`。原有 rewards、passed/failed、故障隔离和日志格式保留。
每题 `metrics.attempts` 保留各次尝试的统计及来源，不挑最后／最高分；失败任务也收集可得数据。

缺失测量为 null，显式报告的 0 保留为 0。`coverage` 标明各指标覆盖的任务／尝试数量；
`token_usage_complete` 与 `cache_usage_complete` 标记是否完整，部分数据累计仅表示已观测部分。
并行任务的累计耗时相加不等于整个批次的实际墙钟时间。ATIF／Harbor result 可作为 token 和时间回退；
仅有工具调用声明而无法确认执行时，不伪造实际工具次数。不会回写历史实验产物。
新运行生效，已有进程未重启。本轮使用脚本响应验证，未调用真实模型 API。

本节最终验证：完整默认回归 **109 passed, 5 skipped**；5 个 opt-in 真实 Docker 场景
分别通过（超时后恢复、第三次超时退出并评分、数据集汇总、普通 smoke、SpreadsheetBench 工具）。
专项回归还验证了本地实际命令超时后的下一次模型输入、失败任务的部分统计、多次尝试累计、
摘要 token／调用计数、缓存不重复累加、显式零值与缺失值区分、损坏轨迹容错及 shell 批量字段兼容。
Python 编译、shell 语法检查通过，上游子模块工作区干净，无上传元数据残留。


## 2026-11-02：单任务与数据集入口分工

`run_harbor_task.py` 仅运行 `--task DIR` 指定的一题，移除 `--dataset`、`--workers`、`--dry-run`。
单题 `--smoke`、模型／预算／三类配置覆盖、原始日志、命令超时反馈和 summary 统计保留。
`run_benchmark.py --dataset DIR` 统一负责数据集预检、并发派发和汇总；
`run_benchmark.py --smoke` 保留生成的独立工程检查，与 --dataset 互斥。
内部调度仍调用 run_harbor_task.py --task，不改变逐题失败隔离、时间戳全局日志或统计。
原使用单题脚本 --dataset 的命令应改为 run_benchmark.py --dataset，已有进程不重启。

入口分工验证：完整默认回归 **114 passed, 5 skipped**；离线真实 Docker 数据集派发检查
单独启用后 **1 passed**。单题帮助及参数拒绝检查、benchmark dry-run、配置／预算、逐题隔离、
日志和统计回归均通过。未调用真实模型 API，未重启已有任务。


## 2026-11-02：benchmark 初始化配置快照

`run_benchmark.py --dataset DIR` 在初始化时合并并解析所选 agent/model/prompt/harness、
模型端点、请求重试／超时、cost policy 和 CLI 预算覆盖，将有效配置保存至
`<output>/config_snapshot/effective.yaml`，在 batch_config.json 的 config_snapshot 字段记录路径。
所有子任务统一传入该文件作为 --agent-config，不再传递项目 configs 下的 model/prompt 路径。
该文件内嵌完整模型与提示词配置，后续编辑或删除原配置不影响本批次。

子任务继承初始化时的环境副本，不重新加载项目 .env；已解析的空模型字段也不回退到其他环境值。
API key 只保留在子进程环境中，快照使用本批次专用环境变量引用，不写入明文凭证。
单题生成的 mini_swe.override.yaml 同样保留已解析标记，Harbor agent 不再重新解析项目配置。

不新增指纹锁、哈希比较、配置漂移拒绝或运行锁。已有来源哈希仅延续原有记录用途。
快照是本批次实际读取的普通配置文件，运行中请勿手动修改它；它不冻结任务数据、代码或模型服务。
--dry-run 继续仅预览，不创建输出目录或快照。该变更针对 Python benchmark 数据集入口；
独立单任务和原 shell 批量入口的使用方式保持原样。已有运行不重启，新运行生效。

快照验证：最终完整默认回归 **119 passed, 5 skipped**；真实离线 Docker 数据集派发检查
单独启用后 **1 passed**，实际任务 run_protocol.json 的全部配置来源均指向本批次快照。
专项测试覆盖两类 profile、运行中原始配置变更、后续任务一致性、空模型字段不回退、
子进程不重载 .env、凭证不写入 YAML，以及已有 dry-run 不落盘行为。
未调用真实模型 API，未重启已有运行，未修改依赖／上游子模块／任务数据。


## 2026-11-02：mini_swe 的 bash-only SWE 对照

configs/agents/mini_swe.yaml 改为 spreadsheetbench_swe harness 的 bash-only 消融配置。
agent/environment 预算和历史／摘要设置复制当前 spreadsheetbench_swe.yaml：50 次逻辑模型调用、
cost_limit=0、3600 秒总时限、120 秒命令时限、最近三次观测、80% 阈值压缩等保持一致。
唯一新增选择为 harness.tools: bash_only；完整配置未声明该字段时仍提供原三种工具。

bash-only 仅向模型注册 bash，不注册 view_xlsx/submit，不安装对应脚本，不把这些工具 schema
计入上下文 token 估算；解析器也拒绝这些额外工具调用。保留相同上游循环、观测格式、上下文压缩、
全局三次连续命令超时规则、Harbor 评分、日志、统计及 benchmark 初始化快照。

配套 configs/prompts/mini_swe.yaml 从 SWE 提示词复制：删除 Tools 介绍，移除 view_xlsx 命令示例，
改为自行用 Python 检查工作簿；提交改为独立 bash 命令 printf 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n'。
任务指令／工作簿路径／环境／格式约束及其余观测模板保留。自动随 bash-only harness 选择该提示词。
原普通提示词保存在 configs/prompts/mini_swe_plain.yaml，供无 SWE harness 的配置（如 mini_swe_harbor）
继续默认使用，避免向普通任务渲染缺失的工作簿变量。

```bash
.venv/bin/python scripts/run_benchmark.py --dataset datasets/spreadsheetbench-v2 \
  --agent-config configs/agents/mini_swe.yaml \
  --model-config configs/models/spreadsheetbench_qwen38-27b.yaml
# 对照完整工具组时，只替换 agent 为 spreadsheetbench_swe.yaml；两侧使用相同模型配置和数据。
```

和完整 SWE 一样，真实任务需要可解析的工作簿路径，并显式选择含 max_input_tokens/max_output_tokens
的模型配置；不改写用户现有模型档案。两侧的 CLI 覆盖也应一致。
通用非工作簿 --smoke 为基础循环检查，仍可使用原 SmokeModel，不作为 SWE 消融功能或模型能力证据；
工作簿 --smoke 则使用 bash 检查／复制／验证／提交，验证工程路径，复制输入的分数不代表解题能力。
本次不启动真实模型评测、不重启已有进程，也不改写历史结果。

bash-only 最终验证：完整默认回归 **122 passed, 6 skipped**；单独启用的 bash-only 与完整 SWE
工作簿 Docker 检查 **2 passed**，默认通用 smoke 与普通数据集 Docker 检查 **2 passed**。
API schema／解析器／token 计数仅使用 bash、无辅助脚本安装、提交标记、工作簿 artifact、预算／提示词
对齐及原有配置快照等检查通过。297 题 bash-only dry-run 通过，未产生运行目录或调用模型。
上游子模块保持干净，依赖及模型配置未更改，无上传元数据残留。

## 2026-11-03：harness 模块化（P0–P2）与 micro harness

依据 docs/architecture/harness_modularization.md 实施 P0–P2；文档 §7 记录实施时的取舍。

- 契约 `agents/base.py`（仅标准库）：ExitStatus、StopDecision、能力词表、HarnessManifest、
  Executor／Ledger／HarnessAdapter 协议。`agents/registry.py` 以懒加载字符串注册 harness 与扩展；
  三个 Python 入口、数据集分发、shell runner 只经注册表选择 adapter 与 Harbor agent 类。
- 配置：一个 agent YAML = `harness: {name: mini_swe|micro}` + 有序 `extensions` 列表。配置期能力校验，
  不满足即报错并列出缺失能力；`--dataset --dry-run`、`run_protocol.json`、Harbor metadata 均记录 composition。
  旧写法 `harness.name: spreadsheetbench_swe`（含已有快照）按 mini_swe + 同名扩展读取。
  `configs/agents/` 中原三个文件已改写为新格式，内容等价。
- 中立模块池：`common/llm.py`（模型配置解析、重试、ChatTransport）、`common/execution.py`
  （三连续超时发出 StopDecision，语义不变）、`tools/`（函数调用解析、SpreadsheetBench 工具／观测／安装）、
  `optimizations/context_management.py`（ContextPipeline）、`optimizations/spreadsheetbench.py`（扩展 manifest）。
  这些模块不 import minisweagent 或任何 harness 包，由测试强制。
- mini_swe：允许覆盖 `DefaultAgent` 除 `run()` 外的钩子（用户授权）；唯一的“中立 → 上游”翻译层在
  `agents/mini_swe/environment.py`。summary 调用改经 Ledger 端口占用 agent 预算。产物语义不变：
  与改造前基线 smoke 产物结构比对，仅新增 composition 等字段，环境类名的溯源值变化。
- micro（`agents/micro/`）：query → parse → execute → check → observe 循环约 130 行，全 socket，
  绑定同一批中立模块。保留基础 `micro.yaml`，供需要自定义 agent loop 等循环级控制的实验使用。
  mini_swe 钩子能实现的实验统一使用 mini_swe 配置。
- 产物：两个 harness 都输出 native chat 轨迹、ATIF `trajectory.json` 与 `agent/metrics.json`。
  指标读取顺序为 metrics.json → 任意 `agent/*.trajectory.json` → ATIF → result context，历史结果仍可读取。

```bash
.venv/bin/python scripts/run_benchmark.py --smoke --agent-config configs/agents/micro.yaml
.venv/bin/python scripts/run_benchmark.py --dataset datasets/spreadsheetbench-v2 \
  --agent-config configs/agents/mini_swe.yaml \
  --model-config configs/models/spreadsheetbench_qwen38-27b.yaml
```

验证结果：默认回归 **140 passed, 6 skipped**；`RUN_DOCKER_TESTS=1` 全量 **146 passed**。
另外，mini 与 micro 的 Harbor Docker smoke 均 passed；micro bash-only SWE 工作簿 Docker 任务无异常，
verifier 已评分，workbook artifact 已导出（scripted 复制，分数不代表能力）。
新增 parity 测试（`tests/unit/test_module_parity.py`）比对两个 harness 的以下行为：
消息序列、指标、上下文请求哈希、summary 用量、压缩事件、超时策略、预算退出原因。
未包含的内容：environments 选择轴、数据集特征匹配、compare_results（P3）。
本次未调用真实模型；上游子模块与依赖锁均未改动。


## 2026-11-04：原生 SpreadsheetBench-v2 数据准备

将本地 adapter 整合至 benchmark 数据准备层，新增 `scripts/prepare_spreadsheetbench.py`
和 `scripts/build_spreadsheetbench_image.py`。前者必须显式指定 `--dataset-root` / `--output-dir`，
保留筛选、覆盖保护与镜像选项；后者以 `--tasks-dir` 读取清单构建一次共享镜像。
代码仅依赖标准库，不注册 agent harness，不维护独立安装包。
模板及 evaluator/helper 快照随项目 wheel 打包，原始资源哈希及迁移来源单独保留。
现有 docker 构建副本、297 题、配置、依赖、上游子模块和历史结果均保留。

用法、资源职责、评分边界及测试说明见
[数据准备文档](docs/data_preparation/spreadsheetbench_v2.md)。
全量重生成结果与现有 297 题（忽略 Finder .DS_Store 与 Python 缓存）逐文件哈希一致，
conversion manifest 完全一致；24 个 Visualization 排除项、共享镜像标签及三项 rewards 不变。
固定 Harbor 0.22.0 解析全部任务成功；mini_swe / micro 的 297 题 dry-run 通过且无运行输出落盘。
项目 wheel 离线构建成功，隔离解包后使用 `-I -S` 仍能读取完整资源并转换真实任务。
详细验证证据位于 `results/adapter-migration-20261104/`。


迁移最终验证：默认回归 **154 passed, 13 skipped**；新增真实 Docker 专项 **7 passed**
（四类 Oracle 均 reward=1、nop reward=0、mini_swe / micro 脚本模型工作簿检查通过）。
双 harness 轨迹导出成功。`uv lock --check --offline`、`uv pip check` 均通过。
迁移前记录的 6,276 个既有文件哈希全部保持一致，上游子模块工作区干净。
全量转换临时目录验证后已删除，保留 conversion manifest、逐文件哈希、对比结果及测试日志；
代表性任务和 Docker job 证据保留。本次验证创建的容器/网络均由 Harbor 清理，未清理历史容器。
以上均为工程检查，未调用真实模型 API、未重启或修改现有实验。


## 2026-11-04：max_output_tokens 对全部 provider 生效

实验中观察到模型输出超过 4000 token 上限。审查确认：模型配置里的
`model.max_output_tokens` 之前只在 `anthropic/` 前缀模型上下发（复刻源 SWE-agent 的
provider 相关行为，见 baseline 文档），对 `openai/` 兼容端点（含默认
`local_qwen38-27b.yaml`）从未进入请求，属于无效配置；plain mini 路径则完全不传递该字段。

本次修改：`ChatTransport.request`、`SpreadsheetModel._request` 与 plain mini 的
`CredentialSafeLitellmModel._request` 对所有 provider 以 `setdefault` 下发
`max_tokens`（summary 等显式 token 上限优先）；micro 与 mini 的 plain 路径均从所选
模型配置读取该值。未声明该字段的配置（如 `remote.yaml`）仍不下发上限。
docs/baselines/spreadsheetbench_swe.md 已同步更新并标注变更日期。

验证：单元测试 120 passed, 1 skipped（新增 ChatTransport 双 provider、plain mini
cap 测试及两处主调用断言）；`run_agent.py --smoke` 离线冒烟通过。未调用真实模型，
依赖锁、上游子模块与既有数据集均未改动。此后新运行的输出上限以请求中实际下发的
`max_tokens` 为准，与此前"仅元数据"的运行对比时需按协议计入该条件变化。


## 2026-11-04：显式模型采样默认值

所有 `configs/models/*.yaml` 显式设置 `model.temperature: 0`、`model.top_p: 1`。
公共配置组合对旧配置中缺失的字段也补同样默认值，保留显式0，允许按模型档案覆盖。
temperature接受[0, 2]、top_p接受[0, 1]内有限数值；null、布尔值及非数值会在配置加载时报错。
两个参数经mini-SWE和micro的plain、bash-only SWE、三工具SWE路径传入实际请求，
上下文摘要请求沿用同样采样配置，并记录到模型model_kwargs及有效配置快照。
这是新运行的请求条件变化；不热更新已有批次、进程或历史结果。

Sampling validation: 67 targeted tests passed; full default suite: 178 passed, 13 skipped.
All model calls in these checks were mocked/scripted; no real model API was called.
The upstream mini-SWE-agent worktree remains clean; existing runs were not restarted.


## 2026-11-04：首次版本提交前审查

修复Harbor单题入口生成mini_swe.override.yaml时遗漏temperature/top_p的问题，
保留自定义值（包括Python批量入口传入的有效快照），不再意外回退0/1。
启动器回归测试先复现0.4回退为0，再验证修复后的参数保留。

版本库包含源码、配置、测试、mini-dataset样例、构建资源和uv.lock，以及固定的上游子模块。
大型生成目录datasets/Debugging与datasets/spreadsheetbench-v2、运行结果、虚拟环境和本地凭证不纳入Git；
服务器现有文件保持原样。完整任务可由数据准备脚本从显式指定的原始数据重新生成。
模型预算仍受task.toml的Harbor外层agent超时约束；仅调整agent内部wall_time不会自动扩大任务外层限制。

Initial review validation: 178 passed, 13 skipped; focused launcher/sampling/snapshot tests: 30 passed.
Python syntax, offline dependency lock and installed dependency consistency checks passed.
No real model API calls or opt-in Docker checks were performed for this review.


## 2026-11-04：移植来源归属修正

依据 [移植来源审计](docs/移植来源审计.md) 修正来源说明，只改文档、注释和 provenance 元数据，
不改变运行行为、配置、评分、快照文件及其哈希。

- SpreadsheetBench SWE baseline 的来源是 **JungleMist 的个人修改 fork**（本地检出 `418dc01`），
  不是官方 upstream harness 的原样复现；upstream 对照为同一检出的 `upstream` remote `5842db8`。
- 上下文摘要压缩、应急压缩、完整请求 token 估计/摘要请求、compact profile、Qwen 模型配置属于
  JungleMist fork 新增（`85965d8`、`8def7f0`、`a6c0d0c` 等），这些新增部分暂未声明许可。
  view_xlsx、工具配置、LastNObservations、提示词模板等 upstream 内容继续保留 SWE-agent MIT notice。
- `context_management.py` 开头不再笼统写“adapted under its MIT license”，改为分组件说明；
  `resources/spreadsheetbench_swe/provenance.json` 保留原哈希，新增逐文件状态与逐组件来源。
- SpreadsheetBench-v2：转换器为 JungleMist 参考 Harbor adapters 改写；`evaluation.py` 快照含 fork 修改
  （`790b710`、`2f4c35d`），`open_spreadsheet.py` 与 upstream 一致。归属补在外层
  `migration_provenance.json`，内层快照 `resources/provenance.json` 不变。
- baseline 文档的输出 cap 说明更正：启用 compaction 的 fork 基线对所有 provider 下发主调用
  `max_tokens`，此前“源仅对 anthropic/ 设 cap”的说法不适用于该 fork 基线。

## 2026-11-04：Harbor 0.22.0 → 0.25.0 升级

- `pyproject.toml` 改为 `harbor==0.25.0`，并用 `uv lock --upgrade-package harbor` 重新解析：只有 harbor 一项升级，另新增传递依赖 `semver 3.1.0`。
- 其余顶层精确 pin 不变：mini-swe-agent 2.4.6（子模块未动）、litellm 1.99.0、openai 2.54.0、pydantic 2.13.5、pyyaml 6.0.3、pytest 8.4.2。这些版本都满足 0.25 的下限（litellm ≥1.92、pydantic ≥2.12 等），不需要跟着升级。PyPI 上已有更新版本（如 openai 3.x、pydantic 2.14），但本次不做无关升级。
- `uv lock --check`、`uv pip check` 均通过。
- 适配 0.25 的改动：
  - `ResearchHarborAgent` 把已弃用的 `SUPPORTS_ATIF` 改为 `capabilities = AgentCapabilities(atif=True)`；
  - 版本 pin 测试改为断言 0.25.0。
- 逐项核对仓库用到的 Harbor 接口，均可用、语义不变：
  - `BaseAgent`、`AgentContext`、`Job`/`JobConfig`、`AgentConfig`/`EnvironmentConfig`/`TaskConfig`、`Task`、`AgentFactory`；
  - `convert_mini_swe_agent_to_atif`：转换逻辑无差异，输出 schema 仍为 ATIF-v1.7；
  - `Trajectory`：模型新增 v1.8；
  - Docker exec 超时错误文本 `Command timed out after N seconds` 不变，三连续超时策略继续生效。
- 验证结果：
  - 默认回归：178 passed, 13 skipped；
  - `RUN_DOCKER_TESTS=1` 全量：184 passed；
  - 生成任务 Docker 测试（`SSB_V2_DATASET` 指向本地 SpreadsheetBench-2 源数据）：7 passed，覆盖 Oracle、nop 和 scripted harness；
  - smoke：本地 smoke、mini/micro Harbor smoke 均通过；mini 完整 SWE 与 micro bash-only SWE 的工作簿任务无异常，奖励与升级前一致，workbook 产物已收集；
  - 297 题以内的数据集 dry-run 通过。
- 已知问题（升级前已存在）：Docker 全量测试末尾有 2 条 `ResourceWarning: subprocess ... is still running`。0.22 下同一套件同样报 2 条 warning；单独运行每个测试文件时都不出现，说明与跨测试的垃圾回收时机有关，不影响结果。另有 1 条 Harbor 内部的 `Task.checksum` DeprecationWarning。
- 升级前的 `pyproject.toml`、`uv.lock` 和 freeze 清单备份在 `/home/sujunhang/agent-harness-research-backup-harbor022/`。回退方法：恢复这两个文件后执行 `uv sync --locked`。

## 2026-11-04：P3 environment 配置独立，交由 Harbor 管理

口径与计划见 `docs/architecture/p3_environment_decoupling.md`。Harbor 是 environment 的一部分：环境的创建、执行、产物收集、重试与销毁由 Harbor 的 Job / JobPlan / Trial 负责。本仓库不另建环境抽象，只把环境配置从启动器代码和 agent YAML 中独立出来，原样传给 Harbor。

- `configs/environments/*.yaml` 的内容是 Harbor `JobConfig` 的子集，可写 `environment`、`artifacts`、`retry`、`n_attempts`、`n_concurrent_trials` 和各项超时倍率，键名与 Harbor 一致。
  - 全仓库只在 `benchmarks/harbor_environment.py` 一处构造 `JobConfig`。
  - 由启动器决定的键（`agents`、`tasks` 等）写进文件会报错。
  - Harbor 的 pydantic 模型会静默忽略未知字段，因此这里额外拒绝拼错的嵌套字段，例如 `environment.override_cpu`。
- 默认配置：
  - `harbor_docker.yaml`：Harbor 单任务和批量运行的默认值，收集 `/mnt/spreadsheet_output` 到 `workbooks`；
  - `harbor_docker_smoke.yaml`：用于 smoke，attempts 和并发均为 1，不收集产物。
  - 两者与改造前写死的值逐字段相同。`configs/experiments/baseline.yaml` 只保留 `smoke` 与镜像 ID。
- `run_harbor_task.py`、`run_benchmark.py`（`--smoke` 与 `--dataset`）和 `run_spreadsheetbench_full.sh` 新增 `--environment-config`。
  - 批量运行初始化时写入 `config_snapshot/environment.yaml`，所有子进程只读这份快照。
  - `run_protocol.json`、`batch_config.json`、`--dry-run` 记录环境配置的来源、哈希和生效值，仅用于溯源。
- 命令超时属于 agent 预算，字段改为 `agent.command_timeout_seconds`，五个 agent YAML 数值不变。
  - 旧写法 `environment.timeout`（含已有快照）仍可读取；新旧写法同时出现且取值冲突，或 `environment` 中出现其他键，都会报错。
  - 它与 Harbor 任务级的 `[agent] timeout_sec` 不同：前者限制单条命令，后者限制整个 agent 阶段，后者可用环境配置中的 `agent_timeout_multiplier` 调整。
- 任务内容（镜像、compose、workdir、verifier）仍由 Harbor 任务目录声明。

```bash
.venv/bin/python scripts/run_benchmark.py --dataset datasets/spreadsheetbench-v2 \
  --agent-config configs/agents/mini_swe.yaml --model-config configs/models/spreadsheetbench_qwen38-27b.yaml \
  --environment-config configs/environments/harbor_docker.yaml
```

验证结果：
- 默认回归：198 passed, 13 skipped；`RUN_DOCKER_TESTS=1` 全量：204 passed；
- 新增 `tests/unit/test_harbor_environment.py`，20 项；
- 与改造前的基线比对：mini/micro smoke，以及完整 SWE 与 micro bash-only SWE 的工作簿任务，Harbor trial `config.json` 中的 environment、artifacts、attempts 字段完全一致，ATIF、`metrics.json`、奖励和 workbook 产物也一致；
- 本地轨迹仅工作目录路径不同；dry-run 仅新增 `environment` 字段。

未包含的内容：sweeps 接入、实验元组、`compare_results.py`、`benchmarks/metrics.py`（P4）；产物声明迁入任务 `task.toml` 需要修改转换器，暂未进行。


## 2026-11-04：environment config 控制 Harbor setup 文档注入

新增 `setup.documentation` 项目配置段：enabled/source/target/entrypoint。
这是原先“纯 Harbor JobConfig 子集”的明确扩展；其余 Harbor 字段仍原样透传。
该段由公共 ResearchHarborAgent.setup() 上传目录并验证入口，成功后向系统提示词追加路径，
覆盖 mini/micro；关闭时无上传或提示。本地 run_agent.py 不受影响。
Python 批量入口将源文档复制到 config_snapshot/documentation，各子任务共用副本。
记录实际文件哈希与 setup 耗时，不引入运行锁、不修改任务/镜像/依赖、不调用模型。
详见 docs/experiments/openpyxl_documentation.md；示例环境 profile 需填写真实文档源目录。
验证：默认回归 216 passed, 17 skipped；新增真实 Docker 4 passed（双 harness × 开/关，脚本模型）。
未捆绑正式 openpyxl 文档内容，调用方提供 source；工程夹具不作为开发文档。


## 正式 openpyxl 文档已准备

已用无网络临时容器核对任务共享镜像的 openpyxl 为 3.1.5。
从官方 https://openpyxl.pages.heptapod.net/openpyxl/ 下载索引列出的 215 页，
保留原始 HTML 并转换为便于 bash 阅读的主体文本；共 434 文件、10,759,721 字节。
许可证来自校验 SHA256 的官方 PyPI 3.1.5 源码包；逐页/逐文件来源和哈希在 provenance.json。
路径：resources/documentation/openpyxl-3.1.5（可重建下载资源，不纳入 Git）。
新增 scripts/prepare_openpyxl_docs.py 和可直接使用的
configs/environments/harbor_docker_openpyxl_docs.yaml；原默认配置保持关闭。
这补充了上一节“未提供正式文档”的状态。准备是一次性操作，不在 trial 中联网下载。
说明见 docs/experiments/openpyxl_documentation.md。

正式资料真实 Harbor Docker setup + 脚本模型 smoke 已通过，核对容器内入口、教程、API、
许可证哈希；297 题批量入口 dry-run 通过。证据：results/openpyxl-docs-setup-validation/。
文档准备/配置针对性测试通过，未调用真实模型、未启动完整 benchmark。

## RSI L1 多轮实验

`configs/experiments/rsi_v1.yaml` 默认使用 train/dev/test = 60/20/20、shuffle seed 42、
两轮 L1 和第 2 轮 test。用 `--experiment-config` 可选择其他协议文件。切分按任务类别进行，
字节完全相同的 `environment/input.xlsx` 放在同一组。类别大小和分组约束会使实际比例与目标比例略有不同。
实际任务 ID、有效配置和逐题配对差写入 `run_protocol.json`。

```bash
.venv/bin/python scripts/run_rsi_experiment.py \
  --dataset datasets/mini-dataset \
  --agent-config configs/agents/mini_swe.yaml \
  --experiment-config configs/experiments/rsi_v1.yaml \
  --output results/rsi-v1-smoke --smoke
```

每轮使用上一轮 train 轨迹生成完整 lesson pack。固定 dev 逐轮和 R0 配对，固定 test 只比较 R0
和配置指定的轮次。各轮观察记录和生效状态保存在对应的 `evolution_round_N/` 目录（2026-11-24 起的布局，见文末）。

RSI 配置将迭代机制和进化策略分成两个字段。设置 `mechanism: online` 可运行双流在线实验。
可选 `strategy: l1` 或 `strategy: l1_l2`。`online.batch_size` 控制每批题数，`online.shuffle` 控制是否按类别
打乱并交错排布，随机性由 `shuffle_seed` 控制。`batch_size: 1` 表示逐题更新。
同一任务的 RSI 和 control 副本分别保存在运行目录的 `tasks/rsi/` 和 `tasks/control/`，
各批结果和进化产物保存在 `batches/`，逐题配对结果与状态记录见 `run_protocol.json`。

选择 `strategy: l1_l2` 时，L1 完成后启动独立的 mini_swe 教练 trial。
教练继承被试模型配置，使用无网络容器和只读证据。候选可替换 lesson 列表，并增删或替换
`inspection_guidance` 和 `verification_guidance` 两个纯文本区块。教练预算配置在 `coach`。
宿主记录候选、决策与生效状态。候选被拒绝或返回空对象时，使用本轮 L1 lesson 并保留已有区块。
`--smoke` 使用脚本候选。真实教练轨迹和用量随独立 trial 保存。

## 2026-11-15：L2 教练失败降级与 coach thinking 参数

两处 L2 协议变更，针对 2026-11-15 在线 run 中 coach trial 触发 Harbor
`AgentTimeoutError` 导致整个实验终止的问题（见
`results/rsi-online-l1-l2-full-20261115-102351/run_protocol.json`）。

1. **coach 失败不再中断实验**。教练 trial 失败（超时、崩溃、候选缺失，即
   `coach_trial` 抛出的 `RuntimeError`）时，`evolve_l2` 记录
   `l2_decision.json` 的 `status: coach_failed_l1_only` 与失败原因，回退写入
   仅含本轮 L1 lesson、保留父级区块的状态（与候选被拒路径同一语义），在线与
   离线编排均继续后续 batch/轮次。`run_protocol.json` 的批次记录与
   `state_after`/`state_sha256` 照常产生。Python 级启动异常（如子进程创建失败）
   仍按基础设施错误终止。宿主侧候选校验失败（`rejected`）语义不变。
2. **coach 模型 thinking 成为实验参数**。实验配置 `coach` 段新增必填布尔字段
   `thinking`：`true`（默认）保持当下行为，请求不携带任何 reasoning 参数，由
   端点 chat 模板默认值决定；`false` 经生成的 `coach_model.yaml` 注入
   `model.thinking: false`，请求经 `extra_body.chat_template_kwargs.enable_thinking=false`
   显式关闭 OpenAI 兼容端点的推理模式。中性池新增
   `common/llm.py:resolve_thinking_config`，模型配置新增 `model.thinking`
   字段（布尔或 null；null 视为未设置），mini 与 micro 两条 subject 路径
   在构建 model_kwargs 时应用；L1 观察者与汇总请求不读取该字段。
   `configs/experiments/rsi_v{1,2}.yaml` 已写入默认值 `thinking: true`。
   注意：这是请求层面的推理开关，不改变教练提示词、步数与 wall-time 预算。

## 2026-11-15：工具与上下文管理独立组合

`configs/agents/mini_swe.yaml` 使用上游 mini-SWE 的原生 `bash`、通用提示词和
`context_management` 扩展。该扩展独立配置 `last_n_observations`、压缩、摘要和输入预算。
`configs/agents/spreadsheetbench_swe.yaml` 在同一 harness 上组合 `context_management` 和
`ssb-tools`。后者只增加 `view_xlsx` 与 `submit`，提示词由该配置中的 `prompt_config` 选择。
`configs/agents/mini_swe_harbor.yaml` 提供用于 Harbor 端到端冒烟测试的最小配置。

旧 `spreadsheetbench_swe` 配置与历史快照仍可载入，新的轨迹把上下文字段写在
`info.context_management`，工具安装信息写在 `info.ssb-tools`。摘要调用继续纳入共享调用预算和
Harbor 用量。旧结果里的上下文和用量字段仍可读取。

## RSI L2 coach 的 best-of-N

教练开启 thinking 且生效温度大于零时，`coach.best_of_n` 控制每轮独立 Harbor 候选数，
默认 3。`coach.temperature` 只覆盖教练，省略时继承模型温度。
同温度对照可选 `configs/experiments/rsi_v2_best_of_1.yaml` 和
`configs/experiments/rsi_v2_best_of_3.yaml`。每组使用独立输出目录。
新 coach 快照显式传递 `chat_template_kwargs.enable_thinking`。历史单任务 launcher
曾省略 thinking 字段，实际请求采用端点默认值。选择规则与续跑记录见
[RSI 设计文档](docs/architecture/rsi_self_improvement.md)。

## 2026-11-24：RSI 策略轴拆为独立 `rsi` 包

L1/L2 方法移到 `src/rsi/`，与 `agent_research` 并列，不导入 `agent_research`、mini-SWE-agent、Harbor 或 LiteLLM。
离线/在线调度和把状态注入 agent 的进化动作留在 `agent_research/optimizations/self_improvement/`。
实验协议文件（`configs/experiments/rsi_v*.yaml`）和 CLI 参数不变，方法、提示词、预算和恢复语义不变。

- 统一输入：`rsi.TrajectoryRecord`，即一个 ATIF 文件加任务元数据。`records.py` 负责从 Harbor 批次输出构造。
- LLM 在 `L1`/`L2` 初始化时配置和校验，包括 vLLM 推理预算的端点探测，且在派发任何 subject 任务之前完成。
  传输由 `agent_research` 注入（`ChatTransport`）。L2 教练的执行方式通过 `CoachRunner` 协议注入（Harbor Docker 沙箱）。
- 输出是结构化的 `rsi.AgentState`（lesson + 提示词区块 + 证据类别，schema_version 2）。L1-only 和 L1+L2
  都写 `state.json`，由 `run_harbor_task.py --rsi-state` 注入；`--lesson-pack` 已移除。
- `--smoke` 现在用脚本化客户端和教练走真实的 L1/L2 代码路径，不再绕过它们。
- `harbor_agent.py` 写出的 ATIF 补回了执行元数据（returncode、raw_output、exception_info、调用 ID 等）。
  失败的运行也会写部分 ATIF。在 `results/` 现有 2,991 条轨迹上，基于 ATIF 的工具错误检测与旧的原生检测完全一致。
- 新的进化目录布局见设计文档。2026-11-24 之前的 RSI 输出只能只读分析，不能 `--resume`。

详见 [RSI 设计文档 · 模块边界](docs/architecture/rsi_self_improvement.md)。

## 2026-12-05 GEPA 上下文实验

运行入口为 `scripts/run_gepa_experiment.py`，配置为 `configs/experiments/gepa_v1.yaml`。五槽提示支持 mini 与 micro，搜索、曝光审计、工作簿成组切分、留出评测和时机交互实验的命令与产物见 [GEPA 实施修订](docs/architecture/gepa_context_optimization.md#8-2026-12-05-实施修订与运行方式)。本地可用 mini-dataset 运行 dry-run 与离线 smoke。
弱任务模型 cell 见 `configs/experiments/gepa_v1_qwen4b_featherless.yaml`：task model 为本地 qwen3.5-4B（8002），反思模型为 Featherless `deepseek-ai/DeepSeek-V4.1-Flash-1017`。qwen3.5-4B 在 SpreadsheetBench-2 上二值 reward 为 0（audit 0/4，补测 Financial/Template 0/6），当前统一使用二值 reward 优先、修改与回归准确率均值次之的评分顺序。真实基线允许零交付，见设计文档第 8.2 节。

## 2026-12-06：官方 SpreadsheetBench-2 `swe_agent` harness 接入

将官方 `RUCKBReasoning/SpreadsheetBench-2`（`main` 分支 commit `3f71185636520f659f1edf303bd1b4d5451bb46b`，`SWE-agent/` 子目录）原样引入至 `third_party/swe-agent/`（`sweagent==1.1.0`、`swe-rex==1.4.0`、MIT 许可），并生成完整 190 文件校验清单 `third_party/swe-agent.provenance.json`；不含个人 fork 压缩扩展，现有 `harbor==0.25.0`、`mini-swe-agent==2.4.6`、`litellm==1.99.0` 等依赖版本保持不变。

- **模块与注册**：`src/agent_research/agents/swe_agent/`（`__init__.py`、`manifest.py`、`runtime.py`、`model.py`、`agent.py`、`trajectory.py`、`adapter.py`）独立实现 `swe_agent` harness，与 `mini_swe`、`micro` 及中性池保持双向导入隔离；通过 `agents/registry.py` 注册并接入共享 Harbor agent `ResearchSweAgent`（`atif.agent.name == "swe-agent"`）。
- **持久化 Bash 会话与全局策略**：`ExecutorDeployment` / `PersistentBashRuntime` 在本地（PTY `/bin/bash --norc --noprofile`）与 Harbor 容器（`/tmp/swe-session-<uuid>/` 守护进程 + Unix socket / 原子文件 IPC 回退）中跨步保持 `cd`、`export`、shell 变量、`$PATH` 与 `/root/state.json`，并在非 root 环境自动将 `/root` 重定向到 `<session_dir>/root`；所有会话命令统一经由 `common/execution.py` 执行，满足连续 3 次命令超时触发 `TimeExceeded`（保留第 3 次超时 observation）与零退出提交协议。
- **扩展与双轨轨迹**：`ResearchSweModel` / `SmokeSweModel` 委托 `common/llm.py:ChatTransport` 处理重试、deadline、采样、`thinking` 与 `max_output_tokens` 上限，不序列化明文密钥；`ResearchSweDefaultAgent` 实现 `Ledger` 共享预算并支持 `context_management`、`gepa_context` 与 RSI `apply_state`；`trajectory.py` 同时写出原生 `.traj`（如 `swe-agent.traj`）与标准 OpenAI-chat `swe-agent.trajectory.json`（`swe-agent-chat-1`），并由 `ResearchSweAgent` 导出 `metrics.json` 与 observation 增强的 ATIF `trajectory.json`。
- **配置文件**：新增 `configs/agents/{swe_agent_harbor,swe_agent,swe_agent_ssb,swe_agent_ssb_compact}.yaml`，说明与 `spreadsheetbench_swe.yaml`（`mini_swe`）对比见 [SWE-agent 基线说明](docs/baselines/swe_agent.md)。

## 2026-12-07：InstructExcel 单操作与 SpreadsheetBench v1 跨用例任务

两套本地数据通过原有 Harbor 单题、批量和轨迹导出入口运行。InstructExcel 的派生子集提交编辑后的工作簿；SpreadsheetBench v1 每题提交一个脚本，在多个输入上复用。数据准备、离线工作簿缓存、评分边界、工程验收和独立 pilot 见[移植与运行说明](docs/data_preparation/workbook_benchmarks.md)。

## 2026-12-07：GEPA 三档初始种子（Weak / Standard / Strong Seed）

为支持 4B 模型在 GEPA 中的“从零优化 / 标准基线 / 优化空间”三组对照，在共用 `configs/prompts/gepa_swe.yaml` 固定占位符骨架的基础上新增两套可优化五槽种子配置，并统一将五槽字符上限设为 `task_framing: 3600`、其余各槽 `1200`：

- **Weak Seed（`weak`）**：`configs/prompts/gepa_swe.yaml`（原极简五槽提示不变，保持默认与既有 `c0` 哈希兼容）；
- **Standard Seed（`standard`）**：`configs/prompts/gepa_swe_standard.yaml`（明确单工具调用、输入输出路径与无关单元格保护协议、四步工作流及错误/格式恢复，对应实验配置 `configs/experiments/gepa_v1_qwen4b_featherless_standard.yaml`）；
- **Strong Seed（`strong`）**：`configs/prompts/gepa_swe_strong.yaml`（细化五步工作流、`view_xlsx`/`bash`/`submit` 参数说明、通用 `openpyxl` 示例、LibreOffice 重算验证策略及分故障恢复，对应 `configs/experiments/gepa_v1_qwen4b_featherless_strong.yaml`）。

可通过实验配置中的 `seed_preset`、`scripts/run_gepa_experiment.py --seed-preset {weak,standard,strong}`、agent 扩展 `gepa_context.seed_preset` 或 `--prompt-config` 切换；详见 [GEPA 设计文档第 8.3 节](docs/architecture/gepa_context_optimization.md#83-三档初始种子weak--standard--strong-seed2026-12-07)。

## 2026-12-07：重新定位 context management 为 Harness 必要组件

1. **研究定位修正**（更新此前将上下文管理与文档注入、RSI 并列为可选干预的表述）：`context_management`（实现仍位于中立模块池 `src/agent_research/optimizations/context_management.py`，经 `extensions` 在 `mini_swe` / `micro` 间复用）是所有真实推理 cell 中 **基础 Harness 的必要组件**，不是可关停的优化干预。
2. **配置要求**：无扩展的 `mini_swe_harbor.yaml`（仍为 Harbor 单题/批量 CLI 的历史默认 `--agent-config`）与裸 `micro.yaml` 仅用于离线脚本 smoke 及底层循环测试；真实模型单题、批量、RSI 与 GEPA 实验必须选用启用 `context_management` 的 agent 配置（如 `mini_swe.yaml`、`mini_swe_v2.yaml`、`spreadsheetbench_swe.yaml`、`gepa_swe.yaml`，或在 `micro` 上显式挂载 `context_management`），且所选模型配置声明的 `max_input_tokens + max_output_tokens`（留出分词误差余量）不得超过推理端点实际加载的上下文窗口（如 vLLM `--max-model-len`）。
3. **API 上下文超限零容忍**：主循环、摘要请求、RSI 观察者/教练、GEPA 反思器等任何模型调用均不应出现 API 上下文超限拒绝或 `ContextWindowExceededError`。此类错误不在研究范围内，一旦发生按配置缺陷排查修复并重跑，不作为模型能力失分、配对差 Δ 或学习/反思语料。


## 2026-12-08：引入 SkillOpt 上下文优化策略

参考 Microsoft Research 开源项目 [microsoft/SkillOpt](https://github.com/microsoft/SkillOpt)（MIT License），新增与 GEPA 对齐的文本空间技能优化策略，用于研究小参数模型对单篇 Markdown 技能文档优化的收益（设计细节见 [SkillOpt 设计文档](docs/architecture/skillopt_context_optimization.md)）：

- **纯标准库核心包 `src/skillopt/`**（零新增第三方依赖，`uv.lock` 保持不变）：实现受保护围栏（`SLOW_UPDATE` / `APPENDIX`）隔离的原子补丁（`insert_after`/`replace`/`delete`/`append`）、`constant`/`linear`/`cosine` 文本学习率衰减、错误/成功双分析师小批次反思（支持 `binary_pass` 与 `partial_progress` 分层）、错误优先分层补丁聚合、Rejected-Edit Buffer 负反馈记忆、Epoch 边界 Slow Update 与跨轮 Meta-Skill、以及严格验证门控和 `dose_0/half/full` + `best_skill.md` 持久化恢复。
- **Harbor 桥接与三套 Harness 接入**：`src/agent_research/optimizations/skillopt_context/` 通过 `<agent_skill>` 常驻前缀（默认 `system`，可选 `instance`）零开销注入并记录完整出站曝光日志与压缩留存 Canary；同步接入 `mini_swe`、`micro`、`swe_agent` 及 Harbor ATIF 同步。
- **同构对照配置与运行入口**：`configs/prompts/skillopt_swe{,_standard,_strong}.yaml` 与 GEPA 三档种子共用完全相同的最小模板骨架与 8,400 字符上限；`configs/experiments/skillopt_v1*.yaml` 与 `scripts/run_skillopt_experiment.py` 复用 `split_manifest.json` 簇切分、128 次评估预算与 §8.2 字典序配对指标；`run_harbor_task.py` 与 `run_benchmark.py` 新增 `--skillopt-skill` 支持直接加载 `best_skill.md` 做跨模型/跨 Harness 迁移评测。

## 2026-12-09：采样扫描（temperature × top_k）

- 模型配置新增可选 `model.top_k`：整数且 >= -1；0 或 -1 表示关闭 top-k 过滤（vLLM 语义）。未配置时不发送该字段，保持端点默认。公共采样解析将其传入请求，`run_harbor_task.py` 生成的 `mini_swe.override.yaml` 不再丢失该字段。
- 新增 `scripts/run_sampling_sweep.py`：固定 agent（`mini_swe_v2`）、prompt、预算与 seed，对每个模型/数据集运行完整网格。默认温度为 0.3/0.7、top_k 为 0/20/50，另加 temp=0 的贪心基线；`top_p` 固定为 1。Qwen3.5-4B 使用 8000 端口，Qwen3.5-9B 使用 8001 端口，默认 `--workers 16`。
- 每格输出到 `<output>/<model>/<dataset>/<cell>/`，并生成 `experiment_config.json`、`sweep_summary.json` 与按题配对的 `comparison.json`；支持 `--dry-run` 与 `--resume`。
- 验证：采样与单题 runner 定向测试 42 passed；两模型 × 两数据集 × 7 格共 28 个 dry-run 通过；9B 单题实跑（temp=0.3, top_k=20, seed=42）提交成功，trajectory 的 model_kwargs 记录了 top_k。

## 2026-12-11：GEPA 样式保留门控与提交后一次修复

- `src/gepa/gates.py` 新增可离线回放的 `atomic_preserving` 训练门控及部署准入：完整配对保留分、严格净负拒绝、打平时连续分与修正修改增量为正、目标格/非目标保留约束；原始分和修正分分别保存。`GepaEngine` 另写 `deployment_admission.json`，不能把训练晋级或验证入档当作可部署证据。
- `post_submission_repair` 是 mini-SWE + `ssb-tools` 的原子工作簿扩展。共享检查器 `resources/atomic_workbook_checker.py` 只读取题面、输入和提交工作簿，按语义检查目标修改、同格非目标属性及范围外内容；首次提交保留 V1，确定失败时最多追加一次 bash 修复，随后确定性复检。可读的 V2 即使复检失败也被选中，只有不可读或中断才恢复 V1；没有第二次模型修复或按隐藏分数选版本。
- R 使用 `configs/agents/gepa_swe_repair.yaml`；`configs/environments/harbor_docker_repair.yaml` 额外把完整 `/mnt/spreadsheet_output` 收集到 `submission_full/`，保留 `r_arm/v1.xlsx`、`v2.xlsx`、两份检查报告和 `state.json`。修复查询使用保留原始轨迹的精简确定性上下文，不额外触发压缩摘要请求；主体、修复、反思和传输重试分别记账。
- `scripts/replay_atomic_gates.py`、`verify_repair_offline.py` 提供零推理历史验收；`analyze_repair_development.py`、`prepare_gate_repair_final.py` 分别执行真实开发停线和按准入锁定终评。本轮 B/R 与 seed 43 新搜索使用旧短 weak C₀（槽哈希 `0ae4c5c8…`），不要与此前原子实验的长 C₀（`bb0cf9cc…`）混用。终评支持共享 B 的 B/G/R 三臂逐题表和分对推进门槛；首轮不做 G+R，也不推断交互作用。
- 本轮实际结果见 `results/gepa-gate-repair-20261211/experiment_summary.json`：R 开发 8/8 可评分、3 次触发、2 次 bash 修复、0 次“V1 严格失败→最终严格通过”、0 次误报/伤害，记为证据不足并停止。G seed 43 完成 3 提案，c1/c3 因连续分无正增量拒绝，c2 入档；c2 六题验证为 0 赢 0 输 6 平，连续分 +4.17pp、同格保留 +8.33pp，但无严格净胜，部署准入失败。两条路线均未获终评许可，12 题终评为 0 次；实际主体派发 41、反思 5、R 额外修复请求 3，上下文超限 0。该结果不作统计显著性或真实工作簿泛化结论。

### 2026-12-11 · InstructExcel 工作簿任务扩充

原子操作扩充版含 56 题、32 个工作簿，目录为 `datasets/instructexcel-workbook-atomic-expanded`。历史 28 题仍可通过原目录复现。**instructExcel 派生的公式题**单独放在 `datasets/instructexcel-derived-formulas`，共 13 题、5 个工作簿。公式评分检查原输入及两组变化输入上的重算结果。生成命令、类别数量、评分规则与现有划分见[数据准备说明](docs/data_preparation/workbook_benchmarks.md)。

## 2026-12-12：CodeBuddy 上的 GEPA 和 SkillOpt

两个实验入口可直接选用 [GEPA 配置](configs/experiments/gepa_v1_codebuddy.yaml) 和 [SkillOpt 配置](configs/experiments/skillopt_v1_codebuddy.yaml)。两者保留 CodeBuddy Code 2.109.3 的原生并行工具语义、`context_management` 和 `ssb-tools`。GEPA 的 A、B 两组仅改变状态提醒时机。SkillOpt 的默认技能位置为 system。两个方法分别用各自的初始候选作为对照。

运行命令、候选部署、上下文预算和 Docker 验证见 [CodeBuddy 实验说明](docs/baselines/codebuddy.md#gepa-和-skillopt)。实验入口的 `--smoke` 使用合成评分。另有使用真实 CLI、Harbor、Docker 和 verifier 的脚本响应测试，覆盖单题、批量快照与轨迹回读。

## 2026-12-12：外部大模型教练的 RSI 与 DeepSeek thinking 开关

RSI 默认仍是被试**自我教练**（观察者与教练沿用被试模型）。本次新增把 L1 观察者和 L2 教练交给**外部模型**的入口，用于研究“固定强教练能把这些被试提升多少”（[设计文档](docs/architecture/rsi_self_improvement.md#external-observer-and-coach-model-2026-12-12)）：

- **入口**：`scripts/run_rsi_experiment.py --rsi-model-config MODEL_YAML`。该档案与同一 agent 配置组合，RSI 的采样、请求策略和 token 上限都取自它；L1/L2 设置在派发任何被试任务之前校验。
- **不变的边界**：语料白名单不变，证据只来自本 cell 自己的 RSI 流轨迹；`validate_observer_subject(external=True)` 改为核对来源批次与被试模型一致，并把观察者与被试模型一并写入 `observer_provenance.json`。教练沙箱沿用固定 harness 与提示词（仪器恒定），密钥只经 `AGENT_RESEARCH_L2_COACH_KEY` 传给子进程。
- **溯源**：`run_protocol.json` 记录 `rsi_model`（模型名、端点哈希、档案哈希、请求策略，不含密钥）；`--resume` 拒绝更换 RSI 模型；没有该字段的记录是自我教练运行。新增 `--wall-time`，与 `--steps` 并列显式固定被试时间预算。
- **构念变化**：这类 cell 度量的不再是自教练能力，而是外部经验被接受的程度；RSI 模型属于仪器，相互比较的 cell 之间必须固定。
- **`model.thinking_style`**：`chat_template_kwargs`（默认，vLLM）或 `deepseek`（`thinking: {"type": "enabled" | "disabled"}`）。DeepSeek API 忽略 `chat_template_kwargs`、默认开启推理、且 `max_tokens` 包含推理 token；因此评审与回退请求的 `thinking=False` 必须走 `deepseek` 风格，推理预算用 `mode: total_only`。所有调用 `resolve_thinking_config` 的路径都生效，含 RSI 的 `TransportClient` 与教练的 `coach_model.yaml`。
- **协议与档案**：`configs/experiments/rsi_v4_external_coach.yaml`（在线、`batch_size: 10`、`l1_l2`、thinking 开、L1 `self_consistency.n: 3`、L2 `best_of_n: 3`）与 `configs/models/remote_deepseek_flash_rsi.yaml`。三项预算在真实 SpreadsheetBench 轨迹上校准后定稿：观察者 `context_tokens` 8000→24000（选择 judge 要看全部证据加全部候选包，8000 在该端点分词下溢出，会让每个有争议的轮次退化为 `failed_retained_previous`）；两层推理额度 2048→4096（默认 effort 下实测推理约 1,800 token）；教练 `steps` 8→16（8 步时三个校准候选有一个没写出候选、另一个在最后一步才写）。
- **分析**：`scripts/analyze_rsi_online.py --run DIR [--run DIR ...] [--output FILE.md]` 只读运行目录：同题配对效应（按题与按工作簿族的 bootstrap 区间）、第 1 批同配置噪声估计、按已进化轮数的剂量–响应、结果类别与失败模式、RSI 轨迹与外部模型 token 账本。二值 `reward` 仍是主指标，同时报告 `modification_accuracy`、`regression_accuracy` 及其逐题均值，供二值贴地的 cell 使用。

```bash
.venv/bin/python scripts/run_rsi_experiment.py \
  --dataset datasets/spreadsheetbench-v2 \
  --agent-config configs/agents/mini_swe_v2.yaml \
  --model-config configs/models/local_qwen35-4b-8000-safe.yaml \
  --experiment-config configs/experiments/rsi_v4_external_coach.yaml \
  --rsi-model-config configs/models/remote_deepseek_flash_rsi.yaml \
  --workers 10 --steps 50 --wall-time 1500 \
  --output results/rsi-external-coach-qwen4b
```

### 2026-12-12 · 外部教练 RSI 的 thinking 关闭变体

按实验要求，RSI 的 DeepSeek 模型关闭 thinking、L1 不做 self-consistency，其余协议保持不变：
`configs/experiments/rsi_v5_external_coach_nothink.yaml`（相对 `rsi_v4_external_coach.yaml` 仅
`observer.thinking` / `coach.thinking` 置 false 并移除 `observer.self_consistency`；`coach.best_of_n` 保留
但在 thinking 关闭时只运行一个候选）。关闭 thinking 后推理 token 为 0（真实校准：L1 九次调用 7.2 秒、
L2 单候选 28 秒），输出上限退化为答案额度（观察 512 / 综合 2048 / 教练 2048）。该条件与 thinking 开、
n=3 的运行不可混同比较。运行目录 `results/rsi-external-coach-nothink-20261212/`。

### 2026-12-13 · 外部教练在线 RSI 结果（thinking 关闭变体）

两 cell 完成 30/30 批（SpreadsheetBench-2 297 题，在线 batch=10，4B@8000 与 9B@8001 各并发 10）：

- 二值 reward 无效应：4B 两流各 1 次通过（不一致对 1:1，p=1.0）；9B control 0、RSI 2（p=0.5）。
- 连续均值（第 2 批起同题配对）：4B **+3.32pp**（95% CI [−0.46, +6.99]，263 对）、9B **+1.25pp**（[−2.49, +4.99]，281 对），均跨 0；按题与按工作簿族重采样一致。
- 机制：两模型多数失败是“从未产出输出工作簿”（4B 64%、9B 58%），学到的 guidance 未实质降低无输出率（约 1–2pp）；4B 在成功进化 1–5 次剂量上出现 +10.97pp（[+3.93, +18.28]）后消失，剂量与批次顺序混杂。
- RSI 轨迹：每 cell 29 轮进化；L1 成功 26/29 与 27/29（失败均为 category 路由不符并保留上一状态），L2 接受 22/26 与 21/27（其余被宿主校验器拒绝）；最终各 6 lesson + 2 区块；观察者 schema 合规率约 91%。
- 成本：DeepSeek 全流程约 ¥9.41；RSI 输入约 850 万 token、输出约 28 万。
- 报告：[docs/analysis/rsi-external-coach-20261212.md](docs/analysis/rsi-external-coach-20261212.md)；机器产物在 `results/rsi-external-coach-nothink-20261212/`。

条件分析补充（两流都产出工作簿的配对任务）：4B 回归准确率 **+5.23pp**（按工作簿族 95% CI [+0.29, +11.79]，按题 [0.00, +12.14]，符号检验 p=0.44）——RSI 的有限质量效应主要体现在“少破坏原有单元格”；修改准确率 +2.13pp、9B 修改 +5.03pp / 回归 +1.88pp 均不显著。产出差异（仅 RSI/仅 control 产出）4B 47/36（p=0.27）、9B 42/38（p=0.74）。

交付率显著性补充：总体无显著差异（4B 30.6%→34.5%，Δ +3.87pp，p=0.27；9B 42.1%→43.5%，Δ +1.41pp，p=0.74）；4B 在成功进化 1–5 次剂量上交付率 +12.86pp（[0.00, +25.71]，p=0.093），与同剂量的准确率增益一致。报告第 3 节同时给出全配对、两流都交付、交付率三种口径。

工具报错分析（报告 §5.4）：工具报错轨迹提取已用于 L1 学习（4B 29 轮共提取 2,379 条、9B 1,401 条；4B 90/146、9B 101/158 条 lesson 引用工具错误证据）。但配对检验**没有显著证据表明 RSI 改善工具报错处理**：按调用数归一后错误率 4B −0.85/100 次（n.s.）、9B −0.10（n.s.）；修复端点方向一致偏向 RSI（格式错误恢复 +5.9pp/+7.4pp、执行错误恢复 +2.5pp/+1.6pp、重复签名率 −2.5pp/−2.2pp）但全部区间跨 0。4B 任务级错误发生率 +7.0pp（p=0.027）是暴露效应（调用更多），不是指导变差。

## 2026-12-15：CodeBuddy 上的上下文优化实验（Qwen3.5-9B × DeepSeek deepseek-flash）

在 CodeBuddy Code 2.109.3 harness 上对本地 `qwen3.5-9b`（端口 8001，`local_qwen35-9b-256k-safe.yaml`）运行 GEPA 与 SkillOpt 两套相互独立的上下文优化实验（独立配置 `configs/experiments/{gepa,skillopt}_codebuddy_qwen9b*.yaml`、agent `configs/agents/codebuddy_{gepa,skillopt}_qwen9b.yaml`，优化模型 DeepSeek API `deepseek-flash` / `remote_deepseek_flash_optimizer.yaml`）。数据集为 `spreadsheetbench-v1-subset`、`instructexcel-workbook-atomic-expanded`、`instructexcel-derived-formulas`，每种方法与数据集都运行 weak/standard/strong 三档初始种子，共 18 个 cell。为适配本地单端点计算量，本轮使用冻结测试评估面板（8/8/6 题、按工作簿簇分层，`configs/splits/codebuddy_opt_{v1,expanded,formulas}.json`）、每任务 20 次模型调用 / 1200s 墙钟、GEPA 单 A 组（2 候选 / 10 次评估）、SkillOpt 2 epoch × 1 step（12 次评估预算），并启用 observation truncation；同时补充了 v1 的 `solve.py` 种子模板与 GEPA/SkillOpt 对 reward-only 数据集（v1、derived formulas）的支持。

- **GEPA**：9 个 cell 全部未部署改写文本（锁定 `c0`），留出配对 Δ=0（95% CI [0,0]），主要搜索结局为门控打平拒绝、反射输出未通过 JSON/槽长校验或预算耗尽；唯一进入候选池的 derived weak 候选在验证集与 `c0` 打平，按更短更早规则锁定 `c0`。
- **SkillOpt**：5 个 cell 通过验证门控并改变技能文本；仅 `instructexcel-workbook-atomic-expanded / standard` 出现正向二值差异：25.0%→62.5%（**+37.5pp**，簇 bootstrap 95% CI [+12.5,+75.0]，3 胜 0 负 5 平；精确 McNemar p=0.25，样本不足，仅方向性证据）。其余 cell 的点估计为 0；v1 三档均 12.5%，derived standard/strong 基线已达 100%。expanded standard 正向 cell 平均总 tokens +9,312/题（+12.5%，CI 跨 0，p=0.094），输出 tokens +237/题（p=0.0004），轮次 +0.5（p=0.33）、工具调用 +0.875（p=0.14）。
- **用量与故障**：全部 412 条任务记录输入 51,864,940 / 输出 867,180 tokens；GEPA 33 次优化器调用、SkillOpt 55 次（DeepSeek usage 无 cost 字段，只有 token 账本）。4 条 held-out 基础设施失败（CodeBuddy CLI stdout 混入 `可能正确编码: gbk` 非 JSON 行导致 worker 退出）经一次重试后 SkillOpt expanded weak 3 题、derived weak 1 题仍缺失，已按未评分取 0/1 报告效应界；无上下文超限。
- **产物与报告**：[分析报告](docs/analysis/codebuddy-context-optimization-20261214.md)、机器产物 `results/codebuddy-context-opt-20261214/{gepa,skillopt}/...` 与 `analysis/{analysis.json,cells_summary.csv,per_task.csv,report.md}`；编排入口 `scripts/run_codebuddy_context_optimization.py`、分析入口 `scripts/analyze_codebuddy_context_optimization.py`。

## 2026-12-15 / 12-16：CodeBuddy 上下文优化实验（Qwen3.8-27B × DeepSeek deepseek-flash）

将同一 18-cell 实验矩阵（GEPA / SkillOpt × `spreadsheetbench-v1-subset` / `instructexcel-workbook-atomic-expanded` / `instructexcel-derived-formulas` × weak/standard/strong）的任务模型改为本地 `qwen3.8-27b`（端口 8000，`configs/models/local_qwen38-27b-8000-safe.yaml`，`max_input_tokens=232000`、`max_output_tokens=8192`），优化模型保持 DeepSeek API `deepseek-flash`。配置文件为 `configs/experiments/{gepa,skillopt}_codebuddy_qwen38-27b*.yaml` 与 `configs/agents/codebuddy_{gepa,skillopt}_qwen38-27b.yaml`；数据集、冻结测试面板（`configs/splits/codebuddy_opt_{v1,expanded,formulas}.json`）、v1 `solve.py` 种子、预算（20 步 / 1200s 墙钟 / 120s 命令超时）、`context_management`（含 observation truncation）、`ssb-tools` 与 reward-only 支持均沿用 9B 轮次。因本机 27B 在长上下文下的吞吐/延迟，实际调度为：non-v1 12 并发（6 cells × 2 workers）；v1 搜索/训练 4 并发（2×2），audit 与 held-out 评估每 cell 1 worker（两 cell 总 2 并发）；`scripts/run_codebuddy_context_optimization.py` 新增 `--audit-workers` / `--evaluate-workers` 支持该分阶段并发。

- **结果**：GEPA 9 个 cell 全部锁定初始 `c0`，配对 Δ=0；SkillOpt 仅 `expanded / standard` 接受技能改写（2301→3645 字符），留出测试 **62.5%→87.5%，Δ=+25.00pp**（簇 bootstrap 95% CI `[0.0,+62.5]`，2 胜 0 负 6 平，精确 McNemar p=0.500），其余 8 个 cell Δ=0。derived formulas 在 27B 上基线接近/达到饱和（100%，SkillOpt strong 83.3%）。
- **v1 墙钟缺失**：27B 在 v1 困难题上单题输出 30–49k tokens，1200s 墙钟使 v1 留出缺失 14/48 题（GEPA weak/standard/strong 缺 4/3/2；SkillOpt 缺 3/0/2），已报告缺失效应界（例如 GEPA weak ±50pp、SkillOpt standard 0pp）；所有已评分 v1 配对 Δ=0。371 条任务记录累计输入 47,223,157 / 输出 2,957,213 tokens；47 条记录为墙钟超时/CodeBuddy 工具钩子错误，无 API 上下文超限。
- **正效应 cell 效率**：`expanded/standard` 平均总 tokens 94,665→78,954（−16.6%，CI `[-43,772,+3,837]`，p=0.161），输出 tokens −48.4%（p=0.179），平均轮次/工具调用 6.375→5.500（Δ −0.875，p=0.088）。
- **产物与报告**：[Qwen3.8-27B 分析报告](docs/analysis/codebuddy-context-optimization-qwen38-27b-20261215.md)、机器产物 `results/codebuddy-context-opt-qwen38-27b-20261215/analysis/{analysis.json,cells_summary.csv,per_task.csv,report.md}`、任务级恢复工具 `scripts/recover_codebuddy_heldout.py`。

## 2026-12-16 / 12-17：CodeBuddy 上的外部教练在线 RSI（Qwen3.5-9B × DeepSeek deepseek-flash）

在 CodeBuddy Code 2.109.3 harness 上运行外部大模型教练的在线 RSI L1+L2（`configs/agents/codebuddy_rsi_qwen9b.yaml`：`context_management` + `ssb-tools`，100 步 / 1500 秒 / 120 秒命令超时；`configs/experiments/rsi_v6_external_coach_nothink_batch20.yaml`：`batch_size 20`、`strategy l1_l2`、shuffle seed 42、观察者/教练 thinking=false、无 self-consistency、`coach.steps 40`）。任务模型为本地 `qwen3.5-9b`（8001，`local_qwen35-9b-256k-safe.yaml`），RSI 模型统一为 DeepSeek API `deepseek-flash`（`remote_deepseek_flash_rsi.yaml`，`thinking_style: deepseek`）；数据集 `datasets/spreadsheetbench-v2` 共 297 题 / 15 批（14×20 + 17），每流 `--workers 20`。运行目录 `results/rsi-codebuddy-external-coach-nothink-20261216/`（2026-12-16 14:02 → 2026-12-17 03:30）。

- **结果摘要：** 15/15 批完成；control 295/297、RSI 296/297 正常评分；3 个基础设施错误任务（control 2、RSI 1）均为 CodeBuddy 工具 hook 竞态 `Missing terminal CodeBuddy tool hook`，剔除配对；**0 次 API 上下文超限**。二值 reward 两流均为 0（不一致对 0:0）。第 2 批起 274 对的连续均值 26.17%→26.89%（**Δ +0.72pp**，95% CI 按题 [−3.17, +4.64]、按族 [−2.80, +4.15]）；修改准确率 −0.05pp [−2.45, +2.29]、回归准确率 +1.49pp [−5.33, +8.17]，均跨 0；第 1 批 k=0 噪声 +2.40pp [−16.47, +20.70]。两流都产出工作簿的 93 对连续均值 +1.25pp [−2.84, +5.36]；交付率 49.64%→50.73%（p=0.83）。类别/剂量均为方向性且不显著（`Financial_Model` 连续均值 +3.75pp；6–10 轮 +3.35pp、11–15 轮 −3.51pp）。
- **任务轨迹：** TimeExceeded 为主（control 190、RSI 195），无输出工作簿 150/146 题；每题平均输入 0.88M/0.90M tokens、输出 12.6k/12.4k、模型调用 33.1/34.0、工具调用 51.2/49.4。工具报错率每 100 调用 20.44→20.34（p=0.85），恢复/重复签名率无显著变化（`analysis/tool_errors.json`）。
- **RSI 轨迹：** 14 轮进化：L1 成功 13/14（第 6 轮 `Lesson route lacks matching evidence` 保留上一状态），13 个 L2 候选全部接受（thinking 关闭下 `effective_n=1`）；最终状态 6 条 lesson（5 Debugging + 1 Financial_Model）+ 2 个全局区块；277 个后续 RSI 任务注入区块，125 个（93 Debugging + 32 Financial_Model）额外获得路由 lesson。RSI token：L1 输入 176,595 / 输出 15,412，L2 输入 7,717,669 / 输出 74,816，推理 token 0。
- **赛前校准与 harness 修正：** CodeBuddy CLI 的 600s 单请求超时与墙钟到期：session 单请求上限设 540s、`DeadlineExceeded → StopDecision(TimeExceeded)`、worker 计时器延后 30s、写回断开保留部分轨迹并记 `TimeExceeded`；worker 跳过非 JSON stdout 行（`可能正确编码: gbk`，此前 1.7% 错误来源）；L2 教练步数在真实 CodeBuddy 证据上由 16 校准为 40（16 步 3/3 未写出候选；32/40 步均产出可接受候选）。详见 `docs/baselines/codebuddy.md`。
- **产物与报告：** [分析报告](docs/analysis/rsi-codebuddy-external-coach-20261216.md)；机器产物 `results/rsi-codebuddy-external-coach-nothink-20261216/analysis/{report.md,summary.json,tasks.csv,tool_errors.json}`；任务/RSI 轨迹在 `results/rsi-codebuddy-external-coach-nothink-20261216/` 各 trial 与 `batches/*/evolution/`。
