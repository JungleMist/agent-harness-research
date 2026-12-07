# agent-harness-research 项目描述文档

- 撰写日期：2026-11-05
- 状态基准：按当前工作区撰写，**包含截至该日尚未提交的变更**（RSI 全套代码尚未纳入版本控制，micro 配置定位有未提交调整，详见附录 B）
- 姊妹文档：`README.md`（编年体，最新日期章节优先）、`AGENTS.md`（代理工作约定）、`BENCHMARK_PROTOCOL.md`（基准记录语义）、`docs/architecture/`（三份架构决策文档）
- 本文回答两个问题：**一、项目的模块化实现情况；二、RSI 研究的迭代机制与策略**

---

## 0. 项目概览

本仓库是一个研究 **agent-harness（智能体执行框架）优化** 的实验脚手架。它不追求产品化，而是围绕一个固定基线做可归因的对照实验：

- **固定基线**：Harbor 0.25.0（2026-11-04 从 0.22.0 升级）+ mini-SWE-agent 2.4.6（上游子模块锁定、永不修改）；Python 3.13.x，uv 锁定依赖。
- **当前基准**：SpreadsheetBench-2（`datasets/spreadsheetbench-v2`，297 个 Harbor 格式任务；另有 4 任务 `mini-dataset`），通过 Harbor Docker 容器执行。任务镜像由 `benchmarks/adapters/spreadsheetbench_v2/` 从官方数据原生转换生成。
- **执行模型**：agent 循环与模型调用运行在宿主 `.venv`；模型生成的 shell 命令经中立的 `HarborExecutor` 桥接进任务容器。任务镜像需提供 `/workspace`，工作簿产物从 `/mnt/spreadsheet_output` 收集到每题 `artifacts/workbooks/`。
- **提交协议**：agent 以 `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` 作为首行输出且命令返回码为 0 才算提交；`Submitted / LimitsExceeded / TimeExceeded` 三种退出状态全部进入 verifier 评分，其余状态直接报错。

**研究问题（因子化处理效应）**：一个 *cell* = 模型 × 基础 harness 的组合。每种优化——上下文管理、文档注入、RSI 经验复用等——都是**可独立启用的干预**。实验先在 cell 内计算配对差 Δ = metric(处理) − metric(对照)（增量效应用 A+B 对 A 比较），再比较 Δ 跨 cell 的系统性差异；剂量参数（迭代轮数、预算）须预先声明并记录剂量–响应。绝对分数只作基线语境，同时报告不确定度、评分覆盖率、失败与实际资源消耗。

> 2026-12-07 注：上下文管理（`context_management`）已从“可独立启用的实验干预 / 研究变量”重新定位为**基础 harness 的必要组件**（代码仍保留在中立模块池 `optimizations/context_management.py` 以跨 harness 共享；无扩展的 `mini_swe_harbor.yaml` 与裸 `micro.yaml` 仅用于离线脚本 smoke 或循环测试）。任何模型 API 上下文超限（context length / window exceeded）错误均不在研究范围内，在有效实验中绝不应出现；本文第 0 节、§1.6、§2.1 中将 `context_management` 列为可选干预或“研究变量”的表述均为 2026-11-05 时点的历史快照，现行口径以此注及 `README.md` 最新章节为准。

**选择代数**：`(harness + extensions) + model + (datasets + environments)`——harness 与 extensions 轻度绑定（由 `configs/agents/` 的一个 YAML 表达一个组合），model 完全自由（`configs/models/`），environment 由 Harbor 管理（`configs/environments/` 是 Harbor `JobConfig` 子集），任务内容由 Harbor 任务目录声明。

**当前测试状态**：`uv run --locked pytest -q` → **229 passed, 16 skipped**（默认跳过需要真实 Docker 的集成测试；`RUN_DOCKER_TESTS=1` 后 2026-11-03 时点为 146 项全通过）。

---

## 第一部分：项目的模块化实现情况

模块化改造的设计文档是 `docs/architecture/harness_modularization.md`（2026-11-03，P0–P2 已实施，§7 记录实施时的修订）。以下按"动机 → 架构 → 各层实现 → 测试与验收 → 状态总览"展开。

### 1.1 改造动机：2026-11-03 诊断出的七类弊端

改造前仓库只有 mini-SWE-agent 一种 harness，跨层共享靠 import 具体类、硬编码文件名与复用具体异常类型。设计文档 §2 归纳的弊端（**2.1 为根因**）：

| # | 弊端 | 表现 |
|---|---|---|
| 2.1 | **契约层缺位（根因）** | `agents/base.py`、`common/llm.py` 等全部是空占位符，无处定义"harness 必须长什么样、模块以什么接口接入" |
| 2.2 | 基准层焊死 mini-swe | `harbor_agent.py` / `harbor_dataset.py` / `run_harbor_task.py` 硬编码 `ResearchMiniSweAgent` 与 mini 适配器 |
| 2.3 | `common/` 名义中立、实际依赖 minisweagent | `common/execution.py` 抛 mini-swe 的异常类型；`task_metrics.py` 硬编码 mini 的轨迹文件名 |
| 2.4 | 配置组合层枚举具体 harness | `compose_config()` 用白名单枚举 harness，"注册机制"不存在 |
| 2.5 | 适配器上帝对象 | `agents/mini_swe/adapter.py`（当时 258 行）混合八种职责，且 import 副作用污染环境变量 |
| 2.6 | 溯源、文件名、ATIF 转换按 mini-swe 写死 | `harness_source_sha256` 硬编码 mini 文件清单 |
| 2.7 | 优化器与指标读取的类型绑定 | `optimizations/context_management.py` 直接操作 mini-swe 的 `History` 类型，研究变量无法跨 harness 复用 |

改造方针（§3）的核心不是发明新模式，而是**给既有模式命名**：代码里已隐式存在中间件链（`SpreadsheetModel(CredentialSafeLitellmModel(LitellmModel))`、`SpreadsheetEnvironment(ExecutionEnvironment(LocalEnvironment))`），改造将其显式化为少量稳定的 socket（端口 + 中间件 + 观察者 + 终止规则 + 解析器），使链上每一环变成可独立选择、可声明兼容性、可跨 harness 复用的模块。

### 1.2 总体架构与依赖方向

```
契约（agents/base.py —— 仅标准库，不出现任何第三方/harness 名字）
   ↑
模块池（common/ + tools/ + optimizations/ —— 中立，不 import 任何 harness 包）
   ↑                              ↑
agents/mini_swe/              agents/micro/        （两个 harness 互不 import）
   ↑                              ↑
基准层（benchmarks/ —— 只认注册表 agents/registry.py 与契约类型）
```

验收判据（可 grep，且由 `tests/unit/test_composition.py::test_dependency_direction` 强制）：`common/`、`optimizations/`、契约文件中 grep 不到 `minisweagent` 或任何具体 harness 名；`agents/micro/` 与 `agents/mini_swe/` 互相 grep 不到对方。

改造同时显式化了六个**不可回退的不变量**：上游子模块永不修改；无运行锁（哈希/快照仅溯源）；凭证不落盘不进轨迹；每任务失败隔离；全局执行策略语义不降级（命令超时转工具反馈、三连续超时 → `TimeExceeded`、完成命令清零计数）；指标计数规则不倒退（summary 请求计入 tokens/model_calls、rounds 与 model_calls 区分、cache 是 input 子集、缺失值保持 null 带完整性标志）。

### 1.3 契约层：`agents/base.py`（109 行，仅标准库）

| 构件 | 内容 |
|---|---|
| `ExitStatus` | 闭集枚举 `Submitted / LimitsExceeded / TimeExceeded / Other`；`parse()` 把未知状态（格式错误、异常名）归入 `OTHER` |
| `GRADABLE_EXIT_STATUSES` | 只有前三种可进入 verifier；`StopDecision(OTHER)` 直接 `ValueError` |
| `StopDecision` | 中立停止请求（携带需先记录的消息与 reason）；每个 harness 自行翻译为本方循环的终止机制——这是唯一 harness 专属的部分 |
| `CAPABILITIES` | 8 项能力词表（见下表），harness 的 `provides` 与模块的 `requires` 都用它 |
| `HarnessManifest` | 冻结 dataclass：`name/version/provides/sources（溯源文件清单）/native_trajectory/harbor_agent_name/display_name/atif_agent_name/version_key/default_agent_config/limits`；`provides` 出现未知能力即报错 |
| `Executor` / `Ledger` / `HarnessAdapter` | 三个 `Protocol`：同步命令执行；共享调用/成本预算（`reserve` 超限即抛）；适配器统一入口（`run()` 返回退出信息与原生 chat 轨迹，`resolve_*` 三个配置解析方法） |

能力词表（`agents/base.py:48-57`）：

| 能力 | 含义 |
|---|---|
| `transport.request` | 自定义模型请求（工具 schema、无工具辅助请求） |
| `context.prepare` | 每次请求前面向模型的历史变换 |
| `budget.ledger` | 辅助模型调用共享 agent 调用/成本预算 |
| `parser.actions` | 自定义动作解析与格式错误反馈 |
| `observation.format` | 自定义观测渲染 |
| `execution.middleware` | 包装命令执行（超时、helper 安装） |
| `termination.stop` | `StopDecision` 以可评分状态结束运行 |
| `loop.control` | 改动循环本身（重启、分支、重写持久化历史） |

关键差异：**micro 提供全部 8 项；mini_swe 提供除 `loop.control` 外的 7 项**。这不是要修补的缺陷，而是 mini 的真实边界（上游 `DefaultAgent.run()` 拥有循环），已显式化并可机器判定。

### 1.4 注册表：`agents/registry.py`（61 行）

只存 import 字符串、惰性加载，import 注册表本身不触发任何 harness 包的 import 期配置：

- `HARNESSES`：`mini_swe`（manifest/adapter/harbor-agent 三元组指向 `agents/mini_swe/` 与 `benchmarks/harbor_agent.py:ResearchMiniSweAgent`）、`micro`（指向 `agents/micro/` 与 `ResearchMicroAgent`）。
- `EXTENSIONS`：目前唯一注册扩展 `spreadsheetbench_swe` → `optimizations/spreadsheetbench:MANIFEST`。
- `load_adapter(agent_config, model_config, prompt_config)`：组合配置后按所选 harness 实例化适配器——基准分发层与所有启动脚本的唯一 harness 选择入口。

### 1.5 配置组合与能力校验

**一个 agent YAML = 一个 harness + 有序 extensions 列表 + loop 预算**。一个文件即一个可测、可复现的组合单元（输出命名取 config stem，不受影响）。

`common/composition.py::check_composition()`（由 `compose_config` 在每个适配器构造时调用）在**配置期**完成：

1. 逐扩展计算 `missing = module.requires - harness.provides`，非空即报错，错误信息列出 harness 名、失败扩展、缺失能力全名，以及 harness 实际提供的完整能力清单——"校验失败是配置错误，不是运行期惊喜"。
2. 层序断言：`LAYERS = ("transport", "semantic", "execution")`（外层在前），extensions 列表必须按层序书写。
3. 成功时返回组合报告 `{"harness", "harness_version", "provides", "extensions": [{name, layer, requires}]}`，写入 `--dry-run`、`run_protocol.json` 与 Harbor 上下文元数据。

配套的归一化规则（`common/config.py`）：legacy `harness.name: spreadsheetbench_swe`（含历史快照）读作 `mini_swe` + 该扩展；无 `harness` 段默认 `mini_swe`；未知 harness/扩展名、重复选择同一扩展、legacy `environment.timeout` 与 `agent.command_timeout_seconds` 冲突均为配置错误。

当前 agent profiles：

| profile | harness | extensions | 预算（steps/cost/wall/命令超时） | 定位 |
|---|---|---|---|---|
| `mini_swe_harbor.yaml` | mini_swe | — | 30 / 0 / 1200s / 60s | Harbor 单任务/批量默认 |
| `micro.yaml` | micro | — | 30 / 0 / 1200s / 60s（与上者对齐） | **需要循环级控制（`loop.control`）的实验的基础 profile** |
| `mini_swe.yaml` | mini_swe | spreadsheetbench_swe，`tools: bash_only` | 50 / 0 / 3600s / 120s | SpreadsheetBench SWE **bash-only 消融对照** |
| `spreadsheetbench_swe.yaml` | mini_swe | spreadsheetbench_swe，全工具（bash/submit/view_xlsx） | 50 / 0 / 3600s / 120s | SWE-agent 配置的**可选复现基线** |
| `openhands.yaml` | — | — | — | 刻意留空的占位符 |

未提交的定位修订：删除了 `micro_spreadsheetbench.yaml`（原 micro + SWE 扩展镜像配置），`micro.yaml` 注释改为"需要底层解耦的实验的基础 harness"。现行方针（AGENTS.md/CLAUDE.md 同步更新）：**mini_swe 钩子能表达的实验一律用 mini_swe；只有需要循环级控制时才保留 micro.yaml 基础 profile**。测试中需要 micro + 扩展组合时由 `micro_fixture` 辅助函数在测试本地即时合成。

### 1.6 中立模块池（永不 import harness 包）

| 模块 | 行数 | 职责 |
|---|---|---|
| `common/llm.py` | 240 | 模型 transport 从 mini 适配器下沉的中立实现：`ChatTransport`（凭证安全、无工具辅助请求、请求事件留档）、`RequestPolicy` 重试（默认 20 次总尝试、随机指数退避 10–120s，只重试超时/连接/限流/服务端错误；SDK 层重试关闭）、`api_messages`、`count_tokens`、模型/采样/成本/请求配置解析、dotenv 加载 |
| `common/execution.py` | 99 | `execution.middleware` 的全局策略：命令超时转为工具反馈（保留部分输出）；`MAX_CONSECUTIVE_TIMEOUTS = 3`，第三次连续超时抛**中立** `StopDecision(TIME_EXCEEDED)`（带 `baseline_exit_reason: exit_command_timeout`，仍可评分）；完成命令（含非零退出）清零计数；`serialize()` 输出逐工具调用/超时/耗时统计 |
| `common/executors.py` | 48 | `LocalExecutor` 子进程执行器（plain 默认） |
| `tools/function_calls.py` | 43 | 函数调用解析（`parse_function_call` 恰好一次调用校验）、`ParseError`、`BASH_TOOL` schema |
| `tools/spreadsheet.py` | 114 | SpreadsheetBench 工具面：`VIEW_TOOL/SUBMIT_TOOL` schema、`tool_schemas(mode)`（`bash_only` 只留 bash）、`parse_actions`（submit → `submit` 命令、view_xlsx → shlex CLI）、SWE-agent 风格观测模板（截断、原始输出入 `extra`）、`SpreadsheetExecution`（把 `view_xlsx`/`submit` helper 经 base64 引导安装进每题独立的 `/tmp/agent-research-tools-<uuid>` 并前置 PATH） |
| `optimizations/context_management.py` | 313 | 上下文压缩研究变量（见下） |
| `optimizations/spreadsheetbench.py` | 41 | 唯一注册扩展的 manifest 与选项：`SpreadsheetHarnessConfig`（`tools: spreadsheet \| bash_only`、`last_n_observations: 3`、`max_consecutive_execution_timeouts` 只接受 3、`context_compaction` 配置）；`MANIFEST` 声明 `layer: semantic`、`requires` = 除 `loop.control` 外全部 7 项能力 → **可在两个 harness 上运行**；`default_prompt` 按 tools 模式自动选 prompt profile |
| `common/task_metrics.py` | — | 逐任务与汇总指标（tokens、rounds、model_calls、实际执行的工具数、命令超时、耗时、覆盖率/完整性标志）；读取顺序 `agent/metrics.json` → 任意 `agent/*.trajectory.json`（native chat）→ ATIF → result context |
| `common/trajectory.py` | — | ATIF 轨迹导出（只从输出目录发现任务，保留全部尝试与具名奖励，缺失/损坏打标不伪造） |

`optimizations/context_management.py` 的组件来源有逐组件归属记录（`provenance.json` 与 `docs/移植来源审计.md`）：`ContextCompactionConfig/ContextCompactor` 移植自 JungleMist 的 SpreadsheetBench-2 fork（commits 85965d8、8def7f0）；`last_n_observations` 移植自上游 SWE-agent 的 `LastNObservations`（MIT）；`tag_history/ContextPipeline` 是本仓库集成代码。算法只操作副本、永不修改已存的原始轨迹。`ContextPipeline` 是 harness 中立的门面：`prepare` = `last_n_observations(tag_history(messages))` → 可选 `ContextCompactor.prepare`（触发比 0.8、保留最近 3 步、分块摘要每调用 ≤1200 token）→ 紧急收缩回退；token 计数与摘要作为**回调**由 transport 注入——这正是 mini（`SpreadsheetModel`）与 micro（`SpreadsheetContext`）能共享同一条管线的原因。

### 1.7 harness 之一：mini_swe（部分 socket + 全仓库唯一翻译层）

| 文件 | 行数 | 角色 |
|---|---|---|
| `adapter.py` | 178 | 薄适配器：组合配置、工厂接线（plain 走 `SmokeModel`/`CredentialSafeLitellmModel`，SWE 基线走 `SpreadsheetAgent/SpreadsheetModel/SpreadsheetEnvironment`）、事后成本核算。改造前 258 行的上帝对象已拆解（transport/策略下沉 `common/llm.py`） |
| `extensions.py` | 179 | SWE 扩展的 mini 翻译：`SpreadsheetModel` 把中立 `ContextPipeline`、工具 schema、观测模板绑到上游 model 钩子；`SpreadsheetAgent` 只覆盖 `query()` 钩子并充当 summary 调用的 `Ledger` |
| `environment.py` | 56 | **全仓库唯一允许的"中立类型 → 上游类型"翻译层**：中立 `StopDecision` 译回上游 `Submitted/LimitsExceeded/TimeExceeded` 异常；执行器包装为上游 `LocalEnvironment`（含 `_check_finished`） |
| `spreadsheet_tools.py` | 16 | 中立 `ParseError` → 上游 `FormatError` 的翻译与中立 schema 再导出 |
| `manifest.py` | 26 | `provides = CAPABILITIES − {"loop.control"}`；`limits` 写明：循环与退出分派归上游 `run()`；终止只能经 `InterruptAgentFlow` 子类；消息是 chat dict 且每步全量保存 |
| `__init__.py` | 12 | 在任何 `minisweagent/litellm` import 之前设置 `MSWEA_GLOBAL_CONFIG_DIR` 等，使上游 import 期配置写入项目 `.cache/`（import 顺序卫生，必须保持） |

边界性质（设计文档 §7.1）：**mini 可以覆盖 `DefaultAgent` 中除 `run()` 外的全部钩子——这是政策决定，不是技术限制**；manifest 只排除 `loop.control`。因此"mini 接不了某模块"仅当该模块需要改动循环本身。

### 1.8 harness 之二：micro（全 socket 参考实现）

| 文件 | 行数 | 角色 |
|---|---|---|
| `loop.py` | 131 | `Budget` + `MicroLoop`：固定循环本体 |
| `sockets.py` | 222 | 全部 socket：plain 默认件 + SpreadsheetBench 扩展绑定 |
| `adapter.py` | 118 | `MicroAdapter`：从配置组装 socket 并运行 |
| `smoke.py` | 38 | `ScriptedChat`：确定性工程 smoke transport（call id 与 mini 脚本模型一致，供 parity 检查） |
| `manifest.py` | 21 | `provides = CAPABILITIES`（全部 8 项，含 `loop.control`）；native 轨迹 `micro.trajectory.json`；Harbor agent 名 `research-micro` |

`MicroLoop` 每步的固定顺序：**预算检查 → 上下文准备（其中的 summary 调用先计数）→ 占用 action 预算 → 模型调用 → 解析 → 逐动作执行 → 逐动作终止检查（提交命令本身不产生观测消息）→ 观测渲染**。`ParseError` 追加格式错误反馈消息，连续 3 次格式错误以 `RepeatedFormatError` 退出；`StopDecision` 先记录其消息；任何其他异常记录后重抛；**每步之后**都 `save()` 持久化轨迹。`Budget` 实现 `budget.ledger`：步数/成本超限 → `LimitsExceeded`（`exit_cost_or_calls`），wall-time 超限 → `TimeExceeded`（`exit_time`）；`reserve(kind)` 先检查后计数，auxiliary（summary）调用与 action 调用共享同一预算。

**守护栏**（设计文档 §3.5）：任何想进 micro 循环的功能必须改造为模块；循环体显著超过数百行即是设计失败的信号。plain 默认件全部 no-op 化：`NoContext`（恒等上下文）、`PlainParser`（bash 工具调用 → 命令）、`PlainObserver`（每动作一条 tool 消息）、`SubmissionMarker`（首行剥空白等于提交标记且返回码 0 才 `Submitted`）；扩展则由 `SpreadsheetParser/SpreadsheetObserver/SpreadsheetContext` 把中立模块绑进 socket。`SpreadsheetContext.summarize` 发起**无工具**摘要请求、`budget.reserve("summary")` 计入共享预算——与 mini 侧语义一致（parity 测试强制）。

### 1.9 基准层与产物归一

- `benchmarks/harbor_agent.py`：共享的 `ResearchHarborAgent`（setup 阶段做文档注入；运行适配器、保存 native 轨迹、转换为 ATIF（复用 Harbor 包内的转换函数——这是对 Harbor 包的依赖，不是对 harness 的依赖；`atif.agent.name` 取自 manifest）、写 `agent/metrics.json`、把 `check_composition` 组合报告放进上下文元数据；不可评分退出状态抛 `RuntimeError`；`write_partial_metrics` 保住失败运行的测量）。子类 `ResearchMiniSweAgent` / `ResearchMicroAgent` 只差 manifest 与名称。
- `benchmarks/harbor_dataset.py::run_dataset()`：本地数据集分发，按注册表选 harness，逐任务子进程复用单任务启动器，per-task 失败隔离（后续见 2.4 的 `task_names`/`lesson_pack` 扩展）。
- 指标第一优先源是 **harness 自报的 `agent/metrics.json`**（设计文档 §7.2 的修订：ATIF 转换会丢 summary 用量、实际执行的工具与命令超时，以 ATIF 为准会违反不变量 6）；两个 harness 写**同一份** chat 轨迹布局（`trajectory_format` 区分），故未另建中立 Message 类型。

### 1.10 环境轴（P3，2026-11-04）与文档注入通道

- `configs/environments/*.yaml` 是 Harbor `JobConfig` 的**子集**（environment/artifacts/retry/尝试数与并发/超时乘数），由 `benchmarks/harbor_environment.py`——全仓库唯一构建 `JobConfig` 的地方——原样透传；启动器自有键与未知嵌套字段拒绝（Harbor 的 pydantic 会静默忽略拼错的键）。默认 `harbor_docker.yaml`（收集 `/mnt/spreadsheet_output` 为 workbooks）与 smoke 版。所有入口接受 `--environment-config`，批量运行快照到 `config_snapshot/environment.yaml`。
- 本仓库**不自建环境抽象**：Harbor 的 Job/JobPlan/Trial 层负责创建、运行、收集、重试与删除容器。原设计中的 dataset↔environment 特征匹配不实施，任务内容由 Harbor 任务目录声明（设计文档 §7.9 对 §3.4 的修订）。
- **文档注入**是纯透传的一个显式例外：环境 profile 可声明 `setup.documentation`（enabled/source/target/entrypoint），由共享的 `ResearchHarborAgent.setup()` 上传文档目录、校验入口文件，并为 mini/micro 同样地向系统模板追加路径提示。已备好官方 openpyxl 3.1.5 文档快照（215 页、约 10.8 MB、hash 校验的 PyPI 来源许可），`configs/environments/harbor_docker_openpyxl_docs.yaml` 即用。该通道注入**成册领域知识**（环境级、静态），与 RSI lesson 通道（实验级、动态）分工不混用。

### 1.11 测试保障与验收

`tests/unit/test_composition.py`（9 个测试函数）覆盖：向 mini 请求 `loop.control` 的明确报错（同一扩展在 micro 上可组合，证明该能力是 micro 独有）；未知/重复选择的配置错误；legacy 归一化与快照往返稳定；组合报告的能力/需求列举；`StopDecision` 只允许可评分状态；指标源优先级；**micro 经同一条共享 Harbor agent 跑通端到端 smoke**（并校验用 mini 配置构造 micro agent 会报错）；注册表分发；以及 `test_dependency_direction` 的模块边界 grep 规则（见 1.2）。

`tests/unit/test_module_parity.py`（4 个测试函数）用**同一脚本化输入**驱动两个 harness，断言：模型可见会话逐消息一致、退出状态一致，且 7 个指标维度一致——`rounds, model_calls, tool_calls, command_timeouts, input_tokens, output_tokens, tool_calls_by_name`；SWE 扩展下 `info["baseline"]` 的 `context_requests / summary_usage / context_compaction / configuration` 四键一致，压缩确实发生，`api_calls == 助手消息数 + summary 数`（共享预算），预算耗尽时双侧同样带 `baseline_exit_reason` 退出。

parity 测试在实施中**揭示并修正了三处语义差异**（设计文档 §7.7 记录在案防止回退）：提交检测在观测之前、提交命令不产生观测消息；先准备上下文（summary 先计数）再计 action 调用；启用 SWE 扩展时预算退出带 `baseline_exit_reason`。

方针级验收判据（设计文档 §5）已满足：grep 依赖规则通过；能力重叠范围内 parity 通过；micro 与 mini_swe 走**同一条**基准分发路径，换 harness 只需改配置元组；mini 全链路行为（smoke/批量/快照/指标）无回退；配置期能对"向 mini 请求不支持的模块"给出明确报错。

### 1.12 实施状态总览与关键设计修订

**已实施**：契约层、注册表、配置期能力校验、中立模块池、mini 翻译层收缩、micro harness、parity/composition 测试、环境配置独立（P3 修订形态）、文档注入通道、原生 SpreadsheetBench-v2 数据准备、模型输出上限全 provider 生效、显式采样默认值（`temperature: 0`, `top_p: 1`）。

**实施时对原方针的关键修订**（设计文档 §7，以该节为准）：

1. mini 的边界是政策而非技术限制（可覆盖除 `run()` 外全部钩子）；
2. 指标第一来源改为 `agent/metrics.json` 而非 ATIF（否则违反指标不变量）；
3. 不另建中立 Message 类型（两 harness 同用 OpenAI-chat dict 与同一 chat 轨迹布局）；
4. 删除 semver 兼容范围（同一 commit 下能力集合已足够），层序由 YAML 书写顺序 + `layer` 断言保证；
5. 新增 `budget.ledger`（Ledger 端口）——原诊断 §2.7 不准确，真正耦合是 summary 调用反向占用 agent 预算；
6. `ExitStatus` 增加 `OTHER` 出口（`RepeatedFormatError`、异常名等），只有三种可评分状态进 verifier；
7. parity 揭示的三处语义差异已修正（见 1.11）。

**遗留耦合（P3/P4 待办）**：`run_harbor_task.py` 写死的 `/mnt/spreadsheet_output` 挂载应迁入 environment profile；历史文件名 `mini_swe.override.yaml` 未改名；`compare_results.py`（跨 harness 对比工具）、`benchmarks/metrics.py`、环境扫描/实验元组等仍为占位符；`agents/openhands/` 保持空置。

---

## 第二部分：RSI 研究迭代/策略

> 2026-11-24 注：本部分记录的是拆分前的文件布局（`optimizations/self_improvement.py`、`rsi_*.py`、`benchmarks/rsi_online.py`、`--lesson-pack`）。当前布局见 `docs/architecture/rsi_self_improvement.md` 的“模块边界”一节：策略轴在独立包 `src/rsi/`，迭代轴在 `agent_research/optimizations/self_improvement/`，状态统一经 `--rsi-state` 注入。

RSI（Recursive Self-Improvement，递归自我改进）是最新加入的研究方向。提案文档 `docs/architecture/rsi_self_improvement.md`（2026-11-05，同日修订）；**L1 已实现并接入离线与在线编排，L2 仍为提案**。全部 RSI 代码目前尚未提交（附录 B）。

### 2.1 研究定位与四条设计公理

RSI 的核心问题不是刷分式工程落地，而是：

> 在完全相同的 RSI 协议下，对不同 subject（模型 × 基础 harness），自优化的处理效应 Δ 是否存在系统性差异？

四条设计公理（与第 0 节的因子化研究定位一致）：

1. **RSI 是 optimization 轴上的一个干预**，与 `context_management.py` 同一地位：配置开关控制、harness 中立、实验作用域；
2. **实验后清空是方法学必要条件**——任何跨实验残留状态都会污染组间比较（各 cell 起点不再一致）；
3. **迭代次数 k 是剂量参数**（与 steps、wall-time 同类），Δ(k) 响应曲线本身是一级结果；
4. **测量对象是 Δ**（同 cell 内 k 轮 vs k=0 的配对差），不是绝对分数。

### 2.2 三层框架

| 层 | 内容 | 动作面 | 状态 |
|---|---|---|---|
| **L1 经验复用** | 结构化观察管线：语料 → 确定性预聚合 → LLM 轨迹观察 → lesson 综合 → 注入 | **仅限提示词注入**（产出 lesson 文本，不改模板结构与参数） | **已实现** |
| **L2 组件自优化** | agentic improver（自我教练）读 L1 产出 + 当前组件，产出 overlay | 扩展到组件级（prompt 模板、lesson 精炼/撤销、context 策略参数） | 提案 |
| L3 元递归 | 权重训练（SFT/DPO）、优化器修改自身 | — | 明确缓行 |

分界不在"是否推理"（两层都有模型调用），而在**形式与动作面**：L1 是固定流程的观察管线；L2 是工具使用型 agent。这让 **L1-only 成为有信息量的对照处理条件**——L1+L2 与 L1-only 之差即"agentic 组件自优化"的增量效应（是否进主矩阵为待确认项）。

### 2.3 L1 实现：观察—学习—注入管线（`optimizations/self_improvement.py`，200 行）

```
results/<run>/r{j-1}_train/            ← 上一轮 train 轨迹（本 cell 自己的语料）
   │ collect_evidence()                train split 白名单校验 + 轨迹汇总 +
   │                                   尝试分类 + 头/尾步摘录 + (outcome, category) 去重
   ▼
l1_round_N/corpus.json                 batch 哈希 + 全量信号 + 入选证据
   │ learn()                           观察者主体一致性校验 → 逐条 LLM 观察 → lesson 综合
   ▼
l1_round_N/lessons.json                ≤6 条 lesson + 证据类别表 + 前一包血缘
   │ apply_lessons()                   按任务 category 路由 → 字面注入 system_template
   ▼
下一轮 subject 运行（--lesson-pack；批量模式读 config_snapshot/lessons.json 冻结副本）
```

- **语料与证据收集 `collect_evidence()`**（67–106 行）：校验 run 的 `batch_config.json` 任务集与所选 train split 完全一致（**语料白名单铁律**：cell (M,H) 的挖矿语料只能来自本 cell 自己的 train 轨迹，防跨模型/跨 harness 污染）；经 `common/trajectory.summarize_trajectories` 汇总，每条尝试按 verifier reward 分类为 `infrastructure_error / passed / failed / unscored`（成功信号以 verifier reward 为准，**不认 exit status**——`TimeExceeded` 但未得分的尝试不算成功）；对 passed/failed 尝试保留头 3 步 + 尾 4 步摘录（每段 ≤900 字符，覆盖早期决策与提交/验证附近的尾部）；每 (outcome, category) 先取一个代表再补冗余，上限 8 条证据（协议的 `max_excerpts`）。
- **学习 `learn()`**（109–200 行）：写 `corpus.json`；smoke 模式产出脚本化 lesson（工程验证用）；真实模式先用 `registry.load_adapter` 得到的**被试适配器**解析模型配置，并做**观察者主体一致性校验**——源 batch 的模型名、harness 名、config 来源三者必须与当前适配器完全一致，否则报"Observer subject does not match source batch"；然后经中立 `ChatTransport` 做两级结构化调用：逐条证据的观察调用（JSON schema 约束，单条 observation ≤400 字符）+ 一次 lesson 综合调用（携带上一轮 lesson 供保留，schema 约束 `condition/action ≤240 字符、category 枚举、evidence_ids 必须引用已知证据`，允许返回空数组表示证据不足）。观察上下文预算 `min(协议 context_tokens, 模型声明 max_input_tokens)`，超出即报错；每次调用的输入/响应/用量即时落盘 `observations.json`（可审计）。
- **lesson 校验 `validate_lessons()`**（46–64 行）：数量 ≤ `max_lessons`；字段恰为 `{condition, action, category, evidence_ids}`；字符串 ≤240 字符、无控制字符、**不得出现或伪装协议标记**（把 `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` 去除非字母后匹配，防止 lesson 变成协议操纵）；每条 `evidence_ids` 必须是已知证据；非空 category 必须与所引证据的类别匹配。
- **注入 `apply_lessons()`**（26–43 行）：按任务 `task.toml` 的 `metadata.category` 路由（`category: null` 为全局 lesson）；命中的 lesson 以 `Prior experience (apply only when relevant):` 列表追加到 `system_template`，`{` 经 Jinja 转义保证**字面渲染**（lesson 内的模板语法不会被执行）；返回 `{"l1_lessons": {sha256, round, ids}}` 元数据并入 `run_protocol.json`。
- **注入通道与落点**：`scripts/run_harbor_task.py` 新增 `--lesson-pack`——在 `compose_config` 之后、快照之前修改配置 dict，增注配置写入 override 快照交给 Harbor agent；批量分发 `run_dataset(lesson_pack=...)` 把包字节复制到 `config_snapshot/lessons.json`，子进程读**冻结副本**而非活文件。注入点是两个 harness 共同消费的 `system_template` 字段，机制上 harness 中立（`results/` 中已有 `rsi-l1-micro-smoke` 等 micro 试跑）。注意：提案 §2.5 设想的 `learned_lessons` **注册 extension** 形式与对应 parity 验收尚未落地，当前走运行时注入通道——这是提案与实现的已知差异。

### 2.4 迭代机制：离线多轮与在线双流

`mechanism ∈ {offline, online}`，`strategy` 当前仅 `l1`（L2 可作为未来策略接入同一骨架）。

**离线机制**（`run_rsi_experiment.py::run`，与提案 §4.1 一致）：

```
R0:  train 基线 + dev 基线                                 ← 对照组 (k=0)
for j in 1..rounds:
     learn(语料 = r{j-1}_train 轨迹) → l1_round_j/lessons.json
     r{j}_train、r{j}_dev（注入 lesson_j）
     effects[f"r{j}_dev"] = paired_delta(r0_dev, r{j}_dev)
test: r0_test vs r{test_round}_test（l1_round_{test_round} 的包，各只跑一次）
```

- 每轮学习语料是**上一轮** train 轨迹（不是固定语料）；dev 任务跨轮固定，配对比较；test 只在预声明的 `test_round` 跑一次，确认主结论（dev 同时承担选择与测量，多重比较问题如实报告）。
- **数据划分 `select_splits()`**（62–116 行）：按 `environment/input.xlsx` 的 SHA-256 分组，**字节相同的工作簿绝不跨 split**（防几乎同题的任务一边当训练语料一边当考题）；类别内种子洗牌 + 按比例赤字贪心分配（保证三个 split 非空、比例尽量贴目标）；支持显式 `--train/--dev/--test` ID 与 `--train-ratio` 重标 train 份额。
- 任一阶段出现基础设施错误即中止并记 `status: failed`（reward=0 不是错误）。

**在线机制**（`benchmarks/rsi_online.py::run_online`）：

- 用**同一份固定任务序列**建 RSI 与 control 两条流，每题每流执行一次；序列由 `task_order()` 生成——各类别队列分别按 seed 洗牌后**轮转交错**（类别交替出现，避免同类聚集造成的顺序偏差），`shuffle: false` 时退化为字典序。
- 两条流各有**独立的任务副本**（数据集整体复制到 `output/tasks/rsi/` 与 `output/tasks/control/`）；每题独立 trial 与结果目录。
- 按 `batch_size` 切批；批内两条流先后顺序**逐批交替**（奇数批 control 先、偶数批 rsi 先）以抵消执行顺序偏差；两条流完成当前批次评分后，`compare(control, rsi)` 记录逐批配对差，随后**仅 rsi 流**用本流轨迹 `evolve` 出新 lesson pack（control 流永远 `state=None`）；最后一批之后不再进化。
- `run_protocol.json` 原子写入（临时文件 + rename，崩溃安全），记录任务顺序、批次边界、流顺序、各流指标、逐批 effect、进化前后状态引用及其哈希。
- **任务隔离预检 `validate_task()` / `prepare_tasks()`**：拒绝符号链接、要求预构建镜像（`docker_image`）、agent/verifier 段只允许 `timeout_sec`、恰一个本地 Compose service `main` 且仅允许 `pull_policy/volumes/network_mode`、`network_mode` 必须为 none、挂载只能是**任务目录内已复制文件的只读 bind**；环境配置须为无外部挂载/无 Compose 覆盖/无重试的纯 Docker。共享可写挂载（跨流污染面）在派发前即被拒绝。

### 2.5 实验 CLI 与共享协议配置

`scripts/run_rsi_experiment.py`（228 行）：`--dataset`/`--output` 必填；`--experiment-config` 默认 `configs/experiments/rsi_v1.yaml`；离线可加 `--train-ratio` 或显式 split ID（在线模式拒绝任何 split 覆盖）；其余为 `--steps/--workers/--environment-config/--smoke` 与 agent/model/prompt 配置参数（默认 agent 配置 `mini_swe_harbor.yaml`）。`load_protocol()` 做严格字段校验：必填 `{shuffle_seed, observer}`，允许超集 `{split_ratios, rounds, test_round, mechanism, strategy, online}`；offline 要求比例为正且和为 1、`1 ≤ test_round ≤ rounds`；online 要求恰为 `{batch_size ≥ 1, shuffle: bool}`；observer 恰为 6 个正整数字段且 `output_tokens < context_tokens`。

`configs/experiments/rsi_v1.yaml`（**所有 cell 共享的冻结协议**——仪器配置而非学习产物，git 追踪、纯手写）：

```yaml
mechanism: offline          # offline | online
strategy: l1
online: {batch_size: 10, shuffle: true}
split_ratios: {train: 0.6, dev: 0.2, test: 0.2}
shuffle_seed: 42
rounds: 2
test_round: 2
observer: {max_excerpts: 8, max_lessons: 6, max_excerpt_chars: 900,
           context_tokens: 8000, output_tokens: 1200, wall_seconds: 600}
```

"同一套体系"由构造保证（所有 cell 引用同一文件）；协议内容记录进 `run_protocol.json` 仅作事后核验——**record, don't enforce**，与仓库无运行锁惯例一致。

### 2.6 效应度量与产物记录

- `paired_delta(baseline, treatment)`：对两侧都完成且得分的任务取 `reward` 主指标的逐题差，输出 `{paired_tasks, mean_reward_delta, task_deltas}`。（数据集还产出 `regression_accuracy / modification_accuracy` 多指标，当前 Δ 只用二值 `reward`。）
- 离线产物布局：`r<round>_<split>/` 各阶段目录、`l1_round_N/{corpus.json, observations.json, lessons.json}`、顶层 `run_protocol.json`（split 明细、k、split_method、experiment_config、stages、effects、status）。
- 在线产物布局：`tasks/rsi/`、`tasks/control/` 副本，`batches/NNNN/{rsi, control, evolution}/`，`run_protocol.json` 逐批记录。
- 按提案 §7 的**清空语义**：学习产物（overlays、lessons、观察记录、improver 轨迹、每轮运行目录，全在 git-ignored 的 `results/`）实验后清空（删目录即彻底消失）；**测量记录**（指标、Δ、协议哈希、研究级索引）保留作为对比分析的数据基础。起点一致性：每 cell 从同一 pristine base 出发，无 git/config 变更。

### 2.7 在模块化架构中的位置

- RSI **不是**注册表 extension：`EXTENSIONS` 只有 `spreadsheetbench_swe`。它作为 optimization 轴的干预，经实验协议文件 + `--lesson-pack` 运行时通道选择，与 harness/extension 组合正交——能力校验（`check_composition`）不受影响，`configs/agents/*.yaml` 保持纯 harness 组合。
- harness 中立性来自两点：观察/学习经中立池（`common/llm.ChatTransport`、`common/trajectory`）；注入落在两 harness 共同消费的 `system_template`。被试 harness 由 `registry.load_adapter` 按配置选择，mini/micro 同构可用。
- 观察者模型**默认跟随被试模型**（同一配置解析，"self" 语义，与 L2 的 B 设计同构——待确认项 11 的默认值）。

### 2.8 测试覆盖与工程验证

`tests/unit/test_rsi_l1.py`（4 个测试）：
- lesson 按类别路由、字面渲染（Jinja `{{ literal }}` 不被展开）、元数据 ID、未知证据引用被拒；
- 语料 train split 白名单（dev 任务进语料即报错且不产出 `trajectories/`）；
- 种子划分确定性、三 split 无交并覆盖、**字节相同工作簿落在同一 split**；
- 多轮协议端到端（monkeypatch 掉模型与派发）：第 j 轮学习语料确为 `r{j-1}_train`、dev/test 任务跨轮固定、`r0_test` 无包而最终 test 用 `l1_round_1` 的包、预声明 `test_round: 1` 后不再跑 `r2_test`、`effects` 配对差正确、`status: completed`。

`tests/unit/test_rsi_online.py`（3 个测试）：双流任务副本互不污染且不回流源数据集；control 恒 `state=None`、rsi 流首批后接收上轮 `evolve` 输出、进化只在非末批发生；任务顺序对输入顺序不敏感、换 seed 改变、类别严格交错、`shuffle: false` 退化为字典序；共享可写 bind 被预检拒绝。

`results/`（git-ignored）中已有多组工程验证运行：`rsi-l1-first-smoke`、`rsi-l1-micro-smoke`（micro harness）、`rsi-l1-qwen35-9b-pilot` / `-json-pilot` / `-schema-pilot`（真实模型试点，对应观察调用的 JSON/结构化迭代）、`rsi-online-batch1-smoke`、`rsi-v1-multiround-smoke`、`Debugging_rsi_local_qwen9b`。全部 smoke 运行带 `engineering_smoke` 标记——验证的是工程链路，不构成模型能力证据。

### 2.9 L2 提案要点（未实现）

- **improver = B 自我教练**：与被试 agent **同模型**（实验矩阵管理器校验并记录绑定）、**独立上下文**——一次独立的 Harbor trial，全新会话；上下文 = 协议生成的指令 + 容器内**只读挂载**的语料与组件副本 + 独立 prompt 配置；语料经 shell 浏览（grep/ls/read）而非塞进 prompt；轨迹照常 ATIF 导出（RSI 循环自身可审计）。构念声明：测的是 subject 的自教练能力，Δ 混合"模型能力"与"可塑性"——这是研究对象的一部分，不是要消除的混杂。
- **容器边界**：improver 模型调用在宿主；动作在容器内且 `network_mode: none`，可复用 pinned 镜像，明确排除 Docker-in-Docker；候选产物经现有 `/mnt/spreadsheet_output` artifact 机制收回；improver 任务定义每次实验生成到 `results/<run>/` 下随实验清空（仪器不进 `datasets/`）。
- **overlay 候选 = 数据（硬边界）**：v1 可调对象限定 prompt 模板、lesson 文件、context 管理参数——全部是被宿主不变代码解释的数据（YAML/Jinja）；排除可执行代码、model/environment 配置、任务内容、执行预算（剂量混杂防护）。Jinja 沙箱渲染校验（SandboxedEnvironment + 代表性上下文冒烟）是进门禁的前置条件。
- **隔离规则**：dev 门禁结果只流向决策与测量，永不进入下一轮 improver 输入（dev 不回流）；语料白名单同 L1。
- 编排骨架（search 模式）：快照 → L1 观察 → improver trial → overlay 确定性校验（composition 能力检查 + Jinja 沙箱）→（可选 gated）dev 门禁 → 应用 overlay → 报告与索引。

### 2.10 测评设计与待确认事项

提案 §5 的测评层次：主效应为每 cell 的 Δ(k)（dev 配对通过率差，bootstrap CI，McNemar 用于二元配对——**尚未实现**，当前只有 `paired_delta` 点估计）；机制指标为 **lesson 遵循率**（注入的 lesson 在轨迹中留下可检出行为痕迹的比例——把"无差异"从空结果变成发现；未实现）；次效应为效率 Δ 与错误类型分布迁移；成本账本记录每 cell 的 RSI 开销（净效应 = Δ − 开销）。基线接近 0 的 cell 无分析意义，选 subject 时需确认最低限度任务完成能力。

已决事项：D1 RSI 定位为 optimization、研究跨 subject 处理效应差异；D2 实验后清空（search-only，无晋升/无 lineage/无 git-learned）；D3 迭代 k 为剂量参数、Δ(k) 为一级结果；D4 L2 improver = B 自我教练；D5 L3 缓行。

待确认事项（摘要，提案 §9）：主矩阵轴范围（2×2 还是先 1×2）；k_max 与各 split 尺寸；open-loop/gated 安排；lesson 遵循率是否进 v1 一级指标；候选=数据硬边界复核；L1-only vs L1+L2 消融轴；数据划分是否沿用官方 split 元数据；L3 正式排除复核；improver 仪表跨 cell 固定；并行搜索（K 个 overlay）是否纳入 v1；L1 观察者模型是否跟随 model 因子（当前实现取默认"跟随"）。

---

## 附录 A：关键文件索引

| 路径 | 内容 |
|---|---|
| `src/agent_research/agents/base.py` | 契约：ExitStatus、StopDecision、CAPABILITIES、HarnessManifest、三协议（仅标准库） |
| `src/agent_research/agents/registry.py` | harness/extension 惰性注册表与 `load_adapter` |
| `src/agent_research/agents/mini_swe/` | mini 适配器、SWE 扩展翻译、唯一中立→上游翻译层、manifest |
| `src/agent_research/agents/micro/` | micro 循环、socket、适配器、smoke transport、manifest |
| `src/agent_research/common/composition.py` | 配置期能力校验与组合报告 |
| `src/agent_research/common/{llm,execution,executors,task_metrics,trajectory}.py` | 中立池：transport、执行策略、指标、ATIF 导出 |
| `src/agent_research/tools/` | 函数调用解析与 SpreadsheetBench 工具面 |
| `src/agent_research/optimizations/context_management.py` | ContextPipeline（压缩算法带逐组件来源归属） |
| `src/agent_research/optimizations/spreadsheetbench.py` | 唯一注册扩展的 manifest/选项 |
| `src/agent_research/optimizations/self_improvement.py` | RSI L1：collect_evidence / learn / validate_lessons / apply_lessons |
| `src/agent_research/benchmarks/rsi_online.py` | 在线双流调度与任务隔离预检 |
| `src/agent_research/benchmarks/{harbor_agent,harbor_dataset,harbor_environment,harbor_setup}.py` | 共享 Harbor agent、数据集分发、环境配置、文档注入 |
| `scripts/run_rsi_experiment.py` | RSI 实验 CLI（离线/在线编排、划分、配对差） |
| `configs/experiments/rsi_v1.yaml` | 共享 L1 冻结协议 |
| `configs/agents/*.yaml`, `configs/models/*.yaml`, `configs/prompts/*.yaml`, `configs/environments/*.yaml` | 四条选择轴的 profile |
| `docs/architecture/{harness_modularization,p3_environment_decoupling,rsi_self_improvement}.md` | 三份架构/研究决策文档 |
| `tests/unit/{test_composition,test_module_parity,test_rsi_l1,test_rsi_online}.py` | 模块边界、parity、RSI 协议测试 |

## 附录 B：当前未提交变更（2026-11-05 快照）

**未跟踪（RSI 全套，新增）**：`docs/architecture/rsi_self_improvement.md`、`scripts/run_rsi_experiment.py`、`src/agent_research/benchmarks/rsi_online.py`、`src/agent_research/optimizations/self_improvement.py`、`configs/experiments/rsi_v1.yaml`、`tests/unit/test_rsi_l1.py`、`tests/unit/test_rsi_online.py`。

**已修改**：`AGENTS.md`/`README.md`（新增"因子化处理效应"研究定位与 RSI 章节、micro 定位修订）、`CLAUDE.md`、`scripts/run_harbor_task.py`（`--lesson-pack` 注入）、`src/agent_research/benchmarks/harbor_dataset.py`（`task_names`/`lesson_pack`）、`configs/agents/micro.yaml`（注释）、`configs/models/local_qwen35-9b.yaml`（重试 2→10）、相关测试与文档同步。

**已删除**：`configs/agents/micro_spreadsheetbench.yaml`（micro+SWE 镜像配置，由测试内 `micro_fixture` 取代）。

当前套件（含上述变更）：**229 passed, 16 skipped**（`uv run --locked pytest -q`）。
