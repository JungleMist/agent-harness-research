# Harness 模块化改造:现有弊端与修改方针

- 日期:2026-11-03
- 状态:P0–P2 已实施(2026-11-03),实施时的取舍见第 7 节;P3(environments 轴、数据集特征、对比工具)未实施。
- 适用范围:`src/agent_research/`、`scripts/`、`configs/` 的后续开发;不涉及 `third_party/` 与 `docker/` 任务镜像。
- 阅读前提:AGENTS.md 的架构规则与 2026-10-31 至 2026-11-02 各节日约定。

## 1. 背景与目标

本仓库当前的测评对象是单一 harness(mini-SWE-agent 上游 loop 的适配)。下一阶段的目标是引入一个**自研的最小 agent 框架(micro harness)**,与 mini_swe 在测评层面并列;真正的模块研发统一放在 `optimizations/` 与 `common/` 的模块池中。

目标选择代数:

```
(harness + extensions) + model + (datasets + environments)
```

- **harness ↔ extensions**:轻度绑定,由 `configs/agents/` 直接管理——**一个 YAML 文件对应一个 harness + extensions 组合**。harness 在自身代码包内声明提供的能力,模块声明所需能力,组合引擎在配置期校验匹配(见 3.3)。
- **model**:完全自由,独立 profile,与 harness 无绑定。
- **datasets ↔ environments**:轻度绑定。数据集声明所需环境特征(workspace、工件挂载等),环境 profile 声明所提供特征与镜像摘要,配置期匹配。

关键差异在于两个 harness 的接入能力:**micro 是全 socket 的空壳,能接入模块池中的任意模块;mini_swe 因上游 loop 固定不可改,只能接入其中一部分**。这不是要修补的缺陷,而是它的真实边界,必须显式化、可机器判定。

### 必须保持的不变量

1. 上游 `third_party/mini-swe-agent` 子模块永不修改;mini_swe 只通过子类/包装扩展。
2. 无运行锁:配置哈希与快照只做溯源,不做强制。
3. 凭证不落盘、不进轨迹与快照;密钥经环境变量引用传递。
4. 每任务失败隔离;`Submitted / LimitsExceeded / TimeExceeded` 三种退出状态照旧全部进入 verifier。
5. 全局执行策略语义不降级:命令超时转为工具反馈、三连续超时 → `TimeExceeded`、完成命令(含非零退出)清零计数。
6. 指标计数规则不倒退:summary 请求计入 tokens/model_calls、rounds 与 model_calls 区分、cache 是 input 的子集不重复累加、缺失值保持 null 并带完整性标志。

## 2. 现有弊端

以下按主题分组,证据以 2026-11-03 的代码为准(行号会漂移,以符号名为锚)。**2.1 是所有其余条目的根因。**

### 2.1 契约层缺位(根因)

`agents/base.py`、`optimizations/base.py`、`optimizations/tool_feedback.py`、`common/llm.py`、`benchmarks/metrics.py`、`scripts/compare_results.py` 全部是空占位符。仓库没有任何一处定义"harness 必须长什么样"、"模块以什么接口接入"。结果是:所有跨层共享只能靠 import 具体类、硬编码文件名、复用具体异常类型实现——即下面所有弊端的成因。

### 2.2 基准层焊死 mini-swe

- `benchmarks/harbor_agent.py`:`ResearchMiniSweAgent` 直接实例化 `MiniSweAdapter`(imports 见文件头)。
- `benchmarks/harbor_dataset.py:run_dataset()`:数据集分发用 `MiniSweAdapter` 解析配置与预算;子启动器路径写死为 `scripts/run_harbor_task.py`。
- `scripts/run_harbor_task.py`:`AgentConfig(import_path="...harbor_agent:ResearchMiniSweAgent")` 硬编码。

后果:新增任何 harness 都要改动基准分发层与三个脚本,或整套复制。这是"测评层面并列"的直接障碍。

### 2.3 `common/` 名义中立、实际依赖 minisweagent

- `common/execution.py` 顶部 `from minisweagent.exceptions import TimeExceeded`;`ExecutionEnvironment.execute()` 在三连续超时时抛出的是 mini-swe 的异常类型,动作/观察的 dict 形状也是 mini-swe 私有协议。
- `common/task_metrics.py:_trial_metrics()` 硬编码读取 `agent/mini-swe-agent.trajectory.json`;其 context-metadata 回退分支的注释自认是给"other agents"打的补丁。

后果:AGENTS.md 定义的全局执行策略与全局指标,在类型与文件名层面只对一个框架成立。第二个 harness 要么适配 mini-swe 的异常类型,要么重写——两者都破坏中立性。

### 2.4 配置组合层枚举具体 harness

- `common/config.py:compose_config()`:`Unknown harness profile; supported: spreadsheetbench_swe` 白名单;spreadsheetbench 专属的 prompt 自动选择逻辑埋在通用组合代码里。
- `common/config_snapshot.py:save_batch_snapshot(adapter, ...)`:批量快照直接调用 `MiniSweAdapter` 的 `resolve_model_config / resolve_cost_tracking / resolve_request_config`,快照设施的类型是适配器而非中立接口。

后果:注册新 harness 必须修改通用配置代码;"注册机制"不存在。

### 2.5 适配器上帝对象与 import 副作用

- `agents/mini_swe/adapter.py`(258 行)混合了八种职责:dotenv 加载、凭证解析、成本策略(IP 判定)、请求/重试策略、agent/model/env 类工厂、运行、事后成本核算。
- 模块顶部设置 `MSWEA_GLOBAL_CONFIG_DIR` 等环境变量:任何 import 该模块的进程(传递性地包括基准层)都触发 mini-swe 的环境副作用。
- `ROOT`、`SMOKE_TASK` 定义于适配器,却被三个脚本导入,位置错放。

后果:transport、策略、工厂逻辑被困在 mini-swe 专属模块里,第二个 harness 无法复用;多 harness 同进程时的环境变量污染风险。

### 2.6 溯源、文件名、ATIF 转换按 mini-swe 写死

- `scripts/run_harbor_task.py` 的 `harness_source_sha256` 硬编码 mini-swe 文件清单,而溯源本应是每 harness 声明的事项。
- `benchmarks/harbor_agent.py` 依赖 harbor 包内自带的 `convert_mini_swe_agent_to_atif`——ATIF 转换器是 mini-swe 专属且不受本仓库控制;退出状态词表在桥接层二次硬编码。

### 2.7 优化器与指标读取的类型绑定

- `optimizations/context_management.py` 直接操作 mini-swe 的 `History` 类型;作为"研究变量"的优化模块无法跨 harness 复用。
- 指标读取以 mini-swe native 轨迹为第一优先源、ATIF 为回退——中立产物(ATIF)反而是次等公民。

## 3. 修改方针

### 3.0 总方针:把隐式中间件链显式化为 socket 契约

现有代码已经在隐式地做中间件链:

```
SpreadsheetModel(CredentialSafeLitellmModel(LitellmModel))      # model 三层包装
SpreadsheetEnvironment(ExecutionEnvironment(LocalEnvironment))  # env 三层包装
```

改造不是发明新模式,而是**给既有模式命名**:定义少量、稳定的 socket(端口 + 中间件 + 观察者 + 终止规则 + 解析器),让链上每一环变成可独立选择、可声明兼容性、可跨 harness 复用的模块。

### 3.1 契约零依赖

契约(`agents/base.py`:端口、数据类型、`ExitStatus` 闭集枚举)只依赖标准库。判据:**契约文件中不出现任何第三方框架的名字**。中立数据类型携带 `native` 透传字段,防止翻译中丢失 harness 专属细节。

### 3.2 模块池中立

`optimizations/`(行为模块:上下文压缩、工具反馈、错误恢复……)与 `common/`(基建模块:模型 transport、配置、输出、轨迹、指标)只依赖契约,不 import 任何 harness 包。模型 transport(凭证安全、重试、成本策略)从 mini_swe 适配器下沉为 `common/llm.py` 的中立实现,供两个 harness 共用。

### 3.3 能力清单与配置期校验(轻度绑定的唯一机制)

- **不新增 `configs/harnesses/` 目录。**harness + extensions 的选择由 `configs/agents/` 直接管理:一个 YAML 文件对应一个组合,内含 harness 名与参数、extensions 列表与参数、loop 预算。这沿用现有约定(当前 `configs/agents/*.yaml` 已经以 `harness.name` 选择 harness),输出命名(agent_label 取 config stem)不受影响;一个文件即一个可测、可复现的组合单元。
- harness 的能力声明(`provides`:哪些 socket 的哪些能力,如 `observer: [run_end]` 而无 `mid_step`、`termination: 只能抛上游认识的异常`)、版本与溯源文件清单,随 harness 代码包携带(`agents/mini_swe/`、`agents/micro/` 各自声明)——能力描述与代码同版本演进,避免配置与代码两张皮。
- 模块声明 `requires`(所需能力)与 `compatible`(对每 harness 的 semver 范围),随模块本体携带。
- 数据集声明 `requires_traits`,环境 profile 声明 `provides_traits` 与镜像摘要。
- 组合引擎在**配置期**校验全部三条边(harness↔extensions、dataset↔environment、model 注入),不满足即报错并列出缺失能力;`--dry-run` 可预览完整组合。模块间顺序(如 retry 在传输层最外、compaction 在语义层靠内)同样由 manifest 声明,替代今天的隐式嵌套顺序。
- 校验失败是配置错误,不是运行期惊喜。

### 3.4 选择轴分离

- model 轴保持现状(独立 profile,完全自由)。
- environment 从 agent config 中拆出为独立选择轴(`configs/environments/`):镜像、挂载、命令超时、workspace 特征。agent config 只保留 loop 预算与 socket 声明。
- 实验 config(`configs/experiments/`)表达完整元组(agent config 即 harness+extensions 组合,加 model、dataset、environment),预设即占位符所预期的形态。

### 3.5 micro 极简原则

micro harness 是全 socket 的参考实现:循环本体只做 query → parse → execute → observe → check,全部注入,默认全 no-op。**守护栏:任何想进 micro 循环的功能必须改造为模块**;循环体显著超过数百行即是设计失败的信号——否则 micro 会变成第三个耦合的完整 agent,恰好复刻要摆脱的东西。

### 3.6 mini_swe 定位:部分 socket + 翻译层

mini_swe 适配器收缩为:配置解析、工厂接线、ATIF 转换,以及**全仓库唯一允许的"中立类型 → 上游类型"翻译层**(中立中间件链 → 上游子类链;中立停止决策 → 上游认识的异常)。它不接入的模块(需要 mid_step、自定义终止、自定义解析器的)由 manifest 显式排除,并要求 **parity 测试**:同一模块 + 脚本化输入,在两个 harness 能力重叠的范围内可观察行为一致。

### 3.7 全局执行策略协议化

三连续超时等全局策略的**语义**保留为仓库级研究协议(不变量第 5 条),但其实现中立化:策略模块发出中立的停止决策,mini_swe 翻译层将其译回上游 `TimeExceeded`。策略不再以 mini-swe 的异常类型存在于 `common/`。

### 3.8 产物与指标归一

中立产物(ATIF 轨迹 + 自报用量文件)成为指标读取的第一优先源,各 harness 的 native 轨迹降为溯源与深度分析材料。指标读取器只认中立产物与 manifest 声明的文件名,不认具体 harness 的私有文件名。跨 harness 对比工具以完整实验元组为输入。

### 3.9 依赖方向规则(可 grep 验收)

```
契约(agents/base.py) ← 模块池(optimizations/ + common/) ← 两个 harness(互不 import)
                                    ↑
                      基准层(benchmarks/)只认注册表与契约类型
```

验收判据:`common/`、`optimizations/`、契约文件中 grep 不到 `minisweagent` / 任何具体 harness 名;`agents/micro/` 与 `agents/mini_swe/` 互相 grep 不到对方。

### 3.10 实验可比性诚实

harness 效应与模块效应天然混杂。实验必须固定完整元组并记入 `run_protocol.json`;对比工具必须输出"哪些边是锁定的、哪些是自由的"。不为表面统一而强行共享模型客户端——各家请求/重试实现差异如实记录为 harness 声明项。

## 4. 非目标与边界

- 不修改上游子模块(不变量第 1 条,继续有效)。
- 不做进程/管道级 harness 协议:开发层面独立的要求已收回,进程边界是过度设计;仓库内接口契约 + manifest 足够。
- 不引入运行锁、配置指纹强制或只读配置(沿用现有溯源语义)。
- 不统一三个选择轴之外的任何东西:不追求 mini_swe 全 socket 化(上游固定,做不到也不必做),不为 micro 追求功能完备(它是研究载具,不是产品)。
- 不改动 verifier 侧(Harbor trial、奖励语义、SpreadsheetBench 专项 shell runner)。

## 5. 方针级验收判据

实施完成时应同时满足:

1. 依赖规则 grep 判据全部通过(见 3.9)。
2. 同一模块 + 脚本化输入,在两个 harness 能力重叠范围内的 parity 测试通过。
3. micro 与 mini_swe 走**同一条**基准分发路径跑通任务,选择仅需更换配置元组。
4. 现有 mini_swe 全链路行为(含 smoke、批量、快照、指标)不回退——测试与既有产物语义不变。
5. 配置期校验能对"向 mini_swe 请求它不支持的模块"给出明确报错。

## 6. 与现行仓库约定的差异提示

实施本方针将填充多个刻意留空的占位符(`agents/base.py`、`optimizations/base.py`、`optimizations/tool_feedback.py`、`common/llm.py`、`benchmarks/metrics.py`、`scripts/compare_results.py`),拆分 `configs/agents/` 中的 environment 段,并新增 `configs/environments/` 选择轴(harness+extensions 不新增配置轴,仍由 `configs/agents/` 管理)。这属于用户已授权方向内的超出占位符实现,但与 AGENTS.md 的"Intentionally empty placeholders"、"Config composition (2026-10-31)"、"Bash-only SWE control (2026-11-02)" 各节存在出入:实施前需按仓库规则逐条报告差异,并同步更新 AGENTS.md 相应章节。

## 7. 实施记录与对方针的修订(2026-11-03)

实施时对第 1–3 节做了以下修订，以本节为准:

1. **mini 的边界属于政策，不是技术限制。**按用户决定，mini 可以覆盖 `DefaultAgent` 中除 `run()` 外的全部钩子，
   manifest 只排除 `loop.control`。mini 的硬边界写在 `agents/mini_swe/manifest.py` 的 `limits` 中:
   - 循环与退出分派由上游 `run()` 负责;
   - 终止只能通过 `InterruptAgentFlow` 的子类;
   - 消息是 chat dict，且每步全量保存。
2. **指标的第一来源改为 `agent/metrics.json`，不是 ATIF。**原因是 ATIF 转换会丢掉 summary 用量、实际执行的工具和命令超时，
   以 ATIF 为准会违反不变量 6。读取顺序为:metrics.json → 任意 `agent/*.trajectory.json`(native chat)→ ATIF → result context。
3. **不另建中立 Message 类型。**两个 harness 都使用 OpenAI-chat dict 和同一份 chat 轨迹布局，因此 ATIF 转换器作为通用的
   chat → ATIF 转换器保留在 `benchmarks/harbor_agent.py` 中。它复用 Harbor 包内的转换函数，这是对 Harbor 包的依赖，
   不是对 harness 的依赖。agent 名称与版本由 manifest 提供。
4. **删除 semver 兼容范围。**同一仓库、同一 commit 下能力集合已经足够。模块顺序取 YAML `extensions` 列表的书写顺序，
   再由模块声明 `layer`，在配置期断言层序。
5. **新增 Ledger 端口(`budget.ledger`)。**原诊断 §2.7 不准确:压缩算法本身已基本中立，真正的耦合是 summary 调用通过
   `model.agent` 反向引用去占用 agent 预算。现在 mini 由 agent 实现 Ledger，micro 由 `Budget` 实现。
6. **`ExitStatus` 加入 `OTHER` 出口**，用于 `RepeatedFormatError` 和异常名等情况。只有三种可评分状态会进入 verifier。
7. **parity 测试揭示并修正的语义差异**(记录在案，避免回退):
   - 提交检测在观测之前进行，提交命令本身不产生观测消息;
   - 先准备上下文(其中的 summary 调用先计数)，再计 action 调用;
   - 启用 SpreadsheetBench 扩展时，预算退出带 `baseline_exit_reason`。
8. **遗留的耦合**(留给 P3):`run_harbor_task.py` 中写死的 `/mnt/spreadsheet_output` 挂载属于数据集↔环境耦合，
   应迁入 environment profile;另有历史文件名 `mini_swe.override.yaml` 尚未改名。
9. **§3.4 的修正（2026-11-04，P3）**：environment 不作为本仓库自建的选择轴，由 Harbor（Job / JobPlan / Trial）管理。
   `configs/environments/*.yaml` 是 `JobConfig` 的子集，原样透传。命令超时留在 agent 配置，字段为
   `agent.command_timeout_seconds`。dataset↔environment 特征匹配不实施，任务内容由 Harbor 任务目录声明。
   详见 `p3_environment_decoupling.md`。
10. **`context_management` 的定位修正（2026-12-07）**：`context_management` 虽保留在中立模块池 `optimizations/context_management.py` 并通过 `extensions` 列表挂载以跨 `mini_swe` / `micro` 共享，但在研究设计上属于基础 harness 的**必要组件**，不再作为 §2.7 / §3.2 所述的“可选研究变量”做开/关消融。所有真实模型运行须启用 `context_management` 并将模型输入/输出预算限制在端点实际上下文窗口内；任何 API 上下文超限错误均不在研究范围内，绝不应出现。无扩展档案（`mini_swe_harbor.yaml`、裸 `micro.yaml`）仅用于离线脚本 smoke 与底层循环测试。

