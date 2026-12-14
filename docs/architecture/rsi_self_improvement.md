# RSI 研究提案：L1 经验复用与 L2 组件自优化

- 日期：2026-11-05（同日修订：L1 引入 LLM 轨迹观察，动作面限提示词注入）
- 状态：L1 和 L1+L2 已接入离线与在线编排。L2 首版支持 lesson 和固定提示词区块。
- 关联：`harness_modularization.md`（extension 注入机制）、`p3_environment_decoupling.md`（environment 配置）、`docs/experiments/openpyxl_documentation.md`（知识注入通道之一）。

## 0. 研究定位

本研究**不是刷分式的工程落地**。核心问题是一个因子化的处理效应问题：

> 在完全相同的 RSI 协议下，对不同 subject（模型 × 基础 harness），自优化的处理效应 Δ 是否存在系统性差异？

由此确定四条设计公理：

1. **RSI 是 optimization 轴上的一个干预**，与 `optimizations/context_management.py` 同一地位：配置开关控制、harness 中立、实验作用域。
2. **实验后清空是方法学必要条件**，不是安全上的可选便利。任何跨实验残留状态都会污染组间比较（各 cell 起点不再一致）。
3. **迭代次数 k 是剂量参数**，与 steps、wall-time 同类。Δ(k) 响应曲线本身是一级结果。
4. 测量对象是 **Δ（同 cell 内 k 轮 vs k=0 的配对差）**，不是绝对分数。

> 2026-12-07 修订：`optimizations/context_management.py` 已重新定位为基础 harness 的**必要组件**，不再与 RSI 并列为可关停的实验干预。真实模型 RSI 实验的被试 cell 必须选用启用 `context_management` 的 agent 配置（勿使用仅面向 smoke 的无扩展 `mini_swe_harbor.yaml` / 裸 `micro.yaml`），且被试主循环、摘要调用、L1 观察者与 L2 教练的所有模型请求均不得出现任何 API 上下文超限错误——该类错误不在研究范围内，一旦出现属于预算或配置缺陷，不得作为有效评测轨迹或进化输入。

## 1. 分层与已决事项

### 1.1 三层定义

| 层 | 内容 | 本提案状态 |
|---|---|---|
| **L1 经验复用** | 结构化观察管线：语料 → 确定性预聚合 → **LLM 轨迹观察** → lesson 综合 → 注入。**动作面仅限提示词注入** | 本提案范围 |
| **L2 组件自优化** | agentic 层：improver（自我教练）读 L1 产出 + 当前组件，产出 overlay。**动作面扩展到组件级** | 本提案范围 |
| L3 元递归 | 权重训练（SFT/DPO）、优化器修改自身 | **明确缓行**，本期外（待确认项 8） |

L1 与 L2 的分界**不在"是否推理"**（两层都有模型调用），而在**形式与动作面**：L1 是固定流程的观察管线，唯一动作是把 lesson 文本注入提示词；L2 是工具使用型的 agentic improver，动作面扩展到组件级 overlay（prompt 模板结构、lesson 精炼/撤销、context 策略参数）。一次迭代 = L1 观察 + L2 improver（可选）+ 应用。

这个切分让 **L1-only 成为有信息量的对照处理条件**（待确认项 6）：它度量"管线式提示词学习"的效应；L1+L2 与 L1-only 之差即"agentic 组件自优化"的增量效应。

### 1.2 已决事项

1. RSI 定位为 optimization 的一部分；研究目标是同一体系下跨 subject 的处理效应差异（§0）。
2. **实验后清空（search-only）**：无晋升、无跨实验继承、`configs/` 保持纯手写、无 git-learned 产物。上一轮讨论中的 promotion 通道与 generation lineage registry 全部撤销。
3. 迭代次数 k 作为实验参数进 `run_protocol.json`（record only）。
4. **L2 improver = B 自我教练**：与被改进 agent **同模型**，但**独立上下文**（§3.1）。
5. **L1 引入 LLM 轨迹观察**：观察管线（确定性预聚合 + LLM 观察），但其优化动作面**仅限提示词注入**——产出 lesson 文本，不改任何模板结构与参数（§2.3、§2.5）。

## 2. L1 设计：经验复用（观察管线，动作面 = 提示词注入）

### 2.1 语料快照（corpus）

- 来源：本 cell 自己的 `results/<run>/`（轨迹 ATIF 导出 + `metrics.json` + verifier reward + config snapshot）。
- 复用 `common/trajectory.py` 的缺失/损坏标记；排除 `engineering_smoke` 标记的 run；成功信号以 **verifier reward** 为准，不认 exit status（`TimeExceeded` 但 verifier 未给分的不算成功）。
- 语料快照带 provenance 哈希（provenance only，不是 lock）。
- **来源白名单（防污染铁律）**：cell (M, H) 的挖矿语料只能来自本 cell 自己的 train 轨迹。用模型 A 的轨迹教练模型 B 属于跨模型迁移实验（二期显式条件），绝不能在主实验中无意发生。此规则写死在协议配置里。

### 2.2 确定性预聚合（宿主，零推理）

宿主纯规则完成，不打模型，承担两个职责：

- **信号层**：错误分类学第一层——从现有信号推导（exit status、连续 command timeout 计数、`LimitsExceeded`、格式错误比例、提交缺失等）；按 task type（cell/sheet/workbook 级）与错误类别交叉聚合；产出结构化 insight records（JSON，带 task ID 证据链），同时供 L1 观察筛选与 L2 improver 下钻；
- **观察对象筛选**：决定 LLM 观察哪些轨迹与哪些片段（代表性失败按类别采样、同 task 成功/失败对照对、高信息量决策点摘录）。语料装不进上下文，筛选层是 L1 的成本阀门（`optimizations/trajectory_selection.py` 占位符的自然归宿）。

### 2.3 LLM 轨迹观察（宿主，结构化管线）

- **形式**：固定流程的批量模型调用（经 `common/llm.py` 中立池），map-reduce 式——逐条/逐段观察 + 汇总综合；不是工具使用型 agent，不进容器（lesson 是纯文本数据，无代码执行面）。与 L2 的 agentic 形态保持机制区分，保住消融轴的信息量；
- **观察者模型**：默认跟随 model 因子（= 被试模型），与 L2 的 B 设计同构，全部推理保持 "self" 语义（待确认项 11）；
- **输入**：2.2 的筛选结果（轨迹摘录 + 信号聚合 + 证据索引）；
- **产出**：结构化观察记录（错误归因、成功模式、同 task 成败分歧点）→ lesson 候选；
- **预算**：观察的轨迹条数/片段数/token 上限是冻结协议的一部分，逐 cell 一致，计入 RSI 成本账本；
- **随机性声明**：引入 LLM 后 L1 不再逐字节可复现；lesson pack 与观察记录本身作为 run artifact 留档，协议哈希保证可审计。

### 2.4 lesson 产物

- schema：`id`、陈述（条件→动作）、适用 task type 路由、来源 task IDs、证据引用、产生轮次（k 索引）、作者（`l1_observer` | `l2_improver`）；
- 每轮新增 lesson 数量设上限（建议 ≤10），语料规模小，宁少而准；
- **内容校验**（LLM 引入后必须）：lesson 文本将被注入被试 prompt，须过 schema 与尺寸校验，且不得出现或伪装协议标记（如 `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`）——lesson 的唯一作用面是行为提示，不是协议操纵；
- lesson 是**数据文件**（YAML/MD），不是代码。

### 2.5 注入机制

- 新 extension（如 `learned_lessons`），harness 中立，mini/micro 同时受益；注入机制跨 cell 完全一致，由 `tests/unit/test_module_parity.py` 承担注入等价性验收；
- lesson 按 task type 元数据路由，第一版**不做**向量检索；
- 与 2026-11-04 的 documentation injection 通道分工：`harbor_setup.py` 注入成册领域知识（环境级、静态），lesson extension 注入行为规则（实验级、动态）。两条通道不混用。

## 3. L2 设计：自我教练 improver

### 3.1 improver = B 自我教练（已决）

- **同模型**：improver 的模型 = 本 cell 被测 agent 的模型（同一配置解析）；实验矩阵管理器校验 `improver.model == agent.model` 绑定关系并记录进协议哈希。
- **独立上下文**，精确含义：
  - improver 是一次独立的 Harbor trial，全新会话，不继承任何 agent 会话状态；
  - 其上下文 = 协议生成的 improver 指令 + 容器内**只读挂载**的语料与当前组件副本 + 独立 prompt 配置；
  - 语料**通过 shell 浏览**（grep/ls/read），不塞进 prompt —— 27B 上下文装不下数十条轨迹，而"用工具探索语料"正是本仓库 harness 的本职能力；
  - improver 的轨迹照常按 ATIF 导出 —— RSI 循环自身可审计，与被试跑同一条管线。
- **构念声明**：B 设计测的是 subject 的**自教练能力**。Δ 混合了"模型能力"与"模型可塑性"——这不是需要消除的混杂，而是研究对象的一部分（27B 自教练效果差，可能是没空间，也可能是不会教；这个区分本身由 §5 的机制指标辅助解释）。
- **"同一套体系"的精确含义**：协议冻结（§6），模型因子同时出现在 agent 与 improver 两侧——它是被操纵的变量，不是体系内部的漂移。
- **仪表恒定**：improver 的 harness 与 prompt 配置跨 cell 固定（不随 cell 的 harness 因子变化）。improver 是测量仪器，被改进的 harness 才是 subject（待确认项 9）。

### 3.2 容器边界

本仓库执行模型是"agent loop 与模型调用在宿主 `.venv`，模型生成的 shell 命令经 `HarborExecutor` 桥接进容器"。因此：

| 环节 | 位置 | 网络 |
|---|---|---|
| improver 模型调用 | 宿主（普通 mini/micro loop） | 宿主 → 本地 endpoint |
| improver 动作（浏览语料、写候选） | 容器内 | **`network_mode: none`** |
| 候选产物收回 | `/mnt/spreadsheet_output` 现有 artifact 收集机制 | — |
| overlay 校验与门禁试验 | 宿主 | 照旧 |

推论：improver 容器**不需要任何网络**，可复用 pinned 镜像，不新建镜像、不做 Docker-in-Docker（明确排除）。

improver 的 Harbor 任务定义**每次实验生成到 `results/<run>/` 下**（引用 pinned 镜像），随实验清空——仪器不进 `datasets/`，`datasets/` 保持纯被测任务。

### 3.3 编排骨架（search 模式）

一次实验 = 外层编排器（宿主）管理的一次完整循环，所有产物落在一棵 `results/<run>/` 树下：

```
Host orchestrator
├─ step 0  快照：base config + 语料清单（本 cell train 轨迹）+ 协议哈希
├─ step 1  L1 观察（宿主：确定性预聚合 + LLM 轨迹观察）→ insight records + lesson 注入
├─ step 2  improver trial（容器，network none；B：与 agent 同模型）
│          输出 overlay + lesson 文件 + rationale，经 artifact 机制收回
├─ step 3  overlay 校验（宿主，确定性）：
│          composition 校验（common/config.py 能力检查）+ Jinja 沙箱渲染
├─ step 4  （可选 gated）dev 门禁试验；open-loop 模式跳过
├─ step 5  应用 overlay（经 config_snapshot 机制）→ 下一轮 subject 运行
└─ step 6  实验报告 + 研究级索引条目（cell、k、协议哈希、消耗）
```

### 3.4 overlay：候选 = 数据（硬边界，待确认项 5）

- v1 overlay 可调对象限定为：**prompt 模板、lesson 文件、context 管理参数**（如 compaction 预算）。全部是**被宿主不变代码解释的数据**（YAML/Jinja）；
- **排除**：可执行代码（任何形式）、model 配置（name/base_url/api_key/request policy——模型因子必须逐 cell 固定）、environment 配置、任务内容、agent 执行预算（steps/wall-time/command timeout——v1 冻结，防止剂量混杂；列为本期外扩展）；
- 安全依据：agent loop 跑在宿主 `.venv`，若候选能携带代码由宿主解释执行，容器沙箱边界即被击穿。**Jinja 沙箱渲染校验**（SandboxedEnvironment + 代表性上下文冒烟）是进门禁的前置条件，不是仪式。

**首版实现边界**：`strategy: l1_l2` 在 L1 后启动独立 plain mini_swe 教练。
候选 JSON 可替换 lesson 列表，或修改固定的检查与验证区块。宿主按字面值追加区块文本，
并检查尺寸与证据引用。context 参数和评分门禁保留为后续设计。候选拒绝或空更新采用本轮
L1 pack 并保留已有区块。教练 trial 失败（Harbor 超时、崩溃、候选缺失）单独记录为
`coach_failed_l1_only` 并降级为本轮仅 L1 更新（沿用本轮 L1 pack、保留父级区块），
实验流程不中断；宿主候选校验失败仍按 `rejected` 处理。证据 ID 带轮次，便于跨轮追溯。

教练的 `thinking` 显式传给支持 `chat_template_kwargs.enable_thinking` 的端点。
`coach.temperature` 省略时继承模型温度。thinking 开启且温度大于零时，每轮顺序执行
`coach.best_of_n` 条独立 Harbor 轨迹（默认 3），其他条件执行一条。每个候选有独立任务、
容器、日志与预算。verifier 验收且通过宿主编译的候选按有效状态去重。唯一状态直接采用。
有多个状态时，同模型的评审关闭 thinking、温度为 0，以本轮已选证据和匿名候选改动选择一次；
格式错误最多重试一次。空更新可以胜出。候选全失败或评审失败时沿用本轮 L1 与原有 blocks。

在线续跑使用 `candidates/NNN/result.json` 和 `judge.json` 恢复本轮进度。
`l2_decision.json` 记录生效配置、候选消耗和选择结果。`state.json` 最后发布。
N=1 与 N=3 的同温度配置为 `configs/experiments/rsi_v2_best_of_{1,3}.yaml`。

### 3.5 隔离规则

- **dev 不回流**：门禁结果只流向决策与测量，永不进入下一轮 improver 的输入。improver 看到 dev 历史就是在优化 dev；
- 语料白名单见 §2.1；
- improver 与被改进 agent 无共享状态（§3.1）。

## 4. 迭代机制与进化策略

迭代机制决定任务顺序、何时更新、如何构造对照。进化策略决定怎样从轨迹和已有状态生成下一个状态。
`mechanism` 可选 `offline` 或 `online`，`strategy` 可选 `l1` 或 `l1_l2`。

### 4.1 离线机制

每个 cell（模型 M × harness H）：

```
cell(M, H):
  R0    base run：train 子集跑一遍（产出 L1 语料）+ dev/test 基线评估     ← 对照组 (k=0)
  for j in 1..k_max:
          L1：预聚合 + LLM 轨迹观察（语料 = 本 cell R_{j-1} train 轨迹）→ lesson_j 注入
          L2：improver trial（B）→ overlay_j → 校验
          R_j   lesson_j + overlay_j 下 train 子集重跑（下一轮语料）+ dev 评估
  最终   预声明 k* 的 overlay → test 一次性评估
```

- **每轮 L1 观察与 L2 improver 的预算固定且跨 cell 一致**（观察条数与 token 上限、improver steps/wall-time/token 上限）；实际消耗按 cell 披露。剂量按迭代轮数定义，消耗量作透明度报告，v1 不做等 token 归一；
- Δ(k) 曲线在 dev 上测（同时承担选择与测量，多重比较问题如实报告）；test 只在预声明 k* 跑一次，确认主结论；
- improver 的 token 开销照常计入 summary 请求与 ATIF usage（现有统计管线原样适用）。
- **离线迭代间相互独立（有意设计）**：第 j 轮 L1 不接收 lesson_{j-1} 作为合并输入（`previous_pack=None`），只从 R_{j-1} train 轨迹重新生成完整的 lesson_j，并整体替换 lesson_{j-1}。R_{j-1} 运行时挂载的 lesson_{j-1} 属于被观察 agent 结构的一部分，通过轨迹间接体现；上一轮的 lessons 和证据 ID 不会延续到下一轮。在线机制则相反，会把上一个状态作为 previous_pack 交给观察器（§4.2）。

### 4.2 在线机制

用同一份固定任务序列创建 RSI 与 control 两条流，每条流内每题执行一次。按类别用固定 seed 打乱后交错排布，
两条流复用相同批次边界。控制组固定配置，处理组在两边完成当前批次评分后，用本流轨迹更新状态。
第一批从相同基线出发，最后一批结束后完成评估。`batch_size=1` 时逐题推进。

两条流各有独立的 Harbor 任务副本、trial 和结果目录。当前任务隔离预检支持 SpreadsheetBench 的预构建镜像
与任务目录内只读文件挂载。共享可写挂载、符号链接、Compose 覆盖和 trial 重试会在派发前被拒绝。

在线协议记录任务顺序、批次边界、执行流顺序、逐题配对差、各流分数和资源指标、进化前后的状态引用。
单题基础设施错误不中止在线实验（2026-11-11）：批次记录 `error_tasks`（按执行流）和 `excluded_from_pairing`，
顶层汇总全部被剔除任务；配对只比较两流均完成的任务；RSI 流的出错任务在 L1 证据中标为 `infrastructure_error`，不作摘录。
仅当执行流报告错误却没有逐题记录时仍中止。
L1 的进化记录包含本批语料、观察响应、用量和新 lesson pack。在线 L1 综合时会同时读取上一个 pack。

每次进化会扫描语料来源的完整任务轨迹，把识别到的工具执行错误、超时和调用格式错误逐次写入
`corpus.json` 的 `tool_errors`，保留调用参数、原始输出和轨迹位置。成功任务中的工具错误也会记录。
采集优先使用原始聊天轨迹的退出码和调用 ID，也支持仅有 ATIF 的运行。基础设施失败任务的错误留作诊断。
L1 在原有观察预算内优先为不同的工具错误分配约一半名额，未用名额交给普通轨迹摘录或其他工具错误。
入选的工具错误记在 `selected_tool_errors`，生成的 lesson 可以直接引用其证据 ID。
L2 教练可以读取完整错误记录，并参考 L1 的工具错误观察修订 lesson。

## 5. 测评设计

| 层 | 指标 | 说明 |
|---|---|---|
| 主效应 | 每 cell 的 Δ(k) = 配对（同 task ID）dev 通过率差，bootstrap CI；McNemar 用于二元配对 | factorial 比较：Δ 是否随模型/harness 系统性变化 |
| **机制指标** | **lesson 遵循率**：注入的 lesson 在处理组轨迹中留下可检出行为痕迹的比例 | 把"无差异"从空结果变成发现：模型不遵循 lesson ≠ lesson 无用。先模式匹配启发式 + 抽样 LLM judge（待确认项 4） |
| 次效应 | 效率 Δ（tokens/model_calls/wall-time）、错误类型分布迁移 | 例如 micro 消掉了格式错误类而 mini 没有 |
| 成本账本 | 每 cell 的 RSI 开销（L1 + improver + 门禁） | 净效应 = Δ − 开销；跨 cell 开销差异本身可能是结果的一部分 |
| 解释注意 | 各 cell 基线水平不同 → 绝对 Δ 与相对提升都报；基线接近 0 的 cell 无分析意义 | 选 subject 时确认最低限度任务完成能力 |

## 6. 冻结协议（"同一套体系"的落地物）

单一协议配置文件（git 追踪，手写，是**仪器配置**而非学习产物），所有 cell 共享，内容：

1. L1 观察协议：预聚合规则、观察对象筛选规则、观察 prompt、观察预算，及 insight record / lesson schema；
2. lesson/overlay schema 与注入机制；
3. 门禁协议（dev split、重复数、阈值；open/gated 模式声明）；
4. 剂量定义（k_max、每轮 improver 预算、overlay 作用域白名单）；
5. 语料来源白名单规则（§2.1）与 B 绑定校验（§3.1）；
6. 各 split 的 task ID 清单。

一致性由构造保证（所有 cell 引用同一文件），协议哈希记录进每个 run 的 `run_protocol.json` 与研究级索引，仅作事后核验——**record, don't enforce**，与仓库现行惯例一致。

## 7. 清空语义

**清空的对象是自改进产物；研究的测量记录必须保留。** 两类要区分：

| 类别 | 内容 | 处置 |
|---|---|---|
| 学习产物 | overlays、lessons、L1 观察记录、improver 轨迹、每次迭代的 subject 运行目录（全部在 `results/<run>/`，git-ignored） | 实验后清空（删目录即彻底消失） |
| 测量记录 | 指标、Δ、协议哈希、cell 索引（研究级索引，如 `results/rsi-study/index.jsonl`） | **保留**，是对比分析的数据基础 |

起点一致性保证：每 cell 从同一 pristine base 出发；无 git 变更、无 `configs/` 变更；缓存隔离由现有 import 顺序卫生（`MSWEA_GLOBAL_CONFIG_DIR` 等写入 `.cache/`）覆盖。

## 8. 落地映射（讨论级）

| 组件 | 归宿 | 复用 |
|---|---|---|
| corpus 构建 / 语料白名单 | `optimizations/self_improvement/`（新模块） | `common/trajectory.py` |
| L1 确定性预聚合 | 同上 | `common/task_metrics.py` 信号 |
| L1 LLM 轨迹观察（管线） | 同上 | `common/llm.py` 中立池；`optimizations/trajectory_selection.py`（观察对象筛选） |
| improver trial 编排 / 容器边界 | 同上 | `benchmarks/harbor_dataset.py` 派发、pinned 镜像 |
| overlay 校验 | 同上 | `common/config.py` composition、Jinja 沙箱 |
| 注入 | `learned_lessons` extension + registry | extension 机制、`test_module_parity.py` |
| 实验矩阵管理器 | 同上（研究级索引，非 lineage） | `run_protocol.json` 记录惯例 |
| 编排 CLI | `scripts/run_rsi_experiment.py`（新） | `run_benchmark.py` 快照机制 |
| 占位符角色 | `optimizations/trajectory_selection.py`（筛选）、`optimizations/error_recovery.py`（恢复规则）、`benchmarks/metrics.py`（聚合）、`scripts/compare_results.py`（对比）——均为**协议的固定内部组件**，不是被优化对象 | 现有空位 |

规范相容性：无 run lock（record only）；pinned 依赖、upstream submodule、`datasets/` 不动；`configs/` 保持纯手写（协议文件是仪器配置，属正常配置）；磁盘无新增镜像，实验目录随清空释放。

## 9. 决策清单

### 已决

| # | 决策 |
|---|---|
| D1 | RSI 定位为 optimization；研究跨 subject 处理效应差异 |
| D2 | 实验后清空（search-only；无晋升、无 lineage、无 git-learned） |
| D3 | 迭代 k 为剂量参数，Δ(k) 曲线为一级结果 |
| D4 | L2 improver = B 自我教练（与 agent 同模型、独立上下文） |
| D5 | L3 缓行方向（权重训练、优化器自改不在本期）——方向已定，正式排除待确认项 8 复核 |

### 待确认

| # | 事项 | 备注 |
|---|---|---|
| 1 | 主矩阵轴范围：2 模型 × 2 harness，还是先 1 模型 × 2 harness（harness 轴优先） | 影响首批算账（§4 骨架 × 全量 trial 数） |
| 2 | k_max 与各 split 尺寸（train 子集 / dev / test） | 按预算反推；收缩旋钮已列（k_max=2、子集 30、重复只取两端） |
| 3 | open-loop 为主、gated 为对照的安排 | 影响 step 4 与协议 §6.3 |
| 4 | lesson 遵循率是否纳入 v1 一级机制指标 | 便宜，但需定义"行为痕迹"判定规则 |
| 5 | 候选 = 数据硬边界（§3.4 作用域白名单，含预算冻结） | L2 v1 的安全与剂量前提 |
| 6 | L1-only vs L1+L2 消融轴是否进主矩阵 | L1-only = 管线式提示词学习；两条件之差 = agentic 组件自优化的增量效应 |
| 7 | 数据划分：查 spreadsheetbench-v2 转换是否保留官方 split 元数据，否则分层自切 | 影响 §6.6 与跨文献可比性 |
| 8 | L3 正式排除的复核（权重训练永远缓行 or 预留接口） | §1.1 |
| 9 | improver 的 harness/prompt 跨 cell 固定（仪表恒定，建议固定） | §3.1 末条；若不固定则 harness 因子同时进入仪器侧 |
| 10 | 并行搜索（K 个 overlay 并行探索）是否纳入 v1 | 门禁/评估成本 ×K；串行迭代足够时后置 |
| 11 | L1 观察者模型是否跟随 model 因子（默认跟随，与 B 同构） | §2.3；若改为固定观察者，L1 则度量"固定教练 lesson 的被接受度"，self 语义只在 L2 成立 |


## Observer reliability and online recovery (2026-11-16)

The observer remains responsible for the semantics of its generated lessons. No protocol
correction, model-output rewriting or semantic filtering is introduced by this change.

`observer` now supports `observation_output_tokens` (1200), `synthesis_output_tokens`
(4096), `max_evidence_ids_per_lesson` (3), and `output_retries` (2 additional attempts).
Legacy `output_tokens` remains an alias for the observation budget; synthesis defaults to
4096 independently. Each output budget must be smaller than `context_tokens`. The effective
input plus reserved output must fit the context budget before each request. Schema and host
validation both bound evidence references; previous lesson content is not silently rewritten.

Invalid JSON, non-object envelopes, schema errors and finish_reason=length receive bounded
retries. A retry requests a compact complete response under the same schema and token cap.
Transport retries remain separate. observations.json is atomically updated per attempt with
stage, attempt, cap, raw response, usage, finish_reason, validation status and error. Legacy
records have no finish_reason; recovery does not invent one. Earlier calls and transport
records are retained. Syntactically valid content is reused only when input data matches and
current validation passes; historical failed responses remain in the audit trail.

L1 observer response/transport/context-budget failure writes evolution_status.json with
status=failed_retained_previous. The iteration retains its previous complete strategy state
(or the initial empty state if no previous update exists), skips L2 for that update, and
continues task evaluation. This is a failed update, not successful evolution. Cancellation,
filesystem errors and programming/configuration errors are not silently downgraded. Existing
L2 rejection/coach-failure behavior remains separately recorded in l2_decision.json.

### Online stage-level resume

Add `--resume` to the original command with the original output directory. Recovery uses
saved task copies, task order, batch plan and successful state paths. It loads complete stream
results rather than launching those tasks again; legacy summary.json is supported. Already
valid observations are reused, and an interrupted synthesis restarts only synthesis. Completed
L1 packs can proceed to L2. An interrupted coach gets a new attempt directory, preserving
previous coach logs. The last batch still performs no unused final evolution.

The original run_protocol.json is backed up as run_protocol.before_resume_NNNN.json before
resuming. Its original experiment_config remains intact; resumptions records the effective
configuration and prior error. Changed observer budgets therefore mark a protocol change,
not a homogeneous original run. Smoke mode, mechanism, strategy and batch schedule must match.
A completed run is a no-op. Do not launch concurrent resumes into the same output directory.

This is stage-level recovery: an incomplete evaluation stream without a complete summary is
rejected before mutation; task-level continuation inside that stream is not implemented.
Offline RSI uses observer reliability handling but does not yet support --resume.

Validation on the interrupted 20261115-184526 run was read-only/offline: 18 complete evaluation
streams identified; a temporary copy reused eight observations and made one scripted synthesis
request with cap 4096. No model call, Docker trial or actual experiment continuation was run.


### Observer provenance correction (2026-11-18)

Observer validation checks the model name and harness identity. Config source paths and
file hashes are provenance only: whitespace edits must not block recovery. Every actual
L1 observer stage writes observer_provenance.json recording the old and current source
metadata and whether it differs. This is not a claim of semantic equivalence when profiles
really change; retain the metadata when interpreting resumed experiments.

### L1 multi-trajectory reasoning and RSI output budgets

The online and offline mechanisms accept the same optional method settings. Merge the
following keys into the existing observer and coach mappings to enable the method.

```yaml
observer:
  thinking: true
  temperature: 0.7
  self_consistency: {n: 3}
  reasoning_budget: {mode: vllm, thinking_tokens: 2048, observation_answer_tokens: 512, synthesis_answer_tokens: 2048}
  output_retries: 2
  length_fallback: true
coach:
  thinking: true
  reasoning_budget: {mode: vllm, thinking_tokens: 2048, answer_tokens: 2048}
  output_retries: 2
```

An empty self_consistency mapping enables the defaults shown above for L1. Each sample
independently observes the same evidence and synthesizes one pack. Identical packs keep
their sample counts. When distinct valid packs remain, an anonymous temperature-zero
judge sees the evidence, prior lessons, original packs and counts, and selects one pack
with supporting evidence IDs. A single valid pack can advance. On exhaustion or failed
selection the runner retains the previous strategy. L2 receives the selected trajectory.
The subject agent keeps its own sampling configuration.

Each layer accepts its own reasoning_budget mapping. The per-request total output cap
is the sum of the thinking allowance and the answer allowance while thinking is on.
These settings take precedence over the old per-stage total caps and the coach's inherited
model output cap. In vllm mode the launcher checks the chat-completions OpenAPI schema
before dataset dispatch. The endpoint must also have a working reasoning parser/config
at inference time. total_only mode sends the combined limit and leaves thinking allocation
to the server. The latter mode is suitable for endpoints with no native thinking cap.
An absent reasoning usage count is unknown. The initial budgets are calibration settings.

L1 shares observer.wall_seconds across candidates and selection. Each candidate additionally
gets self_consistency.candidate_wall_seconds, defaulting to the round allowance divided by
N+1. Each schema failure can consume one reminder. A length-truncated empty reply can use
one remaining reminder with thinking disabled and only the answer allowance. Transport
errors follow the separate request policy. L2 checks a coach submission in the same Harbor
task using the shared candidate validator and returns errors to the coach within its original
step/time limits. Exhausted submissions go to the normal verifier.

The round's l1_candidates directory holds the effective plan, each trajectory's observations
and result, and the selection judge's calls when needed. l1_decision.json records groups,
sample counts (group membership), and the selected trajectory. Top-level observations.json
is a copy of the selected trace for downstream compatibility. Count the candidate and judge
logs once when measuring total cost. Online resume reuses completed candidates and validated
responses, and charges pending structured calls against the attempt limit. The L2 coach
records format reminders in its run directory, including on interrupted attempts. Existing
profiles without these optional settings continue to use their original sampling and budgets.

## 模块边界：独立的 `rsi` 策略包（2026-11-24）

RSI 按两条轴拆分。策略轴（L1/L2 方法）在 `src/rsi/`，与 `agent_research` 并列。该包只依赖标准库，
端点探测额外使用 httpx；不导入 `agent_research`、`minisweagent`、Harbor 或 LiteLLM。迭代轴（离线/在线调度）
和进化动作留在 `agent_research/optimizations/self_improvement/`，作为 agent_research 的一个 optimization。
本节取代 §8 落地映射和前文对旧文件名（`self_improvement.py`、`rsi_*.py`、`benchmarks/rsi_online.py`、
`corpus.json`、`l1_round_N/`、`--lesson-pack`）的描述；方法、提示词、预算和恢复语义不变。

| `rsi` 模块 | 职责 |
|---|---|
| `inputs.TrajectoryRecord` | 唯一数据入口：每次尝试一个 ATIF 文件，加任务元数据（id、task、category、outcome、reward、model_failure、metadata）。outcome 由调用方判定。 |
| `atif` / `evidence` | 从 ATIF 读取摘录和工具错误，构建确定性证据语料（`Evidence`）。 |
| `llm` | `LLMConfig`（模型、端点、密钥、采样、token 上限）和 `ChatClient` / `ClientFactory` 协议、推理预算。 |
| `l1.L1` | `L1(llm, settings, connect).learn(records, workdir, prior=, resume=, metadata=) -> L1Result`。 |
| `l2.L2` | `L2(llm, settings, runner, connect).evolve(l1_result, workdir, parent=, metadata=) -> L2Result`；教练执行通过 `CoachRunner` 协议注入。 |
| `types` | 结构化输出：`Lesson`、`LessonPack`、`GuidanceBlock`、`AgentState`（schema_version 2）。`AgentState.guidance(category)` 返回某类任务适用的 lesson（带 `L1-NN` ID）和区块。 |
| `schema` | lesson/区块/候选校验。保持单文件、仅标准库：教练沙箱以 `python -I rsi_schema.py` 运行同一文件。 |

初始化即校验：`L1`/`L2` 构造时校验全部 observer/coach 设置，按 `max_input_tokens` 收紧上下文预算；
需要 vLLM `thinking_token_budget` 时探测端点 OpenAPI（`probe=False` 跳过，smoke 使用）。这些检查都在派发任何 subject
任务之前完成。传输由调用方注入：`agent_research` 用 `ChatTransport` 实现 `ChatClient`，重试策略和凭据处理不变；
smoke 用脚本化客户端和教练，同样走真实的 L1/L2 代码路径。RSI 只产出结构化数据，不改动 agent。

`agent_research/optimizations/self_improvement/`：

- `records.py`：把 Harbor 批次输出（`summarize_trajectories`）转成 `TrajectoryRecord`，判定 outcome
  （模型失败计分、基础设施错误），校验 observer 与 subject 的模型和 harness 身份。
- `transport.py`：`llm_config`、`client_factory`、smoke 用 `ScriptedClient`。
- `coach.py`：`HarborCoachRunner`（单任务 Harbor Docker 沙箱，无网络，证据只读绑定，密钥只经环境变量传入）和
  `ScriptedCoachRunner`。
- `apply.py`：进化动作。`apply_state` 把 `AgentState` 按任务类别渲染进 system template（字面文本，不经 Jinja 求值）；
  由 `run_harbor_task.py --rsi-state` 调用。L1-only 与 L1+L2 都产出 `state.json`，原 `--lesson-pack` 已移除。
- `protocol.py`（实验 YAML、split、配对 Δ）和 `schedule.py`（`Evolution`、`run_offline`、`run_online`、`resume_record`）。

ATIF 补全：Harbor 的 `convert_mini_swe_agent_to_atif` 会丢弃 observation 的执行元数据。
`common/atif.py:enrich_observations` 按转换器的路由规则重放对齐，把 returncode、raw_output、exception_info、
timed_out、interrupt_type、role 写入 `ObservationResult.extra`，并补 `source_call_id`。转换器因没有前置 agent 步骤
而丢弃的观察（例如首轮格式错误）保存在 `atif.extra.unattached_observations`。条数对不上时不做任何修改，只在
`extra.observation_metadata` 记为 `unaligned`。`harbor_agent.py` 在正常结束和失败时都写出补全后的 ATIF
（失败时写部分轨迹），超时任务的工具错误因此仍可用于学习。在 `results/` 中现有 2,991 条原生轨迹上，
基于 ATIF 的检测与旧的原生聊天检测逐条一致（14,863 个事件）。

新的进化目录布局：每轮 `evolution_round_N/`（离线）或 `batches/NNNN/evolution/`（在线），包含 `l1/`
（evidence.json、observations.json、可选 l1_candidates/ 与 l1_decision.json、lessons.json）、`l2/`
（coach_evidence.json、coach_plan.json、candidates/NNN/attempt_NNN/、judge.json、l2_decision.json、state.json）、
`state.json` 和 `evolution_status.json`。2026-11-24 之前的 RSI 输出目录只能只读分析，不能再 `--resume`。

## External observer and coach model (2026-12-12)

The default is unchanged and remains the self-coach design (§3.1, D4): L1 and L2 use the subject's own model
profile. `scripts/run_rsi_experiment.py --rsi-model-config MODEL_YAML` hands both layers to an external model.
The profile is composed with the same agent config (`load_adapter(agent_config, model_config=rsi_model_config, ...)`),
so sampling, request policy and token limits come from it, and both are validated before any subject task runs.

- **Construct.** Such a cell no longer measures the subject's self-coaching ability. It measures how much a fixed
  external coach improves the subject — the acceptance of external lessons (§9, item 11). The RSI model is part of
  the instrument and must stay fixed across the cells that are compared with each other.
- **Corpus whitelist is unchanged.** Evidence still comes only from this cell's own RSI-stream trajectories.
  `validate_observer_subject(..., external=True)` therefore checks the source batch against the configured subject
  model instead of the observer model and records both in `observer_provenance.json`.
- **Coach sandbox.** The coach keeps its fixed harness and prompt (the instrument) and takes the external profile
  (`HarborCoachRunner(rsi_model.config["model"])`); its key reaches the child only through
  `AGENT_RESEARCH_L2_COACH_KEY`.
- **Provenance.** `run_protocol.json` records `rsi_model`: model name, endpoint hash, source profile hash and
  request policy, never the key. `--resume` refuses a different RSI model. A record without `rsi_model` is a
  self-coached run.
- **Subject budgets.** `--wall-time` was added next to `--steps`, so a subject's time budget is explicit on the
  command line and lands in each batch's `batch_config.json`.

### DeepSeek thinking style

`model.thinking_style` selects the request parameter that switches reasoning: `chat_template_kwargs` (default;
vLLM) or `deepseek` (`thinking: {"type": "enabled" | "disabled"}`). DeepSeek's API ignores
`chat_template_kwargs`, thinks by default and counts reasoning tokens inside `max_tokens`. The `deepseek` style is
therefore required wherever a request sends `thinking=False` (the L1/L2 selection judges and the length fallback),
and reasoning budgets on that endpoint must use `mode: total_only` (it advertises no `thinking_token_budget`).
Every path that applies `resolve_thinking_config` honors the field, including the RSI `TransportClient` and the
coach's generated `coach_model.yaml` through `run_harbor_task.py`.

### Protocol `rsi_v4_external_coach.yaml`

Online, `batch_size: 10`, `strategy: l1_l2`, thinking on, L1 `self_consistency.n: 3`, L2 `best_of_n: 3`. It is
paired with `configs/models/remote_deepseek_flash_rsi.yaml`. Three budgets were calibrated on real SpreadsheetBench
trajectories before the first run:

- `observer.context_tokens: 24000`. The selection judge sees every evidence item plus all candidate packs; the
  8,000 inherited from `rsi_v3` overflowed there with this endpoint's tokenizer, which would have turned every
  contested round into `failed_retained_previous`.
- A 4,096-token thinking allowance per layer. Reasoning reached about 1,800 tokens at the endpoint's default effort
  under a 2,048 allowance.
- `coach.steps: 16`. Under 8 steps one of three calibration candidates ran out before writing its candidate and
  another wrote on its last step.

`rsi_v5_external_coach_nothink.yaml` is the thinking-off variant used for the 2026-12-12/13 study: observer and coach thinking are false and `observer.self_consistency` is absent (one observation trajectory, one coach candidate); every other value matches v4. Reasoning budgets then send only the answer allowances. It is not comparable with thinking-on/n=3 cells.

`scripts/analyze_rsi_online.py` summarizes online runs from their files alone: paired effects with task- and
workbook-family-resampled bootstrap intervals, a same-config first-batch noise estimate, dose–response by applied
evolutions, outcome and failure-mode tables, the RSI trajectory and the external model's token ledger. Binary
`reward` stays primary; `modification_accuracy`, `regression_accuracy` and their per-task mean are reported for
cells whose binary reward sits at the floor.
