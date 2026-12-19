# CodeBuddy Harness 上下文优化实验分析报告（Qwen3.8-27B）

**日期** 2026-12-15 / 12-16 · **任务模型** 本地 `qwen3.8-27b`（`127.0.0.1:8000`）· **优化模型** DeepSeek API `deepseek-flash` · **Harness** CodeBuddy Code 2.109.3

本报告重做 18 个实验 cell（2 种上下文优化方法 × 3 个数据集 × 3 档初始种子），包含基本指标、逐题配对差异显著性、逐任务 token 消耗、平均轮次、工具调用与搜索/训练诊断。任务模型改为本地 `qwen3.8-27b`（端口 8000，模型档案 `configs/models/local_qwen38-27b-8000-safe.yaml`，`max_input_tokens=232000`、`max_output_tokens=8192`，合计 240,192 小于服务窗口 256,000），优化模型仍为 DeepSeek API `deepseek-flash`；实验配置、种子、冻结切分面板、任务预算（20 次模型调用 / 1200s 墙钟 / 120s 单命令超时）、`context_management`（含 observation truncation）与 `ssb-tools` 均与 9B 轮次保持一致。机器可读结果与逐任务明细位于 `results/codebuddy-context-opt-qwen38-27b-20261215/analysis/`（`analysis.json`、`cells_summary.csv`、`per_task.csv`、`report.md`）；本轮 371 条任务记录、18 个 cell 的配对报告均已生成。

## 1. 结论摘要

1. **GEPA 在 9 个 cell 中均未部署改写文本。** 全部 cell 的 `candidate_count=1`、锁定初始 `c0`（`final_candidate_changed=false`），留出测试面板二值 `reward` 配对差均为 **0.00pp**（所有已配对题持平，95% 簇 bootstrap CI `[0.0, 0.0]`，精确 McNemar p=1.000）。9 个 cell 搜索各 2 轮：weak 三档均为 `gate_rejected` 1 次 + `budget_exhausted` 1 次，standard/strong 六档均为 `invalid_or_duplicate` 2 次；总优化器调用 40 次，无接受候选。
2. **SkillOpt 仅 1 个 cell 接受并部署了技能改写，且为正向。** `instructexcel-workbook-atomic-expanded / standard` 接受 1 个改写（技能字符 2301→3645），留出测试面板：对照 **5/8（62.5%）→ 优化 7/8（87.5%）**，**Δ = +25.00pp**（簇 bootstrap 95% CI `[0.0, +62.5]`，2 胜 0 负 6 平，精确双侧 McNemar p=0.500）。两个胜利题 `ie-06314` 与 `ie-07470` 均由 reward 0→1，无失败题。其余 8 个 SkillOpt cell 未改写技能（`candidate_count=1`，锁定初始 `s0`），Δ 均为 0.00pp。
3. **高分基线导致部分数据集饱和。** derived-formulas 在 27B 上基线已几乎饱和（GEPA 三档测试通过率 100%；SkillOpt weak/standard 100%、strong 83.3%），各 cell 无提升空间；expanded 的 GEPA 基线为 75.0%–87.5%，SkillOpt 为 37.5%–75.0%。
4. **v1 子集的墙钟失败与覆盖缺口。** 27B 在 `spreadsheetbench-v1-subset` 的困难任务上推理输出显著更长（单题常达 30–49k output tokens，20 步上限、1200s 墙钟），在本机吞吐下即使降低并发仍会触及墙钟。v1 的 6 个 cell 中，GEPA weak/standard/strong 留出测试缺失 4/8、3/8、2/8 题；SkillOpt weak/standard/strong 缺失 3/8、0/8、2/8 题（合计 14/48 个 v1 留出题缺失；其余数据集留出评估完整）。缺失任务按最坏/最好情形的效应界：GEPA weak `[-50.0, +50.0]`、standard `[-37.5, +37.5]`、strong `[-25.0, +25.0]` pp；SkillOpt weak `[-37.5, +37.5]`、standard `[0.0, 0.0]`、strong `[-25.0, +25.0]` pp。**所有已评分 v1 配对题的 Δ 均为 0.00pp**。
5. **效率指标。** 正效应 cell `expanded/standard` 的改写同时降低 token 与轮次：平均总 tokens 94,665→78,954（Δ −15,711，−16.6%，簇 bootstrap 95% CI `[-43,772, +3,837]`，p=0.161），输出 tokens 2,123→1,096（−48.4%，CI `[-3,010, +136]`，p=0.179），平均轮次 6.375→5.500（Δ −0.875，CI `[-2.0, 0.0]`，p=0.088），工具调用同为 6.375→5.500。其余未改写 cell 的对照/优化为同一候选，效率差恒为 0。
6. **全量任务记录与优化器用量。** 371 条任务记录累计输入 47,223,157 / 输出 2,957,213 tokens（含搜索/训练/验证/审计/留出）；其中 GEPA 搜索任务评估 78 次（输入 9,976,479 / 输出 785,764），优化器调用 40 次（输入 49,544 / 输出 183,157，含推理 133,920）；SkillOpt 任务评估 117 次（输入 12,547,330 / 输出 866,444），优化器调用 51 次（输入 140,086 / 输出 123,333，含推理 97,855）。`usage.cost` 未由端点返回且 `cost_tracking: ignore_errors`，本地推理 `cost=0` 为占位，不能推断金额。
7. **基础设施错误与上下文安全检查。** 371 条任务记录中 324 条完成、47 条错误（12.7%）：14 条为 v1 留出任务缺失（13 条 `TimeExceeded during model request/retry` 墙钟超时 + 1 条 `Missing terminal CodeBuddy tool hook`），其余 33 条分布在 v1 的搜索/训练/验证（同一长输出墙钟问题）以及 1 条 derived strong SkillOpt audit 钩子缺失；所有 18 个 cell 审计均 `admitted=True`，全流程无 API 上下文窗口超限 / `ContextWindowExceededError`。

## 2. 实验条件与运行范围

| 项目 | 设定 |
|---|---|
| 任务模型 | 本地 vLLM `openai/qwen3.8-27b`，端口 8000，`max_input_tokens=232000`、`max_output_tokens=8192`（`configs/models/local_qwen38-27b-8000-safe.yaml`；与实际 256,000 服务窗口留头寸） |
| 优化模型 | DeepSeek API `openai/deepseek-flash`，`configs/models/remote_deepseek_flash_optimizer.yaml`；thinking 默认开启，输出上限 16384 |
| Harness | CodeBuddy Code 2.109.3；`configs/agents/codebuddy_{gepa,skillopt}_qwen38-27b.yaml`；每任务 20 次模型调用、1200s 墙钟、120s 单命令超时；常驻 `context_management`（`last_n_observations=3`、compaction trigger_ratio 0.8、observation_truncation 4096 tokens/head_ratio 0.6/preserve_error_context）与 `ssb-tools` |
| GEPA 配置 | `configs/experiments/gepa_codebuddy_qwen38-27b*.yaml`；仅 A 组（`timing_b_config: null`）；`max_candidates=2`、`max_eval_calls=10`、minibatch=4、`val_eval_limit=2`、`audit_tasks=2` |
| SkillOpt 配置 | `configs/experiments/skillopt_codebuddy_qwen38-27b*.yaml`；2 epoch × 1 step、train_batch_size=4、reflect_minibatch_size=2、`max_eval_calls=12`、`val_eval_limit=2`、`audit_tasks=2`；Rejected-Edit Buffer、Slow Update、Meta-Skill 开启 |
| 数据集与切分 | 与 9B 轮次共用冻结清单 `configs/splits/codebuddy_opt_{v1,expanded,formulas}.json`：v1 train18/val10/test8，expanded 20/10/8，formulas 4/3/6；测试面板统一 8/8/6 题、按工作簿簇分层，同数据集所有方法/种子共用 |
| 初始种子 | weak / standard / strong；v1 使用适配 `solve.py` 任务契约的 `gepa_swe_v1_*` / `skillopt_swe_v1_*` 种子，其余工作簿数据集使用既有五槽/技能种子 |
| 对照与处理 | dose_0（初始种子）对 dose_full（验证选出的锁定候选）；未改写 cell 的 control/treatment 为同一候选，任务结果复用 |

**并发与运行方式说明（非实验条件）：** 原请求建议总并发 16，但本机 27B 单实例在长上下文下吞吐随并发显著下降（8 并发长输出单请求约 18–19 tok/s，4 并发约 26–34 tok/s，2 并发约 31–34 tok/s，单请求约 40–46 tok/s），高并发时 v1 困难题生成 30–49k tokens 会超出每任务 1200s 墙钟。因此实际运行采用分阶段调度：12 个 non-v1 cell 使用 6 cells × 2 task workers = 12 并发（任务较短，无墙钟错误）；v1 cell 搜索/训练使用 2 cells × 2 task workers = 4 并发，audit 与 held-out 评估逐步降至每 cell 1 worker（两 cell 并行总 2 并发）。模型档案、预算、切分、提示与评分协议在所有 cell 间一致；并发只影响墙钟占用，未改变 cell 内对照/处理对比。v1 缺失留出题在分析中以缺失效应界呈现，未做进一步逐题低并发重跑（仓库提供 `scripts/recover_codebuddy_heldout.py` 任务级恢复工具，可按需补跑）。

## 3. 主要结果与显著性

### 3.1 GEPA（9 cells）

| 数据集 | 种子 | 审计基线 | 测试题 | 已评分 c/t | 配对 | 配对对照 | 配对优化 | Δ (pp) | 95% CI | 胜/负/平 | McNemar p | 缺失题与效应界 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| v1 | weak | 0/2 | 8 | 4/4 | 4 | 50.0% | 50.0% | 0.00 | [0.0, 0.0] | 0/0/4 | 1.000 | 4/8（v1-40-43/61-4/70-3/98-21）；界 [-50.0, +50.0] |
| v1 | standard | 0/2 | 8 | 5/5 | 5 | 60.0% | 60.0% | 0.00 | [0.0, 0.0] | 0/0/5 | 1.000 | 3/8（v1-40-43/61-4/98-21）；界 [-37.5, +37.5] |
| v1 | strong | 0/2 | 8 | 6/6 | 6 | 66.7% | 66.7% | 0.00 | [0.0, 0.0] | 0/0/6 | 1.000 | 2/8（v1-40-43/98-21）；界 [-25.0, +25.0] |
| expanded | weak | 2/2 | 8 | 8/8 | 8 | 75.0% | 75.0% | 0.00 | [0.0, 0.0] | 0/0/8 | 1.000 | 0 |
| expanded | standard | 2/2 | 8 | 8/8 | 8 | 87.5% | 87.5% | 0.00 | [0.0, 0.0] | 0/0/8 | 1.000 | 0 |
| expanded | strong | 2/2 | 8 | 8/8 | 8 | 75.0% | 75.0% | 0.00 | [0.0, 0.0] | 0/0/8 | 1.000 | 0 |
| formulas | weak | 2/2 | 6 | 6/6 | 6 | 100.0% | 100.0% | 0.00 | [0.0, 0.0] | 0/0/6 | 1.000 | 0 |
| formulas | standard | 2/2 | 6 | 6/6 | 6 | 100.0% | 100.0% | 0.00 | [0.0, 0.0] | 0/0/6 | 1.000 | 0 |
| formulas | strong | 2/2 | 6 | 6/6 | 6 | 100.0% | 100.0% | 0.00 | [0.0, 0.0] | 0/0/6 | 1.000 | 0 |

GEPA 9 个 cell 均锁定初始 `c0`，所有配对差为 0，连续指标（v1 的 `soft_restriction`、expanded 的 modification/regression accuracy、derived 的 reward-only）配对数与差异同样为 0。搜索诊断均为无接受候选：weak 三档 `gate_rejected` + `budget_exhausted`；standard/strong 六档均为两次 `invalid_or_duplicate`（反射输出未通过 JSON/schema/槽位长度校验）。全部 GEPA 优化器调用 40 次，任务评估 78 次。

### 3.2 SkillOpt（9 cells）

| 数据集 | 种子 | 审计基线 | 测试题 | 已评分 c/t | 配对 | 配对对照 | 配对优化 | Δ (pp) | 95% CI | 胜/负/平 | McNemar p | 缺失题与效应界 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| v1 | weak | 0/2 | 8 | 5/5 | 5 | 60.0% | 60.0% | 0.00 | [0.0, 0.0] | 0/0/5 | 1.000 | 3/8（v1-40-43/61-4/98-21）；界 [-37.5, +37.5] |
| v1 | standard | 0/2 | 8 | 8/8 | 8 | 62.5% | 62.5% | 0.00 | [0.0, 0.0] | 0/0/8 | 1.000 | 0/8；界 [0.0, 0.0] |
| v1 | strong | 0/2 | 8 | 6/6 | 6 | 50.0% | 50.0% | 0.00 | [0.0, 0.0] | 0/0/6 | 1.000 | 2/8（v1-61-4/98-21）；界 [-25.0, +25.0] |
| expanded | weak | 1/2 | 8 | 8/8 | 8 | 37.5% | 37.5% | 0.00 | [0.0, 0.0] | 0/0/8 | 1.000 | 0 |
| expanded | standard | 2/2 | 8 | 8/8 | 8 | 62.5% | 87.5% | 25.00 | [0.0, 62.5] | 2/0/6 | 0.500 | 0 |
| expanded | strong | 2/2 | 8 | 8/8 | 8 | 75.0% | 75.0% | 0.00 | [0.0, 0.0] | 0/0/8 | 1.000 | 0 |
| formulas | weak | 2/2 | 6 | 6/6 | 6 | 100.0% | 100.0% | 0.00 | [0.0, 0.0] | 0/0/6 | 1.000 | 0 |
| formulas | standard | 2/2 | 6 | 6/6 | 6 | 100.0% | 100.0% | 0.00 | [0.0, 0.0] | 0/0/6 | 1.000 | 0 |
| formulas | strong | 1/2 | 6 | 6/6 | 6 | 83.3% | 83.3% | 0.00 | [0.0, 0.0] | 0/0/6 | 1.000 | 0 |

唯一改写并部署的 cell 为 `expanded/standard`（技能 2301→3645 字符，锁定候选 `1ce9923246f0...`），其余 8 个 cell 保持初始 `s0`。v1 standard 为完整 8/8 留出评分（无缺失，基线/优化均 62.5%）；v1 weak/strong 分别缺 3/8、2/8 题并给出效应界。跨种子汇总：expanded SkillOpt 种子-题配对 Δ=+8.33pp（簇 bootstrap CI `[0.0, +20.83]`，2 胜 0 负 22 平，McNemar p=0.5）；其余两个数据集 Δ=0。

### 3.3 正效应 cell 的逐任务证据与连续指标

`expanded/standard` 的两个提升题：
- `ie-06314`：对照 reward 0 / 6 轮 / 6 工具 / 81,925 tokens → 优化 reward 1 / 5 轮 / 5 工具 / 69,383 tokens（工具分布 Bash 3→2、submit 1→1、view_xlsx 2→2）。
- `ie-07470`：对照 reward 0 / 6 轮 / 6 工具 / 91,638 tokens → 优化 reward 1 / 5 轮 / 5 工具 / 79,550 tokens（工具分布同上）。
- 其余 6 题均持平（部分原本均通过、部分均未通过）。连续指标 modification_accuracy 与 regression_accuracy 在 8 题配对均为 1.0→1.0（Δ=0，符号检验 p=1）；正效应来自严格二值通过率提升，且该 cell 改写后整体平均轮次/工具调用下降 0.875、总 tokens 下降约 16.6%（统计不显著，CI 跨 0）。

## 4. 效率：逐任务 token 消耗、平均轮次、工具调用

下表为各 cell 对照→优化的留出配对均值（完整逐任务明细与工具分布见附录及 `analysis/per_task.csv`）：

| 方法 | 数据集 | 种子 | 平均总 tokens c→t | 平均轮次 c→t | 平均工具调用 c→t |
|---|---|---|---:|---:|---:|
| gepa | v1 | weak | 235022→235022 | 12→12 | 11→11 |
| gepa | v1 | standard | 204281→204281 | 10.2→10.2 | 10.4→10.4 |
| gepa | v1 | strong | 202144→202144 | 9.67→9.67 | 9.5→9.5 |
| gepa | expanded | weak | 92693→92693 | 6.5→6.5 | 5.5→5.5 |
| gepa | expanded | standard | 78257→78257 | 5.5→5.5 | 5.5→5.5 |
| gepa | expanded | strong | 94756→94756 | 6.38→6.38 | 6.38→6.38 |
| gepa | formulas | weak | 69767→69767 | 5.17→5.17 | 4.17→4.17 |
| gepa | formulas | standard | 73566→73566 | 5.17→5.17 | 5.17→5.17 |
| gepa | formulas | strong | 159751→159751 | 10.83→10.83 | 10.83→10.83 |
| skillopt | v1 | weak | 210928→210928 | 11.6→11.6 | 11.6→11.6 |
| skillopt | v1 | standard | 305823→305823 | 12.75→12.75 | 12→12 |
| skillopt | v1 | strong | 279388→279388 | 12→12 | 11.83→11.83 |
| skillopt | expanded | weak | 80857→80857 | 5.75→5.75 | 4.88→4.88 |
| skillopt | expanded | standard | 94665→78954 | 6.38→5.5 | 6.38→5.5 |
| skillopt | expanded | strong | 100704→100704 | 6.75→6.75 | 6.75→6.75 |
| skillopt | formulas | weak | 79856→79856 | 6.17→6.17 | 5.17→5.17 |
| skillopt | formulas | standard | 66186→66186 | 5→5 | 5.67→5.67 |
| skillopt | formulas | strong | 203922→203922 | 12.83→12.83 | 13.5→13.5 |

- **v1 子集**平均总 tokens/题约 20万–30.6万，平均轮次 9.7–12.8，工具调用 9.5–12；与 9B 类似为最高成本任务族，且 27B 输出 tokens 显著更高（单题常8k–49k），是 1200s 墙钟缺失的主因。
- **expanded** 平均总 tokens/题约 7.8万–10.1万，轮次 5.5–6.75，工具调用 4.9–6.75；`standard` SkillOpt 正效应 cell 的 token/轮次/工具均为下降方向（见摘要）。
- **derived** 平均总 tokens/题约 6.6万–20.4万，轮次 5–12.8，工具调用 5–13.5；强种子 strong 档输出约 2–3 倍于弱档。
- 除 `expanded/standard` 外，其余 cell 的 control 与 treatment 为同一候选，tokens/轮次/工具调用差异恒为 0（并非独立重复样本）。

## 5. 搜索/训练过程与优化器使用

- **GEPA：** 每 cell 2 轮；weak 三档 `gate_rejected`+`budget_exhausted`，standard/strong 六档 `invalid_or_duplicate` 两次；`accepted=0`、`candidate_count=1`、全部锁定 `c0`。总优化器调用 40 次（输入 49,544 / 输出 183,157，其中推理 133,920），搜索任务评估 78 次（输入 9,976,479 / 输出 785,764）。在给定 2 候选 / 10 次评估和 2 题验证面板下，训练门控打平或反射格式校验未通过使 GEPA 未选入候选。
- **SkillOpt：** 每 cell 3–4 个事件；仅 `expanded/standard` 接受 1 次改写（初始技能 2301→3645 字符，`candidate_count=2`），其余 8 cell 仅 `val_gate_rejected` / `slow_val_gate_rejected` / `no_op_or_duplicate` / `budget_exhausted`，保持初始技能。总优化器调用 51 次（输入 140,086 / 输出 123,333，其中推理 97,855），搜索任务评估 117 次（输入 12,547,330 / 输出 866,444）。
- **本地与优化器账本：** 全部 371 条任务记录输入 47,223,157 / 输出 2,957,213 tokens；DeepSeek 端点未返回 `usage.cost` 且 `cost_tracking: ignore_errors`，本地推理 `cost=0` 为占位，不能报告金额。

## 6. 基础设施错误、缺失评分与敏感性

- 371 条任务记录中 324 条完成、47 条错误（12.7%）；分组明细见附录表（20 组）。其中 v1 留出 14 条缺失（GEPA weak 4、standard 3、strong 2；SkillOpt weak 3、strong 2），13 条为 1200s 墙钟超时、1 条为 `Missing terminal CodeBuddy tool hook`。其余 33 条分布在 v1 搜索/训练/验证阶段（同因长输出墙钟超时）以及 1 条 `instructexcel-derived-formulas / SkillOpt strong` audit 钩子缺失（该 audit 仍以 1 个可测任务准入）。
- 所有 v1 留出缺失任务均已按“未评分取 0/1”的最坏/最好情形给出 Δ 效应界（见 3.1/3.2 表）；其余 non-v1 数据集留出评估完整（仅 derived strong SkillOpt audit 1 条错误，不影响其 6/6 留出评分）。
- 18 个 cell 审计均 `admitted=True`；全流程无 API 上下文窗口超限 / `ContextWindowExceededError`。缺失主要来自 27B 长推理输出与固定 1200s 墙钟的交互，而非上下文窗口或评分器故障；未把超时当作有效模型失败分数，报告中同时保留缺失界与已评分结果。

## 7. 限制与结论边界

1. **GEPA 零部署受预算/门控与反射格式限制**：2 候选 / 10 次任务评估、2 题验证面板使 weak 档常打平，standard/strong 档多次反射输出未通过 JSON/schema/槽位限制；结论仅说明该精简协议下未选入候选，不能外推为 GEPA 对 CodeBuddy 无效。
2. **唯一正向 SkillOpt cell 证据有限**：8 题面板、2 个不一致题对，McNemar 精确双侧 p=0.5，簇 bootstrap 区间 `[0, +62.5]` 较宽；需在独立工作簿簇更大面板上按相同协议复现。
3. **v1 留出覆盖不足**：14/48 个 v1 留出题缺失导致 v1 效应界较宽（如 ±50pp），且搜索/训练阶段也存在墙钟超时；v1 的 Δ=0 仅代表已评分的 4–8 题，不能当作完整 8 题无效应。缺失主要集中于 v1 的 `v1-40-43`、`v1-61-4`、`v1-98-21` 等长推理题（31–49k output tokens）。
4. **可比性**：本轮任务模型从 `qwen3.5-9b` 改为 `qwen3.8-27b`，绝对分数（expanded GEPA 75–87.5%、derived 100%）与 9B 不同；观察结果应与 9B 分开解读。并发调度因本机吞吐调整（non-v1 12、v1 搜索/训练 4、audit/eval 2），但不属于实验处理变量。
5. **成本**：本地端点无计费；DeepSeek usage 不返回 cost，报告仅提供 token 账本。

## 8. 产物与复现

- 运行产物：`results/codebuddy-context-opt-qwen38-27b-20261215/{gepa,skillopt}/<dataset>/<preset>/`
  - 协议/快照：`run_protocol.json`、`config_snapshot/{A,agent,subject,reflector,optimizer,environment}.yaml`、`split_manifest.json`
  - GEPA：`seed_42/A/search/{search_state.json,candidate_pool.json,locked_selection.json,locked_candidate.json,search_cost.json,reflection_cost.json}`、`seed_42/A/held_out/*.json`、`seed_42/paired_report.json`
  - SkillOpt：`seed_42/train/{training_state.json,locked_candidate.json,best_skill.md,checkpoints/*,search_cost.json}`、`seed_42/optimizer_cost.json`、`seed_42/held_out/*.json`、`seed_42/paired_report.json`
- 自动汇总：`results/codebuddy-context-opt-qwen38-27b-20261215/analysis/{analysis.json,cells_summary.csv,per_task.csv,report.md}`
- 配置：`configs/models/local_qwen38-27b-8000-safe.yaml`、`configs/agents/codebuddy_{gepa,skillopt}_qwen38-27b.yaml`、`configs/experiments/{gepa,skillopt}_codebuddy_qwen38-27b*.yaml`、`configs/models/remote_deepseek_flash_optimizer.yaml`、`configs/splits/codebuddy_opt_{v1,expanded,formulas}.json`
- 编排/分析与恢复工具：`scripts/run_codebuddy_context_optimization.py`（新增 `--audit-workers` / `--evaluate-workers` 按阶段限并发）、`scripts/analyze_codebuddy_context_optimization.py`、`scripts/recover_codebuddy_heldout.py`
- 复现命令（示意）：
  ```bash
  .venv/bin/python scripts/run_codebuddy_context_optimization.py \
    --root results/codebuddy-context-opt-qwen38-27b-20261215 \
    --model-tag qwen38-27b --cell-workers 2 --task-workers 2 \
    --audit-workers 1 --evaluate-workers 1
  .venv/bin/python scripts/analyze_codebuddy_context_optimization.py \
    --root results/codebuddy-context-opt-qwen38-27b-20261215 \
    --output results/codebuddy-context-opt-qwen38-27b-20261215/analysis
  ```
- 单元测试：`tests/unit/test_reward_only_datasets.py` 等 targeted 45 tests passed（与本轮 shared 代码一致）。

---

## 附录：自动汇总表与逐任务明细

本报告由 `scripts/analyze_codebuddy_context_optimization.py` 自动汇总实际运行产物。主指标为留出集二值 `reward`（严格通过），逐题配对比较 dose_0 对照与 dose_full 锁定候选；区间为按工作簿簇重采样的 95% paired bootstrap 区间，二值显著性为精确双侧 McNemar 检验。效率指标同时报告逐任务 token 消耗、平均轮次与实际工具调用。

### 实验条件与运行范围

| 数据集 | 训练/验证/测试题数 | 任务模型 | 优化模型 | 每任务预算 | 种子 |
|---|---:|---|---|---|---|
| spreadsheetbench-v1-subset | 18/10/8 | openai/qwen3.8-27b | openai/deepseek-flash | step=20, wall=1200s, cmd=120s | weak / standard / strong |
| instructexcel-workbook-atomic-expanded | 20/10/8 | openai/qwen3.8-27b | openai/deepseek-flash | step=20, wall=1200s, cmd=120s | weak / standard / strong |
| instructexcel-derived-formulas | 4/3/6 | openai/qwen3.8-27b | openai/deepseek-flash | step=20, wall=1200s, cmd=120s | weak / standard / strong |

实验配置：`configs/experiments/{gepa,skillopt}_codebuddy_*.yaml`（实际路径记录于各 cell `run_protocol.json`；示例模型档案 `configs/models/local_qwen38-27b-8000-safe.yaml`）；GEPA 仅运行 A 组（`timing_b_config: null`），B 组时机交互不在本轮范围；GEPA 搜索最多 2 候选 / 10 次任务评估（另加初始验证 2 题），SkillOpt 2 epoch × 1 step、训练批 4、反思小批 2 / 12 次任务评估预算；每任务 20 次模型调用、1200 秒墙钟，审计各 2 题；所有 cell 保留 `context_management`（含 observation truncation）与 `ssb-tools`。测试面板为冻结切分清单中的 8/8/6 题（按工作簿簇分层），同一数据集的所有方法/种子共用。v1 与 derived-formulas 为 reward-only 评分，v1 额外报告 verifier 的 `soft_restriction` 连续分；主显著性基于二值 reward。

### 基础设施错误与失败记录

| 方法 | 数据集 | 种子 | 阶段 | 题数 | 示例任务 | 原因 |
|---|---|---|---|---:|---|---|
| gepa | spreadsheetbench-v1-subset | standard | held_out | 3 | v1-40-43 | TimeExceeded during model request/retry |
| gepa | spreadsheetbench-v1-subset | standard | train | 4 | v1-62-3 | TimeExceeded during model request/retry |
| gepa | spreadsheetbench-v1-subset | standard | validation | 1 | v1-51-12 | TimeExceeded during model request/retry |
| gepa | spreadsheetbench-v1-subset | strong | held_out | 2 | v1-40-43 | TimeExceeded during model request/retry |
| gepa | spreadsheetbench-v1-subset | strong | train | 4 | v1-74-47 | TimeExceeded during model request/retry |
| gepa | spreadsheetbench-v1-subset | strong | validation | 1 | v1-51-12 | TimeExceeded during model request/retry |
| gepa | spreadsheetbench-v1-subset | weak | held_out | 3 | v1-40-43 | TimeExceeded during model request/retry |
| gepa | spreadsheetbench-v1-subset | weak | held_out | 1 | v1-70-3 | 缺失 CodeBuddy 工具结果钩子 |
| gepa | spreadsheetbench-v1-subset | weak | train | 4 | v1-23-28 | TimeExceeded during model request/retry |
| gepa | spreadsheetbench-v1-subset | weak | train | 1 | v1-62-3 | 缺失 CodeBuddy 工具结果钩子 |
| gepa | spreadsheetbench-v1-subset | weak | validation | 1 | v1-51-12 | TimeExceeded during model request/retry |
| skillopt | instructexcel-derived-formulas | strong | audit | 1 | ie-03472 | 缺失 CodeBuddy 工具结果钩子 |
| skillopt | spreadsheetbench-v1-subset | standard | train | 2 | v1-19-7 | TimeExceeded during model request/retry |
| skillopt | spreadsheetbench-v1-subset | standard | validation | 3 | v1-51-12 | TimeExceeded during model request/retry |
| skillopt | spreadsheetbench-v1-subset | strong | held_out | 2 | v1-61-4 | TimeExceeded during model request/retry |
| skillopt | spreadsheetbench-v1-subset | strong | train | 2 | v1-19-7 | TimeExceeded during model request/retry |
| skillopt | spreadsheetbench-v1-subset | strong | validation | 4 | v1-51-12 | TimeExceeded during model request/retry |
| skillopt | spreadsheetbench-v1-subset | weak | held_out | 3 | v1-40-43 | TimeExceeded during model request/retry |
| skillopt | spreadsheetbench-v1-subset | weak | train | 2 | v1-19-7 | TimeExceeded during model request/retry |
| skillopt | spreadsheetbench-v1-subset | weak | validation | 3 | v1-51-12 | TimeExceeded during model request/retry |

### spreadsheetbench-v1-subset

| 方法 | 种子 | 审计基线 | 测试题 | 已评分 c/t | 配对 | 配对对照 | 配对优化 | Δ (pp) | 95% CI | 胜/负/平 | McNemar p | 配对 tokens c→t | 配对轮次 c→t | 配对工具 c→t |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|
| gepa | weak | 0/2 | 8 | 4/4 | 4 | 50.0% | 50.0% | 0.00pp | [0.0, 0.0] | 0/0/4 | 1.000 | 235022→235022 | 12→12 | 11→11 |
| gepa | standard | 0/2 | 8 | 5/5 | 5 | 60.0% | 60.0% | 0.00pp | [0.0, 0.0] | 0/0/5 | 1.000 | 204281→204281 | 10.2→10.2 | 10.4→10.4 |
| gepa | strong | 0/2 | 8 | 6/6 | 6 | 66.7% | 66.7% | 0.00pp | [0.0, 0.0] | 0/0/6 | 1.000 | 202144→202144 | 9.7→9.7 | 9.5→9.5 |
| skillopt | weak | 0/2 | 8 | 5/5 | 5 | 60.0% | 60.0% | 0.00pp | [0.0, 0.0] | 0/0/5 | 1.000 | 210928→210928 | 11.6→11.6 | 11.6→11.6 |
| skillopt | standard | 0/2 | 8 | 8/8 | 8 | 62.5% | 62.5% | 0.00pp | [0.0, 0.0] | 0/0/8 | 1.000 | 305823→305823 | 12.8→12.8 | 12→12 |
| skillopt | strong | 0/2 | 8 | 6/6 | 6 | 50.0% | 50.0% | 0.00pp | [0.0, 0.0] | 0/0/6 | 1.000 | 279388→279388 | 12→12 | 11.8→11.8 |

**gepa 跨种子汇总**：6 题、15 个种子-题配对，Δ = 0.00pp（簇 bootstrap 95% CI [0.0, 0.0]，McNemar p=1.000）；种子效应范围 0.00pp 至 0.00pp；token 配对均值差 0。

**skillopt 跨种子汇总**：8 题、19 个种子-题配对，Δ = 0.00pp（簇 bootstrap 95% CI [0.0, 0.0]，McNemar p=1.000）；种子效应范围 0.00pp 至 0.00pp；token 配对均值差 0。

**搜索/训练诊断**

| 方法 | 种子 | 轮次/事件 | 状态分布 | 接受/候选 | 优化器调用 | 优化器 tokens (in/out) | 初始/最终文本字符 | 锁定候选 | 文本已变 |
|---|---|---:|---|---:|---:|---:|---|---|---|
| gepa | weak | 2 | {"gate_rejected": 1, "budget_exhausted": 1} | 0/1 | 1 | 967/1216 | 333/333 | d6da15932c66 | no |
| gepa | standard | 2 | {"invalid_or_duplicate": 2} | 0/1 | 6 | 4817/15269 | 2433/2433 | d118f794c590 | no |
| gepa | strong | 2 | {"invalid_or_duplicate": 2} | 0/1 | 6 | 5220/34253 | 4140/4140 | 04836382b141 | no |
| skillopt | weak | 3 | {"val_gate_rejected": 1, "slow_val_gate_rejected": 1, "budget_exhausted": 1} | 0/1 | 4 | 8312/10873 | 607/607 | debfe6820f97 | no |
| skillopt | standard | 3 | {"val_gate_rejected": 1, "slow_val_gate_rejected": 1, "budget_exhausted": 1} | 0/1 | 4 | 11394/14017 | 2412/2412 | 8449f85de474 | no |
| skillopt | strong | 3 | {"val_gate_rejected": 1, "slow_val_gate_rejected": 1, "budget_exhausted": 1} | 0/1 | 4 | 13415/15203 | 4553/4553 | db9163e333d9 | no |

**连续指标（对照 → 优化，百分点）**

| 方法 | 种子 | 指标 | 对照 | 优化 | Δ (pp) | 95% CI | 正/负/平 | 符号检验 p |
|---|---|---|---:|---:|---:|---|---:|---:|
| gepa | weak | soft_restriction | 0.833 | 0.833 | 0.00 | [0.00, 0.00] | 0/0/4 | 1.000 |
| gepa | standard | soft_restriction | 0.867 | 0.867 | 0.00 | [0.00, 0.00] | 0/0/5 | 1.000 |
| gepa | strong | soft_restriction | 0.889 | 0.889 | 0.00 | [0.00, 0.00] | 0/0/6 | 1.000 |
| skillopt | weak | soft_restriction | 0.867 | 0.867 | 0.00 | [0.00, 0.00] | 0/0/5 | 1.000 |
| skillopt | standard | soft_restriction | 0.875 | 0.875 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| skillopt | strong | soft_restriction | 0.722 | 0.722 | 0.00 | [0.00, 0.00] | 0/0/6 | 1.000 |

**效率配对差（优化 − 对照；区间为簇 bootstrap 95% CI）**

| 方法 | 种子 | 总 tokens Δ [CI] p | 轮次 Δ [CI] p | 工具调用 Δ [CI] p |
|---|---|---|---|---|
| gepa | weak | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| gepa | standard | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| gepa | strong | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| skillopt | weak | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| skillopt | standard | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| skillopt | strong | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |

**工具调用分布（实际执行）**

| 方法 | 种子 | 对照 | 优化 |
|---|---|---|---|
| gepa | weak | `{"Bash": 37, "Write": 4, "view_xlsx": 3}` | `{"Bash": 37, "Write": 4, "view_xlsx": 3}` |
| gepa | standard | `{"Bash": 29, "Edit": 3, "Read": 2, "Write": 1, "submit": 5, "view_xlsx": 12}` | `{"Bash": 29, "Edit": 3, "Read": 2, "Write": 1, "submit": 5, "view_xlsx": 12}` |
| gepa | strong | `{"Bash": 31, "Write": 3, "submit": 6, "view_xlsx": 17}` | `{"Bash": 31, "Write": 3, "submit": 6, "view_xlsx": 17}` |
| skillopt | weak | `{"Bash": 34, "Edit": 4, "Read": 1, "Write": 5, "view_xlsx": 14}` | `{"Bash": 34, "Edit": 4, "Read": 1, "Write": 5, "view_xlsx": 14}` |
| skillopt | standard | `{"Bash": 58, "Edit": 2, "Write": 7, "submit": 6, "view_xlsx": 23}` | `{"Bash": 58, "Edit": 2, "Write": 7, "submit": 6, "view_xlsx": 23}` |
| skillopt | strong | `{"Bash": 44, "Edit": 2, "Write": 4, "submit": 5, "view_xlsx": 16}` | `{"Bash": 44, "Edit": 2, "Write": 4, "submit": 5, "view_xlsx": 16}` |

**缺失评分敏感性与基础设施错误**

| 方法 | 种子 | 对照/优化已评分 | 缺失评分的效应界 (pp) | 对照交付 | 优化交付 | 对照结果类别 | 优化结果类别 |
|---|---|---|---|---|---|---|---|
| gepa | weak | 4/4 | -50.0 至 50.0 | `{"delivered": 4, "unknown": 4}` | `{"delivered": 4, "unknown": 4}` | `{"infrastructure_missing": 4, "strict_pass": 2, "wrong_result": 2}` | `{"infrastructure_missing": 4, "strict_pass": 2, "wrong_result": 2}` |
| gepa | standard | 5/5 | -37.5 至 37.5 | `{"delivered": 5, "unknown": 3}` | `{"delivered": 5, "unknown": 3}` | `{"infrastructure_missing": 3, "strict_pass": 3, "wrong_result": 2}` | `{"infrastructure_missing": 3, "strict_pass": 3, "wrong_result": 2}` |
| gepa | strong | 6/6 | -25.0 至 25.0 | `{"delivered": 6, "unknown": 2}` | `{"delivered": 6, "unknown": 2}` | `{"infrastructure_missing": 2, "strict_pass": 4, "wrong_result": 2}` | `{"infrastructure_missing": 2, "strict_pass": 4, "wrong_result": 2}` |
| skillopt | weak | 5/5 | -37.5 至 37.5 | `{"delivered": 5, "unknown": 3}` | `{"delivered": 5, "unknown": 3}` | `{"unknown": 8}` | `{"unknown": 8}` |
| skillopt | standard | 8/8 | 0.0 至 0.0 | `{"delivered": 8}` | `{"delivered": 8}` | `{"unknown": 8}` | `{"unknown": 8}` |
| skillopt | strong | 6/6 | -25.0 至 25.0 | `{"delivered": 6, "unknown": 2}` | `{"delivered": 6, "unknown": 2}` | `{"unknown": 8}` | `{"unknown": 8}` |

**逐任务指标（对照 → 优化）**

| 方法 | 种子 | 任务 | 类别 | 通过 0→full | soft 0→full | 输入 tokens 0→full | 输出 tokens 0→full | 总 tokens 0→full | 轮次 0→full | 工具调用 0→full |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| gepa | weak | v1-17-35 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 224669→224669 | 8926→8926 | 233595→233595 | 13→13 | 12→12 |
| gepa | weak | v1-40-43 | Sheet-Level Manipulation | –→– | –→– | 271861→271861 | 30120→30120 | 301981→301981 | 14→14 | 12→12 |
| gepa | weak | v1-53-12 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 80985→80985 | 2685→2685 | 83670→83670 | 6→6 | 5→5 |
| gepa | weak | v1-61-4 | Sheet-Level Manipulation | –→– | –→– | 113838→113838 | 33066→33066 | 146904→146904 | 8→8 | 4→4 |
| gepa | weak | v1-66-1 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 164752→164752 | 8510→8510 | 173262→173262 | 10→10 | 9→9 |
| gepa | weak | v1-69-17 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 423212→423212 | 26348→26348 | 449560→449560 | 19→19 | 18→18 |
| gepa | weak | v1-70-3 | Sheet-Level Manipulation | –→– | –→– | 331419→331419 | 17315→17315 | 348734→348734 | 15→15 | 14→14 |
| gepa | weak | v1-98-21 | Sheet-Level Manipulation | –→– | –→– | 98394→98394 | 41162→41162 | 139556→139556 | 7→7 | 3→3 |
| gepa | standard | v1-17-35 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 147908→147908 | 8941→8941 | 156849→156849 | 8→8 | 9→9 |
| gepa | standard | v1-40-43 | Sheet-Level Manipulation | –→– | –→– | 278395→278395 | 28930→28930 | 307325→307325 | 12→12 | 11→11 |
| gepa | standard | v1-53-12 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 97150→97150 | 2285→2285 | 99435→99435 | 7→7 | 7→7 |
| gepa | standard | v1-61-4 | Sheet-Level Manipulation | –→– | –→– | 110251→110251 | 35798→35798 | 146049→146049 | 7→7 | 5→5 |
| gepa | standard | v1-66-1 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 136743→136743 | 4578→4578 | 141321→141321 | 9→9 | 9→9 |
| gepa | standard | v1-69-17 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 268277→268277 | 16094→16094 | 284371→284371 | 12→12 | 12→12 |
| gepa | standard | v1-70-3 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 325637→325637 | 13790→13790 | 339427→339427 | 15→15 | 15→15 |
| gepa | standard | v1-98-21 | Sheet-Level Manipulation | –→– | –→– | 98988→98988 | 41097→41097 | 140085→140085 | 7→7 | 2→2 |
| gepa | strong | v1-17-35 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 140580→140580 | 6975→6975 | 147555→147555 | 8→8 | 8→8 |
| gepa | strong | v1-40-43 | Sheet-Level Manipulation | –→– | –→– | 303552→303552 | 37508→37508 | 341060→341060 | 11→11 | 8→8 |
| gepa | strong | v1-53-12 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 115150→115150 | 2702→2702 | 117852→117852 | 8→8 | 8→8 |
| gepa | strong | v1-61-4 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 353969→353969 | 34071→34071 | 388040→388040 | 13→13 | 12→12 |
| gepa | strong | v1-66-1 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 89779→89779 | 3843→3843 | 93622→93622 | 6→6 | 6→6 |
| gepa | strong | v1-69-17 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 304332→304332 | 13305→13305 | 317637→317637 | 15→15 | 15→15 |
| gepa | strong | v1-70-3 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 138807→138807 | 9354→9354 | 148161→148161 | 8→8 | 8→8 |
| gepa | strong | v1-98-21 | Sheet-Level Manipulation | –→– | –→– | 105667→105667 | 41123→41123 | 146790→146790 | 7→7 | 2→2 |
| skillopt | weak | v1-17-35 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 221356→221356 | 10680→10680 | 232036→232036 | 12→12 | 12→12 |
| skillopt | weak | v1-40-43 | Sheet-Level Manipulation | –→– | –→– | 473522→473522 | 39386→39386 | 512908→512908 | 18→18 | 17→17 |
| skillopt | weak | v1-53-12 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 108983→108983 | 2605→2605 | 111588→111588 | 8→8 | 8→8 |
| skillopt | weak | v1-61-4 | Sheet-Level Manipulation | –→– | –→– | 176256→176256 | 34752→34752 | 211008→211008 | 10→10 | 7→7 |
| skillopt | weak | v1-66-1 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 223538→223538 | 6710→6710 | 230248→230248 | 14→14 | 14→14 |
| skillopt | weak | v1-69-17 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 230659→230659 | 9671→9671 | 240330→240330 | 12→12 | 12→12 |
| skillopt | weak | v1-70-3 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 228574→228574 | 11862→11862 | 240436→240436 | 12→12 | 12→12 |
| skillopt | weak | v1-98-21 | Sheet-Level Manipulation | –→– | –→– | 114196→114196 | 49355→49355 | 163551→163551 | 8→8 | 3→3 |
| skillopt | standard | v1-17-35 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 143835→143835 | 7499→7499 | 151334→151334 | 8→8 | 9→9 |
| skillopt | standard | v1-40-43 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 587655→587655 | 37718→37718 | 625373→625373 | 20→20 | 19→19 |
| skillopt | standard | v1-53-12 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 133495→133495 | 3365→3365 | 136860→136860 | 9→9 | 9→9 |
| skillopt | standard | v1-61-4 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 290035→290035 | 39832→39832 | 329867→329867 | 14→14 | 11→11 |
| skillopt | standard | v1-66-1 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 113714→113714 | 2924→2924 | 116638→116638 | 8→8 | 8→8 |
| skillopt | standard | v1-69-17 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 606367→606367 | 32385→32385 | 638752→638752 | 20→20 | 20→20 |
| skillopt | standard | v1-70-3 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 169993→169993 | 8016→8016 | 178009→178009 | 10→10 | 10→10 |
| skillopt | standard | v1-98-21 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 236425→236425 | 33329→33329 | 269754→269754 | 13→13 | 10→10 |
| skillopt | strong | v1-17-35 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 227540→227540 | 10784→10784 | 238324→238324 | 10→10 | 10→10 |
| skillopt | strong | v1-40-43 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 510070→510070 | 34324→34324 | 544394→544394 | 20→20 | 19→19 |
| skillopt | strong | v1-53-12 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 103884→103884 | 2699→2699 | 106583→106583 | 7→7 | 7→7 |
| skillopt | strong | v1-61-4 | Sheet-Level Manipulation | –→– | –→– | 627116→627116 | 35384→35384 | 662500→662500 | 18→18 | 19→19 |
| skillopt | strong | v1-66-1 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 193304→193304 | 8817→8817 | 202121→202121 | 11→11 | 11→11 |
| skillopt | strong | v1-69-17 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 465979→465979 | 20385→20385 | 486364→486364 | 18→18 | 18→18 |
| skillopt | strong | v1-70-3 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 94140→94140 | 4401→4401 | 98541→98541 | 6→6 | 6→6 |
| skillopt | strong | v1-98-21 | Sheet-Level Manipulation | –→– | –→– | 125791→125791 | 49317→49317 | 175108→175108 | 8→8 | 2→2 |

### instructexcel-workbook-atomic-expanded

| 方法 | 种子 | 审计基线 | 测试题 | 已评分 c/t | 配对 | 配对对照 | 配对优化 | Δ (pp) | 95% CI | 胜/负/平 | McNemar p | 配对 tokens c→t | 配对轮次 c→t | 配对工具 c→t |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|
| gepa | weak | 2/2 | 8 | 8/8 | 8 | 75.0% | 75.0% | 0.00pp | [0.0, 0.0] | 0/0/8 | 1.000 | 92693→92693 | 6.5→6.5 | 5.5→5.5 |
| gepa | standard | 2/2 | 8 | 8/8 | 8 | 87.5% | 87.5% | 0.00pp | [0.0, 0.0] | 0/0/8 | 1.000 | 78257→78257 | 5.5→5.5 | 5.5→5.5 |
| gepa | strong | 2/2 | 8 | 8/8 | 8 | 75.0% | 75.0% | 0.00pp | [0.0, 0.0] | 0/0/8 | 1.000 | 94756→94756 | 6.4→6.4 | 6.4→6.4 |
| skillopt | weak | 1/2 | 8 | 8/8 | 8 | 37.5% | 37.5% | 0.00pp | [0.0, 0.0] | 0/0/8 | 1.000 | 80857→80857 | 5.8→5.8 | 4.9→4.9 |
| skillopt | standard | 2/2 | 8 | 8/8 | 8 | 62.5% | 87.5% | 25.00pp | [0.0, 62.5] | 2/0/6 | 0.500 | 94665→78954 | 6.4→5.5 | 6.4→5.5 |
| skillopt | strong | 2/2 | 8 | 8/8 | 8 | 75.0% | 75.0% | 0.00pp | [0.0, 0.0] | 0/0/8 | 1.000 | 100704→100704 | 6.8→6.8 | 6.8→6.8 |

**gepa 跨种子汇总**：8 题、24 个种子-题配对，Δ = 0.00pp（簇 bootstrap 95% CI [0.0, 0.0]，McNemar p=1.000）；种子效应范围 0.00pp 至 0.00pp；token 配对均值差 0。

**skillopt 跨种子汇总**：8 题、24 个种子-题配对，Δ = 8.33pp（簇 bootstrap 95% CI [0.0, 20.8]，McNemar p=0.500）；种子效应范围 0.00pp 至 25.00pp；token 配对均值差 -5237。

**搜索/训练诊断**

| 方法 | 种子 | 轮次/事件 | 状态分布 | 接受/候选 | 优化器调用 | 优化器 tokens (in/out) | 初始/最终文本字符 | 锁定候选 | 文本已变 |
|---|---|---:|---|---:|---:|---:|---|---|---|
| gepa | weak | 2 | {"gate_rejected": 1, "budget_exhausted": 1} | 0/1 | 1 | 1092/230 | 259/259 | 0ae4c5c80286 | no |
| gepa | standard | 2 | {"invalid_or_duplicate": 2} | 0/1 | 6 | 7121/24484 | 2168/2168 | 680b1d6f3417 | no |
| gepa | strong | 2 | {"invalid_or_duplicate": 2} | 0/1 | 6 | 10959/52931 | 4868/4868 | 37aacdbd6e56 | no |
| skillopt | weak | 3 | {"val_gate_rejected": 1, "slow_val_gate_rejected": 1, "budget_exhausted": 1} | 0/1 | 7 | 10003/19700 | 526/526 | 3ff61a8052e5 | no |
| skillopt | standard | 3 | {"accepted": 1, "slow_val_gate_rejected": 1, "budget_exhausted": 1} | 1/2 | 6 | 14030/10423 | 2301/3645 | 1ce9923246f0 | yes |
| skillopt | strong | 3 | {"val_gate_rejected": 1, "slow_val_gate_rejected": 1, "budget_exhausted": 1} | 0/1 | 6 | 21242/19508 | 4322/4322 | 60d2be9ffd5c | no |

**连续指标（对照 → 优化，百分点）**

| 方法 | 种子 | 指标 | 对照 | 优化 | Δ (pp) | 95% CI | 正/负/平 | 符号检验 p |
|---|---|---|---:|---:|---:|---|---:|---:|
| gepa | weak | modification_accuracy | 1.000 | 1.000 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| gepa | weak | regression_accuracy | 1.000 | 1.000 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| gepa | standard | modification_accuracy | 0.979 | 0.979 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| gepa | standard | regression_accuracy | 1.000 | 1.000 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| gepa | strong | modification_accuracy | 1.000 | 1.000 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| gepa | strong | regression_accuracy | 0.998 | 0.998 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| skillopt | weak | modification_accuracy | 0.979 | 0.979 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| skillopt | weak | regression_accuracy | 1.000 | 1.000 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| skillopt | standard | modification_accuracy | 1.000 | 1.000 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| skillopt | standard | regression_accuracy | 1.000 | 1.000 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| skillopt | strong | modification_accuracy | 1.000 | 1.000 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| skillopt | strong | regression_accuracy | 1.000 | 1.000 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |

**效率配对差（优化 − 对照；区间为簇 bootstrap 95% CI）**

| 方法 | 种子 | 总 tokens Δ [CI] p | 轮次 Δ [CI] p | 工具调用 Δ [CI] p |
|---|---|---|---|---|
| gepa | weak | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| gepa | standard | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| gepa | strong | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| skillopt | weak | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| skillopt | standard | -15711 [-43772.1, 3836.5] p=0.161 | -0.9 [-2.0, 0.0] p=0.088 | -0.9 [-2.0, 0.0] p=0.088 |
| skillopt | strong | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |

**工具调用分布（实际执行）**

| 方法 | 种子 | 对照 | 优化 |
|---|---|---|---|
| gepa | weak | `{"Bash": 34, "view_xlsx": 10}` | `{"Bash": 34, "view_xlsx": 10}` |
| gepa | standard | `{"Bash": 20, "submit": 8, "view_xlsx": 16}` | `{"Bash": 20, "submit": 8, "view_xlsx": 16}` |
| gepa | strong | `{"Bash": 26, "submit": 8, "view_xlsx": 17}` | `{"Bash": 26, "submit": 8, "view_xlsx": 17}` |
| skillopt | weak | `{"Bash": 29, "view_xlsx": 10}` | `{"Bash": 29, "view_xlsx": 10}` |
| skillopt | standard | `{"Bash": 26, "submit": 8, "view_xlsx": 17}` | `{"Bash": 19, "submit": 8, "view_xlsx": 17}` |
| skillopt | strong | `{"Bash": 29, "Write": 1, "submit": 8, "view_xlsx": 16}` | `{"Bash": 29, "Write": 1, "submit": 8, "view_xlsx": 16}` |

**缺失评分敏感性与基础设施错误**

| 方法 | 种子 | 对照/优化已评分 | 缺失评分的效应界 (pp) | 对照交付 | 优化交付 | 对照结果类别 | 优化结果类别 |
|---|---|---|---|---|---|---|---|
| gepa | weak | 8/8 | 0.0 至 0.0 | `{"delivered": 8}` | `{"delivered": 8}` | `{"strict_pass": 6, "wrong_result": 2}` | `{"strict_pass": 6, "wrong_result": 2}` |
| gepa | standard | 8/8 | 0.0 至 0.0 | `{"delivered": 8}` | `{"delivered": 8}` | `{"strict_pass": 7, "wrong_result": 1}` | `{"strict_pass": 7, "wrong_result": 1}` |
| gepa | strong | 8/8 | 0.0 至 0.0 | `{"delivered": 8}` | `{"delivered": 8}` | `{"strict_pass": 6, "wrong_result": 2}` | `{"strict_pass": 6, "wrong_result": 2}` |
| skillopt | weak | 8/8 | 0.0 至 0.0 | `{"delivered": 8}` | `{"delivered": 8}` | `{"unknown": 8}` | `{"unknown": 8}` |
| skillopt | standard | 8/8 | 25.0 至 25.0 | `{"delivered": 8}` | `{"delivered": 8}` | `{"unknown": 8}` | `{"unknown": 8}` |
| skillopt | strong | 8/8 | 0.0 至 0.0 | `{"delivered": 8}` | `{"delivered": 8}` | `{"unknown": 8}` | `{"unknown": 8}` |

**逐任务指标（对照 → 优化）**

| 方法 | 种子 | 任务 | 类别 | 通过 0→full | soft 0→full | 输入 tokens 0→full | 输出 tokens 0→full | 总 tokens 0→full | 轮次 0→full | 工具调用 0→full |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| gepa | weak | ie-00080 | wrapText | 1→1 | –→– | 135923→135923 | 2691→2691 | 138614→138614 | 10→10 | 9→9 |
| gepa | weak | ie-00376 | percent | 0→0 | –→– | 95024→95024 | 4459→4459 | 99483→99483 | 6→6 | 5→5 |
| gepa | weak | ie-00734 | wrapText | 1→1 | –→– | 62159→62159 | 741→741 | 62900→62900 | 5→5 | 4→4 |
| gepa | weak | ie-04280 | u | 1→1 | –→– | 80983→80983 | 1563→1563 | 82546→82546 | 6→6 | 5→5 |
| gepa | weak | ie-06229 | bold | 1→1 | –→– | 63940→63940 | 668→668 | 64608→64608 | 5→5 | 4→4 |
| gepa | weak | ie-06314 | bold | 1→1 | –→– | 65747→65747 | 1332→1332 | 67079→67079 | 5→5 | 4→4 |
| gepa | weak | ie-07414 | italic | 1→1 | –→– | 110336→110336 | 1056→1056 | 111392→111392 | 7→7 | 6→6 |
| gepa | weak | ie-07470 | bold | 0→0 | –→– | 113709→113709 | 1210→1210 | 114919→114919 | 8→8 | 7→7 |
| gepa | standard | ie-00080 | wrapText | 0→0 | –→– | 77737→77737 | 1198→1198 | 78935→78935 | 6→6 | 6→6 |
| gepa | standard | ie-00376 | percent | 1→1 | –→– | 91150→91150 | 1858→1858 | 93008→93008 | 6→6 | 6→6 |
| gepa | standard | ie-00734 | wrapText | 1→1 | –→– | 64861→64861 | 804→804 | 65665→65665 | 5→5 | 5→5 |
| gepa | standard | ie-04280 | u | 1→1 | –→– | 81403→81403 | 958→958 | 82361→82361 | 6→6 | 6→6 |
| gepa | standard | ie-06229 | bold | 1→1 | –→– | 79469→79469 | 973→973 | 80442→80442 | 6→6 | 6→6 |
| gepa | standard | ie-06314 | bold | 1→1 | –→– | 79293→79293 | 1055→1055 | 80348→80348 | 6→6 | 6→6 |
| gepa | standard | ie-07414 | italic | 1→1 | –→– | 85341→85341 | 593→593 | 85934→85934 | 5→5 | 5→5 |
| gepa | standard | ie-07470 | bold | 1→1 | –→– | 58687→58687 | 678→678 | 59365→59365 | 4→4 | 4→4 |
| gepa | strong | ie-00080 | wrapText | 0→0 | –→– | 96639→96639 | 1391→1391 | 98030→98030 | 7→7 | 7→7 |
| gepa | strong | ie-00376 | percent | 1→1 | –→– | 113540→113540 | 4284→4284 | 117824→117824 | 7→7 | 7→7 |
| gepa | strong | ie-00734 | wrapText | 1→1 | –→– | 84855→84855 | 1257→1257 | 86112→86112 | 6→6 | 6→6 |
| gepa | strong | ie-04280 | u | 0→0 | –→– | 124019→124019 | 3782→3782 | 127801→127801 | 8→8 | 8→8 |
| gepa | strong | ie-06229 | bold | 1→1 | –→– | 84572→84572 | 1288→1288 | 85860→85860 | 6→6 | 6→6 |
| gepa | strong | ie-06314 | bold | 1→1 | –→– | 69087→69087 | 697→697 | 69784→69784 | 5→5 | 5→5 |
| gepa | strong | ie-07414 | italic | 1→1 | –→– | 82034→82034 | 1128→1128 | 83162→83162 | 6→6 | 6→6 |
| gepa | strong | ie-07470 | bold | 1→1 | –→– | 88286→88286 | 1186→1186 | 89472→89472 | 6→6 | 6→6 |
| skillopt | weak | ie-00080 | wrapText | 0→0 | –→– | 50312→50312 | 981→981 | 51293→51293 | 4→4 | 3→3 |
| skillopt | weak | ie-00376 | percent | 0→0 | –→– | 120903→120903 | 7700→7700 | 128603→128603 | 7→7 | 6→6 |
| skillopt | weak | ie-00734 | wrapText | 1→1 | –→– | 50311→50311 | 682→682 | 50993→50993 | 4→4 | 3→3 |
| skillopt | weak | ie-04280 | u | 0→0 | –→– | 91252→91252 | 1381→1381 | 92633→92633 | 7→7 | 6→6 |
| skillopt | weak | ie-06229 | bold | 1→1 | –→– | 64175→64175 | 553→553 | 64728→64728 | 5→5 | 4→4 |
| skillopt | weak | ie-06314 | bold | 0→0 | –→– | 78208→78208 | 1495→1495 | 79703→79703 | 6→6 | 5→5 |
| skillopt | weak | ie-07414 | italic | 1→1 | –→– | 101536→101536 | 1170→1170 | 102706→102706 | 8→8 | 7→7 |
| skillopt | weak | ie-07470 | bold | 0→0 | –→– | 75512→75512 | 684→684 | 76196→76196 | 5→5 | 5→5 |
| skillopt | standard | ie-00080 | wrapText | 0→0 | –→– | 78479→80650 | 919→1023 | 79398→81673 | 6→6 | 6→6 |
| skillopt | standard | ie-00376 | percent | 1→1 | –→– | 173687→80280 | 10457→2840 | 184144→83120 | 9→5 | 9→5 |
| skillopt | standard | ie-00734 | wrapText | 1→1 | –→– | 65673→67309 | 566→544 | 66239→67853 | 5→5 | 5→5 |
| skillopt | standard | ie-04280 | u | 1→1 | –→– | 78846→99665 | 752→1567 | 79598→101232 | 6→7 | 6→7 |
| skillopt | standard | ie-06229 | bold | 1→1 | –→– | 93311→67096 | 957→601 | 94268→67697 | 7→5 | 7→5 |
| skillopt | standard | ie-06314 | bold | 0→1 | –→– | 80786→68763 | 1139→620 | 81925→69383 | 6→5 | 6→5 |
| skillopt | standard | ie-07414 | italic | 1→1 | –→– | 78777→80223 | 1330→898 | 80107→81121 | 6→6 | 6→6 |
| skillopt | standard | ie-07470 | bold | 0→1 | –→– | 90775→78877 | 863→673 | 91638→79550 | 6→5 | 6→5 |
| skillopt | strong | ie-00080 | wrapText | 1→1 | –→– | 98438→98438 | 1752→1752 | 100190→100190 | 7→7 | 7→7 |
| skillopt | strong | ie-00376 | percent | 1→1 | –→– | 130382→130382 | 4022→4022 | 134404→134404 | 8→8 | 8→8 |
| skillopt | strong | ie-00734 | wrapText | 1→1 | –→– | 99143→99143 | 1403→1403 | 100546→100546 | 7→7 | 7→7 |
| skillopt | strong | ie-04280 | u | 1→1 | –→– | 85210→85210 | 825→825 | 86035→86035 | 6→6 | 6→6 |
| skillopt | strong | ie-06229 | bold | 0→0 | –→– | 86786→86786 | 1320→1320 | 88106→88106 | 6→6 | 6→6 |
| skillopt | strong | ie-06314 | bold | 1→1 | –→– | 85410→85410 | 1199→1199 | 86609→86609 | 6→6 | 6→6 |
| skillopt | strong | ie-07414 | italic | 1→1 | –→– | 129371→129371 | 2242→2242 | 131613→131613 | 9→9 | 9→9 |
| skillopt | strong | ie-07470 | bold | 0→0 | –→– | 77157→77157 | 973→973 | 78130→78130 | 5→5 | 5→5 |

### instructexcel-derived-formulas

| 方法 | 种子 | 审计基线 | 测试题 | 已评分 c/t | 配对 | 配对对照 | 配对优化 | Δ (pp) | 95% CI | 胜/负/平 | McNemar p | 配对 tokens c→t | 配对轮次 c→t | 配对工具 c→t |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|
| gepa | weak | 2/2 | 6 | 6/6 | 6 | 100.0% | 100.0% | 0.00pp | [0.0, 0.0] | 0/0/6 | 1.000 | 69767→69767 | 5.2→5.2 | 4.2→4.2 |
| gepa | standard | 2/2 | 6 | 6/6 | 6 | 100.0% | 100.0% | 0.00pp | [0.0, 0.0] | 0/0/6 | 1.000 | 73566→73566 | 5.2→5.2 | 5.2→5.2 |
| gepa | strong | 2/2 | 6 | 6/6 | 6 | 100.0% | 100.0% | 0.00pp | [0.0, 0.0] | 0/0/6 | 1.000 | 159751→159751 | 10.8→10.8 | 10.8→10.8 |
| skillopt | weak | 2/2 | 6 | 6/6 | 6 | 100.0% | 100.0% | 0.00pp | [0.0, 0.0] | 0/0/6 | 1.000 | 79856→79856 | 6.2→6.2 | 5.2→5.2 |
| skillopt | standard | 2/2 | 6 | 6/6 | 6 | 100.0% | 100.0% | 0.00pp | [0.0, 0.0] | 0/0/6 | 1.000 | 66186→66186 | 5→5 | 5.7→5.7 |
| skillopt | strong | 1/2 | 6 | 6/6 | 6 | 83.3% | 83.3% | 0.00pp | [0.0, 0.0] | 0/0/6 | 1.000 | 203922→203922 | 12.8→12.8 | 13.5→13.5 |

**gepa 跨种子汇总**：6 题、18 个种子-题配对，Δ = 0.00pp（簇 bootstrap 95% CI [0.0, 0.0]，McNemar p=1.000）；种子效应范围 0.00pp 至 0.00pp；token 配对均值差 0。

**skillopt 跨种子汇总**：6 题、18 个种子-题配对，Δ = 0.00pp（簇 bootstrap 95% CI [0.0, 0.0]，McNemar p=1.000）；种子效应范围 0.00pp 至 0.00pp；token 配对均值差 0。

**搜索/训练诊断**

| 方法 | 种子 | 轮次/事件 | 状态分布 | 接受/候选 | 优化器调用 | 优化器 tokens (in/out) | 初始/最终文本字符 | 锁定候选 | 文本已变 |
|---|---|---:|---|---:|---:|---:|---|---|---|
| gepa | weak | 2 | {"gate_rejected": 1, "budget_exhausted": 1} | 0/1 | 2 | 1898/1252 | 259/259 | 0ae4c5c80286 | no |
| gepa | standard | 2 | {"invalid_or_duplicate": 2} | 0/1 | 6 | 6956/28844 | 2168/2168 | 680b1d6f3417 | no |
| gepa | strong | 2 | {"invalid_or_duplicate": 2} | 0/1 | 6 | 10514/24678 | 4868/4868 | 37aacdbd6e56 | no |
| skillopt | weak | 4 | {"val_gate_rejected": 1, "slow_val_gate_rejected": 2, "no_op_or_duplicate": 1} | 0/1 | 6 | 9552/8505 | 526/526 | 3ff61a8052e5 | no |
| skillopt | standard | 4 | {"val_gate_rejected": 1, "slow_val_gate_rejected": 2, "no_op_or_duplicate": 1} | 0/1 | 7 | 16356/9724 | 2301/2301 | 135cdf737482 | no |
| skillopt | strong | 4 | {"val_gate_rejected": 2, "slow_val_gate_rejected": 2} | 0/1 | 7 | 35782/15380 | 4322/4322 | 60d2be9ffd5c | no |

**效率配对差（优化 − 对照；区间为簇 bootstrap 95% CI）**

| 方法 | 种子 | 总 tokens Δ [CI] p | 轮次 Δ [CI] p | 工具调用 Δ [CI] p |
|---|---|---|---|---|
| gepa | weak | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| gepa | standard | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| gepa | strong | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| skillopt | weak | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| skillopt | standard | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| skillopt | strong | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |

**工具调用分布（实际执行）**

| 方法 | 种子 | 对照 | 优化 |
|---|---|---|---|
| gepa | weak | `{"Bash": 12, "view_xlsx": 13}` | `{"Bash": 12, "view_xlsx": 13}` |
| gepa | standard | `{"Bash": 12, "submit": 6, "view_xlsx": 13}` | `{"Bash": 12, "submit": 6, "view_xlsx": 13}` |
| gepa | strong | `{"Bash": 37, "submit": 6, "view_xlsx": 22}` | `{"Bash": 37, "submit": 6, "view_xlsx": 22}` |
| skillopt | weak | `{"Bash": 19, "view_xlsx": 12}` | `{"Bash": 19, "view_xlsx": 12}` |
| skillopt | standard | `{"Bash": 12, "submit": 6, "view_xlsx": 16}` | `{"Bash": 12, "submit": 6, "view_xlsx": 16}` |
| skillopt | strong | `{"Bash": 57, "submit": 6, "view_xlsx": 18}` | `{"Bash": 57, "submit": 6, "view_xlsx": 18}` |

**缺失评分敏感性与基础设施错误**

| 方法 | 种子 | 对照/优化已评分 | 缺失评分的效应界 (pp) | 对照交付 | 优化交付 | 对照结果类别 | 优化结果类别 |
|---|---|---|---|---|---|---|---|
| gepa | weak | 6/6 | 0.0 至 0.0 | `{"delivered": 6}` | `{"delivered": 6}` | `{"strict_pass": 6}` | `{"strict_pass": 6}` |
| gepa | standard | 6/6 | 0.0 至 0.0 | `{"delivered": 6}` | `{"delivered": 6}` | `{"strict_pass": 6}` | `{"strict_pass": 6}` |
| gepa | strong | 6/6 | 0.0 至 0.0 | `{"delivered": 6}` | `{"delivered": 6}` | `{"strict_pass": 6}` | `{"strict_pass": 6}` |
| skillopt | weak | 6/6 | 0.0 至 0.0 | `{"delivered": 6}` | `{"delivered": 6}` | `{"unknown": 6}` | `{"unknown": 6}` |
| skillopt | standard | 6/6 | 0.0 至 0.0 | `{"delivered": 6}` | `{"delivered": 6}` | `{"unknown": 6}` | `{"unknown": 6}` |
| skillopt | strong | 6/6 | 0.0 至 0.0 | `{"delivered": 6}` | `{"delivered": 6}` | `{"unknown": 6}` | `{"unknown": 6}` |

**逐任务指标（对照 → 优化）**

| 方法 | 种子 | 任务 | 类别 | 通过 0→full | soft 0→full | 输入 tokens 0→full | 输出 tokens 0→full | 总 tokens 0→full | 轮次 0→full | 工具调用 0→full |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| gepa | weak | ie-01570 | formula | 1→1 | –→– | 75270→75270 | 572→572 | 75842→75842 | 5→5 | 4→4 |
| gepa | weak | ie-01571 | formula | 1→1 | –→– | 75132→75132 | 664→664 | 75796→75796 | 6→6 | 5→5 |
| gepa | weak | ie-01572 | formula | 1→1 | –→– | 75703→75703 | 579→579 | 76282→76282 | 5→5 | 4→4 |
| gepa | weak | ie-01573 | formula | 1→1 | –→– | 76367→76367 | 722→722 | 77089→77089 | 6→6 | 5→5 |
| gepa | weak | ie-04005 | formula | 1→1 | –→– | 49569→49569 | 597→597 | 50166→50166 | 4→4 | 3→3 |
| gepa | weak | ie-04008 | formula | 1→1 | –→– | 62830→62830 | 597→597 | 63427→63427 | 5→5 | 4→4 |
| gepa | standard | ie-01570 | formula | 1→1 | –→– | 78102→78102 | 824→824 | 78926→78926 | 6→6 | 6→6 |
| gepa | standard | ie-01571 | formula | 1→1 | –→– | 77021→77021 | 569→569 | 77590→77590 | 5→5 | 5→5 |
| gepa | standard | ie-01572 | formula | 1→1 | –→– | 77070→77070 | 573→573 | 77643→77643 | 5→5 | 5→5 |
| gepa | standard | ie-01573 | formula | 1→1 | –→– | 77166→77166 | 603→603 | 77769→77769 | 5→5 | 5→5 |
| gepa | standard | ie-04005 | formula | 1→1 | –→– | 63853→63853 | 543→543 | 64396→64396 | 5→5 | 5→5 |
| gepa | standard | ie-04008 | formula | 1→1 | –→– | 64458→64458 | 612→612 | 65070→65070 | 5→5 | 5→5 |
| gepa | strong | ie-01570 | formula | 1→1 | –→– | 175345→175345 | 2735→2735 | 178080→178080 | 12→12 | 12→12 |
| gepa | strong | ie-01571 | formula | 1→1 | –→– | 142367→142367 | 1884→1884 | 144251→144251 | 10→10 | 10→10 |
| gepa | strong | ie-01572 | formula | 1→1 | –→– | 179286→179286 | 3987→3987 | 183273→183273 | 12→12 | 12→12 |
| gepa | strong | ie-01573 | formula | 1→1 | –→– | 175207→175207 | 2915→2915 | 178122→178122 | 12→12 | 12→12 |
| gepa | strong | ie-04005 | formula | 1→1 | –→– | 159418→159418 | 2899→2899 | 162317→162317 | 11→11 | 11→11 |
| gepa | strong | ie-04008 | formula | 1→1 | –→– | 111202→111202 | 1263→1263 | 112465→112465 | 8→8 | 8→8 |
| skillopt | weak | ie-01570 | formula | 1→1 | –→– | 91118→91118 | 913→913 | 92031→92031 | 7→7 | 6→6 |
| skillopt | weak | ie-01571 | formula | 1→1 | –→– | 88757→88757 | 703→703 | 89460→89460 | 7→7 | 6→6 |
| skillopt | weak | ie-01572 | formula | 1→1 | –→– | 90761→90761 | 795→795 | 91556→91556 | 7→7 | 6→6 |
| skillopt | weak | ie-01573 | formula | 1→1 | –→– | 103700→103700 | 1130→1130 | 104830→104830 | 8→8 | 7→7 |
| skillopt | weak | ie-04005 | formula | 1→1 | –→– | 49941→49941 | 627→627 | 50568→50568 | 4→4 | 3→3 |
| skillopt | weak | ie-04008 | formula | 1→1 | –→– | 50022→50022 | 669→669 | 50691→50691 | 4→4 | 3→3 |
| skillopt | standard | ie-01570 | formula | 1→1 | –→– | 65525→65525 | 623→623 | 66148→66148 | 5→5 | 6→6 |
| skillopt | standard | ie-01571 | formula | 1→1 | –→– | 65837→65837 | 662→662 | 66499→66499 | 5→5 | 6→6 |
| skillopt | standard | ie-01572 | formula | 1→1 | –→– | 66269→66269 | 686→686 | 66955→66955 | 5→5 | 6→6 |
| skillopt | standard | ie-01573 | formula | 1→1 | –→– | 65210→65210 | 635→635 | 65845→65845 | 5→5 | 6→6 |
| skillopt | standard | ie-04005 | formula | 1→1 | –→– | 64945→64945 | 534→534 | 65479→65479 | 5→5 | 5→5 |
| skillopt | standard | ie-04008 | formula | 1→1 | –→– | 65640→65640 | 551→551 | 66191→66191 | 5→5 | 5→5 |
| skillopt | strong | ie-01570 | formula | 1→1 | –→– | 152209→152209 | 3345→3345 | 155554→155554 | 10→10 | 11→11 |
| skillopt | strong | ie-01571 | formula | 1→1 | –→– | 266375→266375 | 14036→14036 | 280411→280411 | 17→17 | 17→17 |
| skillopt | strong | ie-01572 | formula | 1→1 | –→– | 197010→197010 | 4176→4176 | 201186→201186 | 13→13 | 14→14 |
| skillopt | strong | ie-01573 | formula | 0→0 | –→– | 234412→234412 | 6933→6933 | 241345→241345 | 14→14 | 16→16 |
| skillopt | strong | ie-04005 | formula | 1→1 | –→– | 160260→160260 | 2219→2219 | 162479→162479 | 11→11 | 11→11 |
| skillopt | strong | ie-04008 | formula | 1→1 | –→– | 179216→179216 | 3339→3339 | 182555→182555 | 12→12 | 12→12 |
