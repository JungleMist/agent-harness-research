# CodeBuddy Harness 上下文优化实验分析报告

**日期** 2026-12-14 / 12-15 · **任务模型** 本地 `qwen3.5-9b`（`127.0.0.1:8001`）· **优化模型** DeepSeek API `deepseek-flash`（DeepSeek-V4.1-Flash）· **Harness** CodeBuddy Code 2.109.3

本报告汇总 18 个实验 cell（2 种上下文优化方法 × 3 个数据集 × 3 档初始种子），包含基本指标、配对差异显著性、逐任务 token 消耗、平均轮次、工具调用与搜索/训练诊断。机器可读结果与逐任务明细位于 `results/codebuddy-context-opt-20261214/analysis/`（`analysis.json`、`cells_summary.csv`、`per_task.csv`、`report.md`）。

## 1. 结论摘要

1. **GEPA 在 9 个 cell 中均未部署改写文本。** 所有 cell 的锁定候选保持初始 `c0`，留出测试面板二值 `reward` 配对差均为 **0.00pp**（95% 簇 bootstrap CI `[0.0, 0.0]`，精确 McNemar p=1.000；全部题持平）。搜索失败记录：多数轮次为反射输出未通过 JSON/schema/槽位长度校验（`invalid_or_duplicate`），或训练小批门控未严格胜过父代（`gate_rejected`），或预算耗尽；`instructexcel-derived-formulas / weak` 有 1 个候选进入候选池，但验证集与 `c0` 全为 0 分打平，按“更短且更早”规则仍锁定 `c0`。
2. **SkillOpt 在 9 个 cell 中有 5 个 cell 产生并通过验证门控的文本改写**（v1 standard；expanded weak、standard；derived weak、strong）。其中仅 **instructexcel-workbook-atomic-expanded / standard** 在留出面板上出现正向二值差异：对照 **2/8（25.0%）→ 优化 5/8（62.5%）**，**Δ = +37.50pp**（簇 bootstrap 95% CI `[+12.5, +75.0]`，3 胜 0 负 5 平）。由于仅有 3 个不一致题对，精确双侧 McNemar **p = 0.250**，在当前样本量下只能视为方向性证据，不能判定统计显著。
3. **其余 SkillOpt cell 未观察到二值收益。** v1 三档均保持 1/8（12.5%）通过，Δ=0；expanded weak（改写已部署）在 5 个完整配对题上对照/优化均为 40.0%，另 3 题优化组因基础设施故障缺失，最坏效应界为 `[0.0, +37.5pp]`；expanded strong 与 derived standard/strong（baseline 已 6/6=100%）Δ=0；derived weak（改写已部署）完整配对 5 题均为 40.0%，1 题缺失，最坏效应界 `[0.0, +16.7pp]`。
4. **效率指标。** 每个 cell 的逐任务 token、平均轮次、工具调用见第 4 节与附录完整表格；全部任务记录合计 412 条，输入 51,864,940 tokens、输出 867,180 tokens。v1 面板任务最昂贵（平均约 208k–336k tokens/题、12–18.5 轮），expanded 约 64k–100k tokens/题、4.6–7 轮，derived 约 59k–137k tokens/题、4.2–9.5 轮。expanded standard 的 SkillOpt 正向 cell 平均总 tokens +9,312/题（+12.5%，95% CI `[-1,382, +20,434]`，bootstrap p=0.094），输出 tokens +237/题（CI `[+108, +349]`，p=0.0004），平均轮次 +0.5（CI `[-0.4, +1.4]`，p=0.329）、工具调用 +0.875（CI `[-0.1, +2.0]`，p=0.137）。
5. **搜索/训练用量。** GEPA：33 次 DeepSeek 反思调用（输入 60,984 / 输出 138,591 tokens，其中推理 89,356），搜索任务评估 85 次（输入 11,057,470 / 输出 209,893）。SkillOpt：55 次优化器调用（输入 142,111 / 输出 122,409，推理 96,724），搜索任务评估 123 次（输入 13,583,988 / 输出 214,794）。`usage.cost` 未由端点返回且 `cost_tracking: ignore_errors`，因此不报告金额；本地推理 `cost=0` 为占位，不代表免费推理。
6. **基础设施错误。** 一次重试后仍有 7 条非完成任务记录（共 412 条，1.7%）：4 条 held-out（SkillOpt expanded weak 3 题、derived weak 1 题，均为 CodeBuddy CLI stdout 混入非 JSON 行 `可能正确编码: gbk` 导致 worker 退出码 1），2 条 train（GEPA derived weak 1 题 Broken pipe；SkillOpt expanded weak 1 题同上），1 条 validation（SkillOpt expanded weak 同上）。所有 18 个 cell 审计准入通过；全流程无 API 上下文超限 / `ContextWindowExceededError`。

## 2. 实验条件与运行范围

| 项目 | 设定 |
|---|---|
| 任务模型 | 本地 vLLM `openai/qwen3.5-9b`，端口 8001，`max_input_tokens=232000`、`max_output_tokens=8192`（`configs/models/local_qwen35-9b-256k-safe.yaml`，和 256,000 服务窗口留头寸） |
| 优化模型 | DeepSeek API `openai/deepseek-flash`（实际 id `deepseek-flash`，DeepSeek-V4.1-Flash），`configs/models/remote_deepseek_flash_optimizer.yaml`；thinking 未显式关闭，端点默认开启；`max_output_tokens=16384` |
| Harness | CodeBuddy Code 2.109.3；`configs/agents/codebuddy_{gepa,skillopt}_qwen9b.yaml`：每任务 20 次模型调用上限、1200s 墙钟、120s 单命令超时；常驻 `context_management`（`last_n_observations=3`、compaction trigger_ratio 0.8、observation_truncation 4096 tokens / head_ratio 0.6 / preserve_error_context）与 `ssb-tools` |
| GEPA 配置 | `configs/experiments/gepa_codebuddy_qwen9b*.yaml`；仅 A 组（`timing_b_config: null`）；搜索 `max_candidates=2`、`max_eval_calls=10`、minibatch=4、`val_eval_limit=2`、`audit_tasks=2`；目标函数为 `[reward]`（reward-only 数据集）或 `[reward, mean(modification_accuracy, regression_accuracy)]` |
| SkillOpt 配置 | `configs/experiments/skillopt_codebuddy_qwen9b*.yaml`；2 epoch × 1 step、训练批 4、反思小批 2、`max_eval_calls=12`、`val_eval_limit=2`、`audit_tasks=2`；Rejected-Edit Buffer、Slow Update、Meta-Skill 开启 |
| 数据集与切分 | `spreadsheetbench-v1-subset`：train 18 / val 10 / test 面板 8（8 簇）；`instructexcel-workbook-atomic-expanded`：20 / 10 / 8（8 簇）；`instructexcel-derived-formulas`：4 / 3 / 6（2 簇）。冻结清单 `configs/splits/codebuddy_opt_{v1,expanded,formulas}.json`，沿用原训练/验证划分与 35/20/45 比例，测试面板为原测试集按工作簿簇分层的 8/8/6 题，同一数据集下所有方法/种子共用 |
| 初始种子 | weak / standard / strong；GEPA 与 SkillOpt 各三档。v1 使用适配 `solve.py` 任务契约的 `gepa_swe_v1_*` / `skillopt_swe_v1_*` 模板（保持相同槽位/技能字符预算与三档强度）；其余数据集使用既有工作簿五槽 / 技能种子 |
| 对照与处理 | dose_0（各 cell 初始种子）对 dose_full（验证集选出的锁定候选）；由于 GEPA 全部锁定 c0、SkillOpt 未改写 cell 的 dose_half=dose_full=c0，多数 cell 的对照与处理为同一候选（差异恒为 0） |

**与历史配置的差异（影响横向比较）：** 本轮为在本地 9B 单端点上完成 18 个 cell，使用冻结的 8/8/6 测试评估面板、每任务 20 步上限、GEPA 单 A 组与精简搜索/训练预算；并新增了 reward-only 数据集支持和启用 observation truncation。上述协议固定于所有 arm，但不与历史 45% 全测试集 / 64–128 预算 / 100 步的运行直接可比。v1 与 derived-formulas 的 verifier 只输出二值 `reward`（v1 另含 `soft_restriction` 等字段），因此 `reward_only` 搜索键已启用，连续指标中对 derived 无额外报告值。

## 3. 主要结果与显著性

### 3.1 GEPA（9 cells）

| 数据集 | 种子 | 审计基线 | 测试 | 配对 | 对照/优化通过 | Δ (pp) | 95% CI | 胜/负/平 | McNemar p |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| spreadsheetbench-v1-subset | weak | 0/2 | 8 | 8 | 0.0% / 0.0% | 0.00 | [0.0, 0.0] | 0/0/8 | 1.000 |
| spreadsheetbench-v1-subset | standard | 0/2 | 8 | 8 | 12.5% / 12.5% | 0.00 | [0.0, 0.0] | 0/0/8 | 1.000 |
| spreadsheetbench-v1-subset | strong | 0/2 | 8 | 8 | 12.5% / 12.5% | 0.00 | [0.0, 0.0] | 0/0/8 | 1.000 |
| instructexcel-workbook-atomic-expanded | weak | 0/2 | 8 | 8 | 25.0% / 25.0% | 0.00 | [0.0, 0.0] | 0/0/8 | 1.000 |
| instructexcel-workbook-atomic-expanded | standard | 0/2 | 8 | 8 | 25.0% / 25.0% | 0.00 | [0.0, 0.0] | 0/0/8 | 1.000 |
| instructexcel-workbook-atomic-expanded | strong | 0/2 | 8 | 8 | 12.5% / 12.5% | 0.00 | [0.0, 0.0] | 0/0/8 | 1.000 |
| instructexcel-derived-formulas | weak | 0/2 | 6 | 6 | 33.3% / 33.3% | 0.00 | [0.0, 0.0] | 0/0/6 | 1.000 |
| instructexcel-derived-formulas | standard | 2/2 | 6 | 6 | 100.0% / 100.0% | 0.00 | [0.0, 0.0] | 0/0/6 | 1.000 |
| instructexcel-derived-formulas | strong | 2/2 | 6 | 6 | 100.0% / 100.0% | 0.00 | [0.0, 0.0] | 0/0/6 | 1.000 |

所有 cell 文本未改变（初始/最终字符数相同），配对 Δ 恒为 0；连续指标（expanded 的 modification/regression accuracy，v1 的 soft_restriction）同样全部配对差为 0（CI `[0,0]`）。GEPA 搜索诊断见附录表：33 次优化器调用、85 次任务评估，仅 `derived weak` 接受 1 个候选但未在验证集胜过 `c0`，其余均为 `gate_rejected` / `invalid_or_duplicate` / `budget_exhausted`。

### 3.2 SkillOpt（9 cells）

| 数据集 | 种子 | 审计基线 | 测试 | 已评分 c/t | 配对 | 配对对照/优化 | Δ (pp) | 95% CI | 胜/负/平 | McNemar p | 缺失效应界 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| spreadsheetbench-v1-subset | weak | 0/2 | 8 | 8/8 | 8 | 12.5% / 12.5% | 0.00 | [0.0, 0.0] | 0/0/8 | 1.000 | [0.0, 0.0] |
| spreadsheetbench-v1-subset | standard | 0/2 | 8 | 8/8 | 8 | 12.5% / 12.5% | 0.00 | [0.0, 0.0] | 0/0/8 | 1.000 | [0.0, 0.0] |
| spreadsheetbench-v1-subset | strong | 0/2 | 8 | 8/8 | 8 | 12.5% / 12.5% | 0.00 | [0.0, 0.0] | 0/0/8 | 1.000 | [0.0, 0.0] |
| instructexcel-workbook-atomic-expanded | weak | 0/2 | 8 | 8/5 | 5 | 40.0% / 40.0% | 0.00 | [0.0, 0.0] | 0/0/5 | 1.000 | [0.0, +37.5] |
| instructexcel-workbook-atomic-expanded | standard | 0/2 | 8 | 8/8 | 8 | 25.0% / 62.5% | **+37.50** | **[+12.5, +75.0]** | 3/0/5 | 0.250 | [37.5, 37.5] |
| instructexcel-workbook-atomic-expanded | strong | 0/2 | 8 | 8/8 | 8 | 25.0% / 25.0% | 0.00 | [0.0, 0.0] | 0/0/8 | 1.000 | [0.0, 0.0] |
| instructexcel-derived-formulas | weak | 0/2 | 6 | 6/5 | 5 | 40.0% / 40.0% | 0.00 | [0.0, 0.0] | 0/0/5 | 1.000 | [0.0, +16.7] |
| instructexcel-derived-formulas | standard | 2/2 | 6 | 6/6 | 6 | 100.0% / 100.0% | 0.00 | [0.0, 0.0] | 0/0/6 | 1.000 | [0.0, 0.0] |
| instructexcel-derived-formulas | strong | 2/2 | 6 | 6/6 | 6 | 100.0% / 100.0% | 0.00 | [0.0, 0.0] | 0/0/6 | 1.000 | [0.0, 0.0] |

- **Significance note:** 唯一正向 cell 的 McΜemar 精确双侧 p=0.25（3 个不一致对，最小可能 p 值为 0.25），bootstrap 区间下界 +12.5pp；因此结论是“方向性正效应、样本不足”。其余 cell 的点估计为 0，95% CI 退化（许多 cell 锁定候选与对照完全相同，实际是同一批结果复用而非独立重复）。
- **Continuous/secondary:** expanded 的 modification/regression accuracy 在所有 cell 的配对差均为 0（包括 standard 正效应 cell，说明其提升来自严格通过的二值变化而连续均值保持约 97.9%/100%）；v1 standard 的 soft_restriction 从 0.208 降至 0.167（Δ −4.17pp，CI `[-12.50, 0.00]`，1 题下降 0.67→0.33，其余持平），二值无变化；v1 其余与 derived 无连续变化。
- **跨种子汇总：** GEPA 三个数据集均 Δ=0.00pp、CI `[0,0]`、p=1。SkillOpt：v1 Δ=0.00pp `[0,0]` p=1；expanded 种子-题配对 Δ=+14.29pp `[0.0, +28.6]` p=0.25，按题先对种子取均值 Δ=+16.67pp `[0.0, +33.3]`；derived Δ=0.00pp `[0,0]` p=1。详见附录与 `analysis.json.pooled`。

## 4. 效率：逐任务 token 消耗、平均轮次、工具调用

每个 cell 的完整配对均值（对照 → 优化）见附录主表；逐任务输入/输出/总 tokens、轮次、工具调用见附录逐任务表与 `results/codebuddy-context-opt-20261214/analysis/per_task.csv`。要点：

| 数据集/方法（典型） | 平均总 tokens/题 对照→优化 | 平均轮次 对照→优化 | 平均工具调用 对照→优化 |
|---|---:|---:|---:|
| v1 GEPA weak/standard/strong | 228,689→同；208,003→同；336,084→同 | 12.4→同；13.0→同；18.5→同 | 12.1→同；13.0→同；18.6→同 |
| v1 SkillOpt weak/standard/strong | 252,040→同；240,016→234,256；243,966→同 | 15.4→同；14.0→13.8；14.0→同 | 14.9→同；14.1→13.9；13.9→同 |
| expanded GEPA weak/standard/strong | 63,646→同；99,852→同；94,954→同 | 4.6→同；7.0→同；6.6→同 | 3.6→同；7.0→同；6.8→同 |
| expanded SkillOpt standard（唯一正向 cell） | 74,386→83,698（Δ +9,312，p=0.094） | 5.0→5.5（p=0.329） | 4.1→5.0（p=0.137） |
| derived GEPA weak/standard/strong | 59,166→同；85,730→同；136,542→同 | 4.2→同；6.2→同；9.5→同 | 3.2→同；6.2→同；9.7→同 |
| derived SkillOpt weak/strong | 67,084→114,035；78,288→79,375 | 4.5→6.8；5.0→5.2 | 3.5→5.8；5.0→5.2 |

- 工具调用分布在附录表逐 cell 给出（例如 expanded standard SkillOpt：对照 `Bash 18 / submit 1 / view_xlsx 14` → 优化 `Bash 21 / submit 4 / view_xlsx 15`；v1 standard SkillOpt 对照 `view_xlsx 39, Bash 49` → 优化 `view_xlsx 54, Bash 36`）。
- 高 token/高轮次集中在 v1：部分任务达到 20 次调用上限（如 v1 weak GEPA 17–20 轮、单题 290k–457k tokens），说明 9B 在该任务族存在长循环/超步数截断；observation truncation 已启用但 20 步内仍累积较大上下文。derived standard/strong 的 100% 基线导致指标饱和，token 差异仅反映提示文本长度/轮次波动，不构成能力差异。
- v1 SkillOpt standard 虽部署了改写，但平均总 tokens 变化为 −5,760/题（CI `[-59,936, +34,561]`，p=0.894），轮次/工具调用 −0.2（p=0.99），不显著；其唯一 soft_restriction 变化为负面趋势。
- SkillOpt expanded standard 的 token 增量中输出 tokens 增约 32%（CI 不跨 0），表明改写扩大了模型输出与工具轮次；因为样本仅 8 题、3 个不一致胜负，效率与通过率证据都需要更大样本复核。

## 5. 搜索/训练过程与优化器使用

- **GEPA：** 9 cells 共 2 轮/ cell 左右；`weak v1`/`expanded weak` 等 `gate_rejected`（训练小批奖励/连续分打平或下降）后预算耗尽；`standard/strong` 多处反射输出 `invalid_or_duplicate`（槽位超长或未返回指定 JSON 键），只有 `derived weak` round 1 接受 `c1`（候选池 `c0+c1`），但验证集 `c0`/`c1` 均 0 分且同长度/优先级，锁定仍为 `c0`。总优化器调用 33 次 / 反思 tokens 60,984 in + 138,591 out（推理 89,356）；搜索任务评估 85 次，输入 11,057,470 / 输出 209,893 tokens。
- **SkillOpt：** 9 cells 各 3–4 个事件；5 个 cell 接受至少 1 个改写（v1 standard 2412→3076 字符；expanded weak 526→1088；expanded standard 2301→3387；derived weak 526→1810；derived strong 4322→5027 字符），其余保持初始技能。接受后 Slow Update/Meta-Skill 或第二轮门控均未再接受新技能，预算按 `max_eval_calls=12` 停止。总优化器调用 55 次，输入 142,111 / 输出 122,409 tokens（推理 96,724）；搜索任务评估 123 次，输入 13,583,988 / 输出 214,794 tokens。
- 本地任务总量：412 条记录、51,864,940 input / 867,180 output tokens；DeepSeek 仅返回 token usage、不返回 `usage.cost`，`cost_tracking: ignore_errors`，因此无金额记录；本地推理 `cost=0` 为占位。

## 6. 基础设施错误、缺失评分与重试

- 一次 held-out 基础设施错误重试（删除失败候选的评分与批次后重跑 evaluate）后：
  - GEPA derived weak：原 1 题 `Missing terminal CodeBuddy tool hook` 修复，6/6 完整评分；
  - SkillOpt expanded weak：原 3 题 `Invalid CodeBuddy stream JSON: '可能正确编码: gbk'` 重试后仍全部复现（3/8 缺优化评分），另有 1 条 train 与 1 条 validation 同因错误；
  - SkillOpt derived weak：原 2 题同因错误中 1 题修复，剩 1/6 缺优化评分；
  - GEPA derived weak 另有 1 条 train 任务 `Broken pipe`。
- 全部 412 条任务记录中 7 条未完成（1.7%），均列在报告“基础设施错误与失败记录”表；缺失评分的二值效应界已按未评分取 0/1 报告（expanded weak `[0.0, +37.5pp]`；derived weak `[0.0, +16.7pp]`；其余 cell 无缺失）。
- 18 个 cell 审计均 `admitted=True`（每 cell 2 题真实运行，canary 通过，暴露日志完整）；无 API 上下文窗口超限记录。

## 7. 限制与结论边界

1. **GEPA 零部署受预算与门控共同限制**：2 候选 / 10 次评估、2 题验证面板使训练门控容易打平，且 DeepSeek 在槽位长度 1200/3600 限制下产生多次格式拒绝；因此该结果不能外推为“GEPA 对 CodeBuddy 无效”，只能说明在该精简协议下未能选入候选。
2. **SkillOpt 唯一正向 cell 证据有限**：8 题面板、3 个不一致对，McNemar p=0.25，且 bootstrap 区间较宽；需在独立工作簿簇的更大面板上按相同协议复现，预先固定样本量与显著性门槛。
3. **缺失评分与并发基础设施错误**：SkillOpt weak 两个 cell 的 4 条 held-out 失败来自 CodeBuddy CLI 将非 JSON 文本 `可能正确编码: gbk` 写到 stdout，属于已记录的 harness/worker 兼容性故障（非模型分数）；已做一次重试并给出缺失效应界，但不能将未完成直接视作模型失败。建议后续修正 CodeBuddy worker 对非 JSON 行的容错或定位 CLI 触发条件后再扩大规模。
4. **测试面板与簇结构**：冻结测试面板按工作簿簇分层（8/8/6 题），derived formulas 的 6 题仅来自 2 个工作簿簇，簇 bootstrap 解释需谨慎；样本量远低于历史 28/56/297 题实验。
5. **可比性**：本轮启用了 observation truncation、20 步上限、精简搜索预算和 GEPA 单 A 组；绝对分数、轮次和 token 不应与历史 100 步 / 全测试集 / 旧预算结果直接比较。v1 的 weak/standard/strong 使用了适配 `solve.py` 的三档种子，而非原工作簿种子文本。
6. **成本**：本地端点无计费；DeepSeek usage 不返回 cost。报告仅提供 token 账本，不能推断金额。

## 8. 产物与复现

- 全量运行产物：`results/codebuddy-context-opt-20261214/{gepa,skillopt}/<dataset>/<preset>/`
  - 运行协议/快照：`run_protocol.json`、`config_snapshot/{A,agent,subject,reflector,optimizer,environment}.yaml`、`split_manifest.json`
  - GEPA：`seed_42/A/search/{search_state.json,candidate_pool.json,locked_selection.json,locked_candidate.json,search_cost.json,reflection_cost.json}`、`seed_42/A/held_out/*.json`、`seed_42/paired_report.json`
  - SkillOpt：`seed_42/train/{training_state.json,locked_selection.json,best_skill.md,checkpoints/*,search_cost.json}`、`seed_42/optimizer_cost.json`、`seed_42/held_out/*.json`、`seed_42/paired_report.json`
- 自动汇总：`results/codebuddy-context-opt-20261214/analysis/{analysis.json,cells_summary.csv,per_task.csv,report.md}`
- 编排与复现脚本：`scripts/run_codebuddy_context_optimization.py`、`scripts/analyze_codebuddy_context_optimization.py`；配置 `configs/experiments/{gepa,skillopt}_codebuddy_qwen9b*.yaml`、`configs/agents/codebuddy_{gepa,skillopt}_qwen9b.yaml`、`configs/models/remote_deepseek_flash_optimizer.yaml`、`configs/splits/codebuddy_opt_{v1,expanded,formulas}.json`、`configs/prompts/{gepa,skillopt}_swe_v1_{weak,standard,strong}.yaml`
- 单元测试：`tests/unit/test_reward_only_datasets.py`（v1 task_context、v1 种子预设映射、reward-only runner/配对分析）；既有 GEPA/SkillOpt/CodeBuddy 单测全部通过（`tests/unit` 中另有一个与本轮改动无关的既有 failure：`test_bash_only_control.py` 比较 `mini_swe.yaml` step 100 与 `spreadsheetbench_swe.yaml` step 50）。
- 复现命令（示意）：
  ```bash
  .venv/bin/python scripts/run_codebuddy_context_optimization.py \
    --root results/codebuddy-context-opt-20261214 --cell-workers 6 --task-workers 4
  .venv/bin/python scripts/analyze_codebuddy_context_optimization.py \
    --root results/codebuddy-context-opt-20261214 --output results/codebuddy-context-opt-20261214/analysis
  ```

---


## 附录：自动汇总表与逐任务明细

本报告由 `scripts/analyze_codebuddy_context_optimization.py` 自动汇总实际运行产物。主指标为留出集二值 `reward`（严格通过），逐题配对比较 dose_0 对照与 dose_full 锁定候选；区间为按工作簿簇重采样的 95% paired bootstrap 区间，二值显著性为精确双侧 McNemar 检验。效率指标同时报告逐任务 token 消耗、平均轮次与实际工具调用。

### 实验条件与运行范围

| 数据集 | 训练/验证/测试题数 | 任务模型 | 优化模型 | 每任务预算 | 种子 |
|---|---:|---|---|---|---|
| spreadsheetbench-v1-subset | 18/10/8 | openai/qwen3.5-9b | openai/deepseek-flash | step=20, wall=1200s, cmd=120s | weak / standard / strong |
| instructexcel-workbook-atomic-expanded | 20/10/8 | openai/qwen3.5-9b | openai/deepseek-flash | step=20, wall=1200s, cmd=120s | weak / standard / strong |
| instructexcel-derived-formulas | 4/3/6 | openai/qwen3.5-9b | openai/deepseek-flash | step=20, wall=1200s, cmd=120s | weak / standard / strong |

实验配置：`configs/experiments/{gepa,skillopt}_codebuddy_qwen9b*.yaml`；GEPA 仅运行 A 组（`timing_b_config: null`），B 组时机交互不在本轮范围；GEPA 搜索最多 2 候选 / 10 次任务评估（另加初始验证 2 题），SkillOpt 2 epoch × 1 step、训练批 4、反思小批 2 / 12 次任务评估预算；每任务 20 次模型调用、1200 秒墙钟，审计各 2 题；所有 cell 保留 `context_management`（含 observation truncation）与 `ssb-tools`。测试面板为冻结切分清单中的 8/8/6 题（按工作簿簇分层），同一数据集的所有方法/种子共用。v1 与 derived-formulas 为 reward-only 评分，v1 额外报告 verifier 的 `soft_restriction` 连续分；主显著性基于二值 reward。

### 基础设施错误与失败记录

| 方法 | 数据集 | 种子 | 阶段 | 题数 | 示例任务 | 原因 |
|---|---|---|---|---:|---|---|
| gepa | instructexcel-derived-formulas | weak | train | 1 | ie-00099 | Broken pipe |
| skillopt | instructexcel-derived-formulas | weak | held_out | 1 | ie-04008 | CodeBuddy CLI stdout 非 JSON 行（gbk 编码提示） |
| skillopt | instructexcel-workbook-atomic-expanded | weak | held_out | 3 | ie-06229 | CodeBuddy CLI stdout 非 JSON 行（gbk 编码提示） |
| skillopt | instructexcel-workbook-atomic-expanded | weak | train | 1 | ie-05198 | CodeBuddy CLI stdout 非 JSON 行（gbk 编码提示） |
| skillopt | instructexcel-workbook-atomic-expanded | weak | validation | 1 | ie-04153 | CodeBuddy CLI stdout 非 JSON 行（gbk 编码提示） |

### spreadsheetbench-v1-subset

| 方法 | 种子 | 审计基线 | 测试题 | 已评分 c/t | 配对 | 配对对照 | 配对优化 | Δ (pp) | 95% CI | 胜/负/平 | McNemar p | 配对 tokens c→t | 配对轮次 c→t | 配对工具 c→t |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|
| gepa | weak | 0/2 | 8 | 8/8 | 8 | 0.0% | 0.0% | 0.00pp | [0.0, 0.0] | 0/0/8 | 1.000 | 228689→228689 | 12.4→12.4 | 12.1→12.1 |
| gepa | standard | 0/2 | 8 | 8/8 | 8 | 12.5% | 12.5% | 0.00pp | [0.0, 0.0] | 0/0/8 | 1.000 | 208003→208003 | 13→13 | 13→13 |
| gepa | strong | 0/2 | 8 | 8/8 | 8 | 12.5% | 12.5% | 0.00pp | [0.0, 0.0] | 0/0/8 | 1.000 | 336084→336084 | 18.5→18.5 | 18.6→18.6 |
| skillopt | weak | 0/2 | 8 | 8/8 | 8 | 12.5% | 12.5% | 0.00pp | [0.0, 0.0] | 0/0/8 | 1.000 | 252040→252040 | 15.4→15.4 | 14.9→14.9 |
| skillopt | standard | 0/2 | 8 | 8/8 | 8 | 12.5% | 12.5% | 0.00pp | [0.0, 0.0] | 0/0/8 | 1.000 | 240016→234256 | 14→13.8 | 14.1→13.9 |
| skillopt | strong | 0/2 | 8 | 8/8 | 8 | 12.5% | 12.5% | 0.00pp | [0.0, 0.0] | 0/0/8 | 1.000 | 243966→243966 | 14→14 | 13.9→13.9 |

**gepa 跨种子汇总**：8 题、24 个种子-题配对，Δ = 0.00pp（簇 bootstrap 95% CI [0.0, 0.0]，McNemar p=1.000）；种子效应范围 0.00pp 至 0.00pp；token 配对均值差 0。

**skillopt 跨种子汇总**：8 题、24 个种子-题配对，Δ = 0.00pp（簇 bootstrap 95% CI [0.0, 0.0]，McNemar p=1.000）；种子效应范围 0.00pp 至 0.00pp；token 配对均值差 -1920。

**搜索/训练诊断**

| 方法 | 种子 | 轮次/事件 | 状态分布 | 接受/候选 | 优化器调用 | 优化器 tokens (in/out) | 初始/最终文本字符 | 锁定候选 | 文本已变 |
|---|---|---:|---|---:|---:|---:|---|---|---|
| gepa | weak | 2 | {"gate_rejected": 1, "budget_exhausted": 1} | 0/1 | 1 | 2089/685 | 333/333 | d6da15932c66 | no |
| gepa | standard | 2 | {"invalid_or_duplicate": 2} | 0/1 | 6 | 12833/37520 | 2433/2433 | d118f794c590 | no |
| gepa | strong | 2 | {"invalid_or_duplicate": 1, "budget_exhausted": 1} | 0/1 | 4 | 10954/20281 | 4140/4140 | 04836382b141 | no |
| skillopt | weak | 3 | {"val_gate_rejected": 1, "slow_val_gate_rejected": 1, "budget_exhausted": 1} | 0/1 | 5 | 10215/8556 | 607/607 | debfe6820f97 | no |
| skillopt | standard | 3 | {"accepted": 1, "slow_val_gate_rejected": 1, "budget_exhausted": 1} | 1/2 | 5 | 12905/14454 | 2412/3076 | 1683fa707b1e | yes |
| skillopt | strong | 3 | {"val_gate_rejected": 1, "slow_val_gate_rejected": 1, "budget_exhausted": 1} | 0/1 | 5 | 19685/9559 | 4553/4553 | db9163e333d9 | no |

**连续指标（对照 → 优化，百分点）**

| 方法 | 种子 | 指标 | 对照 | 优化 | Δ (pp) | 95% CI | 正/负/平 | 符号检验 p |
|---|---|---|---:|---:|---:|---|---:|---:|
| gepa | weak | soft_restriction | 0.083 | 0.083 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| gepa | standard | soft_restriction | 0.250 | 0.250 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| gepa | strong | soft_restriction | 0.125 | 0.125 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| skillopt | weak | soft_restriction | 0.208 | 0.208 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| skillopt | standard | soft_restriction | 0.208 | 0.167 | -4.17 | [-12.50, 0.00] | 0/1/7 | 1.000 |
| skillopt | strong | soft_restriction | 0.208 | 0.208 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |

**效率配对差（优化 − 对照；区间为簇 bootstrap 95% CI）**

| 方法 | 种子 | 总 tokens Δ [CI] p | 轮次 Δ [CI] p | 工具调用 Δ [CI] p |
|---|---|---|---|---|
| gepa | weak | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| gepa | standard | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| gepa | strong | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| skillopt | weak | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| skillopt | standard | -5759.9 [-59936.0, 34560.9] p=0.894 | -0.2 [-2.8, 1.5] p=0.990 | -0.2 [-2.8, 1.5] p=0.990 |
| skillopt | strong | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |

**工具调用分布（实际执行）**

| 方法 | 种子 | 对照 | 优化 |
|---|---|---|---|
| gepa | weak | `{"Bash": 49, "Edit": 15, "Read": 7, "Write": 9, "view_xlsx": 17}` | `{"Bash": 49, "Edit": 15, "Read": 7, "Write": 9, "view_xlsx": 17}` |
| gepa | standard | `{"Bash": 57, "Edit": 7, "Read": 3, "Write": 9, "submit": 5, "view_xlsx": 23}` | `{"Bash": 57, "Edit": 7, "Read": 3, "Write": 9, "submit": 5, "view_xlsx": 23}` |
| gepa | strong | `{"Bash": 99, "Read": 2, "Write": 14, "submit": 2, "view_xlsx": 32}` | `{"Bash": 99, "Read": 2, "Write": 14, "submit": 2, "view_xlsx": 32}` |
| skillopt | weak | `{"Bash": 75, "Edit": 12, "Read": 4, "Write": 9, "view_xlsx": 19}` | `{"Bash": 75, "Edit": 12, "Read": 4, "Write": 9, "view_xlsx": 19}` |
| skillopt | standard | `{"Bash": 49, "Edit": 8, "Read": 3, "Write": 10, "submit": 4, "view_xlsx": 39}` | `{"Bash": 36, "Edit": 2, "Grep": 1, "Read": 4, "Write": 10, "submit": 4, "view_xlsx": 54}` |
| skillopt | strong | `{"Bash": 60, "Edit": 2, "Read": 4, "Write": 15, "submit": 4, "view_xlsx": 26}` | `{"Bash": 60, "Edit": 2, "Read": 4, "Write": 15, "submit": 4, "view_xlsx": 26}` |

**缺失评分敏感性与基础设施错误**

| 方法 | 种子 | 对照/优化已评分 | 缺失评分的效应界 (pp) | 对照交付 | 优化交付 | 对照结果类别 | 优化结果类别 |
|---|---|---|---|---|---|---|---|
| gepa | weak | 8/8 | 0.0 至 0.0 | `{"delivered": 6, "missing": 2}` | `{"delivered": 6, "missing": 2}` | `{"missing_output": 2, "wrong_result": 6}` | `{"missing_output": 2, "wrong_result": 6}` |
| gepa | standard | 8/8 | 0.0 至 0.0 | `{"delivered": 7, "missing": 1}` | `{"delivered": 7, "missing": 1}` | `{"missing_output": 1, "strict_pass": 1, "wrong_result": 6}` | `{"missing_output": 1, "strict_pass": 1, "wrong_result": 6}` |
| gepa | strong | 8/8 | 0.0 至 0.0 | `{"delivered": 7, "missing": 1}` | `{"delivered": 7, "missing": 1}` | `{"missing_output": 1, "strict_pass": 1, "wrong_result": 6}` | `{"missing_output": 1, "strict_pass": 1, "wrong_result": 6}` |
| skillopt | weak | 8/8 | 0.0 至 0.0 | `{"delivered": 6, "missing": 2}` | `{"delivered": 6, "missing": 2}` | `{"unknown": 8}` | `{"unknown": 8}` |
| skillopt | standard | 8/8 | 0.0 至 0.0 | `{"delivered": 6, "missing": 2}` | `{"delivered": 7, "missing": 1}` | `{"unknown": 8}` | `{"unknown": 8}` |
| skillopt | strong | 8/8 | 0.0 至 0.0 | `{"delivered": 6, "missing": 2}` | `{"delivered": 6, "missing": 2}` | `{"unknown": 8}` | `{"unknown": 8}` |

**逐任务指标（对照 → 优化）**

| 方法 | 种子 | 任务 | 类别 | 通过 0→full | soft 0→full | 输入 tokens 0→full | 输出 tokens 0→full | 总 tokens 0→full | 轮次 0→full | 工具调用 0→full |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| gepa | weak | v1-17-35 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 420998→420998 | 3541→3541 | 424539→424539 | 17→17 | 17→17 |
| gepa | weak | v1-40-43 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 457325→457325 | 9649→9649 | 466974→466974 | 20→20 | 21→21 |
| gepa | weak | v1-53-12 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 290396→290396 | 3552→3552 | 293948→293948 | 20→20 | 20→20 |
| gepa | weak | v1-61-4 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 335635→335635 | 7195→7195 | 342830→342830 | 20→20 | 20→20 |
| gepa | weak | v1-66-1 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 65107→65107 | 1308→1308 | 66415→66415 | 5→5 | 4→4 |
| gepa | weak | v1-69-17 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 110357→110357 | 2588→2588 | 112945→112945 | 8→8 | 8→8 |
| gepa | weak | v1-70-3 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 77425→77425 | 1585→1585 | 79010→79010 | 6→6 | 5→5 |
| gepa | weak | v1-98-21 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 41606→41606 | 1246→1246 | 42852→42852 | 3→3 | 2→2 |
| gepa | standard | v1-17-35 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 337762→337762 | 5730→5730 | 343492→343492 | 20→20 | 20→20 |
| gepa | standard | v1-40-43 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 353828→353828 | 7265→7265 | 361093→361093 | 20→20 | 20→20 |
| gepa | standard | v1-53-12 | Sheet-Level Manipulation | 0→0 | 0.33→0.33 | 135473→135473 | 1897→1897 | 137370→137370 | 10→10 | 10→10 |
| gepa | standard | v1-61-4 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 331854→331854 | 7121→7121 | 338975→338975 | 20→20 | 20→20 |
| gepa | standard | v1-66-1 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 94517→94517 | 1631→1631 | 96148→96148 | 7→7 | 7→7 |
| gepa | standard | v1-69-17 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 155052→155052 | 2017→2017 | 157069→157069 | 11→11 | 11→11 |
| gepa | standard | v1-70-3 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 107056→107056 | 1650→1650 | 108706→108706 | 8→8 | 8→8 |
| gepa | standard | v1-98-21 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 118771→118771 | 2398→2398 | 121169→121169 | 8→8 | 8→8 |
| gepa | strong | v1-17-35 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 369794→369794 | 8696→8696 | 378490→378490 | 20→20 | 20→20 |
| gepa | strong | v1-40-43 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 451031→451031 | 12994→12994 | 464025→464025 | 20→20 | 20→20 |
| gepa | strong | v1-53-12 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 321235→321235 | 5119→5119 | 326354→326354 | 20→20 | 20→20 |
| gepa | strong | v1-61-4 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 382739→382739 | 7352→7352 | 390091→390091 | 20→20 | 21→21 |
| gepa | strong | v1-66-1 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 115269→115269 | 1756→1756 | 117025→117025 | 8→8 | 8→8 |
| gepa | strong | v1-69-17 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 347360→347360 | 5839→5839 | 353199→353199 | 20→20 | 20→20 |
| gepa | strong | v1-70-3 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 320138→320138 | 4767→4767 | 324905→324905 | 20→20 | 20→20 |
| gepa | strong | v1-98-21 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 329962→329962 | 4622→4622 | 334584→334584 | 20→20 | 20→20 |
| skillopt | weak | v1-17-35 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 302782→302782 | 4137→4137 | 306919→306919 | 20→20 | 20→20 |
| skillopt | weak | v1-40-43 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 391363→391363 | 9428→9428 | 400791→400791 | 20→20 | 20→20 |
| skillopt | weak | v1-53-12 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 197531→197531 | 3064→3064 | 200595→200595 | 14→14 | 13→13 |
| skillopt | weak | v1-61-4 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 316239→316239 | 3311→3311 | 319550→319550 | 20→20 | 20→20 |
| skillopt | weak | v1-66-1 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 65613→65613 | 1355→1355 | 66968→66968 | 5→5 | 4→4 |
| skillopt | weak | v1-69-17 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 353208→353208 | 6206→6206 | 359414→359414 | 20→20 | 20→20 |
| skillopt | weak | v1-70-3 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 153606→153606 | 2511→2511 | 156117→156117 | 11→11 | 10→10 |
| skillopt | weak | v1-98-21 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 202384→202384 | 3581→3581 | 205965→205965 | 13→13 | 12→12 |
| skillopt | standard | v1-17-35 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 334504→322983 | 6598→2327 | 341102→325310 | 20→20 | 20→20 |
| skillopt | standard | v1-40-43 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 393531→427338 | 2880→5712 | 396411→433050 | 20→20 | 20→20 |
| skillopt | standard | v1-53-12 | Sheet-Level Manipulation | 0→0 | 0.67→0.33 | 92765→93748 | 1124→1043 | 93889→94791 | 7→7 | 7→7 |
| skillopt | standard | v1-61-4 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 344331→342333 | 8116→6849 | 352447→349182 | 20→20 | 21→21 |
| skillopt | standard | v1-66-1 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 80727→81581 | 1325→1380 | 82052→82961 | 6→6 | 6→6 |
| skillopt | standard | v1-69-17 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 366041→192736 | 4877→2286 | 370918→195022 | 20→12 | 20→12 |
| skillopt | standard | v1-70-3 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 170178→245814 | 2775→3680 | 172953→249494 | 12→16 | 12→16 |
| skillopt | standard | v1-98-21 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 108130→141700 | 2228→2541 | 110358→144241 | 7→9 | 7→9 |
| skillopt | strong | v1-17-35 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 207693→207693 | 2112→2112 | 209805→209805 | 11→11 | 11→11 |
| skillopt | strong | v1-40-43 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 345344→345344 | 5465→5465 | 350809→350809 | 20→20 | 20→20 |
| skillopt | strong | v1-53-12 | Sheet-Level Manipulation | 0→0 | 0.67→0.67 | 179931→179931 | 2542→2542 | 182473→182473 | 12→12 | 12→12 |
| skillopt | strong | v1-61-4 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 368496→368496 | 8694→8694 | 377190→377190 | 20→20 | 20→20 |
| skillopt | strong | v1-66-1 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 116418→116418 | 2229→2229 | 118647→118647 | 8→8 | 8→8 |
| skillopt | strong | v1-69-17 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 354881→354881 | 4261→4261 | 359142→359142 | 20→20 | 20→20 |
| skillopt | strong | v1-70-3 | Sheet-Level Manipulation | 1→1 | 1.00→1.00 | 132946→132946 | 1832→1832 | 134778→134778 | 9→9 | 8→8 |
| skillopt | strong | v1-98-21 | Sheet-Level Manipulation | 0→0 | 0.00→0.00 | 215340→215340 | 3542→3542 | 218882→218882 | 12→12 | 12→12 |

### instructexcel-workbook-atomic-expanded

| 方法 | 种子 | 审计基线 | 测试题 | 已评分 c/t | 配对 | 配对对照 | 配对优化 | Δ (pp) | 95% CI | 胜/负/平 | McNemar p | 配对 tokens c→t | 配对轮次 c→t | 配对工具 c→t |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|
| gepa | weak | 0/2 | 8 | 8/8 | 8 | 25.0% | 25.0% | 0.00pp | [0.0, 0.0] | 0/0/8 | 1.000 | 63646→63646 | 4.6→4.6 | 3.6→3.6 |
| gepa | standard | 0/2 | 8 | 8/8 | 8 | 25.0% | 25.0% | 0.00pp | [0.0, 0.0] | 0/0/8 | 1.000 | 99852→99852 | 7→7 | 7→7 |
| gepa | strong | 0/2 | 8 | 8/8 | 8 | 12.5% | 12.5% | 0.00pp | [0.0, 0.0] | 0/0/8 | 1.000 | 94954→94954 | 6.6→6.6 | 6.8→6.8 |
| skillopt | weak | 0/2 | 8 | 8/5 | 5 | 40.0% | 40.0% | 0.00pp | [0.0, 0.0] | 0/0/5 | 1.000 | 66855→62455 | 4.8→4.4 | 3.8→3.4 |
| skillopt | standard | 0/2 | 8 | 8/8 | 8 | 25.0% | 62.5% | 37.50pp | [12.5, 75.0] | 3/0/5 | 0.250 | 74386→83698 | 5→5.5 | 4.1→5 |
| skillopt | strong | 0/2 | 8 | 8/8 | 8 | 25.0% | 25.0% | 0.00pp | [0.0, 0.0] | 0/0/8 | 1.000 | 87795→87795 | 6.1→6.1 | 5.9→5.9 |

**gepa 跨种子汇总**：8 题、24 个种子-题配对，Δ = 0.00pp（簇 bootstrap 95% CI [0.0, 0.0]，McNemar p=1.000）；种子效应范围 0.00pp 至 0.00pp；token 配对均值差 0。

**skillopt 跨种子汇总**：8 题、21 个种子-题配对，Δ = 14.29pp（簇 bootstrap 95% CI [0.0, 28.6]，McNemar p=0.250）；种子效应范围 0.00pp 至 37.50pp；token 配对均值差 2500。

**搜索/训练诊断**

| 方法 | 种子 | 轮次/事件 | 状态分布 | 接受/候选 | 优化器调用 | 优化器 tokens (in/out) | 初始/最终文本字符 | 锁定候选 | 文本已变 |
|---|---|---:|---|---:|---:|---:|---|---|---|
| gepa | weak | 2 | {"gate_rejected": 1, "budget_exhausted": 1} | 0/1 | 2 | 1877/3015 | 259/259 | 0ae4c5c80286 | no |
| gepa | standard | 2 | {"gate_rejected": 1, "budget_exhausted": 1} | 0/1 | 2 | 2022/4730 | 2168/2168 | 680b1d6f3417 | no |
| gepa | strong | 2 | {"invalid_or_duplicate": 2} | 0/1 | 6 | 11708/33089 | 4868/4868 | 37aacdbd6e56 | no |
| skillopt | weak | 3 | {"accepted": 1, "slow_val_gate_rejected": 1, "budget_exhausted": 1} | 1/2 | 5 | 6989/9808 | 526/1088 | 700a00126722 | yes |
| skillopt | standard | 3 | {"accepted": 1, "slow_val_gate_rejected": 1, "budget_exhausted": 1} | 1/2 | 5 | 11847/15026 | 2301/3387 | a855282dd26a | yes |
| skillopt | strong | 3 | {"val_gate_rejected": 1, "slow_val_gate_rejected": 1, "budget_exhausted": 1} | 0/1 | 7 | 22670/20041 | 4322/4322 | 60d2be9ffd5c | no |

**连续指标（对照 → 优化，百分点）**

| 方法 | 种子 | 指标 | 对照 | 优化 | Δ (pp) | 95% CI | 正/负/平 | 符号检验 p |
|---|---|---|---:|---:|---:|---|---:|---:|
| gepa | weak | modification_accuracy | 0.979 | 0.979 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| gepa | weak | regression_accuracy | 1.000 | 1.000 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| gepa | standard | modification_accuracy | 0.979 | 0.979 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| gepa | standard | regression_accuracy | 0.998 | 0.998 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| gepa | strong | modification_accuracy | 0.979 | 0.979 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| gepa | strong | regression_accuracy | 1.000 | 1.000 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| skillopt | weak | modification_accuracy | 0.967 | 0.967 | 0.00 | [0.00, 0.00] | 0/0/5 | 1.000 |
| skillopt | weak | regression_accuracy | 1.000 | 1.000 | 0.00 | [0.00, 0.00] | 0/0/5 | 1.000 |
| skillopt | standard | modification_accuracy | 0.979 | 0.979 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| skillopt | standard | regression_accuracy | 1.000 | 1.000 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| skillopt | strong | modification_accuracy | 0.979 | 0.979 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |
| skillopt | strong | regression_accuracy | 0.998 | 0.998 | 0.00 | [0.00, 0.00] | 0/0/8 | 1.000 |

**效率配对差（优化 − 对照；区间为簇 bootstrap 95% CI）**

| 方法 | 种子 | 总 tokens Δ [CI] p | 轮次 Δ [CI] p | 工具调用 Δ [CI] p |
|---|---|---|---|---|
| gepa | weak | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| gepa | standard | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| gepa | strong | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| skillopt | weak | -4400.4 [-10451.2, 1353.4] p=0.163 | -0.4 [-0.8, 0.0] p=0.163 | -0.4 [-0.8, 0.0] p=0.163 |
| skillopt | standard | 9311.6 [-1382.2, 20433.8] p=0.094 | 0.5 [-0.4, 1.4] p=0.329 | 0.9 [-0.1, 2.0] p=0.137 |
| skillopt | strong | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |

**工具调用分布（实际执行）**

| 方法 | 种子 | 对照 | 优化 |
|---|---|---|---|
| gepa | weak | `{"Bash": 12, "Read": 1, "view_xlsx": 16}` | `{"Bash": 12, "Read": 1, "view_xlsx": 16}` |
| gepa | standard | `{"Bash": 23, "Edit": 1, "Write": 1, "submit": 8, "view_xlsx": 23}` | `{"Bash": 23, "Edit": 1, "Write": 1, "submit": 8, "view_xlsx": 23}` |
| gepa | strong | `{"Bash": 20, "submit": 15, "view_xlsx": 19}` | `{"Bash": 20, "submit": 15, "view_xlsx": 19}` |
| skillopt | weak | `{"Bash": 10, "Read": 1, "Write": 1, "view_xlsx": 16}` | `{"Bash": 7, "view_xlsx": 10}` |
| skillopt | standard | `{"Bash": 18, "submit": 1, "view_xlsx": 14}` | `{"Bash": 21, "submit": 4, "view_xlsx": 15}` |
| skillopt | strong | `{"Bash": 20, "submit": 5, "view_xlsx": 22}` | `{"Bash": 20, "submit": 5, "view_xlsx": 22}` |

**缺失评分敏感性与基础设施错误**

| 方法 | 种子 | 对照/优化已评分 | 缺失评分的效应界 (pp) | 对照交付 | 优化交付 | 对照结果类别 | 优化结果类别 |
|---|---|---|---|---|---|---|---|
| gepa | weak | 8/8 | 0.0 至 0.0 | `{"delivered": 8}` | `{"delivered": 8}` | `{"strict_pass": 2, "wrong_result": 6}` | `{"strict_pass": 2, "wrong_result": 6}` |
| gepa | standard | 8/8 | 0.0 至 0.0 | `{"delivered": 8}` | `{"delivered": 8}` | `{"strict_pass": 2, "wrong_result": 6}` | `{"strict_pass": 2, "wrong_result": 6}` |
| gepa | strong | 8/8 | 0.0 至 0.0 | `{"delivered": 8}` | `{"delivered": 8}` | `{"strict_pass": 1, "wrong_result": 7}` | `{"strict_pass": 1, "wrong_result": 7}` |
| skillopt | weak | 8/5 | 0.0 至 37.5 | `{"delivered": 8}` | `{"delivered": 5, "unknown": 3}` | `{"unknown": 8}` | `{"unknown": 8}` |
| skillopt | standard | 8/8 | 37.5 至 37.5 | `{"delivered": 8}` | `{"delivered": 8}` | `{"unknown": 8}` | `{"unknown": 8}` |
| skillopt | strong | 8/8 | 0.0 至 0.0 | `{"delivered": 8}` | `{"delivered": 8}` | `{"unknown": 8}` | `{"unknown": 8}` |

**逐任务指标（对照 → 优化）**

| 方法 | 种子 | 任务 | 类别 | 通过 0→full | soft 0→full | 输入 tokens 0→full | 输出 tokens 0→full | 总 tokens 0→full | 轮次 0→full | 工具调用 0→full |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| gepa | weak | ie-00080 | wrapText | 0→0 | –→– | 53769→53769 | 673→673 | 54442→54442 | 4→4 | 3→3 |
| gepa | weak | ie-00376 | percent | 1→1 | –→– | 87338→87338 | 1065→1065 | 88403→88403 | 6→6 | 5→5 |
| gepa | weak | ie-00734 | wrapText | 1→1 | –→– | 87926→87926 | 1091→1091 | 89017→89017 | 7→7 | 6→6 |
| gepa | weak | ie-04280 | u | 0→0 | –→– | 51729→51729 | 570→570 | 52299→52299 | 4→4 | 3→3 |
| gepa | weak | ie-06229 | bold | 0→0 | –→– | 50194→50194 | 486→486 | 50680→50680 | 4→4 | 3→3 |
| gepa | weak | ie-06314 | bold | 0→0 | –→– | 63803→63803 | 703→703 | 64506→64506 | 5→5 | 4→4 |
| gepa | weak | ie-07414 | italic | 0→0 | –→– | 63701→63701 | 569→569 | 64270→64270 | 4→4 | 3→3 |
| gepa | weak | ie-07470 | bold | 0→0 | –→– | 44970→44970 | 579→579 | 45549→45549 | 3→3 | 2→2 |
| gepa | standard | ie-00080 | wrapText | 0→0 | –→– | 85317→85317 | 1175→1175 | 86492→86492 | 6→6 | 6→6 |
| gepa | standard | ie-00376 | percent | 1→1 | –→– | 89885→89885 | 1159→1159 | 91044→91044 | 6→6 | 6→6 |
| gepa | standard | ie-00734 | wrapText | 1→1 | –→– | 103383→103383 | 1098→1098 | 104481→104481 | 8→8 | 8→8 |
| gepa | standard | ie-04280 | u | 0→0 | –→– | 69264→69264 | 733→733 | 69997→69997 | 5→5 | 5→5 |
| gepa | standard | ie-06229 | bold | 0→0 | –→– | 93298→93298 | 1048→1048 | 94346→94346 | 7→7 | 7→7 |
| gepa | standard | ie-06314 | bold | 0→0 | –→– | 93151→93151 | 1068→1068 | 94219→94219 | 7→7 | 7→7 |
| gepa | standard | ie-07414 | italic | 0→0 | –→– | 153210→153210 | 1319→1319 | 154529→154529 | 10→10 | 10→10 |
| gepa | standard | ie-07470 | bold | 0→0 | –→– | 102702→102702 | 1004→1004 | 103706→103706 | 7→7 | 7→7 |
| gepa | strong | ie-00080 | wrapText | 0→0 | –→– | 81586→81586 | 1002→1002 | 82588→82588 | 6→6 | 6→6 |
| gepa | strong | ie-00376 | percent | 1→1 | –→– | 117025→117025 | 1486→1486 | 118511→118511 | 8→8 | 9→9 |
| gepa | strong | ie-00734 | wrapText | 0→0 | –→– | 96336→96336 | 1181→1181 | 97517→97517 | 6→6 | 6→6 |
| gepa | strong | ie-04280 | u | 0→0 | –→– | 96657→96657 | 1108→1108 | 97765→97765 | 7→7 | 7→7 |
| gepa | strong | ie-06229 | bold | 0→0 | –→– | 81885→81885 | 894→894 | 82779→82779 | 6→6 | 6→6 |
| gepa | strong | ie-06314 | bold | 0→0 | –→– | 96533→96533 | 1164→1164 | 97697→97697 | 7→7 | 7→7 |
| gepa | strong | ie-07414 | italic | 0→0 | –→– | 80989→80989 | 860→860 | 81849→81849 | 6→6 | 6→6 |
| gepa | strong | ie-07470 | bold | 0→0 | –→– | 99727→99727 | 1203→1203 | 100930→100930 | 7→7 | 7→7 |
| skillopt | weak | ie-00080 | wrapText | 0→0 | –→– | 69889→72321 | 795→1164 | 70684→73485 | 5→5 | 4→4 |
| skillopt | weak | ie-00376 | percent | 1→1 | –→– | 88257→75019 | 1174→867 | 89431→75886 | 6→5 | 5→4 |
| skillopt | weak | ie-00734 | wrapText | 1→1 | –→– | 75054→63069 | 908→871 | 75962→63940 | 6→5 | 5→4 |
| skillopt | weak | ie-04280 | u | 0→0 | –→– | 52138→52505 | 546→542 | 52684→53047 | 4→4 | 3→3 |
| skillopt | weak | ie-06229 | bold | 0→– | –→– | 64019→37398 | 683→366 | 64702→37764 | 5→3 | 4→2 |
| skillopt | weak | ie-06314 | bold | 0→– | –→– | 36416→37521 | 433→370 | 36849→37891 | 3→3 | 2→2 |
| skillopt | weak | ie-07414 | italic | 0→– | –→– | 64056→44106 | 537→341 | 64593→44447 | 4→3 | 3→2 |
| skillopt | weak | ie-07470 | bold | 0→0 | –→– | 45156→45540 | 360→377 | 45516→45917 | 3→3 | 2→2 |
| skillopt | standard | ie-00080 | wrapText | 0→0 | –→– | 73866→96636 | 1166→1552 | 75032→98188 | 5→7 | 4→7 |
| skillopt | standard | ie-00376 | percent | 1→1 | –→– | 90143→81753 | 963→855 | 91106→82608 | 6→5 | 5→4 |
| skillopt | standard | ie-00734 | wrapText | 1→1 | –→– | 91364→79604 | 823→894 | 92187→80498 | 6→5 | 5→4 |
| skillopt | standard | ie-04280 | u | 0→0 | –→– | 82052→85441 | 723→1122 | 82775→86563 | 6→6 | 5→6 |
| skillopt | standard | ie-06229 | bold | 0→0 | –→– | 50792→83042 | 634→1068 | 51426→84110 | 4→6 | 3→5 |
| skillopt | standard | ie-06314 | bold | 0→1 | –→– | 50678→54939 | 506→693 | 51184→55632 | 4→4 | 3→3 |
| skillopt | standard | ie-07414 | italic | 0→1 | –→– | 86517→88190 | 611→825 | 87128→89015 | 5→5 | 5→5 |
| skillopt | standard | ie-07470 | bold | 0→1 | –→– | 63802→92202 | 452→769 | 64254→92971 | 4→6 | 3→6 |
| skillopt | strong | ie-00080 | wrapText | 0→0 | –→– | 99977→99977 | 1757→1757 | 101734→101734 | 7→7 | 6→6 |
| skillopt | strong | ie-00376 | percent | 1→1 | –→– | 85996→85996 | 1055→1055 | 87051→87051 | 6→6 | 6→6 |
| skillopt | strong | ie-00734 | wrapText | 1→1 | –→– | 83380→83380 | 998→998 | 84378→84378 | 6→6 | 7→7 |
| skillopt | strong | ie-04280 | u | 0→0 | –→– | 130894→130894 | 1661→1661 | 132555→132555 | 9→9 | 9→9 |
| skillopt | strong | ie-06229 | bold | 0→0 | –→– | 53243→53243 | 584→584 | 53827→53827 | 4→4 | 3→3 |
| skillopt | strong | ie-06314 | bold | 0→0 | –→– | 85546→85546 | 971→971 | 86517→86517 | 6→6 | 5→5 |
| skillopt | strong | ie-07414 | italic | 0→0 | –→– | 82158→82158 | 927→927 | 83085→83085 | 6→6 | 6→6 |
| skillopt | strong | ie-07470 | bold | 0→0 | –→– | 72541→72541 | 674→674 | 73215→73215 | 5→5 | 5→5 |

### instructexcel-derived-formulas

| 方法 | 种子 | 审计基线 | 测试题 | 已评分 c/t | 配对 | 配对对照 | 配对优化 | Δ (pp) | 95% CI | 胜/负/平 | McNemar p | 配对 tokens c→t | 配对轮次 c→t | 配对工具 c→t |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|
| gepa | weak | 0/2 | 6 | 6/6 | 6 | 33.3% | 33.3% | 0.00pp | [0.0, 0.0] | 0/0/6 | 1.000 | 59166→59166 | 4.2→4.2 | 3.2→3.2 |
| gepa | standard | 2/2 | 6 | 6/6 | 6 | 100.0% | 100.0% | 0.00pp | [0.0, 0.0] | 0/0/6 | 1.000 | 85730→85730 | 6.2→6.2 | 6.2→6.2 |
| gepa | strong | 2/2 | 6 | 6/6 | 6 | 100.0% | 100.0% | 0.00pp | [0.0, 0.0] | 0/0/6 | 1.000 | 136542→136542 | 9.5→9.5 | 9.7→9.7 |
| skillopt | weak | 0/2 | 6 | 6/5 | 5 | 40.0% | 40.0% | 0.00pp | [0.0, 0.0] | 0/0/5 | 1.000 | 65217→114035 | 4.2→6.8 | 3.2→5.8 |
| skillopt | standard | 2/2 | 6 | 6/6 | 6 | 100.0% | 100.0% | 0.00pp | [0.0, 0.0] | 0/0/6 | 1.000 | 79871→79871 | 5.5→5.5 | 4.8→4.8 |
| skillopt | strong | 2/2 | 6 | 6/6 | 6 | 100.0% | 100.0% | 0.00pp | [0.0, 0.0] | 0/0/6 | 1.000 | 78288→79375 | 5→5.2 | 5→5.2 |

**gepa 跨种子汇总**：6 题、18 个种子-题配对，Δ = 0.00pp（簇 bootstrap 95% CI [0.0, 0.0]，McNemar p=1.000）；种子效应范围 0.00pp 至 0.00pp；token 配对均值差 0。

**skillopt 跨种子汇总**：6 题、17 个种子-题配对，Δ = 0.00pp（簇 bootstrap 95% CI [0.0, 0.0]，McNemar p=1.000）；种子效应范围 0.00pp 至 0.00pp；token 配对均值差 14742。

**搜索/训练诊断**

| 方法 | 种子 | 轮次/事件 | 状态分布 | 接受/候选 | 优化器调用 | 优化器 tokens (in/out) | 初始/最终文本字符 | 锁定候选 | 文本已变 |
|---|---|---:|---|---:|---:|---:|---|---|---|
| gepa | weak | 1 | {"accepted": 1} | 1/2 | 1 | 729/620 | 259/259 | 0ae4c5c80286 | no |
| gepa | standard | 2 | {"invalid_or_duplicate": 2} | 0/1 | 6 | 7256/18675 | 2168/2168 | 680b1d6f3417 | no |
| gepa | strong | 2 | {"invalid_or_duplicate": 1, "gate_rejected": 1} | 0/1 | 5 | 11516/19976 | 4868/4868 | 37aacdbd6e56 | no |
| skillopt | weak | 3 | {"val_gate_rejected": 1, "accepted": 1, "budget_exhausted": 1} | 1/2 | 7 | 9686/8282 | 526/1810 | 8f60d952a350 | yes |
| skillopt | standard | 4 | {"val_gate_rejected": 2, "slow_val_gate_rejected": 2} | 0/1 | 9 | 22820/17641 | 2301/2301 | 135cdf737482 | no |
| skillopt | strong | 3 | {"accepted": 1, "slow_val_gate_rejected": 1, "budget_exhausted": 1} | 1/2 | 7 | 25294/19042 | 4322/5027 | 890aca0ed689 | yes |

**效率配对差（优化 − 对照；区间为簇 bootstrap 95% CI）**

| 方法 | 种子 | 总 tokens Δ [CI] p | 轮次 Δ [CI] p | 工具调用 Δ [CI] p |
|---|---|---|---|---|
| gepa | weak | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| gepa | standard | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| gepa | strong | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| skillopt | weak | 48818.6 [30213.0, 53470.0] p=0.000 | 2.6 [2.0, 2.8] p=0.000 | 2.6 [2.0, 2.8] p=0.000 |
| skillopt | standard | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 | 0 [0.0, 0.0] p=1.000 |
| skillopt | strong | 1087.3 [1003.8, 1254.5] p=0.000 | 0.2 [0.0, 0.2] p=0.659 | 0.2 [0.0, 0.2] p=0.659 |

**工具调用分布（实际执行）**

| 方法 | 种子 | 对照 | 优化 |
|---|---|---|---|
| gepa | weak | `{"Bash": 2, "Write": 4, "view_xlsx": 13}` | `{"Bash": 2, "Write": 4, "view_xlsx": 13}` |
| gepa | standard | `{"Bash": 13, "submit": 6, "view_xlsx": 18}` | `{"Bash": 13, "submit": 6, "view_xlsx": 18}` |
| gepa | strong | `{"Bash": 18, "submit": 12, "view_xlsx": 28}` | `{"Bash": 18, "submit": 12, "view_xlsx": 28}` |
| skillopt | weak | `{"Bash": 3, "Read": 1, "Write": 4, "view_xlsx": 13}` | `{"Bash": 8, "Write": 4, "view_xlsx": 17}` |
| skillopt | standard | `{"Bash": 9, "submit": 2, "view_xlsx": 18}` | `{"Bash": 9, "submit": 2, "view_xlsx": 18}` |
| skillopt | strong | `{"Bash": 6, "submit": 6, "view_xlsx": 18}` | `{"Bash": 6, "submit": 6, "view_xlsx": 19}` |

**缺失评分敏感性与基础设施错误**

| 方法 | 种子 | 对照/优化已评分 | 缺失评分的效应界 (pp) | 对照交付 | 优化交付 | 对照结果类别 | 优化结果类别 |
|---|---|---|---|---|---|---|---|
| gepa | weak | 6/6 | 0.0 至 0.0 | `{"delivered": 6}` | `{"delivered": 6}` | `{"strict_pass": 2, "wrong_result": 4}` | `{"strict_pass": 2, "wrong_result": 4}` |
| gepa | standard | 6/6 | 0.0 至 0.0 | `{"delivered": 6}` | `{"delivered": 6}` | `{"strict_pass": 6}` | `{"strict_pass": 6}` |
| gepa | strong | 6/6 | 0.0 至 0.0 | `{"delivered": 6}` | `{"delivered": 6}` | `{"strict_pass": 6}` | `{"strict_pass": 6}` |
| skillopt | weak | 6/5 | 0.0 至 16.7 | `{"delivered": 6}` | `{"delivered": 5, "unknown": 1}` | `{"unknown": 6}` | `{"unknown": 6}` |
| skillopt | standard | 6/6 | 0.0 至 0.0 | `{"delivered": 6}` | `{"delivered": 6}` | `{"unknown": 6}` | `{"unknown": 6}` |
| skillopt | strong | 6/6 | 0.0 至 0.0 | `{"delivered": 6}` | `{"delivered": 6}` | `{"unknown": 6}` | `{"unknown": 6}` |

**逐任务指标（对照 → 优化）**

| 方法 | 种子 | 任务 | 类别 | 通过 0→full | soft 0→full | 输入 tokens 0→full | 输出 tokens 0→full | 总 tokens 0→full | 轮次 0→full | 工具调用 0→full |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| gepa | weak | ie-01570 | formula | 0→0 | –→– | 66089→66089 | 8534→8534 | 74623→74623 | 4→4 | 3→3 |
| gepa | weak | ie-01571 | formula | 0→0 | –→– | 49563→49563 | 859→859 | 50422→50422 | 4→4 | 3→3 |
| gepa | weak | ie-01572 | formula | 0→0 | –→– | 48736→48736 | 3885→3885 | 52621→52621 | 3→3 | 2→2 |
| gepa | weak | ie-01573 | formula | 0→0 | –→– | 49605→49605 | 882→882 | 50487→50487 | 4→4 | 3→3 |
| gepa | weak | ie-04005 | formula | 1→1 | –→– | 62478→62478 | 769→769 | 63247→63247 | 5→5 | 4→4 |
| gepa | weak | ie-04008 | formula | 1→1 | –→– | 62678→62678 | 917→917 | 63595→63595 | 5→5 | 4→4 |
| gepa | standard | ie-01570 | formula | 1→1 | –→– | 90758→90758 | 1014→1014 | 91772→91772 | 6→6 | 6→6 |
| gepa | standard | ie-01571 | formula | 1→1 | –→– | 105642→105642 | 1265→1265 | 106907→106907 | 8→8 | 8→8 |
| gepa | standard | ie-01572 | formula | 1→1 | –→– | 105368→105368 | 1215→1215 | 106583→106583 | 8→8 | 8→8 |
| gepa | standard | ie-01573 | formula | 1→1 | –→– | 77089→77089 | 765→765 | 77854→77854 | 5→5 | 5→5 |
| gepa | standard | ie-04005 | formula | 1→1 | –→– | 64940→64940 | 850→850 | 65790→65790 | 5→5 | 5→5 |
| gepa | standard | ie-04008 | formula | 1→1 | –→– | 64629→64629 | 844→844 | 65473→65473 | 5→5 | 5→5 |
| gepa | strong | ie-01570 | formula | 1→1 | –→– | 140460→140460 | 1428→1428 | 141888→141888 | 10→10 | 10→10 |
| gepa | strong | ie-01571 | formula | 1→1 | –→– | 126173→126173 | 1441→1441 | 127614→127614 | 9→9 | 9→9 |
| gepa | strong | ie-01572 | formula | 1→1 | –→– | 142610→142610 | 1701→1701 | 144311→144311 | 10→10 | 10→10 |
| gepa | strong | ie-01573 | formula | 1→1 | –→– | 142954→142954 | 1821→1821 | 144775→144775 | 10→10 | 11→11 |
| gepa | strong | ie-04005 | formula | 1→1 | –→– | 142425→142425 | 1582→1582 | 144007→144007 | 10→10 | 10→10 |
| gepa | strong | ie-04008 | formula | 1→1 | –→– | 114991→114991 | 1664→1664 | 116655→116655 | 8→8 | 8→8 |
| skillopt | weak | ie-01570 | formula | 1→1 | –→– | 101702→160480 | 940→1403 | 102642→161883 | 7→10 | 6→9 |
| skillopt | weak | ie-01571 | formula | 0→0 | –→– | 49010→49812 | 3845→3897 | 52855→53709 | 3→3 | 2→2 |
| skillopt | weak | ie-01572 | formula | 0→0 | –→– | 49020→109937 | 3867→4364 | 52887→114301 | 3→6 | 2→5 |
| skillopt | weak | ie-01573 | formula | 0→0 | –→– | 49089→140503 | 3860→4817 | 52949→145320 | 3→8 | 2→7 |
| skillopt | weak | ie-04005 | formula | 1→1 | –→– | 63955→93618 | 795→1345 | 64750→94963 | 5→7 | 4→6 |
| skillopt | weak | ie-04008 | formula | 0→– | –→– | 75576→37234 | 845→458 | 76421→37692 | 6→3 | 5→2 |
| skillopt | standard | ie-01570 | formula | 1→1 | –→– | 91902→91902 | 984→984 | 92886→92886 | 6→6 | 5→5 |
| skillopt | standard | ie-01571 | formula | 1→1 | –→– | 92101→92101 | 950→950 | 93051→93051 | 6→6 | 6→6 |
| skillopt | standard | ie-01572 | formula | 1→1 | –→– | 79637→79637 | 978→978 | 80615→80615 | 6→6 | 5→5 |
| skillopt | standard | ie-01573 | formula | 1→1 | –→– | 78508→78508 | 733→733 | 79241→79241 | 5→5 | 4→4 |
| skillopt | standard | ie-04005 | formula | 1→1 | –→– | 66336→66336 | 818→818 | 67154→67154 | 5→5 | 5→5 |
| skillopt | standard | ie-04008 | formula | 1→1 | –→– | 65471→65471 | 806→806 | 66277→66277 | 5→5 | 4→4 |
| skillopt | strong | ie-01570 | formula | 1→1 | –→– | 82204→83488 | 829→859 | 83033→84347 | 5→6 | 5→6 |
| skillopt | strong | ie-01571 | formula | 1→1 | –→– | 81861→82776 | 721→749 | 82582→83525 | 5→5 | 5→5 |
| skillopt | strong | ie-01572 | formula | 1→1 | –→– | 81955→82883 | 735→741 | 82690→83624 | 5→5 | 5→5 |
| skillopt | strong | ie-01573 | formula | 1→1 | –→– | 81974→82801 | 733→730 | 82707→83531 | 5→5 | 5→5 |
| skillopt | strong | ie-04005 | formula | 1→1 | –→– | 68916→69992 | 719→804 | 69635→70796 | 5→5 | 5→5 |
| skillopt | strong | ie-04008 | formula | 1→1 | –→– | 68197→69561 | 883→867 | 69080→70428 | 5→5 | 5→5 |
