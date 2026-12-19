# 外部大模型教练下的在线 RSI（L1+L2）：Qwen3.5-9B × CodeBuddy × SpreadsheetBench-2

2026-12-17 · 在线 RSI（L1+L2，batch=20，并发 20）· 任务模型 Qwen3.5-9B @ 8001（`configs/models/local_qwen35-9b-256k-safe.yaml`）
· Harness CodeBuddy Code 2.109.3（`configs/agents/codebuddy_rsi_qwen9b.yaml`）· 外部观察者/教练 DeepSeek-V4.1-Flash
`deepseek-flash`（`configs/models/remote_deepseek_flash_rsi.yaml`，thinking 关闭、无 self-consistency）
· 数据 `datasets/spreadsheetbench-v2`（297 题）· 协议 `configs/experiments/rsi_v6_external_coach_nothink_batch20.yaml`
· 输出 `results/rsi-codebuddy-external-coach-nothink-20261216/`

## 摘要

- **完成度与故障**：15/15 批完成；control 295/297、RSI 296/297 任务正常评分，共 3 个基础设施错误任务（control 2、RSI 1），全部是 CodeBuddy 已知的 `Missing terminal CodeBuddy tool hook` 竞态，已剔除配对并单列；**0 次 API 上下文超限**。
- **二值 reward 完全在地板**：两流均 0 次通过（control 0/295、RSI 0/296），二值配对差 Δ=0（不一致对 0:0，p=1.0）。本轮只能用连续指标（修改准确率、回归准确率及其均值）判断效应。
- **连续指标无统计显著效应**：第 2 批起（进化生效后，274 对）连续均值 control 26.17% → RSI 26.89%，**Δ +0.72pp**（按题 95% CI [−3.17, +4.64]，按工作簿族 [−2.80, +4.15]）；修改准确率 6.84% → 6.79%，**Δ −0.05pp**（[−2.45, +2.29]）；回归准确率 45.50% → 47.00%，**Δ +1.49pp**（[−5.33, +8.17]）。全部区间跨 0。第 1 批同配置噪声（连续均值 +2.40pp [−16.47, +20.70]）大于主效应点估计。
- **条件质量与交付率**：两流都产出工作簿的 93 对中，连续均值 Δ +1.25pp [−2.84, +5.36]、回归 +1.97pp [−3.54, +7.64]、修改 +0.52pp [−4.84, +5.80]；产出不一致 46/43（p=0.832）。配对交付率总体 49.64% → 50.73%（Δ +1.09pp [−5.47, +7.66]，p=0.832）；按类别仅 `Financial_Model` 方向性偏高：交付率 +8.79pp [−2.20, +19.78]（p=0.185）、连续均值 +3.75pp [−2.26, +9.78]，均不显著。
- **剂量–响应无单调趋势**：连续均值 1–5 轮 +0.49pp、6–10 轮 +3.35pp [−3.65, +10.38]、11–15 轮 −3.51pp [−12.73, +5.96]；回归准确率 6–10 轮 +6.69pp 后 11–15 轮 −6.18pp，全部区间跨 0，且剂量与批次顺序/类别构成混杂。
- **任务轨迹**：两流主要失败都是 TimeExceeded（control 190、RSI 195）与未产出工作簿（control 150/295、RSI 146/296）；Submitted 但未通过 82 vs 76，LimitsExceeded 23 vs 25。平均每题输入 ~0.88M/0.90M tokens、输出 ~12.6k/12.4k、模型调用 33.1/34.0、工具调用 51.2/49.4、agent 时长 1128s/1123s。
- **工具报错**：配对 274 题中每 100 次调用错误率 20.44 vs 20.34（Δ −0.10 [−3.35, +3.11]，p=0.85）；call_format 错误数 9.33 vs 9.32/题（Δ −0.01）；恢复率与重复签名率均无显著变化（全部区间跨 0）。
- **RSI 轨迹**：14 轮进化中 L1 成功 13 轮、失败 1 轮（第 6 轮 `Lesson route lacks matching evidence`，保留上一状态）；L1 成功的 13 轮 L2 全部接受（13/13，单候选 effective_n=1）；最终状态保持 6 条 lesson（5 Debugging + 1 Financial_Model）与 2 个全局区块（`inspection_guidance`、`verification_guidance`）。277 个后续 RSI 任务注入区块，其中 125 个（93 Debugging + 32 Financial_Model）另获得类别路由 lesson。外部 RSI token：L1 输入 176,595 / 输出 15,412，L2 教练输入 7,717,669 / 输出 74,816，推理 token 为 0。
- **产物**：机器分析 `results/rsi-codebuddy-external-coach-nothink-20261216/analysis/{report.md,summary.json,tasks.csv,tool_errors.json}`；完整任务轨迹在各 trial 的 `agent/codebuddy.trajectory.json` / `agent/trajectory.json`，RSI 轨迹在各批 `evolution/{l1,l2}/` 与 `state.json`。

## 1. 实验条件

| 项 | 取值 |
|---|---|
| 任务模型 / 端点 | `openai/qwen3.5-9b` @ `http://127.0.0.1:8001/v1`（`local_qwen35-9b-256k-safe.yaml`，temperature 0、top_p 1，`max_input_tokens 232000`、`max_output_tokens 8192`；端点 256,000 窗口） |
| Harness | CodeBuddy Code 2.109.3（`codebuddy`），`context_management`（`last_n_observations 3`、compaction 0.8、observation truncation 4096）+ `ssb-tools`（`view_xlsx` / `submit`）；control 与 RSI 流相同 |
| 被试预算 | 100 次模型调用 / 1500 秒墙钟 / 单命令 120 秒；每流并发 20 |
| RSI 协议 | `rsi_v6_external_coach_nothink_batch20.yaml`：在线，`strategy: l1_l2`，`batch_size: 20`，`shuffle_seed: 42`（按类别交错洗牌）；297 题共 15 批（14×20 + 17） |
| 观察者 / 教练 | `openai/deepseek-flash`（`remote_deepseek_flash_rsi.yaml`，`thinking_style: deepseek`），thinking=false、temperature 0.7；L1 单轨迹（无 self-consistency），L2 `best_of_n=3` 但 thinking 关闭时 `effective_n=1`（单候选） |
| L1 / L2 预算 | 观察 `max_excerpts 8` / `max_lessons 6` / `context_tokens 24000` / 输出上限 512·2048 / wall 600s；教练 `steps 40`（见 §1.1）/ wall 600s / 单命令 30s / 输出上限 2048 / `output_retries 2` |
| 运行时间 | 启动 2026-12-16 14:02（北京时间），完成 2026-12-17 03:30 |

在线机制：每批先按固定流顺序（奇数批 control→RSI，偶数批 RSI→control）对同一组 20 题各跑一次（同题配对）；本批 RSI 轨迹生成一次 L1（再 L2）状态更新，下一批 RSI 流注入新状态；第 1 批两流配置相同（k=0）作为重跑噪声参照；最后一批后不更新。

### 1.1 赛前校准与实现修正（不影响最终条件一致性）

- **CodeBuddy 时间预算修复**：首轮尝试在批次 1 暴露两类 harness 缺陷：`DeadlineExceeded`（任务墙钟或请求超时窗口）未捕获，导致本应记为 `TimeExceeded` 的任务变成 Harbor 异常（10 例）；以及 CodeBuddy CLI 2.109.3 的 OpenAI 客户端 600 秒单请求超时关闭 worker 后宿主写回触发 `BrokenPipeError`（3 例）。修复为：单请求（含重试）上限 540 秒、`DeadlineExceeded → StopDecision(TimeExceeded)`、worker 本地计时器延后 30 秒后备、写回断开时保留部分轨迹并以 `TimeExceeded` 结束。30 秒墙钟真实 trial 验证通过。
- **CLI 非 JSON stdout 容错**：CodeBuddy CLI 偶发在 stdout 输出 `可能正确编码: gbk`，此前 worker 直接退出（2026-12-14 报告记录的 1.7% 基础设施错误来源）。`worker.parse_stream_line` 现将非 JSON 行写入 stderr 并跳过；本轮 0 例该错误。
- **L2 教练步数校准**：在真实 CodeBuddy 批次证据上，`steps 16`（沿用 v5）连续 3 次在检查大型工具错误语料（首轮 348 条）时用尽步数、未写出候选，全部被校验器拒绝（受 `LimitsExceeded`）；`steps 32` 与 `steps 40` 分别用 29 / 28 个响应写出并通过校验的候选。正式协议固定为 `steps 40` 并从新输出目录完整重跑，未混合不同教练预算。
- 试运行/被中止的运行目录已清理；正式结果来自上表单一配置与单一 `run_protocol.json`。

## 2. 指标汇总

| 流 | 完成/派发 | 通过 (reward=1) | 修改准确率 | 回归准确率 | 连续均值 | API 上下文错误 |
|---|---:|---:|---:|---:|---:|---:|
| control | 295/297 | 0（0.00%） | 6.86%（n=295） | 45.18%（n=295） | 26.02%（n=295） | 0 |
| rsi | 296/297 | 0（0.00%） | 6.74%（n=296） | 47.12%（n=296） | 26.93%（n=296） | 0 |

分母：scored_tasks；未获 verifier 连续指标的完成任务不进入均值（本轮仅基础设施错误任务无评分）。类别构成：Financial_Model 100、Debugging 100、Template 97；剔除配对任务：control `financial-model-05-05`（批 10）、`financial-model-06-05`（批 13），RSI `debugging-10-10`（批 15），均为同一 hook 竞态错误。

### 2.1 配对处理效应（同题 RSI − control）

| 指标 | 配对题 | control | RSI | Δ | 95% CI（按题） | 95% CI（按工作簿族） | 赢/输 |
|---|---:|---:|---:|---:|---|---|---:|
| **第 1 批 k=0 噪声参照** | | | | | | | |
| 二值 reward | 20 | 0.00% | 0.00% | +0.00pp | [0.00, 0.00] | [0.00, 0.00] | 0/0 |
| 修改准确率 | 20 | 7.41% | 6.77% | −0.63pp | [−9.36, +8.82] | [−8.18, +9.83] | 4/5 |
| 回归准确率 | 20 | 43.05% | 48.50% | +5.44pp | [−27.96, +35.90] | [−27.55, +42.31] | 7/6 |
| 连续均值 | 20 | 25.23% | 27.63% | +2.40pp | [−16.47, +20.70] | [−16.76, +24.24] | 9/6 |
| **第 2 批起（主效应）** | | | | | | | |
| 二值 reward | 274 | 0.00% | 0.00% | +0.00pp | [0.00, 0.00] | [0.00, 0.00] | 0/0 |
| 修改准确率 | 274 | 6.84% | 6.79% | −0.05pp | [−2.45, +2.29] | [−2.02, +1.98] | 54/47 |
| 回归准确率 | 274 | 45.50% | 47.00% | +1.49pp | [−5.33, +8.17] | [−4.58, +7.43] | 85/73 |
| 连续均值 | 274 | 26.17% | 26.89% | +0.72pp | [−3.17, +4.64] | [−2.80, +4.15] | 95/79 |
| **全部批次** | | | | | | | |
| 修改准确率 | 294 | 6.88% | 6.79% | −0.09pp | [−2.45, +2.24] | [−1.94, +1.90] | 58/52 |
| 回归准确率 | 294 | 45.34% | 47.10% | +1.76pp | [−4.78, +8.49] | [−3.95, +7.67] | 92/79 |
| 连续均值 | 294 | 26.11% | 26.94% | +0.84pp | [−2.94, +4.70] | [−2.42, +4.30] | 104/85 |

区间为 10,000 次 percentile bootstrap；工作簿族区间以同族任务为重采样单位。所有连续指标区间跨 0；二值无任何通过任务。

### 2.2 条件口径与交付率（第 2 批起）

两流都写出输出工作簿的 93 对（质量条件）：修改准确率 14.62% → 15.13%（Δ +0.52pp [−4.84, +5.80]）；回归准确率 90.27% → 92.25%（Δ +1.97pp [−3.54, +7.64]）；连续均值 52.44% → 53.69%（Δ +1.25pp [−2.84, +5.36]）。

产出差异：两侧都产出 93 题、都未产出 92 题、仅 RSI 产出 46 题、仅 control 产出 43 题（不一致对精确符号检验 p=0.8323）。配对交付率总体 49.64% → 50.73%（Δ +1.09pp [−5.47, +7.66]）。

### 2.3 按类别与剂量

| 类别（主效应，第 2 批起） | 配对题 | Δ 修改 [95% CI] | Δ 回归 [95% CI] | Δ 连续均值 [95% CI] | 交付率 Δ [95% CI] |
|---|---:|---|---|---|---|
| Debugging | 92 | −1.75pp [−6.18, +2.34] | −2.48pp [−15.09, +10.07] | −2.12pp [−9.39, +5.15] | −2.17pp [−15.22, +10.87] |
| Financial_Model | 91 | +2.01pp [−1.04, +5.22] | +5.48pp [−5.44, +16.45] | +3.75pp [−2.26, +9.78] | +8.79pp [−2.20, +19.78] |
| Template | 91 | −0.40pp [−5.29, +4.55] | +1.53pp [−9.31, +12.38] | +0.56pp [−6.23, +7.24] | −3.30pp [−13.19, +6.59] |

剂量–响应（连续均值 Δ）：1–5 成功进化（n=120）+0.49pp [−4.79, +5.75]；6–10（n=99）+3.35pp [−3.65, +10.38]；11–15（n=55）−3.51pp [−12.73, +5.96]。修改准确率对应 +0.24 / +0.02 / −0.83pp；回归准确率 +0.73 / +6.69 / −6.18pp，均跨 0。剂量与批次顺序及类别构成混杂，不能作因果趋势解读。

逐批结果中大多数批次 Δ 在 ±8pp 内波动且跨 0；批 5 修改准确率 +4.67pp [+0.26, +11.03]、批 14 +7.82pp [−2.31, +19.31]、批 13 −5.32pp [−13.35, +0.10] 等单批波动，未做多重比较校正，不构成总体效应证据。

## 3. 任务轨迹分析

### 3.1 退出状态与失败模式

| 流 | passed | submitted_failed | limits_exceeded | time_exceeded | infrastructure_error | 退出状态 Submitted |
|---|---:|---:|---:|---:|---:|---:|
| control | 0 | 82 | 23 | 190 | 2 | 82 |
| rsi | 0 | 76 | 25 | 195 | 1 | 76 |

- 主要终点失败是 **TimeExceeded**（control 64.4%、RSI 65.9% 的完成任务），与 9B 在 SpreadsheetBench-2 上的历史预算分布一致（1500s 墙钟 + 单请求 540s 上限）；`LimitsExceeded` 来自 100 次调用上限。
- verifier 侧失败模式（完成任务中）：无输出工作簿 control 150（50.9%）、RSI 146（49.3%）；输出不可读 2/1；有输出但值不匹配 143/149；高频消息均为 `output file not exist`（150/146）与具体单元格修改/回归错误。
- CodeBuddy 工具构成（全部尝试合计）：control `view_xlsx` 11,839、`Bash` 2,430、`Write` 379、`Read` 260、`Edit` 234、`Grep` 34、`Glob` 10、`TaskCreate` 12、`submit` 3；RSI `view_xlsx` 10,793、`Bash` 2,223、`Edit` 602、`Write` 530、`Read` 346、`Grep` 155、`TaskCreate` 14、`TaskUpdate` 5、`submit` 6、`Glob` 4。RSI 流写了更多 Edit/Write/Grep，但工具调用总量略低（14,678 vs 15,202），可能反映 guidance 促使更快进入编辑，也可能与任务分配波动有关。
- 用量（每题均值，分母含全部派发）：control 输入 877,985 / 输出 12,559 tokens、模型调用 33.1、工具调用 51.2、agent 1,127.7s；RSI 输入 897,456 / 输出 12,358 tokens、模型调用 34.0、工具调用 49.4、agent 1,123.0s。两流合计输入约 527.3M、输出约 7.40M tokens；模型调用 19,944（含上下文摘要调用 349 次）、工具调用 29,880，命令超时 1 次（RSI）。无 API 上下文错误。

### 3.2 工具报错与恢复（配对 274 题，`analysis/tool_errors.json`）

| 端点 | control | RSI | Δ [95% CI（按工作簿族）] | p |
|---|---:|---:|---|---:|
| 错误总数/题 | 12.97 | 13.72 | +0.75 [−3.71, +5.08] | 0.42 |
| 执行错误/题 | 3.64 | 4.39 | +0.76 [−0.72, +2.39] | 0.41 |
| call_format 错误/题 | 9.33 | 9.32 | −0.01 [−4.28, +4.48] | 1.0 |
| 每 100 次调用错误数 | 20.44 | 20.34 | −0.10 [−3.35, +3.11] | 0.85 |
| call_format 恢复率（n=26） | 95.66% | 89.67% | −5.99pp [−17.15, +4.43] | 0.14 |
| 执行错误恢复率（n=127） | 87.37% | 90.82% | +3.44pp [−2.15, +9.65] | 0.20 |
| 重复签名率（n=155） | 35.30% | 37.02% | +1.72pp [−4.00, +7.80] | 0.45 |

有工具错误的题占比 70.8% vs 75.9%（Δ +5.1pp，p=0.175）；无显著改善或恶化证据。注意 9B 模型的 `view_xlsx` 参数格式错误（未声明参数、字符串化整数等）是两流共同的 `call_format` 主要来源，占错误总数约 70%。

## 4. RSI 轨迹分析

### 4.1 逐轮进化

14 轮进化（批 1–14 之后）：L1 成功 13/14（失败轮为第 6 轮：重试 3 次仍为 `Lesson route lacks matching evidence`，按协议保留上一状态，未中断评测）；13 个 L2 候选全部被宿主校验器接受（13/13，`accepted`，无 `rejected`/`coach_failed`）。L1 每轮调用 9 次（观察 8 条证据 + 综合 1 次；重试轮 10–11 次）；L2 单候选每次 18–35 个响应、耗时 36–67 秒；无 judge 调用（单候选 `effective_n=1`）。观察者成功率 13/14（92.9%；失败为语义路由校验）。

| 批后 | L1 | L2 | lesson 增/删/留 | 生效 lesson | 区块 |
|---:|---|---|---|---:|---|
| 1 | updated | accepted (19 resp) | 6/0/0 | 6 | inspection, verification |
| 2 | updated | accepted (25) | 6/6/0 | 6 | inspection, verification |
| 3 | updated | accepted (26) | 5/5/1 | 6 | inspection, verification |
| 4 | updated | accepted (24) | 6/6/0 | 6 | inspection, verification |
| 5 | updated | accepted (23) | 4/4/2 | 6 | inspection, verification |
| 6 | failed_retained_previous (round 5) | — | — | — | — |
| 7 | updated | accepted (32) | 6/0/0 | 6 | inspection, verification |
| 8 | updated | accepted (29) | 6/6/0 | 6 | inspection, verification |
| 9 | updated | accepted (33) | 5/5/1 | 6 | inspection, verification |
| 10 | updated | accepted (32) | 6/6/0 | 6 | inspection, verification |
| 11 | updated | accepted (31) | 4/4/2 | 6 | inspection, verification |
| 12 | updated | accepted (18) | 5/5/1 | 6 | inspection, verification |
| 13 | updated | accepted (35) | 3/3/3 | 6 | inspection, verification |
| 14 | updated | accepted (31) | 6/6/0 | 6 | inspection, verification |

### 4.2 状态内容与暴露

- 最终状态（round 14）：6 条 lesson，5 条路由 `Debugging`、1 条 `Financial_Model`；全局区块 `inspection_guidance` 与 `verification_guidance` 各 1 个。主题集中在：
  1. 先列出工作表名并用完全一致的名字调用 `view_xlsx`，避免 sheet-not-found；
  2. 只使用声明过的工具参数与正确类型（拒绝 `limit`/`offset` 等猜测键与字符串化整数），被拒后修正而非重复同调用；
  3. 脚本中对 `cell.value` 做类型检查、处理 `None`/标签行后再做数值运算，避免 `str`/`int` TypeError；
  4. 停止重复检查，及时写出目标输出文件，并重新打开输出检查目标单元格的值与公式；
  5. Financial_Model 路由 lesson 强调重算/核对输出结构与公式，而非仅让脚本“跑完”。
- 暴露覆盖：批 1（k=0）无状态；其后 277 个 RSI 任务均注入全局 guidance 区块（所有类别），其中 125 个任务额外获得类别路由 lesson（93 Debugging、32 Financial_Model；Template 任务无匹配路由 lesson，只有区块）。第 6 轮失败期间沿用第 5 轮状态。
- 启发式行为痕迹（生效 lesson 的代码型 token 在工具参数中的出现率）在 control 基准上本身波动于 55–90%，RSI 未显示一致的提升（例如批 8 60%→85%、批 10 78.9%→60%、批 12 55%→80%）；该指标只是规则式暴露检查，不足以单独证明遵循。

### 4.3 RSI 成本账本（DeepSeek API token）

| 部分 | 输入 token | 输出 token | 推理 token |
|---|---:|---:|---:|
| L1 观察者（全部轮次/重试） | 176,595 | 15,412 | 0 |
| L1 选择 judge | 0 | 0 | 0 |
| L2 教练（13 个候选） | 7,717,669 | 74,816 | 0 |
| L2 选择 judge | 0 | 0 | 0 |
| **合计** | **7,894,264** | **90,228** | **0** |

DeepSeek API 响应无 cost 字段，仅记录 token 账本；thinking 关闭使推理 token 恒为 0。

## 5. 结论与边界

1. **本轮未检测到 RSI L1+L2 的显著提升**：在 Qwen3.5-9B × CodeBuddy × SpreadsheetBench-2 上，二值通过率两流均为 0；连续均值主效应 +0.72pp（95% CI 跨 0），修改/回归准确率同样无显著变化。第 1 批 k=0 噪声（+2.40pp）大于主效应点估计，说明单批样本不足以支持方向性结论。
2. **方向性观察（均不显著）**：`Financial_Model` 在交付率（+8.79pp）与连续均值（+3.75pp）上正向；中段剂量（6–10 轮）回归准确率 +6.69pp；但类别/剂量与批次顺序混杂，且所有区间跨 0，只能作为后续假设。
3. **RSI 轨迹本身运行正常且稳定**：外部 coach 在 CodeBuddy 证据上需要 40 步预算（16 步全部因检查语料耗尽步数未写出候选；32/40 步均可写出被接受候选）；L1 路由语义校验失败 1/14 并正确保留上一状态；没有半途修改协议或混入不同配置。
4. **Harness 修复已落地**：CodeBuddy 的墙钟到期/请求超时现在一致产出可评分的 `TimeExceeded`；非 JSON stdout 噪声已容错（本轮 0 例）；3 个剩余基础设施错误均为已知 hook 竞态，剔除配对并报告。
5. **边界**：单一模型/单一种子/单一外部教练；二值端点在地板；CodeBuddy 的 540s 单请求上限使 TimeExceeded 占比约 65%，与 1500s 墙钟共同限制可分析信号；CodeBuddy 工具错误（尤其 `view_xlsx` 参数校验）量级高，是后续 harness/工具 schema 改进的直接对象。

## 6. 复现入口

```bash
.venv/bin/python scripts/run_rsi_experiment.py \
  --dataset datasets/spreadsheetbench-v2 \
  --agent-config configs/agents/codebuddy_rsi_qwen9b.yaml \
  --model-config configs/models/local_qwen35-9b-256k-safe.yaml \
  --experiment-config configs/experiments/rsi_v6_external_coach_nothink_batch20.yaml \
  --rsi-model-config configs/models/remote_deepseek_flash_rsi.yaml \
  --workers 20 --steps 100 --wall-time 1500 \
  --output results/rsi-codebuddy-external-coach-nothink-20261216

.venv/bin/python scripts/analyze_rsi_online.py --run results/rsi-codebuddy-external-coach-nothink-20261216
.venv/bin/python scripts/analyze_tool_errors.py --run results/rsi-codebuddy-external-coach-nothink-20261216
```
