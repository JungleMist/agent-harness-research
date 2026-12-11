# GEPA 原子编辑进一步实验实施清单

本清单对应工作树 `/home/sujunhang/gepa-further-research`（分支 `gepa-further-research`，基线提交 `00cd985`，`third_party/mini-swe-agent` 为 `a83fcae`）。内容依据研究计划与本地代码及离线核验产物整理。表中的「预期数据」指计划派发量、配额上限、必需输出文件、关键字段及分支触发条件；实际通过率、配对差、耗时、token 与费用以实测运行产物为准。

## 0. 工作树环境、数据集清单与推理并发分配

- [ ] **禁止操作主目录**：`/home/sujunhang/agent-harness-research` 仅作为工作树与数据集只读来源，所有准备、代码修改与后续运行均在 `/home/sujunhang/gepa-further-research` 执行，不修改或重启主目录正在运行的实验。
- [ ] **环境与上下文安全约束**：所有真实推理配置均保持 `context_management` 开启，使用 `max_input_tokens: 232000` + `max_output_tokens: 8192 = 240192 <= 256000`（预留 >15k tokens 分词余量，严禁出现 API 上下文超限）。Harbor 容器镜像为 `spreadsheetbench-v2-harbor:env-63dc7cb9cbb5b1eb`。
- [ ] **启动前服务端点与并发自检**：主实验前检查 `curl -s http://127.0.0.1:8001/v1/models`（9B）及 `ps -ef | grep -E 'run_gepa|run_skillopt|run_benchmark|harbor'`，确认端口、权重量化/路径与同机共享进程负载。

### 数据集与划分清单

| 数据集 / 清单路径 | 题目 / 簇数 | 用途与说明 |
| --- | ---: | --- |
| `datasets/instructexcel-workbook-atomic` + `configs/splits/instructexcel_atomic_historical_split.json` | 28 题 / 20 簇 | 从主目录复制并同步新版 `atomic_grade.py`。训练 10 题 / 8 簇（准入 + 单种子搜索）、活跃验证 6 题 / 5 簇（完整面板）、历史测试 12 题 / 4 簇（仅用于回归复核）。 |
| `datasets/atomic-workbook-heldout-v1` + `configs/splits/atomic_heldout_v1_panel.json` | 16 题 / 16 簇 | 因服务器无原始 `InstructExcel` 原始库缓存，独立生成的全新工作簿留出面板（`font` / `fill` / `alignment` / `dual_constraint` 各 4 题，每题含跨表公式与预设字体/对齐/边框样式）。**结论严格限定为新编原子工作簿任务。** |
| `datasets/atomic-workbook-dev-supplement-v1` | 4 题 / 4 簇 | 开发集双约束补充题（`awd-dual-01..04`），仅当 9B 准入通过 `>= 7/8` 接近饱和时启用补测，严禁在留出阶段读取。 |
| `datasets/mini-dataset` | 30 题 | 从主目录复制，用于本地 `pytest` 与 `--smoke` 工程回归。 |

### 服务器资源与并发分配表

| 推理服务 | 端点与 GPU 拓扑 | 总并发容量 | 本工作树阶段并发配额 | 资源使用守则 |
| --- | --- | ---: | --- | --- |
| **Qwen3.5-9B（独享）** | `http://127.0.0.1:8001/v1`（TP=2, DP=2, `max_num_seqs=16`） | **32 并发** | 准入 `--workers 8`；搜索 `--workers 8`；终评 `--workers 16`（硬上限 `<= 32`） | 主实验单元（`configs/experiments/gepa_atomic_qwen9b_a.yaml`）优先使用。搜索每批仅 4–6 题，`--workers 8` 即可打满单批并行；终评 16 题按题交错执行，`--workers 16` 占总并发 50%，兼顾 Harbor Docker 容器 CPU/I/O 与低排队延迟。 |
| **Qwen3.5-4B（非独享）** | `http://127.0.0.1:8000/v1`（TP=1, DP=4, `max_num_seqs=16`） | **64 并发（共享）** | 准入 `--workers 8`；搜索 `--workers 6`；终评 `--workers 8`（硬上限 `<= 16`） | 第二实验单元（`configs/experiments/gepa_atomic_qwen4b_a.yaml`）使用。**因端口 8000 与同机其他实验共享**，本工作树严格将并发限制在总容量的 25% 以内（`<= 16`）；启动前需确认同机活跃 worker 总数不使全机超过 48/64 并发，且终评必须按题交错运行以抵消共享吞吐波动。 |

---

## 1. 阶段一 · 评分诊断离线回放与新来源终评面板锁定

本阶段完全离线执行（**主体推理 0 次**），已在工作树准备期完成首轮生成与校验；开跑前可复核产物与 `pytest`。

- [ ] 核对 `results/offline_verification/day1_historical_grading_replay.json`，确认历史 12 题三项原指标 100% 一致，且 3 道字体失败题 `target_style_preservation == 0.0` 并稳定产出 `target_font_other_attributes_overwritten`。
- [ ] 核对 `results/offline_verification/panel_overlap_check.json` 与 `new_panel_grader_fixtures.json`，确认 16 题新留出面板与历史 28 题及 4 题开发补充集零重叠、4 类夹具全部通过。
- [ ] 核对 `results/offline_verification/day1_9b_error_alignment.json`，确认历史 9B SWE-agent 的 `Unterminated string` 故障链已完成对齐且出站净化修复通过单测。

```bash
cd /home/sujunhang/gepa-further-research
.venv/bin/python scripts/prepare_atomic_heldout_panel.py
.venv/bin/python scripts/replay_atomic_grading.py
.venv/bin/python scripts/diagnose_9b_tool_errors.py
.venv/bin/python -m pytest -q tests/unit/test_gepa_engine.py tests/unit/test_gepa_context.py   tests/unit/test_gepa_calibration.py tests/unit/test_swe_agent_harness.py   tests/unit/test_module_parity.py tests/unit/test_composition.py   tests/unit/test_gepa_further_research.py tests/integration/test_workbook_task_adapters.py
```

| 实验 / 核验项 | 计划派发 | 预期数据与验收标准 |
| --- | ---: | --- |
| 历史 12 题评分与诊断回放 | **0** 次主体推理 | 生成 `day1_historical_grading_replay.json`：12/12 与原分数一致（严格通过 6/12、修改均值 81.94%、保留均值 100.00%）；`ie-04454`/`ie-06201`/`ie-06924` 的 `target_style_preservation == 0.0` 且带 `target_font_other_attributes_overwritten`；6 道通过题均为 `1.0`。 |
| 新编 16 题留出面板 + 4 类夹具 | **0** 次主体推理 | 生成 `datasets/atomic-workbook-heldout-v1`（16 题 / 16 簇）、`configs/splits/atomic_heldout_v1_panel.json`、`panel_overlap_check.json`（哈希重叠 0、最大工作表名 Jaccard `< 0.5`）及 `new_panel_grader_fixtures.json`（16 题 × 4 夹具 = 64 项全部通过）。 |
| 9B SWE-agent 故障离线对齐 | **0** 次主体推理 | 生成 `day1_9b_error_alignment.json`：定位 `max_output_tokens=4000` 截断导致 `FormatError` 后 `ResearchSweModel.prepare_messages_for_api` 携带非法 JSON `tool_calls` 重查触发 vLLM HTTP 400（81 条错误轨迹、`live.log` 36 次、`resume.log` 44 次）；修复后 `all_sanitized_clean == true`。 |
| 离线单测与集成测试 | **0** 次主体推理 | 72 项离线测试全过（12 项 Docker opt-in 跳过），无 `src/gepa/` 非 stdlib 导入违规。 |

---

## 2. 阶段二 · 独立执行标识验收与处理能力地板准入

使用 `configs/experiments/gepa_atomic_qwen9b_a.yaml`（单臂 A，`after_first_view_xlsx`，`configs/prompts/gepa_atomic_c0.yaml`）在 8 个不重叠训练簇上执行准入与标识验收。

- [ ] 先运行 `--plan-only` 锁定 `admission_plan.json`，确认选中 8 道各来自不同训练簇的题目（`ie-04387`, `ie-04153`, `ie-06229`, `ie-00734`, `ie-00954`, `ie-01011`, `ie-01253`, `ie-03411`）及 9 条逻辑执行（首题含 `r1`/`r2`）。
- [ ] 执行 `--execute --report --workers 8`，核对 `/v1/models` 端点快照中权重路径与 `max_input_tokens + max_output_tokens <= max_model_len`。
- [ ] 核对 `identity_check.json` 与 `admission_report.json`：首题两次不同 `execution_id` 必须对应两条独立 Harbor trial 与不同时间戳，且对 `r1` 再次调用 `run_attempt` 时新增派发数为 `0`。
- [ ] 根据 `recommended_next_action` 决定分支：
  - `proceed_to_search`：8 题全部可评分、`delivered_tasks >= 7` 且严格通过 **3–6/8**，冻结 9B 进入阶段三；
  - `supplement_dev_dual_constraint`：若通过 `>= 7/8`，用 `datasets/atomic-workbook-dev-supplement-v1` 补测双约束任务再定界；
  - `trigger_27b_fallback`：若通过 `< 3/8`（模型能力地板不足），按预定顺序启用 `configs/experiments/gepa_atomic_qwen27b_fallback_a.yaml`（最多额外 12 次派发、30 分钟）重做准入；
  - `fix_infra_or_context_error`：若出现工具、端点或上下文配置异常，修复公共路径后重验。

```bash
cd /home/sujunhang/gepa-further-research
OUT_ADM="$PWD/results/gepa-atomic-qwen9b-20261209/admission"

.venv/bin/python scripts/run_gepa_atomic_admission.py   --experiment-config configs/experiments/gepa_atomic_qwen9b_a.yaml   --dataset datasets/instructexcel-workbook-atomic   --output "$OUT_ADM" --plan-only

.venv/bin/python scripts/run_gepa_atomic_admission.py   --experiment-config configs/experiments/gepa_atomic_qwen9b_a.yaml   --dataset datasets/instructexcel-workbook-atomic   --output "$OUT_ADM" --workers 8 --max-dispatches 12 --timebox-minutes 30 --execute --report
```

| 实验 | 计划逻辑执行 / 物理上限 | 现场时间盒 | 预期数据与验收标准 |
| --- | ---: | ---: | --- |
| 9B × mini-SWE 准入与标识验收（Port `8001` 独享，8 workers） | **9** 逻辑执行（8 题，首题 2 次）/ 硬上限 **12** 物理派发 | **30 分钟** | 产出 `admission_plan.json`、`endpoint_snapshot.json`、`identity_check.json`（`resume_idempotent_verified: true`）、`dispatch_ledger.json`、`admission_report.json`；预期 `scorable_tasks == 8`、`delivered_tasks >= 7`、`3 <= strict_passes <= 6`，并给出 `mean_wall_seconds` 及对阶段三/四的预计墙钟投影。 |
| （条件）27B 备用模型准入 | 最多 **12** 物理派发 | **30 分钟** | 仅当 9B `strict_passes < 3` 时触发；需先确认备用端点端口与权重，验收标准同上。 |

---

## 3. 阶段三 · 单种子受限预算 GEPA 搜索

冻结通过准入的模型后，使用 seed 42 运行单臂 A 搜索，固定关闭 merge（`enable_merge: false`）、严格单批门控（`gate_mode: strict`）、按簇采样 4 题训练小批（`sample_by_cluster: true`, `min_paired_tasks: 3`）、完整 6 题验证档案（`require_full_validation_panel: true`）与无泄漏任务可见诊断。

- [ ] 启动前根据阶段二实测 `projected_search_minutes` 检查 120 分钟时间盒：若预计超出 120 分钟，**在锁定搜索前**将配置文件中的 `search.max_candidates` 从 `3` 调至 `2`；若仍可能超时则提前停止并保留阶段结果与原因。
- [ ] 先运行 `--dry-run` 确认加载 `instructexcel_atomic_historical_split.json`（10 train / 6 val_active）与 `gepa_atomic_c0.yaml`，再执行 `--phase search`。
- [ ] 搜索过程中仅观察训练反馈与 6 题活跃验证集，严禁查看新留出面板结果。

```bash
cd /home/sujunhang/gepa-further-research
OUT_EXP="$PWD/results/gepa-atomic-qwen9b-20261209/experiment"

.venv/bin/python scripts/run_gepa_experiment.py   --experiment-config configs/experiments/gepa_atomic_qwen9b_a.yaml   --dataset datasets/instructexcel-workbook-atomic   --output "$OUT_EXP" --phase search --workers 8 --dry-run

.venv/bin/python scripts/run_gepa_experiment.py   --experiment-config configs/experiments/gepa_atomic_qwen9b_a.yaml   --dataset datasets/instructexcel-workbook-atomic   --output "$OUT_EXP" --phase search --workers 8 --seeds 42
```

| 实验 | 计划评估与物理上限 | 现场时间盒 | 预期数据与验收标准 |
| --- | ---: | ---: | --- |
| 9B × mini-SWE 单臂 A 搜索（seed 42，Port `8001` 独享，8 workers） | 初始验证 **6** 次 + 搜索最多 **32** 次（`<= 38` 逻辑评估）/ 硬上限 **42** 物理派发，最多 **3** 个提案 | **120 分钟** | 产出 `seed_42/A/search/{search_state.json,candidate_pool.json,validation_matrix.json,locked_selection.json,locked_candidate.json,search_cost.json}`、`seed_42/A/reflection_cost.json` 与 `seed_42/A/trials/dispatch_ledger.json`。每轮记录父子哈希、4 个不重叠训练簇、曝光槽位、共同配对数（`<3` 必拒）、验证对比（对 `C₀` 与父候选胜负平与 `target_style_preservation`）、拒绝原因及预算不足整批停机原因；验证集中严禁因个别候选缺分而缩水（始终保持 6/6 共同验证题）。 |

---

## 4. 阶段四 · 锁定新来源面板配对终评与零剂量回退

在同一模型与单臂 A 机制下，按题交错运行 `C₀` 与锁定的 `C*`。必须先生成并核查 `locked_plan.json`，确认哈希、任务列表、顺序与预算后再追加 `--execute --report`。

- [ ] 生成 `arms.json` 指向 `C₀`（`candidate: null`）与阶段三产出的 `seed_42/A/search/locked_candidate.json`；若准入耗时投影显示 16 对（32 次）可能超出 60 分钟，**在锁定 `locked_plan.json` 前**将 `configs/splits/atomic_heldout_v1_panel.json` 复制并裁剪为每层 3 题（共 12 对 / 24 次）。
- [ ] **零剂量分支（`C* == C₀`）**：若搜索最终选回 `C₀`，`run_gepa_final_eval.py` 自动识别双臂哈希一致并切换为 `zero_dose_deployment: true`，仅抽取每层 1 题（共 **4 题 × 2 次 = 8 次派发**）做独立 `C₀` 重跑波动诊断（占用本阶段预算，不跑无意义的全量同文本重复）。
- [ ] （可选回归检查）如需核对旧 12 题回归稳定性，另建独立输出目录传入 `--split-file configs/splits/instructexcel_atomic_historical_split.json --dataset-root datasets/instructexcel-workbook-atomic`（单列结果，不混入新来源结论）。

```bash
cd /home/sujunhang/gepa-further-research
OUT_EXP="$PWD/results/gepa-atomic-qwen9b-20261209/experiment"
OUT_FINAL="$PWD/results/gepa-atomic-qwen9b-20261209/final_new_panel"
ARMS="$PWD/results/gepa-atomic-qwen9b-20261209/arms.json"

.venv/bin/python -c "import json; from pathlib import Path; Path('$ARMS').write_text(json.dumps({'C0': {'mechanism': 'A', 'candidate': None}, 'C_star': {'mechanism': 'A', 'candidate': '$OUT_EXP/seed_42/A/search/locked_candidate.json'}}, indent=2))"

# 第一步：仅锁定计划并检查哈希、交错顺序与是否触发零剂量分支
.venv/bin/python scripts/run_gepa_final_eval.py   --dataset atomic   --experiment-config configs/experiments/gepa_atomic_qwen9b_a.yaml   --dataset-root datasets/atomic-workbook-heldout-v1   --split-file configs/splits/atomic_heldout_v1_panel.json   --arms "$ARMS"   --output "$OUT_FINAL"   --workers 16 --max-dispatches 36 --timebox-minutes 60

# 第二步：确认 locked_plan.json 无误后执行与出表
.venv/bin/python scripts/run_gepa_final_eval.py   --dataset atomic   --experiment-config configs/experiments/gepa_atomic_qwen9b_a.yaml   --dataset-root datasets/atomic-workbook-heldout-v1   --split-file configs/splits/atomic_heldout_v1_panel.json   --arms "$ARMS"   --output "$OUT_FINAL"   --workers 16 --max-dispatches 36 --timebox-minutes 60 --execute --report
```

| 实验 / 分支 | 计划派发 / 物理上限 | 现场时间盒 | 预期数据与验收标准 |
| --- | ---: | ---: | --- |
| 新来源 16 题锁定配对终评（`C₀` vs `C*`，按题交错，16 workers） | **32** 逻辑执行（16 对，或降配至 12 对 = 24 次）/ 硬上限 **36** 物理派发 | **60 分钟** | 产出 `locked_plan.json`、`config_snapshot/`、`dispatch_ledger.json`、`per_task_pairs.csv`、`final_report.json`。报告必须同时包含：已派发与共同可计分双分母、`joint_scoring_coverage`、严格通过赢/输/平与配对差、`cluster_ci_pp`、二元缺分最坏上下界 `missing_bounds_pp`、留一簇敏感性 `leave_one_cluster_out`、修改准确率、非目标单元格保留（`regression_accuracy`）、目标格非目标属性保留（`target_style_preservation`）、五类结局分布（`strict_pass`/`wrong_result`/`missing_output`/`invalid_output`/`infrastructure_missing`）、步骤/token/墙钟与 `context_overflow_count == 0`。 |
| （分支）零剂量部署波动诊断（`C* == C₀`） | **8** 逻辑执行（4 分层题 × 2 次独立 `C₀`） | 占用 60 分钟内 | `locked_plan.json` 标记 `zero_dose_deployment: true`，输出 4 题独立重跑一致率与波动基线，记录零剂量部署结论。 |

---

## 5. 阶段五（条件推进）· 推进门槛判读、第二组合复制（共享 4B / 9B SWE-agent）与总预算汇总

仅当阶段四 `final_report.json` 中 `advancement_gate.passed == true` 时，才将完全相同的协议复制到第二个可用组合（`Qwen3.5-4B × mini_swe` 或已修复错误的 `Qwen3.5-9B × swe_agent`）。否则先依据错误分布与验证/留出分歧调整反馈或选择规则中的单处假设。H2（定向 vs 整包）与 H3（时机交互）在本轮暂缓，待主实验产出可复制正增量后再启。

### 推进门槛核对表（自动计算于 `advancement_gate`）

1. `joint_scoring_coverage >= 0.90`（16 题时至少 15 对共同可评分；12 题时至少 11 对）；
2. `net_strict_pass_gain >= 2` 且净胜题来自 `>= 2` 个不同来源簇（`net_strict_gain_clusters >= 2`）；
3. `leave_one_cluster_out.all_positive == true`（去掉任一工作簿簇后方向仍为正）；
4. `non_target_regression_drop_le_5pp == true` 且 `target_style_preservation_drop_le_5pp == true`（两项保留平均降幅均不超过 5 个百分点）。

### 第二组合复现命令参考（达标后启用）

- **组合 B（共享 64 并发 Qwen3.5-4B × mini-SWE，严格限流 `--workers <= 8`）**：
  - 将上述命令中的 `--experiment-config` 替换为 `configs/experiments/gepa_atomic_qwen4b_a.yaml`，并发参数改为：准入 `--workers 8`、搜索 `--workers 6`、终评 `--workers 8`。启动前必须先检查端口 `8000` 同机其他实验占用的 worker 数。
- **组合 C（独享 32 并发 Qwen3.5-9B × SWE-agent）**：
  - 将 `--experiment-config` 替换为 `configs/experiments/gepa_atomic_qwen9b_sweagent_a.yaml`，并发参数同 9B 独享配额（`8 / 8 / 16`）。

### 单实验单元全周期总预算与预期产出汇总

| 阶段 | 逻辑评估 / 派发规划 | 物理派发硬上限 | 现场时间盒 | 核心交付与判读目标 |
| --- | ---: | ---: | ---: | --- |
| 1. 数据与离线回放 | 0 | 0 | 离线 | 12 题历史回放、`16` 题新来源面板（+ `4` 题开发补充）、`9B` 故障对齐、`72` 项单测通过 |
| 2. 准入与身份验收 | 9（8 题，首题 2 次） | 12 | 30 分钟 | `admission_report.json`（目标 8/8 可评分、`>=7` 交付、3–6 严格通过） |
| 3. 单种子搜索 | `<= 38`（6 初始验证 + `<= 32` 搜索） | 42 | 120 分钟 | `locked_candidate.json`、`validation_matrix.json`（6/6 完整面板）、`search_cost.json` |
| 4. 锁定新面板终评 | 32（16 对，或零剂量 8 次） | 36 | 60 分钟 | `final_report.json`、`per_task_pairs.csv`、`advancement_gate`（四项门槛自动判读） |
| **主单元合计** | **<= 79** | **<= 90** | **~3.5 小时** | 验证固定注入机制下 GEPA 是否在新编原子工作簿上净提升严格通过且保留非目标/同格属性 |
| （条件）27B 备用准入 | `<= 12` | `+12` | `+30` 分钟 | 仅在主模型未过能力地板时启动 |
