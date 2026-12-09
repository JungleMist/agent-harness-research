# Qwen3.5-4B GEPA 重做实验实施清单

本清单覆盖 Qwen3.5-4B 的 WorkBuddy Office、SpreadsheetBench-2 和 InstructExcel。SpreadsheetBench v1 只在当初用了受影响的 verifier 时复评分。这里的「预期数据」指计划执行数、评分字段、文件和可能的结果形态。实际得分、效果方向、缺分、耗时与费用由本轮记录决定。

## 0. 准备与核对历史产物

- [ ] 从已测试的修复提交启动，记录代码版本、数据与 verifier 版本、模型权重修订、实际服务端点、served context window、温度、请求 seed、搜索 seed 与镜像 ID。所有真实比较臂保留 `context_management`，预留分词余量，主体、摘要和反思请求均不得发生 API 上下文超限。
- [ ] 核对 SSB-2 的历史切分为训练 108、验证候选池 52、测试 137，实际搜索只用 16 道验证题，历史时机面板为 24 题。Office 核对 21/10/19 及来源簇；InstructExcel 核对 10/6/12、生成任务的文件与评分器哈希。新来源簇另建终评面板。
- [ ] 只读归档 `protocol/run_protocol`、split、候选池、验证矩阵、`proposals`、`eval_cache`、预算账本、原始 trial 和日志。逐条写入 `reuse_audit.tsv`，字段包括数据集、实验、臂、种子、任务、重复、候选哈希、机制、原评分路径、证据、处理决定。处理决定使用「保留」「从产物重建」「补派发」「重放搜索」「无证据」。
- [ ] 先从已有原始 trial 找回因路径或元数据提取失败而丢失的分数。核对 trial 的任务和候选身份、评分器、模型与采样条件。将重建结果写入新目录，保留原始失败账本及映射。预算点若能从可信轮次和验证记录证明，则离线重建。证据不足的点记缺失。
- [ ] 在 Office 实际 WorkBuddy 环境执行 dry-run，核对生成的 `model.yaml`、最终请求与模型服务日志。固定 seed 的接受条件是出站请求确实携带该值，且端点确认支持它。WorkBuddy 或端点无法支持时，另开目录执行未固定采样协议，并将校准、搜索和终评都设为该条件。重复请求仍可能波动。

预期数据为一份历史运行处置表、一份环境与模型证据记录、两套固定切分及受影响任务清单。进入推理阶段前，先完成离线测试与目标环境的首对验收。历史目录用只读路径，以下 `R` 是新输出根。

```bash
PY=.venv/bin/python
R="$PWD/results/gepa-qwen4b-rerun-20261209"
SSB="$PWD/datasets/spreadsheetbench-v2"
BASE="$PWD/configs/experiments/gepa_v1_qwen4b_featherless.yaml"
"$PY" scripts/run_gepa_office.py --dry-run --evaluation-seed 42
```

## 1. P0 · 独立重复与噪声带

| 实验 | 预期派发 | 预期数据与验收 |
|---|---:|---|
| Office C₀ 固定 seed 校准 | **16** 个逻辑执行，8 道训练题、8 个来源簇、每题 2 次。先做首题 2 次，再做余下 14 次 | 每次记录真实请求、trial 路径、时间、连续 reward、交付状态、调用与 token、物理 attempts。输出 8 行配对及分母，报告三题批大小的 reward 噪声带。计划上限 8 个可配对簇。 |
| SSB-2 B 机制 C₀ 校准 | 同样规划 **16** 个逻辑执行；经核验的历史固定种子配对可沿用，补派发范围由历史处置表决定 | 输出严格通过、修改准确率、回归准确率、连续均值各自的配对数与噪声带；搜索门控使用四题批大小对应的连续均值噪声带。A 机制如需校准，单列数据和预算。 |
| Office 未固定 seed 校准（固定 seed 不可用时） | **16** 个逻辑执行的独立替代队列，与固定 seed 队列分开 | 记录请求中 seed 缺省，以及 R1/R2 使用相同解码条件并独立派发的证据。只向同条件搜索提供噪声带。 |

- [ ] 首对必须各有独立 trial、请求证据和可用评分。相同文本通过两个执行 ID 得到两次真实派发。遇到基础设施故障时，同一逻辑 ID 使用新的 `attempt-000N`，确认第二次派发，再检查成功后恢复时没有新增 trial。
- [ ] 每个逻辑执行最多两次物理尝试。缺少任何一轮评分，该题对应指标记配对缺失。两数据集都完整派发时共 32 个逻辑执行，物理尝试硬上限 64。首对包含在 32 次内。
- [ ] 生成并核对 `prepare/calibration_manifest.json`、`prepare/cache_acceptance/first_pair_<dataset>.json`、`calibration/{dispatch.jsonl,calibration_ledger.json,denominators.json,calibration_report.json}`。进入 G2 前至少有一批大小的独立有效配对（Office 3、SSB-2 4），报告实际簇数。8 簇仍是先导噪声估计。

```bash
"$PY" scripts/gepa_calibration_plan.py --summary \
  --write "$R/prepare/calibration_manifest.json"

# 依处置表选择 office 或 ssb2。已有完整 SSB-2 校准时可直接核对旧证据。
D=office
"$PY" scripts/run_gepa_calibration.py --run-dir "$R" --dataset "$D" \
  --stage first-pair --blocks 1 --max-attempts 2
"$PY" scripts/run_gepa_calibration.py --run-dir "$R" --dataset "$D" --verify-first-pair
"$PY" scripts/run_gepa_calibration.py --run-dir "$R" --dataset "$D" \
  --stage remaining --blocks 2 --max-attempts 2
"$PY" scripts/run_gepa_calibration.py --run-dir "$R" --report
"$PY" scripts/gepa_calibration_report.py --run-dir "$R"
```

未固定采样时，在单独的 `R` 用 `gepa_calibration_plan.py --office-unseeded`，Office 单独搜索用 `--unseeded`，终评用 `--office-unseeded`。旧 SSB-2 校准如需沿用，应保留旧报告和配对核验记录及其摘要，避免将旧账本直接放入新协议目录。

## 2. H1 · 严格单批与补批门控

- [ ] 每个数据集以 42 为首个搜索种子，共用 C₀、任务表、固定请求采样条件、轨迹反馈、反思器、活跃验证集、定向改写及提案上限。两臂统一关闭 merge。G1 为 `strict`，G2 为 `second_batch`。SSB-2 以首次 Bash 后注入作为本节机制，与 P0 的 B 校准一致。
- [ ] G2 第一批有效配对低于 50%，或父子分差进入已冻结噪声带时，最多补一批同样大小、与首批来源簇不重叠的题。合并覆盖至少 50%。Office 使用 reward。SSB-2 先比较二元 reward，平局进入连续均值判断。预算不足或配对不足时保留父候选，记录触发原因与实际评估数。
- [ ] 先跑同一数据集的 G1/G2 一对。若 G2 实际从未触发，保留该事实及有效覆盖。若旧 G2 用旧噪声带作过决策，或续跑变更了补批，按成对运行重做对应种子。可证实未受影响的 G1 可作历史对照记录。若重做改变了共同采样条件、版本或评分口径，两臂统一重跑。
- [ ] SSB-2 分阶段使用 `run_gepa_experiment.py --phase search`。从基线 YAML 派生 G1/G2 配置，把 `agent_config` 设为 `gepa_swe_timing_b.yaml`，另一 timing profile 设为 `gepa_swe.yaml`。这里输出目录的 A 只是 runner 的主臂目录，实际机制读取配置。两配置顶部写 `evaluation_seed: 42`，在 `search` 写 `max_candidates: 8`、`max_eval_calls: 64`、`enable_merge: false`、`budget_checkpoints: [0, 32, 64]`。G2 另写 `gate_mode: second_batch` 和 `second_batch.noise_band.continuous`，只接受校准报告中 `ssb2/continuous_mean` 的 `half_width`。
- [ ] Office 分别执行 `run_gepa_office.py --phase search --search-seed 42 --evaluation-seed 42 --budget 64 --candidates 8 --update-mode targeted --budget-checkpoints '[0,32,64]'`，用独立的 `--output`。G1 增加 `--gate-mode strict`。G2 增加 `--gate-mode second_batch --second-batch "$OFFICE_GATE"`。其中 `OFFICE_GATE` 是含 `trigger_valid_fraction: 0.5`、`required_coverage: 0.5` 和 `noise_band.reward` 的 JSON，阈值及配置冻结前保存校准报告摘要。
- [ ] 用 `gepa_h1_report.py --dataset ssb2|office --g1 ... --g2 ... --run-dir "$R"` 汇总。锁定前只看训练和活跃验证集。记录每轮父子哈希、首批与补批任务/簇、曝光、有效配对、三项分数、接受决定、停止原因。终评后输出 G1−C₀、G2−C₀、G2−G1 三组同题差。

| 实验 | 预期数据 |
|---|---|
| SSB-2 H1 | 2 个分支 × 1 个种子，最多 **128** 次新增计费任务评估，另有 **32** 次初始验证（2×16）。每臂最多 8 次提案。每臂输出验证矩阵、门控日志、实际预算点与锁定候选；三臂历史终评按 137 题、每臂 1 次计 **411** 次。 |
| Office H1 | 同样最多 **128** 次新增评估，另有 **20** 次初始验证（2×10）。每搜索最多 8 次提案。另报验证连续 reward、配对覆盖和补批开销；三臂历史终评按 19 题、每臂 1 次计 **57** 次。 |

以上搜索预算排除准入审计、初始验证和反思请求。若两支最终都锁定 C₀，输出相同哈希与选型结果。只有独立终评执行才用于估计重跑波动。

## 3. H2 · 定向改写与整包改写

- [ ] 每个数据集采用同一个预先登记的门控策略。要重复历史 G2 实验时，两方法共同使用本轮校准噪声带。H1 若得出后续应该固定 G1 的决策，另起两方法 G1 比较。保留同一初始文本、曝光与可写槽位定义、反思模型和 token 上限，禁用 merge。
- [ ] 先验收 targeted/whole_pack 的种子 42 配对，再运行 43、44。两方法独立目录，搜索 seed 改变时请求 seed 保持一致。SSB-2 从 H1 的同一种配置复制两份，仅改 `search.update_mode`，顶部 `search_seeds: [42, 43, 44]`。先传 `--seeds 42`，完成后在同目录传 `--resume --seeds 43 44`。
- [ ] Office G2 使用下列脚本读取校准报告。若 SSB-2 或 Office 只有预算曲线字段的问题，优先离线修复。确有策略混用、补批错位，或改变了实际门控阈值时，重做对应方法与种子的配对。每个预算点保留候选实际成本和有效覆盖，未达到的点留空，`end` 另报。
- [ ] 比较 targeted−whole_pack 的配对验证增量、成本与曝光。哪些轮次只见到一个可写槽要明确记录。若继续比较留出质量，先冻结每对候选，三种子逐种子两臂共同面板。已有选择只支持历史面板复制。

```bash
CAL="$R/calibration/calibration_report.json"
"$PY" scripts/run_gepa_h2_office.py --calibration-report "$CAL" \
  --run-root "$R/h2/office" --seeds 42
"$PY" scripts/run_gepa_h2_office.py --calibration-report "$CAL" \
  --run-root "$R/h2/office" --seeds 43 44
"$PY" scripts/gepa_h2_report.py --dataset office --run-dir "$R"
"$PY" scripts/gepa_h2_report.py --dataset ssb2 --run-dir "$R"
```

| 实验 | 预期数据 |
|---|---|
| SSB-2 H2 | 2 方法 × 3 种子 = 6 个搜索，最多 **384** 次新增评估、**96** 次初始验证、48 次提案。每个搜索输出 0/32/64/end 预算候选、验证分、配对分母、曝光、实际任务和反思成本。两臂历史 137 题分别按 3 种子、1 次重复计，最多 **822** 次终评。 |
| Office H2 | 同样最多 **384** 次新增评估、**60** 次初始验证、48 次提案。预期主分为连续 reward，预算点同时记录各方法实际达到的次数。两臂历史 19 题、3 种子、1 次重复共 **114** 次终评。 |

## 4. H3 · SSB-2 固定文本与独立搜索

- [ ] **固定文本。** 先验证历史 B 的 `c4` 哈希及实际只改了提醒槽。运行 A(C₀)、A(c4)、B(C₀)、B(c4)，以任务为执行块，记录预排臂次序及实际开始时间。每个任务两个重复，先算同题同重复的差，再按题和来源簇汇总。未触发提醒的正常完成任务留在对应分母。
- [ ] **独立搜索。** A/B 使用同样的推理采样、搜索种子、门控、初始文本、反馈和预算。可恢复已准入且协议一致的旧搜索。新搜索运行 `--phase search-both` 先锁定两臂，再以 `A0/A1/B0/B1` 做独立终评。输出基线差 B₀−A₀、两臂各自增量和差中差。
- [ ] 核对首次查看/Bash、出站提醒、首次写入和提交的时间顺序。记录实际曝光、截断情况和未触发原因。固定文本与独立搜索各用独立实验目录。若旧账本能验证候选和试次身份，补齐缺失臂或 trial 即可。

```bash
"$PY" scripts/run_gepa_h3_fixed_text.py --run-dir "$R/h3/fixed_text" --plan
"$PY" scripts/run_gepa_h3_fixed_text.py --run-dir "$R/h3/fixed_text" \
  --execute --report --workers 2 --max-attempts 2

# H3_CONFIG 为从 BASE 派生且显式固定 evaluation_seed: 42 的配置。
"$PY" scripts/run_gepa_experiment.py --dataset "$SSB" --experiment-config "$H3_CONFIG" \
  --output "$R/h3/independent_search" --phase search-both --seeds 42 --workers 2
```

| 实验 | 预期数据 |
|---|---|
| H3 固定文本历史面板 | 24 题 × 4 臂 × 2 次 = **192** 个逻辑执行，物理尝试最多 384。预期文件 `plan.json`、192 个执行账本、`fixed_text_report.json`，含实际四臂共同计分分母、曝光和差中差。该面板已揭盲。 |
| H3 独立搜索 | 按基线 2 臂 × 1 种子 × 128 上限，最多 **256** 次新增搜索评估和 **32** 次初始验证，两臂各 4 道准入题另计。四臂独立终评按 24 题 × 4 × 2 = **192** 次。只验证旧搜索候选时，记为历史复制。 |

## 5. 逐任务终评与补分

- [ ] 用 arms JSON 登记标签、机制与候选绝对路径。SSB-2 的机制值为 `A` 或 `B`，Office 为 `office`。省略 `candidate` 表示相应运行器内置的 weak C₀。非 weak 对照使用显式候选文件。
- [ ] 先只生成 `locked_plan.json`，核对候选哈希、任务和簇、每行重复和预测行数，再在同一命令加 `--execute --report`。需要重看统计时仅加 `--report`。合格旧 trial 的补录必须能追溯实际候选与协议，单纯同名的历史账本不足以复用。
- [ ] 新面板用 `--split-file`。SSB-2 自定义任务目录可用 `--dataset-root`。自定义 manifest 需含 `test` 和 `tasks[task].cluster_id`（Office 为 `cluster`）；选择 `h3_panel` 时也需有对应键。用来源簇、工作簿/输入哈希和 Office source_case 验证既无已知暴露也无跨划分重复。新面板任务数用 N 表示，预期行数 = N × 臂数 × 重复数 × 搜索种子数，以锁定计划为准。
- [ ] 最终统计对每个主终点使用共同比较集合，报告各臂执行数、可评分数、配对数、来源簇数、差值、95% 簇区间和赢输平。SSB-2 同时给二元通过率、修改准确率、回归准确率；Office 给连续 reward。列出未得分原因与缺失上下界、最大影响簇的敏感性、各搜索种子结果及实际耗时/调用/费用覆盖。单次重复的旧面板结果标记为历史探索性复现。

```bash
"$PY" scripts/run_gepa_final_eval.py --dataset ssb2 --arms "$ARMS" \
  --panel h3_panel --repeats 2 --evaluation-seed 42 \
  --output "$R/final/h3" --workers 2 --max-attempts 2
# 计划验收后，以上命令分别追加 --execute --report 或仅追加 --report。
```

预期数据为每个比较一份锁定计划、逐执行账本、配对分数及终评报告。H1/H2 与 H3 的终评预算分别列在对应实验下，属于条件性执行成本。只有同题、同候选、同机制、同模型、同评分、同采样条件且重复目的允许时才共享 trial。

## 6. InstructExcel 与 SpreadsheetBench v1

| 实验 | 实施步骤和预期数据 |
|---|---|
| **InstructExcel Qwen4B weak A/B 时机补测** | 历史 A 的 12 题和两个审计均保留。先核验同一切分、评分器、候选哈希、端点与 B 准入记录。需要估计时机差时，在可核对的运行目录副本用 `run_gepa_experiment.py --phase h3 --resume` 补 B 搜索和预定共同面板。B 新搜索最多 **128** 次新增评估、初始验证 **6** 次、最多 8 次提案。若历史 `h3_panel` 包含全部 12 题，B 的 C₀ 与新文本合计最多 **24** 次留出执行；同文本复用时最多 12 次。按实际面板 N 核对 `2×N` 上限。输出 B 验证矩阵、锁定哈希、逐题交付和严格通过、修改/保留准确率。若要在全 12 题上独立四臂运行，另计 **48** 次（1 次重复）。 |
| **InstructExcel 评分复核** | 对保存的 `output.xlsx` 用锁定评分器重评分，逐题对应旧结果。先复核历史 A 的 12 个留出工作簿。预期输出 12 行三指标对照、缺提交数、格式差异和验证候选排序。只有实际改变门控或选型的搜索才需要重做。若评分口径需要新增目标格其他属性保留，另冻结新指标并报告旧口径的结果。 |
| **SpreadsheetBench v1 受影响基线** | 先按已保存的生成任务快照标识是否用了旧验证器或不满足隔离要求的容器。用修复后的独立生成目录，在目标 Docker 环境预验收 Oracle、正常提交、普通脚本错误及隔离不成立四种情形。若影响成立，设受影响题数为 K，先对现有 K 份 `solve.py` 复评分，预期 K 行逐题及 `Σ cases(task)` 行逐例记录，含 hard/soft、旧新差异和基础设施失败。缺少可归属提交的任务才重跑 agent。 |

## 发布前签出

- [ ] 校准噪声带与下游门控的模型、机制、采样和指标一致。已揭盲复现与新来源泛化各有对应的执行表。
- [ ] 从原始 trial 和搜索账本可以重建每张主表。总派发数、重复、重试、无分和上下文配置错误均有独立分母。
- [ ] 区间较宽或保护指标下降时如实报告。预期数据表中的数量是预算和验收口径，不能用计划中的 N 代替实际配对题数。
