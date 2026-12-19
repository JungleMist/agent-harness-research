# CodeBuddy Code 2.109.3 接入验证

2026-12-11。已注册为 `codebuddy` harness（`ResearchCodeBuddyAgent`），采用原生并行执行 + `after_released_batch` 超时停止策略。CodeBuddy 一条模型响应可以派发多个 Bash，原生并发执行时后续命令可能先于前三次超时完成并修改 verifier 将读取的工作区；工作台按模型声明顺序累计 Bash 超时，并在整批工具返回后、下一次模型请求前停止（`after_released_batch`）。

## 实测能力

| 能力 | 实测范围 | 结果 |
| --- | --- | --- |
| 自定义模型路由 | 无外网 Docker，虚拟 key，独立 HOME，显式模型，工具限定为 Bash | 正常任务两次请求均到容器回环地址的 OpenAI chat completions 路径；未覆盖完整工具集、辅助模型及子代理。 |
| 原生执行和关联 | 一个响应请求写文件，下一次请求读取工具结果 | 文件内容为 `verified`。响应的 `tool_use.id`、结果的 `tool_use_id` 和下一次请求的 `tool_call_id` 一致。 |
| 终止原因 | 正常结束、一个模型回合上限 | 正常结束有 `result.success`；达到回合上限时进程退出码仍为 0，结构化结果包含 `error_during_execution` 和 `Max turns (1) exceeded`。 |
| 单命令时限 | Bash 默认和最高时限均为 250 ms；命令先等待 2 s，再写文件 | 超时调用的写入未发生，记录 `interrupted=true`。主动给 shell 发送 SIGTERM 的对照为 `interrupted=false`。两者均可出现 `signal=SIGTERM`。 |
| 连续三次超时 | 单一模型响应依次声明三个超时命令和第四个写文件命令 | 自然运行产生写入并以 success 结束。实时读取 stdout，在第三条中断结果抵达时检查，第四个命令已写入文件；当时只收到一次模型请求。 |
| 原生工具钩子 | 为 Bash 注册同步 PreToolUse、PostToolUse、PostToolUseFailure，记录顺序 | 四次前置钩子均先被调用。第四个成功写入的后置钩子先于三个超时后置钩子完成。 |
| 工作台运行与优化 | Harbor Job、verifier、批量入口、GEPA、SkillOpt | 在同一工作簿上用脚本响应验证了 GEPA 的两种提醒时机与 SkillOpt 技能注入，原生轨迹与 ATIF 曝光记录一致。未评估真实模型收益。 |

实测输出使用白名单保留字段，省略主机路径、请求头、CLI 自带系统提示和会话标识。每个场景有完整的已采集请求摘要和工具输入/结果。正常案例聚合的 CLI `num_turns` 为 4，模型请求为 2，实际工具执行为 1，应分别计数。[六组实测夹具](../../tests/fixtures/codebuddy/2.109.3/) · [全局执行策略](../../src/agent_research/common/execution.py)

## 获取固定版本与复现

从官方 npm 分发包解压到项目缓存即可启动，此次测试未执行 npm 全局安装。CLI 的版本快路径和容器内实际会话均使用该包；Harbor 容器初始化默认依次查找 `.cache/codebuddy-2.109.3/codebuddy.tgz` 与 `.cache/codebuddy-code-2.109.3.tgz`（也可通过环境变量 `CODEBUDDY_ARCHIVE` 和 `CODEBUDDY_LINUX_NODE` 覆盖）。Mac 本地基础检查使用 Darwin arm64、Node v24.17.0；入库夹具均取自 Linux arm64、Node v22.16.0。任务镜像为 `spreadsheetbench-v2-harbor:env-63dc7cb9cbb5b1eb`，本机 ID 为 `sha256:36357318acfb87b8450c01deab7aee91b7cf7bd01767bd8a227898b0733775f3`。

从仓库根目录执行，以下 Node 包适用于 Linux arm64 容器。

```bash
runtime="$PWD/.cache/codebuddy-2.109.3"
mkdir -p "$runtime" "$PWD/.cache/codebuddy-linux-proof"
curl -fL https://registry.npmjs.org/@tencent-ai/codebuddy-code/-/codebuddy-code-2.109.3.tgz -o "$runtime/codebuddy.tgz"
echo "f7495519d831df6292121c5d1b9256c60350256e7aef605a379dfb08953004b4  $runtime/codebuddy.tgz" | shasum -a 256 -c - &&
  tar -xzf "$runtime/codebuddy.tgz" -C "$runtime"
curl -fL https://nodejs.org/dist/v22.16.0/node-v22.16.0-linux-arm64.tar.xz -o "$runtime/node.tar.xz"
echo "eab80cb88f8fda1e65f5e8d0420c9809bdb320b03fd34976ab7161b6e703b910  $runtime/node.tar.xz" | shasum -a 256 -c - &&
  tar -xJf "$runtime/node.tar.xz" -C "$runtime" node-v22.16.0-linux-arm64/bin/node
docker run --rm --network none \
  -v "$runtime:/runtime:ro" -v "$PWD/tests/integration/codebuddy:/test:ro" \
  -v "$PWD/.cache/codebuddy-linux-proof:/proof" \
  -e PATH=/runtime/node-v22.16.0-linux-arm64/bin:/usr/local/bin:/usr/bin:/bin \
  --entrypoint python3 spreadsheetbench-v2-harbor:env-63dc7cb9cbb5b1eb \
  /test/qualify.py --cli /runtime/package/bin/codebuddy --output /proof/reproduction
```

选择新的输出目录以保留每次尝试。若第三次超时可被宿主观察时第四个写入已发生，脚本保存证据并退出 1。时序存在运行间差异，即使单次未观察到额外写入也不足以判定兼容。[验证脚本](../../tests/integration/codebuddy/qualify.py)

## 接入决策

已决定接受 `after_released_batch` 策略：保留 CodeBuddy 原生单响应并发工具执行，由宿主端 `BatchLedger` 按模型声明顺序统计连续 Bash 超时；一旦连续超时达到 3 次，在该批工具全部结算后、下一次模型请求前终止运行并置为 `TimeExceeded`（见 `src/agent_research/agents/codebuddy/events.py` 中的 `PARALLEL_POLICY` 与 `src/agent_research/agents/codebuddy/manifest.py` 中的 `MANIFEST.limits`）。该行为作为 `codebuddy` harness 的固定基础语义，在所有处理组与对照组之间保持一致。

### 时间预算与单请求上限（2026-12-16）

CodeBuddy CLI 2.109.3 的 OpenAI 客户端内置 600 秒单请求 HTTP 超时，超时后 CLI 进程会退出。因此 `agents/codebuddy/session.py` 将单次模型请求（含重试与等待）限制为 540 秒，并把 `DeadlineExceeded`（包括任务墙钟到期与单请求上限到期）转换为 `StopDecision(TimeExceeded)`：宿主向 worker 发送 stop，运行以可评分的 `TimeExceeded` 结束并执行 verifier，而不是抛出 Harbor trial 异常。worker 的本地墙钟计时器延后 30 秒作为后备，避免与宿主的停止握手竞争；若 worker 在请求仍在处理时关闭 stdin，适配器保留已保存的部分轨迹并以 `TimeExceeded` 结束。control 与 RSI 两流使用相同的 harness 语义。

此外，CLI 的 `stream-json` 输出偶尔混入非 JSON 行（如 `可能正确编码: gbk`）；`agents/codebuddy/worker.py:parse_stream_line` 现将这类行写入 stderr 并跳过，而不是以退出码 1 终止整个 trial（此前导致约 1.7% 的历史基础设施错误，2026-12-14 报告已建议修复）。

## GEPA 和 SkillOpt

从项目根目录执行。以下命令只检查任务划分与配置，不调用模型，不生成输出目录。将 `--dry-run` 换成 `--smoke` 可用合成评分走完优化、导出和留出评测流程。真实实验须移除这两个标志，使用独立的新输出目录。

```bash
uv run --locked python scripts/run_gepa_experiment.py \
  --experiment-config configs/experiments/gepa_v1_codebuddy.yaml \
  --dataset datasets/mini-dataset --phase all --dry-run --output results/gepa-codebuddy

uv run --locked python scripts/run_skillopt_experiment.py \
  --experiment-config configs/experiments/skillopt_v1_codebuddy.yaml \
  --dataset datasets/mini-dataset --phase all --dry-run --output results/skillopt-codebuddy
```

- 两个配置沿用各自 v1 实验的划分、优化预算与模型档案。默认 `weak`，可选 `--seed-preset standard` 或 `strong`。真实运行前确认主体和反思模型的实际服务窗口，给原生系统提示、工具定义和分词误差留余量。CodeBuddy 的单题调用上限是 100 次，含摘要。现有 mini-SWE 的对应配置为 50 次，跨 harness 比较时需考虑这个差异。
- GEPA 的 A 组使用 `codebuddy_gepa.yaml`，首次成功查看工作簿后提醒。B 组使用 `codebuddy_gepa_bash.yaml`，首次执行 Bash 后提醒。并行工具按声明顺序挑选触发项，提醒仅出现在下一次请求的对应工具结果中。格式错误与执行失败使用不同的恢复槽。启用 `ssb-tools` 时兼容共享种子中的小写 `bash`，由原生 `Bash` 执行。原始动作保留模型发出的名称，反思记录将两种拼写统一为 `bash`。
- SkillOpt 使用 `codebuddy_skillopt.yaml`，技能可放在 system 或 instance。每次主体请求均在上下文处理完成后记录曝光。查看 `agent/codebuddy.trajectory.json` 的 `info.gepa_context` 或 `info.skillopt_context`，对应信息同步到 ATIF 的 `extra`。两种优化互斥。
- 复用候选时，单题和批量入口均可传 `--gepa-candidate` 或 `--skillopt-skill`。要复现训练时的提示模板，可以配合原实验的 agent 快照和显式 `--model-config` 使用。GEPA 快照为 `config_snapshot/A.yaml` 或 `B.yaml`，候选为 `seed_42/A/search/locked_candidate.json` 或 B 组对应文件。SkillOpt 快照为 `config_snapshot/agent.yaml`，技能为 `seed_42/best_skill.md`。直接指定 CodeBuddy agent 配置时默认使用通用 CodeBuddy 模板，实验的预设种子会选择工作簿模板。
- 独立终评 `scripts/run_gepa_final_eval.py --dataset ssb2` 支持显式 `--experiment-config configs/experiments/gepa_v1_codebuddy.yaml`。使用相应的 `--split-file` 和 `--dataset-root`，在 arms 文件中明确指定 A 或 B。`post_submission_repair` 的 R 组仍仅支持 mini-SWE。

### 回归验证

准备好上文所列运行时以及本机任务镜像后执行下列测试。测试使用脚本响应，不连接模型服务。

```bash
uv run --locked pytest -q tests/unit/test_codebuddy.py
RUN_DOCKER_TESTS=1 uv run --locked pytest -q tests/integration/test_codebuddy_optimizations.py
```

Docker 测试将实验生成的候选和技能经批量快照交给单题子进程，在 `debugging-01-02` 上查看工作簿、复制输入、确认输出并提交。测试检查工具返回码、工作簿交付、请求哈希、曝光和评分回读。脚本没有修复工作簿，二值评分为零符合预期。该验证不能推断真实模型的优化收益。

### 2026-12-14 Qwen3.5-9B 上下文优化实验

本轮固定任务模型为本地 `qwen3.5-9b`（`configs/models/local_qwen35-9b-256k-safe.yaml`，端口 8001），优化模型为 DeepSeek API `deepseek-flash`（`configs/models/remote_deepseek_flash_optimizer.yaml`）。实验配置为 `configs/experiments/{gepa,skillopt}_codebuddy_qwen9b.yaml` 及其 `_v1_{weak,standard,strong}.yaml` 变体，agent 配置为 `configs/agents/codebuddy_{gepa,skillopt}_qwen9b.yaml`（每任务 20 次模型调用、1200 秒墙钟；`context_management`（含 `last_n_observations: 3`、compaction 与 4096-token observation truncation）与 `ssb-tools` 常驻；GEPA 只运行 A 组）。GEPA 搜索预算为 2 候选 / 10 次任务评估（`val_eval_limit: 2`，`audit_tasks: 2`），SkillOpt 为 2 epoch × 1 step、训练批 4、反思小批 2、12 次任务评估预算（`val_eval_limit: 2`，`audit_tasks: 2`）。三套数据各使用冻结的 `configs/splits/codebuddy_opt_{v1,expanded,formulas}.json` 切分（沿用原训练/验证划分与 35/20/45 比例，测试评估面板各取 8/8/6 道、按工作簿簇分层；同一数据集的所有方法、种子共用同一清单）。数据集为 `spreadsheetbench-v1-subset`、`instructexcel-workbook-atomic-expanded`、`instructexcel-derived-formulas`，每种方法与数据集都运行 weak/standard/strong 三档初始种子。

- SpreadsheetBench v1 提交可复用 Python 脚本而非工作簿；除通用工作簿种子外，新增 `gepa_swe_v1_{weak,standard,strong}.yaml` 与 `skillopt_swe_v1_{weak,standard,strong}.yaml`，保持相同的五槽/技能预算和弱中强指导层级，但任务契约改为 `python solve.py INPUT.xlsx OUTPUT.xlsx`。`prompts/spreadsheetbench.py:task_context` 同时解析 v1 的任务路径说明。
- `spreadsheetbench-v1-subset` 与 `instructexcel-derived-formulas` 的 verifier 只输出二值 `reward`（v1 另含 `soft_restriction` 等诊断字段）。GEPA/SkillOpt 的 `summary_record` 对这些任务设置 `reward_only`，以二值 reward 作为搜索键并跳过连续指标门控；`SkillOpt` 的 `EvalScore`、分数聚合、拒绝缓冲与配对报告同步支持单元素搜索键。其他数据集行为不变。
- 批量编排与只读分析入口为 `scripts/run_codebuddy_context_optimization.py`（按 cell 顺序执行 audit → search/train → evaluate）与 `scripts/analyze_codebuddy_context_optimization.py`（输出 JSON/CSV 与 Markdown，含簇 bootstrap 区间、精确 McNemar 检验、逐任务 token/轮次/工具调用与工具分布）。本轮结果与分析见 [CodeBuddy 上下文优化实验报告](../analysis/codebuddy-context-optimization-20261214.md)。

### 2026-12-15 / 12-16 Qwen3.8-27B 上下文优化实验

复现实验矩阵，将任务模型改为本地 `qwen3.8-27b`（`configs/models/local_qwen38-27b-8000-safe.yaml`，端口 8000，`max_input_tokens: 232000`、`max_output_tokens: 8192`，低于 256,000 服务窗口），优化模型仍为 DeepSeek API `deepseek-flash`（`configs/models/remote_deepseek_flash_optimizer.yaml`）。配置为 `configs/experiments/{gepa,skillopt}_codebuddy_qwen38-27b*.yaml`、agent 配置 `configs/agents/codebuddy_{gepa,skillopt}_qwen38-27b.yaml`，数据集/种子/切分/预算/`context_management`/`ssb-tools` 与 9B 轮次保持一致（v1 使用相同的 `gepa_swe_v1_*`/`skillopt_swe_v1_*` 种子与冻结 `configs/splits/codebuddy_opt_*.json`）。编排脚本新增 `--audit-workers` 与 `--evaluate-workers` 以按阶段限制并发（non-v1 12 并发；v1 搜索/训练 4 并发、audit/留出评估 2 并发，避免 27B 长输出在 1200s 墙钟下失败）。

- **结果摘要：** GEPA 9 个 cell 全部未改写（锁定 `c0`，Δ=0）；SkillOpt 仅 `instructexcel-workbook-atomic-expanded / standard` 接受改写（2301→3645 字符），留出测试 **62.5%→87.5%，Δ=+25.00pp**（簇 bootstrap 95% CI `[0.0,+62.5]`，2 胜 0 负 6 平，精确 McNemar p=0.500），其余 8 个 cell Δ=0。`instructexcel-derived-formulas` 在 27B 上基线饱和（100% 或 83.3%）；v1 因长推理输出出现 1200s 墙钟超时，留出缺失 4/3/2（GEPA weak/standard/strong）与 3/0/2（SkillOpt weak/standard/strong）题，报告中按缺失效应界（如 GEPA weak `±50pp`、SkillOpt standard `0pp`）呈现，所有已评分 v1 配对 Δ=0。
- **效率与用量：** `expanded/standard` 正效应 cell 改写后平均总 tokens −15,711（−16.6%，CI 跨 0）、轮次/工具调用 −0.875（p=0.088）；371 条任务记录累计输入 47,223,157 / 输出 2,957,213 tokens（47 条墙钟/钩子错误，无上下文超限）。报告：[docs/analysis/codebuddy-context-optimization-qwen38-27b-20261215.md](../analysis/codebuddy-context-optimization-qwen38-27b-20261215.md)；机器产物在 `results/codebuddy-context-opt-qwen38-27b-20261215/analysis/`。
- **任务级恢复工具：** `scripts/recover_codebuddy_heldout.py` 可定位 missing/error 留出题，按低并发只重跑缺失题并更新 held-out 缓存与配对报告（`--dry-run` 先列出计划）。
