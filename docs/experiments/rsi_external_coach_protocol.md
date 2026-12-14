# 外部大模型教练下的在线 RSI（预注册）

- 日期：2026-12-12（启动前写定，结果不在本文）
- 研究问题：在固定的大模型教练（DeepSeek-V4.1-Flash）下，RSI L1+L2 在线自进化对两个弱任务模型
  （Qwen3.5-4B、Qwen3.5-9B）的处理效应是否存在系统性差异。
- 全部命令、预算与判定规则在见结果前确定；执行中任何偏离记入结果报告，不静默混入。

## 1. Cell 与干预

| 项 | 取值 |
|---|---|
| Cell | 模型 × 基础 harness = {qwen3.5-4b, qwen3.5-9b} × mini-SWE-agent（`mini_swe_v2`：`context_management` + `observation_truncation`） |
| 被试端点 | 4B `http://127.0.0.1:8000/v1`（`local_qwen35-4b-8000-safe.yaml`）；9B `http://127.0.0.1:8001/v1`（`local_qwen35-9b-256k-safe.yaml`）。温度 0、top_p 1 |
| 干预 | RSI 学习状态的提示词注入（lesson + `inspection_guidance` / `verification_guidance` 区块）。control 流不注入 |
| RSI 模型 | `openai/deepseek-flash`（`remote_deepseek_flash_rsi.yaml`，`thinking_style: deepseek`），thinking=true、temperature 0.7；L1 `self_consistency.n = 3`；L2 `best_of_3` |
| 机制 | 在线，固定任务序列，两流逐题配对；`batch_size = 10`，类别交错洗牌 seed 42 |
| 数据集 | `datasets/spreadsheetbench-v2`（297 题；Visualization 类不参与 Linux 离线评分的历史口径不变） |
| 并发 | 每 cell `--workers 10`（两 cell 并行，合计 20 个容器） |

## 2. 冻结预算（两 cell 相同，剂量不随模型变化）

| 预算 | 值 | 依据 |
|---|---|---|
| 被试步数 | 100（`--steps`） | 9B 历史通过轨迹 10/12 在 50 步内，4B 仅 4/14；100 步保留 4B 12/14 |
| 被试时间 | 1500 秒（`--wall-time`） | 4B 历史通过轨迹 12/14 在 1500 秒内完成 |
| 单命令超时 | 120 秒（`mini_swe_v2.yaml`） | 两 cell 相同 |
| L1 | `max_excerpts 8`、`max_lessons 6`、`context_tokens 24000`、`thinking_tokens 4096`、`wall 600s` | 见设计文档校准记录 |
| L2 | `best_of_n 3`、`steps 16`、`wall 600s`、`command_timeout 30`、`thinking_tokens 4096` | 同上 |
| 进化时机 | 每批两流都完成后更新；最后一批后不更新 | 在线协议的既定语义 |

## 3. 对照与主终点

- **第 1 批**两流配置相同（k=0），提供同条件下的重跑噪声估计；不计入主效应。
- **主效应**：第 2 批起（进化已生效）两流同题配对差 Δ = metric(RSI) − metric(control)。
- **主终点**：二值 `reward` 通过率差的配对均值；同时报告 `modification_accuracy`、
  `regression_accuracy` 及其逐题均值（两模型二值基线历史低于 1%，连续指标是主要可分析信号）。
- **推断**：10,000 次 percentile bootstrap 的 95% 区间（按题，以及按工作簿族重采样）；二值用精确符号检验。
  区间跨 0 记为“无证据”，不以点估计方向下结论。
- **剂量–响应**：按该批 RSI 流已应用的进化轮数分组（1–5 / 6–10 / 11–15 / 16+）。
- **机制指标**：生效 lesson 在 RSI 流工具调用中的规则式行为痕迹率（代码型 token 命中，对照 control 流）。
- **成本账本**：L1/L2 观察者、教练与 judge 的输入/输出/推理 token；RSI 模型开销单独列示。
- **覆盖与缺失**：每项指标报告分母；verifier 缺指标的完成任务在两套规则下分别处理
  （仅完整配对 / 缺失计零），两者都报告。基础设施错误任务剔除配对并单列。

## 4. 运行命令（两 cell 各一次，互不共享输出）

```bash
.venv/bin/python scripts/run_rsi_experiment.py \
  --dataset datasets/spreadsheetbench-v2 \
  --agent-config configs/agents/mini_swe_v2.yaml \
  --model-config configs/models/local_qwen35-4b-8000-safe.yaml \
  --experiment-config configs/experiments/rsi_v4_external_coach.yaml \
  --rsi-model-config configs/models/remote_deepseek_flash_rsi.yaml \
  --workers 10 --steps 100 --wall-time 1500 \
  --output results/rsi-external-coach-full-qwen4b-20261212

# 9B 同上，--model-config configs/models/local_qwen35-9b-256k-safe.yaml，
# --output results/rsi-external-coach-full-qwen9b-20261212
```

重跑/续跑只允许 `--resume`（保持 RSI 模型与批次计划）；协议记录在每棵输出树的 `run_protocol.json`。
分析：`scripts/analyze_rsi_online.py --run <4B> --run <9B> --output <对比报告>`。

## 5. 已声明的混杂与边界

- 9B 端点与另一个本地 SkillOpt 复现实验共享（其配置 24 workers）。两流相邻执行、同题配对可吸收部分负载差异，
  但 9B 绝对分与耗时受外部负载影响；报告如实标注。
- 两模型的二值 reward 历史基线接近地板（9B 全量 1/297）；二值 Δ 的分析力有限。
- 外部教练 cell 度量“外部经验被接受的程度”，不是自教练能力；RSI 模型跨 cell 固定。
- 输出保护不是运行锁：任务、镜像与模型服务若在运行中变化，按 `run_protocol.json` 记录如实报告。

## 6. 实际启动记录（2026-12-12）

- 输出目录：`results/rsi-external-coach-full-20261212/qwen4b`、`.../qwen9b`；日志同名 `.log`；
  `launched.txt` 记录 PID、启动时间与启动时 DeepSeek 余额（¥124.80）。
- 4B 于 09:41:39（北京时间）开始派发，9B 于 09:44:24 开始（有意错开约 165 秒，避免 Docker Compose
  并发创建的瞬时竞争）。
- 运行协议快照：两 cell 均 297 题 / 30 批（最后一批 7 题）、`rsi_model.model = openai/deepseek-flash`、
  `external_rsi_model = true`、任务顺序与 seed 42 的类别交错序列一致。
- 监控：`/tmp/rsi-probe/watch_full.py` 每 2 分钟检查批次进度、基础设施错误、Traceback 与
  API 上下文超限（零容忍）；发现异常即记录。

## 7. 变更记录（2026-12-12，用户指示）

- **变更**：RSI 的 DeepSeek 模型关闭 thinking；L1 不做 self-consistency。其余（在线 batch=10、L1+L2、
  batch 计划、被试预算、数据、并发、类别洗牌 seed、教练 steps 16/上下文 24000、答案上限）保持不变。
- **新协议**：`configs/experiments/rsi_v5_external_coach_nothink.yaml`（v4 的两个差异：
  `observer.thinking: false`、移除 `observer.self_consistency`；`coach.thinking: false`）。
  `coach.best_of_n: 3` 保留为协议值但在 thinking 关闭时不生效——L2 只运行一个候选（`effective_n == 1`）。
- **推理预算**：`reasoning_budget` 保留；thinking 关闭时只发送答案额度（观察 512、综合 2048、
  教练 2048），`thinking_tokens` 不再使用。DeepSeek 端以原生 `thinking: {"type": "disabled"}` 关闭推理。
- **变更前验证**（真实 9B 轨迹）：L1 单轨迹 9 次调用全部有效、推理 token 为 0、合计 7.2 秒，生成 6 条
  lesson；L2 单候选有效并被接受（69k token、28 秒）。
- **重启**：上一轮 `results/rsi-external-coach-full-20261212/`（thinking 开、n=3）在第一批进行中停止，
  容器与网络已清理，产物删除，仅保留 `launched.txt` 记录。新输出：
  `results/rsi-external-coach-nothink-20261212/{qwen4b,qwen9b}`（4B 09:52:07、9B 09:53:40 开始）。
- 该变更使本轮与 thinking 开、self-consistency n=3 的条件不可直接混同比较；如需比较应作为单独 cell 重跑。

## 8. 运行观察日志

- 2026-12-12 14:0x（4B 第 5 批后）：L1 综合 3 次被宿主拒绝（`Lesson route lacks matching evidence`）——
  模型把一条 `Template` 路由的 lesson 引用了 Financial_Model/Debugging 证据。按协议记
  `failed_retained_previous`，保留第 4 批状态，评测不中断。属模型路由错误，宿主语义校验按预期工作；
  未改动观察者提示词或校验规则（避免运行中途改变干预）。截至该时点 4B 进化成功 4/5、9B 全部成功。
- 2026-12-12 15:0x（4B 第 6 批后）：同类失败再现（`Lesson route lacks matching evidence`）。三条综合各自有
  1–2 条 lesson 的 category 与所引证据类别不符（如 `Template` 路由引用 Debugging/Financial_Model 证据）。
  重试提示未解释该规则，模型三次均未修复。4B 进化成功 4/6（第 1–4 轮更新，第 5–6 轮保留第 4 轮状态）。
  这是外部观察者在 thinking 关闭下的真实输出质量信号，按协议记录为 L1 失败并保留状态；
  若后续需要降低该失败率，应在**新的运行**里显式改进重试提示（属协议变更，不能混入本轮）。
- 决定（未获用户新指示时）：不中途修改观察者提示词，按预注册协议继续跑完。L1 更新成功率与失败原因
  作为“在线自进化能力”的结果报告；剂量–响应按实际生效状态（state round）分组，冻结状态的影响可见。
  若需降低失败率，作为**新条件**另行运行（显式写明路由规则的重试提示）。
- 2026-12-12 23:40（4B 第 16 批后）：第 3 次 L1 失败：两条综合先因
  `Invalid lesson action`（文本校验）被拒，第三次因路由错误被拒。4B 进化成功 14/16；9B 16/16。
  关闭 thinking 下观察者的 schema 合规率约 80%（4B 证据集），作为能力指标报告。
- 2026-12-13 01:2x：4B 第 17 批 control 的 `debugging-10-01` verifier 未生成 reward 文件（基础设施错误），
  按协议记 error、剔除配对并继续。累计错误任务 1/190+；9B 0 错误。
- 2026-12-13 04:03：9B 第 21 轮 L1 失败（同类 `Lesson route lacks matching evidence`，3 次重试耗尽），
  保留第 20 轮状态。9B 进化 21/22；4B 19/22。观察者在两 cell 上合计失败 4/44 ≈ 9%。
- 2026-12-13 06:3x：9B 第 24 轮 L1 失败（同类路由错误），保留第 23 轮状态。累计观察者失败 6/50（4B 3、
  9B 3），成功率 88%。4B 第 24 批新增 1 个基础设施错误任务（template-14-09，92.6 秒即结束，疑似启动/verifier
  问题），已剔除配对。

## 9. 完成记录与结果指针（2026-12-13 11:49）

- 两 cell 均完成 30/30 批；4B 3 个、9B 4 个基础设施错误任务已剔除；0 次 API 上下文超限；Docker 容器与网络在运行结束后全部清理。
- 汇总结果、任务轨迹与 RSI 轨迹分析：[docs/analysis/rsi-external-coach-20261212.md](../analysis/rsi-external-coach-20261212.md)。
- 机器产物：`results/rsi-external-coach-nothink-20261212/{qwen4b,qwen9b}/analysis/{report.md,summary.json,tasks.csv}` 与 `.../comparison.md`。
- 主要结果（详见报告）：二值 reward 无效应（4B 1:1、9B 0:2，p≥0.5）；连续均值 4B +3.32pp [−0.46, +6.99]、9B +1.25pp [−2.49, +4.99]，均跨 0；4B 在成功进化 1–5 次剂量上 +10.97pp [+3.93, +18.28]，随后消失（剂量与批次顺序混杂）；观察者 schema 合规率约 91%（5/58 轮失败），L2 候选被拒约 19%。
- DeepSeek 全流程花费约 ¥9.41。
