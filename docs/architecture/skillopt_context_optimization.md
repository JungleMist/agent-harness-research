# SkillOpt 研究提案与实施说明：文本空间技能文档优化

- 日期：2026-12-08
- 状态：已实现，含离线工程 smoke 与三套 Harness（`mini_swe`、`micro`、`swe_agent`）单测/集成验证，尚无真实模型长程评测结论。
- 算法来源与归属：参考 Microsoft Research 开源项目 [microsoft/SkillOpt](https://github.com/microsoft/SkillOpt)（*SkillOpt: Executive Strategy for Self-Evolving Agent Skills*，MIT License）进行纯 Python 标准库洁净室复现，适配本项目的 Harbor 容器评测与 `ChatTransport` 接口。
- 对比基准：[GEPA 研究提案与实施修订](gepa_context_optimization.md)、[SpreadsheetBench-2 评分协议](../../BENCHMARK_PROTOCOL.md)、[服务器环境快照](../server_environment_guide.md)。

---

## 1. 研究动机与 GEPA 对照设计

小参数任务模型（如 `Qwen3.5-4B`、`Qwen3.5-9B`）在复杂工具调用与长程电子表格编辑中，既可能因缺少结构化操作协议而失分，也可能对冗余或分散的提示词改动高度敏感。与 GEPA 将文本拆分为 5 个按事件/角色分散触发的槽位不同，**SkillOpt** 将代理的全部可学习策略凝聚为一篇结构化 Markdown 技能文档（`skill.md` / `best_skill.md`），通过深度学习类比的文本空间优化循环持续演化，并在部署时以**零额外推理开销**的常驻前缀 `<agent_skill>` 注入被试模型。

### GEPA vs. SkillOpt 方法学对照表

| 维度 | GEPA（已实现） | SkillOpt（本模块） | 对照不变量（完全一致） |
|---|---|---|---|
| **可优化参数** | 5 个按事件触发的槽位（`system_role`、`task_framing`、`tool_error_recovery`、`format_recovery`、`turn_state_reminder`） | **单篇 Markdown 技能文档**（可编辑正文 + 尾部机器受保护区块） | 相同 `prompts:` 最小模板骨架、三档同构种子（`weak`/`standard`/`strong`）、总容量上限 **8,400 字符** |
| **运行时注入** | 静态模板 + 出站提醒拼接（零额外调用） | **常驻前缀 `<agent_skill>` 静态注入**（默认 `system`，可选 `instance`，跨 `ContextPipeline` 压缩 100% 留存） | `context_management` 常驻启用、API 上下文超限零容忍、完整出站曝光审计 |
| **搜索与更新** | Pareto 档案 + 单槽/整包反思 + 跨槽合并 + 4 题初筛 + 验证补评 | **快慢双循环**：正/负小批次分析师 → 分层原子补丁聚合（`insert_after`/`replace`/`delete`/`append`）→ 学习率衰减 $L_t$ → 验证严格门控 + **Rejected-Edit Buffer** + Epoch 边界受保护区 **Slow Update / Meta-Skill** | 同一 `split_manifest.json` 簇切分（35/20/45，`val_active=16`）、同一 `max_eval_calls=128` 预算与 `dose_0/half/full`、同一 §8.2 字典序 `(reward, mean_acc)` 与簇 Bootstrap `paired_report.json` |
| **部署与迁移** | `--gepa-candidate candidate.json` | **`--skillopt-skill best_skill.md`**（兼容 `.md` 与 `.json`） | 覆盖 `mini_swe`、`micro`、`swe_agent` 三套 Harness |

---

## 2. 快慢双循环与受保护区规范

1. **Markdown 分区与受保护围栏（`src/skillopt/skill.py`）**：
   - 文档由可编辑正文与尾部两块受保护区域组成：
     - `<!-- SLOW_UPDATE_START --> ... <!-- SLOW_UPDATE_END -->`（上限 `1600` 字符）：由 Epoch 边界 `SlowUpdater` 写入的高杠杆跨批次行为准则。
     - `<!-- APPENDIX_START --> ... <!-- APPENDIX_END -->`（上限 `1200` 字符）：可选（`use_protected_appendix: true`）由错误分析师追加的“技能已写明但执行遗漏”短提醒。
   - 单步快循环原子补丁（`insert_after`、`replace`、`delete`、`append`）严格锁定在可编辑正文内执行；任何匹配、包含或指向受保护标签的补丁均被拦截并记为 `skipped_protected_region`。

2. **分层补丁聚合与学习率衰减（`schedule.py`、`aggregate.py`）**：
   - 文本学习率 $L_t \in [\text{min\_learning\_rate}, \text{learning\_rate}]$ 支持 `constant`、`linear`、`cosine`（默认 $4 \to 2$ cosine 衰减），限制单步最多生效的原子补丁数。
   - 错误小批次分析师（`error`）与成功小批次分析师（`success`）并行提出补丁后，由聚合器去重并按 **错误修正优先 > 跨小批次重现频次 > 简洁度** 消解同一目标区间的编辑冲突。

3. **严格验证门控与 Rejected-Edit Buffer（`trainer.py`、`reflect.py`）**：
   - 候选仅在 `val_active` 共同可评分题目上的聚合分 `(mean_reward, mean_continuous_accuracy)` **严格大于** 当前技能时才被采纳；平分或退化一律拒绝，并将补丁详情与分数差写入 `rejected_edits.json`。
   - 后续分析师提示词注入最近 `max_rejected_history`（默认 6）条被拒记录作为负向梯度记忆，避免重复无效或退化改写。
   - 针对 4B 等零二值通过率弱模型，`partition_rollouts` 默认采用 `binary_pass`（`reward == 1.0`），并支持配置 `positive_criterion: partial_progress`（`delivered` 且 `modification_accuracy > 0`、`regression_accuracy >= 0.95`）或 `failure_only: true` 进行消融。

---

## 3. 128 次搜索预算分配与检查点

默认实验协议（`configs/experiments/skillopt_v1*.yaml`）：`num_epochs=2`、`steps_per_epoch=2`、`train_batch_size=8`（拆为 2 个 `reflect_minibatch_size=4` 小批次）、`val_active=16`、`use_slow_update=true`：

- 初始基线 $S_0$ 在 `val_active` 评估 16 次（与 `GepaEngine` 一致，计入 `limit + len(val)` 基线分母），锁定 `checkpoints/dose_0.{json,md}`；
- Epoch 1：Step 1（`8 + 16 = 24`）+ Step 2（`8 + 16 = 24`）+ Slow Update（`16`）= **64 次搜索评估**，在 Epoch 1 末尾锁定 `checkpoints/dose_half.{json,md}`；
- Epoch 2：Step 3（`24`）+ Step 4（`24`）+ Slow Update（`16`）= **64 次搜索评估**，总计 **128/128**，锁定 `checkpoints/dose_full.{json,md}` 并导出 `seed_<N>/best_skill.md`。

---

## 4. 运行与跨 Harness 迁移命令

离线预览与工程 smoke：

```bash
uv run --locked python scripts/run_skillopt_experiment.py \
  --dataset datasets/mini-dataset --output results/skillopt-smoke --dry-run

uv run --locked python scripts/run_skillopt_experiment.py \
  --dataset datasets/mini-dataset --output results/skillopt-smoke --smoke
```

真实 4B 实验（`weak` / `standard` / `strong` 三档种子任选其一，支持 `--phase audit|train|evaluate|all` 与 `--resume`）：

```bash
uv run --locked python scripts/run_skillopt_experiment.py \
  --experiment-config configs/experiments/skillopt_v1_qwen4b_featherless_standard.yaml \
  --dataset datasets/spreadsheetbench-v2 \
  --output results/skillopt-qwen4b-standard \
  --workers 8
```

将训练所得 `best_skill.md` 直接部署或跨模型 / 跨 Harness（`skillopt_swe.yaml` / `skillopt_micro_swe.yaml` / `skillopt_swe_agent_ssb.yaml`）迁移评测：

```bash
.venv/bin/python scripts/run_harbor_task.py \
  --task datasets/mini-dataset/debugging-01-02 \
  --agent-config configs/agents/skillopt_swe_agent_ssb.yaml \
  --model-config configs/models/local_qwen35-9b.yaml \
  --skillopt-skill results/skillopt-qwen4b-standard/seed_42/best_skill.md

.venv/bin/python scripts/run_benchmark.py \
  --dataset datasets/mini-dataset \
  --agent-config configs/agents/skillopt_micro_swe.yaml \
  --skillopt-skill results/skillopt-qwen4b-standard/seed_42/best_skill.md \
  --workers 4
```
