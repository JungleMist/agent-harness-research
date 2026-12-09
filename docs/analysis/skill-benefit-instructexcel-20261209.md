# InstructExcel Skill 收益分析：历史无 skill、GEPA 与 SkillOpt 对照

**分析日期** 2026-12-09 · **任务模型** 本地 `qwen3.5-4b`（`127.0.0.1:8000`）· **对照题集** 12 道历史留出题 · **条件数** 19

本分析要回答一个比“优化方法是否有效”更基础的问题：**把一篇 skill 注入 agent 系统提示，究竟有没有提升 agent 能力？** 我们使用同一模型、同一 InstructExcel 数据子集、同一 12 道留出题上的历史实验作为依据，把“无 skill”“手工 skill”“优化后的 skill”放在同一张逐题矩阵里比较。结论是：**skill 不是稳定的正收益干预。** 无 skill 基线通过 6/12；6 个手工 skill 条件通过 3–6/12（均值 4.83/12）；按候选去重后的 11 个不同 skill 变体中只有 1 个超过无 skill（SkillOpt strong 半程 7/12，+1 题，+8.3pp，bootstrap 区间仍含 0），7 个低于无 skill，最差低 4 题。与此同时，同一 scaffold 内改变 skill 文本可以带来大幅收益（weak 3→5/12，+16.7pp，tokens 降约 81%），也可以带来大幅损失（GEPA strong 5→2/12，−25pp）。因此更准确的结论是：**skill 的收益是条件性的，取决于它是否补上了真实失败模式；写得不好或被错误优化的 skill 会降低 agent 能力。**

## 1. 对照条件与可比性

### 1.1 历史实验清单

| 条件 | 来源 | Skill 形态 | 工具协议 | Step 上限 | 题数 |
| --- | --- | --- | --- | ---: | --- |
| `no_skill` | `instructexcel-workbook-atomic_mini_swe_v2_..._202612081025` | 无（plain prompt） | 仅 `bash`，`printf` 提交 | 100 | 28（抽取 12 道留出题） |
| `gepa_weak/standard/strong_0` | `gepa-instructexcel-qwen4b-featherless-*-20261208` | 手工 5 槽 prompt（weak/standard/strong） | `view_xlsx`/`bash`/`submit` | 50 | 同 10/6/12 切分 |
| `gepa_strong_half/full` | 同上 strong | GEPA 学到的 5 槽修改 | 同上 | 50 | 同上 |
| `skillopt_weak/standard/strong_0` | `skillopt-instructexcel-qwen4b-featherless-*-20261209` | 手工 Markdown skill（526/2301/4322 字符） | `view_xlsx`/`bash`/`submit` | 50 | 同一切分 |
| `skillopt_weak/standard/strong_full` | 同上 | SkillOpt 学到的 Markdown skill | 同上 | 50 | 同上 |
| `skillopt_strong_half` | 同上 strong | SkillOpt 第 1 个 epoch 末的 skill | 同上 | 50 | 同上 |

所有条件都使用 `openai/qwen3.5-4b`，同一 InstructExcel 原子编辑子集，同一 `atomic_grade` 评分。对无 skill 基线的 12 道题，我们用当前评分器离线复算 `equivalent`/`measure`，**12/12 与归档 verifier reward 一致**，因此通过率可直接对齐；修改/保留准确率也一并复算。

### 1.2 可比性边界

- **无 skill 基线不是纯“去掉 skill”的消融**：它是 `mini_swe_v2` + `mini_swe_plain`，系统提示要求“每轮必须调用 bash”，提交用 `printf COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`，step 上限 100；SkillOpt 使用 `view_xlsx`/`bash`/`submit` 三工具和 `<agent_skill>` 注入，step 上限 50。两者差异包含工具协议、提示骨架和 skill 三个因素，不能把全部差值都归因于 skill 文本。
- **Step 预算不是无 skill 基线通过率更高的原因**：无 skill 的 6 道通过题分别只用了 3、8、2、13、11、6 步，全部 ≤13，远低于 50；100 步预算只影响一道失败题（`ie-00204`）。因此“无 skill 6/12”在 50 步预算下仍然成立。
- **GEPA 与 SkillOpt 的注入方式不同**：GEPA 是 5 个按事件触发的槽位（含首次 `view_xlsx` 后的回合提醒），SkillOpt 是常驻 `<agent_skill>` Markdown 前缀。两者都算“有 skill”，但不是同一种 skill 表示。
- **最干净的比较是同一 scaffold 内的 skill 文本变化**：SkillOpt weak s0→full、strong s0→half/full；GEPA strong s0→half/full。这些比较固定了模型、工具协议、step 预算与评分，只改变 skill 文本。

## 2. 主结果：19 条剂量记录与 11 个不同 skill 变体

### 2.1 条件汇总

| 条件 | 严格通过 | 修改准确率 | 保留准确率 | 平均轮数 | 输入 tokens | 工具错误 | 最长相同调用 | 缺失交付 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 无 skill | 6/12（50.0%） | 0.756 | 0.902 | 14.58 | 72,528 | 2.50 | 73 | 1 |
| GEPA weak c0 | 6/12（50.0%） | 0.819 | 1.000 | 5.17 | 15,680 | — | — | 0 |
| GEPA standard c0 | 4/12（33.3%） | 0.729 | 0.990 | 7.42 | 22,334 | — | — | 0 |
| GEPA strong c0 | 5/12（41.7%） | 0.667 | 0.911 | 16.08 | 106,672 | — | — | 1 |
| SkillOpt weak s0 | 3/12（25.0%） | 0.668 | 0.880 | 12.83 | 56,342 | 7.08 | 9 | 1 |
| SkillOpt standard s0/full | 5/12（41.7%） | 0.750 | 0.833 | 16.17 | 73,066 | 10.75 | 48 | 2 |
| SkillOpt strong s0 | 6/12（50.0%） | 0.750 | 0.998 | 7.67 | 27,378 | 1.58 | 3 | 0 |
| SkillOpt weak full | 5/12（41.7%） | 0.912 | 0.999 | 5.67 | 10,982 | 1.75 | 1 | 0 |
| SkillOpt strong half | **7/12（58.3%）** | 0.833 | 0.999 | 5.83 | 15,725 | 1.17 | 2 | 0 |
| SkillOpt strong full | 6/12（50.0%） | 0.833 | 0.999 | 8.67 | 45,784 | 1.00 | 2 | 0 |
| GEPA strong half | 3/12（25.0%） | 0.562 | 0.833 | 23.58 | 132,360 | — | — | 1 |
| GEPA strong full | 2/12（16.7%） | 0.651 | 0.917 | 14.50 | 133,003 | — | — | 1 |

无 skill 基线的工具错误/最长相同调用由其 ATIF 轨迹解析；GEPA 归档只有评分文件，未解析轨迹级错误，故留空。

### 2.2 通过集合：几乎全部是“保留原集合”

把全部 19 条剂量记录的通过集合与无 skill 比较：

- **无 skill、GEPA weak c0、SkillOpt strong s0 三者通过完全相同的 6 道题**：`ie-04475`、`ie-04476`、`ie-04477`、`ie-04478`、`ie-04479`、`ie-05679`。
- **11 个按候选去重的不同 skill 变体中，7 个低于无 skill，3 个持平，仅 1 个更高**：SkillOpt strong half 比无 skill 多通过 `ie-04454`（italic），达到 7/12。表中 weak/standard 的 half/full 与 s0 相同，保留剂量行只为对齐历史记录，统计去重时只计一次。
- **5 道题在全部 19 条记录中始终失败**：`ie-00204`（unwrap）、`ie-05675`（yellow fill）、`ie-06201`/`ie-06314`/`ie-06924`（bold）。`ie-04454`（italic）只在 SkillOpt strong half 通过一次。
- 没有任何一个 skill 条件扩大了两个以上的通过题；多数只是保留 no-skill 的 wrapText/fill 子集，或丢失其中 1–3 题。

这说明：在本子集上，skill 的主要作用不是“让模型学会原本不会的任务”，而是**保持已有的 wrapText/fill 通过集合，并尝试减少执行代价**。bold/italic/大范围 fill/unwrap 的能力边界没有被任何 skill 条件突破。

### 2.3 逐题通过矩阵（P=通过）

| 题目 | 无 skill | GEPA weak | GEPA standard | GEPA strong | SkillOpt weak s0 | SkillOpt standard | SkillOpt strong s0 | SkillOpt weak full | SkillOpt strong half | SkillOpt strong full | GEPA strong half | GEPA strong full |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ie-00204 (unwrap) | . | . | . | . | . | . | . | . | . | . | . | . |
| ie-04475 (wrap) | P | P | P | P | P | P | P | P | P | P | P | P |
| ie-04476 (wrap) | P | P | P | P | P | P | P | P | P | P | . | . |
| ie-04477 (wrap) | P | P | . | . | . | P | P | . | P | P | . | P |
| ie-04478 (wrap) | P | P | P | P | . | . | P | P | P | P | P | . |
| ie-04479 (wrap) | P | P | P | P | . | P | P | P | P | P | P | . |
| ie-05675 (fill) | . | . | . | . | . | . | . | . | . | . | . | . |
| ie-05679 (fill) | P | P | . | P | P | P | P | P | P | P | . | . |
| ie-06201 (bold) | . | . | . | . | . | . | . | . | . | . | . | . |
| ie-04454 (italic) | . | . | . | . | . | . | . | . | **P** | . | . | . |
| ie-06924 (bold) | . | . | . | . | . | . | . | . | . | . | . | . |
| ie-06314 (bold) | . | . | . | . | . | . | . | . | . | . | . | . |

## 3. skill 本身是否有收益？

### 3.1 严格通过率：没有可靠的正收益

| 对照 | 差值 | 胜/负/平 | 工作簿簇 bootstrap 区间 | 精确 McNemar p |
| --- | ---: | ---: | --- | ---: |
| 无 skill → GEPA weak c0 | 0.0pp | 0/0/12 | [0, 0] | 1.00 |
| 无 skill → GEPA standard c0 | −16.7pp | 0/2/10 | [−21.4, 0] | 0.50 |
| 无 skill → GEPA strong c0 | −8.3pp | 0/1/11 | [−10.7, 0] | 1.00 |
| 无 skill → GEPA strong half | −25.0pp | 0/3/9 | [−32.1, 0] | 0.25 |
| 无 skill → GEPA strong full | −33.3pp | 0/4/8 | [−42.9, 0] | 0.125 |
| 无 skill → SkillOpt weak s0 | −25.0pp | 0/3/9 | [−32.1, 0] | 0.25 |
| 无 skill → SkillOpt weak full | −8.3pp | 0/1/11 | [−10.7, 0] | 1.00 |
| 无 skill → SkillOpt standard s0/full | −8.3pp | 0/1/11 | [−10.7, 0] | 1.00 |
| 无 skill → SkillOpt strong s0 | 0.0pp | 0/0/12 | [0, 0] | 1.00 |
| 无 skill → SkillOpt strong half | **+8.3pp** | 1/0/11 | [0, 75] | 1.00 |
| 无 skill → SkillOpt strong full | 0.0pp | 0/0/12 | [0, 0] | 1.00 |

6 个手工 skill 条件（GEPA weak/standard/strong c0、SkillOpt weak/standard/strong s0）的平均通过数为 **4.83/12（40.3%）**，低于无 skill 的 **6/12（50.0%）**。唯一超过无 skill 的条件是 SkillOpt strong half：多通过 1 道 italic 题，差值 +8.3pp，但只有 1 个不一致对，McNemar p=1，bootstrap 区间 `[0, 75]` 仍包含 0。**因此历史证据不支持“加一篇 skill 会稳定提升严格通过率”这一主张。**

同时，负面方向是清楚的：12 个 skill 条件低于无 skill，最差低 4 题（GEPA strong full 2/12）；这些差值在 12 题样本上大多不显著，但方向一致，且伴随目标准确率下降，不能简单归为噪声。

### 3.2 同一 scaffold 内：skill 文本变化可以大幅帮助，也可以大幅伤害

固定模型、工具协议、step 预算与评分，只看 skill 文本变化：

| 对照 | 通过数变化 | 修改准确率变化 | 保留准确率变化 | 平均轮数变化 | 输入 tokens 变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SkillOpt weak s0 → full | 3/12 → 5/12（+16.7pp） | 0.668 → 0.912 | 0.880 → 0.999 | 12.83 → 5.67 | 56,342 → 10,982 |
| SkillOpt strong s0 → half | 6/12 → 7/12（+8.3pp） | 0.750 → 0.833 | 0.998 → 0.999 | 7.67 → 5.83 | 27,378 → 15,725 |
| SkillOpt strong s0 → full | 6/12 → 6/12（0pp） | 0.750 → 0.833 | 0.998 → 0.999 | 7.67 → 8.67 | 27,378 → 45,784 |
| GEPA strong s0 → half | 5/12 → 3/12（−16.7pp） | 0.667 → 0.562 | 0.911 → 0.833 | 16.08 → 23.58 | 106,672 → 132,360 |
| GEPA strong s0 → full | 5/12 → 2/12（−25.0pp） | 0.667 → 0.651 | 0.911 → 0.917 | 16.08 → 14.50 | 106,672 → 133,003 |

这是本分析最强的证据：**skill 文本确实能改变 agent 能力，但方向不由“是否加 skill”决定，而由“加了什么”决定。** SkillOpt weak 的补丁补上了 `PatternFill`/`Alignment`/防循环等具体 API 规则，带来 +16.7pp、tokens 降约 81%、循环率 17%→0；GEPA strong 的补丁加入了 `Font(bold=True)`/`Alignment(wrap_text=True)` 这类会丢失原有样式属性的“简单示例”，把 5/12 降到 2/12，并让 `ie-05679` 从通过变成无输出。

同一份内容换一种注入方式也会改变结果：weak 的 GEPA c0 是 6/12，而 SkillOpt weak s0 只有 3/12；standard 是 GEPA 4/12、SkillOpt 5/12；strong 是 GEPA 5/12、SkillOpt 6/12。方向并不一致，说明 **skill 表示（5 槽 prompt vs 常驻 Markdown）、长度和注入时机与种子内容存在交互**，不能只看“有没有写 skill”。

GEPA strong full 的退化不是严格样式噪声：逐题看，`ie-04476`、`ie-04478`、`ie-04479` 的修改准确率分别从 1.0 降到 0.323、0.280、0.462，`ie-05679` 直接变成 50 步耗尽、`missing` 输出；新增的 `Font(bold=True)`/`Alignment(wrap_text=True)` 示例与“保留原属性”的目标相反，是 plausible 的机制。

### 3.3 部分准确率：没有普遍提升，收益集中在具体失败模式

无 skill 基线的修改准确率 0.756、保留准确率 0.902；SkillOpt strong s0 为 0.750/0.998。**手工 strong skill 没有提高目标准确率，主要提高的是保留准确率**；而保留准确率的提升很大程度上来自避免 `ie-00204` 的 100 步失控（无 skill 该题无输出，保留准确率记 0）。

排除这道失控题后：

| 条件 | 通过 | 修改准确率 | 保留准确率 | 平均轮数 | 输入 tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无 skill | 6/11 | 0.825 | 0.984 | 6.82 | 9,943 |
| SkillOpt strong s0 | 6/11 | 0.727 | 0.997 | 7.82 | 28,508 |
| SkillOpt strong half | 7/11 | 0.818 | 0.999 | 5.73 | 15,318 |
| SkillOpt weak s0 | 3/11 | 0.637 | 0.870 | 13.45 | 60,629 |
| SkillOpt weak full | 5/11 | 0.904 | 0.999 | 5.82 | 11,380 |

在正常题上，无 skill 的目标准确率（0.825）甚至高于 strong s0（0.727），且 tokens 更少；strong half 才把目标准确率拉回 0.818 并把 tokens 降到无 skill 的约 1.5 倍。 **因此“skill 降低 token 成本”只在同一 scaffold 的弱 skill → 优化 skill 时成立；相对无 skill，skill 常因提示更长而更贵。**

### 3.4 效率与鲁棒性：真正的收益是“避免失控”，不是“更便宜”

- 无 skill 在 `ie-00204`（unwrap）上跑满 100 步、76.1 万输入 tokens，最终无输出；SkillOpt strong s0 6 步失败、strong half 7 步失败。skill 没有让这道题通过，但避免了 100 步/76 万 tokens 的失控。
- standard skill 反而制造了另一种失控：`ie-04478`/`ie-05675` 各重复 48 次相同失败脚本，50 步耗尽，2 个缺失交付，平均 16.2 轮、10.75 次工具错误。
- strong full 在 `ie-00204` 上 50 步未提交，目标/保留准确率均为 1.0，但严格失败；详细的验证策略诱发“不断验证、不敢提交”。
- weak s0 平均 9 次相同调用、7.08 次工具错误；weak full 降到 1 次、1.75 次错误。**防循环规则是 weak 优化最确定的收益。**

### 3.5 为什么 skill 难以带来通过率收益

1. **核心失败不在 skill 覆盖范围内**：bold/italic 的严格失败来自“替换整个字体对象、丢失字体名/字号/颜色”，而多数 skill 只写“设置 bold/italic”，没有写“复制原字体后只改一个字段”。5 道题在全部 19 条记录中始终失败，说明这是模型能力 + 评分口径的结构性瓶颈。
2. **简单示例会锚定错误做法**：GEPA strong full 新加的 `Font(bold=True)`/`Alignment(wrap_text=True)` 示例，与“保留原属性”的目标相反；SkillOpt strong full 也加了 `copy` 后又整体赋 `Alignment` 的错误写法。小模型倾向直接照抄示例，导致目标准确率和严格通过同时下降。
3. **详细 skill 会引入验证/循环开销**：standard 的 48 次相同调用、strong full 的 50 步不提交，都说明自然语言“请验证/请修复”不足以约束 4B 模型；需要 Harness 层的硬性防循环和提交保护。
4. **验证集太小，选择噪声大**：strong 验证集全程 0/6 严格通过，SkillOpt 只能在 0.5–1.4pp 的均值差上选择；GEPA strong 也在小验证集上选中了留出集更差的候选。skill 的“优化收益”很容易被选择噪声吞掉或反转。

## 4. 结论

1. **“加 skill”本身不是能力增益的充分条件。** 历史无 skill 基线 6/12；6 个手工 skill 条件平均 4.83/12；按候选去重后的 11 个 skill 变体中 7 个低于无 skill，只有 1 个高 1 题且不显著。若目标是严格通过率，skill 的平均收益为负或不稳定。
2. **skill 文本可以产生真实、可观的收益，但只在它补上具体失败模式时。** SkillOpt weak 的优化补丁把 3/12 提到 5/12（+16.7pp），修改准确率 0.668→0.912，tokens 降约 81%，循环率 17%→0；这是“skill 有用”的最强正例。
3. **skill 文本也可以产生真实、可观的伤害。** GEPA strong 的优化把 5/12 降到 2/12（−25pp），目标准确率 0.667→0.651，输入 tokens 反增；新加的样式示例是 plausible 的机制。SkillOpt strong full 也未能保留半程的 italic 通过，并出现 50 步不提交。
4. **相对无 skill，最好的 skill 条件只多通过 1 道题，且不显著。** 因此不能把 skill 当作“通用能力放大器”；它更像一个**针对具体失败模式的行为约束器**：补对了（wrapText/Alignment/防循环）能提升效率与局部准确率，补错了（lossy font example）会降低能力。
5. **严格通过率的能力边界没有被 skill 突破。** 5 道题在全部条件中始终失败，bold/italic/hard fill 的字体属性连带丢失是模型与评分口径的结构性瓶颈；skill 需要显式、经过验证的 `copy(cell.font)` 规则，而不是简单示例。

## 5. 局限

- **无 skill 基线是不同 scaffold**：bash-only、100 步、plain prompt，与 SkillOpt 的三工具/50 步/`<agent_skill>` 不同；不能把全部差值归因于 skill 文本。其 6 道通过题均 ≤13 步，因此 100 步预算不是通过率差异的原因，但工具协议仍是混淆因素。
- **同一 12 道历史留出题，已揭盲**：属于 `unblinded_historical_subset`，不是新的泛化面板；4 个工作簿簇、12 道题，bootstrap 区间很宽，McNemar 检验大多不显著。
- **单模型、单次运行/条件**：没有独立重复；temperature=0 但 vLLM 并发可能带来非确定性。GEPA strong half 只改了错误恢复措辞却掉 2 题，说明文本敏感性与随机性不能忽略。
- **GEPA 归档只有评分文件**，没有统一的轨迹级工具错误/循环统计；与 SkillOpt/无 skill 的 trajectory 指标不是完全同源。
- **部分准确率对无 skill 基线是离线复算**：12/12 与历史 verifier 一致，但归档输出与当前 expected 的样式比较仍可能受 openpyxl 版本差异影响；已用 reward 一致性校验降低该风险。
- **无 skill 基线含 28 题**：本分析只取 12 道留出题，其他 16 题未纳入，避免与训练/验证条件混用。

## 6. 下一步

1. **做真正的空 skill 消融**：固定 SkillOpt 的 `view_xlsx`/`bash`/`submit`、50 步、同一 prompt 骨架，只把 skill 文本换为最小占位（或空），在 12 道题上重跑；这是唯一能把“skill 文本”与“工具协议/step 预算”分开的设计。
2. **扩大样本与重复**：至少 30+ 道新留出题、多个工作簿簇、每个条件 3 次重复；当前 12 题/4 簇不足以判断 ±8pp 的效应。
3. **把验证器差异喂给 skill 优化**：在反思载荷中加入“期望字体 vs 实际字体”“目标格与相邻格样式差异”“严格失败原因”，让优化器能区分“属性改对”与“样式连带丢失”；这是提升 skill 正收益概率的最直接手段。
4. **禁止 lossy 简单示例**：seed 和优化器输出中禁止 `Font(bold=True)`/`Font(italic=True)` 单独替换；改成经过验证的 `copy(cell.font)` + 单字段修改，以及保留 horizontal/vertical 的 `Alignment` 写法。
5. **Harness 层防循环/提交保护**：连续两次相同/近似相同调用后强制改策略；验证通过后强制 `submit`。standard 的 48 次相同调用与 strong full 的 50 步不提交说明自然语言提醒不够。
6. **成本感知的选择**：把 tokens/墙钟纳入候选选择；strong half（7/12、15.7k tokens）优于 full（6/12、45.8k tokens），当前门控却选择了 full，是最直接的选择 regret 案例。
7. **跨模型验证**：在 qwen3.5-9b/27b 上重复同一矩阵，判断“skill 无稳定正收益”是 4B 特有问题还是更普遍现象。

## 7. 证据索引

- 逐条件汇总与配对统计：[skill-benefit JSON](../../results/skill-benefit-instructexcel-20261209.json)、[逐题 CSV](../../results/skill-benefit-instructexcel-20261209.csv)、[分析脚本](../../scripts/analyze_skill_benefit_instructexcel.py)
- 无 skill 基线：[summary.json](../../results/instructexcel-workbook-atomic_mini_swe_v2_openai-qwen3.5-4b_202612081025/summary.json)、[batch_config.json](../../results/instructexcel-workbook-atomic_mini_swe_v2_openai-qwen3.5-4b_202612081025/batch_config.json)
- GEPA 历史结果：[weak 配对](../../results/gepa-instructexcel-qwen4b-featherless-20261208/seed_42/paired_report.json)、[standard 配对](../../results/gepa-instructexcel-qwen4b-featherless-standard-20261208/seed_42/paired_report.json)、[strong 配对](../../results/gepa-instructexcel-qwen4b-featherless-strong-20261208/seed_42/paired_report.json)、[strong 候选池（含新增样式示例）](../../results/gepa-instructexcel-qwen4b-featherless-strong-20261208/seed_42/A/search/candidate_pool.json)
- SkillOpt 结果：[weak 配对](../../results/skillopt-instructexcel-qwen4b-featherless-20261209/seed_42/paired_report.json)、[strong 配对](../../results/skillopt-instructexcel-qwen4b-featherless-strong-20261209/seed_42/paired_report.json)、[strong half/full 技能](../../results/skillopt-instructexcel-qwen4b-featherless-strong-20261209/seed_42/train/checkpoints/dose_half.md)
- 相关报告：[SkillOpt 三档种子实验报告](skillopt-instructexcel-qwen4b-featherless-20261209.md)、[GEPA InstructExcel 2026-12-08 报告](gepa-instructexcel-qwen4b-featherless-20261208.md)
