# InstructExcel · Qwen3.5-4B SkillOpt 三档种子实验报告

**实验日期** 2026-12-09 · **任务模型** 本地 `qwen3.5-4b`（`127.0.0.1:8000`）· **优化模型** Featherless `deepseek-ai/DeepSeek-V4.1-Flash-1017` · **搜索种子** 42

三档初始技能种子（weak / standard / strong）使用同一数据切分、同一执行与评分协议并行运行。留出集严格通过率分别为 **3/12（25.0%）**、**5/12（41.7%）**、**6/12（50.0%）**；优化后分别为 **5/12（41.7%，+16.7pp）**、**5/12（41.7%，0pp）**、**6/12（50.0%，0pp）**，其中 strong 的半程检查点为 **7/12（58.3%，+8.3pp）**。weak 的收益伴随显著效率提升：平均轮数 12.8→5.7、输入 tokens 67.6 万→13.2 万、缺失交付 1→0、重复动作循环率 17%→0%。standard 的验证门控拒绝了全部 6 个候选，最终技能保持初始版本，并在 2/12 道留出题上出现 48 次相同调用的极端循环。Bold 类 3 道题在三个种子和所有剂量上均未通过，说明严格工作簿等价性的主要瓶颈是字体属性的连带丢失，而不是目标格属性本身。

## 1. 数据、配置与运行范围

数据是本地适配子集 `instructexcel-workbook-atomic`，共 28 题、17 个工作簿簇，按 35/20/45 切分为训练 10 题、验证 6 题、留出 12 题。三档种子使用完全相同的切分（`split_sha256=dbd33019…`），只改变初始技能文本。留出集与 2026-12-08 GEPA InstructExcel 实验使用同一组 12 道题，属于**已揭盲的历史测试子集**，因此本报告中的留出比较是受控复现与诊断，不是新的泛化检验。

| 划分 | 题数 | 工作簿簇数 | 类别分布 |
| --- | ---: | ---: | --- |
| 训练 | 10 | 8 | bold 3、wrapText 5、fill 1、italic 1 |
| 验证 | 6 | 5 | bold 2、wrapText 2、fill 1、italic 1 |
| 留出 | 12 | 4 | wrapText 6、bold 3、fill 2、italic 1 |

执行模型为 `openai/qwen3.5-4b`，端点 `127.0.0.1:8000/v1`。执行环境为 Harbor Docker submission，任务内 `step_limit=50`、单命令超时 120 秒、任务墙钟 1800 秒；`context_management` 常驻启用。SkillOpt 采用 `mini_swe` + `skillopt_context`（`system` 常驻注入）、8,400 字符技能上限、2 个 epoch × 2 个 fast step、训练批 8、反思小批 4、`binary_pass`、Rejected-Edit Buffer、Epoch 边界 Slow Update 与 Meta-Skill；验证集实际只有 6 题，`val_active=6`，搜索预算 128 次任务评估。优化模型为 Featherless 上的 `DeepSeek-V4.1-Flash-1017`，输出重试 2 次。

三个实验分支各用 `--workers 4` 并行，总计最多 12 个并发 Harbor 任务，处于项目约定的 ≤13 个 Docker 用户网络以内。实际墙钟：weak 35 分 46 秒、standard 29 分 32 秒、strong 49 分 12 秒；三者并行，总墙钟约 **49 分钟**。最终三次运行均完成推理与评分，无基础设施错误、无上下文窗口超限；技能曝光审计在三次运行中均为 100%，Canary 检查通过。

| 分支 | 初始技能字符 | 训练题评估 | 留出题评估 | 优化器调用 | 优化器 4k 触顶调用 | 供应商计费 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| weak | 526 | 68 | 24 | 13 | 0 | $0.0112 |
| standard | 2,301 | 52 | 12 | 16 | 5 | $0.0369 |
| strong | 4,322 | 68 | 36 | 18 | 5 | $0.0397 |

优化器合计 47 次调用、10 次达到 4,000 token 输出上限，供应商报告的反思成本合计约 **$0.088**；本地推理成本未计入。strong 的训练任务输入 tokens 约 239.6 万，是 standard 92.2 万的 2.6 倍，主要来自更长的技能文本与更多验证步骤。

证据见 [运行协议](../../results/skillopt-instructexcel-qwen4b-featherless-20261209/run_protocol.json)、[切分清单](../../results/skillopt-instructexcel-qwen4b-featherless-20261209/split_manifest.json)、[审计结果](../../results/skillopt-instructexcel-qwen4b-featherless-20261209/audit.json)、[三档实验配置](../../configs/experiments/skillopt_instructexcel_qwen4b_featherless.yaml)和[轨迹分析脚本](../../scripts/analyze_skillopt_instructexcel.py)。

## 2. 任务模型能力：能改对局部，但很难通过严格等价

### 2.1 初始种子基线

审计阶段 4 道训练题对三档种子均为 0/4 通过、修改准确率 0.719–0.750、保留准确率 1.000；审计因此没有形成“通过/失败”对照，但技能曝光、模型响应和交付均满足准入条件。在本留出子集上，初始种子的严格通过率随种子强度单调上升：weak 3/12、standard 5/12、strong 6/12；但验证集通过率并不单调（weak 0/6、standard 1/6、strong 0/6），说明 6 题验证集对严格通过信号的估计很弱。

| 分支 | 验证集 s0 | 留出集 s0 | 留出修改准确率 | 留出保留准确率 | 平均轮数 | 平均工具错误 | 缺失交付 | 重复循环率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| weak | 0/6 | 3/12（25.0%） | 0.668 | 0.880 | 12.8 | 7.08 | 1 | 17% |
| standard | 1/6 | 5/12（41.7%） | 0.750 | 0.833 | 16.2 | 10.75 | 2 | 17% |
| strong | 0/6 | 6/12（50.0%） | 0.750 | 0.998 | 7.7 | 1.58 | 0 | 0% |

三档种子的通过集合是**嵌套**的：strong ⊃ standard ⊃ weak。strong 比 standard 多通过 `ie-04478`，standard 比 weak 多通过 `ie-04477`、`ie-04479`；所有种子都失败于同一组 6 道题：`ie-00204`（unwrap）、`ie-04454`（italic）、`ie-05675`（yellow fill）、`ie-06201`/`ie-06314`/`ie-06924`（bold）。换言之，种子强度差异主要改变 wrapText 子族，而 bold/italic/大范围 fill 的失败是三种子共有的结构性瓶颈。

### 2.2 失败模式

按轨迹与评分复核，本子集上的失败可分为五类：

1. **严格样式连带丢失**（strict style mismatch）：目标属性已改对，修改准确率 1.0、保留准确率 1.0，但严格等价为 0。典型原因是 `cell.font = Font(bold=True)` / `Font(italic=True)` 替换了整个字体对象，丢失原有的字体名、字号、颜色等属性。weak s0 有 2 例、standard s0 有 4 例、strong s0 有 3 例；weak 优化后仍有 5 例。这是 bold/italic 题的核心失败模式。
2. **重复动作循环**：standard 在 `ie-04478` 与 `ie-05675` 上各重复执行同一段失败脚本 48 次，直到 50 步上限，最终没有保存 `Output`。standard 的 2 个缺失交付均来自这里；平均轮数 16.2、工具错误 10.75。strong full 在 `ie-00204` 上出现另一种 50 步循环：不断尝试验证/修正但始终未调用 `submit`，目标属性其实已正确（修改/保留均为 1.0），严格等价仍失败。
3. **语义/取值错误**：`ie-05675` 要求 `FFFF00` 黄色，模型多次写成 `FFFFC000` 或 `FFFFCC00`（橙色/金黄），目标格修改准确率 0；`ie-04387` 的审计题也出现同类“颜色名到 RGB”的映射错误。模型能打开工作簿并检查填充，但没有把指令中的颜色名正确映射到期望 RGB。
4. **openpyxl API 误用**：`Style objects are immutable`、`cell.wrap_text` 不存在、`cell.value_of()` 不存在、把字典赋给 `cell.alignment` 等。weak s0 平均每轨迹 7.08 次工具错误，多数属于这一类；个别轨迹需要 5–9 次失败后才找到可用的样式对象。例如 `ie-07652`（bold）连续 6 次脚本失败后才从 `cell.font.copy()` + 赋值改为 `Font(bold=True)`，虽然脚本成功，但仍丢失原字体属性，严格评分失败。
5. **格式错误与交付遗漏**：weak s0 平均每轨迹 0.42 次格式错误（assistant 未返回工具调用），但最终大多恢复；缺失交付主要发生在循环耗尽或脚本未成功保存时。三档种子的 `submit` 调用率在 0.83–1.00 之间，输出缺失不是普遍现象。

### 2.3 类别差异

| 分支/剂量 | bold | fill | italic | wrapText |
| --- | ---: | ---: | ---: | ---: |
| weak s0 | 0/3 | 1/2 | 0/1 | 2/6 |
| weak full | 0/3 | 1/2 | 0/1 | 4/6 |
| standard（全程） | 0/3 | 1/2 | 0/1 | 4/6 |
| strong s0 | 0/3 | 1/2 | 0/1 | 5/6 |
| strong half | 0/3 | 1/2 | 1/1 | 5/6 |
| strong full | 0/3 | 1/2 | 0/1 | 5/6 |

Bold 的 3 道题在三个种子、所有剂量上均为 0 通过；fill 固定为 1/2（`ie-05679` 白色填充通过，`ie-05675` 黄色大范围失败）；italic 只有 strong half 通过 1 次。wrapText 是唯一随种子强度和优化明显变化的类别：weak 2/6 → 4/6，standard 4/6，strong 5/6。`ie-00204`（unwrap）对所有种子和剂量都失败，说明“取消换行”比“设置换行”更难，模型容易把 `wrap_text=False` 与不存在的属性混淆。

### 2.4 效率与轨迹形态

| 分支/剂量 | 平均轮数 | 平均工具调用 | 平均工具错误 | 最大连续相同调用 | 循环率（≥5 次相同） | 缺失交付 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| weak s0 | 12.83 | 12.83 | 7.08 | 9 | 17% | 1 |
| weak full | 5.67 | 5.67 | 1.75 | 1 | 0% | 0 |
| standard s0/full | 16.17 | 16.17 | 10.75 | 48 | 17% | 2 |
| strong s0 | 7.67 | 7.67 | 1.58 | 3 | 0% | 0 |
| strong half | 5.83 | 5.83 | 1.17 | 2 | 0% | 0 |
| strong full | 8.67 | 8.67 | 1.00 | 2 | 0% | 0 |

轨迹形态比“种子长度”更能解释差异。standard 的技能只有 2,301 字符，却比 4,322 字符的 strong 轮数约为 2 倍（16.2 对 7.7）、工具错误约为 7 倍（10.75 对 1.58）：它的“验证策略”鼓励反复检查，但模型在失败后仍重复同一脚本，形成确定性循环。strong 的技能更长但工具参数说明更具体，平均 7.7 轮、1.6 次错误。weak 的初始技能最短，但缺少具体 API 与防循环规则，平均 12.8 轮、7.1 次错误。

## 3. 优化过程：高杠杆修复与门控噪声并存

### 3.1 验证门控事件

SkillOpt 的验证门控按字典序 `(严格通过数, 修改/保留均值)` 比较父子候选，只有严格优于当前技能才接受。

| 分支 | 事件 | 父验证（通过/6, 均值） | 子验证（通过/6, 均值） | 结果 | 主要改动 |
| --- | --- | --- | --- | --- | --- |
| weak | e1_s1 | 0/6, 0.828 | 0/6, 0.986 | 接受 | PatternFill、Alignment、单脚本保存 |
| weak | e1_s2 | 0/6, 0.986 | 1/6, 0.958 | 接受 | 补全 fill/字体/防重复失败规则 |
| weak | e1_slow | 1/6, 0.958 | 2/6, 0.953 | 接受 | 跨批次执行原则、防循环、验证 |
| weak | e2_s1 | 2/6, 0.953 | 1/6, 1.000 | 拒绝 | 通过数下降，尽管均值满分 |
| weak | e2_s2 | 2/6, 0.953 | 1/6, 1.000 | 拒绝 | 同上 |
| weak | e2_slow | 2/6, 0.953 | 1/6, 0.953 | 拒绝 | 未严格改进 |
| standard | e1_s1 | 1/6, 0.981 | 0/6, 0.875 | 拒绝 | 均值下降 |
| standard | e1_s2 | 1/6, 0.981 | 1/6, 0.953 | 拒绝 | 均值下降 |
| standard | e2_s1 | 1/6, 0.981 | 1/6, 0.939 | 拒绝 | 均值下降 |
| strong | e1_s1 | 0/6, 0.856 | 0/6, 0.856 | 拒绝 | 平分 |
| strong | e1_s2 | 0/6, 0.856 | 0/6, 0.870 | 接受 | 全范围迭代、copy 字体、验证 |
| strong | e2_s1 | 0/6, 0.870 | 0/6, 0.875 | 接受 | 追加 copy/验证规则 |
| strong | e2_s2 | 0/6, 0.875 | 0/6, 0.870 | 拒绝 | 均值下降 |

weak 的优化过程最有信息量：e1_s1 先补上 `PatternFill` 与 `Alignment` 的正确写法，把验证均值从 0.828 推到 0.986；e1_s2 补上 fill/字体/错误恢复，首次在验证集拿到 1/6 严格通过；e1_slow 加入跨批次原则和防重复失败规则，把严格通过推到 2/6。最终技能从 526 字符增长到 2,693 字符，同时出现一个内部矛盾：一条规则要求“不要增加额外检查”，另一条要求“重新打开 Output 验证”。这个矛盾在轨迹上表现为 `view_xlsx` 使用率从 100% 降到 33%，但留出集通过率反而上升；它可能适合简单原子编辑，但对复杂工作簿有风险。

standard 的 6 个候选全部被拒。其初始验证均值高达 0.981，任何泛化性改写只要轻微降低均值就会被门控挡住；优化器提出的补丁多为通用“使用新样式对象”的提醒，部分示例仍是 `Font(italic=True)`，会继续丢失字体属性。门控在此起到了保护作用，但也导致“零接受”：最终技能完全等于 s0，留出集配对差值 0 是机制性结果，不能解读为“SkillOpt 对该种子无效”。

strong 的验证集从始至终没有严格通过（0/6），门控只能在均值上做 0.5–1.4pp 的选择。e2_s1 以 +0.5pp 的验证均值优势击败 e1_s2，但留出集上 e2_s1 反而少通过 1 题、输入 tokens 多 2.9 倍；这说明 6 题验证集上的微小均值差异是选择噪声。

### 3.2 留出集效果

| 分支 | 剂量 | 严格通过 | 修改准确率 | 保留准确率 | 平均轮数 | 输入 tokens | 缺失交付 | 循环率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| weak | 0 | 3/12（25.0%） | 0.668 | 0.880 | 12.83 | 676,110 | 1 | 17% |
| weak | half = full | 5/12（41.7%） | 0.912 | 0.999 | 5.67 | 131,781 | 0 | 0% |
| standard | 0 = half = full | 5/12（41.7%） | 0.750 | 0.833 | 16.17 | 876,790 | 2 | 17% |
| strong | 0 | 6/12（50.0%） | 0.750 | 0.998 | 7.67 | 328,536 | 0 | 0% |
| strong | half | 7/12（58.3%） | 0.833 | 0.999 | 5.83 | 188,699 | 0 | 0% |
| strong | full | 6/12（50.0%） | 0.833 | 0.999 | 8.67 | 549,408 | 0 | 0% |

配对结果：

- **weak**：全程 vs 初始 +16.7pp，工作簿簇 bootstrap 区间 `[0, 21.4]`；均值准确率 +18.2pp；胜负平 7/1/4。两道 wrapText 题 `ie-04478`、`ie-04479` 从失败变为通过，无严格通过数的回退。`ie-06924`（bold）修改准确率从 1.0 回退到 0.0，但它原本就未严格通过，因此不改变通过数。
- **standard**：全程与初始完全相同（同一候选），配对差值 0、区间 `[0, 0]`。这是“没有候选被接受”的机械结果，不是独立重复评估的零效应。
- **strong**：半程 +8.3pp（7/12），区间 `[0, 75.0]`；全程 0pp；全程均值准确率 +4.2pp。半程唯一新增通过是 italic 题 `ie-04454`；全程又丢掉了这道题，回到 6/12。

weak 的收益集中在 2 道 wrapText 题，但代价是 `ie-06924` 的目标准确率回退；总体仍以 5/12 对 3/12、0 缺失对 1 缺失、13.2 万对 67.6 万输入 tokens 占优。strong 的半程是三者中最好的留出结果（7/12），同时比全程便宜约 3 倍，说明“早停/半程”可能优于门控最终选择。

### 3.3 技能演化中的具体教训

- weak 最终技能补上了 `PatternFill(start_color="FFFF00", ...)`、`Alignment(wrap_text=True/False)`、`Font(...)`、单次 load-apply-save、重复失败后停止重试等规则。`ie-04478` 的控制轨迹先用 `cell.alignment = {'wrap_text': True}` 失败，随后用 `ws.wrap_text = True` 静默无效；优化后轨迹在第一次字典赋值失败后改用 `Alignment(wrap_text=True)` 并成功。这是“具体 API 规则”带来收益的清晰案例。
- strong 半程在 `ie-04454`（italic）上经过 16 步探索，最终通过 `cell.font._StyleProxy__target` 读取原字体并重建完整 `Font` 对象，严格等价通过。strong 全程技能加入了 `Font(bold=True)` 这类“简单示例”，模型在该 italic 题上外推为 `Font(italic=True)`，丢失字体名/字号/颜色，丢掉了半程已经拿到的通过。**更详细的指导可能把模型锚定到错误示例**。
- strong 全程在 `ie-00204`（unwrap）上 50 步未提交，尽管目标/保留准确率均为 1.0；详细的验证策略可能诱发“不断验证、不敢提交”。这与 standard 的“重复同一失败脚本”是两种不同的循环：前者是验证完美主义，后者是错误恢复失效。

### 3.4 代表轨迹

- **standard 的重复循环**：`ie-04478` 从第 12 步起反复执行同一个 `cat > /tmp/wrap_text.py` 脚本，错误始终是 `'Cell' object has no attribute 'value_of'`，连续 48 次相同调用后达到 50 步上限，`Output` 未生成。证据见[standard ie-04478 轨迹](../../results/skillopt-instructexcel-qwen4b-featherless-standard-20261209/seed_42/trials/held_out/e3d7661b9a390c6b32c9ae2fad0d65f1f22a1d38869cbaafdc15c57d48c084d4/batch/tasks/ie-04478/jobs/task-2e442887/ie-04478__9vF6fPp/agent/trajectory.json)。
- **weak 优化后的同类题**：`ie-04478` 第一次用 `cell.alignment = {'wrap_text': True}` 失败，第二次改用 `Alignment(wrap_text=True)` 成功保存并提交；全轨迹 6 步、1 次工具错误。证据见[weak ie-04478 轨迹](../../results/skillopt-instructexcel-qwen4b-featherless-20261209/seed_42/trials/held_out/9993503336b11d500b848dc635c339025d8bcb3fcd26dbd7b1b78457db19200e/batch/tasks/ie-04478/jobs/task-0103398f/ie-04478__gHTVjPM/agent/trajectory.json)。
- **strong 半程的字体保留**：`ie-04454`（italic）经过 16 步探索，最终读取 `cell.font._StyleProxy__target` 并重建包含 `name`、`sz`、`color` 等全部字段的 `Font` 对象，严格等价通过；同样任务在 s0 与全程都使用 `Font(italic=True)`，丢失原字体属性而失败。证据见[strong half ie-04454 轨迹](../../results/skillopt-instructexcel-qwen4b-featherless-strong-20261209/seed_42/trials/held_out/293ab1817ef06f8383d8e9e8a588f3acb643597a69f17c3d8d8ea88892ce7531/batch/tasks/ie-04454/jobs/task-4040f7f9/ie-04454__U3gUf3d/agent/trajectory.json)。
- **strong 全程的验证循环**：`ie-00204`（unwrap）目标属性已正确，但模型持续验证/尝试 50 步，始终未调用 `submit`，最终因严格样式差异失败。证据见[strong full ie-00204 轨迹](../../results/skillopt-instructexcel-qwen4b-featherless-strong-20261209/seed_42/trials/held_out/c393074778a007e592a29274041f1f3711232eb549cc8505335a53fdb40c54c7/batch/tasks/ie-00204/jobs/task-e68d3404/ie-00204__534QjHj/agent/trajectory.json)。

## 4. Trajectory 级结论

1. **任务模型的能力边界**：Qwen3.5-4B 能稳定完成原子格式编辑的“目标属性”部分（修改准确率 0.67–0.91，多数在 0.67–0.83），并能在多数题上正确保存、提交；但它不擅长保持目标格的其余样式属性、把颜色名映射到精确 RGB，以及在失败后改变策略。严格通过率（25–50%）明显低于局部准确率（67–91%），两者之间的差距就是本子集的主要研究空间。
2. **优化有效的条件**：当初始技能缺少具体 API 写法且轨迹中反复出现同类失败时，SkillOpt 能用 1–2 个补丁带来大幅收益（weak +16.7pp，轮数减半以上，tokens 降 80%）。当初始技能已经接近均值上限、或验证集没有严格通过信号时，门控要么全部拒绝（standard），要么在噪声上选择（strong full）。
3. **种子强度不是单调的**：strong 的初始留出通过率最高（50%），standard 次之（41.7%），weak 最低（25%）；但 standard 的轮数/错误/缺失最差，strong 的全程优化没有提升通过数，weak 的优化增益最大。对 4B 模型，“更长、更详细”不等于“更好”，结构化和可执行的工具协议比篇幅更重要。
4. **方法层面的两个噪声源**：(a) 反思载荷只包含动作名、退出状态、奖励与修改/保留准确率，不包含实际代码、观察内容或严格样式差异，优化器无法看到“字体名/字号丢失”这类关键信息；(b) 6 题验证集对严格通过几乎没有区分度，strong 在整个训练中验证通过数恒为 0，最终选择完全由 0.5pp 级别的均值差异决定。
5. **成本结构**：本地任务推理是墙钟与 token 的主要成本；优化器成本仅约 $0.088。strong 全程在留出集上比半程多花 2.9 倍输入 tokens，却没有多通过一题；成本感知的选择/早停有直接收益。

## 5. 局限与偏差记录

- **留出集已揭盲**：12 道题与 2026-12-08 GEPA 实验相同，属于历史测试子集；本报告的留出差值应标注为 `unblinded_historical_subset`，只能作机制诊断与探索性复制，不能作为新泛化证据。
- **样本量小**：训练 10、验证 6、留出 12，工作簿簇 17 个；bootstrap 区间很宽（weak `[0, 21.4]`，strong half `[0, 75.0]`），方向性结论不能替代显著性结论。
- **单搜索种子、单任务模型、单优化模型**：只有 seed 42，没有独立重复运行；temperature=0 但 12 并发 vLLM 请求仍可能带来非确定性。
- **未评估被拒候选的留出表现**：standard 的 6 个候选、weak 的 e2_s1/e2_s2、strong 的 e1_s1/e1_slow/e2_s2 都没有在留出集上评估，因此无法计算门控的 precision/recall 或选择 regret。
- **优化器输出上限**：Featherless 配置 `max_output_tokens=4000`，47 次调用中 10 次达到上限（standard 5/16、strong 5/18），触发重试并可能丢失补丁；weak 因技能较短而没有截断。为保持三档协议一致，运行期间未修改该上限。
- **上下文预算**：`local_qwen35-4b-8000.yaml` 声明 `max_input_tokens=256000` + `max_output_tokens=4000`，略高于端点 `max_model_len=256000`；本批实际上下文远低于上限，未出现溢出，但后续应把输入上限降到约 250k 以严格满足项目规则。
- **初始启动失败**：首次启动因 venv 缺少本地 `sweagent` 元数据而在审计阶段全错，未产生任何有效推理数据；安装 vendored `sweagent` 后清理失效目录并重跑。该失败不计入实验数据。
- **standard 的零接受**：配对差值 0 是同一候选复用的机械结果，不是对“SkillOpt 无效”的证明；应解读为“在当前验证门控与候选池下没有候选被接受”。

## 6. 下一步探索方向

1. **新的、未揭盲的留出簇**：优先补充新的工作簿簇，而不是重复使用这 12 题；在新面板上预注册三档种子与候选选择规则。
2. **扩大训练/验证面板**：当前 10/6/12 对 4B 模型和严格通过信号都太小。建议至少把验证集扩到能出现多个严格通过的规模，或对验证题做重复评估，降低 0.5pp 级噪声对最终选择的影响。
3. **把验证器差异喂给反思器**：在 reflection payload 中加入“期望字体/实际字体”“目标格与相邻格样式差异”“严格失败原因”等结构化字段，让优化器能区分“属性改对”与“样式连带丢失”。这是本实验最直接的改进点。
4. **修正种子中的错误示例**：移除 `Font(bold=True)`/`Font(italic=True)` 这类会丢失字体属性的“简单示例”，改为经过验证的 `copy(cell.font)` + 单字段修改模式；同时保留“先复制再改”的最小可执行片段。对 wrapText，明确 `Alignment(wrap_text=...)` 并保留 horizontal/vertical。
5. **防循环与提交保护**：在技能或 Harness 层加入“连续两次相同/近似相同调用后必须改变策略”“验证通过后必须 submit”的硬规则；standard 的 48 次相同调用和 strong full 的 50 步不提交都说明仅靠自然语言提醒不够。
6. **门控改进**：在留出集上评估被拒候选，计算门控 precision/recall 与选择 regret；把 token/墙钟成本纳入选择，或采用“半程早停 + 成本上限”。strong 的 half（7/12、18.9 万输入）优于 full（6/12、54.9 万输入）是最直接的动机。
7. **优化器输出预算**：把 `max_output_tokens` 提高到 8k 或改成更短的补丁格式，降低 4k 截断率；当前 21% 的调用触顶，既浪费成本也可能丢失高杠杆补丁。
8. **跨模型/跨方法对照**：在相同 scaffold 上比较 qwen3.5-4b / 9b / 27b，以及 GEPA 与 SkillOpt；重点验证“seed 强度 × 优化方法”的交互，而不是只比较单次最终分数。

## 7. 证据索引

- 运行协议：[weak](../../results/skillopt-instructexcel-qwen4b-featherless-20261209/run_protocol.json)、[standard](../../results/skillopt-instructexcel-qwen4b-featherless-standard-20261209/run_protocol.json)、[strong](../../results/skillopt-instructexcel-qwen4b-featherless-strong-20261209/run_protocol.json)
- 实验配置：[weak](../../configs/experiments/skillopt_instructexcel_qwen4b_featherless.yaml)、[standard](../../configs/experiments/skillopt_instructexcel_qwen4b_featherless_standard.yaml)、[strong](../../configs/experiments/skillopt_instructexcel_qwen4b_featherless_strong.yaml)
- 切分与审计：[切分清单](../../results/skillopt-instructexcel-qwen4b-featherless-20261209/split_manifest.json)、[weak 审计](../../results/skillopt-instructexcel-qwen4b-featherless-20261209/audit.json)、[standard 审计](../../results/skillopt-instructexcel-qwen4b-featherless-standard-20261209/audit.json)、[strong 审计](../../results/skillopt-instructexcel-qwen4b-featherless-strong-20261209/audit.json)
- 训练事件与技能：[weak 训练状态](../../results/skillopt-instructexcel-qwen4b-featherless-20261209/seed_42/train/training_state.json)、[standard 训练状态](../../results/skillopt-instructexcel-qwen4b-featherless-standard-20261209/seed_42/train/training_state.json)、[strong 训练状态](../../results/skillopt-instructexcel-qwen4b-featherless-strong-20261209/seed_42/train/training_state.json)、[weak 最终技能](../../results/skillopt-instructexcel-qwen4b-featherless-20261209/seed_42/train/checkpoints/dose_full.md)、[strong 最终技能](../../results/skillopt-instructexcel-qwen4b-featherless-strong-20261209/seed_42/train/checkpoints/dose_full.md)
- 配对结果：[weak](../../results/skillopt-instructexcel-qwen4b-featherless-20261209/seed_42/paired_report.json)、[standard](../../results/skillopt-instructexcel-qwen4b-featherless-standard-20261209/seed_42/paired_report.json)、[strong](../../results/skillopt-instructexcel-qwen4b-featherless-strong-20261209/seed_42/paired_report.json)
- 逐题分数：[weak 留出](../../results/skillopt-instructexcel-qwen4b-featherless-20261209/seed_42/held_out)、[standard 留出](../../results/skillopt-instructexcel-qwen4b-featherless-standard-20261209/seed_42/held_out)、[strong 留出](../../results/skillopt-instructexcel-qwen4b-featherless-strong-20261209/seed_42/held_out)
- 轨迹级汇总：[analysis.json](../../results/skillopt-instructexcel-20261209-analysis.json)、[analysis.csv](../../results/skillopt-instructexcel-20261209-analysis.csv)
- 历史对照：[GEPA InstructExcel 2026-12-08 报告](gepa-instructexcel-qwen4b-featherless-20261208.md)
- Skill 收益历史对照：[InstructExcel Skill 收益分析](skill-benefit-instructexcel-20261209.md)
