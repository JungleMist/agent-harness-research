# InstructExcel 与 SpreadsheetBench v1

## 数据与运行

| 任务集 | Agent 可见信息 | 提交与计分 |
|---|---|---|
| `instructexcel-workbook-atomic` | 原指令、对应输入工作簿 | 提交 `output.xlsx`。要求目标区域的属性正确，同时保留工作表、单元格值、公式及非目标单元格格式 |
| `spreadsheetbench-v1` | 原指令、任务类型、答案定位、第一例输入 | 提交 `solve.py`。用位置参数接收输入和输出路径；每例独立执行，同一题只调用一次 agent |

运行以下命令时将源目录替换为本地 checkout。联网获取单独执行；转换使用仓库已随附的 openpyxl 3.1.5 和 et_xmlfile wheels。可通过 `--workbook-cache` 传入已有目录，每个文件名为原始 URL 的 UTF-8 SHA-256 加 `.xlsx`。获取器每个 URL 最多保留 64 MiB，并在 `acquisition.json` 记录文件哈希或错误。

```bash
.venv/bin/python scripts/fetch_instructexcel.py \
  --dataset-root ../excel_benchmark/InstructExcel --workbook-cache .cache/instructexcel-workbooks

.venv/bin/python scripts/prepare_instructexcel.py \
  --dataset-root ../excel_benchmark/InstructExcel --workbook-cache .cache/instructexcel-workbooks \
  --output-dir datasets/instructexcel-workbook-atomic

.venv/bin/python scripts/prepare_spreadsheetbench_v1.py \
  --dataset-root ../excel_benchmark/SpreadsheetBench --output-dir datasets/spreadsheetbench-v1
```

v1 默认读取 checkout 的 `data/spreadsheetbench_912_v0.1.tar.gz`，也可指定存放归档的目录或带 `dataset.json` 的解包目录。两个入口均支持 `--task-ids`、`--limit` 和 `--overwrite`。InstructExcel ID 如 `ie-04153`，数字是该源快照中从零开始的记录位置；v1 使用原始 ID 如 `13-1`。覆盖仅适用于同一转换器的输出。在临时目录生成成功后发布，运行中的批次应使用独立的任务目录。

两套数据复用 v2 的共享镜像，每套生成目录均含构建上下文。镜像缺失时，可通过 `.venv/bin/python scripts/build_spreadsheetbench_image.py --tasks-dir datasets/spreadsheetbench-v1` 构建一次。v1 验证器使用 LibreOffice 7.0.4.2 和支持 Landlock ABI 3 的 Linux 容器内核。本次 Docker Desktop 实测 ABI 为 6；服务器内核需独立验证。

v1 试跑前，在目标 Docker 配置上运行 Oracle，验证容器可使用 Landlock。若内核或 seccomp 阻止隔离初始化，验证器终止并保留基础设施错误。更新源码后重新生成任务目录，生成目录内的验证器是转换时复制的快照。

```bash
.venv/bin/python scripts/run_benchmark.py --dataset datasets/spreadsheetbench-v1 \
  --agent-config configs/agents/mini_swe.yaml --model-config configs/models/local_qwen35-4b.yaml \
  --environment-config configs/environments/harbor_docker_submission.yaml --dry-run

.venv/bin/python scripts/run_harbor_task.py --task datasets/instructexcel-workbook-atomic/ie-04153 \
  --agent-config configs/agents/mini_swe.yaml --environment-config configs/environments/harbor_docker_submission.yaml \
  --model-config configs/models/spreadsheetbench_qwen38-27b.yaml --smoke --output results/atomic-smoke

.venv/bin/python scripts/export_trajectories.py --output results/atomic-smoke
```

通用 Bash 提示支持两套任务。InstructExcel 也提供既有工作簿提示要求的两行路径。每个 task 声明提交工件，单独的 verifier 容器从原路径接收工件。使用工作簿专用的 v2 shell runner 会引入不同的汇总方式，应使用上面的 Python 入口。

## 资格与评分

**InstructExcel** 从参考 Office Script 中识别有限 A1 范围上的单次目标属性写入，检查自然语言中的区域、操作、取值和工作表是否一致。初版支持加粗、斜体、自动换行、水平对齐和纯色填充。2026-12-11 扩充版的操作和收录范围见下文。无法确定目标、无法无损处理的工作簿，以及输入已满足目标的记录在清单中标明。参考脚本只在准备阶段读取。Oracle 交付从原文件计算的期望工作簿；verifier 独立读取提交，按工作表及单元格属性比较，允许工作簿内部样式编号不同。这是工作簿编辑派生集，与上游 Office Scripts 代码生成成绩分别报告。上游 MIT 声明随清单保留；第三方工作簿按来源确定使用和再分发条件。[上游说明](https://github.com/microsoft/InstructExcel)

**SpreadsheetBench v1** 按源题号、用例序号及输入/答案角色配对。三槽官方评价的缺例、歧义范围和无法解析的目标工作表整题隔离。可唯一解析的大小写、引号和文件名空格修正逐题记录。显式 sheet 前缀优先，无前缀时检查 `answer_sheet`，缺省用 golden 第一张表。每例以独立低权限 UID 启动同一份提交，只可读运行依赖及当例文件，只可写当例输出目录，每例限时 60 秒。评分进程另行打开输出和答案。Oracle 的私有脚本以输入内容识别并返回 golden，用于检验交付和评分。另有真实编辑脚本测试覆盖跨用例计算与部分得分。[v1 数据与 CC BY-SA 4.0 声明](https://github.com/RUCKBReasoning/SpreadsheetBench) · [原评分器](https://github.com/RUCKBReasoning/SpreadsheetBench/blob/49b73a9/evaluation/evaluation.py)

v1 允许在工作表数量和对应顺序可核对时追踪 LibreOffice 保存造成的表名变化。固定版本重算后已核实的损坏参考文件按内容哈希记录在适配器的 `reference_issues.json`，修订后的文件重新走转换检查。v1 按重算后的目标区域值比较，保留上游的数字取整、空值及日期转换。颜色不参与计分。`reward = hard_restriction` 表示所有用例通过；`soft_restriction` 是该题通过的用例比例。`copy_input_hard` 是同一组输入经过重算的原样复制对照。缺输出、脚本异常和脚本超时计当例失败，源文件或重算服务故障保留为未评分。逐例原因存于 trial 的 `verifier/cases.json`。源缓存值的复制对照在转换清单中标作 `cached_copy_baseline`；正式比较用重算结果。

## 复现和难度校准

每套输出根目录含 `conversion_manifest.json`（逐条来源、哈希及状态）、`excluded.tsv`（逐条排除原因）、`groups.json`（分组及成员）。将组键的 SHA-256 视作整数，对 10 取余后稳定分入开发、pilot、正式测试，目标比例为 5∶3∶2。InstructExcel 的组键是工作簿内容哈希；v1 的组键是原始题号。每个 pilot 类别用种子 20261207 与任务名计算确定性排序，InstructExcel 最多 6 题，v1 最多 15 题。小数据集的实际分布见清单。RSI 使用显式成员列表，调参和经验学习仅使用开发组，正式测试保留独立。

后续难度校准固定 Qwen3.5-4B、mini-SWE、提示和工具，记录有效预算及模型版本。分层报告实际样本数、hard 成功数、置信区间、v1 soft、评分覆盖率、调用数、tokens 和时间。按理解、工具、交付和评分故障归因。比较 harness 优化时，各条件使用相同任务 ID，报告配对差值及不确定性；同源工作簿的样本按组计算不确定性。

默认测试用微型文件。完整 Docker 集成与上游函数对照可用下列命令复现。全量复制对照脚本在同一 verifier 镜像中运行，接收 `--tasks-dir`、`--upstream`（可选原始 evaluation.py）、`--output`（新文件）和 `--workers`。它只读取已转换数据，批量重算后在相同输入和答案上对照两个比较函数。

```bash
SSB_V1_SOURCE=../excel_benchmark/SpreadsheetBench RUN_DOCKER_TESTS=1 \
  .venv/bin/python -m pytest -q tests/integration/test_workbook_task_adapters.py
```

## 本地移植验收（2026-12-08）

| 数据源 | 本次纳入 | 覆盖与排除 |
|---|---:|---|
| InstructExcel `0cea28a`，10,520 条原记录 | 28 题，20 个独立工作簿 | 198 个候选 URL 中获取到 77 份文件。纳入换行 13、加粗 8、填充 4、斜体 3、水平对齐 0。20 个工作簿按组切分后，pilot 有 5 题 |
| SpreadsheetBench v1 `49b73a9`，912 条原记录 | 892 题，2,676 个用例 | 排除 7 题工作表不明、2 题范围不明、5 题同输入对应冲突答案、4 题缺用例、2 题固定版本重算参考文件异常。另有一个源目录无元数据记录 |

InstructExcel 的 28 份 Oracle 工件离线比较全部通过，28 份未经修改的原文件全部失败。水平对齐的正反例已通过工程测试，但本次真实数据缺乏合格样本。工作簿来源可访问性与保守筛选均会影响题目分布。

两个任务集均已通过批量 dry-run。专项测试覆盖两种 harness 的工件及轨迹、真实 Docker Oracle、空提交、部分用例通过、错误输出路径和损坏参考文件。真实 v1 任务 `13-1` 的 Oracle 通过了全部三个用例。默认测试另有九项失败，在未修改的 HEAD 上可复现，涉及八个旧 shell runner 测试及一个 100/50 步预算一致性测试。

固定版本 LibreOffice 重算后，原样复制输入在 73/892 题通过全部用例（8.18%）。2,676 个复制输出在同一定位范围上与上游比较函数逐例一致，未评分 0 例。真实任务 `22-47` 的表名映射修复也已通过三例 Docker Oracle。

从项目根目录可重跑全量复制对照。以下示例将结果写入新目录，按本机路径替换原评分器挂载位置。

```bash
mkdir -p results/v1-copy-audit
docker run --rm --network none \
  -v "$PWD/datasets/spreadsheetbench-v1:/tasks:ro" \
  -v "$PWD/scripts/audit_spreadsheetbench_v1.py:/audit.py:ro" \
  -v "$PWD/../excel_benchmark/SpreadsheetBench/evaluation/evaluation.py:/original.py:ro" \
  -v "$PWD/results/v1-copy-audit:/evidence" \
  spreadsheetbench-v2-harbor:env-63dc7cb9cbb5b1eb \
  python /audit.py --tasks-dir /tasks --upstream /original.py --output /evidence/copy.json
```

## InstructExcel 扩充与独立公式集（2026-12-11）

保留历史 28 题目录以便复现旧实验。两个新目录分别运行、分别汇总。联网获取和离线转换可按如下命令复现。源记录版本为 `0cea28a`，第三方 URL 的可访问性会随时间变化，复用缓存及清单中的哈希可核对本次输入。

```bash
.venv/bin/python scripts/fetch_instructexcel.py --include-formulas \
  --dataset-root ../excel_benchmark/InstructExcel --workbook-cache .cache/instructexcel-expansion

.venv/bin/python scripts/prepare_instructexcel.py \
  --dataset-root ../excel_benchmark/InstructExcel --workbook-cache .cache/instructexcel-expansion \
  --output-dir datasets/instructexcel-workbook-atomic-expanded

.venv/bin/python scripts/prepare_instructexcel_formulas.py \
  --dataset-root ../excel_benchmark/InstructExcel --workbook-cache .cache/instructexcel-expansion \
  --output-dir datasets/instructexcel-derived-formulas
```

| 数据集 | 生成任务 / 不同工作簿 | 类别与数量 | 开发 / pilot / 测试 |
|---|---:|---|---|
| 原子操作扩充版 | 56 / 32 | 换行 16、加粗 15、下划线 9、填充 8、斜体 3、字号 3、百分比 2 | 38 / 8 / 10 |
| instructExcel 派生的公式题 | 13 / 5 | SUM 3、MIN 3、MAX 3、AVERAGE 2、MEDIAN 2 | 13 / 0 / 0 |

原子集包含全部旧 ID。仅在输入只有一张工作表且指令未给出冲突表名时，允许省略表名。字号、下划线逐格检查。原指令未要求小数位数的百分比题接受普通百分比格式的不同精度。直接写值要求位置和值都出现在原指令，这次收录 0 题。两个转换器共筛出 255 个候选 URL，缓存可用 105 个。每套清单独立追踪全部 10,520 条源记录。

公式集接受一次写入、目标单元格和源范围明确的同表数值聚合。提交中必须保留公式。验证器先检查原工作簿的其他值、格式与结构，再在共享镜像中用 LibreOffice 对原输入和两组变化后的数值分别重算参考和提交。三组均正确才得 1，数值按相对容差 1e-10、绝对容差 1e-9 比较。重算参考失败保留为评分故障。有限输入变化可以排除硬编码，无法证明公式在任何输入下都等价。

全量容器检查覆盖 56 题的正确修改及原样复制、13 题的参考公式及返回原答案的常量公式。Harbor 实跑百分比题 Oracle、公式题 Oracle 和空提交的 reward 分别为 1、1、0。两个数据集均通过批量入口 dry-run。公式集的五个工作簿按现行规则都映射到开发组，正式评测须另行预注册有独立工作簿的划分，或补充独立来源。
