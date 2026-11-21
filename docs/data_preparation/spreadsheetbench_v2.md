# SpreadsheetBench-v2 数据准备（2026-11-04）

数据转换器属于 benchmark 数据准备层，与 mini_swe / micro harness 注册及扩展组合独立。
实现位于 `src/agent_research/benchmarks/adapters/spreadsheetbench_v2/`，模板、原评分器快照、
LibreOffice helper、Docker 源文件、wheels、许可证及来源信息位于
`src/agent_research/resources/spreadsheetbench_v2/`。迁移来源见该目录的
`migration_provenance.json`；原始快照来源见 `resources/provenance.json`。
来源哈希仅用于追溯，不构成运行锁。

**来源归属**：本文及 README 中的“原生数据准备”指“集成进本项目内部”，不代表 SpreadsheetBench-2
upstream 原生实现。各部分来源不同（逐项说明见 `migration_provenance.json` 的 `source_attribution`
及 `docs/移植来源审计.md`）：

- 转换器：JungleMist 参考 Harbor adapters（`7b4df9d`，`spreadsheetbench-verified`）改写，
  来源为 fork 检出中未提交的本地目录；`LICENSE.adapter`（Apache-2.0）随源 adapter 目录带入，
  JungleMist 自己新增部分未另行声明许可。
- `resources/evaluation.py`：SpreadsheetBench-2 upstream 评测核心，**含 JungleMist fork 修改**
  （`790b710`、`2f4c35d`：外部 harness 路径/标签、run.json 元信息、缺失轮数为 null、文件名清洗、
  DATA_ROOT），快照取自 fork `418dc01`，不是未经修改的 upstream evaluator。
- `resources/open_spreadsheet.py`：与 upstream 字节一致；wrapper 的重算失败检测等是本项目新增。
- `resources/spreadsheet.Dockerfile`：upstream 环境，fork `2f4c35d` 仅改了基础镜像地址；
  Harbor 镜像拼接、本地 wheels 和工作目录属于 adapter/本项目集成。

快照文件及其内层 `provenance.json` 保持不变，归属补充只写在外层迁移来源中。

## 转换

在项目根目录，使用项目已安装的 Python 环境：

```bash
.venv/bin/python scripts/prepare_spreadsheetbench.py \
  --dataset-root /home/sujunhang/excel_benchmark/SpreadsheetBench-2/data/spreadsheetbench-v2 \
  --output-dir /tmp/my-new-spreadsheetbench-tasks
```

输入和输出必须显式指定。转换只依赖标准库及本地源数据；不下载数据、不启动 Docker、
不调用模型、不打开或重算原工作簿。输出目录不能与输入、转换器或其资源重叠。
默认转换 Debugging 100、Financial_Model 100、Template 97 共 297 题。
Visualization 的 24 题依赖 Windows COM / VLM，不纳入 Linux 离线评分；如其 JSON 存在，
清单记录排除项；没有 Visualization 目录也可转换。

可选参数：`--task-ids Debugging/09_02 Template/01_01`、`--limit 4`、
`--docker-image compatible-image:tag`、`--overwrite`。
任务 ID 必须带类别；不同类别同名 ID 不冲突。`--overwrite` 仅允许替换带本转换器清单的输出，
不会覆盖无关非空目录。转换先在同级临时目录生成成功，再替换旧输出；不要对正在使用的任务目录执行覆盖。
转换仍要求三个非 Visualization 类别的源数据完整，即使只选择其中少量题。

生成目录包含 `conversion_manifest.json`、唯一的 `_shared_environment/` 构建上下文和任务目录。
每题含 `task.toml`、`instruction.md`、只读输入挂载、Oracle solution 和 verifier；
保留原始记录、指令、输入/golden 字节及哈希。只有本题输入挂载到 agent 容器；
golden 由 Harbor 在 Oracle / verifier 阶段提供，不进入 agent 镜像。

## 镜像与运行

共享镜像默认标签由原 Dockerfile、附加层和 wheels 的内容生成，与任务选择无关。
当前资源生成 `spreadsheetbench-v2-harbor:env-63dc7cb9cbb5b1eb`，服务器已有该镜像。
已有兼容镜像时直接运行；仅在确需构建时执行：

```bash
.venv/bin/python scripts/build_spreadsheetbench_image.py --tasks-dir /tmp/my-new-spreadsheetbench-tasks
```

构建入口读取生成清单，调用一次 `docker build`。新流程的构建源由迁入资源生成到
`_shared_environment/`；已有 `docker/spreadsheetbench-v2/` 是保留的历史构建副本，
新转换器不读取或修改它。冷构建基础层仍需要网络或本地缓存，继承环境中的非固定包版本
不保证位级可复现。任务运行需要本机 Docker / Compose；相对 bind 挂载不支持远程 Docker daemon。

```bash
# 预览不创建运行目录、不调用模型。
.venv/bin/python scripts/run_benchmark.py --dataset /tmp/my-new-spreadsheetbench-tasks \
  --agent-config configs/agents/mini_swe.yaml \
  --model-config configs/models/spreadsheetbench_qwen38-27b.yaml --dry-run

# 真实评测另行显式启动；micro 可改选 micro_spreadsheetbench.yaml。
.venv/bin/python scripts/run_benchmark.py --dataset /tmp/my-new-spreadsheetbench-tasks \
  --agent-config configs/agents/mini_swe.yaml \
  --model-config configs/models/spreadsheetbench_qwen38-27b.yaml
```

验收基线原为 Harbor 0.22.0；2026-11-04 升级到 Harbor 0.25.0 后，生成任务的 Oracle／nop／scripted harness Docker 测试已重新通过（Python 3.13、mini-SWE-agent 2.4.6 不变）。
任务镜像提供 `/workspace`，输入 `/mnt/spreadsheet_data/<原文件名>`，输出
`/mnt/spreadsheet_output/<原ID>_output.xlsx`，兼容现有工作簿提示词与工件收集。

## 评分与验证

原 evaluator 快照（fork `418dc01` 版本，含上述 fork 修改）内容保持不变。Embedded 公式题跳过重算；其他数值/颜色题经 LibreOffice
重算临时副本。`reward.json` 保留二值 `reward`、`regression_accuracy`、
`modification_accuracy`，沿用四位小数及 regression >= 0.998 的规则。
缺失/损坏提交按原评分器给零分；重算等基础设施异常不输出 reward，交由 Harbor 记录异常。
（2026-11-11）损坏提交的判定：输出缺少 `[Content_Types].xml` 或 `xl/workbook.xml`（如 openpyxl 保存中途失败留下的
残缺 zip），或 input/golden 重算成功而唯独输出无法被 LibreOffice 打开/重算，均为模型失败：删除临时副本后交原评分器
计零分，`result.json` 记 `invalid_output: true`（不使用未重算的缓存值）。只有 input/golden 重算失败或服务无法启动
才算基础设施异常。已生成数据集中的 `tests/grade.py` 已同步为新模板；`conversion_manifest.json` 的
`adapter_resources_sha256` 仅为转换时出处记录，未重写。
Oracle 复制 golden，只验证包装/评分；nop 与脚本模型 smoke 不代表真实模型能力，也不证明历史实验分数等价。

默认测试不依赖外部原始数据、Docker 或模型 API：

```bash
.venv/bin/python -m pytest -q
```

生成任务的 Docker 专项测试需显式配置：

```bash
SSB_V2_DATASET=/home/sujunhang/excel_benchmark/SpreadsheetBench-2/data/spreadsheetbench-v2 \
RUN_DOCKER_TESTS=1 .venv/bin/python -m pytest -q \
  tests/integration/test_spreadsheetbench_preparation_docker.py
```

该专项生成四类代表任务并执行四个 Oracle、一个 nop、mini_swe / micro 各一次脚本模型检查。
默认用 pytest 临时目录；设置 `SSB_ADAPTER_VALIDATION_OUTPUT` 可保留任务和 job 日志。
首次迁移检查记录见 `results/adapter-migration-20261104/`；结果不回写已有数据和历史实验。


迁移最终验证：默认回归 **154 passed, 13 skipped**；新增真实 Docker 专项 **7 passed**
（四类 Oracle 均 reward=1、nop reward=0、mini_swe / micro 脚本模型工作簿检查通过）。
双 harness 轨迹导出成功。`uv lock --check --offline`、`uv pip check` 均通过。
迁移前记录的 6,276 个既有文件哈希全部保持一致，上游子模块工作区干净。
全量转换临时目录验证后已删除，保留 conversion manifest、逐文件哈希、对比结果及测试日志；
代表性任务和 Docker job 证据保留。本次验证创建的容器/网络均由 Harbor 清理，未清理历史容器。
以上均为工程检查，未调用真实模型 API、未重启或修改现有实验。
