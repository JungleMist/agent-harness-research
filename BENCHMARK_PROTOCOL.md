# SpreadsheetBench-2 探索阶段运行说明

当前处于探索阶段，运行时不使用 benchmark 协议锁。

## 使用

```bash
# 直接运行任意已转换的 Harbor 单任务，不需要预先生成协议。
.venv/bin/python scripts/run_harbor_task.py \
  --task datasets/mini-dataset/debugging-01-02 \
  --output results/my-run --model PROVIDER/MODEL --steps 100 --wall-time 1700

# 批量运行指定目录中的任务，命令超时可直接调整。
scripts/run_spreadsheetbench_full.sh --dataset datasets/spreadsheetbench-v2 \
  --workers 8 --steps 50 --command-timeout 120 --output results/new-full-run

# 仅发现任务并显示配置，不调用模型或生成结果目录。
scripts/run_spreadsheetbench_full.sh --dataset datasets/mini-dataset --dry-run
```

`--dataset` 指向直接包含 Harbor 任务子目录的目录，每个任务含 `task.toml`；
`_shared_environment` 等非任务目录自动忽略。任务数量与类别不写死，类别来自可选的
`metadata.category`。相对 dataset/output 路径按调用时的工作目录解释，支持空格。
结果目录仍要求使用新目录，避免覆盖已有实验产物；这属于输出保护，不是运行协议锁。

## 已取消的限制

- 删除 `lock_benchmark.py`、协议锁模块及配置目录中的旧 `.lock.json`。
- 单任务和批量入口删除 `--benchmark-lock`，不生成、复制或读取协议锁。
- 不再比较任务集合、指令／数据／评分代码哈希、资源限制、命令超时或镜像 ID。
- 不做运行前后的漂移校验，也不在批量启动前要求镜像已安装。
  镜像的实际构建、拉取和可用性由 Harbor 与任务自身配置处理。
- `run_protocol.json` 与 `batch_config.json` 保留实际模型、预算等运行参数；
  不包含锁路径、锁哈希或 protocol ID，不表示条件已冻结。
  单任务的 `run_status` 仅标记启动器是否完成，不表示锁校验通过。

任务文件、镜像和预算可直接修改后启动新实验。运行中修改共享文件可能使同批任务使用
不同条件；结果不能自动视为严格可比的单变量实验。参数记录保留可追溯信息，
但不承诺逐文件数据与镜像身份的完整复现。`uv.lock` 与第三方依赖版本固定属于安装管理，
不在此次运行锁移除范围内。

## 保留的执行与评分行为

- 命令超时（2026-11-04 起为 `agent.command_timeout_seconds`，旧写法 `environment.timeout` 仍可读取）正确传递到 Harbor 命令桥接，默认命令超时为 60 秒。
- 工作簿从 `/mnt/spreadsheet_output` 收集到 trial 的 `artifacts/workbooks/`。
- 正常提交、步数耗尽、任务时间耗尽均进入 verifier，评测已有输出。
  API／基础设施异常单独记录，不伪装成模型得分。任何 API 上下文超限错误均不在研究范围内、绝不应出现（见文末 2026-12-07 节）。
  新转换任务的 `verifier/reward.json` 同时输出原二值 `reward`、
  `regression_accuracy` 与 `modification_accuracy`。二值 `reward` 仍用于通过判定，
  两项准确率直接沿用原评分器（保留四位小数，regression >= 0.998 归为 1.0）。
  新全量脚本在 `status.json` 保留两项分数，`summary.json.accuracy_metrics` 记录各项
  `mean` 和 `scored_tasks`；均值仅包含正常评分且实际存在该指标的任务。
  旧版仅二值 reward 的任务仍可运行，不会凭空补齐准确率；历史实验结果不回写。
- 单题启动异常、结果缺失／损坏或未完成的运行均记录为 error，继续派发后续任务。
  所有任务结束后生成 `summary.json`、`failed_tasks.txt`、`error_tasks.txt`。
  reward=0 的正常失败不导致非零退出；存在基础设施／派发错误时整批结束后返回 1。
- Smoke 使用脚本响应并标记 `engineering_smoke`，不代表真实模型能力。

批量派发回归测试使用 stub 启动器，无需 Docker 或模型 API：

```bash
.venv/bin/pytest -q tests/integration/test_batch_dataset_parameter.py tests/integration/test_batch_failure_isolation.py
```

当前评分仍使用 Harbor 转换协议：数值／颜色题在 verifier 内通过 LibreOffice
重算临时副本，Embedded 题比较公式并跳过重算。这不自动证明与历史 SWE-agent 实验相同。


## 默认运行目录

未指定 `--output` 时，单题／批量默认写入
`results/<dataset>_<agent>_<model>_<YYYYMMDDHHmm>/`（项目根目录，北京时间）。
单题 dataset 取任务父目录名，批量取所选数据目录名；agent 取配置文件名，
model 取实际解析后的模型 ID，并将 `/` 等路径字符转换为 `-`。
同一分钟重复组合会报错，需显式选择其他输出目录；不会覆盖已有运行。
`--dry-run` 的 `output` 字段为预计路径，不创建该目录。


## Python 数据集入口（2026-11-01）

也可使用 `.venv/bin/python scripts/run_benchmark.py --dataset datasets/spreadsheetbench-v2`
支持三类配置、预算覆盖、--workers 和 --dry-run。
通过 benchmarks/harbor_dataset.py 复用单题启动器并隔离逐题失败。
`run_harbor_task.py` 仅接受 `--task`，不提供数据集入口。
通用 Harbor 数据集的 summary.reward_metrics 保留全部命名 reward 的均值和 scored_tasks，
completed 仅表示正常评分，不定义通用通过阈值。需要 SpreadsheetBench 原 passed/failed 与
accuracy_metrics 格式时继续使用 shell 批量脚本。详见 README 最新日期章节。


## benchmark 配置快照（2026-11-02）

Python benchmark 数据集入口在输出根目录生成 config_snapshot/effective.yaml，
整批子任务统一读取初始化合并后的配置和预算，不再读取项目原始配置／重新加载 .env。
凭证仅经进程环境传递，快照不含明文模型 API key。无指纹锁或指纹校验，来源哈希只作记录。
快照仅覆盖运行配置，不冻结数据、代码、镜像或模型服务；详见 README 最新章节。


## 原生数据准备（2026-11-04）

先用 `scripts/prepare_spreadsheetbench.py --dataset-root RAW --output-dir NEW` 转换本地原始数据，
再通过现有单题/批量入口运行 NEW。输入和输出必须显式指定；转换不启动镜像构建或评测。
必要时通过 `scripts/build_spreadsheetbench_image.py --tasks-dir NEW` 构建一次共享镜像；
服务器已有兼容镜像时直接复用。默认 297 题，Visualization 24 题不纳入 Linux 离线评分。
转换源码与资源归入项目 benchmark 数据准备层，不属于 agent harness 或扩展组合。
本次迁移不替换当前任务，不修改评分口径、不添加运行锁、不升级 Harbor 0.22.0。
详细用法、来源和验证边界见 [数据准备文档](docs/data_preparation/spreadsheetbench_v2.md)。


## 2026-11-04：environment config 控制 Harbor setup 文档注入

新增 `setup.documentation` 项目配置段：enabled/source/target/entrypoint。
这是原先“纯 Harbor JobConfig 子集”的明确扩展；其余 Harbor 字段仍原样透传。
该段由公共 ResearchHarborAgent.setup() 上传目录并验证入口，成功后向系统提示词追加路径，
覆盖 mini/micro；关闭时无上传或提示。本地 run_agent.py 不受影响。
Python 批量入口将源文档复制到 config_snapshot/documentation，各子任务共用副本。
记录实际文件哈希与 setup 耗时，不引入运行锁、不修改任务/镜像/依赖、不调用模型。
详见 docs/experiments/openpyxl_documentation.md；示例环境 profile 需填写真实文档源目录。
验证：默认回归 216 passed, 17 skipped；新增真实 Docker 4 passed（双 harness × 开/关，脚本模型）。
未捆绑正式 openpyxl 文档内容，调用方提供 source；工程夹具不作为开发文档。

## 2026-12-07：工作簿单操作与跨用例脚本

选择对应的本地任务目录，使用通用 Python dataset runner 及 `harbor_docker_submission.yaml`，按题收集 `artifacts/submission/`。InstructExcel 记录整题工作簿正确性。v1 每条指令仅运行一次 agent，脚本复用于本题全部用例，汇总 hard、soft 和原样复制对照。公式统一在 verifier 镜像中重算，基础设施异常从已评分分母中单列。交叉比较使用各自协议内的配对任务和指标。[数据准备与验证](docs/data_preparation/workbook_benchmarks.md)

## 2026-12-07：context management 定位与 API 上下文超限边界

- `context_management` 是所有真实模型单题与批量实验中**基础 Harness 的必要组件**，不做“关闭上下文管理”的对照。Harbor CLI 为兼容既有 smoke 仍保留 `mini_swe_harbor.yaml` 作为历史默认 `--agent-config`，因此真实推理评测必须显式选用启用 `context_management` 的 `--agent-config`（如 `mini_swe.yaml`、`mini_swe_v2.yaml`、`spreadsheetbench_swe.yaml`），并确保所选模型配置的 `max_input_tokens + max_output_tokens`（留出分词余量）不超过端点实际加载的上下文窗口。
- 任何模型 API 上下文超限错误（context length / window exceeded 或 `ContextWindowExceededError`）均不在研究范围内，在有效实验中绝不应出现。一旦观测到此类错误，说明 harness 或模型上下文预算配置有误，须先修正配置并重跑，不得记为合法的模型评测结果。
