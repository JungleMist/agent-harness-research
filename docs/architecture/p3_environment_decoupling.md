# P3 实施计划：独立 environment 配置，交由 Harbor 管理

- 日期：2026-11-04（同日修订）
- 状态：已实施（2026-11-04，Harbor 0.25.0 上完成）；验证结果见 README 同日一节
- 前置：`harness_modularization.md` 的 P0–P2 已完成（含 §7 实施记录）

## 0. 口径

**Harbor 是 environment 的一部分。** 环境的创建、启动、执行、产物收集、重试、并发与销毁，都由 Harbor 的 Job → JobPlan → Trial 抽象层负责。本仓库不另建环境抽象、特征匹配或探针。

P3 只做一件事：把环境配置从启动器代码和 agent YAML 里拿出来，放进独立的 environment 配置文件，再原样传给 Harbor 的 `JobConfig`。

上一版计划中的以下内容全部撤销：
- 中立 `environments/` 包；
- 特征词表与需求匹配；
- `local_host` 后端 profile；
- 数据集 profile 与 `--dataset-config`；
- setup 探针；
- 自定义的环境 schema 与翻译层；
- 环境 parity 测试。

**术语核对。** Harbor 0.22.0 和升级后的 0.25.0 中都没有名为 runner 或 campaign 的类。对应的抽象是：
- `harbor.job.Job` / `JobConfig`：一次运行的配置与调度；
- `harbor.job_plan.JobPlan`：把配置展开为各个 trial；
- `harbor.trial`：单个 trial 的环境生命周期；
- CLI `harbor sweeps`：多次 Job，读取同一份 JobConfig YAML。

本计划以 `JobConfig` 作为唯一的接入面。

## 1. 已定决策

1. **命令超时留在 agent 配置。** 改名为 `agent.command_timeout_seconds`，它属于 agent 预算，不属于环境。
2. **不新增绕过 Harbor 的 Docker 后端。** 本地 `run_agent.py` 维持现状，在宿主机执行，不属于 environment 轴。
3. **数据集不新增配置轴。** 任务内容（镜像、compose、`workdir`、verifier）仍由 Harbor 任务目录的 `task.toml` 和 `environment/` 声明，Harbor 自行读取。

## 2. 当前写在代码里的环境配置

| 位置 | 当前内容 | 归宿 |
|---|---|---|
| `scripts/run_harbor_task.py` | `EnvironmentConfig(type="docker", delete=True)`，`artifacts=[/mnt/spreadsheet_output → workbooks]` | environment 配置文件 |
| `scripts/run_benchmark.py --smoke` | `EnvironmentConfig(type="docker", delete=True)`，以及 `n_attempts`、`n_concurrent_trials`（取自 `experiments/baseline.yaml`） | environment 配置文件 |
| agent YAML 的 `environment.timeout` | 每条命令的超时秒数 | `agent.command_timeout_seconds`（见决策 1） |

以下内容属于任务本身，不改动：
- smoke 生成器写进任务 compose 的 `pull_policy: never` 和 `network_mode: none`；
- `baseline.yaml` 中的 `docker_image`；
- 转换器生成的 `task.toml` 和 compose。

## 3. 设计

### 3.1 environment 配置文件：`configs/environments/*.yaml`

文件内容是 Harbor `JobConfig` 的一个子集，键名和取值与 Harbor 完全一致，不做任何改名或翻译：

```yaml
# harbor_docker.yaml：Harbor 单任务和批量运行的默认值，与现在写死的配置等价
environment:            # 原样传给 harbor.models.trial.config.EnvironmentConfig
  type: docker
  delete: true
  # 可选：force_build、override_cpus、override_memory_mb、override_storage_mb、
  #       mounts、extra_docker_compose、env、kwargs、extra_allowed_hosts ……
artifacts:              # 原样传给 JobConfig.artifacts
  - {source: /mnt/spreadsheet_output, destination: workbooks}
```

```yaml
# harbor_docker_smoke.yaml：生成的 smoke 任务使用；不收集产物，与现状一致
environment: {type: docker, delete: true}
n_attempts: 1
n_concurrent_trials: 1
```

**允许的顶层键**（都是 `JobConfig` 字段）：
- `environment`、`artifacts`
- `retry`、`n_attempts`、`n_concurrent_trials`
- `timeout_multiplier`、`agent_timeout_multiplier`、`verifier_timeout_multiplier`、`agent_setup_timeout_multiplier`、`environment_build_timeout_multiplier`

**保留给启动器的键**，在文件中出现即报错：`agents`、`tasks`、`datasets`、`jobs_dir`、`job_name`、`quiet`、`source_jobs`。原因是这些描述的是"跑什么、用哪个 agent"，不是环境。

**校验**全部交给 Harbor 自带的 pydantic 模型（`EnvironmentConfig`、`RetryConfig`、`ArtifactConfig`）。本仓库只检查顶层键是否在允许名单内，不复制 Harbor 的字段定义。

**重复尝试限制**：Python 和 shell 数据集批量汇总只支持每题一个结果，因此要求 `n_attempts: 1`（默认值）；其他值在输出创建和模型调用前报错。单题入口保留 Harbor 的重复尝试能力。

**关于并发**：`--dataset --workers` 的含义不变，仍由本仓库按"每题一个子进程、一个 Job"的方式分发，以保证失败隔离。单题 Job 只有一个 trial，所以文件里的 `n_concurrent_trials` 只对 smoke 这类单 Job 多 trial 的场景有意义。文档中需写明这一点。

### 3.2 唯一的传递点：`benchmarks/harbor_environment.py`

提供三个函数：
- `load_environment_config(path) -> dict`：读取 YAML，检查顶层键是否在允许名单内，并用 Harbor 模型校验，校验失败直接抛出 Harbor 的错误。
- `job_config(environment_config, *, job_name, jobs_dir, agents, tasks, quiet=True) -> JobConfig`：由启动器提供"跑什么"，与环境配置合并成 `JobConfig`。这是全仓库唯一构造 `JobConfig` 的地方。
- `describe(environment_config) -> dict`：返回 `JobConfig.model_dump(mode="json")` 中与环境相关的部分，用于溯源和 `--dry-run`。

### 3.3 启动器

- `run_harbor_task.py`、`run_benchmark.py`（`--smoke` 和 `--dataset`）以及 `run_spreadsheetbench_full.sh` 新增 `--environment-config` 参数。
  - 默认值：Harbor 单任务和批量为 `harbor_docker.yaml`，smoke 为 `harbor_docker_smoke.yaml`。
  - 启动器删除写死的 `EnvironmentConfig`、`artifacts`、`n_attempts`、`n_concurrent_trials`，统一改为调用 `job_config(...)`。
- 批量快照：初始化时把 environment 配置解析一次，写入 `config_snapshot/environment.yaml`（与 `effective.yaml` 并列）。每个子进程都通过 `--environment-config` 指向这份快照，不再读取项目里的 profile，沿用 2026-11-02 的快照约定。
- `run_protocol.json`、`batch_config.json` 和 `--dry-run` 记录：environment 配置的来源路径、哈希，以及 `describe()` 的结果。这些只用于溯源，不做强制校验。Harbor 自己写的 trial `config.json` 保持不变。
- `configs/experiments/baseline.yaml` 删除 `n_attempts` 和 `n_concurrent_trials`（迁到 smoke 的 environment 配置），只保留 `smoke` 和 `docker_image`。
- 输出目录命名不变，环境不进入目录名。

### 3.4 agent 配置：只迁移命令超时

- 新增 `agent.command_timeout_seconds`。agent YAML 的 `environment:` 段改为可选。
- 兼容旧格式：旧 profile 和已有的 `effective.yaml` 中，`environment.timeout` 读作 `agent.command_timeout_seconds`。两者同时出现且值不同时报错。`environment` 中出现 `timeout` 以外的键也报错，并提示环境配置应写入 `configs/environments/`。
- `--command-timeout` 参数的含义不变。
- 读取命令超时的位置统一改为 `agent.command_timeout_seconds`，涉及：`harbor_agent.py`、`harbor_dataset.py`、`run_harbor_task.py`、`config_snapshot.py`、shell runner，以及两个 adapter 的本地路径。adapter 把参数交给上游 `DefaultAgent` 或 micro 循环之前，先取出这个字段。
- 现有六个 agent YAML 按新格式改写，数值不变。

## 4. 不做的事（本次范围之外）

- 不修改 agent 包的执行方式：Harbor 路径已经通过 `HarborExecutor` 注入执行器，P2 已完成；本地路径照旧。
- `/workspace` 检查和 `workdir` 暂不处理。它们属于任务契约（`task.toml` 的 `workdir`），以后可改为读取任务配置。
- `HarborEnvironmentBridge` 仍留在 mini 包中，只作为兼容入口，不在本次清理。
- 不改 verifier、奖励语义、任务镜像和转换器的输出。
- 不做 sweeps 接入、实验元组、`compare_results.py`、`benchmarks/metrics.py`，这些属于 P4，占位符保持为空。
- 不加运行锁，不做配置指纹的强制校验。

## 5. 分阶段

| 阶段 | 内容 | 验收 |
|---|---|---|
| P3-0 | 采集基线：Harbor smoke、一题 SpreadsheetBench scripted 任务、一次 `--dataset --dry-run`；保存 trial `config.json` 与 `run_protocol.json` | 留作比对 |
| P3-1 | `configs/environments/` 两个文件；新增 `benchmarks/harbor_environment.py` | 单元测试：两个默认文件生成的 `JobConfig.environment` 和 `artifacts`，与改造前写死的值逐字段相等 |
| P3-2 | 三个 Python 入口和 shell runner 改用 `job_config()`；批量快照；溯源；dry-run | 现有测试全部通过；Docker 全量测试通过 |
| P3-3 | agent 配置中命令超时的迁移，以及旧格式兼容 | 旧 `effective.yaml` 能加载；本地和 Harbor smoke 产物与基线一致 |
| P3-4 | 文档 | 见第 7 节 |

结构比对的口径：
- trial `config.json` 中的 `environment`、`artifacts` 与基线一致；
- 消息、指标、退出状态、奖励和 workbook 产物一致；
- 允许的差异只有新增的溯源字段。

## 6. 测试

1. **透传**（新建 `tests/unit/test_harbor_environment.py`）：
   - 文件中的任意 `EnvironmentConfig` 字段（例如 `override_cpus`、`mounts`）都能原样出现在生成的 `JobConfig` 中；
   - 字段名写错时，由 Harbor 的 pydantic 报错；
   - 保留键（`agents`、`tasks` 等）出现在文件中时报错；
   - smoke 配置不收集产物，默认配置收集 `workbooks`。
2. **快照**：子进程收到的 `--environment-config` 指向 `config_snapshot/environment.yaml`；初始化后修改项目里的 profile，不影响后续任务（仿照现有 `test_config_snapshot.py` 的写法）。
3. **超时迁移**：
   - 旧格式 `environment.timeout` 映射为新字段；
   - 新旧字段冲突时报错；
   - `environment` 出现多余键时报错；
   - `--command-timeout` 的优先级不变。
4. **依赖规则**（扩展 `test_composition.py::test_dependency_direction`）：
   - `JobConfig` 和 `EnvironmentConfig` 只在 `benchmarks/harbor_environment.py` 中构造；
   - `agents/**` 和 `common/` 不 import harbor。
5. **回归**：默认测试和 `RUN_DOCKER_TESTS=1` 全量测试通过，并通过第 5 节的结构比对。

## 7. 文档同步

- AGENTS.md 和 CLAUDE.md 新增"Environment config (P3)"一节，说明：Harbor 负责环境管理，配置是 `JobConfig` 的子集并透传；命令超时属于 agent；快照文件为 `environment.yaml`。同步修改 Harbor 架构一节中"写死 docker / artifacts"的描述。
- README 新增一节，写明用法和验证结果。
- 在 `harness_modularization.md` §7 追加说明：设计文档 §3.4 中"environment 从 agent config 拆出"的部分，按本文口径修正——环境由 Harbor 管理，超时留在 agent 配置。

## 8. 待确认与风险

- **默认 environment 配置包含 SpreadsheetBench 的产物收集。** 这是为了与现在"所有 Harbor 任务都收集 `/mnt/spreadsheet_output`"的行为保持一致。如果跑的是其他数据集，应显式选择不含产物收集的配置。更彻底的做法是把产物声明迁到任务的 `task.toml`（Harbor 0.22 的 `TaskConfig.artifacts` 支持这一点），但这需要修改转换器，不在本次范围内。
- **命令超时 `--command-timeout` 与 Harbor 任务级 `[agent] timeout_sec` 是两个层级。** 前者是 agent 内单条命令的上限，后者是 Harbor 对整个 agent 阶段的上限，后者可通过 environment 配置里的 `agent_timeout_multiplier` 调整。文档中需写明两者的区别，避免混淆。
- **磁盘**：根分区 87%，剩约 239G。本次不增加并行容器。

## 9. 实施记录（2026-11-04）

- 先将 Harbor 升级到 0.25.0，再实施本计划，两步都已通过全量回归（见 README）。
- 与计划的差异：Harbor 的 `EnvironmentConfig`、`RetryConfig`、`ArtifactConfig` 会静默忽略未知字段，所以除了检查顶层允许名单，还按 Harbor 模型自身的 `model_fields` 拒绝拼错的嵌套字段。这里没有复制 Harbor 的字段定义。
- agent YAML 实际改写的是五个文件；`openhands.yaml` 是空占位符，没有改动。
