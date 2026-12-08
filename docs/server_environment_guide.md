# 服务器环境指南（个人电脑开发参考）

- 快照日期：2026-12-04
- 服务器：`sujunhang@3090-server`（主机名 `3090`）
- 仓库：`/home/sujunhang/agent-harness-research`
- Git：`main`，提交 `c499124`（2026-11-29）；子模块 `third_party/mini-swe-agent` 为 `a83fcae`（官方 `v2.4.6`）
- 用途：在个人电脑上复现开发/测试，或从服务器迁移运行环境时对照

> 本文记录服务器当前可运行状态，不是一键安装脚本。个人电脑请按第 4 节初始化；只跑单元测试时看“最小开发环境”，需要 Docker/Harbor 或完整 benchmark 时再看后续小节。

## 0. 结论摘要

- 项目核心是 **Python 3.13 + uv + Harbor 0.25.0 + mini-SWE-agent 2.4.6**；默认测试不需要 GPU、Docker 镜像或真实模型 API。
- 服务器是 **Ubuntu 20.04 + 64 线程 + 125 GiB 内存 + 8×RTX 3090**。GPU 只服务本地 vLLM 模型；仓库测试与 SpreadsheetBench 评分容器都不依赖 CUDA。
- 个人电脑最关键的三件事：
  1. 用 uv 安装 Python 3.13.15，不要使用系统 Python；
  2. 准备本地 Docker + Compose v2（Harbor 不支持远程 Docker daemon）；
  3. Docker smoke 依赖的固定镜像和 SpreadsheetBench 任务镜像都不在 Git 中，需要单独准备（前者只在配置中固定了 image ID）。

## 1. 服务器硬件与系统

| 项目 | 服务器值 |
|---|---|
| 操作系统 | Ubuntu 20.04.6 LTS（Focal） |
| 内核 | Linux 5.4.0-132-generic，x86_64 |
| CPU | 2 × AMD EPYC 7302，16 核/32 线程每颗，共 64 线程 |
| 内存 | 125 GiB，检查时约 105 GiB 可用；Swap 8 GiB |
| 磁盘 | `/` 为 1.9 TB NVMe，检查时剩余约 276 GB（使用率 85%） |
| GPU | 8 × NVIDIA GeForce RTX 3090 24 GB；驱动 570.172.08，CUDA Version 12.8 |
| GPU 占用（检查时） | 仅 GPU 3 被 vLLM `Qwen3.5-4B` 占用约 22.4 GiB，其余空闲 |
| 时区 | Asia/Shanghai（CST） |
| Docker 数据 | 默认 `/var/lib/docker`；`docker system df` 显示镜像 44 个、约 237 GB，其中大量是其它项目的 vLLM 镜像 |

注意事项：

- 服务器是共享机器，不要执行全局 `pip install`、不要升级系统 Python、不要随意 `docker system prune`。
- 项目依赖安装在仓库内 `.venv/`，Python 解释器由 uv 管理在 `~/.local/share/uv/python/`，与服务器全局环境隔离。

## 2. 关键软件版本

| 工具/组件 | 服务器版本 | 个人电脑建议 |
|---|---|---|
| Python（项目） | 3.13.15，uv 管理的独立 CPython | 由 `uv sync --locked` 自动安装；不要用系统 Python |
| 系统 Python | 3.14.7（miniconda） | 与本项目无关，不要用它跑项目 |
| uv | 0.12.19，位于 `~/.local/bin/uv` | 0.12 及以上；以 `uv.lock` 为准 |
| Harbor | 0.25.0 | 固定在 `pyproject.toml`，不要随意升级 |
| mini-SWE-agent | 2.4.6，Git 子模块 + editable 安装 | 使用子模块固定提交 |
| LiteLLM / OpenAI | 1.99.0 / 2.54.0 | 由 `uv.lock` 锁定 |
| Pydantic / PyYAML | 2.13.5 / 6.0.3 | 由 `uv.lock` 锁定 |
| pytest | 8.4.2 | dev 依赖组 |
| Docker | 28.1.1 | Docker Engine 或 Docker Desktop，需带 Compose v2 |
| Docker Compose | v2.35.1 | v2.x |
| Git | 2.25.1 | 任意较新版本 |
| GCC / Make | 9.4.0 / GNU Make | 一般无需编译；有预编译 wheel |
| Node.js | 24.22.1 | 本项目不使用 |
| Locale | `LANG=zh_CN.UTF-8`，但系统缺少对应 locale，会打印 `Cannot set LC_*` 警告 | 个人电脑建议用 `C.UTF-8` 或完整安装 `zh_CN.UTF-8` |

依赖一致性检查结果（2026-12-04）：

```text
uv lock --check   -> Resolved 114 packages
uv pip check      -> Checked 111 packages, All installed packages are compatible
```

## 3. 仓库布局与服务器特有资源

仓库本身约 30 MB（不含生成目录）。服务器上仓库总占用约 15 GB，主要是 `results/`、生成数据集和 `.venv/`。

| 路径 | 服务器大小 | 是否入库 | 说明 |
|---|---:|---|---|
| `.venv/` | 555 MB | 否 | uv 创建的项目虚拟环境 |
| `.cache/uv/` | 556 MB | 否 | 项目级 uv 缓存（`UV_CACHE_DIR`） |
| `datasets/mini-dataset/` | 24 MB | 是 | 30 题小型 Harbor 数据集，可直接用于测试/示例 |
| `datasets/Debugging/` | 447 MB | 否 | 生成数据，clone 后不存在 |
| `datasets/Financial_Model/` | 429 MB | 否 | 生成数据，clone 后不存在 |
| `datasets/spreadsheetbench-v2/` | 890 MB | 否 | 297 题完整生成数据，clone 后不存在 |
| `resources/documentation/` | 12 MB | 否 | openpyxl 3.1.5 文档快照，可重新生成 |
| `results/` | 13 GB | 否 | 历史运行产物、轨迹和日志；不要复制或提交 |
| `third_party/mini-swe-agent/` | — | 子模块 | 固定 `v2.4.6`，不要修改或 `--remote` 更新 |

服务器上还有以下**仓库外**资源，个人电脑通常不需要：

| 路径 | 服务器大小 | 用途 |
|---|---:|---|
| `/home/sujunhang/excel_benchmark/SpreadsheetBench-2/` | 252 MB | SpreadsheetBench-2 原始数据，数据准备脚本的 `--dataset-root` |
| `/home/sujunhang/models/` | 141 GB | 本地模型（Qwen3.5-4B/9B、Qwen3.8-27B 等） |
| `/home/sujunhang/envs/vllm/` | 13 GB | 服务器上的 vLLM Python 环境 |

## 4. 个人电脑初始化

### 4.1 最低要求

| 场景 | 需要准备 | 建议配置 |
|---|---|---|
| 只开发/跑默认测试 | Git、uv、约 2 GB 磁盘 | 4 核 CPU、8 GB 内存即可 |
| 加跑 Harbor Docker smoke | 再加本地 Docker + Compose v2，约 5 GB 磁盘 | 8 GB 内存以上 |
| 跑完整 SpreadsheetBench | 再加 3 GB 任务镜像、约 2 GB 数据、可访问的模型端点 | 16 GB 内存、20 GB 以上可用磁盘 |

操作系统建议：

- Linux：Ubuntu 20.04+/Debian 11+ 均可；把用户加入 `docker` 组。
- macOS：Docker Desktop，建议分配至少 8 GB 内存；Apple Silicon 需要按 amd64 镜像处理（见 6.3）。
- Windows：使用 WSL2，仓库放在 WSL 的 Linux 文件系统内（如 `~/agent-harness-research`），不要放在 `/mnt/c/...`。

### 4.2 从零初始化

安装、测试与目录约定以 [README](../README.md) 和 [AGENTS.md](../AGENTS.md) 为准；本节只给出最短路径。

```bash
# 1) 克隆主仓库和子模块（SSH 未配置时改用 https://github.com/JungleMist/agent-harness-research.git）
git clone --recurse-submodules git@github.com:JungleMist/agent-harness-research.git
cd agent-harness-research

# 2) 使用 uv；把 uv 放到 PATH，并把缓存放在项目内（与服务器一致）
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$PWD/.cache/uv"

# 3) 安装锁定依赖；uv 会按 .python-version 下载 CPython 3.13.15
uv sync --locked
uv lock --check
uv pip check

# 4) 只有需要真实模型时才需要 .env
cp .env.example .env
# 编辑 .env，填入对应 provider 的 key；不要提交
```

说明：

- 必须带子模块克隆。`third_party/mini-swe-agent` 是项目 editable 依赖，缺失时 `uv sync` 会失败。
- 不要用 `git submodule update --remote` 更新研究基线；固定提交是 `a83fcae` / `v2.4.6`。
- 不要删除或重新生成 `uv.lock`。若 `uv run --locked` 报锁文件缺失，应先报告，而不是静默 `uv lock`。
- 项目没有配置 linter/formatter；测试使用 `pytest`。
- 如果 uv 安装命令需要参考：Linux/macOS 为 `curl -LsSf https://astral.sh/uv/install.sh | sh`，Windows PowerShell 为 `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`。

### 4.3 三档环境，按需选择

| 档位 | 额外依赖 | 验证命令 |
|---|---|---|
| A. 最小开发 | 无 | `uv run --locked python scripts/run_agent.py --smoke`；`uv run --locked pytest -q` |
| B. Docker 工程验证 | 本地 Docker + smoke 镜像 | `uv run --locked python scripts/run_benchmark.py --smoke` |
| C. 完整 SpreadsheetBench | SpreadsheetBench 任务镜像 + 生成数据 + 模型端点 | `scripts/run_benchmark.py --dataset ...` 或 `scripts/run_harbor_task.py` |

## 5. 环境变量与模型配置

### 5.1 `.env` 的加载方式

- 运行入口会在仓库根目录读取 `.env`；`.env` 已被 `.gitignore` 忽略。
- `.env.example` 是通用模板，只列出 `AGENT_MODEL`、`OPENAI_API_KEY`、`OPENAI_BASE_URL`。
- 服务器实际使用的是按 provider 命名的变量；个人电脑按所选模型配置填写即可：

```dotenv
# configs/models/remote_deepseek.yaml 使用
DEEPSEEK_BASE_URL=https://your-endpoint/v1
DEEPSEEK_API_KEY=...

# configs/models/remote.yaml 使用
FEATHERLESS_BASE_URL=https://your-endpoint/v1
FEATHERLESS_API_KEY=...

# 兜底：当模型配置没有显式 name/base_url/api_key 时使用
AGENT_MODEL=openai/your-model-name
OPENAI_BASE_URL=https://your-endpoint/v1
OPENAI_API_KEY=...
```

不要把真实 key、base URL 或 `.env` 提交到 Git。

### 5.2 模型配置对照

| 配置文件 | 端点 / 环境变量 | 模型名 | 说明 |
|---|---|---|---|
| `configs/models/local_qwen38-27b.yaml` | `http://127.0.0.1:8000/v1`，`api_key: "local"` | `openai/qwen3.8-27b` | 服务器本地 vLLM 配置 |
| `configs/models/spreadsheetbench_qwen38-27b.yaml` | `http://127.0.0.1:8000/v1`，`api_key: "local"` | `openai/qwen3.8-27b` | SpreadsheetBench 基线预算（32k 输入） |
| `configs/models/local_qwen35-9b.yaml` | `http://127.0.0.1:8001/v1`，`api_key: "local"` | `openai/qwen3.5-9b` | 服务器本地 vLLM 配置 |
| `configs/models/qwen35-9b-context-128k.yaml` | `http://127.0.0.1:8001/v1` | `openai/qwen3.5-9b` | 128k 上下文实验组 |
| `configs/models/qwen35-9b-context-256k.yaml` | `http://127.0.0.1:8001/v1` | `openai/qwen3.5-9b` | 256k 上下文实验组 |
| `configs/models/remote.yaml` | `${FEATHERLESS_BASE_URL}` / `${FEATHERLESS_API_KEY}` | `openai/Qwen/Qwen3.8-27B` | 远程 Featherless 兼容端点 |
| `configs/models/remote_deepseek.yaml` | `${DEEPSEEK_BASE_URL}` / `${DEEPSEEK_API_KEY}` | `deepseek-flash` | 远程 DeepSeek 兼容端点 |

各配置文件的重试、超时和上下文预算说明见 [模型配置说明](configuration/model_profiles.md)。

补充：

- `local_*` 配置里的 `"local"` 是本地服务占位 key，不是真实凭证。
- 配置文件中的 `max_input_tokens` / `max_output_tokens` 是声明的预算，不是对端点实际容量的探测。`context_management` 是所有真实推理的**基础 Harness 必要组件**，且**任何 API 上下文超限错误均不在研究范围内、绝不应出现**（2026-12-07 口径）：启动真实任务前，请核对所选 `--agent-config` 已启用 `context_management`（勿将仅用于 smoke 的 `mini_swe_harbor.yaml` 或裸 `micro.yaml` 用于真实多步评测），并确保 `max_input_tokens + max_output_tokens`（留出分词误差余量）不超过端点实际加载的上下文窗口（例如 vLLM `--max-model-len`）。
- 真实运行要求模型支持 **bash/function calling**；不支持 tool call 的端点只能用于离线 smoke 或普通对话。
- RSI 配置可能向本地端点发送 `enable_thinking` 或 vLLM reasoning 参数；远程通用 OpenAI 兼容端点未必支持，切到远程模型时先跑小规模 smoke。

### 5.3 服务器本地模型服务现状（检查时）

| 端口 | 状态 | 对应配置 |
|---|---|---|
| `127.0.0.1:8000` | 未监听 | `local_qwen38-27b.yaml`、`spreadsheetbench_qwen38-27b.yaml` |
| `127.0.0.1:8001` | 未监听 | `local_qwen35-9b.yaml` 及 128k/256k 变体 |
| `127.0.0.1:8002` | 正在服务 `qwen3.5-4b`（Qwen3.5-4B） | 当前配置未直接引用 |

也就是说，配置里写的端口和实际运行的服务不一定一致。运行前先检查：

```bash
ss -ltn | grep -E ':(8000|8001|8002)\b'
curl -s http://127.0.0.1:8000/v1/models | head
```

个人电脑没有本地 GPU 时：

- 优先使用 `remote.yaml` 或 `remote_deepseek.yaml`，把 key 写入本地 `.env`；
- 或把模型配置复制到仓库外（例如 `/tmp/my-model.yaml`），改成你可访问的 OpenAI 兼容地址，再用 `--model-config /tmp/my-model.yaml`；
- 不要为了本地调试去改服务器固定基线配置并提交。

## 6. Docker 与 Harbor

### 6.1 基本要求

环境配置由 Harbor 管理，边界与字段说明见 [Harbor 环境配置](architecture/p3_environment_decoupling.md)。

- Harbor 通过 **本地 Docker daemon + Docker Compose v2** 启动任务容器；相对 bind mount 不支持远程 Docker daemon。
- 任务目录要位于 Docker Desktop 的共享路径内：macOS 建议放在用户主目录，Windows 建议放在 WSL 文件系统内；不要放在 `/mnt/c` 或未共享的 `/tmp`。
- Linux 用户加入 `docker` 组；macOS/Windows 使用 Docker Desktop，并确认 Compose v2 可用。
- 任务容器默认资源请求为 **2 CPU / 4096 MB 内存 / 10 GB 存储**（见 `datasets/*/task.toml`）。并发 `--workers` 时按倍数预留。
- 服务器上 Docker 还配置了 `nvidia-container-runtime`，但本项目任务容器不使用 GPU；CUDA toolkit 不是运行前提。

### 6.2 本项目需要的镜像

| 镜像 | 服务器大小 | 用途 | 是否在 Git 中 |
|---|---:|---|---|
| `python:3.12-slim`（本地 ID `sha256:ec7d6c95cd36...`） | 127 MB | Harbor Docker smoke 的固定镜像 | 否，需本地准备 |
| `spreadsheetbench-v2-harbor:env-63dc7cb9cbb5b1eb` | 3.05 GB | SpreadsheetBench-2 任务镜像（含 LibreOffice/openpyxl） | 否，需构建或导入 |

### 6.3 Docker smoke 的固定镜像

`configs/experiments/baseline.yaml` 固定了不可变镜像 ID：

```yaml
docker_image: sha256:ec7d6c95cd3692a2e2d228a8b1ca74e4025b54121fcc4c5da6f09cfa473315ad
```

服务器上对应 `python:3.12-slim`，架构 `linux/amd64`，容器内 Python 3.12.14。个人电脑直接 `docker pull python:3.12-slim` 通常会得到**另一个 image ID**，smoke 会因 `pull_policy: never` 找不到镜像而失败。可选做法：

1. **推荐（本地开发）**：拉取镜像后，把 `configs/experiments/baseline.yaml` 中的 `docker_image` 改成你本地的 tag 或 image ID，再跑 smoke。该改动属于机器相关配置，提交前应与服务器基线确认。
2. **要求位级一致**：在服务器执行 `docker save python:3.12-slim -o smoke-python312.tar`，拷贝到个人电脑后 `docker load -i smoke-python312.tar`。
3. **Apple Silicon**：使用 `docker pull --platform linux/amd64 python:3.12-slim`，并核对得到的 image ID；若与固定值不同，按第 1 种方式修改配置。运行时还会经过 amd64 模拟，速度较慢。

### 6.4 SpreadsheetBench 任务镜像

当前转换器生成的任务共享镜像标签为 `spreadsheetbench-v2-harbor:env-63dc7cb9cbb5b1eb`，服务器已存在。新机器在生成任务目录后构建：

```bash
.venv/bin/python scripts/build_spreadsheetbench_image.py \
  --tasks-dir /path/to/generated-spreadsheetbench-tasks
```

注意：

- `docker/spreadsheetbench-v2/` 是保留的历史构建副本；当前转换器使用的是生成目录里的 `_shared_environment/`，不是这个目录。
- 基础镜像是 `m.daocloud.io/docker.io/library/python:3.11.10-bullseye`。首次构建需要网络；在无法访问该镜像源的网络里，可先 `docker pull python:3.11.10-bullseye`，再 `docker tag` 成同名镜像，或修改生成目录中的 Dockerfile。
- 构建过程会安装 LibreOffice、openpyxl、numpy、pandas 等，镜像约 3 GB；宿主机不需要安装 LibreOffice。
- 任务镜像和 smoke 镜像都是 `linux/amd64`；Apple Silicon 上通过模拟运行，完整 benchmark 会明显更慢。

### 6.5 Docker 测试与清理

```bash
# 默认跳过真实 Docker 测试
uv run --locked pytest -q

# 显式包含 Harbor -> Docker -> agent -> verifier
RUN_DOCKER_TESTS=1 uv run --locked pytest -q --junitxml=results/pytest.xml

# 只跑 Docker smoke
uv run --locked python scripts/run_benchmark.py --smoke
```

- Harbor 会自行创建、删除 trial 容器；镜像和 `results/` 会保留。
- 服务器 Docker 占用很大且包含其它项目镜像，不要执行全局 `docker system prune`。个人电脑可用 `docker system df` 自查。

## 7. 数据与文档资源

### 7.1 数据集

- `datasets/mini-dataset/` 是仓库内唯一可直接使用的数据集（30 题），适合测试和 dry-run。
- `datasets/Debugging/`、`datasets/Financial_Model/`、`datasets/spreadsheetbench-v2/` 都是生成产物，已被 `.gitignore` 忽略，clone 后不会存在。
- 完整 SpreadsheetBench-v2 需要原始数据。服务器原始数据在：

```text
/home/sujunhang/excel_benchmark/SpreadsheetBench-2/data/spreadsheetbench-v2
```

生成 297 题的示例（路径按个人电脑实际位置替换）：

```bash
.venv/bin/python scripts/prepare_spreadsheetbench.py \
  --dataset-root /path/to/SpreadsheetBench-2/data/spreadsheetbench-v2 \
  --output-dir /path/to/generated-spreadsheetbench-tasks
```

转换只依赖标准库和本地源数据，不下载数据、不启动 Docker、不调用模型。详细说明见 [SpreadsheetBench-v2 数据准备](data_preparation/spreadsheetbench_v2.md)。

### 7.2 openpyxl 文档快照

`resources/documentation/openpyxl-3.1.5/` 不纳入 Git，需要时重新生成：

```bash
.venv/bin/python scripts/prepare_openpyxl_docs.py
```

该脚本需要访问 `openpyxl.pages.heptapod.net` 和 PyPI；生成后 `configs/environments/harbor_docker_openpyxl_docs.yaml` 才能按相对路径注入文档。说明见 [openpyxl 文档实验](experiments/openpyxl_documentation.md)。

### 7.3 生成任务 Docker 专项测试

需要原始数据目录时：

```bash
SSB_V2_DATASET=/path/to/SpreadsheetBench-2/data/spreadsheetbench-v2 \
RUN_DOCKER_TESTS=1 .venv/bin/python -m pytest -q \
  tests/integration/test_spreadsheetbench_preparation_docker.py
```

## 8. 常用命令

```bash
# 环境一致性
uv lock --check && uv pip check

# 离线单任务 smoke（不需要 Docker/模型）
uv run --locked python scripts/run_agent.py --smoke

# 默认测试（Docker 测试跳过）
uv run --locked pytest -q

# 含真实 Docker 的完整测试
RUN_DOCKER_TESTS=1 uv run --locked pytest -q --junitxml=results/pytest.xml

# Harbor Docker smoke
uv run --locked python scripts/run_benchmark.py --smoke

# 数据集 dry-run：只发现任务和配置，不创建运行目录、不调用模型
uv run --locked python scripts/run_benchmark.py \
  --dataset datasets/mini-dataset --dry-run

# 小批量运行；默认 workers=1，个人电脑建议 1-2
uv run --locked python scripts/run_benchmark.py \
  --dataset datasets/mini-dataset \
  --agent-config configs/agents/mini_swe.yaml \
  --model-config configs/models/remote_deepseek.yaml \
  --workers 1

# 单题运行
uv run --locked python scripts/run_harbor_task.py --task datasets/mini-dataset/<task-dir>

# RSI 实验
uv run --locked python scripts/run_rsi_experiment.py \
  --dataset /path/to/generated-spreadsheetbench-tasks \
  --output results/my-rsi-run \
  --experiment-config configs/experiments/rsi_v2.yaml
```

说明：

- 并发默认是 1。服务器的 64 线程可以支持更高并发，但每个任务默认 2 CPU/4 GB，个人电脑请按实际内存和 Docker Desktop 配额调整。
- 真实模型运行受模型端点延迟和限流影响；先用 `--dry-run` 或 1 题验证配置。
- 结果目录默认在 `results/`，该目录已被 Git 忽略。

## 9. 个人电脑与服务器的主要差异

| 项目 | 服务器 | 个人电脑建议 |
|---|---|---|
| Python | uv 管理的 3.13.15；系统 Python 3.14.7 不使用 | 同样用 uv；不要改成 3.12 或系统 3.14 |
| Docker daemon | 本地 Docker 28.1.1，用户已在 docker 组 | 必须本地 daemon；不要配置远程 Docker |
| smoke 镜像 | 已有固定 ID 的 `python:3.12-slim` | 需 pull/save-load，并可能需要改 `baseline.yaml` |
| SpreadsheetBench 镜像 | 已有 3.05 GB 镜像 | 需按 6.4 构建；首次需网络 |
| 数据集 | 完整生成数据 + 原始数据 | 先只用 `mini-dataset`；完整数据按 7.1 生成 |
| GPU / 模型 | 8×3090 + 本地 vLLM | 无 GPU 就用远程配置；不要把 CUDA 当硬依赖 |
| 绝对路径 | 文档示例含 `/home/sujunhang/...` | 换成自己的路径；代码内部使用仓库相对路径 |
| Locale | `zh_CN.UTF-8` 有缺失警告 | 使用 `C.UTF-8` 或安装完整 locale |
| 磁盘 | 仓库 15 GB、Docker 237 GB | 预留 20 GB 以上；`results/` 会持续增长 |
| 网络 | 基础镜像走 daocloud 镜像；PyPI 默认源 | 按所在网络调整镜像/代理；首次安装和构建需联网 |
| Git 忽略项 | `.env`、`.venv`、`results/`、生成数据集、文档快照 | 不要把这些文件提交；尤其不要提交 `.env` |

关于绝对路径：

- 代码通过 `agent_research.common.paths.ROOT` 使用仓库相对路径，通常不需要改代码。
- `README.md`、`docs/data_preparation/spreadsheetbench_v2.md` 等文档中的 `/home/sujunhang/...` 是服务器示例，复制命令时替换。
- `src/agent_research/resources/spreadsheetbench_swe/provenance.json` 中的 `/home/sujunhang/...` 是历史来源记录，不要为了本地运行去改它。

## 10. 新机器自检清单

- [ ] `git submodule status` 显示 `a83fcae... third_party/mini-swe-agent (v2.4.6)`
- [ ] `uv sync --locked` 成功，`.venv/bin/python --version` 为 `3.13.15`
- [ ] `uv lock --check` 与 `uv pip check` 通过
- [ ] `uv run --locked python scripts/run_agent.py --smoke` 返回 `Submitted`
- [ ] `uv run --locked pytest -q` 通过（当前服务器快照的已知例外见第 11 节）
- [ ] 需要 Docker 时：`docker compose version` 正常，smoke 镜像可用，`run_benchmark.py --smoke` 返回 `passed: true`
- [ ] 需要完整评测时：任务镜像已构建、数据集已生成、模型端点 `curl .../v1/models` 可访问且支持 tool call
- [ ] `git status --short` 干净，`.env` 未被跟踪

## 11. 当前快照的已知问题

1. **默认测试有 1 个已知失败**：2026-12-04 在服务器运行 `uv run --locked pytest -q` 得到 **291 passed, 1 failed, 16 skipped**（约 167 秒）。失败项为 [tests/unit/test_bash_only_control.py](../tests/unit/test_bash_only_control.py) 中的 `test_native_bash_profile_shares_context_configuration_with_swe`：

   ```text
   assert 100 == 50
   ```

   原因是 [configs/agents/mini_swe.yaml](../configs/agents/mini_swe.yaml) 的 `step_limit: 100` 与 [configs/agents/spreadsheetbench_swe.yaml](../configs/agents/spreadsheetbench_swe.yaml) 的 `step_limit: 50` 不一致，而测试要求两者预算相同。这是仓库配置/测试的已知差异，不是 Python、Docker 或机器环境问题；个人电脑上会复现同样结果。
2. **本地模型端口未全部启动**：配置指向 8000/8001，但检查时只有 8002 的 Qwen3.5-4B 在服务；运行本地配置前先确认端口。
3. **smoke 镜像 ID 与机器绑定**：`configs/experiments/baseline.yaml` 固定的是服务器本地 image ID；新机器需按 6.3 处理。
4. **历史结果不可直接迁移**：`results/` 是服务器运行产物，未入库，且与模型、端点、日期相关；个人电脑应重新运行，不要用旧结果替代。
