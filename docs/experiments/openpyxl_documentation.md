# Harbor setup 阶段注入开发文档

文档是否注入由 `--environment-config` 选择的文件控制，不属于 agent extension。
普通 Harbor 字段仍原样交给 Harbor；新增的顶层 `setup` 是本项目配置，
由 `harbor_environment.job_config()` 单独传给公共 `ResearchHarborAgent`。
这不是 Harbor 原生 JobConfig 字段，不能直接传给 Harbor CLI。

## 配置

复制 `configs/environments/harbor_docker_openpyxl_docs.example.yaml` 到新文件，
填写服务器上已有的真实文档目录，并设置相应入口文件：

```yaml
environment:
  type: docker
  delete: true
artifacts:
  - source: /mnt/spreadsheet_output
    destination: workbooks
setup:
  documentation:
    enabled: true
    source: /absolute/path/to/openpyxl-docs
    target: /opt/agent-docs/openpyxl
    entrypoint: index.md
```

`source` 可以是绝对路径，或相对于该 environment YAML 所在目录的路径。
`entrypoint` 是 source 内的相对文件名，可以改为 `index.html`、`index.rst` 等。
开启时检查源目录及入口；错误的配置、缺失文档、上传失败、入口不可读会使配置加载或
setup 明确失败，不会悄悄作为“有文档”运行。源目录只允许普通文件和目录，不跟随符号链接。
`target` 必须是绝对非根目录，且容器中不能预先存在，避免合并进镜像自带资料。

不写 `setup` 或设置 `setup.documentation.enabled: false` 都关闭注入；关闭时不要求源目录存在。
不下载文档、不安装 Python 包、不修改任务数据、镜像、Compose 或依赖。
文档内容由调用方提供。建议使用与任务容器内 openpyxl 版本匹配的官方完整离线文档，
保留许可及来源，避免随任务选择提示。测试使用的短文本仅是工程夹具，不是正式文档。

## 执行和批量行为

```bash
.venv/bin/python scripts/run_benchmark.py \
  --dataset datasets/spreadsheetbench-v2 \
  --agent-config configs/agents/mini_swe.yaml \
  --environment-config configs/environments/my_openpyxl_docs.yaml \
  --workers 4 --output results/openpyxl-docs-treatment
```

数据集批量入口目前要求 `n_attempts: 1`，重复试验请分次运行。

同样适用于单题、shell 批量入口、Harbor smoke 及 mini/micro。
本地 `run_agent.py` 不受影响。对照组选择原来的 `harbor_docker.yaml`，其余条件相同。
示例 profile 含待替换的 source，不能未经修改直接运行。

Python 数据集入口初始化时将文档复制到 `config_snapshot/documentation/`，
环境快照指向这个副本，各子任务和重试通过 Harbor setup 上传此副本。
因此启动批量运行后修改原文档目录不会影响后续子任务。该复制是快照，不是运行锁；
运行期间仍应避免主动改写输出快照。原有 shell 批量入口保持逐题加载配置的行为，
需要整批一致的资料时优先使用 Python 数据集入口。

在公共 agent 的 `setup()` 中，先检查 `/workspace`，再经 Harbor 的 `upload_dir()`
复制文档并确认入口可读。完成后才向选中提示词的 `system_template` 追加文档目录、入口及
可通过 bash 阅读搜索的简短提示，不要求另选 prompt profile。该提示进入真实原生轨迹，
也适用于自定义 prompt；原 profile 文件不改写。路径中的 Jinja 字符按字面呈现。
关闭时不上传、不新增提示、不触碰目标目录。

文档上传不计入 agent 的行动次数；agent 后续查阅照常消耗行动、时间及 token。
Harbor 负责 setup 超时；可使用原生 `agent_setup_timeout_multiplier` 调整。
每个成功 setup 写入 `agent/documentation_setup.json`，记录文件 SHA256、源和目标、入口、
setup 耗时；完成后的 Harbor context metadata 也记录这些信息。
哈希仅用于溯源，不做运行漂移拒绝。上传后的文件不保证对容器 root 只读。

## 验证

```bash
.venv/bin/pytest -q tests/unit/test_documentation_setup.py tests/unit/test_harbor_environment.py
RUN_DOCKER_TESTS=1 .venv/bin/pytest -q tests/integration/test_documentation_setup_docker.py
```

Docker 验证使用脚本模型，覆盖 mini/micro × 启用/关闭、实际文件内容、系统提示词及 setup 记录；
不代表真实模型任务表现。


## 已准备的官方 openpyxl 3.1.5 文档

任务共享镜像中的实际 openpyxl 版本已用临时无网络容器核对为 3.1.5。
正式配置为 `configs/environments/harbor_docker_openpyxl_docs.yaml`：
source 相对指向 `resources/documentation/openpyxl-3.1.5`，入口 `index.md`。
原来的默认环境配置保持关闭，无需修改 agent 或 prompt profile。

下载准备（仅运行一次，不在每个 trial 中联网）：

```bash
.venv/bin/python scripts/prepare_openpyxl_docs.py \
  --output-dir resources/documentation/openpyxl-3.1.5
```

脚本从 https://openpyxl.pages.heptapod.net/openpyxl/ 下载官方 searchindex 列出的全部页面，
每页核对声明版本为 3.1.5。保存原始 HTML 和主体内容纯文本，后者便于 cat/sed/grep 阅读，
保留示例代码缩进、排除全站导航。外部 CSS/JS/图片和另行链接的模块源码页面不镜像，
因此 HTML 是原始存档，不承诺完整浏览器呈现。`index.md` 是生成的导航，不伪装官方原文。
许可证来自校验 SHA256 的官方 PyPI 3.1.5 源码包。
provenance.json 记录下载时间、来源、范围、逐页和逐文件哈希及文本转换方式。

文档是一次下载的网页快照；官方站点本身可更新，重新下载不保证相同字节，
所以应保留原始快照和 provenance。下载输出目录存在时拒绝覆盖。
下载资源已加入 Git 忽略列表，脚本、正式 profile 和使用说明纳入源码。
换机器需重新准备，或连同 provenance 一起复制已有快照。

```bash
.venv/bin/python scripts/run_benchmark.py \
  --dataset datasets/spreadsheetbench-v2 \
  --agent-config configs/agents/mini_swe.yaml \
  --environment-config configs/environments/harbor_docker_openpyxl_docs.yaml \
  --workers 4 --output results/openpyxl-docs-treatment
```


正式文档验证证据位于 `results/openpyxl-docs-setup-validation/`：全部下载文件哈希校验、
真实 Docker 容器中的入口/教程/API/许可证哈希检查、脚本模型 smoke 与全数据集 dry-run 均通过。
