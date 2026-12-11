# CodeBuddy Code 2.109.3 接入验证

2026-12-11。已注册为 `codebuddy` harness（`ResearchCodeBuddyAgent`），采用原生并行执行 + `after_released_batch` 超时停止策略。CodeBuddy 一条模型响应可以派发多个 Bash，原生并发执行时后续命令可能先于前三次超时完成并修改 verifier 将读取的工作区；工作台按模型声明顺序累计 Bash 超时，并在整批工具返回后、下一次模型请求前停止（`after_released_batch`）。

## 实测能力

| 能力 | 实测范围 | 结果 |
| --- | --- | --- |
| 自定义模型路由 | 无外网 Docker，虚拟 key，独立 HOME，显式模型，工具限定为 Bash | 正常任务两次请求均到容器回环地址的 OpenAI chat completions 路径；未覆盖完整工具集、辅助模型及子代理。 |
| 原生执行和关联 | 一个响应请求写文件，下一次请求读取工具结果 | 文件内容为 `verified`。响应的 `tool_use.id`、结果的 `tool_use_id` 和下一次请求的 `tool_call_id` 一致。 |
| 终止原因 | 正常结束、一个模型回合上限 | 正常结束有 `result.success`；达到回合上限时进程退出码仍为 0，结构化结果包含 `error_during_execution` 和 `Max turns (1) exceeded`。 |
| 单命令时限 | Bash 默认和最高时限均为 250 ms；命令先等待 2 s，再写文件 | 超时调用的写入未发生，记录 `interrupted=true`。主动给 shell 发送 SIGTERM 的对照为 `interrupted=false`。两者均可出现 `signal=SIGTERM`。 |
| 连续三次超时 | 单一模型响应依次声明三个超时命令和第四个写文件命令 | 自然运行产生写入并以 success 结束。实时读取 stdout，在第三条中断结果抵达时检查，第四个命令已写入文件；当时只收到一次模型请求。 |
| 原生工具钩子 | 为 Bash 注册同步 PreToolUse、PostToolUse、PostToolUseFailure，记录顺序 | 四次前置钩子均先被调用。第四个成功写入的后置钩子先于三个超时后置钩子完成。 |
| 工作台运行与优化 | Harbor Job、verifier、批量入口、RSI、GEPA、SkillOpt、真实模型 | 已通过 `codebuddy` harness（`ResearchCodeBuddyAgent`）接入 registry；Harbor Docker 验证使用真实任务镜像和脚本化端点，全量批量/真实模型实验按配置执行。 |

实测输出使用白名单保留字段，省略主机路径、请求头、CLI 自带系统提示和会话标识。每个场景有完整的已采集请求摘要和工具输入/结果。正常案例聚合的 CLI `num_turns` 为 4，模型请求为 2，实际工具执行为 1，应分别计数。[六组实测夹具](../../tests/fixtures/codebuddy/2.109.3/) · [全局执行策略](../../src/agent_research/common/execution.py)

## 获取固定版本与复现

从官方 npm 分发包解压到项目缓存即可启动，此次测试未执行 npm 全局安装。CLI 的版本快路径和容器内实际会话均使用该包；Harbor 容器初始化默认依次查找 `.cache/codebuddy-2.109.3/codebuddy.tgz` 与 `.cache/codebuddy-code-2.109.3.tgz`（也可通过环境变量 `CODEBUDDY_ARCHIVE` 和 `CODEBUDDY_LINUX_NODE` 覆盖）。Mac 本地基础检查使用 Darwin arm64、Node v24.17.0；入库夹具均取自 Linux arm64、Node v22.16.0。任务镜像为 `spreadsheetbench-v2-harbor:env-63dc7cb9cbb5b1eb`，本机 ID 为 `sha256:36357318acfb87b8450c01deab7aee91b7cf7bd01767bd8a227898b0733775f3`。

从仓库根目录执行，以下 Node 包适用于 Linux arm64 容器。

```bash
runtime="$PWD/.cache/codebuddy-2.109.3"
mkdir -p "$runtime" "$PWD/.cache/codebuddy-linux-proof"
curl -fL https://registry.npmjs.org/@tencent-ai/codebuddy-code/-/codebuddy-code-2.109.3.tgz -o "$runtime/codebuddy.tgz"
echo "f7495519d831df6292121c5d1b9256c60350256e7aef605a379dfb08953004b4  $runtime/codebuddy.tgz" | shasum -a 256 -c - &&
  tar -xzf "$runtime/codebuddy.tgz" -C "$runtime"
curl -fL https://nodejs.org/dist/v22.16.0/node-v22.16.0-linux-arm64.tar.xz -o "$runtime/node.tar.xz"
echo "eab80cb88f8fda1e65f5e8d0420c9809bdb320b03fd34976ab7161b6e703b910  $runtime/node.tar.xz" | shasum -a 256 -c - &&
  tar -xJf "$runtime/node.tar.xz" -C "$runtime" node-v22.16.0-linux-arm64/bin/node
docker run --rm --network none \
  -v "$runtime:/runtime:ro" -v "$PWD/tests/integration/codebuddy:/test:ro" \
  -v "$PWD/.cache/codebuddy-linux-proof:/proof" \
  -e PATH=/runtime/node-v22.16.0-linux-arm64/bin:/usr/local/bin:/usr/bin:/bin \
  --entrypoint python3 spreadsheetbench-v2-harbor:env-63dc7cb9cbb5b1eb \
  /test/qualify.py --cli /runtime/package/bin/codebuddy --output /proof/reproduction
```

选择新的输出目录以保留每次尝试。若第三次超时可被宿主观察时第四个写入已发生，脚本保存证据并退出 1。时序存在运行间差异，即使单次未观察到额外写入也不足以判定兼容。[验证脚本](../../tests/integration/codebuddy/qualify.py)

## 接入决策

已决定接受 `after_released_batch` 策略：保留 CodeBuddy 原生单响应并发工具执行，由宿主端 `BatchLedger` 按模型声明顺序统计连续 Bash 超时；一旦连续超时达到 3 次，在该批工具全部结算后、下一次模型请求前终止运行并置为 `TimeExceeded`（见 `src/agent_research/agents/codebuddy/events.py` 中的 `PARALLEL_POLICY` 与 `src/agent_research/agents/codebuddy/manifest.py` 中的 `MANIFEST.limits`）。该行为作为 `codebuddy` harness 的固定基础语义，在所有处理组与对照组之间保持一致。
