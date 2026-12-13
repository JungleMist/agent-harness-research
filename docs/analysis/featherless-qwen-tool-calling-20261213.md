# Featherless Qwen 工具调用故障与 thinking 配置

实测日期为 2026-12-12，整理于 2026-12-13。范围为 Featherless 的 Qwen3.5-4B、9B、27B 和 Qwen3.8-27B，主实验使用本机 Harbor 0.25.0、Docker 和 CodeBuddy Code 2.109.3。

**复现关闭思考的基线时，同时发送 `enable_thinking=false` 和 `preserve_thinking=false`。** 两款 27B 在只发送一个开关时，HTTP 成功却没有返回可执行的工具调用。双 `false` 已在四款模型的 224 个组合上验证。开启并保留思考历史的双 `true` 仅做过两款 27B 的首轮回放，尚无多轮或全量成绩。

## 1. 选择实验条件

下表是最终 HTTP JSON 中的字段，适用于 `POST https://api.featherless.ai/v1/chat/completions`。例如关闭时，`chat_template_kwargs` 与 `model`、`messages`、`tools` 同级。通过仓库的 LiteLLM 路径传参时，该字段放在 `extra_body` 内。

| 条件 | HTTP 中的 `chat_template_kwargs` | 用途 |
|---|---|---|
| 显式关闭 | `{"enable_thinking":false,"preserve_thinking":false}` | 复现这次修复后的基线 |
| 显式开启并保留历史 | `{"enable_thinking":true,"preserve_thinking":true}` | 先验证目标模型的多轮调用与历史传递 |
| 端点默认 | 省略整个字段 | 单独标记为 default，不能作为显式开启的证据 |

`enable_thinking` 控制是否请求思考，`preserve_thinking` 控制模板如何处理既有推理历史。后者无法替客户端补回已经丢弃的内容。[Featherless 模板参数说明](https://featherless.ai/docs/chat-template-kwargs)介绍了 Qwen3.5 的相关设置及多轮回传要求。对 Qwen3.8 应以端点实测为准。双开和双关同时改变两个字段，比较它们只能估计整套设置的差异。

### 从仓库配置到请求体

[主项目参数解析](../../src/agent_research/common/llm.py)和[CodeBuddy 请求入口](../../src/agent_research/agents/codebuddy/session.py)目前有以下行为。

| 模型 YAML 写法 | 主项目未经修复时的结果 |
|---|---|
| 两个开关都省略，或仅写 `thinking: null`、`thinking: true` | 不发送模板参数，由端点决定 |
| 仅写 `thinking: false` 或 `enable_thinking: false` | 只发送 `enable_thinking=false` |
| 仅写 `enable_thinking: true` | 只发送 `enable_thinking=true` |
| 直接写 `preserve_thinking` 或 `chat_template_kwargs` | 模型字段校验不接受 |

**以前的修复在隔离副本中。** 当时的 `offdrop.patch` 只改了 `thinking: false` 分支。复制模型 YAML、改用 `enable_thinking: false` 或把原值改成 `thinking: true`，都无法在主项目里得到所需的双参数请求。

后续若沿用当前 CodeBuddy 入口，可在独立实验副本的 `Session.__init__` 里，构造完 `kwargs` 后、初始化 `ChatTransport` 前加入以下映射。它展示如何把改动限制到指定端点和模型，不会替其他端点选择参数。此示例未合入主项目。

```python
tested_models = {
    "openai/Qwen/Qwen3.5-4B", "openai/Qwen/Qwen3.5-9B",
    "openai/Qwen/Qwen3.5-27B", "openai/Qwen/Qwen3.8-27B",
}
if (model.get("base_url") or "").rstrip("/") == "https://api.featherless.ai/v1" and self.model in tested_models:
    template = kwargs.get("extra_body", {}).get("chat_template_kwargs", {})
    if "enable_thinking" in template:
        template["preserve_thinking"] = template["enable_thinking"]
```

应用这个映射后，显式开启只写 `model.enable_thinking: true`，显式关闭只写 `model.enable_thinking: false`，默认则省略两个开关。这里的点号表示 YAML 层级。不要同时填 `thinking` 和 `enable_thinking`。这个例子只覆盖 CodeBuddy 共用该 transport 的请求。其他 harness、RSI coach、observer、GEPA reflector 和 SkillOpt 等调用要分别检查实际模型、端点和请求体。不要把此映射全局套用到其他模型。

## 2. 故障现象与定位

要求模型调用 Bash 写出指定文件时，故障响应常见 `HTTP 200`、`finish_reason=stop`、`message.tool_calls` 为空。Qwen3.8-27B 常把类似 `<tool_call>` 的内容写进正文，Qwen3.5-27B 常输出调用说明。没有结构化调用时，CodeBuddy 可以正常结束并记录 `Submitted`，但容器里没有产生文件。不要把正文解析成命令执行。

用同一份 CodeBuddy 首轮消息和六个工具定义，绕过 CodeBuddy 和 LiteLLM 直接回放。固定 temperature=0、top_p=1、max_tokens=4000。每格为返回结构化 Bash 调用的响应数 / HTTP 成功响应数。

| 模板参数 | Qwen3.5-27B | Qwen3.8-27B |
|---|---:|---:|
| 仅 `enable_thinking=false` | 0/3 | 0/3 |
| 仅 `enable_thinking=true` | 0/2 | 0/2 |
| 省略整个字段 | 3/3 | 3/3 |
| 空对象 | 1/1 | 1/1 |
| `false, false` | 1/1 | 1/1 |
| `false, true` | 1/1 | 1/1 |
| `true, true` | 1/1 | 1/1 |

参数顺序为 `enable_thinking`、`preserve_thinking`。双 `true` 的两次响应均有推理字段和结构化 Bash 调用。原单字段关闭条件下，切换流式、精简提示与工具、设置 `tool_choice=required` 或指定 Bash 均未恢复调用。重复请求可能共享缓存，不宜将小样本比例外推为服务故障率。

诊断中，经 CodeBuddy 的 39 次成功响应在 HTTP 层与 LiteLLM 解析后的结束原因、正文哈希及工具调用一致。直接回放也复现故障，支持问题已发生在客户端解析之前。服务端路由、模板渲染和工具解析器的内部行为仍无法确定。另有 4 次 HTTP 429 重试成功，应与上述 HTTP 200 但缺少调用的现象分开统计。

## 3. 修复后的实际表现

InstructExcel expanded 共 56 题，来自 32 个输入工作簿。每款模型每题运行一次，启用 `context_management`，保留六个原生工具。输入预算 22,000，输出上限 4,000，每题最多 100 次模型调用。旧配置只发 `enable_thinking=false`，新配置发双 `false`。

| 模型 | 至少执行一次工具的题数 | 交付工作簿 | 严格通过 | 新通过率 |
|---|---:|---:|---:|---:|
| Qwen3.5-4B | 46 → 56 | 29 → 51 | 1 → 7 | 12.50% |
| Qwen3.5-9B | 44 → 56 | 39 → 56 | 11 → 14 | 25.00% |
| Qwen3.5-27B | 0 → 56 | 0 → 56 | 0 → 23 | 41.07% |
| Qwen3.8-27B | 1 → 56 | 0 → 56 | 0 → 43 | 76.79% |

224 个组合均有评分。核对了 1,498 次成功请求的双参数和 219 份交付文件。5 次缺失均来自 4B，其中两题耗尽 100 次调用。79 份工作簿两项局部指标满分却未严格通过，其中 72 份的目标格字体有差异。因此必须分别报告调用、执行、交付与严格评分。本次全量推理的 `usage.cost` 合计约 2.67 美元，未核对账单。mini-dataset 未用双参数重测。

### 4B 和 9B 的证据边界

- 旧配置下 4B 有 10 题、9B 有 12 题完全没有执行工具。另有 16 题和 5 题已经执行过工具，末轮却只在正文中给出完整 XML 调用，均未交卷。新配置下两类现象均降为零。
- 新增通过的 9 题中，3 题原先完全没有执行工具，4 题原先以 XML 调用文本结束，2 题原先已经交卷但编辑错误。不能把 9 题的提升全部归因于接口修复。
- 首轮输入在旧轨迹中呈现明显分组。API 报告 11,407–11,480 tokens 的 89 次首轮都返回了结构化调用，12,495–12,555 tokens 的 23 次首轮均未返回。其中 1 题后续仍执行了工具。这个事后分组可用于排查，不能当作识别错误的固定阈值。
- 两款小模型在最小天气探针中，单字段关闭和双字段关闭都成功。112 个前后配对中，任务和工作簿相同，但首轮消息哈希无一相同。历史适配器补跑、服务时间和并发也有差异。现有证据支持间歇性调用异常，尚未证明与两款 27B 的服务端机制相同。要确认因果关系，应对同一模型、同一份脱敏请求交错重复回放，仅改变模板字段。

## 4. 后续实验的验证步骤

1. **核对配置和预算。** 在实际子进程检查生效的模型、端点、模板字段、工具名和输出上限。记录代码版本及隔离改动。开启历史保留时，把回传内容计入上下文预算，保持 `context_management` 启用。上下文超限先修复再重跑。
2. **先做无副作用的直接请求。** 在已获推理授权的实验中，用下方请求体测试目标模型。只检查返回的函数名和参数，无需执行天气查询。更换模式时仅改模板参数，其他字段保持一致。判断依据见 [Featherless 工具调用格式](https://featherless.ai/docs/tool-calling)。
3. **再验证真实多轮路径。** 使用正式 harness 在 Harbor 容器中完成一次指定文件写入、读取与校验。核对 `message.tool_calls`、工具执行事件、匹配的 `tool_call_id`、下一轮请求和最终文件。显式开启时确认端点返回的推理字段以及下一轮是否按模板要求回传，例如 `reasoning_content`。仅记录字段是否存在和长度，避免保存原文、授权头和密钥。若历史传递未验证，报告中只写“已请求开启”。
4. **异常时定位层级。** 对要求调用的回合比较脱敏 HTTP 响应与 SDK 解析结果。原响应无调用时检查模型、模板和端点；原响应有调用而执行事件缺失时检查 SDK、适配器和执行器。正常收尾及无工具摘要允许没有调用。CodeBuddy 紧急压缩时的 `KeyError: 'tools'` 属于另一类适配器错误。
5. **确认后再扩大规模。** 预检异常时保留原始尝试，分开记录修复与补跑。正常评分的错题不得因低分选择性重跑。比较其他优化时，同一对照组与处理组保持相同的 thinking 设置、任务集合与预算。

### 最小请求体

```json
{
  "model": "Qwen/Qwen3.8-27B",
  "messages": [{"role": "user", "content": "What's the weather like in San Francisco?"}],
  "tools": [{
    "type": "function",
    "function": {
      "name": "get_current_weather",
      "description": "Get the current weather in a given location",
      "parameters": {
        "type": "object",
        "properties": {"location": {"type": "string", "description": "City and state"}},
        "required": ["location"]
      }
    }
  }],
  "temperature": 0,
  "top_p": 1,
  "max_tokens": 4000,
  "chat_template_kwargs": {"enable_thinking": false, "preserve_thinking": false}
}
```

## 5. 本地证据索引

以下路径相对仓库根目录。`results/` 由 Git 忽略，其他机器需要相应归档才能回查。对外复现只需上方合成请求体。

| 内容 | 目录 | 关键文件 |
|---|---|---|
| 原 4B、9B | `results/codebuddy-featherless-20261212-1925/` | `tasks.csv`、`attempts.csv` |
| 原 3.5-27B | `results/codebuddy-featherless-27b-20261212-2024/` | `tasks.csv` |
| 原 3.8-27B | `results/codebuddy-featherless-qwen38-27b-20261212-2104/` | `tasks.csv`、`response_formats.csv` |
| 直接回放与容器探针 | `results/featherless-tool-diagnosis-20261212-2116/` | `probes.csv`、`summary.json`、`repro/`、`offdrop.patch` |
| 双 false 全量运行 | `results/codebuddy-ie-featherless-fixed-20261212-2131/` | `report.md`、`wire_audit.json`、`tasks.csv`、`verification.json` |
| 小模型逐题配对 | `results/codebuddy-ie-small-model-pairs-20261213-0915/` | `pairs.py`、`pairs.csv` |
