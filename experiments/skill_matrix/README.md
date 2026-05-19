# Claude Code Next-Action SFT

把真实 Claude Code 会话转换成 OpenAI-compatible next-action SFT 训练数据。

> Claude Code trace in, next-action training data out.

## 产品边界

解决一个问题：

```text
把 Claude Code session trace 转成可训练的 next-action SFT JSONL。
```

- 输入只支持 Claude Code 本地 JSONL session trace
- 输出主产物只定义为 `next_action_openai_tools.jsonl`
- 训练目标只覆盖下一步 assistant action，不覆盖环境返回
- 质量目标是"格式有效、轨迹忠实、上下文自包含、隐私安全"
- 最终导出的 `tool` / `args` / `result` 来自原始 trace；LLM 只负责清洗任务描述、步骤理由和最终总结

## 训练目标

```text
conversation state -> next assistant action
```

下一步 assistant action 只有两种：

- Claude Code 工具调用，用 OpenAI-compatible `assistant.tool_calls` 表示
- 最终回复，用普通 assistant `content` 表示

这和 agent 推理时的运行方式一致：

```text
当前对话 -> 模型预测下一步 -> runtime 执行工具 -> 追加 tool result -> 继续预测
```

## 一条 Trace 如何变成多条样本

JSONL 的每一行都是一条独立训练样本。训练时样本之间没有依赖关系。

但每条样本内部的 `messages` 可以包含历史对话。这个设计是必要的：后续工具决策通常必须看到前面的工具返回结果。

例如一条 Claude Code trace 有 3 次工具调用：

```text
user request
assistant tool call 1
tool result 1
assistant tool call 2
tool result 2
assistant tool call 3
tool result 3
assistant final response
```

导出器会生成 4 条独立训练样本：

```text
record 1: system + user -> assistant tool call 1
record 2: system + user + call/result 1 -> assistant tool call 2
record 3: system + user + call/result 1-2 -> assistant tool call 3
record 4: system + user + call/result 1-3 -> assistant final response
```

每条样本的训练目标始终是该行里的最后一条 assistant 消息。

## 输出数据集

推荐训练产物是：

```text
next_action_openai_tools.jsonl
```

每一行有三个顶层字段：

| 字段 | 是否用于训练 | 含义 |
|---|---:|---|
| `messages` | 是 | 对话前缀 + 当前要训练的 assistant action |
| `tools` | 是，取决于训练框架/chat template | 31 个 Claude Code 内置工具的 per-tool function schema；若 trace 用到 `mcp__*` 工具，导出时会动态追加占位 schema（`additionalProperties: true`） |
| `metadata` | 否 | 筛选、审计、调试和溯源信息 |

#### metadata 字段表

| 字段 | 来源 | 用途 |
|---|---|---|
| `source` | 固定 `"claude_code"` | 数据来源标记 |
| `format` | 固定 `"openai_tools"` | 输出格式标记 |
| `target_type` | `"tool_call"` \| `"final_response"` | 当前样本训练目标类型 |
| `tool` | 步骤工具名（final_response 为 `""`） | 按工具切片统计/筛选 |
| `step_index` | 当前决策点在 trace 中的位置 | 区分首步 vs 后续步 |
| `num_prior_tool_results` | 上下文里已有的工具返回数 | 等于 `step_index` |
| `num_tool_turns` | 整条 trace 的工具调用总数 | trace 复杂度 |
| `avg_score` | 4 维评分均值 | 质量分桶 |
| `faithfulness_score` / `standalone_score` / `reasoning_quality_score` / `training_utility_score` | LLMJudge 各维度 0-4 | 维度级筛选 |
| `hard_rules_passed` | 轨迹 + 隐私校验是否都通过 | 硬筛 |
| `dangerous_command` / `dangerous_command_reason` | 是否命中危险命令 + 原因 | 安全审计 |
| `step_reasoning` | 蒸馏产出的本步 reasoning | 审计；**不进入训练 loss** |
| `session_file` / `project` | 源 session 文件名 + 项目目录 | 溯源 |
| `num_truncated_results` / `max_result_original_chars` | trace 中被截断的 result 数与最长 result 原始字符数 | 评估上下文丢失程度 |

### 工具调用样本示例

```json
{
  "messages": [
    {"role": "system", "content": "You are Claude Code, an AI coding assistant..."},
    {"role": "user", "content": "Find all TODO comments in the Python files."},
    {
      "role": "assistant",
      "content": "",
      "tool_calls": [
        {
          "id": "call_0",
          "type": "function",
          "function": {
            "name": "Grep",
            "arguments": "{\"pattern\": \"TODO\", \"path\": \".\"}"
          }
        }
      ]
    }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "Grep",
        "description": "Claude Code Grep tool.",
        "parameters": {
          "type": "object",
          "properties": {
            "pattern": {"type": "string"},
            "path": {"type": "string"}
          },
          "required": ["pattern"]
        }
      }
    }
  ],
  "metadata": {
    "source": "claude_code",
    "format": "openai_tools",
    "target_type": "tool_call",
    "tool": "Grep",
    "step_index": 0,
    "num_prior_tool_results": 0,
    "num_tool_turns": 1,
    "avg_score": 3.5,
    "hard_rules_passed": true
  }
}
```

### 后续步骤样本形态

后续工具决策会包含更早的工具调用和工具返回：

```json
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {
      "role": "assistant",
      "content": "",
      "tool_calls": [
        {
          "id": "call_0",
          "type": "function",
          "function": {"name": "Grep", "arguments": "{\"pattern\": \"TODO\"}"}
        }
      ]
    },
    {"role": "tool", "tool_call_id": "call_0", "content": "src/main.py:42: # TODO"},
    {
      "role": "assistant",
      "content": "",
      "tool_calls": [
        {
          "id": "call_1",
          "type": "function",
          "function": {"name": "Read", "arguments": "{\"file_path\": \"src/main.py\"}"}
        }
      ]
    }
  ],
  "tools": ["..."],
  "metadata": {"target_type": "tool_call", "step_index": 1}
}
```

## 训练时如何使用

训练时使用 `messages` 和 `tools`。训练框架需要支持 OpenAI-compatible tool calls，或者能把它们映射到目标模型自己的 chat template。

### 质量过滤

`export_sft.py` 支持多层过滤，按顺序应用（前 3 层在 trace 级，后 2 层在 record 级）：

| 过滤层 | 参数 | 默认值 | 说明 |
|---|---|---|---|
| 硬规则 | — | — | `hard_rules_passed=True`（轨迹校验 + 隐私校验） |
| faithfulness 硬门槛 | `--min-faithfulness` | 3 | 工具顺序错乱的样本单独拦截，不参与均值摊薄 |
| 均值软门槛 | `--min-score` | 3.0 | 4 个评分维度的算术均值 |
| 跨批次去重 | — | 默认启用 | 按 `session_file + human_text` 去重，保留 `avg_score` 最高的版本 |
| 危险命令 | `--include-dangerous-command` | 默认跳过 | 跳过递归强制删除、`git reset --hard` 等高风险 shell action |
| token 长度 | `--max-tokens` | 无限制 | 丢弃超过此 token 数的样本（粗估：4 chars/token） |

faithfulness 独立门槛的原因：faithfulness=0（工具顺序错乱）的样本即使其他维度高，均值仍可能达标，但这类样本对训练有害。

### 推荐 loss 策略

```text
system/user/tool/历史 assistant turn: mask 掉
最后一条 assistant turn: 计算 loss
```

最后一条 assistant turn 可能是：

- `assistant.tool_calls`：训练模型选择工具并生成参数；`content` 为空字符串，loss 只落在 tool_calls 上
- `assistant.content`：训练模型给出最终回复（`target_type: final_response`）

蒸馏生成的 per-step reasoning 保存在 `metadata.step_reasoning`，供审计使用，不进入训练 loss。

不要训练模型生成 `tool` role 消息。`tool` role 是环境观察，不是模型输出。

### 推理闭环

```text
1. 把 messages + tools 传给模型
2. 解析 assistant.tool_calls
3. 执行对应 Claude Code 工具
4. 用相同 tool_call_id 追加 role=tool 的工具返回
5. 重复，直到模型输出最终 assistant response
```

## 和官方 Recipe 的区别

本实验参考了：

```text
docs/assets/recipes/trace_ingestion/agent_rollout_distillation.py
```

| | 官方 recipe | 本实验 |
|---|---|---|
| 输入 | agent rollout traces | Claude Code session traces |
| 输出 | instruction + plain text response | OpenAI-compatible next-action records |
| 一条 trace 变成 | 通常一条 SFT 样本 | 多条决策点样本 |
| 训练目标 | 回答用户 | 预测下一次工具调用或最终回复 |
| 工具调用 | 作为蒸馏依据 | 作为主要训练目标 |

```text
官方 recipe: trace -> good answer
本实验:     trace -> next action
```

## 流程

```text
extract_traces.py
  Claude Code JSONL sessions
      -> chunks.parquet

distill_traces.py
  chunks.parquet
      -> DataDesigner LLMStructured distilled_trajectory
      -> LLMJudge quality scores
      -> local trajectory/privacy validation
      -> dataset.jsonl / dataset.parquet
      -> next_action_openai_tools.jsonl

export_sft.py
  existing DataDesigner output
      -> next_action_openai_tools.jsonl
```

### distill_traces.py 详细流程

`main()` 调用 DataDesigner 之前先做两层预过滤：

1. **空结果过滤**：丢弃 `empty_result_ratio > --max-empty-ratio`（默认 0.5）的 chunk
2. **步数梯度降权**（`_downsample_short`）：1 步保留 10%，2 步 20%，3 步 30%，4 步 40%，≥5 步全保留，避免大量单步 trace 主导训练数据

之后由 `build_config` 声明 DataDesigner 列，依赖顺序自动推导，按序执行：

| 步骤 | 列名 | 类型 | 作用 |
|---|---|---|---|
| 1 | `distilled_trajectory` | LLMStructured | chunk → 结构化轨迹（task / plan / steps / conclusion） |
| 2 | `quality` | LLMJudge | 独立模型对蒸馏结果打 4 个维度分，避免自评偏差 |
| 3 | `trajectory_validation` | Validation | 程序化：step count、工具名顺序、必填 args 校验 |
| 4 | `*_score` | Expression | 从 quality 展平出 4 个独立评分列 |
| 5 | `sft_instruction` | Expression | 展平 task_description，方便人工浏览 |
| 6 | `privacy_validation` | Validation | 程序化：检查 `<USER>` / `<REDACTED>` 是否残留 |
| 7 | `hard_rules_passed` | Expression | trajectory_valid AND privacy_valid |
| 8 | `recommended_for_sft` | Expression | hard_rules AND 三个分维度 ≥ 3 |
| 9 | `avg_score` | Expression | 四维均值 |

跑完后内联调用 `export_sft.export()` 和 `export_sft.generate_badcase_report()`，一次命令产出 `dataset.jsonl`、`dataset.csv`、`next_action_openai_tools.jsonl`、`badcase_summary.json`、`badcase_examples.csv` 全部产物。

### export_sft.py 详细流程

`export()` 四步：

1. **过滤**：`hard_rules_passed` → `faithfulness_score >= min_faithfulness`（独立硬门槛，防止工具顺序错乱的样本靠均值蒙混过关）→ `avg_score >= min_score`
2. **跨批次去重**：按 `session_file + human_text` 去重，保留评分最高的版本。同一条 session 任务被多次蒸馏时自动清理重复，避免训练集污染。
3. **展开**：一条 trace → N+1 条记录。逐步累积历史对话，每次把当前决策点的 tool_call 追加到末尾作为训练目标，最后加一条 `final_response`。**`tool/args/result` 来自原始 `exchanges_json`，只有 `reasoning` 来自蒸馏结果**，两者在导出时合并。
4. **逐条过滤**：危险命令（`rm -rf`、`git reset --hard` 等）默认跳过，可用 `--include-dangerous-command` 导出；超长样本可用 `--max-tokens` 截断。

### chunks.parquet 列

| 列 | 含义 |
|---|---|
| `human_text` | 用户问题（已脱敏） |
| `exchanges_json` | 工具调用序列 JSON 字符串，每项含 reasoning / tool / args / result，result 截断到 800 字符 |
| `final_text` | assistant 最终回复（已脱敏） |
| `num_tools` | 工具调用次数 |
| `empty_result_ratio` | 空/无信息 tool result 占该 trace 工具调用总数的比例，用于过滤调试噪声 trace |
| `num_truncated_results` | 被截断的 tool result 数量 |
| `max_result_original_chars` | 该 trace 中最长 tool result 的原始字符数 |
| `session_file` | 来源 session 文件名 |
| `project` | 来源项目目录名 |

### dataset.jsonl 列

除以下蒸馏新增列外，**所有种子列（`human_text`、`exchanges_json`、`final_text`、`num_tools`、`session_file`、`project`、`empty_result_ratio`、`num_truncated_results`、`max_result_original_chars`）会原样透传**，方便溯源和二次筛选。

| 列 | 含义 |
|---|---|
| `distilled_trajectory` | 清洗后的任务、计划、工具步骤和结论 |
| `quality` | LLM judge 输出，含四维 reasoning + score |
| `trajectory_validation` | 程序化工具/schema 校验（is_valid / error_count / error_messages） |
| `privacy_validation` | 程序化隐私泄漏检查（is_valid / error_count / error_messages） |
| `faithfulness_score` | 蒸馏叙述是否忠实解释原始 trace 的任务、工具顺序和结论（0-4） |
| `standalone_score` | 任务描述是否自包含（0-4） |
| `reasoning_quality_score` | 步骤理由是否有训练价值（0-4） |
| `training_utility_score` | 轨迹是否值得用于训练（0-4） |
| `sft_instruction` | distilled_trajectory.task_description 的展平，方便人工浏览 |
| `avg_score` | 四个评分维度的算术均值 |
| `hard_rules_passed` | 轨迹校验和隐私校验是否都通过 |
| `recommended_for_sft` | hard_rules_passed 且 faithfulness / standalone / training_utility 均 ≥ 3 |

## 预处理

`extract_traces.py` 默认读取 `~/.claude/projects` 下的 Claude Code JSONL 会话。

### 处理流程

```text
~/.claude/projects/**/*.jsonl
    │
    ├─ parse_session()
    │   状态机逐行扫描：遇到真实 user 请求开一个新 Segment，
    │   向后收集 assistant reasoning + tool_use，
    │   配对对应的 tool_result，直到下一个真实请求出现为止。
    │   过滤掉用户拒绝的工具调用和后台调度消息。
    │
    ├─ _collect_segments()
    │   遍历所有 .jsonl，跳过 subagents/（默认），
    │   过滤工具调用数不足 --min-tools 或
    │   空结果比例超过 --max-empty-ratio 的 segment。
    │
    └─ extract_chunks()
        每个 Segment → 一行：
        exchanges_json 是工具调用序列 JSON 字符串，result 截断到 800 字符，
        整体过 desensitize + clean_result，附上质量信号列。
        写成 output/chunks/chunks.parquet。
```

每个 chunk 表示一次用户任务：

```text
human_text      用户请求
exchanges       N 次工具调用：reasoning + tool + args + result
final_text      assistant 最终回复
```

### 噪声过滤

- 丢弃用户拒绝/中断的工具调用
- 丢弃后台命令调度消息
- 保留真实工具报错，因为 error recovery 是有价值的训练信号
- `--max-empty-ratio`：丢弃空/无信息 tool result（如 `(Bash completed with no output)`）占比超过阈值的 trace，默认 1.0（不过滤），蒸馏阶段默认 0.5
- 丢弃因平台使用量限制（"you've hit your limit"、"context window full" 等）被截断的 segment，这类 segment 的 `final_text` 不可信

### 隐私清洗

`exchanges_raw` 先序列化成字符串再整体脱敏，覆盖 args 里的路径，无需逐字段处理。

| 敏感内容 | 处理方式 |
|---|---|
| 路径中的用户名 | 预处理阶段替换为 `<USER>`，蒸馏阶段归一化为 `~/` |
| `sk-...` token | `sk-<REDACTED>` |
| API key 字面量赋值 | `<REDACTED>` |
| DataDesigner rerun 标签 | 删除 |
| `/c/Users/...` 路径 | 向 `~/...` 归一化 |

`subagents/` 下的子代理会话默认跳过。需要包含时加 `--include-subagents`。

含必填参数缺失的 source step（如 `TaskCreate` 缺 `title`/`details`）的 segment 默认过滤，避免浪费蒸馏成本。需要保留时加 `--include-invalid-source-steps`。

## 快速开始

```bash
cd experiments/skill_matrix
```

设置环境变量 `OPENROUTER_API_KEY`，或者从仓库根目录 `.env` 加载。

把 Claude Code 会话预处理为 chunks：

```bash
uv run extract_traces.py --output-format chunks --stats
```

统计 chunks 分布（可选，辅助决策采样参数）：

```bash
uv run analyze_traces.py
```

蒸馏 10 条 Claude Code chunks 并导出 next-action records：

```bash
uv run distill_traces.py --num-records 10 --shuffle

# 指定名称可断点续传（进程中断后重跑同一命令会从上次停止处继续）
uv run distill_traces.py --num-records 100 --shuffle --dataset-name my_run_v1
```

从已有 DataDesigner 输出目录重新导出：

```bash
uv run export_sft.py \
  --input output/distilled/<timestamp> \
  --output output/distilled/<timestamp>/next_action_openai_tools.jsonl

# 调整质量门槛和长度限制
uv run export_sft.py \
  --input output/distilled/<timestamp> \
  --min-score 3.5 \
  --min-faithfulness 3 \
  --max-tokens 8192

# 默认跳过危险 shell 命令；如需审计这些样本，可显式导出
uv run export_sft.py \
  --input output/distilled/<timestamp> \
  --include-dangerous-command
```

## 输出文件

运行 `distill_traces.py` 后，会在下面目录生成一次带时间戳的输出：

```text
output/distilled/<timestamp>/
```

| 文件 | 含义 |
|---|---|
| `dataset.jsonl` | 完整 DataDesigner 输出，含评分和校验 |
| `dataset.csv` | 方便人工查看的 CSV |
| `next_action_openai_tools.jsonl` | 推荐训练产物 |
| `badcase_summary.json` | 各 badcase 类型计数，用于跨批次质量对比 |
| `badcase_examples.csv` | 每条 badcase 的评分、类型和 Judge reasoning 摘要 |
| `builder_config.json` | DataDesigner config 快照 |
| `metadata.json` | 本次运行元数据 |
| `parquet-files/`, `tmp-partial-parquet-files/` | DataDesigner 内部分区 / 断点续传缓存 |

对于 `N` 条源 trace，SFT 记录数为：

```text
sum(num_tool_calls_per_trace + 1 if final response exists)
```

示例：

```text
3 条 trace 的工具步数分别是 5、2、12 -> 6 + 3 + 13 = 22 条训练样本
```

## 文件说明

| 文件 | 职责 |
|---|---|
| `analyze_traces.py` | 统计 `chunks.parquet` 的工具调用分布 |
| `extract_traces.py` | 解析 Claude Code sessions 为 chunks |
| `distill_traces.py` | DataDesigner 蒸馏主管道 |
| `_tools.py` | 工具注册表、Pydantic schema、轨迹校验 |
| `export_sft.py` | 导出 OpenAI-compatible next-action JSONL；生成 badcase 报告 |
| `tests/` | 导出行为 + 质量改进的单元测试 |
| `output/chunks/` | 预处理结果，gitignored |
| `output/distilled/` | 蒸馏结果，gitignored |
