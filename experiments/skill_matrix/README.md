# Claude Code Next-Action SFT

本实验把真实 Claude Code 会话转换成 OpenAI-compatible next-action SFT 训练数据。

目标刻意收窄：

> Claude Code trace in, next-action training data out.

本实验不做通用 agent 数据集，不做合成技能矩阵，也不做多格式导出系统。

## 产品边界

本实验只解决一个窄问题：

```text
把 Claude Code session trace 转成可训练的 next-action SFT JSONL。
```

输入、输出和质量目标都围绕这个问题收敛：

- 输入只支持 Claude Code 本地 JSONL session trace
- 输出主产物只定义为 `next_action_openai_tools.jsonl`
- 训练目标只覆盖下一步 assistant action，不覆盖环境返回
- 质量目标是“格式有效、轨迹忠实、上下文自包含、隐私安全”
- 真实 trace 被视为行为模仿来源，不被视为最优 agent 策略
- 最终导出的 `tool` / `args` / `result` 来自原始 trace；LLM 只负责清洗任务描述、步骤理由和最终总结

本实验明确不承诺：

- 训练通用 coding agent
- 证明 agent 任务成功率提升
- 生成最优工具调用策略
- 产出 preference / RL / eval 数据
- 兼容任意 agent trace 格式

## 训练目标

训练目标是：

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

所以，“样本独立”指的是每一行 JSONL 都是自包含的；并不是说每一行都没有历史上下文。

## 输出数据集

推荐训练产物是：

```text
next_action_openai_tools.jsonl
```

每一行有三个顶层字段：

| 字段 | 是否用于训练 | 含义 |
|---|---:|---|
| `messages` | 是 | 对话前缀 + 当前要训练的 assistant action |
| `tools` | 是，取决于训练框架/chat template | Claude Code 工具的 OpenAI-compatible function schema（per-tool 精确参数，含 description） |
| `metadata` | 否 | 筛选、审计、调试和溯源信息 |

### 工具调用样本示例

```json
{
  "messages": [
    {"role": "system", "content": "You are Claude Code, an AI coding assistant..."},
    {"role": "user", "content": "Find all TODO comments in the Python files."},
    {
      "role": "assistant",
      "content": "Find all TODOs.",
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
      "content": "Search for TODOs.",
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
      "content": "Read the matching file before editing.",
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

每条样本的训练目标始终是该行里的最后一条 assistant 消息。

## 最终数据产物能做什么

`next_action_openai_tools.jsonl` 用于训练模型在 Claude Code 风格上下文里预测下一步 assistant action。

给定：

```text
system prompt
user request
历史 assistant tool_call
历史 tool result
```

模型学习输出：

```text
assistant.tool_calls
```

或最终：

```text
assistant.content
```

适合的用途：

- 工具调用 SFT：学习 Claude Code 工具名、参数结构和 OpenAI-compatible tool call 形态
- agent runtime 冷启动：让模型先具备基本的多轮工具调用能力
- 数据审计：分析真实会话里的工具分布、平均步数和任务类型

不适合的用途：

- 证明模型具备更强的完整任务解决能力
- 学习“最优”工具策略
- 替代偏好数据、RL 或独立评测集
- 训练模型生成 `tool` role 消息

## 训练时如何使用

训练时使用 `messages` 和 `tools`。训练框架需要支持 OpenAI-compatible tool calls，或者能把它们映射到目标模型自己的 chat template。

### 质量过滤

`export_sft.py` 支持三层过滤，按顺序应用：

| 过滤层 | 参数 | 默认值 | 说明 |
|---|---|---|---|
| 硬规则 | — | — | `hard_rules_passed=True`（轨迹校验 + 隐私校验） |
| faithfulness 硬门槛 | `--min-faithfulness` | 3 | 工具顺序错乱的样本单独拦截，不参与均值摊薄 |
| 均值软门槛 | `--min-score` | 3.0 | 4 个评分维度的算术均值 |
| 危险命令 | `--include-dangerous-command` | 默认跳过 | 跳过递归强制删除、`git reset --hard` 等高风险 shell action |
| token 长度 | `--max-tokens` | 无限制 | 丢弃超过此 token 数的样本（粗估：4 chars/token） |

faithfulness 独立门槛的原因：faithfulness=0（工具顺序错乱）的样本即使其他维度高，均值仍可能达标，但这类样本对训练有害。

推荐 loss 策略：

```text
system/user/tool/历史 assistant turn: mask 掉
最后一条 assistant turn: 计算 loss
```

最后一条 assistant turn 可能是：

- `assistant.tool_calls`：训练模型选择工具并生成参数
- `assistant.content`：训练模型给出最终回复

不要训练模型生成 `tool` role 消息。`tool` role 是环境观察，不是模型输出。

如果训练框架不支持按 turn 做 loss mask，也可以做普通 chat SFT，但它可能同时训练历史 assistant turn，next-action 学习会不够精确。

推理时 runtime 应该这样闭环：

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

但产品目标不同：

| | 官方 recipe | 本实验 |
|---|---|---|
| 输入 | agent rollout traces | Claude Code session traces |
| 输出 | instruction + plain text response | OpenAI-compatible next-action records |
| 一条 trace 变成 | 通常一条 SFT 样本 | 多条决策点样本 |
| 训练目标 | 回答用户 | 预测下一次工具调用或最终回复 |
| 工具调用 | 作为蒸馏依据 | 作为主要训练目标 |

一句话：

```text
官方 recipe: trace -> good answer
本实验: trace -> next action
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

DataDesigner 主要列：

chunks.parquet 新增列：

| 列 | 含义 |
|---|---|
| `empty_result_ratio` | 空/无信息 tool result 占该 trace 工具调用总数的比例，用于过滤调试噪声 trace |
| `num_truncated_results` | 被截断的 tool result 数量 |
| `max_result_original_chars` | 该 trace 中最长 tool result 的原始字符数 |

DataDesigner 主要列：

| 列 | 含义 |
|---|---|
| `distilled_trajectory` | 清洗后的任务、计划、工具步骤和结论 |
| `quality` | LLM judge 输出 |
| `trajectory_validation` | 程序化工具/schema 校验 |
| `privacy_validation` | 程序化隐私泄漏检查 |
| `faithfulness_score` | 蒸馏叙述是否忠实解释原始 trace 的任务、工具顺序和结论 |
| `standalone_score` | 任务描述是否自包含 |
| `reasoning_quality_score` | 步骤理由是否有训练价值 |
| `training_utility_score` | 轨迹是否值得用于训练 |
| `hard_rules_passed` | 轨迹校验和隐私校验是否都通过 |
| `recommended_for_sft` | 硬规则通过且质量分达标 |

## 预处理

`extract_traces.py` 默认读取 `~/.claude/projects` 下的 Claude Code JSONL 会话。

每个 chunk 表示一次用户任务：

```text
human_text      用户请求
exchanges       N 次工具调用：reasoning + tool + args + result
final_text      assistant 最终回复
```

噪声过滤：

- 丢弃用户拒绝/中断的工具调用
- 丢弃后台命令调度消息
- 保留真实工具报错，因为 error recovery 是有价值的训练信号
- `--max-empty-ratio`：丢弃空/无信息 tool result（如 `(Bash completed with no output)`）占比超过阈值的 trace，默认 1.0（不过滤），蒸馏阶段默认 0.5

隐私清洗：

| 敏感内容 | 处理方式 |
|---|---|
| 路径中的用户名 | 预处理阶段替换为 `<USER>`，蒸馏阶段归一化 |
| `sk-...` token | `sk-<REDACTED>` |
| API key 字面量赋值 | `<REDACTED>` |
| DataDesigner rerun 标签 | 删除 |
| `/c/Users/...` 路径 | 向 `~/...` 归一化 |

`subagents/` 下的子代理会话默认跳过。需要包含时加 `--include-subagents`。

## 快速开始

从本目录运行：

```bash
cd experiments/skill_matrix
```

设置环境变量 `OPENROUTER_API_KEY`，或者从仓库根目录 `.env` 加载。

统计已有 chunks：

```bash
uv run analyze_traces.py
```

把 Claude Code 会话预处理为 chunks：

```bash
uv run extract_traces.py --output-format chunks --stats
```

蒸馏 3 条 Claude Code chunks，并导出 OpenAI-compatible next-action records：

```bash
uv run distill_traces.py --num-records 3 --shuffle
```

从已有 DataDesigner 输出目录重新导出：

```bash
uv run export_sft.py \
  --input output/distilled/0513_1832 \
  --output output/distilled/0513_1832/next_action_openai_tools.jsonl

# 调整质量门槛和长度限制
uv run export_sft.py \
  --input output/distilled/0513_1832 \
  --min-score 3.5 \
  --min-faithfulness 3 \
  --max-tokens 8192

# 默认跳过危险 shell 命令；如需审计这些样本，可显式导出
uv run export_sft.py \
  --input output/distilled/0513_1832 \
  --include-dangerous-command
```

## 输出文件

运行 `distill_traces.py` 后，会在下面目录生成一次带时间戳的输出：

```text
output/distilled/<timestamp>/
```

重要文件：

| 文件 | 含义 |
|---|---|
| `dataset.jsonl` | 完整 DataDesigner 输出，含评分和校验 |
| `dataset.csv` | 方便人工查看的 CSV |
| `next_action_openai_tools.jsonl` | 推荐训练产物 |
| `builder_config.json` | DataDesigner config 快照 |
| `metadata.json` | 本次运行元数据 |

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
| `export_sft.py` | 导出 OpenAI-compatible next-action JSONL |
| `tests/` | 导出行为的单元测试 |
| `output/chunks/` | 预处理结果，gitignored |
| `output/distilled/` | 蒸馏结果，gitignored |
