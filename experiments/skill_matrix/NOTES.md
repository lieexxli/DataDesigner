---
date: 2026-05-13
authors:
  - LIHAOLAN
---

# **从真实 Claude Code 会话到 Next-Action SFT：skill_matrix 实验**

每次你和 Claude Code 对话，本地 `~/.claude/projects/` 都会留下一个 JSONL 文件。文件里不只是聊天记录——它记录了 agent 遇到真实任务时，选了哪个工具、传了什么参数、拿到了什么结果、为什么这么决策。这些是真实的 agent 行为数据，比任何人工合成的指令都更接近真实使用场景。

`skill_matrix` 实验展示了如何把这些原始 session traces 转成可以直接用于监督微调的 **next-action SFT 训练数据**，输出格式与 OpenAI function calling API 完全兼容。

---

## **训练目标是什么**

不同于一般的 instruction-response SFT，这里的训练目标是：

```
conversation state -> next assistant action
```

每一条训练样本教模型预测一个决策点。next action 只有两种形态：

- **工具调用**：用 `assistant.tool_calls` 表示，模型输出工具名和参数
- **最终回复**：用普通 `assistant.content` 表示，任务结束

这和 agent 在推理时的工作方式完全一致，因此训练出的模型可以直接接入 Claude Code 的工具循环。

---

## **一条 Trace 如何变成多条样本**

一条有 N 次工具调用的 trace，导出器会展开成 **N+1 条**独立训练样本，每条样本的上下文逐步累积：

```
原始 trace（3 次工具调用）：
  user request
  assistant → tool call 1
  tool result 1
  assistant → tool call 2
  tool result 2
  assistant → tool call 3
  tool result 3
  assistant final response

导出的 4 条训练样本：
  record 1: [system + user]                          → assistant tool call 1
  record 2: [system + user + call/result 1]          → assistant tool call 2
  record 3: [system + user + call/result 1-2]        → assistant tool call 3
  record 4: [system + user + call/result 1-2-3]      → assistant final response
```

训练时每条样本独立，loss 只算最后那条 assistant 消息。

---

## **管道架构**

```
                         SKILL MATRIX SFT PIPELINE
                         ==========================

  ┌──────────────────────────────────────────────────────────────┐
  │  INPUT: ~/.claude/projects/**/*.jsonl                        │
  │  Claude Code 本地 session traces，每次对话一个文件             │
  └───────────────────────────────┬──────────────────────────────┘
                                  │
                                  ▼  extract_traces.py
  ┌──────────────────────────────────────────────────────────────┐
  │  STAGE 1: 解析 + 过滤 + 脱敏                                  │
  │                                                              │
  │  parse_session()                                             │
  │  ├─ 状态机扫描每个 JSONL，以真实 user 请求为 segment 起点       │
  │  ├─ 向后收集 assistant reasoning + tool_use + tool_result    │
  │  ├─ 丢弃用户拒绝/中断的工具调用（is_error + 拒绝短语检测）       │
  │  └─ 丢弃后台命令调度消息（BG_TASK_RE）                         │
  │                                                              │
  │  desensitize()                                               │
  │  ├─ 路径中用户名 → <USER>，蒸馏阶段再归一化为 ~/               │
  │  ├─ sk-... token → sk-<REDACTED>                            │
  │  └─ API key 字面量赋值 → <REDACTED>                          │
  │                                                              │
  │  输出: output/chunks/chunks.parquet                          │
  │  每行 = 一个 user task                                       │
  │  （human_text + exchanges_json + final_text                  │
  │   + 过滤/采样信号：num_tools / empty_result_ratio / ...      │
  │   + 溯源：session_file / project）                           │
  └───────────────────────────────┬──────────────────────────────┘
                                  │
                                  ▼  distill_traces.py
  ┌──────────────────────────────────────────────────────────────┐
  │  STAGE 2: DataDesigner 蒸馏管道                               │
  │                                                              │
  │  预过滤（在 DataDesigner 之前）：                               │
  │  ├─ 空结果过滤：empty_result_ratio > 0.5 的 chunk 丢弃         │
  │  └─ 步数梯度降权：1步10%，2步20%，...，≥5步100%                │
  │                                                              │
  │  DataDesigner 列（按依赖顺序执行）：                            │
  │  ┌─────────────────────────────────────────────────────────┐ │
  │  │ 1. distilled_trajectory  LLMStructured                  │ │
  │  │    chunk → task_description / plan / steps / conclusion │ │
  │  │    严格规则：保留原始工具顺序，禁止虚构                     │ │
  │  ├─────────────────────────────────────────────────────────┤ │
  │  │ 2. quality               LLMJudge（独立模型）             │ │
  │  │    faithfulness / standalone / reasoning / utility      │ │
  │  │    各 0-4 分                                             │ │
  │  ├─────────────────────────────────────────────────────────┤ │
  │  │ 3. trajectory_validation Validation（本地）              │ │
  │  │    step count、工具名顺序、必填 args 校验                  │ │
  │  ├─────────────────────────────────────────────────────────┤ │
  │  │ 4. *_score               Expression（展平评分，4列）      │ │
  │  │    faithfulness / standalone / reasoning / utility      │ │
  │  ├─────────────────────────────────────────────────────────┤ │
  │  │ 5. sft_instruction       Expression                     │ │
  │  │    task_description 展平，方便人工浏览                    │ │
  │  ├─────────────────────────────────────────────────────────┤ │
  │  │ 6. privacy_validation    Validation（本地）              │ │
  │  │    检查 <USER> / <REDACTED> 是否残留                      │ │
  │  ├─────────────────────────────────────────────────────────┤ │
  │  │ 7. hard_rules_passed / recommended_for_sft / avg_score  │ │
  │  │    Expression（综合推荐）                                 │ │
  │  └─────────────────────────────────────────────────────────┘ │
  │                                                              │
  │  输出: output/distilled/<timestamp>/dataset.jsonl            │
  └───────────────────────────────┬──────────────────────────────┘
                                  │
                                  ▼  export_sft.py
  ┌──────────────────────────────────────────────────────────────┐
  │  STAGE 3: 过滤 + 展开 + 导出                                  │
  │                                                              │
  │  过滤（三层，按序）：                                           │
  │  ├─ hard_rules_passed（轨迹 + 隐私两道程序化校验）              │
  │  ├─ faithfulness_score >= 3（独立硬门槛，防顺序错乱样本蒙混）   │
  │  └─ avg_score >= 3.0（四维算术均值）                          │
  │                                                              │
  │  展开：每条 trace → N+1 条 next-action 记录                   │
  │  合并：reasoning 来自蒸馏，tool/args/result 来自原始 trace      │
  │                                                              │
  │  逐条过滤（record 级）：                                       │
  │  ├─ 危险命令默认跳过（rm -rf / git reset --hard 等）           │
  │  └─ 超长样本可按 --max-tokens 截断                            │
  │                                                              │
  │  输出: output/distilled/<timestamp>/                         │
  │        next_action_openai_tools.jsonl  ← 推荐训练产物         │
  │        badcase_summary.json            ← badcase 类型计数     │
  │        badcase_examples.csv            ← 逐条失败原因归因      │
  └──────────────────────────────────────────────────────────────┘
```

---

## **核心设计决策**

### 1. next-action 而非 instruction-response

官方 `agent_rollout_distillation.py` recipe 把一条 trace 压缩成一个 instruction + plain text response 对。这对问答类任务有效，但工具调用 agent 的核心能力——"当前状态下该选哪个工具、传什么参数"——完全丢失了。

`skill_matrix` 把一条 trace 展开成多个决策点样本，每条样本教模型在特定的对话历史下做出正确的下一步选择。这和 agent 推理时的闭环完全一致。

| | 官方 recipe | skill_matrix |
|---|---|---|
| 输入 | agent rollout traces | Claude Code session traces |
| 输出 | instruction + plain text response | OpenAI-compatible next-action records |
| 一条 trace → | 通常 1 条 SFT 样本 | N+1 条决策点样本 |
| 训练目标 | 回答用户问题 | 预测下一次工具调用或最终回复 |
| 工具调用 | 作为蒸馏参考 | 作为主要训练目标 |

### 2. tool/args/result 来自原始 trace，LLM 只清洗叙述

蒸馏步骤产出的 `distilled_trajectory.steps[i]` 里，工具名和参数只用来做 step count 对齐校验。最终导出时，`tool`、`args`、`result` 全部来自原始 `exchanges_json`，只有 `reasoning` 来自 LLM 蒸馏。

这个设计有两个好处：
- **工具调用不会被 LLM 改写**：真实的参数值（文件路径、regex、命令行）一字不差地保留
- **蒸馏失败不会污染 ground truth**：即使 reasoning 写得平庸，tool/args 仍然是真实的

### 3. faithfulness 独立硬门槛

`faithfulness_score` 测量蒸馏叙述是否与原始 trace 的工具顺序一致。一条 faithfulness=0 的样本（工具顺序被改写）即使其他三个维度都打 4 分，均值仍然可以达到 3.0 的软门槛。这类样本对训练有害——它教模型用错误的工具顺序解决问题。

因此 `export_sft.py` 在均值过滤之前单独拦截 faithfulness，两道门都要过。

### 4. 步数梯度降权，防止短 trace 主导

真实 Claude Code 会话里，1-2 步的 trace 数量远多于 10 步以上的。如果不做处理，训练数据会被大量"Grep 一下就回复"的简单 trace 占满，复杂的多步推理反而采样不足。

`_downsample_short()` 按步数分级采样：

```
1 步 → 保留 10%
2 步 → 保留 20%
3 步 → 保留 30%
4 步 → 保留 40%
≥5 步 → 全部保留
```

默认系数 `--short-sample-rate 0.1`，可调整。

### 5. 隐私清洗分两阶段

| 阶段 | 位置 | 操作 |
|---|---|---|
| 预处理 | `extract_traces.py` | 用户名 → `<USER>`，token → `<REDACTED>` |
| 蒸馏后 | LLM 系统提示 | `<USER>` → `~/`，`<REDACTED>` → `$API_KEY` |
| 程序化校验 | `privacy_validation` | 检查 `<USER>` / `<REDACTED>` 是否在蒸馏输出里残留 |

`exchanges_raw` 先序列化成字符串再整体脱敏，覆盖 args 里的嵌套路径，无需逐字段处理。

---

## **快速开始**

```bash
cd experiments/skill_matrix
```

设置 `OPENROUTER_API_KEY`（或在仓库根目录 `.env` 里配置）。

**第一步：把 Claude Code 会话解析成 chunks**

```bash
uv run extract_traces.py --output-format chunks --stats
```

`--stats` 会打印工具调用数分布，帮助决策采样参数。

**第二步：看一眼 chunks 分布**

```bash
uv run analyze_traces.py
```

**第三步：蒸馏并导出 next-action SFT 数据**

```bash
# 小批量试运行
uv run distill_traces.py --num-records 10 --shuffle

# 全量（带分区，适合并行）
uv run distill_traces.py --num-records 91 --shuffle --partition-index 0 --num-partitions 4
uv run distill_traces.py --num-records 91 --shuffle --partition-index 1 --num-partitions 4
# ...
```

**第四步：从已有结果重新导出（调整质量门槛）**

```bash
uv run export_sft.py \
  --input output/distilled/<timestamp> \
  --min-score 3.5 \
  --min-faithfulness 3 \
  --max-tokens 8192
```

---

## **输出格式速览**

推荐训练产物是 `next_action_openai_tools.jsonl`，每行三个顶层字段：

| 字段 | 是否参与训练 | 含义 |
|---|---|---|
| `messages` | 是 | 对话前缀 + 当前 assistant action（训练目标） |
| `tools` | 是（取决于 chat template） | 31 个 Claude Code 工具的 per-tool OpenAI function schema |
| `metadata` | 否 | 评分、溯源、step index、危险命令标记等审计信息 |

**工具调用样本**（`target_type: tool_call`）：

```json
{
  "messages": [
    {"role": "system", "content": "You are Claude Code..."},
    {"role": "user", "content": "Find all TODO comments in the Python files."},
    {
      "role": "assistant",
      "content": "I'll search for TODO comments across all Python files.",
      "tool_calls": [{
        "id": "call_0",
        "type": "function",
        "function": {"name": "Grep", "arguments": "{\"pattern\": \"TODO\", \"glob\": \"*.py\"}"}
      }]
    }
  ],
  "tools": [...],
  "metadata": {"target_type": "tool_call", "tool": "Grep", "step_index": 0, "avg_score": 3.5}
}
```

**最终回复样本**（`target_type: final_response`）：

```json
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "tool_calls": [...]},
    {"role": "tool", "tool_call_id": "call_0", "content": "src/main.py:42: # TODO"},
    {"role": "assistant", "content": "Found 1 TODO in src/main.py at line 42."}
  ],
  "tools": [...],
  "metadata": {"target_type": "final_response", "step_index": 1}
}
```

---

## **训练建议**

**Loss 策略**：mask 掉 system / user / tool role 和历史 assistant turn，只对最后一条 assistant 消息计算 loss。

**推理闭环**：
```
1. 把 messages + tools 传给模型
2. 解析 assistant.tool_calls
3. 执行对应 Claude Code 工具
4. 用相同 tool_call_id 追加 role=tool 的工具返回
5. 重复，直到模型输出不带 tool_calls 的 assistant content
```

**样本数估算**：N 条源 trace，SFT records = `sum(num_tool_calls_i + 1)`。例如步数分别为 5、2、12 的 3 条 trace → 6 + 3 + 13 = 22 条训练样本。

---

## **文件说明**

| 文件 | 职责 |
|---|---|
| `extract_traces.py` | 解析 Claude Code session JSONL → chunks.parquet，含脱敏和过滤 |
| `analyze_traces.py` | 统计 chunks.parquet 的工具调用分布，辅助采样决策 |
| `distill_traces.py` | DataDesigner 蒸馏主管道：LLMStructured + LLMJudge + Validation + Expression |
| `export_sft.py` | 过滤 + 展开 → next_action_openai_tools.jsonl |
| `_tools.py` | 工具注册表（31 个 Claude Code 工具）、Pydantic schema、轨迹校验函数 |
| `tests/` | export_sft.py 的单元测试（工具调用格式、过滤逻辑） |
| `output/chunks/` | 预处理结果（gitignored） |
| `output/distilled/` | 蒸馏输出，按时间戳分目录（gitignored） |

---

## **关键取舍**

| 决策 | 原因 |
|---|---|
| next-action 展开而非端到端压缩 | 保留工具调用决策的细粒度训练信号，与 agent 推理闭环对齐 |
| tool/args/result 来自原始 trace | 防止 LLM 改写真实参数，ground truth 保真 |
| faithfulness 独立硬门槛 | 工具顺序错乱的样本靠均值蒙混对训练有害，单独拦截 |
| 步数梯度降权 | 防止大量短 trace 占主导，保证多步推理样本足够 |
| 危险命令默认跳过 | rm -rf / git reset --hard 等高风险 shell action 不应成为默认训练信号 |
| 蒸馏 + 程序化双层校验 | LLM judge 捕获语义质量，本地 Validation 捕获结构错误，互补 |
