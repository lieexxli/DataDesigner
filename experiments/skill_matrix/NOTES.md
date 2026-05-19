---
date: 2026-05-13
authors:
  - LIHAOLAN
---

# **从真实 Claude Code 会话到 Next-Action SFT：skill_matrix 实验**

每次你和 Claude Code 对话，本地 `~/.claude/projects/` 都会留下一个 JSONL 文件。文件里不只是聊天记录——它记录了 agent 遇到真实任务时，选了哪个工具、传了什么参数、拿到了什么结果、为什么这么决策。这些是真实的 agent 行为数据，比任何人工合成的指令都更接近真实使用场景。

`skill_matrix` 实验展示了如何把这些原始 session traces 转成可以直接用于监督微调的 **next-action SFT 训练数据**，输出格式与 OpenAI function calling API 完全兼容。

---

## **为什么做这个**

想训一个会用工具的模型，需要的不是 instruction-response 对，而是 **state → next action** 的序列。这种数据现在很难拿：

- **人工合成**：脱离真实分布，工具调用顺序常违反实际工作流
- **业务 trace**：受合规限制，外人接触不到
- **公开 agent rollout**：质量参差，且多是"任务-答案"压缩，丢掉了中间决策

而 Claude Code 本地 trace 是被忽略的现成数据：每次对话都完整记录了用户请求、每一步的 thinking / tool_use / tool_result、最终回复——真实使用分布下的 agent 决策序列。

问题不在于数据有无，而在于 **怎么清洗、怎么校验**：

- LLM 蒸馏会改写工具参数、伪造结论、把工具顺序记错
- 本地路径、API key、敏感字符串需要分阶段脱敏
- 失败样本必须被定位和归因，否则训练集会被慢性污染

这套实验就是围绕这三个问题展开的。

---

## **训练目标是什么**

不同于一般的 instruction-response SFT，这里的训练目标是：

```
conversation state -> next assistant action
```

每一条训练样本对应一个 decision point，让模型预测当前对话状态下的 next action。next action 只有两种形态：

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
  │  过滤（trace 级，按序）：                                      │
  │  ├─ hard_rules_passed（轨迹 + 隐私两道程序化校验）              │
  │  ├─ faithfulness_score >= 3（独立硬门槛，防顺序错乱样本蒙混）   │
  │  ├─ avg_score >= 3.0（四维算术均值）                          │
  │  └─ 跨批次去重：按 session_file + human_text 保留评分最高版本   │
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

`skill_matrix` 把一条 trace 展开成多个 decision point 样本，每条样本教模型在特定的对话历史下生成正确的 next action。这与 agent 推理时的循环完全同构。

| | 官方 recipe | skill_matrix |
|---|---|---|
| 输入 | agent rollout traces | Claude Code session traces |
| 输出 | instruction + plain text response | OpenAI-compatible next-action records |
| 一条 trace → | 通常 1 条 SFT 样本 | N+1 条 decision point 样本 |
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

### 5. 隐私清洗分多阶段

| 阶段 | 位置 | 操作 |
|---|---|---|
| 预处理 | `extract_traces.py` | 用户名 → `<USER>`，sk- / API key 字面量 → `<REDACTED>` |
| 蒸馏 | LLM 系统提示 | 要求把 `<USER>` 路径归一化为 `~/...`，`<REDACTED>` 替换为 `$API_KEY` |
| 程序化校验 | `privacy_validation` | 检查蒸馏输出是否仍有 `<USER>` / `<REDACTED>` / `sk-...` 残留，残留即判 invalid |
| 导出归一化 | `_tools.normalize_home_paths` | 兜底：对 source `args/result` 中残留的 `C:/Users/<USER>/` 路径归一化，并把 `<USER>` → `user`、`<REDACTED>` → `$API_KEY` |

`exchanges_raw` 先序列化成字符串再整体脱敏，覆盖 args 里的嵌套路径，无需逐字段处理。

---

## **已知失败模式**

通过定期检查 `badcase_examples.csv`，沉淀出三种反复出现的失败模式。它们都在 LLM 蒸馏阶段产生，但需要程序化校验 + LLM Judge 联合拦截。

### 1. Conclusion hallucination：补全式总结

当工具调用失败、返回为空、或结果被截断时，LLM 倾向于"补全"一个听起来合理的结论，而非如实说明结果缺失。

典型表现：

- 工具返回 `Exit code 1` / `(no output)`，但 conclusion 写出了具体修复结果
- 分析 GitHub 仓库时引用了训练知识里的发布日期、论文 ID、API 字段
- 编造文件名、配置项、统计数字（如"864 chunks、98% 完成率"），原 trace 中均未出现

拦截手段：

- `DISTILL_SYSTEM_PROMPT` 里加硬约束："结论只能引用 tool result 中明确出现的信息，工具调用失败时结论必须如实说明失败"
- `faithfulness` 维度 Judge 时显式要求检查"conclusion 是否引用了 trace 中未出现的事实"
- `_classify_badcase()` 用关键词扫描 Judge reasoning，标记 `conclusion_hallucination_suspected`

### 2. 模糊短任务跑偏

用户请求过短（如 "写吧"、"哪些是锦上添花"）时，蒸馏 LLM 缺乏锚点，task_description 强行补全的内容往往与原 trace 实际做的事无关。

表现：standalone 评分仍高（LLM 编出了一个看起来自洽的任务描述），但 faithfulness 暴跌——这正是 faithfulness 独立硬门槛存在的意义。

缓解：在 `extract_traces.py` 阶段可对 `len(human_text) < 15` 的 trace 降权或过滤。

### 3. 源 trace 本身参数不完整

原始 trace 的 `TaskCreate` 调用可能缺 `title` / `details` 必填参数（早期 CC 版本或用户中断）。这类 trace 即使蒸馏完美，导出的 SFT 样本也会教模型生成不合法的工具调用。

`_validate_source_step` 会捕获此类 source schema 错误并标 `hard_rules_passed=False`。同时 `extract_traces.py` 的 `--include-invalid-source-steps` 默认不开，从源头预过滤。

---

## **工程实现要点**

### 断点续传

蒸馏调用要花真金白银，中途中断不能白丢。

```bash
uv run distill_traces.py --num-records 100 --shuffle --dataset-name my_run_v1
```

`--dataset-name` 给出固定名字后，DataDesigner 把每个 batch 的 parquet 持久化到 `output/distilled/<name>/parquet-files/`。重跑同名 dataset 时走 `ResumeMode.IF_POSSIBLE`，从已完成的 batch 接续。API 调用不会重复计费。

### 跨 batch 去重

同一条 session 的同一个任务可能在多次实验里被反复蒸馏（参数微调、模型替换、faithfulness 阈值调整）。如果不去重，训练集会被同一任务的多个版本污染。

`export_sft.py` 在 `session_file + human_text` 维度去重，**保留 `avg_score` 最高的版本**：

```python
filtered.sort_values("avg_score", ascending=False).drop_duplicates(
    subset=["session_file", "human_text"], keep="first"
)
```

### 隐私清洗的四道关卡

任何一道发现 `<USER>` / `<REDACTED>` / `sk-...` 残留都会拦截：

| 阶段 | 工具 | 操作 |
|---|---|---|
| 1. 预处理 | `extract_traces.py` `desensitize()` | 路径中用户名 → `<USER>`；sk-token、API key 字面量 → `<REDACTED>` |
| 2. 蒸馏 | `DISTILL_SYSTEM_PROMPT` | 要求 LLM 把 `<USER>` 路径归一化为 `~/...`，`<REDACTED>` 替换为 `$API_KEY` |
| 3. 程序化校验 | `_validate_privacy()` | 检查蒸馏输出是否仍有占位符或 sk-token 残留，残留即 `is_valid=False` |
| 4. 导出兜底 | `_tools.normalize_home_paths()` | 对原始 args/result 残留路径归一化（`C:/Users/<name>/` → `~/`），并强制 `<USER>` → `user`、`<REDACTED>` → `$API_KEY` |

### Trace 完整性双重校验

两类校验各管一边，互不替代：

- **程序化** (`_validate_distilled_step_metadata` / `_validate_source_step`)：捕获结构错误——步数不对齐、工具名拼错、必填 args 缺失、reasoning 空字符串
- **LLM Judge** (4 个 `Score` 维度)：捕获语义错误——结论幻觉、reasoning 空洞、任务依赖隐式上下文

Judge 用独立模型（`openrouter-text`，配 Gemini）而蒸馏用 `deepseek-text`，避免同模型自评偏差。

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
| `tools` | 是（取决于 chat template） | 31 个 Claude Code 内置工具的 per-tool function schema + trace 中出现的 `mcp__*` 工具动态追加 |
| `metadata` | 否 | 评分、溯源、step index、危险命令标记等审计信息 |

**工具调用样本**（`target_type: tool_call`）：

```json
{
  "messages": [
    {"role": "system", "content": "You are Claude Code..."},
    {"role": "user", "content": "Find all TODO comments in the Python files."},
    {
      "role": "assistant",
      "content": "",
      "tool_calls": [{
        "id": "call_0",
        "type": "function",
        "function": {"name": "Grep", "arguments": "{\"pattern\": \"TODO\", \"glob\": \"*.py\"}"}
      }]
    }
  ],
  "tools": [...],
  "metadata": {
    "target_type": "tool_call", "tool": "Grep", "step_index": 0, "avg_score": 3.5,
    "step_reasoning": "I'll search for TODO comments across all Python files."
  }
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

---

## **限制与下一步**

| 维度 | 现状 | 想做什么 |
|---|---|---|
| 数据源 | 只覆盖 Claude Code 一种 agent 风格 | 扩展到 Cursor、Codex、Aider 的 trace；schema 不同但抽象类似（user request + tool_use + tool_result + final） |
| Judge 可信度 | 评分仍是 LLM 主观判断，未与人类标注对齐 | 抽 50–100 条做人工双标，算 Judge 与人类的 Cohen's κ，必要时换 Judge 模型或调 prompt |
| 下游验证 | 已经产出可用样本，但没真的训过模型 | 跑一个 7B 模型的 next-action SFT，对比未做 faithfulness 拦截 / 未做去重的 baseline，看过滤策略是否真的提升下游效果 |
| Conclusion hallucination | 当前靠 prompt 硬约束 + Judge 拦截 | 进一步尝试：(a) 在 Judge prompt 里引入 tool result 片段，让 Judge 显式做引用检查；(b) 在蒸馏后加一道独立的 "conclusion-grounding" 校验列 |
| 模糊短任务 | 占比不高但质量稳定差 | extract 阶段对 `len(human_text) < 15` 做降权或过滤；或单独整理成"对话补全"子集，不混入主训练集 |
| 工具覆盖 | 31 个内置工具 + 动态 mcp__\* schema | 内置工具数量随 CC 版本变化，需要定期同步 `TOOL_REQUIRED_ARGS` / `TOOL_ALL_ARGS` 表 |
