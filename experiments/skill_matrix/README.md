# Claude Code 技能矩阵合成数据集

## 背景

用 DataDesigner 从零生成覆盖 Claude Code 全部核心工具的合成 agent 轨迹 SFT 数据集。

与 `docs/assets/recipes/trace_ingestion/agent_rollout_distillation.py`（蒸馏真实轨迹）不同，
本方案通过**技能矩阵**控制数据分布，不依赖历史会话，可无限扩展。

## 技能矩阵

| 维度 | 取值 |
|------|------|
| `primary_tool` | Bash, Read, Edit, Glob, Grep, Agent |
| `task_pattern` | single_step, two_step, multi_step, planning |
| `domain` | Python, TypeScript, Go, general, docs, Git |
| `difficulty` | easy, medium, hard |

笛卡尔积 **432 个格子**，每格独立生成样本，覆盖均匀。

## 列流水线

```
[Sampler × 4]  primary_tool, task_pattern, domain, difficulty
      ↓
[LLMStructured]  task_scenario
      { task_description, code_context, expected_tools, success_criteria }
      ↓
[LLMText + with_trace=ALL_MESSAGES]  agent_response
      → 自动生成 agent_response__trace（完整多轮对话）
      ↓
[LLMJudge]  quality
      4 维评分：tool_appropriateness / step_efficiency / correctness / realism（各 0-4）
      ↓
[Expression]  sft_instruction, sft_response, sft_trace, recommended_for_sft
```

## 文件说明

| 文件 | 用途 |
|------|------|
| `skill_matrix_dataset.py` | DataDesigner 主脚本（含 CLI） |
| `export_sharegpt.py` | 导出为 ShareGPT JSONL（兼容 LLaMA-Factory / Axolotl） |
| `tests/test_skill_matrix.py` | 主脚本配置测试 |
| `tests/test_export.py` | 导出格式测试 |
| `output/` | DataDesigner 生成物（已 gitignore） |

## 快速开始

```bash
# 环境变量
export MINIMAX_API_KEY="..."

# 预览 2 条（验证 API 连通性，不写磁盘）
uv run skill_matrix_dataset.py --preview --num-records 2

# 生成 100 条（写入 output/skill_matrix_dataset/）
uv run skill_matrix_dataset.py --num-records 100 --shuffle

# 生成完整矩阵（432 条）
uv run skill_matrix_dataset.py --num-records 432

# 导出 ShareGPT 格式（过滤 avg_score >= 3.0）
uv run export_sharegpt.py

# 自定义阈值
uv run export_sharegpt.py --min-score 3.5 --output output/high_quality.jsonl
```

## 输出列说明

| 列名 | 类型 | 说明 |
|------|------|------|
| `primary_tool` | str | 主工具 |
| `task_pattern` | str | 任务模式 |
| `domain` | str | 领域/语言 |
| `difficulty` | str | 难度 |
| `task_scenario` | dict | 任务场景（task_description / code_context / expected_tools / success_criteria） |
| `agent_response` | str | Agent 最终回答 |
| `agent_response__trace` | list | 完整多轮对话（system / user / assistant 序列） |
| `*_score` | int | 各维度评分（0-4） |
| `sft_instruction` | str | 训练指令 |
| `sft_response` | str | 训练回答 |
| `sft_trace` | str | 完整轨迹（JSON 字符串） |
| `recommended_for_sft` | bool | 4 项评分均 ≥ 3 时为 True |

## 导出格式（ShareGPT）

```json
{
  "conversations": [
    {"from": "system", "value": "You are Claude Code..."},
    {"from": "human",  "value": "Find all TODO comments in the Python files."},
    {"from": "gpt",    "value": "I'll use Grep to search for TODO patterns..."}
  ],
  "sft_trace": "[{\"role\":\"system\",...}]",
  "metadata": {
    "primary_tool": "Grep",
    "task_pattern": "single_step",
    "domain": "Python",
    "difficulty": "easy",
    "avg_score": 3.5,
    "tool_appropriateness_score": 4,
    "step_efficiency_score": 4,
    "correctness_score": 3,
    "realism_score": 3
  }
}
```

## 运行测试

```bash
uv run pytest experiments/skill_matrix/tests/ -v
```
