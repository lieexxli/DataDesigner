# Claude Code 技能矩阵合成数据集

## 背景

用 DataDesigner 从零生成覆盖 Claude Code 全部核心工具的合成 agent 轨迹 SFT 数据集。

与 `docs/assets/recipes/trace_ingestion/agent_rollout_distillation.py`（蒸馏真实轨迹）不同，
本方案通过**技能矩阵**控制数据分布，不依赖历史会话，可无限扩展。

## 技能矩阵

| 维度 | 取值 |
|------|------|
| `primary_tool` | Bash, Read, Edit, Write, Glob, Grep, Agent, Skill, AskUserQuestion, TaskCreate, TaskGet, TaskList, TaskStop, TaskUpdate, ToolSearch, EnterPlanMode, ExitPlanMode, EnterWorktree, ExitWorktree, ListMcpResourcesTool, ReadMcpResourceTool, Monitor, NotebookEdit, PowerShell, WebSearch, WebFetch, LSP, CronCreate, CronDelete, CronList |
| `interaction_style` | direct, exploratory, plan_first, verify_after_change, delegated, research_then_apply |
| `permission_mode` | default, acceptEdits, plan, auto, dontAsk, bypassPermissions |
| `domain` | Python, TypeScript, general, docs, Git, machine_learning, deep_learning, llm, agent |
| `difficulty` | easy, medium, hard |
| `workflow_type` | bug_fix, feature_addition, refactor, test_writing, code_review, docs_update, debugging, migration |
| `repo_context` | small_script, library, web_app, cli_tool, ml_pipeline, monorepo |

主覆盖矩阵是 `primary_tool × interaction_style × permission_mode × domain × difficulty` 的兼容格子（共 30 个主工具）。
其中 `permission_mode=plan` 会跳过 `Edit`、`Write`、`NotebookEdit` 这类需要实际改文件的主工具，避免生成目标自相矛盾。
`TodoWrite` 已移除（仅适用于非交互式 / Agent SDK headless 模式，交互式会话使用 Task* 系列）。
`workflow_type` 和 `repo_context` 作为均衡轮转的条件列加入，不扩大完整覆盖规模。

## 列流水线

```
[Seed Matrix]  primary_tool, interaction_style, permission_mode, domain, difficulty, workflow_type, repo_context
      ↓
[LLMStructured]  task_scenario
      { task_description, code_context, expected_tools, success_criteria }
      ↓
[LLMStructured]  agent_trajectory
      { plan, steps[{reasoning, tool, args, result}], conclusion }
      ↓
[LLMJudge]  quality
      4 维评分：tool_appropriateness / step_efficiency / correctness / realism（各 0-4）
      ↓
[Validation]  trajectory_validation
      程序化检查工具名、主工具覆盖、交互风格步数上限和各工具 args schema
      ↓
[Expression]  hard_rules_passed, sft_instruction, sft_response, sft_trace, recommended_for_sft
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

# 生成完整兼容矩阵（26730 条）
uv run skill_matrix_dataset.py --num-records 26730

# 导出 ShareGPT 格式（过滤 avg_score >= 3.0）
uv run export_sharegpt.py

# 自定义阈值
uv run export_sharegpt.py --min-score 3.5 --output output/high_quality.jsonl
```

## 输出列说明

| 列名 | 类型 | 说明 |
|------|------|------|
| `primary_tool` | str | 主工具 |
| `interaction_style` | str | 交互风格 |
| `permission_mode` | str | Claude Code 权限模式 |
| `domain` | str | 领域/语言 |
| `difficulty` | str | 难度 |
| `workflow_type` | str | 工作流类型 |
| `repo_context` | str | 仓库/项目形态 |
| `task_scenario` | dict | 任务场景（task_description / code_context / expected_tools / success_criteria） |
| `agent_trajectory` | dict | 结构化 Agent 轨迹（plan / steps / conclusion） |
| `trajectory_validation` | dict | 程序化轨迹校验结果（is_valid / error_count / error_messages） |
| `*_score` | int | 各维度评分（0-4） |
| `hard_rules_passed` | bool | 主工具、预期工具和 validation 是否通过 |
| `sft_instruction` | str | 训练指令 |
| `sft_response` | str | 训练回答 |
| `sft_trace` | str | 完整轨迹（JSON 字符串） |
| `recommended_for_sft` | bool | 硬规则通过且 4 项评分均 ≥ 3 时为 True |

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
    "interaction_style": "direct",
    "permission_mode": "default",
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
