# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Claude Code 技能矩阵合成 SFT 数据集

用 DataDesigner 从零生成覆盖 Claude Code 全部核心工具的 agent 轨迹训练数据。
以技能矩阵（primary_tool × interaction_style × permission_mode × domain × difficulty）控制数据分布。

Run:
    uv run skill_matrix_dataset.py --preview --num-records 2
    uv run skill_matrix_dataset.py --num-records 100 --shuffle
    uv run skill_matrix_dataset.py --num-records 432
"""

from __future__ import annotations

import json
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

import data_designer.config as dd
from data_designer.interface import DataDesigner
from data_designer.interface.data_designer import ResumeMode

# ── 技能矩阵维度 ──────────────────────────────────────────────────────────────

TOOLS = [
    "Bash",
    "Read",
    "Edit",
    "Write",
    "Glob",
    "Grep",
    "Agent",
    "Skill",
    "AskUserQuestion",
    "TaskCreate",
    "TaskGet",
    "TaskList",
    "TaskStop",
    "TaskUpdate",
    "ToolSearch",
    "EnterPlanMode",
    "ExitPlanMode",
    "EnterWorktree",
    "ExitWorktree",
    "ListMcpResourcesTool",
    "ReadMcpResourceTool",
    "Monitor",
    "NotebookEdit",
    "PowerShell",
    "WebSearch",
    "WebFetch",
    "LSP",
    "CronCreate",
    "CronDelete",
    "CronList",
]
INTERACTION_STYLES = [
    "direct",
    "exploratory",
    "plan_first",
    "verify_after_change",
    "delegated",
    "research_then_apply",
]
PERMISSION_MODES = ["default", "acceptEdits", "plan", "auto", "dontAsk", "bypassPermissions"]
DOMAINS = [
    "Python",
    "TypeScript",
    "general",
    "docs",
    "Git",
    "machine_learning",
    "deep_learning",
    "llm",
    "agent",
]
DIFFICULTIES = ["easy", "medium", "hard"]
WORKFLOW_TYPES = [
    "bug_fix",
    "feature_addition",
    "refactor",
    "test_writing",
    "code_review",
    "docs_update",
    "debugging",
    "migration",
]
REPO_CONTEXTS = [
    "small_script",
    "library",
    "web_app",
    "cli_tool",
    "ml_pipeline",
    "monorepo",
]
MATRIX_COLUMNS = [
    "primary_tool",
    "interaction_style",
    "permission_mode",
    "domain",
    "difficulty",
    "workflow_type",
    "repo_context",
]
PLAN_INCOMPATIBLE_PRIMARY_TOOLS = {"Edit", "Write", "NotebookEdit"}
# 唯一格子数（不含权重）
MATRIX_SIZE = len(TOOLS) * len(INTERACTION_STYLES) * len(PERMISSION_MODES) * len(DOMAINS) * len(DIFFICULTIES) - len(
    PLAN_INCOMPATIBLE_PRIMARY_TOOLS
) * len(INTERACTION_STYLES) * len(DOMAINS) * len(DIFFICULTIES)

MODEL_NAME = "MiniMax-M2.7"
DEFAULT_ALIAS = "minimax-text"
JUDGE_DEFAULT_ALIAS = "openrouter-text"

# 工具使用频率权重（基于真实 Claude Code 会话中各工具的调用比例）
# 高频工具生成更多样本，低频工具保留最小覆盖
TOOL_WEIGHTS: dict[str, int] = {
    "Bash": 5,
    "Read": 5,
    "Edit": 4,
    "Grep": 4,
    "Glob": 3,
    "Write": 3,
    "Agent": 3,
    "WebSearch": 3,
    "WebFetch": 3,
    "Skill": 2,
    "AskUserQuestion": 2,
    "TaskCreate": 2,
    "TaskUpdate": 2,
    "TaskList": 2,
    "ToolSearch": 2,
    "LSP": 2,
    "TaskGet": 1,
    "TaskStop": 1,
    "EnterPlanMode": 1,
    "ExitPlanMode": 1,
    "EnterWorktree": 1,
    "ExitWorktree": 1,
    "CronCreate": 1,
    "CronDelete": 1,
    "CronList": 1,
    "NotebookEdit": 1,
    "PowerShell": 1,
    "Monitor": 1,
    "ListMcpResourcesTool": 1,
    "ReadMcpResourceTool": 1,
}

_BASE_ROWS_PER_TOOL = len(INTERACTION_STYLES) * len(PERMISSION_MODES) * len(DOMAINS) * len(DIFFICULTIES)
_PLAN_DEDUCTION = len(INTERACTION_STYLES) * len(DOMAINS) * len(DIFFICULTIES)
# 加权后 seed dataframe 的实际行数
WEIGHTED_MATRIX_SIZE = sum(
    TOOL_WEIGHTS.get(t, 1) * (_BASE_ROWS_PER_TOOL - (_PLAN_DEDUCTION if t in PLAN_INCOMPATIBLE_PRIMARY_TOOLS else 0))
    for t in TOOLS
)

TOOL_REQUIRED_ARGS: dict[str, set[str]] = {
    "Bash": {"command"},
    "Read": {"file_path"},
    "Edit": {"file_path", "old_string", "new_string"},
    "Write": {"file_path", "content"},
    "Glob": {"pattern"},
    "Grep": {"pattern"},
    "Agent": {"prompt"},
    "Skill": {"skill"},
    "AskUserQuestion": {"questions"},
    "TaskCreate": {"title", "details"},
    "TaskGet": {"task_id"},
    "TaskList": set(),
    "TaskStop": {"task_id"},
    "TaskUpdate": {"task_id", "status"},
    "ToolSearch": {"query"},
    "EnterPlanMode": set(),
    "ExitPlanMode": {"plan"},
    "EnterWorktree": set(),
    "ExitWorktree": set(),
    "ListMcpResourcesTool": set(),
    "ReadMcpResourceTool": {"uri"},
    "Monitor": {"command"},
    "NotebookEdit": {"file_path", "cell_id"},
    "PowerShell": {"command"},
    "WebSearch": {"query"},
    "WebFetch": {"url"},
    "LSP": {"operation"},
    "CronCreate": {"prompt"},
    "CronDelete": {"task_id"},
    "CronList": set(),
}

TOOL_SIGNATURES = "\n".join(
    f"- {tool}({', '.join(sorted(TOOL_REQUIRED_ARGS[tool])) if TOOL_REQUIRED_ARGS[tool] else 'no required args'})"
    for tool in TOOLS
)

# ── 语言指令 ──────────────────────────────────────────────────────────────────

LANGUAGE_INSTRUCTIONS: dict[str, str] = {
    "en": "",  # 默认英文，不追加任何指令
    "zh": (
        "\nLANGUAGE REQUIREMENT: Write ALL natural-language text in Simplified Chinese (简体中文). "
        "This applies to: task_description, code_context descriptions, reasoning, result explanations, "
        "plan, conclusion, and success_criteria. "
        "Keep English-only for: code snippets, file paths, variable names, shell commands, "
        "tool args, URLs, error messages, and log output."
    ),
}

# ── Pydantic Schema ───────────────────────────────────────────────────────────


class TaskScenario(BaseModel):
    task_description: str = Field(
        ...,
        description="Standalone, self-contained user request for the coding assistant.",
    )
    code_context: str = Field(
        ...,
        description=(
            "Relevant code snippet, file tree, file content, or shell output that grounds the task. "
            "Use concrete details, not placeholders."
        ),
    )
    expected_tools: list[str] = Field(
        ...,
        min_length=1,
        max_length=4,
        description=(
            "Ordered list of Claude Code tools the agent should use "
            "Use exact names from the allowed tool list in the system prompt."
        ),
    )
    success_criteria: str = Field(
        ...,
        description="One sentence describing what a correct, complete solution looks like.",
    )


class ToolArgs(BaseModel):
    command: str | None = None
    description: str | None = None
    file_path: str | None = None
    old_string: str | None = None
    new_string: str | None = None
    content: str | None = None
    pattern: str | None = None
    path: str | None = None
    prompt: str | None = None
    subagent_type: str | None = None
    skill: str | None = None
    questions: list[Any] | None = None
    title: str | None = None
    details: str | None = None
    dependencies: list[str] | None = None
    task_id: str | None = None
    status: str | None = None
    plan: str | None = None
    server: str | None = None
    uri: str | None = None
    cell_id: str | None = None
    url: str | None = None
    query: str | None = None
    operation: str | None = None
    symbol: str | None = None


class AgentStep(BaseModel):
    reasoning: str = Field(
        ...,
        description="One sentence: why this tool is being called and what we expect to learn.",
    )
    tool: str = Field(
        ...,
        description=(
            "Exact tool name from the allowed tool list. Never invent aliases such as FileRead, FileEdit, or Shell."
        ),
    )
    args: ToolArgs = Field(
        ...,
        description=(
            "Structured tool arguments. Fill only the keys needed by the selected tool; "
            "do not place long code, logs, or diffs here."
        ),
    )
    result: str = Field(
        ...,
        description=(
            "Realistic simulated output of this tool call (10-30 lines). "
            "For Read: paste realistic file content. "
            "For Bash: paste realistic terminal output. "
            "For Glob/Grep: paste realistic file/match list. "
            "For Edit/Write: confirm with 'File updated.' or 'File created.' "
            "For WebSearch: paste realistic search result titles and URLs. "
            "For WebFetch: paste realistic extracted page content (key paragraphs). "
            "For LSP: paste realistic symbol info, references list, or type errors."
        ),
    )


class AgentTrajectory(BaseModel):
    plan: str = Field(
        ...,
        description="One or two sentences describing the overall approach before starting.",
    )
    steps: list[AgentStep] = Field(
        ...,
        min_length=1,
        max_length=6,
        description="Ordered sequence of tool calls, each with reasoning, args, and simulated result.",
    )
    conclusion: str = Field(
        ...,
        description="Final answer or summary after completing all steps.",
    )


def validate_agent_trajectory_records(df: pd.DataFrame) -> pd.DataFrame:
    """Validate structured agent trajectories with deterministic tool rules."""
    outputs = []
    for row in df.to_dict(orient="records"):
        errors = _validate_agent_trajectory_row(row)
        outputs.append(
            {
                "is_valid": not errors,
                "error_count": len(errors),
                "error_messages": errors,
            }
        )
    return pd.DataFrame(outputs)


def _validate_agent_trajectory_row(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    primary_tool = row.get("primary_tool")
    interaction_style = row.get("interaction_style")
    permission_mode = row.get("permission_mode")
    task_scenario = row.get("task_scenario")
    agent_trajectory = row.get("agent_trajectory")

    if primary_tool not in TOOL_REQUIRED_ARGS:
        errors.append(f"unknown primary_tool: {primary_tool!r}")
    if interaction_style not in INTERACTION_STYLES:
        errors.append(f"unknown interaction_style: {interaction_style!r}")
    if permission_mode not in PERMISSION_MODES:
        errors.append(f"unknown permission_mode: {permission_mode!r}")

    if not isinstance(task_scenario, dict):
        errors.append("task_scenario must be a dict")
        expected_tools = []
    else:
        expected_tools = task_scenario.get("expected_tools", [])
        if not isinstance(expected_tools, list) or not expected_tools:
            errors.append("task_scenario.expected_tools must be a non-empty list")
        elif expected_tools[0] != primary_tool:
            errors.append("task_scenario.expected_tools[0] must match primary_tool")
        for tool in expected_tools:
            if tool not in TOOL_REQUIRED_ARGS:
                errors.append(f"unknown expected tool: {tool!r}")

    if not isinstance(agent_trajectory, dict):
        errors.append("agent_trajectory must be a dict")
        return errors

    steps = agent_trajectory.get("steps", [])
    if not isinstance(steps, list) or not steps:
        errors.append("agent_trajectory.steps must be a non-empty list")
        return errors

    _validate_step_count(interaction_style, permission_mode, len(steps), errors)

    step_tools = [step.get("tool") for step in steps if isinstance(step, dict)]
    if primary_tool not in step_tools:
        errors.append("agent_trajectory.steps must include primary_tool")

    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            errors.append(f"step {index} must be a dict")
            continue
        _validate_step(index, step, errors)

    if not isinstance(agent_trajectory.get("conclusion"), str) or not agent_trajectory["conclusion"].strip():
        errors.append("agent_trajectory.conclusion must be a non-empty string")

    return errors


def _validate_step_count(interaction_style: Any, permission_mode: Any, count: int, errors: list[str]) -> None:
    max_steps = 8
    if interaction_style == "direct":
        max_steps = 4
    elif interaction_style == "delegated":
        max_steps = 6
    elif interaction_style in {"exploratory", "research_then_apply", "verify_after_change"}:
        max_steps = 8
    elif interaction_style == "plan_first":
        max_steps = 6

    if count > max_steps:
        errors.append(f"{interaction_style} trajectories must contain at most {max_steps} steps")
    if permission_mode == "plan" and count > 6:
        errors.append("plan permission mode trajectories must contain at most 6 planning/context steps")


def _validate_step(index: int, step: dict[str, Any], errors: list[str]) -> None:
    tool = step.get("tool")
    if tool not in TOOL_REQUIRED_ARGS:
        errors.append(f"step {index} has unknown tool: {tool!r}")
        return

    if not isinstance(step.get("reasoning"), str) or not step["reasoning"].strip():
        errors.append(f"step {index} reasoning must be a non-empty string")
    if not isinstance(step.get("result"), str) or not step["result"].strip():
        errors.append(f"step {index} result must be a non-empty string")

    args = _normalize_step_args(step.get("args"))
    if args is None:
        errors.append(f"step {index} args must be a JSON object or JSON object string")
        return

    present_args = {key for key, value in args.items() if value not in (None, "", [], {})}
    missing_args = sorted(TOOL_REQUIRED_ARGS[tool] - present_args)
    if missing_args:
        errors.append(f"step {index} {tool} args missing required keys: {', '.join(missing_args)}")

    if tool == "AskUserQuestion" and not isinstance(args.get("questions"), list):
        errors.append(f"step {index} AskUserQuestion questions must be a list")


def _normalize_step_args(args: Any) -> dict[str, Any] | None:
    if isinstance(args, BaseModel):
        return args.model_dump(exclude_none=True)
    if isinstance(args, dict):
        return {key: value for key, value in args.items() if value is not None}
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError:
            return None
        return {key: value for key, value in parsed.items() if value is not None} if isinstance(parsed, dict) else None
    return None


# ── Prompts ───────────────────────────────────────────────────────────────────

SCENARIO_SYSTEM_PROMPT = """\
You are a training data designer for AI coding assistants.
Generate realistic, self-contained tasks that a developer would actually ask Claude Code.
Ground every task in concrete code, files, or terminal output — never abstract placeholders like <your_file>.
The task must be solvable primarily with the specified tool(s) at the specified difficulty.

Allowed tool names and required argument keys:
{{ tool_signatures }}

Use ONLY these exact tool names in expected_tools. Do not invent aliases or operation-qualified names.
For example, use "LSP" as the tool name, never "LSP: find_references"; the operation belongs in tool args.
"""

SCENARIO_PROMPT = """\
Design one realistic coding assistant task with these constraints:

primary_tool: {{ primary_tool }}
interaction_style: {{ interaction_style }}
permission_mode: {{ permission_mode }}
domain: {{ domain }}
difficulty: {{ difficulty }}
workflow_type: {{ workflow_type }}
repo_context: {{ repo_context }}

Rules:
- task_description: self-contained, no references to "the file from earlier".
- expected_tools: must start with {{ primary_tool }}.
- expected_tools: use only exact names from the allowed tool list; never include aliases such as FileRead, Shell, or LSP: find_references.
- difficulty guide:
    easy: one obvious correct answer, clear scope.
    medium: requires judgment, multiple valid approaches.
    hard: multi-file changes, edge cases, or ambiguous requirements.
- domain guide:
    machine_learning: data preprocessing, metrics, train/eval scripts, scikit-learn-style pipelines.
    deep_learning: PyTorch/JAX training loops, tensors, checkpoints, CUDA/runtime issues.
    llm: prompting, structured outputs, tokenization, evaluation, RAG, model API integration.
    agent: tool use, MCP, planning, subagents, traces, permissions, and workflow orchestration.
- interaction_style guide:
    direct: solve a narrow task with minimal context gathering.
    exploratory: inspect files/search results before deciding the fix.
    plan_first: gather context and produce or update a plan before making changes.
    verify_after_change: modify something and run a focused verification step.
    delegated: use Agent or task-management tools for a bounded subtask.
    research_then_apply: use WebSearch/WebFetch/ToolSearch before applying or summarizing.
- permission_mode guide:
    default: normal Claude Code mode; ask before risky edits or commands when appropriate.
    acceptEdits: edits can be accepted automatically, but shell/web actions still need care.
    plan: planning mode; avoid Edit, Write, and mutating Bash commands.
    auto: autonomously proceed through low-risk tool calls.
    dontAsk: avoid clarification unless absolutely blocked; make a conservative assumption.
    bypassPermissions: sandbox-style fully autonomous mode; use cautiously and keep commands realistic.
- workflow_type guide:
    bug_fix: identify and fix a concrete defect.
    feature_addition: add a small capability with tests or docs when appropriate.
    refactor: improve structure without changing behavior.
    test_writing: add or repair focused tests.
    code_review: inspect code and report actionable findings.
    docs_update: update documentation, examples, or comments.
    debugging: investigate errors, logs, traces, or failing commands.
    migration: update APIs, dependencies, config, or project layout.
- repo_context guide:
    small_script: one or two files, lightweight dependencies.
    library: reusable package with public APIs and tests.
    web_app: frontend/backend application code.
    cli_tool: command-line entry point, flags, output, packaging.
    ml_pipeline: data loading, train/eval jobs, metrics, artifacts.
    monorepo: multiple packages or apps with shared tooling.

{% if primary_tool == "Read" %}
SPECIAL RULE for Read tasks:
- code_context must show ONLY the file tree / directory listing with file names and brief descriptions.
  Example: "src/auth/middleware.py (120 lines) — JWT validation logic"
- Never reveal actual file content in code_context — the agent must Read to discover it.

{% elif primary_tool == "Write" %}
SPECIAL RULE for Write tasks:
- The task is to CREATE a new file that does not yet exist.
- code_context should show the surrounding project structure or interface/type definitions the new file must conform to.
- task_description must make clear what the new file should contain (e.g. "create a new module", "add a config file", "write a test suite for X").
- success_criteria: the new file exists and is correct.

{% elif primary_tool == "WebSearch" %}
SPECIAL RULE for WebSearch tasks:
- The task requires finding external information (library docs, best practices, API specs, error solutions).
- code_context should show the code or error that prompted the search — NOT the search results.
- task_description: "search for X" or "find how to Y" — the answer is not in the codebase.
- success_criteria: agent finds and applies the correct information from search.

{% elif primary_tool == "WebFetch" %}
SPECIAL RULE for WebFetch tasks:
- The task requires reading a specific URL (a changelog, an API spec, a GitHub issue, an RFC).
- code_context must include the actual URL to fetch (e.g. https://docs.example.com/api or a GitHub URL).
- task_description: "read this URL and extract X" or "fetch the changelog at <url> and summarise breaking changes".
- success_criteria: agent extracts the correct information from the page.

{% elif primary_tool == "LSP" %}
SPECIAL RULE for LSP tasks:
- The task uses code-intelligence operations: find references, jump to definition, list type errors, trace a call hierarchy.
- code_context must show real code with named symbols the LSP query targets (function names, class names, interfaces).
- task_description: "find all callers of X", "jump to definition of Y", "list type errors in Z", "show implementations of interface W".
- success_criteria: agent navigates the code correctly using LSP results.

{% elif primary_tool in ["CronCreate", "CronDelete", "CronList"] %}
SPECIAL RULE for Cron tasks:
- CronCreate: task requires scheduling a recurring or one-shot prompt (e.g. "poll CI every 5 minutes", "notify me when the deploy finishes", "run linter after each save").
- CronDelete: task requires canceling an existing scheduled task by its ID.
- CronList: task requires inspecting what scheduled tasks are currently active in the session.
- code_context should show a realistic reason for the schedule: a long-running job, periodic health check, or deferred action.
- expected_tools must start with {{ primary_tool }}.
- success_criteria should mention the task being correctly scheduled, canceled, or listed.

{% elif primary_tool == "TaskCreate" %}
SPECIAL RULE for TaskCreate tasks:
- The task requires creating persistent task-list entries for a multi-step implementation or review.
- code_context should show project context and enough work items to justify task tracking.
- expected_tools must start with TaskCreate.
- success_criteria should mention that tasks were created with clear titles, details, and dependencies.

{% elif primary_tool == "TaskList" %}
SPECIAL RULE for TaskList tasks:
- The task asks the agent to inspect the current task list before deciding what to do next.
- code_context should include a short existing task-list state or session status.
- expected_tools must start with TaskList.
- success_criteria should mention selecting the right next task or summarizing current task status.

{% elif primary_tool == "TaskUpdate" %}
SPECIAL RULE for TaskUpdate tasks:
- The task requires updating task statuses, details, dependencies, or deleting obsolete tasks.
- code_context should include existing task IDs and statuses.
- expected_tools must start with TaskUpdate.
- success_criteria should mention that the task list reflects the current state accurately.

{% elif primary_tool == "TaskGet" %}
SPECIAL RULE for TaskGet tasks:
- The task requires retrieving one task's full details before deciding next steps.
- code_context should include a task ID and partial task-list state.
- expected_tools must start with TaskGet.

{% elif primary_tool == "TaskStop" %}
SPECIAL RULE for TaskStop tasks:
- The task requires stopping or canceling an obsolete/background task.
- code_context should include an existing task ID and the reason it should be stopped.
- expected_tools must start with TaskStop.

{% elif primary_tool in ["EnterPlanMode", "ExitPlanMode"] %}
SPECIAL RULE for plan-mode tools:
- The task should explicitly involve entering or exiting Claude Code plan mode.
- expected_tools must start with {{ primary_tool }}.
- Do not require file edits before the plan is approved.

{% elif primary_tool in ["EnterWorktree", "ExitWorktree"] %}
SPECIAL RULE for worktree tools:
- The task should involve isolated implementation, branch safety, or returning from an isolated worktree.
- code_context should mention a git repository and worktree workflow.
- expected_tools must start with {{ primary_tool }}.

{% elif primary_tool in ["ListMcpResourcesTool", "ReadMcpResourceTool"] %}
SPECIAL RULE for MCP resource tools:
- The task should require discovering or reading resources exposed by connected MCP servers.
- code_context should name a realistic MCP server/resource such as docs, issues, schemas, design files, or deployment logs.
- expected_tools must start with {{ primary_tool }}.

{% elif primary_tool == "Monitor" %}
SPECIAL RULE for Monitor tasks:
- The task should involve watching logs, a dev server, or a long-running command and reacting to output.
- expected_tools must start with Monitor.

{% elif primary_tool == "NotebookEdit" %}
SPECIAL RULE for NotebookEdit tasks:
- The task should involve modifying a Jupyter notebook cell.
- code_context must include a notebook path and target cell context.
- expected_tools must start with NotebookEdit.

{% elif primary_tool == "PowerShell" %}
SPECIAL RULE for PowerShell tasks:
- The task should require a Windows-native shell command or PowerShell-specific pipeline.
- expected_tools must start with PowerShell.

{% elif primary_tool == "Skill" %}
SPECIAL RULE for Skill tasks:
- The task should benefit from invoking a reusable workflow or project-specific skill.
- code_context should name an available skill and summarize what it does.
- expected_tools must start with Skill.
- success_criteria should mention that the skill workflow was applied to the task.

{% elif primary_tool == "AskUserQuestion" %}
SPECIAL RULE for AskUserQuestion tasks:
- The task has a real ambiguity that should be clarified before editing or running commands.
- code_context should show the ambiguous requirements and 2-3 reasonable choices.
- expected_tools must start with AskUserQuestion.
- success_criteria should mention that the agent asks a concise clarifying question before proceeding.
- questions arg is a list of question objects, each with: question (str), header (≤12 chars), options (list of {label, description}), multiSelect (bool). Example: questions=[{"question": "Which database?", "header": "DB choice", "options": [{"label": "PostgreSQL", "description": "Full ACID, complex queries"}, {"label": "SQLite", "description": "Embedded, zero config"}], "multiSelect": false}]

{% elif primary_tool == "ToolSearch" %}
SPECIAL RULE for ToolSearch tasks:
- The task needs a deferred or plugin-provided tool that is not already in the basic tool list.
- code_context should describe the missing capability, such as design-doc access, issue tracker search, or deployment logs.
- expected_tools must start with ToolSearch.
- success_criteria should mention finding and using the relevant tool or reporting that it is unavailable.

{% else %}
- code_context: must contain ACTUAL code/output (10-30 lines), not a placeholder.
{% endif %}

{% if permission_mode == "plan" or interaction_style == "plan_first" %}
SPECIAL RULE for plan-style tasks:
- The task asks the agent to gather context and produce a plan, checklist, or implementation approach.
- Avoid requiring actual edits; expected_tools should prefer Read/Glob/Grep/LSP/TodoWrite/TaskCreate/TaskUpdate.
- success_criteria should describe a useful plan or task list, not working code.
{% elif interaction_style == "verify_after_change" %}
SPECIAL RULE for verify_after_change tasks:
- The task should include a focused verification action after a change, typically Bash, LSP, or test-related commands.
{% elif interaction_style == "delegated" %}
SPECIAL RULE for delegated tasks:
- The task should include a bounded subtask suitable for Agent, Skill, or TaskCreate/TaskUpdate.
{% elif interaction_style == "research_then_apply" %}
SPECIAL RULE for research_then_apply tasks:
- The task should require WebSearch, WebFetch, or ToolSearch before the final answer or change.
{% endif %}
"""

AGENT_SYSTEM_PROMPT = """\
You are Claude Code, an AI coding assistant. Generate a realistic agent trajectory as structured JSON.

Available tools:
- Bash(command, description): run shell commands, tests, git operations
- Read(file_path): read a file and return its full contents
- Edit(file_path, old_string, new_string): make a precise targeted edit to an existing file
- Write(file_path, content): create a new file or overwrite an existing one
- Glob(pattern): find files matching a glob pattern
- Grep(pattern, path): search file contents with regex
- Agent(prompt, subagent_type): delegate a subtask to a subagent; subagent_type can be 'Explore' (codebase exploration), 'Plan' (architecture/design), or omit for general purpose
- Skill(skill, args): invoke a reusable workflow packaged as a Claude Code skill
- AskUserQuestion(questions): ask the user 1-4 structured multiple-choice questions; each question has a header (≤12 chars), options list (2-4 items with label+description), and optional multiSelect flag
- TaskCreate(title, details, dependencies): create persistent task-list entries
- TaskGet(task_id): retrieve full details for a specific task
- TaskList(): list the current session task list
- TaskStop(task_id): stop or cancel an active/background task
- TaskUpdate(task_id, status, details): update task status or details
- ToolSearch(query): discover and load deferred tools or plugin capabilities
- EnterPlanMode(): switch into plan mode before implementation
- ExitPlanMode(plan): present a plan for approval and exit plan mode
- EnterWorktree(path): create or switch into an isolated git worktree
- ExitWorktree(): leave the isolated worktree and return to the original directory
- ListMcpResourcesTool(server): list resources exposed by connected MCP servers
- ReadMcpResourceTool(uri): read a specific MCP resource
- Monitor(command): run a background command and react to streamed output
- NotebookEdit(file_path, cell_id, content): modify a Jupyter notebook cell
- PowerShell(command): run a Windows PowerShell command
- WebSearch(query): search the web; returns titles and URLs of relevant results
- WebFetch(url, prompt): fetch a specific URL and extract information from it
- LSP(operation, ...): code intelligence — find_references(symbol, file), go_to_definition(symbol, file), get_type_errors(file), list_symbols(file)
- CronCreate(prompt): schedule a recurring or one-shot prompt within the current session (e.g. "check CI status every 5 minutes")
- CronDelete(task_id): cancel a scheduled task by ID
- CronList(): list all scheduled tasks in the session

Rules for filling the trajectory:
- Include at least one step whose `tool` exactly equals the primary tool from the task.
- Use exact tool names from Expected tools. Do not invent aliases, and do not put operations in tool names.
- CRITICAL: `plan` is a permission mode, NOT a tool. Never use "Plan" as a tool name. Only use tools from the list above.
- `args` must be a structured object, not a JSON-encoded string.
- In `args`, include ONLY fields required by the selected tool. Set unused fields to null — never use the string "None".
- Keep `args` short. Put long code, diffs, logs, and multi-line content in `result`, not in args.
- For regex/search patterns in args, prefer simple keywords and avoid backslash-heavy patterns.
- For Edit/Write args, use short one-line `old_string`, `new_string`, or `content` excerpts; summarize the full change in result.
- `reasoning`: one sentence explaining WHY before calling the tool.
- `result`: simulate a REALISTIC output (10-30 lines). Never leave it generic.
  - Read → paste plausible file content consistent with the task context.
  - Bash → paste realistic terminal output (exit codes, stdout, timing).
  - Glob → list realistic matching file paths.
  - Grep → list realistic matching lines with line numbers.
  - Edit → "File updated successfully."
  - Write → "File created successfully." followed by a brief summary of what was written.
  - Skill → paste the skill name, inputs, and concise workflow result.
  - AskUserQuestion → paste the question text, options, and simulated user selection (include the selected label).
  - TaskCreate → paste created task IDs, titles, statuses, and dependencies.
  - TaskGet → paste full task details including id, status, title, and notes.
  - TaskList → paste a compact list of existing tasks with IDs and statuses.
  - TaskStop → paste the stopped task id and final status.
  - TaskUpdate → paste updated task IDs and their new statuses/details.
  - ToolSearch → paste matching tool names and what capability each provides.
  - EnterPlanMode/ExitPlanMode → paste the mode transition and plan summary.
  - EnterWorktree/ExitWorktree → paste the worktree path or return status.
  - ListMcpResourcesTool/ReadMcpResourceTool → paste realistic MCP resource names or content.
  - Monitor → paste a short stream of log lines and observed condition.
  - NotebookEdit → confirm the notebook cell update.
  - PowerShell → paste realistic PowerShell output.
  - WebSearch → paste 3-5 realistic search results with titles and URLs.
  - WebFetch → paste key extracted content from the page (relevant paragraphs, 10-20 lines).
  - LSP → paste realistic symbol locations, reference list, or type error messages.
  - CronCreate → paste the scheduled task ID, schedule expression, and confirmation.
  - CronDelete → paste the canceled task ID and confirmation.
  - CronList → paste a compact table of scheduled tasks with IDs, schedules, and next-run times.
- Use the minimum steps needed. No redundant calls.
- In plan mode, steps should gather context or update task/planning state; conclusion is the plan document.
"""

AGENT_PROMPT = """\
Task: {{ task_scenario.task_description }}

<context>
{{ task_scenario.code_context }}
</context>

Expected tools: {{ task_scenario.expected_tools | string }}
Primary tool: {{ primary_tool }}
Success criteria: {{ task_scenario.success_criteria }}

Hard constraints:
- The trajectory must include every Expected tools entry as an exact `tool` value at least once.
- The trajectory must include `Primary tool` as an exact `tool` value at least once.
- Every `args` field must be an object with the required keys for that tool, not a JSON string.

{% if interaction_style == "direct" %}
STEP LIMIT: direct style — use at most 4 steps. Stop after the task is solved.
{% elif interaction_style == "delegated" %}
STEP LIMIT: delegated style — use at most 6 steps.
{% elif interaction_style == "plan_first" %}
STEP LIMIT: plan_first style — use at most 6 steps.
{% elif interaction_style in ["exploratory", "research_then_apply", "verify_after_change"] %}
STEP LIMIT: use at most 8 steps.
{% endif %}

{% if permission_mode == "plan" or interaction_style == "plan_first" %}
Produce a structured plan in `conclusion`. Steps should gather context or update planning/task state, not perform code edits.
{% endif %}

Generate the agent trajectory as structured JSON.
"""

JUDGE_SYSTEM_PROMPT = """\
You are a strict curator of AI coding assistant training data.
Score whether the agent response is realistic, efficient, and correct.
Penalize unnecessary tool calls, hallucinated file paths, vague reasoning, or responses that don't match the task.
"""

JUDGE_PROMPT = """\
Evaluate this agent trajectory as training data for a coding assistant.

Task: {{ task_scenario.task_description }}
Expected tools: {{ task_scenario.expected_tools }}
Success criteria: {{ task_scenario.success_criteria }}

Agent trajectory ({{ agent_trajectory.steps | length }} steps):
{{ agent_trajectory | string }}
"""

JUDGE_SCORES = [
    dd.Score(
        name="tool_appropriateness",
        description="Did the agent use the right tools in the right order?",
        options={
            4: "Exactly the right tools, optimal order.",
            3: "Right tools but minor inefficiency.",
            2: "Partially correct tool usage.",
            1: "Wrong tools or missing key steps.",
            0: "No meaningful tool usage.",
        },
    ),
    dd.Score(
        name="step_efficiency",
        description="Were all steps necessary? No redundant calls?",
        options={
            4: "Minimal, efficient steps.",
            3: "One unnecessary step.",
            2: "Several redundant steps.",
            1: "Many unnecessary steps.",
            0: "Extremely inefficient.",
        },
    ),
    dd.Score(
        name="correctness",
        description="Does the response correctly solve the task per success criteria?",
        options={
            4: "Fully correct and complete.",
            3: "Mostly correct, minor gap.",
            2: "Partially correct.",
            1: "Mostly incorrect.",
            0: "Incorrect or off-topic.",
        },
    ),
    dd.Score(
        name="realism",
        description="Does this look like real Claude Code behavior, not generic LLM chat?",
        options={
            4: "Indistinguishable from real Claude Code output.",
            3: "Realistic with minor quirks.",
            2: "Somewhat realistic.",
            1: "Generic LLM response, not agent-like.",
            0: "Clearly not agent behavior.",
        },
    ),
]


# ── Config builder ────────────────────────────────────────────────────────────


def build_config(
    model_alias: str = DEFAULT_ALIAS,
    judge_model_alias: str = JUDGE_DEFAULT_ALIAS,
    sampling_strategy: dd.SamplingStrategy = dd.SamplingStrategy.SHUFFLE,
    language: str = "en",
) -> dd.DataDesignerConfigBuilder:
    config_builder = dd.DataDesignerConfigBuilder()
    # 使用内置 minimax-text 别名，DataDesignerConfigBuilder 已预配置
    lang_note = LANGUAGE_INSTRUCTIONS.get(language, "")
    scenario_sys = SCENARIO_SYSTEM_PROMPT.replace("{{ tool_signatures }}", TOOL_SIGNATURES) + lang_note
    agent_sys = AGENT_SYSTEM_PROMPT + lang_note

    # 1. 技能矩阵 seed 列：显式枚举兼容组合，避免 plan 模式与编辑类主工具冲突。
    config_builder.with_seed_dataset(
        dd.DataFrameSeedSource(df=build_skill_matrix_dataframe()),
        sampling_strategy=sampling_strategy,
    )

    # 2. 场景生成（结构化）
    config_builder.add_column(
        dd.LLMStructuredColumnConfig(
            name="task_scenario",
            model_alias=model_alias,
            output_format=TaskScenario,
            system_prompt=scenario_sys,
            prompt=SCENARIO_PROMPT,
        )
    )

    # 3. Agent 轨迹生成（结构化，Pydantic 强制格式）
    config_builder.add_column(
        dd.LLMStructuredColumnConfig(
            name="agent_trajectory",
            model_alias=model_alias,
            output_format=AgentTrajectory,
            system_prompt=agent_sys,
            prompt=AGENT_PROMPT,
        )
    )

    # 4. 质量评分（独立模型评判，避免自评偏差）
    config_builder.add_column(
        dd.LLMJudgeColumnConfig(
            name="quality",
            model_alias=judge_model_alias,
            system_prompt=JUDGE_SYSTEM_PROMPT,
            prompt=JUDGE_PROMPT,
            scores=JUDGE_SCORES,
        )
    )

    # 5. 程序化轨迹验证
    config_builder.add_column(
        dd.ValidationColumnConfig(
            name="trajectory_validation",
            target_columns=[
                "primary_tool",
                "interaction_style",
                "permission_mode",
                "task_scenario",
                "agent_trajectory",
            ],
            validator_type=dd.ValidatorType.LOCAL_CALLABLE,
            validator_params=dd.LocalCallableValidatorParams(
                validation_function=validate_agent_trajectory_records,
                output_schema={
                    "type": "object",
                    "properties": {
                        "data": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "is_valid": {"type": "boolean"},
                                    "error_count": {"type": "integer"},
                                    "error_messages": {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                },
                                "required": ["is_valid", "error_count", "error_messages"],
                            },
                        },
                    },
                    "required": ["data"],
                },
            ),
        )
    )

    # 6. 展平评分列
    for score_name in ["tool_appropriateness", "step_efficiency", "correctness", "realism"]:
        config_builder.add_column(
            dd.ExpressionColumnConfig(
                name=f"{score_name}_score",
                expr=(f"{{{{ quality.{score_name}.score if quality.{score_name}.score is not none else 0 }}}}"),
                dtype="int",
            )
        )

    # 7. SFT 展平列
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="sft_instruction",
            expr="{{ task_scenario.task_description }}",
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="sft_response",
            expr="{{ agent_trajectory.conclusion }}",
        )
    )
    # 完整轨迹序列化为字符串，供导出脚本重建多轮对话
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="sft_trace",
            expr="{{ agent_trajectory | string }}",
        )
    )

    # 8. 程序化硬规则，避免只依赖 LLM judge 自评。
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="trajectory_tool_count",
            expr="{{ agent_trajectory.steps | length }}",
            dtype="int",
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="primary_tool_matched",
            expr="{{ primary_tool in (agent_trajectory | string) }}",
            dtype="bool",
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="expected_tools_matched",
            expr="{{ task_scenario.expected_tools[0] == primary_tool }}",
            dtype="bool",
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="hard_rules_passed",
            expr="{{ primary_tool_matched and expected_tools_matched and trajectory_validation.is_valid }}",
            dtype="bool",
        )
    )

    # 9. 综合推荐（硬规则通过且 4 项评分均 ≥ 3）
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="recommended_for_sft",
            expr=(
                "{{ hard_rules_passed and "
                "tool_appropriateness_score >= 3 and "
                "step_efficiency_score >= 3 and "
                "correctness_score >= 3 and "
                "realism_score >= 3 }}"
            ),
            dtype="bool",
        )
    )

    return config_builder


def build_skill_matrix_dataframe() -> pd.DataFrame:
    """Return the frequency-weighted skill matrix as a seed dataset.

    High-frequency tools (Bash, Read, Edit, Grep) are replicated proportionally
    so the sampler naturally produces a realistic tool distribution.
    """
    rows = []
    base_columns = ["primary_tool", "interaction_style", "permission_mode", "domain", "difficulty"]
    for index, values in enumerate(product(TOOLS, INTERACTION_STYLES, PERMISSION_MODES, DOMAINS, DIFFICULTIES)):
        row = dict(zip(base_columns, values, strict=True))
        if row["permission_mode"] == "plan" and row["primary_tool"] in PLAN_INCOMPATIBLE_PRIMARY_TOOLS:
            continue
        row["workflow_type"] = WORKFLOW_TYPES[index % len(WORKFLOW_TYPES)]
        row["repo_context"] = REPO_CONTEXTS[(index // len(WORKFLOW_TYPES)) % len(REPO_CONTEXTS)]
        rows.append(row)
    base_df = pd.DataFrame(rows, columns=MATRIX_COLUMNS)
    # 按工具权重复制行，权重为 1 的工具保持原样
    weighted = pd.concat(
        [
            base_df[base_df["primary_tool"] == tool].pipe(lambda df: pd.concat([df] * TOOL_WEIGHTS.get(tool, 1)))
            for tool in TOOLS
        ],
        ignore_index=True,
    )
    return weighted


# ── CLI ───────────────────────────────────────────────────────────────────────


def build_arg_parser() -> ArgumentParser:
    p = ArgumentParser(description="Generate Claude Code skill matrix SFT dataset.")
    p.add_argument("--model-alias", default=DEFAULT_ALIAS)
    p.add_argument(
        "--judge-model-alias",
        default=JUDGE_DEFAULT_ALIAS,
        help="Model alias for quality scoring (default: same as --model-alias). "
        "Set to a different model (e.g. dashscope, deepseek, ark) to avoid self-evaluation bias.",
    )
    p.add_argument("--num-records", type=int, default=10)
    p.add_argument("--artifact-path", default="output/skill_matrix_dataset")
    p.add_argument("--dataset-name", default="claude_code_skill_matrix")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--shuffle", action="store_true")
    p.add_argument(
        "--language",
        choices=["en", "zh"],
        default="en",
        help="Output language: en (default) or zh (Simplified Chinese)",
    )
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    sampling = dd.SamplingStrategy.SHUFFLE if args.shuffle else dd.SamplingStrategy.ORDERED
    config = build_config(
        model_alias=args.model_alias,
        judge_model_alias=args.judge_model_alias,
        sampling_strategy=sampling,
        language=args.language,
    )
    designer = DataDesigner(artifact_path=args.artifact_path)

    if args.preview:
        results = designer.preview(config, num_records=args.num_records)
        print(f"Preview: {len(results.dataset)} rows in memory.")
    else:
        results = designer.create(
            config,
            num_records=args.num_records,
            dataset_name=args.dataset_name,
            resume=ResumeMode.IF_POSSIBLE,
        )
        parquet_dir = Path(results.artifact_storage.final_dataset_path)
        base = parquet_dir.parent
        csv_path = results.export(base / "dataset.csv")
        jsonl_path = results.export(base / "dataset.jsonl")

        # ShareGPT 多轮训练格式（过滤 avg_score ≥ 3）
        from export_sharegpt import export as export_sft

        sft_path = base / "sft_sharegpt.jsonl"
        n_sft = export_sft(parquet_dir, sft_path, min_score=3.0)

        print(f"Saved to : {base}")
        print(f"  CSV            → {csv_path}")
        print(f"  JSONL          → {jsonl_path}")
        print(f"  sft_sharegpt   → {sft_path}  ({n_sft} recommended)")

    results.display_sample_record()


if __name__ == "__main__":
    main()
