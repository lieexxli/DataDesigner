# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""共享工具定义、Pydantic schema 和轨迹校验函数。"""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

# ── 工具定义 ──────────────────────────────────────────────────────────────────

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
    "ScheduleWakeup",
]


def _is_known_tool(tool: str | None) -> bool:
    return tool in TOOL_REQUIRED_ARGS or (isinstance(tool, str) and tool.startswith("mcp__"))


# 这些工具本身不产生实质性输出，result 为空是正常行为，不应触发校验错误。
_TOOLS_WITH_OPTIONAL_RESULT: frozenset[str] = frozenset(
    {
        "ToolSearch",
        "EnterPlanMode",
        "ExitPlanMode",
        "EnterWorktree",
        "ExitWorktree",
        "TaskList",
        "ListMcpResourcesTool",
        "ScheduleWakeup",
    }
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
    "ScheduleWakeup": {"delaySeconds", "prompt", "reason"},
}

TOOL_SIGNATURES = "\n".join(
    f"- {tool}({', '.join(sorted(TOOL_REQUIRED_ARGS[tool])) if TOOL_REQUIRED_ARGS[tool] else 'no required args'})"
    for tool in TOOLS
)

# 每个工具的完整参数列表（required + optional），用于生成精确的 per-tool schema。
TOOL_ALL_ARGS: dict[str, list[str]] = {
    "Bash": ["command", "description", "timeout_ms", "workdir"],
    "Read": ["file_path", "offset", "limit"],
    "Edit": ["file_path", "old_string", "new_string", "replace_all"],
    "Write": ["file_path", "content"],
    "Glob": ["pattern", "path"],
    "Grep": ["pattern", "path", "glob", "output_mode", "context", "multiline", "case_insensitive"],
    "Agent": ["prompt", "subagent_type"],
    "Skill": ["skill"],
    "AskUserQuestion": ["questions"],
    "TaskCreate": ["title", "details", "dependencies"],
    "TaskGet": ["task_id"],
    "TaskList": [],
    "TaskStop": ["task_id"],
    "TaskUpdate": ["task_id", "status"],
    "ToolSearch": ["query"],
    "EnterPlanMode": [],
    "ExitPlanMode": ["plan"],
    "EnterWorktree": [],
    "ExitWorktree": [],
    "ListMcpResourcesTool": [],
    "ReadMcpResourceTool": ["server", "uri"],
    "Monitor": ["command"],
    "NotebookEdit": ["file_path", "cell_id"],
    "PowerShell": ["command", "description", "timeout_ms", "workdir"],
    "WebSearch": ["query"],
    "WebFetch": ["url"],
    "LSP": ["operation", "symbol"],
    "CronCreate": ["prompt"],
    "CronDelete": ["task_id"],
    "CronList": [],
    "ScheduleWakeup": ["delaySeconds", "prompt", "reason"],
}

# ── Pydantic schema ───────────────────────────────────────────────────────────


class ToolArgs(BaseModel):
    command: str | None = None
    description: str | None = None
    timeout_ms: int | None = None
    workdir: str | None = None
    file_path: str | None = None
    offset: int | None = None
    limit: int | None = None
    old_string: str | None = None
    new_string: str | None = None
    replace_all: bool | None = None
    content: str | None = None
    pattern: str | None = None
    path: str | None = None
    glob: str | None = None
    output_mode: str | None = None
    context: int | None = None
    multiline: bool | None = None
    case_insensitive: bool | None = None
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
    reasoning: str = Field(..., description="One sentence: why this tool is being called.")
    tool: str = Field(..., description="Exact tool name from the allowed list.")
    args: ToolArgs = Field(default_factory=ToolArgs, description="Tool arguments.")
    result: str = Field(..., description="Tool output, summarized to ≤20 lines if longer.")


# ── 轨迹校验 ──────────────────────────────────────────────────────────────────


def validate_agent_trajectory_records(df: pd.DataFrame) -> pd.DataFrame:
    outputs = []
    for row in df.to_dict(orient="records"):
        errors = _validate_row(row)
        outputs.append({"is_valid": not errors, "error_count": len(errors), "error_messages": errors})
    return pd.DataFrame(outputs)


def _validate_row(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []

    agent_trajectory = row.get("agent_trajectory")
    if not isinstance(agent_trajectory, dict):
        errors.append("agent_trajectory must be a dict")
        return errors

    steps = agent_trajectory.get("steps", [])
    if hasattr(steps, "tolist"):
        steps = steps.tolist()
    if not isinstance(steps, list) or not steps:
        errors.append("agent_trajectory.steps must be a non-empty list")
        return errors

    has_source_actions = bool(row.get("exchanges_json"))
    for i, step in enumerate(steps, 1):
        if not isinstance(step, dict):
            errors.append(f"step {i} must be a dict")
            continue
        if has_source_actions:
            _validate_distilled_step_metadata(i, step, errors)
        else:
            _validate_step(i, step, errors)

    if not isinstance(agent_trajectory.get("conclusion"), str) or not agent_trajectory["conclusion"].strip():
        errors.append("agent_trajectory.conclusion must be a non-empty string")

    _validate_source_alignment(row, steps, errors)

    return errors


def _validate_source_alignment(row: dict[str, Any], steps: list[Any], errors: list[str]) -> None:
    exchanges_json = row.get("exchanges_json")
    if not exchanges_json:
        return
    try:
        exchanges = json.loads(exchanges_json) if isinstance(exchanges_json, str) else exchanges_json
    except json.JSONDecodeError:
        errors.append("exchanges_json must be valid JSON")
        return
    if not isinstance(exchanges, list):
        errors.append("exchanges_json must be a list")
        return

    expected_num_tools = row.get("num_tools")
    if expected_num_tools is not None and len(steps) != int(expected_num_tools):
        errors.append(f"step count mismatch: source has {expected_num_tools}, distilled has {len(steps)}")
    if len(steps) != len(exchanges):
        errors.append(f"step count mismatch: exchanges_json has {len(exchanges)}, distilled has {len(steps)}")
        return

    for index, (source, step) in enumerate(zip(exchanges, steps, strict=True), 1):
        if not isinstance(source, dict) or not isinstance(step, dict):
            continue
        source_tool = source.get("tool")
        step_tool = step.get("tool")
        if source_tool != step_tool:
            errors.append(f"step {index} tool mismatch: source {source_tool!r}, distilled {step_tool!r}")
            continue
        _validate_source_step(index, source, errors)


_HOME_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\b[A-Z]:[\\/]+Users[\\/]+(?:<USER>|[^\\/\s\"']+)[\\/]+"),
    re.compile(r"(?i)(?<!\S)/c/Users/(?:<USER>|[^/\s\"']+)/"),
    re.compile(r"(?i)(?<!\S)/home/(?:<USER>|[^/\s\"']+)/"),
)


def normalize_home_paths(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: normalize_home_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize_home_paths(v) for v in value]
    if not isinstance(value, str):
        return value
    normalized = value.replace("\\", "/")
    for pattern in _HOME_PATH_PATTERNS:
        normalized = pattern.sub("~/", normalized)
    return normalized.replace("<USER>", "user").replace("<REDACTED>", "$API_KEY")


def _validate_step(index: int, step: dict[str, Any], errors: list[str]) -> None:
    tool = step.get("tool")
    if not _is_known_tool(tool):
        errors.append(f"step {index} has unknown tool: {tool!r}")
        return
    if not isinstance(step.get("reasoning"), str) or not step["reasoning"].strip():
        errors.append(f"step {index} reasoning must be a non-empty string")
    if not isinstance(step.get("result"), str) or not step["result"].strip():
        errors.append(f"step {index} result must be a non-empty string")

    if tool not in TOOL_REQUIRED_ARGS:
        return  # mcp__* — skip args validation
    args = _normalize_args(step.get("args"))
    if args is None:
        errors.append(f"step {index} args must be a JSON object")
        return
    present = {k for k, v in args.items() if v not in (None, "", [], {})}
    missing = sorted(TOOL_REQUIRED_ARGS[tool] - present)
    if missing:
        errors.append(f"step {index} {tool} missing required args: {', '.join(missing)}")
    if tool == "AskUserQuestion" and not isinstance(args.get("questions"), list):
        errors.append(f"step {index} AskUserQuestion.questions must be a list")


def _validate_distilled_step_metadata(index: int, step: dict[str, Any], errors: list[str]) -> None:
    tool = step.get("tool")
    if not _is_known_tool(tool):
        errors.append(f"step {index} has unknown tool: {tool!r}")
    if not isinstance(step.get("reasoning"), str) or not step["reasoning"].strip():
        errors.append(f"step {index} reasoning must be a non-empty string")


def _validate_source_step(index: int, step: dict[str, Any], errors: list[str]) -> None:
    tool = step.get("tool")
    if not _is_known_tool(tool):
        errors.append(f"source step {index} has unknown tool: {tool!r}")
        return
    if tool not in _TOOLS_WITH_OPTIONAL_RESULT:
        if not isinstance(step.get("result"), str) or not step["result"].strip():
            errors.append(f"source step {index} result must be a non-empty string")
    if tool not in TOOL_REQUIRED_ARGS:
        return  # mcp__* — skip args validation
    args = _normalize_args(step.get("args"))
    if args is None:
        errors.append(f"source step {index} args must be a JSON object")
        return
    present = {k for k, v in args.items() if v not in (None, "", [], {})}
    missing = sorted(TOOL_REQUIRED_ARGS[tool] - present)
    if missing:
        errors.append(f"source step {index} {tool} missing required args: {', '.join(missing)}")


def _normalize_args(args: Any) -> dict[str, Any] | None:
    if isinstance(args, BaseModel):
        return args.model_dump(exclude_none=True)
    if isinstance(args, dict):
        return {k: v for k, v in args.items() if v is not None}
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError:
            return None
        return {k: v for k, v in parsed.items() if v is not None} if isinstance(parsed, dict) else None
    return None
