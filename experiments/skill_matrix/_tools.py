# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""共享工具定义、Pydantic schema 和轨迹校验函数。"""

from __future__ import annotations

import json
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
]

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

# 每个工具的完整参数列表（required + optional），用于生成精确的 per-tool schema。
TOOL_ALL_ARGS: dict[str, list[str]] = {
    "Bash": ["command", "description"],
    "Read": ["file_path"],
    "Edit": ["file_path", "old_string", "new_string"],
    "Write": ["file_path", "content"],
    "Glob": ["pattern", "path"],
    "Grep": ["pattern", "path"],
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
    "PowerShell": ["command", "description"],
    "WebSearch": ["query"],
    "WebFetch": ["url"],
    "LSP": ["operation", "symbol"],
    "CronCreate": ["prompt"],
    "CronDelete": ["task_id"],
    "CronList": [],
}

# ── Pydantic schema ───────────────────────────────────────────────────────────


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

    for i, step in enumerate(steps, 1):
        if not isinstance(step, dict):
            errors.append(f"step {i} must be a dict")
            continue
        _validate_step(i, step, errors)

    if not isinstance(agent_trajectory.get("conclusion"), str) or not agent_trajectory["conclusion"].strip():
        errors.append("agent_trajectory.conclusion must be a non-empty string")

    return errors


def _validate_step(index: int, step: dict[str, Any], errors: list[str]) -> None:
    tool = step.get("tool")
    if tool not in TOOL_REQUIRED_ARGS:
        errors.append(f"step {index} has unknown tool: {tool!r}")
        return
    if not isinstance(step.get("reasoning"), str) or not step["reasoning"].strip():
        errors.append(f"step {index} reasoning must be a non-empty string")
    if not isinstance(step.get("result"), str) or not step["result"].strip():
        errors.append(f"step {index} result must be a non-empty string")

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
