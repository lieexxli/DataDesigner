# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""将 DataDesigner 输出转换为 OpenAI-compatible Claude Code next-action SFT JSONL。

每条导出样本训练一个决策点：
conversation state -> next Claude-Code-style assistant action.

Run:
    uv run export_sft.py
    uv run export_sft.py --input output/distilled/0513_1631 --min-score 3.0
"""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import pandas as pd
from _tools import TOOL_ALL_ARGS, TOOL_REQUIRED_ARGS

SYSTEM_PROMPT = (
    "You are Claude Code, an AI coding assistant. "
    "You have access to tools: Bash, Read, Edit, Write, Glob, Grep, Agent, Skill, AskUserQuestion, "
    "TaskCreate, TaskGet, TaskList, TaskStop, TaskUpdate, ToolSearch, "
    "EnterPlanMode, ExitPlanMode, EnterWorktree, ExitWorktree, ListMcpResourcesTool, "
    "ReadMcpResourceTool, Monitor, NotebookEdit, PowerShell, WebSearch, WebFetch, LSP, "
    "CronCreate, CronDelete, CronList. "
    "Think step by step. Use the minimum tools necessary."
)

# 蒸馏管道的评分列（distill_traces.py）
SCORE_COLS = [
    "faithfulness_score",
    "standalone_score",
    "reasoning_quality_score",
    "training_utility_score",
]

# 每个参数的类型和语义描述，供 per-tool schema 引用。
_ARG_PROPERTIES: dict[str, dict[str, Any]] = {
    "command": {"type": "string", "description": "Shell command to execute."},
    "description": {"type": "string", "description": "Human-readable description of the command."},
    "file_path": {"type": "string", "description": "Absolute path to the file."},
    "old_string": {"type": "string", "description": "Exact string to replace (must be unique in the file)."},
    "new_string": {"type": "string", "description": "Replacement string."},
    "content": {"type": "string", "description": "File content to write."},
    "pattern": {"type": "string", "description": "Glob or regex pattern."},
    "path": {"type": "string", "description": "Directory or file path to operate on."},
    "prompt": {"type": "string", "description": "Task prompt for the agent or cron job."},
    "subagent_type": {"type": "string", "description": "Agent type to spawn (e.g. 'general-purpose')."},
    "skill": {"type": "string", "description": "Skill name to invoke."},
    "questions": {"type": "array", "items": {"type": "object"}, "description": "Questions to present to the user."},
    "title": {"type": "string", "description": "Task title."},
    "details": {"type": "string", "description": "Task description and acceptance criteria."},
    "dependencies": {"type": "array", "items": {"type": "string"}, "description": "Task IDs this task depends on."},
    "task_id": {"type": "string", "description": "Unique task identifier."},
    "status": {"type": "string", "description": "New task status (e.g. 'completed', 'in_progress')."},
    "plan": {"type": "string", "description": "Implementation plan to exit plan mode with."},
    "server": {"type": "string", "description": "MCP server name."},
    "uri": {"type": "string", "description": "MCP resource URI."},
    "cell_id": {"type": "string", "description": "Notebook cell ID to edit."},
    "url": {"type": "string", "description": "URL to fetch."},
    "query": {"type": "string", "description": "Search or tool lookup query."},
    "operation": {"type": "string", "description": "LSP operation type (e.g. 'definition', 'references')."},
    "symbol": {"type": "string", "description": "Symbol name for LSP lookup."},
}

# 每个工具只暴露自己实际使用的参数，避免 schema 噪声。
OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": tool,
            "description": f"Claude Code {tool} tool.",
            "parameters": {
                "type": "object",
                "properties": {
                    arg: _ARG_PROPERTIES[arg] for arg in TOOL_ALL_ARGS.get(tool, []) if arg in _ARG_PROPERTIES
                },
                "required": sorted(TOOL_REQUIRED_ARGS[tool]),
            },
        },
    }
    for tool in TOOL_REQUIRED_ARGS
]


def _to_json_safe(obj: Any) -> Any:
    """递归将 ndarray / pyarrow 等非 JSON 可序列化类型转为原生 Python 对象。"""
    if isinstance(obj, dict):
        return {k: _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if hasattr(obj, "tolist"):
        return _to_json_safe(obj.tolist())
    try:
        import math

        if isinstance(obj, float) and math.isnan(obj):
            return None
    except Exception:
        pass
    return obj


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value in ("None", ""):
        return True
    if isinstance(value, float):
        import math

        return math.isnan(value)
    return False


def normalize_tool_args(args: Any) -> dict[str, Any]:
    """Return tool args as a JSON object for stable export."""
    if isinstance(args, dict):
        return _to_json_safe({k: v for k, v in args.items() if not _is_empty(v)})
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError:
            return {"raw": args}
        return _to_json_safe(parsed) if isinstance(parsed, dict) else {"value": _to_json_safe(parsed)}
    return {"value": _to_json_safe(args)}


def _score_metadata(row: dict) -> dict[str, Any]:
    scores = [row.get(c, 0) for c in SCORE_COLS]
    avg_score = round(sum(scores) / len(scores), 2) if scores else 0.0
    return {
        "avg_score": avg_score,
        "hard_rules_passed": row.get("hard_rules_passed", False),
        "session_file": row.get("session_file", ""),
        "project": row.get("project", ""),
        **{c: row.get(c, 0) for c in SCORE_COLS},
    }


def _load_trajectory(row: dict) -> dict | None:
    traj = row.get("distilled_trajectory") or row.get("agent_trajectory")
    if isinstance(traj, str):
        try:
            traj = json.loads(traj)
        except Exception:
            return None
    return traj if isinstance(traj, dict) else None


def _tool_call_id(index: int) -> str:
    return f"call_{index}"


def _tool_call_message(step: dict, index: int) -> dict[str, Any]:
    reasoning = str(step.get("reasoning", "")).strip()
    args = normalize_tool_args(step.get("args", {}))
    return {
        "role": "assistant",
        "content": reasoning,
        "tool_calls": [
            {
                "id": _tool_call_id(index),
                "type": "function",
                "function": {
                    "name": step.get("tool"),
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        ],
    }


def _tool_result_message(step: dict, index: int) -> dict[str, str]:
    return {"role": "tool", "tool_call_id": _tool_call_id(index), "content": str(step.get("result", ""))}


def _base_messages(row: dict, traj: dict) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": traj.get("task_description") or row.get("sft_instruction", "")},
    ]


def row_to_next_action_records(row: dict) -> list[dict]:
    """将一行蒸馏轨迹展开为多个 next-action SFT 样本。"""
    traj = _load_trajectory(row)
    if not traj:
        return []
    steps = traj.get("steps", [])
    if hasattr(steps, "tolist"):
        steps = steps.tolist()
    if not isinstance(steps, list) or not steps:
        return []

    records = []
    prior_messages: list[dict[str, str]] = []
    base_metadata = _score_metadata(row)

    for index, step in enumerate(steps):
        messages = [*_base_messages(row, traj), *prior_messages, _tool_call_message(step, index)]
        records.append(
            {
                "messages": messages,
                "tools": OPENAI_TOOLS,
                "metadata": {
                    **base_metadata,
                    "source": "claude_code",
                    "format": "openai_tools",
                    "target_type": "tool_call",
                    "tool": step.get("tool", ""),
                    "step_index": index,
                    "num_prior_tool_results": index,
                    "num_tool_turns": len(steps),
                },
            }
        )
        prior_messages.extend([_tool_call_message(step, index), _tool_result_message(step, index)])

    conclusion = str(traj.get("conclusion") or row.get("sft_response", "")).strip()
    if conclusion:
        messages = [*_base_messages(row, traj), *prior_messages, {"role": "assistant", "content": conclusion}]
        records.append(
            {
                "messages": messages,
                "tools": OPENAI_TOOLS,
                "metadata": {
                    **base_metadata,
                    "source": "claude_code",
                    "format": "openai_tools",
                    "target_type": "final_response",
                    "tool": "",
                    "step_index": len(steps),
                    "num_prior_tool_results": len(steps),
                    "num_tool_turns": len(steps),
                },
            }
        )

    return records


def load_dataset(input_path: Path) -> pd.DataFrame:
    if input_path.is_dir():
        parquets = list(input_path.rglob("*.parquet"))
        if parquets:
            return pd.read_parquet(max(parquets, key=lambda p: p.stat().st_mtime))
        jsonls = list(input_path.rglob("*.jsonl"))
        return pd.read_json(max(jsonls, key=lambda p: p.stat().st_mtime), lines=True)
    if str(input_path).endswith(".parquet"):
        return pd.read_parquet(input_path)
    return pd.read_json(input_path, lines=True)


def _approx_tokens(messages: list[dict]) -> int:
    """以 4 字符/token 粗估消息列表的 token 数。"""
    return len(json.dumps(messages, ensure_ascii=False)) // 4


def export(
    input_path: Path,
    output_path: Path,
    min_score: float = 3.0,
    min_faithfulness: int = 3,
    max_tokens: int | None = None,
) -> int:
    df = load_dataset(input_path)
    available = [c for c in SCORE_COLS if c in df.columns]
    df["avg_score"] = df[available].mean(axis=1) if available else 0.0
    if "hard_rules_passed" in df.columns:
        df = df[df["hard_rules_passed"]]
    # faithfulness 独立硬门槛：工具顺序错乱的样本不参与均值摊薄
    if "faithfulness_score" in df.columns:
        df = df[df["faithfulness_score"] >= min_faithfulness]
    filtered = df[df["avg_score"] >= min_score]
    skipped_tokens = 0
    count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out:
        for _, row in filtered.iterrows():
            for record in row_to_next_action_records(row.to_dict()):
                if max_tokens and _approx_tokens(record["messages"]) > max_tokens:
                    skipped_tokens += 1
                    continue
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    if skipped_tokens:
        print(f"  跳过 {skipped_tokens} 条超长样本（>{max_tokens} tokens）")
    return count


def main() -> None:
    p = ArgumentParser()
    p.add_argument("--input", default="output/distilled", type=Path)
    p.add_argument("--output", default="output/next_action_openai_tools.jsonl", type=Path)
    p.add_argument("--min-score", type=float, default=3.0)
    p.add_argument("--min-faithfulness", type=int, default=3, help="faithfulness 独立硬门槛（0-4）")
    p.add_argument("--max-tokens", type=int, default=None, help="丢弃超过此 token 数的样本（粗估：4 chars/token）")
    args = p.parse_args()

    n = export(args.input, args.output, args.min_score, args.min_faithfulness, args.max_tokens)
    print(f"导出 {n} 条 → {args.output}")
    with args.output.open(encoding="utf-8") as f:
        first = f.readline()
    if first:
        print(json.dumps(json.loads(first), indent=2, ensure_ascii=False)[:600])


if __name__ == "__main__":
    main()
