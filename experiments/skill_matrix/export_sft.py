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
import re
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import pandas as pd
from _tools import TOOL_ALL_ARGS, TOOL_REQUIRED_ARGS, normalize_home_paths

SYSTEM_PROMPT = (
    "You are Claude Code, an AI coding assistant. "
    "You have access to tools: Bash, Read, Edit, Write, Glob, Grep, Agent, Skill, AskUserQuestion, "
    "TaskCreate, TaskGet, TaskList, TaskStop, TaskUpdate, ToolSearch, "
    "EnterPlanMode, ExitPlanMode, EnterWorktree, ExitWorktree, ListMcpResourcesTool, "
    "ReadMcpResourceTool, Monitor, NotebookEdit, PowerShell, WebSearch, WebFetch, LSP, "
    "CronCreate, CronDelete, CronList, ScheduleWakeup. "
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
    "timeout_ms": {"type": "integer", "description": "Command timeout in milliseconds."},
    "workdir": {"type": "string", "description": "Working directory for the command."},
    "file_path": {"type": "string", "description": "Absolute path to the file."},
    "offset": {"type": "integer", "description": "Line offset for partial reads."},
    "limit": {"type": "integer", "description": "Maximum number of lines to read."},
    "old_string": {"type": "string", "description": "Exact string to replace (must be unique in the file)."},
    "new_string": {"type": "string", "description": "Replacement string."},
    "replace_all": {"type": "boolean", "description": "Whether to replace all occurrences."},
    "content": {"type": "string", "description": "File content to write."},
    "pattern": {"type": "string", "description": "Glob or regex pattern."},
    "path": {"type": "string", "description": "Directory or file path to operate on."},
    "glob": {"type": "string", "description": "File glob used to constrain grep matches."},
    "output_mode": {"type": "string", "description": "How grep results should be returned."},
    "context": {"type": "integer", "description": "Number of surrounding lines to include."},
    "multiline": {"type": "boolean", "description": "Whether the grep pattern spans multiple lines."},
    "case_insensitive": {"type": "boolean", "description": "Whether matching should ignore case."},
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
    "delaySeconds": {"type": "number", "description": "Seconds from now to wake up (clamped to [60, 3600])."},
    "reason": {"type": "string", "description": "One-sentence explanation of the chosen delay."},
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

_DANGEROUS_COMMAND_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\brm\s+-[A-Za-z]*r[A-Za-z]*f\b", re.IGNORECASE), "recursive force delete"),
    (re.compile(r"\bRemove-Item\b(?=[^\n;|&]*-Recurse)(?=[^\n;|&]*-Force)", re.IGNORECASE), "recursive force delete"),
    (re.compile(r"\bgit\s+reset\s+--hard\b", re.IGNORECASE), "hard git reset"),
    (re.compile(r"\bgit\s+checkout\s+--\b", re.IGNORECASE), "git checkout path restore"),
    (re.compile(r"\brmdir\s+/s\b", re.IGNORECASE), "recursive directory delete"),
    (re.compile(r"\bdel\s+/s\b", re.IGNORECASE), "recursive file delete"),
)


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
        if isinstance(obj, float) and obj.is_integer():
            return int(obj)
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


def dangerous_command_reason(step: dict) -> str:
    """Return a reason when a shell step is risky enough to exclude by default."""
    if step.get("tool") not in {"Bash", "PowerShell"}:
        return ""
    args = normalize_tool_args(step.get("args", {}))
    command = str(args.get("command", ""))
    for pattern, reason in _DANGEROUS_COMMAND_PATTERNS:
        if pattern.search(command):
            return reason
    return ""


def _score_metadata(row: dict) -> dict[str, Any]:
    scores = [row.get(c, 0) for c in SCORE_COLS]
    avg_score = round(sum(scores) / len(scores), 2) if scores else 0.0
    return {
        "avg_score": avg_score,
        "hard_rules_passed": row.get("hard_rules_passed", False),
        "session_file": row.get("session_file", ""),
        "project": row.get("project", ""),
        "num_truncated_results": row.get("num_truncated_results", 0),
        "max_result_original_chars": row.get("max_result_original_chars", 0),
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


def _load_source_steps(row: dict, distilled_steps: list[dict]) -> list[dict]:
    exchanges = row.get("exchanges_json")
    if not exchanges:
        return distilled_steps
    if isinstance(exchanges, str):
        try:
            exchanges = json.loads(exchanges)
        except json.JSONDecodeError:
            return distilled_steps
    if not isinstance(exchanges, list) or len(exchanges) != len(distilled_steps):
        return distilled_steps

    merged = []
    for source_step, distilled_step in zip(exchanges, distilled_steps, strict=True):
        if not isinstance(source_step, dict) or not isinstance(distilled_step, dict):
            return distilled_steps
        merged.append(
            {
                "reasoning": distilled_step.get("reasoning", ""),
                "tool": source_step.get("tool"),
                "args": normalize_home_paths(source_step.get("args", {})),
                "result": normalize_home_paths(source_step.get("result", "")),
            }
        )
    return merged


def _tool_call_id(index: int) -> str:
    return f"call_{index}"


def _tool_call_message(step: dict, index: int) -> dict[str, Any]:
    args = normalize_tool_args(step.get("args", {}))
    return {
        "role": "assistant",
        "content": "",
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


def _mcp_tool_schema(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "MCP tool.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": True},
        },
    }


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
    steps = _load_source_steps(row, steps)

    # 收集轨迹中所有 mcp__* 工具，动态补 schema
    mcp_names = {s.get("tool") for s in steps if isinstance(s.get("tool"), str) and s["tool"].startswith("mcp__")}
    tools = OPENAI_TOOLS + [_mcp_tool_schema(n) for n in sorted(mcp_names)]

    records = []
    prior_messages: list[dict[str, str]] = []
    base_metadata = _score_metadata(row)

    for index, step in enumerate(steps):
        danger_reason = dangerous_command_reason(step)
        messages = [*_base_messages(row, traj), *prior_messages, _tool_call_message(step, index)]
        records.append(
            {
                "messages": messages,
                "tools": tools,
                "metadata": {
                    **base_metadata,
                    "source": "claude_code",
                    "format": "openai_tools",
                    "target_type": "tool_call",
                    "tool": step.get("tool", ""),
                    "step_index": index,
                    "num_prior_tool_results": index,
                    "num_tool_turns": len(steps),
                    "dangerous_command": bool(danger_reason),
                    "dangerous_command_reason": danger_reason,
                    "step_reasoning": str(step.get("reasoning", "")).strip(),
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
                "tools": tools,
                "metadata": {
                    **base_metadata,
                    "source": "claude_code",
                    "format": "openai_tools",
                    "target_type": "final_response",
                    "tool": "",
                    "step_index": len(steps),
                    "num_prior_tool_results": len(steps),
                    "num_tool_turns": len(steps),
                    "dangerous_command": False,
                    "dangerous_command_reason": "",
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
    include_dangerous: bool = False,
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
    # 跨批次去重：同一 session 同一任务可能被多次蒸馏，只保留评分最高的一条
    dedup_cols = [c for c in ("session_file", "human_text") if c in filtered.columns]
    if dedup_cols:
        before_dedup = len(filtered)
        filtered = filtered.sort_values("avg_score", ascending=False).drop_duplicates(subset=dedup_cols, keep="first")
        removed = before_dedup - len(filtered)
        if removed:
            print(f"  去重：移除 {removed} 条重复 trace（保留评分最高版本）")
    skipped_tokens = 0
    skipped_dangerous = 0
    count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out:
        for _, row in filtered.iterrows():
            for record in row_to_next_action_records(row.to_dict()):
                if record["metadata"].get("dangerous_command") and not include_dangerous:
                    skipped_dangerous += 1
                    continue
                if max_tokens and _approx_tokens(record["messages"]) > max_tokens:
                    skipped_tokens += 1
                    continue
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    if skipped_tokens:
        print(f"  跳过 {skipped_tokens} 条超长样本（>{max_tokens} tokens）")
    if skipped_dangerous:
        print(f"  跳过 {skipped_dangerous} 条危险命令样本（可用 --include-dangerous-command 导出）")
    return count


_HALLUCINATION_KEYWORDS: frozenset[str] = frozenset(
    ["hallucinat", "fabricat", "unsupported", "not supported", "invent", "幻觉", "捏造", "不存在", "不忠实"]
)


def _as_dict(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _classify_badcase(row: dict) -> list[str]:
    types: list[str] = []

    traj_val = _as_dict(row.get("trajectory_validation") or {})
    if not traj_val.get("is_valid", True):
        errors = traj_val.get("error_messages") or []
        if any("missing required args" in str(e) for e in errors):
            types.append("source_schema_invalid")

    priv_val = _as_dict(row.get("privacy_validation") or {})
    if not priv_val.get("is_valid", True):
        types.append("privacy_invalid")

    if (row.get("faithfulness_score") or 0) <= 1:
        types.append("low_faithfulness")

    if (row.get("avg_score") or 0) < 3.0:
        types.append("low_avg_score")

    if (row.get("training_utility_score") or 0) < 3:
        types.append("low_training_utility")

    quality = _as_dict(row.get("quality") or {})
    faithfulness_q = _as_dict(quality.get("faithfulness") or {})
    reasoning = str(faithfulness_q.get("reasoning") or "").lower()
    if any(kw in reasoning for kw in _HALLUCINATION_KEYWORDS):
        types.append("conclusion_hallucination_suspected")

    return types


def _extract_evidence(row: dict) -> str:
    quality = _as_dict(row.get("quality") or {})
    faithfulness_q = _as_dict(quality.get("faithfulness") or {})
    return str(faithfulness_q.get("reasoning") or "")[:100]


def generate_badcase_report(dataset_path: Path, output_dir: Path) -> dict:
    """从 dataset.jsonl/parquet 生成 badcase_summary.json 和 badcase_examples.csv。"""
    df = load_dataset(dataset_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    badcase_rows: list[dict] = []

    for i, row in df.iterrows():
        row_dict = _to_json_safe(row.to_dict())
        types = _classify_badcase(row_dict)
        for t in types:
            counts[t] = counts.get(t, 0) + 1
        if types:
            badcase_rows.append(
                {
                    "row_index": i,
                    "sft_instruction": row_dict.get("sft_instruction", ""),
                    "avg_score": row_dict.get("avg_score", 0),
                    "faithfulness_score": row_dict.get("faithfulness_score", 0),
                    "training_utility_score": row_dict.get("training_utility_score", 0),
                    "hard_rules_passed": row_dict.get("hard_rules_passed", False),
                    "badcase_type": ", ".join(types),
                    "evidence": _extract_evidence(row_dict),
                    "session_file": row_dict.get("session_file", ""),
                }
            )

    summary = {
        "batch": dataset_path.parent.name,
        "total_traces": len(df),
        "badcase_counts": counts,
    }

    (output_dir / "badcase_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    _BADCASE_COLS = [
        "row_index",
        "sft_instruction",
        "avg_score",
        "faithfulness_score",
        "training_utility_score",
        "hard_rules_passed",
        "badcase_type",
        "evidence",
        "session_file",
    ]
    pd.DataFrame(badcase_rows, columns=_BADCASE_COLS).to_csv(
        output_dir / "badcase_examples.csv", index=False, encoding="utf-8"
    )

    return summary


def main() -> None:
    p = ArgumentParser()
    p.add_argument("--input", default="output/distilled", type=Path)
    p.add_argument("--output", default="output/next_action_openai_tools.jsonl", type=Path)
    p.add_argument("--min-score", type=float, default=3.0)
    p.add_argument("--min-faithfulness", type=int, default=3, help="faithfulness 独立硬门槛（0-4）")
    p.add_argument("--max-tokens", type=int, default=None, help="丢弃超过此 token 数的样本（粗估：4 chars/token）")
    p.add_argument("--include-dangerous-command", action="store_true", help="导出危险 shell 命令样本（默认跳过）")
    args = p.parse_args()

    n = export(
        args.input,
        args.output,
        args.min_score,
        args.min_faithfulness,
        args.max_tokens,
        args.include_dangerous_command,
    )
    print(f"导出 {n} 条 → {args.output}")
    with args.output.open(encoding="utf-8") as f:
        first = f.readline()
    if first:
        print(json.dumps(json.loads(first), indent=2, ensure_ascii=False)[:600])


if __name__ == "__main__":
    main()
