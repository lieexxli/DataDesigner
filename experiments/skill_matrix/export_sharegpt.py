# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""将 DataDesigner 输出转换为 ShareGPT 格式 JSONL。

兼容 LLaMA-Factory、Axolotl 等主流 SFT 框架。

Run:
    uv run export_sharegpt.py
    uv run export_sharegpt.py --input output/skill_matrix_dataset --min-score 3.0
"""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import pandas as pd

SYSTEM_PROMPT = (
    "You are Claude Code, an AI coding assistant. "
    "You have access to tools: Bash, Read, Edit, Write, Glob, Grep, Agent, Skill, AskUserQuestion, "
    "TaskCreate, TaskGet, TaskList, TaskStop, TaskUpdate, ToolSearch, "
    "EnterPlanMode, ExitPlanMode, EnterWorktree, ExitWorktree, ListMcpResourcesTool, "
    "ReadMcpResourceTool, Monitor, NotebookEdit, PowerShell, WebSearch, WebFetch, LSP, "
    "CronCreate, CronDelete, CronList. "
    "Think step by step. Use the minimum tools necessary."
)

SCORE_COLS = [
    "tool_appropriateness_score",
    "step_efficiency_score",
    "correctness_score",
    "realism_score",
]


def _to_json_safe(obj: Any) -> Any:
    """递归将 ndarray / pyarrow 等非 JSON 可序列化类型转为原生 Python 对象。"""
    if isinstance(obj, dict):
        return {k: _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    # numpy / pyarrow array-like
    if hasattr(obj, "tolist"):
        return _to_json_safe(obj.tolist())
    # pandas NA / numpy scalar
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
    """Return tool args as a JSON object for stable ShareGPT export."""
    if isinstance(args, dict):
        return _to_json_safe({key: value for key, value in args.items() if not _is_empty(value)})
    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError:
            return {"raw": args}
        return _to_json_safe(parsed) if isinstance(parsed, dict) else {"value": _to_json_safe(parsed)}
    return {"value": _to_json_safe(args)}


def trajectory_to_messages(agent_trajectory: dict | None) -> list[dict]:
    """把结构化轨迹重建为多轮对话消息列表。"""
    if not agent_trajectory or "steps" not in agent_trajectory:
        return []
    msgs = []
    for step in agent_trajectory["steps"]:
        tool_payload = {
            "tool": step.get("tool"),
            "args": normalize_tool_args(step.get("args", {})),
        }
        # assistant 思考 + 工具调用
        msgs.append(
            {
                "from": "assistant",
                "value": (
                    f"{step.get('reasoning', '')}\n```tool_call\n{json.dumps(tool_payload, ensure_ascii=False)}\n```"
                ),
            }
        )
        # tool 返回值
        msgs.append(
            {
                "from": "tool",
                "value": step.get("result", ""),
            }
        )
    return msgs


def row_to_sharegpt(row: dict) -> dict:
    scores = [row.get(c, 0) for c in SCORE_COLS]
    avg_score = round(sum(scores) / len(scores), 2) if scores else 0.0

    # 从结构化轨迹重建多轮对话
    traj = row.get("agent_trajectory")
    if isinstance(traj, str):
        try:
            traj = json.loads(traj)
        except Exception:
            traj = None

    tool_turns = trajectory_to_messages(traj)
    conclusion = (traj or {}).get("conclusion", row.get("sft_response", ""))

    conversations = [
        {"from": "system", "value": SYSTEM_PROMPT},
        {"from": "human", "value": row.get("sft_instruction", "")},
        *tool_turns,
        {"from": "gpt", "value": conclusion},
    ]

    return {
        "conversations": conversations,
        "metadata": {
            "primary_tool": row.get("primary_tool", ""),
            "interaction_style": row.get("interaction_style", ""),
            "permission_mode": row.get("permission_mode", ""),
            "domain": row.get("domain", ""),
            "difficulty": row.get("difficulty", ""),
            "workflow_type": row.get("workflow_type", ""),
            "repo_context": row.get("repo_context", ""),
            "num_tool_turns": len(tool_turns) // 2,
            "avg_score": avg_score,
            "hard_rules_passed": row.get("hard_rules_passed", False),
            "primary_tool_matched": row.get("primary_tool_matched", False),
            "expected_tools_matched": row.get("expected_tools_matched", False),
            **{c: row.get(c, 0) for c in SCORE_COLS},
        },
    }


def load_dataset(input_path: Path) -> pd.DataFrame:
    if input_path.is_dir():
        parquets = sorted(input_path.rglob("*.parquet"))
        if parquets:
            return pd.read_parquet(parquets[-1])
        jsonls = sorted(input_path.rglob("*.jsonl"))
        return pd.read_json(jsonls[-1], lines=True)
    if str(input_path).endswith(".parquet"):
        return pd.read_parquet(input_path)
    return pd.read_json(input_path, lines=True)


def export(input_path: Path, output_path: Path, min_score: float = 3.0) -> int:
    df = load_dataset(input_path)
    available = [c for c in SCORE_COLS if c in df.columns]
    df["avg_score"] = df[available].mean(axis=1) if available else 0.0
    if "hard_rules_passed" in df.columns:
        df = df[df["hard_rules_passed"]]
    filtered = df[df["avg_score"] >= min_score]
    count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out:
        for _, row in filtered.iterrows():
            out.write(json.dumps(row_to_sharegpt(row.to_dict()), ensure_ascii=False) + "\n")
            count += 1
    return count


def main() -> None:
    p = ArgumentParser()
    p.add_argument("--input", default="output/skill_matrix_dataset", type=Path)
    p.add_argument("--output", default="output/agent_sft_sharegpt.jsonl", type=Path)
    p.add_argument("--min-score", type=float, default=3.0)
    args = p.parse_args()

    n = export(args.input, args.output, args.min_score)
    print(f"导出 {n} 条 → {args.output}")
    with args.output.open(encoding="utf-8") as f:
        first = f.readline()
    if first:
        print(json.dumps(json.loads(first), indent=2, ensure_ascii=False)[:600])


if __name__ == "__main__":
    main()
