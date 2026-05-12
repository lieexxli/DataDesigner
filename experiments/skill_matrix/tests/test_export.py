from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from export_sharegpt import SCORE_COLS, SYSTEM_PROMPT, export, normalize_tool_args, row_to_sharegpt

SAMPLE_ROW = {
    "sft_instruction": "Find all TODO comments in the Python files.",
    "sft_response": "I'll use Grep to search for TODO patterns.",
    "agent_trajectory": {
        "plan": "Search for TODOs.",
        "steps": [
            {
                "reasoning": "Find all TODOs.",
                "tool": "Grep",
                "args": {"pattern": "TODO", "path": "."},
                "result": "src/main.py:42: # TODO: fix this\n",
            }
        ],
        "conclusion": "Found 1 TODO in src/main.py line 42.",
    },
    "primary_tool": "Grep",
    "interaction_style": "direct",
    "permission_mode": "default",
    "domain": "Python",
    "difficulty": "easy",
    "workflow_type": "debugging",
    "repo_context": "library",
    "recommended_for_sft": True,
    "tool_appropriateness_score": 4,
    "step_efficiency_score": 4,
    "correctness_score": 3,
    "realism_score": 3,
}


def test_sharegpt_structure():
    result = row_to_sharegpt(SAMPLE_ROW)
    convs = result["conversations"]
    assert convs[0]["from"] == "system"
    assert convs[1]["from"] == "human"
    assert SYSTEM_PROMPT in convs[0]["value"]
    assert "TODO" in convs[1]["value"]
    # 多轮：assistant tool_call → tool result → gpt conclusion
    froms = [c["from"] for c in convs]
    assert "assistant" in froms
    assert "tool" in froms
    assert convs[-1]["from"] == "gpt"
    tool_call = convs[2]["value"].split("```tool_call\n", 1)[1].split("\n```", 1)[0]
    parsed = json.loads(tool_call)
    assert parsed == {"tool": "Grep", "args": {"pattern": "TODO", "path": "."}}


def test_sharegpt_metadata():
    result = row_to_sharegpt(SAMPLE_ROW)
    meta = result["metadata"]
    assert meta["primary_tool"] == "Grep"
    assert meta["interaction_style"] == "direct"
    assert meta["permission_mode"] == "default"
    assert meta["avg_score"] == 3.5
    assert meta["num_tool_turns"] == 1


def test_score_cols_defined():
    assert len(SCORE_COLS) == 4
    assert "tool_appropriateness_score" in SCORE_COLS
    assert "realism_score" in SCORE_COLS


def test_system_prompt_lists_all_matrix_tools():
    for tool in [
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
    ]:
        assert tool in SYSTEM_PROMPT


def test_normalize_tool_args_accepts_legacy_string():
    assert normalize_tool_args('{"command": "pytest"}') == {"command": "pytest"}
    assert normalize_tool_args("pytest -q") == {"raw": "pytest -q"}


def test_export_filters_hard_rule_failures(tmp_path):
    rows = [SAMPLE_ROW | {"hard_rules_passed": True}, SAMPLE_ROW | {"hard_rules_passed": False}]
    input_path = tmp_path / "dataset.jsonl"
    output_path = tmp_path / "sharegpt.jsonl"
    pd.DataFrame(rows).to_json(input_path, orient="records", lines=True, force_ascii=False)

    count = export(input_path, output_path, min_score=3.0)

    assert count == 1
    assert len(output_path.read_text(encoding="utf-8").splitlines()) == 1
