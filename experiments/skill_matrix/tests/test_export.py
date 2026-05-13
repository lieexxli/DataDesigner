from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from export_sft import SCORE_COLS, SYSTEM_PROMPT, export, normalize_tool_args, row_to_next_action_records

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
    "recommended_for_sft": True,
    "faithfulness_score": 4,
    "standalone_score": 4,
    "reasoning_quality_score": 3,
    "training_utility_score": 3,
}


def test_next_action_tool_call_record():
    records = row_to_next_action_records(SAMPLE_ROW)
    result = records[0]
    msgs = result["messages"]
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert SYSTEM_PROMPT in msgs[0]["content"]
    assert "TODO" in msgs[1]["content"]
    assert msgs[2]["content"] == "Find all TODOs."
    assert msgs[2]["tool_calls"] == [
        {
            "id": "call_0",
            "type": "function",
            "function": {
                "name": "Grep",
                "arguments": '{"pattern": "TODO", "path": "."}',
            },
        }
    ]
    grep_tool = next(tool for tool in result["tools"] if tool["function"]["name"] == "Grep")
    assert grep_tool["type"] == "function"
    assert grep_tool["function"]["parameters"]["required"] == ["pattern"]
    assert result["metadata"]["target_type"] == "tool_call"
    assert result["metadata"]["format"] == "openai_tools"
    assert result["metadata"]["tool"] == "Grep"
    assert result["metadata"]["step_index"] == 0


def test_next_action_final_response_record():
    records = row_to_next_action_records(SAMPLE_ROW)
    result = records[1]
    msgs = result["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant"]
    assert msgs[2]["tool_calls"][0]["id"] == "call_0"
    assert msgs[3]["tool_call_id"] == "call_0"
    assert msgs[-1]["content"] == "Found 1 TODO in src/main.py line 42."
    assert "tool_calls" not in msgs[-1]
    assert result["metadata"]["target_type"] == "final_response"
    assert result["metadata"]["num_prior_tool_results"] == 1


def test_next_action_metadata():
    result = row_to_next_action_records(SAMPLE_ROW)[0]
    meta = result["metadata"]
    assert meta["avg_score"] == 3.5
    assert meta["num_tool_turns"] == 1
    assert "primary_tool" not in meta
    assert "interaction_style" not in meta
    assert "domain" not in meta


def test_score_cols_defined():
    assert len(SCORE_COLS) == 4
    assert "faithfulness_score" in SCORE_COLS
    assert "training_utility_score" in SCORE_COLS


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
    output_path = tmp_path / "next_action_openai_tools.jsonl"
    pd.DataFrame(rows).to_json(input_path, orient="records", lines=True, force_ascii=False)

    count = export(input_path, output_path, min_score=3.0)

    assert count == 2
    assert len(output_path.read_text(encoding="utf-8").splitlines()) == 2
