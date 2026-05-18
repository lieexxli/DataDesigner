from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from _tools import validate_agent_trajectory_records
from export_sft import OPENAI_TOOLS, SCORE_COLS, SYSTEM_PROMPT, export, normalize_tool_args, row_to_next_action_records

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
    assert msgs[2]["content"] == ""
    assert result["metadata"]["step_reasoning"] == "Find all TODOs."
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
        "ScheduleWakeup",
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


def test_read_schema_includes_partial_read_args():
    read_tool = next(tool for tool in OPENAI_TOOLS if tool["function"]["name"] == "Read")
    props = read_tool["function"]["parameters"]["properties"]
    assert "offset" in props
    assert "limit" in props


def test_grep_schema_includes_common_optional_args():
    grep_tool = next(tool for tool in OPENAI_TOOLS if tool["function"]["name"] == "Grep")
    props = grep_tool["function"]["parameters"]["properties"]
    for arg in ["glob", "output_mode", "context", "multiline", "case_insensitive"]:
        assert arg in props


def test_normalize_tool_args_converts_integer_floats():
    assert normalize_tool_args({"offset": 635.0, "limit": 30.0}) == {"offset": 635, "limit": 30}


def test_export_skips_dangerous_commands_by_default(tmp_path):
    row = SAMPLE_ROW | {
        "agent_trajectory": {
            "plan": "Clean output.",
            "steps": [
                {
                    "reasoning": "Remove old output directories.",
                    "tool": "PowerShell",
                    "args": {"command": "Remove-Item -Recurse -Force output/old"},
                    "result": "deleted",
                }
            ],
            "conclusion": "Done.",
        },
        "hard_rules_passed": True,
    }
    input_path = tmp_path / "dataset.jsonl"
    output_path = tmp_path / "next_action_openai_tools.jsonl"
    pd.DataFrame([row]).to_json(input_path, orient="records", lines=True, force_ascii=False)

    count = export(input_path, output_path, min_score=3.0)

    assert count == 1
    records = [line for line in output_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(records) == 1
    assert '"target_type": "final_response"' in records[0]


def test_export_can_include_dangerous_commands(tmp_path):
    row = SAMPLE_ROW | {
        "agent_trajectory": {
            "plan": "Clean output.",
            "steps": [
                {
                    "reasoning": "Remove old output directories.",
                    "tool": "PowerShell",
                    "args": {"command": "Remove-Item -Recurse -Force output/old"},
                    "result": "deleted",
                }
            ],
            "conclusion": "Done.",
        },
        "hard_rules_passed": True,
    }
    input_path = tmp_path / "dataset.jsonl"
    output_path = tmp_path / "next_action_openai_tools.jsonl"
    pd.DataFrame([row]).to_json(input_path, orient="records", lines=True, force_ascii=False)

    count = export(input_path, output_path, min_score=3.0, include_dangerous=True)

    assert count == 2
    first = pd.read_json(output_path, lines=True).iloc[0].to_dict()
    assert first["metadata"]["dangerous_command"] is True
    assert first["metadata"]["dangerous_command_reason"] == "recursive force delete"


def test_next_action_metadata_includes_truncation_stats():
    row = SAMPLE_ROW | {"num_truncated_results": 2, "max_result_original_chars": 4000}
    meta = row_to_next_action_records(row)[0]["metadata"]
    assert meta["num_truncated_results"] == 2
    assert meta["max_result_original_chars"] == 4000


def test_export_uses_source_actions_with_distilled_reasoning():
    row = {
        "sft_instruction": "Explain columns.",
        "agent_trajectory": {
            "steps": [
                {
                    "reasoning": "Read the exact config definition.",
                    "tool": "Read",
                    "args": {"file_path": "~/projects/DataDesigner/wrong.py", "offset": 1.0, "limit": 2.0},
                    "result": "rewritten",
                }
            ],
            "conclusion": "Done.",
        },
        "exchanges_json": (
            '[{"tool":"Read","args":{"file_path":"C:\\\\Users\\\\<USER>\\\\Downloads\\\\project2025\\\\DataDesigner\\\\right.py",'
            '"offset":370,"limit":80},"result":"source result"}]'
        ),
    }

    records = row_to_next_action_records(row)
    tool_msg = records[0]["messages"][-1]
    args = tool_msg["tool_calls"][0]["function"]["arguments"]

    assert tool_msg["content"] == ""
    assert records[0]["metadata"]["step_reasoning"] == "Read the exact config definition."
    assert args == '{"file_path": "~/Downloads/project2025/DataDesigner/right.py", "offset": 370, "limit": 80}'
    assert records[1]["messages"][3]["content"] == "source result"


def test_export_removes_remaining_user_placeholders():
    row = {
        "sft_instruction": "List files.",
        "agent_trajectory": {
            "steps": [
                {
                    "reasoning": "List files to inspect outputs.",
                    "tool": "Bash",
                    "args": {"command": "ls -la"},
                    "result": "rewritten",
                }
            ],
            "conclusion": "Done.",
        },
        "exchanges_json": (
            '[{"tool":"Bash","args":{"command":"ls -la"},'
            '"result":"drwxr-xr-x 1 <USER> 197609 0 .\\\\nFull output saved to: '
            '~/.claude/projects/C--Users-<USER>-Downloads-project2025-DataDesigner/session/tool-results/x.txt"}]'
        ),
    }

    records = row_to_next_action_records(row)
    payload = json.dumps(records, ensure_ascii=False)

    assert "<USER>" not in payload
    assert "user" in records[1]["messages"][3]["content"]


def test_trajectory_validation_checks_source_alignment():
    row = {
        "agent_trajectory": {
            "steps": [
                {
                    "reasoning": "Read a file.",
                    "tool": "Read",
                    "args": {"file_path": "README.md"},
                    "result": "content",
                }
            ],
            "conclusion": "Done.",
        },
        "exchanges_json": '[{"tool":"Grep","args":{"pattern":"TODO"},"result":"x"}]',
        "num_tools": 1,
    }

    result = validate_agent_trajectory_records(pd.DataFrame([row])).iloc[0].to_dict()

    assert result["is_valid"] is False
    assert any("tool mismatch" in msg for msg in result["error_messages"])


def test_trajectory_validation_allows_home_prefix_normalization():
    row = {
        "agent_trajectory": {
            "steps": [
                {
                    "reasoning": "Read a file.",
                    "tool": "Read",
                    "args": {"file_path": "~/Downloads/project2025/DataDesigner/README.md"},
                    "result": "content",
                }
            ],
            "conclusion": "Done.",
        },
        "exchanges_json": (
            '[{"tool":"Read","args":{"file_path":"C:\\\\Users\\\\<USER>\\\\Downloads\\\\project2025\\\\DataDesigner\\\\README.md"},'
            '"result":"content"}]'
        ),
        "num_tools": 1,
    }

    result = validate_agent_trajectory_records(pd.DataFrame([row])).iloc[0].to_dict()

    assert result["is_valid"] is True


def test_export_ignores_distilled_directory_rewrites():
    row = {
        "sft_instruction": "Read a file.",
        "agent_trajectory": {
            "steps": [
                {
                    "reasoning": "Read a file.",
                    "tool": "Read",
                    "args": {"file_path": "~/projects/DataDesigner/README.md"},
                    "result": "content",
                }
            ],
            "conclusion": "Done.",
        },
        "exchanges_json": (
            '[{"tool":"Read","args":{"file_path":"C:\\\\Users\\\\<USER>\\\\Downloads\\\\project2025\\\\DataDesigner\\\\README.md"},'
            '"result":"content"}]'
        ),
        "num_tools": 1,
    }

    result = validate_agent_trajectory_records(pd.DataFrame([row])).iloc[0].to_dict()
    records = row_to_next_action_records(row)
    args = records[0]["messages"][-1]["tool_calls"][0]["function"]["arguments"]

    assert result["is_valid"] is True
    assert args == '{"file_path": "~/Downloads/project2025/DataDesigner/README.md"}'
