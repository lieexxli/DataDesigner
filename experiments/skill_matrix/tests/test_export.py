from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from export_sharegpt import SCORE_COLS, SYSTEM_PROMPT, row_to_sharegpt

SAMPLE_ROW = {
    "sft_instruction": "Find all TODO comments in the Python files.",
    "sft_response": "I'll use Grep to search for TODO patterns.",
    "sft_trace": '[{"role":"system","content":"You are Claude Code"},{"role":"user","content":"Find TODO..."},{"role":"assistant","content":"I ll use Grep..."}]',
    "primary_tool": "Grep",
    "task_pattern": "single_step",
    "domain": "Python",
    "difficulty": "easy",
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
    assert convs[2]["from"] == "gpt"
    assert "TODO" in convs[1]["value"]
    assert SYSTEM_PROMPT in convs[0]["value"]


def test_sharegpt_metadata():
    result = row_to_sharegpt(SAMPLE_ROW)
    meta = result["metadata"]
    assert meta["primary_tool"] == "Grep"
    assert meta["avg_score"] == 3.5
    assert "sft_trace" in result


def test_score_cols_defined():
    assert len(SCORE_COLS) == 4
    assert "tool_appropriateness_score" in SCORE_COLS
    assert "realism_score" in SCORE_COLS
