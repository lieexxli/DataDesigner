from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from skill_matrix_dataset import DIFFICULTIES, DOMAINS, PATTERNS, TOOLS, build_config


def test_matrix_dimensions():
    assert set(TOOLS) == {"Bash", "Read", "Edit", "Write", "Glob", "Grep", "Agent", "WebSearch", "WebFetch", "LSP"}
    assert set(PATTERNS) == {"single_step", "two_step", "multi_step", "planning"}
    assert set(DOMAINS) == {"Python", "TypeScript", "Go", "general", "docs", "Git"}
    assert set(DIFFICULTIES) == {"easy", "medium", "hard"}


def test_build_config_column_names():
    config = build_config()
    # _column_configs may be a list of names or objects; normalise to strings
    raw = config._column_configs
    col_names = [c if isinstance(c, str) else c.name for c in raw]
    for expected in [
        "primary_tool",
        "task_pattern",
        "domain",
        "difficulty",
        "task_scenario",
        "agent_trajectory",
        "quality",
        "sft_instruction",
        "sft_response",
        "sft_trace",
        "recommended_for_sft",
    ]:
        assert expected in col_names, f"缺少列: {expected}"


def test_build_config_model_alias():

    config = build_config(model_alias="minimax-text")
    assert any(m.alias == "minimax-text" for m in config._model_configs)
