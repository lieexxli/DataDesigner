from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from skill_matrix_dataset import (
    DIFFICULTIES,
    DOMAINS,
    INTERACTION_STYLES,
    MATRIX_COLUMNS,
    MATRIX_SIZE,
    PERMISSION_MODES,
    PLAN_INCOMPATIBLE_PRIMARY_TOOLS,
    REPO_CONTEXTS,
    TOOLS,
    WEIGHTED_MATRIX_SIZE,
    WORKFLOW_TYPES,
    build_config,
    build_skill_matrix_dataframe,
    validate_agent_trajectory_records,
)

import data_designer.config as dd


def test_matrix_dimensions():
    assert set(TOOLS) == {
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
    }
    assert set(INTERACTION_STYLES) == {
        "direct",
        "exploratory",
        "plan_first",
        "verify_after_change",
        "delegated",
        "research_then_apply",
    }
    assert set(PERMISSION_MODES) == {"default", "acceptEdits", "plan", "auto", "dontAsk", "bypassPermissions"}
    assert set(DOMAINS) == {
        "Python",
        "TypeScript",
        "general",
        "docs",
        "Git",
        "machine_learning",
        "deep_learning",
        "llm",
        "agent",
    }
    assert set(DIFFICULTIES) == {"easy", "medium", "hard"}
    assert MATRIX_SIZE == 28674
    assert set(WORKFLOW_TYPES) == {
        "bug_fix",
        "feature_addition",
        "refactor",
        "test_writing",
        "code_review",
        "docs_update",
        "debugging",
        "migration",
    }
    assert set(REPO_CONTEXTS) == {"small_script", "library", "web_app", "cli_tool", "ml_pipeline", "monorepo"}


def test_skill_matrix_dataframe_is_compatible_skill_matrix():
    df = build_skill_matrix_dataframe()
    assert list(df.columns) == MATRIX_COLUMNS
    # 加权后行数 > 唯一格子数
    assert len(df) == WEIGHTED_MATRIX_SIZE
    assert df[MATRIX_COLUMNS].drop_duplicates().shape[0] == MATRIX_SIZE
    assert not ((df["permission_mode"] == "plan") & df["primary_tool"].isin(PLAN_INCOMPATIBLE_PRIMARY_TOOLS)).any()

    for column, values in [
        ("primary_tool", TOOLS),
        ("interaction_style", INTERACTION_STYLES),
        ("permission_mode", PERMISSION_MODES),
        ("domain", DOMAINS),
        ("difficulty", DIFFICULTIES),
        ("workflow_type", WORKFLOW_TYPES),
        ("repo_context", REPO_CONTEXTS),
    ]:
        assert set(df[column]) == set(values)


def test_build_config_column_names():
    config = build_config()
    # _column_configs may be a list of names or objects; normalise to strings
    raw = config._column_configs
    col_names = [c if isinstance(c, str) else c.name for c in raw]
    for expected in [
        "task_scenario",
        "agent_trajectory",
        "quality",
        "trajectory_validation",
        "trajectory_tool_count",
        "primary_tool_matched",
        "expected_tools_matched",
        "hard_rules_passed",
        "sft_instruction",
        "sft_response",
        "sft_trace",
        "recommended_for_sft",
    ]:
        assert expected in col_names, f"缺少列: {expected}"


def test_build_config_model_alias():

    config = build_config(model_alias="minimax-text")
    assert any(m.alias == "minimax-text" for m in config._model_configs)


def test_build_config_uses_seed_matrix():
    config = build_config(sampling_strategy=dd.SamplingStrategy.ORDERED)
    seed_config = config.get_seed_config()
    assert seed_config is not None
    assert seed_config.sampling_strategy == dd.SamplingStrategy.ORDERED
    assert isinstance(seed_config.source, dd.DataFrameSeedSource)
    assert len(seed_config.source.df) == WEIGHTED_MATRIX_SIZE


def test_validate_agent_trajectory_records_accepts_valid_row():
    result = validate_agent_trajectory_records(
        pd.DataFrame(
            [
                {
                    "primary_tool": "Bash",
                    "interaction_style": "direct",
                    "permission_mode": "default",
                    "task_scenario": {
                        "expected_tools": ["Bash"],
                    },
                    "agent_trajectory": {
                        "steps": [
                            {
                                "reasoning": "Run the focused test.",
                                "tool": "Bash",
                                "args": '{"command": "pytest tests/test_app.py -q"}',
                                "result": "1 passed in 0.12s",
                            }
                        ],
                        "conclusion": "The focused test passes.",
                    },
                }
            ]
        )
    )
    assert bool(result.iloc[0]["is_valid"]) is True
    assert result.iloc[0]["error_count"] == 0


def test_validate_agent_trajectory_records_rejects_bad_args_and_missing_primary_tool():
    result = validate_agent_trajectory_records(
        pd.DataFrame(
            [
                {
                    "primary_tool": "Edit",
                    "interaction_style": "direct",
                    "permission_mode": "default",
                    "task_scenario": {
                        "expected_tools": ["Edit"],
                    },
                    "agent_trajectory": {
                        "steps": [
                            {
                                "reasoning": "Read the file first.",
                                "tool": "Read",
                                "args": '{"file_path": "src/app.py"}',
                                "result": "print('hello')",
                            },
                            {
                                "reasoning": "Patch the file.",
                                "tool": "Edit",
                                "args": '{"file_path": "src/app.py"}',
                                "result": "File updated successfully.",
                            },
                        ],
                        "conclusion": "Updated the file.",
                    },
                }
            ]
        )
    )
    assert bool(result.iloc[0]["is_valid"]) is False
    assert result.iloc[0]["error_count"] >= 1


def test_validate_agent_trajectory_records_allows_primary_tool_after_context_step():
    result = validate_agent_trajectory_records(
        pd.DataFrame(
            [
                {
                    "primary_tool": "Write",
                    "interaction_style": "verify_after_change",
                    "permission_mode": "acceptEdits",
                    "task_scenario": {
                        "expected_tools": ["Write", "Read"],
                    },
                    "agent_trajectory": {
                        "steps": [
                            {
                                "reasoning": "Inspect the target interface before creating the file.",
                                "tool": "Read",
                                "args": '{"file_path": "src/types.ts"}',
                                "result": "export interface Config { name: string }",
                            },
                            {
                                "reasoning": "Create the new config file following the interface.",
                                "tool": "Write",
                                "args": '{"file_path": "src/config.ts", "content": "export const config = { name: \\"demo\\" };"}',
                                "result": "File created successfully.",
                            },
                        ],
                        "conclusion": "Created the config file.",
                    },
                }
            ]
        )
    )
    assert bool(result.iloc[0]["is_valid"]) is True
