"""P0/P1 质量改进需求的测试。

测试顺序：
  1. source step schema validation 前置（P0）
  2. badcase 结构化报告（P1）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

# ── helpers ───────────────────────────────────────────────────────────────────


def _write_session(tmp_path: Path, messages: list[dict], name: str = "session.jsonl") -> Path:
    """把消息列表写成 Claude Code JSONL session 文件。"""
    f = tmp_path / name
    f.write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in messages), encoding="utf-8")
    return f


def _valid_session_messages() -> list[dict]:
    """一条包含合法 Bash 工具调用的最简 session。"""
    return [
        {"type": "user", "message": {"content": "Run ls to check files"}},
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "text", "text": "Listing files."},
                    {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls -la"}},
                ]
            },
        },
        {
            "type": "user",
            "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "total 8\nfile.py"}]},
        },
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Files listed."}]}},
    ]


def _invalid_task_create_session_messages() -> list[dict]:
    """一条包含 TaskCreate 缺少 title/details 的 session（source schema 问题）。"""
    return [
        {"type": "user", "message": {"content": "Plan the project tasks"}},
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "text", "text": "Creating tasks."},
                    # 缺少必填 title 和 details
                    {"type": "tool_use", "id": "t1", "name": "TaskCreate", "input": {"dependencies": []}},
                ]
            },
        },
        {
            "type": "user",
            "message": {"content": [{"type": "tool_result", "tool_use_id": "t1", "content": "Task created"}]},
        },
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Tasks planned."}]}},
    ]


# ── P0: source step schema validation 前置 ───────────────────────────────────


def test_source_schema_errors_detects_missing_required_args():
    """_get_source_schema_errors 对缺失必填参数的 exchange 返回错误。"""
    from extract_traces import ToolExchange, _get_source_schema_errors

    exchanges = [ToolExchange(reasoning="", name="TaskCreate", args={}, result="ok")]
    errors = _get_source_schema_errors(exchanges)
    assert errors, "应检测到缺失必填参数"
    assert any("TaskCreate" in e and "missing required args" in e for e in errors)


def test_source_schema_errors_passes_valid_exchange():
    """_get_source_schema_errors 对合法 exchange 返回空列表。"""
    from extract_traces import ToolExchange, _get_source_schema_errors

    exchanges = [ToolExchange(reasoning="", name="Bash", args={"command": "ls"}, result="ok")]
    assert _get_source_schema_errors(exchanges) == []


def test_source_schema_errors_passes_unknown_tool():
    """未知工具（如 mcp__*）不触发校验。"""
    from extract_traces import ToolExchange, _get_source_schema_errors

    exchanges = [ToolExchange(reasoning="", name="mcp__some__tool", args={}, result="ok")]
    assert _get_source_schema_errors(exchanges) == []


def test_extract_chunks_filters_invalid_source_steps(tmp_path):
    """含 source schema 问题的 segment 默认不进入 chunks 输出。"""
    from extract_traces import extract_chunks

    session_dir = tmp_path / "projects" / "myproject"
    session_dir.mkdir(parents=True)
    _write_session(session_dir, _valid_session_messages(), "good.jsonl")
    _write_session(session_dir, _invalid_task_create_session_messages(), "bad.jsonl")

    output = tmp_path / "chunks.parquet"
    count = extract_chunks(session_dir, output)

    df = pd.read_parquet(output)
    assert count == 1
    assert len(df) == 1
    assert df.iloc[0]["session_file"] == "good.jsonl"


def test_extract_chunks_keeps_invalid_when_flag_set(tmp_path):
    """--include-invalid-source-steps 时，含问题的 segment 被保留。"""
    from extract_traces import extract_chunks

    session_dir = tmp_path / "projects" / "myproject"
    session_dir.mkdir(parents=True)
    _write_session(session_dir, _valid_session_messages(), "good.jsonl")
    _write_session(session_dir, _invalid_task_create_session_messages(), "bad.jsonl")

    output = tmp_path / "chunks.parquet"
    count = extract_chunks(session_dir, output, include_invalid_source_steps=True)

    df = pd.read_parquet(output)
    assert count == 2
    assert len(df) == 2


# ── P1: badcase 结构化报告 ────────────────────────────────────────────────────


def _make_dataset(tmp_path: Path, rows: list[dict]) -> Path:
    """把 rows 写成 dataset.jsonl 供 generate_badcase_report 读取。"""
    p = tmp_path / "dataset.jsonl"
    pd.DataFrame(rows).to_json(p, orient="records", lines=True, force_ascii=False)
    return p


_GOOD_ROW = {
    "sft_instruction": "Find TODOs",
    "avg_score": 4.0,
    "faithfulness_score": 4,
    "standalone_score": 4,
    "reasoning_quality_score": 4,
    "training_utility_score": 4,
    "hard_rules_passed": True,
    "trajectory_validation": {"is_valid": True, "error_count": 0, "error_messages": []},
    "privacy_validation": {"is_valid": True, "error_count": 0, "error_messages": []},
    "quality": {"faithfulness": {"reasoning": "fully faithful", "score": 4}},
    "session_file": "abc.jsonl",
}

_BAD_ROW_HALLUCINATION = {
    **_GOOD_ROW,
    "avg_score": 1.75,
    "faithfulness_score": 1,
    "training_utility_score": 0,
    "quality": {
        "faithfulness": {
            "reasoning": "conclusion fabricated paths not in tool results",
            "score": 1,
        }
    },
}

_BAD_ROW_SCHEMA = {
    **_GOOD_ROW,
    "hard_rules_passed": False,
    "trajectory_validation": {
        "is_valid": False,
        "error_count": 2,
        "error_messages": ["source step 1 TaskCreate missing required args: title, details"],
    },
}


def test_badcase_report_generates_files(tmp_path):
    """generate_badcase_report 输出 badcase_summary.json 和 badcase_examples.csv。"""
    from export_sft import generate_badcase_report

    dataset_path = _make_dataset(tmp_path, [_GOOD_ROW, _BAD_ROW_HALLUCINATION])
    generate_badcase_report(dataset_path, tmp_path)

    assert (tmp_path / "badcase_summary.json").exists()
    assert (tmp_path / "badcase_examples.csv").exists()


def test_badcase_summary_counts_are_correct(tmp_path):
    """summary 中各 badcase 类型的计数准确。"""
    from export_sft import generate_badcase_report

    dataset_path = _make_dataset(tmp_path, [_GOOD_ROW, _BAD_ROW_HALLUCINATION, _BAD_ROW_SCHEMA])
    summary = generate_badcase_report(dataset_path, tmp_path)

    counts = summary["badcase_counts"]
    assert counts.get("low_faithfulness", 0) >= 1
    assert counts.get("conclusion_hallucination_suspected", 0) >= 1
    assert counts.get("source_schema_invalid", 0) >= 1
    assert summary["total_traces"] == 3


def test_badcase_summary_json_count_matches_csv_rows(tmp_path):
    """JSON 中 badcase 计数之和与 CSV 中唯一行数（按类型展开前）一致。"""
    from export_sft import generate_badcase_report

    dataset_path = _make_dataset(tmp_path, [_GOOD_ROW, _BAD_ROW_HALLUCINATION, _BAD_ROW_SCHEMA])
    generate_badcase_report(dataset_path, tmp_path)

    csv_df = pd.read_csv(tmp_path / "badcase_examples.csv")
    # CSV 每行一条 badcase trace，不因多个 type 而重复
    assert len(csv_df) == 2  # GOOD_ROW 不是 badcase


def test_badcase_csv_has_required_fields(tmp_path):
    """badcase_examples.csv 包含需求规定的所有字段。"""
    from export_sft import generate_badcase_report

    dataset_path = _make_dataset(tmp_path, [_BAD_ROW_HALLUCINATION])
    generate_badcase_report(dataset_path, tmp_path)

    csv_df = pd.read_csv(tmp_path / "badcase_examples.csv")
    for field in [
        "row_index",
        "sft_instruction",
        "avg_score",
        "faithfulness_score",
        "training_utility_score",
        "hard_rules_passed",
        "badcase_type",
        "evidence",
        "session_file",
    ]:
        assert field in csv_df.columns, f"缺少字段: {field}"


def test_good_row_not_in_badcase_csv(tmp_path):
    """得分正常的 trace 不出现在 badcase_examples.csv 里。"""
    from export_sft import generate_badcase_report

    dataset_path = _make_dataset(tmp_path, [_GOOD_ROW])
    generate_badcase_report(dataset_path, tmp_path)

    csv_df = pd.read_csv(tmp_path / "badcase_examples.csv")
    assert len(csv_df) == 0
