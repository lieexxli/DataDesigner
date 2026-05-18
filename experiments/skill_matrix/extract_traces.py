# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""从真实 Claude Code 会话提取 SFT 训练数据

直接解析本地会话 JSONL，无 LLM 调用，输出 OpenAI chat 格式 JSONL。

Run:
    uv run extract_traces.py
    uv run extract_traces.py --trace-dir ~/.claude/projects --min-tools 2
    uv run extract_traces.py --output output/real_traces/trace_messages.jsonl --stats
"""

from __future__ import annotations

import json
import re
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

from _tools import _validate_source_step

# ── 常量 ──────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are Claude Code, an AI coding assistant. "
    "You have access to tools: Bash, Read, Edit, Write, Glob, Grep, Agent, Skill, "
    "AskUserQuestion, TaskCreate, TaskGet, TaskList, TaskStop, TaskUpdate, ToolSearch, "
    "EnterPlanMode, ExitPlanMode, EnterWorktree, ExitWorktree, ListMcpResourcesTool, "
    "ReadMcpResourceTool, Monitor, NotebookEdit, PowerShell, WebSearch, WebFetch, LSP, "
    "CronCreate, CronDelete, CronList, ScheduleWakeup. "
    "Think step by step. Use the minimum tools necessary."
)

# 以这些前缀开头的用户消息是内部元数据，不是真实请求
_SKIP_PREFIXES = (
    "<local-command",
    "<system-reminder",
    "<command-name",
    "<task-notification",
    "<function_calls>",
)

# 后台任务结果的正则（is_error=False，但不是真实输出）
_BG_TASK_RE = re.compile(r"^Command running in background with ID: \w+")

# ── 脱敏 ──────────────────────────────────────────────────────────────────────

_SK_TOKEN_RE = re.compile(r"\bsk-[A-Za-z0-9]{20,}")
_API_KEY_RE = re.compile(
    r"(?i)((?:api[_-]?key|token|secret|auth|password|passwd|credential)\s*[=:]\s*['\"]?)"
    r"([A-Za-z0-9_/+.=-]{20,}|[0-9a-f]{8}-[0-9a-f]{1,})"
)
# Windows 路径里的用户名：C:\Users\<name>\  或  /home/<name>/
_WIN_USER_RE = re.compile(r"(?i)(C:\\\\Users\\\\|C:/Users/)([^/\\\s]{1,40})([/\\])")
_UNIX_USER_RE = re.compile(r"(/home/)([^/\s]{1,40})(/)")

_SYSTEM_USERNAME = Path.home().name  # 当前系统用户名，用于精确替换

# DataDesigner 后台任务重试标记（框架内部噪声，不应进入训练数据）
_RERUN_TAG_RE = re.compile(r"\s*\[rerun:\s*\w+\]", re.IGNORECASE)
# MinGW/WSL 风格路径：/c/Users/xxx/ 或 /c/Users/<USER>/ → ~/
_C_DRIVE_RE = re.compile(r"/c/Users/(?:[^/\s]{1,40}|<USER>)/", re.IGNORECASE)
# system-reminder 标签泄漏进工具结果（框架内部消息，不应进入训练数据）
_SYSTEM_REMINDER_RE = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)

# session 被平台截断时的 final_text 特征（结论不可信，整条 segment 丢弃）
_TRUNCATED_FINAL_MARKERS: tuple[str, ...] = (
    "you've hit your limit",
    "you have hit your limit",
    "resets at",
    "usage limit reached",
    "context window full",
)


def _is_truncated_session(final_text: str) -> bool:
    low = final_text.lower()
    return any(m in low for m in _TRUNCATED_FINAL_MARKERS)


def clean_result(text: str) -> str:
    """清理工具调用 result 里的框架内部噪声。"""
    text = _RERUN_TAG_RE.sub("", text)
    text = _SYSTEM_REMINDER_RE.sub("", text)
    # /c/Users/<USER>/ 或 /c/ → ~/（已脱敏后归一化路径风格）
    text = _C_DRIVE_RE.sub("~/", text)
    return text.strip()


def desensitize(text: str) -> str:
    """将文本中的敏感信息替换为占位符，保留文本结构。"""
    if _SYSTEM_USERNAME:
        u = _SYSTEM_USERNAME
        # 所有出现用户名的常见格式（大小写不敏感，覆盖路径分隔符变体）
        for variant in (
            f"Users\\{u}\\",  # Windows 正常路径
            f"Users/{u}/",  # Unix 风格
            f"Users\\\\{u}\\\\",  # JSON 转义双反斜杠
            f"Users--{u}--",  # 连字符目录名变体
            f"Users-{u}-",  # Claude projects 目录格式
            f"/home/{u}/",  # Linux home
        ):
            text = text.replace(variant, variant.replace(u, "<USER>"))
            text = text.replace(variant.lower(), variant.lower().replace(u.lower(), "<USER>"))

    # 通用路径正则兜底（捕获上面漏掉的变体）
    text = _WIN_USER_RE.sub(lambda m: m.group(1) + "<USER>" + m.group(3), text)
    text = _UNIX_USER_RE.sub(lambda m: m.group(1) + "<USER>" + m.group(3), text)

    # sk- 前缀 token（OpenAI / Anthropic / DeepSeek 等）
    text = _SK_TOKEN_RE.sub("sk-<REDACTED>", text)
    # API key 赋值模式（要求直接字符串值，不匹配 $VAR 引用）
    text = _API_KEY_RE.sub(lambda m: m.group(1) + "<REDACTED>", text)
    # 兜底：大小写不敏感替换用户名本身（覆盖 git 作者名、YAML 字段等非路径场景）
    if _SYSTEM_USERNAME and len(_SYSTEM_USERNAME) >= 4:
        text = re.sub(re.escape(_SYSTEM_USERNAME), "<USER>", text, flags=re.IGNORECASE)
    return text


# ── 数据结构 ──────────────────────────────────────────────────────────────────


_THINKING_TRUNCATE = 1000  # 保留 thinking 的最大字符数


@dataclass
class ToolExchange:
    """一次工具调用及其结果。"""

    reasoning: str
    name: str
    args: dict
    result: str
    thinking: str = ""


@dataclass
class Segment:
    """一段完整的任务执行：用户请求 → 若干工具调用 → 最终回复。"""

    human_text: str
    exchanges: list[ToolExchange]
    final_text: str
    session_file: str
    project: str = ""


# ── 解析器 ────────────────────────────────────────────────────────────────────


_TRIVIAL_RESULTS: frozenset[str] = frozenset(
    [
        "",
        "(bash completed with no output)",
        "bash completed with no output",
    ]
)


def _is_trivial_result(result: str) -> bool:
    """判断工具返回结果是否为空/无信息。"""
    return result.strip().lower() in _TRIVIAL_RESULTS


def _is_tainted_block(block: dict) -> bool:
    """结构性判断 tool_result block 是否为无效输出。
    - is_error=True：用户拒绝/中断（不过滤真实工具报错，真实报错内容不含拒绝短语）
    - 后台任务格式：正则匹配，非文本硬匹配
    """
    is_error = block.get("is_error")
    content = str(block.get("content", ""))
    # 被用户拒绝/中断的工具调用：is_error=True 且内容是 Claude Code 权限系统消息
    if is_error is True and (
        "doesn't want to proceed" in content
        or "tool use was rejected" in content
        or "用户拒绝" in content
        or "Request interrupted" in content
    ):
        return True
    # 后台任务调度消息（is_error=False，但不是真实输出）
    if _BG_TASK_RE.match(content):
        return True
    return False


def _is_real_request(text: str) -> bool:
    """判断是否为真实用户请求（非内部元数据）。"""
    s = text.strip()
    if len(s) < 8:
        return False
    if any(s.startswith(p) for p in _SKIP_PREFIXES):
        return False
    # 过滤只含 XML 标签的消息
    if re.fullmatch(r"<[^>]+>.*</[^>]+>", s, re.DOTALL):
        return False
    return True


def _text_from_content(content: str | list) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
        return "\n".join(p for p in parts if p)
    return ""


def _result_from_block(block: dict) -> str:
    content = block.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict) and b.get("type") == "text":
                parts.append(b.get("text", ""))
            elif isinstance(b, str):
                parts.append(b)
        return "\n".join(parts)
    return str(content)


def parse_session(path: Path) -> list[Segment]:
    """将一个会话 JSONL 文件解析为 Segment 列表。"""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
        lines = [json.loads(l) for l in raw.splitlines() if l.strip()]
    except Exception:
        return []

    project = path.parent.name
    segments: list[Segment] = []
    i = 0

    while i < len(lines):
        msg = lines[i]

        # 只处理 type=user 作为 segment 起点
        if msg.get("type") != "user":
            i += 1
            continue

        raw_content = msg.get("message", {}).get("content", "")

        # 跳过纯 tool_result 消息（任务中途，不是新请求的起点）
        if (
            isinstance(raw_content, list)
            and raw_content
            and all(isinstance(b, dict) and b.get("type") == "tool_result" for b in raw_content)
        ):
            i += 1
            continue

        human_text = _text_from_content(raw_content)
        if not _is_real_request(human_text):
            i += 1
            continue

        # 收集此 segment 内的所有工具调用和最终回复
        exchanges: list[ToolExchange] = []
        final_text = ""
        pending: dict[str, dict] = {}  # tool_use_id -> {name, args, reasoning, thinking}
        # thinking/text/tool_use 在 Claude Code session 里是连续的独立 assistant 消息，
        # 必须跨消息保持状态，在 tool_use 消费后才重置。
        current_reasoning = ""
        current_thinking = ""
        j = i + 1

        while j < len(lines):
            m = lines[j]
            mtype = m.get("type")

            if mtype == "assistant":
                content = m.get("message", {}).get("content", [])
                if not isinstance(content, list):
                    j += 1
                    continue
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "thinking":
                        t = block.get("thinking", "").strip()
                        if t:
                            current_thinking = t[:_THINKING_TRUNCATE]
                    elif btype == "text":
                        t = block.get("text", "").strip()
                        if t:
                            current_reasoning = t
                            final_text = t
                    elif btype == "tool_use":
                        pending[block["id"]] = {
                            "name": block.get("name", ""),
                            "args": block.get("input") or {},
                            "reasoning": current_reasoning,
                            "thinking": current_thinking,
                        }
                        current_reasoning = ""
                        current_thinking = ""

            elif mtype == "user":
                raw2 = m.get("message", {}).get("content", "")

                if isinstance(raw2, list):
                    has_tool_result = any(isinstance(b, dict) and b.get("type") == "tool_result" for b in raw2)
                    if has_tool_result:
                        for block in raw2:
                            if not isinstance(block, dict):
                                continue
                            if block.get("type") == "tool_result":
                                tid = block.get("tool_use_id", "")
                                if tid in pending:
                                    tc = pending.pop(tid)
                                    if not _is_tainted_block(block):
                                        exchanges.append(
                                            ToolExchange(
                                                reasoning=tc["reasoning"],
                                                name=tc["name"],
                                                args=tc["args"],
                                                result=clean_result(_result_from_block(block)),
                                                thinking=tc.get("thinking", ""),
                                            )
                                        )
                        # 同一条 user 消息里是否还附带了新的文本请求
                        new_text = _text_from_content(raw2)
                        if new_text and _is_real_request(new_text):
                            break  # 新的 segment 从这里开始
                    else:
                        plain = _text_from_content(raw2)
                        if plain and _is_real_request(plain):
                            break  # 新的 human turn
                else:
                    plain = _text_from_content(raw2)
                    if plain and _is_real_request(plain):
                        break

            j += 1

        if exchanges and not _is_truncated_session(final_text):
            segments.append(
                Segment(
                    human_text=human_text.strip(),
                    exchanges=exchanges,
                    final_text=final_text,
                    session_file=path.name,
                    project=project,
                )
            )

        i = j  # 跳到下一个 human turn

    return segments


# ── OpenAI chat 转换 ───────────────────────────────────────────────────────────


def segment_to_messages(seg: Segment) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": seg.human_text},
    ]
    for ex in seg.exchanges:
        tool_payload = {"tool": ex.name, "args": ex.args}
        assistant_msg = ex.reasoning
        if assistant_msg:
            assistant_msg += "\n"
        assistant_msg += f"```tool_call\n{json.dumps(tool_payload, ensure_ascii=False)}\n```"
        messages.append({"role": "assistant", "content": assistant_msg.strip()})
        messages.append({"role": "tool", "content": ex.result})
    if seg.final_text:
        messages.append({"role": "assistant", "content": seg.final_text})
    return {
        "messages": messages,
        "metadata": {
            "session_file": seg.session_file,
            "project": seg.project,
            "num_tool_turns": len(seg.exchanges),
            "source": "real_trace",
        },
    }


# ── 主流程 ────────────────────────────────────────────────────────────────────


def _empty_result_ratio(seg: Segment) -> float:
    if not seg.exchanges:
        return 0.0
    trivial = sum(1 for e in seg.exchanges if _is_trivial_result(e.result))
    return trivial / len(seg.exchanges)


def _get_source_schema_errors(exchanges: list[ToolExchange]) -> list[str]:
    """返回所有 source step 的必填参数校验错误，空列表表示合法。"""
    errors: list[str] = []
    for i, ex in enumerate(exchanges, 1):
        _validate_source_step(i, {"tool": ex.name, "args": ex.args, "result": ex.result}, errors)
    return errors


def _collect_segments(
    trace_dir: Path,
    min_tools: int,
    include_subagents: bool,
    max_empty_ratio: float = 1.0,
) -> tuple[list[Segment], int]:
    files = [f for f in trace_dir.rglob("*.jsonl") if include_subagents or "subagents" not in f.parts]
    all_segs: list[Segment] = []
    for f in sorted(files):
        all_segs.extend(parse_session(f))
    filtered = [s for s in all_segs if len(s.exchanges) >= min_tools and _empty_result_ratio(s) <= max_empty_ratio]
    return filtered, len(files)


def extract_sft(
    trace_dir: Path,
    output_path: Path,
    min_tools: int = 1,
    include_subagents: bool = False,
    show_stats: bool = False,
    max_empty_ratio: float = 1.0,
) -> int:
    """输出 OpenAI chat 格式 JSONL（快速预览用）。"""
    segments, n_files = _collect_segments(trace_dir, min_tools, include_subagents, max_empty_ratio)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out:
        for seg in segments:
            out.write(json.dumps(segment_to_messages(seg), ensure_ascii=False) + "\n")
    if show_stats:
        _print_stats(segments, n_files, min_tools, output_path)
    return len(segments)


def extract_chunks(
    trace_dir: Path,
    output_path: Path,
    min_tools: int = 1,
    include_subagents: bool = False,
    show_stats: bool = False,
    max_empty_ratio: float = 1.0,
    include_invalid_source_steps: bool = False,
) -> int:
    """输出 Parquet（供 DataDesigner 蒸馏管道读取）。"""
    import pandas as pd

    segments, n_files = _collect_segments(trace_dir, min_tools, include_subagents, max_empty_ratio)

    if not include_invalid_source_steps:
        invalid_count = 0
        invalid_reasons: dict[str, int] = {}
        valid_segments = []
        for seg in segments:
            errors = _get_source_schema_errors(seg.exchanges)
            if errors:
                invalid_count += 1
                for e in errors:
                    invalid_reasons[e] = invalid_reasons.get(e, 0) + 1
            else:
                valid_segments.append(seg)
        if invalid_count and show_stats:
            print(f"source_schema_invalid_segments: {invalid_count}")
            print(f"source_schema_invalid_reasons: {json.dumps(invalid_reasons, ensure_ascii=False)}")
        segments = valid_segments

    rows = []
    for seg in segments:
        truncated_results = [len(e.result) > 800 for e in seg.exchanges]
        exchanges_raw = json.dumps(
            [
                {
                    "reasoning": e.reasoning,
                    "tool": e.name,
                    "args": e.args,
                    "result": e.result[:800],
                    "result_truncated": len(e.result) > 800,
                    "result_original_chars": len(e.result),
                    **({"thinking": e.thinking} if e.thinking else {}),
                }
                for e in seg.exchanges
            ],
            ensure_ascii=False,
        )
        # desensitize + clean 对整个 JSON 字符串统一处理（覆盖 args 里的路径）
        exchanges_clean = clean_result(desensitize(exchanges_raw))
        rows.append(
            {
                "human_text": clean_result(desensitize(seg.human_text)),
                "exchanges_json": exchanges_clean,
                "final_text": clean_result(desensitize(seg.final_text)),
                "num_tools": len(seg.exchanges),
                "empty_result_ratio": round(_empty_result_ratio(seg), 3),
                "num_truncated_results": sum(truncated_results),
                "max_result_original_chars": max((len(e.result) for e in seg.exchanges), default=0),
                "session_file": seg.session_file,
                "project": seg.project,
            }
        )
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    if show_stats:
        _print_stats(segments, n_files, min_tools, output_path)
    return len(segments)


def _print_stats(segments: list[Segment], n_files: int, min_tools: int, output_path: Path) -> None:
    tool_counts = sorted(len(s.exchanges) for s in segments)
    n = len(tool_counts)
    print(f"\n{'=' * 48}")
    print(f"会话文件数      : {n_files}")
    print(f"提取 segment    : {n}  (≥{min_tools} 工具调用)")
    if tool_counts:
        print(f"工具调用数: min={tool_counts[0]} median={tool_counts[n // 2]} max={tool_counts[-1]}")
        print(f"           p75={tool_counts[int(n * 0.75)]} p90={tool_counts[int(n * 0.9)]}")
    print(f"输出 → {output_path}")


def main() -> None:
    p = ArgumentParser(description="从真实 Claude Code 会话提取训练数据。")
    p.add_argument(
        "--trace-dir",
        type=Path,
        default=Path.home() / ".claude" / "projects",
    )
    p.add_argument(
        "--output-format",
        choices=["sft", "chunks"],
        default="sft",
        help="sft: OpenAI chat JSONL（预览）；chunks: Parquet（DataDesigner 蒸馏用）",
    )
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--min-tools", type=int, default=1)
    p.add_argument("--include-subagents", action="store_true")
    p.add_argument("--stats", action="store_true")
    p.add_argument(
        "--max-empty-ratio",
        type=float,
        default=1.0,
        help="丢弃空/无信息 tool result 占比超过此阈值的 trace（0.0-1.0，默认不过滤）",
    )
    p.add_argument(
        "--include-invalid-source-steps",
        action="store_true",
        help="保留含必填参数缺失的 source step 的 trace（默认过滤）",
    )
    args = p.parse_args()

    trace_dir = args.trace_dir.expanduser().resolve()
    if args.output_format == "chunks":
        output = args.output or Path("output/chunks/chunks.parquet")
        n = extract_chunks(
            trace_dir,
            output,
            args.min_tools,
            args.include_subagents,
            args.stats,
            args.max_empty_ratio,
            args.include_invalid_source_steps,
        )
    else:
        output = args.output or Path("output/real_traces/trace_messages.jsonl")
        n = extract_sft(trace_dir, output, args.min_tools, args.include_subagents, args.stats, args.max_empty_ratio)

    if not args.stats:
        print(f"完成：{n} 条 → {output}")


if __name__ == "__main__":
    main()
