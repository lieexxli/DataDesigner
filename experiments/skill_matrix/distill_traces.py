# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Claude Code 工具调用轨迹蒸馏

将真实 Claude Code 会话 chunk 蒸馏为干净的 SFT 训练样本。
和 recipe（agent_rollout_distillation.py）框架一致，蒸馏目标不同：
  - recipe 目标：instruction + plain text response（Q&A 对）
  - 本脚本目标：OpenAI-compatible Claude Code next-action SFT（conversation state -> next action）

Run:
    # 第一步：提取 chunk（如未生成）
    uv run extract_traces.py --output-format chunks --stats

    # 第二步：蒸馏
    uv run distill_traces.py --num-records 5 --shuffle
    uv run distill_traces.py --num-records 364 --shuffle        # 全量（梯度降权后）
    uv run distill_traces.py --partition-index 0 --num-partitions 4 --num-records 91 --shuffle
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime

# Windows 默认 GBK 编码会导致 DataDesigner 读写含中文的 JSON 文件失败。
# PYTHONUTF8 必须在 Python 启动前设置，所以用 re-exec 而不是 os.environ.setdefault。
if not os.environ.get("PYTHONUTF8"):
    os.environ["PYTHONUTF8"] = "1"
    os.execv(sys.executable, [sys.executable] + sys.argv)

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
from _tools import TOOL_SIGNATURES, AgentStep, validate_agent_trajectory_records
from pydantic import BaseModel, Field

import data_designer.config as dd
from data_designer.interface import DataDesigner, DatasetCreationResults
from data_designer.interface.data_designer import ResumeMode

# ── 常量 ──────────────────────────────────────────────────────────────────────

DEFAULT_ALIAS = "openrouter-text"
JUDGE_ALIAS = "openrouter-text"

# ── Schema ────────────────────────────────────────────────────────────────────


class DistilledTrajectory(BaseModel):
    """蒸馏后的工具调用训练样本。"""

    task_description: str = Field(
        ...,
        description=(
            "Standalone user request. Must be self-contained — "
            "no references to 'the file from before' or other context."
        ),
    )
    plan: str = Field(
        ...,
        description="One or two sentences describing the overall approach.",
    )
    steps: list[AgentStep] = Field(
        ...,
        min_length=1,
        max_length=30,
        description="Tool calls preserved from the real session, cleaned and structured.",
    )
    conclusion: str = Field(
        ...,
        description="Standalone final answer summarizing what was accomplished.",
    )


# ── Prompts ───────────────────────────────────────────────────────────────────

DISTILL_SYSTEM_PROMPT = """\
You are cleaning real Claude Code agent session chunks into high-quality SFT training data.

Input: a real session chunk — a user task, the actual tool calls Claude made, and the final response.
Output: a clean, standalone training example that preserves the authentic tool-call behavior.

Available tools and required args:
{{ tool_signatures }}

STRICT RULES:
- Preserve ALL real tool calls in the original order. Do NOT add, remove, or rename tools.
- task_description: rewrite to be fully standalone (no "as mentioned", no implicit context).
- reasoning per step: one clear sentence explaining WHY this tool is called.
- args: keep the real args, only remove null/empty fields.
- result: keep the real result; summarize to ≤ 20 lines if longer.
- conclusion: standalone summary of what was accomplished.
- Do NOT invent file paths, commands, APIs, or code not present in the real data.
- PRIVACY: input data contains <USER> and <REDACTED> placeholders replacing sensitive info.
  Do NOT preserve these placeholders literally, but do preserve the original path structure:
  - File paths: replace only the user-home prefix with "~/".
    Examples:
    C:/Users/<USER>/Downloads/project/foo.py -> ~/Downloads/project/foo.py
    C:\\Users\\<USER>\\Downloads\\project\\foo.py -> ~/Downloads/project/foo.py
    /home/<USER>/project/foo.py -> ~/project/foo.py
  - Do NOT simplify, rename, or invent directory names. Keep Downloads/project2025/foo as Downloads/project2025/foo.
  - Never use /home/user/..., C:/Users/..., or any absolute system path.
  - API keys / tokens marked <REDACTED>: use a placeholder variable name like $API_KEY or omit from args
  - Never reconstruct or guess the original real values.
"""

DISTILL_PROMPT = """\
Clean this real Claude Code session chunk into a training example.

<real_session>
Task: {{ human_text }}

Tool calls ({{ num_tools }} steps):
{{ exchanges_json }}

Final response:
{{ final_text }}
</real_session>

Produce a clean DistilledTrajectory. The {{ num_tools }} tool call(s) must all be preserved.
"""

JUDGE_SYSTEM_PROMPT = """\
You are evaluating distilled Claude Code agent trajectories for SFT training quality.
The final exported tool name, arguments, and tool result come from the original trace,
not from the distilled step fields. Judge the distilled narration: task_description,
per-step reasoning, and conclusion, against the source action sequence.
"""

JUDGE_PROMPT = """\
Evaluate this distilled trajectory as SFT training data.

Original task: {{ human_text }}
Original tool count: {{ num_tools }}

Important: final SFT export uses original trace tool/args/result. The distilled steps
are used for task_description, reasoning, conclusion, and sanity checks.

Distilled trajectory:
Task: {{ distilled_trajectory.task_description }}
Steps ({{ distilled_trajectory.steps | length }}):
{{ distilled_trajectory | string }}
"""

JUDGE_SCORES = [
    dd.Score(
        name="faithfulness",
        description=(
            "Does the distilled narration faithfully describe the source trace? "
            "Check that the task_description matches the real user goal, each reasoning sentence explains "
            "the corresponding source action, the conclusion matches what the trace accomplished, "
            "and the distilled step count/tool order is consistent with the source. "
            "Do not over-focus on distilled args/results: final export uses args/results from the original trace."
        ),
        options={
            4: "Narration is fully faithful: task, reasoning, tool order, and conclusion all match the source trace.",
            3: "Mostly faithful; only minor wording or summarization issues in narration.",
            2: "Noticeable mismatch in task, reasoning, conclusion, or step/tool alignment.",
            1: "Major mismatch; narration describes a substantially different workflow.",
            0: "Fabricated or unrelated narration.",
        },
    ),
    dd.Score(
        name="standalone",
        description=(
            "Can a reader fully understand the task_description without seeing the original session? "
            "Penalize references to 'the previous file', 'as mentioned', implicit cwd, or unclear pronouns."
        ),
        options={
            4: "Fully standalone: concrete file paths, clear goal, no implicit context needed.",
            3: "Mostly standalone; one minor implicit reference.",
            2: "Understandable but requires guessing about file/project context.",
            1: "Heavily depends on prior session context.",
            0: "Incomprehensible without the original session.",
        },
    ),
    dd.Score(
        name="reasoning_quality",
        description=(
            "Does each step's reasoning explain WHY the corresponding source action is useful at that point? "
            "Reward reasoning that connects the current observation/task state to the next action. "
            "Penalize generic tool-name restatements, missing reasoning, or invented motives not supported by the trace."
        ),
        options={
            4: "Every step has specific, instructive reasoning tied to the source action and current context.",
            3: "Most steps have good reasoning; 1-2 steps are generic.",
            2: "Reasoning is mostly generic or missing on important steps.",
            1: "Almost no meaningful reasoning.",
            0: "No reasoning provided.",
        },
    ),
    dd.Score(
        name="training_utility",
        description=(
            "Would a model trained on this example learn a reusable, correct tool-use pattern? "
            "Penalize: trivial tasks, unclear outcomes, incomplete executions, excessive accidental debugging noise, "
            "meaningless repetition, or workflows that would teach poor agent behavior."
        ),
        options={
            4: "Teaches a clear, reusable tool-use pattern applicable beyond this exact case.",
            3: "Useful example; pattern is somewhat transferable.",
            2: "Too trivial, too narrow, noisy, repetitive, or outcome unclear.",
            1: "Unlikely to help a model learn meaningful tool-use behavior.",
            0: "Actively harmful as training data.",
        },
    ),
]

# ── Config builder ────────────────────────────────────────────────────────────


def _downsample_short(df: pd.DataFrame, rate: float = 1.0, seed: int = 42) -> pd.DataFrame:
    """按步数分级采样：>=5步全保留，其余按 num_tools*rate 比例保留。

    默认梯度（rate=0.1）：1步10%，2步20%，3步30%，4步40%，>=5步100%。
    rate=1.0 时直接返回原数据（不过滤）。
    """
    if rate >= 1.0:
        return df
    buckets = []
    for n, group in df.groupby("num_tools"):
        keep_frac = 1.0 if n >= 5 else min(n * rate, 1.0)
        buckets.append(group.sample(frac=keep_frac, random_state=seed))
    return pd.concat(buckets).sample(frac=1, random_state=seed).reset_index(drop=True)


def build_config(
    df: pd.DataFrame,
    model_alias: str = DEFAULT_ALIAS,
    judge_alias: str = JUDGE_ALIAS,
    sampling_strategy: dd.SamplingStrategy = dd.SamplingStrategy.SHUFFLE,
    selection_strategy: dd.PartitionBlock | None = None,
) -> dd.DataDesignerConfigBuilder:
    config = dd.DataDesignerConfigBuilder()

    config.with_seed_dataset(
        dd.DataFrameSeedSource(df=df),
        sampling_strategy=sampling_strategy,
        selection_strategy=selection_strategy,
    )

    distill_sys = DISTILL_SYSTEM_PROMPT.replace("{{ tool_signatures }}", TOOL_SIGNATURES)

    # 1. 蒸馏：真实 chunk → 干净的工具调用轨迹
    config.add_column(
        dd.LLMStructuredColumnConfig(
            name="distilled_trajectory",
            model_alias=model_alias,
            output_format=DistilledTrajectory,
            system_prompt=distill_sys,
            prompt=DISTILL_PROMPT,
        )
    )

    # 2. 质量评分（独立模型，避免自评偏差）
    config.add_column(
        dd.LLMJudgeColumnConfig(
            name="quality",
            model_alias=judge_alias,
            system_prompt=JUDGE_SYSTEM_PROMPT,
            prompt=JUDGE_PROMPT,
            scores=JUDGE_SCORES,
        )
    )

    # 3. 程序化校验
    config.add_column(
        dd.ValidationColumnConfig(
            name="trajectory_validation",
            target_columns=["distilled_trajectory", "exchanges_json", "num_tools"],
            validator_type=dd.ValidatorType.LOCAL_CALLABLE,
            validator_params=dd.LocalCallableValidatorParams(
                validation_function=_validate_distilled,
                output_schema={
                    "type": "object",
                    "properties": {
                        "data": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "is_valid": {"type": "boolean"},
                                    "error_count": {"type": "integer"},
                                    "error_messages": {"type": "array", "items": {"type": "string"}},
                                },
                                "required": ["is_valid", "error_count", "error_messages"],
                            },
                        }
                    },
                    "required": ["data"],
                },
            ),
        )
    )

    # 4. 展平评分列
    for score in ["faithfulness", "standalone", "reasoning_quality", "training_utility"]:
        config.add_column(
            dd.ExpressionColumnConfig(
                name=f"{score}_score",
                expr=f"{{{{ quality.{score}.score if quality.{score}.score is not none else 0 }}}}",
                dtype="int",
            )
        )

    # 5. SFT 展平列
    config.add_column(
        dd.ExpressionColumnConfig(
            name="sft_instruction",
            expr="{{ distilled_trajectory.task_description }}",
        )
    )

    # 6. 隐私检查（程序化，比 judge 更可靠）
    config.add_column(
        dd.ValidationColumnConfig(
            name="privacy_validation",
            target_columns=["distilled_trajectory"],
            validator_type=dd.ValidatorType.LOCAL_CALLABLE,
            validator_params=dd.LocalCallableValidatorParams(
                validation_function=_validate_privacy,
                output_schema={
                    "type": "object",
                    "properties": {
                        "data": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "is_valid": {"type": "boolean"},
                                    "error_count": {"type": "integer"},
                                    "error_messages": {"type": "array", "items": {"type": "string"}},
                                },
                                "required": ["is_valid", "error_count", "error_messages"],
                            },
                        }
                    },
                    "required": ["data"],
                },
            ),
        )
    )

    # 7. 综合推荐
    config.add_column(
        dd.ExpressionColumnConfig(
            name="hard_rules_passed",
            expr="{{ trajectory_validation.is_valid and privacy_validation.is_valid }}",
            dtype="bool",
        )
    )
    config.add_column(
        dd.ExpressionColumnConfig(
            name="recommended_for_sft",
            expr=(
                "{{ hard_rules_passed and "
                "faithfulness_score >= 3 and "
                "standalone_score >= 3 and "
                "training_utility_score >= 3 }}"
            ),
            dtype="bool",
        )
    )

    return config


_PRIVACY_PATTERNS = [
    (re.compile(r"\bsk-[A-Za-z0-9]{20,}"), "sk- token leaked"),
    (
        re.compile(r"(?i)(api[_-]?key|secret|password)\s*[=:]\s*['\"][A-Za-z0-9_/+.=-]{20,}['\"]"),
        "API key literal value leaked",
    ),
    # 输出里不应出现 <USER> 占位符（LLM 应已归一化为合理路径）
    (re.compile(r"<USER>"), "raw <USER> placeholder not normalized"),
    (re.compile(r"<REDACTED>"), "raw <REDACTED> placeholder not normalized"),
]


def _validate_privacy(df: pd.DataFrame) -> pd.DataFrame:
    """检查蒸馏输出是否包含未脱敏的敏感信息。"""
    outputs = []
    for row in df.to_dict(orient="records"):
        traj = row.get("distilled_trajectory", {})
        text = json.dumps(traj, ensure_ascii=False) if isinstance(traj, dict) else str(traj)
        errors = []
        for pat, msg in _PRIVACY_PATTERNS:
            if pat.search(text):
                errors.append(msg)
        outputs.append({"is_valid": not errors, "error_count": len(errors), "error_messages": errors})
    return pd.DataFrame(outputs)


def _validate_distilled(df: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "agent_trajectory": row.get("distilled_trajectory"),
            "exchanges_json": row.get("exchanges_json"),
            "num_tools": row.get("num_tools"),
        }
        for row in df.to_dict(orient="records")
    ]
    return validate_agent_trajectory_records(pd.DataFrame(rows))


# ── CLI ───────────────────────────────────────────────────────────────────────


def resolve_selection_strategy(
    partition_index: int | None,
    num_partitions: int | None,
) -> dd.PartitionBlock | None:
    if partition_index is None and num_partitions is None:
        return None
    if partition_index is None or num_partitions is None:
        raise ValueError("--partition-index 和 --num-partitions 必须同时提供。")
    return dd.PartitionBlock(index=partition_index, num_partitions=num_partitions)


def build_arg_parser() -> ArgumentParser:
    p = ArgumentParser(description="将真实 Claude Code session chunk 蒸馏为 SFT 训练数据。")
    p.add_argument(
        "--chunks",
        type=Path,
        default=Path("output/chunks/chunks.parquet"),
        help="extract_traces.py --output-format chunks 生成的 parquet 文件",
    )
    p.add_argument("--model-alias", default=DEFAULT_ALIAS)
    p.add_argument("--judge-alias", default=JUDGE_ALIAS)
    p.add_argument("--num-records", type=int, default=10)
    p.add_argument("--artifact-path", default="output/distilled")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--partition-index", type=int, default=None)
    p.add_argument("--num-partitions", type=int, default=None)
    p.add_argument(
        "--short-sample-rate",
        type=float,
        default=0.1,
        help="步数梯度系数：1步保留1x，2步保留2x，3步保留3x，4步保留4x，>=5步全保留（默认0.1）",
    )
    p.add_argument("--min-faithfulness", type=int, default=3, help="faithfulness 独立硬门槛（0-4）")
    p.add_argument("--max-tokens", type=int, default=None, help="丢弃超过此 token 数的样本（粗估：4 chars/token）")
    p.add_argument(
        "--max-empty-ratio",
        type=float,
        default=0.5,
        help="丢弃空/无信息 tool result 占比超过此阈值的 chunk（默认 0.5）",
    )
    return p


def main() -> None:
    args = build_arg_parser().parse_args()

    if not args.chunks.exists():
        print(f"未找到 chunks 文件：{args.chunks}")
        print("请先运行：uv run extract_traces.py --output-format chunks")
        return

    sampling = dd.SamplingStrategy.SHUFFLE if args.shuffle else dd.SamplingStrategy.ORDERED
    selection = resolve_selection_strategy(args.partition_index, args.num_partitions)

    df = pd.read_parquet(args.chunks)
    before = len(df)
    if "empty_result_ratio" in df.columns and args.max_empty_ratio < 1.0:
        df = df[df["empty_result_ratio"] <= args.max_empty_ratio]
        print(f"空结果过滤：{before} → {len(df)} 条（max_empty_ratio={args.max_empty_ratio}）")
        before = len(df)
    df = _downsample_short(df, args.short_sample_rate)
    print(f"种子数据：{before} → {len(df)} 条（short_sample_rate={args.short_sample_rate}）")

    config = build_config(
        df=df,
        model_alias=args.model_alias,
        judge_alias=args.judge_alias,
        sampling_strategy=sampling,
        selection_strategy=selection,
    )
    ts = f"{datetime.now().strftime('%m%d_%H%M')}_{args.num_records}"
    designer = DataDesigner(artifact_path=args.artifact_path)

    if args.preview:
        results = designer.preview(config, num_records=args.num_records)
        print(f"Preview: {len(results.dataset)} 条")
        results.display_sample_record()
        return

    results: DatasetCreationResults = designer.create(
        config,
        num_records=args.num_records,
        dataset_name=ts,
        resume=ResumeMode.IF_POSSIBLE,
    )
    base = Path(results.artifact_storage.final_dataset_path).parent
    csv_path = results.export(base / "dataset.csv")
    jsonl_path = results.export(base / "dataset.jsonl")

    from export_sft import export as export_sft

    sft_path = base / "next_action_openai_tools.jsonl"
    n_sft = export_sft(
        Path(results.artifact_storage.final_dataset_path),
        sft_path,
        min_score=3.0,
        min_faithfulness=args.min_faithfulness,
        max_tokens=args.max_tokens,
    )

    print(f"Saved to : {base}")
    print(f"  CSV          → {csv_path}")
    print(f"  JSONL        → {jsonl_path}")
    print(f"  next_action_openai_tools → {sft_path}  ({n_sft} training records)")
    results.display_sample_record()


if __name__ == "__main__":
    main()
