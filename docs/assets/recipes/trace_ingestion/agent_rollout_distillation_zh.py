# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""智能体轨迹蒸馏配方（中文版）

从磁盘读取智能体推演轨迹，将其转化为适用于代码助手的
有监督微调（SFT）数据集。

本配方演示以下功能：
    - 使用 `AgentRolloutSeedSource` 摄取内置智能体推演格式
    - 将轨迹蒸馏为紧凑的任务摘要
    - 生成独立的指令-响应训练样本
    - 使用 LLM 裁判对每个候选样本进行 SFT 效用评分
    - 将结果展平为便于使用的 `sft_instruction` / `sft_response` 列

前置条件：
    - 设置 ARK_API_KEY 环境变量以使用豆包 Ark 提供商模型别名（默认别名为 "ark-text"）。
    - 准备支持内置格式的智能体推演文件。`atif` 格式需要独立的 JSON 轨迹文件，
      须指定 `--trace-dir`。`claude_code`、`codex` 和 `hermes_agent` 在省略
      `--trace-dir` 时会使用各自的默认路径。

运行示例：
    uv run agent_rollout_distillation_zh.py --format atif --trace-dir ./atif_traces
    uv run agent_rollout_distillation_zh.py --format claude_code
    uv run agent_rollout_distillation_zh.py --format codex --shuffle --num-records 20
    uv run agent_rollout_distillation_zh.py --format hermes_agent --num-records 20
    uv run agent_rollout_distillation_zh.py --format claude_code --num-records 32 --preview
    uv run agent_rollout_distillation_zh.py --format codex --partition-index 0 --num-partitions 8
"""

from __future__ import annotations

import logging
from argparse import ArgumentParser
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

import data_designer.config as dd
from data_designer.config.preview_results import PreviewResults
from data_designer.config.seed_source import get_agent_rollout_format_defaults
from data_designer.config.seed_source_dataframe import DataFrameSeedSource
from data_designer.engine.resources.agent_rollout.registry import get_format_handler
from data_designer.interface import DataDesigner, DatasetCreationResults

logger = logging.getLogger(__name__)


class AgentRolloutTraceDigest(BaseModel):
    user_goal: str = Field(..., description="对用户或委托智能体具体任务的独立摘要。")
    repository_context: str = Field(
        ...,
        description="对任务产生实质影响的代码库、仓库或环境上下文。",
    )
    task_type: str = Field(..., description="轨迹中工作类型的简短标签。")
    notable_actions: list[str] = Field(
        ...,
        min_length=1,
        max_length=6,
        description="轨迹中最重要的助手操作、工具调用或仓库操作。",
    )
    useful_outcome: str = Field(
        ...,
        description="从轨迹中获得的最有价值的结果、结论或后续步骤。",
    )
    training_value: Literal["high", "medium", "low"] = Field(
        ...,
        description="对该轨迹是否适合用于助手微调的评估（high/medium/low）。",
    )
    quality_notes: str = Field(
        ...,
        description="关于轨迹特别有价值、范围较窄、噪声较多或不完整之处的简短说明。",
    )


class AgentRolloutFinetuningRecord(BaseModel):
    instruction: str = Field(
        ...,
        description="适合用于代码助手有监督微调的独立用户请求。",
    )
    response: str = Field(
        ...,
        description="基于轨迹内容的助手回复，不捏造不受支持的细节。",
    )
    skill_tags: list[str] = Field(
        ...,
        min_length=1,
        max_length=6,
        description="描述该样本所展示技能的简短标签。",
    )
    difficulty: Literal["easy", "medium", "hard"] = Field(
        ...,
        description="该训练样本的大致难度（easy/medium/hard）。",
    )


TRACE_DIGEST_SYSTEM_PROMPT = """\
你正在将真实的代码助手轨迹整理为有监督微调的训练数据。
提取任务的实质内容，不要逐字复制长代码块、日志或 Markdown 原文。
优先关注具体的仓库工作，而非泛泛的对话内容。
若该轨迹为子链路，请准确捕捉委托子任务的内容。
"""


TRACE_DIGEST_PROMPT = """\
根据以下智能体推演种子行，创建一个紧凑的轨迹摘要。

<trace_metadata>
trace_id: {{ trace_id }}
source_kind: {{ source_kind }}
root_session_id: {{ root_session_id }}
agent_id: {{ agent_id }}
is_sidechain: {{ is_sidechain }}
project_path: {{ project_path }}
cwd: {{ cwd }}
git_branch: {{ git_branch }}
message_count: {{ message_count }}
tool_call_count: {{ tool_call_count }}
source_meta: {{ source_meta }}
</trace_metadata>

<trace_opening_messages>
{{ messages[:4] }}
</trace_opening_messages>

<trace_closing_messages>
{{ messages[-4:] }}
</trace_closing_messages>

<final_assistant_message>
{{ final_assistant_message }}
</final_assistant_message>

要求：
- 进行摘要，不要粘贴长代码、日志或 Markdown 片段。
- 聚焦于实际任务、仓库上下文、关键操作和有价值的结果。
- 仅当该轨迹能教授具体、可复用的助手行为时，才将 `training_value` 标记为 `high`。
- 若轨迹有一定价值但噪声较多或不完整，使用 `medium`。
- 若轨迹主要是事务性记录、建议模式填充，或过于特定而难以泛化，使用 `low`。
"""


SFT_RECORD_SYSTEM_PROMPT = """\
你负责为代码助手创建高质量的有监督微调样本。
生成独立的指令-响应对，用于教授有用的技术行为。
轨迹摘要是权威来源。不要捏造摘要中未明确支持的文件路径、命令、配置键、包名、API 或代码。
若摘要暗示存在强实现示例但未提供确切内容，请给出基于事实的指导和结构，而非捏造的代码片段。
优先使用通俗语言的实现指导，而非代码块、配置片段或 shell 命令。
"""


SFT_RECORD_PROMPT = """\
将以下轨迹摘要转化为一个优质的代码助手有监督微调样本。

<trace_digest>
{{ trace_digest }}
</trace_digest>

要求：
- 指令必须自包含且真实可行。
- 不要提及轨迹、会话、种子行，或说明这是从先前工作中蒸馏而来。
- 仅在仓库上下文对任务有实质帮助时才保留它。
- 响应应像一个优秀助手那样回答指令，而非叙述轨迹中发生的事情。
- 优先提供可操作的技术帮助，而非回顾性总结。
- 避免使用 TODO、<path> 或"我会..."等占位符。
- 若原始轨迹不完整或被阻断，请写出推进任务的最佳下一步助手响应。
- 不要捏造命令、文件路径、配置块、代码、包名或 API 名称，除非摘要中有明确依据。
- 若摘要仅支持高层次指导，请给出包含具体检查、结构和注意事项的高层次答案，而非捏造的实现细节。
- 优先使用简短的编号或项目列表，用通俗语言表达。除非摘要中明确包含相关内容，否则避免使用代码围栏和命令示例。
- 若摘要提到发生了预览或验证运行但未提供确切调用方式，请以通用方式描述该步骤，而非捏造命令。
- 保持响应简洁、高信息量，理想情况下不超过 220 个词。
"""


SFT_JUDGE_SYSTEM_PROMPT = """\
你是代码助手有监督微调数据的严格审核员。
以轨迹摘要为事实依据，评估候选样本是否值得保留。
捏造实现细节是严重缺陷。若响应编造了摘要未支持的命令、代码、配置键、文件名、API 或包细节，请严厉扣分。
"""


SFT_JUDGE_PROMPT = """\
评估以下代码助手有监督微调候选样本。

轨迹摘要：
{{ trace_digest }}

候选指令：
{{ sft_record.instruction }}

候选响应：
{{ sft_record.response }}

硬性规则：
- 对摘要未明确支持的捏造命令、代码、配置键、文件名、API 或包细节进行扣分。
- 优先选择基于事实的建议性答案，而非捏造的实现片段。
"""


SFT_JUDGE_SCORES = [
    dd.Score(
        name="groundedness",
        description="候选样本是否明确基于轨迹摘要，而非泛泛的填充内容？",
        options={
            4: "与轨迹摘要高度吻合，任务保真度强。",
            3: "大体吻合，但略显泛化或过度概括。",
            2: "部分吻合，但缺少重要的轨迹特定内容。",
            1: "吻合度低，大部分内容较为泛泛。",
            0: "与轨迹摘要不吻合。",
        },
    ),
    dd.Score(
        name="standalone_task",
        description="新读者在未看到底层轨迹的情况下，能否理解该指令？",
        options={
            4: "完全独立，立即可理解。",
            3: "大体独立，缺少少量上下文。",
            2: "可理解，但明显依赖隐含的轨迹上下文。",
            1: "没有轨迹很难理解。",
            0: "不独立。",
        },
    ),
    dd.Score(
        name="response_quality",
        description="助手响应的有用性、技术具体性和指令遵从度如何？",
        options={
            4: "非常有用，技术具体，直接响应指令。",
            3: "总体有用，有轻微遗漏或冗余。",
            2: "部分有帮助，但浅显、模糊或不均衡。",
            1: "低质量响应，存在重大缺失。",
            0: "无帮助或不正确的响应。",
        },
    ),
    dd.Score(
        name="faithfulness",
        description="候选样本是否避免捏造超出轨迹摘要所支持的实现细节？",
        options={
            4: "忠实于摘要，未捏造有意义的不受支持细节。",
            3: "大体忠实，有少量推测性细节。",
            2: "存在明显捏造细节或过度自信的推断。",
            1: "捏造了大量不受支持的实现细节。",
            0: "严重不忠实于摘要。",
        },
    ),
    dd.Score(
        name="training_utility",
        description="该样本是否值得保留在代码助手的 SFT 数据集中？",
        options={
            4: "非常优质的 SFT 样本，值得保留。",
            3: "较为有用的 SFT 样本。",
            2: "边缘样本，可能不值得占用 token 配额。",
            1: "较差的 SFT 样本。",
            0: "不应保留。",
        },
    ),
]


def build_config(
    trace_dir: Path | None,
    rollout_format: dd.AgentRolloutFormat,
    model_alias: str,
    *,
    sampling_strategy: dd.SamplingStrategy,
    selection_strategy: dd.PartitionBlock | None,
    min_tool_calls: int = 1,
    min_messages: int = 10,
) -> dd.DataDesignerConfigBuilder:
    config_builder = dd.DataDesignerConfigBuilder()
    seed_source = build_seed_source(
        trace_dir=trace_dir,
        rollout_format=rollout_format,
        min_tool_calls=min_tool_calls,
        min_messages=min_messages,
    )
    config_builder.with_seed_dataset(
        seed_source, sampling_strategy=sampling_strategy, selection_strategy=selection_strategy
    )

    config_builder.add_column(
        dd.LLMStructuredColumnConfig(
            name="trace_digest",
            model_alias=model_alias,
            output_format=AgentRolloutTraceDigest,
            system_prompt=TRACE_DIGEST_SYSTEM_PROMPT,
            prompt=TRACE_DIGEST_PROMPT,
        )
    )
    config_builder.add_column(
        dd.LLMStructuredColumnConfig(
            name="sft_record",
            model_alias=model_alias,
            output_format=AgentRolloutFinetuningRecord,
            system_prompt=SFT_RECORD_SYSTEM_PROMPT,
            prompt=SFT_RECORD_PROMPT,
        )
    )
    config_builder.add_column(
        dd.LLMJudgeColumnConfig(
            name="sft_quality_judge_result",
            model_alias=model_alias,
            system_prompt=SFT_JUDGE_SYSTEM_PROMPT,
            prompt=SFT_JUDGE_PROMPT,
            scores=SFT_JUDGE_SCORES,
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="sft_instruction",
            expr="{{ sft_record.instruction }}",
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="sft_response",
            expr="{{ sft_record.response }}",
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="sft_skill_tags",
            expr="{{ sft_record.skill_tags }}",
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="groundedness_score",
            expr="{{ sft_quality_judge_result.groundedness.score if sft_quality_judge_result.groundedness.score is not none else 0 }}",
            dtype="int",
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="standalone_task_score",
            expr="{{ sft_quality_judge_result.standalone_task.score if sft_quality_judge_result.standalone_task.score is not none else 0 }}",
            dtype="int",
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="response_quality_score",
            expr="{{ sft_quality_judge_result.response_quality.score if sft_quality_judge_result.response_quality.score is not none else 0 }}",
            dtype="int",
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="faithfulness_score",
            expr="{{ sft_quality_judge_result.faithfulness.score if sft_quality_judge_result.faithfulness.score is not none else 0 }}",
            dtype="int",
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="training_utility_score",
            expr="{{ sft_quality_judge_result.training_utility.score if sft_quality_judge_result.training_utility.score is not none else 0 }}",
            dtype="int",
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="trace_training_value",
            expr="{{ trace_digest.training_value }}",
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="recommended_for_sft",
            expr=(
                "{{ "
                "groundedness_score >= 4 and "
                "standalone_task_score >= 4 and "
                "response_quality_score >= 4 and "
                "faithfulness_score >= 4 and "
                "training_utility_score >= 3 and "
                "trace_training_value in ('high', 'medium') "
                "}}"
            ),
            dtype="bool",
        )
    )

    return config_builder


def run_recipe(
    config_builder: dd.DataDesignerConfigBuilder,
    *,
    num_records: int,
    artifact_path: Path | str | None = None,
    dataset_name: str = "agent_rollout_trace_workflows",
    preview: bool = False,
) -> DatasetCreationResults | PreviewResults:
    data_designer = DataDesigner(artifact_path=artifact_path)
    if preview:
        return data_designer.preview(config_builder, num_records=num_records)
    return data_designer.create(config_builder, num_records=num_records, dataset_name=dataset_name)


def build_arg_parser() -> ArgumentParser:
    parser = ArgumentParser()
    parser.add_argument(
        "--format",
        type=str,
        required=True,
        choices=[rollout_format.value for rollout_format in dd.AgentRolloutFormat],
        help="要读取的内置推演格式。",
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=None,
        help=(
            "包含推演轨迹文件的可选目录。`atif` 格式需要独立的 JSON 轨迹文件，"
            "必须指定 `--trace-dir`。省略时，`claude_code` 默认使用 ~/.claude/projects，"
            "`codex` 默认使用 ~/.codex/sessions，`hermes_agent` 默认使用 ~/.hermes/sessions。"
        ),
    )
    parser.add_argument("--model-alias", type=str, default="ark-text")
    parser.add_argument("--num-records", type=int, default=5)
    parser.add_argument("--artifact-path", type=str, default=None)
    parser.add_argument("--dataset-name", type=str, default="agent_rollout_trace_workflows")
    parser.add_argument(
        "--preview",
        action="store_true",
        help="以预览模式运行配方，将生成的数据集保留在内存中。",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="在采样前对归一化轨迹行进行随机打乱。",
    )
    parser.add_argument(
        "--partition-index",
        type=int,
        default=None,
        help="用于大型轨迹语料库的可选分区索引。",
    )
    parser.add_argument(
        "--num-partitions",
        type=int,
        default=None,
        help="用于大型轨迹语料库的可选总分区数。",
    )
    parser.add_argument(
        "--min-tool-calls",
        type=int,
        default=1,
        help="前置过滤：轨迹最少工具调用次数，低于此值的轨迹不进入 LLM pipeline（默认 1）。",
    )
    parser.add_argument(
        "--min-messages",
        type=int,
        default=5,
        help="前置过滤：轨迹最少消息条数，低于此值的轨迹不进入 LLM pipeline（默认 5）。",
    )
    return parser


def resolve_selection_strategy(
    partition_index: int | None,
    num_partitions: int | None,
) -> dd.PartitionBlock | None:
    if partition_index is None and num_partitions is None:
        return None
    if partition_index is None or num_partitions is None:
        raise ValueError("--partition-index 和 --num-partitions 必须同时提供。")
    return dd.PartitionBlock(index=partition_index, num_partitions=num_partitions)


def load_and_filter_rollout_traces(
    trace_dir: Path | None,
    rollout_format: dd.AgentRolloutFormat,
    *,
    min_tool_calls: int = 1,
    min_messages: int = 5,
) -> pd.DataFrame:
    """用内部解析器读取所有轨迹，过滤掉低质量的空会话，返回 DataFrame。"""
    default_path, file_pattern = get_agent_rollout_format_defaults(rollout_format)
    root_path = trace_dir if trace_dir is not None else Path(default_path).expanduser()

    handler = get_format_handler(rollout_format)
    parse_context = handler.build_parse_context(root_path=root_path, recursive=True)

    records = []
    for file_path in sorted(root_path.rglob(file_pattern)):
        relative_path = str(file_path.relative_to(root_path))
        if not handler.is_handled_file(relative_path):
            continue
        try:
            parsed = handler.parse_file(
                root_path=root_path,
                relative_path=relative_path,
                parse_context=parse_context,
            )
            records.extend(parsed)
        except Exception as e:
            logger.warning("跳过解析失败的文件 %s: %s", file_path, e)

    total = len(records)
    filtered = [
        r
        for r in records
        if r.tool_call_count >= min_tool_calls
        and r.message_count >= min_messages
        and r.final_assistant_message is not None
    ]
    logger.info(
        "轨迹过滤：%d 条 → %d 条（tool_calls>=%d, messages>=%d, 有助手回复）",
        total,
        len(filtered),
        min_tool_calls,
        min_messages,
    )
    print(f"轨迹过滤：{total} 条 → {len(filtered)} 条保留")

    if not filtered:
        raise ValueError("过滤后无可用轨迹，请降低过滤阈值或检查轨迹目录。")

    return pd.DataFrame([r.to_dict() for r in filtered])


def build_seed_source(
    trace_dir: Path | None,
    rollout_format: dd.AgentRolloutFormat,
    *,
    min_tool_calls: int = 1,
    min_messages: int = 5,
) -> DataFrameSeedSource | dd.AgentRolloutSeedSource:
    if rollout_format == dd.AgentRolloutFormat.ATIF and trace_dir is None:
        raise ValueError("使用 --format atif 时，必须指定 --trace-dir。")
    df = load_and_filter_rollout_traces(
        trace_dir,
        rollout_format,
        min_tool_calls=min_tool_calls,
        min_messages=min_messages,
    )
    return DataFrameSeedSource(df=df)


def main() -> None:
    args = build_arg_parser().parse_args()
    rollout_format = dd.AgentRolloutFormat(args.format)
    trace_dir = args.trace_dir.expanduser().resolve() if args.trace_dir is not None else None
    sampling_strategy = dd.SamplingStrategy.SHUFFLE if args.shuffle else dd.SamplingStrategy.ORDERED
    selection_strategy = resolve_selection_strategy(args.partition_index, args.num_partitions)

    config_builder = build_config(
        trace_dir=trace_dir,
        rollout_format=rollout_format,
        model_alias=args.model_alias,
        sampling_strategy=sampling_strategy,
        selection_strategy=selection_strategy,
        min_tool_calls=args.min_tool_calls,
        min_messages=args.min_messages,
    )
    results = run_recipe(
        config_builder,
        num_records=args.num_records,
        artifact_path=args.artifact_path,
        dataset_name=args.dataset_name,
        preview=args.preview,
    )

    if args.preview:
        print(f"预览已在内存中生成 {len(results.dataset)} 行数据。")
    else:
        print(f"数据集已保存至：{results.artifact_storage.final_dataset_path}")
    results.display_sample_record()


if __name__ == "__main__":
    main()
