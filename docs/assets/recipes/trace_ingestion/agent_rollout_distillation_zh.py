# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent Rollout 轨迹蒸馏示例

从磁盘读取 agent rollout 轨迹，将其转化为用于编程助手的有监督微调（SFT）数据集。

本示例演示：
    - 使用 `AgentRolloutSeedSource` 读取内置的 agent rollout 格式
    - 将轨迹蒸馏为紧凑的任务摘要
    - 生成独立的指令-回复训练样本
    - 使用 LLM 评判器对每个候选样本打分
    - 将结果展平为 `sft_instruction` / `sft_response` 两列

前置条件：
    - 设置 MINIMAX_API_KEY 环境变量以使用 MiniMax 提供商模型别名（默认别名为 "minimax-text"）。
    - 准备内置格式之一的 agent rollout 文件。`atif` 格式需要独立 JSON 轨迹文件，
      必须通过 `--trace-dir` 指定。`claude_code`、`codex` 和 `hermes_agent`
      在省略 `--trace-dir` 时使用各自的默认路径。

运行方式：
    uv run agent_rollout_distillation_zh.py --format atif --trace-dir ./atif_traces
    uv run agent_rollout_distillation_zh.py --format claude_code
    uv run agent_rollout_distillation_zh.py --format codex --shuffle --num-records 20
    uv run agent_rollout_distillation_zh.py --format hermes_agent --num-records 20
    uv run agent_rollout_distillation_zh.py --format claude_code --num-records 32 --preview
    uv run agent_rollout_distillation_zh.py --format codex --partition-index 0 --num-partitions 8
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

import data_designer.config as dd
from data_designer.config.preview_results import PreviewResults
from data_designer.interface import DataDesigner, DatasetCreationResults


class AgentRolloutTraceDigest(BaseModel):
    user_goal: str = Field(..., description="对用户或委托 agent 任务的独立摘要。")
    repository_context: str = Field(
        ...,
        description="对任务产生实质影响的仓库、代码库或环境背景。",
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
        description="从轨迹中获得的最有价值的结果、结论或下一步行动。",
    )
    training_value: Literal["high", "medium", "low"] = Field(
        ...,
        description="评估该轨迹作为助手微调来源的价值高低。",
    )
    quality_notes: str = Field(
        ...,
        description="关于轨迹特别有价值、范围较窄、噪声较多或不完整的简短说明。",
    )


class AgentRolloutFinetuningRecord(BaseModel):
    instruction: str = Field(
        ...,
        description="适用于编程助手有监督微调的独立用户请求。",
    )
    response: str = Field(
        ...,
        description="基于轨迹的助手回复，能够帮助解决指令中的问题，不捏造不支持的细节。",
    )
    skill_tags: list[str] = Field(
        ...,
        min_length=1,
        max_length=6,
        description="描述该示例所展示技能的简短标签。",
    )
    difficulty: Literal["easy", "medium", "hard"] = Field(
        ...,
        description="所生成训练样本的大致难度。",
    )


TRACE_DIGEST_SYSTEM_PROMPT = """\
你正在将真实的编程助手轨迹整理为有监督微调的训练数据。
请提取任务的实质内容，不要逐字复制冗长的代码块、日志或 Markdown 内容。
优先关注具体的仓库操作，而非泛泛的对话。若轨迹属于子链，请准确捕捉委托的子任务。
"""


TRACE_DIGEST_PROMPT = """\
根据以下 agent rollout 种子行创建简洁的轨迹摘要。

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

{% if message_count <= 20 %}
<trace_messages>
{{ messages }}
</trace_messages>
{% elif message_count <= 40 %}
<trace_opening_messages>
{{ messages[:10] }}
</trace_opening_messages>
<trace_closing_messages>
{{ messages[-10:] }}
</trace_closing_messages>
{% else %}
<trace_opening_messages>
{{ messages[:10] }}
</trace_opening_messages>
<trace_middle_messages>
{{ messages[message_count//2-5 : message_count//2+5] }}
</trace_middle_messages>
<trace_closing_messages>
{{ messages[-10:] }}
</trace_closing_messages>
{% endif %}

<final_assistant_message>
{{ final_assistant_message }}
</final_assistant_message>

要求：
- 进行摘要，不要粘贴冗长的代码、日志或 Markdown 段落。
- 聚焦于实际任务、仓库背景、关键操作和有价值的结果。
- 仅当轨迹教授了具体、可复用的助手行为时，才将 `training_value` 标记为 `high`。
- 当轨迹有一定价值但存在噪声或不完整时，使用 `medium`。
- 当轨迹主要是簿记操作、建议模式填充或过于特定于本次轨迹而难以泛化时，使用 `low`。
- 所有文件路径中的用户名（如 `/Users/alice/` 或 `C:\\Users\\bob\\`）替换为 `<user>`，不得在摘要中保留真实用户名。
"""


SFT_RECORD_SYSTEM_PROMPT = """\
你负责为编程助手创建高质量的有监督微调样本。
请生成能够教授有价值技术行为的独立指令-回复对。
轨迹摘要是权威来源。不要捏造摘要中未明确支持的文件路径、命令、配置键、包名、API 或代码。
若摘要暗示存在强实现示例但未提供具体内容，则给出有据可查的指导和结构，而非捏造的代码片段。
优先使用自然语言实现指导，而非代码块、配置片段或 Shell 命令。
"""


SFT_RECORD_PROMPT = """\
将以下轨迹摘要转化为一个优质的编程助手有监督微调样本。

<trace_digest>
{{ trace_digest }}
</trace_digest>

要求：
- 指令必须自包含且符合实际场景。
- 不得提及轨迹、会话、种子行，也不得说明这是从先前工作中蒸馏而来。
- 仅在仓库背景对任务有实质帮助时才予以保留。
- 回复应像优秀的助手那样直接回答指令，而非叙述轨迹中发生的事情。
- 优先提供可操作的技术帮助，而非事后总结。
- 避免使用 TODO、<path> 或"我会"等占位符。
- 若原始轨迹不完整或被中断，请编写最佳的下一步助手回复以推进任务。
- 不得捏造命令、文件路径、配置块、代码、包名或 API 名称，除非摘要明确支持。
- 若摘要仅支持高层次指导，则返回包含具体检查项、结构和注意事项的高层次回答，而非捏造实现细节。
- 优先使用简短的编号或要点列表，以自然语言表达。除非摘要明确包含相关内容，否则避免使用代码围栏和命令示例。
- 若摘要提到发生了预览或验证运行，但未提供具体调用方式，则用通用描述代替，不要捏造命令。
- 保持回复简洁、高信息密度，理想情况下不超过 220 个词。
- 指令和回复中不得出现真实用户名或用户目录路径（如 `/Users/alice/` 或 `C:\\Users\\bob\\`），如有需要用 `<user>` 替代。
"""


SFT_JUDGE_SYSTEM_PROMPT = """\
你是编程助手有监督微调数据的严格审核员。
以轨迹摘要为真实来源，评估候选样本是否值得保留。
捏造实现细节是严重缺陷。若回复捏造了摘要不支持的命令、代码、配置键、文件名、API 或包细节，须给出严厉评分。
"""


SFT_JUDGE_PROMPT = """\
评估以下编程助手候选有监督微调样本。

轨迹摘要：
{{ trace_digest }}

候选指令：
{{ sft_record.instruction }}

候选回复：
{{ sft_record.response }}

硬性规则：
- 对捏造的命令、代码、配置键、文件名、API 或包细节进行扣分，若这些内容在摘要中没有明确依据。
- 优先选择有据可查的建议性回答，而非捏造的实现代码片段。
"""


SFT_JUDGE_SCORES = [
    dd.Score(
        name="groundedness",
        description="候选样本是否明确基于轨迹摘要，而非泛泛的填充内容？",
        options={
            4: "与轨迹摘要高度吻合，任务细节忠实度强。",
            3: "基本吻合，但略显泛化或过度概括。",
            2: "部分吻合，但缺失轨迹中的重要具体内容。",
            1: "与轨迹摘要关联较弱，内容较为泛泛。",
            0: "与轨迹摘要无关联。",
        },
    ),
    dd.Score(
        name="standalone_task",
        description="新读者在不查看原始轨迹的情况下，能否理解该指令？",
        options={
            4: "完全自包含，可立即理解。",
            3: "基本自包含，有少量背景缺失。",
            2: "可以理解，但明显依赖隐藏的轨迹背景。",
            1: "不看轨迹难以理解。",
            0: "不自包含。",
        },
    ),
    dd.Score(
        name="response_quality",
        description="助手回复的有用性、技术具体性和指令遵循程度如何？",
        options={
            4: "非常有用，技术细节具体，直接回应指令。",
            3: "总体有用，有少量遗漏或冗余。",
            2: "部分有帮助，但内容浅显、模糊或不均衡。",
            1: "回复质量低，存在重大缺陷。",
            0: "回复无用或有误。",
        },
    ),
    dd.Score(
        name="faithfulness",
        description="候选样本是否避免捏造轨迹摘要不支持的实现细节？",
        options={
            4: "忠实于摘要，未捏造任何有意义的不支持细节。",
            3: "基本忠实，有少量推测性细节。",
            2: "存在明显捏造细节或过度自信的推断。",
            1: "捏造了大量不支持的实现细节。",
            0: "严重不忠实于摘要。",
        },
    ),
    dd.Score(
        name="training_utility",
        description="该样本是否值得保留在编程助手的 SFT 数据集中？",
        options={
            4: "非常优质的 SFT 样本，值得保留。",
            3: "有一定价值的 SFT 样本。",
            2: "边缘样本，性价比可能不高。",
            1: "较差的 SFT 样本。",
            0: "不应保留。",
        },
    ),
]


def build_config(
    trace_dir: Path | None,
    rollout_format: dd.AgentRolloutFormat,
    model_alias: str,
    judge_model_alias: str,
    *,
    sampling_strategy: dd.SamplingStrategy,
    selection_strategy: dd.PartitionBlock | None,
) -> dd.DataDesignerConfigBuilder:
    config_builder = dd.DataDesignerConfigBuilder()
    seed_source = build_seed_source(trace_dir=trace_dir, rollout_format=rollout_format)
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
            model_alias=judge_model_alias,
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
                "groundedness_score >= 3 and "
                "standalone_task_score >= 3 and "
                "response_quality_score >= 3 and "
                "faithfulness_score >= 4 and "
                "training_utility_score >= 3 and "
                "trace_training_value != 'low' "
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
        help="要读取的内置 rollout 格式。",
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=None,
        help=(
            "包含 rollout 轨迹文件的目录（可选）。`atif` 格式需要独立 JSON 轨迹文件，"
            "必须通过此参数指定。省略时，`claude_code` 默认使用 ~/.claude/projects，"
            "`codex` 默认使用 ~/.codex/sessions，`hermes_agent` 默认使用 ~/.hermes/sessions。"
        ),
    )
    parser.add_argument("--model-alias", type=str, default="minimax-text")
    parser.add_argument(
        "--judge-model-alias",
        type=str,
        default="openrouter-reasoning",
        help="评判器使用的模型别名，默认 openrouter-reasoning (Gemini)。",
    )
    parser.add_argument("--num-records", type=int, default=5)
    parser.add_argument("--artifact-path", type=str, default=None)
    parser.add_argument("--dataset-name", type=str, default="agent_rollout_trace_workflows")
    parser.add_argument(
        "--preview",
        action="store_true",
        help="以预览模式运行，将生成的数据集保留在内存中。",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="在采样前对标准化后的轨迹行进行随机打乱。",
    )
    parser.add_argument(
        "--partition-index",
        type=int,
        default=None,
        help="大型轨迹语料库的可选分区索引。",
    )
    parser.add_argument(
        "--num-partitions",
        type=int,
        default=None,
        help="大型轨迹语料库的可选总分区数。",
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


def build_seed_source(
    trace_dir: Path | None,
    rollout_format: dd.AgentRolloutFormat,
) -> dd.AgentRolloutSeedSource:
    if rollout_format == dd.AgentRolloutFormat.ATIF and trace_dir is None:
        raise ValueError("使用 --format atif 时，必须指定 --trace-dir。")
    seed_source_kwargs: dict[str, str | dd.AgentRolloutFormat] = {"format": rollout_format}
    if trace_dir is not None:
        seed_source_kwargs["path"] = str(trace_dir)
    return dd.AgentRolloutSeedSource(**seed_source_kwargs)


def main() -> None:
    args = build_arg_parser().parse_args()
    rollout_format = dd.AgentRolloutFormat(args.format)
    trace_dir = args.trace_dir.expanduser().resolve() if args.trace_dir is not None else None
    sampling_strategy = dd.SamplingStrategy.SHUFFLE if args.shuffle else dd.SamplingStrategy.ORDERED
    selection_strategy = resolve_selection_strategy(args.partition_index, args.num_partitions)

    judge_model_alias = args.judge_model_alias or args.model_alias
    config_builder = build_config(
        trace_dir=trace_dir,
        rollout_format=rollout_format,
        model_alias=args.model_alias,
        judge_model_alias=judge_model_alias,
        sampling_strategy=sampling_strategy,
        selection_strategy=selection_strategy,
    )
    results = run_recipe(
        config_builder,
        num_records=args.num_records,
        artifact_path=args.artifact_path,
        dataset_name=args.dataset_name,
        preview=args.preview,
    )

    if args.preview:
        print(f"预览模式已在内存中生成 {len(results.dataset)} 行数据。")
    else:
        print(f"数据集已保存至：{results.artifact_storage.final_dataset_path}")
    results.display_sample_record()


if __name__ == "__main__":
    main()
