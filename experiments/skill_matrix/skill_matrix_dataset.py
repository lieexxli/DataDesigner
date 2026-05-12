# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Claude Code 技能矩阵合成 SFT 数据集

用 DataDesigner 从零生成覆盖 Claude Code 全部核心工具的 agent 轨迹训练数据。
以技能矩阵（primary_tool × task_pattern × domain × difficulty）控制数据分布。

Run:
    uv run skill_matrix_dataset.py --preview --num-records 2
    uv run skill_matrix_dataset.py --num-records 100 --shuffle
    uv run skill_matrix_dataset.py --num-records 432
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

from pydantic import BaseModel, Field

import data_designer.config as dd
from data_designer.interface import DataDesigner
from data_designer.interface.data_designer import ResumeMode

# ── 技能矩阵维度 ──────────────────────────────────────────────────────────────

TOOLS = ["Bash", "Read", "Edit", "Write", "Glob", "Grep", "Agent", "WebSearch", "WebFetch", "LSP"]
PATTERNS = ["single_step", "two_step", "multi_step", "planning"]
DOMAINS = ["Python", "TypeScript", "Go", "general", "docs", "Git"]
DIFFICULTIES = ["easy", "medium", "hard"]

MODEL_NAME = "MiniMax-M2.7"
DEFAULT_ALIAS = "minimax-text"

# ── 语言指令 ──────────────────────────────────────────────────────────────────

LANGUAGE_INSTRUCTIONS: dict[str, str] = {
    "en": "",  # 默认英文，不追加任何指令
    "zh": (
        "\nLANGUAGE REQUIREMENT: Write ALL natural-language text in Simplified Chinese (简体中文). "
        "This applies to: task_description, code_context descriptions, reasoning, result explanations, "
        "plan, conclusion, and success_criteria. "
        "Keep English-only for: code snippets, file paths, variable names, shell commands, "
        "tool args, URLs, error messages, and log output."
    ),
}

# ── Pydantic Schema ───────────────────────────────────────────────────────────


class TaskScenario(BaseModel):
    task_description: str = Field(
        ...,
        description="Standalone, self-contained user request for the coding assistant.",
    )
    code_context: str = Field(
        ...,
        description=(
            "Relevant code snippet, file content, or shell output that grounds the task. "
            "Must contain actual code (10-30 lines), not placeholders."
        ),
    )
    expected_tools: list[str] = Field(
        ...,
        min_length=1,
        max_length=4,
        description="Ordered list of Claude Code tools the agent should use (Bash/Read/Edit/Write/Glob/Grep/Agent/WebSearch/WebFetch/LSP).",
    )
    success_criteria: str = Field(
        ...,
        description="One sentence describing what a correct, complete solution looks like.",
    )


class AgentStep(BaseModel):
    reasoning: str = Field(
        ...,
        description="One sentence: why this tool is being called and what we expect to learn.",
    )
    tool: str = Field(
        ...,
        description="Exact tool name: Bash / Read / Edit / Write / Glob / Grep / Agent / WebSearch / WebFetch / LSP",
    )
    args: str = Field(
        ...,
        description='Tool arguments as a compact JSON string, e.g. {"file_path": "src/main.py"} or {"command": "pytest", "description": "run tests"}. Never empty — always include at least one argument.',
    )
    result: str = Field(
        ...,
        description=(
            "Realistic simulated output of this tool call (10-30 lines). "
            "For Read: paste realistic file content. "
            "For Bash: paste realistic terminal output. "
            "For Glob/Grep: paste realistic file/match list. "
            "For Edit/Write: confirm with 'File updated.' or 'File created.' "
            "For WebSearch: paste realistic search result titles and URLs. "
            "For WebFetch: paste realistic extracted page content (key paragraphs). "
            "For LSP: paste realistic symbol info, references list, or type errors."
        ),
    )


class AgentTrajectory(BaseModel):
    plan: str = Field(
        ...,
        description="One or two sentences describing the overall approach before starting.",
    )
    steps: list[AgentStep] = Field(
        ...,
        min_length=1,
        max_length=6,
        description="Ordered sequence of tool calls, each with reasoning, args, and simulated result.",
    )
    conclusion: str = Field(
        ...,
        description="Final answer or summary after completing all steps.",
    )


# ── Prompts ───────────────────────────────────────────────────────────────────

SCENARIO_SYSTEM_PROMPT = """\
You are a training data designer for AI coding assistants.
Generate realistic, self-contained tasks that a developer would actually ask Claude Code.
Ground every task in concrete code, files, or terminal output — never abstract placeholders like <your_file>.
The task must be solvable primarily with the specified tool(s) at the specified difficulty.
"""

SCENARIO_PROMPT = """\
Design one realistic coding assistant task with these constraints:

primary_tool: {{ primary_tool }}
task_pattern: {{ task_pattern }}
domain: {{ domain }}
difficulty: {{ difficulty }}

Rules:
- task_description: self-contained, no references to "the file from earlier".
- expected_tools: must start with {{ primary_tool }}.
- difficulty guide:
    easy: one obvious correct answer, clear scope.
    medium: requires judgment, multiple valid approaches.
    hard: multi-file changes, edge cases, or ambiguous requirements.

{% if primary_tool == "Read" %}
SPECIAL RULE for Read tasks:
- code_context must show ONLY the file tree / directory listing with file names and brief descriptions.
  Example: "src/auth/middleware.py (120 lines) — JWT validation logic"
- Never reveal actual file content in code_context — the agent must Read to discover it.

{% elif primary_tool == "Write" %}
SPECIAL RULE for Write tasks:
- The task is to CREATE a new file that does not yet exist.
- code_context should show the surrounding project structure or interface/type definitions the new file must conform to.
- task_description must make clear what the new file should contain (e.g. "create a new module", "add a config file", "write a test suite for X").
- success_criteria: the new file exists and is correct.

{% elif primary_tool == "WebSearch" %}
SPECIAL RULE for WebSearch tasks:
- The task requires finding external information (library docs, best practices, API specs, error solutions).
- code_context should show the code or error that prompted the search — NOT the search results.
- task_description: "search for X" or "find how to Y" — the answer is not in the codebase.
- success_criteria: agent finds and applies the correct information from search.

{% elif primary_tool == "WebFetch" %}
SPECIAL RULE for WebFetch tasks:
- The task requires reading a specific URL (a changelog, an API spec, a GitHub issue, an RFC).
- code_context must include the actual URL to fetch (e.g. https://docs.example.com/api or a GitHub URL).
- task_description: "read this URL and extract X" or "fetch the changelog at <url> and summarise breaking changes".
- success_criteria: agent extracts the correct information from the page.

{% elif primary_tool == "LSP" %}
SPECIAL RULE for LSP tasks:
- The task uses code-intelligence operations: find references, jump to definition, list type errors, trace a call hierarchy.
- code_context must show real code with named symbols the LSP query targets (function names, class names, interfaces).
- task_description: "find all callers of X", "jump to definition of Y", "list type errors in Z", "show implementations of interface W".
- success_criteria: agent navigates the code correctly using LSP results.

{% else %}
- code_context: must contain ACTUAL code/output (10-30 lines), not a placeholder.
{% endif %}

{% if task_pattern == "planning" %}
SPECIAL RULE for planning tasks:
- The task asks the agent to produce a PLAN only — not to execute changes.
- task_description must explicitly say "create a plan", "outline the steps", or "design the approach".
- expected_tools should reflect planning tools: TodoWrite, Agent, Read (to gather context), Glob/Grep (to survey scope).
- success_criteria should describe what a good plan document looks like, not working code.
{% elif task_pattern == "single_step" %}
- expected_tools: exactly 1 tool.
{% elif task_pattern == "two_step" %}
- expected_tools: exactly 2 tools (e.g. Grep then Edit).
{% elif task_pattern == "multi_step" %}
- expected_tools: 3-5 tools, each serving a DIFFERENT purpose (e.g. Glob→Read→Edit→Bash, not Read+Edit repeated per file).
- AVOID tasks like "update every file" or "rename X in all files" — these generate one tool call per file and blow up step count.
- Good multi_step: explore → understand → modify → verify (different operations).
{% endif %}
"""

AGENT_SYSTEM_PROMPT = """\
You are Claude Code, an AI coding assistant. Generate a realistic agent trajectory as structured JSON.

Available tools:
- Bash(command, description): run shell commands, tests, git operations
- Read(file_path): read a file and return its full contents
- Edit(file_path, old_string, new_string): make a precise targeted edit to an existing file
- Write(file_path, content): create a new file or overwrite an existing one
- Glob(pattern): find files matching a glob pattern
- Grep(pattern, path): search file contents with regex
- Agent(prompt): delegate a subtask to a subagent
- WebSearch(query): search the web; returns titles and URLs of relevant results
- WebFetch(url, prompt): fetch a specific URL and extract information from it
- LSP(operation, ...): code intelligence — find_references(symbol, file), go_to_definition(symbol, file), get_type_errors(file), list_symbols(file)

Rules for filling the trajectory:
- `reasoning`: one sentence explaining WHY before calling the tool.
- `result`: simulate a REALISTIC output (10-30 lines). Never leave it generic.
  - Read → paste plausible file content consistent with the task context.
  - Bash → paste realistic terminal output (exit codes, stdout, timing).
  - Glob → list realistic matching file paths.
  - Grep → list realistic matching lines with line numbers.
  - Edit → "File updated successfully."
  - Write → "File created successfully." followed by a brief summary of what was written.
  - WebSearch → paste 3-5 realistic search results with titles and URLs.
  - WebFetch → paste key extracted content from the page (relevant paragraphs, 10-20 lines).
  - LSP → paste realistic symbol locations, reference list, or type error messages.
- Use the minimum steps needed. No redundant calls.
- For planning tasks: steps should be Read/Glob/Grep/LSP to gather context; conclusion is the plan document.
"""

AGENT_PROMPT = """\
Task: {{ task_scenario.task_description }}

<context>
{{ task_scenario.code_context }}
</context>

Expected tools: {{ task_scenario.expected_tools | string }}
Success criteria: {{ task_scenario.success_criteria }}

{% if task_pattern == "planning" %}
Produce a structured plan in `conclusion`. Steps should only gather context (Read/Glob/Grep).
{% endif %}

Generate the agent trajectory as structured JSON.
"""

JUDGE_SYSTEM_PROMPT = """\
You are a strict curator of AI coding assistant training data.
Score whether the agent response is realistic, efficient, and correct.
Penalize unnecessary tool calls, hallucinated file paths, vague reasoning, or responses that don't match the task.
"""

JUDGE_PROMPT = """\
Evaluate this agent trajectory as training data for a coding assistant.

Task: {{ task_scenario.task_description }}
Expected tools: {{ task_scenario.expected_tools }}
Success criteria: {{ task_scenario.success_criteria }}

Agent trajectory ({{ agent_trajectory.steps | length }} steps):
{{ agent_trajectory | string }}
"""

JUDGE_SCORES = [
    dd.Score(
        name="tool_appropriateness",
        description="Did the agent use the right tools in the right order?",
        options={
            4: "Exactly the right tools, optimal order.",
            3: "Right tools but minor inefficiency.",
            2: "Partially correct tool usage.",
            1: "Wrong tools or missing key steps.",
            0: "No meaningful tool usage.",
        },
    ),
    dd.Score(
        name="step_efficiency",
        description="Were all steps necessary? No redundant calls?",
        options={
            4: "Minimal, efficient steps.",
            3: "One unnecessary step.",
            2: "Several redundant steps.",
            1: "Many unnecessary steps.",
            0: "Extremely inefficient.",
        },
    ),
    dd.Score(
        name="correctness",
        description="Does the response correctly solve the task per success criteria?",
        options={
            4: "Fully correct and complete.",
            3: "Mostly correct, minor gap.",
            2: "Partially correct.",
            1: "Mostly incorrect.",
            0: "Incorrect or off-topic.",
        },
    ),
    dd.Score(
        name="realism",
        description="Does this look like real Claude Code behavior, not generic LLM chat?",
        options={
            4: "Indistinguishable from real Claude Code output.",
            3: "Realistic with minor quirks.",
            2: "Somewhat realistic.",
            1: "Generic LLM response, not agent-like.",
            0: "Clearly not agent behavior.",
        },
    ),
]


# ── Config builder ────────────────────────────────────────────────────────────


def build_config(
    model_alias: str = DEFAULT_ALIAS,
    sampling_strategy: dd.SamplingStrategy = dd.SamplingStrategy.SHUFFLE,
    language: str = "en",
) -> dd.DataDesignerConfigBuilder:
    config_builder = dd.DataDesignerConfigBuilder()
    # 使用内置 minimax-text 别名，DataDesignerConfigBuilder 已预配置
    lang_note = LANGUAGE_INSTRUCTIONS.get(language, "")
    scenario_sys = SCENARIO_SYSTEM_PROMPT + lang_note
    agent_sys = AGENT_SYSTEM_PROMPT + lang_note

    # 1. 技能矩阵 Sampler 列
    config_builder.add_column(
        dd.SamplerColumnConfig(
            name="primary_tool",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(values=TOOLS),
        )
    )
    config_builder.add_column(
        dd.SamplerColumnConfig(
            name="task_pattern",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(values=PATTERNS),
        )
    )
    config_builder.add_column(
        dd.SamplerColumnConfig(
            name="domain",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(values=DOMAINS),
        )
    )
    config_builder.add_column(
        dd.SamplerColumnConfig(
            name="difficulty",
            sampler_type=dd.SamplerType.CATEGORY,
            params=dd.CategorySamplerParams(values=DIFFICULTIES),
        )
    )

    # 2. 场景生成（结构化）
    config_builder.add_column(
        dd.LLMStructuredColumnConfig(
            name="task_scenario",
            model_alias=model_alias,
            output_format=TaskScenario,
            system_prompt=scenario_sys,
            prompt=SCENARIO_PROMPT,
        )
    )

    # 3. Agent 轨迹生成（结构化，Pydantic 强制格式）
    config_builder.add_column(
        dd.LLMStructuredColumnConfig(
            name="agent_trajectory",
            model_alias=model_alias,
            output_format=AgentTrajectory,
            system_prompt=agent_sys,
            prompt=AGENT_PROMPT,
        )
    )

    # 4. 质量评分
    config_builder.add_column(
        dd.LLMJudgeColumnConfig(
            name="quality",
            model_alias=model_alias,
            system_prompt=JUDGE_SYSTEM_PROMPT,
            prompt=JUDGE_PROMPT,
            scores=JUDGE_SCORES,
        )
    )

    # 5. 展平评分列
    for score_name in ["tool_appropriateness", "step_efficiency", "correctness", "realism"]:
        config_builder.add_column(
            dd.ExpressionColumnConfig(
                name=f"{score_name}_score",
                expr=(f"{{{{ quality.{score_name}.score if quality.{score_name}.score is not none else 0 }}}}"),
                dtype="int",
            )
        )

    # 6. SFT 展平列
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="sft_instruction",
            expr="{{ task_scenario.task_description }}",
        )
    )
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="sft_response",
            expr="{{ agent_trajectory.conclusion }}",
        )
    )
    # 完整轨迹序列化为字符串，供导出脚本重建多轮对话
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="sft_trace",
            expr="{{ agent_trajectory | string }}",
        )
    )

    # 7. 综合推荐（4 项均 ≥ 3）
    config_builder.add_column(
        dd.ExpressionColumnConfig(
            name="recommended_for_sft",
            expr=(
                "{{ tool_appropriateness_score >= 3 and "
                "step_efficiency_score >= 3 and "
                "correctness_score >= 3 and "
                "realism_score >= 3 }}"
            ),
            dtype="bool",
        )
    )

    return config_builder


# ── CLI ───────────────────────────────────────────────────────────────────────


def build_arg_parser() -> ArgumentParser:
    p = ArgumentParser(description="Generate Claude Code skill matrix SFT dataset.")
    p.add_argument("--model-alias", default=DEFAULT_ALIAS)
    p.add_argument("--num-records", type=int, default=10)
    p.add_argument("--artifact-path", default="output/skill_matrix_dataset")
    p.add_argument("--dataset-name", default="claude_code_skill_matrix")
    p.add_argument("--preview", action="store_true")
    p.add_argument("--shuffle", action="store_true")
    p.add_argument(
        "--language",
        choices=["en", "zh"],
        default="en",
        help="Output language: en (default) or zh (Simplified Chinese)",
    )
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    sampling = dd.SamplingStrategy.SHUFFLE if args.shuffle else dd.SamplingStrategy.ORDERED
    config = build_config(model_alias=args.model_alias, sampling_strategy=sampling, language=args.language)
    designer = DataDesigner(artifact_path=args.artifact_path)

    if args.preview:
        results = designer.preview(config, num_records=args.num_records)
        print(f"Preview: {len(results.dataset)} rows in memory.")
    else:
        results = designer.create(
            config,
            num_records=args.num_records,
            dataset_name=args.dataset_name,
            resume=ResumeMode.IF_POSSIBLE,
        )
        base = Path(results.artifact_storage.final_dataset_path)
        csv_path = results.export(base / "dataset.csv")
        jsonl_path = results.export(base / "dataset.jsonl")

        # ShareGPT 多轮训练格式（过滤 avg_score ≥ 3）
        from export_sharegpt import export as export_sft

        sft_path = base / "sft_sharegpt.jsonl"
        n_sft = export_sft(base, sft_path, min_score=3.0)

        print(f"Saved to : {base}")
        print(f"  CSV            → {csv_path}")
        print(f"  JSONL          → {jsonl_path}")
        print(f"  sft_sharegpt   → {sft_path}  ({n_sft} recommended)")

    results.display_sample_record()


if __name__ == "__main__":
    main()
