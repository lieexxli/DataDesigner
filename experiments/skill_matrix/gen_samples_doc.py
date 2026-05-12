"""生成样本可读文档 SAMPLES.md"""

from __future__ import annotations

import glob

import pandas as pd


def trunc(s: str, n: int) -> str:
    s = str(s)
    return s[:n] + "…" if len(s) > n else s


def render_result(result: str, indent: str = "  ", max_len: int = 300) -> str:
    r = result[:max_len] + ("…" if len(result) > max_len else "")
    return "\n".join(indent + line for line in r.splitlines())


def main() -> None:
    parquets = sorted(glob.glob("output/skill_matrix_dataset/*/parquet-files/batch_00000.parquet"))
    latest = parquets[-1]
    df = pd.read_parquet(latest)

    # 从路径提取批次名和时间戳
    batch_dir = latest.split("skill_matrix_dataset")[1].split("parquet")[0].strip("\\/")
    # e.g. claude_code_skill_matrix_05-12-2026_220610
    parts = batch_dir.split("_")
    date_str = parts[-2] if len(parts) >= 2 else "unknown"

    lines: list[str] = []

    # ── 标题 ──
    lines += [
        "# 技能矩阵样本报告",
        "",
        f"> **批次：** `{batch_dir}`  ",
        f"> **生成时间：** {date_str}  ",
        f"> **通过率：** {int(df['recommended_for_sft'].sum())}/{len(df)}  ",
        f"> **平均分：** tool={df['tool_appropriateness_score'].mean():.2f}"
        f"  step={df['step_efficiency_score'].mean():.2f}"
        f"  correct={df['correctness_score'].mean():.2f}"
        f"  realism={df['realism_score'].mean():.2f}",
        "",
        "---",
        "",
    ]

    # ── 汇总表 ──
    lines += [
        "## 汇总",
        "",
        "| # | 工具/交互/权限/领域/难度 | 任务（截断） | 步骤链 | T/S/C/R | 推荐 |",
        "|---|---|---|---|:---:|:---:|",
    ]
    for i, row in df.iterrows():
        ts = row.task_scenario if isinstance(row.task_scenario, dict) else {}
        traj = row.agent_trajectory if isinstance(row.agent_trajectory, dict) else {}
        steps = traj.get("steps", [])
        tool_chain = "→".join(s.get("tool", "?") for s in steps)
        scores = (
            f"{row.tool_appropriateness_score}/{row.step_efficiency_score}/{row.correctness_score}/{row.realism_score}"
        )
        ok = "✅" if row.recommended_for_sft else "❌"
        task = trunc(ts.get("task_description", ""), 55).replace("|", "｜")
        matrix = f"{row.primary_tool}/{row.interaction_style}/{row.permission_mode}/{row.domain}/{row.difficulty}"
        lines.append(f"| {i + 1} | {matrix} | {task} | {tool_chain} | {scores} | {ok} |")

    lines += ["", "---", ""]

    # ── 每条详情 ──
    for i, row in df.iterrows():
        ts = row.task_scenario if isinstance(row.task_scenario, dict) else {}
        traj = row.agent_trajectory if isinstance(row.agent_trajectory, dict) else {}
        steps = traj.get("steps", [])
        ok_label = "✅ 推荐" if row.recommended_for_sft else "❌ 未推荐"
        matrix = (
            f"{row.primary_tool} / {row.interaction_style} / {row.permission_mode} / {row.domain} / {row.difficulty}"
        )
        scores = (
            f"tool={row.tool_appropriateness_score}  "
            f"step={row.step_efficiency_score}  "
            f"correct={row.correctness_score}  "
            f"realism={row.realism_score}"
        )

        lines += [
            f"## 样本 {i + 1} — {ok_label}",
            "",
            f"**矩阵：** `{matrix}`  ",
            f"**评分：** {scores}",
            "",
        ]

        # 任务
        lines += [
            "### 任务",
            "",
            str(ts.get("task_description", "")),
            "",
        ]

        # 上下文
        ctx = trunc(str(ts.get("code_context", "")), 500)
        lines += [
            "### 上下文",
            "",
            "```",
            ctx,
            "```",
            "",
            f"**预期工具：** `{ts.get('expected_tools', [])}`  ",
            f"**成功标准：** {ts.get('success_criteria', '')}",
            "",
        ]

        # 对话轨迹
        lines += [
            "### 对话轨迹",
            "",
            f"**计划：** {traj.get('plan', '')}",
            "",
        ]

        for j, s in enumerate(steps):
            args_str = trunc(str(s.get("args", "")), 100)
            result_block = render_result(str(s.get("result", "")), "  ")
            lines += [
                f"**Step {j + 1} · {s.get('tool', '?')}**",
                "",
                f"- 思路：{s.get('reasoning', '')}",
                f"- 参数：`{args_str}`",
                "",
                "  输出：",
                "  ```",
                result_block,
                "  ```",
                "",
            ]

        conc = trunc(str(traj.get("conclusion", "")), 600)
        lines += [
            "**结论：**",
            "",
            conc,
            "",
            "---",
            "",
        ]

    with open("SAMPLES.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"✅ 写入完成：SAMPLES.md（{len(lines)} 行）")


if __name__ == "__main__":
    main()
