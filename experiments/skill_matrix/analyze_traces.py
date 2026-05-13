# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""本地 Claude Code 会话数据统计

读取 chunks.parquet，展示工具调用数分布，辅助决策采样策略。

Run:
    uv run analyze_traces.py
    uv run analyze_traces.py --chunks output/chunks/chunks.parquet
"""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path


def analyze(chunks_path: Path) -> None:
    import pandas as pd

    if not chunks_path.exists():
        print(f"未找到 chunks 文件：{chunks_path}")
        print("请先运行：uv run extract_traces.py --output-format chunks --stats")
        return

    df = pd.read_parquet(chunks_path)
    n = len(df)
    tc = df["num_tools"].sort_values()

    print(f"\n{'=' * 50}")
    print(f"  chunks 统计  ({chunks_path})")
    print(f"{'=' * 50}")
    print(f"总 chunk 数     : {n}")
    print("工具调用数分布  :")
    print(f"  min / median / max : {int(tc.min())} / {int(tc.median())} / {int(tc.max())}")
    print(f"  p25 / p75 / p90    : {int(tc.quantile(0.25))} / {int(tc.quantile(0.75))} / {int(tc.quantile(0.90))}")

    print("\n分段统计：")
    buckets = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 9), (10, 19), (20, 999)]
    for lo, hi in buckets:
        mask = (df["num_tools"] >= lo) & (df["num_tools"] <= hi)
        cnt = mask.sum()
        label = f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 999 else f"≥{lo}")
        bar = "█" * (cnt * 30 // n) if n else ""
        print(f"  {label:>6} 步 : {cnt:>4} 条  {bar}")

    print("\n来源项目：")
    for proj, cnt in df["project"].value_counts().items():
        print(f"  {proj}: {cnt} 条")

    print(f"\n{'=' * 50}")


def main() -> None:
    p = ArgumentParser(description="统计 chunks.parquet 的工具调用分布。")
    p.add_argument("--chunks", type=Path, default=Path("output/chunks/chunks.parquet"))
    args = p.parse_args()
    analyze(args.chunks)


if __name__ == "__main__":
    main()
