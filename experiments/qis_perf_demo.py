#!/usr/bin/env python3

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
"""
qis_perf_demo.py — 演示 qis_perf 用法

对项目内多个 .qis2 文件做性能分析, 输出综合报告。
"""
import os
import sys
import json
from pathlib import Path

_ROOT = _Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

from qis_perf import QISPerfAnalyzer
from qis_perf.report import render_markdown, render_json
from qis_perf.baseline import compare_baseline, BaselineKind
from qis_perf.hotspot import diagnose_unbalance, recommend


def main():
    # 找到所有 .qis2 文件
    qis2_files = sorted(_ROOT.glob("*.qis2"))
    if not qis2_files:
        print("未找到 .qis2 文件")
        return 1

    # 限制最多 5 个 demo
    targets = [f for f in qis2_files[:5] if f.stat().st_size > 0]
    if not targets:
        print("找到的 .qis2 文件均为空, 跳过")
        return 1

    print("=" * 70)
    print(f"QIS 性能分析 demo (qis_perf v{QISPerfAnalyzer.__module__})")
    print("=" * 70)

    summaries = []
    for f in targets:
        print(f"\n>>> 分析 {f.name}")
        try:
            analyzer = QISPerfAnalyzer(str(f))
            result = analyzer.run(max_cycles=1000)
            print(result.summary_line())

            # 基线对比
            bl = compare_baseline(result, BaselineKind.RISCV)
            print(f"    {bl.summary()}")

            # 均衡性
            diag = diagnose_unbalance(result)
            print(f"    均衡性: H={diag['entropy_norm']:.3f}, 主导={diag['dominant_family']} ({diag['dominance']*100:.0f}%)")

            # 建议
            recs = recommend(result)
            for r in recs:
                print(f"    {r}")

            summaries.append({
                "file": f.name,
                "inst": result.total_instructions,
                "cycles": result.total_cycles,
                "ipc": round(result.ipc, 3),
                "stall": result.stall_cycles,
            })
        except Exception as e:
            print(f"    [ERR] {e}")

    # 总结
    print("\n" + "=" * 70)
    print("总结")
    print("=" * 70)
    print(f"{'文件':<30} {'指令':>6} {'周期':>6} {'IPC':>6} {'停顿':>6}")
    print("-" * 70)
    for s in summaries:
        print(f"{s['file']:<30} {s['inst']:>6} {s['cycles']:>6} "
              f"{s['ipc']:>6.3f} {s['stall']:>6}")

    if summaries:
        avg_ipc = sum(s["ipc"] for s in summaries) / len(summaries)
        print("-" * 70)
        print(f"平均 IPC: {avg_ipc:.3f}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
