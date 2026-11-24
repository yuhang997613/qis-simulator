"""qis_perf CLI 入口

用法:
  python -m qis_perf <file.qis2>                    # Markdown 报告 (stdout)
  python -m qis_perf <file.qis2> --format json      # JSON 报告
  python -m qis_perf <file.qis2> -o report.md        # 写入文件
  python -m qis_perf <file.qis2> --top 5            # Top 5 热点
  python -m qis_perf <file.qis2> --baseline riscv   # 对比 RISC-V 基线
  python -m qis_perf <file.qis2> --recommend        # 输出优化建议
  python -m qis_perf --test                         # 跑内建测试
"""
from __future__ import annotations
import argparse
import sys
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS_DIR)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from qis_perf import QISPerfAnalyzer, __version__
from qis_perf.report import render_markdown, render_json, write_report
from qis_perf.baseline import compare_baseline, BaselineKind, compare_all
from qis_perf.hotspot import diagnose_unbalance, recommend


def main():
    ap = argparse.ArgumentParser(
        prog="qis_perf",
        description="QIS 指令集性能分析器 v" + __version__,
    )
    ap.add_argument("input", nargs="?", help="输入 .qis2 文件")
    ap.add_argument("--format", choices=["md", "json"], default="md",
                    help="报告格式 (默认 md)")
    ap.add_argument("-o", "--output", help="输出文件路径")
    ap.add_argument("--top", type=int, default=10, help="热点 Top N (默认 10)")
    ap.add_argument("--cycles", type=int, default=100000, help="最大仿真周期")
    ap.add_argument("--baseline", choices=["riscv", "gpu", "ideal"],
                    help="对比基线")
    ap.add_argument("--baseline-all", action="store_true", help="全基线对比")
    ap.add_argument("--recommend", action="store_true", help="输出优化建议")
    ap.add_argument("--unbalance", action="store_true", help="输出指令族均衡性")
    ap.add_argument("--quiet", action="store_true", help="只输出报告, 不打印摘要")
    ap.add_argument("--test", action="store_true", help="跑内建测试")
    ap.add_argument("--version", action="version", version=f"qis_perf {__version__}")

    args = ap.parse_args()

    if args.test:
        return _run_builtin_test()

    if not args.input:
        ap.print_help()
        return 1

    if not os.path.exists(args.input):
        print(f"ERROR: 文件不存在: {args.input}", file=sys.stderr)
        return 1

    # 1. 分析
    try:
        analyzer = QISPerfAnalyzer(args.input)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    result = analyzer.run(max_cycles=args.cycles)

    # 2. 报告
    if args.format == "json":
        content = render_json(result)
    else:
        content = render_markdown(result, top_n=args.top)

    # 3. 可选增强
    if args.baseline:
        bl = compare_baseline(result, BaselineKind(args.baseline))
        content += "\n\n## 基线对比\n\n" + bl.summary() + "\n"
    if args.baseline_all:
        content += "\n\n" + compare_all(result) + "\n"
    if args.unbalance:
        diag = diagnose_unbalance(result)
        content += (
            "\n\n## 指令族均衡性\n\n"
            f"- 归一化熵: {diag['entropy_norm']}\n"
            f"- 主导族: {diag['dominant_family']} ({diag['dominance']*100:.1f}%)\n"
        )
    if args.recommend:
        recs = recommend(result)
        content += "\n\n## 优化建议\n\n" + "\n".join(f"- {r}" for r in recs) + "\n"

    # 4. 输出
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(content)
        if not args.quiet:
            print(f"报告已写入: {args.output}")
    else:
        print(content)

    if not args.quiet:
        print(f"\n{result.summary_line()}", file=sys.stderr)

    return 0


def _run_builtin_test():
    """内建测试: 模拟一个 WOP 重的工作负载"""
    print("=" * 60)
    print("qis_perf 内建测试")
    print("=" * 60)

    # 1. 空结果
    r = type("R", (), {
        "source_file": "<empty>",
        "total_instructions": 0, "total_cycles": 0,
        "inst_retired": 0, "ipc": 0.0,
        "stall_cycles": 0, "barrier_count": 0,
        "bubble_count": 0, "sim_time_ms": 0.0,
        "family_stats": {}, "hotspots": [], "warnings": ["empty"],
        "summary_line": lambda self: "<empty>",
    })()

    md = render_markdown(r)
    assert "# QIS 性能分析报告" in md
    print("[OK] 1) 空结果 Markdown 报告")

    js = render_json(r)
    assert '"source_file"' in js
    print("[OK] 2) 空结果 JSON 报告")

    # 2. 基线对比
    r2 = type("R2", (), {
        "ipc": 0.65, "stall_cycles": 5, "barrier_count": 2,
        "total_cycles": 100, "family_stats": {},
    })()
    bl = compare_baseline(r2, BaselineKind.RISCV)
    assert bl.speedup == 1.3
    assert not bl.regression
    print(f"[OK] 3) RISC-V 基线对比: {bl.summary()}")

    bl_ideal = compare_baseline(r2, BaselineKind.IDEAL)
    assert bl_ideal.regression
    print(f"[OK] 4) 理想基线回归检测: {bl_ideal.summary()}")

    # 3. 均衡性诊断
    from qis_perf.analyzer import FamilyStats
    r3 = type("R3", (), {
        "family_stats": {
            "MOP": FamilyStats("MOP", count=50, total_cycles=200, avg_latency=4, pct_of_total=80),
            "WOP": FamilyStats("WOP", count=10, total_cycles=40, avg_latency=4, pct_of_total=16),
            "QOP": FamilyStats("QOP", count=2, total_cycles=10, avg_latency=5, pct_of_total=4),
        }
    })()
    diag = diagnose_unbalance(r3)
    assert diag["dominant_family"] == "MOP"
    assert diag["dominance"] > 0.7
    print(f"[OK] 5) 均衡性诊断: dominant={diag['dominant_family']}, H_norm={diag['entropy_norm']}")

    # 4. 优化建议
    r4 = type("R4", (), {
        "ipc": 0.2, "barrier_count": 25, "bubble_count": 30,
        "total_cycles": 100, "family_stats": {
            "MOP": FamilyStats("MOP", count=50, total_cycles=200, avg_latency=4, pct_of_total=80),
        }
    })()
    recs = recommend(r4)
    assert any("IPC" in r for r in recs)
    assert any("屏障" in r for r in recs)
    assert any("气泡" in r for r in recs)
    print(f"[OK] 6) 优化建议: {len(recs)} 条")

    print("\n" + "=" * 60)
    print("全部内建测试通过 [OK]")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
