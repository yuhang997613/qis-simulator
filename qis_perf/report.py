"""qis_perf.report — 报告渲染 (Markdown + JSON)

输出格式:
  - Markdown: 人类可读, 适合粘贴到 GitHub / 内部 wiki
  - JSON: 机器可读, 适合 CI / 监控
"""
from __future__ import annotations
import json
from typing import Optional
from .analyzer import PerfResult


def render_markdown(result: PerfResult, top_n: int = 10) -> str:
    """渲染为 Markdown 报告"""
    lines = []
    lines.append(f"# QIS 性能分析报告")
    lines.append(f"")
    lines.append(f"**源文件**: `{result.source_file}`  ")
    lines.append(f"**指令数**: {result.total_instructions}  ")
    lines.append(f"**总周期**: {result.total_cycles}  ")
    lines.append(f"**完成指令**: {result.inst_retired}  ")
    lines.append(f"**IPC**: {result.ipc:.3f}  ")
    lines.append(f"**停顿周期**: {result.stall_cycles}  ")
    lines.append(f"**屏障**: {result.barrier_count}  ")
    lines.append(f"**仿真时间**: {result.sim_time_ms:.2f} ms  ")
    lines.append(f"")

    # 指令族
    lines.append(f"## 指令族分布 (QOP / WOP / MOP / TOP / SYS)")
    lines.append(f"")
    lines.append(f"占比 = 累计指令延迟 / 总延迟 (流水线并行, 不等于时钟周期占比)")
    lines.append(f"")
    lines.append(f"| 族 | 指令数 | 累计延迟 | 平均延迟 | 占比 |")
    lines.append(f"|---|------|--------|--------|----|")
    for name, s in result.family_stats.items():
        if s.count > 0:
            lines.append(
                f"| {name} | {s.count} | {s.total_cycles} | "
                f"{s.avg_latency:.2f} | {s.pct_of_total:.1f}% |"
            )
    lines.append(f"")

    # 热点
    if result.hotspots:
        lines.append(f"## 热点指令 Top {min(top_n, len(result.hotspots))}")
        lines.append(f"")
        lines.append(f"| 地址 | 指令 | 累计周期 | 次数 | 平均 | 占比 |")
        lines.append(f"|----|----|--------|----|----|----|")
        for h in result.hotspots[:top_n]:
            lines.append(
                f"| 0x{h.addr:04X} | `{h.disasm}` | {h.cycles} | "
                f"{h.count} | {h.cycles_avg:.1f} | {h.pct_of_total:.1f}% |"
            )
        lines.append(f"")

    # 警告
    if result.warnings:
        lines.append(f"## 警告")
        lines.append(f"")
        for w in result.warnings:
            lines.append(f"- {w}")
        lines.append(f"")

    return "\n".join(lines)


def render_json(result: PerfResult) -> str:
    """渲染为 JSON"""
    data = {
        "source_file": result.source_file,
        "total_instructions": result.total_instructions,
        "total_cycles": result.total_cycles,
        "inst_retired": result.inst_retired,
        "ipc": round(result.ipc, 4),
        "stall_cycles": result.stall_cycles,
        "barrier_count": result.barrier_count,
        "bubble_count": result.bubble_count,
        "sim_time_ms": round(result.sim_time_ms, 2),
        "family_stats": {
            name: {
                "count": s.count,
                "total_cycles": s.total_cycles,
                "avg_latency": round(s.avg_latency, 4),
                "pct_of_total": round(s.pct_of_total, 2),
            }
            for name, s in result.family_stats.items()
        },
        "hotspots": [
            {
                "addr": h.addr,
                "op_name": h.op_name,
                "disasm": h.disasm,
                "cycles": h.cycles,
                "count": h.count,
                "pct_of_total": round(h.pct_of_total, 2),
            }
            for h in result.hotspots
        ],
        "warnings": result.warnings,
    }
    return json.dumps(data, ensure_ascii=False, indent=2)


def write_report(result: PerfResult, output_path: str, fmt: str = "md"):
    """写入报告到文件 (md 或 json)"""
    if fmt == "json":
        content = render_json(result)
    else:
        content = render_markdown(result)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
