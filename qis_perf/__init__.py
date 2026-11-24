"""qis_perf — QIS 指令集性能分析器

构建在 qis_debugger 周期精确仿真之上, 提供:
  - IPC / 停顿 / 屏障统计
  - 指令族 (QOP/WOP/MOP/TOP/SYS) 占比
  - 单指令延迟累积 (热点)
  - 流水线气泡检测
  - Markdown + JSON 双格式报告

CLI 用法:
  python -m qis_perf demo_qsl.qis2
  python -m qis_perf demo_qsl.qis2 --top 10 --format json
  python -m qis_perf demo_qsl.qis2 --hotspot --baseline riscv
"""
from .analyzer import (
    QISPerfAnalyzer,
    PerfResult,
    FamilyStats,
    Hotspot,
)
from .report import render_markdown, render_json
from .hotspot import detect_hotspots, HotspotKind
from .baseline import compare_baseline, BaselineKind

__version__ = "0.1.0"
__all__ = [
    "QISPerfAnalyzer",
    "PerfResult",
    "FamilyStats",
    "Hotspot",
    "render_markdown",
    "render_json",
    "detect_hotspots",
    "HotspotKind",
    "compare_baseline",
    "BaselineKind",
    "__version__",
]
