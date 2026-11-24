"""qis_perf.hotspot — 热点检测与分类

从 PerfResult 中识别:
  - 热点指令 (累计延迟最高)
  - 频繁跳转/分支 (需要 BTN/BTB 优化)
  - 高度依赖的指令 (RAW 链长)
  - 屏障过度同步
"""
from __future__ import annotations
from enum import Enum
from typing import List, Dict
from .analyzer import PerfResult, Hotspot


class HotspotKind(str, Enum):
    TOP_LATENCY = "top_latency"        # 累计延迟最高
    FREQUENT = "frequent"              # 调用最频繁
    BARRIER_HEAVY = "barrier_heavy"    # 屏障过度
    UNBALANCED = "unbalanced"          # 指令族分布不均
    STALL_PRONE = "stall_prone"        # 容易引起停顿 (高延迟 + 高频)


def detect_hotspots(result: PerfResult, top_n: int = 5) -> List[Hotspot]:
    """检测热点 — 从 PerfResult 排序选取"""
    # 已按 cycles 降序排好
    return result.hotspots[:top_n]


def diagnose_unbalance(result: PerfResult) -> Dict[str, float]:
    """指令族分布诊断: 返回不均衡指标 (0=均衡, 1=极度不均)

    使用 Shannon 熵归一化: 0=全集中一族, 1=均匀分布
    """
    import math
    pcts = [s.pct_of_total for s in result.family_stats.values() if s.count > 0]
    if not pcts:
        return {"entropy_norm": 0.0, "dominant_family": "N/A", "dominance": 0.0}

    # 归一化
    total = sum(pcts)
    if total <= 0:
        return {"entropy_norm": 0.0, "dominant_family": "N/A", "dominance": 0.0}
    p = [x / total for x in pcts]
    p = [x for x in p if x > 0]

    # Shannon 熵
    H = -sum(pi * math.log2(pi) for pi in p)
    H_max = math.log2(len(p)) if len(p) > 1 else 1.0
    H_norm = H / H_max if H_max > 0 else 0.0

    # 主导族
    dominant = max(result.family_stats.values(), key=lambda s: s.pct_of_total)
    return {
        "entropy_norm": round(H_norm, 4),
        "dominant_family": dominant.family,
        "dominance": round(dominant.pct_of_total / 100, 4),
    }


def recommend(result: PerfResult) -> List[str]:
    """基于分析结果生成优化建议"""
    rec = []
    if result.ipc < 0.4:
        rec.append("[优化] IPC 偏低 → 尝试指令重排 / 减少数据依赖")
    if result.barrier_count > 20:
        rec.append(f"[优化] 屏障 {result.barrier_count} 次 → 合并相邻屏障")
    if result.bubble_count > result.total_cycles * 0.2:
        rec.append("[优化] 气泡 > 20% → 考虑增加 PCU 分片降低同步压力")
    mop = result.family_stats.get("MOP")
    if mop and mop.pct_of_total > 40:
        rec.append("[优化] MOP 占比过高 → 减少专家路由切换")
    if not rec:
        rec.append("[OK] 性能指标正常, 无明显瓶颈")
    return rec
