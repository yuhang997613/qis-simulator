"""qis_perf.analyzer — 核心性能分析器

包装 QISSimulator, 在仿真结束后从 trace 中聚合:
  - 总体 IPC / 周转 / 停顿
  - 指令族 (QOP/WOP/MOP/TOP/SYS) 占比与平均延迟
  - 单条指令累计延迟 (热点)
  - 流水线气泡 (RAW/WAW 停顿)

设计为可独立运行 (不依赖 qis_debugger 实例) — 仅依赖其解码的指令与延迟表。
"""
from __future__ import annotations
import sys, os, time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

# 复用 qis_debugger 现有资产
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS_DIR)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from qis_debugger import (
    QISOpCode,
    QISInstruction,
    QISSimulator,
    load_qis_binary,
)


@dataclass
class FamilyStats:
    """单个指令族 (QOP/WOP/MOP/TOP/SYS) 的统计"""
    family: str
    count: int = 0
    total_cycles: int = 0
    avg_latency: float = 0.0
    pct_of_total: float = 0.0

    def finalize(self, total_cycles: int):
        if self.count > 0:
            self.avg_latency = self.total_cycles / self.count
        if total_cycles > 0:
            self.pct_of_total = 100.0 * self.total_cycles / total_cycles


@dataclass
class Hotspot:
    """热点指令: 累计延迟最高的若干条"""
    addr: int
    op_name: str
    disasm: str
    cycles: int
    count: int
    pct_of_total: float

    @property
    def cycles_avg(self) -> float:
        return self.cycles / max(self.count, 1)


@dataclass
class PerfResult:
    """完整性能分析结果"""
    source_file: str
    total_instructions: int
    total_cycles: int
    inst_retired: int
    ipc: float
    stall_cycles: int
    barrier_count: int
    bubble_count: int
    sim_time_ms: float
    family_stats: Dict[str, FamilyStats] = field(default_factory=dict)
    hotspots: List[Hotspot] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def summary_line(self) -> str:
        return (
            f"[{self.source_file}] "
            f"inst={self.total_instructions} "
            f"cycles={self.total_cycles} "
            f"IPC={self.ipc:.3f} "
            f"stall={self.stall_cycles} "
            f"barriers={self.barrier_count}"
        )


class QISPerfAnalyzer:
    """QIS 性能分析器主类

    使用:
        analyzer = QISPerfAnalyzer("demo_qsl.qis2")
        result = analyzer.run(max_cycles=10000)
        print(result.summary_line())
    """

    def __init__(self, qis_path: str):
        self.qis_path = qis_path
        self.insts: List[QISInstruction] = []
        self._load()

    def _load(self):
        try:
            self.insts = load_qis_binary(self.qis_path)
        except Exception as e:
            raise RuntimeError(f"无法加载 QIS 文件 {self.qis_path}: {e}")

    def run(self, max_cycles: int = 100000) -> PerfResult:
        """运行仿真并聚合性能数据"""
        if not self.insts:
            return PerfResult(
                source_file=self.qis_path,
                total_instructions=0,
                total_cycles=0,
                inst_retired=0,
                ipc=0.0,
                stall_cycles=0,
                barrier_count=0,
                bubble_count=0,
                sim_time_ms=0.0,
                warnings=["空文件, 无指令可分析"],
            )

        sim = QISSimulator(self.insts)
        t0 = time.time()
        # 包装 run: 检测到流水线完全空闲时提前停止
        cycles = self._run_with_idle_detection(sim, max_cycles)
        dt_ms = (time.time() - t0) * 1000.0

        # 1. 总体
        ipc = sim.state.inst_retired / max(cycles, 1)

        # 2. 指令族统计
        family_stats = self._compute_family_stats(cycles)

        # 3. 热点
        hotspots = self._compute_hotspots(cycles)

        # 4. 流水线气泡 (停顿周期数)
        bubble_count = sim.state.stall_cycles

        # 5. 屏障
        barrier_count = sim.state.regs.barrier_cnt

        # 6. 警告
        warnings = self._emit_warnings(ipc, cycles, family_stats)

        return PerfResult(
            source_file=self.qis_path,
            total_instructions=len(self.insts),
            total_cycles=cycles,
            inst_retired=sim.state.inst_retired,
            ipc=ipc,
            stall_cycles=bubble_count,
            barrier_count=barrier_count,
            bubble_count=bubble_count,
            sim_time_ms=dt_ms,
            family_stats=family_stats,
            hotspots=hotspots,
            warnings=warnings,
        )

    @staticmethod
    def _run_with_idle_detection(sim: QISSimulator, max_cycles: int) -> int:
        """运行仿真, 但在流水线持续空闲时提前停止

        修复 qis_debugger 的 step() 在无 HLT 时不会自然停止的问题。
        当所有 4 级流水线 (fetch/decode/execute/wb) 都为空, 且 PC 越界时,
        视为"所有指令执行完毕", 立即返回当前 cycle。
        """
        idle_streak = 0
        for _ in range(max_cycles):
            st = sim.state
            is_idle = (
                st.pipe_fetch is None
                and st.pipe_decode is None
                and st.pipe_execute is None
                and st.pipe_wb is None
                and st.regs.pc >= len(sim.insts)
            )
            if is_idle:
                # 已无更多指令可执行, 流水线已排空
                return st.cycle

            cont = sim.step()
            if not cont:
                return st.cycle
        return sim.state.cycle

    # ──────────────────────────────────────────────
    # 内部: 指令族统计
    # ──────────────────────────────────────────────
    def _compute_family_stats(self, total_cycles: int) -> Dict[str, FamilyStats]:
        families = {"QOP": FamilyStats("QOP"), "WOP": FamilyStats("WOP"),
                    "MOP": FamilyStats("MOP"), "TOP": FamilyStats("TOP"),
                    "SYS": FamilyStats("SYS"), "UNK": FamilyStats("UNK")}
        for inst in self.insts:
            fam = QISOpCode.family(inst.op)
            lat = QISOpCode.latency(inst.op)
            s = families[fam]
            s.count += 1
            s.total_cycles += lat
        # pct_of_total: 占总指令延迟的比例 (而非时钟周期, 因流水线并行)
        total_lat = sum(s.total_cycles for s in families.values()) or 1
        for s in families.values():
            if s.count > 0:
                s.avg_latency = s.total_cycles / s.count
            s.pct_of_total = 100.0 * s.total_cycles / total_lat
        return families

    # ──────────────────────────────────────────────
    # 内部: 热点 (按累计延迟排序)
    # ──────────────────────────────────────────────
    def _compute_hotspots(self, total_cycles: int, top_n: int = 10) -> List[Hotspot]:
        agg: Dict[Tuple[int, str], Tuple[int, int]] = defaultdict(lambda: [0, 0])
        for inst in self.insts:
            key = (inst.addr, inst.op.name)
            lat = QISOpCode.latency(inst.op)
            agg[key][0] += 1
            agg[key][1] += lat

        hotspots = []
        for (addr, op_name), (count, cycles) in agg.items():
            inst = next((i for i in self.insts if i.addr == addr and i.op.name == op_name), None)
            disasm = inst.disasm() if inst else op_name
            pct = 100.0 * cycles / max(total_cycles, 1)
            hotspots.append(Hotspot(
                addr=addr,
                op_name=op_name,
                disasm=disasm,
                cycles=cycles,
                count=count,
                pct_of_total=pct,
            ))

        hotspots.sort(key=lambda h: h.cycles, reverse=True)
        return hotspots[:top_n]

    # ──────────────────────────────────────────────
    # 内部: 智能警告
    # ──────────────────────────────────────────────
    def _emit_warnings(self, ipc: float, cycles: int,
                       family_stats: Dict[str, FamilyStats]) -> List[str]:
        warnings = []
        if ipc < 0.3:
            warnings.append(f"IPC={ipc:.3f} 偏低 (<0.3), 流水线利用率不足")
        if cycles > 50000:
            warnings.append(f"总周期 {cycles} 较高, 考虑优化热点指令")
        mop = family_stats.get("MOP")
        if mop and mop.pct_of_total > 50:
            warnings.append(f"MOP 占比 {mop.pct_of_total:.1f}% 过高, MoE 路由或成为瓶颈")
        top = family_stats.get("TOP")
        if top and top.pct_of_total > 30:
            warnings.append(f"TOP 占比 {top.pct_of_total:.1f}% 较高, 隧穿读写密集")
        return warnings
