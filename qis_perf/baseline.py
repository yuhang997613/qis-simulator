"""qis_perf.baseline — 与基线架构对比

基线:
  - riscv: 假定 RISC-V 双发射, IPC 0.5 为参考
  - gpu: 假定 GPU SM warp 调度, IPC 0.7 为参考
  - ideal: 理论上限 IPC 1.0
"""
from __future__ import annotations
from enum import Enum
from dataclasses import dataclass
from .analyzer import PerfResult


class BaselineKind(str, Enum):
    RISCV = "riscv"
    GPU = "gpu"
    IDEAL = "ideal"


_BASELINE_IPC = {
    BaselineKind.RISCV: 0.5,
    BaselineKind.GPU: 0.7,
    BaselineKind.IDEAL: 1.0,
}


_BASELINE_NOTES = {
    BaselineKind.RISCV: "RISC-V 双发射 (out-of-order) 参考 IPC=0.5",
    BaselineKind.GPU: "GPU SM warp 调度 参考 IPC=0.7",
    BaselineKind.IDEAL: "理论上限 IPC=1.0 (无停顿无气泡)",
}


@dataclass
class BaselineReport:
    baseline: BaselineKind
    baseline_ipc: float
    actual_ipc: float
    speedup: float           # 实际 / 基线
    regression: bool         # 是否低于基线

    def summary(self) -> str:
        verdict = "REGRESSION" if self.regression else f"{self.speedup:.2f}x faster"
        return (
            f"[{self.baseline.value}] actual={self.actual_ipc:.3f} "
            f"baseline={self.baseline_ipc:.3f} → {verdict}"
        )


def compare_baseline(result: PerfResult, kind: BaselineKind) -> BaselineReport:
    """与基线对比"""
    baseline_ipc = _BASELINE_IPC[kind]
    actual = result.ipc
    speedup = actual / baseline_ipc if baseline_ipc > 0 else 0.0
    return BaselineReport(
        baseline=kind,
        baseline_ipc=baseline_ipc,
        actual_ipc=actual,
        speedup=round(speedup, 3),
        regression=actual < baseline_ipc,
    )


def compare_all(result: PerfResult) -> str:
    """生成全基线对比报告"""
    lines = ["## 与基线架构对比", ""]
    for kind in BaselineKind:
        report = compare_baseline(result, kind)
        lines.append(f"- {report.summary()} ({_BASELINE_NOTES[kind]})")
    return "\n".join(lines)
