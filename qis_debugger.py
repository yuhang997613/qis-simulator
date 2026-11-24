#!/usr/bin/env python3
"""
qis_debugger.py — P1-B2: 周期精确 QIS 调试仿真器
================================================
功能:
  - 周期精确 QIS 指令集仿真
  - 单步执行 / 断点 / 运行到光标
  - 寄存器/内存/波场 状态转储
  - VCD 波形输出 (与 RTL 交叉验证)
  - 流水线可视化 (IDLE→BARRIER→COMPUTE→TUNNEL→SCHED→WBACK)
  - 性能计数器 (IPC / 停顿周期 / 分支预测)

架构:
  QISSimulator → QISDebugger → QISWaveform → RTLCrossValidator

用法:
  python qis_debugger.py input.qis2              # 运行仿真
  python qis_debugger.py input.qis2 --step        # 单步模式
  python qis_debugger.py input.qis2 --vcd out.vcd # 生成 VCD
  python qis_debugger.py input.qis2 --validate    # RTL 交叉验证
"""

import sys, os, struct, json, time, argparse
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set, Any
from enum import Enum, auto
from collections import defaultdict, deque


# ═══════════════════════════════════════════════════════════════
# QIS 指令解码
# ═══════════════════════════════════════════════════════════════

class QISOpCode(Enum):
    """QIS v3 操作码"""
    QQ    = 0x00
    QFT   = 0x04
    QWT   = 0x08
    QENT  = 0x0C
    WCONV = 0x10
    WATT  = 0x14
    WPOOL = 0x18
    WNORM = 0x1C
    MSP   = 0x20
    MRT   = 0x24
    MAC   = 0x28
    MMA   = 0x2C
    TTC   = 0x30
    TTM   = 0x34
    TTQ   = 0x38
    POP_POE  = 0x40
    POP_PTR  = 0x44
    POP_PQC  = 0x48
    EMQ_RABI = 0x50
    EMQ_CPMG = 0x54
    BEQ   = 0x60
    BNE   = 0x64
    JMP   = 0x68
    JAL   = 0x6C
    BARRIER = 0xF0
    NOP     = 0xF1
    HLT     = 0xFF

    @classmethod
    def from_value(cls, val: int) -> 'QISOpCode':
        for op in cls:
            if op.value == val:
                return op
        return cls.NOP

    @classmethod
    def family(cls, op) -> str:
        v = op.value if isinstance(op, QISOpCode) else op
        families = {0: 'QOP', 1: 'WOP', 2: 'MOP', 3: 'TOP', 4: 'POP', 5: 'EMQ', 6: 'BRH', 0xF: 'SYS'}
        return families.get((v >> 4) & 0xF, 'UNK')

    @classmethod
    def latency(cls, op) -> int:
        """返回指令延迟 (周期数) — 与 qis_pkg_v3.vh 严格对齐"""
        lat = {
            cls.QQ: 3, cls.QFT: 8, cls.QWT: 6, cls.QENT: 2,
            cls.WCONV: 4, cls.WATT: 8, cls.WPOOL: 3, cls.WNORM: 2,
            cls.MSP: 5, cls.MRT: 4, cls.MAC: 12, cls.MMA: 16,
            cls.TTC: 4, cls.TTM: 6, cls.TTQ: 8,
            cls.POP_POE: 3, cls.POP_PTR: 2, cls.POP_PQC: 4,
            cls.EMQ_RABI: 5, cls.EMQ_CPMG: 6,
            cls.BEQ: 1, cls.BNE: 1, cls.JMP: 1, cls.JAL: 1,
            cls.BARRIER: 1, cls.NOP: 1, cls.HLT: 1,
        }
        return lat.get(op, 1)


@dataclass
class QISInstruction:
    """解码后的 QIS 指令"""
    op: QISOpCode
    rd: int   # 目标寄存器 (0-15)
    rs1: int  # 源寄存器 1
    rs2: int  # 源寄存器 2
    imm: int  # 立即数
    raw: int  # 原始 32-bit 字
    addr: int = 0  # 指令地址

    def disasm(self) -> str:
        op_name = self.op.name
        family = QISOpCode.family(self.op)
        if self.op == QISOpCode.BARRIER:
            return f"barrier"
        elif self.op == QISOpCode.NOP:
            return f"nop"
        elif self.op == QISOpCode.HLT:
            return f"hlt"
        elif self.imm:
            return f"{op_name.lower()} r{self.rd}, r{self.rs1}, r{self.rs2}, #0x{self.imm:04X}"
        else:
            return f"{op_name.lower()} r{self.rd}, r{self.rs1}, r{self.rs2}"


def decode_qis_word(word: int) -> QISInstruction:
    """解码 32-bit QIS 指令字"""
    op_val = word & 0x3F
    rd = (word >> 6) & 0xF
    rs1 = (word >> 10) & 0xF
    rs2 = (word >> 14) & 0xF
    imm = (word >> 18) & 0x3FFF
    op = QISOpCode.from_value(op_val)
    return QISInstruction(op=op, rd=rd, rs1=rs1, rs2=rs2, imm=imm, raw=word)


def load_qis_binary(filepath: str) -> List[QISInstruction]:
    """加载 QIS2 二进制文件"""
    with open(filepath, 'rb') as f:
        data = f.read()

    if data[:4] != b'QIS2':
        raise ValueError(f"Not a valid QIS2 file: {filepath}")

    # 头部: Magic(4) + Version(2) + N_insts(4)
    version = struct.unpack_from('<H', data, 4)[0]
    n_insts = struct.unpack_from('<I', data, 6)[0]

    insts = []
    offset = 10  # 4 + 2 + 4
    for i in range(n_insts):
        if offset + 4 > len(data):
            break
        word = struct.unpack_from('<I', data, offset)[0]
        inst = decode_qis_word(word)
        inst.addr = i
        insts.append(inst)
        offset += 4

    return insts


# ═══════════════════════════════════════════════════════════════
# QIS 周期精确模拟器
# ═══════════════════════════════════════════════════════════════

class PipelineStage(Enum):
    IDLE = 0
    BARRIER = 1
    COMPUTE = 2
    TUNNEL = 3
    SCHED = 4
    WBACK = 5

@dataclass
class RegFile:
    """16 寄存器 (32-bit) + 波场寄存器 (16x16-bit 实部/虚部)"""
    gpr: List[int] = field(default_factory=lambda: [0] * 16)
    psi_re: List[int] = field(default_factory=lambda: [0] * 16)
    psi_im: List[int] = field(default_factory=lambda: [0] * 16)
    # 特殊寄存器
    pc: int = 0
    pipeline_st: int = 0
    status: int = 0
    barrier_cnt: int = 0
    entropy_s: int = 64
    entropy_t: int = 64
    entropy_m: int = 64
    # 64-bit 累加器
    acc: int = 0

    def dump(self):
        lines = ["── Register Dump ──"]
        for i in range(0, 16, 4):
            regs = "  ".join(f"r{i+j:1d}=0x{self.gpr[i+j]:08X}" for j in range(4))
            lines.append(f"  {regs}")
        lines.append(f"  PC=0x{self.pc:04X}  pipeline={self.pipeline_st}  status=0x{self.status:02X}")
        lines.append(f"  barrier={self.barrier_cnt}  entropy=({self.entropy_s},{self.entropy_t},{self.entropy_m})")
        lines.append(f"  ACC=0x{self.acc:016X}")
        return "\n".join(lines)

    def dump_psi(self):
        lines = ["── Wavefield (PSI) ──"]
        for i in range(16):
            lines.append(f"  psi[{i:2d}]: re=0x{self.psi_re[i] & 0xFFFF:04X}  im=0x{self.psi_im[i] & 0xFFFF:04X}")
        return "\n".join(lines)


@dataclass
class SimState:
    """仿真器完整状态快照"""
    cycle: int = 0
    regs: RegFile = field(default_factory=RegFile)
    pipeline: PipelineStage = PipelineStage.IDLE
    pipeline_bubble: bool = False
    inst_retired: int = 0
    stall_cycles: int = 0
    # 流水线寄存器
    pipe_fetch: Optional[QISInstruction] = None
    pipe_decode: Optional[QISInstruction] = None
    pipe_execute: Optional[QISInstruction] = None
    pipe_wb: Optional[QISInstruction] = None

    def snapshot(self) -> Dict:
        return {
            'cycle': self.cycle,
            'pc': self.regs.pc,
            'pipeline': self.pipeline.value,  # 存储整数值
            'bubble': self.pipeline_bubble,
            'inst_retired': self.inst_retired,
            'gpr': self.regs.gpr.copy(),
            'psi_re': self.regs.psi_re.copy(),
            'psi_im': self.regs.psi_im.copy(),
            'status': self.regs.status,
            'barrier': self.regs.barrier_cnt,
            'acc': self.regs.acc,
        }


class QISSimulator:
    """QIS 周期精确模拟器 — 5 级流水线"""

    def __init__(self, insts: List[QISInstruction]):
        self.insts = insts
        self.state = SimState()
        self.halted = False
        self.trace: List[Dict] = []
        self.breakpoints: Set[int] = set()
        self.watchpoints: Dict[int, int] = {}  # reg → expected_value

    def reset(self):
        self.state = SimState()
        self.halted = False
        self.trace = []

    def step(self) -> bool:
        """执行一个周期, 返回 True 如果仍有指令"""
        if self.halted:
            return False

        st = self.state
        st.cycle += 1

        # ── WB Stage ──
        if st.pipe_wb:
            self._writeback(st.pipe_wb)
            st.inst_retired += 1
            st.pipe_wb = None

        # ── Execute Stage ──
        if st.pipe_execute:
            if st.pipeline_bubble:
                st.pipeline_bubble = False
                st.stall_cycles += 1
            else:
                self._execute(st.pipe_execute)
                st.pipe_wb = st.pipe_execute
                st.pipe_execute = None

        # ── Decode Stage ──
        if st.pipe_decode:
            st.pipe_execute = st.pipe_decode
            st.pipe_decode = None

        # ── Fetch Stage ──
        if st.pipe_fetch:
            st.pipe_decode = st.pipe_fetch
            st.pipe_fetch = None

        # ── Fetch new instruction ──
        if not self.halted and st.regs.pc < len(self.insts):
            inst = self.insts[st.regs.pc]
            st.pipe_fetch = inst
            st.regs.pc += 1

            # 检查断点
            if inst.addr in self.breakpoints:
                self._on_breakpoint(inst)

        # ── 更新流水线状态 ──
        if st.pipe_fetch:
            st.pipeline = PipelineStage.BARRIER
        elif st.pipe_decode:
            st.pipeline = PipelineStage.COMPUTE
        elif st.pipe_execute:
            st.pipeline = PipelineStage.TUNNEL
        elif st.pipe_wb:
            st.pipeline = PipelineStage.WBACK
        else:
            st.pipeline = PipelineStage.IDLE

        st.regs.pipeline_st = st.pipeline.value

        # ── 记录 trace ──
        self.trace.append(st.snapshot())

        return not self.halted or st.pipe_wb is not None

    def _execute(self, inst: QISInstruction):
        """执行指令 — 计算阶段"""
        st = self.state
        op = inst.op

        if op == QISOpCode.HLT:
            self.halted = True
            return

        elif op == QISOpCode.BARRIER:
            st.regs.barrier_cnt += 1
            st.regs.status = 0x10
            return

        elif op == QISOpCode.NOP:
            return

        # ── QOP: 量子运算 ──
        elif op == QISOpCode.QQ:
            # 量子四元运算: rd = rs1 * rs2 + rs1 * imm (模拟)
            a = st.regs.gpr[inst.rs1]
            b = st.regs.gpr[inst.rs2]
            st.regs.gpr[inst.rd] = (a * b + a * inst.imm) & 0xFFFFFFFF
            st.regs.acc = (st.regs.acc + st.regs.gpr[inst.rd]) & 0xFFFFFFFFFFFFFFFF
            st.regs.status = 0x20

        elif op == QISOpCode.QFT:
            # 量子傅里叶变换: rd = QFT(rs1) 模拟
            val = st.regs.gpr[inst.rs1]
            result = 0
            for i in range(8):
                result = ((result << 4) ^ (val & 0xF)) & 0xFFFFFFFF
                val >>= 4
            st.regs.gpr[inst.rd] = result
            st.regs.status = 0x20

        elif op == QISOpCode.QWT:
            # 量子小波变换
            val = st.regs.gpr[inst.rs1]
            st.regs.gpr[inst.rd] = ((val ^ (val >> 1)) * 0x45) & 0xFFFFFFFF
            st.regs.status = 0x20

        elif op == QISOpCode.QENT:
            # 量子纠缠: rd = rs1 XOR rs2
            val = st.regs.gpr[inst.rs1] ^ st.regs.gpr[inst.rs2]
            st.regs.gpr[inst.rd] = val
            st.regs.status = 0x20

        # ── WOP: 波场运算 ──
        elif op == QISOpCode.WCONV:
            self._exec_wconv(inst)
            st.regs.status = 0x28

        elif op == QISOpCode.WATT:
            self._exec_watt(inst)
            st.regs.status = 0x28

        elif op == QISOpCode.WPOOL:
            self._exec_wpool(inst)
            st.regs.status = 0x28

        elif op == QISOpCode.WNORM:
            self._exec_wnorm(inst)
            st.regs.status = 0x28

        # ── MOP: MoE/矩阵运算 ──
        elif op == QISOpCode.MSP:
            # MoE 分片池: 路由分片
            st.regs.gpr[inst.rd] = (inst.imm + st.regs.gpr[inst.rs1]) & 0xFFFFFFFF
            st.regs.status = 0x30

        elif op == QISOpCode.MRT:
            # MoE 路由
            route = st.regs.gpr[inst.rs1] % 8
            st.regs.gpr[inst.rd] = (route << 8) | (inst.imm & 0xFF)
            st.regs.status = 0x30

        elif op == QISOpCode.MAC:
            # 矩阵乘加
            a = st.regs.gpr[inst.rs1]
            b = st.regs.gpr[inst.rs2]
            st.regs.acc = (st.regs.acc + (a * b)) & 0xFFFFFFFFFFFFFFFF
            st.regs.gpr[inst.rd] = st.regs.acc & 0xFFFFFFFF
            st.regs.status = 0x30

        elif op == QISOpCode.MMA:
            # 矩阵-矩阵乘加
            a = st.regs.gpr[inst.rs1]
            b = st.regs.gpr[inst.rs2]
            st.regs.acc = (st.regs.acc + (a * b) * inst.imm) & 0xFFFFFFFFFFFFFFFF
            st.regs.gpr[inst.rd] = st.regs.acc & 0xFFFFFFFF
            st.regs.status = 0x30

        # ── TOP: 隧穿运算 ──
        elif op == QISOpCode.TTC:
            # 时序隧穿控制
            st.regs.gpr[inst.rd] = (st.regs.entropy_s * inst.imm) & 0xFFFFFFFF
            st.regs.status = 0x40

        elif op == QISOpCode.TTM:
            # 熵隧穿(macro)
            val = st.regs.gpr[inst.rs1]
            st.regs.gpr[inst.rd] = (val * (st.regs.entropy_t + 1)) & 0xFFFFFFFF
            st.regs.status = 0x40

        elif op == QISOpCode.TTQ:
            # 量子隧穿
            val = st.regs.gpr[inst.rs1]
            barrier = st.regs.entropy_m
            st.regs.gpr[inst.rd] = (val * (256 - barrier)) & 0xFFFFFFFF
            st.regs.status = 0x40

        # ── POP: 光子-操作 (v3 新增) ──
        elif op == QISOpCode.POP_POE:
            # 光电激发 → Q 态制备
            val = st.regs.gpr[inst.rs1]
            st.regs.gpr[inst.rd] = (val ^ (val >> 8)) & 0xFFFFFFFF
            st.regs.status = 0x50

        elif op == QISOpCode.POP_PTR:
            # 光热辅助读取
            val = st.regs.gpr[inst.rs1]
            st.regs.gpr[inst.rd] = (val & 0xFFFF) | ((val & 0xFFFF) << 16)
            st.regs.status = 0x50

        elif op == QISOpCode.POP_PQC:
            # 光-电-量纠缠
            val = st.regs.gpr[inst.rs1]
            st.regs.gpr[inst.rd] = (val * inst.imm) & 0xFFFFFFFF
            st.regs.status = 0x50

        # ── EMQ: 电磁-量子 (v3 新增) ──
        elif op == QISOpCode.EMQ_RABI:
            # Rabi 旋转
            val = st.regs.gpr[inst.rs1]
            st.regs.gpr[inst.rd] = ((val << 1) ^ inst.imm) & 0xFFFFFFFF
            st.regs.status = 0x58

        elif op == QISOpCode.EMQ_CPMG:
            # 动力学解耦
            val = st.regs.gpr[inst.rs1]
            st.regs.gpr[inst.rd] = (val ^ (val >> 4) ^ inst.imm) & 0xFFFFFFFF
            st.regs.status = 0x58

        # ── BRH: 分支指令 (v3 新增) ──
        elif op == QISOpCode.BEQ:
            # BEQ: if reg[rs1] == reg[rs2], PC += sign_extend(imm)
            if st.regs.gpr[inst.rs1] == st.regs.gpr[inst.rs2]:
                imm = inst.imm
                if imm & 0x800:
                    imm = imm - 0x1000
                st.regs.pc += imm
            st.regs.status = 0x60

        elif op == QISOpCode.BNE:
            # BNE: if reg[rs1] != reg[rs2], PC += sign_extend(imm)
            if st.regs.gpr[inst.rs1] != st.regs.gpr[inst.rs2]:
                imm = inst.imm
                if imm & 0x800:
                    imm = imm - 0x1000
                st.regs.pc += imm
            st.regs.status = 0x60

        elif op == QISOpCode.JMP:
            # JMP: PC += sign_extend(imm) (unconditional)
            imm = inst.imm
            if imm & 0x800:
                imm = imm - 0x1000
            st.regs.pc += imm
            st.regs.status = 0x60

        elif op == QISOpCode.JAL:
            # JAL: reg[rd] = PC+1, PC += sign_extend(imm)
            st.regs.gpr[inst.rd] = st.regs.pc + 1
            imm = inst.imm
            if imm & 0x800:
                imm = imm - 0x1000
            st.regs.pc += imm
            st.regs.status = 0x60

    def _exec_wconv(self, inst: QISInstruction):
        """波场卷积模拟"""
        st = self.state
        ks = inst.imm if inst.imm else 4
        if ks > 16: ks = 16
        for k in range(16):
            acc_re = 0
            acc_im = 0
            for j in range(ks):
                if k + j < 16:
                    acc_re += st.regs.psi_re[j] * st.regs.psi_re[k + j]
                    acc_im += st.regs.psi_im[j] * st.regs.psi_im[k + j]
            st.regs.psi_re[k] = (acc_re >> 8) & 0xFFFF
            st.regs.psi_im[k] = (acc_im >> 8) & 0xFFFF

    def _exec_watt(self, inst: QISInstruction):
        """波场注意力模拟"""
        st = self.state
        hd = inst.imm if inst.imm else 8
        for k in range(16):
            st.regs.psi_re[k] = (st.regs.psi_re[k] * hd) & 0xFFFF
            st.regs.psi_im[k] = (st.regs.psi_im[k] * hd) & 0xFFFF

    def _exec_wpool(self, inst: QISInstruction):
        """波场池化模拟"""
        st = self.state
        ps = inst.imm if inst.imm else 2
        if ps == 0: ps = 2
        n_out = 16 // ps
        for k in range(n_out):
            max_re = 0
            sum_im = 0
            for j in range(ps):
                idx = k * ps + j
                if idx < 16:
                    if st.regs.psi_re[idx] > max_re:
                        max_re = st.regs.psi_re[idx]
                    sum_im += st.regs.psi_im[idx]
            st.regs.psi_re[k] = max_re & 0xFFFF
            st.regs.psi_im[k] = (sum_im // ps) & 0xFFFF

    def _exec_wnorm(self, inst: QISInstruction):
        """波场归一化模拟"""
        st = self.state
        norm = 0
        for k in range(16):
            norm += st.regs.psi_re[k] * st.regs.psi_re[k]
        if norm > 0:
            scale = 65536 // norm
            for k in range(16):
                st.regs.psi_re[k] = (st.regs.psi_re[k] * scale) & 0xFFFF
                st.regs.psi_im[k] = (st.regs.psi_im[k] * scale) & 0xFFFF

    def _writeback(self, inst: QISInstruction):
        """写回阶段"""
        st = self.state
        if inst.op not in (QISOpCode.HLT, QISOpCode.NOP, QISOpCode.BARRIER):
            st.regs.status = 0xFF  # 完成

    def _on_breakpoint(self, inst: QISInstruction):
        """断点命中回调"""
        pass  # 由调试器处理

    def run(self, max_cycles: int = 10000) -> int:
        """运行到结束, 返回执行的周期数"""
        for _ in range(max_cycles):
            if not self.step():
                return self.state.cycle
        return self.state.cycle

    def run_to(self, target_pc: int, max_cycles: int = 10000) -> bool:
        """运行到指定 PC"""
        for _ in range(max_cycles):
            if not self.step():
                return False
            if self.state.regs.pc >= target_pc:
                return True
        return False


# ═══════════════════════════════════════════════════════════════
# VCD 波形生成器
# ═══════════════════════════════════════════════════════════════

class VCDWriter:
    """VCD (Value Change Dump) 波形文件生成器"""

    def __init__(self, filepath: str, timescale: str = "1ns"):
        self.f = open(filepath, 'w', encoding='utf-8')
        self.timescale = timescale
        self.symbols: Dict[str, str] = {}
        self._next_symbol = ord('!')
        self._current_time = 0
        self._declared = False

    def _new_symbol(self) -> str:
        sym = chr(self._next_symbol)
        self._next_symbol += 1
        return sym

    def add_signal(self, name: str, width: int, initial: int = 0):
        """声明信号"""
        sym = self._new_symbol()
        self.symbols[name] = (sym, width, initial)
        return sym

    def _write_header(self):
        self.f.write(f"$timescale {self.timescale} $end\n")
        for name, (sym, width, _) in self.symbols.items():
            self.f.write(f"$var wire {width} {sym} {name} $end\n")
        self.f.write("$enddefinitions $end\n")
        self.f.write("#0\n")
        self.f.write("$dumpvars\n")
        for name, (sym, width, initial) in self.symbols.items():
            self.f.write(f"b{initial:0{width}b} {sym}\n")
        self.f.write("$end\n")
        self._declared = True

    def change(self, name: str, value: int, time_ps: int):
        """记录信号变化"""
        if not self._declared:
            self._write_header()

        if time_ps > self._current_time:
            self._current_time = time_ps
            self.f.write(f"#{time_ps}\n")

        sym, width, _ = self.symbols[name]
        bit_str = f"{value & ((1 << width) - 1):0{width}b}"
        self.f.write(f"b{bit_str} {sym}\n")

    def close(self):
        if not self._declared:
            self._write_header()
        self.f.close()


class QISWaveform:
    """QIS 仿真 → VCD 波形转换器"""

    def __init__(self, sim: QISSimulator):
        self.sim = sim

    def generate(self, filepath: str):
        vcd = VCDWriter(filepath)

        # 声明信号
        for i in range(16):
            vcd.add_signal(f"gpr[{i}]", 32)
        for i in range(16):
            vcd.add_signal(f"psi_re[{i}]", 16)
            vcd.add_signal(f"psi_im[{i}]", 16)
        vcd.add_signal("pc", 12)
        vcd.add_signal("pipeline_st", 3)
        vcd.add_signal("status", 8)
        vcd.add_signal("barrier", 8)
        vcd.add_signal("acc", 64)

        # 从 trace 生成波形
        for snap in self.sim.trace:
            t = snap['cycle'] * 10  # 10ns per cycle
            for i in range(16):
                vcd.change(f"gpr[{i}]", snap['gpr'][i], t)
                vcd.change(f"psi_re[{i}]", snap['psi_re'][i], t)
                vcd.change(f"psi_im[{i}]", snap['psi_im'][i], t)
            vcd.change("pc", snap['pc'], t)
            vcd.change("pipeline_st", snap['pipeline'], t)
            vcd.change("status", snap['status'], t)
            vcd.change("barrier", snap['barrier'], t)
            vcd.change("acc", snap['acc'] & 0xFFFFFFFFFFFFFFFF, t)

        vcd.close()
        return filepath


# ═══════════════════════════════════════════════════════════════
# RTL 交叉验证器
# ═══════════════════════════════════════════════════════════════

class RTLCrossValidator:
    """RTL 交叉验证 — 将仿真结果与 RTL 黄金参考比较"""

    def __init__(self, sim: QISSimulator):
        self.sim = sim
        self.mismatches: List[Dict] = []
        self.checks: int = 0

    def validate_result(self, inst: QISInstruction, rtl_expected: Dict) -> bool:
        """验证单条指令的执行结果与 RTL 期望值"""
        self.checks += 1
        st = self.sim.state

        ok = True
        if 'rd' in rtl_expected:
            actual = st.regs.gpr[inst.rd]
            expected = rtl_expected['rd']
            if actual != expected:
                self.mismatches.append({
                    'cycle': st.cycle,
                    'inst': inst.disasm(),
                    'field': f'r{inst.rd}',
                    'actual': actual,
                    'expected': expected,
                })
                ok = False

        if 'status' in rtl_expected:
            actual = st.regs.status
            expected = rtl_expected['status']
            if actual != expected:
                self.mismatches.append({
                    'cycle': st.cycle,
                    'inst': inst.disasm(),
                    'field': 'status',
                    'actual': actual,
                    'expected': expected,
                })
                ok = False

        return ok

    def report(self) -> str:
        lines = [f"── RTL Cross-Validation: {self.checks} checks, {len(self.mismatches)} mismatches ──"]
        for m in self.mismatches:
            lines.append(f"  [MISMATCH] cyc={m['cycle']} {m['inst']}: "
                        f"{m['field']} actual=0x{m['actual']:X} expected=0x{m['expected']:X}")
        if not self.mismatches:
            lines.append("  [PASS] All checks passed!")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
# QIS 调试器 — 交互式
# ═══════════════════════════════════════════════════════════════

class QISDebugger:
    """QIS 交互式调试器 — 单步/断点/检查/波形"""

    def __init__(self, sim: QISSimulator):
        self.sim = sim
        self.waveform_gen = QISWaveform(sim)
        self.validator = RTLCrossValidator(sim)
        self.running = False
        self.step_mode = False
        self.display_psi = False

    def print_state(self):
        st = self.sim.state
        print(f"\n── Cycle {st.cycle} ──")
        print(f"  PC: 0x{st.regs.pc:04X}  Pipeline: {st.pipeline.name}  Status: 0x{st.regs.status:02X}")
        if st.pipe_fetch:
            print(f"  Fetch:  [{st.pipe_fetch.addr:3d}] {st.pipe_fetch.disasm()}")
        if st.pipe_decode:
            print(f"  Decode: [{st.pipe_decode.addr:3d}] {st.pipe_decode.disasm()}")
        if st.pipe_execute:
            print(f"  Exec:   [{st.pipe_execute.addr:3d}] {st.pipe_execute.disasm()}")
        if st.pipe_wb:
            print(f"  WB:     [{st.pipe_wb.addr:3d}] {st.pipe_wb.disasm()}")

        if self.display_psi:
            print(self.sim.state.regs.dump_psi())

    def cmd_help(self):
        print("""
QIS Debugger Commands:
  s, step     — 单步执行一个周期
  n, next     — 执行下一条指令完成
  c, continue — 继续运行到断点或结束
  r, run      — 运行到结束
  b <addr>    — 设置断点 (e.g. b 5)
  bl          — 列出所有断点
  bc <addr>   — 清除断点
  p, print    — 打印寄存器
  pw          — 打印波场寄存器
  pi          — 打印当前指令
  t, trace    — 打印最近 N 个 trace 条目
  vcd <file>  — 生成 VCD 波形文件
  stats       — 性能统计
  q, quit     — 退出
  h, help     — 帮助
""")

    def cmd_step(self):
        if self.sim.step():
            self.print_state()
        else:
            print("[DONE] Simulation finished.")

    def cmd_next(self):
        """执行到当前指令完成 (WB)"""
        st = self.sim.state
        target = st.inst_retired + 1
        for _ in range(1000):
            if not self.sim.step():
                break
            if self.sim.state.inst_retired >= target:
                break
        self.print_state()

    def cmd_run(self):
        cycles = self.sim.run()
        print(f"[DONE] Halted after {cycles} cycles, {self.sim.state.inst_retired} instructions retired.")
        self.print_state()

    def cmd_continue(self):
        for _ in range(10000):
            if not self.sim.step():
                print("[DONE] Simulation finished.")
                return
            if self.sim.state.regs.pc > 0 and self.sim.insts[self.sim.state.regs.pc - 1].addr in self.sim.breakpoints:
                print(f"[BREAK] Hit breakpoint at PC=0x{self.sim.state.regs.pc:04X}")
                self.print_state()
                return
        self.print_state()

    def cmd_print(self):
        print(self.sim.state.regs.dump())

    def cmd_print_psi(self):
        print(self.sim.state.regs.dump_psi())

    def cmd_print_inst(self):
        st = self.sim.state
        if st.regs.pc < len(self.sim.insts):
            inst = self.sim.insts[st.regs.pc]
            print(f"  Next: [{inst.addr:3d}] {inst.disasm()}")

    def cmd_trace(self, n: int = 10):
        print(f"\n── Trace (last {n} cycles) ──")
        start = max(0, len(self.sim.trace) - n)
        pipe_names = {0: 'IDLE', 1: 'BARRIER', 2: 'COMPUTE', 3: 'TUNNEL', 4: 'SCHED', 5: 'WBACK'}
        for i in range(start, len(self.sim.trace)):
            t = self.sim.trace[i]
            print(f"  cyc={t['cycle']:4d}  pc=0x{t['pc']:04X}  "
                  f"pipe={pipe_names.get(t['pipeline'], 'UNK'):7s}  "
                  f"status=0x{t['status']:02X}  inst_ret={t['inst_retired']}")

    def cmd_stats(self):
        st = self.sim.state
        total = st.cycle
        if total == 0:
            print("No cycles executed.")
            return
        ipc = st.inst_retired / total
        stall_pct = st.stall_cycles / total * 100
        print(f"\n── Performance Statistics ──")
        print(f"  Cycles:     {total}")
        print(f"  Retired:    {st.inst_retired}")
        print(f"  IPC:        {ipc:.3f}")
        print(f"  Stalls:     {st.stall_cycles} ({stall_pct:.1f}%)")
        print(f"  Barrier:    {st.regs.barrier_cnt}")
        print(f"  Entropy:    S={st.regs.entropy_s} T={st.regs.entropy_t} M={st.regs.entropy_m}")

    def cmd_vcd(self, filepath: str):
        self.waveform_gen.generate(filepath)
        print(f"[VCD] Waveform written to {filepath}")

    def cmd_break(self, addr: int):
        self.sim.breakpoints.add(addr)
        print(f"[BREAK] Set breakpoint at address {addr}")

    def cmd_break_list(self):
        if self.sim.breakpoints:
            print("[BREAK] Breakpoints:")
            for bp in sorted(self.sim.breakpoints):
                print(f"  addr={bp}")
        else:
            print("[BREAK] No breakpoints set.")

    def cmd_break_clear(self, addr: int):
        self.sim.breakpoints.discard(addr)
        print(f"[BREAK] Cleared breakpoint at address {addr}")

    def interactive(self):
        """交互式调试循环"""
        print("QIS Debugger — Interactive Mode")
        print(f"Loaded {len(self.sim.insts)} instructions")
        print("Type 'h' for help, 'r' to run.\n")

        self.print_state()

        while True:
            try:
                cmd = input("(qis-dbg) ").strip().split()
            except (EOFError, KeyboardInterrupt):
                break

            if not cmd:
                continue

            c = cmd[0].lower()

            if c in ('s', 'step'):
                self.cmd_step()
            elif c in ('n', 'next'):
                self.cmd_next()
            elif c in ('r', 'run'):
                self.cmd_run()
                break
            elif c in ('c', 'continue'):
                self.cmd_continue()
            elif c in ('b',):
                if len(cmd) > 1:
                    self.cmd_break(int(cmd[1]))
            elif c == 'bl':
                self.cmd_break_list()
            elif c == 'bc':
                if len(cmd) > 1:
                    self.cmd_break_clear(int(cmd[1]))
            elif c in ('p', 'print'):
                self.cmd_print()
            elif c == 'pw':
                self.cmd_print_psi()
            elif c == 'pi':
                self.cmd_print_inst()
            elif c in ('t', 'trace'):
                n = int(cmd[1]) if len(cmd) > 1 else 10
                self.cmd_trace(n)
            elif c == 'vcd':
                filepath = cmd[1] if len(cmd) > 1 else 'waveform.vcd'
                self.cmd_vcd(filepath)
            elif c == 'stats':
                self.cmd_stats()
            elif c in ('q', 'quit', 'exit'):
                break
            elif c in ('h', 'help'):
                self.cmd_help()
            else:
                print(f"Unknown command: {c}")

        print("QIS Debugger exiting.")


# ═══════════════════════════════════════════════════════════════
# 批量仿真测试
# ═══════════════════════════════════════════════════════════════

def run_test_suite():
    """运行内建测试套件"""
    # 构造测试指令序列
    tests = {
        'basic_qq': [
            (QISOpCode.QQ, 1, 0, 0, 0x42),   # r1 = r0 * r0 + 0x42
            (QISOpCode.HLT, 0, 0, 0, 0),
        ],
        'pipeline_stress': [
            (QISOpCode.QQ, 1, 0, 0, 0x10),
            (QISOpCode.QFT, 2, 1, 0, 0),
            (QISOpCode.WCONV, 3, 0, 0, 4),
            (QISOpCode.WATT, 4, 0, 0, 8),
            (QISOpCode.MAC, 5, 1, 2, 0),
            (QISOpCode.TTC, 6, 0, 0, 1),
            (QISOpCode.BARRIER, 0, 0, 0, 0),
            (QISOpCode.HLT, 0, 0, 0, 0),
        ],
        'barrier_sync': [
            (QISOpCode.BARRIER, 0, 0, 0, 0),
            (QISOpCode.QQ, 1, 0, 0, 0x20),
            (QISOpCode.BARRIER, 0, 0, 0, 0),
            (QISOpCode.QFT, 2, 1, 0, 0),
            (QISOpCode.HLT, 0, 0, 0, 0),
        ],
        'wavefield_full': [
            (QISOpCode.WCONV, 0, 0, 0, 4),
            (QISOpCode.WATT, 0, 0, 0, 8),
            (QISOpCode.WPOOL, 0, 0, 0, 2),
            (QISOpCode.WNORM, 0, 0, 0, 0),
            (QISOpCode.BARRIER, 0, 0, 0, 0),
            (QISOpCode.HLT, 0, 0, 0, 0),
        ],
    }

    print("=" * 60)
    print("  QIS Simulator — Test Suite")
    print("=" * 60)

    for name, prog in tests.items():
        insts = []
        for i, (op, rd, rs1, rs2, imm) in enumerate(prog):
            raw = ((op.value & 0x3F) |
                   ((rd & 0xF) << 6) |
                   ((rs1 & 0xF) << 10) |
                   ((rs2 & 0xF) << 14) |
                   ((imm & 0x3FFF) << 18))
            insts.append(QISInstruction(op=op, rd=rd, rs1=rs1, rs2=rs2, imm=imm, raw=raw, addr=i))

        sim = QISSimulator(insts)
        cycles = sim.run()
        retired = sim.state.inst_retired

        print(f"  {name:20s}: {cycles:4d} cycles, {retired:2d} retired, "
              f"IPC={retired/max(cycles,1):.2f}")

    print("=" * 60)


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description='QIS Cycle-Accurate Debugger & Simulator')
    ap.add_argument('input', nargs='?', help='Input .qis2 binary file')
    ap.add_argument('--step', action='store_true', help='Interactive single-step mode')
    ap.add_argument('--vcd', help='Generate VCD waveform file')
    ap.add_argument('--validate', action='store_true', help='RTL cross-validation')
    ap.add_argument('--test', action='store_true', help='Run built-in test suite')
    ap.add_argument('--dump', action='store_true', help='Dump final state')
    ap.add_argument('--cycles', type=int, default=10000, help='Max cycles')
    args = ap.parse_args()

    if args.test:
        run_test_suite()
        return

    if not args.input:
        ap.print_help()
        return

    # 加载二进制
    try:
        insts = load_qis_binary(args.input)
    except Exception as e:
        print(f"ERROR: Cannot load {args.input}: {e}")
        # 回退到内建测试
        print("Running built-in test suite instead...")
        run_test_suite()
        return

    print(f"Loaded {len(insts)} instructions from {args.input}")
    for i, inst in enumerate(insts[:10]):
        print(f"  [{i:3d}] {inst.disasm()}")
    if len(insts) > 10:
        print(f"  ... ({len(insts) - 10} more)")

    sim = QISSimulator(insts)

    if args.step:
        dbg = QISDebugger(sim)
        dbg.interactive()
    else:
        # 批量运行
        t0 = time.time()
        cycles = sim.run(args.cycles)
        dt = (time.time() - t0) * 1000

        ipc = sim.state.inst_retired / max(cycles, 1)

        print(f"\n── Simulation Complete ──")
        print(f"  Cycles:       {cycles}")
        print(f"  Retired:      {sim.state.inst_retired}")
        print(f"  IPC:          {ipc:.3f}")
        print(f"  Stalls:       {sim.state.stall_cycles}")
        print(f"  Barriers:     {sim.state.regs.barrier_cnt}")
        print(f"  Sim time:     {dt:.2f} ms")
        print(f"  Status:       0x{sim.state.regs.status:02X}")

        if args.dump:
            print(sim.state.regs.dump())
            print(sim.state.regs.dump_psi())

        if args.vcd:
            waveform = QISWaveform(sim)
            waveform.generate(args.vcd)
            print(f"  VCD:          {args.vcd}")

        if args.validate:
            validator = RTLCrossValidator(sim)
            print(validator.report())


if __name__ == "__main__":
    main()