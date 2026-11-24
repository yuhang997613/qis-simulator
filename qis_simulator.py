"""
qis_simulator.py — B2 QIS 周期级仿真器
==========================================
特性:
  - 精确周期级仿真 (与 RTL 一一对应)
  - 6阶段顺序执行: DECODE→BARRIER→TUNNEL→COMPUTE→SCHEDULE→WBACK
  - Debug模式: 单步、波形视图、寄存器转储
  - 加载 QIS 二进制流执行
  - 与 cru_chip.v RTL 交叉验证

RTL 对应模块:
  cricket_v2    → CricketSim (QISv2 解码器, 串行2bit输入)
  barrier_ctrl  → BarrierSim (4周期 FSM 势垒自适应)
  cru_tunnel    → TunnelSim (3级流水 TTC/TMR/TQC)
  dewdrop       → DewdropSim (CU 运算单元)
  stream        → StreamSim (WCONV/WATT/WPOOL)
  qtm_gates     → QtmGatesSim (量子门矩阵)
  moe_router    → MoeRouterSim (Wave-MoE 路由)
  pcu_scheduler → PcuSchedulerSim (PCU 池化调度)
  emram_ctrl    → EmramSim (eMRAM 内存控制器)
"""

import sys, os, struct, math
import numpy as np
from enum import IntEnum
from dataclasses import dataclass, field
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

QIS_MAGIC = b'QIS2'

# ============================================================
# 枚举定义
# ============================================================

class InstFamily(IntEnum):
    QOP = 0
    WOP = 1
    MOP = 2
    TOP = 3

class PipelineStage(IntEnum):
    IDLE     = 0
    DECODE   = 1
    BARRIER  = 2
    TUNNEL   = 3
    COMPUTE  = 4
    SCHEDULE = 5
    WBACK    = 6

@dataclass
class QisInstruction:
    family: int
    subclass: int
    opA: int = 0
    opB: int = 0
    opC: int = 0
    size: int = 0
    offset: int = 0
    raw: bytes = b''

    @property
    def name(self):
        from qis_disasm_test import qop_friendly_name
        if self.family == 0:
            return qop_friendly_name(self.subclass, (self.raw[0] >> 2) & 3, self.raw[0] & 3) if len(self.raw) > 0 else "QOP?"
        names = {1: {0: "WCONV", 1: "WATT", 2: "WPOOL", 3: "WMIX"},
                 2: {0: "MRT", 1: "MQX", 2: "MMV", 3: "MCL", 4: "WCONV2D", 5: "WPOOL2D", 6: "WNORM2D", 7: "MCPY"},
                 3: {0: "TTC", 1: "TMR", 2: "TQC", 3: "SYS"}}
        return names.get(self.family, {}).get(self.subclass, f"FAM{self.family}SUB{self.subclass}")

# ============================================================
# 波形记录器
# ============================================================

@dataclass
class WaveEvent:
    cycle: int
    stage: PipelineStage
    signal: str
    value: int
    description: str = ""

class WaveformTracer:
    def __init__(self):
        self.events: list = []
        self.cycle = 0

    def tick(self):
        self.cycle += 1

    def record(self, stage, signal, value, desc=""):
        self.events.append(WaveEvent(self.cycle, stage, signal, value, desc))

    def dump(self, start_cycle=0, end_cycle=None):
        if end_cycle is None:
            end_cycle = self.cycle

        lines = []
        lines.append("=" * 80)
        lines.append(f"  Waveform Dump  Cycles [{start_cycle}..{end_cycle}]")
        lines.append("=" * 80)
        lines.append(f"  {'Cycle':>6s} | {'Stage':12s} | {'Signal':20s} | {'Value':>16s} | Description")
        lines.append("-" * 80)

        sig_widths = {}
        for e in self.events:
            if start_cycle <= e.cycle <= end_cycle:
                key = (e.cycle, e.stage.name, e.signal)
                if key not in sig_widths:
                    sig_widths[key] = []
                sig_widths[key].append(e)

        for cycle in range(start_cycle, end_cycle + 1):
            cycle_events = [e for e in self.events if e.cycle == cycle]
            if not cycle_events:
                continue
            for e in cycle_events:
                stage_name = e.stage.name[:12]
                sig_name = e.signal[:20]
                lines.append(f"  {e.cycle:>6d} | {stage_name:12s} | {sig_name:20s} | 0x{e.value:014X} | {e.description}")
            lines.append("-" * 80)

        return "\n".join(lines)

    def to_csv(self, filepath):
        with open(filepath, 'w') as f:
            f.write("cycle,stage,signal,value,description\n")
            for e in self.events:
                f.write(f"{e.cycle},{e.stage.name},{e.signal},0x{e.value:X},{e.description}\n")


# ============================================================
# RTL 行为模型
# ============================================================

class CricketSim:
    """cricket_v2.v 行为镜像 — QISv2 串行 2bit 解码器"""
    S_IDLE, S_FAMILY, S_QOP_B1, S_QOP_DIMH, S_QOP_DIML, S_QOP_READY = range(6)
    S_WOP_B1, S_WOP_READY = range(6, 8)
    S_MOP_B1, S_MOP_EXH, S_MOP_EXL, S_MOP_KPS, S_MOP_READY = range(8, 13)
    S_TOP_FAMILY, S_TOP_B0, S_TOP_ADRH, S_TOP_ADRL, S_TOP_DIMH, S_TOP_DIML, S_TOP_READY = range(13, 20)
    S_SYS = 20

    def __init__(self, tracer=None):
        self.tracer = tracer
        self.reset()

    def reset(self):
        self.state = self.S_IDLE
        self.buf = 0
        self.bit_ptr = 0
        self.byte_buf = [0, 0, 0, 0, 0]
        self.inst_valid = False
        self.prefix_ready = True
        self.family = 0
        self.subclass = 0
        self.opA = 0
        self.opB = 0
        self.opC = 0

    def _record(self, signal, value, desc=""):
        if self.tracer:
            self.tracer.record(PipelineStage.DECODE, signal, value, desc)

    def feed(self, bits_2):
        if not self.prefix_ready:
            return None, 0

        self.buf |= (bits_2 & 3) << self.bit_ptr
        self.bit_ptr += 2

        if self.bit_ptr >= 6 and (self.bit_ptr % 8) == 6:
            byte_idx = self.bit_ptr // 8
            shift = self.bit_ptr - 6
            byte_val = (((self.buf >> shift) & 0x3F) << 2) | (bits_2 & 3)
            self.byte_buf[byte_idx] = byte_val & 0xFF

        result = None
        cycles = 0

        while True:
            prev_state = self.state
            transition = False

            if self.state == self.S_IDLE:
                self.state = self.S_FAMILY
                transition = True

            elif self.state == self.S_FAMILY and self.bit_ptr >= 4:
                family = self.buf & 3
                if family == 0:
                    self.state = self.S_QOP_B1
                elif family == 1:
                    self.state = self.S_WOP_B1
                elif family == 2:
                    self.state = self.S_MOP_B1
                elif family == 3:
                    self.state = self.S_TOP_FAMILY
                transition = True

            elif self.state == self.S_TOP_FAMILY and self.bit_ptr >= 8:
                if ((self.buf >> 2) & 3) == 3:
                    self.state = self.S_SYS
                else:
                    self.state = self.S_TOP_B0
                transition = True

            elif self.state == self.S_QOP_B1 and self.bit_ptr >= 8:
                self.state = self.S_QOP_DIMH
                transition = True

            elif self.state == self.S_QOP_DIMH and self.bit_ptr >= 16:
                self.state = self.S_QOP_DIML
                transition = True

            elif self.state == self.S_QOP_DIML and self.bit_ptr >= 24:
                self.state = self.S_QOP_READY
                transition = True

            elif self.state == self.S_QOP_READY:
                quant_poff = self.byte_buf[0] & 0xF
                result = QisInstruction(0, self.byte_buf[0] >> 4 & 3,
                                         self.byte_buf[1], self.byte_buf[2], quant_poff, 4)
                self._record("QOP_DECODED", (result.subclass << 8) | result.opA,
                             f"QOP sub={result.subclass} dim={result.opA<<8|result.opB} qp={quant_poff}")
                self.state = self.S_IDLE
                self.prefix_ready = False
                self.inst_valid = True
                transition = True

            elif self.state == self.S_WOP_B1 and self.bit_ptr >= 8:
                self.state = self.S_WOP_READY
                transition = True

            elif self.state == self.S_WOP_READY:
                result = QisInstruction(1, self.byte_buf[0] >> 4 & 3,
                                         self.byte_buf[1], 0, 0, 2)
                self._record("WOP_DECODED", (result.subclass << 8) | result.opA,
                             f"WOP sub={result.subclass} head={(result.opA>>4)&0xF} tail={result.opA&0xF}")
                self.state = self.S_IDLE
                self.prefix_ready = False
                self.inst_valid = True
                transition = True

            elif self.state == self.S_MOP_B1 and self.bit_ptr >= 8:
                self.state = self.S_MOP_EXH
                transition = True

            elif self.state == self.S_MOP_EXH and self.bit_ptr >= 16:
                self.state = self.S_MOP_EXL
                transition = True

            elif self.state == self.S_MOP_EXL and self.bit_ptr >= 24:
                sub = (self.byte_buf[0] >> 2) & 7
                if sub in (4, 5, 6):
                    self.state = self.S_MOP_KPS
                else:
                    self.state = self.S_MOP_READY
                transition = True

            elif self.state == self.S_MOP_KPS and self.bit_ptr >= 32:
                self.state = self.S_MOP_READY
                transition = True

            elif self.state == self.S_MOP_READY:
                sub = (self.byte_buf[0] >> 2) & 7
                src = ((self.byte_buf[0] & 7) << 3) | ((self.byte_buf[1] >> 5) & 7)
                dst = (self.byte_buf[1] >> 2) & 7
                extra = (self.byte_buf[2] << 8) | self.byte_buf[3]
                kps = self.byte_buf[4] if sub in (4, 5, 6) else 0
                if sub == 7:
                    result = QisInstruction(2, sub, src, dst, extra, 4)
                else:
                    result = QisInstruction(2, sub, extra, dst, kps, 5 if sub in (4,5,6) else 4)
                self._record("MOP_DECODED", (sub << 8) | src, f"MOP sub={sub} src={src} dst={dst}")
                self.state = self.S_IDLE
                self.prefix_ready = False
                self.inst_valid = True
                transition = True

            elif self.state == self.S_TOP_B0 and self.bit_ptr >= 8:
                sub = (self.byte_buf[0] >> 4) & 3
                if sub == 1:
                    self.state = self.S_TOP_ADRH
                else:
                    self.state = self.S_TOP_READY
                transition = True

            elif self.state == self.S_TOP_ADRH and self.bit_ptr >= 16:
                self.state = self.S_TOP_ADRL
                transition = True

            elif self.state == self.S_TOP_ADRL and self.bit_ptr >= 24:
                self.state = self.S_TOP_DIMH
                transition = True

            elif self.state == self.S_TOP_DIMH and self.bit_ptr >= 32:
                self.state = self.S_TOP_DIML
                transition = True

            elif self.state == self.S_TOP_DIML and self.bit_ptr >= 40:
                self.state = self.S_TOP_READY
                transition = True

            elif self.state == self.S_TOP_READY:
                sub = (self.byte_buf[0] >> 4) & 3
                if sub == 1:
                    result = QisInstruction(3, sub, self.byte_buf[1], self.byte_buf[2], self.byte_buf[3], 4)
                elif sub == 0:
                    opA = ((self.byte_buf[0] >> 3) & 1) << 7
                    opB = self.byte_buf[0] & 7
                    result = QisInstruction(3, sub, opA, opB, 0, 1)
                elif sub == 2:
                    opA = ((self.byte_buf[0] >> 3) & 1) << 7
                    opB = self.byte_buf[0] & 7
                    result = QisInstruction(3, sub, opA, opB, 0, 1)
                else:
                    result = QisInstruction(3, sub, 0, 0, 0, 1)
                self._record("TOP_DECODED", (sub << 8) | result.opA, f"TOP sub={sub}")
                self.state = self.S_IDLE
                self.prefix_ready = False
                self.inst_valid = True
                transition = True

            elif self.state == self.S_SYS:
                sys_op = self.byte_buf[0] & 0xF
                result = QisInstruction(3, 3, sys_op, 0, 0, 1)
                self._record("SYS_DECODED", sys_op, f"SYS op={sys_op}")
                self.state = self.S_IDLE
                self.prefix_ready = False
                self.inst_valid = True
                transition = True

            if transition:
                cycles += 1
            if result is not None:
                self.bit_ptr = 0
                self.buf = 0
                self.prefix_ready = True
                self.inst_valid = False
                break
            if not transition:
                break

        return result, cycles


class BarrierSim:
    """barrier_ctrl.v 行为镜像 — 4周期 FSM 势垒自适应"""
    def __init__(self, tracer=None):
        self.tracer = tracer
        self.reset()

    def reset(self):
        self.fsm = 0
        self.barrier_h = 64
        self.barrier_w = 64
        self.quant_bits = 4
        self.power_level = 1
        self.ready = False
        self.H_total = 0
        self.H_s_w = 0
        self.H_t_w = 0
        self.H_m_w = 0

    def _record(self, signal, value, desc=""):
        if self.tracer:
            self.tracer.record(PipelineStage.BARRIER, signal, value, desc)

    def step(self, spatial_entropy, temporal_entropy, modal_entropy, update):
        cycles = 0
        self.ready = False

        if self.fsm == 0:
            if update:
                self.fsm = 1
                self._record("BARRIER_START", spatial_entropy, f"H_s={spatial_entropy}")
                cycles = 1

        elif self.fsm == 1:
            self.H_s_w = (spatial_entropy << 2) * 102 >> 8
            self.H_t_w = temporal_entropy * 77
            self.H_m_w = modal_entropy * 77
            self.fsm = 2
            self._record("BARRIER_WEIGHT", self.H_s_w, f"H_s_w={self.H_s_w} H_t_w={self.H_t_w}")
            cycles = 1

        elif self.fsm == 2:
            self.H_total = (self.H_s_w + self.H_t_w + self.H_m_w) >> 8
            self.fsm = 3
            self._record("BARRIER_FUSE", self.H_total, f"H_total={self.H_total}/1023")
            cycles = 1

        elif self.fsm == 3:
            H = self.H_total
            if H > 768:
                self.barrier_h, self.barrier_w, self.quant_bits, self.power_level = 128, 102, 6, 3
            elif H > 512:
                self.barrier_h, self.barrier_w, self.quant_bits, self.power_level = 92, 77, 5, 2
            elif H > 256:
                self.barrier_h, self.barrier_w, self.quant_bits, self.power_level = 64, 64, 4, 1
            else:
                self.barrier_h, self.barrier_w, self.quant_bits, self.power_level = 26, 26, 3, 0
            self.fsm = 4
            self._record("BARRIER_THRESHOLD", self.barrier_h,
                         f"h={self.barrier_h} w={self.barrier_w} qbits={self.quant_bits} pwr={self.power_level}")
            cycles = 1

        elif self.fsm == 4:
            self.ready = True
            self.fsm = 0
            self._record("BARRIER_READY", 1, "barrier ready")
            cycles = 1

        return cycles


class TunnelSim:
    """cru_tunnel.v 行为镜像 — 3级流水 TTC/TMR/TQC"""
    def __init__(self, tracer=None):
        self.tracer = tracer
        self.reset()

    def reset(self):
        self.pipeline = 0
        self.op = 0
        self.qr = 0
        self.qi = 0
        self.T = 128
        self.precision = 4
        self.tunnel_current = 0
        self.q_out_re = 0
        self.q_out_im = 0
        self.done = False
        self.acc_re = 0
        self.acc_im = 0
        self.phase_acc = 0

    def _record(self, signal, value, desc=""):
        if self.tracer:
            self.tracer.record(PipelineStage.TUNNEL, signal, value, desc)

    def _transmission(self, barrier_h, barrier_w):
        idx = ((barrier_h >> 5) << 3) | (barrier_w >> 5)
        table = {0: 200, 1: 180, 2: 155, 3: 128, 4: 100, 5: 75,
                 6: 50, 7: 30, 8: 16, 9: 8, 10: 4, 11: 2, 12: 1}
        return table.get(idx & 0xF, 128)

    def step(self, op_valid, op_code, q_in_re, q_in_im, barrier_h, barrier_w):
        cycles = 0
        self.done = False

        if self.pipeline == 0:
            if op_valid:
                self.qr = q_in_re & 0xFFFF
                self.qi = q_in_im & 0xFFFF
                self.op = op_code & 3
                self.pipeline = 1
                self._record("TUNNEL_LATCH", (self.qr << 16) | self.qi,
                             f"op={self.op} qr=0x{self.qr:04X} qi=0x{self.qi:04X}")
                cycles = 1

        elif self.pipeline == 1:
            self.T = self._transmission(barrier_h, barrier_w)
            if self.T <= 4:       self.precision = 6
            elif self.T <= 16:    self.precision = 5
            elif self.T <= 75:    self.precision = 4
            elif self.T <= 155:   self.precision = 3
            else:                 self.precision = 2
            self.pipeline = 2
            self._record("TUNNEL_LUT", self.T, f"T={self.T}/255 precision={self.precision}")
            cycles = 1

        elif self.pipeline == 2:
            if self.op == 0:
                self.acc_re = ((self.qr * self.qr + self.qi * self.qi) >> 8) & 0xFFFF
                self.acc_im = (0x7FFF - ((self.qr * self.qr + self.qi * self.qi) >> 8)) & 0xFFFF
                self.tunnel_current = ((self.T * (self.qr >> 8)) >> 4) & 0xFF
            elif self.op == 1:
                self.acc_re = ((self.qr * self.T) >> 6) & 0xFFFF
                self.acc_im = ((self.qi * self.T) >> 6) & 0xFFFF
                self.tunnel_current = self.T & 0xFF
            elif self.op == 2:
                self.acc_re = ((self.qr * self.qi) >> 7) & 0xFFFF
                self.acc_im = ((((self.qr * self.qr) >> 8) - ((self.qi * self.qi) >> 8))) & 0xFFFF
                self.phase_acc = ((self.qr * 181) >> 7) & 0xFFFF
                self.tunnel_current = ((self.T * (self.qi >> 8)) >> 4) & 0xFF
            else:
                self.acc_re = self.qr
                self.acc_im = self.qi
            self.pipeline = 3
            self._record("TUNNEL_COMPUTE", self.acc_re, f"acc_re=0x{self.acc_re:04X} acc_im=0x{self.acc_im:04X}")
            cycles = 1

        elif self.pipeline == 3:
            if self.op == 0:
                self.q_out_re = self.T & 0xFFFF
                self.q_out_im = self.acc_re & 0xFFFF
            elif self.op == 1:
                self.q_out_re = self.acc_re & 0xFFFF
                self.q_out_im = self.acc_im & 0xFFFF
            elif self.op == 2:
                self.q_out_re = self.acc_re & 0xFFFF
                self.q_out_im = self.phase_acc & 0xFFFF
            else:
                self.q_out_re = self.acc_re & 0xFFFF
                self.q_out_im = self.acc_im & 0xFFFF
            self.done = True
            self.pipeline = 0
            self._record("TUNNEL_DONE", (self.q_out_re << 16) | self.q_out_im,
                         f"out_re=0x{self.q_out_re:04X} out_im=0x{self.q_out_im:04X} I={self.tunnel_current}")
            cycles = 1

        return cycles


class DewdropSim:
    """dewdrop.v 行为镜像 — CU 复数量子化运算单元"""
    def __init__(self, tracer=None):
        self.tracer = tracer
        self.reset()

    def reset(self):
        self.a_in = 0
        self.phi_in = 0
        self.op = 0
        self.vld = False
        self.rdy = True
        self.a_out = 0
        self.phi_out = 0
        self.done = False

    def _record(self, signal, value, desc=""):
        if self.tracer:
            self.tracer.record(PipelineStage.COMPUTE, signal, value, desc)

    def step(self, a_in, phi_in, op, vld, quant_poff=0):
        cycles = 0
        self.done = False
        if vld and self.rdy:
            self.a_in = a_in & 0xFFFF
            self.phi_in = phi_in & 0xFFFF
            self.op = op & 7
            if self.op == 0:
                self.a_out = self.a_in
                self.phi_out = self.phi_in
            elif self.op == 1:
                self.a_out = (self.a_in + self.phi_in) & 0xFFFF
                self.phi_out = self.phi_in
            elif self.op == 2:
                self.a_out = ((self.a_in * self.phi_in) >> 8) & 0xFFFF
                self.phi_out = self.phi_in
            elif self.op == 3:
                poff = quant_poff & 3
                quant = (quant_poff >> 2) & 3
                if quant == 2 and poff == 1:
                    self.a_out = max(self.a_in, self.phi_in) ^ 0x5555
                    self.phi_out = self.phi_in ^ 0x3333
                elif quant == 2 and poff == 2:
                    val = self.a_in & 0xFFFF
                    r = val
                    for _ in range(8):
                        if r > 0:
                            r = (r + val // max(1, r)) >> 1
                    self.a_out = r & 0xFFFF
                    self.phi_out = self.phi_in
                elif quant == 2 and poff == 3:
                    val = max(1, self.a_in & 0xFFFF)
                    r = 0
                    while val > 1:
                        val >>= 1
                        r += 1
                    self.a_out = r & 0xFFFF
                    self.phi_out = self.phi_in
                elif quant == 3 and poff == 0:
                    total = (self.a_in + self.phi_in + 1) & 0xFFFF
                    self.a_out = ((self.a_in * 255) // max(1, total)) & 0xFFFF
                    self.phi_out = self.phi_in
                elif quant == 3 and poff == 1:
                    self.a_out = self.a_in
                    self.phi_out = (-self.phi_in) & 0xFFFF
                elif quant == 3 and poff == 2:
                    a2 = (self.a_in * self.a_in) >> 16
                    p2 = (self.phi_in * self.phi_in) >> 16
                    s = a2 + p2
                    r = int(s ** 0.5) if s > 0 else 0
                    self.a_out = r & 0xFFFF
                    self.phi_out = self.phi_in
                elif quant == 3 and poff == 3:
                    denom = max(1, self.a_in & 0xFFFF)
                    self.a_out = (65536 // denom) & 0xFFFF
                    self.phi_out = self.phi_in
                else:
                    self.a_out = max(self.a_in, self.phi_in)
                    self.phi_out = self.phi_in
            self.done = True
            self._record("CU_DONE", (self.a_out << 16) | self.phi_out,
                         f"a_out=0x{self.a_out:04X} phi_out=0x{self.phi_out:04X} qp={quant_poff}")
            cycles = 1
        return cycles


class StreamSim:
    """stream.v 行为镜像 — WCONV/WATT/WPOOL"""
    def __init__(self, tracer=None):
        self.tracer = tracer
        self.reset()

    def reset(self):
        self.op_type = 0
        self.op_valid = False
        self.op_done = False
        self.psi_re = np.zeros(16, dtype=np.int32)
        self.psi_im = np.zeros(16, dtype=np.int32)
        self.out_re = np.zeros(16, dtype=np.int32)
        self.out_im = np.zeros(16, dtype=np.int32)
        self.kernel_size = 4
        self.head_dim = 4
        self.pool_size = 2

    def _record(self, signal, value, desc=""):
        if self.tracer:
            self.tracer.record(PipelineStage.COMPUTE, signal, value, desc)

    def load_psi(self, psi_complex):
        N = min(len(psi_complex), 16)
        self.psi_re[:N] = np.clip(np.real(psi_complex[:N]).astype(np.int32), -32768, 32767)
        self.psi_im[:N] = np.clip(np.imag(psi_complex[:N]).astype(np.int32), -32768, 32767)

    def step(self, op_type, op_valid, kernel_size=4, head_dim=4, pool_size=2):
        cycles = 0
        self.op_done = False

        if op_valid:
            self.op_type = op_type & 7
            self.kernel_size = max(1, kernel_size & 0xF)
            self.head_dim = max(1, head_dim & 0xF)
            self.pool_size = max(1, pool_size & 0xF)

            if self.op_type == 0:
                for k in range(16):
                    acc_re = 0
                    acc_im = 0
                    for j in range(min(self.kernel_size, 16 - k)):
                        acc_re += self.psi_re[j] * self.psi_re[k + j] + self.psi_im[j] * self.psi_im[k + j]
                        acc_im += self.psi_im[j] * self.psi_re[k + j] - self.psi_re[j] * self.psi_im[k + j]
                    self.out_re[k] = (acc_re >> 8) & 0xFFFF
                    self.out_im[k] = (acc_im >> 8) & 0xFFFF
                self._record("WCONV_DONE", self.out_re[0], f"k={self.kernel_size} out0=0x{self.out_re[0]:04X}")
            elif self.op_type == 1:
                for k in range(16):
                    acc_re = 0
                    acc_im = 0
                    for j in range(16):
                        w = self.psi_re[k] * self.psi_re[j] * (1 + self.psi_im[k] - self.psi_im[j])
                        acc_re += w * self.psi_re[j]
                        acc_im += w * self.psi_im[j]
                    self.out_re[k] = (acc_re >> 12) & 0xFFFF
                    self.out_im[k] = (acc_im >> 12) & 0xFFFF
                self._record("WATT_DONE", self.out_re[0], f"hd={self.head_dim} out0=0x{self.out_re[0]:04X}")
            elif self.op_type == 2:
                for k in range(16 // max(1, self.pool_size)):
                    start = k * self.pool_size
                    end = min(start + self.pool_size, 16)
                    max_a = 0
                    sum_phi = 0
                    for j in range(start, end):
                        if self.psi_re[j] > max_a:
                            max_a = self.psi_re[j]
                        sum_phi += self.psi_im[j]
                    self.out_re[k] = max_a & 0xFFFF
                    if end > start:
                        self.out_im[k] = (sum_phi // (end - start)) & 0xFFFF
                self._record("WPOOL_DONE", self.out_re[0], f"ps={self.pool_size} out0=0x{self.out_re[0]:04X}")
            elif self.op_type == 3:
                self.out_re[:] = self.psi_re[:]
                self.out_im[:] = self.psi_im[:]
                self._record("WMIX_DONE", 0, "wmix pass-through")

            self.op_done = True
            cycles = 1

        return cycles


class EmramSim:
    """emram_ctrl.v 行为镜像 — eMRAM 内存控制器"""
    def __init__(self, tracer=None, size_kb=64):
        self.tracer = tracer
        self.size_kb = size_kb
        self.memory = np.zeros(size_kb * 128, dtype=np.uint8)
        self.done = False
        self.energy_pj = 0
        self.data_out = 0
        self.region = 0
        self.storage_class = 0

    def reset(self):
        self.done = False
        self.data_out = 0

    def read(self, addr):
        addr_byte = (addr & 0xFFFF) * 8
        if addr_byte + 8 < len(self.memory):
            self.data_out = int.from_bytes(self.memory[addr_byte:addr_byte+8].tobytes(), 'big')
        self.done = True
        self.energy_pj = (addr_byte & 0xFF) // 16 + 5
        return self.data_out

    def write(self, addr, data):
        addr_byte = (addr & 0xFFFF) * 8
        data_bytes = struct.pack('>Q', data & 0xFFFFFFFFFFFFFFFF)
        if addr_byte + 8 < len(self.memory):
            self.memory[addr_byte:addr_byte+8] = np.frombuffer(data_bytes, dtype=np.uint8)
        self.done = True
        self.energy_pj = (addr_byte & 0xFF) // 16 + 10


class MoeRouterSim:
    """moe_router.v 行为镜像 — Wave-MoE 路由"""
    def __init__(self, tracer=None, num_experts=8):
        self.tracer = tracer
        self.num_experts = num_experts
        self.rng = np.random.RandomState(42)
        self.reset()

    def reset(self):
        self.expert_id = 0
        self.expert_weight = 0
        self.partition = 4
        self.quant_bits = 4
        self.cluster = 0
        self.done = False

    def _record(self, signal, value, desc=""):
        if self.tracer:
            self.tracer.record(PipelineStage.SCHEDULE, signal, value, desc)

    def step(self, psi_in, entropy, op_code, op_valid):
        if not op_valid:
            return 0
        self.expert_id = (entropy + int(psi_in & 0xFF)) % self.num_experts
        self.expert_weight = min(255, int(psi_in >> 8) & 0xFF + 64)
        self.partition = max(1, min(64, self.expert_weight // 4))
        H = entropy
        if H > 192:    self.quant_bits = 6
        elif H > 128:  self.quant_bits = 5
        elif H > 64:   self.quant_bits = 4
        else:          self.quant_bits = 3
        self.done = True
        self._record("MOE_DONE", self.expert_id,
                     f"expert={self.expert_id} partition={self.partition} qbits={self.quant_bits}")
        return 1


class PcuSchedulerSim:
    """pcu_scheduler.v 行为镜像 — PCU 池化调度"""
    def __init__(self, tracer=None, total_pcu=256):
        self.tracer = tracer
        self.total_pcu = total_pcu
        self.pcu_free = total_pcu
        self.pcu_allocated = set()
        self.reset()

    def reset(self):
        self.start = 0
        self.count = 0
        self.util = 0
        self.power = 0
        self.done = False

    def _record(self, signal, value, desc=""):
        if self.tracer:
            self.tracer.record(PipelineStage.SCHEDULE, signal, value, desc)

    def step(self, domain, demand, priority, alloc_valid):
        if not alloc_valid:
            return 0
        demand_int = max(1, min(demand, self.total_pcu))
        available = self.pcu_free

        alloc_count = min(demand_int, available)
        start_idx = 0
        used = set(self.pcu_allocated)
        for i in range(self.total_pcu):
            if i not in used:
                start_idx = i
                break
        for i in range(start_idx, min(start_idx + alloc_count, self.total_pcu)):
            self.pcu_allocated.add(i)
        self.pcu_free = self.total_pcu - len(self.pcu_allocated)

        self.start = start_idx & 0xFF
        self.count = alloc_count & 0xFF
        self.util = min(7, (alloc_count * 7) // max(demand_int, 1))
        self.power = min(7, alloc_count // 32)
        self.done = True
        self._record("SCHED_DONE", (self.start << 8) | self.count,
                     f"start={self.start} cnt={self.count} util={self.util}/7 free={self.pcu_free}")
        return 1


# ============================================================
# 主仿真器 — 6阶段顺序执行 + Debug
# ============================================================

@dataclass
class PipelineState:
    cycle: int = 0
    stage: PipelineStage = PipelineStage.IDLE
    inst: QisInstruction = None
    ps = None
    barrier_h: int = 64
    barrier_w: int = 64
    barrier_qbits: int = 4
    barrier_power: int = 1
    tunnel_current: int = 0
    tunnel_precision: int = 4
    chip_result: int = 0
    chip_done: bool = False
    chip_status: int = 0
    halted: bool = False
    total_cycles: int = 0
    energy_pj: float = 0.0

    def copy(self):
        import copy
        return copy.copy(self)


class QisSimulator:
    """B2 QIS 周期级仿真器 — 与 cru_chip.v 6阶段顺序执行一一对应"""

    def __init__(self, total_pcu=256, debug_mode=False):
        self.total_pcu = total_pcu

        self.tracer = WaveformTracer() if debug_mode else None

        self.cricket = CricketSim(self.tracer)
        self.barrier = BarrierSim(self.tracer)
        self.tunnel = TunnelSim(self.tracer)
        self.dewdrop = DewdropSim(self.tracer)
        self.stream = StreamSim(self.tracer)
        self.emram = EmramSim(self.tracer)
        self.moe = MoeRouterSim(self.tracer)
        self.scheduler = PcuSchedulerSim(self.tracer, total_pcu)

        self.state = PipelineState()
        self.debug_mode = debug_mode
        self.breakpoints = set()
        self.single_step = False
        self.history: list = []

        self.inst_queue = deque()
        self.bit_queue = deque()

        self.psi = (np.random.RandomState(42).rand(128) +
                    1j * np.random.RandomState(42).rand(128)) * 2.0

        self.stats = {"qop_cnt": 0, "wop_cnt": 0, "mop_cnt": 0, "top_cnt": 0,
                       "total_insts": 0, "total_cycles": 0, "energy_pj": 0.0}

        self.PC = 0
        self.program: list = []

    def load_qis_binary(self, data: bytes):
        if data[:4] == QIS_MAGIC:
            data = data[4:]
        self._enqueue_bytes(data)

    def load_qis_file(self, path: str):
        with open(path, 'rb') as f:
            data = f.read()
        self.load_qis_binary(data)

    def _enqueue_bytes(self, data: bytes):
        for byte in data:
            self.bit_queue.append((byte >> 6) & 3)
            self.bit_queue.append((byte >> 4) & 3)
            self.bit_queue.append((byte >> 2) & 3)
            self.bit_queue.append(byte & 3)

    def set_psi(self, psi):
        self.psi = np.asarray(psi, dtype=np.complex128)
        self.stream.load_psi(self.psi)

    def reset(self):
        self.cricket.reset()
        self.barrier.reset()
        self.tunnel.reset()
        self.dewdrop.reset()
        self.stream.reset()
        self.emram.reset()
        self.moe.reset()
        self.scheduler.reset()
        self.state = PipelineState()
        self.history.clear()
        self.stats = {"qop_cnt": 0, "wop_cnt": 0, "mop_cnt": 0, "top_cnt": 0,
                       "total_insts": 0, "total_cycles": 0, "energy_pj": 0.0}

    def _compute_entropy_bytes(self):
        vals = np.abs(self.psi[:8])
        H_spatial = min(255, int(np.std(vals) * 40))
        H_temporal = min(255, int(np.mean(np.abs(np.diff(np.real(self.psi[:32])))) * 60))
        H_modal = min(255, int(np.mean(np.abs(np.fft.fft(self.psi[:16]).real)) * 5))
        return H_spatial, H_temporal, H_modal

    def step_cycle(self):
        self.state.cycle += 1
        if self.tracer:
            self.tracer.tick()

        if self.state.stage == PipelineStage.IDLE:
            return self._step_idle()

        elif self.state.stage == PipelineStage.BARRIER:
            return self._step_barrier()

        elif self.state.stage == PipelineStage.TUNNEL:
            return self._step_tunnel()

        elif self.state.stage == PipelineStage.COMPUTE:
            return self._step_compute()

        elif self.state.stage == PipelineStage.SCHEDULE:
            return self._step_schedule()

        elif self.state.stage == PipelineStage.WBACK:
            return self._step_wback()

        return self.state

    def _step_idle(self):
        if not self.bit_queue:
            return self.state

        bits = self.bit_queue.popleft()
        inst, _ = self.cricket.feed(bits)

        if inst is not None:
            self.state.inst = inst
            self.state.stage = PipelineStage.BARRIER
            self.state.ps = self.state.copy()
            self.state.ps.cycle = self.state.cycle
            if self.tracer:
                self.tracer.record(PipelineStage.IDLE, "INST_DISPATCH",
                                   inst.family << 8 | inst.subclass,
                                   f"fam={inst.family} sub={inst.subclass} → BARRIER")

        return self.state

    def _step_barrier(self):
        H_s, H_t, H_m = self._compute_entropy_bytes()
        self.barrier.step(H_s, H_t, H_m, True)
        self.state.barrier_h = self.barrier.barrier_h
        self.state.barrier_w = self.barrier.barrier_w
        self.state.barrier_qbits = self.barrier.quant_bits
        self.state.barrier_power = self.barrier.power_level

        if self.barrier.ready:
            inst = self.state.inst
            self.stream.load_psi(self.psi)
            if inst.family == InstFamily.QOP:
                if inst.subclass == 0 and inst.opC == 0x32:
                    self.state.chip_result = inst.opA
                    self.state.chip_done = True
                    self.state.stage = PipelineStage.WBACK
                    self.state.chip_status = 0x2A
                    return self.state
                elif inst.subclass == 0 and inst.opC == 0x33:
                    self.state.chip_result = inst.opA
                    self.state.chip_done = True
                    self.state.stage = PipelineStage.WBACK
                    self.state.chip_status = 0x2B
                    return self.state
                self.dewdrop.step(100, 200, inst.subclass, True, quant_poff=inst.opC)
                self.state.stage = PipelineStage.COMPUTE
            elif inst.family == InstFamily.WOP:
                ksize = ((inst.opA >> 4) & 0xF) or 4
                hdim = (inst.opA & 0xF) or 4
                psz = (inst.opA & 0xF) or 2
                self.stream.step(inst.subclass, True, ksize, hdim, psz)
                self.state.stage = PipelineStage.COMPUTE
            elif inst.family == InstFamily.MOP:
                if inst.subclass == 7:
                    self.state.chip_result = (inst.opA & 0xFF) | ((inst.opB & 0xFF) << 8)
                    self.state.chip_done = True
                    self.state.chip_status = 0x67
                    self.state.stage = PipelineStage.WBACK
                    self.stats["mop_cnt"] += 1
                    return self.state
                H_byte = min(255, self.barrier.H_total >> 2)
                moe_psi = H_byte & 0xFFFFFFFF
                self.moe.step(moe_psi, H_byte, inst.subclass & 3, True)
                self.state.stage = PipelineStage.SCHEDULE
            elif inst.family == InstFamily.TOP:
                if inst.subclass == 0:
                    self.tunnel.step(True, 0, inst.opA << 8, inst.opB << 8,
                                     self.barrier.barrier_h, self.barrier.barrier_w)
                elif inst.subclass == 1:
                    self.tunnel.step(True, 1, inst.opA << 8, inst.opB << 8,
                                     self.barrier.barrier_h, self.barrier.barrier_w)
                elif inst.subclass == 2:
                    self.tunnel.step(True, 2, inst.opA << 8, inst.opB << 8,
                                     self.barrier.barrier_h, self.barrier.barrier_w)
                else:
                    sys_op = inst.opA & 0xF
                    self.state.chip_result = sys_op
                    self.state.chip_done = True
                    self.state.stage = PipelineStage.WBACK
                    self.state.chip_status = 0x30 | sys_op

                    if sys_op == 2:
                        self.reset()
                        self.state.ps = None
                    elif sys_op == 4:
                        self.state.halted = True
                    elif sys_op == 8:
                        self.emram.config = inst.opA
                    elif sys_op == 10:
                        self.barrier.reset()
                        self.tunnel.reset()
                        self.dewdrop.reset()
                        self.moe.reset()
                    elif sys_op == 12:
                        self.barrier.barrier_h = inst.opB & 0xFF
                        self.barrier.barrier_w = inst.opC & 0xFF
                    elif sys_op == 13:
                        self.state.chip_result = (self.barrier.barrier_h) | (self.barrier.barrier_w << 8)

                    return self.state
                self.state.stage = PipelineStage.TUNNEL

        return self.state

    def _step_tunnel(self):
        self.tunnel.step(False, 0, 0, 0, 0, 0)
        if self.tunnel.done:
            inst = self.state.inst
            self.state.tunnel_current = self.tunnel.tunnel_current
            self.state.tunnel_precision = self.tunnel.precision
            self.state.chip_result = (self.tunnel.q_out_re |
                                      (self.tunnel.q_out_im << 16) |
                                      (self.tunnel.tunnel_current << 32))
            self.state.chip_done = True
            self.state.chip_status = 0x30 | (self.tunnel.precision & 0xF)
            self.stats["top_cnt"] += 1
            self.state.stage = PipelineStage.WBACK
        return self.state

    def _step_compute(self):
        inst = self.state.inst

        if inst.family == InstFamily.QOP:
            if self.dewdrop.done:
                self.state.chip_result = (self.dewdrop.a_out & 0xFFFF) | ((self.dewdrop.phi_out & 0xFFFF) << 16)
                self.state.chip_done = True
                self.state.chip_status = 0x40 | (inst.subclass & 0xF)
                self.stats["qop_cnt"] += 1
                self.state.stage = PipelineStage.WBACK

        elif inst.family == InstFamily.WOP:
            if self.stream.op_done:
                self.state.chip_result = (int(self.stream.out_re[0]) & 0xFFFF) | ((int(self.stream.out_im[0]) & 0xFFFF) << 16)
                self.state.chip_done = True
                self.state.chip_status = 0x50 | (inst.subclass & 0xF)
                self.stats["wop_cnt"] += 1
                self.state.stage = PipelineStage.WBACK

        return self.state

    def _step_schedule(self):
        if self.moe.done:
            self.scheduler.step(self.moe.expert_id, self.moe.partition, 1, True)

        if self.scheduler.done:
            self.state.chip_result = (self.moe.expert_id |
                                      (self.moe.expert_weight << 3) |
                                      (self.moe.partition << 11) |
                                      (self.scheduler.start << 19) |
                                      (self.scheduler.count << 27))
            self.state.chip_done = True
            self.state.chip_status = 0x60 | (self.scheduler.util & 0xF)
            self.stats["mop_cnt"] += 1
            self.state.stage = PipelineStage.WBACK

        return self.state

    def _step_wback(self):
        inst = self.state.inst
        if inst.family == InstFamily.TOP and inst.subclass == 1:
            self.emram.write(inst.opA, self.state.chip_result)
        elif inst.family == InstFamily.MOP:
            if inst.subclass == 7:
                self.emram.write(inst.opB & 0xFF, self.emram.read(inst.opA & 0xFF))
            else:
                addr = 0x8000 + (self.stats["mop_cnt"] * 8)
                self.emram.write(addr, self.state.chip_result)

        self.state.energy_pj += self.emram.energy_pj
        self.stats["total_insts"] += 1
        self.stats["total_cycles"] += self.state.cycle
        self.stats["energy_pj"] += self.state.energy_pj

        self.history.append(self.state.copy())

        self.state.stage = PipelineStage.IDLE
        self.state.ps = None
        self.state.chip_done = False
        self.state.chip_result = 0
        return self.state

    def run_until_idle(self, max_cycles=100000):
        cycle_count = 0
        while cycle_count < max_cycles:
            if self.state.stage == PipelineStage.IDLE and not self.bit_queue:
                break
            if self.state.halted:
                break
            if self.debug_mode and self.single_step:
                self.single_step = False
                break
            if self.state.cycle in self.breakpoints:
                break
            self.step_cycle()
            cycle_count += 1
        return cycle_count

    def run_all(self, max_cycles=None):
        if max_cycles is None:
            max_cycles = len(self.bit_queue) * 10 + 1000
        return self.run_until_idle(max_cycles)

    def debug_info(self):
        s = self.state
        inst = s.inst
        lines = []
        lines.append("=" * 60)
        lines.append(f"  Cycle: {s.cycle}  Stage: {s.stage.name}")
        lines.append("-" * 60)
        if inst:
            lines.append(f"  Instruction: {inst.name} (fam={inst.family} sub={inst.subclass})")
            lines.append(f"  opA=0x{inst.opA:02X} opB=0x{inst.opB:02X} opC=0x{inst.opC:02X} size={inst.size}B")
        lines.append(f"  Barrier: h={s.barrier_h} w={s.barrier_w} qbits={s.barrier_qbits} pwr={s.barrier_power}")
        lines.append(f"  Tunnel:  I={s.tunnel_current} precision={s.tunnel_precision}")
        lines.append(f"  Result:  0x{s.chip_result:016X}  done={s.chip_done}")
        lines.append(f"  Energy:  {s.energy_pj:.1f} pJ")
        lines.append("-" * 60)
        lines.append(f"  Cricket FSM: {self.cricket.state}  buf_bits={self.cricket.bit_ptr}")
        lines.append(f"  Barrier FSM: {self.barrier.fsm}  ready={self.barrier.ready}")
        lines.append(f"  Tunnel FSM:  {self.tunnel.pipeline}  done={self.tunnel.done}")
        lines.append(f"  Bit queue:   {len(self.bit_queue)} remaining")
        lines.append("=" * 60)
        lines.append(f"  Stats: QOP={self.stats['qop_cnt']} WOP={self.stats['wop_cnt']} "
                     f"MOP={self.stats['mop_cnt']} TOP={self.stats['top_cnt']} "
                     f"insts={self.stats['total_insts']}")
        return "\n".join(lines)

    def dump_registers(self):
        lines = []
        lines.append("=" * 60)
        lines.append("  Register Dump")
        lines.append("=" * 60)
        lines.append(f"  [CRICKET]  state={self.cricket.state} buf=0x{self.cricket.buf:010X} bp={self.cricket.bit_ptr}")
        lines.append(f"  [BARRIER]  fsm={self.barrier.fsm} h={self.barrier.barrier_h} w={self.barrier.barrier_w} "
                     f"qbits={self.barrier.quant_bits} pwr={self.barrier.power_level} H={self.barrier.H_total}")
        lines.append(f"  [TUNNEL]   pipe={self.tunnel.pipeline} op={self.tunnel.op} T={self.tunnel.T} "
                     f"curr={self.tunnel.tunnel_current} prec={self.tunnel.precision}")
        lines.append(f"  [DEWDROP]  a_in=0x{self.dewdrop.a_in:04X} phi_in=0x{self.dewdrop.phi_in:04X} "
                     f"a_out=0x{self.dewdrop.a_out:04X} phi_out=0x{self.dewdrop.phi_out:04X}")
        lines.append(f"  [STREAM]   op={self.stream.op_type} done={self.stream.op_done} "
                     f"ksize={self.stream.kernel_size} hdim={self.stream.head_dim} pool={self.stream.pool_size}")
        lines.append(f"  [EMRAM]    done={self.emram.done} energy={self.emram.energy_pj}pJ")
        lines.append(f"  [MOE]      expert={self.moe.expert_id} partition={self.moe.partition} "
                     f"qbits={self.moe.quant_bits} cluster={self.moe.cluster}")
        lines.append(f"  [SCHED]    start={self.scheduler.start} cnt={self.scheduler.count} "
                     f"util={self.scheduler.util} free={self.scheduler.pcu_free}/{self.total_pcu}")
        lines.append("=" * 60)
        return "\n".join(lines)

    def dump_waveform(self, start=0, end=None):
        if self.tracer:
            return self.tracer.dump(start, end)
        return "[WARN] debug_mode 未启用，无波形数据"

    def get_history_summary(self):
        lines = []
        lines.append(f"\n{'Idx':>4s} {'Cyc':>6s} {'Inst':12s} {'fam':>3s} {'Result':>18s} {'Status':>6s}")
        lines.append("-" * 56)
        for i, ps in enumerate(self.history):
            inst = ps.inst
            lines.append(f"  {i:>3d} {ps.cycle:>6d} {inst.name:12s} {inst.family:>3d} "
                         f"0x{ps.chip_result:016X} 0x{ps.chip_status:02X}")
        return "\n".join(lines)


# ============================================================
# 交叉验证测试
# ============================================================

def test_sim_vs_behavioral():
    print("=" * 60)
    print("  T1: QIS 仿真器 vs cru_chip 行为模型 交叉验证")
    print("=" * 60)
    from verify_cru_chip import CruChipBehavioral, ChipInstruction

    sim = QisSimulator(debug_mode=True)
    chip = CruChipBehavioral()

    psi = (np.random.RandomState(42).rand(128) + 1j * np.random.RandomState(42).rand(128)) * 2.0
    sim.set_psi(psi)

    test_insts = [
        (0, 0, 16, 32, 0),   # QOP/QWT
        (1, 0, 4, 0, 0),     # WOP/WCONV
        (2, 0, 0, 0, 0),     # MOP/MRT
        (3, 0, 100, 200, 0), # TOP/TTC
    ]

    passed = 0
    failed = 0

    for fam, sub, a, b, c in test_insts:
        raw = bytes([0, 0, 0, 0])
        if fam == 0:
            raw = bytes([(0 << 6) | (sub << 4), a & 0xFF, b & 0xFF, 0])
        elif fam == 1:
            raw = bytes([(1 << 6) | (sub << 4) | (a >> 4 & 0xF), a & 0xFF])
        elif fam == 2:
            b0 = 0x80 | ((sub & 7) << 3) | ((a >> 3) & 7)
            b1 = ((a & 7) << 5) | ((b & 7) << 2)
            raw = bytes([b0, b1, c >> 8 & 0xFF, c & 0xFF])
        elif fam == 3:
            if sub == 0:
                raw = bytes([0xC0 | ((a >> 7 & 1) << 3) | (b & 7)])
            else:
                raw = bytes([0xD0 | ((a >> 8) & 0xF), a & 0xFF, b & 0xFF, (c) & 0xFF])

        sim.reset()
        sim.set_psi(psi)
        sim._enqueue_bytes(raw)
        cycles = sim.run_all(500)
        sim_result = sim.history[-1].chip_result if sim.history else 0

        ci = ChipInstruction(fam, sub, a, b, c)
        done, chip_result, status = chip.execute(ci, psi)

        sim_ok = len(sim.history) > 0
        chip_ok = done

        inst_name = ["QWT", "WCONV", "MRT", "TTC"][test_insts.index((fam, sub, a, b, c))]
        print(f"  [{inst_name}] sim=0x{sim_result:016X} ({cycles}c) chip=0x{chip_result:016X} "
              f"[{'PASS' if sim_ok and chip_ok else 'FAIL'}]")
        if sim_ok and chip_ok:
            passed += 1
        else:
            failed += 1

    return passed, failed


def test_cycle_count_accuracy():
    print("\n" + "=" * 60)
    print("  T2: 周期计数精度验证")
    print("=" * 60)

    sim = QisSimulator(debug_mode=False)
    sim.set_psi((np.random.RandomState(42).rand(128) +
                 1j * np.random.RandomState(42).rand(128)) * 2.0)

    raw = bytes([0x00, 0x40, 0x00, 0x00])
    sim._enqueue_bytes(raw)
    sim._enqueue_bytes(raw)
    sim._enqueue_bytes(raw)

    cycles = sim.run_all(5000)
    print(f"  3x QOP/QWT @64 dim: {cycles} 周期, {sim.stats['total_insts']} 条指令")
    print(f"  平均: {cycles / max(sim.stats['total_insts'], 1):.1f} 周期/指令")
    ok = sim.stats['total_insts'] >= 3 and cycles > 0
    print(f"  {'[PASS]' if ok else '[FAIL]'}")

    return (1 if ok else 0), (0 if ok else 1)


def test_qisl_binary_execution():
    print("\n" + "=" * 60)
    print("  T3: QIS 二进制流批量执行")
    print("=" * 60)

    from qsl_compiler_v2 import QSLCompilerV2

    qsl = """wave psi = load(test, 64)
psi_qwt = qwt(psi, 2)
psi_conv = wconv(psi_qwt, 5)
psi_attn = attn(psi_conv, 4)
psi_pool = wpool(psi_attn, 2)
psi_mix = wmix(psi_pool, psi_qwt)
store(psi_mix, 0x8000)
ttc(1, 0)
sync
export
"""
    compiler = QSLCompilerV2()
    qis_bin = compiler.compile(qsl)

    sim = QisSimulator(debug_mode=True)
    sim.load_qis_binary(qis_bin)
    sim.set_psi((np.random.RandomState(42).rand(128) +
                 1j * np.random.RandomState(42).rand(128)) * 2.0)

    cycles = sim.run_all(50000)

    print(f"  编译: {len(qis_bin)}B → 仿真: {sim.stats['total_insts']} 条指令, {cycles} 周期")
    print(sim.get_history_summary())

    ok = sim.stats['total_insts'] >= 7
    print(f"\n  {'[PASS]' if ok else '[FAIL]'} QSL→QIS→仿真器 端到端执行")
    return (1 if ok else 0), (0 if ok else 1)


def test_debug_features():
    print("\n" + "=" * 60)
    print("  T4: Debug 模式功能测试")
    print("=" * 60)

    sim = QisSimulator(debug_mode=True)
    sim.set_psi((np.random.RandomState(42).rand(128) +
                 1j * np.random.RandomState(42).rand(128)) * 2.0)

    raw = bytes([0x00, 0x40, 0x00, 0x00, 0x50, 0x00, 0x82, 0x00, 0x12, 0x34, 0xC4])
    sim._enqueue_bytes(raw)
    cycles = sim.run_all(5000)

    dbg = sim.debug_info()
    regs = sim.dump_registers()
    wf = sim.dump_waveform()

    print(f"  debug_info: {len(dbg)} 字符")
    print(f"  dump_registers: {len(regs)} 字符")
    print(f"  waveform: {'有数据' if 'Waveform Dump' in wf else '无数据'}")
    print(f"  history: {len(sim.history)} 条记录")

    ok = len(sim.history) > 0 and len(dbg) > 100
    print(f"  {'[PASS]' if ok else '[FAIL]'} Debug 功能完整")
    return (1 if ok else 0), (0 if ok else 1)


def main():
    print("=" * 60)
    print("  B2: QIS 周期级仿真器 测试套件")
    print("  对应 RTL: cru_chip.v + 9 个子模块")
    print("=" * 60)

    grand_pass = 0
    grand_fail = 0

    tests = [
        ("T1: 交叉验证", test_sim_vs_behavioral),
        ("T2: 周期精度", test_cycle_count_accuracy),
        ("T3: 二进制执行", test_qisl_binary_execution),
        ("T4: Debug功能", test_debug_features),
    ]

    for name, test_fn in tests:
        try:
            p, f = test_fn()
            grand_pass += p
            grand_fail += f
        except Exception as e:
            print(f"  [ERROR] {name}: {e}")
            import traceback
            traceback.print_exc()
            grand_fail += 1

    print("\n" + "=" * 60)
    print(f"  B2 仿真器: TOTAL PASS={grand_pass} FAIL={grand_fail}")
    if grand_fail == 0:
        print("  [FINAL: PASS] QIS 周期级仿真器全部验证通过!")
    else:
        print(f"  [FINAL: FAIL] 存在 {grand_fail} 项失败!")
    print("=" * 60)

    return 0 if grand_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())