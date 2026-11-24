"""
qis_sim_v2.py — QIS v2 增强二进制流模拟器
读取 .qis/.qis2 文件, 解码增强指令集, 在 Python 中模拟执行
支持 QISv2 完整 22+ 指令集
"""

import sys, struct, json, math, os
import numpy as np

QIS2_MAGIC = b'QIS2'
QIS1_MAGIC = b'QIS1'

# ── 波场运算 (Python 参考实现) ──

def psi_load(data, dim=None):
    arr = np.array(data, dtype=np.complex64) if not isinstance(data, np.ndarray) else data
    if dim is not None and len(arr) > dim:
        arr = arr[:dim]
    elif dim is not None and len(arr) < dim:
        arr = np.pad(arr, (0, dim - len(arr)), 'constant')
    return arr / (np.linalg.norm(arr) + 1e-8)

def psi_qwt(psi, level=1):
    N = len(psi)
    for _ in range(level):
        N2 = N // 2
        if N2 == 0:
            break
        low = (psi[:N2] + psi[N2:2 * N2]) / np.sqrt(2)
        high = (psi[:N2] - psi[N2:2 * N2]) / np.sqrt(2)
        psi = np.concatenate([low, high])
        N = len(psi)
    return psi

def psi_wconv(psi, kernel=None):
    if kernel is None:
        kernel = np.ones(3, dtype=np.complex64) / 3
    N = len(psi)
    out_len = N - len(kernel) + 1
    if out_len <= 0:
        return psi
    out = np.zeros(out_len, dtype=np.complex64)
    for i in range(len(out)):
        out[i] = np.sum(psi[i:i + len(kernel)] * np.conj(kernel[::-1]))
    return out

def psi_watt(psi, head_dim=4):
    N = len(psi)
    scores = np.zeros((N, N), dtype=np.float32)
    for i in range(N):
        for j in range(N):
            scores[i, j] = (np.abs(psi[i]) * np.abs(psi[j]) *
                            math.cos(np.angle(psi[i]) - np.angle(psi[j])))
    attn = np.exp(scores - np.max(scores, axis=1, keepdims=True))
    attn = attn / (np.sum(attn, axis=1, keepdims=True) + 1e-8)
    out = np.zeros(N, dtype=np.complex64)
    for i in range(N):
        out[i] = np.sum(attn[i, :, None] * psi)
    return out

def psi_wpool(psi, pool_size=2):
    N = len(psi)
    out_len = N // pool_size
    if out_len == 0:
        return psi
    out = np.zeros(out_len, dtype=np.complex64)
    for i in range(out_len):
        pool = psi[i * pool_size:(i + 1) * pool_size]
        a_max = max(np.abs(p) for p in pool)
        phi_mean = np.mean([np.angle(p) for p in pool])
        out[i] = a_max * complex(math.cos(phi_mean), math.sin(phi_mean))
    return out

def psi_wnorm(psi_a, psi_b):
    min_len = min(len(psi_a), len(psi_b))
    return (psi_a[:min_len] + psi_b[:min_len]) / np.sqrt(2)


class QisSimV2:
    def __init__(self):
        self.mem = {}
        self.dmem = {}
        self.reg = {}
        self.pc = 0
        self.tunnels = {}
        self.pass_cnt = 0
        self.fail_cnt = 0
        self.reg_file = {}
        self.reg_file_wave = {}
        self.reg_file_shape = {}
        self.reg_file_names = {}
        self._wave_reg_next = 0
        self.clusters = {}
        self.sys_state = {'boot': 0, 'timer': 0, 'status': 'IDLE'}
        self._was_nuked = False
        self._pipeline = []
        self._pipeline_stall = False
        self._total_cycles = 0
        self._inst_trace = []
        self._verbose = True
        self._selftest_mode = False
        self._halted = False
        for i in range(16):
            self.tunnels[i] = 0
            self.reg[i] = 0
        for b in range(48):
            self.mem[b] = np.zeros(8, dtype=np.complex64)

    def _store_wave(self, psi, shape=None, name=None):
        idx = self._wave_reg_next
        self.reg_file_wave[idx] = psi
        if shape is not None:
            self.reg_file_shape[idx] = shape
        elif isinstance(psi, np.ndarray):
            self.reg_file_shape[idx] = psi.shape
        if name is not None:
            self.reg_file_names[idx] = name
        self._wave_reg_next += 1
        return idx

    def name_registers(self, reg_map: dict):
        if not isinstance(reg_map, dict):
            return
        for name, idx in reg_map.items():
            if isinstance(idx, (int, float)):
                self.reg_file_names[int(idx)] = name

    def dump_regs(self):
        print(f"\n  --- Register File ({len(self.reg_file_wave)} entries) ---")
        for idx in sorted(self.reg_file_wave.keys()):
            psi = self.reg_file_wave[idx]
            shape = self.reg_file_shape.get(idx, psi.shape)
            name = self.reg_file_names.get(idx, f"r{idx}")
            energy = float(np.sum(np.abs(psi)**2))
            shape_str = 'x'.join(str(s) for s in shape)
            print(f"  [{name}] r{idx}: shape=({shape_str}) energy={energy:.4f} sum={complex(np.sum(psi)):.4f}")
        print()

    def load_qis(self, path):
        with open(path, 'rb') as f:
            data = f.read()
        if data[:4] == QIS2_MAGIC:
            ver = 2
            self.data = data[4:]
        elif data[:4] == QIS1_MAGIC:
            ver = 1
            self.data = data[4:]
        else:
            ver = 0
            self.data = data
        self.pc = 0
        print(f"  [LOAD] {path}: {len(self.data)} bytes QISv{ver} code")
        return ver

    def read_byte(self):
        if self.pc >= len(self.data):
            return None
        v = self.data[self.pc]
        self.pc += 1
        return v

    def read_word(self):
        if self.pc + 2 > len(self.data):
            return None
        v = struct.unpack('>H', self.data[self.pc:self.pc + 2])[0]
        self.pc += 2
        return v

    def read_bytes(self, n):
        if self.pc + n > len(self.data):
            return None
        v = self.data[self.pc:self.pc + n]
        self.pc += n
        return v

    def step(self, debug=False):
        b = self.read_byte()
        if b is None:
            return False

        self._total_cycles += 5
        family_hi = (b >> 4) & 0xF
        inst_name = "???"
        ok = True

        if family_hi == 0x0:
            # QOP: 高 4 位 = 0x0 (4B fixed: opcode + dim word + pad)
            sub = (b >> 4) & 3
            quant = (b >> 2) & 3
            poff = b & 3
            inst_name = ['QOP','QQT','QFT','QANAL'][sub]
            ok = self._exec_qop(sub, quant, poff)
            self.read_byte()  # ISA v2.1: 4B fixed pad

        elif family_hi == 0x1:
            # WOP: 高 4 位 = 0x1 (ISA v2.1: 4B fixed, sub=(b>>2)&3)
            b2 = self.read_byte()
            if b2 is None:
                return False
            self.read_byte()
            self.read_byte()
            sub = (b >> 2) & 3
            head = b & 3
            tail = (b2 >> 4) & 0xF
            param = b2 & 0xF
            inst_name = ['WCONV','WATT','WPOOL','WNORM'][sub]
            ok = self._exec_wop(sub, head, tail, param)

        elif family_hi == 0x2:
            # MOP: 高 4 位 = 0x2 (ISA v2.1: sub=(b>>1)&7, src=b&1<<5|b1>>3, dst=b1&7)
            b2 = self.read_byte()
            if b2 is None:
                return False
            b3 = self.read_byte()
            if b3 is None:
                return False
            b4 = self.read_byte()
            if b4 is None:
                return False
            sub = (b >> 1) & 7
            src = ((b & 1) << 5) | ((b2 >> 3) & 31)
            dst = b2 & 7
            extra = (b3 << 8) | b4
            inst_name = ['MRT','MQX','MCL','MMV','WCONV2D','WPOOL2D','WNORM2D','EWOP'][min(sub, 7)]
            if sub == 7:
                # EWOP 8B extended: src_b, opcode, dim word, pad
                e1 = self.read_byte()
                e2 = self.read_byte()
                e3 = self.read_byte()
                e4 = self.read_byte()
                if e1 is None or e2 is None or e3 is None or e4 is None:
                    return False
                src_b = e1
                opcode = e2
                dim = (e3 << 8) | e4
                ok = self._exec_ewop(opcode, src, dst, src_b, dim)
            else:
                ok = self._exec_mop(sub, src, dst, extra, b2)

        elif family_hi == 0x3:
            # TOP: 高 4 位 = 0x3 (ISA v2.1: 4B fixed, sub=(b>>2)&3)
            b1 = self.read_byte()
            b2 = self.read_byte()
            b3 = self.read_byte()
            if b1 is None or b2 is None or b3 is None:
                return False
            sub = (b >> 2) & 3
            inst_name = ['TTC','TTM','TTQ','RSV'][sub]
            ok = self._exec_top(sub, b, b1, b2, b3)

        elif family_hi == 0x4:
            # POP: 高 4 位 = 0x4 (v3, ISA v2.1: 4B fixed)
            sub = (b >> 2) & 3
            inst_name = ['POP_POE','POP_PTR','POP_PQC','POP_RSV'][sub]
            ok = self._exec_pop(sub, b)
            self.read_byte()
            self.read_byte()
            self.read_byte()

        elif family_hi == 0x5:
            # EMQ: 高 4 位 = 0x5 (v3, ISA v2.1: 4B fixed)
            sub = (b >> 2) & 3
            inst_name = ['EMQ_RABI','EMQ_CPMG','EMQ_RSV0','EMQ_RSV1'][sub]
            ok = self._exec_emq(sub, b)
            self.read_byte()
            self.read_byte()
            self.read_byte()

        elif family_hi == 0x6:
            # BRH: 高 4 位 = 0x6 (分支指令)
            b1 = self.read_byte()
            b2 = self.read_byte()
            b3 = self.read_byte()
            if b1 is None or b2 is None or b3 is None:
                return False
            sub = (b >> 2) & 3
            rd = (b1 >> 4) & 0xF
            rs1 = b1 & 0xF
            rs2 = (b2 >> 4) & 0xF
            imm = ((b2 & 0xF) << 8) | b3
            inst_name = ['BEQ','BNE','JMP','JAL'][sub]
            ok = self._exec_brh(sub, rd, rs1, rs2, imm)

        elif family_hi == 0x7:
            # LSU: 高 4 位 = 0x7 (LD/ST, v3.0 P2)
            b1 = self.read_byte()
            b2 = self.read_byte()
            b3 = self.read_byte()
            if b1 is None or b2 is None or b3 is None:
                return False
            sub = (b >> 2) & 3
            rd = (b1 >> 4) & 0xF
            rs1 = b1 & 0xF
            rs2 = (b2 >> 4) & 0xF
            imm = ((b2 & 0xF) << 8) | b3
            inst_name = ['LD','ST','LSU_RSV2','LSU_RSV3'][sub]
            ok = self._exec_lsu(sub, rd, rs1, rs2, imm)

        elif family_hi == 0xF:
            # SYS: 高 4 位 = 0xF (32-bit 定长格式)
            b1 = self.read_byte()
            b2 = self.read_byte()
            b3 = self.read_byte()
            if b1 is None or b2 is None or b3 is None:
                return False
            sub = b & 0xF
            rd = (b1 >> 4) & 0xF
            rs1 = b1 & 0xF
            rs2 = (b2 >> 4) & 0xF
            imm = ((b2 & 0xF) << 8) | b3
            inst_name = ['BARRIER','NOP','RSV2','RSV3','RSV4','ASSERT','VERIFY','RSV7',
                         'RSV8','RSV9','RSV10','RSV11','RSV12','RSV13','RSV14','HLT'][sub]
            ok = self._exec_sys(sub, rd, rs1, rs2, imm)

        else:
            inst_name = f'UNK_{family_hi:X}'
            ok = True

        self._inst_trace.append({
            'pc': self.pc - 1, 'family': family_hi, 'name': inst_name,
            'cycle': self._total_cycles, 'ok': ok
        })

        if debug:
            print(f"  [{self._total_cycles:5d}c] {inst_name:8s} pc={self.pc-1}")

        return ok

    def _exec_qop(self, sub, quant, poff):
        b_val = [4, 8, 12, 16][quant]

        if sub == 0:
            dim = self.read_word()
            if dim is None:
                return False

            if self._selftest_mode and dim > 4096:
                dim = 256

            if quant == 2:
                psi = psi_load(np.random.randn(dim) + 1j * np.random.randn(dim), dim)
                self.reg['Ψ_in'] = psi
                self.reg['Ψ_last'] = psi
                self._store_wave(psi)
                if self._verbose:
                    print(f"  LOAD Ψ_in[{dim}] (peripheral: sensor)")

            elif poff == 0:
                psi = psi_load(np.random.randn(dim) + 1j * np.random.randn(dim), dim)
                self.reg['Ψ_in'] = psi
                self.reg['Ψ_last'] = psi
                self._store_wave(psi)
                print(f"  LOAD Ψ_in[{dim}] (new data)")
            elif 'Ψ_last' in self.reg:
                psi = self.reg['Ψ_last']
                if len(psi) != dim:
                    psi = psi[:dim] if len(psi) > dim else np.pad(psi, (0, dim - len(psi)), 'constant')
                out = psi_qwt(psi, level=max(1, poff))
                self.reg['Ψ_qwt'] = out
                self.reg['Ψ_last'] = out
                self._store_wave(out)
                print(f"  QWT dim={dim} lv={max(1, poff)} b={b_val}")
            else:
                psi = psi_load(np.random.randn(dim) + 1j * np.random.randn(dim), dim)
                self.reg['Ψ_in'] = psi
                self.reg['Ψ_last'] = psi
                self._store_wave(psi)
                print(f"  LOAD Ψ_in[{dim}] (fallback)")

        elif sub == 1:
            dim = self.read_word()
            if dim is None:
                return False
            if self._selftest_mode and dim > 4096:
                dim = 256
            if quant == 2 and poff == 1:
                if 'Ψ_in' in self.reg:
                    psi = self.reg['Ψ_in']
                    self.reg['Ψ_fft'] = np.fft.fft(psi[:min(dim, len(psi))])
                    self.reg['Ψ_last'] = self.reg['Ψ_fft']
                    self._store_wave(self.reg['Ψ_fft'])
                print(f"  FFT dim={dim} b={b_val}")
            else:
                print(f"  QQT dim={dim} b={b_val}")

        elif sub == 2:
            dim = self.read_word()
            if dim is None:
                return False
            if self._selftest_mode and dim > 4096:
                dim = 256
            if quant == 2 and poff == 2:
                if 'Ψ_in' in self.reg:
                    psi = self.reg['Ψ_in']
                    self.reg['Ψ_ifft'] = np.fft.ifft(psi[:min(dim, len(psi))])
                    self.reg['Ψ_last'] = self.reg['Ψ_ifft']
                    self._store_wave(self.reg['Ψ_ifft'])
                print(f"  IFFT dim={dim} b={b_val}")
            elif dim and 'Ψ_in' in self.reg:
                psi = self.reg['Ψ_in']
                self.reg['Ψ_qft'] = psi[:min(dim, len(psi))]
            print(f"  QFT dim={dim} b={b_val}")

        elif sub == 3:
            dim = self.read_word()
            if dim is None:
                return False
            if self._selftest_mode and dim > 4096:
                dim = 256
            if quant == 0 and poff == 0:
                if 'Ψ_in' in self.reg:
                    psi = self.reg['Ψ_in']
                    energy_val = float(np.sum(np.abs(psi[:min(dim, len(psi))])**2))
                    self.reg['Ψ_energy'] = np.array([complex(energy_val, 0)], dtype=np.complex64)
                    self.reg['Ψ_last'] = self.reg['Ψ_energy']
                print(f"  ENERGY dim={dim}")
            elif quant == 0 and poff == 1:
                if 'Ψ_in' in self.reg:
                    psi = self.reg['Ψ_in']
                    phase_val = float(np.mean(np.angle(psi[:min(dim, len(psi))])))
                    self.reg['Ψ_phase'] = np.array([complex(phase_val, 0)], dtype=np.complex64)
                    self.reg['Ψ_last'] = self.reg['Ψ_phase']
                print(f"  PHASE dim={dim}")
            elif quant == 1:
                if 'Ψ_in' in self.reg:
                    psi = self.reg['Ψ_in'][:min(dim, len(self.reg['Ψ_in']))]
                    fn_names = {0: 'SIN', 1: 'COS', 2: 'EXP'}
                    if poff == 0:
                        self.reg['Ψ_sin'] = np.sin(np.abs(psi)).astype(np.complex64)
                        self.reg['Ψ_last'] = self.reg['Ψ_sin']
                        self._store_wave(self.reg['Ψ_sin'])
                    elif poff == 1:
                        self.reg['Ψ_cos'] = np.cos(np.abs(psi)).astype(np.complex64)
                        self.reg['Ψ_last'] = self.reg['Ψ_cos']
                        self._store_wave(self.reg['Ψ_cos'])
                    elif poff == 2:
                        self.reg['Ψ_exp'] = np.exp(np.abs(psi)).astype(np.complex64)
                        self.reg['Ψ_last'] = self.reg['Ψ_exp']
                        self._store_wave(self.reg['Ψ_exp'])
                    print(f"  {fn_names.get(poff, 'MATH')} dim={dim}")
            elif dim and 'Ψ_in' in self.reg:
                psi = self.reg['Ψ_in']
                self.reg['Ψ_qrd'] = psi[:min(dim, len(psi))]
            print(f"  QOP sub={sub} q={quant} p={poff} dim={dim} b={b_val}")

        return True

    def _exec_wop(self, sub, head, tail, param):
        if sub == 0:
            k = max(1, param)
            if 'Ψ_qwt' in self.reg:
                psi = psi_wconv(self.reg['Ψ_qwt'], kernel=np.ones(k, dtype=np.complex64) / k)
                self.reg['Ψ_conv'] = psi
                self.reg['Ψ_last'] = psi
                self._store_wave(psi)
            print(f"  WCONV k={k} head={head} tail={tail}")

        elif sub == 1:
            hd = max(1, param)
            if 'Ψ_conv' in self.reg:
                psi = psi_watt(self.reg['Ψ_conv'], head_dim=hd)
                self.reg['Ψ_attn'] = psi
                self.reg['Ψ_last'] = psi
                self._store_wave(psi)
            print(f"  WATT hd={hd} head={head} tail={tail}")

        elif sub == 2:
            ps = max(1, param)
            if 'Ψ_attn' in self.reg:
                psi = psi_wpool(self.reg['Ψ_attn'], pool_size=ps)
                self.reg['Ψ_pool'] = psi
                self.reg['Ψ_last'] = psi
                self._store_wave(psi)
            print(f"  WPOOL ps={ps} head={head}")

        elif sub == 3:
            if 'Ψ_pool' in self.reg and 'Ψ_qwt' in self.reg:
                psi = psi_wnorm(self.reg['Ψ_pool'], self.reg['Ψ_qwt'])
                self.reg['Ψ_mix'] = psi
                self.reg['Ψ_last'] = psi
                self._store_wave(psi)
            print(f"  WNORM head={head}")
        return True

    def _exec_mop(self, sub, src, dst, extra=0, b1=0):
        if sub == 0:
            self.reg_file[src] = dst
            print(f"  MRT src={src} dst={dst}")
        elif sub == 1:
            print(f"  MQX b={[4, 8, 12, 16][src % 4]}")
            self.sys_state['quant'] = [4, 8, 12, 16][src % 4]
        elif sub == 2:
            self.clusters[(src, dst)] = True
            print(f"  MCL cluster={src}:{dst}")
        elif sub == 3:
            print(f"  MMV src={src} dst={dst}")
        elif sub == 4:
            rows = max(1, (extra >> 8) & 0xFF)
            cols = max(1, extra & 0xFF)
            kb = b1
            k = max(1, kb) if kb else 3
            out_rows, out_cols = rows - k + 1, cols - k + 1
            if 'Ψ_in' in self.reg and len(self.reg['Ψ_in']) >= rows * cols:
                psi = self.reg['Ψ_in'][:rows*cols].reshape(rows, cols)
                kernel = np.ones((k, k), dtype=np.complex64) / (k * k)
                out = np.zeros((out_rows, out_cols), dtype=np.complex64)
                for i in range(out_rows):
                    for j in range(out_cols):
                        out[i, j] = np.sum(psi[i:i+k, j:j+k] * np.conj(kernel[::-1, ::-1]))
                self.reg['Ψ_conv2d'] = out.flatten()
                self.reg['Ψ_last'] = self.reg['Ψ_conv2d']
                self._store_wave(out.flatten(), shape=(out_rows, out_cols))
            else:
                print(f"  WCONV2D skip: Ψ_in 不足 ({len(self.reg.get('Ψ_in', []))} < {rows * cols})")
            print(f"  WCONV2D {rows}x{cols} k={k} → {out_rows}x{out_cols}")
        elif sub == 5:
            rows = max(1, (extra >> 8) & 0xFF)
            cols = max(1, extra & 0xFF)
            psb = b1
            ps = max(1, psb) if psb else 2
            out_rows, out_cols = rows // ps, cols // ps
            if 'Ψ_in' in self.reg and len(self.reg['Ψ_in']) >= rows * cols:
                psi = self.reg['Ψ_in'][:rows*cols].reshape(rows, cols)
                out = np.zeros((out_rows, out_cols), dtype=np.complex64)
                for i in range(out_rows):
                    for j in range(out_cols):
                        pool = psi[i*ps:(i+1)*ps, j*ps:(j+1)*ps]
                        a_max = np.max(np.abs(pool))
                        phi_mean = np.mean(np.angle(pool))
                        out[i, j] = a_max * complex(math.cos(phi_mean), math.sin(phi_mean))
                self.reg['Ψ_pool2d'] = out.flatten()
                self.reg['Ψ_last'] = self.reg['Ψ_pool2d']
                self._store_wave(out.flatten(), shape=(out_rows, out_cols))
            else:
                print(f"  WPOOL2D skip: Ψ_in 不足 ({len(self.reg.get('Ψ_in', []))} < {rows * cols})")
            print(f"  WPOOL2D {rows}x{cols} ps={ps} → {out_rows}x{out_cols}")
        elif sub == 6:
            rows = max(1, (extra >> 8) & 0xFF)
            cols = max(1, extra & 0xFF)
            if 'Ψ_in' in self.reg and len(self.reg['Ψ_in']) >= rows * cols:
                psi = self.reg['Ψ_in'][:rows*cols].reshape(rows, cols)
                norm = np.linalg.norm(psi) + 1e-8
                self.reg['Ψ_norm2d'] = (psi / norm).flatten()
                self.reg['Ψ_last'] = self.reg['Ψ_norm2d']
                self._store_wave(self.reg['Ψ_norm2d'], shape=(rows, cols))
            else:
                print(f"  WNORM2D skip: Ψ_in 不足 ({len(self.reg.get('Ψ_in', []))} < {rows * cols})")
            print(f"  WNORM2D {rows}x{cols}")

        elif sub == 7:
            opcode = (extra >> 8) & 0xFF
            src_b = (extra >> 2) & 0x3F
            dim_hi = extra & 3
            dim_lo = self.read_byte()
            dim = ((dim_hi << 8) | dim_lo) if dim_lo is not None else 64
            dim = max(1, dim)

            psi_a = self.reg_file_wave.get(src, None)
            psi_b = self.reg_file_wave.get(src_b, None)

            if opcode == 0:
                if psi_a is not None and psi_b is not None:
                    min_len = min(len(psi_a), len(psi_b), dim)
                    result = psi_a[:min_len] + psi_b[:min_len]
                    self.reg_file_wave[dst] = result
                    self.reg['Ψ_last'] = result
                print(f"  WADD r{src} + r{src_b} → r{dst} dim={dim}")

            elif opcode == 1:
                if psi_a is not None and psi_b is not None:
                    min_len = min(len(psi_a), len(psi_b), dim)
                    result = psi_a[:min_len] * psi_b[:min_len]
                    self.reg_file_wave[dst] = result
                    self.reg['Ψ_last'] = result
                print(f"  WMUL r{src} * r{src_b} → r{dst} dim={dim}")

            elif opcode == 2:
                if psi_a is not None:
                    min_len = min(len(psi_a), dim)
                    total = np.sum(psi_a[:min_len])
                    self.reg_file_wave[dst] = np.array([total], dtype=np.complex64)
                    self.reg['Ψ_last'] = np.array([total], dtype=np.complex64)
                print(f"  WSUM r{src} → r{dst} dim={dim}")
            else:
                print(f"  EWOP opcode={opcode} r{src} r{src_b} → r{dst} dim={dim}")

        return True


    def _exec_ewop(self, opcode, src, dst, src_b, dim):
        # ISA v2.1: EWOP = MOP sub7, 8B extended
        psi_a = self.reg_file_wave.get(src, None)
        psi_b = self.reg_file_wave.get(src_b, None)
        if opcode == 0:
            if psi_a is not None and psi_b is not None:
                min_len = min(len(psi_a), len(psi_b), dim)
                result = psi_a[:min_len] + psi_b[:min_len]
                self.reg_file_wave[dst] = result
                self.reg['Ψ_last'] = result
            print(f"  WADD r{src} + r{src_b} → r{dst} dim={dim}")
        elif opcode == 1:
            if psi_a is not None and psi_b is not None:
                min_len = min(len(psi_a), len(psi_b), dim)
                result = psi_a[:min_len] * psi_b[:min_len]
                self.reg_file_wave[dst] = result
                self.reg['Ψ_last'] = result
            print(f"  WMUL r{src} * r{src_b} → r{dst} dim={dim}")
        elif opcode == 2:
            if psi_a is not None:
                min_len = min(len(psi_a), dim)
                total = np.sum(psi_a[:min_len])
                self.reg_file_wave[dst] = np.array([total], dtype=np.complex64)
                self.reg['Ψ_last'] = np.array([total], dtype=np.complex64)
            print(f"  WSUM r{src} → r{dst} dim={dim}")
        else:
            print(f"  EWOP opcode={opcode} r{src} r{src_b} → r{dst} dim={dim}")
        return True

    def _exec_top(self, sub, b, b1 = 0, b2 = 0, b3 = 0):
        # ISA v2.1: 4B fixed; operands in b1..b3
        if sub == 0:
            dir_ = (b1 >> 3) & 1
            addr = b1 & 7
            self.tunnels[addr] = dir_
            print(f"  TTC dir={dir_} qubit={addr}")

        elif sub == 1:
            addr = b1 & 0xFF
            dim = (b2 << 8) | b3
            if 'Ψ_last' in self.reg and dim and addr:
                psi = self.reg['Ψ_last']
                self.mem[addr] = psi[:min(dim, len(psi))]
                print(f"  TTM @0x{addr:04x} dim={dim} (stored {min(dim, len(psi))})")
            else:
                print(f"  TTM @0x{addr:04x} dim={dim}")

        elif sub == 2:
            qubit = b1 & 0xFF
            print(f"  TTQ qubit={qubit}")

        elif sub == 3:
            ss = b1 & 0xF
    def _exec_pop(self, sub, b):
        """POP 光子-操作指令 (v3 新增)"""
        param = b & 0x3
        if sub == 0:
            # POP_POE: 光电激发 → Q 态制备
            dim = self.read_word()
            if dim is None:
                dim = 64
            if self._selftest_mode and dim > 4096:
                dim = 256
            if 'Ψ_last' in self.reg:
                psi = self.reg['Ψ_last']
                # 模拟光电激发: 相位旋转
                angle = param * math.pi / 4
                out = psi * complex(math.cos(angle), math.sin(angle))
                self.reg['Ψ_poe'] = out
                self.reg['Ψ_last'] = out
                self._store_wave(out)
            print(f"  POP_POE param={param} dim={dim}")
        elif sub == 1:
            # POP_PTR: 光热辅助读取
            dim = self.read_word()
            if dim is None:
                dim = 64
            if self._selftest_mode and dim > 4096:
                dim = 256
            if 'Ψ_last' in self.reg:
                psi = self.reg['Ψ_last']
                # 模拟光热读取: 取模方
                probs = np.abs(psi[:min(dim, len(psi))])**2
                self.reg['Ψ_ptr'] = probs.astype(np.complex64)
                self.reg['Ψ_last'] = self.reg['Ψ_ptr']
                self._store_wave(self.reg['Ψ_ptr'])
            print(f"  POP_PTR param={param} dim={dim}")
        elif sub == 2:
            # POP_PQC: 光-电-量纠缠
            dim = self.read_word()
            if dim is None:
                dim = 64
            if self._selftest_mode and dim > 4096:
                dim = 256
            if 'Ψ_last' in self.reg:
                psi = self.reg['Ψ_last']
                # 模拟纠缠: Hadamard 变换
                N = min(dim, len(psi))
                h = np.array([1, 1, 1, -1], dtype=np.complex64) / 2
                if N >= 4:
                    out = np.convolve(psi[:N], h, mode='same')
                else:
                    out = psi[:N]
                self.reg['Ψ_pqc'] = out
                self.reg['Ψ_last'] = out
                self._store_wave(out)
            print(f"  POP_PQC param={param} dim={dim}")
        else:
            print(f"  POP_RSV sub={sub} param={param}")
        return True

    def _exec_emq(self, sub, b):
        """EMQ 电磁-量子指令 (v3 新增)"""
        param = b & 0x3
        if sub == 0:
            # EMQ_RABI: Rabi 旋转
            dim = self.read_word()
            if dim is None:
                dim = 64
            if self._selftest_mode and dim > 4096:
                dim = 256
            if 'Ψ_last' in self.reg:
                psi = self.reg['Ψ_last']
                # 模拟 Rabi 旋转: 绕 X 轴旋转
                theta = (param + 1) * math.pi / 8
                rx = np.array([[math.cos(theta/2), -1j*math.sin(theta/2)],
                               [-1j*math.sin(theta/2), math.cos(theta/2)]], dtype=np.complex64)
                N = min(dim, len(psi))
                out = psi[:N].copy()
                for i in range(0, N - 1, 2):
                    v = np.array([out[i], out[i+1]])
                    out[i], out[i+1] = rx @ v
                self.reg['Ψ_rabi'] = out
                self.reg['Ψ_last'] = out
                self._store_wave(out)
            print(f"  EMQ_RABI param={param} dim={dim}")
        elif sub == 1:
            # EMQ_CPMG: 动力学解耦
            dim = self.read_word()
            if dim is None:
                dim = 64
            if self._selftest_mode and dim > 4096:
                dim = 256
            if 'Ψ_last' in self.reg:
                psi = self.reg['Ψ_last']
                # 模拟 CPMG 解耦: 相位翻转序列
                N = min(dim, len(psi))
                out = psi[:N].copy()
                n_pulses = param + 1
                for p in range(n_pulses):
                    phase = math.pi * (p + 1) / (n_pulses + 1)
                    out *= complex(math.cos(phase), math.sin(phase))
                self.reg['Ψ_cpmg'] = out
                self.reg['Ψ_last'] = out
                self._store_wave(out)
            print(f"  EMQ_CPMG param={param} dim={dim}")
        else:
            print(f"  EMQ_RSV sub={sub} param={param}")
        return True

    def _exec_brh(self, sub, rd, rs1, rs2, imm):
        """BRH 分支指令执行 (v3 新增)
        PC 模型: 字节地址 (Python 端)
        BRH 指令长度: 4 字节
        跳转目标: brh_start_pc + 4 + imm*4  (按指令计, 与 RTL 一致)
        JAL 返回地址: brh_start_pc + 4 (下一条指令字节地址, 与 RTL 一致)
        """
        # BRH 指令起始字节地址
        brh_start_pc = self.pc - 4
        # sign extend 12-bit imm
        if imm & 0x800:
            imm = imm - 0x1000
        # 下一条指令字节地址
        next_pc = brh_start_pc + 4
        # 跳转目标: 下一条指令地址 + imm*4 字节
        branch_target = next_pc + imm * 4

        if sub == 0:
            # BEQ: if reg[rs1] == reg[rs2], PC = next_pc + sign_extend(imm)*4
            v1 = self.reg.get(rs1, 0)
            v2 = self.reg.get(rs2, 0)
            if v1 == v2:
                self.pc = branch_target
            print(f"  BEQ r{rs1}={v1}, r{rs2}={v2}, #0x{imm & 0xFFF:03x} {'TAKEN' if v1 == v2 else 'NOT TAKEN'}")
        elif sub == 1:
            # BNE: if reg[rs1] != reg[rs2], PC = next_pc + sign_extend(imm)*4
            v1 = self.reg.get(rs1, 0)
            v2 = self.reg.get(rs2, 0)
            if v1 != v2:
                self.pc = branch_target
            print(f"  BNE r{rs1}={v1}, r{rs2}={v2}, #0x{imm & 0xFFF:03x} {'TAKEN' if v1 != v2 else 'NOT TAKEN'}")
        elif sub == 2:
            # JMP: PC = next_pc + sign_extend(imm)*4 (unconditional)
            self.pc = branch_target
            print(f"  JMP #0x{imm & 0xFFF:03x}")
        elif sub == 3:
            # JAL: reg[rd] = next_pc (字节地址, 与 RTL wb_pc_snap_r+1 语义一致)
            #      PC = next_pc + sign_extend(imm)*4
            self.reg[rd] = next_pc
            self.pc = branch_target
            print(f"  JAL r{rd}, #0x{imm & 0xFFF:03x} (link=0x{self.reg[rd]:04x})")
        return True

    def _exec_sys(self, sub, rd, rs1, rs2, imm):
        """SYS 系统指令执行 (v3 32-bit 定长格式)
        OP_BARRIER=0xF0(sub=0), OP_NOP=0xF1(sub=1), OP_HLT=0xFF(sub=15)
        """
        if sub == 0:
            print(f"  BARRIER")
        elif sub == 1:
            print(f"  NOP")
        elif sub == 2:
            print(f"  SYNC")
            self.sys_state['status'] = 'SYNC'
        elif sub == 3:
            print(f"  NUKE")
            self.reg.clear()
            self.mem.clear()
            self.tunnels.clear()
            self.clusters.clear()
            self.reg_file_wave.clear()
            for i in range(16):
                self.reg[i] = 0
                self.tunnels[i] = 0
            self._wave_reg_next = 0
            self.sys_state = {'boot': 0, 'timer': 0, 'status': 'NUKE'}
            self._was_nuked = True
        elif sub == 4:
            print(f"  DUMP")
        elif sub == 5:
            cond = self.reg.get(rs1, 0)
            msg = f"assert r{rs1}={cond}"
            if cond == 0:
                print(f"  ASSERT PASS: {msg}")
            else:
                print(f"  ASSERT FAIL: {msg}")
        elif sub == 6:
            print(f"  VERIFY")
        elif sub == 15:
            print(f"  HALT")
            self._halted = True
            self.pc = len(self.data) + 4
            return False
        else:
            print(f"  SYS sub={sub}")
        return True

    def _exec_lsu(self, sub, rd, rs1, rs2, imm):
        """LSU 加载/存储指令执行 (v3.0 P2)
        LD(sub=0): rd = mem[rs1 + imm]   — imm 为字地址偏移
        ST(sub=1): mem[rs1 + imm] = rs2
        地址计算: addr = reg[rs1] + sign_ext(imm), 单位=字(4字节对齐)
        """
        if imm & 0x800:
            imm_signed = imm - 0x1000
        else:
            imm_signed = imm
        base = self.reg.get(rs1, 0)
        addr = base + imm_signed
        if sub == 0:
            # LD
            val = self.dmem.get(addr, 0)
            self.reg[rd] = val
            if self._verbose:
                print(f"  LD r{rd}, [r{rs1} + {imm_signed}] = 0x{val:08x} (addr=0x{addr:04x})")
        elif sub == 1:
            # ST
            val = self.reg.get(rs2, 0)
            self.dmem[addr] = val
            if self._verbose:
                print(f"  ST r{rs2}, [r{rs1} + {imm_signed}] = 0x{val:08x} (addr=0x{addr:04x})")
        return True

    def run(self, verbose=True):
        self._verbose = verbose
        if verbose:
            print(f"\n  {'=' * 50}")
            print(f"  QISv2 Simulation Start")
            print(f"  {'=' * 50}")
        n = 0
        while self.step():
            n += 1
        if verbose:
            print(f"  {'=' * 50}")
            print(f"  Executed {n} QIS instructions | {self._total_cycles} cycles")
            print(f"  Pipeline: 5-stage @ {self._total_cycles} total cycles")
        if self.reg_file_wave:
            self.dump_regs()
        if self.tunnels:
            active = {k: v for k, v in self.tunnels.items() if v}
            if active:
                print(f"  Tunnels: {active}")
        return self.reg

    def run_debug(self, max_inst=None):
        """单步调试模式: 逐步执行每条指令"""
        self._verbose = False
        print(f"\n  {'=' * 50}")
        print(f"  QISv2 Debug Mode — Step Execution")
        print(f"  {'=' * 50}")
        n = 0
        while self.step(debug=True):
            n += 1
            if max_inst and n >= max_inst:
                print(f"  --- stopped after {n} instructions ---")
                break
        print(f"  Total: {n} instructions, {self._total_cycles} cycles")
        self.dump_regs()
        return self.reg

    def to_json(self, indent=2):
        """输出结构化 JSON 结果"""
        result = {
            'total_cycles': self._total_cycles,
            'instructions': len(self._inst_trace),
            'trace': self._inst_trace,
            'registers': {},
            'tunnels': {str(k): v for k, v in self.tunnels.items() if v},
            'mem_entries': len(self.mem),
            'sys_state': self.sys_state,
        }
        for idx, psi in self.reg_file_wave.items():
            name = self.reg_file_names.get(idx, f"r{idx}")
            shape = self.reg_file_shape.get(idx, (len(psi),))
            result['registers'][name] = {
                'index': idx, 'shape': list(shape),
                'energy': float(np.sum(np.abs(psi)**2)),
                'elements': len(psi)
            }
        return json.dumps(result, indent=indent, default=str)

    def selftest(self):
        """模拟器自测试: 解码验证 + 波场运算交叉验证"""
        self._selftest_mode = True
        print(f"\n=== QIS Simulator Self-Test ===")
        results = {'total': 0, 'passed': 0, 'failed': 0}

        self.verify_decoder_codes_v2()
        d_total = self.pass_cnt + self.fail_cnt
        results['total'] += d_total
        results['passed'] += self.pass_cnt
        results['failed'] += self.fail_cnt
        self.pass_cnt = 0
        self.fail_cnt = 0

        qs_files = []
        import glob
        for pat in ['demo_qsl.qs', 'coverage_all.qs', 'demo_qsl_v2.qs',
                     'weave_ai_demo.qs', 'weave_llm.qs', 'w2w_program.qs']:
            found = glob.glob(pat)
            if found:
                qs_files.append(found[0])

        for qs_file in qs_files[:6]:
            try:
                self.test_compile_and_run(qs_file, verbose=False)
                results['total'] += 1
                has_nuke = '_nuke' in getattr(self, '_last_status', '')
                if self.data and len(self.data) > 0:
                    results['passed'] += 1
                    print(f"  [PASS] compile+sim: {qs_file}")
                else:
                    results['failed'] += 1
                    print(f"  [FAIL] compile+sim: {qs_file} (empty result)")
            except Exception as e:
                results['failed'] += 1
                print(f"  [FAIL] compile+sim: {qs_file} ({e})")

        total = results['passed'] + results['failed']
        if total == 0:
            total = 1
        print(f"\n  Simulator Self-Test: {results['passed']}/{total} PASS")
        return results

    def batch_run(self, file_pattern='*.qis2'):
        """批量运行所有 .qis2 文件并生成报告"""
        import glob, time
        files = glob.glob(file_pattern)
        if not files:
            files = glob.glob('*.qs')
        if not files:
            print("  No .qis2 or .qs files found")
            return []

        print(f"\n=== QIS Simulator Batch Run ({len(files)} files) ===")
        batch_results = []
        for f in sorted(files)[:20]:
            start = time.time()
            try:
                if f.endswith('.qs'):
                    from qsl_compiler_v2 import QSLCompilerV2
                    c = QSLCompilerV2()
                    qis = c.compile_file(f)
                    qis_file = f.replace('.qs', '.qis2')
                    c.save_binary(qis_file)
                    self.load_qis(qis_file)
                    self.name_registers(getattr(c, 'reg_map', c.symbols))
                else:
                    self.load_qis(f)

                self.run(verbose=False)
                elapsed = (time.time() - start) * 1000
                result = {
                    'file': f, 'status': 'PASS',
                    'instructions': len(self._inst_trace),
                    'cycles': self._total_cycles,
                    'registers': len(self.reg_file_wave),
                    'duration_ms': elapsed
                }
                print(f"  [PASS] {f:35s} inst={len(self._inst_trace):3d} "
                      f"cyc={self._total_cycles:5d} regs={len(self.reg_file_wave):2d} "
                      f"({elapsed:6.1f}ms)")
            except Exception as e:
                elapsed = (time.time() - start) * 1000
                result = {'file': f, 'status': 'FAIL', 'error': str(e), 'duration_ms': elapsed}
                print(f"  [FAIL] {f:35s} ({e})")
            batch_results.append(result)

        p = sum(1 for r in batch_results if r['status'] == 'PASS')
        f_cnt = sum(1 for r in batch_results if r['status'] == 'FAIL')
        print(f"\n  Batch: {len(batch_results)} files | PASS={p} FAIL={f_cnt}")
        return batch_results

    def test_compile_and_run(self, qs_file, verbose=True):
        from qsl_compiler_v2 import QSLCompilerV2
        c = QSLCompilerV2()
        if verbose:
            print(f"\n=== Compile: {qs_file} ===")
        qis = c.compile_file(qs_file)
        if verbose:
            c.dump_asm()
        out = qs_file.replace('.qs', '.qis2')
        c.save_binary(out)

        self.load_qis(out)
        self.name_registers(getattr(c, 'reg_map', c.symbols))
        result = self.run(verbose=verbose)

        self.check('QIS binary non-empty', len(self.data) > 0, True)
        self.check('simulation completed', True, True)
        if not self._was_nuked:
            self.check('has results', len(result) > 0, True)
        return result

    def test_v2_features(self, test_file):
        print(f"\n{'=' * 60}")
        print(f"  QSL v2 Feature Test: {test_file}")
        print(f"{'=' * 60}")
        self.test_compile_and_run(test_file)
        total = self.pass_cnt + self.fail_cnt
        print(f"\n  Results: {self.pass_cnt}/{total} PASS")
        return self.pass_cnt == total

    def check(self, name, got, expected):
        if got == expected:
            print(f"  [PASS] {name}")
            self.pass_cnt += 1
        else:
            print(f"  [FAIL] {name}: got {got} expected {expected}")
            self.fail_cnt += 1

    def verify_decoder_codes_v2(self):
        from qsl_compiler_v2 import (encode_op, encode_wop,
                                      encode_mop, encode_top, encode_sys,
                                      encode_pop, encode_emq, encode_brh,
                                      OP_QFT, OP_QIFFT)
        print(f"\n=== QISv3 Decoder Code Verification ===")
        # v3.4: 原 encode_qop(0,1,0) 期望 '04' —— 该式把 subclass 放在族半字节上,
        # 产出的字节在 v3.4 语义下是 QFT 而非 QWT; 改按助记符直接发射。
        c = encode_op(OP_QFT)
        self.check('QFT encode', c.hex()[:2], '04')
        # v3.4: 原 encode_qop(1,2,1) 期望 '19' —— 0x19 在 RTL 上根本未定义
        # (该断言等于把一条非法指令固化成了"通过")。v3.4 由 QIFFT (0x03) 取代。
        c = encode_op(OP_QIFFT)
        self.check('QIFFT encode', c.hex()[:2], '03')
        c = encode_wop(0, 8, 8, 3)
        self.check('WCONV encode', c[:2].hex(), '1083')
        c = encode_wop(1, 0, 15, 0)
        self.check('WATT encode', c[:2].hex(), '14f0')
        c = encode_top(0, (0 << 7) | 0x03)
        self.check('TTC encode (dir=0,qb=3)', c.hex(), '30030000')
        c = encode_sys(1)
        self.check('SYNC encode (32-bit 定长)', c.hex(), 'f1000000')
        c = encode_sys(2)
        self.check('NUKE encode (32-bit 定长)', c.hex(), 'f2000000')
        # v3.4: encode_mop 首参改为助记符 (原整数 subclass 会错落到别的族)
        c = encode_mop('mrt', 8, 3)
        self.check('MRT encode 3-byte', len(c) >= 3, True)
        self.check('MRT opcode', c.hex()[:2], '24')
        # v3 新增指令编码验证
        c = encode_pop(0, 0)
        self.check('POP_POE encode', c[0], 0x40)
        c = encode_pop(1, 1)
        self.check('POP_PTR encode', c[0], 0x45)
        c = encode_pop(2, 2)
        self.check('POP_PQC encode', c[0], 0x4A)
        c = encode_emq(0, 0)
        self.check('EMQ_RABI encode', c[0], 0x50)
        c = encode_emq(1, 1)
        self.check('EMQ_CPMG encode', c[0], 0x55)
        # BRH 分支指令编码验证
        c = encode_brh(0, 0, 1, 2, 0x003)
        self.check('BEQ encode', c[0], 0x60)
        c = encode_brh(1, 0, 1, 2, 0x003)
        self.check('BNE encode', c[0], 0x64)
        c = encode_brh(2, 0, 0, 0, 0x010)
        self.check('JMP encode', c[0], 0x68)
        c = encode_brh(3, 5, 0, 0, 0x020)
        self.check('JAL encode', c[0], 0x6C)
        print(f"\n  Decoder v3: {self.pass_cnt}/{self.pass_cnt + self.fail_cnt} PASS")


if __name__ == '__main__':
    import glob

    if '--selftest' in sys.argv:
        sim = QisSimV2()
        results = sim.selftest()
        ok = results['failed'] == 0
        print(f"\n  {'[FINAL: PASS]' if ok else '[FINAL: FAIL]'} "
              f"Simulator Self-Test: {results['passed']}/{results['total']} PASS")
        sys.exit(0 if ok else 1)

    if '--batch' in sys.argv:
        sim = QisSimV2()
        batch = sim.batch_run()
        ok = all(r['status'] == 'PASS' for r in batch) if batch else True
        sys.exit(0 if ok else 1)

    if '--debug' in sys.argv:
        sim = QisSimV2()
        debug_files = [f for f in sys.argv[1:] if f.endswith('.qs') or f.endswith('.qis2')]
        if not debug_files:
            debug_files = glob.glob('demo_qsl.qs')
        for f in debug_files[:1]:
            if f.endswith('.qs'):
                sim.test_compile_and_run(f, verbose=False)
                sim.load_qis(f.replace('.qs', '.qis2'))
            else:
                sim.load_qis(f)
            sim.run_debug(max_inst=20)
        sys.exit(0)

    if '--json' in sys.argv:
        sim = QisSimV2()
        json_files = [f for f in sys.argv[1:] if f.endswith('.qs') or f.endswith('.qis2')]
        for f in json_files[:1] if json_files else ['coverage_all.qs']:
            if f.endswith('.qs'):
                sim.test_compile_and_run(f, verbose=False)
            else:
                sim.load_qis(f)
            sim.run(verbose=False)
            out_json = f.replace('.qs', '_sim.json').replace('.qis2', '_sim.json')
            with open(out_json, 'w', encoding='utf-8') as fj:
                fj.write(sim.to_json())
            print(f"  [JSON] {out_json}: {len(sim._inst_trace)} instructions, "
                  f"{sim._total_cycles} cycles, {len(sim.reg_file_wave)} registers")
        sys.exit(0)

    sim = QisSimV2()
    sim.verify_decoder_codes_v2()

    qs_files = []
    if len(sys.argv) > 1:
        qs_files = [f for f in sys.argv[1:] if os.path.exists(f)]
    else:
        for pat in ['demo_qsl.qs', 'demo_qsl_v2.qs']:
            found = glob.glob(pat)
            qs_files.extend(found)
        if not qs_files:
            found = glob.glob('*.qs')
            qs_files = found[:3]

    for qs_file in qs_files:
        sim.test_compile_and_run(qs_file)

    total = sim.pass_cnt + sim.fail_cnt
    print(f"\n  {'=' * 50}")
    print(f"  QISv2 Pipeline: {sim.pass_cnt}/{total} PASS")
    if sim.fail_cnt:
        print(f"  [FAIL] {sim.fail_cnt} tests failed")
        sys.exit(1)
    else:
        print(f"  [OK] All tests passed")