"""
qis_gdb.py — GDB 调试插件 (QIS 指令集)

加载方式 (在 GDB 内):
  (gdb) source qis_gdb.py

或 .gdbinit 自动加载:
  echo "source /path/to/qis_gdb.py" >> ~/.gdbinit

提供命令:
  qis-info            显示 QIS 二进制信息
  qis-reg             显示寄存器 (f0-f31, m0-m15, v0-v7)
  qis-disasm [addr]   反汇编当前/指定地址
  qis-stepi           单步 (1 条 QIS 指令)
  qis-trace [n]       显示最近 n 条指令的 trace
  qis-wave [reg]      显示波场寄存器的复数分量
  qis-set REG=VAL     设置寄存器
  qis-bp ADDR         设置 QIS 地址断点
  qis-bw REG VAL      设置 watchpoint (寄存器值变化时停)

设计: 兼容 GDB 7.0+ (Python 集成)
"""
from __future__ import annotations
import os
import sys
import struct
from typing import List, Optional, Dict, Any, Tuple

# 让脚本既能 GDB 内又能独立 Python 跑
try:
    import gdb  # type: ignore
    IN_GDB = True
except ImportError:
    IN_GDB = False
    # 提供 mock 让单元测试可独立运行
    class _MockGdb:
        class Command:
            def __init__(self, name, cmd_class):
                self.name = name
                self.cmd_class = cmd_class
        COMMAND_USER = "user"
        class Value:
            def __init__(self, val): self.val = val
            def cast(self, t): return self
            def __int__(self): return int(self.val)
        def execute(self, cmd, from_tty=False): pass
        def parse_and_eval(self, s): return _MockGdb.Value(0)
        def selected_inferior(self):
            class _Inf:
                def read_memory(self, addr, length):
                    return b"\x00" * length
            return _Inf()
    gdb = _MockGdb()


# ────────────────────────────────────────────────────────────
# 复用现有 QIS 解码器
# ────────────────────────────────────────────────────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# qis_gdb.py 就在项目根, _THIS_DIR == _ROOT
_ROOT = _THIS_DIR
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:
    from qis_debugger import (
        QISOpCode,
        QISInstruction,
        QISSimulator,
        decode_qis_word,
        load_qis_binary,
    )
    HAVE_QIS_DEBUGGER = True
except ImportError:
    HAVE_QIS_DEBUGGER = False


# ────────────────────────────────────────────────────────────
# 工具函数
# ────────────────────────────────────────────────────────────
def _is_qis_binary(path: str) -> bool:
    """检测文件是否为 QIS 二进制"""
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
        return magic in (b"QIS1", b"QIS2")
    except Exception:
        return False


def _get_current_file() -> Optional[str]:
    """获取 GDB 当前 inferior 的可执行文件路径"""
    if not IN_GDB:
        return None
    try:
        inf = gdb.selected_inferior()
        if inf is None:
            return None
        return inf.progspace.filename
    except Exception:
        return None


def _read_memory(addr: int, length: int) -> bytes:
    """从 GDB 读 length 字节"""
    if IN_GDB:
        try:
            inf = gdb.selected_inferior()
            return bytes(inf.read_memory(addr, length))
        except Exception:
            return b"\x00" * length
    else:
        return b"\x00" * length


# ────────────────────────────────────────────────────────────
# 寄存器定义
# ────────────────────────────────────────────────────────────
# 与 qis_debugger 兼容
QIS_REG_NAMES = (
    [f"x{i}" for i in range(32)]        # 32 标量
    + [f"f{i}" for i in range(32)]       # 32 复数 (psi)
    + [f"m{i}" for i in range(16)]       # 16 矩阵
    + [f"v{i}" for i in range(8)]        # 8 向量
    + ["pc", "state", "acc", "barrier_cnt", "status", "entropy_s", "psi_s"]
)


# ────────────────────────────────────────────────────────────
# GDB 命令实现
# ────────────────────────────────────────────────────────────
class QisInfoCommand(gdb.Command):
    """显示 QIS 二进制信息"""
    def __init__(self):
        super().__init__("qis-info", gdb.COMMAND_USER)

    def invoke(self, arg, from_tty):
        path = _get_current_file()
        if not path:
            print("[qis] 无可执行文件 (请先 file <prog>)")
            return
        if not _is_qis_binary(path):
            print(f"[qis] {path} 不是 QIS 二进制")
            return

        if not HAVE_QIS_DEBUGGER:
            print("[qis] qis_debugger 不可用, 跳过详细信息")
            return

        try:
            insts = load_qis_binary(path)
        except Exception as e:
            print(f"[qis] 加载失败: {e}")
            return

        # 统计
        family_count = {"QOP": 0, "WOP": 0, "MOP": 0, "TOP": 0, "SYS": 0, "UNK": 0}
        for inst in insts:
            f = QISOpCode.family(inst.op)
            family_count[f] = family_count.get(f, 0) + 1

        print("=" * 50)
        print(f"QIS 二进制信息")
        print("=" * 50)
        print(f"文件: {path}")
        print(f"指令数: {len(insts)}")
        print(f"指令族分布:")
        for f, c in family_count.items():
            if c > 0:
                print(f"  {f}: {c} ({100*c/len(insts):.1f}%)")
        print()
        # 前 10 条
        print("前 10 条指令:")
        for i, inst in enumerate(insts[:10]):
            print(f"  [{i:3d}] 0x{inst.addr:04X}: {inst.disasm()}")
        if len(insts) > 10:
            print(f"  ... ({len(insts) - 10} more)")
        print("=" * 50)


class QisRegCommand(gdb.Command):
    """显示 QIS 寄存器"""
    def __init__(self):
        super().__init__("qis-reg", gdb.COMMAND_USER)

    def invoke(self, arg, from_tty):
        arg = arg.strip()
        if arg:
            # 显示特定寄存器
            try:
                val = int(gdb.parse_and_eval(f"${arg}"))
                print(f"  ${arg} = 0x{val & 0xFFFFFFFFFFFFFFFF:016X} ({val})")
            except Exception as e:
                print(f"[qis] 无法读取 ${arg}: {e}")
        else:
            # 显示所有
            print("=" * 50)
            print("QIS 寄存器 (GPR + 复数 + 矩阵 + 向量)")
            print("=" * 50)
            try:
                for grp_name, grp in [
                    ("GPR (x0-x31)", [f"x{i}" for i in range(32)]),
                    ("PSI (f0-f31)", [f"f{i}" for i in range(32)]),
                    ("Matrix (m0-m15)", [f"m{i}" for i in range(16)]),
                    ("Vector (v0-v7)", [f"v{i}" for i in range(8)]),
                ]:
                    print(f"\n{grp_name}:")
                    for r in grp[:8]:  # 每组显示前 8 个
                        try:
                            val = int(gdb.parse_and_eval(f"${r}"))
                            print(f"  {r:5s} = 0x{val:016X}", end="")
                        except Exception:
                            print(f"  {r:5s} = <undef>", end="")
                        if grp.index(r) == 7:
                            print()
            except Exception as e:
                print(f"[qis] {e}")


class QisDisasmCommand(gdb.Command):
    """QIS 反汇编"""
    def __init__(self):
        super().__init__("qis-disasm", gdb.COMMAND_USER)

    def invoke(self, arg, from_tty):
        if not HAVE_QIS_DEBUGGER:
            print("[qis] qis_debugger 不可用")
            return

        path = _get_current_file()
        if not path or not _is_qis_binary(path):
            print(f"[qis] {path or '当前文件'} 不是 QIS 二进制")
            return

        try:
            insts = load_qis_binary(path)
        except Exception as e:
            print(f"[qis] 加载失败: {e}")
            return

        # 起始地址
        start = 0
        count = 10
        parts = arg.split() if arg.strip() else []
        if parts:
            try:
                start = int(parts[0], 0)
            except ValueError:
                print(f"[qis] 非法地址: {parts[0]}")
                return
        if len(parts) > 1:
            try:
                count = int(parts[1])
            except ValueError:
                pass

        # 找到起始索引
        idx = 0
        for i, inst in enumerate(insts):
            if inst.addr >= start:
                idx = i
                break

        print("=" * 50)
        print(f"反汇编 @ 0x{start:04X} ({count} 条):")
        print("=" * 50)
        for inst in insts[idx:idx + count]:
            print(f"  0x{inst.addr:04X}: {inst.disasm():<40s}  ; {QISOpCode.family(inst.op)}")


class QisTraceCommand(gdb.Command):
    """显示最近 n 条指令的执行 trace"""
    def __init__(self):
        super().__init__("qis-trace", gdb.COMMAND_USER)

    def invoke(self, arg, from_tty):
        n = 20
        if arg.strip():
            try:
                n = int(arg)
            except ValueError:
                print(f"[qis] 非法参数: {arg}")
                return

        # 用 qis_perf 跟踪
        try:
            from qis_perf import QISPerfAnalyzer
            from qis_perf.report import render_markdown
        except ImportError:
            print("[qis] qis_perf 不可用, 请先安装")
            return

        path = _get_current_file()
        if not path or not _is_qis_binary(path):
            print(f"[qis] {path or '当前文件'} 不是 QIS 二进制")
            return

        result = QISPerfAnalyzer(path).run(max_cycles=1000)
        print(render_markdown(result, top_n=n))


class QisWaveCommand(gdb.Command):
    """显示波场寄存器的复数分量"""
    def __init__(self):
        super().__init__("qis-wave", gdb.COMMAND_USER)

    def invoke(self, arg, from_tty):
        arg = arg.strip()
        regs = [f"f{i}" for i in range(32)]
        if arg:
            regs = [arg]

        print("=" * 50)
        print("QIS 波场寄存器 (复数: 实部 + 虚部)")
        print("=" * 50)
        for r in regs:
            try:
                val = int(gdb.parse_and_eval(f"${r}"))
                # 64-bit 拆为两个 32-bit: 低 32 = 实, 高 32 = 虚
                re = val & 0xFFFFFFFF
                if re >= 0x80000000:
                    re -= 0x100000000
                im = (val >> 32) & 0xFFFFFFFF
                if im >= 0x80000000:
                    im -= 0x100000000

                # 解释为 f32
                import struct as _s
                re_f = _s.unpack('f', _s.pack('i', re))[0]
                im_f = _s.unpack('f', _s.pack('i', im))[0]
                mag = (re_f ** 2 + im_f ** 2) ** 0.5
                print(f"  {r:5s} = {re_f:+10.4f} + {im_f:+10.4f}j  |ψ|={mag:.4f}")
            except Exception as e:
                print(f"  {r:5s} = <error: {e}>")


class QisSetCommand(gdb.Command):
    """设置 QIS 寄存器"""
    def __init__(self):
        super().__init__("qis-set", gdb.COMMAND_USER)

    def invoke(self, arg, from_tty):
        if "=" not in arg:
            print("[qis] 用法: qis-set REG=VAL")
            return
        reg, val = arg.split("=", 1)
        reg = reg.strip()
        try:
            v = int(val.strip(), 0)
        except ValueError:
            print(f"[qis] 非法值: {val}")
            return
        try:
            gdb.execute(f"set ${reg} = {v}")
            print(f"[qis] ${reg} = {v} (0x{v:x})")
        except Exception as e:
            print(f"[qis] 设置失败: {e}")


class QisBpCommand(gdb.Command):
    """QIS 地址断点"""
    def __init__(self):
        super().__init__("qis-bp", gdb.COMMAND_USER)

    def invoke(self, arg, from_tty):
        arg = arg.strip()
        if not arg:
            print("[qis] 用法: qis-bp ADDR")
            return
        try:
            addr = int(arg, 0)
            gdb.execute(f"break *{addr}")
            print(f"[qis] 断点已设: 0x{addr:04X}")
        except Exception as e:
            print(f"[qis] 失败: {e}")


class QisStepiCommand(gdb.Command):
    """QIS 单步 (1 指令)"""
    def __init__(self):
        super().__init__("qis-stepi", gdb.COMMAND_USER)

    def invoke(self, arg, from_tty):
        # 简单包装 stepi
        gdb.execute("stepi")
        # 紧接着反汇编当前指令
        gdb.execute("qis-disasm $pc 1")


# ────────────────────────────────────────────────────────────
# 注册所有命令
# ────────────────────────────────────────────────────────────
def register_commands():
    if not IN_GDB:
        print("[qis_gdb] 不在 GDB 内, 跳过命令注册 (单元测试可继续)")
        return False
    QisInfoCommand()
    QisRegCommand()
    QisDisasmCommand()
    QisTraceCommand()
    QisWaveCommand()
    QisSetCommand()
    QisBpCommand()
    QisStepiCommand()
    return True


# ────────────────────────────────────────────────────────────
# 自动注册
# ────────────────────────────────────────────────────────────
if IN_GDB:
    register_commands()
    print("[qis_gdb] 已注册 QIS 调试命令: qis-info, qis-reg, qis-disasm, qis-trace, "
          "qis-wave, qis-set, qis-bp, qis-stepi")
else:
    # 独立运行 (单元测试)
    if __name__ == "__main__":
        print("qis_gdb.py - GDB 调试插件")
        print("=" * 50)
        print("这是 GDB Python 扩展, 应通过以下方式加载:")
        print("  (gdb) source qis_gdb.py")
        print("或加入 ~/.gdbinit 自动加载")
        print()
        print("提供命令:")
        print("  qis-info    - 显示 QIS 二进制信息")
        print("  qis-reg     - 显示寄存器")
        print("  qis-disasm  - 反汇编")
        print("  qis-trace   - 执行 trace (通过 qis_perf)")
        print("  qis-wave    - 显示复数波场")
        print("  qis-set     - 设置寄存器")
        print("  qis-bp      - QIS 地址断点")
        print("  qis-stepi   - 单步 + 反汇编")
        print()
        # 演示: 模拟一些操作
        print("=" * 50)
        print("自检 (不依赖 GDB):")
        if HAVE_QIS_DEBUGGER:
            from pathlib import Path
            qis2 = Path(_ROOT) / "test_hello_wave.qis2"
            if qis2.exists():
                insts = load_qis_binary(str(qis2))
                print(f"  [OK] 加载 {qis2.name}: {len(insts)} 指令")
                for inst in insts[:3]:
                    print(f"    0x{inst.addr:04X}: {inst.disasm()}")
            else:
                print(f"  [WARN] 未找到示例文件: {qis2}")
        else:
            print("  [ERR] qis_debugger 不可用")
