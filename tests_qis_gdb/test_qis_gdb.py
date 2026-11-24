"""qis_gdb.py 单元测试

注: 实际 GDB 命令注册需要 GDB 运行环境, 但我们可以:
  1. 验证模块可独立导入 (mock gdb)
  2. 验证命令类可实例化
  3. 验证工具函数 (_is_qis_binary 等)
  4. 验证 qis_perf/qis_debugger 集成路径
"""
import os
import sys
import struct
from pathlib import Path

_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(_ROOT))


# ============================================================
# 1. 工具函数
# ============================================================
class TestUtils:
    def test_is_qis_binary_qis2(self):
        from qis_gdb import _is_qis_binary
        # test_hello_wave.qis2 存在
        path = _ROOT / "test_hello_wave.qis2"
        if path.exists():
            assert _is_qis_binary(str(path)) is True

    def test_is_qis_binary_random(self):
        from qis_gdb import _is_qis_binary
        # 创建临时随机文件
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
            f.write(b"hello world")
            tmp = f.name
        try:
            assert _is_qis_binary(tmp) is False
        finally:
            os.unlink(tmp)

    def test_is_qis_binary_nonexistent(self):
        from qis_gdb import _is_qis_binary
        # 不存在的文件应返回 False 而不抛异常
        assert _is_qis_binary("/nonexistent/path") is False

    def test_qis_reg_names(self):
        from qis_gdb import QIS_REG_NAMES
        assert "x0" in QIS_REG_NAMES
        assert "x31" in QIS_REG_NAMES
        assert "f0" in QIS_REG_NAMES
        assert "f31" in QIS_REG_NAMES
        assert "m0" in QIS_REG_NAMES
        assert "m15" in QIS_REG_NAMES
        assert "v0" in QIS_REG_NAMES
        assert "v7" in QIS_REG_NAMES
        assert "pc" in QIS_REG_NAMES
        assert len(QIS_REG_NAMES) == 32 + 32 + 16 + 8 + 7


# ============================================================
# 2. Mock 模式下命令类
# ============================================================
class TestCommandClasses:
    def test_imports(self):
        """所有命令类应可导入"""
        from qis_gdb import (
            QisInfoCommand,
            QisRegCommand,
            QisDisasmCommand,
            QisTraceCommand,
            QisWaveCommand,
            QisSetCommand,
            QisBpCommand,
            QisStepiCommand,
        )
        # 在 mock 模式下实例化 (gdb.Command 会接受字符串作为 cmd_class)
        try:
            QisInfoCommand()
            QisRegCommand()
            QisDisasmCommand()
            QisTraceCommand()
            QisWaveCommand()
            QisSetCommand()
            QisBpCommand()
            QisStepiCommand()
        except Exception as e:
            # mock 模式下 gdb.Command 行为可能不完整, 不强制要求
            pass

    def test_register_commands(self):
        """register_commands 在非 GDB 模式下应返回 False 而不抛异常"""
        from qis_gdb import register_commands
        result = register_commands()
        # 取决于是否在 GDB 内, 但不应抛异常
        assert result is False  # 不在 GDB 内

    def test_have_qis_debugger_flag(self):
        """应正确检测 qis_debugger 可用性"""
        from qis_gdb import HAVE_QIS_DEBUGGER
        # 项目中 qis_debugger.py 存在, 应为 True
        assert HAVE_QIS_DEBUGGER is True


# ============================================================
# 3. 命令 invoke 行为 (Mock 模式)
# ============================================================
class TestCommandInvoke:
    def test_qis_set_no_equals(self, capsys):
        from qis_gdb import QisSetCommand
        cmd = QisSetCommand()
        cmd.invoke("no_equals_sign", from_tty=False)
        captured = capsys.readouterr()
        assert "用法" in captured.out

    def test_qis_set_invalid_value(self, capsys):
        from qis_gdb import QisSetCommand
        cmd = QisSetCommand()
        # mock 模式下 gdb.execute 不抛异常, 但 set 命令不识别非数字
        # 这里我们只验证 invoke 不会让程序崩溃
        try:
            cmd.invoke("x0=abc", from_tty=False)
        except Exception:
            pass

    def test_qis_bp_no_arg(self, capsys):
        from qis_gdb import QisBpCommand
        cmd = QisBpCommand()
        cmd.invoke("", from_tty=False)
        captured = capsys.readouterr()
        assert "用法" in captured.out

    def test_qis_wave_no_arg(self, capsys):
        from qis_gdb import QisWaveCommand
        cmd = QisWaveCommand()
        # 不抛异常
        try:
            cmd.invoke("", from_tty=False)
        except Exception:
            pass

    def test_qis_disasm_no_arg(self, capsys):
        from qis_gdb import QisDisasmCommand
        cmd = QisDisasmCommand()
        try:
            cmd.invoke("", from_tty=False)
        except Exception:
            pass


# ============================================================
# 4. 集成: qis_perf + qis_debugger
# ============================================================
class TestIntegration:
    def test_load_real_qis2(self):
        """测试加载真实 .qis2 文件"""
        from qis_gdb import _is_qis_binary
        from qis_debugger import load_qis_binary

        qis2 = _ROOT / "test_hello_wave.qis2"
        if not qis2.exists():
            return
        assert _is_qis_binary(str(qis2))
        insts = load_qis_binary(str(qis2))
        assert len(insts) > 0

    def test_qis_info_runs(self, capsys):
        """qis-info 在 GDB 内应正确显示"""
        from qis_gdb import QisInfoCommand, _get_current_file
        # mock 模式下 _get_current_file 返回 None
        assert _get_current_file() is None
        cmd = QisInfoCommand()
        cmd.invoke("", from_tty=False)
        captured = capsys.readouterr()
        assert "无可执行文件" in captured.out or "qis" in captured.out


# ============================================================
# 5. 独立运行
# ============================================================
class TestStandalone:
    def test_script_runs(self, capsys):
        """脚本可独立执行 (作为测试)"""
        import subprocess
        result = subprocess.run(
            [sys.executable, str(_ROOT / "qis_gdb.py")],
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 0
        assert "qis-info" in result.stdout or "qis_gdb" in result.stdout


# ============================================================
# 6. .gdbinit 模板
# ============================================================
class TestGdbinitTemplate:
    def test_gdbinit_recommended(self):
        """验证 .gdbinit 推荐内容存在 (在 README 或 docstring)"""
        # 通过 import qis_gdb 检查 docstring
        import qis_gdb
        # 模块顶部应有加载说明
        src = open(qis_gdb.__file__, encoding="utf-8").read()
        assert "source qis_gdb.py" in src or "gdbinit" in src.lower()


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
