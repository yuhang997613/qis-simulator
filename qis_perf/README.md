# qis_perf — QIS 指令集性能分析器

> 周期精确 · 流水线感知 · 多基线对比 · 智能优化建议

**v0.1.0** — 2026-06-21 首发, 基于 `qis_debugger.py` 周期精确仿真器

---

## 一、价值定位

`qis_perf` 是 **QIS 指令集** (QIS-1) 标准化提案的**必备工具**:
1. **编译器反馈** — 优化 Pass 需要量化"优化前后"性能
2. **架构研究** — IPC / 停顿 / 热点分析支持架构决策
3. **CI 集成** — JSON 报告可接入自动化测试
4. **教学演示** — 直观展示指令集运行特性

---

## 二、快速上手

### 命令行

```bash
# 基础报告 (Markdown, stdout)
python -m qis_perf test_hello_wave.qis2

# Top 5 热点 + 与 RISC-V 基线对比
python -m qis_perf test_hello_wave.qis2 --top 5 --baseline riscv

# 全基线对比 + 均衡性 + 优化建议
python -m qis_perf test_hello_wave.qis2 --baseline-all --unbalance --recommend

# JSON 报告输出到文件
python -m qis_perf test_hello_wave.qis2 --format json -o report.json

# 跑内建测试
python -m qis_perf --test
```

### Python API

```python
from qis_perf import QISPerfAnalyzer
from qis_perf.report import render_markdown
from qis_perf.baseline import compare_baseline, BaselineKind

analyzer = QISPerfAnalyzer("test_hello_wave.qis2")
result = analyzer.run(max_cycles=1000)

print(result.summary_line())
# [test_hello_wave.qis2] inst=5 cycles=9 IPC=0.556 stall=0 barriers=0

# 渲染报告
md = render_markdown(result, top_n=5)

# 基线对比
bl = compare_baseline(result, BaselineKind.RISCV)
print(bl.summary())
# [riscv] actual=0.556 baseline=0.500 → 1.11x faster
```

### 综合 Demo

```bash
python qis_perf_demo.py
# 自动扫描所有 .qis2 文件, 给出综合对比
```

---

## 三、报告字段说明

### 3.1 头部指标

| 字段 | 含义 |
|---|---|
| `指令数` | 加载的 QIS 指令总数 |
| `总周期` | 实际执行周期 (含空闲检测, 排除流水线排空) |
| `完成指令` | 已 retire 的指令数 |
| `IPC` | Instructions Per Cycle (理想 = 1.0) |
| `停顿周期` | 流水线气泡 (RAW/WAW 等) |
| `屏障` | BARRIER 指令触发次数 |
| `仿真时间` | Python 仿真耗时 (毫秒) |

### 3.2 指令族 (QOP/WOP/MOP/TOP/SYS)

| 族 | 包含指令 |
|---|---|
| **QOP** (Quantum Operation) | QQ, QFT, QWT, QENT |
| **WOP** (Wave-field Operation) | WCONV, WATT, WPOOL, WNORM |
| **MOP** (MoE Operation) | MSP, MRT, MAC, MMA |
| **TOP** (Tunneling Operation) | TTC, QTM, QTUNN |
| **SYS** (System) | BARRIER, NOP, HLT |

### 3.3 热点指令

按**累计延迟**降序排列, 适合定位优化目标。

### 3.4 基线对比

| 基线 | 参考 IPC | 适用场景 |
|---|---|---|
| `riscv` | 0.5 | 通用 CPU 对比 |
| `gpu` | 0.7 | GPU SM 对比 |
| `ideal` | 1.0 | 理论上限 |

**判定规则**: actual < baseline → REGRESSION

---

## 四、智能警告触发条件

| 警告 | 触发阈值 |
|---|---|
| IPC 偏低 | IPC < 0.3 |
| 总周期较高 | cycles > 50000 |
| MOP 占比过高 | MOP % > 50 |
| TOP 占比过高 | TOP % > 30 |

---

## 五、关键技术决策

### 5.1 空闲检测 (修复 qis_debugger)

`qis_debugger.QISSimulator.step()` 在没有 HLT 指令时会持续返回 True, 导致仿真永远不停止。

**修复**: 在 `QISPerfAnalyzer._run_with_idle_detection` 中:
- 每周期检查 `pipe_fetch/decode/execute/wb` 是否全空
- 且 `PC >= len(insts)` (无更多指令可取)
- 满足条件立即停止, 返回当前 cycle

### 5.2 占比分母修正

指令族 `pct_of_total` 起初用 `total_cycles` (时钟周期) 作分母, 但流水线并行下, 累计延迟可能 > 时钟周期, 导致占比 > 100%。

**修复**: 改用 `sum(all_family.total_cycles)` (总指令延迟) 作分母, 占比自动归一化到 100%。

### 5.3 不修改 qis_debugger.py

为了**零侵入**地修复空闲问题, 在 `QISPerfAnalyzer` 内部做检测, 而非修改 `qis_debugger.py`。这样:
- 现有 `qis_debugger` 用户不受影响
- 未来若 `qis_debugger` 修复了该 bug, `qis_perf` 仍然兼容 (检测条件退化为永不触发)

---

## 六、API 一览

### `QISPerfAnalyzer`

```python
class QISPerfAnalyzer:
    def __init__(self, qis_path: str): ...
    def run(self, max_cycles: int = 100000) -> PerfResult: ...
```

### `PerfResult` 字段

```python
source_file: str
total_instructions: int
total_cycles: int
inst_retired: int
ipc: float
stall_cycles: int
barrier_count: int
bubble_count: int
sim_time_ms: float
family_stats: Dict[str, FamilyStats]
hotspots: List[Hotspot]
warnings: List[str]
```

### 函数

| 函数 | 作用 |
|---|---|
| `render_markdown(result, top_n=10)` | 渲染 Markdown 报告 |
| `render_json(result)` | 渲染 JSON 报告 |
| `write_report(result, path, fmt)` | 写入文件 |
| `compare_baseline(result, kind)` | 单基线对比 |
| `compare_all(result)` | 全基线对比 |
| `diagnose_unbalance(result)` | 指令族均衡性 |
| `recommend(result)` | 优化建议 |

---

## 七、运行测试

```bash
python -m pytest tests_qis_perf/ -v
# 29 passed
```

测试覆盖:
- 9 个测试类
- 29 个用例
- 数据类、加载、仿真、报告、基线、均衡性、建议、CLI、错误处理

---

## 八、未来路线

- [ ] 支持真实 RTL 仿真 (Verilator 集成)
- [ ] 指令级 trace 导出 (Chrome trace 格式)
- [ ] 火焰图生成 (需 flamegraph 工具链)
- [ ] 与 MLCommons 基准集成
- [ ] Web UI 仪表板 (FastAPI + Vue)

---

## 九、致谢

- `qis_debugger.py` — 周期精确仿真器
- `qis_sim.py` 系列 — 早期仿真器
- `qis_patches.py` — 二进制补丁工具
- `qsl_compiler.py` — QSL 汇编器
