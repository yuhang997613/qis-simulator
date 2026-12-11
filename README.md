# QIS Instruction Simulator & Debugger

[![CI](https://github.com/yuhang997613/qis-simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/yuhang997613/qis-simulator/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Cycle-level simulators, a GDB-style debugger, a disassembler and performance
counters for the **QIS** instruction set (quantum / wavefield / MoE / tunnelling
opcodes). Pure Python, no build step, runs from a checkout.

> One repository, one subproject — part of the [open research portfolio](https://github.com/yuhang997613/research-portfolio). Extracted from the WeaveSummer monorepo at
> commit `a68ec4a0ce57ee1e455592095faafa563aa9da41`; every exported file's hash
> is pinned in [PROVENANCE.json](PROVENANCE.json).

**Status at a glance** — `python verify.py` → `PASS`; `python qis_debugger.py
--test` → 4 programs executed; `python -m qis_perf --test` → 6/6 assertions;
`python -m pytest` → 16 passed. The legacy v2 / RTL-model entry points are
**not** green out of the box (they import modules that stayed in the monorepo);
see [Limitations](#limitations) and the audit in [docs/REVIEW.md](docs/REVIEW.md).

---

## What this is

A toolchain around one ISA: three core pieces, three historical engines, and a
provenance self-check.

| Piece | File | What it gives you |
|---|---|---|
| Cycle-accurate debugger | [qis_debugger.py](qis_debugger.py) | 5-stage in-order pipeline, register/wavefield state, breakpoints, trace, VCD export |
| Performance profiler | [qis_perf/](qis_perf/) | IPC, per-family latency share, hotspots, balance entropy, baseline comparison, Markdown/JSON reports |
| GDB front end | [qis_gdb.py](qis_gdb.py) | 8 `qis-*` commands inside a real GDB session, import-safe outside GDB |
| Legacy byte-stream simulator | [qis_sim_v2.py](qis_sim_v2.py) | variable-length decode, NumPy wavefield maths (ψ convolution / attention / pooling) |
| RTL behaviour model | [qis_simulator.py](qis_simulator.py) | 6-stage model mirroring `cru_chip.v`: barrier FSM, tunnel, dewdrop, stream, eMRAM, MoE router, PCU scheduler |
| Batch engine (design) | [qis_sim_v3_optimized.py](qis_sim_v3_optimized.py) | 32-instruction batches, L1/L2 instruction cache, memory pool, benchmark report |
| Audit + architecture | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/REVIEW.md](docs/REVIEW.md), [docs/LAYOUT.md](docs/LAYOUT.md) | how the pieces fit, what is verified, where the bodies are buried |
| Repository self-check | [verify.py](verify.py) | SHA-256 provenance, `py_compile`, README link resolution |

## Why it exists

* **ISA bring-up.** When a new opcode lands in the RTL (`qis_pkg_v3.vh`), a
  Python model answers "what should the registers be after this program?" long
  before a bitstream builds.
* **Compiler feedback.** `qis_perf` turns a program into a per-family latency
  budget and a hotspot list, so a pass can be scored before/after.
* **Debugging without hardware.** Breakpoints, single-cycle stepping, state
  dumps and a VCD you can open in GTKWave next to the RTL waveform.
* **Teaching.** The whole pipeline is 1 064 readable lines: fetch/decode/
  execute/writeback, an opcode table with latencies, and integer stand-ins for
  what the hardware does with complex amplitudes.

## Supported formats

Three encodings currently answer to the `.qis2` name. **Only the first is
implemented by the debugger, the profiler and the GDB plugin.**

### Word container (debugger / profiler / GDB) — the supported one

```
offset  size  field
0       4     magic "QIS2"                      ASCII, case sensitive
4       2     version                           little-endian u16
6       4     n_insts                           little-endian u32
10      4*n   instructions                      little-endian u32 each

word:  op[5:0]  rd[9:6]  rs1[13:10]  rs2[17:14]  imm[31:18]
```

`inst.addr` is the **instruction index**, not a byte offset; `PC` counts
instructions.

| Mnemonic group | Opcodes (as stored) |
|---|---|
| QOP | `QQ 0x00`, `QFT 0x04`, `QWT 0x08`, `QENT 0x0C` |
| WOP | `WCONV 0x10`, `WATT 0x14`, `WPOOL 0x18`, `WNORM 0x1C` |
| MOP | `MSP 0x20`, `MRT 0x24`, `MAC 0x28`, `MMA 0x2C` |
| TOP | `TTC 0x30`, `TTM 0x34`, `TTQ 0x38` |

The enum also declares `POP_*` (`0x40`), `EMQ_*` (`0x50`), `BEQ…JAL` (`0x60`)
and `BARRIER/NOP/HLT` (`0xF0/0xF1/0xFF`), but the six-bit opcode field cannot
carry them: `BARRIER` reads back as `TTC` and `HLT` as `NOP`. **A file can
therefore neither barrier nor halt today.** This is finding F2 in
[docs/REVIEW.md](docs/REVIEW.md); the built-in suite misses it because it
builds instruction objects directly instead of decoding a file.

### Byte-stream container (`qis_sim_v2.py` only)

`QIS1` / `QIS2` / no magic, then a variable-length stream whose family lives in
the high nibble of each first byte (`0x0` QOP, `0x1` WOP, `0x2` MOP, `0x3` TOP,
`0x4` POP, `0x5` EMQ, `0x6` BRH, `0x7` LSU, `0xF` SYS). Sizes are 4 bytes for
most families, 8 for `EWOP`; POP/EMQ actually consume 6 (bug). `QIS1` works
through the loader, but the CLI only accepts `.qs` / `.qis2` file names.

### Bit-slice container (`qis_simulator.py`, nominally `qis_sim_v3_optimized.py`)

Magic stripped, then four 2-bit slices per byte fed to a 21-state decode FSM;
family in the top two bits. v3 additionally demands `QIS1` and cannot be
imported (missing `qsl_compiler`).

Feeding one tool another's container is silent, not diagnosed — see F3 in
[docs/REVIEW.md](docs/REVIEW.md). If you have a file of unknown provenance,
start with `python qis_debugger.py <file> --dump` and check the instruction
count and mnemonics before trusting anything.

## Features

**Simulation**

* 5-stage in-order pipeline (`fetch → decode → execute → writeback`) with a
  fixed 3-cycle drain; one instruction retires per cycle once full.
* 16 × 32-bit GPRs, 16-lane complex wavefield register, 64-bit accumulator,
  status/barrier/entropy special registers.
* Integer stand-ins for `QFT`, `QWT`, `WCONV`, `WATT`, `WPOOL`, `WNORM`,
  `MAC`/`MMA`, `TTC`/`TTM`/`TTQ`, `POP_*`, `EMQ_*`, branches.
* Per-opcode latency table (2–16 cycles) used as the profiler's cost model.

**Debugging**

* Interactive REPL: step (cycle), next (instruction), continue, run, breakpoints
  by instruction index, register and wavefield dumps, trace, statistics.
* Full per-cycle state snapshots; `--dump` for a final register picture.
* VCD export (10 ns/cycle) with GPRs, ψ re/im, PC, pipeline, status, barrier and
  accumulator — openable in GTKWave next to RTL waveforms.

**Profiling (`qis_perf`)**

* IPC / cycles / retired / barriers / wall-clock.
* Instruction-family latency share and average latency.
* Hotspot ranking by accumulated latency.
* Normalised Shannon entropy of the family mix, dominance, optimisation advice.
* Baselines `riscv 0.5`, `gpu 0.7`, `ideal 1.0` IPC with regression verdict.
* Markdown and JSON renderers; idle detection so a program without a usable
  `HLT` still terminates at the drain point instead of the cycle cap.

**GDB integration**

`qis-info`, `qis-reg`, `qis-disasm`, `qis-trace`, `qis-wave`, `qis-set`,
`qis-bp`, `qis-stepi` — safe to import outside GDB (mock `gdb` module), which is
what the unit tests exercise.

## Implementation map

| Path | Role |
|---|---|
| [qis_debugger.py](qis_debugger.py) | opcode table, word decoder, `QISSimulator`, `QISDebugger`, `VCDWriter`, `QISWaveform`, `RTLCrossValidator` |
| [qis_perf/analyzer.py](qis_perf/analyzer.py) | `QISPerfAnalyzer`, `PerfResult`, family stats, hotspots, warnings |
| [qis_perf/report.py](qis_perf/report.py) | Markdown / JSON rendering |
| [qis_perf/baseline.py](qis_perf/baseline.py) | reference IPC comparison |
| [qis_perf/hotspot.py](qis_perf/hotspot.py) | balance entropy, recommendations |
| [qis_perf/\_\_main\_\_.py](qis_perf/__main__.py) | CLI |
| [qis_gdb.py](qis_gdb.py) | GDB command classes, register name table, mock-GDB fallback |
| [qis_sim_v2.py](qis_sim_v2.py) | byte-stream decoder + NumPy wave operators |
| [qis_simulator.py](qis_simulator.py) | 9 RTL-mirroring sub-models + 6-stage driver |
| [qis_sim_v3_optimized.py](qis_sim_v3_optimized.py) | batch executor, instruction cache, memory pool |
| [tests_qis_gdb/test_qis_gdb.py](tests_qis_gdb/test_qis_gdb.py) | 16 pytest cases (plugin + integration) |
| [experiments/](experiments/) | loose scripts: perf demo, WaveEmbedding/QWE proposal |
| [verify.py](verify.py) | provenance hashes, compile check, README links |

Deeper treatment: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (containers,
decoder→execute→memory, debugger event loop, counter semantics, extension
points) and [docs/LAYOUT.md](docs/LAYOUT.md) (tree, entry points, generated
artefacts, where new code belongs).

## Quick start

Requires CPython 3.9+ (verified here on 3.13.5; the code uses nothing newer than
dataclasses and f-strings). The debugger, profiler, GDB plugin and tests need
**stdlib only**; `qis_sim_v2.py`, `qis_simulator.py` and the experiments need
`numpy`.

```bash
git clone https://github.com/yuhang997613/qis-simulator.git
cd qis-simulator

python verify.py                 # provenance + compile + README links -> PASS
python qis_debugger.py --test    # built-in 4-program suite, no file needed
python -m qis_perf --test        # built-in report/baseline assertions
python -m pytest -q              # 16 unit tests
```

No `.qis2` file is committed, so the first file-backed run needs a container.
Build the 42-byte example used throughout the docs:

```python
# write hello_wave.qis2 in the current directory
import struct
from qis_debugger import QISOpCode as O
prog = [(O.QQ, 1, 0, 0, 0x42), (O.QFT, 2, 1, 0, 0), (O.WCONV, 3, 0, 0, 4),
        (O.WATT, 4, 0, 0, 8), (O.MAC, 5, 1, 2, 0), (O.TTC, 6, 0, 0, 1),
        (O.BARRIER, 0, 0, 0, 0), (O.HLT, 0, 0, 0, 0)]
words = [(o.value & 0x3F) | (rd << 6) | (rs1 << 10) | (rs2 << 14) | (imm << 18)
         for o, rd, rs1, rs2, imm in prog]
open("hello_wave.qis2", "wb").write(
    b"QIS2" + struct.pack("<H", 3) + struct.pack("<I", len(words))
    + b"".join(struct.pack("<I", w) for w in words))
```

## Disassembly & debug example

Disassembly happens on load (first 10 instructions), so any run doubles as a
`objdump`:

```console
$ python qis_debugger.py hello_wave.qis2 --cycles 200 --dump
Loaded 8 instructions from hello_wave.qis2
  [  0] qq r1, r0, r0, #0x0042
  [  1] qft r2, r1, r0
  [  2] wconv r3, r0, r0, #0x0004
  [  3] watt r4, r0, r0, #0x0008
  [  4] mac r5, r1, r2
  [  5] ttc r6, r0, r0, #0x0001
  [  6] ttc r0, r0, r0
  [  7] nop
  ...                      (simulation time and register dump elided)

── Simulation Complete ──
  Cycles:       200
  Retired:      8
  IPC:          0.040
  Stalls:       0
  Barriers:     0
  Status:       0xFF
```

Source instructions 6 and 7 were encoded as `BARRIER` and `HLT`; they come back
as `ttc` and `nop` because the six-bit opcode field masks `0xF0 → 0x30` and
`0xFF → 0x3F` (finding F2). The program therefore never halts and the run ends
on the `--cycles` cap (`Cycles: 10000` with the default cap). Perf's idle
detection stops at the real drain point instead — 12 cycles for 8 instructions:

```console
$ python -m qis_perf hello_wave.qis2        # run from the repository root
# QIS 性能分析报告

**源文件**: `hello_wave.qis2`
**指令数**: 8
**总周期**: 12
**完成指令**: 8
**IPC**: 0.667
**停顿周期**: 0
**屏障**: 0
**仿真时间**: 0.06 ms

## 指令族分布 (QOP / WOP / MOP / TOP / SYS)

占比 = 累计指令延迟 / 总延迟 (流水线并行, 不等于时钟周期占比)

| 族 | 指令数 | 累计延迟 | 平均延迟 | 占比 |
|---|------|--------|--------|----|
| QOP | 2 | 11 | 5.50 | 25.0% |
| WOP | 2 | 12 | 6.00 | 27.3% |
| MOP | 1 | 12 | 12.00 | 27.3% |
| TOP | 2 | 8 | 4.00 | 18.2% |
| SYS | 1 | 1 | 1.00 | 2.3% |
```

Interactive debugging — `s` one cycle, `n` one instruction, `c` to the next
breakpoint, `p`/`pw` state, `t` trace, `stats` counters, `vcd` waveform:

```console
$ python qis_debugger.py hello_wave.qis2 --step
QIS Debugger — Interactive Mode
Loaded 8 instructions
(qis-dbg) b 5
[BREAK] Set breakpoint at address 5
(qis-dbg) c
[BREAK] Hit breakpoint at PC=0x0006

── Cycle 6 ──
  PC: 0x0006  Pipeline: BARRIER  Status: 0x28
  Fetch:  [  5] ttc r6, r0, r0, #0x0001
  Decode: [  4] mac r5, r1, r2
  Exec:   [  3] watt r4, r0, r0, #0x0008
  WB:     [  2] wconv r3, r0, r0, #0x0004
(qis-dbg) stats
── Performance Statistics ──
  Cycles:     6
  Retired:    2
  IPC:        0.333
  Stalls:     0 (0.0%)
  Barrier:    0
  Entropy:    S=64 T=64 M=64
(qis-dbg) vcd wave.vcd
[VCD] Waveform written to wave.vcd
(qis-dbg) q
```

Inside GDB:

```console
(gdb) source qis_gdb.py
[qis_gdb] 已注册 QIS 调试命令: qis-info, qis-reg, qis-disasm, qis-trace, qis-wave, qis-set, qis-bp, qis-stepi
(gdb) qis-info
(gdb) qis-disasm 0 8
(gdb) qis-reg x0
```

## Applications

* **RTL/ISA co-verification** — compare register/status results against
  `cru_chip.v` (the `RTLCrossValidator` seam), and line up `wave.vcd` with the
  RTL dump.
* **Compiler and QSL work** — score a pass by IPC, family mix and hotspots
  before committing to a hardware run.
* **CI gates for generated binaries** — the JSON report is meant to feed a
  regression gate; combining `--format json` with `--baseline` corrupts the
  document today (F4), so keep the comparison in the shell until it is fixed.
* **Teaching and demos** — `--step` walks a pipeline stage by stage; the built-in
  suite runs four canonical programs with no fixtures.
* **Wavefield algorithm exploration** — `qis_sim_v2.py` has NumPy
  implementations of ψ-QWT, ψ-convolution, ψ-attention, ψ-pooling and ψ-mixing
  that double as reference maths for the opcodes.

## Tests

| Check | Command | Current result |
|---|---|---|
| Repository self-check | `python verify.py` | 3/3 checks, exit 0 |
| Debugger suite (no fixture) | `python qis_debugger.py --test` | 4 programs, exit 0 |
| Profiler suite (no fixture) | `python -m qis_perf --test` | 6 assertions, exit 0 |
| Unit tests | `python -m pytest -q` | 16 passed |
| Legacy v2 selftest | `python qis_sim_v2.py --selftest` | **exit 1** — imports `qsl_compiler_v2` (not exported) |
| RTL model suite | `python qis_simulator.py` | **exit 1** — 1 pass / 3 fail, missing `verify_cru_chip`, `qsl_compiler_v2`, `qis_disasm_test` |

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs verify plus a
smoke job: both built-in suites, pytest, then a generated fixture through the
debugger (asserting `Retired: 8` and a non-empty VCD) and through the profiler.
`qis_sim_v2.py --selftest` is deliberately excluded because it is not green;
the reason is recorded in the workflow and in [docs/REVIEW.md](docs/REVIEW.md).

`make verify`, `make test` and `make smoke` wrap `verify.py`, pytest and the two
built-in suites respectively.

## Limitations

* **Containers collide (F3).** Three layouts under one extension; only the word
  container is supported by the debugger/profiler/GDB.
* **12 opcodes are unencodable (F2).** `BARRIER`, `HLT`, `POP_*`, `EMQ_*`,
  `BEQ…JAL` mask to other instructions; file-driven programs cannot halt.
* **No hazard model (F7).** `Stalls`/`bubble_count` are always 0; IPC is the only
  timing signal. `Entropy` is a constant (64, 64, 64).
* **Static-count analytics.** Family/hotspot numbers come from the instruction
  image, not the trace: loops are counted once. Family share is over total
  latency, hotspot share over clock cycles — different denominators.
* **Loads fail soft (F5).** Bad paths and wrong magics print an error, run the
  built-in suite and exit 0.
* **`--validate` is a stub (F6).** It prints `0 checks` / `PASS` because no
  golden vectors are supplied.
* **JSON is only JSON without extras (F4).** `--format json` combined with
  `--baseline*`, `--unbalance` or `--recommend` appends Markdown.
* **Dead legacy code.** `qis_sim_v2` never executes its QFT/FFT/energy branches,
  seeds ψ with `np.random`, and charges a flat 5 cycles per instruction;
  `qis_sim_v3_optimized` cannot be imported; `experiments/qis_wave_embedding.py`
  needs `numba`.
* **Branch semantics are approximate.** Branches apply the immediate after fetch
  advanced the PC, with no flush; `qis_sim_v2` reads the same 12-bit immediate
  as a four-byte word offset rather than an instruction count.
* **No packaging.** Run from the source tree. `python -m qis_perf` resolves the
  package via the current directory, so it must be started from the repository
  root (else `ModuleNotFoundError: qis_perf`); there is no installable
  distribution and no pinned dependency set beyond `pyproject.toml`'s pytest
  configuration.
* **Console encoding.** CJK separators garble on a cp936 console; set
  `PYTHONUTF8=1` (CI does).

## Provenance

Extracted from the WeaveSummer monorepo at commit
`a68ec4a0ce57ee1e455592095faafa563aa9da41`. [PROVENANCE.json](PROVENANCE.json)
records the source path, source SHA-256 and export SHA-256 for all 15 files;
[verify.py](verify.py) recomputes them (normalising CRLF for text files) and
also compiles every Python file and resolves every relative link in this README.

Because the manifest pins hashes, editing an exported source file (including
`qis_perf/README.md`) fails `verify.py` unless the manifest is regenerated.
Documentation, [Makefile](Makefile), [pyproject.toml](pyproject.toml) and the CI
workflow are not listed and are safe to edit — they are the surface this pass
changed.

Two files were moved during export: `qis_perf_demo.py` and
`qis_wave_embedding.py` now live in [experiments/](experiments/); their hashes
differ from the source and the manifest records both values.

## License

MIT — see [LICENSE](LICENSE).
