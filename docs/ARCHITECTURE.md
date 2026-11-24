# Architecture — QIS Instruction Simulator & Debugger

What exists in this repository, what each layer does with an instruction stream,
and where the seams are. Every claim below is grounded in the source files named
in the [module map](#7-module-map); the command-line behaviour is audited in
[REVIEW](REVIEW.md).

The short version: **"QIS" is one name over several different encodings.** Three
simulators read a `.qis2` file and each expects a different container layout.
Only the word container is exercised by the debugger and the profiler, and that
pair is the coherent core of the repository.

---

## 1. Layers

| Layer | Code | Responsibility | Depends on |
|---|---|---|---|
| Repository self-check | `verify.py` | SHA-256 of every exported file, `py_compile`, README link check | stdlib |
| Container / decoder | `qis_debugger.load_qis_binary` → `decode_qis_word` | bytes → `QISInstruction` list | stdlib |
| Cycle engine | `qis_debugger.QISSimulator` | 5-stage in-order pipeline + register/wavefield state | stdlib |
| Introspection | `QISDebugger`, `QISWaveform`, `RTLCrossValidator` | REPL, trace, VCD, golden-model compare | stdlib |
| Profiling | `qis_perf/*` | IPC/family/hotspot/balance reports and baselines | `qis_debugger` |
| GDB front end | `qis_gdb.py` | 8 `qis-*` commands over decoded binaries | `qis_debugger`, `qis_perf` |
| Legacy byte-stream engine | `qis_sim_v2.py` | variable-length decoding + NumPy wavefield ops | `numpy` |
| RTL behaviour model | `qis_simulator.py` | 6-stage cycle model mirroring `cru_chip.v` blocks | `numpy` |
| Batch engine | `qis_sim_v3_optimized.py` | 32-instruction batches, L1/L2 icache, memory pool | `numpy`, `qsl_compiler` (missing) |

---

## 2. Containers — three incompatible readings of `.qis2`

### 2.1 Word container (the one the debugger and profiler implement)

Declared by `qis_debugger.load_qis_binary` and accepted only with the exact
magic `QIS2`:

```
offset  size  field
0       4     magic  "QIS2"                     (ASCII, case sensitive)
4       2     version                          little-endian u16
6       4     n_insts                          little-endian u32
10      4*n   instructions                     little-endian u32 each
```

Instruction word (`decode_qis_word`):

```
bits  5..0   opcode        (6 bits!)
bits  9..6   rd
bits 13..10  rs1
bits 17..14  rs2
bits 31..18  imm           (14 bits, sign-extended by the branch handlers)
```

`inst.addr` is the **instruction index**, not a byte address, and `PC` counts
instructions. Anything that is not `QIS2` is rejected with
`ValueError("Not a valid QIS2 file: …")` — including `QIS1`.

The 6-bit opcode field is the single most consequential detail in the
repository: the opcode enum contains 27 entries, but values `>= 0x40` cannot
survive the mask `word & 0x3F`. See [§4.2](#42-unreachable-opcodes) and
finding F2 in [REVIEW](REVIEW.md).

### 2.2 Byte-stream container (`qis_sim_v2.py`)

`load_qis` strips one 4-byte magic if present (`QIS2` or `QIS1`, otherwise
"QISv0") and treats everything after it as a byte stream. There is no version
or count field, no alignment and no little-endian word view: the family lives
in the **high nibble of the first byte** and instruction length depends on the
family.

| First byte (high nibble) | Family | Bytes consumed | Payload |
|---|---|---|---|
| `0x0` | QOP | 4 | `quant=(b>>2)&3`, `poff=b&3`, `dim` = big-endian u16 |
| `0x1` | WOP | 4 | `sub=(b>>2)&3`, `head=b&3`, `tail/param` from byte 2 |
| `0x2` | MOP | 4 (8 for sub 7/EWOP) | `sub=(b>>1)&7`, `src` 6 bits, `dst` 3 bits, `extra` u16 |
| `0x3` | TOP | 4 | `sub=(b>>2)&3`, operands in bytes 2–4 |
| `0x4` | POP | **6** | `_exec_pop` reads a u16 *and* `step` skips 3 bytes |
| `0x5` | EMQ | **6** | same double-consume pattern as POP |
| `0x6` | BRH | 4 | `sub`, `rd/rs1/rs2`, 12-bit `imm` (branch offset ×4 bytes) |
| `0x7` | LSU | 4 | `LD`/`ST` against `dmem` |
| `0xF` | SYS | 4 | `sub = b&0xF`: BARRIER/NOP/SYNC/NUKE/DUMP/ASSERT/VERIFY/HLT |
| other | — | 1 | logged as `UNK_<nibble>` |

The POP/EMQ row is a real bug, not a documentation choice: the family comment
says "4B fixed" while the code advances 1 + 2 + 3 bytes. Consuming 6 bytes per
POP/EMQ permanently misaligns every following instruction.

### 2.3 Bit-slice container (`qis_simulator.py`, nominally also v3)

`qis_simulator` strips a `QIS2` magic and pushes each byte into a queue as four
2-bit slices, most significant pair first. `CricketSim` then runs a 21-state
FSM (`S_IDLE → S_FAMILY → S_QOP_* / S_WOP_* / S_MOP_* / S_TOP_* / S_SYS`) and
takes the family from the **low 2 bits of the first slice pair**, i.e. the top
two bits of the byte. `qis_sim_v3_optimized` decodes the same way
(`family = (b >> 6) & 3`) but declares it wants a `QIS1` magic.

So a file starting with `QIS2` has three possible meanings:

| Byte after magic | Word container | Byte stream | Bit-slice |
|---|---|---|---|
| `0x04` | `QFT` | QOP subclass 0, `quant=1` → load ψ | family 0, sub 0 → size-4 QOP |
| `0xF0` | op `0x30` → `TTC` | SYS sub 0 → `BARRIER` | family 3, sub 3 → SYS |
| `0xFF` | op `0x3F` → falls back to `NOP` | SYS sub 15 → `HLT` | family 3, `SYS` |

Consequence measured in this review: a byte-stream program (`QIS2` + `F1 00 00
00 FF 00 00 00`) loads as **0 instructions** in the debugger and burns the
cycle cap without an error, while the debugger's own 42-byte fixture is parsed
by `qis_sim_v2` as random `LOAD Ψ_in[dim]` instructions. Neither tool refuses
the other's file.

---

## 3. Decoder → execute → memory

### 3.1 Word container, 5-stage engine (`qis_debugger.py`)

```text
cycle n        cycle n+1        cycle n+2        cycle n+3
fetch   ─────► decode   ─────► execute  ─────► writeback
 (PC++)         (regs)          (alu/psi)        (retire, status=0xFF)
```

`QISSimulator.step()` performs all five phases in one call, in this order:

1. **WB** — retire `pipe_wb`, `inst_retired += 1`.
2. **Execute** — if `pipeline_bubble`, consume it and `stall_cycles += 1`
   (nothing ever sets the flag, see [§5](#5-performance-counters)); otherwise
   `_execute(inst)` and move it to `pipe_wb`.
3. **Decode** — `pipe_decode → pipe_execute`.
4. **Fetch→decode** — `pipe_fetch → pipe_decode`.
5. **Fetch new** — if `pc < len(insts)`: latch instruction, `pc += 1`, check
   `inst.addr in breakpoints`.

Then the stage label is derived from whichever register is occupied
(`fetch→BARRIER`, `decode→COMPUTE`, `execute→TUNNEL`, `wb→WBACK`, else `IDLE`),
a full `SimState.snapshot()` is appended to `trace`, and the method returns
`not halted or pipe_wb is not None`.

Two architectural consequences:

* an instruction fetched in cycle *n* executes in *n+2* and retires in *n+3*;
  the last instruction of a program therefore needs `len(insts) + 3` cycles;
* `HLT` sets `halted` inside *execute*; because return is
  `not halted or pipe_wb is not None`, execution continues exactly one more
  cycle to drain WB, then stops.

**Memory model.** There is no address space in this engine. State is
`RegFile`:

| Field | Width | Meaning |
|---|---|---|
| `gpr[0..15]` | 32-bit | integer registers |
| `psi_re[0..15]`, `psi_im[0..15]` | 16-bit | complex wavefield register, fixed 16 lanes |
| `pc` | instruction index | not a byte address |
| `acc` | 64-bit | accumulator used by MAC/MMA |
| `status` | 8-bit | stage tag: `0x20` QOP, `0x28` WOP, `0x30` MOP, `0x40` TOP, `0x50` POP, `0x58` EMQ, `0x60` BRH, `0x10` barrier, `0xFF` written back |
| `barrier_cnt` | int | BARRIER executions |
| `entropy_s/t/m` | 8-bit | constants, initialised to 64 and never updated |

Arithmetic is integer-emulating-vector: `QFT` rotates nibbles, `QWT` is
`((v ^ (v>>1)) * 0x45)`, `WCONV` accumulates 16-lane products (`>>8`), `WATT`
multiplies by the head dimension, `WPOOL` takes max real / mean imaginary,
`WNORM` rescales by `65536 // Σre²`. These are behavioural stand-ins for the
RTL blocks, not numerically faithful transforms.

Branches adjust `pc` in *execute*, i.e. **after** fetch has already advanced
it, and no flush occurs: up to two younger instructions may still be in flight.
`BEQ`/`BNE`/`JMP`/`JAL` add the sign-extended 14-bit `imm` directly to the
post-fetch `pc`; `JAL` links `pc + 1`. Bounded loops should be validated with
`--step`, not assumed correct.

### 3.2 Byte-stream engine (`qis_sim_v2.py`)

`QisSimV2.step()` reads one byte, bumps `_total_cycles += 5` (a **flat 5-cycle
cost for every instruction**, regardless of opcode), dispatches on the high
nibble and calls `_exec_qop/_exec_wop/_exec_mop/_exec_ewop/_exec_top/_exec_pop/
_exec_emq/_exec_brh/_exec_sys/_exec_lsu`. Trace entries record
`{pc, family, name, cycle, ok}`; `step()` returns `False` at EOF, on `HLT`
(which also jumps `pc` past the end) and on truncated multi-byte reads.

State is dictionary-based and much richer than the debugger's:

| Structure | Content |
|---|---|
| `mem` | 48 pre-seeded 8-element complex slots (used by `TTM`) |
| `dmem` | sparse data memory for `LD`/`ST`, word-addressed |
| `reg` | named NumPy vectors: `Ψ_in`, `Ψ_qwt`, `Ψ_conv`, `Ψ_attn`, `Ψ_pool`, `Ψ_mix`, `Ψ_last`, … |
| `reg_file` / `reg_file_wave` / `reg_file_shape` / `reg_file_names` | integer and complex register files with shapes and symbol names |
| `tunnels[0..15]` | TTC direction bits |
| `clusters` | MCL cluster pairs |
| `sys_state` | `boot`, `timer`, `status` (`IDLE`/`SYNC`/`NUKE`), `quant` |

`SYNC`/`NUKE`/`DUMP`/`ASSERT`/`VERIFY` live in the `0xF` family; `NUKE` clears
every store and registry. Wavefield maths is in the module-level `psi_*`
helpers (NumPy, normalised to unit energy), with the same semantics as the
v3 "fast" variants.

Important limits: `QOP`'s subclass is `(b >> 4) & 3` while the family test is
`((b >> 4) & 0xF) == 0`, so **subclass is always 0** and the `sub == 1/2/3`
branches (FFT/IFFT/QFT/ENERGY/PHASE/SIN/COS/EXP) are dead code. Only the
`LOAD Ψ_in` / `QWT` path is reachable, and `quant == 2` or `poff == 0` fills the
wavefield with `np.random.randn`, so runs are not reproducible.

### 3.3 Six-stage behaviour model (`qis_simulator.py`)

This engine mirrors named RTL blocks rather than the ISA:

| Stage | Sub-model | What happens |
|---|---|---|
| `IDLE` | `CricketSim` | pop a 2-bit slice, run the decode FSM, dispatch when an instruction is complete |
| `BARRIER` | `BarrierSim` | 4-cycle FSM; entropy triple computed from ψ (std-dev, mean absolute difference, mean absolute FFT magnitude), plus barrier height/width, quantum bits and power level |
| `TUNNEL` | `TunnelSim` | 3-stage pipeline with transmission probability from barrier h/w |
| `COMPUTE` | `DewdropSim`, `StreamSim` | amplitude/phase unit; WCONV/WATT/WPOOL over 16-lane ψ |
| `SCHEDULE` | `MoeRouterSim`, `PcuSchedulerSim` | expert routing over 8 experts, PCU pool (default 256) |
| `WBACK` | `EmramSim` | write result to 64 KiB eMRAM, accumulate energy, push `PipelineState` onto `history` |

This is the only engine with entropy-driven timing, energy accounting and a
waveform tracer (`WaveformTracer.dump()` / `to_csv()`), and the only one whose
test suite checks cycle counts (`4 instructions → 76 cycles`, i.e. ≈ 19
cycles/instruction including barrier and tunnel latency). It is also the only
engine that cannot run today without the missing `verify_cru_chip` /
`qsl_compiler_v2` modules.

### 3.4 Batch engine (`qis_sim_v3_optimized.py`)

`Qis_sim_v3` decodes the whole stream into `{op, src, dst, …}` dictionaries,
then `BatchExecutor` runs them 32 at a time through `OptimizedWaveOps`
(matrix `WATT`, `np.correlate` `WCONV`, reshaped `WPOOL`, `qwt_fast`).
`InstructionCache` implements a 64-entry direct-mapped L1 over a 64-set ×
4-way L2 with LRU counters, and `MemoryPool` hands out slices of 64 preallocated
4096-element complex buffers. `benchmark()` and `report()` expose hit rates.

The module imports `qsl_compiler` at import time and that file is not exported,
so today this is a **design document that cannot be executed**: `python
qis_sim_v3_optimized.py` exits 1 before `main()` runs. Its decode
(`family = (b >> 6) & 3`) also disagrees with the word container.

---

## 4. Decoding table and opcode coverage

### 4.1 Families

`QISOpCode.family()` maps `(value >> 4) & 0xF`:
`0 → QOP, 1 → WOP, 2 → MOP, 3 → TOP, 4 → POP, 5 → EMQ, 6 → BRH, 0xF → SYS`.

| Family | Mnemonics | Latency (cycles, per `qis_pkg_v3.vh` comment) |
|---|---|---|
| QOP | QQ 3, QFT 8, QWT 6, QENT 2 | 2–8 |
| WOP | WCONV 4, WATT 8, WPOOL 3, WNORM 2 | 2–8 |
| MOP | MSP 5, MRT 4, MAC 12, MMA 16 | 4–16 |
| TOP | TTC 4, TTM 6, TTQ 8 | 4–8 |
| POP | POP_POE 3, POP_PTR 2, POP_PQC 4 | 2–4 |
| EMQ | EMQ_RABI 5, EMQ_CPMG 6 | 5–6 |
| BRH | BEQ/BNE/JMP/JAL 1 | 1 |
| SYS | BARRIER/NOP/HLT 1 | 1 |

`QISOpCode.latency()` is a **cost model only**. Nothing schedules by it; the
pipeline retires one instruction per cycle once full. `qis_perf` is its only
consumer.

### 4.2 Unreachable opcodes

`decode_qis_word` masks the opcode to six bits (`word & 0x3F`). Enum values
`>= 0x40` are therefore unrepresentable:

| Encoded as | Masked to | Decodes as |
|---|---|---|
| `BARRIER 0xF0` | `0x30` | **TTC** |
| `HLT 0xFF` | `0x3F` | **NOP** (no enum match → `from_value` fallback) |
| `POP_* 0x40–0x48` | `0x00–0x08` | QQ / QFT / QWT |
| `EMQ_* 0x50–0x54` | `0x10–0x14` | WCONV / WATT |
| `BEQ…JAL 0x60–0x6C` | `0x20–0x2C` | MSP / MRT / MAC / MMA |

15 of the 27 mnemonics are decodable (`QQ`…`TTQ`). The debugger's built-in
suite does not catch this because `run_test_suite()` builds `QISInstruction`
objects directly from the enum and never round-trips them through the decoder:
the executor is tested, the container is not.

Measured effect on the 42-byte fixture used throughout this repository's docs:
`BARRIER` becomes `ttc r0, r0, r0`, `HLT` becomes `nop`, the program never
halts, and `python qis_debugger.py hello_wave.qis2` reports `Cycles: 10000`,
`Barriers: 0`. `qis_perf`'s idle detection cuts the same run to 12 cycles.

---

## 5. Debugger event loop

`QISDebugger.interactive()` is a plain blocking REPL: `input("(qis-dbg) ")`,
`split()`, an `if/elif` chain on the first token, `EOFError`/`KeyboardInterrupt`
→ exit. No readline, no history, no scripting, no `--batch` command file.

| Command | Implementation | Semantics |
|---|---|---|
| `s`, `step` | `cmd_step` | one `sim.step()` = one cycle; prints the stage view |
| `n`, `next` | `cmd_next` | step until `inst_retired` grows, max 1000 cycles |
| `c`, `continue` | `cmd_continue` | step up to 10 000 cycles, stop when the last fetched `addr` is a breakpoint |
| `r`, `run` | `cmd_run` | `sim.run()` to halt or the `--cycles` cap, then exits the REPL |
| `b <addr>` | `cmd_break` | add `addr` (instruction index) to `sim.breakpoints` |
| `bl` / `bc <addr>` | `cmd_break_list` / `cmd_break_clear` | list / discard |
| `p`, `print` | `cmd_print` | GPR dump, PC, pipeline, status, barrier, entropy, ACC |
| `pw` | `cmd_print_psi` | 16-lane ψ re/im dump |
| `pi` | `cmd_print_inst` | disassemble the next instruction |
| `t`, `trace [n]` | `cmd_trace` | last *n* (default 10) trace snapshots |
| `vcd <file>` | `cmd_vcd` | dump the whole trace as VCD |
| `stats` | `cmd_stats` | cycles, retired, IPC, stalls, barrier, entropy |
| `h`, `help` / `q`, `quit` | `cmd_help` / break | usage / leave |

Breakpoint checks happen in the fetch phase (`inst.addr in breakpoints`) but
`_on_breakpoint` is a no-op, so the *simulator* never pauses — only the REPL's
`continue` re-checks after each step. `run` ignores breakpoints entirely.
`watchpoints` is declared on `QISSimulator` but never read or written.

**Trace and VCD.** Every cycle appends `SimState.snapshot()` (cycle, pc,
pipeline int, bubble, retired, gpr/psi copies, status, barrier, acc) to
`sim.trace`. `QISWaveform.generate` declares 16 GPR + 16 ψ re + 16 ψ im + pc +
pipeline + status + barrier + acc, then emits one timestamp per snapshot at
10 ns/cycle. The 200-cycle fixture run produces ≈ 281 KB.

**VCD/JSON hygiene.** The VCD header is written lazily on the first `change()`
and identifiers are sequential ASCII (`!`, `"`, `#`, …), which is valid VCD but
not human-friendly. `qis_perf`'s JSON output is likewise only parseable when no
Markdown section is appended (see F4).

---

## 6. Performance counters

Two layers:

**`QISSimulator` (raw cycle counters, printed by `--dump`/`stats`):**

| Counter | Source | Meaning today |
|---|---|---|
| `Cycles` | `SimState.cycle` | one per `step()`; includes the drain cycles |
| `Retired` | `inst_retired` | instructions that reached WB |
| `IPC` | retired / cycles | direct ratio |
| `Stalls` | `stall_cycles` | **always 0** — `pipeline_bubble` is never set, there is no hazard or resource-stall model |
| `Barriers` | `barrier_cnt` | BARRIER executions; only reachable through the direct-construction test path |
| `Entropy` | `entropy_s/t/m` | constants (64, 64, 64) |

**`qis_perf` (derived analytics, `PerfResult`):**

| Field | Derivation |
|---|---|
| `total_instructions` | `len(insts)` from the loader |
| `total_cycles` | cycles at the moment the pipeline is empty **and** `pc >= len(insts)` — pipeline drain is excluded (8-instruction fixture: 12 cycles vs the debugger's filler-to-cap 10 000) |
| `ipc` | `inst_retired / total_cycles` |
| `stall_cycles`, `bubble_count` | copy of `stall_cycles` (0) |
| `barrier_count` | `regs.barrier_cnt` |
| `family_stats` | count and Σlatency over the **static** instruction list, share = Σlatency / Σall latency |
| `hotspots` | grouped by `(addr, op)`, ordered by Σlatency, share = Σlatency / `total_cycles` |
| `sim_time_ms` | wall clock of the run |
| `warnings` | IPC < 0.3, cycles > 50 000, MOP share > 50 %, TOP share > 30 % |

Baselines are fixed constants (`riscv 0.5`, `gpu 0.7`, `ideal 1.0`); a run is a
`REGRESSION` when its IPC is below the reference. Balance diagnostics use the
normalised Shannon entropy of family shares; `recommend()` emits advice for
IPC < 0.4, > 20 barriers, bubbles > 20 % of cycles, MOP > 40 %.

Note the two different denominators: family shares sum to 100 % of instruction
latency, hotspot shares are relative to clock cycles. In the 8-instruction
fixture `MAC` reports `100.0 %` of a 12-cycle run while the MOP family reports
`27.3 %` of the 22-cycle latency total. Both are internally consistent, but
very easy to misread — the marks differ, the numbers do not line up.

Also note `_compute_family_stats` and `_compute_hotspots` iterate over
`self.insts` (the static image), not over `sim.trace`. Loops are therefore
counted once, never once per iteration. Any dynamic metric must be derived from
`trace`, which is expensive (a snapshot per cycle) and currently unused.

---

## 7. Module map

| File | Public surface | Notes |
|---|---|---|
| `verify.py` | `check_provenance`, `check_python`, `check_readme_links`, `main` | `--skip-python`; hashes compare after CRLF→LF normalisation for text suffixes |
| `qis_debugger.py` | `QISOpCode`, `QISInstruction`, `decode_qis_word`, `load_qis_binary`, `QISSimulator`, `SimState`, `RegFile`, `QISDebugger`, `VCDWriter`, `QISWaveform`, `RTLCrossValidator`, `run_test_suite`, `main` | the reference implementation |
| `qis_perf/analyzer.py` | `FamilyStats`, `Hotspot`, `PerfResult`, `QISPerfAnalyzer` | wraps `QISSimulator` |
| `qis_perf/report.py` | `render_markdown`, `render_json`, `write_report` | Chinese report text |
| `qis_perf/baseline.py` | `BaselineKind`, `BaselineReport`, `compare_baseline`, `compare_all` | constant IPC references |
| `qis_perf/hotspot.py` | `HotspotKind`, `detect_hotspots`, `diagnose_unbalance`, `recommend` | entropy + advice |
| `qis_perf/__main__.py` | `main`, `_run_builtin_test` | flags: `--format -o --top --cycles --baseline --baseline-all --recommend --unbalance --quiet --test --version` |
| `qis_gdb.py` | `QIS_REG_NAMES`, `Qis*Command`, `register_commands` | imports `gdb` or installs a mock; 8 commands |
| `qis_sim_v2.py` | `psi_*` helpers, `QisSimV2` | CLI: `--selftest --batch --debug --json` |
| `qis_simulator.py` | `CricketSim`, `BarrierSim`, `TunnelSim`, `DewdropSim`, `StreamSim`, `EmramSim`, `MoeRouterSim`, `PcuSchedulerSim`, `QisSimulator` | CLI: test suite T1–T4 |
| `qis_sim_v3_optimized.py` | `MemoryPool`, `InstructionCache`, `OptimizedWaveOps`, `BatchExecutor`, `Qis_sim_v3` | cannot import |

---

## 8. Extension points

1. **New instruction.** Add the enum value and latency in `qis_debugger.py`,
   a branch in `QISSimulator._execute`, a line in `QISInstruction.disasm`, then
   a case in `run_test_suite`. Keep the value below `0x40` or widen the opcode
   field in `decode_qis_word` first — otherwise the instruction is
   undecodable (F2).
2. **New container.** Write `load_<name>_binary(path) -> List[QISInstruction]`
   beside `load_qis_binary`, keep `addr` = instruction index, and add a
   byte-exact fixture plus a CI smoke step. Do not overload the existing
   loader: three encodings already share one name.
3. **New counter.** Add the field to `SimState`, copy it in `snapshot()`, print
   it in `cmd_stats`, then (optionally) surface it in `PerfResult` and both
   renderers. If it must survive pipeline drain, teach
   `_run_with_idle_detection` about it.
4. **New REPL command.** Implement `cmd_<name>` on `QISDebugger`, add it to
   `cmd_help` and to the `interactive()` dispatch chain.
5. **New GDB command.** Subclass `gdb.Command`, register in
   `register_commands()`, and keep the non-GDB mock path importable so
   `tests_qis_gdb` keeps working.
6. **New report field or format.** `qis_perf/report.py`; keep `render_json`
   pure JSON and append Markdown sections in `__main__.main` only when the
   format is `md` (F4).

## 9. Invariants to preserve

* **Provenance pins the exported sources.** `verify.py` recomputes SHA-256 for
  every path in `PROVENANCE.json`; editing `qis_debugger.py`, `qis_perf/*`,
  `qis_gdb.py`, `qis_sim_v2.py`, `qis_simulator.py`, `qis_sim_v3_optimized.py`,
  `tests_qis_gdb/test_qis_gdb.py` or the `experiments/*` files fails `verify`
  unless the manifest is regenerated. Documentation, `Makefile`,
  `.github/workflows/*.yml` and `pyproject.toml` are deliberately unlisted and
  safe to edit.
* **`inst.addr` is an index, not a byte address**, in the word container and in
  every consumer (`breakpoints`, `hotspot.addr`, `--vcd` symbols).
* **One instruction retires per cycle once the pipeline is full**, and the
  drain is exactly 3 cycles for the word engine. Cycle counts that disagree
  with `len(insts) + 3 + (halt drain)` are a bug, not a feature.
* **Exit codes are the CI contract**: `verify.py`, the built-in suites and
  pytest must be 0; the legacy entry points currently are not (see the
  command matrix in [REVIEW](REVIEW.md)).
