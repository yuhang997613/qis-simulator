# Review — QIS Instruction Simulator & Debugger

Scope: the 15 exported files in `PROVENANCE.json`, plus `verify.py`, `Makefile`
and CI. Method: read every source file, then run each documented entry point on
a fixture built from the container spec, capturing exit codes. No network, no
`pip install`, no repository mutation outside documentation/CI.

## Verdict

**Usable core, uneven periphery.** The word-container path
(`qis_debugger.py` → `qis_perf` → `qis_gdb.py` → `tests_qis_gdb`) is coherent,
dependency-free, and works exactly as advertised — 16 unit tests green, a real
5-stage cycle model, VCD output, and a profiler that produces sensible numbers
on a hand-built program. Everything around it is either stale
(`qis_sim_v2.py --selftest`, `qis_simulator.py`, `qis_sim_v3_optimized.py`),
ambiguous (three incompatible `.qis2` layouts), or silently forgiving (bad input
exits 0). One decoder bug is severe: **an opcode field of 6 bits cannot encode
`BARRIER`, `HLT`, or any POP/EMQ/BRH instruction**, so a program can neither
barrier nor halt when read back from a file.

Grade: `C+` — ship the debugger + profiler, quarantine the rest, fix F2 and F5
before relying on any result that comes from a file.

---

## 1. Environment

| Item | Value |
|---|---|
| OS | Windows 11, PowerShell 7 |
| Python | CPython 3.13.5 (Anaconda) |
| numpy | 2.1.3 |
| pytest | 8.3.4 |
| Scratch | `%TEMP%\qisrev` (fixtures, logs); clean copies at `%TEMP%\qisrev\repo*` for the CI simulation |
| Repo state | single commit `5fe6b6f`, clean tree before review |

Fixtures were generated, never committed:
`hello_wave.qis2` (42 bytes: `QIS2` + version 3 + 8 instructions, 4-byte LE
words), `nop_hlt.qis1` / `nop_hlt_qis1.qis2` (byte-stream `NOP`+`HLT`),
`v2style.qis2` (byte-stream payload in a `QIS2`-magic file), `fake.qis2`
(plain text).

## 2. Command matrix

Every row was executed in this session; `exit` is the process exit code.

| # | Command | Exit | Observed |
|---|---|---:|---|
| 1 | `python verify.py` | 0 | `ok provenance` / `ok python-compile` / `ok readme-links` / `PASS` |
| 2 | `python qis_sim_v2.py --selftest` | **1** | `ModuleNotFoundError: No module named 'qsl_compiler_v2'` at line 1052 |
| 3 | `python qis_sim_v2.py hello_wave.qis2` | **1** | same import, reached at line 1150 before any file is read |
| 4 | `python qis_sim_v2.py --debug hello_wave.qis2` | 0 | decodes the 10-byte header as code: `LOAD Ψ_in[8]`, `[64]`, `[208]`…; 9 instructions, 50 cycles, 7 wave registers |
| 5 | `python qis_sim_v2.py --json hello_wave.qis2` | 0 | writes `hello_wave_sim.json`, trace 10 entries, 50 cycles |
| 6 | `python qis_sim_v2.py --debug nop_hlt.qis1` | 0 | silent no-op: CLI only matches `.qs`/`.qis2` |
| 7 | `python qis_sim_v2.py --debug nop_hlt_qis1.qis2` | 0 | `QISv1 code`, prints `NOP`, `HALT`, stops (QIS1 magic accepted) |
| 8 | `python qis_simulator.py` | **1** | `TOTAL PASS=1 FAIL=3` — `verify_cru_chip`, `qsl_compiler_v2`, `qis_disasm_test` missing |
| 9 | `python qis_sim_v3_optimized.py` | **1** | `ModuleNotFoundError: No module named 'qsl_compiler'` at import |
| 10 | `python qis_debugger.py --test` | 0 | `basic_qq 5c/1`, `pipeline_stress 11c/7`, `barrier_sync 8c/4`, `wavefield_full 9c/5` |
| 11 | `python qis_debugger.py hello_wave.qis2` | 0 | `Cycles: 10000`, `Retired: 8`, `IPC: 0.001`, `Barriers: 0` |
| 12 | `python qis_debugger.py hello_wave.qis2 --cycles 200 --vcd wave.vcd` | 0 | `Cycles: 200`, `Retired: 8`, `IPC: 0.040`; VCD 281 134 bytes |
| 13 | `python qis_debugger.py hello_wave.qis2 --dump --validate` | 0 | full GPR/ψ dump; `[PASS] All checks passed!` after **0 checks** |
| 14 | `python qis_debugger.py hello_wave.qis2 --step` with stdin `s`, `s`, `pw`, `t 3`, `stats`, `bl`, `q` | 0 | REPL cycles 0→2, stage view, ψ dump, trace, stats, `No breakpoints set.` |
| 15 | `python qis_debugger.py v2style.qis2` | 0 | `Loaded 0 instructions`, `Cycles: 100`, `IPC: 0.000` |
| 16 | `python qis_debugger.py fake.qis2` | 0 | `ERROR: Cannot load…`, then runs the built-in suite anyway |
| 17 | `python qis_debugger.py does_not_exist.qis2` | 0 | same fallback, still 0 |
| 18 | `python -m qis_perf hello_wave.qis2` | 0 | `inst=8 cycles=12 IPC=0.667 stall=0 barriers=0`, family table, 8 hotspots |
| 19 | `python -m qis_perf hello_wave.qis2 --format json -o report.json --top 3 --baseline riscv --baseline-all --unbalance --recommend --quiet` | 0 | 2 676-byte file; `json.loads` → `JSONDecodeError: Extra data: line 118 column 1` |
| 20 | `python -m qis_perf nope.qis2` | **1** | `ERROR: 文件不存在` (stderr) |
| 21 | `python -m qis_perf --test` | 0 | 6 assertions OK (empty report, baselines, entropy, advice) |
| 22 | `python -m qis_perf --help` | 0 | all 12 flags listed |
| 23 | `python -m pytest tests_qis_gdb -q` (clean copy) | 0 | `16 passed in 0.79s` |
| 24 | `python -m pytest tests_qis_gdb -q` in place, before → after adding `pyproject.toml` | **2** → 0 | before: collection error on a non-existent `WeaveSummer\.dsh_tmp` (rootdir wandered above the repo); after pinning `testpaths`: `16 passed in 0.67s` |
| 25 | `python qis_gdb.py` | 0 | standalone help; `[WARN] 未找到示例文件: …test_hello_wave.qis2` |
| 26 | `python experiments/qis_perf_demo.py` | **1** | `未找到 .qis2 文件` (none are committed) |
| 27 | `python qis_debugger.py --help` | 0 | `input`, `--step --vcd --validate --test --dump --cycles` |
| 28 | `python qis_debugger.py nop_hlt.qis1 --cycles 50` | 0 | `Not a valid QIS2 file`, then the built-in suite (QIS1 unsupported here) |

### CI decision

The brief allows `qis_sim_v2.py --selftest` in CI **only if it exits 0**. It
exits 1 (row 2), so CI does not call it. Instead the smoke job runs the two
built-in suites, pytest, and a byte-exact fixture through the debugger and the
profiler, asserting on real output. The gap is recorded as a comment in
[ci.yml](../.github/workflows/ci.yml) and as F1 below.

---

## 3. Findings

Severity: **S1** breaks a documented capability, **S2** produces wrong or
unusable results, **S3** robustness/quality risk.

### F1 · S1 · `qis_sim_v2.py --selftest` is stale and always fails

`selftest()` → `verify_decoder_codes_v2()` imports `qsl_compiler_v2`
(`encode_op`, `encode_wop`, `encode_mop`, `encode_top`, `encode_sys`,
`encode_pop`, `encode_emq`, `encode_brh`, `OP_QFT`, `OP_QIFFT`), which is not in
this repository. The same import backs `test_compile_and_run`, `batch_run` and
the default CLI path (line 1150), so **every non-`--debug`/`--json` invocation of
`qis_sim_v2.py` dies with exit 1**. The selftest also asserts encoder byte
patterns (`0x04`, `0x03`, `1083`, `f1000000`, …) that cannot be reproduced
without the missing compiler — and that contradict the container documented in
this repo.

*Impact*: the repo's name-level feature ("self-test") is dead; the import chain
  makes the selftest, batch mode, the `.qs` compile path and the default CLI
  unreachable.

*Minimal fix*: move the compiler-dependent assertions behind a
`pytest.importorskip`, or delete `verify_decoder_codes_v2` from `selftest()` and
keep only wave-operator cross-checks.

### F2 · S1 · The opcode field cannot encode 12 of the 27 mnemonics

`decode_qis_word` uses `op = word & 0x3F`, but `QISOpCode` defines
`POP_* = 0x40…0x48`, `EMQ_* = 0x50/0x54`, `BEQ…JAL = 0x60…0x6C`,
`BARRIER = 0xF0`, `NOP = 0xF1`, `HLT = 0xFF`. After masking:

| Intended | Stored | Read back as |
|---|---|---|
| `BARRIER 0xF0` | `0x30` | `TTC` |
| `HLT 0xFF` | `0x3F` | `NOP` (fallback) |
| `POP_POE 0x40` | `0x00` | `QQ` |
| `EMQ_RABI 0x50` | `0x10` | `WCONV` |
| `JAL 0x6C` | `0x2C` | `MMA` |

Round-trip proof (fixture `hello_wave.qis2`, row 11): disassembly shows
`ttc r0, r0, r0` where `BARRIER` was encoded and `nop` where `HLT` was encoded —
so `Barriers: 0` and the run cannot terminate, filling the 10 000-cycle cap.
`run_test_suite()` misses it because it synthesises `QISInstruction` objects
from the enum directly and never decodes a word: **the executor is tested, the
container is not.**

*Minimal fix*: widen the opcode field (e.g. 8 bits with `rd` shifted to 8) or
move the SYS/POP/EMQ/BRH values below `0x40`; then add a
`encode → file → load → assert op` round-trip test.

### F3 · S1 · Three incompatible `.qis2` containers share one name

* **Word** (debugger/profiler/GDB): `QIS2` + u16 version + u32 count + 4-byte LE
  words; opcode in the low 6 bits.
* **Byte stream** (`qis_sim_v2`): any of `QIS1`/`QIS2`/no magic, then
  variable-length instructions keyed on the high nibble.
* **Bit slice** (`qis_simulator`, `qis_sim_v3_optimized`): magic stripped, four
  2-bit slices per byte, family in the top two bits; v3 demands `QIS1`.

Cross-feeding is silent, not diagnosed:

| File | Tool | Result |
|---|---|---|
| word fixture | `qis_sim_v2 --debug` | 9 bogus instructions, random `Ψ_in` loads, exit 0 (row 4) |
| byte-stream payload | `qis_debugger.py` | `Loaded 0 instructions`, 100 cycles burnt, exit 0 (row 15) |
| `QIS1` magic | `qis_debugger.py` | `Not a valid QIS2 file` then fallback suite, exit 0 (row 28) |

*Impact*: no tool can tell "wrong container" from "empty program"; results are
plausible-looking nonsense.

*Minimal fix*: give each container a distinct magic (`QISA`/`QISB`/`QISC`), and
have each loader print the detected format plus a version/count sanity check
that fails loudly when counts are impossible.

### F4 · S2 · `--format json` produces invalid JSON when any Markdown extra is enabled

`qis_perf/__main__.main` renders the JSON body, then appends
`## 基线对比`, `## 指令族均衡性` and `## 优化建议` as Markdown strings regardless
of `--format`. Row 19: the 2 676-byte `report.json` fails `json.loads` with
`Extra data: line 118 column 1` (JSON ends at char 2 279). A CI consumer
(`qis_perf/README.md` advertises JSON for CI) breaks on exactly the flags that
make the report useful.

*Minimal fix*: in JSON mode, add the extras as object keys (e.g.
`"baseline": {...}`) or reject the combination with exit 2.

### F5 · S2 · Load failures exit 0 and run a different program

`qis_debugger.main` catches every loader exception, prints `ERROR: Cannot load
…`, announces "Running built-in test suite instead…" and exits 0 (rows 16, 17).
`qis_sim_v2` accepts an unknown magic as "QISv0" and parses whatever follows.
`qis_gdb._is_qis_binary` returns `False` for unreadable files, which callers
treat as "not a QIS binary" without distinguishing I/O errors.

*Impact*: a CI job or script cannot detect a bad artifact from the exit code; a
typo in the path looks like a successful run.

*Minimal fix*: exit 1 (or 2) on load failure; keep the built-in suite behind an
explicit `--test`.

### F6 · S2 · `--validate` is a vacuous PASS

`qis_debugger.main` constructs `RTLCrossValidator(sim)` and prints
`validator.report()` without ever calling `validate_result()`. The report reads
`0 checks, 0 mismatches` / `[PASS] All checks passed!` (row 13). The class is
real (compares `rd` and `status` against an expected dict), but nothing supplies
golden vectors — `verify_cru_chip` is missing.

*Minimal fix*: make `--validate` require a golden JSON file, or print
`SKIPPED (no golden vectors)` and return non-zero.

### F7 · S3 · Half the performance model is dead code

* `SimState.pipeline_bubble` is initialised `False` and **never set `True`**, so
  `stall_cycles` — reported as `Stalls`, `stall_cycles`, `bubble_count` — is
  always 0. There is no RAW/WAW or structural-hazard model.
* `QISSimulator.watchpoints` is declared and never touched.
* `RegFile.entropy_s/t/m` stay at 64; the `Entropy` line in `stats` is static.
* `QISOpCode.latency()` never influences scheduling — it is a cost table for
  `qis_perf` only.
* Family shares use Σlatency as denominator; hotspot shares use clock cycles.
  The fixture shows `MAC 100.0 %` next to `MOP 27.3 %` for the same instruction
  (row 18), which reads like a contradiction.

*Impact*: the tool is honest about IPC, cycles, retired and barrier count; the
stall/bubble columns are decoration. Balance/hotspot percentages need their
denominator read from the report header.

*Minimal fix*: either implement hazard detection (set `pipeline_bubble` on a
RAW dependency) or delete the fields and the report columns; document the two
denominators in `report.py`.

### F8 · S3 · `qis_sim_v2` decode defects

* `QOP` subclass is `(b >> 4) & 3` inside a branch that only runs when
  `(b >> 4) & 0xF == 0`, so `sub` is always 0 and the `sub == 1/2/3` code
  (FFT/IFFT/QFT, ENERGY/PHASE, SIN/COS/EXP) is unreachable.
* POP and EMQ families are documented "4B fixed" but consume **6 bytes**
  (`step` reads 1 + `_exec_pop` reads a u16 + `step` skips 3), which misaligns
  every following instruction.
* `_exec_mop`'s `sub == 7` body is unreachable (the caller routes sub 7 to
  `_exec_ewop`) and duplicates the EWOP semantics.
* `_exec_top`'s `sub == 3` branch only assigns a local (`ss = b1 & 0xF`) and
  returns `None`; it looks like a truncated source line.
* `_total_cycles += 5` charges a flat 5 cycles for every instruction — the
  "cycle" output is a proxy, not a model.
* `quant == 2` / `poff == 0` seed ψ with `np.random.randn`, so identical inputs
  give different register dumps and even different instruction counts between
  `--debug` (9) and `--json` (10, counts the final failing step).

*Minimal fix*: derive `sub` from the family-relative bits, align the POP/EMQ
length with the comment, seed a fixed RNG.

### F9 · S3 · Tests cover the adapter, not the container

`tests_qis_gdb/test_qis_gdb.py` is 16 tests, all green in a clean copy (row 23),
but two of them are conditional on `test_hello_wave.qis2` — a file that is not
in the repository — and simply return when it is missing
(`test_is_qis_binary_qis2` at line 25, `test_load_real_qis2` at line 159), so
the only tests that would load and disassemble a real file are no-ops here.
`test_script_runs` only checks the exit code and that `qis-info` appears in the
standalone help text, which it always does. `qis_perf/README.md` advertises
`tests_qis_perf/` with 29 cases; that directory does not exist.

*Impact*: coverage reads better than it is; no test ever decodes a word from a
file, which is why F2 survived.

*Minimal fix*: commit a tiny fixture (e.g. the 42-byte program used here),
assert decoded mnemonics, and add an `encode → reload → execute` round-trip.

### F10 · S3 · No packaging or test configuration; heavy optional dependencies

`pyproject.toml` is absent (this review adds a tooling-only one). `numpy` is
imported by `qis_sim_v2`, `qis_simulator` and `experiments/qis_wave_embedding`,
`numba` by the latter only; neither is declared. The GDB plugin imports `gdb`
or falls back to a mock, so it is import-safe, but `qis_sim_v3_optimized`
imports `qsl_compiler` at module scope and cannot be imported at all.

*Minimal fix*: declare extras (`numpy`, `pytest`) and document that the
repository is used from the source tree, not installed.

### F11 · S3 · Output encoding is host-dependent

All console output uses CJK separators (`─────`) and Chinese labels in
`qis_perf`, while the rest is English. On a Windows cp936 console every CJK
glyph arrives as mojibake, and the `qis_perf` Markdown report is hard to read in
mixed-language contexts. This is cosmetic, but CI should pin
`PYTHONUTF8=1`/`PYTHONIOENCODING=utf-8` (the new workflow does) so raised
`UnicodeEncodeError` never replaces a real result.

### F12 · S3 · Repository metadata does not describe the code

The pre-review `README.md` was 38 lines of export bookkeeping ("7 files,
188 KiB") with no feature list, no command examples and no container spec;
`docs/ARCHITECTURE.md` was a three-line stub. `qis_perf/README.md` still points
at `qis_sim.py`, `qis_patches.py` and `qsl_compiler.py`, which are not in this
repository, and at a `tests_qis_perf/` suite that does not exist. This review
rewrites the README and fills in `docs/`, `Makefile`, `pyproject.toml` and CI.

---

## 4. What works (verified)

| Capability | Evidence |
|---|---|
| Provenance/compile/link self-check | row 1, exit 0 |
| Word container loader + disassembler | rows 11–13: 8 instructions, correct mnemonics for `QQ/QFT/WCONV/WATT/MAC/TTC` |
| 5-stage cycle loop and drain | `8 instructions → 12 cycles` with drain excluded (row 18); `5 cycles → 1 retire`, `11 → 7` (row 10) |
| Interactive debugger (15 commands) | row 14: step, next, psi dump, trace, stats, breakpoints, quit |
| VCD export | row 12: 281 134-byte waveform, 16 GPR + 16 ψ + pc + pipeline + status + barrier + acc |
| Perf report | row 18: family table, 8 hotspots, warnings, baseline and advice sections |
| JSON report without extras | row 5 parses; row 19 (with extras) does not — that is F4 |
| GDB plugin import-safety | rows 23, 25: 16 tests pass without GDB installed |
| Built-in suites | rows 10, 21 |

## 5. Recommendations, ordered

1. **F2** — widen or renumber the opcode field and add an encode/reload test.
   Until then, do not trust any file-based `barrier`/`halt` result.
2. **F5** — fail loudly on load errors; stop auto-running the test suite from
   the load path.
3. **F3** — distinct magics per container and a printed format banner.
4. **F4** — keep JSON pure (or refuse the combination).
5. **F1** — delete or `importorskip` the compiler-dependent selftest so
   `qis_sim_v2.py` can at least run a file.
6. **F7/F8** — either implement hazards/reproducibility or remove the fields
   that imply them.
7. **F6/F9/F10/F11/F12** — housekeeping: real validation input, committed
   fixture, declared extras, UTF-8 output, accurate docs (done in this pass).

## 6. How to reproduce

```bash
python verify.py
python qis_debugger.py --test
python -m qis_perf --test
python -m pytest tests_qis_gdb -q

# build the 42-byte word-container fixture used above, then
python qis_debugger.py hello_wave.qis2 --cycles 200 --dump
python -m qis_perf hello_wave.qis2
python -m qis_perf hello_wave.qis2 --format json --baseline-all -o report.json
python -c "import json; json.load(open('report.json'))"
```

The last line fails with `Extra data` on current `main` (F4). Everything else in
this block exits 0.
