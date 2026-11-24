# Layout — QIS Instruction Simulator & Debugger

One repository, one subproject: cycle simulators, a GDB-style debugger,
a disassembler and performance counters for the QIS instruction set.

Everything is plain Python source that runs from the checkout. There is no
build step, no package to install and no generated file that must be committed.

## Tree

```
qis-simulator/
├── README.md                     project overview, quick start, limitations
├── LICENSE                       MIT
├── PROVENANCE.json               export manifest: 15 files, path + size + SHA-256
├── verify.py                     self-check: provenance hashes, compile, README links
├── Makefile                      verify / test / smoke / clean targets
├── pyproject.toml                tooling config only (pytest testpaths)
├── .gitattributes .gitignore     line-ending and cache rules
├── docs/
│   ├── ARCHITECTURE.md           data model, decoder→execute→memory, module map
│   ├── REVIEW.md                 audit: command matrix, findings, verdict
│   └── LAYOUT.md                 this file
├── qis_debugger.py               32-bit-word container, 5-stage cycle debugger,
│                                 VCD writer, RTL cross-validator, REPL (1064 lines)
├── qis_perf/                     performance analysis on top of qis_debugger
│   ├── __init__.py               public API (QISPerfAnalyzer, PerfResult, …)
│   ├── __main__.py               CLI: python -m qis_perf <file.qis2> [flags]
│   ├── analyzer.py               simulation run, family stats, hotspots, warnings
│   ├── baseline.py               riscv / gpu / ideal IPC baselines
│   ├── hotspot.py                balance entropy + optimisation advice
│   ├── report.py                 Markdown and JSON renderers
│   └── README.md                 the perf tool's own (Chinese) manual
├── qis_gdb.py                    GDB Python plugin: 8 `qis-*` commands
├── qis_sim_v2.py                 byte-stream QISv2/QISv3 simulator (wave ops in NumPy)
├── qis_sim_v3_optimized.py       batch executor + L1/L2 icache + memory pool
├── qis_simulator.py              6-stage behaviour model mirroring cru_chip.v RTL
├── tests_qis_gdb/
│   └── test_qis_gdb.py           16 pytest cases for the GDB plugin and integration
├── experiments/                  loose scripts, not part of the tool's contract
│   ├── qis_perf_demo.py          scans *.qis2 in the root and prints a comparison
│   └── qis_wave_embedding.py     WaveEmbedding/QWE proposal, needs numba
└── .github/workflows/ci.yml      verify + smoke jobs
```

Size on disk: 15 exported source files, ≈ 225 KiB (see `PROVENANCE.json` for the
exact per-file byte counts and hashes).

## Entry points

| Entry point | Kind | Purpose |
|---|---|---|
| `python verify.py [--skip-python]` | script | repository self-check, exit 0 = green |
| `python qis_debugger.py <file.qis2>` | script | run a program, print counters |
| `python qis_debugger.py <file.qis2> --step` | script | interactive REPL (`s`, `b`, `p`, `stats`, …) |
| `python qis_debugger.py --test` | script | built-in 4-program suite (no file needed) |
| `python -m qis_perf <file.qis2> [flags]` | module/CLI | performance report (Markdown or JSON) |
| `python -m qis_perf --test` | module/CLI | built-in assertion suite (no file needed) |
| `python qis_sim_v2.py --debug <file>` | script | byte-stream step trace |
| `python qis_sim_v2.py --json <file>` | script | structured run result as JSON |
| `python qis_simulator.py` | script | 6-stage model test suite (T1–T4) |
| `python qis_sim_v3_optimized.py` | script | batch/cache benchmark (cannot import today) |
| `python qis_gdb.py` | script | prints GDB loading instructions + self-check |
| `source qis_gdb.py` (inside GDB) | plugin | registers the `qis-*` commands |
| `python -m pytest` | test runner | `tests_qis_gdb` (16 cases) |
| `make verify` / `make test` / `make smoke` | wrapper | the three checks above |

## Generated at runtime (never committed)

| Artefact | Produced by | Notes |
|---|---|---|
| `*.vcd` | `qis_debugger.py --vcd out.vcd`, REPL `vcd file` | 16 GPR + 16 psi re/im + pc/pipeline/status/barrier/acc; ≈ 280 KB for 200 cycles |
| `*_sim.json` | `qis_sim_v2.py --json file.qis2` | trace + wave register summary |
| `report.md` / `report.json` | `python -m qis_perf -o report.md` | see the JSON caveat in [REVIEW](REVIEW.md) |
| `__pycache__/`, `.pytest_cache/` | Python / pytest | both git-ignored |

## Absent on purpose (dependencies of the monorepo, not exported)

`qsl_compiler`, `qsl_compiler_v2`, `verify_cru_chip`, `qis_disasm_test` and
`numba` are referenced by some modules but are **not** part of this repository.
Any path that reaches them fails; [REVIEW](REVIEW.md) lists the exact commands.
There are also no `.qis2` / `.qis` fixtures in the tree, so a file-backed run
needs a container built from the header spec (see the README recipe).

## Where new work belongs

| Change | Put it in |
|---|---|
| new instruction / decode rule | `qis_debugger.py` (`QISOpCode`, `decode_qis_word`, `_execute`) — and keep the container spec in sync |
| new performance metric | `qis_perf/analyzer.py` (`PerfResult`) + `report.py` renderers |
| new debugger command | `qis_debugger.py` (`QISDebugger.cmd_*`) + `cmd_help` + `interactive` dispatch |
| new GDB command | `qis_gdb.py` (subclass `gdb.Command`, register in `register_commands`) |
| new container version | a loader beside `load_qis_binary`, plus a fixture and a CI smoke step |
| new test | `tests_qis_gdb/` (pytest) or the built-in `--test` suites |
| scratch research | `experiments/` |
