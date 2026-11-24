# QIS Instruction Simulator & Debugger

Cycle-accurate QIS/QIS2 simulators, GDB-style debugger, disassembler and performance counters.

> One repository, one subproject. Part of a fine-grained portfolio extracted
> from the WeaveSummer monorepo (source commit `a68ec4a0ce57ee1e455592095faafa563aa9da41`).

## What is in here

| Component | Files | Size |
|---|---:|---:|
| `(root)` | 7 | 188 KiB |
| `qis_perf` | 7 | 30 KiB |
| `tests_qis_gdb` | 1 | 7 KiB |

15 files, 0.2 MiB.

## Quick start

```bash
git clone https://github.com/yuhang997613/qis-simulator.git
cd qis-simulator
python verify.py
```

## Verification

`python verify.py` checks every file hash in `PROVENANCE.json`, compiles the
Python sources and resolves README links. CI runs the same check.

## Provenance

Extracted from the WeaveSummer monorepo at commit `a68ec4a0ce57ee1e455592095faafa563aa9da41`. Every file's
source path, source hash and export hash is recorded in `PROVENANCE.json`.

## License

MIT.
