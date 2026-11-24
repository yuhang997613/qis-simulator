# QIS Instruction Simulator & Debugger — convenience targets.
#
# The debugger, profiler and unit tests need only the standard library.
# qis_sim_v2.py / qis_simulator.py / experiments/* additionally need numpy.
PYTHON ?= python

.PHONY: help verify test smoke all clean

help:
	@echo "make verify  - provenance hashes, py_compile, README links"
	@echo "make test    - unit tests (tests_qis_gdb)"
	@echo "make smoke   - built-in debugger and profiler suites (no fixture)"
	@echo "make all     - verify + test + smoke"
	@echo "make clean   - remove __pycache__ / .pytest_cache"

verify:
	$(PYTHON) verify.py

test:
	$(PYTHON) -m pytest -q

smoke:
	$(PYTHON) qis_debugger.py --test
	$(PYTHON) -m qis_perf --test

all: verify smoke test

clean:
	$(PYTHON) -c "import shutil,pathlib;[shutil.rmtree(p, ignore_errors=True) for p in pathlib.Path('.').rglob('__pycache__')]"
	$(PYTHON) -c "import shutil;shutil.rmtree('.pytest_cache', ignore_errors=True)"
