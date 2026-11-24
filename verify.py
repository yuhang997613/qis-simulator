#!/usr/bin/env python
"""Self-check for the qis-simulator repository.

Runs without third-party dependencies. Checks:
  1. PROVENANCE.json is present, its files exist and their SHA-256 matches.
  2. Every Python file compiles (historical Python-2 fixtures are skipped).
  3. Relative links in README.md resolve.

CI runs `python verify.py`. Exit code 0 means every check passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOTDIR = Path(__file__).resolve().parent
SKIP_COMPILE = ("pycdc_tool/tests/input/",)
TEXT_SUFFIX = {".py", ".pyi", ".md", ".txt", ".json", ".jsonl", ".csv", ".tsv",
               ".tex", ".bib", ".v", ".sv", ".vh", ".svh", ".ys", ".tcl", ".sdc",
               ".xdc", ".yml", ".yaml", ".toml", ".cfg", ".ini", ".conf", ".sh",
               ".ps1", ".bat", ".cmd", ".rs", ".c", ".h", ".cc", ".cpp", ".hpp",
               ".cu", ".qsl", ".qs", ".js", ".ts", ".css", ".html", ".rst",
               ".adoc", ".sp", ".mem", ".smv", ".def", ".upf", ".mk", ".cmake",
               ".svg", ".xml"}


def digest(p: Path) -> str:
    raw = p.read_bytes()
    if p.suffix.lower() in TEXT_SUFFIX:
        raw = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(raw).hexdigest()


def check_provenance() -> list[str]:
    errors = []
    prov = ROOTDIR / "PROVENANCE.json"
    if not prov.exists():
        return ["PROVENANCE.json missing"]
    data = json.loads(prov.read_text(encoding="utf-8"))
    missing = [f["path"] for f in data["files"] if not (ROOTDIR / f["path"]).exists()]
    if missing:
        errors.append(f"{len(missing)} provenance files missing, e.g. {missing[:3]}")
    mismatched = []
    for f in data["files"]:
        p = ROOTDIR / f["path"]
        if p.exists() and digest(p) != f["sha256"]:
            mismatched.append(f["path"])
    if mismatched:
        errors.append(f"{len(mismatched)} files modified after export, e.g. {mismatched[:3]}")
    return errors


def check_python() -> list[str]:
    import os
    import py_compile
    import tempfile
    errors = []
    tmp = tempfile.mkdtemp(prefix=".verify-")
    try:
        for p in ROOTDIR.rglob("*.py"):
            rel = str(p.relative_to(ROOTDIR)).replace("\\", "/")
            if p.name == "verify.py" or rel.startswith(SKIP_COMPILE):
                continue
            try:
                py_compile.compile(str(p), doraise=True,
                                   cfile=os.path.join(tmp, p.stem + ".pyc"))
            except Exception as e:  # noqa: BLE001
                errors.append(f"{rel}: {e}")
    finally:
        import shutil as _sh
        _sh.rmtree(tmp, ignore_errors=True)
    return errors


def check_readme_links() -> list[str]:
    import re
    errors = []
    readme = ROOTDIR / "README.md"
    if not readme.exists():
        return ["README.md missing"]
    text = readme.read_text(encoding="utf-8", errors="ignore")
    for target in re.findall(r"\]\(([^)#]+)\)", text):
        target = target.strip()
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        if not (ROOTDIR / target.split("#")[0]).exists():
            errors.append(f"README link does not resolve: {target}")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-python", action="store_true")
    args = ap.parse_args()
    checks = [("provenance", check_provenance), ("readme-links", check_readme_links)]
    if not args.skip_python:
        checks.insert(1, ("python-compile", check_python))
    failed = 0
    for label, fn in checks:
        errs = fn()
        if errs:
            failed += 1
            print(f"FAIL {label}")
            for e in errs[:20]:
                print(f"  - {e}")
        else:
            print(f"ok   {label}")
    print("PASS" if not failed else f"FAILED ({failed} checks)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
