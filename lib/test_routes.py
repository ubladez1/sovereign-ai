#!/usr/bin/env python3
"""Deploy entry point, not a library module and not a pytest file.

scripts/windows/deploy_aistack.py copies this file (it is listed as
test_routes.py) and runs it. The cases live in tests/test_routes.py.
Pytest collects tests/ only, so this basename does not collide.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
# Prefer the tests/ copy as the source of cases.
tests = Path(__file__).resolve().parents[1] / "tests" / "test_routes.py"
code = tests.read_text(encoding="utf-8")
# tests/test_routes already inserts lib on path
exec(compile(code, str(tests), "exec"))
