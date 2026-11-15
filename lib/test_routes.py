#!/usr/bin/env python3
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
# Prefer the tests/ copy as the source of cases.
tests = Path(__file__).resolve().parents[1] / "tests" / "test_routes.py"
code = tests.read_text(encoding="utf-8")
# tests/test_routes already inserts lib on path
exec(compile(code, str(tests), "exec"))
