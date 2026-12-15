#!/usr/bin/env python3
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import intent_router as ir

def doc(name, words=100, pages=1, size=1000):
    return {"name": name, "meta": {"words": words, "pages": pages}, "size": size, "text": "x"}

def expect(msg, docs, images, want, label):
    got = ir.rule_route(msg, docs, images)
    ok = got == want
    print(("OK " if ok else "FAIL"), label, "->", got, "expected", want)
    return ok

def main() -> int:
    book = doc("source_document.md", words=20000, pages=40, size=2_000_000)
    gloss = doc("source_glossary.md", words=400, size=8000)
    small = doc("notes.md", words=200, size=1500)
    cases = [
        ("Check this glossary against the book", [book, gloss], False, "check", "check wording + two files"),
        ("Are these terms accurate?", [book, gloss], False, "check", "accuracy + book+glossary names"),
        ("Build a glossary of this novel", [book], False, "glossary", "glossary wording + large file"),
        ("Summarize this document", [book], False, "summary", "summary + large file"),
        ("What's in this file?", [small], False, "files", "small attachment"),
        ("What is the weather in Chicago today?", [], False, "web", "current weather"),
        ("Make a step-by-step plan to organize my notes", [], False, "agent", "multi-step plan"),
        ("What is 2+2?", [], False, "quick", "short question"),
        ("Draw a red sailboat at dusk in a quiet bay", [], False, "image", "draw an image"),
        ("Generate an image of a copper lantern on a stone ledge", [], False, "image", "generate an image"),
        ("Describe this picture", [], True, "vision", "image attached"),
        ("Hello, how have you been?", [], False, None, "normal chat falls through to bolt/chat"),
    ]
    failed = 0
    for args in cases:
        if not expect(*args):
            failed += 1
    print("failed", failed)
    return 1 if failed else 0

def test_rule_routes():
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
