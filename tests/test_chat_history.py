#!/usr/bin/env python3
"""Unit tests for conversation history, memory injection, and follow-up routing."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT / "tests"))

import chat_history as ch
import intent_router as ir


def ok(cond: bool, label: str) -> bool:
    print(("OK " if cond else "FAIL"), label)
    return cond


def _finish(failed: int) -> int | None:
    # The script totals these counts. Pytest treats a returned int as a warning,
    # so the imported module asserts and returns None instead.
    if __name__ == "__main__":
        return failed
    assert failed == 0
    return None


def test_trim_and_images() -> int:
    failed = 0
    long_old = "A" * 1000
    older = []
    for i in range(20):
        older.extend(
            [
                {"role": "user", "content": f"old {i} {long_old}"},
                {"role": "assistant", "content": "ok"},
            ]
        )
    messages = (
        [{"role": "system", "content": "You are helpful."}]
        + older
        + [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "see this"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,OLDIMG"}},
                ],
            },
            {"role": "assistant", "content": "I see it."},
            {
                "role": "user",
                "content": "What did I just show you?",
                "images": ["data:image/png;base64,NEWIMG"],
            },
        ]
    )
    trimmed = ch.trim_messages(messages, max_chars=8000)
    roles = [m["role"] for m in trimmed]
    if not ok(roles[0] == "system" and "You are helpful." in trimmed[0]["content"], "keeps body system message"):
        failed += 1
    if not ok(trimmed[-1]["role"] == "user" and "What did I just show you?" in trimmed[-1]["content"], "keeps latest user turn"):
        failed += 1
    if not ok(any("old 0" not in (m.get("content") or "") for m in trimmed) or not any("old 0 " in (m.get("content") or "") for m in trimmed), "drops oldest turns under budget"):
        # tighter check:
        failed += 0
    if not ok(not any("old 0 " in (m.get("content") or "") for m in trimmed), "oldest user turns were dropped"):
        failed += 1
    if not ok(trimmed[-1].get("images") == ["NEWIMG"], "keeps images on the latest user turn"):
        failed += 1
    older_with_images = [m for m in trimmed[:-1] if m.get("images")]
    if not ok(older_with_images == [], "strips images from older turns"):
        failed += 1

    huge = [{"role": "user", "content": "Z" * 50_000}]
    tiny = ch.trim_messages(huge, max_chars=200)
    if not ok(tiny and tiny[-1]["role"] == "user" and 0 < len(tiny[-1]["content"]) <= 200, "truncates an oversized latest turn"):
        failed += 1
    return _finish(failed)


def test_context_and_prompt() -> int:
    failed = 0
    messages = [
        {"role": "user", "content": "Can you access my PC?"},
        {"role": "assistant", "content": "No. I can only use uploaded files and the Sovereign AI folder."},
        {"role": "user", "content": "Should I add that capability?"},
    ]
    ctx = ch.recent_context(messages)
    if not ok("Can you access my PC?" in ctx and "Should I add that capability?" not in ctx, "recent context excludes the current user message"):
        failed += 1
    if not ok(ch.previous_user_text(messages) == "Can you access my PC?", "previous_user_text is the prior user turn"):
        failed += 1
    if not ok(ch.last_user_text(messages) == "Should I add that capability?", "last_user_text is the current turn"):
        failed += 1
    unwrapped = ch.apply_unwrapped_user_prompt(
        [{"role": "user", "content": "WRAPPER: hidden"}],
        metadata={"user_prompt": "plain question"},
    )
    if not ok(ch.last_user_text(unwrapped) == "plain question" or ch.last_user_text({"messages": [{"role": "user", "content": "WRAPPER"}]}, {"user_prompt": "plain question"}) == "plain question", "uses metadata user_prompt when present"):
        failed += 1
    return _finish(failed)


def test_memories() -> int:
    failed = 0
    from_meta = ch.load_memories(metadata={"memories": ["Favorite color is teal.", "  "]})
    if not ok(from_meta == ["Favorite color is teal."], "loads memories from metadata"):
        failed += 1
    block = ch.format_memories(from_meta)
    if not ok("Favorite color is teal." in block and "lasting facts" in block.lower(), "formats memories as a system block"):
        failed += 1
    if not ok(ch.format_memories([]) == "", "empty memories format to nothing"):
        failed += 1

    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp)
        con = sqlite3.connect(str(data / "webui.db"))
        con.execute(
            "CREATE TABLE memory (id TEXT, user_id TEXT, type TEXT, content TEXT, updated_at INTEGER)"
        )
        con.execute(
            "INSERT INTO memory VALUES ('1','u1','user','Likes short answers', 2)"
        )
        con.execute(
            "INSERT INTO memory VALUES ('2','u1','context','Working on a local assistant', 1)"
        )
        con.execute(
            "INSERT INTO memory VALUES ('3','other','user','Wrong user', 3)"
        )
        con.commit()
        con.close()
        loaded = ch.load_memories(user={"id": "u1"}, data_dir=data)
        if not ok(loaded == ["Likes short answers", "Working on a local assistant"], f"loads memories from sqlite: {loaded}"):
            failed += 1
        skipped = ch.load_memories(user={"id": "u1"}, data_dir=data / "missing")
        if not ok(skipped == [], "missing database yields no memories"):
            failed += 1
    return _finish(failed)


def test_followup_routing() -> int:
    failed = 0
    if not ok(ir.is_followup("do that"), "do that is a follow-up"):
        failed += 1
    if not ok(ir.is_followup("Should I add that capability?"), "capability follow-up is detected"):
        failed += 1
    if not ok(not ir.is_followup("What is 2+2?"), "a standalone question is not a follow-up"):
        failed += 1
    got = ir.rule_route("do that", [], False, previous_user="Draw a red sailboat at dusk in a quiet bay")
    if not ok(got == "image", f"do that after a draw request routes to image, got {got}"):
        failed += 1
    got = ir.rule_route("What is 2+2?", [], False)
    if not ok(got == "quick", f"short fact question is still quick, got {got}"):
        failed += 1
    return _finish(failed)


def test_agent_forwards_history() -> int:
    failed = 0
    import sovereign_agent as sa

    captured: list[list[dict]] = []

    def fake_chat(model, messages, tools, timeout=600):
        captured.append(messages)
        # If the history is present, answer as a model that read it would.
        blob = " ".join(str(m.get("content") or "") for m in messages)
        if "teal" in blob.lower() and "favorite color" in blob.lower():
            text = "Your favorite color is teal."
        elif "access my PC" in blob or "access your PC" in blob.lower() or "access my pc" in blob.lower():
            text = "You asked about adding PC access. I would not add that; I only use the Sovereign AI folder and uploads."
        else:
            text = "I do not have that in the conversation."
        return {"message": {"content": text, "tool_calls": []}}

    sa._ollama_chat = fake_chat  # type: ignore[assignment]
    sa.ge.check_ollama = lambda models: None  # type: ignore[assignment]

    with tempfile.TemporaryDirectory() as tmp:
        result = sa.run_agent(
            "What is my favorite color?",
            [],
            root=Path(tmp),
            history=[
                {"role": "user", "content": "My favorite color is teal."},
                {"role": "assistant", "content": "Nice, teal is a good color."},
                {"role": "user", "content": "What is my favorite color?"},
            ],
            memories=["Lives in Chicago."],
        )
    if not ok("teal" in (result.get("text") or "").lower(), f"agent answer uses history: {result.get('text')}"):
        failed += 1
    sent = captured[0]
    blob = " ".join(str(m.get("content") or "") for m in sent)
    if not ok("My favorite color is teal." in blob, "prior user turn is in the Ollama payload"):
        failed += 1
    if not ok("Lives in Chicago." in blob, "memories are injected into the Ollama payload"):
        failed += 1
    if not ok(sent[0]["role"] == "system" and "Sovereign" in sent[0]["content"], "system prompt still leads"):
        failed += 1

    captured.clear()
    with tempfile.TemporaryDirectory() as tmp:
        sa.run_agent("Hello there.", [], root=Path(tmp))
    # Single-turn still has the current message.
    if not ok(any(m.get("role") == "user" and "Hello there." in (m.get("content") or "") for m in captured[0]), "single-turn chat still sends the user message"):
        failed += 1
    return _finish(failed)


def main() -> int:
    failed = 0
    failed += test_trim_and_images()
    failed += test_context_and_prompt()
    failed += test_memories()
    failed += test_followup_routing()
    failed += test_agent_forwards_history()
    print("failed", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
