"""End-to-end Sovereign route tests through Open WebUI. Never prints tokens or secrets."""
from __future__ import annotations

import json
import sqlite3
import time
import urllib.request
from datetime import datetime, timedelta, timezone
import sys
from pathlib import Path

import jwt

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sovereign_paths as sp
SECRET = sp.AISTACK_DIR / ".webui_secret_key"
DB = sp.DEFAULT_DATA_DIR / "webui.db"
BASE = "http://127.0.0.1:8080"


def token() -> str:
    secret = SECRET.read_text(encoding="utf-8").strip()
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    uid = con.execute("SELECT id FROM user LIMIT 1").fetchone()[0]
    stamp = con.execute("SELECT session_stamp FROM auth WHERE id=?", (uid,)).fetchone()[0]
    con.close()
    payload = {
        "id": uid,
        "typ": "session",
        "session_stamp": stamp,
        "exp": datetime.now(timezone.utc) + timedelta(minutes=30),
        "iat": datetime.now(timezone.utc),
    }
    t = jwt.encode(payload, secret, algorithm="HS256")
    return t.decode() if isinstance(t, bytes) else t


def post(path: str, body: dict, tok: str, timeout: int = 180):
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        BASE + path,
        data=data,
        method="POST",
        headers={
            "Authorization": "Bearer " + tok,
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, json.loads(raw.decode() or "null")
    except Exception as e:
        body_txt = ""
        code = getattr(e, "code", 0) or 0
        if hasattr(e, "read"):
            try:
                body_txt = e.read().decode("utf-8", errors="replace")[:800]
            except Exception:
                pass
        return code, {"error": str(e), "body": body_txt}


def extract_text(resp) -> str:
    if not isinstance(resp, dict):
        return str(resp)[:1000]
    # OpenAI-style
    choices = resp.get("choices")
    if choices:
        msg = (choices[0] or {}).get("message") or {}
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = " ".join(
                (c.get("text") or "") if isinstance(c, dict) else str(c) for c in content
            )
        return str(content)
    # OWUI chat
    if resp.get("content"):
        return str(resp["content"])
    return json.dumps(resp)[:1000]


def main():
    tok = token()
    cases = [
        ("quick", "What is 2+2?"),
        ("web", "What is the weather in Chicago today?"),
        ("agent", "Make a step-by-step plan to organize a research notebook."),
        ("chat", "Explain in two short paragraphs how a glossary helps a reader."),
    ]
    for want, prompt in cases:
        t0 = time.time()
        # Try the OpenAI-compatible endpoint first
        st, data = post(
            "/api/chat/completions",
            {
                "model": "sovereign",
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            },
            tok,
            timeout=300,
        )
        elapsed = round(time.time() - t0, 1)
        text = extract_text(data)
        head = text.replace("\n", " / ")[:400]
        print(f"CASE {want} http={st} {elapsed}s")
        print("  HEAD:", head)
        # Route line should be at the start: *Route: ...*
        route_line = ""
        for line in text.splitlines():
            if "Route:" in line:
                route_line = line.strip()
                break
        print("  ROUTE_LINE:", route_line or "(none)")
        print()


if __name__ == "__main__":
    main()
