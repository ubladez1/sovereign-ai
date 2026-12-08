#!/usr/bin/env python3
"""Apply (or show) Open WebUI 0.13.x RAG settings and model context params.

  python owui_settings.py show
  python owui_settings.py apply-rag   [--db PATH]   # API if OPEN_WEBUI_API_KEY is set, else DB (backup first)
  python owui_settings.py set-ctx --num-ctx 16384 --models gemma4:26b-a4b-it-qat,... [--db PATH]

DB edits must run while Open WebUI is STOPPED (the deploy script handles that); Open WebUI
reads the config row at start-up. A timestamped copy of webui.db is made before any write.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path

HOME = Path(os.environ.get("USERPROFILE") or Path.home())
DB = Path(os.environ.get("DATA_DIR") or HOME / "open-webui-data") / "webui.db"
BACKUPS = Path(os.environ.get("SOVEREIGN_ROOT") or HOME / "Documents" / "Sovereign AI") / "speedups" / "backups"
OWUI = os.environ.get("OPEN_WEBUI_URL", "http://127.0.0.1:8080").rstrip("/")
OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")

# Persistent-config paths inside the `config` row (Open WebUI 0.13.x).
RAG = {
    "rag.text_splitter": "token",
    "rag.chunk_size": 768,
    "rag.chunk_overlap": 96,
    "rag.embedding_engine": "ollama",
    "rag.embedding_model": "nomic-embed-text",
    "rag.ollama.base_url": OLLAMA,
    "rag.embedding_query_prefix": "search_query: ",
    "rag.embedding_content_prefix": "search_document: ",
    "rag.enable_hybrid_search": True,
    "rag.reranking_engine": "",
    "rag.reranking_model": "ibm-granite/granite-embedding-reranker-english-r2",
    "rag.top_k": 30,
    "rag.top_k_reranker": 5,
    "rag.relevance_threshold": 0.0,
    "rag.full_context": False,
}
# API names for the same settings (POST /api/v1/retrieval/config/update).
API_FORM = {
    "TEXT_SPLITTER": "token", "CHUNK_SIZE": 768, "CHUNK_OVERLAP": 96,
    "ENABLE_RAG_HYBRID_SEARCH": True, "TOP_K": 30, "TOP_K_RERANKER": 5, "RELEVANCE_THRESHOLD": 0.0,
    "RAG_FULL_CONTEXT": False, "RAG_RERANKING_MODEL": RAG["rag.reranking_model"], "RAG_RERANKING_ENGINE": "",
}
EMBED_FORM = {"embedding_engine": "ollama", "embedding_model": "nomic-embed-text", "ollama_config": {"url": OLLAMA, "key": ""}}


def backup(db: Path) -> Path:
    BACKUPS.mkdir(parents=True, exist_ok=True)
    dst = BACKUPS / f"webui-{time.strftime('%Y%m%d-%H%M%S')}.db"
    src = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    out = sqlite3.connect(str(dst))
    src.backup(out)
    out.close()
    src.close()
    print(f"backed up {db} -> {dst}")
    return dst


def _get(d: dict, path: str):
    cur = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _set(d: dict, path: str, value) -> None:
    parts = path.split(".")
    cur = d
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def _config_cols(con) -> set[str]:
    return {r[1] for r in con.execute("PRAGMA table_info(config)").fetchall()}


def read_config(db: Path) -> tuple[int | str | None, dict]:
    """Return (row id or "kv", nested dict). Supports the old single JSON row and the
    0.13.x key/value table (one row per dotted key)."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        cols = _config_cols(con)
        if "key" in cols and "value" in cols:
            cfg: dict = {}
            for k, v in con.execute("SELECT key, value FROM config").fetchall():
                try:
                    _set(cfg, k, json.loads(v) if isinstance(v, str) else v)
                except Exception:
                    pass
            return "kv", cfg
        row = con.execute("SELECT id, data FROM config ORDER BY id DESC LIMIT 1").fetchone()
    finally:
        con.close()
    if not row:
        return None, {}
    data = row[1]
    return row[0], (json.loads(data) if isinstance(data, str) else (data or {}))


def show(db: Path) -> int:
    _, cfg = read_config(db)
    for k, want in RAG.items():
        have = _get(cfg, k)
        print(f"{'OK  ' if have == want else 'DIFF'} {k}: {have!r} (target {want!r})")
    return 0


def api(method: str, path: str, data=None):
    key = os.environ.get("OPEN_WEBUI_API_KEY", "")
    req = urllib.request.Request(f"{OWUI}{path}", data=json.dumps(data).encode() if data is not None else None, method=method,
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode() or "{}")


def apply_api() -> bool:
    if not os.environ.get("OPEN_WEBUI_API_KEY"):
        return False
    try:
        api("POST", "/api/v1/retrieval/embedding/update", EMBED_FORM)
        api("POST", "/api/v1/retrieval/config/update", API_FORM)
        got = api("GET", "/api/v1/retrieval/config")
        ok = (got.get("TOP_K") == 30 and got.get("TOP_K_RERANKER") == 5 and got.get("ENABLE_RAG_HYBRID_SEARCH") is True
              and got.get("CHUNK_SIZE") == 768 and got.get("CHUNK_OVERLAP") == 96)
        emb = api("GET", "/api/v1/retrieval/embedding")
        ok = ok and emb.get("embedding_model") == "nomic-embed-text"
        print("API apply verified" if ok else f"API apply did not verify: {json.dumps(got)[:400]}")
        return ok
    except Exception as e:
        print(f"API apply failed ({type(e).__name__}: {e}); falling back to the database")
        return False


def apply_db(db: Path) -> int:
    backup(db)
    cid, cfg = read_config(db)
    if cid is None:
        print("No config row in webui.db; set these in Admin > Settings > Documents instead.")
        return 2
    if cid == "kv":
        con = sqlite3.connect(str(db))
        try:
            for k, v in RAG.items():
                val = json.dumps(v)
                if con.execute("SELECT 1 FROM config WHERE key = ?", (k,)).fetchone():
                    con.execute("UPDATE config SET value = ?, updated_at = ? WHERE key = ?", (val, int(time.time()), k))
                else:
                    con.execute("INSERT INTO config (key, value, updated_at) VALUES (?, ?, ?)", (k, val, int(time.time())))
            con.commit()
        finally:
            con.close()
        print("RAG settings written to webui.db (start Open WebUI to load them)")
        return show(db)
    for k, v in RAG.items():
        _set(cfg, k, v)
    con = sqlite3.connect(str(db))
    try:
        con.execute("UPDATE config SET data = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?", (json.dumps(cfg), cid))
        con.commit()
    except sqlite3.OperationalError:
        con.execute("UPDATE config SET data = ? WHERE id = ?", (json.dumps(cfg), cid))
        con.commit()
    finally:
        con.close()
    print("RAG settings written to webui.db (start Open WebUI to load them)")
    return show(db)


def set_ctx(db: Path, num_ctx: int, models: list[str]) -> int:
    backup(db)
    con = sqlite3.connect(str(db))
    changed = 0
    try:
        rows = con.execute("SELECT id, base_model_id, params FROM model").fetchall()
        for mid, base, params in rows:
            if mid not in models and base not in models:
                continue
            p = json.loads(params) if isinstance(params, str) and params else (params or {})
            if p.get("num_ctx") != num_ctx:
                p["num_ctx"] = num_ctx
                con.execute("UPDATE model SET params = ? WHERE id = ?", (json.dumps(p), mid))
                changed += 1
            print(f"model {mid} (base {base}): num_ctx={num_ctx}")
        con.commit()
    finally:
        con.close()
    if not changed:
        print("No Open WebUI model entries needed a change (raw Ollama models use OLLAMA_CONTEXT_LENGTH; the Sovereign pipe sends num_ctx itself).")
    return 0


def _title(text: str) -> str:
    import re

    m = re.search(r"^title:\s*(.+)$", text, re.M)
    return m.group(1).strip() if m else ""


def update_functions(db: Path, files: list[Path]) -> int:
    """Replace the code of installed Open WebUI functions whose title matches (valves are kept)."""
    backup(db)
    con = sqlite3.connect(str(db))
    try:
        rows = con.execute("SELECT id, content FROM function").fetchall()
        for f in files:
            code = f.read_text(encoding="utf-8")
            want = _title(code)
            hits = [rid for rid, content in rows if _title(content or "") == want]
            if not hits:
                print(f"no installed function titled {want!r}; import {f.name} in Admin > Functions")
                continue
            for rid in hits:
                con.execute("UPDATE function SET content = ?, updated_at = ? WHERE id = ?", (code, int(time.time()), rid))
                print(f"updated function {rid} from {f.name}")
        con.commit()
    finally:
        con.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["show", "apply-rag", "set-ctx", "backup", "update-functions"])
    ap.add_argument("--files", nargs="*", default=[])
    ap.add_argument("--db", default=str(DB))
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--models", default="")
    a = ap.parse_args()
    db = Path(a.db)
    if not db.exists():
        print(f"webui.db not found at {db}")
        return 2
    if a.cmd == "show":
        return show(db)
    if a.cmd == "backup":
        backup(db)
        return 0
    if a.cmd == "apply-rag":
        return 0 if apply_api() else apply_db(db)
    if a.cmd == "update-functions":
        return update_functions(db, [Path(f) for f in a.files])
    return set_ctx(db, a.num_ctx, [m for m in a.models.split(",") if m])


if __name__ == "__main__":
    sys.exit(main())
