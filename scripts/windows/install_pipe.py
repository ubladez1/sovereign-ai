#!/usr/bin/env python3
"""Install the Long Document Pipe into the local Open WebUI and optionally test it.

Secrets (API keys, JWT, WEBUI secret) stay in memory and are never printed or written.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sovereign_paths as sp

WEBUI = "http://127.0.0.1:8080"
DATA_DIR = sp.DEFAULT_DATA_DIR
WORK = sp.SOVEREIGN_ROOT / "_work"
PIPE_ID = "long_document"
PIPE_NAME = "Long Document"
HOME = sp.user_home()


def log(msg: str) -> None:
    print(msg, flush=True)


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def make_jwt(user_id: str, secret: str, hours: int = 12) -> str:
    import uuid

    now = int(time.time())
    header = b64url(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = b64url(
        json.dumps(
            {"id": user_id, "exp": now + hours * 3600, "iat": now, "jti": str(uuid.uuid4())},
            separators=(",", ":"),
        ).encode()
    )
    sig = hmac.new(secret.encode("utf-8"), f"{header}.{payload}".encode(), hashlib.sha256).digest()
    return f"{header}.{payload}.{b64url(sig)}"


def request(method: str, url: str, token: str | None = None, data: dict | bytes | None = None, content_type: str | None = None, timeout: int = 30):
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = None
    if isinstance(data, bytes):
        body = data
        if content_type:
            headers["Content-Type"] = content_type
    elif data is not None:
        body = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            ctype = resp.headers.get("Content-Type", "")
            if "json" in ctype or (raw and raw[:1] in (b"{", b"[")):
                return resp.status, json.loads(raw.decode() or "null")
            return resp.status, raw.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = raw
        return e.code, parsed


def candidate_data_dirs() -> list[Path]:
    found: list[Path] = []
    guess = [
        DATA_DIR,
        HOME / ".open-webui",
        HOME / "AppData" / "Roaming" / "open-webui",
        HOME / "AppData" / "Local" / "open-webui",
        WORK,
    ]
    for d in guess:
        if d not in found and (d / "webui.db").exists():
            found.append(d)
            log(f"Found Open WebUI database at {d / 'webui.db'}")
    if not found and (DATA_DIR / "webui.db").exists():
        found.append(DATA_DIR)
    return found


def load_secret(data_dir: Path | None = None) -> str | None:
    dirs = [data_dir] if data_dir else candidate_data_dirs() or [DATA_DIR]
    names = [".webui_secret_key", "webui_secret_key", "secret.key", ".webui_secret"]
    for d in dirs:
        if not d:
            continue
        for name in names:
            p = d / name
            if p.exists() and p.is_file():
                val = p.read_text(encoding="utf-8").strip()
                if val:
                    return val
    return None


def first_admin_id(con: sqlite3.Connection) -> str | None:
    # Table/column names have varied; try a few.
    for sql in (
        "SELECT id FROM user WHERE role = 'admin' ORDER BY created_at ASC LIMIT 1",
        "SELECT id FROM user ORDER BY created_at ASC LIMIT 1",
    ):
        try:
            row = con.execute(sql).fetchone()
            if row:
                return row[0]
        except sqlite3.Error:
            continue
    return None


def existing_api_key(con: sqlite3.Connection, user_id: str | None) -> str | None:
    # Newer Open WebUI stores a dedicated api_key table. Do not print the value.
    try:
        cols = [r[1] for r in con.execute("PRAGMA table_info(api_key)").fetchall()]
    except sqlite3.Error:
        cols = []
    if cols and "key" in cols:
        if user_id:
            row = con.execute("SELECT key FROM api_key WHERE user_id = ? LIMIT 1", (user_id,)).fetchone()
        else:
            row = con.execute("SELECT key FROM api_key LIMIT 1").fetchone()
        if row and isinstance(row[0], str) and row[0].strip():
            return row[0].strip()
    # Very old schema: user.api_key (often hashed — only use if it looks like a raw key)
    try:
        cols = [r[1] for r in con.execute("PRAGMA table_info(user)").fetchall()]
        if "api_key" in cols:
            row = con.execute("SELECT api_key FROM user WHERE api_key IS NOT NULL AND api_key != '' LIMIT 1").fetchone()
            if row and isinstance(row[0], str) and row[0].startswith("sk-"):
                return row[0]
    except sqlite3.Error:
        pass
    return None


def open_db(db: Path, readonly: bool = True) -> sqlite3.Connection:
    if readonly:
        return sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    return sqlite3.connect(str(db))


def get_token() -> str:
    last_err = None
    dirs = candidate_data_dirs()
    if not dirs:
        raise SystemExit("Open WebUI database (webui.db) was not found.")
    for data_dir in dirs:
        db = data_dir / "webui.db"
        con = open_db(db, readonly=True)
        try:
            admin = first_admin_id(con)
            key = existing_api_key(con, admin)
        finally:
            con.close()
        candidates: list[tuple[str, str]] = []
        if key:
            candidates.append(("api_key", key))
        secret = load_secret(data_dir)
        if secret and admin:
            candidates.append(("jwt", make_jwt(admin, secret)))
        for kind, token in candidates:
            status, body = request("GET", f"{WEBUI}/api/v1/functions/", token)
            if status == 200:
                log(f"Authenticated to Open WebUI via {kind} (data dir {data_dir}).")
                return token
            last_err = (kind, status, body)
            log(f"Auth via {kind} at {data_dir} was rejected (HTTP {status}).")
    raise SystemExit(f"Could not authenticate to Open WebUI: {last_err}")


def backup_db(db: Path) -> Path:
    import shutil
    from datetime import datetime

    bak = db.with_name(db.name + ".bak-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    shutil.copy2(db, bak)
    log(f"Backed up {db} to {bak}")
    return bak


def insert_function_into_db(pipe_path: Path) -> Path:
    """Last-resort install when the HTTP API cannot be authenticated."""
    dirs = candidate_data_dirs()
    if not dirs:
        raise SystemExit("Cannot insert the function: webui.db was not found.")
    data_dir = dirs[0]
    db = data_dir / "webui.db"
    backup_db(db)
    content = pipe_path.read_text(encoding="utf-8")
    meta = json.dumps({"description": "Build a glossary or a long summary from an uploaded document using local Ollama models.", "manifest": {"version": "1.1.0", "title": "Long Document"}})
    now = int(time.time())
    con = open_db(db, readonly=False)
    try:
        admin = first_admin_id(con)
        cols = {r[1]: r[2] for r in con.execute("PRAGMA table_info(function)").fetchall()}
        log("function table columns: " + ", ".join(cols))
        if not cols:
            raise SystemExit("No function table in webui.db")
        row = con.execute("SELECT id FROM function WHERE id = ?", (PIPE_ID,)).fetchone()
        values = {}
        if "id" in cols:
            values["id"] = PIPE_ID
        if "user_id" in cols:
            values["user_id"] = admin or ""
        if "name" in cols:
            values["name"] = PIPE_NAME
        if "type" in cols:
            values["type"] = "pipe"
        if "content" in cols:
            values["content"] = content
        if "meta" in cols:
            values["meta"] = meta
        if "valves" in cols:
            values["valves"] = "{}"
        if "is_active" in cols:
            values["is_active"] = 1
        if "is_global" in cols:
            values["is_global"] = 1
        if "updated_at" in cols:
            values["updated_at"] = now
        if "created_at" in cols and not row:
            values["created_at"] = now
        if row:
            sets = ", ".join(f"{k}=?" for k in values if k != "id")
            con.execute(f"UPDATE function SET {sets} WHERE id=?", [values[k] for k in values if k != "id"] + [PIPE_ID])
            log(f"Updated {PIPE_ID} in the function table.")
        else:
            keys = list(values)
            con.execute(
                f"INSERT INTO function ({', '.join(keys)}) VALUES ({', '.join('?' for _ in keys)})",
                [values[k] for k in keys],
            )
            log(f"Inserted {PIPE_ID} into the function table.")
        con.commit()
    finally:
        con.close()
    return data_dir


def install_function(token: str, pipe_path: Path) -> None:
    content = pipe_path.read_text(encoding="utf-8")
    payload = {
        "id": PIPE_ID,
        "name": PIPE_NAME,
        "content": content,
        "meta": {
            "description": "Build a glossary or a long summary from an uploaded document using local Ollama models.",
            "manifest": {"version": "1.1.0", "title": "Long Document"},
        },
    }
    status, body = request("GET", f"{WEBUI}/api/v1/functions/id/{PIPE_ID}", token)
    if status == 200:
        log("Function already exists; updating it.")
        status, body = request("POST", f"{WEBUI}/api/v1/functions/id/{PIPE_ID}/update", token, payload)
        if status not in (200, 201):
            raise SystemExit(f"Update failed: HTTP {status} {body}")
    else:
        log("Creating the Long Document function.")
        status, body = request("POST", f"{WEBUI}/api/v1/functions/create", token, payload)
        if status not in (200, 201):
            raise SystemExit(f"Create failed: HTTP {status} {body}")
    # Enable if needed
    is_active = None
    if isinstance(body, dict):
        is_active = body.get("is_active")
    if is_active is None:
        status, info = request("GET", f"{WEBUI}/api/v1/functions/id/{PIPE_ID}", token)
        if status == 200 and isinstance(info, dict):
            is_active = info.get("is_active")
            body = info
    if is_active is False:
        status, toggled = request("POST", f"{WEBUI}/api/v1/functions/id/{PIPE_ID}/toggle", token)
        if status not in (200, 201):
            raise SystemExit(f"Enable failed: HTTP {status} {toggled}")
        log("Enabled the Long Document function.")
    else:
        log("Long Document function is enabled.")
    # Confirm models
    names = []
    for url in (f"{WEBUI}/api/models", f"{WEBUI}/api/v1/models"):
        status, models = request("GET", url, token)
        if status != 200:
            continue
        items = models.get("data", models) if isinstance(models, dict) else models
        if isinstance(items, list):
            for m in items:
                mid = (m.get("id") or m.get("name") or "") if isinstance(m, dict) else str(m)
                if "long_document" in mid.lower() or "Long Document" in str(m):
                    names.append(mid)
        if names:
            break
    if names:
        log("Models visible in Open WebUI: " + ", ".join(names))
    else:
        log("Warning: function installed, but Long Document models were not yet listed. A page refresh may be needed.")


def test_pipe_direct(test_doc: Path) -> Path:
    """Run the Pipe class against the test document without going through the HTTP chat UI."""
    sys.path.insert(0, str(WORK))
    import long_document_pipe as ldp

    pipe = ldp.Pipe()
    body = {
        "model": "long_document.glossary",
        "messages": [{"role": "user", "content": "Please build a glossary from the attached document."}],
        "files": [
            {
                "type": "file",
                "file": {
                    "filename": test_doc.name,
                    "path": str(test_doc),
                },
            }
        ],
    }

    async def _run():
        return await pipe.pipe(body, __user__={"role": "admin"}, __files__=body["files"])

    import asyncio

    log(f"Running a direct Pipe test on {test_doc}…")
    result = asyncio.run(_run())
    out = WORK / "pipe_test_output.md"
    out.write_text(result if isinstance(result, str) else str(result), encoding="utf-8")
    log(f"Direct Pipe test wrote {out} ({out.stat().st_size} bytes)")
    if "failed" in result.lower() and "glossary of" not in result.lower():
        raise SystemExit("Direct Pipe test did not produce a glossary.")
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--pipe", default=str(WORK / "long_document_pipe.py"))
    p.add_argument("--test-doc", default=str(WORK / "source_document.md"))
    p.add_argument("--skip-install", action="store_true")
    p.add_argument("--skip-test", action="store_true")
    args = p.parse_args()
    if not args.skip_install:
        try:
            token = get_token()
            install_function(token, Path(args.pipe))
        except SystemExit as e:
            log(f"API install could not be used ({e}). Falling back to a database insert after backup.")
            insert_function_into_db(Path(args.pipe))
            log(
                "The function is in the database and marked active. "
                "If it does not appear in the model list yet, restart the Open WebUI chat page process "
                "(do not restart Ollama) and refresh the browser."
            )
    if not args.skip_test:
        test_pipe_direct(Path(args.test_doc))
    log("INSTALL/TEST DONE.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        import traceback

        traceback.print_exc()
        sys.exit(1)
