"""Load and wait for Open WebUI chat attachments, without sending files off the machine."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Optional

StatusFn = Callable[[str], None]


def iter_file_dicts(body: dict, files: Any) -> list[dict]:
    found: list[dict] = []
    seen: set[str] = set()
    for source in (files, body.get("files"), (body.get("metadata") or {}).get("files")):
        if not source:
            continue
        if isinstance(source, dict):
            source = [source]
        for item in source:
            if not isinstance(item, dict):
                continue
            info = item.get("file") if isinstance(item.get("file"), dict) else item
            key = str(info.get("id") or item.get("id") or info.get("path") or info.get("filename") or id(item))
            if key in seen:
                continue
            seen.add(key)
            found.append(item)
    return found


def _info(item: dict) -> dict:
    return item.get("file") if isinstance(item.get("file"), dict) else item


def file_name(item: dict) -> str:
    info = _info(item)
    return info.get("filename") or info.get("name") or item.get("name") or "document"


def file_id(item: dict) -> Optional[str]:
    info = _info(item)
    return info.get("id") or item.get("id")


def file_path(item: dict) -> Optional[Path]:
    info = _info(item)
    path = info.get("path") or item.get("path") or (info.get("meta") or {}).get("path")
    if path:
        p = Path(path)
        if p.exists():
            return p
    return None


def file_size(item: dict) -> int:
    info = _info(item)
    meta = info.get("meta") if isinstance(info.get("meta"), dict) else {}
    for v in (info.get("size"), item.get("size"), meta.get("size"), meta.get("content_length")):
        if isinstance(v, (int, float)) and v > 0:
            return int(v)
    p = file_path(item)
    if p:
        try:
            return p.stat().st_size
        except OSError:
            return 0
    return 0


def is_image_item(item: dict) -> bool:
    info = _info(item)
    name = file_name(item).lower()
    mime = ""
    meta = info.get("meta") if isinstance(info.get("meta"), dict) else {}
    mime = str(info.get("content_type") or meta.get("content_type") or meta.get("mime_type") or "").lower()
    if mime.startswith("image/"):
        return True
    return Path(name).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


def extracted_text_from_dict(item: dict) -> Optional[str]:
    info = _info(item)
    for blob in (info.get("data"), item.get("data"), (info.get("meta") or {}).get("data"), info.get("meta")):
        if isinstance(blob, dict):
            content = blob.get("content") or blob.get("text")
            if isinstance(content, str) and content.strip():
                return content
        if isinstance(blob, str) and len(blob) > 80 and " " in blob:
            return blob
    return None


def text_from_db(fid: str, data_dir: Path) -> tuple[Optional[str], Optional[str], Optional[Path]]:
    """Return (text, status, path) from the Open WebUI file table."""
    db = data_dir / "webui.db"
    if not fid or not db.exists():
        return None, None, None
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(file)").fetchall()}
            want = [c for c in ("data", "path", "filename", "meta") if c in cols]
            row = con.execute(f"SELECT {', '.join(want)} FROM file WHERE id = ?", (fid,)).fetchone()
        finally:
            con.close()
    except Exception:
        return None, None, None
    if not row:
        return None, None, None
    rec = dict(zip(want, row))
    path = Path(rec["path"]) if rec.get("path") and Path(rec["path"]).exists() else None
    status = None
    text = None
    for blob in (rec.get("data"), rec.get("meta")):
        if not blob:
            continue
        try:
            parsed = json.loads(blob) if isinstance(blob, str) else blob
        except Exception:
            parsed = None
        if isinstance(parsed, dict):
            status = parsed.get("status") or (parsed.get("data") or {}).get("status") or status
            content = parsed.get("content") or parsed.get("text")
            if not content and isinstance(parsed.get("data"), dict):
                content = parsed["data"].get("content") or parsed["data"].get("text")
            if isinstance(content, str) and content.strip():
                text = content
    return text, status, path


def collect_images(body: dict, files: Any) -> list[dict]:
    images = []
    # Chat message image_url parts
    for msg in body.get("messages") or []:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in {"image_url", "image"}:
                    images.append(part)
        if msg.get("images"):
            images.append({"images": msg["images"]})
    for item in iter_file_dicts(body, files):
        if is_image_item(item):
            images.append(item)
    return images


def load_one(item: dict, ge, data_dir: Path, on_status: StatusFn | None = None, wait_seconds: int = 180) -> dict:
    """Load one attachment. Prefer a fast local text-layer read over waiting for Docling."""
    name = file_name(item)
    path = file_path(item)
    fid = file_id(item)
    # Fast path: original file on disk (pypdf for text-layer PDFs, plain read for md/txt)
    if path and path.exists() and path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}:
        if on_status:
            on_status(f"Reading {name} from disk…")
        text, meta = ge.extract_from_path(path)
        return {"name": name, "path": path, "text": text, "meta": meta, "id": fid, "size": file_size(item)}
    # Already-extracted text
    existing = extracted_text_from_dict(item)
    if existing and ge.word_count(existing) >= 20:
        text = ge.dehyphenate(existing)
        meta = {"pages": 1, "words": ge.word_count(text), "method": "open-webui", "source": name}
        return {"name": name, "path": path, "text": text, "meta": meta, "id": fid, "size": file_size(item)}
    if fid:
        db_text, status, db_path = text_from_db(fid, data_dir)
        if db_path and db_path.exists() and db_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}:
            if on_status:
                on_status(f"Reading {name} from disk…")
            text, meta = ge.extract_from_path(db_path)
            return {"name": name, "path": db_path, "text": text, "meta": meta, "id": fid, "size": file_size(item)}
        if db_text and ge.word_count(db_text) >= 20:
            text = ge.dehyphenate(db_text)
            meta = {"pages": 1, "words": ge.word_count(text), "method": "open-webui-db", "source": name}
            return {"name": name, "path": db_path, "text": text, "meta": meta, "id": fid, "size": file_size(item)}
        # Extraction still running
        deadline = time.time() + wait_seconds
        waited = False
        while time.time() < deadline:
            if on_status:
                on_status(f"Still reading the file ({name})…")
            waited = True
            time.sleep(3)
            db_text, status, db_path = text_from_db(fid, data_dir)
            if db_path and db_path.exists() and db_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}:
                text, meta = ge.extract_from_path(db_path)
                return {"name": name, "path": db_path, "text": text, "meta": meta, "id": fid, "size": file_size(item)}
            if db_text and ge.word_count(db_text) >= 20:
                text = ge.dehyphenate(db_text)
                meta = {"pages": 1, "words": ge.word_count(text), "method": "open-webui-db", "source": name}
                return {"name": name, "path": db_path, "text": text, "meta": meta, "id": fid, "size": file_size(item)}
            if status in {"failed", "error"}:
                break
        if waited and on_status:
            on_status(f"Timed out waiting for Open WebUI to finish reading {name}.")
    raise RuntimeError(
        f"Could not read extractable text from {name}. "
        "I waited for Open WebUI's extractor and, if a file path was available, tried a direct text-layer read. "
        "This is only treated as image-only if a text-layer extraction was attempted and found almost nothing."
    )


def split_book_and_reference(docs: list[dict]) -> tuple[dict, dict]:
    """Largest file is the book; the other is the reference. Glossary-like names win as reference."""
    if len(docs) < 2:
        raise RuntimeError("Upload both the book and the glossary (or notes) in the same message.")
    def is_ref(d: dict) -> bool:
        n = (d.get("name") or "").lower()
        return bool(re.search(r"glossar|notes|reference|check", n))
    refs = [d for d in docs if is_ref(d)]
    books = [d for d in docs if d not in refs]
    if refs and books:
        book = max(books, key=lambda d: (d.get("meta") or {}).get("words") or d.get("size") or 0)
        ref = refs[0] if len(refs) == 1 else min(refs, key=lambda d: (d.get("meta") or {}).get("words") or d.get("size") or 10**18)
        return book, ref
    ordered = sorted(docs, key=lambda d: (d.get("meta") or {}).get("words") or d.get("size") or 0, reverse=True)
    return ordered[0], ordered[1]


def is_large(doc: dict) -> bool:
    words = (doc.get("meta") or {}).get("words") or 0
    pages = (doc.get("meta") or {}).get("pages") or 0
    size = doc.get("size") or 0
    name = (doc.get("name") or "").lower()
    if words >= 8000 or pages >= 20 or size >= 1_000_000:
        return True
    if Path(name).suffix.lower() == ".pdf" and (words >= 3000 or size >= 400_000):
        return True
    return False
