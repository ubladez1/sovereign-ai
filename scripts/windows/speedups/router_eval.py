#!/usr/bin/env python3
"""Label your own chats and compare routers: rules vs rules+kNN vs rules+Bolt.

  python router_eval.py export  [--db webui.db] [--out labels.jsonl] [--limit 400]
      -> one row per user turn with "route": "" and a rules "suggested" route. Fill "route"
         with one of: chat quick web agent image files summary glossary check vision
  python router_eval.py eval --labels labels.jsonl [--bolt] [--threshold 0.55] [--test heldout.jsonl]
      -> accuracy, confusion, and how often each system routed away from chat.
         Split by conversation (every 5th conversation is the test set).
  python router_eval.py install --labels labels.jsonl
      -> copies labeled rows into open-webui-data\\lib\\router_labels.jsonl for the live router.

Reads webui.db read-only. Outputs go to Documents\\Sovereign AI\\speedups\\router.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

HOME = Path(os.environ.get("USERPROFILE") or Path.home())
DATA = Path(os.environ.get("DATA_DIR") or HOME / "open-webui-data")
OUT = Path(os.environ.get("SOVEREIGN_ROOT") or HOME / "Documents" / "Sovereign AI") / "speedups" / "router"
REPO_LIB = Path(__file__).resolve().parents[3] / "lib"
for p in (REPO_LIB, DATA / "lib"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

ROUTES = ["chat", "quick", "web", "agent", "image", "files", "summary", "glossary", "check", "vision"]


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join((c.get("text") or "") for c in content if isinstance(c, dict) and c.get("type") == "text")
    return ""


def _ordered_messages(chat: dict) -> list[dict]:
    hist = (chat.get("history") or {})
    msgs = hist.get("messages") or {}
    cur = hist.get("currentId")
    if isinstance(msgs, dict) and cur in msgs:
        chain = []
        while cur and cur in msgs:
            chain.append(msgs[cur])
            cur = msgs[cur].get("parentId")
        return list(reversed(chain))
    return chat.get("messages") or []


def _chat_message_rows(con: sqlite3.Connection) -> dict[str, list[dict]]:
    """Open WebUI 0.13+ keeps messages in the chat_message table, not in chat.chat JSON."""
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(chat_message)")}
    except sqlite3.Error:
        return {}
    if not {"chat_id", "role", "content", "parent_id"} <= cols:
        return {}
    by_chat: dict[str, list[dict]] = {}
    for cid, mid, role, content, parent, files, created in con.execute(
            "SELECT chat_id, id, role, content, parent_id, files, created_at FROM chat_message ORDER BY created_at"):
        try:
            content = json.loads(content) if isinstance(content, str) and content[:1] in "[{\"" else content
        except ValueError:
            pass
        try:
            files = json.loads(files) if isinstance(files, str) else (files or [])
        except ValueError:
            files = []
        by_chat.setdefault(cid, []).append({"id": mid, "role": role, "content": content, "parentId": parent, "files": files or []})
    return by_chat


def export(db: Path, out: Path, limit: int) -> int:
    import intent_router as ir

    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("SELECT id, chat FROM chat ORDER BY updated_at DESC").fetchall()
    table_msgs = _chat_message_rows(con)
    con.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for cid, raw in rows:
            try:
                chat = json.loads(raw) if isinstance(raw, str) else raw
            except Exception:
                continue
            prev = ""
            msgs = _ordered_messages(chat or {}) or table_msgs.get(cid, [])
            for m in msgs:
                if m.get("role") != "user":
                    continue
                text = _text(m.get("content")).strip()
                if not text:
                    continue
                files = m.get("files") or []
                docs = [{"name": (x.get("name") or (x.get("file") or {}).get("filename") or ""), "size": x.get("size") or (x.get("file") or {}).get("meta", {}).get("size") or 0}
                        for x in files if (x.get("type") or "file") != "image"]
                has_images = bool(m.get("images")) or any((x.get("type") == "image") for x in files)
                suggested = ir.rule_route(text, docs, has_images, previous_user=prev) or ""
                f.write(json.dumps({"conv": cid, "text": text[:2000], "previous_user": prev[:1000], "docs": docs,
                                    "has_images": has_images, "suggested": suggested, "route": ""}, ensure_ascii=False) + "\n")
                prev = text
                n += 1
                if n >= limit:
                    break
            if n >= limit:
                break
    print(f"wrote {n} turns to {out}. Fill the \"route\" field, then run eval.")
    return 0


def _rows(path: Path) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if r.get("route") in ROUTES]


def _is_test(conv: str) -> bool:
    return int(hashlib.md5(str(conv).encode()).hexdigest(), 16) % 5 == 0


def evaluate(path: Path, use_bolt: bool, threshold: float | None, test_path: Path | None = None) -> int:
    import intent_router as ir
    import route_knn

    rows = _rows(path)
    if test_path:  # held-out set: train on every row of --labels, score on --test
        test, train = _rows(test_path), rows
    else:
        test = [r for r in rows if _is_test(r.get("conv", ""))]
        train = [r for r in rows if not _is_test(r.get("conv", ""))]
    if not test:
        print("Need labeled rows from more conversations (no test split).")
        return 2
    seed = route_knn.load_examples([route_knn.SEED_FILE])
    knn = route_knn.KnnRouter(seed + [(r["text"], r["route"]) for r in train], threshold=threshold)
    if not knn.available:
        print(f"kNN encoder unavailable: {knn.error}")
    from doc_files import is_large

    systems = {"rules": [], "rules+knn": []}
    if use_bolt:
        systems["rules+bolt"] = []
    times = Counter()
    for r in test:
        docs = [{"name": d.get("name"), "size": d.get("size") or 0, "meta": {}} for d in r.get("docs") or []]
        ruled = ir.rule_route(r["text"], docs, r.get("has_images", False), previous_user=r.get("previous_user", ""))
        systems["rules"].append(ruled or ("vision" if r.get("has_images") else "files" if docs else "chat"))
        if ruled:
            k = ruled
        else:
            t0 = time.perf_counter()
            allowed = knn.allowed(bool(docs), any(is_large(d) for d in docs), r.get("has_images", False))
            k, _ = knn.predict(r["text"], allowed)
            times["knn_ms"] += (time.perf_counter() - t0) * 1000
            k = k or ("vision" if r.get("has_images") else "files" if docs else "chat")
        systems["rules+knn"].append(k)
        if use_bolt:
            if ruled:
                b = ruled
            else:
                t0 = time.perf_counter()
                try:
                    b = ir.bolt_classify(r["text"], docs, r.get("has_images", False))
                except Exception:
                    b = "chat"
                times["bolt_ms"] += (time.perf_counter() - t0) * 1000
            systems["rules+bolt"].append(b)
    gold = [r["route"] for r in test]
    print(f"labeled {len(rows)}; train {len(train)} + seed {len(seed)}; test {len(test)} ({'held-out file' if test_path else 'split by conversation'})")
    for name, pred in systems.items():
        acc = sum(p == g for p, g in zip(pred, gold)) / len(gold)
        conf = Counter((g, p) for p, g in zip(pred, gold) if p != g).most_common(5)
        print(f"{name:11s} accuracy {acc:.1%}  top confusions (gold->pred): {conf}")
    unruled = sum(1 for r in test if not ir.rule_route(r['text'], [], r.get('has_images', False)))
    if unruled:
        print(f"avg time per non-rule turn: kNN {times['knn_ms']/unruled:.1f} ms" + (f", Bolt {times['bolt_ms']/unruled:.0f} ms" if use_bolt else ""))
    return 0


def install(path: Path) -> int:
    rows = _rows(path)
    dst = DATA / "lib" / "router_labels.jsonl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"text": r["text"], "route": r["route"]}, ensure_ascii=False) + "\n")
    print(f"installed {len(rows)} labeled examples to {dst} (the router reloads them automatically)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--db", default=str(DATA / "webui.db"))
    e.add_argument("--out", default=str(OUT / "labels.jsonl"))
    e.add_argument("--limit", type=int, default=400)
    v = sub.add_parser("eval")
    v.add_argument("--labels", default=str(OUT / "labels.jsonl"))
    v.add_argument("--bolt", action="store_true", help="also time and score Bolt (loads Bolt; evicts Gemma)")
    v.add_argument("--threshold", type=float)
    v.add_argument("--test", help="score on this labeled file instead of a split of --labels")
    i = sub.add_parser("install")
    i.add_argument("--labels", default=str(OUT / "labels.jsonl"))
    a = ap.parse_args()
    if a.cmd == "export":
        return export(Path(a.db), Path(a.out), a.limit)
    if a.cmd == "eval":
        return evaluate(Path(a.labels), a.bolt, a.threshold, Path(a.test) if a.test else None)
    return install(Path(a.labels))


if __name__ == "__main__":
    sys.exit(main())
