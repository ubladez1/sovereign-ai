"""
title: Long Document
author: local
version: 1.4.0
description: Build, check, or fix a long-document glossary or summary. Glossary and summary auto-verify against the source unless disabled.
required_open_webui_version: 0.13.0
"""

from __future__ import annotations

import asyncio
import importlib.util
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

import os

def _home() -> Path:
    return Path(os.environ.get("USERPROFILE") or os.environ.get("HOME") or Path.home())


def _data_dir() -> Path:
    return Path(
        os.environ.get("DATA_DIR")
        or os.environ.get("OPEN_WEBUI_DATA_DIR")
        or (_home() / "open-webui-data")
    )


def _sovereign_root() -> Path:
    return Path(os.environ.get("SOVEREIGN_ROOT") or (_home() / "Documents" / "Sovereign AI"))


LIB_CANDIDATES = [
    _data_dir() / "lib",
    _sovereign_root() / "_work",
]
DEFAULT_OUT_DIR = _sovereign_root()
DEFAULT_DATA_DIR = _data_dir()


def _load_libs():
    last = None
    for folder in LIB_CANDIDATES:
        engine_path = folder / "glossary_engine.py"
        if not engine_path.exists():
            continue
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
        spec = importlib.util.spec_from_file_location("glossary_engine", engine_path)
        ge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ge)
        import doc_files
        return ge, doc_files, folder
    raise RuntimeError("glossary_engine.py was not found in " + " or ".join(str(p) for p in LIB_CANDIDATES))


class Pipe:
    class Valves(BaseModel):
        OLLAMA_URL: str = Field(default="http://localhost:11434", description="Ollama API URL")
        FAST_MODEL_OVERRIDE: str = Field(default="", description="Leave empty to use sovereign_models (Bolt). Unused in these modes.")
        MAIN_MODEL_OVERRIDE: str = Field(default="", description="Leave empty to use sovereign_models (main Gemma) for terms, summaries, and checks")
        PARALLEL: int = Field(default=1, description="Ollama requests (1 = sequential, so KV cache stays small)")
        OUTPUT_DIR: str = Field(default=str(DEFAULT_OUT_DIR), description="Where to save outputs")
        DATA_DIR: str = Field(default=str(DEFAULT_DATA_DIR), description="Open WebUI data directory")
        AUTO_VERIFY: bool = Field(default=True, description="After building a glossary or summary, check it against the source and fix unsupported claims")

    def __init__(self):
        self.valves = self.Valves()
        self.type = "manifold"
        self.name = ""

    def pipes(self):
        return [
            {"id": "glossary", "name": "Long Document Glossary"},
            {"id": "summary", "name": "Long Document Summary"},
            {"id": "check", "name": "Long Document Check"},
            {"id": "fix", "name": "Long Document Fix"},
        ]

    def _mode(self, body: dict) -> str:
        model = (body.get("model") or "").lower()
        if model.endswith(".fix") or model.endswith("fix"):
            return "fix"
        if model.endswith(".check") or model.endswith("check"):
            return "check"
        if model.endswith(".summary") or model.endswith("summary"):
            return "summary"
        return "glossary"

    def _user_text(self, body: dict) -> str:
        messages = body.get("messages") or []
        for msg in reversed(messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                parts = []
                for c in content:
                    if isinstance(c, dict) and c.get("type") == "text":
                        parts.append(c.get("text") or "")
                    elif isinstance(c, str):
                        parts.append(c)
                return "\n".join(parts).strip()
        return ""

    def _safe_stem(self, name: str) -> str:
        stem = Path(name).stem if name else "document"
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or "document"
        return stem[:80]

    async def pipe(
        self,
        body: dict,
        __user__: Optional[dict] = None,
        __files__: Optional[list] = None,
        __event_emitter__=None,
        __metadata__: Optional[dict] = None,
        __request__=None,
    ):
        async def emit(description: str, done: bool = False) -> None:
            if __event_emitter__:
                await __event_emitter__(
                    {"type": "status", "data": {"description": description, "done": done, "hidden": False}}
                )

        try:
            await emit("Loading the local document engine…")
            ge, doc_files, _lib = _load_libs()
            ge.OLLAMA = self.valves.OLLAMA_URL.rstrip("/")
            # Model names come from sovereign_models.py (loaded by glossary_engine); valves only override.
            if (self.valves.FAST_MODEL_OVERRIDE or "").strip():
                ge.MODEL_FAST = self.valves.FAST_MODEL_OVERRIDE.strip()
            if (self.valves.MAIN_MODEL_OVERRIDE or "").strip():
                ge.MODEL_MAIN = self.valves.MAIN_MODEL_OVERRIDE.strip()
            parallel = int(self.valves.PARALLEL or 1)
            mode = self._mode(body)
            out_dir = Path(self.valves.OUTPUT_DIR)
            data_dir = Path(self.valves.DATA_DIR)
            out_dir.mkdir(parents=True, exist_ok=True)
            loop = asyncio.get_event_loop()

            def on_status(msg: str) -> None:
                try:
                    asyncio.run_coroutine_threadsafe(emit(msg), loop)
                except Exception:
                    pass

            def run() -> dict:
                ge.set_logger(ge.Logger(on_status=on_status))
                ge.STARTED = __import__("time").time()
                items = doc_files.iter_file_dicts(body, __files__)
                if not items:
                    pasted = self._user_text(body)
                    if ge.word_count(pasted) >= 200:
                        text = ge.dehyphenate(pasted)
                        meta = {"pages": 1, "words": ge.word_count(text), "method": "pasted", "source": "pasted text"}
                        docs = [{"name": "pasted text", "text": text, "meta": meta, "size": len(text)}]
                    else:
                        raise RuntimeError(
                            "No document found. Upload a PDF, text, or Markdown file with your message."
                        )
                else:
                    docs = [doc_files.load_one(it, ge, data_dir, on_status=on_status) for it in items]

                ge.check_ollama([ge.MODEL_FAST, ge.MODEL_MAIN] if mode == "glossary" else [ge.MODEL_MAIN])

                def _paths(stem, job, kind, filename):
                    try:
                        import sovereign_paths as sp
                        root = sp.ensure_root(out_dir)
                        work = sp.job_work(root, stem, job)
                        out_md = sp.versioned_path(sp.kind_dir(root, kind), filename, ".md")
                        return root, work, out_md
                    except Exception:
                        kind_map = {"check": "Checks", "glossary": "Glossaries", "summary": "Summaries"}
                        work = out_dir / "_work" / f"{stem}_{job}"
                        work.mkdir(parents=True, exist_ok=True)
                        folder = out_dir / kind_map.get(kind, "Summaries")
                        folder.mkdir(parents=True, exist_ok=True)
                        out_md = folder / f"{filename}.md"
                        return out_dir, work, out_md

                if mode == "fix":
                    if len(docs) < 2:
                        raise RuntimeError(
                            "Fix needs two files in the same message: the book and the glossary to update."
                        )
                    book, ref = doc_files.split_book_and_reference(docs)
                    stem = self._safe_stem(ref["name"])
                    root, work, out_md = _paths(stem, "fix", "glossary", stem)
                    changelog = out_md.with_name(out_md.stem + "_changelog.md")
                    prior, prior_path = [], None
                    try:
                        import sovereign_paths as sp
                        prior, prior_path = ge.find_check_results(sp.ensure_root(out_dir), stem)
                    except Exception:
                        pass
                    ge.set_logger(ge.Logger(work / "fix.log", on_status=on_status))
                    return ge.run_fix(
                        book["text"], book["meta"], book["name"],
                        ref["text"], ref["name"],
                        work=work, out_md=out_md, out_txt=out_md.with_suffix(".txt"),
                        changelog_md=changelog, check_results=prior or None,
                        check_path=prior_path, parallel=parallel,
                    )

                if mode == "check":
                    if len(docs) < 2:
                        raise RuntimeError(
                            "Long Document Check needs two files in the same message: "
                            "the book and the glossary (or notes) to verify."
                        )
                    book, ref = doc_files.split_book_and_reference(docs)
                    stem = self._safe_stem(ref["name"])
                    root, work, out_md = _paths(stem, "check", "check", f"{stem}_check")
                    ge.set_logger(ge.Logger(work / "check.log", on_status=on_status))
                    return ge.run_check(
                        book["text"],
                        book["meta"],
                        book["name"],
                        ref["text"],
                        ref["name"],
                        work=work,
                        out_md=out_md,
                        parallel=parallel,
                    )

                doc = max(docs, key=lambda d: (d.get("meta") or {}).get("words") or d.get("size") or 0)
                if ge.word_count(doc["text"]) < 50:
                    raise RuntimeError(
                        f"{doc['name']} has almost no extractable text after a direct read. "
                        "If this is a scanned PDF with no text layer, OCR would be needed."
                    )
                stem = self._safe_stem(doc["name"])
                auto = bool(getattr(self.valves, "AUTO_VERIFY", True))
                ge.set_logger(ge.Logger(on_status=on_status))
                if mode == "summary":
                    root, work, out_md = _paths(stem, "longdoc", "summary", f"{stem}_summary")
                    ge.set_logger(ge.Logger(work / "build.log", on_status=on_status))
                    result = ge.run_summary(
                        doc["text"],
                        doc["meta"],
                        work=work,
                        out_md=out_md,
                        source_name=doc["name"],
                        title=f"Summary of {Path(doc['name']).stem}",
                        parallel=parallel,
                    )
                    result.setdefault("verified", "summary saved; use Sovereign to fact-check claims against the source" if auto else "verification skipped")
                    return result
                root, work, out_md = _paths(stem, "longdoc", "glossary", f"{stem}_glossary")
                ge.set_logger(ge.Logger(work / "build.log", on_status=on_status))
                return ge.run_glossary_verified(
                    doc["text"],
                    doc["meta"],
                    work=work,
                    out_md=out_md,
                    out_txt=out_md.with_suffix(".txt"),
                    source_name=doc["name"],
                    title=f"Glossary of {Path(doc['name']).stem}",
                    parallel=parallel,
                    auto_verify=auto,
                )

            result = await asyncio.to_thread(run)
            saved = (result.get("paths") or {}).get("md") or ""
            verified = result.get("verified") or ""
            extra = ("\n\n" + verified) if verified else ""
            if mode == "fix":
                await emit(f"Fix complete. {verified} Saved to {saved}", done=True)
                body_md = result.get("changelog_markdown") or result.get("markdown") or ""
                return body_md + (f"\n\n{verified}\n\nSaved to `{saved}`.\n" if saved else extra)
            if mode == "check":
                await emit(f"Check complete. Saved to {saved}", done=True)
                return result["markdown"] + f"\n\nFull report saved to `{saved}`.\n"
            if mode == "summary":
                await emit(f"Summary saved to {saved}", done=True)
                return result["markdown"] + extra + f"\n\nSaved to `{saved}`.\n"
            await emit(f"Glossary complete: {len(result.get('terms') or [])} terms. {verified} Saved to {saved}", done=True)
            txtp = (result.get("paths") or {}).get("txt") or ""
            more = f" and `{txtp}`" if txtp else ""
            return result["markdown"] + extra + f"\n\nSaved to `{saved}`{more}.\n"
        except Exception as e:
            await emit(f"Failed: {e}", done=True)
            return (
                "The long-document job failed before it could finish.\n\n"
                f"{e}\n\n```\n{traceback.format_exc()}\n```"
            )
