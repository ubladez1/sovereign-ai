"""Sovereign agent loop: plan, call tools, verify, save. No shell access."""

from __future__ import annotations

import json
import re
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any, Callable

import glossary_engine as ge
import image_gen
import llm_backend
import sovereign_models as models
import sovereign_paths as paths
from intent_router import web_search as do_web_search

StatusFn = Callable[[str], None]
ConfirmFn = Callable[[str, str], bool]

DEFAULT_AGENT_MODEL = models.main_model()
FALLBACK_AGENT_MODEL = models.lightning_model()
MAX_STEPS = 16
MAX_TOOL_CHARS = 12000
KEEP_FULL_OBSERVATIONS = 2      # newest tool results kept verbatim; older ones are masked
MAX_REPEAT_BLOCKS = 3           # repeated identical failed calls before we force a final answer

SYSTEM_PROMPT = """You are Sovereign, a local general-purpose assistant running entirely on this machine. Be honest about that: you are a local AI on the user's PC, not a cloud assistant and not a person.

You have the full conversation in context. Use prior turns to resolve follow-ups such as "do that" or "add that capability." If a request is still truly ambiguous after reading the conversation, ask one short clarifying question. Otherwise proceed.

Style:
- Warm, concise, and direct. Lead with the answer. Use plain words. No filler and no preamble.
- If you cannot do something, say so plainly and say what would be needed.
- You cannot run a shell, open other apps, or read or write files outside the Sovereign AI folder and files the user uploaded in this chat. You cannot access the rest of the computer.

How you work:
- For anything multi-step, plan internally and use tools. Do not ask permission for reversible actions such as reading, searching, or writing a new versioned file.
- Prefer tools over guessing. Answer only from evidence you have read with tools or from this conversation. Cite page or section references from document tool results.
- After drafting a glossary, list, timeline, summary, or similar from a source, verify claims against the source (search_document or check_glossary) and self-correct (fix_glossary or edit_file) before you finish.
- If something is not in the document, say "not in the document". Never invent names, events, or facts.
- Save finished work under the Sovereign AI folder in the right subfolder (Glossaries, Summaries, Checks, Images) with write_file. Writes are versioned and will not overwrite originals.
- Report what you did: tools used, files saved, and when you verified a list, a short line like "verified: X supported, Y corrected, Z removed".
- Prefer building-block tools (build_glossary, check_glossary, fix_glossary) when they fit the request. check_glossary is only for glossaries or term/definition lists, not for timelines or prose. For a timeline or narrative, verify claims with search_document. If a verification pass still has problems after at most two revisions, stop, save the best version, and report what remains unverified. Do not keep rewriting in a loop. Otherwise use run_long_task, search_document, read_file, and write_file.
- Never claim a file is unreadable while you still need to read it. Call read_file or report that extraction failed.
- When the user asks to fix or update a glossary from a prior check, use the saved check results if they exist; do not redo work by hand.
- If memories about the user are provided, treat them as lasting facts the user wanted you to remember. Use them when relevant. Do not invent memories.
"""

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List uploaded files in this chat and files already saved under the Sovereign AI folder.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read an uploaded file or a file under Sovereign AI. Optionally limit to a page or section range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File name or path"},
                    "start_page": {"type": "integer", "description": "First page (inclusive), if the file has pages"},
                    "end_page": {"type": "integer", "description": "Last page (inclusive)"},
                    "section": {"type": "integer", "description": "1-based chunk/section number"},
                    "max_chars": {"type": "integer", "description": "Maximum characters to return (default 8000)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_document",
            "description": "Search an uploaded document or saved file. Returns quoted passages with page or section references. Modes: keyword, fuzzy, or embedding (falls back if embeddings are unavailable).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "path": {"type": "string", "description": "File to search. Defaults to the largest uploaded document."},
                    "mode": {"type": "string", "enum": ["keyword", "fuzzy", "embedding"], "description": "Search mode"},
                    "max_results": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_long_task",
            "description": "Map an instruction over every section of a long document and combine the results. Use for a timeline, character list, style notes, or any whole-book pass that has no more specific tool.",
            "parameters": {
                "type": "object",
                "properties": {
                    "instruction": {"type": "string", "description": "What to extract or judge in each section"},
                    "path": {"type": "string", "description": "Document to process. Defaults to the largest upload."},
                    "output_name": {"type": "string", "description": "Optional filename stem to save under Summaries"},
                },
                "required": ["instruction"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a new file under Documents/Sovereign AI. Will not overwrite an existing file; a version suffix is added instead. Use subfolders Glossaries, Summaries, Checks, or Images.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path, e.g. Summaries/project_timeline.md"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace text in a file under Sovereign AI and save a versioned copy. Never overwrites the original.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current information. Use only when the answer depends on the internet.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_image",
            "description": "Generate an image with local FLUX.1 schnell via ComfyUI. Unloads Ollama first and frees the GPU after. The picture is saved under Sovereign AI/Images.",
            "parameters": {
                "type": "object",
                "properties": {"prompt": {"type": "string"}},
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "build_glossary",
            "description": "Build a glossary from a long document with the local glossary engine, then automatically check it against the source and fix unsupported entries.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Document to gloss. Defaults to the largest upload."},
                    "auto_verify": {"type": "boolean", "description": "Run check+fix after building (default true)"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_glossary",
            "description": "Check a glossary or notes file against a book and save a report under Checks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "book_path": {"type": "string"},
                    "glossary_path": {"type": "string"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fix_glossary",
            "description": "Rewrite unsupported glossary entries strictly from book passages using a prior check report when one exists. Saves a versioned glossary and a changelog under Glossaries. Never overwrites the original.",
            "parameters": {
                "type": "object",
                "properties": {
                    "book_path": {"type": "string"},
                    "glossary_path": {"type": "string"},
                    "check_path": {"type": "string", "description": "Optional saved check report or results.json"},
                },
                "required": [],
            },
        },
    },
]


class AgentContext:
    def __init__(
        self,
        root: Path,
        uploads: list[dict[str, Any]],
        on_status: StatusFn | None = None,
        parallel: int = 1,
        confirm: ConfirmFn | None = None,
        unattended: bool = False,
    ):
        self.root = paths.ensure_root(root)
        # Approval: confirm(title, message) -> bool, from Open WebUI's __event_call__.
        # None (no dialog available) or unattended=True means gated actions are refused.
        self.confirm = confirm
        self.unattended = bool(unattended)
        self.extra_tools: dict[str, Callable[..., str]] = {}
        self.gates: dict[str, str] = {}
        self.uploads = list(uploads or [])
        self.on_status = on_status
        self.parallel = max(1, int(parallel or 1))
        self.chunks_cache: dict[str, list[dict[str, Any]]] = {}
        self.embed_available: bool | None = None
        self.embed_model: str | None = None
        self.upload_paths: list[Path] = []
        for doc in self.uploads:
            src = (doc.get("meta") or {}).get("source") or doc.get("path") or ""
            if src:
                try:
                    self.upload_paths.append(Path(src))
                except Exception:
                    pass

    def emit(self, msg: str) -> None:
        if self.on_status:
            try:
                self.on_status(msg)
            except Exception:
                pass

    def find_upload(self, name: str | None, prefer_largest: bool = False) -> dict[str, Any] | None:
        if not self.uploads:
            return None
        if not name or prefer_largest and not name:
            return max(self.uploads, key=lambda d: (d.get("meta") or {}).get("words") or d.get("size") or 0)
        needle = Path(name).name.lower()
        stem = Path(name).stem.lower()
        for d in self.uploads:
            n = (d.get("name") or "").lower()
            if n == needle or Path(n).stem.lower() == stem or needle in n:
                return d
        # Also allow matching a saved Sovereign file that was loaded as an upload
        return None

    def largest_upload(self) -> dict[str, Any] | None:
        if not self.uploads:
            return None
        return max(self.uploads, key=lambda d: (d.get("meta") or {}).get("words") or d.get("size") or 0)


def _ollama_chat(model: str, messages: list[dict], tools: list | None, timeout: int = 600) -> dict[str, Any]:
    """One agent turn through llm_backend (Ollama, or llama-server when configured)."""
    last_err: Exception | None = None
    for attempt in range(1, 5):
        try:
            return llm_backend.chat(model, messages, tools, temperature=0.2, keep_alive=models.keep_alive(), timeout=timeout)
        except Exception as e:
            last_err = e
            if attempt >= 4:
                break
            wait = (5, 10, 15, 20)[attempt - 1]
            ge.log(f"  agent chat attempt {attempt} failed: {e}. Retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Model chat failed: {last_err}")


def _chunks_for(ctx: AgentContext, doc: dict[str, Any]) -> list[dict[str, Any]]:
    key = doc.get("name") or "document"
    if key in ctx.chunks_cache:
        return ctx.chunks_cache[key]
    text = doc.get("text") or ""
    chunks = ge.split_chunks(text)
    ctx.chunks_cache[key] = chunks
    return chunks


def _load_doc(ctx: AgentContext, path: str | None, default_largest: bool = True) -> dict[str, Any]:
    if path:
        up = ctx.find_upload(path)
        if up:
            return up
        # Saved file under Sovereign AI
        try:
            p = paths.resolve_under(ctx.root, path)
        except PermissionError:
            # Maybe a bare filename of an upload
            up = ctx.find_upload(path)
            if up:
                return up
            raise
        if not p.exists():
            # try filename match under root
            matches = list(ctx.root.rglob(Path(path).name))
            if len(matches) == 1:
                p = matches[0]
            elif not matches:
                raise FileNotFoundError(f"File not found: {path}")
        if not paths.is_allowed_read(p, ctx.upload_paths):
            raise PermissionError(f"Cannot read {path}")
        text, meta = ge.extract_from_path(p)
        return {"name": p.name, "text": text, "meta": meta, "path": str(p), "size": p.stat().st_size}
    if default_largest:
        doc = ctx.largest_upload()
        if doc:
            return doc
    raise FileNotFoundError("No document is available. Upload a file or pass a path under Sovereign AI.")


def _page_slice(text: str, start_page: int | None, end_page: int | None) -> str:
    if not start_page and not end_page:
        return text
    if "<<<PAGE_" not in text:
        return text
    parts = re.split(r"(<<<PAGE_(\d+)>>>)", text)
    # parts: preamble, marker, num, body, marker, num, body...
    out = []
    current = 0
    i = 0
    while i < len(parts):
        chunk = parts[i]
        if chunk.startswith("<<<PAGE_") and i + 1 < len(parts):
            try:
                current = int(parts[i + 1])
            except ValueError:
                current = current
            i += 2
            continue
        if start_page and current and current < start_page:
            i += 1
            continue
        if end_page and current and current > end_page:
            i += 1
            continue
        if chunk.startswith("<<<PAGE_"):
            i += 1
            continue
        if current:
            out.append(f"[Page {current}]\n{chunk}")
        else:
            out.append(chunk)
        i += 1
    return "\n".join(out).strip() or text


def tool_list_files(ctx: AgentContext, **_kw) -> str:
    lines = ["Uploaded in this chat:"]
    if ctx.uploads:
        for d in ctx.uploads:
            meta = d.get("meta") or {}
            words = meta.get("words", "?")
            pages = meta.get("pages")
            extra = f", {pages} pages" if pages else ""
            lines.append(f"- {d.get('name')} ({words} words{extra})")
    else:
        lines.append("- (none)")
    lines.append("")
    lines.append(f"Sovereign AI folder ({ctx.root}):")
    for sub in tuple(paths.SUBDIRS) + tuple(paths.LISTED_BOT_DIRS):
        folder = ctx.root / sub
        if not folder.exists():
            continue
        if sub == "_work":
            kids = [p.name + "/" for p in folder.iterdir() if p.is_dir()]
            lines.append(f"- _work/ ({len(kids)} job folders)")
            for name in kids[:20]:
                lines.append(f"    {name}")
            continue
        files = sorted([p for p in folder.rglob("*") if p.is_file()])
        lines.append(f"- {sub}/ ({len(files)} files)")
        for p in files[:30]:
            rel = p.relative_to(ctx.root)
            lines.append(f"    {rel} ({p.stat().st_size} bytes)")
        if len(files) > 30:
            lines.append(f"    … {len(files) - 30} more")
    return "\n".join(lines)


def tool_read_file(ctx: AgentContext, path: str, start_page: int | None = None, end_page: int | None = None, section: int | None = None, max_chars: int = 8000, **_kw) -> str:
    doc = _load_doc(ctx, path, default_largest=False)
    text = doc.get("text") or ""
    if section:
        chunks = _chunks_for(ctx, doc)
        if section < 1 or section > len(chunks):
            return f"Section {section} is out of range. This document has {len(chunks)} sections."
        ch = chunks[section - 1]
        body = ch.get("text") or ""
        return f"{doc['name']} section {section} (words {ch.get('start_word')}-{ch.get('end_word')}):\n\n{body[:max_chars]}"
    text = _page_slice(text, start_page, end_page)
    header = doc["name"]
    if start_page or end_page:
        header += f" pages {start_page or '?'}–{end_page or '?'}"
    if len(text) > max_chars:
        return f"{header} (truncated to {max_chars} of {len(text)} characters):\n\n{text[:max_chars]}\n\n[truncated]"
    if not text.strip():
        return f"{header} has no extractable text."
    return f"{header}:\n\n{text}"


def _keyword_hits(query: str, chunks: list[dict[str, Any]], fuzzy: bool, limit: int) -> list[str]:
    hits = []
    if fuzzy:
        passages, ref = ge.gather_passages(query, chunks, [])
        if passages:
            hits.append(passages)
        # also try fuzzy token variants via sequence matcher on windows later
    pats = [re.compile(r"\b" + re.escape(query) + r"\b", re.I)]
    if fuzzy:
        compact = re.sub(r"[^A-Za-z0-9]+", "", query)
        if len(compact) >= 4:
            pats.append(re.compile(re.escape(compact), re.I))
    used = set()
    for ch in chunks:
        text = ch.get("text") or ""
        for pat in pats:
            m = pat.search(text)
            if not m:
                continue
            key = (ch.get("id"), m.start())
            if key in used:
                continue
            used.add(key)
            words = re.findall(r"\S+", text)
            prefix = text[: m.start()]
            start_w = max(len(re.findall(r"\S+", prefix)) - 60, 0)
            window = " ".join(words[start_w : start_w + 160])
            window = re.sub(r"<<<PAGE_(\d+)>>>", r"[Page \1]", window)
            page = None
            try:
                page = ge.page_near(text, m.start())
            except Exception:
                page = None
            if page:
                ref = f"Section {ch.get('id')}, page {page}"
            else:
                ref = f"Section {ch.get('id')}"
            hits.append(f"[{ref}]\n{window}")
            if len(hits) >= limit:
                return hits
            break
    return hits[:limit]


def _embedding_hits(query: str, chunks: list[dict[str, Any]], model: str, limit: int) -> list[str] | None:
    def embed(text: str) -> list[float] | None:
        payload = {"model": model, "prompt": text[:4000]}
        try:
            req = urllib.request.Request(
                f"{ge.OLLAMA}/api/embeddings",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode())
            vec = data.get("embedding")
            return vec if isinstance(vec, list) and vec else None
        except Exception:
            return None

    qv = embed(query)
    if not qv:
        return None
    scored = []
    for ch in chunks:
        ev = embed((ch.get("text") or "")[:1500])
        if not ev or len(ev) != len(qv):
            continue
        dot = sum(a * b for a, b in zip(qv, ev))
        nq = sum(a * a for a in qv) ** 0.5
        ne = sum(b * b for b in ev) ** 0.5
        if nq and ne:
            scored.append((dot / (nq * ne), ch))
    scored.sort(key=lambda x: -x[0])
    hits = []
    for score, ch in scored[:limit]:
        snippet = " ".join(re.findall(r"\S+", ch.get("text") or "")[:160])
        snippet = re.sub(r"<<<PAGE_(\d+)>>>", r"[Page \1]", snippet)
        hits.append(f"[Section {ch.get('id')}, score {score:.3f}]\n{snippet}")
    return hits


def tool_search_document(ctx: AgentContext, query: str, path: str | None = None, mode: str = "keyword", max_results: int = 5, **_kw) -> str:
    doc = _load_doc(ctx, path, default_largest=True)
    chunks = _chunks_for(ctx, doc)
    limit = max(1, min(int(max_results or 5), 8))
    mode = (mode or "keyword").lower()
    note = ""
    hits: list[str] = []
    if mode == "embedding":
        if ctx.embed_available is None:
            try:
                models = ge.check_ollama([])
                ctx.embed_model = next((m for m in models if "embed" in m.lower() or "minilm" in m.lower() or "nomic" in m.lower()), None)
                ctx.embed_available = bool(ctx.embed_model)
            except Exception:
                ctx.embed_available = False
        if ctx.embed_available and ctx.embed_model:
            emb = _embedding_hits(query, chunks, ctx.embed_model, limit)
            if emb:
                hits = emb
            else:
                note = "Embedding search failed; fell back to fuzzy keyword search."
                mode = "fuzzy"
        else:
            note = "No embedding model is installed; fell back to fuzzy keyword search."
            mode = "fuzzy"
    if not hits:
        hits = _keyword_hits(query, chunks, fuzzy=(mode == "fuzzy"), limit=limit)
    if not hits:
        return f"No passages in {doc['name']} matched {query!r}."
    header = f"Search in {doc['name']} ({mode}): {query}"
    if note:
        header += f"\n{note}"
    return header + "\n\n" + "\n\n".join(hits)


def tool_run_long_task(ctx: AgentContext, instruction: str, path: str | None = None, output_name: str | None = None, **_kw) -> str:
    doc = _load_doc(ctx, path, default_largest=True)
    chunks = _chunks_for(ctx, doc)
    ctx.emit(f"Running a whole-document pass over {len(chunks)} sections…")
    ge.check_ollama([ge.MODEL_MAIN])
    parts = []
    for ch in chunks:
        ctx.emit(f"Section {ch['id']}/{len(chunks)}")
        prompt = (
            "Follow the instruction using only this section of the document. "
            "Quote briefly and mention any page markers like [Page N] or <<<PAGE_N>>> you see. "
            "If the section does not support the request, say so.\n\n"
            f"INSTRUCTION:\n{instruction}\n\n"
            f"SECTION {ch['id']} (words {ch.get('start_word')}-{ch.get('end_word')}):\n{ch.get('text')}"
        )
        raw = ge.ollama_generate(ge.MODEL_MAIN, prompt, num_predict=700, temperature=0.2)
        parts.append(f"## Section {ch['id']}\n\n{raw.strip()}")
    if len(parts) == 1:
        combined = parts[0]
    else:
        merge_prompt = (
            "Combine the section notes below into one clean document that satisfies the instruction. "
            "Remove duplicates, keep a clear order, and drop anything not supported by the notes. "
            "Cite section or page references that appear in the notes.\n\n"
            f"INSTRUCTION:\n{instruction}\n\n" + "\n\n".join(parts)
        )
        combined = ge.ollama_generate(ge.MODEL_MAIN, merge_prompt, num_predict=1800, temperature=0.2).strip()
    if output_name:
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(output_name).stem)[:80] or "task"
        dest = paths.versioned_path(paths.kind_dir(ctx.root, "summary"), stem, ".md")
        header = f"# {stem.replace('_', ' ')}\n\nFrom {doc['name']}. Written locally on {ge.ts()}.\n\n"
        ge.write_text(dest, header + combined + "\n")
        return f"Saved to {dest}\n\n{combined[:8000]}"
    return combined[:MAX_TOOL_CHARS]


def tool_write_file(ctx: AgentContext, path: str, content: str, **_kw) -> str:
    target = Path(path)
    if target.is_absolute():
        resolved = paths.resolve_under(ctx.root, path)
        folder, stem, suffix = resolved.parent, resolved.stem, resolved.suffix
    else:
        # If no subfolder given, default to Summaries
        rel = Path(path)
        if len(rel.parts) == 1:
            rel = Path("Summaries") / rel
        folder = paths.resolve_under(ctx.root, str(rel.parent))
        paths.check_writable(ctx.root, folder / "x")
        folder.mkdir(parents=True, exist_ok=True)
        stem, suffix = rel.stem, rel.suffix or ".md"
    paths.check_writable(ctx.root, folder / "x")
    dest = paths.versioned_path(folder, stem, suffix)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ge.write_text(dest, content if content.endswith("\n") else content + "\n")
    return f"Wrote {dest} ({len(content)} characters). Existing files were left unchanged."


def tool_edit_file(ctx: AgentContext, path: str, old_text: str, new_text: str, **_kw) -> str:
    src = paths.resolve_under(ctx.root, path)
    if not src.exists():
        matches = list(ctx.root.rglob(Path(path).name))
        if len(matches) == 1:
            src = matches[0]
        else:
            raise FileNotFoundError(f"File not found: {path}")
    paths.check_writable(ctx.root, src)
    original = src.read_text(encoding="utf-8", errors="replace")
    if old_text not in original:
        return f"Could not find the exact text to replace in {src}."
    updated = original.replace(old_text, new_text, 1)
    dest = paths.versioned_path(src.parent, src.stem, src.suffix)
    ge.write_text(dest, updated)
    return f"Saved edited copy to {dest} (original {src.name} was not overwritten)."


def tool_web_search(ctx: AgentContext, query: str, **_kw) -> str:
    hits = do_web_search(query, 5)
    if not hits:
        return f"No web results for {query!r}."
    lines = [f"{i}. {h.get('title')}\n   {h.get('url')}\n   {h.get('snippet')}" for i, h in enumerate(hits, 1)]
    return "\n".join(lines)


def tool_generate_image(ctx: AgentContext, prompt: str, **_kw) -> str:
    # Save under Sovereign AI/Images (image_gen.OUT_DIR is set by the caller/module)
    def status(msg: str) -> None:
        ctx.emit(msg)
    result = image_gen.generate(prompt, on_status=status)
    # Move into Images if the module still pointed elsewhere
    dest = Path(result["path"])
    images = paths.kind_dir(ctx.root, "images")
    if dest.exists() and dest.parent.resolve() != images.resolve():
        final = paths.versioned_path(images, dest.stem, dest.suffix)
        final.write_bytes(dest.read_bytes())
        dest = final
    return (
        f"Image saved to {dest} in {result.get('seconds')}s. "
        f"VRAM while generating: {result.get('vram_after')}. "
        f"path={dest}"
    )


def _pick_book_and_glossary(ctx: AgentContext, book_path: str | None, glossary_path: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
    book = _load_doc(ctx, book_path, default_largest=True) if book_path or ctx.uploads else None
    gloss = _load_doc(ctx, glossary_path, default_largest=False) if glossary_path else None
    if not gloss:
        # Guess: smaller upload, or a file named *glossary* under Glossaries
        named = [d for d in ctx.uploads if "glossar" in (d.get("name") or "").lower()]
        if named:
            gloss = named[0]
            if book and gloss.get("name") == book.get("name") and len(ctx.uploads) > 1:
                book = max((d for d in ctx.uploads if d is not gloss), key=lambda d: (d.get("meta") or {}).get("words") or 0)
        elif len(ctx.uploads) >= 2:
            ranked = sorted(ctx.uploads, key=lambda d: (d.get("meta") or {}).get("words") or d.get("size") or 0)
            gloss, book = ranked[0], ranked[-1]
        else:
            # Saved glossary
            folder = ctx.root / "Glossaries"
            files = sorted(folder.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True) if folder.exists() else []
            if files:
                gloss = _load_doc(ctx, str(files[0]), default_largest=False)
    if not book:
        book = ctx.largest_upload()
    if not book or not gloss:
        raise FileNotFoundError("Need both a book and a glossary (uploads or paths).")
    if book.get("name") == gloss.get("name") and book.get("text") == gloss.get("text"):
        raise FileNotFoundError("Book and glossary resolved to the same file. Pass both paths.")
    return book, gloss


def tool_build_glossary(ctx: AgentContext, path: str | None = None, auto_verify: bool = True, **_kw) -> str:
    doc = _load_doc(ctx, path, default_largest=True)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(doc["name"]).stem)[:80] or "document"
    out_dir = paths.kind_dir(ctx.root, "glossary")
    out_md = paths.versioned_path(out_dir, f"{stem}_glossary", ".md")
    out_txt = out_md.with_suffix(".txt")
    work = paths.job_work(ctx.root, stem, "glossary")
    ctx.emit(f"Building a glossary from {doc['name']}…")
    result = ge.run_glossary_verified(
        doc["text"], doc.get("meta") or {}, work, out_md, out_txt, doc["name"],
        title=f"Glossary of {Path(doc['name']).stem}",
        parallel=ctx.parallel,
        auto_verify=bool(auto_verify if auto_verify is not None else True),
    )
    verified = result.get("verified") or ""
    paths_out = result.get("paths") or {}
    return (
        f"{verified}\n"
        f"Saved {paths_out.get('md')}\n"
        + (f"Changelog: {paths_out.get('changelog')}\n" if paths_out.get("changelog") else "")
        + "\n"
        + (result.get("markdown") or "")[:8000]
    )


def tool_check_glossary(ctx: AgentContext, book_path: str | None = None, glossary_path: str | None = None, **_kw) -> str:
    book, gloss = _pick_book_and_glossary(ctx, book_path, glossary_path)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(gloss["name"]).stem)[:80]
    out_md = paths.versioned_path(paths.kind_dir(ctx.root, "check"), f"{stem}_check", ".md")
    work = paths.job_work(ctx.root, stem, "check")
    ctx.emit(f"Checking {gloss['name']} against {book['name']}…")
    result = ge.run_check(
        book["text"], book.get("meta") or {}, book["name"],
        gloss["text"], gloss["name"], work=work, out_md=out_md, parallel=ctx.parallel,
    )
    counts = result.get("counts") or {}
    return (
        f"Check saved to {out_md}. "
        f"Supported={counts.get('Supported', 0)}, "
        f"Partly supported={counts.get('Partly supported', 0)}, "
        f"Not supported={counts.get('Not supported', 0)}, "
        f"Not found={counts.get('Not found', 0)}.\n\n"
        + (result.get("markdown") or "")[:8000]
    )


def tool_fix_glossary(ctx: AgentContext, book_path: str | None = None, glossary_path: str | None = None, check_path: str | None = None, **_kw) -> str:
    book, gloss = _pick_book_and_glossary(ctx, book_path, glossary_path)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(gloss["name"]).stem)[:80]
    results, found = [], None
    if check_path:
        try:
            p = paths.resolve_under(ctx.root, check_path)
            results, found = ge.load_check_results(p), p
        except Exception:
            up = ctx.find_upload(check_path)
            if up:
                results, found = ge.parse_check_markdown(up.get("text") or ""), None
    if not results:
        results, found = ge.find_check_results(ctx.root, stem)
    out_md = paths.versioned_path(paths.kind_dir(ctx.root, "glossary"), stem, ".md")
    out_txt = out_md.with_suffix(".txt")
    changelog = out_md.with_name(out_md.stem + "_changelog.md")
    work = paths.job_work(ctx.root, stem, "fix")
    ctx.emit(f"Fixing {gloss['name']} from book passages…")
    result = ge.run_fix(
        book["text"], book.get("meta") or {}, book["name"],
        gloss["text"], gloss["name"],
        work=work, out_md=out_md, out_txt=out_txt, changelog_md=changelog,
        check_results=results or None, check_path=found, parallel=ctx.parallel,
    )
    return (
        f"{result.get('verified')}\n"
        f"Corrected glossary: {out_md}\n"
        f"Changelog: {changelog}\n"
        + (f"Used check results from {found}\n" if found else "Ran a check first (no saved report found).\n")
        + "\n"
        + (result.get("changelog_markdown") or "")[:8000]
    )


TOOLS = {
    "list_files": tool_list_files,
    "read_file": tool_read_file,
    "search_document": tool_search_document,
    "run_long_task": tool_run_long_task,
    "write_file": tool_write_file,
    "edit_file": tool_edit_file,
    "web_search": tool_web_search,
    "generate_image": tool_generate_image,
    "build_glossary": tool_build_glossary,
    "check_glossary": tool_check_glossary,
    "fix_glossary": tool_fix_glossary,
}


# Actions that always need the user's approval in an open chat. Bridge tools add
# their own entries to ctx.gates. Unattended runs never perform any of these.
GATED_TOOLS: dict[str, str] = {"run_python": "code"}
GATE_TEXT = {
    "send": "send a message",
    "delete": "delete something",
    "device": "control a home device",
    "code": "run Python code",
    "write": "change something outside Sovereign",
}


def _approval_message(name: str, args: dict[str, Any]) -> str:
    shown = json.dumps(args, ensure_ascii=False, default=str)
    if len(shown) > 1500:
        shown = shown[:1500] + " …"
    return f"Tool: {name}\nArguments: {shown}"


def audit(ctx: AgentContext, name: str, decision: str) -> None:
    """Append one line per gated decision to _work/bot-logs/audit.log (tool name only, never arguments)."""
    try:
        folder = ctx.root / "_work" / "bot-logs"
        folder.mkdir(parents=True, exist_ok=True)
        mode = "unattended" if ctx.unattended else ("interactive" if ctx.confirm else "no-dialog")
        with open(folder / "audit.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t{mode}\t{name}\t{decision}\n")
    except Exception:
        pass


def require_approval(ctx: AgentContext, name: str, args: dict[str, Any], preview: str | None = None) -> None:
    """Raise PermissionError unless this gated action was approved in an open chat."""
    category = ctx.gates.get(name) or GATED_TOOLS.get(name)
    if not category:
        return
    what = GATE_TEXT.get(category, category)
    if ctx.unattended:
        audit(ctx, name, "refused-unattended")
        raise PermissionError(f"{name} would {what}; unattended runs never do that.")
    if ctx.confirm is None:
        audit(ctx, name, "refused-no-dialog")
        raise PermissionError(f"{name} would {what} and needs approval, but no approval dialog is available here.")
    message = preview or _approval_message(name, args)
    try:
        answer = ctx.confirm(f"Allow Sovereign to {what}?", message)
    except Exception as e:  # timeout or closed dialog = no
        ge.log(f"  approval for {name} failed: {e}")
        answer = e
    ok = answer is True
    audit(ctx, name, "approved" if ok else f"declined ({type(answer).__name__})")
    if not ok:
        raise PermissionError(f"The user declined {name}.")


def _call_tool(ctx: AgentContext, name: str, arguments: Any) -> str:
    fn = TOOLS.get(name) or ctx.extra_tools.get(name)
    if fn is None:
        return f"Unknown tool {name}. Available: {', '.join(list(TOOLS) + list(ctx.extra_tools))}"
    args = _parse_args(arguments)
    if name in GATED_TOOLS or name in ctx.gates:
        preview = None
        previewer = getattr(fn, "approval_preview", None)
        if previewer:
            try:
                preview = previewer(ctx, **args)
            except Exception:
                preview = None
        require_approval(ctx, name, args, preview)
    elif name in ctx.extra_tools:
        audit(ctx, name, "ran (read-only)")
    import inspect

    sig = inspect.signature(fn)
    takes_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    ok = args if takes_kw else {k: v for k, v in args.items() if k in sig.parameters}
    result = fn(ctx, **ok)
    return result if isinstance(result, str) else json.dumps(result)


# Per-route tool subsets (4-7 tools each). None / unknown route = all tools.
ROUTE_TOOLS: dict[str, list[str]] = {
    "chat": ["list_files", "read_file", "write_file", "web_search", "generate_image"],
    "quick": [],
    "web": ["web_search", "read_file", "write_file", "list_files"],
    "files": ["list_files", "read_file", "search_document", "write_file", "edit_file"],
    "vision": ["list_files", "read_file", "write_file", "web_search", "generate_image"],
    "image": ["generate_image", "list_files", "read_file", "write_file"],
    "summary": ["run_long_task", "search_document", "read_file", "write_file", "list_files"],
    "glossary": ["build_glossary", "check_glossary", "fix_glossary", "search_document", "read_file", "write_file", "list_files"],
    "check": ["check_glossary", "fix_glossary", "build_glossary", "search_document", "read_file", "write_file", "list_files"],
    "agent": ["list_files", "read_file", "search_document", "write_file", "edit_file", "web_search", "run_long_task"],
}


def tools_for_route(route: str | None) -> list[dict[str, Any]]:
    names = ROUTE_TOOLS.get(route or "")
    if names is None:
        return list(TOOL_SPECS)
    wanted = set(names)
    return [t for t in TOOL_SPECS if t["function"]["name"] in wanted]


FAIL_PREFIXES = ("Blocked:", "Not found:", "Unknown tool", "Invalid arguments:")


def _failure_category(name: str, out: str) -> str | None:
    if out.startswith("Blocked:"):
        return "not allowed (outside the permitted folder or action)"
    if out.startswith("Not found:"):
        return "the file or item was not found"
    if out.startswith("Unknown tool"):
        return "that tool does not exist"
    if out.startswith("Invalid arguments:"):
        return "the arguments did not match the tool's parameters"
    if out.startswith(f"Tool {name} failed:"):
        return "the tool raised an error"
    return None


def dispatch_ex(ctx: AgentContext, name: str, arguments: Any) -> tuple[str, str | None]:
    """Run a tool. Returns (output, failure_category or None)."""
    ctx.emit(f"Tool: {name}")
    try:
        out = _call_tool(ctx, name, arguments)
    except PermissionError as e:
        out = f"Blocked: {e}"
    except FileNotFoundError as e:
        out = f"Not found: {e}"
    except TypeError as e:
        out = f"Invalid arguments: {e}"
    except Exception as e:
        out = f"Tool {name} failed: {e}\n{traceback.format_exc()[-500:]}"
    if len(out) > MAX_TOOL_CHARS:
        out = out[:MAX_TOOL_CHARS] + "\n\n[truncated]"
    return out, _failure_category(name, out)


def dispatch(ctx: AgentContext, name: str, arguments: Any) -> str:
    return dispatch_ex(ctx, name, arguments)[0]


def _parse_args(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            val = json.loads(arguments) if arguments.strip() else {}
            return val if isinstance(val, dict) else {}
        except Exception:
            return {}
    return {}


def call_key(name: str, arguments: Any) -> str:
    """Canonical (tool, args) key so identical calls compare equal."""
    return name + "|" + json.dumps(_parse_args(arguments), sort_keys=True, default=str)


def abstract_error(name: str, category: str, attempts: int) -> str:
    """Describe a failure without echoing the failed arguments (arXiv:2608.23651)."""
    msg = f"The {name} call failed: {category}. The exact arguments are not shown."
    if attempts > 1:
        msg += f" This identical call has now failed {attempts} times and will not be run again."
    msg += " Do not repeat it. Try different arguments, a different tool, or answer with what you have."
    return msg


def mask_observations(messages: list[dict[str, Any]], keep_last: int = KEEP_FULL_OBSERVATIONS) -> list[dict[str, Any]]:
    """Copy of messages with all but the newest ``keep_last`` tool results masked to one line."""
    tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    old = set(tool_idx[:-keep_last] if keep_last > 0 else tool_idx)
    out: list[dict[str, Any]] = []
    for i, m in enumerate(messages):
        clean = {k: v for k, v in m.items() if not str(k).startswith("_")}
        if i in old and not m.get("_error"):
            content = str(m.get("content") or "")
            if len(content) > 200:
                step = m.get("_step", "?")
                clean["content"] = (
                    f"[{m.get('tool_name') or 'tool'} returned {len(content)} chars at step {step}; "
                    "masked to save context. Call the tool again if you need it.]"
                )
        out.append(clean)
    return out


def _upload_preamble(uploads: list[dict[str, Any]]) -> str:
    if not uploads:
        return "No files are uploaded in this chat. You may still use files already under the Sovereign AI folder."
    lines = ["Files uploaded in this chat:"]
    for d in uploads:
        meta = d.get("meta") or {}
        words = meta.get("words", "?")
        pages = meta.get("pages")
        extra = f", {pages} pages" if pages else ""
        lines.append(f"- {d.get('name')} ({words} words{extra})")
    lines.append("Call list_files, read_file, or search_document rather than guessing their contents.")
    return "\n".join(lines)


def _history_messages(
    history: list[dict[str, Any]] | None,
    message: str,
    uploads: list[dict[str, Any]],
    images: list[str] | None,
) -> list[dict[str, Any]]:
    """Build the user/assistant side of the agent context from prior turns."""
    current = (message or "").strip() or "(no message)"
    preamble = _upload_preamble(uploads)
    messages: list[dict[str, Any]] = []
    for raw in history or []:
        if not isinstance(raw, dict):
            continue
        role = raw.get("role") or "user"
        if role not in {"system", "user", "assistant"}:
            continue
        content = raw.get("content") or ""
        if isinstance(content, list):
            content = "\n".join(
                (c.get("text") or "") if isinstance(c, dict) else str(c) for c in content
            )
        if role == "system" and str(content).strip() == SYSTEM_PROMPT.strip():
            continue
        item: dict[str, Any] = {"role": role, "content": content or ""}
        if role == "user" and raw.get("images"):
            item["images"] = list(raw.get("images") or [])
        messages.append(item)

    def current_user_msg() -> dict[str, Any]:
        if images:
            return {"role": "user", "content": current, "images": list(images)}
        content = current
        if preamble and preamble not in content:
            content = content + "\n\n" + preamble
        return {"role": "user", "content": content}

    last_user_idx = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"), None)
    if last_user_idx is None:
        messages.append(current_user_msg())
        return messages

    last = (messages[last_user_idx].get("content") or "").strip()
    same_turn = (not current or current == "(no message)" or current in last or last.startswith(current))
    if not same_turn:
        messages.append(current_user_msg())
        return messages

    if images and not messages[last_user_idx].get("images"):
        messages[last_user_idx]["images"] = list(images)
    if not images and preamble and preamble not in (messages[last_user_idx].get("content") or ""):
        messages[last_user_idx]["content"] = (messages[last_user_idx].get("content") or "") + "\n\n" + preamble
    return messages


def run_agent(
    message: str,
    uploads: list[dict[str, Any]],
    *,
    root: Path | None = None,
    model: str | None = None,
    max_steps: int = MAX_STEPS,
    on_status: StatusFn | None = None,
    parallel: int = 1,
    images: list[str] | None = None,
    history: list[dict[str, Any]] | None = None,
    memories: list[str] | str | None = None,
    route: str | None = None,
    confirm: ConfirmFn | None = None,
    unattended: bool = False,
    bot_tools: bool = True,
) -> dict[str, Any]:
    model = model or models.agent_model()
    ctx = AgentContext(paths.ensure_root(root), uploads, on_status=on_status, parallel=parallel,
                       confirm=confirm, unattended=unattended)
    if models.backend_for(model) == "ollama":
        ge.check_ollama([model])
    tools = tools_for_route(route)
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if bot_tools and tools:
        try:
            import bot_tools as bt

            specs, handlers, gates = bt.load(route, ctx.root, status=on_status)
        except Exception as e:
            ge.log(f"  bot tools unavailable: {e}")
            specs, handlers, gates = [], {}, {}
        have = {t["function"]["name"] for t in tools}
        extra = [t for t in specs if t["function"]["name"] not in have and t["function"]["name"] not in TOOLS]
        if extra:
            tools = tools + extra
            ctx.extra_tools.update(handlers)
            ctx.gates.update(gates)
            messages.append({"role": "system", "content": bt.BOT_PROMPT})
    mem_text = memories.strip() if isinstance(memories, str) else ""
    if not mem_text and memories:
        try:
            import chat_history as ch

            mem_text = ch.format_memories(list(memories))
        except Exception:
            mem_text = ""
    if mem_text:
        messages.append({"role": "system", "content": mem_text})
    messages.extend(_history_messages(history, message, uploads, images))
    trace: list[dict[str, Any]] = []
    final = ""
    content = ""
    used_model = model
    failures: dict[str, int] = {}
    successes: dict[str, int] = {}
    repeat_blocks = 0
    hit_cap = False
    forced_final = False
    try:
        for step in range(1, max_steps + 1):
            if on_status:
                on_status(f"Agent step {step}/{max_steps}…")
            wire = mask_observations(messages)
            data = _ollama_chat(used_model, wire, tools or None)
            msg = data.get("message") or {}
            calls = msg.get("tool_calls") or data.get("tool_calls") or []
            content = (msg.get("content") or "").strip()
            if calls:
                assistant = {"role": "assistant", "content": msg.get("content") or "", "tool_calls": []}
                messages.append(assistant)
                for call in calls:
                    fn = call.get("function") or call
                    name = fn.get("name") or ""
                    arguments = fn.get("arguments") if "arguments" in fn else call.get("arguments") or {}
                    key = call_key(name, arguments)
                    prior = failures.get(key, 0)
                    if prior >= 1:
                        # Identical call already failed: do not run it again.
                        failures[key] = prior + 1
                        repeat_blocks += 1
                        result, category = abstract_error(name, "it is identical to a call that already failed", prior + 1), "repeat"
                        trace.append({"step": step, "tool": name, "args": "(hidden)", "result_head": result[:400], "repeated_call": True})
                    elif successes.get(key, 0) >= 2:
                        # Same successful call a third time: a loop, not progress.
                        repeat_blocks += 1
                        category = None
                        result = (f"You already ran this exact {name} call {successes[key]} times and its result is above. "
                                  "Do not repeat it; use the result or give your final answer.")
                        trace.append({"step": step, "tool": name, "args": arguments, "result_head": result[:400], "repeated_call": True})
                    else:
                        out, category = dispatch_ex(ctx, name, arguments)
                        if category:
                            failures[key] = 1
                            result = abstract_error(name, category, 1)
                        else:
                            successes[key] = successes.get(key, 0) + 1
                            result = out
                        trace.append({"step": step, "tool": name, "args": arguments if not category else "(hidden)",
                                      "result_head": result[:400], "failed": bool(category)})
                    # Failed calls keep the tool name but not the arguments that failed.
                    assistant["tool_calls"].append({"function": {"name": name, "arguments": {} if category else _parse_args(arguments)}})
                    messages.append({"role": "tool", "tool_name": name, "content": result, "_step": step, "_error": bool(category)})
                if repeat_blocks >= MAX_REPEAT_BLOCKS:
                    forced_final = True
                    messages.append({"role": "user", "content": "Stop calling tools now. Give your best final answer using what you already have, and say what you could not do."})
                    data = _ollama_chat(used_model, mask_observations(messages), None)
                    final = ((data.get("message") or {}).get("content") or "").strip() or "(The model returned no answer.)"
                    break
                continue
            if content:
                final = content
                break
            # Empty content and no tool calls: nudge once, then stop
            if step == 1:
                messages.append({"role": "user", "content": "Please use your tools if you need them, or give your final answer."})
                continue
            final = content or "(The model returned no answer.)"
            break
        else:
            hit_cap = True
            final = (final or content or "") + f"\n\nReached the maximum of {max_steps} tool steps. Stopping."
    finally:
        try:
            llm_backend.finish_job(used_model)
        except Exception:
            pass
    return {
        "text": final,
        "trace": trace,
        "model": used_model,
        "steps": len(trace),
        "route": route,
        "hit_cap": hit_cap,
        "repeated_calls": sum(1 for t in trace if t.get("repeated_call")),
        "failed_calls": sum(1 for t in trace if t.get("failed")),
        "forced_final": forced_final,
    }
