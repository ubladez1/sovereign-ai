#!/usr/bin/env python3
"""Local long-document glossary and summary engine. Nothing leaves the machine."""

from __future__ import annotations

import json
import re
import sys
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from threading import Lock
from typing import Any, Callable, Iterable

OLLAMA = "http://localhost:11434"
try:
    import sovereign_models as _models

    MODEL_FAST = _models.bolt_model()
    MODEL_MAIN = _models.main_model()
except Exception:  # standalone use without the config module
    _models = None
    MODEL_FAST = "nemotron-3.5-bolt:e4b"
    MODEL_MAIN = "gemma4:26b-a4b-it-qat"


def _keep_alive() -> str:
    return _models.keep_alive() if _models is not None else "5m"


CHUNK_WORDS = 3500
OVERLAP_WORDS = 200
PARALLEL = 1

# Add your own name(s), lowercased, if a glossary pass keeps picking them up.
AUTHOR_NAMES: set[str] = set()
# Ordinary English / non-glossary words and descriptive phrases to drop.
COMMON_TERMS = {
    "lacerations",
    "ampoule",
    "ampoules",
    "alabastrine",
    "wilderness",
    "copyright",
    "acknowledgements",
    "acknowledgments",
    "introduction",
    "preface",
    "prologue",
    "epilogue",
    "contents",
    "table of contents",
    "appendix",
    "glossary",
    "chapter",
    "isbn",
    "paperback",
    "hardcover",
    "edition",
}
ACADEMIC_SECTIONS = {
    "biochemistry",
    "biology",
    "chemistry",
    "physics",
    "mathematics",
    "history",
    "geography",
    "anatomy",
    "botany",
    "zoology",
    "astronomy",
    "geology",
}
GEO_SUFFIXES = {
    "plain",
    "plains",
    "lake",
    "forest",
    "river",
    "mountains",
    "mountain",
    "bay",
    "road",
    "sea",
    "hills",
}

PRINT_LOCK = Lock()
STARTED = time.time()
StatusFn = Callable[[str], None]


def elapsed() -> str:
    s = int(time.time() - STARTED)
    return f"{s // 60:02d}:{s % 60:02d}"


def ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Logger:
    def __init__(self, log_path: Path | None = None, on_status: StatusFn | None = None):
        self.log_path = log_path
        self.on_status = on_status

    def __call__(self, msg: str) -> None:
        line = f"[{ts()}] (+{elapsed()}) {msg}"
        with PRINT_LOCK:
            print(line, flush=True)
            if self.log_path:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
        if self.on_status:
            try:
                self.on_status(msg)
            except Exception:
                pass


log = Logger()


def set_logger(logger: Logger) -> None:
    global log
    log = logger


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def dehyphenate(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def extract_from_path(path: Path) -> tuple[str, dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md", ".markdown", ".csv", ".json", ".html", ".htm", ".rst"}:
        text = dehyphenate(path.read_text(encoding="utf-8", errors="replace"))
        if suffix in {".html", ".htm"}:
            text = re.sub(r"(?is)<script.*?>.*?</script>", " ", text)
            text = re.sub(r"(?is)<style.*?>.*?</style>", " ", text)
            text = re.sub(r"<[^>]+>", " ", text)
            text = dehyphenate(text)
        meta = {"pages": 1, "words": word_count(text), "method": suffix.lstrip("."), "source": str(path)}
        return text, meta
    if suffix == ".pdf":
        return extract_pdf(path)
    # Fallback: treat as text
    raw = path.read_bytes()
    text = dehyphenate(raw.decode("utf-8", errors="replace"))
    meta = {"pages": 1, "words": word_count(text), "method": "bytes", "source": str(path)}
    return text, meta


def extract_pdf(path: Path) -> tuple[str, dict[str, Any]]:
    text, pages, method = "", 0, "none"
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = len(reader.pages)
        parts = []
        for i, page in enumerate(reader.pages, start=1):
            try:
                parts.append(f"<<<PAGE_{i}>>>\n" + (page.extract_text() or ""))
            except Exception as e:
                log(f"pypdf failed on page {i}: {e}")
                parts.append(f"<<<PAGE_{i}>>>")
        text, method = dehyphenate("\n\n".join(parts)), "pypdf"
    except Exception as e:
        log(f"pypdf unavailable or failed: {e}")
    wc = word_count(text)
    if wc < 1000 or (pages and wc / pages < 20):
        try:
            import pymupdf

            doc = pymupdf.open(str(path))
            parts = [f"<<<PAGE_{i}>>>\n" + (page.get_text("text") or "") for i, page in enumerate(doc, start=1)]
            n = doc.page_count
            doc.close()
            text2 = dehyphenate("\n\n".join(parts))
            wc2 = word_count(text2)
            if wc2 > wc:
                text, pages, wc, method = text2, n, wc2, "pymupdf"
        except Exception as e:
            log(f"pymupdf unavailable or failed: {e}")
    if word_count(text) < 200:
        raise RuntimeError(
            f"PDF appears scanned or image-only (extracted {word_count(text)} words from {pages} pages)."
        )
    return text, {"pages": pages, "words": word_count(text), "method": method, "source": str(path)}


def split_chunks(text: str, chunk_words: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[dict[str, Any]]:
    words = re.findall(r"\S+", text)
    chunks: list[dict[str, Any]] = []
    start = 0
    idx = 1
    n = len(words)
    while start < n:
        end = min(start + chunk_words, n)
        chunks.append(
            {
                "id": idx,
                "start_word": start + 1,
                "end_word": end,
                "word_count": end - start,
                "text": " ".join(words[start:end]),
            }
        )
        idx += 1
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def check_ollama(models: Iterable[str]) -> list[str]:
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=10) as r:
            data = json.loads(r.read().decode())
    except Exception as e:
        raise RuntimeError(f"Cannot reach Ollama at {OLLAMA}. Is the Ollama app running? ({e})")
    names = [m.get("name", "") for m in data.get("models", [])]
    missing = [m for m in models if m not in names and not any(m in n for n in names)]
    if missing:
        raise RuntimeError(f"Required models not found: {', '.join(missing)}. Present: {names}")
    return names


def ollama_generate(
    model: str,
    prompt: str,
    *,
    num_predict: int,
    temperature: float = 0.2,
    timeout: int = 600,
    retries: int = 5,
) -> str:
    if _models is not None and _models.backend_for(model) != "ollama":
        import llm_backend

        return llm_backend.generate(model, prompt, num_predict=num_predict, temperature=temperature, timeout=timeout)
    options = {"temperature": temperature, "num_predict": num_predict}
    if _models is not None:
        options["num_ctx"] = _models.num_ctx()
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "keep_alive": _keep_alive(),
        "options": options,
    }
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                f"{OLLAMA}/api/generate",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode())
            if data.get("error"):
                raise RuntimeError(f"Ollama error: {data['error']}")
            text = (data.get("response") or "").strip()
            if not text:
                raise RuntimeError(
                    "Empty response from Ollama "
                    f"(done_reason={data.get('done_reason')!r}, eval_count={data.get('eval_count')})"
                )
            return text
        except Exception as e:
            last_err = e
            # 5+10+15+20 = 50s of backoff before the last attempt — enough to
            # ride out an Ollama restart or a Gemma 26B reload. Do not sleep
            # after the final failed attempt.
            if attempt >= retries:
                break
            wait = (5, 10, 15, 20, 30)[min(attempt - 1, 4)]
            log(f"  {model} attempt {attempt}/{retries} failed: {e}. Retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Ollama generate failed after {retries} attempts: {last_err}")


def norm_term(term: str) -> str:
    t = term.strip().lower()
    t = t.replace("’", "'").replace("“", '"').replace("”", '"')
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"^[\"'`]+|[\"'`.,;:]+$", "", t)
    return t


def compact_term(term: str) -> str:
    t = norm_term(term)
    t = re.sub(r"^(the|a|an)\s+", "", t)
    t = re.sub(r"[^a-z0-9]+", "", t)
    return t


def squeeze_letters(term: str) -> str:
    return re.sub(r"(.)\1+", r"\1", compact_term(term))


def is_junk_term(term: str, authors: set[str] | None = None) -> bool:
    authors = authors or AUTHOR_NAMES
    n = norm_term(term)
    if not n or n in COMMON_TERMS or n in authors:
        return True
    if len(n) < 2 or re.fullmatch(r"[\d\W]+", n):
        return True
    if re.match(r"^(chapter|page|section|part|book)\s+\d+$", n):
        return True
    # Academic library section names: "Biology section", "Chemistry Section"
    m = re.match(r"^(.*?)(?:\s+section|\s+department)$", n)
    if m and m.group(1).strip() in ACADEMIC_SECTIONS:
        return True
    # Long descriptive noun phrases that are not names
    if n.startswith("guards in "):
        return True
    return False


def parse_term_lines(text: str) -> list[dict[str, str]]:
    terms: list[dict[str, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```"):
            continue
        line = re.sub(r"^[-*•]+\s*", "", line)
        line = re.sub(r"^\d+[.)]\s*", "", line)
        line = re.sub(r"^\*\*(.+?)\*\*", r"\1", line)
        m = re.match(r"^(.{1,80}?)\s*[—–]\s+(.+)$", line)
        if not m:
            m = re.match(r"^(.{1,80}?):\s+(.+)$", line)
        if not m:
            continue
        term = re.sub(r"\s+", " ", m.group(1)).strip(" .:;-")
        definition = re.sub(r"\s+", " ", m.group(2)).strip()
        if term and definition and not is_junk_term(term) and len(term) <= 80:
            terms.append({"term": term, "definition": definition})
    return terms


def parse_glossary_markdown(text: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for m in re.finditer(r"^\*\*(.+?)\*\*\s+[—–-]\s+(.+)$", text, re.M):
        term = m.group(1).strip()
        aliases: list[str] = []
        am = re.search(r"\((?:also|aka|or)\s+(.+?)\)$", term, re.I)
        if am:
            aliases = [a.strip() for a in re.split(r",|;| and ", am.group(1)) if a.strip()]
            term = term[: am.start()].strip()
        defn = m.group(2).strip().rstrip(".")
        items.append({"term": term, "definition": defn, "aliases": aliases})
    return items


def sort_key(term: str) -> tuple[str, str]:
    t = re.sub(r"^(the|a|an)\s+", "", term.strip(), flags=re.I)
    return (t.casefold(), t)


def letter_heading(term: str) -> str:
    t = re.sub(r"^(the|a|an)\s+", "", term.strip(), flags=re.I)
    ch = t[:1].upper() if t else "?"
    return ch if ch.isascii() and ch.isalpha() else "#"


def canonical_form(forms: dict[str, int]) -> str:
    # Prefer hyphenated place names, then most common, then more capitals, then longer.
    def score(item: tuple[str, int]) -> tuple:
        form, n = item
        return (
            -n,
            -int("-" in form),
            -sum(c.isupper() for c in form),
            -len(form),
            form,
        )

    return sorted(forms.items(), key=score)[0][0]


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins, delete, sub = cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)
            cur.append(min(ins, delete, sub))
        prev = cur
    return prev[-1]


def should_merge(a: str, b: str) -> bool:
    if a == b:
        return True
    ca, cb = compact_term(a), compact_term(b)
    if not ca or not cb:
        return False
    if ca == cb:
        return True
    if squeeze_letters(a) == squeeze_letters(b) and len(ca) >= 4:
        return True
    # Vowel-initial typo in a single token: Amar / Emar. Do not apply to
    # compound place names (North-wood / South-wood) or consonant swaps (Baker / Maker).
    a_tokens = re.sub(r"[-_]", " ", a).split()
    b_tokens = re.sub(r"[-_]", " ", b).split()
    if (
        len(a_tokens) == 1
        and len(b_tokens) == 1
        and len(ca) >= 4
        and len(ca) == len(cb)
        and ca[1:] == cb[1:]
        and ca[0] in "aeiou"
        and cb[0] in "aeiou"
    ):
        return True
    # Shared geographic suffix with different modifiers (Grey vs Red Mountains) is not a match.
    def last_geo(term: str) -> tuple[str, str] | None:
        parts = re.sub(r"^(the|a|an)\s+", "", norm_term(term)).split()
        if len(parts) >= 2 and parts[-1] in GEO_SUFFIXES:
            return compact_term(" ".join(parts[:-1])), parts[-1]
        return None

    ga, gb = last_geo(a), last_geo(b)
    if ga and gb and ga[1] == gb[1] and ga[0] != gb[0]:
        return False
    # One internal typo in a single-token name (Thomaas / Thomas). Do not merge
    # hyphenated place-name families whose first segment differs (East-bridge / West-bridge).
    if min(len(ca), len(cb)) >= 8 and edit_distance(ca, cb) == 1:
        leading = ca[0] != cb[0]
        compound = len(a_tokens) > 1 or len(b_tokens) > 1
        vowel_swap = ca[0] in "aeiou" and cb[0] in "aeiou"
        if not compound and (not leading or vowel_swap):
            return True
    ratio = SequenceMatcher(None, ca, cb).ratio()
    if ratio >= 0.97:
        return True
    # Trailing geographic suffix: "Engermurmir Plain" vs "Engermurmir"
    def strip_geo(term: str) -> str:
        parts = re.sub(r"^(the|a|an)\s+", "", norm_term(term)).split()
        if len(parts) >= 2 and parts[-1] in GEO_SUFFIXES:
            return compact_term(" ".join(parts[:-1]))
        return compact_term(term)

    sa, sb = strip_geo(a), strip_geo(b)
    if sa and sb and (sa == compact_term(b) or sb == compact_term(a)):
        na, nb = norm_term(a), norm_term(b)
        if re.match(r"^(gap|pass|rent|house|line|line of)\b", na) or re.match(
            r"^(gap|pass|rent|house|line|line of)\b", nb
        ):
            return False
        return True
    # "Map of X" with X
    for x, y in ((a, b), (b, a)):
        m = re.match(r"^map of (.+)$", norm_term(x), re.I)
        if m and compact_term(m.group(1)) == compact_term(y):
            return True
    return False


def cluster_variants(items: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    groups: list[list[dict[str, Any]]] = []
    for item in items:
        names = [item["term"]] + list(item.get("aliases") or [])
        placed = False
        for g in groups:
            gnames = [x["term"] for x in g] + [a for x in g for a in (x.get("aliases") or [])]
            if any(should_merge(n, gn) for n in names for gn in gnames):
                g.append(item)
                placed = True
                break
        if not placed:
            groups.append([item])
    return groups


def merge_clusters(groups: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for g in groups:
        forms: dict[str, int] = {}
        defs: list[str] = []
        aliases: list[str] = []
        for item in g:
            forms[item["term"]] = forms.get(item["term"], 0) + 1
            d = item.get("definition") or ""
            if d and d not in defs:
                defs.append(d)
            for a in item.get("aliases") or []:
                if a not in aliases and norm_term(a) != norm_term(item["term"]):
                    aliases.append(a)
        canon = canonical_form(forms)
        extra = [f for f in forms if norm_term(f) != norm_term(canon)]
        for a in extra:
            if a not in aliases:
                aliases.append(a)
        # Prefer the longest, most specific definition as a starting point
        best = max(defs, key=len) if defs else ""
        merged.append(
            {
                "term": canon,
                "definition": best,
                "definitions": defs,
                "aliases": aliases,
                "forms": forms,
            }
        )
    merged.sort(key=lambda x: sort_key(x["term"]))
    return merged


THIN_RE = re.compile(
    r"(individual mentioned|location mentioned|figure in the citadel context|"
    r"lost group or entity|a term used to describe|"
    r"^an? (deceased )?kinsman of the mountain( and (a )?member of the fellowship)?\.?$|"
    r"^an? member of the fellowship\.?$)",
    re.I,
)


def is_thin(definition: str) -> bool:
    d = definition.strip()
    if THIN_RE.search(d):
        return True
    words = d.split()
    if len(words) <= 6 and re.match(
        r"^an? (location|place|region|figure|person|entity|term|name|group|area)\b", d, re.I
    ):
        return True
    return False


PASS1_CHUNK_PROMPT = """You are summarizing a section of a book. This summary will later be used to build a glossary, so names matter.

Write a concise summary of about 100 to 150 words covering:
- characters who appear (full names and titles as given)
- places
- factions or groups
- important objects
- invented or specialized terms, with a brief hint of meaning if the section makes it clear

Do not write a glossary. Plain text only. No preamble.

SECTION:
{chunk}
"""

PASS1_COMBINE_PROMPT = """Combine the following section summaries of a book into one coherent overview for later glossary work.

Requirements:
- About 1000 to 1500 words, and no more than 1500.
- Open with a short prose overview of the story and setting.
- Then list, as completely as the summaries allow, the characters, places, factions, creatures, objects, and invented terms, with a short identifying phrase for each.
- Keep names accurate and note relationships when they are clear.
- Names and connections matter more than plot recap.
- Plain text only. No preamble.

SECTION SUMMARIES:
{summaries}
"""

PASS2_LINES_PROMPT = """Extract EVERY glossary-worthy term that appears in the SECTION below. Use the book overview for context, but only include terms from the SECTION.

Include people, titles, places, factions, creatures, invented words, objects, abilities, and in-world concepts. A long section of this book usually has many such terms, often 15 or more. Do not stop after the first few.

Do not include:
- ordinary English words unless they have a special in-world meaning
- author names, copyright lines, or front-matter credits
- library or academic section headings (for example "Biology section")
- generic words such as lacerations, ampoule, or wilderness

If a meaning is only partly clear, define only what is known. Do not invent facts.

Write one term per line in this exact form:
Term — One sentence definition.

No header, no numbering, no JSON, no other text.

BOOK OVERVIEW:
{summary}

SECTION:
{chunk}
"""

PASS3_PROMPT = """You are reconciling glossary entries for the same terms, including spelling variants.

Using the book overview and the candidate definitions, write one best definition for each term.

Write one term per line in this exact form:
Canonical Name — One or two sentence definition.

Rules:
- Prefer the most complete, accurate definition supported by the candidates or overview.
- Use the most complete or canonical spelling (keep a hyphen if both hyphenated and unhyphenated forms appear).
- Do not invent facts.
- Include every term you were given, once.
- No header, no numbering, no JSON.

BOOK OVERVIEW:
{summary}

CANDIDATES:
{candidates}
"""

ENRICH_PROMPT = """Using only the passages and the current definition, write a fuller one- or two-sentence glossary definition for the term. Do not invent facts that are not supported. If the passages add no real detail, keep the current definition and tighten it slightly.

Return exactly one line:
{term} — definition

TERM: {term}
CURRENT DEFINITION: {definition}

PASSAGES:
{passages}
"""


def page_near(text: str, pos: int) -> str | None:
    marks = list(re.finditer(r"<<<PAGE_(\d+)>>>", text[: pos + 1]))
    return marks[-1].group(1) if marks else None


def search_names(term: str, aliases: list[str] | None = None) -> list[str]:
    names = [term] + list(aliases or [])
    extra = []
    for n in names:
        compact = re.sub(r"[-_']+", " ", n).strip()
        squeezed = re.sub(r"(.)\1+", r"\1", n, flags=re.I)
        if compact and compact not in names and compact not in extra:
            extra.append(compact)
        if squeezed and squeezed.lower() != n.lower() and squeezed not in extra:
            extra.append(squeezed)
    return [n for n in names + extra if n]


def gather_passages(term: str, chunks: list[dict[str, Any]], aliases: list[str] | None = None, limit_words: int = 900) -> tuple[str, str]:
    """Return (passages_for_model, primary_reference)."""
    names = search_names(term, aliases)
    pats = []
    for n in names:
        pats.append(re.compile(r"\b" + re.escape(n) + r"\b", re.I))
        compact = compact_term(n)
        if compact and len(compact) >= 4:
            pats.append(re.compile(re.escape(compact), re.I))
    snippets: list[str] = []
    refs: list[str] = []
    used = 0
    for ch in chunks:
        text = ch.get("text") or ""
        hit = None
        for p in pats:
            m = p.search(text)
            if m:
                hit = m
                break
        if not hit:
            continue
        words = re.findall(r"\S+", text)
        prefix = text[: hit.start()]
        start_w = max(len(re.findall(r"\S+", prefix)) - 80, 0)
        window = " ".join(words[start_w : start_w + 220])
        window_disp = re.sub(r"<<<PAGE_(\d+)>>>", r"[Page \1]", window)
        page = page_near(text, hit.start())
        start_word = ch.get("start_word")
        end_word = ch.get("end_word")
        if page:
            ref = f"Section {ch.get('id', '?')}, page {page}"
        elif start_word and end_word:
            ref = f"Section {ch.get('id', '?')} (words {start_word}-{end_word})"
        else:
            ref = f"Section {ch.get('id', '?')}"
        snippets.append(f"[{ref}]\n{window_disp}")
        refs.append(ref)
        used += word_count(window)
        if used >= limit_words or len(snippets) >= 3:
            break
    return "\n\n".join(snippets), (refs[0] if refs else "")


def pass1_summaries(chunks: list[dict[str, Any]], work: Path, parallel: int) -> list[dict[str, Any]]:
    out_dir = work / "pass1"
    out_dir.mkdir(parents=True, exist_ok=True)
    results, pending = [], []
    for ch in chunks:
        path = out_dir / f"chunk_{ch['id']:03d}.json"
        if path.exists():
            results.append(read_json(path))
        else:
            pending.append(ch)
    log(f"PASS 1: Summarizing {len(pending)} of {len(chunks)} chunks with {MODEL_FAST}")

    def work_one(ch: dict[str, Any]) -> dict[str, Any]:
        log(f"Pass 1: starting chunk {ch['id']}/{len(chunks)}")
        t0 = time.time()
        raw = ollama_generate(
            MODEL_FAST,
            PASS1_CHUNK_PROMPT.format(chunk=ch["text"]),
            num_predict=500,
            temperature=0.3,
        )
        rec = {"id": ch["id"], "summary": raw.strip(), "seconds": round(time.time() - t0, 1)}
        write_json(out_dir / f"chunk_{ch['id']:03d}.json", rec)
        log(f"Pass 1: finished chunk {ch['id']} in {rec['seconds']}s")
        return rec

    if pending:
        failed: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max(1, parallel)) as ex:
            futs = {ex.submit(work_one, ch): ch for ch in pending}
            for fut in as_completed(futs):
                ch = futs[fut]
                try:
                    results.append(fut.result())
                except Exception as e:
                    log(f"Pass 1 error on chunk {ch['id']}: {e}. Will retry sequentially.")
                    failed.append(ch)
        for ch in failed:
            results.append(work_one(ch))
    results.sort(key=lambda r: r["id"])
    return results


def pass1_combine(chunk_summaries: list[dict[str, Any]], work: Path) -> str:
    dest = work / "pass1" / "global_summary.txt"
    if dest.exists() and dest.stat().st_size > 100:
        text = dest.read_text(encoding="utf-8").strip()
        log(f"Reusing global summary ({word_count(text)} words)")
        return text

    def packed(items: list[dict[str, Any]]) -> str:
        return "\n\n".join(f"[Section {r['id']}]\n{r['summary'].strip()}" for r in items)

    items = chunk_summaries
    log(f"PASS 1: Combining {len(items)} section summaries into a global summary")
    if word_count(packed(items)) > 3500:
        mid, buf, buf_words, gi = [], [], 0, 1
        for r in items:
            w = word_count(r["summary"])
            if buf and buf_words + w > 2800:
                raw = ollama_generate(MODEL_FAST, PASS1_COMBINE_PROMPT.format(summaries=packed(buf)), num_predict=900, temperature=0.3)
                mid.append({"id": gi, "summary": raw.strip()})
                gi += 1
                buf, buf_words = [], 0
            buf.append(r)
            buf_words += w
        if buf:
            raw = ollama_generate(MODEL_FAST, PASS1_COMBINE_PROMPT.format(summaries=packed(buf)), num_predict=900, temperature=0.3)
            mid.append({"id": gi, "summary": raw.strip()})
        items = mid
    raw = ollama_generate(MODEL_FAST, PASS1_COMBINE_PROMPT.format(summaries=packed(items)), num_predict=2000, temperature=0.3)
    text = raw.strip()
    words = re.findall(r"\S+", text)
    if len(words) > 1600:
        text = " ".join(words[:1550])
    write_text(dest, text)
    log(f"Global summary saved ({word_count(text)} words)")
    return text


def pass2_extract(chunks: list[dict[str, Any]], summary: str, work: Path, parallel: int) -> list[dict[str, Any]]:
    out_dir = work / "pass2"
    out_dir.mkdir(parents=True, exist_ok=True)
    results, pending = [], []
    for ch in chunks:
        path = out_dir / f"chunk_{ch['id']:03d}.json"
        if path.exists():
            results.append(read_json(path))
        else:
            pending.append(ch)
    log(f"PASS 2: Extracting terms from {len(pending)} of {len(chunks)} chunks with {MODEL_MAIN} (line format)")

    def work_one(ch: dict[str, Any]) -> dict[str, Any]:
        cid = ch["id"]
        log(f"Pass 2: starting chunk {cid}/{len(chunks)}")
        t0 = time.time()
        raw = ollama_generate(
            MODEL_MAIN,
            PASS2_LINES_PROMPT.format(summary=summary, chunk=ch["text"]),
            num_predict=4000,
            temperature=0.3,
        )
        write_text(out_dir / f"chunk_{cid:03d}.raw.txt", raw)
        terms = [t for t in parse_term_lines(raw) if not is_junk_term(t["term"])]
        rec = {"id": cid, "terms": terms, "count": len(terms), "seconds": round(time.time() - t0, 1), "extractor": "lines"}
        write_json(out_dir / f"chunk_{cid:03d}.json", rec)
        log(f"Pass 2: finished chunk {cid} in {rec['seconds']}s — {len(terms)} terms")
        return rec

    if pending:
        failed: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max(1, parallel)) as ex:
            futs = {ex.submit(work_one, ch): ch for ch in pending}
            for fut in as_completed(futs):
                ch = futs[fut]
                try:
                    results.append(fut.result())
                except Exception as e:
                    log(f"Pass 2 error on chunk {ch['id']}: {e}. Will retry sequentially.")
                    failed.append(ch)
        for ch in failed:
            results.append(work_one(ch))
    results.sort(key=lambda r: r["id"])
    log(f"Pass 2 complete: {sum(r.get('count', 0) for r in results)} raw term mentions")
    return results


def flatten_pass2(pass2: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for rec in pass2:
        for t in rec.get("terms") or []:
            if is_junk_term(t["term"]):
                continue
            items.append({"term": t["term"], "definition": t["definition"], "aliases": [], "source": rec.get("id")})
    return items


def reconcile_groups(merged: list[dict[str, Any]], summary: str, work: Path, parallel: int) -> list[dict[str, Any]]:
    dest = work / "pass3" / "reconciled.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    to_llm = [m for m in merged if len(m.get("definitions") or []) > 1 or m.get("aliases")]
    singles = [m for m in merged if m not in to_llm]
    if not to_llm:
        write_json(dest, merged)
        return merged
    batch_dir = work / "pass3" / "batches"
    batch_dir.mkdir(parents=True, exist_ok=True)
    size = 12
    batches = [to_llm[i : i + size] for i in range(0, len(to_llm), size)]
    log(f"PASS 3: Reconciling {len(to_llm)} variant/multi-definition terms in {len(batches)} batches")

    def work_one(batch_i: int, batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        path = batch_dir / f"batch_{batch_i:03d}.json"
        if path.exists():
            return read_json(path)
        log(f"Pass 3: starting batch {batch_i}/{len(batches)}")
        t0 = time.time()
        candidates = [
            {
                "term": m["term"],
                "alternate_forms": m.get("aliases") or list((m.get("forms") or {}).keys()),
                "definitions": m.get("definitions") or [m.get("definition", "")],
            }
            for m in batch
        ]
        raw = ollama_generate(
            MODEL_MAIN,
            PASS3_PROMPT.format(summary=summary, candidates=json.dumps(candidates, ensure_ascii=False, indent=2)),
            num_predict=3000,
            temperature=0.2,
        )
        write_text(batch_dir / f"batch_{batch_i:03d}.raw.txt", raw)
        parsed = {norm_term(t["term"]): t for t in parse_term_lines(raw)}
        out = []
        for m in batch:
            hit = parsed.get(norm_term(m["term"]))
            if not hit:
                for a in m.get("aliases") or []:
                    if norm_term(a) in parsed:
                        hit = parsed[norm_term(a)]
                        break
            rec = dict(m)
            if hit:
                rec["term"] = hit["term"] or m["term"]
                rec["definition"] = hit["definition"]
            out.append(rec)
        write_json(path, out)
        log(f"Pass 3: finished batch {batch_i} in {round(time.time() - t0, 1)}s")
        return out

    finals = list(singles)
    # Sequential is safer on a busy local GPU; 2-way parallel is used when requested.
    workers = 1 if parallel <= 1 else min(2, len(batches))
    failed: list[tuple[int, list]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work_one, i + 1, b): (i + 1, b) for i, b in enumerate(batches)}
        for fut in as_completed(futs):
            i, b = futs[fut]
            try:
                finals.extend(fut.result())
            except Exception as e:
                log(f"Pass 3 error on batch {i}: {e}. Will retry sequentially.")
                failed.append((i, b))
    for i, b in failed:
        finals.extend(work_one(i, b))
    # Dedup after reconcile
    by: dict[str, dict[str, Any]] = {}
    for t in finals:
        if is_junk_term(t["term"]):
            continue
        k = compact_term(t["term"]) or norm_term(t["term"])
        if k not in by or len(t.get("definition") or "") > len(by[k].get("definition") or ""):
            # Keep aliases from both
            if k in by:
                aliases = list(dict.fromkeys((by[k].get("aliases") or []) + (t.get("aliases") or []) + [by[k]["term"], t["term"]]))
                t = dict(t)
                t["aliases"] = [a for a in aliases if norm_term(a) != norm_term(t["term"])]
            by[k] = t
    out = sorted(by.values(), key=lambda x: sort_key(x["term"]))
    write_json(dest, out)
    log(f"Pass 3 complete: {len(out)} terms")
    return out


def enrich_thin(
    terms: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    work: Path,
    parallel: int,
) -> list[dict[str, Any]]:
    thin = [t for t in terms if is_thin(t.get("definition") or "")]
    if not thin:
        log("No thin definitions to enrich")
        return terms
    out_dir = work / "enrich"
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"Enriching {len(thin)} thin definitions with {MODEL_MAIN}")
    by = {norm_term(t["term"]): t for t in terms}

    def work_one(item: dict[str, Any]) -> dict[str, Any]:
        path = out_dir / (re.sub(r"[^a-z0-9]+", "_", norm_term(item["term"]))[:60] + ".json")
        if path.exists():
            return read_json(path)
        passages, _ref = gather_passages(item["term"], chunks, item.get("aliases") or [])
        rec = dict(item)
        if not passages:
            log(f"Enrich: no passages for {item['term']}; leaving as-is")
            rec["enriched"] = False
            write_json(path, rec)
            return rec
        log(f"Enrich: {item['term']}")
        raw = ollama_generate(
            MODEL_MAIN,
            ENRICH_PROMPT.format(term=item["term"], definition=item.get("definition") or "", passages=passages),
            num_predict=250,
            temperature=0.2,
        )
        parsed = parse_term_lines(raw)
        if parsed:
            rec["definition"] = parsed[0]["definition"]
            rec["enriched"] = True
        else:
            rec["enriched"] = False
        rec["enrich_raw"] = raw[:1000]
        write_json(path, rec)
        return rec

    failed = []
    with ThreadPoolExecutor(max_workers=max(1, min(parallel, 2))) as ex:
        futs = {ex.submit(work_one, t): t for t in thin}
        for fut in as_completed(futs):
            item = futs[fut]
            try:
                rec = fut.result()
                by[norm_term(item["term"])] = rec
            except Exception as e:
                log(f"Enrich error on {item['term']}: {e}. Will retry sequentially.")
                failed.append(item)
    for item in failed:
        rec = work_one(item)
        by[norm_term(item["term"])] = rec
    out = sorted(by.values(), key=lambda x: sort_key(x["term"]))
    write_json(work / "enrich" / "final.json", out)
    changed = sum(1 for t in thin if by.get(norm_term(t["term"]), {}).get("enriched"))
    log(f"Enrichment complete: updated {changed} of {len(thin)} thin entries")
    return out


def format_outputs(terms: list[dict[str, Any]], meta: dict[str, Any], title: str, source_name: str) -> tuple[str, str]:
    terms = sorted(terms, key=lambda x: sort_key(x["term"]))
    generated = ts()
    n = len(terms)
    md = [
        f"# {title}",
        "",
        f"Generated locally from `{source_name}` on {generated}.",
        f"{n} terms. Source text: {meta.get('words', '?')} words"
        + (f", {meta.get('pages')} pages." if meta.get("pages") else "."),
        "",
    ]
    txt = [title, "", f"Generated locally from {source_name} on {generated}.", f"{n} terms.", ""]
    current = None
    for t in terms:
        letter = letter_heading(t["term"])
        if letter != current:
            current = letter
            md += [f"## {letter}", ""]
            txt += [letter, ""]
        name = t["term"]
        aliases = [a for a in (t.get("aliases") or []) if norm_term(a) != norm_term(name)]
        display = f"{name} (also {', '.join(aliases)})" if aliases else name
        defn = (t.get("definition") or "").rstrip(".")
        md += [f"**{display}** — {defn}.", ""]
        txt += [f"{display} — {defn}.", ""]
    return "\n".join(md).rstrip() + "\n", "\n".join(txt).rstrip() + "\n"


def write_glossary_files(terms: list[dict[str, Any]], meta: dict[str, Any], out_md: Path, out_txt: Path, title: str, source_name: str) -> tuple[str, str]:
    md, txt = format_outputs(terms, meta, title, source_name)
    write_text(out_md, md)
    write_text(out_txt, txt)
    log(f"Wrote {len(terms)} terms to {out_md} and {out_txt}")
    return md, txt


def clean_glossary(
    terms: list[dict[str, Any]],
    chunks: list[dict[str, Any]] | None = None,
    summary: str = "",
    work: Path | None = None,
    parallel: int = PARALLEL,
    enrich: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter junk, merge variants, optionally enrich thin definitions."""
    removed = []
    kept = []
    for t in terms:
        if is_junk_term(t["term"]):
            removed.append(t["term"])
        else:
            kept.append(t)
    log(f"Removed {len(removed)} non-glossary entries: {', '.join(removed) or '(none)'}")
    groups = cluster_variants(kept)
    merge_notes = []
    for g in groups:
        names = sorted(set(x["term"] for x in g))
        if len(set(norm_term(n) for n in names)) > 1:
            merge_notes.append(f"{canonical_form({n: 1 for n in names})} <= {', '.join(names)}")
    merged = merge_clusters(groups)
    log(f"Merged to {len(merged)} terms ({len(merge_notes)} variant groups)")
    if work and summary and any(len(m.get("definitions") or []) > 1 or m.get("aliases") for m in merged):
        merged = reconcile_groups(merged, summary, work, parallel)
    if enrich and chunks:
        wp = work or Path(".")
        merged = enrich_thin(merged, chunks, wp, parallel)
    # Final junk pass after reconcile
    final, extra_removed = [], []
    for t in merged:
        if is_junk_term(t["term"]):
            extra_removed.append(t["term"])
        else:
            # Drop aliases that are junk or equal
            t["aliases"] = [a for a in (t.get("aliases") or []) if not is_junk_term(a) and norm_term(a) != norm_term(t["term"])]
            final.append(t)
    report = {
        "removed": removed + extra_removed,
        "merges": merge_notes,
        "before": len(terms),
        "after": len(final),
    }
    return final, report


def run_glossary(
    text: str,
    meta: dict[str, Any],
    work: Path,
    out_md: Path,
    out_txt: Path,
    source_name: str,
    title: str = "Glossary",
    parallel: int = PARALLEL,
    resume: bool = True,
) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    if not resume:
        # Caller is responsible for clearing work if needed.
        pass
    write_text(work / "extracted.txt", text)
    write_json(work / "extract_meta.json", meta)
    chunks_path = work / "chunks.json"
    if resume and chunks_path.exists():
        chunks = read_json(chunks_path)
        log(f"Reusing {len(chunks)} saved chunks")
    else:
        chunks = split_chunks(text)
        write_json(chunks_path, chunks)
        log(f"Split into {len(chunks)} chunks")
    chunk_summaries = pass1_summaries(chunks, work, parallel)
    summary = pass1_combine(chunk_summaries, work)
    pass2 = pass2_extract(chunks, summary, work, parallel)
    items = flatten_pass2(pass2)
    final, report = clean_glossary(items, chunks=chunks, summary=summary, work=work, parallel=parallel, enrich=True)
    md, txt = write_glossary_files(final, meta, out_md, out_txt, title, source_name)
    return {"terms": final, "report": report, "markdown": md, "text": txt, "summary": summary, "paths": {"md": str(out_md), "txt": str(out_txt)}}


def run_summary(
    text: str,
    meta: dict[str, Any],
    work: Path,
    out_md: Path,
    source_name: str,
    title: str = "Summary",
    parallel: int = PARALLEL,
) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    chunks = split_chunks(text)
    write_json(work / "chunks.json", chunks)
    log(f"Split into {len(chunks)} chunks for summary")
    chunk_summaries = pass1_summaries(chunks, work, parallel)
    summary = pass1_combine(chunk_summaries, work)
    md = f"# {title}\n\nGenerated locally from `{source_name}` on {ts()}.\n\n{summary.strip()}\n"
    write_text(out_md, md)
    log(f"Wrote summary ({word_count(summary)} words) to {out_md}")
    return {"summary": summary, "markdown": md, "paths": {"md": str(out_md)}}



CHECK_PROMPT = """You are checking a glossary entry against passages from the book. Use only the passages. Do not use outside knowledge.

TERM: {term}
DEFINITION: {definition}

PASSAGES:
{passages}

Reply in this exact form, nothing else:
Verdict: Supported | Partly supported | Not supported | Not found
Quote: "a short quotation from the passages, or none"
Reference: the section/page label of the best passage, or none
Note: one sentence explaining the verdict
"""

VERDICT_ORDER = {"Not supported": 0, "Not found": 1, "Partly supported": 2, "Supported": 3}


def parse_check_reply(raw: str, fallback_ref: str = "") -> dict[str, str]:
    text = raw.strip()
    verdict = "Not found"
    m = re.search(r"Verdict:\s*(Supported|Partly supported|Not supported|Not found)", text, re.I)
    if m:
        # Normalize capitalization
        key = m.group(1).lower()
        mapping = {k.lower(): k for k in VERDICT_ORDER}
        verdict = mapping.get(key, "Not found")
    quote = ""
    qm = re.search(r"Quote:\s*(.+)", text, re.I)
    if qm:
        quote = qm.group(1).strip().strip('"“”')
        if quote.lower() in {"none", "n/a", "-"}:
            quote = ""
    ref = fallback_ref
    rm = re.search(r"Reference:\s*(.+)", text, re.I)
    if rm:
        cand = rm.group(1).strip()
        if cand.lower() not in {"none", "n/a", "-"}:
            ref = cand
    note = ""
    nm = re.search(r"Note:\s*(.+)", text, re.I)
    if nm:
        note = nm.group(1).strip()
    return {"verdict": verdict, "quote": quote, "reference": ref, "note": note, "raw": text[:2000]}


def parse_reference_entries(text: str) -> list[dict[str, Any]]:
    items = parse_glossary_markdown(text)
    if items:
        return items
    # Plain "Term — definition" or "Term: definition" notes
    items = parse_term_lines(text)
    return [{"term": t["term"], "definition": t["definition"], "aliases": []} for t in items]


def run_check(
    book_text: str,
    book_meta: dict[str, Any],
    book_name: str,
    reference_text: str,
    reference_name: str,
    work: Path,
    out_md: Path,
    parallel: int = PARALLEL,
) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    items = parse_reference_entries(reference_text)
    if not items:
        raise RuntimeError(
            f"No glossary or note entries could be parsed from {reference_name}. "
            "Use '**Term** — definition' or 'Term — definition' lines."
        )
    chunks = split_chunks(book_text)
    write_json(work / "chunks.json", chunks)
    log(f"Checking {len(items)} entries from {reference_name} against {book_name} ({len(chunks)} chunks)")
    check_ollama([MODEL_MAIN])
    out_dir = work / "check"
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    def work_one(idx: int, item: dict[str, Any]) -> dict[str, Any]:
        term = item["term"]
        safe = re.sub(r"[^a-z0-9]+", "_", norm_term(term))[:60] or f"item_{idx}"
        path = out_dir / f"{idx:04d}_{safe}.json"
        if path.exists():
            return read_json(path)
        log(f"Check {idx}/{len(items)}: {term}")
        passages, ref = gather_passages(term, chunks, item.get("aliases") or [])
        rec = {
            "term": term,
            "definition": item.get("definition") or "",
            "aliases": item.get("aliases") or [],
            "reference": ref,
        }
        if not passages:
            rec.update({"verdict": "Not found", "quote": "", "note": "No matching passage was found in the book.", "raw": ""})
            write_json(path, rec)
            return rec
        raw = ollama_generate(
            MODEL_MAIN,
            CHECK_PROMPT.format(term=term, definition=rec["definition"], passages=passages),
            num_predict=350,
            temperature=0.1,
        )
        parsed = parse_check_reply(raw, fallback_ref=ref)
        rec.update(parsed)
        rec["passages"] = passages
        write_json(path, rec)
        return rec

    failed: list[tuple[int, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(parallel, 3))) as ex:
        futs = {ex.submit(work_one, i, item): (i, item) for i, item in enumerate(items, start=1)}
        for fut in as_completed(futs):
            i, item = futs[fut]
            try:
                results.append(fut.result())
            except Exception as e:
                log(f"Check error on {item.get('term')}: {e}. Will retry sequentially.")
                failed.append((i, item))
    for i, item in failed:
        results.append(work_one(i, item))

    results.sort(key=lambda r: (VERDICT_ORDER.get(r.get("verdict") or "Not found", 9), sort_key(r["term"])))
    counts = {k: 0 for k in VERDICT_ORDER}
    for r in results:
        counts[r.get("verdict") or "Not found"] = counts.get(r.get("verdict") or "Not found", 0) + 1
    write_json(work / "check" / "results.json", {"counts": counts, "results": results})

    generated = ts()
    n = len(results)
    lines = [
        f"# Glossary check: {reference_name} vs {book_name}",
        "",
        f"Checked locally on {generated}. {n} entries. "
        f"Source text: {book_meta.get('words', '?')} words"
        + (f", {book_meta.get('pages')} pages." if book_meta.get("pages") else "."),
        "",
        "## Summary",
        "",
        "| Verdict | Count |",
        "| --- | ---: |",
    ]
    for k in ("Supported", "Partly supported", "Not supported", "Not found"):
        lines.append(f"| {k} | {counts.get(k, 0)} |")
    problems = [r for r in results if r.get("verdict") != "Supported"]
    lines += ["", f"## Problems first ({len(problems)})", ""]
    if not problems:
        lines.append("No unsupported or missing entries.")
        lines.append("")
    else:
        lines += ["| Term | Verdict | Note | Reference |", "| --- | --- | --- | --- |"]
        for r in problems:
            note = (r.get("note") or "").replace("|", "\\|")
            lines.append(f"| {r['term']} | {r.get('verdict')} | {note} | {r.get('reference') or ''} |")
        lines.append("")
    lines += ["## All entries", ""]
    for r in results:
        lines.append(f"### {r['term']}")
        lines.append("")
        lines.append(f"- **Verdict:** {r.get('verdict')}")
        lines.append(f"- **Definition:** {(r.get('definition') or '').rstrip('.')}.")
        if r.get("quote"):
            lines.append(f"- **Quote:** “{r['quote']}”")
        if r.get("reference"):
            lines.append(f"- **Reference:** {r['reference']}")
        if r.get("note"):
            lines.append(f"- **Note:** {r['note']}")
        lines.append("")
    md = "\n".join(lines).rstrip() + "\n"
    write_text(out_md, md)

    # Shorter chat summary: counts + problems first, then a short supported list.
    chat = [
        f"# Glossary check: {reference_name} vs {book_name}",
        "",
        f"{n} entries checked on {generated}.",
        "",
        "| Verdict | Count |",
        "| --- | ---: |",
    ]
    for k in ("Supported", "Partly supported", "Not supported", "Not found"):
        chat.append(f"| {k} | {counts.get(k, 0)} |")
    chat += ["", "## Problems first", ""]
    if not problems:
        chat.append("Every entry was supported by a passage in the book.")
        chat.append("")
    else:
        chat += ["| Term | Verdict | Note | Reference |", "| --- | --- | --- | --- |"]
        for r in problems:
            note = (r.get("note") or "").replace("|", "\\|")
            chat.append(f"| {r['term']} | {r.get('verdict')} | {note} | {r.get('reference') or ''} |")
        chat.append("")
        chat.append(f"The full report, including supported entries, is saved to `{out_md}`.")
        chat.append("")
    chat_md = "\n".join(chat).rstrip() + "\n"
    log(f"CHECK DONE. {n} entries. Supported={counts.get('Supported', 0)}, "
        f"Partly={counts.get('Partly supported', 0)}, "
        f"Not supported={counts.get('Not supported', 0)}, "
        f"Not found={counts.get('Not found', 0)}. Saved {out_md}")
    return {
        "results": results,
        "counts": counts,
        "markdown": chat_md,
        "full_markdown": md,
        "paths": {"md": str(out_md)},
    }


# --- Check-report parsing and glossary fix (building blocks for the agent) ---

FIX_REWRITE_PROMPT = """You rewrite a glossary definition so it is strictly supported by the book passages below.
Do not invent people, places, events, or details that are not in the passages.
If the old definition includes unsupported claims, drop them.
Write one or two clear sentences in the same style as a glossary entry.

Term: {term}
Old definition: {definition}
Check note: {note}

PASSAGES:
{passages}

Reply in this exact form, nothing else:
Definition: the new definition
Note: one sentence on what you changed
"""

FIX_VARIANT_PROMPT = """A glossary term was not found under this spelling. The passages may use a close spelling.

Listed term: {term}
Old definition: {definition}
Candidate names found in the book: {candidates}

PASSAGES:
{passages}

If a passage clearly uses a variant of this name, reply:
Rename: the book's exact spelling
Definition: a definition strictly from the passages
Note: one sentence
If the passages are not about this entry, reply:
Rename: none
Definition: none
Note: not in the book
"""


def parse_check_markdown(text: str) -> list[dict[str, Any]]:
    """Rebuild check results from a saved check report."""
    items: list[dict[str, Any]] = []
    blocks = re.split(r"^### ", text, flags=re.M)
    for block in blocks[1:]:
        lines = block.splitlines()
        if not lines:
            continue
        term = lines[0].strip()
        rec: dict[str, Any] = {"term": term, "definition": "", "aliases": [], "verdict": "Not found", "quote": "", "reference": "", "note": ""}
        for line in lines[1:]:
            m = re.match(r"- \*\*(Verdict|Definition|Quote|Reference|Note):\*\*\s*(.*)$", line.strip())
            if not m:
                continue
            key, val = m.group(1).lower(), m.group(2).strip()
            if key == "quote":
                val = val.strip('"“”')
            rec[key] = val.rstrip(".") if key == "definition" else val
        if rec["term"]:
            items.append(rec)
    return items


def load_check_results(path: Path | None = None, markdown: str | None = None) -> list[dict[str, Any]]:
    if path and path.exists():
        if path.suffix.lower() == ".json":
            data = read_json(path)
            if isinstance(data, dict) and "results" in data:
                return list(data["results"])
            if isinstance(data, list):
                return data
        return parse_check_markdown(path.read_text(encoding="utf-8", errors="replace"))
    if markdown:
        return parse_check_markdown(markdown)
    return []


def find_check_results(root: Path, stem: str) -> tuple[list[dict[str, Any]], Path | None]:
    """Look under Checks and _work for a prior check of this glossary stem."""
    root = Path(root)
    candidates = [
        root / "Checks" / f"{stem}_check.md",
        root / "_work" / f"{stem}_check_work" / "check" / "results.json",
        root / "_work" / f"{stem}_check" / "check" / "results.json",
    ]
    # Also accept a slightly different stem (document_glossary_check.md)
    checks = root / "Checks"
    if checks.exists():
        for p in sorted(checks.glob(f"*{stem}*_check.md")) + sorted(checks.glob(f"{stem}.md")):
            if p not in candidates:
                candidates.insert(0, p)
        for p in checks.glob("*_check.md"):
            if p not in candidates:
                candidates.append(p)
    for work in (root / "_work").glob("*check*") if (root / "_work").exists() else []:
        json_path = work / "check" / "results.json"
        if json_path.exists() and json_path not in candidates:
            candidates.append(json_path)
    for p in candidates:
        if p.exists():
            items = load_check_results(p)
            if items:
                return items, p
    return [], None


def proper_names_in_text(text: str) -> list[str]:
    found: dict[str, int] = {}
    for m in re.finditer(r"\b([A-Z][A-Za-z0-9'’\-]+(?:\s+[A-Z][A-Za-z0-9'’\-]+){0,3})\b", text):
        name = m.group(1).strip()
        if len(name) < 3 or name.lower() in COMMON_TERMS or name.lower() in AUTHOR_NAMES:
            continue
        found[name] = found.get(name, 0) + 1
    # hyphenated lowercase place-style tokens already capitalized in source
    for m in re.finditer(r"\b([A-Za-z][A-Za-z0-9]*-[A-Za-z0-9][A-Za-z0-9\-]*)\b", text):
        name = m.group(1)
        if len(name) >= 4:
            found[name] = found.get(name, 0) + 1
    return [n for n, _ in sorted(found.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))]


def fuzzy_name_candidates(term: str, names: list[str], limit: int = 6) -> list[str]:
    needle = norm_term(term)
    compact = re.sub(r"[^a-z0-9]+", "", needle)
    scored: list[tuple[float, str]] = []
    seen = set()
    for name in names:
        key = norm_term(name)
        if key in seen:
            continue
        seen.add(key)
        cand_c = re.sub(r"[^a-z0-9]+", "", key)
        if not cand_c:
            continue
        ratio = SequenceMatcher(None, compact, cand_c).ratio()
        dist = edit_distance(compact, cand_c)
        max_len = max(len(compact), len(cand_c), 1)
        if compact and (compact in cand_c or cand_c in compact) and min(len(compact), len(cand_c)) >= 4:
            ratio = max(ratio, 0.82)
        if ratio >= 0.72 or (dist <= 2 and max_len >= 4) or (dist <= 3 and max_len >= 7):
            scored.append((ratio, name))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [n for _, n in scored[:limit]]


def _parse_fix_reply(raw: str) -> dict[str, str]:
    rec = {"definition": "", "note": "", "rename": ""}
    dm = re.search(r"Definition:\s*(.+)", raw, re.I)
    if dm:
        rec["definition"] = dm.group(1).strip().rstrip(".")
        if rec["definition"].lower() in {"none", "n/a", "-"}:
            rec["definition"] = ""
    nm = re.search(r"Note:\s*(.+)", raw, re.I)
    if nm:
        rec["note"] = nm.group(1).strip()
    rm = re.search(r"Rename:\s*(.+)", raw, re.I)
    if rm:
        rec["rename"] = rm.group(1).strip()
        if rec["rename"].lower() in {"none", "n/a", "-"}:
            rec["rename"] = ""
    return rec


def run_fix(
    book_text: str,
    book_meta: dict[str, Any],
    book_name: str,
    reference_text: str,
    reference_name: str,
    work: Path,
    out_md: Path,
    out_txt: Path,
    changelog_md: Path,
    check_results: list[dict[str, Any]] | None = None,
    check_path: Path | None = None,
    parallel: int = PARALLEL,
) -> dict[str, Any]:
    """Rewrite unsupported glossary entries from book passages. Never overwrites the original."""
    work.mkdir(parents=True, exist_ok=True)
    items = parse_reference_entries(reference_text)
    if not items:
        raise RuntimeError(f"No glossary entries could be parsed from {reference_name}.")
    results = list(check_results or [])
    if not results and check_path:
        results = load_check_results(check_path)
    if not results:
        log("No saved check results; running a check first.")
        check_out = work / "pre_fix_check.md"
        checked = run_check(
            book_text, book_meta, book_name, reference_text, reference_name,
            work=work / "pre_fix_check", out_md=check_out, parallel=parallel,
        )
        results = checked["results"]
    by_term = {norm_term(r["term"]): r for r in results}
    chunks = split_chunks(book_text)
    write_json(work / "chunks.json", chunks)
    names = proper_names_in_text(book_text)
    check_ollama([MODEL_MAIN])

    kept: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    changelog: list[dict[str, Any]] = []
    counts = {"unchanged": 0, "corrected": 0, "renamed": 0, "removed": 0}

    fix_dir = work / "fix"
    fix_dir.mkdir(parents=True, exist_ok=True)

    def fix_one(idx: int, item: dict[str, Any]) -> dict[str, Any]:
        term = item["term"]
        rec = by_term.get(norm_term(term), {})
        verdict = rec.get("verdict") or "Not found"
        base = {
            "term": term,
            "definition": item.get("definition") or rec.get("definition") or "",
            "aliases": list(item.get("aliases") or rec.get("aliases") or []),
            "verdict": verdict,
            "action": "unchanged",
            "old_definition": item.get("definition") or rec.get("definition") or "",
            "old_term": term,
            "reference": rec.get("reference") or "",
            "quote": rec.get("quote") or "",
            "note": rec.get("note") or "",
        }
        safe = re.sub(r"[^a-z0-9]+", "_", norm_term(term))[:60] or f"item_{idx}"
        path = fix_dir / f"{idx:04d}_{safe}.json"
        if path.exists():
            return read_json(path)

        if verdict == "Supported":
            write_json(path, base)
            return base

        if verdict in {"Partly supported", "Not supported"}:
            log(f"Fix {idx}: rewrite {term} ({verdict})")
            passages, ref = gather_passages(term, chunks, base["aliases"])
            if rec.get("quote"):
                passages = (passages + f"\n\n[Quoted in check]\n{rec['quote']}").strip()
            if not passages:
                base.update({"action": "removed", "note": "No passage remained to support a rewrite."})
                write_json(path, base)
                return base
            raw = ollama_generate(
                MODEL_MAIN,
                FIX_REWRITE_PROMPT.format(
                    term=term, definition=base["old_definition"],
                    note=rec.get("note") or "", passages=passages,
                ),
                num_predict=250,
                temperature=0.1,
            )
            parsed = _parse_fix_reply(raw)
            if parsed["definition"]:
                base["definition"] = parsed["definition"]
                base["action"] = "corrected"
                base["reference"] = rec.get("reference") or ref
                base["note"] = parsed["note"] or rec.get("note") or ""
                base["raw"] = raw[:2000]
            else:
                base["action"] = "removed"
                base["note"] = parsed["note"] or "The model could not form a supported definition."
            write_json(path, base)
            return base

        # Not found: try fuzzy spelling variants
        log(f"Fix {idx}: search variants for {term}")
        candidates = fuzzy_name_candidates(term, names)
        passages = ""
        ref = rec.get("reference") or ""
        used_name = term
        for cand in [term] + candidates:
            passages, ref = gather_passages(cand, chunks, [])
            if passages:
                used_name = cand
                break
        if not passages:
            base.update({"action": "removed", "note": rec.get("note") or "No matching passage was found in the book."})
            write_json(path, base)
            return base
        raw = ollama_generate(
            MODEL_MAIN,
            FIX_VARIANT_PROMPT.format(
                term=term, definition=base["old_definition"],
                candidates=", ".join(candidates) or used_name, passages=passages,
            ),
            num_predict=250,
            temperature=0.1,
        )
        parsed = _parse_fix_reply(raw)
        new_name = parsed["rename"] or (used_name if used_name != term else "")
        if parsed["definition"] and new_name:
            base["term"] = new_name
            base["definition"] = parsed["definition"]
            base["action"] = "renamed"
            base["reference"] = ref
            base["note"] = parsed["note"] or f"Renamed to the book's spelling ({new_name})."
            if term not in base["aliases"] and norm_term(term) != norm_term(new_name):
                base["aliases"] = list(base["aliases"]) + [term]
            base["raw"] = raw[:2000]
        elif parsed["definition"]:
            base["definition"] = parsed["definition"]
            base["action"] = "corrected"
            base["reference"] = ref
            base["note"] = parsed["note"] or ""
            base["raw"] = raw[:2000]
        else:
            base["action"] = "removed"
            base["note"] = parsed["note"] or "No matching passage was found in the book."
        write_json(path, base)
        return base

    finished: list[dict[str, Any]] = []
    failed: list[tuple[int, dict[str, Any]]] = []
    with ThreadPoolExecutor(max_workers=max(1, min(parallel, 3))) as ex:
        futs = {ex.submit(fix_one, i, item): (i, item) for i, item in enumerate(items, start=1)}
        for fut in as_completed(futs):
            i, item = futs[fut]
            try:
                finished.append(fut.result())
            except Exception as e:
                log(f"Fix error on {item.get('term')}: {e}. Will retry sequentially.")
                failed.append((i, item))
    for i, item in failed:
        finished.append(fix_one(i, item))

    for rec in finished:
        action = rec.get("action") or "unchanged"
        if action == "unchanged":
            counts["unchanged"] += 1
            kept.append(rec)
        elif action == "removed":
            counts["removed"] += 1
            removed.append(rec)
            changelog.append(rec)
        else:
            if action == "renamed":
                counts["renamed"] += 1
            else:
                counts["corrected"] += 1
            kept.append(rec)
            changelog.append(rec)

    kept.sort(key=lambda r: sort_key(r["term"]))
    title = f"Glossary of {Path(reference_name).stem}"
    md, txt = write_glossary_files(kept, book_meta, out_md, out_txt, title, book_name)
    if removed:
        md = md.rstrip() + "\n\n## Removed - not in book\n\n"
        for rec in sorted(removed, key=lambda r: sort_key(r["term"])):
            md += f"**{rec['old_term']}** — {rec.get('old_definition') or ''}  \n"
            md += f"*Removed:* {rec.get('note') or 'Not found in the book.'}\n\n"
        write_text(out_md, md)

    cl_lines = [
        f"# Changelog: {Path(out_md).name}",
        "",
        f"Fixed locally on {ts()} from {reference_name} against {book_name}.",
        "",
        f"- Unchanged (supported): {counts['unchanged']}",
        f"- Corrected: {counts['corrected']}",
        f"- Renamed: {counts['renamed']}",
        f"- Removed: {counts['removed']}",
        "",
        "| Term | Action | Old | New | Reference |",
        "| --- | --- | --- | --- | --- |",
    ]
    for rec in changelog:
        old = (rec.get("old_definition") or "").replace("|", "\\|")
        new = (rec.get("definition") or ("(removed)" if rec.get("action") == "removed" else "")).replace("|", "\\|")
        term_col = rec.get("term") or rec.get("old_term")
        if rec.get("action") == "renamed":
            term_col = f"{rec.get('old_term')} → {rec.get('term')}"
        cl_lines.append(
            f"| {term_col} | {rec.get('action')} | {old} | {new} | {rec.get('reference') or ''} |"
        )
    changelog_text = "\n".join(cl_lines).rstrip() + "\n"
    write_text(changelog_md, changelog_text)

    verified = (
        f"verified: {counts['unchanged']} supported, "
        f"{counts['corrected'] + counts['renamed']} corrected, "
        f"{counts['removed']} removed"
    )
    log(f"FIX DONE. {verified}. Saved {out_md}")
    write_json(work / "fix" / "results.json", {"counts": counts, "kept": kept, "removed": removed, "changelog": changelog})
    return {
        "terms": kept,
        "removed": removed,
        "changelog": changelog,
        "counts": counts,
        "verified": verified,
        "markdown": md,
        "text": txt,
        "changelog_markdown": changelog_text,
        "paths": {"md": str(out_md), "txt": str(out_txt), "changelog": str(changelog_md)},
    }


def run_glossary_verified(
    text: str,
    meta: dict[str, Any],
    work: Path,
    out_md: Path,
    out_txt: Path,
    source_name: str,
    title: str = "Glossary",
    parallel: int = PARALLEL,
    auto_verify: bool = True,
) -> dict[str, Any]:
    """Build a glossary, then (by default) check it against the source and fix unsupported entries."""
    built = run_glossary(text, meta, work, out_md, out_txt, source_name, title=title, parallel=parallel)
    if not auto_verify:
        built["verified"] = "verification skipped"
        return built
    check_work = work / "auto_check"
    check_md = work / "auto_check.md"
    checked = run_check(
        text, meta, source_name, built["markdown"], out_md.name,
        work=check_work, out_md=check_md, parallel=parallel,
    )
    # Write verified outputs to versioned siblings if the first files already exist
    fix_md = out_md if not out_md.exists() else out_md.with_name(out_md.stem + "_verified" + out_md.suffix)
    # out_md already exists (we just wrote it). Always use a _verified / versioned name beside it.
    fix_md = out_md.with_name(out_md.stem + "_verified" + out_md.suffix)
    fix_txt = out_txt.with_name(out_txt.stem + "_verified" + out_txt.suffix)
    log_md = out_md.with_name(out_md.stem + "_verified_changelog.md")
    fixed = run_fix(
        text, meta, source_name, built["markdown"], out_md.name,
        work=work / "auto_fix", out_md=fix_md, out_txt=fix_txt, changelog_md=log_md,
        check_results=checked["results"], parallel=parallel,
    )
    built["check"] = {"counts": checked["counts"], "paths": checked["paths"]}
    built["fix"] = fixed
    built["verified"] = fixed["verified"]
    built["markdown"] = fixed["markdown"]
    built["paths"] = {**built["paths"], **fixed["paths"], "check": checked["paths"]["md"]}
    return built
