"""Classify a user turn: rules, then CPU embedding kNN, then default `chat`.

Bolt is only asked to classify when it is already loaded in Ollama (/api/ps), so a
text turn never evicts Gemma. If the kNN encoder cannot load, the old behaviour
(rules, then Bolt, then fallback) is kept.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import glossary_engine as ge
import sovereign_models as models

BOLT = models.bolt_model()
GEMMA = models.main_model()
LIGHTNING = models.lightning_model()

ROUTES = ("glossary", "summary", "check", "vision", "web", "files", "agent", "image", "quick", "chat")

# Which model answers each route (live values come from sovereign_models).
ROUTE_MODELS = {r: models.model_for_route(r) for r in ROUTES}
ROUTE_MODELS["image"] = None
ROUTE_MODELS["route"] = BOLT

ROUTE_LABELS = {
    "glossary": "Long-document glossary",
    "summary": "Long-document summary",
    "check": "Long-document check",
    "files": "Document question",
    "chat": "Main chat",
    "web": "Web search + answer",
    "vision": "Image question",
    "quick": "Quick reply",
    "agent": "Multi-step reasoning",
    "image": "Image generation (FLUX.1 schnell)",
}

CLASSIFY_PROMPT = """You route a local AI assistant. Reply with ONE word only:
glossary | summary | check | vision | web | files | agent | image | quick | chat

glossary = build a glossary from a long document
summary = summarize a long document
check = verify a glossary or notes against a long document
vision = the user sent an image to interpret
web = needs current, recent, or online information
files = a question about a small attached document
agent = multi-step plan, tool-like work, or complex reasoning
image = draw, paint, or generate a new picture
quick = a short factual question that can be answered in a few sentences
chat = normal conversation, writing, or explanation

Use the recent conversation to resolve follow-ups such as "do that" or "add that".
If the latest message clearly continues a prior request, pick the route for that prior request.

Recent conversation:
{recent}

User message:
{message}

Attachments: {attachments}
"""

# Short replies that only make sense with the previous user turn.
FOLLOWUP_RE = re.compile(
    r"^\s*(?:please\s+)?(?:"
    r"do\s+(?:that|it|this)|please\s+do|go\s+ahead|continue|keep\s+going|"
    r"same(?:\s+thing)?|and\s+then|also(?:\s+do)?"
    r"|add\s+that(?:\s+\w+)*"
    r"|should\s+i\s+add\s+that"
    r"|can\s+you\s+(?:do\s+)?that"
    r"|what\s+about\s+that"
    r"|do\s+the\s+same"
    r")\b",
    re.I,
)


def is_followup(message: str) -> bool:
    return bool(FOLLOWUP_RE.search((message or "").strip()))


BOT_WORDS = (
    r"\b(e-?mails?|my mail|unread|inbox|calendar|my schedule|agenda|appointments?|meetings? (?:today|tomorrow)|"
    r"home assistant|turn (?:on|off) the|thermostat|roomba|vacuum|run (?:this |the |my )?(?:python|script|\.py))\b"
)


def rule_route(
    message: str,
    docs: list[dict],
    has_images: bool,
    previous_user: str = "",
    _followup_resolved: bool = False,
) -> Optional[str]:
    if previous_user and not _followup_resolved and is_followup(message):
        prior = rule_route(previous_user, docs, has_images, _followup_resolved=True)
        if prior:
            return prior
    msg = (message or "").strip()
    low = msg.lower()
    from doc_files import is_large
    large = [d for d in docs if is_large(d)]


    check_words = r"\b(check|verify|verif(?:y|ication)|accurate|correct(?:ness)?|supported|against the book|compare)\b"
    gloss_words = r"\b(glossar\w*|term list|define the terms|index of (?:terms|names))\b"
    sum_words = r"\b(summar(?:y|ize|ise)|overview|tl;dr|tldr)\b"

    if (large and len(docs) >= 2) or (len(docs) >= 2 and re.search(check_words, low)):
        if re.search(check_words, low) or re.search(r"glossar", low) or len(docs) >= 2 and re.search(check_words, low):
            # Two files + check/glossary/verify wording, or two files where one is a glossary
            names = " ".join((d.get("name") or "") for d in docs).lower()
            if re.search(check_words, low) or "glossar" in names:
                return "check"
    if large and re.search(check_words, low) and len(docs) >= 2:
        return "check"
    if large and re.search(gloss_words, low):
        return "glossary"
    if large and re.search(sum_words, low):
        return "summary"
    if len(docs) >= 2 and ("glossar" in " ".join((d.get("name") or "") for d in docs).lower()):
        if re.search(check_words, low) or not re.search(gloss_words, low):
            # book + glossary uploaded: default to check if they didn't ask to rebuild
            if re.search(sum_words, low):
                return "summary"
            if re.search(r"\b(make|build|create|generate|extract)\b", low) and re.search(gloss_words, low):
                return "glossary"
            return "check"

    image_words = r"\b(draw|paint|illustrate|sketch|render)\b|\b(generate|make|create|compose)\b.{0,40}\b(image|picture|illustration|artwork|photo|drawing)\b|\b(image|picture|illustration|artwork) of\b"
    if re.search(image_words, low):
        return "image"

    if has_images and not large:
        return "vision"
    if has_images and not re.search(r"glossar|summar|check|verif", low):
        return "vision"

    # Bot tools (mail, calendar, Home Assistant, Python runner) live on the agent route.
    if not docs and re.search(BOT_WORDS, low):
        return "agent"

    if re.search(
        r"\b(today|tonight|this week|latest|current|right now|news|stock price|weather|who won|score|headline|search the web|look up online|on the internet)\b",
        low,
    ):
        return "web"

    if re.search(
        r"\b(step by step|step-by-step|multi-?step|make a plan|action plan|break this down|agent|reason carefully|work through|first do this then|research and then)\b",
        low,
    ):
        return "agent"

    if docs and not large:
        return "files"

    # Very short, simple questions (not greetings or open conversation)
    if (
        not docs
        and len(low.split()) <= 8
        and re.search(
            r"^(what|who|when|where|why|how many|how much|how old|what['’]?s|is |are |do |does |can |define |explain )\b",
            low,
        )
        and not re.search(r"\b(you|your|we should|feel|think about)\b", low)
    ):
        return "quick"
    return None


def bolt_classify(
    message: str,
    docs: list[dict],
    has_images: bool,
    recent_context: str = "",
) -> str:
    attach = ", ".join(
        f"{d.get('name')} ({(d.get('meta') or {}).get('words', '?')} words)" for d in docs
    ) or "none"
    if has_images:
        attach = (attach + "; image(s) attached").strip("; ")
    raw = ge.ollama_generate(
        models.bolt_model(),
        CLASSIFY_PROMPT.format(
            message=message or "(empty)",
            attachments=attach or "none",
            recent=recent_context.strip() or "(none)",
        ),
        num_predict=8,
        temperature=0.0,
    )
    word = re.sub(r"[^a-z]+", "", raw.strip().split()[0].lower()) if raw.strip() else ""
    aliases = {"summarize": "summary", "summarise": "summary", "verify": "check", "picture": "image", "draw": "image", "search": "web"}
    word = aliases.get(word, word)
    if word in ROUTE_MODELS:
        return word
    return "chat"


def bolt_loaded() -> bool:
    """True only if Bolt is already resident in Ollama (so asking it costs no swap)."""
    try:
        import llm_backend

        bolt = models.bolt_model()
        names = llm_backend.loaded_ollama_models()
        if ":" not in bolt:
            bolt += ":latest"
        return bolt in names
    except Exception:
        return False


def _legacy_classify(message, docs, has_images, recent_context) -> tuple[str, str]:
    try:
        route = bolt_classify(message, docs, has_images, recent_context=recent_context)
        return route, "bolt"
    except Exception:
        if has_images:
            return "vision", "fallback"
        if docs:
            return "files", "fallback"
        return "chat", "fallback"


def knn_route(message: str, docs: list[dict], has_images: bool, previous_user: str = "") -> tuple[Optional[str], float, bool]:
    """Return (route or None, confidence, encoder_available)."""
    try:
        import route_knn
        from doc_files import is_large

        router = route_knn.get_router()
        if not router.available:
            return None, 0.0, False
        text = message or ""
        if previous_user and is_followup(text):
            text = previous_user + "\n" + text
        allowed = router.allowed(bool(docs), any(is_large(d) for d in docs), has_images)
        route, conf = router.predict(text, allowed)
        return route, conf, True
    except Exception:
        return None, 0.0, False


def classify(
    message: str,
    docs: list[dict],
    has_images: bool,
    recent_context: str = "",
    previous_user: str = "",
) -> tuple[str, str]:
    """Return (route, how). how is rules | knn:<score> | bolt | default | fallback."""
    ruled = rule_route(message, docs, has_images, previous_user=previous_user)
    if ruled:
        return ruled, "rules"
    if str(models.get("router_mode")) == "bolt":
        return _legacy_classify(message, docs, has_images, recent_context)
    route, conf, available = knn_route(message, docs, has_images, previous_user)
    if not available:
        # Encoder failed to load: keep the old behaviour.
        return _legacy_classify(message, docs, has_images, recent_context)
    if route:
        return route, f"knn:{conf:.2f}"
    if has_images:
        return "vision", "default"
    if bolt_loaded():
        try:
            return bolt_classify(message, docs, has_images, recent_context=recent_context), "bolt"
        except Exception:
            pass
    if docs:
        return "files", "default"
    return "chat", "default"


def web_search(query: str, max_results: int = 5) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    try:
        from open_webui.retrieval.web.duckduckgo import search_duckduckgo

        raw = search_duckduckgo(query, max_results)
        for item in raw or []:
            if isinstance(item, dict):
                results.append({
                    "title": item.get("title") or item.get("name") or "",
                    "url": item.get("link") or item.get("url") or item.get("href") or "",
                    "snippet": item.get("snippet") or item.get("body") or item.get("content") or "",
                })
        if results:
            return results[:max_results]
    except Exception:
        pass
    for mod in ("ddgs", "duckduckgo_search"):
        try:
            DDGS = __import__(mod, fromlist=["DDGS"]).DDGS
            with DDGS() as ddg:
                for item in ddg.text(query, max_results=max_results) or []:
                    results.append({
                        "title": item.get("title") or "",
                        "url": item.get("href") or item.get("url") or "",
                        "snippet": item.get("body") or item.get("snippet") or "",
                    })
            if results:
                return results[:max_results]
        except Exception:
            continue
    # HTML lite fallback
    try:
        import urllib.parse
        import urllib.request

        q = urllib.parse.urlencode({"q": query})
        req = urllib.request.Request(
            f"https://html.duckduckgo.com/html/?{q}",
            headers={"User-Agent": "Mozilla/5.0"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            html = resp.read().decode("utf-8", errors="replace")
        for m in re.finditer(
            r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?class="result__snippet"[^>]*>(.*?)</(?:a|td|div)',
            html,
            re.I | re.S,
        ):
            title = re.sub("<[^>]+>", "", m.group(2))
            snip = re.sub("<[^>]+>", "", m.group(3))
            results.append({"title": title.strip(), "url": m.group(1), "snippet": re.sub(r"\s+", " ", snip).strip()})
            if len(results) >= max_results:
                break
    except Exception:
        pass
    return results
