"""CPU embedding kNN router step for Sovereign (no GPU, never evicts Gemma).

Encoder: sentence-transformers/all-MiniLM-L6-v2 (Microsoft MiniLM, Apache 2.0, ~80 MB).
Examples: router_examples.jsonl (seed) plus router_labels.jsonl (your labeled turns,
written by scripts/windows/speedups/router_eval.py). If the encoder cannot load,
``KnnRouter.available`` is False and intent_router falls back to the old behaviour.
"""

from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import sovereign_models as models

HERE = Path(__file__).resolve().parent
SEED_FILE = HERE / "router_examples.jsonl"
USER_FILE_NAME = "router_labels.jsonl"
COSTLY = {"agent", "image", "web"}
DOC_ROUTES = {"files", "summary", "glossary", "check"}
LARGE_DOC_ROUTES = {"summary", "glossary", "check"}

Encoder = Callable[[Sequence[str]], list[list[float]]]


def load_examples(paths: Iterable[Path]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for p in paths:
        if not p or not Path(p).exists():
            continue
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            text, route = (row.get("text") or "").strip(), (row.get("route") or row.get("label") or "").strip()
            if text and route:
                out.append((text, route))
    return out


def _normalize(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _st_encoder(name: str) -> Encoder:
    from sentence_transformers import SentenceTransformer  # imported lazily

    model = SentenceTransformer(name, device="cpu")

    def enc(texts: Sequence[str]) -> list[list[float]]:
        return [list(map(float, row)) for row in model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)]

    return enc


class KnnRouter:
    def __init__(self, examples: list[tuple[str, str]], encoder: Optional[Encoder] = None, k: int = 5,
                 threshold: float | None = None, threshold_costly: float | None = None):
        self.examples = examples
        self.k = k
        self.threshold = float(threshold if threshold is not None else models.get("router_knn_threshold"))
        self.threshold_costly = float(threshold_costly if threshold_costly is not None else models.get("router_knn_threshold_costly"))
        self.error = ""
        self._encoder = encoder
        self._vectors: list[list[float]] = []
        try:
            if self._encoder is None:
                self._encoder = _st_encoder(str(models.get("router_encoder")))
            self._vectors = [_normalize(v) for v in self._encoder([t for t, _ in examples])] if examples else []
        except Exception as e:  # missing package, no model cache, offline first run...
            self._encoder = None
            self.error = f"{type(e).__name__}: {e}"

    @property
    def available(self) -> bool:
        return self._encoder is not None and bool(self._vectors)

    def allowed(self, has_docs: bool, has_large: bool, has_images: bool) -> set[str]:
        labels = {r for _, r in self.examples}
        if not has_docs:
            labels -= DOC_ROUTES
        elif not has_large:
            labels -= LARGE_DOC_ROUTES
        if not has_images:
            labels.discard("vision")
        return labels

    def predict(self, message: str, allowed: Optional[set[str]] = None) -> tuple[Optional[str], float]:
        """Return (route, confidence) or (None, best_score) when below threshold."""
        if not self.available or not (message or "").strip():
            return None, 0.0
        q = _normalize(self._encoder([message])[0])
        scored = []
        for vec, (_, route) in zip(self._vectors, self.examples):
            if allowed is not None and route not in allowed:
                continue
            scored.append((sum(a * b for a, b in zip(q, vec)), route))
        if not scored:
            return None, 0.0
        scored.sort(reverse=True)
        top = scored[: self.k]
        votes: dict[str, float] = {}
        for s, r in top:
            votes[r] = votes.get(r, 0.0) + max(s, 0.0)
        best = max(votes, key=votes.get)
        conf = max(s for s, r in top if r == best)  # best neighbour similarity for the winner
        need = self.threshold_costly if best in COSTLY else self.threshold
        if conf >= need:
            return best, conf
        return None, conf


# Open WebUI re-executes the lib modules on every request, so keep the loaded encoder
# in a holder module that survives those reloads (rebuilt when example files change).
import sys
import types

_holder = sys.modules.setdefault("_sovereign_knn_cache", types.ModuleType("_sovereign_knn_cache"))
if not hasattr(_holder, "lock"):
    _holder.lock = threading.Lock()
    _holder.router = None
    _holder.stamp = None
_lock = _holder.lock


def user_label_paths() -> list[Path]:
    paths = [HERE / USER_FILE_NAME]
    data = os.environ.get("DATA_DIR") or os.environ.get("OPEN_WEBUI_DATA_DIR")
    if data:
        paths.append(Path(data) / "lib" / USER_FILE_NAME)
    return paths


def _example_paths() -> list[Path]:
    seen, paths = set(), []
    for path in [SEED_FILE, *user_label_paths()]:
        key = str(Path(path).resolve())
        if key not in seen:
            seen.add(key)
            paths.append(Path(path))
    return paths


def _stamp(paths: list[Path]) -> tuple:
    return tuple((str(p), p.stat().st_mtime if p.exists() else 0) for p in paths)


def get_router() -> KnnRouter:
    with _lock:
        paths = _example_paths()
        stamp = _stamp(paths)
        if _holder.router is None or (_holder.stamp is not None and _holder.stamp != stamp):
            _holder.router = KnnRouter(load_examples(paths))
            _holder.stamp = stamp
        return _holder.router


def set_router(router: Optional[KnnRouter]) -> None:
    """For tests and the eval script (a manually set router is kept until replaced)."""
    with _lock:
        _holder.router = router
        _holder.stamp = None
