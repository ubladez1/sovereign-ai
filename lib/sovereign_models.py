"""One place for every model name and backend choice in Sovereign.

Defaults below are the models installed today. The Windows speedups deploy writes
``sovereign_models.json`` next to this file (in the Open WebUI lib folder) to swap
models or backends without editing code; deleting that file rolls back to these
defaults. Environment variables ``SOVEREIGN_MODEL_<KEY>`` (for example
``SOVEREIGN_MODEL_MAIN``) override both.

Rule: US or allied models only. Nothing Chinese or Chinese-derived, nothing abliterated.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

CONFIG_NAME = "sovereign_models.json"

DEFAULTS: dict[str, Any] = {
    # Ollama tags
    "main": "gemma4:26b-a4b-it-qat",                         # chat, files, web, long documents
    "bolt": "nemotron-3.5-bolt:e4b",              # optional router fallback and vision helper
    "lightning": "nemotron-3.5-lightning:latest",  # long multi-step agent jobs
    "vision": "",                                 # "" = main model handles images
    "agent": "",                                  # "" = main model runs the agent route
    "embed": "nomic-embed-text",                  # Open WebUI document embeddings (Ollama)
    "reranker": "ibm-granite/granite-embedding-reranker-english-r2",  # Hugging Face id
    # CPU sentence encoder for the router (sentence-transformers, ~80 MB, never on the GPU)
    "router_encoder": "sentence-transformers/all-MiniLM-L6-v2",
    "router_mode": "knn",                         # "knn" (rules -> kNN -> chat) or "bolt" (old behaviour)
    "router_knn_threshold": 0.55,
    "router_knn_threshold_costly": 0.62,          # agent / image / web need more confidence
    "num_ctx": 16384,
    # Backends: "ollama" or "llama_server:<profile>" (profiles live in llama_profiles.json)
    "backend_main": "ollama",
    "keep_alive": "5m",  # how long Ollama models and resident llama-server profiles stay loaded after the last turn
    "fallback_main": "",  # Ollama tag used when the main model's llama-server can't start ("" = same tag as main)
    "backend_lightning": "ollama",
}

_cache: dict[str, Any] | None = None


def _config_paths() -> list[Path]:
    here = Path(__file__).resolve().parent
    paths = [here / CONFIG_NAME]
    data = os.environ.get("DATA_DIR") or os.environ.get("OPEN_WEBUI_DATA_DIR")
    if data:
        paths.append(Path(data) / "lib" / CONFIG_NAME)
    return paths


def load(refresh: bool = False) -> dict[str, Any]:
    global _cache
    if _cache is not None and not refresh:
        return _cache
    cfg = dict(DEFAULTS)
    for p in _config_paths():
        try:
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    cfg.update({k: v for k, v in data.items() if not str(k).startswith("_")})
                break
        except Exception:
            continue
    for key in list(cfg):
        env = os.environ.get(f"SOVEREIGN_MODEL_{key.upper()}")
        if env is not None and env != "":
            cur = DEFAULTS.get(key)
            try:
                cfg[key] = type(cur)(env) if isinstance(cur, (int, float)) and not isinstance(cur, bool) else env
            except ValueError:
                pass
    _cache = cfg
    return cfg


def get(key: str) -> Any:
    return load().get(key, DEFAULTS.get(key))


def main_model() -> str:
    return str(get("main"))


def bolt_model() -> str:
    return str(get("bolt"))


def lightning_model() -> str:
    return str(get("lightning"))


def vision_model() -> str:
    return str(get("vision") or get("main"))


def agent_model() -> str:
    return str(get("agent") or get("main"))


def keep_alive() -> str:
    return str(get("keep_alive") or "5m")


def keep_alive_seconds() -> int:
    v = keep_alive().strip().lower()
    mult = {"s": 1, "m": 60, "h": 3600}
    try:
        return int(float(v[:-1]) * mult[v[-1]]) if v[-1] in mult else int(float(v))
    except (ValueError, IndexError):
        return 300


def num_ctx() -> int:
    try:
        return int(get("num_ctx"))
    except (TypeError, ValueError):
        return 16384


def all_ollama_models() -> list[str]:
    seen: list[str] = []
    for key in ("bolt", "main", "lightning", "vision", "agent"):
        name = str(get(key) or "")
        if name and name not in seen:
            seen.append(name)
    return seen


def backend_for(model: str) -> str:
    """Return "ollama" or "llama_server:<profile>" for a model name."""
    cfg = load()
    if model and model == cfg.get("lightning"):
        return str(cfg.get("backend_lightning") or "ollama")
    if model and model == cfg.get("main"):
        return str(cfg.get("backend_main") or "ollama")
    return "ollama"


def model_for_route(route: str, has_images: bool = False) -> str:
    if has_images or route == "vision":
        return vision_model()
    if route == "agent":
        return agent_model()
    return main_model()


# Backwards-compatible constants (read once at import; use the functions for live values).
MAIN = main_model()
BOLT = bolt_model()
LIGHTNING = lightning_model()
