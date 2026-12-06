"""Chat calls for Sovereign: Ollama by default, llama.cpp llama-server when configured.

llama-server profiles (written by the Windows speedups deploy) live in
``llama_profiles.json`` next to this file::

    {"lightning": {"exe": "...\\llama-server.exe", "port": 8091,
                   "args": ["-m", "...gguf", "-ngl", "999", "--n-cpu-moe", "30", ...],
                   "unload_after_job": true}}

A profile is started on demand (Ollama models are unloaded first so VRAM is free),
spoken to through its OpenAI-compatible API, and stopped again after the job when
``unload_after_job`` is true. Messages and replies are converted to and from the
Ollama shape so the agent loop does not care which backend answered.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import sovereign_models as models

OLLAMA = "http://127.0.0.1:11434"
PROFILES_NAME = "llama_profiles.json"
_started: dict[str, subprocess.Popen] = {}


# ---------------------------------------------------------------- helpers
def _http(method: str, url: str, data: Any = None, timeout: float = 600) -> dict[str, Any]:
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode() or "{}"
    return json.loads(raw)


def _ollama_url() -> str:
    try:
        import glossary_engine as ge

        return str(getattr(ge, "OLLAMA", OLLAMA) or OLLAMA).rstrip("/")
    except Exception:
        return OLLAMA


def load_profiles() -> dict[str, dict[str, Any]]:
    for p in (Path(__file__).resolve().parent / PROFILES_NAME,):
        try:
            if p.exists():
                data = json.loads(p.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}


def _pid_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "AIStack" / "llama"
    base.mkdir(parents=True, exist_ok=True)
    return base


def loaded_ollama_models(timeout: float = 2.0) -> list[str]:
    """Names from Ollama /api/ps; empty list if Ollama is unreachable."""
    try:
        data = _http("GET", f"{_ollama_url()}/api/ps", timeout=timeout)
    except Exception:
        return []
    return [m.get("name") or m.get("model") or "" for m in data.get("models") or []]


def unload_ollama_models() -> None:
    for name in loaded_ollama_models():
        try:
            _http("POST", f"{_ollama_url()}/api/generate", {"model": name, "prompt": "", "keep_alive": 0, "stream": False}, timeout=60)
        except Exception:
            pass


# ---------------------------------------------------------------- llama-server lifecycle
def _healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def stop_profile(name: str) -> None:
    proc = _started.pop(name, None)
    if proc is not None:
        try:
            proc.terminate()
            proc.wait(timeout=20)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    pid_file = _pid_dir() / f"{name}.pid"
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text().strip())
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
            else:
                os.kill(pid, 15)
        except Exception:
            pass
        pid_file.unlink(missing_ok=True)


def _log_fallback(profile: str, model: str, err: Exception) -> None:
    try:
        with open(_pid_dir() / "fallback.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {profile} -> Ollama {model}: {type(err).__name__}: {err}\n")
    except Exception:
        pass


def _gpu_free_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, stdin=subprocess.DEVNULL).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def stop_all_profiles() -> list[str]:
    """Stop every configured llama-server profile (e.g. before ComfyUI needs the GPU)."""
    stopped = []
    for name, prof in load_profiles().items():
        port = int(prof.get("port") or 0)
        if name in _started or (_pid_dir() / f"{name}.pid").exists() or (port and _healthy(port)):
            stop_profile(name)
            stopped.append(name)
    return stopped


def ensure_profile(name: str, timeout_s: int = 240) -> int:
    profiles = load_profiles()
    prof = profiles.get(name)
    if not prof:
        raise RuntimeError(f"llama-server profile '{name}' is not configured ({PROFILES_NAME}).")
    port = int(prof.get("port") or 8091)
    if _healthy(port):
        return port
    # One GPU: stop any other profile and free Ollama's VRAM first.
    for other in profiles:
        if other != name:
            stop_profile(other)
    unload_ollama_models()
    need = int(prof.get("min_free_mib") or 0)
    if need:
        free = _gpu_free_mib()
        if free is not None and free < need:
            raise RuntimeError(f"only {free} MiB VRAM free, profile '{name}' needs {need} MiB (another app is using the GPU)")
    exe = prof["exe"]
    args = [str(a) for a in prof.get("args") or []]
    log_dir = _pid_dir()
    log = open(log_dir / f"{name}.log", "ab")
    flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
    proc = subprocess.Popen([exe, *args, "--host", "127.0.0.1", "--port", str(port)], stdout=log, stderr=log, creationflags=flags)
    _started[name] = proc
    (log_dir / f"{name}.pid").write_text(str(proc.pid))
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server '{name}' exited with code {proc.returncode}; see {log_dir / (name + '.log')}")
        if _healthy(port):
            return port
        time.sleep(2)
    stop_profile(name)
    raise RuntimeError(f"llama-server '{name}' did not become healthy in {timeout_s}s")


def finish_job(model: str) -> None:
    """Stop a llama-server profile after a job when the profile asks for it."""
    be = models.backend_for(model)
    if not be.startswith("llama_server:"):
        return
    name = be.split(":", 1)[1]
    if (load_profiles().get(name) or {}).get("unload_after_job", False):
        stop_profile(name)


# ---------------------------------------------------------------- message conversion
def to_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    pending_ids: list[tuple[str, str]] = []  # (id, tool_name) awaiting results
    counter = 0
    for m in messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for c in m.get("tool_calls") or []:
                fn = c.get("function") or c
                counter += 1
                cid = c.get("id") or f"call_{counter}"
                args = fn.get("arguments", {})
                calls.append({"id": cid, "type": "function", "function": {"name": fn.get("name", ""), "arguments": args if isinstance(args, str) else json.dumps(args)}})
                pending_ids.append((cid, fn.get("name", "")))
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        elif role == "tool":
            name = m.get("tool_name") or m.get("name") or ""
            idx = next((i for i, (_, n) in enumerate(pending_ids) if n == name), 0 if pending_ids else None)
            cid = pending_ids.pop(idx)[0] if idx is not None else f"call_{counter}"
            out.append({"role": "tool", "tool_call_id": cid, "content": m.get("content") or ""})
        else:
            content: Any = m.get("content") or ""
            if m.get("images"):
                parts: list[dict[str, Any]] = [{"type": "text", "text": content}]
                for b64 in m["images"]:
                    parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
                content = parts
            out.append({"role": role or "user", "content": content})
    return out


def from_openai_response(data: dict[str, Any]) -> dict[str, Any]:
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    calls = []
    for c in msg.get("tool_calls") or []:
        fn = c.get("function") or {}
        args: Any = fn.get("arguments") or "{}"
        try:
            args = json.loads(args) if isinstance(args, str) else args
        except Exception:
            args = {}
        calls.append({"id": c.get("id"), "function": {"name": fn.get("name", ""), "arguments": args}})
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    out = {"message": {"role": "assistant", "content": msg.get("content") or ""}, "eval_count": usage.get("completion_tokens"), "timings": timings}
    if calls:
        out["message"]["tool_calls"] = calls
    return out


# ---------------------------------------------------------------- public API
FALLBACK_COOLDOWN_S = 600
# The Sovereign pipe re-executes this module every turn; keep fallback state in a holder that survives.
import sys as _sys
import types as _types

_state = _sys.modules.setdefault("_sovereign_llm_backend_state", _types.ModuleType("_sovereign_llm_backend_state"))
if not hasattr(_state, "down_until"):
    _state.down_until = {}
    _state.last_fallback = {}
if not hasattr(_state, "last_used"):
    _state.last_used = {}
    _state.reaper = None
_down_until: dict[str, float] = _state.down_until
last_fallback: dict[str, str] = _state.last_fallback


def _ollama_has(model: str) -> bool:
    try:
        names = {m.get("name") for m in (_http("GET", f"{_ollama_url()}/api/tags", timeout=5).get("models") or [])}
    except Exception:
        return True  # let the Ollama call itself report the problem
    return model in names or f"{model}:latest" in names


def _reap_idle() -> None:
    """Stop resident llama-server profiles after keep_alive of no use (like Ollama's keep_alive)."""
    import threading

    def loop():
        while True:
            time.sleep(30)
            try:
                limit = models.keep_alive_seconds()
                for name, t in list(_state.last_used.items()):
                    if time.time() - t > limit:
                        _state.last_used.pop(name, None)
                        stop_profile(name)
            except Exception:
                pass

    if _state.reaper is None or not _state.reaper.is_alive():
        _state.reaper = threading.Thread(target=loop, name="llama-server-reaper", daemon=True)
        _state.reaper.start()


def _llama_chat(profile: str, messages, tools, temperature, timeout, options) -> dict[str, Any]:
    _state.last_used[profile] = time.time()
    _reap_idle()
    port = ensure_profile(profile, timeout_s=150)
    payload: dict[str, Any] = {"messages": to_openai_messages(messages), "temperature": temperature, "stream": False}
    if tools:
        payload["tools"] = tools
    if options and options.get("num_predict"):
        payload["max_tokens"] = int(options["num_predict"])
    out = from_openai_response(_http("POST", f"http://127.0.0.1:{port}/v1/chat/completions", payload, timeout=timeout))
    _state.last_used[profile] = time.time()
    return out


def chat(model: str, messages: list[dict[str, Any]], tools: list | None = None, *, temperature: float = 0.2,
         keep_alive: str | None = None, timeout: int = 600, options: dict | None = None) -> dict[str, Any]:
    """One non-streaming chat turn. Returns an Ollama-shaped dict.

    A model routed to llama-server falls back to the same Ollama tag when the server cannot start
    (another app holds VRAM), turns unhealthy, or errors. After a failure llama-server is skipped
    for FALLBACK_COOLDOWN_S so each turn does not wait on a doomed load."""
    be = models.backend_for(model)
    if be.startswith("llama_server:"):
        profile = be.split(":", 1)[1]
        if time.time() >= _down_until.get(profile, 0):
            try:
                return _llama_chat(profile, messages, tools, temperature, timeout, options)
            except Exception as e:
                _down_until[profile] = time.time() + FALLBACK_COOLDOWN_S
                last_fallback[profile] = f"{time.strftime('%H:%M:%S')} {type(e).__name__}: {e}"
                stop_profile(profile)  # free whatever it grabbed
                _log_fallback(profile, model, e)
        fb = str(models.get("fallback_main") or "") if model == models.main_model() else ""
        if fb and _ollama_has(fb):
            model = fb
        elif not _ollama_has(model):
            raise RuntimeError(f"llama-server '{profile}' is unavailable and Ollama has no '{model}' to fall back to: {last_fallback.get(profile)}")
    opts = {"temperature": temperature, "num_ctx": models.num_ctx()}
    opts.update(options or {})
    payload = {"model": model, "messages": messages, "stream": False, "think": False,
               "keep_alive": keep_alive or models.keep_alive(), "options": opts}
    if tools:
        payload["tools"] = tools
    try:
        data = _http("POST", f"{_ollama_url()}/api/chat", payload, timeout=timeout)
    except urllib.error.HTTPError as e:  # Ollama can 500 once while it reloads after a llama-server fallback
        if e.code < 500:
            raise
        time.sleep(3)
        data = _http("POST", f"{_ollama_url()}/api/chat", payload, timeout=timeout)
    if data.get("error"):
        raise RuntimeError(data["error"])
    return data


def generate(model: str, prompt: str, *, num_predict: int, temperature: float = 0.2, timeout: int = 600) -> str:
    """Prompt-in, text-out via llama-server (used when a model is not served by Ollama)."""
    data = chat(model, [{"role": "user", "content": prompt}], None, temperature=temperature, timeout=timeout, options={"num_predict": num_predict})
    return ((data.get("message") or {}).get("content") or "").strip()
