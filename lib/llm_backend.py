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
def chat(model: str, messages: list[dict[str, Any]], tools: list | None = None, *, temperature: float = 0.2,
         keep_alive: str = "30m", timeout: int = 600, options: dict | None = None) -> dict[str, Any]:
    """One non-streaming chat turn. Returns an Ollama-shaped dict."""
    be = models.backend_for(model)
    if be.startswith("llama_server:"):
        port = ensure_profile(be.split(":", 1)[1])
        payload: dict[str, Any] = {"messages": to_openai_messages(messages), "temperature": temperature, "stream": False}
        if tools:
            payload["tools"] = tools
        if options and options.get("num_predict"):
            payload["max_tokens"] = int(options["num_predict"])
        return from_openai_response(_http("POST", f"http://127.0.0.1:{port}/v1/chat/completions", payload, timeout=timeout))
    opts = {"temperature": temperature, "num_ctx": models.num_ctx()}
    opts.update(options or {})
    payload = {"model": model, "messages": messages, "stream": False, "think": False, "keep_alive": keep_alive, "options": opts}
    if tools:
        payload["tools"] = tools
    data = _http("POST", f"{_ollama_url()}/api/chat", payload, timeout=timeout)
    if data.get("error"):
        raise RuntimeError(data["error"])
    return data


def generate(model: str, prompt: str, *, num_predict: int, temperature: float = 0.2, timeout: int = 600) -> str:
    """Prompt-in, text-out via llama-server (used when a model is not served by Ollama)."""
    data = chat(model, [{"role": "user", "content": prompt}], None, temperature=temperature, timeout=timeout, options={"num_predict": num_predict})
    return ((data.get("message") or {}).get("content") or "").strip()
