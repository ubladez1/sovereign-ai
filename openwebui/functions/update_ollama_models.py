"""
title: Update Models
author: local
version: 1.0.0
description: Check and update all installed Ollama models, and note if a newer Ollama version is available.
required_open_webui_version: 0.13.0
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

OLLAMA_URL = "http://127.0.0.1:11434"
GITHUB_LATEST = "https://api.github.com/repos/ollama/ollama/releases/latest"
USER_AGENT = "SovereignAI-UpdateModels/1.0"

_lock = asyncio.Lock()


class Action:
    class Valves(BaseModel):
        priority: int = Field(default=0, description="Lower values appear first in the message toolbar.")

    def __init__(self) -> None:
        self.valves = self.Valves()

    async def action(
        self,
        body: dict,
        __user__: Optional[dict] = None,
        __event_emitter__: Optional[Callable[[dict], Any]] = None,
        **kwargs,
    ):
        if _lock.locked():
            message = "An update is already running. Wait for it to finish, then try again."
            await _emit(__event_emitter__, "status", {"description": message, "done": True, "hidden": False})
            await _emit(__event_emitter__, "notification", {"type": "warning", "content": message})
            return

        async with _lock:
            return await _run_update(__event_emitter__)


async def _run_update(emitter) -> None:
    await _emit(emitter, "status", {"description": "Checking installed models...", "done": False, "hidden": False})

    try:
        before = await asyncio.to_thread(_list_models)
        local_version = await asyncio.to_thread(_ollama_version)
    except Exception as err:
        message = f"Could not reach Ollama at {OLLAMA_URL}. Is it running?\n{err}"
        await _finish(emitter, message, kind="error")
        return

    if not before:
        await _finish(emitter, "Ollama has no models installed, so there is nothing to update.", kind="info")
        return

    names = list(before.keys())
    await _emit(
        emitter,
        "status",
        {
            "description": f"Found {len(names)} model(s). Checking for updates...",
            "done": False,
            "hidden": False,
        },
    )

    results: list[tuple[str, str, str]] = []
    for index, name in enumerate(names, start=1):
        prefix = f"[{index}/{len(names)}] {name}"
        await _emit(emitter, "status", {"description": f"{prefix}: checking...", "done": False, "hidden": False})
        try:
            await _pull_model(name, emitter, prefix)
            after = await asyncio.to_thread(_list_models)
            new_digest = (after.get(name) or {}).get("digest")
            old_digest = (before.get(name) or {}).get("digest")
            if not new_digest:
                results.append((name, "Failed", "The model was missing after the update check."))
            elif old_digest and new_digest != old_digest:
                results.append((name, "Updated", ""))
                before[name] = after[name]
            else:
                results.append((name, "Up to date", ""))
        except Exception as err:
            results.append((name, "Failed", str(err)))

    latest = await asyncio.to_thread(_latest_ollama_release)
    summary = _format_summary(local_version, latest, results)
    failed = any(status == "Failed" for _, status, _ in results)
    updated = any(status == "Updated" for _, status, _ in results)
    kind = "error" if failed else "success" if updated else "info"
    await _finish(emitter, summary, kind=kind)


def _list_models() -> dict[str, dict[str, Any]]:
    payload = _http_json("GET", f"{OLLAMA_URL}/api/tags", timeout=15)
    models = {}
    for item in payload.get("models") or []:
        name = item.get("name") or item.get("model")
        if not name:
            continue
        models[name] = {
            "digest": item.get("digest") or "",
            "size": item.get("size") or 0,
        }
    return models


def _ollama_version() -> str:
    payload = _http_json("GET", f"{OLLAMA_URL}/api/version", timeout=10)
    return str(payload.get("version") or "").strip()


def _latest_ollama_release() -> Optional[str]:
    try:
        payload = _http_json("GET", GITHUB_LATEST, timeout=6, headers={"Accept": "application/vnd.github+json"})
    except Exception:
        return None
    tag = str(payload.get("tag_name") or payload.get("name") or "").strip()
    return tag or None


async def _pull_model(name: str, emitter, prefix: str) -> None:
    loop = asyncio.get_running_loop()

    def _do_pull() -> None:
        request = urllib.request.Request(
            f"{OLLAMA_URL}/api/pull",
            data=json.dumps({"name": name, "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
            method="POST",
        )
        # Pulls can take a long time if a model actually downloads.
        with urllib.request.urlopen(request, timeout=4 * 60 * 60) as resp:
            last_percent = -1
            last_status = ""
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("error"):
                    raise RuntimeError(str(event["error"]))
                status = str(event.get("status") or "").strip()
                total = event.get("total") or 0
                completed = event.get("completed") or 0
                description = f"{prefix}: {status or 'working...'}"
                if total:
                    percent = int((completed * 100) / total)
                    description = f"{prefix}: {status or 'downloading'} {percent}%"
                    if percent == last_percent and status == last_status:
                        continue
                    last_percent = percent
                    last_status = status
                    progress = {"description": description, "done": False, "hidden": False, "progress": percent}
                else:
                    if status == last_status:
                        continue
                    last_status = status
                    progress = {"description": description, "done": False, "hidden": False}
                if emitter:
                    asyncio.run_coroutine_threadsafe(_emit(emitter, "status", progress), loop)

    await asyncio.to_thread(_do_pull)


def _http_json(method: str, url: str, payload: Optional[dict] = None, timeout: int = 15, headers: Optional[dict] = None) -> dict:
    request_headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    if headers:
        request_headers.update(headers)
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        request_headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=body, headers=request_headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", errors="replace") if err.fp else ""
        raise RuntimeError(f"HTTP {err.code} from {url}: {detail[:300]}") from err
    except urllib.error.URLError as err:
        raise RuntimeError(f"Could not connect to {url}: {err.reason}") from err
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as err:
        raise RuntimeError(f"Invalid JSON from {url}") from err
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Unexpected response from {url}")
    return parsed


def _norm_version(value: str) -> list[int]:
    parts = []
    for chunk in value.lstrip("vV").split("."):
        digits = ""
        for char in chunk:
            if char.isdigit():
                digits += char
            else:
                break
        parts.append(int(digits) if digits else 0)
    return parts


def _format_summary(local_version: str, latest: Optional[str], results: list[tuple[str, str, str]]) -> str:
    lines = []
    if local_version and latest:
        if _norm_version(latest) > _norm_version(local_version):
            lines.append(
                f"Ollama {local_version} — a newer version is available: {latest.lstrip('vV')}. "
                "Update Ollama from its system-tray icon, then click Update Models again."
            )
        else:
            lines.append(f"Ollama {local_version} is up to date.")
    elif local_version:
        lines.append(f"Ollama {local_version}. Could not check for a newer version (offline or GitHub was unreachable).")
    else:
        lines.append("Could not read the local Ollama version.")

    lines.append("")
    lines.append("Models:")
    for name, status, detail in results:
        if detail:
            lines.append(f"- {name} — {status}: {detail}")
        else:
            lines.append(f"- {name} — {status}")
    return "\n".join(lines).strip()


async def _finish(emitter, message: str, kind: str = "info") -> None:
    await _emit(emitter, "status", {"description": message, "done": True, "hidden": False})
    await _emit(emitter, "notification", {"type": kind if kind in {"success", "info", "warning", "error"} else "info", "content": message})


async def _emit(emitter, typ: str, data: dict) -> None:
    if not emitter:
        return
    result = emitter({"type": typ, "data": data})
    if asyncio.isfuture(result) or asyncio.iscoroutine(result):
        await result
