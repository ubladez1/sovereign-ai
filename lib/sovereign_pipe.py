"""
title: Sovereign
author: local
version: 2.2.0
description: Default general assistant. Uses the full conversation, tools, optional user memory, web search, and image generation.
required_open_webui_version: 0.13.0
"""

from __future__ import annotations

import asyncio
import base64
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
        if not (folder / "glossary_engine.py").exists():
            continue
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
        import importlib
        for name in ("sovereign_paths", "sovereign_models", "glossary_engine", "doc_files", "chat_history", "llm_backend", "route_knn", "intent_router", "image_gen", "bot_config", "pim_readonly", "code_runner", "bot_tools", "sovereign_agent"):
            path = folder / f"{name}.py"
            if not path.exists():
                if name in {"sovereign_agent", "chat_history"}:
                    raise RuntimeError(f"{name}.py was not found in {folder}")
                continue
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        import glossary_engine as ge
        import doc_files
        import intent_router
        import sovereign_agent
        import sovereign_paths
        import chat_history
        return ge, doc_files, intent_router, sovereign_agent, sovereign_paths, chat_history, folder
    raise RuntimeError("Local engine libraries were not found.")


def _user_text(body: dict) -> str:
    messages = body.get("messages") or []
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [c.get("text") or "" for c in content if isinstance(c, dict) and c.get("type") == "text"]
            parts += [c for c in content if isinstance(c, str)]
            return "\n".join(parts).strip()
    return ""


def _image_b64_list(body: dict, files, doc_files) -> list[str]:
    out: list[str] = []
    for msg in body.get("messages") or []:
        for img in msg.get("images") or []:
            if isinstance(img, str) and img.strip():
                out.append(re.sub(r"^data:image/[^;]+;base64,", "", img))
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                url = (part.get("image_url") or {}).get("url") if isinstance(part.get("image_url"), dict) else part.get("url")
                if isinstance(url, str) and url.startswith("data:image"):
                    out.append(url.split(",", 1)[-1])
    if files and doc_files:
        try:
            out.extend(doc_files.iter_image_b64(files) if hasattr(doc_files, "iter_image_b64") else [])
        except Exception:
            pass
    return out


def _messages_for_chat(
    body: dict,
    extra_system: str | None = None,
    history: list[dict] | None = None,
    metadata: dict | None = None,
) -> list[dict]:
    out = []
    if extra_system:
        out.append({"role": "system", "content": extra_system})
    if history is not None:
        for msg in history:
            if isinstance(msg, dict) and msg.get("role") in {"system", "user", "assistant"}:
                item = {"role": msg["role"], "content": msg.get("content") or ""}
                if msg.get("images"):
                    item["images"] = msg["images"]
                out.append(item)
        return out
    # Fallback if helpers have not prepared history yet.
    try:
        import chat_history as ch

        return _messages_for_chat(body, extra_system=extra_system, history=ch.trim_messages(body.get("messages") or [], metadata=metadata), metadata=metadata)
    except Exception:
        pass
    for msg in body.get("messages") or []:
        role = msg.get("role") or "user"
        if role not in {"system", "user", "assistant"}:
            continue
        content = msg.get("content")
        if isinstance(content, list):
            content = "\n".join(
                (c.get("text") or "") if isinstance(c, dict) else str(c) for c in content
            )
        out.append({"role": role, "content": content or ""})
    return out


async def _stream_ollama(url: str, payload: dict, emit):
    import json
    import urllib.request

    req = urllib.request.Request(
        f"{url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode())
    text = ((data.get("message") or {}).get("content")) or data.get("response") or ""
    yield text


GROUNDING = (
    "Answer only from the provided document text. Cite page or section when you can. "
    "If the answer is not in the document, say it is not in the document. "
    "Do not guess. Never claim a file is unreadable while extraction is still in progress; "
    "wait or report status instead."
)


class Pipe:
    class Valves(BaseModel):
        OLLAMA_URL: str = Field(default="http://localhost:11434")
        OUTPUT_DIR: str = Field(
            default=str(DEFAULT_OUT_DIR),
            description="Root folder for saved work (Glossaries, Summaries, Checks, Images, _work)",
        )
        DATA_DIR: str = Field(default=str(DEFAULT_DATA_DIR))
        PARALLEL: int = Field(default=1)
        AGENT_MODEL_OVERRIDE: str = Field(
            default="",
            description="Leave empty to pick the model per route from sovereign_models.json. Set an Ollama tag to force one model for every route.",
        )
        MAX_STEPS: int = Field(default=16, description="Maximum tool-calling steps in one turn")

    def __init__(self):
        self.valves = self.Valves()
        self.type = "pipe"
        self.id = "sovereign"
        self.name = "Sovereign"

    async def pipe(
        self,
        body: dict,
        __user__: Optional[dict] = None,
        __files__: Optional[list] = None,
        __event_emitter__=None,
        __metadata__: Optional[dict] = None,
        __request__=None,
        __event_call__=None,
        __task__=None,
    ):
        async def emit(description: str, done: bool = False) -> None:
            if __event_emitter__:
                await __event_emitter__(
                    {"type": "status", "data": {"description": description, "done": done, "hidden": False}}
                )

        try:
            ge, doc_files, intent, agent, spaths, ch, folder = _load_libs()
            ge.OLLAMA = self.valves.OLLAMA_URL.rstrip("/")
            root = spaths.ensure_root(self.valves.OUTPUT_DIR)
            data_dir = Path(self.valves.DATA_DIR)
            # Open WebUI background tasks (title, tags, follow-ups, autocomplete) also
            # call this pipe, with the chat pasted into the prompt. Answer them with a
            # plain model call: never run the agent or its tools for them.
            import bot_tools

            if bot_tools.is_background_task(__metadata__, __task__):
                import llm_backend
                import sovereign_models as models

                msgs = _messages_for_chat(body, history=[m for m in (body.get("messages") or []) if isinstance(m, dict)])
                data = await asyncio.to_thread(llm_backend.chat, models.bolt_model(), msgs, None, temperature=0.2)
                yield ((data.get("message") or {}).get("content") or "").strip()
                return
            message = ch.last_user_text(body, __metadata__) or _user_text(body)
            history = ch.trim_messages(body.get("messages") or [], metadata=__metadata__)
            memories = ch.load_memories(user=__user__, metadata=__metadata__, body=body, data_dir=data_dir)
            memory_block = ch.format_memories(memories)
            recent = ch.recent_context(body.get("messages") or [], metadata=__metadata__)
            previous_user = ch.previous_user_text(body.get("messages") or [], metadata=__metadata__)
            loop = asyncio.get_event_loop()

            def on_status(msg: str) -> None:
                try:
                    asyncio.run_coroutine_threadsafe(emit(msg), loop)
                except Exception:
                    pass

            def load_docs():
                items = doc_files.iter_file_dicts(body, __files__)
                docs = []
                for it in items:
                    try:
                        on_status(f"Reading {doc_files.file_name(it)}…")
                        docs.append(doc_files.load_one(it, ge, data_dir, on_status=on_status))
                    except Exception as e:
                        on_status(f"Could not read {doc_files.file_name(it)}: {e}")
                return docs

            await emit("Loading files…")
            docs = await asyncio.to_thread(load_docs)
            images = _image_b64_list({"messages": [m for m in (body.get("messages") or []) if m.get("role") == "user"][-1:]}, __files__, doc_files)

            # Route once (rules -> CPU kNN -> chat), then dispatch on that route.
            import sovereign_models as models

            route, how = await asyncio.to_thread(
                intent.classify, message, docs, bool(images), recent, previous_user
            )
            override = (self.valves.AGENT_MODEL_OVERRIDE or "").strip()
            route_model = override or models.model_for_route(route, bool(images))
            label = intent.ROUTE_LABELS.get(route, route)
            await emit(f"Route: {label} ({how}) on {route_model}")
            if route == "quick" and not docs and not images:
                import llm_backend

                msgs = _messages_for_chat(body, extra_system=memory_block or None, history=history, metadata=__metadata__)
                data = await asyncio.to_thread(llm_backend.chat, route_model, msgs, None, temperature=0.3)
                text = ((data.get("message") or {}).get("content") or "").strip()
                await emit("Done (quick)", done=True)
                yield text or "(No response from the local model.)"
                return

            # Approvals: sends, deletes, device actions and code runs ask through
            # Open WebUI's confirmation dialog. Scheduled/API runs (no browser
            # session) are unattended and never get approval.
            confirm = None
            unattended = True
            try:
                import bot_tools

                unattended = bot_tools.is_unattended(body, __metadata__)
                if not unattended:
                    confirm = bot_tools.make_event_confirm(__event_call__, loop)
            except Exception:
                confirm, unattended = None, True

            def run():
                ge.set_logger(ge.Logger(on_status=on_status))
                return agent.run_agent(
                    message,
                    docs,
                    root=root,
                    model=route_model,
                    max_steps=int(self.valves.MAX_STEPS or 16),
                    on_status=on_status,
                    parallel=int(self.valves.PARALLEL or 1),
                    images=images or None,
                    history=history,
                    memories=memories,
                    route=route,
                    confirm=confirm,
                    unattended=unattended,
                )

            result = await asyncio.to_thread(run)
            text = result.get("text") or "(No response from the agent.)"
            # If an image was generated, inline it.
            for ev in result.get("trace") or []:
                if ev.get("tool") != "generate_image":
                    continue
                head = ev.get("result_head") or ""
                m = re.search(r"path=([^\s]+)", head) or re.search(r"saved to ([^\s]+)", head, re.I)
                if not m:
                    continue
                img_path = Path(m.group(1).rstrip(".").strip())
                if img_path.exists():
                    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
                    text += f"\n\n![generated image](data:image/png;base64,{b64})\n"
            await emit("Done", done=True)
            yield text
        except Exception as e:
            await emit(f"Failed: {e}", done=True)
            yield f"Sovereign could not finish that request.\n\n{e}\n\n```\n{traceback.format_exc()}\n```"
