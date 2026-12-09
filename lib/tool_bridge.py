"""Small MCP client so the Sovereign agent can use local MCP tool servers (phase 2).

Open WebUI never passes its own ``__tools__`` to the Sovereign pipe, so tool
servers are bridged here and appear in the agent's tool list as
``mcp_<server>_<tool>``.

Transports:
- ``stdio``: the server runs as a child process (no shell); JSON-RPC lines on
  stdin/stdout. Example: ``@modelcontextprotocol/server-filesystem``.
- ``http``: MCP Streamable HTTP (one POST per request, JSON or SSE reply).
  Example: Home Assistant's built-in MCP Server at ``/api/mcp``.

Every server entry in ``sai_bot.json`` has an explicit ``allow`` list. Tools not on
it are hidden from the model. Tools on ``read_tools`` run freely; every other
allowed tool is gated with the server's ``gate`` category (for example
``device``), so it needs approval in an open chat and never runs unattended.
``path_args`` are checked to stay inside the Sovereign AI folder and out of
``config\\``. ``deny_arg_values`` refuses calls whose arguments mention, e.g., the
``lock`` domain.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import types
import urllib.request
from pathlib import Path
from typing import Any, Callable

import bot_config
import sovereign_paths as paths

PROTOCOL_VERSION = "2025-06-18"
MAX_RESULT_CHARS = 12000
MAX_TOOLS_PER_SERVER = 12
GATE_CATEGORIES = {"send", "delete", "device", "code", "write"}


class MCPError(RuntimeError):
    pass


class StdioClient:
    def __init__(self, command: str, args: list[str] | None = None, env: dict[str, str] | None = None,
                 cwd: str | None = None, timeout: float = 30.0):
        exe = shutil.which(command) or command
        self.cmd = [exe, *(args or [])]
        self.env = env
        self.cwd = cwd
        self.timeout = timeout
        self.proc: subprocess.Popen | None = None
        self._q: queue.Queue = queue.Queue()
        self._id = 0
        self._lock = threading.Lock()

    def start(self) -> None:
        base = {k: v for k, v in os.environ.items()
                if k.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "APPDATA", "LOCALAPPDATA", "USERPROFILE", "HOME",
                                 "TEMP", "TMP", "PROGRAMFILES", "PROGRAMDATA", "COMSPEC", "PATHEXT", "NODE_PATH"}}
        base.update(self.env or {})
        if not (shutil.which(self.cmd[0]) or os.path.isfile(self.cmd[0])):
            hint = (" Install Node.js LTS (it provides npx), then restart Open WebUI."
                    if Path(self.cmd[0]).stem.lower() in ("npx", "node", "npm") else "")
            raise MCPError(f"{self.cmd[0]!r} was not found on PATH.{hint}")
        self.proc = subprocess.Popen(
            self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=self.cwd, env=base, shell=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self) -> None:
        assert self.proc and self.proc.stdout
        for raw in self.proc.stdout:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                self._q.put(json.loads(line))
            except ValueError:
                continue
        self._q.put(None)

    def _send(self, obj: dict[str, Any]) -> None:
        if not self.proc or self.proc.poll() is not None or not self.proc.stdin:
            raise MCPError("MCP server is not running")
        self.proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})})

    def request(self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        with self._lock:
            self._id += 1
            rid = self._id
            self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
            deadline = timeout or self.timeout
            while True:
                try:
                    msg = self._q.get(timeout=deadline)
                except queue.Empty:
                    raise MCPError(f"MCP {method} timed out after {deadline}s") from None
                if msg is None:
                    raise MCPError("MCP server exited")
                if msg.get("id") == rid and ("result" in msg or "error" in msg):
                    if "error" in msg:
                        raise MCPError(str((msg["error"] or {}).get("message") or msg["error"]))
                    return msg["result"]
                if "method" in msg and "id" in msg:
                    # Server-to-client requests (sampling, roots...): refuse politely.
                    self._send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "not supported"}})

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.close()  # type: ignore[union-attr]
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()


class HttpClient:
    def __init__(self, url: str, token: str = "", timeout: float = 30.0,
                 opener: Callable[..., Any] | None = None):
        if not url.lower().startswith(("http://", "https://")):
            raise MCPError("MCP http url must start with http:// or https://")
        self.url = url
        self._token = token
        self.timeout = timeout
        self.session: str | None = None
        self._id = 0
        self._open = opener or urllib.request.urlopen

    def start(self) -> None:
        return None

    def _post(self, obj: dict[str, Any]) -> Any:
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                   "MCP-Protocol-Version": PROTOCOL_VERSION}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        if self.session:
            headers["Mcp-Session-Id"] = self.session
        req = urllib.request.Request(self.url, data=json.dumps(obj).encode(), headers=headers, method="POST")
        with self._open(req, timeout=self.timeout) as resp:
            sid = resp.headers.get("Mcp-Session-Id") if getattr(resp, "headers", None) else None
            if sid:
                self.session = sid
            ctype = (resp.headers.get("Content-Type") or "") if getattr(resp, "headers", None) else ""
            body = resp.read(5_000_000).decode("utf-8", errors="replace")
        if not body.strip():
            return None
        if "text/event-stream" in ctype or body.lstrip().startswith(("event:", "data:")):
            found = None
            for block in body.split("\n\n"):
                data = "\n".join(l[5:].lstrip() for l in block.splitlines() if l.startswith("data:"))
                if not data:
                    continue
                try:
                    msg = json.loads(data)
                except ValueError:
                    continue
                if msg.get("id") == obj.get("id"):
                    found = msg
            return found
        return json.loads(body)

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self._post({"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})})

    def request(self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        self._id += 1
        msg = self._post({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}})
        if not isinstance(msg, dict):
            raise MCPError(f"MCP {method}: empty reply")
        if "error" in msg:
            raise MCPError(str((msg["error"] or {}).get("message") or msg["error"]))
        return msg.get("result")

    def close(self) -> None:
        return None


def initialize(client: Any) -> dict[str, Any]:
    client.start()
    info = client.request("initialize", {
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": {"name": "sovereign-agent", "version": "1.0"},
    })
    client.notify("notifications/initialized")
    return info or {}


def list_tools(client: Any) -> list[dict[str, Any]]:
    tools, cursor = [], None
    for _ in range(20):
        res = client.request("tools/list", {"cursor": cursor} if cursor else {}) or {}
        tools.extend(res.get("tools") or [])
        cursor = res.get("nextCursor")
        if not cursor:
            break
    return tools


def result_text(res: dict[str, Any] | None) -> str:
    res = res or {}
    parts = []
    for item in res.get("content") or []:
        if item.get("type") == "text":
            parts.append(item.get("text") or "")
        elif item.get("type") in ("image", "audio"):
            parts.append(f"[{item.get('type')} omitted]")
        elif item.get("type") == "resource":
            r = item.get("resource") or {}
            parts.append(r.get("text") or f"[resource {r.get('uri')}]")
    if not parts and res.get("structuredContent") is not None:
        parts.append(json.dumps(res["structuredContent"], ensure_ascii=False))
    text = "\n".join(parts).strip() or "(no output)"
    if res.get("isError"):
        raise MCPError(text[:2000])
    return text[:MAX_RESULT_CHARS]


def spec_name(server: str, tool: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", f"mcp_{server}_{tool}")[:64]


def _schema(tool: dict[str, Any]) -> dict[str, Any]:
    schema = tool.get("inputSchema") or {}
    if not isinstance(schema, dict) or schema.get("type") != "object":
        schema = {"type": "object", "properties": {}}
    clean = {"type": "object", "properties": schema.get("properties") or {}}
    if schema.get("required"):
        clean["required"] = list(schema["required"])
    return clean


def check_args(server_cfg: dict[str, Any], args: dict[str, Any], root: Path) -> None:
    """Raise PermissionError for path arguments outside Sovereign AI or denied values."""
    for key in server_cfg.get("path_args") or []:
        if key not in args:
            continue
        vals = args[key] if isinstance(args[key], list) else [args[key]]
        for v in vals:
            paths.resolve_under(root, str(v))
    deny = server_cfg.get("deny_arg_values") or {}
    flat = json.dumps(args, ensure_ascii=False).lower()
    for key, bad in deny.items():
        val = args.get(key)
        vals = [str(x).lower() for x in (val if isinstance(val, list) else [val])] if val is not None else []
        for b in bad:
            b = str(b).lower()
            if b in vals or (key == "*" and b in flat):
                raise PermissionError(f"Argument {key}={b} is not allowed for this server.")


# ------------------------------------------------------------------ persistent pool

def _pool() -> dict[str, Any]:
    # Kept in sys.modules so it survives the pipe re-importing this file each turn.
    holder = sys.modules.get("_sai_tool_bridge_pool")
    if holder is None:
        holder = types.ModuleType("_sai_tool_bridge_pool")
        holder.clients = {}  # type: ignore[attr-defined]
        sys.modules["_sai_tool_bridge_pool"] = holder
        atexit.register(close_all)
    return holder.clients  # type: ignore[attr-defined]


def close_all() -> None:
    clients = _pool()
    for key, (client, _tools) in list(clients.items()):
        try:
            client.close()
        except Exception:
            pass
        clients.pop(key, None)


def make_client(name: str, scfg: dict[str, Any], root: Path) -> Any:
    transport = scfg.get("transport", "stdio")
    timeout = float(scfg.get("timeout_s") or 30)
    if transport == "stdio":
        command = scfg.get("command") or ""
        if not command:
            raise MCPError(f"{name}: no command")
        env = {}
        for key, secret_name in (scfg.get("env_secrets") or {}).items():
            env[str(key)] = bot_config.secret(secret_name)
        return StdioClient(command, [str(a) for a in bot_config.expand(scfg.get("args") or [], root)],
                           env=env, cwd=str(root), timeout=timeout)
    if transport == "http":
        token = bot_config.secret(scfg["token_secret"]) if scfg.get("token_secret") else ""
        return HttpClient(str(scfg.get("url") or ""), token=token, timeout=timeout)
    raise MCPError(f"{name}: unknown transport {transport!r}")


def _client_for(name: str, scfg: dict[str, Any], root: Path,
                factory: Callable[[str, dict[str, Any], Path], Any]) -> tuple[Any, list[dict[str, Any]]]:
    key = name + ":" + hashlib.sha256(json.dumps(scfg, sort_keys=True, default=str).encode()).hexdigest()[:16]
    clients = _pool()
    entry = clients.get(key)
    if entry:
        client, tools = entry
        proc = getattr(client, "proc", None)
        if proc is None or proc.poll() is None:
            return client, tools
        clients.pop(key, None)
    for old in [k for k in clients if k.startswith(name + ":")]:
        try:
            clients.pop(old)[0].close()
        except Exception:
            pass
    client = factory(name, scfg, root)
    try:
        initialize(client)
        tools = list_tools(client)
    except Exception:
        try:
            client.close()
        except Exception:
            pass
        raise
    clients[key] = (client, tools)
    return client, tools


def load(cfg: dict[str, Any], root: Path, status: Callable[[str], None] | None = None,
         factory: Callable[[str, dict[str, Any], Path], Any] | None = None
         ) -> tuple[list[dict[str, Any]], dict[str, Callable[..., str]], dict[str, str]]:
    """Return (tool specs, handlers, gates) for every enabled MCP server."""
    specs: list[dict[str, Any]] = []
    handlers: dict[str, Callable[..., str]] = {}
    gates: dict[str, str] = {}
    for name, scfg in (cfg.get("mcp_servers") or {}).items():
        if not isinstance(scfg, dict) or not scfg.get("enabled"):
            continue
        if not re.fullmatch(r"[A-Za-z0-9_]{1,20}", name):
            continue
        allow = list(scfg.get("allow") or [])
        if not allow:
            continue  # no allowlist, no tools
        read_tools = set(scfg.get("read_tools") or [])
        gate = scfg.get("gate") or "device"
        if gate not in GATE_CATEGORIES:
            gate = "device"
        try:
            client, tools = _client_for(name, scfg, root, factory or make_client)
        except Exception as e:
            if status:
                status(f"Tool server {name} unavailable: {e}")
            continue
        count = 0
        for tool in tools:
            tname = tool.get("name") or ""
            if tname not in allow or count >= MAX_TOOLS_PER_SERVER:
                continue
            count += 1
            sname = spec_name(name, tname)
            desc = (tool.get("description") or tname).strip()
            if tname not in read_tools:
                desc = "[needs the user's approval] " + desc
                gates[sname] = gate
            specs.append({"type": "function", "function": {
                "name": sname, "description": f"[{name}] {desc}"[:1000], "parameters": _schema(tool)}})

            def handler(ctx: Any, _c=client, _t=tname, _s=scfg, **kwargs: Any) -> str:
                check_args(_s, kwargs, root)
                return result_text(_c.request("tools/call", {"name": _t, "arguments": kwargs},
                                              timeout=float(_s.get("timeout_s") or 30)))

            handlers[sname] = handler
    return specs, handlers, gates
