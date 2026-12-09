"""Phase 2: MCP tool bridge, protected folders, approvals in the agent loop."""
import io
import json
import sys
import textwrap

import pytest

import bot_tools
import glossary_engine as ge
import sovereign_agent as sa
import sovereign_paths as paths
import tool_bridge as tb
from bot_helpers import write_config

FAKE_SERVER = textwrap.dedent('''
    import json, sys
    TOOLS = [
        {"name": "read_text_file", "description": "Read a file", "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
        {"name": "write_file", "description": "Write a file", "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}},
        {"name": "HassTurnOn", "description": "Turn on", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}, "domain": {"type": "string"}}}},
    ]
    for line in sys.stdin:
        msg = json.loads(line)
        if "id" not in msg:
            continue
        m = msg["method"]
        if m == "initialize":
            res = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "1"}}
        elif m == "tools/list":
            res = {"tools": TOOLS}
        elif m == "tools/call":
            p = msg["params"]
            res = {"content": [{"type": "text", "text": "called " + p["name"] + " " + json.dumps(p["arguments"], sort_keys=True)}]}
        else:
            print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "no"}}), flush=True)
            continue
        print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": res}), flush=True)
''')


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.delenv("SAI_CONFIG", raising=False)
    monkeypatch.setenv("SAI_SECRETS_DIR", str(tmp_path / "secrets"))
    tb.close_all()
    yield paths.ensure_bot_dirs(tmp_path / "Sovereign AI")
    tb.close_all()


def server_cfg(tmp_path, **over):
    script = tmp_path / "fake_mcp.py"
    script.write_text(FAKE_SERVER)
    cfg = {"enabled": True, "transport": "stdio", "command": sys.executable, "args": [str(script)],
           "allow": ["read_text_file", "HassTurnOn"], "read_tools": ["read_text_file"], "gate": "device",
           "path_args": ["path"], "deny_arg_values": {"domain": ["lock"]}, "timeout_s": 20}
    cfg.update(over)
    return cfg


def test_stdio_bridge_lists_only_allowed_tools_and_gates_the_rest(root, tmp_path):
    cfg = {"mcp_servers": {"fake": server_cfg(tmp_path)}}
    specs, handlers, gates = tb.load(cfg, root)
    names = [s["function"]["name"] for s in specs]
    assert names == ["mcp_fake_read_text_file", "mcp_fake_HassTurnOn"]      # write_file hidden
    assert gates == {"mcp_fake_HassTurnOn": "device"}
    out = handlers["mcp_fake_read_text_file"](None, path=str(root / "Summaries" / "a.md"))
    assert out.startswith("called read_text_file")


def test_bridge_path_and_value_guards(root, tmp_path):
    cfg = {"mcp_servers": {"fake": server_cfg(tmp_path)}}
    _, handlers, _ = tb.load(cfg, root)
    with pytest.raises(PermissionError):
        handlers["mcp_fake_read_text_file"](None, path=str(root / "config" / "sai_bot.json"))
    with pytest.raises(PermissionError):
        handlers["mcp_fake_read_text_file"](None, path="../../etc/passwd")
    with pytest.raises(PermissionError):
        handlers["mcp_fake_HassTurnOn"](None, name="front door", domain="lock")


def test_bridge_pool_reuses_process(root, tmp_path):
    cfg = {"mcp_servers": {"fake": server_cfg(tmp_path)}}
    tb.load(cfg, root)
    first = [c for c, _ in tb._pool().values()][0]
    tb.load(cfg, root)
    assert [c for c, _ in tb._pool().values()] == [first]


def test_server_without_allowlist_gets_no_tools(root, tmp_path):
    specs, _, _ = tb.load({"mcp_servers": {"fake": server_cfg(tmp_path, allow=[])}}, root)
    assert specs == []


def test_broken_server_is_skipped_with_status(root, tmp_path):
    msgs = []
    bad = server_cfg(tmp_path, command=sys.executable, args=["-c", "import sys; sys.exit(1)"], timeout_s=3)
    specs, _, _ = tb.load({"mcp_servers": {"bad": bad}}, root, status=msgs.append)
    assert specs == [] and "unavailable" in msgs[0]


class _Resp(io.BytesIO):
    def __init__(self, body, ctype, sid=None):
        super().__init__(body.encode())
        self.headers = {"Content-Type": ctype, **({"Mcp-Session-Id": sid} if sid else {})}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_http_client_handles_sse_and_session():
    seen = []

    def opener(req, timeout=30):
        body = json.loads(req.data)
        seen.append((dict(req.header_items()), body))
        if body.get("method") == "initialize":
            return _Resp(json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": {}}), "application/json", sid="S1")
        if "id" not in body:
            return _Resp("", "application/json")
        payload = {"jsonrpc": "2.0", "id": body["id"], "result": {"tools": [{"name": "GetLiveContext"}]}}
        return _Resp(f"event: message\ndata: {json.dumps(payload)}\n\n", "text/event-stream")

    c = tb.HttpClient("http://ha.local:8123/api/mcp", token="t", opener=opener)
    tb.initialize(c)
    assert [t["name"] for t in tb.list_tools(c)] == ["GetLiveContext"]
    headers = seen[-1][0]
    assert headers.get("Mcp-session-id") == "S1" and headers.get("Authorization") == "Bearer t"


def test_mcp_error_result_raises():
    with pytest.raises(tb.MCPError):
        tb.result_text({"isError": True, "content": [{"type": "text", "text": "nope"}]})


# ---------------------------------------------------------------- protected folders

def test_agent_cannot_touch_config_or_write_jobs(tmp_path):
    root = paths.ensure_bot_dirs(tmp_path / "S")
    with pytest.raises(PermissionError):
        paths.resolve_under(root, "config/sai_bot.json")
    with pytest.raises(PermissionError):
        paths.resolve_under(root, "CONFIG/state/x.json")
    ctx = sa.AgentContext(root, [])
    with pytest.raises(PermissionError):
        sa.tool_write_file(ctx, "Jobs/inbox/evil.json", "{}")
    with pytest.raises(PermissionError):
        sa.tool_write_file(ctx, str(root / "config" / "sai_bot.json"), "{}")
    assert "Wrote" in sa.tool_write_file(ctx, "Scratch/ok.py", "print(1)")


# ---------------------------------------------------------------- approvals in the loop

def call(_name, **args):
    return {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": _name, "arguments": args}}]}}


class Script:
    def __init__(self, responses):
        self.responses = list(responses)
        self.sent = []

    def __call__(self, model, messages, tools, timeout=600):
        self.sent.append({"messages": json.loads(json.dumps(messages)), "tools": tools})
        return self.responses.pop(0)


@pytest.fixture
def gated(monkeypatch, tmp_path):
    monkeypatch.setattr(ge, "check_ollama", lambda models: list(models))
    ran = []
    spec = {"type": "function", "function": {"name": "mcp_home_HassTurnOn", "description": "x",
                                             "parameters": {"type": "object", "properties": {}}}}
    monkeypatch.setattr(bot_tools, "load", lambda route, root, status=None: (
        [spec], {"mcp_home_HassTurnOn": lambda ctx, **kw: ran.append(kw) or "light on"}, {"mcp_home_HassTurnOn": "device"}))
    return tmp_path, ran


def test_unattended_run_never_acts(gated, monkeypatch):
    root, ran = gated
    script = Script([call("mcp_home_HassTurnOn", name="lamp"), {"message": {"content": "could not"}}])
    monkeypatch.setattr(sa, "_ollama_chat", script)
    res = sa.run_agent("turn on the lamp", [], root=root, model="m", route="agent", unattended=True,
                       confirm=lambda t, m: True)
    assert ran == [] and res["failed_calls"] == 1
    assert "mcp_home_HassTurnOn" in [t["function"]["name"] for t in script.sent[0]["tools"]]


def test_no_dialog_means_no_action(gated, monkeypatch):
    root, ran = gated
    monkeypatch.setattr(sa, "_ollama_chat", Script([call("mcp_home_HassTurnOn"), {"message": {"content": "x"}}]))
    sa.run_agent("go", [], root=root, model="m", route="agent", confirm=None)
    assert ran == []


def test_interactive_approval_and_decline(gated, monkeypatch):
    root, ran = gated
    asked = []
    monkeypatch.setattr(sa, "_ollama_chat", Script([call("mcp_home_HassTurnOn", name="lamp"), {"message": {"content": "done"}}]))
    sa.run_agent("go", [], root=root, model="m", route="agent", confirm=lambda t, m: asked.append((t, m)) or True)
    assert ran == [{"name": "lamp"}] and "control a home device" in asked[0][0] and "lamp" in asked[0][1]
    monkeypatch.setattr(sa, "_ollama_chat", Script([call("mcp_home_HassTurnOn", name="fan"), {"message": {"content": "ok"}}]))
    res = sa.run_agent("go", [], root=root, model="m", route="agent", confirm=lambda t, m: False)
    assert len(ran) == 1 and res["failed_calls"] == 1


def test_quick_route_gets_no_bot_tools(gated, monkeypatch):
    root, _ = gated
    assert bot_tools.BOT_ROUTES >= {"agent", "chat"} and "quick" not in bot_tools.BOT_ROUTES


def test_event_confirm_bridges_async_dialog():
    import asyncio
    import threading

    loop = asyncio.new_event_loop()
    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()
    seen = []

    async def event_call(ev):
        seen.append(ev)
        return True

    confirm = bot_tools.make_event_confirm(event_call, loop, timeout=5)
    assert confirm("Allow?", "details") is True
    assert seen[0]["type"] == "confirmation" and seen[0]["data"]["title"] == "Allow?"
    loop.call_soon_threadsafe(loop.stop)
    assert bot_tools.make_event_confirm(None, loop) is None


def test_unattended_detection():
    assert bot_tools.is_unattended({"sai_unattended": True}, {"session_id": "s"})
    assert bot_tools.is_unattended({}, {})
    assert not bot_tools.is_unattended({}, {"session_id": "abc"})


def test_bot_tools_loaded_from_config(tmp_path, monkeypatch):
    monkeypatch.delenv("SAI_CONFIG", raising=False)
    root = paths.ensure_bot_dirs(tmp_path / "S")
    write_config(root, {"code_runner": {"enabled": True}, "mail": {"enabled": True}, "calendar": {"enabled": True}})
    specs, handlers, gates = bot_tools.load("agent", root)
    assert {s["function"]["name"] for s in specs} == {"read_mail", "read_mail_message", "read_calendar", "run_python"}
    assert gates == {"run_python": "code"}
    assert bot_tools.load("quick", root) == ([], {}, {})


def test_router_sends_bot_requests_to_agent():
    import intent_router as ir

    assert ir.rule_route("what's on my calendar today?", [], False) == "agent"
    assert ir.rule_route("any unread emails from the bank", [], False) == "agent"
    assert ir.rule_route("start the roomba", [], False) == "agent"
    assert ir.rule_route("what's the weather today", [], False) == "web"


def test_missing_stdio_command_gives_clear_error():
    import tool_bridge
    c = tool_bridge.StdioClient("npx-not-installed-xyz", [])
    try:
        c.start()
    except tool_bridge.MCPError as e:
        assert "was not found on PATH" in str(e)
    else:
        raise AssertionError("expected MCPError")
    c2 = tool_bridge.StdioClient("npx", [])
    c2.cmd[0] = "/nonexistent/dir/npx"
    try:
        c2.start()
    except tool_bridge.MCPError as e:
        assert "Node.js LTS" in str(e)
    else:
        raise AssertionError("expected MCPError")
