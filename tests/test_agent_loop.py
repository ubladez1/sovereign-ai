"""Agent loop: repeat-failure detector, abstract errors, per-route tools, observation masking."""
import json

import pytest

import glossary_engine as ge
import sovereign_agent as sa


def test_max_steps_unchanged():
    assert sa.MAX_STEPS == 16


@pytest.mark.parametrize("route", ["chat", "web", "files", "vision", "image", "summary", "glossary", "check", "agent"])
def test_route_subsets_are_4_to_7_known_tools(route):
    names = [t["function"]["name"] for t in sa.tools_for_route(route)]
    assert 4 <= len(names) <= 7
    assert set(names) <= set(sa.TOOLS)


def test_unknown_route_gets_all_tools_and_quick_gets_none():
    assert len(sa.tools_for_route(None)) == len(sa.TOOL_SPECS) == 11
    assert sa.tools_for_route("quick") == []


def test_mask_observations_keeps_last_two():
    msgs = [{"role": "system", "content": "s"}]
    for i in range(4):
        msgs.append({"role": "tool", "tool_name": f"t{i}", "content": "x" * 500, "_step": i})
    out = sa.mask_observations(msgs, keep_last=2)
    assert out[1]["content"].startswith("[t0 returned 500 chars at step 0")
    assert out[2]["content"].startswith("[t1 returned")
    assert out[3]["content"] == "x" * 500 and out[4]["content"] == "x" * 500
    assert all(not any(k.startswith("_") for k in m) for m in out)
    assert msgs[1]["content"] == "x" * 500  # original untouched


def test_abstract_error_does_not_echo_args():
    text = sa.abstract_error("read_file", "the file or item was not found", 2)
    assert "read_file" in text and "failed 2 times" in text


def test_call_key_is_order_insensitive():
    assert sa.call_key("t", {"a": 1, "b": 2}) == sa.call_key("t", '{"b": 2, "a": 1}')


class Script:
    """Scripted model: returns queued responses and records what it was sent."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.sent = []

    def __call__(self, model, messages, tools, timeout=600):
        self.sent.append({"messages": json.loads(json.dumps(messages)), "tools": tools})
        return self.responses.pop(0)


def call(name, **args):
    return {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}}


def answer(text):
    return {"message": {"role": "assistant", "content": text}}


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(ge, "check_ollama", lambda models: list(models))
    runs = {"n": 0}

    def failing_read(ctx, path, **kw):
        runs["n"] += 1
        raise FileNotFoundError(f"{path} does not exist")

    monkeypatch.setitem(sa.TOOLS, "read_file", failing_read)
    monkeypatch.setitem(sa.TOOLS, "list_files", lambda ctx, **kw: "a.md\nb.md")
    return tmp_path, runs


def test_repeated_failed_call_is_blocked_and_args_hidden(env, monkeypatch):
    root, runs = env
    script = Script([
        call("read_file", path="SECRET_missing.txt"),
        call("read_file", path="SECRET_missing.txt"),
        call("list_files"),
        answer("done"),
    ])
    monkeypatch.setattr(sa, "_ollama_chat", script)
    res = sa.run_agent("read it", [], root=root, model="gemma4:26b-a4b-it-qat", route="files")
    assert res["text"] == "done"
    assert runs["n"] == 1                       # second identical call never ran
    assert res["repeated_calls"] == 1 and res["failed_calls"] == 1
    last = json.dumps(script.sent[-1]["messages"])
    assert "SECRET_missing" not in last         # failed args never shown back to the model
    assert "not found" in last
    names = [t["function"]["name"] for t in script.sent[0]["tools"]]
    assert names == [n for n in [t["function"]["name"] for t in sa.TOOL_SPECS] if n in sa.ROUTE_TOOLS["files"]]


def test_three_repeats_force_final_answer(env, monkeypatch):
    root, runs = env
    script = Script([call("read_file", path="x")] * 4 + [answer("best effort")])
    monkeypatch.setattr(sa, "_ollama_chat", script)
    res = sa.run_agent("go", [], root=root, model="gemma4:26b-a4b-it-qat", route="agent")
    assert res["forced_final"] and res["text"] == "best effort"
    assert runs["n"] == 1 and res["repeated_calls"] == 3
    assert script.sent[-1]["tools"] is None     # final call is tool-free


def test_identical_successful_call_loop_is_stopped(env, monkeypatch):
    root, _ = env
    script = Script([call("list_files")] * 5 + [answer("final")])
    monkeypatch.setattr(sa, "_ollama_chat", script)
    res = sa.run_agent("loop", [], root=root, model="gemma4:26b-a4b-it-qat", route="chat")
    assert res["forced_final"] and res["text"] == "final" and res["repeated_calls"] == 3
    assert len(script.sent) == 6


def test_cap_hit_reported(env, monkeypatch):
    root, _ = env
    script = Script([call("list_files", n=i) for i in range(16)])
    monkeypatch.setattr(sa, "_ollama_chat", script)
    res = sa.run_agent("loop", [], root=root, model="gemma4:26b-a4b-it-qat", route="chat", max_steps=sa.MAX_STEPS)
    assert res["hit_cap"] and len(script.sent) == 16
    # Older observations are masked on the wire (short results stay as-is; long ones get masked).
    assert "Reached the maximum of 16" in res["text"]


def test_old_long_observations_masked_on_wire(env, monkeypatch):
    root, _ = env
    monkeypatch.setitem(sa.TOOLS, "list_files", lambda ctx, **kw: "L" * 1000)
    script = Script([call("list_files", n=i) for i in range(3)] + [answer("ok")])
    monkeypatch.setattr(sa, "_ollama_chat", script)
    sa.run_agent("x", [], root=root, model="gemma4:26b-a4b-it-qat", route="chat")
    tool_msgs = [m for m in script.sent[-1]["messages"] if m["role"] == "tool"]
    assert tool_msgs[0]["content"].startswith("[list_files returned 1000 chars at step 1")
    assert tool_msgs[1]["content"] == tool_msgs[2]["content"] == "L" * 1000


def test_llm_backend_openai_roundtrip():
    import llm_backend as lb

    msgs = [
        {"role": "user", "content": "hi", "images": ["AAAA"]},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "list_files", "arguments": {}}}]},
        {"role": "tool", "tool_name": "list_files", "content": "a.md"},
    ]
    o = lb.to_openai_messages(msgs)
    assert o[0]["content"][1]["image_url"]["url"].startswith("data:image")
    assert o[1]["tool_calls"][0]["function"]["arguments"] == "{}"
    assert o[2]["tool_call_id"] == o[1]["tool_calls"][0]["id"]
    back = lb.from_openai_response({"choices": [{"message": {"content": "", "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": "{\"path\": \"a\"}"}}]}}]})
    assert back["message"]["tool_calls"][0]["function"]["arguments"] == {"path": "a"}


def test_models_config_override(tmp_path, monkeypatch):
    import sovereign_models as m

    monkeypatch.setenv("SOVEREIGN_MODEL_MAIN", "gemma4:26b-a4b-it-qat")
    cfg = m.load(refresh=True)
    try:
        assert m.main_model() == "gemma4:26b-a4b-it-qat"
        assert m.model_for_route("chat") == "gemma4:26b-a4b-it-qat"
        assert m.backend_for("gemma4:26b-a4b-it-qat") == "ollama"
    finally:
        monkeypatch.delenv("SOVEREIGN_MODEL_MAIN")
        m.load(refresh=True)
