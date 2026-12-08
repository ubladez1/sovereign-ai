import llm_backend as lb


def _setup(monkeypatch, tmp_path, fail):
    monkeypatch.setattr(lb.models, "backend_for", lambda m: "llama_server:gemma_mtp")
    monkeypatch.setattr(lb, "_pid_dir", lambda: tmp_path)
    monkeypatch.setattr(lb, "stop_profile", lambda name: None)
    lb._down_until.clear()
    calls = {"ensure": 0, "ollama": 0}

    def ensure(name, timeout_s=240):
        calls["ensure"] += 1
        if fail:
            raise RuntimeError("only 900 MiB VRAM free")
        return 8092

    def http(method, url, data=None, timeout=600):
        if url.endswith("/api/tags"):
            return {"models": [{"name": "gemma4:26b-a4b-it-qat"}]}
        if url.endswith("/api/chat"):
            calls["ollama"] += 1
            return {"message": {"role": "assistant", "content": "from ollama"}}
        return {"choices": [{"message": {"role": "assistant", "content": "from llama"}}]}

    monkeypatch.setattr(lb, "ensure_profile", ensure)
    monkeypatch.setattr(lb, "_http", http)
    return calls


def test_llama_server_used_when_healthy(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, tmp_path, fail=False)
    out = lb.chat("gemma4:26b-a4b-it-qat", [{"role": "user", "content": "hi"}])
    assert out["message"]["content"] == "from llama" and calls["ollama"] == 0


def test_falls_back_to_ollama_and_cools_down(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, tmp_path, fail=True)
    out = lb.chat("gemma4:26b-a4b-it-qat", [{"role": "user", "content": "hi"}])
    assert out["message"]["content"] == "from ollama"
    lb.chat("gemma4:26b-a4b-it-qat", [{"role": "user", "content": "again"}])
    assert calls["ensure"] == 1 and calls["ollama"] == 2  # second turn skips the doomed load
    assert "VRAM" in (tmp_path / "fallback.log").read_text()


def test_fallback_uses_lighter_ollama_model(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, tmp_path, fail=True)
    seen = []
    orig = lb._http

    def http(method, url, data=None, timeout=600):
        if url.endswith("/api/tags"):
            return {"models": [{"name": "gemma4:26b"}, {"name": "gemma4:26b-a4b-it-qat"}]}
        if url.endswith("/api/chat"):
            seen.append(data["model"])
        return orig(method, url, data, timeout)

    monkeypatch.setattr(lb, "_http", http)
    monkeypatch.setattr(lb.models, "main_model", lambda: "gemma4:26b")
    monkeypatch.setattr(lb.models, "get", lambda k: "gemma4:26b-a4b-it-qat" if k == "fallback_main" else None)
    lb.chat("gemma4:26b", [{"role": "user", "content": "hi"}])
    assert seen == ["gemma4:26b-a4b-it-qat"]
