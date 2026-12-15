"""Router: rules -> CPU kNN -> default chat; Bolt only if already loaded; legacy fallback."""
import hashlib
import math
import re

import pytest

import intent_router as ir
import route_knn


def bow_encoder(texts):
    """Deterministic bag-of-words hashing encoder (stands in for MiniLM in unit tests)."""
    out = []
    for t in texts:
        v = [0.0] * 256
        for w in re.findall(r"[a-z]+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1.0
        out.append(v)
    return out


EXAMPLES = [
    ("plan the project step tasks schedule", "agent"),
    ("organize research plan tasks chapters", "agent"),
    ("hello how are you doing today friend", "chat"),
    ("write a poem about autumn leaves", "chat"),
    ("price of stock news today", "web"),
    ("describe this photo picture", "vision"),
    ("summary of the attached file notes", "files"),
]


@pytest.fixture
def knn():
    r = route_knn.KnnRouter(EXAMPLES, encoder=bow_encoder, k=3, threshold=0.5, threshold_costly=0.6)
    route_knn.set_router(r)
    yield r
    route_knn.set_router(None)


@pytest.fixture
def no_bolt(monkeypatch):
    calls = []

    def fake_bolt(*a, **k):
        calls.append(a)
        return "agent"

    monkeypatch.setattr(ir, "bolt_classify", fake_bolt)
    return calls


def test_rules_win_first(knn, no_bolt):
    assert ir.classify("What is the weather in Chicago today?", [], False) == ("web", "rules")
    assert no_bolt == []


def test_knn_routes_confident_match(knn, no_bolt, monkeypatch):
    monkeypatch.setattr(ir, "bolt_loaded", lambda: False)
    route, how = ir.classify("hello friend how are you", [], False)
    assert route == "chat" and how.startswith("knn:")
    assert no_bolt == []


def test_costly_route_needs_higher_confidence(knn):
    # Weak overlap with an agent example: below the costly threshold -> no route.
    route, conf = knn.predict("plan dinner", knn.allowed(False, False, False))
    assert route is None and conf < 0.6


def test_low_confidence_defaults_to_chat_without_bolt(knn, no_bolt, monkeypatch):
    monkeypatch.setattr(ir, "bolt_loaded", lambda: False)
    assert ir.classify("zxqv blorp", [], False) == ("chat", "default")
    assert no_bolt == []


def test_low_confidence_uses_bolt_only_when_loaded(knn, no_bolt, monkeypatch):
    monkeypatch.setattr(ir, "bolt_loaded", lambda: True)
    assert ir.classify("zxqv blorp", [], False) == ("agent", "bolt")
    assert len(no_bolt) == 1


def test_allowed_labels_respect_context(knn):
    assert "vision" not in knn.allowed(False, False, False)
    assert "files" not in knn.allowed(False, False, False)
    assert "files" in knn.allowed(True, False, False)
    route, _ = knn.predict("describe this photo picture", knn.allowed(False, False, False))
    assert route != "vision"


def test_encoder_failure_falls_back_to_legacy(no_bolt, monkeypatch):
    def broken(_texts):
        raise OSError("model not cached")

    r = route_knn.KnnRouter(EXAMPLES, encoder=broken)
    assert not r.available and "model not cached" in r.error
    route_knn.set_router(r)
    try:
        assert ir.classify("zxqv blorp", [], False) == ("agent", "bolt")
    finally:
        route_knn.set_router(None)


def test_legacy_fallback_when_bolt_errors(monkeypatch):
    r = route_knn.KnnRouter(EXAMPLES, encoder=lambda t: (_ for _ in ()).throw(RuntimeError("x")))
    route_knn.set_router(r)

    def boom(*a, **k):
        raise RuntimeError("ollama down")

    monkeypatch.setattr(ir, "bolt_classify", boom)
    try:
        assert ir.classify("zxqv", [], True) == ("vision", "rules")  # image attached -> rules
        assert ir.classify("zxqv", [], False) == ("chat", "fallback")
    finally:
        route_knn.set_router(None)


def test_router_mode_bolt_keeps_old_behaviour(knn, no_bolt, monkeypatch):
    import sovereign_models as m

    monkeypatch.setitem(m.load(), "router_mode", "bolt")
    assert ir.classify("hello friend how are you", [], False) == ("agent", "bolt")


def test_seed_examples_cover_all_routes():
    ex = route_knn.load_examples([route_knn.SEED_FILE])
    labels = {r for _, r in ex}
    assert set(ir.ROUTES) <= labels
    assert all(sum(1 for _, r in ex if r == lab) >= 8 for lab in labels)


def test_bolt_loaded_reads_api_ps(monkeypatch):
    import llm_backend

    monkeypatch.setattr(llm_backend, "loaded_ollama_models", lambda timeout=2.0: ["gemma4:26b-a4b-it-qat"])
    assert ir.bolt_loaded() is False
    monkeypatch.setattr(llm_backend, "loaded_ollama_models", lambda timeout=2.0: ["nemotron-3.5-bolt:e4b"])
    assert ir.bolt_loaded() is True


@pytest.mark.needs_model
def test_real_minilm_on_held_out_prompts(no_bolt, monkeypatch):
    pytest.importorskip("sentence_transformers", reason="real MiniLM check needs sentence-transformers")
    route_knn.set_router(None)
    r = route_knn.KnnRouter(route_knn.load_examples([route_knn.SEED_FILE]))
    if not r.available:
        pytest.skip(f"MiniLM unavailable: {r.error}")
    route_knn.set_router(r)
    monkeypatch.setattr(ir, "bolt_loaded", lambda: False)
    try:
        cases = {
            "Can you help me polish my personal statement?": "chat",
            "Sketch a fox sleeping under a pine tree": "image",
        }
        for text, want in cases.items():
            got, how = ir.classify(text, [], False)
            assert got == want, (text, got, how)
    finally:
        route_knn.set_router(None)
