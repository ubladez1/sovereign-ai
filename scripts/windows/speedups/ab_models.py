#!/usr/bin/env python3
"""A/B harness: candidate models vs the current main model on fixed vision and agent prompts.

  python ab_models.py [--models gemma4:26b-a4b-it-qat,muse-glimmer,gpt-oss:20b] [--pull]

Vision prompts have a known answer (auto-scored). Agent prompts use Sovereign's real tool
schemas and score whether the model picks the right tool with sensible arguments. Speed
(eval tok/s), GPU % and load time are recorded. Text-only models skip vision prompts.
Results: Documents\\Sovereign AI\\speedups\\ab\\ab-<time>.json and a printed table.
Scores are a small smoke test, not a benchmark; read the saved answers too.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OUT = Path(os.environ.get("SOVEREIGN_ROOT") or Path(os.environ.get("USERPROFILE") or Path.home()) / "Documents" / "Sovereign AI") / "speedups" / "ab"
REPO_LIB = HERE.parents[2] / "lib"
sys.path.insert(0, str(REPO_LIB))


def http(method, url, data=None, timeout=1800, retries=3):
    import urllib.error

    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, data=json.dumps(data).encode() if data is not None else None, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode() or "{}")
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if attempt >= retries or e.code < 500:
                raise RuntimeError(f"HTTP {e.code} from {url}: {detail}") from None
            time.sleep(15)


def img(name: str) -> str:
    return base64.b64encode((HERE / "ab_assets" / name).read_bytes()).decode()


VISION = [
    {"id": "ocr", "prompt": "What text is written in this image? Reply with the text only.", "image": "text_invoice.png",
     "check": lambda t: "4721" in t and "invoice" in t.lower()},
    {"id": "count", "prompt": "How many red circles are in this image? Reply with a number.", "image": "shapes.png",
     "check": lambda t: bool(re.search(r"\b(3|three)\b", t.lower()))},
]

AGENT = [
    {"id": "save_file", "prompt": "Save a file named study_plan.md with three bullet points about preparing for a statistics exam.",
     "check": lambda c: c and c[0]["name"] == "write_file" and "study_plan" in json.dumps(c[0]["arguments"])},
    {"id": "web", "prompt": "Search the web for the latest stable Ollama release and tell me the version.",
     "check": lambda c: c and c[0]["name"] == "web_search"},
    {"id": "search_doc", "prompt": "In the uploaded file book.md, find every place where the word 'lantern' appears.",
     "check": lambda c: c and c[0]["name"] in {"search_document", "read_file"} and "lantern" in json.dumps(c[0]["arguments"]).lower()
     or (c and c[0]["name"] == "search_document")},
    {"id": "image_gen", "prompt": "Generate an image of a copper lantern on a stone ledge at night.",
     "check": lambda c: c and c[0]["name"] == "generate_image"},
    {"id": "no_tool", "prompt": "What is 17 times 23? Answer directly.", "check": lambda c: not c, "answer": "391"},
]


def capabilities(model: str) -> list[str]:
    try:
        return http("POST", f"{OLLAMA}/api/show", {"model": model}).get("capabilities") or []
    except Exception:
        return []


def ps_gpu(model: str):
    for m in http("GET", f"{OLLAMA}/api/ps").get("models") or []:
        if m.get("name") == model:
            return round(100 * (m.get("size_vram") or 0) / (m.get("size") or 1), 1)
    return None


def chat(model, messages, tools=None):
    payload = {"model": model, "messages": messages, "stream": False, "think": False, "keep_alive": "10m",
               "options": {"temperature": 0, "seed": 42, "num_ctx": 16384}}
    if tools:
        payload["tools"] = tools
    return http("POST", f"{OLLAMA}/api/chat", payload)


def rate(d):
    ec, ed = d.get("eval_count") or 0, d.get("eval_duration") or 0
    return round(ec / (ed / 1e9), 1) if ed else None


def run_model(model: str) -> dict:
    import sovereign_agent as sa

    caps = capabilities(model)
    res = {"model": model, "capabilities": caps, "vision": [], "agent": []}
    warm = http("POST", f"{OLLAMA}/api/generate", {"model": model, "prompt": "Say OK.", "stream": False, "keep_alive": "10m", "options": {"num_predict": 4}})
    res["load_s"] = round((warm.get("load_duration") or 0) / 1e9, 1)
    res["gpu_pct"] = ps_gpu(model)
    if "vision" in caps:
        for v in VISION:
            d = chat(model, [{"role": "user", "content": v["prompt"], "images": [img(v["image"])]}])
            text = (d.get("message") or {}).get("content") or ""
            res["vision"].append({"id": v["id"], "pass": bool(v["check"](text)), "tok_s": rate(d), "answer": text[:500]})
    tools = sa.tools_for_route("agent") + [t for t in sa.TOOL_SPECS if t["function"]["name"] == "generate_image"]
    for a in AGENT:
        d = chat(model, [{"role": "system", "content": sa.SYSTEM_PROMPT}, {"role": "user", "content": a["prompt"]}], tools)
        msg = d.get("message") or {}
        calls = [{"name": (c.get("function") or {}).get("name"), "arguments": (c.get("function") or {}).get("arguments")} for c in msg.get("tool_calls") or []]
        ok = bool(a["check"](calls))
        if a.get("answer"):
            ok = ok and a["answer"] in (msg.get("content") or "")
        res["agent"].append({"id": a["id"], "pass": ok, "tok_s": rate(d), "calls": calls, "answer": (msg.get("content") or "")[:500]})
    http("POST", f"{OLLAMA}/api/generate", {"model": model, "prompt": "", "keep_alive": 0, "stream": False})
    for _ in range(30):
        if not (http("GET", f"{OLLAMA}/api/ps").get("models") or []):
            break
        time.sleep(2)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--pull", action="store_true")
    a = ap.parse_args()
    import sovereign_models as m

    models = [x for x in (a.models or f"{m.main_model()},muse-glimmer,gpt-oss:20b").split(",") if x]
    have = [x.get("name") for x in http("GET", f"{OLLAMA}/api/tags").get("models") or []]
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "results": []}
    for model in models:
        full = model if ":" in model else model + ":latest"
        if full not in have and model not in have:
            if not a.pull:
                print(f"skip {model}: not installed (use --pull)")
                continue
            print(f"pulling {model} ...", flush=True)
            http("POST", f"{OLLAMA}/api/pull", {"model": model, "stream": False}, timeout=7200)
        print(f"testing {model} ...", flush=True)
        try:
            report["results"].append(run_model(model))
        except Exception as e:
            report["results"].append({"model": model, "error": str(e)})
    path = OUT / f"ab-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("| Model | GPU % | load s | vision pass | agent pass | mean tok/s |")
    print("|---|---|---|---|---|---|")
    for r in report["results"]:
        if "error" in r:
            print(f"| {r['model']} | error: {r['error'][:60]} | | | | |")
            continue
        rates = [x["tok_s"] for x in r["vision"] + r["agent"] if x.get("tok_s")]
        vis = f"{sum(x['pass'] for x in r['vision'])}/{len(r['vision'])}" if r["vision"] else "n/a (text only)"
        print(f"| {r['model']} | {r['gpu_pct']} | {r['load_s']} | {vis} | {sum(x['pass'] for x in r['agent'])}/{len(r['agent'])} | {round(sum(rates)/len(rates),1) if rates else '-'} |")
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
