#!/usr/bin/env python3
"""Fixed-prompt speed benchmark for Ollama models and llama-server profiles.

  python bench.py run --label before [--models gemma4:26b-a4b-it-qat,...]          # Ollama
  python bench.py run --label mtp --openai-url http://127.0.0.1:8092 --name gemma-mtp
  python bench.py compare before.json after.json [more.json ...]       # markdown table

Speed = eval_count / eval_duration (Ollama), or llama-server timings.predicted_per_second.
GPU % = size_vram / size from /api/ps; CONTEXT = context_length from /api/ps.
Results go to Documents\\Sovereign AI\\speedups\\bench (never the Desktop).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OUT = Path(os.environ.get("SOVEREIGN_ROOT") or Path(os.environ.get("USERPROFILE") or Path.home()) / "Documents" / "Sovereign AI") / "speedups" / "bench"
DEFAULT_MODELS = ["gemma4:26b-a4b-it-qat", "nemotron-3.5-lightning:latest", "nemotron-3.5-bolt:e4b"]
NUM_PREDICT = 256

PROMPTS = [
    ("short", "In two sentences, what is a hash table?"),
    ("explain", "Explain how a refrigerator moves heat out of the box. Use about 150 words."),
    ("code", "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring."),
    ("summarize", "Summarize in five bullet points: The committee met on Tuesday to review the budget. Revenue rose 4% but "
                  "maintenance costs grew 11% because two pumps failed. Staff proposed delaying the new roof to next year, "
                  "raising parking fees by $5, and applying for a state water grant due on March 1. The chair asked for a "
                  "vendor comparison before the next meeting and noted that reserves cover four months of expenses."),
    ("reason", "A train leaves at 2:15 pm going 60 mph. A second train leaves the same station at 3:00 pm going 80 mph on "
               "the same track. When does the second train catch up? Show the steps."),
]


def http(method: str, url: str, data=None, timeout: float = 900, retries: int = 3):
    body = json.dumps(data).encode() if data is not None else None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode() or "{}")
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if attempt >= retries or e.code < 500:
                raise RuntimeError(f"HTTP {e.code} from {url}: {detail}") from None
            print(f"  HTTP {e.code} ({detail.strip()}); retrying in 15 s", flush=True)
            time.sleep(15)


def wait_unloaded(timeout: float = 60) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not (http("GET", f"{OLLAMA}/api/ps").get("models") or []):
            time.sleep(2)
            return
        time.sleep(2)


def installed() -> list[str]:
    return [m.get("name") for m in http("GET", f"{OLLAMA}/api/tags").get("models") or []]


def ps_info(model: str) -> dict:
    for m in http("GET", f"{OLLAMA}/api/ps").get("models") or []:
        if m.get("name") == model or m.get("model") == model:
            size, vram = m.get("size") or 0, m.get("size_vram") or 0
            return {"gpu_pct": round(100 * vram / size, 1) if size else None, "size_gb": round(size / 1e9, 2),
                    "context": m.get("context_length")}
    return {}


def ollama_ps_text() -> str:
    try:
        return subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=30).stdout
    except Exception as e:
        return f"(ollama ps failed: {e})"


def nvidia_used_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def bench_ollama(model: str) -> dict:
    opts = {"temperature": 0, "seed": 42, "num_predict": NUM_PREDICT}
    t0 = time.time()
    warm = http("POST", f"{OLLAMA}/api/generate", {"model": model, "prompt": "Say OK.", "stream": False, "think": False,
                                                    "keep_alive": "10m", "options": {"num_predict": 4}})
    res = {"model": model, "backend": "ollama", "load_s": round((warm.get("load_duration") or 0) / 1e9, 2),
           "warm_wall_s": round(time.time() - t0, 2), "prompts": []}
    for name, prompt in PROMPTS:
        d = http("POST", f"{OLLAMA}/api/generate", {"model": model, "prompt": prompt, "stream": False, "think": False,
                                                     "keep_alive": "10m", "options": opts})
        ec, ed = d.get("eval_count") or 0, d.get("eval_duration") or 0
        pc, pd = d.get("prompt_eval_count") or 0, d.get("prompt_eval_duration") or 0
        res["prompts"].append({"name": name, "eval_count": ec, "eval_duration_ns": ed,
                               "tok_s": round(ec / (ed / 1e9), 1) if ed else None,
                               "prompt_tok_s": round(pc / (pd / 1e9), 1) if pd else None})
    res.update(ps_info(model))
    res["vram_used_mib"] = nvidia_used_mib()
    rates = [p["tok_s"] for p in res["prompts"] if p["tok_s"]]
    res["tok_s_mean"] = round(statistics.mean(rates), 1) if rates else None
    return res


def bench_openai(url: str, name: str) -> dict:
    url = url.rstrip("/")
    res = {"model": name, "backend": "llama-server", "prompts": []}
    for pname, prompt in PROMPTS:
        t0 = time.time()
        d = http("POST", f"{url}/v1/chat/completions", {"messages": [{"role": "user", "content": prompt}], "temperature": 0,
                                                         "seed": 42, "max_tokens": NUM_PREDICT, "stream": False})
        wall = time.time() - t0
        t = d.get("timings") or {}
        n = (d.get("usage") or {}).get("completion_tokens") or t.get("predicted_n") or 0
        rate = t.get("predicted_per_second") or (n / wall if wall else None)
        entry = {"name": pname, "eval_count": n, "tok_s": round(rate, 1) if rate else None}
        if "draft_n" in t:
            entry["draft_n"], entry["draft_accepted"] = t.get("draft_n"), t.get("draft_n_accepted")
        res["prompts"].append(entry)
    res["vram_used_mib"] = nvidia_used_mib()
    rates = [p["tok_s"] for p in res["prompts"] if p["tok_s"]]
    res["tok_s_mean"] = round(statistics.mean(rates), 1) if rates else None
    return res


def cmd_run(a) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"label": a.label, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "results": []}
    try:
        report["ollama_version"] = http("GET", f"{OLLAMA}/api/version").get("version")
    except Exception:
        report["ollama_version"] = None
    report["env"] = {k: os.environ.get(k) for k in ("OLLAMA_CONTEXT_LENGTH", "OLLAMA_KV_CACHE_TYPE", "OLLAMA_FLASH_ATTENTION")}
    if a.openai_url:
        report["results"].append(bench_openai(a.openai_url, a.name or "llama-server"))
    else:
        have = installed()
        models = [m.strip() for m in (a.models or ",".join(DEFAULT_MODELS)).split(",") if m.strip()]
        for m in models:
            if m not in have:
                print(f"skip {m}: not installed")
                continue
            print(f"benchmarking {m} ...", flush=True)
            try:
                r = bench_ollama(m)
                print(f"  {m}: {r['tok_s_mean']} tok/s, GPU {r.get('gpu_pct')}%, ctx {r.get('context')}")
            except Exception as e:
                r = {"model": m, "error": str(e)}
                print(f"  {m}: FAILED {e}")
            report["results"].append(r)
            if a.unload:
                try:
                    http("POST", f"{OLLAMA}/api/generate", {"model": m, "prompt": "", "keep_alive": 0, "stream": False})
                    wait_unloaded()
                except Exception:
                    pass
        report["ollama_ps"] = ollama_ps_text()
    path = Path(a.out) if a.out else OUT / f"bench-{a.label}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {path}")
    return 0


def cmd_compare(a) -> int:
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.files]
    labels = [r["label"] for r in reports]
    models: list[str] = []
    for r in reports:
        for x in r["results"]:
            if x["model"] not in models:
                models.append(x["model"])
    head = "| Model | " + " | ".join(f"{l} tok/s | {l} GPU% | {l} ctx" for l in labels) + " |"
    print(head)
    print("|" + "---|" * (1 + 3 * len(labels)))
    for m in models:
        cells = []
        for r in reports:
            x = next((y for y in r["results"] if y["model"] == m), None)
            cells += [str(x.get("tok_s_mean")) if x else "-", str(x.get("gpu_pct", "-")) if x else "-", str(x.get("context", "-")) if x else "-"]
        print(f"| {m} | " + " | ".join(cells) + " |")
    print()
    print("| Model | " + " | ".join(f"{l} warm-up s (load+first reply)" for l in labels) + " |")
    print("|" + "---|" * (1 + len(labels)))
    for m in models:
        cells = []
        for r in reports:
            x = next((y for y in r["results"] if y["model"] == m), None)
            cells.append(str(x.get("warm_wall_s", "-")) if x else "-")
        print(f"| {m} | " + " | ".join(cells) + " |")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--label", required=True)
    r.add_argument("--models")
    r.add_argument("--openai-url")
    r.add_argument("--name")
    r.add_argument("--out")
    r.add_argument("--unload", action="store_true", help="unload each model after its run")
    c = sub.add_parser("compare")
    c.add_argument("files", nargs="+")
    a = ap.parse_args()
    return cmd_run(a) if a.cmd == "run" else cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
