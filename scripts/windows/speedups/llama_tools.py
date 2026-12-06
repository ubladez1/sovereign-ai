#!/usr/bin/env python3
"""llama.cpp llama-server helpers for Sovereign (actions 6 and 7).

  python llama_tools.py ollama-blob --model nemotron-3.5-lightning:latest
  python llama_tools.py tune-lightning --exe ...\\llama-server.exe --model ...gguf [--candidates 40,32,24,16,8]
  python llama_tools.py bench-mtp --exe ... --model gemma-4-26B_q4_0-it.gguf --draft mtp-...Q8_0.gguf [--mmproj ...]
  python llama_tools.py set-config backend_lightning=llama_server:lightning   (writes sovereign_models.json)
  python llama_tools.py show-config
  python llama_tools.py setup-profile --name lightning|gemma_mtp --exe ... --model ... [--draft --mmproj] [--load-check]
      (untuned profile, no timing; replaced by tune-lightning / bench-mtp)

Profiles are written to <open-webui-data>\\lib\\llama_profiles.json. Reports go to
Documents\\Sovereign AI\\speedups\\llama. Nothing here is enabled until set-config is run.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HOME = Path(os.environ.get("USERPROFILE") or Path.home())
LIB = Path(os.environ.get("DATA_DIR") or HOME / "open-webui-data") / "lib"
OUT = Path(os.environ.get("SOVEREIGN_ROOT") or HOME / "Documents" / "Sovereign AI") / "speedups" / "llama"
OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
PROMPTS = [
    "Explain how a refrigerator moves heat out of the box. Use about 150 words.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "A train leaves at 2:15 pm going 60 mph. A second train leaves at 3:00 pm going 80 mph on the same track. When does it catch up? Show steps.",
]


def http(method, url, data=None, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(data).encode() if data is not None else None, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def gpu_mib() -> tuple[int | None, int | None]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
        used, total = (int(x) for x in out.split(","))
        return used, total
    except Exception:
        return None, None


def unload_ollama():
    try:
        for m in http("GET", f"{OLLAMA}/api/ps", timeout=5).get("models") or []:
            http("POST", f"{OLLAMA}/api/generate", {"model": m["name"], "prompt": "", "keep_alive": 0, "stream": False}, timeout=60)
    except Exception:
        pass
    time.sleep(3)


def start(exe: str, args: list[str], port: int, log: Path, timeout=420) -> subprocess.Popen:
    log.parent.mkdir(parents=True, exist_ok=True)
    flags = 0x08000000 if os.name == "nt" else 0
    proc = subprocess.Popen([exe, *args, "--host", "127.0.0.1", "--port", str(port)], stdout=log.open("ab"), stderr=subprocess.STDOUT, creationflags=flags)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited ({proc.returncode}); see {log}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            pass
        time.sleep(2)
    proc.kill()
    raise RuntimeError(f"llama-server not healthy after {timeout}s; see {log}")


def stop(proc: subprocess.Popen):
    try:
        proc.terminate()
        proc.wait(timeout=30)
    except Exception:
        proc.kill()
    time.sleep(3)


def measure(port: int, max_tokens=256) -> dict:
    rates, drafts, accepted = [], 0, 0
    for p in PROMPTS:
        d = http("POST", f"http://127.0.0.1:{port}/v1/chat/completions",
                 {"messages": [{"role": "user", "content": p}], "temperature": 0, "seed": 42, "max_tokens": max_tokens})
        t = d.get("timings") or {}
        if t.get("predicted_per_second"):
            rates.append(t["predicted_per_second"])
        drafts += t.get("draft_n") or 0
        accepted += t.get("draft_n_accepted") or 0
    out = {"tok_s": round(sum(rates) / len(rates), 1) if rates else None}
    if drafts:
        out["draft_acceptance"] = round(accepted / drafts, 3)
    used, total = gpu_mib()
    out["vram_used_mib"], out["vram_total_mib"] = used, total
    return out


def save_profile(name: str, profile: dict):
    LIB.mkdir(parents=True, exist_ok=True)
    path = LIB / "llama_profiles.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[name] = profile
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"profile '{name}' saved to {path}")


def cmd_blob(a) -> int:
    # stdin closed + timeout: if the server is down, the ollama CLI launches the tray app, which inherits our pipes.
    try:
        out = subprocess.run(["ollama", "show", "--modelfile", a.model], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, timeout=60).stdout or ""
    except subprocess.TimeoutExpired:
        print("", end="")
        return 1
    for line in out.splitlines():
        if line.startswith("FROM ") and ("blobs" in line or line.strip().endswith(".gguf")):
            path = line[5:].strip()
            if Path(path).exists():
                print(path)
                return 0
    print("", end="")
    return 1


def cmd_tune(a) -> int:
    unload_ollama()
    baseline, _ = gpu_mib()
    base = ["-m", a.model, "-ngl", "999", "-fa", "on", "-c", str(a.ctx), "-ctk", "q8_0", "-ctv", "q8_0", "--jinja", "--parallel", "1"]
    results = []
    for n in [int(x) for x in a.candidates.split(",")]:
        args = base + ["--n-cpu-moe", str(n)]
        print(f"--n-cpu-moe {n}: loading ...", flush=True)
        try:
            proc = start(a.exe, args, a.port, OUT / f"tune-lightning-{n}.log")
        except Exception as e:
            print(f"  failed: {e}")
            results.append({"n_cpu_moe": n, "error": str(e)})
            continue
        try:
            m = measure(a.port)
            m["n_cpu_moe"] = n
            results.append(m)
            print(f"  {m}")
        finally:
            stop(proc)
    ok = [r for r in results if r.get("tok_s") and (r.get("vram_total_mib") is None or r["vram_used_mib"] <= r["vram_total_mib"] - a.headroom_mib)]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"tune-lightning-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    if not ok:
        print("No setting worked within the VRAM headroom; profile not written.")
        return 2
    best = max(ok, key=lambda r: r["tok_s"])
    save_profile("lightning", {"exe": a.exe, "port": a.port, "args": base + ["--n-cpu-moe", str(best["n_cpu_moe"])],
                               "unload_after_job": True, "measured_tok_s": best["tok_s"], "model": a.model,
                               "min_free_mib": _min_free(best.get("vram_used_mib"), baseline)})
    print(f"best --n-cpu-moe {best['n_cpu_moe']}: {best['tok_s']} tok/s (VRAM {best['vram_used_mib']} MiB)")
    print("Enable with: python llama_tools.py set-config backend_lightning=llama_server:lightning agent=nemotron-3.5-lightning:latest")
    return 0


def _min_free(vram_used, baseline) -> int | None:
    """VRAM the profile needs free before it starts (used by llm_backend to fall back to Ollama)."""
    if vram_used is None or baseline is None:
        return None
    return int(vram_used - baseline + 256)


def cmd_mtp(a) -> int:
    unload_ollama()
    baseline, _ = gpu_mib()
    # --no-mmap: weights are read once and live in VRAM, so the 14 GB file is not kept mapped in system RAM.
    base = ["-m", a.model, "-ngl", "999", "-fa", "on", "-c", str(a.ctx), "-ctk", "q8_0", "-ctv", "q8_0", "--jinja", "--parallel", "1", "--no-mmap"]
    if a.mmproj:
        base += ["--mmproj", a.mmproj, "--no-mmproj-offload"]  # projector on CPU so the 14.4 GB model stays fully on GPU
    configs = [("no-draft", [])] + [(f"mtp-n{n}", ["-md", a.draft, "--spec-type", "draft-mtp", "--spec-draft-n-max", str(n)]) for n in (1, 2, 3)]
    results = []
    for name, extra in configs:
        print(f"{name}: loading ...", flush=True)
        try:
            proc = start(a.exe, base + extra, a.port, OUT / f"mtp-{name}.log")
        except Exception as e:
            print(f"  failed: {e}")
            results.append({"config": name, "error": str(e)})
            continue
        try:
            m = measure(a.port)
            m["config"] = name
            results.append(m)
            print(f"  {m}")
        finally:
            stop(proc)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"bench-mtp-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    good = [r for r in results if r.get("tok_s")]
    if not good:
        return 2
    print("| llama-server config | tok/s | draft acceptance | VRAM MiB |")
    print("|---|---|---|---|")
    for r in good:
        print(f"| {r['config']} | {r['tok_s']} | {r.get('draft_acceptance', '-')} | {r.get('vram_used_mib')} |")
    best = max(good, key=lambda r: r["tok_s"])
    extra = dict(configs)[best["config"]]
    save_profile("gemma_mtp", {"exe": a.exe, "port": a.port, "args": base + extra, "unload_after_job": False,
                               "measured_tok_s": best["tok_s"], "config": best["config"], "model": a.model,
                               "min_free_mib": _min_free(best.get("vram_used_mib"), baseline)})
    print("Compare with the Ollama QAT number from bench.py. Opt in with:")
    print("  python llama_tools.py set-config backend_main=llama_server:gemma_mtp")
    return 0


def lightning_args(model: str, ctx: int, n_cpu_moe: int) -> list[str]:
    return ["-m", model, "-ngl", "999", "-fa", "on", "-c", str(ctx), "-ctk", "q8_0", "-ctv", "q8_0", "--jinja", "--parallel", "1",
            "--n-cpu-moe", str(n_cpu_moe)]


def mtp_args(model: str, draft: str, mmproj: str | None, ctx: int, n_max: int) -> list[str]:
    args = ["-m", model, "-ngl", "999", "-fa", "on", "-c", str(ctx), "-ctk", "q8_0", "-ctv", "q8_0", "--jinja", "--parallel", "1", "--no-mmap"]
    if mmproj:
        args += ["--mmproj", mmproj, "--no-mmproj-offload"]
    return args + ["-md", draft, "--spec-type", "draft-mtp", "--spec-draft-n-max", str(n_max)]


def cmd_setup(a) -> int:
    """Write an untuned (provisional) profile without timing anything. Optional load check: start llama-server
    with a small context, confirm /health, stop. The tuned profile from tune-lightning / bench-mtp replaces it."""
    if a.name == "lightning":
        args = lightning_args(a.model, a.ctx, a.n_cpu_moe)
        check = lightning_args(a.model, 2048, 99)
        profile = {"exe": a.exe, "port": a.port or 8091, "args": args, "unload_after_job": True, "model": a.model}
    else:
        if not a.draft:
            print("--draft is required for gemma_mtp"); return 2
        args = mtp_args(a.model, a.draft, a.mmproj, a.ctx, a.n_max)
        check = None
        profile = {"exe": a.exe, "port": a.port or 8092, "args": args, "unload_after_job": False, "model": a.model,
                   "config": f"mtp-n{a.n_max}"}
    for f in [a.model, a.draft, a.mmproj]:
        if f and not Path(f).exists():
            print(f"missing file: {f}"); return 2
    if a.load_check and check:
        unload_ollama()
        log = OUT / f"loadcheck-{a.name}.log"
        print(f"load check ({a.name}, ctx 2048, experts on CPU) ...", flush=True)
        try:
            proc = start(a.exe, check, profile["port"], log, timeout=600)
        except Exception as e:
            print(f"load check failed: {e}")
            return 3
        stop(proc)
        print("load check OK")
    profile["provisional"] = True
    profile["note"] = "untuned; run the benchmark step to tune and measure before enabling"
    save_profile(a.name, profile)
    return 0


def cmd_set(a) -> int:
    LIB.mkdir(parents=True, exist_ok=True)
    path = LIB / "sovereign_models.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for kv in a.pairs:
        k, _, v = kv.partition("=")
        if v == "":
            data.pop(k, None)
        else:
            try:
                data[k] = json.loads(v)
            except ValueError:
                data[k] = v
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"{path}: {json.dumps(data)}")
    return 0


def cmd_app_ctx(a) -> int:
    """Read or set the Ollama desktop app's Context length slider (it overrides OLLAMA_CONTEXT_LENGTH).
    Run only while the Ollama app is closed."""
    import sqlite3

    db = Path(os.environ.get("LOCALAPPDATA") or HOME / "AppData" / "Local") / "Ollama" / "db.sqlite"
    if not db.exists():
        print("Ollama app settings not found; nothing to do")
        return 0
    con = sqlite3.connect(str(db))
    try:
        cur = con.execute("SELECT context_length FROM settings LIMIT 1").fetchone()
        print(f"Ollama app context_length: {cur[0] if cur else None}")
        if a.value and cur and cur[0] != a.value:
            con.execute("UPDATE settings SET context_length = ?", (a.value,))
            con.commit()
            print(f"Ollama app context_length set to {a.value}")
    finally:
        con.close()
    return 0


def cmd_profile_key(a) -> int:
    path = LIB / "llama_profiles.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for kv in a.pairs:
        k, _, v = kv.partition("=")
        try:
            data[a.name][k] = json.loads(v)
        except ValueError:
            data[a.name][k] = v
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"{a.name}: " + ", ".join(f"{k}={data[a.name].get(k)}" for k in (p.partition('=')[0] for p in a.pairs)))
    return 0


def cmd_show(_a) -> int:
    for name in ("sovereign_models.json", "llama_profiles.json"):
        p = LIB / name
        print(f"== {p}\n{p.read_text(encoding='utf-8') if p.exists() else '(not present: defaults apply)'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("ollama-blob"); b.add_argument("--model", required=True)
    t = sub.add_parser("tune-lightning")
    t.add_argument("--exe", required=True); t.add_argument("--model", required=True)
    t.add_argument("--ctx", type=int, default=16384); t.add_argument("--port", type=int, default=8091)
    t.add_argument("--candidates", default="40,32,24,16,8"); t.add_argument("--headroom-mib", type=int, default=1024)
    m = sub.add_parser("bench-mtp")
    m.add_argument("--exe", required=True); m.add_argument("--model", required=True); m.add_argument("--draft", required=True)
    m.add_argument("--mmproj"); m.add_argument("--ctx", type=int, default=16384); m.add_argument("--port", type=int, default=8092)
    s = sub.add_parser("set-config"); s.add_argument("pairs", nargs="+")
    sub.add_parser("show-config")
    f = sub.add_parser("set-profile-key"); f.add_argument("--name", required=True); f.add_argument("pairs", nargs="+")
    c = sub.add_parser("ollama-app-ctx"); c.add_argument("--value", type=int, default=0)
    w = sub.add_parser("setup-profile")
    w.add_argument("--name", choices=["lightning", "gemma_mtp"], required=True)
    w.add_argument("--exe", required=True); w.add_argument("--model", required=True)
    w.add_argument("--draft"); w.add_argument("--mmproj"); w.add_argument("--ctx", type=int, default=16384)
    w.add_argument("--port", type=int, default=0); w.add_argument("--n-cpu-moe", type=int, default=24)
    w.add_argument("--n-max", type=int, default=2); w.add_argument("--load-check", action="store_true")
    a = ap.parse_args()
    return {"ollama-blob": cmd_blob, "tune-lightning": cmd_tune, "bench-mtp": cmd_mtp, "set-config": cmd_set, "show-config": cmd_show, "ollama-app-ctx": cmd_app_ctx, "setup-profile": cmd_setup, "set-profile-key": cmd_profile_key}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
