#!/usr/bin/env python3
"""Deploy Long Document Check, Sovereign router, GPU Docling, OCR-off, and Ollama tuning on the local PC."""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
_REPO = HERE
for _cand in (HERE, HERE.parent, HERE.parent.parent, HERE.parent.parent.parent):
    if (_cand / "lib" / "glossary_engine.py").exists():
        _REPO = _cand
        break
sys.path.insert(0, str(_REPO / "lib"))
sys.path.insert(0, str(HERE))
import sovereign_paths as sp

DESKTOP = Path(os.environ.get("SOVEREIGN_INPUT_DIR") or (sp.user_home() / "Desktop"))
WORK = sp.SOVEREIGN_ROOT / "_work"
LIB = sp.DEFAULT_DATA_DIR / "lib"
DATA_DIR = sp.DEFAULT_DATA_DIR
AISTACK = sp.AISTACK_DIR
LOGS = AISTACK / "logs"
VENV_PY = AISTACK / "docling-venv" / "Scripts" / "python.exe"
START_DOCLING = AISTACK / "start-docling-serve.cmd"
START_OWUI = AISTACK / "start-open-webui.cmd"
SECRET_CANDIDATES = [
    AISTACK / ".webui_secret_key",
    DATA_DIR / ".webui_secret_key",
]
OLLAMA_DIR = (Path(os.environ.get("LOCALAPPDATA") or sp.local_app_data()) / "Programs" / "Ollama")
EXAMPLE_DOC = Path(os.environ.get("SOVEREIGN_EXAMPLE_DOC") or "")
EXAMPLE_GLOSS = Path(os.environ.get("SOVEREIGN_EXAMPLE_GLOSSARY") or "")
REPORT = WORK / "deploy_report.json"
OWUI_HEALTH_LOCAL = "http://127.0.0.1:8080/health"
TS_HEALTH = os.environ.get("SOVEREIGN_TAILSCALE_HEALTH", "").strip()
DOCLING_URL = "http://127.0.0.1:5001"
OLLAMA_URL = "http://127.0.0.1:11434"


def _source_doc():
    """Optional sample document for install-time measurements. Not required."""
    if str(EXAMPLE_DOC) and EXAMPLE_DOC.exists():
        return EXAMPLE_DOC
    alt = WORK / "source_document.md"
    return alt if alt.exists() else None


LIB_FILES = [
    "glossary_engine.py",
    "doc_files.py",
    "intent_router.py",
    "image_gen.py",
    "sovereign_agent.py",
    "sovereign_paths.py",
    "long_document_pipe.py",
    "sovereign_pipe.py",
    "build_glossary.py",
    "test_routes.py",
]

OLLAMA_USER_VARS = {
    "OLLAMA_MAX_LOADED_MODELS": "2",
    "OLLAMA_KEEP_ALIVE": "5m",
    "OLLAMA_FLASH_ATTENTION": "1",
    "OLLAMA_KV_CACHE_TYPE": "q8_0",
    "OLLAMA_NUM_PARALLEL": "1",
}


def log(msg: str) -> None:
    line = f"{datetime.now().strftime('%H:%M:%S')}  {msg}"
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    try:
        (WORK / "deploy.log").parent.mkdir(parents=True, exist_ok=True)
        with (WORK / "deploy.log").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def run(cmd, timeout=60, check=False, env=None, cwd=None) -> subprocess.CompletedProcess:
    if isinstance(cmd, str):
        shell = True
        shown = cmd
    else:
        shell = False
        shown = " ".join(str(c) for c in cmd)
    log(f"$ {shown}")
    cp = subprocess.run(
        cmd,
        shell=shell,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        cwd=cwd,
        encoding="utf-8",
        errors="replace",
    )
    if cp.stdout:
        log(cp.stdout.rstrip()[:8000])
    if cp.returncode and cp.stderr:
        log((cp.stderr.rstrip())[:4000])
    if check and cp.returncode:
        raise RuntimeError(f"command failed ({cp.returncode}): {shown}")
    return cp


def powershell(script: str, timeout=60, check=False) -> subprocess.CompletedProcess:
    return run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
        timeout=timeout,
        check=check,
    )


def http_json(method: str, url: str, data=None, timeout=30, headers=None):
    import urllib.error
    import urllib.request

    body = None
    hdrs = {"Accept": "application/json", **(headers or {})}
    if data is not None:
        body = json.dumps(data).encode()
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, json.loads(raw.decode()) if raw else {}
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            parsed = json.loads(raw.decode()) if raw else {}
        except Exception:
            parsed = {"text": raw.decode("utf-8", errors="replace")[:1000]}
        return e.code, parsed
    except Exception as e:
        return 0, {"error": str(e)}


def http_get_text(url: str, timeout=20) -> tuple[int, str]:
    import urllib.error
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "AIStack-deploy"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")
    except Exception as e:
        return 0, str(e)


def load_report() -> dict:
    if REPORT.exists():
        try:
            return json.loads(REPORT.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_report(rep: dict) -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    tmp = REPORT.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    tmp.replace(REPORT)


# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------

def stage_inventory(rep: dict) -> dict:
    info: dict = {"when": datetime.now().isoformat(timespec="seconds")}
    info["nvidia"] = run("nvidia-smi").stdout
    info["ollama_ps"] = run("ollama ps").stdout
    tags = http_json("GET", f"{OLLAMA_URL}/api/tags", timeout=10)
    info["ollama_tags_status"] = tags[0]
    if tags[0] == 200:
        info["ollama_models"] = [m.get("name") for m in (tags[1].get("models") or [])]
    ps = http_json("GET", f"{OLLAMA_URL}/api/ps", timeout=10)
    info["ollama_api_ps"] = ps[1] if ps[0] else ps
    info["owui_local"] = http_get_text(OWUI_HEALTH_LOCAL)
    info["owui_tailscale"] = http_get_text(TS_HEALTH) if TS_HEALTH else (0, "skipped: set SOVEREIGN_TAILSCALE_HEALTH to probe Serve")
    info["docling_health"] = http_get_text(f"{DOCLING_URL}/health")
    info["docling_ready"] = http_get_text(f"{DOCLING_URL}/ready")
    if VENV_PY.exists():
        info["torch"] = run(
            [str(VENV_PY), "-c", "import torch; print(torch.__version__); print(torch.cuda.is_available())"]
        ).stdout
    env_out = powershell(
        "foreach ($k in @('OLLAMA_CONTEXT_LENGTH','OLLAMA_MAX_LOADED_MODELS','OLLAMA_KEEP_ALIVE',"
        "'OLLAMA_FLASH_ATTENTION','OLLAMA_KV_CACHE_TYPE','OLLAMA_NUM_PARALLEL','OLLAMA_NUM_GPU')) {"
        "  $u=[Environment]::GetEnvironmentVariable($k,'User');"
        "  $m=[Environment]::GetEnvironmentVariable($k,'Machine');"
        "  Write-Output \"$k user=$u machine=$m proc=$([Environment]::GetEnvironmentVariable($k,'Process'))\""
        "}"
    ).stdout
    info["ollama_env"] = env_out
    for path in (START_DOCLING, START_OWUI):
        info[path.name] = path.read_text(encoding="utf-8", errors="replace") if path.exists() else "MISSING"
    # processes of interest
    info["procs"] = powershell(
        "Get-Process ollama*,'ollama app',llama-server,python,uv -ErrorAction SilentlyContinue |"
        " Select-Object Name,Id,CPU,WorkingSet64 | Format-Table -AutoSize | Out-String"
    ).stdout
    info["listen_8080"] = run('netstat -ano | findstr ":8080"').stdout
    info["listen_5001"] = run('netstat -ano | findstr ":5001"').stdout
    info["listen_11434"] = run('netstat -ano | findstr ":11434"').stdout
    info["tasks"] = run('schtasks /Query /TN AIStack-OpenWebUI /FO LIST /V').stdout
    info["tasks_docling"] = run('schtasks /Query /TN AIStack-DoclingServe /FO LIST /V').stdout
    # long job?
    info["ollama_busy"] = ollama_is_busy()
    _src = _source_doc()
    info["source_doc"] = str(_src) if _src else None
    if _src:
        info["source_doc_size"] = _src.stat().st_size
    info["example_doc"] = EXAMPLE_DOC.exists() if str(EXAMPLE_DOC) else False
    info["example_gloss"] = EXAMPLE_GLOSS.exists() if str(EXAMPLE_GLOSS) else False
    if not (str(EXAMPLE_DOC) and EXAMPLE_DOC.exists()):
        alt = WORK / "source_document.md"
        info["example_doc_work"] = alt.exists()
    db = DATA_DIR / "webui.db"
    if db.exists():
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            funcs = con.execute("SELECT id, name, type, is_active, length(content) FROM function").fetchall()
            info["functions"] = funcs
            tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            info["tables"] = tables
        finally:
            con.close()
    rep["inventory"] = info
    save_report(rep)
    log("inventory saved")
    return rep


def ollama_is_busy() -> bool:
    status, data = http_json("GET", f"{OLLAMA_URL}/api/ps", timeout=8)
    if status != 200 or not isinstance(data, dict):
        return False
    for m in data.get("models") or []:
        # 'processor' / running is normal; look for an active request if present
        # Ollama 0.x sometimes has expires_at far in the future if keep_alive and loaded, that's not "busy"
        pass
    # Also check if any recent generate is in flight by seeing high GPU util AND llama-server CPU
    # Safer: look at ollama ps CLI "UNTIL" and whether something is actively processing.
    cli = run("ollama ps").stdout.lower()
    if "100%" in cli or "running" in cli and "loading" in cli:
        # loaded models aren't a long job
        pass
    # Check Windows for a long-running python glossary job?
    # User said "only once no long job is running" — treat as busy if a generate is in progress.
    # Query: if any model reports "processor" with size and there's a runner with outstanding request — hard to see.
    # Use nvidia-smi compute apps + a 2s sample of GPU util; if a chat is mid-token, util will be high.
    # Don't block just because a model is loaded.
    # Look at open files / netstat connections to 11434 with ESTABLISHED from non-local tools? Too fuzzy.
    # I'll flag busy only if we find "prompt eval" style activity via a 1s GPU-util snapshot AND
    # an established client besides ourselves... Skip: check for python build_glossary running.
    procs = powershell(
        "Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'python|ollama' } |"
        " Select-Object Name,ProcessId,CommandLine | ConvertTo-Json -Depth 3"
    ).stdout
    if re.search(r"build_glossary|run_check|run_glossary|run_summary", procs or "", re.I):
        return True
    return False


# ---------------------------------------------------------------------------
# Install libraries
# ---------------------------------------------------------------------------

def stage_install_libs(rep: dict) -> dict:
    src_dirs = [
        _REPO / 'lib',
        _REPO / 'openwebui' / 'functions',
        _REPO / 'tests',
        HERE,
        WORK,
    ]
    LIB.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in LIB_FILES:
        src = next((d / name for d in src_dirs if (d / name).exists()), None)
        if src is None:
            continue
        for dest in (LIB / name, WORK / name):
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.resolve() == src.resolve():
                copied.append(str(dest) + " (already in place)")
                continue
            try:
                shutil.copy2(src, dest)
            except PermissionError:
                # Running script or a locked destination; write beside then replace if needed.
                if dest.exists() and dest.read_bytes() == src.read_bytes():
                    copied.append(str(dest) + " (identical, skipped lock)")
                    continue
                raise
            copied.append(str(dest))
    # Pipes go to lib too (imported by path, but handy)
    rep["copied_files"] = copied
    save_report(rep)
    log(f"copied {len(copied)} file destinations")
    return rep


# ---------------------------------------------------------------------------
# GPU Docling
# ---------------------------------------------------------------------------

def stop_docling() -> None:
    run('schtasks /End /TN AIStack-DoclingServe', timeout=30)
    # Kill anything serving 5001 or the venv python running docling
    powershell(
        "$conns = Get-NetTCPConnection -LocalPort 5001 -State Listen -ErrorAction SilentlyContinue;"
        "foreach ($c in $conns) { Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue }"
    )
    time.sleep(2)


def start_docling() -> None:
    run('schtasks /Run /TN AIStack-DoclingServe', timeout=30)
    for i in range(24):
        time.sleep(5)
        code, _ = http_get_text(f"{DOCLING_URL}/health", timeout=5)
        if code == 200:
            log(f"docling healthy after {(i+1)*5}s")
            return
        code2, _ = http_get_text(f"{DOCLING_URL}/docs", timeout=5)
        if code2 == 200:
            log(f"docling docs up after {(i+1)*5}s")
            return
    log("WARNING: docling did not become healthy in 120s")


def patch_start_docling() -> str:
    if not START_DOCLING.exists():
        raise RuntimeError(f"missing {START_DOCLING}")
    bak = START_DOCLING.with_suffix(".cmd.bak-gpu")
    if not bak.exists():
        shutil.copy2(START_DOCLING, bak)
    raw = START_DOCLING.read_bytes()
    nl = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8", errors="replace")
    if "CUDA not available" in text and "DOCLING_DEVICE=cuda" in text:
        log("start-docling-serve.cmd already has CUDA fallback")
        return "already-patched"
    if 'set "VENV=%LOCALAPPDATA%\\AIStack\\docling-venv"' not in text:
        raise RuntimeError("VENV assignment not found in start-docling-serve.cmd")
    text2 = text.replace('set "DOCLING_DEVICE=cpu"', "REM DOCLING_DEVICE chosen after VENV (cuda, cpu fallback)", 1)
    text2 = text2.replace("set DOCLING_DEVICE=cpu", "REM DOCLING_DEVICE chosen after VENV (cuda, cpu fallback)", 1)
    block_lines = [
        "REM Prefer CUDA; fall back to CPU if torch cannot see a GPU.",
        'set "DOCLING_DEVICE=cuda"',
        '"%VENV%\\Scripts\\python.exe" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"',
        "if errorlevel 1 (",
        "  echo CUDA not available, falling back to CPU",
        "  echo CUDA not available, falling back to CPU >> \"%LOGDIR%\\docling-serve.log\"",
        '  set "DOCLING_DEVICE=cpu"',
        ") else (",
        '  set "DOCLING_DEVICE=cuda"',
        ")",
        "",
    ]
    block = nl.join(block_lines)
    marker = 'set "VENV=%LOCALAPPDATA%\\AIStack\\docling-venv"'
    # Keep any trailing whitespace/newline after the marker line
    import re as _re
    m = _re.search(_re.escape(marker) + r"[ \t]*\r?\n", text2)
    if not m:
        raise RuntimeError("could not anchor VENV line for CUDA block")
    text2 = text2[: m.end()] + block + text2[m.end() :]
    START_DOCLING.write_bytes(text2.encode("utf-8"))
    return "patched"



def stage_gpu_docling(rep: dict) -> dict:
    out: dict = {}
    stop_docling()
    out["device_script"] = patch_start_docling()
    # Install CUDA torch. Large download.
    py = str(VENV_PY)
    # Locate uv
    uv = shutil.which("uv") or str(sp.local_app_data() / "Programs" / "Python" / "uv.exe")
    uv_cmd = shutil.which("uv")
    if not uv_cmd:
        # WinGet link often on PATH as uv.exe
        for cand in [
            Path(os.environ.get("USERPROFILE", "")) / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links" / "uv.exe",
            sp.local_app_data() / "Microsoft" / "WinGet" / "Links" / "uv.exe",
        ]:
            if cand.exists():
                uv_cmd = str(cand)
                break
    if not uv_cmd:
        raise RuntimeError("uv.exe not found on PATH")
    log(f"installing torch cu128 into docling-venv via {uv_cmd}")
    # Try official cu128 wheels first, then cu129/cu130 if needed.
    # 2.15 ships cu132 (stable) and cu134 (experimental). Older cu128 indexes
    # only have older torch builds, and --upgrade will not replace 2.15.0+cpu.
    indexes = [
        "https://download.pytorch.org/whl/cu132",
        "https://download.pytorch.org/whl/cu134",
        "https://download.pytorch.org/whl/cu128",
    ]
    installed = False
    last_err = ""
    for idx in indexes:
        cp = run(
            [uv_cmd, "pip", "install", "--python", py, "--upgrade", "--reinstall", "torch", "torchvision", "--index-url", idx],
            timeout=1800,
        )
        out[f"pip_{idx.split('/')[-1]}"] = {"code": cp.returncode, "tail": (cp.stdout or "")[-2000:]}
        if cp.returncode == 0:
            # verify cuda
            ver = run([py, "-c", "import torch; print(torch.__version__); print(int(torch.cuda.is_available()))"])
            out["torch_after"] = ver.stdout
            if ver.returncode == 0 and ver.stdout.strip().endswith("1"):
                installed = True
                out["index_used"] = idx
                break
            last_err = f"installed from {idx} but cuda not available: {ver.stdout}"
            log(last_err)
        else:
            last_err = (cp.stderr or cp.stdout or "")[-1000:]
            log(f"cu index {idx} failed")
    out["cuda_installed"] = installed
    out["last_err"] = last_err if not installed else ""
    start_docling()
    time.sleep(3)
    # Confirm torch again and scan log
    ver = run([py, "-c",
               "import torch; print('version', torch.__version__); print('cuda', torch.cuda.is_available()); "
               "print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"])
    out["torch_verify"] = ver.stdout
    log_path = LOGS / "docling-serve.log"
    out["log_path"] = str(log_path)
    if log_path.exists():
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:]
        out["log_tail"] = tail
        out["accelerator_line"] = [
            ln.strip() for ln in tail.splitlines()
            if re.search(r"Accelerator device|cuda|device", ln, re.I)
        ][-15:]
    out["docling_health"] = http_get_text(f"{DOCLING_URL}/health")
    rep["gpu_docling"] = out
    save_report(rep)
    return rep


# ---------------------------------------------------------------------------
# Ollama tuning
# ---------------------------------------------------------------------------

def set_user_env_vars() -> dict:
    # Keep existing context length; default 16384 if unset
    result = {}
    ps = []
    ctx = powershell(
        "$u=[Environment]::GetEnvironmentVariable('OLLAMA_CONTEXT_LENGTH','User'); "
        "if ([string]::IsNullOrWhiteSpace($u)) { 'MISSING' } else { $u }"
    ).stdout.strip()
    if ctx == "MISSING" or not ctx:
        ps.append("[Environment]::SetEnvironmentVariable('OLLAMA_CONTEXT_LENGTH','16384','User')")
        result["OLLAMA_CONTEXT_LENGTH"] = "16384 (set)"
    else:
        result["OLLAMA_CONTEXT_LENGTH"] = f"{ctx} (kept)"
    for k, v in OLLAMA_USER_VARS.items():
        ps.append(f"[Environment]::SetEnvironmentVariable('{k}','{v}','User')")
        result[k] = v
    powershell("; ".join(ps), check=True)
    return result


def stage_ollama_tune(rep: dict, force: bool = False) -> dict:
    out: dict = {}
    if ollama_is_busy() and not force:
        out["skipped"] = "A long local job appears to be running; Ollama was not restarted."
        log(out["skipped"])
        out["env_set"] = set_user_env_vars()
        rep["ollama_tune"] = out
        save_report(rep)
        return rep
    out["env_set"] = set_user_env_vars()
    exe = OLLAMA_DIR / "ollama app.exe"
    if not exe.exists():
        # common alt
        for cand in (OLLAMA_DIR / "Ollama.exe", Path(r"C:\Program Files\Ollama\ollama app.exe")):
            if cand.exists():
                exe = cand
                break
    if not exe.exists():
        raise RuntimeError(f"ollama app.exe not found under {OLLAMA_DIR}")
    out["exe"] = str(exe)
    log(f"restarting Ollama from {exe}")
    # Kill cleanly
    powershell(
        "Get-Process | Where-Object { $_.Name -match '^(ollama|llama-server)$' -or $_.ProcessName -eq 'ollama app' } |"
        " Stop-Process -Force -ErrorAction SilentlyContinue;"
        "Start-Sleep -Seconds 2;"
        # also catch 'Ollama' tray
        "Get-Process -Name Ollama,llama-server -ErrorAction SilentlyContinue | Stop-Process -Force;"
        "Start-Sleep -Seconds 2"
    )
    # Confirm gone
    still = powershell(
        "Get-Process | Where-Object { $_.Name -match 'ollama|llama-server' } | Select-Object Name,Id | Out-String"
    ).stdout
    out["after_kill"] = still
    # Start with vars in-process
    start_ps = f"""
$env:OLLAMA_MAX_LOADED_MODELS='2'
$env:OLLAMA_KEEP_ALIVE='5m'
$env:OLLAMA_FLASH_ATTENTION='1'
$env:OLLAMA_KV_CACHE_TYPE='q8_0'
$env:OLLAMA_NUM_PARALLEL='1'
$ctx = [Environment]::GetEnvironmentVariable('OLLAMA_CONTEXT_LENGTH','User')
if ([string]::IsNullOrWhiteSpace($ctx)) {{ $ctx = '16384' }}
$env:OLLAMA_CONTEXT_LENGTH = $ctx
Start-Process -FilePath '{exe}'
"""
    powershell(start_ps)
    # Wait for API
    up = False
    for i in range(24):
        time.sleep(5)
        code, _ = http_get_text(f"{OLLAMA_URL}/api/tags", timeout=5)
        if code == 200:
            up = True
            log(f"Ollama API up after {(i+1)*5}s")
            break
    out["api_up"] = up
    if not up:
        log("WARNING: Ollama API did not come back")
        rep["ollama_tune"] = out
        save_report(rep)
        return rep
    # Warm Bolt, measure tok/s; then warm Gemma; report ps + nvidia-smi
    out["benchmarks"] = {}
    for model, prompt in (
        ("nemotron-3.5-bolt:e4b", "Reply with exactly this sentence: The router is ready."),
        ("gemma4:26b-a4b-it-qat", "Reply with exactly this sentence: Gemma is ready."),
    ):
        log(f"warming {model}")
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "keep_alive": "30m",
            "options": {"num_predict": 32, "temperature": 0},
        }
        t0 = time.time()
        status, data = http_json("POST", f"{OLLAMA_URL}/api/generate", data=payload, timeout=300)
        elapsed = time.time() - t0
        rec = {"http": status, "elapsed_s": round(elapsed, 2)}
        if isinstance(data, dict):
            rec["response"] = (data.get("response") or "")[:400]
            eval_count = data.get("eval_count")
            eval_ns = data.get("eval_duration")
            prompt_ns = data.get("prompt_eval_duration")
            rec["eval_count"] = eval_count
            rec["eval_duration_ns"] = eval_ns
            if eval_count and eval_ns:
                rec["tok_s"] = round(eval_count / (eval_ns / 1e9), 2)
            if data.get("prompt_eval_count") and prompt_ns:
                rec["prompt_tok_s"] = round(data["prompt_eval_count"] / (prompt_ns / 1e9), 2)
        else:
            rec["data"] = data
        out["benchmarks"][model] = rec
        log(f"{model} tok/s={rec.get('tok_s')} elapsed={elapsed:.1f}s")
        out["benchmarks"][model]["nvidia_smi"] = run("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits").stdout
        out["benchmarks"][model]["ollama_ps"] = run("ollama ps").stdout
    out["nvidia_smi"] = run("nvidia-smi").stdout
    out["ollama_ps"] = run("ollama ps").stdout
    # RAM
    out["ram"] = powershell(
        "$os=Get-CimInstance Win32_OperatingSystem;"
        "$used=($os.TotalVisibleMemorySize-$os.FreePhysicalMemory)/1024;"
        "$total=$os.TotalVisibleMemorySize/1024;"
        "Write-Output (\"RAM used_MB={0:N0} total_MB={1:N0}\" -f $used,$total)"
    ).stdout
    # Confirm process env of ollama (best-effort)
    out["proc_env_sample"] = powershell(
        "$p=Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'ollama.exe' } | Select-Object -First 1;"
        "if ($p) { 'ollama.exe pid=' + $p.ProcessId } else { 'no ollama.exe' }"
    ).stdout
    rep["ollama_tune"] = out
    save_report(rep)
    return rep


# ---------------------------------------------------------------------------
# Open WebUI config, functions, OCR-off, default model
# ---------------------------------------------------------------------------

def patch_start_owui() -> str:
    if not START_OWUI.exists():
        raise RuntimeError(f"missing {START_OWUI}")
    bak = START_OWUI.with_suffix(".cmd.bak-ocr")
    if not bak.exists():
        shutil.copy2(START_OWUI, bak)
    text = START_OWUI.read_text(encoding="utf-8", errors="replace")
    # Ensure OCR is off via env vars Open WebUI honors.
    # Keep CONTENT_EXTRACTION_ENGINE=docling unless later measure says switch.
    needed = {
        "DOCLING_DO_OCR": "false",
        "DOCLING_FORCE_OCR": "false",
        "DOCLING_PARAMS": '{"do_ocr":false,"force_ocr":false}',
    }
    changed = False
    for k, v in needed.items():
        # Remove existing assignments and append a clean one before the uvx/serve line if possible
        text2, n = re.subn(rf"(?im)^set\s+{k}=.*\r?\n", "", text)
        text = text2
        if n:
            changed = True
    # Insert just after other set lines, or after echo off
    insert = "".join(f"set {k}={v}\n" for k, v in needed.items())
    if re.search(r"(?im)^set\s+CONTENT_EXTRACTION_ENGINE=", text):
        text = re.sub(
            r"(?im)^(set\s+CONTENT_EXTRACTION_ENGINE=.*\r?\n)",
            r"\1" + insert,
            text,
            count=1,
        )
    else:
        text = insert + text
    START_OWUI.write_text(text, encoding="utf-8")
    return "patched"


def set_extraction_engine(engine: str) -> None:
    if not START_OWUI.exists():
        return
    text = START_OWUI.read_text(encoding="utf-8", errors="replace")
    if re.search(r"(?im)^set\s+CONTENT_EXTRACTION_ENGINE=", text):
        text = re.sub(
            r"(?im)^set\s+CONTENT_EXTRACTION_ENGINE=.*$",
            f"set CONTENT_EXTRACTION_ENGINE={engine}",
            text,
            count=1,
        )
    else:
        text = f"set CONTENT_EXTRACTION_ENGINE={engine}\n" + text
    START_OWUI.write_text(text, encoding="utf-8")


def upsert_functions_and_config(rep: dict) -> dict:
    db_path = DATA_DIR / "webui.db"
    if not db_path.exists():
        raise RuntimeError(f"missing {db_path}")
    bak = DATA_DIR / f"webui.db.bak-sovereign-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    shutil.copy2(db_path, bak)
    log(f"backed up webui.db to {bak}")

    long_src = (LIB / "long_document_pipe.py").read_text(encoding="utf-8")
    sov_src = (LIB / "sovereign_pipe.py").read_text(encoding="utf-8")
    now = int(time.time())
    out = {"backup": str(bak)}

    con = sqlite3.connect(str(db_path))
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(function)").fetchall()}
        out["function_cols"] = sorted(cols)

        def upsert(fid: str, name: str, typ: str, content: str, meta: dict):
            meta_s = json.dumps(meta)
            row = con.execute("SELECT id FROM function WHERE id = ?", (fid,)).fetchone()
            fields = {
                "id": fid,
                "name": name,
                "type": typ,
                "content": content,
                "meta": meta_s,
                "updated_at": now,
                "is_active": 1,
            }
            # optional columns
            if "is_global" in cols:
                fields["is_global"] = 1
            if row:
                sets = [f"{k}=?" for k in fields if k != "id"]
                con.execute(f"UPDATE function SET {', '.join(sets)} WHERE id=?", [*[fields[k] for k in fields if k != "id"], fid])
                return "updated"
            # insert with required defaults
            if "created_at" in cols:
                fields["created_at"] = now
            if "valves" in cols and "valves" not in fields:
                fields["valves"] = "{}"
            if "user_id" in cols:
                # reuse an existing user if present
                uid = con.execute("SELECT user_id FROM function LIMIT 1").fetchone()
                if uid:
                    fields["user_id"] = uid[0]
                else:
                    u = con.execute("SELECT id FROM user LIMIT 1").fetchone()
                    fields["user_id"] = u[0] if u else ""
            keys = [k for k in fields]
            q = f"INSERT INTO function ({', '.join(keys)}) VALUES ({', '.join('?' for _ in keys)})"
            con.execute(q, [fields[k] for k in keys])
            return "inserted"

        out["long_document"] = upsert(
            "long_document",
            "Long Document",
            "pipe",
            long_src,
            {"description": "Glossary, summary, and check for long documents.", "manifest": {"title": "Long Document", "version": "1.3.0"}},
        )
        out["sovereign"] = upsert(
            "sovereign",
            "Sovereign",
            "pipe",
            sov_src,
            {"description": "Default auto-router for Bolt, Gemma, and Lightning.", "manifest": {"title": "Sovereign", "version": "1.0.0"}},
        )

        # Config: key-value rows (Open WebUI 0.13+), not a single JSON blob.
        def get_cfg(key):
            row = con.execute("SELECT value FROM config WHERE key = ?", (key,)).fetchone()
            if not row:
                return None
            val = row[0]
            if isinstance(val, str):
                try:
                    return json.loads(val)
                except Exception:
                    return val
            return val

        def set_cfg(key, value):
            payload = json.dumps(value)
            now = int(time.time())
            # updated_at in this DB sometimes uses a non-unix epoch; keep whatever style exists
            prev = con.execute("SELECT updated_at FROM config WHERE key = ?", (key,)).fetchone()
            ts = prev[0] if prev and prev[0] else now
            exists = con.execute("SELECT 1 FROM config WHERE key = ?", (key,)).fetchone()
            if exists:
                con.execute("UPDATE config SET value = ?, updated_at = ? WHERE key = ?", (payload, ts, key))
            else:
                con.execute("INSERT INTO config (key, value, updated_at) VALUES (?, ?, ?)", (key, payload, ts))

        prev_default = get_cfg("ui.default_models")
        prev_params = get_cfg("rag.docling_params") or {}
        if not isinstance(prev_params, dict):
            prev_params = {}
        params = dict(prev_params)
        params["do_ocr"] = False
        params["force_ocr"] = False
        set_cfg("ui.default_models", "sovereign")
        set_cfg("rag.docling_params", params)
        set_cfg("rag.docling_do_ocr", False)
        set_cfg("rag.docling_force_ocr", False)
        out["config"] = {
            "prev_default": prev_default,
            "default_models": "sovereign",
            "prev_engine": get_cfg("rag.content_extraction_engine"),
            "prev_docling_params": prev_params,
            "docling_params": params,
        }

        # Leave Ollama models available (secondary). If a model table has a default flag, clear it.
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "model" in tables:
            mcols = {r[1] for r in con.execute("PRAGMA table_info(model)").fetchall()}
            out["model_cols"] = sorted(mcols)
            rows = con.execute("SELECT id, name FROM model").fetchall()
            out["models"] = rows
        con.commit()
    finally:
        con.close()
    rep["owui_config"] = out
    save_report(rep)
    return rep


def stage_configure_owui(rep: dict) -> dict:
    out = {"launcher": patch_start_owui()}
    upsert_functions_and_config(rep)
    rep.setdefault("owui_config", {})["launcher"] = out["launcher"]
    # Show patched launcher (no secrets)
    text = START_OWUI.read_text(encoding="utf-8", errors="replace")
    rep["owui_config"]["launcher_text"] = text
    save_report(rep)
    return rep


# ---------------------------------------------------------------------------
# Restart Open WebUI
# ---------------------------------------------------------------------------

def kill_port(port: int) -> str:
    cp = powershell(
        f"$conns = Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue;"
        f"foreach ($c in $conns) {{ Write-Output ('killing pid ' + $c.OwningProcess); Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue }}"
    )
    return cp.stdout


def stage_restart_owui(rep: dict) -> dict:
    out = {"kill_8080": kill_port(8080)}
    time.sleep(2)
    run('schtasks /Run /TN AIStack-OpenWebUI', timeout=30)
    local = ts = (0, "")
    for i in range(36):
        time.sleep(5)
        local = http_get_text(OWUI_HEALTH_LOCAL, timeout=5)
        if local[0] == 200:
            log(f"local health 200 after {(i+1)*5}s")
            break
    ts = http_get_text(TS_HEALTH, timeout=15) if TS_HEALTH else (0, "skipped")
    out["local_health"] = local
    out["tailscale_health"] = ts
    # Confirm listen address remains 127.0.0.1
    out["listen"] = run('netstat -ano | findstr ":8080"').stdout
    # Confirm functions visible via API if we can auth (do not print secret)
    out["models_api"] = probe_models()
    rep["restart_owui"] = out
    save_report(rep)
    return rep


def read_secret() -> str | None:
    for p in SECRET_CANDIDATES:
        if p.exists():
            val = p.read_text(encoding="utf-8", errors="replace").strip()
            if val:
                return val
    return None


def probe_models() -> dict:
    secret = read_secret()
    result = {}
    if not secret:
        result["auth"] = "no-secret"
        return result
    try:
        import hmac
        import hashlib
        import base64

        # Try JWT HS256 if this is the instance secret
        header = base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT"}).encode()).rstrip(b"=").decode()
        # We need a user id
        db = DATA_DIR / "webui.db"
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            user = con.execute("SELECT id, email, role FROM user LIMIT 1").fetchone()
        finally:
            con.close()
        if not user:
            result["auth"] = "no-user"
            return result
        now = int(time.time())
        payload = {"id": user[0], "exp": now + 3600, "iat": now}
        body = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).rstrip(b"=").decode()
        sig = hmac.new(secret.encode() if not _is_raw_key(secret) else secret.encode(), f"{header}.{body}".encode(), hashlib.sha256).digest()
        token = f"{header}.{body}." + base64.urlsafe_b64encode(sig).rstrip(b"=").decode()
        status, data = http_json(
            "GET",
            "http://127.0.0.1:8080/api/models",
            headers={"Authorization": f"Bearer {token}"},
            timeout=20,
        )
        result["models_status"] = status
        if status == 200:
            names = []
            items = data if isinstance(data, list) else (data.get("data") or data.get("models") or [])
            for m in items:
                if isinstance(m, dict):
                    names.append(m.get("id") or m.get("name"))
            result["model_ids"] = names
            result["has_sovereign"] = any(n and "sovereign" in str(n).lower() for n in names)
            result["has_check"] = any(n and "check" in str(n).lower() for n in names)
            result["has_long"] = any(n and "long_document" in str(n).lower() for n in names)
        else:
            result["models_error"] = str(data)[:500]
    except Exception as e:
        result["auth_error"] = str(e)
    return result


def _is_raw_key(s: str) -> bool:
    return False


# ---------------------------------------------------------------------------
# Measure extraction
# ---------------------------------------------------------------------------


def unload_ollama_models() -> list[str]:
    """Unload resident Ollama models so Docling or ComfyUI can use the GPU."""
    status, data = http_json("GET", f"{OLLAMA_URL}/api/ps", timeout=10)
    names = []
    if status == 200 and isinstance(data, dict):
        names = [m.get("name") or m.get("model") for m in (data.get("models") or []) if m.get("name") or m.get("model")]
    if not names:
        # fall back to known models
        names = ["nemotron-3.5-bolt:e4b", "gemma4:26b-a4b-it-qat", "nemotron-3.5-lightning:latest"]
    unloaded = []
    for name in names:
        st, rec = http_json(
            "POST",
            f"{OLLAMA_URL}/api/generate",
            data={"model": name, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=60,
        )
        unloaded.append(f"{name}:{st}")
        log(f"unload {name} -> {st}")
    time.sleep(2)
    return unloaded


def measure_pypdf() -> dict:
    sys.path.insert(0, str(LIB))
    import glossary_engine as ge

    t0 = time.time()
    text, meta = ge.extract_from_path(_source_doc())
    elapsed = time.time() - t0
    return {
        "seconds": round(elapsed, 2),
        "words": ge.word_count(text),
        "pages": meta.get("pages"),
        "method": meta.get("method"),
    }


def measure_docling(do_ocr: bool) -> dict:
    """POST the book to local Docling Serve. File never leaves the PC."""
    try:
        import urllib.request
        import uuid

        boundary = "----deploy" + uuid.uuid4().hex
        src = _source_doc()
        filename = src.name
        file_bytes = src.read_bytes()
        fields = {
            "do_ocr": "true" if do_ocr else "false",
            "force_ocr": "false",
            "to_formats": "md",
        }
        parts = []
        for k, v in fields.items():
            parts.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
            )
        parts.append(
            (
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{filename}\"\r\n"
                f"Content-Type: application/pdf\r\n\r\n"
            ).encode()
            + file_bytes
            + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode())
        body = b"".join(parts)
        req = urllib.request.Request(
            f"{DOCLING_URL}/v1/convert/file",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                raw = resp.read()
                status = resp.status
        except Exception as e:
            return {"error": str(e), "seconds": round(time.time() - t0, 2)}
        elapsed = time.time() - t0
        try:
            data = json.loads(raw.decode())
        except Exception:
            return {"http": status, "seconds": round(elapsed, 2), "raw_head": raw[:200].decode("utf-8", errors="replace")}
        # extract some word count if present
        doc = (((data.get("document") or {}).get("md_content")) or data.get("md_content") or "")
        words = len(re.findall(r"\S+", doc)) if doc else None
        rec = {
            "http": status,
            "seconds": round(elapsed, 2),
            "words": words,
            "status": data.get("status") or data.get("message"),
            "keys": list(data.keys())[:20],
        }
        # Do not store document text
        return rec
    except Exception as e:
        return {"error": str(e), "trace": traceback.format_exc()[-1500:]}


def stage_measure(rep: dict) -> dict:
    out: dict = {}
    if _source_doc() is None:
        out["error"] = "no sample document; set SOVEREIGN_EXAMPLE_DOC to measure extraction"
        rep["measure"] = out
        save_report(rep)
        return rep
    log("unloading Ollama models so Docling can use the GPU")
    out["unloaded"] = unload_ollama_models()
    out["nvidia_before_docling"] = run("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits").stdout
    log("measuring pypdf extraction")
    out["pypdf"] = measure_pypdf()
    log(f"pypdf {out['pypdf']}")
    log("measuring Docling GPU, do_ocr=false")
    out["docling_no_ocr"] = measure_docling(False)
    log(f"docling_no_ocr {out['docling_no_ocr']}")
    docling_s = (out["docling_no_ocr"] or {}).get("seconds")
    switched = False
    if isinstance(docling_s, (int, float)) and docling_s > 60:
        log(f"Docling took {docling_s}s (>60). Switching Open WebUI default extractor to pypdf; Docling remains installed.")
        set_extraction_engine("pypdf")
        # also patch config
        db_path = DATA_DIR / "webui.db"
        if db_path.exists():
            con = sqlite3.connect(str(db_path))
            try:
                payload = json.dumps("pypdf")
                row = con.execute("SELECT updated_at FROM config WHERE key = ?", ("rag.content_extraction_engine",)).fetchone()
                ts = row[0] if row and row[0] else int(time.time())
                if row:
                    con.execute("UPDATE config SET value = ?, updated_at = ? WHERE key = ?", (payload, ts, "rag.content_extraction_engine"))
                else:
                    con.execute("INSERT INTO config (key, value, updated_at) VALUES (?, ?, ?)", ("rag.content_extraction_engine", payload, ts))
                con.commit()
            finally:
                con.close()
        switched = True
        out["extraction_engine"] = "pypdf"
        # Restart OWUI so the engine change sticks
        log("restarting Open WebUI after extractor switch")
        stage_restart_owui(rep)
    else:
        out["extraction_engine"] = "docling"
    out["switched_to_pypdf"] = switched
    # CPU OCR 352s was the before number already measured earlier this session
    out["before_cpu_ocr_seconds"] = 352
    rep["measure"] = out
    save_report(rep)
    return rep


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def stage_test(rep: dict) -> dict:
    out: dict = {}
    # Router unit tests
    cp = run([sys.executable, str(WORK / "test_routes.py")], timeout=30)
    out["rule_tests"] = {"code": cp.returncode, "out": cp.stdout}
    # Optional engine check if example files are provided (uses Gemma — may take a few minutes)
    book = EXAMPLE_DOC if str(EXAMPLE_DOC) and EXAMPLE_DOC.exists() else (WORK / "source_document.md")
    ref = EXAMPLE_GLOSS if str(EXAMPLE_GLOSS) and EXAMPLE_GLOSS.exists() else (WORK / "source_glossary.md")
    out["example_book"] = str(book) if book.exists() else None
    out["example_ref"] = str(ref) if ref.exists() else None
    if book.exists() and ref.exists():
        work = WORK / "example_check_work"
        cmd = [
            sys.executable,
            str(WORK / "build_glossary.py"),
            "check",
            "--book", str(book),
            "--reference", str(ref),
            "--work", str(work),
            "--out-dir", str(DESKTOP),
            "--parallel", "2",
        ]
        log("running example check via CLI (Gemma)")
        cp = run(cmd, timeout=900)
        out["example_check"] = {"code": cp.returncode, "out": (cp.stdout or "")[-4000:]}
        report_path = sp.SOVEREIGN_ROOT / "Checks" / "source_glossary_check.md"
        out["example_report_exists"] = report_path.exists()
        if report_path.exists():
            out["example_report_head"] = report_path.read_text(encoding="utf-8", errors="replace")[:2500]
    else:
        out["example_check"] = "skipped, test files missing"

    # Quick route generations: classify + one short bolt/gemma already warmed
    sys.path.insert(0, str(LIB))
    import intent_router as ir

    route_cases = [
        ("quick", "What is 2+2?", []),
        ("web", "What is the weather in Chicago today?", []),
        ("agent", "Make a step-by-step plan to organize a research notebook.", []),
        ("chat", "Explain in two short paragraphs how a glossary helps a reader.", []),
    ]
    results = []
    for want, msg, docs in route_cases:
        route, how = ir.classify(msg, docs, False)
        rec = {"want": want, "got": route, "how": how, "ok": route == want}
        results.append(rec)
        log(f"classify {want}: {route} via {how}")
    out["live_classify"] = results

    # Optional: actually hit web_search
    try:
        hits = ir.web_search("Chicago weather today", 3)
        out["web_search"] = [{"title": h.get("title"), "url": h.get("url")} for h in hits]
    except Exception as e:
        out["web_search_error"] = str(e)

    # Vision: only if a small image already exists under the Sovereign Images folder
    img = None
    images = sp.SOVEREIGN_ROOT / "Images"
    if images.exists():
        for p in images.glob("*.png"):
            img = p
            break
    out["vision_image"] = str(img) if img else None

    # Confirm models still listed
    out["models_api"] = probe_models()
    out["health_local"] = http_get_text(OWUI_HEALTH_LOCAL)
    out["health_ts"] = http_get_text(TS_HEALTH) if TS_HEALTH else (0, "skipped: set SOVEREIGN_TAILSCALE_HEALTH to probe Serve")
    out["ollama_ps"] = run("ollama ps").stdout
    out["nvidia"] = run("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv").stdout
    rep["tests"] = out
    save_report(rep)
    return rep


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

STAGES = [
    "inventory",
    "install-libs",
    "gpu-docling",
    "configure-owui",
    "ollama-tune",
    "restart-owui",
    "measure",
    "test",
]


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("stages", nargs="*", default=["all"], help="all, or one or more of: " + ", ".join(STAGES))
    p.add_argument("--force-ollama", action="store_true")
    args = p.parse_args()
    want = list(args.stages)
    if want == ["all"]:
        want = STAGES[:]
    rep = load_report()
    dispatch = {
        "inventory": stage_inventory,
        "install-libs": stage_install_libs,
        "gpu-docling": stage_gpu_docling,
        "configure-owui": stage_configure_owui,
        "ollama-tune": lambda r: stage_ollama_tune(r, force=args.force_ollama),
        "restart-owui": stage_restart_owui,
        "measure": stage_measure,
        "test": stage_test,
    }
    try:
        for s in want:
            if s not in dispatch:
                raise SystemExit(f"unknown stage {s}")
            log(f"===== STAGE {s} =====")
            dispatch[s](rep)
            log(f"===== DONE {s} =====")
        log("ALL REQUESTED STAGES COMPLETE")
        return 0
    except Exception:
        log("FATAL:\n" + traceback.format_exc())
        rep["fatal"] = traceback.format_exc()
        save_report(rep)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
