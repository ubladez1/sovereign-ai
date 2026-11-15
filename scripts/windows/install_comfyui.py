#!/usr/bin/env python3
"""Install ComfyUI + FLUX.1 schnell (fp8) under AIStack, bind 127.0.0.1:8188, logon task."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sovereign_paths as sp

AISTACK = sp.AISTACK_DIR
COMFY = AISTACK / "ComfyUI"
LOGS = AISTACK / "logs"
WORK = sp.SOVEREIGN_ROOT / "_work"
LIB = sp.DEFAULT_DATA_DIR / "lib"
CKPT_DIR = COMFY / "models" / "checkpoints"
CKPT = CKPT_DIR / "flux1-schnell-fp8.safetensors"
VENV_PY = COMFY / ".venv" / "Scripts" / "python.exe"
REPORT = WORK / "comfy_install.json"

# Official Comfy-Org repack of Black Forest Labs FLUX.1 schnell (Apache 2.0). Not a Chinese model.
CKPT_URLS = [
    "https://huggingface.co/Comfy-Org/flux1-schnell/resolve/main/flux1-schnell-fp8.safetensors",
    "https://huggingface.co/Comfy-Org/Flux-1-Schnell/resolve/main/flux1-schnell-fp8.safetensors",
]


def log(msg: str) -> None:
    print(f"{datetime.now().strftime('%H:%M:%S')}  {msg}", flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / "comfy-install.log").open("a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat(timespec='seconds')}  {msg}\n")


def run(cmd, timeout=120, check=False, cwd=None, env=None):
    shown = cmd if isinstance(cmd, str) else " ".join(str(c) for c in cmd)
    log(f"$ {shown}")
    cp = subprocess.run(
        cmd,
        shell=isinstance(cmd, str),
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=cwd,
        env=env,
        encoding="utf-8",
        errors="replace",
    )
    if cp.stdout:
        log(cp.stdout.rstrip()[-4000:])
    if cp.returncode and cp.stderr:
        log(cp.stderr.rstrip()[-2000:])
    if check and cp.returncode:
        raise RuntimeError(f"failed ({cp.returncode}): {shown}")
    return cp


def which_uv() -> str:
    p = shutil.which("uv")
    if p:
        return p
    for c in [
        sp.local_app_data() / "Microsoft" / "WinGet" / "Links" / "uv.exe",
        sp.user_home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Links" / "uv.exe",
    ]:
        if c.exists():
            return str(c)
    raise RuntimeError("uv.exe not found")


def clone_comfy():
    if (COMFY / "main.py").exists():
        log("ComfyUI already cloned")
        return
    COMFY.parent.mkdir(parents=True, exist_ok=True)
    git = shutil.which("git")
    if git:
        run([git, "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(COMFY)], timeout=300, check=True)
        return
    # Zip fallback
    url = "https://github.com/comfyanonymous/ComfyUI/archive/refs/heads/master.zip"
    zpath = AISTACK / "ComfyUI-src.zip"
    log("git not found, downloading zip")
    urllib.request.urlretrieve(url, zpath)
    shutil.unpack_archive(zpath, AISTACK)
    # unpacked folder ComfyUI-master
    src = AISTACK / "ComfyUI-master"
    if not src.exists():
        matches = list(AISTACK.glob("ComfyUI-*"))
        src = matches[0] if matches else None
    if not src or not src.exists():
        raise RuntimeError("Could not unpack ComfyUI zip")
    if COMFY.exists():
        shutil.rmtree(COMFY)
    src.rename(COMFY)


def setup_venv():
    uv = which_uv()
    if not VENV_PY.exists():
        run([uv, "venv", "--python", "3.11", str(COMFY / ".venv")], timeout=180, check=True)
    py = str(VENV_PY)
    log("installing torch cu132 into ComfyUI venv")
    run(
        [uv, "pip", "install", "--python", py, "--upgrade", "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu132"],
        timeout=1800,
        check=True,
    )
    req = COMFY / "requirements.txt"
    if req.exists():
        keep = []
        for line in req.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            name = s.split("==")[0].split(">=")[0].split("[")[0].strip().lower()
            if name in {"torch", "torchvision", "torchaudio"}:
                continue
            keep.append(s)
        tmp = COMFY / "requirements-notorch.txt"
        tmp.write_text("\n".join(keep) + "\n", encoding="utf-8")
        run([uv, "pip", "install", "--python", py, "-r", str(tmp)], timeout=900, check=True)
    # verify cuda
    cp = run([py, "-c", "import torch; print(torch.__version__); print(int(torch.cuda.is_available())); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"], timeout=60)
    if cp.returncode or "NVIDIA" not in (cp.stdout or ""):
        raise RuntimeError(f"ComfyUI torch is not CUDA-ready: {cp.stdout}")
    log("torch cuda ok: " + (cp.stdout or "").strip())


def download_ckpt():
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if CKPT.exists() and CKPT.stat().st_size > 1_000_000_000:
        log(f"checkpoint already present ({CKPT.stat().st_size} bytes)")
        return
    # pick a URL that exists
    url = None
    for u in CKPT_URLS:
        try:
            req = urllib.request.Request(u, method="HEAD", headers={"User-Agent": "AIStack"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                length = resp.headers.get("Content-Length")
                log(f"HEAD {u} -> {resp.status} length={length}")
                if resp.status in (200, 302) or resp.status < 400:
                    url = u
                    break
        except Exception as e:
            log(f"HEAD {u} failed: {e}")
            # some HF endpoints reject HEAD; try anyway
            url = url or u
    if not url:
        raise RuntimeError("No FLUX schnell fp8 URL responded")
    tmp = CKPT.with_suffix(".safetensors.partial")
    log(f"downloading {url} -> {tmp}")
    # curl resume is more reliable for multi-GB
    curl = shutil.which("curl") or r"C:\Windows\System32\curl.exe"
    cp = run(
        [curl, "-L", "--fail", "--retry", "5", "--retry-all-errors", "-C", "-", "-o", str(tmp), url],
        timeout=7200,
    )
    if cp.returncode:
        raise RuntimeError("checkpoint download failed")
    if tmp.stat().st_size < 1_000_000_000:
        raise RuntimeError(f"downloaded file too small: {tmp.stat().st_size}")
    tmp.replace(CKPT)
    log(f"checkpoint ready: {CKPT} ({CKPT.stat().st_size} bytes)")


def write_launchers():
    LOGS.mkdir(parents=True, exist_ok=True)
    cmd = AISTACK / "start-comfyui.cmd"
    cmd.write_text(
        "\r\n".join(
            [
                "@echo off",
                "setlocal EnableExtensions",
                "title ComfyUI",
                "chcp 65001 >nul",
                "set PYTHONUTF8=1",
                "set PYTHONIOENCODING=utf-8",
                r'set "COMFY=%LOCALAPPDATA%\AIStack\ComfyUI"',
                r'set "LOGDIR=%LOCALAPPDATA%\AIStack\logs"',
                'if not exist "%LOGDIR%" mkdir "%LOGDIR%"',
                "cd /d \"%COMFY%\"",
                "echo [%DATE% %TIME%] Starting ComfyUI >> \"%LOGDIR%\\comfyui.log\"",
                '"%COMFY%\\.venv\\Scripts\\python.exe" main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch --preview-method auto >> "%LOGDIR%\\comfyui.log" 2>&1',
                "echo [%DATE% %TIME%] ComfyUI exited with code %ERRORLEVEL% >> \"%LOGDIR%\\comfyui.log\"",
                "",
            ]
        ),
        encoding="utf-8",
    )
    vbs = AISTACK / "start-comfyui-hidden.vbs"
    ps = f"""
$tn = 'AIStack-ComfyUI'
Unregister-ScheduledTask -TaskName $tn -Confirm:$false -ErrorAction SilentlyContinue
$action = New-ScheduledTaskAction -Execute 'wscript.exe' -Argument '"{vbs}"' -WorkingDirectory '{AISTACK}'
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$trigger.Delay = 'PT40S'
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $tn -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Description 'Start AIStack-ComfyUI at logon (AI stack)' | Out-Null
"""
    cp = run(["powershell", "-NoProfile", "-Command", ps], timeout=30)
    if cp.returncode:
        tr = f'wscript.exe "{vbs}"'
        cp = run(
            ["schtasks", "/Create", "/TN", "AIStack-ComfyUI", "/TR", tr, "/SC", "ONLOGON", "/DELAY", "0000:40", "/F"],
            timeout=30,
        )
        if cp.returncode:
            raise RuntimeError("could not register AIStack-ComfyUI scheduled task")
    log("scheduled task AIStack-ComfyUI registered")



def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    try:
        clone_comfy()
        setup_venv()
        download_ckpt()
        write_launchers()
        register_task()
        REPORT.write_text(json.dumps({"ok": True, "ckpt": str(CKPT), "size": CKPT.stat().st_size if CKPT.exists() else 0}, indent=2), encoding="utf-8")
        log("INSTALL COMPLETE (server not started yet)")
        return 0
    except Exception:
        import traceback
        log("FATAL:\n" + traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
