"""Sandboxed "run Python on this file" for the Sovereign agent (phase 5).

What it does: copies one .py file (and optional input files) from the Sovereign AI
folder into a fresh ``Scratch\\run_<time>_<name>\\`` folder and runs it there with
the configured Python. No shell is ever used.

Limits:
- The agent must get the user's approval for every run (``run_python`` is gated),
  and unattended runs are always refused.
- ``python -I -B``: isolated mode (ignores PYTHON* env vars and user site-packages),
  no bytecode files.
- Minimal environment: no tokens or API keys are passed through.
- Wall-clock timeout (default 60 s, max from config); the process is killed after.
- An audit hook installed before the script starts blocks starting processes,
  network sockets, ctypes/winreg/_winapi (raw Windows file and process handles),
  and file writes, deletes or renames outside the
  run folder, and file reads outside the run folder and the Python installation.
  This is defense in depth for code the user already approved, not a VM.
- Output is capped.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import sovereign_paths as paths

MAX_OUTPUT_CHARS = 8000
MAX_INPUT_BYTES = 50_000_000
MAX_INPUT_FILES = 10

BOOTSTRAP = r'''
import os, sys, runpy
_RUN = os.path.realpath(os.getcwd())
_READ = [_RUN] + sorted({os.path.realpath(p) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, os.path.dirname(os.__file__)) if p})
_READ += [os.path.realpath(p) for p in sys.path if p and os.path.isdir(p)]
_BLOCK = ("subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "os.forkpty",
          "os.startfile", "os.kill", "os.killpg", "pty.spawn", "socket.connect", "socket.bind", "socket.sendto",
          "socket.getaddrinfo", "socket.gethostbyname", "ctypes.", "winreg.", "_winapi.",
          "webbrowser.open", "urllib.Request", "http.client.connect", "ftplib.", "smtplib.", "imaplib.", "poplib.",
          "telnetlib.", "msvcrt.", "os.add_dll_directory", "sys.addaudithook",
          "sys.remote_exec", "os.setuid")
_PATH_EVENTS = {"os.remove": (0,), "os.rmdir": (0,), "os.rename": (0, 1), "os.replace": (0, 1), "os.mkdir": (0,),
                "os.link": (0, 1), "os.symlink": (0, 1), "os.chmod": (0,), "os.chown": (0,), "os.truncate": (0,),
                "os.utime": (0,), "shutil.rmtree": (0,), "shutil.move": (0, 1), "shutil.copyfile": (1,),
                "shutil.copytree": (1,), "os.chdir": (0,)}
_LIST_EVENTS = {"os.listdir", "os.scandir", "glob.glob"}
_W = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC

def _real(p):
    if isinstance(p, int):
        return None
    try:
        return os.path.realpath(os.fsdecode(os.fspath(p)))
    except Exception:
        return "<?>"

def _under(p, roots):
    p = os.path.normcase(p)
    for r in roots:
        r = os.path.normcase(r)
        if p == r or p.startswith(r.rstrip(os.sep) + os.sep):
            return True
    return False

def _hook(event, args):
    if event.startswith(_BLOCK):
        raise PermissionError("Blocked by the Sovereign sandbox: " + event)
    if event == "open":
        path = _real(args[0])
        if path is None:
            return
        mode, flags = (args[1] if len(args) > 1 else "r"), (args[2] if len(args) > 2 else 0)
        write = bool((flags or 0) & _W) if isinstance(flags, int) and flags else any(c in str(mode or "") for c in "wax+")
        if write and not _under(path, [_RUN]):
            raise PermissionError("Blocked by the Sovereign sandbox: writing outside the run folder")
        if not write and not _under(path, _READ):
            raise PermissionError("Blocked by the Sovereign sandbox: reading outside the run folder")
        return
    if event in _PATH_EVENTS:
        for i in _PATH_EVENTS[event]:
            if i < len(args):
                path = _real(args[i])
                if path is not None and not _under(path, [_RUN]):
                    raise PermissionError("Blocked by the Sovereign sandbox: " + event + " outside the run folder")
        return
    if event in _LIST_EVENTS and args:
        path = _real(args[0] if args[0] is not None else ".")
        if path is not None and not _under(path, _READ):
            raise PermissionError("Blocked by the Sovereign sandbox: listing outside the run folder")

_script = sys.argv[1]
sys.argv = [_script] + sys.argv[2:]
sys.addaudithook(_hook)
runpy.run_path(_script, run_name="__main__")
'''


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")[:60] or "script"


def _minimal_env(run_dir: Path) -> dict[str, str]:
    env = {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "TEMP": str(run_dir),
        "TMP": str(run_dir),
        "TMPDIR": str(run_dir),
        "HOME": str(run_dir),
        "USERPROFILE": str(run_dir),
        "PATH": os.path.dirname(sys.executable),
    }
    for key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "LANG"):
        if os.environ.get(key):
            env[key] = os.environ[key]
    return env


def prepare(root: Path, script_path: str, input_files: list[str] | None = None) -> tuple[Path, Path, list[str]]:
    root = paths.ensure_bot_dirs(root)
    script = paths.resolve_under(root, script_path)
    if script.suffix.lower() != ".py":
        raise PermissionError("Only .py files can be run.")
    if not script.is_file():
        raise FileNotFoundError(f"No such script: {script_path}")
    inputs = []
    for item in (input_files or [])[:MAX_INPUT_FILES + 1]:
        p = paths.resolve_under(root, str(item))
        if not p.is_file():
            raise FileNotFoundError(f"No such input file: {item}")
        if p.stat().st_size > MAX_INPUT_BYTES:
            raise PermissionError(f"Input file is too large (over {MAX_INPUT_BYTES // 1_000_000} MB): {item}")
        inputs.append(p)
    if len(inputs) > MAX_INPUT_FILES:
        raise PermissionError(f"At most {MAX_INPUT_FILES} input files.")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = paths.versioned_path(root / "Scratch", f"run_{stamp}_{_safe_name(script.stem)}", "")
    run_dir.mkdir(parents=True)
    target = run_dir / script.name
    shutil.copy2(script, target)
    copied = []
    for p in inputs:
        dest = run_dir / p.name
        if dest.exists():
            dest = run_dir / f"{p.stem}_{len(copied)}{p.suffix}"
        shutil.copy2(p, dest)
        copied.append(dest.name)
    return run_dir, target, copied


def run(root: Path, script_path: str, input_files: list[str] | None = None, args: list[str] | None = None,
        timeout_s: int = 60, max_timeout_s: int = 300, python: str | None = None) -> dict[str, Any]:
    timeout = max(1, min(int(timeout_s or 60), int(max_timeout_s or 300)))
    run_dir, target, copied = prepare(root, script_path, input_files)
    boot = run_dir / "_sovereign_sandbox.py"
    boot.write_text(BOOTSTRAP, encoding="utf-8")
    before = {p.name for p in run_dir.iterdir()}
    exe = python or sys.executable
    clean_args = [str(a)[:200] for a in (args or [])[:20]]
    cmd = [exe, "-I", "-B", str(boot), target.name, *clean_args]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    start = time.time()
    timed_out = False
    try:
        proc = subprocess.run(cmd, cwd=run_dir, env=_minimal_env(run_dir), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout, shell=False,
                              stdin=subprocess.DEVNULL, creationflags=flags)
        code, out, err = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as e:
        timed_out = True
        code = None
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
    try:
        boot.unlink()
    except OSError:
        pass
    new_files = sorted(p.name for p in run_dir.iterdir() if p.name not in before and p.name != boot.name)
    return {
        "run_dir": str(run_dir),
        "exit_code": code,
        "timed_out": timed_out,
        "seconds": round(time.time() - start, 2),
        "stdout": out[-MAX_OUTPUT_CHARS:],
        "stderr": err[-MAX_OUTPUT_CHARS // 2:],
        "inputs": copied,
        "new_files": new_files,
    }


def format_result(res: dict[str, Any]) -> str:
    head = f"Ran in {res['run_dir']} ({res['seconds']}s). "
    head += "Timed out and was stopped." if res["timed_out"] else f"Exit code {res['exit_code']}."
    parts = [head]
    if res["new_files"]:
        parts.append("New files: " + ", ".join(res["new_files"]))
    parts.append("stdout:\n" + (res["stdout"] or "(empty)"))
    if res["stderr"]:
        parts.append("stderr:\n" + res["stderr"])
    return "\n\n".join(parts)
