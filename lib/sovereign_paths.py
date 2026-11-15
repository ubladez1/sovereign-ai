"""Output layout for Sovereign. All generated files live under Documents\\Sovereign AI.

Override locations with environment variables when needed:

- SOVEREIGN_ROOT — default: %USERPROFILE%\\Documents\\Sovereign AI
- DATA_DIR or OPEN_WEBUI_DATA_DIR — default: %USERPROFILE%\\open-webui-data
- AISTACK_DIR — default: %LOCALAPPDATA%\\AIStack
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Iterable


def user_home() -> Path:
    return Path(os.environ.get("USERPROFILE") or os.environ.get("HOME") or Path.home())


def local_app_data() -> Path:
    return Path(os.environ.get("LOCALAPPDATA") or (user_home() / "AppData" / "Local"))


SOVEREIGN_ROOT = Path(os.environ.get("SOVEREIGN_ROOT") or (user_home() / "Documents" / "Sovereign AI"))
DEFAULT_DATA_DIR = Path(
    os.environ.get("DATA_DIR")
    or os.environ.get("OPEN_WEBUI_DATA_DIR")
    or (user_home() / "open-webui-data")
)
AISTACK_DIR = Path(os.environ.get("AISTACK_DIR") or (local_app_data() / "AIStack"))
SUBDIRS = ("Glossaries", "Summaries", "Checks", "Images", "_work")
LIB_CANDIDATES = [
    DEFAULT_DATA_DIR / "lib",
    SOVEREIGN_ROOT / "_work",
]


def ensure_root(root: Path | str | None = None) -> Path:
    base = Path(root) if root else SOVEREIGN_ROOT
    for name in SUBDIRS:
        (base / name).mkdir(parents=True, exist_ok=True)
    return base


def job_work(root: Path | str | None, stem: str, job: str) -> Path:
    base = ensure_root(root)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or "document"
    path = base / "_work" / f"{safe}_{job}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def versioned_path(folder: Path, stem: str, suffix: str) -> Path:
    """Never overwrite an existing file. First use is stem+suffix; later ones get _v2, _v3, ..."""
    folder.mkdir(parents=True, exist_ok=True)
    suffix = suffix if suffix.startswith(".") or suffix == "" else f".{suffix}"
    first = folder / f"{stem}{suffix}"
    if not first.exists():
        return first
    n = 2
    while True:
        cand = folder / f"{stem}_v{n}{suffix}"
        if not cand.exists():
            return cand
        n += 1


def kind_dir(root: Path | str | None, kind: str) -> Path:
    base = ensure_root(root)
    mapping = {
        "glossary": "Glossaries",
        "glossaries": "Glossaries",
        "summary": "Summaries",
        "summaries": "Summaries",
        "check": "Checks",
        "checks": "Checks",
        "changelog": "Glossaries",
        "image": "Images",
        "images": "Images",
        "work": "_work",
    }
    name = mapping.get((kind or "").lower(), "Summaries")
    path = base / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def resolve_under(root: Path, user_path: str) -> Path:
    raw = (user_path or "").strip()
    if not raw:
        raise ValueError("No path was given.")
    p = Path(raw)
    if not p.is_absolute():
        p = root / raw
    p = p.resolve()
    if not is_within(p, root):
        raise PermissionError(
            f"Refusing path outside {root}: {user_path}"
        )
    return p


def allowed_read_roots(upload_paths: Iterable[Path] | None = None) -> list[Path]:
    roots = [ensure_root()]
    for p in upload_paths or []:
        try:
            roots.append(Path(p).resolve())
        except OSError:
            continue
    return roots


def is_allowed_read(path: Path, upload_paths: Iterable[Path] | None = None) -> bool:
    resolved = path.resolve()
    for root in allowed_read_roots(upload_paths):
        if root.is_file():
            if resolved == root:
                return True
            continue
        if is_within(resolved, root):
            return True
    return False
