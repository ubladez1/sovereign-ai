"""Settings and secrets for Sovereign AI Bot Mode, an optional add-on (docs/BOT.md).

Settings: ``Documents\\Sovereign AI\\config\\sai_bot.json`` (or ``SAI_CONFIG``).
The agent's own file tools cannot read or write ``config\\``.

Secrets are never stored in the repo or in sai_bot.json. ``secret(name)`` reads,
in order:

1. the environment variable ``SAI_SECRET_<NAME>`` (upper case), then
2. the file ``<secrets dir>\\<name>`` where the secrets dir is
   ``%USERPROFILE%\\.sovereign-ai\\secrets`` (or ``SAI_SECRETS_DIR``). That folder
   is outside the Sovereign AI folder on purpose, so no agent tool, MCP files
   server, or code run can read it.

Without a config file every bot feature is off.
"""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import sovereign_paths as paths

CONFIG_NAME = "sai_bot.json"

DEFAULTS: dict[str, Any] = {
    "mail": {
        "enabled": False,
        "host": "",
        "port": 993,
        "username": "",
        "password_secret": "imap_password",
        "mailbox": "INBOX",
    },
    "calendar": {
        "enabled": False,
        # Either a secret iCal (ICS) address (read-only by nature) ...
        "ics_url_secret": "calendar_ics_url",
        # ... or CalDAV (REPORT/PROPFIND only).
        "caldav_url": "",
        "caldav_username": "",
        "caldav_password_secret": "caldav_password",
        "timezone": "",  # "" = the PC's local time zone
    },
    "code_runner": {
        "enabled": False,
        "timeout_s": 60,
        "max_timeout_s": 300,
        "python": "",  # "" = the Python running Open WebUI
    },
    # Scheduled routines (sai_bot.py). Each is off unless switched on here.
    "routines": {
        "morning_brief": False,
        "inbox_watch": False,
        "jobs_inbox": False,
        "backend": "auto",  # auto | owui | ollama
        "owui_url": "http://127.0.0.1:8080",
        "owui_model": "sovereign",
        "owui_key_secret": "owui_api_key",
        "ollama_url": "http://127.0.0.1:11434",
        "ollama_model": "",  # "" = main model from sovereign_models
        "brief_mail_hours": 24,
        "brief_max_mail": 25,
        "brief_calendar_days": 1,
        "timeout_s": 900,
    },
    "mcp_servers": {},
}

_SECRET_NAME = re.compile(r"^[a-z0-9_]{1,64}$")
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def config_path(root: Path | str | None = None) -> Path:
    env = os.environ.get("SAI_CONFIG")
    if env:
        return Path(env)
    base = Path(root) if root else paths.SOVEREIGN_ROOT
    return base / "config" / CONFIG_NAME


def secrets_dir() -> Path:
    env = os.environ.get("SAI_SECRETS_DIR")
    return Path(env) if env else paths.user_home() / ".sovereign-ai" / "secrets"


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "mcp_servers":
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load(root: Path | str | None = None) -> dict[str, Any]:
    """Merged settings. ``_present`` is False when no config file exists (all features off)."""
    path = config_path(root)
    cfg = copy.deepcopy(DEFAULTS)
    cfg["_present"] = False
    cfg["_path"] = str(path)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError(f"{path} must contain a JSON object")
        data = {k: v for k, v in data.items() if not str(k).startswith("_")}
        cfg = _merge(cfg, data)
        cfg["_present"] = True
        cfg["_path"] = str(path)
    return cfg


def secret(name: str) -> str:
    """Return a secret value or "" when it is not set. Never logs or prints it."""
    name = (name or "").strip().lower()
    if not _SECRET_NAME.match(name):
        raise ValueError("Secret names use lower-case letters, digits and _ only.")
    val = os.environ.get("SAI_SECRET_" + name.upper())
    if val:
        return val.strip()
    f = secrets_dir() / name
    try:
        return f.read_text(encoding="utf-8-sig").strip()
    except OSError:
        return ""


def has_secret(name: str) -> bool:
    try:
        return bool(secret(name))
    except ValueError:
        return False


def require_loopback(url: str) -> str:
    """Bot services talk to this PC only. Refuse anything that is not 127.0.0.1/localhost."""
    host = (urlparse(url).hostname or "").lower()
    if host not in LOOPBACK_HOSTS:
        raise PermissionError(f"Refusing non-local address for a local service: {host or url}")
    return url.rstrip("/")


def expand(value: Any, root: Path) -> Any:
    """Replace {SOVEREIGN_ROOT} in config strings (used in MCP server args)."""
    if isinstance(value, str):
        return value.replace("{SOVEREIGN_ROOT}", str(root))
    if isinstance(value, list):
        return [expand(v, root) for v in value]
    if isinstance(value, dict):
        return {k: expand(v, root) for k, v in value.items()}
    return value
