"""Sovereign AI Bot Mode: every feature has its own on/off switch, off by default."""
import json
from pathlib import Path

import bot_config
import bot_tools
import sai_bot
import sovereign_paths as paths
from bot_helpers import write_config

REPO = Path(__file__).resolve().parents[1]


def root_dir(tmp_path):
    return paths.ensure_bot_dirs(tmp_path / "Sovereign AI")


def names(specs):
    return {s["function"]["name"] for s in specs}


def test_template_and_defaults_all_off():
    tpl = json.loads((REPO / "config" / "sai_bot.example.json").read_text())
    for section, key in (("mail", "enabled"), ("calendar", "enabled"), ("code_runner", "enabled")):
        assert tpl[section][key] is False
        assert bot_config.DEFAULTS[section][key] is False
    for key in ("morning_brief", "inbox_watch", "jobs_inbox"):
        assert tpl["routines"][key] is False
        assert bot_config.DEFAULTS["routines"][key] is False
    for server in tpl["mcp_servers"].values():
        assert server["enabled"] is False


def test_chat_tools_follow_each_switch(tmp_path, monkeypatch):
    monkeypatch.delenv("SAI_CONFIG", raising=False)
    root = root_dir(tmp_path)
    all_on = {
        "mail": {"enabled": True},
        "calendar": {"enabled": True},
        "code_runner": {"enabled": True},
        "mcp_servers": {
            "files": {"enabled": False, "transport": "stdio", "command": "false"},
            "home": {"enabled": False, "transport": "http", "url": "http://127.0.0.1:9/mcp"},
        },
    }
    write_config(root, all_on)
    specs, _, _ = bot_tools.load("agent", root)
    got = names(specs)
    assert {"read_mail", "read_calendar", "run_python"} <= got
    assert not any(n.startswith("mcp_") for n in got)

    for off, tool in (("mail", "read_mail"), ("calendar", "read_calendar"), ("code_runner", "run_python")):
        cfg = json.loads(json.dumps(all_on))
        cfg[off]["enabled"] = False
        write_config(root, cfg)
        got = names(bot_tools.load("agent", root)[0])
        assert tool not in got, off


def test_no_config_means_no_bot_tools(tmp_path, monkeypatch):
    monkeypatch.delenv("SAI_CONFIG", raising=False)
    root = root_dir(tmp_path)
    assert bot_tools.load("agent", root) == ([], {}, {})


def test_routines_skip_when_switched_off(tmp_path, monkeypatch):
    monkeypatch.delenv("SAI_CONFIG", raising=False)
    root = root_dir(tmp_path)
    called = []
    monkeypatch.setattr(sai_bot, "make_ask", lambda cfg, root: ((lambda s, p: "x"), "fake"))
    for cmd, fn in (("brief", "run_brief"), ("inbox", "run_inbox"), ("jobs", "run_jobs")):
        monkeypatch.setattr(sai_bot, fn, lambda *a, _c=cmd, **k: called.append(_c))

    # No config file at all.
    for cmd in ("brief", "inbox", "jobs"):
        assert sai_bot.main([cmd, "--root", str(root)]) == 0
    assert called == []

    # Config present, all routine switches off.
    write_config(root, {"routines": {"morning_brief": False, "inbox_watch": False, "jobs_inbox": False}})
    for cmd in ("brief", "inbox", "jobs"):
        assert sai_bot.main([cmd, "--root", str(root)]) == 0
    assert called == []
    log = (root / "_work" / "bot-logs" / "sai_bot.log").read_text()
    assert "routines.morning_brief is off" in log and "routines.jobs_inbox is off" in log

    # Only the jobs inbox switched on.
    write_config(root, {"routines": {"jobs_inbox": True}})
    for cmd in ("brief", "inbox", "jobs"):
        assert sai_bot.main([cmd, "--root", str(root)]) == 0
    assert called == ["jobs"]
