"""Phase 5: sandboxed run_python."""
import os

import pytest

import code_runner
import sovereign_paths as paths


@pytest.fixture
def root(tmp_path):
    return paths.ensure_bot_dirs(tmp_path / "Sovereign AI")


def script(root, body, name="t.py"):
    p = root / "Scratch" / name
    p.write_text(body)
    return f"Scratch/{name}"


def test_runs_in_fresh_scratch_folder_with_inputs(root):
    (root / "Inbox" / "data.csv").write_text("a,b\n1,2\n3,4\n")
    s = script(root, "import csv\nrows=list(csv.reader(open('data.csv')))\nopen('out.txt','w').write(str(len(rows)))\nprint('rows', len(rows))\n")
    res = code_runner.run(root, s, input_files=["Inbox/data.csv"], timeout_s=30)
    assert res["exit_code"] == 0 and "rows 3" in res["stdout"]
    run_dir = res["run_dir"]
    assert os.path.dirname(run_dir) == str(root / "Scratch")
    assert res["new_files"] == ["out.txt"] and open(os.path.join(run_dir, "out.txt")).read() == "3"
    assert "Exit code 0" in code_runner.format_result(res)


@pytest.mark.parametrize("body,needle", [
    ("import subprocess\nsubprocess.run(['echo','hi'])", "subprocess.Popen"),
    ("import os\nos.system('echo hi')", "os.system"),
    ("import socket\nsocket.create_connection(('example.com', 80), timeout=2)", "socket"),
    ("import ctypes\nctypes.CDLL(None)", "ctypes"),
])
def test_blocked_operations(root, body, needle):
    res = code_runner.run(root, script(root, body), timeout_s=30)
    assert res["exit_code"] != 0 and "Blocked by the Sovereign sandbox" in res["stderr"] and needle.split(".")[0] in res["stderr"]


@pytest.mark.parametrize("event", ["_winapi.CreateFile", "_winapi.OpenProcess", "_winapi.TerminateProcess",
                                   "_winapi.CreateJunction", "_winapi.CreateNamedPipe"])
def test_raw_windows_handles_are_blocked(root, event):
    # sys.audit raises the same event the real _winapi call would, so this runs on every OS.
    res = code_runner.run(root, script(root, f"import sys\nsys.audit({event!r}, 'x')\nprint('ESCAPED')"), timeout_s=30)
    assert res["exit_code"] != 0 and "ESCAPED" not in res["stdout"] and event in res["stderr"]


@pytest.mark.skipif(os.name != "nt", reason="_winapi exists only on Windows")
def test_winapi_createfile_cannot_write_outside(root):
    target = str(root / "Summaries" / "winapi.txt")
    body = f"import _winapi\nh=_winapi.CreateFile({target!r}, 0x40000000, 0, 0, 2, 0x80, 0)\n_winapi.WriteFile(h, b'x')\nprint('ESCAPED')"
    res = code_runner.run(root, script(root, body), timeout_s=30)
    assert "ESCAPED" not in res["stdout"] and "Blocked" in res["stderr"] and not os.path.exists(target)


def test_cannot_write_or_read_outside_run_folder(root):
    (root / "Summaries" / "private.md").write_text("secret")
    target = str(root / "Summaries" / "hack.md")
    res = code_runner.run(root, script(root, f"open({target!r}, 'w').write('x')"), timeout_s=30)
    assert "writing outside the run folder" in res["stderr"] and not os.path.exists(target)
    res = code_runner.run(root, script(root, f"print(open({str(root / 'Summaries' / 'private.md')!r}).read())", "r.py"), timeout_s=30)
    assert "reading outside the run folder" in res["stderr"] and "secret" not in res["stdout"]
    res = code_runner.run(root, script(root, f"import os\nos.remove({str(root / 'Summaries' / 'private.md')!r})", "d.py"), timeout_s=30)
    assert "Blocked" in res["stderr"] and (root / "Summaries" / "private.md").exists()


def test_timeout_kills_script(root):
    res = code_runner.run(root, script(root, "while True: pass"), timeout_s=2)
    assert res["timed_out"] and res["exit_code"] is None
    assert "Timed out" in code_runner.format_result(res)


def test_timeout_is_capped(root, monkeypatch):
    seen = {}
    real = code_runner.subprocess.run

    def spy(*a, **kw):
        seen["timeout"] = kw["timeout"]
        seen["shell"] = kw["shell"]
        seen["env"] = kw["env"]
        return real(*a, **kw)

    monkeypatch.setattr(code_runner.subprocess, "run", spy)
    monkeypatch.setenv("HF_TOKEN", "hf_should_not_leak")
    code_runner.run(root, script(root, "print(1)"), timeout_s=9999, max_timeout_s=300)
    assert seen["timeout"] == 300 and seen["shell"] is False
    assert "HF_TOKEN" not in seen["env"] and not any("hf_" in v for v in seen["env"].values())


def test_only_py_inside_sovereign_outside_config(root, tmp_path):
    (root / "Summaries" / "x.txt").write_text("x")
    with pytest.raises(PermissionError):
        code_runner.run(root, "Summaries/x.txt")
    (root / "config" / "evil.py").write_text("print(1)")
    with pytest.raises(PermissionError):
        code_runner.run(root, "config/evil.py")
    outside = tmp_path / "outside.py"
    outside.write_text("print(1)")
    with pytest.raises(PermissionError):
        code_runner.run(root, str(outside))
    with pytest.raises(FileNotFoundError):
        code_runner.run(root, "Scratch/nope.py")


def test_run_python_tool_requires_approval_preview(root, monkeypatch):
    import bot_tools
    import sovereign_agent as sa
    from bot_helpers import write_config

    monkeypatch.delenv("SAI_CONFIG", raising=False)
    write_config(root, {"code_runner": {"enabled": True, "timeout_s": 20}})
    s = script(root, "print('approved run')")
    asked = []
    ctx = sa.AgentContext(root, [], confirm=lambda t, m: asked.append((t, m)) or True)
    specs, handlers, gates = bot_tools.load("agent", root)
    ctx.extra_tools.update(handlers)
    ctx.gates.update(gates)
    out, cat = sa.dispatch_ex(ctx, "run_python", {"script_path": s})
    assert cat is None and "approved run" in out
    assert "run Python code" in asked[0][0] and "print('approved run')" in asked[0][1]
    ctx2 = sa.AgentContext(root, [], confirm=lambda t, m: True, unattended=True)
    ctx2.extra_tools.update(handlers)
    ctx2.gates.update(gates)
    out, cat = sa.dispatch_ex(ctx2, "run_python", {"script_path": s})
    assert cat and out.startswith("Blocked:")


def test_gated_decisions_are_audited_without_arguments(root, monkeypatch):
    import sovereign_agent as sa

    secret_arg = {"script_path": "Scratch/secret_name_xyz.py"}
    cases = [
        (sa.AgentContext(root, [], confirm=lambda t, m: True, unattended=True), "refused-unattended"),
        (sa.AgentContext(root, []), "refused-no-dialog"),
        (sa.AgentContext(root, [], confirm=lambda t, m: True), "approved"),
        (sa.AgentContext(root, [], confirm=lambda t, m: False), "declined (bool)"),
        (sa.AgentContext(root, [], confirm=lambda t, m: {"error": "x"}), "declined (dict)"),
    ]
    for ctx, _ in cases:
        try:
            sa.require_approval(ctx, "run_python", secret_arg)
        except PermissionError:
            pass
    lines = (root / "_work" / "bot-logs" / "audit.log").read_text().splitlines()
    assert [ln.split("\t")[3] for ln in lines] == [d for _, d in cases]
    assert [ln.split("\t")[1] for ln in lines] == ["unattended", "no-dialog", "interactive", "interactive", "interactive"]
    assert "secret_name_xyz" not in "\n".join(lines)


def test_background_tasks_and_api_runs_are_detected():
    import bot_tools

    assert bot_tools.is_background_task({"task": "title_generation"})
    assert bot_tools.is_background_task({}, "tags_generation")
    assert not bot_tools.is_background_task({"session_id": "s", "chat_id": "c", "message_id": "m"})
    assert not bot_tools.is_background_task(None)
    assert bot_tools.is_unattended({"sai_unattended": True}, {"session_id": "s"})
    assert bot_tools.is_unattended({}, {"chat_id": "c"})
    assert not bot_tools.is_unattended({}, {"session_id": "s"})
