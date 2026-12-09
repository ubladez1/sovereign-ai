"""Phase 3: Jobs inbox (jobs from an outside assistant or script)."""
import json

import pytest

import bot_config
import sai_bot
import sovereign_paths as paths
from bot_helpers import FakeAsk


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.delenv("SAI_CONFIG", raising=False)
    return paths.ensure_bot_dirs(tmp_path / "Sovereign AI")


def drop(root, name, content):
    p = root / "Jobs" / "inbox" / name
    p.write_text(content if isinstance(content, str) else json.dumps(content))
    return p


def test_json_job_runs_and_writes_result_summary_status(root):
    (root / "Inbox" / "report.txt").write_text("Q3 revenue was 12 units.")
    drop(root, "job-001.json", {"instruction": "What was Q3 revenue?", "files": ["Inbox/report.txt"]})
    ask = FakeAsk(lambda s, p: "Revenue was 12 units." if "Q3 revenue" in p else "12 units.")
    out = sai_bot.run_jobs(bot_config.load(root), root, ask, "test")
    assert out[0]["status"] == "done"
    done = root / "Jobs" / "done"
    assert (done / "job-001.result.md").read_text().count("Revenue was 12 units.") == 1
    assert (done / "job-001.summary.txt").read_text().strip() == "12 units."
    status = json.loads((done / "job-001.status.json").read_text())
    assert status["status"] == "done" and status["result"] == "job-001.result.md"
    assert (done / "job-001.job.json").exists()
    assert not any((root / "Jobs" / "inbox").iterdir()) and not any((root / "Jobs" / "working").iterdir())
    prompt = ask.calls[0][1]
    assert "Q3 revenue was 12 units." in prompt and 'name="Inbox/report.txt"' in prompt
    assert "cannot send anything" in prompt


def test_plain_text_job(root):
    drop(root, "hello.md", "Write a haiku about snow.")
    out = sai_bot.run_jobs(bot_config.load(root), root, FakeAsk("snow"), "test")
    assert out[0]["status"] == "done" and (root / "Jobs" / "done" / "hello.result.md").exists()


@pytest.mark.parametrize("files", [["../../secret.txt"], ["config/sai_bot.json"], ["C:/Windows/win.ini"], ["Inbox/missing.txt"]])
def test_job_files_must_stay_inside_sovereign(root, files):
    drop(root, "bad.json", {"instruction": "read it", "files": files})
    ask = FakeAsk("x")
    out = sai_bot.run_jobs(bot_config.load(root), root, ask, "test")
    assert out[0]["status"] == "failed" and ask.calls == []
    assert (root / "Jobs" / "failed" / "bad.status.json").exists()


def test_bad_job_types_fail_cleanly(root):
    drop(root, "run.exe", "MZ")
    drop(root, "empty.json", {"instruction": ""})
    out = sai_bot.run_jobs(bot_config.load(root), root, FakeAsk("x"), "test")
    assert sorted(r["status"] for r in out) == ["failed", "failed"]


def test_model_error_moves_job_to_failed(root):
    drop(root, "j.txt", "do it")

    def boom(s, p):
        raise RuntimeError("model down")

    out = sai_bot.run_jobs(bot_config.load(root), root, boom, "test")
    assert out[0]["status"] == "failed" and "model down" in out[0]["error"]
    assert (root / "Jobs" / "failed" / "j.job.txt").exists()


def test_agent_cannot_queue_jobs_for_itself(root):
    import sovereign_agent as sa

    with pytest.raises(PermissionError):
        sa.tool_write_file(sa.AgentContext(root, []), "Jobs/inbox/x.json", "{}")


def test_job_without_files_answers_from_general_knowledge(tmp_path):
    import sai_bot
    import sovereign_paths as paths
    root = paths.ensure_bot_dirs(tmp_path / "Sovereign AI")
    (root / "Jobs" / "inbox" / "q.md").write_text("Give three tips for a dust-free shop.", encoding="utf-8")
    seen = []

    def ask(system, prompt):
        seen.append(prompt)
        return "1. Collect dust at the source."

    sai_bot.run_jobs({"routines": {}}, root, ask, "test")
    assert "No files are attached" in seen[0] and "general knowledge" in seen[0]
    assert "only the attached files" not in seen[0]
    assert (root / "Jobs" / "done" / "q.result.md").exists()
