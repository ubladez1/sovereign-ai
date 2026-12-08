import json
from pathlib import Path


def write_config(root: Path, data: dict) -> Path:
    p = root / "config" / "sai_bot.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


class FakeAsk:
    def __init__(self, reply="SUMMARY"):
        self.reply = reply
        self.calls = []

    def __call__(self, system, prompt):
        self.calls.append((system, prompt))
        return self.reply if not callable(self.reply) else self.reply(system, prompt)
