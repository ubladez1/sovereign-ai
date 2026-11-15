import json, sqlite3, urllib.request, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import jwt
import shutil
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lib"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sovereign_paths as sp
DATA = sp.DEFAULT_DATA_DIR
DB = DATA / "webui.db"
SECRET = sp.AISTACK_DIR / ".webui_secret_key"


bak = DATA / f"webui.db.bak-user-default-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
shutil.copy2(DB, bak)
print("backup", bak.name)

con = sqlite3.connect(str(DB))
uid, settings = con.execute("SELECT id, settings FROM user").fetchone()
s = json.loads(settings) if settings else {}
if not isinstance(s, dict):
    s = {}
ui = s.setdefault("ui", {})
prev = ui.get("models")
ui["models"] = ["sovereign"]
con.execute("UPDATE user SET settings = ?, updated_at = ? WHERE id = ?", (json.dumps(s), int(time.time()), uid))
con.commit()
row = con.execute("SELECT settings FROM user WHERE id=?", (uid,)).fetchone()[0]
con.close()
after = json.loads(row)
print("prev ui.models", prev)
print("after ui.models", after.get("ui", {}).get("models"))

secret = SECRET.read_text(encoding="utf-8").strip()
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
stamp = con.execute("SELECT session_stamp FROM auth WHERE id=?", (uid,)).fetchone()[0]
con.close()
payload = {
    "id": uid,
    "typ": "session",
    "session_stamp": stamp,
    "exp": datetime.now(timezone.utc) + timedelta(minutes=20),
    "iat": datetime.now(timezone.utc),
}
token = jwt.encode(payload, secret, algorithm="HS256")
if isinstance(token, bytes):
    token = token.decode()
req = urllib.request.Request("http://127.0.0.1:8080/api/config", headers={"Authorization": "Bearer " + token})
with urllib.request.urlopen(req, timeout=15) as resp:
    cfg = json.loads(resp.read().decode())
print("api/config default_models", cfg.get("default_models"))
print("api/config default_pinned_models", cfg.get("default_pinned_models"))
