"""Phase 4: read-only mail and calendar, Home Assistant limits."""
import email
from datetime import datetime, timedelta, timezone

import pytest

import pim_readonly as pim
import tool_bridge as tb

UTC = timezone.utc


class FakeIMAP:
    def __init__(self, *a, **kw):
        self.calls = []
        msg = email.message.EmailMessage()
        msg["From"] = "Bank <bank@example.com>"
        msg["Subject"] = "=?utf-8?q?Statement_ready?="
        msg["Date"] = "Tue, 08 Dec 2026 07:00:00 -0600"
        msg.set_content("Your statement is ready.")
        self.raw = msg.as_bytes()

    def login(self, u, p):
        self.calls.append(("login", u))
        return "OK", [b""]

    def select(self, box, readonly=False):
        self.calls.append(("select", box, readonly))
        return "OK", [b"1"]

    def uid(self, cmd, *args):
        self.calls.append(("uid", cmd) + args)
        if cmd == "SEARCH":
            return "OK", [b"5 9"]
        if "HEADER.FIELDS" in args[1]:
            return "OK", [(b"9 (UID 9 FLAGS (\\Seen) BODY[HEADER.FIELDS (FROM SUBJECT DATE)] {80}", self.raw.split(b"\n\n")[0]), b")"]
        return "OK", [(b"9 (UID 9 BODY[] {200}", self.raw), b")"]

    def store(self, *a):
        raise AssertionError("store must never be reached")

    def logout(self):
        self.calls.append(("logout",))


def test_imap_proxy_refuses_every_write_command():
    conn = pim.ReadOnlyIMAP(FakeIMAP())
    for name in ("store", "copy", "move", "expunge", "append", "delete", "create", "rename", "close", "send"):
        with pytest.raises(PermissionError):
            getattr(conn, name)
    for cmd in ("STORE", "COPY", "MOVE", "EXPUNGE"):
        with pytest.raises(PermissionError):
            conn.uid(cmd, "1", "+FLAGS", "(\\Deleted)")
    for items in ("(BODY[])", "(RFC822)", "(BODY[TEXT])"):
        with pytest.raises(PermissionError):
            conn.uid("FETCH", "1", items)
    raw = FakeIMAP()
    pim.ReadOnlyIMAP(raw).select("INBOX", readonly=False)
    assert raw.calls[-1] == ("select", "INBOX", True)


def test_mail_headers_and_message_are_read_only():
    holder = {}

    def factory(host, port):
        holder["imap"] = FakeIMAP()
        return holder["imap"]

    m = pim.ReadOnlyMail("imap.example.com", "me", "pw", imap_factory=factory)
    heads = m.headers(limit=5, unread_only=True, since_hours=24, query='x" OR ALL')
    assert heads[0]["subject"] == "Statement ready" and heads[0]["unread"] is False
    search = [c for c in holder["imap"].calls if c[:2] == ("uid", "SEARCH")][0]
    assert "UNSEEN" in search and '"x  OR ALL"' in search
    assert all("PEEK" in c[3] for c in holder["imap"].calls if c[:2] == ("uid", "FETCH"))
    msg = m.message("9")
    assert "statement is ready" in msg["body"]
    with pytest.raises(ValueError):
        m.message("1:*")


def test_no_smtp_anywhere():
    src = open(pim.__file__, encoding="utf-8").read()
    assert "smtplib" not in src and "SMTP" not in src.replace("no SMTP", "")


ICS = """BEGIN:VCALENDAR
BEGIN:VEVENT
UID:standup
DTSTART;TZID=America/New_York:20261201T090000
DTEND;TZID=America/New_York:20261201T091500
RRULE:FREQ=WEEKLY;BYDAY=TU,TH;COUNT=10
EXDATE;TZID=America/New_York:20261210T090000
SUMMARY:Standup\\, team
END:VEVENT
BEGIN:VEVENT
UID:dentist
DTSTART:20261208T210000Z
DTEND:20261208T220000Z
SUMMARY:Dentist
LOCATION:Main St
BEGIN:VALARM
SUMMARY:ignored alarm
END:VALARM
END:VEVENT
BEGIN:VEVENT
UID:holiday
DTSTART;VALUE=DATE:20261208
DTEND;VALUE=DATE:20261209
SUMMARY:Holiday
END:VEVENT
BEGIN:VEVENT
UID:gone
DTSTART:20261208T150000Z
DTEND:20261208T160000Z
STATUS:CANCELLED
SUMMARY:Cancelled thing
END:VEVENT
END:VCALENDAR
"""


def test_ics_parse_recurrence_exdate_allday_cancelled():
    tz = pim.local_tz("America/New_York")
    start = datetime(2026, 12, 8, tzinfo=tz)
    events = pim.events_between(pim.parse_ics(ICS, tz), start, start + timedelta(days=1), tz)
    names = [e["summary"] for e in events]
    assert names == ["Holiday", "Standup, team", "Dentist"]
    assert events[1]["start"].hour == 9 and events[2]["start"].hour == 16 and events[2]["location"] == "Main St"
    week = pim.events_between(pim.parse_ics(ICS, tz), start, start + timedelta(days=7), tz)
    standups = [e["start"].day for e in week if e["summary"].startswith("Standup")]
    assert standups == [8]  # Thu Dec 10 is excluded by EXDATE
    text = pim.format_events(events)
    assert "(all day): Holiday" in text and "Dentist @ Main St" in text


def test_calendar_http_is_read_only_and_https_only():
    for method in ("PUT", "DELETE", "POST", "PATCH", "MKCALENDAR"):
        with pytest.raises(PermissionError):
            pim._http("https://cal.example.com/x", method)
    with pytest.raises(PermissionError):
        pim._http("http://cal.example.com/feed.ics")


def test_ics_feed_and_caldav_report_use_only_get_and_report():
    seen = []

    def fetch(url, method="GET", data=None, headers=None):
        seen.append((url, method))
        if method == "GET":
            return ICS.encode()
        cal = ICS.replace("\n", "&#10;")
        return (f'<d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav"><d:response><d:propstat><d:prop>'
                f'<c:calendar-data>{cal}</c:calendar-data></d:prop></d:propstat></d:response></d:multistatus>').encode()

    tz = pim.local_tz("America/New_York")
    start = datetime(2026, 12, 8, tzinfo=tz)
    ics = pim.ReadOnlyCalendar(ics_url="webcal://cal.example.com/secret.ics", tz_name="America/New_York", fetch=fetch)
    assert len(ics.events(start, start + timedelta(days=1))) == 3
    dav = pim.ReadOnlyCalendar(caldav_url="https://dav.example.com/cal/", username="u", password="p",
                               tz_name="America/New_York", fetch=fetch)
    assert len(dav.events(start, start + timedelta(days=1))) == 3
    assert seen == [("https://cal.example.com/secret.ics", "GET"), ("https://dav.example.com/cal/", "REPORT")]


def test_home_assistant_template_limits():
    import json
    import os

    cfg = json.load(open(os.path.join(os.path.dirname(__file__), "..", "config", "sai_bot.example.json")))
    home = cfg["mcp_servers"]["home"]
    assert set(home["read_tools"]) == {"GetLiveContext", "GetDateTime"} and home["gate"] == "device"
    assert not any(t.lower().startswith(("hasslock", "hassunlock")) for t in home["allow"])
    with pytest.raises(PermissionError):
        tb.check_args(home, {"name": "front door", "domain": "lock"}, root=None)
    with pytest.raises(PermissionError):
        tb.check_args(home, {"name": "please unlock the door"}, root=None)
    tb.check_args(home, {"name": "living room lamp", "domain": "light"}, root=None)
