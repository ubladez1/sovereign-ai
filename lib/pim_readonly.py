"""Read-only mail (IMAP) and calendar (iCal/CalDAV) for Sovereign. Standard library only.

Why self-written instead of pim-mcp: this file is ~400 lines you can read in one
sitting, has no third-party code, and cannot send or change anything:

- There is no SMTP code at all, so it cannot send mail.
- The mailbox is opened with EXAMINE (``select(readonly=True)``) and messages are
  fetched with ``BODY.PEEK`` so nothing is even marked as read.
- ``ReadOnlyIMAP`` wraps the connection and refuses STORE, COPY, MOVE, EXPUNGE,
  APPEND, DELETE, CLOSE and every other command except LOGIN, EXAMINE, UID
  SEARCH, UID FETCH (PEEK/headers/flags only) and LOGOUT.
- Calendar uses a secret iCal address (an HTTPS GET of a read-only feed) or CalDAV
  REPORT/PROPFIND; no PUT/DELETE code exists.
"""

from __future__ import annotations

import email
import email.header
import email.utils
import html
import imaplib
import re
import ssl
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, datetime, time as dtime, timedelta, timezone, tzinfo
from email.message import Message
from typing import Any, Callable, Iterable
from urllib.parse import urlparse

# ----------------------------------------------------------------------------- mail

ALLOWED_UID_COMMANDS = {"SEARCH", "FETCH"}
_SAFE_FETCH = re.compile(r"^\(?\s*(?:(?:UID|FLAGS|RFC822\.SIZE|INTERNALDATE|BODY\.PEEK\[[A-Z0-9 .()\-]*\])\s*)+\)?$", re.I)


class ReadOnlyIMAP:
    """Proxy that only lets read-only IMAP commands through."""

    def __init__(self, conn: Any):
        self._conn = conn
        self._selected = False

    def login(self, user: str, password: str):
        return self._conn.login(user, password)

    def select(self, mailbox: str = "INBOX", readonly: bool = True):
        # Always EXAMINE, whatever the caller asked for.
        typ, data = self._conn.select(_quote_mailbox(mailbox), readonly=True)
        if typ != "OK":
            raise RuntimeError(f"Could not open mailbox {mailbox!r} read-only")
        self._selected = True
        return typ, data

    def uid(self, command: str, *args: str):
        cmd = (command or "").upper()
        if cmd not in ALLOWED_UID_COMMANDS:
            raise PermissionError(f"IMAP UID {cmd} is not allowed (read-only client)")
        if cmd == "FETCH":
            items = args[1] if len(args) > 1 else ""
            if not _SAFE_FETCH.match(items or ""):
                raise PermissionError(f"IMAP FETCH {items!r} is not allowed; only BODY.PEEK, FLAGS and sizes")
        return self._conn.uid(cmd, *args)

    def logout(self):
        try:
            return self._conn.logout()
        except Exception:
            return None

    def __getattr__(self, name: str):
        raise PermissionError(f"IMAP command {name} is not allowed (read-only client)")


def _quote_mailbox(name: str) -> str:
    name = (name or "INBOX").replace("\\", "").replace('"', "")
    return f'"{name}"' if " " in name else name


def _decode(value: str | None) -> str:
    if not value:
        return ""
    parts = []
    for chunk, enc in email.header.decode_header(value):
        if isinstance(chunk, bytes):
            try:
                parts.append(chunk.decode(enc or "utf-8", errors="replace"))
            except LookupError:
                parts.append(chunk.decode("utf-8", errors="replace"))
        else:
            parts.append(chunk)
    return re.sub(r"\s+", " ", "".join(parts)).strip()


def _imap_quote(text: str) -> str:
    clean = re.sub(r'["\\\r\n]', " ", text or "").strip()[:100]
    return f'"{clean}"'


def _strip_html(text: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", text)
    text = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n\n", text)).strip()


def message_text(msg: Message) -> str:
    plain, rich = [], []
    for part in msg.walk() if msg.is_multipart() else [msg]:
        if part.get_content_maintype() == "multipart":
            continue
        if (part.get("Content-Disposition") or "").lower().startswith("attachment"):
            continue
        ctype = part.get_content_type()
        if ctype not in ("text/plain", "text/html"):
            continue
        payload = part.get_payload(decode=True) or b""
        charset = part.get_content_charset() or "utf-8"
        try:
            text = payload.decode(charset, errors="replace")
        except LookupError:
            text = payload.decode("utf-8", errors="replace")
        (plain if ctype == "text/plain" else rich).append(text)
    if plain:
        return "\n".join(plain).strip()
    return _strip_html("\n".join(rich))


class ReadOnlyMail:
    def __init__(
        self,
        host: str,
        username: str,
        password: str,
        port: int = 993,
        mailbox: str = "INBOX",
        timeout: int = 30,
        imap_factory: Callable[..., Any] | None = None,
    ):
        if not host or not username or not password:
            raise ValueError("Mail is not configured: host, username and password secret are required.")
        self.host, self.username, self._password = host, username, password
        self.port, self.mailbox, self.timeout = int(port or 993), mailbox or "INBOX", timeout
        self._factory = imap_factory

    def _open(self) -> ReadOnlyIMAP:
        if self._factory:
            raw = self._factory(self.host, self.port)
        else:
            raw = imaplib.IMAP4_SSL(self.host, self.port, ssl_context=ssl.create_default_context(), timeout=self.timeout)
        conn = ReadOnlyIMAP(raw)
        conn.login(self.username, self._password)
        conn.select(self.mailbox, readonly=True)
        return conn

    def headers(self, limit: int = 20, unread_only: bool = False, since_hours: int | None = None,
                query: str | None = None) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit or 20), 50))
        crit: list[str] = []
        if unread_only:
            crit.append("UNSEEN")
        if since_hours:
            day = (datetime.now() - timedelta(hours=int(since_hours))).strftime("%d-%b-%Y")
            crit += ["SINCE", day]
        if query:
            crit += ["TEXT", _imap_quote(query)]
        conn = self._open()
        try:
            typ, data = conn.uid("SEARCH", None, *(crit or ["ALL"]))
            uids = (data[0] or b"").split() if typ == "OK" and data else []
            uids = uids[-limit:][::-1]
            out = []
            for uid in uids:
                u = uid.decode() if isinstance(uid, bytes) else str(uid)
                typ, fetched = conn.uid("FETCH", u, "(FLAGS BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])")
                raw = b""
                flags = ""
                for item in fetched or []:
                    if isinstance(item, tuple):
                        flags += item[0].decode(errors="replace") if isinstance(item[0], bytes) else str(item[0])
                        raw += item[1] if isinstance(item[1], bytes) else str(item[1]).encode()
                msg = email.message_from_bytes(raw)
                out.append({
                    "uid": u,
                    "from": _decode(msg.get("From")),
                    "subject": _decode(msg.get("Subject")) or "(no subject)",
                    "date": _decode(msg.get("Date")),
                    "unread": "\\Seen" not in flags,
                })
            return out
        finally:
            conn.logout()

    def message(self, uid: str, max_chars: int = 6000) -> dict[str, Any]:
        uid = str(uid or "").strip()
        if not uid.isdigit():
            raise ValueError("uid must be the number shown by read_mail")
        conn = self._open()
        try:
            typ, fetched = conn.uid("FETCH", uid, "(BODY.PEEK[])")
            raw = b"".join(item[1] for item in fetched or [] if isinstance(item, tuple) and isinstance(item[1], bytes))
            if not raw:
                raise FileNotFoundError(f"No message with uid {uid}")
            msg = email.message_from_bytes(raw)
            body = message_text(msg)
            attachments = [p.get_filename() for p in msg.walk() if p.get_filename()]
            return {
                "uid": uid,
                "from": _decode(msg.get("From")),
                "to": _decode(msg.get("To")),
                "subject": _decode(msg.get("Subject")),
                "date": _decode(msg.get("Date")),
                "attachments": [_decode(a) for a in attachments],
                "body": body[:max_chars] + (" …[truncated]" if len(body) > max_chars else ""),
            }
        finally:
            conn.logout()


# ----------------------------------------------------------------------------- calendar


def local_tz(name: str | None = None) -> tzinfo:
    if name:
        try:
            from zoneinfo import ZoneInfo

            return ZoneInfo(name)
        except Exception:
            pass
    return datetime.now().astimezone().tzinfo or timezone.utc


def _tz(name: str | None, fallback: tzinfo) -> tzinfo:
    if not name:
        return fallback
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(name)
    except Exception:
        return fallback


def unfold(text: str) -> list[str]:
    lines: list[str] = []
    for raw in (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if raw[:1] in (" ", "\t") and lines:
            lines[-1] += raw[1:]
        elif raw:
            lines.append(raw)
    return lines


def _unescape(v: str) -> str:
    return v.replace("\\n", "\n").replace("\\N", "\n").replace("\\,", ",").replace("\\;", ";").replace("\\\\", "\\")


def _split_prop(line: str) -> tuple[str, dict[str, str], str]:
    head, _, value = line.partition(":")
    bits = head.split(";")
    params = {}
    for b in bits[1:]:
        k, _, v = b.partition("=")
        params[k.upper()] = v.strip('"')
    return bits[0].upper(), params, value


def parse_dt(value: str, params: dict[str, str], tz: tzinfo) -> tuple[datetime, bool]:
    """Return (aware datetime in tz, all_day)."""
    value = value.strip()
    if params.get("VALUE") == "DATE" or re.fullmatch(r"\d{8}", value):
        d = datetime.strptime(value[:8], "%Y%m%d")
        return d.replace(tzinfo=tz), True
    utc = value.endswith("Z")
    d = datetime.strptime(value.rstrip("Z")[:15], "%Y%m%dT%H%M%S")
    if utc:
        return d.replace(tzinfo=timezone.utc).astimezone(tz), False
    return d.replace(tzinfo=_tz(params.get("TZID"), tz)).astimezone(tz), False


def parse_ics(text: str, tz: tzinfo) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    depth = 0
    for line in unfold(text):
        up = line.upper()
        if up == "BEGIN:VEVENT":
            cur, depth = {"exdates": []}, 0
            continue
        if cur is None:
            continue
        if up.startswith("BEGIN:"):
            depth += 1  # VALARM etc.
            continue
        if up.startswith("END:") and depth:
            depth -= 1
            continue
        if up == "END:VEVENT":
            if "start" in cur:
                events.append(cur)
            cur = None
            continue
        if depth:
            continue
        name, params, value = _split_prop(line)
        try:
            if name == "DTSTART":
                cur["start"], cur["all_day"] = parse_dt(value, params, tz)
            elif name == "DTEND":
                cur["end"], _ = parse_dt(value, params, tz)
            elif name == "DURATION":
                cur["duration"] = _parse_duration(value)
            elif name in ("SUMMARY", "LOCATION", "UID", "STATUS"):
                cur[name.lower()] = _unescape(value)
            elif name == "RRULE":
                cur["rrule"] = dict(p.split("=", 1) for p in value.split(";") if "=" in p)
            elif name == "EXDATE":
                for v in value.split(","):
                    cur["exdates"].append(parse_dt(v, params, tz)[0])
            elif name == "RECURRENCE-ID":
                cur["recurrence_id"], _ = parse_dt(value, params, tz)
        except ValueError:
            continue
    return events


def _parse_duration(v: str) -> timedelta:
    m = re.fullmatch(r"([+-])?P(?:(\d+)W)?(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?", v.strip())
    if not m:
        raise ValueError(v)
    sign = -1 if m.group(1) == "-" else 1
    w, d, h, mi, s = (int(x or 0) for x in m.groups()[1:])
    return sign * timedelta(weeks=w, days=d, hours=h, minutes=mi, seconds=s)


_DAYS = {"MO": 0, "TU": 1, "WE": 2, "TH": 3, "FR": 4, "SA": 5, "SU": 6}


def _occurrences(ev: dict[str, Any], window_end: datetime, tz: tzinfo) -> Iterable[datetime]:
    start: datetime = ev["start"]
    rule = ev.get("rrule")
    if not rule:
        yield start
        return
    freq = rule.get("FREQ", "").upper()
    interval = max(1, int(rule.get("INTERVAL", "1") or 1))
    count = int(rule["COUNT"]) if rule.get("COUNT", "").isdigit() else None
    until = None
    if rule.get("UNTIL"):
        try:
            until = parse_dt(rule["UNTIL"], {}, tz)[0]
            if re.fullmatch(r"\d{8}", rule["UNTIL"]):
                until += timedelta(days=1) - timedelta(seconds=1)
        except ValueError:
            until = None
    byday = [_DAYS[d[-2:]] for d in rule.get("BYDAY", "").split(",") if d[-2:] in _DAYS and not d[:-2]]
    produced = 0
    naive_start = start.replace(tzinfo=None)
    zone = start.tzinfo or tz

    def emit(naive: datetime):
        return naive.replace(tzinfo=zone)

    i = 0
    while i < 5000:
        if freq == "DAILY":
            cands = [naive_start + timedelta(days=i * interval)]
        elif freq == "WEEKLY":
            week0 = naive_start - timedelta(days=naive_start.weekday())
            week = week0 + timedelta(weeks=i * interval)
            days = sorted(byday) if byday else [naive_start.weekday()]
            cands = [week + timedelta(days=d) for d in days]
            cands = [datetime.combine(c.date(), naive_start.time()) for c in cands]
        elif freq == "MONTHLY":
            y, m = divmod(naive_start.month - 1 + i * interval, 12)
            try:
                cands = [naive_start.replace(year=naive_start.year + y, month=m + 1)]
            except ValueError:
                cands = []
        elif freq == "YEARLY":
            try:
                cands = [naive_start.replace(year=naive_start.year + i * interval)]
            except ValueError:
                cands = []
        else:
            yield start
            return
        for c in cands:
            if c < naive_start:
                continue
            occ = emit(c)
            if until and occ > until:
                return
            if count is not None and produced >= count:
                return
            produced += 1
            if occ > window_end:
                return
            yield occ
        i += 1


def events_between(events: list[dict[str, Any]], start: datetime, end: datetime, tz: tzinfo) -> list[dict[str, Any]]:
    overrides = {(e.get("uid"), e["recurrence_id"]) for e in events if e.get("recurrence_id")}
    out = []
    for ev in events:
        dur = ev.get("duration")
        if dur is None:
            dur = (ev["end"] - ev["start"]) if ev.get("end") else (timedelta(days=1) if ev.get("all_day") else timedelta(0))
        if ev.get("status", "").upper() == "CANCELLED":
            continue
        for occ in _occurrences(ev, end, tz):
            if not ev.get("recurrence_id") and ev.get("rrule"):
                if occ in ev["exdates"] or (ev.get("uid"), occ) in overrides:
                    continue
            occ_end = occ + dur
            overlaps = occ < end and (occ_end > start if dur else occ >= start)
            if not overlaps:
                continue
            out.append({
                "start": occ,
                "end": occ_end,
                "all_day": bool(ev.get("all_day")),
                "summary": ev.get("summary") or "(no title)",
                "location": ev.get("location") or "",
            })
    out.sort(key=lambda e: (e["start"], e["summary"]))
    return out


def format_events(events: list[dict[str, Any]]) -> str:
    if not events:
        return "No events."
    lines = []
    for e in events:
        when = e["start"].strftime("%a %b %d") + (" (all day)" if e["all_day"] else e["start"].strftime(" %I:%M %p").replace(" 0", " ") + "–" + e["end"].strftime("%I:%M %p").lstrip("0"))
        loc = f" @ {e['location']}" if e["location"] else ""
        lines.append(f"- {when}: {e['summary']}{loc}")
    return "\n".join(lines)


def _http(url: str, method: str = "GET", data: bytes | None = None, headers: dict[str, str] | None = None,
          timeout: int = 30) -> bytes:
    if method not in ("GET", "REPORT", "PROPFIND"):
        raise PermissionError(f"HTTP {method} is not allowed (read-only calendar client)")
    u = urlparse(url)
    if u.scheme != "https" and u.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise PermissionError("Calendar addresses must use https (or be on this PC).")
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - https enforced above
        return resp.read(20_000_000)


class ReadOnlyCalendar:
    def __init__(self, ics_url: str = "", caldav_url: str = "", username: str = "", password: str = "",
                 tz_name: str = "", fetch: Callable[..., bytes] | None = None):
        if not ics_url and not caldav_url:
            raise ValueError("Calendar is not configured: set the calendar_ics_url secret or caldav_url.")
        self.ics_url, self.caldav_url = ics_url, caldav_url
        self.username, self._password = username, password
        self.tz = local_tz(tz_name)
        self._fetch = fetch or _http

    def events(self, start: datetime, end: datetime) -> list[dict[str, Any]]:
        if self.ics_url:
            url = self.ics_url
            if url.startswith("webcal://"):
                url = "https://" + url[len("webcal://"):]
            text = self._fetch(url, "GET").decode("utf-8", errors="replace")
            return events_between(parse_ics(text, self.tz), start, end, self.tz)
        return self._caldav(start, end)

    def _caldav(self, start: datetime, end: datetime) -> list[dict[str, Any]]:
        import base64

        fmt = "%Y%m%dT%H%M%SZ"
        s, e = start.astimezone(timezone.utc).strftime(fmt), end.astimezone(timezone.utc).strftime(fmt)
        body = f"""<?xml version="1.0" encoding="utf-8"?>
<c:calendar-query xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav">
  <d:prop><c:calendar-data><c:expand start="{s}" end="{e}"/></c:calendar-data></d:prop>
  <c:filter><c:comp-filter name="VCALENDAR"><c:comp-filter name="VEVENT">
    <c:time-range start="{s}" end="{e}"/>
  </c:comp-filter></c:comp-filter></c:filter>
</c:calendar-query>""".encode()
        auth = base64.b64encode(f"{self.username}:{self._password}".encode()).decode()
        raw = self._fetch(self.caldav_url, "REPORT", body, {
            "Depth": "1",
            "Content-Type": "application/xml; charset=utf-8",
            "Authorization": f"Basic {auth}",
        })
        root = ET.fromstring(raw)
        events: list[dict[str, Any]] = []
        for node in root.iter("{urn:ietf:params:xml:ns:caldav}calendar-data"):
            events.extend(parse_ics(node.text or "", self.tz))
        return events_between(events, start, end, self.tz)


def day_window(days: int = 1, tz: tzinfo | None = None, start_day: date | None = None) -> tuple[datetime, datetime]:
    tz = tz or local_tz()
    d = start_day or datetime.now(tz).date()
    start = datetime.combine(d, dtime(0, 0), tzinfo=tz)
    return start, start + timedelta(days=max(1, min(int(days or 1), 31)))
