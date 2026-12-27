"""When the SEC takes filings, so that "no filing" is never read as evidence on a day nobody could file.

On Thursday 2026-12-24 US stocks traded for half a day while the SEC's filing system (EDGAR) was closed, and three
checks in a row said of the day's movers that they had "no filing since the close". True, and worth nothing. Stocks
also trade on Columbus Day and Veterans Day, when the SEC is closed every year.

Two sources, both the SEC's own rules: the federal holidays (worked out by rule), and its dated closure notices
(https://www.sec.gov/submit-filings/edgar-news-announcements), for days a holiday calendar cannot know. Checked against
the days on which the SEC's daily index lists no filings at all: the two together name every one of the 92 such
weekdays from 2019 to 2026-12-25 (tests/test_edgarhours.py). When the notices cannot be read, the check says so.

EDGAR takes filings from 6 a.m. to 10 p.m. New York time on weekdays that are not federal holidays; most of those sent
after 5:30 p.m. count as the next business day's.
"""
from __future__ import annotations

import html
import re
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
NOTICES = "https://www.sec.gov/submit-filings/edgar-news-announcements"
OPENS = time(6, 0)
CLOSE = time(16, 0)         # the stock market's close: what "since the close" counts from
TTL = 6 * 3600              # seconds the notices page is reused
RECENT = 60                 # days a closure notice whose dates cannot be read is still worth a warning

_MONTHS = {m: i + 1 for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"))}
_MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DAY = re.compile(_MONTH + r"\s+(\d{1,2})(?!\d)(?:\s*,?\s*(\d{4}))?", re.IGNORECASE)
_ROW = re.compile(r'<time datetime="(\d{4}-\d\d-\d\d)[^"]*"[^>]*>[^<]*</time>\s*</td>\s*<td[^>]*>\s*'
                  r'<a href="([^"]+)"[^>]*>(.*?)</a>', re.DOTALL)
_CLOSED = re.compile(r"\bEDGAR\b.*\bclosed\b|\bfederal holiday for EDGAR\b", re.IGNORECASE)


# ---------- the federal holidays ----------
def _nth(year: int, month: int, weekday: int, n: int) -> date:
    """The nth weekday (Monday 0) of a month; the last one for n = -1."""
    if n > 0:
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = (date(year + month // 12, month % 12 + 1, 1)) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def holidays(year: int) -> dict[date, str]:
    """The federal holidays kept on a weekday of ``year``: one on a Saturday is kept on Friday, on a Sunday on Monday."""
    fixed = [(1, 1, "New Year's Day"), (7, 4, "Independence Day"), (11, 11, "Veterans Day"), (12, 25, "Christmas Day")]
    if year >= 2021:
        fixed.append((6, 19, "Juneteenth"))
    out = {_nth(year, 1, 0, 3): "Martin Luther King Jr. Day", _nth(year, 2, 0, 3): "Washington's Birthday",
           _nth(year, 5, 0, -1): "Memorial Day", _nth(year, 9, 0, 1): "Labor Day",
           _nth(year, 10, 0, 2): "Columbus Day", _nth(year, 11, 3, 4): "Thanksgiving Day"}
    days = [(date(year, m, d), name) for m, d, name in fixed] + [(date(year + 1, 1, 1), "New Year's Day")]
    for d, name in days:
        kept = d + timedelta(days={5: -1, 6: 1}.get(d.weekday(), 0))
        if kept.year == year:
            out[kept] = name
    return out


# ---------- the SEC's closure notices ----------
def title_days(title: str) -> list[date]:
    """The days a closure notice's title names: "Dec. 24, 2026 and Dec. 25, 2026"; "December 24, 2025 Through December
    26, 2025". Empty when no dated day can be read."""
    found = list(_DAY.finditer(title))
    years = [int(m[3]) if m[3] else None for m in found]
    days = []
    for k, m in enumerate(found):
        month = _MONTHS[m[1].lower()]
        later = next((j for j in range(k, len(found)) if years[j]), None)
        if later is None:
            return []
        # "December 31 and January 1, 2027": a year given once, after the new year
        year = years[later] - (month > _MONTHS[found[later][1].lower()])
        try:
            d = date(year, month, int(m[2]))
        except ValueError:
            return []
        if days and re.search(r"\bthrough\b|\bto\b|[-\u2013\u2014]", title[found[k - 1].end():m.start()], re.IGNORECASE):
            days += [days[-1] + timedelta(days=i) for i in range(1, (d - days[-1]).days)]
        days.append(d)
    # "December 24 and 25, 2026": a day whose month was given once
    if found and re.match(r"\s*(?:,|and|&|through|to|-|\u2013|\u2014)\s*\d{1,2}(?!\d)", title[found[-1].end():], re.IGNORECASE):
        return []
    return days


def parse_notices(page: str) -> tuple[dict[date, dict], list[dict]]:
    """The closed days the notices page names, each with its notice; and closure notices whose dates cannot be read."""
    days, unread = {}, []
    for at, url, raw in _ROW.findall(page):
        title = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", raw)).split())
        if not _CLOSED.search(title) or re.search(r"\bfiler support\b", title, re.IGNORECASE):
            continue
        note = {"title": title, "at": at, "url": url if url.startswith("http") else "https://www.sec.gov" + url}
        named = title_days(title)
        for d in named:
            days.setdefault(d, note)
        if not named:
            unread.append(note)
    return days, unread


def notices(ttl: float = TTL) -> tuple[dict[date, dict], list[dict]] | None:
    """The SEC's closure notices, or None when its page cannot be read (or no longer reads as a list of notices)."""
    from brain import config
    from brain.net import fetch
    try:
        page = fetch(NOTICES, user_agent=config.sec_user_agent(), ttl=ttl).body.decode("utf-8", "replace")
    except (Exception, SystemExit):  # noqa: BLE001 - no notices is a warning in the check, not its end
        return None
    return parse_notices(page) if _ROW.search(page) else None


# ---------- one check's window ----------
def _is_open(d: date, named: dict[date, dict]) -> bool:
    return d.weekday() < 5 and d not in named and d not in holidays(d.year)


def status(asof: str, at: str, got=None) -> dict:
    """Whether a filing could appear between the close of ``asof`` and ``at`` (UTC), and which weekdays from ``asof`` to
    then the SEC was closed on. ``got`` reads the notices (the SEC's page when none is given)."""
    read = (got or notices)()
    named, unread = read if read is not None else ({}, [])
    first = date.fromisoformat(asof)
    now = datetime.fromisoformat(at).astimezone(NY)
    closed, possible, d = [], False, first
    while d <= now.date():
        if _is_open(d, named):
            possible = possible or now > datetime.combine(d, CLOSE if d == first else OPENS, NY)
        elif d.weekday() < 5:
            name = holidays(d.year).get(d)
            closed.append({"date": d.isoformat(), "why": name or "SEC notice",
                           **({} if name else {"url": named[d]["url"]})})
        d += timedelta(days=1)
    reopens = None
    if closed:
        d = date.fromisoformat(closed[-1]["date"])
        while not _is_open(d, named):
            d += timedelta(days=1)
        reopens = d.isoformat()
    old = (now.date() - timedelta(days=RECENT)).isoformat()
    return {"closed": closed, "possible": possible, "reopens": reopens, "notices_read": read is not None,
            "unread": [n["title"] for n in unread if n["at"] >= old], "at": now.astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ")}


def _day(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d:%A}, {d:%B} {d.day}"


def _join(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def sentence(st: dict | None) -> str | None:
    """The warning a check prints, or None when the SEC was open on every weekday of its window."""
    if not st:
        return None
    out = []
    if st["closed"]:
        out.append("The SEC was closed on " + _join([f"{_day(c['date'])} ({c['why']})" for c in st["closed"]])
                   + ": no company could file, so a missing filing says nothing about "
                   + ("that day." if len(st["closed"]) == 1 else "those days."))
        opened = datetime.combine(date.fromisoformat(st["reopens"]), OPENS, NY)
        back = datetime.fromisoformat(st["at"]) >= opened
        out.append(f"Filings {'reopened' if back else 'reopen'} on {_day(st['reopens'])}, at 6 a.m. New York time"
                   + ("; what was held back may still be arriving." if back else "."))
    if not st["notices_read"]:
        out.append("The SEC's closure notices could not be read: only federal holidays are known, so check that it was "
                   "open before reading anything into a missing filing.")
    out += [f"An SEC closure notice names no day the engine can read: \"{t}\"." for t in st["unread"]]
    return " ".join(out) or None


def nothing(st: dict | None) -> str:
    """What to say of a stock with no filing since the close."""
    if st and not st["possible"]:
        return "no filing was possible since the close (SEC closed)"
    if st and st["closed"]:
        return "no filing since the close, but the SEC was closed on " + _join(
            [f"{date.fromisoformat(c['date']):%b} {date.fromisoformat(c['date']).day}" for c in st["closed"]])
    return "no filing since the close"
