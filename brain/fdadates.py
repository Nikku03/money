"""FDA decision dates (docs/FDADATES.md): the day the FDA is due to rule on a drug, as the company itself announced
it, read from its 8-Ks.

    python -m brain fdadates read [--from 2011] [--to 2026]   # search the filings and read each one (resumes)
    python -m brain fdadates build                            # the library of dated events, from what was read
    python -m brain fdadates calendar [--days 90]             # decisions due, the soonest first
    python -m brain fdadates show TICKER                      # a company's dates, as it announced them
    python -m brain fdadates score                            # the forward record: each decision since FORWARD

Asked for on 2026-11-30: "how can we pin point to a stock or series of stocks and in which way?" A decision date
(the "PDUFA date") is the one kind of large move whose day is public weeks or months ahead. Companies name it in
press releases furnished on Form 8-K. SEC's full-text search finds every 8-K document that says "PDUFA"; fixed
rules then take a date only where the text ties an explicit calendar date to the words (``dates_in``):

    "a PDUFA target action date of February 28, 2027"      "PDUFA goal date is March 16, 2027"
    "has a November 27, 2026 PDUFA date"                   "by the March 16, 2027 PDUFA goal date"

A quarter ("in the first half of 2027") is not a date and is left out. A date counts only when it lies after the
filing and within MAX_AHEAD days of it: a release that looks back on a past decision is not a calendar entry.

One event is a company and a date. It is known from the day after the first filing that names it (a filing's hour
is not in the search, so the day it was filed is not counted). When a company later names a different date for the
same review the old one simply stops being repeated; ``events`` keeps both, each with the last filing that named
it, and ``current`` is the latest set a company has named.

What was tested (U1a PASS, ``brain/research/fdatest.py``, research/RESULTS.md): across such a date, from the close
before it to the close after it, stocks fell more than their own usual two sessions, on 2011-2023 and again on
2024-2026 (a mean -2.88% against SPY, median -0.42%, 45% rose). That is a lean in the average, carried by the falls
of 20%+ (8% of decisions against 5% for rises of 20%+): most single decisions do not fall much, and many rise.
``score`` keeps the forward record of every decision from FORWARD on. A date can also be wrong: a company may move
it by a press release that is never furnished on an 8-K (Vertex's Nov 30, 2026 date was moved to Feb 28, 2027 that
way), so the calendar shows when each date was last named.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import date, timedelta
from html import unescape
from pathlib import Path
from urllib.parse import quote

import numpy as np

from brain import config, net
from brain.timeutil import today

SEARCH = ("https://efts.sec.gov/LATEST/search-index?q=%22PDUFA%22&forms=8-K&dateRange=custom"
          "&startdt={start}&enddt={end}&from={frm}")
DOC = "https://www.sec.gov/Archives/edgar/data/{cik}/{adsh}/{name}"
PAGE = 100                 # hits a page of the search
MAX_AHEAD = 550            # a decision date this far after its filing is a misread
STALE = 200                # a date last named this many days ago is no longer repeated: dropped from ``current``
FORWARD = "2026-12-01"     # the forward record starts with decisions due on or after this day (after U1a was run)
MIN_FORWARD = 30           # decisions in the forward record before it says anything
READER = 1

_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december")
_MON = (r"(January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)\.?")
_DATE = _MON + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d{2})"
_NAME = r"(?:Prescription Drug User Fee Act\s*\(?[“\"']?PDUFA[”\"']?\)?|\(?[“\"']?PDUFA[”\"']?\)?)"
_KIND = r"(?:target\s+)?(?:action\s+|goal\s+)?(?:date|deadline)"
# "PDUFA target action date of February 28, 2027", "PDUFA goal date is March 16, 2027", "PDUFA date: May 1, 2027"
_AFTER = re.compile(_NAME + r"\s*" + _KIND + r"\s*(?:,|:|–|-)?\s*(?:of|is|for|on|to|set for|remains|was set as)?\s*"
                    + _DATE, re.IGNORECASE)
# "a February 28, 2027, Prescription Drug User Fee Act (“PDUFA”) goal date", "the March 16, 2027 PDUFA goal date"
_BEFORE = re.compile(_DATE + r",?\s*" + _NAME + r"\s*" + _KIND, re.IGNORECASE)
_TAG = re.compile(r"(?s)<[^>]+>")
_JUNK = re.compile(r"(?is)<(script|style)\b.*?</\1>")
_TICKER = re.compile(r"\(([A-Z][A-Z0-9.\-]{0,6})(?:,\s*[A-Z0-9.\-, ]+)?\)\s+\(CIK")


def home() -> Path:
    p = config.home() / "fdadates"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------- pure ----------
def text_of(html: str) -> str:
    return re.sub(r"\s+", " ", unescape(_TAG.sub(" ", _JUNK.sub(" ", html)))).replace("\xa0", " ")


def _iso(mon: str, day: str, year: str) -> str | None:
    m = next((i for i, name in enumerate(_MONTHS) if name.startswith(mon.lower()[:3])), None)
    try:
        return date(int(year), m + 1, int(day)).isoformat() if m is not None else None
    except ValueError:
        return None


def dates_in(text: str, filed: str) -> list[dict]:
    """Decision dates the text ties to "PDUFA": each explicit calendar date that lies after ``filed`` and within
    MAX_AHEAD days, once, in order of first appearance, with the words around it."""
    f0 = date.fromisoformat(filed)
    out: dict[str, dict] = {}
    for rx in (_AFTER, _BEFORE):
        for m in rx.finditer(text):
            g = m.groups()
            d = _iso(*g[-3:]) if rx is _AFTER else _iso(*g[:3])
            if not d or d in out:
                continue
            ahead = (date.fromisoformat(d) - f0).days
            if 0 < ahead <= MAX_AHEAD:
                out[d] = {"date": d, "at": m.start(),
                          "words": text[max(0, m.start() - 220):m.end() + 60].strip()}
    return sorted(out.values(), key=lambda x: x["at"])


def ticker_of(display: str) -> str | None:
    """The ticker in the search's company line: "Cogent Biosciences, Inc.  (COGT)  (CIK 0001622229)"."""
    m = _TICKER.search(display or "")
    return m.group(1) if m else None


def events(mentions: list[dict]) -> list[dict]:
    """One event a company and a date, from every mention read: when it was first named (known from the next
    day), when it was last named, how often, and the words of the first mention."""
    by: dict[tuple[str, str], dict] = {}
    for m in sorted(mentions, key=lambda m: (m["filed"], m["id"])):
        k = (m["cik"], m["date"])
        e = by.get(k)
        if e is None:
            by[k] = {"cik": m["cik"], "t": m.get("t"), "company": m.get("company"), "date": m["date"],
                     "first": m["filed"], "last": m["filed"], "n": 1, "words": m["words"], "url": m["url"]}
        else:
            e["last"], e["n"] = m["filed"], e["n"] + 1
            e["t"] = m.get("t") or e["t"]
    return sorted(by.values(), key=lambda e: (e["date"], e["cik"]))


def current(evs: list[dict], asof: str, horizon: int | None = None) -> list[dict]:
    """The decisions still ahead of ``asof`` that a company has named in a filing of the last STALE days, the
    soonest first. A date the company stopped repeating (an extension gives a new one) is left out."""
    a = date.fromisoformat(asof)
    out = [e for e in evs if e["date"] >= asof and e["first"] < asof
           and (a - date.fromisoformat(e["last"])).days <= STALE
           and (horizon is None or (date.fromisoformat(e["date"]) - a).days <= horizon)]
    return sorted(out, key=lambda e: (e["date"], e["t"] or ""))


# ---------- reading ----------
def _ua() -> str:
    import os
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        raise SystemExit("SEC EDGAR requires a User-Agent with contact details.\n"
                         "  export SEC_USER_AGENT='Your Name your@email.com'")
    return ua


def search(start: str, end: str, fetch=net.fetch) -> list[dict]:
    """Every 8-K document that says "PDUFA" filed in [start, end]: id, cik, company line, filing date, items."""
    out, frm = [], 0
    while True:
        body = json.loads(fetch(SEARCH.format(start=start, end=end, frm=frm), user_agent=_ua(), ttl=6 * 3600).body)
        hits = (body.get("hits") or {}).get("hits") or []
        for h in hits:
            s = h.get("_source") or {}
            if ":" not in h.get("_id", "") or not s.get("ciks"):
                continue
            out.append({"id": h["_id"], "cik": str(int(s["ciks"][0])), "company": (s.get("display_names") or [""])[0],
                        "filed": s.get("file_date"), "items": s.get("items") or [], "form": s.get("form")})
        frm += PAGE
        if len(hits) < PAGE or frm >= 10000:
            return out


def doc_url(hit: dict) -> str:
    adsh, name = hit["id"].split(":", 1)
    return DOC.format(cik=hit["cik"], adsh=adsh.replace("-", ""), name=quote(name))


def mentions_path() -> Path:
    return home() / "mentions.jsonl"


def read_mentions(p: Path | None = None) -> list[dict]:
    p = p or mentions_path()
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def collect(first_year: int, last_year: int, fetch=net.fetch, log=print, p: Path | None = None) -> dict:
    """Search each year, read each document not read before, and append what it names. A document with no date is
    remembered too (``date`` None), so a second run reads only what is new."""
    p = p or mentions_path()
    seen = {m["id"] for m in read_mentions(p)}
    n_docs = n_dates = failed = 0
    with p.open("a") as fh:
        for y in range(first_year, last_year + 1):
            for half in ((f"{y}-01-01", f"{y}-06-30"), (f"{y}-07-01", f"{y}-12-31")):
                if half[0] > today():
                    continue
                for hit in search(*half, fetch=fetch):
                    if hit["id"] in seen or not hit["filed"]:
                        continue
                    seen.add(hit["id"])
                    url = doc_url(hit)
                    try:
                        text = text_of(fetch(url, user_agent=_ua(), ttl=365 * 86400).body.decode("utf-8", "replace"))
                    except Exception:  # noqa: BLE001 - one unreadable document must not stop the year
                        failed += 1
                        continue
                    got = dates_in(text, hit["filed"])
                    base = {"id": hit["id"], "cik": hit["cik"], "t": ticker_of(hit["company"]),
                            "company": hit["company"].split("  (")[0].strip(), "filed": hit["filed"],
                            "items": hit["items"], "url": url, "reader": READER}
                    for g in got or [{"date": None, "words": None}]:
                        fh.write(json.dumps({**base, "date": g["date"], "words": g["words"]}, sort_keys=True) + "\n")
                    n_docs += 1
                    n_dates += len(got)
            if log:
                log(f"  {y}: {n_docs} documents read so far, {n_dates} dates named, {failed} not read")
    return {"documents": n_docs, "dates": n_dates, "failed": failed}


def library_path() -> Path:
    return home() / "events.json"


def build(p: Path | None = None) -> list[dict]:
    evs = events([m for m in read_mentions() if m.get("date")])
    (p or library_path()).write_text(json.dumps(evs, sort_keys=True))
    return evs


def load(p: Path | None = None) -> list[dict]:
    p = p or library_path()
    return json.loads(p.read_text()) if p.exists() else []


# ---------- the command ----------
def tested() -> dict:
    """U1a, U2a and U3a as the ledger records them: each verdict, and U3a's groups on 2024-2026."""
    try:
        from brain.research import run
        rows = [r for r in run.verdicts() if r.get("kind") == "fda"]
    except Exception:  # noqa: BLE001 - a card without verdicts says so
        return {}
    out = {r["id"]: r["verdict"].split(":")[0] for r in rows}
    u3 = next((r for r in rows if r["id"] == "U3a"), None)
    out["groups"] = ((u3 or {}).get("metrics") or {}).get("groups") or {}
    return out


def setups(evs: list[dict], series: dict) -> dict[str, dict]:
    """What is known at the latest close of each event's stock: its usual two-session move against SPY (sd2) and its
    median dollar volume over the last 60 sessions, with its group (brain/research/fdatest2.py)."""
    from brain.research import fdatest2 as f2
    out = {}
    for t in sorted({e["t"] for e in evs if e.get("t")}):
        if t not in series:
            continue
        cal, ex, dollar = series[t]
        last = np.flatnonzero(np.isfinite(dollar))
        if not len(last):
            continue
        n = int(last[-1]) + 1
        dv = f2.dollar_volume(dollar, n)
        out[t] = {"asof": str(cal[n - 1]), "sd2": f2.usual_move(ex, n), "dv": dv, "group": f2.group_of(dv)}
    return out


def _money(x: float) -> str:
    return f"${x / 1e9:.1f}B" if x >= 1e9 else f"${x / 1e6:.1f}M" if x >= 1e6 else f"${x / 1e3:.0f}K"


def setup_line(st: dict | None, tests: dict) -> str:
    if not st:
        return "      no prices in the bank (python -m brain ingest TICKER --skip sec filings news)"
    sd = f"usual two-session move {st['sd2'] * 100:.1f}%" if st.get("sd2") else "under a year of prices"
    if not st.get("group"):
        return f"      {sd}; too few sessions with volume to place it"
    g = (tests.get("groups") or {}).get(st["group"])
    rec = (f"; {st['group'].split(' (')[0]} stocks across their decision, 2024-2026 ({g['n']}): median "
           f"{g['median'] * 100:+.1f}%, {g['rose'] * 100:.0f}% rose, {g['fell20'] * 100:.0f}% fell 20%+ (U3a "
           f"{tests.get('U3a', 'not run')})") if g else ""
    return f"      trades {_money(st['dv'])} a day, {st['group']}; {sd}{rec}"


def calendar_lines(evs: list[dict], asof: str, days: int = 90, sets: dict | None = None,
                   tests: dict | None = None) -> list[str]:
    cur = current(evs, asof, days)
    if not cur:
        return [f"No decision date in the next {days} days is on file (python -m brain fdadates read, then build)."]
    tests = tests or {}
    L = [f"FDA decisions due in the next {days} days, as each company announced them in an 8-K ({len(cur)}):"]
    for e in cur:
        left = (date.fromisoformat(e["date"]) - date.fromisoformat(asof)).days
        L.append(f"  {e['date']} (in {left} days)  {e['t'] or '?':<6} {e['company'] or ''}: first named {e['first']}, "
                 f"last {e['last']}, in {e['n']} filing{'s' if e['n'] != 1 else ''}")
        if sets is not None:
            L.append(setup_line(sets.get(e["t"]), tests))
    L.append("Tested (research/RESULTS.md), from the close before the date to the close after, against SPY: U1a "
             f"{tests.get('U1a', 'PASS')}, across such dates stocks fell more than usual on average (2024-2026: mean "
             "-2.88%, median -0.42%, 45% rose), a lean carried by a few large falls. U3a "
             f"{tests.get('U3a', 'PASS')}: the lean is in the thinly traded stocks (under $5M a day); the others showed "
             "none. Both are a group's record, not a call on one company. U2a "
             f"{tests.get('U2a', 'FAIL')}: a decision moves a stock several of its usual moves, but the declared "
             "range ran narrow (its 9-in-10 range held 84.8%), so no range is quoted. A date may have been moved by a "
             "release never filed on an 8-K: check the last time it was named (docs/FDADATES.md).")
    return L


def show_lines(evs: list[dict], ticker: str) -> list[str]:
    mine = [e for e in evs if (e["t"] or "").upper() == ticker.upper()]
    if not mine:
        return [f"{ticker}: no decision date read from its 8-Ks"]
    L = [f"{ticker}: FDA decision dates it named in its 8-Ks"]
    for e in sorted(mine, key=lambda e: e["first"]):
        L.append(f"  {e['date']}: first named {e['first']}, last {e['last']} ({e['n']} filings)  {e['url']}")
        L.append(f"      \"...{(e['words'] or '')[-260:]}\"")
    return L


def forward(evs: list[dict], series: dict, asof: str) -> list[dict]:
    """Every decision from FORWARD whose window has closed by ``asof``: its move from the close before the date to
    the close after it and the stock's own usual two sessions, both against SPY (U1a's measure, kept live), with
    the stock's dollar-volume group at the close before (U3a's)."""
    from brain.research import fdatest
    from brain.research import fdatest2 as f2
    out = []
    for e in evs:
        if not (FORWARD <= e["date"] < asof) or e.get("t") not in series:
            continue
        cal, ex, dollar = series[e["t"]]
        for r in fdatest.stock_rows(cal, ex, [e], "U1a"):
            d = int(np.searchsorted(cal, e["date"]))
            r["group"] = f2.group_of(f2.dollar_volume(dollar, d))
            out.append(r)
    return sorted(out, key=lambda r: r["date"])


def score_lines(rows: list[dict]) -> list[str]:
    if not rows:
        return [f"No decision from {FORWARD} on has closed its window yet."]
    mv = np.array([r["move"] for r in rows])
    val = np.array([r["value"] for r in rows])
    L = [f"Forward record from {FORWARD}: {len(rows)} decisions closed. From the close before each date to the close "
         f"after it: mean {mv.mean() * 100:+.2f}% against SPY, median {np.median(mv) * 100:+.2f}%, {np.mean(mv > 0) * 100:.0f}% "
         f"rose; {val.mean() * 100:+.2f} points worse than each stock's usual two sessions. (U1a on 2024-2026: -2.88%, "
         f"median -0.42%, 45% rose.)"]
    groups = sorted({r.get("group") for r in rows if r.get("group")})
    for g in groups:
        m = np.array([r["move"] for r in rows if r.get("group") == g])
        L.append(f"  {g}: {len(m)}, mean {m.mean() * 100:+.2f}%, median {np.median(m) * 100:+.2f}%, "
                 f"{np.mean(m > 0) * 100:.0f}% rose")
    if groups:
        L.append("  (U3a on 2024-2026: thin median -6.76%, 27% rose; middling +0.20%, 51%; deep -0.08%, 48%.)")
    for r in rows[-10:]:
        L.append(f"  {r['date']} {r['t']:<6} {r['move'] * 100:+.1f}% (its usual {r['own'] * 100:+.1f}%)"
                 + (f", {r['group'].split(' (')[0]}" if r.get("group") else ""))
    if len(rows) < MIN_FORWARD:
        L.append(f"Under {MIN_FORWARD} decisions this record says nothing yet, either way.")
    return L


def _cmd(a) -> int:
    if a.action == "read":
        res = collect(a.first, a.last or int(today()[:4]))
        print(f"read {res['documents']} documents: {res['dates']} dates named, {res['failed']} not read ({mentions_path()})")
        return 0
    if a.action == "build":
        evs = build()
        print(f"{len(evs)} dated events of {len({e['cik'] for e in evs})} companies written to {library_path()}")
        return 0
    evs = load()
    if a.action == "score":
        from brain.bank import Bank
        from brain.research import fdatest2
        ser = fdatest2.series_from_bank(Bank(), {e["t"] for e in evs if e.get("t") and e["date"] >= FORWARD})
        print("\n".join(score_lines(forward(evs, ser, today()))))
        return 0
    if a.action == "calendar":
        from brain.bank import Bank
        from brain.research import fdatest2
        cur = current(evs, today(), a.days)
        ser = fdatest2.series_from_bank(Bank(), {e["t"] for e in cur if e.get("t")})
        print("\n".join(calendar_lines(evs, today(), a.days, setups(cur, ser), tested())))
    else:
        for t in a.tickers:
            print("\n".join(show_lines(evs, t)))
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("fdadates", help="FDA decision dates as companies announced them in their 8-Ks: a calendar of "
                                        "large moves whose day is known ahead")
    p.add_argument("action", choices=["read", "build", "calendar", "show", "score"])
    p.add_argument("tickers", nargs="*")
    p.add_argument("--from", dest="first", type=int, default=2011)
    p.add_argument("--to", dest="last", type=int, default=None)
    p.add_argument("--days", type=int, default=90)
    p.set_defaults(fn=_cmd)
