"""Short interest: how many shares of each stock were sold short, twice a month, as FINRA publishes it.

FINRA posts one file per settlement date (the 15th and the last business day of a month, or the business day
before when that is a holiday) with every equity's short position; exchange-listed stocks are in them since June
2021. A file appears about seven business days after its settlement date. Here a figure counts as public ``LAG``
calendar days after its settlement date (14: never earlier than FINRA's own schedule), so a reading at a close
uses nothing that was not yet out.

Only a position per stock is read: the shares short, the average daily volume FINRA sets beside it and its days
to cover. No person and no firm is in the data. The files are fetched two a second at most, with the web client's name;
the rows of the wanted symbols are kept under ``<home>/shortinterest/`` (outside git).

  python -m brain shortinterest collect [--from 2021-06-15] [--to YYYY-MM-DD]
  python -m brain shortinterest show TICKER
"""
from __future__ import annotations

import csv
import io
import json
import re
from datetime import date, timedelta

import numpy as np

from brain import config
from brain.net import FetchError, fetch

URL = "https://cdn.finra.org/equity/otcmarket/biweekly/shrt{d}.csv"
SOURCE = "FINRA Equity Short Interest"
FIRST = "2021-06-15"        # the first file that holds exchange-listed stocks
LAG = 14                    # calendar days from a settlement date to the day its figure counts as public
STEP_BACK = 3               # a settlement date that is a holiday: try this many business days before it


def _key(sym: str) -> str:
    """One spelling for a symbol whatever the source writes between its parts (BRK.B, BRK-B, BRK/B)."""
    return re.sub(r"[^A-Z0-9]", "", sym.upper())


def _business(d: date) -> date:
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def settlements(first: str, last: str) -> list[str]:
    """The settlement dates a file may exist for: each month's 15th and last day, moved back to a weekday."""
    a, b = date.fromisoformat(first), date.fromisoformat(last)
    out, y, m = [], a.year, a.month
    while date(y, m, 1) <= b:
        ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        for d in (_business(date(y, m, 15)), _business(date(ny, nm, 1) - timedelta(days=1))):
            if a <= d <= b:
                out.append(d.isoformat())
        y, m = ny, nm
    return out


def parse(body: bytes) -> dict[str, tuple[float, float, float]]:
    """symbol key -> (shares short, average daily volume, days to cover). Newer files quote every field."""
    rows = csv.reader(io.StringIO(body.decode("utf-8", "replace")), delimiter="|", quotechar='"')
    head = next(rows, None)
    if not head:
        return {}
    col = {h.strip(): i for i, h in enumerate(head)}
    need = ("symbolCode", "currentShortPositionQuantity", "averageDailyVolumeQuantity", "daysToCoverQuantity")
    if any(k not in col for k in need):
        return {}

    def num(r, k):
        try:
            return float(r[col[k]])
        except (ValueError, IndexError):
            return float("nan")
    out = {}
    for r in rows:
        if len(r) <= col["symbolCode"] or not r[col["symbolCode"]]:
            continue
        out[_key(r[col["symbolCode"]])] = (num(r, need[1]), num(r, need[2]), num(r, need[3]))
    return out


def read(settle: str) -> tuple[str, dict] | None:
    """The file of one settlement date (or of the business day before it, when that day was a holiday).
    None when FINRA has not posted it."""
    d = date.fromisoformat(settle)
    for _ in range(STEP_BACK + 1):
        try:
            r = fetch(URL.format(d=d.strftime("%Y%m%d")), ttl=365 * 86400)
        except FetchError as e:
            if "HTTP 403" not in str(e) and "HTTP 404" not in str(e):
                raise
            d = _business(d - timedelta(days=1))
            continue
        got = parse(r.body)
        if got:
            return d.isoformat(), got
        d = _business(d - timedelta(days=1))
    return None


def _dir():
    p = config.home() / "shortinterest"
    p.mkdir(parents=True, exist_ok=True)
    return p


def collect(symbols: list[str], first: str = FIRST, last: str | None = None, log=print) -> dict:
    """Read every settlement date's file from ``first`` to ``last`` and keep the rows of ``symbols``.
    Dates already kept are not fetched again."""
    last = last or date.today().isoformat()
    rows_p, done_p = _dir() / "positions.csv", _dir() / "done.json"
    done = json.loads(done_p.read_text()) if done_p.exists() else {}
    want = {_key(s): s for s in symbols}
    added = missing = 0
    for s in settlements(first, last):
        if s in done:
            continue
        got = read(s)
        if got is None:
            missing += 1
            if log:
                log(f"  {s}: not posted")
            continue
        d, table = got
        with rows_p.open("a", newline="") as fh:
            w = csv.writer(fh)
            n = 0
            for k, sym in want.items():
                if k in table:
                    sh, adv, dtc = table[k]
                    w.writerow([d, sym, sh, adv, dtc])
                    n += 1
        done[s] = {"file": d, "rows": n}
        done_p.write_text(json.dumps(done, sort_keys=True))
        added += 1
        if log:
            log(f"  {s}: {n} of {len(want)} symbols")
    return {"read": added, "not_posted": missing, "kept": len(done)}


def load() -> dict[str, dict[str, np.ndarray]]:
    """symbol -> {"settle": dates, "short", "adv", "dtc"}, by settlement date (a date read twice counts once)."""
    p = _dir() / "positions.csv"
    out: dict[str, dict] = {}
    if not p.exists():
        return {}
    with p.open(newline="") as fh:
        for d, sym, sh, adv, dtc in csv.reader(fh):
            out.setdefault(sym, {})[d] = (float(sh), float(adv), float(dtc))
    res = {}
    for sym, by in out.items():
        ds = sorted(by)
        a = np.array([by[d] for d in ds], float)
        res[sym] = {"settle": np.array(ds), "short": a[:, 0], "adv": a[:, 1], "dtc": a[:, 2]}
    return res


def public_on(settle: str) -> str:
    """The first day a settlement date's figure counts as known."""
    return (date.fromisoformat(settle) + timedelta(days=LAG)).isoformat()


def cmd(a) -> int:
    if a.action == "collect":
        from brain import shocks
        syms = [t.upper() for t in a.tickers] or shocks.universe_tickers()
        res = collect(syms, a.first, a.last, log=lambda m: print(m, flush=True))
        print(f"{res['read']} files read, {res['not_posted']} not posted; {res['kept']} settlement dates kept "
              f"for {len(syms)} symbols ({SOURCE})")
        return 0
    got = load().get(a.tickers[0].upper()) if a.tickers else None
    if not got:
        print("nothing kept: run python -m brain shortinterest collect")
        return 1
    print(f"{a.tickers[0].upper()}: shares short by settlement date ({SOURCE}); public {LAG} days later")
    for i in range(max(0, len(got["settle"]) - 12), len(got["settle"])):
        print(f"  {got['settle'][i]}  {got['short'][i]:>14,.0f} short   {got['dtc'][i]:6.2f} days to cover")
    return 0


def add_cli(sub) -> None:
    s = sub.add_parser("shortinterest", help="shares sold short per stock, twice a month (FINRA's public files)")
    s.add_argument("action", choices=["collect", "show"])
    s.add_argument("tickers", nargs="*", help="collect: default every ticker of the scan's universes")
    s.add_argument("--from", dest="first", default=FIRST)
    s.add_argument("--to", dest="last", default=None)
    s.set_defaults(fn=cmd)
