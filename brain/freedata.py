"""Free market history the bank lacked: past option quotes, analysts' estimates, and prices of companies that are gone
(docs/FREEDATA.md).

The source is a public set of databases kept by one contributor on DoltHub (``post-no-preference/options``,
``earnings`` and ``stocks``; CC BY-SA 4.0, the facts stated to be in the public domain). ``pull`` copies them with the
``dolt`` program, the way the site means bulk reading to be done; ``build`` turns the tables into arrays this engine
reads, one file per month of option quotes. Everything lives under ``var/free/`` (outside git): nothing of it is
published.

What it holds, as checked on 2026-12-27: option quotes from 2019-02 (weekly at first, then three days a week, then every
weekday) for about 1,500 stocks a day, the S&P 500, 400 and 600, at four expiries of which the nearest is one to three
weeks out; estimates weekly from 2017-09 for about 4,200 stocks; raw daily closes from 2011 for 22,000 symbols, gone ones
included. A snapshot dated on a weekend is Friday's close (``session``).

Nothing here is a signal, and nothing here trades.
"""
from __future__ import annotations

import io
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from brain import config

OWNER = "post-no-preference"
REPOS = ("options", "earnings", "stocks")
RELEASE = "https://github.com/dolthub/dolt/releases/latest/download/dolt-linux-amd64.tar.gz"
FIRST = "2019-02"
EPOCH = date(1970, 1, 1)
PAIR = ("day", "sym", "exp", "strike", "cbid", "cask", "pbid", "pask", "vol")


def home() -> Path:
    return config.home() / "free"


def daynum(iso: str) -> int:
    return (date.fromisoformat(iso) - EPOCH).days


def iso(n: int) -> str:
    return (EPOCH + timedelta(days=int(n))).isoformat()


def session(day: np.ndarray, sessions: np.ndarray) -> np.ndarray:
    """The last trading session (a day number of the sorted ``sessions``) on or before each snapshot's day."""
    j = np.searchsorted(sessions, day, side="right") - 1
    return np.where(j >= 0, sessions[np.clip(j, 0, None)], -1)


# ---------- the dolt program ----------
def dolt() -> Path:
    p = home() / "bin" / "dolt"
    if not p.exists():
        raise SystemExit(f"no dolt program at {p}: download {RELEASE} and put its bin/dolt there")
    return p


def _env() -> dict:
    return {**os.environ, "DOLT_ROOT_PATH": str(home() / "dolt")}


def pull(repos=REPOS, log=print) -> None:
    """Copy each database (its latest state only), or bring a copy up to date."""
    root = home() / "dolt"
    root.mkdir(parents=True, exist_ok=True)
    for r in repos:
        have = (root / r / ".dolt").exists()
        log(f"{'updating' if have else 'copying'} {OWNER}/{r}")
        args = ["pull"] if have else ["clone", "--depth", "1", f"{OWNER}/{r}"]
        subprocess.run([str(dolt()), *args], cwd=root / r if have else root, env=_env(), check=True,
                       stdout=subprocess.DEVNULL)


def rows(repo: str, sql: str, **kw):
    """One query's result as a DataFrame."""
    import pandas as pd
    p = subprocess.run([str(dolt()), "sql", "-r", "csv", "-q", sql], cwd=home() / "dolt" / repo, env=_env(),
                       capture_output=True, check=True)
    return pd.read_csv(io.BytesIO(p.stdout), keep_default_na=False, na_values=[""], **kw)


# ---------- option quotes: one file per month ----------
def months(first: str, last: str) -> list[str]:
    y, m = map(int, first.split("-"))
    out = []
    while f"{y:04d}-{m:02d}" <= last:
        out.append(f"{y:04d}-{m:02d}")
        y, m = y + m // 12, m % 12 + 1
    return out


def pairs(df) -> dict[str, np.ndarray]:
    """Call and put of one strike on one row. ``df`` has the option_chain columns; a side without a quote is NaN."""
    import pandas as pd
    key = ["date", "act_symbol", "expiration", "strike"]
    c = df[df["call_put"] == "Call"].drop(columns="call_put").set_index(key)
    p = df[df["call_put"] == "Put"].drop(columns="call_put").set_index(key)
    j = c.join(p, how="outer", lsuffix="_c", rsuffix="_p").reset_index()
    d = {"day": (pd.to_datetime(j["date"]) - pd.Timestamp(EPOCH)).dt.days.to_numpy(np.int32),
         "sym": j["act_symbol"].to_numpy(str), "exp": (pd.to_datetime(j["expiration"]) - pd.Timestamp(EPOCH)).dt.days.to_numpy(np.int32),
         "strike": j["strike"].to_numpy(np.float32), "cbid": j["bid_c"].to_numpy(np.float32),
         "cask": j["ask_c"].to_numpy(np.float32), "pbid": j["bid_p"].to_numpy(np.float32),
         "pask": j["ask_p"].to_numpy(np.float32),
         "vol": j["vol_c"].where(j["vol_c"].notna(), j["vol_p"]).to_numpy(np.float32)}
    return d


def month_path(m: str) -> Path:
    return home() / "options" / f"{m}.npz"


def export_month(m: str) -> int:
    y, k = map(int, m.split("-"))
    nxt = f"{y + k // 12:04d}-{k % 12 + 1:02d}-01"
    df = rows("options", "select date,act_symbol,expiration,strike,call_put,bid,ask,vol from option_chain "
              f"where date>='{m}-01' and date<'{nxt}'")
    p = month_path(m)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **pairs(df))
    tmp.replace(p)
    return len(df)


def load_month(m: str) -> dict[str, np.ndarray] | None:
    p = month_path(m)
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in PAIR}


# ---------- prices and estimates ----------
def export_prices(log=print) -> None:
    """Raw daily closes and volumes of every symbol, sorted by symbol and day, and the splits. Read a year at a time:
    the whole table in one query needs more memory than this machine has."""
    import pandas as pd
    first, last = (str(x)[:4] for x in rows("stocks", "select min(date) a, max(date) b from ohlcv").iloc[0])
    names: dict[str, int] = {}
    code, day, close, volume = [], [], [], []
    for y in range(int(first), int(last) + 1):
        df = rows("stocks", f"select act_symbol,date,close,volume from ohlcv where date>='{y}-01-01' and "
                  f"date<'{y + 1}-01-01'", dtype={"act_symbol": "category", "date": "category"})
        c = np.array([names.setdefault(str(s), len(names)) for s in df["act_symbol"].cat.categories], np.int32)
        d = np.array([daynum(str(s)[:10]) for s in df["date"].cat.categories], np.int32)
        code.append(c[df["act_symbol"].cat.codes.to_numpy()])
        day.append(d[df["date"].cat.codes.to_numpy()])
        close.append(pd.to_numeric(df["close"], errors="coerce").to_numpy(np.float32))
        volume.append(pd.to_numeric(df["volume"], errors="coerce").to_numpy(np.float32))
        log(f"  prices {y}: {len(df)} daily closes")
    code, day = np.concatenate(code), np.concatenate(day)
    syms = np.array(list(names))
    rank = np.argsort(np.argsort(syms))                       # names in alphabetical order, for one search each
    code = rank[code].astype(np.int32)
    o = np.lexsort((day, code))
    np.savez_compressed(home() / "prices.npz", syms=np.sort(syms), code=code[o], day=day[o],
                        close=np.concatenate(close)[o], volume=np.concatenate(volume)[o])
    log(f"{len(day)} daily closes of {len(syms)} symbols")
    s = rows("stocks", "select * from split")
    s.to_csv(home() / "splits.csv", index=False)
    log(f"{len(s)} splits")


def export_estimates(log=print) -> None:
    """Analysts' consensus sales and earnings per share, as they stood each week, a year at a time."""
    import pandas as pd
    for tab in ("sales_estimate", "eps_estimate"):
        first, last = (str(x)[:4] for x in rows("earnings", f"select min(date) a, max(date) b from {tab}").iloc[0])
        parts = []
        for y in range(int(first), int(last) + 1):
            parts.append(rows("earnings", f"select date,act_symbol,period,period_end_date,consensus,count from {tab} "
                              f"where date>='{y}-01-01' and date<'{y + 1}-01-01'",
                              dtype={"act_symbol": str, "period": "category"}))
        df = pd.concat(parts, ignore_index=True)
        end = pd.to_datetime(df["period_end_date"], errors="coerce")
        np.savez_compressed(home() / f"{tab}.npz",
                            day=(pd.to_datetime(df["date"]) - pd.Timestamp(EPOCH)).dt.days.to_numpy(np.int32),
                            sym=df["act_symbol"].to_numpy(str), period=df["period"].astype(str).to_numpy(str),
                            end=(end - pd.Timestamp(EPOCH)).dt.days.fillna(-1).to_numpy(np.int32),
                            consensus=pd.to_numeric(df["consensus"], errors="coerce").to_numpy(np.float64),
                            count=pd.to_numeric(df["count"], errors="coerce").to_numpy(np.float32))
        log(f"{len(df)} rows of {tab}")


class Prices:
    """Raw closes by symbol: ``of(t)`` gives (day numbers, closes)."""

    def __init__(self, p: Path | None = None):
        with np.load(p or home() / "prices.npz", allow_pickle=False) as z:
            self.syms, code, self.day, self.close = z["syms"], z["code"], z["day"], z["close"]
        self.at = np.r_[np.searchsorted(code, np.arange(len(self.syms))), len(code)]
        self.ix = {str(s): k for k, s in enumerate(self.syms)}

    def of(self, t: str) -> tuple[np.ndarray, np.ndarray] | None:
        k = self.ix.get(t)
        return None if k is None else (self.day[self.at[k]:self.at[k + 1]], self.close[self.at[k]:self.at[k + 1]])


def build(log=print, workers: int = 4, again: bool = False) -> None:
    """Every table as arrays; months already built are kept unless ``again`` (the last two are always rebuilt)."""
    last = str(rows("options", "select max(date) d from option_chain")["d"][0])[:7]
    ms = months(FIRST, last)
    todo = [m for m in ms if again or m in ms[-2:] or not month_path(m).exists()]
    with ThreadPoolExecutor(workers) as ex:
        for m, n in zip(todo, ex.map(export_month, todo)):
            log(f"  options {m}: {n} quotes")
    export_prices(log)
    export_estimates(log)


def _cmd(a) -> int:
    if a.action == "pull":
        pull()
    elif a.action == "build":
        build(again=a.again)
    else:
        have = sorted(p.stem for p in (home() / "options").glob("*.npz"))
        print(f"option quotes: {len(have)} months" + (f", {have[0]} to {have[-1]}" if have else "; run freedata pull, then build"))
        for n in ("prices.npz", "splits.csv", "sales_estimate.npz", "eps_estimate.npz"):
            p = home() / n
            print(f"{n}: " + (f"{p.stat().st_size / 1e6:.0f} MB" if p.exists() else "not built"))
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("freedata", help="free option quotes, analysts' estimates and prices of gone companies (docs/FREEDATA.md)")
    p.add_argument("action", choices=["pull", "build", "status"])
    p.add_argument("--again", action="store_true", help="rebuild every month")
    p.set_defaults(fn=_cmd)
