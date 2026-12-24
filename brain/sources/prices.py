"""Daily prices from Yahoo Finance's chart endpoint.

Unofficial and for personal research: Yahoo's terms forbid redistribution, so the
CSV snapshots stay in the gitignored home directory and are never committed.

``close`` is adjusted for splits only; ``adjclose`` for splits and dividends
(use it for returns). Both are back-adjusted to today's share basis.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import pandas as pd

from brain import series
from brain.bank import Fact
from brain.net import fetch

CHART = ("https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
         "?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit&includeAdjustedClose=true")


FILLED = "Yahoo's regular-session price: its daily bar came with a blank close"


def _fill_blank_close(df: pd.DataFrame, meta: dict, off: int, now: float) -> bool:
    """On some nights Yahoo serves the latest daily bar with its open, high, low and volume but a blank close, and
    the close itself only as the chart's ``regularMarketPrice`` (2026-12-22 and 12-23: a third of all stocks; where
    both were there, 260 of 265 agreed to 0.005%). Put that price in the blank, in ``df`` itself, only when it is
    that bar's close: the bar is the latest one and traded, no other row gives the day a close, the price is of the
    same date, that session is over, and the price lies within the day's high and low. True when it was put there."""
    px, at = meta.get("regularMarketPrice"), meta.get("regularMarketTime")
    if not len(df) or not px or not at or px <= 0:
        return False
    local = lambda t: datetime.fromtimestamp(t + off, timezone.utc).strftime("%Y-%m-%d")  # noqa: E731
    k, day = df.index[-1], df["date"].iloc[-1]
    hi, lo = df.at[k, "high"], df.at[k, "low"]
    if pd.notna(df.at[k, "close"]) or df.loc[df["date"] == day, "close"].notna().any() or local(at) != day:
        return False
    if pd.isna(hi) or pd.isna(lo) or not lo * 0.999 <= px <= hi * 1.001:
        return False
    # The chart names the current session, or the next one once Yahoo has moved on. In the first case the price must
    # be from the end of that session or later: an earlier one can be a delayed quote, not the close.
    reg = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
    if not reg.get("start") or not reg.get("end") or local(reg["start"]) < day:
        return False
    if local(reg["start"]) == day and (now < reg["end"] or at < reg["end"]):
        return False
    df.loc[k, ["close", "adjclose"]] = float(px)       # the latest bar's adjusted close is its close
    return True


def parse_chart(data: dict, now: float | None = None) -> tuple[pd.DataFrame, list[tuple[str, float]], dict]:
    res = data["chart"]["result"][0]
    meta = res["meta"]
    off = int(meta.get("gmtoffset", 0))
    ts = res.get("timestamp") or []
    q = (res.get("indicators", {}).get("quote") or [{}])[0]
    if not ts or "close" not in q:   # a symbol with no bars (delisted, suspended): an empty frame, not an error
        empty = pd.DataFrame(columns=["date", "open", "high", "low", "close", "adjclose", "volume"])
        return empty, [], {k: meta.get(k) for k in ("currency", "exchangeName", "instrumentType", "longName",
                                                   "exchangeTimezoneName")}
    adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose") or q["close"]
    df = pd.DataFrame({
        "date": [datetime.fromtimestamp(t + off, timezone.utc).strftime("%Y-%m-%d") for t in ts],
        "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
        "adjclose": adj, "volume": q["volume"],
    })
    now = time.time() if now is None else now
    filled = _fill_blank_close(df, meta, off, now)
    df = df.dropna(subset=["close", "adjclose"]).drop_duplicates("date", keep="last").reset_index(drop=True)
    # Drop today's bar while the session is still open: it is not a close yet.
    reg = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
    if len(df) and reg and reg.get("start", 0) <= now < reg.get("end", 0):
        today = datetime.fromtimestamp(reg["start"] + off, timezone.utc).strftime("%Y-%m-%d")
        if df["date"].iloc[-1] == today:
            df = df.iloc[:-1]
    splits = []
    for s in (res.get("events") or {}).get("splits", {}).values():
        d = datetime.fromtimestamp(int(s["date"]) + off, timezone.utc).strftime("%Y-%m-%d")
        splits.append((d, float(s["numerator"]) / float(s["denominator"])))
    splits.sort()
    keep = {k: meta.get(k) for k in ("currency", "exchangeName", "instrumentType", "longName", "exchangeTimezoneName")}
    if filled:
        keep["last_close_from"] = FILLED         # kept with the snapshot, so a filled close can be told from a real one
    return df, splits, keep


TTL = 6 * 3600  # how long a fetched chart body is reused; the watch loop passes a shorter one
SOURCE_NAME = "Yahoo Finance chart API (unofficial)"   # every snapshot this module writes names it


def fetch_daily(symbol: str, start: str = "2000-01-01", ttl: float = TTL):
    p1 = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp())
    p2 = (int(time.time()) // 86400 + 1) * 86400  # next UTC midnight: same URL all day, so the cache works
    url = CHART.format(sym=symbol.upper(), p1=p1, p2=p2)
    r = fetch(url, ttl=ttl)
    # Judge "session still open" at the time the body was fetched, not now: a body cached at midday and
    # re-read after the close still holds that midday bar, which is not a close.
    fetched = datetime.fromisoformat(r.fetched_at.replace("Z", "+00:00")).timestamp()
    df, splits, meta = parse_chart(json.loads(r.body), now=fetched)
    if df.empty:
        raise ValueError(f"no price rows for {symbol}")
    return df, splits, meta, r


def ingest(symbol: str, start: str = "2000-01-01", ttl: float = TTL) -> list[Fact]:
    """The daily bars and splits as facts. ``ttl``: seconds a cached chart body is reused (the watch
    loop re-reads every 15 minutes so a close can alert soon after the session ends)."""
    df, splits, meta, r = fetch_daily(symbol, start, ttl)
    sha = series.store(df)
    src = {"name": SOURCE_NAME, "url": f"https://finance.yahoo.com/quote/{symbol.upper()}/history"}
    out = [Fact(entity=symbol, attr="series.price_daily", value=sha, as_of=df["date"].iloc[-1],
                known_at=df["date"].iloc[-1], tier="market", source=src,
                context={"rows": len(df), "first": df["date"].iloc[0], "last": df["date"].iloc[-1],
                         "basis": "close=split-adjusted; adjclose=split+dividend-adjusted, today's share basis",
                         "splits": [[d, r_] for d, r_ in splits], **{k: v for k, v in meta.items() if v}},
                retrieved_at=r.fetched_at)]
    for d, ratio in splits:
        out.append(Fact(entity=symbol, attr="split", value=ratio, as_of=d, known_at=d, tier="market",
                        source=src, retrieved_at=r.fetched_at))
    return out
