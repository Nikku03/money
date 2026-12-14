"""The wider information: what was public about a company at a close, beyond its own price.

Six kinds of reading, each point-in-time (a reading at a close uses only what was public by then):

  accounts        SEC XBRL company facts, each figure from the day its filing was filed: the last twelve months'
                  profit, sales and operating cash, the balance sheet, the shares outstanding. Against the price:
                  earnings, book and sales yields. Alone: profit on assets, sales growth, the change in the share
                  count over a year (dilution), debts over assets, profit not backed by cash (accruals).
  filings         the company's own flow at the SEC, by the scan's rule (``shocks.filings``): 8-K news in the last
                  21 sessions, papers to sell securities in the last 126, sessions since its last results.
  insiders        open-market purchases and sales by its officers and directors (Forms 4 and 5), in dollars, filed
                  in the last 63 sessions. Insiders appear in their public role only.
  short interest  the shares sold short (FINRA, twice a month, counted as public 14 days after the settlement
                  date): against the shares outstanding, in days of trading to cover, and its change over a month.
  drivers         how one thing moves another, from outside: for oil, Treasuries, the dollar, gold and bitcoin,
                  the stock's tie to the driver over the last 250 sessions (the slope of its daily move against
                  the market on the driver's) times the driver's move over the last five. In the stock's own
                  usual five sessions, set against how large such pulls have been over the last 250 sessions.
  neighbours      how one stock moves another: the five-session move against the market of its industry (the
                  same SEC industry code, three digits, else two), and of its ten partners (the stocks whose
                  daily moves against the market went with its own over the 250 sessions to the last month-end).

Nothing here is a tested signal: the chain's links (L1), the ripples (R1b-R1d), the customer read-through (C1) and
the quality tilt (T1a) FAILED in this repo. These are inputs for a learner to be tested, not beliefs.
"""
from __future__ import annotations

from datetime import date

import numpy as np

from brain import events, shocks
from brain.sources import insiders, sec, shortinterest

NET_INCOME = ("us-gaap:NetIncomeLoss", "us-gaap:ProfitLoss", "us-gaap:NetIncomeLossAvailableToCommonStockholdersBasic")
REVENUE = ("us-gaap:Revenues", "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax", "us-gaap:SalesRevenueNet",
           "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax", "us-gaap:SalesRevenueGoodsNet")
CASH_FLOW = ("us-gaap:NetCashProvidedByUsedInOperatingActivities",)
ASSETS = ("us-gaap:Assets",)
EQUITY = ("us-gaap:StockholdersEquity", "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")
LIABILITIES = ("us-gaap:Liabilities",)
SHARES = ("dei:EntityCommonStockSharesOutstanding", "us-gaap:CommonStockSharesOutstanding")

YEAR = (350, 380)           # days in a fiscal year's figure
NEAR = 10                   # days two period ends may differ and still be the same period a year apart
SHARES_FRESH = 200          # a share count older than this at a filing day is not used
STALE = 250                 # accounts whose last balance sheet is older than this at a close are not read
NEWS, OFFER, REPORT_CAP = 21, 126, 80
INSIDER = 63                # sessions (about 90 days), as signals.INSIDER_DAYS
SHORT_STALE = 45            # days after its public day that a short-interest figure is no longer read
TIE, TIE_MIN = 250, 200     # sessions behind a tie to a driver, and how many it needs
USUAL = 60                  # sessions behind a stock's usual daily move
PARTNERS = 10
DRIVERS = (("CL=F", "oil"), ("IEF", "rates"), ("DX-Y.NYB", "dollar"), ("GC=F", "gold"), ("BTC-USD", "bitcoin"))

ACCOUNTS = ("ey", "by", "sy", "roa", "grow", "dil", "lev", "acc")
FILINGS = ("k8", "offer", "since")
INSIDERS = ("insbuy", "inssell")
SHORTS = ("si", "dtc", "sich")
PULLS = tuple("pull_" + n for _, n in DRIVERS)
NEIGHBOURS = ("ind5", "par5")
COLS = (*ACCOUNTS, *FILINGS, *INSIDERS, *SHORTS, *PULLS, *NEIGHBOURS)
SOURCES = {
    "accounts": "SEC EDGAR XBRL company facts (data.sec.gov/api/xbrl/companyfacts)",
    "filings": "SEC EDGAR filing lists (data.sec.gov/submissions)",
    "insiders": "SEC Insider Transactions Data Sets and Forms 4",
    "short interest": shortinterest.SOURCE + " (cdn.finra.org/equity/otcmarket/biweekly)",
    "drivers": "Yahoo Finance chart API (unofficial): CL=F, IEF, DX-Y.NYB, GC=F, BTC-USD",
    "neighbours": "SEC industry codes and the bank's daily prices",
}


def _ord(d: str) -> int:
    return date.fromisoformat(d).toordinal()


# ---------- accounts ----------
def _entries(data: dict, tags, unit: str) -> list[tuple]:
    """(filed, start, end, value, rank) of every usable figure under ``tags``; a lower rank is a preferred tag."""
    out = []
    for rank, tag in enumerate(tags):
        ns, name = tag.split(":")
        for e in data.get("facts", {}).get(ns, {}).get(name, {}).get("units", {}).get(unit, []):
            try:
                if e["end"] <= e["filed"] and e.get("val") is not None:     # a period after its filing is an error
                    out.append((e["filed"], _ord(e["start"]) if e.get("start") else None, _ord(e["end"]),
                                float(e["val"]), rank))
            except (KeyError, ValueError, TypeError):
                continue
    return sorted(out, key=lambda x: x[0])


def _ttm(tab: dict) -> dict | None:
    """The last twelve months of a flow from the periods known: a year's figure at the latest period end, else
    the last fiscal year plus this year to date minus the same months a year before, else the last fiscal year.
    ``now`` and ``before`` are the latest period and the same period a year earlier (for growth)."""
    flows = {k: v for k, v in tab.items() if k[0] is not None}
    if not flows:
        return None
    E = max(e for _, e in flows)

    def before(end: int, dur: int):
        return next((v for (s, e), v in flows.items() if abs(end - e - 365) <= NEAR and abs((e - s) - dur) <= NEAR), None)
    here = sorted(((e - s, v, s) for (s, e), v in flows.items() if e == E), reverse=True)
    for dur, v, s in here:
        if YEAR[0] <= dur <= YEAR[1]:
            return {"ttm": v, "now": v, "before": before(E, dur)}
    dur, v, s = here[0]
    if dur < YEAR[0]:
        fy = next((val for (s2, e2), val in flows.items() if YEAR[0] <= e2 - s2 <= YEAR[1] and abs(s - e2 - 1) <= NEAR), None)
        p = before(E, dur)
        if fy is not None and p is not None:
            return {"ttm": fy + v - p, "now": v, "before": p}
    years = [(e2, e2 - s2, val) for (s2, e2), val in flows.items() if YEAR[0] <= e2 - s2 <= YEAR[1] and E - e2 <= YEAR[1]]
    if years:
        e2, d2, val = max(years)
        return {"ttm": val, "now": val, "before": before(e2, d2)}
    return None


def _split_factor(splits, day: int) -> float:
    """Shares counted on ``day`` times this are on today's share basis (every split after that day)."""
    f = 1.0
    for d, r in splits:
        if _ord(d) > day and r:
            f *= float(r)
    return f


def known_accounts(data: dict, splits=()) -> list[dict]:
    """The accounts as they stood after each filing day, oldest first. Each row reads only figures filed by then;
    a later filing's restatement replaces an earlier figure from its own filing day on."""
    groups = {"ni": _entries(data, NET_INCOME, "USD"), "rev": _entries(data, REVENUE, "USD"),
              "ocf": _entries(data, CASH_FLOW, "USD"), "assets": _entries(data, ASSETS, "USD"),
              "equity": _entries(data, EQUITY, "USD"), "liab": _entries(data, LIABILITIES, "USD")}
    share_tags = [_entries(data, (t,), "shares") for t in SHARES]
    days = sorted({e[0] for es in groups.values() for e in es})
    tabs = {k: {} for k in groups}
    ranks = {k: {} for k in groups}
    at = {k: 0 for k in groups}
    sh_tabs = [dict() for _ in SHARES]
    sh_at = [0] * len(SHARES)
    out = []
    for f in days:
        for k, es in groups.items():
            i = at[k]
            while i < len(es) and es[i][0] <= f:
                _, s, e, v, r = es[i]
                if r <= ranks[k].get((s, e), 99):
                    tabs[k][(s, e)], ranks[k][(s, e)] = v, r
                i += 1
            at[k] = i
        for j, es in enumerate(share_tags):
            i = sh_at[j]
            while i < len(es) and es[i][0] <= f:
                sh_tabs[j].setdefault(es[i][2], es[i][3])       # the first filing's count: a later one may be restated
                i += 1
            sh_at[j] = i
        row = {"filed": f}
        for k in ("ni", "rev", "ocf"):
            got = _ttm(tabs[k])
            row[k] = got["ttm"] if got else np.nan
            if k == "rev":
                ok = got and got["before"] is not None and got["before"] > 0 and got["now"] is not None
                row["grow"] = got["now"] / got["before"] - 1 if ok else np.nan
        asof = None
        for k in ("assets", "equity", "liab"):
            inst = {e: v for (s, e), v in tabs[k].items() if s is None}
            row[k] = inst[max(inst)] if inst else np.nan
            if k == "assets" and inst:
                asof = max(inst)
        row["asof"] = asof if asof is not None else -1
        row["shares"] = row["dil"] = np.nan
        fo = _ord(f)
        for tab in sh_tabs:
            if not tab:
                continue
            e = max(tab)
            if fo - e > SHARES_FRESH or tab[e] <= 0:
                continue
            row["shares"] = tab[e] * _split_factor(splits, e)
            old = [x for x in tab if abs(e - x - 365) <= 50 and tab[x] > 0]
            if old:
                x = min(old, key=lambda x: abs(e - x - 365))
                row["dil"] = row["shares"] / (tab[x] * _split_factor(splits, x)) - 1
            break
        out.append(row)
    return out


def account_rows(snaps: list[dict], cal: np.ndarray, close: np.ndarray) -> dict[str, np.ndarray]:
    """ACCOUNTS for every session: the accounts known at that close against that close's price. ``close`` is on
    today's share basis, as the share counts are."""
    n = len(cal)
    out = {k: np.full(n, np.nan) for k in ACCOUNTS}
    if not snaps:
        return out
    filed = np.array([s["filed"] for s in snaps])
    at = np.searchsorted(filed, cal, side="right") - 1
    ordinal = np.array([_ord(d) for d in cal])
    col = {k: np.array([s[k] for s in snaps], float) for k in ("ni", "rev", "ocf", "grow", "assets", "equity", "liab",
                                                              "shares", "dil", "asof")}
    ok = at >= 0
    j = np.where(ok, at, 0)
    ok &= (ordinal - col["asof"][j] <= STALE) & (col["asof"][j] > 0)
    g = lambda k: np.where(ok, col[k][j], np.nan)                               # noqa: E731
    with np.errstate(all="ignore"):
        mv = g("shares") * close
        mv = np.where(mv > 0, mv, np.nan)
        assets = np.where(g("assets") > 0, g("assets"), np.nan)
        out["ey"], out["by"], out["sy"] = g("ni") / mv, g("equity") / mv, g("rev") / mv
        out["roa"] = g("ni") / assets
        out["grow"], out["dil"] = g("grow"), g("dil")
        out["lev"] = np.where(np.isfinite(g("liab")), g("liab"), assets - g("equity")) / assets
        out["acc"] = (g("ni") - g("ocf")) / assets
    return out


# ---------- filings, insiders, short interest ----------
def _count_back(n: int, idx, window: int) -> np.ndarray:
    """For each session d: how many of ``idx`` fall in the ``window`` sessions up to and with d."""
    hit = np.zeros(n + 1)
    for k in idx:
        if 0 <= k < n:
            hit[k + 1] += 1
    c = np.cumsum(hit)
    d = np.arange(n)
    return c[d + 1] - c[np.maximum(d + 1 - window, 0)]


def filing_rows(n: int, reports, news, offer) -> dict[str, np.ndarray]:
    """FILINGS from session indexes of results reports, other 8-K news and offering papers."""
    since = np.full(n, np.nan)
    last = None
    marks = set(int(k) for k in reports if 0 <= k < n)
    for d in range(n):
        if d in marks:
            last = d
        if last is not None:
            since[d] = min(d - last, REPORT_CAP)
    return {"k8": _count_back(n, news, NEWS), "offer": _count_back(n, offer, OFFER), "since": since}


def insider_rows(n: int, trades) -> dict[str, np.ndarray]:
    """INSIDERS from (session index the filing was known, code, dollars): log(1 + dollars) bought and sold in
    filings known in the last INSIDER sessions."""
    buy, sell = np.zeros(n + 1), np.zeros(n + 1)
    for k, code, usd in trades:
        if 0 <= k < n and usd and usd > 0:
            (buy if code == "P" else sell)[k + 1] += usd
    d = np.arange(n)
    lo = np.maximum(d + 1 - INSIDER, 0)
    cb, cs = np.cumsum(buy), np.cumsum(sell)
    return {"insbuy": np.log1p(cb[d + 1] - cb[lo]), "inssell": np.log1p(cs[d + 1] - cs[lo])}


def short_rows(cal: np.ndarray, si: dict | None, shares: np.ndarray, splits=()) -> dict[str, np.ndarray]:
    """SHORTS at each close from the latest figure public by then. ``shares`` is on today's share basis."""
    n = len(cal)
    out = {k: np.full(n, np.nan) for k in SHORTS}
    if not si or not len(si["settle"]):
        return out
    public = np.array([shortinterest.public_on(s) for s in si["settle"]])
    basis = np.array([si["short"][i] * _split_factor(splits, _ord(s)) for i, s in enumerate(si["settle"])])
    at = np.searchsorted(public, cal, side="right") - 1
    ordinal = np.array([_ord(d) for d in cal])
    settled = np.array([_ord(s) for s in si["settle"]])
    ok = at >= 0
    j = np.where(ok, at, 0)
    ok &= ordinal - settled[j] <= SHORT_STALE + shortinterest.LAG
    with np.errstate(all="ignore"):
        out["si"] = np.where(ok & (shares > 0), basis[j] / shares, np.nan)
        out["dtc"] = np.where(ok, si["dtc"][j], np.nan)
        prev = np.where(j >= 2, basis[np.maximum(j - 2, 0)], np.nan)
        out["sich"] = np.where(ok & (prev > 0), basis[j] / prev - 1, np.nan)
    return out


# ---------- how one thing moves another ----------
def _rolling(a: np.ndarray, w: int, need: int, fn: str) -> np.ndarray:
    import pandas as pd
    return getattr(pd.DataFrame(a).rolling(w, min_periods=need), fn)().to_numpy()


def ties(ex: np.ndarray, drv: np.ndarray) -> np.ndarray:
    """(sessions, names): the slope of each stock's daily move against the market on a driver's daily move over
    the TIE sessions up to and with each session."""
    x = np.where(np.isfinite(drv), drv, np.nan)[:, None] * np.ones((1, ex.shape[1]))
    x = np.where(np.isfinite(ex), x, np.nan)
    y = np.where(np.isfinite(x), ex, np.nan)
    mx, my = _rolling(x, TIE, TIE_MIN, "mean"), _rolling(y, TIE, TIE_MIN, "mean")
    mxy, mxx = _rolling(x * y, TIE, TIE_MIN, "mean"), _rolling(x * x, TIE, TIE_MIN, "mean")
    with np.errstate(all="ignore"):
        var = mxx - mx * mx
        return np.where(var > 1e-14, (mxy - mx * my) / var, np.nan)


def pulls(ex: np.ndarray, drv: np.ndarray) -> np.ndarray:
    """(sessions, names) in [0, 1]: what the driver's last five sessions would move the stock by its tie, in the
    stock's usual five sessions, against the size of such pulls over the 250 sessions before (0.5: no pull)."""
    from scipy.stats import norm
    n = len(drv)
    d5 = np.full(n, np.nan)
    c = np.cumsum(np.nan_to_num(drv))
    d5[5:] = c[5:] - c[:-5]
    usual = _rolling(ex, USUAL, USUAL * 2 // 3, "std") * np.sqrt(5)
    with np.errstate(all="ignore"):
        z = ties(ex, drv) * d5[:, None] / np.where(usual > 0, usual, np.nan)
        m2 = np.array([np.nanmean(r * r) if np.isfinite(r).any() else np.nan for r in z])
    spread = np.sqrt(_rolling(m2[:, None], TIE, 60, "mean")[:, 0])
    spread = np.r_[np.nan, spread[:-1]]                         # the sessions before, not this one
    with np.errstate(all="ignore"):
        return norm.cdf(z / np.where(spread > 0, spread, np.nan)[:, None])


def industry_move(ex5: np.ndarray, sic: list[str], own: list[int]) -> np.ndarray:
    """(sessions, len(own)): the mean five-session move of the other stocks with the same industry code (three
    digits when three or more others have one, else two digits)."""
    out = np.full((ex5.shape[0], len(own)), np.nan)
    for width in (2, 3):                                        # three digits overwrite two where they exist
        groups: dict[str, list[int]] = {}
        for j, s in enumerate(sic):
            if s and len(s) >= width:
                groups.setdefault(s[:width], []).append(j)
        for c, j in enumerate(own):
            s = sic[j]
            peers = [p for p in groups.get(s[:width], []) if p != j] if s and len(s) >= width else []
            if len(peers) >= 3:
                a = ex5[:, peers]
                cnt = np.isfinite(a).sum(1)
                with np.errstate(all="ignore"):
                    m = np.nansum(a, 1) / np.where(cnt >= 3, cnt, np.nan)
                out[:, c] = np.where(np.isfinite(m), m, out[:, c])
    return out


def partner_move(ex: np.ndarray, ex5: np.ndarray, own: list[int], month_of: np.ndarray) -> np.ndarray:
    """(sessions, len(own)): the mean five-session move of each stock's PARTNERS, chosen at the last session of
    the month before from the TIE sessions up to and with it (the highest correlations of daily moves)."""
    n = ex.shape[0]
    out = np.full((n, len(own)), np.nan)
    ends = [i for i in range(n - 1) if month_of[i] != month_of[i + 1]]
    for a, e in enumerate(ends):
        if e + 1 < TIE:
            continue
        w = ex[e + 1 - TIE: e + 1]
        fin = np.isfinite(w)
        cnt = fin.sum(0)
        good = cnt >= TIE_MIN
        with np.errstate(all="ignore"):
            mu = np.where(fin, w, 0.0).sum(0) / np.maximum(cnt, 1)
            sd = np.sqrt(np.where(fin, (w - mu) ** 2, 0.0).sum(0) / np.maximum(cnt, 1))
            zs = np.where(fin & good & (sd > 0), (w - mu) / sd, 0.0)
        corr = zs[:, own].T @ zs / TIE
        corr[:, ~good] = -np.inf
        for c, j in enumerate(own):
            corr[c, j] = -np.inf
        top = np.argsort(-corr, axis=1, kind="mergesort")[:, :PARTNERS]
        stop = ends[a + 1] + 1 if a + 1 < len(ends) else n
        seg = ex5[e + 1: stop]
        for c, j in enumerate(own):
            if not good[j]:
                continue
            vals = seg[:, top[c]]
            cnt = np.isfinite(vals).sum(1)
            with np.errstate(all="ignore"):
                out[e + 1: stop, c] = np.nansum(vals, 1) / np.where(cnt >= PARTNERS // 2, cnt, np.nan)
    return out


# ---------- from the bank and the public files ----------
def _splits(view, t: str) -> list:
    f = view.latest(t, "series.price_daily")
    return list((f.context or {}).get("splits") or []) if f is not None else []


def company_facts(cik: int) -> dict | None:
    try:
        return sec._get_json(sec.FACTS_URL.format(cik=int(cik)), ttl=30 * 86400)[0]
    except Exception:       # noqa: BLE001  no XBRL under this CIK, or the file could not be read: no accounts
        return None


def build(bank, names: list[str], around: list[str], first: str, last: str, log=print) -> dict:
    """Every COLS reading for ``names`` at each session from the one before ``first`` to ``last``, as
    {"dates", col -> (sessions, names) float32}. ``around`` are the other stocks whose prices and industry codes
    the neighbours are read from. Nothing dated after ``last`` is kept."""
    from brain.bank import Bank
    v = bank.view()
    mk = shocks.market(v)
    cal_all, bclose = mk[0], mk[1]
    i1 = int(np.searchsorted(cal_all, last, side="right")) - 1
    i0 = max(int(np.searchsorted(cal_all, first)) - 1, 0)
    w0 = max(i0 - 3 * TIE, 0)                                    # room behind for the 250-session readings
    cal = cal_all[w0:i1 + 1]
    n, m = len(cal), len(names)
    cut = i0 - w0
    everyone = list(dict.fromkeys([*names, *around]))
    with np.errstate(all="ignore"):
        lb = np.log(bclose[w0:i1 + 1])
    adj = np.full((n, len(everyone)), np.nan)
    close = np.full((n, m), np.nan)
    sic: list[str] = []
    out = {k: np.full((n, m), np.nan, np.float32) for k in COLS}
    si_all = shortinterest.load()
    for c in range(0, len(everyone), shocks.CHUNK):
        b = Bank(bank.root)
        v = b.view()
        for j, t in enumerate(everyone[c:c + shocks.CHUNK], start=c):
            f = v.latest(t, "identity.sic")
            sic.append(str(f.value) if f is not None and f.value not in (None, "") else "")
            df = shocks._series(v, t)
            if df is None:
                continue
            adj[:, j] = shocks._aligned(df, "adjclose", cal)
            if j >= m:
                continue
            close[:, j] = shocks._aligned(df, "close", cal)
            splits = _splits(v, t)
            ck = v.latest(t, "identity.cik")
            data = company_facts(ck.value) if ck is not None else None
            snaps = known_accounts(data, splits) if data else []
            for k, a in account_rows(snaps, cal, close[:, j]).items():
                out[k][:, j] = a
            reports, news, offer = shocks.filings(v, t, cal)
            rep_idx = np.searchsorted(cal, np.array(reports, dtype=cal.dtype)) if reports else []
            for k, a in filing_rows(n, rep_idx, news, offer).items():
                out[k][:, j] = a
            tr = [(events.event_index(cal, x.known_at), x.context.get("code"), x.context.get("value_usd"))
                  for x in insiders.trades(v, t) if insiders.is_officer_or_director(x)]
            for k, a in insider_rows(n, tr).items():
                out[k][:, j] = a
            if snaps:
                filed = np.array([s["filed"] for s in snaps])
                at = np.searchsorted(filed, cal, side="right") - 1
                shares = np.where(at >= 0, np.array([s["shares"] for s in snaps], float)[np.maximum(at, 0)], np.nan)
            else:
                shares = np.full(n, np.nan)
            for k, a in short_rows(cal, si_all.get(t), shares, splits).items():
                out[k][:, j] = a
        if log:
            log(f"  {min(c + shocks.CHUNK, len(everyone))}/{len(everyone)} names read")
        del b, v
    with np.errstate(all="ignore"):
        la = np.log(adj)
        ex = np.vstack([np.full((1, la.shape[1]), np.nan), np.diff(la, axis=0) - np.diff(lb)[:, None]])
        ex5 = np.vstack([np.full((5, la.shape[1]), np.nan), (la[5:] - la[:-5]) - (lb[5:] - lb[:-5])[:, None]])
    ex = np.where(np.abs(ex) < 1.0, ex, np.nan)                 # a daily move beyond e-fold is a data error
    ex5 = np.where(np.abs(ex5) < 1.5, ex5, np.nan)
    v = bank.view()
    for sym, name in DRIVERS:
        df = shocks._series(v, sym)
        if df is None:
            if log:
                log(f"  no prices for {sym}: pull_{name} stays empty")
            continue
        with np.errstate(all="ignore"):
            lp = np.log(shocks._aligned(df, "adjclose" if sym == "IEF" else "close", cal))
        drv = np.r_[np.nan, np.diff(lp)]
        out["pull_" + name][:] = pulls(ex[:, :m], drv)
    own = list(range(m))
    out["ind5"][:] = industry_move(ex5, sic, own)
    out["par5"][:] = partner_move(ex, ex5, own, np.array([d[:7] for d in cal]))
    return {"dates": cal[cut:], **{k: a[cut:] for k, a in out.items()}}
