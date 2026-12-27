"""Our size forecasts against what the options charge, on past quotes (docs/OPTIONS.md).

Size is what this repo's tests say it can forecast (W1 any week, M1 across a report). An option pair prices size: the
call and the put at the strike nearest the stock's price, bought together, pay however far the stock ends from that
strike, up or down. So the forecast can be put beside the price actually quoted then (``brain/freedata.py``).

**A pair** is one stock, one snapshot of quotes, one expiry, the strike nearest the stock's close. It is held to its
expiry and settled on the stock's own close there, so no later quote is needed (later quotes of the same contract are
missing about half the time, and which half may depend on the move).

- The buyer pays both asks, the seller takes both bids, and each pays the broker's fee (FEE).
- ``priced``: the middle of the quotes. ``said``: the pair's average payoff if the stock's move to expiry has the size
  we forecast. ``ratio`` = said / priced: high, the pair looks cheap to us; low, dear. ``got`` = payoff / priced.
- ``ratio2`` is the same ratio read off the stock's *next* expiry. A quote that is off by chance makes its own ratio
  and its own ``got`` wrong the same way, which looks like skill; another contract's quote does not share the error.

**Any week** (``weekly``): each week's last snapshot; each stock's nearest expiry at least MIN_N sessions away; W1's
five-session size stretched to the expiry by the square root of time; a stock whose report may fall in the pair's life
by last year's date is left out. **Reports** (``reports``): the last snapshot at least two sessions before the report
session (M1's own window), the nearest expiry that lets the session after it trade; M1's size for the report plus the
ordinary days around it.

Left out: a leg with no bid, a strike over NEAR from the price, a quote whose call and put disagree with the stock's
close by over PARITY (a stale line), a split before the expiry, and a stock whose two price sources disagree by over
AGREE on the move. Dividends in the pair's life, early exercise and the seller's margin are ignored.

A size is not a direction, and nothing here trades.
"""
from __future__ import annotations

import csv
import gc
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from math import erf, pi, sqrt
from pathlib import Path

import numpy as np

from brain import config, episodes, freedata, moves, scan, shocks
from brain.bank import Bank

FEE = 0.013               # dollars a share for the pair: about $0.65 a contract, two contracts of 100 shares
NEAR = 0.05
PARITY = 0.02
AGREE = 0.03
MIN_N, MAX_N = 5, 25      # sessions to the expiry, any week
MAX_N2 = 60               # and to the next expiry, for ratio2
DUE = 8                   # days either side of last year's report date in which a report may come
SD = sqrt(pi / 2)         # a normal's standard deviation over its mean size
MARKET = 0.7              # the market's share of an ordinary day after M1's against-SPY size: 0.7 of the VIX's variance
SIZES_FROM = "2019-01-01"
LISTS = (*shocks.UNIVERSES, scan.WATCH)
WORKERS = 3
FIELDS = ("day", "sess", "sym", "exp", "strike", "spot", "cbid", "cask", "pbid", "pask", "vol", "end", "n", "parity", "split")


def _cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.fromiter((erf(v / sqrt(2)) for v in np.ravel(x)), float, np.size(x)).reshape(np.shape(x)))


def norm_pay(m: np.ndarray, s: np.ndarray) -> np.ndarray:
    """E|m + s Z| for a normal Z: a pair's average payoff when the price ends ``m`` off the strike, give or take ``s``."""
    s = np.maximum(s, 1e-9)
    u = np.abs(m) / s
    return 2 * s * np.exp(-u * u / 2) / sqrt(2 * pi) + np.abs(m) * (2 * _cdf(u) - 1)


# ---------- pairs from one month of quotes ----------
def at(px, sym: np.ndarray, day: np.ndarray) -> np.ndarray:
    """Each symbol's raw close on that very day (NaN when it has none)."""
    out = np.full(len(day), np.nan)
    order = np.argsort(sym, kind="stable")
    s = sym[order]
    cut = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1, len(s)] if len(s) else np.zeros(1, int)
    for a, b in itertools.pairwise(cut):
        got = px.of(str(s[a]))
        if got is None or not len(got[0]):
            continue
        r = order[a:b]
        j = np.clip(np.searchsorted(got[0], day[r]), 0, len(got[0]) - 1)
        out[r] = np.where(got[0][j] == day[r], got[1][j], np.nan)
    return out


def nearest(d: dict, spot: np.ndarray) -> np.ndarray:
    """Row numbers of each (day, stock, expiry)'s strike nearest the stock's price, among rows with a price, both bids
    above zero and asks above bids."""
    ok = np.isfinite(spot) & (d["cbid"] > 0) & (d["pbid"] > 0) & (d["cask"] > d["cbid"]) & (d["pask"] > d["pbid"])
    i = np.flatnonzero(ok)
    if not len(i):
        return i
    _, sym = np.unique(d["sym"][i], return_inverse=True)
    o = np.lexsort((np.abs(d["strike"][i] / spot[i] - 1), d["exp"][i], sym, d["day"][i]))
    key = np.column_stack([d["day"][i][o], sym[o], d["exp"][i][o]])
    return i[o][np.r_[True, (key[1:] != key[:-1]).any(1)]]


def month_pairs(d: dict, px, sessions: np.ndarray, splits: dict[str, list[int]]) -> dict:
    """Every pair quoted in one month, with the stock's close then and at the expiry (NaN when it has none: the
    expiry is still ahead, or the stock is gone)."""
    sess = freedata.session(d["day"], sessions)
    spot = at(px, d["sym"], sess)
    i = nearest(d, spot)
    out = {k: d[k][i] for k in ("day", "sym", "exp", "strike", "cbid", "cask", "pbid", "pask", "vol")}
    out["sess"], out["spot"] = sess[i], spot[i]
    out["parity"] = np.abs((out["cbid"] + out["cask"] - out["pbid"] - out["pask"]) / 2 + out["strike"] - out["spot"]) / out["spot"]
    e = freedata.session(out["exp"], sessions)                 # an expiry on a holiday settles the session before
    ahead = out["exp"] > sessions[-1]
    out["end"] = np.where(ahead, np.nan, at(px, out["sym"], e))
    out["n"] = np.where(ahead, -1, np.searchsorted(sessions, e) - np.searchsorted(sessions, out["sess"]))
    out["split"] = np.zeros(len(i), bool)
    for s in set(out["sym"].tolist()) & set(splits):
        r = np.flatnonzero(out["sym"] == s)
        for x in splits[s]:
            out["split"][r] |= (out["sess"][r] < x) & (x <= e[r])
    return out


def _pairs_job(args) -> list[tuple[str, int]]:
    ms, again = args
    px = freedata.Prices()
    sessions = px.of(shocks.BENCH)[0]
    splits: dict[str, list[int]] = {}
    with open(freedata.home() / "splits.csv") as f:
        for r in csv.DictReader(f):
            splits.setdefault(r["act_symbol"], []).append(freedata.daynum(r["ex_date"][:10]))
    done = []
    for m in ms:
        p = pairs_path(m)
        if p.exists() and not again:
            continue
        d = freedata.load_month(m)
        if d is None or not len(d["day"]):
            continue
        z = month_pairs(d, px, sessions, splits)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **{k: z[k] for k in FIELDS})
        tmp.replace(p)
        done.append((m, len(z["day"])))
    return done


def pairs_path(m: str) -> Path:
    return freedata.home() / "pairs" / f"{m}.npz"


# ---------- our sizes, from the bank ----------
def tickers() -> list[str]:
    out: list[str] = []
    for n in LISTS:
        for t in json.loads((config.ROOT / "universe" / f"{n}.json").read_text())["tickers"]:
            if t not in out:
                out.append(t)
    return out


def _sizes_job(args):
    """W1's mean five-session size (and the 60-session volatility baseline's), the adjusted close, whether the scan
    would have offered a line, and the report sessions, for each of ``names`` and every session from SIZES_FROM."""
    names, root = args
    model = scan.load()
    w, b0 = model["w1"], model["baseline"]
    za, zb = (np.array([np.mean(np.abs(z)) for z in p["z"]]) for p in (w, b0))
    v = Bank(root).view()
    mk = shocks.market(v)
    i0 = int(np.searchsorted(mk[0], SIZES_FROM))
    shape = (len(names), len(mk[0]) - i0)
    size, base, adj = (np.full(shape, np.nan, np.float32) for _ in range(3))
    ok, rep = np.zeros(shape, bool), {}
    for k, t in enumerate(names):
        got = scan.ticker_frame(v, t, mk)
        if not got:
            continue
        X = np.column_stack([got[1][x] for x in scan.FEATS])[i0:]
        good = np.isfinite(X).all(1)
        if good.any():
            s, g = scan.scale(w, X[good])
            size[k, good] = s * za[g]
            s, g = scan.scale(b0, X[good])
            base[k, good] = s * zb[g]
        ok[k] = got[1]["ok"][i0:]
        adj[k] = shocks._aligned(shocks._series(v, t), "adjclose", mk[0])[i0:]
        rep[t] = shocks.filings(v, t, mk[0])[0]
    return names, mk[0][i0:], size, base, adj, ok, rep


def _events_job(args):
    """M1's expected move for each report since SIZES_FROM, from what was known at each of the closes two to five
    sessions before the report session: (ticker, report session, close, M1's size, ordinary day, VIX)."""
    from brain.metrics import PriceBook
    names, root = args
    m1 = moves.load()["m1"]
    lib: dict[str, list[dict]] = {}
    want = set(names)
    for r in episodes.load():
        if r["t"] in want:
            lib.setdefault(r["t"], []).append(r)
    v, out = Bank(root).view(), []
    for c in range(0, len(names), 200):
        book = PriceBook(v.bank, [*names[c:c + 200], moves.BENCH, moves.VIX])
        bd, ba = book.adj_upto(v, moves.BENCH)
        vd, vc = book.dates[moves.VIX], book.close[moves.VIX]
        for t in names[c:c + 200]:
            if not book.has(t) or t not in lib:
                continue
            d, a = book.adj_upto(v, t)
            out += event_rows(t, d, a, moves.bench_on(d, bd, ba), vd, vc, lib[t], m1)
        del book
        gc.collect()
    return out


def event_rows(t: str, dates, adj, bclose, vdates, vclose, reps: list[dict], m1: dict) -> list[tuple]:
    out, prev = [], []
    for r in sorted(reps, key=lambda r: r["date"]):
        i = int(np.searchsorted(dates, r["date"]))
        if r["date"] >= SIZES_FROM:
            for back in range(2, 6):
                s = moves.snapshot(dates, adj, bclose, vdates, vclose, prev, i - back)
                if s:
                    out.append((t, freedata.daynum(r["date"]), freedata.daynum(str(dates[i - back])),
                                moves.expected(m1, s), s["day_vol"], s["vix"]))
        if r.get("car3") is not None:
            prev.append((i, abs(r["car3"])))
    return out


def build(first: str = "2019-02", last: str | None = None, log=print, again: bool = False) -> None:
    """Pairs for the months ``first``..``last``, W1's sizes and M1's, under ``var/free/``."""
    have = sorted(p.stem for p in (freedata.home() / "options").glob("*.npz"))
    if not have:
        raise SystemExit("no option quotes: python -m brain freedata pull, then freedata build")
    ms = [m for m in have if first <= m <= (last or have[-1])]
    T, root = tickers(), Bank().root
    with ProcessPoolExecutor(WORKERS) as ex:
        n = sum(len(x) for x in ex.map(_pairs_job, [(ms[k::WORKERS], again) for k in range(WORKERS)]))
        log(f"pairs of {len(ms)} months ({n} built now)")
    with ProcessPoolExecutor(WORKERS) as ex:
        got = list(ex.map(_sizes_job, [(T[k::WORKERS], root) for k in range(WORKERS)]))
    np.savez(freedata.home() / "sizes.npz", t=np.array([t for g in got for t in g[0]]),
             cal=np.array([freedata.daynum(str(c)) for c in got[0][1]]),
             **{k: np.concatenate([g[j] for g in got]) for j, k in ((2, "size"), (3, "base"), (4, "adj"), (5, "ok"))})
    (freedata.home() / "reports.json").write_text(json.dumps({t: r for g in got for t, r in g[6].items()}))
    log(f"W1's sizes of {len(T)} stocks")
    del got
    gc.collect()
    with ProcessPoolExecutor(WORKERS) as ex:
        ev = [r for g in ex.map(_events_job, [(T[k::WORKERS], root) for k in range(WORKERS)]) for r in g]
    np.savez(freedata.home() / "events.npz", **{k: np.array([r[j] for r in ev]) for j, k in
                                                 enumerate(("t", "rep", "sess", "m1", "dv", "vix"))})
    log(f"M1's sizes before {len({(r[0], r[1]) for r in ev})} reports")


# ---------- pairs beside our sizes ----------
def usable(P: dict) -> np.ndarray:
    return (np.isfinite(P["end"]) & ~P["split"] & (P["parity"] <= PARITY)
            & (np.abs(P["strike"] / P["spot"] - 1) <= NEAR) & (P["n"] >= 1))


def join(P: dict, S: dict, reports: dict[str, list[str]]) -> dict:
    """Each pair with the stock's sizes at that close, and whether a report may come in its life by last year's date
    (``due``). A symbol is matched to the bank's ticker by name (BRK.B is BRK-B)."""
    ix = {str(t): k for k, t in enumerate(S["t"])}
    row = np.array([ix.get(s.replace(".", "-"), -1) for s in P["sym"].tolist()], int)
    P = {**P, "bank": row >= 0}
    c0 = np.clip(np.searchsorted(S["cal"], P["sess"]), 0, len(S["cal"]) - 1)
    c1 = np.clip(np.searchsorted(S["cal"], P["exp"], side="right") - 1, 0, len(S["cal"]) - 1)
    for k in ("size", "base"):
        P[k] = np.where(row >= 0, S[k][row, c0], np.nan).astype(float)
    P["ok"] = (row >= 0) & S["ok"][row, c0] & (S["cal"][c0] == P["sess"])     # sizes known at that very close
    with np.errstate(all="ignore"):
        other = np.where(row >= 0, S["adj"][row, c1] / S["adj"][row, c0], np.nan)
        P["agree"] = np.abs((P["end"] / P["spot"]) / other - 1) <= AGREE
    P["due"] = np.zeros(len(row), bool)
    o = np.argsort(row, kind="stable")
    cut = np.r_[0, np.flatnonzero(np.diff(row[o])) + 1, len(o)] if len(o) else np.zeros(1, int)
    for a, b in itertools.pairwise(cut):
        i = o[a:b]
        if row[i[0]] < 0 or not (R := reports.get(str(S["t"][row[i[0]]]))):
            continue
        E = np.array(sorted(freedata.daynum(x) for x in R)) + 364
        P["due"][i] = np.searchsorted(E, P["exp"][i] + DUE) > np.searchsorted(E, P["sess"][i] - DUE + 1)
    P["mid"] = (P["cbid"].astype(float) + P["cask"] + P["pbid"] + P["pask"]) / 2
    P["ask"], P["bid"] = P["cask"].astype(float) + P["pask"], P["cbid"].astype(float) + P["pbid"]
    return P


def _first(keys: list[np.ndarray]) -> np.ndarray:
    """With rows sorted by ``keys`` (last key first, as lexsort), a mask of the first row of each run of equal keys."""
    if not len(keys[0]):
        return np.zeros(0, bool)
    diff = np.zeros(len(keys[0]) - 1, bool)
    for k in keys:
        diff |= k[1:] != k[:-1]
    return np.r_[True, diff]


def pair_up(P: dict, i: np.ndarray, said) -> dict:
    """Rows for the pairs ``i`` (one per stock and snapshot): prices, payoffs, and both ratios. ``said(j)`` is our
    forecast of the payoff in dollars of the pairs ``j``. The next expiry is the stock's next usable pair of the same
    snapshot, at most MAX_N2 sessions out."""
    _, sym = np.unique(P["sym"], return_inverse=True)
    o = np.lexsort((P["exp"], sym, P["day"]))
    pos = np.empty(len(o), int)
    pos[o] = np.arange(len(o))
    nx = pos[i] + 1
    in_ = nx < len(o)
    j = o[np.where(in_, nx, 0)]
    has2 = in_ & (sym[j] == sym[i]) & (P["day"][j] == P["day"][i]) & (P["n"][j] <= MAX_N2)
    pay = np.abs(P["end"][i] - P["strike"][i])
    mid, sd = P["mid"][i], said(i)
    return {"sym": P["sym"][i], "sess": P["sess"][i], "exp": P["exp"][i], "n": P["n"][i],
            "gap": (P["ask"][i] - P["bid"][i]) / mid, "priced": mid / P["spot"][i], "said": sd / P["spot"][i],
            "paid": pay / P["spot"][i], "ratio": sd / mid, "ratio2": np.where(has2, said(j) / P["mid"][j], np.nan),
            "got": pay / mid, "buy": (pay - FEE) / P["ask"][i] - 1, "sell": (P["bid"][i] - pay - FEE) / mid,
            "buy_mid": pay / mid - 1, "sell_mid": 1 - pay / mid}


def week_of(sess: np.ndarray) -> np.ndarray:
    """Weeks from Monday (day 0, 1970-01-01, was a Thursday)."""
    return (np.asarray(sess) + 3) // 7


def weekly(P: dict, size: str = "size") -> dict:
    """Any week: the last snapshot of each week, each stock's nearest expiry MIN_N..MAX_N sessions out, no report due."""
    wk = week_of(P["sess"])
    days = {}
    for w, s, d in {(int(a), int(b), int(c)) for a, b, c in zip(wk, P["sess"], P["day"])}:
        days[w] = max(days.get(w, (0, 0)), (s, d))
    last = P["day"] == np.array([days[int(w)][1] for w in wk], int)
    k = np.flatnonzero(last & (P["n"] >= MIN_N) & (P["n"] <= MAX_N))
    o = np.lexsort((P["n"][k], P["sym"][k], P["day"][k]))
    k = k[o]
    k = k[_first([P["sym"][k], P["day"][k]])]
    k = k[P["ok"][k] & P["agree"][k] & ~P["due"][k] & np.isfinite(P["size"][k]) & np.isfinite(P["base"][k])]

    def said(j):
        s = P[size][j] * np.sqrt(np.maximum(P["n"][j], 1) / 5) * SD * P["spot"][j]
        return norm_pay(P["spot"][j] - P["strike"][j], s)
    return pair_up(P, k, said)


def reports(P: dict, E: dict, sessions: np.ndarray) -> dict:
    """Across a report: the last snapshot two to five sessions before it, the nearest expiry that lets the session
    after it trade, at most MAX_N sessions out."""
    ix = {(str(t).replace("-", "."), int(s)): j for j, (t, s) in enumerate(zip(E["t"], E["sess"]))}
    e = np.array([ix.get(x, -1) for x in zip(P["sym"].tolist(), P["sess"].tolist())], int)
    after = sessions[np.clip(np.searchsorted(sessions, E["rep"]) + 1, 0, len(sessions) - 1)]
    k = np.flatnonzero(e >= 0)
    k = k[(P["exp"][k] >= after[e[k]]) & (P["n"][k] <= MAX_N)]
    rep = E["rep"][e]
    o = np.lexsort((P["n"][k], -P["sess"][k], rep[k], P["sym"][k]))
    k = k[o]
    k = k[_first([P["sym"][k], rep[k]])]
    k = k[P["agree"][k]]

    def said(j):
        n, dv, vix = P["n"][j], E["dv"][e[j]], E["vix"][e[j]]
        var = (E["m1"][e[j]] * SD) ** 2 + np.maximum(n - 3, 0) * dv ** 2 + n * (vix / 100) ** 2 / 252 * MARKET
        return norm_pay(P["spot"][j] - P["strike"][j], np.sqrt(var) * P["spot"][j])
    out = pair_up(P, k, said)
    out["rep"] = rep[k]
    return out


def load(first: str, last: str) -> tuple[dict, dict, dict, np.ndarray]:
    """The joined pairs whose snapshot falls in the sessions ``first``..``last`` (ISO days), M1's rows, what was left
    out, and the market's sessions."""
    ms = [m for m in freedata.months(first[:7], last[:7]) if pairs_path(m).exists()]
    if not ms:
        raise SystemExit("no pairs for those months: python -m brain optsize build")
    parts = []
    lo, hi = freedata.daynum(first), freedata.daynum(last)
    seen = kept = 0
    for m in ms:
        with np.load(pairs_path(m), allow_pickle=False) as z:
            d = {k: z[k] for k in FIELDS}
        inside = (d["sess"] >= lo) & (d["sess"] <= hi)
        use = inside & usable(d)
        seen, kept = seen + int(inside.sum()), kept + int(use.sum())
        parts.append({k: v[use] for k, v in d.items()})
    P = {k: np.concatenate([p[k] for p in parts]) for k in FIELDS}
    with np.load(freedata.home() / "sizes.npz", allow_pickle=False) as z:
        S = {k: z[k] for k in z.files}
    with np.load(freedata.home() / "events.npz", allow_pickle=False) as z:
        E = {k: z[k] for k in z.files}
    P = join(P, S, json.loads((freedata.home() / "reports.json").read_text()))
    left = {"pairs": seen, "usable": kept, "in_bank": int(P["bank"].sum()),
            "disagree": int((P["bank"] & ~P["agree"]).sum())}
    return P, E, left, freedata.Prices().of(shocks.BENCH)[0]


def _cmd(a) -> int:
    build(a.first, a.last, again=a.again)
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("optsize", help="past option pairs beside our size forecasts (docs/OPTIONS.md)")
    p.add_argument("action", choices=["build"])
    p.add_argument("--first", default="2019-02")
    p.add_argument("--last")
    p.add_argument("--again", action="store_true")
    p.set_defaults(fn=_cmd)
