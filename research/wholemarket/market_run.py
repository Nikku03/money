"""The whole market as one state, and whether it says anything about the next week.

Asked for on 2026-12-23: "can we use our quantum computer simulation model along with this to cover whole market at
once, so we know what is happening in whole market and backtest it using this repo". The repo named replays the order
book of one crypto coin for minutes, so it cannot test stocks; what is taken from it is its warning: count the costs,
the delay and what can really be filled. Rules below fixed before the first run; the years 2024-2026 are not read here.

  the state      every stock at once: its last five sessions' move in its own usual five sessions (the 60 sessions
                 before), held to +-4, the whole list scaled to length one. 2,449 stocks fit the 4,096 places of 12
                 qubits, so a quantum computer could hold it in 12 and our simulator holds it exactly.
  the memory     the last 250 days' states laid on top of each other (a density matrix). Its leading patterns are the
                 themes the market moved in; it is worked out from the days' overlaps, all three million pairs at once.
  who counts     on the day: 200 of the last 250 returns, a median of $1 million traded a day over 20 sessions.
  when           decided every fifth session at the close, bought at the next open, sold at the open five sessions on.

  A  look-alikes, the market   the 25 earlier weeks most like this one (largest overlap, 5 sessions apart or more, the
                 outcome already known): their mean next week for SPY. Rule: hold SPY if it is above zero, else cash.
  B  look-alikes, the stocks   the same 25 weeks: each stock's mean next week against the average stock, in its own
                 usual weeks (12 known weeks or more). Rule: hold the best 50.
  C  left behind               the week less what the 20 leading patterns (250 days that end before the week) say of
                 it. Rule: hold the 50 furthest below their patterns. Beside it, the plain rule: the 50 that fell most.
  D  storm warning             the number of separate themes in the last 20 days (e to the entropy of their memory).
                 Does it better a forecast of next week's typical move made from this week's, the last four weeks'
                 and the VIX? Fitted on the past only, from the 105th week.

  costs, a side  0.05% for stocks trading $100 million a day or more, 0.1% from $20 million, 0.2% from $5 million,
                 0.4% below (docs/SCAN.md); SPY 0.01%. Only what changes hands pays.
  the delay      B and C also as if bought at the very close they were read at (impossible) and at the next close.
  passes on to 2024-2026 (a declared test, run once) only if, on 2011-2023: the mean weekly rank correlation (A: of
                 the 13 years; D: the mean gain) is above zero with t of 3 or more, and, for A, B and C, the rule
                 after costs beats holding SPY (A) or the average stock (B, C).
  known flaw     companies bought or failed since are missing, which flatters every rule that buys beaten-down stocks.
"""
from __future__ import annotations

import sys
import time

import numpy as np

UP, DOWN = 5.0, -0.95                       # a day beyond these is a data error (brain/shocks.py)
WEEK, YEAR, USUAL, ALIKE, PATTERNS, HOLD = 5, 250, 60, 25, 20, 50
FIRST, LAST = "2011-01-03", "2023-12-29"


def log(*a):
    print(*a, flush=True)


def roll(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trailing count, sum and sum of squares over k rows (gaps left out)."""
    f = np.isfinite(x)
    z = np.where(f, x, 0.0).astype(float)
    out = []
    for a in (f.astype(float), z, z * z):
        c = np.cumsum(a, 0)
        c[k:] = c[k:] - c[:-k].copy()
        out.append(c)
    return tuple(out)


def rank(v: np.ndarray) -> np.ndarray:
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(len(v))
    return r


def ic(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(rank(a[ok]), rank(b[ok]))[0, 1]) if ok.sum() >= 100 else np.nan


def tstat(v) -> tuple[float, float]:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(v.mean()), float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v))))


class Market:
    def __init__(s, path: str, vix: np.ndarray | None, last: str):
        z = np.load(path)
        keep = z["cal"].astype(str) <= last
        s.cal, s.t = z["cal"].astype(str)[keep], z["t"].astype(str)
        A, C, O, V = (z[k][keep].astype(float) for k in "ACOV")
        with np.errstate(all="ignore"):
            s.open = O * A / C
            s.close = A
            r = A[1:] / A[:-1] - 1
        r[(r > UP) | (r < DOWN)] = np.nan
        s.r = np.vstack([np.full((1, r.shape[1]), np.nan), r])
        n, a, b = roll(s.r, USUAL)
        with np.errstate(all="ignore"):
            sd = np.sqrt((b - a * a / n) / (n - 1))
        sd[(n < 40) | ~(sd > 1e-4)] = np.nan
        s.sd = sd
        s.x = np.full_like(s.r, np.nan)
        s.x[1:] = np.clip(s.r[1:] / sd[:-1], -5, 5)
        dv = np.nan_to_num(C * V)
        s.dv = np.full_like(dv, 0.0)
        for i in range(19, len(dv)):
            s.dv[i] = np.median(dv[i - 19: i + 1], axis=0)
        s.n250 = roll(s.r, YEAR)[0]
        s.spy = int(np.flatnonzero(s.t == "SPY")[0])
        s.stock = np.arange(len(s.t)) != s.spy
        s.vix = vix
        w = np.full_like(s.r, np.nan)
        with np.errstate(all="ignore"):
            w[WEEK:] = np.clip((A[WEEK:] / A[:-WEEK] - 1) / (sd[:-WEEK] * np.sqrt(WEEK)), -4, 4)
        s.w = w

    def eligible(s, t: int) -> np.ndarray:
        return s.stock & (s.n250[t] >= 200) & (s.dv[t] >= 1e6) & np.isfinite(s.w[t]) & np.isfinite(s.close[t])

    def state(s, t: int) -> np.ndarray:
        v = np.where(s.eligible(t), np.nan_to_num(s.w[t]), 0.0)
        return v / max(np.linalg.norm(v), 1e-12)

    def ahead(s, t: int, how: str = "open") -> np.ndarray:
        with np.errstate(all="ignore"):
            f = {"open": lambda: s.open[t + 1 + WEEK] / s.open[t + 1], "same close": lambda: s.close[t + WEEK] / s.close[t],
                 "next close": lambda: s.close[t + 1 + WEEK] / s.close[t + 1]}[how]() - 1
        f[(f > UP) | (f < DOWN)] = np.nan
        return f


def patterns(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The memory's weights and its k leading patterns, from the overlaps of the days' states (rows)."""
    P = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12) / np.sqrt(len(X))
    lam, U = np.linalg.eigh(P @ P.T)
    lam, U = lam[::-1].clip(0), U[:, ::-1]
    return lam, (P.T @ U[:, :k]) / np.sqrt(np.maximum(lam[:k], 1e-15))


def themes(lam: np.ndarray) -> float:
    p = lam[lam > 1e-12] / lam.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def side(dv: np.ndarray) -> np.ndarray:
    return np.select([dv >= 1e8, dv >= 2e7, dv >= 5e6], [0.0005, 0.001, 0.002], 0.004)


class Purse:
    """Equal weights in the chosen, rebuilt each week; what leaves and what enters pays its side."""
    def __init__(s):
        s.held, s.net, s.gross, s.cost = {}, [], [], []

    def week(s, pick: np.ndarray, f: np.ndarray, dv: np.ndarray):
        new = {int(i): 1 / len(pick) for i in pick}
        c = sum(abs(new.get(i, 0) - s.held.get(i, 0)) * float(side(dv[i: i + 1])[0]) for i in set(new) | set(s.held))
        g = float(np.nan_to_num(f[pick]).mean())
        s.gross.append(g), s.net.append(g - c), s.cost.append(c)
        s.held = new


def grow(v) -> float:
    return float(100 * np.prod(1 + np.nan_to_num(np.asarray(v))))


def worst(v) -> float:
    c = np.cumprod(1 + np.nan_to_num(np.asarray(v)))
    return float((c / np.maximum.accumulate(c) - 1).min() * 100)


def run(m: Market, first: str, last: str) -> dict:
    T = len(m.cal)
    start = int(np.searchsorted(m.cal, first))
    end = int(np.searchsorted(m.cal, last, side="right"))
    weeks = [t for t in range(start, end) if (t - start) % WEEK == 0 and t + 1 + WEEK < min(T, end)]
    lib = np.arange(130, T)
    S = np.stack([m.state(t) for t in lib]).astype(np.float32)
    F = np.stack([m.ahead(t) if t + 1 + WEEK < T else np.full(len(m.t), np.nan) for t in lib])
    mid = np.array([np.nanmean(F[i][m.eligible(t)]) if t + 1 + WEEK < T else np.nan for i, t in enumerate(lib)])
    with np.errstate(all="ignore"):
        Fx = ((F - mid[:, None]) / (m.sd[lib] * np.sqrt(WEEK))).astype(np.float32)
    out = {k: [] for k in ("year", "a_f", "a_o", "ic_b", "ic_c", "ic_p", "ic_sum", "ic_b_liq", "ic_c_liq", "all", "spy", "n")}
    delay = {(k, h): [] for k in "BCP" for h in ("same close", "open", "next close")}
    purse = {k: Purse() for k in ("A", "B", "C", "P", "B liquid", "C liquid", "P liquid", "SPY")}
    D = []
    for t in weeks:
        e = m.eligible(t)
        f = m.ahead(t)
        ex = np.where(e, f, np.nan) - np.nanmean(f[e])
        out["year"].append(int(m.cal[t][:4])), out["n"].append(int(e.sum()))
        out["all"].append(float(np.nanmean(f[e]))), out["spy"].append(float(f[m.spy]))
        # A and B: the earlier weeks most like this one
        known = int(np.searchsorted(lib, t - 1 - WEEK, side="right"))
        sim = S[:known] @ m.state(t).astype(np.float32)
        pick, taken = [], np.zeros(known + 10, bool)
        for i in np.argsort(-sim):
            if not taken[i]:
                pick.append(int(i))
                taken[max(0, i - WEEK + 1): i + WEEK] = True
                if len(pick) == ALIKE:
                    break
        fa = float(np.nanmean(F[pick, m.spy]))
        out["a_f"].append(fa), out["a_o"].append(float(f[m.spy]))
        was, now = (len(out["a_f"]) > 1 and out["a_f"][-2] > 0), fa > 0
        purse["A"].net.append((float(f[m.spy]) if now else 0.0) - 0.0001 * (was != now))
        g = Fx[pick]
        cnt = np.isfinite(g).sum(0)
        fb = np.where(e & (cnt >= 12), np.nansum(np.nan_to_num(g), 0) / np.maximum(cnt, 1), np.nan)
        # C: the week less what the leading patterns say of it
        X = np.where(e, np.nan_to_num(m.x[t - WEEK - YEAR + 1: t - WEEK + 1]), 0.0)
        w = np.where(e, np.nan_to_num(m.w[t]), 0.0)
        _, V = patterns(X, PATTERNS)
        told = V @ (V.T @ w)
        fc = np.where(e, told - w, np.nan)
        fp = np.where(e, -w, np.nan)
        liq = e & (m.dv[t] >= 2e7)
        out["ic_b"].append(ic(fb, ex)), out["ic_c"].append(ic(fc, ex)), out["ic_p"].append(ic(fp, ex))
        out["ic_sum"].append(ic(np.where(e, told, np.nan), ex))
        out["ic_b_liq"].append(ic(np.where(liq, fb, np.nan), ex)), out["ic_c_liq"].append(ic(np.where(liq, fc, np.nan), ex))
        for k, sig in (("B", fb), ("C", fc), ("P", fp)):
            s0 = np.where(np.isfinite(sig) & np.isfinite(f), sig, -np.inf)
            top = np.argsort(-s0)[:HOLD]
            top = top[np.isfinite(s0[top])]
            if len(top) < HOLD:
                purse[k].net.append(0.0), purse[k].gross.append(0.0), purse[k].cost.append(0.0)
            else:
                purse[k].week(top, f, m.dv[t])
                for h in ("same close", "open", "next close"):
                    fh = m.ahead(t, h)
                    delay[k, h].append(float(np.nanmean(fh[top]) - np.nanmean(fh[e])))
            top = np.argsort(-np.where(liq, s0, -np.inf))[:HOLD]
            if liq.sum() >= 2 * HOLD and np.isfinite(s0[top]).all():
                purse[k + " liquid"].week(top, f, m.dv[t])
            else:
                purse[k + " liquid"].net.append(0.0)
        # D: how many separate themes in the last 20 days
        lam, _ = patterns(np.where(e, np.nan_to_num(m.x[t - 19: t + 1]), 0.0), 1)
        a5 = lambda u: float(np.nanmedian(np.abs(m.close[u][e] / m.close[u - WEEK][e] - 1)))
        D.append((np.log(np.nanmedian(np.abs(f[e]))), np.log(a5(t)), np.log(np.mean([a5(t - k * WEEK) for k in range(4)])),
                  np.log(m.vix[t]), np.log(themes(lam))))
    D = np.array(D)
    gain, yr = [], []
    for i in range(104, len(D)):
        y, M = D[:i - 1, 0], np.c_[np.ones(i - 1), D[:i - 1, 1:]]        # the week just past is not all known yet
        er = [D[i, 0] - np.r_[1, D[i, 1: 1 + k]] @ np.linalg.lstsq(M[:, :1 + k], y, rcond=None)[0] for k in (3, 4)]
        gain.append(er[0] ** 2 - er[1] ** 2), yr.append(out["year"][i])
    out["gain"], out["gain_year"], out["D"] = np.array(gain), np.array(yr), D
    return out | {"purse": purse, "delay": delay, "weeks": weeks}


def report(o: dict) -> None:
    Y = np.array(o["year"])
    n = len(Y)
    yrs = np.unique(Y)
    log(f"{n} weeks, {yrs[0]} to {yrs[-1]}; stocks that counted: {min(o['n'])} to {max(o['n'])}")
    a = [np.corrcoef(rank(np.array(o["a_f"])[Y == y]), rank(np.array(o["a_o"])[Y == y]))[0, 1] for y in yrs]
    log(f"A look-alikes, SPY: rank correlation a year {tstat(a)[0]:+.3f} (t {tstat(a)[1]:+.1f}), above zero in "
        f"{sum(v > 0 for v in a)} of {len(a)} years; in SPY {np.mean(np.array(o['a_f']) > 0) * 100:.0f}% of weeks")
    for k, name in (("ic_b", "B look-alikes, stocks"), ("ic_c", "C left behind"), ("ic_p", "  plain: fell most"),
                    ("ic_sum", "  what the patterns say"), ("ic_b_liq", "B, $20m a day or more"), ("ic_c_liq", "C, $20m a day or more")):
        v = np.array(o[k])
        by = [np.nanmean(v[Y == y]) for y in yrs]
        log(f"{name:26s} weekly rank correlation {tstat(v)[0]:+.4f} (t {tstat(v)[1]:+.1f}), above zero in "
            f"{sum(b > 0 for b in by)} of {len(by)} years")
    m, t = tstat(o["gain"])
    by = [o["gain"][o["gain_year"] == y].mean() for y in np.unique(o["gain_year"])]
    log(f"D storm warning: squared error better by {m:+.5f} (t {t:+.1f}), better in {sum(b > 0 for b in by)} of {len(by)} years; "
        f"themes in 20 days {np.exp(o['D'][:, 4]).min():.1f} to {np.exp(o['D'][:, 4]).max():.1f}")
    log("\n$100 over the whole stretch            after costs   before costs   worst fall   cost a week")
    log(f"  the average stock, every week       {grow(o['all']):10.0f}   {'':12s} {worst(o['all']):8.0f}%")
    log(f"  SPY, held                           {grow(o['spy']):10.0f}   {'':12s} {worst(o['spy']):8.0f}%")
    for k, name in (("A", "A SPY or cash"), ("B", "B best 50 by look-alikes"), ("C", "C 50 left behind"), ("P", "plain: 50 that fell most"),
                    ("B liquid", "B, $20m a day or more"), ("C liquid", "C, $20m a day or more"), ("P liquid", "plain, $20m a day or more")):
        p = o["purse"][k]
        log(f"  {name:35s} {grow(p.net):10.0f}   {grow(p.gross) if p.gross else 0:12.0f} {worst(p.net):8.0f}%   "
            f"{np.mean(p.cost) * 100 if p.cost else 0:8.2f}%")
    log("\nthe delay: the 50 picks less the average stock, % a week before costs (t)")
    for k, name in (("B", "B look-alikes"), ("C", "C left behind"), ("P", "plain: fell most")):
        log(f"  {name:20s}" + "   ".join(f"{h}: {tstat(o['delay'][k, h])[0] * 100:+.3f} ({tstat(o['delay'][k, h])[1]:+.1f})"
                                        for h in ("same close", "open", "next close")))


def main() -> None:
    t0 = time.time()
    path = sys.argv[1]
    v = np.load(path.replace("panel.npz", "vix.npy"))
    m = Market(path, v, LAST)
    log(f"read in {time.time() - t0:.0f}s: {int(m.stock.sum())} stocks, {len(m.cal)} sessions to {m.cal[-1]}")
    o = run(m, FIRST, LAST)
    report(o)
    log(f"\nran in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
