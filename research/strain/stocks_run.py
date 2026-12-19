"""The week of 2026-12-14..18 at the level of stocks: who left their partners, and what kind of stock led.

Fixed before the first run (2026-12-19):
  stocks       the 2,452 of the scan recorded at the close of 2026-12-18.
  a stock's    its five-session move with the market's part taken out (its beta over the 250 sessions before the
  week         week), in its own usual weeks.
  partners     the 10 stocks it moved most with over those 250 sessions (brain/connect.py's rule and floor).
  apart        its week less what its partners' mean week says (the regression of one on the mean of the ten).
  quiet        no single session of the week reached 2.5 of its usual days.
  the kinds    13 yes/no facts at the close of 2026-12-11; a kind says yes, no or either to each: 3^13 = 1,594,323.
               Allowed: 40 stocks or more fit. Score: the fitting stocks' mean move less all stocks', times the
               square root of their number, over the spread of all stocks (how sure, not only how large).
  the search   every kind scored (exact); the quantum routine (brain/qpick.amplify of the other branch, angles
               frozen in research/challenge/angles10.json, 100 readings, seed 20261219); 20 scrambled weeks
               (each stock given another's move) for the size a best kind reaches by luck.
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

from brain import connect, shocks, why
from brain.bank import Bank

def _other(path: str) -> str:
    """A file of the quantum-machine branch, read from git (it is not merged into this branch)."""
    import subprocess
    from pathlib import Path
    if Path(path).exists():
        return Path(path).read_text()
    return subprocess.run(["git", "show", f"origin/claude/upbeat-johnson-ucoh17:{path}"], capture_output=True,
                          text=True, check=True).stdout


def _qpick():
    import types
    mod = types.ModuleType("qpick")
    sys.modules["qpick"] = mod
    exec(compile(_other("brain/qpick.py"), "qpick.py", "exec"), mod.__dict__)   # noqa: S102 - our own code, from git
    return mod


qpick = _qpick()
OUT = "research/strain/out"

ASOF, WEEK, YEAR, LOOK, SEED, NEED = "2026-12-18", 5, 250, 262, 20261219, 40
FACTS = ("fell the week before", "lower than a month ago", "higher than six months ago", "within 5% of its high",
         "40% or more under its high", "under its 50-day average", "wilder than the middle stock",
         "less traded than the middle stock", "listed after 2010", "technology", "finance and property",
         "health", "sells to households")


def log(*a):
    print(*a, flush=True)


def sector(sic: str) -> tuple[bool, bool, bool, bool]:
    a2, a3 = sic[:2], sic[:3]
    tech = a3 in ("357", "367", "737", "366") or sic == "3559"
    fin = "60" <= a2 <= "67"
    health = a3 in ("283", "384", "385") or a2 == "80" or sic == "8731"
    cons = ("52" <= a2 <= "59") or a2 in ("70", "78", "79", "20", "23", "31", "15") or a3 == "371"
    return tech, fin, health, cons


def spread3(a: np.ndarray, nf: int) -> np.ndarray:
    """Cells (no/yes for each fact) to kinds (no/yes/either for each fact)."""
    a = a.reshape((2,) * nf)
    for ax in range(nf):
        a = np.concatenate([a, a.sum(axis=ax, keepdims=True)], axis=ax)
    return a.reshape(-1)


def words(kind: int, nf: int) -> str:
    out = []
    for f in range(nf):
        d = (kind // 3 ** (nf - 1 - f)) % 3
        if d != 2:
            out.append(("" if d == 1 else "NOT ") + FACTS[f])
    return "; ".join(out) or "every stock"


def main() -> None:
    bank = Bank()
    view = bank.view()
    scan = json.load(open("research/scans/2026-12-18.json"))
    uni = sorted(scan["rows"])
    t0 = time.time()
    b = connect.book(bank, uni, ASOF, LOOK)          # not the day cache: that one is rounded to 32 bits
    R, m, cal = b["R"], b["m"], np.asarray(b["cal"]).astype(str)
    e = R.shape[0] - 1
    assert cal[-1] == ASOF and cal[-1 - WEEK] == "2026-12-11", (cal[-1], cal[-1 - WEEK])
    f = e - WEEK
    yr = slice(f - YEAR + 1, f + 1)
    log(f"{len(uni)} stocks, {R.shape[0]} sessions, read in {time.time() - t0:.0f}s")
    E, beta = connect.residuals(R[yr], m[yr])
    sd = np.nanstd(E, axis=0)
    wk_rows = np.arange(f + 1, e + 1)
    full = np.isfinite(R[wk_rows]).all(0) & np.isfinite(sd) & (sd > 0)
    own = R[wk_rows] - beta * m[wk_rows][:, None]
    zw = own.sum(0) / (sd * np.sqrt(WEEK))
    zd = own / sd
    plain = np.prod(1 + R[wk_rows], axis=0) - 1
    mkt = float(np.prod(1 + m[wk_rows]) - 1)
    ok = full & np.isfinite(zw)
    log(f"the week: SPY {mkt * 100:+.2f}% (with its dividend); the middle stock {np.nanmedian(plain[ok]) * 100:+.2f}%, "
        f"the mean stock {np.nanmean(plain[ok]) * 100:+.2f}%; {int((plain[ok] > mkt).sum())} of {int(ok.sum())} beat SPY "
        f"({(plain[ok] > mkt).mean() * 100:.0f}%); {int((plain[ok] > 0).sum())} rose ({(plain[ok] > 0).mean() * 100:.0f}%)")
    a = np.abs(zw[ok])
    log(f"own moves of 2 usual weeks or more: {int((a >= 2).sum())} ({(a >= 2).mean() * 100:.1f}%; a bell curve gives "
        f"4.6%); of 3 or more: {int((a >= 3).sum())} ({(a >= 3).mean() * 100:.1f}%; 0.3%)")

    # ---- who left their partners ----
    C = connect.correlations(E)
    rows = []
    for i in np.where(ok)[0]:
        row = np.nan_to_num(C[i], nan=-2.0)
        p = np.argsort(-row)[:10]
        p = p[(row[p] >= connect.MIN_CORR) & ok[p]]
        if len(p) < 5:
            continue
        cpp = np.nan_to_num(C[np.ix_(p, p)], nan=0.0)
        np.fill_diagonal(cpp, 1.0)
        coef = float(row[p].mean() / cpp.mean())
        pm = float(zw[p].mean())
        gap = float(zw[i] - coef * pm)
        d = int(np.argmax(np.abs(zd[:, i])))
        rows.append((gap, i, pm, coef, float(zd[d, i]), cal[1:][wk_rows[d]], [uni[q] for q in p[:4]]))
    log(f"\n== stocks that left their partners over the week ({len(rows)} with 5 partners or more) ==")
    rows.sort(key=lambda r: -abs(r[0]))
    out_rows = []
    for gap, i, pm, coef, bigz, bigd, ps in rows[:40]:
        quiet = abs(bigz) < 2.5
        out_rows.append({"t": uni[i], "week": float(plain[i]), "z": float(zw[i]), "partners_z": pm, "apart": gap,
                         "big_day_z": bigz, "big_day": str(bigd), "quiet": bool(quiet), "partners": ps})
        log(f"  {uni[i]:6s} {plain[i] * 100:+6.1f}%  own {zw[i]:+5.2f}  partners {pm:+5.2f}  apart {gap:+5.2f}  "
            f"largest day {bigz:+5.1f} on {bigd}{'  QUIET' if quiet else ''}  ({', '.join(ps)})")
    quiet_rows = [r for r in rows if abs(r[4]) < 2.5 and abs(r[0]) >= 2.0]
    log(f"\n== quiet drifts: apart by 2 usual weeks or more with no session of 2.5 usual days ({len(quiet_rows)}) ==")
    for gap, i, pm, coef, bigz, bigd, ps in quiet_rows[:30]:
        log(f"  {uni[i]:6s} {plain[i] * 100:+6.1f}%  own {zw[i]:+5.2f}  partners {pm:+5.2f}  apart {gap:+5.2f}  "
            f"largest day {bigz:+5.1f}  ({', '.join(ps)})")

    # ---- what kind of stock led: the facts at the close of 2026-12-11 ----
    t1 = time.time()
    L = np.cumprod(1 + np.nan_to_num(R), axis=0)
    hi = L[f - 249: f + 1].max(0)
    newer = set(scan["newer_listings"])
    ind = why.industry_map(view, uni)
    dv = np.full(len(uni), np.nan)
    for j, t in enumerate(uni):
        df = shocks._series(view, t)
        if df is not None and len(df) > 70:
            d = df[df["date"].astype(str) <= "2026-12-11"].tail(60)
            dv[j] = float(np.nanmedian(d["close"].to_numpy(float) * d["volume"].to_numpy(float)))
    rawsd = np.nanstd(R[yr], axis=0)
    sec = np.array([sector(ind[t]["sic"]) if t in ind else (False,) * 4 for t in uni])
    F = np.column_stack([
        np.nansum(R[f - 4: f + 1] - m[f - 4: f + 1][:, None], axis=0) < 0,
        L[f] < L[f - 20],
        L[f] > L[f - 126],
        L[f] >= 0.95 * hi,
        L[f] <= 0.60 * hi,
        L[f] < L[f - 49: f + 1].mean(0),
        rawsd > np.nanmedian(rawsd[ok]),
        dv < np.nanmedian(dv[ok]),
        np.array([t in newer for t in uni]),
        sec[:, 0], sec[:, 1], sec[:, 2], sec[:, 3]]).astype(int)
    nf = F.shape[1]
    keep = ok & np.isfinite(dv)
    Fk = F[keep]
    cell = (Fk * (2 ** np.arange(nf - 1, -1, -1))).sum(1)
    cnt = spread3(np.bincount(cell, minlength=2 ** nf).astype(float), nf)
    allowed = cnt >= NEED
    log(f"\n== what kind of stock led ({int(keep.sum())} stocks; {int(allowed.sum()):,} of {len(cnt):,} kinds have "
        f"{NEED} stocks or more; facts built in {time.time() - t1:.0f}s) ==")
    legs = {"the fall (Mon, Tue)": np.prod(1 + R[f + 1: f + 3], axis=0) - 1,
            "the rebound (Wed to Fri)": np.prod(1 + R[f + 3: e + 1], axis=0) - 1,
            "the whole week": plain}
    ang = json.loads(_other("research/challenge/angles10.json"))
    rng = np.random.default_rng(SEED)

    def tscore(y):
        sm = spread3(np.bincount(cell, weights=y, minlength=2 ** nf), nf)
        with np.errstate(all="ignore"):
            t = (sm / cnt - y.mean()) * np.sqrt(cnt) / y.std()
        return np.where(allowed, t, np.nan), sm

    log("  each fact alone, the whole week (yes less all stocks):")
    yw = legs["the whole week"][keep]
    for q in range(nf):
        on = Fk[:, q] == 1
        log(f"    {FACTS[q]:34s} {on.sum():5d} stocks  {(yw[on].mean() - yw.mean()) * 100:+5.2f}%  "
            f"(fall {(legs['the fall (Mon, Tue)'][keep][on].mean() - legs['the fall (Mon, Tue)'][keep].mean()) * 100:+5.2f}%, "
            f"rebound {(legs['the rebound (Wed to Fri)'][keep][on].mean() - legs['the rebound (Wed to Fri)'][keep].mean()) * 100:+5.2f}%)")
    result = {}
    for name, yfull in legs.items():
        y = yfull[keep]
        ta = time.time()
        t, sm = tscore(y)
        hi_k, lo_k = int(np.nanargmax(t)), int(np.nanargmin(t))
        t_exact = time.time() - ta
        scr_hi, scr_lo = [], []
        for _ in range(20):
            ts, _sm = tscore(rng.permutation(y))
            scr_hi.append(float(np.nanmax(ts)))
            scr_lo.append(float(np.nanmin(ts)))
        tb = time.time()
        al = np.where(allowed)[0]
        zq = -qpick.standard(t[al])
        prob = qpick.amplify(zq, ang["gammas"], ang["betas"])
        reads = qpick.shots(prob, 100, rng)
        got = int(al[reads[np.argmin(zq[reads])]])
        place = int((t[al] > t[got]).sum()) + 1
        t_q = time.time() - tb
        log(f"  {name}: all stocks {y.mean() * 100:+.2f}%")
        log(f"    led:    {words(hi_k, nf)} -> {int(cnt[hi_k])} stocks, {(sm[hi_k] / cnt[hi_k]) * 100:+.2f}% "
            f"(score {t[hi_k]:+.1f}; scrambled weeks reach {np.mean(scr_hi):+.1f}, at most {max(scr_hi):+.1f})")
        log(f"    lagged: {words(lo_k, nf)} -> {int(cnt[lo_k])} stocks, {(sm[lo_k] / cnt[lo_k]) * 100:+.2f}% "
            f"(score {t[lo_k]:+.1f}; scrambled {np.mean(scr_lo):+.1f}, at most {min(scr_lo):+.1f})")
        log(f"    every kind scored in {t_exact:.2f}s; the routine's best of 100 readings: place {place:,} of "
            f"{len(al):,} ({words(got, nf)}), +{t_q:.2f}s; it read the exact best: {hi_k in set(al[reads].tolist())}")
        result[name] = {"led": words(hi_k, nf), "led_n": int(cnt[hi_k]), "led_mean": float(sm[hi_k] / cnt[hi_k]),
                        "lagged": words(lo_k, nf), "lagged_n": int(cnt[lo_k]),
                        "lagged_mean": float(sm[lo_k] / cnt[lo_k]), "all": float(y.mean())}
    json.dump({"asof": ASOF, "apart": out_rows, "kinds": result}, open(f"{OUT}/strain_stocks.json", "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
