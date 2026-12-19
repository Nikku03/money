"""The strain map: the week of 2026-12-14..18 read as one linked state, searched with the quantum routine.

Fixed before the first run (2026-12-19), nothing tuned after:
  units        6 drivers (S&P 500, 10-year yield, oil, dollar, gold, bitcoin), small against large (IWM - SPY) and
               the baskets in THEMES (equal weight, the S&P 500's move taken out).
  ties         correlation of daily moves over the 250 sessions before the week. A tie counts at |rho| >= 0.20.
  the week     each unit's five-session move in its own usual weeks (daily spread x sqrt 5), cut at +-3.
  strain       of a pair: -rho x z_i x z_j (above 0: the pair moved against its tie).
               of a group of 5: the sum over its pairs. The search: the most strained group of 5.
  the routine  brain/qpick.py of branch claude/upbeat-johnson-ucoh17 (Dicke start, Grover mixer, 3 layers), with its
               angles frozen in research/challenge/angles7.json (Q-w00), 100 readings, seed 20261219. Simulated.
  beside it    every group scored (exact), a greedy build, 100 blind draws.
  does it      measured once, not declared: on each of the 104 weeks before, the top 5% most strained tied pairs;
  resolve?     over the next five sessions, did the gap narrow (-sign(gap) x next week's gap move > 0)?
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd

from brain import connect, shocks, why
from brain.bank import Bank
from brain.sources import prices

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

ASOF, WEEK, YEAR, TIE, CUT, K, WEEKS_BACK, SEED = "2026-12-18", 5, 250, 0.20, 3.0, 5, 104, 20261219

THEMES = {
    "memory chips": "MU SNDK WDC STX",
    "chip designers": "NVDA AMD AVGO MRVL QCOM",
    "chip equipment": "LRCX AMAT KLAC TER",
    "AI servers and data centres": "DELL SMCI CRWV IREN ANET VRT",
    "big cloud platforms": "MSFT AMZN GOOGL META ORCL",
    "security software": "PANW CRWD ZS FTNT OKTA S RPD TENB QLYS",
    "IT services": "ACN CTSH EPAM IBM CDW",
    "business software": "CRM NOW ADBE WDAY INTU",
    "restaurants": "DRI TXRH CAKE EAT BLMN MCD CMG",
    "cruise lines and travel": "CCL RCL NCLH BKNG MAR",
    "airlines": "DAL UAL AAL LUV",
    "homebuilders": "LEN KBH PHM DHI TOL NVR MTH",
    "big purchases (RVs, cars)": "WGO THO KMX AN LAD",
    "big retailers": "WMT TGT COST HD LOW",
    "clothing brands": "NKE LULU RL TPR",
    "food and soap": "PG KO PEP CL GIS KMB",
    "big banks": "JPM BAC C WFC GS MS",
    "regional banks": "KEY RF CFG FITB HBAN ZION",
    "card lenders": "COF SYF AXP ALLY",
    "private credit": "ARCC OBDC FSK PSEC KKR BX APO ABR",
    "insurers": "PGR TRV ALL CB AIG",
    "oil producers": "XOM CVX COP EOG OXY",
    "utilities": "NEE DUK SO AEP D",
    "property trusts": "PLD AMT O SPG EQR",
    "drug makers": "LLY PFE MRK ABBV BMY",
    "large biotech": "VRTX REGN AMGN GILD MRNA",
    "health insurers": "UNH ELV CI HUM CVS",
    "defence": "LMT NOC GD RTX HII",
    "machinery": "CAT DE ETN PH EMR",
    "railways and parcels": "UNP CSX FDX UPS ODFL",
    "bitcoin miners": "MARA RIOT CLSK",
    "bitcoin holders and brokers": "MSTR COIN HOOD",
    "quantum stocks": "RGTI QBTS IONQ",
    "gold miners": "NEM AEM KGC",
    "phone and cable": "T VZ TMUS CMCSA CHTR",
}
DRIVER_NAMES = {"CL=F": "oil", "^TNX": "the 10-year yield", "DX-Y.NYB": "the dollar", "GC=F": "gold",
                "BTC-USD": "bitcoin"}


def log(*a):
    print(*a, flush=True)


def aligned_returns(sym: str, cal) -> np.ndarray:
    start = (date.fromisoformat(str(cal[0])) - timedelta(days=10)).isoformat()
    df = prices.fetch_daily(sym, start=start, ttl=6 * 3600)[0]
    s = pd.Series(df["close"].to_numpy(float), index=df["date"].to_numpy(dtype=str))
    s = s[~s.index.duplicated(keep="last")]
    lv = s.reindex(sorted(set(s.index) | {str(d) for d in cal})).ffill().reindex([str(d) for d in cal]).to_numpy()
    return lv[1:] / lv[:-1] - 1


def units(bank) -> tuple[list[str], np.ndarray, np.ndarray, dict]:
    members = {k: v.split() for k, v in THEMES.items()}
    tick = sorted({t for ms in members.values() for t in ms})
    look = YEAR + WEEK * (WEEKS_BACK + 2)
    b = connect.book(bank, tick, ASOF, look)
    cal, R, m = b["cal"], b["R"], b["m"]
    have = {t: j for j, t in enumerate(tick) if np.isfinite(R[-YEAR:, j]).sum() > 200}
    dropped = [t for t in tick if t not in have]
    D = connect.driver_changes(cal)
    names, cols = ["the S&P 500"], [m]
    for sym, nm in DRIVER_NAMES.items():
        if sym in D:
            names.append(nm)
            cols.append(D[sym])
    try:
        names.append("small companies against large")
        cols.append(aligned_returns("IWM", cal) - m)
    except Exception as e:  # noqa: BLE001
        names.pop()
        log("IWM not read:", e)
    kept = {}
    for nm, ms in members.items():
        js = [have[t] for t in ms if t in have]
        if len(js) >= 2:
            with np.errstate(all="ignore"):
                cols.append(np.nanmean(R[:, js], axis=1) - m)
            names.append(nm)
            kept[nm] = [t for t in ms if t in have]
    U = np.column_stack(cols)
    return names, U, np.asarray(cal[1:]).astype(str), {"dropped": dropped, "members": kept}


def week_state(U: np.ndarray, e: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(z of the week ending at row e, the year's ties before it, each unit's daily spread)."""
    yr = U[e - WEEK - YEAR + 1: e - WEEK + 1]
    sd = np.nanstd(yr, axis=0)
    C = pd.DataFrame(yr).corr(min_periods=120).to_numpy()
    C = np.nan_to_num(C)
    np.fill_diagonal(C, 0.0)
    z = np.nansum(U[e - WEEK + 1: e + 1], axis=0) / (sd * np.sqrt(WEEK))
    return z, C, sd


def strain(z: np.ndarray, C: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -CUT, CUT)
    W = -C * np.outer(zc, zc)
    W[np.abs(C) < TIE] = 0.0
    return W


def main() -> None:
    bank = Bank()
    t0 = time.time()
    names, U, cal, info = units(bank)
    n = len(names)
    e = len(cal) - 1
    log(f"units {n}; sessions {len(cal)} ({cal[0]} to {cal[-1]}); read in {time.time() - t0:.0f}s")
    log("left out (no year of prices in the bank):", " ".join(info["dropped"]) or "none")
    assert cal[e] == ASOF and cal[e - WEEK] == "2026-12-11", (cal[e], cal[e - WEEK])
    z, C, sd = week_state(U, e)
    W = strain(z, C)
    raw = np.nansum(U[e - WEEK + 1: e + 1], axis=0)

    log("\n== the week, each unit in its own usual weeks ==")
    for i in np.argsort(-z):
        unit = " pt" if names[i] == "the 10-year yield" else "%"
        mv = raw[i] if names[i] == "the 10-year yield" else raw[i] * 100
        rel = "" if i < 7 else " against the S&P 500"
        log(f"  {names[i]:32s} {z[i]:+5.2f} usual weeks  ({mv:+.2f}{unit}{rel})")

    log("\n== inside the most stretched baskets (each stock's week, plain) ==")
    bk = connect.book(bank, sorted({t for ms in info["members"].values() for t in ms}), ASOF, WEEK + 1)
    wk = {t: float(np.nanprod(1 + np.nan_to_num(bk["R"][-WEEK:, j])) - 1) for j, t in enumerate(bk["tickers"])}
    for i in list(np.argsort(z)[:8]) + list(np.argsort(-z)[:4]):
        if names[i] in info["members"]:
            log(f"  {names[i]}: " + ", ".join(f"{t} {wk[t] * 100:+.1f}%" for t in info["members"][names[i]]))
    log("\n== the most strained pairs (tied over the year, moved against the tie this week) ==")
    iu = np.triu_indices(n, 1)
    order = np.argsort(-W[iu])
    pairs = []
    for o in order[:14]:
        i, j = iu[0][o], iu[1][o]
        pairs.append({"a": names[i], "b": names[j], "tie": float(C[i, j]), "za": float(z[i]), "zb": float(z[j]),
                      "strain": float(W[i, j])})
        log(f"  {W[i, j]:5.2f}  {names[i]} ({z[i]:+.1f}) and {names[j]} ({z[j]:+.1f}); tie {C[i, j]:+.2f}")
    tied = np.abs(C[iu]) >= TIE
    log(f"  tied pairs {int(tied.sum())} of {len(tied)}; strained (above 0) {int((W[iu] > 0).sum())}; "
        f"sum of strain {W[iu].sum():+.1f}")

    # each unit against everything it is tied to (the joint reading, shrunk)
    Cr = 0.75 * (C + np.eye(n)) + 0.25 * np.eye(n)
    P = np.linalg.inv(Cr)
    zc = np.clip(z, -CUT, CUT)
    mu = -(P @ zc - np.diag(P) * zc) / np.diag(P)
    res = (zc - mu) * np.sqrt(np.diag(P))
    log("\n== each unit against what its ties say (the joint reading) ==")
    for i in np.argsort(-np.abs(res))[:10]:
        log(f"  {names[i]:32s} moved {z[i]:+5.2f}; its ties say {mu[i]:+5.2f}; apart by {res[i]:+5.2f}")

    # ---- the search: the most strained group of K ----
    log(f"\n== the search: the most strained group of {K} among {n} units ==")
    t1 = time.time()
    idx = qpick.mixes(n, K)
    sc = qpick.score(np.zeros(n), -np.triu(W, 1), idx)            # lower is better: minus the strain
    best = int(np.argmin(sc))
    t_exact = time.time() - t1
    log(f"  every group scored: {len(idx):,} groups in {t_exact:.2f}s; the most strained: "
        f"{', '.join(names[i] for i in idx[best])} (strain {-sc[best]:.2f})")
    ang = json.loads(_other("research/challenge/angles7.json"))["angles"]["Q-w00"]["3"]
    t2 = time.time()
    zs = qpick.standard(sc)
    prob = qpick.amplify(zs, ang["gammas"], ang["betas"])
    rng = np.random.default_rng(SEED)
    reads = qpick.shots(prob, 100, rng)
    got = int(reads[np.argmin(sc[reads])])
    t_q = time.time() - t2
    rank = np.argsort(np.argsort(sc))
    top = max(1, int(len(sc) * 0.001))
    tail = float(prob[rank < top].sum())
    log(f"  the quantum routine (simulated; needs every group's score first): +{t_q:.2f}s; its best of 100 readings: "
        f"{', '.join(names[i] for i in idx[got])} (strain {-sc[got]:.2f}); place {rank[got] + 1:,} of {len(sc):,}")
    log(f"  one reading lands in the best 0.1% with chance {tail * 100:.2f}% (blind 0.10%, Grover's rate "
        f"{qpick.ceiling(0.001, 3) * 100:.2f}%); the exact best was read: {best in set(reads.tolist())}")
    t3 = time.time()
    i0, j0 = np.unravel_index(np.argmax(np.triu(W, 1)), W.shape)
    grp = [int(i0), int(j0)]
    while len(grp) < K:
        add = [(W[c, grp].sum(), c) for c in range(n) if c not in grp]
        grp.append(max(add)[1])
    t_g = time.time() - t3
    gs = sum(W[a, b] for x, a in enumerate(grp) for b in grp[x + 1:])
    log(f"  a greedy build: {t_g * 1000:.2f} ms; {', '.join(names[i] for i in sorted(grp))} (strain {gs:.2f})")
    blind = rng.integers(0, len(sc), 100)
    log(f"  100 blind draws: best place {rank[blind].min() + 1:,}")
    g = qpick.two_qubit_gates(n, K, 3)
    log(f"  on a real machine: {g['qubits']} qubits and {g['spare qubits']} spare, about {g['total']:,} two-qubit gates")
    log("  the ten most strained groups:")
    for o in np.argsort(sc)[:10]:
        log(f"    {-sc[o]:5.2f}  " + ", ".join(names[i] for i in idx[o]))

    # ---- the ties that next week's dated events pull on ----
    log("\n== what moved with what over the year (ties, daily; the S&P 500 taken out of the baskets) ==")
    for key in ("the 10-year yield", "homebuilders", "restaurants", "big retailers", "memory chips", "bitcoin",
                "private credit", "oil"):
        if key not in names:
            continue
        i = names.index(key)
        o = np.argsort(-C[i])
        up = ", ".join(f"{names[j]} {C[i, j]:+.2f}" for j in o[:4])
        dn = ", ".join(f"{names[j]} {C[i, j]:+.2f}" for j in o[::-1][:4])
        log(f"  {key}: with it {up}; against it {dn}")

    # ---- does strain resolve? measured once on the 104 weeks before ----
    log(f"\n== does a strained pair come back the next week? ({WEEKS_BACK} weeks before, measured once) ==")
    wk_s, wk_all, n_s = [], [], 0
    last = None
    for w in range(1, WEEKS_BACK + 1):
        ee = e - WEEK * w
        zz, CC, sdd = week_state(U, ee)
        WW = strain(zz, CC)
        nxt = np.nansum(U[ee + 1: ee + WEEK + 1], axis=0) / (sdd * np.sqrt(WEEK))
        ti = np.abs(CC[iu]) >= TIE
        wv = WW[iu][ti]
        s = np.sign(CC[iu][ti])
        gap = zz[iu[0][ti]] - s * zz[iu[1][ti]]
        gap2 = nxt[iu[0][ti]] - s * nxt[iu[1][ti]]
        conv = -np.sign(gap) * gap2
        cutv = np.quantile(wv, 0.95)
        pick = (wv >= cutv) & (wv > 0)
        if pick.sum():
            wk_s.append(float(conv[pick].mean()))
            n_s += int(pick.sum())
        wk_all.append(float(conv.mean()))
        if w == 1:
            ii, jj = iu[0][ti][pick], iu[1][ti][pick]
            o = np.argsort(-wv[pick])[:8]
            last = [(names[ii[q]], names[jj[q]], float(wv[pick][q]), float(conv[pick][q])) for q in o]
            last_share = float((conv[pick] > 0).mean())
    wk_s, wk_all = np.array(wk_s), np.array(wk_all)
    from math import comb

    def sign_p(k, nn):
        return sum(comb(nn, x) for x in range(k, nn + 1)) / 2 ** nn
    up = int((wk_s > 0).sum())
    log(f"  strained pairs: {n_s:,} over {len(wk_s)} weeks; the gap narrowed by a mean {wk_s.mean():+.3f} usual weeks "
        f"the week after (all tied pairs {wk_all.mean():+.3f}); narrowed in {up} of {len(wk_s)} weeks "
        f"(sign test p {sign_p(up, len(wk_s)):.3f}); "
        f"t over weeks {wk_s.mean() / (wk_s.std(ddof=1) / np.sqrt(len(wk_s))):+.2f}")
    half = len(wk_s) // 2
    log(f"  by halves: the later 52 weeks {wk_s[:half].mean():+.3f}, the earlier 52 {wk_s[half:].mean():+.3f}")
    log(f"  the week before (ended 2026-12-11): its strained pairs narrowed this week in {last_share * 100:.0f}%:")
    for a, b2, wv_, cv in last:
        log(f"    {a} and {b2}: strain {wv_:.2f}; this week the gap moved {cv:+.2f} (above 0: narrowed)")

    json.dump({"asof": ASOF, "units": names, "z": [float(x) for x in z], "pairs": pairs,
               "best_group": [names[i] for i in idx[best]], "best_strain": float(-sc[best]),
               "routine_group": [names[i] for i in idx[got]], "t_exact": t_exact, "t_routine": t_q,
               "resolve_mean": float(wk_s.mean()), "resolve_weeks_up": up, "resolve_weeks": int(len(wk_s)),
               "members": info["members"], "dropped": info["dropped"]},
              open(f"{OUT}/strain_units.json", "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
