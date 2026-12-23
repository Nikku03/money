"""The whole market tonight as one state (rules in market_run.py), and our simulator holding it in 12 qubits.

A description, not a forecast: on 2011-2023 none of the four questions asked of this state earned its costs
(research/wholemarket/out/train_2011_2023.out). Closes to 2026-12-21 are the bank's; the last two are the 4 p.m.
prices read from the price service on the days themselves, without dividends.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import types
from collections import defaultdict

import numpy as np

sys.path.insert(0, "research/wholemarket")
import market_run as mr  # noqa: E402


def simulator():
    """The quantum machine's exact list (research/quantum/one_lib.py of the other branch), read from git, not merged."""
    src = subprocess.run(["git", "show", "origin/claude/upbeat-johnson-ucoh17:research/quantum/one_lib.py"],
                         capture_output=True, text=True, check=True).stdout
    a = src.index("def list_run(")
    b = src.index("\ndef ", a + 5)
    mod = types.ModuleType("one_list")
    mod.np = np
    exec(compile(src[a:b], "one_lib.py", "exec"), mod.__dict__)     # noqa: S102 - our own code, from git
    return mod.list_run


def load(v: np.ndarray) -> list:
    """The turns and links that write the real numbers v (length one, 4,096 of them) into 12 qubits."""
    n = int(np.log2(len(v)))
    G = []

    def cnot(c, t):
        G.extend([("z", t), ("t", t, np.pi / 2), ("l", c, t), ("z", t), ("t", t, np.pi / 2)])
    sizes = [v]
    for _ in range(n - 1):
        sizes.append(np.sqrt((sizes[-1].reshape(-1, 2) ** 2).sum(1)))
    for k in range(n):
        x = sizes[n - 1 - k].reshape(-1, 2)
        th = 2 * np.arctan2(x[:, 1], x[:, 0])
        g = np.arange(2 ** k) ^ (np.arange(2 ** k) >> 1)
        sign = np.array([[(-1.0) ** bin(int(j) & int(q)).count("1") for j in range(2 ** k)] for q in g])
        for i, a in enumerate(sign @ th / 2 ** k):
            G.append(("t", k, float(a)))
            if k:
                bit = bin(int(g[i] ^ g[(i + 1) % 2 ** k])).count("0") and int(np.log2(g[i] ^ g[(i + 1) % 2 ** k]))
                cnot(k - 1 - bit, k)
    return G


def undo(G: list) -> list:
    return [(g[0], g[1], -g[2]) if g[0] == "t" else g for g in G[::-1]]


def main() -> None:
    S = sys.argv[1]
    z = dict(np.load(S + "/panel.npz"))
    vix = np.load(S + "/vix.npy")
    rows = json.load(open("var/explorer/data.json"))["rows"]
    ind = dict(zip(rows["Ticker"], rows["Industry"]))
    q2, q3 = (json.load(open(f"{S}/{n}.json"))["q"] for n in ("pre1223", "post1223"))
    a1 = np.array([(q2.get(t) or {}).get("close") or np.nan for t in z["t"]], float)
    a0 = np.array([(q2.get(t) or {}).get("prev") or np.nan for t in z["t"]], float)
    a2 = np.array([(q3.get(t) or {}).get("close") or np.nan for t in z["t"]], float)
    f1, f2 = a1 / a0, a2 / a1
    base = z["A"][-1].astype(float)
    ext = np.stack([base * f1, base * f1 * f2])
    for k in "OCA":
        z[k] = np.vstack([z[k], ext if k == "A" else z["C"][-1:] * (ext / base)]).astype(np.float64)
    z["V"] = np.vstack([z["V"], z["V"][-1:], z["V"][-1:]])
    z["cal"] = np.r_[z["cal"], ["2026-12-22", "2026-12-23"]]
    np.savez(S + "/panel_now.npz", **z)
    m = mr.Market(S + "/panel_now.npz", np.r_[vix, vix[-1], vix[-1]], "2026-12-23")
    t = len(m.cal) - 1
    e = m.eligible(t)
    A = m.close
    wk, dy = A[t] / A[t - 5] - 1, A[t] / A[t - 1] - 1
    print(f"tonight, {m.cal[t]}: {int(e.sum())} stocks in one state")
    for nm, v in (("today", dy), ("five sessions", wk)):
        print(f"  {nm}: SPY {v[m.spy] * 100:+.1f}%, the middle stock {np.median(v[e]) * 100:+.1f}%, {np.mean(v[e] > 0) * 100:.0f}% rose")
    hist = []
    for s in list(range(300, t, 5)) + [t]:
        lam, _ = mr.patterns(np.where(m.eligible(s), np.nan_to_num(m.x[s - 19: s + 1]), 0.0), 1)
        hist.append((mr.themes(lam), lam[0]))
    h = np.array(hist)
    print(f"  separate themes in the last 20 days: {h[-1, 0]:.1f} (since 2011: middle {np.median(h[:, 0]):.1f}, lowest "
          f"{h[:, 0].min():.1f}, highest {h[:, 0].max():.1f}; fewer than tonight in {np.mean(h[:, 0] < h[-1, 0]) * 100:.0f}% of weeks); "
          f"the largest holds {h[-1, 1] * 100:.0f}%")
    X = np.where(e, np.nan_to_num(m.x[t - 5 - mr.YEAR + 1: t - 4]), 0.0)
    _, V = mr.patterns(X, mr.PATTERNS)
    w = np.where(e, np.nan_to_num(m.w[t]), 0.0)
    c = V.T @ w
    told = V @ c
    print(f"  the 20 patterns of the past year tell {np.sum(c ** 2) / np.sum(w ** 2) * 100:.0f}% of the five sessions' state")
    big = [i for i in {ind.get(x) for x in m.t[e]} if i]
    code = np.array([ind.get(x, "") for x in m.t])
    G = {i: np.flatnonzero(e & (code == i)) for i in big}
    G = {i: j for i, j in G.items() if len(j) >= 8}
    for p in np.argsort(-np.abs(c))[:4]:
        v = V[:, p] * np.sign(c[p])
        o = sorted(((float(v[j].mean()), i) for i, j in G.items()))
        print(f"  pattern holding {c[p] ** 2 / np.sum(w ** 2) * 100:.0f}%: up {'; '.join(i for _, i in o[::-1][:3])} | down {'; '.join(i for _, i in o[:3])}")
    for nm, v in (("today", dy), ("five sessions", wk)):
        o = sorted((float(np.median(v[j])) * 100, len(j), i) for i, j in G.items())
        print(f"  industries, {nm}: best " + "; ".join(f"{i} {a:+.1f}% ({k})" for a, k, i in o[::-1][:5]))
        print("     worst " + "; ".join(f"{i} {a:+.1f}% ({k})" for a, k, i in o[:5]))
    gap = np.where(e, w - told, np.nan)
    o = np.argsort(np.nan_to_num(gap))
    ok = np.isfinite(dy) & (m.dv[t] >= 2e7)
    print("  furthest below what the year's patterns say ($20m a day or more): " + ", ".join(f"{m.t[i]} {wk[i] * 100:+.0f}%" for i in o if ok[i] and e[i])[:230])
    print("  furthest above: " + ", ".join(f"{m.t[i]} {wk[i] * 100:+.0f}%" for i in o[::-1] if ok[i] and e[i])[:230])
    now = m.state(t)
    lib = np.arange(130, t - 5)
    sim = np.array([m.state(s) @ now for s in lib])
    pick, taken = [], np.zeros(len(lib) + 9, bool)
    for i in np.argsort(-sim):
        if not taken[i]:
            pick.append(int(i))
            taken[max(0, i - 4): i + 5] = True
        if len(pick) == 25:
            break
    nxt = np.array([m.ahead(int(lib[i]))[m.spy] for i in pick])
    print("  weeks most like this one: " + ", ".join(f"{m.cal[lib[i]]} ({sim[i]:.2f})" for i in pick[:6]))
    print(f"  SPY's week after the 25 most alike: mean {np.nanmean(nxt) * 100:+.2f}%, rose {np.mean(nxt > 0) * 100:.0f}% (all weeks since "
          f"2011: rose {np.nanmean(np.array([m.ahead(s)[m.spy] for s in lib]) > 0) * 100:.0f}%). This question FAILED on 2011-2023.")
    # the simulator: tonight and the most alike week, 12 qubits each
    run = simulator()
    pad = lambda v: np.r_[v, np.zeros(4096 - len(v))]
    a, b = pad(now), pad(m.state(int(lib[pick[0]])))
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    t0 = time.time()
    Ga, Gb = load(a), undo(load(b))
    psi = np.zeros(4096)
    psi[0] = 1.0
    psi = run(12, Ga, psi)
    err = float(np.abs(psi - a).max())
    out = run(12, Gb, psi)
    p0 = float(out[0] ** 2)
    sec = time.time() - t0
    shots = np.random.default_rng(20261223).binomial(1000, p0) / 1000
    t1 = time.time()
    dot = float(a @ b)
    links = sum(g[0] == "l" for g in Ga + Gb)
    print(f"  the simulator, 12 qubits: tonight's market written in with {len([g for g in Ga if g[0] == 'l'])} links, largest error {err:.1e}; "
          f"likeness squared read as {p0:.4f} (1,000 readings: {shots:.3f}); plain arithmetic {dot ** 2:.4f}")
    print(f"  time: simulator {sec:.2f} s for one pair ({links} links); plain arithmetic {(time.time() - t1) * 1e6:.0f} millionths of a second")


if __name__ == "__main__":
    main()
