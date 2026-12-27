"""Do our size forecasts beat what the options charge, after the cost of trading? (O2a-O2d; docs/OPTIONS.md)

    python -m brain optsize build          # the pairs and both forecasts, under var/free/
    python -m brain optiontest explore     # the same readings on TRAIN, 2019-2023 (prints, records nothing)
    python -m brain optiontest declare     # after committing the code
    python -m brain optiontest test        # once; then commit the ledger and research/RESULTS.md

Asked on 2026-12-27 ("yes, load the free data and run the test"). W1 (any week) and M1 (across a report) forecast how
far a stock moves, and both passed against the stock's own history. An option pair charges for the same thing. A row is
one pair held to its expiry (``brain/optsize.py``): bought at both asks or sold at both bids, a fee each way, settled on
the stock's own close. The forecasts were fitted on 2011-2023; every choice below was made on option quotes of
2019-2023 alone.

O2a  Any week, does W1 know something the price does not? Each week, among stocks with a buy-sell gap of at most
     GAP_INFO of the pair's price and no report due, the rank correlation of forecast / price with payoff / price. The
     ratio is read off the stock's *next* expiry (``ratio2``), so a quote that is off by chance cannot look like skill.
O2b  Any week, does following W1 make money after costs? Each week, among stocks with a gap of at most GAP_WEEK, buy
     the fifth of pairs that look cheapest and sell the fifth that look dearest: the mean of the two sides' returns
     per dollar of the pair.
O2c, O2d  The same two questions across earnings reports, with M1, among gaps of at most GAP_INFO.

Each statistic is the mean over calendar months of the weekly readings, with a one-sided sign-flip p. A test passes
when the mean is positive with p < 0.05; its controls hold (forecasts shuffled among each week's stocks reach p < 0.05
in at most 10% of draws, and a forecast that knows the payoff reaches p < 0.01); and Benjamini-Hochberg q < 0.10 across
every gated test in the ledger. TEST is every snapshot of 2024-01-01..2026-09-30 whose pair has expired.

The stocks are those in the bank, so companies bought or failed since are missing. Reported, not gated: what always
buying or selling returned, the same rules filled at the middle of the quotes, every gap, and the 60-session
volatility in W1's place. The result is written whatever it says.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from brain import config, freedata, optsize
from brain.bank import canon
from brain.research import ledger
from brain.research import promisetest as pt
from brain.research.eventtest import boot_interval, flip_p
from brain.research.fdatest2 import ranks
from brain.research.forecast_tests import Refused, is_trial, paths
from brain.timeutil import now_iso

KIND = "options"
IDS = ("O2a", "O2b", "O2c", "O2d")
GATE_TYPE = {"O2a": "info", "O2b": "money", "O2c": "info", "O2d": "money"}
SETTING = {"O2a": "week", "O2b": "week", "O2c": "report", "O2d": "report"}
QUESTION = {"O2a": "any week: does our size forecast (W1) know something the option price does not",
            "O2b": "any week: does buying the cheapest fifth of pairs and selling the dearest make money after costs",
            "O2c": "across a report: does our earnings-move forecast (M1) know something the option price does not",
            "O2d": "across a report: does buying the cheapest fifth of pairs and selling the dearest make money after costs"}
VERSION = 1
TRAIN, TEST = ("2019-02-01", "2023-12-31"), ("2024-01-01", "2026-09-30")
GAP_INFO, GAP_WEEK = 0.25, 0.10
GAP = {"O2a": GAP_INFO, "O2b": GAP_WEEK, "O2c": GAP_INFO, "O2d": GAP_INFO}
FIFTH = 0.2
MIN_ROWS = {"week": 20, "report": 10}          # stocks a week needs for a reading
P_MAX, PLACEBO_FPR_MAX, ORACLE_P_MAX = 0.05, 0.10, 0.01
N_FLIP, N_BOOT, N_PLACEBO, SEED = 10000, 2000, 200, 61
MODELS = ("knowledge/scan_w1.json", "knowledge/moves_m1.json")
HERE = Path(__file__).resolve()


def code_files() -> list[Path]:
    from brain import (
        bank,
        episodes,
        events,
        metrics,
        moves,
        scan,
        series,
        shocks,
        timeutil,
    )
    from brain.research import eventtest, fdatest2
    return [HERE, *(Path(m.__file__).resolve() for m in (optsize, freedata, scan, shocks, moves, episodes, events, bank,
                                                         metrics, series, timeutil, eventtest, fdatest2))]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def code_sha() -> str:
    h = hashlib.sha256()
    for p in code_files():
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


# ---------- the statistics (pure) ----------
def corr(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else 0.0


def sides(ratio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rows to buy (the highest fifth of forecast / price) and to sell (the lowest)."""
    o = np.argsort(ratio, kind="stable")
    k = max(1, int(len(ratio) * FIFTH))
    return o[-k:], o[:k]


def groups(R: dict, tid: str) -> list[np.ndarray]:
    """Each week's rows for a test: within its gap, with the ratio it reads, in weeks with enough stocks."""
    key = "ratio2" if GATE_TYPE[tid] == "info" else "ratio"
    use = np.flatnonzero((R["gap"] <= GAP[tid]) & np.isfinite(R[key]) & np.isfinite(R["got"]))
    wk = optsize.week_of(R["rep"] if SETTING[tid] == "report" else R["sess"])[use]
    out = [use[wk == w] for w in np.unique(wk)]
    return [g for g in out if len(g) >= MIN_ROWS[SETTING[tid]]]


def reading(R: dict, g: np.ndarray, ratio: np.ndarray, tid: str) -> float:
    if GATE_TYPE[tid] == "info":
        return corr(ratio, R["got"][g])
    b, s = sides(ratio)
    return float((R["buy"][g[b]].mean() + R["sell"][g[s]].mean()) / 2)


def monthly(months: list[str], x: list[float]) -> np.ndarray:
    m, x = np.array(months), np.array(x, float)
    return np.array([x[m == u].mean() for u in np.unique(m)])


def evaluate(R: dict, tid: str, *, n_flip: int = N_FLIP, n_placebo: int = N_PLACEBO, rng=None) -> dict:
    rng = rng or np.random.default_rng(SEED)
    G = groups(R, tid)
    if not G:
        raise Refused(f"{tid}: no week has enough option pairs")
    key = "ratio2" if GATE_TYPE[tid] == "info" else "ratio"
    mon = [freedata.iso(int(R["sess"][g].max()))[:7] for g in G]
    m = monthly(mon, [reading(R, g, R[key][g], tid) for g in G])
    hits = sum(flip_p(monthly(mon, [reading(R, g, rng.permutation(R[key][g]), tid) for g in G]), 1, 999, rng) < P_MAX
               for _ in range(n_placebo))
    oracle = flip_p(monthly(mon, [reading(R, g, R["got"][g], tid) for g in G]), 1, n_flip, rng)
    fpr = hits / n_placebo if n_placebo else 0.0
    every = np.concatenate(G)

    def mean(f) -> float:
        return float(monthly(mon, [f(g) for g in G]).mean())

    def side(col: str, which: int, r: str = "ratio"):
        return lambda g: float(R[col][g[sides(R[r][g])[which]]].mean())
    out = {"rows": len(every), "stocks": len(set(R["sym"][every].tolist())), "weeks": len(G), "months": len(m),
           "first": min(mon), "last": max(mon), "stat": float(m.mean()), "interval90": boot_interval(m, N_BOOT, rng),
           "months_positive": int((m > 0).sum()), "p": flip_p(m, 1, n_flip, rng),
           "gap": float(np.median(R["gap"][every])), "sessions": float(np.median(R["n"][every])),
           "priced": float(R["priced"][every].mean()), "said": float(R["said"][every].mean()),
           "paid": float(R["paid"][every].mean()),
           "rank_priced": mean(lambda g: corr(R["priced"][g], R["paid"][g])),
           "rank_said": mean(lambda g: corr(R["said"][g], R["paid"][g])),
           "own_quote": mean(lambda g: corr(R["ratio"][g], R["got"][g])),
           "buy": mean(side("buy", 0)), "sell": mean(side("sell", 1)),
           "buy_mid": mean(side("buy_mid", 0)), "sell_mid": mean(side("sell_mid", 1)),
           "all_buy": mean(lambda g: float(R["buy"][g].mean())), "all_sell": mean(lambda g: float(R["sell"][g].mean())),
           "controls": {"placebo_fpr": fpr, "n_placebo": n_placebo, "oracle_p": oracle,
                        "pass": bool(fpr <= PLACEBO_FPR_MAX and oracle <= ORACLE_P_MAX)}}
    if "base" in R:
        k = "base2" if key == "ratio2" else "base"
        out["base"] = mean(lambda g: reading(R, g, R[k][g], tid))
    return out


def gate_of(m: dict) -> dict:
    g = {"stat_positive": m["stat"] > 0, "p_ok": m["p"] < P_MAX, "controls": m["controls"]["pass"]}
    g["pass"] = bool(all(g.values()))
    return g


def words(tid: str, m: dict) -> str:
    def pc(x: float, d: int = 1) -> str:
        return f"{x * 100:+.{d}f}%"
    c = m["controls"]
    head = (f"{m['rows']} pairs of {m['stocks']} stocks in {m['weeks']} weeks of {m['months']} months (middle gap "
            f"{m['gap'] * 100:.0f}% of the price, {m['sessions']:.0f} sessions to expiry). On average the options charged "
            f"{m['priced'] * 100:.2f}% of the stock's price, our forecast said {m['said'] * 100:.2f}%, the pairs paid "
            f"{m['paid'] * 100:.2f}%.")
    if GATE_TYPE[tid] == "info":
        mid = (f" Rank correlation of forecast / price (read off the next expiry) with payoff / price {m['stat']:+.3f} "
               f"(positive in {m['months_positive']} of {m['months']} months; read off the pair's own quote, noise "
               f"included, {m['own_quote']:+.3f}). The prices ranked the moves at {m['rank_priced']:+.3f}, our forecast at "
               f"{m['rank_said']:+.3f}.")
    else:
        mid = (f" After costs {pc(m['stat'])} per dollar of pair (positive in {m['months_positive']} of {m['months']} "
               f"months): buying the cheapest fifth {pc(m['buy'])}, selling the dearest fifth {pc(m['sell'])}. At the "
               f"middle of the quotes, with no fee, {pc(m['buy_mid'])} and {pc(m['sell_mid'])}. Buying every pair "
               f"{pc(m['all_buy'])}, selling every pair {pc(m['all_sell'])}.")
    if "base" in m:
        b = f"{m['base']:+.3f}" if GATE_TYPE[tid] == "info" else pc(m["base"])
        mid += f" With the 60-session volatility in W1's place: {b}."
    return head + mid + (f" Shuffled forecasts reached p < 0.05 in {c['placebo_fpr'] * 100:.1f}% of {c['n_placebo']} draws; "
                         f"knowing the payoff, p {c['oracle_p']:.4f}.")


# ---------- the rows ----------
def rows(span: tuple[str, str]) -> tuple[dict[str, dict], dict]:
    P, E, left, sessions = optsize.load(*span)
    W = optsize.weekly(P)
    B = optsize.weekly(P, "base")
    W["base"], W["base2"] = B["ratio"], B["ratio2"]
    return {"week": W, "report": optsize.reports(P, E, sessions)}, left


def spec(tid: str) -> dict:
    return {"id": tid, "version": VERSION, "train": list(TRAIN), "test": list(TEST), "gate_type": GATE_TYPE[tid],
            "setting": SETTING[tid], "gap_max": GAP[tid], "fifth": FIFTH, "min_rows": MIN_ROWS[SETTING[tid]],
            "pair": {"fee": optsize.FEE, "near": optsize.NEAR, "parity": optsize.PARITY, "agree": optsize.AGREE,
                     "sessions": [optsize.MIN_N, optsize.MAX_N], "next_max": optsize.MAX_N2, "due_days": optsize.DUE,
                     "market": optsize.MARKET},
            "code_sha": code_sha(), "models": {m: _sha(config.ROOT / m) for m in MODELS},
            "universes": {n: _sha(config.ROOT / "universe" / f"{n}.json") for n in optsize.LISTS},
            "n_flip": N_FLIP, "n_boot": N_BOOT, "n_placebo": N_PLACEBO, "seed": SEED,
            "gate": {"stat_gt": 0.0, "p_lt": P_MAX, "bh_q_lt": 0.10, "placebo_fpr_max": PLACEBO_FPR_MAX,
                     "oracle_p_max": ORACLE_P_MAX}}


def spec_sha(s: dict) -> str:
    return hashlib.sha256(canon(s).encode()).hexdigest()[:16]


def lineage_problem(commit: str | None) -> str | None:
    if not commit:
        return "the declaration has no commit"
    if pt._git("merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
        return f"HEAD is not the declare commit {commit[:12]} or a descendant of it"
    root = config.ROOT.resolve()
    files = [p.relative_to(root).as_posix() for p in code_files()] + list(MODELS)
    changed = [x for x in pt._git("diff", "--name-only", commit, "HEAD", "--", *files).stdout.splitlines() if x.strip()]
    return f"code changed since the declare commit {commit[:12]}: {', '.join(changed)}" if changed else None


def committed_declaration(tid: str, sha: str) -> bool:
    r = pt._git("show", "HEAD:research/ledger.jsonl")
    for line in r.stdout.splitlines() if r.returncode == 0 else []:
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get("op") == "declare" and rec.get("kind") == KIND \
                and rec.get("id") == tid and rec.get("spec_sha") == sha:
            return True
    return False


def _declared(recs: list[dict], tid: str) -> dict | None:
    return next((r for r in recs if r["op"] == "declare" and r.get("kind") == KIND and r["id"] == tid), None)


def declare(*, trial: bool = False, log=print) -> list[dict]:
    trial = is_trial(trial)
    led, _ = paths(trial)
    if not trial and (dirty := pt.tree_dirty()):
        raise Refused("commit brain/, knowledge/ and universe/ first; a declaration pins the committed code: "
                      + "; ".join(dirty))
    out = []
    for tid in IDS:
        s = spec(tid)
        have = _declared(ledger.read(led), tid)
        if have:
            if have["spec_sha"] != spec_sha(s):
                raise Refused(f"{tid} was declared with a different spec; a change is a new id")
            if log:
                log(f"{tid} is already declared ({have['spec_sha']})")
            continue
        rec = {"op": "declare", "kind": KIND, "id": tid, "spec_sha": spec_sha(s), "spec": s, "at": now_iso(),
               **ledger.git_state()}
        ledger.append(rec, led)
        out.append(rec)
        if log:
            log(f"declared {tid} ({rec['spec_sha']}): {QUESTION[tid]}; commit the ledger before running")
    return out


def test(*, trial: bool = False, log=print, data: tuple[dict, dict] | None = None, n_flip: int = N_FLIP,
         n_placebo: int = N_PLACEBO) -> list[dict]:
    """Run every declared test without a result, once. ``data`` replaces the TEST rows (trials only)."""
    from brain.research import run
    trial = is_trial(trial)
    led, res = paths(trial)
    recs = ledger.read(led)
    decls = {}
    for tid in IDS:
        decl = _declared(recs, tid)
        if decl is None:
            raise Refused(f"{tid} is not declared")
        if spec_sha(decl["spec"]) != decl["spec_sha"]:
            raise Refused(f"{tid}: its declared spec does not match its spec_sha")
        if not trial:
            if data is not None or n_flip != N_FLIP or n_placebo != N_PLACEBO:
                raise Refused("only a trial takes other data or fewer draws")
            if dirty := pt.tree_dirty():
                raise Refused("the working tree has changes under brain/, knowledge/ or universe/: " + "; ".join(dirty))
            if why := lineage_problem(decl.get("commit")):
                raise Refused(f"{tid}: {why}")
            if decl["spec"] != spec(tid):
                raise Refused(f"{tid}: the code, a model or a universe file is not the declared one")
            if not committed_declaration(tid, decl["spec_sha"]):
                raise Refused(f"{tid}: commit the ledger with its declaration first")
        decls[tid] = decl
    todo = [t for t in IDS if not any(r["op"] == "result" and r.get("kind") == KIND and r["id"] == t for r in recs)]
    if not todo:
        if log:
            log("every O2 test already has its result")
        return []
    R, left = data or rows(TEST)
    out = []
    for tid in todo:
        m = evaluate(R[SETTING[tid]], tid, n_flip=n_flip, n_placebo=n_placebo)
        gate = gate_of(m)
        rec = {"op": "result", "kind": KIND, "id": tid, "spec_sha": decls[tid]["spec_sha"], "gate_type": GATE_TYPE[tid],
               "metrics": {**{k: v for k, v in m.items() if k != "controls"}, "left_out": left, "question": QUESTION[tid],
                           "words": words(tid, m)},
               "controls": m["controls"], "gate": gate, "p": m["p"], "at": now_iso(), **ledger.git_state()}
        ledger.append(rec, led)
        out.append(rec)
        if log:
            log(f"{tid}: {rec['metrics']['words']} p {m['p']:.4f}. Gate {'met' if gate['pass'] else 'not met'}.")
    run.report(led, res)
    if log:
        log(f"wrote {res}" + ("" if trial else "; commit the ledger and RESULTS.md, whatever they say"))
    return out


def explore(log=print) -> dict:
    """The same four readings on TRAIN: what the rules were chosen on. Records nothing."""
    R, left = rows(TRAIN)
    log(f"TRAIN {TRAIN[0]}..{TRAIN[1]}: {left}")
    out = {}
    for tid in IDS:
        out[tid] = m = evaluate(R[SETTING[tid]], tid, n_placebo=50)
        log(f"{tid}: {words(tid, m)} 90% interval {m['interval90'][0]:+.3f}..{m['interval90'][1]:+.3f}, p {m['p']:.4f}")
    return out


def _cmd(a) -> int:
    {"explore": lambda: explore(), "declare": lambda: declare(trial=a.trial), "test": lambda: test(trial=a.trial)}[a.action]()
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("optiontest", help="O2a-O2d: our size forecasts against what the options charge (docs/OPTIONS.md)")
    p.add_argument("action", choices=["explore", "declare", "test"])
    p.add_argument("--trial", action="store_true", help="a trial run: a scratch ledger, no git checks")
    p.set_defaults(fn=_cmd)
