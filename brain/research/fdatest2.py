"""How big a move, and which stocks lean down, across an FDA decision date (U2a, U3a; docs/FDADATES.md).

    python -m brain fdatest2 fit          # TRAIN's decision quantiles -> knowledge/fda_range.json
    python -m brain fdatest2 declare      # after committing the code and the table
    python -m brain fdatest2 test         # once; then commit the ledger and research/RESULTS.md

Asked on 2026-11-30: "and what about predicting the move and direction of these upcoming sec filings?" U1a (PASS)
says the group of decision dates leans down. These ask it of each decision. On decision dates of 2011-2023
(``research/fdadates/explore_size_dir_train.py`` and its log; 379 events with a year of prices before):

Size. The move from the close of d-1 to the close of d+1, against SPY, in units of the stock's usual two-session
move (sd2: its daily move against SPY over the 250 sessions to d-1, times sqrt 2), had quantiles 5% -5.94, 16%
-1.92, 50% -0.32, 84% +0.78, 95% +1.97: wider than usual and leaning down. The stock's plain usual range (sd2,
normal) held 60% and 73% where it should hold 68% and 90%. One table of quantiles fitted on 2011-2017 held 63.1%
and 90.8% on 2018-2023 (69.8% and 89.6% the other way), and beat the plain range by pinball loss (by month p 0.0008
one way, 0.22 the other, on 58 thin months). Splitting it by dollar volume tightened the loss a little but its 90%
range held 81.9% one way and 95.8% the other: not stable, so the one table is declared.

Direction. The stocks that trade least fell most: under $5M a day (median close x volume over the 60 sessions
before) mean -10.3%, median -5.5%, 28% rose, 22% fell 20%+; $5M-$50M mean -1.7%, median -0.5%, 45% rose; $50M+ mean
-0.7%, median -0.4%, 41% rose. Per quarter, the rank correlation of the event's value (own usual less the move) with
minus log dollar volume: 2011-2017 +0.176 (6 of 8 quarters, p 0.16), 2018-2023 +0.285 (19 of 24, p 0.0006), all
+0.258 (25 of 32, p 0.0006). Supplemental applications (sNDA, sBLA) fell less (-4.1 points, t -3.6), mostly because
large companies file them; first decisions fell more (only in 2018-2023). Neither was declared. Run-up into the date
said nothing.

U2a (range)  The decision range (TRAIN's quantiles x the stock's sd2) beats the stock's plain usual two-session
             range by pinball loss of the log move over quantiles 5/16/50/84/95%: per calendar month (MIN_MONTH
             events), the plain range's mean loss less the decision range's, averaged over months, one-sided
             sign-flip p. Gates: positive with p < 0.05; its 68% range holds 63-73% of TEST decisions and its 90%
             range 86-94%; placebo: on dates shifted to random sessions of the same year the same statistic
             reaches p < 0.05 in at most 10% of draws (the range is for decision days, not any day).
U3a (lean)   Thinly traded stocks fall more across their decision: per calendar quarter with at least MIN_QUARTER
             events, the rank correlation of the event's value (the stock's own usual two-session return less its
             decision move, as in U1a) with minus the log of its dollar volume; the mean over quarters, one-sided
             sign-flip p, the same placebo. Gates: positive with p < 0.05, the placebo.
Both: Benjamini-Hochberg q < 0.10 across every gated test in the ledger.

Events are U1a's: a company and a date from the library, with a ticker today and prices, the date first named in a
filing before session d-1; here also a year of prices before (at least 120 of the last 250 sessions) and, for U3a,
20 of the last 60 sessions with volume. TEST is decision dates 2024-01..2026-09. Companies bought or failed since are
missing (3 of the 235 events of 2024-2026). A pass says how such stocks have moved, not how the next one will; a
range is a size, and U3a's lean is the group's, not a call on one company.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from brain import config, fdadates, shocks
from brain.bank import Bank, canon
from brain.research import fdatest as u1
from brain.research import ledger
from brain.research import promisetest as pt
from brain.research.eventtest import boot_interval, flip_p
from brain.research.forecast_tests import Refused, is_trial, paths
from brain.timeutil import now_iso

KIND = "fda"
IDS = ("U2a", "U3a")
GATE_TYPE = {"U2a": "range", "U3a": "lean"}
QUESTION = {"U2a": "does the decision range (the stock's usual two-session move x 2011-2023's decision quantiles) "
                   "beat the stock's plain usual range, and hold 68% and 90%",
            "U3a": "do thinly traded stocks fall more than the rest across their FDA decision"}
VERSION = 1
TRAIN, TEST = u1.TRAIN, u1.TEST
QS = (0.05, 0.16, 0.5, 0.84, 0.95)
NORM = (-1.6449, -0.9945, 0.0, 0.9945, 1.6449)      # the plain usual range: normal quantiles of sd2
SD_SESSIONS, SD_MIN = 250, 120
DV_SESSIONS, DV_MIN = 60, 20
MIN_MONTH, MIN_QUARTER = 3, 5
COVER68, COVER90 = (0.63, 0.73), (0.86, 0.94)
P_MAX, PLACEBO_FPR_MAX = 0.05, 0.10
GROUPS = ((5e6, "thin (under $5M a day)"), (5e7, "middling ($5M-$50M a day)"), (float("inf"), "deep ($50M+ a day)"))
N_FLIP, N_BOOT, N_PLACEBO, SEED = 10000, 2000, 200, 59
HERE = Path(__file__).resolve()
TABLE = config.ROOT / "knowledge" / "fda_range.json"


def code_files() -> list[Path]:
    from brain import bank, series, timeutil
    from brain.research import eventtest
    return [HERE, *(Path(m.__file__).resolve() for m in (u1, fdadates, shocks, bank, series, timeutil, eventtest))]


def code_sha() -> str:
    h = hashlib.sha256()
    for p in code_files():
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def table_sha(t: dict) -> str:
    return hashlib.sha256(canon(t).encode()).hexdigest()[:16]


def load_table(p: Path | None = None) -> dict | None:
    p = p or TABLE
    return json.loads(p.read_text()) if p.exists() else None


def group_of(dv: float | None) -> str | None:
    if dv is None or not np.isfinite(dv):
        return None
    return next(name for top, name in GROUPS if dv < top)


# ---------- the rows (pure, given a stock's excess log returns and dollar volume) ----------
def usual_move(ex: np.ndarray, d: int) -> float | None:
    """sd2: the standard deviation of the daily excess log return over the SD_SESSIONS sessions before d, x sqrt 2."""
    past = ex[max(0, d - SD_SESSIONS):d]
    past = past[np.isfinite(past)]
    return float(np.std(past, ddof=1) * np.sqrt(2)) if len(past) >= SD_MIN else None


def dollar_volume(dollar: np.ndarray, d: int) -> float | None:
    """The median close x volume over the DV_SESSIONS sessions before d."""
    x = dollar[max(0, d - DV_SESSIONS):d]
    x = x[np.isfinite(x) & (x > 0)]
    return float(np.median(x)) if len(x) >= DV_MIN else None


def stock_rows(cal: np.ndarray, ex: np.ndarray, dollar: np.ndarray, events: list[dict], rng=None,
               placebo: bool = False) -> list[dict]:
    """Each event of one stock: its decision move (close of d-1 to close of d+1, against SPY), its log, the stock's
    own usual two-session return that year (U1a's control), and what was known at the close of d-1."""
    ok = np.isfinite(ex)
    cum = np.cumsum(np.where(ok, ex, 0.0))
    cal_year = np.array([c[:4] for c in cal])
    real = sorted({int(np.searchsorted(cal, e["date"])) for e in events})
    near = np.zeros(len(cal), bool)
    for d in real:
        near[max(0, d - u1.GAP):d + u1.GAP] = True
    out = []
    for e in events:
        d = int(np.searchsorted(cal, e["date"]))
        if d >= len(cal):
            continue
        known = int(np.searchsorted(cal, e["first"], side="right"))
        if known > d - 1:
            continue
        if placebo:
            pool = np.flatnonzero((cal_year == cal_year[d]) & ~near)
            pool = pool[(pool > max(u1.GAP, SD_MIN + 1)) & (pool < len(cal) - 25)]
            if not len(pool):
                continue
            d = int(rng.choice(pool))
        x = u1.span(cum, ok, d - 1, d + 1)
        o = u1.own_mean(cum, ok, near, cal_year, cal_year[min(d, len(cal) - 1)], 2)
        sd2 = usual_move(ex, d)
        if x is None or o is None or sd2 is None or sd2 <= 0:
            continue
        dv = dollar_volume(dollar, d)
        out.append({"t": e.get("t"), "date": e["date"], "month": e["date"][:7],
                    "quarter": f"{e['date'][:4]}Q{(int(e['date'][5:7]) - 1) // 3 + 1}",
                    "move": x, "logret": float(np.log1p(x)), "own": o, "value": o - x, "sd2": sd2, "dv": dv,
                    "group": group_of(dv)})
    return out


def all_rows(series: dict, evs: list[dict], span_: tuple[str, str], rng=None, placebo: bool = False) -> list[dict]:
    by_t: dict[str, list[dict]] = defaultdict(list)
    for e in evs:
        if e.get("t") and span_[0] <= e["date"] <= span_[1]:
            by_t[e["t"]].append(e)
    rows = []
    for t in sorted(by_t):
        if t in series:
            rows += stock_rows(*series[t], by_t[t], rng=rng, placebo=placebo)
    return rows


# ---------- the table (TRAIN only) ----------
def fit(series: dict, evs: list[dict]) -> dict:
    """The decision quantiles of the log move in units of sd2, from TRAIN's events only, with the groups' records."""
    rows = all_rows(series, evs, TRAIN)
    if len(rows) < 100:
        raise Refused(f"only {len(rows)} TRAIN events with prices; ingest prices for the library's tickers first")
    z = np.array([r["logret"] / r["sd2"] for r in rows])
    groups = {}
    for _, name in GROUPS:
        m = np.array([r["move"] for r in rows if r["group"] == name])
        if len(m):
            groups[name] = {"n": int(len(m)), "mean": float(m.mean()), "median": float(np.median(m)),
                            "rose": float(np.mean(m > 0)), "fell20": float(np.mean(m <= -0.2)),
                            "rose20": float(np.mean(m >= 0.2))}
    return {"version": VERSION, "train": list(TRAIN), "events": len(rows), "stocks": len({r["t"] for r in rows}),
            "qs": list(QS), "z": [round(float(v), 4) for v in np.quantile(z, QS)], "groups": groups,
            "sd_sessions": SD_SESSIONS, "dv_sessions": DV_SESSIONS}


def range_for(table: dict, sd2: float) -> list[float]:
    """The decision range for a stock of usual two-session move sd2: the price changes at quantiles QS."""
    return [float(np.expm1(z * sd2)) for z in table["z"]]


# ---------- the statistics (pure) ----------
def pinball(q: np.ndarray, y: float) -> float:
    return float(np.mean([max(a * (y - x), (a - 1) * (y - x)) for a, x in zip(QS, q)]))


def range_stat(rows: list[dict], z: list[float], rng, n_flip: int) -> dict:
    by: dict[str, list[float]] = defaultdict(list)
    in68, in90 = [], []
    for r in rows:
        q = np.array(z) * r["sd2"]
        base = np.array(NORM) * r["sd2"]
        by[r["month"]].append(pinball(base, r["logret"]) - pinball(q, r["logret"]))
        in68.append(q[1] <= r["logret"] <= q[3])
        in90.append(q[0] <= r["logret"] <= q[4])
    months = sorted(k for k, v in by.items() if len(v) >= MIN_MONTH)
    m = np.array([np.mean(by[k]) for k in months])
    return {"months": len(m), "stat": float(m.mean()) if len(m) else float("nan"),
            "months_positive": int((m > 0).sum()), "p": flip_p(m, 1, n_flip, rng) if len(m) else 1.0,
            "interval90": boot_interval(m, N_BOOT, rng) if len(m) else [float("nan")] * 2,
            "cover68": float(np.mean(in68)) if in68 else float("nan"),
            "cover90": float(np.mean(in90)) if in90 else float("nan"),
            "base_cover68": float(np.mean([abs(r["logret"]) <= NORM[3] * r["sd2"] for r in rows])) if rows else float("nan"),
            "base_cover90": float(np.mean([abs(r["logret"]) <= NORM[4] * r["sd2"] for r in rows])) if rows else float("nan")}


def ranks(x: np.ndarray) -> np.ndarray:
    o = np.argsort(x, kind="stable")
    r = np.empty(len(x), float)
    r[o] = np.arange(len(x), dtype=float)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        r = (np.bincount(inv, weights=r) / counts)[inv]
    return r


def rank_corr(a, b) -> float:
    ra, rb = ranks(np.asarray(a, float)), ranks(np.asarray(b, float))
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def lean_stat(rows: list[dict], rng, n_flip: int) -> dict:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["dv"]:
            by[r["quarter"]].append(r)
    qs = sorted(k for k, v in by.items() if len(v) >= MIN_QUARTER)
    c = np.array([rank_corr([-np.log(r["dv"]) for r in by[k]], [r["value"] for r in by[k]]) for k in qs])
    return {"quarters": len(c), "stat": float(c.mean()) if len(c) else float("nan"),
            "quarters_positive": int((c > 0).sum()), "p": flip_p(c, 1, n_flip, rng) if len(c) else 1.0,
            "interval90": boot_interval(c, N_BOOT, rng) if len(c) else [float("nan")] * 2,
            "first": qs[0] if qs else None, "last": qs[-1] if qs else None}


def group_lines(rows: list[dict]) -> dict:
    out = {}
    for _, name in GROUPS:
        m = np.array([r["move"] for r in rows if r["group"] == name])
        if len(m):
            out[name] = {"n": int(len(m)), "mean": float(m.mean()), "median": float(np.median(m)),
                         "rose": float(np.mean(m > 0)), "fell20": float(np.mean(m <= -0.2)),
                         "rose20": float(np.mean(m >= 0.2))}
    return out


def evaluate(series: dict, evs: list[dict], tid: str, table: dict, span_: tuple[str, str] = TEST, rng=None,
             n_placebo: int | None = None, n_flip: int | None = None) -> dict:
    rng = rng or np.random.default_rng(SEED)
    n_flip = n_flip or N_FLIP
    rows = all_rows(series, evs, span_)
    if tid == "U3a":
        rows = [r for r in rows if r["dv"]]
    stat = (lambda rs, k: range_stat(rs, table["z"], rng, k)) if tid == "U2a" else (lambda rs, k: lean_stat(rs, rng, k))
    res = stat(rows, n_flip)
    res.update(events=len(rows), stocks=len({r["t"] for r in rows}), groups=group_lines(rows),
               mean_move=float(np.mean([r["move"] for r in rows])) if rows else float("nan"),
               no_ticker=sum(1 for e in evs if not e.get("t") and span_[0] <= e["date"] <= span_[1]),
               no_prices=sum(1 for e in evs if e.get("t") and e["t"] not in series and span_[0] <= e["date"] <= span_[1]))
    hits, n = 0, (N_PLACEBO if n_placebo is None else n_placebo)
    for _ in range(n):
        pr = all_rows(series, evs, span_, rng=rng, placebo=True)
        if tid == "U3a":
            pr = [r for r in pr if r["dv"]]
        hits += stat(pr, 1000)["p"] < P_MAX
    fpr = hits / n if n else 0.0
    res["controls"] = {"placebo_fpr": fpr, "n_placebo": n, "pass": bool(fpr <= PLACEBO_FPR_MAX)}
    return res


def gate_of(tid: str, m: dict) -> dict:
    g = {"stat_positive": m["stat"] > 0, "p_ok": m["p"] < P_MAX, "controls": m["controls"]["pass"]}
    if tid == "U2a":
        g["cover68_ok"] = COVER68[0] <= m["cover68"] <= COVER68[1]
        g["cover90_ok"] = COVER90[0] <= m["cover90"] <= COVER90[1]
    g["pass"] = bool(all(g.values()))
    return g


def words(tid: str, m: dict) -> str:
    c = m["controls"]
    tail = (f" Not seen: {m['no_ticker']} events of companies with no ticker today, {m['no_prices']} without prices. "
            f"Placebo (shifted dates) reached p < 0.05 in {c['placebo_fpr'] * 100:.1f}% of {c['n_placebo']} draws.")
    if tid == "U2a":
        return (f"{m['events']} decisions of {m['stocks']} stocks in {m['months']} months. The decision range held "
                f"{m['cover68'] * 100:.1f}% (68% range) and {m['cover90'] * 100:.1f}% (90% range); the stock's plain "
                f"usual range held {m['base_cover68'] * 100:.1f}% and {m['base_cover90'] * 100:.1f}%. Pinball loss "
                f"{m['stat'] * 100:+.3f} points a month better than the plain range (better in {m['months_positive']} of "
                f"{m['months']} months)." + tail)
    g = "; ".join(f"{k}: {v['n']}, mean {v['mean'] * 100:+.2f}%, median {v['median'] * 100:+.2f}%, {v['rose'] * 100:.0f}% "
                  f"rose, {v['fell20'] * 100:.0f}% fell 20%+" for k, v in m["groups"].items())
    return (f"{m['events']} decisions of {m['stocks']} stocks in {m['quarters']} quarters. Rank correlation of the "
            f"fall (own usual less the move) with thin trading {m['stat']:+.3f} a quarter (positive in "
            f"{m['quarters_positive']} of {m['quarters']}). By dollar volume: {g}." + tail)


# ---------- the bank ----------
def series_from_bank(bank: Bank, tickers: set[str]) -> dict:
    v = bank.view()
    mk = shocks.market(v)
    if mk is None:
        raise Refused("no SPY or VIX prices in the bank")
    cal = np.array([str(x) for x in mk[0]])
    bclose = mk[1]
    out = {}
    for t in sorted(tickers):
        df = shocks._series(v, t)
        if df is None:
            continue
        adj = shocks._aligned(df, "adjclose", cal)
        close = shocks._aligned(df, "close", cal)
        vol = shocks._aligned(df, "volume", cal)
        with np.errstate(all="ignore"):
            ex = np.log(adj / np.roll(adj, 1)) - np.log(bclose / np.roll(bclose, 1))
            dollar = close * vol
        ex[0] = np.nan
        out[t] = (cal, ex, dollar)
    return out


# ---------- declare and test ----------
def spec(tid: str, evs: list[dict], table: dict) -> dict:
    return {"id": tid, "version": VERSION, "train": list(TRAIN), "test": list(TEST), "qs": list(QS),
            "table": table_sha(table), "library": u1.library_digest(evs), "reader": fdadates.READER,
            "code_sha": code_sha(), "gap": u1.GAP, "sd": [SD_SESSIONS, SD_MIN], "dv": [DV_SESSIONS, DV_MIN],
            "min_month": MIN_MONTH, "min_quarter": MIN_QUARTER, "n_flip": N_FLIP, "n_boot": N_BOOT,
            "n_placebo": N_PLACEBO, "seed": SEED, "gate_type": GATE_TYPE[tid],
            "gate": {"stat_gt": 0.0, "p_lt": P_MAX, "bh_q_lt": 0.10, "placebo_fpr_max": PLACEBO_FPR_MAX,
                     **({"cover68": list(COVER68), "cover90": list(COVER90)} if tid == "U2a" else {})}}


def spec_sha(s: dict) -> str:
    return hashlib.sha256(canon(s).encode()).hexdigest()[:16]


def lineage_problem(commit: str | None) -> str | None:
    if not commit:
        return "the declaration has no commit"
    if pt._git("merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
        return f"HEAD is not the declare commit {commit[:12]} or a descendant of it"
    root = config.ROOT.resolve()
    files = [p.relative_to(root).as_posix() for p in code_files()] + [TABLE.relative_to(root).as_posix()]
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


def declare(*, trial: bool = False, log=print, evs: list[dict] | None = None, table: dict | None = None) -> list[dict]:
    trial = is_trial(trial)
    led, _ = paths(trial)
    if not trial and (dirty := pt.tree_dirty()):
        raise Refused("commit brain/, knowledge/ and universe/ first; a declaration pins the committed code: "
                      + "; ".join(dirty))
    evs = fdadates.load() if evs is None else evs
    table = load_table() if table is None else table
    if not evs:
        raise Refused("no event library: python -m brain fdadates read, then build")
    if not table:
        raise Refused("no decision table: python -m brain fdatest2 fit, then commit knowledge/fda_range.json")
    out = []
    for tid in IDS:
        s = spec(tid, evs, table)
        have = _declared(ledger.read(led), tid)
        if have:
            if have["spec_sha"] != spec_sha(s):
                raise Refused(f"{tid} was declared with a different spec; a change is a new id")
            if log:
                log(f"{tid} is already declared ({have['spec_sha']})")
            continue
        rec = {"op": "declare", "kind": KIND, "id": tid, "spec_sha": spec_sha(s), "spec": s, "at": now_iso(),
               "library_events": len(evs), **ledger.git_state()}
        ledger.append(rec, led)
        out.append(rec)
        if log:
            log(f"declared {tid} ({rec['spec_sha']}): {QUESTION[tid]}; commit the ledger before running")
    return out


def test(bank: Bank, *, trial: bool = False, log=print, evs: list[dict] | None = None, series: dict | None = None,
         table: dict | None = None) -> list[dict]:
    from brain.research import run
    trial = is_trial(trial)
    led, res = paths(trial)
    recs = ledger.read(led)
    evs = fdadates.load() if evs is None else evs
    table = load_table() if table is None else table
    decls = {}
    for tid in IDS:
        decl = _declared(recs, tid)
        if decl is None:
            raise Refused(f"{tid} is not declared")
        if spec_sha(decl["spec"]) != decl["spec_sha"]:
            raise Refused(f"{tid}: its declared spec does not match its spec_sha")
        if decl["spec"]["library"] != u1.library_digest(evs):
            raise Refused(f"{tid}: the event library is not the declared one")
        if not table or decl["spec"]["table"] != table_sha(table):
            raise Refused(f"{tid}: the decision table is not the declared one")
        if not trial:
            if dirty := pt.tree_dirty():
                raise Refused("the working tree has changes under brain/, knowledge/ or universe/: " + "; ".join(dirty))
            if why := lineage_problem(decl.get("commit")):
                raise Refused(f"{tid}: {why}")
            if decl["spec"]["code_sha"] != code_sha():
                raise Refused(f"{tid}: the code is not the declared code")
            if not committed_declaration(tid, decl["spec_sha"]):
                raise Refused(f"{tid}: commit the ledger with its declaration first")
        decls[tid] = decl
    todo = [t for t in IDS if not any(r["op"] == "result" and r.get("kind") == KIND and r["id"] == t for r in recs)]
    if not todo:
        if log:
            log("every U2a/U3a test already has its result")
        return []
    if series is None:
        series = series_from_bank(bank, {e["t"] for e in evs if e.get("t")})
    out = []
    for tid in todo:
        m = evaluate(series, evs, tid, table)
        gate = gate_of(tid, m)
        rec = {"op": "result", "kind": KIND, "id": tid, "spec_sha": decls[tid]["spec_sha"], "gate_type": GATE_TYPE[tid],
               "metrics": {**{k: v for k, v in m.items() if k != "controls"}, "question": QUESTION[tid],
                           "words": words(tid, m)},
               "controls": m["controls"], "gate": gate, "p": m["p"], "at": now_iso(), **ledger.git_state()}
        ledger.append(rec, led)
        out.append(rec)
        if log:
            log(f"{tid}: {rec['metrics']['words']} Gate {'met' if gate['pass'] else 'not met'}.")
    run.report(led, res)
    if log:
        log(f"wrote {res}" + ("" if trial else "; commit the ledger and RESULTS.md, whatever they say"))
    return out


def _cmd(a) -> int:
    if a.action == "fit":
        evs = fdadates.load()
        series = series_from_bank(Bank(), {e["t"] for e in evs if e.get("t") and e["date"] <= TRAIN[1]})
        t = fit(series, evs)
        TABLE.write_text(json.dumps(t, indent=1) + "\n")
        print(f"wrote {TABLE.relative_to(config.ROOT)}: {t['events']} TRAIN decisions of {t['stocks']} stocks; "
              f"quantiles of the log move in usual two-session moves {t['z']}")
    elif a.action == "declare":
        declare(trial=a.trial)
    else:
        test(Bank(), trial=a.trial)
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("fdatest2", help="fit, declare or run U2a (how big a move across an FDA decision) and U3a "
                                        "(do thinly traded stocks fall more)")
    p.add_argument("action", choices=["fit", "declare", "test"])
    p.add_argument("--trial", action="store_true", help="a trial run: a scratch ledger, no git checks")
    p.set_defaults(fn=_cmd)
