"""What stocks do across an FDA decision date their company announced (U1a; brain/fdadates.py, docs/FDADATES.md).

    python -m brain fdatest declare      # after committing the code
    python -m brain fdatest test         # once; then commit the ledger and research/RESULTS.md

Asked on 2026-11-30: "how can we pin point to a stock or series of stocks and in which way?" A decision date names
the stock and the day ahead of time. On decision dates of 2011-2023 (``research/fdadates/explore_train.py`` and its
log; 402 events of 122 stocks with prices in the bank) the way was down, in both halves:

- the decision, close of d-1 to close of d+1: mean -3.66% against SPY, median -0.89%, 39% rose; less the stock's
  own usual two sessions, -3.73% (t -4.8); 2011-2017 -2.80% (t -2.2), 2018-2023 -4.05% (t -4.2). Falls of 20%+
  came in 9% of decisions, rises of 20%+ in 3%.
- the 20 sessions after, close of d+1 to close of d+21: mean -2.39%, median -2.59%, 42% rose; less own -3.32%
  (t -3.0); 2011-2017 -5.13% (t -3.2), 2018-2023 -2.65% (t -1.9).
- no run-up into the date (the last 20, 10 and 5 sessions: +1.17%, -0.06%, -0.62% against own, t at most 1.4).

U1a (decision)  Stocks fall more than usual across their decision date: per event, the stock's own mean two-session
                return (same year, at least GAP sessions from any of its dates) less its return from the close of
                d-1 to the close of d+1, both against SPY.
Not declared: U1b, the 20 sessions after (the close of d+1 to d+21). Event by event it looked strong (t -3.0), but
by month, the way the test reads it, it was weak on 2011-2023 (+2.40 points a month worse than usual, 31 of 52
months, p 0.11; 2018-2023 alone p 0.23), so it was not declared. Its code stays so the number can be quoted.

An event is a company and a date from the library: its company has a ticker today with prices in the bank, and the
date was first named in a filing made before the session d-1 (so the window could be entered knowing it). ``d`` is
the first session on or after the date. Events are grouped by the calendar month of the date; the statistic is the
mean over months (with at least MIN_MONTH events) of the monthly mean, with a one-sided sign-flip p over the
months and a bootstrap interval. Placebo: every event's date moved to a random session of the same year at least
GAP sessions from its real dates; the test must reach p < 0.05 in no more than PLACEBO_FPR_MAX of the draws. Gates:
a positive statistic with p < 0.05, the placebo, and Benjamini-Hochberg q < 0.10 across every gated test in the
ledger.

What it cannot see. 258 of the 746 events of 2011-2023 belong to companies with no ticker today (bought, delisted
or failed) and 2024-2026 has the same hole: bought companies would have risen, failed ones fallen, so the bias has
no known sign. Shorting small drug companies costs a borrow fee that can exceed these means, and some cannot be
borrowed at all. The FDA can act before the date, and a date can be moved; such events stay in, measured on the
date as announced. A pass would say how such stocks have behaved, not that the next one will.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from brain import config, fdadates, shocks
from brain.bank import Bank, canon
from brain.research import ledger
from brain.research import promisetest as pt
from brain.research.forecast_tests import Refused, is_trial, paths
from brain.timeutil import now_iso

KIND = "fda"
IDS = ("U1a",)
GATE_TYPE = {"U1a": "decision", "U1b": "after"}
QUESTION = {"U1a": "do stocks fall more than usual across an FDA decision date their company announced",
            "U1b": "do they keep falling over the 20 sessions after it"}
WINDOW = {"U1a": (-1, 1), "U1b": (1, 21)}   # sessions from d: the close of d+a to the close of d+b
VERSION = 1
TRAIN, TEST = ("2011-01-01", "2023-12-31"), ("2024-01-01", "2026-09-30")
GAP = 40
MIN_MONTH = 3
P_MAX = 0.05
PLACEBO_FPR_MAX = 0.10
N_FLIP, N_BOOT, N_PLACEBO, SEED = 10000, 2000, 200, 53
HERE = Path(__file__).resolve()


def code_files() -> list[Path]:
    from brain import bank, series, timeutil
    from brain.research import eventtest
    return [HERE, *(Path(m.__file__).resolve() for m in (fdadates, shocks, bank, series, timeutil, eventtest))]


def code_sha() -> str:
    h = hashlib.sha256()
    for p in code_files():
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def library_digest(evs: list[dict]) -> str:
    """The event library a declaration pins: every company, date and first filing day."""
    rows = sorted((e["cik"], e["date"], e["first"], e.get("t") or "") for e in evs)
    return hashlib.sha256(canon(rows).encode()).hexdigest()[:16]


def spec(tid: str, evs: list[dict]) -> dict:
    return {"id": tid, "version": VERSION, "train": list(TRAIN), "test": list(TEST), "window": list(WINDOW[tid]),
            "gap": GAP, "min_month": MIN_MONTH, "library": library_digest(evs), "reader": fdadates.READER,
            "code_sha": code_sha(), "n_flip": N_FLIP, "n_boot": N_BOOT, "n_placebo": N_PLACEBO, "seed": SEED,
            "gate_type": GATE_TYPE[tid],
            "gate": {"stat_gt": 0.0, "p_lt": P_MAX, "bh_q_lt": 0.10, "placebo_fpr_max": PLACEBO_FPR_MAX}}


def spec_sha(s: dict) -> str:
    return hashlib.sha256(canon(s).encode()).hexdigest()[:16]


def lineage_problem(commit: str | None) -> str | None:
    if not commit:
        return "the declaration has no commit"
    if pt._git("merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
        return f"HEAD is not the declare commit {commit[:12]} or a descendant of it"
    root = config.ROOT.resolve()
    files = [p.relative_to(root).as_posix() for p in code_files()]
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


def declare(*, trial: bool = False, log=print, evs: list[dict] | None = None) -> list[dict]:
    trial = is_trial(trial)
    led, _ = paths(trial)
    if not trial and (dirty := pt.tree_dirty()):
        raise Refused("commit brain/, knowledge/ and universe/ first; a declaration pins the committed code: "
                      + "; ".join(dirty))
    evs = fdadates.load() if evs is None else evs
    if not evs:
        raise Refused("no event library: python -m brain fdadates read, then build")
    out = []
    for tid in IDS:
        s = spec(tid, evs)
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


# ---------- the rows (pure, given each stock's excess log returns) ----------
def span(cum: np.ndarray, ok: np.ndarray, a: int, b: int) -> float | None:
    """The return from the close of session a to the close of session b, from cumulative excess log returns;
    None when any session between is missing."""
    if a < 1 or b >= len(cum) or b <= a or not ok[a + 1:b + 1].all():
        return None
    return float(np.exp(cum[b] - cum[a]) - 1)


def own_mean(cum, ok, near, cal_year, year: str, length: int) -> float | None:
    """The stock's mean return over windows of ``length`` sessions in ``year`` that lie away from its dates."""
    vals = []
    for i in range(length, len(cum) - 1, length):
        if cal_year[i] != year or near[i - length:i + 1].any():
            continue
        x = span(cum, ok, i - length, i)
        if x is not None:
            vals.append(x)
    return float(np.mean(vals)) if len(vals) >= 3 else None


def stock_rows(cal: np.ndarray, ex: np.ndarray, events: list[dict], tid: str, rng=None,
               placebo: bool = False) -> list[dict]:
    """Each event of one stock with its window's return and the stock's own usual return over the same length.
    ``ex`` is the stock's daily excess log return against SPY on ``cal`` (nan where missing). With ``placebo``
    each event's date is moved to a random session of the same year at least GAP sessions from its real dates."""
    a, b = WINDOW[tid]
    ok = np.isfinite(ex)
    cum = np.cumsum(np.where(ok, ex, 0.0))
    cal_year = np.array([c[:4] for c in cal])
    real = sorted({int(np.searchsorted(cal, e["date"])) for e in events})
    near = np.zeros(len(cal), bool)
    for d in real:
        near[max(0, d - GAP):d + GAP] = True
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
            pool = pool[(pool > GAP) & (pool < len(cal) - 25)]
            if not len(pool):
                continue
            d = int(rng.choice(pool))
        x = span(cum, ok, d + a, d + b)
        o = own_mean(cum, ok, near, cal_year, cal_year[min(d, len(cal) - 1)], b - a)
        if x is None or o is None:
            continue
        out.append({"t": e.get("t"), "date": e["date"], "month": e["date"][:7], "move": x, "own": o, "value": o - x})
    return out


def season_test(rows: list[dict], rng, n_flip: int | None = None) -> dict:
    """The mean over months (at least MIN_MONTH events) of the monthly mean value, with a one-sided sign-flip p."""
    by: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by[r["month"]].append(r["value"])
    months = sorted(m for m, v in by.items() if len(v) >= MIN_MONTH)
    m = np.array([np.mean(by[k]) for k in months])
    p = pt.flip_p(m, 1, n_flip or N_FLIP, rng) if len(m) else 1.0
    return {"months": len(m), "stat": float(m.mean()) if len(m) else float("nan"),
            "months_positive": int((m > 0).sum()), "p": p,
            "interval90": pt.boot_interval(m, N_BOOT, rng) if len(m) else [float("nan")] * 2,
            "first": months[0] if months else None, "last": months[-1] if months else None}


def evaluate(series: dict[str, tuple[np.ndarray, np.ndarray]], evs: list[dict], tid: str,
             span_: tuple[str, str] = TEST, rng=None, n_placebo: int | None = None) -> dict:
    """``series`` maps a ticker to (calendar, daily excess log return against SPY). Pure, given them."""
    rng = rng or np.random.default_rng(SEED)
    by_t: dict[str, list[dict]] = defaultdict(list)
    for e in evs:
        if e.get("t") and span_[0] <= e["date"] <= span_[1]:
            by_t[e["t"]].append(e)
    rows = []
    for t, es in by_t.items():
        if t in series:
            rows += stock_rows(*series[t], es, tid)
    res = season_test(rows, rng)
    moves = np.array([r["move"] for r in rows])
    res.update(events=len(rows), stocks=len({r["t"] for r in rows}),
               mean_move=float(moves.mean()) if len(rows) else float("nan"),
               median_move=float(np.median(moves)) if len(rows) else float("nan"),
               rose=float(np.mean(moves > 0)) if len(rows) else float("nan"),
               mean_own=float(np.mean([r["own"] for r in rows])) if rows else float("nan"),
               big_fall=float(np.mean(moves <= -0.2)) if len(rows) else float("nan"),
               big_rise=float(np.mean(moves >= 0.2)) if len(rows) else float("nan"),
               no_ticker=sum(1 for e in evs if not e.get("t") and span_[0] <= e["date"] <= span_[1]),
               no_prices=sum(len(es) for t, es in by_t.items() if t not in series))
    hits, n = 0, (N_PLACEBO if n_placebo is None else n_placebo)
    for _ in range(n):
        pr = []
        for t, es in by_t.items():
            if t in series:
                pr += stock_rows(*series[t], es, tid, rng=rng, placebo=True)
        hits += season_test(pr, rng, 1000)["p"] < P_MAX
    fpr = hits / n if n else 0.0
    res["controls"] = {"placebo_fpr": fpr, "n_placebo": n, "pass": bool(fpr <= PLACEBO_FPR_MAX)}
    return res


def words(tid: str, m: dict) -> str:
    what = "the decision (the close before the date to the close after it)" if tid == "U1a" else \
        "the 20 sessions after the decision"
    c = m["controls"]
    return (f"{m['events']} decision dates of {m['stocks']} stocks in {m['months']} months. Over {what} the stocks moved "
            f"a mean {m['mean_move'] * 100:+.2f}% against SPY (median {m['median_move'] * 100:+.2f}%, {m['rose'] * 100:.0f}% "
            f"rose) against {m['mean_own'] * 100:+.2f}% in their own usual windows: {m['stat'] * 100:+.2f} points a "
            f"month worse than usual (worse in {m['months_positive']} of {m['months']} months). Falls of 20%+ in "
            f"{m['big_fall'] * 100:.0f}%, rises of 20%+ in {m['big_rise'] * 100:.0f}%. Not seen: {m['no_ticker']} events of "
            f"companies with no ticker today and {m['no_prices']} without prices. Placebo (shifted dates) reached "
            f"p < 0.05 in {c['placebo_fpr'] * 100:.1f}% of {c['n_placebo']} draws.")


def series_from_bank(bank: Bank, tickers: set[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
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
        with np.errstate(all="ignore"):
            ex = np.log(adj / np.roll(adj, 1)) - np.log(bclose / np.roll(bclose, 1))
        ex[0] = np.nan
        out[t] = (cal, ex)
    return out


def test(bank: Bank, *, trial: bool = False, log=print, evs: list[dict] | None = None,
         series: dict | None = None) -> list[dict]:
    from brain.research import run
    trial = is_trial(trial)
    led, res = paths(trial)
    recs = ledger.read(led)
    evs = fdadates.load() if evs is None else evs
    decls = {}
    for tid in IDS:
        decl = _declared(recs, tid)
        if decl is None:
            raise Refused(f"{tid} is not declared")
        if spec_sha(decl["spec"]) != decl["spec_sha"]:
            raise Refused(f"{tid}: its declared spec does not match its spec_sha")
        if decl["spec"]["library"] != library_digest(evs):
            raise Refused(f"{tid}: the event library is not the declared one")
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
            log("every U1 test already has its result")
        return []
    if series is None:
        series = series_from_bank(bank, {e["t"] for e in evs if e.get("t")})
    out = []
    for tid in todo:
        m = evaluate(series, evs, tid)
        gate = {"stat_positive": m["stat"] > 0, "p_ok": m["p"] < P_MAX, "controls": m["controls"]["pass"]}
        gate["pass"] = bool(all(gate.values()))
        rec = {"op": "result", "kind": KIND, "id": tid, "spec_sha": decls[tid]["spec_sha"], "gate_type": GATE_TYPE[tid],
               "metrics": {**{k: v for k, v in m.items() if k != "controls"}, "question": QUESTION[tid],
                           "words": words(tid, m)},
               "controls": m["controls"], "gate": gate, "p": m["p"], "at": now_iso(), **ledger.git_state()}
        ledger.append(rec, led)
        out.append(rec)
        if log:
            log(f"{tid}: {rec['metrics']['words']}")
    run.report(led, res)
    if log:
        log(f"wrote {res}" + ("" if trial else "; commit the ledger and RESULTS.md, whatever they say"))
    return out


def _cmd(a) -> int:
    if a.action == "declare":
        declare(trial=a.trial)
    else:
        test(Bank(), trial=a.trial)
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("fdatest", help="declare or run U1a: what stocks do across an FDA decision date their "
                                       "company announced")
    p.add_argument("action", choices=["declare", "test"])
    p.add_argument("--trial", action="store_true", help="a trial run: a scratch ledger, no git checks")
    p.set_defaults(fn=_cmd)
