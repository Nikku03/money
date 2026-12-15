"""The seventh run: a routine written for a quantum computer chooses the mix. $500, November 2026, fifty small caps.

Asked for on 2026-12-14, after the fifth and sixth runs lost ($425.25 and $444.53 from $500): "i think we need an
algorithm for trading needed for quantum computer."

The fifth and sixth runs used the quantum machine's way of storing a state (a line of small tables) as a learner on
an ordinary computer. This run uses a routine that is written as gates for a quantum computer (``brain/qpick.py``).

  what it can do     a quantum computer does not see tomorrow and adds no information. What it speeds up is
                     calculation, above all a search among very many combinations. In trading that is the choice
                     of the mix: which 5 of the fifty to hold (2,118,760 ways).
  the score          every mix of 5 gets a number, lower is better, from what is known at the close:
                       its risk: how much the five together moved over the last 250 sessions, in equal parts
                         (each pair's tie pulled halfway to the average tie, so that a chance pairing does not
                         win). Risk is the part of a stock this repo has found forecastable (W1a).
                       its reading: the mean of the sixth run's declared network's readings of the five (table
                         size 4, all 36 readings, learning ``how``), fitted before the month as there.
                     score = (1 - w) x risk - w x reading, each in its own spread over all mixes. ``w`` is the
                     only thing chosen by the study. At w = 1 no search is needed (the five highest readings: the
                     sixth run's rule), so it is beside, not a candidate.
  the routine        ``qpick``: one qubit a stock; start with every mix of 5 equally likely; ``LAYERS`` times
                     turn each mix by its score, then reflect about the equal state; read the qubits ``READINGS``
                     times and keep the best by the score. The angles are fitted on closes of 2022-07 to 2023-12
                     (every 15th session) to make the best 0.1% of mixes as likely as they can, then frozen
                     (``research/challenge/angles7.json``, committed before the study).
  simulated          exactly: the machine never leaves the mixes of 5, so its state is one number a mix. Checked
                     gate by gate against the full list on small cases (``tests/test_challenge7.py``). The
                     readings are drawn with a fixed seed.
  the fifty          the sixth run's (every tenth of ``universe/us_small.json``). At a close the menu is those of
                     them that are tradable by the scan's rule with 200 of the last 250 daily moves.
  the trader         the fifth run's, unchanged: every fifth open, sell what is no longer picked, buy the five, a
                     fifth of the account in each; a close 10% under the start sells everything; only buying;
                     costs by dollar volume.
  the candidates     four: w = 0, 0.25, 0.5, 0.75, each with the routine at 3 layers and 100 readings.
  the choice         the fifth run's order, unchanged: each candidate trades every month from 2024-01 to 2026-10
                     ($500 at each start). Those whose worst month ended under $425 are out; of the rest the
                     highest mean month-end wins (ties: the higher median, then the key). If none is left, or the
                     winner's mean is not above $500, the declared choice is cash. Declared (``DECLARED``),
                     committed, then November is run once.
  beside it          not candidates, for each w: the exact best mix (every mix checked: what a perfect search
                     would hold), greedy (one stock at a time), the best of 100 blind tries (the same number of
                     tries with no quantum computer), the smallest machine (1 layer, 1 reading). And cash, SPY
                     held, the small-cap fund (IWM) held, the fifty held in equal parts, the sixth run's rule.

Readings fixed before the study was run (2026-12-14):
  R1  the search (calculation only): at each trading close of the study and each w, for 1, 2, 3 and 5 layers: the
      chance that one reading is among the best 1% and the best 0.1% of mixes, against blind (1%, 0.1%) and
      against Grover's rate; the middle place of the best of 1, 10, 100 and 1,000 readings (0% is the exact best),
      against blind tries; the place of greedy's mix. Medians over the closes.
  R2  the angles carry over: the chance of the best 0.1% on the closes the angles were fitted on against the
      study's closes.
  R3  does the score say what follows: at each trading close, over all mixes: the rank agreement between the
      forecast risk and the risk that followed (the mix's five daily moves after, squared and summed), and between
      each w's score and the mix's five-session trade (positive: better-scored mixes made more). The mean, the
      closes above zero, a sign test. And where the routine's pick and the exact best stood among all mixes in the
      risk that followed and in the trade (50% is the middle).
  R4  in dollars: over the 34 study months, each candidate's month-ends against its exact best, greedy, blind
      tries and smallest machine, and against the fifty held: the mean, and the months ahead (a sign test). The
      same with twenty other seeds (the mean of their mean month-ends), to see how much one seed's luck is.
  R5  what a real machine needs: the two-qubit gates of the routine at 50 stocks (``qpick.two_qubit_gates``), the
      rounds a plain quantum search needs to be sure of the best mix, and the seconds an ordinary computer takes
      to check every mix.
  R6  November, one draw: the declared candidate's end against $500, the fifty held, SPY, IWM, its exact best,
      greedy, blind tries, smallest machine, and the sixth run's rule.

What the agent knew when it drew this up: all the fifth and sixth runs showed. November 2026 fell: SPY held ended
at $482.05 from $500, IWM $485.24, the fifty held $484.91; the sixth run's rule (w = 1 here) bought ANDE, ASTE, SVC,
CRAI and PRSU, which fell in the first week, hit its floor on November 9 and ended at $444.53. So it knows that
the reading lost in November and that a rule which holds calm stocks is flattered by a falling month. It has not
looked at how each of the fifty did in November. Lowest risk is the textbook form of this problem (Markowitz); it
was not picked for November, but the agent cannot unknow the month. It has seen the sixth run's study table (the
fifty held ended a study month at a mean $506.86). Looked at before fixing the rules, on closes of 2022-07 to
2023-12 only and with no return read: how the mixes' risk scores are spread (the best mix is only 1.4 to 2.5
spreads under the mean), and that angles fitted to the best 0.1% find better mixes than angles fitted to the mean
score, which set the training target. Every direction test in this repo has FAILED so far; the honest expectation
is that the routine searches as designed and that this does not make money. One month is one draw. Paper only:
nothing here places an order, and nothing here runs on a real quantum computer.

Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 (the sixth run's readings must exist: challenge6 data [--run]):
  python -m brain challenge7 angles     fit and freeze the angles (closes of 2022-07 to 2023-12)
  python -m brain challenge7 study      months to 2026-10 only; R1-R5; reads nothing after 2026-10-30
  python -m brain challenge7 run        November, once, with DECLARED
  python -m brain challenge7 show | after | gates
"""
from __future__ import annotations

import json
import time
from math import comb
from pathlib import Path

import numpy as np

from brain import challenge
from brain import challenge5 as c5
from brain import challenge6 as c6
from brain import qpick
from brain.bank import Bank

START, END, KNOWN = c6.START, c6.END, c6.KNOWN
FIRST_MONTH = c6.FIRST_MONTH
CASH, H = c5.CASH, c5.H
K = 5                                           # names held
LOOK, NEED = 250, 200                           # sessions of daily moves the risk reads; a name needs this many
SHRINK = 0.5                                    # each pair's tie is pulled this far to the average tie
MIN_NAMES = 20                                  # with fewer names on the menu nothing is bought that morning
WEIGHTS = (0.0, 0.25, 0.5, 0.75)                # w: the share of the score given to the reading
LAYERS, READINGS = 3, 100                       # the machine the candidates use
DEPTHS = (1, 2, 3, 5)                           # R1
TRIES = (1, 10, 100, 1000)                      # R1
SHARES = (0.01, 0.001)                          # R1: the best 1% and 0.1% of mixes
TOP = 0.001                                     # the angles are fitted to make this share of mixes likely
SEED = 7                                        # the readings' seed for the candidates and the run
SEEDS = tuple(range(100, 120))                  # R4: twenty other seeds
TRAIN = ("2022-07-01", "2023-12-31")            # the closes the angles are fitted on
TRAIN_EVERY = 3                                 # every third trading close of them (every 15th session)
READER = ("T4", "W", "how")                     # the sixth run's declared network gives the reading
FAMILIES = {"Q": f"the routine ({LAYERS} layers, {READINGS} readings)", "X": "the exact best mix (every mix checked)",
            "G": "greedy (one stock at a time)", "B": f"the best of {READINGS} blind tries",
            "Q1": "the smallest machine (1 layer, 1 reading)"}
SEEDED = ("Q", "B", "Q1")                       # the kinds that draw


def key(fam: str, w: float) -> str:
    return f"{fam}-w{int(round(w * 100)):02d}"


def weight_of(k: str) -> float:
    return int(k.split("-w")[1]) / 100


CANDIDATES = tuple(key("Q", w) for w in WEIGHTS)
# Set after the study, before November is run. The study (34 months, 2024-01 to 2026-10): by the declared order
# Q-w50 (mean month-end $501.43, median $503.89, worst $433.85); Q-w00 $499.79, Q-w25 $498.51; Q-w75 was out (its
# worst month ended at $418.52). The fifty held ended a study month at a mean $506.86: no candidate was ahead of it.
DECLARED: str | None = "Q-w50"


# ---------- the score ----------
def moves(B: challenge.Data, r: int, cols: np.ndarray, look: int) -> np.ndarray:
    """The ``look`` daily moves that end at close ``r`` (close to close), NaN where a price is missing or the
    move is beyond the data-error bounds."""
    px = B.close[r - look:r + 1][:, cols]
    has = B.has[r - look:r + 1][:, cols]
    with np.errstate(all="ignore"):
        m = px[1:] / px[:-1] - 1
    ok = has[1:] & has[:-1] & np.isfinite(m)
    m = np.where(ok, m, np.nan)
    return np.where((m > challenge.BAD_UP) | (m < challenge.BAD_DOWN), np.nan, m)


def risk(m: np.ndarray, shrink: float | None = None) -> np.ndarray:
    """How the names moved together (a covariance), each pair's tie pulled ``shrink`` of the way to the average
    tie. ``m``: (days, names) daily moves, NaN where missing (a missing day adds nothing)."""
    shrink = SHRINK if shrink is None else shrink
    have = np.isfinite(m)
    mu = np.where(have, m, 0.0).sum(0) / np.maximum(have.sum(0), 1)
    x = np.where(have, m - mu, 0.0)
    S = x.T @ x / max(len(m) - 1, 1)
    sd = np.sqrt(np.diag(S))
    d = np.where(sd > 0, sd, 1.0)
    rho = S / np.outer(d, d)
    n = len(sd)
    off = float(rho[~np.eye(n, dtype=bool)].mean()) if n > 1 else 0.0
    rho = (1 - shrink) * rho + shrink * off
    np.fill_diagonal(rho, 1.0)
    return rho * np.outer(sd, sd)


def menu_at(D: c6.Data6, r: int) -> tuple[np.ndarray, np.ndarray | None]:
    """(the menu's column numbers at close ``r``, their risk), or (cols, None) when there is too little to choose
    from. Reads nothing after close ``r``."""
    B = D.base
    if r < LOOK:
        return np.array([], int), None
    cols = np.flatnonzero(D.menu & B.ok[r] & (np.nan_to_num(B.raw_close[r]) >= challenge.MIN_PRICE))
    m = moves(B, r, cols, LOOK)
    keep = np.isfinite(m).sum(0) >= NEED
    cols, m = cols[keep], m[:, keep]
    if len(cols) < max(MIN_NAMES, K + 1):
        return cols, None
    return cols, risk(m)


def problem(C: np.ndarray, read: np.ndarray | None, w: float, k: int | None = None) -> dict:
    """Every mix of ``k`` of the menu with its score (``z``: mean 0, spread 1, lower is better), its risk (``v``:
    the variance of the five in equal parts) and the score's parts as a quantum computer takes them: ``own`` a
    stock and ``pair`` a pair, so that z = a constant + the mix's own parts + its pairs' parts."""
    k = K if k is None else k
    idx = qpick.mixes(len(C), k)
    own_r, pair_r = np.diag(C) / k ** 2, np.triu(2 * C / k ** 2, 1)
    v = qpick.score(own_r, pair_r, idx)
    sr = float(v.std()) or 1.0
    if not w:
        return {"idx": idx, "z": (v - v.mean()) / sr, "v": v, "own": own_r / sr, "pair": pair_r / sr}
    rd = np.zeros(len(C)) if read is None else np.asarray(read, float)
    rd = np.where(np.isfinite(rd), rd, np.nanmean(rd) if np.isfinite(rd).any() else 0.0)
    m = rd[idx].sum(1) / k
    sm = float(m.std()) or 1.0
    c = (1 - w) * (v - v.mean()) / sr - w * (m - m.mean()) / sm
    sc = float(c.std()) or 1.0
    return {"idx": idx, "z": c / sc, "v": v, "own": ((1 - w) * own_r / sr - w * rd / k / sm) / sc,
            "pair": (1 - w) * pair_r / sr / sc}


def greedy(own: np.ndarray, pair: np.ndarray, k: int | None = None) -> tuple[int, ...]:
    """One stock at a time: the lowest own part first, then whichever adds least to the score."""
    k = K if k is None else k
    both = pair + pair.T
    held = [int(np.argmin(own))]
    while len(held) < k:
        add = own + both[held].sum(0)
        add[held] = np.inf
        held.append(int(np.argmin(add)))
    return tuple(sorted(held))


def where(idx: np.ndarray, mix) -> int:
    return int(np.flatnonzero((idx == np.asarray(mix, idx.dtype)).all(1))[0])


def _ranks(a: np.ndarray) -> np.ndarray:
    out = np.empty(len(a))
    out[np.argsort(a, kind="stable")] = np.arange(len(a))
    return out


def _agree(ra: np.ndarray, rb: np.ndarray) -> float:
    return float(np.corrcoef(ra, rb)[0, 1])


def _rng(seed: int, date: str, wi: int, kind: int):
    """The stream a draw comes from. ``wi`` is the weight's place in the list being run, not the weight itself: a
    flaw seen only after November was run. The run passes the declared weight alone (place 0); the study and the
    after-the-fact table pass all four (w 0.5 at place 2). So the run's readings and the table's, for the same
    candidate and seed, are different draws of the same machine. Left as it is so that both saved results can be
    made again; the run stands as run (docs/CHALLENGE.md)."""
    return np.random.default_rng([seed, int(date.replace("-", "")), wi, kind])


# ---------- one close ----------
def morning(D: c6.Data6, r: int, read: np.ndarray, angles: dict, seeds=(SEED,), weights=WEIGHTS,
            tr: np.ndarray | None = None, stats: bool = False, by_weight: bool = False) -> dict:
    """What close ``r`` gives: for each w and kind the five to hold (column numbers), and with ``stats`` R1's
    numbers. With ``tr`` (the trades that followed) also R3's: those are read after the picks and change none.
    ``by_weight`` (the runs after the seventh): the draws' stream is keyed by the weight itself, not by its place
    in ``weights``, so a weight run alone draws what it draws among others."""
    B = D.base
    date = str(B.dates[r])
    cols, C = menu_at(D, r)
    out = {"date": date, "names": int(len(cols)), "picks": {}, "r1": {}, "r3": {}}
    if C is None:
        return out
    after = None
    if tr is not None and r + H < len(B.dates):
        fut = moves(B, r + H, cols, H)
        ret = tr[r, cols]
        if np.isfinite(fut).all() and np.isfinite(ret).all():
            after = (fut.T @ fut / K ** 2, ret)
    for wi, w in enumerate(weights):
        wi = int(round(w * 100)) if by_weight else wi
        t0 = time.time()
        P = problem(C, read[cols], w)
        idx, z = P["idx"], P["z"]
        took = time.time() - t0
        best = int(np.argmin(z))
        g = where(idx, greedy(P["own"], P["pair"]))
        prob = {p: qpick.amplify(z, angles[key("Q", w)][str(p)]["gammas"], angles[key("Q", w)][str(p)]["betas"])
                for p in (DEPTHS if stats else {LAYERS, 1})}
        cdf = {p: np.cumsum(prob[p]) for p in (LAYERS, 1)}
        picks = {key("X", w): best, key("G", w): g}
        for seed in seeds:
            tag = "" if seed == SEED else f"#{seed}"
            got = np.minimum(np.searchsorted(cdf[LAYERS], _rng(seed, date, wi, 0).random(READINGS) * cdf[LAYERS][-1],
                                             side="right"), len(z) - 1)
            picks[key("Q", w) + tag] = int(got[np.argmin(z[got])])
            blind = _rng(seed, date, wi, 1).integers(0, len(z), READINGS)
            picks[key("B", w) + tag] = int(blind[np.argmin(z[blind])])
            one = np.searchsorted(cdf[1], _rng(seed, date, wi, 2).random() * cdf[1][-1], side="right")
            picks[key("Q1", w) + tag] = int(min(one, len(z) - 1))
        out["picks"].update({k_: [int(cols[j]) for j in idx[i]] for k_, i in picks.items()})
        if not stats:
            continue
        order = np.argsort(z, kind="stable")
        rank = np.empty(len(z))
        rank[order] = np.arange(len(z))
        r1 = {"mixes": int(len(z)), "seconds": took, "best": float(z[best]), "greedy": float(rank[g] / len(z)),
              "pick": float(rank[picks[key("Q", w)]] / len(z)), "blind": float(rank[picks[key("B", w)]] / len(z))}
        for p in DEPTHS:
            sorted_p = prob[p][order]
            cum = np.cumsum(sorted_p)
            r1[str(p)] = {"mean": float(prob[p] @ z),
                          "share": [float(cum[max(int(len(z) * f) - 1, 0)]) for f in SHARES],
                          "place": [float(np.searchsorted(cum, 1 - 0.5 ** (1 / n), side="left") / len(z)) for n in TRIES]}
        out["r1"][key("Q", w)] = r1
        if after is not None:
            Rq, ret = after
            if "risk" not in out["r3"]:
                real = qpick.score(np.diag(Rq), np.triu(2 * Rq, 1), idx)
                made = ret[idx].sum(1) / K
                out["_after"] = (_ranks(real), _ranks(made))
                out["r3"]["risk"] = _agree(_ranks(P["v"]), out["_after"][0])
            rr, rm = out["_after"]
            n = len(z)
            out["r3"][key("Q", w)] = {
                "made": _agree(n - 1 - rank, rm),
                "pick": [float(rr[picks[key("Q", w)]] / n), float(1 - rm[picks[key("Q", w)]] / n)],
                "exact": [float(rr[best] / n), float(1 - rm[best] / n)]}
    out.pop("_after", None)
    return out


# ---------- a month ----------
def months(dates: np.ndarray, first: str = FIRST_MONTH) -> list[tuple[str, int, int]]:
    return [m for m in c6.months(dates, first) if m[1] - 1 >= LOOK]


def reader(D: c6.Data6, X: np.ndarray, tr: np.ndarray, s: int, rows, spec=None) -> tuple[dict, int]:
    """The sixth run's network (or ``spec``: kind, inputs, target) fitted on what had closed before session ``s``;
    its readings at ``rows``."""
    kind, inp, target = spec or READER
    Xi = X[:, :, :c6.INPUTS[inp]]
    model, used = c5.fit(kind, Xi, tr, target, c5.cut_for(s))
    return c5.read(model, Xi, rows), used


def _held(B: challenge.Data, picks: dict[int, list[int] | None]) -> dict[int, np.ndarray]:
    out = {}
    for r, cols in picks.items():
        v = np.full(len(B.names), np.nan)
        if cols:
            v[cols] = 1.0
        out[r] = v
    return out


def month_run(D: c6.Data6, X: np.ndarray, tr: np.ndarray, s: int, e: int, angles: dict, seeds=(SEED,),
              weights=WEIGHTS, diary_key: str | None = None, stats: bool = False, outcomes: bool = False,
              spec=None, by_weight: bool = False) -> dict:
    """Sessions ``s`` to ``e``: the reader fitted once on what had closed before ``s``, each trading close's picks,
    then every kind's trader. ``outcomes`` adds R3 (what followed each close); it changes no pick."""
    B = D.base
    rows = [d - 1 for d in range(s, e + 1, H)]
    reads, used = reader(D, X, tr, s, rows, spec)
    per = {r: morning(D, r, reads[r], angles, seeds, weights, tr if outcomes else None, stats, by_weight) for r in rows}
    out = {}
    for k_ in dict.fromkeys(k2 for r in rows for k2 in per[r]["picks"]):
        res = c5.simulate(B, _held(B, {r: per[r]["picks"].get(k_) for r in rows}), K, 0.0, s, e, diary=(k_ == diary_key))
        lo = min(res["nav"]) if res["nav"] else CASH
        out[k_] = {"final": res["final"], "low": float(min(lo, res["final"])), "costs": res["costs"],
                   **({"log": res["log"], "nav": res["nav"], "errors": res["errors"]} if k_ == diary_key else {})}
    six = c5.simulate(B, {r: np.where(D.menu, v, np.nan) for r, v in reads.items()}, K, 0.0, s, e)
    return {"combos": out, "rows": used, "six": six["final"],
            "mornings": [{k2: v for k2, v in per[r].items() if k2 != "picks"} | (
                {"picks": {k2: [B.names[j] for j in v] for k2, v in per[r]["picks"].items() if "#" not in k2}})
                for r in rows]}


# ---------- the angles: fitted on earlier closes, then frozen ----------
def angles_path() -> Path:
    return challenge.out_dir() / "angles7.json"


def train_rows(dates: np.ndarray) -> list[int]:
    rows = [i for i, d in enumerate(dates) if TRAIN[0] <= str(d) <= TRAIN[1] and i >= LOOK]
    return rows[::H][::TRAIN_EVERY]


def fit_angles(D: c6.Data6, X: np.ndarray, tr: np.ndarray, log=print, spec=None) -> dict:
    """For each w the angles for 1 to 5 layers, from the spread of every mix's score at the training closes. The
    reading there is the network fitted on what had closed before the first of them. No later close is read."""
    B = D.base
    rows = train_rows(B.dates)
    reads, used = reader(D, X, tr, rows[0] + 1, rows, spec)
    out = {"trained_on": [str(B.dates[r]) for r in rows], "top": TOP, "reader_rows": used, "angles": {}}
    for w in WEIGHTS:
        zb, wb = [], []
        for r in rows:
            cols, C = menu_at(D, r)
            if C is None:
                continue
            a, b = qpick.binned(problem(C, reads[r][cols], w)["z"])
            zb.append(a)
            wb.append(b)
        got = qpick.train(np.array(zb), np.array(wb), max(DEPTHS), top=TOP)
        out["angles"][key("Q", w)] = {str(p): v for p, v in got.items()}
        if log:
            log(f"  w {w:.2f}: {len(zb)} closes; one reading in the best {TOP:.1%}: " + ", ".join(
                f"{p} layer{'s' if p > 1 else ''} {got[p]['tail']:.2%}" for p in DEPTHS))
    return out


# ---------- the study: earlier months only ----------
_G: dict = {}


def _one_month(job):
    mth, s, e = job
    D, X, tr = _G["D"], _G["X"], _G["tr"]
    res = month_run(D, X, tr, s, e, _G["angles"], seeds=(SEED, *SEEDS), stats=True, outcomes=True)
    held = {"SPY": c5.hold(D.base, "SPY", s, e), "IWM": c5.hold(D.base, "IWM", s, e),
            "the fifty": c6.hold_all(D.base, D.menu, s, e), "the sixth run's rule": res["six"]}
    return mth, {k_: (v["final"], v["low"], v["costs"]) for k_, v in res["combos"].items()}, res["mornings"], held


def study(D: c6.Data6, angles: dict, jobs: int = 1, log=print) -> dict:
    X, tr = c6.inputs(D), c5.trade_returns(D.base)
    ms = months(D.base.dates)
    _G.update(D=D, X=X, tr=tr, angles=angles["angles"])
    got = []
    if jobs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(jobs) as pool:
            for g in pool.imap(_one_month, ms):
                got.append(g)
                if log:
                    log(f"  {g[0]} done")
    else:
        for job in ms:
            got.append(_one_month(job))
            if log:
                log(f"  {job[0]} done")
    return summary(got, str(D.base.dates[-1]), angles, ("SPY", "IWM", "the fifty", "the sixth run's rule"), 50)


def summary(got: list, known: str, angles: dict, held_keys, stocks: int) -> dict:
    """The study's record from each month's (month, combos, mornings, held)."""
    rows, seeds = [], {}
    for fam in FAMILIES:
        for w in WEIGHTS:
            k_ = key(fam, w)
            fin = np.array([g[1][k_][0] for g in got])
            low = np.array([g[1][k_][1] for g in got])
            rows.append({"key": k_, "family": fam, "ends": [round(float(x), 2) for x in fin], "mean": float(fin.mean()),
                         "median": float(np.median(fin)), "worst": float(fin.min()), "best": float(fin.max()),
                         "up": int((fin > CASH).sum()), "low": float(low.min()),
                         "costs": float(np.mean([g[1][k_][2] for g in got]))})
            if fam in SEEDED:
                each = np.array([[g[1][f"{k_}#{sd}"][0] for g in got] for sd in SEEDS])
                seeds[k_] = {"by_seed": [round(float(x), 2) for x in each.mean(1)],
                             "by_month": [round(float(x), 2) for x in each.mean(0)]}
    mornings = [m for g in got for m in g[2]]
    held = {k_: [None if g[3][k_] is None else round(g[3][k_], 2) for g in got] for k_ in held_keys}
    return {"known": known, "months": [g[0] for g in got], "held": held, "rows": rows, "seeds": seeds,
            "mornings": [{k_: v for k_, v in m.items() if k_ != "picks"} for m in mornings],
            "trained": {k_: {p: v[p]["tail"] for p in v} for k_, v in angles["angles"].items()},
            "gates": {str(p): qpick.two_qubit_gates(stocks, K, p) for p in DEPTHS}}


def choose(rows: list[dict]) -> str:
    return c5.choose(rows, "Q")


def _med(xs) -> float:
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else float("nan")


def _sign_line(a) -> str:
    from scipy.stats import binomtest
    a = np.array([x for x in a if x is not None and np.isfinite(x)], float)
    if not len(a):
        return "no closes"
    up = int((a > 0).sum())
    return (f"mean {a.mean():+.4f}, above zero at {up} of {len(a)} closes "
            f"(sign test p {binomtest(up, len(a), 0.5, alternative='greater').pvalue:.2f})")


def show_study(st: dict) -> None:
    ms = [m for m in st["mornings"] if m["r1"]]
    menu, rule = st.get("menu", "the fifty"), st.get("rule", "the sixth run's rule")
    print(f"{st.get('title', 'The seventh run')}'s study: {len(st['months'])} months, {st['months'][0]} to {st['months'][-1]}, $500 at "
          f"each start; {len(ms)} trading closes; nothing after {st['known']} was read.")
    names = [m["names"] for m in ms]
    mixes_ = [m["r1"][CANDIDATES[0]]["mixes"] for m in ms]
    print(f"The menu at a close: {min(names)} to {max(names)} of {menu} (middle {int(np.median(names))}): "
          f"{int(np.median(mixes_)):,} mixes of {K} in the middle case.")
    print("R1  the search (calculation only). One reading of the machine, medians over the closes:")
    for k_ in CANDIDATES:
        print(f"  w {weight_of(k_):.2f}  (the exact best mix stands {_med(-m['r1'][k_]['best'] for m in ms):.2f} "
              f"spreads under the mean score)")
        for p in DEPTHS:
            sh = [_med(m["r1"][k_][str(p)]["share"][i] for m in ms) for i in range(len(SHARES))]
            print(f"    {p} layer{'s' if p > 1 else ' '}: in the best 1% of mixes {sh[0]:6.2%} (blind 1%, Grover's rate "
                  f"{qpick.ceiling(0.01, p):.1%}); in the best 0.1% {sh[1]:6.2%} (blind 0.1%, Grover's rate "
                  f"{qpick.ceiling(0.001, p):.1%})")
    print("    The place of the best of so many readings (0% is the exact best mix), middle case:")
    print("      readings      " + "".join(f"{n:>10,}" for n in TRIES))
    print("      blind tries   " + "".join(f"{1 - 0.5 ** (1 / n):>10.3%}" for n in TRIES))
    for p in DEPTHS:
        print(f"      {p} layer{'s' if p > 1 else ' '}      " + "".join(
            f"{_med(m['r1'][CANDIDATES[0]][str(p)]['place'][i] for m in ms):>10.3%}" for i in range(len(TRIES))) + "   (w 0.00)")
    for k_ in CANDIDATES:
        print(f"    w {weight_of(k_):.2f}: the pick actually drawn ({LAYERS} layers, {READINGS} readings, seed {SEED}) "
              f"stood at {_med(m['r1'][k_]['pick'] for m in ms):.3%}; the best of {READINGS} blind tries at "
              f"{_med(m['r1'][k_]['blind'] for m in ms):.3%}; greedy's mix at {_med(m['r1'][k_]['greedy'] for m in ms):.4%} "
              f"(the exact best itself at {np.mean([m['r1'][k_]['greedy'] == 0 for m in ms]):.0%} of closes)")
    print("R2  the angles carry over: one reading in the best 0.1%, on the closes they were fitted on against the study's:")
    for k_ in CANDIDATES:
        print(f"  w {weight_of(k_):.2f}: " + "; ".join(
            f"{p} layer{'s' if p > 1 else ''} {st['trained'][k_][str(p)]:.2%} then {_med(m['r1'][k_][str(p)]['share'][1] for m in ms):.2%}"
            for p in DEPTHS))
    r3 = [m for m in ms if m["r3"]]
    print(f"R3  does the score say what follows ({len(r3)} closes with every name's next five sessions):")
    print(f"  forecast risk against the risk that followed, over all mixes: {_sign_line([m['r3']['risk'] for m in r3])}")
    for k_ in CANDIDATES:
        pk = np.array([m["r3"][k_]["pick"] for m in r3])
        ex = np.array([m["r3"][k_]["exact"] for m in r3])
        print(f"  w {weight_of(k_):.2f}: the score against the trade that followed: {_sign_line([m['r3'][k_]['made'] for m in r3])}")
        print(f"          the routine's pick stood, among all mixes, at {pk[:, 0].mean():.1%} in the risk that followed "
              f"(0% is the calmest) and at {pk[:, 1].mean():.1%} in the trade (0% is the best, 50% the middle); the "
              f"exact best at {ex[:, 0].mean():.1%} and {ex[:, 1].mean():.1%}")
    by = {r["key"]: r for r in st["rows"]}
    fifty = np.array(st["held"][menu], float)
    print("R4  in dollars: month-ends over the study, $500 at each start")
    print(f"  {'':48} {'mean':>8} {'median':>8} {'worst':>8} {'best':>8}  above $500")
    for w in WEIGHTS:
        for fam in FAMILIES:
            r = by[key(fam, w)]
            print(f"  w {w:.2f} {FAMILIES[fam]:41} {r['mean']:8.2f} {r['median']:8.2f} {r['worst']:8.2f} {r['best']:8.2f}  "
                  f"{r['up']} of {len(r['ends'])}")
    for name in (menu, rule, *sorted(k_ for k_ in st["held"] if k_ not in (menu, rule))):
        a = np.array(st["held"][name], float)
        print(f"  {name + (' held' if name != rule else ''):48} {a.mean():8.2f} "
              f"{np.median(a):8.2f} {a.min():8.2f} {a.max():8.2f}  {int((a > CASH).sum())} of {len(a)}")
    for w in WEIGHTS:
        qk = np.array(by[key("Q", w)]["ends"])
        print(f"  w {w:.2f}: the routine against the best of {READINGS} blind tries: {c5._sign(qk, np.array(by[key('B', w)]['ends']))}")
        print(f"          the routine against the exact best mix: {c5._sign(qk, np.array(by[key('X', w)]['ends']))}")
        print(f"          the routine against {menu} held: {c5._sign(qk, fifty)}")
        s_ = st["seeds"]
        print(f"          twenty other seeds, the mean of their mean month-ends: the routine "
              f"${np.mean(s_[key('Q', w)]['by_seed']):.2f} (from ${min(s_[key('Q', w)]['by_seed']):.2f} to "
              f"${max(s_[key('Q', w)]['by_seed']):.2f}), blind tries ${np.mean(s_[key('B', w)]['by_seed']):.2f}, "
              f"the smallest machine ${np.mean(s_[key('Q1', w)]['by_seed']):.2f}")
    show_gates(st)
    top = c5.order([r for r in st["rows"] if r["family"] == "Q"])
    print("The choice, by the declared order (worst month no lower than $425, then the mean month-end):")
    for r in top:
        print(f"  {r['key']}: mean ${r['mean']:.2f}, median ${r['median']:.2f}, worst ${r['worst']:.2f}")
    print(f"  -> {choose(st['rows'])}")
    print("A study on a list of survivors, with the best of four picked: it flatters. Paper only; never an edge.")


def show_gates(st: dict | None = None) -> None:
    n = int((st or {}).get("stocks", 50))
    g = (st or {}).get("gates") or {str(p): qpick.two_qubit_gates(n, K, p) for p in DEPTHS}
    ways = comb(n, K)
    print(f"R5  what a real machine needs, at {n} stocks holding {K} (a plain breakdown, any two qubits can meet):")
    one = g[str(DEPTHS[0])]
    print(f"  qubits: {one['qubits']} for the stocks and {one['spare qubits']} spare; two-qubit gates: "
          f"{one['prepare']:,} to make every mix equally likely, then {one['score, a layer'] + one['reflect, a layer']:,} "
          f"a layer ({one['score, a layer']:,} for the score, {one['reflect, a layer']:,} for the reflection)")
    print("  in all: " + ", ".join(f"{p} layer{'s' if p > 1 else ''} {g[str(p)]['total']:,}" for p in DEPTHS))
    rounds = int(np.ceil(np.pi / 4 * np.sqrt(ways)))
    print(f"  to be sure of the single best of {ways:,} mixes, a plain quantum search needs about {rounds:,} rounds "
          f"(about {rounds * (one['score, a layer'] + one['reflect, a layer']):,} two-qubit gates, with the "
          f"arithmetic of the mark left out)")
    if st:
        sec = [m["r1"][CANDIDATES[0]]["seconds"] for m in st["mornings"] if m["r1"]]
        print(f"  an ordinary computer checked every mix in {np.median(sec):.2f} seconds a close (one processor)")


# ---------- November ----------
def run(D: c6.Data6, k_: str, angles: dict) -> dict:
    B = D.base
    X, tr = c6.inputs(D), c5.trade_returns(B)
    s = int(np.searchsorted(B.dates, START))
    e = len(B.dates) - 1
    beside = {"cash": CASH, "SPY held": c5.hold(B, "SPY", s, e), "the small-cap fund (IWM) held": c5.hold(B, "IWM", s, e),
              "the fifty held in equal parts": c6.hold_all(B, D.menu, s, e)}
    res = {"first": str(B.dates[s]), "last": str(B.dates[e]), "sessions": e - s + 1, "key": k_,
           "learned_to": str(B.dates[c5.cut_for(s) + 1 + H])}
    if k_ == "CASH":
        return {**res, "beside": beside, "final": CASH, "costs": 0.0, "low": CASH, "log": [], "errors": [], "mornings": []}
    w = weight_of(k_)
    got = month_run(D, X, tr, s, e, angles["angles"], weights=(w,), diary_key=k_, stats=True)
    for fam in ("X", "G", "B", "Q1"):
        beside[f"{FAMILIES[fam]}, the same score"] = got["combos"][key(fam, w)]["final"]
    beside["the sixth run's rule (the five highest readings)"] = got["six"]
    g = got["combos"][k_]
    return {**res, "beside": beside, "w": w, "rows": got["rows"], "final": g["final"], "costs": g["costs"], "low": g["low"],
            "log": g["log"], "nav": g["nav"], "errors": g["errors"], "mornings": got["mornings"]}


def show_run(res: dict) -> None:
    print(f"{res.get('title', 'The seventh run')}, {res['first']} to {res['last']} ({res['sessions']} sessions), $500, "
          f"nothing borrowed, {res.get('what', 'fifty small caps')}, the mix chosen by the quantum routine (simulated exactly).")
    if res["key"] == "CASH":
        print("Declared: cash (no candidate passed the order with a mean above $500).")
    else:
        print(f"Declared: {res['key']}: the score is {1 - res['w']:.0%} risk and {res['w']:.0%} the reading; "
              f"{LAYERS} layers, {READINGS} readings, seed {SEED}.")
    place = {m["date"]: m for m in res.get("mornings", [])}

    def pick(m) -> str:
        r1 = m["r1"][res["key"]]
        return (f"the pick for the next open: {' '.join(m['picks'][res['key']])}: place {r1['pick']:.3%} of "
                f"{r1['mixes']:,} mixes by the score (0% is the exact best)")
    day, floor = None, False
    for m in res.get("mornings", [])[:1]:
        if m["r1"] and m["date"] < res["first"]:
            print(f"{m['date']}\n  close: {pick(m)}")
    for e in res.get("log", []):
        if e["date"] != day:
            day = e["date"]
            print(day)
        if e["do"] == "buy":
            print(f"  9:30 buy  {e['t']:6} ${e['money']:.2f}")
        elif e["do"] == "sell":
            print(f"  9:30 sell {e['t']:6} ${e['money']:.2f}")
        elif e["do"] == "close":
            print(f"  close: ${e['value']:.2f}" + (f"  (cash ${e['cash']:.2f})" if e["cash"] >= 0.01 else ""))
            m = place.get(e["date"])
            if m and m["r1"] and not floor:
                print(f"    {pick(m)}")
        elif e["do"] == "floor":
            floor = True
            print("  the floor: the account closed 10% or more under its start; everything is sold at the next open")
    print(f"End: ${res['final']:.2f} from $500 (costs paid ${res['costs']:.2f}; lowest close ${res['low']:.2f}).")
    print("R6  beside it, the same sessions (not candidates):")
    for name, v in res["beside"].items():
        print(f"  {name:62} " + ("no prices" if v is None else f"${v:.2f}"))
    if res.get("errors"):
        print("Sessions not counted as moves (beyond the data-error bounds): " + "; ".join(f"{t} {d} ({w})" for d, t, w in res["errors"]))
    print("One month is one draw: it says nothing about skill. Paper only; never an edge.")


def after(D: c6.Data6, angles: dict) -> dict:
    """After the fact: every w and kind over November, with twenty other seeds. Hindsight; none of it was a choice."""
    B = D.base
    X, tr = c6.inputs(D), c5.trade_returns(B)
    s = int(np.searchsorted(B.dates, START))
    got = month_run(D, X, tr, s, len(B.dates) - 1, angles["angles"], seeds=(SEED, *SEEDS), stats=True, outcomes=True)
    return {"rows": [{"key": k_, "final": v["final"], "low": v["low"]} for k_, v in got["combos"].items()],
            "r3": [m["r3"] for m in got["mornings"] if m["r3"]]}


def show_after(af: dict, k_: str | None, note: str | None = None) -> None:
    by = {r["key"]: r["final"] for r in af["rows"]}
    print("After the fact (hindsight, not a choice): every score and kind over November, $500 at the start.")
    print(f"  {'':8}" + "".join(f"{FAMILIES[f].split(' (')[0][:22]:>24}" for f in FAMILIES))
    for w in WEIGHTS:
        print(f"  w {w:.2f}  " + "".join(f"{by[key(f, w)]:>24.2f}" for f in FAMILIES))
    for fam in SEEDED:
        for w in WEIGHTS:
            a = np.array([by[f"{key(fam, w)}#{sd}"] for sd in SEEDS])
            print(f"  {key(fam, w)}, twenty other seeds: ${a.min():.2f} to ${a.max():.2f}, the middle one ${np.median(a):.2f}; "
                  f"{int((a > CASH).sum())} above $500")
    if af.get("r3"):
        print(f"  forecast risk against the risk that followed, over all mixes, at November's "
              f"{len(af['r3'])} closes with a full week after: mean {np.mean([m['risk'] for m in af['r3']]):+.3f}")
    if k_ and k_ != "CASH":
        print(note or (f"  the declared one: {k_}. Its line above is another draw of the same machine than the run's own "
                       f"(the stream depends on the list of weights run: see _rng), so it differs from the run's end."))


def cmd(a) -> int:
    bank = Bank()
    od = challenge.out_dir()
    sp, rp, ap, gp = od / "study7-2026-11.json", od / "run7-2026-11.json", od / "after7-2026-11.json", angles_path()
    if a.what == "gates":
        show_gates(json.loads(sp.read_text()) if sp.exists() else None)
        return 0
    if a.what == "angles":
        if gp.exists() and not a.again:
            raise SystemExit(f"already frozen: {gp}")
        D = c6.cached(bank, KNOWN, build=False)
        gp.write_text(json.dumps(fit_angles(D, c6.inputs(D), c5.trade_returns(D.base)), indent=1))
        return 0
    if not gp.exists():
        raise SystemExit("no angles yet: python -m brain challenge7 angles")
    angles = json.loads(gp.read_text())
    if a.what == "study":
        D = c6.cached(bank, KNOWN, build=False)
        assert str(D.base.dates[-1]) <= KNOWN
        st = study(D, angles, jobs=a.jobs)
        sp.write_text(json.dumps(st, indent=1))
        show_study(st)
        return 0
    if a.what == "run":
        if DECLARED is None:
            raise SystemExit("nothing declared: read the study, set challenge7.DECLARED, commit, then run")
        if rp.exists() and not a.again:
            raise SystemExit(f"already run once: {rp} (python -m brain challenge7 show)")
        res = run(c6.cached(bank, END, build=False), DECLARED, angles)
        rp.write_text(json.dumps(res, indent=1))
        show_run(res)
        return 0
    if a.what == "after":
        if not rp.exists():
            raise SystemExit("not run yet: the after-the-fact table is read only once the declared run is saved")
        if not ap.exists():
            ap.write_text(json.dumps(after(c6.cached(bank, END, build=False), angles), indent=1))
        show_after(json.loads(ap.read_text()), json.loads(rp.read_text())["key"])
        return 0
    if sp.exists():
        show_study(json.loads(sp.read_text()))
    if rp.exists():
        show_run(json.loads(rp.read_text()))
    elif not sp.exists():
        raise SystemExit("nothing yet: python -m brain challenge7 angles, then study")
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("challenge7", help="the seventh run: a routine written for a quantum computer chooses 5 of "
                                          "fifty small caps (simulated exactly), $500, November 2026 (docs/CHALLENGE.md)")
    p.add_argument("what", choices=("angles", "study", "run", "show", "after", "gates"))
    p.add_argument("--jobs", type=int, default=1, help="study: months run side by side")
    p.add_argument("--again", action="store_true", help="angles, run: again over a saved one (say why in the write-up)")
    p.set_defaults(fn=cmd)
