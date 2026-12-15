"""The tenth run: the short-trade task handed to the quantum routine. It searches every pattern for the best one.

Asked for on 2026-12-15, after the ninth run's answer (cash; no way of naming the best stock beat a blind draw):
"Then give the task to quantum computer that we made and tell it to find the best profit path or pattern or
anything".

Read as: the ninth run's trader with the choice of WHAT to buy handed over. Nobody names a setup. The machine is
given every pattern there is over thirteen plain yes/no facts about a stock at a close (its path over the last
three sessions, where it stands, how it trades, the market), 1,594,323 patterns in all, and is told to find the
one whose trades made the most in the past. The routine is the seventh run's, unchanged: a search written as
gates for a quantum computer and simulated exactly. Nothing here ran on a real quantum computer.

  the menu, the trader   the ninth run's (``brain/challenge9.py``): 940 small and mid caps; what can be bought;
                     one order an evening for the next open, two trades open at most, sold at the open two or
                     three sessions on or at a stop two usual days under the entry, the five-session rest, the
                     sizes H and R, the brake, the costs. The pacing is the person's own figure: no more than
                     two buys in any five sessions ("like 2 trades/week"). There is no bar: an evening on which
                     some stock fits the month's pattern is an evening with an order, if the trader is free.
  the facts          thirteen, each yes or no, each read at the close from that close and earlier ones only:
                       D1    it fell today                    D2    it fell yesterday
                       D3    it fell the day before           BIG   today's move was 1.5 usual days or more
                       LOW   it closed in the lower half of the day's range
                       U50   it is below its 50-session average
                       NEAR  it is within 5% of its highest close of 250 sessions (120 at least)
                       M20   it is lower than 20 sessions ago
                       BUSY  today's volume was 1.5 times its usual (the median of the 60 before) or more
                       THIN  it trades less than the day's middle stock (dollar volume, among those buyable)
                       WILD  its usual day is larger than the day's middle stock's
                       SMALL it is on the small-cap list      MKT   the market (SPY) fell today
                     A stock counts at a close only when all thirteen are known and it can be bought.
  a pattern          for each fact: must be yes, must be no, or either. 3^13 = 1,594,323 patterns, from "any
                     stock" to one exact combination. On a quantum computer: two qubits a fact, 26 qubits.
  a pattern's past   for a close r and a hold h, a stock's trade is the plain one (bought at the next open, sold
                     at the open h sessions on, cut at +-30%), less a round trip's costs, less what the average
                     buyable stock's plain trade made from that close: what the trade made more than sitting in
                     the average stock. A pattern's day is the mean of that over the stocks that fit it at that
                     close; its past profit is the mean of its days, over the closes with at least one fit.
  what it may read   a search before a month reads closes whose trade had ended before the month's first
                     session (the ninth run's rule for its learner: closes up to s-2-h), from the first close
                     with all facts known. At least 250 such closes, or there is no pattern and no trade.
  allowed            a pattern must have had a fit at 60% or more of those closes (three closes in five, so
                     that it can trade twice a week in every month), and at 100 closes at least. The others get
                     the worst allowed pattern's score: the machine can read one, and then that reading is
                     thrown away.
  two scores         MEAN   the past profit as it is ("the best profit")
                     SURE   the past profit less twice its doubt (the spread of its days over the square root
                            of their number): the profit it can be fairly sure of
  the search         the seventh run's routine (``brain/qpick.py``), unchanged: every pattern equally likely at
                     the start, three layers that turn each pattern by its score and reflect, 100 readings, the
                     best allowed one by the score is the month's pattern (none allowed among the 100: no
                     trades that month). The angles are fitted on the searches before the months of 2023
                     (to make one reading land in the best 0.1% as often as they can), frozen in
                     ``research/challenge/angles10.json`` and committed with this declaration. The run's
                     readings are seed 0's.
  the pick           at a close, among the buyable stocks that fit the month's pattern, the most traded one
                     (the cheapest to trade; a rule, so that the run is one run and not a draw).
  the candidates     8: MEAN or SURE x held 2 or 3 sessions x H or R.
  the order          the ninth run's, unchanged: out if the worst study month ended under $425; out under 1.5
                     trades a week or under 4 in some month; then the highest mean month-end; CASH if that is
                     not above $500. If the answer is CASH, the first by the order with the cash rule set aside
                     (none passing the bars: the highest mean month-end) is run on November all the same, once,
                     and shown as a demonstration, not as the holding.
  beside it          the same trader with: the truly best pattern (every pattern checked: what a perfect search
                     returns); the best of 100 blind tries; a blind draw from the whole menu on the same days
                     (twenty seeds); any fitting stock instead of the most traded (twenty seeds). And the luck
                     level: the same search on five scrambled histories, where each close's trades are dealt
                     out again among that close's stocks, so that no pattern can mean anything.

Readings, fixed before the study (34 months, 2024-01 to 2026-10):
  Q1  the search: where the routine's best of 100 readings stands among all patterns, against 100 blind tries
      (0.69% in the middle case); how often it read the truly best one.
  Q2  the find against luck: the best pattern's past score in the real history against the best pattern's in
      the scrambled ones.
  Q3  does the find last: the month's pattern's profit in the month it trades (the same measure, closes inside
      the month), against its past profit; months above zero; the same for the truly best pattern.
  Q4  do patterns last at all: across all allowed patterns, the rank agreement of past profit and the profit in
      the month after; and the 1,000 best by the past against all of them.
  Q5  is it one pattern: how many of the 13 answers the month's pattern shares with the month before's.
  Q6  dollars: each candidate's month-ends against the menu held, against the blind draws, against any fitting
      stock, against the truly best pattern and the blind tries' pattern.
  Q7  cadence and risk: trades a week, the fewest in a month, the worst month, trades that made money, stops.
  Q8  November beside: cash, SPY, IWM, the menu held, the same lines as Q6, the ninth run's demonstration.

A real machine: the reflect step is small (26 qubits, one many-qubit gate). The step that turns each pattern by
its score has no short circuit: a pattern's score is a backtest over about a million stock-days, not a sum over
pairs of qubits as in the seventh run. The machine would have to be handed the table of all 1,594,323 scores
(about one three-qubit gate an entry and a layer: millions of gates against the 5,000 IBM states; and an
ordinary computer that has written the table already has the answer), or do the backtest inside itself for all
patterns at once, which is far beyond any machine built. The saving a quantum search offers is in the number of
patterns scored, about a thousand rounds in place of 1.6 million checks; an ordinary computer does the 1.6
million in about two minutes.

What the agent knew when it drew this up: everything the ninth run's two declarations list, both of its studies
and its November tables (every fixed setup ended a study month under $500; the bounce after a fall agreed with
the next trade by about a hundredth; the menu fell in November, cash ended ahead of most candidates; the nine
and ten trades of the two demonstrations). The thirteen facts are the plain ones a chart reader names, written
down before any pattern was scored on any date; D1-D3, BIG and NEAR overlap with the ninth run's setups, whose
results the agent has seen, so the facts are not a blind choice. The cap (two in five) is the person's "2
trades/week". The allowed rule's share was picked on counts alone on the twelve months of 2023 (how many
patterns are allowed, how often the trader traded; no trade's result was read): at 40% of the closes the trader
traded 1.4 to 1.7 times a week with months of three trades, which the order's cadence bar would have thrown
out (the ninth run's first mistake, caught this time before declaring); at 60%, 1.9 to 2.1 a week and no month
under five; at 80%, 2.0 to 2.1 and fewer patterns to search. 60% was taken as the closest to twice a week. The
angles were fitted after that, on the same searches (one reading in the best 0.1%: 2.41%, against 0.10% blind
and 4.82% for the plain quantum search's ceiling), and the count read again with them: 1.8 to 2.0 a week, no
month under five. The honest
expectation: the best of 1.6 million patterns on a few hundred closes is mostly the luckiest, which Q2 measures;
a search finds what is in the score and adds nothing to it; the lists are of 2026 (survivors); one month is one
draw. Paper only: nothing here places an order.

Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1:
  python -m brain challenge9 data [--run]  the daily bars (shared with the ninth run)
  python -m brain challenge10 angles       the routine's angles, from the searches before the months of 2023
  python -m brain challenge10 counts       2023, counts only: patterns allowed, trades a week
  python -m brain challenge10 study        months to 2026-10 only; Q1-Q7; fixes November's patterns
  python -m brain challenge10 run          November, once, with DECLARED
  python -m brain challenge10 show | after | pattern
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from brain import challenge, qpick
from brain import challenge5 as c5
from brain import challenge9 as c9
from brain.bank import Bank

START, END, KNOWN = c9.START, c9.END, c9.KNOWN
CASH, HOLDS, SIZES, SEEDS, CLIP = c9.CASH, c9.HOLDS, c9.SIZES, c9.SEEDS, c9.CLIP
FACTS = (("D1", "fell today", "did not fall today"),
         ("D2", "fell yesterday", "did not fall yesterday"),
         ("D3", "fell the day before", "did not fall the day before"),
         ("BIG", "today's move was 1.5 usual days or more", "today's move was under 1.5 usual days"),
         ("LOW", "closed in the lower half of the day's range", "closed in the upper half of the day's range"),
         ("U50", "is below its 50-session average", "is at or above its 50-session average"),
         ("NEAR", "is within 5% of its 250-session high", "is more than 5% under its 250-session high"),
         ("M20", "is lower than 20 sessions ago", "is not lower than 20 sessions ago"),
         ("BUSY", "traded 1.5 times its usual volume or more", "traded under 1.5 times its usual volume"),
         ("THIN", "trades less than the day's middle stock", "trades as much as the day's middle stock or more"),
         ("WILD", "has a larger usual day than the day's middle stock", "has a usual day no larger than the middle stock's"),
         ("SMALL", "is a small cap", "is a mid cap"),
         ("MKT", "the market fell today", "the market did not fall today"))
NF = len(FACTS)
BIG, HALF, AVG, NEAR, HIGH_LOOK, HIGH_NEED, BACK, BUSY = 1.5, 0.5, 50, 0.95, 250, 120, 20, 1.5
COVER, MIN_DAYS, FIT_NEED = 0.6, 100, 250   # allowed: a fit at this share of the closes read, and at this many
DOUBT = 2.0                                 # SURE: the past profit less this many times its doubt
KINDS = {"MEAN": "the pattern with the best past profit", "SURE": "the pattern with the best past profit less twice its doubt"}
LAYERS, SHOTS, TOP = 3, 100, 0.001          # the seventh run's routine
CAP = (2, 5)                                # no more than two buys in any five sessions
SCRAMBLES = 5
ANGLE_MONTHS = ("2023-01", "2023-12")
OOS_MIN, TOPN = 5, 1000
OTHER_SEEDS = tuple(range(1, 21))


@dataclass(frozen=True)
class Cand:
    kind: str
    h: int
    size: str

    @property
    def key(self) -> str:
        return f"{self.kind}-{self.h}{self.size}"

    @property
    def text(self) -> str:
        return f"{KINDS[self.kind]}; held {self.h} sessions; {c9.SIZE_NAMES[self.size]}"


CANDIDATES = tuple(Cand(k, h, z) for k in KINDS for h in HOLDS for z in SIZES)
BY_KEY = {c.key: c for c in CANDIDATES}
# Set after the study (research/challenge/study10-2026-11.json), before November is run: by the declared order,
# MEAN-3H (mean month-end $511.61 over the 34 study months, worst $431.07, 1.84 trades a week, never under 5 in a
# month). Seven of the eight passed both bars; five had a mean above $500. Read with it, from the same table: the
# same trader with a blind draw on the same days ended at $500.75 (MEAN-3H ahead in 19 of 34 months, p 0.30), with
# any fitting stock at $502.62, with the truly best pattern at $496.45; the menu held ended at $507.11. November's
# pattern is the one the study fixed (study10's "november"): a mid cap that fell the day before, moved 1.5 usual
# days or more today on 1.5 times its usual volume or more, is below its 50-session average, more than 5% under
# its 250-session high and lower than 20 sessions ago, trades as much as the day's middle stock or more and has a
# larger usual day than it.
DECLARED: str | None = "MEAN-3H"


# ---------- patterns ----------
def digits(p: int, nf: int = NF) -> tuple[int, ...]:
    """A pattern's answers, the first fact first: 0 must be no, 1 must be yes, 2 either."""
    out = []
    for _ in range(nf):
        p, t = divmod(int(p), 3)
        out.append(t)
    return tuple(reversed(out))


def number(t) -> int:
    p = 0
    for x in t:
        p = p * 3 + int(x)
    return p


def lut(t, nf: int = NF) -> np.ndarray:
    """(2^nf,) bool: the cells (the facts as bits, the first fact the highest) that fit the pattern."""
    cell = np.arange(2 ** nf)
    ok = np.ones(2 ** nf, bool)
    for j, x in enumerate(t):
        if x != 2:
            ok &= ((cell >> (nf - 1 - j)) & 1) == x
    return ok


def words(p: int | None) -> str:
    if p is None:
        return "no allowed pattern was read"
    t = digits(p)
    said = [FACTS[j][1 if x == 1 else 2] for j, x in enumerate(t) if x != 2]
    return "; ".join(said) if said else "any stock (no fact is asked for)"


def spread(a: np.ndarray, nf: int) -> np.ndarray:
    """From one number a cell to one a pattern: along each fact, no, yes, then either (their sum)."""
    a = a.reshape((2,) * nf)
    for ax in range(nf):
        a = np.concatenate([a, a.sum(ax, keepdims=True)], axis=ax)
    return a.ravel()


# ---------- what is known at each close ----------
def facts(D: c9.Data9, F: c9.Frame9) -> np.ndarray:
    """(sessions, names) int16: each stock's cell at each close; -1 where a fact is unknown or it cannot be bought.
    Row r reads rows up to r only."""
    import pandas as pd
    B = D.base
    c = np.where(B.has & (np.nan_to_num(B.close) > 0), B.close, np.nan)
    n, m = c.shape
    with np.errstate(all="ignore"):
        ret = c / c9._back(c, 1) - 1
        ret[(ret > challenge.BAD_UP) | (ret < challenge.BAD_DOWN)] = np.nan
        z1 = ret / F.u
        span = D.high - D.low
        where_ = (c - D.low) / np.where(np.nan_to_num(span) > 0, span, np.nan)
        avg = pd.DataFrame(c).rolling(AVG, min_periods=AVG * 4 // 5).mean().to_numpy()
        top = pd.DataFrame(c).rolling(HIGH_LOOK, min_periods=HIGH_NEED).max().to_numpy()
        v = np.where(B.has & (np.nan_to_num(D.vol) > 0), D.vol, np.nan)
        vs = v / c9._roll(v, "median", 1)

        def middle(a):
            a = np.where(F.tradable, a, np.nan)
            out = np.full((n, 1), np.nan)
            rows = np.isfinite(a).any(1)
            out[rows, 0] = np.nanmedian(a[rows], 1)
            return out
        mid_dv, mid_u = middle(B.dv), middle(F.u)
        mkt = np.repeat(ret[:, [B.names.index("SPY")]], m, 1)
        small = np.repeat(np.array([[1.0 if k == "small" else 0.0 for k in D.kind]]), n, 0)
        ago = c9._back(c, BACK)
        asked = [(ret < 0, ret), (c9._back(ret, 1) < 0, c9._back(ret, 1)), (c9._back(ret, 2) < 0, c9._back(ret, 2)),
                 (np.abs(z1) >= BIG, z1), (where_ < HALF, where_), (c < avg, c + avg), (c >= NEAR * top, c + top),
                 (c < ago, c + ago), (vs >= BUSY, vs), (B.dv < mid_dv, B.dv + mid_dv), (F.u > mid_u, F.u + mid_u),
                 (small > 0, small), (mkt < 0, mkt)]
    known = F.tradable.copy()
    cell = np.zeros((n, m), np.int32)
    for j, (yes, src) in enumerate(asked):
        known &= np.isfinite(src)
        cell |= yes.astype(np.int32) << (NF - 1 - j)
    return np.where(known, cell, -1).astype(np.int16)


def cost_round(B: challenge.Data) -> np.ndarray:
    """A round trip's costs for a trade chosen at each close: twice a side at that close's readings."""
    dv = np.nan_to_num(B.dv)
    c = np.full(dv.shape, challenge.COSTS[-1][1])
    for floor, cost in reversed(challenge.COSTS):
        c = np.where(dv >= floor, cost, c)
    with np.errstate(all="ignore"):
        tick = np.where(np.isfinite(B.raw_close) & (np.nan_to_num(B.raw_close) > 0), challenge.TICK / B.raw_close, 0.0)
    return 2 * np.maximum(c, tick)


def profits(cells: np.ndarray, tr: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Row r: each counted stock's plain trade from close r, cut at +-CLIP, less its costs, less the mean plain
    trade of that close's counted stocks. NaN where the stock does not count or its trade is not known."""
    pool = (cells >= 0) & np.isfinite(tr)
    g = np.clip(np.where(pool, tr, 0.0), -CLIP, CLIP)
    k = pool.sum(1)
    base = g.sum(1) / np.maximum(k, 1)
    return np.where(pool, g - cost - base[:, None], np.nan)


# ---------- the tally and the search ----------
def stats(K: np.ndarray, S: np.ndarray, Q: np.ndarray, days: int):
    """(allowed, the past profit, the past profit less its doubt) for every pattern."""
    k = np.maximum(K, 1)
    with np.errstate(all="ignore"):
        m = S / k
        var = np.maximum(Q / k - m * m, 0.0) * K / np.maximum(K - 1, 1)
        sure = m - DOUBT * np.sqrt(var / k)
    return K >= max(MIN_DAYS, math.ceil(COVER * days)), m, sure


def landscape(adm: np.ndarray, sc: np.ndarray) -> np.ndarray | None:
    """The routine's score for every pattern, lower is better; the patterns not allowed get the worst allowed one."""
    if not adm.any():
        return None
    c = -sc
    return np.where(adm, c, c[adm].max())


def search(c: np.ndarray, adm: np.ndarray, angles: dict, key: tuple, seed: int = 0, others=OTHER_SEEDS) -> dict:
    """The routine's 100 readings, 100 blind tries and the truly best pattern."""
    n = len(c)
    order = np.argsort(c, kind="stable")
    rank = np.empty(n, np.int64)
    rank[order] = np.arange(n)
    prob = qpick.amplify(qpick.standard(c), angles["gammas"], angles["betas"])

    def read(sd):
        got = qpick.shots(prob, SHOTS, np.random.default_rng([sd, 10, *key, 0]))
        q = int(got[np.argmin(c[got])])
        return q if adm[q] else None
    q = read(seed)
    tries = np.random.default_rng([seed, 10, *key, 1]).integers(n, size=SHOTS)
    b = int(tries[np.argmin(c[tries])])
    top = max(1, int(round(TOP * n)))
    return {"routine": q, "tries": b if adm[b] else None, "exact": int(order[0]),
            "place": {"routine": None if q is None else float(rank[q] / n), "tries": float(rank[b] / n)},
            "middle": qpick.place_of_best(prob, order, SHOTS), "tail": float(prob[order[:top]].sum()),
            "allowed": float(adm.mean()), "others": [read(sd) for sd in others]}


def pass_hold(cells: np.ndarray, x: np.ndarray, h: int, plan: list, angles: dict | None, nf: int = NF,
              scrambles: int = SCRAMBLES, seed: int = 0, bins: bool = False, keep: bool = False, log=None,
              views: tuple | None = None, watch: tuple = (), need: int = 1) -> dict:
    """One walk through the closes for one hold. ``plan``: (month, s, e) ascending; a search for each month at close
    s-2-h, reading the closes up to it; with ``e``, the month's own profit for every pattern over the closes s-1 to
    e-1-h (trades inside the month). ``bins``: return each search's binned scores (to fit the angles), no search.
    ``keep``: also return the last search's arrays. ``views`` (the eleventh run): the searches to make, each
    (name, 0 for the past profit or 1 for it less its doubt, the patterns it may choose among or None for all, its
    angles); the default is this run's two. ``watch``: patterns whose profit in each month is also returned.
    ``need``: a pattern is allowed only if at least this many stocks fitted it at the needed share of the closes
    (1, this run's rule: any fit)."""
    from scipy.stats import spearmanr
    np_ = 3 ** nf
    if views is None:
        views = (("MEAN", 0, None, angles), ("SURE", 1, None, angles))
    K = np.zeros(np_, np.int32)
    wide_ = np.zeros(np_, np.int32)                    # closes at which ``need`` stocks or more fitted
    real = [np.zeros(np_), np.zeros(np_)]
    scr = [[np.zeros(np_), np.zeros(np_)] for _ in range(scrambles)]
    rngs = [np.random.default_rng([seed, 97, h, k]) for k in range(scrambles)]
    days = 0
    fit_at = {s - 2 - h: (mth, s) for mth, s, e in plan}
    snap_at = {s - 2: mth for mth, s, e in plan if e is not None}
    end_at = {e - 1 - h: mth for mth, s, e in plan if e is not None}
    out = {"h": h, "fits": {}, "oos": {}, "bins": {}}
    snap, held = {}, {}
    last = max([*fit_at, *end_at])
    for r in range(last + 1):
        pool = np.isfinite(x[r])
        if pool.any():
            cl, xv = cells[r][pool].astype(np.int64), x[r][pool]
            cnt = spread(np.bincount(cl, minlength=2 ** nf).astype(float), nf)
            has = cnt > 0
            if need > 1:
                wide_ += cnt >= need
            cnt[~has] = 1.0
            K += has
            days += 1
            for T, vals in [(real, xv), *[(T, xv[g.permutation(len(xv))]) for T, g in zip(scr, rngs)]]:
                d = spread(np.bincount(cl, weights=vals, minlength=2 ** nf), nf) / cnt
                T[0] += d
                T[1] += d * d
        if r in end_at and end_at[r] in snap and end_at[r] in held:
            mth = end_at[r]
            k0, s0 = snap.pop(mth)
            past, fits = held.pop(mth)
            dk = K - k0
            with np.errstate(all="ignore"):
                nxt = np.where(dk >= OOS_MIN, (real[0] - s0) / np.maximum(dk, 1), np.nan)
            good = np.isfinite(past) & np.isfinite(nxt)
            rec = {"n": int(good.sum())}
            if good.sum() >= 20:
                best = np.argsort(-np.where(good, past, -np.inf), kind="stable")[:min(TOPN, int(good.sum()))]
                rec.update(rho=float(spearmanr(past[good], nxt[good])[0]), top=float(nxt[best].mean()),
                           all=float(nxt[good].mean()))
            for name, _, sub, _ in views:
                if sub is None:
                    continue
                g = good[sub]
                rec[name] = {"n": int(g.sum())}
                if g.sum() >= 20:
                    ps_, nx_ = past[sub][g], nxt[sub][g]
                    best = np.argsort(-ps_, kind="stable")[:max(1, int(g.sum()) // 100)]
                    rec[name].update(rho=float(spearmanr(ps_, nx_)[0]), top=float(nx_[best].mean()), all=float(nx_.mean()))
            if watch:
                rec["watch"] = [float(nxt[i]) if np.isfinite(nxt[i]) else None for i in watch]
            out["oos"][mth] = rec
            for res in fits.values():
                for who in ("routine", "exact", "tries"):
                    if res.get(who):
                        p = res[who]["id"]
                        res[who].update(next=float(nxt[p]) if np.isfinite(nxt[p]) else None, next_days=int(dk[p]))
        if r in fit_at:
            mth, s = fit_at[r]
            if days < FIT_NEED:
                out["fits"][mth] = None
            else:
                adm, m, sure = stats(K, real[0], real[1], days)
                if need > 1:
                    adm &= wide_ >= COVER * days
                fits = {}
                for ki, (kind, si, sub, ang) in enumerate(views):
                    pick = (lambda a: a) if sub is None else (lambda a: a[sub])           # noqa: E731
                    back = (lambda i: int(i)) if sub is None else (lambda i: int(sub[i]))  # noqa: E731
                    sc, a_ = pick((m, sure)[si]), pick(adm)
                    c = landscape(a_, sc)
                    if c is None:
                        fits[kind] = None
                        continue
                    if bins:
                        zb, wb = qpick.binned(qpick.standard(c))
                        out["bins"][f"{mth}-{kind}"] = (zb, wb)
                        continue
                    res = search(c, a_, ang, (int(mth[:4]) * 100 + int(mth[5:7]), h, ki), seed=seed)
                    for who in ("routine", "exact", "tries"):
                        p = None if res[who] is None else back(res[who])
                        res[who] = None if p is None else {"id": p, "days": int(K[p]), "mean": float(m[p]),
                                                           "sure": float(sure[p])}
                    res["others"] = [None if q is None else back(q) for q in res["others"]]
                    res["best"] = float(sc[a_].max())
                    res["luck"] = [float(pick(stats(K, T[0], T[1], days)[1 + si])[a_].max()) for T in scr]
                    res["closes"] = days
                    fits[kind] = res
                    if keep and r == max(fit_at):
                        out.setdefault("kept", {})[kind] = {"c": c, "adm": adm, "m": m, "sure": sure}
                if not bins:
                    out["fits"][mth] = fits
                    held[mth] = (np.where(adm, m, np.nan).astype(np.float32), {k: v for k, v in fits.items() if v})
            if log:
                log(f"  hold {h}: {mth} searched ({days} closes read)")
        if r in snap_at:
            snap[snap_at[r]] = (K.copy(), real[0].copy())
    return out


_G: dict = {}


def _hold_job(h):
    g = _G
    return pass_hold(g["cells"], g["x"][h], h, g["plan"], g["angles"], scrambles=g["scrambles"], bins=g["bins"],
                     keep=g.get("keep", False), log=g.get("log"))


def passes(cells, xs: dict, plan: list, angles, scrambles=SCRAMBLES, bins=False, keep=False, jobs=2, log=print) -> dict:
    _G.update(cells=cells, x=xs, plan=plan, angles=angles, scrambles=scrambles, bins=bins, keep=keep, log=log)
    if jobs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(jobs, len(HOLDS))) as pool:
            got = pool.map(_hold_job, HOLDS)
    else:
        got = [_hold_job(h) for h in HOLDS]
    return {g["h"]: g for g in got}


def prepare(D: c9.Data9):
    F = c9.frame(D)
    cells = facts(D, F)
    cost = cost_round(D.base)
    trs = {h: c9.trade_returns(D.base, h) for h in HOLDS}
    return F, cells, trs, {h: profits(cells, trs[h], cost) for h in HOLDS}


def plan_for(dates: np.ndarray, first: str, last: str, virtual: bool = False) -> list:
    ms = [(mth, s, e) for mth, s, e in c9.months(dates, first) if mth <= last]
    if virtual:                                       # the month after the data: its search only
        ms.append((START[:7], len(dates), None))
    return ms


# ---------- the angles (searches before the study) ----------
def fit_angles(D: c9.Data9, log=print) -> dict:
    F, cells, trs, xs = prepare(D)
    got = passes(cells, xs, plan_for(D.base.dates, *ANGLE_MONTHS), None, scrambles=0, bins=True, log=log)
    keys = sorted((h, k) for h in got for k in got[h]["bins"])
    zb = np.stack([got[h]["bins"][k][0] for h, k in keys])
    wb = np.stack([got[h]["bins"][k][1] for h, k in keys])
    fit = qpick.train(zb, wb, LAYERS, top=TOP)
    return {"problems": [f"{k}-{h}" for h, k in keys], "layers": LAYERS, "top": TOP,
            "gammas": fit[LAYERS]["gammas"], "betas": fit[LAYERS]["betas"],
            "tail": {p: fit[p]["tail"] for p in fit}, "ceiling": {p: qpick.ceiling(TOP, p) for p in fit}}


def angles_file():
    return challenge.out_dir() / "angles10.json"


# ---------- the trader with a pattern ----------
def score_for(p: int, cells: np.ndarray, dv: np.ndarray, s: int, e: int, rng=None) -> np.ndarray:
    """(sessions, names): at closes s-1 to e, the dollar volume of the stocks that fit the pattern (so the trader's
    'highest first' is the most traded) and NaN elsewhere. ``rng``: a random number instead (any fitting stock)."""
    out = np.full(cells.shape, np.nan)
    rows = slice(max(0, s - 1), e + 1)
    cl = cells[rows]
    fit = (cl >= 0) & lut(digits(p))[np.maximum(cl, 0)]
    out[rows] = np.where(fit, np.nan_to_num(dv[rows]) if rng is None else rng.random(cl.shape), np.nan)
    return out


def trade(D, F, cells, p: int | None, cd: Cand, s: int, e: int, **kw) -> dict:
    if p is None:
        return {"final": float(CASH), "nav": [float(CASH)] * (e - s + 1), "costs": 0.0, "trades": [], "errors": [], "log": []}
    any_seed = kw.pop("any_seed", None)
    sc = score_for(p, cells, D.base.dv, s, e, rng=None if any_seed is None else np.random.default_rng(any_seed))
    got = c9.simulate(D, F, sc, -np.inf, cd.h, cd.size, s, e, cap=CAP, **kw)
    for t in got["trades"]:
        t["fits"] = int(np.isfinite(sc[t["row"]]).sum())
    return got


def _id(x) -> int | None:
    return None if not x else x["id"]


def month_run(D, F, cells, trs, fits_m: dict | None, s: int, e: int, stats_: bool = True, seeds=SEEDS) -> dict:
    """Every candidate over sessions s to e with the month's patterns (``fits_m``: {hold: {kind: search}})."""
    B = D.base
    wk = c9._weeks(B.dates, s, e)
    out = {}
    for ci, cd in enumerate(CANDIDATES):
        f = (fits_m or {}).get(str(cd.h)) or {}
        f = f.get(cd.kind) or {}
        p = _id(f.get("routine"))
        got = trade(D, F, cells, p, cd, s, e)
        ts = got["trades"]
        row = {"final": got["final"], "low": float(min(got["nav"])), "costs": got["costs"], "pattern": p,
               "n": len(ts), "weeks": len({wk[int(np.searchsorted(B.dates, t["in"])) - s] for t in ts}),
               "of_weeks": len(set(wk)), "errors": len(got["errors"])}
        if stats_:
            tr, tl = trs[cd.h], []
            for t in ts:
                r, i = t["row"], B.names.index(t["t"])
                pool = F.tradable[r] & np.isfinite(tr[r])
                mine = tr[r, i]
                tl.append({"ret": t["ret"], "how": t["how"], "kind": t["kind"], "fits": t["fits"],
                           "menu": float(tr[r][pool].mean()) if pool.any() else None,
                           "plain": None if not np.isfinite(mine) else float(mine),
                           "place": None if not (pool.any() and np.isfinite(mine)) else float((tr[r][pool] > mine).mean())})
            row["tl"] = tl
            row["blind"] = [trade(D, F, cells, p, cd, s, e, rng=np.random.default_rng([sd, s, ci]))["final"] for sd in seeds]
            row["anyfit"] = [trade(D, F, cells, p, cd, s, e, any_seed=[sd, s, ci, 5])["final"] for sd in seeds]
            row["exact"] = trade(D, F, cells, _id(f.get("exact")), cd, s, e)["final"]
            row["tries"] = trade(D, F, cells, _id(f.get("tries")), cd, s, e)["final"]
        out[cd.key] = row
    held = {"SPY": c5.hold(B, "SPY", s, e), "IWM": c5.hold(B, "IWM", s, e), "the menu": c9.hold_all(B, D.menu, s, e)}
    return {"cands": out, "held": held, "sessions": e - s + 1}


# ---------- the study ----------
def _mean(a) -> float | None:
    a = [x for x in a if x is not None and np.isfinite(x)]
    return float(np.mean(a)) if a else None


def _last(h: int, recs: list[dict]) -> dict:
    up = int(sum(r["rho"] > 0 for r in recs))
    tp = int(sum(r["top"] > r["all"] for r in recs))
    return {"h": h, "months": len(recs), "rho": _mean([r["rho"] for r in recs]), "up": up, "p": c9._sign(up, len(recs)),
            "top": _mean([r["top"] for r in recs]), "all": _mean([r["all"] for r in recs]), "top_ahead": tp,
            "top_p": c9._sign(tp, len(recs)), "patterns": _mean([r["n"] for r in recs])}


def summary(got: dict, fits: dict, oos: dict, known: str) -> dict:
    """``got``: {month: month_run}; ``fits``: {month: {hold: {kind: search}}}; ``oos``: {hold: {month: reading}}."""
    ms = list(got)
    sessions = sum(got[m]["sessions"] for m in ms)
    rows = []
    for cd in CANDIDATES:
        rs = [got[m]["cands"][cd.key] for m in ms]
        fin = np.array([r["final"] for r in rs])
        tl = [t for r in rs for t in r["tl"]]
        rets = np.array([t["ret"] for t in tl]) if tl else np.zeros(0)
        blind, anyfit = np.array([r["blind"] for r in rs]), np.array([r["anyfit"] for r in rs])
        bm, am = blind.mean(1), anyfit.mean(1)
        ex = [t["plain"] - t["menu"] for t in tl if t["plain"] is not None and t["menu"] is not None]
        places = [t["place"] for t in tl if t["place"] is not None]
        rows.append({
            "key": cd.key, "mean": float(fin.mean()), "median": float(np.median(fin)), "worst": float(fin.min()),
            "best": float(fin.max()), "above": int((fin > CASH).sum()), "months": len(fin),
            "low": float(min(r["low"] for r in rs)), "trades": len(tl), "per_week": len(tl) / (sessions / 5),
            "fewest": int(min(r["n"] for r in rs)), "none": int(sum(r["pattern"] is None for r in rs)),
            "won": float((rets > 0).mean()) if len(rets) else None,
            "trade_mean": float(rets.mean()) if len(rets) else None,
            "trade_median": float(np.median(rets)) if len(rets) else None,
            "win_mean": float(rets[rets > 0].mean()) if (rets > 0).any() else None,
            "loss_mean": float(rets[rets <= 0].mean()) if (rets <= 0).any() else None,
            "stopped": float(np.mean([t["how"].startswith("stop") for t in tl])) if tl else None,
            "worst_trade": float(rets.min()) if len(rets) else None,
            "excess": float(np.mean(ex)) if ex else None, "place": float(np.median(places)) if places else None,
            "fits": float(np.median([t["fits"] for t in tl])) if tl else None,
            "mid_share": float(np.mean([t["kind"] == "mid" for t in tl])) if tl else None,
            "blind_mean": float(bm.mean()), "ahead": [int((fin > bm).sum()), len(fin)],
            "ahead_p": c9._sign(int((fin > bm).sum()), len(fin)),
            "anyfit_mean": float(am.mean()), "anyfit_seeds": [float(anyfit.mean(0).min()), float(anyfit.mean(0).max())],
            "exact_mean": float(np.mean([r["exact"] for r in rs])), "tries_mean": float(np.mean([r["tries"] for r in rs]))})
    srch = []
    for kind in KINDS:
        for h in HOLDS:
            fs = [(m, (fits.get(m) or {}).get(str(h), {}) or {}) for m in ms]
            fs = [(m, f.get(kind)) for m, f in fs if f.get(kind)]
            if not fs:
                continue
            line = {"kind": kind, "h": h, "searches": len(fs),
                    "allowed": _mean([f["allowed"] for _, f in fs]), "closes": [fs[0][1]["closes"], fs[-1][1]["closes"]],
                    "place": float(np.median([f["place"]["routine"] if f["place"]["routine"] is not None else 1.0 for _, f in fs])),
                    "place_tries": float(np.median([f["place"]["tries"] for _, f in fs])),
                    "middle": _mean([f["middle"] for _, f in fs]), "tail": _mean([f["tail"] for _, f in fs]),
                    "hit": int(sum(_id(f["routine"]) == _id(f["exact"]) for _, f in fs)),
                    "none": int(sum(f["routine"] is None for _, f in fs)),
                    "best": _mean([f["best"] for _, f in fs]),
                    "luck": _mean([np.mean(f["luck"]) for _, f in fs]) if fs[0][1]["luck"] else None,
                    "luck_range": ([float(np.min([np.mean([f["luck"][k] for _, f in fs]) for k in range(len(fs[0][1]["luck"]))])),
                                    float(np.max([np.mean([f["luck"][k] for _, f in fs]) for k in range(len(fs[0][1]["luck"]))]))]
                                   if fs[0][1]["luck"] else None),
                    "above_luck": int(sum(f["best"] > max(f["luck"]) for _, f in fs if f["luck"]))}
            for who in ("routine", "exact", "tries"):
                have = [f[who] for _, f in fs if f[who] and f[who].get("next") is not None]
                up = int(sum(x["next"] > 0 for x in have))
                line[who] = {"past": _mean([x["mean"] for x in have]), "past_sure": _mean([x["sure"] for x in have]),
                             "next": _mean([x["next"] for x in have]), "up": [up, len(have)], "p": c9._sign(up, len(have)),
                             "days": _mean([x["days"] for x in have])}
                ids = [_id(f[who]) for _, f in fs]
                pairs = [(a, b) for a, b in zip(ids, ids[1:]) if a is not None and b is not None]
                line[who].update(shared=_mean([sum(x == y for x, y in zip(digits(a), digits(b))) for a, b in pairs]),
                                 same=[int(sum(a == b for a, b in pairs)), len(pairs)],
                                 distinct=len({i for i in ids if i is not None}),
                                 asked=_mean([sum(x != 2 for x in digits(i)) for i in ids if i is not None]))
            srch.append(line)
    last = [_last(h, [oos[str(h)][m] for m in ms if oos.get(str(h), {}).get(m, {}).get("rho") is not None]) for h in HOLDS]
    held = {k: [got[m]["held"][k] for m in ms] for k in got[ms[0]]["held"]}
    return {"known": known, "months": ms, "rows": rows, "search": srch, "last": last, "held": held,
            "finals": {cd.key: [got[m]["cands"][cd.key]["final"] for m in ms] for cd in CANDIDATES}}


def study(D: c9.Data9, angles: dict, jobs: int = 2, log=print, first: str = c9.FIRST_MONTH, scrambles: int = SCRAMBLES) -> dict:
    """The searches before every study month and before November, and the trader over the study months."""
    B = D.base
    F, cells, trs, xs = prepare(D)
    plan = plan_for(B.dates, first, "9999-12", virtual=True)
    ps = passes(cells, xs, plan, angles, scrambles=scrambles, jobs=jobs, log=log)
    fits = {mth: {str(h): ps[h]["fits"].get(mth) for h in HOLDS} for mth, _, _ in plan}
    oos = {str(h): ps[h]["oos"] for h in HOLDS}
    got = {}
    for mth, s, e in plan[:-1]:
        got[mth] = month_run(D, F, cells, trs, fits[mth], s, e)
        if log:
            log(f"  {mth} traded")
    st = summary(got, fits, oos, str(B.dates[-1]))
    st.update(fits={m: fits[m] for m in st["months"]}, november=fits[plan[-1][0]], oos=oos,
              tradable=int(np.median((cells >= 0).sum(1)[plan[0][1]:])), angles=angles)
    return st


def shown_for(rows: list[dict]) -> str:
    """The candidate run as a demonstration when the answer is CASH."""
    ranked = c9.order(rows)
    return ranked[0]["key"] if ranked else max(rows, key=lambda r: (r["mean"], r["median"]))["key"]


def _pc(x, d: int = 2) -> str:
    return "n/a" if x is None else f"{x:+.{d}%}"


def show_study(st: dict) -> None:
    rows = {r["key"]: r for r in st["rows"]}
    print(f"The tenth run's study: {len(st['months'])} months, {st['months'][0]} to {st['months'][-1]}, $500 at each "
          f"start; {3 ** NF:,} patterns over {NF} facts; about {st['tradable']} stocks counted at a close; nothing "
          f"after {st['known']} was read.")
    print("Q1  the search (the routine's best of 100 readings among all patterns; 0% is the best):")
    for x in st["search"]:
        print(f"  {x['kind']:4} {x['h']} sessions: {x['searches']} searches reading {x['closes'][0]} to {x['closes'][1]} "
              f"closes; {x['allowed']:.1%} of patterns allowed; the routine's best stood at {x['place']:.3%} (middle "
              f"case {x['middle']:.3%}), 100 blind tries at {x['place_tries']:.3%}; one reading in the best 0.1%: "
              f"{x['tail']:.2%}; it read the truly best pattern in {x['hit']} of {x['searches']}; none allowed in {x['none']}")
    print("Q2  the find against luck (the best pattern's past score; scrambled: the same search where no pattern can mean anything):")
    for x in st["search"]:
        if x["luck"] is None:
            continue
        print(f"  {x['kind']:4} {x['h']} sessions: real history {_pc(x['best'])} a trade; scrambled {_pc(x['luck'])} "
              f"({_pc(x['luck_range'][0])} to {_pc(x['luck_range'][1])} across the five); real above all five in "
              f"{x['above_luck']} of {x['searches']} searches")
    print("Q3  does the find last (the pattern's profit a trade: in the past it was chosen on, then in the month it trades):")
    for x in st["search"]:
        for who, name in (("routine", "the routine's"), ("exact", "the truly best"), ("tries", "blind tries'")):
            y = x[who]
            print(f"  {x['kind']:4} {x['h']} sessions, {name:15} past {_pc(y['past'])}, the month after {_pc(y['next'])}; "
                  f"above zero in {y['up'][0]} of {y['up'][1]} months (p {y['p']:.2f})")
    print("Q4  do patterns last at all (all allowed patterns: past profit against the month after):")
    for x in st["last"]:
        print(f"  {x['h']} sessions: rank agreement {x['rho']:+.3f} (above zero in {x['up']} of {x['months']} months, p "
              f"{x['p']:.2f}); the {TOPN:,} best by the past then made {_pc(x['top'])} a trade against {_pc(x['all'])} "
              f"for all {x['patterns']:,.0f} (ahead in {x['top_ahead']} of {x['months']} months, p {x['top_p']:.2f})")
    print(f"Q5  is it one pattern (answers shared with the month before's, of {NF}; facts it asks for):")
    for x in st["search"]:
        for who, name in (("routine", "the routine's"), ("exact", "the truly best")):
            y = x[who]
            print(f"  {x['kind']:4} {x['h']} sessions, {name:15} {y['shared']:.1f} shared; the same pattern in {y['same'][0]} "
                  f"of {y['same'][1]} months; {y['distinct']} different patterns; {y['asked']:.1f} facts asked for")
    print("Q6, Q7  month-ends from $500, the cadence and the trades (after costs):")
    print(f"  {'':10} {'mean':>8} {'middle':>8} {'worst':>8} {'best':>8} {'>$500':>6} {'a week':>7} {'fewest':>6} "
          f"{'won':>5} {'mean trade':>10} {'stopped':>7} {'blind':>8} {'any fit':>8} {'truly best':>10} {'tries':>8}")
    ranked = [r["key"] for r in c9.order(st["rows"])]
    for k in [*ranked, *[r["key"] for r in sorted(st["rows"], key=lambda r: -r["mean"]) if r["key"] not in ranked]]:
        r = rows[k]
        why = "" if k in ranked else ("  out: worst month" if r["worst"] < CASH * (1 - c9.TOLERANCE) else "  out: too few trades")
        print(f"  {k:10} {r['mean']:8.2f} {r['median']:8.2f} {r['worst']:8.2f} {r['best']:8.2f} {r['above']:3d}/{r['months']:<2d} "
              f"{r['per_week']:7.2f} {r['fewest']:6d} {r['won'] or 0:5.0%} {_pc(r['trade_mean']):>10} {r['stopped'] or 0:7.0%} "
              f"{r['blind_mean']:8.2f} {r['anyfit_mean']:8.2f} {r['exact_mean']:10.2f} {r['tries_mean']:8.2f}{why}")
    for k, v in st["held"].items():
        a = np.array([x for x in v if x is not None])
        print(f"  {k + ' held':28} mean {a.mean():7.2f}, middle {np.median(a):7.2f}, worst {a.min():7.2f}, best "
              f"{a.max():7.2f}, above $500 in {int((a > CASH).sum())} of {len(a)}")
    for r in st["rows"]:
        print(f"  {r['key']:10} against blind draws on the same days: ahead in {r['ahead'][0]} of {r['ahead'][1]} months (p "
              f"{r['ahead_p']:.2f}); the pick stood at {r['place'] or 0:.0%} among the day's stocks (50% is the middle); "
              f"mean win {_pc(r['win_mean'])}, mean loss {_pc(r['loss_mean'])}, worst trade {_pc(r['worst_trade'], 1)}; "
              f"the most traded of {r['fits'] or 0:.0f} that fit (middle case); {r['mid_share'] or 0:.0%} mid caps")
    print("November's patterns, fixed here before November is read:")
    for cd in CANDIDATES:
        if cd.size != "H":
            continue
        f = ((st["november"] or {}).get(str(cd.h)) or {}).get(cd.kind) or {}
        q = f.get("routine")
        print(f"  {cd.kind:4} {cd.h} sessions: {words(_id(q))}"
              + (f" [past {_pc(q['mean'])} a trade over {q['days']} closes]" if q else ""))
    print(f"The choice, by the ninth run's order (worst month no lower than ${CASH * (1 - c9.TOLERANCE):.0f}; "
          f"{c9.MIN_WEEK} trades a week or more and never fewer than {c9.MIN_MONTH} in a month; then the mean month-end):")
    for r in c9.order(st["rows"])[:5]:
        print(f"  {r['key']}: mean ${r['mean']:.2f}, middle ${r['median']:.2f}, worst ${r['worst']:.2f}, {r['per_week']:.2f} trades a week")
    ch = c9.choose(st["rows"])
    print(f"  -> {ch}" + (f"; shown on November as a demonstration, not as the holding: {shown_for(st['rows'])}" if ch == "CASH" else ""))
    print("A study on lists of survivors, with the best of 1.6 million patterns picked each month: it flatters. Paper only; never an edge.")


# ---------- November ----------
def run(D: c9.Data9, k_: str, november: dict, shown: tuple[str, ...] = ()) -> dict:
    """November with ``k_`` and the patterns the study fixed. ``shown``: under CASH, demonstrations."""
    B = D.base
    F = c9.frame(D)
    cells = facts(D, F)
    s, e = int(np.searchsorted(B.dates, START)), len(B.dates) - 1
    beside = {"cash": CASH, "SPY held": c5.hold(B, "SPY", s, e), "the small-cap fund (IWM) held": c5.hold(B, "IWM", s, e),
              "the menu held in equal parts": c9.hold_all(B, D.menu, s, e)}
    res = {"first": str(B.dates[s]), "last": str(B.dates[e]), "sessions": e - s + 1, "key": k_}

    def one(key):
        cd, ci = BY_KEY[key], [c.key for c in CANDIDATES].index(key)
        f = (november.get(str(cd.h)) or {}).get(cd.kind) or {}
        p = _id(f.get("routine"))
        got = trade(D, F, cells, p, cd, s, e, diary=True)
        more = {"the truly best pattern, the same trader": trade(D, F, cells, _id(f.get("exact")), cd, s, e)["final"],
                "the best of 100 blind tries' pattern": trade(D, F, cells, _id(f.get("tries")), cd, s, e)["final"],
                "a blind draw from the menu on the same days, twenty seeds":
                    sorted(trade(D, F, cells, p, cd, s, e, rng=np.random.default_rng([sd, s, ci]))["final"] for sd in SEEDS),
                "any fitting stock instead of the most traded, twenty seeds":
                    sorted(trade(D, F, cells, p, cd, s, e, any_seed=[sd, s, ci, 5])["final"] for sd in SEEDS)}
        return {"key": key, "text": cd.text, "pattern": p, "words": words(p), "past": f.get("routine"),
                "exact_words": words(_id(f.get("exact"))), "final": got["final"], "costs": got["costs"],
                "low": float(min(got["nav"])), "nav": got["nav"], "log": got["log"], "trades": got["trades"],
                "errors": got["errors"], "beside": {**beside, **more}}
    if k_ == "CASH":
        return {**res, "beside": beside, "final": CASH, "costs": 0.0, "low": CASH, "log": [], "trades": [], "errors": [],
                "shown": [one(k) for k in shown]}
    return {**res, **one(k_)}


def _show_month(res: dict) -> None:
    fits = {t["in"]: t["fits"] for t in res["trades"]}
    if res.get("words"):
        q = res.get("past")
        print(f"The pattern the routine read: a stock that {res['words']}"
              + (f" [past {_pc(q['mean'])} a trade more than the average stock, after costs, over {q['days']} closes]" if q else ""))
    for x in res["log"]:
        if x["do"] == "buy":
            print(f"{x['date']}  9:30 buy  {x['t']:6} ${x['money']:.2f}  ({x['kind']} cap; the most traded of "
                  f"{fits.get(x['date'], 0)} that fit; stop {x['stop']:+.1%})")
        elif x["do"] == "sell":
            print(f"{x['date']}  sell      {x['t']:6} ${x['money']:.2f}  ({x['how']}; {x['ret']:+.1%})")
        elif x["do"] == "no fill":
            print(f"{x['date']}  no fill   {x['t']} (no price at the open)")
        elif x["do"] == "close":
            held = ", ".join(f"{t} ${v:.2f}" for t, v in x["held"].items())
            print(f"{x['date']}  close ${x['value']:.2f}  (cash ${x['cash']:.2f}{'; ' + held if held else ''})"
                  + ("  [half size]" if x.get("brake") else ""))
    ts = res["trades"]
    if ts:
        r = np.array([t["ret"] for t in ts])
        print(f"{len(ts)} trades: {int((r > 0).sum())} made money; mean {r.mean():+.2%}, best {r.max():+.1%}, worst "
              f"{r.min():+.1%}; {sum(t['how'].startswith('stop') for t in ts)} stopped.")
    print(f"{'It would have ended' if res.get('demo') else 'End'}: ${res['final']:.2f} from $500 (costs paid "
          f"${res['costs']:.2f}; lowest close ${res['low']:.2f}).")
    print("Q8  beside it, the same sessions (not candidates):")
    for k, v in res["beside"].items():
        if isinstance(v, list):
            print(f"  {k:58} ${v[0]:.2f} to ${v[-1]:.2f}, the middle one ${np.median(v):.2f}; "
                  f"{sum(x > res['final'] for x in v)} of {len(v)} ended above the run")
        elif v is not None:
            print(f"  {k:58} ${v:.2f}")


def show_run(res: dict) -> None:
    print(f"The tenth run, {res['first']} to {res['last']} ({res['sessions']} sessions), $500, nothing borrowed: short "
          f"trades by the pattern the quantum routine found (simulated exactly; not run on a quantum computer).")
    if res["key"] == "CASH":
        print("Declared: CASH. No candidate passed the declared order in the study, so nothing was traded.")
    else:
        print(f"Declared: {res['key']}: {res['text']}.")
    _show_month(res)
    for sh in res.get("shown", []):
        print(f"Shown all the same, as a demonstration and not as the holding: {sh['key']}: {sh['text']}.")
        _show_month({**sh, "demo": True})
    print("One month is one draw: it says nothing about skill. Paper only; never an edge.")


def after(D: c9.Data9, november: dict, angles: dict, log=print) -> dict:
    """After the fact (hindsight): every candidate over November; the routine's other seeds; and which pattern
    November itself was best for, against where it stood before."""
    from scipy.stats import spearmanr
    B = D.base
    F, cells, trs, xs = prepare(D)
    s, e = int(np.searchsorted(B.dates, START)), len(B.dates) - 1
    got = month_run(D, F, cells, trs, november, s, e)
    rows = [{"key": k, "final": v["final"], "low": v["low"], "n": v["n"], "won": int(sum(t["ret"] > 0 for t in v["tl"])),
             "blind": sorted(float(x) for x in v["blind"]), "anyfit": sorted(float(x) for x in v["anyfit"]),
             "exact": v["exact"], "tries": v["tries"], "pattern": v["pattern"]} for k, v in got["cands"].items()]
    seeds = {}
    for cd in CANDIDATES:
        f = (november.get(str(cd.h)) or {}).get(cd.kind) or {}
        seeds[cd.key] = sorted(trade(D, F, cells, p, cd, s, e)["final"] for p in f.get("others", []))
    ps = passes(cells, xs, [(START[:7], s, e)], angles, scrambles=0, keep=True, log=log)
    hind = {}
    for h in HOLDS:
        kept, block = ps[h]["kept"], np.zeros(3 ** NF)
        K = np.zeros(3 ** NF, np.int32)
        for r in range(s - 1, e - h):
            pool = np.isfinite(xs[h][r])
            if not pool.any():
                continue
            cl = cells[r][pool].astype(np.int64)
            cnt = spread(np.bincount(cl, minlength=2 ** NF).astype(float), NF)
            K += cnt > 0
            block += spread(np.bincount(cl, weights=xs[h][r][pool], minlength=2 ** NF), NF) / np.maximum(cnt, 1.0)
        closes = e - h - (s - 1)
        m = kept["MEAN"]["m"]
        adm = kept["MEAN"]["adm"]
        ok = adm & (K >= math.ceil(COVER * closes))
        nov = np.where(ok, block / np.maximum(K, 1), np.nan)
        best = int(np.nanargmax(nov))
        before = np.argsort(np.argsort(-np.where(adm, m, -np.inf), kind="stable"), kind="stable")
        during = np.argsort(np.argsort(-np.where(ok, nov, -np.inf), kind="stable"), kind="stable")
        line = {"closes": closes, "patterns": int(ok.sum()), "rho": float(spearmanr(m[ok], nov[ok])[0]),
                "best": {"id": best, "words": words(best), "november": float(nov[best]), "past": float(m[best]),
                         "place_before": float(before[best] / adm.sum())}, "kinds": {}}
        for kind in KINDS:
            q = _id(((november.get(str(h)) or {}).get(kind) or {}).get("routine"))
            if q is not None and ok[q]:
                line["kinds"][kind] = {"id": q, "november": float(nov[q]), "place": float(during[q] / ok.sum())}
        hind[str(h)] = line
    return {"rows": rows, "seeds": seeds, "hindsight": hind}


def show_after(af: dict, k_: str | None, shown: tuple[str, ...] = ()) -> None:
    print("After the fact (hindsight, not a choice): every candidate over November, $500 at the start.")
    print(f"  {'':10} {'end':>8} {'lowest':>8} {'trades':>6} {'won':>4} {'truly best':>10} {'tries':>8}   blind draws; any fitting stock; the routine's twenty other seeds")
    for r in sorted(af["rows"], key=lambda r: -r["final"]):
        b, a, sd = r["blind"], r["anyfit"], af["seeds"][r["key"]]
        print(f"  {r['key']:10} {r['final']:8.2f} {r['low']:8.2f} {r['n']:6d} {r['won']:4d} {r['exact']:10.2f} {r['tries']:8.2f}   "
              f"${b[0]:.2f}-${b[-1]:.2f} (middle ${np.median(b):.2f}); ${a[0]:.2f}-${a[-1]:.2f} (${np.median(a):.2f}); "
              f"${sd[0]:.2f}-${sd[-1]:.2f} (${np.median(sd):.2f})"
              + ("   <- declared" if r["key"] == k_ else "") + ("   <- shown" if r["key"] in shown else ""))
    if k_ == "CASH":
        print("  the declared answer: CASH, $500.00")
    f = np.array([r["final"] for r in af["rows"]])
    print(f"  of the {len(f)}: {int((f > CASH).sum())} ended above $500; from ${f.min():.2f} to ${f.max():.2f}, the middle one ${np.median(f):.2f}")
    print("The pattern November itself was best for (known only afterwards), and where it stood before:")
    for h, x in af["hindsight"].items():
        b = x["best"]
        print(f"  {h} sessions ({x['closes']} closes, {x['patterns']:,} patterns with enough fits): a stock that {b['words']}: "
              f"{_pc(b['november'])} a trade in November; before November it had made {_pc(b['past'])} and stood at "
              f"{b['place_before']:.1%} among the allowed patterns (0% is the best). Past profit against November's, all "
              f"patterns: rank agreement {x['rho']:+.3f}.")
        for kind, y in x["kinds"].items():
            print(f"    the routine's {kind} pattern made {_pc(y['november'])} a trade in November and stood at {y['place']:.1%} there")


def without_costs(D: c9.Data9, angles: dict, log=print) -> dict:
    """Measured afterwards, not declared: Q4 and Q3 again with the costs left out of a trade's profit. A pattern of
    stocks that are cheap to trade stays cheap to trade, which is a lasting difference and no forecast of a price;
    this reading says how much of Q4's agreement is that."""
    B = D.base
    cells = facts(D, c9.frame(D))
    free = np.zeros(B.close.shape)
    xs = {h: profits(cells, c9.trade_returns(B, h), free) for h in HOLDS}
    plan = plan_for(B.dates, c9.FIRST_MONTH, "9999-12", virtual=True)
    ps = passes(cells, xs, plan, angles, scrambles=0, log=log)
    out = {"known": str(B.dates[-1]), "last": [], "best": []}
    for h in HOLDS:
        ms = [m for m, _, _ in plan[:-1]]
        out["last"].append(_last(h, [ps[h]["oos"][m] for m in ms if ps[h]["oos"].get(m, {}).get("rho") is not None]))
        have = [ps[h]["fits"][m]["MEAN"]["exact"] for m in ms if (ps[h]["fits"].get(m) or {}).get("MEAN")]
        have = [x for x in have if x.get("next") is not None]
        up = int(sum(x["next"] > 0 for x in have))
        out["best"].append({"h": h, "past": _mean([x["mean"] for x in have]), "next": _mean([x["next"] for x in have]),
                            "up": [up, len(have)], "p": c9._sign(up, len(have))})
    return out


def show_without_costs(g: dict) -> None:
    print("Measured afterwards, not declared: the same readings with the costs left out of a trade's profit.")
    for x in g["last"]:
        print(f"  {x['h']} sessions: rank agreement of past profit and the month after {x['rho']:+.3f} (above zero in {x['up']} of "
              f"{x['months']} months, p {x['p']:.2f}); the {TOPN:,} best by the past then made {_pc(x['top'])} a trade against "
              f"{_pc(x['all'])} for all (ahead in {x['top_ahead']} of {x['months']} months, p {x['top_p']:.2f})")
    for x in g["best"]:
        print(f"  {x['h']} sessions, the truly best pattern before costs: past {_pc(x['past'])}, the month after {_pc(x['next'])}; "
              f"above zero in {x['up'][0]} of {x['up'][1]} months (p {x['p']:.2f})")


def counts(D: c9.Data9, angles: dict, log=print) -> None:
    """2023 only, counts only: how many patterns are allowed and how often the trader trades. No result is printed."""
    B = D.base
    F, cells, trs, xs = prepare(D)
    plan = plan_for(B.dates, *ANGLE_MONTHS)
    ps = passes(cells, xs, plan, angles, scrambles=0, log=log)
    print(f"stocks counted at a close (all {NF} facts known, buyable), middle case: {int(np.median((cells >= 0).sum(1)[plan[0][1]:]))}")
    yes = [float(((cells[cells >= 0] >> (NF - 1 - j)) & 1).mean()) for j in range(NF)]
    print("share of yes: " + ", ".join(f"{FACTS[j][0]} {y:.0%}" for j, y in enumerate(yes)))
    n = {cd.key: [] for cd in CANDIDATES}
    sessions = 0
    for mth, s, e in plan:
        fm = {str(h): ps[h]["fits"].get(mth) for h in HOLDS}
        for h in HOLDS:
            for kind in KINDS:
                f = (fm[str(h)] or {}).get(kind)
                if f:
                    print(f"  {mth} {kind} {h}: {f['closes']} closes read, {f['allowed']:.1%} allowed, the routine's best at "
                          f"{(f['place']['routine'] if f['place']['routine'] is not None else 1):.3%}, tries at {f['place']['tries']:.3%}, "
                          f"tail {f['tail']:.2%}, asks {sum(x != 2 for x in digits(f['exact']['id']))} facts (truly best)")
        got = month_run(D, F, cells, trs, fm, s, e, stats_=False)
        sessions += e - s + 1
        for k, v in got["cands"].items():
            n[k].append(v["n"])
    for k, v in n.items():
        print(f"  {k}: {sum(v) / (sessions / 5):.2f} trades a week, fewest in a month {min(v)}, by month {v}")


def cmd(a) -> int:
    bank = Bank()
    od = challenge.out_dir()
    sp, rp, ap = od / "study10-2026-11.json", od / "run10-2026-11.json", od / "after10-2026-11.json"
    if a.what in ("angles", "counts", "study"):
        D = c9.cached(bank, KNOWN, build=False)
        assert str(D.base.dates[-1]) <= KNOWN
        if a.what == "angles":
            ang = fit_angles(D)
            angles_file().write_text(json.dumps(ang, indent=1))
            print(f"angles for {ang['layers']} layers from {len(ang['problems'])} searches before the months of 2023: one "
                  f"reading in the best {ang['top']:.1%}: " + ", ".join(f"{p} layers {t:.2%}" for p, t in ang["tail"].items())
                  + f" (the plain quantum search's ceiling at {ang['layers']}: {ang['ceiling'][ang['layers']]:.2%}; blind {ang['top']:.2%})")
            return 0
        ang = json.loads(angles_file().read_text())
        if a.what == "counts":
            counts(D, ang)
            return 0
        st = study(D, ang, jobs=a.jobs)
        sp.write_text(json.dumps(st, indent=1))
        show_study(st)
        return 0
    if a.what == "run":
        if DECLARED is None:
            raise SystemExit("nothing declared: read the study, set challenge10.DECLARED, commit, then run")
        if rp.exists() and not a.again:
            raise SystemExit(f"already run once: {rp} (python -m brain challenge10 show)")
        st = json.loads(sp.read_text())
        shown = (shown_for(st["rows"]),) if DECLARED == "CASH" else ()
        res = run(c9.cached(bank, END, build=False), DECLARED, st["november"], shown=shown)
        rp.write_text(json.dumps(res, indent=1))
        show_run(res)
        return 0
    if a.what == "after":
        if not rp.exists():
            raise SystemExit("not run yet: the after-the-fact table is read only once the declared run is saved")
        st = json.loads(sp.read_text())
        if not ap.exists():
            ap.write_text(json.dumps(after(c9.cached(bank, END, build=False), st["november"], st["angles"]), indent=1))
        res = json.loads(rp.read_text())
        show_after(json.loads(ap.read_text()), res["key"], shown=tuple(x["key"] for x in res.get("shown", [])))
        return 0
    if a.what == "gross":
        gp = od / "gross10-2026-11.json"
        if not rp.exists():
            raise SystemExit("not run yet: this reading was made after the run")
        if not gp.exists():
            D = c9.cached(bank, KNOWN, build=False)
            gp.write_text(json.dumps(without_costs(D, json.loads(sp.read_text())["angles"]), indent=1))
        show_without_costs(json.loads(gp.read_text()))
        return 0
    if a.what == "pattern":
        st = json.loads(sp.read_text())
        for h in HOLDS:
            for kind in KINDS:
                f = ((st["november"] or {}).get(str(h)) or {}).get(kind) or {}
                for who in ("routine", "exact", "tries"):
                    q = f.get(who)
                    print(f"{kind} {h} sessions, {who}: {words(_id(q))}"
                          + (f" [past {_pc(q['mean'])} a trade, less its doubt {_pc(q['sure'])}, {q['days']} closes]" if q else ""))
        return 0
    if sp.exists():
        show_study(json.loads(sp.read_text()))
    if rp.exists():
        show_run(json.loads(rp.read_text()))
    elif not sp.exists():
        raise SystemExit("nothing yet: python -m brain challenge9 data, then python -m brain challenge10 angles and study")
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("challenge10", help="the tenth run: the quantum routine searches every pattern for the short "
                                           "trades (docs/CHALLENGE.md)")
    p.add_argument("what", choices=("angles", "counts", "study", "run", "show", "after", "pattern", "gross"))
    p.add_argument("--jobs", type=int, default=2, help="study: the two holds side by side")
    p.add_argument("--again", action="store_true", help="run: again over a saved one (say why)")
    p.set_defaults(fn=cmd)
