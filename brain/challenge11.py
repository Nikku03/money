"""The eleventh run: the pattern search with some aid. Facts and their signs from the literature on human nature,
economics and markets.

Asked for on 2026-12-15, after the tenth run (the routine searched every pattern over thirteen chart facts; what
it found was the bounce after a fall at about the size of its costs; November's $546.42 was one trade): "Now try
giving some aid like some human nature, economics and other literature. And see if it can do something better".

Read as: the tenth run again with two kinds of aid. First, better facts: the thirteen yes/no facts are no longer
what a chart shows but thirteen effects the research literature names, each with its story of why people or
markets would leave it there. Second, a prior: for each fact the literature says which side is the good one for
a buyer, and one arm of the search may only ask for that side. A third arm does not search at all and simply
counts how many facts stand on the literature's side. The trader, the menu, the costs, the pacing, the allowed
rule, the routine and the order of choice are the tenth run's, unchanged. Simulated exactly on an ordinary
computer; nothing ran on a real quantum computer.

  the facts          each read at the close from what was public by then; "good" is the side the literature names
     human nature
       LOSER   it fell a usual three-session move or more over the last three sessions. Good: yes. People
               overreact and prices come back (De Bondt and Thaler 1985; Jegadeesh 1990; Lehmann 1990).
       MOM     it is higher than six months ago, the last month left out (126 and 20 sessions). Good: yes.
               People underreact to news and winners keep winning (Jegadeesh and Titman 1993).
       NEAR    it is within 5% of its highest close of 250 sessions. Good: yes. People anchor on the old high
               and are slow to price news beyond it (George and Hwang 2004).
       GAIN    it is above the average price paid for it over 250 sessions (closes weighted by dollars traded).
               Good: yes. Holders sell winners too early and hang on to losers (the disposition effect: Shefrin
               and Statman 1985; Grinblatt and Han 2005).
       LOTT    its largest one-day rise of the last 20 sessions is above the day's middle stock's. Good: no.
               People overpay for a small chance of a big win (Bali, Cakici and Whitelaw 2011).
       BUSY    today's volume was 1.5 times its usual (the median of the 60 before) or more. Good: yes. A
               stock that catches the eye gains holders (Gervais, Kaniel and Mingelgrin 2001). Barber and Odean
               (2008) read the same attention the other way; the first reading is the one taken.
       PEAD    its last results, 1 to 60 sessions ago, were met by a rise (the close after against the close
               before the report session). Good: yes. People are slow to take in results (Bernard and Thomas
               1989). No results in that time: no.
     economics and accounts
       PROFIT  it made a profit over the last twelve months as filed. Good: yes (Novy-Marx 2013; Fama and
               French 2015).
       DILUTE  its share count rose more than 5% over a year. Good: no. Companies sell shares when they are
               dear (Loughran and Ritter 1995; Pontiff and Woodgate 2008).
       CHEAP   its book value against its price is above the day's middle stock's. Good: yes (Fama and French
               1992).
       IND     its industry beat the market over the last five sessions. Good: yes. News travels slowly through
               an industry (Moskowitz and Grinblatt 1999; Hou 2007).
     other market literature
       SHORT   the shares sold short, against its shares outstanding, are above the day's middle stock's. Good:
               no. Short sellers are informed (Asquith, Pathak and Ritter 2005; Boehmer, Jones and Zhang 2008).
       INSIDE  its officers or directors bought shares on the open market in the last 63 sessions (filed
               Forms 4, their public role only). Good: yes (Lakonishok and Lee 2001). None known: no.
                     The accounts, the short interest, the insiders' trades and the industry's move are the
                     sixth run's readings (``brain/wide.py``), each from its filing or public day. A stock counts
                     at a close when it can be bought and every fact but PEAD and INSIDE is known.
  three arms         FREE   every pattern over the facts (yes, no or either: 1,594,323; 26 qubits): the search
                            may also go against the literature.
                     LIT    only patterns that never go against it: for each fact, the literature's side or
                            either (2^13 = 8,192; 13 qubits).
                     SUM    no search: at a close, the stock with the most facts on the literature's side.
  one change         allowed: a pattern must have been fitted by FIVE stocks or more at 60% of the closes read
                     (the tenth run asked for one). With these slower facts its rule let through patterns that
                     one or two stocks fit for a while and then leave, and the trader stood idle: see "Counted
                     on 2023" below. Five was picked there, on counts alone.
  unchanged          a pattern's past profit (its fitting stocks' plain two- or three-session trades after a
                     round trip's costs, less the average counted stock's); what a search may read (trades ended
                     before the month; 250 closes at least; a fit at 100 closes at least); the routine (three
                     layers, 100 readings, the best allowed one kept; seed 0), with
                     angles fitted for each arm on the searches before the months of 2023 and frozen in
                     ``research/challenge/angles11.json``; the pick (the most traded stock that fits; for SUM the
                     most traded of those with the highest count); the trader (one order a day, two open, two
                     buys in any five sessions, the stop, H and R, the costs); the order of choice (out under
                     $425 in the worst study month; out under 1.5 trades a week or under 4 in some month; the
                     highest mean month-end; CASH if that is not above $500; under CASH the first by the order
                     is shown as a demonstration). The score is the past profit as it is (the tenth run's MEAN;
                     its SURE was the weaker one and is dropped).
  the candidates     12: FREE, LIT or SUM x held 2 or 3 sessions x H or R.
  beside it          as in the tenth run: the truly best pattern of each arm, 100 blind tries, a blind draw from
                     the menu on the same days, any fitting stock in place of the most traded (twenty seeds
                     each), five scrambled histories; and the tenth run's own study lines on the same months.

Readings, fixed before the study (34 months, 2024-01 to 2026-10):
  L1  each fact alone: the stocks on the literature's side against those on the other, by the month's trades
      (the same profit measure, after costs). Thirteen readings, so one or two will look good by chance.
  L2  the count: at each close, does a stock with more facts on the literature's side make a better trade
      (rank agreement, 0 is none).
  Q1-Q5  the tenth run's, for FREE and for LIT: the search; the find against luck; does the find last; do
      patterns last; is it one pattern.
  Q6, Q7  dollars, cadence and risk for the 12, against blind draws and the menu held.
  B1  better than the tenth run? On the same months: the best patterns' profit in the month after (its Q4:
      the 1,000 best by the past then made -0.09% and -0.02% a trade after costs) and the first candidate's mean
      month-end (its MEAN-3H: $511.61, against $500.75 for blind draws and $507.11 for the menu held). "Better"
      is said only if both hold: the first candidate by the order ends a study month above $511.61 on average,
      and it is ahead of its own blind draws in more months than chance gives (sign test, p under 0.05).
      November is one draw and decides nothing.
  Q8  November beside.

Counted on 2023 before declaring (counts only: no profit of any month was read): 779 stocks counted at a close
in the middle case (884 can be bought; the rest lack accounts or short interest); share of yes: LOSER 12%, MOM
60%, NEAR 23%, GAIN 59%, LOTT 51%, BUSY 18%, PEAD 47%, PROFIT 85%, DILUTE 10%, CHEAP 49%, IND 46%, SHORT 50%,
INSIDE 17%; a stock has 6 facts on the literature's side in the middle case, the day's best one 11. With the
tenth run's rule (one fitting stock) the free arm traded 1.74 times a week with months of one and two trades
(its patterns asked for 7.8 facts and one or two stocks fitted); with three stocks one month still had one
trade; with five every arm traded 2.08 to 2.12 times a week and never fewer than 7 times in a month, with 10.8%
of the free arm's patterns allowed and 22.7% of the guided arm's. The angles, fitted on the 24 searches before
the months of 2023 for each arm: one reading falls in the arm's best 0.1% with a chance of 2.95% (FREE) and
2.78% (LIT), against 0.10% for a blind draw and a ceiling of 4.82%. The insiders' trades of the 430 mid caps
were collected for this run (SEC's quarterly data sets from 2021 and the Forms 4 since October; one ticker, BKH,
is no longer in SEC's list and has none).

What the agent knew when it drew this up: everything the tenth run's declaration lists, and now its whole study
and November (the chart patterns' profit did not last after costs; the reading made afterwards without costs,
+0.16% and +0.33% a trade for the best patterns; mid caps were picked nine times in ten; Semtech's last trade).
The thirteen facts are the standard list of the anomaly literature, written down with their signs before any of
them was scored here on any date; but this repo had already looked at several under other tests (the quality
tilt T1a FAILED on 2019-2026 with "not diluting" a lead at +0.17% a month; the news drift tests E1 and E2
FAILED; short interest failed as a signal in an earlier session; the sixth run's learner got nothing from the
accounts, insiders or short interest at five sessions), so the agent's expectation is not blind: most of these
effects were measured over months, on all listed stocks, before costs, and many have faded since they were
published (McLean and Pontiff 2016). Two or three sessions is not their horizon. The lists are of 2026
(survivors), which flatters buying losers above all. 20 candidates in two runs on the same 34 months. One month
is one draw. Paper only: nothing here places an order.

Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1:
  python -m brain challenge9 data [--run]; python -m brain challenge6 data    the bars and the small caps' readings
  python -m brain challenge11 data         the wider readings for the 430 mid caps
  python -m brain challenge11 angles       the routine's angles, from the searches before the months of 2023
  python -m brain challenge11 counts       2023, counts only: stocks counted, patterns allowed, trades a week
  python -m brain challenge11 study        months to 2026-10 only; fixes November's patterns
  python -m brain challenge11 run          November, once, with DECLARED
  python -m brain challenge11 show | after | pattern
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from brain import challenge, config, qpick, scan, wide
from brain import challenge5 as c5
from brain import challenge6 as c6
from brain import challenge9 as c9
from brain import challenge10 as c10
from brain.bank import Bank

START, END, KNOWN, LEARN_FROM = c9.START, c9.END, c9.KNOWN, c9.LEARN_FROM
CASH, HOLDS, SIZES, SEEDS = c9.CASH, c9.HOLDS, c9.SIZES, c9.SEEDS
# key, yes, no, the literature's good side (1 yes, 0 no), who says so
FACTS = (
    ("LOSER", "fell a usual three-session move or more over the last three sessions", "did not fall that much over the last three sessions", 1, "De Bondt and Thaler 1985; Jegadeesh 1990"),
    ("MOM", "is higher than six months ago, the last month left out", "is not higher than six months ago, the last month left out", 1, "Jegadeesh and Titman 1993"),
    ("NEAR", "is within 5% of its 250-session high", "is more than 5% under its 250-session high", 1, "George and Hwang 2004"),
    ("GAIN", "is above the average price paid for it over 250 sessions", "is at or under the average price paid for it over 250 sessions", 1, "Grinblatt and Han 2005"),
    ("LOTT", "had a larger one-day rise in 20 sessions than the day's middle stock", "had no larger one-day rise in 20 sessions than the day's middle stock", 0, "Bali, Cakici and Whitelaw 2011"),
    ("BUSY", "traded 1.5 times its usual volume or more", "traded under 1.5 times its usual volume", 1, "Gervais, Kaniel and Mingelgrin 2001"),
    ("PEAD", "rose on its last results (1 to 60 sessions ago)", "did not rise on results in the last 60 sessions", 1, "Bernard and Thomas 1989"),
    ("PROFIT", "made a profit over the last twelve months", "made no profit over the last twelve months", 1, "Novy-Marx 2013"),
    ("DILUTE", "grew its share count more than 5% in a year", "did not grow its share count more than 5% in a year", 0, "Pontiff and Woodgate 2008"),
    ("CHEAP", "has more book value for its price than the day's middle stock", "has no more book value for its price than the day's middle stock", 1, "Fama and French 1992"),
    ("IND", "is in an industry that beat the market over five sessions", "is in an industry that did not beat the market over five sessions", 1, "Moskowitz and Grinblatt 1999"),
    ("SHORT", "is sold short more than the day's middle stock", "is sold short no more than the day's middle stock", 0, "Asquith, Pathak and Ritter 2005"),
    ("INSIDE", "had officers or directors buying in the last 63 sessions", "had no officer or director buying in the last 63 sessions", 1, "Lakonishok and Lee 2001"))
NF = len(FACTS)
assert NF == c10.NF                     # the tenth run's tables and trader are used as they are
GOOD = tuple(f[3] for f in FACTS)
FALL, FORM, SKIP, NEAR, HIGH_LOOK, HIGH_NEED, MAX_LOOK, MAX_NEED, BUSY, PEAD_BACK, DIL = -1.0, 126, 20, 0.95, 250, 120, 20, 15, 1.5, 60, 0.05
ARMS = {"FREE": "any pattern over the literature's facts", "LIT": "a pattern that never goes against the literature",
        "SUM": "no search: the most facts on the literature's side"}
CAP, SHOTS, LAYERS, TOP, SCRAMBLES = c10.CAP, c10.SHOTS, c10.LAYERS, c10.TOP, c10.SCRAMBLES
ANGLE_MONTHS = c10.ANGLE_MONTHS
NEED = 5            # stocks that must fit a pattern at COVER of the closes read (picked on counts on 2023)


@dataclass(frozen=True)
class Cand:
    arm: str
    h: int
    size: str

    @property
    def key(self) -> str:
        return f"{self.arm}-{self.h}{self.size}"

    @property
    def text(self) -> str:
        return f"{ARMS[self.arm]}; held {self.h} sessions; {c9.SIZE_NAMES[self.size]}"


CANDIDATES = tuple(Cand(a, h, z) for a in ARMS for h in HOLDS for z in SIZES)
BY_KEY = {c.key: c for c in CANDIDATES}
# Set on 2026-12-15 from the study (research/challenge/study11-2026-11.json), by the declared order, before the
# November run: FREE-2H, a mean month-end of $510.98 over the 34 study months (the middle month $498.88, the worst
# $452.15; LIT-3H $508.49; the tenth run's MEAN-3H $511.61; the menu held $507.11). By the bar fixed for B1 that
# is not better than the tenth run. Its November pattern had made -0.10% a trade in the past it was chosen on.
DECLARED: str | None = "FREE-2H"


# ---------- patterns ----------
def lit_ids() -> np.ndarray:
    """The 2^NF patterns that never go against the literature: for each fact, its good side or either."""
    out = np.zeros(2 ** NF, np.int64)
    for j in range(NF):
        asked = (np.arange(2 ** NF) >> (NF - 1 - j)) & 1
        out = out * 3 + np.where(asked == 1, GOOD[j], 2)
    return out


def alone() -> tuple[int, ...]:
    """For each fact, the pattern that asks only for its good side, then the one that asks only for the other."""
    out = []
    for j in range(NF):
        for side in (GOOD[j], 1 - GOOD[j]):
            out.append(c10.number(tuple(side if i == j else 2 for i in range(NF))))
    return tuple(out)


def words(p: int | None) -> str:
    if p is None:
        return "no allowed pattern was read"
    said = [FACTS[j][1 if x == 1 else 2] for j, x in enumerate(c10.digits(p)) if x != 2]
    return "; ".join(said) if said else "any stock (no fact is asked for)"


def against(p: int) -> int:
    """How many of a pattern's asked answers go against the literature."""
    return sum(x != 2 and x != GOOD[j] for j, x in enumerate(c10.digits(p)))


# ---------- the data ----------
def _mid_cache() -> Path:
    p = config.home() / "challenge11"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"wide-mid-{LEARN_FROM}-{END}.npz"


def build_mid(bank: Bank, log=print) -> None:
    """The wider readings (``brain/wide.py``) for the 430 mid caps, to the run's last session. Each reading at a
    close uses only what was public by then, so the rows up to a date are what a build to that date gives (checked
    on the small caps: the sixth run's two saved builds agree on every row up to 2026-10-30)."""
    mids = c9.menu_lists()["mid"]
    W = wide.build(bank, mids, [t for t in scan.scan_tickers() if t not in set(mids)], LEARN_FROM, END, log=log)
    np.savez(_mid_cache(), dates=W["dates"], names=np.array(mids), **{"w_" + k: W[k] for k in wide.COLS})


WIDE = ("roa", "dil", "by", "ind5", "si", "insbuy", "since")


def wide_for(D: c9.Data9, last: str) -> dict:
    """The wider readings this run reads, on the bars' calendar and names: the small caps' from the sixth run's
    saved readings to ``last``, the mid caps' from this run's build, cut at ``last``. The funds have none."""
    B = D.base
    n, m = B.close.shape
    z6 = np.load(c6._cache(last), allow_pickle=False)
    if not _mid_cache().exists():
        raise SystemExit("no readings for the mid caps: python -m brain challenge11 data")
    zm = np.load(_mid_cache(), allow_pickle=False)
    assert list(z6["dates"]) == list(B.dates) and list(zm["dates"][:n]) == list(B.dates)
    at6, atm = {t: j for j, t in enumerate(z6["names"])}, {t: j for j, t in enumerate(zm["names"])}
    out = {k: np.full((n, m), np.nan, np.float32) for k in WIDE}
    for i, t in enumerate(B.names):
        if not D.menu[i]:
            continue
        src, j = (z6, at6[t]) if t in at6 else (zm, atm[t])
        for k in WIDE:
            out[k][:, i] = src["w_" + k][:n, j]
    return out


def facts(D: c9.Data9, F: c9.Frame9, W: dict) -> np.ndarray:
    """(sessions, names) int16: each stock's cell at each close (the facts as bits, the first the highest); -1 where
    it does not count. Row r reads rows up to r only."""
    import pandas as pd
    B = D.base
    c = np.where(B.has & (np.nan_to_num(B.close) > 0), B.close, np.nan)
    n, m = c.shape
    back = c9._back
    with np.errstate(all="ignore"):
        ret = c / back(c, 1) - 1
        ret[(ret > challenge.BAD_UP) | (ret < challenge.BAD_DOWN)] = np.nan
        ret3 = c / back(c, 3) - 1
        ret3[(ret3 > challenge.BAD_UP) | (ret3 < challenge.BAD_DOWN)] = np.nan
        z3 = ret3 / (F.u * np.sqrt(3.0))
        mom = back(c, SKIP) / back(c, FORM) - 1
        top = pd.DataFrame(c).rolling(HIGH_LOOK, min_periods=HIGH_NEED).max().to_numpy()
        dollars = np.where(B.has & (np.nan_to_num(D.vol) > 0) & (np.nan_to_num(B.raw_close) > 0), D.vol * B.raw_close, np.nan)
        paid = (pd.DataFrame(c * dollars).rolling(HIGH_LOOK, min_periods=HIGH_NEED).sum().to_numpy()
                / pd.DataFrame(np.where(np.isfinite(c), dollars, np.nan)).rolling(HIGH_LOOK, min_periods=HIGH_NEED).sum().to_numpy())
        jump = pd.DataFrame(ret).rolling(MAX_LOOK, min_periods=MAX_NEED).max().to_numpy()
        v = np.where(B.has & (np.nan_to_num(D.vol) > 0), D.vol, np.nan)
        vs = v / c9._roll(v, "median", 1)
        since = W["since"].astype(float)
        rose = np.zeros((n, m), bool)
        for k in range(1, PEAD_BACK + 1):                   # the report session was k sessions ago
            met = back(c, k - 1) / back(c, k + 1) - 1
            rose |= (since == k) & (np.nan_to_num(met) > 0)

        def middle(a):
            a = np.where(F.tradable, a, np.nan)
            out = np.full((n, 1), np.nan)
            rows = np.isfinite(a).any(1)
            out[rows, 0] = np.nanmedian(a[rows], 1)
            return out
        roa, dil, by, ind5, si = (W[k].astype(float) for k in ("roa", "dil", "by", "ind5", "si"))
        zero = np.zeros((n, m))
        asked = [(z3 <= FALL, z3), (mom > 0, mom), (c >= NEAR * top, c + top), (c > paid, c + paid),
                 (jump > middle(jump), jump + middle(jump)), (vs >= BUSY, vs), (rose, zero), (roa > 0, roa),
                 (dil > DIL, dil), (by > middle(by), by + middle(by)), (ind5 > 0, ind5), (si > middle(si), si + middle(si)),
                 (np.nan_to_num(W["insbuy"].astype(float)) > 0, zero)]
    known = F.tradable.copy()
    cell = np.zeros((n, m), np.int32)
    for j, (yes, src) in enumerate(asked):
        known &= np.isfinite(src)
        cell |= yes.astype(np.int32) << (NF - 1 - j)
    return np.where(known, cell, -1).astype(np.int16)


def count_of(cells: np.ndarray) -> np.ndarray:
    """How many facts stand on the literature's side, NaN where the stock does not count."""
    out = np.zeros(cells.shape)
    for j in range(NF):
        out += ((cells.astype(np.int32) >> (NF - 1 - j)) & 1) == GOOD[j]
    return np.where(cells >= 0, out, np.nan)


def prepare(D: c9.Data9, W: dict):
    F = c9.frame(D)
    cells = facts(D, F, W)
    cost = c10.cost_round(D.base)
    trs = {h: c9.trade_returns(D.base, h) for h in HOLDS}
    return F, cells, trs, {h: c10.profits(cells, trs[h], cost) for h in HOLDS}


# ---------- the searches ----------
_G: dict = {}


def views_for(angles: dict | None) -> tuple:
    a = angles or {}
    return (("FREE", 0, None, a.get("FREE")), ("LIT", 0, lit_ids(), a.get("LIT")))


def _hold_job(h):
    g = _G
    return c10.pass_hold(g["cells"], g["x"][h], h, g["plan"], None, scrambles=g["scrambles"], bins=g["bins"],
                         log=g.get("log"), views=views_for(g["angles"]), watch=alone(), need=g["need"])


def passes(cells, xs: dict, plan: list, angles, scrambles=SCRAMBLES, bins=False, jobs=2, log=print, need=None) -> dict:
    _G.update(cells=cells, x=xs, plan=plan, angles=angles, scrambles=scrambles, bins=bins, log=log,
              need=NEED if need is None else need)
    if jobs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(jobs, len(HOLDS))) as pool:
            got = pool.map(_hold_job, HOLDS)
    else:
        got = [_hold_job(h) for h in HOLDS]
    return {g["h"]: g for g in got}


def fit_angles(D: c9.Data9, W: dict, log=print) -> dict:
    F, cells, trs, xs = prepare(D, W)
    got = passes(cells, xs, c10.plan_for(D.base.dates, *ANGLE_MONTHS), None, scrambles=0, bins=True, log=log)
    out = {}
    for arm in ("FREE", "LIT"):
        keys = sorted((h, k) for h in got for k in got[h]["bins"] if k.endswith("-" + arm))
        zb = np.stack([got[h]["bins"][k][0] for h, k in keys])
        wb = np.stack([got[h]["bins"][k][1] for h, k in keys])
        fit = qpick.train(zb, wb, LAYERS, top=TOP)
        out[arm] = {"problems": [f"{k}-{h}" for h, k in keys], "layers": LAYERS, "top": TOP,
                    "gammas": fit[LAYERS]["gammas"], "betas": fit[LAYERS]["betas"],
                    "tail": {p: fit[p]["tail"] for p in fit}, "ceiling": {p: qpick.ceiling(TOP, p) for p in fit}}
    return out


def angles_file():
    return challenge.out_dir() / "angles11.json"


# ---------- the trader ----------
def sum_score(count: np.ndarray, dv: np.ndarray, s: int, e: int, rng=None) -> np.ndarray:
    """At closes s-1 to e: the dollar volume of the stocks with the day's highest count, NaN elsewhere."""
    out = np.full(count.shape, np.nan)
    rows = slice(max(0, s - 1), e + 1)
    cn = count[rows]
    top = np.where(np.isfinite(cn).any(1), np.nanmax(np.where(np.isfinite(cn), cn, -1.0), 1), np.inf)
    fit = np.isfinite(cn) & (cn == top[:, None])
    out[rows] = np.where(fit, np.nan_to_num(dv[rows]) if rng is None else rng.random(cn.shape), np.nan)
    return out


def trade(D, F, cells, count, what, cd: Cand, s: int, e: int, **kw) -> dict:
    """``what``: a pattern's number, "SUM", or None (no pattern: cash)."""
    if what is None:
        return {"final": float(CASH), "nav": [float(CASH)] * (e - s + 1), "costs": 0.0, "trades": [], "errors": [], "log": []}
    any_seed = kw.pop("any_seed", None)
    rng = None if any_seed is None else np.random.default_rng(any_seed)
    sc = sum_score(count, D.base.dv, s, e, rng) if what == "SUM" else c10.score_for(what, cells, D.base.dv, s, e, rng=rng)
    got = c9.simulate(D, F, sc, -np.inf, cd.h, cd.size, s, e, cap=CAP, **kw)
    for t in got["trades"]:
        t["fits"] = int(np.isfinite(sc[t["row"]]).sum())
        t["count"] = float(count[t["row"], D.base.names.index(t["t"])])
    return got


def _id(x):
    return None if not x else x["id"]


def month_run(D, F, cells, count, trs, xs, fits_m: dict | None, s: int, e: int, stats_: bool = True, seeds=SEEDS) -> dict:
    from scipy.stats import spearmanr
    B = D.base
    wk = c9._weeks(B.dates, s, e)
    out = {}
    for ci, cd in enumerate(CANDIDATES):
        f = ((fits_m or {}).get(str(cd.h)) or {}).get(cd.arm) or {}
        what = "SUM" if cd.arm == "SUM" else _id(f.get("routine"))
        got = trade(D, F, cells, count, what, cd, s, e)
        ts = got["trades"]
        row = {"final": got["final"], "low": float(min(got["nav"])), "costs": got["costs"], "pattern": what,
               "n": len(ts), "weeks": len({wk[int(np.searchsorted(B.dates, t["in"])) - s] for t in ts}),
               "of_weeks": len(set(wk)), "errors": len(got["errors"])}
        if stats_:
            tr, tl = trs[cd.h], []
            for t in ts:
                r, i = t["row"], B.names.index(t["t"])
                pool = F.tradable[r] & np.isfinite(tr[r])
                mine = tr[r, i]
                tl.append({"ret": t["ret"], "how": t["how"], "kind": t["kind"], "fits": t["fits"], "count": t["count"],
                           "menu": float(tr[r][pool].mean()) if pool.any() else None,
                           "plain": None if not np.isfinite(mine) else float(mine),
                           "place": None if not (pool.any() and np.isfinite(mine)) else float((tr[r][pool] > mine).mean())})
            row["tl"] = tl
            row["blind"] = [trade(D, F, cells, count, what, cd, s, e, rng=np.random.default_rng([sd, s, ci]))["final"] for sd in seeds]
            row["anyfit"] = [trade(D, F, cells, count, what, cd, s, e, any_seed=[sd, s, ci, 5])["final"] for sd in seeds]
            if cd.arm != "SUM":
                row["exact"] = trade(D, F, cells, count, _id(f.get("exact")), cd, s, e)["final"]
                row["tries"] = trade(D, F, cells, count, _id(f.get("tries")), cd, s, e)["final"]
        out[cd.key] = row
    l2 = {}
    if stats_:
        for h in HOLDS:
            rho = []
            for r in range(s - 1, e - h):
                good = np.isfinite(count[r]) & np.isfinite(xs[h][r])
                if good.sum() >= 30:
                    rho.append(float(spearmanr(count[r][good], xs[h][r][good])[0]))
            l2[str(h)] = rho
    held = {"SPY": c5.hold(B, "SPY", s, e), "IWM": c5.hold(B, "IWM", s, e), "the menu": c9.hold_all(B, D.menu, s, e)}
    return {"cands": out, "l2": l2, "held": held, "sessions": e - s + 1}


# ---------- the study ----------
_mean = c10._mean


def summary(got: dict, fits: dict, oos: dict, known: str) -> dict:
    ms = list(got)
    sessions = sum(got[m]["sessions"] for m in ms)
    rows = []
    for cd in CANDIDATES:
        rs = [got[m]["cands"][cd.key] for m in ms]
        fin = np.array([r["final"] for r in rs])
        tl = [t for r in rs for t in r["tl"]]
        rets = np.array([t["ret"] for t in tl]) if tl else np.zeros(0)
        blind, anyfit = np.array([r["blind"] for r in rs]), np.array([r["anyfit"] for r in rs])
        bm = blind.mean(1)
        places = [t["place"] for t in tl if t["place"] is not None]
        rows.append({
            "key": cd.key, "mean": float(fin.mean()), "median": float(np.median(fin)), "worst": float(fin.min()),
            "best": float(fin.max()), "above": int((fin > CASH).sum()), "months": len(fin),
            "low": float(min(r["low"] for r in rs)), "trades": len(tl), "per_week": len(tl) / (sessions / 5),
            "fewest": int(min(r["n"] for r in rs)), "none": int(sum(r["pattern"] is None for r in rs)),
            "won": float((rets > 0).mean()) if len(rets) else None,
            "trade_mean": float(rets.mean()) if len(rets) else None,
            "win_mean": float(rets[rets > 0].mean()) if (rets > 0).any() else None,
            "loss_mean": float(rets[rets <= 0].mean()) if (rets <= 0).any() else None,
            "stopped": float(np.mean([t["how"].startswith("stop") for t in tl])) if tl else None,
            "worst_trade": float(rets.min()) if len(rets) else None,
            "place": float(np.median(places)) if places else None,
            "fits": float(np.median([t["fits"] for t in tl])) if tl else None,
            "count": float(np.mean([t["count"] for t in tl])) if tl else None,
            "mid_share": float(np.mean([t["kind"] == "mid" for t in tl])) if tl else None,
            "blind_mean": float(bm.mean()), "ahead": [int((fin > bm).sum()), len(fin)],
            "ahead_p": c9._sign(int((fin > bm).sum()), len(fin)), "anyfit_mean": float(anyfit.mean()),
            "exact_mean": _mean([r.get("exact") for r in rs]), "tries_mean": _mean([r.get("tries") for r in rs])})
    srch = []
    for arm in ("FREE", "LIT"):
        for h in HOLDS:
            fs = [(m, ((fits.get(m) or {}).get(str(h)) or {}).get(arm)) for m in ms]
            fs = [(m, f) for m, f in fs if f]
            if not fs:
                continue
            nl = len(fs[0][1]["luck"])
            line = {"arm": arm, "h": h, "searches": len(fs), "allowed": _mean([f["allowed"] for _, f in fs]),
                    "closes": [fs[0][1]["closes"], fs[-1][1]["closes"]],
                    "place": float(np.median([f["place"]["routine"] if f["place"]["routine"] is not None else 1.0 for _, f in fs])),
                    "place_tries": float(np.median([f["place"]["tries"] for _, f in fs])),
                    "tail": _mean([f["tail"] for _, f in fs]),
                    "hit": int(sum(_id(f["routine"]) == _id(f["exact"]) for _, f in fs)),
                    "none": int(sum(f["routine"] is None for _, f in fs)), "best": _mean([f["best"] for _, f in fs]),
                    "luck": _mean([np.mean(f["luck"]) for _, f in fs]) if nl else None,
                    "luck_range": [float(np.min([np.mean([f["luck"][k] for _, f in fs]) for k in range(nl)])),
                                   float(np.max([np.mean([f["luck"][k] for _, f in fs]) for k in range(nl)]))] if nl else None,
                    "above_luck": int(sum(f["best"] > max(f["luck"]) for _, f in fs if f["luck"]))}
            for who in ("routine", "exact", "tries"):
                have = [f[who] for _, f in fs if f[who] and f[who].get("next") is not None]
                up = int(sum(x["next"] > 0 for x in have))
                ids = [_id(f[who]) for _, f in fs]
                pairs = [(a, b) for a, b in zip(ids, ids[1:]) if a is not None and b is not None]
                line[who] = {"past": _mean([x["mean"] for x in have]), "next": _mean([x["next"] for x in have]),
                             "up": [up, len(have)], "p": c9._sign(up, len(have)),
                             "shared": _mean([sum(x == y for x, y in zip(c10.digits(a), c10.digits(b))) for a, b in pairs]),
                             "same": [int(sum(a == b for a, b in pairs)), len(pairs)],
                             "distinct": len({i for i in ids if i is not None}),
                             "asked": _mean([sum(x != 2 for x in c10.digits(i)) for i in ids if i is not None]),
                             "against": _mean([against(i) for i in ids if i is not None])}
            srch.append(line)
    last, alone_, count_ = [], [], []
    for h in HOLDS:
        recs = [oos[str(h)][m] for m in ms if oos.get(str(h), {}).get(m, {}).get("rho") is not None]
        last.append({"arm": "FREE", **c10._last(h, recs)})
        lit = [r["LIT"] for r in recs if r.get("LIT", {}).get("rho") is not None]
        last.append({"arm": "LIT", **c10._last(h, lit)})
        for j in range(NF):
            pairs = [(r["watch"][2 * j], r["watch"][2 * j + 1]) for r in recs if r.get("watch")]
            pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
            up = int(sum(a > b for a, b in pairs))
            alone_.append({"h": h, "fact": FACTS[j][0], "good": _mean([a for a, _ in pairs]), "other": _mean([b for _, b in pairs]),
                           "gap": _mean([a - b for a, b in pairs]), "up": [up, len(pairs)], "p": c9._sign(up, len(pairs))})
        rho = [x for m in ms for x in got[m]["l2"][str(h)] if np.isfinite(x)]
        up = int(sum(x > 0 for x in rho))
        count_.append({"h": h, "rho": _mean(rho), "up": [up, len(rho)], "p": c9._sign(up, len(rho))})
    held = {k: [got[m]["held"][k] for m in ms] for k in got[ms[0]]["held"]}
    return {"known": known, "months": ms, "rows": rows, "search": srch, "last": last, "alone": alone_, "count": count_,
            "held": held, "finals": {cd.key: [got[m]["cands"][cd.key]["final"] for m in ms] for cd in CANDIDATES}}


def study(D: c9.Data9, W: dict, angles: dict, jobs: int = 2, log=print, first: str = c9.FIRST_MONTH,
          scrambles: int = SCRAMBLES) -> dict:
    B = D.base
    F, cells, trs, xs = prepare(D, W)
    count = count_of(cells)
    plan = c10.plan_for(B.dates, first, "9999-12", virtual=True)
    ps = passes(cells, xs, plan, angles, scrambles=scrambles, jobs=jobs, log=log)
    fits = {mth: {str(h): ps[h]["fits"].get(mth) for h in HOLDS} for mth, _, _ in plan}
    oos = {str(h): ps[h]["oos"] for h in HOLDS}
    got = {}
    for mth, s, e in plan[:-1]:
        got[mth] = month_run(D, F, cells, count, trs, xs, fits[mth], s, e)
        if log:
            log(f"  {mth} traded")
    st = summary(got, fits, oos, str(B.dates[-1]))
    st.update(fits={m: fits[m] for m in st["months"]}, november=fits[plan[-1][0]], oos=oos,
              counted=int(np.median((cells >= 0).sum(1)[plan[0][1]:])), angles=angles)
    return st


def shown_for(rows: list[dict]) -> str:
    return c10.shown_for(rows)


_pc = c10._pc


def tenth() -> dict | None:
    p = challenge.out_dir() / "study10-2026-11.json"
    return json.loads(p.read_text()) if p.exists() else None


def show_study(st: dict) -> None:
    rows = {r["key"]: r for r in st["rows"]}
    print(f"The eleventh run's study: {len(st['months'])} months, {st['months'][0]} to {st['months'][-1]}, $500 at each "
          f"start; {NF} facts from the literature; about {st['counted']} stocks counted at a close; nothing after "
          f"{st['known']} was read.")
    print("L1  each fact alone (a trade's profit after costs against the average stock: the literature's side, the other side, the gap):")
    for x in st["alone"]:
        j = [f[0] for f in FACTS].index(x["fact"])
        print(f"  {x['h']} sessions  {x['fact']:6} good is {'yes' if GOOD[j] else 'no ':3}: {_pc(x['good'])} against {_pc(x['other'])}, "
              f"gap {_pc(x['gap'])}; ahead in {x['up'][0]} of {x['up'][1]} months (p {x['p']:.2f})")
    print("L2  the count (does a stock with more facts on the literature's side make a better trade; rank agreement at each close):")
    for x in st["count"]:
        print(f"  {x['h']} sessions: {x['rho']:+.4f}, above zero at {x['up'][0]} of {x['up'][1]} closes (p {x['p']:.2f})")
    print("Q1  the search (the routine's best of 100 readings among the arm's patterns; 0% is the best):")
    for x in st["search"]:
        print(f"  {x['arm']:4} {x['h']} sessions: {x['searches']} searches reading {x['closes'][0]} to {x['closes'][1]} closes; "
              f"{x['allowed']:.1%} of its patterns allowed; the routine's best stood at {x['place']:.3%}, 100 blind tries at "
              f"{x['place_tries']:.3%}; one reading in the best 0.1%: {x['tail']:.2%}; it read the truly best pattern in "
              f"{x['hit']} of {x['searches']}; none allowed in {x['none']}")
    print("Q2  the find against luck (the best pattern's past profit; scrambled: the same search where no pattern can mean anything):")
    for x in st["search"]:
        if x["luck"] is not None:
            print(f"  {x['arm']:4} {x['h']} sessions: real history {_pc(x['best'])} a trade; scrambled {_pc(x['luck'])} "
                  f"({_pc(x['luck_range'][0])} to {_pc(x['luck_range'][1])}); real above all five in {x['above_luck']} of {x['searches']}")
    print("Q3  does the find last (the pattern's profit a trade: in the past it was chosen on, then in the month it trades):")
    for x in st["search"]:
        for who, name in (("routine", "the routine's"), ("exact", "the truly best"), ("tries", "blind tries'")):
            y = x[who]
            print(f"  {x['arm']:4} {x['h']} sessions, {name:15} past {_pc(y['past'])}, the month after {_pc(y['next'])}; above zero in "
                  f"{y['up'][0]} of {y['up'][1]} months (p {y['p']:.2f})")
    print("Q4  do patterns last (the arm's allowed patterns: past profit against the month after; the best hundredth by the past for LIT, the 1,000 best for FREE):")
    for x in st["last"]:
        if x["months"]:
            print(f"  {x['arm']:4} {x['h']} sessions: rank agreement {x['rho']:+.3f} (above zero in {x['up']} of {x['months']} months, p "
                  f"{x['p']:.2f}); the best by the past then made {_pc(x['top'])} a trade against {_pc(x['all'])} for all "
                  f"{x['patterns']:,.0f} (ahead in {x['top_ahead']} of {x['months']} months, p {x['top_p']:.2f})")
    print(f"Q5  is it one pattern (answers shared with the month before's, of {NF}; facts asked for; of them against the literature):")
    for x in st["search"]:
        for who, name in (("routine", "the routine's"), ("exact", "the truly best")):
            y = x[who]
            print(f"  {x['arm']:4} {x['h']} sessions, {name:15} {y['shared']:.1f} shared; the same pattern in {y['same'][0]} of "
                  f"{y['same'][1]} months; {y['distinct']} different patterns; {y['asked']:.1f} facts asked for, {y['against']:.1f} against the literature")
    print("Q6, Q7  month-ends from $500, the cadence and the trades (after costs):")
    print(f"  {'':8} {'mean':>8} {'middle':>8} {'worst':>8} {'best':>8} {'>$500':>6} {'a week':>7} {'fewest':>6} {'won':>5} "
          f"{'mean trade':>10} {'stopped':>7} {'blind':>8} {'any fit':>8} {'truly best':>10} {'tries':>8}")
    ranked = [r["key"] for r in c9.order(st["rows"])]
    for k in [*ranked, *[r["key"] for r in sorted(st["rows"], key=lambda r: -r["mean"]) if r["key"] not in ranked]]:
        r = rows[k]
        why = "" if k in ranked else ("  out: worst month" if r["worst"] < CASH * (1 - c9.TOLERANCE) else "  out: too few trades")
        ex = "n/a" if r["exact_mean"] is None else f"{r['exact_mean']:.2f}"
        tr = "n/a" if r["tries_mean"] is None else f"{r['tries_mean']:.2f}"
        print(f"  {k:8} {r['mean']:8.2f} {r['median']:8.2f} {r['worst']:8.2f} {r['best']:8.2f} {r['above']:3d}/{r['months']:<2d} "
              f"{r['per_week']:7.2f} {r['fewest']:6d} {r['won'] or 0:5.0%} {_pc(r['trade_mean']):>10} {r['stopped'] or 0:7.0%} "
              f"{r['blind_mean']:8.2f} {r['anyfit_mean']:8.2f} {ex:>10} {tr:>8}{why}")
    for k, v in st["held"].items():
        a = np.array([x for x in v if x is not None])
        print(f"  {k + ' held':28} mean {a.mean():7.2f}, middle {np.median(a):7.2f}, worst {a.min():7.2f}, best {a.max():7.2f}, "
              f"above $500 in {int((a > CASH).sum())} of {len(a)}")
    for r in st["rows"]:
        print(f"  {r['key']:8} against blind draws on the same days: ahead in {r['ahead'][0]} of {r['ahead'][1]} months (p "
              f"{r['ahead_p']:.2f}); the pick stood at {r['place'] or 0:.0%} among the day's stocks; mean win {_pc(r['win_mean'])}, "
              f"mean loss {_pc(r['loss_mean'])}, worst trade {_pc(r['worst_trade'], 1)}; the most traded of {r['fits'] or 0:.0f}; "
              f"{r['count'] or 0:.1f} facts on the literature's side; {r['mid_share'] or 0:.0%} mid caps")
    t10 = tenth()
    if t10:
        print("B1  the tenth run on the same months (chart facts, no aid):")
        for x in t10["last"]:
            print(f"  {x['h']} sessions: rank agreement {x['rho']:+.3f}; the 1,000 best by the past then made {_pc(x['top'])} a trade "
                  f"against {_pc(x['all'])} for all")
        r10 = {r["key"]: r for r in t10["rows"]}
        print("  month-ends: " + ", ".join(f"{k} ${r10[k]['mean']:.2f} (blind ${r10[k]['blind_mean']:.2f})" for k in ("MEAN-3H", "MEAN-3R", "MEAN-2R", "MEAN-2H")))
    print("November's patterns, fixed here before November is read:")
    for arm in ("FREE", "LIT"):
        for h in HOLDS:
            q = (((st["november"] or {}).get(str(h)) or {}).get(arm) or {}).get("routine")
            print(f"  {arm:4} {h} sessions: {words(_id(q))}" + (f" [past {_pc(q['mean'])} a trade over {q['days']} closes]" if q else ""))
    print(f"The choice, by the ninth run's order (worst month no lower than ${CASH * (1 - c9.TOLERANCE):.0f}; {c9.MIN_WEEK} "
          f"trades a week or more and never fewer than {c9.MIN_MONTH} in a month; then the mean month-end):")
    for r in c9.order(st["rows"])[:5]:
        print(f"  {r['key']}: mean ${r['mean']:.2f}, middle ${r['median']:.2f}, worst ${r['worst']:.2f}, {r['per_week']:.2f} trades a week")
    ch = c9.choose(st["rows"])
    print(f"  -> {ch}" + (f"; shown on November as a demonstration, not as the holding: {shown_for(st['rows'])}" if ch == "CASH" else ""))
    print("A study on lists of survivors, the second on these months, with the best pattern picked each month: it flatters. Paper only; never an edge.")


# ---------- November ----------
def run(D: c9.Data9, W: dict, k_: str, november: dict, shown: tuple[str, ...] = ()) -> dict:
    B = D.base
    F = c9.frame(D)
    cells = facts(D, F, W)
    count = count_of(cells)
    s, e = int(np.searchsorted(B.dates, START)), len(B.dates) - 1
    beside = {"cash": CASH, "SPY held": c5.hold(B, "SPY", s, e), "the small-cap fund (IWM) held": c5.hold(B, "IWM", s, e),
              "the menu held in equal parts": c9.hold_all(B, D.menu, s, e)}
    res = {"first": str(B.dates[s]), "last": str(B.dates[e]), "sessions": e - s + 1, "key": k_}

    def one(key):
        cd, ci = BY_KEY[key], [c.key for c in CANDIDATES].index(key)
        f = (november.get(str(cd.h)) or {}).get(cd.arm) or {}
        what = "SUM" if cd.arm == "SUM" else _id(f.get("routine"))
        got = trade(D, F, cells, count, what, cd, s, e, diary=True)
        more = {}
        if cd.arm != "SUM":
            more = {"the arm's truly best pattern, the same trader": trade(D, F, cells, count, _id(f.get("exact")), cd, s, e)["final"],
                    "the best of 100 blind tries' pattern": trade(D, F, cells, count, _id(f.get("tries")), cd, s, e)["final"]}
        more.update({"a blind draw from the menu on the same days, twenty seeds":
                     sorted(trade(D, F, cells, count, what, cd, s, e, rng=np.random.default_rng([sd, s, ci]))["final"] for sd in SEEDS),
                     "any fitting stock instead of the most traded, twenty seeds":
                     sorted(trade(D, F, cells, count, what, cd, s, e, any_seed=[sd, s, ci, 5])["final"] for sd in SEEDS)})
        return {"key": key, "text": cd.text, "pattern": what, "words": None if what == "SUM" else words(what),
                "past": f.get("routine"), "final": got["final"], "costs": got["costs"], "low": float(min(got["nav"])),
                "nav": got["nav"], "log": got["log"], "trades": got["trades"], "errors": got["errors"],
                "beside": {**beside, **more}}
    if k_ == "CASH":
        return {**res, "beside": beside, "final": CASH, "costs": 0.0, "low": CASH, "log": [], "trades": [], "errors": [],
                "shown": [one(k) for k in shown]}
    return {**res, **one(k_)}


def _show_month(res: dict) -> None:
    info = {t["in"]: t for t in res["trades"]}
    if res.get("words"):
        q = res.get("past")
        print(f"The pattern the routine read: a stock that {res['words']}"
              + (f" [past {_pc(q['mean'])} a trade more than the average stock, after costs, over {q['days']} closes]" if q else ""))
    for x in res["log"]:
        if x["do"] == "buy":
            t = info.get(x["date"], {})
            print(f"{x['date']}  9:30 buy  {x['t']:6} ${x['money']:.2f}  ({x['kind']} cap; the most traded of {t.get('fits', 0)}; "
                  f"{t.get('count', 0):.0f} of {NF} facts on the literature's side; stop {x['stop']:+.1%})")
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
    print(f"The eleventh run, {res['first']} to {res['last']} ({res['sessions']} sessions), $500, nothing borrowed: the "
          f"short trades with facts from the literature (the routine simulated exactly; not run on a quantum computer).")
    if res["key"] == "CASH":
        print("Declared: CASH. No candidate passed the declared order in the study, so nothing was traded.")
    else:
        print(f"Declared: {res['key']}: {res['text']}.")
    _show_month(res)
    for sh in res.get("shown", []):
        print(f"Shown all the same, as a demonstration and not as the holding: {sh['key']}: {sh['text']}.")
        _show_month({**sh, "demo": True})
    print("One month is one draw: it says nothing about skill. Paper only; never an edge.")


def after(D: c9.Data9, W: dict, november: dict, angles: dict, log=print) -> dict:
    """After the fact (hindsight): every candidate over November, the routine's other seeds, each fact alone in
    November and the patterns' own profit there."""
    B = D.base
    F, cells, trs, xs = prepare(D, W)
    count = count_of(cells)
    s, e = int(np.searchsorted(B.dates, START)), len(B.dates) - 1
    got = month_run(D, F, cells, count, trs, xs, november, s, e)
    rows = [{"key": k, "final": v["final"], "low": v["low"], "n": v["n"], "won": int(sum(t["ret"] > 0 for t in v["tl"])),
             "blind": sorted(float(x) for x in v["blind"]), "anyfit": sorted(float(x) for x in v["anyfit"]),
             "exact": v.get("exact"), "tries": v.get("tries")} for k, v in got["cands"].items()]
    seeds = {}
    for cd in CANDIDATES:
        f = ((november.get(str(cd.h)) or {}).get(cd.arm) or {}) if cd.arm != "SUM" else {}
        seeds[cd.key] = sorted(trade(D, F, cells, count, p, cd, s, e)["final"] for p in f.get("others", []))
    ps = passes(cells, xs, [(START[:7], s, e)], angles, scrambles=0, log=log)
    nov = {}
    for h in HOLDS:
        rec = ps[h]["oos"].get(START[:7], {})
        f = ps[h]["fits"].get(START[:7]) or {}
        line = {"rho": rec.get("rho"), "top": rec.get("top"), "all": rec.get("all"), "lit": rec.get("LIT"),
                "alone": [{"fact": FACTS[j][0], "good": rec["watch"][2 * j], "other": rec["watch"][2 * j + 1]} for j in range(NF)]
                if rec.get("watch") else [], "arms": {}, "l2": _mean(got["l2"][str(h)])}
        for arm in ("FREE", "LIT"):
            saved = (november.get(str(h)) or {}).get(arm) or {}
            again = f.get(arm) or {}
            line["arms"][arm] = {"same": _id(saved.get("routine")) == _id(again.get("routine")),
                                 "routine": (again.get("routine") or {}).get("next"), "exact": (again.get("exact") or {}).get("next")}
        nov[str(h)] = line
    return {"rows": rows, "seeds": seeds, "november": nov}


def show_after(af: dict, k_: str | None, shown: tuple[str, ...] = ()) -> None:
    print("After the fact (hindsight, not a choice): every candidate over November, $500 at the start.")
    print(f"  {'':8} {'end':>8} {'lowest':>8} {'trades':>6} {'won':>4} {'truly best':>10} {'tries':>8}   blind draws; any fitting stock; the routine's twenty other seeds")
    for r in sorted(af["rows"], key=lambda r: -r["final"]):
        b, a, sd = r["blind"], r["anyfit"], af["seeds"][r["key"]]
        ex = "n/a" if r["exact"] is None else f"{r['exact']:.2f}"
        tr = "n/a" if r["tries"] is None else f"{r['tries']:.2f}"
        print(f"  {r['key']:8} {r['final']:8.2f} {r['low']:8.2f} {r['n']:6d} {r['won']:4d} {ex:>10} {tr:>8}   "
              f"${b[0]:.2f}-${b[-1]:.2f} (middle ${np.median(b):.2f}); ${a[0]:.2f}-${a[-1]:.2f} (${np.median(a):.2f})"
              + (f"; ${sd[0]:.2f}-${sd[-1]:.2f} (${np.median(sd):.2f})" if sd else "")
              + ("   <- declared" if r["key"] == k_ else "") + ("   <- shown" if r["key"] in shown else ""))
    if k_ == "CASH":
        print("  the declared answer: CASH, $500.00")
    f = np.array([r["final"] for r in af["rows"]])
    print(f"  of the {len(f)}: {int((f > CASH).sum())} ended above $500; from ${f.min():.2f} to ${f.max():.2f}, the middle one ${np.median(f):.2f}")
    for h, x in af["november"].items():
        print(f"November itself, {h} sessions: past profit against November's, all allowed patterns: rank agreement "
              f"{x['rho']:+.3f}; the 1,000 best by the past made {_pc(x['top'])} a trade against {_pc(x['all'])} for all; the count's "
              f"rank agreement {x['l2']:+.4f}")
        for arm, y in x["arms"].items():
            print(f"    {arm}: the routine's pattern made {_pc(y['routine'])} a trade over all its fitting stocks, the truly best {_pc(y['exact'])}"
                  + ("" if y["same"] else "  (the search on the run's data read another pattern than the study fixed)"))
        print("    each fact alone (the literature's side, the other): "
              + "; ".join(f"{a['fact']} {_pc(a['good'])} / {_pc(a['other'])}" for a in x["alone"]))


def counts(D: c9.Data9, W: dict, angles: dict | None, log=print) -> None:
    """2023 only, counts only: stocks counted, how often each fact is yes, patterns allowed, trades a week."""
    B = D.base
    F, cells, trs, xs = prepare(D, W)
    count = count_of(cells)
    plan = c10.plan_for(B.dates, *ANGLE_MONTHS)
    a0 = plan[0][1]
    print(f"stocks counted at a close, middle case: {int(np.median((cells >= 0).sum(1)[a0:]))} (buyable: "
          f"{int(np.median(F.tradable.sum(1)[a0:]))}); first close with any: {B.dates[int(np.argmax((cells >= 0).any(1)))]}")
    ok = cells[a0:][cells[a0:] >= 0].astype(np.int32)
    print("share of yes: " + ", ".join(f"{FACTS[j][0]} {float(((ok >> (NF - 1 - j)) & 1).mean()):.0%}" for j in range(NF)))
    cn = count[a0:][np.isfinite(count[a0:])]
    print(f"facts on the literature's side: middle {np.median(cn):.0f}, from {cn.min():.0f} to {cn.max():.0f}; the day's highest, "
          f"middle case {np.median(np.nanmax(np.where(np.isfinite(count[a0:]), count[a0:], -1), 1)):.0f}")
    if angles is None:
        return
    ps = passes(cells, xs, plan, angles, scrambles=0, log=log)
    n = {cd.key: [] for cd in CANDIDATES}
    sessions = 0
    for mth, s, e in plan:
        fm = {str(h): ps[h]["fits"].get(mth) for h in HOLDS}
        for h in HOLDS:
            for arm in ("FREE", "LIT"):
                f = (fm[str(h)] or {}).get(arm)
                if f:
                    print(f"  {mth} {arm} {h}: {f['closes']} closes read, {f['allowed']:.1%} allowed, the routine's best at "
                          f"{(f['place']['routine'] if f['place']['routine'] is not None else 1):.3%}, tries at {f['place']['tries']:.3%}, "
                          f"tail {f['tail']:.2%}, asks {sum(x != 2 for x in c10.digits(f['exact']['id']))} facts (truly best)")
        got = month_run(D, F, cells, count, trs, xs, fm, s, e, stats_=False)
        sessions += e - s + 1
        for k, v in got["cands"].items():
            n[k].append(v["n"])
    for k, v in n.items():
        print(f"  {k}: {sum(v) / (sessions / 5):.2f} trades a week, fewest in a month {min(v)}, by month {v}")


def cmd(a) -> int:
    bank = Bank()
    od = challenge.out_dir()
    sp, rp, ap = od / "study11-2026-11.json", od / "run11-2026-11.json", od / "after11-2026-11.json"
    if a.what == "data":
        if not _mid_cache().exists():
            build_mid(bank)
        z = np.load(_mid_cache(), allow_pickle=False)
        print(f"the mid caps' wider readings: {len(z['names'])} names, {z['dates'][0]} to {z['dates'][-1]}")
        return 0
    if a.what in ("angles", "counts", "study"):
        D = c9.cached(bank, KNOWN, build=False)
        assert str(D.base.dates[-1]) <= KNOWN
        W = wide_for(D, KNOWN)
        if a.what == "angles":
            ang = fit_angles(D, W)
            angles_file().write_text(json.dumps(ang, indent=1))
            for arm, x in ang.items():
                print(f"{arm}: angles for {x['layers']} layers from {len(x['problems'])} searches before the months of 2023: one "
                      f"reading in the best {x['top']:.1%}: " + ", ".join(f"{p} layers {t:.2%}" for p, t in x["tail"].items())
                      + f" (ceiling {x['ceiling'][x['layers']]:.2%}; blind {x['top']:.2%})")
            return 0
        ang = json.loads(angles_file().read_text()) if angles_file().exists() else None
        if a.what == "counts":
            counts(D, W, ang)
            return 0
        st = study(D, W, ang, jobs=a.jobs)
        sp.write_text(json.dumps(st, indent=1))
        show_study(st)
        return 0
    if a.what == "run":
        if DECLARED is None:
            raise SystemExit("nothing declared: read the study, set challenge11.DECLARED, commit, then run")
        if rp.exists() and not a.again:
            raise SystemExit(f"already run once: {rp} (python -m brain challenge11 show)")
        st = json.loads(sp.read_text())
        shown = (shown_for(st["rows"]),) if DECLARED == "CASH" else ()
        D = c9.cached(bank, END, build=False)
        res = run(D, wide_for(D, END), DECLARED, st["november"], shown=shown)
        rp.write_text(json.dumps(res, indent=1))
        show_run(res)
        return 0
    if a.what == "after":
        if not rp.exists():
            raise SystemExit("not run yet: the after-the-fact table is read only once the declared run is saved")
        st = json.loads(sp.read_text())
        if not ap.exists():
            D = c9.cached(bank, END, build=False)
            ap.write_text(json.dumps(after(D, wide_for(D, END), st["november"], st["angles"]), indent=1))
        res = json.loads(rp.read_text())
        show_after(json.loads(ap.read_text()), res["key"], shown=tuple(x["key"] for x in res.get("shown", [])))
        return 0
    if a.what == "pattern":
        st = json.loads(sp.read_text())
        for h in HOLDS:
            for arm in ("FREE", "LIT"):
                f = ((st["november"] or {}).get(str(h)) or {}).get(arm) or {}
                for who in ("routine", "exact", "tries"):
                    q = f.get(who)
                    print(f"{arm} {h} sessions, {who}: {words(_id(q))}"
                          + (f" [past {_pc(q['mean'])} a trade, {q['days']} closes; {against(q['id'])} answers against the literature]" if q else ""))
        return 0
    if sp.exists():
        show_study(json.loads(sp.read_text()))
    if rp.exists():
        show_run(json.loads(rp.read_text()))
    elif not sp.exists():
        raise SystemExit("nothing yet: python -m brain challenge11 data, angles, then study")
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("challenge11", help="the eleventh run: the pattern search with facts and signs from the "
                                           "literature (docs/CHALLENGE.md)")
    p.add_argument("what", choices=("data", "angles", "counts", "study", "run", "show", "after", "pattern"))
    p.add_argument("--jobs", type=int, default=2, help="study: the two holds side by side")
    p.add_argument("--again", action="store_true", help="run: again over a saved one (say why)")
    p.set_defaults(fn=cmd)
