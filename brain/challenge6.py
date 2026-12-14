"""The sixth run: the network with wider information, fifty small caps. $500, November 2026, nothing borrowed.

Asked for on 2026-12-14, after the fifth run lost ($425.25 from $500): "So also include other things apart from
just price. Make a list of things that are available and other big institutions use. And take 50 small cap stocks.
And rerun with more info and also quantum part needs to identify pattern and other things like how one thing
influence other".

  the fifty          ``universe/us_small.json`` is this repo's small-cap list (SEC ranks 1501-3000 by 2026 market
                     value with annual accounts on file and prices since 2010: 510 companies). The fifty are every
                     tenth of it in the file's own order, from the first. Fixed here, before any reading.
  what it reads      36 readings at each close, nine kinds (``GROUPS``). The fifth run's thirteen (price and volume,
                     the scan's range and chance, the market's mood), then what ``brain/wide.py`` reads: the
                     accounts (8), the company's filings (3), its insiders' buying and selling (2), short interest
                     (3), the pull of five outside drivers (oil, Treasuries, the dollar, gold, bitcoin) and the
                     move of its industry and of its ten partners (7). Every reading is point-in-time. A stock
                     reading becomes its rank among that close's tradable small caps (0 to 1); one that is missing
                     sits in the middle (0.5). docs/CHALLENGE.md lists what large investors read and what of it
                     is here.
  what it learns     from one reading a week of all 510 small caps since 2021-07-01 (the first month with short
                     interest for listed stocks) whose next five sessions had closed before the month began: ``up``
                     or ``how``, as in the fifth run. Fitted once before a month, not touched during it. It
                     learns from the 510 and trades only the fifty. Seen while the readings were built, before
                     any outcome: nine of the 510 (TDS among the fifty) are no longer in the SEC's ticker list,
                     so their accounts, filings and insider readings are missing and sit in the middle; one of
                     the fifty (HZO) is never tradable by the scan's rule.
  the trader         the fifth run's, unchanged: every fifth open from the month's first, sell what is no longer
                     picked, buy the ``k`` highest readings above zero among the fifty, a ``k``-th of the account in
                     each; a close 10% under the start sells everything; only buying; costs by dollar volume.
  the combinations   48: table size 2, 3, 4 x inputs (``P`` price 8, ``PM`` with the scan's two and the mood 13,
                     ``C`` with the company's own 29, ``W`` with the outside 36) x what is learned (up, how) x
                     names held (5, 10).
  the choice         the fifth run's order, unchanged: each combination trades every month from 2024-01 to
                     2026-10 (34 months; the scan's own models were fitted on 2011-2023), $500 at each start,
                     fitted on what closed before that month. Those whose worst month ended under $425 are out;
                     of the rest the highest mean month-end wins (ties: the higher median, then the key). If none
                     is left, or the winner's mean is not above $500, the declared choice is cash. Declared
                     (``DECLARED``), committed, then November is run once.
  beside it          not candidates: the same grid with no tangling (table size 1), a straight line and boosted
                     trees (each family's own choice by the same order), cash, SPY held, the small-cap fund (IWM)
                     held, the fifty held in equal parts.
  the patterns       what the network picked up, read back from it (``brain/tables.py``): how much its answer
                     leans on each reading, and which two readings it uses only together (one thing changing what
                     another means). Whether a pattern is real is E4's question.

Readings fixed before the study was run (2026-12-14):
  E1  more information, in dollars: across the 34 study months, the network's twelve ``W`` combinations against
      their ``P`` twins (same size, target and names held): the mean month-end of each side, and the months the
      ``W`` side was ahead (a sign test on the twelve-pair mean).
  E2  more information, in agreement: at each trading morning of the study, the rank agreement (-1 to 1; 0 is
      none) between the readings and what the next five sessions did, among the 510 and among the fifty, for the
      network at table size 3 learning ``how`` with P, PM, C and W: the mean, the weeks above zero (a sign test),
      and the weeks W agreed better than P.
  E3  the tangling: the middle combination of each family's grid by mean month-end and the share above $500; and
      E2's agreement with all 36 readings for table size 3 against no tangling, the straight line and the trees.
  E4  the patterns: the network (table size 3, all 36, ``how``) fitted on 2021-07 to 2023-12 and again on 2024-01
      to 2026-10. The rank agreement between the two fits' leans (36) and between their pairs (630), against the
      same for five pairs of networks fitted to scrambled outcomes (the floor: what a network repeats with
      nothing to find). A pattern counts as found again only when the real agreement is above all five.
  E5  each reading alone: the weekly rank agreement between each of the 33 per-stock readings and what followed,
      2021-07 to 2026-10, among the 510: the mean, the weeks above zero, a two-sided sign test. One of 33 passes
      at p < 0.0015.
  E6  November, one draw: the declared combination's end against $500, SPY, IWM, the fifty held, its ``P`` twin,
      its twin with no tangling, and the other families' choices.

What the agent knew when it drew this up: all the fifth run showed. In November 2026 the fifth run's ten small
wild stocks fell 18-39% in the first week and its floor was hit on November 5; SPY held ended at $482.05 from $500;
bitcoin fell about 40% from November 5; the fifth run's 108 combinations ended between $402 and $518. It has not
looked at how the small-cap list, any of the fifty or IWM did in November. Choices made knowing this: the
established small-cap list as the menu (the repo's own, the natural reading of "small cap stocks") and keeping the
trader and its floor as they were. The order of choice is the fifth run's, word for word. Every direction test in
this repo has FAILED so far and the wider readings hold no tested direction (``brain/wide.py``); the honest
expectation is no edge. One month is one draw. Paper only: nothing here places an order.

Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1:
  python -m brain shortinterest collect; python -m brain insiders <the 510> --start 2021q1; python -m brain markets
  python -m brain challenge6 data       the readings to 2026-10-30 (and, with --run, to 2026-11-30)
  python -m brain challenge6 study      months to 2026-10 only; E1-E5; reads nothing after 2026-10-30
  python -m brain challenge6 run        November, once, with DECLARED
  python -m brain challenge6 show | after | fifty | sources
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from brain import challenge, challenge5 as c5, config, scan, shocks, wide
from brain.bank import Bank
from brain.tables import Tables, leans, together

START, END, KNOWN = "2026-11-02", "2026-11-30", "2026-10-30"
LEARN_FROM = "2021-07-01"                       # short interest for listed stocks begins in mid-June 2021
FIRST_MONTH = "2024-01"                         # the scan's own models were fitted on 2011-2023
SPLIT = "2024-01-01"                            # E4: the two halves the patterns are fitted on
CASH, H, RISK = c5.CASH, c5.H, c5.RISK
LIST, EVERY = "us_small", 10
HELD = ("SPY", "IWM")
GROUPS = (("price", c5.FRAME), ("the scan", ("half", "chance")), ("the market's mood", ("vix", "mkt5", "mkt20")),
          ("accounts", wide.ACCOUNTS), ("filings", wide.FILINGS), ("insiders", wide.INSIDERS),
          ("short interest", wide.SHORTS), ("drivers", wide.PULLS), ("neighbours", wide.NEIGHBOURS))
COLS = tuple(c for _, cs in GROUPS for c in cs)
GROUP_OF = {c: g for g, cs in GROUPS for c in cs}
INPUTS = {"P": 8, "PM": 13, "C": 29, "W": 36}
PLAIN = {
    "ret5": "its run against the market, 5 sessions", "ret20": "its run against the market, 20 sessions",
    "ret60": "its run against the market, 60 sessions", "hi52": "how far it is under its 52-week high",
    "lv20": "how wild it has been, 20 sessions", "lv60": "how wild it has been, 60 sessions",
    "volsurge": "its volume against its usual", "ldv": "how much of it trades",
    "half": "the scan's range for the next five sessions", "chance": "the scan's chance of a 20%+ day",
    "vix": "the market's fear (VIX)", "mkt5": "the market's run, 5 sessions", "mkt20": "the market's run, 20 sessions",
    "ey": "profit against its price (earnings yield)", "by": "net worth against its price (book yield)",
    "sy": "sales against its price", "roa": "profit on its assets", "grow": "sales growth",
    "dil": "change in its share count over a year", "lev": "debts over assets", "acc": "profit not backed by cash",
    "k8": "its news filings, 21 sessions", "offer": "papers to sell securities, 126 sessions",
    "since": "sessions since its last results", "insbuy": "insiders' buying, 63 sessions",
    "inssell": "insiders' selling, 63 sessions", "si": "shares sold short against all its shares",
    "dtc": "days of trading to cover the shorts", "sich": "change in shares sold short over a month",
    "pull_oil": "oil's pull on it", "pull_rates": "Treasuries' pull on it", "pull_dollar": "the dollar's pull on it",
    "pull_gold": "gold's pull on it", "pull_bitcoin": "bitcoin's pull on it",
    "ind5": "its industry's move, 5 sessions", "par5": "its partners' move, 5 sessions",
}
TARGETS = ("up", "how")
KS = (5, 10)
REF = ("T3", "how")                             # E2-E4's reference network
SAMPLE, FLOORS = 12_000, 5                      # E4: rows the fits are questioned on; scrambled fits per half
FAMILIES = c5.FAMILIES
assert len(COLS) == 36 and COLS[:13] == c5.COLS and set(PLAIN) == set(COLS)


@dataclass(frozen=True)
class Combo:
    kind: str       # T2, T3, T4: the network; T1: no tangling; L: a straight line; G: boosted trees
    inputs: str
    target: str
    k: int

    @property
    def key(self) -> str:
        return f"{self.kind}-{self.inputs}-{self.target}-{self.k}"

    @property
    def model(self) -> str:
        return f"{self.kind}-{self.inputs}-{self.target}"

    @property
    def family(self) -> str:
        return self.kind if self.kind in ("T1", "L", "G") else "T"

    @property
    def label(self) -> str:
        what = {"T1": "tables of size 1 (no tangling)", "L": "a straight line", "G": "boosted trees"}.get(
            self.kind, f"the network, tables of size {self.kind[1:]}")
        ins = {"P": "the 8 price readings", "PM": "price, the scan's two and the market's mood (13)",
               "C": "those and the company's own accounts, filings, insiders and short interest (29)",
               "W": "all 36 readings, the outside drivers and neighbours too"}[self.inputs]
        learn = "whether a five-session buy made money" if self.target == "up" else "how much a five-session buy made"
        return f"{what}, reading {ins}, learning {learn}; its {self.k} highest among the fifty"


def _grid(kinds) -> tuple[Combo, ...]:
    return tuple(Combo(kd, i, t, k) for kd in kinds for i in INPUTS for t in TARGETS for k in KS)


CANDIDATES = _grid(("T2", "T3", "T4"))          # 48: the only ones the choice is made among
CONTROLS = _grid(("T1", "L", "G"))              # beside them, for comparison
BY_KEY = {c.key: c for c in (*CANDIDATES, *CONTROLS)}

# The combination for November: set after the study is read, committed, then ``run`` is run once.
# Declared 2026-12-14 from research/challenge/study6-2026-11.json (34 months, 2024-01 to 2026-10, nothing after
# 2026-10-30 read): 46 of the 48 kept their worst month at $425 or more; of those the highest mean month-end was
# T4-W-how-5 ($522.38; median $510.47; worst $438.75; up in 22 of 34), the best of 48 on those same months. The
# study does not say the wider readings help: the twelve W combinations ended at a mean $503.07 against $504.60
# for their price-only twins (E1), and the readings agreed with what followed no better (E2: +0.020 against
# +0.021). The middle combination of the grid ended at $502.98; a straight line's at $505.75.
DECLARED: str | None = "T4-W-how-5"


def small_caps() -> list[str]:
    return list(json.loads((config.ROOT / "universe" / f"{LIST}.json").read_text())["tickers"])


def fifty(names: list[str] | None = None) -> list[str]:
    return (names or small_caps())[::EVERY][:50]


@dataclass
class Data6:
    d5: c5.Data5
    wide: dict          # wide.COLS -> (sessions, the small caps) float32, raw
    menu: np.ndarray    # (names,) bool: the fifty

    @property
    def base(self) -> challenge.Data:
        return self.d5.base


# ---------- the data ----------
def load(bank: Bank, last: str, log=print) -> Data6:
    """Prices, the frame, the scan's two and the mood as the fifth run loads them, then the wider readings. HELD
    are kept for their prices only: never tradable, never learned from."""
    names = small_caps()
    D = c5.load(bank, [*names, *HELD], LEARN_FROM, last, log=log)
    D.base.ok[:, len(names):] = False
    W = wide.build(bank, names, [t for t in scan.scan_tickers() if t not in set(names)], LEARN_FROM, last, log=log)
    if list(W["dates"]) != list(D.base.dates):
        raise SystemExit("the wider readings and the prices are on different calendars")
    chosen = set(fifty(names))
    return Data6(D, {k: W[k] for k in wide.COLS}, np.array([t in chosen for t in D.base.names]))


def _cache(last: str) -> Path:
    p = config.home() / "challenge6"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"data-{LEARN_FROM}-{last}.npz"


def cached(bank: Bank, last: str, log=print, build: bool = True) -> Data6:
    p = _cache(last)
    if p.exists():
        z = np.load(p, allow_pickle=False)
        B = challenge.Data(dates=z["dates"], names=list(z["names"]), **{k: z[k] for k in (
            "open", "close", "raw_open", "raw_close", "has", "dv", "ok", "chance", "half")})
        return Data6(c5.Data5(B, {k: z["f_" + k] for k in c5.FRAME}, {k: z["m_" + k] for k in ("vix", "mkt5", "mkt20")}),
                     {k: z["w_" + k] for k in wide.COLS}, z["menu"])
    if not build:
        raise SystemExit(f"no readings to {last}: python -m brain challenge6 data")
    D = load(bank, last, log=log)
    B = D.base
    np.savez(p, dates=B.dates, names=np.array(B.names), open=B.open, close=B.close, raw_open=B.raw_open,
             raw_close=B.raw_close, has=B.has, dv=B.dv, ok=B.ok, chance=B.chance, half=B.half, menu=D.menu,
             **{"f_" + k: a for k, a in D.d5.feat.items()}, **{"m_" + k: a for k, a in D.d5.mood.items()},
             **{"w_" + k: a for k, a in D.wide.items()})
    return D


def inputs(D: Data6) -> np.ndarray:
    """(sessions, names, 36) in [0, 1]; NaN rows where a name was not tradable. The first 13 as the fifth run
    makes them. A wider reading is its rank among that close's tradable small caps with a reading (the pulls are
    already 0 to 1); a missing one is 0.5."""
    from scipy.stats import rankdata
    B = D.base
    n, m = B.close.shape
    X = np.full((n, m, len(COLS)), np.nan, np.float32)
    X[:, :, :13] = c5.inputs(D.d5)
    w = next(iter(D.wide.values())).shape[1]
    for c, name in enumerate(COLS[13:], start=13):
        src = D.wide[name]
        col = np.full((n, m), 0.5, np.float32)
        if name in wide.PULLS:
            col[:, :w] = np.where(np.isfinite(src), src, 0.5)
        else:
            for i in range(n):
                ok = B.ok[i, :w] & np.isfinite(src[i])
                if ok.any():
                    col[i, :w][ok] = (rankdata(src[i, ok]) - 0.5) / int(ok.sum())
        X[:, :, c] = col
    X[~B.ok] = np.nan
    return X


def agreement(score: np.ndarray, out: np.ndarray, mask: np.ndarray | None = None, need: int = 10) -> float:
    """The rank agreement between a reading and what followed (Spearman's, -1 to 1), among names with both."""
    from scipy.stats import rankdata
    ok = np.isfinite(score) & np.isfinite(out)
    if mask is not None:
        ok &= mask
    if ok.sum() < need:
        return float("nan")
    a, b = rankdata(score[ok]), rankdata(out[ok])
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def hold_all(B: challenge.Data, menu: np.ndarray, s: int, e: int, cash: float = CASH) -> float:
    """The menu's names held in equal parts from session ``s``'s open to session ``e``'s close, with both costs.
    A name with no price that morning leaves its part in cash."""
    idx = np.flatnonzero(menu)
    part, total = cash / len(idx), 0.0
    for j in idx:
        v = c5.hold(B, B.names[j], s, e, cash=part)
        total += part if v is None else v
    return float(total)


# ---------- a month ----------
def months(dates: np.ndarray, first: str = FIRST_MONTH) -> list[tuple[str, int, int]]:
    out = []
    ym = np.array([d[:7] for d in dates])
    for mth in sorted(set(ym)):
        idx = np.flatnonzero(ym == mth)
        if mth >= first and c5.cut_for(int(idx[0])) >= H:
            out.append((mth, int(idx[0]), int(idx[-1])))
    return out


def month_run(D: Data6, X: np.ndarray, tr: np.ndarray, s: int, e: int, combos, diary_key: str | None = None) -> dict:
    """Every combination over sessions ``s`` to ``e``: each learner fitted once on what had closed before ``s``
    (all the small caps), then trading the fifty. Also each learner's agreement at every trading morning."""
    B = D.base
    rows = [d - 1 for d in range(s, e + 1, H)]
    out, readings, agree = {}, {}, {}
    for c in combos:
        if c.model not in readings:
            Xi = X[:, :, :INPUTS[c.inputs]]
            model, used = c5.fit(c.kind, Xi, tr, c.target, c5.cut_for(s))
            sc = c5.read(model, Xi, rows)
            agree[c.model] = [(str(B.dates[r]), agreement(sc[r], tr[r]), agreement(sc[r], tr[r], D.menu)) for r in rows]
            readings[c.model] = ({r: np.where(D.menu, v, np.nan) for r, v in sc.items()}, used)
        r = c5.simulate(B, readings[c.model][0], c.k, 0.0, s, e, diary=(c.key == diary_key))
        lo = min(r["nav"]) if r["nav"] else CASH
        out[c.key] = {"final": r["final"], "low": float(min(lo, r["final"])), "costs": r["costs"],
                      "rows": readings[c.model][1],
                      **({"log": r["log"], "nav": r["nav"], "errors": r["errors"]} if c.key == diary_key else {})}
    return {"combos": out, "agree": agree}


# ---------- the study: earlier months only ----------
_G: dict = {}


def _one_month(job):
    mth, s, e = job
    D, X, tr = _G["D"], _G["X"], _G["tr"]
    res = month_run(D, X, tr, s, e, (*CANDIDATES, *CONTROLS))
    held = {"SPY": c5.hold(D.base, "SPY", s, e), "IWM": c5.hold(D.base, "IWM", s, e),
            "the fifty": hold_all(D.base, D.menu, s, e)}
    return mth, {k: (v["final"], v["low"], v["costs"]) for k, v in res["combos"].items()}, res["agree"], held


def alone(D: Data6, X: np.ndarray, tr: np.ndarray) -> list[dict]:
    """E5: each per-stock reading by itself against what followed, one reading a week."""
    from scipy.stats import binomtest
    n = X.shape[0]
    grid = np.arange(n - 2 - H, -1, -H)
    out = []
    for c, name in enumerate(COLS):
        if GROUP_OF[name] == "the market's mood":
            continue
        a = np.array([agreement(X[r, :, c], tr[r], need=50) for r in grid])
        a = a[np.isfinite(a)]
        up = int((a > 0).sum())
        out.append({"input": name, "group": GROUP_OF[name], "mean": float(a.mean()) if len(a) else None,
                    "up": up, "weeks": int(len(a)),
                    "p": float(binomtest(up, len(a), 0.5).pvalue) if len(a) else None})
    return out


def _rank_agree(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def patterns(D: Data6, X: np.ndarray, tr: np.ndarray, log=print) -> dict:
    """E4, and what the reference network leans on. Reads rows whose trades closed by the data's last session."""
    kind, target = REF
    n = X.shape[0]
    grid = np.arange(n - 2 - H, -1, -H)
    dates = D.base.dates
    Xg, rg = X[grid].reshape(-1, X.shape[2]), tr[grid].ravel()
    when = np.repeat(dates[grid], X.shape[1])
    use = np.isfinite(Xg).all(1) & np.isfinite(rg)
    Xg, rg, when = Xg[use].astype(np.float64), np.clip(rg[use], -c5.CLIP, c5.CLIP), when[use]
    halves = [when < SPLIT, when >= SPLIT]
    rng = np.random.default_rng(0)
    S = Xg[rng.choice(len(Xg), min(SAMPLE, len(Xg)), replace=False)]
    iu = np.triu_indices(len(COLS), 1)
    size = int(kind[1:])

    def read_back(y_of):
        got = []
        for h in halves:
            m = Tables(len(COLS), size).fit(Xg[h], y_of(rg[h]))
            got.append((leans(m, S), together(m, S)[iu]))
        return _rank_agree(got[0][0], got[1][0]), _rank_agree(got[0][1], got[1][1]), got
    real = read_back(lambda y: y)
    if log:
        log(f"  the two halves: leans {real[0]:+.3f}, pairs {real[1]:+.3f}")
    floor = []
    for seed in range(FLOORS):
        r2 = np.random.default_rng(100 + seed)
        got = read_back(lambda y: y[r2.permutation(len(y))])
        floor.append((got[0], got[1]))
        if log:
            log(f"  scrambled {seed + 1}: leans {got[0]:+.3f}, pairs {got[1]:+.3f}")
    full = Tables(len(COLS), size).fit(Xg, rg)
    L, T = leans(full, S), together(full, S)
    pairs_ = sorted(((float(T[a, b]), COLS[a], COLS[b]) for a, b in zip(*iu)), reverse=True)
    return {"reference": f"{kind}-W-{target}", "rows": [int(h.sum()) for h in halves], "sample": int(len(S)),
            "split": SPLIT, "leans_agree": real[0], "pairs_agree": real[1],
            "floor_leans": [f[0] for f in floor], "floor_pairs": [f[1] for f in floor],
            "leans": {c: float(L[i]) for i, c in enumerate(COLS)},
            "leans_first": {c: float(real[2][0][0][i]) for i, c in enumerate(COLS)},
            "leans_second": {c: float(real[2][1][0][i]) for i, c in enumerate(COLS)},
            "pairs": [{"a": a, "b": b, "together": t} for t, a, b in pairs_[:20]],
            "tangle": [round(x, 3) for x in full.tangle()], "numbers": full.numbers}


def study(D: Data6, jobs: int = 1, log=print) -> dict:
    X, tr = inputs(D), c5.trade_returns(D.base)
    ms = months(D.base.dates)
    _G.update(D=D, X=X, tr=tr)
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
    rows = []
    for c in (*CANDIDATES, *CONTROLS):
        fin = np.array([g[1][c.key][0] for g in got])
        low = np.array([g[1][c.key][1] for g in got])
        rows.append({"key": c.key, "family": c.family, "ends": [round(float(x), 2) for x in fin],
                     "mean": float(fin.mean()), "median": float(np.median(fin)), "worst": float(fin.min()),
                     "best": float(fin.max()), "up": int((fin > CASH).sum()), "low": float(low.min()),
                     "costs": float(np.mean([g[1][c.key][2] for g in got]))})
    agree = {}
    for mk in dict.fromkeys(c.model for c in (*CANDIDATES, *CONTROLS)):
        rec = [x for g in got for x in g[2][mk]]
        agree[mk] = {"dates": [x[0] for x in rec], "all": [x[1] for x in rec], "fifty": [x[2] for x in rec]}
    held = {k: [None if g[3][k] is None else round(g[3][k], 2) for g in got] for k in ("SPY", "IWM", "the fifty")}
    if log:
        log("  each reading alone (E5), then the patterns (E4)")
    return {"known": str(D.base.dates[-1]), "months": [g[0] for g in got], "held": held, "rows": rows, "agree": agree,
            "alone": alone(D, X, tr), "patterns": patterns(D, X, tr, log=log),
            "names": int(D.menu.sum()), "learned_from": len(small_caps())}


order, _sign = c5.order, c5._sign


def choose(rows: list[dict], family: str = "T") -> str:
    return c5.choose(rows, family)


def _twin(key: str, **change) -> str:
    c = BY_KEY[key]
    return Combo(change.get("kind", c.kind), change.get("inputs", c.inputs), c.target, c.k).key


def _agree_line(a) -> str:
    from scipy.stats import binomtest
    a = np.array([x for x in a if x is not None and np.isfinite(x)], float)
    if not len(a):
        return "no weeks"
    up = int((a > 0).sum())
    return (f"mean {a.mean():+.4f}, above zero in {up} of {len(a)} weeks "
            f"(sign test p {binomtest(up, len(a), 0.5, alternative='greater').pvalue:.2f})")


def show_study(st: dict, top: int = 10) -> None:
    rows, ms = st["rows"], st["months"]
    by = {r["key"]: r for r in rows}
    print(f"The study: {len(ms)} months, {ms[0]} to {ms[-1]}, $500 at the start of each; each learner fitted on the "
          f"{st['learned_from']} small caps' trades that had closed before the month, trading the fifty. "
          f"Nothing after {st['known']} was read.")
    net = [r for r in rows if r["family"] == "T"]
    passed = order(net)
    print(f"The network's {len(net)} combinations: {len(passed)} kept their worst month at $425 or more; "
          f"{sum(r['mean'] > CASH for r in net)} had a mean month-end above $500.")
    print(f"{'combination':16} {'mean':>8} {'median':>8} {'worst':>8} {'best':>8} {'months up':>10} {'lowest close':>13} {'costs':>7}")
    for r in passed[:top]:
        print(f"{r['key']:16} {r['mean']:8.2f} {r['median']:8.2f} {r['worst']:8.2f} {r['best']:8.2f} "
              f"{r['up']:>4} of {len(ms):<3} {r['low']:13.2f} {r['costs']:7.2f}")
    picks_ = {f: choose(rows, f) for f in FAMILIES}
    print("By the declared order, each family's choice:")
    for f, k in picks_.items():
        r = by.get(k)
        print(f"  {FAMILIES[f]:36} {k:16}" + ("" if r is None else f" mean ${r['mean']:.2f}, median ${r['median']:.2f}, "
              f"worst ${r['worst']:.2f}, up in {r['up']} of {len(ms)}"))
    for name, v in st["held"].items():
        a = np.array([x if x is not None else np.nan for x in v], float)
        print(f"{name} held through each month: mean ${np.nanmean(a):.2f}, median ${np.nanmedian(a):.2f}, "
              f"worst ${np.nanmin(a):.2f}, up in {int((a > CASH).sum())} of {len(ms)}")
    w = np.mean([by[c.key]["ends"] for c in CANDIDATES if c.inputs == "W"], axis=0)
    p = np.mean([by[c.key]["ends"] for c in CANDIDATES if c.inputs == "P"], axis=0)
    print(f"E1  more information, in dollars: the network's twelve W combinations against their P twins: {_sign(w, p)}")
    for i in INPUTS:
        g = np.array([r["mean"] for r in net if BY_KEY[r["key"]].inputs == i])
        print(f"      the network reading {i:2} ({INPUTS[i]:2} readings): mean month-end ${g.mean():.2f} over its twelve "
              f"combinations (${g.min():.2f} to ${g.max():.2f})")
    print("E2  more information, in agreement (the network, table size 3, learning how much; 0 is none, 1 perfect):")
    ag = st["agree"]
    for i in INPUTS:
        a = ag[f"{REF[0]}-{i}-{REF[1]}"]
        print(f"      {i:2}  among the {st['learned_from']}: {_agree_line(a['all'])}")
        print(f"          among the fifty: {_agree_line(a['fifty'])}")
    aw, ap = (np.array(ag[f"{REF[0]}-{i}-{REF[1]}"]["all"], float) for i in ("W", "P"))
    both = np.isfinite(aw) & np.isfinite(ap)
    print(f"      W agreed better than P in {int((aw[both] > ap[both]).sum())} of {int(both.sum())} weeks")
    print("E3  the tangling. The middle combination of each grid by mean month-end, and the share above $500:")
    for f in FAMILIES:
        g = np.array([r["mean"] for r in rows if r["family"] == f])
        print(f"      {FAMILIES[f]:36} ${np.median(g):.2f}   {int((g > CASH).sum())} of {len(g)} above $500   "
              f"(best ${g.max():.2f}, worst ${g.min():.2f})")
    print("    agreement with all 36 readings, learning how much, among the small caps:")
    for kd in ("T3", "T1", "L", "G"):
        print(f"      {FAMILIES[kd if kd != 'T3' else 'T']:36} {_agree_line(ag[f'{kd}-W-how']['all'])}")
    if picks_["T"] != "CASH":
        a = np.array(by[picks_["T"]]["ends"])
        print(f"The network's choice ({picks_['T']}), flattered (the best of {len(net)} on these same months):")
        print(f"    against cash: {_sign(a, np.full(len(a), CASH))}")
        for name in ("SPY", "IWM", "the fifty"):
            print(f"    against {name} held: {_sign(a, np.array([x if x is not None else np.nan for x in st['held'][name]], float))}")
    else:
        print("The network's choice by the declared order is CASH: no combination passed the risk limit with a mean above $500.")
    show_patterns(st)
    print("Flattered: the list holds only companies still listed in 2026 (chosen by 2026 market value), and each "
          "choice is the best of its grid on the months it is judged on.")


def show_patterns(st: dict, top: int = 8) -> None:
    pt = st["patterns"]
    print(f"E4  the patterns ({pt['reference']}, {pt['numbers']} numbers), fitted on {pt['rows'][0]:,} readings before "
          f"{pt['split']} and again on {pt['rows'][1]:,} after:")
    for what, real, floor in (("what it leans on (36 readings)", pt["leans_agree"], pt["floor_leans"]),
                              ("what it uses together (630 pairs)", pt["pairs_agree"], pt["floor_pairs"])):
        verdict = "found again" if real > max(floor) else "not found again"
        print(f"      {what}: the two fits agree {real:+.3f}; with scrambled outcomes "
              + ", ".join(f"{x:+.3f}" for x in floor) + f": {verdict}")
    L = sorted(pt["leans"].items(), key=lambda kv: -kv[1])
    print("    fitted on everything, it leans most on:")
    for c, v in L[:top]:
        print(f"      {v:6.3f}  {PLAIN[c]} ({GROUP_OF[c]}; first half {pt['leans_first'][c]:.3f}, second {pt['leans_second'][c]:.3f})")
    by_group: dict[str, float] = {}
    for c, v in pt["leans"].items():
        by_group[GROUP_OF[c]] = by_group.get(GROUP_OF[c], 0.0) + v
    tot = sum(by_group.values()) or 1.0
    print("    by kind of information: " + ", ".join(f"{g} {100 * v / tot:.0f}%" for g, v in sorted(by_group.items(), key=lambda kv: -kv[1])))
    print("    and uses together (one changing what the other means):")
    for p in pt["pairs"][:top]:
        print(f"      {p['together']:6.3f}  {PLAIN[p['a']]}  x  {PLAIN[p['b']]}")
    print("E5  each reading alone against the next five sessions (rank agreement by week; one of 33 passes at p < 0.0015):")
    for r in sorted(st["alone"], key=lambda r: r["p"] if r["p"] is not None else 1.0)[:top]:
        print(f"      {r['mean']:+.4f}  above zero in {r['up']} of {r['weeks']} weeks (p {r['p']:.4f})  {PLAIN[r['input']]}")
    n_pass = sum(1 for r in st["alone"] if r["p"] is not None and r["p"] < 0.05 / len(st["alone"]))
    print(f"    {n_pass} of {len(st['alone'])} pass the bar.")


# ---------- November ----------
def out_dir() -> Path:
    return challenge.out_dir()


def run(D: Data6, key: str, st: dict) -> dict:
    B = D.base
    X, tr = inputs(D), c5.trade_returns(B)
    s = int(np.searchsorted(B.dates, START))
    e = len(B.dates) - 1
    picks_ = {f: choose(st["rows"], f) for f in ("T1", "L", "G")}
    twins = {} if key == "CASH" else {"its twin reading price only": _twin(key, inputs="P"),
                                      "its twin with no tangling": _twin(key, kind="T1")}
    keys = [k for k in dict.fromkeys([key, *twins.values(), *picks_.values()]) if k and k != "CASH"]
    got = month_run(D, X, tr, s, e, [BY_KEY[k] for k in keys], diary_key=key if key != "CASH" else None)
    beside = {"cash": CASH, "SPY held": c5.hold(B, "SPY", s, e), "the small-cap fund (IWM) held": c5.hold(B, "IWM", s, e),
              "the fifty held in equal parts": hold_all(B, D.menu, s, e)}
    for name, k in twins.items():
        beside[f"{name} ({k})"] = got["combos"][k]["final"]
    for f, k in picks_.items():
        beside[f"{FAMILIES[f]}'s choice by the same order ({k})"] = CASH if k == "CASH" else got["combos"][k]["final"]
    res = {"first": str(B.dates[s]), "last": str(B.dates[e]), "sessions": e - s + 1, "key": key, "beside": beside,
           "learned_to": str(B.dates[c5.cut_for(s) + 1 + H]), "w1_sha": scan.model_sha(), "s1_sha": shocks.model_sha(),
           "fifty": [t for t, on in zip(B.names, D.menu) if on]}
    if key == "CASH":
        return {**res, "final": CASH, "costs": 0.0, "low": CASH, "log": [], "errors": []}
    g, c = got["combos"][key], BY_KEY[key]
    return {**res, "label": c.label, "rows": g["rows"], "numbers": Tables(INPUTS[c.inputs], int(c.kind[1:])).numbers,
            "final": g["final"], "costs": g["costs"], "low": g["low"], "log": g["log"], "nav": g["nav"],
            "errors": g["errors"], "agree": got["agree"][c.model]}


def show_run(res: dict) -> None:
    print(f"The sixth run, {res['first']} to {res['last']} ({res['sessions']} sessions), $500, nothing borrowed, "
          f"fifty small caps.")
    print(f"Declared: {res['key']}" + ("" if res["key"] == "CASH" else f": {res['label']}."))
    if res["key"] != "CASH":
        print(f"Fitted on {res['rows']:,} weekly readings whose trades had closed by {res['learned_to']}; "
              f"the network holds {res['numbers']} numbers.")
    day = None
    for e in res.get("log", []):
        if e["date"] != day:
            day = e["date"]
            print(day)
        if e["do"] == "buy":
            print(f"  9:30 buy  {e['t']:6} ${e['money']:.2f}   (reading {e['reading']:+.4f})")
        elif e["do"] == "sell":
            print(f"  9:30 sell {e['t']:6} ${e['money']:.2f}")
        elif e["do"] == "close":
            print(f"  close: ${e['value']:.2f}" + (f"  (cash ${e['cash']:.2f})" if e["cash"] >= 0.01 else ""))
        elif e["do"] == "floor":
            print("  the floor: the account closed 10% or more under its start; everything is sold at the next open")
    print(f"End: ${res['final']:.2f} from $500 (costs paid ${res['costs']:.2f}; lowest close ${res['low']:.2f}).")
    print("E6  beside it, the same sessions (not candidates):")
    for name, v in res["beside"].items():
        print(f"  {name:62} " + ("no prices" if v is None else f"${v:.2f}"))
    if res.get("errors"):
        print("Sessions not counted as moves (beyond the data-error bounds): " + "; ".join(f"{t} {d} ({w})" for d, t, w in res["errors"]))
    print("One month is one draw: it says nothing about skill. Paper only; never an edge.")


def after(D: Data6) -> dict:
    """After the fact: every combination over November. Hindsight; none of it was a choice."""
    B = D.base
    X, tr = inputs(D), c5.trade_returns(B)
    s = int(np.searchsorted(B.dates, START))
    got = month_run(D, X, tr, s, len(B.dates) - 1, (*CANDIDATES, *CONTROLS))
    return {"rows": [{"key": k, "family": BY_KEY[k].family, "final": v["final"], "low": v["low"]}
                     for k, v in got["combos"].items()]}


def show_after(af: dict, key: str | None) -> None:
    print("After the fact (hindsight, not a choice): every combination over November, $500 at the start.")
    for f in FAMILIES:
        g = np.array([r["final"] for r in af["rows"] if r["family"] == f])
        print(f"  {FAMILIES[f]:36} {len(g):3} combinations: ended ${g.min():.2f} to ${g.max():.2f}, the middle one "
              f"${np.median(g):.2f}; {int((g > CASH).sum())} above $500")
    net = sorted((r for r in af["rows"] if r["family"] == "T"), key=lambda r: -r["final"])
    for i in INPUTS:
        g = np.array([r["final"] for r in net if BY_KEY[r["key"]].inputs == i])
        print(f"  the network reading {i:2}: the middle one ${np.median(g):.2f} (${g.min():.2f} to ${g.max():.2f})")
    if key and key != "CASH":
        print(f"  the declared one ({key}) stood {1 + [r['key'] for r in net].index(key)} of {len(net)} among the network's.")
    print("  the network's best and worst, with hindsight: " + ", ".join(f"{r['key']} ${r['final']:.2f}" for r in (net[0], net[-1])))


def show_sources() -> None:
    print("What the sixth run reads, by kind (each point-in-time), and where it comes from:")
    src = {"price": "the bank's daily prices (Yahoo Finance chart API, unofficial)", "the scan": "the scan's W1 and S1",
           "the market's mood": "SPY and the VIX", **wide.SOURCES}
    for g, cs in GROUPS:
        print(f"  {g} ({len(cs)}): " + "; ".join(PLAIN[c] for c in cs))
        print(f"      from {src[g]}")


def cmd(a) -> int:
    bank = Bank()
    od = out_dir()
    sp, rp, ap = od / "study6-2026-11.json", od / "run6-2026-11.json", od / "after6-2026-11.json"
    if a.what == "fifty":
        print(f"The fifty: every {EVERY}th of universe/{LIST}.json in its own order, from the first.")
        print(" ".join(fifty()))
        return 0
    if a.what == "sources":
        show_sources()
        return 0
    if a.what == "data":
        last = END if a.run else KNOWN
        D = cached(bank, last)
        print(f"readings to {D.base.dates[-1]}: {len(D.base.dates)} sessions, {len(D.wide['ey'][0])} small caps, "
              f"{int(D.menu.sum())} on the menu")
        return 0
    if a.what == "study":
        D = cached(bank, KNOWN, build=False)
        assert str(D.base.dates[-1]) <= KNOWN
        st = study(D, jobs=a.jobs)
        sp.write_text(json.dumps(st, indent=1))
        show_study(st)
        return 0
    if a.what == "run":
        if DECLARED is None:
            raise SystemExit("nothing declared: read the study, set challenge6.DECLARED, commit, then run")
        if rp.exists() and not a.again:
            raise SystemExit(f"already run once: {rp} (python -m brain challenge6 show)")
        res = run(cached(bank, END, build=False), DECLARED, json.loads(sp.read_text()))
        rp.write_text(json.dumps(res, indent=1))
        show_run(res)
        return 0
    if a.what == "after":
        if not rp.exists():
            raise SystemExit("not run yet: the after-the-fact table is read only once the declared run is saved")
        if not ap.exists():
            ap.write_text(json.dumps(after(cached(bank, END, build=False)), indent=1))
        show_after(json.loads(ap.read_text()), json.loads(rp.read_text())["key"])
        return 0
    if sp.exists():
        show_study(json.loads(sp.read_text()))
    if rp.exists():
        show_run(json.loads(rp.read_text()))
    elif not sp.exists():
        raise SystemExit("nothing yet: python -m brain challenge6 data, then study")
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("challenge6", help="the sixth run: the network with wider information (accounts, filings, "
                                          "insiders, short interest, drivers, neighbours), fifty small caps, $500, "
                                          "November 2026 (docs/CHALLENGE.md)")
    p.add_argument("what", choices=("data", "study", "run", "show", "after", "fifty", "sources"))
    p.add_argument("--jobs", type=int, default=1, help="study: months run side by side")
    p.add_argument("--run", action="store_true", help="data: the readings to the run's last session, not the study's")
    p.add_argument("--again", action="store_true", help="run again over a saved run (say why in the write-up)")
    p.set_defaults(fn=cmd)
