"""The fifth run: the lightly tangled network as a trader. $500, November 2026, nothing borrowed (docs/CHALLENGE.md).

Asked for on 2026-12-14, in the quantum-machine thread: "also integrate it with memory bank and brain to test if it
can trade better, keep the network lighly tangled and also play with it for different combinations. take last month
to backtest without seeing the future. and satart from 500 dollars and you an trade in any market like crypto,
options, stocks, forex, etc. use no leverage money, aim for maximum profit with manageable risks."

  the network        ``brain/tables.py``: a line of small tables, one per input, joined by 2, 3 or 4 numbers (the
                     table size). It is the object the quantum machine stores its states in, used as a learner.
  what it reads      at each close, for every tradable name, what the engine already computes there (the scan's
                     frame): its run against the market over 5, 20 and 60 sessions, how far it is under its
                     52-week high, how wild it has been (20 and 60 sessions), its volume against its usual, how
                     much of it trades; then the scan's own two readings (W1's range, S1's chance of a 20%+ day);
                     then the market's mood (the VIX and the market's own 5- and 20-session run). Each stock
                     reading is turned into its rank among that close's tradable names (0 to 1), each mood reading
                     into where it stands among its own last 500 sessions.
  what it learns     from one reading a week of every name since 2024-01-02 (the scan's models were fitted on
                     2011-2023) whose next five sessions had closed before the month began: ``up``, whether a buy
                     at the next open sold five sessions later made money, or ``how``, how much it made (cut at
                     +-30%). It is fitted once, before the month, and not touched during it.
  the trader         on the month's first open and every fifth open after it: sell what the network no longer
                     picks, then buy its ``k`` highest readings that are above zero (it expects a rise), a ``k``-th
                     of the account's value in each new one. Places it cannot fill stay in cash. Everything is
                     sold at the month's last close. Costs as in the first run (a side, by dollar volume).
  the risk           never more than a ``k``-th of the account put into one name (a fifth at most); and a floor:
                     when a close marks the account 10% or more under the month's start ($450), everything is sold
                     at the next open and the money waits for the month's end. A gap can take it under the floor.
  no leverage        only buying with the money in the account: no margin, no short sale, no option, no futures,
                     and no fund with leverage inside.
  any market         stocks (the scan's list), and through plain funds that hold the thing itself: bitcoin (IBIT),
                     ether (ETHA), euros (FXE), yen (FXY), gold, silver, oil, Treasuries and the big indexes
                     (``FUNDS``). They trade on the stock clock, so one clock serves the whole account. SPY
                     itself is never a pick (the scan measures every name against it). Options are
                     left out: the bank holds no option quotes to learn from, and the fourth run found no option
                     ticket bought outright whose mean end was above its cost.
  the combinations   108: table size 2, 3, 4 x inputs (``P`` the price readings, ``PB`` with the scan's two,
                     ``PBM`` with the mood) x what is learned (up, how) x names held (5, 10, 20) x the menu
                     (``all`` tradable names, or ``liq``: $20 million or more traded a day).
  the choice         "maximum profit with manageable risks": each combination trades every month from 2025-01 to
                     2026-10, $500 at each start, fitted on what closed before that month. Those whose worst month
                     ended under $425 (a 15% loss) are out; of the rest the highest mean month-end wins (ties: the
                     higher median, then the key). If none is left, or the winner's mean month-end is not above
                     $500, the declared choice is cash. Declared (``DECLARED``), committed, then November is run once.
  beside it          not candidates, run for comparison only: the same grid with no tangling (table size 1), with
                     a straight-line learner and with boosted trees (each family's own choice by the same order),
                     SPY held, the bitcoin fund held, cash, and the first run's rule (S1h) with $500.
  the clock          a trading morning's choice reads the row of the previous close and a network fitted on trades
                     that had closed before the month. Orders fill at that session's open; the book is marked at
                     each close. ``tests/test_challenge5.py`` checks that changing any later price changes no
                     earlier trade and no fitted number.

Readings fixed before the study was run (2026-12-14):
  D1  the study, 22 earlier months, each family's chosen combination (flattered: each is the best of its grid on
      these same months): the network's against cash ($500), against SPY held through each month, against the
      straight line's and the trees': the mean month-end, and the months ahead (a sign test).
  D2  no choice involved: the middle combination (by mean month-end) of the network's grid against the middle one
      of each other family's grid, and the share of the network's grid above $500.
  D3  November, one draw: the declared combination's end against $500, SPY held and the other families' choices.
  D4  whether the tangling adds anything: the declared combination with table size 1, in the study and in November.

What the agent knew when it drew this up: it worked through November 2026 with the person. Bitcoin fell about 40%
from November 5 to December 4, ether fell hard in early December, the first run's stock rule ended that window at
$114.58 from $100. It has not looked at how the stock market as a whole, or any name, did between November 2 and
November 30 for this run. Every direction test in this repo has FAILED so far; the honest expectation is no edge.
One month is one draw and says nothing about skill. Paper only: nothing here places an order.

Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 (the study runs one month a process):
  python -m brain challenge5 prices     the funds' daily prices into the bank
  python -m brain challenge5 study      months to 2026-10 only; reads nothing after 2026-10-30
  python -m brain challenge5 run        November, once, with DECLARED
  python -m brain challenge5 show | after
"""
from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from brain import challenge, config, scan, scantrader, shocks
from brain.bank import Bank
from brain.tables import Tables

START, END, KNOWN = "2026-11-02", "2026-11-30", "2026-10-30"
STUDY_FROM = challenge.STUDY_FROM               # 2024-01-02: the scan's models were fitted on 2011-2023
FIRST_MONTH = "2025-01"                         # the first study month: a year of readings to learn from
CASH = 500.0
H = 5                                           # sessions a purchase is held before the next choice
BAR = 0.0                                       # a name is bought only when its reading is above this
CLIP = 0.30                                     # ``how``: a five-session return is cut at +-30%
RISK = 0.15                                     # a combination whose worst study month lost more is out
STOP = 0.10                                     # a close this far under the month's start sells everything
DUST = 1.0                                      # under $1 nothing is bought
MOOD = 500                                      # sessions a mood reading is ranked against
FUNDS = ("SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "GLD", "SLV", "USO", "FXE", "FXY", "IBIT", "ETHA")
FRAME = ("ret5", "ret20", "ret60", "hi52", "lv20", "lv60", "volsurge", "ldv")
COLS = (*FRAME, "half", "chance", "vix", "mkt5", "mkt20")
INPUTS = {"P": 8, "PB": 10, "PBM": 13}          # each set is the first so-many of COLS
TARGETS = ("up", "how")
KS = (5, 10, 20)
MENUS = {"all": 0.0, "liq": 20e6}
FAMILIES = {"T": "the network (table size 2, 3, 4)", "T1": "no tangling (table size 1)",
            "L": "a straight line", "G": "boosted trees"}


@dataclass(frozen=True)
class Combo:
    kind: str       # T2, T3, T4: the network; T1: no tangling; L: a straight line; G: boosted trees
    inputs: str
    target: str
    k: int
    menu: str

    @property
    def key(self) -> str:
        return f"{self.kind}-{self.inputs}-{self.target}-{self.k}-{self.menu}"

    @property
    def family(self) -> str:
        return self.kind if self.kind in ("T1", "L", "G") else "T"

    @property
    def label(self) -> str:
        what = {"T1": "tables of size 1 (no tangling)", "L": "a straight line", "G": "boosted trees"}.get(
            self.kind, f"the network, tables of size {self.kind[1:]}")
        ins = {"P": "the price readings", "PB": "the price readings and the scan's two",
               "PBM": "the price readings, the scan's two and the market's mood"}[self.inputs]
        learn = "whether a five-session buy made money" if self.target == "up" else "how much a five-session buy made"
        menu = "all tradable names" if self.menu == "all" else "names trading $20 million or more a day"
        return f"{what}, reading {ins}, learning {learn}; its {self.k} highest among {menu}"


def _grid(kinds) -> tuple[Combo, ...]:
    return tuple(Combo(kd, i, t, k, m) for kd in kinds for i in INPUTS for t in TARGETS for k in KS for m in MENUS)


CANDIDATES = _grid(("T2", "T3", "T4"))          # 108: the only ones the choice is made among
CONTROLS = _grid(("T1", "L", "G"))              # beside them, for comparison
BY_KEY = {c.key: c for c in (*CANDIDATES, *CONTROLS)}

# The combination for November: set after the study was read, committed, then ``run`` is run once.
# Declared 2026-12-14 from research/challenge/study5-2026-11.json (22 months, 2025-01 to 2026-10, nothing after
# 2026-10-30 read): 56 of the 108 kept their worst month at $425 or more; of those the highest mean month-end was
# T3-PB-how-10-all ($544.49; median $529.41; worst $427.10; up in 16 of 22). The mean leans on one month ($956 in
# June 2025, two real jumps: Nektar and Vor Bio). The middle combination of the grid ended at $500.88.
DECLARED: str | None = "T3-PB-how-10-all"


@dataclass
class Data5:
    base: challenge.Data
    feat: dict          # name -> (sessions, names) float32: the scan frame's value at that close
    mood: dict          # name -> (sessions,): where the market's reading stands among its last MOOD sessions


class Line:
    """Least squares on the inputs as they are, with a constant and a small penalty."""

    def fit(self, X, y):
        Z = np.column_stack([np.ones(len(X)), np.asarray(X, np.float64)])
        G = Z.T @ Z / len(Z)
        self.w = np.linalg.solve(G + 1e-6 * np.eye(Z.shape[1]), Z.T @ np.asarray(y, np.float64) / len(Z))
        return self

    def predict(self, X):
        return self.w[0] + np.asarray(X, np.float64) @ self.w[1:]


def learner(kind: str, n: int):
    if kind.startswith("T"):
        return Tables(n, int(kind[1:]))
    if kind == "L":
        return Line()
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=50, max_depth=3, learning_rate=0.1, random_state=0)


# ---------- the data: what was known at each close ----------
def trailing_rank(x: np.ndarray, w: int = MOOD) -> np.ndarray:
    """Where each value stands among the ``w`` values up to and with it (0 to 1). Nothing later is read."""
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        a = x[max(0, i - w + 1): i + 1]
        a = a[np.isfinite(a)]
        if np.isfinite(x[i]) and len(a) >= 60:
            out[i] = ((a < x[i]).sum() + 0.5 * (a == x[i]).sum()) / len(a)
    return out


def moods(bclose: np.ndarray, vclose: np.ndarray) -> dict:
    with np.errstate(all="ignore"):
        lb = np.log(bclose)
        run = lambda k: np.r_[np.full(k, np.nan), lb[k:] - lb[:-k]]                 # noqa: E731
        return {"vix": trailing_rank(np.log(vclose)), "mkt5": trailing_rank(run(5)), "mkt20": trailing_rank(run(20))}


def load(bank: Bank, tickers: list[str], first: str, last: str, log=print) -> Data5:
    """The first run's ``load`` (prices, the tradable flag, W1's range, S1's chance) with the frame's readings kept.
    Every session from the one before ``first`` to ``last``; nothing after ``last`` is kept."""
    model, s1 = scan.load(), shocks.load()
    if model is None or s1 is None:
        raise SystemExit("no fitted models: run python -m brain scan fit and python -m brain shocks fit")
    w1, part = model["w1"], s1["s1"]
    v = bank.view()
    mk = shocks.market(v)
    if mk is None:
        raise SystemExit(f"no {shocks.BENCH} or {shocks.VIX} prices in the bank")
    cal_all = mk[0]
    i1 = int(np.searchsorted(cal_all, last, side="right")) - 1
    i0 = max(int(np.searchsorted(cal_all, first)) - 1, 0)
    cal = cal_all[i0:i1 + 1]
    n, m = len(cal), len(tickers)
    blank = lambda: np.full((n, m), np.nan)                                     # noqa: E731
    B = challenge.Data(dates=cal.astype(str), names=list(tickers), open=blank(), close=blank(), raw_open=blank(),
                       raw_close=blank(), has=np.zeros((n, m), bool), dv=blank(), ok=np.zeros((n, m), bool),
                       chance=blank(), half=blank())
    feat = {k: np.full((n, m), np.nan, np.float32) for k in FRAME}
    mood = {k: a[i0:i1 + 1] for k, a in moods(mk[1], mk[2]).items()}
    del v
    for c in range(0, m, scan.CHUNK):
        b = Bank(bank.root)
        v = b.view()
        mk = shocks.market(v)
        for j, t in enumerate(tickers[c:c + scan.CHUNK], start=c):
            got = scan.ticker_frame(v, t, mk)
            if not got:
                continue
            f = got[1]
            X = np.column_stack([f[k][i0:i1 + 1] for k in scan.FEATS])
            Z = np.column_stack([f[k][i0:i1 + 1] for k in part["feats"]])
            ok = np.isfinite(X).all(1) & np.isfinite(Z).all(1) & f["ok"][i0:i1 + 1].astype(bool)
            if ok.any():
                q = np.expm1(scan.quantiles(w1, X[ok]))
                B.half[ok, j] = (q[:, 3] - q[:, 1]) / 2
                B.chance[ok, j] = challenge.s1_chances(part, Z[ok])
            B.ok[:, j] = ok
            for k in FRAME:
                feat[k][:, j] = f[k][i0:i1 + 1]
            cols = scantrader._frame_cols(shocks._series(v, t), cal)
            p = scantrader._prices(cols, {}, cal)
            B.open[:, j], B.close[:, j], B.has[:, j], B.dv[:, j] = p["open"], p["close"], p["has"], p["dv"]
            B.raw_open[:, j], B.raw_close[:, j] = cols["open"], cols["close"]
        if log:
            log(f"  {min(c + scan.CHUNK, m)}/{m} names loaded")
        del b, v
        gc.collect()
    return Data5(B, feat, mood)


def _cache(last: str) -> Path:
    p = config.home() / "challenge5"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"data-{STUDY_FROM}-{last}.npz"


def cached(bank: Bank, tickers: list[str], last: str, log=print) -> Data5:
    p = _cache(last)
    if p.exists():
        z = np.load(p, allow_pickle=False)
        if list(z["names"]) == list(tickers):
            B = challenge.Data(dates=z["dates"], names=list(z["names"]), **{k: z[k] for k in (
                "open", "close", "raw_open", "raw_close", "has", "dv", "ok", "chance", "half")})
            return Data5(B, {k: z["f_" + k] for k in FRAME}, {k: z["m_" + k] for k in ("vix", "mkt5", "mkt20")})
    D = load(bank, tickers, STUDY_FROM, last, log=log)
    B = D.base
    np.savez(p, dates=B.dates, names=np.array(B.names), open=B.open, close=B.close, raw_open=B.raw_open,
             raw_close=B.raw_close, has=B.has, dv=B.dv, ok=B.ok, chance=B.chance, half=B.half,
             **{"f_" + k: a for k, a in D.feat.items()}, **{"m_" + k: a for k, a in D.mood.items()})
    return D


def inputs(D: Data5) -> np.ndarray:
    """(sessions, names, COLS) in [0, 1]. A stock reading is its rank among that close's tradable names; a mood
    reading is the same for every name. NaN where the name was not tradable or a reading is missing."""
    from scipy.stats import rankdata
    B = D.base
    n, m = B.close.shape
    X = np.full((n, m, len(COLS)), np.nan, np.float32)
    for c, name in enumerate(COLS):
        if name in D.mood:
            X[:, :, c] = D.mood[name][:, None]
            continue
        src = B.half if name == "half" else B.chance if name == "chance" else D.feat[name]
        for i in range(n):
            ok = B.ok[i] & np.isfinite(src[i])
            if ok.any():
                X[i, ok, c] = (rankdata(src[i, ok]) - 0.5) / int(ok.sum())
    X[~B.ok] = np.nan
    return X


def trade_returns(B: challenge.Data) -> np.ndarray:
    """Row i: what a buy at session i+1's open had made by session i+1+H's open, before costs (the trade the
    reading at close i leads to). NaN where either open is missing or the change is beyond the data-error bounds."""
    n, m = B.open.shape
    out = np.full((n, m), np.nan)
    if n > H + 1:
        a, b = B.open[1:n - H], B.open[1 + H:]
        good = B.has[1:n - H] & B.has[1 + H:] & np.isfinite(a) & np.isfinite(b) & (np.nan_to_num(a) > 0) & (np.nan_to_num(b) > 0)
        with np.errstate(all="ignore"):
            r = np.where(good, b / np.where(good, a, 1.0) - 1, np.nan)
        out[:n - H - 1] = np.where((r > challenge.BAD_UP) | (r < challenge.BAD_DOWN), np.nan, r)
    return out


def cut_for(s: int) -> int:
    """The last row a network trading from session ``s`` may learn from: its trade's second open is session s-1's."""
    return s - 2 - H


def fit(kind: str, X: np.ndarray, tr: np.ndarray, target: str, cut: int):
    """A learner fitted on one reading a week, counted back from row ``cut``. Returns (model, rows used)."""
    grid = np.arange(cut, -1, -H)
    Xg, rg = X[grid].reshape(-1, X.shape[2]), tr[grid].ravel()
    use = np.isfinite(Xg).all(1) & np.isfinite(rg)
    y = np.where(rg[use] > 0, 1.0, -1.0) if target == "up" else np.clip(rg[use], -CLIP, CLIP)
    return learner(kind, X.shape[2]).fit(Xg[use], y), int(use.sum())


def read(model, X: np.ndarray, rows) -> dict[int, np.ndarray]:
    """The model's reading of each name at the closes ``rows`` (NaN where a name has no reading)."""
    out = {}
    for r in rows:
        ok = np.isfinite(X[r]).all(1)
        sc = np.full(X.shape[1], np.nan)
        if ok.any():
            sc[ok] = model.predict(X[r][ok])
        out[int(r)] = sc
    return out


# ---------- the trader ----------
def picks(score: np.ndarray, B: challenge.Data, row: int, k: int, floor: float) -> list[int]:
    """The names to hold from one close's row: the ``k`` highest readings above BAR among the menu's names."""
    elig = (B.ok[row] & np.isfinite(score) & (np.nan_to_num(score, nan=-np.inf) > BAR)
            & (np.nan_to_num(B.raw_close[row]) >= challenge.MIN_PRICE) & (np.nan_to_num(B.dv[row]) >= floor))
    order = np.argsort(-np.where(elig, score, -np.inf), kind="mergesort")[:min(k, int(elig.sum()))]
    return [int(i) for i in order]


def simulate(B: challenge.Data, score: dict[int, np.ndarray], k: int, floor: float, s: int, e: int,
             cash: float = CASH, diary: bool = False) -> dict:
    """Sessions ``s`` to ``e``. Every H-th open from ``s`` is a trading morning: its choice reads row d-1 of
    ``score``. Only money in the account is spent; a new name gets a k-th of the account's value at that open."""
    units: dict[int, float] = {}
    last: dict[int, float] = {}
    money, costs = float(cash), 0.0
    nav, log, errors = [], [], []
    floor_hit = False                           # the account's floor: hit at a close, acted on from the next open
    for d in range(s, e + 1):
        o, c = B.open[d], B.close[d]
        live = lambda i: bool(B.has[d, i] and np.isfinite(o[i]) and o[i] > 0)   # noqa: E731
        for i in list(units):
            if B.has[d, i] and challenge._bad(last[i], o[i]):
                units[i] *= last[i] / o[i]
                errors.append((str(B.dates[d]), B.names[i], "open"))
        if (floor_hit and units) or ((d - s) % H == 0 and not floor_hit):
            want = [] if floor_hit else picks(score[d - 1], B, d - 1, k, floor)
            for i in list(units):
                if i not in want and live(i):
                    cs = challenge.cost_side(B.dv[d - 1, i], B.raw_open[d, i])
                    got = units.pop(i) * o[i]
                    money += got * (1 - cs)
                    costs += got * cs
                    if diary:
                        log.append({"date": str(B.dates[d]), "do": "sell", "t": B.names[i], "money": round(got * (1 - cs), 2)})
            slot = (money + sum(u * (float(o[i]) if live(i) else last[i]) for i, u in units.items())) / k
            for i in want:
                if i in units or not live(i):
                    continue
                spend = min(slot, money)
                if spend < DUST:
                    break
                cs = challenge.cost_side(B.dv[d - 1, i], B.raw_open[d, i])
                units[i] = spend * (1 - cs) / o[i]
                last[i] = float(o[i])
                money -= spend
                costs += spend * cs
                if diary:
                    log.append({"date": str(B.dates[d]), "do": "buy", "t": B.names[i], "money": round(spend, 2),
                                "reading": round(float(score[d - 1][i]), 4)})
        value = money
        for i in units:
            if B.has[d, i] and np.isfinite(c[i]) and c[i] > 0:
                px = float(o[i]) if live(i) else last[i]
                if challenge._bad(px, c[i]):
                    units[i] *= px / c[i]
                    errors.append((str(B.dates[d]), B.names[i], "close"))
                last[i] = float(c[i])
            value += units[i] * last[i]
        nav.append(value)
        if diary:
            log.append({"date": str(B.dates[d]), "do": "close", "value": round(value, 2), "cash": round(money, 2),
                        "held": {B.names[i]: round(units[i] * last[i], 2) for i in units}})
        if not floor_hit and value <= cash * (1 - STOP):
            floor_hit = True
            if diary:
                log.append({"date": str(B.dates[d]), "do": "floor", "value": round(value, 2)})
    final = money
    for i, u in units.items():
        cs = challenge.cost_side(B.dv[e, i], B.raw_close[e, i])
        final += u * last[i] * (1 - cs)
        costs += u * last[i] * cs
    return {"final": float(final), "nav": [float(x) for x in nav], "costs": float(costs), "errors": errors, "log": log}


def hold(B: challenge.Data, name: str, s: int, e: int, cash: float = CASH) -> float | None:
    """All the money in one name at session ``s``'s open, sold at session ``e``'s close, with both costs."""
    if name not in B.names:
        return None
    j = B.names.index(name)
    if not (B.has[s, j] and B.has[e, j] and np.isfinite(B.open[s, j]) and B.open[s, j] > 0):
        return None
    c0 = challenge.cost_side(B.dv[s - 1, j], B.raw_open[s, j])
    c1 = challenge.cost_side(B.dv[e, j], B.raw_close[e, j])
    return float(cash * (1 - c0) / B.open[s, j] * B.close[e, j] * (1 - c1))


def months(dates: np.ndarray, first: str = FIRST_MONTH) -> list[tuple[str, int, int]]:
    """(month, its first session, its last session) for every whole month of ``dates`` from ``first`` on."""
    out = []
    ym = np.array([d[:7] for d in dates])
    for mth in sorted(set(ym)):
        idx = np.flatnonzero(ym == mth)
        if mth >= first and cut_for(int(idx[0])) >= H:
            out.append((mth, int(idx[0]), int(idx[-1])))
    return out


def month_run(D: Data5, X: np.ndarray, tr: np.ndarray, s: int, e: int, combos, diary_key: str | None = None) -> dict:
    """Every combination over sessions ``s`` to ``e``: each learner is fitted once on what had closed before ``s``."""
    B = D.base
    rows = [d - 1 for d in range(s, e + 1, H)]
    out, readings = {}, {}
    for c in combos:
        f = (c.kind, c.inputs, c.target)
        if f not in readings:
            Xi = X[:, :, :INPUTS[c.inputs]]
            model, used = fit(c.kind, Xi, tr, c.target, cut_for(s))
            readings[f] = (read(model, Xi, rows), used)
        r = simulate(B, readings[f][0], c.k, MENUS[c.menu], s, e, diary=(c.key == diary_key))
        lo = min(r["nav"]) if r["nav"] else CASH
        out[c.key] = {"final": r["final"], "low": float(min(lo, r["final"])), "costs": r["costs"],
                      "rows": readings[f][1], **({"log": r["log"], "nav": r["nav"], "errors": r["errors"]} if c.key == diary_key else {})}
    return out


# ---------- the study: earlier months only ----------
_G: dict = {}


def _one_month(job):
    mth, s, e = job
    D, X, tr = _G["D"], _G["X"], _G["tr"]
    res = month_run(D, X, tr, s, e, (*CANDIDATES, *CONTROLS))
    return mth, {k: (v["final"], v["low"], v["costs"]) for k, v in res.items()}, hold(D.base, "SPY", s, e)


def study(D: Data5, jobs: int = 1, log=print) -> dict:
    X, tr = inputs(D), trade_returns(D.base)
    ms = months(D.base.dates)
    _G.update(D=D, X=X, tr=tr)
    if jobs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(jobs) as pool:
            got = []
            for g in pool.imap(_one_month, ms):
                got.append(g)
                if log:
                    log(f"  {g[0]} done")
    else:
        got = []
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
    return {"known": str(D.base.dates[-1]), "months": [g[0] for g in got], "spy": [None if g[2] is None else round(g[2], 2) for g in got],
            "rows": rows}


def order(rows: list[dict]) -> list[dict]:
    """The declared order: worst month no lower than $425, then the mean month-end, the median, the key."""
    ok = [r for r in rows if r["worst"] >= CASH * (1 - RISK)]
    return sorted(ok, key=lambda r: (-r["mean"], -r["median"], r["key"]))


def choose(rows: list[dict], family: str = "T") -> str:
    """The key the order gives for a family, or "CASH" when nothing passes the risk limit with a mean above $500."""
    top = order([r for r in rows if r["family"] == family])
    return top[0]["key"] if top and top[0]["mean"] > CASH else "CASH"


def _sign(a: np.ndarray, b: np.ndarray) -> str:
    from scipy.stats import binomtest
    w, l = int((a > b).sum()), int((a < b).sum())
    p = binomtest(w, w + l, 0.5, alternative="greater").pvalue if w + l else 1.0
    return f"ahead in {w} of {w + l} months (sign test p {p:.2f}), mean month-end ${a.mean():.2f} against ${b.mean():.2f}"


def show_study(st: dict, top: int = 12) -> None:
    rows, ms = st["rows"], st["months"]
    by = {r["key"]: r for r in rows}
    print(f"The study: {len(ms)} months, {ms[0]} to {ms[-1]}, $500 at the start of each; each learner fitted on trades "
          f"that had closed before the month. Nothing after {st['known']} was read.")
    net = [r for r in rows if r["family"] == "T"]
    passed = order(net)
    print(f"The network's 108 combinations: {len(passed)} kept their worst month at $425 or more; "
          f"{sum(r['mean'] > CASH for r in net)} had a mean month-end above $500.")
    print(f"{'combination':22} {'mean':>8} {'median':>8} {'worst':>8} {'best':>8} {'months up':>10} {'lowest close':>13} {'costs':>7}")
    for r in passed[:top]:
        print(f"{r['key']:22} {r['mean']:8.2f} {r['median']:8.2f} {r['worst']:8.2f} {r['best']:8.2f} "
              f"{r['up']:>4} of {len(ms):<3} {r['low']:13.2f} {r['costs']:7.2f}")
    picks_ = {f: choose(rows, f) for f in FAMILIES}
    print("By the declared order, each family's choice:")
    for f, k in picks_.items():
        r = by.get(k)
        print(f"  {FAMILIES[f]:36} {k:22}" + ("" if r is None else f" mean ${r['mean']:.2f}, median ${r['median']:.2f}, "
              f"worst ${r['worst']:.2f}, up in {r['up']} of {len(ms)}"))
    spy = np.array([x if x is not None else np.nan for x in st["spy"]], float)
    print(f"SPY held through each month: mean ${np.nanmean(spy):.2f}, median ${np.nanmedian(spy):.2f}, "
          f"worst ${np.nanmin(spy):.2f}, up in {int((spy > CASH).sum())} of {len(ms)}")
    if picks_["T"] != "CASH":
        a = np.array(by[picks_["T"]]["ends"])
        print(f"D1  the network's choice ({picks_['T']}), flattered (the best of 108 on these same months):")
        print(f"    against cash: {_sign(a, np.full(len(a), CASH))}")
        print(f"    against SPY held: {_sign(a, spy)}")
        for f in ("L", "G", "T1"):
            if picks_[f] != "CASH":
                print(f"    against {FAMILIES[f]}'s choice ({picks_[f]}): {_sign(a, np.array(by[picks_[f]]['ends']))}")
        one = by.get("T1-" + picks_["T"].split("-", 1)[1])
        if one:
            print(f"D4  the same combination with no tangling ({one['key']}): {_sign(a, np.array(one['ends']))}")
    else:
        print("D1  the network's choice by the declared order is CASH: no combination passed the risk limit with a mean above $500.")
    print("D2  no choice involved, the middle combination of each grid by mean month-end, and the share of the grid above $500:")
    for f in FAMILIES:
        g = np.array([r["mean"] for r in rows if r["family"] == f])
        print(f"    {FAMILIES[f]:36} ${np.median(g):.2f}   {int((g > CASH).sum())} of {len(g)} above $500   "
              f"(best ${g.max():.2f}, worst ${g.min():.2f})")
    print("Flattered: the lists hold only companies still listed in 2026, and each choice is the best of its grid on "
          "the months it is judged on. Months are few: 22 is not a test of skill.")


# ---------- November ----------
def out_dir() -> Path:
    return challenge.out_dir()


def show_run(res: dict) -> None:
    print(f"The fifth run, {res['first']} to {res['last']} ({res['sessions']} sessions), $500, nothing borrowed.")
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
            print(f"  the floor: the account closed 10% or more under its start; everything is sold at the next open")
    print(f"End: ${res['final']:.2f} from $500 (costs paid ${res['costs']:.2f}; lowest close ${res['low']:.2f}).")
    print("Beside it, the same sessions (not candidates):")
    for name, v in res["beside"].items():
        print(f"  {name:62} " + ("no prices" if v is None else f"${v:.2f}"))
    if res.get("errors"):
        print("Sessions not counted as moves (beyond the data-error bounds): " + "; ".join(f"{t} {d} ({w})" for d, t, w in res["errors"]))
    print("One month is one draw: it says nothing about skill. Paper only; never an edge.")


def run(D: Data5, key: str, st: dict) -> dict:
    B = D.base
    X, tr = inputs(D), trade_returns(B)
    s = int(np.searchsorted(B.dates, START))
    e = len(B.dates) - 1
    picks_ = {f: choose(st["rows"], f) for f in ("T1", "L", "G")}
    same = "T1-" + key.split("-", 1)[1] if key != "CASH" else None
    keys = [k for k in dict.fromkeys([key, same, *picks_.values()]) if k and k != "CASH"]
    got = month_run(D, X, tr, s, e, [BY_KEY[k] for k in keys], diary_key=key if key != "CASH" else None)
    beside = {"cash": CASH, "SPY held": hold(B, "SPY", s, e), "the bitcoin fund (IBIT) held": hold(B, "IBIT", s, e)}
    if same:
        beside[f"the declared combination with no tangling ({same})"] = got[same]["final"]
    for f, k in picks_.items():
        beside[f"{FAMILIES[f]}'s choice by the same order ({k})"] = CASH if k == "CASH" else got[k]["final"]
    r1 = challenge.simulate(B, challenge.DECLARED, s, e, cash=CASH, target=float("inf"))
    beside["the first run's rule (S1h: the one likeliest 20%+ day)"] = r1["final"]
    res = {"first": str(B.dates[s]), "last": str(B.dates[e]), "sessions": e - s + 1, "key": key, "beside": beside,
           "learned_to": str(B.dates[cut_for(s) + 1 + H]), "w1_sha": scan.model_sha(), "s1_sha": shocks.model_sha()}
    if key == "CASH":
        return {**res, "final": CASH, "costs": 0.0, "low": CASH, "log": [], "errors": []}
    g = got[key]
    c = BY_KEY[key]
    return {**res, "label": c.label, "rows": g["rows"], "numbers": Tables(INPUTS[c.inputs], int(c.kind[1:])).numbers,
            "final": g["final"], "costs": g["costs"], "low": g["low"], "log": g["log"], "nav": g["nav"], "errors": g["errors"]}


def after(D: Data5) -> dict:
    """After the fact: every combination over November. Hindsight; none of it was a choice."""
    B = D.base
    X, tr = inputs(D), trade_returns(B)
    s = int(np.searchsorted(B.dates, START))
    got = month_run(D, X, tr, s, len(B.dates) - 1, (*CANDIDATES, *CONTROLS))
    return {"rows": [{"key": k, "family": BY_KEY[k].family, "final": v["final"], "low": v["low"]} for k, v in got.items()]}


def show_after(af: dict, key: str | None) -> None:
    print("After the fact (hindsight, not a choice): every combination over November, $500 at the start.")
    for f in FAMILIES:
        g = np.array([r["final"] for r in af["rows"] if r["family"] == f])
        print(f"  {FAMILIES[f]:36} {len(g):3} combinations: ended ${g.min():.2f} to ${g.max():.2f}, the middle one "
              f"${np.median(g):.2f}; {int((g > CASH).sum())} above $500")
    net = sorted((r for r in af["rows"] if r["family"] == "T"), key=lambda r: -r["final"])
    if key and key != "CASH":
        print(f"  the declared one ({key}) stood {1 + [r['key'] for r in net].index(key)} of {len(net)} among the network's.")
    print("  the network's best and worst, with hindsight: " + ", ".join(f"{r['key']} ${r['final']:.2f}" for r in (net[0], net[-1])))


def tickers() -> list[str]:
    out = scan.scan_tickers()
    have = set(out)
    return out + [t for t in FUNDS if t not in have]


def cmd(a) -> int:
    bank = Bank()
    od = out_dir()
    if a.what == "prices":
        from brain.sources import prices
        for t in FUNDS:
            bank.add_many(prices.ingest(t, ttl=3600))
            print(f"  {t}")
        return 0
    if a.what == "study":
        D = cached(bank, tickers(), KNOWN)
        assert str(D.base.dates[-1]) <= KNOWN
        st = study(D, jobs=a.jobs)
        (od / "study5-2026-11.json").write_text(json.dumps(st, indent=1))
        show_study(st)
        return 0
    sp, rp = od / "study5-2026-11.json", od / "run5-2026-11.json"
    if a.what == "run":
        if DECLARED is None:
            raise SystemExit("nothing declared: read the study, set challenge5.DECLARED, commit, then run")
        if rp.exists() and not a.again:
            raise SystemExit(f"already run once: {rp} (python -m brain challenge5 show)")
        D = cached(bank, tickers(), END)
        res = run(D, DECLARED, json.loads(sp.read_text()))
        rp.write_text(json.dumps(res, indent=1))
        show_run(res)
        return 0
    if a.what == "after":
        if not rp.exists():
            raise SystemExit("not run yet: the after-the-fact table is read only once the declared run is saved")
        ap = od / "after5-2026-11.json"
        if not ap.exists():
            ap.write_text(json.dumps(after(cached(bank, tickers(), END)), indent=1))
        show_after(json.loads(ap.read_text()), json.loads(rp.read_text())["key"])
        return 0
    if sp.exists():
        show_study(json.loads(sp.read_text()))
    if rp.exists():
        show_run(json.loads(rp.read_text()))
    elif not sp.exists():
        raise SystemExit("nothing yet: python -m brain challenge5 study")
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("challenge5", help="the fifth run: the lightly tangled network as a trader, $500, November 2026, "
                                          "nothing borrowed (docs/CHALLENGE.md)")
    p.add_argument("what", choices=("prices", "study", "run", "show", "after"))
    p.add_argument("--jobs", type=int, default=1, help="study: months run side by side")
    p.add_argument("--again", action="store_true", help="run again over a saved run (say why in the write-up)")
    p.set_defaults(fn=cmd)
