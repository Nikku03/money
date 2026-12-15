"""The ninth run: short trades. Two or three sessions a trade, about two trades a week, small and mid caps.

Asked for on 2026-12-15, after the eighth run: "Ok now we beed to trade like for short times like 2-3 days per
trade. And pick only the best we think are and will give largest results. So we will trade in small cap or mid cap.
You can do options or stocks. But maximising the peofits and with tolerable risk. So dont go placing 10 trades on
first day and nothing for whole month. Target quality but also quantity like 2 trades/week but good trades with
good profits expectations".

  the menu           small caps: ``universe/us_small.json`` (SEC ranks 1501-3000, 510 companies). Mid caps: the
                     research universe (``universe/us_broad.json``, SEC ranks 1-1500 in order of market value)
                     after its first 300 names, which are the large caps: 430 companies (11 more stand in
                     both lists and count as small). 940 stocks, none chosen by taste. Both lists are of
                     October 2026 and hold only companies listed since 2010.
  a stock can be bought at a close when the scan could read it, its price is $2 or more, it traded $2 million a
                     day over the last 20 sessions, and its usual day (the spread of its daily moves over 60
                     sessions, measured up to three sessions back so that the move being judged is not in its
                     own yardstick) is half a percent or more.
  the trader         $500 at each month's start, nothing borrowed, only buying. After every close it may place ONE
                     order for the next open, and only while fewer than two trades would be open: so the trades
                     are spread through the month. A trade is sold at the open two or three sessions after it
                     was bought (the candidate says which), or earlier at its stop: two usual days under the
                     entry price (filled half a percent below the stop, never below the day's low; at the open
                     if the stock opens under it). A stock stopped out is not bought again for five sessions.
                     Size: at most half the account in one trade (H), or the amount at which a stop costs 2% of
                     the account, capped at half (R). No floor that ends the month: when a close is 10% under
                     the month's start, new trades are half size until a close is back within 5%. The first
                     run's costs by dollar volume. What is still held at the month's last close is sold there.
  the setups         seven ways to say "the best" at a close, each a score, the highest first:
                       FALL   the largest fall over three sessions, in the stock's own usual moves (a bounce)
                       CALM   the same, when no single session of the three was news-sized (three usual days)
                       DROP   the largest one-session fall of three usual days or more on twice its usual
                              volume (the day after bad news)
                       RISE   the largest rise over three sessions, in its own usual moves (it keeps going)
                       JUMP   the largest one-session rise of three usual days or more on twice its usual
                              volume (the day after good news)
                       HIGH   the strongest session that closed at a 60-session high
                       LEARN  boosted trees on the fifth run's thirteen readings, fitted before each month on
                              every second close since 2021-07 to say how much such a trade made
                     FALL and CALM are the everyday short-term pullback, the one short-horizon pattern that has
                     shown in this repo (item 16: +0.037, small); RISE is its mirror; the news setups were
                     tested as drift and as fade and FAILED (E1, E2, S2a, S2b).
  the bar            quality: an order is placed only when the setup's best stock clears a bar, and the bar is
                     the level that the best stock cleared at 2 of every 5 closes over the 250 closes before the
                     month began. So about two trades a week, by construction, and never a trade for its own sake.
  the candidates     28: seven setups x a two- or three-session hold x size H or R.
  the order of choice, fixed before the study
                     out if its worst study month ended under $425 (the risk that was called tolerable before);
                     out if it placed fewer than 1.5 trades a week on average, or fewer than 4 in some month (the
                     person asked for about two a week, through the month); then the highest mean month-end
                     (ties: the higher median, then the key); CASH if that mean is not above $500.
  beside it          not candidates: cash; SPY and the small-cap fund (IWM) held; the menu held in equal parts;
                     and the same trader on the same days buying a blind draw from the menu instead of the pick
                     (twenty seeds): what the choosing itself was worth.

Readings fixed before the study was run (2026-12-15):
  N1  cadence: trades a week, the fewest in a month, the share of weeks with a trade.
  N2  the trades: how many made money after costs, the mean and the middle trade, the mean win and the mean loss,
      the share stopped, the worst one; the mean trade against the menu's average trade over the same sessions
      (before costs, no stop); and where the pick stood among all the menu's stocks in the trade that followed
      (0% is the best of the day, 50% the middle).
  N3  does a higher score mean a better trade: at each close, the rank agreement between a setup's score and the
      trade that followed, over the stocks that had the setup; the mean over closes, the closes above zero, a
      sign test.
  N4  dollars: month-ends from $500 (mean, middle, worst, best, months above $500), against the blind draws on
      the same days (months ahead, a sign test) and against the menu held.
  N5  risk: the worst month, the worst single trade (a gap through the stop), the lowest close of a month.
  N6  November: the run beside cash, the funds, the menu held and the blind draws.

Options are left out. The bank holds no past option prices, and the data service's option history is a paid plan
(asked twice, refused twice). The fourth run could estimate index options from published volatility indexes;
single small and mid caps have none, and their options are thin and wide. A rule that cannot be studied blind
cannot be chosen blind.

What the agent knew when it drew this up: all eight earlier runs. November 2026 fell (SPY held ended at $482.05
from $500, IWM at $485.24); small caps fell hardest in its first three weeks (the fifth, sixth and seventh runs
hit their floors on November 5, 9 and 19); the first run's rule (the stock likeliest to move 20% in a day) made
money that month, which is why no setup here is built on S1's list: that would be choosing with hindsight. It
knows a handful of November's small-cap trades from the sixth and seventh runs' diaries. The seven setups are the
textbook short-term ones and were written down before any of them was looked at on any date; which of them and
which hold and size is decided by the order above on months before November only. The honest expectation: no
short-horizon direction has passed a test in this repo, costs on small stocks are real, and the best of 28 on
34 months is mostly the luckiest. A long-only trader in a falling month starts behind cash. The lists are of
2026 (survivors), which flatters. One month is one draw. Paper only: nothing here places an order.

Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1:
  python -m brain challenge6 data [--run]; python -m brain challenge8 data [--run]    the readings it starts from
  python -m brain challenge9 data          daily bars to 2026-10-30 (--run: to 2026-11-30)
  python -m brain challenge9 study         months to 2026-10 only; N1-N5; reads nothing after 2026-10-30
  python -m brain challenge9 run           November, once, with DECLARED
  python -m brain challenge9 show | after | trades
"""
from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from brain import challenge, config, scan, scantrader, shocks
from brain import challenge5 as c5
from brain import challenge6 as c6
from brain import challenge8 as c8
from brain.bank import Bank

START, END, KNOWN, LEARN_FROM = c6.START, c6.END, c6.KNOWN, c6.LEARN_FROM
FIRST_MONTH = "2024-01"
CASH = c5.CASH
MID_AFTER = 300              # the research list's first 300 names are the large caps
FUNDS = ("SPY", "IWM")
MIN_PRICE, MIN_DV, MIN_U = 2.0, 2e6, 0.005
LOOK, NEED, LAG = 60, 40, 3  # the sessions behind a usual day, a usual volume and a high; how far back they end
NEWS, SURGE = 3.0, 2.0       # a news-sized session: this many usual days, on this many times the usual volume
HOLDS = (2, 3)               # sessions a trade is held
SIZES = ("H", "R")
MAX_OPEN = 2
PART = 0.5                   # at most this share of the account in one trade
RISK = 0.02                  # R: a stop costs this share of the account
STOP_DAYS = 2.0              # the stop: this many usual days under the entry
STOP_SLIP = scantrader.STOP_SLIP
COOL = 5                     # sessions a stock stopped out is not bought again
BRAKE = 0.10                 # a close this far under the month's start halves new trades until half of it is back
CLEAR, BAR_LOOK = 0.4, 250   # the bar: cleared by the best stock at this share of the closes before the month
CLIP = 0.30                  # LEARN: a trade's return is cut at +-30%
EVERY = 2                    # LEARN: every second close
TOLERANCE, MIN_WEEK, MIN_MONTH = 0.15, 1.5, 4
SEEDS = tuple(range(20))
DUST = c5.DUST
SETUPS = {"FALL": "the largest three-session fall in its own usual moves",
          "CALM": "the same, with no news-sized session among the three",
          "DROP": "the largest news-sized one-session fall on heavy volume",
          "RISE": "the largest three-session rise in its own usual moves",
          "JUMP": "the largest news-sized one-session rise on heavy volume",
          "HIGH": "the strongest session that closed at a 60-session high",
          "LEARN": "boosted trees on the thirteen readings"}
SIZE_NAMES = {"H": "half the account a trade", "R": "a stop costs 2% of the account"}


@dataclass(frozen=True)
class Cand:
    setup: str
    h: int
    size: str

    @property
    def key(self) -> str:
        return f"{self.setup}-{self.h}{self.size}"

    @property
    def text(self) -> str:
        return f"{SETUPS[self.setup]}; held {self.h} sessions; {SIZE_NAMES[self.size]}"


CANDIDATES = tuple(Cand(a, h, z) for a in SETUPS for h in HOLDS for z in SIZES)
BY_KEY = {c.key: c for c in CANDIDATES}
# Set after the study (research/challenge/study9-2026-11.json), before November is run: by the declared order, CASH.
# Every candidate was out: each had a study month with fewer than 4 trades (most also ended a study month under
# $500 on average; three had a mean above it, LEARN-3H $502.74, LEARN-3R $500.64 and JUMP-2H $500.40, and each of
# those fails a declared bar too). A flaw of the design, found in the counts: the bar was set on the 250 closes
# before a month, and the largest moves bunch in results seasons, so February, May, August and November cleared it
# on most days and December, June and September hardly ever. The declared rules above stand as written and their
# answer is cash; brain/challenge9b.py declares the same run with the pacing repaired, as a new id.
DECLARED: str | None = "CASH"


# ---------- the menu and the data ----------
def menu_lists() -> dict[str, list[str]]:
    from brain import universe
    small = list(json.loads((config.ROOT / "universe" / "us_small.json").read_text())["tickers"])
    mid = list(json.loads(universe.BROAD.read_text())["tickers"])[MID_AFTER:]
    return {"small": small, "mid": [t for t in mid if t not in set(small)]}


@dataclass
class Data9:
    d5: c5.Data5            # base.ok: the scan could read it and it is on the menu
    high: np.ndarray        # total-return high and low of each session
    low: np.ndarray
    vol: np.ndarray         # shares traded
    menu: np.ndarray        # (names,) bool
    kind: list[str]         # "small", "mid" or "fund"

    @property
    def base(self) -> challenge.Data:
        return self.d5.base


def load(bank: Bank, last: str, log=print) -> Data9:
    """Daily bars from the bank for the menu and the two funds; the scan's flag, its two readings and the frame from
    the sixth and eighth runs' saved readings to the same ``last``. Nothing after ``last`` is kept."""
    p6, p8 = c6._cache(last), c8._cache(last)
    if not p6.exists() or not p8.exists():
        raise SystemExit(f"no readings to {last}: python -m brain challenge6 data and python -m brain challenge8 data"
                         + (" (both with --run)" if last == END else ""))
    z6, z8 = np.load(p6, allow_pickle=False), np.load(p8, allow_pickle=False)
    cal = z6["dates"]
    assert (cal == z8["dates"]).all() and str(cal[-1]) <= last
    lists = menu_lists()
    names = [*lists["small"], *lists["mid"], *FUNDS]
    kind = ["small"] * len(lists["small"]) + ["mid"] * len(lists["mid"]) + ["fund"] * len(FUNDS)
    at6, at8 = {t: j for j, t in enumerate(z6["names"])}, {t: j for j, t in enumerate(z8["names"])}
    src = [(z6, at6[t]) if t in at6 else (z8, at8[t]) for t in names]

    def take(k):
        return np.column_stack([z[k][:, j] for z, j in src])
    n, m = len(cal), len(names)
    menu = np.array([k_ != "fund" for k_ in kind])
    blank = lambda: np.full((n, m), np.nan)                                     # noqa: E731
    B = challenge.Data(dates=cal.astype(str), names=names, open=blank(), close=blank(), raw_open=blank(),
                       raw_close=blank(), has=np.zeros((n, m), bool), dv=blank(), ok=take("ok").astype(bool) & menu[None, :],
                       chance=take("chance"), half=take("half"))
    feat = {k: take("f_" + k).astype(np.float32) for k in c5.FRAME}
    mood = {k: z6["m_" + k] for k in ("vix", "mkt5", "mkt20")}
    high, low, vol = blank(), blank(), blank()
    for c in range(0, m, scan.CHUNK):
        b = Bank(bank.root)
        v = b.view()
        for j, t in enumerate(names[c:c + scan.CHUNK], start=c):
            df = shocks._series(v, t)
            if df is None:
                continue
            cols = scantrader._frame_cols(df, cal)
            p = scantrader._prices(cols, {}, cal)
            with np.errstate(all="ignore"):
                fac = np.where(p["has"], cols["adjclose"] / cols["close"], np.nan)
            B.open[:, j], B.close[:, j], B.has[:, j], B.dv[:, j] = p["open"], p["close"], p["has"], p["dv"]
            B.raw_open[:, j], B.raw_close[:, j] = cols["open"], cols["close"]
            high[:, j], low[:, j], vol[:, j] = cols["high"] * fac, cols["low"] * fac, cols["volume"]
        if log:
            log(f"  {min(c + scan.CHUNK, m)}/{m} names loaded")
        del b, v
        gc.collect()
    return Data9(c5.Data5(B, feat, mood), high, low, vol, menu, kind)


def _cache(last: str) -> Path:
    p = config.home() / "challenge9"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"data-{LEARN_FROM}-{last}.npz"


_BASE = ("open", "close", "raw_open", "raw_close", "has", "dv", "ok", "chance", "half")


def cached(bank: Bank, last: str, log=print, build: bool = True) -> Data9:
    p = _cache(last)
    if p.exists():
        z = np.load(p, allow_pickle=False)
        B = challenge.Data(dates=z["dates"], names=list(z["names"]), **{k: z[k] for k in _BASE})
        return Data9(c5.Data5(B, {k: z["f_" + k] for k in c5.FRAME}, {k: z["m_" + k] for k in ("vix", "mkt5", "mkt20")}),
                     z["high"], z["low"], z["vol"], z["menu"], list(z["kind"]))
    if not build:
        raise SystemExit(f"no bars to {last}: python -m brain challenge9 data" + (" --run" if last == END else ""))
    D = load(bank, last, log=log)
    B = D.base
    np.savez(p, dates=B.dates, names=np.array(B.names), high=D.high, low=D.low, vol=D.vol, menu=D.menu,
             kind=np.array(D.kind), **{k: getattr(B, k) for k in _BASE},
             **{"f_" + k: a for k, a in D.d5.feat.items()}, **{"m_" + k: a for k, a in D.d5.mood.items()})
    return D


# ---------- what is known at each close ----------
def _roll(a: np.ndarray, fn: str, lag: int) -> np.ndarray:
    """A statistic of the LOOK rows that end ``lag`` rows back. Nothing later than the row itself is read."""
    import pandas as pd
    r = getattr(pd.DataFrame(a).rolling(LOOK, min_periods=NEED), fn)().to_numpy()
    out = np.full(a.shape, np.nan)
    out[lag:] = r[:len(a) - lag]
    return out


def _back(a: np.ndarray, k: int) -> np.ndarray:
    out = np.full(a.shape, np.nan)
    out[k:] = a[:len(a) - k]
    return out


@dataclass
class Frame9:
    tradable: np.ndarray    # (sessions, names) bool
    u: np.ndarray           # the usual day
    score: dict             # setup -> (sessions, names): higher is better; NaN where the stock has no such setup


def frame(D: Data9) -> Frame9:
    B = D.base
    c = np.where(B.has & (np.nan_to_num(B.close) > 0), B.close, np.nan)
    with np.errstate(all="ignore"):
        ret = c / _back(c, 1) - 1
        ret[(ret > challenge.BAD_UP) | (ret < challenge.BAD_DOWN)] = np.nan
        ret3 = c / _back(c, 3) - 1
        ret3[(ret3 > challenge.BAD_UP) | (ret3 < challenge.BAD_DOWN)] = np.nan
        u = _roll(ret, "std", LAG)
        u = np.where(np.nan_to_num(u) > 0, u, np.nan)
        z1, z3 = ret / u, ret3 / (u * np.sqrt(3.0))
        v = np.where(B.has & (np.nan_to_num(D.vol) > 0), D.vol, np.nan)
        vs = v / _roll(v, "median", 1)
        top = _roll(c, "max", 1)
        news = [np.abs(_back(z1, k)) for k in range(3)]
        calm = np.isfinite(news[0]) & np.isfinite(news[1]) & np.isfinite(news[2]) & (np.maximum.reduce(news) < NEWS)
        tradable = (B.ok & D.menu[None, :] & B.has & (np.nan_to_num(B.raw_close) >= MIN_PRICE)
                    & (np.nan_to_num(B.dv) >= MIN_DV) & (np.nan_to_num(u) >= MIN_U))
        heavy = np.nan_to_num(vs) >= SURGE
        score = {"FALL": np.where(z3 < 0, -z3, np.nan),
                 "CALM": np.where((z3 < 0) & calm, -z3, np.nan),
                 "DROP": np.where((z1 <= -NEWS) & heavy, -z1, np.nan),
                 "RISE": np.where(z3 > 0, z3, np.nan),
                 "JUMP": np.where((z1 >= NEWS) & heavy, z1, np.nan),
                 "HIGH": np.where((c > top) & (z1 > 0), z1, np.nan)}
    return Frame9(tradable, u, {k: np.where(tradable, a, np.nan) for k, a in score.items()})


def trade_returns(B: challenge.Data, h: int) -> np.ndarray:
    """Row r: what a buy at session r+1's open had made by session r+1+h's open, before costs and with no stop
    (the trade a choice at close r leads to). NaN where an open is missing or the change is a data error."""
    n, m = B.open.shape
    out = np.full((n, m), np.nan)
    if n > h + 1:
        a, b = B.open[1:n - h], B.open[1 + h:]
        good = B.has[1:n - h] & B.has[1 + h:] & (np.nan_to_num(a) > 0) & (np.nan_to_num(b) > 0)
        with np.errstate(all="ignore"):
            r = np.where(good, b / np.where(good, a, 1.0) - 1, np.nan)
        out[:n - h - 1] = np.where((r > challenge.BAD_UP) | (r < challenge.BAD_DOWN), np.nan, r)
    return out


def inputs(D: Data9) -> np.ndarray:
    return c5.inputs(D.d5)


def cut_for(s: int, h: int) -> int:
    """The last close LEARN may learn from when it trades from session ``s``: its trade's second open is s-1's."""
    return s - 2 - h


def learn(D: Data9, F: Frame9, X: np.ndarray, tr: np.ndarray, h: int, s: int, e: int) -> np.ndarray:
    """LEARN's score for the closes from BAR_LOOK before session ``s`` to ``e``: trees fitted on closes up to
    ``cut_for``. The rows before ``s`` are its own learning closes, read only to set its bar."""
    out = np.full(tr.shape, np.nan)
    cut = cut_for(s, h)
    rows = np.arange(cut % EVERY, cut + 1, EVERY)
    ok = F.tradable[rows] & np.isfinite(X[rows]).all(2) & np.isfinite(tr[rows])
    if ok.sum() < 5000:
        return out
    model = c5.learner("G", X.shape[2]).fit(X[rows][ok], np.clip(tr[rows][ok], -CLIP, CLIP))
    for r in range(max(0, s - 1 - BAR_LOOK), e + 1):
        good = F.tradable[r] & np.isfinite(X[r]).all(1)
        if good.any():
            out[r, good] = model.predict(X[r][good])
    return out


def best_of(score: np.ndarray, r: int) -> float:
    a = score[r]
    return float(np.nanmax(a)) if np.isfinite(a).any() else -np.inf


def bar_for(score: np.ndarray, s: int) -> float:
    """The level the setup's best stock cleared at CLEAR of the BAR_LOOK closes before the month's last known
    close. Session ``s`` is the month's first; its first choice is made at close s-1."""
    rows = range(max(0, s - 1 - BAR_LOOK), s - 1)
    best = np.array([best_of(score, r) for r in rows])
    if len(best) < 100:
        return np.inf
    return float(np.quantile(best, 1 - CLEAR, method="higher"))


# ---------- the trader ----------
def simulate(D: Data9, F: Frame9, score: np.ndarray, bar: float, h: int, size: str, s: int, e: int,
             cash: float = CASH, diary: bool = False, rng=None, bars: np.ndarray | None = None,
             cap: tuple[int, int] | None = None) -> dict:
    """Sessions ``s`` to ``e``. Each evening reads its own close's row only. ``rng``: the blind draw (on a day the
    setup's best clears the bar, a random stock of the menu is bought instead). ``bars``: a bar for each close, in
    place of the month's one bar. ``cap``: (orders, sessions): no more than so many buys in any so many sessions."""
    B = D.base
    pos: list[dict] = []
    bought: list[int] = []
    money, costs = float(cash), 0.0
    nav, trades, log, errors = [], [], [], []
    cool: dict[int, int] = {}
    brake = False

    def raw(d, i, px):
        k = B.raw_close[d, i] / B.close[d, i] if B.has[d, i] and B.close[d, i] > 0 else np.nan
        return px * k if np.isfinite(k) else np.nan

    def sell(p, d, px, how):
        nonlocal money, costs
        i = p["i"]
        cs = challenge.cost_side(B.dv[d - 1, i], raw(d, i, px))
        got = p["units"] * px
        money += got * (1 - cs)
        costs += got * cs
        pos.remove(p)
        t = {"in": p["in"], "out": str(B.dates[d]), "t": B.names[i], "spend": p["spend"], "got": got * (1 - cs),
             "ret": got * (1 - cs) / p["spend"] - 1, "how": how, "score": p["score"], "row": p["row"], "kind": D.kind[i]}
        trades.append(t)
        if diary:
            log.append({"date": str(B.dates[d]), "do": "sell", "t": B.names[i], "money": round(t["got"], 2),
                        "how": how, "ret": round(t["ret"], 4)})

    def decide(r, value):
        """The order for session r+1's open, from close r's row."""
        staying = [p for p in pos if p["out"] > r + 1]
        if len(staying) >= MAX_OPEN:
            return None
        if cap is not None and sum(d_ > r + 1 - cap[1] for d_ in bought) >= cap[0]:
            return None
        free = F.tradable[r].copy()
        for p in pos:
            free[p["i"]] = False
        for i, until in cool.items():
            if until > r:
                free[i] = False
        a = np.where(free, score[r], np.nan)
        if not np.isfinite(a).any():
            return None
        j = int(np.nanargmax(a))
        sc = float(a[j])
        if sc < (bar if bars is None else bars[r]):
            return None
        if rng is not None:
            pool = np.flatnonzero(free)
            j = int(pool[rng.integers(len(pool))])
        part = PART if size == "H" else min(PART, RISK / (STOP_DAYS * float(F.u[r, j])))
        return {"i": j, "part": part / 2 if brake else part, "score": sc, "u": float(F.u[r, j]), "value": value}

    pending = decide(s - 1, money)
    for d in range(s, e + 1):
        o, c = B.open[d], B.close[d]
        live = lambda i: bool(B.has[d, i] and np.isfinite(o[i]) and o[i] > 0)   # noqa: E731
        for p in list(pos):                                 # the open: a data error, the time exit, a gap through
            i = p["i"]
            if not live(i):
                continue
            if challenge._bad(p["last"], o[i]):
                k = p["last"] / o[i]
                p["units"] *= k
                p["stop"] /= k
                errors.append((str(B.dates[d]), B.names[i], "open"))
            if d >= p["out"]:
                sell(p, d, float(o[i]), "time")
            elif o[i] <= p["stop"]:
                sell(p, d, float(o[i]), "stop at the open")
                cool[i] = d + COOL
        if pending is not None:                             # the open: the order placed after the last close
            i = pending["i"]
            spend = min(pending["part"] * pending["value"], money)
            if live(i) and not challenge._bad(B.close[d - 1, i], o[i]) and spend >= DUST:
                cs = challenge.cost_side(B.dv[d - 1, i], B.raw_open[d, i])
                pos.append({"i": i, "units": spend * (1 - cs) / o[i], "spend": spend, "last": float(o[i]),
                            "stop": float(o[i]) * (1 - STOP_DAYS * pending["u"]), "out": d + h, "in": str(B.dates[d]),
                            "score": pending["score"], "row": d - 1})
                money -= spend
                costs += spend * cs
                bought.append(d)
                if diary:
                    log.append({"date": str(B.dates[d]), "do": "buy", "t": B.names[i], "money": round(spend, 2),
                                "score": round(pending["score"], 2), "stop": round(-STOP_DAYS * pending["u"], 4),
                                "kind": D.kind[i]})
            elif diary:
                log.append({"date": str(B.dates[d]), "do": "no fill", "t": B.names[i]})
        for p in list(pos):                                 # the session: the standing stops
            i = p["i"]
            if not live(i):
                continue
            lo = D.low[d, i]
            lo = float(min(x for x in (lo, o[i], c[i]) if np.isfinite(x) and x > 0))
            if lo <= p["stop"]:
                sell(p, d, max(p["stop"] * (1 - STOP_SLIP), lo), "stop")
                cool[i] = d + COOL
        value = money
        for p in pos:                                       # the close
            i = p["i"]
            if B.has[d, i] and np.isfinite(c[i]) and c[i] > 0:
                if challenge._bad(p["last"] if not live(i) else float(o[i]), c[i]):
                    k = (float(o[i]) if live(i) else p["last"]) / c[i]
                    p["units"] *= k
                    p["stop"] /= k
                    errors.append((str(B.dates[d]), B.names[i], "close"))
                p["last"] = float(c[i])
            value += p["units"] * p["last"]
        nav.append(value)
        if value <= cash * (1 - BRAKE):
            brake = True
        elif value >= cash * (1 - BRAKE / 2):
            brake = False
        if diary:
            log.append({"date": str(B.dates[d]), "do": "close", "value": round(value, 2), "cash": round(money, 2),
                        "held": {B.names[p["i"]]: round(p["units"] * p["last"], 2) for p in pos}, "brake": brake})
        pending = decide(d, value) if d < e else None
        if diary and pending is not None:
            log.append({"date": str(B.dates[d]), "do": "order", "t": B.names[pending["i"]], "score": round(pending["score"], 2)})
    for p in list(pos):                                     # the month's last close
        i = p["i"]
        cs = challenge.cost_side(B.dv[e, i], B.raw_close[e, i])
        got = p["units"] * p["last"]
        money += got * (1 - cs)
        costs += got * cs
        trades.append({"in": p["in"], "out": str(B.dates[e]), "t": B.names[i], "spend": p["spend"], "got": got * (1 - cs),
                       "ret": got * (1 - cs) / p["spend"] - 1, "how": "month end", "score": p["score"], "row": p["row"],
                       "kind": D.kind[i]})
    return {"final": float(money), "nav": [float(x) for x in nav], "costs": float(costs), "trades": trades,
            "errors": errors, "log": log}


def hold_all(B: challenge.Data, cols: np.ndarray, s: int, e: int, cash: float = CASH) -> float:
    return c6.hold_all(B, cols, s, e, cash=cash)


def months(dates: np.ndarray, first: str = FIRST_MONTH) -> list[tuple[str, int, int]]:
    out = []
    ym = np.array([d[:7] for d in dates])
    for mth in sorted(set(ym)):
        idx = np.flatnonzero(ym == mth)
        if mth >= first and idx[0] > BAR_LOOK + LOOK + LAG:
            out.append((mth, int(idx[0]), int(idx[-1])))
    return out


def _weeks(dates, s: int, e: int) -> list[tuple]:
    import datetime as dt
    return [dt.date.fromisoformat(str(dates[d])).isocalendar()[:2] for d in range(s, e + 1)]


def bars_rolling(score: np.ndarray, look: int, clear: float) -> np.ndarray:
    """For each close, the level the setup's best stock cleared at ``clear`` of the ``look`` closes before it."""
    best = np.where(np.isfinite(score).any(1), np.nanmax(np.where(np.isfinite(score), score, -np.inf), 1), -np.inf)
    out = np.full(len(best), np.inf)
    for r in range(look, len(best)):
        out[r] = np.quantile(best[r - look:r], 1 - clear, method="higher")
    return out


def pacing(sc: np.ndarray, s: int, pace: dict | None) -> dict:
    """The trader's bar and cap: the month's one bar (the first declaration), or ``pace``'s bar for each close."""
    if pace is None:
        return {"bar": bar_for(sc, s)}
    return {"bar": np.nan, "bars": bars_rolling(sc, pace["look"], pace["clear"]), "cap": tuple(pace["cap"])}


def month_run(D: Data9, F: Frame9, X: np.ndarray, trs: dict, s: int, e: int, cands=CANDIDATES, seeds=SEEDS,
              diary_key: str | None = None, stats: bool = True, pace: dict | None = None) -> dict:
    """Every candidate over sessions ``s`` to ``e``; with ``stats`` the readings N1-N3 for the month."""
    B = D.base
    scores = dict(F.score)
    out, n3 = {}, {}
    wk = _weeks(B.dates, s, e)
    for cd in cands:
        tr = trs[cd.h]
        if cd.setup == "LEARN":
            name = f"LEARN{cd.h}"
            if name not in scores:
                scores[name] = learn(D, F, X, tr, cd.h, s, e)
            sc = scores[name]
        else:
            sc = scores[cd.setup]
        pc = pacing(sc, s, pace)
        bar = pc.pop("bar")
        got = simulate(D, F, sc, bar, cd.h, cd.size, s, e, diary=cd.key == diary_key, **pc)
        ts = got["trades"]
        row = {"final": got["final"], "low": float(min(got["nav"])), "costs": got["costs"], "bar": bar,
               "n": len(ts), "weeks": len({wk[int(np.searchsorted(B.dates, t["in"])) - s] for t in ts}),
               "of_weeks": len(set(wk)), "errors": len(got["errors"])}
        if cd.key == diary_key:
            row.update(log=got["log"], nav=got["nav"], trades=ts)
        if stats:
            tl = []
            for t in ts:
                r, i = t["row"], B.names.index(t["t"])
                pool = F.tradable[r] & np.isfinite(tr[r])
                mine = tr[r, i]
                tl.append({"ret": t["ret"], "how": t["how"], "kind": t["kind"],
                           "menu": float(tr[r][pool].mean()) if pool.any() else None,
                           "plain": None if not np.isfinite(mine) else float(mine),
                           "place": None if not (pool.any() and np.isfinite(mine)) else float((tr[r][pool] > mine).mean())})
            row["tl"] = tl
            row["blind"] = [simulate(D, F, sc, bar, cd.h, cd.size, s, e, **pc,
                                     rng=np.random.default_rng([sd, s, CANDIDATES.index(cd)]))["final"] for sd in seeds]
        out[cd.key] = row
        sk = (cd.setup, cd.h)
        if stats and sk not in n3:
            from scipy.stats import spearmanr
            rho = []
            for r in range(s - 1, e):
                good = np.isfinite(sc[r]) & np.isfinite(tr[r])
                if good.sum() >= 10:
                    rho.append(float(spearmanr(sc[r][good], tr[r][good])[0]))
            n3[f"{cd.setup}-{cd.h}"] = rho
    held = {"SPY": c5.hold(B, "SPY", s, e), "IWM": c5.hold(B, "IWM", s, e), "the menu": hold_all(B, D.menu, s, e),
            "the small caps": hold_all(B, np.array([k == "small" for k in D.kind]), s, e),
            "the mid caps": hold_all(B, np.array([k == "mid" for k in D.kind]), s, e)}
    return {"cands": out, "n3": n3, "held": held, "sessions": e - s + 1,
            "tradable": int(np.median(F.tradable[s - 1:e].sum(1)))}


# ---------- the study: earlier months only ----------
_G: dict = {}


def _one_month(job):
    mth, s, e = job
    return mth, month_run(_G["D"], _G["F"], _G["X"], _G["trs"], s, e, pace=_G.get("pace"))


def _sign(up: int, n: int) -> float:
    from scipy.stats import binomtest
    return float(binomtest(up, n, 0.5, alternative="greater").pvalue) if n else 1.0


def summary(got: list, known: str) -> dict:
    rows = []
    sessions = sum(g["sessions"] for _, g in got)
    for cd in CANDIDATES:
        ms = [g["cands"][cd.key] for _, g in got]
        fin = np.array([m["final"] for m in ms])
        tl = [t for m in ms for t in m["tl"]]
        rets = np.array([t["ret"] for t in tl]) if tl else np.zeros(0)
        blind = np.array([m["blind"] for m in ms])                       # (months, seeds)
        bm = blind.mean(1)
        ex = [t["plain"] - t["menu"] for t in tl if t["plain"] is not None and t["menu"] is not None]
        exm = [np.mean([t["plain"] - t["menu"] for t in m["tl"] if t["plain"] is not None and t["menu"] is not None] or [np.nan])
               for m in ms]
        exm = [x for x in exm if np.isfinite(x)]
        rho = [x for _, g in got for x in g["n3"][f"{cd.setup}-{cd.h}"] if np.isfinite(x)]
        places = [t["place"] for t in tl if t["place"] is not None]
        rows.append({
            "key": cd.key, "mean": float(fin.mean()), "median": float(np.median(fin)), "worst": float(fin.min()),
            "best": float(fin.max()), "above": int((fin > CASH).sum()), "months": len(fin),
            "low": float(min(m["low"] for m in ms)),
            "trades": len(tl), "per_week": len(tl) / (sessions / 5), "fewest": int(min(m["n"] for m in ms)),
            "weeks": sum(m["weeks"] for m in ms) / sum(m["of_weeks"] for m in ms),
            "won": float((rets > 0).mean()) if len(rets) else None,
            "trade_mean": float(rets.mean()) if len(rets) else None,
            "trade_median": float(np.median(rets)) if len(rets) else None,
            "win_mean": float(rets[rets > 0].mean()) if (rets > 0).any() else None,
            "loss_mean": float(rets[rets <= 0].mean()) if (rets <= 0).any() else None,
            "stopped": float(np.mean([t["how"].startswith("stop") for t in tl])) if tl else None,
            "worst_trade": float(rets.min()) if len(rets) else None,
            "excess": float(np.mean(ex)) if ex else None, "excess_months": [int(np.sum(np.array(exm) > 0)), len(exm)],
            "excess_p": _sign(int(np.sum(np.array(exm) > 0)), len(exm)),
            "place": float(np.median(places)) if places else None,
            "rho": float(np.mean(rho)) if rho else None, "rho_up": [int(np.sum(np.array(rho) > 0)), len(rho)],
            "rho_p": _sign(int(np.sum(np.array(rho) > 0)), len(rho)),
            "blind_mean": float(bm.mean()), "blind_seeds": [float(blind.mean(0).min()), float(blind.mean(0).max())],
            "ahead": [int((fin > bm).sum()), len(fin)], "ahead_p": _sign(int((fin > bm).sum()), len(fin)),
            "mid_share": float(np.mean([t["kind"] == "mid" for t in tl])) if tl else None})
    held = {k: [g["held"][k] for _, g in got] for k in got[0][1]["held"]}
    return {"known": known, "months": [m for m, _ in got], "rows": rows, "held": held,
            "tradable": int(np.median([g["tradable"] for _, g in got])),
            "finals": {cd.key: [g["cands"][cd.key]["final"] for _, g in got] for cd in CANDIDATES}}


def study(D: Data9, jobs: int = 1, log=print, pace: dict | None = None) -> dict:
    F, X = frame(D), inputs(D)
    trs = {h: trade_returns(D.base, h) for h in HOLDS}
    ms = months(D.base.dates)
    _G.update(D=D, F=F, X=X, trs=trs, pace=pace)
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
    return summary(got, str(D.base.dates[-1]))


def order(rows: list[dict]) -> list[dict]:
    """The declared order among the candidates that pass the risk and the cadence bars."""
    ok = [r for r in rows if r["worst"] >= CASH * (1 - TOLERANCE) and r["per_week"] >= MIN_WEEK and r["fewest"] >= MIN_MONTH]
    return sorted(ok, key=lambda r: (-r["mean"], -r["median"], r["key"]))


def choose(rows: list[dict]) -> str:
    ranked = order(rows)
    return ranked[0]["key"] if ranked and ranked[0]["mean"] > CASH else "CASH"


def _pct(x, d: int = 1) -> str:
    return "n/a" if x is None else f"{x:+.{d}%}"


def show_study(st: dict) -> None:
    rows = {r["key"]: r for r in st["rows"]}
    title = st.get("title", "The ninth run's study")
    print(f"{title}: {len(st['months'])} months, {st['months'][0]} to {st['months'][-1]}, $500 at each "
          f"start; about {st['tradable']} of the 940 stocks could be bought at a close; nothing after {st['known']} was read.")
    print("N4, N1, N2  month-ends from $500, the cadence and the trades (after costs):")
    print(f"  {'':10} {'mean':>8} {'middle':>8} {'worst':>8} {'best':>8} {'>$500':>6} {'a week':>7} {'fewest':>6} "
          f"{'won':>5} {'mean trade':>10} {'middle':>7} {'stopped':>7} {'blind':>8}")
    ranked = [r["key"] for r in order(st["rows"])]
    for k in [*ranked, *[r["key"] for r in sorted(st["rows"], key=lambda r: -r["mean"]) if r["key"] not in ranked]]:
        r = rows[k]
        why = "" if k in ranked else ("  out: worst month" if r["worst"] < CASH * (1 - TOLERANCE) else "  out: too few trades")
        print(f"  {k:10} {r['mean']:8.2f} {r['median']:8.2f} {r['worst']:8.2f} {r['best']:8.2f} "
              f"{r['above']:3d}/{r['months']:<2d} {r['per_week']:7.2f} {r['fewest']:6d} {r['won'] or 0:5.0%} "
              f"{_pct(r['trade_mean'], 2):>10} {_pct(r['trade_median'], 2):>7} {r['stopped'] or 0:7.0%} {r['blind_mean']:8.2f}{why}")
    h = st["held"]
    for k, v in h.items():
        a = np.array([x for x in v if x is not None])
        print(f"  {k + ' held':28} mean {a.mean():7.2f}, middle {np.median(a):7.2f}, worst {a.min():7.2f}, best "
              f"{a.max():7.2f}, above $500 in {int((a > CASH).sum())} of {len(a)}")
    print("N2  the pick against the day's other stocks (the plain trade, no stop, before costs):")
    for cd in CANDIDATES:
        if cd.size != "H":
            continue
        r = rows[cd.key]
        print(f"  {cd.setup:5} {cd.h} sessions: {r['trades']:3d} trades; mean win {_pct(r['win_mean'], 2)}, mean loss "
              f"{_pct(r['loss_mean'], 2)}, worst {_pct(r['worst_trade'])}; against the menu's average trade "
              f"{_pct(r['excess'], 2)} (ahead in {r['excess_months'][0]} of {r['excess_months'][1]} months, p "
              f"{r['excess_p']:.2f}); the pick stood at {r['place'] or 0:.0%} among the day's stocks (50% is the middle)")
    print("N3  does a higher score mean a better trade (rank agreement at each close; 0 is none):")
    for cd in CANDIDATES:
        if cd.size != "H":
            continue
        r = rows[cd.key]
        print(f"  {cd.setup:5} {cd.h} sessions: mean {r['rho'] or 0:+.4f}, above zero at {r['rho_up'][0]} of "
              f"{r['rho_up'][1]} closes (sign test p {r['rho_p']:.2f})")
    print("N4  against a blind draw from the menu on the same days (twenty seeds):")
    for r in st["rows"]:
        print(f"  {r['key']:10} mean month-end ${r['mean']:.2f} against ${r['blind_mean']:.2f} (seeds from "
              f"${r['blind_seeds'][0]:.2f} to ${r['blind_seeds'][1]:.2f}); ahead in {r['ahead'][0]} of {r['ahead'][1]} "
              f"months (p {r['ahead_p']:.2f})")
    print(f"The choice, by the declared order (worst month no lower than ${CASH * (1 - TOLERANCE):.0f}; {MIN_WEEK} "
          f"trades a week or more and never fewer than {MIN_MONTH} in a month; then the mean month-end):")
    for r in order(st["rows"])[:5]:
        print(f"  {r['key']}: mean ${r['mean']:.2f}, middle ${r['median']:.2f}, worst ${r['worst']:.2f}, "
              f"{r['per_week']:.2f} trades a week")
    print(f"  -> {choose(st['rows'])}")
    print("A study on lists of survivors, with the best of 28 picked: it flatters. Paper only; never an edge.")


# ---------- November ----------
def _scores_for(D: Data9, F: Frame9, cd: Cand, s: int, e: int):
    tr = trade_returns(D.base, cd.h)
    sc = learn(D, F, inputs(D), tr, cd.h, s, e) if cd.setup == "LEARN" else F.score[cd.setup]
    return sc, tr


def run(D: Data9, k_: str, pace: dict | None = None, shown: tuple[str, ...] = ()) -> dict:
    """November with ``k_``. ``shown``: when ``k_`` is CASH, candidates run all the same, as demonstrations."""
    B = D.base
    F = frame(D)
    s = int(np.searchsorted(B.dates, START))
    e = len(B.dates) - 1
    beside = {"cash": CASH, "SPY held": c5.hold(B, "SPY", s, e), "the small-cap fund (IWM) held": c5.hold(B, "IWM", s, e),
              "the menu held in equal parts": hold_all(B, D.menu, s, e),
              "the small caps held": hold_all(B, np.array([k == "small" for k in D.kind]), s, e),
              "the mid caps held": hold_all(B, np.array([k == "mid" for k in D.kind]), s, e)}
    res = {"first": str(B.dates[s]), "last": str(B.dates[e]), "sessions": e - s + 1, "key": k_}
    def one(key):
        cd = BY_KEY[key]
        sc, tr = _scores_for(D, F, cd, s, e)
        pc = pacing(sc, s, pace)
        bar = pc.pop("bar")
        got = simulate(D, F, sc, bar, cd.h, cd.size, s, e, diary=True, **pc)
        blind = sorted(simulate(D, F, sc, bar, cd.h, cd.size, s, e, **pc,
                                rng=np.random.default_rng([sd, s, CANDIDATES.index(cd)]))["final"] for sd in SEEDS)
        return {"key": key, "text": cd.text, "bar": bar, "final": got["final"], "costs": got["costs"],
                "low": float(min(got["nav"])), "nav": got["nav"], "log": got["log"], "trades": got["trades"],
                "errors": got["errors"], "beside": {**beside, "blind draws on the same days, twenty seeds": blind}}
    if k_ == "CASH":                            # the declared holding is cash; a candidate may be shown, not held
        return {**res, "beside": beside, "final": CASH, "costs": 0.0, "low": CASH, "log": [], "trades": [], "errors": [],
                "shown": [one(k) for k in shown]}
    return {**res, **one(k_)}


def show_run(res: dict) -> None:
    print(f"{res.get('title', 'The ninth run')}, {res['first']} to {res['last']} ({res['sessions']} sessions), $500, "
          f"nothing borrowed, short trades on small and mid caps.")
    if res["key"] == "CASH":
        print("Declared: CASH. No candidate passed the declared order in the study, so nothing was traded.")
    else:
        print(f"Declared: {res['key']}: {res['text']}.")
    _show_month(res)
    for sh in res.get("shown", []):
        print(f"Shown all the same, as a demonstration and not as the holding: {sh['key']}: {sh['text']}.")
        _show_month({**sh, "demo": True})
    print("One month is one draw: it says nothing about skill. Paper only; never an edge.")


def _show_month(res: dict) -> None:
    for x in res["log"]:
        if x["do"] == "buy":
            print(f"{x['date']}  9:30 buy  {x['t']:6} ${x['money']:.2f}  ({x['kind']} cap; score {x['score']:.1f}; "
                  f"stop {x['stop']:+.1%})")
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
    print("N6  beside it, the same sessions (not candidates):")
    for k, v in res["beside"].items():
        if isinstance(v, list):
            print(f"  {k:48} ${v[0]:.2f} to ${v[-1]:.2f}, the middle one ${np.median(v):.2f}; "
                  f"{sum(x > res['final'] for x in v)} of {len(v)} ended above the run")
        elif v is not None:
            print(f"  {k:48} ${v:.2f}")


def after(D: Data9, pace: dict | None = None) -> dict:
    """After the fact: every candidate over November, with its blind draws. Hindsight; none of it was a choice."""
    B = D.base
    s = int(np.searchsorted(B.dates, START))
    got = month_run(D, frame(D), inputs(D), {h: trade_returns(B, h) for h in HOLDS}, s, len(B.dates) - 1, pace=pace)
    return {"rows": [{"key": k, "final": v["final"], "low": v["low"], "n": v["n"],
                      "won": int(sum(t["ret"] > 0 for t in v["tl"])), "blind": sorted(float(x) for x in v["blind"])}
                     for k, v in got["cands"].items()]}


def show_after(af: dict, k_: str | None, shown: tuple[str, ...] = ()) -> None:
    print("After the fact (hindsight, not a choice): every candidate over November, $500 at the start.")
    print(f"  {'':10} {'end':>8} {'lowest':>8} {'trades':>6} {'won':>4}   blind draws on the same days")
    for r in sorted(af["rows"], key=lambda r: -r["final"]):
        b = r["blind"]
        print(f"  {r['key']:10} {r['final']:8.2f} {r['low']:8.2f} {r['n']:6d} {r['won']:4d}   ${b[0]:.2f} to ${b[-1]:.2f}, "
              f"middle ${np.median(b):.2f}" + ("   <- declared" if r["key"] == k_ else "")
              + ("   <- shown" if r["key"] in shown else ""))
    if k_ == "CASH":
        print("  the declared answer: CASH, $500.00")
    f = np.array([r["final"] for r in af["rows"]])
    print(f"  of the 28: {int((f > CASH).sum())} ended above $500; from ${f.min():.2f} to ${f.max():.2f}, the middle one "
          f"${np.median(f):.2f}")


def show_trades(res: dict) -> None:
    print(f"The ninth run's trades ({res['key']}), in order:")
    for t in res["trades"]:
        print(f"  {t['in']} to {t['out']}  {t['t']:6} ({t['kind']})  ${t['spend']:.2f} -> ${t['got']:.2f}  "
              f"{t['ret']:+.1%}  ({t['how']})")
    print(f"  sum of gains and losses ${sum(t['got'] - t['spend'] for t in res['trades']):+.2f}; end ${res['final']:.2f}")


def cmd(a) -> int:
    bank = Bank()
    od = challenge.out_dir()
    sp, rp, ap = od / "study9-2026-11.json", od / "run9-2026-11.json", od / "after9-2026-11.json"
    if a.what == "data":
        D = cached(bank, END if a.run else KNOWN)
        print(f"bars to {D.base.dates[-1]}: {len(D.base.dates)} sessions; {sum(k == 'small' for k in D.kind)} small caps, "
              f"{sum(k == 'mid' for k in D.kind)} mid caps")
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
            raise SystemExit("nothing declared: read the study, set challenge9.DECLARED, commit, then run")
        if rp.exists() and not a.again:
            raise SystemExit(f"already run once: {rp} (python -m brain challenge9 show)")
        res = run(cached(bank, END, build=False), DECLARED)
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
    if a.what == "trades":
        if not rp.exists():
            raise SystemExit("not run yet")
        show_trades(json.loads(rp.read_text()))
        return 0
    if sp.exists():
        show_study(json.loads(sp.read_text()))
    if rp.exists():
        show_run(json.loads(rp.read_text()))
    elif not sp.exists():
        raise SystemExit("nothing yet: python -m brain challenge9 data, then study")
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("challenge9", help="the ninth run: short trades of two or three sessions on small and mid caps, "
                                          "about two a week (docs/CHALLENGE.md)")
    p.add_argument("what", choices=("data", "study", "run", "show", "after", "trades"))
    p.add_argument("--jobs", type=int, default=1, help="study: months run side by side")
    p.add_argument("--run", action="store_true", help="data: the bars to the run's last session, not the study's")
    p.add_argument("--again", action="store_true", help="run: again over a saved one (say why)")
    p.set_defaults(fn=cmd)
