"""The $100 challenge with options allowed and nothing borrowed: October 2026 (docs/CHALLENGE.md).

Asked for on 2026-12-08, after the run with nothing borrowed had left options out: "ok, heres the thing for test
you can trade in anything, options, crypto, stocks, forex, but you can't use leverage."

  what is allowed   everything bought outright with the $100: stocks, bitcoin, ether, euros, yen, and now calls
                    and puts. Buying an option borrows nothing: the most it can lose is what was paid for it.
                    Still out: margin, short sales, selling options, futures.
  the candidates    the twenty rules of the run with nothing borrowed (``challenge3``) and 72 option tickets
                    (``TICKETS``): calls, puts, or whichever side the 20-session trend points to; on the S&P 500
                    fund (SPY) or the Nasdaq 100 fund (QQQ); held a week (5 sessions) or to the month's end (21);
                    the strike at the price, or one or two usual moves away; all the money each time, or half.
                    92 rules.
  the prices        the bank holds no past option quotes and the data service's option history is a paid plan,
                    so what a ticket costs is ESTIMATED: the standard pricing formula (Black-Scholes on the
                    forward) fed with the market's own published volatility indexes at the entry close (VIX and
                    VIX9D for SPY; VXN for QQQ, shortened by the same ratio), a surcharge for puts below the
                    price (``SKEW``), then 5% and a cent on top for the spread and the estimate's error, and
                    $0.65 a contract. What a ticket pays at expiry is not estimated: it is the fund's real close
                    against the strike, less 2% and the fee (sold just before the close; nothing is exercised).
  whole contracts   a contract covers 100 shares. If one contract at the rule's strike costs more than the
                    stake, the strike moves away from the price a dollar at a time until one is affordable; a
                    ticket estimated under 5 cents a share is not bought. Money not staked stays in cash.
  the clock         the first ticket is bought at the close of the window's first session (2026-10-01) with that
                    close's fund price, volatility index and bill rate; the trend reads closes before that
                    session. At each expiry close the next ticket is bought. The book is closed at the close of
                    the 22nd session (2026-10-30). The study reads nothing dated after 2026-09-30.
  the choice        ``challenge3.order``, unchanged: the highest share of earlier windows that ended at $1,000
                    or more; ties to the share at $500 or more, at $200 or more, the mean end, the key. Windows
                    end by 2026-09-30. Declared (``DECLARED``), committed, run once.

The grid, the price estimate and the order were committed before any option study was run. The agent had already
seen what October did to the twenty earlier rules and to SPY (-1.1%), so the grid is the mirror-image one a
person would draw without that: calls and puts side by side. Paper only: nothing here places an order.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from brain import challenge, challenge3, shocks
from brain.bank import Bank

START, END, KNOWN = challenge3.START, challenge3.END, challenge3.KNOWN
STUDY_FROM = challenge.STUDY_FROM
SESSIONS = challenge3.SESSIONS                   # 22: 2026-10-01 to 2026-10-30
CASH = challenge.CASH
YEAR = 252.0
TREND = 20                                       # sessions in the trend's average
SHORT = 7                                        # a ticket of up to 7 sessions reads the 9-day index
SKEW = 0.25                                      # a put below the forward: volatility x (1 + SKEW x usual moves below)
SKEW_CAP = 3.0
MARKUP, TICK, FEE, HAIRCUT = 0.05, 0.01, 0.65, 0.02
MIN_PREMIUM = 0.05                               # dollars a share, as estimated before the markup
VOL9, VOL30, BILL = "^VIX9D", "^VIX", "^IRX"


@dataclass(frozen=True)
class Fund:
    key: str
    ticker: str
    name: str
    vol30: str                  # the fund's published 30-day volatility index
    div: float                  # its dividend yield, a year


FUNDS = (Fund("S", "SPY", "the S&P 500 fund (SPY)", "^VIX", 0.012),
         Fund("Q", "QQQ", "the Nasdaq 100 fund (QQQ)", "^VXN", 0.006))
SIDES = (("call", "C"), ("put", "P"), ("trend", "T"))
TENORS = ((5, "W"), (21, "M"))
OUTS = (0, 1, 2)
STAKES = ((1.0, "F"), (0.5, "H"))


@dataclass(frozen=True)
class Ticket:
    key: str
    fund: str
    side: str                   # call, put, or trend (calls above the 20-session average, else puts)
    tenor: int                  # sessions to expiry
    out: int                    # the strike: 0 at the price, 1 or 2 usual moves away
    stake: float                # the share of the money spent on each ticket

    @property
    def label(self) -> str:
        f = next(x for x in FUNDS if x.key == self.fund)
        what = {"call": "calls", "put": "puts",
                "trend": "calls when it is above its 20-session average, else puts"}[self.side]
        where = ("at the price", "one usual move from the price", "two usual moves from the price")[self.out]
        how = "all the money each time" if self.stake == 1.0 else "half the money each time"
        return (f"{what} on {f.name}, {'a week' if self.tenor == 5 else 'the month'} to expiry, the strike "
                f"{where}, {how}")


def tickets() -> tuple[Ticket, ...]:
    return tuple(Ticket(f"O{f.key}{sk}{tk}{m}{st}", f.key, side, tenor, m, stake)
                 for f in FUNDS for side, sk in SIDES for tenor, tk in TENORS for m in OUTS
                 for stake, st in STAKES)


TICKETS = tickets()

# Declared from the study of windows that ended by 2026-09-30 (research/challenge/study4-2026-10.json): S1h
# again, the one likeliest 20%+ day by S1, kept while in the top five ($1,000 or more at the end in 2.1% of 668
# earlier windows). The best option ticket by the same order (QQQ calls a month out, all the money) ended there
# in 0.7% and lost nearly everything in 97%. S1h is one of the twenty rules already run on October with nothing
# borrowed, so there is no second run: its result stands (research/challenge/run3-2026-10.json).
DECLARED: str | None = "S1h"


def label(key: str) -> str:
    for t in TICKETS:
        if t.key == key:
            return t.label
    return challenge3.label(key)


# ---------- the tape: a fund's closes with the volatility and the rate known at each ----------
@dataclass
class Tape:
    dates: np.ndarray
    close: np.ndarray
    vol9: np.ndarray            # annual volatility for a ticket of up to SHORT sessions, as a fraction
    vol30: np.ndarray           # for a longer one
    rate: np.ndarray            # the 13-week bill, as a fraction
    div: float


def rows(view, ticker: str, last: str) -> tuple[np.ndarray, np.ndarray]:
    """The dates and closes of ``ticker`` to ``last``, from the bank or, where it is not held, the daily chart."""
    df = shocks._series(view, ticker)
    if df is None:
        from brain.sources import prices
        df = prices.fetch_daily(ticker, start="2023-01-01")[0]
    d = df["date"].astype(str).to_numpy()
    c = df["close"].to_numpy(float)
    keep = (d <= last) & np.isfinite(c)
    return d[keep], c[keep]


def onto(dates: np.ndarray, d: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``v`` as known on each of ``dates``: its latest reading dated on or before it."""
    i = np.searchsorted(d, dates, side="right") - 1
    return np.where(i >= 0, v[np.clip(i, 0, None)], np.nan)


def tape(view, f: Fund, last: str) -> Tape:
    d, c = rows(view, f.ticker, last)
    v30 = onto(d, *rows(view, f.vol30, last)) / 100
    spx30 = onto(d, *rows(view, VOL30, last)) / 100
    spx9 = onto(d, *rows(view, VOL9, last)) / 100
    return Tape(d, c, v30 * spx9 / spx30, v30, onto(d, *rows(view, BILL, last)) / 100, f.div)


# ---------- what a ticket costs (estimated) ----------
def _cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def premium(S: float, K: float, T: float, vol: float, r: float, q: float, call: bool) -> float:
    """Black-Scholes on the forward, a share."""
    if T <= 0 or vol <= 0:
        return max(0.0, S - K if call else K - S)
    F, sd = S * math.exp((r - q) * T), vol * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sd * sd) / sd
    d2 = d1 - sd
    disc = math.exp(-r * T)
    return disc * (F * _cdf(d1) - K * _cdf(d2)) if call else disc * (K * _cdf(-d2) - F * _cdf(-d1))


def quote(S: float, K: float, T: float, vol: float, r: float, q: float, call: bool) -> tuple[float, float]:
    """(the estimate, the price paid) a share: puts below the forward cost more, then the markup and a cent."""
    F, sd = S * math.exp((r - q) * T), vol * math.sqrt(T)
    if not call and K < F:
        vol = vol * (1 + SKEW * min(SKEW_CAP, math.log(F / K) / sd))
    model = premium(S, K, T, vol, r, q, call)
    return model, model * (1 + MARKUP) + TICK


def pick(S: float, T: float, vol: float, r: float, q: float, call: bool, out: int, money: float):
    """(strike, estimate, price paid a share, contracts) for the nearest affordable strike, or None."""
    F, sd, step = S * math.exp((r - q) * T), vol * math.sqrt(T), (1 if call else -1)
    K = round(S) if out == 0 else round(F * math.exp(step * out * sd))
    for _ in range(int(S)):
        if K <= 0:
            return None
        model, ask = quote(S, K, T, vol, r, q, call)
        if model < MIN_PREMIUM:
            return None
        cost = ask * 100 + FEE
        if cost <= money:
            return K, model, ask, int(money // cost)
        K += step
    return None


def is_call(tp: Tape, t: Ticket, i: int) -> bool:
    if t.side != "trend":
        return t.side == "call"
    return bool(tp.close[i - 1] > tp.close[i - TREND:i].mean())     # closes before the entry session only


def simulate(tp: Tape, t: Ticket, s: int, n: int = SESSIONS, cash: float = CASH) -> dict:
    """$100 from the close of session ``s`` (the window's first) to the close of session ``s+n-1``."""
    end, i, log, nav, costs = s + n - 1, s, [], [float(cash)], 0.0
    while i < end:
        k = min(t.tenor, end - i)
        vol = tp.vol9[i] if k <= SHORT else tp.vol30[i]
        r = tp.rate[i] if np.isfinite(tp.rate[i]) else 0.04
        call = is_call(tp, t, i)
        got = (pick(float(tp.close[i]), k / YEAR, float(vol), float(r), tp.div, call, t.out, cash * t.stake)
               if np.isfinite(vol) and vol > 0 else None)
        j = i + k
        if got is None:
            log.append({"in": str(tp.dates[i]), "out": str(tp.dates[j]), "side": "call" if call else "put",
                        "contracts": 0, "money": float(cash)})
        else:
            K, model, ask, c = got
            paid = c * (ask * 100 + FEE)
            worth = max(0.0, float(tp.close[j]) - K if call else K - float(tp.close[j]))
            back = max(0.0, c * (worth * 100 * (1 - HAIRCUT) - FEE))
            costs += c * ((ask - model) * 100 + FEE) + (c * (worth * 100 * HAIRCUT + FEE) if back > 0 else 0.0)
            cash = cash - paid + back
            log.append({"in": str(tp.dates[i]), "out": str(tp.dates[j]), "side": "call" if call else "put",
                        "strike": int(K), "at": float(tp.close[i]), "away": float(K / tp.close[i] - 1),
                        "vol": float(vol), "estimate": float(model), "price": float(ask), "contracts": int(c),
                        "paid": float(paid), "end": float(tp.close[j]), "back": float(back),
                        "money": float(cash)})
        nav.append(float(cash))
        i = j
    return {"final": float(cash), "nav": nav, "log": log, "costs": float(costs)}


# ---------- the study ----------
def stats(key: str, fin: np.ndarray, n: int, first: str, last: str) -> dict:
    return {"key": key, "label": label(key), "windows": len(fin), "apart": len(fin[::n]), "first": first,
            "last": last, "k1": float((fin >= 1000).mean()), "k1_apart": int((fin[::n] >= 1000).sum()),
            "x5": float((fin >= 500).mean()), "x2": float((fin >= 200).mean()),
            "mean": float(fin.mean()), "median": float(np.median(fin)), "half_lost": float((fin < 50).mean()),
            "lost": float((fin < 100).mean()), "best": float(fin.max()), "worst": float(fin.min())}


def windows(tp: Tape, t: Ticket, first: str = STUDY_FROM, n: int = SESSIONS) -> tuple[np.ndarray, int, int]:
    lo = max(int(np.searchsorted(tp.dates, first)), TREND)
    starts = range(lo, len(tp.dates) - n + 1)
    return np.array([simulate(tp, t, s, n)["final"] for s in starts]), starts[0], starts[-1] + n - 1


def study_tickets(view, known: str = KNOWN) -> list[dict]:
    out = []
    for f in FUNDS:
        tp = tape(view, f, known)
        assert str(tp.dates[-1]) <= known
        for t in TICKETS:
            if t.fund == f.key:
                fin, a, b = windows(tp, t)
                out.append(stats(t.key, fin, SESSIONS, str(tp.dates[a]), str(tp.dates[b])))
    return out


def earlier_rows() -> list[dict]:
    """The twenty rules with nothing borrowed, as studied and committed before their own run (same windows)."""
    p = challenge.out_dir() / "study3-2026-10.json"
    d = json.loads(p.read_text())
    assert d["known"] == KNOWN
    return d["rows"]


def show_study(rows: list[dict]) -> None:
    print(f"The study: {len(rows)} rules with nothing borrowed, options included, each over every window of one "
          f"month's length that ended by {KNOWN}. $100 at the start of each, no upper limit.")
    print(f"{'rule':8} {'windows':>7} {'$1,000+':>8} {'$500+':>7} {'$200+':>7} {'mean':>7} {'median':>7} "
          f"{'lost money':>11} {'under $50':>10} {'best':>8} {'worst':>7}")
    for r in challenge3.order(rows)[:25]:
        print(f"{r['key']:8} {r['windows']:7d} {r['k1']:8.1%} {r['x5']:7.1%} {r['x2']:7.1%} {r['mean']:7.0f} "
              f"{r['median']:7.0f} {r['lost']:11.1%} {r['half_lost']:10.1%} {r['best']:8.0f} {r['worst']:7.0f}")
    print(f"  ... and {max(0, len(rows) - 25)} more (the saved study holds all).")
    for r in challenge3.order(rows)[:5]:
        print(f"  {r['key']}: {r['label']}")
    print("Option prices are estimated from the published volatility indexes, not past quotes. Windows overlap. "
          "The stock lists hold only companies still listed in late 2026.")


# ---------- the run ----------
def run_ticket(view, key: str) -> dict:
    t = next(x for x in TICKETS if x.key == key)
    tp = tape(view, next(f for f in FUNDS if f.key == t.fund), END)
    assert str(tp.dates[-1]) <= END
    s = int(np.searchsorted(tp.dates, START))
    n = len(tp.dates) - s
    return {"first": str(tp.dates[s]), "last": str(tp.dates[-1]), "sessions": n, **simulate(tp, t, s, n)}


def show_run(res: dict) -> None:
    print(f"The $100 challenge, options allowed, nothing borrowed: {res['first']} to {res['last']} "
          f"({res['sessions']} sessions). Paper only; option prices estimated.")
    print(f"Rule {res['rule']}: {res['label']}.")
    for e in res["log"]:
        if not e["contracts"]:
            print(f"  {e['in']}  no ticket affordable; ${e['money']:,.2f} stays in cash to {e['out']}")
            continue
        print(f"  {e['in']}  close: buy {e['contracts']} {e['side']}(s), strike ${e['strike']} "
              f"({e['away']:+.1%} from the price), expiring {e['out']}, at an estimated ${e['price']:.2f} a share: "
              f"${e['paid']:,.2f}")
        print(f"  {e['out']}  close: the fund ended {e['end'] / e['at'] - 1:+.1%} from the entry; the ticket "
              f"{'paid $' + format(e['back'], ',.2f') if e['back'] > 0 else 'expired worthless'}; "
              f"money ${e['money']:,.2f}")
    nav = res["nav"]
    print(f"Low ${min(nav):,.2f}, high ${max(nav):,.2f} (counted at each expiry).")
    print(f"End: ${res['final']:,.2f} from ${CASH:.0f} (spread, markup and fees ${res['costs']:,.2f}). "
          f"$1,000 was {'reached' if max(nav) >= 1000 else 'never reached'}.")
    print("One month is one draw: it says nothing about skill, either way.")


def cmd(a) -> int:
    bank = Bank()
    out = challenge.out_dir()
    if a.what == "study":
        rows = earlier_rows() + study_tickets(bank.view())
        show_study(rows)
        best = challenge3.order(rows)[0]
        print(f"By the declared order the rule is {best['key']}: {best['label']}.")
        (out / "study4-2026-10.json").write_text(json.dumps({"known": KNOWN, "chosen": best["key"], "rows": rows},
                                                            indent=1))
        return 0
    if DECLARED is None:
        raise SystemExit("no rule declared: read the study, set challenge4.DECLARED, commit, then run")
    option = any(t.key == DECLARED for t in TICKETS)
    p = out / ("run4-2026-10.json" if option else "run3-2026-10.json")
    if a.what == "run":
        if not option:
            print(f"The declared rule is {DECLARED}, one of the twenty already run on October with nothing "
                  f"borrowed: there is no second run. Its result stands:")
            challenge3.show_run(json.loads(p.read_text()))
            return 0
        if p.exists() and not a.again:
            raise SystemExit(f"already run once: {p} (python -m brain challenge4 show)")
        res = {"rule": DECLARED, "label": label(DECLARED), **run_ticket(bank.view(), DECLARED)}
        p.write_text(json.dumps(res, indent=1))
        show_run(res)
        return 0
    if not p.exists():
        raise SystemExit("not run yet")
    if a.what == "after":                        # context, after the run: every rule over the same month
        rows = []
        for t in TICKETS:
            x = run_ticket(bank.view(), t.key)
            rows.append({"key": t.key, "label": t.label, "final": x["final"], "low": min(x["nav"]),
                         "high": max(x["nav"])})
        rows += json.loads((out / "after3-2026-10.json").read_text())["rows"]
        (out / "after4-2026-10.json").write_text(json.dumps({"rows": rows}, indent=1))
        rows.sort(key=lambda r: -r["final"])
        fin = np.array([r["final"] for r in rows])
        print(f"After the fact, not part of the run: the {len(rows)} rules over the same month (option prices "
              f"estimated).")
        for r in rows[:12]:
            print(f"  {r['key']:8} ${r['final']:9.2f}   low ${r['low']:8.2f}  high ${r['high']:9.2f}   {r['label']}")
        print(f"  ... {int((fin >= 1000).sum())} of {len(rows)} ended at $1,000 or more, {int((fin >= 200).sum())} "
              f"at $200 or more, {int((fin > 100).sum())} above $100, {int((fin < 10).sum())} under $10; the "
              f"middle one ended at ${float(np.median(fin)):,.2f}.")
        return 0
    if a.what == "ticket":                       # one ticket rule over the month, in full (after the fact)
        key = a.key or challenge3.order([r for r in json.loads((out / "study4-2026-10.json").read_text())["rows"]
                                         if any(t.key == r["key"] for t in TICKETS)])[0]["key"]
        print("After the fact, not part of the run:")
        show_run({"rule": key, "label": label(key), **run_ticket(bank.view(), key)})
        return 0
    (show_run if option else challenge3.show_run)(json.loads(p.read_text()))
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("challenge4", help="the $100 challenge with options allowed and nothing borrowed, "
                                          "October 2026 (docs/CHALLENGE.md)")
    p.add_argument("what", choices=("study", "run", "show", "after", "ticket"))
    p.add_argument("--key", help="with ticket: the option rule to show (default: the best by the declared order)")
    p.add_argument("--again", action="store_true", help="run again over a saved run (say why in the write-up)")
    p.set_defaults(fn=cmd)
