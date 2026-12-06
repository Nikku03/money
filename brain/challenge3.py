"""The $100 challenge with nothing borrowed: October 2026 (docs/CHALLENGE.md).

Asked for on 2026-12-06, after the leveraged runs: "okay, you made it easier, i want no borrowing or leverage. you
just have 100 dollars. now rerun the test and this time from 1 october to 1 november."

  what is allowed   buying with the $100 and nothing else. No margin, no short sale (a short borrows the thing it
                    sells), no option (an option is leverage inside a contract), no futures.
  the candidates    the sixteen stock rules of the first run (``challenge.CANDIDATES``: the scan's two lists, one
                    to five names) and four plain holdings: bitcoin, ether, euros, yen (``HOLDS``). Twenty rules.
  the clock         stocks: each morning's choice reads the scan at the previous close, as in the first run; the
                    first order fills at the open of 2026-10-01, the book is closed at the close of 2026-10-30 (the
                    last session before November 1). Holdings: bought at the open of the first daily row that
                    starts after 9 am New York on October 1, sold when the last row of the month ends (the next
                    row's open). Crypto rows start at 8 pm New York: the row dated 2026-10-02 is the evening of
                    October 1, and the row dated 2026-10-31 ends on the evening of October 31. Currency rows are
                    dated a day early in summer time (a row dated Thursday October 1 starts at 7 pm New York that
                    day), so the first is dated 2026-10-01; the last, dated Friday 2026-10-30, ends when the market
                    reopens at 7 pm New York on Sunday November 1. The study reads no row that ends after 9 am on
                    October 1: crypto rows to 2026-09-30, currency rows to 2026-09-29.
  no upper limit    the person's last word on it stands ("there is no upper limit"): nothing is closed at $1,000.
  the choice        ``order``: among the twenty, the highest share of earlier windows that ended at $1,000 or
                    more; ties go to the higher share at $500 or more, then at $200 or more, then the higher mean
                    end, then the key. Windows end by 2026-09-30. Declared (``DECLARED``), committed, run once.

The agent worked through October 2026 with the person and has seen a study that ran through 2026-11-04, so the
rule declared for November is not carried over: it is chosen again here on months that ended before October.
Paper only: nothing here places an order.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from brain import challenge, challenge2, scan, shocks
from brain.bank import Bank

START, END, KNOWN = "2026-10-01", "2026-10-30", "2026-09-30"
LAST24 = "2026-10-31"                            # no row of a round-the-clock market dated later is read
STUDY_FROM = challenge.STUDY_FROM
SESSIONS = 22                                    # sessions from 2026-10-01 to 2026-10-30
CASH = challenge.CASH
OPEN = float("inf")                              # no upper limit: nothing is closed at a target


@dataclass(frozen=True)
class Hold:
    key: str
    ticker: str
    name: str
    rows: int                   # daily rows in the month: 30 for crypto, 21 for a currency
    cost: float                 # a side, as a share of the amount traded (spot: nothing is charged for holding)
    first: str                  # the date on the first row that starts after 9 am New York on October 1
    known: str                  # the date on the last row that ends before then: the study reads nothing later
    inverse: bool = False       # the bank quotes dollars per unit, or (yen) units per dollar

    @property
    def label(self) -> str:
        return f"buy {self.name} with the $100 and hold it to the end"


# Spot costs: crypto 0.10% a side (a large exchange's fee); a currency 0.005% a side (about half a pip).
HOLDS = (
    Hold("HBTC", "BTC-USD", "bitcoin", 30, 0.001, "2026-10-02", "2026-09-30"),
    Hold("HETH", "ETH-USD", "ether", 30, 0.001, "2026-10-02", "2026-09-30"),
    Hold("HEUR", "EURUSD=X", "euros", 21, 0.00005, "2026-10-01", "2026-09-29"),
    Hold("HJPY", "JPY=X", "yen", 21, 0.00005, "2026-10-01", "2026-09-29", inverse=True),
)
STOCK_RULES = challenge.CANDIDATES

# Declared from the study of windows that ended by 2026-09-30 (research/challenge/study3-2026-10.json), before
# October was run: S1h, the one likeliest 20%+ day by S1, kept while in the top five. It ended at $1,000 or more
# in 2.1% of 668 earlier windows (one episode), lost money in 58% and had the highest mean end, $142.
DECLARED: str | None = "S1h"


def label(key: str) -> str:
    for r in STOCK_RULES:
        if r.key == key:
            return r.label
    return next(h for h in HOLDS if h.key == key).label


# ---------- plain holdings ----------
def hold_bars(view, h: Hold, last: str) -> challenge2.Bars:
    """The holding's daily rows to ``last`` as dollars per unit. Nothing later is kept but the next row's open."""
    df = shocks._series(view, h.ticker)
    if df is None:
        raise SystemExit(f"no prices for {h.ticker}: python -m brain markets")
    B = challenge2.bars_from(df, last)
    if h.inverse:
        B.px, B.end = 1.0 / B.px, 1.0 / B.end
    return B


def hold(B: challenge2.Bars, h: Hold, s: int, n: int, cash: float = CASH) -> dict:
    """Bought at row ``s``'s open with all the money, sold at the end of row ``s+n-1``; a fee each way."""
    units = cash * (1 - h.cost) / B.px[s]
    nav = [float(units * B.end[i]) for i in range(s, s + n)]
    final = float(nav[-1] * (1 - h.cost))
    nav[-1] = final
    return {"final": final, "nav": nav, "costs": float(cash * h.cost + units * B.end[s + n - 1] * h.cost),
            "bought": [str(B.dates[s]), float(B.px[s])], "sold": [str(B.dates[s + n - 1]), float(B.end[s + n - 1])]}


def stats(key: str, fin: np.ndarray, n: int, first: str, last: str) -> dict:
    return {"key": key, "label": label(key), "windows": len(fin), "apart": len(fin[::n]), "first": first,
            "last": last, "k1": float((fin >= 1000).mean()), "k1_apart": int((fin[::n] >= 1000).sum()),
            "x5": float((fin >= 500).mean()), "x2": float((fin >= 200).mean()),
            "mean": float(fin.mean()), "median": float(np.median(fin)), "half_lost": float((fin < 50).mean()),
            "lost": float((fin < 100).mean()), "best": float(fin.max()), "worst": float(fin.min())}


def hold_windows(B: challenge2.Bars, h: Hold, first: str = STUDY_FROM) -> np.ndarray:
    """What $100 became in every window of ``h.rows`` rows of ``B`` that starts on or after ``first``."""
    lo = int(np.searchsorted(B.dates, first))
    return np.array([hold(B, h, s, h.rows)["final"] for s in range(lo, len(B.dates) - h.rows + 1)])


def study_holds(view, first: str = STUDY_FROM) -> list[dict]:
    out = []
    for h in HOLDS:
        B = hold_bars(view, h, h.known)
        assert str(B.dates[-1]) <= h.known
        fin = hold_windows(B, h, first)
        out.append(stats(h.key, fin, h.rows, str(B.dates[int(np.searchsorted(B.dates, first))]), str(B.dates[-1])))
    return out


def study_stocks(D: challenge.Data, n: int = SESSIONS, first: str = STUDY_FROM) -> list[dict]:
    """Every stock rule over every ``n``-session window of ``D`` that starts on or after ``first``; no target."""
    lo = max(int(np.searchsorted(D.dates, first)), 1)
    starts = list(range(lo, len(D.dates) - n + 1))
    out = []
    for r in STOCK_RULES:
        fin = np.array([challenge.simulate(D, r, s, s + n - 1, target=OPEN)["final"] for s in starts])
        out.append(stats(r.key, fin, n, str(D.dates[starts[0]]), str(D.dates[starts[-1] + n - 1])))
    return out


def order(rows: list[dict]) -> list[dict]:
    """The declared order: share that ended at $1,000+, then at $500+, then at $200+, then the mean end, the key."""
    return sorted(rows, key=lambda r: (-r["k1"], -r["x5"], -r["x2"], -r["mean"], r["key"]))


def show_study(rows: list[dict]) -> None:
    print(f"The study: {len(rows)} rules with nothing borrowed, each over every window of one month's length that "
          f"ended by {KNOWN}. $100 at the start of each, no upper limit.")
    print(f"{'rule':6} {'windows':>7} {'$1,000+':>8} {'$500+':>7} {'$200+':>7} {'mean':>7} {'median':>7} "
          f"{'lost money':>11} {'under $50':>10} {'best':>8} {'worst':>7}")
    for r in order(rows):
        print(f"{r['key']:6} {r['windows']:7d} {r['k1']:8.1%} {r['x5']:7.1%} {r['x2']:7.1%} {r['mean']:7.0f} "
              f"{r['median']:7.0f} {r['lost']:11.1%} {r['half_lost']:10.1%} {r['best']:8.0f} {r['worst']:7.0f}")
    for r in order(rows)[:5]:
        print(f"  {r['key']}: {r['label']}")
    print("Flattered: the stock lists hold only companies still listed in late 2026. Windows overlap.")


# ---------- the run ----------
def run_stock(bank: Bank, key: str, diary: bool = True) -> dict:
    rule = next(r for r in STOCK_RULES if r.key == key)
    D = challenge.load(bank, scan.scan_tickers(), START, END)
    assert str(D.dates[-1]) <= END
    s = int(np.searchsorted(D.dates, START))
    r = challenge.simulate(D, rule, s, len(D.dates) - 1, target=OPEN, diary=diary)
    return {"first": str(D.dates[s]), "last": str(D.dates[-1]), "sessions": len(D.dates) - s,
            "dates": [str(x) for x in D.dates[s:]], **r}


def run_hold(view, key: str) -> dict:
    h = next(x for x in HOLDS if x.key == key)
    B = hold_bars(view, h, LAST24)
    assert str(B.dates[-1]) <= LAST24
    s = int(np.searchsorted(B.dates, h.first))
    n = len(B.dates) - s
    return {"first": str(B.dates[s]), "last": str(B.dates[-1]), "sessions": n,
            "dates": [str(x) for x in B.dates[s:]], "hit": None, "errors": [], "log": [], **hold(B, h, s, n)}


def show_run(res: dict) -> None:
    print(f"The $100 challenge, nothing borrowed: {res['first']} to {res['last']} ({res['sessions']} sessions). "
          f"Paper only.")
    print(f"Rule {res['rule']}: {res['label']}.")
    if res.get("bought"):
        print(f"  {res['bought'][0]}  bought at the open; {res['sold'][0]}  sold at the day's end")
    day = None
    for e in res["log"]:
        if e["date"] != day:
            day = e["date"]
        if e["do"] == "buy":
            print(f"  {e['date']}  9:30 buy  {e['t']:6} ${e['money']:,.2f}"
                  + (f"  (chance of a 20%+ day {e['chance']:.1%})" if e.get("chance") is not None else ""))
        elif e["do"] == "sell":
            print(f"  {e['date']}  9:30 sell {e['t']:6} ${e['money']:,.2f}")
        elif e["do"] == "close":
            print(f"  {e['date']}  close: ${e['value']:,.2f}")
    nav = res["nav"]
    print(f"Low ${min(nav):,.2f}, high ${max(nav):,.2f} (marked at each close).")
    print(f"End: ${res['final']:,.2f} from ${CASH:.0f} (costs paid ${res['costs']:,.2f}). "
          f"$1,000 was {'reached' if max(nav) >= 1000 else 'never reached'}.")
    for when, name, what in res.get("errors", []):
        print(f"  not counted: {name} on {when} moved past the data-error bound at the {what}")
    print("One month is one draw: it says nothing about skill, either way.")


# ---------- the orders, with the price of each fill ----------
def book(res: dict, px) -> list[dict]:
    """Each holding of a run in turn: when it was bought and sold, the quoted price of each fill (``px(ticker,
    day, "open"|"close")``) and what the money became after costs. What is still held at the end is sold at the
    last close."""
    if res.get("bought"):                        # a plain holding: one buy, one sale
        return [{"t": res["rule"], "in": res["bought"][0], "buy": res["bought"][1], "paid": CASH,
                 "out": res["sold"][0], "sell": res["sold"][1], "got": res["final"], "at": "the day's end"}]
    out, held = [], {}
    for e in res["log"]:
        if e["do"] == "buy":
            held[e["t"]] = {"t": e["t"], "in": e["date"], "buy": px(e["t"], e["date"], "open"), "paid": e["money"],
                            "chance": e.get("chance")}
        elif e["do"] == "sell":
            h = held.pop(e["t"])
            out.append({**h, "out": e["date"], "sell": px(e["t"], e["date"], "open"), "got": e["money"],
                        "at": "the open"})
    for h in held.values():                      # one name left: the run's end is what it fetched
        out.append({**h, "out": res["last"], "sell": px(h["t"], res["last"], "close"),
                    "got": res["final"] if len(held) == 1 else None, "at": "the close"})
    return out


def show_book(res: dict, rows: list[dict]) -> None:
    print(f"The orders of the October run, nothing borrowed (rule {res['rule']}). Paper only: none was placed.")
    for h in rows:
        got = "" if h["got"] is None else f"   ${h['paid']:,.2f} -> ${h['got']:,.2f} ({h['got'] / h['paid'] - 1:+.1%})"
        ch = "" if h.get("chance") is None else f"   chance of a 20%+ day when bought {h['chance']:.1%}"
        print(f"  {h['t']:5} bought {h['in']} at the open, ${h['buy']:,.2f};  sold {h['out']} at {h['at']}, "
              f"${h['sell']:,.2f}{got}{ch}")
    print(f"End: ${res['final']:,.2f} from ${CASH:.0f}; fees and spreads ${res['costs']:,.2f}. Each result is "
          f"after costs, so it differs a little from the two prices.")


def bank_px(view):
    def px(t: str, day: str, col: str) -> float:
        df = shocks._series(view, t)
        d = df["date"].to_numpy(dtype=str)
        i = int(np.searchsorted(d, day))
        return float(df[col].to_numpy(float)[i]) if i < len(d) and d[i] == day else float("nan")
    return px


def cmd(a) -> int:
    bank = Bank()
    out = challenge.out_dir()
    keys = [r.key for r in STOCK_RULES] + [h.key for h in HOLDS]
    if a.what == "study":
        D = challenge.load(bank, scan.scan_tickers(), STUDY_FROM, KNOWN)
        assert str(D.dates[-1]) <= KNOWN
        rows = study_stocks(D) + study_holds(bank.view())
        show_study(rows)
        best = order(rows)[0]
        print(f"By the declared order the rule is {best['key']}: {best['label']}.")
        (out / "study3-2026-10.json").write_text(json.dumps({"known": KNOWN, "chosen": best["key"], "rows": rows},
                                                            indent=1))
        return 0
    p = out / "run3-2026-10.json"
    if a.what == "run":
        if DECLARED is None:
            raise SystemExit("no rule declared: read the study, set challenge3.DECLARED, commit, then run")
        if p.exists() and not a.again:
            raise SystemExit(f"already run once: {p} (python -m brain challenge3 show)")
        r = run_hold(bank.view(), DECLARED) if DECLARED.startswith("H") else run_stock(bank, DECLARED)
        res = {"rule": DECLARED, "label": label(DECLARED), **r}
        p.write_text(json.dumps(res, indent=1))
        show_run(res)
        return 0
    if not p.exists():
        raise SystemExit("not run yet")
    if a.what == "after":                        # context, after the run: every rule over the same month
        D = challenge.load(bank, scan.scan_tickers(), START, END)
        s = int(np.searchsorted(D.dates, START))
        rows = []
        for r in STOCK_RULES:
            x = challenge.simulate(D, r, s, len(D.dates) - 1, target=OPEN)
            rows.append({"key": r.key, "label": r.label, "final": x["final"], "low": min(x["nav"]),
                         "high": max(x["nav"])})
        for h in HOLDS:
            x = run_hold(bank.view(), h.key)
            rows.append({"key": h.key, "label": h.label, "final": x["final"], "low": min(x["nav"]),
                         "high": max(x["nav"])})
        ok = D.ok[s - 1] & (np.nan_to_num(D.raw_close[s - 1]) >= challenge.MIN_PRICE) & D.has[s] & D.has[-1]
        move = D.close[-1, ok] / D.open[s, ok] - 1
        names = np.array(D.names)[ok]
        top = np.argsort(-move)[:5]
        market = {"stocks": int(ok.sum()), "median": float(np.nanmedian(move)),
                  "rose": float((move > 0).mean()), "doubled": int((move >= 1.0).sum()),
                  "tenfold": int((move >= 9.0).sum()), "halved": int((move <= -0.5).sum()),
                  "best": [[str(names[i]), float(move[i])] for i in top]}
        spy = shocks._series(bank.view(), shocks.BENCH)
        d = spy["date"].to_numpy(dtype=str)
        m = (d >= START) & (d <= END)
        market["spy"] = float(spy["close"].to_numpy(float)[m][-1] / spy["open"].to_numpy(float)[m][0] - 1)
        (out / "after3-2026-10.json").write_text(json.dumps({"rows": rows, "market": market}, indent=1))
        print(f"After the fact, not part of the run: the {len(rows)} rules over the same month.")
        for r in sorted(rows, key=lambda r: -r["final"]):
            print(f"  {r['key']:6} ${r['final']:9.2f}   low ${r['low']:8.2f}  high ${r['high']:9.2f}   {r['label']}")
        print(f"The month: SPY {market['spy']:+.1%} from the open of {START} to the close of {END}. Of "
              f"{market['stocks']} tradable stocks at $1 or more the usual one moved {market['median']:+.1%}, "
              f"{market['rose']:.0%} rose, {market['doubled']} doubled, {market['tenfold']} rose tenfold, "
              f"{market['halved']} halved. The best: "
              + ", ".join(f"{t} {v:+.0%}" for t, v in market["best"]) + ".")
        return 0
    if a.what == "trades":
        res = json.loads(p.read_text())
        show_book(res, book(res, bank_px(bank.view())))
        return 0
    show_run(json.loads(p.read_text()))
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("challenge3", help="the $100 challenge with nothing borrowed, October 2026 "
                                          "(docs/CHALLENGE.md)")
    p.add_argument("what", choices=("study", "run", "show", "after", "trades"))
    p.add_argument("--again", action="store_true", help="run again over a saved run (say why in the write-up)")
    p.set_defaults(fn=cmd)
