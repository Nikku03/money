"""The $100 challenge, run again with currencies and crypto at leverage (docs/CHALLENGE.md).

Asked for on 2026-12-06, after the first run: "you can also trade in anything you like forex, stocks, otions, or
cryptos. rerun th etese". Same month (2026-11-05 to 2026-12-04), same $100, same $1,000 target, same discipline:
the agent already knows what that month did, so nothing here is its judgment.

  the clock    the bank's daily rows for crypto and currencies open at 00:00 UTC (7 pm New York the day before).
               A row's ``open`` is the price at that instant; its high and low cover the day that follows; the day
               ends at the next row's open. The choice for a row reads the opens of earlier rows only, fills at the
               row's open, and a stop or a target inside the day is judged on the row's high and low. The first
               row that opens after 9 am New York on 2026-11-05 is 2026-11-06 (``FIRST_FILL``).
  the grid     every market the person named that the bank holds daily prices for (``MARKETS``), four sides (long,
               short, with the last 20 rows' trend, against it), two shapes (one ticket; a pyramid re-levered at
               every open) and the leverages a daily row can replay (``Market.levs``): 112 rules, written here
               before any of them was run. Long and short are both there for every market on purpose: the agent
               knows which side won that November, so the side is never its choice.
  the choice   ``choose``: the highest share of earlier windows that reached $1,000, among these rules and the
               sixteen stock rules of the first run; ties go to the higher share at $500+, then the lower leverage,
               then the key. Windows end by 2026-11-04. Then the rule is declared (``DECLARED``), committed, and
               run once.

What is left out, and why: options (the bank holds no option prices for the earlier months, so no rule could be
chosen blind; pricing them by formula would favour the side the agent knows won); GBP/USD (its history in the bank
stops on 2026-11-25); leverage whose stop sits inside an ordinary day (50x and more in crypto, 200x and more in
currencies: daily rows cannot say whether the stop or the target came first).

With no edge in direction a rule that turns $100 into $1,000 does so at most about one time in ten, whatever the
instrument: leverage chooses the shape of the ticket, not its odds. Paper only: nothing here places an order.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from brain import challenge, shocks
from brain.bank import Bank

START, END, KNOWN, STUDY_FROM = challenge.START, challenge.END, challenge.KNOWN, challenge.STUDY_FROM
CASH, TARGET = challenge.CASH, challenge.TARGET
FIRST_FILL = "2026-11-06"       # the first daily row that opens after 9 am New York on START
STOP = 0.10                     # a position is closed when a tenth of the money it started with is left
LOOK = 20                       # the trend: the sign of the last 20 rows' change
DUST = 1.0                      # under $1 nothing more is traded
OPEN = float("inf")             # no upper limit: nothing is closed at a target (the third run, --no-limit)
WILD, WILD_ROWS = 5.0, 60       # a row whose range is 5 times the median of the 60 before it can stop a position
                                # but cannot pay it: a bad print must never be a win (see docs/CHALLENGE.md)


@dataclass(frozen=True)
class Market:
    key: str
    ticker: str
    name: str
    bars: int                   # rows in the month: 29 for crypto (every day), 21 for currencies
    cost: float                 # a side, as a share of the amount traded
    carry: float                # a day, as a share of the amount held (funding, rollover), charged on both sides
    levs: tuple[int, ...]


# Costs: crypto 0.05% a side (a taker's fee on a large exchange) and 0.03% a day; currencies 0.005% a side (about
# half a pip) and 0.01% a day. Leverage: only where the stop (0.9 / leverage away) is at least a median day's range
# on rows to 2026-11-04 (bitcoin 3.1%, ether 4.2%, EUR/USD 0.48%, USD/JPY 0.63%). In the United States a person is
# allowed 50x on major currencies and about 10x on crypto futures; more is an offshore broker's offer.
MARKETS = (
    Market("BTC", "BTC-USD", "bitcoin", 29, 0.0005, 0.0003, (3, 5, 10, 20)),
    Market("ETH", "ETH-USD", "ether", 29, 0.0005, 0.0003, (3, 5, 10, 20)),
    Market("EUR", "EURUSD=X", "EUR/USD", 21, 0.00005, 0.0001, (20, 50, 100)),
    Market("JPY", "JPY=X", "USD/JPY", 21, 0.00005, 0.0001, (20, 50, 100)),
)
SIDES = {"L": "long", "S": "short", "T": f"with the last {LOOK} rows' trend", "C": f"against the last {LOOK} rows' trend"}
SHAPES = {"t": "one ticket, held to its stop, its target or the month's end",
          "p": "a pyramid, set back to its leverage at every open"}


@dataclass(frozen=True)
class Rule:
    market: Market
    side: str
    shape: str
    lev: int

    @property
    def key(self) -> str:
        return f"{self.market.key}{self.side}{self.shape}{self.lev}"

    @property
    def label(self) -> str:
        return f"{self.market.name}, {SIDES[self.side]}, {self.lev}x, {SHAPES[self.shape]}"


CANDIDATES = tuple(Rule(m, s, h, v) for m in MARKETS for s in SIDES for h in SHAPES for v in m.levs)

# Declared on 2026-12-06 from the study of windows that ended by 2026-11-04 (research/challenge/study2-2026-11.json),
# before the month was run: bitcoin with the last 20 rows' trend, 20x, a pyramid. First by the declared order in
# both readings of the study (the first, study2-2026-11-first.json, did not use the high and low of wild rows at all).
DECLARED: str | None = "BTCTp20"


@dataclass
class Bars:
    dates: np.ndarray           # the rows' dates
    px: np.ndarray              # the price at each row's open
    hi: np.ndarray              # the day's high and low, never inside the open
    lo: np.ndarray
    end: np.ndarray             # the price the day ends at: the next row's open
    days: np.ndarray            # calendar days to the next row (a currency's Friday row carries the weekend)
    odd: np.ndarray             # rows with a wild range: the range counts against a position, never for it
    wild: int = 0               # how many


def bars_from(df, last: str) -> Bars:
    """The rows of a daily price table up to ``last``. Nothing later is kept but the open of the next row, which is
    the instant the last row ends."""
    import pandas as pd
    df = df[np.isfinite(df["open"].to_numpy(float)) & (df["open"].to_numpy(float) > 0)]
    d = df["date"].to_numpy(dtype=str)
    keep = d <= last
    px = df["open"].to_numpy(float)[keep]
    hi, lo = df["high"].to_numpy(float)[keep], df["low"].to_numpy(float)[keep]
    after = df[~keep]
    last_end = float(after["open"].iloc[0]) if len(after) else float(df["close"].to_numpy(float)[keep][-1])
    if not np.isfinite(last_end) or last_end <= 0:
        last_end = float(px[-1])
    end = np.r_[px[1:], last_end]
    dates = d[keep]
    stamp = pd.to_datetime(list(dates) + [str(after["date"].iloc[0]) if len(after) else dates[-1]]).values
    days = np.maximum(np.diff(stamp).astype("timedelta64[D]").astype(int), 1)
    rng = (hi - lo) / px
    wild, blank = np.zeros(len(px), bool), np.zeros(len(px), bool)
    for i in range(len(px)):
        past = rng[max(0, i - WILD_ROWS):i]
        past = past[np.isfinite(past)]
        blank[i] = not (np.isfinite(rng[i]) and lo[i] > 0)
        wild[i] = blank[i] or (len(past) >= 10 and rng[i] > WILD * np.median(past))
    hi = np.where(blank, px, np.maximum(hi, px))
    lo = np.where(blank, px, np.minimum(lo, px))
    return Bars(dates, px, hi, lo, end, days, wild, int(wild.sum()))


def bars(view, m: Market, last: str) -> Bars:
    df = shocks._series(view, m.ticker)
    if df is None:
        raise SystemExit(f"no prices for {m.ticker}: python -m brain markets")
    return bars_from(df, last)


def side(B: Bars, rule: Rule, i: int) -> int:
    """+1 long, -1 short, for row ``i``. The trend reads the opens of rows before ``i`` only."""
    if rule.side == "L":
        return 1
    if rule.side == "S":
        return -1
    up = 1 if B.px[i - 1] >= B.px[i - 1 - LOOK] else -1
    return up if rule.side == "T" else -up


def _day(B: Bars, i: int, d: int, p_stop: float, p_tp: float) -> tuple[str, float]:
    """What a day does to a position: ('stop' | 'target' | 'held', the price). The row's own range is judged first,
    and when both levels lie inside it the stop is taken; then the price the day ends at (a gap fills there). A row
    with a wild range can stop the position; its target is judged on the day's end only."""
    adverse, fav = (B.lo[i], B.hi[i]) if d > 0 else (B.hi[i], B.lo[i])
    if d * (adverse - p_stop) <= 0:
        return "stop", p_stop
    if d * (fav - p_tp) >= 0 and not B.odd[i]:
        return "target", p_tp
    if d * (B.end[i] - p_stop) <= 0:
        return "stop", float(B.end[i])
    if d * (B.end[i] - p_tp) >= 0:
        return "target", float(B.end[i])
    return "held", float(B.end[i])


def simulate(B: Bars, rule: Rule, s: int, n: int, cash: float = CASH, target: float = TARGET,
             diary: bool = False) -> dict:
    """``rule`` over rows ``s`` .. ``s+n-1`` with ``cash`` dollars. Row ``i``'s choice reads opens before ``i``."""
    m, L = rule.market, rule.lev
    eq, q, p0, base = cash, 0.0, 0.0, cash       # money, units held (signed), their entry price, money at entry
    costs, stops, hit, done = 0.0, 0, False, False
    nav, log, sides, book = [], [], [], []

    def note(i, text):
        if diary:
            log.append(f"{B.dates[i]}  {text}")

    def order(i, when, units, price, fee, carry=0.0):
        """One line of the order book: units bought (+) or sold (-), at what price, what it cost."""
        if diary:
            book.append({"date": str(B.dates[i]), "when": when, "units": float(units), "price": float(price),
                         "fee": float(fee), "carry": float(carry)})

    for i in range(s, s + n):
        if q != 0.0 and eq < DUST:               # dust: what is held is closed at the open and nothing more is traded
            fee = m.cost * abs(q) * B.px[i]
            order(i, "open", -q, B.px[i], fee)
            eq, costs, q = max(eq - fee, 0.0), costs + fee, 0.0
        if done or eq < DUST:
            nav.append(eq)
            sides.append(0)
            continue
        if q == 0.0 or rule.shape == "p":        # a ticket is entered once; a pyramid is set again at every open
            d = side(B, rule, i)
            want = d * L * eq / B.px[i]          # units
            fee = m.cost * abs(want - q) * B.px[i]
            fresh = q == 0.0 or (q > 0) != (want > 0)
            base = eq
            order(i, "open", want - q, B.px[i], fee, m.carry * abs(want) * B.px[i] * int(B.days[i]))
            eq, costs, q, p0 = eq - fee, costs + fee, want, float(B.px[i])
            if fresh:
                note(i, f"{'long' if d > 0 else 'short'} {m.name} at {p0:,.4f}, {L}x: ${abs(q) * p0:,.2f} held "
                        f"on ${eq:,.2f}")
        d = 1 if q > 0 else -1
        sides.append(d)
        carry = m.carry * abs(q) * p0 * int(B.days[i])
        eq, costs = eq - carry, costs + carry
        # the money at price p is eq + q * (p - p0); leaving costs m.cost * |q| * p
        p_stop = p0 + (STOP * base - eq) / q
        p_tp = (target - eq + q * p0) / (q * (1 - d * m.cost))
        what, p = _day(B, i, d, p_stop, p_tp)
        if what == "held":
            if rule.shape == "p":                # marked at the day's end; the units stay, the next open re-levers
                eq, p0 = eq + q * (p - p0), p
            nav.append(eq if rule.shape == "p" else eq + q * (p - p0))
            continue
        fee = m.cost * abs(q) * p
        order(i, what, -q, p, fee)
        eq, costs = max(eq + q * (p - p0) - fee, 0.0), costs + fee
        q = 0.0
        if what == "target":
            hit, done = True, True
            note(i, f"target: closed at {p:,.4f}, ${eq:,.2f}")
        else:
            stops += 1
            done = rule.shape == "t"
            note(i, f"stop: closed at {p:,.4f}, ${eq:,.2f} left")
        nav.append(eq)
    if q != 0.0:                                 # the month's end: closed at the last day's end
        p = float(B.end[s + n - 1])
        fee = m.cost * abs(q) * p
        order(s + n - 1, "end", -q, p, fee)
        eq, costs = max(eq + q * (p - p0) - fee, 0.0), costs + fee
        note(s + n - 1, f"month's end: closed at {p:,.4f}, ${eq:,.2f}")
        nav[-1] = eq
    return {"final": float(eq), "hit": hit, "stops": stops, "costs": float(costs), "nav": [float(x) for x in nav],
            "sides": sides, "log": log, "book": book}


def study(B: Bars, rules, first: str = STUDY_FROM, target: float = TARGET) -> list[dict]:
    """Every rule of one market over every window of its month's length that starts on or after ``first``."""
    n = rules[0].market.bars
    lo = max(int(np.searchsorted(B.dates, first)), LOOK + 1)
    starts = list(range(lo, len(B.dates) - n + 1))
    out = []
    for r in rules:
        res = [simulate(B, r, s, n, target=target) for s in starts]
        fin = np.array([x["final"] for x in res])
        hit = np.array([x["hit"] for x in res])
        apart = fin[::n]
        out.append({"key": r.key, "label": r.label, "lev": r.lev, "windows": len(fin), "apart": len(apart),
                    "first": str(B.dates[starts[0]]), "last": str(B.dates[starts[-1] + n - 1]),
                    "hit": float(hit.mean()), "hit_apart": int(hit[::n].sum()),
                    "x5": float((fin >= 5 * CASH).mean()), "x2": float((fin >= 2 * CASH).mean()),
                    "median": float(np.median(fin)), "mean": float(fin.mean()),
                    "half_lost": float((fin < CASH / 2).mean()), "best": float(fin.max()), "worst": float(fin.min()),
                    "k1": float((fin >= 1000 - 1e-6).mean()), "k10": float((fin >= 10000).mean()),
                    "under10": float((fin < 10).mean()), "under1": float((fin < 1).mean())})
    return out


def stock_rows() -> list[dict]:
    """The sixteen stock rules' study, as the first run saved it (leverage 1)."""
    p = challenge.out_dir() / "study-2026-11.json"
    return [{**r, "lev": 1} for r in json.loads(p.read_text())["rows"]]


def order(rows: list[dict]) -> list[dict]:
    """The declared order: share that reached $1,000, then share at $500+, then lower leverage, then the key."""
    return sorted(rows, key=lambda r: (-r["hit"], -r["x5"], r["lev"], r["key"]))


def choose(rows: list[dict]) -> dict:
    return order(rows)[0]


def show_study(rows: list[dict], top: int = 25) -> None:
    ranked = order(rows)
    print(f"The study: {len(rows)} rules, each over every window of one month's length that ended by {KNOWN}. "
          f"$100 at the start of each.")
    print(f"{'rule':9} {'windows':>7} {'reached $1,000':>15} {'apart':>6} {'$500+':>7} {'$200+':>7} {'median':>8} "
          f"{'mean':>8} {'under $50':>10}")
    for r in ranked[:top]:
        print(f"{r['key']:9} {r['windows']:7d} {r['hit']:15.1%} {r['hit_apart']:6d} {r['x5']:7.1%} {r['x2']:7.1%} "
              f"{r['median']:8.0f} {r['mean']:8.0f} {r['half_lost']:10.1%}")
    for r in ranked[:8]:
        print(f"  {r['key']}: {r['label']}")
    hits = np.array([r["hit"] for r in rows])
    means = np.array([r["mean"] for r in rows])
    print(f"All {len(rows)} rules: {int((hits > 0).sum())} reached $1,000 in at least one window; the mean share "
          f"across rules is {hits.mean():.1%}; the mean end across rules is ${means.mean():.0f}.")
    print("The top of a list of this many rules is partly luck: windows overlap, long and short of one market "
          "cannot both be right, and a rule's best months come in clusters.")


def show_run(res: dict) -> None:
    print(f"The $100 challenge, any market: {res['first']} to {res['last']} ({res['rows']} daily rows). Paper only.")
    print(f"Rule {res['rule']}: {res['label']}.")
    for line in res["log"]:
        print("  " + line)
    nav = res["nav"]
    print(f"Low ${min(nav):,.2f}, high ${max(nav):,.2f} (marked at each day's end).")
    print(f"End: ${res['final']:,.2f} from ${CASH:.0f} (target ${TARGET:.0f}; costs paid ${res['costs']:,.2f}; "
          f"stops {res['stops']}). The target was {'reached' if res['hit'] else 'not reached'}.")
    print("One draw of a leveraged ticket: it says nothing about skill, either way.")


def _run_rule(view, rule: Rule, diary: bool = False, target: float = TARGET) -> dict:
    B = bars(view, rule.market, END)
    s = int(np.searchsorted(B.dates, FIRST_FILL))
    n = len(B.dates) - s
    res = simulate(B, rule, s, n, target=target, diary=diary)
    out = {"first": str(B.dates[s]), "last": str(B.dates[-1]), "rows": n, **res}
    if diary:                                    # each day: its date, the side held, the market's move, the money
        out["days"] = [[str(B.dates[s + i]), res["sides"][i], float(B.end[s + i] / B.px[s + i] - 1), res["nav"][i]]
                       for i in range(n)]
    return out


def show_open(res: dict) -> None:
    """The run with no upper limit: every day, then the end."""
    print(f"The $100 challenge, any market, no upper limit: {res['first']} to {res['last']} ({res['rows']} daily "
          f"rows). Paper only.")
    print(f"Rule {res['rule']}: {res['label']}. Nothing is closed at a target.")
    print(f"  {'day':10} {'held':>5} {'market':>8} {'money at the day\'s end':>24}")
    for date, sd, move, money in res["days"]:
        print(f"  {date:10} {'long' if sd > 0 else 'short' if sd < 0 else '-':>5} {move:+8.1%} {money:24,.2f}")
    for line in res["log"]:
        print("  " + line)
    nav = res["nav"]
    lev = int("".join(c for c in res["rule"] if c.isdigit()))
    most = lev * max([CASH] + nav[:-1])
    print(f"Low ${min(nav):,.2f}, high ${max(nav):,.2f} (marked at each day's end). The most held at an open: "
          f"about ${most:,.0f}.")
    print(f"End: ${res['final']:,.2f} from ${CASH:.0f} (costs paid ${res['costs']:,.2f}; stops {res['stops']}).")
    print("One draw of a leveraged ticket: it says nothing about skill, either way.")


def show_trades(res: dict, name: str) -> None:
    """Every order of a run, in the order it was placed: what was sold or bought, at what price, what it cost,
    what was held after it, and the money at the end of that day."""
    money = {d[0]: d[3] for d in res["days"]}
    book, held = res["book"], 0.0
    words = {"open": "the open", "stop": "the stop", "target": "the target", "end": "month's end"}
    print(f"  {'day':10} {'at':11} {'order':>30} {'price':>11} {'costs':>8} {'held after':>20} {'money at day end':>17}")
    for k, o in enumerate(book):
        usd = abs(o["units"]) * o["price"]
        was, held = held, held + o["units"]
        if abs(held) * o["price"] < 0.005:
            held = 0.0
        if o["units"] < 0:
            what = f"sold ${usd:,.2f}" + (" more" if was < 0 else " to close" if held == 0 else "")
        else:
            what = f"bought ${usd:,.2f}" + (" more" if was > 0 else " to close" if held == 0 else " back")
        after = "nothing" if held == 0 else f"${abs(held) * o['price']:,.2f} {'short' if held < 0 else 'long'}"
        day_done = k + 1 == len(book) or book[k + 1]["date"] != o["date"]
        end = f"{money[o['date']]:,.2f}" if day_done else ""
        print(f"  {o['date']:10} {words[o['when']]:11} {what:>30} {o['price']:11,.2f} {o['fee'] + o['carry']:8.2f} "
              f"{after:>20} {end:>17}")
    costs = sum(o["fee"] + o["carry"] for o in book)
    print(f"  {len(book)} orders, {name}. Fees and holding costs ${costs:,.2f}. End ${res['final']:,.2f}.")


def trades(view, rule: Rule, target: float, stored: dict, name: str) -> None:
    """The order book of a run, worked out again from the bank's rows and held against the run as it was saved."""
    res = _run_rule(view, rule, diary=True, target=target)
    print(f"Rule {rule.key}: {rule.label}. Paper only: no order was placed anywhere.")
    show_trades(res, name)
    if abs(res["final"] - stored["final"]) > 0.005:
        print(f"  NOTE: the saved run ended at ${stored['final']:,.2f}; the bank's rows have changed since.")
    else:
        print("  Matches the run as saved.")


def cmd_open(a, view, by_key, out) -> int:
    """The third run (asked for on 2026-12-06: "now there is no upper limit, just trade for 30 days"): the rule
    already declared, the same engine, no target. The rule is not chosen again: the agent has seen the month."""
    p = out / "run2-open-2026-11.json"
    if a.what == "study":                        # context only: what no limit did to the earlier windows
        rows = []
        for m in MARKETS:
            B = bars(view, m, KNOWN)
            assert str(B.dates[-1]) <= KNOWN
            rows += study(B, [r for r in CANDIDATES if r.market is m], target=OPEN)
        (out / "study2-open-2026-11.json").write_text(json.dumps({"known": KNOWN, "rows": rows}, indent=1))
        print(f"No upper limit, windows that ended by {KNOWN} ($100 at the start of each). Nothing is chosen here.")
        print(f"{'rule':9} {'windows':>7} {'$1,000+':>8} {'$10,000+':>9} {'under $10':>10} {'under $1':>9} "
              f"{'median':>8} {'mean':>10} {'best':>14}")
        top = sorted(rows, key=lambda r: -r["k1"])[:12]
        mine = [r for r in rows if r["key"] == DECLARED]
        for r in mine + [r for r in top if r["key"] != DECLARED]:
            print(f"{r['key']:9} {r['windows']:7d} {r['k1']:8.1%} {r['k10']:9.1%} {r['under10']:10.1%} "
                  f"{r['under1']:9.1%} {r['median']:8.0f} {r['mean']:10,.0f} {r['best']:14,.0f}")
        return 0
    if a.what == "run":
        if DECLARED not in by_key:
            raise SystemExit("no leveraged rule declared")
        if p.exists() and not a.again:
            raise SystemExit(f"already run once: {p} (python -m brain challenge2 show --no-limit)")
        rule = by_key[DECLARED]
        res = {"rule": rule.key, "label": rule.label, "target": None,
               **_run_rule(view, rule, diary=True, target=OPEN)}
        p.write_text(json.dumps(res, indent=1))
        show_open(res)
        return 0
    if not p.exists():
        raise SystemExit("not run yet")
    if a.what == "trades":
        trades(view, by_key[DECLARED], OPEN, json.loads(p.read_text()), "the run with no upper limit")
        return 0
    if a.what == "after":                        # context, after the run: every rule over the month with no limit
        rows = [{"key": r.key, "label": r.label,
                 **{k: v for k, v in _run_rule(view, r, target=OPEN).items() if k not in ("log", "sides")}}
                for r in CANDIDATES]
        (out / "after2-open-2026-11.json").write_text(json.dumps({"rows": rows}, indent=1))
        fin = np.array([r["final"] for r in rows])
        print(f"After the fact, not part of the run: the {len(rows)} rules over the same month with no upper limit. "
              f"{int((fin >= 1000).sum())} ended at $1,000 or more, {int((fin >= CASH).sum())} at $100 or more, "
              f"{int((fin < 10).sum())} under $10; median ${np.median(fin):.2f}.")
        for r in sorted(rows, key=lambda r: -r["final"]):
            print(f"  {r['key']:9} ${r['final']:16,.2f}  high ${max(r['nav']):16,.2f}  stops {r['stops']}")
        return 0
    show_open(json.loads(p.read_text()))
    return 0


def cmd(a) -> int:
    view = Bank().view()
    by_key = {r.key: r for r in CANDIDATES}
    out = challenge.out_dir()
    if a.open:
        return cmd_open(a, view, by_key, out)
    if a.what == "study":
        rows = []
        for m in MARKETS:
            B = bars(view, m, KNOWN)
            assert str(B.dates[-1]) <= KNOWN
            print(f"{m.name}: {len(B.dates)} rows to {B.dates[-1]}, {B.wild} with a wild range")
            rows += study(B, [r for r in CANDIDATES if r.market is m])
        rows += stock_rows()
        show_study(rows)
        best = choose(rows)
        print(f"By the declared order the rule is {best['key']}: {best['label']}.")
        (out / "study2-2026-11.json").write_text(json.dumps({"known": KNOWN, "chosen": best["key"], "rows": rows},
                                                            indent=1))
        return 0
    p = out / "run2-2026-11.json"
    if a.what == "run":
        if DECLARED is None:
            raise SystemExit("no rule declared: read the study, set challenge2.DECLARED, commit, then run")
        if p.exists() and not a.again:
            raise SystemExit(f"already run once: {p} (python -m brain challenge2 show)")
        if DECLARED not in by_key:               # a stock rule: the first run is that run
            raise SystemExit(f"{DECLARED} is a stock rule: its run is python -m brain challenge show")
        rule = by_key[DECLARED]
        res = {"rule": rule.key, "label": rule.label, **_run_rule(view, rule, diary=True)}
        p.write_text(json.dumps(res, indent=1))
        show_run(res)
        return 0
    if not p.exists():
        raise SystemExit("not run yet")
    if a.what == "trades":
        trades(view, by_key[DECLARED], TARGET, json.loads(p.read_text()), "the run closed at $1,000")
        return 0
    if a.what == "after":                        # context, after the run: what every other rule did that month
        rows = [{"key": r.key, "label": r.label, **{k: v for k, v in _run_rule(view, r).items() if k != "log"}}
                for r in CANDIDATES]
        (out / "after2-2026-11.json").write_text(json.dumps({"rows": rows}, indent=1))
        fin = np.array([r["final"] for r in rows])
        print(f"After the fact, not part of the run: the {len(rows)} rules over the same month. "
              f"{sum(r['hit'] for r in rows)} reached $1,000, {int((fin >= CASH).sum())} ended at $100 or more, "
              f"{int((fin < 10).sum())} ended under $10; median ${np.median(fin):.2f}.")
        for r in sorted(rows, key=lambda r: -r["final"]):
            print(f"  {r['key']:9} ${r['final']:9.2f}  {'reached' if r['hit'] else ''}")
        return 0
    show_run(json.loads(p.read_text()))
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("challenge2", help="the $100 challenge with currencies and crypto at leverage "
                                          "(docs/CHALLENGE.md)")
    p.add_argument("what", choices=("study", "run", "show", "after", "trades"))
    p.add_argument("--again", action="store_true", help="run again over a saved run (say why in the write-up)")
    p.add_argument("--no-limit", dest="open", action="store_true",
                   help="the third run: the declared rule with no target, all 30 days")
    p.set_defaults(fn=cmd)
