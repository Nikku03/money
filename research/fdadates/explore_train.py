"""TRAIN-only exploration (decision dates 2011-2023): what do stocks do before, on and after an FDA decision date
the company had announced?

    PYTHONPATH=. python research/fdadates/explore_train.py > research/fdadates/explore_train.log

Asked on 2026-11-30: "how can we pin point to a stock or series of stocks and in which way?" A decision date is
known ahead, so the stock and the day can be named; this asks whether the way can.

Events: ``brain fdadates build`` (one a company and a date, from its 8-Ks). An event counts when its company has a
ticker today with prices in the bank, and its date was first named in a filing at least WIN sessions before it.
Sessions are counted on SPY's calendar; ``d`` is the first session on or after the decision date. Every return is
the stock's against SPY:
  run-up    close of d-WIN to close of d-1   (WIN = 20, 10, 5): bought when the date was already public
  decision  close of d-1 to close of d+1     (the FDA often acts on the day, after the close, or the morning after)
  after     close of d+1 to close of d+21
Each event's window is set against the same stock's own windows of the same length in the same calendar year
that lie at least 40 sessions from any of its decision dates: the "own" control. Survivors of biotech have risen
more than the market on average, so a run-up is a finding only if it beats the stock's own usual window.

Printed for 2011-2017 and 2018-2023 separately, then together: count, mean, median, share above zero, and the mean
of event less own control with its t. Section 3 counts what is missing: events with no ticker today (bought,
delisted or failed), which no test on this bank can see.
"""
import json
from collections import defaultdict
from datetime import date

import numpy as np

from brain import fdadates, shocks
from brain.bank import Bank

WIN = (20, 10, 5)
GAP = 40
evs = fdadates.load()
v = Bank().view()
mk = shocks.market(v)
cal = np.array([str(x) for x in mk[0]])
bclose = mk[1]
print(f"{len(evs)} dated events of {len({e['cik'] for e in evs})} companies in the library")
train = [e for e in evs if "2011-01-01" <= e["date"] <= "2023-12-31"]
print(f"{len(train)} with a decision date 2011-2023; {sum(1 for e in train if not e['t'])} of them have no ticker today")

by_t = defaultdict(list)
for e in train:
    if e["t"]:
        by_t[e["t"]].append(e)
rows, no_prices = [], 0
for t, es in sorted(by_t.items()):
    df = shocks._series(v, t)
    if df is None:
        no_prices += len(es)
        continue
    adj = shocks._aligned(df, "adjclose", cal)
    with np.errstate(all="ignore"):
        ex = np.log(adj / np.roll(adj, 1)) - np.log(bclose / np.roll(bclose, 1))
    ex[0] = np.nan
    cum = np.nancumsum(np.where(np.isfinite(ex), ex, 0.0))
    ok = np.isfinite(ex)
    dix = sorted({int(np.searchsorted(cal, e["date"])) for e in es})
    near = np.zeros(len(cal), bool)
    for d in dix:
        near[max(0, d - GAP):d + GAP] = True

    def span(a, b):
        if a < 1 or b >= len(cal) or not ok[a + 1:b + 1].all():
            return None
        return float(np.exp(cum[b] - cum[a]) - 1)

    for e in es:
        d = int(np.searchsorted(cal, e["date"]))
        if d >= len(cal) - 22 or d < 61:
            continue
        known = int(np.searchsorted(cal, e["first"], side="right"))       # the session after the filing day
        r = {"t": t, "date": e["date"], "year": e["date"][:4], "known_before": d - known}
        for w in WIN:
            r[f"run{w}"] = span(d - 1 - w, d - 1) if known <= d - 1 - w else None
            yr = cal[d][:4]
            starts = [i for i in range(w, len(cal) - 1, w) if cal[i][:4] == yr and not near[i - w:i + 1].any()]
            own = [span(i - w, i) for i in starts]
            own = [x for x in own if x is not None]
            r[f"own{w}"] = float(np.mean(own)) if len(own) >= 3 else None
        r["dec"] = span(d - 1, d + 1)
        r["after"] = span(d + 1, d + 21)
        starts = [i for i in range(2, len(cal) - 1, 2) if cal[i][:4] == cal[d][:4] and not near[i - 2:i + 1].any()]
        own = [x for x in (span(i - 2, i) for i in starts) if x is not None]
        r["own_dec"] = float(np.mean(own)) if len(own) >= 3 else None
        starts = [i for i in range(20, len(cal) - 1, 20) if cal[i][:4] == cal[d][:4] and not near[i - 20:i + 1].any()]
        own = [x for x in (span(i - 20, i) for i in starts) if x is not None]
        r["own_after"] = float(np.mean(own)) if len(own) >= 3 else None
        rows.append(r)
print(f"{len(rows)} events with prices; {no_prices} events of tickers without prices in the bank")


def line(name, key, own, rs):
    x = np.array([r[key] for r in rs if r[key] is not None and r[own] is not None])
    o = np.array([r[own] for r in rs if r[key] is not None and r[own] is not None])
    if len(x) < 10:
        return f"  {name:<34} too few ({len(x)})"
    d = x - o
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return (f"  {name:<34} {len(x):>4} events: mean {x.mean() * 100:+.2f}%, median {np.median(x) * 100:+.2f}%, "
            f"above zero {np.mean(x > 0) * 100:.0f}%; the stock's own usual window {o.mean() * 100:+.2f}%; "
            f"event less own {d.mean() * 100:+.2f}% (t {t:+.1f}, median {np.median(d) * 100:+.2f}%)")


for nm, lo, hi in (("2011-2017", "2011", "2017"), ("2018-2023", "2018", "2023"), ("2011-2023", "2011", "2023")):
    rs = [r for r in rows if lo <= r["year"] <= hi]
    print(f"\n{nm}: {len(rs)} events of {len({r['t'] for r in rs})} stocks")
    for w in WIN:
        print(line(f"run-up, the last {w} sessions", f"run{w}", f"own{w}", rs))
    print(line("decision, the day before to after", "dec", "own_dec", rs))
    print(line("after, the next 20 sessions", "after", "own_after", rs))
    dec = np.array([r["dec"] for r in rs if r["dec"] is not None])
    if len(dec) >= 10:
        print(f"  decision window spread: 5% {np.quantile(dec, .05) * 100:+.1f}%, 25% {np.quantile(dec, .25) * 100:+.1f}%, "
              f"75% {np.quantile(dec, .75) * 100:+.1f}%, 95% {np.quantile(dec, .95) * 100:+.1f}%; a fall of 20%+ in "
              f"{np.mean(dec <= -.2) * 100:.0f}%, a rise of 20%+ in {np.mean(dec >= .2) * 100:.0f}%")

print("\n3. What the bank cannot see")
print(f"  of {len(train)} events 2011-2023, {sum(1 for e in train if not e['t'])} belong to companies with no ticker "
      f"today and {no_prices} to tickers with no prices in the bank; {len(rows)} are measured here")
