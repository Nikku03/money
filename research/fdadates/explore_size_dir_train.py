"""TRAIN-only exploration (decision dates 2011-2023): how big is the move across an FDA decision date, and does
anything public before it say which way?

    PYTHONPATH=. python research/fdadates/explore_size_dir_train.py > research/fdadates/explore_size_dir_train.log

Asked on 2026-11-30: "and what about predicting the move and direction of these upcoming sec filings?" U1a (PASS)
says the group of decision dates leans down. This asks, of each decision, (1) how big its move should be, and (2)
whether something known at the close before it tells its way better than the group's lean.

Events and windows as in explore_train.py and U1a: an event counts when its company has a ticker today with prices,
and its date was first named in a filing before session d-1. ``dec`` is the stock's return against SPY from the close
of d-1 to the close of d+1; ``value`` is the stock's own usual two-session return in that year less ``dec`` (U1a's
statistic; positive = fell more than usual).

What is known at the close of d-1, from the bank and the filings only:
  sd2     the stock's usual two-session move: the standard deviation of its daily return against SPY over the 250
          sessions to d-1, times sqrt(2)
  dv      its median dollar volume (close x volume) over the 60 sessions to d-1
  price   its close at d-1
  run20   its return against SPY over the 20 sessions to d-1, less its own usual 20 sessions that year
  prior   how many decision dates its company had before this one (in the library)
  words   from every 8-K naming this date filed before d-1: supplemental (sNDA, sBLA, supplemental), resubmission,
          priority review, advisory committee, extension (the date was extended)
  stale   days from the last filing naming the date to the date

Part 1, size: the decision's move in units of sd2, its quantiles overall and by dollar volume and kind; which
multiplier would have made a 68% and a 90% range, and how the stock's plain usual two-session range would have held.
Part 2, direction: for each trait, the mean value in its groups, by TRAIN half, and the rank correlation with value
per year. Nothing here is a finding; what holds in both halves may be declared and tested once on 2024-2026.
"""
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from brain import fdadates, shocks
from brain.bank import Bank

GAP = 40
evs = fdadates.load()
ments = fdadates.read_mentions()
by_key = defaultdict(list)
for m in ments:
    if m.get("date"):
        by_key[(m["cik"], m["date"])].append(m)
prior_dates = defaultdict(list)
for e in evs:
    prior_dates[e["cik"]].append(e["date"])

v = Bank().view()
mk = shocks.market(v)
cal = np.array([str(x) for x in mk[0]])
bclose = mk[1]
cal_year = np.array([c[:4] for c in cal])
train = [e for e in evs if "2011-01-01" <= e["date"] <= "2023-12-31" and e["t"]]

FLAGS = {
    "supplemental": ("sNDA", "sBLA", "supplemental", "Supplemental", "label expansion", "expanded indication"),
    "resubmission": ("resubmi", "Resubmi", "Class 2", "Class II", "complete response", "Complete Response"),
    "priority": ("priority review", "Priority Review"),
    "adcom": ("advisory committee", "Advisory Committee"),
    "extended": ("extend", "Extend"),
}

by_t = defaultdict(list)
for e in train:
    by_t[e["t"]].append(e)
rows, no_prices = [], 0
for t, es in sorted(by_t.items()):
    df = shocks._series(v, t)
    if df is None:
        no_prices += len(es)
        continue
    adj = shocks._aligned(df, "adjclose", cal)
    close = shocks._aligned(df, "close", cal)
    vol = shocks._aligned(df, "volume", cal)
    with np.errstate(all="ignore"):
        ex = np.log(adj / np.roll(adj, 1)) - np.log(bclose / np.roll(bclose, 1))
    ex[0] = np.nan
    ok = np.isfinite(ex)
    cum = np.cumsum(np.where(ok, ex, 0.0))
    dix = sorted({int(np.searchsorted(cal, e["date"])) for e in es})
    near = np.zeros(len(cal), bool)
    for d in dix:
        near[max(0, d - GAP):d + GAP] = True

    def span(a, b):
        if a < 1 or b >= len(cal) or b <= a or not ok[a + 1:b + 1].all():
            return None
        return float(np.exp(cum[b] - cum[a]) - 1)

    def own(year, w):
        xs = [span(i - w, i) for i in range(w, len(cal) - 1, w) if cal_year[i] == year and not near[i - w:i + 1].any()]
        xs = [x for x in xs if x is not None]
        return float(np.mean(xs)) if len(xs) >= 3 else None

    for e in es:
        d = int(np.searchsorted(cal, e["date"]))
        if d >= len(cal) - 2 or d < 260:
            continue
        known = int(np.searchsorted(cal, e["first"], side="right"))
        if known > d - 1:
            continue
        dec = span(d - 1, d + 1)
        o2 = own(cal_year[d], 2)
        if dec is None or o2 is None:
            continue
        past = ex[d - 250:d]
        past = past[np.isfinite(past)]
        if len(past) < 120:
            continue
        sd2 = float(np.std(past, ddof=1) * np.sqrt(2))
        dvs = (close[d - 60:d] * vol[d - 60:d])
        dvs = dvs[np.isfinite(dvs) & (dvs > 0)]
        dv = float(np.median(dvs)) if len(dvs) >= 20 else None
        r20 = span(d - 21, d - 1) if known <= d - 21 else None
        o20 = own(cal_year[d], 20)
        cutoff = cal[d - 1]
        text = " ".join(m["words"] for m in by_key[(e["cik"], e["date"])] if m["filed"] < cutoff)
        r = {"t": t, "date": e["date"], "year": e["date"][:4], "dec": dec, "own": o2, "value": o2 - dec,
             "logret": float(np.log1p(dec)), "sd2": sd2, "dv": dv, "price": float(close[d - 1]),
             "run20": (r20 - o20) if (r20 is not None and o20 is not None) else None,
             "prior": sum(1 for x in set(prior_dates[e["cik"]]) if x < cal[d - 1]),
             "stale": (date.fromisoformat(e["date"]) - date.fromisoformat(e["last"])).days}
        for k, words in FLAGS.items():
            r[k] = any(w in text for w in words)
        rows.append(r)

print(f"{len(train)} events 2011-2023 with a ticker today; {no_prices} without prices; {len(rows)} measured "
      f"(a year of prices before, the date named before d-1)")
halves = (("2011-2017", "2011", "2017"), ("2018-2023", "2018", "2023"), ("2011-2023", "2011", "2023"))


def sub(lo, hi):
    return [r for r in rows if lo <= r["year"] <= hi]


# ---------- Part 1: size ----------
print("\n1. SIZE: the decision's move (log, against SPY) in units of the stock's usual two-session move (sd2)")
for nm, lo, hi in halves:
    rs = sub(lo, hi)
    z = np.array([abs(r["logret"]) / r["sd2"] for r in rs])
    print(f"  {nm}: {len(rs)} events. |move|/sd2 quantiles: 50% {np.quantile(z, .5):.2f}, 68% {np.quantile(z, .68):.2f}, "
          f"90% {np.quantile(z, .90):.2f}, 95% {np.quantile(z, .95):.2f}. The usual range (1 sd2) held "
          f"{np.mean(z <= 1) * 100:.0f}%, (1.645 sd2) {np.mean(z <= 1.645) * 100:.0f}%")

rs = sub("2011", "2023")
dv = np.array([r["dv"] if r["dv"] else np.nan for r in rs])
print("\n  by median dollar volume over the 60 sessions before (2011-2023):")
for lab, a, b in (("under $5M a day", 0, 5e6), ("$5M-$50M", 5e6, 5e7), ("$50M-$500M", 5e7, 5e8), ("$500M+", 5e8, 1e15)):
    sel = [r for r in rs if r["dv"] and a <= r["dv"] < b]
    if len(sel) < 10:
        print(f"    {lab:<18} {len(sel)} events: too few")
        continue
    z = np.array([abs(r["logret"]) / r["sd2"] for r in sel])
    m = np.array([abs(r["logret"]) for r in sel])
    print(f"    {lab:<18} {len(sel):>3} events: |move| median {np.median(m) * 100:.1f}%, mean {m.mean() * 100:.1f}%; "
          f"in sd2 units 68% {np.quantile(z, .68):.2f}, 90% {np.quantile(z, .90):.2f}; median sd2 "
          f"{np.median([r['sd2'] for r in sel]) * 100:.1f}%")
for k in ("supplemental", "resubmission", "priority", "adcom", "extended"):
    for flag in (True, False):
        sel = [r for r in rs if r[k] == flag]
        z = np.array([abs(r["logret"]) / r["sd2"] for r in sel])
        print(f"    {k:<13}={str(flag):<5} {len(sel):>3} events: in sd2 units 68% {np.quantile(z, .68):.2f}, 90% "
              f"{np.quantile(z, .90):.2f}")
for lab, f in (("first decision", lambda r: r["prior"] == 0), ("had decisions before", lambda r: r["prior"] > 0)):
    sel = [r for r in rs if f(r)]
    z = np.array([abs(r["logret"]) / r["sd2"] for r in sel])
    print(f"    {lab:<19} {len(sel):>3} events: in sd2 units 68% {np.quantile(z, .68):.2f}, 90% {np.quantile(z, .90):.2f}")

# a fitted multiplier: log |move| on log sd2 and log dv, 2011-2017 fitted, 2018-2023 checked
print("\n  a range from TRAIN's first half, checked on its second half (k68, k90 multipliers of sd2):")
a_ = sub("2011", "2017")
b_ = sub("2018", "2023")
za = np.array([abs(r["logret"]) / r["sd2"] for r in a_])
zb = np.array([abs(r["logret"]) / r["sd2"] for r in b_])
k68, k90 = np.quantile(za, .68), np.quantile(za, .90)
print(f"    one multiplier: k68 {k68:.2f}, k90 {k90:.2f} from 2011-2017; on 2018-2023 held {np.mean(zb <= k68) * 100:.1f}% "
      f"and {np.mean(zb <= k90) * 100:.1f}%")


def bucket(r):
    if not r["dv"]:
        return None
    return 0 if r["dv"] < 5e6 else 1 if r["dv"] < 5e7 else 2


for lab, fit, chk in (("2011-2017 -> 2018-2023", a_, b_), ("2018-2023 -> 2011-2017", b_, a_)):
    ks = {}
    for bk in (0, 1, 2):
        z = np.array([abs(r["logret"]) / r["sd2"] for r in fit if bucket(r) == bk])
        ks[bk] = (np.quantile(z, .68), np.quantile(z, .90), len(z)) if len(z) >= 10 else None
    held68, held90, n = [], [], 0
    for r in chk:
        bk = bucket(r)
        if bk is None or ks.get(bk) is None:
            continue
        z = abs(r["logret"]) / r["sd2"]
        held68.append(z <= ks[bk][0])
        held90.append(z <= ks[bk][1])
    print(f"    by dollar volume ({lab}): multipliers " +
          ", ".join(f"[{['<$5M', '$5-50M', '$50M+'][b]}] {ks[b][0]:.2f}/{ks[b][1]:.2f} (n {ks[b][2]})"
                    for b in ks if ks[b]) +
          f"; held {np.mean(held68) * 100:.1f}% and {np.mean(held90) * 100:.1f}% of {len(held68)}")

# skew: the range's middle and its tails
rs = sub("2011", "2023")
lr = np.array([r["logret"] / r["sd2"] for r in rs])
print(f"\n  the move in sd2 units, signed (2011-2023): 5% {np.quantile(lr, .05):+.2f}, 16% {np.quantile(lr, .16):+.2f}, "
      f"50% {np.quantile(lr, .5):+.2f}, 84% {np.quantile(lr, .84):+.2f}, 95% {np.quantile(lr, .95):+.2f}")


# ---------- Part 2: direction ----------
def _ranks(a):
    a = np.asarray(a, float)
    o = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[o] = np.arange(len(a))
    for u in np.unique(a):                    # ties share their mean rank
        m = a == u
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def rank_corr(x, y):
    return float(np.corrcoef(_ranks(x), _ranks(y))[0, 1])


print("\n2. DIRECTION: value = own usual less the decision's move (positive = fell more than usual)")
traits = {
    "low dollar volume (<$5M)": lambda r: r["dv"] is not None and r["dv"] < 5e6,
    "dollar volume <$50M": lambda r: r["dv"] is not None and r["dv"] < 5e7,
    "price under $5": lambda r: r["price"] < 5,
    "first decision of the company": lambda r: r["prior"] == 0,
    "supplemental": lambda r: r["supplemental"],
    "resubmission": lambda r: r["resubmission"],
    "priority review": lambda r: r["priority"],
    "advisory committee named": lambda r: r["adcom"],
    "extended date": lambda r: r["extended"],
    "ran up 20 sessions (top third)": None,
    "high usual move (sd2 top third)": None,
    "date not repeated in 120 days": lambda r: r["stale"] > 120,
}
for nm, lo, hi in halves:
    rs = sub(lo, hi)
    run = np.array([r["run20"] for r in rs if r["run20"] is not None])
    hi_run = np.quantile(run, 2 / 3) if len(run) else np.inf
    hi_sd = np.quantile([r["sd2"] for r in rs], 2 / 3)
    print(f"\n  {nm}: {len(rs)} events, mean value {np.mean([r['value'] for r in rs]) * 100:+.2f}%")
    for k, f in traits.items():
        if k.startswith("ran up"):
            f = (lambda h: lambda r: r["run20"] is not None and r["run20"] >= h)(hi_run)
        if k.startswith("high usual"):
            f = (lambda h: lambda r: r["sd2"] >= h)(hi_sd)
        yes = np.array([r["value"] for r in rs if f(r)])
        no = np.array([r["value"] for r in rs if not f(r)])
        if len(yes) < 8 or len(no) < 8:
            print(f"    {k:<34} yes {len(yes)}, no {len(no)}: too few")
            continue
        se = np.sqrt(yes.var(ddof=1) / len(yes) + no.var(ddof=1) / len(no))
        print(f"    {k:<34} yes {len(yes):>3}: {yes.mean() * 100:+6.2f}% (median {np.median(yes) * 100:+.2f}%, fell "
              f"{np.mean(yes > 0) * 100:.0f}%) | no {len(no):>3}: {no.mean() * 100:+6.2f}% | diff "
              f"{(yes.mean() - no.mean()) * 100:+.2f} (t {(yes.mean() - no.mean()) / se:+.1f})")

print("\n  rank correlation with value, per year (2011-2023; years with 10+ events):")
for k, key, sgn in (("run20", "run20", 1), ("log dollar volume", "dv", 1), ("sd2", "sd2", 1), ("prior decisions", "prior", 1)):
    out = []
    for y in sorted({r["year"] for r in rows}):
        rs = [r for r in rows if r["year"] == y and r[key] is not None]
        if len(rs) < 10:
            continue
        out.append((y, rank_corr([np.log(r[key]) if key == "dv" else r[key] for r in rs], [r["value"] for r in rs]), len(rs)))
    c = np.array([x[1] for x in out])
    print(f"    {k:<18} mean {c.mean():+.3f} over {len(c)} years, positive in {int((c > 0).sum())}; " +
          " ".join(f"{y}:{v:+.2f}" for y, v, n in out))


# ---------- Part 3: what a declared test would see on TRAIN ----------
QS = np.array([0.05, 0.16, 0.5, 0.84, 0.95])


def pin(qv, y):
    return float(np.mean([max(q * (y - x), (q - 1) * (y - x)) for q, x in zip(QS, qv)]))


def quarter(d):
    return d[:4] + "Q" + str((int(d[5:7]) - 1) // 3 + 1)


def flip_p(m, n=20000, seed=5):
    rng = np.random.default_rng(seed)
    s = rng.choice([-1.0, 1.0], size=(n, len(m)))
    return float(np.mean((s * m).mean(1) >= m.mean()))


print("\n3. SIZE MODELS, fitted on one TRAIN half and scored on the other by pinball loss of the signed log move "
      "(quantiles 5/16/50/84/95%), against the stock's plain usual two-session range (normal, sd2):")


def model_q(fit, key):
    groups = defaultdict(list)
    for r in fit:
        groups[key(r)].append(r["logret"] / r["sd2"])
    allz = [r["logret"] / r["sd2"] for r in fit]
    return {g: np.quantile(z, QS) for g, z in groups.items() if len(z) >= 15}, np.quantile(allz, QS)


def dvb(r):
    return None if not r["dv"] else 0 if r["dv"] < 5e6 else 1 if r["dv"] < 5e7 else 2


keys = {"one multiplier": lambda r: 0, "dollar volume (3 groups)": dvb,
        "dollar volume x supplemental": lambda r: (dvb(r), r["supplemental"]),
        "dollar volume x first decision": lambda r: (dvb(r), r["prior"] == 0)}
NORM = np.array([-1.645, -1.0, 0.0, 1.0, 1.645])
for lab, fit, chk in (("2011-2017 -> 2018-2023", a_, b_), ("2018-2023 -> 2011-2017", b_, a_)):
    print(f"  {lab}:")
    base = {}
    for r in chk:
        base[id(r)] = pin(NORM * r["sd2"], r["logret"])
    for nm, key in keys.items():
        qs, allq = model_q(fit, key)
        loss, in68, in90, diffs = [], [], [], defaultdict(list)
        for r in chk:
            if r["dv"] is None:
                continue
            q = qs.get(key(r), allq) * r["sd2"]
            l_ = pin(q, r["logret"])
            loss.append(l_)
            in68.append(q[1] <= r["logret"] <= q[3])
            in90.append(q[0] <= r["logret"] <= q[4])
            diffs[r["date"][:7]].append(base[id(r)] - l_)
        m = np.array([np.mean(v) for v in diffs.values()])
        print(f"    {nm:<32} loss {np.mean(loss) * 100:.3f} vs usual-range {np.mean([base[id(r)] for r in chk if r['dv']]) * 100:.3f}; "
              f"by month better in {int((m > 0).sum())} of {len(m)} (p {flip_p(m):.4f}); held 68%: {np.mean(in68) * 100:.1f}%, "
              f"90%: {np.mean(in90) * 100:.1f}%")

print("\n4. DIRECTION by quarter: rank correlation of value with minus log dollar volume (smaller = expected to fall more)")
for nm, lo, hi in halves:
    by = defaultdict(list)
    for r in sub(lo, hi):
        if r["dv"]:
            by[quarter(r["date"])].append(r)
    cs = np.array([rank_corr([-np.log(r["dv"]) for r in v], [r["value"] for r in v]) for k, v in sorted(by.items())
                   if len(v) >= 5])
    print(f"  {nm}: {len(cs)} quarters with 5+ events, mean {cs.mean():+.3f}, positive in {int((cs > 0).sum())}, "
          f"sign-flip p {flip_p(cs):.4f}")
    by = defaultdict(list)
    for r in sub(lo, hi):
        if r["dv"]:
            by[quarter(r["date"])].append(r)
    for th, lab in ((5e6, "<$5M"), (5e7, "<$50M")):
        ds = []
        for k, v in sorted(by.items()):
            y = [r["value"] for r in v if r["dv"] < th]
            n = [r["value"] for r in v if r["dv"] >= th]
            if y and n:
                ds.append(np.mean(y) - np.mean(n))
        ds = np.array(ds)
        print(f"     quarters with both groups ({lab} vs the rest): {len(ds)}, mean gap {ds.mean() * 100:+.2f} points, "
              f"positive in {int((ds > 0).sum())}, sign-flip p {flip_p(ds):.4f}")
    rs = [r for r in sub(lo, hi) if r["dv"]]
    for lab, f in (("<$5M", lambda r: r["dv"] < 5e6), ("$5M-$50M", lambda r: 5e6 <= r["dv"] < 5e7),
                   ("$50M+", lambda r: r["dv"] >= 5e7)):
        sel = np.array([r["dec"] for r in rs if f(r)])
        print(f"     {lab:<9} {len(sel):>3} decisions: mean {sel.mean() * 100:+.2f}%, median {np.median(sel) * 100:+.2f}%, "
              f"rose {np.mean(sel > 0) * 100:.0f}%, fell 20%+ {np.mean(sel <= -.2) * 100:.0f}%, rose 20%+ "
              f"{np.mean(sel >= .2) * 100:.0f}%")

Path("var/fdadates").mkdir(parents=True, exist_ok=True)
Path("var/fdadates/train_rows.json").write_text(json.dumps(rows))
