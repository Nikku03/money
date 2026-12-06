"""The $100 challenge (docs/CHALLENGE.md): a blind, session-by-session paper replay of one month.

Asked for on 2026-12-06: "imagine you are living in 5 november 2026. its 9 am today. and i have just given you 100
dollars and told you to trade. target by end of month is 1000 dollars ... always live in present according to the
timeline provided and no cheating or peeking in future."

The agent that writes this already knows what November 2026 did (it worked through it), so it cannot make judgment
calls for those days without hindsight leaking in. The replay is therefore mechanical:

- **The clock.** Each morning's choice is made from the scan as it read at the previous close: the frozen W1 and S1
  models (fitted on 2011-2023) on prices up to that close. ``picks`` is handed that one row. Orders fill at that
  session's open; the book is marked at each close. ``tests/test_challenge.py`` checks that changing any later price
  changes no earlier trade.
- **The rule is chosen on earlier months only.** ``study`` runs every candidate rule over every 21-session window
  that ended on or before 2026-11-04 and counts how often $100 became $1,000. The candidates are the scan's own two
  lists (the likeliest 20%+ days by S1, the widest ranges by W1), held one to five names at a time. The winner is
  written into ``DECLARED`` and committed before ``run`` reads a single price after 2026-11-04.
- **Run once.** ``run`` replays 2026-11-05 to 2026-12-04 with ``DECLARED`` and saves what happened, whatever it is.

What it is and is not. The scan reads sizes, not directions (the fade and every direction test FAILED), so every
rule here is a lottery ticket bought where jumps are most frequent. With no edge in direction no rule can turn $100
into $1,000 more than about one time in ten, before costs: a fair bet that pays 10 for 1 wins one time in ten. The
study's own count is flattered: the lists hold only companies still listed in 2026. One month is one draw and says
nothing about skill. Paper only: nothing here trades.
"""
from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from brain import config, scan, scantrader, shocks
from brain.bank import Bank

START, END = "2026-11-05", "2026-12-04"     # the month: 21 sessions
KNOWN = "2026-11-04"                        # the last close known at 9 am on START; the study reads nothing later
STUDY_FROM = "2024-01-02"                   # the models were fitted on 2011-2023; the study uses what came after
SESSIONS = 21
CASH, TARGET = 100.0, 1000.0
MIN_PRICE = 1.0                             # a stock under $1 at the close is not bought (ticks, broker limits)
TICK = 0.005                                # a side costs at least half a cent a share
COSTS = scantrader.COSTS                    # a side, by dollar volume a day (the trader replay's table)
BAD_UP, BAD_DOWN = shocks.BAD_UP, shocks.BAD_DOWN   # a session beyond these is a data error, not a move


@dataclass(frozen=True)
class Rule:
    key: str
    by: str         # "chance": S1's chance of a 20%+ session; "half": W1's half range
    k: int          # names held, equal money in each new one
    keep: int       # a held name stays while it is among the ``keep`` highest (keep == k: re-picked every morning)

    @property
    def label(self) -> str:
        what = "likeliest 20%+ days (S1)" if self.by == "chance" else "widest ranges (W1)"
        hold = "re-picked every morning" if self.keep == self.k else f"kept while in the top {self.keep}"
        return f"the {self.k} {what}, {hold}"


CANDIDATES = tuple(Rule(f"{'S' if by == 'chance' else 'W'}{k}{'d' if keep == k else 'h'}", by, k, keep)
                   for by in ("chance", "half") for k in (1, 2, 3, 5) for keep in (k, max(3 * k, 5)))

# The rule for the month: set after the study was read, committed, then ``run`` is run once.
# Declared 2026-12-06 from research/challenge/study-2026-11.json (694 windows that ended by 2026-11-04). Three rules
# reached $1,000 equally often (S1h, S2d, S2h: 14 windows each, 2.0%, all of them one episode, SharpLink in late May
# 2025). The tie goes to the rule that most often reached $500 (S1h 3.6% against 2.6%) and $200 (11.8%): the one
# name the scan gives the highest chance of a 20%+ day, all the money in it, kept while it stays in the top five.
DECLARED: Rule | None = next(r for r in CANDIDATES if r.key == "S1h")


@dataclass
class Data:
    """Sessions (rows) by stocks (columns). Prices are total-return prices; NaN where there was no bar."""
    dates: np.ndarray       # (n,) "YYYY-MM-DD"
    names: list[str]
    open: np.ndarray
    close: np.ndarray
    raw_open: np.ndarray    # the quoted open, for the tick cost
    raw_close: np.ndarray
    has: np.ndarray
    dv: np.ndarray          # mean dollar volume over the last 20 sessions, at that close
    ok: np.ndarray          # tradable at that close by the scan's rule
    chance: np.ndarray      # S1's chance of a 20%+ session in the next five, read at that close
    half: np.ndarray        # W1's half range (2-in-3) for the next five sessions, read at that close


def s1_chances(part: dict, Z: np.ndarray) -> np.ndarray:
    """shocks.chances on a matrix whose columns are ``part['feats']``."""
    Z = np.clip(Z, part["lo"], part["hi"])
    X = np.column_stack([np.ones(len(Z)), (Z - np.array(part["mu"])) / np.array(part["sd"])])
    return 1 / (1 + np.exp(-np.clip(X @ np.array(part["w"]), -30, 30)))


def load(bank: Bank, tickers: list[str], first: str, last: str, log=print) -> Data:
    """Every session from the one before ``first`` to ``last``. Nothing after ``last`` is kept."""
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
    D = Data(dates=cal.astype(str), names=list(tickers), open=blank(), close=blank(), raw_open=blank(),
             raw_close=blank(), has=np.zeros((n, m), bool), dv=blank(), ok=np.zeros((n, m), bool), chance=blank(),
             half=blank())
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
                D.half[ok, j] = (q[:, 3] - q[:, 1]) / 2
                D.chance[ok, j] = s1_chances(part, Z[ok])
            D.ok[:, j] = ok
            cols = scantrader._frame_cols(shocks._series(v, t), cal)
            p = scantrader._prices(cols, {}, cal)
            D.open[:, j], D.close[:, j], D.has[:, j], D.dv[:, j] = p["open"], p["close"], p["has"], p["dv"]
            D.raw_open[:, j], D.raw_close[:, j] = cols["open"], cols["close"]
        if log:
            log(f"  {min(c + scan.CHUNK, m)}/{m} stocks loaded")
        del b, v
        gc.collect()
    return D


# ---------- the trader ----------
def picks(score: np.ndarray, ok: np.ndarray, price: np.ndarray, rule: Rule, held: list[int]) -> list[int]:
    """The names to hold this morning, from one close's row (the scan's list, the tradable flags, the closes).
    A held name stays while it is among the ``keep`` highest; the rest of the ``k`` places go to the highest."""
    elig = ok & np.isfinite(score) & (np.nan_to_num(price) >= MIN_PRICE)
    n = int(elig.sum())
    order = np.argsort(-np.where(elig, score, -np.inf), kind="mergesort")[:n]
    kept = set(order[:rule.keep].tolist())
    out = [i for i in held if i in kept][:rule.k]
    for i in order:
        if len(out) >= rule.k:
            break
        if int(i) not in out:
            out.append(int(i))
    return out


def cost_side(dv: float, raw_px: float) -> float:
    c = COSTS[-1][1]
    for floor, cost in reversed(COSTS):
        if np.nan_to_num(dv) >= floor:
            c = cost
    return float(max(c, TICK / raw_px)) if np.isfinite(raw_px) and raw_px > 0 else float(c)


def _bad(prev: float, px: float) -> bool:
    return bool(np.isfinite(prev) and np.isfinite(px) and prev > 0 and (px / prev - 1 > BAD_UP or px / prev - 1 < BAD_DOWN))


def simulate(D: Data, rule: Rule, start: int, end: int, cash: float = CASH, target: float = TARGET,
             diary: bool = False) -> dict:
    """Sessions ``start`` to ``end`` with ``rule``. Session d's choice reads row d-1 only; orders fill at d's open.
    Once a close marks the book at ``target`` or more, everything is sold at the next open and the money waits."""
    score = D.chance if rule.by == "chance" else D.half
    units: dict[int, float] = {}                # stock -> shares (of the total-return price)
    last: dict[int, float] = {}                 # stock -> its last price seen
    money, done, hit = float(cash), False, None
    nav, log, costs, errors = [], [], 0.0, []
    for d in range(start, end + 1):
        o, c = D.open[d], D.close[d]
        for i in list(units):                   # a gap beyond the data-error bounds is not counted
            if D.has[d, i] and _bad(last[i], o[i]):
                units[i] *= last[i] / o[i]
                errors.append((str(D.dates[d]), D.names[i], "open"))
        want = [] if done else picks(score[d - 1], D.ok[d - 1], D.raw_close[d - 1], rule, list(units))
        for i in list(units):
            if i not in want and D.has[d, i] and np.isfinite(o[i]) and o[i] > 0:
                cs = cost_side(D.dv[d - 1, i], D.raw_open[d, i])
                got = units.pop(i) * o[i]
                money += got * (1 - cs)
                costs += got * cs
                if diary:
                    log.append({"date": str(D.dates[d]), "do": "sell", "t": D.names[i], "money": round(got * (1 - cs), 2)})
        new = [i for i in want if i not in units and D.has[d, i] and np.isfinite(o[i]) and o[i] > 0]
        new = new[:max(rule.k - len(units), 0)]
        if new and money > 0:
            each = money / len(new)
            for i in new:
                cs = cost_side(D.dv[d - 1, i], D.raw_open[d, i])
                units[i] = each * (1 - cs) / o[i]
                last[i] = float(o[i])
                costs += each * cs
                if diary:
                    log.append({"date": str(D.dates[d]), "do": "buy", "t": D.names[i], "money": round(each, 2),
                                "chance": None if not np.isfinite(D.chance[d - 1, i]) else round(float(D.chance[d - 1, i]), 3),
                                "half": None if not np.isfinite(D.half[d - 1, i]) else round(float(D.half[d - 1, i]), 3)})
            money = 0.0
        value = money
        for i in units:
            if D.has[d, i] and np.isfinite(c[i]) and c[i] > 0:
                px = float(o[i]) if np.isfinite(o[i]) and o[i] > 0 else last[i]
                if _bad(px, c[i]):
                    units[i] *= px / c[i]
                    errors.append((str(D.dates[d]), D.names[i], "close"))
                if diary:
                    log.append({"date": str(D.dates[d]), "do": "hold", "t": D.names[i],
                                "day": round(float(units[i] * c[i] / (units[i] * last[i]) - 1), 4) if last[i] > 0 else None})
                last[i] = float(c[i])
            value += units[i] * last[i]
        nav.append(value)
        if diary:
            log.append({"date": str(D.dates[d]), "do": "close", "value": round(value, 2)})
        if not done and value >= target:
            done, hit = True, str(D.dates[d])
    final = money
    for i, u in units.items():                  # the last close: everything sold, with its cost
        cs = cost_side(D.dv[end, i], D.raw_close[end, i])
        final += u * last[i] * (1 - cs)
        costs += u * last[i] * cs
    return {"final": float(final), "nav": [float(x) for x in nav], "hit": hit, "costs": float(costs),
            "errors": errors, "log": log}


# ---------- the study: earlier months only ----------
def study(D: Data, rules=CANDIDATES, n: int = SESSIONS, first: str = STUDY_FROM) -> list[dict]:
    """Every rule over every ``n``-session window of ``D`` that starts on or after ``first``."""
    lo = max(int(np.searchsorted(D.dates, first)), 1)
    starts = list(range(lo, len(D.dates) - n + 1))
    out = []
    for r in rules:
        fin = np.array([simulate(D, r, s, s + n - 1)["final"] for s in starts])
        apart = fin[::n]                         # windows that do not overlap
        out.append({"key": r.key, "label": r.label, "windows": len(fin), "apart": len(apart),
                    "first": str(D.dates[starts[0]]), "last": str(D.dates[starts[-1] + n - 1]),
                    "hit": float((fin >= TARGET).mean()), "hit_apart": int((apart >= TARGET).sum()),
                    "x5": float((fin >= 5 * CASH).mean()), "x2": float((fin >= 2 * CASH).mean()),
                    "median": float(np.median(fin)), "mean": float(fin.mean()),
                    "half_lost": float((fin < CASH / 2).mean()), "best": float(fin.max()), "worst": float(fin.min())})
    return out


def show_study(rows: list[dict]) -> None:
    r0 = rows[0]
    print(f"The study: every 21-session window from {r0['first']} to {r0['last']} ({r0['windows']} windows, "
          f"{r0['apart']} that do not overlap). $100 at the start of each.")
    print(f"{'rule':6} {'reached $1,000':>15} {'apart':>6} {'$500+':>7} {'$200+':>7} {'median':>8} {'mean':>8} "
          f"{'under $50':>10} {'best':>9}")
    for r in rows:
        print(f"{r['key']:6} {r['hit']:15.1%} {r['hit_apart']:6d} {r['x5']:7.1%} {r['x2']:7.1%} {r['median']:8.0f} "
              f"{r['mean']:8.0f} {r['half_lost']:10.1%} {r['best']:9.0f}")
    for r in rows:
        print(f"  {r['key']}: {r['label']}")
    print("Flattered: the lists hold only companies still listed in 2026. Windows overlap, so the shares are not "
          "independent readings.")


def out_dir() -> Path:
    p = config.ROOT / "research" / "challenge"
    p.mkdir(parents=True, exist_ok=True)
    return p


def show_run(res: dict) -> None:
    print(f"The $100 challenge, {res['first']} to {res['last']} ({res['sessions']} sessions). Rule {res['rule']}: "
          f"{res['label']}.")
    day = None
    for e in res["log"]:
        if e["date"] != day:
            day = e["date"]
            print(day)
        if e["do"] == "buy":
            ch = "" if e.get("chance") is None else f", chance of a 20%+ day {e['chance']:.1%}"
            print(f"  9:30 buy  {e['t']:6} ${e['money']:.2f}{ch}")
        elif e["do"] == "sell":
            print(f"  9:30 sell {e['t']:6} ${e['money']:.2f}")
        elif e["do"] == "hold" and e.get("day") is not None:
            print(f"       {e['t']:6} {e['day']:+.1%} since the last mark")
        elif e["do"] == "close":
            print(f"  close: ${e['value']:.2f}")
    print(f"End: ${res['final']:.2f} from ${CASH:.0f} (target ${TARGET:.0f}; costs paid ${res['costs']:.2f})."
          + (f" The target was reached at the close of {res['hit']}." if res["hit"] else " The target was not reached."))
    if res["errors"]:
        print("Sessions not counted as moves (beyond the data-error bounds): "
              + "; ".join(f"{t} {d} ({w})" for d, t, w in res["errors"]))
    print("One month is one draw: it says nothing about skill. Paper only.")


def cmd(a) -> int:
    bank = Bank()
    tickers = scan.scan_tickers()
    if a.what == "study":
        D = load(bank, tickers, STUDY_FROM, KNOWN)
        assert str(D.dates[-1]) <= KNOWN
        rows = study(D)
        show_study(rows)
        (out_dir() / "study-2026-11.json").write_text(json.dumps({"known": KNOWN, "rows": rows}, indent=1))
        return 0
    if a.what == "run":
        if DECLARED is None:
            raise SystemExit("no rule declared: read the study, set challenge.DECLARED, commit, then run")
        p = out_dir() / "run-2026-11.json"
        if p.exists() and not a.again:
            raise SystemExit(f"already run once: {p} (python -m brain challenge show)")
        D = load(bank, tickers, START, END)
        s = int(np.searchsorted(D.dates, START))
        r = simulate(D, DECLARED, s, len(D.dates) - 1, diary=True)
        res = {"first": str(D.dates[s]), "last": str(D.dates[-1]), "sessions": len(D.dates) - s, "rule": DECLARED.key,
               "label": DECLARED.label, "w1_sha": scan.model_sha(), "s1_sha": shocks.model_sha(), **r}
        p.write_text(json.dumps(res, indent=1))
        show_run(res)
        return 0
    p = out_dir() / "run-2026-11.json"
    if not p.exists():
        raise SystemExit("not run yet")
    show_run(json.loads(p.read_text()))
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("challenge", help="the $100 challenge: a blind paper replay of one month (docs/CHALLENGE.md)")
    p.add_argument("what", choices=("study", "run", "show"))
    p.add_argument("--again", action="store_true", help="run again over a saved run (say why in the write-up)")
    p.set_defaults(fn=cmd)
