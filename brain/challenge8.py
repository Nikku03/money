"""The eighth run: the seventh run's quantum routine on a group of companies that depend on each other.

Asked for on 2026-12-15, after the seventh run lost on fifty unrelated small caps ($446.34 from $500): "This time
pick a dependent ecosystem group of stocks".

  the group          picked by a rule, not by taste: the research universe's annual reports name their large
                     customers (``brain/customers.py``, reader 5). Take every report filed by 2026-10-30 and the
                     links alive at that close (a supplier and the listed customer it names); join companies
                     that a link ties, directly or through others; the largest such group is the ecosystem
                     (ties: more links, then the alphabet). ``python -m brain challenge8 group`` writes it to
                     ``universe/us_ecosystem8.json`` with its links. It came out as Walmart and the companies
                     that sell to it: 24 companies, 25 links, 16 of them naming Walmart. One (Ingram Micro, listed
                     in October 2024) is not in the research universe and is left out: 23 stocks on the menu.
  the routine        the seventh run's, unchanged (``brain/qpick.py``, ``brain/challenge7.py``): one qubit a
                     stock, every mix of 5 equally likely, 3 layers, 100 readings, the best by the score held;
                     simulated exactly; score = (1 - w) x the five's risk over 250 sessions - w x a reading.
                     33,649 mixes of 5 of 23. The angles are fitted again for this menu on closes of 2022-07 to
                     2023-12 and frozen (``research/challenge/angles8.json``, committed before the study).
  the reading        a network of the sixth run's kind (table size 4, learning ``how``) reading the fifth run's
                     thirteen (price and volume, the scan's two, the market's mood), fitted before each month on
                     one reading a week of all 741 research-universe companies since 2021-07. The wider readings
                     (accounts, insiders, short interest and the rest) were collected for the small caps only and
                     had not helped there (E1, E2), so they are not collected again.
  the trader, the candidates, the order of choice
                     the seventh run's, unchanged: every fifth open, five names, a fifth of the account in each, a
                     floor 10% under the start; w = 0, 0.25, 0.5, 0.75; worst study month no lower than $425,
                     then the highest mean month-end, cash if that mean is not above $500.
  one repair         the seventh run's draws came from a stream keyed by the weight's place in the list being
                     run (its flaw). Here the stream is keyed by the weight itself, so a weight run alone draws
                     what it draws among the others.
  beside it          not candidates, for each w: the exact best mix, greedy, the best of 100 blind tries, the
                     smallest machine (1 layer, 1 reading). And cash, SPY held, the group held in equal parts,
                     the five highest readings (the sixth run's kind of rule).

Readings fixed before the study was run (2026-12-15):
  R1-R6  the seventh run's, word for word, with "the group held" where it says "the fifty held".
  R7  how tied the group is (no outcome read): at each trading close of the study, the tie (the correlation of
      daily moves over the 250 sessions before) between two stocks of the group: the mean over all pairs, over
      linked pairs (one names the other as a customer), over pairs that name the same customer, and over the
      other pairs; beside the mean over all pairs of the seventh run's fifty small caps at the same closes.
      Medians over the closes.
  R8  does one's move carry to the other: at each trading close and each link, the customer's move over the last
      five sessions and the supplier's trade over the next five (the open after the close to the open five
      sessions on), each against the group's mean. The supplier's trade, signed by whether its customer had just
      beaten the group: the mean over links at each close; then the mean over closes, the closes above zero, a
      two-sided sign test. And the other way round (the supplier's last five sessions, the customer's next).
      C1b (FAIL in research/RESULTS.md) already found that a supplier's next five sessions did not follow its
      customer's report-day move.

What the agent knew when it drew this up: all the fifth, sixth and seventh runs showed (November 2026 fell: SPY
held ended at $482.05 from $500; the readings' picks lost). The rule (the largest connected group) was set before
the graph was drawn; the agent then saw the names of the five largest groups (Walmart's 24; telephone carriers
and tower builders 11; aircraft and defence 11; drug makers and wholesalers 9; Apple's chip makers 6). From its
training, which ends in mid-2026, it knows roughly how such well-known companies did in 2024 and 2025: packaged
food and household names lagged the market while Walmart and Amazon rose. It cannot unknow that, but no choice
here hangs on it. It has looked at no price of the group in this repo for any date. An earlier session of the
market thread read news of Walmart's November 19 report; it was not opened here. The group is a defensive one:
in a falling month such stocks usually fall less than small caps, so set it beside the group held, never beside
the earlier runs' small caps. The group is a 2026 list (who names whom in the latest reports, among companies
listed today) used for 2024-2026: it flatters as the survivors' lists did. The honest expectation is the seventh
run's: the search works, is not needed (33,649 mixes), and finds no direction. One month is one draw. Paper only:
nothing here places an order, and nothing here runs on a real quantum computer.

Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1:
  python -m brain customers read --broad   the latest annual reports' customer sentences (SEC)
  python -m brain challenge8 group         the ecosystem by the rule, written to universe/us_ecosystem8.json
  python -m brain challenge8 data          prices and the thirteen readings to 2026-10-30 (--run: to 2026-11-30)
  python -m brain challenge8 angles        fit and freeze the angles (closes of 2022-07 to 2023-12)
  python -m brain challenge8 study         months to 2026-10 only; R1-R8; reads nothing after 2026-10-30
  python -m brain challenge8 run           November, once, with DECLARED
  python -m brain challenge8 show | after | gates
"""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from brain import challenge, config
from brain import challenge5 as c5
from brain import challenge6 as c6
from brain import challenge7 as c7
from brain.bank import Bank

START, END, KNOWN, LEARN_FROM = c6.START, c6.END, c6.KNOWN, c6.LEARN_FROM
CASH, H, K = c5.CASH, c5.H, c7.K
READER = ("T4", "PM", "how")                    # the network, the fifth run's thirteen readings, how much
HELD = ("SPY",)
MENU, RULE = "the group", "the five highest readings"
TITLE, WHAT = "The eighth run", "23 companies that sell to one another (Walmart's group)"
CANDIDATES = c7.CANDIDATES
# Set after the study (research/challenge/study8-2026-11.json), before November is run: by the declared order, the
# risk-only score (mean month-end $503.07, median $495.87, worst $470.01; then Q-w25 $502.68, Q-w75 $502.07,
# Q-w50 $501.90). The group held ended a study month at a mean $502.42: the choice is the best of four by 65 cents.
DECLARED: str | None = "Q-w00"


def group_path() -> Path:
    return config.ROOT / "universe" / "us_ecosystem8.json"


def broad() -> list[str]:
    from brain import universe
    return list(json.loads(universe.BROAD.read_text())["tickers"])


# ---------- the group, by the rule ----------
def alive(rows: list[dict], day: str = KNOWN) -> list[tuple[str, str]]:
    """(supplier, customer) for every link alive at the close of ``day``, from reports filed by then."""
    from brain import customers as cu
    rows = [r for r in rows if r["filed"] <= day]
    return sorted({(x["s"], x["c"]) for x in cu.links(rows) if x["known_at"][:10] <= day < x["until"][:10]})


def groups(pairs) -> list[list[str]]:
    """Companies joined by links, directly or through others: the largest first (ties: more links, the alphabet)."""
    adj = defaultdict(set)
    for s, c in pairs:
        adj[s].add(c)
        adj[c].add(s)
    seen, out = set(), []
    for v in sorted(adj):
        if v in seen:
            continue
        stack, comp = [v], set()
        while stack:
            u = stack.pop()
            if u not in comp:
                comp.add(u)
                stack.extend(adj[u] - comp)
        seen |= comp
        out.append(sorted(comp))
    n_links = lambda comp: sum(s in comp for s, c in pairs)                    # noqa: E731
    return sorted(out, key=lambda comp: (-len(comp), -n_links(set(comp)), comp))


def build_group(bank: Bank) -> dict:
    from brain import customers as cu
    names = broad()
    rows = [r for r in cu.build(bank, names, history=True) if r["filed"] <= KNOWN]
    pairs = alive(rows)
    gs = groups(pairs)
    top = set(gs[0])
    inside = [[s, c] for s, c in pairs if s in top]
    named = defaultdict(int)
    for s, c in inside:
        named[c] += 1
    return {"rule": "the largest group of companies joined by named-customer links alive at the close of as_of, "
                    "from the research universe's annual reports filed by then (brain/customers.py)",
            "as_of": KNOWN, "reader": cu.READER, "reports": len(rows), "links_alive": len(pairs),
            "group_sizes": [len(g) for g in gs], "next_groups": gs[1:5], "members": gs[0],
            "tickers": [t for t in gs[0] if t in set(names)],
            "left_out": {t: "not in the research universe" for t in gs[0] if t not in set(names)},
            "links": inside, "named_as_customer": dict(sorted(named.items(), key=lambda kv: (-kv[1], kv[0])))}


def group() -> dict:
    p = group_path()
    if not p.exists():
        raise SystemExit("no group yet: python -m brain customers read --broad, then python -m brain challenge8 group")
    return json.loads(p.read_text())


def show_group(g: dict) -> None:
    print(f"The ecosystem, by the rule: {g['rule']}.")
    print(f"As of {g['as_of']}: {g['reports']} reports, {g['links_alive']} links alive, groups of "
          f"{', '.join(str(n) for n in g['group_sizes'][:8])}, ...")
    print(f"The largest: {len(g['members'])} companies, {len(g['links'])} links. Most named as a customer: "
          + ", ".join(f"{c} ({n})" for c, n in list(g["named_as_customer"].items())[:6]))
    print("  on the menu: " + " ".join(g["tickers"]))
    for t, why in g["left_out"].items():
        print(f"  left out: {t} ({why})")
    print("  links (supplier > the customer it names): " + ", ".join(f"{s}>{c}" for s, c in g["links"]))


# ---------- the data ----------
@dataclass
class Data8:
    d5: c5.Data5
    menu: np.ndarray    # (names,) bool: the group

    @property
    def base(self) -> challenge.Data:
        return self.d5.base


def load(bank: Bank, last: str, log=print) -> Data8:
    """Prices, the frame, the scan's two and the mood for the research universe as the fifth run loads them. HELD
    is kept for its prices only: never tradable, never learned from."""
    names = broad()
    D = c5.load(bank, [*names, *HELD], LEARN_FROM, last, log=log)
    D.base.ok[:, len(names):] = False
    chosen = set(group()["tickers"])
    return Data8(D, np.array([t in chosen for t in D.base.names]))


def _cache(last: str) -> Path:
    p = config.home() / "challenge8"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"data-{LEARN_FROM}-{last}.npz"


def cached(bank: Bank, last: str, log=print, build: bool = True) -> Data8:
    p = _cache(last)
    chosen = set(group()["tickers"])
    if p.exists():
        z = np.load(p, allow_pickle=False)
        B = challenge.Data(dates=z["dates"], names=list(z["names"]), **{k: z[k] for k in (
            "open", "close", "raw_open", "raw_close", "has", "dv", "ok", "chance", "half")})
        return Data8(c5.Data5(B, {k: z["f_" + k] for k in c5.FRAME}, {k: z["m_" + k] for k in ("vix", "mkt5", "mkt20")}),
                     np.array([t in chosen for t in B.names]))
    if not build:
        raise SystemExit(f"no readings to {last}: python -m brain challenge8 data")
    D = load(bank, last, log=log)
    B = D.base
    np.savez(p, dates=B.dates, names=np.array(B.names), open=B.open, close=B.close, raw_open=B.raw_open,
             raw_close=B.raw_close, has=B.has, dv=B.dv, ok=B.ok, chance=B.chance, half=B.half,
             **{"f_" + k: a for k, a in D.d5.feat.items()}, **{"m_" + k: a for k, a in D.d5.mood.items()})
    return D


def inputs(D: Data8) -> np.ndarray:
    """(sessions, names, 13) in [0, 1]: the fifth run's readings, ranked among that close's tradable names."""
    return c5.inputs(D.d5)


# ---------- R7, R8: the dependence ----------
def _mean_tie(B: challenge.Data, r: int, cols: np.ndarray) -> np.ndarray | None:
    m = c7.moves(B, r, cols, c7.LOOK)
    keep = np.isfinite(m).sum(0) >= c7.NEED
    if keep.sum() < 3:
        return None
    C = c7.risk(m[:, keep], 0.0)
    sd = np.sqrt(np.diag(C))
    rho = np.full((len(cols), len(cols)), np.nan)
    rho[np.ix_(keep, keep)] = C / np.outer(np.where(sd > 0, sd, np.nan), np.where(sd > 0, sd, np.nan))
    return rho


def ties(D: Data8, rows, links, other: tuple[challenge.Data, np.ndarray] | None = None) -> dict:
    """R7. ``links``: (supplier, customer) names. ``other``: another menu (its prices and mask) for comparison."""
    B = D.base
    at = {t: j for j, t in enumerate(B.names)}
    cols = np.flatnonzero(D.menu)
    pos = {int(j): i for i, j in enumerate(cols)}
    linked = {tuple(sorted((pos[at[s]], pos[at[c]]))) for s, c in links if s in at and c in at and at[s] in pos and at[c] in pos}
    by_c = defaultdict(set)
    for s, c in links:
        if s in at and at[s] in pos:
            by_c[c].add(pos[at[s]])
    sibs = {tuple(sorted((a, b))) for v in by_c.values() for a in v for b in v if a < b} - linked
    iu = [(a, b) for a in range(len(cols)) for b in range(a + 1, len(cols))]
    out = {"all": [], "linked": [], "same customer": [], "other pairs": [], "the fifty": [],
           "pairs": {"all": len(iu), "linked": len(linked), "same customer": len(sibs),
                     "other pairs": len(iu) - len(linked) - len(sibs)}}
    odates = {str(d): i for i, d in enumerate(other[0].dates)} if other else {}
    for r in rows:
        rho = _mean_tie(B, r, cols)
        if rho is None:
            continue
        get = lambda ps: float(np.nanmean([rho[a, b] for a, b in ps])) if ps else float("nan")   # noqa: E731
        out["all"].append(get(iu))
        out["linked"].append(get(sorted(linked)))
        out["same customer"].append(get(sorted(sibs)))
        out["other pairs"].append(get([p for p in iu if p not in linked and p not in sibs]))
        ro = odates.get(str(B.dates[r]))
        if other and ro is not None and ro >= c7.LOOK:
            oc = np.flatnonzero(other[1] & other[0].ok[ro])
            rf = _mean_tie(other[0], ro, oc)
            if rf is not None:
                out["the fifty"].append(float(np.nanmean(rf[np.triu_indices(len(oc), 1)])))
    return out


def follow(D: Data8, tr: np.ndarray, rows, links) -> dict:
    """R8. At each close: over the links, the supplier's next trade against the group's, signed by whether its
    customer had just beaten the group over the last five sessions; and the other way round."""
    B = D.base
    at = {t: j for j, t in enumerate(B.names)}
    cols = np.flatnonzero(D.menu)
    ls = [(at[s], at[c]) for s, c in links if s in at and c in at and D.menu[at[s]] and D.menu[at[c]]]
    down, up = [], []
    for r in rows:
        if r < H:
            continue
        with np.errstate(all="ignore"):
            past = np.where(B.has[r] & B.has[r - H], B.close[r] / B.close[r - H] - 1, np.nan)
        nxt = tr[r]
        ok = np.isfinite(past[cols]) & np.isfinite(nxt[cols]) & B.ok[r, cols]
        if ok.sum() < 5:
            continue
        pm, nm = float(past[cols][ok].mean()), float(nxt[cols][ok].mean())
        a = [np.sign(past[c] - pm) * (nxt[s] - nm) for s, c in ls if np.isfinite(past[c]) and np.isfinite(nxt[s])]
        b = [np.sign(past[s] - pm) * (nxt[c] - nm) for s, c in ls if np.isfinite(past[s]) and np.isfinite(nxt[c])]
        if a and b:
            down.append(float(np.mean(a)))
            up.append(float(np.mean(b)))
    return {"links": len(ls), "customer then supplier": down, "supplier then customer": up}


# ---------- the study: earlier months only ----------
_G: dict = {}


def _one_month(job):
    mth, s, e = job
    D, X, tr = _G["D"], _G["X"], _G["tr"]
    res = c7.month_run(D, X, tr, s, e, _G["angles"], seeds=(c7.SEED, *c7.SEEDS), stats=True, outcomes=True,
                       spec=READER, by_weight=True)
    held = {"SPY": c5.hold(D.base, "SPY", s, e), MENU: c6.hold_all(D.base, D.menu, s, e), RULE: res["six"]}
    return mth, {k_: (v["final"], v["low"], v["costs"]) for k_, v in res["combos"].items()}, res["mornings"], held


def study(D: Data8, angles: dict, jobs: int = 1, log=print, fifty: tuple | None = None) -> dict:
    X, tr = inputs(D), c5.trade_returns(D.base)
    ms = c7.months(D.base.dates)
    _G.update(D=D, X=X, tr=tr, angles=angles["angles"])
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
    st = c7.summary(got, str(D.base.dates[-1]), angles, ("SPY", MENU, RULE), int(D.menu.sum()))
    rows = [d - 1 for _, s, e in ms for d in range(s, e + 1, H)]
    links = group()["links"]
    st.update(title=TITLE, menu=MENU, rule=RULE, stocks=int(D.menu.sum()), ties=ties(D, rows, links, fifty),
              follow=follow(D, tr, rows, links))
    return st


def choose(rows: list[dict]) -> str:
    return c7.choose(rows)


def _two_sided(a) -> str:
    from scipy.stats import binomtest
    a = np.array([x for x in a if np.isfinite(x)], float)
    up = int((a > 0).sum())
    return (f"mean {a.mean():+.3%}, above zero at {up} of {len(a)} closes "
            f"(two-sided sign test p {binomtest(up, len(a), 0.5).pvalue:.2f})")


def show_study(st: dict) -> None:
    c7.show_study(st)
    t = st["ties"]
    med = lambda k: float(np.nanmedian(t[k])) if t[k] else float("nan")        # noqa: E731
    print("R7  how tied the group is (the correlation of two stocks' daily moves over 250 sessions; medians over the closes):")
    print(f"  all {t['pairs']['all']} pairs of the group {med('all'):+.2f}; the {t['pairs']['linked']} linked pairs "
          f"{med('linked'):+.2f}; the {t['pairs']['same customer']} pairs that name the same customer "
          f"{med('same customer'):+.2f}; the other {t['pairs']['other pairs']} pairs {med('other pairs'):+.2f}")
    if t["the fifty"]:
        print(f"  the seventh run's fifty small caps, all pairs: {med('the fifty'):+.2f}")
    f = st["follow"]
    print(f"R8  does one's move carry to the other ({f['links']} links on the menu):")
    print(f"  the supplier's next five sessions against the group's, signed by its customer's last five: "
          f"{_two_sided(f['customer then supplier'])}")
    print(f"  the customer's next five sessions against the group's, signed by its supplier's last five: "
          f"{_two_sided(f['supplier then customer'])}")


# ---------- November ----------
def run(D: Data8, k_: str, angles: dict) -> dict:
    B = D.base
    X, tr = inputs(D), c5.trade_returns(B)
    s = int(np.searchsorted(B.dates, START))
    e = len(B.dates) - 1
    beside = {"cash": CASH, "SPY held": c5.hold(B, "SPY", s, e), "the group held in equal parts": c6.hold_all(B, D.menu, s, e)}
    res = {"title": TITLE, "what": WHAT, "first": str(B.dates[s]), "last": str(B.dates[e]), "sessions": e - s + 1,
           "key": k_, "learned_to": str(B.dates[c5.cut_for(s) + 1 + H])}
    if k_ == "CASH":
        return {**res, "beside": beside, "final": CASH, "costs": 0.0, "low": CASH, "log": [], "errors": [], "mornings": []}
    w = c7.weight_of(k_)
    got = c7.month_run(D, X, tr, s, e, angles["angles"], weights=(w,), diary_key=k_, stats=True, spec=READER, by_weight=True)
    for fam in ("X", "G", "B", "Q1"):
        beside[f"{c7.FAMILIES[fam]}, the same score"] = got["combos"][c7.key(fam, w)]["final"]
    beside[RULE] = got["six"]
    g = got["combos"][k_]
    return {**res, "beside": beside, "w": w, "rows": got["rows"], "final": g["final"], "costs": g["costs"], "low": g["low"],
            "log": g["log"], "nav": g["nav"], "errors": g["errors"], "mornings": got["mornings"]}


def after(D: Data8, angles: dict) -> dict:
    """After the fact: every w and kind over November, with twenty other seeds. Hindsight; none of it was a choice."""
    B = D.base
    X, tr = inputs(D), c5.trade_returns(B)
    s = int(np.searchsorted(B.dates, START))
    got = c7.month_run(D, X, tr, s, len(B.dates) - 1, angles["angles"], seeds=(c7.SEED, *c7.SEEDS), stats=True,
                       outcomes=True, spec=READER, by_weight=True)
    idx = np.flatnonzero(D.menu)
    each = {B.names[j]: c5.hold(B, B.names[j], s, len(B.dates) - 1, cash=100.0) for j in idx}
    return {"rows": [{"key": k_, "final": v["final"], "low": v["low"]} for k_, v in got["combos"].items()],
            "r3": [m["r3"] for m in got["mornings"] if m["r3"]], "each": each}


def show_after(af: dict, k_: str | None) -> None:
    c7.show_after(af, k_, note=f"  the declared one: {k_} (its line above is the run's own draw: the stream is keyed by the weight)")
    each = {t: v for t, v in af.get("each", {}).items() if v is not None}
    if each:
        print("  each of the group held alone, $100 at the start: " + ", ".join(
            f"{t} ${v:.2f}" for t, v in sorted(each.items(), key=lambda kv: -kv[1])))


def cmd(a) -> int:
    bank = Bank()
    od = challenge.out_dir()
    sp, rp, ap, gp = od / "study8-2026-11.json", od / "run8-2026-11.json", od / "after8-2026-11.json", od / "angles8.json"
    if a.what == "group":
        if not group_path().exists() or a.again:
            group_path().write_text(json.dumps(build_group(bank), indent=1) + "\n")
        show_group(group())
        return 0
    if a.what == "gates":
        c7.show_gates(json.loads(sp.read_text()) if sp.exists() else {"stocks": len(group()["tickers"])})
        return 0
    if a.what == "data":
        D = cached(bank, END if a.run else KNOWN)
        print(f"readings to {D.base.dates[-1]}: {len(D.base.dates)} sessions, {len(D.base.names) - len(HELD)} companies, "
              f"{int(D.menu.sum())} on the menu")
        return 0
    if a.what == "angles":
        if gp.exists() and not a.again:
            raise SystemExit(f"already frozen: {gp}")
        D = cached(bank, KNOWN, build=False)
        gp.write_text(json.dumps(c7.fit_angles(D, inputs(D), c5.trade_returns(D.base), spec=READER), indent=1))
        return 0
    if not gp.exists():
        raise SystemExit("no angles yet: python -m brain challenge8 angles")
    angles = json.loads(gp.read_text())
    if a.what == "study":
        D = cached(bank, KNOWN, build=False)
        assert str(D.base.dates[-1]) <= KNOWN
        fifty = None
        if c6._cache(KNOWN).exists():
            F = c6.cached(bank, KNOWN, build=False)
            fifty = (F.base, F.menu)
        st = study(D, angles, jobs=a.jobs, fifty=fifty)
        sp.write_text(json.dumps(st, indent=1))
        show_study(st)
        return 0
    if a.what == "run":
        if DECLARED is None:
            raise SystemExit("nothing declared: read the study, set challenge8.DECLARED, commit, then run")
        if rp.exists() and not a.again:
            raise SystemExit(f"already run once: {rp} (python -m brain challenge8 show)")
        res = run(cached(bank, END, build=False), DECLARED, angles)
        rp.write_text(json.dumps(res, indent=1))
        c7.show_run(res)
        return 0
    if a.what == "after":
        if not rp.exists():
            raise SystemExit("not run yet: the after-the-fact table is read only once the declared run is saved")
        if not ap.exists():
            ap.write_text(json.dumps(after(cached(bank, END, build=False), angles), indent=1))
        show_after(json.loads(ap.read_text()), json.loads(rp.read_text())["key"])
        return 0
    if sp.exists():
        show_study(json.loads(sp.read_text()))
    if rp.exists():
        c7.show_run(json.loads(rp.read_text()))
    elif not sp.exists():
        raise SystemExit("nothing yet: python -m brain challenge8 group, data, angles, then study")
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("challenge8", help="the eighth run: the quantum routine of the seventh on a group of companies "
                                          "that sell to one another, picked by a rule from annual reports "
                                          "(docs/CHALLENGE.md)")
    p.add_argument("what", choices=("group", "data", "angles", "study", "run", "show", "after", "gates"))
    p.add_argument("--jobs", type=int, default=1, help="study: months run side by side")
    p.add_argument("--run", action="store_true", help="data: the readings to the run's last session, not the study's")
    p.add_argument("--again", action="store_true", help="group, angles, run: again over a saved one (say why)")
    p.set_defaults(fn=cmd)
