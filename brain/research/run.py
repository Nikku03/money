"""Run declared hypotheses, with controls, and write research/RESULTS.md.

Each hypothesis names its universe (``universe/us_large.json`` unless it says otherwise).
One panel is built per universe, with its own controls, so adding hypotheses on a new
universe leaves the H1-H5 panel, and every number computed on it, exactly as it was.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from brain import config
from brain.bank import Bank
from brain.research import harness, ledger, signals
from brain.research.hypotheses import COMMON, GATE, HYPOTHESES, SPLIT
from brain.research.panel import build
from brain.research.stats import bh_adjust
from brain.timeutil import now_iso


def universe_path(name: str | None = None):
    """The file behind a hypothesis' ``universe`` (the default one is ``config.UNIVERSE``)."""
    from brain import universe
    if name is None or name == COMMON["universe"]:
        return config.UNIVERSE
    if name == "universe/us_broad.json":
        return universe.BROAD
    return config.ROOT / name


def load_universe(name: str | None = None) -> dict:
    return json.loads(universe_path(name).read_text())


def universe_sha(name: str | None = None) -> str:
    return hashlib.sha256(universe_path(name).read_bytes()).hexdigest()[:16]


def masks(panel) -> tuple[np.ndarray, np.ndarray]:
    mo = panel.months
    start = mo >= SPLIT["first_rebalance"]
    train = np.flatnonzero(start & (mo <= SPLIT["train_end"]))
    test = np.flatnonzero(mo >= SPLIT["test_start"])
    return train, test


def controls(panel, test, n_random: int = 200) -> dict:
    """Positive control (oracle) must win; random signals redrawn every month must pass at about the
    nominal rate. Those two are the declared gate.

    Also reported, outside the gate: as many random scores held fixed per stock in every month, as a
    slow-moving signal (fundamentals) is. The null redraws its holdings every month, so it ignores how
    long real holdings persist; for such a signal it is too narrow and its p-values too small. The
    rate at which these reach p < 0.05 says by how much, on this universe."""
    M = len(panel.entry)
    N = panel.R.shape[1]
    oracle = np.vstack([panel.R, np.full((1, N), np.nan)])
    kw = dict(frac=COMMON["frac"], cost_bps=COMMON["cost_bps"])
    o = harness.evaluate(oracle[:M], panel.R, panel.listed[:M], test, n_perm=2000, seed=1, **kw)
    rng = np.random.default_rng(12345)
    ps = []
    for s in range(n_random):
        S = rng.random((M, N))
        ps.append(harness.evaluate(S, panel.R, panel.listed[:M], test, n_perm=500, seed=100 + s, **kw)["perm_p"])
    fpr = float(np.mean(np.array(ps) < 0.05))
    fixed = np.random.default_rng(54321)  # its own stream: the monthly draws above stay as they were
    pf = []
    for s in range(n_random):
        S = np.tile(fixed.random(N), (M, 1))
        pf.append(harness.evaluate(S, panel.R, panel.listed[:M], test, n_perm=500, seed=5000 + s, **kw)["perm_p"])
    ok = o["perm_p"] < 0.001 and 0.01 <= fpr <= 0.10
    return {"oracle_test_perm_p": o["perm_p"], "oracle_test_mean_gross_excess": o["mean_gross_excess"],
            "random_false_positive_rate": fpr, "n_random": n_random,
            "persistent_random_false_positive_rate": float(np.mean(np.array(pf) < 0.05)), "pass": bool(ok)}


def _check_declared(hyps: list[dict]) -> None:
    for h in hyps:
        d = ledger.declared(h["id"])
        if d is None or d["spec_sha"] != ledger.spec_sha(h):
            raise SystemExit(f"{h['id']} is not declared with this spec. Run `python -m brain research declare` "
                             f"and commit the ledger first.")
        if h.get("universe_sha") and universe_sha(h.get("universe")) != h["universe_sha"]:
            raise SystemExit(f"{h['id']} was declared on {h['universe']} with sha {h['universe_sha']}; the file "
                             f"there now differs. A rebuilt universe is a new experiment: declare a new id.")


def run(bank: Bank, ids: list[str] | None = None, n_random: int = 200, asof: str | None = None) -> list[dict]:
    """Run the declared hypotheses (all, or ``ids``). ``asof`` pins the price snapshots to those known
    at that time, so a past run can be reproduced from a bank that has newer prices since."""
    hyps = [h for h in HYPOTHESES if not ids or h["id"] in ids]
    _check_declared(hyps)
    groups: dict[str, list[dict]] = {}
    for h in hyps:
        groups.setdefault(ledger.spec(h)["universe"], []).append(h)
    out = []
    for name, group in groups.items():
        out += _run_universe(bank, name, group, n_random, asof)
    report()
    return out


def _run_universe(bank: Bank, name: str, hyps: list[dict], n_random: int, asof: str | None) -> list[dict]:
    uni = load_universe(name)
    panel = build(bank, uni["tickers"], asof=asof)
    M = len(panel.entry)
    train, test = masks(panel)
    print(f"panel ({name}): {len(panel.tickers)} tickers, months {panel.months[train[0]]}..{panel.months[test[-1]]} "
          f"(train {len(train)}, test {len(test)})")

    ctl = controls(panel, test, n_random)
    print(f"controls: oracle p={ctl['oracle_test_perm_p']:.4f}, random FPR={ctl['random_false_positive_rate']:.3f} "
          f"-> {'PASS' if ctl['pass'] else 'FAIL'} (fixed per stock, not gated: "
          f"FPR={ctl['persistent_random_false_positive_rate']:.3f})")

    known = {**signals.HAND, **signals.PER_TICKER}
    need = sorted({h["signal"] for h in hyps if h["signal"] in known} | {f for h in hyps for f in h.get("features", [])})
    feats = signals.compute(bank, panel, need)

    spy = pd.Series(panel.book.adj["SPY"], index=panel.book.dates["SPY"]).reindex(panel.dates).to_numpy()
    spy_r = spy[panel.exit] / spy[panel.entry] - 1
    context = {
        "spy_ann_return_test": float((1 + spy_r[test].mean()) ** 12 - 1),
        "universe_ew_ann_return_test": float((1 + np.nanmean(panel.R[test], axis=1).mean()) ** 12 - 1),
    }

    out = []
    for h in hyps:
        if h["signal"] == "ridge":
            S, used = signals.ridge_learner({f: feats[f] for f in h["features"]}, panel,
                                            lam=h["lam"], min_months=h["min_months"])
            for m, ks in used.items():  # audit: no training month's outcome is after month m's rebalance
                assert all(panel.exit[k] <= panel.rebal[m] for k in ks)
        else:
            S = feats[h["signal"]]
        kw = dict(frac=COMMON["frac"], cost_bps=COMMON["cost_bps"], n_perm=GATE["n_perm"])
        if "select" in h:  # only hypotheses that name a mode pass it (H1-H5 run exactly as declared)
            kw["select"] = h["select"]
        tr = harness.evaluate(S[:M], panel.R, panel.listed[:M], train, seed=7, **kw)
        te = harness.evaluate(S[:M], panel.R, panel.listed[:M], test, seed=8, **kw)
        coverage = float(np.isfinite(S[:M][test]).sum() / panel.listed[:M][test].sum())
        rec = {"op": "result", "id": h["id"], "spec_sha": ledger.spec_sha(h), "at": now_iso(),
               **ledger.git_state(), "panel_digest": panel.digest(), "n_tickers": len(panel.tickers),
               "test_signal_coverage": coverage, "train": tr, "test": te, "controls": ctl, "context": context}
        if name != COMMON["universe"]:
            rec["universe"] = name
        if asof:
            rec["prices_asof"] = asof
        ledger.append(rec)
        out.append(rec)
        nan = float("nan")
        print(f"{h['id']:<22} TEST net excess {te.get('mean_net_excess', nan)*100:+.2f}%/mo  p={te['perm_p']:.4f}  "
              f"TRAIN {tr.get('mean_net_excess', nan)*100:+.2f}%/mo p={tr['perm_p']:.4f}")
    return out


FORECAST_BH_Q = 0.10   # docs/FORECAST.md, section 8: the same q as the hypotheses' gate


def is_forecast(r: dict) -> bool:
    return r.get("kind") == "forecast"


def is_link(r: dict) -> bool:
    """A test of the chain engine's links (brain/chain/linktest.py)."""
    return r.get("kind") == "link"


def is_hypothesis(r: dict) -> bool:
    """A hypothesis result (brain/research/hypotheses.py): no ``kind``."""
    return r.get("kind") is None


def is_gated_link(r: dict) -> bool:
    """A next-month link test; the same-month ones are descriptive."""
    return is_link(r) and r.get("gate_type") == "slope"


def is_event(r: dict) -> bool:
    """A test of a corporate event kind (brain/research/eventtest.py)."""
    return r.get("kind") == "event"


def is_gated_event(r: dict) -> bool:
    """A drift event test; the reaction ones are descriptive."""
    return is_event(r) and r.get("gate_type") == "diff"


def is_move(r: dict) -> bool:
    """A test of the earnings move-size model (brain/research/movetest.py)."""
    return r.get("kind") == "move"


def is_gated_move(r: dict) -> bool:
    return is_move(r) and r.get("gate_type") == "pinball"


def is_shock(r: dict) -> bool:
    """A test of the shock radar (brain/research/shocktest.py)."""
    return r.get("kind") == "shock"


def is_gated_shock(r: dict) -> bool:
    return is_shock(r) and r.get("gate_type") in ("logloss", "fade", "logloss_report")


def is_range(r: dict) -> bool:
    """A test of the scan's weekly range (brain/research/rangetest.py)."""
    return r.get("kind") == "range"


def is_gated_range(r: dict) -> bool:
    return is_range(r) and r.get("gate_type") == "pinball"


def is_mosaic(r: dict) -> bool:
    """A test of the mosaic (brain/research/mosaictest.py)."""
    return r.get("kind") == "mosaic"


def is_gated_mosaic(r: dict) -> bool:
    return is_mosaic(r) and r.get("gate_type") in ("event", "lag")


def is_tilt(r: dict) -> bool:
    """A step-2 test: the quality tilt or buying after fear (brain/research/tilttest.py, docs/TILT.md)."""
    return r.get("kind") == "tilt"


def is_gated_tilt(r: dict) -> bool:
    return is_tilt(r) and r.get("gate_type") in ("tilt", "timing")


def is_ripple(r: dict) -> bool:
    """A ripple test: how far and high news travels through the pond (brain/research/rippletest.py, docs/RIPPLES.md)."""
    return r.get("kind") == "ripple"


def is_gated_ripple(r: dict) -> bool:
    return is_ripple(r) and r.get("gate_type") in ("size", "direction", "interference", "bounce", "continue",
                                                   "wave_matters")


def is_earn(r: dict) -> bool:
    """An earnings-why test: what was expected before a report, and what followed (brain/research/earntest.py,
    docs/EARNINGS.md)."""
    return r.get("kind") == "earn"


def is_gated_earn(r: dict) -> bool:
    return is_earn(r) and r.get("gate_type") in ("direction", "drift", "analog")


def is_promise(r: dict) -> bool:
    """A promise test: does a company deliver what it says (brain/research/promisetest.py, docs/PROMISES.md)."""
    return r.get("kind") == "promise"


def is_gated_promise(r: dict) -> bool:
    return is_promise(r) and r.get("gate_type") in ("delivery", "drift")


def is_customer(r: dict) -> bool:
    """A customer-link test: does a customer's report reach its supplier (brain/research/customertest.py)."""
    return r.get("kind") == "customer"


def is_gated_customer(r: dict) -> bool:
    return is_customer(r) and r.get("gate_type") in ("day", "after")


def is_fda(r: dict) -> bool:
    """An FDA decision-date test: what stocks do around a decision date their company announced
    (brain/research/fdatest.py)."""
    return r.get("kind") == "fda"


def is_gated_fda(r: dict) -> bool:
    return is_fda(r) and r.get("gate_type") in ("decision", "after", "range", "lean")


def is_options(r: dict) -> bool:
    """A size forecast against what the options charged (brain/research/optiontest.py, docs/OPTIONS.md)."""
    return r.get("kind") == "options"


def is_gated_options(r: dict) -> bool:
    return is_options(r) and r.get("gate_type") in ("info", "money")


def is_gated_forecast(r: dict) -> bool:
    """A forecast result with a declared gate (F1b, F1c); descriptive ones (F1a, F1d) are not."""
    return is_forecast(r) and (r.get("gate_type") == "ic" or (r.get("gate_type") is None and "p" in r))


def _bh_p(r: dict) -> float:
    if (is_forecast(r) or is_link(r) or is_event(r) or is_move(r) or is_shock(r) or is_range(r) or is_mosaic(r)
            or is_tilt(r) or is_ripple(r) or is_earn(r) or is_promise(r) or is_customer(r) or is_fda(r)
            or is_options(r)):
        p = r.get("p")
        return float(p) if isinstance(p, (int, float)) and math.isfinite(p) else 1.0  # no p counts as 1
    return r["test"]["perm_p"]


def _forecast_verdict(r: dict, q: float) -> str:
    if not is_gated_forecast(r):
        return "REPORT"
    if not (r.get("controls") or {}).get("pass"):
        return "FAIL (controls)"
    g = r.get("gate") or {}
    return "PASS" if g.get("pass") and q < FORECAST_BH_Q else "FAIL"


def _link_verdict(r: dict, q: float) -> str:
    """A link or event test's verdict: REPORT when descriptive, else its gate, its controls and q."""
    if not (is_gated_link(r) or is_gated_event(r)):
        return "REPORT"
    if r.get("thin"):
        return "FAIL (too few events)"
    if not (r.get("controls") or {}).get("pass"):
        return "FAIL (controls)"
    return "PASS" if (r.get("gate") or {}).get("pass") and q < FORECAST_BH_Q else "FAIL"


def _move_verdict(r: dict, q: float) -> str:
    if not (is_gated_move(r) or is_gated_shock(r) or is_gated_range(r) or is_gated_mosaic(r) or is_gated_tilt(r)
            or is_gated_ripple(r) or is_gated_earn(r) or is_gated_promise(r) or is_gated_customer(r)
            or is_gated_fda(r) or is_gated_options(r)):
        return "REPORT"
    if not (r.get("controls") or {}).get("pass"):
        return "FAIL (controls)"
    return "PASS" if (r.get("gate") or {}).get("pass") and q < FORECAST_BH_Q else "FAIL"


def verdicts(path=None) -> list[dict]:
    """Verdicts for every hypothesis, forecast test and link test with a result. The false-discovery
    correction runs over every hypothesis, every gated forecast test and every gated link test (``p`` for a
    forecast or a link, ``perm_p`` for a hypothesis), withdrawn ones included: a withdrawn test was still tried,
    and dropping it would make every other q-value look better than it is. Descriptive tests (F1a, F1d, the
    same-month link tests) get the verdict REPORT and stay outside it. A forecast row carries ``kind:
    "forecast"``, a link row ``kind: "link"``."""
    res = ledger.latest_results(path)
    gone = ledger.withdrawn(path)
    tested = {k: r for k, r in res.items()
              if is_hypothesis(r) or is_gated_forecast(r) or is_gated_link(r) or is_gated_event(r)
              or is_gated_move(r) or is_gated_shock(r) or is_gated_range(r) or is_gated_mosaic(r)
              or is_gated_tilt(r) or is_gated_ripple(r) or is_gated_earn(r) or is_gated_promise(r)
              or is_gated_customer(r) or is_gated_fda(r) or is_gated_options(r)}
    q_of = dict(zip(tested, bh_adjust([_bh_p(r) for r in tested.values()])))
    rows = []
    for k, r in res.items():
        if k in gone:
            continue
        q = q_of.get(k, float("nan"))
        if is_forecast(r):
            rows.append({**r, "bh_q": q, "verdict": _forecast_verdict(r, q)})
            continue
        if is_link(r) or is_event(r):
            rows.append({**r, "bh_q": q, "verdict": _link_verdict(r, q)})
            continue
        if (is_move(r) or is_shock(r) or is_range(r) or is_mosaic(r) or is_tilt(r) or is_ripple(r) or is_earn(r)
                or is_promise(r) or is_customer(r) or is_fda(r) or is_options(r)):
            rows.append({**r, "bh_q": q, "verdict": _move_verdict(r, q)})
            continue
        te = r["test"]
        if not r["controls"]["pass"]:
            v = "NO VERDICT (controls failed)"
        elif te.get("mean_net_excess", math.nan) > GATE["test_mean_net_excess_gt"] and te["perm_p"] < GATE["test_perm_p_lt"] and q < GATE["bh_q"]:
            v = "PASS"
        else:
            v = "FAIL"
        rows.append({**r, "bh_q": q, "verdict": v})
    for k, reason in gone.items():
        if k in res:
            rows.append({**res[k], "bh_q": float("nan"), "verdict": f"WITHDRAWN: {reason}"})
    return rows


def forecast_verdicts(path=None) -> list[dict]:
    """The forecast rows of ``verdicts``."""
    return [r for r in verdicts(path) if is_forecast(r)]


def _pct(x, digits=2):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x*100:+.{digits}f}%"


def _universe_of(r: dict) -> str:
    return r.get("universe") or COMMON["universe"]


def _universe_line(name: str, rows: list[dict]) -> str:
    try:
        uni = load_universe(name)
        what = f"{len(uni['tickers'])} US stocks ({uni['rule_short']})"
    except (OSError, ValueError, KeyError):
        what = f"{rows[0]['n_tickers']} tickers (universe file missing)"
    ids = ", ".join(r["id"] for r in rows)
    return f"- `{name}`: {what}. Hypotheses: {ids}."


def _persistent_line(ctl: dict) -> str:
    """What the controls say about signals that persist (results recorded before this check lack it)."""
    why = ("The null redraws its holdings every month, so for a signal that persists from month to month "
           "(fundamentals, slow-moving events) it is too narrow and the p-value too small")
    if "persistent_random_false_positive_rate" not in ctl:
        return f"- Random scores held fixed per stock were not tried in this run. {why}, by an amount not measured here."
    return (f"- {ctl['n_random']} random scores held fixed per stock in every month: "
            f"{ctl['persistent_random_false_positive_rate']*100:.1f}% reached p < 0.05. {why}; above about 5%, "
            f"this is by how much. Reported, not part of the declared gate.")


def report(ledger_path=None, results_path=None) -> str:
    """Write RESULTS.md (``results_path``, default config.RESULTS) from the ledger (default config.LEDGER):
    the hypotheses, then the forecasts. Returns the text."""
    every = verdicts(ledger_path)
    if not every:
        return ""
    rows = [r for r in every if is_hypothesis(r)]
    forecasts = [r for r in every if is_forecast(r)]
    links = [r for r in every if is_link(r)]
    evts = [r for r in every if is_event(r)]
    mvs = [r for r in every if is_move(r)]
    shk = [r for r in every if is_shock(r)]
    rng = [r for r in every if is_range(r)]
    msc = [r for r in every if is_mosaic(r)]
    tlt = [r for r in every if is_tilt(r)]
    rip = [r for r in every if is_ripple(r)]
    ern = [r for r in every if is_earn(r)]
    prm = [r for r in every if is_promise(r)]
    cst = [r for r in every if is_customer(r)]
    fda = [r for r in every if is_fda(r)]
    opt = [r for r in every if is_options(r)]
    led = Path(ledger_path or config.LEDGER)
    try:
        led_name = led.resolve().relative_to(config.ROOT.resolve()).as_posix()
    except ValueError:
        led_name = str(led)
    if not rows:
        text = "\n".join(["# Research results", "",
                          f"Generated {now_iso()} from `{led_name}`. Every number below is copied from the ledger.",
                          "", *_forecast_section(forecasts), *_link_section(links, ledger_path),
                          *_event_section(evts, ledger_path), *_move_section(mvs), *_shock_section(shk),
                          *_range_section(rng), *_mosaic_section(msc), *_tilt_section(tlt),
                          *_ripple_section(rip), *_earn_section(ern), *_promise_section(prm),
                          *_customer_section(cst), *_fda_section(fda), *_options_section(opt)]) + "\n"
        Path(results_path or config.RESULTS).write_text(text)
        return text
    by_uni: dict[str, list[dict]] = {}
    for r in rows:
        by_uni.setdefault(_universe_of(r), []).append(r)
    selects = {h["id"]: h.get("select", "top_frac") for h in HYPOTHESES}
    lines = [
        "# Research results",
        "",
        f"Generated {now_iso()} from `{led_name}`. Every number below is copied from the ledger.",
        "",
        f"TRAIN {SPLIT['first_rebalance']}..{SPLIT['train_end']}, TEST from {SPLIT['test_start']}. Monthly, "
        f"equal weight against the equal-weight universe, {COMMON['cost_bps']} bps per unit turnover. Holdings: "
        "the top third by signal unless the hypothesis names another selection (Select column; see "
        "`brain/research/harness.py`).",
        "",
        "Universes (each has its own panel and controls):",
        "",
        *[_universe_line(name, rs) for name, rs in by_uni.items()],
        "",
        "Gate (declared before running): TEST mean net excess > 0, permutation p < 0.05, and Benjamini–Hochberg "
        "q < 0.10 across every hypothesis in the ledger"
        + (" and every gated forecast test (see Forecasts)" if any(is_gated_forecast(r) for r in forecasts) else "")
        + (" and every gated link test (see Links)" if any(is_gated_link(r) for r in links) else "")
        + (" and every gated event test (see Events)" if any(is_gated_event(r) for r in evts) else "")
        + (" and every gated move-size test (see Move sizes)" if any(is_gated_move(r) for r in mvs) else "")
        + (" and every gated shock test (see Shocks)" if any(is_gated_shock(r) for r in shk) else "")
        + (" and every gated weekly-range test (see Weekly ranges)" if any(is_gated_range(r) for r in rng) else "")
        + (" and every gated mosaic test (see Mosaic)" if any(is_gated_mosaic(r) for r in msc) else "")
        + (" and every gated step-2 test (see Step 2)" if any(is_gated_tilt(r) for r in tlt) else "")
        + (" and every gated ripple test (see Ripples)" if any(is_gated_ripple(r) for r in rip) else "")
        + (" and every gated earnings test (see Earnings: expected and what followed)"
           if any(is_gated_earn(r) for r in ern) else "")
        + (" and every gated promise test (see Promises: said and delivered)"
           if any(is_gated_promise(r) for r in prm) else "")
        + (" and every gated customer test (see Customers: who it sells to)"
           if any(is_gated_customer(r) for r in cst) else "")
        + (" and every gated FDA decision-date test (see FDA decision dates)"
           if any(is_gated_fda(r) for r in fda) else "")
        + (" and every gated option-price test (see Options: our sizes against their price)"
           if any(is_gated_options(r) for r in opt) else "")
        + ".",
        "",
        "| Hypothesis | Universe | Select | TEST net excess / mo | Annualised | Info ratio | Months won | Perm p | BH q | TRAIN net excess / mo | TRAIN p | TEST coverage | Verdict |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    nan = float("nan")
    for r in rows:
        te = {"mean_net_excess": nan, "ann_net_excess": nan, "info_ratio": nan, "months_beating_benchmark": 0, **r["test"]}
        tr = {"mean_net_excess": nan, **r["train"]}
        q = f"{r['bh_q']:.3f}" if math.isfinite(r["bh_q"]) else "–"
        lines.append(
            f"| {r['id']} | {_universe_of(r).split('/')[-1].removesuffix('.json')} | {selects.get(r['id'], 'top_frac')} | "
            f"{_pct(te['mean_net_excess'])} | {_pct(te['ann_net_excess'], 1)} | {te['info_ratio']:.2f} | "
            f"{te['months_beating_benchmark']}/{te['n_months']} | {te['perm_p']:.4f} | {q} | "
            f"{_pct(tr['mean_net_excess'])} | {tr['perm_p']:.4f} | {r.get('test_signal_coverage', float('nan')) * 100:.0f}% | "
            f"**{r['verdict'].split(':')[0]}** |")
    lines += [
        "",
        "TEST coverage is the share of listed stock-months with a signal value; the rest are not ranked.",
        "",
    ]
    gone = [r for r in rows if r["verdict"].startswith("WITHDRAWN")]
    if gone:
        lines += ["## Withdrawn", "",
                  "Run, then withdrawn for a mistake. The result stays in the ledger and still counts in the "
                  "Benjamini–Hochberg correction (so its own q is not shown).", ""]
        lines += [f"- {r['id']}: {r['verdict'].split(':', 1)[1].strip()}" for r in gone]
        lines.append("")
    lines += ["## Controls", ""]
    for name, rs in by_uni.items():
        last = max(rs, key=lambda r: r["at"])  # the latest run on this universe
        ctl = last["controls"]
        lines += [
            f"`{name}` (latest run, {last['at'][:10]}):",
            "",
            f"- Oracle (next month's actual return as the signal): TEST p = {ctl['oracle_test_perm_p']:.4f}, "
            f"gross excess {_pct(ctl['oracle_test_mean_gross_excess'])}/mo. The harness can see a real edge.",
            f"- {ctl['n_random']} random signals, redrawn every month: {ctl['random_false_positive_rate']*100:.1f}% "
            f"reached p < 0.05 (expected about 5%). This is what the null is checked against: signals that change "
            f"from month to month.",
            _persistent_line(ctl),
            f"- Controls {'passed' if ctl['pass'] else 'FAILED: no verdicts on this universe are valid'}.",
            "",
        ]
    lines += ["## Survivorship bias, measured", ""]
    for name, rs in by_uni.items():
        ctx = rs[0]["context"]
        lines.append(f"- `{name}`: over TEST the equal-weight universe returned {_pct(ctx['universe_ew_ann_return_test'], 1)} "
                     f"a year; SPY returned {_pct(ctx['spy_ann_return_test'], 1)}.")
    lines += [
        "",
        "The gap is mostly selection: each universe is chosen by today's market value, so every member is a "
        "survivor and a past winner. Comparing against the same universe cancels the level, not the tilt: "
        "survivorship still flatters momentum and growth, and hurts value. A PASS here is an upper bound.",
        "",
        *(["## Ledger notes", ""] + [f"- {n['at'][:10]}: {n['text']}" for n in ledger.read(ledger_path)
                                     if n["op"] == "note"] + [""]
          if any(n["op"] == "note" for n in ledger.read(ledger_path)) else []),
        "## Reading this",
        "",
        "- FAIL means the claim did not beat a shuffled signal on unseen months after costs. It does not mean the "
        "opposite is true.",
        *[f"- `{name}`: {rs[0]['test']['n_months']} TEST months and {rs[0]['n_tickers']} stocks." for name, rs in by_uni.items()],
        "- Few TEST months give little power: an edge of a few tenths of a percent a month can hide in this noise.",
        "- Not financial advice. Nothing here places orders.",
    ]
    if forecasts:
        lines += ["", *_forecast_section(forecasts)]
    if links:
        lines += ["", *_link_section(links, ledger_path)]
    if evts:
        lines += ["", *_event_section(evts, ledger_path)]
    if mvs:
        lines += ["", *_move_section(mvs)]
    if shk:
        lines += ["", *_shock_section(shk)]
    if rng:
        lines += ["", *_range_section(rng)]
    if msc:
        lines += ["", *_mosaic_section(msc)]
    if tlt:
        lines += ["", *_tilt_section(tlt)]
    if rip:
        lines += ["", *_ripple_section(rip)]
    if ern:
        lines += ["", *_earn_section(ern)]
    if prm:
        lines += ["", *_promise_section(prm)]
    if cst:
        lines += ["", *_customer_section(cst)]
    if fda:
        lines += ["", *_fda_section(fda)]
    if opt:
        lines += ["", *_options_section(opt)]
    text = "\n".join(lines) + "\n"
    Path(results_path or config.RESULTS).write_text(text)
    return text


# ---------- the Forecasts section (docs/FORECAST.md, section 8) ----------
def _n(x, fmt="+.3f") -> str:
    return "–" if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else format(x, fmt)


def _iv(d: dict | None, fmt="+.3f") -> str:
    d = d or {}
    if d.get("lo90") is None or d.get("hi90") is None:
        return "–"
    return f"{_n(d['lo90'], fmt)}..{_n(d['hi90'], fmt)}"


def _share(x):
    """A coverage bound shown as a share: the normal interval can run past 0% or 100%, a share cannot."""
    return None if x is None else min(1.0, max(0.0, x))


def _cover(d: dict | None) -> str:
    d = d or {}
    return f"{_n(d.get('mean'), '.1%')} ({_n(_share(d.get('lo90')), '.1%')}-{_n(_share(d.get('hi90')), '.1%')})"


def _fmetrics(r: dict) -> dict:
    """The metrics a row shows: F1d's are the local model's own, on its 12 stocks."""
    m = r.get("metrics") or {}
    return m.get("llm", m) if r["id"].startswith("F1d") or "llm" in m else m


def _forecast_row(r: dict) -> str:
    m = _fmetrics(r)
    sn = m.get("ic_size_neutral") or {}
    pl = r.get("plan") or {}
    if is_gated_forecast(r):
        sig = f"p {_n(r.get('p'), '.4f')}"
    else:
        sig = f"90% {_iv(sn)}"
    if r["id"].startswith("F1d"):
        c = (r.get("metrics") or {}).get("comparison") or {}
        sig += f"; Brier F1 - model {_n(c.get('mean'), '+.4f')} (p {_n(c.get('p'), '.3f')})"
    q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
    b = m.get("brier") or {}
    base = m.get("baselines") or {}
    rg = m.get("range") or {}
    h = ((r.get("model") or [{}])[0].get("range") or {}).get("h", "")
    dates = f"{pl.get('first', '?')}..{pl.get('last', '?')} ({r.get('n_dates')})"
    name = r["id"] + (" (trial)" if r.get("trial") else "")
    return (f"| {name} | {h} | {dates} | {r.get('n_samples')} | {_n((m.get('ic') or {}).get('mean'))} | "
            f"{_n(sn.get('mean'))} | {sig} | {q} | {_n(((base.get('size') or {}).get('ic') or {}).get('mean'))} | "
            f"{_n(((base.get('momentum') or {}).get('ic') or {}).get('mean'))} | "
            f"{_n((m.get('spread') or {}).get('mean'), '+.2%')} | {_n(b.get('skill'), '+.2%')} "
            f"({_n(b.get('within_skill'), '+.2%')}) | {_n((m.get('placement') or {}).get('mean'), '.1%')} | "
            f"{_cover(rg.get('cover68'))} | {_cover(rg.get('cover90'))} | **{r['verdict'].split(':')[0]}** |")


def _forecast_words(r: dict) -> str:
    """A plain-words line on what the range and the chance showed."""
    m = _fmetrics(r)
    rg = m.get("range") or {}
    c68, c90 = rg.get("cover68") or {}, rg.get("cover90") or {}
    pb, pn = rg.get("pinball"), rg.get("pinball_naive")
    pl = r.get("plan") or {}
    sn = m.get("ic_size_neutral") or {}
    if pb is not None and pn:
        vs = f"its pinball loss was {abs(1 - pb / pn):.0%} {'below' if pb < pn else 'above'} a naive normal band's"
    else:
        vs = "no pinball comparison"
    rng = (f"the 68% band held {_n(c68.get('mean'), '.1%')} of the time per date (date-level 90% interval "
           f"{_n(_share(c68.get('lo90')), '.1%')} to {_n(_share(c68.get('hi90')), '.1%')}) and the 90% band "
           f"{_n(c90.get('mean'), '.1%')} ({_n(_share(c90.get('lo90')), '.1%')} to {_n(_share(c90.get('hi90')), '.1%')}), "
           f"against 68% and 90% aimed for; {vs}")
    if is_gated_forecast(r):
        ctl = r.get("controls") or {}
        chance = (f"the chance to beat SPY ranked stocks beyond size with mean IC {_n(sn.get('mean'))} "
                  f"(date-level p {_n(r.get('p'), '.4f')}, q {_n(r.get('bh_q'), '.3f')}): {r['verdict']}. "
                  f"Controls {'passed' if ctl.get('pass') else 'FAILED'}: the oracle reached p "
                  f"{_n(ctl.get('oracle_p'), '.5f')} (smallest possible {_n(ctl.get('min_p'), '.5f')}), so the test "
                  f"can reject, and {_n(ctl.get('placebo_reject_rate'), '.1%')} of {ctl.get('placebo_draws')} "
                  "coin-flipped placebos passed (1%-10% expected): a check of the sign-flip test itself, not of the "
                  "forecaster, since coin-flipped signs pass about 5% of the time for any series, a look-ahead leak "
                  "included (the features' leak tests are what check for one). Within-date permutation p "
                  f"{_n(sn.get('within_date_perm_p'), '.4f')} (a diagnostic: too narrow, since stocks move together)")
    elif r["id"].startswith("F1d"):
        full = r.get("metrics") or {}
        c = full.get("comparison") or {}
        chance = (f"the local model's Brier score against F1's on the same stocks: F1 minus model "
                  f"{_n(c.get('mean'), '+.4f')} per date (90% interval {_iv(c, '+.4f')}, exact sign-flip p "
                  f"{_n(c.get('p'), '.3f')}); {full.get('llm_failed')} of {full.get('llm_asked')} answers failed and "
                  f"count as F1's; {c.get('label') or ''}")
    else:
        chance = (f"the chance to beat SPY had mean size-neutral IC {_n(sn.get('mean'))} (90% interval {_iv(sn)}); "
                  f"{m.get('label') or ''}")
    when = f"{pl.get('first', '?')} to {pl.get('last', '?')}, {r.get('n_dates')} dates"
    return f"- {r['id']}{' (trial)' if r.get('trial') else ''} ({when}): {rng}. Then {chance}."


def _forecast_section(rows: list[dict]) -> list[str]:
    live = [r for r in rows if not r["verdict"].startswith("WITHDRAWN")]
    gone = [r for r in rows if r["verdict"].startswith("WITHDRAWN")]
    lines = [
        "## Forecasts",
        "",
        "F1 forecasts each stock's chance to beat SPY over the next h sessions, and the likely range of its price "
        "(docs/FORECAST.md). Every metric is computed per forecast date across the stocks forecast that date, then "
        "over dates. Stocks move together within a week, so every interval and p-value is date-level.",
        "",
        "Gate (F1b, F1c; declared before running): mean size-neutral IC > 0 with a one-sided date-level sign-flip "
        "p < 0.05, Benjamini–Hochberg q < 0.10 across every hypothesis and gated forecast test in the ledger, and "
        "both controls passing. F1a and F1d are descriptive retests (REPORT): their 90% intervals are shown, they "
        "get no verdict and stay out of the correction.",
        "",
        "| Test | h | Dates | Samples | IC | Size-neutral IC | p or 90% interval | BH q | Size IC | Momentum IC | "
        "Spread | Brier skill (within-date) | Placement | 68% band held | 90% band held | Verdict |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        *[_forecast_row(r) for r in rows],
        "",
        "IC: Spearman correlation of the chance to beat SPY with what each stock then did beyond SPY. Size-neutral IC: "
        "the same after the forecast's rank is cleared of its fit on market value, since the universe holds today's "
        "survivors and small-then predicts rose-later. Size IC and Momentum IC: the same samples ranked by size "
        "alone (smaller first) and by 12-1 momentum alone. Spread: top fifth minus bottom fifth by forecast, mean "
        "excess per date (F1d: halves of 12). Brier skill: against the training base rate as a constant; the "
        "within-date part is the only one that speaks to ranking. Placement: share placed on the right side of "
        "the date's median. Bands: share of stocks whose close at the exit fell inside, per date (interval).",
        "",
        "### What the range and the chance showed",
        "",
        *[_forecast_words(r) for r in live],
        "",
        "### Calibration",
        "",
    ]
    for r in live:
        cal = _fmetrics(r).get("calibration") or []
        if not cal:
            continue
        lines += [f"{r['id']}{' (trial)' if r.get('trial') else ''}:", "",
                  "| Forecast range | Mean forecast | Beat SPY | n |", "| --- | --- | --- | --- |",
                  *[f"| {c['lo']:.3f}-{c['hi']:.3f} | {c['mean_p']:.3f} | {c['freq']:.3f} | {c['n']} |" for c in cal], ""]
    if gone:
        lines += ["Withdrawn (still counted in the correction when gated):", "",
                  *[f"- {r['id']}: {r['verdict'].split(':', 1)[1].strip()}" for r in gone], ""]
    lines += ["Forecasts are paper only. Nothing here places orders, and none of it is financial advice."]
    return lines


# ---------- the Links section (docs/LINKS.md) ----------
def _pp(x, digits=2) -> str:
    return f"{x * 100:+.{digits}f}%" if isinstance(x, (int, float)) and math.isfinite(x) else "–"


def _link_section(rows: list[dict], ledger_path=None) -> list[str]:
    """The link tests' table and plain words, from the ledger's results and declared specs."""
    if not rows:
        return []
    specs = {r["id"]: r["spec"] for r in ledger.read(ledger_path) if r["op"] == "declare" and is_link(r)}
    lines = [
        "## Links",
        "",
        "Tests of the chain engine's cause → effect links (`knowledge/links.json`, `docs/LINKS.md`). Each one "
        "measures a chain end to end where the bank can see both ends: the cause's monthly change, and a fixed "
        "basket's equal-weight total return minus SPY's. **Same month** is descriptive (REPORT): how far the "
        "basket's excess return moves with the cause, month-end to month-end. **Next month** is gated, declared "
        "before running: the basket's excess return over the next month, from its first session's close to its "
        "last, against this month's change in the cause. It passes when the slope points the way the links say, "
        "one-sided permutation p < 0.05, the controls pass, and Benjamini–Hochberg q < 0.10 across every gated "
        "test in the ledger. TEST from 2019; TRAIN 2011–2018 is shown beside it. The effect is the slope times a "
        "typical move: percentage points of excess return per move, not the average excess return.",
        "",
        "| Test | Cause → effect | Timing | TEST months | Effect per move, points (TEST) | 90% interval | p | BH q | "
        "TRAIN effect | Verdict |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    words = []
    for r in rows:
        s = specs.get(r["id"], {})
        te, tr = r["metrics"]["test"], r["metrics"]["train"]
        cm, em = s.get("cause_measure", {}), s.get("effect_measure", {})
        pair = f"{s.get('cause', '?')} → {s.get('effect', '?')}"
        timing = "same month" if s.get("lag") == "same" else "next month"
        lo, hi = te["interval90"]
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        verdict = r["verdict"].split(":")[0]
        lines.append(f"| {r['id']} | {pair} | {timing} | {te['n']} ({te['months'][0]}..{te['months'][1]}) | "
                     f"{_pp(te['per_move'])} per {cm.get('move_label', 'move')} | {_pp(lo)}..{_pp(hi)} | "
                     f"{te['p']:.4f} | {q} | {_pp(tr['per_move'])} | **{verdict}** |")
        way = "higher" if te["per_move"] > 0 else "lower"
        same = s.get("lag") == "same"
        words.append(f"- **{r['id']}**: for each month with {cm.get('move_words', 'the cause up')}, the "
                     f"{em.get('label', 'basket')}' return over SPY {'that month' if same else 'the next month'} was "
                     f"{abs(te['per_move']) * 100:.2f} points {way} (90% interval {_pp(lo)} to {_pp(hi)}; TRAIN "
                     f"{_pp(tr['per_move'])}). The links say {'higher' if s.get('sign', 0) > 0 else 'lower'}. {verdict}.")
    ctl = [r["controls"] for r in rows]
    lines += ["", *words, "",
              f"Controls on each test's TEST months: the real cause, shifted round by 3 months or more (which keeps "
              f"its autocorrelation and breaks any link), reached p < 0.05 in "
              f"{min(c['shift_fpr'] for c in ctl) * 100:.1f}%–{max(c['shift_fpr'] for c in ctl) * 100:.1f}% of "
              f"{ctl[0]['n_shifts']} shifts (at most 10% allowed); a cause equal to the effect reached p ≤ "
              f"{max(c['oracle_p'] for c in ctl):.4f}. "
              f"{'All passed.' if all(c['pass'] for c in ctl) else 'Some FAILED: those verdicts are void.'}",
              "",
              "Reading this: the baskets are chosen today, so companies that failed or merged are missing "
              "(survivorship). Oil is the front-month future, so its monthly change includes roll effects. A "
              "same-month move says the link is priced as it happens; only a next-month PASS would say it can "
              "be acted on. Links the bank cannot measure stay untested: `python -m brain chain links` lists "
              "what each would need.",
              ""]
    return lines


# ---------- the Events section (docs/EVENTS.md) ----------
def _event_section(rows: list[dict], ledger_path=None) -> list[str]:
    """The event tests' table and plain words, from the ledger's results and declared specs."""
    if not rows:
        return []
    specs = {r["id"]: r["spec"] for r in ledger.read(ledger_path) if r["op"] == "declare" and is_event(r)}
    one = any(specs.get(r["id"], {}).get("sign") for r in rows)
    two = any(not specs.get(r["id"], {}).get("sign") for r in rows)
    pdesc = ("a sign-flip p, one-sided in the direction the event implies (version 1) or two-sided (version 2)"
             if one and two else "a two-sided sign-flip p" if two else "a one-sided sign-flip p")
    way = ("points the way the event implies (either way for a two-sided test)" if two
           else "points the way the event implies")
    lines = [
        "## Events",
        "",
        "Tests of corporate events named in earnings press releases (SEC 8-K exhibit 99; `docs/EVENTS.md`). Fixed "
        "rules tag each release's opening text (`brain/web/events.py`). Each month, the tagged releases' mean excess "
        "return over SPY is compared with the month's other earnings releases; the statistic is the mean of those "
        f"monthly differences, with {pdesc}. **Reaction** (days -1..+1) is descriptive: does the event "
        "move the stock? **Drift** (days +2..+21) is gated, declared before running: it passes when the difference "
        f"{way}, p < 0.05, the controls pass, and Benjamini–Hochberg q < 0.10 across every "
        "gated test in the ledger. TEST from 2019; TRAIN 2011–2018 is shown beside it.",
        "",
        "| Test | Event | Days | TEST events (months) | vs other releases | 90% interval | p | BH q | vs SPY | "
        "TRAIN vs others | Verdict |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    words = []
    for r in rows:
        s = specs.get(r["id"], {})
        te, tr = r["metrics"]["test"], r["metrics"]["train"]
        lo, hi = te["interval90"]
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        verdict = r["verdict"].split(":")[0]
        lines.append(f"| {r['id']} | {s.get('event', '?')} | {s.get('days', '?')} | {te['events']} ({te['months']}) | "
                     f"{_pp(te['diff'])} | {_pp(lo)}..{_pp(hi)} | {te['p']:.4f} | {q} | {_pp(te['vs_spy'])} | "
                     f"{_pp(tr['diff'])} | **{verdict}** |")
        implies = ("Tested either way" if not s.get("sign") else
                   f"The event implies {'up' if s.get('sign', 0) > 0 else 'down'}")
        cost = (f" A round trip in these stocks costs about {s['cost_round_trip'] * 100:.0f}%."
                if s.get("cost_round_trip") else "")
        if (cov := r.get("coverage")) and cov.get("unread"):
            cost += (f" {cov['unread']} of the {cov['releases']} releases had no text read (no exhibit 99 found) "
                     f"and are left out of both groups.")
        words.append(f"- **{r['id']}**: over days {s.get('days', '?')}, releases tagged {s.get('event', '?')} did "
                     f"{_pp(te['diff'])} against the month's other releases (90% interval {_pp(lo)} to {_pp(hi)}) and "
                     f"{_pp(te['vs_spy'])} against SPY, over {te['events']} releases in {te['months']} months. "
                     f"{implies}.{cost} {verdict}.")
    ctl = [r["controls"] for r in rows if r["controls"].get("n_placebo")]
    if not ctl:
        ctl = [{"placebo_fpr": float("nan"), "n_placebo": 0, "oracle_p": float("nan"), "pass": False}]
    lines += ["", *words, "",
              f"Controls on each test's TEST months: untagged releases drawn at random in place of the tagged ones reached "
              f"p < 0.05 in {min(c['placebo_fpr'] for c in ctl) * 100:.1f}%–{max(c['placebo_fpr'] for c in ctl) * 100:.1f}% "
              f"of {ctl[0]['n_placebo']} draws (at most 10% allowed); the month's best or worst releases in their place "
              f"reached p ≤ {max(c['oracle_p'] for c in ctl):.4f}. "
              f"{'All passed.' if all(c['pass'] for c in ctl) else 'Some FAILED: those verdicts are void.'}",
              "",
              "Reading this: a tag says only that the release's opening uses the words (\"raises full-year guidance\"); "
              "the rules miss other phrasings and sometimes tag a passing mention. The universe is chosen today "
              "(survivorship). A reaction with no drift means the market prices the event at once.",
              ""]
    return lines


def _move_section(rows: list[dict]) -> list[str]:
    """The move-size tests' table and plain words (brain/research/movetest.py, docs/MOVES.md)."""
    if not rows:
        return []
    lines = [
        "## Move sizes",
        "",
        ("Tests of the earnings move-size model M1 (`brain/moves.py`, `docs/MOVES.md`): the size of a release's move "
         "over days -1..+1 against SPY, whichever way, predicted as a range from what was known two sessions "
         "before. Per release the score is the mean pinball loss over the 10/25/50/75/90% quantiles; each month the "
         "history-only baseline's mean loss minus M1's, and the statistic is the mean of those monthly differences "
         "with a one-sided sign-flip p. The gate, declared before running: positive, p < 0.05, M1's 80% range "
         "holding 75%-85% of TEST releases, the controls passing, and Benjamini–Hochberg q < 0.10 across every "
         "gated test in the ledger."),
        "",
        ("| Test | TEST releases (months) | Loss M1 | Loss baseline | Monthly difference | 90% interval | p | BH q | "
         "80% range held | 50% range held | Verdict |"),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    words = []
    for r in rows:
        m = r["metrics"]
        lo, hi = m["interval90"]
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        verdict = r["verdict"].split(":")[0]
        lines.append(f"| {r['id']} | {m['releases']} ({m['months']}) | {m['loss_m1'] * 100:.3f} | "
                     f"{m['loss_base'] * 100:.3f} | {m['diff'] * 100:+.3f} | {lo * 100:+.3f}..{hi * 100:+.3f} | "
                     f"{m['p']:.4f} | {q} | {m['cover80'] * 100:.1f}% | {m['cover50'] * 100:.1f}% | **{verdict}** |")
        c = r.get("controls") or {}
        words.append(
            f"- **{r['id']}**: over {m['releases']} releases from {m['first']} to {m['last']}, M1's ranges scored "
            f"{m['loss_m1'] * 100:.3f} points of pinball loss against the baseline's {m['loss_base'] * 100:.3f} "
            f"(better in {m['months_better']} of {m['months']} months). Its 80% range held {m['cover80'] * 100:.1f}% "
            f"of the moves (the baseline's {m['base_cover80'] * 100:.1f}%) and its 50% range {m['cover50'] * 100:.1f}%. "
            f"The chance of moving more than the usual move (median of the last eight) scored a Brier of "
            f"{m['brier_m1']:.4f} against the baseline's {m['brier_base']:.4f} and the base rate's {m['brier_rate']:.4f} "
            f"({m['above_usual_rate'] * 100:.1f}% did). Controls: shuffled ranges reached p < 0.05 in "
            f"{c.get('placebo_fpr', float('nan')) * 100:.1f}% of {c.get('n_placebo', 0)} draws; the actual move as the "
            f"middle reached p {c.get('oracle_p', float('nan')):.4f}. {verdict}.")
    return lines + ["", *words, "",
                    ("Reading this: a size is not a direction. The universe is chosen today (survivorship), and the "
                     "pinball loss is in points of move (0.5 is half a percentage point)."), ""]


def _shock_section(rows: list[dict]) -> list[str]:
    """The shock tests (brain/research/shocktest.py, docs/SHOCKS.md): the radar S1a, then what follows a shock."""
    radar = [r for r in rows if r.get("gate_type") == "logloss"]
    fade = [r for r in rows if r.get("gate_type") == "fade"]
    due = [r for r in rows if r.get("gate_type") == "logloss_report"]
    if not (radar or fade or due):
        return []
    lines, words = ["## Shocks", ""], []
    if radar:
        lines += [
            ("Tests of the shock radar S1 (`brain/shocks.py`, `docs/SHOCKS.md`): the chance that a stock moves 20% "
             "or more against SPY, either way, in one session of the next five, from what was known at a week's last "
             "close. Per stock-week the score is the log loss of the chance; each month the volatility-only "
             "baseline's mean loss minus S1's, and the statistic is the mean of those monthly differences with a "
             "one-sided sign-flip p. The gate, declared before running: positive, p < 0.05, S1's chances calibrated "
             "overall and in each week's top twentieth (actual over predicted within the declared band), the "
             "controls passing, and Benjamini–Hochberg q < 0.10 across every gated test in the ledger."),
            "",
            ("| Test | TEST stock-weeks (months) | Loss S1 | Loss baseline | Monthly difference | 90% interval | p | "
             "BH q | Actual / predicted (all, top 5%) | Top 5% caught | Verdict |"),
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    for r in radar:
        m = r["metrics"]
        lo, hi = m["interval90"]
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        verdict = r["verdict"].split(":")[0]
        cap, capb = m["capture"], m["capture_base"]
        lines.append(f"| {r['id']} | {m['stock_weeks']} ({m['months']}) | {m['loss_s1']:.5f} | {m['loss_base']:.5f} | "
                     f"{m['diff']:+.5f} | {lo:+.5f}..{hi:+.5f} | {m['p']:.4f} | {q} | {m['cal_ratio']:.2f}, "
                     f"{m['top_ratio']:.2f} | {cap['top5'][0] * 100:.0f}% | **{verdict}** |")
        c = r.get("controls") or {}
        words.append(
            f"- **{r['id']}**: over {m['stock_weeks']} stock-weeks of {m['stocks']} stocks from {m['first']} to "
            f"{m['last']}, {m['rate'] * 100:.2f}% of stock-weeks had a 20%+ session ({m['up_share'] * 100:.0f}% of "
            f"those were up). S1's chances averaged {m['mean_s1'] * 100:.2f}% (the baseline's "
            f"{m['mean_base'] * 100:.2f}%) and beat the baseline's log loss in {m['months_better']} of {m['months']} "
            f"months; AUC {m['auc_s1']:.3f} against {m['auc_base']:.3f}. Each week's top 1%, 5% and 10% by S1 held "
            f"{cap['top1'][0] * 100:.0f}%, {cap['top5'][0] * 100:.0f}% and {cap['top10'][0] * 100:.0f}% of all shocks "
            f"(the baseline's {capb['top1'][0] * 100:.0f}%, {capb['top5'][0] * 100:.0f}% and "
            f"{capb['top10'][0] * 100:.0f}%); in S1's top 5% a shock came {m['top_rate'] * 100:.1f}% of the time "
            f"against a predicted {m['top_chance'] * 100:.1f}%. Controls: shuffled chances reached p < 0.05 in "
            f"{c.get('placebo_fpr', float('nan')) * 100:.1f}% of {c.get('n_placebo', 0)} draws; an oracle reached p "
            f"{c.get('oracle_p', float('nan')):.4f}. {verdict}.")
    if due:
        lines += [
            *([""] if radar else []),
            ("Tests of the earnings-aware radar S3 (`brain/catalysts.py`, `docs/SHOCKS.md`, Catalysts): S1 plus a "
             "report expected a quarter after the last one and the stock's earnings habit (the median move against "
             "SPY on its last eight report sessions), judged against S1 on the stock-weeks whose report is expected "
             "1-8 days ahead. Per stock-week the score is the log loss of the chance; each month S1's mean loss minus "
             "S3's, and the statistic is the mean of those monthly differences with a one-sided sign-flip p. The gate, "
             "declared before running: positive, p < 0.05, S3's chances calibrated overall and in each week's top "
             "twentieth, the controls passing, and Benjamini–Hochberg q < 0.10 across every gated test in the ledger."),
            "",
            ("| Test | TEST report-weeks (months) | Loss S3 | Loss S1 | Monthly difference | 90% interval | p | BH q | "
             "Actual / predicted (all, top 5%) | Top 5% caught (S3, S1) | Verdict |"),
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    for r in due:
        m = r["metrics"]
        lo, hi = m["interval90"]
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        verdict = r["verdict"].split(":")[0]
        c3, c1, aw = m["capture_s3"], m["capture_s1"], m["all_weeks"]
        lines.append(f"| {r['id']} | {m['stock_weeks']} ({m['months']}) | {m['loss_s3']:.5f} | {m['loss_s1']:.5f} | "
                     f"{m['diff']:+.5f} | {lo:+.5f}..{hi:+.5f} | {m['p']:.4f} | {q} | {m['cal_ratio']:.2f}, "
                     f"{m['top_ratio']:.2f} | {c3['top5'] * 100:.0f}%, {c1['top5'] * 100:.0f}% | **{verdict}** |")
        c = r.get("controls") or {}
        words.append(
            f"- **{r['id']}**: over {m['stock_weeks']} report-week stock-weeks of {m['stocks']} stocks from {m['first']} "
            f"to {m['last']}, {m['rate'] * 100:.2f}% had a 20%+ session ({m['up_share'] * 100:.0f}% of those were "
            f"up). S3's chances averaged {m['mean_s3'] * 100:.2f}% (S1's {m['mean_s1'] * 100:.2f}%) and beat S1's log "
            f"loss in {m['months_better']} of {m['months']} months; AUC {m['auc_s3']:.3f} against {m['auc_s1']:.3f}. "
            f"Each week's top 5% and 10% of report weeks by S3 held {c3['top5'] * 100:.0f}% and "
            f"{c3['top10'] * 100:.0f}% of their shocks (S1's {c1['top5'] * 100:.0f}% and {c1['top10'] * 100:.0f}%); "
            f"in S3's top 5% a shock came {m['top_rate'] * 100:.1f}% of the time against a predicted "
            f"{m['top_chance'] * 100:.1f}%. On every stock-week ({aw['stock_weeks']}; report weeks were "
            f"{aw['due_share'] * 100:.0f}% of them and held {aw['due_shock_share'] * 100:.0f}% of the shocks), S3's "
            f"loss was {aw['loss_s3']:.5f} against S1's {aw['loss_s1']:.5f}, better in {aw['months_better']} of "
            f"{aw['months']} months (p {aw['p']:.4f}, not gated); each week's top 5% held {aw['top5_s3'] * 100:.0f}% "
            f"of all shocks (S1's {aw['top5_s1'] * 100:.0f}%). Controls: shuffled chances reached p < 0.05 in "
            f"{c.get('placebo_fpr', float('nan')) * 100:.1f}% of {c.get('n_placebo', 0)} draws; an oracle reached p "
            f"{c.get('oracle_p', float('nan')):.4f}. {verdict}.")
    if fade:
        lines += [
            *([""] if radar or due else []),
            ("Tests of what follows a shock: an up-shock episode opens on a session 20%+ above SPY without a results "
             "report and with no up-shock in the 30 days before. Its outcome is its excess return over the next 21 "
             "sessions, against the stocks in its 60-session volatility decile that did not shock that day. Per month, "
             "**percentile** averages the share of peers each episode beat less one half (the typical episode); "
             "**abnormal** averages each episode's outcome less its peers' mean (the average episode, before costs). "
             "The gate, declared before running: the mean of monthly values negative with a one-sided sign-flip "
             "p < 0.05, the controls passing, and Benjamini–Hochberg q < 0.10 across every gated test."),
            "",
            "| Test | Statistic | TEST episodes (months) | Mean of monthly values | 90% interval | p | BH q | Verdict |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    for r in fade:
        m = r["metrics"]
        lo, hi = m["interval90"]
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        verdict = r["verdict"].split(":")[0]
        stat = "percentile" if r["id"] == "S2a" else "abnormal"
        lines.append(f"| {r['id']} | {stat} | {m['episodes']} ({m['months']}) | {m['stat']:+.4f} | {lo:+.4f}..{hi:+.4f} | "
                     f"{m['p']:.4f} | {q} | **{verdict}** |")
        c = r.get("controls") or {}
        b, bio, u5 = m["big"], m["bio"], m["under5"]
        words.append(
            f"- **{r['id']}** ({stat}): {m['episodes']} episodes of {m['stocks']} stocks from {m['first']} to "
            f"{m['last']}. Over the next 21 sessions their median excess return was {m['median_outcome'] * 100:+.1f}% "
            f"and their mean {m['mean_outcome'] * 100:+.1f}%, against {m['peer_mean'] * 100:+.1f}% for their peers: "
            f"{m['abnormal'] * 100:+.2f} points on average, beating {m['percentile'] * 100:.1f}% of peers "
            f"({m['share_behind'] * 100:.0f}% fell behind the middle one). Negative in {m['months_negative']} of "
            f"{m['months']} months. Jumps of 50%+: {b['n']}, {b['abn'] * 100:+.1f} points; drug and biotech: "
            f"{bio['n']}, {bio['abn'] * 100:+.1f}; under $5: {u5['n']}, {u5['abn'] * 100:+.1f}. Controls: a random "
            f"peer in each episode's place reached p < 0.05 in {c.get('placebo_fpr', float('nan')) * 100:.1f}% of "
            f"{c.get('n_placebo', 0)} draws; an oracle reached p {c.get('oracle_p', float('nan')):.4f}. {verdict}.")
    return lines + ["", *words, "",
                    ("Reading this: a chance of a shock is a size, not a direction, and a fade measured against peers is "
                     "not a trade: shorting a stock that just jumped costs borrow fees and risks a squeeze. The universe "
                     "is chosen today (survivorship: companies bought out or delisted are missing, so shocks are "
                     "undercounted and post-shock returns flattered)."), ""]


def _range_section(rows: list[dict]) -> list[str]:
    """The weekly-range tests' table and plain words (brain/research/rangetest.py, docs/SCAN.md)."""
    if not rows:
        return []
    lines = [
        "## Weekly ranges",
        "",
        ("Tests of the scan's weekly range W1 (`brain/scan.py`, `docs/SCAN.md`): the range of a stock's return over "
         "the next five sessions, from what was known at a close (each week's last for W1a and W1b, every session's for W1c), on tradable stocks. Per stock-week "
         "the score is the mean pinball loss of the log return over the 5/16/50/84/95% quantiles; each month the "
         "baseline's mean loss (the range its 60-session volatility alone gives) minus W1's, and the statistic is the "
         "mean of those monthly differences with a one-sided sign-flip p. The gate, declared before running: "
         "positive, p < 0.05, W1's 68% range holding 63%-73% of TEST stock-weeks and its 90% range 86%-94%, the "
         "controls passing, and Benjamini–Hochberg q < 0.10 across every gated test in the ledger."),
        "",
        ("| Test | TEST stock-weeks (months) | Loss W1 | Loss baseline | Monthly difference | 90% interval | p | BH q | "
         "68% range held | 90% range held | Verdict |"),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    words = []
    for r in rows:
        m = r["metrics"]
        lo, hi = m["interval90"]
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        verdict = r["verdict"].split(":")[0]
        lines.append(f"| {r['id']} | {m['stock_weeks']} ({m['months']}) | {m['loss_w1'] * 100:.3f} | "
                     f"{m['loss_base'] * 100:.3f} | {m['diff'] * 100:+.3f} | {lo * 100:+.3f}..{hi * 100:+.3f} | "
                     f"{m['p']:.4f} | {q} | {m['cover68'] * 100:.1f}% | {m['cover90'] * 100:.1f}% | **{verdict}** |")
        c = r.get("controls") or {}
        bands = "; ".join(f"{b.replace('us_', '')} {v['cover68'] * 100:.1f}% and {v['cover90'] * 100:.1f}% ({v['n']})"
                          for b, v in (m.get("by_band") or {}).items())
        due, calm = m["report_due"], m["no_report"]
        words.append(
            f"- **{r['id']}**: over {m['stock_weeks']} stock-weeks of {m['stocks']} stocks from {m['first']} to "
            f"{m['last']}, W1's ranges scored {m['loss_w1'] * 100:.3f} points of pinball loss against the baseline's "
            f"{m['loss_base'] * 100:.3f} (better in {m['months_better']} of {m['months']} months). Its 68% range held "
            f"{m['cover68'] * 100:.1f}% of the moves and its 90% range {m['cover90'] * 100:.1f}% (the baseline's "
            f"{m['base_cover68'] * 100:.1f}% and {m['base_cover90'] * 100:.1f}%); {m['below05'] * 100:.1f}% fell below "
            f"the 90% range and {m['above95'] * 100:.1f}% rose above it. By list (68% and 90%): {bands}. With a "
            f"report due: {due['cover68'] * 100:.1f}% and {due['cover90'] * 100:.1f}% ({due['n']}); without: "
            f"{calm['cover68'] * 100:.1f}% and {calm['cover90'] * 100:.1f}%. The typical move was "
            f"{m['median_abs'] * 100:.1f}% either way, against a typical 68% range of ±{m['median_half68'] * 100:.1f}%. "
            f"Within a week, W1's size ranked the stocks' actual moves with a rank correlation of {m['rank_w1']:.3f} "
            f"(the baseline's {m['rank_base']:.3f}). Direction, reported and not tested: {m['up_rate'] * 100:.1f}% of "
            f"stock-weeks rose (the training years' share for stocks of the same size of move: "
            f"{m['up_said'] * 100:.1f}%), and {m['above_middle'] * 100:.1f}% ended above the range's middle. Controls: "
            f"shuffled ranges reached p < 0.05 in {c.get('placebo_fpr', float('nan')) * 100:.1f}% of "
            f"{c.get('n_placebo', 0)} draws; a range that knows the outcome reached p "
            f"{c.get('oracle_p', float('nan')):.4f}. {verdict}.")
    return lines + ["", *words, "",
                    ("Reading this: a range is a size, not a direction; its middle sits near zero for every stock. The "
                     "universe is chosen today (survivorship: companies bought out or delisted are missing, so the "
                     "largest moves are undercounted), and the pinball loss is in points of log return."), ""]


def _mosaic_section(rows: list[dict]) -> list[str]:
    """The mosaic's tests (brain/research/mosaictest.py, docs/MOSAIC.md): does each picture see its event coming,
    and do the stocks it flags then lag."""
    seen = [r for r in rows if r.get("gate_type") == "event"]
    lag = [r for r in rows if r.get("gate_type") == "lag"]
    if not (seen or lag):
        return []
    names = {"sale": "a sale of new shares", "books": "late or unreliable accounts",
             "cuts": "a restructuring or a write-off"}
    lines, words = ["## Mosaic", ""], []
    if seen:
        lines += [
            ("Tests of the mosaic's pictures (`brain/mosaic.py`, `docs/MOSAIC.md`): the chance that a filing revealing "
             "a hidden event (a prospectus that opens a sale of new shares; a late-filing notice or a notice that "
             "earlier accounts cannot be relied on; an 8-K reporting a restructuring or an impairment) comes in the "
             "next 20 sessions, from the public pieces known at a "
             "week's last close. TEST is read at periods at least 20 sessions apart, so no two outcomes overlap. Per "
             "stock the score is the log loss of the chance; each period the habit-only baseline's mean loss minus "
             "the model's, and the statistic is the mean of those period differences with a one-sided sign-flip p. "
             "The gate, declared before running: positive, p < 0.05, the chances calibrated overall and in each "
             "period's top twentieth (actual over predicted within the declared band), the controls passing, and "
             "Benjamini–Hochberg q < 0.10 across every gated test in the ledger."),
            "",
            ("| Test | Picture | TEST stock-periods (periods) | Events | Loss | Loss habit | Period difference | 90% "
             "interval | p | BH q | Actual / predicted (all, top 5%) | Top 5% held | Verdict |"),
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    for r in seen:
        m = r["metrics"]
        lo, hi = m["interval90"]
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        verdict = r["verdict"].split(":")[0]
        cap, capb = m["capture"], m["capture_base"]
        lines.append(f"| {r['id']} | {r.get('picture')} | {m['rows']} ({m['periods']}) | {m['events']} | "
                     f"{m['loss']:.5f} | {m['loss_base']:.5f} | {m['diff']:+.5f} | {lo:+.5f}..{hi:+.5f} | {m['p']:.4f} | "
                     f"{q} | {m['cal_ratio']:.2f}, {m['top_ratio']:.2f} | {cap['top5'] * 100:.0f}% | **{verdict}** |")
        c = r.get("controls") or {}
        words.append(
            f"- **{r['id']}** ({names.get(r.get('picture'), r.get('picture'))}): over {m['rows']} stock-periods of "
            f"{m['stocks']} stocks from {m['first']} to {m['last']}, the event came within 20 sessions in "
            f"{m['rate'] * 100:.2f}% of them ({m['events']}). The model's chances averaged "
            f"{m['mean_chance'] * 100:.2f}% (the habit's {m['mean_base'] * 100:.2f}%) and beat the habit's log loss "
            f"in {m['periods_better']} of {m['periods']} periods; AUC {m['auc']:.3f} against {m['auc_base']:.3f}. "
            f"Each period's top 1%, 5% and 10% by the model held {cap['top1'] * 100:.0f}%, {cap['top5'] * 100:.0f}% "
            f"and {cap['top10'] * 100:.0f}% of the events (the habit's {capb['top1'] * 100:.0f}%, "
            f"{capb['top5'] * 100:.0f}% and {capb['top10'] * 100:.0f}%); in the model's top 5% the event came "
            f"{m['top_rate'] * 100:.1f}% of the time against a predicted {m['top_chance'] * 100:.1f}% (in the "
            f"habit's top 5%: {m['top_rate_base'] * 100:.1f}%)."
            + (f" Where the company had no such event in three years ({ft['rows']} stock-periods, {ft['events']} "
               f"events, {ft['rate'] * 100:.2f}%), the model's top 5% there had the event {ft['top_rate'] * 100:.1f}% "
               f"of the time and held {ft['top_held'] * 100:.0f}% of those events (AUC {ft['auc']:.3f}; reported, "
               f"not gated)." if (ft := m.get("silent")) else "")
            + f" Controls: shuffled chances reached p < 0.05 in "
            f"{c.get('placebo_fpr', float('nan')) * 100:.1f}% of {c.get('n_placebo', 0)} draws; an oracle reached p "
            f"{c.get('oracle_p', float('nan')):.4f}. {verdict}.")
    if lag:
        lines += [
            *([""] if seen else []),
            ("Tests of whether the flagged stocks lag: each period's top twentieth by a picture's chance, each "
             "stock's return over SPY's across the next 20 sessions set against the period's unflagged stocks in "
             "its 60-session volatility decile. Per period, the share of peers each flagged stock beat less one "
             "half is averaged (the typical flagged stock). The gate, declared before running: the mean of the "
             "period values negative with a one-sided sign-flip p < 0.05, the controls passing, and "
             "Benjamini–Hochberg q < 0.10 across every gated test. The mean return against peers, which a trade "
             "would earn before costs, is reported beside it and is not gated."),
            "",
            ("| Test | Picture | Flagged (periods) | Mean of period values | 90% interval | p | BH q | Return against "
             "peers | Verdict |"),
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    for r in lag:
        m = r["metrics"]
        lo, hi = m["interval90"]
        alo, ahi = m["abnormal_interval90"]
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        verdict = r["verdict"].split(":")[0]
        lines.append(f"| {r['id']} | {r.get('picture')} | {m['flagged']} ({m['periods']}) | {m['stat']:+.4f} | "
                     f"{lo:+.4f}..{hi:+.4f} | {m['p']:.4f} | {q} | {m['abnormal'] * 100:+.2f}% | **{verdict}** |")
        c = r.get("controls") or {}
        words.append(
            f"- **{r['id']}** ({names.get(r.get('picture'), r.get('picture'))}): {m['flagged']} flagged stock-periods "
            f"of {m['stocks']} stocks from {m['first']} to {m['last']}, with a mean chance of "
            f"{m['mean_chance'] * 100:.1f}%. Over the next 20 sessions their median return over SPY's was "
            f"{m['median_outcome'] * 100:+.1f}% and their mean {m['mean_outcome'] * 100:+.1f}%, against "
            f"{m['peer_mean'] * 100:+.1f}% for their peers. They beat {m['percentile'] * 100:.1f}% of peers "
            f"({m['share_behind'] * 100:.0f}% fell behind the middle one), negative in {m['periods_negative']} of "
            f"{m['periods']} periods. Against peers they returned {m['abnormal'] * 100:+.2f}% a period on average "
            f"(90% interval {alo * 100:+.2f}%..{ahi * 100:+.2f}%, one-sided p {m['abnormal_p']:.4f}; reported, not "
            f"gated). Controls: a random peer in each flagged stock's place reached p < 0.05 in "
            f"{c.get('placebo_fpr', float('nan')) * 100:.1f}% of {c.get('n_placebo', 0)} draws; an oracle reached p "
            f"{c.get('oracle_p', float('nan')):.4f}. {verdict}.")
    return lines + ["", *words, "",
                    ("Reading this: a chance that a filing comes is not a direction, and a lag measured against peers "
                     "is not a trade: shorting costs borrow fees and the flagged stocks are volatile. The universe is "
                     "chosen today (survivorship: companies that failed or were bought are missing, so the events of "
                     "the weakest companies are undercounted and the flagged stocks' returns flattered)."), ""]


def _tilt_section(rows: list[dict]) -> list[str]:
    """Step 2 of research/POSTMORTEM-2026-11.md (brain/research/tilttest.py, docs/TILT.md): the quality tilt on a
    list chosen month by month, and buying after fear."""
    tilt = [r for r in rows if r.get("gate_type") == "tilt"]
    timing = [r for r in rows if r.get("gate_type") == "timing"]
    if not (tilt or timing):
        return []
    lines = ["## Step 2: the quality tilt and buying after fear", "",
             ("Declared once each before running (`brain/research/tilttest.py`, `docs/TILT.md`). The gate: the "
              "statistic positive, p < 0.05, the controls passing, and Benjamini–Hochberg q < 0.10 across every gated "
              "test in the ledger."), "",
             "| Test | What | Statistic | p | BH q | Controls | Verdict |", "| --- | --- | --- | --- | --- | --- | --- |"]
    words = []
    for r in tilt + timing:
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        g, c = r.get("gate") or {}, r.get("controls") or {}
        what = ("top third by quality against the list, a month" if r["gate_type"] == "tilt"
                else "SPY timed after fear against a constant mix, a week")
        lines.append(f"| {r['id']} | {what} | {_pct(g.get('stat'), 3)} | {g.get('p', float('nan')):.4f} | {q} | "
                     f"{'passed' if c.get('pass') else 'FAILED'} | **{r['verdict'].split(':')[0]}** |")
    for r in tilt:
        m, c = r["metrics"], r.get("controls") or {}
        te, tr, a, al = m["test"], m["train"], m["annual"], m["traits_alone"]
        wj, sv = m["without_junk"], m["survivorship"]
        words.append(
            f"- **{r['id']}** (the quality tilt): {m['months']} TEST months from {m['first']} to {m['last']}, a list of "
            f"{m['list_size_median']:.0f} stocks a month chosen by market value as known each month from "
            f"{m['tickers']} candidates. The top third by quality beat the list by {_pct(te['mean_net_excess'], 3)} a "
            f"month after costs (permutation p {te['perm_p']:.4f}; {te['months_beating_benchmark']} of "
            f"{te['n_months']} months won; turnover {te['avg_turnover'] * 100:.0f}% a month). TRAIN (2011-2018): "
            f"{_pct(tr['mean_net_excess'], 3)} a month, p {tr['perm_p']:.4f}. Each trait alone over TEST (reported): "
            + ", ".join(f"{k} {_pct(v['mean_net_excess'], 3)} (p {v['perm_p']:.3f})" for k, v in al.items())
            + f". By market value, the list without its bottom third beat the list by market value by "
            f"{_pct(wj['mean_net_excess'], 3)} a month (reported). A year over TEST: the tilt {_pct(a['tilt'], 1)}, the "
            f"list at equal weight {_pct(a['list_ew'], 1)}, the list by market value {_pct(a['list_cw'], 1)}, the list "
            f"without its junk {_pct(a['without_junk'], 1)}, SPY {_pct(a['SPY'], 1)}, RSP (the S&P 500 at equal weight) "
            f"{_pct(a['RSP'], 1)}. The list's own gap, which is survivorship plus what the list leaves out: at equal "
            f"weight against RSP {_pct(sv['list_ew_minus_rsp'], 1)} a year, by market value against SPY "
            f"{_pct(sv['list_cw_minus_spy'], 1)}. "
            f"Controls: an oracle reached p {c.get('oracle_test_perm_p', float('nan')):.4f}; random signals redrawn "
            f"monthly reached p < 0.05 in {c.get('random_false_positive_rate', float('nan')) * 100:.1f}% of draws, held "
            f"fixed per stock in {c.get('persistent_random_false_positive_rate', float('nan')) * 100:.1f}% (not gated: "
            f"above about 5%, the null is too narrow for a slow signal by that much). {r['verdict'].split(':')[0]}.")
    for r in timing:
        t, s, c = r["metrics"]["test"], r["metrics"]["seen"], r.get("controls") or {}
        words.append(
            f"- **{r['id']}** (buying after fear): {t['weeks']} TEST weeks from {t['first']} to {t['last']}, "
            f"{t['spike_weeks']} spike weeks in {t['episodes']} episodes, {t['share_after'] * 100:.0f}% of weeks after "
            f"fear. SPY beat bills by {_pct(t['spy_excess_after'], 3)} a week after fear and {_pct(t['spy_excess_calm'], 3)} "
            f"otherwise. The timed portfolio beat the constant mix by {_pct(t['mean_excess'], 4)} a week (p "
            f"{t['p']:.4f}). A year: timed {_pct(t['annual']['timed'], 1)}, constant mix "
            f"{_pct(t['annual']['constant_mix'], 1)}, SPY held at 100% {_pct(t['annual']['spy'], 1)}; worst fall "
            f"{_pct(t['window']['timed']['worst_fall'], 0)} against SPY's {_pct(t['window']['spy']['worst_fall'], 0)}. "
            f"Seen before, not gated ({s['first']} to {s['last']}, {s['weeks']} weeks): SPY beat bills by "
            f"{_pct(s['spy_excess_after'], 3)} a week after fear and {_pct(s['spy_excess_calm'], 3)} otherwise; the timed "
            f"portfolio against the constant mix {_pct(s['mean_excess'], 4)} a week (p {s['p']:.4f}); a year timed "
            f"{_pct(s['annual']['timed'], 1)}, SPY {_pct(s['annual']['spy'], 1)}. Controls: an oracle reached p "
            f"{c.get('oracle_p', float('nan')):.4f}; random spike weeks reached p < 0.05 in "
            f"{c.get('random_fpr', float('nan')) * 100:.1f}% of {c.get('n_random', 0)} draws. "
            f"{r['verdict'].split(':')[0]}.")
    return lines + ["", *words, "",
                    ("Reading this: the list is chosen month by month by what was known then, but it holds only "
                     "companies still filing today; RSP held the ones that failed or were bought. It also leaves out "
                     "companies whose share count could not be read from their filings (several share classes: "
                     "Berkshire, Visa, Alphabet at the start of TEST) or whose accounts were not read at all (Exxon), "
                     "so by market value it is not the S&P 500, and its gap to SPY is mostly that. The traits came from published research and from looks at "
                     "2011-2026 on other lists, so T1a's TEST is not unseen: a PASS is an upper bound. T1b's TEST "
                     "(1993-2010) had not been looked at. Paper only; nothing here places orders."), ""]


def _earn_section(rows: list[dict]) -> list[str]:
    """The earnings tests (brain/research/earntest.py, docs/EARNINGS.md): what the price expected before a report,
    and what the reaction and the days after did."""
    if not rows:
        return []
    lines = ["## Earnings: expected and what followed", "",
             ("Declared before running (`brain/research/earntest.py`, `docs/EARNINGS.md`). Every results report of the "
              "research, small, micro and newer-listing universes; the setup is what the price held at the close before "
              "the report. TRAIN 2011-2023, TEST 2024-01..2026-09. Per month the statistic is averaged (a busy month "
              "counts once), with a one-sided sign-flip p over the months. Gated tests pass on a positive statistic "
              "with p < 0.05, their controls, and Benjamini–Hochberg q < 0.10 across every gated test in the ledger."),
             "", "| Test | Question | Statistic | 90% interval | p | BH q | Controls | Verdict |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in sorted(rows, key=lambda x: x["id"]):
        m, c = r.get("metrics") or {}, r.get("controls") or {}
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        iv = m.get("interval90") or [float("nan"), float("nan")]
        p = r.get("p")
        ps = f"{p:.4f}" if isinstance(p, (int, float)) and math.isfinite(p) else "–"
        lines.append(f"| {r['id']} | {m.get('question', '')} | {m.get('stat', float('nan')):+.4f} | "
                     f"{iv[0]:+.4f}..{iv[1]:+.4f} | {ps} | {q} | "
                     f"{'passed' if c.get('pass') else 'FAILED' if c else '–'} | **{r['verdict'].split(':')[0]}** |")
    lines.append("")
    for r in sorted(rows, key=lambda x: x["id"]):
        if (w := (r.get("metrics") or {}).get("words")):
            lines.append(f"- **{r['id']}**: {w} {r['verdict'].split(':')[0]}.")
    return lines


def _promise_section(rows: list[dict]) -> list[str]:
    """The promise tests (brain/research/promisetest.py, docs/PROMISES.md): does a company deliver the revenue it
    says, and what follows a change in what it says."""
    if not rows:
        return []
    lines = ["## Promises: said and delivered", "",
             ("Declared before running (`brain/research/promisetest.py`, `docs/PROMISES.md`). A promise is revenue "
              "guidance in dollars read from an earnings release of the research universe; its outcome is the revenue "
              "first reported for the promised period, against the promise's midpoint. TRAIN is promises made "
              "2011-2023, TEST 2024-01..2026-09. Per reporting season (a calendar quarter) the statistic is the rank "
              "correlation of the prediction with the outcome, averaged over seasons, with a one-sided sign-flip p "
              "over the seasons. Gated tests pass on a positive statistic with p < 0.05, their controls, and "
              "Benjamini–Hochberg q < 0.10 across every gated test in the ledger. G1a is about what a company "
              "delivers, not about its stock."),
             "", "| Test | Question | Statistic | 90% interval | p | BH q | Controls | Verdict |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in sorted(rows, key=lambda x: x["id"]):
        m, c = r.get("metrics") or {}, r.get("controls") or {}
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        iv = m.get("interval90") or [float("nan"), float("nan")]
        p = r.get("p")
        ps = f"{p:.4f}" if isinstance(p, (int, float)) and math.isfinite(p) else "–"
        lines.append(f"| {r['id']} | {m.get('question', '')} | {m.get('stat', float('nan')):+.4f} | "
                     f"{iv[0]:+.4f}..{iv[1]:+.4f} | {ps} | {q} | "
                     f"{'passed' if c.get('pass') else 'FAILED' if c else '–'} | **{r['verdict'].split(':')[0]}** |")
    lines.append("")
    for r in sorted(rows, key=lambda x: x["id"]):
        if (w := (r.get("metrics") or {}).get("words")):
            lines.append(f"- **{r['id']}**: {w} {r['verdict'].split(':')[0]}.")
    return lines


def _options_section(rows: list[dict]) -> list[str]:
    """The size forecasts against past option quotes (brain/research/optiontest.py, docs/OPTIONS.md)."""
    if not rows:
        return []
    lines = ["## Options: our sizes against their price", "",
             ("Declared before running (`brain/research/optiontest.py`, `docs/OPTIONS.md`). A pair is the call and the "
              "put at the strike nearest a stock's price, held to expiry and settled on the stock's close; a buyer pays "
              "both asks, a seller takes both bids, each pays a fee. The quotes are a free public set (DoltHub, "
              "post-no-preference). The rules were chosen on quotes of 2019-2023; TEST is snapshots of "
              "2024-01..2026-09. O2a and O2c: each week's rank correlation of forecast / price with payoff / price, the "
              "ratio read off the stock's next expiry. O2b and O2d: each week, the mean return of buying the cheapest "
              "fifth of pairs and selling the dearest, after costs. Each is averaged over calendar months, with a "
              "one-sided sign-flip p. A test passes on a positive mean with p < 0.05, its controls, and "
              "Benjamini–Hochberg q < 0.10 across every gated test in the ledger. Companies bought or failed since are "
              "missing. A size is not a direction, and the seller's side can lose many times what it takes in."),
             "", "| Test | Question | Statistic | 90% interval | p | BH q | Controls | Verdict |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in sorted(rows, key=lambda x: x["id"]):
        m, c = r.get("metrics") or {}, r.get("controls") or {}
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        iv = m.get("interval90") or [float("nan"), float("nan")]
        p = r.get("p")
        ps = f"{p:.4f}" if isinstance(p, (int, float)) and math.isfinite(p) else "–"
        lines.append(f"| {r['id']} | {m.get('question', '')} | {m.get('stat', float('nan')):+.4f} | "
                     f"{iv[0]:+.4f}..{iv[1]:+.4f} | {ps} | {q} | "
                     f"{'passed' if c.get('pass') else 'FAILED' if c else '–'} | **{r['verdict'].split(':')[0]}** |")
    lines.append("")
    for r in sorted(rows, key=lambda x: x["id"]):
        if (w := (r.get("metrics") or {}).get("words")):
            lines.append(f"- **{r['id']}**: {w} {r['verdict'].split(':')[0]}.")
    return lines


def _fda_section(rows: list[dict]) -> list[str]:
    """The FDA decision-date tests (brain/research/fdatest.py, fdatest2.py, docs/FDADATES.md)."""
    if not rows:
        return []
    lines = ["## FDA decision dates", "",
             ("Declared before running (`brain/research/fdatest.py`, `docs/FDADATES.md`). An event is a decision date a "
              "company announced in an 8-K before the window opened, for a company with a ticker today and prices in "
              "the bank (companies bought or failed since are missing). Each event's move against SPY is set against the "
              "same stock's own windows of the same length in the same year, away from its dates. TRAIN is decision "
              "dates of 2011-2023, TEST 2024-01..2026-09. Per calendar month of the decision date the statistic is the "
              "mean of the stock's own window less the event's (positive when stocks fell more than usual), averaged "
              "over months, with a one-sided sign-flip p. Gated tests pass on a positive statistic with p < 0.05, a "
              "placebo of shifted dates, and Benjamini–Hochberg q < 0.10 across every gated test in the ledger. U2a's "
              "statistic is the plain usual range's pinball loss less the decision range's, per month (its ranges must "
              "also hold 63-73% and 86-94%); U3a's is the rank correlation of the fall with thin trading, per quarter "
              "(`brain/research/fdatest2.py`)."),
             "", "| Test | Question | Statistic | 90% interval | p | BH q | Controls | Verdict |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in sorted(rows, key=lambda x: x["id"]):
        m, c = r.get("metrics") or {}, r.get("controls") or {}
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        iv = m.get("interval90") or [float("nan"), float("nan")]
        p = r.get("p")
        ps = f"{p:.4f}" if isinstance(p, (int, float)) and math.isfinite(p) else "–"
        lines.append(f"| {r['id']} | {m.get('question', '')} | {m.get('stat', float('nan')):+.4f} | "
                     f"{iv[0]:+.4f}..{iv[1]:+.4f} | {ps} | {q} | "
                     f"{'passed' if c.get('pass') else 'FAILED' if c else '–'} | **{r['verdict'].split(':')[0]}** |")
    lines.append("")
    for r in sorted(rows, key=lambda x: x["id"]):
        if (w := (r.get("metrics") or {}).get("words")):
            lines.append(f"- **{r['id']}**: {w} {r['verdict'].split(':')[0]}.")
    return lines


def _customer_section(rows: list[dict]) -> list[str]:
    """The customer-link tests (brain/research/customertest.py, docs/CUSTOMERS.md): when a customer reports, what
    does the stock of a company that names it as a customer do."""
    if not rows:
        return []
    lines = ["## Customers: who it sells to", "",
             ("Declared before running (`brain/research/customertest.py`, `docs/CUSTOMERS.md`). A link is "
              "point-in-time: a company of the research universe named a listed customer in an annual report already "
              "filed (every report since 2010, read by fixed rules). An event is a results report of the customer "
              "while a link holds; events where the supplier itself reports nearby are left out. TRAIN is customers' "
              "reports of 2011-2023, TEST 2024-01..2026-09. Per reporting season the statistic is a rank correlation "
              "with the customer's report-session move, averaged over seasons, with a one-sided sign-flip p. Gated "
              "tests pass on a positive statistic with p < 0.05, their controls, and Benjamini–Hochberg q < 0.10 "
              "across every gated test in the ledger. C1a is about the same session: it explains a move and is not "
              "a forecast."),
             "", "| Test | Question | Statistic | 90% interval | p | BH q | Controls | Verdict |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in sorted(rows, key=lambda x: x["id"]):
        m, c = r.get("metrics") or {}, r.get("controls") or {}
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        iv = m.get("interval90") or [float("nan"), float("nan")]
        p = r.get("p")
        ps = f"{p:.4f}" if isinstance(p, (int, float)) and math.isfinite(p) else "–"
        lines.append(f"| {r['id']} | {m.get('question', '')} | {m.get('stat', float('nan')):+.4f} | "
                     f"{iv[0]:+.4f}..{iv[1]:+.4f} | {ps} | {q} | "
                     f"{'passed' if c.get('pass') else 'FAILED' if c else '–'} | **{r['verdict'].split(':')[0]}** |")
    lines.append("")
    for r in sorted(rows, key=lambda x: x["id"]):
        if (w := (r.get("metrics") or {}).get("words")):
            lines.append(f"- **{r['id']}**: {w} {r['verdict'].split(':')[0]}.")
    return lines


def _ripple_section(rows: list[dict]) -> list[str]:
    """The ripple tests (brain/research/rippletest.py, docs/RIPPLES.md): how far and high news travels through the
    pond of stocks that moved together, and what happens where waves meet."""
    if not rows:
        return []
    by = {r["id"]: r for r in rows}
    lines = ["## Ripples", "",
             ("Declared before running (`brain/research/rippletest.py`, `docs/RIPPLES.md`). A stone is an own move "
              "(market removed) of 3+ usual days; its wave reaches each stock by how far that stock moved with it over "
              "the year before. TRAIN 2011-2023, TEST 2024-01..2026-09, the research universe. Gated tests pass on a "
              "positive statistic with p < 0.05, their controls, and Benjamini–Hochberg q < 0.10 across every gated "
              "test in the ledger."), "",
             "| Test | Question | Statistic | 90% interval | p | BH q | Controls | Verdict |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    what = {"R1b": "how high the waves travel (next five sessions' size)",
            "R1c": "which way the waves travel (next five sessions' direction)",
            "R1d": "do waves that add up move a stock more than waves that cancel"}
    for tid in ("R1b", "R1c", "R1d"):
        r = by.get(tid)
        if not r:
            continue
        m, c = r["metrics"], r.get("controls") or {}
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        stat = m.get("diff") if tid == "R1b" else m.get("ic")
        iv = m.get("interval90") or [float("nan"), float("nan")]
        fmt = "+.5f" if tid == "R1b" else "+.4f"
        lines.append(f"| {tid} | {what[tid]} | {format(stat, fmt)} | {format(iv[0], fmt)}..{format(iv[1], fmt)} | "
                     f"{r['p']:.4f} | {q} | {'passed' if c.get('pass') else 'FAILED'} | **{r['verdict'].split(':')[0]}** |")
    words = []
    if (r := by.get("R1a")):
        m = r["metrics"]
        sw = m["share_by_withstand"]
        words.append(
            f"- **R1a** (reported, the waves on the day): {m['sessions']} TEST sessions, {m['stones_per_session']:.1f} "
            f"stones and {m['hit_per_session']:.0f} stocks reached a session. The wave's height matched the stock's own "
            f"move that day with a rank correlation of {m['same_day_ic']:+.3f}. Own move (usual days) by ring: first "
            f"{m['absz_by_ring']['1']:.3f}, second {m['absz_by_ring']['2']:.3f}, beyond {m['absz_by_ring']['3']:.3f}; on "
            f"dry land (no link to any stone) {m['absz_dry_land']:.3f}. Wave height by ring: first "
            f"{m['wave_by_ring']['1']:.3f}, second {m['wave_by_ring']['2']:.3f}, beyond {m['wave_by_ring']['3']:.3f}. "
            f"Waves absorbed (under a quarter of a usual day) {sw['absorbed'] * 100:.1f}%, felt (a quarter to one) "
            f"{sw['felt'] * 100:.1f}%, a hit (one or more) "
            f"{sw['hit'] * 100:.2f}%. Interference against the day's own move size: {m['interference_same_day_ic']:+.3f}.")
    if (r := by.get("R1b")):
        m, c = r["metrics"], r.get("controls") or {}
        bw = m["absY_by_withstand"]
        words.append(
            f"- **R1b** (size): {m['rows']} TEST stock-days in {m['months']} months. Squared error of the next five "
            f"sessions' size: baseline {m['loss_base']:.4f}, with the waves {m['loss_ripple']:.4f}; better in "
            f"{m['months_better']} of {m['months']} months. Next-five-session size (usual days of five sessions) after a "
            f"wave absorbed {bw['absorbed']:.3f}, felt {bw['felt']:.3f}, a hit {bw['hit']:.3f}. Controls: shuffled waves "
            f"reached p < 0.05 in {c.get('placebo_fpr', float('nan')) * 100:.1f}% of draws; an oracle p "
            f"{c.get('oracle_p', float('nan')):.4f}. {r['verdict'].split(':')[0]}.")
    if (r := by.get("R1c")):
        m, c = r["metrics"], r.get("controls") or {}
        words.append(
            f"- **R1c** (direction): {m['rows']} TEST stock-days with wave energy of half a usual day or more, "
            f"{m['sessions']} sessions. Monthly mean rank correlation of the wave with the next five sessions' own move "
            f"{m['ic']:+.4f}, positive in {m['months_positive']} of {m['months']} months. The top fifth by wave against "
            f"the bottom fifth: {m['spread_top_bottom']:+.3f} usual days of five sessions. Reported beside it: the wave "
            f"not yet moved (wave less own move) {m['ic_gap_reported']:+.4f}; the stock's own move reversed "
            f"{m['ic_own_reversal_reported']:+.4f}. Controls: shuffled waves reached p < 0.05 in "
            f"{c.get('placebo_fpr', float('nan')) * 100:.1f}% of draws; an oracle p {c.get('oracle_p', float('nan')):.4f}. "
            f"{r['verdict'].split(':')[0]}.")
    if (r := by.get("R1d")):
        m, c = r["metrics"], r.get("controls") or {}
        words.append(
            f"- **R1d** (interference): {m['rows']} TEST stock-days with wave energy of one usual day or more "
            f"({m['share_destructive'] * 100:.0f}% of them more cancelled than added). Monthly mean rank correlation of "
            f"interference with the next five sessions' size beyond the baseline {m['ic']:+.4f}, positive in "
            f"{m['months_positive']} of {m['months']} months. Next-five-session size where waves added "
            f"{m['absY_constructive']:.3f}, where they cancelled {m['absY_destructive']:.3f}. Controls: shuffled "
            f"reached p < 0.05 in {c.get('placebo_fpr', float('nan')) * 100:.1f}% of draws; an oracle p "
            f"{c.get('oracle_p', float('nan')):.4f}. {r['verdict'].split(':')[0]}.")
    what2 = {"R2a": "without news, do they bounce back", "R2b": "with news, do they keep going",
             "R2c": "do they bounce back more than matched stocks without a wave against them"}
    for tid in ("R2a", "R2b", "R2c"):
        r = by.get(tid)
        if not r:
            continue
        m = r["metrics"]
        q = f"{r['bh_q']:.3f}" if isinstance(r.get("bh_q"), float) and math.isfinite(r["bh_q"]) else "–"
        iv = m.get("interval90") or [float("nan"), float("nan")]
        lines.append(f"| {tid} | stocks that moved against their wave: {what2[tid]} (forward) | {m['mean']:+.4f} | "
                     f"{iv[0]:+.4f}..{iv[1]:+.4f} | {r['p']:.4f} | {q} | – | **{r['verdict'].split(':')[0]}** |")
        words.append(f"- **{tid}** (forward from {m['first']} to {m['last']}): {m['stocks']} stocks in {m['weeks']} "
                     f"weekly readings; weekly mean {m['mean']:+.4f} usual days of five sessions, positive in "
                     f"{m['weeks_positive']} weeks. {r['verdict'].split(':')[0]}.")
    return lines + ["", *words, "",
                    ("Reading this: the pond is the research universe's own stocks, chosen by today's lists (survivors). "
                     "A wave on the day is a description, not a forecast; only R1b-R1d ask what follows. Paper only; "
                     "nothing here places orders."), ""]

