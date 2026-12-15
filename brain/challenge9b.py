"""The ninth run, second declaration (9b): the same short trades with the pacing repaired.

The first declaration (``brain/challenge9.py``) answered CASH: every one of its 28 candidates had a study month
with fewer than four trades. The cause was its bar, not the market: the bar was the level a setup's best stock
cleared at 2 of 5 closes over the 250 closes before a month, and the largest moves bunch in results seasons, so
February, May, August and November cleared it on most days and December, June and September hardly ever (one
setup: 19 of 20 closes in February 2024, none in December 2024). The person had asked for the opposite: "dont go
placing 10 trades on first day and nothing for whole month ... like 2 trades/week". That answer stands as
recorded. This is a new id with one thing changed.

  what changed       the pacing only. The bar is now set afresh at every close: the level the setup's best stock
                     cleared at 12 of the 20 closes before it, so it follows the season; and no more than
                     three buys in any five sessions. The three numbers (20 closes, 12 of them,
                     three in five) were picked on counts alone, on the 15 months before the study (2022-10 to
                     2023-12): of the settings counted, this one traded closest to twice a week (1.76 to 2.32 a
                     week across the fixed setups) with no month under four trades. No result of any trade was
                     read in picking them.
  what did not       the menu (510 small caps, 430 mid caps), what can be bought, the trader (one order a day,
                     two open at most, the stop two usual days under the entry, the five-session rest, the sizes
                     H and R, the brake, the costs), the seven setups, the 28 candidates, the order of choice
                     (out under $425 in the worst study month; out under 1.5 trades a week or under 4 in some
                     month; then the highest mean month-end; CASH if that is not above $500), the blind draws,
                     and the readings N1-N6.
  one addition       the person asked to see trades. If the answer is CASH again, the first candidate by the
                     order (if none passes the bars, the one with the highest mean month-end) is run on November
                     all the same, once, and shown as a demonstration: what the best of them would have done,
                     not what the rules say to hold.

What the agent knew when it drew this up: everything the first declaration lists, and now the first study's whole
table (the 28 candidates' month-ends and trades on 2024-01 to 2026-10: almost all ended a month under $500 on
average, no setup's picks were ahead of blind draws, the menu held ended at $507.11). So this repair was made
after those results were seen. It changes how often the trader trades, not what it picks, and the choice is
again made by the order above on months before November; but it is a second look at the same months, 56
candidates in all, and the best of them is flattered that much more. No price of November has been read by
either declaration at this point. Paper only: nothing here places an order.

Run with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1:
  python -m brain challenge9 data [--run]  the daily bars (shared)
  python -m brain challenge9b study        months to 2026-10 only; reads nothing after 2026-10-30
  python -m brain challenge9b run          November, once, with DECLARED
  python -m brain challenge9b show | after | trades
"""
from __future__ import annotations

import json

from brain import challenge
from brain import challenge9 as c9
from brain.bank import Bank

PACE = {"look": 20, "clear": 0.6, "cap": (3, 5)}
TITLE = "The ninth run's second study (9b: the pacing repaired)"
# Set after the study, before November is run.
DECLARED: str | None = None


def shown_for(rows: list[dict]) -> str:
    """The candidate run as a demonstration when the answer is CASH."""
    ranked = c9.order(rows)
    return ranked[0]["key"] if ranked else max(rows, key=lambda r: (r["mean"], r["median"]))["key"]


def study(D: c9.Data9, jobs: int = 1, log=print) -> dict:
    st = c9.study(D, jobs=jobs, log=log, pace=PACE)
    st.update(title=TITLE, pace=PACE)
    return st


def show_study(st: dict) -> None:
    c9.show_study(st)
    if c9.choose(st["rows"]) == "CASH":
        print(f"  shown on November all the same, as a demonstration and not as the holding: {shown_for(st['rows'])}")


def cmd(a) -> int:
    bank = Bank()
    od = challenge.out_dir()
    sp, rp, ap = od / "study9b-2026-11.json", od / "run9b-2026-11.json", od / "after9b-2026-11.json"
    if a.what == "study":
        D = c9.cached(bank, c9.KNOWN, build=False)
        assert str(D.base.dates[-1]) <= c9.KNOWN
        st = study(D, jobs=a.jobs)
        sp.write_text(json.dumps(st, indent=1))
        show_study(st)
        return 0
    if a.what == "run":
        if DECLARED is None:
            raise SystemExit("nothing declared: read the study, set challenge9b.DECLARED, commit, then run")
        if rp.exists() and not a.again:
            raise SystemExit(f"already run once: {rp} (python -m brain challenge9b show)")
        shown = shown_for(json.loads(sp.read_text())["rows"]) if DECLARED == "CASH" else None
        res = c9.run(c9.cached(bank, c9.END, build=False), DECLARED, pace=PACE, shown=shown)
        res["title"] = "The ninth run, second declaration (9b)"
        rp.write_text(json.dumps(res, indent=1))
        c9.show_run(res)
        return 0
    if a.what == "after":
        if not rp.exists():
            raise SystemExit("not run yet: the after-the-fact table is read only once the declared run is saved")
        if not ap.exists():
            ap.write_text(json.dumps(c9.after(c9.cached(bank, c9.END, build=False), pace=PACE), indent=1))
        res = json.loads(rp.read_text())
        c9.show_after(json.loads(ap.read_text()), res.get("shown", {}).get("key") or res["key"])
        return 0
    if a.what == "trades":
        if not rp.exists():
            raise SystemExit("not run yet")
        res = json.loads(rp.read_text())
        c9.show_trades(res.get("shown") or res)
        return 0
    if sp.exists():
        show_study(json.loads(sp.read_text()))
    if rp.exists():
        c9.show_run(json.loads(rp.read_text()))
    elif not sp.exists():
        raise SystemExit("nothing yet: python -m brain challenge9 data, then python -m brain challenge9b study")
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("challenge9b", help="the ninth run's second declaration: the same short trades with the pacing "
                                           "repaired (docs/CHALLENGE.md)")
    p.add_argument("what", choices=("study", "run", "show", "after", "trades"))
    p.add_argument("--jobs", type=int, default=1, help="study: months run side by side")
    p.add_argument("--again", action="store_true", help="run: again over a saved one (say why)")
    p.set_defaults(fn=cmd)
