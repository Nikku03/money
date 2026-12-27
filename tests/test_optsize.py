"""Our size forecasts against past option quotes (brain/freedata.py, brain/optsize.py, brain/research/optiontest.py):
the pairing, the settlement, what each side gets, the choice of rows, and the four declared readings."""
from __future__ import annotations

import unittest
from math import pi, sqrt

import numpy as np

from brain import freedata, optsize
from brain.research import optiontest as ot
from brain.research import run
from brain.research.forecast_tests import Refused, paths
from tests.util import TempHome

D = freedata.daynum
MON = D("2022-03-07")                                             # a Monday
SESSIONS = np.array([MON + 7 * w + d for w in range(6) for d in range(5)])


class Px:
    """Raw closes: AAA walks up a dollar a session, GONE stops trading on the third session."""

    def __init__(self, **more):
        self.d = {"SPY": (SESSIONS, np.full(len(SESSIONS), 400.0)),
                  "AAA": (SESSIONS, 100.0 + np.arange(len(SESSIONS))),
                  "GONE": (SESSIONS[:3], np.array([50.0, 50.0, 50.0])), **more}

    def of(self, t):
        return self.d.get(t)


def quotes(*rows) -> dict:
    """(day, symbol, expiry, strike, call bid, call ask, put bid, put ask)"""
    c = list(zip(*rows))
    return {"day": np.array(c[0], np.int32), "sym": np.array(c[1]), "exp": np.array(c[2], np.int32),
            **{k: np.array(c[j], np.float32) for j, k in enumerate(("strike", "cbid", "cask", "pbid", "pask"), 3)},
            "vol": np.full(len(rows), 0.4, np.float32)}


class Free(unittest.TestCase):
    def test_a_weekend_snapshot_is_the_friday_before(self):
        fri = MON + 4
        got = freedata.session(np.array([fri, fri + 1, fri + 2, fri + 3, MON - 1]), SESSIONS)
        self.assertEqual(got.tolist(), [fri, fri, fri, fri + 3, -1])

    def test_months_and_days(self):
        self.assertEqual(freedata.months("2022-11", "2023-02"), ["2022-11", "2022-12", "2023-01", "2023-02"])
        self.assertEqual(freedata.iso(D("2024-02-29")), "2024-02-29")

    def test_a_call_and_a_put_of_one_strike_share_a_row(self):
        import pandas as pd
        base = {"date": "2022-03-07", "act_symbol": "AAA", "expiration": "2022-03-18", "strike": 100.0, "vol": 0.4}
        d = freedata.pairs(pd.DataFrame([{**base, "call_put": "Call", "bid": 1.0, "ask": 1.2},
                                         {**base, "call_put": "Put", "bid": 0.9, "ask": 1.1},
                                         {**base, "strike": 105.0, "call_put": "Call", "bid": 0.1, "ask": 0.2}]))
        self.assertEqual(d["day"].tolist(), [MON, MON])
        self.assertAlmostEqual(float(d["pask"][0]), 1.1, places=5)
        self.assertTrue(np.isnan(d["pbid"][1]))                       # a side without a quote


class Pairs(unittest.TestCase):
    def test_the_average_payoff(self):
        self.assertAlmostEqual(float(optsize.norm_pay(np.array([0.0]), np.array([2.0]))[0]), 2 * sqrt(2 / pi))
        self.assertAlmostEqual(float(optsize.norm_pay(np.array([-9.0]), np.array([1.0]))[0]), 9.0, places=6)
        rng = np.random.default_rng(1)
        self.assertAlmostEqual(float(optsize.norm_pay(np.array([1.0]), np.array([2.0]))[0]),
                               float(np.abs(1 + 2 * rng.standard_normal(400000)).mean()), places=2)

    def test_the_nearest_strike_with_two_live_quotes(self):
        e = MON + 11
        d = quotes((MON, "AAA", e, 100.0, 0.0, 1.0, 1.0, 1.2),        # no bid for the call
                   (MON, "AAA", e, 101.0, 1.0, 1.2, 1.9, 2.1), (MON, "AAA", e, 95.0, 5.0, 5.2, 0.3, 0.4))
        z = optsize.month_pairs(d, Px(), SESSIONS, {})
        self.assertEqual(z["strike"].tolist(), [101.0])

    def test_settled_on_the_close_at_expiry(self):
        fri, hol = MON + 11, MON + 12                                  # the second expiry falls on a Saturday
        d = quotes((MON, "AAA", fri, 100.0, 1, 1.2, 1, 1.2), (MON, "AAA", hol, 100.0, 1, 1.2, 1, 1.2),
                   (MON, "AAA", MON + 400, 100.0, 1, 1.2, 1, 1.2), (MON, "GONE", fri, 50.0, 1, 1.2, 1, 1.2))
        z = optsize.month_pairs(d, Px(), SESSIONS, {"AAA": [MON + 3]})
        at = {(s, int(e)): k for k, (s, e) in enumerate(zip(z["sym"], z["exp"]))}
        self.assertEqual(z["end"][at["AAA", fri]], 109.0)
        self.assertEqual(z["n"][at["AAA", fri]], 9)
        self.assertEqual(z["end"][at["AAA", hol]], 109.0)
        self.assertTrue(np.isnan(z["end"][at["AAA", MON + 400]]))      # not expired yet
        self.assertTrue(np.isnan(z["end"][at["GONE", fri]]))
        self.assertTrue(z["split"][at["AAA", fri]])
        self.assertFalse(z["split"][at["GONE", fri]])
        self.assertEqual(optsize.usable(z).tolist(), [False] * 4)      # split, split, ahead, gone

    def test_a_stale_line_is_left_out(self):
        d = quotes((MON, "AAA", MON + 11, 100.0, 4.0, 4.2, 1.0, 1.2), (MON, "AAA", MON + 18, 100.0, 1.0, 1.2, 1.0, 1.2))
        self.assertEqual(optsize.usable(optsize.month_pairs(d, Px(), SESSIONS, {})).tolist(), [False, True])


def table(px=None, days=(MON, MON + 4), exps=(MON + 11, MON + 18), size=0.05, reports=None) -> dict:
    """AAA quoted on ``days`` at ``exps``, joined to a W1 size of ``size``."""
    px = px or Px()
    a = {int(d): float(c) for d, c in zip(*px.of("AAA"))}
    d = quotes(*[(x, "AAA", e, a[x], 1.0, 1.2, 1.0, 1.2) for x in days for e in exps])
    P = optsize.month_pairs(d, px, SESSIONS, {})
    S = {"t": np.array(["AAA"]), "cal": SESSIONS, "size": np.full((1, len(SESSIONS)), size), "ok": np.ones((1, len(SESSIONS)), bool),
         "base": np.full((1, len(SESSIONS)), size), "adj": np.array([px.of("AAA")[1]])}
    return optsize.join(P, S, reports or {})


class Rows(unittest.TestCase):
    def test_what_each_side_gets(self):
        W = optsize.weekly(table())
        self.assertEqual(W["sess"].tolist(), [MON + 4])                # the week's last snapshot
        self.assertEqual(W["exp"].tolist(), [MON + 11])                # the nearest expiry, five sessions out
        self.assertAlmostEqual(float(W["paid"][0]), 5 / 104)           # 104 then, 109 at expiry
        self.assertAlmostEqual(float(W["buy"][0]), (5 - optsize.FEE) / 2.4 - 1, places=5)
        self.assertAlmostEqual(float(W["sell"][0]), (2.0 - 5 - optsize.FEE) / 2.2, places=5)
        self.assertAlmostEqual(float(W["gap"][0]), 0.4 / 2.2, places=5)
        self.assertAlmostEqual(float(W["ratio"][0]), 0.05 * 104 / 2.2, places=4)          # five sessions: the size as it is
        self.assertAlmostEqual(float(W["ratio2"][0]), 0.05 * sqrt(2) * 104 / 2.2, places=4)  # ten, on the next expiry

    def test_later_prices_change_the_payoff_and_nothing_else(self):
        up = 100.0 + np.arange(len(SESSIONS))
        down = up.copy()
        down[5:] = 60.0
        a, b = optsize.weekly(table()), optsize.weekly(table(Px(AAA=(SESSIONS, down))))
        for k in ("sess", "exp", "priced", "said", "ratio", "ratio2", "gap"):
            np.testing.assert_allclose(a[k], b[k])
        self.assertAlmostEqual(float(b["paid"][0]), 44 / 104)

    def test_a_report_due_by_last_years_date_is_left_out(self):
        near, far = freedata.iso(MON + 9 - 364), freedata.iso(MON + 60 - 364)
        self.assertEqual(len(optsize.weekly(table(reports={"AAA": [near]}))["sess"]), 0)
        self.assertEqual(len(optsize.weekly(table(reports={"AAA": [far]}))["sess"]), 1)
        # a report that did come, but could not be foreseen from last year's, stays in
        self.assertEqual(len(optsize.weekly(table(reports={"AAA": [freedata.iso(MON + 9)]}))["sess"]), 1)

    def test_two_price_sources_must_agree(self):
        P = table()
        self.assertTrue(P["agree"].all())
        px = Px()
        P = optsize.month_pairs(quotes((MON + 4, "AAA", MON + 11, 104.0, 1, 1.2, 1, 1.2)), px, SESSIONS, {})
        S = {"t": np.array(["AAA"]), "cal": SESSIONS, "size": np.full((1, 30), 0.05), "base": np.full((1, 30), 0.05),
             "ok": np.ones((1, 30), bool), "adj": np.array([np.full(30, 100.0)])}      # the bank says it never moved
        self.assertFalse(optsize.join(P, S, {})["agree"][0])

    def test_across_a_report(self):
        rep = MON + 8                                                    # Tuesday of the second week
        E = {"t": np.array(["AAA"] * 2), "rep": np.array([rep] * 2), "sess": np.array([MON, MON + 4]),
             "m1": np.array([0.08, 0.10]), "dv": np.array([0.01, 0.01]), "vix": np.array([20.0, 20.0])}
        R = optsize.reports(table(exps=(MON + 8, MON + 11, MON + 18)), E, SESSIONS)
        self.assertEqual(R["sess"].tolist(), [MON + 4])                  # the later snapshot
        self.assertEqual(R["exp"].tolist(), [MON + 11])                  # the session after the report still trades
        var = (0.10 * optsize.SD) ** 2 + 2 * 0.01 ** 2 + 5 * 0.04 / 252 * optsize.MARKET
        self.assertAlmostEqual(float(R["said"][0]), sqrt(var) / optsize.SD, places=6)
        late = optsize.reports(table(days=(MON + 7,)), {**E, "sess": np.array([MON, MON + 3])}, SESSIONS)
        self.assertEqual(len(late["sess"]), 0)                           # a snapshot the session before does not count


def planted(kind: str, weeks=130, stocks=60, seed=5) -> dict:
    """Weeks of pairs. ``knows``: the forecast sees the true size, the price a blurred one. ``noise``: the price is
    right, each quote is off by chance, and the forecast knows nothing."""
    rng = np.random.default_rng(seed)
    n = weeks * stocks
    true = np.exp(rng.normal(np.log(0.06), 0.4, n))
    blur = 0.5 if kind == "knows" else 0.0
    fair = true * np.exp(rng.normal(0, blur, n)) if blur else true
    q1, q2 = (np.exp(rng.normal(0, 0.15, n)) if kind == "noise" else np.ones(n) for _ in range(2))
    said = true * np.exp(rng.normal(0, 0.05, n)) if kind == "knows" else np.exp(rng.normal(np.log(0.06), 0.02, n)) * true / 0.06
    priced = fair * q1
    paid = np.abs(true * optsize.SD * rng.standard_normal(n))
    gap = np.full(n, 0.04)
    sess = np.repeat(D("2020-01-03") + 7 * np.arange(weeks), stocks)
    return {"sym": np.tile([f"S{k}" for k in range(stocks)], weeks), "sess": sess, "rep": sess, "exp": sess + 7,
            "n": np.full(n, 5), "gap": gap, "priced": priced, "said": said, "paid": paid, "ratio": said / priced,
            "ratio2": said / (fair * q2), "got": paid / priced, "buy": paid / (priced * 1.02) - 1,
            "sell": (priced * 0.98 - paid) / priced, "buy_mid": paid / priced - 1, "sell_mid": 1 - paid / priced,
            "base": said / priced, "base2": said / (fair * q2)}


class Readings(unittest.TestCase):
    def test_a_forecast_that_knows_more_passes(self):
        R = planted("knows")
        for tid in ("O2a", "O2b"):
            m = ot.evaluate(R, tid, n_flip=999, n_placebo=20)
            self.assertTrue(ot.gate_of(m)["pass"], (tid, m))
            self.assertIn("pairs of 60 stocks", ot.words(tid, m))
        self.assertGreater(m["buy"], m["all_buy"])

    def test_noise_in_a_quote_does_not_look_like_skill(self):
        m = ot.evaluate(planted("noise"), "O2a", n_flip=999, n_placebo=5)
        self.assertGreater(m["own_quote"], 0.05)                          # its own quote would have fooled us
        self.assertLess(abs(m["stat"]), 0.03)
        self.assertFalse(ot.gate_of(m)["pass"])

    def test_only_quotes_within_the_gap_and_weeks_with_enough_stocks(self):
        R = planted("noise", weeks=3)
        R["gap"][:60] = 0.2
        self.assertEqual([len(g) for g in ot.groups(R, "O2b")], [60, 60])
        self.assertEqual([len(g) for g in ot.groups(R, "O2a")], [60, 60, 60])
        R["got"][60:105] = np.nan
        self.assertEqual([len(g) for g in ot.groups(R, "O2b")], [60])

    def test_buy_the_highest_fifth_and_sell_the_lowest(self):
        b, s = ot.sides(np.arange(10.0))
        self.assertEqual((sorted(b.tolist()), sorted(s.tolist())), ([8, 9], [0, 1]))


class Declared(TempHome):
    def test_declare_then_run_once_and_the_page(self):
        with self.assertRaises(Refused):
            ot.test(log=None, data=({}, {}))                          # nothing declared
        self.assertEqual([r["id"] for r in ot.declare(log=None)], list(ot.IDS))
        self.assertEqual(ot.declare(log=None), [])
        R = planted("knows")
        out = ot.test(log=None, data=({"week": R, "report": R}, {"pairs": 1}), n_flip=999, n_placebo=20)
        self.assertEqual(len(out), 4)
        self.assertEqual(ot.test(log=None), [])                       # once
        led, res = paths(True)
        self.assertEqual({r["id"]: r["verdict"] for r in run.verdicts(led)}, dict.fromkeys(ot.IDS, "PASS"))
        page = res.read_text()
        self.assertIn("## Options: our sizes against their price", page)
        self.assertIn("**O2b**", page)


if __name__ == "__main__":
    unittest.main()
