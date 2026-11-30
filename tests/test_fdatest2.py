"""How big a move, and which stocks lean down, across an FDA decision (brain/research/fdatest2.py)."""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from brain.research import fdatest2 as f2
from brain.research import run
from brain.research.forecast_tests import Refused, paths
from tests.test_fdatest import calendar
from tests.util import TempHome


def planted(seed=11, stocks=40, per=5, thin_drop=0.10, first="2022-01-03", n=1100):
    """Stocks with daily noise; half trade thinly and fall ``thin_drop`` across each decision, half trade deeply and
    do not. Every decision also moves a stock by several of its usual moves, either way."""
    rng = np.random.default_rng(seed)
    cal = calendar(first, n)
    series, evs = {}, []
    for s in range(stocks):
        thin = s % 2 == 0
        ex = rng.normal(0, 0.02 if thin else 0.01, len(cal))
        ex[0] = np.nan
        dollar = np.full(len(cal), 1e6 if thin else 2e8) * rng.uniform(0.8, 1.2, len(cal))
        for k in range(per):
            d = 300 + k * 150 + (s * 7) % 60
            if d + 25 >= len(cal):
                continue
            jump = rng.normal(0, 0.06 if thin else 0.03)
            ex[d] += jump + (np.log1p(-thin_drop) if thin else 0.0)
            evs.append({"cik": str(s), "t": f"S{s:02d}", "date": cal[d], "first": cal[d - 30]})
        series[f"S{s:02d}"] = (cal, ex, dollar)
    return series, evs


class Pieces(unittest.TestCase):
    def test_usual_move_dollar_volume_and_groups(self):
        ex = np.r_[np.nan, np.tile([0.01, -0.01], 200)]
        self.assertAlmostEqual(f2.usual_move(ex, 300), np.std(ex[50:300], ddof=1) * np.sqrt(2))
        self.assertIsNone(f2.usual_move(ex, 100))                     # under SD_MIN sessions before
        dollar = np.r_[np.full(50, np.nan), np.arange(1, 101) * 1e5]
        self.assertAlmostEqual(f2.dollar_volume(dollar, 110), np.median(np.arange(1, 61) * 1e5))
        self.assertIsNone(f2.dollar_volume(dollar, 60))               # under DV_MIN sessions with volume
        self.assertEqual(f2.group_of(1e6), "thin (under $5M a day)")
        self.assertEqual(f2.group_of(2e7), "middling ($5M-$50M a day)")
        self.assertEqual(f2.group_of(1e9), "deep ($50M+ a day)")
        self.assertIsNone(f2.group_of(None))

    def test_a_row_knows_only_the_close_before(self):
        cal = calendar("2022-01-03", 600)
        ex = np.zeros(len(cal))
        ex[0] = np.nan
        ex[1:400] = np.tile([0.01, -0.01], 200)[:399]
        dollar = np.full(len(cal), 1e6)
        ex[400] = np.log(0.7)                                       # -30% on the date's session
        dollar[400:] = 1e9                                          # volume after the date must not count
        row = f2.stock_rows(cal, ex, dollar, [{"t": "A", "date": cal[400], "first": cal[300]}])[0]
        self.assertAlmostEqual(row["move"], -0.3)
        self.assertEqual(row["group"], "thin (under $5M a day)")
        self.assertAlmostEqual(row["sd2"], f2.usual_move(ex, 400))
        late = {"t": "A", "date": cal[400], "first": cal[399]}
        self.assertEqual(f2.stock_rows(cal, ex, dollar, [late]), [])

    def test_ranks_and_the_range(self):
        self.assertAlmostEqual(f2.rank_corr([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(f2.rank_corr([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertEqual(f2.rank_corr([1, 1, 1], [1, 2, 3]), 0.0)
        r = f2.range_for({"z": [-2, -1, 0, 1, 2]}, 0.1)
        self.assertAlmostEqual(r[0], np.expm1(-0.2))
        self.assertAlmostEqual(r[4], np.expm1(0.2))
        self.assertAlmostEqual(f2.pinball(np.zeros(5), 0.0), 0.0)


class Statistics(unittest.TestCase):
    def test_a_planted_lean_and_a_wide_range_pass(self):
        series, evs = planted()
        span = ("2022-01-01", "2026-12-31")
        with mock.patch.object(f2, "TRAIN", span), mock.patch.object(f2, "N_BOOT", 200):
            tab = f2.fit(series, evs)
            r = f2.evaluate(series, evs, "U2a", tab, span_=span, n_placebo=20, n_flip=2000)
            u = f2.evaluate(series, evs, "U3a", tab, span_=span, n_placebo=20, n_flip=2000)
        self.assertLess(tab["z"][0], -2.0)                          # decisions move several usual moves
        self.assertGreater(r["stat"], 0)
        self.assertLess(r["p"], 0.05)
        self.assertTrue(0.55 <= r["cover68"] <= 0.80)
        self.assertLess(r["base_cover68"], r["cover68"])
        self.assertLessEqual(r["controls"]["placebo_fpr"], 0.15)
        self.assertGreater(u["stat"], 0.2)
        self.assertLess(u["p"], 0.05)
        self.assertLessEqual(u["controls"]["placebo_fpr"], 0.15)
        self.assertLess(u["groups"]["thin (under $5M a day)"]["mean"], u["groups"]["deep ($50M+ a day)"]["mean"])
        self.assertIn("thin trading", f2.words("U3a", u))
        self.assertIn("decision range held", f2.words("U2a", r))

    def test_no_lean_does_not_pass(self):
        series, evs = planted(thin_drop=0.0, seed=3)
        span = ("2022-01-01", "2026-12-31")
        with mock.patch.object(f2, "TRAIN", span), mock.patch.object(f2, "N_BOOT", 200):
            tab = f2.fit(series, evs)
            u = f2.evaluate(series, evs, "U3a", tab, span_=span, n_placebo=0, n_flip=2000)
        self.assertGreater(u["p"], 0.05)

    def test_the_coverage_gate(self):
        m = {"stat": 0.01, "p": 0.01, "controls": {"pass": True}, "cover68": 0.60, "cover90": 0.90}
        self.assertFalse(f2.gate_of("U2a", m)["pass"])
        self.assertTrue(f2.gate_of("U2a", {**m, "cover68": 0.68})["pass"])
        self.assertTrue(f2.gate_of("U3a", m)["pass"])


class TrialRun(TempHome):
    def test_declare_then_test_writes_the_ledger_and_the_report(self):
        series, evs = planted(stocks=30)
        span = ("2022-01-01", "2026-12-31")
        with mock.patch.object(f2, "TRAIN", span), mock.patch.object(f2, "TEST", span), \
                mock.patch.object(f2, "N_PLACEBO", 0), mock.patch.object(f2, "N_FLIP", 2000), \
                mock.patch.object(f2, "N_BOOT", 200):
            tab = f2.fit(series, evs)
            with self.assertRaises(Refused):
                f2.test(self.bank, log=None, evs=evs, series=series, table=tab)          # not declared yet
            self.assertEqual(len(f2.declare(log=None, evs=evs, table=tab)), 2)
            self.assertEqual(f2.declare(log=None, evs=evs, table=tab), [])                # declared once
            with self.assertRaises(Refused):
                f2.test(self.bank, log=None, evs=evs, series=series, table={**tab, "z": [0, 0, 0, 0, 0]})
            out = f2.test(self.bank, log=None, evs=evs, series=series, table=tab)
            self.assertEqual([r["id"] for r in out], ["U2a", "U3a"])
            self.assertEqual(f2.test(self.bank, log=None, evs=evs, series=series, table=tab), [])   # run once
        led, res = paths(True)
        text = res.read_text()
        self.assertIn("| U2a |", text)
        self.assertIn("| U3a |", text)
        got = {r["id"]: r["verdict"] for r in run.verdicts(led) if r.get("kind") == "fda"}
        self.assertEqual(got["U3a"], "PASS")


if __name__ == "__main__":
    unittest.main()
