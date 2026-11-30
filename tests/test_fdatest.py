"""What stocks do across an FDA decision date (brain/research/fdatest.py): windows, the own control, the statistic,
a trial declaration and run."""
from __future__ import annotations

import unittest
from datetime import date, timedelta
from unittest import mock

import numpy as np

from brain.research import fdatest as ft
from brain.research import promisetest as pt
from brain.research import run
from brain.research.forecast_tests import Refused, paths
from tests.util import TempHome


def calendar(first="2024-01-01", n=700):
    d, out = date.fromisoformat(first), []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return np.array(out)


def planted(seed=7, stocks=40, drop=0.04, per=6):
    """Stocks with small daily noise and, on each decision date, a fall of ``drop`` over the two sessions around it."""
    rng = np.random.default_rng(seed)
    cal = calendar()
    series, evs = {}, []
    for s in range(stocks):
        ex = rng.normal(0, 0.01, len(cal))
        ex[0] = np.nan
        for k in range(per):
            d = 60 + k * 100 + s % 40
            if d + 25 >= len(cal):
                continue
            ex[d] += np.log1p(-drop / 2)
            ex[d + 1] += np.log1p(-drop / 2)
            evs.append({"cik": str(s), "t": f"S{s:02d}", "date": cal[d], "first": cal[d - 30]})
        series[f"S{s:02d}"] = (cal, ex)
    return series, evs


class Windows(unittest.TestCase):
    def test_span_and_the_own_mean(self):
        ex = np.array([np.nan, 0.1, 0.0, -0.1, 0.2])
        ok = np.isfinite(ex)
        cum = np.cumsum(np.where(ok, ex, 0.0))
        self.assertAlmostEqual(ft.span(cum, ok, 1, 3), np.exp(-0.1) - 1)
        self.assertIsNone(ft.span(cum, ok, 0, 2))               # the first session has no return before it
        self.assertIsNone(ft.span(cum, ok, 3, 2))
        bad = ok.copy()
        bad[2] = False
        self.assertIsNone(ft.span(cum, bad, 1, 3))

    def test_an_event_needs_its_date_known_before_the_window(self):
        cal = calendar(n=300)
        ex = np.zeros(len(cal))
        ex[0] = np.nan
        ex[100] = np.log(0.9)                                    # -10% on the date's session
        on = {"t": "A", "date": cal[100], "first": cal[50]}
        late = {"t": "A", "date": cal[100], "first": cal[99]}  # named the session before the date: too late
        got = ft.stock_rows(cal, ex, [on], "U1a")
        self.assertEqual(len(got), 1)
        self.assertAlmostEqual(got[0]["move"], -0.1)
        self.assertAlmostEqual(got[0]["own"], 0.0)
        self.assertAlmostEqual(got[0]["value"], 0.1)            # positive: worse than usual
        self.assertEqual(got[0]["month"], cal[100][:7])
        self.assertEqual(ft.stock_rows(cal, ex, [late], "U1a"), [])

    def test_the_library_digest_pins_the_events(self):
        a = [{"cik": "1", "date": "2025-01-02", "first": "2024-10-01", "t": "A"}]
        b = [{"cik": "1", "date": "2025-01-03", "first": "2024-10-01", "t": "A"}]
        self.assertEqual(ft.library_digest(a), ft.library_digest(list(a)))
        self.assertNotEqual(ft.library_digest(a), ft.library_digest(b))


class Statistics(unittest.TestCase):
    def test_a_planted_fall_passes_and_its_placebo_stays_quiet(self):
        series, evs = planted()
        with mock.patch.object(ft, "N_FLIP", 2000), mock.patch.object(ft, "N_BOOT", 200):
            m = ft.evaluate(series, evs, "U1a", span_=("2024-01-01", "2026-12-31"), n_placebo=40)
        self.assertGreater(m["stat"], 0.02)
        self.assertLess(m["p"], 0.01)
        self.assertLess(m["mean_move"], -0.02)
        self.assertLessEqual(m["controls"]["placebo_fpr"], 0.15)          # about 5% by chance; 40 draws are few
        self.assertIn("worse than usual", ft.words("U1a", m))

    def test_no_fall_does_not_pass(self):
        series, evs = planted(drop=0.0)
        with mock.patch.object(ft, "N_FLIP", 2000), mock.patch.object(ft, "N_BOOT", 200):
            m = ft.evaluate(series, evs, "U1a", span_=("2024-01-01", "2026-12-31"), n_placebo=5)
        self.assertGreater(m["p"], 0.05)

    def test_months_need_enough_events(self):
        rows = [{"month": "2025-01", "value": 0.1}] * 3 + [{"month": "2025-02", "value": -5.0}] * 2
        m = ft.season_test(rows, np.random.default_rng(0), 500)
        self.assertEqual((m["months"], m["months_positive"]), (1, 1))
        self.assertAlmostEqual(m["stat"], 0.1)


class TrialRun(TempHome):
    def test_declare_then_test_writes_the_ledger_and_the_report(self):
        series, evs = planted(stocks=30)
        with mock.patch.object(ft, "N_PLACEBO", 0), mock.patch.object(ft, "N_FLIP", 2000), \
                mock.patch.object(ft, "N_BOOT", 200), mock.patch.object(ft, "TEST", ("2024-01-01", "2026-12-31")):
            with self.assertRaises(Refused):
                ft.test(self.bank, log=None, evs=evs, series=series)                 # not declared yet
            self.assertEqual(len(ft.declare(log=None, evs=evs)), 1)
            self.assertEqual(ft.declare(log=None, evs=evs), [])                       # declared once
            with self.assertRaises(Refused):
                ft.test(self.bank, log=None, evs=evs[:-1], series=series)            # another library
            out = ft.test(self.bank, log=None, evs=evs, series=series)
            self.assertEqual([r["id"] for r in out], ["U1a"])
            self.assertEqual(ft.test(self.bank, log=None, evs=evs, series=series), [])   # run once
        self.assertTrue(out[0]["gate"]["pass"])
        led, res = paths(True)
        self.assertIn("## FDA decision dates", res.read_text())
        self.assertIn("| U1a |", res.read_text())
        got = {r["id"]: r["verdict"] for r in run.verdicts(led) if r.get("kind") == "fda"}
        self.assertEqual(got["U1a"], "PASS")


if __name__ == "__main__":
    unittest.main()
