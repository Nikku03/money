"""The $100 challenge with nothing borrowed (brain/challenge3.py): the holdings, the clock, the order of choice."""
import unittest

import numpy as np
import pandas as pd

from brain import challenge as ch
from brain import challenge2 as c2
from brain import challenge3 as c3
from tests.test_challenge import data

FREE = c3.Hold("TST", "TST", "test", 5, 0.0, "2026-01-11", "2026-01-10")
PAID = c3.Hold("TST", "TST", "test", 5, 0.001, "2026-01-11", "2026-01-10")
INV = c3.Hold("TST", "TST", "test", 5, 0.0, "2026-01-11", "2026-01-10", inverse=True)


def table(opens, start="2026-01-01"):
    opens = np.asarray(opens, float)
    d = pd.date_range(start, periods=len(opens)).strftime("%Y-%m-%d")
    nxt = np.r_[opens[1:], opens[-1]]
    return pd.DataFrame({"date": d, "open": opens, "high": np.maximum(opens, nxt), "low": np.minimum(opens, nxt),
                         "close": opens})


class Holding(unittest.TestCase):
    def test_bought_at_the_first_open_and_sold_when_the_last_row_ends(self):
        B = c2.bars_from(table([10, 11, 12, 15, 9, 20, 99]), "2026-01-06")
        r = c3.hold(B, FREE, 1, 4)                              # rows 2..5: bought at 11, the last row ends at 20
        self.assertAlmostEqual(r["final"], 100 * 20 / 11)
        self.assertEqual(len(r["nav"]), 4)
        self.assertAlmostEqual(r["nav"][0], 100 * 12 / 11)      # each row is valued where it ends
        self.assertEqual(r["bought"], ["2026-01-02", 11.0])
        self.assertEqual(r["sold"], ["2026-01-05", 20.0])

    def test_a_fee_is_paid_each_way_and_nothing_for_holding(self):
        B = c2.bars_from(table([10, 10, 10, 10, 10, 10]), "2026-01-05")
        r = c3.hold(B, PAID, 0, 5)
        self.assertAlmostEqual(r["final"], 100 * 0.999 * 0.999)
        self.assertAlmostEqual(r["costs"], 100 * 0.001 + 100 * 0.999 * 0.001)

    def test_it_can_never_be_worth_more_than_the_asset_rose(self):
        rng = np.random.default_rng(3)
        opens = 100 * np.exp(np.cumsum(rng.normal(0, 0.05, 80)))
        B = c2.bars_from(table(opens), "2026-12-31")
        for s in range(0, 60):
            r = c3.hold(B, PAID, s, 10)
            self.assertLessEqual(r["final"], 100 * B.end[s + 9] / B.px[s])      # no leverage: at most the move
            self.assertGreater(r["final"], 0)

    def test_yen_gain_when_a_dollar_buys_fewer_of_them(self):
        df = table([150, 150, 150, 150, 150, 120, 120])         # yen per dollar falls: the yen is worth more
        B = c2.bars_from(df, "2026-01-05")
        B.px, B.end = 1.0 / B.px, 1.0 / B.end                   # what hold_bars does for an inverse quote
        self.assertAlmostEqual(c3.hold(B, INV, 0, 5)["final"], 100 * 150 / 120)


class Clock(unittest.TestCase):
    def test_later_prices_change_nothing(self):
        rng = np.random.default_rng(5)
        df = table(100 * np.exp(np.cumsum(rng.normal(0, 0.03, 60))))
        last = df["date"].iloc[39]
        a = c3.hold_windows(c2.bars_from(df, last), FREE, "2026-01-01")
        later = df.copy()
        later.loc[41:, ["open", "high", "low", "close"]] *= 7.0     # everything after the instant the last row ends
        later.loc[40, ["high", "low", "close"]] *= 7.0
        b = c3.hold_windows(c2.bars_from(later, last), FREE, "2026-01-01")
        self.assertEqual(list(a), list(b))
        self.assertEqual(len(a), 40 - FREE.rows + 1)

    def test_the_study_reads_no_row_that_ends_after_the_morning_of_october_1(self):
        for h in c3.HOLDS:
            self.assertLess(h.known, c3.START, h.key)
            self.assertLessEqual(c3.START, h.first, h.key)
        by = {h.key: h for h in c3.HOLDS}
        self.assertEqual(by["HBTC"].known, "2026-09-30")        # ends at 8 pm New York on September 30
        self.assertEqual(by["HEUR"].known, "2026-09-29")        # a summer row dated the 30th ends on October 1
        self.assertEqual(by["HJPY"].known, "2026-09-29")
        self.assertEqual(c3.KNOWN, "2026-09-30")
        self.assertLess(c3.KNOWN, c3.START)

    def test_the_month(self):
        days = pd.bdate_range(c3.START, c3.END)                 # no market holiday in October
        self.assertEqual(len(days), c3.SESSIONS)
        self.assertEqual(c3.SESSIONS, 22)


class NothingBorrowed(unittest.TestCase):
    def test_the_stock_rules_are_the_first_runs_and_have_no_ceiling(self):
        self.assertEqual(c3.STOCK_RULES, ch.CANDIDATES)
        D = data(n=6, m=2)
        D.chance[:] = [[0.9, 0.1]] * 6
        D.open[:, 0] = [10, 10, 100, 400, 800, 800]             # thirty times its price by the second session
        D.close[:, 0] = [10, 30, 300, 400, 800, 800]            # and it keeps rising after $1,000 is passed
        D.raw_open[:], D.raw_close[:] = D.open, D.close
        rule = ch.Rule("S1d", "chance", 1, 1)
        capped = ch.simulate(D, rule, 1, 5)
        free = ch.simulate(D, rule, 1, 5, target=c3.OPEN)
        self.assertIsNotNone(capped["hit"])
        self.assertIsNone(free["hit"])
        self.assertGreater(free["final"], capped["final"])

    def test_a_stock_book_is_never_worth_more_than_its_stocks_rose(self):
        for seed in range(3):
            D = data(n=30, m=8, seed=seed)
            best = np.nanmax(np.maximum(D.close[1:], D.open[1:])) / np.nanmin(np.minimum(D.close[1:], D.open[1:]))
            for rule in c3.STOCK_RULES:
                r = ch.simulate(D, rule, 1, 29, target=c3.OPEN)
                self.assertLessEqual(max(r["nav"]), 100 * best + 1e-9, rule.key)
                self.assertGreaterEqual(min(r["nav"]), 0.0, rule.key)       # nothing borrowed: it cannot go below zero

    def test_twenty_rules_and_none_carries_leverage(self):
        keys = [r.key for r in c3.STOCK_RULES] + [h.key for h in c3.HOLDS]
        self.assertEqual(len(keys), 20)
        self.assertEqual(len(set(keys)), 20)
        for h in c3.HOLDS:
            self.assertFalse(hasattr(h, "lev"))
            self.assertIn("hold", c3.label(h.key))
        self.assertIsNone(c3.DECLARED) if c3.DECLARED is None else self.assertIn(c3.DECLARED, keys)


class Orders(unittest.TestCase):
    def test_each_holding_in_turn_with_its_fill_prices(self):
        D = data(n=8, m=3, seed=2)
        D.chance[:] = 0.0
        D.chance[0:3, 0], D.chance[3:, 2] = 0.9, 0.9            # T0 first; T2 from the fourth morning
        r = ch.simulate(D, ch.Rule("S1d", "chance", 1, 1), 1, 7, target=c3.OPEN, diary=True)
        res = {"rule": "S1d", "last": str(D.dates[-1]), **r}
        col = {"open": D.raw_open, "close": D.raw_close}
        px = lambda t, day, c: float(col[c][list(D.dates).index(day), D.names.index(t)])     # noqa: E731
        rows = c3.book(res, px)
        self.assertEqual([h["t"] for h in rows], ["T0", "T2"])
        self.assertEqual((rows[0]["in"], rows[0]["out"], rows[0]["at"]), ("2026-01-02", "2026-01-05", "the open"))
        self.assertAlmostEqual(rows[0]["buy"], D.raw_open[1, 0])
        self.assertAlmostEqual(rows[0]["sell"], D.raw_open[4, 0])
        self.assertAlmostEqual(rows[0]["paid"], 100.0)
        self.assertAlmostEqual(rows[1]["paid"], rows[0]["got"], places=2)   # the money moves on whole
        self.assertEqual((rows[1]["out"], rows[1]["at"]), ("2026-01-08", "the close"))
        self.assertAlmostEqual(rows[1]["got"], r["final"])
        self.assertAlmostEqual(rows[1]["sell"], D.raw_close[7, 2])

    def test_a_plain_holding_is_one_buy_and_one_sale(self):
        B = c2.bars_from(table([10, 11, 12, 15, 9, 20, 99]), "2026-01-06")
        res = {"rule": "HBTC", "log": [], **c3.hold(B, FREE, 1, 4)}
        rows = c3.book(res, None)
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["buy"], rows[0]["sell"]), (11.0, 20.0))
        self.assertAlmostEqual(rows[0]["got"], 100 * 20 / 11)


class Choice(unittest.TestCase):
    def row(self, key, fin):
        fin = np.array(fin, float)
        return {"key": key, "k1": float((fin >= 1000).mean()), "x5": float((fin >= 500).mean()),
                "x2": float((fin >= 200).mean()), "mean": float(fin.mean())}

    def test_the_order_of_choice(self):
        rows = [self.row("A", [100, 100, 100, 5000]),           # one window in four at $1,000+
                self.row("B", [900, 900, 900, 900]),            # never $1,000, always $500+
                self.row("C", [250, 250, 250, 250]),            # always $200+
                self.row("D", [150, 150, 150, 150]),
                self.row("E", [100, 100, 100, 1000]),           # ties A on $1,000+, lower mean
                self.row("F", [600, 100, 100, 1000])]           # ties A on $1,000+, more at $500+
        self.assertEqual([r["key"] for r in c3.order(rows)], ["F", "A", "E", "B", "C", "D"])

    def test_the_shares_count_the_end_of_each_window(self):
        r = c3.stats("HBTC", np.array([1000.0, 999.99, 500.0, 200.0, 99.0, 49.0, 100.0, 150.0]), 4, "a", "b")
        self.assertAlmostEqual(r["k1"], 1 / 8)
        self.assertAlmostEqual(r["x5"], 3 / 8)
        self.assertAlmostEqual(r["x2"], 4 / 8)
        self.assertAlmostEqual(r["lost"], 2 / 8)
        self.assertAlmostEqual(r["half_lost"], 1 / 8)
        self.assertEqual(r["apart"], 2)
        self.assertEqual(r["k1_apart"], 1)


if __name__ == "__main__":
    unittest.main()
