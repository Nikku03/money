"""The $100 challenge with currencies and crypto: the clock, the stop, the target, the pyramid (brain/challenge2.py)."""
import unittest

import numpy as np
import pandas as pd

from brain import challenge2 as c2

FREE = c2.Market("TST", "TST", "test", 10, 0.0, 0.0, (10,))
PAID = c2.Market("TST", "TST", "test", 10, 0.001, 0.0005, (10,))


def table(opens, highs=None, lows=None, start="2026-01-01"):
    opens = np.asarray(opens, float)
    d = pd.date_range(start, periods=len(opens)).strftime("%Y-%m-%d")
    nxt = np.r_[opens[1:], opens[-1]]
    hi = np.maximum(opens, nxt) if highs is None else np.asarray(highs, float)
    lo = np.minimum(opens, nxt) if lows is None else np.asarray(lows, float)
    return pd.DataFrame({"date": d, "open": opens, "high": hi, "low": lo, "close": nxt})


def flat(n=30, px=100.0):
    return [px] * n


class Clock(unittest.TestCase):
    def test_rows_after_last_are_dropped_and_a_day_ends_at_the_next_open(self):
        df = table([10, 11, 12, 13, 14])
        B = c2.bars_from(df, "2026-01-03")
        self.assertEqual(list(B.dates), ["2026-01-01", "2026-01-02", "2026-01-03"])
        self.assertEqual(list(B.px), [10, 11, 12])
        self.assertEqual(list(B.end), [11, 12, 13])     # the last day ends at the next row's open, nothing later
        df.loc[4, ["open", "high", "low", "close"]] = 999.0
        df.loc[3, ["high", "low", "close"]] = 999.0
        B2 = c2.bars_from(df, "2026-01-03")
        self.assertEqual(list(B2.end), list(B.end))
        self.assertEqual(list(B2.hi), list(B.hi))

    def test_later_prices_change_no_earlier_day(self):
        rng = np.random.default_rng(7)
        opens = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, 90)))
        hi = np.maximum(opens, np.r_[opens[1:], opens[-1]]) * (1 + rng.uniform(0, 0.02, 90))
        lo = np.minimum(opens, np.r_[opens[1:], opens[-1]]) * (1 - rng.uniform(0, 0.02, 90))
        df = table(opens, hi, lo)
        s, n, cut = 30, 40, 50                           # compare days s .. cut-1
        base = c2.bars_from(df, df["date"].iloc[-1])
        later = df.copy()
        later.loc[cut + 1:, ["open", "high", "low", "close"]] *= 3.0     # rows after `cut` change; cut's open does not
        later.loc[cut, ["high", "low", "close"]] *= 3.0
        other = c2.bars_from(later, later["date"].iloc[-1])
        for m in (FREE, PAID):
            for sd in c2.SIDES:
                for sh in c2.SHAPES:
                    for lev in (3, 10, 20):
                        r = c2.Rule(m, sd, sh, lev)
                        a = c2.simulate(base, r, s, n)["nav"][:cut - s]
                        b = c2.simulate(other, r, s, n)["nav"][:cut - s]
                        self.assertEqual(a, b, r.key)

    def test_the_trend_reads_opens_before_the_row(self):
        opens = flat(40)
        opens[20] = 90.0                                 # row 41's trend: open 40 against open 20
        B = c2.bars_from(table(opens + [100.0, 100.0]), "2099-01-01")
        t, c = c2.Rule(FREE, "T", "t", 10), c2.Rule(FREE, "C", "t", 10)
        self.assertEqual(c2.side(B, t, 41), 1)
        self.assertEqual(c2.side(B, c, 41), -1)
        B.px[41] = 1.0                                   # the row's own open is not read
        self.assertEqual(c2.side(B, t, 41), 1)
        B.px[40] = 80.0
        self.assertEqual(c2.side(B, t, 41), -1)


class Ticket(unittest.TestCase):
    def test_target_closes_at_1000_and_stays_out(self):
        opens = [100, 100, 150, 200, 50, 50]             # 10x long needs +90%: reached on the way to 200
        B = c2.bars_from(table(opens), "2099-01-01")
        r = c2.simulate(B, c2.Rule(FREE, "L", "t", 10), 1, 5)
        self.assertTrue(r["hit"])
        self.assertAlmostEqual(r["final"], 1000.0, places=6)
        self.assertEqual(r["stops"], 0)

    def test_stop_leaves_a_tenth_and_ends_the_ticket(self):
        opens = [100, 100, 95, 85, 300, 300]             # 10x long: stopped at 91 (-9%), the rise after is not held
        B = c2.bars_from(table(opens), "2099-01-01")
        r = c2.simulate(B, c2.Rule(FREE, "L", "t", 10), 1, 5)
        self.assertFalse(r["hit"])
        self.assertAlmostEqual(r["final"], 10.0, places=6)
        self.assertEqual(r["stops"], 1)

    def test_stop_and_target_in_one_day_is_a_stop(self):
        df = table([100, 100, 100, 100], highs=[100, 200, 100, 100], lows=[100, 80, 100, 100])
        B = c2.bars_from(df, "2099-01-01")
        B.hi[1], B.lo[1] = 200.0, 80.0                   # past the wild-row rule: the test is the order inside a day
        r = c2.simulate(B, c2.Rule(FREE, "L", "t", 10), 1, 3)
        self.assertFalse(r["hit"])
        self.assertAlmostEqual(r["final"], 10.0, places=6)

    def test_gap_past_the_stop_fills_at_the_next_open(self):
        opens = [100, 100, 80, 80]                       # no trade between 100 and 80: all is lost, never less than 0
        df = table(opens, highs=[100, 100, 80, 80], lows=[100, 100, 80, 80])
        B = c2.bars_from(df, "2099-01-01")
        r = c2.simulate(B, c2.Rule(FREE, "L", "t", 10), 1, 3)
        self.assertEqual(r["final"], 0.0)

    def test_short_mirrors_long(self):
        opens = [100, 100, 95, 91, 91]
        B = c2.bars_from(table(opens), "2099-01-01")
        r = c2.simulate(B, c2.Rule(FREE, "S", "t", 10), 1, 4)
        self.assertAlmostEqual(r["final"], 100 + 1000 * 0.09, places=6)

    def test_costs_and_carry_are_paid_on_both_sides(self):
        B = c2.bars_from(table(flat(8)), "2099-01-01")
        for sd in ("L", "S"):
            r = c2.simulate(B, c2.Rule(PAID, sd, "t", 10), 1, 5)
            # in and out on $1,000 at 0.1% a side, five days at 0.05% a day
            self.assertAlmostEqual(r["final"], 100 - 1.0 - 1.0 - 5 * 0.5, places=6)
            self.assertAlmostEqual(r["costs"], 4.5, places=6)


class Pyramid(unittest.TestCase):
    def test_it_is_set_back_to_its_leverage_at_every_open(self):
        opens = [100, 100, 105, 110.25, 110.25]          # +5% twice at 10x: x1.5, x1.5
        B = c2.bars_from(table(opens), "2099-01-01")
        r = c2.simulate(B, c2.Rule(FREE, "L", "p", 10), 1, 2)
        self.assertAlmostEqual(r["final"], 225.0, places=6)

    def test_a_stop_leaves_a_tenth_and_the_next_open_trades_again(self):
        opens = [100, 100, 90, 94.5, 94.5]               # -10%: stopped with $10; then +5% at 10x on the $10
        B = c2.bars_from(table(opens), "2099-01-01")
        r = c2.simulate(B, c2.Rule(FREE, "L", "p", 10), 1, 2)
        self.assertEqual(r["stops"], 1)
        self.assertAlmostEqual(r["final"], 15.0, places=6)

    def test_target_inside_a_day_closes_at_1000(self):
        opens = [100] + [100 * 1.08 ** k for k in range(8)]
        B = c2.bars_from(table(opens), "2099-01-01")
        r = c2.simulate(B, c2.Rule(FREE, "L", "p", 10), 1, 7)
        self.assertTrue(r["hit"])
        self.assertAlmostEqual(r["final"], 1000.0, places=6)
        self.assertLessEqual(max(r["nav"]), 1000.0 + 1e-6)


class NoLimit(unittest.TestCase):
    def test_without_a_target_nothing_is_closed_and_gains_keep_compounding(self):
        opens = [100] + [100 * 1.08 ** k for k in range(8)]      # +8% a day at 10x: x1.8 a day
        B = c2.bars_from(table(opens), "2099-01-01")
        capped = c2.simulate(B, c2.Rule(FREE, "L", "p", 10), 1, 7)
        free = c2.simulate(B, c2.Rule(FREE, "L", "p", 10), 1, 7, target=c2.OPEN)
        self.assertAlmostEqual(capped["final"], 1000.0, places=6)
        self.assertFalse(free["hit"])
        self.assertAlmostEqual(free["final"], 100 * 1.8 ** 7, places=4)
        self.assertEqual(free["sides"], [1] * 7)

    def test_without_a_target_a_stop_still_takes_nine_tenths(self):
        opens = [100, 100, 108, 116.64, 104.0, 104.0]            # x1.8, x1.8, then -10.8%: stopped
        B = c2.bars_from(table(opens), "2099-01-01")
        r = c2.simulate(B, c2.Rule(FREE, "L", "p", 10), 1, 4, target=c2.OPEN)
        self.assertEqual(r["stops"], 1)
        self.assertAlmostEqual(r["nav"][1], 324.0, places=6)
        self.assertAlmostEqual(r["final"], 32.4, places=6)

    def test_the_short_side_has_no_target_either(self):
        opens = [100, 100, 95, 90.25, 90.25]
        B = c2.bars_from(table(opens), "2099-01-01")
        r = c2.simulate(B, c2.Rule(FREE, "S", "p", 10), 1, 2, target=c2.OPEN)
        self.assertAlmostEqual(r["final"], 225.0, places=6)

    def test_later_prices_change_no_earlier_day_without_a_target(self):
        rng = np.random.default_rng(11)
        opens = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 90)))
        df = table(opens)
        base = c2.bars_from(df, df["date"].iloc[-1])
        later = df.copy()
        later.loc[51:, ["open", "high", "low", "close"]] *= 2.0
        later.loc[50, ["high", "low", "close"]] *= 2.0
        other = c2.bars_from(later, later["date"].iloc[-1])
        for sd in c2.SIDES:
            for sh in c2.SHAPES:
                r = c2.Rule(PAID, sd, sh, 20)
                a = c2.simulate(base, r, 30, 40, target=c2.OPEN)["nav"][:20]
                b = c2.simulate(other, r, 30, 40, target=c2.OPEN)["nav"][:20]
                self.assertEqual(a, b, r.key)


class Book(unittest.TestCase):
    def test_every_order_is_kept_and_adds_up_to_the_end(self):
        opens = [100, 100, 95, 104.5, 104.5, 100]        # short 10x: +50%, stopped (-10%), in again, +43%
        B = c2.bars_from(table(opens), "2099-01-01")
        r = c2.simulate(B, c2.Rule(PAID, "S", "p", 10), 1, 4, target=c2.OPEN, diary=True)
        book = r["book"]
        self.assertEqual([o["when"] for o in book], ["open", "open", "stop", "open", "open", "end"])
        self.assertEqual(book[0]["date"], "2026-01-02")
        self.assertAlmostEqual(book[0]["units"] * book[0]["price"], -1000.0, places=6)   # sold $1,000 on $100
        self.assertAlmostEqual(sum(o["units"] for o in book), 0.0, places=9)             # flat at the end
        self.assertAlmostEqual(sum(o["fee"] + o["carry"] for o in book), r["costs"], places=9)
        cash = -sum(o["units"] * o["price"] for o in book)                               # what the orders made
        self.assertAlmostEqual(100.0 + cash - r["costs"], r["final"], places=6)

    def test_no_diary_no_book(self):
        B = c2.bars_from(table(flat(8)), "2099-01-01")
        self.assertEqual(c2.simulate(B, c2.Rule(PAID, "L", "t", 10), 1, 5)["book"], [])


class Rows(unittest.TestCase):
    def test_a_wild_range_can_stop_a_position_but_cannot_pay_it(self):
        opens = flat(30)
        hi, lo = [100.5] * 30, [99.5] * 30
        hi[20], lo[20] = 300.0, 99.5                     # a print 400 times the usual range, upward only
        B = c2.bars_from(table(opens, hi, lo), "2099-01-01")
        self.assertEqual(B.wild, 1)
        self.assertTrue(B.odd[20])
        long = c2.simulate(B, c2.Rule(FREE, "L", "t", 10), 18, 6)
        self.assertFalse(long["hit"])                    # 300 would be the target: not paid
        self.assertAlmostEqual(long["final"], 100.0, places=6)
        short = c2.simulate(B, c2.Rule(FREE, "S", "t", 10), 18, 6)
        self.assertEqual(short["stops"], 1)              # the same print stops the short
        self.assertAlmostEqual(short["final"], 10.0, places=6)

    def test_a_row_without_a_range_is_judged_on_its_end(self):
        df = table(flat(5))
        df.loc[2, ["high", "low"]] = np.nan
        B = c2.bars_from(df, "2099-01-01")
        self.assertTrue(B.odd[2])
        self.assertEqual((B.hi[2], B.lo[2]), (100.0, 100.0))

    def test_a_currency_friday_carries_the_weekend(self):
        df = table([1.0, 1.0, 1.0], start="2026-11-05")  # Thu, Fri, then Monday
        df.loc[2, "date"] = "2026-11-09"
        B = c2.bars_from(df, "2026-11-06")
        self.assertEqual(list(B.days), [1, 3])

    def test_the_grid_is_the_same_on_both_sides(self):
        keys = {r.key for r in c2.CANDIDATES}
        self.assertEqual(len(keys), len(c2.CANDIDATES))
        self.assertEqual(len(keys), 112)
        for r in c2.CANDIDATES:
            other = {"L": "S", "S": "L", "T": "C", "C": "T"}[r.side]
            self.assertIn(f"{r.market.key}{other}{r.shape}{r.lev}", keys)

    def test_the_order_is_hits_then_500_then_lower_leverage(self):
        rows = [{"key": "b", "hit": 0.05, "x5": 0.1, "lev": 20}, {"key": "a", "hit": 0.05, "x5": 0.1, "lev": 10},
                {"key": "c", "hit": 0.05, "x5": 0.2, "lev": 20}, {"key": "d", "hit": 0.01, "x5": 0.9, "lev": 1}]
        self.assertEqual([r["key"] for r in c2.order(rows)], ["c", "a", "b", "d"])


if __name__ == "__main__":
    unittest.main()
