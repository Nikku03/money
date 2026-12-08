"""The $100 challenge with options allowed (brain/challenge4.py): the price estimate, whole contracts, the clock."""
import math
import unittest

import numpy as np

from brain import challenge3 as c3
from brain import challenge4 as c4


def tape(closes, vol=0.20, rate=0.04):
    closes = np.asarray(closes, float)
    n = len(closes)
    dates = np.array([f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}" for i in range(n)])
    return c4.Tape(dates, closes, np.full(n, vol), np.full(n, vol), np.full(n, rate), 0.0)


def ticket(side="call", tenor=5, out=0, stake=1.0):
    return c4.Ticket("TST", "S", side, tenor, out, stake)


class Price(unittest.TestCase):
    def test_calls_and_puts_agree_with_the_forward(self):
        S, K, T, v, r, q = 100.0, 103.0, 0.25, 0.3, 0.05, 0.01
        c = c4.premium(S, K, T, v, r, q, True)
        p = c4.premium(S, K, T, v, r, q, False)
        self.assertAlmostEqual(c - p, math.exp(-r * T) * (S * math.exp((r - q) * T) - K), places=9)

    def test_at_the_price_it_is_about_four_tenths_of_a_usual_move(self):
        S, T, v = 100.0, 21 / 252, 0.20
        self.assertAlmostEqual(c4.premium(S, S, T, v, 0.0, 0.0, True), 0.3989 * S * v * math.sqrt(T), places=2)

    def test_what_is_paid_is_above_the_estimate_and_low_puts_cost_more(self):
        S, T, v = 100.0, 5 / 252, 0.20
        model, ask = c4.quote(S, 102.0, T, v, 0.0, 0.0, True)
        self.assertAlmostEqual(ask, model * 1.05 + 0.01)
        flat = c4.premium(S, 97.0, T, v, 0.0, 0.0, False)
        self.assertGreater(c4.quote(S, 97.0, T, v, 0.0, 0.0, False)[0], flat)       # the surcharge for low puts
        self.assertAlmostEqual(c4.quote(S, 103.0, T, v, 0.0, 0.0, True)[0],
                               c4.premium(S, 103.0, T, v, 0.0, 0.0, True))            # none for calls


class Contracts(unittest.TestCase):
    def test_the_strike_moves_out_until_one_whole_contract_is_affordable(self):
        S, T, v = 700.0, 5 / 252, 0.20
        K, model, ask, c = c4.pick(S, T, v, 0.04, 0.0, True, 0, 100.0)
        self.assertGreater(K, 700)                                # at the price costs far more than $100
        self.assertGreaterEqual(c, 1)
        self.assertLessEqual(c * (ask * 100 + c4.FEE), 100.0)
        closer = c4.quote(S, K - 1, T, v, 0.04, 0.0, True)[1]
        self.assertGreater(closer * 100 + c4.FEE, 100.0)          # one strike closer was not affordable
        Kp, _, askp, cp = c4.pick(S, T, v, 0.04, 0.0, False, 0, 100.0)
        self.assertLess(Kp, 700)
        self.assertLessEqual(cp * (askp * 100 + c4.FEE), 100.0)

    def test_with_too_little_money_nothing_is_bought(self):
        self.assertIsNone(c4.pick(700.0, 5 / 252, 0.20, 0.04, 0.0, True, 0, 5.0))

    def test_never_spends_more_than_the_stake_and_never_goes_below_nothing(self):
        rng = np.random.default_rng(7)
        tp = tape(600 * np.exp(np.cumsum(rng.normal(0, 0.012, 140))))
        for t in (ticket("call", 5, 0, 1.0), ticket("put", 21, 2, 0.5), ticket("trend", 5, 1, 0.5)):
            for s in range(c4.TREND, 110):
                r = c4.simulate(tp, t, s)
                money = 100.0
                for e in r["log"]:
                    if e["contracts"]:
                        self.assertLessEqual(e["paid"], money * t.stake + 1e-9)
                        self.assertEqual(e["contracts"], int(e["contracts"]))
                    money = e["money"]
                    self.assertGreaterEqual(money, 0.0)
                self.assertAlmostEqual(r["final"], money)


class Payoff(unittest.TestCase):
    def test_a_call_pays_the_close_above_the_strike_and_a_put_expires(self):
        closes = [100.0] * 25 + [100.0, 100.0, 100.0, 100.0, 100.0, 112.0] + [112.0] * 30
        tp = tape(closes, vol=0.10)                               # calm enough for $100 to buy at the price
        s = 25
        r = c4.simulate(tp, ticket("call", 5, 0, 1.0), s, n=6)
        e = r["log"][0]
        self.assertEqual(e["strike"], 100)
        self.assertAlmostEqual(e["back"], e["contracts"] * (12.0 * 100 * 0.98 - c4.FEE))
        self.assertAlmostEqual(r["final"], 100.0 - e["paid"] + e["back"])
        p = c4.simulate(tp, ticket("put", 5, 0, 1.0), s, n=6)
        self.assertEqual(p["log"][0]["back"], 0.0)
        self.assertAlmostEqual(p["final"], 100.0 - p["log"][0]["paid"])

    def test_half_the_money_stays_in_cash(self):
        tp = tape([100.0] * 60)
        r = c4.simulate(tp, ticket("call", 21, 1, 0.5), 25)
        self.assertGreaterEqual(r["final"], 50.0)

    def test_the_trend_reads_only_closes_before_the_entry(self):
        up = tape(list(np.linspace(90, 100, 30)) + [80.0] * 10)   # rising before session 30, a fall on it
        self.assertTrue(c4.is_call(up, ticket("trend"), 30))
        down = tape(list(np.linspace(110, 100, 30)) + [120.0] * 10)
        self.assertFalse(c4.is_call(down, ticket("trend"), 30))


class Clock(unittest.TestCase):
    def test_later_prices_change_no_earlier_ticket(self):
        rng = np.random.default_rng(11)
        closes = 500 * np.exp(np.cumsum(rng.normal(0, 0.015, 90)))
        for t in (ticket("trend", 5, 1, 1.0), ticket("put", 5, 0, 0.5), ticket("call", 21, 2, 1.0)):
            a = c4.simulate(tape(closes), t, 30)
            cut = 30 + 11                                         # the third weekly ticket is bought at 30 + 10
            other = closes.copy()
            other[cut:] *= 1.5
            b = c4.simulate(tape(other), t, 30)
            keep = ("in", "side", "contracts", "strike", "paid")
            dates = tape(closes).dates
            for x, y in zip(a["log"], b["log"]):
                if x["in"] < dates[cut]:
                    self.assertEqual({k: x.get(k) for k in keep}, {k: y.get(k) for k in keep})

    def test_the_tape_reads_nothing_after_its_last_day(self):
        d = np.array(["2026-09-28", "2026-09-29", "2026-09-30"])
        v = c4.onto(d, np.array(["2026-09-27", "2026-09-30", "2026-10-01"]), np.array([1.0, 2.0, 9.0]))
        self.assertEqual(list(v), [1.0, 1.0, 2.0])                # each day sees the latest reading on or before it


class Grid(unittest.TestCase):
    def test_seventy_two_tickets_mirrored_with_one_key_each(self):
        self.assertEqual(len(c4.TICKETS), 72)
        self.assertEqual(len({t.key for t in c4.TICKETS}), 72)
        calls = {(t.fund, t.tenor, t.out, t.stake) for t in c4.TICKETS if t.side == "call"}
        puts = {(t.fund, t.tenor, t.out, t.stake) for t in c4.TICKETS if t.side == "put"}
        self.assertEqual(calls, puts)
        self.assertFalse({t.key for t in c4.TICKETS} & {r.key for r in c3.STOCK_RULES})
        self.assertFalse({t.key for t in c4.TICKETS} & {h.key for h in c3.HOLDS})

    def test_labels_cover_both_kinds_of_rule(self):
        self.assertIn("calls", c4.label("OSCW0F"))
        self.assertIn("bitcoin", c4.label("HBTC"))

    def test_the_order_is_the_one_declared_for_the_run_with_nothing_borrowed(self):
        rows = [{"key": "a", "k1": 0.01, "x5": 0.0, "x2": 0.0, "mean": 90.0},
                {"key": "b", "k1": 0.02, "x5": 0.0, "x2": 0.0, "mean": 50.0}]
        self.assertEqual(c3.order(rows)[0]["key"], "b")


if __name__ == "__main__":
    unittest.main()
