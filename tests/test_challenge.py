"""The $100 challenge replay (brain/challenge.py): the clock, the fills and the stop."""
import unittest

import numpy as np

from brain import challenge as ch


def data(n=12, m=6, seed=0):
    rng = np.random.default_rng(seed)
    close = 10 * np.exp(np.cumsum(rng.normal(0, 0.05, (n, m)), 0))
    open_ = close * np.exp(rng.normal(0, 0.01, (n, m)))
    return ch.Data(dates=np.array([f"2026-01-{d + 1:02d}" for d in range(n)]), names=[f"T{j}" for j in range(m)],
                   open=open_, close=close, raw_open=open_.copy(), raw_close=close.copy(), has=np.ones((n, m), bool),
                   dv=np.full((n, m), 50e6), ok=np.ones((n, m), bool), chance=rng.uniform(0, 0.4, (n, m)),
                   half=rng.uniform(0.02, 0.3, (n, m)))


class Clock(unittest.TestCase):
    def test_later_prices_change_no_earlier_trade(self):
        for rule in ch.CANDIDATES:
            D = data()
            a = ch.simulate(D, rule, 1, 11, diary=True)
            cut = 6                                             # scramble everything from session 6's close on
            E = data()
            rng = np.random.default_rng(9)
            E.close[cut:] *= rng.uniform(0.2, 5, E.close[cut:].shape)
            E.open[cut + 1:] *= rng.uniform(0.2, 5, E.open[cut + 1:].shape)
            E.chance[cut:] = rng.uniform(0, 0.4, E.chance[cut:].shape)
            E.half[cut:] = rng.uniform(0.02, 0.3, E.half[cut:].shape)
            b = ch.simulate(E, rule, 1, 11, diary=True)
            day = str(D.dates[cut])
            early = lambda log: [e for e in log if e["date"] <= day and e["do"] in ("buy", "sell")]   # noqa: E731
            self.assertEqual(early(a["log"]), early(b["log"]), rule.key)
            self.assertEqual(a["nav"][:cut - 1], b["nav"][:cut - 1], rule.key)

    def test_the_choice_reads_the_previous_close(self):
        D = data()
        D.chance[:] = 0.0
        D.chance[0, 3] = 0.9                                    # the row known before session 1
        D.chance[1, 5] = 0.9                                    # known only after session 1's close
        r = ch.simulate(D, ch.Rule("S1d", "chance", 1, 1), 1, 2, diary=True)
        buys = [(e["date"], e["t"]) for e in r["log"] if e["do"] == "buy"]
        self.assertEqual(buys, [("2026-01-02", "T3"), ("2026-01-03", "T5")])


class Fills(unittest.TestCase):
    def test_bought_at_the_open_and_marked_at_the_close(self):
        D = data(n=3, m=2)
        D.chance[:] = [[0.9, 0.1]] * 3
        D.open[1], D.close[1] = [10.0, 10.0], [12.0, 10.0]
        D.open[2], D.close[2] = [12.0, 10.0], [12.0, 10.0]
        D.raw_open[:], D.raw_close[:] = D.open, D.close
        r = ch.simulate(D, ch.Rule("S1d", "chance", 1, 1), 1, 2)
        side = ch.cost_side(50e6, 10.0)
        self.assertAlmostEqual(r["nav"][0], 100 * (1 - side) * 1.2, places=6)
        self.assertAlmostEqual(r["final"], 100 * (1 - side) * 1.2 * (1 - ch.cost_side(50e6, 12.0)), places=6)

    def test_under_a_dollar_is_not_bought_and_a_tick_is_paid(self):
        score, ok = np.array([0.9, 0.5]), np.array([True, True])
        self.assertEqual(ch.picks(score, ok, np.array([0.8, 4.0]), ch.Rule("S1d", "chance", 1, 1), []), [1])
        self.assertAlmostEqual(ch.cost_side(1e9, 1.0), 0.005)
        self.assertAlmostEqual(ch.cost_side(1e9, 100.0), 0.0005)

    def test_a_held_name_stays_while_in_the_keep_list(self):
        score, ok, px = np.array([0.5, 0.9, 0.8, 0.1]), np.ones(4, bool), np.full(4, 9.0)
        self.assertEqual(ch.picks(score, ok, px, ch.Rule("S1h", "chance", 1, 3), [0]), [0])
        self.assertEqual(ch.picks(score, ok, px, ch.Rule("S1h", "chance", 1, 3), [3]), [1])

    def test_at_the_target_everything_is_sold_at_the_next_open(self):
        D = data(n=5, m=1)
        D.open[:, 0], D.close[:, 0] = [1, 10, 50, 200, 2], [1, 50, 210, 2, 2]
        D.raw_open[:], D.raw_close[:] = D.open, D.close
        r = ch.simulate(D, ch.Rule("S1d", "chance", 1, 1), 1, 4)
        self.assertEqual(r["hit"], "2026-01-03")
        self.assertGreater(r["final"], 1900)                    # sold at 200 the next morning, not held into the fall
        self.assertLess(r["final"], 2000)

    def test_a_move_beyond_the_error_bounds_is_not_counted(self):
        D = data(n=3, m=1)
        D.open[:, 0], D.close[:, 0] = [10, 10, 100], [10, 100, 100]     # +900% in a session
        D.raw_open[:], D.raw_close[:] = D.open, D.close
        r = ch.simulate(D, ch.Rule("S1d", "chance", 1, 1), 1, 2)
        self.assertLess(r["final"], 101)
        self.assertEqual(len(r["errors"]), 1)


if __name__ == "__main__":
    unittest.main()
