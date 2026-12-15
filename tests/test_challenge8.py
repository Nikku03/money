"""The eighth run: the group comes from the rule, the dependence readings read what they say, one weight alone
draws what it draws among the others."""
import unittest
from unittest import mock

import numpy as np

from brain import challenge5 as c5
from brain import challenge7 as c7
from brain import challenge8 as c8
from tests.test_challenge5 import data as data5
from tests.test_challenge7 import angles


def data8(n=150, m=24, seed=0):
    D5 = data5(n, m, seed)
    D5.base.ok[:, m - 1:] = False                               # the last name stands for the held fund
    menu = np.zeros(m, bool)
    menu[:16:2] = True
    return c8.Data8(D5, menu)


class Group(unittest.TestCase):
    def test_the_largest_group_first_then_more_links_then_the_alphabet(self):
        pairs = [("B", "A"), ("C", "A"), ("D", "C"), ("X", "Y"), ("Z", "Y"), ("Z", "X"), ("M", "N"), ("O", "N")]
        gs = c8.groups(pairs)
        self.assertEqual(gs[0], ["A", "B", "C", "D"])
        self.assertEqual(gs[1], ["X", "Y", "Z"])                # three links against two
        self.assertEqual(gs[2], ["M", "N", "O"])
        self.assertEqual(c8.groups([("Q", "R"), ("E", "F")])[0], ["E", "F"])

    def test_a_link_counts_only_from_a_report_filed_by_the_day_and_until_the_next(self):
        def row(t, filed, named):
            return {"t": t, "filed": filed, "known_at": filed + "T12:00:00+00:00",
                    "named": [{"ticker": c, "name": c, "share": 0.2} for c in named]}
        rows = [row("S", "2025-02-01", ["OLD"]), row("S", "2026-02-01", ["NEW"]), row("L", "2026-11-05", ["LATE"]),
                row("P", "2025-11-05", ["KEPT"]), row("P", "2026-11-06", ["KEPT2"]), row("O", "2024-01-10", ["GONE"])]
        self.assertEqual(c8.alive(rows, "2026-10-30"), [("P", "KEPT"), ("S", "NEW")])

    def test_the_saved_group_follows_its_own_links(self):
        g = c8.group()
        self.assertEqual(c8.groups([tuple(x) for x in g["links"]])[0], g["members"])
        self.assertEqual(len(g["tickers"]), 23)
        self.assertTrue(set(g["tickers"]) <= set(c8.broad()))
        self.assertEqual(g["as_of"], c8.KNOWN)


class Dependence(unittest.TestCase):
    def setUp(self):
        self.patches = [mock.patch.object(c7, n, v) for n, v in (("LOOK", 40), ("NEED", 30))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_a_planted_tie_shows_among_the_linked_pairs(self):
        D = data8()
        B = D.base
        rng = np.random.default_rng(3)
        step = rng.normal(0, 0.03, len(B.dates))
        for j in (0, 2):                                        # T0 and T2 move as one
            B.close[:, j] = 20 * np.exp(np.cumsum(step + rng.normal(0, 0.002, len(step))))
        t = c8.ties(D, [100, 120], [("T0", "T2"), ("T4", "T6"), ("T8", "T6")])
        self.assertEqual(t["pairs"], {"all": 28, "linked": 3, "same customer": 1, "other pairs": 24})
        self.assertGreater(np.mean(t["linked"]), 0.25)
        self.assertLess(abs(np.mean(t["other pairs"])), 0.15)
        E = data8()
        E.base.close[121:] *= 3.0                               # later prices change no earlier tie
        self.assertEqual(c8.ties(E, [100, 120], [("T4", "T6")])["all"], c8.ties(data8(), [100, 120], [("T4", "T6")])["all"])

    def test_a_planted_follow_is_read_and_its_sign_is_the_customers(self):
        D = data8()
        B = D.base
        rng = np.random.default_rng(4)
        n = len(B.dates)
        for j in range(B.close.shape[1]):
            B.close[:, j] = B.open[:, j] = 20.0
        up = rng.integers(0, 2, n // 5 + 2) * 2 - 1             # the customer's week: up or down
        lev_c, lev_s = np.ones(n), np.ones(n)
        for w in range(n // 5):
            lev_c[w * 5:] *= 1 + 0.02 * up[w]                   # the customer (T0) moves in week w ...
            lev_s[(w + 1) * 5 + 1:] *= 1 + 0.02 * up[w]         # ... its supplier (T2) the week after
        B.close[:, 0] = B.open[:, 0] = 20 * lev_c
        B.close[:, 2] = B.open[:, 2] = 20 * lev_s
        B.raw_close[:], B.raw_open[:] = B.close, B.open
        tr = c5.trade_returns(B)
        rows = list(range(9, n - 12, 5))
        f = c8.follow(D, tr, rows, [("T2", "T0")])
        self.assertEqual(f["links"], 1)
        self.assertGreater(np.mean(f["customer then supplier"]), 0.01)
        self.assertGreater(np.mean(np.array(f["customer then supplier"]) > 0), 0.9)


class Clock(unittest.TestCase):
    def setUp(self):
        self.patches = [mock.patch.object(c7, n, v) for n, v in (
            ("LOOK", 40), ("NEED", 30), ("MIN_NAMES", 6), ("K", 3), ("READINGS", 5), ("SEEDS", (100,)))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_thirteen_readings_and_a_weight_alone_draws_what_it_draws_among_the_others(self):
        D = data8()
        X, tr = c8.inputs(D), c5.trade_returns(D.base)
        self.assertEqual(X.shape[2], 13)
        self.assertTrue(np.isnan(X[:, -1]).all())               # the held fund is never read
        mth, s, e = c7.months(D.base.dates, "2025-01")[-1]
        spec = ("L", "PM", "how")
        every = c7.month_run(D, X, tr, s, e, angles(), spec=spec, by_weight=True)
        alone = c7.month_run(D, X, tr, s, e, angles(), weights=(0.5,), spec=spec, by_weight=True)
        for fam in ("Q", "B", "Q1", "X"):
            k = c7.key(fam, 0.5)
            self.assertEqual([m["picks"][k] for m in alone["mornings"]], [m["picks"][k] for m in every["mornings"]], k)
            self.assertEqual(alone["combos"][k]["final"], every["combos"][k]["final"], k)
        on = {t for t, yes in zip(D.base.names, D.menu) if yes}
        for m in every["mornings"]:
            for held in m["picks"].values():
                self.assertTrue(set(held) <= on and len(set(held)) == 3)

    def test_later_prices_change_no_earlier_pick(self):
        D, E = data8(), data8()
        mth, s, e = c7.months(D.base.dates, "2025-01")[-1]
        cut = s + 7
        rng = np.random.default_rng(9)
        E.base.close[cut:] *= rng.uniform(0.2, 5, E.base.close[cut:].shape)
        E.base.open[cut + 1:] *= rng.uniform(0.2, 5, E.base.open[cut + 1:].shape)
        E.base.raw_close[cut:], E.base.raw_open[cut + 1:] = E.base.close[cut:], E.base.open[cut + 1:]
        for k in c5.FRAME:
            E.d5.feat[k][cut:] = rng.normal(size=E.d5.feat[k][cut:].shape)
        day = str(D.base.dates[cut])
        spec = ("L", "PM", "how")
        a = c7.month_run(D, c8.inputs(D), c5.trade_returns(D.base), s, e, angles(), spec=spec, by_weight=True,
                         stats=True, outcomes=True)
        b = c7.month_run(E, c8.inputs(E), c5.trade_returns(E.base), s, e, angles(), spec=spec, by_weight=True)
        first = lambda got: [m["picks"] for m in got["mornings"] if m["date"] < day]                  # noqa: E731
        self.assertTrue(first(a))
        self.assertEqual(first(a), first(b))


if __name__ == "__main__":
    unittest.main()
