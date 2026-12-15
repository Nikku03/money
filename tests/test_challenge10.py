"""The tenth run: the pattern search. The tables against a plain count, and that a search reads nothing later."""
import itertools
import unittest

import numpy as np

from brain import challenge
from brain import challenge9 as c9
from brain import challenge10 as c10
from tests.test_challenge9 import flat, toy

ANGLES = {"gammas": [0.6, 0.5, 0.4], "betas": [-1.5, -1.4, -1.3]}


def synthetic(n: int = 340, m: int = 40, nf: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    cells = rng.integers(0, 2 ** nf, (n, m)).astype(np.int16)
    x = rng.normal(0, 0.03, (n, m))
    x[rng.random((n, m)) < 0.1] = np.nan
    return cells, x


def plain(cells, x, t, rows, nf):
    """A pattern's days by a plain loop: the mean of the fitting stocks' numbers at each close with a fit."""
    days = []
    for r in rows:
        fit = np.isfinite(x[r]) & np.array([all(a == 2 or ((int(c) >> (nf - 1 - j)) & 1) == a for j, a in enumerate(t))
                                            for c in cells[r]])
        if fit.any():
            days.append(float(x[r][fit].mean()))
    return days


class Patterns(unittest.TestCase):
    def test_a_pattern_and_its_number(self):
        self.assertEqual(3 ** c10.NF, 1594323)
        for p in (0, 1, 2, 1594322, 123456):
            self.assertEqual(c10.number(c10.digits(p)), p)
        self.assertEqual(c10.digits(3 ** c10.NF - 1), (2,) * c10.NF)
        self.assertEqual(c10.words(3 ** c10.NF - 1), "any stock (no fact is asked for)")
        self.assertIn("fell today", c10.words(c10.number((1,) + (2,) * 12)))
        self.assertIn("did not fall today", c10.words(c10.number((0,) + (2,) * 12)))
        self.assertEqual(len(c10.CANDIDATES), 8)

    def test_the_table_of_every_pattern_equals_a_plain_count(self):
        nf = 4
        rng = np.random.default_rng(1)
        cl = rng.integers(0, 2 ** nf, 50)
        w = rng.normal(size=50)
        got = c10.spread(np.bincount(cl, weights=w, minlength=2 ** nf), nf)
        self.assertEqual(len(got), 3 ** nf)
        for t in itertools.product((0, 1, 2), repeat=nf):
            fit = c10.lut(t, nf)[cl]
            self.assertAlmostEqual(got[c10.number(t)], w[fit].sum(), places=10)
            mine = np.array([all(a == 2 or ((int(c) >> (nf - 1 - j)) & 1) == a for j, a in enumerate(t)) for c in cl])
            self.assertTrue((fit == mine).all())


class Known(unittest.TestCase):
    def test_the_facts_read_planted_moves_and_nothing_later(self):
        D = toy()
        B = D.base
        F = c9.frame(D)
        cells = c10.facts(D, F)
        self.assertTrue((cells[:100] == -1).all())               # the 250-session high needs 120 sessions
        r = 400
        good = np.flatnonzero(cells[r] >= 0)
        self.assertGreater(len(good), 20)
        bit = lambda j: (cells[r][good].astype(int) >> (c10.NF - 1 - j)) & 1      # noqa: E731
        self.assertTrue((bit(0) == (B.close[r, good] < B.close[r - 1, good])).all())                 # fell today
        self.assertTrue((bit(1) == (B.close[r - 1, good] < B.close[r - 2, good])).all())             # fell yesterday
        self.assertTrue((bit(7) == (B.close[r, good] < B.close[r - 20, good])).all())                # lower than 20 ago
        self.assertTrue((bit(11) == np.array([D.kind[i] == "small" for i in good])).all())           # a small cap
        spy = B.names.index("SPY")
        self.assertTrue((bit(12) == int(B.close[r, spy] < B.close[r - 1, spy])).all())               # the market fell
        self.assertTrue((cells[:, [spy, B.names.index("IWM")]] == -1).all())                        # the funds are not on the menu
        for k in ("open", "close"):
            getattr(B, k)[r + 1:] *= 1.37
        D.high[r + 1:] *= 0.5
        D.vol[r + 1:] *= 9
        again = c10.facts(D, c9.frame(D))
        self.assertTrue((again[:r + 1] == cells[:r + 1]).all())

    def test_the_costs_are_the_trader_s(self):
        D = toy()
        B = D.base
        B.dv[:] = np.random.default_rng(3).choice([1e6, 6e6, 3e7, 2e8], B.dv.shape)
        B.raw_close[:] = np.random.default_rng(4).choice([0.8, 3.0, 40.0], B.dv.shape)
        got = c10.cost_round(B)
        for r, i in ((5, 0), (17, 3), (200, 9), (311, 20), (44, 11), (90, 2)):
            self.assertAlmostEqual(got[r, i], 2 * challenge.cost_side(B.dv[r, i], B.raw_close[r, i]))

    def test_a_trade_s_profit_is_measured_against_the_day_s_average_stock(self):
        cells, _ = synthetic()
        tr = np.random.default_rng(5).normal(0, 0.05, cells.shape)
        tr[3, 4] = np.nan
        tr[7, 2] = 0.9                                            # cut at +-30%
        cells[9, 1] = -1
        cost = np.full(cells.shape, 0.004)
        x = c10.profits(cells, tr, cost)
        self.assertTrue(np.isnan(x[3, 4]) and np.isnan(x[9, 1]))
        self.assertAlmostEqual(float(np.nanmean(x[5] + cost[5])), 0.0, places=12)
        others = np.clip(tr[7], -c10.CLIP, c10.CLIP).mean()
        self.assertAlmostEqual(x[7, 2], 0.30 - 0.004 - others, places=12)


class Search(unittest.TestCase):
    def setUp(self):
        self.nf = 4
        self.cells, self.x = synthetic()
        self.plan = [("2024-01", 280, 300), ("2024-02", 301, 320)]

    def go(self, x=None, h=2, **kw):
        return c10.pass_hold(self.cells, self.x if x is None else x, h, self.plan, ANGLES, nf=self.nf, **kw)

    def test_a_pattern_s_past_is_the_mean_of_its_days_up_to_the_cut(self):
        got = self.go(scrambles=0)
        for mth, s, e in self.plan:
            f = got["fits"][mth]["MEAN"]
            self.assertEqual(f["closes"], s - 2 - 2 + 1)
            for who in ("routine", "exact", "tries"):
                days = plain(self.cells, self.x, c10.digits(f[who]["id"], self.nf), range(s - 2 - 2 + 1), self.nf)
                self.assertEqual(f[who]["days"], len(days))
                self.assertAlmostEqual(f[who]["mean"], np.mean(days), places=10)
                sure = np.mean(days) - c10.DOUBT * np.std(days, ddof=1) / np.sqrt(len(days))
                self.assertAlmostEqual(f[who]["sure"], sure, places=10)
            every = [np.mean(plain(self.cells, self.x, t, range(s - 4 + 1), self.nf))
                     for t in itertools.product((0, 1, 2), repeat=self.nf)]
            self.assertAlmostEqual(f["best"], max(every), places=10)             # every pattern is allowed here
            self.assertEqual(f["exact"]["id"], int(np.argmax(every)))

    def test_a_search_reads_nothing_after_its_cut(self):
        a = self.go(scrambles=2)
        x = self.x.copy()
        cut = 301 - 2 - 2
        x[cut + 1:] = np.random.default_rng(9).normal(0, 0.05, x[cut + 1:].shape)
        b = self.go(x=x, scrambles=2)
        for mth in ("2024-01", "2024-02"):
            for kind in c10.KINDS:
                fa, fb = a["fits"][mth][kind], b["fits"][mth][kind]
                for k in ("best", "luck", "closes", "others", "place", "tail"):
                    self.assertEqual(fa[k], fb[k])
                for who in ("routine", "exact", "tries"):
                    self.assertEqual({k: fa[who][k] for k in ("id", "days", "mean", "sure")},
                                     {k: fb[who][k] for k in ("id", "days", "mean", "sure")})
        self.assertNotEqual(a["oos"]["2024-02"]["rho"], b["oos"]["2024-02"]["rho"])    # the month after did change

    def test_the_month_after_is_the_closes_inside_the_month(self):
        got = self.go(scrambles=0, h=3)
        mth, s, e = self.plan[0]
        f = got["fits"][mth]["MEAN"]
        days = plain(self.cells, self.x, c10.digits(f["exact"]["id"], self.nf), range(s - 1, e - 3), self.nf)
        self.assertEqual(f["exact"]["next_days"], len(days))
        self.assertAlmostEqual(f["exact"]["next"], np.mean(days), places=10)
        self.assertEqual(got["oos"][mth]["n"], 3 ** self.nf)

    def test_a_planted_pattern_is_found_and_the_scrambled_history_has_none(self):
        x = self.x.copy()
        fit = np.isfinite(x) & c10.lut((1, 2, 0, 2), self.nf)[self.cells]
        x[fit] += 0.02
        got = self.go(x=x)
        f = got["fits"]["2024-02"]["SURE"]
        t = c10.digits(f["exact"]["id"], self.nf)
        self.assertEqual((t[0], t[2]), (1, 0))
        self.assertEqual(len(f["luck"]), c10.SCRAMBLES)
        self.assertGreater(f["best"], max(f["luck"]) + 0.005)
        self.assertGreater(got["oos"]["2024-01"]["rho"], 0.5)
        self.assertGreater(f["exact"]["mean"], 0.015)

    def test_too_few_closes_or_too_few_fits_and_there_is_no_pattern(self):
        got = c10.pass_hold(self.cells, self.x, 2, [("2024-01", 200, 220)], ANGLES, nf=self.nf, scrambles=0)
        self.assertIsNone(got["fits"]["2024-01"])                             # under 250 closes read
        K = np.array([0, 99, 100, 179, 180, 300])
        adm, m, sure = c10.stats(K, K * 0.01, K * 0.0002, 300)
        self.assertEqual(list(adm), [False, False, False, False, True, True])  # 60% of 300 closes, and 100 at least
        self.assertEqual(list(c10.stats(K, K * 0.01, K * 0.0002, 150)[0]), [False, False, True, True, True, True])
        self.assertIsNone(c10.landscape(np.zeros(5, bool), np.arange(5.0)))
        c = c10.landscape(np.array([True, False, True]), np.array([0.01, 0.99, -0.02]))
        self.assertEqual(list(c), [-0.01, 0.02, 0.02])                         # not allowed: the worst allowed score

    def test_a_reading_that_is_not_allowed_is_thrown_away(self):
        n = 3 ** 6
        adm = np.zeros(n, bool)
        adm[7] = True
        res = c10.search(np.where(adm, -1.0, 0.0), adm, ANGLES, (202401, 2, 0))
        self.assertEqual(res["exact"], 7)
        self.assertIn(res["routine"], (7, None))
        self.assertEqual(len(res["others"]), len(c10.OTHER_SEEDS))
        self.assertAlmostEqual(res["allowed"], 1 / n)

    def test_the_routine_reads_good_patterns_more_often_than_a_blind_draw(self):
        from brain import qpick
        c = np.random.default_rng(2).normal(size=3 ** 8)
        fit = qpick.train(*qpick.binned(qpick.standard(c)), c10.LAYERS, top=0.01)[c10.LAYERS]
        res = c10.search(c, np.ones(len(c), bool), fit, (202401, 2, 0))
        prob = qpick.amplify(qpick.standard(c), fit["gammas"], fit["betas"])
        self.assertAlmostEqual(float(prob.sum()), 1.0, places=9)
        best = np.argsort(c)[:int(0.01 * len(c))]
        self.assertGreater(float(prob[best].sum()), 0.05)                      # a blind draw: 1%
        self.assertLessEqual(float(prob[best].sum()), qpick.ceiling(0.01, c10.LAYERS) + 1e-9)
        self.assertLess(res["middle"], 0.0069)


class Trader(unittest.TestCase):
    def test_the_most_traded_fitting_stock_is_bought_and_two_buys_in_five_sessions_at_most(self):
        D, F, _ = flat(n=60, m=8)
        B = D.base
        cells = np.zeros(B.close.shape, np.int16)                              # every fact no
        cells[:, 6:] = -1                                                      # the funds
        cells[:, 0] = cells[:, 1] = 1 << (c10.NF - 1)                          # two stocks fell today
        B.dv[:, 1] = 3e8
        p = c10.number((1,) + (2,) * (c10.NF - 1))
        cd = c10.BY_KEY["MEAN-2H"]
        got = c10.trade(D, F, cells, p, cd, 10, 50)
        self.assertTrue(got["trades"])
        self.assertEqual({t["t"] for t in got["trades"]} - {"S1", "S0"}, set())
        self.assertEqual(got["trades"][0]["t"], "S1")                          # the most traded of the two
        self.assertTrue(all(t["fits"] in (1, 2) for t in got["trades"]))
        ins = sorted(int(np.searchsorted(B.dates, t["in"])) for t in got["trades"])
        for d in range(10, 51):
            self.assertLessEqual(sum(d - 5 < i <= d for i in ins), 2)
        self.assertGreaterEqual(len(ins), 2 * (41 // 5) - 2)                   # and it does trade twice a week
        none = c10.trade(D, F, cells, None, cd, 10, 50)
        self.assertEqual((none["final"], none["trades"]), (500.0, []))
        nobody = c10.trade(D, F, cells, c10.number((2, 1) + (2,) * (c10.NF - 2)), cd, 10, 50)
        self.assertEqual(nobody["trades"], [])

    def test_any_fitting_stock_and_the_blind_draw(self):
        D, F, _ = flat(n=60, m=8)
        cells = np.zeros(D.base.close.shape, np.int16)
        cells[:, 6:] = -1
        cells[:, :3] = 1 << (c10.NF - 1)
        p = c10.number((1,) + (2,) * (c10.NF - 1))
        cd = c10.BY_KEY["SURE-3R"]
        names = set()
        for sd in range(6):
            names |= {t["t"] for t in c10.trade(D, F, cells, p, cd, 10, 50, any_seed=[sd, 1])["trades"]}
        self.assertEqual(names, {"S0", "S1", "S2"})                            # only the fitting ones
        blind = set()
        for sd in range(6):
            blind |= {t["t"] for t in c10.trade(D, F, cells, p, cd, 10, 50, rng=np.random.default_rng(sd))["trades"]}
        self.assertTrue(blind - {"S0", "S1", "S2"})                            # the whole menu

    def test_the_demonstration_under_a_cash_answer(self):
        rows = [{"key": "MEAN-2H", "mean": 498.0, "median": 499.0, "worst": 440.0, "per_week": 1.9, "fewest": 5},
                {"key": "SURE-2H", "mean": 499.0, "median": 499.0, "worst": 400.0, "per_week": 1.9, "fewest": 5}]
        self.assertEqual(c9.choose(rows), "CASH")
        self.assertEqual(c10.shown_for(rows), "MEAN-2H")                       # SURE-2H fails the worst-month bar
        self.assertEqual(c10.shown_for([rows[1]]), "SURE-2H")


if __name__ == "__main__":
    unittest.main()
