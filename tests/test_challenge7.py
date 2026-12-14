"""The seventh run: the quantum routine is simulated right, the score reads only the past, the trader is the fifth's."""
import unittest
from math import comb
from unittest import mock

import numpy as np

from brain import challenge5 as c5
from brain import challenge7 as c7
from brain import qpick as q
from tests.test_challenge6 import data6


def toy(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=n), np.triu(rng.normal(size=(n, n)), 1)


class Routine(unittest.TestCase):
    def test_the_gates_make_every_mix_equally_likely(self):
        for n, k in ((5, 1), (6, 2), (7, 3), (8, 4)):
            s = q.run_gates([("x", i) for i in range(n - k, n)] + q.dicke_gates(n, k), n)
            ones = np.array([bin(i).count("1") for i in range(1 << n)])
            np.testing.assert_allclose(s, np.where(ones == k, 1 / np.sqrt(comb(n, k)), 0), atol=1e-12)

    def test_the_short_list_gives_what_the_gates_give(self):
        for (n, k), angles in (((7, 3), ([0.6, 0.3], [-1.2, -0.7])), ((6, 2), ([0.9], [-1.5])),
                               ((8, 3), ([0.2, 0.5, 0.4], [-0.4, -1.1, -2.0]))):
            own, pair = toy(n, n)
            idx = q.mixes(n, k)
            z = q.score(own, pair, idx)
            full = np.abs(q.run_gates(q.gates(n, k, own, pair, *angles), n)) ** 2
            place = (1 << idx.astype(np.int64)).sum(1)
            np.testing.assert_allclose(full[place], q.amplify(z, *angles), atol=1e-12)
            self.assertAlmostEqual(float(full[place].sum()), 1.0, places=12)      # nothing outside the allowed mixes

    def test_one_layer_on_bell_shaped_scores(self):
        z = q.standard(np.random.default_rng(1).normal(size=300_000))
        for g, b in ((0.707, -np.pi / 2), (0.4, -1.0), (-0.5, 0.8)):
            self.assertAlmostEqual(float(q.amplify(z, [g], [b]) @ z), 2 * g * np.exp(-g * g) * np.sin(b), places=2)

    def test_mixes_with_one_score_act_as_one(self):
        z = q.standard(np.random.default_rng(2).normal(size=200_000) ** 2)
        a = np.array([0.5, 0.3, -1.5, -1.0])
        zb, wb = q.binned(z)
        pr = q.amplify(z, a[:2], a[2:])
        self.assertAlmostEqual(q.mean_score(zb, wb, a), float(pr @ z), places=3)
        self.assertAlmostEqual(q.tail_chance(zb, wb, a, 0.001), float(pr[np.argsort(z)[:200]].sum()), places=3)
        both = q.mean_score(np.stack([zb, zb]), np.stack([wb, wb]), a)
        self.assertAlmostEqual(both, q.mean_score(zb, wb, a), places=12)

    def test_the_place_of_the_best_reading(self):
        z = np.random.default_rng(3).normal(size=50_000)
        order = np.argsort(z)
        even = np.full(len(z), 1 / len(z))
        for n in (1, 10, 100):
            self.assertAlmostEqual(q.place_of_best(even, order, n), 1 - 0.5 ** (1 / n), places=3)
        sure = np.zeros(len(z))
        sure[order[0]] = 1.0
        self.assertEqual(q.place_of_best(sure, order, 1), 0.0)
        got = q.shots(sure, 20, np.random.default_rng(0))
        self.assertTrue((got == order[0]).all())

    def test_fitted_angles_beat_blind_stay_under_grovers_rate_and_are_the_same_each_time(self):
        zs = [q.standard(np.random.default_rng(s).gamma(4, size=40_000)) for s in (4, 5)]
        zb, wb = map(np.array, zip(*[q.binned(z, 512) for z in zs]))
        a, b = q.train(zb, wb, 2, top=0.01), q.train(zb, wb, 2, top=0.01)
        self.assertEqual(a, b)
        for p in (1, 2):
            self.assertGreater(a[p]["tail"], 2 * 0.01)
            self.assertLess(a[p]["tail"], q.ceiling(0.01, p) + 1e-9)
        self.assertGreater(a[2]["tail"], a[1]["tail"])
        self.assertAlmostEqual(q.ceiling(0.25, 1), 1.0)         # one round finds one marked item of four

    def test_the_gate_count_is_the_gate_lists(self):
        for n, k, p in ((6, 2, 1), (9, 3, 2)):
            own, pair = toy(n)
            gl = q.gates(n, k, own, pair, [0.1] * p, [0.2] * p)
            counted = sum(q.CNOTS.get(g[0], 0) for g in gl) + p * 12 * (n - 2)
            self.assertEqual(q.two_qubit_gates(n, k, p)["total"], counted)
            self.assertEqual(sum(g[0] == "cp" for g in gl), p * n * (n - 1) // 2)
        self.assertEqual(len(q.mixes(9, 3)), comb(9, 3))


class Score(unittest.TestCase):
    def test_risk_keeps_each_spread_and_pulls_ties_halfway_to_the_average(self):
        rng = np.random.default_rng(0)
        m = rng.normal(0, 0.02, (300, 4))
        m[:, 1] = 0.8 * m[:, 0] + 0.2 * m[:, 1]
        m[5, 2] = np.nan
        C = c7.risk(m, 0.5)
        x = np.where(np.isfinite(m), m - np.nanmean(m, 0), 0.0)
        S = x.T @ x / 299
        np.testing.assert_allclose(np.diag(C), np.diag(S))
        rho = S / np.sqrt(np.outer(np.diag(S), np.diag(S)))
        mean = rho[~np.eye(4, dtype=bool)].mean()
        self.assertAlmostEqual(C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]), 0.5 * rho[0, 1] + 0.5 * mean)
        np.testing.assert_allclose(c7.risk(m, 0.0), S)

    def test_the_parts_a_quantum_computer_takes_rebuild_the_score(self):
        rng = np.random.default_rng(1)
        C = c7.risk(rng.normal(0, 0.02, (120, 9)))
        read = rng.normal(0, 0.01, 9)
        read[4] = np.nan                                         # a name with no reading sits at the mean
        for w in (0.0, 0.5):
            P = c7.problem(C, read, w, k=3)
            raw = q.score(P["own"], P["pair"], P["idx"])
            np.testing.assert_allclose(raw - raw.mean(), P["z"], atol=1e-9)
            self.assertAlmostEqual(float(P["z"].std()), 1.0)
        v = c7.problem(C, None, 0.0, k=3)["v"]
        i = c7.problem(C, None, 0.0, k=3)["idx"][0]
        self.assertAlmostEqual(float(v[0]), float(C[np.ix_(i, i)].sum() / 9))    # the three in equal parts

    def test_the_calm_group_is_found_and_the_reading_moves_the_choice(self):
        rng = np.random.default_rng(2)
        m = rng.normal(0, 0.03, (250, 10))
        m[:, [2, 5, 7]] *= 0.2
        C = c7.risk(m)
        P = c7.problem(C, None, 0.0, k=3)
        self.assertEqual(tuple(P["idx"][np.argmin(P["z"])]), (2, 5, 7))
        self.assertEqual(c7.greedy(P["own"], P["pair"], 3), (2, 5, 7))
        self.assertEqual(c7.where(P["idx"], (2, 5, 7)), int(np.argmin(P["z"])))
        read = np.zeros(10)
        read[[0, 1, 9]] = 1.0
        P = c7.problem(np.eye(10) * 1e-4, read, 0.5, k=3)        # equal risks: only the reading tells mixes apart
        self.assertEqual(tuple(P["idx"][np.argmin(P["z"])]), (0, 1, 9))


def angles(depths=c7.DEPTHS):
    one = {str(p): {"gammas": [0.5] * p, "betas": [-1.2] * p} for p in depths}
    return {c7.key("Q", w): one for w in c7.WEIGHTS}


class Clock(unittest.TestCase):
    def setUp(self):
        self.patches = [mock.patch.object(c7, n, v) for n, v in (
            ("LOOK", 40), ("NEED", 30), ("MIN_NAMES", 6), ("K", 3), ("READER", ("L", "P", "how")),
            ("READINGS", 5), ("SEEDS", (100, 101)))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_later_prices_change_no_earlier_pick_and_no_earlier_trade(self):
        from brain import challenge6 as c6
        D, E = data6(), data6()
        mth, s, e = c7.months(D.base.dates, "2025-01")[-1]
        cut = s + 7
        rng = np.random.default_rng(9)
        E.base.close[cut:] *= rng.uniform(0.2, 5, E.base.close[cut:].shape)
        E.base.open[cut + 1:] *= rng.uniform(0.2, 5, E.base.open[cut + 1:].shape)
        E.base.raw_close[cut:], E.base.raw_open[cut + 1:] = E.base.close[cut:], E.base.open[cut + 1:]
        for k in c5.FRAME:
            E.d5.feat[k][cut:] = rng.normal(size=E.d5.feat[k][cut:].shape)
        Xa, Xb, ta, tb = c6.inputs(D), c6.inputs(E), c5.trade_returns(D.base), c5.trade_returns(E.base)
        day = str(D.base.dates[cut])
        for k_ in (c7.key("Q", 0.0), c7.key("Q", 0.5), c7.key("X", 0.25), c7.key("B", 0.75)):
            a = c7.month_run(D, Xa, ta, s, e, angles(), diary_key=k_, stats=True, outcomes=True)
            b = c7.month_run(E, Xb, tb, s, e, angles(), diary_key=k_)
            early = lambda log: [x for x in log if x["date"] <= day and x["do"] in ("buy", "sell")]   # noqa: E731
            self.assertTrue(early(a["combos"][k_]["log"]), k_)
            self.assertEqual(early(a["combos"][k_]["log"]), early(b["combos"][k_]["log"]), k_)
            self.assertEqual(a["combos"][k_]["nav"][:cut - s], b["combos"][k_]["nav"][:cut - s], k_)
            first = lambda got: [m["picks"] for m in got["mornings"] if m["date"] < day]              # noqa: E731
            self.assertTrue(first(a))
            self.assertEqual(first(a), first(b), k_)

    def test_only_the_menu_is_bought_three_at_a_time_and_the_outcomes_change_no_pick(self):
        from brain import challenge6 as c6
        D = data6()
        D.base.close[-60:] = D.base.close[-61]                  # flat prices: the floor stays away
        D.base.open[-60:] = D.base.raw_open[-60:] = D.base.raw_close[-60:] = D.base.close[-60:]
        X, tr = c6.inputs(D), c5.trade_returns(D.base)
        mth, s, e = c7.months(D.base.dates, "2025-01")[-2]
        on = {t for t, yes in zip(D.base.names, D.menu) if yes}
        k_ = c7.key("Q", 0.25)
        a = c7.month_run(D, X, tr, s, e, angles(), seeds=(c7.SEED, *c7.SEEDS), diary_key=k_, stats=True, outcomes=True)
        b = c7.month_run(D, X, tr, s, e, angles(), seeds=(c7.SEED, *c7.SEEDS), diary_key=k_)
        self.assertEqual([m["picks"] for m in a["mornings"]], [m["picks"] for m in b["mornings"]])
        self.assertEqual(a["combos"][k_]["log"], b["combos"][k_]["log"])
        for m in a["mornings"]:
            for name, held in m["picks"].items():
                self.assertEqual(len(set(held)), 3, name)
                self.assertTrue(set(held) <= on, name)
        self.assertIn(f"{k_}#100", a["combos"])
        self.assertTrue(any(m["r3"] for m in a["mornings"]))
        r1 = a["mornings"][0]["r1"][k_]
        self.assertEqual(r1["mixes"], comb(a["mornings"][0]["names"], 3))
        x = a["mornings"][0]["r1"][c7.key("Q", 0.0)]
        self.assertTrue(0 <= x["pick"] < 1 and 0 <= x["greedy"] < 1)
        self.assertAlmostEqual(sum(x["1"]["share"]) / 2, x["1"]["share"][0], delta=1.0)

    def test_the_candidates_and_the_order(self):
        self.assertEqual(c7.CANDIDATES, ("Q-w00", "Q-w25", "Q-w50", "Q-w75"))
        self.assertEqual(c7.weight_of("Q-w25"), 0.25)
        rows = [{"key": "Q-w00", "family": "Q", "mean": 505.0, "median": 504.0, "worst": 470.0},
                {"key": "Q-w25", "family": "Q", "mean": 520.0, "median": 510.0, "worst": 400.0},
                {"key": "X-w00", "family": "X", "mean": 530.0, "median": 510.0, "worst": 480.0}]
        self.assertEqual(c7.choose(rows), "Q-w00")              # the wilder one is out; another kind is no candidate
        rows[0]["mean"] = 499.0
        self.assertEqual(c7.choose(rows), "CASH")


if __name__ == "__main__":
    unittest.main()
