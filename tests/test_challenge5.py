"""The fifth run (brain/challenge5.py): the clock, the fit, the fills and the choice; and the network itself."""
import unittest

import numpy as np

from brain import challenge as ch
from brain import challenge5 as c5
from brain.tables import Tables


def data(n=150, m=24, seed=0):
    rng = np.random.default_rng(seed)
    close = 20 * np.exp(np.cumsum(rng.normal(0, 0.03, (n, m)), 0))
    open_ = close * np.exp(rng.normal(0, 0.01, (n, m)))
    days = np.arange("2025-01-01", "2026-06-01", dtype="datetime64[D]")
    dates = np.array([str(d) for d in days if np.is_busday(d)][:n])
    B = ch.Data(dates=dates, names=[f"T{j}" for j in range(m)], open=open_, close=close, raw_open=open_.copy(),
                raw_close=close.copy(), has=np.ones((n, m), bool), dv=np.full((n, m), 50e6), ok=np.ones((n, m), bool),
                chance=rng.uniform(0, 0.4, (n, m)), half=rng.uniform(0.02, 0.3, (n, m)))
    feat = {k: rng.normal(size=(n, m)).astype(np.float32) for k in c5.FRAME}
    mood = {k: rng.uniform(0, 1, n) for k in ("vix", "mkt5", "mkt20")}
    return c5.Data5(B, feat, mood)


SOME = [c5.Combo("T2", "PBM", "up", 5, "all"), c5.Combo("T3", "PB", "how", 10, "liq"), c5.Combo("L", "P", "up", 5, "all")]


class Clock(unittest.TestCase):
    def test_later_prices_change_no_earlier_trade_and_no_fitted_number(self):
        D = data()
        mth, s, e = c5.months(D.base.dates)[-1]
        cut = s + 7                                             # scramble everything from this session's close on
        E = data()
        rng = np.random.default_rng(9)
        E.base.close[cut:] *= rng.uniform(0.2, 5, E.base.close[cut:].shape)
        E.base.open[cut + 1:] *= rng.uniform(0.2, 5, E.base.open[cut + 1:].shape)
        E.base.raw_close[cut:], E.base.raw_open[cut + 1:] = E.base.close[cut:], E.base.open[cut + 1:]
        E.base.chance[cut:] = rng.uniform(0, 0.4, E.base.chance[cut:].shape)
        E.base.half[cut:] = rng.uniform(0.02, 0.3, E.base.half[cut:].shape)
        for k in c5.FRAME:
            E.feat[k][cut:] = rng.normal(size=E.feat[k][cut:].shape)
        for k in E.mood:
            E.mood[k][cut:] = rng.uniform(0, 1, len(E.mood[k][cut:]))
        Xa, Xb, ta, tb = c5.inputs(D), c5.inputs(E), c5.trade_returns(D.base), c5.trade_returns(E.base)
        day = str(D.base.dates[cut])
        for c in SOME:
            a = c5.month_run(D, Xa, ta, s, e, [c], diary_key=c.key)[c.key]
            b = c5.month_run(E, Xb, tb, s, e, [c], diary_key=c.key)[c.key]
            early = lambda log: [x for x in log if x["date"] <= day and x["do"] in ("buy", "sell")]   # noqa: E731
            self.assertTrue(early(a["log"]), c.key)
            self.assertEqual(early(a["log"]), early(b["log"]), c.key)
            self.assertEqual(a["nav"][:cut - s], b["nav"][:cut - s], c.key)
        ma, _ = c5.fit("T3", Xa, ta, "how", c5.cut_for(s))
        mb, _ = c5.fit("T3", Xb, tb, "how", c5.cut_for(s))
        for x, y in zip(ma.A, mb.A):
            np.testing.assert_array_equal(x, y)

    def test_a_fit_learns_only_from_trades_closed_before_the_month(self):
        D = data()
        B = D.base
        tr = c5.trade_returns(B)
        s = 100
        i = c5.cut_for(s)
        self.assertAlmostEqual(tr[i, 3], B.open[s - 1, 3] / B.open[i + 1, 3] - 1)   # its second open is session s-1's
        self.assertTrue(np.isnan(tr[len(B.dates) - c5.H - 1:]).all())           # windows not closed are not outcomes

    def test_a_mood_reading_looks_back_only(self):
        x = np.random.default_rng(3).normal(size=400)
        a = c5.trailing_rank(x)
        y = x.copy()
        y[300:] += 5
        np.testing.assert_array_equal(a[:300], c5.trailing_rank(y)[:300])


class Trader(unittest.TestCase):
    def test_nothing_is_borrowed(self):
        D = data()
        B = D.base
        rng = np.random.default_rng(5)
        s, e = 100, 121
        score = {d - 1: rng.normal(size=len(B.names)) for d in range(s, e + 1, c5.H)}
        for k in c5.KS:
            r = c5.simulate(B, score, k, 0.0, s, e, diary=True)
            buys = [x for x in r["log"] if x["do"] == "buy"]
            self.assertTrue(buys)
            self.assertTrue(all(x["cash"] >= -1e-9 for x in r["log"] if x["do"] == "close"))
            first = [x["money"] for x in buys if x["date"] == str(B.dates[s])]
            self.assertLessEqual(sum(first), c5.CASH + 1e-6)
            self.assertTrue(all(x <= c5.CASH / k + 0.01 for x in first))

    def test_no_reading_above_zero_stays_in_cash(self):
        D = data()
        s, e = 100, 121
        score = {d - 1: np.full(len(D.base.names), -0.1) for d in range(s, e + 1, c5.H)}
        r = c5.simulate(D.base, score, 5, 0.0, s, e)
        self.assertEqual(r["final"], c5.CASH)
        self.assertEqual(r["costs"], 0.0)

    def test_the_choice_reads_the_previous_close_and_trades_every_fifth_open(self):
        D = data()
        B = D.base
        s, e = 100, 111
        B.open[s:], B.close[s:], B.raw_open[s:], B.raw_close[s:] = 20.0, 20.0, 20.0, 20.0   # flat: the floor stays out of it
        sc = lambda j: np.where(np.arange(len(B.names)) == j, 1.0, -1.0)        # noqa: E731
        r = c5.simulate(B, {s - 1: sc(3), s + 4: sc(7), s + 9: sc(7)}, 1, 0.0, s, e, diary=True)
        moves = [(x["date"], x["do"], x["t"]) for x in r["log"] if x["do"] in ("buy", "sell")]
        self.assertEqual(moves, [(str(B.dates[s]), "buy", "T3"), (str(B.dates[s + 5]), "sell", "T3"),
                                 (str(B.dates[s + 5]), "buy", "T7")])

    def test_the_floor_sells_everything_at_the_next_open_and_buys_no_more(self):
        D = data()
        B = D.base
        s, e = 100, 121
        B.close[s + 1:, :] = B.close[s + 1:, :] * 0.8            # every name closes a fifth lower from the second session
        B.open[s + 2:, :] = B.open[s + 2:, :] * 0.8
        B.raw_close[:], B.raw_open[:] = B.close, B.open
        score = {d - 1: np.linspace(0.1, 1, len(B.names)) for d in range(s, e + 1, c5.H)}
        r = c5.simulate(B, score, 5, 0.0, s, e, diary=True)
        floor = [x["date"] for x in r["log"] if x["do"] == "floor"]
        self.assertEqual(floor, [str(B.dates[s + 1])])
        sells = [x["date"] for x in r["log"] if x["do"] == "sell"]
        self.assertEqual(set(sells), {str(B.dates[s + 2])})
        self.assertEqual(len(sells), 5)
        self.assertFalse([x for x in r["log"] if x["do"] == "buy" and x["date"] > str(B.dates[s + 1])])
        self.assertAlmostEqual(r["nav"][-1], r["final"], places=6)             # all cash by then: nothing left to sell

    def test_hold_pays_both_costs(self):
        D = data()
        B = D.base
        side = ch.cost_side(50e6, 20.0)
        got = c5.hold(B, "T2", 100, 120)
        self.assertAlmostEqual(got, c5.CASH * (1 - side) / B.open[100, 2] * B.close[120, 2] * (1 - side), places=6)

    def test_the_liquid_menu_leaves_thin_names_out(self):
        D = data()
        B = D.base
        B.dv[:, :12] = 1e6
        got = c5.picks(np.linspace(1, 2, len(B.names))[::-1].copy(), B, 50, 5, c5.MENUS["liq"])
        self.assertTrue(all(i >= 12 for i in got))


class Choice(unittest.TestCase):
    def rows(self):
        return [{"key": "a", "family": "T", "mean": 560.0, "median": 520.0, "worst": 400.0},
                {"key": "b", "family": "T", "mean": 530.0, "median": 525.0, "worst": 450.0},
                {"key": "c", "family": "T", "mean": 530.0, "median": 528.0, "worst": 430.0},
                {"key": "d", "family": "L", "mean": 499.0, "median": 505.0, "worst": 480.0}]

    def test_the_risk_limit_comes_first_then_the_mean_then_the_median(self):
        self.assertEqual(c5.choose(self.rows(), "T"), "c")

    def test_cash_when_nothing_passes_with_a_mean_above_the_start(self):
        self.assertEqual(c5.choose(self.rows(), "L"), "CASH")
        self.assertEqual(c5.choose(self.rows(), "G"), "CASH")

    def test_the_grid_is_108_and_the_controls_are_beside_it(self):
        self.assertEqual(len(c5.CANDIDATES), 108)
        self.assertTrue(all(c.family == "T" for c in c5.CANDIDATES))
        self.assertEqual({c.family for c in c5.CONTROLS}, {"T1", "L", "G"})


class Network(unittest.TestCase):
    def test_tangling_learns_what_a_product_cannot(self):
        rng = np.random.default_rng(1)
        f = lambda X: (X[:, 0] - .5) * (X[:, 1] - .5) + (X[:, 2] - .5) * (X[:, 3] - .5)   # noqa: E731
        X, Xt = rng.uniform(0, 1, (20000, 6)), rng.uniform(0, 1, (5000, 6))
        r2 = lambda chi: 1 - ((Tables(6, chi).fit(X, f(X)).predict(Xt) - f(Xt)) ** 2).mean() / f(Xt).var()   # noqa: E731
        self.assertLess(r2(1), 0.6)
        self.assertGreater(r2(2), 0.9)

    def test_it_is_small_and_the_same_every_time(self):
        rng = np.random.default_rng(2)
        X, y = rng.uniform(0, 1, (3000, 13)), rng.normal(size=3000)
        a, b = Tables(13, 4).fit(X, y), Tables(13, 4).fit(X, y)
        self.assertEqual(a.numbers, 2 * (4 + 11 * 16 + 4))
        np.testing.assert_array_equal(a.predict(X[:50]), b.predict(X[:50]))


if __name__ == "__main__":
    unittest.main()
