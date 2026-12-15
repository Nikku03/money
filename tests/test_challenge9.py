"""The ninth run: short trades. The trader's rules, and that nothing later than a close is read at it."""
import unittest

import numpy as np

from brain import challenge
from brain import challenge5 as c5
from brain import challenge9 as c9


def _dates(n: int) -> np.ndarray:
    return np.busday_offset("2024-01-02", np.arange(n), roll="forward").astype(str)


def flat(n: int = 40, m: int = 6, u: float = 0.02):
    """Every stock at $10 on every session, liquid, with a usual day of ``u``; the last two names are the funds."""
    names = [f"S{j}" for j in range(m - 2)] + ["SPY", "IWM"]
    kind = ["small"] * (m - 4) + ["mid"] * 2 + ["fund"] * 2
    menu = np.array([k != "fund" for k in kind])
    px = np.full((n, m), 10.0)
    B = challenge.Data(dates=_dates(n), names=names, open=px.copy(), close=px.copy(), raw_open=px.copy(),
                       raw_close=px.copy(), has=np.ones((n, m), bool), dv=np.full((n, m), 2e8),
                       ok=np.tile(menu, (n, 1)), chance=np.full((n, m), 0.01), half=np.full((n, m), 0.05))
    D = c9.Data9(c5.Data5(B, {}, {}), px.copy(), px.copy(), np.full((n, m), 1e6), menu, kind)
    F = c9.Frame9(np.tile(menu, (n, 1)), np.full((n, m), u), {})
    return D, F, np.full((n, m), np.nan)


def toy(n: int = 520, m: int = 32, seed: int = 0):
    rng = np.random.default_rng(seed)
    names = [f"S{j}" for j in range(m - 2)] + ["SPY", "IWM"]
    kind = ["small"] * (m - 12) + ["mid"] * 10 + ["fund"] * 2
    menu = np.array([k != "fund" for k in kind])
    close = 20 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, m)), 0))
    open_ = close * np.exp(rng.normal(0, 0.005, (n, m)))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, (n, m))))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, (n, m))))
    B = challenge.Data(dates=_dates(n), names=names, open=open_, close=close, raw_open=open_.copy(), raw_close=close.copy(),
                       has=np.ones((n, m), bool), dv=np.full((n, m), 5e7), ok=np.tile(menu, (n, 1)),
                       chance=rng.uniform(0, 0.05, (n, m)), half=rng.uniform(0.02, 0.1, (n, m)))
    feat = {k: rng.normal(size=(n, m)).astype(np.float32) for k in c5.FRAME}
    mood = {k: rng.uniform(size=n) for k in ("vix", "mkt5", "mkt20")}
    return c9.Data9(c5.Data5(B, feat, mood), high, low, rng.lognormal(13, 0.3, (n, m)), menu, kind)


class Menu(unittest.TestCase):
    def test_the_lists_and_the_grid(self):
        import json
        from brain import config
        lists = c9.menu_lists()
        self.assertEqual((len(lists["small"]), len(lists["mid"])), (510, 430))     # 11 stand in both lists: small
        self.assertFalse(set(lists["small"]) & set(lists["mid"]))
        broad = json.loads((config.ROOT / "universe" / "us_broad.json").read_text())["tickers"]
        self.assertFalse(set(broad[:c9.MID_AFTER]) & set(lists["mid"]))
        self.assertEqual(len(c9.CANDIDATES), 28)
        self.assertEqual(len({c.key for c in c9.CANDIDATES}), 28)


class Trader(unittest.TestCase):
    def test_bought_at_the_next_open_and_sold_at_the_open_h_sessions_on(self):
        for h in c9.HOLDS:
            D, F, sc = flat()
            sc[10, 0] = 1.0
            D.base.open[11 + h, 0] = 11.0
            got = c9.simulate(D, F, sc, 0.5, h, "H", 5, 30)
            (t,) = got["trades"]
            self.assertEqual((t["in"], t["out"], t["how"]), (str(D.base.dates[11]), str(D.base.dates[11 + h]), "time"))
            self.assertAlmostEqual(t["spend"], 250.0)
            self.assertAlmostEqual(t["ret"], 1.1 * (1 - 0.0005) ** 2 - 1, places=6)
            self.assertAlmostEqual(got["final"], 500 + 250 * t["ret"], places=6)

    def test_the_stop_fills_just_under_its_level_and_never_under_the_low(self):
        D, F, sc = flat()
        sc[10, 0] = 1.0
        D.low[12, 0], D.base.close[12, 0], D.base.raw_close[12, 0] = 9.0, 9.5, 9.5   # the stop sits at 10 x (1 - 2 x 2%) = 9.60
        (t,) = c9.simulate(D, F, sc, 0.5, 3, "H", 5, 30)["trades"]
        self.assertEqual((t["out"], t["how"]), (str(D.base.dates[12]), "stop"))
        fill = 9.6 * (1 - c9.STOP_SLIP)
        self.assertAlmostEqual(t["got"], 250 * (1 - 0.0005) / 10 * fill * (1 - challenge.cost_side(2e8, fill)), places=4)
        D.low[12, 0], D.base.close[12, 0], D.base.raw_close[12, 0] = 9.58, 9.59, 9.59   # the low is above the slipped fill
        (t,) = c9.simulate(D, F, sc, 0.5, 3, "H", 5, 30)["trades"]
        self.assertAlmostEqual(t["got"], 250 * (1 - 0.0005) / 10 * 9.58 * (1 - challenge.cost_side(2e8, 9.58)), places=4)

    def test_a_gap_through_the_stop_sells_at_the_open_and_the_stock_rests_five_sessions(self):
        D, F, sc = flat()
        sc[10:20, 0] = 1.0
        D.base.open[12, 0] = D.low[12, 0] = 9.0
        ts = c9.simulate(D, F, sc, 0.5, 3, "H", 5, 30)["trades"]
        self.assertEqual((ts[0]["out"], ts[0]["how"]), (str(D.base.dates[12]), "stop at the open"))
        self.assertAlmostEqual(ts[0]["got"], 250 * (1 - 0.0005) / 10 * 9.0 * (1 - challenge.cost_side(2e8, 9.0)), places=4)
        self.assertEqual(ts[1]["in"], str(D.base.dates[18]))    # opens 13 to 17 are the five it rests

    def test_one_order_a_day_and_two_open_at_most(self):
        D = toy()
        F = c9.frame(D)
        sc = F.score["FALL"]
        got = c9.simulate(D, F, sc, -np.inf, 3, "H", 400, 500, diary=True)
        buys = [x["date"] for x in got["log"] if x["do"] == "buy"]
        self.assertEqual(len(buys), len(set(buys)))
        self.assertGreater(len(buys), 30)
        self.assertLessEqual(max(len(x["held"]) for x in got["log"] if x["do"] == "close"), c9.MAX_OPEN)

    def test_size_by_risk_and_the_cap(self):
        D, F, sc = flat(u=0.04)
        sc[10, 0] = 1.0
        (t,) = c9.simulate(D, F, sc, 0.5, 3, "R", 5, 30)["trades"]
        self.assertAlmostEqual(t["spend"], 500 * c9.RISK / (c9.STOP_DAYS * 0.04))       # a stop costs 2%
        D, F, sc = flat(u=0.01)
        sc[10, 0] = 1.0
        (t,) = c9.simulate(D, F, sc, 0.5, 3, "R", 5, 30)["trades"]
        self.assertAlmostEqual(t["spend"], 250.0)                                       # capped at half

    def test_the_brake_halves_new_trades_and_no_floor_ends_the_month(self):
        D, F, sc = flat()
        sc[10, 0] = sc[12, 1] = sc[20, 2] = 1.0
        D.base.open[12, 0] = D.low[12, 0] = D.base.close[12, 0] = 5.0   # half the account loses half
        ts = c9.simulate(D, F, sc, 0.5, 3, "H", 5, 30)["trades"]
        self.assertEqual(len(ts), 3)
        value = 250 + ts[0]["got"]
        self.assertLess(value, 500 * (1 - c9.BRAKE))
        self.assertAlmostEqual(ts[1]["spend"], value * c9.PART / 2, places=4)
        self.assertAlmostEqual(ts[2]["spend"], ts[1]["spend"], delta=1.0)      # still trading, still half size

    def test_below_the_bar_nothing_is_bought(self):
        D, F, sc = flat()
        sc[10, 0] = 1.0
        self.assertEqual(c9.simulate(D, F, sc, 1.5, 3, "H", 5, 30)["trades"], [])


class Known(unittest.TestCase):
    def test_later_prices_change_no_earlier_reading_or_trade(self):
        D = toy()
        cut = 470
        E = toy()
        rng = np.random.default_rng(9)
        for a in (E.base.open, E.base.close, E.high, E.low, E.vol, E.base.raw_open, E.base.raw_close):
            a[cut + 1:] *= rng.uniform(0.5, 1.5, a[cut + 1:].shape)
        F, G = c9.frame(D), c9.frame(E)
        np.testing.assert_array_equal(F.tradable[:cut + 1], G.tradable[:cut + 1])
        for k in F.score:
            np.testing.assert_array_equal(F.score[k][:cut + 1], G.score[k][:cut + 1])
            self.assertEqual(c9.bar_for(F.score[k], 420), c9.bar_for(G.score[k], 420))
            a = c9.simulate(D, F, F.score[k], c9.bar_for(F.score[k], 420), 3, "R", 420, cut)
            b = c9.simulate(E, G, G.score[k], c9.bar_for(G.score[k], 420), 3, "R", 420, cut)
            self.assertEqual(a["trades"], b["trades"])
            self.assertEqual(a["nav"], b["nav"])

    def test_the_learner_reads_no_trade_that_ends_after_the_month_begins(self):
        D = toy()
        F, X = c9.frame(D), c9.inputs(D)
        s, e, h = 450, 470, 3
        tr = c9.trade_returns(D.base, h)
        a = c9.learn(D, F, X, tr, h, s, e)
        self.assertTrue(np.isfinite(a[s - 1:e + 1]).any())
        tr2 = tr.copy()
        tr2[c9.cut_for(s, h) + 1:] = 9.0
        np.testing.assert_array_equal(a, c9.learn(D, F, X, tr2, h, s, e))
        last = c9.cut_for(s, h)                                 # its last trade: bought at last+1, sold at last+1+h
        self.assertEqual(last + 1 + h, s - 1)

    def test_the_setups_read_planted_moves(self):
        D = toy()
        B, r = D.base, 300
        for a in (B.close, B.open, D.high, D.low):
            a[r - 2:, 3] *= 0.80                                # stock 3: a slide of a fifth over three sessions
            a[r:, 7] *= 1.25                                    # stock 7: a jump of a quarter today
        D.vol[r, 7] *= 6
        F = c9.frame(D)
        self.assertEqual(int(np.nanargmax(F.score["FALL"][r])), 3)
        self.assertEqual(int(np.nanargmax(F.score["JUMP"][r])), 7)
        self.assertEqual(int(np.nanargmax(F.score["HIGH"][r])), 7)
        self.assertTrue(np.isnan(F.score["CALM"][r, 3]))        # a slide with a news-sized session is not calm
        self.assertTrue(np.isnan(F.score["FALL"][r, -1]))       # a fund is never on the menu

    def test_the_bar_is_cleared_at_two_closes_in_five(self):
        D = toy()
        sc = c9.frame(D).score["RISE"]
        s = 450
        bar = c9.bar_for(sc, s)
        best = np.array([c9.best_of(sc, r) for r in range(s - 1 - c9.BAR_LOOK, s - 1)])
        self.assertAlmostEqual(float((best >= bar).mean()), c9.CLEAR, delta=0.01)


class Pacing(unittest.TestCase):
    """The second declaration (9b): a bar for each close and a cap on buys."""

    def test_no_more_than_three_buys_in_any_five_sessions(self):
        from brain import challenge9b as c9b
        self.assertEqual(c9b.PACE, {"look": 20, "clear": 0.6, "cap": (3, 5)})
        D = toy()
        F = c9.frame(D)
        sc = F.score["RISE"]
        got = c9.simulate(D, F, sc, np.nan, 2, "H", 400, 500, diary=True, bars=np.full(len(sc), -np.inf), cap=(3, 5))
        at = {str(d): i for i, d in enumerate(D.base.dates)}
        rows = np.array([at[x["date"]] for x in got["log"] if x["do"] == "buy"])
        most = max(int(((rows > r - 5) & (rows <= r)).sum()) for r in rows)
        self.assertEqual(most, 3)                               # the cap binds: without it there is a buy a day
        free = c9.simulate(D, F, sc, -np.inf, 2, "H", 400, 500)
        self.assertGreater(len(free["trades"]), len(got["trades"]))

    def test_the_bar_of_a_close_reads_only_the_closes_before_it(self):
        sc = np.random.default_rng(3).normal(size=(400, 12))
        bars = c9.bars_rolling(sc, 20, 0.6)
        later = sc.copy()
        later[300:] += 5.0
        np.testing.assert_array_equal(bars[:301], c9.bars_rolling(later, 20, 0.6)[:301])
        self.assertTrue(np.isinf(bars[:20]).all())
        best = sc.max(1)
        for r in (20, 137, 399):
            self.assertEqual(int((best[r - 20:r] >= bars[r]).sum()), 12)       # cleared at 12 of the 20 before

    def test_later_prices_change_no_earlier_trade_with_the_pacing(self):
        from brain import challenge9b as c9b
        D, E, cut = toy(), toy(), 470
        for a in (E.base.open, E.base.close, E.high, E.low, E.vol):
            a[cut + 1:] *= 1.3
        F, G = c9.frame(D), c9.frame(E)
        for k in ("FALL", "HIGH"):
            a = c9.simulate(D, F, F.score[k], np.nan, 3, "R", 420, cut, **{k_: v for k_, v in c9.pacing(F.score[k], 420, c9b.PACE).items() if k_ != "bar"})
            b = c9.simulate(E, G, G.score[k], np.nan, 3, "R", 420, cut, **{k_: v for k_, v in c9.pacing(G.score[k], 420, c9b.PACE).items() if k_ != "bar"})
            self.assertEqual(a["trades"], b["trades"])
            self.assertGreater(len(a["trades"]), 5)

    def test_the_demonstration_under_a_cash_answer(self):
        from brain import challenge9b as c9b
        row = Choice().row
        self.assertEqual(c9b.shown_for([row("A", 499.0), row("B", 498.0)]), "A")              # first by the order
        self.assertEqual(c9b.shown_for([row("A", 499.0, fewest=1), row("B", 502.0, worst=300.0)]), "B")   # none passes
        rows = [row("LEARN-3H", 499.0), row("CALM-2R", 493.0), row("HIGH-2H", 490.0)]
        self.assertEqual((c9b.shown_for(rows), c9b.second_for(rows)), ("LEARN-3H", "CALM-2R"))


class Choice(unittest.TestCase):
    def row(self, key, mean, worst=480.0, per_week=1.8, fewest=5, median=500.0):
        return {"key": key, "mean": mean, "median": median, "worst": worst, "per_week": per_week, "fewest": fewest}

    def test_the_declared_order(self):
        rows = [self.row("A", 520.0, worst=400.0), self.row("B", 515.0, per_week=1.2), self.row("C", 512.0, fewest=3),
                self.row("D", 505.0), self.row("E", 505.0, median=510.0), self.row("F", 501.0)]
        self.assertEqual([r["key"] for r in c9.order(rows)], ["E", "D", "F"])
        self.assertEqual(c9.choose(rows), "E")
        self.assertEqual(c9.choose([self.row("A", 499.0), self.row("B", 600.0, worst=300.0)]), "CASH")


if __name__ == "__main__":
    unittest.main()
