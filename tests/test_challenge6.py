"""The sixth run (brain/challenge6.py, brain/wide.py, brain/sources/shortinterest.py): every wider reading is
point-in-time, the trader only touches the fifty, and the pattern readings find a planted pattern."""
import unittest

import numpy as np

from brain import challenge5 as c5
from brain import challenge6 as c6
from brain import wide
from brain.sources import shortinterest as si
from brain.tables import Tables, leans, together
from tests.test_challenge5 import data as data5


def fact(tag, end, val, filed, start=None, unit="USD"):
    ns, name = tag.split(":")
    e = {"end": end, "val": val, "filed": filed}
    if start:
        e["start"] = start
    return ns, name, unit, e


def facts(*rows):
    out: dict = {"facts": {}}
    for ns, name, unit, e in rows:
        out["facts"].setdefault(ns, {}).setdefault(name, {"units": {}})["units"].setdefault(unit, []).append(e)
    return out


NI, REV, ASSETS, SH = "us-gaap:NetIncomeLoss", "us-gaap:Revenues", "us-gaap:Assets", "dei:EntityCommonStockSharesOutstanding"
BASE = [
    fact(REV, "2023-12-31", 400.0, "2024-02-20", "2023-01-01"),
    fact(REV, "2023-06-30", 180.0, "2023-08-05", "2023-01-01"),
    fact(NI, "2023-12-31", 40.0, "2024-02-20", "2023-01-01"),
    fact(NI, "2023-06-30", 18.0, "2023-08-05", "2023-01-01"),
    fact(ASSETS, "2023-12-31", 1000.0, "2024-02-20"),
    fact(SH, "2023-02-10", 100.0, "2023-02-20", unit="shares"),
    fact(SH, "2024-02-10", 110.0, "2024-02-20", unit="shares"),
]
HALF = [
    fact(REV, "2024-06-30", 240.0, "2024-08-06", "2024-01-01"),
    fact(NI, "2024-06-30", 30.0, "2024-08-06", "2024-01-01"),
    fact(ASSETS, "2024-06-30", 1100.0, "2024-08-06"),
]


class Accounts(unittest.TestCase):
    def test_the_last_twelve_months_are_the_year_plus_this_half_minus_last_years_half(self):
        s = wide.known_accounts(facts(*BASE, *HALF))
        last = s[-1]
        self.assertEqual(last["filed"], "2024-08-06")
        self.assertAlmostEqual(last["rev"], 400 + 240 - 180)
        self.assertAlmostEqual(last["ni"], 40 + 30 - 18)
        self.assertAlmostEqual(last["grow"], 240 / 180 - 1)
        self.assertAlmostEqual(last["assets"], 1100.0)

    def test_a_later_filing_changes_no_earlier_row(self):
        a = wide.known_accounts(facts(*BASE))
        b = wide.known_accounts(facts(*BASE, *HALF, fact(REV, "2023-12-31", 999.0, "2024-09-01", "2023-01-01")))
        self.assertEqual(a, b[:len(a)])
        self.assertAlmostEqual(b[-1]["rev"], 999 + 240 - 180)   # the restatement counts from its own filing day

    def test_shares_go_to_todays_basis_and_dilution_is_split_free(self):
        s = wide.known_accounts(facts(*BASE), splits=[["2023-07-01", 2.0]])
        row = [r for r in s if r["filed"] == "2024-02-20"][0]
        self.assertAlmostEqual(row["shares"], 110.0)            # counted after the split: already today's basis
        self.assertAlmostEqual(row["dil"], 110.0 / 200.0 - 1)   # the year-ago count was before it

    def test_a_close_reads_the_accounts_filed_by_then(self):
        cal = np.array(["2024-02-19", "2024-02-20", "2024-08-05", "2024-08-06", "2025-09-01"])
        close = np.full(5, 10.0)
        a = wide.account_rows(wide.known_accounts(facts(*BASE)), cal, close)
        b = wide.account_rows(wide.known_accounts(facts(*BASE, *HALF)), cal, close)
        for k in wide.ACCOUNTS:
            np.testing.assert_array_equal(a[k][:3], b[k][:3])
        self.assertAlmostEqual(b["ey"][1], 40 / (110 * 10))
        self.assertAlmostEqual(b["ey"][3], 52 / (110 * 10))
        self.assertTrue(np.isnan(b["ey"][4]))                   # a balance sheet over 250 days old is not read


class Flow(unittest.TestCase):
    def test_counts_look_back_only(self):
        f = wide.filing_rows(100, [10, 50], [5, 6, 30], [40])
        self.assertEqual(f["k8"][6], 2)
        self.assertEqual(f["k8"][4], 0)
        self.assertEqual(f["k8"][5 + wide.NEWS], 1)
        self.assertEqual(f["offer"][39], 0)
        self.assertEqual(f["offer"][40], 1)
        self.assertTrue(np.isnan(f["since"][9]))
        self.assertEqual(f["since"][10], 0)
        self.assertEqual(f["since"][49], 39)
        self.assertEqual(f["since"][50], 0)

    def test_insiders_count_from_the_filing_day(self):
        r = wide.insider_rows(200, [(20, "P", 1000.0), (30, "S", 500.0), (30, "P", None)])
        self.assertEqual(r["insbuy"][19], 0)
        self.assertAlmostEqual(r["insbuy"][20], np.log1p(1000))
        self.assertAlmostEqual(r["insbuy"][20 + wide.INSIDER - 1], np.log1p(1000))
        self.assertEqual(r["insbuy"][20 + wide.INSIDER], 0)
        self.assertAlmostEqual(r["inssell"][30], np.log1p(500))

    def test_short_interest_is_not_read_before_it_is_public(self):
        cal = np.array([str(d) for d in np.arange("2024-01-02", "2024-05-01", dtype="datetime64[D]") if np.is_busday(d)])
        one = {"settle": np.array(["2024-01-12", "2024-01-31", "2024-02-15"]), "short": np.array([10.0, 20.0, 40.0]),
               "adv": np.ones(3), "dtc": np.array([1.0, 2.0, 4.0])}
        r = wide.short_rows(cal, one, np.full(len(cal), 100.0))
        i = int(np.searchsorted(cal, "2024-01-26"))             # 14 days after the first settlement date
        self.assertTrue(np.isnan(r["si"][:i]).all())
        self.assertAlmostEqual(r["si"][i], 0.10)
        j = int(np.searchsorted(cal, si.public_on("2024-02-15")))
        self.assertAlmostEqual(r["si"][j - 1], 0.20)
        self.assertAlmostEqual(r["si"][j], 0.40)
        self.assertAlmostEqual(r["sich"][j], 40 / 10 - 1)       # against two reports before
        more = {k: np.append(v, v[-1]) for k, v in one.items()}
        more["settle"][-1], more["short"][-1] = "2024-02-29", 99.0
        r2 = wide.short_rows(cal, more, np.full(len(cal), 100.0))
        k = int(np.searchsorted(cal, si.public_on("2024-02-29")))
        np.testing.assert_array_equal(r["si"][:k], r2["si"][:k])
        self.assertTrue(np.isnan(r["si"][-1]))                  # 45 days after it became public it is not read

    def test_the_files_dates_and_both_layouts(self):
        self.assertEqual(si.settlements("2024-01-01", "2024-03-31"),
                         ["2024-01-15", "2024-01-31", "2024-02-15", "2024-02-29", "2024-03-15", "2024-03-29"])
        head = ("accountingYearMonthNumber|symbolCode|issueName|issuerServicesGroupExchangeCode|marketClassCode|"
                "currentShortPositionQuantity|previousShortPositionQuantity|stockSplitFlag|averageDailyVolumeQuantity|"
                "daysToCoverQuantity|revisionFlag|changePercent|changePreviousNumber|settlementDate")
        old = head + "\n20240115|BRK.B|Berkshire|A|NYSE|100|90||50|2.0||1|10|2024-01-15\n"
        new = "|".join(f'"{h}"' for h in head.split("|")) + '\n"20261113"|"GNTX"|"Gentex"|"R"|"NNM"|"300"|"1"||"60"|"5.0"||"1"|"1"|"2026-11-13"\n'
        self.assertEqual(si.parse(old.encode())["BRKB"], (100.0, 50.0, 2.0))
        self.assertEqual(si.parse(new.encode())["GNTX"], (300.0, 60.0, 5.0))
        self.assertEqual(si.public_on("2024-01-15"), "2024-01-29")


class Influence(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.n, self.m = 700, 12
        self.ex = rng.normal(0, 0.02, (self.n, self.m))
        self.drv = rng.normal(0, 0.01, self.n)
        self.ex[:, 0] += 2.0 * self.drv                         # stock 0 is tied to the driver

    def test_a_tie_is_found_and_reads_only_the_past(self):
        t = wide.ties(self.ex, self.drv)
        self.assertAlmostEqual(float(t[-1, 0]), 2.0, delta=0.5)
        self.assertLess(abs(float(t[-1, 5])), 0.6)
        ex2, drv2 = self.ex.copy(), self.drv.copy()
        ex2[500:] += 1.0
        drv2[500:] *= 3
        np.testing.assert_array_equal(t[:500], wide.ties(ex2, drv2)[:500])
        a, b = wide.pulls(self.ex, self.drv), wide.pulls(ex2, drv2)
        np.testing.assert_array_equal(a[:500], b[:500])
        ok = np.isfinite(a)
        self.assertTrue(((a[ok] >= 0) & (a[ok] <= 1)).all())

    def test_neighbours_leave_the_stock_itself_out_and_read_only_the_past(self):
        rng = np.random.default_rng(5)
        ex5 = rng.normal(0, 0.05, (self.n, self.m))
        sic = ["3711"] * 4 + ["3811"] * 4 + ["6021"] * 4
        own = [0, 1, 8]
        ind = wide.industry_move(ex5, sic, own)
        np.testing.assert_allclose(ind[:, 0], ex5[:, [1, 2, 3]].mean(1))           # the same three digits
        np.testing.assert_allclose(ind[:, 2], ex5[:, [9, 10, 11]].mean(1))
        month = np.array([f"2024-{1 + i // 21:02d}" for i in range(self.n)])
        ex = self.ex.copy()
        ex[:, 1] = ex[:, 0] + rng.normal(0, 0.002, self.n)      # stock 1 moves with stock 0
        p = wide.partner_move(ex, ex5, [0], month)
        self.assertTrue(np.isfinite(p[-1, 0]))
        ex2, ex52 = ex.copy(), ex5.copy()
        ex2[505:] = rng.normal(0, 0.02, ex2[505:].shape)
        ex52[505:] = 0.0
        np.testing.assert_array_equal(p[:505], wide.partner_move(ex2, ex52, [0], month)[:505])


def data6(n=150, m=24, seed=0):
    D5 = data5(n, m, seed)
    rng = np.random.default_rng(seed + 50)
    w = m - 2                                                   # the last two names stand for the held funds
    D5.base.ok[:, w:] = False
    W = {k: rng.normal(size=(n, w)).astype(np.float32) for k in wide.COLS}
    for k in wide.PULLS:
        W[k] = rng.uniform(0, 1, (n, w)).astype(np.float32)
    W["ey"][:, 3] = np.nan
    menu = np.zeros(m, bool)
    menu[:w:3] = True
    return c6.Data6(D5, W, menu)


SOME = [c6.Combo("T2", "W", "up", 5), c6.Combo("T3", "C", "how", 10), c6.Combo("L", "PM", "up", 5)]


class Run(unittest.TestCase):
    def test_the_fifty_and_the_grid(self):
        names = [f"N{i}" for i in range(510)]
        self.assertEqual(c6.fifty(names), names[::10][:50])
        self.assertEqual(len(c6.fifty()), 50)
        self.assertEqual(len(c6.CANDIDATES), 48)
        self.assertEqual({c.family for c in c6.CANDIDATES}, {"T"})
        self.assertEqual(len(c6.COLS), 36)

    def test_a_missing_reading_sits_in_the_middle_and_ranks_are_among_the_tradable(self):
        D = data6()
        X = c6.inputs(D)
        c = c6.COLS.index("ey")
        self.assertTrue((X[:, 3, c] == 0.5).all())
        self.assertTrue(np.isnan(X[:, -1]).all())               # a held fund is never read
        ok = np.isfinite(X[5, :, c])
        self.assertTrue(((X[5, ok] >= 0) & (X[5, ok] <= 1)).all())
        self.assertAlmostEqual(float(np.delete(X[5, :22, c], 3).mean()), 0.5, places=6)

    def test_only_the_fifty_are_traded(self):
        D = data6()
        D.base.close[:] = D.base.open[:] = D.base.raw_open[:] = D.base.raw_close[:] = 20.0   # the floor stays away
        X, tr = c6.inputs(D), c5.trade_returns(D.base)
        mth, s, e = c6.months(D.base.dates, "2025-01")[-1]
        on = {t for t, yes in zip(D.base.names, D.menu) if yes}
        for c in SOME:
            log = c6.month_run(D, X, tr, s, e, [c], diary_key=c.key)["combos"][c.key]["log"]
            bought = {x["t"] for x in log if x["do"] == "buy"}
            self.assertTrue(bought <= on, c.key)

    def test_later_prices_and_readings_change_no_earlier_trade_and_no_fitted_number(self):
        D, E = data6(), data6()
        mth, s, e = c6.months(D.base.dates, "2025-01")[-1]
        cut = s + 7
        rng = np.random.default_rng(9)
        E.base.close[cut:] *= rng.uniform(0.2, 5, E.base.close[cut:].shape)
        E.base.open[cut + 1:] *= rng.uniform(0.2, 5, E.base.open[cut + 1:].shape)
        E.base.raw_close[cut:], E.base.raw_open[cut + 1:] = E.base.close[cut:], E.base.open[cut + 1:]
        for k in E.wide:
            E.wide[k][cut:] = rng.uniform(0, 1, E.wide[k][cut:].shape)
        for k in c5.FRAME:
            E.d5.feat[k][cut:] = rng.normal(size=E.d5.feat[k][cut:].shape)
        Xa, Xb, ta, tb = c6.inputs(D), c6.inputs(E), c5.trade_returns(D.base), c5.trade_returns(E.base)
        np.testing.assert_array_equal(Xa[:cut], Xb[:cut])
        day = str(D.base.dates[cut])
        for c in SOME:
            a = c6.month_run(D, Xa, ta, s, e, [c], diary_key=c.key)["combos"][c.key]
            b = c6.month_run(E, Xb, tb, s, e, [c], diary_key=c.key)["combos"][c.key]
            early = lambda log: [x for x in log if x["date"] <= day and x["do"] in ("buy", "sell")]   # noqa: E731
            self.assertEqual(early(a["log"]), early(b["log"]), c.key)
            self.assertEqual(a["nav"][:cut - s], b["nav"][:cut - s], c.key)
        ma, _ = c5.fit("T3", Xa, ta, "how", c5.cut_for(s))
        mb, _ = c5.fit("T3", Xb, tb, "how", c5.cut_for(s))
        for x, y in zip(ma.A, mb.A):
            np.testing.assert_array_equal(x, y)

    def test_agreement_and_holding_the_menu(self):
        a = np.arange(20.0)
        self.assertAlmostEqual(c6.agreement(a, a * 3 + 1), 1.0)
        self.assertAlmostEqual(c6.agreement(a, -a), -1.0)
        self.assertTrue(np.isnan(c6.agreement(a[:5], a[:5])))
        D = data6()
        D.base.close[:] = D.base.open[:] = D.base.raw_open[:] = D.base.raw_close[:] = 20.0
        v = c6.hold_all(D.base, D.menu, 100, 120)
        self.assertLess(v, 500.0)                               # flat prices: only the costs are lost
        self.assertGreater(v, 495.0)

    def test_the_twins(self):
        self.assertEqual(c6._twin("T3-W-how-10", inputs="P"), "T3-P-how-10")
        self.assertEqual(c6._twin("T3-W-how-10", kind="T1"), "T1-W-how-10")


class Patterns(unittest.TestCase):
    def test_a_planted_pair_is_read_back(self):
        rng = np.random.default_rng(1)
        X = rng.random((20000, 8))
        y = 4 * (X[:, 1] - 0.5) * (X[:, 6] - 0.5) + (X[:, 3] - 0.5) + rng.normal(0, 0.3, len(X))
        m = Tables(8, 3).fit(X, y)
        L, T = leans(m, X[:4000]), together(m, X[:4000])
        self.assertEqual(set(np.argsort(-L)[:3]), {1, 3, 6})
        self.assertEqual(tuple(sorted(np.unravel_index(np.argmax(T), T.shape))), (1, 6))
        self.assertLess(T[1, 3], 0.1 * T[1, 6])                 # an input that only adds is not "together"
        self.assertEqual(Tables(8, 1).fit(X, y).tangle(), [0.0] * 7)
        self.assertGreater(max(m.tangle()), 0.05)


if __name__ == "__main__":
    unittest.main()
