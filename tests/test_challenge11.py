"""The eleventh run: the literature's facts. That each reads what it says and nothing later, and the three arms."""
import itertools
import unittest

import numpy as np

from brain import challenge9 as c9
from brain import challenge10 as c10
from brain import challenge11 as c11
from tests.test_challenge9 import flat, toy
from tests.test_challenge10 import ANGLES, plain, synthetic

KEYS = [f[0] for f in c11.FACTS]


def toy_wide(D, seed: int = 0) -> dict:
    """Readings as the sixth run's would come: accounts, industry, short interest, insiders, sessions since results."""
    rng = np.random.default_rng([seed, 11])
    n, m = D.base.close.shape
    W = {"roa": rng.normal(0.02, 0.05, (n, m)), "dil": rng.normal(0.03, 0.05, (n, m)), "by": rng.lognormal(-0.5, 0.5, (n, m)),
         "ind5": rng.normal(0, 0.02, (n, m)), "si": rng.uniform(0, 0.2, (n, m)),
         "insbuy": np.where(rng.random((n, m)) < 0.1, 9.0, 0.0)}
    off = rng.integers(0, 63, m)
    since = (np.arange(n)[:, None] + off[None, :]) % 63.0           # a report every 63 sessions
    since[np.arange(n)[:, None] < (63 - off)[None, :]] = np.nan     # none known before the first
    W["since"] = since
    return {k: v.astype(np.float32) for k, v in W.items()}


class Patterns(unittest.TestCase):
    def test_the_grid_and_the_sources(self):
        self.assertEqual((c11.NF, len(set(KEYS))), (13, 13))
        self.assertTrue(all(f[3] in (0, 1) and f[4] for f in c11.FACTS))
        self.assertEqual([k for k, g in zip(KEYS, c11.GOOD) if not g], ["LOTT", "DILUTE", "SHORT"])
        self.assertEqual(len(c11.CANDIDATES), 12)
        self.assertEqual(len({c.key for c in c11.CANDIDATES}), 12)

    def test_the_patterns_that_never_go_against_the_literature(self):
        ids = c11.lit_ids()
        self.assertEqual((len(ids), len(set(ids.tolist()))), (8192, 8192))
        self.assertEqual(int(ids[0]), 3 ** c11.NF - 1)                         # nothing asked for
        self.assertEqual(c10.digits(int(ids[-1])), c11.GOOD)                   # every fact on its good side
        self.assertTrue(all(c11.against(int(p)) == 0 for p in ids[::37]))
        inside = set(ids.tolist())
        for p in np.random.default_rng(0).integers(0, 3 ** c11.NF, 3000):
            self.assertEqual(c11.against(int(p)) == 0, int(p) in inside)

    def test_each_fact_alone(self):
        a = c11.alone()
        inside = set(c11.lit_ids().tolist())
        self.assertEqual(len(a), 2 * c11.NF)
        for j in range(c11.NF):
            good, other = c10.digits(a[2 * j]), c10.digits(a[2 * j + 1])
            self.assertEqual((good[j], other[j]), (c11.GOOD[j], 1 - c11.GOOD[j]))
            self.assertEqual(sum(x != 2 for x in good) + sum(x != 2 for x in other), 2)
            self.assertTrue(a[2 * j] in inside and a[2 * j + 1] not in inside)
        self.assertIn("made a profit", c11.words(a[2 * KEYS.index("PROFIT")]))
        self.assertIn("made no profit", c11.words(a[2 * KEYS.index("PROFIT") + 1]))
        self.assertEqual(c11.words(3 ** c11.NF - 1), "any stock (no fact is asked for)")


class Known(unittest.TestCase):
    def setUp(self):
        self.D = toy()
        self.W = toy_wide(self.D)
        self.F = c9.frame(self.D)
        self.cells = c11.facts(self.D, self.F, self.W)

    def bit(self, r, good, key):
        return (self.cells[r][good].astype(int) >> (c11.NF - 1 - KEYS.index(key))) & 1

    def test_the_facts_read_what_they_say(self):
        B, W, r = self.D.base, self.W, 400
        c = B.close
        self.assertTrue((self.cells[:100] == -1).all())                        # the 250-session high needs 120 sessions
        good = np.flatnonzero(self.cells[r] >= 0)
        self.assertGreater(len(good), 20)
        trad = self.F.tradable[r]
        mid = lambda a: np.median(a[trad & np.isfinite(a)])                    # noqa: E731
        self.assertTrue((self.bit(r, good, "MOM") == (c[r - 20, good] > c[r - 126, good])).all())
        self.assertTrue((self.bit(r, good, "NEAR") == (c[r, good] >= 0.95 * c[r - 249:r + 1, good].max(0))).all())
        z3 = (c[r] / c[r - 3] - 1) / (self.F.u[r] * np.sqrt(3.0))
        self.assertTrue((self.bit(r, good, "LOSER") == (z3[good] <= -1.0)).all())
        dol = self.D.vol * B.raw_close
        paid = (c[r - 249:r + 1] * dol[r - 249:r + 1]).sum(0) / dol[r - 249:r + 1].sum(0)
        self.assertTrue((self.bit(r, good, "GAIN") == (c[r, good] > paid[good])).all())
        jump = (c[r - 19:r + 1] / c[r - 20:r] - 1).max(0)
        self.assertTrue((self.bit(r, good, "LOTT") == (jump[good] > mid(jump))).all())
        usual = np.median(self.D.vol[r - 60:r], 0)
        self.assertTrue((self.bit(r, good, "BUSY") == (self.D.vol[r, good] >= 1.5 * usual[good])).all())
        self.assertTrue((self.bit(r, good, "PROFIT") == (W["roa"][r, good] > 0)).all())
        self.assertTrue((self.bit(r, good, "DILUTE") == (W["dil"][r, good] > 0.05)).all())
        self.assertTrue((self.bit(r, good, "CHEAP") == (W["by"][r, good] > mid(W["by"][r].astype(float)))).all())
        self.assertTrue((self.bit(r, good, "IND") == (W["ind5"][r, good] > 0)).all())
        self.assertTrue((self.bit(r, good, "SHORT") == (W["si"][r, good] > mid(W["si"][r].astype(float)))).all())
        self.assertTrue((self.bit(r, good, "INSIDE") == (W["insbuy"][r, good] > 0)).all())
        pead = self.bit(r, good, "PEAD")
        seen = set()
        for i, g in zip(good, pead):
            k = W["since"][r, i]
            want = bool(np.isfinite(k) and 1 <= k <= 60 and c[r - int(k) + 1, i] > c[r - int(k) - 1, i])
            self.assertEqual(bool(g), want)
            seen.add((bool(np.isfinite(k) and 1 <= k <= 60), want))
        self.assertEqual(seen, {(False, False), (True, False), (True, True)})   # no report in time; met by a fall; by a rise
        spy = B.names.index("SPY")
        self.assertTrue((self.cells[:, [spy, B.names.index("IWM")]] == -1).all())   # the funds are not on the menu

    def test_a_stock_with_an_unknown_reading_does_not_count_but_no_insider_or_report_is_a_no(self):
        r = 400
        for k in ("roa", "dil", "by", "ind5", "si"):
            W = {a: b.copy() for a, b in self.W.items()}
            W[k][r, 3] = np.nan
            again = c11.facts(self.D, self.F, W)
            self.assertEqual(again[r, 3], -1)
            self.assertTrue((np.delete(again[r], 3) >= 0).sum() >= (np.delete(self.cells[r], 3) >= 0).sum() - 0)
        W = {a: b.copy() for a, b in self.W.items()}
        W["insbuy"][r, 3], W["since"][r, 3] = np.nan, np.nan
        again = c11.facts(self.D, self.F, W)
        self.assertGreaterEqual(again[r, 3], 0)
        both = (1 << (c11.NF - 1 - KEYS.index("INSIDE"))) | (1 << (c11.NF - 1 - KEYS.index("PEAD")))
        self.assertEqual(int(again[r, 3]) & both, 0)

    def test_nothing_later_is_read(self):
        D, r = self.D, 400
        for k in ("open", "close"):
            getattr(D.base, k)[r + 1:] *= 1.37
        D.base.raw_close[r + 1:] *= 0.7
        D.high[r + 1:] *= 0.5
        D.vol[r + 1:] *= 9
        W = {k: v.copy() for k, v in self.W.items()}
        for k in W:
            W[k][r + 1:] = -W[k][r + 1:] + 1
        again = c11.facts(D, c9.frame(D), W)
        self.assertTrue((again[:r + 1] == self.cells[:r + 1]).all())
        self.assertFalse((again[r + 1:] == self.cells[r + 1:]).all())

    def test_the_count_of_facts_on_the_literature_s_side(self):
        full = c10.number(c11.GOOD)                                              # as a pattern: every answer the good one
        cell = sum(g << (c11.NF - 1 - j) for j, g in enumerate(c11.GOOD))
        self.assertEqual(c10.digits(full), c11.GOOD)
        got = c11.count_of(np.array([[cell, cell ^ (2 ** c11.NF - 1), 0, -1, cell ^ 1]], np.int16))
        self.assertEqual(got[0, :3].tolist(), [13.0, 0.0, 3.0])                  # all no: the three facts whose good side is no
        self.assertTrue(np.isnan(got[0, 3]))
        self.assertEqual(got[0, 4], 12.0)


class Search(unittest.TestCase):
    def setUp(self):
        self.nf = 4
        self.cells, self.x = synthetic()
        self.plan = [("2024-01", 280, 300), ("2024-02", 301, 320)]
        good = (1, 0, 1, 1)
        self.sub = np.array(sorted(c10.number(tuple(g if (b >> j) & 1 else 2 for j, g in enumerate(good)))
                                   for b in range(2 ** self.nf)))
        self.watch = (c10.number((1, 2, 2, 2)), c10.number((0, 2, 2, 2)), 3 ** self.nf - 1)

    def go(self, h=2, **kw):
        views = (("FREE", 0, None, ANGLES), ("LIT", 0, self.sub, ANGLES))
        return c10.pass_hold(self.cells, self.x, h, self.plan, None, nf=self.nf, views=views, watch=self.watch, **kw)

    def test_the_guided_search_chooses_only_among_its_patterns(self):
        got = self.go(scrambles=2)
        inside = set(self.sub.tolist())
        for mth, s, e in self.plan:
            f = got["fits"][mth]
            rows = range(s - 2 - 2 + 1)
            past = {int(p): np.mean(plain(self.cells, self.x, c10.digits(int(p), self.nf), rows, self.nf)) for p in self.sub}
            lit = f["LIT"]
            self.assertEqual(lit["exact"]["id"], max(past, key=past.get))
            self.assertAlmostEqual(lit["best"], max(past.values()), places=10)
            self.assertAlmostEqual(lit["exact"]["mean"], max(past.values()), places=10)
            for q in [lit["routine"]["id"], lit["tries"]["id"], *lit["others"]]:
                self.assertIn(q, inside)
            self.assertLessEqual(lit["best"], f["FREE"]["best"] + 1e-12)        # a part of the patterns cannot beat all of them
            self.assertEqual(len(lit["luck"]), 2)
            self.assertEqual(lit["allowed"], 1.0)

    def test_the_month_after_for_the_guided_patterns_and_the_watched_ones(self):
        got = self.go(scrambles=0)
        for mth, s, e in self.plan:
            rec = got["oos"][mth]
            rows = range(s - 1, e - 2)
            for p, v in zip(self.watch, rec["watch"]):
                days = plain(self.cells, self.x, c10.digits(p, self.nf), rows, self.nf)
                self.assertAlmostEqual(v, np.mean(days), places=10)
            nxt = [np.mean(plain(self.cells, self.x, c10.digits(int(p), self.nf), rows, self.nf)) for p in self.sub]
            self.assertEqual(rec["LIT"]["n"], len(self.sub))
            self.assertNotIn("rho", rec["LIT"])                                # 16 patterns: too few for a rank reading
            f = got["fits"][mth]["LIT"]["exact"]
            self.assertAlmostEqual(f["next"], nxt[list(self.sub).index(f["id"])], places=10)

    def test_a_pattern_too_few_stocks_fit_is_not_allowed(self):
        need = 4
        got = self.go(scrambles=0, need=need)
        loose = self.go(scrambles=0)
        for mth, s, e in self.plan:
            rows = range(s - 2 - 2 + 1)
            allowed, past = {}, {}
            for t in itertools.product((0, 1, 2), repeat=self.nf):
                fits = [int((np.isfinite(self.x[r]) & c10.lut(t, self.nf)[self.cells[r]]).sum()) for r in rows]
                allowed[t] = (sum(k >= need for k in fits) >= c10.COVER * len(rows)
                              and sum(k > 0 for k in fits) >= max(c10.MIN_DAYS, c10.COVER * len(rows)))
                past[t] = np.mean(plain(self.cells, self.x, t, rows, self.nf))
            f = got["fits"][mth]["FREE"]
            self.assertAlmostEqual(f["allowed"], np.mean(list(allowed.values())), places=12)
            self.assertTrue(0.1 < f["allowed"] < 0.9)                          # the rule bites and leaves some
            self.assertEqual(loose["fits"][mth]["FREE"]["allowed"], 1.0)
            best = max((t for t in allowed if allowed[t]), key=past.get)
            self.assertEqual(f["exact"]["id"], c10.number(best))
            for q in [f["routine"], f["tries"]]:
                self.assertTrue(q is None or allowed[c10.digits(q["id"], self.nf)])
            lit = got["fits"][mth]["LIT"]
            self.assertTrue(allowed[c10.digits(lit["exact"]["id"], self.nf)])

    def test_the_tenth_run_s_two_searches_are_unchanged_by_default(self):
        a = c10.pass_hold(self.cells, self.x, 2, self.plan, ANGLES, nf=self.nf, scrambles=1)
        views = (("MEAN", 0, None, ANGLES), ("SURE", 1, None, ANGLES))
        b = c10.pass_hold(self.cells, self.x, 2, self.plan, None, nf=self.nf, scrambles=1, views=views)
        self.assertEqual(a["fits"], b["fits"])
        self.assertEqual(a["oos"], b["oos"])


class Trader(unittest.TestCase):
    def test_the_count_s_pick_is_the_most_traded_of_the_stocks_with_the_most_facts(self):
        D, F, _ = flat(n=60, m=8)
        B = D.base
        cells = np.zeros(B.close.shape, np.int16)                              # every fact no: three on the good side
        cells[:, 6:] = -1                                                      # the funds
        cells[:, 0] = cells[:, 1] = 1 << (c11.NF - 1 - KEYS.index("PROFIT"))   # two profitable ones: four
        cells[:, 2] = 1 << (c11.NF - 1 - KEYS.index("SHORT"))                  # one sold short more: two
        B.dv[:, 1] = 3e8
        B.dv[:, 2] = 9e8                                                       # the most traded of all, but not the most facts
        count = c11.count_of(cells)
        self.assertEqual(count[5, :3].tolist(), [4.0, 4.0, 2.0])
        cd = c11.BY_KEY["SUM-2H"]
        got = c11.trade(D, F, cells, count, "SUM", cd, 10, 50)
        self.assertTrue(got["trades"])
        self.assertEqual({t["t"] for t in got["trades"]} - {"S1", "S0"}, set())
        self.assertEqual(got["trades"][0]["t"], "S1")
        self.assertTrue(all(t["fits"] == 2 and t["count"] == 4.0 for t in got["trades"]))
        ins = sorted(int(np.searchsorted(B.dates, t["in"])) for t in got["trades"])
        for d in range(10, 51):
            self.assertLessEqual(sum(d - 5 < i <= d for i in ins), 2)
        self.assertGreaterEqual(len(ins), 2 * (41 // 5) - 2)
        names = set()
        for sd in range(6):
            names |= {t["t"] for t in c11.trade(D, F, cells, count, "SUM", cd, 10, 50, any_seed=[sd, 1])["trades"]}
        self.assertEqual(names, {"S0", "S1"})                                  # any of those with the most facts
        none = c11.trade(D, F, cells, count, None, cd, 10, 50)
        self.assertEqual((none["final"], none["trades"]), (500.0, []))

    def test_a_pattern_s_pick_is_the_tenth_run_s(self):
        D, F, _ = flat(n=60, m=8)
        cells = np.zeros(D.base.close.shape, np.int16)
        cells[:, 6:] = -1
        cells[:, 0] = cells[:, 1] = 1 << (c11.NF - 1)
        D.base.dv[:, 1] = 3e8
        p = c10.number((1,) + (2,) * (c11.NF - 1))
        a = c11.trade(D, F, cells, c11.count_of(cells), p, c11.BY_KEY["LIT-3R"], 10, 50)
        b = c10.trade(D, F, cells, p, c10.BY_KEY["MEAN-3R"], 10, 50)
        self.assertEqual([(t["t"], t["in"], t["ret"]) for t in a["trades"]], [(t["t"], t["in"], t["ret"]) for t in b["trades"]])
        self.assertEqual(a["final"], b["final"])


if __name__ == "__main__":
    unittest.main()
