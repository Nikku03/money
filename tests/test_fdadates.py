"""FDA decision dates read from 8-Ks (brain/fdadates.py): the reading rules, events, the calendar."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from brain import fdadates as fd


class Reading(unittest.TestCase):
    def test_the_wordings_companies_use(self):
        cases = [
            ("PDUFA action date November 30, 2026 NonAdvSM PDUFA target action date December 30, 2026", "2026-11-05",
             ["2026-11-30", "2026-12-30"]),
            ("BBP-418 has a November 27, 2026 PDUFA date, with Priority Review", "2026-10-29", ["2026-11-27"]),
            ("review with a February 28, 2027, Prescription Drug User Fee Act (“PDUFA”) goal date", "2026-11-16",
             ["2027-02-28"]),
            ("potential approval by the March 16, 2027 PDUFA goal date", "2026-11-16", ["2027-03-16"]),
            ("PDUFA goal date is March 16, 2027", "2026-11-03", ["2027-03-16"]),
            ("assigned a Prescription Drug User Fee Act (“PDUFA”) target action date of February 28, 2027.",
             "2026-09-08", ["2027-02-28"]),
            ("PDUFA date: Sept. 14th, 2026", "2026-05-01", ["2026-09-14"]),
        ]
        for text, filed, want in cases:
            self.assertEqual([x["date"] for x in fd.dates_in(text, filed)], want, text)

    def test_what_is_not_a_calendar_entry(self):
        self.assertEqual(fd.dates_in("approval expected in the first half of 2027 (PDUFA)", "2026-11-03"), [])
        self.assertEqual(fd.dates_in("met its PDUFA date of January 5, 2026", "2026-03-01"), [])        # past
        self.assertEqual(fd.dates_in("a PDUFA date of January 5, 2029", "2026-03-01"), [])             # too far
        self.assertEqual(fd.dates_in("a PDUFA date of February 30, 2027", "2026-03-01"), [])           # no such day
        self.assertEqual(fd.dates_in("on March 3, 2027 the company will host a PDUFA call", "2026-03-01"), [])
        one = fd.dates_in("PDUFA date of May 1, 2027 ... the May 1, 2027 PDUFA date", "2026-11-01")
        self.assertEqual([x["date"] for x in one], ["2027-05-01"])                                   # once

    def test_text_and_ticker(self):
        self.assertEqual(fd.text_of("<p>PDUFA&nbsp;date</p><script>x=1</script> <b>of</b>"), " PDUFA date of ")
        self.assertEqual(fd.ticker_of("Cogent Biosciences, Inc.  (COGT)  (CIK 0001622229)"), "COGT")
        self.assertEqual(fd.ticker_of("Bar Inc  (BAR, BAR-WT)  (CIK 0000000002)"), "BAR")
        self.assertIsNone(fd.ticker_of("Foo Corp  (CIK 0000000001)"))
        hit = {"id": "0001193125-26-449926:cogt-ex99_1.htm", "cik": "1622229"}
        self.assertEqual(fd.doc_url(hit),
                         "https://www.sec.gov/Archives/edgar/data/1622229/000119312526449926/cogt-ex99_1.htm")


def mention(cik, d, filed, mid, t="AAA"):
    return {"id": mid, "cik": cik, "t": t, "company": "A Co", "filed": filed, "date": d, "words": "w", "url": "u"}


class Events(unittest.TestCase):
    def test_one_event_a_company_and_a_date(self):
        ms = [mention("1", "2027-02-28", "2026-09-08", "a"), mention("1", "2027-02-28", "2026-11-16", "b"),
              mention("1", "2026-11-30", "2026-06-01", "c"), mention("2", "2027-02-28", "2026-10-01", "d", "BBB")]
        evs = fd.events(ms)
        self.assertEqual([(e["cik"], e["date"], e["first"], e["last"], e["n"]) for e in evs],
                         [("1", "2026-11-30", "2026-06-01", "2026-06-01", 1),
                          ("1", "2027-02-28", "2026-09-08", "2026-11-16", 2),
                          ("2", "2027-02-28", "2026-10-01", "2026-10-01", 1)])

    def test_the_calendar_keeps_what_is_ahead_named_and_still_repeated(self):
        evs = fd.events([mention("1", "2027-02-28", "2026-11-16", "a"),          # ahead, named recently
                         mention("2", "2026-12-15", "2026-11-30", "b", "BBB"),   # named today: not known until tomorrow
                         mention("3", "2026-12-20", "2026-03-01", "c", "CCC"),   # last named 274 days ago: stale
                         mention("4", "2026-11-20", "2026-10-01", "d", "DDD")])  # past
        self.assertEqual([e["t"] for e in fd.current(evs, "2026-11-30")], ["AAA"])
        self.assertEqual([e["t"] for e in fd.current(evs, "2026-12-01")], ["BBB", "AAA"])
        self.assertEqual(fd.current(evs, "2026-11-30", horizon=60), [])
        text = "\n".join(fd.calendar_lines(evs, "2026-12-01", 120))
        self.assertIn("2026-12-15 (in 14 days)  BBB", text)
        self.assertIn("not a call on one company", text)
        self.assertIn("no decision date", fd.show_lines(evs, "ZZZ")[0])
        self.assertIn("2027-02-28", "\n".join(fd.show_lines(evs, "aaa")))


class Setups(unittest.TestCase):
    def test_each_decision_gets_its_trading_size_and_its_group_record(self):
        import numpy as np
        from tests.test_fdatest import calendar
        cal = calendar("2025-06-02", 300)
        rng = np.random.default_rng(1)
        ex = rng.normal(0, 0.02, len(cal))
        ex[0] = np.nan
        dollar = np.full(len(cal), 2e6)
        dollar[-5:] = np.nan                                    # the latest sessions not yet in the bank
        evs = [{"cik": "1", "t": "AAA", "date": "2026-12-15", "first": "2026-10-01", "last": "2026-11-02", "n": 2,
                "company": "A Co"},
               {"cik": "2", "t": "BBB", "date": "2026-12-16", "first": "2026-10-01", "last": "2026-10-01", "n": 1,
                "company": "B Co"}]
        st = fd.setups(evs, {"AAA": (cal, ex, dollar)})
        self.assertEqual(st["AAA"]["group"], "thin (under $5M a day)")
        self.assertEqual(st["AAA"]["asof"], str(cal[-6]))
        self.assertAlmostEqual(st["AAA"]["sd2"], np.std(ex[len(cal) - 5 - 250:len(cal) - 5], ddof=1) * np.sqrt(2))
        tests = {"U3a": "PASS", "groups": {"thin (under $5M a day)": {"n": 41, "median": -0.0676, "rose": 0.27,
                                                                       "fell20": 0.27, "mean": -0.139}}}
        line = fd.setup_line(st["AAA"], tests)
        self.assertIn("trades $2.0M a day", line)
        self.assertIn("median -6.8%, 27% rose, 27% fell 20%+ (U3a PASS)", line)
        self.assertIn("no prices", fd.setup_line(st.get("BBB"), tests))
        text = "\n".join(fd.calendar_lines(evs, "2026-12-01", 30, st, tests))
        self.assertIn("2026-12-15 (in 14 days)  AAA", text)
        self.assertIn("no range is quoted", text)


class Forward(unittest.TestCase):
    def test_the_forward_record_counts_decisions_from_its_start(self):
        import numpy as np
        from tests.test_fdatest import calendar
        cal = calendar("2026-06-01", 200)
        ex = np.zeros(len(cal))
        ex[0] = np.nan
        i = int(np.searchsorted(cal, "2026-12-07"))
        ex[i] = np.log(0.8)
        evs = [{"cik": "1", "t": "AAA", "date": "2026-12-07", "first": "2026-10-01"},
               {"cik": "1", "t": "AAA", "date": "2026-11-20", "first": "2026-09-01"},     # before the record
               {"cik": "2", "t": "BBB", "date": "2026-12-07", "first": "2026-10-01"}]     # no prices
        rows = fd.forward(evs, {"AAA": (cal, ex, np.full(len(cal), 1e6))}, "2026-12-20")
        self.assertEqual([(r["t"], r["date"]) for r in rows], [("AAA", "2026-12-07")])
        self.assertAlmostEqual(rows[0]["move"], -0.2)
        self.assertEqual(rows[0]["group"], "thin (under $5M a day)")
        text = "\n".join(fd.score_lines(rows))
        self.assertIn("1 decisions closed", text)
        self.assertIn("thin (under $5M a day): 1", text)
        self.assertIn("says nothing yet", text)
        self.assertIn("No decision", fd.score_lines([])[0])


class Fake:
    def __init__(self, pages, docs):
        self.pages, self.docs, self.urls = pages, docs, []

    def __call__(self, url, user_agent=None, ttl=0):
        self.urls.append(url)
        if "efts.sec.gov" in url:
            frm = int(url.split("from=")[1])
            hits = self.pages.get((url.split("startdt=")[1][:10], frm), [])
            return type("R", (), {"body": json.dumps({"hits": {"hits": hits}}).encode()})()
        return type("R", (), {"body": self.docs[url].encode()})()


class Collect(unittest.TestCase):
    def test_reads_each_document_once_and_remembers_empty_ones(self):
        hit = {"_id": "0000000001-26-000001:a.htm",
               "_source": {"ciks": ["0000000007"], "display_names": ["A Co  (AAA)  (CIK 0000000007)"],
                           "file_date": "2026-03-02", "items": ["8.01"], "form": "8-K"}}
        empty = {"_id": "0000000001-26-000002:b.htm",
                 "_source": {"ciks": ["0000000008"], "display_names": ["B Co  (CIK 0000000008)"],
                             "file_date": "2026-03-03", "items": ["7.01"], "form": "8-K"}}
        docs = {"https://www.sec.gov/Archives/edgar/data/7/000000000126000001/a.htm":
                "<p>a PDUFA target action date of June 1, 2026</p>",
                "https://www.sec.gov/Archives/edgar/data/8/000000000126000002/b.htm": "<p>PDUFA in 2027</p>"}
        fake = Fake({("2026-01-01", 0): [hit, empty]}, docs)
        import os
        os.environ.setdefault("SEC_USER_AGENT", "test admin@example.com")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.jsonl"
            r1 = fd.collect(2026, 2026, fetch=fake, log=None, p=p)
            r2 = fd.collect(2026, 2026, fetch=fake, log=None, p=p)
            rows = fd.read_mentions(p)
        self.assertEqual((r1["documents"], r1["dates"], r2["documents"]), (2, 1, 0))
        self.assertEqual([(r["t"], r["date"]) for r in rows], [("AAA", "2026-06-01"), (None, None)])
        self.assertEqual(rows[0]["company"], "A Co")


if __name__ == "__main__":
    unittest.main()
