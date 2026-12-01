"""The detective (brain/detective.py): reading, grading, the quote rule, standings, proportion, connections."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from brain import detective as dt

SRC = {"record": ["clinicaltrials.gov", "tceq.texas.gov"], "wire": ["globenewswire.com"]}
CIK = {"HUT": 1964789, "BE": 1664703}


def cik_for(t):
    return CIK[t]


def page(text, kind="html"):
    return lambda url: {"text": text, "at": "2026-12-01T18:00:00Z", "kind": kind}


class Reading(unittest.TestCase):
    def test_text_is_made_comparable(self):
        self.assertEqual(dt.norm("Hut&nbsp;8 Signs “18-Year”, $ 7.2 Billion  Lease — now"),
                         'hut 8 signs "18-year", $7.2 billion lease - now')
        self.assertEqual(dt.html_text("<p>a <b>b</b></p><script>x=1</script><!-- no --> c"), "a b c")

    def test_a_quote_must_be_in_the_page(self):
        text = "Hut 8 Signs 18-Year, $7.2 Billion Lease with a Developer of Frontier AI Models and Launches"
        self.assertIsNone(dt.quote_problem("hut 8 signs 18-year,  $7.2 billion lease", text))
        self.assertIn("under 20", dt.quote_problem("7.2 Billion", text))
        why = dt.quote_problem("Hut 8 Signs 18-Year, $9.9 Billion Lease with Microsoft", text)
        self.assertIn("does not say that", why)
        self.assertIn("first 4 words", why)
        self.assertIn("not in what the reader read", dt.quote_problem("an entirely different sentence here", text))

    def test_find_shows_the_passage(self):
        hits = dt.find("aaa The  PDUFA goal date is March 16, 2027. bbb", "pdufa goal date", width=10)
        self.assertEqual(len(hits), 1)
        self.assertIn("PDUFA goal date", hits[0])
        self.assertEqual(dt.find("nothing here", "pdufa"), [])


class Grading(unittest.TestCase):
    def test_a_page_is_graded_by_where_it_is(self):
        ciks = {1964789: "HUT"}
        g = lambda u, **k: dt.grade(u, ciks, sources=SRC, **k)[0]   # noqa: E731
        self.assertEqual(g("https://www.sec.gov/Archives/edgar/data/1964789/000110465926133026/ex99-1.htm"), "own")
        self.assertEqual(g("https://www.sec.gov/Archives/edgar/data/0001664703/0001/x.htm"), "record")  # not a party
        self.assertEqual(g("https://www.sec.gov/litigation/litreleases/lr-1.htm"), "record")
        self.assertEqual(g("https://www.tceq.texas.gov/permits/1234.pdf"), "record")
        self.assertEqual(g("https://www.accessdata.fda.gov/drugsatfda_docs/label/x.pdf"), "record")
        self.assertEqual(g("https://clinicaltrials.gov/study/NCT00000000"), "record")
        self.assertEqual(g("https://www.globenewswire.com/news-release/2026/12/01/x.html"), "own")
        self.assertEqual(g("https://investors.hut8.com/news/x", sites=["investors.hut8.com"]), "own")
        self.assertEqual(g("https://investors.hut8.com/news/x"), "press")       # not declared: unknown
        self.assertEqual(g("https://finance.yahoo.com/news/x.html"), "press")
        self.assertEqual(g("https://www.fool.com/investing/x/"), "press")
        self.assertEqual(g("https://notgov.example.com/a.gov/x"), "press")


class Cases(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.p = Path(self._tmp.name) / "cases.jsonl"

    def tearDown(self):
        self._tmp.cleanup()

    def open(self, **kw):
        return dt.open_case("Hut 8 signed an 18-year, $7.2 billion lease with an AI developer",
                            ["Hut 8 signed an 18-year lease worth $7.2 billion", "the tenant develops frontier AI models"],
                            ["hut"], said_by=["https://finance.yahoo.com/x.html"], p=self.p, cik_for=cik_for, **kw)

    def test_opening_needs_a_claim_parts_and_a_party(self):
        with self.assertRaises(dt.Refused):
            dt.open_case("short", ["a part"], ["HUT"], p=self.p, cik_for=cik_for)
        with self.assertRaises(dt.Refused):
            dt.open_case("a long enough claim sentence", [], ["HUT"], p=self.p, cik_for=cik_for)
        with self.assertRaises(dt.Refused):
            dt.open_case("a long enough claim sentence", ["a part"], [], p=self.p, cik_for=cik_for)
        with self.assertRaises(dt.Refused):
            dt.open_case("a long enough claim sentence", ["a part"], ["HUT"], said_by=["Bloomberg"], p=self.p,
                         cik_for=cik_for)
        with self.assertRaises(dt.Refused):
            dt.open_case("a long enough claim sentence", ["a part"], ["HUT"], years=3, p=self.p, cik_for=cik_for)
        c = self.open(amount=7.2e9, years=18)
        self.assertEqual((c["parties"], c["ciks"], c["said_by"][0]["grade"]), (["HUT"], {"1964789": "HUT"}, "press"))

    def test_a_case_stands_where_its_weakest_part_stands(self):
        c = self.open()
        case = dt.find_case(dt.read(self.p), c["id"][:4])
        self.assertEqual(dt.standing(case), {"parts": ["unverified", "unverified"], "case": "unverified",
                                             "words": "NOT VERIFIED: nothing read states it"})
        own = "https://www.sec.gov/Archives/edgar/data/1964789/0001/ex99-1.htm"
        text = "Hut 8 Signs 18-Year, $7.2 Billion Lease with a Developer of Frontier AI Models"
        with self.assertRaises(dt.Refused):                                    # the page does not say it
            dt.add_check(c["id"], 1, own, "Hut 8 signs a 25-year, $9 billion lease", "confirms", reader=page(text),
                         p=self.p)
        with self.assertRaises(dt.Refused):                                    # a page that cannot be read
            def unread(url):
                raise dt.Unread("robots.txt disallows it")
            dt.add_check(c["id"], 1, own, "Hut 8 Signs 18-Year, $7.2 Billion Lease", "confirms", reader=unread, p=self.p)
        with self.assertRaises(dt.Refused):
            dt.add_check(c["id"], 3, own, "Hut 8 Signs 18-Year, $7.2 Billion Lease", "confirms", reader=page(text),
                         p=self.p)
        dt.add_check(c["id"], 1, "https://www.fool.com/x/", "Hut 8 Signs 18-Year, $7.2 Billion Lease", "confirms",
                     reader=page(text), p=self.p)
        st = dt.standing(dt.find_case(dt.read(self.p), c["id"]))
        self.assertEqual(st["parts"], ["press only", "unverified"])
        self.assertEqual(st["words"], "NOT VERIFIED: 1 of 2 parts in the press only, 1 with no source")
        r = dt.add_check(c["id"], 1, own, "Hut 8 Signs 18-Year, $7.2 Billion Lease", "confirms", reader=page(text),
                         p=self.p)
        self.assertEqual((r["grade"], r["kind"], len(r["page_sha"])), ("own", "html", 16))
        self.assertEqual(dt.standing(dt.find_case(dt.read(self.p), c["id"]))["words"],
                         "PARTLY VERIFIED: 1 of 2 parts on a record or first-hand; the rest unverified")
        dt.add_check(c["id"], 2, own, "a Developer of Frontier AI Models", "confirms", reader=page(text), p=self.p)
        case = dt.find_case(dt.read(self.p), c["id"])
        self.assertEqual(dt.standing(case), {"parts": ["first-hand", "first-hand"], "case": "first-hand",
                                             "words": "FIRST-HAND"})
        dt.add_check(c["id"], 2, "https://www.tceq.texas.gov/p.pdf", "the applicant is a developer of AI models",
                     "confirms", reader=page("... the applicant is a developer of AI models ...", "pdf"), p=self.p)
        case = dt.find_case(dt.read(self.p), c["id"])
        self.assertEqual(dt.standing(case)["parts"], ["first-hand", "on record"])
        self.assertEqual(dt.standing(case)["words"], "FIRST-HAND")
        dt.add_check(c["id"], 1, "https://www.sec.gov/Archives/edgar/data/999/1/x.htm", "the lease was terminated",
                     "contradicts", reader=page("on that date the lease was terminated by the tenant"), p=self.p)
        case = dt.find_case(dt.read(self.p), c["id"])
        self.assertEqual(dt.standing(case)["case"], "contradicted")
        text = "\n".join(dt.case_lines(case))
        self.assertIn("Standing: CONTRADICTED", text)
        self.assertIn("1. [contradicted]", text)
        self.assertIn('"Hut 8 Signs 18-Year, $7.2 Billion Lease"', text)

    def test_press_alone_never_contradicts_and_leads_are_kept(self):
        c = self.open()
        dt.add_check(c["id"], 1, "https://www.fool.com/x/", "the deal has not been signed yet", "contradicts",
                     reader=page("sources say the deal has not been signed yet"), p=self.p)
        case = dt.find_case(dt.read(self.p), c["id"])
        self.assertEqual(dt.standing(case)["parts"][0], "unverified")
        with self.assertRaises(dt.Refused):
            dt.add_lead(c["id"], 2, "here", p=self.p)
        dt.add_lead(c["id"], 2, "the tenant's own announcement, or the lease filed as an exhibit", "searched EDGAR",
                    p=self.p)
        text = "\n".join(dt.case_lines(dt.find_case(dt.read(self.p), c["id"])))
        self.assertIn("lead: the tenant's own announcement", text)
        self.assertIn("no record read and no lead written", text)             # part 1 has neither
        self.assertIn("1 case, the weakest first", "\n".join(dt.list_lines(dt.read(self.p), only_open=True)))

    def test_a_sum_is_set_against_the_companys_own_accounts(self):
        c = self.open(amount=7.2e9, years=18)
        case = dt.find_case(dt.read(self.p), c["id"])
        nums = {"HUT": {"revenue_4q": 160e6, "revenue_4q_to": "2026-09-30", "market_value": 6.0e9}}
        line = dt.proportion(case, nums)[0]
        self.assertIn("$7.20 billion over 18 years is $400.0 million a year", line)
        self.assertIn("2.5 times its revenue of the last four quarters ($160.0 million to 2026-09-30)", line)
        self.assertIn("the whole sum is 1.2 times its market value", line)
        self.assertIn("no accounts in the bank", dt.proportion(case, {})[0])
        self.assertEqual(dt.proportion({**case, "amount": None}, nums), [])

    def test_cases_are_tied_by_their_parties(self):
        a = dt.open_case("SpaceX plans 4.3 gigawatts of Bloom fuel cells in Texas", ["a permit was filed"],
                         ["BE", "SPCX"], p=self.p, cik_for=cik_for)
        self.open()
        dt.open_case("Bloom Energy raised its revenue outlook for the year", ["it raised the outlook"], ["BE"],
                     p=self.p, cik_for=cik_for)
        recs = dt.read(self.p)
        text = "\n".join(dt.connect_lines(recs))
        self.assertIn("BE ~ SPCX  [unverified]", text)
        self.assertIn("3 cases name 3 companies; 1 of them tie companies together", text)
        self.assertIn("Named in more than one case: BE (2)", text)
        mine = "\n".join(dt.connect_lines(recs, "be"))
        self.assertIn("BE: 2 cases name it", mine)
        self.assertIn(f"{a['id']} [unverified]", mine)
        self.assertIn("ties it to SPCX", mine)
        self.assertIn("no case names it", dt.connect_lines(recs, "ZZZ")[0])


if __name__ == "__main__":
    unittest.main()
