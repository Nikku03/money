"""What a company sells in its own filed figures (brain/products.py): the data file, the labels, the split, the card."""
from __future__ import annotations

import json
import os
import unittest

from brain import products as pr
from tests.util import TempHome

NS = ('xmlns="http://www.xbrl.org/2003/instance" xmlns:xbrldi="http://xbrl.org/2006/xbrldi" '
      'xmlns:us-gaap="http://fasb.org/us-gaap/2025" xmlns:dei="http://xbrl.sec.gov/dei/2025" '
      'xmlns:srt="http://fasb.org/srt/2025" xmlns:acme="http://acme.test/2025"')


def ctx(cid, start, end, *dims):
    seg = "".join(f'<xbrldi:explicitMember dimension="{a}">{m}</xbrldi:explicitMember>' for a, m in dims)
    seg = f"<segment>{seg}</segment>" if dims else ""
    return (f'<context id="{cid}"><entity><identifier scheme="x">1</identifier>{seg}</entity>'
            f"<period><startDate>{start}</startDate><endDate>{end}</endDate></period></context>")


def fact(concept, cid, value):
    return f'<us-gaap:{concept} contextRef="{cid}" unitRef="usd" decimals="-3">{value}</us-gaap:{concept}>'


P, S, G, C = "srt:ProductOrServiceAxis", "us-gaap:StatementBusinessSegmentsAxis", "srt:StatementGeographicalAxis", \
    "srt:MajorCustomersAxis"
NOW, THEN = ("2025-01-01", "2025-12-31"), ("2024-01-01", "2024-12-31")
ANNUAL = f"""<xbrl {NS}>
<dei:DocumentPeriodEndDate contextRef="t">2025-12-31</dei:DocumentPeriodEndDate>
{ctx("t", *NOW)}{ctx("t0", *THEN)}{ctx("q4", "2025-10-01", "2025-12-31")}
{ctx("p1", *NOW, (P, "acme:WidgetMember"))}{ctx("p1o", *THEN, (P, "acme:WidgetMember"))}
{ctx("p2", *NOW, (P, "us-gaap:ServiceMember"))}{ctx("p2o", *THEN, (P, "us-gaap:ServiceMember"))}
{ctx("s1", *NOW, (S, "acme:HomeMember"), ("srt:ConsolidationItemsAxis", "us-gaap:OperatingSegmentsMember"))}
{ctx("s2", *NOW, (S, "acme:WorkMember"))}{ctx("s1o", *THEN, (S, "acme:HomeMember"))}
{ctx("x", *NOW, (S, "acme:HomeMember"), (P, "acme:WidgetMember"))}
{ctx("g1", *NOW, (G, "country:US"))}
{ctx("c1", *NOW, (C, "acme:CustomerAMember"), ("us-gaap:ConcentrationRiskByBenchmarkAxis", "us-gaap:SalesRevenueNetMember"),
     ("us-gaap:ConcentrationRiskByTypeAxis", "us-gaap:CustomerConcentrationRiskMember"))}
{ctx("c2", *NOW, (C, "acme:CustomerBMember"), ("us-gaap:ConcentrationRiskByBenchmarkAxis", "us-gaap:AccountsReceivableMember"))}
{fact("Revenues", "t", 1000)}{fact("Revenues", "t0", 800)}{fact("Revenues", "q4", 300)}
{fact("RevenueFromContractWithCustomerExcludingAssessedTax", "t", 990)}
{fact("Revenues", "p1", 700)}{fact("Revenues", "p1o", 500)}{fact("Revenues", "p2", 300)}{fact("Revenues", "p2o", 300)}
{fact("Revenues", "s1", 600)}{fact("Revenues", "s2", 550)}{fact("Revenues", "s1o", 450)}{fact("Revenues", "x", 123)}
{fact("OperatingIncomeLoss", "s1", 90)}{fact("OperatingIncomeLoss", "s2", -20)}{fact("OperatingIncomeLoss", "t", 70)}
{fact("Revenues", "g1", 400)}
{fact("ConcentrationRiskPercentage", "c1", 0.31)}{fact("ConcentrationRiskPercentage", "c2", 0.5)}
</xbrl>"""
LABELS = """<linkbase xmlns="http://www.xbrl.org/2003/linkbase" xmlns:xlink="http://www.w3.org/1999/xlink"><labelLink>
<loc xlink:href="acme.xsd#acme_WidgetMember" xlink:label="loc_w"/>
<label xlink:label="lab_w" xlink:role="http://www.xbrl.org/2003/role/label">Widgets and gadgets [Member]</label>
<label xlink:label="lab_w" xlink:role="http://www.xbrl.org/2003/role/terseLabel">Widgets</label>
<labelArc xlink:from="loc_w" xlink:to="lab_w"/>
<loc xlink:href="http://fasb.org/us-gaap-2025.xsd#us-gaap_ServiceMember" xlink:label="loc_s"/>
<label xlink:label="lab_s" xlink:role="http://www.xbrl.org/2003/role/label">Service [Member]</label>
<labelArc xlink:from="loc_s" xlink:to="lab_s"/>
</labelLink></linkbase>"""


class Parsing(unittest.TestCase):
    def test_labels_and_plain_names(self):
        labels = pr.parse_labels(LABELS)
        self.assertEqual(labels, {"WidgetMember": "Widgets", "ServiceMember": "Service"})
        self.assertEqual(pr.plain("WidgetMember", labels), "Widgets")
        self.assertEqual(pr.plain("HighPerformanceComputingMember", {}), "High Performance Computing")
        self.assertEqual(pr.plain("US", {}), "US")

    def test_the_years_split_with_the_year_before(self):
        s = pr.split(pr.parse_instance(ANNUAL), pr.parse_labels(LABELS), pr.YEAR_DAYS)
        self.assertEqual((s["end"], s["start"], s["revenue"], s["revenue_then"]), ("2025-12-31", "2025-01-01", 1000, 800))
        by = {sp["axis"]: sp for sp in s["splits"]}
        self.assertEqual(sorted(by), ["ProductOrServiceAxis", "StatementBusinessSegmentsAxis"])   # one region: no split
        prod = by["ProductOrServiceAxis"]["items"]
        self.assertEqual([(i["name"], i["revenue"], i["then"]) for i in prod], [("Widgets", 700, 500), ("Service", 300, 300)])
        self.assertAlmostEqual(by["ProductOrServiceAxis"]["covered"], 1.0)
        seg = by["StatementBusinessSegmentsAxis"]["items"]            # the tag "a segment's own figure" is ignored;
        self.assertEqual([(i["name"], i["revenue"], i["then"], i["profit"]) for i in seg],     # a product within a
                         [("Home", 600, 450, 90), ("Work", 550, None, -20)])                   # segment is left out
        self.assertAlmostEqual(by["StatementBusinessSegmentsAxis"]["covered"], 1.15)
        self.assertEqual(s["customers"], [{"name": "Customer A", "share": 0.31, "then": None}])   # of revenue only

    def test_a_quarter_is_read_as_a_quarter(self):
        q = ANNUAL.replace('contextRef="t">2025-12-31', 'contextRef="q4">2025-12-31')
        s = pr.split(pr.parse_instance(q), {}, pr.QUARTER_DAYS)
        self.assertEqual((s["revenue"], s["revenue_then"], s["splits"]), (300, None, []))
        self.assertIsNone(pr.split({"contexts": {}, "facts": [], "period_end": None}, {}, pr.YEAR_DAYS))


class Fake:
    def __init__(self):
        self.urls = []

    def __call__(self, url, user_agent=None, ttl=0):
        self.urls.append(url)
        if "submissions" in url:
            body = {"filings": {"recent": {"form": ["8-K", "10-Q", "10-K", "10-Q"],
                                           "filingDate": ["2026-05-02", "2026-05-01", "2026-02-10", "2025-11-01"],
                                           "reportDate": ["", "2026-03-31", "2025-12-31", "2025-09-30"],
                                           "accessionNumber": ["0-26-9", "0-26-2", "0-26-1", "0-25-7"]}}}
        elif url.endswith("index.json"):
            body = {"directory": {"item": [{"name": n} for n in ("acme_htm.xml", "acme_lab.xml", "acme_cal.xml",
                                                                 "FilingSummary.xml", "acme.htm")]}}
        elif url.endswith("_lab.xml"):
            return type("R", (), {"body": LABELS.encode()})()
        else:
            return type("R", (), {"body": ANNUAL.encode()})()
        return type("R", (), {"body": json.dumps(body).encode()})()


class Reading(TempHome):
    def test_reads_the_annual_and_the_later_quarter_and_keeps_them(self):
        from unittest import mock
        os.environ.setdefault("SEC_USER_AGENT", "test admin@example.com")
        fake = Fake()
        with mock.patch("brain.sources.sec.cik_for", return_value=42):
            data = pr.load("acme", fetch=fake)
            n = len(fake.urls)
            again = pr.load("ACME", fetch=fake)
        self.assertEqual([(r["form"], r["accession"]) for r in data["reports"]], [("10-K", "0-26-1"), ("10-Q", "0-26-2")])
        self.assertEqual(data["reports"][0]["url"], "https://www.sec.gov/Archives/edgar/data/42/0261/acme_htm.xml")
        self.assertEqual(again["reports"][0]["revenue"], 1000)
        self.assertEqual(len(fake.urls), n + 1)                       # only the list of filings was asked again
        text = "\n".join(pr.lines(data))
        self.assertIn("The year to 2025-12-31 (10-K filed 2026-02-10): revenue $1,000 (a year earlier $800, +25%)", text)
        self.assertIn("by product or service", text)
        self.assertIn("Widgets", text)
        self.assertIn("+40%", text)
        self.assertIn("the parts count sales to each other", text)
        self.assertIn("operating profit $90", text)
        self.assertIn("Customer A 31%", text)
        self.assertIn("The quarter to 2025-12-31 (10-Q filed 2026-05-01): revenue $300", text)
        self.assertIn("splits its revenue no further", text)
        self.assertIn("what it sells, by product or service, the year to 2025-12-31 (10-K): Widgets $700 70% (+40%)",
                      pr.brief(data)[0])


if __name__ == "__main__":
    unittest.main()
