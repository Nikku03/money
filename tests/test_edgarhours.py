"""When the SEC takes filings (brain/edgarhours.py): its closed days against the days its daily index lists nothing for,
and what the checks say of a missing filing. Nothing touches the network."""
import unittest
from datetime import date, timedelta
from unittest import mock

from brain import attention, edgarhours, scanwatch

# weekdays from 2019-01-01 to 2026-12-25 with no file in https://www.sec.gov/Archives/edgar/daily-index/, read 2026-12-27
NO_INDEX = {
    2019: "01-01 01-21 02-18 05-27 07-04 09-02 10-14 11-11 11-28 12-24 12-25",
    2020: "01-01 01-20 02-17 05-25 07-03 09-07 10-12 11-11 11-26 12-24 12-25",
    2021: "01-01 01-18 02-15 05-31 07-05 09-06 10-11 11-11 11-25 12-24 12-31",
    2022: "01-17 02-21 05-30 06-20 07-04 09-05 10-10 11-11 11-24 12-26",
    2023: "01-02 01-16 02-20 05-29 06-19 07-04 09-04 10-09 11-10 11-23 12-25",
    2024: "01-01 01-15 02-19 05-27 06-19 07-04 09-02 10-14 11-11 11-28 12-24 12-25",
    2025: "01-01 01-09 01-20 02-17 05-26 06-19 07-04 09-01 10-13 11-11 11-27 12-24 12-25 12-26",
    2026: "01-01 01-19 02-16 05-25 06-19 07-03 09-07 10-12 11-11 11-26 12-24 12-25",
}
# titles on https://www.sec.gov/submit-filings/edgar-news-announcements, read 2026-12-27
TITLES = [
    ("2026-12-15", "EDGAR Will Be Closed Dec. 24, 2026 and Dec. 25, 2026"),
    ("2025-12-22", "EDGAR Will Be Closed December 24, 2025 Through December 26, 2025"),
    ("2025-12-11", "EDGAR Beta Will Remain Open"),
    ("2025-06-26", "EDGAR Next Beta (Test) Environment Updated"),
    ("2025-02-26", "EDGAR Next API Development Support Webinar—March 4, 2025"),
    ("2025-01-02", "EDGAR Will Be Closed Thursday, January 9, 2025"),
    ("2024-12-20", "EDGAR Will Be Closed Tuesday, December 24, 2024 and Wednesday, December 25, 2024"),
    ("2024-01-31", "SEC Staff to Host Call for EDGAR Filing Fee Beta Participants to Provide Feedback"),
    ("2023-12-15", "EDGAR Filing Fee Beta Concludes December 22, 2023"),
    ("2023-10-02", "Filing Fee Beta Opening Delay"),
    ("2023-08-31", "Filers Encouraged to Participate in EDGAR Filing Fee Beta"),
    ("2023-06-16", "SEC to Offer EDGAR BETA Testing for Filing Fee Modernization Rule"),
    ("2022-12-14", "EDGAR Will Be Closed Monday, December 26, 2022 and Monday, January 2, 2023"),
    ("2022-03-18", "EDGAR Beta Available--Filing Agent/Filing Software Vendor Adjustment for Upcoming EDGAR Change"),
    ("2022-02-11", "EDGAR Beta Access for EDGAR Next to be Temporarily Paused March 1"),
    ("2021-12-16", "EDGAR Will Be Closed Friday, December 24, 2021 and Friday, December 31, 2021"),
    ("2021-10-12", "EDGAR BETA Open To Filers"),
    ("2021-06-17", "EDGAR Will Be Closed Friday, June 18, 2021"),
    ("2020-12-15", "EDGAR Will Be Closed Thursday, December 24, 2020 and Friday, December 25, 2020"),
    ("2020-07-01", "Temporary Final Rule 10(c) Expires Today; Filers May Continue to Submit Electronic and Remote Online Notarization in Support of Form ID"),
    ("2019-12-18", "EDGAR Will Be Closed Tuesday, December 24, 2019, and Wednesday, December 25, 2019"),
    ("2018-12-20", "December 24, 2018 A Federal Holiday for EDGAR Filing Purposes"),
    ("2018-12-04", "EDGAR To Be Closed Wednesday, December 5, 2018"),
    ("2016-12-08", "Enhanced Everything EDGAR Webpage and Updated Filer Support Contacts"),
    ("2016-04-04", "Communicating Important Announcements by EDGAR Filer Support Teams"),
    ("2015-12-24", "EDGAR Closing Early on December 24, 2015"),
]


def page(titles) -> str:
    """The notices page's own markup, one table row per title."""
    return "<tbody>" + "".join(
        f'''<tr><td headers="view-field-publish-date"  class="views-field">    <time datetime="{at}T17:39:40Z" class="datetime">x</time>
            </td>
            <td headers="view-field-display-title" class="views-field">    <a href="/newsroom/n{k}" hreflang="en">{t}</a></td></tr>'''
        for k, (at, t) in enumerate(titles)) + "</tbody>"


def got():
    return edgarhours.parse_notices(page(TITLES))


class ClosedDays(unittest.TestCase):
    def test_the_rule_and_the_notices_name_every_day_without_an_index(self):
        named, unread = got()
        self.assertEqual(unread, [])
        empty = {date.fromisoformat(f"{y}-{x}") for y, days in NO_INDEX.items() for x in days.split()}
        self.assertEqual(len(empty), 92)
        d, closed = date(2019, 1, 1), set()
        while d <= date(2026, 12, 25):
            if d.weekday() < 5 and not edgarhours._is_open(d, named):
                closed.add(d)
            d += timedelta(days=1)
        self.assertEqual(empty - closed, set())                          # no closed day is missed
        self.assertEqual(closed - empty, {date(2021, 6, 18)})            # announced closed; a small index exists
        ruled = {d for d in empty if d in edgarhours.holidays(d.year)}
        self.assertEqual(len(ruled), 85)
        self.assertIn(date(2026, 12, 24), empty - ruled)                 # only a notice says so

    def test_dates_in_a_title(self):
        f = edgarhours.title_days
        self.assertEqual(f("EDGAR Will Be Closed December 24, 2025 Through December 26, 2025"),
                         [date(2025, 12, 24), date(2025, 12, 25), date(2025, 12, 26)])
        self.assertEqual(f("EDGAR Will Be Closed Dec. 24, 2026 and Dec. 25, 2026"), [date(2026, 12, 24), date(2026, 12, 25)])
        self.assertEqual(f("EDGAR Will Be Closed December 31 and January 1, 2027"), [date(2026, 12, 31), date(2027, 1, 1)])
        for unclear in ("EDGAR Will Be Closed December 24 and 25, 2026", "EDGAR Will Be Closed December 24, 2026 and 25",
                        "EDGAR Will Be Closed Tomorrow", "EDGAR Will Be Closed February 30, 2027"):
            self.assertEqual(f(unclear), [], unclear)

    def test_a_support_desk_or_an_open_system_is_not_a_closure(self):
        days, unread = edgarhours.parse_notices(page([
            ("2025-12-11", "EDGAR Beta Will Remain Open"), ("2026-01-02", "EDGAR Filer Support Will Be Closed January 9, 2026")]))
        self.assertEqual((days, unread), ({}, []))


class Window(unittest.TestCase):
    def test_nothing_could_be_filed(self):
        st = edgarhours.status("2026-12-24", "2026-12-26T03:45:00Z", got)
        self.assertEqual([c["date"] for c in st["closed"]], ["2026-12-24", "2026-12-25"])
        self.assertEqual((st["possible"], st["reopens"]), (False, "2026-12-28"))
        self.assertIn("url", st["closed"][0])                            # the notice; Christmas needs none
        self.assertNotIn("url", st["closed"][1])
        s = edgarhours.sentence(st)
        self.assertIn("The SEC was closed on Thursday, December 24 (SEC notice) and Friday, December 25 (Christmas Day)", s)
        self.assertIn("Filings reopen on Monday, December 28, at 6 a.m.", s)
        self.assertEqual(edgarhours.nothing(st), "no filing was possible since the close (SEC closed)")

    def test_the_morning_it_reopens(self):
        before = edgarhours.status("2026-12-24", "2026-12-28T10:59:00Z", got)    # 5:59 a.m. New York
        after = edgarhours.status("2026-12-24", "2026-12-28T13:07:00Z", got)
        self.assertEqual((before["possible"], after["possible"]), (False, True))
        self.assertIn("Filings reopen on", edgarhours.sentence(before))
        self.assertIn("Filings reopened on Monday, December 28", edgarhours.sentence(after))
        self.assertEqual(edgarhours.nothing(after), "no filing since the close, but the SEC was closed on Dec 24 and Dec 25")

    def test_a_day_stocks_trade_and_the_sec_does_not(self):
        st = edgarhours.status("2026-11-10", "2026-11-11T17:13:00Z", got)         # Veterans Day, midday
        self.assertTrue(st["possible"])                                          # Tuesday evening was open
        self.assertIn("Wednesday, November 11 (Veterans Day)", edgarhours.sentence(st))

    def test_an_ordinary_day_or_weekend_says_nothing(self):
        for asof, at in (("2026-12-22", "2026-12-23T17:13:00Z"), ("2026-12-18", "2026-12-21T13:07:00Z")):
            st = edgarhours.status(asof, at, got)
            self.assertIsNone(edgarhours.sentence(st))
            self.assertEqual(edgarhours.nothing(st), "no filing since the close")
        self.assertIsNone(edgarhours.sentence(None))                             # a check from before this existed
        self.assertEqual(edgarhours.nothing(None), "no filing since the close")

    def test_notices_that_cannot_be_read_are_said_not_hidden(self):
        st = edgarhours.status("2026-12-23", "2026-12-24T17:34:00Z", lambda: None)
        self.assertEqual(st["closed"], [])                                       # the holiday rule cannot know the 24th
        self.assertIn("could not be read", edgarhours.sentence(st))
        odd = edgarhours.parse_notices(page([("2026-12-15", "EDGAR Will Be Closed December 24 and 25, 2026")]))
        self.assertIn("EDGAR Will Be Closed December 24 and 25, 2026",
                      edgarhours.sentence(edgarhours.status("2026-12-23", "2026-12-24T17:34:00Z", lambda: odd)))
        with mock.patch("brain.config.sec_user_agent", return_value="t t@example.com"):
            for body in (OSError("down"), b"<html>a page without the table</html>"):
                fetch = mock.Mock(side_effect=body) if isinstance(body, Exception) else mock.Mock(return_value=mock.Mock(body=body))
                with mock.patch("brain.net.fetch", fetch):
                    self.assertIsNone(edgarhours.notices())


class WhatTheChecksSay(unittest.TestCase):
    def test_a_flagged_stock(self):
        st = edgarhours.status("2026-12-24", "2026-12-26T03:45:00Z", got)
        self.assertEqual(scanwatch.filing_note([], st), "no filing was possible since the close (SEC closed)")
        self.assertEqual(scanwatch.filing_note(["8-K 8.01 at x", "8-K at y"], st), "8-K 8.01 at x; 8-K at y")
        self.assertEqual(scanwatch.filing_note(None, None), "its SEC filings could not be read")

    def test_an_unreadable_filing_list_is_not_an_empty_one(self):
        with mock.patch("brain.sources.sec.filings_for", side_effect=OSError("down")):
            self.assertIsNone(scanwatch.filings_since("AAA", "2026-12-23"))
        with mock.patch("brain.sources.sec.filings_for", return_value=([], [])):
            self.assertEqual(scanwatch.filings_since("AAA", "2026-12-23"), [])

    def test_the_attention_list_carries_the_warning(self):
        f = {"check": "c", "asof": "2026-12-24", "candidates": 0, "focus": [], "rest": []}
        self.assertFalse(any("SEC was closed" in x for x in attention.render(f)))
        st = edgarhours.status("2026-12-24", "2026-12-26T03:45:00Z", got)
        self.assertTrue(any("SEC was closed" in x for x in attention.render({**f, "sec": st})))


if __name__ == "__main__":
    unittest.main()
