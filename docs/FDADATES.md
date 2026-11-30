# FDA decision dates: a stock, a day, and a lean

Asked for on 2026-11-30: "but how can we pin point to a stock or series of stocks and in which way?"

Most large moves come with no warning (73-79% of 20%+ days in 2011-2023 had nothing filed with the SEC that
session; `research/CATALYSTS-2026-11.md`). An FDA decision date is the exception: the company announces, weeks or
months ahead, the day the FDA is due to rule on its drug (the "PDUFA date"). So the stock and the day can be named
in advance. This layer reads those dates and tests which way such stocks have gone.

```
python -m brain fdadates read [--from 2026]   # search the SEC's full text for 8-Ks naming a PDUFA date (resumes)
python -m brain fdadates build                # one event a company and a date
python -m brain fdadates calendar [--days 90] # decisions due, the soonest first, with each stock's trading and group
python -m brain fdadates show TICKER          # a company's dates, with the words it used
python -m brain fdadates score                # the forward record: every decision from 2026-12-01 on
python -m brain fdatest declare|test          # U1a (declared and run 2026-11-30)
python -m brain fdatest2 fit|declare|test     # U2a, U3a (declared and run 2026-11-30)
```

## How the dates are read

SEC's full-text search finds every 8-K document since 2001 that says "PDUFA". From 2011 to 2026: 4,462 documents,
2,677 dates named, 1,045 events (a company and a date) of 350 companies. Fixed rules take a date only where the text
ties an explicit calendar date to the words: "a PDUFA target action date of February 28, 2027", "has a November 27,
2026 PDUFA date", "by the March 16, 2027 PDUFA goal date". A quarter ("the first half of 2027") is not a date. A date
counts only if it lies after the filing and within 550 days of it. An event is known from the session after the
first filing that names it (a filing's hour is not in the search).

Limits, each seen:
- **A moved date can be missed.** Vertex moved its Nov 30, 2026 date to Feb 28, 2027 in a press release on Nov 25
  that was never furnished on an 8-K, so the calendar still lists Nov 30. The calendar shows when each date was
  last named; a date not repeated in a recent filing may have moved.
- **Early decisions.** The FDA can rule before the date; the event is still measured on the date as announced.
- **Companies that are gone.** 258 of the 746 events of 2011-2023 belong to companies with no ticker today (bought,
  delisted or failed). In 2024-2026 only 3 of 235 do.

## What was tested

On decision dates of 2011-2023 (`research/fdadates/explore_train.py` and its log; events whose company has prices
in the bank), every return against SPY and set against the same stock's own windows of the same length in the same
year, away from its dates:

| Window | Events | Mean | Median | Rose | Less its own usual | t |
|---|---|---|---|---|---|---|
| the 20 sessions before | 300 | +2.17% | -0.60% | 48% | +1.17% | +0.8 |
| the 5 sessions before | 379 | -0.46% | -0.09% | 49% | -0.62% | -1.4 |
| **the decision: the close before the date to the close after** | 384 | **-3.66%** | -0.89% | 39% | **-3.73%** | **-4.8** |
| the 20 sessions after | 319 | -2.39% | -2.59% | 42% | -3.32% | -3.0 |

No run-up into the date. A fall across it, in both halves (2011-2017 -2.80%, 2018-2023 -4.05% against usual). The
20 sessions after looked strong event by event but weak by month, the way the test reads it (p 0.11 on 2011-2023,
0.23 on 2018-2023), so only the decision was declared.

**U1a, run once on 2026-11-30** (`research/RESULTS.md`), decision dates of 2024-01..2026-09:

| Test | 2024-01..2026-09 | p | BH q | Verdict |
|---|---|---|---|---|
| U1a stocks fall more than usual across an FDA decision date their company announced | 210 decisions of 93 stocks in 31 months; mean -2.88% against SPY, median -0.42%, 45% rose, against +0.16% usually; worse than usual in 25 of 31 months | 0.0002 | 0.001 | **PASS** |

The placebo (each date moved to a random session of the same year, away from its real dates) reached p < 0.05 in
9.5% of 200 draws, under the 10% limit.

## Each decision: how big, and which way (U2a, U3a)

Asked next: "and what about predicting the move and direction of these upcoming sec filings?" On 2011-2023 only
(`research/fdadates/explore_size_dir_train.py` and its log; 379 decisions with a year of prices before), two things
were known at the close before a decision:

- **How much it trades.** The median close x volume over the 60 sessions before. Stocks trading under $5M a day
  ("thin") fell most: mean -10.3%, median -5.5%, 28% rose, 22% fell 20%+. $5M-$50M ("middling"): mean -1.7%, median
  -0.5%, 45% rose. $50M+ ("deep"): mean -0.7%, median -0.4%, 41% rose.
- **Its usual move.** Its daily move against SPY over the year before, times the square root of 2 (its usual
  two-session move). A decision moved stocks several times that, leaning down: in those units the quantiles were
  5% -5.94, 16% -1.92, 50% -0.32, 84% +0.78, 95% +1.97 (`knowledge/fda_range.json`).

Not declared: supplemental applications fell less (mostly large companies), first decisions fell more (only in
2018-2023), a run-up into the date said nothing.

**Run once on 2026-11-30** (`brain/research/fdatest2.py`, `research/RESULTS.md`), decisions of 2024-01..2026-09:

| Test | 2024-01..2026-09 | p | BH q | Verdict |
|---|---|---|---|---|
| U2a the decision range (the usual move x those quantiles) beats the plain usual range and holds 68% and 90% | 210 decisions; better by pinball loss (17 of 31 months, p 0.006), but held 65.2% and **84.8%** (needed 86-94%); the plain usual range held 58.1% and 75.2% | 0.006 | 0.021 | **FAIL** |
| U3a thinly traded stocks fall more than the rest across their decision | 11 quarters, rank correlation +0.253 a quarter, positive in 8 of 11; thin (41): mean -13.91%, median -6.76%, 27% rose, 27% fell 20%+; middling (77): mean -0.48%, median +0.20%, 51% rose; deep (92): mean +0.02%, median -0.08%, 48% rose; placebo 9.0% | 0.014 | 0.051 | **PASS** |

So the way can be said for a group within the group: U1a's lean is in the thin stocks; the middling and deep ones
showed none. The size cannot be given as a tested range: decisions brought more large moves than 2011-2023 had, and
the declared range's 9-in-10 band held only 84.8%. The calendar gives each decision its stock's dollar volume, its
group and that group's 2024-2026 record, and its usual two-session move as a floor for the size, not a range.

## What it means, and what it does not

- **It is a lean in the average, not a call on a company.** The median decision moved only -0.42% and 45% of stocks
  rose. The mean is carried by the falls: 8% of decisions fell 20% or more against SPY, 5% rose 20% or more. Even
  among the thin stocks (U3a) 27% rose: about three in four fell, never all.
- **Which way the FDA rules is not in it.** The calendar names the stock and the day; the test says how the group has
  moved across such days. Approvals are often "sold on the news"; rejections fall hard.
- **Acting on it is costly.** Selling short a small drug company costs a borrow fee and some cannot be borrowed;
  a short loses without limit on a 20%+ rise, which came in 1 decision in 20. Options before a decision are priced
  for a large move. The test is on the stock's price, before any cost.
- **The forward record** (`fdadates score`) measures every decision from 2026-12-01 on the same way; under 30
  decisions it says nothing.
- A decision is one of the places the moonshot list (`docs/MOONSHOTS.md`) cannot see coming in its direction; the
  calendar says when, and U1a says which way the group has leaned.
