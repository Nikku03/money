# The $100 challenge: one month replayed blind

Asked for on 2026-12-06: "imagine you are living in 5 november 2026. its 9 am today. and i have just given you 100
dollars and told you to trade. target by end of month is 1000 dollars ... always live in present according to the
timeline provided and no cheating or peeking in future ... you have 30 days."

    python -m brain challenge study     # every candidate rule on months that ended by 2026-11-04
    python -m brain challenge run       # 2026-11-05 to 2026-12-04 with the declared rule, once
    python -m brain challenge show      # the saved run, day by day

## Why it is mechanical

The agent that ran this had already worked through November 2026: it knew which stocks crashed and when. It cannot
un-know that, so it made no judgment calls for those days. Instead:

1. **A clock in the code.** Each morning's choice reads one row: the scan as it stood at the previous close (the W1
   and S1 models, fitted on 2011-2023, on prices up to that close). Orders fill at that session's open; the book is
   marked at each close. A unit test changes every later price and checks that no earlier trade changes.
2. **The rule was chosen on earlier months only.** Sixteen candidates, all built from the scan's own two lists (the
   likeliest 20%+ days by S1; the widest ranges by W1), holding one to five names. Each was run over every
   21-session window from 2024-01-02 that ended by 2026-11-04, and the count of windows in which $100 became $1,000
   picked the rule. This is what a trader could have done at 9 am on November 5.
3. **Declared, committed, run once.** The engine was committed with no rule; the rule was committed with the
   study; only then did the run read prices after 2026-11-04.

## The rules of the replay

- $100, stocks only, bought with all the money, no borrowing, no options, no shorting, fractional shares.
- The stocks are the scan's (the research lists built 2026-10-13 to 10-19 and the newer listings taken from those
  lists' rejections), tradable by the scan's rule at the previous close, and $1 or more.
- A side costs the trader replay's table by dollar volume (0.05% to 0.4%), and at least half a cent a share.
- Once a close marks the book at $1,000 or more, everything is sold at the next open and the money waits.
- A one-session move beyond the engine's data-error bounds (+500%, -95%) is not counted as a move.
- At the last close everything is sold.

## What the study said (months before November 5 only)

694 windows, 34 that do not overlap. Share of windows in which $100 reached $1,000, and the usual end:

| rule | reached $1,000 | $500+ | $200+ | median end | under $50 |
|---|---|---|---|---|---|
| S1h: the 1 likeliest 20%+ day, kept while in the top 5 | 2.0% | 3.6% | 11.8% | $92 | 9.5% |
| S2d: the 2 likeliest, re-picked every morning | 2.0% | 2.6% | 3.5% | $100 | 2.0% |
| S2h: the 2 likeliest, kept while in the top 6 | 2.0% | 2.6% | 6.9% | $102 | 3.2% |
| S1d: the 1 likeliest, re-picked every morning | 0.0% | 0.0% | 4.0% | $94 | 12.5% |
| S3, S5 (3 or 5 names) | 0.0% | 0-2.0% | 4.9-10.1% | $105-109 | 0-0.1% |
| W1-W5 (widest ranges) | 0.0% | 0.0% | 0-4.9% | $96-105 | 0-6.2% |

Every one of the windows that reached $1,000 was the same episode: SharpLink Gaming in late May 2025 (bought at a
29.8% chance of a 20%+ day; it rose more than twentyfold in five sessions). So the honest base rate is one month in
about 34, and that is flattered: the lists hold only companies still listed in 2026.

**Declared: S1h.** The three rules that reached $1,000 tied; the tie went to the one that most often reached $500
and $200. It is the boldest: one stock, all the money.

## What this can and cannot show

- The scan reads sizes, not directions. Every direction test of the engine failed. This rule buys a lottery ticket
  where jumps are most frequent; about one big move in three on such lists is a crash.
- With no edge in direction, no rule can turn $100 into $1,000 more than about one time in ten before costs: a fair
  bet that pays ten for one wins one time in ten. Stocks without borrowing sit well under that (the study: about
  one month in 34). Options are how people try for ten times in a month; the bank holds no option prices to replay,
  and the engine's one reading against option prices (M1's chance) showed no skill.
- One month is one draw. Whatever it ends at says nothing about skill.
- Known limits: prices in the bank are adjusted for splits made after the day they describe, so a stock that
  reverse-split later can look like it was above $1 when it was not; fills at the open are assumed at the opening
  price; a $100 order is assumed to fill.
- Paper only. Nothing here trades.

## The run (2026-11-05 to 2026-12-04, 21 sessions, run once on 2026-12-06)

**$100 ended at $114.58. The target of $1,000 was not reached.** Costs paid: $2.18. The low was $58.34 at the close
of November 17; the high $122.44 at the close of December 3 (`research/challenge/run-2026-11.json`,
`python -m brain challenge show`).

| held | from (open) | to (open) | the scan's chance of a 20%+ day when bought | money in | money out |
|---|---|---|---|---|---|
| FRMI | Nov 5 | Nov 10 | 35.2% | $100.00 | $89.33 |
| ABEO | Nov 10 | Nov 12 | 46.8% | $89.33 | $76.82 |
| STLN | Nov 12 | Nov 16 | 26.4% | $76.82 | $65.78 |
| CD | Nov 16 | Dec 1 | 27.5% | $65.78 | $96.06 |
| CADL | Dec 1 | Dec 4 (close) | 36.2% | $96.06 | $114.58 |

The first three lost (the money was down 42% by November 17). CD then rose 18.7% and 30.4% on November 23 and 24,
and CADL, bought after its fall, added about a fifth in four sessions.

Looked at afterwards, for proportion (not part of the run):

- **None of the 16 candidate rules reached $1,000.** The declared rule was the only one that ended above $100; the
  other fifteen ended between $31 and $100. The rule that differs from it only by re-picking every morning (S1d)
  ended at $31. Ending first of sixteen siblings is luck, not a finding.
- **No stock could have done it.** Of the 2,426 tradable stocks at $1 or more on November 4, none rose tenfold
  from the open of November 5 to the close of December 4; one doubled (SLS, +101%, 17th on that morning's list);
  12 rose 50% or more; the usual stock fell 3.1%; SPY fell 4.9%. Even one perfect pick held all month would have
  ended near $200.
- The month had more crashes than jumps: 74 stock-sessions down 20% or more against 64 up.
- The five stocks' prices were checked: all between $1.53 and $9.49 through the month, no dividend or split
  adjustment in the window.

What it says: nothing about skill, in either direction. The rule is a lottery ticket; this month the ticket paid
back its price and a little more while its siblings lost. The study's base rate stands: about one month in 34
before, none of 35 now.
