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

## The rerun with any market (asked for on 2026-12-06)

After the run the person widened the rules: "you can also trade in anything you like forex, stocks, otions, or
cryptos. rerun th etese". Same month, same $100, same target, same discipline (`brain/challenge2.py`,
`python -m brain challenge2 study|run|show|after`). This section was written before any rule below was run on
any month.

**What the agent knows, and what is done about it.** It knows November 2026 was a falling month (SPY, bitcoin,
the AI stocks). With leverage, direction is the whole game, so the side is never the agent's choice: long and
short stand side by side for every market, and the rule is taken by a fixed order from months that ended by
November 4.

**The clock.** The bank's daily rows for crypto and currencies open at 00:00 UTC, which is 7 pm in New York the
day before. A row's open is the price at that instant; its high and low cover the 24 hours after; the day ends
at the next row's open. The choice for a row reads the opens of earlier rows only. The first row that opens
after 9 am New York on November 5 is November 6 (7 pm on November 5); the last is December 4. Unit tests check
that later prices change no earlier day.

**The grid: 112 rules.**

| | |
|---|---|
| markets | bitcoin, ether, EUR/USD, USD/JPY (what the person named that the bank holds daily prices for) |
| side | long; short; with the last 20 rows' trend; against it |
| shape | one ticket (all the money as margin, held to its stop, its target or the month's end); a pyramid (set back to its leverage at every open, so gains are re-staked) |
| leverage | crypto 3, 5, 10, 20; currencies 20, 50, 100 |
| stop | a position is closed when a tenth of the money it started with is left; a gap past the stop fills at the next open, never below zero |
| target | a resting order closes everything at $1,000; when a day's range holds both the stop and the target, the stop is taken |
| costs | crypto 0.05% of the amount traded a side and 0.03% a day held; currencies 0.005% a side and 0.01% a day; charged long and short alike |

**The choice.** Among these 112 and the sixteen stock rules of the first run: the highest share of earlier
windows (29 rows for crypto, 21 for currencies and stocks, all ended by 2026-11-04) that reached $1,000; ties go
to the higher share at $500 or more, then the lower leverage, then the key. Declared, committed, run once.

**Left out, and why.**

- *Options.* The bank holds no option prices for the earlier months, so no option rule could be chosen blind,
  and a formula price would favour the side the agent knows won (crash insurance is dearer than a formula says).
  An option is the same ticket as leverage with a premium and a wide spread on top.
- *GBP/USD.* Its history in the bank stops on 2026-11-25.
- *More leverage* (50x and up in crypto, 200x and up in currencies, as offshore brokers offer). The stop then
  sits inside an ordinary day's range, and a daily row cannot say whether the stop or the target came first.
  By arithmetic such a ticket pays ten for one about one time in eleven before costs, and its costs are large
  (at 100x a 0.05% fee is 5% of the stake each way).
- In the United States a person is allowed 50x on major currencies and about 10x on regulated crypto futures.
  The 100x currency and 20x crypto rules are an offshore broker's terms.

**The ceiling.** Without an edge in direction, no shape of bet turns $100 into $1,000 more than about one time
in ten: leverage, pyramids and options choose how the ticket loses, not how often it wins. The engine has no
tested edge in the direction of currencies or crypto (its links' next-month tests, L1, FAILED).

### One correction before the choice

The engine as first committed (4d26bbd) did not use the high and low of a row whose range was five times the
usual one: the rule was meant for bad prints in the currency rows. The first study showed that almost all such
rows are real days (the crypto falls of 2024-08-05, 2025-10-10 and 2026-02-05, the yen's sharpest days), and
skipping their ranges would let a position sit through a fall that would have stopped it. Corrected before the
choice, in the stricter direction: such a row can stop a position, and it cannot pay one (its target is judged
on the day's end). Both studies are kept (`research/challenge/study2-2026-11-first.json`, the first;
`study2-2026-11.json`, the one used). The rule chosen is the same in both, and nothing after 2026-11-04 had been
read.

### What the study said (windows that ended by 2026-11-04)

1,010 windows of 29 days for crypto (35 that do not overlap), 717 of 21 rows for currencies. $100 at the start.

| rule | what it is | reached $1,000 | of 35 apart | $500+ | median end | under $50 |
|---|---|---|---|---|---|---|
| **BTCTp20** | bitcoin, with the trend, 20x pyramid | **12.9%** | 5 | 13.3% | $1 | 76.8% |
| ETHLp20 | ether, long, 20x pyramid | 12.3% | 3 | 12.4% | $1 | 86.2% |
| BTCLp20 | bitcoin, long, 20x pyramid | 11.0% | 3 | 11.5% | $1 | 76.8% |
| ETHTp20 | ether, with the trend, 20x pyramid | 10.8% | 3 | 10.8% | $1 | 87.7% |
| BTCSp20 | bitcoin, short, 20x pyramid | 9.9% | 4 | 10.1% | $1 | 84.0% |
| ETHSp20 | ether, short, 20x pyramid | 9.2% | 2 | 9.4% | $1 | 86.1% |
| ETHLp10 | ether, long, 10x pyramid | 8.3% | 3 | 9.1% | $16 | 67.2% |
| JPYCp100 | USD/JPY, against the trend, 100x pyramid | 7.9% | 3 of 34 | 8.2% | $1 | 81.2% |
| S1h | the first run's stock rule | 2.0% | 1 of 34 | 3.6% | $92 | 9.5% |

- This is the ceiling, seen in the data: at 20x, long and short of the same coin each reached $1,000 in about one
  window in ten, and ended under $1 in about half of them. 41 of the 128 rules reached $1,000 at least once; the
  mean end across all 128 was $97 from $100.
- The leader's 130 winning windows are eight clusters (bitcoin's runs of February 2024 and October-November
  2024, the falls of February 2025 and early 2026, and four more). In two windows of three it ended under $10.
- First of 128 by a point or two is luck as much as anything: "with the trend" beat "long" by 1.9 points.
- No currency rule at the leverage allowed in the United States (50x) reached $1,000 in more than 2.4% of
  windows; EUR/USD and USD/JPY move too little in a month.

**Declared:** `BTCTp20`: every day at 00:00 UTC, bitcoin at 20 times the money, long if its price is above
where it stood 20 days before and short if below; closed with a tenth left if it goes 4.5% the wrong way inside
a day, then set again at the next open with what is left; everything closed at $1,000. Committed before the
month was run.

### The rerun's run (2026-11-06 to 2026-12-04, 29 daily rows, run once on 2026-12-06)

`python -m brain challenge2 show`:

```
Rule BTCTp20: bitcoin, with the last 20 rows' trend, 20x, a pyramid, set back to its leverage at every open.
  2026-11-06  short bitcoin at 75,942.1250, 20x: $2,000.00 held on $99.00
  2026-11-14  target: closed at 63,948.7765, $1,000.00
Low $102.86, high $1,000.00 (marked at each day's end).
End: $1,000.00 from $100 (target $1000; costs paid $18.77; stops 0). The target was reached.
One draw of a leveraged ticket: it says nothing about skill, either way.
```

| day (opens 7 pm New York the evening before) | bitcoin that day | money at the day's end |
|---|---|---|
| Nov 6 | -0.3% | $103.54 |
| Nov 7 | 0.0% | $102.86 |
| Nov 8 | -1.5% | $133.82 |
| Nov 9 | +0.9% | $109.78 |
| Nov 10 | -2.0% | $152.74 |
| Nov 11 | +0.3% | $141.25 |
| Nov 12 | -3.5% | $240.41 |
| Nov 13 | -4.3% | $446.43 |
| Nov 14 | -6.0% (target met inside the day, 6.3% below its open) | $1,000.00 |

The rule went short because bitcoin's open on November 5 was 2.1% below its open twenty days before. On no day
did bitcoin rise more than 1.3% from its open; the stop was 4.5% away, so the order of prices inside a day never
mattered. Bitcoin went on to end the month 40% lower.

**Read it for what it is.**

- **It is a ticket that paid, not a skill.** In the earlier months the same rule reached $1,000 in about one
  window in eight and ended under $10 in two of three. This month was one of the eighth.
- **The choice was close, and the neighbours lost everything.** The rules second and third by the same order
  (ether long at 20x, bitcoin long at 20x) ended at $0.88 and $0.11. "With the trend" led them by one or two
  points in a study of 128 rules, and the trend that put it short was 2.1% over twenty days.
- **The agent knew bitcoin fell that month.** The side was not its choice: long and short stood side by side,
  the grid and the order of choice were committed before any study (4d26bbd), the rule before the run
  (102a1c1). But the grid was drawn by an agent that knew, and that cannot be undone; a rerun of a month already
  seen is weaker evidence than a month not yet lived, however it is fenced.
- **The month did the work** (looked at afterwards, not part of the run). Of the 112 rules, 8 reached $1,000:
  every one a 10x or 20x pyramid short of bitcoin or ether (by rule or by trend). All 32 crypto rules that were
  long or against the trend lost, 28 of them to under $10. No currency rule reached it (EUR/USD fell 3.7%,
  USD/JPY rose 2.2%; the best, short EUR/USD at 100x, ended at $696).
  At 10x, the most a person in the United States is allowed on regulated crypto futures, the same rule reached
  $1,000 on November 21; at 5x it ended at $728. Starting one, two or three days later, or with costs four
  times as high, it still reached $1,000: a 40% fall carries any short.
- **Twenty times leverage is not offered to a person in the United States** on a regulated venue.
- **Nothing here is tested.** One month is one draw. The engine has no tested edge in the direction of bitcoin
  or of any currency; its tests of direction from market drivers (L1) FAILED.

Both runs stand side by side: stocks only, $114.58; any market, $1,000.00 on the ninth day. Neither is to be
presented as an edge. A new month is a new run with its own declaration, made before that month is lived.

## No upper limit (asked for on 2026-12-06, after the rerun)

"now there is no upper limit, just trade for 30 days and give me the best." The third run
(`python -m brain challenge2 study|run|show|after --no-limit`). This section was written and committed before it
was run.

**What changes: one thing.** Nothing is closed at $1,000. The money stays in the rule until the last day
(December 4), re-staked at every open as before. The engine, the costs, the stop (a tenth left after a move of
4.5% the wrong way inside a day), the clock and the month are the same.

**What does not change: the rule.** It stays `BTCTp20`, declared before the rerun (102a1c1). It is not chosen
again, and no other rule is tried in its place. By now the agent has seen that month's table for all 112 rules
(with the $1,000 ceiling), so any fresh choice, or any new way of choosing, would be made knowing which side
won. Keeping the rule that was already fixed is the only version with nothing left to choose.

**What the agent knows going in.** The first eight days are the rerun's own (short from November 6, $446 at the
end of November 13). On November 14 the ceiling closed it inside the day; without a ceiling it stays in. It
knows bitcoin ended the month 40% lower with its low on the last day, and that a short ticket at 20x from
November 6 was never stopped. It has not seen the days after November 14 one by one: a single day in which
bitcoin rises 4.5% from its open takes nine tenths of whatever the money has grown to.

**What "the best" can honestly mean.** The run gives what the declared rule did. The best that any of the 112
rules did will be shown beside it, marked as hindsight: a table read after the fact is not a result.

**Size.** With no ceiling the position can grow past what any exchange lets one account hold at 20x. The run
prints the most held at an open; where that passes what a real account could carry, the figure is arithmetic,
not a trade.

### The run with no upper limit (2026-11-06 to 2026-12-04, 29 daily rows, run once on 2026-12-06)

`python -m brain challenge2 show --no-limit`: **$100 ended at $1,645.59.** Costs paid $161.18; one stop; the
most held at an open was about $56,600 of bitcoin, a size any exchange carries.

| day | held | bitcoin that day | money at the day's end |
|---|---|---|---|
| Nov 6 - 13 | short | eight days, as in the rerun | $446.43 |
| Nov 14 | short | -6.0% | $980.73 |
| Nov 15 | short | +1.8% | $609.22 |
| Nov 16 | short | -0.7% | $685.49 |
| Nov 17 | short | +0.1% | $672.52 |
| Nov 18 | short | -2.9% | $1,063.54 |
| Nov 19 | short | -1.7% | $1,419.60 |
| Nov 20 | short | -5.0% | **$2,830.50** (the high) |
| Nov 21 | short | +2.2% | $1,551.80 |
| Nov 22 | short | +1.8% | $977.60 |
| Nov 23 | short | +0.1% at the end, +5.4% inside the day: **the stop** | **$87.55** |
| Nov 24 | short | -2.4% | $128.01 |
| Nov 25 - Dec 2 | short | eight quiet days, between $95 and $142 | $141.79 |
| Dec 3 | short | -10.4% | $434.83 |
| Dec 4 | short | -14.0% | **$1,645.59** |

**What happened.** The ceiling had closed the rerun at $1,000 inside November 14. Without it the money ran to
$2,830 by November 20, lost two thirds in two days of bounce, and on November 23 bitcoin rose 5.4% from its
open before falling back (ether rose 7.0% the same day, so the print is real): the stop took nine tenths, $977.60
to $87.55. For nine days it sat between $95 and $142. The month's last two days, bitcoin's largest falls,
multiplied it by almost twelve. On the evening of December 2 the answer was $141.79.

**What no limit did in the earlier months** (windows that ended by 2026-11-04, nothing chosen from them):
with the ceiling this rule touched $1,000 in 12.9% of windows; without it, it still held $1,000 or more at the
end in 2.6%. Four winners in five gave it back. It ended under $10 in 69% of windows and under $1 in 55%; its
mean end was $100, a fair coin; its best ever was $10,662. Taking the ceiling away does not raise what the rule
makes on average. It trades a likely $1,000 for a small chance of more and a large chance of much less.

**The best, with hindsight** (the 112 rules over the same month with no limit, read after the fact, not a
result): short bitcoin at 10x, never stopped, ended at **$2,998.09**; short ether at 10x, $1,681.95. Four rules
ended above the declared one, 59 of the 112 ended under $100, ten under $1. Short ether at 20x reached $2,315 and
ended at $79.69. Nobody could have known in advance that 10x would survive November 23 and 20x would not.

**The three runs, side by side.**

| run | rule fixed before | end |
|---|---|---|
| stocks only | S1h | $114.58 (it never came near $1,000, so no limit changes nothing) |
| any market, closed at $1,000 | BTCTp20 | $1,000.00 on November 14 |
| any market, no upper limit | BTCTp20, the same | $1,645.59 on December 4, by way of $2,830 and $87.55 |

None is an edge. The rule was fixed before the month was run, but the month was known to the agent in outline,
and a bet at twenty times the money on a market that then fell 40% proves only that such bets sometimes pay.

### The orders

`python -m brain challenge2 trades` (the run closed at $1,000: 10 orders) and
`python -m brain challenge2 trades --no-limit` (31 orders) print every order: what was sold or bought at each
open, the price, the fee and holding cost, what was held after it and the money at the day's end. The book is
worked out again from the bank's rows and held against the run as saved; it says so when they no longer match.
The stock run's orders are in `python -m brain challenge show`. A row dated November 6 opens at 7 pm in New
York on November 5. The pyramid sells more after a day that went its way and buys back after one that did not,
so that what it holds is twenty times its money at every open. Paper only: no order was placed anywhere.

## October, with nothing borrowed (asked for on 2026-12-06, after the leveraged runs)

"okay, you made it easier, i want no borrowing or leverage. you just have 100 dollars. now rerun the test and
this time from 1 october to 1 november."

`python -m brain challenge3 study|run|show|after` (`brain/challenge3.py`). This section was written and
committed before any study of the new rules and before October was run.

**What "nothing borrowed" means here.** Only buying, with the $100 and nothing else. No margin. No short sale
(a short borrows the thing it sells). No option and no futures (leverage inside a contract; the bank holds no
option history in any case). So the book can never be worth less than nothing, and it can only grow as far as
what it holds rises.

**The candidates (20).** The sixteen stock rules of the first run, unchanged (the scan's two lists, one to five
names, re-picked every morning or kept), and four plain holdings: bitcoin, ether, euros, yen, bought once with
all the money and held to the end. Spot fees: crypto 0.10% a side, a currency 0.005% a side; nothing is charged
for holding.

**The clock.** It is 9 am in New York on October 1, 2026.

- Stocks: each morning's choice reads the scan at the previous close only (the first run's engine and its
  test). The first order fills at the open of October 1; the book is sold at the close of Friday October 30,
  the last session before November 1. 22 sessions.
- Bitcoin and ether: bought at the open of the row dated October 2 (8 pm in New York on October 1), sold when
  the row dated October 31 ends (8 pm in New York on October 31). 30 rows.
- Euros and yen: Yahoo dates a summer row a day early, so the row dated Thursday October 1 starts at 7 pm in
  New York that day; that is the first. The last is dated Friday October 30 and ends when the market reopens
  at 7 pm in New York on Sunday November 1. 21 rows.

**No upper limit.** The person's last word on it stands ("there is no upper limit"): nothing is closed at
$1,000. Whether $1,000 was ever reached is reported.

**How the rule is chosen.** The rule declared for November (S1h) is not carried over: its study ran to
November 4 and so read October. The twenty are studied again on windows of one month's length that ended before
9 am on October 1 (stock windows to the close of September 30; crypto rows to September 30; currency rows to
September 29, since the row dated September 30 ends on the evening of October 1). The order, fixed here: the
highest share of windows that ended at $1,000 or more; ties go to the higher share at $500 or more, then at
$200 or more, then the higher mean end, then the key. The first rule by that order is declared, committed, and
October is run once.

**What is known to the agent, and what flatters the replay.**

- The agent worked through October 2026 with the person. It knows less about that month's prices than it did
  about November's (it has seen that bitcoin opened lower on November 5 than on October 16, and that no stock
  rule's window ending in October 2026 reached $1,000 in the earlier study). So the replay stays mechanical:
  no judgment calls on days already lived.
- The stock lists were drawn up on 2026-10-13, 2026-10-19 and 2026-11-10, after the month began. A company
  that failed in October is missing, and one that rose may be in a list only because it rose. That flatters
  any stock rule in this month.
- The scan's models were fitted on 2011-2023, so their readings in October are honest.
- Without borrowing, earlier months turned $100 into $1,000 in about one window in fifty at best, all of them
  one episode (the first study). Nobody should expect $1,000.

Paper only: nothing here places an order.

### What the study said (windows that ended before October 1)

`python -m brain challenge3 study`, saved in `research/challenge/study3-2026-10.json`. 668 windows of 22
sessions for the stock rules (2024-01-02 to 2026-09-30), 974 windows of 30 rows for bitcoin and ether, 692 of
21 rows for euros and yen. $100 at the start of each, no upper limit.

| rule | ended at $1,000+ | $500+ | $200+ | mean end | usual end | lost money | best | worst |
|---|---|---|---|---|---|---|---|---|
| S1h | 2.1% | 3.7% | 11.2% | $142 | $91 | 57.8% | $2,069 | $7 |
| S2h | 1.2% | 2.8% | 7.0% | $133 | $100 | 49.7% | $1,657 | $35 |
| S2d | 0.3% | 2.8% | 3.9% | $123 | $100 | 49.9% | $1,037 | $37 |
| S3d | 0.0% | 1.8% | 10.8% | $132 | $106 | 43.4% | $626 | $52 |
| S5d | 0.0% | 0.4% | 9.0% | $128 | $110 | 37.9% | $523 | $60 |
| bitcoin, held | 0.0% | 0.0% | 0.0% | $103 | $101 | 45.2% | $159 | $67 |
| ether, held | 0.0% | 0.0% | 0.0% | $102 | $99 | 51.8% | $169 | $55 |
| euros, held | 0.0% | 0.0% | 0.0% | $100 | $100 | 48.6% | $106 | $96 |
| yen, held | 0.0% | 0.0% | 0.0% | $100 | $99 | 59.7% | $111 | $93 |

(The other eleven stock rules never ended at $500 or more; the full table is in the saved file.)

- Only three of the twenty rules ever ended a window at $1,000 or more, all three by holding one or two of the
  likeliest 20%+ movers. For S1h it was 14 of 668 overlapping windows, one episode; of the 31 windows that do
  not overlap, none.
- Without borrowing, bitcoin's best month in these years made $159 of $100, ether's $169, a currency's $111.
  Tenfold in a month can only come from a small stock that explodes.
- S1h usually loses: its usual end was $91 and it lost money in 58% of windows. Its mean of $142 is a few
  very large months, and those come from lists that hold only companies still listed today.

**Declared:** S1h, the first by the order fixed above (`challenge3.DECLARED`), committed before October is run.
It is the same rule the November study chose, chosen again here on windows that ended before October.

### The October run (2026-10-01 to 2026-10-30, 22 sessions, run once on 2026-12-06)

`python -m brain challenge3 run`, saved in `research/challenge/run3-2026-10.json` (commit 9aa4408, after the
declaration in 7e980e7). `python -m brain challenge3 show` prints it; `challenge3 trades` prints each holding
with the quoted price of each fill.

**$100 ended at $79.40. $1,000 was never reached.** The book's high was $119.94 at the close of October 8, its
low $71.79 on October 14. Fees and spreads cost $1.08.

| stock | bought (9:30 open) | sold | the money | S1's chance of a 20%+ day when bought |
|---|---|---|---|---|
| LQDA (Liquidia) | Oct 1 | Oct 8, open | $100.00 to $109.82 (+9.8%) | 23.6% |
| CD (Chaince Digital) | Oct 8 | Oct 20, open | $109.82 to $76.65 (-30.2%) | 27.9% |
| QMCO (Quantum) | Oct 20 | Oct 23, open | $76.65 to $76.67 (+0.0%) | 15.4% |
| AXTI (AXT) | Oct 23 | Oct 30, close | $76.67 to $79.40 (+3.6%) | 39.3% |

The loss was one stock. Chaince Digital rose 10% on the day it was bought, then fell 21% and 17% on the next
two sessions; the rule kept it while it stayed among the five likeliest movers, which a falling stock does.

**After the fact, not part of the run** (`challenge3 after`, `research/challenge/after3-2026-10.json`). The
twenty rules over the same month ended between $79.40 and $132.86, and the declared rule was the worst of
them. Best: three of the likeliest movers, kept (S3h), $132.86; the one widest range, kept (W1h), $122.01.
The holdings: yen $100.15, euros $99.18, bitcoin $91.07, ether $83.09. No rule's book ever reached $200.
SPY fell 1.1% over the month. Of 2,435 tradable stocks at $1 or more the usual one rose 3.3% and 62% rose
(lists drawn up later, so flattered); one doubled (Bumble, +130%), none rose tenfold, six halved. So with
nothing borrowed, $1,000 was not on offer that month by any choice of one stock held, even with foresight.
Liquidia, the first stock bought, ended the month 88% above where it was bought; the rule had sold it after a
week. That is hindsight too: the rule sells what leaves its list, and in other months that saved it.

**The four runs, side by side.**

| run | rule fixed before | end |
|---|---|---|
| November, stocks only | S1h | $114.58 |
| November, any market, 20x borrowed, closed at $1,000 | BTCTp20 | $1,000.00 on November 14 |
| November, any market, 20x borrowed, no upper limit | BTCTp20, the same | $1,645.59, by way of $2,830 and $87.55 |
| October, nothing borrowed | S1h, chosen again on earlier months | $79.40 |

What they show together: without borrowing the same rule made 15% one month and lost 21% the next, which is
what the study said of it (it loses money in more than half of months, and its usual end is about $91). The
$1,000 came only with twenty times the money on a market that then fell 40%. None of the four is an edge, and
the two unleveraged months are the fairer picture of what $100 does in a month.

## October again, options allowed, nothing borrowed (2026-12-08)

The person, after the run with nothing borrowed had left options out: "ok, heres the thing for test you can
trade in anything, options, crypto, stocks, forex, but you can't use leverage." Read as: the same test (the
$100, October 1 to November 1), with options now allowed. Buying a call or a put borrows nothing; the most it
can lose is what was paid. Margin, short sales, selling options and futures stay out.

`brain/challenge4.py` (`python -m brain challenge4 study|run|show|after|ticket`), tests in
`tests/test_challenge4.py`.

**The candidates: 92 rules.** The twenty of the run with nothing borrowed (sixteen stock rules; bitcoin, ether,
euros, yen held) and 72 option tickets: calls, puts, or whichever side the 20-session trend points to; on the
S&P 500 fund (SPY) or the Nasdaq 100 fund (QQQ); a week (5 sessions) or the month (21) to expiry; the strike at
the price, or one or two usual moves away; all the money each time, or half. Calls and puts stand side by side:
the agent had seen October (SPY -1.1%), so the grid is the mirror-image one.

**What a ticket costs is estimated, not quoted.** The bank holds no past option quotes and the data service's
option history is a paid plan (the request was refused on 2026-12-08). So the price is the standard formula
(Black-Scholes on the forward) fed with the market's own published volatility indexes at the entry close (VIX
and VIX9D for SPY; VXN for QQQ), a surcharge for puts below the price, then 5% and a cent on top for the spread
and the estimate's error, and $0.65 a contract. What a ticket pays at expiry is not estimated: the fund's real
close against the strike, less 2% and the fee. A contract covers 100 shares, so with $100 the strike moves away
from the price until one whole contract is affordable: on a fund priced near $700 that is a ticket far from the
price. The clock: the first ticket is bought at the close of October 1, the next at each expiry close, the book
closed at the close of October 30; the trend reads closes before the entry session.

**The order of choice is the one already declared** (`challenge3.order`): the highest share of earlier windows
that ended at $1,000 or more, then $500, $200, the mean end. The engine, the grid, the estimate and the order
were committed (7f27f85) before any option study was run.

**The study (windows that ended by 2026-09-30; `research/challenge/study4-2026-10.json`).** Over 668 windows:

| rule | $1,000+ at the end | lost money | mean end | median end |
|---|---|---|---|---|
| S1h: the one likeliest 20%+ day, kept | 2.1% | 58% | $142 | $91 |
| S2h: the two likeliest, kept | 1.2% | 50% | $133 | $100 |
| OQCM0F: QQQ calls a month out, all the money (the best option ticket) | 0.7% | 97% | $31 | $3 |
| OQCW0F: QQQ calls a week out, all the money | 0.6% | 98% | $67 | $2 |

No option ticket of the 72 had a mean end above $100; the average of their mean ends was $22. The best single
window of any rule was a weekly QQQ call ticket that turned $100 into $23,980, once.

**Declared: S1h again** (c9335be), the first by the order. It is one of the twenty rules already run on October
with nothing borrowed, so there is no second run: **the result stands at $79.40; $1,000 was never reached.**

**After the fact, not part of the run** (`challenge4 after`, `challenge4 ticket`). Over October no option
ticket ended above $100: 46 of the 72 ended under $10 and the best kept $65.13 (half the money never staked).
The best option ticket by the declared order, QQQ calls a month out, bought one call 12% above the price for
$99.57; QQQ ended the month 6.9% below the entry and the ticket expired worthless: $0.43. Of all 92 rules, 6
ended above $100, none at $200 or more.

**What this does and does not show.** With the rule fixed in advance, allowing options changed nothing: fairly
priced index options lose on average (the buyer pays for the chance), and $100 only buys the far-off ones. It
does not cover options on single stocks, bitcoin funds or currencies: there is no published volatility index
to estimate their prices from, and those are where ten-fold tickets mostly happen (and where the seller charges
most, before a results report or an FDA date). A real test of them needs past option quotes (a paid data plan)
or a run in a month not yet lived.

**The twelve answers, side by side.**

| run | rule fixed before | end |
|---|---|---|
| November, stocks only | S1h | $114.58 |
| November, any market, 20x borrowed, closed at $1,000 | BTCTp20 | $1,000.00 on November 14 |
| November, any market, 20x borrowed, no upper limit | BTCTp20, the same | $1,645.59, by way of $2,830 and $87.55 |
| October, nothing borrowed | S1h, chosen again on earlier months | $79.40 |
| October, nothing borrowed, options allowed | S1h, chosen among 92 rules | $79.40 (the same run) |
| November 2-30, $500, nothing borrowed, a learner | T3-PB-how-10-all, the lightly tangled network's choice among 108 | $425.25 from $500 |
| November 2-30, $500, nothing borrowed, the learner with wider information, fifty small caps | T4-W-how-5, the network's choice among 48 | $444.53 from $500 |
| November 2-30, $500, nothing borrowed, the mix chosen by a routine written for a quantum computer, fifty small caps | Q-w50, the choice among 4 | $446.34 from $500 |
| November 2-30, $500, nothing borrowed, the same routine on 23 companies that sell to one another (Walmart's group) | Q-w00, the choice among 4 | $512.65 from $500 (the group simply held: $512.88) |
| November 2-30, $500, nothing borrowed, short trades of two or three sessions on 940 small and mid caps, about two a week | CASH, by the declared order, in both declarations (28 candidates each) | $500.00, not traded (shown, not held: CALM-2R $478.31, LEARN-3H $464.68) |
| November 2-30, $500, nothing borrowed, the same short trades with the pattern found by the quantum routine's search of 1,594,323 patterns | MEAN-3H, the choice among 8 | $546.42 from $500 (one trade carried it from $480.84; the routine's twenty other seeds: $399.03 to $569.94, the middle one $474.75) |
| November 2-30, $500, nothing borrowed, the same search given thirteen facts and their signs from the literature (human nature, economics, markets) | FREE-2H, the choice among 12 | $489.15 from $500 (blind draws on the same days: the middle one $497.33; by the bar fixed before the study, not better than the run before) |

## November with a learner: the lightly tangled network, $500, nothing borrowed (2026-12-14)

Asked for on 2026-12-14, in the quantum-machine thread (`research/quantum/`): "also integrate it with memory bank
and brain to test if it can trade better, keep the network lighly tangled and also play with it for different
combinations. take last month to backtest without seeing the future. and satart from 500 dollars and you an
trade in any market like crypto, options, stocks, forex, etc. use no leverage money, aim for maximum profit with
manageable risks."

    python -m brain challenge5 prices     # the funds' daily prices into the bank
    python -m brain challenge5 study      # 22 months to 2026-10; reads nothing after 2026-10-30
    python -m brain challenge5 run        # 2026-11-02 to 2026-11-30 with the declared combination, once
    python -m brain challenge5 show | after

**The network** (`brain/tables.py`) is the object the quantum machine stores its states in, used as a learner:
a line of small tables, one per input, each joined to its neighbours by 2, 3 or 4 numbers. With 1 the inputs are
not tied at all; "lightly tangled" is 2 to 4. It is fitted one table at a time by least squares and holds 156
numbers in the declared combination.

**What it reads** is what the engine already computes at each close for every tradable name (the scan's frame):
its run against the market over 5, 20 and 60 sessions, how far it is under its 52-week high, how wild it has
been, its volume against its usual, how much of it trades (`P`); with W1's range and S1's chance of a 20%+ day
(`PB`); with the VIX and the market's own run (`PBM`). **What it learns**, from one reading a week of every name
since 2024-01-02 whose trade had closed before the month: whether a buy at the next open sold five sessions
later made money (`up`), or how much it made (`how`).

**The trader.** On the month's first open and every fifth open after: sell what is no longer picked, buy the `k`
highest readings above zero, a `k`-th of the account in each new one (5, 10 or 20 names, so a fifth at most in
one name). A floor: when a close marks the account 10% or more under its start, everything is sold at the next
open and the money waits. Only buying: no margin, no short, no option, no fund with leverage inside. **Any
market**: the scan's stocks and, through plain funds on the same clock, bitcoin (IBIT), ether (ETHA), euros
(FXE), yen (FXY), gold, silver, oil, Treasuries and the big indexes. Options are left out: the bank holds no
option quotes to learn from.

**The combinations** (108): table size 2, 3, 4 x inputs P, PB, PBM x up, how x 5, 10, 20 names x all tradable
names or only those trading $20 million or more a day. **The choice**, fixed before the study (e8830cb): each
combination trades every month from 2025-01 to 2026-10 with $500, fitted on what had closed before that month;
those whose worst month ended under $425 are out; the highest mean month-end of the rest wins; cash if none
has a mean above $500. Beside the network, for comparison only: the same grid with no tangling (table size 1),
with a straight-line learner and with boosted trees.

**What the agent knew.** It worked through November 2026 with the person: bitcoin fell about 40% from November 5
to December 4, the first run's stock rule ended that window at $114.58. It had not looked at how stocks did
from November 2 to 30 for this run. The replay is mechanical; `tests/test_challenge5.py` checks that changing
any later price changes no earlier trade and no fitted number.

### What the study said (22 months, 2025-01 to 2026-10; `research/challenge/study5-2026-11.json`)

Of the network's 108 combinations, 56 kept their worst month at $425 or more and 57 had a mean month-end above
$500. By the order, each family's choice:

| family | its choice | mean month-end | median | worst | months up |
|---|---|---|---|---|---|
| the network (table size 2-4) | T3-PB-how-10-all | $544.49 | $529.41 | $427.10 | 16 of 22 |
| no tangling (table size 1) | T1-PBM-up-10-all | $513.90 | $505.60 | $426.13 | 14 of 22 |
| a straight line | L-P-how-10-all | $519.83 | $507.32 | $434.02 | 14 of 22 |
| boosted trees | G-P-up-10-liq | $503.31 | $501.23 | $469.70 | 11 of 22 |
| SPY held through each month | | $506.85 | $503.66 | $470.09 | 15 of 22 |

- **D1** (flattered: each choice is the best of its grid on these same months). The network's choice was ahead
  of cash in 16 of 22 months (sign test p 0.03), of SPY in 15 (p 0.07), of the trees' choice in 16 (p 0.03), of
  the straight line's choice in 12 (p 0.42) and of the no-tangling choice in 12 (p 0.42).
- **D4.** The same combination with no tangling (T1-PB-how-10-all): the network ahead in 17 of 22 months
  (p 0.01), $544.49 against $492.78. It was picked as the best of 108, so this too is flattered.
- **D2** (no choice involved). The middle combination of each grid by mean month-end: the network $500.88
  (57 of 108 above $500), no tangling $497.68 (12 of 36), a straight line $503.99 (23 of 36), boosted trees
  $500.19 (20 of 36). In the middle the network made nothing, like the ordinary learners; the straight line's
  middle was a little higher.
- The chosen combination's mean leans on one month: $956 in June 2025, when two of its names jumped (Nektar
  +130% in a week, Vor Bio about fivefold). Its picks are mostly small, wild stocks: the scan's wide ranges.
  The bank holds only companies still listed in 2026, which flatters exactly that kind of list (docs/MOONSHOTS.md).

**Declared: T3-PB-how-10-all** (c302e64), before November was read.

### The November run (2026-11-02 to 2026-11-30, 20 sessions, run once on 2026-12-14)

Fitted on 328,383 weekly readings whose trades had closed by 2026-10-30.

| day | what happened | account at the close |
|---|---|---|
| Mon Nov 2 | 9:30 bought $50 each of EMAT, TMC, LWLG, LTBR, AOSL, FRMI, EOSE, GSIT, SANA, BW | $455.67 |
| Tue Nov 3 | | $464.97 |
| Wed Nov 4 | | $458.37 |
| Thu Nov 5 | closed 17.7% under the start: the floor | $411.60 |
| Fri Nov 6 | 9:30 everything sold | $425.25 |
| Nov 9 to Nov 30 | in cash | $425.25 |

**End: $425.25 from $500 (-15.0%)**; costs paid $2.48; lowest close $411.60. All ten names were small stocks
between $1.69 and $23 with wide ranges (the scan gave them 4% to 21% chances of a 20%+ day). By the sale on
November 6 six had fallen 18% to 39%, two 3% to 6% and two had risen (3% and 11%); SPY fell 3.2% over those days.

- **D3**, the same sessions, not candidates: cash $500.00; SPY held $482.05; the bitcoin fund held $374.57; the
  trees' choice $474.90; the no-tangling choice $450.94; the straight line's choice $446.98; the first run's
  rule (S1h, the one likeliest 20%+ day, with $500) $643.89. The network's choice ended below every one of
  them but the bitcoin fund.
- **D4.** The declared combination with no tangling ended at $450.35: in November the tangling did not help.

**After the fact, not part of the run** (`challenge5 after`). Over November the network's 108 combinations
ended between $402.48 and $518.43, the middle one $463.70, 18 above $500; the declared one stood 90th. The
middle no-tangling combination ended at $455.26, the middle straight line at $473.78 and the middle trees at
$466.01, none of the last two grids above $500. The floor closed 56 of the 108. Without its floor the declared
combination would have ended at $446.46 by way of $361.71: the floor cut the worst of the fall and missed the
bounce. The combinations that learned `up` ended at a middle $495.72, those that learned `how` at $432.94: the
choice rule (the highest mean) had picked the kind that buys the wildest names.

**What this does and does not show.** The network did not trade better. In the study its typical combination
made nothing, like a straight line and like boosted trees; the one the rule chose looked good because it was
the best of 108 and because its kind of stock was flattered by the bank's survivors; in the one month it was
run it lost 15%, more than the market and more than each ordinary learner's choice. Light tangling was not the
problem and not the cure: the inputs hold no tested direction (every direction test in this repo has FAILED),
and a learner cannot find what is not there. One month is one draw, so the loss says as little about skill as a
gain would have. The $643.89 of the first run's rule beside it is the same lottery ticket as before, in a month
it paid. Paper only: nothing here places an order.

## November again: wider information, fifty small caps, and what the network picked up (2026-12-14)

Asked for on 2026-12-14, after the fifth run: "So also include other things apart from just price. Make a list of
things that are available and other big institutions use. And take 50 small cap stocks. And rerun with more info
and also quantum part needs to identify pattern and other things like how one thing influence other".

    python -m brain shortinterest collect                 # FINRA's short interest files since June 2021
    python -m brain insiders <the 510> --start 2021q1     # insiders' open-market trades
    python -m brain markets                               # oil, the dollar, gold, bitcoin
    python -m brain challenge6 data                       # the readings to 2026-10-30 (--run: to 2026-11-30)
    python -m brain challenge6 study                      # 34 months to 2026-10; reads nothing after 2026-10-30
    python -m brain challenge6 run                        # 2026-11-02 to 2026-11-30, once
    python -m brain challenge6 show | after | fifty | sources

**What large investors read, and what of it is here.** The right column is what this run could read with a
history as it was known at the time. Nothing in it is a tested signal (`brain/wide.py`).

| kind | what large investors read | in this run |
|---|---|---|
| prices and volume | every trade and quote, to the microsecond | daily prices and volume (8 readings) |
| risk | their own models of how far a stock can move | the scan's range and its chance of a 20%+ day (2) |
| the market's mood | volatility indexes, credit spreads, money moving in and out of funds | the VIX and the market's own run (3); no credit spreads, no fund flows |
| accounts | every line of every filing, with restated histories | profit, sales and operating cash of the last twelve months, the balance sheet and the share count, each from the day it was filed (8) |
| analysts | their estimates and every change to them | not used: the one free feed here gives 25 requests a day and no history as it was known |
| the company's filings | read by machine within seconds | counts: news filings, papers to sell securities, sessions since the last results (3) |
| insiders | Forms 4, within seconds | officers' and directors' open-market buying and selling (2) |
| big holders | quarterly holdings (13F), stakes over 5% | not used: holdings are 45 days old or more when filed |
| short selling | short interest, the cost to borrow, shares on loan, daily | short interest twice a month, from FINRA, counted as public 14 days after its date (3); no borrowing cost |
| options | what options price for each stock, daily | not used: the bank holds no option history |
| how one thing moves another | supply chains, industry and factor models | the pull of oil, Treasuries, the dollar, gold and bitcoin on each stock; the move of its industry and of its ten partners (7) |
| news and text | news feeds and earnings calls read by machine | not used: the bank's headlines begin in November 2026 |
| alternative data | card spending, web traffic, satellite pictures, shipping, job posts | not used: nothing here has a history (the repo's ship and aircraft counts began in 2026) |
| the trading itself | who is buying and selling, order by order | not available: paid or private |

**The fifty** are every tenth company of the repo's small-cap list (`universe/us_small.json`: 510 companies at SEC
ranks 1501-3000 with accounts on file and prices since 2010), in the file's own order: GNTX GFF BBWI FCN TDS GEO
HP RNST EXPO AWR MHO CXW AEO TR HURN BANC KBH KSS EEFT ADEA UFPT ANDE NWBI HTH EZPW MTX GRC DHC XRAY ANIP THRM PRSU
CBRL ATLC UVE NKTR GBX HZO CRAI IART CFFN UPBD TRST ASTE DJCO GHM SVC CVLG RCAT SCHL. The network learns from all
510 (one reading a week since July 2021, when short interest for listed stocks begins: 130,465 readings) and
trades only the fifty. Nine of the 510 (TDS among the fifty) are no longer in the SEC's ticker list, so their
accounts, filings and insider readings are missing and sit in the middle; HZO is never tradable by the scan's rule.

**The combinations** (48): table size 2, 3, 4 x what is read (`P` price 8; `PM` with the scan's two and the mood
13; `C` with the company's own accounts, filings, insiders and short interest 29; `W` with the outside drivers and
neighbours 36) x what is learned (up, how) x names held (5, 10). The trader, its floor, its costs and the order of
choice are the fifth run's, unchanged. Everything, with readings E1-E6, was committed (6694b20) before the study.
`tests/test_challenge6.py` checks that no reading looks ahead; on the real data, all 36 readings of every close
to 2026-10-30 are identical whether or not November is in the bank.

**The study** (34 months, 2024-01 to 2026-10, $500 at each start).

| | mean month-end | median | worst | months up |
|---|---|---|---|---|
| the network's choice, T4-W-how-5 (the best of 48 on these months) | $522.38 | $510.47 | $438.75 | 22 of 34 |
| the trees' choice, G-P-how-5 | $520.22 | $505.00 | $432.84 | 18 |
| the straight line's choice, L-PM-how-5 | $517.49 | $503.85 | $439.67 | 19 |
| no tangling's choice, T1-C-how-5 | $514.73 | $512.29 | $448.07 | 20 |
| SPY held | $507.52 | $509.78 | $470.09 | 24 |
| the fifty held in equal parts | $506.86 | $504.48 | $462.58 | 17 |
| the small-cap fund (IWM) held | $506.26 | $506.31 | $456.97 | 22 |

- **E1, more information in dollars: no.** The network's twelve `W` combinations ended a month at a mean $503.07;
  their price-only twins at $504.60. `W` was ahead in 14 of 34 months (sign test p 0.89). By what is read: P
  $504.60, PM $502.54, C $502.58, W $503.07.
- **E2, more information in agreement: no.** The rank agreement between the network's reading and the next five
  sessions (0 is none, 1 perfect; table size 3, learning how much; 157 trading mornings, among the 510): P
  +0.021 (above zero in 95 weeks, p 0.01), PM +0.026 (89, p 0.06), C +0.001 (77, p 0.63), W +0.020 (94, p 0.01).
  Among the fifty: +0.030, +0.031, +0.001, +0.020. `W` agreed better than `P` in 76 of 157 weeks. There is a
  faint agreement, and price alone already has it.
- **E3, the tangling: no.** The middle combination of each grid: the network $502.98, no tangling $499.09, a
  straight line $505.75, boosted trees $503.63. Agreement with all 36 readings: the network +0.020, no tangling
  +0.005, the straight line +0.030, the trees +0.011. With price alone the straight line reached +0.040 and the
  trees +0.033 (in the saved file; not a declared reading).
- **E4, the patterns.** The network (table size 3, all 36 readings, 624 numbers) was fitted on the readings
  before 2024 and again on those after. What it leans on agreed +0.714 between the two fits, against +0.648,
  +0.645, +0.588, +0.326 and +0.509 for pairs of networks fitted to scrambled outcomes: found again by the
  declared rule, by a small margin. Which readings it uses together (one changing what another means: 630 pairs)
  agreed +0.630, against +0.648, +0.560, +0.528, +0.285 and +0.450: **not found again**. Most of what such a map
  shows is the network and its inputs, not the market: two networks taught nonsense agree with each other almost
  as much.
  Fitted on everything, it leans most on the market's fear (VIX), profit against the price, the scan's range,
  the market's 20-session run, the stock's own 20-session run and how far it is under its high. By kind: price
  29%, accounts 19%, the market's mood 15%, the outside drivers 11%, the scan 11%, filings 6%, short interest 5%,
  neighbours 4%, insiders 2%. The pairs it used most: the 5-session run with the 20-session run; distance under
  the high with profit against the price; the 20-session run with profit against the price. These are the pairs
  that did not come back in the other half.
- **E5, each reading alone** (267 weeks, among the 510; one of 33 passes at p < 0.0015). One passes: how much of
  a stock trades, -0.032 (above zero in 103 of 267 weeks, p 0.0002): the less traded did better the next week.
  The list was chosen by 2026 market value, so its once-small members are the ones that grew: that reading is
  the survivors' list speaking at least in part, and is a lead for a forward test, not a finding. Next: short
  interest against all shares -0.018 (p 0.003), the scan's range -0.009 (p 0.014), sales against the price
  +0.015 (p 0.020); none passes. How one thing moves another: oil's pull -0.012, Treasuries' +0.012, the
  dollar's -0.008, gold's +0.005, bitcoin's -0.033 (p 0.18), its industry's move +0.003, its partners' -0.003;
  none is distinguishable from nothing, as the repo's own tests of links (L1), ripples (R1b-R1d) and customers
  (C1) had found. Insiders' buying +0.003, selling -0.004.

By the declared order the choice was **T4-W-how-5** (committed, c867878, before November was read).

**The run** (2026-11-02 to 2026-11-30, 20 sessions, run once). Fitted on 130,465 weekly readings whose trades had
closed by 2026-10-30; 1,104 numbers.

| day | what happened | close |
|---|---|---|
| Nov 2 | bought $100 each of ANDE, ASTE, SVC, CRAI, PRSU | $500.78 |
| Nov 3-6 | held (Andersons fell 14% on Nov 4, Astec 10% on Nov 5, Service Properties 17% over Nov 5-6) | $496.82, $485.04, $462.38, $456.67 |
| Nov 9 | sold four, kept SVC; bought $92.13 each of TDS, ATLC, TR, MTX (Atlanticus fell 14% that day) | $446.62: the floor |
| Nov 10 | everything sold at the open | $444.53 |
| Nov 11-30 | cash | $444.53 |

**End: $444.53 from $500** (costs $2.89).

**E6, beside it** (the same sessions; not candidates): cash $500.00; the small-cap fund (IWM) held $485.24; the
fifty held in equal parts $484.91; SPY held $482.05; its twin reading price only (T4-P-how-5) $435.93; its twin
with no tangling (T1-W-how-5) $494.07; no tangling's choice (T1-C-how-5) $530.78; the straight line's choice
$462.83; the trees' choice $452.14.

**After the fact** (hindsight, not a choice). The network's 48 ended between $422.68 and $507.49 (the middle one
$466.86; one above $500; the declared one 36th). No tangling: the middle $480.28; the straight line $479.81; the
trees $487.09. By what the network read: P $465.82, PM $459.86, C $466.98, W $466.86.

**What this does and does not show.** More information did not make the network trade better: not in dollars,
not in how well its readings agreed with what followed, in 34 earlier months or in November. Its typical
combination made about nothing over holding the stocks; the chosen one lost 11% in a month in which the fifty
themselves lost 3%. The patterns it reports are of two kinds: what it leans on comes back a little more than
chance would give, and which readings it uses together (the "how one thing influences another" it was asked
for) does not come back at all. The readings on how one thing moves another (drivers, industry, partners) said
nothing alone either. That is one list of survivors, weekly holds and one network; it does not show that such
data is worthless to those who have it faster, cleaner and with what is missing here (analysts, options, news,
order flow). One month is one draw, so the loss says as little about skill as a gain would have. Paper only:
nothing here places an order.

## November once more: a routine written for a quantum computer chooses the mix (2026-12-14)

Asked for on 2026-12-14, after the sixth run: "i think we need an algorithm for trading needed for quantum
computer."

    python -m brain challenge7 angles     # fit and freeze the angles on closes of 2022-07 to 2023-12
    python -m brain challenge7 study      # 34 months to 2026-10; reads nothing after 2026-10-30
    python -m brain challenge7 run        # 2026-11-02 to 2026-11-30, once
    python -m brain challenge7 show | after | gates
    python research/quantum/qpick_compile.py 50 5 3     # the gate count by IBM's open compiler (needs qiskit)

The fifth and sixth runs used the quantum machine's way of storing a state as a learner on an ordinary computer.
This run uses a routine that is written as gates for a quantum computer (`brain/qpick.py`, `brain/challenge7.py`).

**What a quantum computer can and cannot do for a trader.** It does not see tomorrow and it adds no information.
What it speeds up is calculation, above all a search among very many combinations. In trading that is the choice
of the mix: which 5 of the fifty small caps to hold, 2,118,760 ways. So that is the job the routine is given.

**The routine.** One qubit a stock: 1 is held, 0 is not. Every mix of 5 gets a score fixed beforehand, lower is
better: `(1 - w) x risk - w x reading`, where risk is how much the five together moved over the last 250
sessions (each pair's tie pulled halfway to the average tie) and the reading is the sixth run's network's.
The machine starts with every mix of 5 equally likely, then three times turns each mix by its score and reflects
about the equal state, so that good mixes add up and the rest cancel. Reading the qubits gives one mix; it is read
100 times and the best by the score is held. This is a known routine (the Quantum Alternating Operator Ansatz
with a Grover mixer, Baertschi and Eidenbenz 2020) on the textbook problem of portfolio choice. Its angles were
fitted on closes of 2022-07 to 2023-12 and frozen (`research/challenge/angles7.json`).

**Simulated exactly, and checked three ways.** The machine never leaves the mixes of 5, so its state is one
number a mix: about two million numbers, not 2^50. The unit tests check that short list against the full list,
gate by gate, on small cases; IBM's open compiler (Qiskit 2.6.3), given the same gate list, read each mix with the
same chances. Nothing here ran on a real quantum computer.

**The candidates and the choice.** Four: w = 0, 0.25, 0.5, 0.75 (how much of the score is the reading), each at 3
layers and 100 readings. The fifth run's trader and its order of choice, unchanged. Beside each, not candidates:
the exact best mix (every mix checked: what a perfect search would hold), greedy (one stock at a time), the best
of 100 blind tries, and the smallest machine (1 layer, 1 reading). The rules, the readings R1-R6 and what the
agent knew were committed before the study (3ae4dca), the declared candidate before November (77d4456).

### What the study said (34 months, 2024-01 to 2026-10; `research/challenge/study7-2026-11.json`)

158 trading closes; 46 to 49 of the fifty on the menu; 1,906,884 mixes in the middle case.

**R1, the search works as designed, and is not needed.** At 3 layers one reading of the machine landed in the
best 0.1% of mixes 0.56% of the time with the risk-only score and 1.9% with the half-and-half score, against
0.1% for a blind draw and 4.8% for Grover's rate (the best any plain quantum search does in three rounds). The
best of 100 readings stood, in the middle case, at 0.13% of all mixes with the risk-only score (0% is the exact
best) against 0.69% for 100 blind tries: about five times closer (the picks actually drawn stood at 0.03% to
0.09% across the four scores). One reading alone stood at 57%, worse than a blind draw's 50%: angles fitted to
make the best mixes likely make some poor ones likely too. And beside it: greedy, which an ordinary
computer does in no time, found the exact best mix at 86% to 99% of closes, and checking every one of the two
million mixes took an ordinary computer 0.24 seconds.

**R2, the frozen angles carried over for some scores and not for others.** One reading in the best 0.1%, on
the closes the angles were fitted on and then on the study's: risk only, 1.22% then 0.56% at 3 layers (2.44% then
0.62% at 5); half and half, 1.79% then 1.92%. Where the spread of the scores changed shape, the angles aged.

**R3, the score says how much, not which way.** Over all mixes at each close, the forecast risk agreed with the
risk that followed: +0.39, above zero at 155 of 157 closes. The score did not agree with the trade that followed:
+0.0005 with risk only (above zero at 76 of 157 closes), +0.015 half and half (86 of 157, p 0.13), +0.021 at
w 0.75 (84 of 157, p 0.21). With risk only the routine's pick stood at 19% among all mixes in the risk that
followed (0% is the calmest) and at 49% in the trade (50% is the middle).

**R4, in dollars a better search made nothing.** Mean month-end from $500:

| the score | the routine | exact best mix | greedy | 100 blind tries | the smallest machine |
|---|---|---|---|---|---|
| w 0 (risk only) | $499.79 | $500.20 | $499.14 | $493.40 | $506.23 |
| w 0.25 | $498.51 | $496.99 | $497.04 | $497.39 | $486.45 |
| w 0.5 | $501.43 | $503.13 | $502.29 | $495.31 | $504.44 |
| w 0.75 | $501.42 | $503.52 | $504.62 | $505.53 | $501.77 |

The fifty held in equal parts: $506.86; IWM $506.26; SPY $507.52; the sixth run's rule $522.38 (its own study's
choice, flattered there). No candidate, and no exact best mix, ended a study month ahead of simply holding all
fifty. The routine was ahead of blind tries in 21, 15, 19 and 12 of 34 months (p 0.11 to 0.97): no difference.
With twenty other seeds the routine's mean month-end ran from $492.20 to $508.98 across the four scores: one
seed's luck is as large as any difference in the table.

**R5, what a real machine needs.** 50 qubits for the stocks and 48 spare. By this repo's plain count 2,056
two-qubit gates to make every mix equally likely, then 7,138 a layer: 23,470 for the three layers. IBM's
compiler agrees (22,630 where any two qubits can meet) and gives 53,155 on a 10 x 12 square grid, where only
neighbours meet. IBM says its 120-qubit Nighthawk chip can run circuits of up to 5,000 two-qubit gates, with
7,500 aimed for by the end of 2026 and 15,000 by 2028
([IBM, November 2025](https://newsroom.ibm.com/2025-11-12-ibm-delivers-new-quantum-processors,-software,-and-algorithm-breakthroughs-on-path-to-advantage-and-fault-tolerance)).
So the routine as run here is about ten times too long for it; what fits is one layer on about 16 stocks (3,341
gates on the grid; 20 stocks take 5,396), and 6 stocks holding 2 takes 397. To be sure of the single best mix a plain quantum
search needs about 1,144 rounds, some eight million gates: a job for an error-corrected machine, for an answer
the ordinary computer has in a quarter of a second.

**The choice** by the declared order: Q-w50 (mean $501.43, median $503.89, worst $433.85); then Q-w00 $499.79
and Q-w25 $498.51; Q-w75 was out (its worst month ended at $418.52). The best of four, on a list of survivors.

### The November run (2026-11-02 to 2026-11-30, 20 sessions, run once on 2026-12-14)

| open | sold | bought | place of the pick among all mixes |
|---|---|---|---|
| Nov 2 | | HP, AWR, ANDE, THRM, PRSU, $100.00 each | 0.025% |
| Nov 9 | HP $83.35, AWR $103.55, ANDE $85.86, THRM $95.12, PRSU $99.16 | GNTX, TDS, RNST, TR, SVC, $93.41 each | 0.011% |
| Nov 16 | GNTX $90.33, TDS $86.53, RNST $94.25, TR $92.11, SVC $102.43 | FCN, AWR, AEO, PRSU, ATLC, $93.13 each | 0.028% |
| Nov 20 | FCN $93.01, AWR $90.68, AEO $90.66, PRSU $85.14, ATLC $86.86 | nothing: the floor | |

Closes: $493.80, $484.98, $474.63, $462.10, $465.06; $464.53, $466.45, $462.47, $459.03, $464.14; $460.64,
$458.00, $463.65, $447.51 (the floor: 10% under the start); cash from November 20.

**End: $446.34 from $500** (costs $4.09).

**R6, beside it** (the same sessions; not candidates): cash $500.00; the small-cap fund (IWM) held $485.24; the
fifty held in equal parts $484.91; SPY held $482.05; the exact best mix by the same score $473.36; greedy
$473.36; the best of 100 blind tries $476.16; the smallest machine $510.50 (one draw: its twenty other seeds
ended between $434.82 and $514.17); the sixth run's rule $444.53 (the same figure as its own run).

**After the fact** (hindsight, not a choice). By score, the routine and the exact best mix: risk only $485.54
and $487.90; w 0.25 $486.23 and $482.59; w 0.5 $472.17 and $473.36; w 0.75 $446.41 and $448.51. So even the
calmest mix only matched holding all fifty in a falling month, and the more of the score was the reading, the
more it lost. The declared candidate with twenty other seeds ended between $439.39 and $497.67 (the middle one
$467.03, none above $500); 100 blind tries with the same seeds between $445.11 and $513.47 (the middle $468.96).

**One flaw, found after the run.** The stream the random readings come from depends on where the weight stands
in the list being run. The run passes the declared weight alone; the after-the-fact table passes all four. So
with the same seed the table's line for the declared candidate ($472.17) is another draw of the same machine
than the run's own ($446.34). The run stands as run, and the code is left so that both can be made again. Both
sit inside what twenty other seeds gave: which near-best mix happens to be read moved the month's end by tens
of dollars.

**What this does and does not show.** The routine does what it was built for: it finds low-score mixes several
times faster than blind tries, as the theory says it should, and it is a real circuit that IBM's compiler
accepts. It did not trade better, for three reasons that do not depend on the month. First, at this size the
search is not hard: an ordinary computer has the exact best mix in a quarter of a second, and greedy nearly
always finds it. Second, the best mix by the score was not a better holding: the score says how much a mix will
move, which is forecastable, and not which way, which this repo has not found forecastable. A faster search for
the best of a score with no direction in it finds mixes with no direction in them. Third, today's machines cannot
run it: about 53,000 two-qubit gates on a real layout against the 5,000 IBM states. Where a quantum computer
could matter for a mix is a size no ordinary computer can check (hundreds of stocks, many held), and there the
known speed-up of a plain search is a square root, which does not turn an impossible count into a possible one;
whether cleverer quantum routines help there is an open research question, not something this run tested. One
month is one draw, on a list of survivors, with one seed. Paper only: nothing here places an order.

## November, the same routine on a group of companies that depend on each other (2026-12-15)

Asked for on 2026-12-15, after the seventh run: "This time pick a dependent ecosystem group of stocks".

    python -m brain customers read --broad   # the latest annual reports' customer sentences (SEC)
    python -m brain challenge8 group         # the group by the rule, written to universe/us_ecosystem8.json
    python -m brain challenge8 angles        # fit and freeze the angles on closes of 2022-07 to 2023-12
    python -m brain challenge8 study         # 34 months to 2026-10; reads nothing after 2026-10-30
    python -m brain challenge8 run           # 2026-11-02 to 2026-11-30, once
    python -m brain challenge8 show | after | gates

**The group, picked by a rule and not by taste.** A company's annual report says when one customer brings a
tenth or more of its revenue, and often names it. This repo reads those sentences (`docs/CUSTOMERS.md`). The rule, set before the
graph was drawn: take every report of the research universe filed by 2026-10-30 and the links alive at that
close (a supplier and the listed customer it names), join companies that a link ties, directly or through
others, and take the largest group. Of 740 reports, 99 links were alive; the groups had 24, 11, 11, 9, 6, ...
companies. The largest is Walmart's: 24 companies and 25 links, 16 of them naming Walmart, 4 Amazon.

| who is named as a customer | by |
|---|---|
| Walmart (WMT) | Conagra, Church & Dwight, Colgate, Clorox, Coca-Cola Consolidated, Campbell's, General Mills, Hasbro, Hormel, Keurig Dr Pepper, Kimberly-Clark, Mattel, McCormick, PepsiCo, Procter & Gamble, Tyson |
| Amazon (AMZN) | Hasbro, Logitech, Mattel, UPS |
| TD Synnex (SNX) | Autodesk, Logitech |
| Kroger (KR) | Coca-Cola Consolidated |
| PepsiCo (PEP) | McCormick |
| Ingram Micro | Logitech |

Ingram Micro (listed in October 2024) is not in the research universe and was left out: 23 stocks on the menu,
33,649 ways to hold 5. Each link was read against its report's own sentence (Conagra: Walmart about 29% of
sales; UPS: Amazon 10.6%; Logitech: Amazon 18%, Ingram Micro 14%, TD Synnex 12%). The next groups were the
telephone carriers and their tower builders (11), aircraft and defence (11), drug makers and wholesalers (9) and
Apple's chip makers (6).

**Everything else as in the seventh run.** The same routine (one qubit a stock, every mix of 5 equally likely,
three layers, 100 readings, the best by the score held; simulated exactly), the same trader, the same four
candidates and the same order of choice. The angles were fitted again for this menu on closes of 2022-07 to
2023-12 and frozen (`research/challenge/angles8.json`). The reading in the score is a network of the same kind
reading the fifth run's thirteen things, learned on all 741 research-universe companies. One repair: the random
readings' stream is keyed by the weight itself, so a run and its after-the-fact table draw the same (the seventh
run's flaw). Two readings were added for the question the person asked, whether the dependence shows in prices:
R7 (how tied the group is) and R8 (does one's move carry to the other). The group, the rules, R1-R8 and what
the agent knew were committed before the study (ab0bf64), the declared candidate before November (9720e9c).

### What the study said (34 months, 2024-01 to 2026-10; `research/challenge/study8-2026-11.json`)

158 trading closes; all 23 on the menu at every one.

**R7, selling to the same shop does not tie the stocks.** The tie between two stocks is the correlation of
their daily moves over 250 sessions (0 is none, 1 is the same stock); medians over the closes:

| pairs | how many | tie |
|---|---|---|
| all pairs of the group | 253 | +0.21 |
| linked pairs (one names the other as a customer) | 24 | +0.21 |
| pairs that name the same customer | 125 | +0.32 |
| the other pairs | 104 | +0.09 |
| the seventh run's fifty unrelated small caps, all pairs | | +0.28 |

A supplier and the customer it names moved together no more than any two of the group (above the group's
average at 64 of 158 closes). The pairs that do move together are the food and household makers with each
other, which are one industry. And the whole group is less tied than fifty unrelated small caps (the group's
average was above theirs at 14 of 158 closes): small stocks all rise and fall with the market, while this group
holds Amazon, Autodesk, toy makers and soup makers.

**R8, one's move did not carry to the other.** Take each link at each close: had the customer just beaten the
group over the last five sessions, and did its supplier then beat the group over the next five? Signed that
way, the supplier's next trade was +0.014% (above zero at 73 of 157 closes, p 0.42). The other way round (the
supplier's last five sessions, the customer's next five): +0.017% (76 of 157, p 0.75). Nothing, as C1b had
already found for report days.

**R1, the search works, and is needed even less.** At 3 layers one reading of the machine landed in the best
0.1% of mixes 1.3% of the time with the risk-only score and 2.4% at w 0.75, against 0.1% for a blind draw and
4.8% for Grover's rate. The best of 100 readings stood, in the middle case, at 0.05% of all mixes against 0.69%
for 100 blind tries (the picks actually drawn: 0.025% to 0.056%; the blind ones 0.6% to 0.8%). Greedy found the
exact best mix at 61% to 98% of closes, and an ordinary computer checked all 33,649 mixes in three thousandths
of a second.

**R2, the frozen angles carried over** for every score this time: one reading in the best 0.1% at 3 layers,
on the closes they were fitted on and then on the study's: 1.18% then 1.34% (risk only), 1.43% then 1.57%,
1.91% then 2.10%, 2.13% then 2.43%.

**R3, the score said less here than on the small caps.** Forecast risk agreed with the risk that followed at
+0.14 (above zero at 111 of 157 closes; the fifty small caps had +0.39): big, steady companies differ less
from each other in how much they move. The score did not agree with the trade that followed: -0.022 with risk
only (above zero at 72 of 157 closes), -0.011, +0.007, and +0.027 at w 0.75 (83 of 157, p 0.26). The risk-only
pick stood at 40% among all mixes in the risk that followed (0% is the calmest; on the small caps it stood at
19%) and at 49% in the trade (50% is the middle).

**R4, in dollars nothing separated the routine from holding the whole group.** Mean month-end from $500:

| the score | the routine | exact best mix | greedy | 100 blind tries | the smallest machine |
|---|---|---|---|---|---|
| w 0 (risk only) | $503.07 | $500.85 | $500.37 | $499.48 | $500.20 |
| w 0.25 | $502.68 | $503.56 | $503.51 | $505.32 | $500.52 |
| w 0.5 | $501.90 | $503.49 | $502.70 | $500.86 | $498.75 |
| w 0.75 | $502.07 | $502.43 | $502.30 | $504.98 | $500.31 |

The group held in equal parts: $502.42; the five highest readings $503.97; SPY held $507.52. The routine was
ahead of the group held in 17, 18, 19 and 19 of 34 months (p 0.30 to 0.57) and ahead of blind tries in 19, 15,
18 and 17: no difference. With twenty other seeds its mean month-end ran from $499.08 to $505.52 across the four
scores, as wide as the whole table. The group itself ended a study month $5 behind SPY on average.

**R5, a real machine.** 23 qubits for the stocks and 21 spare. IBM's compiler (Qiskit 2.6.3): three layers take
7,996 two-qubit gates where any two qubits can meet and 17,114 on a 10 x 12 square grid; one layer takes 3,244
and 6,609. IBM states 5,000 for its 120-qubit chip, with 7,500 aimed for by the end of 2026. So the smaller menu
brings the routine three times closer than the fifty did (53,155), and still not within reach: even one layer
on the grid is over today's stated limit.

**The choice** by the declared order: Q-w00, the risk-only score (mean $503.07, median $495.87, worst $470.01);
then Q-w25 $502.68, Q-w75 $502.07, Q-w50 $501.90. The best of four by 39 cents, and 65 cents above the group
held.

### The November run (2026-11-02 to 2026-11-30, 20 sessions, run once on 2026-12-15)

| open | sold | bought | place of the pick among all mixes |
|---|---|---|---|
| Nov 2 | | PG, PEP, CL, KR, SNX, $100.00 each | 0.068% |
| Nov 9 | PG $102.22, KR $101.53 | KMB, TSN, $100.14 each | 0.140% |
| Nov 16 | KMB $101.39 | PG $102.76 | 0.003% |
| Nov 23 | TSN $107.64 | KDP $101.38 | 0.169% |

Closes: $499.88, $494.91 (the lowest), $509.38, $503.75, $498.31; $506.90, $509.68, $510.90, $507.71, $511.10;
$521.98, $515.20, $513.86, $506.04, $507.27; $513.42, $513.35, $515.12, $517.93, $512.90. The floor was never
near.

**End: $512.65 from $500** (costs $0.91).

**R6, beside it** (the same sessions; not candidates): cash $500.00; **the group held in equal parts $512.88**;
SPY held $482.05; the exact best mix by the same score $518.40; greedy $518.40; the best of 100 blind tries
$523.31; the smallest machine $522.36; the five highest readings $508.22.

**After the fact** (hindsight, not a choice). The routine and the exact best mix by score: risk only $512.65
and $518.40; w 0.25 $513.93 and $518.73; w 0.5 $518.42 and $518.23; w 0.75 $506.45 and $496.39. The declared
candidate with twenty other seeds ended between $502.16 and $542.14 (the middle one $526.12, all twenty above
$500); 100 blind tries with the same seeds between $495.40 and $533.31 (the middle $520.42, 18 above $500). The
repair held: the table's line for the declared candidate is the run's own $512.65. Each of the group held alone
with $100: 15 of 23 rose, from Clorox $124.00, Campbell's $111.45 and Tyson $109.11 down to Keurig Dr Pepper
$94.58, Hasbro $94.32 and Mattel $91.29; Walmart $104.67, Amazon $106.37.

**What this does and does not show.** The month's gain was the group's, not the routine's. The market fell
(SPY held lost $18) and this group of food, soap and shop companies rose, as such companies often do when the
market falls; anyone holding all 23 ended at $512.88, and the routine's five ended 23 cents under that. 15 of
the 23 rose, so most picks of five made money that month, blind ones included (18 of 20 seeds). The agent had said before the run that
the group was a defensive one and that the right yardstick is the group held, not the earlier runs' small
caps: by that yardstick the routine added nothing, in November or in the 34 months before.

On the question asked, whether dependence between the companies gives the routine something to work with: it
did not show in prices. A company and the customer it names moved together no more than any two of the group;
what moves together is an industry, which needs no customer list to find; and one's move did not carry to the
other in the following week. Who sells to whom is a true fact about the businesses and is priced as it becomes
known, which is what C1a and C1b found on report days. The routine needs its score to say something about what
follows; here the score said less than on the small caps (risk +0.14 against +0.39) and nothing about direction.

What stays true from the seventh run: the search works as designed, an ordinary computer does it at once at
this size, and no real machine ran it. The group is a 2026 list (who names whom in the latest reports, among
companies listed today) used for 2024-2026, which flatters. One month is one draw, with one seed. Paper only:
nothing here places an order.

## November with short trades: two or three sessions a trade, about two a week (2026-12-15)

Asked for on 2026-12-15, after the eighth run: "Ok now we beed to trade like for short times like 2-3 days per
trade. And pick only the best we think are and will give largest results. So we will trade in small cap or mid cap.
You can do options or stocks. But maximising the peofits and with tolerable risk. So dont go placing 10 trades on
first day and nothing for whole month. Target quality but also quantity like 2 trades/week but good trades with
good profits expectations".

    python -m brain challenge9 data [--run]   # daily bars (open, high, low, close, volume) for the menu
    python -m brain challenge9 study          # the first declaration: 34 months to 2026-10
    python -m brain challenge9b study         # the second: the same with the pacing repaired
    python -m brain challenge9b run           # 2026-11-02 to 2026-11-30, once
    python -m brain challenge9b show | after | trades

**The answer first.** By the rules fixed beforehand the right amount of this trading was none: **$500.00, not
traded**. Seven ways of naming "the best stock tonight" were tried on 34 earlier months, each with a two- or
three-session hold and two sizes; none picked better than a blind draw from the same list on the same days, and
every one of the 28 ended a month under $500 on average. Two of them were run on November all the same, so the
trades can be seen: they would have ended at $478.31 and $464.68.

**The menu.** 940 stocks, none chosen by taste: the 510 small caps of `universe/us_small.json` (SEC ranks
1501-3000) and the 430 mid caps of the research list after its first 300 names (11 more stand in both lists and
count as small). A stock can be bought when the scan could read it, it costs $2 or more, it traded $2 million a
day, and its usual day is half a percent or more: about 890 at a close.

**The trader** (`brain/challenge9.py`). $500, nothing borrowed, only buying. After every close it may place one
order for the next open, and only while fewer than two trades would be open, so trades are spread through the
month. A trade is sold at the open two or three sessions later, or at its stop: two of the stock's usual days
under the entry (on a gap, at the open). A stock stopped out rests five sessions. Size: half the account (H), or
the amount at which a stop costs 2% of the account (R). No floor that ends the month, which is what the person
objected to: when the account is 10% down, new trades are half size until it is back within 5%.

**Seven ways to say "the best"**, each a score at the close, the highest first:

| setup | the best is | the idea |
|---|---|---|
| FALL | the largest three-session fall, in the stock's own usual moves | it bounces |
| CALM | the same, with no news-sized session among the three | a slide without news bounces |
| DROP | the largest news-sized one-day fall on heavy volume | bad news is overdone |
| RISE | the largest three-session rise | it keeps going |
| JUMP | the largest news-sized one-day rise on heavy volume | good news keeps going |
| HIGH | the strongest session that closed at a 60-session high | a breakout |
| LEARN | boosted trees on the fifth run's thirteen readings | whatever the past says |

A bar keeps quality: an order is placed only when the setup's best stock is better than its recent bests. 28
candidates (seven setups, two holds, two sizes). The order of choice: out if the worst study month ended under
$425; out under 1.5 trades a week or under 4 in some month (the person's "quantity"); then the highest mean
month-end; cash if that is not above $500. Beside each: the same trader on the same days buying a blind draw
from the menu (twenty seeds), which says what the choosing itself was worth.

**Options are left out.** The bank holds no past option prices and the data service's option history is a paid
plan (asked twice, refused twice). The fourth run could estimate index options from published volatility
indexes; single small and mid caps have none. A rule that cannot be studied blind cannot be chosen blind.

### Two declarations

**The first (c4a686a) answered cash for a reason that was partly my own design.** Its bar was the level a
setup's best stock cleared at 2 of 5 closes over the 250 closes before a month. The largest moves bunch in
results seasons, so the trades did too: FALL cleared its bar at 19 of 20 closes in February 2024 and at none of
21 in December 2024. Every candidate had a month with fewer than four trades and was out. Its study otherwise
said what the second one says: mean month-ends from $487.07 to $502.74 against $507.11 for the menu held; three
candidates above $500 (LEARN-3H $502.74, LEARN-3R $500.64, JUMP-2H $500.40), each failing a declared bar; no
setup ahead of its blind draws. That answer stands as recorded.

**The second (9b, `brain/challenge9b.py`, 3345a77) changed the pacing and nothing else**: the bar is set afresh
at every close (the level the best stock cleared at 12 of the 20 closes before), and no more than three buys in
any five sessions. Those three numbers were picked on counts alone, on the 15 months before the study: 1.76 to
2.32 trades a week, no month under four. It was drawn up after the first study's table had been seen; it changes
how often the trader trades, not what it picks. 56 candidates have now been looked at on the same months.

### What the second study said (34 months, 2024-01 to 2026-10; `research/challenge/study9b-2026-11.json`)

**N1, the pacing works.** 1.8 to 2.3 trades a week; eleven candidates pass both bars.

**N4, every one of the 28 lost on average.** Mean month-end from $500, the first five by the declared order and
the yardsticks:

| | mean month-end | worst month | trades a week | trades that made money | mean trade | blind draws, same days |
|---|---|---|---|---|---|---|
| LEARN-3H | $498.42 | $442.35 | 2.24 | 45% | +0.02% | $498.72 |
| LEARN-3R | $497.40 | $443.60 | 2.24 | 45% | +0.02% | $498.98 |
| LEARN-2R | $493.47 | $446.58 | 2.29 | 42% | -0.41% | $494.87 |
| CALM-2R | $493.42 | $431.46 | 2.17 | 48% | -0.38% | $496.52 |
| CALM-2H | $491.82 | $426.63 | 2.17 | 48% | -0.38% | $496.79 |
| the menu held | $507.11 | $465.07 | | | | |
| SPY held | $507.52 | $470.09 | | | | |
| IWM held | $506.26 | $456.97 | | | | |

The other 23 ran from $476.78 (HIGH-3H) to $496.25. No candidate's mean was above its blind draws'; the most
months ahead of them was 20 of 34 (FALL-2R, p 0.20).

**N2, the trades.** Across the setups a trade made money 34% to 48% of the time; the mean trade after costs ran
from -0.97% to +0.02%; a win averaged +2.2% to +5.2% and a loss -2.5% to -4.7%; 11% to 43% were stopped. The
pick stood at 42% to 62% among the day's stocks in the trade that followed, where 0% is the best of the day and
50% the middle: the middle. Against the menu's average trade over the same sessions it ran from -0.73% to
+0.27%, ahead in at most 17 of 34 months.

**N3, a higher score did not mean a better trade, with one small exception.** The rank agreement between a
setup's score and the trade that followed, at each close (0 is none): FALL +0.010 and +0.009 (above zero at 386
of 708 closes, p 0.01), CALM +0.010 and +0.008 (p 0.04, 0.02); RISE -0.008; HIGH -0.012 and -0.004; DROP and
JUMP nothing; LEARN -0.004 at two sessions and +0.019 at three (p 0.01, on the 290 closes where its scores
differed at all). So the everyday pullback is there, as item 16's note had it (+0.037 around reports), and it is
about a hundredth: far too small for one pick a day to carry after costs. These are readings, not declared
tests, and fourteen were read.

**N5, risk.** Worst months from $397.71 (RISE at size H) to $446.58. The worst single trade lost 37.7%: a stock
that opened far under its stop. A stop limits an ordinary loss, not a gap.

**LEARN is not a stock picker.** Found after the study and before November: its trees read mostly the market's
mood, which is the same for every stock, so at about two closes in three every stock had the same score and
"the best" was the first name on the list (of 114 sampled study trades 32 were GNTX, the list's first, 26 RDN,
17 SIG). The declaration had not said how ties are broken. It stands first by the order all the same.

**The choice** by the declared order: **CASH** (the first, LEARN-3H, at a mean $498.42, is not above $500).
Because the person asked to see trades, 9b's declaration runs the first by the order on November as a
demonstration; and since LEARN picks no stock, the first among the other six setups, CALM-2R, was added as a
second demonstration before November was read (16c75c3).

### The November run (2026-11-02 to 2026-11-30, 20 sessions, run once on 2026-12-15)

**End: $500.00, not traded.** Beside it: SPY held $482.05; IWM held $485.24; the menu held in equal parts
$487.67 (the small caps $483.07, the mid caps $493.11).

**Shown, not held: CALM-2R** (the largest quiet three-session fall; two sessions; a stop costs 2%):

| bought | stock | put in | sold | came back | |
|---|---|---|---|---|---|
| Nov 2 | DAN (small) | $207.42 | Nov 4 | $217.24 | +4.7% |
| Nov 3 | PLPC (small) | $155.65 | Nov 5 | $146.18 | -6.1% |
| Nov 4 | MPT (small) | $163.23 | Nov 5, stop | $151.37 | -7.3% |
| Nov 9 | PAA (mid) | $244.25 | Nov 10, stop | $237.11 | -2.9% |
| Nov 13 | AGNC (mid) | $240.68 | Nov 17 | $234.00 | -2.8% |
| Nov 16 | NHI (small) | $239.88 | Nov 16, stop | $231.50 | -3.5% |
| Nov 17 | FLO (small) | $163.25 | Nov 19 | $164.84 | +1.0% |
| Nov 20 | DLB (mid) | $233.94 | Nov 24 | $240.94 | +3.0% |
| Nov 24 | ASH (small) | $237.56 | Nov 27 | $240.99 | +1.5% |

Nine trades through the month, four made money, three stopped: **it would have ended at $478.31** (costs $4.06;
lowest close $462.93). The same trader buying blind draws on the same days ended between $449.96 and $532.63,
the middle one $498.74; 16 of 20 ended above it.

**Shown, not held: LEARN-3H**: ten trades (KLIC, FNMA, LOPE, TDW, CRK, KLIC, FNMA, CRK, CAR, DIOD), three made
money, six stopped; at half size from November 6: **it would have ended at $464.68** (costs $3.03; lowest close
$425.60). Its blind draws: $429.02 to $554.24, the middle one $481.27; 16 of 20 above it.

**After the fact** (hindsight, not a choice; `challenge9b after`, `challenge9 after`). With the repaired pacing
7 of the 28 ended November above $500: from $430.62 to $547.44, the middle one $473.10. The best, LEARN-2H at
$547.44 with nine winners in twelve, had a study mean of $489.09: a lucky month, not a find. With the first
declaration's bar 4 of 28 ended above $500 ($424.72 to $524.30, the middle one $464.59). Cash ended ahead of 21
and of 24 of the 28.

**What this shows.** The person asked for three things: short trades, only the best, about two a week. The
second and third pull against each other, and the study says why. Naming "the best stock tonight" from price
and volume, seven textbook ways, picked the day's middle; a blind draw did as well or better; and each trade
pays costs twice. So trading twice a week bought nothing that holding the list did not give ($507 a month in
the study), and gave up most of that by sitting in cash between trades and paying for each one. The one thing
that showed, the pullback after a fall, is real and about a hundredth in size: an edge for someone trading
hundreds of names at almost no cost, not for one pick. A stop keeps an ordinary loss small and does nothing on
a gap. This is the same finding as the repo's earlier tests of drift, fade and news (E1, E2, S2a, S2b, L1 all
FAILED), now for a trader with a stop and a clock.

What it does not show: that no short-term edge exists anywhere. It did not try options (no prices to study),
shorting, news read by a person, or intraday entries; the lists are of 2026 and hold only survivors, which if
anything flatters; 56 candidates on 34 months is a small search. A setup that worked would have to show first in
a declared test here, then on days not yet lived. One month is one draw. Paper only: nothing here places an
order.

## November, the short trades handed to the quantum routine: it searches every pattern (2026-12-15)

Asked for on 2026-12-15, after the ninth run answered cash: "Then give the task to quantum computer that we made
and tell it to find the best profit path or pattern or anything". Read as: the ninth run's trader, with the
choice of what to buy handed over. Nobody names a setup. The routine is given every pattern there is over
thirteen plain facts about a stock at a close and told to find the one whose trades made the most in the past
(`brain/challenge10.py`, `python -m brain challenge10 angles|counts|study|run|show|after|pattern|gross`). The
routine is the seventh run's, unchanged, simulated exactly on an ordinary computer. Nothing ran on a real
quantum computer.

**The answer: $546.42 from $500**, the first of these runs to trade and end ahead of cash without borrowing. It
has to be read with what stands beside it. One trade made it: the last one, bought on November 25 and up 27.3%
by the month's last close; the account stood at $480.84 the evening before. The same routine read with twenty
other seeds ended between $399.03 and $569.94, the middle one at $474.75. The pattern a perfect search would
have returned ended at $434.70. The pattern itself was an average one in November. It is one draw that came
out well, not a sign that the routine finds profit.

### What the routine was given

| fact (yes or no, read at the close) | share of yes |
|---|---|
| D1 it fell today; D2 it fell yesterday; D3 it fell the day before | 49% each |
| BIG today's move was 1.5 usual days or more | 11% |
| LOW it closed in the lower half of the day's range | 50% |
| U50 it is below its 50-session average | 48% |
| NEAR it is within 5% of its highest close of 250 sessions | 21% |
| M20 it is lower than 20 sessions ago | 48% |
| BUSY today's volume was 1.5 times its usual or more | 18% |
| THIN it trades less than the day's middle stock | 50% |
| WILD its usual day is larger than the day's middle stock's | 50% |
| SMALL it is on the small-cap list | 51% |
| MKT the market (SPY) fell today | 46% |

A pattern says for each fact: must be yes, must be no, or either. That makes 3^13 = 1,594,323 patterns, from
"any stock" to one exact combination; on a quantum computer two qubits a fact, 26 qubits. A pattern's past
profit is the mean, over the closes it had a fit at, of what its fitting stocks' trades made (bought at the next
open, sold two or three sessions on, cut at +-30%) after a round trip's costs, less what the average stock's
trade made from that close. Before each month the routine reads only trades that had ended before the month
began. A pattern is allowed when it had a fit at 60% of those closes or more. Two scores: MEAN (the past
profit) and SURE (the past profit less twice its doubt). The search is the seventh run's: every pattern equally
likely at the start, three layers that turn each pattern by its score and reflect, 100 readings, the best
allowed one kept for the month. At a close the trader buys the most traded stock that fits, if it is free: one
order a day, two trades open at most, two buys in any five sessions at most, the ninth run's stop, sizes and
costs. Eight candidates (MEAN or SURE, two or three sessions, H or R) and the ninth run's order of choice.

Beside every candidate ran: the truly best pattern (every pattern checked: what a perfect search returns), the
best of 100 blind tries, a blind draw from the whole menu on the same days, any fitting stock in place of the
most traded, and five scrambled histories, in which each close's trades are dealt out again among that close's
stocks so that no pattern can mean anything.

One number was picked on counts before declaring, on the twelve months of 2023 and with no trade's result read:
with patterns allowed at 40% of the closes the trader traded 1.4 to 1.7 times a week with months of three
trades, which the order's cadence bar would have thrown out (the ninth run's first mistake, caught this time);
at 60% it traded 1.8 to 2.0 times a week and no month had under five. Declared in 4e57281, with the angles.

### What the study said (34 months, 2024-01 to 2026-10; 3ec3966)

**Q1, the search works.** The routine's best of 100 readings stood at 0.03% of all patterns (0.025% to
0.034% across the four searches); 100 blind tries stood at 0.4% to 1.1%. One reading landed in the best 0.1% at
a rate of 1.7% to 2.7% (blind 0.1%; the plain quantum search's ceiling at three layers 4.8%). It never read the
truly best pattern (0 of 136 searches).

**Q2, the best pattern is not only luck.** Its past profit in the real history was +0.33% a trade (two
sessions) and +0.41% (three); in the scrambled histories the best pattern showed +0.08% and +0.19%. The real
one was above all five scrambles in every one of the searches (which share most of their history, so this is
one observation seen 34 times, not 34).

**Q3, the find does not last as a profit.** The routine's pattern, in the month it then traded: -0.21% a trade
for MEAN at two sessions (above zero in 15 of 34 months), +0.08% at three (16 of 34), -0.24% and -0.11% for
SURE. The truly best pattern by MEAN: +0.08% and +0.20% (16 of 34 and 18 of 32 months, p 0.70 and 0.30). None
passes.

**Q4, patterns do last, at about the size of their costs.** Across all 211,000 allowed patterns, past profit
and the profit of the month after agreed in rank by +0.16 (two sessions, above zero in 29 of 34 months) and
+0.13 (three, 28 of 34). But the 1,000 best by the past then made -0.09% and -0.02% a trade: less bad than the
-0.27% of all patterns, and still nothing after costs.

**Q5, it is not one pattern.** The routine kept a different pattern every month (34 of 34; it shared about
six of the thirteen answers with the month before's, where two unrelated patterns share about four). The truly
best pattern was steady: the same as the month before in 21 and 25 of 33 months.

**Q6 and Q7, dollars and cadence** (month-ends from $500, after costs):

| candidate | mean | middle | worst | best | trades a week | fewest in a month | trades that made money | blind draw, same days | any fitting stock | the truly best pattern |
|---|---|---|---|---|---|---|---|---|---|---|
| MEAN-3H | $511.61 | $511.58 | $431.07 | $626.32 | 1.84 | 5 | 56% | $500.75 | $502.62 | $496.45 |
| SURE-2H | $508.15 | $492.35 | $454.71 | $902.78 | 1.98 | 4 | 46% | $499.63 | $502.66 | $493.56 |
| MEAN-3R | $507.42 | $507.90 | $454.22 | $579.84 | 1.84 | 5 | 56% | $500.65 | $503.36 | $494.55 |
| MEAN-2R | $506.36 | $500.50 | $475.50 | $582.38 | 1.93 | 5 | 56% | $498.99 | $503.50 | $497.35 |
| MEAN-2H | $506.32 | $496.57 | $434.38 | $597.18 | 1.93 | 5 | 56% | $499.03 | $503.70 | $497.72 |
| SURE-2R | $498.27 | $495.49 | $468.50 | $539.42 | 1.98 | 4 | 46% | $497.59 | $499.73 | $496.82 |
| SURE-3R | $497.11 | $495.71 | $452.09 | $542.30 | 2.09 | 8 | 48% | $497.96 | $502.73 | $493.50 |
| SURE-3H | $495.62 | $491.21 | $422.13 | $571.85 | 2.09 | 8 | 48% | $497.91 | $504.82 | $491.64 |

The menu held ended a study month at $507.11, SPY at $507.52. So five candidates ended a month above $500 on
average and three of them a little above the menu held; MEAN-3H was ahead of its blind draws in 19 of 34 months
(p 0.30) and of the menu held in 18 of 34. Its pick stood at 47% among the day's stocks (50% is the middle);
its mean trade was +0.61%, its worst -24.9%; nine in ten of its picks were mid caps. Two things say the $511.61
is not the search's doing: the truly best pattern, which a better search returns, ended under cash with the same
trader ($496.45); and SURE-2H's mean rests on one month at $902.78 (without it, $496.19).

**The choice** by the declared order: **MEAN-3H** (seven of the eight passed both bars).

### The November run (2026-11-02 to 11-30, 20 sessions; run once, 942a17b)

The pattern the routine had read before November (seed 0; fixed in the study file): a mid cap that fell the day
before, moved 1.5 usual days or more today on 1.5 times its usual volume or more, is below its 50-session
average, more than 5% under its 250-session high and lower than 20 sessions ago, trades as much as the day's
middle stock or more and has a larger usual day than it. Its past: +0.25% a trade over 754 closes. It stood at
0.01% among all patterns; the truly best one (+0.44%) asks for a fall today and yesterday and for a less traded
stock.

| bought | stock | of how many that fit | sold | result |
|---|---|---|---|---|
| Nov 2 | CRS | 7 | Nov 5 | -0.2% |
| Nov 3 | SNX | 2 | Nov 6 | -2.5% |
| Nov 9 | WULF | 15 | Nov 12 | +9.9% |
| Nov 10 | CRS | 22 | Nov 13 | -1.5% |
| Nov 17 | WWD | 3 | Nov 20 | +6.3% |
| Nov 18 | FSLR | 2 | Nov 20 (stop) | -6.5% |
| Nov 24 | WULF | 14 | Nov 24 (stop, the same day) | -12.6% |
| Nov 25 | SMTC | 8 | Nov 30 (the month's last close) | +27.3% |

Eight trades, three made money, two stopped. **End: $546.42 from $500** (costs $2.04; lowest close $480.84, on
November 24). The last trade is Semtech in the week of its results: it closed at $86.46 on November 24 after a
17% fall, opened at $80.58 on the 25th (where the trader bought) and closed the month at $102.66. Those prices
were checked against a second source, which agrees on the open of the 25th and the close of the 30th.

Beside it, the same sessions: cash $500.00; SPY held $482.05; IWM held $485.24; the menu held $487.67; the
ninth run's demonstration $478.31; the truly best pattern with the same trader **$434.70**; the best of 100
blind tries' pattern $439.68; a blind draw from the menu on the same days $438.85 to $539.81 (the middle one
$495.23; none of the twenty above the run); any fitting stock in place of the most traded $434.33 to $575.61
(the middle one $501.63; three of twenty above the run).

After the fact (hindsight, `challenge10 after`): the eight candidates ended between $490.68 and $546.42 (four
above $500; the declared one first). The routine read with twenty other seeds, the same score and the same
trader: **$399.03 to $569.94, the middle one $474.75**; five of the twenty ended above $500, two above the run
and one level with it. The pattern itself, measured over all its fitting stocks, made -0.13% a trade in November and stood at 46%
among the patterns (the middle). The pattern November was best for (+4.5% a trade, a small cap that fell two
days running on heavy volume) had made 0.00% before.

Measured afterwards and not declared (`challenge10 gross`): Q4 with the costs left out of a trade's profit. A
pattern of stocks that are cheap to trade stays cheap to trade, which lasts and forecasts no price. Without the
costs the rank agreement falls from +0.16 and +0.13 to +0.07 and +0.08 (still above zero in 28 of 34 months),
and the 1,000 best patterns by the past then made +0.16% (two sessions) and +0.33% (three) a trade more than
the average stock, before costs. A round trip on these stocks costs 0.1% to 0.8%.

### A real machine

The reflect step is small: 26 qubits and one many-qubit gate. The step that turns each pattern by its score has
no short circuit. In the seventh run the score was a sum over pairs of qubits, a few gates a pair; here a
pattern's score is a backtest over about a million stock-days. The machine would have to be handed the table of
all 1,594,323 scores (about one three-qubit gate an entry and a layer, millions of gates against the 5,000 IBM
states; and whoever wrote the table already has the answer), or run the backtest inside itself for all patterns
at once, far beyond any machine built. What a quantum search saves is tries: about a thousand rounds in place
of 1.6 million checks. An ordinary computer does the 1.6 million in a few minutes.

**What this shows.** Told to find the best pattern, the search does its job: it lands in the best 0.03% in 100
readings. What it finds is real and small: after a fall on heavy volume a stock tends to do a little better
than the average stock over the next two or three sessions, about as much as it costs to trade it. That is the
same bounce the ninth run measured at a hundredth, found again by a search that was not told to look for it. It
is not a profit: the best patterns then made about nothing after costs, and the study's best candidate was not
apart from a blind draw. November's $546.42 came from one stock in the last three sessions.

**What it does not show.** That the routine can find profit, or that a quantum computer would help: the search
is not where the difficulty is (every pattern can be checked in minutes), and a better search (the truly best
pattern) ended lower, in the study and in November. The lists hold only companies still listed in 2026, which
flatters buying after a fall most of all: the stocks that fell and never came back are missing. The thirteen
facts were written by an agent that had seen the ninth run's results. The reading without costs was made
afterwards and is a lead for a declared test, not a finding. One month is one draw. Paper only: nothing here
places an order.

## November, the pattern search with some aid: facts and signs from the literature (2026-12-15)

Asked for on 2026-12-15, after the tenth run: "Now try giving some aid like some human nature, economics and
other literature. And see if it can do something better". Read as: the tenth run again with two kinds of aid.
The thirteen facts the routine searches over are no longer what a chart shows; they are thirteen effects the
research literature names, each with its story of why people or markets leave it there. And for each fact the
literature says which side is the good one for a buyer, so one arm of the search may only ask for that side, and
a third arm does not search at all and simply counts the facts on the literature's side
(`brain/challenge11.py`, `python -m brain challenge11 data|angles|counts|study|run|show|after|pattern`). The
trader, the menu of 940 small and mid caps, the costs, the routine and the order of choice are the tenth run's.
Simulated exactly on an ordinary computer; nothing ran on a real quantum computer.

**The answer: $489.15 from $500, and the aid did not make it better.** The bar for "better" was fixed before
the study: the first candidate had to end a study month above the tenth run's $511.61 on average and be ahead
of its own blind draws in more months than chance gives. It ended at $510.98 (the second condition held: 23 of
34 months, p 0.03, one candidate of twelve). More telling than the dollars: left free, the search asked for the
opposite of what the literature says on about two thirds of the facts it used; kept to the literature's side,
its best pattern was no better than the best pattern of a scrambled history; and the plain count of facts on
the literature's side said nothing about the next trade.

### What the routine was given

| fact (yes or no, read at the close) | the literature's good side | who | share of yes |
|---|---|---|---|
| **human nature** | | | |
| LOSER it fell a usual three-session move or more over the last three sessions | yes: people overreact and prices come back | De Bondt and Thaler 1985; Jegadeesh 1990; Lehmann 1990 | 12% |
| MOM it is higher than six months ago, the last month left out | yes: people underreact and winners keep winning | Jegadeesh and Titman 1993 | 60% |
| NEAR it is within 5% of its highest close of 250 sessions | yes: people anchor on the old high | George and Hwang 2004 | 23% |
| GAIN it is above the average price paid for it over 250 sessions | yes: holders sell winners early and keep losers (the disposition effect) | Shefrin and Statman 1985; Grinblatt and Han 2005 | 59% |
| LOTT its largest one-day rise of 20 sessions is above the day's middle stock's | no: people overpay for a small chance of a big win | Bali, Cakici and Whitelaw 2011 | 51% |
| BUSY today's volume was 1.5 times its usual or more | yes: a stock that catches the eye gains holders | Gervais, Kaniel and Mingelgrin 2001 (Barber and Odean 2008 read it the other way) | 18% |
| PEAD its last results, 1 to 60 sessions ago, were met by a rise | yes: people are slow to take in results | Bernard and Thomas 1989 | 47% |
| **economics and accounts** | | | |
| PROFIT it made a profit over the last twelve months | yes | Novy-Marx 2013; Fama and French 2015 | 85% |
| DILUTE its share count rose more than 5% in a year | no: companies sell shares when they are dear | Loughran and Ritter 1995; Pontiff and Woodgate 2008 | 10% |
| CHEAP its book value against its price is above the day's middle stock's | yes | Fama and French 1992 | 49% |
| IND its industry beat the market over the last five sessions | yes: news travels slowly through an industry | Moskowitz and Grinblatt 1999; Hou 2007 | 46% |
| **other market literature** | | | |
| SHORT the shares sold short, against all its shares, are above the day's middle stock's | no: short sellers are informed | Asquith, Pathak and Ritter 2005; Boehmer, Jones and Zhang 2008 | 50% |
| INSIDE its officers or directors bought on the open market in the last 63 sessions | yes | Lakonishok and Lee 2001 | 17% |

Each is read at the close from what was public by then: prices and volume from the bars, the accounts from
SEC filings as filed, short interest from FINRA's twice-monthly figures, insiders' purchases from Forms 4 (their
public role only), the industry from SEC industry codes (the sixth run's readings, `brain/wide.py`). The
insiders' trades of the 430 mid caps were collected for this run. A stock counts at a close when it can be
bought and its accounts, short interest and industry are known: 779 of 884 in the middle case on 2023, 791
over the study months.

**Three arms.** FREE: every pattern over the facts (yes, no or either: 1,594,323), so the search may also go
against the literature. LIT: only the 8,192 patterns that never go against it (for each fact, the literature's
side or either; 13 qubits in place of 26). SUM: no search; at a close the trader buys the stock with the most
facts on the literature's side (the most traded of them). Twelve candidates: three arms, two or three sessions,
half the account a trade (H) or the size at which a stop costs 2% (R).

**One change, picked on counts.** The tenth run allowed a pattern that any stock had fitted at 60% of the
closes. These facts move slowly, and that rule let through patterns one or two stocks fit for a while and then
leave: counted on 2023, with no trade's result read, the free arm traded 1.74 times a week with months of one
and two trades, which the order's cadence bar throws out. Asking for three fitting stocks still left a month
with one trade; asking for five, every arm traded 2.08 to 2.12 times a week and never fewer than 7 times in a
month. So a pattern here must have been fitted by five stocks or more at 60% of the closes. Declared in
23b36d5 with the angles (one reading in an arm's best 0.1%: 2.95% and 2.78%, against 0.10% blind).

### What the study said (34 months, 2024-01 to 2026-10; 4a67663)

**L1, each fact alone.** A trade's profit after costs against the average stock, on the literature's side
less the other side, and the months in which the literature's side was ahead:

| fact | held two sessions | months of 34 | held three sessions | months of 34 |
|---|---|---|---|---|
| LOSER | +0.05% | 23 (p 0.03) | +0.07% | 23 (p 0.03) |
| BUSY | +0.06% | 21 (p 0.11) | +0.08% | 23 (p 0.03) |
| GAIN | +0.02% | 22 (p 0.06) | +0.04% | 24 (p 0.01) |
| MOM | +0.01% | 18 | +0.03% | 18 |
| DILUTE | +0.00% | 17 | +0.02% | 16 |
| NEAR | -0.00% | 17 | -0.01% | 16 |
| PEAD | -0.01% | 15 | -0.01% | 16 |
| INSIDE | -0.04% | 11 | -0.05% | 15 |
| CHEAP | -0.05% | 13 | -0.04% | 16 |
| PROFIT | -0.06% | 15 | -0.08% | 16 |
| LOTT | -0.06% | 15 | -0.09% | 14 |
| IND | -0.06% | 15 | -0.09% | 16 |
| SHORT | -0.09% | 10 | -0.10% | 10 |

Three of thirteen leaned the literature's way, by a few hundredths of a percent a trade: the fall, the heavy
volume (the tenth run's bounce, found again) and standing above the average price paid. Four of 26 readings
have p under 0.05 where one or two would by chance. The rest leaned nowhere or the other way: the stocks sold
short the most did better than the others in 24 of 34 months, and the unprofitable, the lottery-like and the
stocks of lagging industries did a little better too. Every side of every fact lost against the average stock
after costs (-0.19% to -0.31% a trade): a round trip costs more than any of these gaps.

**L2, the count says nothing.** At a close, a stock with more facts on the literature's side did not make a
better trade: rank agreement +0.0008 (two sessions) and +0.0038 (three), where 0 is none.

**Q1, the search works.** The routine's best of 100 readings stood at 0.02% to 0.05% of the free arm's
patterns and at 0.01% to 0.02% of the guided arm's; blind tries at 0.5% to 1.0%. Among 8,192 patterns it read
the truly best one in 21 of 68 searches; among 1.6 million, never.

**Q2, the find against luck.** Free: the best pattern's past profit was +0.07% a trade (two sessions) and
+0.23% (three) against -0.09% and -0.04% in scrambled histories, above all five every time, as in the tenth
run but smaller (it had +0.33% and +0.41%). Guided: -0.16% and -0.13% against -0.17% and -0.13% scrambled; the
real one was above all five scrambles in 1 and 11 of 34 searches. Among the patterns the literature allows,
the best had lost money after costs, and no more could be found there than in a history where no pattern can
mean anything.

**Q3, the find does not last.** The routine's pattern in the month it traded: -0.05% and -0.30% a trade (free),
-0.14% and -0.14% (guided); the truly best pattern -0.24% and -0.21% (free), -0.20% and -0.08% (guided). None
was above zero in half the months.

**Q4, patterns last less than the chart patterns did.** Past profit against the month after, across an arm's
allowed patterns: rank agreement +0.054 and +0.013 (free; above zero in 22 and 16 of 34 months), +0.102 and
+0.037 (guided; 21 and 15 months). The tenth run's chart facts had +0.162 and +0.132 (29 and 28 months). The
best by the past then made -0.21% and -0.20% a trade (free, the 1,000 best) and -0.23% and -0.27% (guided, the
best hundredth), against -0.27% and -0.30% for all; the tenth run's 1,000 best had made -0.09% and -0.02%.

**Q5, left free it goes against the literature.** The free arm's truly best pattern asked for 5.9 and 6.4
facts, of them 3.9 and 4.1 on the side the literature calls bad; the routine's own patterns 6.8 and 6.7, of
them 4.8 and 4.6. The routine kept a different pattern every month; the truly best one was steady (the same
as the month before in 21 and 25 of 33 months, free; 23 and 26, guided).

**Q6 and Q7, dollars and cadence** (month-ends from $500, after costs):

| candidate | mean | middle | worst | best | trades a week | fewest in a month | trades that made money | blind draw, same days | months ahead of it | the truly best pattern |
|---|---|---|---|---|---|---|---|---|---|---|
| FREE-2H | $510.98 | $498.88 | $452.15 | $633.93 | 2.14 | 8 | 53% | $497.98 | 23 of 34 (p 0.03) | $499.77 |
| LIT-3H | $508.49 | $504.23 | $452.16 | $610.67 | 2.09 | 7 | 52% | $496.75 | 22 (p 0.06) | $505.83 |
| FREE-2R | $507.93 | $506.48 | $468.09 | $559.14 | 2.14 | 8 | 53% | $499.27 | 22 (p 0.06) | $500.80 |
| LIT-3R | $505.87 | $504.35 | $454.07 | $596.18 | 2.09 | 7 | 52% | $496.58 | 22 (p 0.06) | $505.12 |
| LIT-2H | $504.05 | $506.37 | $442.92 | $553.43 | 2.10 | 7 | 53% | $497.40 | 20 (p 0.20) | $499.25 |
| LIT-2R | $503.52 | $501.91 | $448.88 | $540.65 | 2.10 | 7 | 53% | $496.76 | 21 (p 0.11) | $499.55 |
| SUM-3H | $501.77 | $503.94 | $456.89 | $567.72 | 2.10 | 7 | 49% | $499.52 | 19 (p 0.30) | none |
| SUM-3R | $501.28 | $503.57 | $456.89 | $567.72 | 2.10 | 7 | 49% | $497.33 | 22 (p 0.06) | none |
| SUM-2H | $499.78 | $500.57 | $460.31 | $550.22 | 2.11 | 7 | 45% | $499.31 | 19 (p 0.30) | none |
| SUM-2R | $499.26 | $501.11 | $460.31 | $535.72 | 2.11 | 7 | 45% | $496.83 | 22 (p 0.06) | none |
| FREE-3R | $497.76 | $495.55 | $461.40 | $540.57 | 2.13 | 7 | 48% | $498.25 | 15 (p 0.80) | $494.70 |
| FREE-3H (out: worst month) | $496.30 | $490.09 | $418.45 | $611.22 | 2.13 | 7 | 48% | $497.70 | 15 (p 0.80) | $489.77 |

The menu held ended a study month at $507.11, SPY at $507.52, IWM at $506.26. FREE-2H was ahead of the menu
held in 18 of 34 months; its middle month ended under $500 and its mean rests on three months near $600
(without the best two, $504.13); the pattern of 100 blind tries did as well with the same trader ($509.08),
and the truly best pattern, which a better search returns, did not ($499.77). Its mean trade was +0.59%, its
worst -30.9%; its pick stood at 47% among the day's stocks (50% is the middle). The count's trader never lost
more than 6.2% on a trade and ended its months at about cash.

**B1, better than the tenth run?** No, by the bar fixed beforehand. The first candidate's mean month-end:
$510.98 against the tenth run's $511.61. Ahead of its blind draws in 23 of 34 months (p 0.03), which would
pass alone and is one of twelve candidates looked at. And the patterns themselves carried less from the past
to the next month than the chart patterns had (Q4).

**The choice** by the declared order: **FREE-2H** (eleven of the twelve passed both bars).

### The November run (2026-11-02 to 11-30, 20 sessions; run once, 54404fb)

The pattern the routine had read before November (seed 0; fixed in the study file): a stock that did not fall
a usual three-session move, is not higher than six months ago, is above the average price paid for it over 250
sessions, has more book value for its price than the middle stock, is in an industry that beat the market over
five sessions, and is sold short more than the middle stock. Three of its six answers go against the
literature. It stood at 0.05% among all patterns, and its past profit was -0.10% a trade over 1,136 closes: the
best of the routine's 100 readings had lost money after costs. (The truly best pattern had made +0.08%.)

| bought | stock | of how many that fit | sold | result |
|---|---|---|---|---|
| Nov 2 | RF | 23 | Nov 4 | +2.3% |
| Nov 3 | EVRG | 24 | Nov 4 (stop) | -2.5% |
| Nov 9 | RF | 25 | Nov 11 | -0.2% |
| Nov 10 | CAG | 14 | Nov 12 | -2.3% |
| Nov 16 | PTEN | 4 | Nov 17 (stop) | -7.1% |
| Nov 17 | CPB | 10 | Nov 19 | +2.4% |
| Nov 23 | PVH | 10 | Nov 25 | +2.2% |
| Nov 24 | EPR | 8 | Nov 27 | +1.1% |

Eight trades spread through the month, four made money, two stopped. **End: $489.15 from $500** (costs $2.68;
lowest close $478.04, on November 16). The one large loss, Patterson-UTI, was checked against a second source,
which agrees on the open of November 16 ($10.77) and the fall that followed.

Beside it, the same sessions: cash $500.00; SPY held $482.05; IWM held $485.24; the menu held $487.67; the
tenth run's own November $546.42; the free arm's truly best pattern with the same trader $559.55; the best of 100 blind tries'
pattern $478.08; a blind draw from the menu on the same days $469.39 to $560.83 (the middle one $497.33; 14 of
the twenty above the run); any fitting stock in place of the most traded $474.82 to $555.75 (the middle one
$505.27; 15 of twenty above the run).

After the fact (hindsight, `challenge11 after`): the twelve candidates ended between $473.37 and $520.27, five
above $500, the middle one at $491.83. The guided arm held three sessions was first (LIT-3H $520.27), the same
arm held two sessions last (LIT-2H $473.37); the count ended at $507.28 (two sessions) and $483.28 (three). The routine read with twenty other seeds, FREE-2H: $419.46 to $549.48, the middle one $495.02. The
declared pattern, over all its fitting stocks, made -0.15% a trade in November. The truly best pattern, which
lost to cash in the study, made +0.49% a trade and $559.55 this month: one month, the other way round.

### A real machine

Nothing changes from the tenth run for the free arm: 26 qubits, and a scoring step with no short circuit (a
pattern's score is a backtest). The guided arm needs 13 qubits and has 8,192 patterns, which an ordinary
computer lists in well under a second; a quantum search has nothing to save there.

**What this shows.** Handing the search the literature's facts and its signs did not make it trade better. At
two or three sessions, after costs, on these 940 stocks in 2024-2026, most of the famous effects pointed
nowhere or the wrong way; the three that pointed the literature's way (a fall, heavy volume, a price above
what holders paid) are small, and two of them are the tenth run's bounce again. A search kept to the
literature's side found nothing a scrambled history would not also give. A search left free preferred to bet
against the literature, and what it found lasted less than the plain chart patterns had. Adding the facts up
with their textbook signs, with no search at all, gave a trader that ended a month at cash.

**What it does not show.** That the literature is wrong. Those effects were measured over months, not two or
three sessions; on every listed stock, not on 940 survivors; in portfolios that buy one side and sell the
other, before costs; and many have faded since they were published (McLean and Pontiff 2016). The 34 months
were a time when heavily shorted and unprofitable stocks ran, which turns several signs round by itself. This
is the second run on the same months (20 candidates in the two), the facts were written by an agent that had
seen the tenth run, and FREE-2H's p of 0.03 is the best of twelve. November's $489.15 is one draw, as the
tenth run's $546.42 was. Paper only: nothing here places an order.
