# Our size forecasts against what the options charge (O2a-O2d)

Asked for on 2026-12-27, after a review of what the engine can and cannot do: "yes, load the free data and run the
test". The engine's one tested skill is size: how far a stock moves, not which way (W1 for any week, M1 across an
earnings report). Options are where size has a price. If our sizes are better than the options', that is an edge; if
the options already know, it is not.

```
python -m brain freedata pull          # copy the free databases (docs/FREEDATA.md; about 5 GB)
python -m brain freedata build         # as arrays, under var/free/
python -m brain optsize build          # past option pairs, and both forecasts at every close
python -m brain optiontest explore     # the four readings on 2019-2023 (records nothing)
python -m brain optiontest declare     # declare O2a-O2d; commit before the next step
python -m brain optiontest test        # once, on 2024-01..2026-09
```

## What is compared

**A pair** is a call and a put on one stock at the strike nearest its price, with the same expiry. Bought together they
pay however far the stock ends from that strike, up or down. So the price of the pair is the size of move the options
charge for.

- **Bought or sold at real quotes.** The buyer pays both asks, the seller takes both bids, and each pays about $0.65 a
  contract. No middle prices, except where a line says so.
- **Held to expiry** and settled on the stock's own close. The free quotes lose sight of a contract about half the time
  after it is bought, and which half may depend on how the stock moved, so no later quote is used.
- **Any week:** the week's last snapshot, the nearest expiry at least five sessions out (usually about ten), no earnings
  report due by last year's date. The forecast is W1's five-session size stretched to the expiry.
- **Across a report:** the last snapshot two to five sessions before the report session, the nearest expiry that lets
  the session after it trade. The forecast is M1's move plus the ordinary days around it. The report's date is taken as
  known: companies announce it weeks ahead.

A quote that is a little off by chance makes the pair look cheap *and* makes its return look good, with no skill at all.
So the two knowledge tests read cheap or dear off the stock's **next** expiry, whose quote has its own errors.

## What 2019-2023 said (the rules were chosen here)

Two million pairs, 256 weeks. Nothing later was looked at.

| | Options charged | We said | It paid | Forecast's extra knowledge | After costs, our picks |
|---|---|---|---|---|---|
| Any week | 5.7% | 5.4% | 5.6% | +0.027 (40 of 59 months) | -0.5% a pair |
| Across a report | 8.2% | 8.2% | 8.1% | +0.032 (36 of 55 months) | +0.1% a pair |

- **The options were priced about right.** On average they charged what the stocks then moved.
- **They also ranked the moves a little better than we did** (+0.35 against +0.33 any week, +0.31 against +0.29 across a
  report).
- **Our forecast still added a little,** and it is not just volatility: the 60-session volatility in W1's place added
  nothing (+0.003).
- **The buy-sell gap ate it.** At the middle of the quotes, buying the pairs we thought cheap and selling the ones we
  thought dear made about 3% each. At real quotes it made nothing. The gap is a median 21% of a pair's price; the
  tests keep to pairs under 25% (any-week money: under 10%).
- **Other cuts tried on these years:** longer expiries (15-30 and 30-45 sessions), tenths instead of fifths, gap limits
  from 5% up, and trading only when our size cleared the full cost by a margin. None made money reliably. The larger
  gains all sat in pairs whose gap was too wide to collect them.

## The four tests

| Test | Question | Reading |
|---|---|---|
| O2a | Any week: does W1 know something the price does not? | each week's rank correlation of forecast / price with payoff / price |
| O2b | Any week: does following W1 make money after costs? | buy the cheapest fifth, sell the dearest, at real quotes |
| O2c | Across a report: does M1 know something the price does not? | as O2a |
| O2d | Across a report: does following M1 make money after costs? | as O2b |

Each is averaged over calendar months. A test passes when the mean is above zero with p < 0.05, shuffled forecasts do
not pass, a forecast that knows the answer does, and Benjamini-Hochberg q < 0.10 holds across the whole ledger. The
test years are snapshots of 2024-01-01 to 2026-09-30, which no choice here has seen.

**Expected, stated before running:** O2a may pass, since the extra knowledge was small but steady. O2b should fail: the
rule made nothing on the years it was chosen on. O2c could go either way. O2d should fail.

## The result: all four FAIL (run once on 2026-12-27; `research/RESULTS.md`)

| | Options charged | We said | It paid | Forecast's extra knowledge | After costs, our picks | Verdict |
|---|---|---|---|---|---|---|
| Any week | 5.9% | 5.3% | 5.7% | -0.002, p 0.60 (O2a) | -5.9% a pair, up in 8 of 33 months (O2b) | FAIL, FAIL |
| Across a report | 8.9% | 8.1% | 8.8% | +0.005, p 0.40 (O2c) | -0.3% a pair, up in 13 of 33 months (O2d) | FAIL, FAIL |

- **The options already know what we know.** The little our forecast added on 2019-2023 was gone on 2024-2026.
- **The options are the better forecast of size.** They were closer to what the stocks then did (we ran about 8%
  low), and they ranked the stocks better: +0.37 against +0.33 any week, +0.32 against +0.26 across a report.
- **Even free trading would not have saved the weekly rule:** at the middle of the quotes, with no fee, the cheap side
  returned -4.0% and the dear side -0.6%.
- **Always buying or always selling lost too:** -4.0% and -3.2% a pair any week, -7.7% and -4.3% across a report. The gap
  is the house's share, and it takes it from both sides.
- **The data was as clean as before:** the call, the put and the stock's close agreed within 0.4% on the middle pair of
  each year, and 98% of the moves to expiry agreed with the bank's prices.

**After the fact, not declared** (`research/options/after_test.py`): in each of the three years the options ranked the
moves better than our forecasts. With every gap let in, the weekly forecast showed some knowledge (+0.026, 25 of 33
months), as on 2019-2023, but only in pairs too dear to trade: following it there lost 18% a pair in every one of 33
months. Across reports the cheap side looked good at the middle of the quotes (+8.6%), but read off another expiry's
quote the knowledge was not there (O2c): that gain is mostly the quotes' own errors.

**What it changes.** A size from W1 or M1 is still an honest size (W1a, M1a), and it is not a reason to buy or sell an
option. Where a stock has options, their price is the better guess of how far it will move. Using that price inside the
scan's ranges is the open idea; it would be a new model with its own test.

## What it leaves out

- **Companies bought or failed since.** The quotes include them (22% of pairs are of stocks not in the bank), but the
  bank has no filings for them, so W1 and M1 cannot be read. On 2019-2023 buying every such pair lost 20%.
- **Small companies.** The free quotes cover about 1,500 large, middle and smaller stocks.
- **Options expiring within a few days,** where a week's forecast would fit best: the free set starts about two weeks
  out for most stocks.
- **A better fill than the quote.** A patient trader sometimes pays less than the full gap. The middle-price line shows
  the most that could be worth.
- **The seller's risk.** A sold pair can lose many times what it took in, and needs money set aside. Dividends and
  early exercise are ignored.

A size is not a direction. Nothing here trades.
