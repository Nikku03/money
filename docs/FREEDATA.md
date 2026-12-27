# Free market history: option quotes, analysts' estimates, companies that are gone

Three things the bank lacked, found free on 2026-12-27 after a comparison of paid plans: a set of public databases kept
by one contributor on DoltHub (`post-no-preference/options`, `earnings`, `stocks`).

```
python -m brain freedata pull      # copy them, or bring the copies up to date (about 5 GB)
python -m brain freedata build     # as arrays: options by month, prices, splits, estimates
python -m brain freedata status
```

It needs the `dolt` program at `var/free/bin/dolt` (`freedata.py` names the release). Copying the databases is how the
site means them to be read in bulk; do not send its web query service many requests at once. Everything stays under
`var/free/`, outside git, and nothing of it is published.

| What | Covers | Checked |
|---|---|---|
| Option quotes: bid, ask, volatility | 2019-02 on; about 1,500 stocks (S&P 500, 400, 600) and sector funds; four expiries, the nearest one to three weeks out; weekly in 2019, three days a week to 2024, then every weekday | the call, put and strike agree with the stock's close within 0.2-0.4% on the middle pair of every year |
| Analysts' sales and earnings estimates | weekly since 2017-09; about 4,200 stocks a year | 24 of 24 recorded sales estimates within 1% |
| Daily closes, splits, dividends | 2011 on; 22,000 symbols, 8,700 of which no longer trade | on 98% of option pairs its move to expiry agrees with the bank's within 3% |

What to know before using it:

- **A snapshot dated on a weekend is Friday's close** (`freedata.session`).
- **Prices are as traded,** not adjusted for splits, which is what strikes need. The split table has a few wrong rows
  (Amazon's 2022 split appears twice).
- **Some quotes are stale.** `optsize` drops a pair whose call and put disagree with the stock's close by over 2%.
- **The report calendar in `earnings` shows final dates,** not what was known at the time.

**Licence:** CC BY-SA 4.0, the facts stated to be in the public domain. Credit: DoltHub, post-no-preference.
