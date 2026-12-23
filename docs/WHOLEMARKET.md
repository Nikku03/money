# The whole market as one state (2026-12-23)

Asked for on 2026-12-23: "can we use our quantum computer simulation model along with this to cover whole market at
once, so we know what is happening in whole market and backtest it using this repo
https://github.com/mirkovicdev/HFTENGINE".

**In short.** Yes, the whole market fits in one state, and our simulator holds it exactly. It describes a day well. It
did not earn money on 2011-2023, so nothing was taken to 2024-2026. The repo named cannot test stocks.

## What was built (`research/wholemarket/`)

- `panel_build.py OUT_DIR SCAN_DATE`: every scan stock's daily prices since 2010 (local only, never committed).
- `market_run.py`: the backtest. Its rules are in its docstring, committed (71524ec) before the first run.
- `map_now.py`: tonight's market as one state, and the simulator holding it.
- A day is one list of 4,096 numbers, one place per stock: its last five sessions' move in its own usual moves. That is
  12 qubits. The simulator (`research/quantum/one_lib.py` of branch `claude/upbeat-johnson-ucoh17`, read, not merged)
  wrote tonight's 2,380 stocks in with an error of 7e-15, and read the likeness of two days as plain arithmetic does
  (0.2728 both ways). It took 4.7 seconds; plain arithmetic took 4 thousandths of one. The state is a way to look at
  all stocks at once. The quantum part adds no speed here and no information.

## The backtest, 2011-2023 (653 weeks, 1,135 to 2,047 stocks; `out/train_2011_2023.out`)

Decided at a close, bought at the next open, held five sessions, costs by how much each stock trades. $100 became:

| Rule | After costs | Before costs | Verdict |
| --- | --- | --- | --- |
| Hold SPY | $475 | | the bar |
| A: hold SPY only when the 25 most alike weeks were followed by a rise | $305 | | did not pass |
| B: the 50 stocks that did best after the 25 most alike weeks | $77 | $535 | did not pass |
| C: the 50 stocks left furthest behind the market's patterns | $137 | $1,319 | did not pass |
| Plain rule beside C: the 50 that fell most | $147 | $1,303 | shown for comparison |

- **C saw something real, and costs ate it.** Stocks left behind did a little better the next week (rank correlation
  +0.0088, t 4.0, 12 of 13 years). Trading 50 of them every week cost 0.35% a week. In stocks trading $20 million a day
  or more it still ended at $245, under SPY. The plain rule did as well, so the patterns added nothing to it.
- **D, storm warning:** the number of separate themes did not better a forecast of next week's typical move (t 0.3).
- By the rule fixed before the run, nothing is declared for 2024-2026.
- Flattered: companies bought or failed since are missing, which helps any rule that buys fallen stocks.
- `map_now.py` prints what SPY did after the weeks most like tonight, 2024-2026 included. That is a description; a
  later test of A would need weeks after 2026-12-23.

## HFTENGINE, read and run outside this repo

- It replays the order book of one Binance futures coin, minutes at a time. It has no stocks and needs every order-book
  change, which the bank does not hold for any stock. It shows no profit figure, by design.
- Built and run on its sample (five minutes of bitcoin, August 2024): 5,405 orders sent, 2,005 filled, $247,096 traded.
  Worked out here from its fills: -$23.35 before fees, and a further -$49.42 at an ordinary 0.02% fee.
- What was taken from it is its warning: count costs, delay and real fills. That is what decided the result above.
- Nothing of it is in this repo. Its `hftbacktest` part can connect to a live exchange; that was not used.
