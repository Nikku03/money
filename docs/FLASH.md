# Flash loans on paper

Asked for on 2026-12-08, after the $100 challenge with no borrowing: "what about flash loan, and can we do
that?", "but can we use that?", then "yes, build the paper study".

A flash loan is crypto borrowed with nothing put up, on the condition that it is paid back inside the same
blockchain transaction, seconds later. If it is not repaid, the whole transaction is undone. It cannot hold a
bet for a day; it only works for a gain that exists at that instant, such as the same coin priced differently on
two exchanges.

This repo places no orders, and a flash loan has no paper version: doing one is a real transaction with real
money. So the study does not try one. It reads what others did. Every flash loan leaves a public event on the
Ethereum chain, and the study counts a week of them: what they were used for, what the trades among them
gained, and who collected it.

```
python -m brain flash plan      # the rules, as fixed before any data
python -m brain flash collect   # every flash-loan event of the week (about 15 minutes, read-only)
python -m brain flash measure   # the fixed draw in full (about an hour and a half), then the card
python -m brain flash show      # the card again
```

## Where the data comes from

A public Ethereum endpoint (dRPC's keyless one), with read-only calls: the chain's event logs, a transaction's
receipt, its inner steps (the call trace) and a block's header. The engine identifies itself, sends about one
request a second and waits when told to slow down. It holds no key and no wallet and has no call that could
send anything. Prices come from the chain too: Aave V3's own price oracle, read at the first block of each day.

The raw rows stay under `var/flash/` (not in git). The summary in `research/flash/` carries counts and sums
only. **No address is published**: a trader is a contract address, and the study counts and ranks them without
naming one. The engine refuses to write a summary with an address or a transaction hash in it.

## The rules (fixed and committed before any gain was looked at: 68109a0)

- **The week.** 2026-12-01 to 2026-12-07 (UTC days), Ethereum mainnet: the last seven complete days before the
  ask. 50,249 blocks.
- **A flash loan** is one of five public events: Aave V3's and V2's `FlashLoan`, Balancer V2's (Maker's flash
  mint shares its signature), Morpho's, Uniswap V3's `Flash`. A loan taken inside a pool with no event of its
  own (Uniswap V2 and V4, Balancer V3) is not seen.
- **What a transaction was for**, by the other events in it, first match wins:
  1. a *liquidation*: a lending market's liquidation event (Aave, Morpho, Compound);
  2. *own loans*: a borrower moving a position (supply, withdraw, borrow, repay on Aave, Morpho, Compound, Euler);
  3. *trading*: none of those, and at least one exchange swap (Uniswap V2, V3, V4, PancakeSwap V3, Curve,
     Balancer V2 and V3);
  4. *other*.
- **The draw.** Every flash-loan event of the week is counted. The money is measured on a fixed 1-in-K draw of
  the week's transactions (K = the count divided by 4,000, rounded up; a transaction is in when its hash is a
  multiple of K), because each one costs more calls to a shared public endpoint.
- **The trader's own addresses**: the sender, the contract it called and every borrower the loan events name.
- **Kept** is what those addresses hold more of after the transaction than before: tokens (Transfer events;
  wrapped ether's Deposit and Withdrawal) and ether (the transaction's inner payments), in dollars at that day's
  oracle price. Gas is not in it.
- **The gain** of a trade is kept + what it paid the block's builder directly + the lender's fee. It splits
  four ways and the four add up: the **builder** (the tip in the gas price plus the direct payment), the
  **burn** (the base part of the gas price, destroyed by the network), the **lender** (the fee) and the
  **trader** (kept less all gas).
- **A clean trade** is a trading or liquidation transaction whose every token has a price and whose kept plus
  direct payment is at most a fifth of what it borrowed. A larger one moved its own money in or out, so its
  net is not a gain; it is counted apart.

The builder is whoever assembles the block. Traders bid for a place in it, and the bid is how the gain leaves
the trader's hands.

## What it cannot see

- **Attempts that failed.** A trader usually sends its transaction privately with the condition that it only
  lands if it works. A lost race leaves nothing on the chain. The study sees winners only.
- **A gain sent to a third address** in the same transaction counts as not kept, which understates the trader.
- **A trader who is also the builder** pays itself; the split shows that as the trader's.
- **Loans with no event** (above), and other chains.
- **What a newcomer would have won.** It shows what the winners won, which is the ceiling.

## Results

The week is being collected (started 2026-12-08 17:08Z). The results go here when the draw is measured.
