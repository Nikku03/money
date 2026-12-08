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
python -m brain flash after     # what was looked at once the result was in (from the saved rows; not declared)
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

## Results (collected and measured on 2026-12-08)

The card as printed (`python -m brain flash show`):

```
Flash loans on Ethereum, 2026-12-01 to 2026-12-07 (public records; nothing traded)
  The week: 51,625 flash loans in 45,719 transactions, about 6,531 a day; $158.62 billion borrowed (tokens with a price).
  By lender: Morpho 39,368 ($147.15 billion); Aave V3 4,798 ($317.9 million); Balancer V2 4,072 ($279.5 million); a Morpho copy 2,963 ($6,633); another Aave V3 market 209 ($211.5 million); a Balancer V2 copy or Maker 176 ($10.66 billion); a Uniswap V3 pool 29 ($97,235); Aave V2 or a copy 10 ($3,322).
  Who borrows: 1,640 borrowing contracts. The busiest one made 9% of the transactions, the busiest five 21%, the busiest twenty 41%; 684 appeared once.
  Measured in full: 1 transaction in 12 (3,747; 0 could not be read).
  What they were for: closing someone's failing loan for the reward 4%; a borrower rearranging their own loan 16%; trading between exchanges (arbitrage and the like) 76%; something else 4%.
  Trades: 2,325 measured cleanly of 2,833 (411 had a token with no price, 97 moved their own money).
    The gain: $215,738 in the draw, about $2.6 million for the whole week.
    Who got it: the trader 60%, the block's builder 32%, burnt as gas 8%, the lender 0%.
    One trade: borrowed $3,773, gained $1.19, left the trader $0.06 (the middle one; one in ten left under -$0.39, one in ten over $4.21). 18% lost money after gas; 81% left under $1. Gas for one: $0.31.
    Who the traders are: 429 contracts, 335 of them ahead. The best one took 69% of what traders made, the best five 91%, the best ten 94%; the five busiest made 17% of the trades.
    Occasional traders (one or two trades in the draw): 276 contracts, 321 trades, $117,316 between them; 210 ahead.
  Liquidations: 127 measured cleanly of 154 (19 had a token with no price, 8 moved their own money).
    The gain: $859,075 in the draw, about $10.3 million for the whole week.
    Who got it: the trader 5%, the block's builder 93%, burnt as gas 2%, the lender 0%.
    One trade: borrowed $42,945, gained $620, left the trader $1.29 (the middle one; one in ten left under -$275, one in ten over $259). 37% lost money after gas; 49% left under $1. Gas for one: $54.26.
    Who the traders are: 57 contracts, 42 of them ahead. The best one took 52% of what traders made, the best five 90%, the best ten 95%; the five busiest made 30% of the trades.
    Occasional traders (one or two trades in the draw): 39 contracts, 45 trades, $44,327 between them; 27 ahead.
  After the fact (looked at once the result was in; not declared, so no figure above changes):
    Two transactions carry 56% of the trades' gain ($100,434 and $19,986); they paid the block's builder $0.41 and $0.80, which is not how a contested trade looks. They may be people taking their own money out through a contract the rules do not recognise.
    Without them: $95,319 in the draw, about $1.1 million for the week: the trader 10%, the block's builder 73%, burnt as gas 17%.
    Occasional traders without them: 274 contracts, 319 trades, -$3,077 between them; 208 ahead; the middle one $0.15.
    Regular traders (three or more trades in the draw): 153 contracts, 2,004 trades, $12,813 between them; 125 ahead; the middle one $3.23.
    A trade left its trader over $100 in 1.8% of cases and over $1,000 in 7 of 2,325. The clean trades borrowed $8.89 billion between them: $0.02 gained for each $1,000 borrowed.
    By day (ether at the start of the day; the trades' gain; the liquidations' gain): 12-01 $1,664, -$83.00, $0.00; 12-02 $1,664, -$665, $0.00; 12-03 $1,646, $33,068, $44,798; 12-04 $1,618, $133,465, $413,272; 12-05 $1,416, $48,745, $400,997; 12-06 $1,327, $2,149, $0.00; 12-07 $1,433, -$940, $8.00.
    Kept is valued at each day's opening price, and ether fell as much as 12% from one day's start to the next: gains held in ether on the falling days are valued up to that much too high.
  Not seen: attempts that failed and never reached the chain; a gain sent to a third address in the same
  transaction (counted as not kept); loans taken inside a pool with no event (Uniswap V2 and V4, Balancer V3).
  This counts what the winners won. It is not a forecast, and nothing here was or can be traded.
```

### In plain words

- **Flash loans are everywhere, and enormous on paper.** 51,625 in one week, $158.62 billion borrowed. That is
  the same money borrowed again and again for a few seconds each time. Morpho, which charges nothing, lent
  $147 billion of it.
- **What they are used for.** Three in four are trades between exchanges. One in six is a borrower rearranging
  their own loan (a convenience, not a profit). One in 25 is a liquidation: closing someone's failing loan for
  the reward.
- **The typical trade is tiny.** The middle one borrowed $3,773, gained $1.19 and left its trader 6 cents after
  gas. 81% left under $1 and 18% lost money. Across the clean trades, each $1,000 borrowed gained 2 cents.
- **Most of the gain does not stay with the trader.** By the declared rule the week's trades gained about
  $2.6 million and traders kept 60%. But over half of that is two transactions that paid the block's builder
  less than a dollar, which a contested trade never does; they look like people taking their own money out
  through a contract the rules do not recognise. Set apart (after the fact), the trades gained about
  $1.1 million and the traders kept a tenth of it: 73% went to the block's builder and 17% was burnt as gas.
- **Liquidations gain more, and the builder takes nearly all of it.** About $10.3 million in the week, 93% to
  the builder and 5% to the trader. Almost all of it came on December 4 and 5, when ether fell from $1,618 to
  $1,327.
- **Few win.** 429 trading contracts appear in the draw. The best five took 91% of what traders made. The
  occasional ones (one or two trades in the draw), without the two large transactions, lost $3,077 between
  them. The regulars (three or more) made $12,813 between 153 of them, the middle one $3.23.
- **The lenders earn nothing from it.** $4 of fees in the trading draw: the large lenders charge no fee.

So, to the question that started this ("can we use that?"): not through this project, which places no orders.
And the public record says what a person doing it alone would meet. The gains are real but they are auctioned:
whoever builds the block takes most of them, and what is left is cents a trade, earned by a few specialists who
trade hundreds of times a week with their own software. This is the winners' side only: lost races leave
nothing on the chain, and the cost of building and running such software is not in any figure here.

### Limits of this result

- **A 1-in-12 draw.** A figure "for the week" is the draw times 12. One large transaction moves it a great deal:
  the largest alone is 47% of the trades' gain.
- **Not a calm week.** Ether fell 18% between December 4 and 6. On the calm days (December 1, 2 and 7) the
  trades' total gain was slightly below zero: nearly all of the gain came in the storm.
- **Kept is valued at each day's opening price.** On the falling days a gain held in ether is valued up to 12%
  too high.
- **Left out:** 411 of the 2,833 trades in the draw (15%) held a token with no price on Aave's oracle, and 97
  moved their own money.
- **"Trading" is a wide box.** It is every flash-loan transaction with an exchange swap and no lending event the
  rules know; some of those are position moves on other protocols, not arbitrage.

The after-the-fact lines were looked at once the result was in. They are on the card under their own heading
and change no declared figure. A new week would be a new study with its own id; these rules are not edited.
