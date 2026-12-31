# Memory: where the work stands

Read this first in every session. It is the agent's notebook for this repo: what the person wants, what exists, what
was found, what is running and what is open. Details live in the files it points to; search them when needed.
Updated 2026-11-16 (three sessions in the memory bank; the diagnosis; step 2 tested and failed). The log of what happened, by date, is `memory/JOURNAL.md`.

## Keeping this alive

- This file is the always-read page of the memory bank (`docs/MEMORY.md`). The rest is searched:
  `python -m brain memory recall "..."` over every turn of the conversation since 2026-11-10 (the person's
  messages, replies, reasoning, tool calls and results, compaction summaries), the journal, kept facts, the docs,
  the research notes and the desk notes, ranked by words and by meaning (a small embedding model, `pip install
  fastembed`, approved by the person 2026-11-15). Start a session with `python -m brain memory start`.
- The talk holds three sessions (about 14,450 passages, every one embedded for search by meaning since
  2026-11-16). This one (`session_018E1bTF9g2P9K8brvhcocRv`, word for word since 2026-11-10,
  summaries before) and `session_01MSaQVTPoBwSsjdSBSk9kdd` ("Biological neuron game with dimensional
  connections", 2026-11-04 to 11-09, imported 2026-11-15). That one began with a game for grown neurons and became
  the self-improving paper traders F1-F5 (with memory and attention, "start the account from $1000", "don't
  cheat", "wire in all") and the weekly options checks V1/O1; it lives on branch `claude/sleepy-goldberg-2ma18z`
  and its scheduled tasks still run there. And `session_018ANuE3nDWJsR8htWjJDJhG` ("High variability trading ML
  model", 2026-07-29 to 10-21, 9,212 passages, 160 of the person's messages): where the trading work began ("a
  safe high variability trading ML model" following catalysts; moonshots of 10%+, about 5 trades a week; options;
  a Markov chain as a mass-emotion detector; trial results calendars). `memory recall` searches all three.
- Copies live in the Google Drive folder `money-brain memory`, one file per save, named with the date; the newest
  is current. One upload from here carries about 3 MB, so `save` writes larger files in parts. Newest full set
  (named `2026-12-09`): `MEMORY`, `JOURNAL`, `claims`, `notes`, `talk 2026-12-09
  1of3..3of3.jsonl.gz` and `vectors 2026-12-09 1of9..9of9.npz`, all uploaded by file reference. After a reset, download the newest `talk` and every `vectors`
  part of the same date and run `memory load --talk FILE ... --vectors FILE ...`; whatever has no vector is
  embedded again by `memory index` (about two hours for everything), and recall
  by words works meanwhile.
- After meaningful work: rewrite what changed here, add to `JOURNAL.md`, `memory save`, commit, push, upload.
- The local home's market data (2.7 GB of SEC data, 3.1 GB of prices) is public and rebuilt by commands
  (`memory status` lists them). Yahoo prices are never committed or uploaded.

## The person

- Not technical. Wants plain, short answers; says "in simple" when an answer is too dense.
  Said it again on 2026-12-08 after the Dec 7 midday report (themes, a table of seven stocks, eleven sources):
  a scheduled report should open with a handful of plain lines (what the market did, why, the big movers, what is
  unexplained) and keep the quoted lines and sources short below.
- Asks big, open goals ("make an all around mosaic") and expects them built, tested and running.
- Wants the honest result, including when an idea fails. Wants things to run by themselves (scheduled checks).
- The aim they stated (2026-11-13): use public information to find what only insiders know. Legal "mosaic"
  inference from public pieces only; no inside information, ever.
- Their email is private: never put it in a request, a file or a commit.

## Ground rules for this session's work

- Repo `Nikku03/money`, branch `claude/upbeat-turing-z9jk2b`. Commit and push there; no pull request unless asked.
  End commits with the attribution lines the session gives.
- `export SEC_USER_AGENT="money-brain research admin@example.com"` (generic; never the person's email).
- Everything is paper. Declare a test and commit it before running it; never edit a declared test. Record any call
  to the person (`predict add`, or a desk note's calls) before its outcome.
- Size calls only when they disagree with what the options already price (promised 2026-11-13: repeating the
  options' priced move is no surprise).
- `CLAUDE.md` holds the full rules; `docs/` explains each part.

## What exists (one line each; the doc has the rest)

| Part | Command | Doc |
|---|---|---|
| Bank of public facts | `ingest`, `brief`, `note` | `README.md` |
| Weekly ranges W1 + 20%-day chance S1 for ~2,450 stocks | `scan run --refresh --record` | `docs/SCAN.md` |
| Between-scan checks with "why it moved" | `scan watch --record` | `docs/SCAN.md` |
| Earnings move size M1 against options | `moves predict`, `earnings radar` | `docs/MOVES.md` |
| Shock radar S1; S3 with earnings habit | `shocks radar`, `catalysts fit` | `docs/SHOCKS.md` |
| Desk: case file + reasoned note held to rules | `desk build`, `desk note`, `desk score` | `docs/DESK.md` |
| Partners, drivers, stories (connections) | used by the desk | `brain/connect.py` |
| Mosaic: share sale, late accounts, cuts | `mosaic read`, `mosaic show`, `mosaic radar --record`, `mosaic score` | `docs/MOSAIC.md` |
| Trader replays | `scan trader [--one-trade]` | `research/SCAN-TRADER-2026-11.md` |
| Memory bank: recall anything said or done | `memory start`, `memory recall`, `memory remember`, `memory save`, `memory load` | `docs/MEMORY.md` |
| Earnings: what was expected before a report, the past like it, what followed and why | `expect build/show/radar/record/score`, `earntest` | `docs/EARNINGS.md` |
| Promises: what a company said it would deliver (revenue guidance) and whether it did | `releases --broad/--band`, `promises build/show`, `promisetest` | `docs/PROMISES.md` |
| Spiking neurons (side project, not the market): hand-wired Pong/Catch/Runner, school; cells lif/izh/hh | `neurons play/catch/run --cells`, `neurons ladder`, `neurons exchange`, `neurons train [--no-delays]` | `docs/NEURONS.md` |

## What was found (verdicts in `research/RESULTS.md`)

- **PASS (sizes and events):** W1a, W1b, W1c (the weekly ranges hold their odds); S1a (shock radar ranks
  surprises); M1a (earnings move size); P1a, P2a, P3a (the mosaic sees share sales, late accounts and cuts coming,
  better than each company's habit, and calibrated).
- **PASS, the first on which way (2026-11-25): X1a.** The further a stock runs into its results report, the more
  often it falls on the report session (2024-2026 monthly rank IC +0.029, p 0.003, q 0.013). The typical reaction,
  not the average: the fifth that ran up most rose 49% of the time, median -0.13%, mean +0.49% on big winners. A
  tilt in the odds, not a trade. After the fact it is mostly the everyday pullback: ordinary days of the same
  stocks showed +0.037 on 2024-2026 (report days +0.029). X1b habit, X1c analogs, X1d week after, X1f score
  (p 0.052) FAILED.
- **FAIL (every direction test):** H1-H8 (momentum, value, insider buying, earnings surprise), L1 (cause → effect
  links next month), E1/E2 (news drift), S2a/S2b (fade after a jump), S3a (calibration), P1b-P3b (mosaic-flagged
  stocks did not lag). No test of which way a stock goes has passed.
- **FAIL (2026-11-26/27), more direction tests:** C1a, C1b (a customer's results and its supplier's stock),
  G2c, G2d (the week after a release), G3a (what a promise asks for, against the report day that delivers it:
  +0.038 on 2024-2026, p 0.115). 71 verdicts in the ledger, 11 PASS.
- **The price knows (2011-2023, not declared):** before a report the stock's own run says how the delivery
  will come against the habit (+0.15) and says nothing about the report session. The market is ahead of the
  report; what is public is in the price.
- **Exploratory, not declared:** partners' results and late reports say almost nothing about a stock's own report
  (`research/MOSAIC-2026-11.md`); smart-money footprints (politicians, 13D copying, volume) did not pay
  (`research/HISTORY-SMART-MONEY-2026-11.md`, `research/PRECURSORS-2026-11.md`); dynamic trading and trading less
  did not beat a fixed weekly reading (`research/SCAN-TRADER-2026-11.md`).
- **Options:** my size calls on NVDA, AMD, DELL matched what options already priced: no edge.

## The diagnosis (2026-11-16, `research/POSTMORTEM-2026-11.md`)

Asked: "why do we keep failing and how do we make it the best strategy?" Read all three sessions. About seventy
ideas run to a verdict; the eight that passed are all about size or which filing comes; every direction or profit
test failed. Five causes: (1) the question itself, direction of liquid stocks from public news; (2) the bet is
priced too (options, spreads and binary odds charge what we know; costs take the rest); (3) each win was an
artifact (survivor lists, look-ahead, small samples, best-of-many, no costs); (4) hunting where odds are worst
(moonshots, the most volatile stocks, weekly options); (5) hopping between ideas before any forward test matures.
What survived: sizes, events, "boring beats exciting", buying after fear spikes, expensive stocks reversing into
earnings (55.5%, weak), size forecast against option prices (V1/O1 running), and one researched drug readout
entered before it (KOD +174%, n=1). Best design: index core; tilt only with what held, declared once against SPY;
size engine for risk and option choice; one specialist line of binary events entered before, small and many; one
idea at a time, checked against the memory bank first.

## Step 2 tested (2026-11-16, `docs/TILT.md`): both FAILED

- The person said "start with step 2". Declared once each and run: T1a, the quality tilt (profitable, not diluting,
  calm, near its high; top third of the 500 largest by market value known each month) lost to its own list on
  2019-2026 (-0.095% a month, p 0.85) after winning on 2011-2018 (p 0.006). T1b, SPY at 100% for 13 weeks after a
  VIX spike (1.25x its 63-day mean) and 70% otherwise, lost on 1993-2010, never looked at before (p 0.88); it won
  only on 2011-2026, the years the lesson came from. Neither beat SPY (2019-2026: SPY +15.8% a year; the best
  variant, the index by market value without its bottom third, +15.6%).
- "Boring beats exciting" and "buy after fear" were features of their era. What is left of the plan: index core,
  size engine, the binary-event line, forward records. One lead, not a finding: "not diluting" alone +0.17% a
  month (p 0.001), one of four traits looked at after the run; it needs its own forward test.
- Known gap in our lists: companies with several share classes (Berkshire, Visa, Alphabet before its count is read)
  get no market value, and Exxon's accounts are never read, so a list by market value is not the S&P 500.

## Running now

- Scheduled tasks firing into this session (New York time, weekdays): `trig_01Jzn1R7gdNyBDpUPN1rnxWo` 8:07 before
  the open; `trig_01Bdk1YEDujykdhnHVkEYCTG` 12:13 midday; `trig_01UzoxK1NLyqQyoZUu1nmgRK` 22:23 after the close.
  Each runs the scan or the check, builds the desk's case file and writes a reasoned note.
- Two other scheduled tasks belong to another branch (`claude/sleepy-goldberg-2ma18z`: V1/O1 weekly, F1-F5
  daily). Do not touch them.

## Open records (judged later; quote their score commands before claiming anything)

- Desk calls (`research/desk_calls.jsonl`), due 2026-11-20: NVDA moves 7.5%+ (chance 0.50), AMD 9%+ (0.42),
  DELL 9.5%+ (0.40). `desk score`.
- Mosaic calls (`research/mosaic_calls.jsonl`): 75, the top 25 of each picture at the close of 2026-11-13, judged
  after 20 sessions (mid-December). `mosaic score`.
- Against the analysts (`research/against_calls.jsonl`): the person asked 2026-11-27 "ok, track it and tell me
  after the reports". 9 lines recorded 2026-11-27 morning (BOX, OKTA, NTAP, ZS, FIVE, VEEV, LULU, AVGO, PLAB), more
  that evening and on Nov 28 (reporters Nov 30-Dec 17 with an open promise and a habit). Scheduled tasks fire into
  this session: `trig_01UaQT7NqEhRekAZsLthoGKc` Nov 28 15:07Z (fetch and record ADBE, PL, JBL, MU and any missed);
  readouts `trig_01KqTfqo9a7BV2DbiGyYn4K1` Dec 4 21:47Z, `trig_017xyVhRi6R3VesPZshHrHwM` Dec 11 21:47Z,
  `trig_01XPfpqjAH9qnMberV6vTmEM` Dec 18 21:47Z. Judging needs the quarter's accounts in the bank: `brain ingest T
  --skip filings news prices` per ticker, then `promises build` with NO tickers (with tickers it overwrites the
  library), then `against score`. Accounts reach the bank 0-15 days after a release; until then compare with the
  release's revenue by hand, labelled.
  Readout 1 (Dec 4, reports Nov 30-Dec 3): judged 13, void 1; the habit closer in 62% (8 of 13), median miss
  1.23% against the analysts' 1.55%; says nothing under 30. Zscaler void: it had reported on Nov 23, before the
  line was written (my error). Before `against add`, check EDGAR for an 8-K item 2.02 since the quarter's end.
  Veeva, UiPath, Samsara by hand: the habit closer in all three (official judging waits for the library).
- S1 calls (`research/s1_calls.jsonl`, 27), predictions (`research/predictions.jsonl`, 31), M1 calls (99).

## The neuron ladder (2026-11-20, at the person's request; `docs/NEURONS.md`)

- The person shared He et al. 2024 (Nat Comput Sci, doi 10.1038/s43588-024-00674-9: rich Hodgkin-Huxley cells
  vs more simple LIF cells) and asked to compare it with "our brain model" (the spiking circuits, not the
  market), then to "add the missing parts but keep the good things". Brought `brain/neurons` over from
  `claude/sleepy-goldberg-2ma18z` unchanged and added HH and LIF cells beside Izhikevich (default; every old
  result reproduces exactly), an exchange-rate measurement and timing-task training.
- Found: HH caught 87% in hand-wired Catch (Izh 75%, LIF 28%); Izh alone has Runner at 0 crashes (wiring tuned
  on it). Copying one HH cell: LIF x1 0.34, Izh 0.47, LIF x2 0.53, x4 0.50, x8 0.53 (Gamma); none close.
  Trained on timing: HH and LIF need the same number of cells (n=4: 86%/89%), Izh a few points behind;
  trained delays add 0-5 points for every cell. HH costs 5-10x CPU. The paper's claim did not show up here.

## The pond and its ripples (2026-11-22, at the person's request; `docs/RIPPLES.md`)

- The person's picture: news is a stone in a pond, its wave travels, hits or is absorbed, waves interfere. Built
  `brain/ripple.py` (joint reading of the day's stones on a year of market-adjusted returns, calibrated KAPPA 0.24 on
  2012-2016) and `ripple map`; declared R1a-R1d (78f4283) and ran them once on 2024-2026.
- Result: on the day a wave reaches one ring (first ring 0.747 usual days against 0.593 on dry land) and is mostly
  absorbed (58% absorbed, 42% felt, 0.06% a hit). After the day: R1b (size) FAIL on controls (the day's storm cut the
  error 1.02%, where waves went 0.06%), R1c (direction) FAIL, R1d (interference) FAIL.
- Then asked to "adjust the strategy to how market works". Measured on 2011-2023 only (`research/ripples/`): quiet
  stocks catch waves overnight, nothing after the next open; no weekly busy-to-quiet flow (IC +0.003); earnings
  read-through priced on the day (later +0.005, small over-reaction -0.006); storm widening fixes W1 on 2011-2023 but
  W1 was already calibrated across storms on 2024-2026 (after the fact), so not adopted. Map now shows the day's storm
  and stocks that moved against their waves (own news likely).
- The person said "test it": forward test R2a-R2c declared 2026-11-22 (96b1e39), recorder `brain/againstwave.py`,
  record `research/ripple_calls.jsonl`; first reading 2026-11-20 (36 stocks against their waves, 2 with news).
  Judged once at 30 weekly readings (about June 2027) with `python -m brain againsttest test`.
- STANDING STEP: at every after-close check, after `scan run --refresh --record`, run `python -m brain ripple record`
  and commit research/ripple_calls.jsonl (a reading must be written before the next session closes; the before-open
  check is the backup slot). Adding it to the after-close task's prompt was refused by the permission check
  (2026-11-22), so it is done by hand until the person allows update_trigger.

## Attention (2026-11-23, at the person's request: "give the brain attention"; `docs/ATTENTION.md`)

- `python -m brain attention` after `desk build`: scores movers, against-the-wave stocks and watched stocks on seven
  fixed-weight parts (softmax), halves stray prints (one or two distinct prices since the close), and digs into the
  top six (filings, stories under web rules, memory recall, the pond). Focus kept in `research/attention/`.
- STANDING STEP: at every check, run `python -m brain attention` after `desk build` and start the note from it.

## Earnings: expected and what followed (2026-11-25, at the person's request; `docs/EARNINGS.md`)

- The person: "to predict the future of something, you need to know the past and present, not just what but how and
  why too", then "start with earnings reports and do all the things and test overnight".
- Built `brain/episodes.py` (107,583 reports since 2011, four universes; setup at the close before: run5/21/63 in
  usual moves, hi52, med8, mean8, up8, vix, spy21; r1, car3, post5, post21; a fixed name: priced in, relief,
  confirmed, capitulation, surprise up/down, no reaction), `brain/expect.py` (card, radar, forward record
  `research/earn_calls.jsonl`, an `[e:TICKER]` case-file line), `brain/research/earntest.py` (X1a-X1f).
- TRAIN 2011-2023 exploration logs in `research/earnings/`. The season so far (same-industry reports before) showed
  nothing on TRAIN; not declared. No past release text in the bank (lost in a reset); expectations are price-based.
- Declared and run once on 2026-11-25: X1a PASS; X1b, X1c, X1d, X1f FAIL; X1e reported.
- First forward record: Deere (DE) before its report of 2026-11-25. STANDING STEP to propose: at each after-close
  check, `expect radar --report <next session>` and record the confirmed reporters (`expect record`).
  Run it for the session after next as well (`--confirmed --record`): companies that report after tomorrow's
  close belong to the session after, and on Dec 3 all nine of them (Veeva, UiPath, SentinelOne ...) were already
  out by the after-close check, so none was recorded before its report.

## Promises: said and delivered (2026-11-25, at the person's request; `docs/PROMISES.md`)

- The person's direction: know each company in and out (how it works, what it promised, what it needs, who it
  trades with, its dates) to judge whether it can deliver and how far the stock moves. They said yes to starting
  with the promise-keeping record.
- Reader 3 (`brain/sources/releases.py`) keeps each release's forward-looking passages. All 741 research-universe
  companies were re-read from SEC on 2026-11-25 (31,996 releases). `brain/promises.py` reads revenue guidance in
  dollars by fixed rules and holds it against revenue as first reported: 5,576 promises of 266 companies.
- The habit = the median surprise of a company's last four quarterly deliveries, the latest included (chosen on
  TRAIN: `research/promises/explore_habit_train.log`). Ranges around it: BAND68 (-3.5%, +3.0%), BAND90 (±8.1%).
- Declared and run once on 2026-11-25: **G1a PASS** (the habit carries to the next promise: +0.474, 11 of 11
  seasons, p 0.0007, q 0.003; delivery a median 1.43% from the habit-moved midpoint against 2.41% from the
  midpoint). G1b reported (same day): less than its habit -2.04% (40% rose), more +2.35%; year's promise cut -3.70%,
  raised +3.29%; delivered inside its range -0.23%.
- About deliveries, not the stock. Not declared (nothing on TRAIN): the record against the reaction on the day the
  quarter is reported. HELD BACK for a later id (too few 2024-2026 cases in this universe): the stretch against
  the delivery (TRAIN +0.071), the change of the year's promise against the next five sessions (TRAIN +0.054).
- Coverage: 106 of 741 companies made a quarterly dollar revenue promise on 2024-2026; 2% mismatches not graded.
- Seen on TRAIN (broad), new on 2026-11-26: after taking the habit out, a promise that asks for MORE delivered
  more, not less (minus the stretch against the surprise less the habit: -0.133, t -5.0, 6 of 30 seasons
  positive). The raw +0.071 came from the habit (big beaters guide low). So "asks for more, falls short" is not
  what the old years show.
- Every universe's releases are re-read with reader 3 as of 2026-11-26 (broad 741, small 510, micro 332, newer
  listings 965; the newer listings in four batches sized to finish inside the two-hour limit). The library
  (`promises build`): 19,547 promises of 1,016 companies.
- TRAIN on the three other universes (`research/promises/explore_bands_train.log`): 3,993 quarterly promises of
  405 companies; small and micro miss their own range about twice as often as large companies (16-18% against
  8.9%); the habit +0.351 (40 of 40 seasons); beyond the habit a promise that asks for more was beaten by more
  (+0.150), so the first "less is better" reading came from the habit itself.
- **G2a-G2d**, declared and run once on 2026-11-26 (`brain/research/promisetest2.py`; 1,796 companies of the
  small, micro and newer-listing universes; the research universe left out because G1b had printed its week
  after a release): **G2a PASS** (the habit carries: +0.486, 11 of 11 seasons, 1,357 promises of 299
  companies, p 0.0006, q 0.003; delivery a median 1.37% from the habit-moved midpoint against 2.34%).
  **G2b FAIL** (the stretch beyond the habit +0.096, p 0.031, q 0.12: the sign held, not past the bar).
  **G2c FAIL** (the five sessions after a release against the delivery less the habit: -0.000). **G2d FAIL**
  (against the change in the year's promise: +0.034, p 0.11; after a cut -0.92%, after a raise +0.31%).
  So the habit is the one promise finding, now on two sets of companies; the stock after a release follows
  nothing tested. The card and the desk line quote all five verdicts. 70 verdicts in the ledger, 11 PASS.
- Sized, not built (`research/promises/survey_forms.log`, loose patterns, an upper bound, 2024-2026): 199 of 741
  companies gave a dollar revenue promise; 215 others gave revenue growth in percent; 262 others gave EPS; with
  all three at most 523 of 741. EPS guidance is mostly adjusted EPS, which the accounts do not hold: its
  delivery would have to be read from the next release.
- The desk's case file now carries `[g:TICKER]` for a reporting mover (first live use: the next check with
  reporters). `promisetest` does not pin `research/run.py`.

## Ahead of whom? Analysts, the price, and G3a (2026-11-27; `docs/PROMISES.md`)

The person, 2026-11-27: "i want it to be ahead of everyone and not just ahead, but oppotunistic and accurate".

- **Against the analysts (a trial, not a test).** The Alpha Vantage connector's `EARNINGS_ESTIMATES` gives
  analysts' revenue and EPS estimates per fiscal quarter back to 2017 (a free key: 25 requests a day, one a
  second; each answer is about 12,000 tokens, so fetch through a fresh subagent that writes
  `var/consensus/full/TICKER.json`). On 11 companies and 214 quarters ending by 2023: analysts sit +0.21% above
  the company's midpoint (they repeat it), the habit says +2.12%, revenue beat the analysts in 81%; median miss
  1.88% for the analysts against 1.36% for the midpoint moved by the habit; the habit's guess was closer in 62%.
  The report session followed the delivery against the habit (+0.31) a little better than the beat against the
  analysts (+0.28), and a beat the habit foresaw brought nothing (-0.07). Ahead of the analysts is not ahead of
  the price. `research/promises/trial_analysts_train.py`.
- **What warns of a broken habit (2011-2023, `research/promises/explore_break_train.py`).** Twelve things known
  before a report. The stock's run says how the delivery comes against the habit and nothing about the session
  (priced). The season so far: priced. One lead on the session: the stretch (+0.061, t +4.2).
- **G3a FAIL (declared and run 2026-11-27, `brain/research/promisetest3.py`).** The stretch against the report
  session that delivers the promise, the four universes, 2024-01..2026-09: +0.038, 8 of 11 seasons, p 0.115,
  q 0.31. The third asking for least -0.57% (46% rose), the middle +1.20%, the most +0.90%. Not a finding.
- **The forward record (`brain/against.py`, `research/against_calls.jsonl`).** `against add TICKER --analysts X
  --report D` before a report; `against score` after `promises build`; under 30 judged lines it says nothing.
  Recorded 2026-11-27: BOX, OKTA, NTAP (Dec 1), ZS, FIVE (Dec 2), VEEV (Dec 3), LULU (Dec 8), AVGO, PLAB (Dec 9).
  OXM and ZUMZ had no report date yet; their estimates are in `var/consensus/full`. Each week: fetch the
  estimates of the companies about to report that have an open promise and a habit, and record them.
- **The second guess, G4a PASS (2026-11-28; `brain/research/promisetest4.py`, `promises.guess2`).** The person
  asked "how can we make it better?". On 2011-2023 a large habit overshoots (over 8%: delivered under the habit's
  guess 85% of the time) and the fixed ranges misfit steady and erratic companies. The second guess: delivery =
  +1.0% + 0.50 x habit; ranges by the company's own spread (`BAND2`). On 2024-2026: mean miss 2.33% against 2.48%,
  11 of 11 seasons, p 0.0009, q 0.004; over 8% habits 3.46% against 4.60%. G4b (reported): ranges held 78.9% and
  94.2% (wide), and 87/77/71/74% across spreads where the fixed ones held 94/80/64/39%. 73 verdicts, 12 PASS.
  The card prints both guesses; `against second` added the second guess to all 24 recorded lines on 2026-11-28,
  before any report (Micron: $67.2 bn against the plain habit's $71.6 bn and the analysts' $61.8 bn).
- **What I offered next (2026-11-28), not started:** read guidance given as growth rates and as earnings per share
  (today only revenue in dollars, about 1 company in 7); a paid data plan for analysts' estimates and option
  prices on every company (needs the person).
- **What I told the person:** ahead of the news and of the price: no test supports it; ahead of the analysts'
  published number on what a company delivers: the trial says yes; accurate: the sizes are (the ranges hold their
  odds), my direction calls are a coin flip (13 of 25); opportunistic means speaking only when a tested piece
  says something rare and staying silent otherwise. What would move it: a data key without the daily limit
  (analysts' estimates and option prices for every company), and time for the forward records.

## Reddit, by company and topic (2026-11-27; `docs/REDDIT.md`, `brain/reddit.py`)

- The person asked to track company employees' LinkedIn, Twitter and Reddit. I declined following people (their own
  hard rule; logins and terms block LinkedIn and X); when they said "if they post it publicly ... there is no
  illegal or ethical issue", I agreed reading public posts is legal and trading on truly public facts is not
  insider trading, but kept to company-level counting. They said "ok, set up the reddit one".
- Built: `brain reddit check|collect|show|top` (8 tests). Site-wide search per company by its common name
  (conservative names: `AMBIGUOUS`, `ALIASES`, `CASED`), keep posts that name it, store id, forum, time, score,
  comments, topic tags; no username, no text. Key: the person's Reddit app (client ID as username, secret as
  password) saved through the secure form for host `www.reddit.com` (basic); the proxy adds it.
- Status 2026-11-27: no key. Reddit's apps page told the person "Max clients have been reached"; Reddit approves new
  API apps by hand since November 2025. I told them to look for an existing app under "developed applications" or
  apply through Reddit's help centre. When a key exists: `reddit check`, then `reddit collect` at every
  after-close check; declare a test after about eight weeks of record.

## The detective (2026-12-01; `docs/DETECTIVE.md`, `brain/detective.py`, `brain/products.py`)

- The person: "we need to be detective, look at everything, believe nothing unless verified ... the 2 trades we took,
  one was phase 3 results [Kodiak, Sept 28, +177%] and the other was spacex revenue report ... we took the data
  present on web and also verified it on our own. digging into company, its products in and out, sale figures ...
  and connecting the things is important." (The SpaceX trade's details were not found in the memory bank.)
- Built: cases in `research/cases.jsonl` (a claim in parts; a check needs a URL and a quote the engine finds in the
  page it reads itself; grades record / own / press by host, `knowledge/record_sources.json`; standings on record,
  first-hand, press only, unverified, contradicted; leads; a sum against the company's revenue and market value;
  `connect` by parties). `products show T`: revenue by product, segment, region, large customer from the reports'
  XBRL data files. Desk notes: kind `verified` needs a case-file filing or a record's/own page with a checked quote;
  each recorded cause keeps its best source.
- **Standing step at every check from now:** for each claim a theme rests on, open or update a case and mark the
  cause verified / reported / inferred; say facts to the person with their standing; run `products show` for a
  mover whose story is about its sales.
- First six cases (Dec 1): Hut 8's $7.2bn lease first-hand, tenant unnamed, lease not filed, due Q2 2027; the
  American Bitcoin buyout is with Hut 8's own controlled affiliate, $460.7M is the maximum, and its 200 MW removal
  notice is the lease's capacity (one story); SpaceX-Bloom 4.3 GW is press only (Bloomberg citing a permit; neither
  filed; TCEQ search refuses programs; Bloom's 10-K: factory 1 GW a year, 2 GW by end 2026); Vaxcyte first-hand
  (7 of 11 smaller serotypes); Rubrik first-hand, and the press misquoted its EPS guide tenfold ($0.07-0.09); the
  RSA rumour has no source. clinicaltrials.gov's search and API refuse programs (robots.txt).
- **Corrected on Dec 3:** the RSA rumour had a real event behind it. A lab (Anthropic) disclosed on Nov 30 weaknesses
  in two lattice-based post-quantum standards (not RSA; only on quantum computers, key sizes larger than in use),
  and on Dec 2 three U.S. agencies (ONCD, NSA, CISA) and eight technology companies urged a faster move to new
  encryption. On Dec 1 the agencies' pages were searched and the lab's own site was not. **Lesson: when a rumour
  names a kind of source (a lab, a company), search that source's own pages, not only the regulators'.** Case
  3a33a750: the agencies' statement on record (cisa.gov), the companies' statement first-hand (anthropic.com), the
  finding itself press only (red.anthropic.com gives the reader only its index). The agencies say no immediate and
  widespread threat. Market on Dec 3 before the open: bitcoin -12%, crypto stocks -8% to -17%, security stocks
  +7% to +10%, VIX +18.6%.
- Cases of Dec 2-3: MongoDB's Atlas customers (+1,300 against 2,500-2,900 before), SIGA's Canada contract ($27M
  firm of $47M), Astera's director Form 144s (353,000 shares, 0.2%), Newell's officer Form 144, Salesforce / Snowflake
  / Five Below / American Eagle, Macy's / Alexandria / Deluxe / Playtika: all first-hand. Ford's recall and the
  Medicare star-ratings memo: press only (nhtsa.gov refuses programs; the reader cannot open the CMS weekly zips).
- Seen three days running (Dec 1-3): first reactions before the open were larger than what the close kept (GitLab
  +26.7% to +12.9%, Okta -5.1% to +2.0%); MongoDB, Macy's and Blue Bird went the other way. Not tested: do not
  present "the first move fades" as a rule.
- Cases of Dec 3 (midday and close): Hormel / SAIC (764db284), Cintas-UniFirst (fdb93116: the FTC and seven states
  sued on Dec 2, Canada's bureau applied to prohibit; both companies' 8-Ks), Core & Main (1835307b: $2.05bn cash for
  Harrington, part-paid with $750M of 7% convertible preferred), tonight's software reports (1e7dd960: Veeva and
  UiPath guided low, PagerDuty and SentinelOne raised), Exelixis (ba8820e4, below): all first-hand. DexCom's
  Medicare draft (e36308ce) and Biogen's lupus results (aeb27c6c): press only (cms.gov draft not found;
  investors.biogen.com refuses programs). The OpenAI revenue report of the evening of Dec 3 (300dd5fb): press only,
  and the figures in it come from inside a private company, so they are NOT kept in the bank.
- Dec 3 corrections said to the person: Core & Main's "+13% taken at its word" was -3.7% at the close; "first moves
  shrink" did not hold (security stocks doubled their morning gains and kept them); DexCom's insider forms were
  called routine before being read (one director's 1,100 shares under a plan: they were).
- After the close the check's oil and bitcoin lines are against their own previous daily close, not the stock
  close (Dec 3: "bitcoin -12.1% since the close" was -9% in the session and about -4% after). Measure with the
  feed's 30-minute bars (percent only) before saying what moved after hours. Stocks' after-hours prices stop at
  8 pm New York time: news later in the evening (the OpenAI report) shows only in futures.
- Cases of Dec 4: Freedom Holding's SEC fraud charges (e95be2c9, first-hand: SEC release, 10-Q's Wells notice),
  Icahn Enterprises (42419e31, partly: 10-Q's 2027 notes; the plan press only), Nvidia's late 10-Q (95302965) and
  material weaknesses (a61c6bbc), both first-hand from its own NT 10-Q and CFO commentary; TeraWulf (80039297,
  partly: Google's backstop in its 8-K; the bond size press only); Edwards halting ECLIPTIS (7dd8db3c) and
  Samsung-Modexus about $15bn (65792270): press only. The jobs report could not be a case (no company party).
- Government pages (2026-12-06): sec.gov, fda.gov, whitehouse.gov, home.treasury.gov, cisa.gov and the Fed's FOMC
  calendar read; federalregister.gov pages are disallowed by robots.txt for the reader, but its API
  (`/api/v1/documents.json`, `/api/v1/public-inspection-documents/current.json`) answers with titles and official
  summaries; the Fed's press feed is XML and refused; bis.gov's news page is a data blob (titles findable). Case of
  Dec 6: the SEC's $8M penalty on Nasdaq over microcap IPO reviews (fdff66bf, on record; 0% of its revenue).
- Thin prints before the open mislead (Dec 4: Veeva -8.8% before the open, opened -1.8%; Zumiez -13.9% to -2.6%;
  Smith & Wesson +11.7% to -1.9%). On a Friday after the close the futures line is just the day's settlement
  against Thursday's (futures stop at 22:00Z), not new news.

## FDA decision dates and U1a PASS (2026-11-30; `docs/FDADATES.md`, `brain/fdadates.py`, `brain/research/fdatest.py`)

- The person: "but how can we pin point to a stock or series of stocks and in which way?" Answer built: the one
  kind of big move whose day is public ahead, the FDA decision (PDUFA) date. SEC full-text search
  (efts.sec.gov/LATEST/search-index, keyless with the SEC user agent) for 8-Ks naming "PDUFA", 2011-2026: 4,462
  documents read (about 90 minutes), 1,045 events of 350 companies in `var/fdadates/` (outside git). Prices for
  missing event tickers were fetched with `brain ingest T --skip sec filings news` (prices only).
- TRAIN 2011-2023: no run-up into the date; across it (close d-1 to close d+1) -3.66% against SPY, median -0.89%,
  39% rose, -3.73% against the stock's own usual (t -4.8), both halves; 20 sessions after -3.32% event by event but
  p 0.11 by month, NOT declared.
- **U1a PASS (2026-11-30):** 2024-01..2026-09, 210 decisions of 93 stocks in 31 months, mean -2.88% (median -0.42%,
  45% rose) against +0.16% usually, 25 of 31 months, p 0.0002, q 0.001, placebo 9.5% (limit 10%). 74 verdicts, 13
  PASS. A lean of the group, carried by the 8% that fell 20%+; not a call on one company.
- Known gaps: dates moved by press release only (Vertex's Nov 30 to Feb 28 was missed); companies gone (258 of 746
  events of 2011-2023; 3 of 235 in 2024-2026).
- **A stale date was quoted (found 2026-12-04):** Exelixis's Dec 3, 2026 date had been moved to March 3, 2027 in
  September (its 10-Q of Oct 29: "The updated PDUFA target action date is March 3, 2027."; case ba8820e4). The
  calendar kept both dates, and three checks told the person "Exelixis's FDA date is today". Until the engine is
  fixed (a later date named after the earlier one was last named should replace it; needs the person's OK, and
  `fdadates score` would count Dec 3 as a decision): **before quoting any calendar date, open `fdadates show T` and
  the company's latest 10-Q.** Vanda's Dec 12 date was last named on 2026-10-28.
- Then "and what about predicting the move and direction of these upcoming sec filings?" (read as: each FDA
  decision on the calendar). TRAIN: thin trading (median close x volume over 60 sessions < $5M) fell most (median
  -5.5%, 28% rose); decisions move stocks several usual two-session moves. **U3a PASS** (2024-2026, 11 quarters,
  rank corr +0.253, 8 of 11, p 0.014, q 0.051, placebo 9.0%): thin 41 decisions median -6.76%, 27% rose, 27% fell
  20%+; middling 77 median +0.20%, 51% rose; deep 92 median -0.08%, 48% rose. **U2a FAIL**: the decision range beat
  the plain usual range (p 0.006) but held 65.2% / 84.8% (90% band needed 86-94%). 76 verdicts, 14 PASS. The
  calendar now prints each stock's dollar volume, group and the group's record; no range is quoted.
- Forward record: `fdadates score` from 2026-12-01 (by group too). Keep the library fresh: `fdadates read --from 2026` then `build`
  (add to the after-close checks; not yet in the stored prompts).

## Moonshots (2026-11-28; `docs/MOONSHOTS.md`, `brain/moonshots.py`)

- The person: "i don't need just the revenue guess, i want to predict every moonshots before they happen or atleast
  most of them." A moonshot: a session 20%+ above SPY.
- Measured on 2011-2023 only (`research/moonshots/`, 1,058,157 stock-weeks; S1 refitted on 2011-2019, read on
  2020-2023): the top 5/10/20% of stocks each week held 53/68/82% of jumps; a jump-only model ranks no better than
  S1 (not declared); jumps and crashes cannot be told apart (about 2 jumps to 1 crash in every list). 44% of jumps
  are in stocks under $5, 15% in drug companies, 9% in results weeks, 41% in none of these.
- Buying the top 5% weekly: mean +0.77% (2011-2019) and +1.14% (2020-2023) a week against SPY on paper, median pick
  -0.8%, 46% rose, positive every year. NOT trusted: survivorship (the bank holds only companies listed today) and
  trading costs on penny stocks. A lead for the forward record, never an edge.
- Built `moonshots list` (the latest scan's likeliest names with tags) and `moonshots score` (recorded scans only:
  jumps and crashes held, paper return). First nine scans (Nov 9-19): top 20% held 49 of 62 jumps (79%); the top
  5% lost a mean 6.2% a reading. Reading fixed 2026-11-28: week-end scans from 2026-12-04, top 5%, mean return
  against SPY; 30 weekly readings before it says anything, then declare and judge once.
- First week-end scan recorded 2026-12-04 (`research/scans/2026-12-04.json`); its reading is judged after the
  close of Dec 11. `moonshots score` printed "Weekly readings from 2026-12-04 (0): none yet."
- Old-years rows are kept outside git: `var/moon_train.npz` (features, outcomes) and `var/moon_train_fwd.npz`.
- Not built, offered: dated events (FDA decisions, trial results); option prices and short interest (paid data).

## The $100 challenge (2026-12-06, 12-08; `docs/CHALLENGE.md`, `brain/challenge.py`, `brain/challenge2.py`, `brain/challenge3.py`, `brain/challenge4.py`)

- The person: "imagine you are living in 5 november 2026. its 9 am today. and i have just given you 100 dollars and
  told you to trade. target by end of month is 1000 dollars ... no cheating or peeking in future ... you have 30 days."
- Done mechanically because the agent had already seen November: a clock in the code (each morning reads the scan
  at the previous close; fills at the open; unit-tested against lookahead), the rule chosen on windows that ended by
  2026-11-04, declared and committed (7ce8137), run once (7c6e387).
- Study (694 windows from 2024, 34 apart): $1,000 reached in 2.0% at best (S1h, S2d, S2h), every hit the same
  episode (SharpLink, late May 2025). Declared S1h: the single likeliest 20%+ day by S1, all the money, kept while
  in the top five.
- Run 2026-11-05 to 12-04: FRMI, ABEO, STLN (down to $58.34 by Nov 17), CD (+18.7% and +30.4% on Nov 23-24), CADL.
  **End $114.58; target not reached.** Afterwards: the other 15 candidates ended $31-$100; no stock of 2,426 rose
  tenfold (one doubled, SLS); SPY -4.9%. One draw: says nothing about skill. Never present it as an edge.
- Said to the person: with no tested edge in direction, ten times in a month is at best about a 1-in-10 bet before
  costs (a fair bet paying 10 for 1), and far less with stocks alone; options are how people try, the bank holds no
  option history, and M1's reading against option prices showed no skill.
- Data kept outside git: `var/challenge/study-data.pkl`, `var/challenge/run-data.pkl` (rebuild with `challenge study`).
- **The rerun with any market (same day).** The person: "you can also trade in anything you like forex, stocks,
  otions, or cryptos. rerun th etese". `brain/challenge2.py` (`python -m brain challenge2 study|run|show|after`):
  leveraged tickets and pyramids on bitcoin, ether, EUR/USD, USD/JPY from the bank's daily rows (a row opens at
  00:00 UTC = 7 pm New York; the first row after 9 am Nov 5 is Nov 6). 112 rules, long and short side by side,
  committed with the order of choice before any study (4d26bbd). One correction after the first study and before
  the choice: rows with a wild range are real crash days, so they can stop a position and cannot pay it (same
  rule chosen either way). Declared BTCTp20 (102a1c1): bitcoin with its 20-day trend, 20x, re-levered daily;
  12.9% of 1,010 earlier windows reached $1,000, two of three ended under $10.
- **Run once (ec3e124): short bitcoin from Nov 6 at 75,942; $1,000 reached on Nov 14** (no stop; bitcoin -40%
  in the month). Beside it, always: the next two rules by the same order (ether long, bitcoin long, 20x) ended at
  $0.88 and $0.11; the trend that chose the side was -2.1%; 8 of 112 rules reached $1,000, all crypto shorts at
  10x or 20x; at 10x (the US limit) the rule reached it on Nov 21, at 5x it ended at $728; I knew bitcoin had
  fallen when I drew the grid. Options not replayed: no option history in the bank. GBP/USD left out: its rows
  stop on 2026-11-25 (the source returns nothing new). A ticket that paid, not an edge.
- **No upper limit (same day).** The person: "now there is no upper limit, just trade for 30 days and give me the
  best." `challenge2 ... --no-limit`: the same declared rule, no target, not chosen again (I had seen the month's
  table for all 112 rules, so any fresh choice would know the winner). Committed before the run (40c9657). Run
  once (db40a74): **$1,645.59** on Dec 4. Path: $980.73 (Nov 14), $2,830.50 (Nov 20, the high), $977.60 (Nov 22),
  then Nov 23 bitcoin rose 5.4% inside the day (ether 7.0%: real) and the stop left $87.55; near $100 for eight
  days ($141.79 on Dec 2); Dec 3 (-10.4%) and Dec 4 (-14.0%) multiplied it by twelve. Most held about $56,600.
- Earlier months without the ceiling (context, nothing chosen): BTCTp20 ended at $1,000+ in 2.6% of windows
  (12.9% touched it with the ceiling), under $10 in 69%, under $1 in 55%, mean end $100, best $10,662. Hindsight
  best of the 112 rules that month: short bitcoin at 10x, $2,998.09 (never stopped).
- The person then asked "so you are saying that you made 1000+ dollars from just 100 by trading only bitcoin?":
  answered yes on paper only, with twenty times borrowed money on a market that fell 40%; a ticket, not skill.
- **October, nothing borrowed (same day).** The person: "okay, you made it easier, i want no borrowing or
  leverage. you just have 100 dollars. now rerun the test and this time from 1 october to 1 november."
  `brain/challenge3.py` (`python -m brain challenge3 study|run|show|after|trades`): only buying (no margin, short
  or option); the 16 stock rules plus plain holdings of bitcoin, ether, euros, yen; no ceiling; rules and order of
  choice committed before any study (5509c0b). The November declaration was not carried over (its study read
  October); chosen again on windows that ended by 2026-09-30: S1h once more (7e980e7; $1,000+ at the end in 2.1%
  of 668 windows, one episode, none of the 31 apart; lost money in 58%; mean $142, usual end $91).
- **Run once (9aa4408): $79.40; $1,000 never reached.** LQDA Oct 1-8 +9.8%, CD Oct 8-20 -30.2%, QMCO flat, AXTI
  +3.6% to the Oct 30 close; high $119.94, low $71.79. After the fact: the 20 rules ended $79.40-$132.86, the
  declared one last; bitcoin held $91.07, ether $83.09; SPY -1.1%; one stock of 2,435 doubled (BMBL +130%), none
  tenfold. The stock lists were drawn up after October began (flattering). Currency rows in summer are dated a
  day early, so the study read them only to 2026-09-29.
- Quote the four runs together: November stocks $114.58; any market closed at $1,000; no limit $1,645.59; October
  nothing borrowed $79.40. Without borrowing the rule made 15% one month and lost 21% the next. None is an edge.
- **October again, options allowed, nothing borrowed (2026-12-08).** The person: "ok, heres the thing for test you
  can trade in anything, options, crypto, stocks, forex, but you can't use leverage." Read as the same October
  test with options now allowed (bought outright; no margin, short or option selling). `brain/challenge4.py`
  (`python -m brain challenge4 study|run|show|after|ticket`): 72 option tickets on SPY and QQQ (calls, puts or
  the trend's side; a week or the month; at the price or 1-2 usual moves away; all or half the money) beside the
  twenty rules. No past option quotes exist here: Alpha Vantage's option history answered "premium endpoint" on
  2026-12-08, so ticket prices are estimated (Black-Scholes on VIX, VIX9D, VXN, a surcharge for low puts, +5% and
  a cent, $0.65 a contract); the payoff is the fund's real close. Whole contracts: $100 buys only far-off strikes.
  Engine, grid and order committed before any option study (7f27f85). Study to 2026-09-30: S1h first again (2.1%
  at $1,000+); best option ticket OQCM0F 0.7%, lost nearly all in 97%; no ticket's mean end above $100 (average
  $22). Declared S1h (c9335be): already run, so no second run; **$79.40 stands**. After the fact: no option
  ticket ended October above $100, 46 of 72 under $10, OQCM0F $0.43 (one QQQ call 12% above the price; QQQ fell
  6.9%). Not covered: options on single stocks, bitcoin funds, currencies (no volatility index to price from).
  If the person meant a live month instead of October, the rule has to be declared before that month starts.
- The fifth run (2026-12-14, asked in the quantum-machine thread): "also integrate it with memory bank and brain
  to test if it can trade better, keep the network lighly tangled and also play with it for different
  combinations. take last month to backtest without seeing the future. and satart from 500 dollars and you an
  trade in any market like crypto, options, stocks, forex, etc. use no leverage money, aim for maximum profit
  with manageable risks." `brain/tables.py` (the network: a line of small tables, table size 2-4, fitted one table
  at a time by least squares) and `brain/challenge5.py` (`python -m brain challenge5 prices|study|run|show|after`;
  `tests/test_challenge5.py`: later prices change no earlier trade and no fitted number). It reads the scan's
  frame at each close (runs, wildness, volume; W1's range and S1's chance; the VIX and the market's run), learns
  from one reading a week of every name since 2024 whether (`up`) or how much (`how`) a five-session buy made,
  trades every fifth open, 5/10/20 names, a floor 10% under the start; only buying; stocks plus plain funds
  (IBIT, ETHA, FXE, FXY, GLD, SLV, USO, TLT, IEF, QQQ, IWM, EFA, EEM; SPY is never a pick); no options (no
  quotes). 108 combinations; order fixed before the study (e8830cb): worst study month no lower than $425, then
  the highest mean month-end. Beside it, same grid: no tangling (table size 1), a straight line, boosted trees.
  - The study (22 months, 2025-01 to 2026-10): the network's middle combination ended a month at $500.88, a
    straight line's $503.99, the trees' $500.19, no tangling $497.68. Chosen: **T3-PB-how-10-all** (c302e64), mean
    $544.49, median $529.41, worst $427.10, up 16 of 22; flattered (best of 108; survivors; one month of $956
    from Nektar and Vor Bio in June 2025).
  - November 2-30, run once: **$425.25 from $500**. Bought EMAT, TMC, LWLG, LTBR, AOSL, FRMI, EOSE, GSIT, SANA,
    BW ($50 each) on Nov 2; $411.60 at the close of Nov 5 (the floor); sold Nov 6; cash to the end. Beside it:
    cash $500.00, SPY $482.05, trees' choice $474.90, no tangling (same combination) $450.35, straight line's
    choice $446.98, IBIT $374.57, the first run's rule with $500 $643.89.
  - After the fact: the 108 ended $402.48 to $518.43 (middle $463.70; the declared one 90th; 18 above $500); the
    straight line's middle $473.78, the trees' $466.01; without its floor the declared one $446.46 by way of
    $361.71; `up` combinations a middle $495.72, `how` $432.94.
  - Say it as it is: the network did not trade better than an ordinary learner, in the study's middle or in
    November; its inputs hold no tested direction. One draw. Never an edge.
  - The bank was empty that day (the machine had been reset): refilled with `scan run --refresh` (2,539 symbols,
    26 filing lists not read) and the Drive set `2026-12-12` loaded (32,001 passages). The Drive's MEMORY and
    JOURNAL belong to the market thread's branch and hold entries this branch lacks (and the reverse), so no new
    set was uploaded from here: git only on `claude/upbeat-johnson-ucoh17`.
- The sixth run (2026-12-14, the same thread): "So also include other things apart from just price. Make a list
  of things that are available and other big institutions use. And take 50 small cap stocks. And rerun with more
  info and also quantum part needs to identify pattern and other things like how one thing influence other".
  `brain/wide.py` (point-in-time readings beyond price), `brain/sources/shortinterest.py` (FINRA's twice-monthly
  files, `python -m brain shortinterest collect|show`), `brain/tables.py` (`leans`, `together`, `tangle`),
  `brain/challenge6.py` (`python -m brain challenge6 data|study|run|show|after|fifty|sources`),
  `tests/test_challenge6.py`. 36 readings in nine kinds: price 8, the scan 2, the mood 3, accounts 8 (SEC XBRL,
  each figure from its filing day), filings 3, insiders 2, short interest 3, the pull of oil, Treasuries (IEF),
  the dollar, gold and bitcoin 5, its industry's and its ten partners' moves 2. The fifty: every tenth of
  `universe/us_small.json`; learns from all 510 since 2021-07 (130,465 weekly readings), trades the fifty. 48
  combinations (table size 2-4 x P/PM/C/W x up/how x 5/10 names); the fifth run's trader and order unchanged;
  readings E1-E6 committed (6694b20) before the study. docs/CHALLENGE.md has the list of what large investors
  read and what of it is here (not here: analysts, big holders, options, news, alternative data, order flow).
  - The study (34 months, 2024-01 to 2026-10): more information did not help. W against its price-only twins:
    $503.07 against $504.60 a month, ahead in 14 of 34. Agreement of the readings with the next five sessions (0
    none, 1 perfect): P +0.021, PM +0.026, C +0.001, W +0.020; a straight line +0.030 (with price alone +0.040).
    Middle combinations: the network $502.98, no tangling $499.09, a straight line $505.75, trees $503.63.
    Chosen: **T4-W-how-5** (c867878), mean $522.38, the best of 48.
  - The patterns: what the network leans on came back in the other half of the history a little above the
    scrambled floor (+0.714 against at most +0.648); which readings it uses together did not (+0.630 against
    +0.648). Two networks taught nonsense agree almost as much: the map mostly shows the network and its inputs.
    Alone, one of 33 readings passed (the less traded did better the next week, p 0.0002) on a list chosen by
    2026 market value: a lead, not a finding. Drivers, industry, partners, insiders: nothing alone.
  - November 2-30, run once: **$444.53 from $500**. Bought ANDE, ASTE, SVC, CRAI, PRSU ($100 each) on Nov 2; the
    floor at the close of Nov 9 ($446.62); cash from Nov 10. Beside it: cash $500.00, IWM $485.24, the fifty held
    $484.91, SPY $482.05, price-only twin $435.93, no-tangling twin $494.07, no tangling's choice $530.78, the
    line's $462.83, the trees' $452.14. After the fact the 48 ended $422.68 to $507.49 (middle $466.86).
  - Data notes: nine of the 510 (TDS among the fifty) are no longer in the SEC's ticker list, so no accounts,
    filings or insiders for them; HZO is never tradable by the scan's rule. FINRA's files are quoted from 2026
    on (the parser handles both); a file not yet posted answers 403. `^TNX` is not in the bank: rates are IEF.
    The local bank now holds insider trades for the 510 since 2021 (bulk to 2026q3, Forms 4 after) and
    `var/shortinterest/` (131 dates, the three research universes).
- The seventh run (2026-12-14, the same thread): "i think we need an algorithm for trading needed for quantum
  computer." Read as: a routine written as gates for a quantum computer, simulated exactly, tested the same way.
  `brain/qpick.py` (the routine, its gate list, a gate count), `brain/challenge7.py` (`python -m brain challenge7
  angles|study|run|show|after|gates`), `tests/test_challenge7.py` (13 tests), `research/quantum/qpick_compile.py`
  (IBM's open compiler; needs `pip install qiskit`, which the brain does not).
  - The job: choose which 5 of the fifty to hold (about two million mixes). One qubit a stock; every mix of 5
    equally likely at the start (a Dicke state); 3 layers that turn each mix by its score and reflect about the
    equal state (a Grover mixer); 100 readings, the best by the score held. Score = (1 - w) x risk of the five
    over 250 sessions (ties pulled halfway to the average) - w x the sixth run's network's reading. Candidates:
    w 0, 0.25, 0.5, 0.75. Angles fitted on closes of 2022-07 to 2023-12 to make the best 0.1% likely, frozen
    (`research/challenge/angles7.json`). Simulated exactly because the machine never leaves the mixes of 5 (one
    number a mix); checked gate by gate on small cases and against Qiskit. Nothing ran on a real quantum computer.
  - The study (34 months, 158 closes; declared 3ae4dca, chosen 77d4456): the search works and is not needed. Best
    of 100 readings at 0.13% of all mixes against 0.69% for blind tries; one reading in the best 0.1% of mixes
    0.56% to 1.99% of the time (blind 0.1%, Grover's rate 4.8%); greedy found the exact best at 86-99% of
    closes; every mix checked in 0.24 seconds. Forecast risk agreed with the risk that followed (+0.39, 155 of
    157 closes); the score did not agree with the trade that followed (+0.0005 to +0.021). Mean month-end: the
    routine $498.51 to $501.43, the exact best mix $496.99 to $503.52, the fifty held $506.86. Chosen: **Q-w50**
    (mean $501.43, worst $433.85); Q-w75 was out.
  - November 2-30, run once: **$446.34 from $500**. Bought HP, AWR, ANDE, THRM, PRSU on Nov 2; GNTX, TDS, RNST, TR,
    SVC on Nov 9; FCN, AWR, AEO, PRSU, ATLC on Nov 16; the floor at the close of Nov 19; cash from Nov 20. Beside
    it: cash $500.00, IWM $485.24, the fifty held $484.91, SPY $482.05, the exact best mix $473.36, greedy
    $473.36, 100 blind tries $476.16, the smallest machine $510.50 (one draw), the sixth run's rule $444.53.
    After the fact: risk only would have ended $485.54 (exact best $487.90); twenty other seeds of the declared
    one $439.39 to $497.67.
  - A flaw found after the run: the random stream depends on the weight's place in the list being run, so the
    after-table's same-seed line for Q-w50 ($472.17) is another draw than the run's. The run stands; `_rng` is
    left as it is so both can be made again. A next run should key the stream by the weight itself.
  - A real machine: 50 qubits and 48 spare; 23,470 two-qubit gates by the plain count for 3 layers; Qiskit 2.6.3:
    22,630 where any two qubits meet, 53,155 on a 10 x 12 grid. IBM states 5,000 two-qubit gates for its
    120-qubit Nighthawk (7,500 aimed for by end 2026; noted in the bank under IBM). What fits: one layer on about
    16 stocks (3,341); 6 stocks holding 2 takes 397. Sure search of the best mix: about 1,144 rounds.
  - How to say it: a quantum computer speeds a search, it does not add information; the score says how much a mix
    moves, not which way; at this size an ordinary computer has the exact answer at once. Offered, not started: a
    tiny version (6 to 16 stocks) on IBM's real machine, key only through the secure form.
- The eighth run (2026-12-15, the same thread): "This time pick a dependent ecosystem group of stocks". Read as:
  the seventh run's routine with the menu changed to a group of companies that depend on each other, picked by a
  rule. `brain/challenge8.py` (`python -m brain challenge8 group|data|angles|study|run|show|after|gates`),
  `universe/us_ecosystem8.json`, `tests/test_challenge8.py` (7 tests). `brain/challenge7.py` now takes the reader,
  the stream key and the labels as arguments (its saved results print as before).
  - The group: the largest group of research-universe companies joined by named-customer links alive at the close
    of 2026-10-30 (`brain/customers.py`, reader 5; 740 reports, 99 links alive; groups of 24, 11, 11, 9, 6). It is
    Walmart's: 24 companies, 25 links, 16 naming Walmart (CAG CHD CL CLX COKE CPB GIS HAS HRL KDP KMB MAT MKC PEP
    PG TSN), 4 Amazon (HAS LOGI MAT UPS), TD Synnex (ADSK LOGI), Kroger (COKE), PepsiCo (MKC), Ingram Micro (LOGI;
    not in the research universe, left out). 23 on the menu, 33,649 mixes of 5. Each link was read against its
    report's sentence. Next groups: telephone carriers and tower builders, aircraft and defence, drug makers and
    wholesalers, Apple's chip makers.
  - This local bank had no customer readings: `python -m brain customers read --broad` was run (740 reports), and
    the previous report was read for the 47 companies whose latest was filed after 2026-10-30.
  - The reading in the score: a T4 network on the fifth run's thirteen readings, learned on all 741 companies. The
    stream is keyed by the weight itself (the seventh run's flaw repaired; the after-table's line equals the run).
  - The study (34 months, 158 closes; declared ab0bf64, chosen 9720e9c). R7, the ties (correlation of daily moves,
    250 sessions): all pairs +0.21, linked pairs +0.21, pairs naming the same customer +0.32 (one industry), other
    pairs +0.09; the fifty small caps +0.28. R8: a customer's last five sessions did not sign its supplier's next
    five (+0.014%, 73 of 157 closes), nor the other way round (+0.017%, 76 of 157). The search: best of 100
    readings at 0.05% of all mixes against 0.69% blind; every mix checked in 0.003 seconds; the angles carried
    over for every score. Forecast risk against the risk that followed +0.14 (111 of 157; the small caps had
    +0.39); the score against the trade -0.022 to +0.027. Mean month-end: the routine $501.90 to $503.07, the
    group held $502.42, SPY $507.52. Chosen: **Q-w00** (risk only; mean $503.07, worst $470.01).
  - November 2-30, run once: **$512.65 from $500** (costs $0.91, lowest close $494.91). Bought PG, PEP, CL, KR, SNX
    on Nov 2; PG and KR out, KMB and TSN in on Nov 9; KMB out, PG in on Nov 16; TSN out, KDP in on Nov 23. Beside
    it: cash $500.00, **the group held $512.88**, SPY $482.05, the exact best mix $518.40, greedy $518.40, 100
    blind tries $523.31, the smallest machine $522.36, the five highest readings $508.22. After the fact: twenty
    other seeds $502.16 to $542.14 (middle $526.12); 15 of the 23 stocks rose (Clorox $124.00 from $100, Mattel
    $91.29).
  - A real machine at 23 stocks: Qiskit 7,996 two-qubit gates any-to-any and 17,114 on the grid for 3 layers; one
    layer 3,244 and 6,609; IBM states 5,000.
  - How to say it: the gain was the group's (food, soap and shop companies rose while the market fell), not the
    routine's, which ended 23 cents under holding all 23. Dependence did not show in prices: a supplier and its
    named customer are no more tied than any two of the group, and one's move does not carry to the other. Always
    quote it with the group held beside it; never beside the earlier runs' small caps as an improvement.
- The ninth run (2026-12-15, the same thread): "Ok now we beed to trade like for short times like 2-3 days per
  trade. And pick only the best ... small cap or mid cap. You can do options or stocks ... dont go placing 10
  trades on first day and nothing for whole month ... like 2 trades/week but good trades". Read as: a short-trade
  trader on small and mid caps, about two trades a week, replayed on November with $500. `brain/challenge9.py`
  (`python -m brain challenge9 data|study|run|show|after|trades`), `brain/challenge9b.py` (`python -m brain
  challenge9b study|run|show|after|trades`), `tests/test_challenge9.py` (17 tests).
  - The menu: 940 stocks (510 of `universe/us_small.json`; 430 of the research list after its first 300, less the
    11 that stand in both). Tradable at a close: $2 or more, $2M a day, a usual day of 0.5% or more.
  - The trader: one order an evening for the next open, two trades open at most, sold at the open two or three
    sessions on or at a standing stop two usual days under the entry (a gap through it sells at the open), five
    sessions' rest after a stop, half the account a trade (H) or the size at which a stop costs 2% (R), half size
    while the account is 10% under its start, no floor. Costs as in the earlier runs.
  - Seven setups for "the best stock tonight": FALL (largest three-session fall in its own usual moves), CALM (the
    same with no news-sized day), DROP (a news-sized drop today), RISE, JUMP, HIGH (a 60-session high on volume),
    LEARN (boosted trees on the thirteen readings). 28 candidates (7 x 2 or 3 sessions x H or R). Order: worst
    study month no lower than $425; 1.5 trades a week or more and never under 4 in a month; highest mean
    month-end; cash if not above $500. Beside each: the same trader buying a blind draw on the same days.
  - Options left out: no past option prices in the bank (Alpha Vantage's history is a paid plan, refused before).
  - Two declarations. The first (c4a686a; a bar from the 250 closes before the month) answered CASH: trades
    bunched in results seasons, so every candidate had a month under 4 trades (3345a77). 9b (declared 3345a77)
    changed the pacing only: a bar set at every close on the 20 closes before (cleared at 12 of 20), three buys in
    five sessions at most, picked on counts over 2022-10 to 2023-12. It is a second look at the same 34 months.
  - 9b's study (34 months, 2024-01 to 2026-10; 16c75c3): 1.8 to 2.3 trades a week; all 28 ended a month under
    $500 on average ($476.78 HIGH-3H to $498.42 LEARN-3H); the menu held $507.11, SPY $507.52. No candidate above
    its blind draws' mean. A trade made money 34% to 48% of the time; mean trade -0.97% to +0.02%; the pick's
    place among the day's stocks 42% to 62%; worst trade -37.7% (a gap through the stop). Score against the trade
    that followed: FALL +0.009 (386 of 708 closes, p 0.01), CALM +0.008; RISE, HIGH slightly negative.
  - A flaw found after the study, before November: LEARN gives every stock one score at about two closes in
    three and then buys the list's first name (GNTX, RDN, SIG). Left as is and said; CALM-2R, first among the six
    setups that pick a stock, was fixed as a second demonstration before November was read.
  - The answer, both declarations: **CASH, $500.00, not traded**. Beside it: SPY $482.05, IWM $485.24, the menu
    held $487.67 (small caps $483.07, mid caps $493.11).
  - Shown, not held (November 2-30): CALM-2R nine trades (DAN +4.7%, PLPC -6.1%, MPT -7.3% stop, PAA -2.9% stop,
    AGNC -2.8%, NHI -3.5% stop, FLO +1.0%, DLB +3.0%, ASH +1.5%), 4 made money, **$478.31** (its blind draws:
    middle $498.74, 16 of 20 above). LEARN-3H ten trades, 3 made money, 6 stopped, **$464.68** (blind: middle
    $481.27). After the fact: 7 of 28 above $500 with 9b's pacing ($430.62 to $547.44, middle $473.10; best
    LEARN-2H, study mean $489.09), 4 of 28 with the first bar ($424.72 to $524.30).
  - How to say it: the rules said do not trade, and cash beat the market that month. Naming one best stock a day
    by these seven ways picked no better than a blind draw; the pullback after a fall is real and about a
    hundredth, too small to carry costs. Never quote a demonstration as the holding, or the after-table's best as
    a find. Offered, not started: the same rule forward on paper, each pick recorded before it trades.
- The tenth run (2026-12-15, the same thread): "Then give the task to quantum computer that we made and tell it
  to find the best profit path or pattern or anything". Read as: the ninth run's trader with the choice of what to
  buy handed to the seventh run's routine, which searches every pattern for the best past profit.
  `brain/challenge10.py` (`python -m brain challenge10 angles|counts|study|run|show|after|pattern|gross`),
  `tests/test_challenge10.py` (15 tests), `research/challenge/angles10.json`.
  - Thirteen yes/no facts at a close (D1 D2 D3 fell today, yesterday, the day before; BIG a move of 1.5 usual days;
    LOW closed in the lower half of its range; U50 under its 50-session average; NEAR within 5% of its 250-session
    high; M20 lower than 20 sessions ago; BUSY 1.5 times its usual volume; THIN less traded than the middle stock;
    WILD a larger usual day than it; SMALL; MKT the market fell). A pattern: yes, no or either for each: 3^13 =
    1,594,323 (26 qubits). Its past profit: the mean over closes of its fitting stocks' plain trade (2 or 3
    sessions, cut at 30%) less a round trip's costs, less the average stock's trade. Read: trades ended before
    the month. Allowed: a fit at 60% of the closes read, and at 100.
  - The table of all patterns is made by `spread` (cells to patterns, one fact at a time); a walk through the
    history for both holds takes about two minutes, with five scrambled histories about nine.
  - Picked on counts on 2023 before declaring: at 40% allowed the trader traded 1.4 to 1.7 a week with months of
    three; at 60%, 1.8 to 2.0 and never under five. Cap: two buys in any five sessions. The pick: the most
    traded fitting stock. Angles: one reading in the best 0.1% at 2.41% (ceiling 4.82%).
  - Eight candidates (MEAN or SURE x 2 or 3 sessions x H or R), the ninth run's order. Declared 4e57281.
  - The study (34 months; 3ec3966): the routine's best of 100 readings at 0.03% of all patterns (blind tries
    0.4% to 1.1%), never the truly best. The best pattern's past profit +0.33% / +0.41% a trade against +0.08% /
    +0.19% in scrambled histories (above all five in every search). Past profit against the next month's, all
    211,000 allowed patterns: rank agreement +0.16 / +0.13 (29 and 28 of 34 months); the 1,000 best then made
    -0.09% / -0.02% a trade after costs (all: -0.27%). The routine's own pattern the month after: -0.21% /
    +0.08% (MEAN), -0.24% / -0.11% (SURE); a different pattern every month. Truly best (MEAN): +0.08% / +0.20%.
  - Month-ends: MEAN-3H $511.61 (worst $431.07, 1.84 a week, 56% of trades made money, mean trade +0.61%; blind
    draws $500.75, ahead in 19 of 34, p 0.30; any fitting stock $502.62; the truly best pattern $496.45),
    SURE-2H $508.15 (one month at $902.78; without it $496.19), MEAN-3R $507.42, MEAN-2R $506.36, MEAN-2H
    $506.32, SURE-2R $498.27, SURE-3R $497.11, SURE-3H $495.62 (out). The menu held $507.11, SPY $507.52.
    Chosen: **MEAN-3H**.
  - November 2-30, run once (942a17b): **$546.42 from $500** (costs $2.04, lowest close $480.84 on Nov 24).
    Pattern: a mid cap that fell the day before, moved 1.5 usual days or more today on heavy volume, under its
    50-session average, more than 5% under its high, lower than 20 sessions ago, not thin, wild. Trades: CRS
    -0.2%, SNX -2.5%, WULF +9.9%, CRS -1.5%, WWD +6.3%, FSLR -6.5% (stop), WULF -12.6% (stop the same day), SMTC
    +27.3% (Nov 25 to the last close; Semtech in its results week, bought at the open at $80.58 after a 17% fall,
    $102.66 at the month's end; both prices agree with Stocklake's history). Beside it: cash $500.00, SPY $482.05, IWM $485.24, the menu $487.67, the
    truly best pattern $434.70, blind tries' pattern $439.68, blind draws $438.85 to $539.81 (middle $495.23, 0
    of 20 above), any fitting stock $434.33 to $575.61 (middle $501.63, 3 of 20 above).
  - After the fact: the eight ended $490.68 to $546.42 (4 above $500); the routine's twenty other seeds $399.03
    to $569.94 (middle $474.75; 5 above $500, 2 above the run); the pattern over all its fitting stocks made
    -0.13% a trade in November (46% place, the middle); November's best pattern (+4.5% a trade) had made 0.00%
    before. Measured afterwards (`challenge10 gross`): without costs the rank agreement is +0.07 / +0.08 (28 of
    34) and the 1,000 best then made +0.16% / +0.33% a trade before costs; a round trip costs 0.1% to 0.8%.
  - How to say it: the search works and what it finds is the bounce after a heavy-volume fall, about the size
    of its costs; the month's gain was one stock in the last three sessions, and the routine's other readings
    mostly lost. A real machine cannot do the scoring step (a backtest, not a sum over pairs of qubits); an
    ordinary computer checks every pattern in minutes. Never the $546.42 as the routine finding profit.
- The eleventh run (2026-12-15, the same thread): "Now try giving some aid like some human nature, economics and
  other literature. And see if it can do something better". Read as: the tenth run with thirteen facts the
  literature names, each with its good side for a buyer, and three arms. `brain/challenge11.py`
  (`python -m brain challenge11 data|angles|counts|study|run|show|after|pattern`), `tests/test_challenge11.py`
  (13 tests), `research/challenge/angles11.json`, `study11-`, `run11-`, `after11-2026-11.json`.
  - The facts and the literature's side: LOSER (a three-session fall of a usual three-session move or more; yes),
    MOM (higher than 126 sessions ago, the last 20 left out; yes), NEAR (within 5% of the 250-session high; yes),
    GAIN (above the dollar-weighted average close of 250 sessions; yes), LOTT (largest one-day rise of 20 sessions
    above the middle stock's; no), BUSY (1.5 times usual volume; yes), PEAD (last results 1 to 60 sessions ago met
    by a rise; yes), PROFIT (roa above 0; yes), DILUTE (shares up more than 5% in a year; no), CHEAP (book to
    price above the middle; yes), IND (industry beat the market over five sessions; yes), SHORT (short interest
    above the middle; no), INSIDE (officers or directors bought in 63 sessions; yes). Accounts, short interest,
    insiders, industry: the sixth run's readings (`brain/wide.py`); small caps from its saved files, mid caps
    built by `challenge11 data` into `var/challenge11/` (about 25 minutes).
  - The mid caps had no insider trades in the bank. Collected for this run: `python -m brain insiders <the 430>
    --start 2021q1` (the quarterly data sets, then Forms 4 of the last 120 days; hours in one process: the bank
    and the SEC rate limit are safe for several processes on separate tickers with `--live-only`). It stops at a
    ticker SEC no longer lists (BKH): restart on the rest.
  - Arms: FREE (all 3^13 patterns), LIT (the 2^13 that never go against the literature; `lit_ids`), SUM (no
    search: the most facts on the literature's side, ties to the most traded). 12 candidates (arm x 2 or 3
    sessions x H or R). `challenge10.pass_hold` now takes `views` (the searches to make, each with its patterns
    and angles), `watch` (patterns whose month-after profit is returned) and `need`; its defaults reproduce the
    tenth run's saved study.
  - One change, on counts on 2023 with no profit read: these slow facts let through patterns one or two stocks
    fit and then leave (the free arm: 1.74 trades a week, months of one and two). `NEED = 5`: a pattern must be
    fitted by five stocks or more at 60% of the closes (2.08 to 2.12 a week, never under 7 in a month). Declared
    23b36d5, with the bar for "better": above the tenth run's $511.61 on average and ahead of blind draws at p
    under 0.05.
  - The study (34 months; 4a67663). Each fact alone, the literature's side less the other, a trade after costs,
    two / three sessions: LOSER +0.05% / +0.07% (23 of 34 months both), BUSY +0.06% / +0.08% (21, 23), GAIN
    +0.02% / +0.04% (22, 24), MOM +0.01% / +0.03%, DILUTE 0.00% / +0.02%, NEAR 0.00% / -0.01%, PEAD -0.01% both,
    INSIDE -0.04% / -0.05%, CHEAP -0.05% / -0.04%, PROFIT -0.06% / -0.08%, LOTT -0.06% / -0.09%, IND -0.06% /
    -0.09%, SHORT -0.09% / -0.10% (10 of 34 both). Every side lost to the average stock after costs. The count:
    rank agreement +0.0008 / +0.0038.
  - The search: best of 100 readings at 0.02% to 0.05% (blind tries 0.5% to 1.0%); the truly best read in 0 of 68
    (FREE) and 21 of 68 (LIT). Best pattern's past profit: FREE +0.07% / +0.23% against scrambled -0.09% /
    -0.04% (34 of 34); LIT -0.16% / -0.13% against -0.17% / -0.13% (1 and 11 of 34). The month after: the
    routine's -0.05% / -0.30% (FREE), -0.14% / -0.14% (LIT); the truly best -0.24% / -0.21%, -0.20% / -0.08%.
    Rank agreement past to next month: FREE +0.054 / +0.013, LIT +0.102 / +0.037 (the tenth run +0.162 /
    +0.132); the best by the past then made -0.21% / -0.20% (FREE), -0.23% / -0.27% (LIT). Free patterns asked
    for 5.9 to 6.8 facts, 3.9 to 4.8 of them against the literature.
  - Month-ends: FREE-2H $510.98 (middle $498.88, worst $452.15, best $633.93; without its best two months
    $504.13; blind $497.98, ahead 23 of 34, p 0.03; truly best $499.77; blind tries' pattern $509.08), LIT-3H
    $508.49 (blind $496.75, 22 of 34), FREE-2R $507.93, LIT-3R $505.87, LIT-2H $504.05, LIT-2R $503.52, SUM-3H
    $501.77, SUM-3R $501.28, SUM-2H $499.78, SUM-2R $499.26, FREE-3R $497.76, FREE-3H $496.30 (out). The menu
    held $507.11, SPY $507.52. Chosen: **FREE-2H**. By the bar: **not better** than the tenth run.
  - November 2-30, run once (54404fb): **$489.15 from $500** (costs $2.68, lowest close $478.04 on Nov 16).
    Pattern: not a three-session loser, not higher than six months ago, above the average price paid, cheap to
    book, industry led, sold short more than the middle (three of six answers against the literature; past
    -0.10% a trade). Trades: RF +2.3%, EVRG -2.5% (stop), RF -0.2%, CAG -2.3%, PTEN -7.1% (stop; prices agree
    with Stocklake), CPB +2.4%, PVH +2.2%, EPR +1.1%. Beside it: cash $500.00, SPY $482.05, IWM $485.24, the menu
    $487.67, the truly best pattern $559.55, blind tries' pattern $478.08, blind draws $469.39 to $560.83 (middle
    $497.33, 14 of 20 above), any fitting stock $474.82 to $555.75 (middle $505.27, 15 of 20 above).
  - After the fact: the twelve ended $473.37 to $520.27 (5 above $500, middle $491.83; LIT-3H first, LIT-2H
    last; SUM $507.28 and $483.28); FREE-2H's twenty other seeds $419.46 to $549.48 (middle $495.02).
  - How to say it: the aid did not help. At two or three sessions after costs most of the famous effects pointed
    nowhere or the other way on these stocks in 2024-2026; the search kept to the literature found nothing above
    luck; left free it bet against the literature and its patterns lasted less than the chart patterns. That
    does not refute the literature (months, all stocks, long and short, before costs). Both Novembers are one
    draw each.
- "show me the trades" (2026-12-06): `python -m brain challenge2 trades [--no-limit]` prints every order (10 in the
  run closed at $1,000, 31 with no limit), recomputed from the bank and checked against the saved run; the stock
  run's orders are in `challenge show`. A row dated Nov 6 opens at 7 pm New York on Nov 5.
- Yahoo's currency rows: `close` equals `open` (a snapshot at the row's start); the high and low cover the 24 hours
  after; summer rows are dated a day early (Sunday to Thursday). Use the next row's open as the day's end.

## Flash loans on paper (2026-12-08; `docs/FLASH.md`, `brain/flash.py`, `research/flash/`)

- The person, after the challenge with no borrowing: "what about flash loan, and can we do that?", "but can we use
  that?", then "yes, build the paper study". Answered first: a flash loan is borrowed and repaid inside one
  blockchain transaction, so it cannot hold a bet, has no paper version (doing one is a real trade) and this repo
  places no orders; warned about flash-loan "bot" scams. Then built a study of what others did.
- `python -m brain flash plan|collect|measure|show|after`. Reads Ethereum's public events for 2026-12-01 to 12-07
  from dRPC's keyless endpoint (read-only; no key, no wallet; about one request a second; 100-block log queries;
  batches of three). Rules committed (68109a0) before any gain was looked at. No address or hash is published or
  committed: raw rows under `var/flash/` only; the engine refuses a summary with one in it.
- The week: 51,625 flash loans in 45,719 transactions, $158.62 billion borrowed (Morpho, free, $147 billion).
  The 1-in-12 draw (3,747 transactions, none unread): 76% trading, 16% own loans, 4% liquidations, 4% other.
- Trades (declared): about $2.6 million a week; the trader 60%, the builder 32%, burnt 8%, the lender 0%; the
  middle trade borrowed $3,773, gained $1.19, left its trader $0.06; 81% left under $1, 18% lost; the best five
  traders took 91%. Liquidations: about $10.3 million, 93% to the builder, the trader 5%.
- After the fact (`flash after`, on the card under its own heading): two transactions that paid the builder under
  $1 are 56% of the trades' gain and are probably people moving their own money; without them about $1.1 million,
  the trader 10%, the builder 73%, burnt 17%; occasional traders lost $3,077 between them; regulars (153
  contracts) made $12,813 in the draw; 2 cents gained per $1,000 borrowed. Nearly all the gain came on Dec 3-5,
  when ether fell from $1,618 to $1,327; the calm days were about zero.
- Say it as: the winners' side only, one stormy week, a 1-in-12 draw, kept valued at the day's opening price.
  Not a forecast, never an edge, never a reason to try a flash loan. A new week is a new study with its own id.

## The quantum machine (2026-12-10, at the person's request; `research/quantum/`)

- Not about markets. The person's idea: a network whose neurons are qubits ("each neuron free and in
  superposition just like a qubit"), run all at once, each choosing its value, with a quantum algorithm on top.
  Then: "we are trying to make a compute model quantum one not ai". So the goal is a machine that runs quantum
  computations on a normal computer without storing the full list of 2^n numbers.
- Everything is a noiseless simulation in numpy (torch, scikit-learn, scipy and pymatching were pip-installed for
  some scripts). The scripts are in `research/quantum/`; the first lines of each say what was fixed before it ran.
  They were written in a scratch folder and copied here; they import each other by file name, so run them from
  inside that folder.
- As a learner (experiments 1-6): no edge on ordinary data. Rings: the quantum circuit 94.0-97.5% against
  99.3-99.5% for a 17-number network. Digits 8x8 (64 inputs): the person's design (4-state neurons that share
  small tables with their neighbours; in physics a matrix product state) 97.2% by gradient training and 98.4% by
  sweep training with tables up to 16 (30,528 numbers), against 98.5% for an 8,260-number network. Parity of
  16-64 bits: 50% for every model and both trainings. The one win was on quantum data: telling tangled from
  untangled 4-qubit states from physical copies, 98.9% against 84.7% with 16 copies (training found the swap
  test by itself, five starts of five). The Grover-style readout (amplitude estimation) halves the error of the
  estimated chance at large budgets, helps decisions only at 32-144 circuit calls, and 1% noise a call removes it.
- As a computer (experiments 7-11). `qc_lib.py` (tables only): GHZ and a hidden-string circuit at 100 qubits,
  Grover at 30 qubits (232 numbers, all 25,735 steps); it loses random circuits as layers grow (16 qubits, 12
  layers: 9.7% to 92.2% held for tables 4 to 32). `easy_lib.py` adds a ledger for the easy gates (H, S, CNOT; a
  stabilizer tableau) and folds one hard gate (T) into each unused qubit: exact at 200 qubits, 200 layers and 200
  hard gates; about a dozen hard gates past one per qubit it starts losing the state (60 qubits, 72 hard gates:
  88.7% kept). `machine.py` is the merged machine: ledger or tables only, any rotation about Z, single readings
  with their exact chance, and tidying (moving untangling easy gates into the ledger), which helped a little (40
  qubits, tables up to 32, 64 hard gates: 0.32 kept against 0.27). Three single readings at 60 qubits with 60
  hard gates took 614 seconds.
- Noise (`noise_lib.py`, `noise_run.py`): random flips carried through easy gates. Checked: 200 of 200 random
  circuits against the full list; the repetition code against its formula; the 7-qubit Steane code corrects 21 of
  21 single errors and beats a bare qubit up to an error chance between 6% and 10%; the surface code (distances
  3-11, up to 241 qubits, PyMatching as the decoder, perfect checks) crosses near 10% (known: about 10.3%).
- Particle chains (`chain_run.py`): the transverse-field Ising chain in time steps. 14 magnets match the full list
  to 4-5 decimals; 100 magnets match the exact free-fermion solution until the tables fill: to about time 2, 3 and
  4 for tables up to 8, 16 and 32. The run with tables up to 64 was stopped at the 30-minute limit.
- Purpose-built for one problem (experiment 12; the person: "what if we design the model on ... a molecule
  simulation or simply physics simulation algorithm"; `ground_lib.py`, `ground_run.py`): the lowest-energy state
  of a chain of magnets by sweeps (two-site DMRG), with and without the conservation rule built into the tables
  (the number of up-magnets; only allowed entries stored). Told the person to shape the network around the answer
  (the lowest-energy state), not around the quantum computer's steps. Checked: 8 and 12 magnets to 15 decimals;
  20 magnets against the full list (tables up to 64: error 5e-13 XX, 1e-12 Heisenberg); 100 magnets XX against
  the exact formula (5.4e-7 at tables 64, 2.0e-9 at 128). The rule gives the same energy with 4-5 times fewer
  numbers (100 magnets, tables 64: 150,110 against 731,816) and smaller problems to solve; at about equal storage
  it is about 90 times closer (5.4e-7 with 150,110 numbers against 4.8e-5 with 187,048). The general machine,
  cooling in small time steps, reached the same accuracy as sweeps at the same table size (100 magnets XX,
  tables 16: 1.5e-3 against 1.7e-3) but took 87 seconds against 1.9 and stored 94,760 numbers against 11,248.
  Heisenberg at 100 magnets has no exact check here: its reference is the rule solver at tables 128
  (-44.1277398907).
- A real molecule (experiment 13, 2026-12-11, "go ahead"; `mol_lib.py`, `mol_check.py`, `mol_fast_check.py`,
  `mol_run.py`, `mol_big.py`, `mol_work.py`, `b2_lib.py`, `b2_check.py`; what they printed is in
  `research/quantum/out/`; pyscf and block2 were pip-installed). Chains of hydrogen atoms in the standard minimal
  description (STO-6G, one orbital an atom). Each atom is one 4-state unit (empty, down, up, both: the person's
  4-state neuron). The molecule's whole energy rule (every term; numbers under 1e-13 count as zero) becomes one
  table per atom, exactly. The sweep solver has two rules built in (the numbers of up- and of down-electrons) and
  keeps everything in blocks, one per electron count. Pass mark fixed before the runs: 0.0016 hartree
  ("chemical accuracy").
  - Checks: the tables against the plain sum of terms, 1e-15. On H2 to H8 the solver reaches the exact answer
    (the full list, PySCF) once its tables are as large as the chain can need, from three starts (H8: 5e-13).
    The block-by-block step equals the plain step in every one of 4,647 applications.
  - H4 to H12 against the exact answer: within the mark at tables of 32 for every chain and both spacings (H12:
    +3.2e-4 at 1.8 bohr with 2,928 numbers against a full list of 853,776; +3.4e-6 at 3.6 bohr). At tables of 16
    it fails at 1.8 bohr from H8 on (H8 +1.64e-3, H12 +5.1e-3). H8 gave the same answer from four starts.
  - Stretched chains (3.6 bohr) are where the standard methods fail: CCSD(T) is off by -0.015 (H4) to -0.205
    (H12) and did not converge on H8, H20 or H30; tables of 16 are within 1.3e-4 on H4 to H12, 3.3e-4 on H20
    and 7.1e-4 on H30. At 1.8 bohr CCSD(T) is good on short chains (H12 +3.6e-4), just inside the mark on H20
    (+1.3e-3) and outside it on H30 (+3.0e-3).
  - Past the full list: H20 (40 qubits; the list would be 3.4e10 numbers) and H30 (60 qubits; 2.4e16). No exact
    answer exists there, so the reference is block2 (the same kind of method, written by others, tables of 500
    and 300, the spin rule built in too; within 4e-11 of the exact answer on H4, H6, H10 and H12).
    H20 at 1.8: +1.5e-2, +1.5e-3 (just inside the mark), +5.9e-5, +1.8e-6, +2.6e-8 at tables of 16, 32, 64, 128,
    256; 2,000 to 237,694 numbers (3,285,536 without the rules); 7 to 607 seconds a size.
    H20 at 3.6: +3.3e-4, +1.9e-5, +2.5e-7, +2.8e-9, -1.7e-10.
    H30 at 1.8: +4.4e-2 and +3.9e-3 (both fail), +2.6e-4 (35,556 numbers), +1.4e-5 at tables of 16, 32, 64, 128.
    H30 at 3.6: +7.1e-4, +4.6e-5, +1.2e-6, +1.9e-8 at tables of 16, 32, 64, 128 (128,648 numbers at 128).
  - What went wrong on the way. The first version (one table per qubit) got stuck: H6 stayed +2.2e-3 above the
    exact answer at every table size, because with the rules built in a pair of qubit tables cannot bring back
    an electron count its neighbours dropped. One unit per atom fixed it. The first exact-answer call crashed at
    H8 (a wrong option name). The reference program at tables of 1,000 used 10 GB and was stopped; at 500 it had
    moved 1e-10 from 250 on H20. On H30 at 3.6 its first stage (tables of 150) was 1.3e-3 above its second.
  - Say it as it is. This is the density-matrix renormalisation group for chemistry (White and Martin 1999; Chan;
    block2 does it better and faster), built by hand. "Numbers" counts the answer; while working the solver kept
    more (H20, tables of 64: 21,020 for the state, 499,253 for the energy rule's tables, 3.3 million for its side
    tables; still 10,000 times under the full list). A hydrogen chain in a minimal description is the friendliest
    case: a line, one orbital an atom. At a fixed table size the error grows with length (tables of 32: H12
    3.2e-4, H20 1.5e-3, H30 3.9e-3). A real molecule in three dimensions with a fuller description needs far
    larger tables. The reference for H20 and H30 is another program of the same kind, not an exact answer.
- Molecules that are not a line (experiment 14, 2026-12-11, "how about a molecule or a protein folding";
  `mol2_lib.py`, `mol2_check.py`, `mol2_run.py`, `mol2_run_cases.py`, `mol2_ref.py`; outputs in
  `research/quantum/out/mol2_*.out`). Water (6-31G, 13 orbitals = 26 qubits, full list 1,656,369) and nitrogen
  (6-31G, two innermost orbitals kept full, 16 orbitals = 32 qubits, full list 19,079,424), each at its normal
  shape and with its bonds at twice their length. Orbitals from Hartree-Fock. Fixed before the runs: the pass mark
  (0.0016 hartree), two starts with the worse one deciding, and two orders of the orbitals along the solver's
  line: 'energy' (lowest first) and 'talk' (orbitals that interact most sit together; the Fiedler order of the
  exchange numbers).
  - Two things the chains did not need. (1) A shake: plain sweeps got stuck on small test molecules (N2 in STO-6G
    stayed +2.0e-3 above the exact answer at every table size, from three starts); a small random shake of each
    pair in the first two of four sweeps a size (the usual remedy) reached the exact answer on water, LiH and N2
    in both orders from three starts. (2) The order: it changes the error by ten to a thousand times.
  - Water, normal: 'talk' passes at tables of 64 (+2.4e-4, 9,717 numbers; +2.3e-5 at 128; +1.4e-6 at 256);
    'energy' only at 256 (+2.0e-4; +1.64e-3 at 128). CCSD(T) is good here (+5.2e-4).
    Water, stretched: 'talk' passes at 64 (+5.8e-4; +6.1e-5 at 128); 'energy' at 256 (+4.8e-4). CCSD(T) -4.8e-3,
    three times outside the mark.
  - Nitrogen, normal: 'talk' passes at 128 (+5.2e-4, 48,904 numbers; +2.2e-3 at 64); 'energy' fails at every
    size run (+9.0e-3 at 128). CCSD(T) +1.8e-3, just outside.
  - Nitrogen, stretched (breaking the triple bond): missed at the sizes first run, passed at 256 on a second run,
    and not reproducible as built. The exact answer had not finished after 36 minutes and was stopped; the
    reference is block2 at tables of 1,000 (-108.84770946; 1.1e-7 from its value at 500; on normal
    nitrogen the same setting was 6.7e-7 above the exact answer).
    First run: 'talk' +8.9e-3 at 128 (and +6.7e-2 against +2.1e-1 from the two starts at 64); 'energy' +4.8e-2.
    'talk' was then run again up to 256 and came out differently: +1.1e-2 at 64, +1.9e-3 at 128 (just outside),
    +2.1e-4 at 256 (147,613 numbers). Hartree-Fock's orbitals are not unique there (pairs of equal orbitals can
    mix freely): the order and the term count changed (43,313 against 43,133), and CCSD(T) gave -0.255 in the
    first run and did not converge in the second. Say both runs.
  - Say it as it is. At these sizes the full list is the easier way: PySCF's exact answer for water took 11
    seconds, the tables minutes, and the solver's own working tables are larger than the answer's numbers. The
    runs show the design carries over to real molecules when the orbitals are put in a good order and the solver
    is shaken; they do not show a molecule the full list cannot reach. At small tables the answer can depend on
    the start. Protein folding is not this problem: thousands of atoms moving into shape, done in practice by
    learning from known structures (AlphaFold) and by classical simulation; the electron problem matters in the
    small working centres of some proteins (metal clusters in enzymes), where researchers use this kind of method
    at sizes far beyond what was run here.
- Speed (2026-12-11, "its so slow"; `speed_run.py`, `speed_check.py`, `speed_pro.py`, outputs in
  `research/quantum/out/speed_*.out`). Where the time went: each pair of tables was solved to 1e-11 with about 25
  steps when the energy only needs about 1e-6 (its error is the square of the pair's leftover), every table size
  got three or four sweeps, and a quarter of the time was bookkeeping (placing pieces into blocks one index at a
  time). Now: `Molecule.tol` and `.kmax` (defaults unchanged, so experiments 13 and 14 reproduce), a lighter
  schedule (`speed_run.after`: one shaken and one clean sweep a size, one more at the last size), and blocks
  filled by plain slices. Same errors, less time, up to tables of 128: water 42 s to 10 s (+2.31e-5 both),
  nitrogen 83 s to 18 s (+5.2e-4 both), the 20-atom chain 155 s to 44 s (+1.78e-6 both). Water is inside the pass
  mark after 3 seconds. The checks still hold (block step equals plain step; exact answers reached on the small
  molecules with the lighter schedule).
  For scale, block2 on the same three problems (18 sweeps, its tables of 50 then 100): 18 s, 10 s and 24 s, with
  errors 3 to 30 times smaller than ours at 128 (+2.0e-6, +1.5e-4, +6.1e-8): it is compiled and has the spin
  rule built in, which makes each of its tables worth about three of ours. What is left to gain here is that:
  compiled code and the spin rule. Much of the waiting on Dec 11 was not the solver: every case was run from two
  starts in two orders at five sizes, and the exact answers for comparison took the longest (36 minutes unfinished
  for stretched nitrogen).
- What is already taken (2026-12-12, "need to come up with something new"; one web search each, abstracts only,
  not read in full). (1) The ledger joined with the molecule solver: "Clifford augmented density matrix
  renormalization group for ab initio quantum chemistry", arXiv 2506.16026 (June 2025; H2O, NH3, C2, N2), with
  relatives 2405.09217, 2505.08635 (matchgates and Cliffords), 2510.04164. (2) A learner that picks the order of
  the orbitals: arXiv 2304.14176 (a model predicts the mutual information, used for the order); RLEASE, arXiv
  2606.07879 (June 2026); arXiv 2611.19049 (Nov 2026). (3) A network that rewires itself: "Automatic structural
  optimization of tree tensor networks", arXiv 2209.03196 (2023); chemistry uses since arXiv 1008.4607 (2010);
  arXiv 2103.01111 (2021) says pair information alone does not settle a tree's shape. Check an idea against the
  literature before building it.
- Experiment 15 (2026-12-12, "new to science"; `keep_lib.py`, `keep_check.py`, `keep_run.py`, `keep_fair.py`,
  `keep_sum.py`, outputs `out/keep_*.out`). The gap was taken from arXiv 2606.12056 (June 2026, read in full: it
  already has the good-order baselines, the 20 kinds of two-qubit Clifford gate, and "the trick is worth about
  twice the table size"). Its own words: "due to the loss of U(1) symmetry, it is more expensive in practice.
  Future work needs to investigate the possibility of restoring U(1) symmetry, e.g., by only considering U(1)
  preserving Clifford disentanglers." That was tested.
  - Worked out, and checked by listing all 720 gates: a Clifford gate that keeps the electron count can only
    relabel seats and change signs (16 of the 720 gates, 4 of the 20 kinds: none, sign, swap, swap-with-sign). It
    never mixes arrangements, so it cannot untangle.
  - Declared test (the docstring of `keep_run.py`; amended once with the reason: random starts at small tables
    got trapped, so every run starts at table size max(M, 32) and is cut down). Nitrogen and water in the small
    basis and a 3x4 hydrogen sheet; gate sets: none, reorder, count-keeping, parity and sym (my extension: keep
    the even/odd rules of up and down electrons and the mirror labels instead of the counts; 20 or 12 of the 20
    kinds are then allowed at a bond), all 20. Result (`python keep_sum.py`): all 20 kinds gained 10.3x on average
    over 5 cases (nitrogen 23x, 272x, 5x at sizes 8, 16, 32; water 2.2x; the sheet 1.7x), so the program
    reproduces the published trick (their nitrogen figure to within 2x at sizes 8 and 16, not at 32: mine 1.2e-6,
    theirs about 3e-8). Count-keeping gates gained 1.02x (share of the gain kept 0.01: it gives the gain up).
    Parity-keeping gates gained 11.1x (all of it), but the blocks saved little memory (numbers stored on
    nitrogen 1,219 of 1,456, 4,525 of 4,784, 7,906 of 14,448; water 375 of 742; the sheet 7,850 of 7,852),
    because the gate search spends the labels.
  - Equal memory (`keep_fair.py`, declared): the plain block machine of experiments 13-14, with no gates, was
    better everywhere. Nitrogen: the trick at size 16 holds 6,824 numbers for an error of 1.4e-5; the block
    machine holds 5,839 for 5e-9. Water: 1,192 numbers for 5.4e-5 against 738 for 3e-14. The sheet (both far
    from the answer): 8,872 numbers for 0.22 against 8,673 for 0.17.
  - Stopped for time, say so: the sheet at size 32 (after two of five gate sets of the first start) and water in
    the larger basis (never started). A first nitrogen run on unsymmetrised orbitals from random starts is kept
    as `out/keep_n2s.out` (trapped at size 8; count-keeping looked like 3x at size 16; with symmetric orbitals
    that vanished). One run stopped on "SVD did not converge"; `keep_lib.svd` now falls back to the sturdier
    routine and nitrogen at size 32 was run again (`out/keep_n2s_32.out`).
  - How to say it: a small negative result that I could not find published (one search each, not conclusive;
    not peer reviewed; small molecules; my own gate search, which gains less than the paper's at size 32). The
    fix the paper suggests cannot work and here is why; keeping yes/no rules instead keeps the gain but not the
    memory saving; at equal memory the plain block machine is better at these sizes.
- Experiment 16 (2026-12-12; the person's three tweaks: "change complex neurons from 4 neurons in it, to just 2
  so it makes up one qubit, and also ... one qubit but with 4 possible states"; "sub neuron exisitng is itself a
  number, so why need to store number"; "solve the interferce part ... if algorithm provides it then best, if
  not learn how it is done and recognise the pattern and apply it here"). `walk_lib.py`, `walk_check.py`,
  `walk_run.py`, `walk_grover.py`, `walk_sum.py`, outputs `out/walk_*.out`.
  - Units. A 4-state unit holds exactly what two 2-state units hold. Tables at equal size (the same memory
    when no blocks are used), 2-state units (`keep_lib.Dense`) against 4-state units (`Molecule`): nitrogen
    0.032, 0.0038, 6.2e-6 against 0.034, 0.00069, 3.6e-6 at sizes 8, 16, 32; water 1.2e-4, 7.3e-8 against
    7.6e-5, 1.5e-8 at sizes 8, 16. The 4-state unit is equal or up to 5 times better. (The 4-state runs used
    the fast schedule and the worse of two starts, the 2-state runs the best of three: a handicap for the
    4-state side.) The 4-state unit stays.
  - No stored tables. One lit sub-neuron per unit is one arrangement; a quantum state is many arrangements at
    once, each with a size and a sign, and those are the numbers. Taken literally, the person's idea is: keep
    only the lit arrangements and a whole number of signed "walkers" on each. That is a published method
    (FCIQMC: Booth, Thom, Alavi, J. Chem. Phys. 131, 054106, 2009; the "initiator" rule: Cleland, Booth, Alavi,
    J. Chem. Phys. 132, 041103, 2010); nothing here is new to science. One step: every walker tries one move
    and may leave a child, walkers on high-energy arrangements die, and a plus and a minus walker on the same
    arrangement delete each other (the interference). Checks pass (`walk_check.py`: the rule between
    arrangements gives the exact energy on H4 and water; the random moves are fair; without signs the lowest
    energy is 0.074 below the true one on water, which is where a walk without cancelling heads).
  - Declared test (the docstring of `walk_run.py`; R1 = mean error under 0.001 and every start within 0.002).
    `python walk_sum.py`:
      water, small basis (441 arrangements), 5,000 walkers: off +-0.02 (noise), on +0.0001, 99 lit
      nitrogen, small basis (14,400), 20,000 walkers: off +0.1 to +0.4, on +0.00004, 1,162 lit
      water, 6-31G (1,656,369), 10,000 walkers: off +-0.2, on (plain) -10.6 to +1.2 (each walker alone on its
        arrangement, nothing meets, nothing cancels), on with the initiator rule -0.0007, 4,646 lit
    R1 and R2 (cancelling is what does it) hold on all three. R3 (no tables pays): by the declared rule it
    pays on water (4,646 lit arrangements against the block machine's 9,717 numbers at table 64), which I had
    expected to fail. Say it with its caveats: a lit arrangement costs two whole numbers (which one, how many
    walkers), so the memory is about equal; the walk's error is a noisy average over 5,000 steps (starts
    spread 0.0015) while the tables gave 0.00023 with no noise.
    The two long runs (two starts each, 100,000 walkers):
      water, 6-31G: off -0.22 and -0.34; on (plain) -0.00001 and -0.00004, 41,862 lit; with the initiator rule
        -0.0003 and +0.0002, 23,217 lit
      nitrogen, 6-31G, 2 frozen (19,079,424 arrangements): on (plain) +1.8 and -0.4 (each walker alone again);
        with the initiator rule -0.0005 and -0.0002, 60,148 lit
    So plain cancelling works once there are enough walkers for plus and minus to meet: a traced re-run on
    water shows the walk stalling near 32,000 walkers while the signs sort out, then growing again (the
    published "plateau"); 10,000 walkers were below it, 100,000 above. Below it the initiator rule is what
    saves it. R3 on nitrogen: does not pay (60,148 lit arrangements against the block machine's 48,904 numbers
    at table 128, error 0.00052). So R3 is one each; in memory the walkers and the tables are about level at
    these sizes, and the tables are steadier. My written guess (water fails, nitrogen close) was wrong on water.
    The equal 41,862 in two starts was checked and is a coincidence (the count moves between 40,800 and 42,400).
  - Interference at the end of an algorithm (`walk_grover.py`, declared): the search of experiments 1-5 with
    walkers and a budget (thinned at random, fairly, when over it). With no budget it is exact (checked).
    Chance that the read-out gives the marked arrangement, by budget as a multiple of the 2^n arrangements:
      n=8: 0.39 at 4x, 0.95 at 16x; n=10: 0.09, 0.93; n=12: 0.001, 0.84; n=14: 0.000, 0.62 (0.985 at 64x);
      n=16: 0.22 at 16x, 0.97 at 64x. At 1x or less: 0.00 everywhere. Cancelling off: 0.00 at every budget.
    Declared reading: interference does not survive with few walkers; the budget needed is 16 times 2^n up to
    n=14 and 64 times at n=16, and the multiple grows with n. Counting walkers costs more than storing the
    2^n numbers there. Why: to cancel, both partners must be in memory; a molecule's answer sits on few
    arrangements, a search uses all of them equally.
  - How to say it: interference is already inside the tables (the numbers carry the signs; that is what they
    are for) and inside the ledger (exactly, for its special steps); the walkers need it as an explicit step,
    and it works only when plus and minus walkers can meet.
- Experiment 17 (2026-12-12; the person: "subneurons can give output in between 0 and 1. what if we keep one
  subneuron as negative and other positive and intensity decided by output between 0 and 1. so we solve both
  problems"). `solo_run.py`, `out/solo_run.out`. That design gives every unit its own strength and sign and
  keeps nothing about how units go together: it is table size 1. Measured with the experiment-15 program: water
  (small basis) +0.04948 and nitrogen +0.15613 from exact, the same as the Hartree-Fock starting arrangement
  to five digits (target 0.001); table sizes 2, 4, 8 gave 0.031, 0.013, 0.00012 on water and 0.117, 0.064,
  0.032 on nitrogen. Two units that always agree (00 + 11): the best each-unit-on-its-own state overlaps it by
  0.5. How to say it: the idea does hold strength and sign for each unit (2 numbers a unit); what the tables'
  numbers hold is the linking between units, and the sign belongs to a combination, not to a sub-neuron.
- Experiment 18 (2026-12-12; the person: "change the neuron to opaque, no one can know what is going on, just
  like a qubit, neither you, nor computer, no one. make it happen and also make a way for big neuron to deliver
  the answer with sign and amplitude"). `seal_lib.py`, `seal_check.py`, `seal_run.py`, `seal_links.py`, outputs
  `out/seal_*.out`.
  - What it is: the state lives in a separate process; the outside holds only a pipe. Two requests are served:
    run (steps, then measure: random, chance = amplitude squared, the state is used up) and judge (how far a
    delivered answer is from the truth, as three summary numbers; the truth never leaves). Everything else is
    refused. Secret states are drawn inside from the operating system's randomness. Said plainly to the person:
    on a normal computer the numbers must exist somewhere; sealing hides them from every other program and from
    me, it does not make them free or smaller. A real qubit's are held by nature.
  - Checks (`seal_check.py`, PASS): refusals; outcome frequencies right (spread 1.15 of chance); the first look
    fixes the answer; three linked units give only 000 and 111; plus-plus and plus-minus look the same measured
    directly (answer 1 in 5,084 and 4,963 of 10,000) and give 10,000 to 0 and 0 to 10,000 after one mixing step.
  - Delivery from measurements alone, declared (`seal_run.py`): size by counting, sign by interference (`pair`:
    two arrangements made to differ in one unit, then mixed; `signed`: a helper unit, the Hadamard test; both
    standard). Worst error at 10,000 and at 1,000,000 measurements per read-out: one big neuron, 5 secret states
    0.014, 0.0006; three big neurons (64 arrangements), 3 secrets 0.016, 0.0018; the search state after the
    marking flip 0.010, 0.0011 (marked one delivered -0.7256, truth -0.7264); small water's 12 most frequent
    arrangements 0.009, 0.0010. No wrong sign at 1,000,000 (one of 20 at 100 measurements). D2 holds: error
    falls as one over the square root of the measurements. Water's energy from measurements alone: off by about
    0.1 at 10,000, 0.012 at 1,000,000, 0.002 at 100,000,000 (12 repeats, no bias). D3 fails: about 60 million
    measurements for 0.0016 with this plain estimator, where the open tables read the energy off with none.
  - The person's note, sent mid-run (their earlier work in another project, `rem/quantum/entanglement.py`, not
    in this repo): graph states (a node a qubit, an edge a controlled-Z; "No amplitudes stored, just the
    graph"); entanglement across a cut = the GF(2) rank of the adjacency block, checked against a state vector;
    "K4,4 has 16 edges crossing the cut and exactly 1 ebit"; "97.2% of maximal entanglement"; "Massively
    entangled, zero computational advantage" (Gottesman-Knill); that finding moved that project to routing and
    reach. Built here as a second inside (`seal_links.py`): only links, one row of bits a neuron; measuring by
    bit arithmetic (the rule is in its docstring). Declared and run once: E1 the same statistics as the full
    list in six ways of measuring 12 neurons (spread 0.98 to 1.11, no forbidden outcome); E2 secret links on 64,
    256 and 1,000 sealed neurons learned from outside with 5,312, 70,400 and 1,019,000 measurements: no wrong
    link, no wrong sign in 1,000 random arrangements each; entanglement across a half cut 87.5% to 88.3% of the
    most possible; 1,000 neurons took 32 seconds. D4 and D5 hold. A step outside the family (a small turn of one
    neuron) is refused: it needs the full list.
  - Caught on the way: the chemistry program gave orbitals with different signs from run to run, so the box and
    the reader held different versions of the rule (energy off by 0.079 in about half the runs; fixed with a
    tie-proof sign convention in `water_rule`); the eigen-solver from a random start returned a wrong state (it
    now starts from the Hartree-Fock arrangement and checks its energy); a box started by fork after the
    chemistry library's threads hung (it now starts as a fresh process; the first run's partial output is
    `out/seal_run_first.out`); three positive energy errors looked like a bias and were chance.
  - How to say it: being opaque is not where a quantum computer's power comes from; it is a restriction that
    comes with it. Sealing changes nothing inside (same memory) and makes every answer cost repeats. The
    links-only box is the other side: 1,000 sealed, strongly entangled neurons whose every arrangement's sign
    and amplitude can be delivered, but only in the family a normal computer handles anyway.
- Experiment 19 (2026-12-12; the person, after asking whether the lock keeps the superposition (answer: the
  superposition is there, the lock is not what keeps it): "ok, then lets remove the lock, just make sure
  superposition is there. now if we have superpostion, entanglement and algorithm, what else is needed?").
  `open_run.py`, `out/open_run.out`: the state as a plain list again, every number readable. All four readings
  hold. O1: plus-plus and plus-minus give exactly (1, 0) and (0, 1) after one mixing step; three linked units
  hold only 000 and 111. O2: a 10-unit search read in full after every round ends in the same state as one
  nobody looked at (difference 0; chance of the right answer 0.9995); measured once after round 12 it ends at
  0.2347: looking changes nothing, measuring ends a superposition. O3: small water's signs, amplitudes and
  energy (-75.012404) read off with no measurements. O4, the price: the search on 10 to 24 units: 16.8 million
  numbers and 82 seconds at 24 units; the machine touched 54 billion numbers where a plain look through the
  list needs 8.4 million looks, so simulating the quantum search costs more than the plain way. Answer given to
  "what else is needed": one more ingredient, the small turns (steps outside the easy family; the person's
  linked neurons lacked them, this machine has them); with it the machine computes what a quantum computer
  computes (DiVincenzo's five conditions: it meets starting, steps, staying intact and reading; it fails the
  first, growing without the cost doubling). What is missing is not an ingredient but room: one more unit
  doubles the list (50 units: 9 million GB). Two known ways round it: hardware where nature holds the list, or
  problems with structure that lets most of it be skipped (experiments 6 to 18).
- Experiment 20 (2026-12-12; the person: "what if we dont read and dont store the numbers but extend it to last
  step where we get only the final answer?"). `path_run.py`, `out/path_run.out`: the path machine, Feynman's sum
  over paths (known science). A path is one definite arrangement after every step; a mixing step or small turn
  forks it; the amplitude of a named final arrangement is the sum of the signed weights of the paths that end
  there. No list is kept: a million paths at a time, 60 MB whatever the number of units. It answers the
  amplitude of ONE named arrangement; it does not say which one to ask about. Declared readings: P1 holds (180
  amplitudes on random steps of 10 to 14 units and the search at 2 to 4 units equal the list's, 1e-16). P2 holds
  (60 units, 148 links, 20 forking steps, a small turn on every unit to close so all 2^60 arrangements are lit:
  1,048,576 paths, 1.3 seconds a named arrangement, three amplitudes equal to a second way to nine digits; a
  list would be 9.2e18 bytes). P3, the price: paths double with every forking step: the search needs 16 paths
  at 2 units, 4,096 at 3, 16,777,216 at 4 (4.8 seconds, where the list holds 16 numbers), 1.1e12 at 5 (about 4
  days, not run), 3.3e150 at 10. P4 holds: the answer is the small difference of plus and minus paths (4 units:
  8,396,640 against 8,380,576), so 10 million random paths of the 5-unit search gave -65.8, -12.3, +61.9 for a
  truth of +0.9996 (the sign problem of experiment 16 again). First run (`out/path_run_first.out`): P2's one
  named amplitude was exactly zero in both ways, which checks nothing; the closing step was changed from mixing
  steps to small turns and three arrangements named before P2 was read. How to say it: not storing is
  possible; it swaps room for time. The list doubles with every unit, the paths with every forking step: wide
  and short work suits paths, narrow and long work suits the list, and no way is known that keeps both small for
  every task. A quantum computer walks every path at once.
- Experiment 21 (2026-12-12/13; the person: "what if we make 2 neural networks each containing 24 neurons and
  then join them? will that give us the equivalent of 50 neurons?"). `join_run.py`, `out/join_run.out`. Answer:
  no, unless the links between the halves are paid for. Two lists of 2^24 are two separate machines (33.6
  million numbers; a 48-unit list is 2.8e14). Joined the known way (splitting at a cut: the Schrodinger-Feynman
  hybrid, circuit cutting): steps inside a half work on its list; a link across the join is a fork (left unit
  0: nothing; left unit 1: the right unit's sign flips); the 48-unit state is the sum over the forks' leaves of
  left list x right list, walked one leaf at a time. J1 holds: at 10 + 10 units with 0 to 6 links across, the
  whole state equals the full list's (1e-17) and so does the linking across the join (1, 2, 3, 4, 4.67, 5.25
  for 1 to 6 links). J2 holds: at 24 + 24 = 48 units, amplitudes of named arrangements delivered, and for 0 to
  4 links all 2^48 chances add up to 1.0000000000; linking across the join 1.0000 a link, of the 24 a full
  48-unit state can hold. J3, the price: leaves 1, 2, 4, 8, 16, 32 and 13.6, 26.3, 43.8, 94.0, 154.6, 316.3
  seconds for 0 to 5 links (about 9.9 seconds a leaf); by arithmetic 10 links 2.8 hours, 16 links 7 days, 24
  links 16.8 million leaves, about 1,920 days: the full 48-unit cost again. How to say it: the join is the same
  thing as the small tables' note between neighbours (table size 2^links); it pays when a problem falls into
  two parts that talk little.
- Experiment 22 (2026-12-13; the person, after being told the one problem is the doubling: "what if we store
  something but not everything, like take 20 neurons data we store it, and then scratch it before moving to next
  neurons, is it right? can it work?"). `window_run.py`, `out/window_run.out`: the window machine. Answer: right,
  and it works, when the scratched unit is finished (no later step touches it): it is measured there and then,
  its outcome written down, its half of the list thrown away; a unit not yet touched needs no room. Known
  science (qubit reuse; sweeping a line with a window). The steps: units on a line, layers of small turns and
  links on neighbouring pairs, carried out along a diagonal so units finish early. All three readings hold.
  W1: 14 units, 6 layers: the chance the machine gives each outcome equals the full list's (200 outcomes,
  3e-14), 7 units in play. W2: 1,000 units, 19 layers, 28,473 steps: never more than 20 units in play
  (1,048,576 numbers, 8 MB), 69 seconds, an outcome for all 1,000 units (chance 10^-294.730); the same steps
  from the other end of the line give the same chance for the same outcome (2e-13). W3, the limit: units in
  play = layers + 1 whatever the number of units, so the list doubles with every layer (29 layers: 8.6 GB; 49:
  9e15 bytes); in the search all 10 units are in play to the end, and measuring five of them after round 12
  drops the chance of the right answer from 0.9995 to 0.2579. How to say it: the cost follows how many neurons
  are in play at once, not how many there are; the hard problems are the ones where every neuron stays in play.
  Unlike the path machine it gives a whole outcome for every unit, as a quantum computer would, not one
  amplitude. Same family as the small tables (a line with limited linking across any cut).
- The person's other project again (2026-12-13, a pasted note, "look at this and see what do you think"): its
  "substrate" finds the best configuration of a graph of 6-state nodes by variable elimination (remove a node,
  keep for each state of its neighbour the best it can do; table size d^(treewidth+1); a chain of 200 nodes with
  a largest table of 35 numbers; equal to brute force at 4, 6, 8 nodes), and says a hierarchical overlay keeps
  treewidth at 2.8*log2(N) where an expander has 0.42*N. Checked here in a scratch script (not kept): the
  method is right and exact (brute force equal to nine decimals at 4, 6, 8 nodes; 1,000 nodes in 2 ms; the
  largest table is 36, not 35, for 6 states); it stays exact with signed weights added up in place of the best
  (what an amplitude needs). Told the person: it is the same idea as the window machine (units in play =
  treewidth + 1) and as the small tables; it does not remove the doubling, because for a quantum computation
  the graph is the units and all their steps, and in the search its treewidth is every unit. Two cautions on
  the note: its example is a classical problem (one definite state a node); and by its own formulas 6 states
  with treewidth 2.8*log2(N) is 10^15 numbers at N = 100 and 10^22 at 1,000 (2 states: 10^6 and 10^9), and
  under about 30 nodes the expander's figure is the smaller one.
- Experiment 23 (2026-12-13; the person: "look for memory bank in the repo and see if that can help").
  `once_run.py`, `out/once_run.out`, `out/once_run_first.out`. The memory bank's three ideas set against the
  quantum machine: (1) keep it outside the working space: the list on a disk; arithmetic only: 15 GB holds 30
  units, 1,000 GB 36, a million GB 46; a thousand times the space buys ten units. (3) keep what matters and a
  summary of the rest: already the walkers (experiment 16) and the small tables. (2) keep each thing once: not
  tried before, built here: the list as a tree of halves in which a half that is a multiple of one already
  kept points to it (decision diagrams, QMDD; known science). Readings after a fix: D1 holds (equal to the full
  list on the search at 10 and 16 units and on random turns and links at 8 and 10 units, 1e-14). D2 holds: the
  search with its full rounds at 24, 30, 36, 40 units with 47, 59, 71, 79 pieces kept, in 0.5, 5, 45, 204
  seconds, chance of the right answer equal to the formula to nine digits (the list at 40 units: 1.1e12
  numbers; the list machine took 82 seconds at 24). D3 holds: random turns and links on 6 to 14 units need
  2^n - 1 pieces (16,383 at 14): nothing saved. First run: D2 FAILED at 40 units (a 'chance' of 21.7): the test
  for 'the same piece' rounded to 11 decimals and at 40 units took each round's new piece for the one before;
  changed to 11 significant digits and all run again. Corrections to say: the search is not the hard case for
  memory (its list is nearly all repeats; the tables did it at 30 units in experiment 8); it was the hard case
  only for the path and window machines. What is left for the search is the number of rounds, which doubles
  every two units and which a quantum computer needs too; and in every search test here the program is told
  the marked arrangement, so it tests the machine and finds nothing. Why a library cannot remove the doubling:
  the memory bank works because a question needs a few pages; a quantum step needs every number, and the answer
  is what is left after they cancel.
- Experiment 24 (2026-12-13; the person: "What if we used arrows for direction like downwards for negative and
  upwards for positive and angle of each arrow representing amplitude?"). `arrow_run.py`, `out/arrow_run.out`.
  One arrow a unit on a circle: at angle a the amplitude of 0 is cos(a), of 1 is sin(a); up plus, down minus.
  It is the usual picture of one qubit (the Bloch sphere's real circle) and the same idea as experiment 17. One-
  unit steps turn or mirror the arrow (small turn by t: +t/2; mixing step: 45 degrees - a; flip: 90 - a; sign
  flip: -a). Both readings hold. R1: without links exact (12 units, 300 steps, 2e-15 from the full list) and
  1,000,000 units with one number each in 0.19 seconds, sign and amplitude of a named arrangement delivered.
  R2: links are what arrows cannot hold: two mixed units linked once, and three agreeing units, are held to a
  share of 0.5 by the best arrows; on a line with turns and links (as many layers as units) the best arrows
  hold 0.96, 0.78, 0.53, 0.14, 0.09, 0.05 of the state at 2 to 12 units. How to say it: an arrow is the whole
  of one unit; an arrow for every arrangement holds links too and is the full list drawn as arrows (Feynman's
  picture of amplitudes as arrows that add).
- Experiment 25 (2026-12-13; the person, told the missing thing is a cheap way to hold the links: "thats the
  thing i asked to solve, why do we need to store the numbers when the output of that one neurons is gonna be
  the output of it, we need to make a way that the instant engtanglement establishes and algorithm is run we
  dont read the output, but only after interference can run, so we just get one answer"). `bell_run.py`,
  `out/bell_run.out`: Bell's test (CHSH and the three-party GHZ game; known science, Nobel Prize 2022). All
  three readings hold. Q1: neurons that each carry their own output win the pair game at most 0.75 (all 16
  fixed rules; own arrows over 194,481 settings). Q2: a linked pair held as one state of four numbers wins
  0.8536 exactly and over 1,000,000 measured games. Q3: three neurons: own outputs at most 0.75 (64 rules),
  three linked neurons 100,000 of 100,000. Told the person: what they describe (link, run, do not look, let the
  interference finish, read one answer) is how a quantum computer works; the one part a normal computer cannot
  supply is neurons that carry their own output yet act linked: that is proven impossible, so the link has to
  be held for the group, in memory (the numbers) or by nature. The way to do it as described is real quantum
  hardware. IBM's Open Plan is free (10 minutes of runtime per 28-day window, real devices; checked on the web
  2026-12-13); offered to prepare the tests to run there; it needs the person's own free account and its key
  entered through the secure form (never in chat or files). Not started.
- Experiment 26 (2026-12-13; the person, not taking up the hardware offer: "so what if we apply arrow for link of
  neurons?"). `group_run.py`, `out/group_run.out`. An arrow (one signed number; 1 = no effect) for every neuron
  and one for every pair, applied when both its neurons are 1; then for groups of three, four and so on
  (Jastrow / correlator product states; known science). Measured: the share of a state the best arrows found
  hold (a fit, one arrow at a time set to its best value, several starts: 'at least'). All four readings hold.
  L1: the links-only state of experiment 18 (12 neurons, 20 links) is held exactly by 32 arrows (link arrows of
  -1). L2: on the lines of experiment 24, neuron arrows alone against neuron and link arrows: 0.96/1.00,
  0.78/0.97, 0.53/0.92, 0.14/0.49, 0.09/0.28, 0.05/0.22 at 2 to 12 neurons. L3: 10 neurons, groups up to size
  1 to 10: 0.08, 0.27, 0.32, 0.36, 0.45, 0.58, 0.62, 0.95, 0.96, 1.0000, with 10, 55, 175, 385, 637, 847, 967,
  1,012, 1,022, 1,023 arrows: all of the state only when every group has its arrow, which is the list's size.
  L4: the state of L1 after one small turn of a neuron with 4 links: neuron and link arrows hold 0.91; exact
  only with groups of 5 (1,585 arrows). How to say it: a link arrow ties two neurons, and that covers the easy
  kind of link exactly; real linking also ties three, four and all at once, and a single small turn spreads a
  neuron's links into a group. A first fitter (L-BFGS from the cut-off expansion) understated the shares and
  was replaced before any reading was taken.
- Experiment 27 (2026-12-13; the person: "ok, what does links move?"). `link_run.py`, `out/link_run.out`: a
  small check; known physics (a link carries no signal). All three readings hold. A and B linked (00 and 11
  together); A alone turned by 0, 30, 60, 90, 180 degrees, or measured: B's own chance of answering 1 stays
  0.5000 every time (change 1e-16), while how often A and B agree goes 1.00, 0.93, 0.75, 0.50, 0.00. A link
  step on two mixed neurons changes the amplitudes +0.50 +0.50 +0.50 +0.50 into +0.50 +0.50 +0.50 -0.50: no
  amplitude moves, one sign flips, and two separate arrows then hold 0.50 of the pair. How to say it: a link
  moves nothing between the neurons; it makes what one does depend on the other, and that dependence belongs to
  the pair.
- Explained on 2026-12-13 (no new run): in the list machine a link is not an object and holds nothing; it is
  one step ("where both neurons are 1, flip the sign") that leaves a pattern in the shared list; the neurons do
  not communicate, they are digits of the same arrangements. What is stored: one signed number for every
  arrangement of all the neurons, not one a neuron. Asked how to solve it, said: the general case cannot be
  (believed, not proven), so (1) shape the machine around one real problem, (2) join the shortcuts in one
  machine, (3) real hardware for the true thing; recommended (1), next step a tree-shaped version of the tables
  on the hydrogen sheet. The person did not answer that offer and asked about DNA storage instead.
- DNA storage (2026-12-13; the person: "Look at the company which is trying dna as storage. See if we can get
  something from that"; web search only, snippets, nothing run). Companies: Atlas Data Storage (spun out of
  Twist Bioscience in May 2025, seed round reported at $155 million; its Atlas Eon 100 service launched in
  December 2025; an outside researcher has questioned the lack of published performance data); Biomemory
  (bought Catalog Technologies' assets in March 2026; says it will launch a commercial product before the end
  of 2026). Density shown in a laboratory: 215 petabytes a gram (Erlich and Zielinski, Science 2017). Writing
  is the limit: synthesis cost about ten orders of magnitude above tape in a 2026 economic analysis (arXiv
  2608.26342); it is an archive, written once. DNA computing (Adleman 1994): every molecule acts at once, one
  molecule for every candidate; estimates quoted in lecture notes: feasible to about 70 variables (Lipton), a
  200-node path problem more DNA than the Earth's mass (Hartmanis). Arithmetic told to the person (8 bytes a
  number; 200-base strands, 9.1e18 = 2^63 in a gram): as storage the list of 50 neurons is 0.04 g of DNA, 60 is
  43 g, 70 is 44 kg, 80 is 45 tonnes, 100 is 47 million tonnes; as one
  molecule an arrangement a gram covers 63 neurons, a kilogram 73, a tonne 83. Molecules cannot be negative;
  chemists use two kinds (plus and minus) that destroy each other on meeting (dual-rail with annihilation, DNA
  strand displacement, after Soloveichik 2010), which is the walkers' cancelling of experiment 16. Said to the
  person: DNA changes what the list is written on, not how long it is; about 20 more neurons than a disk, too
  slow to rewrite at every step; the one thought worth keeping, as a speculation and not a finding: a test
  tube as walkers (1e19 molecules against our 100,000), with no known way to make chemistry follow a
  molecule's rule.
- Stars as storage (2026-12-13; the person: "what if we used stars as our info storage?"; arithmetic and two
  web searches, nothing run). One number a star: the Milky Way's 100 to 400 billion stars hold 37 to 38
  neurons; about 2e23 stars in the visible universe (one estimate, Sky and Telescope) hold 77; one number an
  atom (about 1e80) 266. The limit of physics (Lloyd, Physical Review Letters 2002: about 1e90 bits in all
  matter, 1e120 with gravity), at 64 bits a number: about 293 and 392 neurons. And a step must touch every
  number: the nearest star is over four light-years away and the galaxy about 100,000 across. Said: the list
  outgrows the universe at about 300 to 400 neurons, so no storage of any kind is the answer; a quantum
  computer of 300 qubits does not store that list anywhere, which is the whole point of it.
- Experiment 28, shapes (2026-12-13; `research/quantum/shape_run.py`, `out/shape_run.out`, the first run kept
  as `out/shape_run_first.out`, picture `out/shape_fields.png`; about 40 s). The person: "what if instead of
  storing the numbers, we map out a field graph, in 3d, and each number instead of being a number is stored as
  graph shape?". The list folded into a box (18 units: 64 x 64 x 64 points; the same list) and six descriptions
  of its shape, counting the pieces that hold 99% of it (a piece is a place and a value): peaks, flat + peaks,
  cosine waves, boxes of every size (Haar), plus/minus patterns over the units, cut in two (counted in numbers).
  F1 holds (each exact with all pieces, 1e-14). F2 holds: the search halfway is flat with one spike, 2 pieces
  (peaks alone 256,884 of 262,144; boxes 163; the cut 2,048 numbers). F3 holds: water is a few peaks, 8 of
  16,384 for 99% and 20 for 99.9%. Magnets (a chain of 18, as measured): the cut, 2 patterns, 2,048 numbers
  (waves 11,991; peaks 127,723). **F4 FAILED**: the line after 18 layers was declared a general field needing
  over half the list in every description, and the cut held 99% of it with 53 patterns of 512 (54,272 numbers,
  0.207 of the list); one pair of neighbours joins the halves, so 18 layers link them less than assumed. After
  the fact (no pass mark): the same line after 36, 54, 72, 108 layers needs 0.732, 0.734, 0.734, 0.734 of the
  list at least, and random numbers 0.7345 (pieces, each two numbers, so longer than the list; the cut 331,776
  to 404,480 numbers). Said: a shape is a description; it is short when the field is simple in that
  description's words, the right words differ from field to field, and once the links are many nothing is
  shorter than the list. The tables (8-17), keep-each-piece-once (23) and the arrows (24, 26) are descriptions
  of this kind. Picture colours follow the dataviz skill (blue below zero, red above, grey zero).
- Experiment 29, surfaces (2026-12-13; `research/quantum/surf_run.py`, `out/surf_run.out`, picture
  `out/surf_hills.png`; about 40 s). The person sent a picture of a smooth 3D surface of hills over a 32 x 32
  grid: "i meant like this." The list laid flat (half the units along X, half along Y, the number as the
  height; 18 units = 512 x 512 points), counted in cosine waves that hold 99% / 99.9%, with a roughness measure
  (0 smooth, 1 a neighbour says nothing), in counting order and in Gray order (neighbours differ in one unit).
  All five readings hold. S2: a surface built like the picture, 9 / 17 waves of 262,144. S3: one particle on a
  plane with two dips (its lowest-energy state worked out; a real state of the same 18 units), 17 / 26 waves,
  roughness 0.0001. S4: the line after 108 layers, roughness 0.999, 192,565 waves for 99% (0.73 of the list) in
  both orders. S5: the same list sorted by height is smooth (7 waves for 99%) but the order it came from is
  262,144 places. As measured: the search halfway is a flat floor with one needle (roughness 1.00, 169,452
  waves, though flat + spike is 2 pieces); water 11,737 of 16,384; magnets roughness 0.23, 15,079 waves (5.8%);
  the line after 18 layers roughness 0.99, 188,575 waves (waves do not see what the cut saw in experiment 28).
  Said: a smooth surface is stored as a few waves, and that is how physicists store a particle moving in
  space; the picture works because X and Y are places, so neighbours are alike. In a linked machine's list a
  neighbour is another arrangement of the neurons and its number is unrelated, so the surface is jagged; it
  can be sorted smooth, but the sorting list is as long as the list.
- The surfaces as a page to turn and zoom (2026-12-13; the person: "but make the graph bigger. so we can even
  xoom in."): artifact "The list as a surface", https://claude.ai/artifact/UA41rr22XQLjcV4qyYYTWU (slug
  dbea4bb2-c9a7-43d6-8821-2877f9c59c9d; private to the person). Built by `research/quantum/surf_page.py` from
  `surf_page.html` into `var/quantum_surfaces/` (outside git: index.html and twelve data files), then published
  from files. Six surfaces of experiment 29 at 14 units (128 x 128 = 16,384 points) and 16 units (256 x 256 =
  65,536), drawn with Plotly's 3D surface (from cdnjs): drag to turn, pinch or scroll to zoom, zoom buttons, a
  bigger mode, a table of waves and roughness. Nothing new measured; at 14 units the waves for 99% are 9, 17,
  1,397 (magnets), 10,658 (search), 12,060 (linked), 6 (sorted). To change it: edit the two files, run
  `python surf_page.py`, republish the folder's files to that slug with the latest version as base.
- Experiment 30, how many units a surface can hold (2026-12-13; `research/quantum/surf_grow.py`,
  `out/surf_grow.out`; 15 s). The person: "but how many qubits number can we store this way." Both readings
  hold. B1: the waves do not grow with the units: the surface like the picture takes 9 waves for 99% at 10, 14,
  18 and 22 units (the particle 17 at 10, 14, 18), and the nine waves of the 22-unit surface hold 99.07% of the
  100-unit surface, judged against its formula at a million random points of the 2^100 (the list there would
  be 1.0e19 terabytes; the waves are 18 numbers). B2: smoothness does not survive the machine's steps: the
  particle on 18 units (17 waves) after 1, 2, 3, 4, 5, 6, 12 layers of the line's turns and links needs 141,917,
  112,030, 151,826, 156,478, 160,099, 170,233, 184,481 waves of 262,144 (0.54 after ONE layer, 0.65 after six).
  Arithmetic: a jagged surface in waves is 1.47 lists, so this computer (15 GB) holds 30 units either way.
  Said: a smooth surface, any number of qubits (100 checked); a jagged one, about 30, no gain; and one round of
  the machine's own steps turns smooth into jagged, so the surface can hold the start but not the work.
- A 1 GB file of the graph (2026-12-13; the person: "how many heavily linked qubit numbers can it store in 1 gb
  file of graph?"; a scratch sum on the 18-unit line after 108 layers, nothing declared). Plain list at 8 bytes
  a number: 2,097,152 bytes at 18 units, so 27 units fill 1,073,741,824 bytes exactly (26 in 1,000,000,000).
  As waves for 99% (192,565 waves): 2,310,780 bytes at 12 bytes a wave, 1,540,520 at 8: 26 or 27 units, no
  gain. What does gain is rougher numbers, with or without the graph: 8 bits a number holds 0.99992 of the state
  (30 units in the file), 4 bits holds 0.988 (31 units). Every unit more doubles the file: 1,000 GB about 37,
  50 units about 9 million GB. Said: about 27; the graph adds none; rough numbers reach about 30.
- Experiment 31, the algorithm run on the graph (2026-12-13; `research/quantum/graph_run.py`,
  `out/graph_run.out`; 22 s). The person: "what if we make a simple graph layered on top of neurons so
  representing the neuron output in graph sense then use algorithm on graph for interference?" All four
  readings hold. A: the search's graph is a flat floor and one spike, two numbers, and one round is a rule on
  those two (b -> 2m - b, a -> 2m + a, m = ((N-1)b - a)/N). A1: equal to the full list every round at 10, 14,
  18 units (5e-15). A2: on the graph alone the marked item's chance is 1.000000 at 40 units (823,549 rounds
  stepped in 0.2 s; the tree of experiment 23 took 204 s), at 100 units (884,279,719,003,555 rounds) and at
  1,000 units (a 151-digit number of rounds), the last two by raising the 2 x 2 rule to that power in
  6,000-bit arithmetic. But the graph is told where the spike is, which is the answer: it does not find it.
  B: the line of 18 units, 36 layers, the graph kept simple (only the K largest pieces after every layer), as
  points, smooth waves and unit waves. B1: all pieces kept is exact. B2: kept at 1% or 10% the graph ends
  holding at most 0.0037 of the right state; at 50%, 0.32 (points), 0.19 (smooth waves), 0.23 (unit waves);
  at 90%, 0.99. The loss is a little every layer and it multiplies (points at 10%: 0.98, 0.85, 0.36, 0.14,
  0.05, 0.004 after 1, 4, 12, 18, 24, 36 layers). Said: yes, interference can be run on the graph; for a
  simple problem a tiny graph is enough at any size; for a heavily linked one the graph must be nearly the
  whole list or the answer drains away step by step.
- Experiment 32, compressing the list (2026-12-13; `research/quantum/zip_run.py`, `out/zip_run.out`; 45 s). The
  person: "can we compress it?" Real compressors on the real bytes (zip, bzip2, xz, xz after regrouping the
  bytes), 18 units = 2,097,152 bytes. All three readings hold. Z1: lossless, the heavily linked list (108
  layers) shrinks 12.7% at best (0.2 units more). Z2: the search's list shrinks 99.99%. As measured, lossless:
  water to 0.07, magnets 0.44, the particle 0.55, the surface like the picture 0.74. Z3: lossy (round to steps,
  then compress) the heavily linked list takes 3.73 bits a number for 99% held (theory's floor for random
  numbers 3.32; plain 64), 5.38 for 99.9%, 6.97 for 99.99%: 17, 12 and 9 times smaller, 4.1, 3.6 and 3.2 units
  more (15 GB: 34 units against 30; a file of 2^30 bytes: 31 or 30 against 27). The printed lossless '31 units
  on 15 GB' is by a hair and counts no working room: lossless adds no unit in practice. Looked up: Wu, Di,
  Chong and others (Argonne, SC19, arXiv 1911.04034) compress the list during the run with lossy compression:
  2 to 16 qubits more at 0.976 fidelity on average, and their 61-qubit example (32 exabytes down to 768
  terabytes) is Grover's search, the list that is nearly all repeats. Said: yes, a little; about 4 more qubits
  if 99% is enough, none if every number must come back exactly; a heavily tangled list has no repeats for a
  compressor to find.
- Experiment 33, writing runs as counts (2026-12-14; `research/quantum/rle_run.py`, `out/rle_run.out`; 35 s).
  The person: "what if we store numbers as binary bits, but instead of like 11111 we write 51. in order to
  sort it." Read as run-length encoding (to shorten). All four readings hold. On bits (16,777,216 at 18
  units): the heavily linked list averages 2.066 bits a run (the longest 22), like coin flips, and written as
  runs it is 7.76 times the plain size as text ('51'), 3.87 at a byte a run, 1.106 in the thriftiest count
  code (Elias gamma): bigger every way. The search's bits 1.68 a run (bigger too); the smooth surface 2.05;
  water 31.9 a run (the longest 2,763) and 0.086 of plain in the thriftiest code, since most of its numbers
  are exact zeros. On numbers, as (how many, the number): the search is 3 runs, 36 bytes for 2,097,152; water
  1,975 runs (0.18 of plain); the heavily linked and the smooth lists 262,144 runs of one each, 1.5 times
  plain. The heavily linked list rounded to 25 values (99% held): 1.108 numbers a run, 472,992 bytes as runs
  against 262,144 plain and 122,224 with xz. Said: the idea is run-length encoding and it is real; it wins
  when the same thing repeats (the search, water) and loses on a heavily tangled list, whose bits are coin
  flips. If sorting was meant: the counts are tiny but the order must be kept (experiment 29, S5).
- Asked (2026-12-14): "can we look for a method or a way to shorten it ... like running 100 heavily tangled
  qubits on this system?" Three web searches and the earlier results; no new run. Looked up: circuits of easy
  gates plus m hard gates cost about 2^(0.48 m) (Bravyi and Gosset; about 50 to 64 hard gates done on
  laptops); IBM's 127-qubit kicked-Ising experiment was reproduced on one laptop core in a minute or two a
  point (Begusic and Chan, sparse Pauli dynamics; Tindall and others, tensor networks with belief propagation),
  its tangling being limited; Google's 105-qubit Willow random-circuit run is put by Google at about 1e25
  years on a supercomputer (its own estimate, not checked by others here). Ours already: the easy-gate ledger
  exact at 200 qubits with 200 hard gates, tables at 100 qubits for GHZ and the hidden string (experiments
  7-11). Said: no method stores 100 general heavily tangled qubits (2^100 numbers against about 1.2e11 bits
  here; more states than files), and none is known anywhere; 100 qubits do run here when the steps are easy
  ones, the hard ones are few, or the tangling is light; the wall is heavy tangling together with many hard
  steps, which is where a quantum computer is needed. Believed, not proven.
- Asked (2026-12-14): "like a general world problem or like physics simulation or simulating a full cell from
  just basic physics, can it do that?" Three web searches and the earlier results; no new run. Looked up: the
  smallest living cell (JCVI-syn3A, 493 genes) was simulated as chemical reactions in 3D, not from basic
  physics (Luthey-Schulten group, Cell 2022: 20 minutes of its life, 4 to 6 days on two GPUs a run; a 2026
  follow-up: the full 105-minute cycle, 15,000 GPU hours for 50 runs; read from press coverage); an
  atom-level model of the same cell is about 550 million coarse particles, over six billion atoms, and is a
  plan (Stevens, Marrink and others, Frontiers in Chemistry 2023), no finished run found; the working centre
  of one enzyme (nitrogenase's FeMoco, 54 to 76 orbitals) is estimated at about 2,200 error-corrected qubits,
  about four million physical ones, four days to months on a quantum computer that does not exist yet. Said:
  small physics yes (water at 26 qubits, hydrogen chains, 100 magnets, all of which ordinary programs also
  do); a full cell from basic physics no, for any computer; cells are simulated in layers, with quantum
  physics only for small hot spots, and that works because most of a cell is lightly tangled; and a quantum
  computer is not a general speed-up for world problems.
- Asked (2026-12-14): "why are 2200 qubits needed for an enzyme working?" Two web searches, no run. The
  FeMoco models are 54 orbitals, or 113 electrons in 76 orbitals (about 1e35 arrangements, about 35 open
  shells; Li, Li, Dattani, Umrigar, Chan, J. Chem. Phys. 2019): two seats an orbital, so 108 or 152 qubits
  hold the electrons (my arithmetic). The tensor-hypercontraction estimate (Lee and others, PRX Quantum 2021)
  lists 2,142 and 2,196 logical qubits (5.3e9 and 3.2e10 Toffoli gates), about four million physical qubits
  and under four days; the paper's own table was not opened, so that the rest is workspace (the energy
  read-out, looking up the energy rule's numbers, scratch for sums) is the usual design of such algorithms,
  not read from it. About 1,800 noisy qubits stand behind each error-corrected one. Also found: table
  methods on ordinary computers (DMRG, tables of 6,000 to 10,000, about 2,000 cores) work on the same
  76-orbital model, and a 2026 preprint (arXiv 2601.04621, Zhai and others) claims its ground-state energy
  to about chemical accuracy classically; preprint, abstract only, not verified.
- Asked (2026-12-14): "can ours do it?" (the enzyme centre). A rough sum from the records, no run. Ours at
  its biggest: nitrogen, 16 orbitals, tables up to 256, on 4 cores and 15 GB (experiment 14); it was not
  reproducible on stretched nitrogen (6 unpaired electrons). The centre as specialists run it: 76 orbitals,
  tables of 6,000 to 10,000, about 2,000 cores, about 35 unpaired electrons. Tables 23 times larger are
  about 13,000 times the work (the cube); 4.75 times the orbitals another 100 to 500 times: one to six
  million times our nitrogen run, years on this computer. The answer's tables alone: 6,000 x 4 x 6,000
  numbers an orbital, 88 GB for 76 (about 20 GB with the two counting rules, by the 4 to 5 times measured in
  experiment 12). Said: no, not as it stands; the right kind of machine, about a million times too small;
  a much smaller iron-sulfur piece would be the next step and has not been tried.
- Experiment 34 (2026-12-14; the person: "ok, try the smaller iron and sulfur piece", "and use the latest and
  best method we have, to optimize the storage"). `iron_lib.py`, `iron_ref.py`, `iron_run.py`, outputs
  `research/quantum/out/iron_*.out`. The piece: the bare core of the smallest iron-sulfur cluster, [Fe2S2]2+
  (two irons bridged by two sulfurs; 4 atoms; an idealised shape of my own from typical bond lengths; def2-SVP;
  no relativity), built from basic physics with PySCF. Nothing was downloaded: the published test case's data
  could not be fetched in this session. Working centre: the ten iron 3d and six bridging-sulfur 3p orbitals, 22
  electrons in 16 orbitals = 32 qubits: 34.4 GB as a plain list, 19,079,424 numbers (152.6 MB) with the counting
  rules and equal up and down. The version with four SH groups was dropped: its mean field wandered for 150
  rounds and settled on a state whose working centre held 20 electrons, not 22. Method: the block tables of
  experiments 13-14, 'talk' order, the lighter shaken schedule, and (new) orbitals turned until each sits on one
  atom. Readings fixed in `iron_run.py` and committed (9fd3eb0) before the hard runs.
  - Two faults in the outside tools, found while setting up by checks that cannot be argued with. (1) AVAS's
    default mixes open and full orbitals: the exact energy with all spins parallel came out 0.104 above the mean
    field's own; its option 3 fixed it. (2) PySCF's full-list routine, from its default start, stopped on the
    second-lowest state: our solver went 0.00128 BELOW its "exact" answer, from both starts in both orbital sets;
    a random start, eight states at once and the whole 8,008 x 8,008 matrix all gave the lower value
    (`out/iron_run_easy_first.out`). `iron_lib.exact` now starts from random lists and takes the lowest of
    several states. Do the same for any exact answer of a symmetric molecule.
  - I1 (the easy sector, all ten d electrons parallel, 8,008 arrangements; solver within 1e-6 of the full list
    at tables of 128 or less in both orbital sets): FAILED as declared, narrowly: worse start 2.7e-6 ('atom'),
    4.0e-7 ('built'). After the fact: two more sweeps with each pair solved exactly give 3e-12; the 2.7e-6 was
    the lighter schedule's pair tolerance.
  - I2 (the hard sector, 11 up and 11 down, where the two irons' spins cancel; tables 32 to 256, two starts,
    pass mark 0.0016 hartree): FAILED, narrowly. Errors, two starts: 32: +2.09e-2 / +2.09e-2; 64: +8.3e-3 /
    +7.1e-3; 128: +3.88e-3 / +3.83e-3; 256: +1.89e-3 / +1.88e-3 (167,663 numbers = 1.34 MB: 1 part in 114 of
    the full list, 1 in 25,600 of the plain list; 242 s on one core). The error halves each time the tables
    double; nitrogen (same count of arrangements) was inside the mark at 128.
    After the fact, no pass mark: one start carried on to tables of 512 came to +9.9e-4 against block2's
    figure, inside the mark, with 490,386 numbers = 3.92 MB (1 part in 39 of the full list) after 39 minutes
    on one core (`out/iron_run_more_atom_0.out`). That rests on block2's figure being within 0.0006 of the
    true lowest energy; it moved 0.00002 when its own tables doubled.
  - The reference: block2 (the spin rule built in), lowest state of total spin 0: -3318.74394493 at tables of
    500, -3318.74396500 at 1,000. It moved 2.0e-5, more than the 1e-5 I had allowed, so it is an upper limit and
    not a settled reference; since both methods only come down from above, the miss stands either way. The
    other spins at tables of 500 only (20 minutes and 6.6 GB a spin at 1,000; two runs were killed for memory):
    spin 1 is 0.00108 above the lowest, spin 2 0.00309, spin 3 0.00594, spin 4 0.00951, spin 5 0.02519; block2's
    spin 5 equals the full list's to 1.8e-10. Six states sit within 0.025 hartree: that crowding is what makes
    this harder than nitrogen.
    The full list's own run on the 19 million arrangements: a first try was cut off by its time limit with
    nothing printed; a second from random starts was stopped after 35 minutes and 59 rounds, 3 hartree above
    block2 and not moving (`out/iron_ref_exact_random.out`): a random start works on 8,008 arrangements and not
    on 19 million. A third try from the program's own start was stopped after 42 minutes and 88 rounds, still
    0.86 hartree above (`out/iron_ref_exact_plain.out`). No exact answer for the hard sector: the fault is my
    set-up of that run (a small working space and the spin penalty), not the size. block2's figure stays an
    upper limit.
  - I3 holds: with the orbitals as built (spread over the atoms) the worse error is 7.0e-2, 3.6e-2, 2.7e-2,
    2.6e-2 at 32 to 256, against 2.1e-2, 8.3e-3, 3.9e-3, 1.9e-3 for the atom-like ones: fourteen times worse
    at 256. The 'talk' order by itself laid the atom-like orbitals out as iron 1 (5), the sulfurs (6), iron 2 (5).
  - Storage as measured (first start's tables at 32, 64, 128, 256): 0.040, 0.135, 0.426, 1.341 MB at 8 bytes a
    number. Rounded to 4 bytes the energy moves 2e-11 or less; to 2 bytes 2.3e-7 or less (0.335 MB at 256); to
    1 byte 1.9e-4 to 4.1e-4 (0.168 MB at 256). So 2 bytes a number are free here and 1 byte costs a quarter of
    the pass mark.
  - Speed lesson: three jobs each with 4 threads on 4 cores made the solver about thirty times slower (tables
    of 64: 126 s against 4 s). Run one process a core with OMP_NUM_THREADS=1.
  - Say it as it is: on a home-made 4-atom piece our solver got within 0.0019 hartree of the lowest energy
    using 1.3 MB in place of 153 MB (or 34 GB), and missed the usual pass mark of 0.0016. The scientists' small
    test ([Fe2S2(SCH3)4]2-, 20 orbitals, a published shape, a better description) was not run; the enzyme centre
    has 76 orbitals. A compiled program with the spin rule (block2) is far ahead on the same piece.
- Asked (2026-12-14): "but why is it so slow?" (experiment 34). Answered from the timings, no new run. (1) The
  work grows about eight times when the tables double: one core took 4 s at 64, 25 s at 128, 4 minutes at 256,
  39 minutes at 512. (2) This piece needs big tables: nitrogen passed at 128, here 512, because six states of
  nearly equal energy sit at the bottom. (3) The solver is Python without the spin rule: block2 on the same
  piece, in about the same computer time (11 minutes on three cores), was about 50 times closer (2.0e-5
  against 9.9e-4, each measured against block2 at tables of 1,000). Also said: three jobs at once had slowed
  each about thirty times, my scheduling mistake. A compiled core and the spin rule would gain several times;
  the eight-times law is the method's and stays.
- Experiment 35 (2026-12-14: "ok, make it faster for protein interactions."; `fast_lib.py`, `fast_run.py`,
  `out/fast_run_*.out`; readings F0-F3 committed in 3e28094 before the run). What it serves: the metal centres
  inside proteins (iron-sulfur clusters), the part where electrons are tangled; whole-protein work (docking,
  folding) is done with other tools. Three changes, none to the answer's rules: (1) the energy check's norm in
  two steps (as written it cost the table size to the 4th power and was most of the reported time at 256 and
  512), (2) the pair step's products on all four cores, one core each, (3) a new schedule: one shaken pair sweep
  solved loosely, then one-orbital sweeps (`sweep1`, new) to polish; its settings chosen on nitrogen alone.
  Measured on experiment 34's hard sector ('atom' orbitals, against block2's upper-limit figure):
  - F0 holds: the one-orbital step lands on the exact easy-sector answer (+9.6e-11 / +1.5e-11).
  - F1 FAILED, narrowly: at tables of 256 the new schedule's error is +2.132e-03 / +2.071e-03 against the old
    schedule's +1.892e-03 / +1.885e-03 (12.7% and 9.9% looser; the mark was 10%).
  - F2 holds: the run 32 -> 256, timed on this machine: 249 s as experiment 34 ran it; 65 s with the new solver
    on one core (3.8 times); 41 s on four cores (6.0 times).
  - F3 holds: carried to tables of 512 from both starts: +1.211e-03 / +1.210e-03 (mark 0.0015; the chemists'
    0.0016), 114 s for that size, 156 s for the whole run, 549,890 numbers = 4.40 MB. Experiment 34 had one
    start there, after the fact, 2,313 s for that size.
  - After the fact (`fast_run.py same`): changes 1 and 2 with the OLD schedule give the old answer (within
    3e-06 at every size; +9.92e-04 at 512) in 54 s to 256 (4.6 times faster) and 224 s for the 512 size (ten
    times); whole run to 512 278 s. So the sure gain is changes 1 and 2: the same answer four to ten times
    sooner. The new schedule is a trade, not a gain: about 1.8 times faster again for an answer about a fifth
    looser, which is what that much less time costs anyway.
  - Say it as it is: still Python without the spin rule; block2 remains far closer for the same computer time.
    The next real gains are a compiled core and the spin rule, not more schedule tuning.
- Experiment 36, a network that gives each arrangement its number (2026-12-15; `research/quantum/net_lib.py`,
  `net_run.py`, `out/net_run.out`; practice on other states `out/net_practice.out`; after the fact
  `net_after.py`, `out/net_after.out`; readings N1-N4 committed in 6b23377 before the run; 12 minutes). The
  person: "what if we hold the neurons states, and instead of storing each probability or combination number,
  we just hold the 100 qubits states, and give a neural network on top of it, that can consider all the
  combinations and run the algorithm, just an attempt to avoid storing all the numbers and blowing up the
  memory." In the literature: a neural quantum state (Carleo and Troyer 2017; steps applied to it: Jonsson,
  Bauer and Carleo 2018). The network is theirs (a restricted Boltzmann machine): the units, and hidden neurons
  each tied to all of them; shown an arrangement it returns that arrangement's number; what is stored is its
  weights. Known science; simulated; nothing ran on a quantum computer. The fitter and the sampling trainer were
  set on practice states (other seeds; chains of 12, 20, 40 magnets) before the readings were fixed.
  - N1 holds, what it holds exactly: the links-only state of experiment 26 (12 units, 20 links) with one hidden
    neuron a link (share 1.0000000000); the same after one small turn of unit 0 with ONE more hidden neuron
    (21 in all, 156 numbers; the arrows of experiment 26 needed 1,585 on groups of 5). The same build at 100
    units (160 links, one turn): 161 hidden neurons, 1,170 numbers that are not zero; its number for 2,000
    random arrangements equals the direct count (4.8e-13). The list would be 1.27e30 numbers and tables on a
    line would need size 2^38 at the middle.
  - N2 holds, what it loses: the lines of turns and links of experiments 24 and 26, fitted to the list (a share
    is 'at least'). At 4, 6, 8, 10, 12 neurons, one hidden neuron a unit: 1.00, 1.00, 0.94, 0.71, 0.50 (neuron
    and link arrows: 0.97, 0.92, 0.49, 0.28, 0.22); two: 1.00, 1.00, 0.99, 0.84, 0.62; four: 1.00, 1.00, 1.00,
    0.95, 0.75 (1,272 numbers at 12; the list 4,096). The small tables hold more with fewer numbers on these
    lines: at 12 neurons tables of 4, 8, 16 hold 0.47, 0.82, 0.99 with 296, 936, 2,728 numbers.
  - N3 FAILED as declared, the algorithm run ON the network (two hidden neurons a unit; the first layer built
    exactly; after every step of two turns and a link the network re-fitted to its own state with the step
    applied, seeing the whole list, which is the best case). Declared: a steady drain, under half left at 8 and
    10 units. Got: 6 units 0.0000 (the same network fitted directly holds 1.0000), 8 units 0.80 (directly
    0.99), 10 units 0.14 (directly 0.84) and not steadily (0.07 half-way). Only 'ends below the direct fit'
    held. After the fact: at 6 units one re-fit stuck at 0.58, the next at 0.48 with the largest weight
    jumping from about 11 to 193, and the three after it did not move; with the idle hidden neurons started
    anew the same 6 units ended at 0.9977 to 0.9997 (5 draws), 8 units at 0.12, 0.81, 0.42, 0.66, 0.88, and 10
    units at 0.009, 0.104, 0.015. So the end is luck in single steps, worse with size, and the trouble is the
    re-training, not the memory.
  - N4 FAILED, 100 magnets with no list anywhere (the chain of experiment 12; 10,200 numbers; trained from
    1,000 sampled arrangements at a time; the known sign rule put in by hand). The sampling is right (12
    magnets: sampled energy 1.0 of its errors from the same network's energy over every arrangement). At 100
    magnets, with the settings fixed at 40 (where it came within 0.012%), the training flattened and ended
    7.74% off the exact energy (-29.202 +- 0.014 against -31.651; declared: within 0.5%) in 11 minutes. The
    tables with the rule built in: 0.084%, 0.0055%, 0.00015% off with 3,346, 11,248, 40,520 numbers, in
    seconds. After the fact, trained three times as long (30 minutes): 3.65% off and still falling.
  - How to say it: yes, it is a real method and the memory does not blow up (100 units: some thousands of
    numbers). It moves the difficulty from memory to training. A small network holds simple states and some
    heavily linked ones exactly (one hidden neuron ties a whole group at once, which arrows could not), and a
    state made by many turns and links only in part, less at every size, as every method before. Running the
    algorithm means re-training after every mixing step, and that can lose its way on one step even when the
    network could hold the result. Answers come from sampled arrangements, with an error that shrinks as the
    square root of their number. The small tables are one fixed shape of the same trick and stay far better
    on a line. In the literature, with more care (symmetry built in, longer training), such networks come
    within about a thousandth on chains and are used for two-dimensional magnets, where tables struggle; that
    was not reached here. No small network holds a general heavily tangled state (believed, not proven).
- Experiment 37, networks found ready-made (2026-12-15; `research/quantum/found_lib.py`, `found_run.py`,
  `out/found_run.out`; readings F1-F4 committed in 2a92ae6 before any energy of either network was computed;
  34 minutes). The person, after experiment 36 was put in simple words: "try finding any prexisting model."
  Found on Hugging Face (group `nqs-models`; R. Rende, L. L. Viteritti and co-authors): networks of the same
  kind, already trained, for exactly 100 units. Two were read: `ising_fnqs` (a ring of 100 magnets in a field
  h, ONE network for every h from 0.8 to 1.2, a 'foundation' network, 198,288 numbers; its card: 4 large
  graphics cards for a few hours; Nature Communications 16, 7213 (2025)) and `j1j2_square_10x10_05` (a 10 x 10
  sheet with competing pulls, 434,760 numbers; its card: 40 large graphics cards for about four days;
  Communications Physics 7, 260 (2024)). Their code was NOT run: the two networks (small vision transformers)
  were written again from their published description and only their weights and ready walkers were read as
  data (commits 8a773aae and f6f84f02; `model.safetensors` and `spins` of each; kept outside git). It needs
  jax, flax and safetensors, which are not in the repo's environment (a separate venv was used). Four others
  of the group were not read (`ising_disorder_fnqs`, `j1j2_square_fnqs`, `j1j2j3_square_fnqs`,
  `heisenberg_disorder_fnqs`).
  - F1 holds: the tools on small cases with the full list (the ring's formula to 2e-14; the samplers' local
    energy on the exact states of 12 magnets and of a 4 x 4 sheet to 3e-9; the sheet's -0.528620 a magnet).
  - F2 holds: the ring of 100 magnets against the exact formula, from 3,072 samples a field: off by -0.0005%,
    +0.0002%, +0.0006%, -0.0003%, -0.0011% at h = 0.8, 0.9, 1.0, 1.1, 1.2 (errors 0.0002% to 0.003%): right
    to about five digits. (My own network of experiment 36: 7.74% off on its chain, 3.65% after 30 minutes.)
  - F3 holds: outside the range it was trained on it fails: 50% off at h = 0.6 (and still drifting), 4.8% off
    at h = 1.4.
  - F4 holds: the sheet, read here from 1,024 samples: -0.497670 +- 0.000080 a magnet against the card's
    -0.497505. No exact answer exists there; in the paper's table the tables' method (DMRG, 2014) stands at
    -0.495530 and the best networks at -0.49763 (lower is closer to the truth).
  - For running an algorithm no ready-made model was found. A June 2026 paper (Wang and Fu, 'neural
    statebank', arXiv 2606.08707) keeps one small transformer per layer of a circuit and reports about 1% lost
    at 34 qubits, limited by depth; no code or trained model was seen with it.
  - How to say it: yes, ready-made ones exist and at 100 units they are far better than mine: right to five
    digits where the answer is known, and ahead of the tables on the flat sheet where it is not. They cost
    days on many large graphics cards to train, each answers one family of questions (the lowest-energy state
    of one kind of magnet) and breaks outside it, and none is a machine that runs any quantum algorithm. The
    gap between my 7.7% and their 0.001% is training skill and computer time, not a different idea.
- Experiment 38, a universal calculator? (2026-12-16; `research/quantum/uni_lib.py`, `uni_mini.py`,
  `uni_run.py`, `out/uni_found.out`, `out/uni_mini.out`; readings U1-U10 committed in 7d4cceb before the run,
  written AFTER one practice pass on other draws (seed 900; `out/uni_found_practice.out`,
  `out/uni_practice.out`), so that all ten hold is not a surprise; 25 and 46 minutes). The person, after
  experiment 37: "what if we make a universal calculator out of existingg one. like notice alll the links and
  sort by using the algorithm?" Two parts.
  - Part A, the existing one that comes closest: `ising_disorder_fnqs` of the same group (the makers' own next
    step, 'foundation' networks: Nature Communications 16, 7213 (2025)): a ring of 32 magnets, a field of its
    own on every magnet (drawn between 0 and 1), links at 1/e; the network is TOLD the 32 fields along with
    the arrangement; 326,124 numbers; its card: trained on 2,000 draws, 4 large graphics cards, two hours.
    Revision `L=32_h=1.0` (commit 4b043fac). Its code was not run: written again from the published
    description, weights read as data (kept outside git). Judged by energy against the exact answer (the
    magnets as free fermions, checked against the full list to 1e-14), 3,072 samples a problem.
    U2 holds: ten new draws of the taught kind, each within 0.0032% (most under 0.001%).
    U3 holds: patterns it was never taught, fields still in the taught range: the same field everywhere
    (0.25, 0.5, 0.75) within 0.0006%; three draws put in rising order within 0.0017%.
    U4 holds: fields larger than any taught: draws between 0 and 2 off by 0.05% to 0.09%; between 1 and 2 off
    by 0.12% to 0.13%: further off (20 to 40 times the taught kind's worst miss), not lost.
    U5 holds: a change it is NOT told (the links at 0.5 or 0.25 instead of 0.368): off by 1.4% to 2.6% (mean
    1.9% and 2.2%), fifteen times the worst miss of anything it was told.
  - Part B, the person's idea in miniature (torch, the repo's environment). An algorithm: a ring of units, a
    layer is a turn (ry, any angle) on every unit and then links (cz) between some neighbours. The Reader:
    ONE small network, the same for every unit, is told what the algorithm does to a unit (its turn in every
    layer, its links right and left) and writes two 8 x 8 tables for it; an arrangement's number is its
    units' tables multiplied round the ring. 168,833 numbers, the same for a ring of any size. Trained once
    on 12,000 random algorithms of 1 to 4 layers on 8 units (40,000 steps, 27 minutes on one core), judged by
    the share of the true state on algorithms it never saw.
    U6 holds: unseen algorithms of 1 and 2 layers: 0.9999 and 0.9985 (worst of 100: 0.9998 and 0.9961).
    U7 holds, the wall: 3 layers 0.9505 (worst 0.84; 1 of 100 above 0.99); 4 layers 0.0422 (0.37 even on the
    ones it trained on). The known exact rule of this kind needs tables of 2^layers: 8 holds three layers, 16
    would be needed for four, a million by twenty.
    U8 holds, a rule and not a size: the same trained Reader, unchanged, on rings it never saw: 12 units
    0.9999, 0.9972, 0.9359, 0.0058; 16 units 0.9999, 0.9966, 0.8860, 0.0019 (1 to 4 layers). The 3-layer
    share falls as the ring grows (0.95, 0.94, 0.89): small errors a unit multiply.
    U9 holds, it takes many examples: unseen 2-layer share 0.039 with 30 training algorithms a length (it
    learned them by heart: 0.9999 on those), 0.980 with 300, 0.9985 with 3,000; three layers needed 3,000
    (0.013 with 300). One layer was learned from 30.
    U10 holds: an ordinary network told the same thing (no tables inside, 858,625 numbers, 6,000 steps, 46
    minutes): 0.24 on unseen 1-layer algorithms and 0.003 on the rest. In practice a small transformer
    learned nothing either. The signs defeat them.
    Beside it: tables of 8 cut to fit each algorithm alone, with its full list in hand, hold every one of
    these at 0.997 or more: the lists are not hard to hold; the RULE that writes tables from an algorithm is
    what had to be learned, and for short algorithms a formula already gives that rule with no training (the
    tables method read layer by layer). Tables of 16 learn four times slower and were not tried.
  - Limits: one found network, one kind of problem, energies only; the miniature is 8 units, one kind of
    algorithm (turns about one axis, links drawn by coin), one seed, one design that worked; nothing at 100
    units was judged (no full list there); the readings were fixed after practice. Nothing here is new to
    science (foundation networks; hypernetworks; matrix product states), and nothing ran on a quantum
    computer.
  - How to say it: partly yes. A calculator that is told everything can answer things it never saw: the found
    one is right on new problems of its kind and stays close even on kinds it was never taught, and my small
    one read algorithms it had never seen, on rings larger than any it trained on. Two walls. What it is not
    told it cannot know (the found one is 2% off when a link changes; so "notice all the links" is exactly
    right). And it is universal only for SHORT algorithms: 1 to 3 layers here, nothing at 4, because the
    tables the rule needs double with every layer. That is the depth wall of experiments 23-36 again, and it
    is believed to be unavoidable: a quick calculator for every algorithm would make quantum computers
    unnecessary. Never say the Reader runs any algorithm, or that it was judged at 100 units.
- Experiment 39, the network as the machine's memory at 100 units (2026-12-16; `research/quantum/mem_lib.py`,
  `mem_run.py`, `out/mem_run.out`; readings M1-M6 committed in c45b389 before the run, written AFTER a
  practice pass with the other seed's Reader (`out/mem_practice.out`), so that all six hold is no surprise;
  one minute, after 27 minutes of training). The person: "imagine our quantum computer given a problem, so it
  arranges its qubit links ... we tell or link neural network like the one we tested. So it can see how each
  qubit is linked and what output they have. So they can virtually se all the combinations without storing
  all the numbers, and then run the algorithm so we get an answer." That is experiment 38's Reader put to
  work, with the two steps not taken there: 100 units, and an answer.
  - The Reader is the tested one (seed 38, trained again the same way so its weights could be kept; its
    8-unit shares came out the same to four digits; weights outside git). Told an algorithm on a ring of 100
    units it writes two 8 x 8 tables a unit: 12,800 numbers are the machine's whole memory (plus the Reader's
    own 168,833, the same for any ring); the list would be 1.27e30. A combination is 'seen' only when asked
    for (its tables multiplied round the ring); answers are drawn as a measurement gives them, unit by unit.
    Judged exactly with no list: for a short algorithm the known rule writes exact tables (size 2^layers)
    and the share of one table-state in another is a product of small matrices (checked against full lists
    at 8 and 12 units to 1e-6 or better: M1 holds).
  - M2 holds: unseen random algorithms at 100 units: 0.9994 of the true state at 1 layer, 0.9772 at 2 (worst
    of 20: 0.9991 and 0.9713).
  - M3 holds, small errors multiply: 3 layers 0.9519, 0.9043, 0.7132, 0.5273 at 8, 16, 50, 100 units (worst
    at 100: 0.34). The share at 100 is what the loss a unit at 16 units gives when it simply repeats (0.9994,
    0.9810, 0.5335 against the measured 0.9994, 0.9772, 0.5273).
  - M4 holds: each unit's chance of reading 1 against the exact chance, at 100 units: off by 0.0009 as a rule
    (0.0073 at most) at 1 layer; 0.0063 (0.058 at most) at 2; at 3 layers 0.033 (0.33 at most).
  - M5 holds, an answer: an algorithm with a sure answer (turns and links, the same links again, the turns
    undone plus half a turn on the units of a secret word; unlike the Reader's training). At 100 units one
    run reads the whole 100-letter word 0.71 of the time (0.98, 0.96, 0.87 at 8, 16, 50), gets 99.5% of the
    letters right, and the letter-by-letter majority of 100 runs found the word for 10 words of 10.
  - M6 holds, the wall is where it was: 4 layers at 100 units 0.0000.
  - Limits: for these short algorithms the known rule writes exact tables with no network at all (it is the
    judge here), so the network adds no power, only a learned copy that is slightly wrong; the memory saved
    is the tables' doing, as in experiments 23-35; one kind of algorithm (turns about one axis, links on a
    ring), one Reader; the majority vote only means something when the answer is one sure word; readings
    fixed after practice. Nothing new to science (matrix product states and their sampling), nothing ran on a
    quantum computer.
  - How to say it: yes, it works as pictured, for SHORT algorithms: the machine held 100 qubits in 12,800
    numbers, looked up any combination on demand, was run, and gave the right answer (a hidden 100-letter
    word, found every time by majority; 1 and 2 layers 99.9% and 98% right). And the two limits stand: it
    'sees' a combination when asked, never all at once; and more layers break it (half right at 3 layers,
    nothing at 4), because each layer doubles the tables. Never say it removes the memory problem in general,
    that a 100-qubit quantum computer was simulated, or that the network beats the exact tables.
- Experiment 40, does the shape of the links save memory? (2026-12-16; `research/quantum/shape_run.py`,
  `out/shape_run.out`; readings P1-P4 committed in a9901ff before the run, written after a practice pass on
  another seed (`out/shape_practice.out`); 155 seconds). The person: "can we do something with mobius strip
  like using it to store the list or something? or any ramanujan equations?" What could be tested of it: 16
  units linked five ways (a line; a ring; a plain band of two rings of 8 with rungs; the same band closed
  with a half twist, a Moebius band; and a Ramanujan graph, the Moebius-Kantor pattern, the family of link
  patterns that mix best), the same kind of algorithm on each (a turn on every unit, then a link along every
  edge), and the numbers small tables need to hold 99% of the state (best of the natural order and 10
  shuffled ones), against the list of 65,536.
  - Numbers needed at 1, 2, 3, 4 layers (mean of 5 algorithms): line 120, 424, 424, 1,243; ring 363, 1,448,
    3,445, 6,824; band 3,445, 10,920, 37,954, 83,010; Moebius band the same as the band at every layer;
    Ramanujan 8,872, 37,954, 109,224, 148,546 (more than the list itself).
  - P1 holds (the shapes are what they are called; the Ramanujan pattern passes Ramanujan's bound, mixing
    number 1.732 against 2.828). P2 holds: the twist changes nothing. P3 holds: more links, more memory, and
    the best-mixing pattern is the costliest. P4 holds: by 4 layers no three-link shape is under a quarter
    of the list.
  - Not tested, from what is known: twists and Ramanujan graphs matter in quantum computing for the opposite
    job, protecting stored qubits from errors (codes on twisted surfaces; codes built on such graphs), and
    related number theory gives short ways to build any turn from a fixed set of moves. 'A formula in place
    of a list' exists where a problem has a hidden pattern (the magnet ring's formula of experiments 37-38 is
    one); a general algorithm has none known.
  - Limits: 16 units, one kind of algorithm, table sizes tried in doublings (coarse counts), 5 algorithms a
    cell. Nothing new to science; nothing ran on a quantum computer.
  - How to say it: no. A strip with a twist has exactly as much room as one without (the same numbers at
    every layer here), and a Ramanujan pattern, which mixes best, needs the MOST memory, not the least. A
    formula can replace a list only where the list has a hidden pattern. Where these ideas do help is in
    keeping qubits safe from errors. Never say a shape or a formula shrinks the list for a general algorithm.
- Experiment 41, what if the machine is made to make patterns? (2026-12-16; `research/quantum/pat_run.py`,
  `out/pat_run.out`; readings Q1-Q5 committed in f916234 before the run, written after practice passes on
  another seed (`out/pat_practice.out`; two first guesses were wrong there and are named in the docstring);
  49 seconds). The person, after experiment 40: "what if we make it to make patterns?" Two known ways, on a
  line of units (a step: a turn on every unit, then a link between every two neighbours).
  - CUT, force a pattern: the memory is cut back to tables of 8 after every step (16 units; never more than
    1,448 numbers; the list is 65,536). The share of the true state it still holds at 2, 4, 8, 12, 20, 40, 80
    steps: 1.0000, 0.9993, 0.9909, 0.9188, 0.7468, 0.3275, 0.0578. Q2 holds: small for ever, and wrong.
  - LOOK, let the machine tidy itself: after every step each unit is looked at (measured) with chance p; 100
    units, 1,000 steps, tables exact up to a cap of 64 (a run stops when the cap costs more than 1e-8). Steps
    run: p = 0: 9; 0.05: 10; 0.1: 15 (Q3 holds: left alone the pattern is lost within 10 steps); p = 0.2: all
    1,000 with tables at the cap (largest memory 249,666 numbers, usual 66,017); p = 0.3: all 1,000, largest
    memory 20,932, usual 6,362, largest table 32, 8 seconds; p = 0.5: all 1,000, largest 2,360, usual 1,073,
    largest table 10 (Q4 and Q5 hold). The tables with looks agree with the full list at 12 units (Q1).
  - Known, not tested: this is the 'measurement-induced transition' (Li, Chen and Fisher 2018; Skinner,
    Ruhman and Nahum 2019). A machine whose state always has such a pattern is imitated step for step by an
    ordinary computer (here: 100 units, 1,000 steps, exactly, in 8 seconds), so it cannot beat one. The
    algorithms hoped to beat ordinary computers pass through states with no such pattern and only END in one
    (the answer); making that end pattern is what designing a quantum algorithm is.
  - Limits: one kind of algorithm on a line, one run a value of p, the cap of 64 (p = 0.2 sat at it), looks
    drawn at random rather than chosen; nothing ran on a quantum computer; nothing new to science.
  - How to say it: yes, a machine can be made to keep a pattern, and then 100 qubits run a thousand steps
    from a few thousand numbers. But the price is the whole point: forced on it, the pattern makes the answer
    wrong (6% right after 80 steps); made by looking at 3 qubits in 10 every step, the machine is one an
    ordinary computer copies exactly, so it is no longer worth building. Never say this stores a useful
    quantum computer's state, or that looking is free.
- Experiment 42, a formula for the list and the world's disks (2026-12-16; `research/quantum/disk_run.py`,
  `out/disk_run.out`; readings D1-D10 committed in a597ea5 before the run, written after practice passes on
  another seed (`out/disk_practice.out`; four first-guess marks were wrong there and are named in the
  docstring); 407 seconds). The person: "look at our numbers table and analyse them and see if you can comeup
  with the formula to manage them and not exceed the total disk size of the world." All ten readings hold.
  - LOOK (20 units, 1,048,576 numbers, after 2, 8, 20 steps): one number at a time it looks like noise: plus
    signs 0.4999 to 0.5003 of the numbers, no size twice, a zip program keeps 0.963 to 0.969 of the size (dice-
    thrown numbers: 0.959). But it is not noise: the largest 1% of the combinations hold 0.81, 0.62, 0.42 of
    all the chance (dice: 0.08), and folded in the middle the list needs 4, 47, 349 patterns of 1,024.
  - The formula (known: the row of small tables, a matrix product state): the number of a combination = one
    small table for each unit, picked by its 0 or 1, multiplied along the row; bytes = 16 x units x side x
    side, where the side is how many patterns a cut carries (checked: 1.27 to 1.44 times the real count, under
    one step's growth). One link across a cut can at most double the side (the sure rule: side <= 2^steps).
  - GROWTH (100 units, exact tables up to a side of 512, the 40 middle cuts): the side for 12 digits was 2, 4,
    8, 14, 21, 30, 41, 53 at steps 1 to 8, then grew by 1.21 to 1.31 a step: 321 at step 16 (the doubling
    rule allows 65,536; 14,267,366 numbers held). With a millionth dropped at a cut: 115 at step 20, growing
    by 1.09 to 1.22 a step, and slowing (1.203 a step over steps 8 to 11, 1.115 over the last four). The
    tangling at a cut rose by 0.14 bits a step early and 0.07 late. Dropping a millionth at each cut cost what
    it says (20 units, 12 steps: 5.6e-05 lost against 7.4e-05 dropped; 28,200 numbers against 242,656).
  - SHAPE (24 units, full list): at step 4 the line's middle cut needed a side of 9 and 13, a 4 x 6 grid's
    (four links cross) 2,773 and 2,814; the grid's side grew about 7 times a step.
  - BUDGET (printed, not a reading: the last measured growth carried forward; the world's disks taken as IDC's
    installed base of storage, about 13 zettabytes in 2026, as a web search gave it). The plain list: 36 units
    on a 1 TB disk, 70 on the world's disks. 100 units in a line with the formula: a 1 TB disk holds 35 steps
    and the world's disks 87 (to 12 digits); 64 and 160 with a millionth dropped at a cut (about 1.6% lost in
    all); 14 and 31 by the sure rule. 1,000 units: 30 and 82. A thousand worlds: 103. A 10 x 10 grid: 3 steps
    on the world's disks by the sure rule, about 4.5 by the small grid's growth (a guess). Each step multiplies
    the memory by about 1.56, so a disk 13 billion times larger buys 52 more steps. Time runs out first: a
    step at the 1 TB side would take this computer about 47 days, at the world's side about 2e14 years.
  - Limits: the budget is an extrapolation from 16 to 20 measured steps to 87 or 160; the growth was slowing,
    so the true count may be higher, and nobody measured it; one kind of algorithm (turns of any angle, links
    on a line), one draw; other turns can grow up to the doubling rule; the world's figure was not read from
    IDC's page itself (halving or doubling it moves the answer by about two steps); nothing ran on a quantum
    computer; nothing new to science.
  - How to say it: yes, there is a formula, and it is the one this thread already uses: do not store the
    numbers, store one small table for each qubit and multiply. With it 100 qubits in a line run about 35
    steps on a laptop's disk and about 87 on every disk in the world (160 with a hair of rounding). It is a
    budget, not a cure: every step multiplies the memory by about one and a half, so all the world's disks buy
    only about 50 steps more than one laptop's, on a grid they are gone in 3 to 5 steps, and the time runs out
    before the disks. No formula keeps any machine under the world's disks for any number of steps.
- The aim, as the person set it (2026-12-16): "i want this model to be fast, multi step capcble and all that
  should be on a laptop and also able to run 100 or 1000s of qubits heavily tangled." Told plainly: all four at
  once is what is believed impossible for an ordinary computer; any three can be had. Ways to stop the memory
  growing were listed (a fixed table size with a meter; a machine that tidies itself; following the question
  backwards; keeping only the recipe; gentler steps). The person chose following the question (experiment 43).
  A fibre loop as storage was also asked about: real (delay-line memory), but 1 km holds about 60 MB, so it
  moves no wall; the storage medium was never the problem. Earlier steps are already discarded: only the
  machine as it is now is held.
- Experiment 43, follow the question, not the machine (2026-12-16; `research/quantum/ask_run.py`,
  `out/ask_run.out`; readings A1-A11 committed in 19f30ac before the run, after practice on other seeds
  (`out/ask_practice.out` is the first pass as it ran; the marks it showed wrong are named in the docstring);
  425 seconds). The person: "i like the follow the question method ... Build the test". Ten readings hold,
  one FAILS (A8).
  - The method (known: Pauli propagation, sparse Pauli dynamics; Begusic and Chan 2023 matched IBM's 127-qubit
    experiment with it on one laptop core, by their own account in hours): the question asked at the end (the
    chance that unit q reads 1) is walked backwards through the steps as a sum of strings (I, X, Y or Z for
    each unit) with weights; a link moves a string, a turn splits it in two; only the largest strings are kept
    (budgets of 10,000 and 100,000). It touches only the units within k links of the asked one after k steps.
  - Right: with nothing thrown away it gives the full list's answer (2.2e-16; A1).
  - Where the tables give up (A2 holds): a 4 x 5 grid with wild turns (any angle), where the fold needs 1,020
    to 1,024 of the 1,024 patterns from step 4 on. With 100,000 strings the chance was off by 0.0001, 0.0008,
    0.0010, 0.0024 at 4, 6, 8, 10 steps (the blind guess, every chance a half: 0.061, 0.066, 0.037, 0.020),
    0.2 to 3.5 seconds a question. Two neighbours at once (the chance they read the same): off by 0.0013 at
    most (A6). With wild turns a unit's own chance drifts to a coin flip (A3).
  - Gentle turns (up to pi/4) keep something to ask and are easy (A4): blind guess off by 0.24 to 0.39, the
    walk by 0.0000 to 0.0006. The gauge (A5): the larger budget's error was never more than twice the change
    between the two budgets. The share thrown away was large where the error was small: it is no error meter.
  - 100 units in a line, wild turns, against the row of tables: 0.0000, 0.0000, 0.0002, 0.0005, 0.0030 at 4,
    8, 12, 16, 20 steps (A7 holds). A8 FAILS: I had declared that the tables go further on a line, the walk
    being off by more than 0.001 at 16 steps; it was off by 0.0005 (in practice 0.0025 and 0.0040). After the
    fact: at 20 steps it was off by 0.0030 while the tables had cut 4e-12; the tables give every unit and
    whole outcomes at once (77 seconds, 191 MB), the walk one question at a time (5.6 seconds, a few MB).
  - Size is free (A9): the same turns around the asked unit in a line of 1,000,000 units gave the line of
    100's answer to 12 digits in the same 2.1 seconds (25 units touched); a 32 x 32 grid gave the 10 x 10's.
  - The 10 x 10 grid (100 units, the list would be 2^100 numbers): exact at 3 steps (A10); at 4, 6, 8, 10
    steps the two budgets' answers differed by at most 0.0014 (wild) and 0.0028 (gentle) (A11; a gauge, there
    is no truth to check against), 0.5 to 12 seconds a question. Wild chances were within 0.022 of a half at
    8 and 10 steps; gentle ones ran from 0.11 to 0.48.
  - Limits: questions about one unit or two neighbours only, never a whole outcome of all units; with wild
    turns the answer is close to a coin flip, so a small error is easy and what matters is the margin over
    the blind guess (8 times at 10 steps on the small grid); no truth on the 10 x 10 grid past 3 steps; one
    draw a setting; budgets to 100,000 (a million brought little at 20 to 54 seconds a question in practice);
    quarter turns (where no string splits and the walk is exact at any size) were not tested; nothing ran on
    a quantum computer; nothing new to science.
  - How to say it: it works, and it is the first thing in this thread that answers about a heavily tangled
    machine on a grid from a laptop: one qubit's chance to a fraction of a point, in seconds, from a few MB,
    and a million qubits cost the same as a hundred. The price is the size of the question, not of the
    machine: it tells what one or two qubits do, not what all of them do together, and with wild turns each
    qubit alone soon looks like a coin flip, because what the machine knows has moved into the joint pattern.
    Say A8 plainly: I expected the tables to beat it on a line by 16 steps and on this draw they did not.
- Experiment 44, the branches held in our tables, and meeting in the middle (2026-12-17;
  `research/quantum/branch_run.py`, `out/branch_run.out`; readings B1-B8 committed in 1301771 before the run,
  after practice on another seed (`out/branch_practice.out` is the first pass as it ran; the marks it showed
  wrong are named in the docstring); 322 seconds). The person, after experiment 43: "But our model can handle
  branching, so can we use our model capabilities to handle large branchings". Seven readings hold, one
  FAILS (B2). 100 units in a line, wild turns, five one-unit questions; the truth is the machine's tables.
  - TABLES (known: a matrix product operator in the Heisenberg picture): the walked-back question's branches
    held as a row of small tables (one for each unit, picked by its letter I, X, Z or Y) instead of a list of
    strings. Right with nothing dropped (1.8e-15; B1). At the same memory neither way won (B3 holds): a side
    of 64 (128,000 to 272,000 numbers) was off by 0.00015, 0.00121, 0.00304 at 12, 16, 20 steps, 100,000
    strings (300,000 numbers) by 0.00012, 0.00242, 0.00168. More memory helps the tables (B4): a side of 128
    (up to 901,000 numbers) 0.00001, 0.00014, 0.00071, 6 seconds a question at 20 steps.
  - B2 FAILS as declared: the side the question's tables need (12 digits) was 1, 2, 4, 8, 16, 32, 44, 75, 112,
    155, 225, 329, 479 after 1 to 13 steps back; I had declared that it doubles through 7 steps and it gave
    44, not 64, at the seventh. The other half of B2 was so: it was larger than the machine's largest side at
    8 steps (75 against 64) and at 12 (329 against 165). The question tangles faster than the machine.
  - MEET (known: the mixed Schroedinger-Heisenberg picture): the machine run forward through the first half
    of the steps in its own tables (light: 1e-8 dropped at a cut), the question walked back through the
    second half in its tables (side up to 128), joined in the middle. 16 steps as 8 + 8: off the truth by
    0.000004, 0.1 seconds a question; 20 steps as 10 + 10: 0.000008, 0.4 seconds, from 223,180 numbers for
    the machine's half (its full exact tables at 20 steps: 29.7 million) (B5). At 20 steps that is about 200
    times closer than the list and 90 times closer than the question's tables alone (B6). The 41 units around
    the asked one, run alone, give the same eight digits (B7: size is free).
  - BEYOND the truth (B8, a gauge): 24 steps worked out as 12 + 12 and as 14 + 10 agreed to 0.00006; 32 steps
    as 16 + 16 and as 20 + 12 to 0.00041 (4 seconds a question). 40 steps as 20 + 20 took 9 seconds a question
    and has nothing to be checked against. For scale: the machine's own tables held 10 million numbers at 16
    steps and by experiment 42's growth would ask for about 1.2e10 at 32 steps and 4.3e11 at 40.
  - Limits: a line only (on a grid the tables want a sheet, not built here); one-unit questions, never a
    whole outcome; with wild turns the chances at 24 to 40 steps were within 0.03 of a half, so the answers
    are small leans; no truth past 20 steps (two splits agreeing is a check of the method against itself);
    one draw; gentle turns not run; nothing ran on a quantum computer; nothing new to science.
  - How to say it: yes, and the good part is not where it first looks. Holding the question's branches in
    our tables instead of a list is no clear gain at the same memory, because the question tangles faster
    than the machine does. The gain is sharing the work: the machine goes forward half-way in its tables,
    the question comes back half-way in its tables, and they meet. Each carries half the steps, so the reach
    about doubles: 20 steps to five digits in half a second, 32 steps with two splits agreeing to 0.0004,
    for one qubit's chance on a line. Say B2 plainly: I said the question's tables double for seven steps
    and they doubled for six.
- Experiment 45, meeting in the middle on a grid (2026-12-17; `research/quantum/grid_run.py`,
  `out/grid_run.out`; readings G1-G10 committed in 5a9743f before the run, after practice on another seed
  (`out/grid_practice.out` is the first pass as it ran: three first-guess marks failed there and were changed
  before declaring, named in the docstring); 625 seconds). The person, after experiment 44: "now make it work
  on a grid". All ten readings hold. Wild turns, about 100 units, one unit's chance.
  - COLUMNS (known: how lines of tables are used on strips; the cost is known to grow exponentially with the
    width): the grid is folded into a line of columns, each column of r units one big unit (2^r states for the
    machine, 4^r strings of letters for the question), and experiment 44's meeting runs as on the line. Right
    against the full list on small grids (2e-10; G1) and on the grids of 100 where the list of the units that
    matter fits (9e-10 at 5 steps 2 wide, 1e-12 at 3 steps 3 wide, 3e-15 at 2 steps 4 wide; G2).
  - 2 x 50: the machine's exact side 4, 16, 62, 162, 415, 800 after 1 to 6 steps (27 seconds for the sixth),
    light 591 at 7 and 861 at 8 (70 seconds); the question's side 1, 2, 8, 32, 128 after 1 to 5 layers. 10 steps
    as 5 + 5 and as 6 + 4 with nothing cut: 6e-9 apart, 2 to 3 seconds a question. 11 steps as 6 + 5: nothing
    cut. 12 steps as 7 + 5 and 6 + 6: 0.000005 apart; 13 steps as 8 + 5 and 7 + 6: 0.000009 apart, 15 to 18
    seconds a question (G5). At 10 steps the walk with 100,000 strings was off the meeting by 0.0016 (plain)
    and 0.0008 (free first step); a blind guess of a half by 0.023 (G8).
  - 3 x 33: the machine's exact side 8, 64, 319 (3 steps), light 500 at 4; the question's side 56 to 111 at 4
    layers. 7 steps as 3 + 4 (nothing cut) and 4 + 3: 7e-7 apart, 1.5 seconds a question (G6). 8 steps as
    4 + 4: one split only, nothing to check it against.
  - 4 x 25: the machine's exact side 16, 256 (2 steps); the question's side 56 to 224 at 4 layers. 5 steps as
    2 + 3 and 1 + 4: 2e-9 apart; 6 steps as 2 + 4: nothing cut, 6 seconds a question; the walk with a free
    first step and 1,000,000 strings was within 0.0001 of it (G7).
  - The price of width (G3, G4): the machine's exact side is 200 or more after 5 steps (2 wide), 3 (3 wide),
    2 (4 wide); on the line it was 192 after 13. The question's side at 4 layers stayed under 600 at every
    width (32, 111, 224): what it touches is a small diamond, whatever the width.
  - FREE, for the 10 x 10 (a column has 1,024 states; the machine's tables carry one step at most): after one
    step every string of the question can be read off the machine directly, so the walk skips its last
    splitting. Exact at 4 steps with 9,860 rows (the plain walk with 100,000 strings threw something away
    there; it was exact to 3 in experiment 43). At 5 steps 100,000 and 3,000,000 strings agree to 0.0001 (G9).
    Practice: 16,000,000 strings at 5 steps were still not exact (94 million rows, 9 GB, 100 seconds a
    question). On the 4-wide grid at 6 steps the free first step took the walk's error from 0.0011 to 0.00035
    (G10; in practice the help was sometimes small, and on the 2-wide grid at 9 steps it was not there).
  - How far, exactly then checked: line (experiment 44) 20 and 32; 2 wide 11 and 13; 3 wide 7 (8 by one
    split); 4 wide 6; 10 x 10 4 exactly and 5 to four digits.
  - Limits: one unit's chance, never a whole outcome; wild turns only; 'nothing cut' is no cap biting (1e-12,
    or 1e-8 for a light half, is still dropped at a cut); past the exact the check is two splits agreeing, the
    method against itself; the column way was not tried past 4 wide (a column of 5 has 1,024 strings of
    letters, of 10 over a million); at 13 steps on the 2-wide grid the chances were within 0.02 of a half; one
    draw; a sheet of tables for wide grids is not built; nothing ran on a quantum computer; nothing new to
    science. Checked after the run: the 3-wide light half's largest side was exactly its cap of 500; with a
    cap of 4,000 the sides were the same, so the cap did not bite.
  - How to say it: yes, it runs on a grid, and the grid's width is the price. On a line a cut of the tables
    crosses one link; on a grid it crosses one link for every row, and every crossed link multiplies the
    machine's tables at every step. So 100 qubits in a line went 20 steps exactly (32 checked), 2 wide 11
    (13), 3 wide 7, 4 wide 6, and the full 10 x 10 4 (5 to four digits). The question's half barely notices
    the width; the machine's half is what breaks. Do not say the grid is solved: a wide grid with many steps
    is exactly where an ordinary computer runs out, which is why the real chips are grids.
- A quick check, not an experiment (2026-12-22; `research/quantum/split_check.py`, `out/split_check.out`;
  nothing fixed before it ran, one machine at 6 layers and one at 12, 16 units as the full list). The person:
  "split the connections from heavily tangled to lets say 5 lightly tangled layes, each containing all 100
  neurons ... and we run the algorithm on all 5 in same time or a single algorithm." Every link (cz between
  random pairs, 8 a layer, wild turns) was dealt to one of 5 groups.
  - The whole machine: 5.90 bits at the middle cut and 145 of 256 numbers for 99% (6 layers); 7.21 bits and
    196 of 256 (12 layers). Each group alone is light, as the person expected: 2 to 13 numbers at 6 layers, 6
    to 28 at 12.
  - Each group alone holds none of the true answer (share 0.000000 to 0.000180); the 5 results added 0.000004
    and 0.000036; multiplied 0.000001 and 0.000017; a blind guess 0.000020 and 0.000007. The 5 groups applied
    one after another inside each layer give exactly 1, but that is the heavy machine again.
  - Why (known science, nothing new): links act one after another on the same state, so five part-machines
    run apart are not parts of the answer. What does hold: ONE link is a sum of 4 untangled pieces
    (cz = (II + ZI + IZ - ZZ)/2, checked), so a machine is a sum of untangled machines, 4 for every link
    written that way: 4^48 = 7.9e28 for the 48 links of the 6-layer machine (circuit cutting; the paths of
    experiment 20).
  - How to say it: a quick look on 16 units, two machines, no readings fixed. Each layer does come out light;
    the five results do not put back together. Splitting exactly is possible link by link and costs 4 runs a
    link. Never say it was tested at 100 units, and never call it an experiment.
- Experiment 46, the assembly line (2026-12-22; `research/quantum/belt_run.py`, `out/belt_run.out`; readings
  L1-L9 committed in f11ed97 before the run, written AFTER a practice pass on seed 900 kept as it ran with my
  first-guess marks (`out/belt_practice.out`; four failed there) and a second look at more layers
  (`out/belt_practice2.out`); 191 seconds). The person, after the quick check: "what if we try the factory
  building line up anology, one part does something, passes on to other, add something more, then passes ...
  until the final product? try this". With a belt that carries anything the line IS the machine, so the test
  was the belt: every station fits the product into a box of fixed size (tables of side D at most, the
  smallest weights dropped) before passing it on; a meter multiplies the shares kept. All nine hold.
  - Part A, 16 units as the full list, random pairs, links dealt to 5 stations, 5 machines a cell. The whole
    machine needs 14-35, 105-145 and 192-196 of 256 numbers at 3, 6 and 12 layers. Share of the true answer
    that reaches the end (five stations): box 16: 0.932, 0.425, 0.027; box 64: 0.9997, 0.853, 0.166; box 128:
    1.000, 0.980, 0.568; box 256: 1 (L1, within 4e-16). L4: more stations do not help: five was never ahead
    of one station a layer, and one was ahead by up to 0.058 (box 128 at 12 layers: 0.711 against 0.568):
    every fitting loses a little. L3: the meter was within 0.022 of the true share in all 30.
  - Part B, the grid machine (links between neighbours). The meter against the truth at 16 units (1 x 16,
    2 x 8, 4 x 4; boxes 4 and 16): within 0.045 in all 18 (L6). At 100 units, by the meter alone, one machine
    each:
      line, box 16 (47,784 numbers): under 0.99 at layer 11, under 0.5 at 21, under 0.01 at 40
      line, box 64 (731,816 numbers): 0.99 or more through 23 layers; 0.681 after 40
      2 x 50, box 16: under 0.99 at 4, under 0.5 at 6, under 0.01 at 10
      2 x 50, box 64 (729,632 numbers): 0.99 through 6 layers; under 0.5 at 11; under 0.01 at 16
      4 x 25, box 16: under 0.99 at 2, under 0.5 at 3, under 0.01 at 5
      4 x 25, box 64 (1,409,536 numbers): 0.997, 0.943, 0.591, 0.243 at 2, 3, 4, 5 layers; under 0.01 at 7
    The list for 100 units would hold 1.3e30 numbers.
  - What practice corrected: I had guessed the box far too weak (first guesses: whole for only 6, 3 and 1
    layers by the 2^layers rule, and lost by 12, 6 and 3; the pass: whole for 11 layers on the line, nowhere
    near lost). With wild turns the weights fall off fast, so far less is lost than the rule's worst case.
    The meter marks (0.05) held with little room and were widened to 0.08 before declaring; said in the
    docstring.
  - Limits: one machine a shape at 100 units; the meter cannot be checked there (no truth), only at 16; random
    pairs were not run at 100 units (a link between far units is not built in the column tables); boxes over
    64 were not run at 100 units; wild turns only (other steps may fill the box sooner); marks fixed after
    practice. Nothing new to science (this is how tables are always run: Vidal 2003-2004; the meter: Zhou,
    Stoudenmire and Waintal 2020, named from memory); nothing ran on a real quantum computer.
  - How to say it: the assembly line is how our machine already runs, and it works exactly as far as the box
    on the belt is big enough for the product. With a fixed box the answer fades as the work grows, sooner
    the more links cross the middle; splitting the work over more stations does not help (a little worse);
    and the meter says honestly how much is left where that could be checked. At 100 units a box of 64 (about
    a million numbers) keeps 99% for 23 layers on a line, 6 layers 2 wide and 2 layers 4 wide. This is the
    'fixed memory with an error meter' offered earlier. Never say a heavily tangled 100-unit machine was run
    exactly, that the meter was checked at 100 units, or that stations make the box smaller.
- Experiment 47, the one machine (2026-12-23; `research/quantum/one_lib.py` is the machine,
  `research/quantum/one_run.py` its test, `out/one_run.out`; readings O1-O10 committed in d4857c5 before the
  run, after practice on seed 900: `out/one_practice.out` is the first pass as it ran, `out/one_practice2.out`
  the final script's; 288 seconds). After experiment 46 the person asked "what do you suggest?"; I suggested
  one machine with a front door, a memory budget, a trust meter, a fallback and links between far units, and
  they answered: "Build the machine". Nine of ten readings hold; O9 FAILS (below).
  - What it is. A program of turns (ry, any angle), sign flips (Z) and links (cz) between ANY two units,
    with the shorthands mix (H), flip (X) and cnot; a budget in numbers (default 3,276,800, 26 megabytes).
    The machine picks the way: the full list when 2^units fits (21 units under the default budget); else
    experiment 46's tables in the largest box the budget allows (side 64 at 100 units), a far link made
    exactly as two pieces run down the line and fitted back into the box, with the meter. For a question
    about one unit it gives the chance, the way and `off`, a guide to how far the chance may be off
    (`trusted` when off is 0.1 or less): the tables if their guide allows (sqrt(1 - meter); 0.1 is a meter of
    0.99); else the cone (only the steps that can reach that unit, run exactly on the units they touch, when
    that list fits the budget); else the walk (experiment 43's follow-the-question with the budget; guide
    half of sqrt(1 - share kept), a rule of thumb). Whole readings come from the list or the tables.
  - The run (seed 47). O1: against the full list at 14 units the tables (big box) were off by 1.4e-14, the
    cone and the walk by 3e-16, 20,000 readings by 0.009. O2: no run held more numbers than its budget. O3:
    the meter with far links, 16 units, random pairs, boxes 8 to 128, 20 machines: within 0.017 of the true
    share; every unit's chance inside sqrt(1 - meter); with the meter at 0.98 or more (6 machines) no chance
    off by more than 0.0048. O4: the all-tied state on 1,000 units: 106 readings all 0s, 94 all 1s, none
    other, 7,992 numbers, 0.4 seconds; the hidden string on 100 units (49 links to one far unit): 20 of 20
    readings equal to it, 488 numbers. O5: 100 units, neighbours, box 64: the meter 0.99 or more through 23
    layers on a line, 5 layers 2 wide, 2 layers 4 wide (about 0.8 million numbers each). O6: 1,000 units on a
    line, box 64 (8,121,000 numbers held, 88 seconds): 0.99 or more through 18 layers. O7: 2 x 50 after 4
    layers: the tables and the exact cone agreed within 3.6e-07 on six questions. O8: 100 units with random
    pairs (the heavy case experiment 46 could not run): the tables' meter 0.824 after 1 layer and 0.052
    after 2; the cone answered all 30 questions exactly at 1 to 5 layers (1, 2, 4, 8 and up to 16 units); at
    6 layers the walk answered 5 of 6 inside the tolerance; at 7 layers 1 of 6; at 8 layers none: flagged.
    O10: the door picks the list at 21 units and the tables at 22.
  - O9 FAILS. The walk's guide on 24 units where the truth is known (3 machines, 6 layers, 32 walk answers):
    every answer was inside its guide (none outside; the largest miss of all 32 was 0.032), and the trusted
    ones missed by 0.0018 at most; but the reading also asked for at least 5 trusted answers and there were
    3 (practice had 8). So the walk's guide was honest where it could be checked, on three trusted answers
    only: too few to lean on. The reading failed on the count I set; it stays failed.
  - What practice changed (all said in the docstring). A fault in the first cone (every link of a layer
    passed the question on, so a line's cone was the whole line); fixed before any pass. The first form of
    the machine had one trust mark of 0.99 for the meter and for the walk's share kept alike; practice showed
    the walk's share is a much looser gauge (an answer that kept 0.990 missed by 0.024, while tables at a
    meter of 0.99 missed by 0.0033 at most), so the machine was changed before declaring to give every
    answer one guide `off`. O9's first guess had failed in that first pass too (1 answer where it asked
    for 3). Against experiment 46's column engine this engine loses a little more on the wide grid (4 x 25
    at 3 layers: 0.843 here; it fits the box after every single link, the column engine once a column).
  - Limits: the guides cannot be checked at 100 or 1,000 units (no truth there); one machine a case there;
    wild turns only; a guide is not an error bar, and the walk's rests on 35 practice and 32 run answers at
    24 units; a question is one unit's chance (no pair questions from the cone or the walk); real numbers
    only (no steps with complex numbers); not in the build: meeting in the middle and the ledger for easy
    steps. Nothing new to science (matrix product states with truncation, light cones, Pauli propagation);
    nothing ran on a real quantum computer.
  - How to say it: there is now one machine with one door. It runs known algorithms exactly at 100 and 1,000
    units when they tangle lightly, runs wild circuits on a line or a narrow grid for as many layers as the
    box allows and says when the answer has faded, and on a heavily tangled 100-unit circuit it still
    answers a question about one spot exactly for 5 layers and roughly for 6, then says it cannot. It never
    went over its budget. It did not make the heavy case easy: past about 6 layers of random pairs at 100
    units it has no trusted answer. Never say it simulates any 100-unit circuit, that its guides were checked
    at 100 units, or that the walk's guide is established (O9 failed on too few trusted answers).
- Experiment 48, attention as the machine's memory (2026-12-23; `research/quantum/att_run.py`,
  `out/att_run.out`; readings A1-A7 committed in 5cd8b2c before the run, written AFTER a practice pass on seed
  900 kept as it ran with first-guess marks (`out/att_practice.out`; one guess failed there, three marks were
  changed, all said in the docstring); 699 seconds). The person: "you know how neural networks became so good
  with transformer models, with paper named attention is all you need. Can we try that here?" Attention had
  been used twice before, never for this: experiment 37's ready-made transformers (the lowest-energy state of
  100 magnets, right to five digits, each for one question) and a side remark in experiment 38. Here: a small
  transformer (two blocks of four-headed attention, 16 numbers a unit, all units read together by a hidden
  layer; 11,969 weights at 14 units; the best of four designs tried in scratch) is shown an arrangement and
  must return its number, fitted to the true list (the best case). Beside it an ordinary network with no
  attention (11,919 weights) and our tables. All seven readings hold.
  - Six states at 14 units (the list is 16,384 numbers). Share of the true state held (transformer, ordinary
    network; then the tables):
      the magnets' lowest-energy state (a pattern, no minus signs): 0.9815, 0.9965; tables hold 0.99 with 104
        numbers
      the machine after 1 layer on a line: 0.0000, 0.1886; tables exact with 104 numbers
      after 2 layers on a line: 0.6140, 0.9227; tables exact with 360 numbers
      after 4 layers on a line: 0.6794, 0.8659; tables hold 0.99 with 712 numbers
      after 2 layers of random pairs: 0.0058, 0.0017; tables hold 0.99 with 2,280 numbers
      after 8 layers of random pairs (the heavy case): 0.0520, 0.2626; tables with no more numbers than the
        transformer's weights (10,920) hold 0.7370; to hold 0.99 tables need 35,496 numbers, more than the
        list itself
  - A5: the transformer was ahead of the ordinary network on 1 state of 6, by 0.004 (both near nothing there).
    A step of the transformer costs about ten times the ordinary network's on this computer.
  - A6, learning by heart: the heavy state at 8, 10, 12, 14 units: 1.0000, 0.9929, 0.5107, 0.0520, with 34,
    10, 2.7 and 0.7 times as many weights as the list has numbers. It holds a heavy state only while it is
    several times BIGGER than the list.
  - A7: three times the training (4,500 steps): the 1-layer line 0.0000 to 0.0000; the heavy state 0.0520 to
    0.0000 (it ended lower, not higher).
  - What practice corrected: I had not expected the simplest circuit to be the worst. At 10 units the
    networks held 0.95 of the 1-layer line, but there they are ten times bigger than the list and learn it
    by heart; at 14 units they cannot, and they do not find the rule of the signs (a minus for every pair of
    linked units that are both 1: a kind of parity, which this thread's first experiments already found no
    network learns). My first transformer (a size and a sign angle from every unit) started with huge
    numbers and learned nothing; that was a fault of mine, found and replaced before any pass. First guess
    A4 failed in practice (equal-size tables held 0.57 of the heavy state, not under half).
  - Limits: a share is 'at least' (one fit, one start, fixed steps); small networks on one processor, where
    the published ones use many graphics cards for days; one design, the best of four on practice; fitted to
    the list, which cannot be done at 100 units; 14 units at most; wild turns only. Not checked here: the
    June 2026 paper noted under experiment 37 (one small transformer for each layer of a circuit, about 1%
    lost at 34 qubits, limited by depth). Nothing new to science (neural quantum states: Carleo and Troyer
    2017; with transformers: Viteritti, Rende and others); nothing ran on a real quantum computer.
  - How to say it: attention is a better way to FIND a pattern, and it helps where there is one: it held
    98% of the magnets' state, the kind of state the ready-made transformers hold at 100 magnets. A circuit's
    state has no pattern of that kind: its signs follow a rule that looks like coin flips to a learner, so
    the transformer held nothing of the simplest circuit, which our tables hold exactly in 104 numbers, and
    it held a heavy state only when it was several times bigger than the list. An ordinary network of the
    same size did as well or better, and three times the training did not help. Attention solved learning
    from examples; our wall is not a learning problem. Never say transformers cannot hold quantum states
    (they hold patterned ones very well), that this small test settles what a large trained one could do, or
    that the transformer 'failed' at one layer for lack of size (it is a sign rule it did not find).
- Experiment 49, the second build of the one machine (2026-12-24; `research/quantum/two_lib.py`,
  `two_run.py`, `out/two_run.out`; readings B1-B8 committed in 55f42ee before the run, written AFTER a practice
  pass on seed 900 kept as it ran (`out/two_practice.out`, all eight held there; one first guess, B6(c), was
  loosened from 6 pairs to 4, said in the docstring); 1,035 seconds). The person: "ok, build what is not yet
  built." The four pieces I had listed as not built went into a second build, so experiment 47's code stays as
  it ran: (1) steps with complex numbers (a phase step; S, T, x-turns, controlled phases, swap, a Toffoli from
  H, T and cnots, the Fourier transform and its inverse as shorthands; the walk and the cone carry the phase
  rule); (2) pair questions in every way (the joint chances of two units: from the tables, the cone's list, or
  three expectations by meet or walk); (3) meeting in the middle: the state goes forward in tables while the
  meter allows half the tolerance, the question walks back from the end held in tables of its own (a line of
  4-letter tables, I X Z Y; a link is a sum of four pieces), restricted to the question's cone, and the two meet;
  (4) a walk with twice the strings for the same budget, a faster squeeze (one mixed key instead of a sort on
  two words) and a second gauge (the change of its answer with a quarter of the strings); every answer still
  carries one `off` and `trusted` (off <= 0.1). Run once, seed 49: 7 of 8 hold.
  - B1 FAILED: on one of four random 12-unit programs with complex steps (148 steps, 92 turns and phases) the
    walk missed the list by 0.0001 where the reading asked for 1e-9; tables, cone and meet were exact to 1e-14
    on all four (pairs too, to 8e-15), the Toffoli right on all 8 inputs, the Fourier transform there and back
    at 10 units 20 of 20. After the fact (labelled so): a work cap I added to the second build (strings x turns
    under 50 million, to keep a deep walk from taking minutes) allowed 543,478 strings where that program's
    exact expansion needed more (862,068 seen), so the walk dropped some; its own guide knew (kept 0.99992,
    off 0.0044, the miss inside it). The reading asked for exactness and did not get it; the cause is a choice
    of the build, and it stays recorded as a fail.
  - B2: 34 runs, none over its budget (the largest used 69%).
  - B3: the Fourier transform there and back at 100 units, 130,694 steps: tables, meter 1.000000000, 20 of 20
    readings returned x, 3,152 numbers held of 3,276,800, 60 s. (The transform of a plain string is a product
    state, side 2: easy for tables. Period finding on a superposition was not run.)
  - B4, the meet's guide where the list can check it (22 units, box 16; the line at 14 and 16 layers, a 2 x 11
    grid at 7; 72 forced answers): inside the guide 72 of 72; trusted 49 (20, 15, 14 of 24); largest trusted
    miss 0.0068; largest miss of all 0.0216; tables' meters there 0.64 to 0.998.
  - B5, the reach at 100 units: the line at 28 layers (tables' meter 0.952) all 6 trusted by the meet (off
    0.050; split 20 + 8 layers; a split 3 layers earlier agreed within 0.0007); the 2 x 50 grid at 8 layers
    (meter 0.827) 6 of 6 (2 by the cone, 4 by the meet; within 0.0061); the line with phases at 20 layers
    (meter 0.884) 6 of 6 (within 0.0008). Experiment 47's tables alone were trusted to 23 layers on the line and
    5 on the grid; practice here put the meet at 28 to 36 on the line (2 of 6 at 36) and 8 to 10 on the grid.
  - B6, pairs at 100 units: on the line after 4 layers the tables' joints matched the cone's exact ones to
    1e-14 (ties of neighbours -0.043, -0.038, +0.126; far pairs 0); on random pairs after 3 layers the cone
    answered all 6 exactly (cones of 6 to 8 units); after 5 layers 6 of 6 trusted (1 meet, 5 walk; off 0.048 to
    0.084; cones of 26 to 30 units; ties +0.0001 to +0.0024). A scratch trial at 6 layers: 1 of 6, 150 s.
  - B7, the heavy case against the first build on the same programs (100 units, random pairs): at 6 layers 5
    of 6 against 4 of 6; at 7 layers 0 against 0; 5 against 4 in total. Chances agreed within 0.011. The
    second build took 1.5 times as long (it tries the meet first and runs the walk twice).
  - B8, the walk's guides where the list can check them (22 units, random pairs, 6 layers, 24 forced answers):
    inside the guide 24 of 24; trusted 18; largest trusted miss 0.0012; largest miss 0.0049; the second gauge
    up to 0.0071. (Experiment 47's O9 had 3 trusted of 32 at 24 units.) The door chose the cone on 20 and the
    meet on 4; all 24 trusted.
  - Limits: the meet's and the walk's guides are rules of thumb checked on 96 answers at 22 units, not proofs
    (the operator norm of what the question's tables drop can exceed the share dropped); the walk is not
    exact under its work cap (B1); a chance near 0.5 at deep layers is weak evidence that two ways agree (deep
    wild states give about 0.5 to everything); the heavy case moved by one trusted answer of 12 and none at 7
    or 8 layers; pairs in the heavy case cost three walks each and are trusted only to 5 layers; wild turns
    only; one seed; a noiseless simulation. Nothing new to science (matrix product operators, the mixed
    Schrodinger-Heisenberg picture, Pauli expansions, the textbook QFT); nothing ran on a real quantum
    computer.
  - How to say it: the four missing pieces are built and checked. Complex steps are exact (a Toffoli and a
    Fourier transform there and back at 100 qubits run right); pairs work in every way; meeting in the middle
    adds about 8 layers on the 100-qubit line (20 to 28) and 2 to 4 on the grid (6 to 8-10), and its trust
    guide held on 72 of 72 exact checks; the walk's guide held on 24 of 24 with 18 trusted where the first
    build had 3 of 32, so the rough method now has a tested trust figure, a rule of thumb and not a proof. The
    heavy case barely moved (one more trusted answer): the wall stands. One reading failed: the walk was not
    exact on one program because of a work cap. Never say the machine now handles heavy tangling, that the
    Fourier transform at 100 qubits shows a quantum speed-up (its input was a plain string, which makes it
    easy), or that the guides are proven.
- Experiment 50, a real problem: IBM's kicked magnet of 127 qubits (2026-12-24; `research/quantum/kick_run.py`,
  `out/kick_run.out`; readings K1-K7 committed in c33c746 before the run, written AFTER a practice pass kept as
  it ran (`out/kick_practice.out`: the problem has no dice, so practice used the angles between the declared
  ones and unit 66, not IBM's unit 62; one mark, K1(c), was loosened from 1e-9 to 1e-6 and the practice file
  shows it failing on the first mark); 1,535 seconds). The person: "give it a real problem to solve". The
  problem is the one IBM ran on its real 127-qubit processor (Kim and others, "Evidence for the utility of
  quantum computing before fault tolerance", Nature 618, 500, 2023): a magnet of 127 spins on the chip's own
  layout (144 links), every step turning every spin about X by theta and applying exp(i pi/4 ZZ) on every
  link. IBM measured the average magnetisation and two wide products (of 10 and of 17 spins) after 5 steps,
  and the magnetisation of unit 62 after 20 steps (60 layers, 2,880 two-qubit gates), which it called beyond
  exact checking; within weeks others computed it on ordinary computers (Tindall and others, tensor networks
  with belief propagation, arXiv 2306.14887; Begusic and Chan, sparse Pauli dynamics, arXiv 2306.16372; Liao
  and others 2308.03082; Patra and others 2309.15642). Added in the file for this problem, on top of the second
  build: right angles taken exactly in the walk (a quarter turn relabels a string and never splits it); the
  walk's work limit as a setting (1e9 here); a question about the product of Z over several units; the
  question walked ALL the way back in tables (meeting at the start, where the state is all zeros, so no forward
  run is needed). Angles: my own grid, k pi/16 for k = 0..8. An answer is the average of Z (-1 to 1), trusted
  when its guide is 0.2 or less. Run once: 7 of 7 hold.
  - K1, the setup: 127 units, 144 links, 2/89/36 units with 1/2/3 links; our build of IBM's step against plain
    matrices 2e-16; on a 21-unit piece cone and walk within 2e-12 of the list, the question in tables 6e-9.
  - K2, the known points: no kick, every unit's Z exactly 1; theta pi/2, exactly 0 (5 and 20 steps); IBM's two
    wide products at pi/2 exactly +1 and -1, one string each (which also checked that I had their letters
    right from memory; the -1 is our sign convention).
  - K3, part 1, the average magnetisation after 5 steps: EXACT for all 127 units at every angle (each
    question's cone has 19 units or fewer, a list of half a million numbers; 12 s an angle). The curve at
    0, pi/16, ..., pi/2: +1.0000, +0.9798, +0.9048, +0.7315, +0.4528, +0.1803, +0.0373, +0.0029, +0.0000.
  - K4, the guides beyond 5 steps where the list can still check (edge units at 6, 7, 8 steps, small budget):
    inside the guide 105 of 105 for the question in tables and 105 of 105 for the walk; the largest miss of a
    trusted answer 0.042; the guides are loose (misses up to 0.27 under guides up to 0.99).
  - K5, part 2, IBM's deep question (unit 62, 20 steps), question in tables / walk: theta 0: 1 exactly; pi/16:
    +0.9796 / +0.9795, both trusted, 0.0001 apart; 2pi/16: +0.858 / +0.838, both trusted (guides 0.13 and
    0.065), 0.020 apart; 3pi/16: +0.575 / +0.501, not trusted, 0.074 apart; 4pi/16: +0.264 / +0.181, not
    trusted, 0.082 apart; 5pi/16: +0.017 / +0.017, not trusted (they kept 0.2% of the question's weight);
    6pi/16 and 7pi/16: 0.000, not trusted; pi/2: 0 exactly. About 2 minutes an angle.
  - K6, part 3, the two wide products after 5 steps (the tightest of the meet, the question in tables and the
    walk): the product of 10 trusted at 8 of 9 angles (not at 5pi/16; values -0.0006, -0.008, -0.023, -0.013,
    +0.095, +0.318, +0.749, then +1); the product of 17 at 5 of 9 (0, pi/16, 2pi/16, 7pi/16, pi/2; not from
    3pi/16 to 6pi/16; -0.615 at 7pi/16, -1 at pi/2). Their cones have 30 and 59 units: no exact list.
  - K7: 78 machines, none over its budget.
  - Limits: the 5-step part is the part IBM itself could check exactly on an ordinary computer (as I recall
    the paper: its warm-up, not its claim); IBM's claim was the deep part, and there our machine vouches only
    for weak kicks (theta up to pi/8) and for the two ends; in the middle its two ways were 0.07 to 0.08 apart,
    so the estimate is not settled and the label is right, not only cautious; others settled it with heavier
    methods than ours. No number here was compared with the paper's or the follow-ups' published values (not
    at hand); the wide products' letters are from memory, checked only by the +-1 at pi/2; the angles are my
    grid, not IBM's list; the guides are rules of thumb (K4 is their check here); standard budget of
    3,276,800 numbers; a noiseless simulation of an ideal circuit (IBM's machine had noise and used error
    mitigation). Nothing new to science; nothing ran on a real quantum computer.
  - How to say it: we gave our machine the problem IBM gave its real 127-qubit quantum computer in 2023. The
    first part (5 kicks, the whole magnet) it solved exactly in about two minutes: each question only ever
    involves 19 of the 127 qubits. The hard part (20 kicks, the one IBM called beyond exact checking) it
    answered with trust only for weak kicks; in the middle range it gave a number and said plainly that it
    could not vouch for it, and its two methods disagreed there, so the warning was right. Other groups solved
    that middle on ordinary computers with heavier versions of the same ideas. Never say our machine beat or
    matched IBM's quantum computer, that it 'solved' the 20-kick question (only its easy ends), or that the
    5-kick part was beyond ordinary computers (IBM checked it exactly itself).
- Experiment 51, a protein-folding problem: a chain of beads on a grid (2026-12-24; `research/quantum/fold_run.py`,
  output `out/fold_run.out`, practice `out/fold_practice.out`; declared in 959ba97). Asked for as "Give it a
  protein folding or ppi". Folding was chosen: it is the one real quantum computers have been given, as a toy.
  The toy (Lau and Dill 1989): a chain of oily (H) and water-loving (P) beads on a square grid; a fold scores
  -1 for every two oily beads that touch without being neighbours on the chain; no two beads on one square.
  Written as on the real machines, two qubits a bond: 12 beads on 20 qubits, 20 beads on 36. IBM folded 10
  amino acids on 22 simulated qubits and 7 on 9 real ones (Robert et al., npj Quantum Information 7, 38,
  2021); IonQ and Kipu 12 amino acids on 33 real qubits (arXiv 2506.07866; "largest" is the companies' own
  word). The routine is IBM's kind: a circuit of turns and links gives whole readings, each a fold, an
  ordinary computer scores them, the angles are turned so that the best fifth improves. The chain of the
  run is the standard 20-bead benchmark HPHPPHHPHPPHPHHPPHPH and its 12-bead window PHPPHHPHPPHP.
  Run once, 570 s: **5 of 6 readings hold; P6 FAILED.**
  - P1 HOLD, the model: 30,073 valid strings at 12 beads and 83,779,155 folds at 20, both the known counts;
    the benchmark chain's best fold is -9, the published best (4 folds of 84 million reach it), found by
    checking every fold in 144 s.
  - P2 HOLD: the machine ran every circuit exactly (80 runs in tables, meter 1; none over budget).
  - P3 HOLD, 12 beads, 20,000 folds scored a run, 30 seeds: the routine reached the best fold (-4) in 4 runs
    without links and 2 with links along the line; blind tries in 2. No better than guessing.
  - P4 HOLD: tangling did not help (2 with links, 4 without; heavy tangling 1 of 5).
  - P5 HOLD: an ordinary search (simulated annealing, the same number of folds scored) did better: 19 of 30
    at 12 beads; at 20 beads its mean best was -7.40 against -4.60 and -4.50 for the routine (blind tries
    about -3.9).
  - P6 FAIL: at 20 beads the routine never reached -9 (0 of 20 runs; its best was -6), as expected, but the
    ordinary search reached it in 1 of 10 where the reading asked 3 (practice, on a chain with 136 best
    folds, had 5 of 10; the benchmark has 4). Left as a fail.
  - Limits: a bead chain on a grid is a cartoon, not a protein (no atoms, no water, no real energies);
    checking every fold solved it exactly in minutes and stops near 25 beads on this machine; the routine
    was one plain recipe (2 layers, one step size), not the tuned ones of the papers; nothing ran on a real
    quantum computer (the 20-bead circuit would be small there: 36 qubits, 70 two-qubit links); a
    protein-protein interaction problem was not tried.
  - How to say it: the machine was given the same toy folding puzzle real quantum computers get; it ran the
    quantum routine faithfully, and the routine found good folds no more often than guessing, with or
    without tangling, while a plain search did far better and checking every fold gave the true answer. Never
    say the machine folded a protein, or that tangling or a quantum computer helps folding here.
- Experiment 52, a virtual wave computer (2026-12-28; `research/quantum/wave_run.py`, output
  `out/wave_run.out`, practice `out/wave_practice.out`; declared in 861cdab). The person, after asking about
  LEDs and wires and then metamaterials: "we can work with wave computer ... we know how light moves, we know
  physics, we can design metamaterial, and predict unlike quantum computer. can we make a virtual wave
  computer?" Built: channels that carry an ordinary wave, programmable couplers, masks, lenses and free
  space, by the textbook rules of scalar waves; n channels are n numbers, not 2^n. Known science throughout
  (Reck 1994 and Clements 2016 meshes; Engheta's equation-solving metamaterial, Science 2019; Lin and
  Ozcan's diffractive networks, Science 2018; Grover's search with classical waves, 2002). Run once, 92 s:
  **7 of 7 readings hold.**
  - V1 the waves are right: energy kept to 1e-15; two slits give dark lines 500.0 to 500.5 apart where the
    textbook says 500; sent back, the wave returns to its start.
  - V2 any matrix job in one pass: meshes of 8 to 64 channels (2,016 couplers at 64) equal a drawn matrix
    to 1e-15.
  - V3 a loop solves equations of 16 unknowns to 1e-10, in 250, 2,508 and 21,884 round trips as the
    difficulty goes 10, 100, 1,000.
  - V4 a stack of 3 patterned layers (3,072 phases) names 96.7% of unseen handwritten digits (1 layer 81.8%,
    none 10.7%); a straight line 97.1%, an ordinary small network 98.2%; under 1% of the light reaches the
    detectors; masks wrong by 0.5 radians: 89.8%; the picture moved by 2 wavelengths: 75.8%.
  - V5 it runs quantum routines at a price in channels: Grover's search finds one channel in 1,048,576 in
    804 passes with all the light on it, but needs all 1,048,576 channels; the thread's 10-unit circuit on
    1,024 channels equals the machine's list.
  - V6 the twin adds no speed: its time grows with the channels (about 60 to 76 billionths of a second a
    channel a layer), and it multiplies by a 64 x 64 matrix 47,444 times more slowly than plain
    multiplication on the same computer. To hold k tangled units a wave computer needs 2^k channels: 50
    units is 1,100 square metres of chip at one channel a square micrometre, 100 units 2,486 Earths.
  - V7 imperfect parts: couplers off by 0.02 radians give a likeness to the design of 0.9939, 0.9873,
    0.9743, 0.9506 at 8, 16, 32, 64 channels.
  - Practice (seed 900) was 6 of 7: the slit check first measured bright lines, which each slit's own spread
    pulls inward by 1.2%; it now measures dark lines. Said in the file.
  - Limits: scalar waves only (no polarisation, no material losses, no reflections, perfect detectors);
    nothing was fabricated; the digit set is the small 8 x 8 one; the twin is a blueprint, not a faster
    computer.
  - How to say it: yes, a wave computer can be made in software and it is cheap, because ordinary waves are
    predictable. The same predictability means the virtual one is only the laptop doing the sums the slow
    way; its use is to design a real one, which would do its matrix job at the speed of light. It does not
    get round the quantum wall: it needs a channel for every number. Never say it is a quantum computer, or
    that anything ran on light.
- Experiment 53, the model as the simulator (2026-12-28; `research/quantum/guess_pred.py` (the answers,
  committed in ae15352 before any program ran on them), `guess_run.py` (the scoring, e866ca4), output
  `out/guess_run.out`, practice on other numbers `out/guess_practice.out` and `out/guess_practice2.out`). The
  person: "so we use ai like you to simulate it, not a computer. as you are aware of your capabilities in
  pattern and simualtion. give it a shot at physics problems". The test: the language model answered 33
  questions about the virtual wave computer by reasoning alone, with the range inside which each answer
  counts, and what it expected of itself in each kind; then the wave computer worked out the truth (51 s).
  Run once: **23 of 33 right; 4 of 4 readings hold.**
  - A, a rule exists (slits, a lens's focus, a two-path cell, the search's formula): 8 of 8 (expected 7+).
  - B, a pattern or trend exists (speckle statistics, a grating's picture returning (Talbot), a staircase
    of delays trapping the light (Bloch oscillation: said channel 32, and it held 100% of the light), meshes
    of 128 channels 0.903 said and 0.9037 found, the loop's trips 7,200 and 7,261, the stack with 2 and 5
    masks 92.5 and 96.5 said, 95.1 and 96.9 found): 13 of 13 (expected 8+).
  - C, small sums by hand (a chain of three couplers to four digits; six layers): 2 of 2.
  - D, only the sums give it (the brightest output of devices drawn by dice, or 30 layers deep): 0 of 10,
    where blind guessing expects 0.94 (expected: at chance).
  - Limits: the model chose the questions and the accepted ranges itself (some wide: the brightest speckle
    6.3 to 11.5, the 2-mask stack 89 to 96); three B answers leaned on figures seen in experiment 52; the
    hand sums took a page each where the computer takes a millionth of a second; the first practice pass
    showed the scoring program drew a slit half a step narrow (corrected before the run, the answers
    untouched). One draw of 33 questions on one small subject.
  - How to say it: the model can stand in for the simulator where the physics has a rule or a pattern (it
    knows which formula applies and can work it), and cannot where the answer hangs on the particular
    numbers of a particular device: there only the sums give it, and doing sums is what a computer is for.
    An AI model is itself a program on a computer, so it does not replace the computer; it replaces
    choosing the formula. The 23 of 33 as a whole means little; the split by kind is the result. A trained
    stand-in network (as in weather models or protein structure) is the real-world form of this idea and
    was not built.
- Experiment 54, a real problem for the wave computer: reading handwritten digits with light (2026-12-28;
  `research/quantum/light_run.py`, declared in 9d0246a, output `out/light_run.out`, practice passes
  `out/light_practice.out` and `out/light_practice2.out`, picture `out/light_reads_digit.png`). The person:
  "give the wave computer a real problem to solve". The problem is the one a real wave computer was built
  for: Lin and others, Science 361, 1004 (2018; arXiv 1804.08711, read): five patterned plates, 3D-printed,
  lit at 0.4 THz; a handwritten digit is the lit object and the brightest of ten detectors names it (their
  design named 91.75% of the 10,000 standard test digits (MNIST) in their computer, with 38 to 53% of the
  light on the right detector; printed, it agreed with the computer on 88% of 50 printed digits). Built
  here in experiment 52's wave model at half the paper's width (five plates of 100 x 100 neurons, 50,000 in
  all, a quarter of theirs; the full width takes hours a round on this computer), trained on the first
  55,000 training digits for 6 rounds, the 10,000 test digits read once. Run once (31 minutes): **6 of 6
  readings hold.**
  - The plain design named **92.82% of the 10,000 test digits** (9,282), with 39.9% of the output light on
    the right detector and 81.1% on the ten together.
  - Beside it on the same digits: a straight line 92.49%, an ordinary small network 97.15% (3 seconds to
    train against the plates' 11 minutes). The plates are barely above a straight line: light through
    plates adds up like one, and only the detector's reading of brightness is not.
  - Imperfect hardware (4 draws a case): delays printed wrongly by 0.2 radian 92.83%, by 0.5 radian 91.60%,
    by 1.0 radian 29.79%; absorption (a flat plate passing 49% of the power) 92.82%; but **each plate a
    neuron out of line (0.4 mm in the printed device) 40.64%** (worst draw 19.26%), three neurons 12.42%.
  - The sturdy design (the same plates trained while shaken by up to a neuron): 88.54% in place, 84.36% a
    neuron out of line, **82.72% "as printed"** (0.2 radian, a neuron out of line and absorption together;
    the plain design 36.63%), agreeing with its own perfect reading on 91.38%; three neurons out 42.07%.
  - Cost: the twin reads a digit in 1.2 thousandths of a second; in a printed copy the light would cross
    the 90 mm of plates in 0.30 billionths of a second with no power but the lamp.
  - First guesses practice showed wrong (all on practice digits, before declaring): plates started from
    random delays read as well (92.98%) but fell to blind guessing with a neuron out of line, and could
    not learn at all while shaken (9.6%), so plates start flat; my first absorption rule put each plate's
    thickness step through its most used delays; and the first practice pass failed the mark I had set for
    "as printed" (6% where 88% agreement was the mark), which is why the run has two designs.
  - Limits: half the paper's width; scalar waves through thin plates, no reflections; a plate can be out of
    line only by whole neurons here (a careful print is probably closer, which this grid cannot show); the
    absorption rule is mine, not the paper's measurement; one seed; the marks were set after practice (the
    sturdy design's cost of a neuron out of line was 4.17 points against a mark of 5); the picture's
    caption line was re-set after the run (the image only). Reading these digits is an easy, solved problem.
  - How to say it: the virtual wave computer designed a device of the kind a real laboratory printed, and
    it reads handwritten digits about as well as that laboratory's own design did in its computer (92.8%
    against 91.75%, at half the size). It also showed what a builder must know: a plate one neuron out of
    line ruins the plain design, and training while shaken fixes most of that at a price of four points.
    An ordinary small network reads the same digits better (97%) and is trained in seconds; what light
    would add is speed and no power, and that needs a printed device, which was not made. Nothing was
    printed and nothing ran on light; nothing here is new to science.
- Experiment 55, docking proteins with the wave computer (2026-12-28; `research/quantum/bind_run.py`,
  declared in 1ea6055, output `out/bind_run.out`, practice `out/bind_practice.out` and
  `out/bind_practice2.out`). The person: "Expand it more and try protein binding". The problem is which way
  two proteins lock together, and it is the wave computer's natural job: the standard method
  (Katchalski-Katzir, Shariv, Eisenstein, Friesem, Aflalo and Vakser, PNAS 89, 2195 (1992)) scores every
  relative position at once with a Fourier correlation, a lens does a Fourier transform in one pass of
  light, and their paper says plainly it could be done optically. Ten enzyme-inhibitor complexes from the
  public RCSB site, each poured into 1.2 A cells (the big one a skin worth +1 and a core worth -15, the
  small one 1 where its atoms sit), 2,628 turns every 20 degrees, the ligand handed over turned at random,
  a hundred places kept 5 A apart, the ten best rounded with 26 small turns. A hit is within 5 A of the
  crystal pose. Run once (56 minutes): **9 of 10 readings hold.**
  - The machinery works: given the crystal turn, one correlation picks the crystal position out of 0.6 to
    1.7 million shifts for all ten complexes, and it is **1,123 times faster** than scoring those shifts one
    at a time (60 thousandths of a second against 1.1 minutes). A whole complex is 3.3 billion placements.
  - Blind, on the bound structures: a hit among the hundred best for **7 of 10**, among the ten best for 5
    of 10, and ranked **first after rounding for 5 of 10** (2PTC 2.09 A, 1PPE 2.25, 1CGI 0.45, 2SNI 1.95,
    1UDI 1.08). Missed outright: 1CHO, 1ACB, 1AVX; 2SIC came 20th and 1BRS 19th of the hundred.
  - On the honest test, each side taken from its own separate structure: **0 of 4**, against 4 of 4 for the
    same four as bound structures. A protein changes shape a little when it binds, and shape alone cannot
    bridge that.
  - What a built correlator would need: its filter must hold about 12 bits (at 8 bits the crystal position
    is lost for 9 of 10; at 12 and 16 it is kept for 10 of 10; the classic phase-only filter loses all 10,
    because this score counts overlap, which is amplitude). Its lens must be wide: cut to half the grid's
    frequencies all ten still win, cut to a quarter all ten are lost.
  - E10 FAILED, and informatively. Practice on 1TGS showed a whole blind search breaking under a 12-bit
    filter with 1% detector noise (29.60 A against 1.32 A with no limits) while both passed a single
    correlation, so the run declared that the same would happen on 2PTC. It did not: 2PTC gave 2.09 A under
    good hardware, poor hardware and no limits alike. How good the hardware must be depends on how clear
    the winner is: where the right answer wins outright, crude hardware suffices; where it sits eighth
    among near-equal answers, the largest of a million detector-noise draws is enough to reorder them.
  - Limits: shape only, no electric charge, no water, no flexibility; the skin and core were tuned on two
    practice complexes (1TGS, 1CSE) that are not in the run; 20-degree turns, so even a perfect search is
    0.6 to 2.9 A out before rounding; ten complexes of one easy family; the correlator's limits are
    modelled, not measured on a bench; the first attempt to build the lens from the wave model's own
    propagation did not reproduce a Fourier transform at these apertures (the small-angle approximation
    behind "a lens Fourier-transforms" breaks when an N-point grid maps onto an N-point grid), so the
    textbook far-field relation is used; nothing ran on light.
  - How to say it: a lens scores every way two proteins can sit against each other at once, and that part
    is real and about a thousand times faster than doing it one at a time. The hard part is not the speed:
    with the shapes taken from the answer (both sides cut out of the solved complex) this finds the right
    fit about half the time, and with the shapes as they are actually measured apart, never. What docking
    needs is better scoring (charge, water, give in the structures), which is arithmetic a lens does not
    do. Never present this as a docking method or as a wave computer doing biology.
- Experiment 56, the three machines on one job (2026-12-28; `research/quantum/three_run.py`, declared in
  17a5d18, output `out/three_run.out`, practice `out/three_practice.out` and `out/three_practice1.out`).
  The person: "Hece we combine our cpu/quantum computer with wave computer". The job is experiment 55's
  docking, which splits three ways by kind of work: the CPU pours the two molecules into a cube of cells,
  lists the turns and rounds the answer; the wave computer scores every relative position at once for one
  turn (a Fourier correlation, which a lens does in one pass); the quantum machine (`two_lib.One`) searches
  the 2,628 turns for the best-scoring one by amplitude amplification (Durr and Hoyer maximum finding on 12
  units, 4,096 rows). Run once (4.2 minutes): **6 of 6 readings hold.**
  - Each part is what it claims: the wave pass matches the shift-by-shift sum to 5.1e-16 of the largest;
    Grover built from the machine's OWN gates (10 units, 8 helpers, 25 rounds, 35,370 gates) leaves 99.95%
    of the chance on the marked row with every helper back at 0.
  - The chain is correct: on both complexes it lands on exactly the same pose as the plain scan, 0.000 A
    apart.
  - The quantum search really is cheaper in LOOKS: it picked the same turn as the CPU in 20 of 20 tries on
    both complexes, using a mean of **132 and 129 looks against the CPU's 2,628** (about 20 times fewer).
  - And it is dearer in WORK, which is the point: the oracle can only mark a turn whose score is already
    known, so the chain spends **the same 5,256 wave passes** as the plain scan; and a look is a Grover
    round of about 1,786 gates where the CPU's look is one comparison, so counted in elementary steps the
    quantum pick costs **91 times** the CPU's scan of the same numbers. Loading measured data into a
    quantum machine costs what the quantum search saves.
  - Where the quantum part does win: with an oracle it works out from the row's number alone (a rule, no
    data to load), it finds the marked row of 1,024 in 25 looks against 512 for an average scan, 20 times
    fewer, with 99.95% of the chance on it. Both reflections are the machine's own gates there.
  - The three bills for the same search of 4,096 things: the CPU 4,096 looks and 4,096 numbers; the wave
    computer 50 passes but **4,096 channels** of hardware (99.99% of the light on the marked channel); the
    quantum machine about 50 looks on **12 units**. For searching, light buys the passes but pays in
    hardware that grows as the number itself, while the quantum machine's grows as its logarithm. That
    difference, not speed alone, is what a quantum machine is for.
  - Honesty, as recorded in the file: the docking oracle is applied straight to the machine's list of
    numbers, because no short circuit knows 2,628 measured scores; only the rule-based search of T5 runs
    entirely on the machine's gates. The first version marked T4 on wall-clock, which held by a tenth of a
    second and said nothing; it was changed to a count of elementary steps before the run and practice run
    again.
  - A looser wording than the code: T2 says "the same final pose as the plain scan of experiment 55", and
    what the code compares is the plain scan done here, which rounds only the single best turn. They
    matched exactly. Experiment 55's own answer for 2PTC (2.09 A from the crystal pose) differs from this
    chain's 38.22 A because experiment 55 kept a hundred places and rounded the ten best, and rounding
    reordered them; 1PPE came to 2.47 A here against 2.25 A there, for the same reason.
  - How to say it: the three machines chain together and the chain gives the right answer, but each
    junction costs what the next machine saves. The division of labour that pays is the one experiment 55
    already used: the CPU prepares, the wave computer does the one big linear step, the CPU picks. A
    quantum machine pays only when it can work out what it is looking for by itself; the moment it has to
    be told measured numbers, the telling costs more than the looking saves. Never present this as a
    quantum speed-up for docking.
- Experiment 57, the smallest living cell as a balance sheet (2026-12-28; `research/quantum/cell_run.py`,
  declared in d78d5e3, output `out/cell_run.out`, practice `out/cell_practice.out`). The person, told that a
  whole human cell is out of reach but the simplest bacterium has been done: "try it on syn3a cell first see
  if we can simulate that." JCVI-syn3A is the laboratory-built bacterium with the smallest genome of any
  cell that grows by itself. Its published parts list was downloaded as data (outside git, scratchpad
  `syn3a_data/` and `syn3a_zenodo/`): the genome (NCBI CP016816.2), the metabolic network, the laboratory
  table of which genes the cell cannot lose and the enzyme capacities (Breuer and others, eLife 2019,
  supplementary files 3, 7 and 9), and the authors' whole archive of their later model with rates (Zenodo
  10.5281/zenodo.5780120, 203 MB: 300 KB of rate constants and their program, read as text, never run).
  This first level is flux balance analysis on our own solver (scipy): what the cell must do to keep every
  substance made as fast as it is used, growing as fast as its food allows. Run once: **9 of 9 readings
  hold**, in 5.0 seconds.
  - The parts list is the published one: 493 genes (452 for proteins, 38 for RNA, 3 broken) on 543,379
    letters; 338 reactions, 304 substances, 155 genes.
  - Growth: one doubling in 2.0244 hours, the paper's figure to the last digit. The living cell takes
    about 105 minutes, so the model is 16% slow.
  - One gene out at a time, all 155: the paper's own verdict for 155 of 155 (123 lethal). Against the
    laboratory, on the 153 that can be scored: needed in both 101; model says needed, the cell lives but
    grows badly 22; model says dispensable but the laboratory says essential 4, grows badly 14; dispensable
    in both 12; **never** needed in the model and dispensable in the laboratory. Right for 135 of 153
    (88%) when "grows badly" counts as needed, 83% when it does not: the paper's Table 4 exactly.
  - Two genes at a time among the 32 dispensable ones (496 pairs): one lethal pair, the two amino acid
    permeases 0876 and 0878, as the paper reports.
  - Capacity (copies of an enzyme times how fast one copy works): 103 reactions have one, 84 carry flux,
    19 are asked for more than their capacity (the paper: 105, 86, 19).
  - Room to spare, which is what a drug must overcome: of 54 reactions of needed genes that the cell
    cannot do without and that have the capacity, 94% keep full growth with half the enzyme blocked, 78%
    with nine tenths blocked, 46% with 99% blocked; the middle one tolerates 98%. Least room:
    phosphoglycerate mutase 25%, the methionine-tRNA enzyme 48%, FTHFCL 49%, the tyrosine-tRNA enzyme 50%,
    enolase 53%. This is the model's output and is not tested against anything.
  - Corrections to the file's own wording: its "known before the run" says 114 deletions were lethal "by
    growth alone" in the probe; the run shows what they were: 113 leave no balanced state at all and 10
    close a reaction the model says must run (the eight parts of the proton pump, the protein-turnover
    gene and 0799). The verdicts do not change.
  - Limits: a reproduction of the authors' model, not a finding; C2 to C5 had been seen in a probe before
    the declaration (said in the file), C6 to C9 had not; a balance sheet has no time, amounts or doses,
    and cannot tell a sick cell from a healthy one, which is where all 18 of its misses are; the 155 genes
    are a third of the genome; growth rests on measured food uptake and an energy cost the authors fitted;
    capacities use turnover numbers from other organisms.
  - How to say it: yes, the simplest cell's chemistry can be simulated here, in seconds, and it matches the
    laboratory's gene-by-gene test 88% of the time, never wrongly calling a gene needed. It is the
    published model run on our own solver, at the level of a balance sheet. The next level is the same
    cell moving in time.
- Experiment 58, the smallest living cell moving in time (2026-12-28; `research/quantum/cell_parts.py`,
  `cell_life.py`, `cell_time_run.py`, declared in a9cbd0f, output `out/cell_time_run.out`, practice
  `out/cell_time_practice.out`). The second level of "try it on syn3a cell first see if we can simulate
  that." The cell's makers and colleagues published a whole-cell model with rates (Thornburg and others,
  Cell 185:345, 2022, doi 10.1016/j.cell.2021.12.025, read through PubMed Central PMC9985924; files at
  Zenodo 10.5281/zenodo.5780120): every gene read into messages and proteins by chance events, the DNA
  copied gene by gene, 175 chemical reactions as rate equations, the membrane growing, exchanged once a
  second. Their program needs their own simulator and, by the paper, roughly four hours for one cell. Ours
  is a re-write as one small simulator: their tables read as data, the numbers that exist only inside
  their Python programs read out of the program text with Python's `ast` (never run, never imported), the
  rules written again by us. 28 cells lived 120 minutes each (12 untreated, 16 with one enzyme blocked),
  seeds from 58001. Run once: **10 of 10 readings hold**, 32 minutes for all, 274 seconds a cell on one
  core (26 times faster than the cell lives).
  - The parts: 175 reactions (the authors' count), 455 protein genes, 29 transfer RNA genes, 2 ribosomal
    operons; 288 substances followed.
  - The first two minutes against the one run the authors saved: the five sugar-burning speeds 0.793,
    0.782, 0.753, 0.752, 1.493 mM a second against their 0.808, 0.853, 0.709, 0.705, 1.409 (the worst 8%
    off). ATP 3.32 mM at one minute (theirs 3.30) and 3.67 at two (theirs 3.20: 15% high, not mended).
  - Staying alive: 11 of 12 untreated cells still burn sugar at 120 minutes; one ran out of the
    intermediate the sugar uptake needs and stopped at minute 72 (the paper: 16% of its cells).
  - Growth: volume doubled at 60 to 69 minutes (middle 62.6; the paper 56 to 72), surface at 93 to 103
    (middle 98.1; the paper 88 to 112); 11 of 11 inside both ranges.
  - DNA: copying started at 3.5 to 21 minutes (middle 7.1; the paper 3 to 36, mean 10) and one full copy
    was done at 57 to 80 (middle 68.9; the paper 56 to 90, mean about 70); a second round started in 10 of
    11 cells at 63 to 95 minutes (the paper: 141 of 174 at 58 to 110); DNA at the end 2.92 chromosomes'
    worth on average (the paper 2.8).
  - Proteins: all together 2.06 to 2.31 times the start at 105 minutes (middle 2.19). Single proteins
    inside 1.75 to 2.25 times: 54% when averaged over the 11 cells, 27% to 31% in one cell; the paper has
    77% over 174 cells (a protein with ten copies is made from one or two messages in a life, so the share
    rests on how many cells are averaged; not shown to be the whole reason).
  - Energy, a second, minutes 2 to 10: glucose 16,351 molecules (the paper 15,000); ATP made 37,108
    (about 35,000); pumping 5,941 ATP (about 5,000); loading transfer RNAs 3,127 ATP (about 2,500); the
    ATP synthase backwards 10% (about 10%); 3,016 amino acids joined for 6,051 GTP. PFK is the largest
    user with 49%; the paper says 75%.
  - Pools: ATP 5.3 mM at minute 10 and 18.7 at 120 in the middle cell, GTP 3.3 and 9.8, rising in 11 of 11
    as the paper says; the DNA letter dATP under 0.01 mM at a ten-minute mark in 6 of 11.
  - The drug test (a blocked enzyme stands in for a drug). Thymidylate kinase, the one gate to the DNA
    letter T, gene 0045, essential in the laboratory: blocked by half, all 4 cells copied their DNA on
    time (63 to 68 minutes); by 90%, the 3 living cells finished at 97 to 117 minutes, about half an hour
    late (one died at minute 101); by 99%, 0 of 4 finished: DNA stood at 1.18 to 1.22 chromosomes' worth
    while the cell went on growing (surface doubled at 110 to 117 minutes, proteins 1.9 times). The
    control, deoxyribose-phosphate aldolase 99% blocked (gene 0732, dispensable in the laboratory): 4 of 4
    copied on time (62 to 75 minutes).
  - Not matched, and said in the file before the run: UTP is not level (its highest reading after minute
    10 is 48 times its lowest in the middle cell; the paper calls UTP and CTP roughly level); ATP ended as
    high as 46 mM in one cell and pyrophosphate at up to 100 mM, which no living cell holds (the paper
    says its own high phosphate and pyrophosphate may be wrong for this cell); PFK's share; ATP at two
    minutes; the single-protein share.
  - Found in practice and mended before the readings were fixed: amino acids were first taken from the
    loaded transfer RNAs once a second, which capped protein making; a line that clipped amounts inside
    the solver made it crawl; speeds were read at the wrong moment of the second; glucose was printed in
    the wrong unit. The first drug target, thymidine kinase (gene 0140, essential in the laboratory), did
    not stop the copying when 99% blocked: in the published rate laws a nucleotidase written as a
    reversible step runs backwards when phosphate is high and makes the same product. That is a property
    of the model, not of a cell (a full deletion was not tried); the test was moved one step on before
    any run.
  - Limits: the authors' model with their numbers, re-written; a reproduction with stated differences
    (transfer RNA loading as rate equations, amounts not rounded, our solver), not a finding. Only the
    paper's text and one saved two-minute example could be compared, not its figures or full runs. The
    paper's four hours and our 274 seconds are different programs, one part simplified here: not a like
    for like race. The cell has no shape and does not divide; nothing regulates genes; the ribosome count
    does not grow. A blocked enzyme is not a drug: nothing about a molecule reaching or binding it. The
    marks for the middle cell were set after two practice passes of 10 cells. Everything is a simulation.
  - How to say it: yes, the smallest cell can be simulated here moving in time: a two-hour life in under
    five minutes on one core, growing, copying its DNA and doubling its proteins on the published model's
    schedule; blocking the right enzyme stops the DNA copying, more of it the later, and blocking a
    dispensable one changes nothing. It is the published model on our own simulator, and where the model
    is unrealistic (pools that climb too high, a way round an enzyme the laboratory finds essential) ours
    is too.
- Experiment 59, the smallest living cell in three dimensions, ten minutes on the three machines
  (2026-12-29; `research/quantum/cell_space.py`, `cell_space_run.py`, declared in a4adb30, output
  `out/cell_space_run.out`, practice `out/cell_space_practice.out`). The person: "ok, run the 3d part same
  using 3 things we have and run it for 10 minutes and see where we get to. like runtime should be 10
  minutes". The cell's makers also published a 3D model (the same paper, Thornburg and others, Cell 2022;
  folder RDME_gCME_ODE of the Zenodo archive): the cell on a grid of 64 x 64 x 64 boxes of 8 nm, 503
  ribosomes where a tomogram found them, the chromosome as a string of beads, every molecule hopping every
  30 millionths of a second; by the paper 8 hours on a Tesla V100 graphics card for the first 20 minutes
  of cell life, which is as far as the published 3D model goes (no DNA copying, fixed shape). Ours is a
  re-write on top of experiment 58's stirred cell (their geometry files read as data, their 3D programs
  read as text and never run), simplified: above all no polysomes. Four arrangements, 600 seconds of
  computing each on one core, side by side: ALL-HOP (every molecule hops, the authors' way, ordinary
  computer alone); FINE (ordinary computer alone, the 68,000 proteins not followed, polymerases and
  messages at the authors' step); TRIO a and b (ordinary computer hops polymerases and messages at four
  times the step and runs chance events and chemistry; the virtual wave computer carries the proteins as
  one field and gives each new membrane protein's cloud; the quantum machine repeats 14 of the wave
  computer's passes on 18 units). Seeds 59001 and 59002.
  - Where each got to in 600 seconds (S1): ALL-HOP 14.1 seconds of cell life; FINE 12 minutes 57 seconds;
    TRIO 38 minutes 45 seconds and 37 minutes 24 seconds (TRIO a passed the paper's 20 minutes after 297
    seconds of computing). By the paper's figure the authors' program on their V100 does 25 cell-seconds
    in 600 seconds; that comparison is loose, since ours is a far lighter program.
  - Marks, 8 of 9. HOLD: the wave computer's field against 68,000 literally hopped proteins, the share in
    the shell at six times in the first tenth of a second, largest difference 0.0035 (bar 0.006); a new
    membrane protein's cloud against 20,000 hopped walkers, the share caught by a SecY in 50 ms, 0.007
    and 0.004 high (bar 0.015); the quantum machine's passes equal the wave computer's to 7e-15; the
    longer step does not change the bindings (FINE against TRIO a: 0.031, 0.011, 0.030; bars 0.05, 0.10,
    0.10); against the paper's 3D averages over its 20 minutes: polymerases at work 64.6 (paper 63),
    ribosomes at work 177.9 (paper 220; inside the bar of a fifth by 2), proteins from one message 4.15
    (paper about 4); every cell alive. DOES NOT HOLD: a message's half-life, 1.48 minutes against the
    paper's 1.97 (bar 1.58 to 2.36), as practice had shown; the likely reason is ours (no polysomes, so a
    message is free more of its life), and how the paper averaged its half-lives is not known to us.
  - Reported: where things are matters little in this cell (bindings were 98% of what stirring would give
    for a message on a ribosome, 92 to 94% on a degradosome, 99 to 100% for a polymerase on a gene). The
    wave computer's once-a-second pass returned an even field every time: a protein crosses this cell in
    about a hundredth of a second, so the 68,000 proteins need no following, which is the whole shortcut.
    TRIO's time: wave computer 59 s, quantum machine 16 s (1.15 s a pass, 222 times the wave computer's);
    without them the ordinary computer alone would have had 14% more time. Past minute 20 (outside the
    published model): ATP climbing to 9 to 10 mM by minute 38.
  - Practice (seeds 900001, 900002; a full 600 seconds) gave the same 8 of 9; the bars were not moved.
    Slips mended before the readings were fixed: cells fighting over threads; rounding dust below zero in
    a cloud stopped the first full practice pass. Wrong first guesses: ALL-HOP expected at a few seconds
    (15), TRIO at about 20 minutes (twice that), the once-a-second wave pass expected to show something.
  - Limits: the authors' model re-written and simplified, nothing new to science; one cell an arrangement
    (two for TRIO); ALL-HOP overlaps the others for 14 seconds, so "the shortcut agrees with hopping
    everything" rests on the three checks above, not on whole lives side by side; only the paper's text
    compared; the shortcut is right for this model, where a protein's place matters only for meeting
    SecY, and would not be for one with crowding or enzymes that must meet. The wave computer and the
    quantum machine are programs on the same processor and were the slower way here; nothing ran on light
    or on a real quantum computer. Past minute 20 the rules run on without DNA copying: not a cell.
  - How to say it: in ten minutes the three machines together lived the 3D cell to minute 38 of its
    105-minute life, passing the 20 minutes the scientists published in 5 minutes; hopping every molecule
    the scientists' way got 14 seconds. The gain is a shortcut on the ordinary computer (do not follow
    molecules whose place changes nothing), which the wave computer checked and the quantum machine
    re-checked at a cost of 14% of the time; they did not make it faster. It matched three of the paper's
    four 3D averages; messages die about a quarter too fast, probably for want of polysomes. Never say
    the 3D cell was simulated faster than the scientists' GPU as a like-for-like race, and never that the
    wave or quantum machine sped it up.
- Experiment 60, the wave computer finds ribosomes in the frozen picture of the smallest living cell
  (2026-12-29; `research/quantum/ribo_find.py`, `ribo_find_run.py`, declared in e74ede6, output
  `out/ribo_find_run.out`, practice `out/ribo_find_practice.out`). The person: "try the wave computer on
  finding ribosomes in the frozen picture" (the one untested job in the plan for the cell). Real data: the
  two public cryo-electron tomograms of JCVI-syn3A (Electron Microscopy Data Bank EMD-23661, the small
  cell, and EMD-23660, the large cell; Gilbert and others, Frontiers in Molecular Biosciences 2021;
  960 x 928 voxels of 17.06 A, 91 and 111 deep, 8 bits) and the ribosome structure the scientists used as
  their model (Protein Data Bank 5MDZ), all downloaded to the scratchpad, not in git. The method is
  template matching: a pass of the wave computer (lens, mask, lens) scores the model at every position at
  once; one pass for each way of turning the model (2,628 turns at 20 degrees); two more passes give the
  picture's own mean and spread so a score is a correlation; the finds are the best positions 19 nm apart.
  The truth, three kinds: the scientists' own 503 positions for the small cell (the list that went into
  the whole-cell model of experiments 58 and 59; it is the cell's cloud made into a ball by a linear map
  they did not publish and rounded to 8 nm boxes, so a line-up finds the map, with decoy clouds, a held-out
  half and sideways moves as guards), their counts (547 and 849), and copies planted at known places.
  Run once, 12 of 14 marks:
  - It works: the finds sit on the dark blobs in the cell. Of the scientists' 503 ribosomes, 174 (35%) are
    among our best 550 finds and 261 (52%) among our best 1,000, within 12 nm; a blind list pairs 48 and 78.
    Their list fits the small cell's picture (165 pairs against 83 and 86 for decoys) and not the large
    cell's (65 against 61 and 68); held out, 81 of 252 against 84 of 251 fitted. Near the two faces of the
    ice about four fifths of theirs are paired, in the middle layers a third; why is not known.
  - Counts: at the score that leaves their 547 in the small cell the large cell has 730 against their 849.
  - Planted copies at the real ones' strength: 97 of 100 found in ice, 91 of 100 inside the crowded cell;
    at half strength 49, at a quarter 9.
  - The ribosome's SHAPE adds almost nothing at this picture quality: a plain ball in ONE pass finds as
    many planted copies (98, 55, 8) and pairs 233 of the scientists' 503 where the model with 2,628 turns
    pairs 261; the ribosome's mirror image pairs 255; one turn 239. It is spotting dark blobs of the right
    size. (The mark "ball and model within 25" failed by 3: fine turns add 28 of 503.)
  - The other failed mark: 76% of the finds ranked 251 to 750 are inside the ellipse of the best 250 (bar
    80%; the ellipse covers 57% of the searched area).
  - A built correlator: a mask of 8, 6, 4 or even 2 bits loses at most 4 of 99; a phase-only mask finds 20;
    detector noise of 5% is harmless, 20% loses everything. The picture itself is 8 bits.
  - Speed: a pass is 1,436 times faster than one position at a time as measured (141 times by count of
    multiplications); 35.9 billion placements in 794 s. The virtual machine adds no speed of its own.
  Measured afterwards, not declared (scratch, on the 30-degree list): the weak middle is not the map's
  doing as far as could be checked: a separate map for each layer pairs 262 against 254 with the one map,
  and drawing a layer in or out sideways does not help; 58 of their 503 land outside the ellipse of our
  best finds, 39 of them in the two middle layers. So in the middle of the ice the two lists really
  differ, or their map bends there in a way not found.
  Limits: nothing ran on light; a built correlator works on flat pictures and a block of 27 million voxels
  would have to be tiled, untested; each turn needs a mask made by a computer; the scientists' list is
  itself a template match with a high cut (their second way found 718), rounded to boxes, one cell; a
  pair is "within 12 nm", not "the same ribosome"; planted copies have the model's own shape (the easy
  case); the practice pass had already used their whole list, so the run was not blind to it (new in the
  run: finer turns, fresh copies, fresh decoys). Slips and wrong first guesses are in the runner's
  docstring (the cell's outline from roughness failed; three line-ups failed before one locked, and for a
  while the list was taken as not matchable).
  How to say it: the wave computer's sliding step finds ribosome-sized blobs in the real frozen picture,
  and about half of the scientists' own ribosomes are among its best 1,000 finds, about three times
  what a blind list pairs. Say with it that a plain ball does nearly as well, so
  this is finding blobs, not recognising ribosomes, and that the scientists' list and ours agree only in
  part. Never say it found the ribosomes "as the scientists did", never give a count of ribosomes as
  ours, and never say it ran on light or that the wave computer made it fast.
- Experiment 61, a human cancer cell (HeLa) as a balance sheet (2026-12-29; `research/quantum/hela_fba.py`,
  `hela_fba_run.py`, declared in ef5c59f, output `out/hela_fba_run.out`, practice `out/hela_fba_practice.out`).
  The person: "ok, try on HeLa cell line", after the layered plan for simulating a cell. Only the first layer is
  possible for a human cell: the balance sheet, the question experiment 57 asked of the minimal cell. There is no
  published whole-cell model of any human cell, so the layers above (time, three dimensions) were not attempted.
  All data public, none in git: the chemistry is Recon3D (BiGG Models; 10,600 reactions, 5,835 substances, 2,247
  genes); the food is a defined cell-culture medium written as 48 substances; what HeLa switches on is the HeLa
  column of Expression Atlas E-MTAB-2770; the truth is three genome-wide CRISPR growth screens of HeLa in BioGRID
  ORCS 1.1.17 (screens 17, 1787, 1788; a gene is needed when two of the three say so), with a fourth (1749) held
  out. Method: flux balance analysis, one gene deleted at a time, genes RANKED by how much growth is lost.
  Run once, 8 of 8 marks:
  - The model behaves: it grows only with oxygen and cannot do without any of the 9 amino acids a human cannot
    make; the expression column reads like HeLa.
  - The ceiling first: the three real screens agree with each other only 56%, 61% and 86% (4.7 to 6.7 times the
    9% base rate). No model can beat that here.
  - At the top of its list the model is at that ceiling: of its top 25 genes by growth lost, 12 are genes HeLa
    needs (48%, 5.4 times the base rate); top 50 24 (48%, 5.4 times); top 100 31 (3.5 times). Shuffling the
    cells' answers 500 times never came close (best of 500 at top 25 was 8 against 12).
  - The 14 it names outright: SPTLC1, DHFR, DHODH, KDSR, GPD1, LCAT, LIPA, CRLS1, SPTLC3, TYMS, UMPS, CAD, PGS1,
    SPTLC2; 6 of the 14 are backed by the cells. DHFR, TYMS, UMPS, CAD and DHODH are the targets of methotrexate,
    fluorouracil and the like, which is the chemistry working, not a find.
  - The big failure: the model has an opinion about only 74 of 2,063 genes. Deleting any of the other 1,989
    changes nothing at all, and 156 of the 185 genes HeLa needs (84%) are among them.
  - Ranking genes by how much HeLa reads them, with no chemistry at all, held 5 of its top 25 (2.2 times) but
    beat the model from top 100 down (3.9 against 3.5 times). Ranking by how many reactions a gene serves was
    useless (0 of 25).
  - Tailoring to HeLa (switching off the 527 genes with no reading at all) was a wash: 6.7 times at top 25,
    3.2 at top 100. Any stricter cut kills the model outright; real methods add a gap-filling step, not built.
  - Agreement gene by gene is 91%, and saying "no gene is needed" also scores 91%: do not quote accuracy here.
  Limits: a balance sheet has no time, place, amounts or regulation; Recon3D is generic human metabolism, not a
  HeLa model (HeLa's extra chromosomes and copy-number changes are absent); metabolism is 2,247 of HeLa's roughly
  20,000 genes; CRISPR screens are noisy and disagree; the expression file was downloaded in pieces and 4,750 of
  62,864 lines were repeats, dropped keeping the first of each gene; the wave computer and quantum machine were
  not used at all (a balance sheet is a linear program, a third of a second a solve); flux balance analysis and
  single-gene deletion are textbook. HeLa cells come from a tumour taken from Henrietta Lacks in 1951 without her
  knowledge or consent; everything used is public, aggregate and about the cell line's chemistry.
  How to say it: yes, a human cancer cell can be done at the balance-sheet level, and the top of its list is as
  good as two real CRISPR screens are with each other. But it has nothing to say about 96% of the genes, and it
  misses 84% of the ones HeLa really needs, so it is a shortlist of suspects and not a map of what the cell
  needs. Never quote the 91% agreement (saying "nothing is needed" scores the same), never present the drug
  targets in its list as a discovery, and never say the wave or quantum machine helped: they were not used.
- Experiment 62, one HeLa cell dying, step by step (2026-12-30; `research/quantum/cell_steps.py`,
  `cell_steps_run.py`, declared in 8994049, output `out/cell_steps_run.out`, practice
  `out/cell_steps_practice.out`). The person, after the balance sheet: "ok, so we are going from problem or
  initial event to final state, but we need to do it step by step, like nature does, like a cell does." A
  balance sheet has no time; this follows the way from the first event. The system: a death signal (the ligand
  CD95L, 500 ng/ml) reaches a HeLa cell; receptors switch on, the adaptor FADD joins them into platforms,
  caspase-8 lands there and is cut twice (to p43, which stays on the platform, then to p18, which floats free
  and soon dies), and the caspase cuts Bid, whose cut form carries the message to the mitochondria. The model is
  the authors' own: Kallenberger and others, Science Signaling 2014 (doi 10.1126/scisignal.2004738), fitted to
  films of single cells; 18 substances, 19 steps, 15 rate constants; public and curated at BioModels
  (BIOMD0000000525 for HeLa made to carry extra receptor, 526 for ordinary HeLa). Our own reader, our own
  stepper, and Gillespie's method for molecule by molecule; the curators' exported equations read as text as a
  second transcription; nobody's program run; the files stay outside git. Run once, 11 of 11 marks, 455 s:
  - Read right and run right: no entry of "who changes in which step" differs from the curators' export (47
    entries); 60 minutes after the signal our four values are within 0.4% of the curators' picture (3974.7 for
    about 3980, 174.4 for about 175, 46.8 for about 47, 8.43 for about 8.4); our stepper is within 4 parts in
    100 million of a unit of a standard solver.
  - The path, in order: the adaptor half joined at 15.7 min; uncut caspase-8 on the platforms at its most at
    28.6; first marker protein half cut at 46.2; half the Bid cut at 63.7; second marker at 91.6; p43 at its
    most at 104.4; p18 at 107.1. p43 did 85% of the Bid cutting (the paper says "most").
  - Molecule by molecule at a real cell's size (1,935 molecules a unit, from the paper's 3 x 10^5 caspase-8
    molecules; about 13 million molecules in the pathway): 13.6 million reaction events a cell, 135 s a cell.
    The mean of 8 cells was within 0.4% of the smooth run at 60 minutes; they cut half their Bid at 63.51 to
    63.86 min for the smooth run's 63.73.
  - Chance alone is tiny: the moment varied by 6.6% at 1 molecule a unit, 2.1% at 10, 0.65% at 100 (the
    square-root law: power -0.51) and 0.18% at real size, about 7 seconds on 64 minutes.
  - What cells start with is what makes them differ: six starting amounts each drawn with a 25% spread gave a
    16% spread in the moment with extra receptor (a tenth of cells before 53 min, a tenth after 79) and 26% for
    ordinary HeLa (144 and 274 min around 192): 87 times chance alone, and ordinary HeLa more varied, as the
    paper found.
  - Dose: ordinary HeLa took 418, 307, 222, 192, 188, 241, 365 and 665 min from 50 ng/ml to 10 micrograms/ml:
    quickest at 1,000 and slower above, the paper's "inverse bell". With extra receptor 119 down to 55 and 57.
  - The signal washed away: after 1 minute half the Bid is still cut, 20 hours on; after 10 minutes at 94 min;
    after 40, on time. A model's answer; nothing here to check it against.
  - Cost: half a second for a cell's ten hours the smooth way. The ordinary computer did all of it.
  Limits: it is the authors' model carried faithfully by our code. The first three marks test our code; the
  path, the dose curve and "ordinary HeLa varies more" are things the model was built and fitted to show, so
  they test that nothing was lost in carrying it, not that the model is right about cells; the chance and
  starting-amount readings are facts about the model at a cell's size, not measurements of cells. It stops at
  Bid: the mitochondria, the later caspases and death itself are not in it, and "half the Bid cut" is our
  yardstick (the paper draws a level of cut Bid for each cell). The 25% spread is ours; the paper's measured
  spreads are in its supplement, not read. The cell's size rests on one figure; chance is on the 19 steps only
  (the receptor's switching-on is a formula); molecules have no place. 19 steps and 15 constants exist because
  one laboratory filmed single cells for this one pathway; nothing like it exists for a whole human cell, and
  experiment 61's 10,600 reactions have no rate constants at all. The wave computer and the quantum machine
  were not used. Kinetic models, Runge-Kutta and Gillespie's method are textbook. HeLa cells come from a tumour
  taken from Henrietta Lacks in 1951 without her knowledge or consent; everything used is public and about the
  cell line's chemistry.
  A first guess practice showed wrong: that chance among molecules is why like cells die at different times.
  Slips mended in practice: minutes were first taken for seconds; half-moments first read off readings 50
  minutes apart; "every rate law is one product" was wrong for six of the 19.
  How to say it: yes, a human cell can be followed step by step, like a film and not a balance sheet, wherever
  somebody has measured the steps. Here that is one pathway of 19 steps, and our run of it matches the
  scientists' own curves to within half a percent, in half a second. Run molecule by molecule it gives the same
  answer, and chance moves the moment by seconds while what a cell starts with moves it by tens of minutes. What
  stands between this and a whole cell is not computing: it is that the rates have been measured for a handful
  of pathways only. Never present the path, the dose curve or the wash-out as a discovery or as checked against
  cells, never say the model shows a cell dying (it stops at Bid), and never say the wave or quantum machine
  helped: they were not used.
- Experiment 63, the film continued until the cell dies (2026-12-30; `research/quantum/cell_death.py`,
  `cell_death_run.py`; the join committed in 0ad2808 before its first run, readings declared in 25596ae; output
  `out/cell_death_run.out`, practice `out/cell_death_practice1.out` and `out/cell_death_practice.out`). The
  person: "ok, continue the film until the cell actually dies, and how about new discoveries". No one published
  model runs from this signal to the end in HeLa, so two were joined: experiment 62's receptor end (Kallenberger
  2014) and the mitochondria and after from Albeck and others, PLoS Biology 2008 (doi
  10.1371/journal.pbio.0060299; BioModels BIOMD0000000220; fitted to HeLa given another death signal, TRAIL):
  cut Bid wakes Bax, Bax opens pores in the mitochondria unless Bcl-2 holds it, cytochrome c and Smac pour out,
  caspase-3 is set free unless XIAP holds it, and caspase-3 cuts PARP and the rest of the cell. THE JOIN IS OURS:
  one shared substance (cut Bid); the second model's own receptor end left out by a rule on names (15 substances,
  12 of 42 steps, among them its direct cutting of caspase-3 by caspase-8); 60 substances and 70 one-way steps.
  The two papers disagree 11-fold on how much Bid a HeLa cell holds, so the exchange rate is a choice: BY SHARE
  (declared: the same share of the cell's Bid cut in both) and BY COUNT beside it (the first paper's molecule
  count). "Dies" is half the PARP cut. Run once, seed 63, 12 of 15 marks, 959 s:
  - Our reading of the second model is right (no entry differs from the curators' export; four values within
    2.5% of their picture), and what the join leaves out costs that model 4% on its own time of death.
  - The film (extra receptor, 500 ng/ml, by share): adaptor half joined 15.7 min; first marker half cut 46.2; a
    tenth of the Bax on the mitochondria 52.1; half the Bid cut 63.7; THE MITOCHONDRIA OPEN (half the cytochrome
    c out) 64.4, emptying in 5.8 min; a tenth of the PARP cut 76.9; DEMOLITION (half the PARP cut) 91.5; nine
    tenths 113.0. By count: 37.5 and 64.1 min.
  - The snap survives: over 8 doses and both kinds of cell the delay runs 83 to 468 min while the switch time
    stays 34.3 to 36.8 min. But FAILED against cells: the measured switch times are 19 to 27 min (the second
    model alone gives 30.2).
  - With 12 times the Bcl-2 there is no demolition within a day, but a leak: 30.5% of the PARP cut by then.
  - Against measured times of death (the first paper: 40 to 120 min with extra receptor, 1 hour to more than 12
    in ordinary HeLa; used to fit neither model as used here), 400 cells a kind with a 25% spread in every
    starting amount: the middle cell with extra receptor dies at 95 min (HOLDS), but only 84% die inside the
    window (bar 90%: FAILED; one in twenty after 159 min, 10 of 400 never within a day). Ordinary HeLa: the
    middle cell at 207 min, all later than an hour (HOLDS). By count: 66 min and 92% inside; ordinary 137 min.
  - Against a second measurement, found after the first joined run and so not blind (Hellwig and others, J Biol
    Chem 2008, doi 10.1074/jbc.M802889200: in HeLa given TRAIL the mitochondria open when 10% of a probe
    carrying Bid's cut site is cut): the declared join opens them with 51% of the Bid cut (extra receptor) and
    34% (ordinary): FAILED. By count 9% and 5%. The second model alone, as published, 28%.
  - Molecule by molecule through the point of no return (19 to 25 million events a cell): the time of death
    within 0.1% of the smooth run in the mean, identical cells 0.43% apart (24 seconds); by count 0.79%.
  - What a cell's time of death goes with: in ordinary HeLa the receptor (-0.56), as the first paper found; with
    extra receptor XIAP (+0.49 by share, +0.57 by count), ahead of anything at the receptor end (-0.37, -0.31).
  - Predictions (what the joined model says; nothing tests them here, and the literature was not searched for
    whether a laboratory already has): P1 with extra receptor, XIAP tells a cell's time of death at least as
    well as anything at the receptor end; P2 the share of Bid cut when the mitochondria open is 51% by share and
    9% by count, so one blot would say which count the mitochondria answer to; P3 a one-minute pulse of signal
    still ends in demolition (at 346 min by share, 155 by count).
  Discoveries: none. The nearest thing is a lead about the two models, not about cells: joined by the first
  paper's count of molecules the film fits both measurements better (92% in the window, 9% and 5% for the
  measured tenth) than joined by share, which says the second model's assumed 40,000 Bid a cell may be about
  ten times too low. It was seen after the declared choice had failed, on one rough comparison (a probe is not
  Bid; another signal; cycloheximide), and is not a finding.
  Limits: the join is ours and unpublished; the two halves were fitted to different signals, the second with
  cycloheximide; no step of the second half answers back to the first; "dies" is PARP cutting, while the
  measured times are of blebbing, and the physical falling apart is in nobody's model; the 25% spread drawn
  independently is ours, and the slow tail comes from XIAP outnumbering Smac, which the second model starts
  exactly equal; P3 rests on platforms that outlast the ligand and on a model with no protein turnover; the
  first paper's supplement was not read (the archive's service answered with an error). The wave computer and
  the quantum machine were not used; nothing here is new to science. Slips mended and bars restated after the
  first practice pass are listed in the runner (60 substances counted as 61; the switch-time bar; the Bcl-2
  bar; the adaptor's place).
  How to say it: the film now runs from the signal to the cell's demolition, about an hour and a half, by
  joining two published models at one protein, and its middle cell dies inside the window the scientists
  measured. It also failed three checks: the final snap is slower than in real cells, too many cells die late,
  and the way of joining that was declared opens the mitochondria far too late in terms of cut Bid. No
  discovery was made; a discovery needs a laboratory. What there is: a lead that one model's protein count is
  about ten times off, and three predictions a laboratory could test. Never say "discovered", never present
  by count as the declared join or its 92% as a pass, never present P1 to P3 as findings, and never say the
  wave or quantum machine helped: they were not used.
- Experiment 64, can the machine find what the laboratory found: where the scissors cut (2026-12-31;
  `research/quantum/cut_sites.py` with the scores, committed eb68f81 before any protein was scored;
  `cut_sites_run.py`, readings declared in ec7fab2; output `out/cut_sites_run.out`, practice
  `out/cut_sites_practice1.out` and `out/cut_sites_practice.out`). The person: "now try giving it the inital
  position and genome data, and 3d protein structures or non protein structures, lets see if this loop can find
  the info researchers used lab to do". The films run on bench facts of three kinds: who binds whom (tried in
  experiment 55: no), where an enzyme cuts, and how fast and how much (not readable from a sequence or a shape
  here at all). This is a blind test of the second. The death pathway's scissors, the caspases, cut a protein
  after one aspartate out of the dozens it has. The machine gets each protein's sequence and its predicted 3D
  shape (AlphaFold Protein Structure Database, version 6; 485 shapes pulled to the scratchpad), ranks every
  aspartate, and is marked against the MEROPS database's table of substrate cleavages (human caspases on human
  proteins, marked physiological: 498 proteins, 868 sites; 477 proteins and 808 sites kept). The middle protein
  has 28 aspartates and a blind pick is right about once in 25. One protein in four (by a rule on its name) was
  practice; run once on the other 353, seed 64, 18 seconds, 7 of 12 marks:
  - From the shape alone (floppy and exposed, nothing from the bench but "after an aspartate"): the first pick
    was the laboratory's site in 39 of 353 proteins (11.0%; blind 7.2%; the bar was twice blind: FAILED), in the
    first three in 113 (32.0%; blind 20.1%: HOLDS), standing 0.622 where 0.5 is the middle (HOLDS).
  - A check that passed: the shape tells something only where the protein kept its shape. Sites found on folded
    proteins stand at 0.706 (first pick right 13.2% against 7.0% blind, just under the bar of twice: FAILED;
    first three 39.7% against 19.4%); sites found only in the one large screen that unfolds proteins in a gel
    before cutting them (Vidmar and others, EMBO J 2017, doi 10.15252/embj.201796750) stand at 0.513, which is
    chance. That split was made after the first practice pass.
  - With the scissors' taste, which is the bench's knowledge: the textbook rule from test tubes, first pick
    right 37.4%; a letter table learned from the practice quarter of the answer sheet, 43.6% (first three
    69.4%, first five 81.0%); on folded proteins 52.5%, 76.5% and 87.7%.
  - The shape added nothing to the taste: mixed in equal parts it made it worse (the site moved down in 156
    proteins, up in 95), and with fitted weights it was level (up 95, down 85, p 0.25; 44.5% against 43.6%).
    Both readings FAILED; the first guess was that it would help.
  - Bench work: trying a protein's aspartates in the machine's order until a true site is met would take 30%
    fewer tests than blind with the shape alone and 74% fewer with the learned taste (3.6 a protein against
    14.0). The best score's first pick is still wrong for 56% of proteins.
  - The films' own cuts, by the shape alone: Bid's (after residue 60) third of 14, PARP's (214) third of 62,
    caspase-3's (175) fourth of 20, XIAP's (242) third of 26; with the textbook rule first, first, first and
    second. Six of these places were seen in the first practice pass by a slip, and the sites are textbook.
  - The wave computer's correlation, as a check, gives a rougher count on 2 A cells (rank agreement 0.937, bar
    0.95: FAILED) that changes nothing (standing 0.625 against 0.622), and is slower than counting directly
    (10.8 s against 0.4 s): not needed for this job.
  Limits: the answer sheet is incomplete, so a wrong pick may be a site nobody has looked for; every protein
  here is already known to be cut (whether a protein is cut at all was not asked); "after an aspartate", the
  taste and AlphaFold's shapes all come from the bench in the end, and the machine did not work out the
  scissors' taste from the scissors' own shape (the energy arithmetic that failed in experiment 55; and the
  answer is known to whoever writes the test); low confidence in a predicted shape stands in for floppiness;
  alpha-carbons only, each protein alone; 13 proteins too long for one model left out; one kind of fact, and
  no rate, amount or order of events. That caspase sites favour exposed loops is known (Mahrus and others, Cell
  2008, doi 10.1016/j.cell.2008.08.012; Timmer and others 2009, doi 10.1038/nsmb.1668) and published
  predictors exist: nothing here is new to science. The quantum machine has no part.
  How to say it: asked to find where the cell's scissors cut, from the gene and the shape alone the machine
  does a little better than guessing (its first pick is right 11% of the time against 7% blind; the answer is
  in its first three a third of the time against a fifth). Told the scissors' taste, which the laboratory
  found, it puts the true site first for about half the proteins and in its first five for four in five. So
  it narrows where the bench should look, by about three quarters; it does not replace the bench, and it says
  nothing about how fast or how much. Never say the machine found what the laboratory found, never give the
  44% or 54% without saying the taste came from the laboratory, and never present the shape alone as enough.
- The network as a trader (2026-12-14): see "The fifth run" under the $100 challenge. $425.25 from $500 in
  November; no better than a straight line or boosted trees.
- The network with wider information and its patterns (2026-12-14): see "The sixth run" there. $444.53 from $500;
  more information did not help; the pairs it "uses together" did not come back in the other half of the data.
- A trading routine written for a quantum computer (2026-12-14): see "The seventh run" there. It picks 5 of
  fifty by a Grover-mixer search, simulated exactly; $446.34 from $500; the search works, is not needed at this
  size, and a score with no direction in it finds mixes with no direction in them. About 53,000 two-qubit gates
  on a real layout against the 5,000 IBM states.
- The same routine on a group that depends on each other (2026-12-15): see "The eighth run" there. Walmart and
  the companies that sell to it, picked by a rule from annual reports; $512.65 from $500 against $512.88 for
  simply holding the group; a customer link did not tie or lead prices.
- Short trades, two or three sessions, about two a week (2026-12-15): see "The ninth run" there. 940 small and
  mid caps, seven ways to name the best stock, 28 candidates, declared twice (the pacing repaired): every one
  ended a study month under $500 and none beat a blind draw; the answer was cash, $500.00; shown, not held,
  $478.31 and $464.68.
- The short trades handed to the quantum routine (2026-12-15): see "The tenth run" there. It searched 1,594,323
  patterns for the best past profit; the search works, the find is the bounce after a fall at about the size of
  its costs; $546.42 from $500 in November on one late trade, the routine's other seeds mostly under $500.
- The pattern search with facts and signs from the literature (2026-12-15): see "The eleventh run" there.
  Thirteen effects (overreaction, momentum, the old high, the disposition effect, lottery stocks, attention, the
  drift after results, profit, dilution, value, industry, short interest, insiders), three arms (any pattern,
  only the literature's side, a plain count); not better than the chart facts by the bar fixed beforehand;
  $489.15 from $500 in November.
- Say it as it is: a small matrix-product-state and stabilizer simulator of the kind physicists already have
  (Stim, ITensor, quimb, Qiskit). It saves memory, not steps. It does not do what a quantum computer does on
  heavily tangled circuits with many hard gates. Nothing here was tested on prices.
- Not built: noise on the checks themselves and on gates; noise together with hard gates; faster single readings.

## The company file (2026-11-26; `docs/FILE.md`)

- `python -m brain file TICKER` (`brain/file.py`, about 20 s a company): eight sections on one page: what it is;
  its accounts and what the price pays (P/E on the fiscal year and on the last four quarters, price to sales);
  what it promised and delivered; what it needs and what is on file (the mosaic); who it moves with; its dates;
  how far it can move (W1, S1, M1; the run into a report only within 14 days of it); what is not in the file yet.
- It adds no claim of its own: each line is an existing card with its recorded verdict. Start here when the
  person asks about a company.
- Not in it yet (the person's "every fabric"): suppliers by name and unnamed customers, projects and what they
  need, guidance as growth or EPS, earnings calls, any tested direction.
- Seen while building, not fixed: the brief shows NVDA's capex from fiscal 2012 (the company changed the tag;
  the file reads both tags and drops an item older than the fiscal year).

## Customers: who it sells to (2026-11-26; `docs/CUSTOMERS.md`)

- The person asked "who it trades with". `brain/customers.py` reads each company's latest 10-K by fixed rules:
  a named customer and its share, the largest unnamed share and the count of 10%+ customers, the top five or
  ten, the U.S. government's share, or the report's own "no customer brings a tenth". One `customers.major`
  fact a report (reader 4), the sentences quoted; candidate passages cached in `var/customers/chunks/` so
  `customers read --cached [--again]` replays a new reader without SEC. `customers build` makes the library
  with the reverse index (who names a company). The company file's section 5 carries the card.
- Research universe, latest reports (741 read in about 10 minutes, 0 failed): 62 name a known customer (104
  links, 77 with a share, 96 to a listed company); 149 state a largest share (median 19%); 191 a count; 93 say
  none; 434 nothing read. Walmart is named by 15 companies, AT&T 6, Apple 5.
- Precision was bought by reading: reader 1 (any known name in a customer sentence) was wrong for about one
  company in five (NASDAQ, rating agencies, brands a dealer sells, vendors, own segments). Reader 4 takes a name
  only where a customer stands; all 104 links were read against their sentences. It misses more than it invents.
- Every year's 10-K since 2010 was read on 2026-11-26 (12,169 reports, 0 failed; reader 5 after a sample of 45
  pairs showed a subsidiary's share, a growth figure and a spun-off parent read as customers): 2,271
  point-in-time links of 179 suppliers to 147 listed customers (`customers build --all-years`,
  `customers.links`).
- On TRAIN (customers' reports 2011-2023, `research/customers/explore_train.log`): the same session +0.220 for
  linked suppliers against +0.075 for industry peers; the next five sessions +0.040 (+0.099 on 2011-2018, +0.010
  on 2019-2023); the supplier's own later report -0.028 (not declared).
- Declared and run once on 2026-11-26 (`brain/research/customertest.py`): **C1a FAIL** (the day: the link added
  +0.062, linked +0.109 against peers +0.047, 7 of 11 seasons, p 0.10, q 0.30) and **C1b FAIL** (the next five
  sessions -0.093, 2 of 11 seasons positive, p 0.98). The read-through on the day shrank from the old years;
  after the day there is nothing to follow. The reversal in C1b was not declared: not a finding. The card and
  the desk's `[c:TICKER]` line quote both verdicts. Small, micro and newer-listing universes are not read.
- DO NOT run `brain ingest` or `sec.filings_for(all_pages=True)` over a universe: the older pages of the large
  banks' filing lists hold over a hundred thousand note prospectuses (JPM 133,000 424B2), the bank's journal
  for them grows to 75 MB, and `mosaic read` (READ_FROM 2008) would then try to fetch every one. Done by mistake
  on 2026-11-26 for 175 companies and undone the same hour (820,818 just-added filing facts removed from the
  local journals, originals copied first; the 3,598 older annual reports kept). `customers.older_reports` takes
  the annual reports only. Guarded since: `sec.filings_for` keeps the latest page only for a filer with more
  than 20,000 older filings (`MAX_OLDER`), so `brain ingest JPM` is safe.

## Open questions and offers (no answer yet)

- Asked 2026-11-25: (1) OK to withdraw R2a-R2c and re-declare them as new ids? Their pin on `brain/research/run.py`
  broke when the earnings kind was added, so they would be refused at judgment; the restart loses 3 recorded
  sessions. (2) Which companies does the person care about most (a short list for deep files)? (3) Can they get a
  data key for analyst forecasts and option prices?
  Said again 2026-11-27: the attached Alpha Vantage connector works for analysts' estimates but its key is a
  free one (25 requests a day); a paid plan on that same connector, or a key saved in the environment's
  settings (never pasted into the chat), would let the trial become a test on every company.

- Asked 2026-11-14: add `mosaic read` and `mosaic radar --record` to the after-close check? (Without it the
  mosaic's prospectuses and accounts go stale.)
- Found 2026-11-14: the check measures bitcoin and S&P futures from Thursday when Yahoo's day bar is missing or
  still open, so "bitcoin -6%" was really about -2%; and it reads zero-volume after-hours prints (SAR +6.5% was
  one such print). Fix offered, not made.
- Offered earlier, not taken up: a test of whether a stock's news reaches its partners the next day (knock-on);
  an industry lead-lag test; the earnings radar in the 8:07 check; S3 recalibrated going forward; the trader
  replayed on 2022; a better headline picker.

## The market thread (last desk note: `research/desk/2026-12-08/2026-12-09T0424Z.json`, after Tuesday's close)

- Tue 2026-12-08: S&P 500 +0.4%, Nasdaq 100 +0.9%, Russell 2000 -0.3% at the close (my readings). The day's split
  held: security and networking up a second leg after SailPoint's in-line report (A10 +9.7%, Fortinet +9.6%, Cisco
  +5.8%, IBM +6.8%), chip makers lower; cable up after AT&T's chief executive said its fibre additions slowed
  (Charter +11.5%, Comcast +8.5%); Thor -7.2%, Toll -5.5% and the builders down on weak buyers (their own releases).
  Cogent -31.9% (FDA wants a risk programme; press, no 8-K), Annexon -30.6% with no cause found. After the close:
  Samsung and Modexus announced a signed deal at $267.35 a share in cash, about $14.5bn (their release as carried on
  Yahoo; no 8-K yet, so detective case bcc85b1e stands press only; Modexus +23.4% after hours, 5.9% under the offer;
  close expected mid-2027; needs two-thirds of shares, HSR, CFIUS). Petco -17.3% (cut its year; 'industry headwinds
  impacted us in October'), Lululemon -7.2% (Americas comparable sales -19%; leaves footwear), against Synopsys
  +6.5% (backlog about $14bn), Navan +13.7% (revenue +40%, year raised), AeroVironment +17.1% (bookings $1.2bn):
  my inference, households' sellers cut while business and government budgets' sellers raised. Nurix +11.9%
  (Sanofi gave back STAT6; 8-K), Ormat -6.1% ($500m share sale; filings). One desk call recorded: MBX moves 15%+
  either way from its after-hours price by Thursday Dec 10's close, chance 0.55 (Phase 1 obesity results Wed 8 am
  ET). Scan score at 16 judged scans: 65.7% and 90.4%. Desk calls 4 of 4 right, 1 open, Brier 0.312, says nothing
  yet. Explorer Version 43. Open: Nvidia's 10-Q (due Wed Dec 9), the Fed on Wed, inflation Thu, Broadcom and Adobe
  after Wednesday's close. (Dec 7's and the midday notes are in `research/desk/2026-12-07/`.)

- Fri 2026-12-04: S&P 500 -1.5%, Nasdaq 100 -2.6%, Russell 2000 -0.3% at the close (midday they were -1.0% and
  -2.0%). The AI group fell on the evening-before OpenAI report and press accounts of a Nvidia filing delay: Nvidia
  -7.8%, CoreWeave -12.2%, Oracle -9.4%, TeraWulf -14.5%. Software reports held: SentinelOne +20.0%, Docusign
  +15.1%; PagerDuty faded to +5.8%. Freedom Holding -25.4% (SEC fraud charges, first-hand), Icahn Enterprises
  -18.5% (refinancing, partly first-hand), AtriCure +23.9% (Edwards halting a rival device, press only), Whirlpool
  -10.0% (unexplained in session; after the close moved from the MidCap 400 to the SmallCap 600). After the close:
  Nvidia's own late-filing notice (21:45Z) said material weaknesses in internal control, past controls conclusions
  no longer to be relied on, a re-check of certain Taiwan shipments; no misstatement of past statements; 10-Q
  within the extension (by Wed Dec 9). Nvidia -3.6% more after hours. Bitcoin fell about 10% in half an hour from
  22:30Z, below $50,000; Strategy -5.2%, Coinbase -3.1% after hours. Modexus (formerly Modine) +63.8% on a press
  report that Samsung is in advanced talks to buy it for about $15bn (press only; about +95% on its value).
  Garrett Motion joins the S&P SmallCap 600 on Dec 21. After hours the check flagged a market-wide move. Scan score
  at 14 judged scans: 65.2% and 90.1%. Desk calls 4 of 4 right, Brier 0.312, says nothing yet.

- Thu 2026-12-03: SPY +0.0%, QQQ +0.9%, IWM -0.1% at the close. The encryption warning held all day: security
  stocks +10% to +18% (Palo Alto, CrowdStrike, Zscaler, F5), quantum and Lattice up, Strategy -15.5%, Coinbase
  -9.9%, bitcoin about -9% in the session. Thinner guidance was punished: C3.ai -34.5%, Build-A-Bear -33.7%,
  Victoria's Secret -28.3%, Blue Bird -24.2%, Hormel -11.6%; DexCom -15.9% (Medicare draft, press only); Biogen
  +18.7% (press only); SAIC +12.8%. After hours: Veeva -8.6% and UiPath -12.5% on low guides, PagerDuty +12.0%
  and SentinelOne +13.8% on raises. Later that evening S&P futures -1.0% and Nasdaq futures about -2.0% on a
  newspaper report that OpenAI's sales are short of its own target (press only). Scan score at 13 judged scans:
  64.7% and 89.8%. Desk calls 4 of 4 right, Brier 0.312, says nothing yet. The older lines below are Nov 19-20.

- Thu 2026-11-19: Anthropic (ANT) priced $83, opened $111.50, closed $97.17 (+17%); -4.7% after hours. The market
  reversed from +1.3% before the open to S&P 500 -2.02% (7,175.83, sixth loss in a row, longest since April 2024),
  Nasdaq -2.25%, Dow -2.19% (below 50,000); all 11 sectors down; VIX near 29. AMD -7.7% on a Hunterbrook report.
  Health insurers down a third day (UNH $330.48, -19.8% since Monday's $412.02); earlier notes miscounted the days
  (said third/fourth), corrected in the Thursday close note. Security software up against the market (Palo Alto
  beat and raised). After hours: Intuit -9.8% (lower outlook; Mailchimp sold for $3.68bn vs $12bn), Ross -5.2%,
  Gap +3.6%.
- Data gap (resolved): Yahoo posted Thursday's daily bar with an empty close for about 880 stocks; the closes
  appeared by 06:30Z Nov 20 and the scan of 2026-11-19 was re-run in full (2,451 stocks, 86 left out; 7fd7bcd).
  If it happens again: poll, then `scan run --refresh --record` before the next open, commit, refresh the explorer.
- Fri 2026-11-20: global AI-chip liquidation. Taiex -6.2% (-17.5% week, worst since 1991), KOSPI -5.2%, Nikkei
  -5.1%. US close: SPY -3.64%, QQQ -5.67%, DIA -1.98% (SPY and DIA in correction; DIA's worst week since March
  2020); seventh S&P 500 loss in a row. NVDA -14.01% to $125.53, MU/AMD -13%+, AVGO -12.2% (Google reportedly cut
  Broadcom TPU plans; unconfirmed). AI data-center hosts -15-18%. Gold -4%, bitcoin -10%, 10-year 4.91%, VIX 35.89.
  Fed Governor Cook warned against waiting on rate increases. Anthropic closed $88.91. After hours: CrowdStrike
  reported in talks to buy Zscaler (ZS +16%, CRWD -5%).
- Desk calls: the first three (NVDA, AMD, DELL size calls) were judged right at Friday's close (-22.9%, -20.4%,
  -18.9% from Nov 13), but at chances 0.50/0.42/0.40 (Brier 0.316). Open: KYMR move 15%+ either way from $124.06
  by Nov 27 (0.45), on its Phase 2b readout Monday Nov 23 at 8 a.m. ET.
- Scan score: the week of Nov 13-20 held 29.9% (2-in-3) and 62.8% (9-in-10), the worst so far; mean of 5 judged
  scans 54.2% and 83.3%.
- Check flaws known (fix offered, not made): after the close every driver line (futures, oil, gold) is measured
  from the previous day's bar; the oil line jumps when Yahoo's front WTI contract rolls (Nov 18: about 1-1.5
  points); single early pre-market prints count as moves (Nov 18: NWN, HEI, NEOG, WELL); dividends read as moves.
- Open with the person: the next research step (drug-trial line, a forward record of companies not issuing
  shares, or no new tests), and whether to fix the check's stale-baseline flaw.

## The scan explorer (built 2026-11-18 at the person's request)

- A private page: https://claude.ai/artifact/EyLgFmNo5ZyYFsKt6Hoq3H (`docs/EXPLORER.md`, `brain/explorer.py`,
  `web/explorer/index.html`). Perspective 5.6.1 grid of every scanned stock: ranges, 20% day chance, move since the
  latest check, where it sits, why it moved, desk themes as filters. Only percents, never prices. If Perspective
  cannot start in the page it shows a plain table after 20 seconds.
- Refresh: `python -m brain explorer build` (about 3 minutes the first time per scan), then publish with the
  Artifact tool with url https://claude.ai/artifact/EyLgFmNo5ZyYFsKt6Hoq3H, file_path web/explorer/index.html, files
  {"data.json": "var/explorer/data.json"} (the vendored lib/ files stay). Always pass `url`: on 2026-11-18 a publish
  without it, after a summary, made a separate broken page (https://claude.ai/artifact/8vgPd7A27CAQwfknCor3d4, no
  Perspective files; the person was told and asked whether to delete it). The tool may ask to read the published
  data.json first. Do this after every check: the person accepted "refreshed after each check".
- Found 2026-12-08 (after-close check of Dec 7): the scan's "why the range is wide" text carries a price for
  low-priced stocks ("a $2.55 stock", about 160 rows) and a dollar volume for thin ones ("thinly traded ($1.9M a
  day)", about 50 rows), and `explorer build` copies that text into data.json. Every version up to 39 was published
  with them, against the page's own rule (no price, volume or other Yahoo data). Version 40 was scrubbed by hand
  before publishing: in every string of data.json's rows, `a \$[0-9.,]+ stock` became "a low-priced stock" and
  `thinly traded \(\$[0-9.,]+[MK]? a day\)` became "thinly traded". Until `brain/explorer.py` does this itself
  (a code change: ask the person, the scheduled checks say no code changes), repeat the scrub after every
  `explorer build` and before every publish, and check that no "$" is left in the rows except inside a headline.
- The before-the-open task's prompt now includes the refresh (step 6). Updating the midday and after-close tasks'
  prompts was refused by the permission check (2026-11-18); until the person allows it, refresh the page by hand
  at the end of those checks.
