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
  (named `2026-12-23`, 21 files): `MEMORY`, `JOURNAL`, `claims`, `notes`, `talk 2026-12-23
  1of4..4of4.jsonl.gz` and `vectors 2026-12-23 1of13..13of13.npz`, all uploaded by file reference. After a reset, download the newest `talk` and every `vectors`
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
- **Options:** my size calls on NVDA, AMD, DELL matched what options already priced: no edge. Tested on real past quotes on
  2026-12-27 (O2a-O2d, `docs/OPTIONS.md`): all four FAIL. The options are the better forecast of size.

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
- Mosaic calls (`research/mosaic_calls.jsonl`): 75, the top 25 of each picture at the close of 2026-11-13. JUDGED
  (2026-12-25): 1 filing came of 75, where the stated chances add up to about 8 (share sales 1 of 25 at 16.2% on average,
  late accounts 0 of 25 at 7.3%, cuts 0 of 25 at 9.5%). Checked against the SEC's own lists: the late-accounts and cuts
  zeros are real; the share-sale count was 0 until `mosaic read ORKA WELL ACHR LCTX` read papers lost in the reset, so run
  `mosaic read` on the calls' tickers before `mosaic score`. One date, one window; under 30 a kind says nothing yet.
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
  Readout 2 (Dec 11, reports Dec 8-10; after the machine reset the 24 companies' accounts, filings and releases
  were read again and the promises and episode libraries rebuilt): as printed, "Recorded 24, judged 17, void 2
  ... closer in 65%, the analysts in 35%; median miss 1.23% against 1.80% ... Under 30 judged lines this says
  nothing yet." Official: brain closer 11 (BOX, OKTA, NTAP, FIVE, LULU, RBRK, ASAN, CRM, VSXY, PATH, IOT),
  analysts 6 (MRVL, NCNO, CRDO, CXM, SIG, PL). By hand from releases (accounts not filed): AVGO $35,442M and
  PLAB $220.3M the brain closer, ADBE $6,866M the analysts closer. With those: 13 to 7. **Veeva is now void by
  the engine, wrongly in my view:** it takes Veeva's investor-day 8-K of Nov 5 (item 2.02; the CFO said results
  would "meet or exceed" guidance, no revenue given) for the results report. Left as recorded; a fix to the
  judge's rule is a code change to ask the person about.
  Readout 3 (Dec 18, the last scheduled; JBL reported Dec 16, MU Dec 17): accounts re-read for the 24
  (new quarters arrived for AVGO and PLAB only), `promises build` (1,302 promises of 29 companies). As
  printed: "Recorded 24, judged 19, void 2 (the report was out) / The habit's guess was closer in 68%,
  the analysts in 32%; median miss 0.87% against 1.56%. The revenue beat the analysts in 95%. The 2-in-3
  range held 79%, the 9-in-10 range 100%. / The second guess (the habit pulled in), 19 lines: closer
  than the analysts in 68%, the analysts in 32%; median miss 1.22% (the plain habit 0.87%, the analysts
  1.56%). Its 2-in-3 range held 89%, its 9-in-10 range 95%. / Under 30 judged lines this says nothing
  yet." Official: brain closer 13 (BOX, OKTA, NTAP, FIVE, LULU, AVGO, PLAB, RBRK, ASAN, CRM, VSXY, PATH,
  IOT), analysts 6 (MRVL, NCNO, CRDO, CXM, SIG, PL); void ZS, VEEV. By hand from releases (quarter not in
  the SEC's data feed on Dec 18): JABIL $12,546M: brain $11,587M (8.3% low) closer than the analysts'
  $11,014M (13.9% low), but ABOVE the brain's 9-in-10 range; MICRON $63,610M: the analysts' $61,756M
  (3.0% low) closer than the brain's $71,615M (11.2% HIGH, below its 9-in-10 range; habit +16.4%; the
  second guess $67,172M missed by 5.3%); ADBE $6,866M: analysts closer. With those three: 22 companies,
  brain closer 14 (64%), analysts 8; median miss 1.06% against 1.68%; revenue beat the analysts in 21
  of 22; the 2-in-3 range held 16 of 22 (73%), the 9-in-10 range 20 of 22 (91%). Both misses of the
  9-in-10 range are the two AI-hardware companies of this batch, one each way: a large habit overshoots
  (Micron), and a company in a demand surge outruns any habit (Jabil). STILL A TRIAL: under 30 judged
  lines. To do when their accounts reach the feed (run `brain ingest T --skip filings news prices`,
  `promises build`, `against score`): JBL, MU, ADBE. A fair test needs more companies: a paid Alpha
  Vantage plan, or recording each season (next: late January to March).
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
- **Two more stale dates (found 2026-12-25):** Praxis's Dec 27, 2026 (the FDA turned relutrigine down on Dec 15) and
  Cogent's Dec 30 (its Dec 7 release expects it to be extended). The calendar still lists both. Viatris's Dec 27 (a Sunday)
  stands. Praxis's other drug: January 29, 2027.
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

## The strain map and the quantum machine (2026-12-19; `research/strain/`)

- The person (2026-12-19 19:36Z, after the week's build-up answer): "use our newly made quantum computer. and
  find things faster and more efficiently and redo the buildup part. and use it smartly, i don't know how, but
  figure it out."
- Where the machine is: NOT on this branch. It was built in the person's other session ("Quantum neural network
  exploration", session_01MSaQVSs9DCUrWT57HPGkQi) on branch `claude/upbeat-johnson-ucoh17` of this repo:
  `research/quantum/` (45 experiments), `brain/qpick.py` (a search routine written as gates: Dicke start, Grover
  mixer; simulated exactly), `brain/tables.py` (small tables on a line), challenges 5 to 11. It is a program
  that imitates a quantum computer on an ordinary chip; that session told the person so the same morning
  ("clever bookkeeping"; near 30 qubits by the full list; no qubits on our processor). Its own verdicts on
  markets: the search works and is not needed (an ordinary computer has the exact answer at once), the network
  traded no better than an ordinary learner, and "a quantum computer speeds a search, it does not add
  information". That branch's `memory/` differs from this one's: never merge the two; read its files with
  `git show origin/claude/upbeat-johnson-ucoh17:PATH` (the scripts here do).
- What was built here: `research/strain/strain_run.py` and `stocks_run.py` (outputs in `research/strain/out/`;
  rules in each docstring, fixed before the first run; no engine code changed, nothing declared, no call made).
  The idea taken from the machine is its way of asking, not its speed: hold the week as ONE linked state and
  score every combination, instead of the handful a person thinks of.
  - Units: 41 (S&P 500, 10-year yield, oil, dollar, gold, bitcoin, small against large, 34 baskets with the
    S&P 500 taken out). Ties: daily correlation over the 250 sessions before the week. The week in each unit's
    own usual weeks. Strain of a pair: minus the tie times the two moves; of a group of 5: the sum.
  - The week of Dec 14-18 ran ALONG the year's ties, not against them (96 of 407 tied pairs strained, none
    above 0.76): AI up (AI servers +15.8% against the S&P 500, chip designers +10.3%, quantum stocks +20.4%),
    the household side and the defensives down (homebuilders -13.3%, drug makers -8.2%, airlines -7.9%, big
    purchases -7.7%, clothing -6.4%, big retailers -5.4%). Against its ties: homebuilders (moved -2.82 usual
    weeks where the ties say -1.36) and drug makers (-2.36 against -1.06; Pfizer's 2027 outlook and Bristol's
    failed stroke trial, both already in the daily notes and left out of my first build-up answer).
  - Breadth, missed by hand: SPY +3.5% with its dividend, the middle stock +0.31%; 700 of 2,452 beat SPY
    (29%); 53% rose.
  - What kind of stock led (13 yes/no facts at the Dec 11 close, 3^13 kinds, 120,124 with 40 stocks or more,
    scrambled weeks beside): the rebound (Wed to Fri) was led by stocks 40% or more under their high, under
    their 50-day average, not higher than six months ago, wild, not health, not household: 351 stocks +11.07%
    against +4.13% for all (score +19.6; scrambled at most +5.2). Lagged: calm stocks not far under their
    highs outside technology (1,143 stocks, +1.74%). Alone: technology +5.85% against all on the week, within
    5% of the high -2.65%, sells to households -3.22% (behind in both legs), finance and property -1.97%.
  - Stocks that left their partners (`strain_stocks.out`): most had a news day already in the notes (ALKS,
    WOR, ANNX -49.3%, MLKN, JBL, PWP, KMX, WGO, PRGS, TE). Nine did it with no session of 2.5 usual days
    (never flagged by a daily check): GL -6.1% five falls in a row (its 8-K of Dec 16: one of its two chief
    executives retires in April 2027), USAR -20.2% (its 8-K: sold 55.35M shares at $5.42, about $300.0M),
    CMPS +32.5% (a page: a broker's first rating and a plan to donate its not-yet-approved drug; FDA
    application finished Nov 9, no decision date announced), SBFG +5.5% (rejoined the Russell 3000; a
    buyback), and with no cause found: CECO +29.8% in three sessions, BSET +10.6%, SUPN +12.5%, XERS +13.2%,
    WEST +10.7%.
  - Does a strained pair come back the next week? Measured once on the 104 weeks before, NOT declared: the top
    5% of pairs narrowed by a mean +0.086 usual weeks (all tied pairs +0.025), in 49 of 104 weeks (p 0.75).
    No. The map says where the stretch is, never which way it goes next.
  - Speed, as timed: every group of 5 of 41 (749,398) scored in 0.4 s; the routine, simulated, needs those
    scores first and its best of 100 readings was place 185 (best 0.1% read with chance 0.65% against Grover's
    4.82%; the exact best not read); a greedy build took under a millisecond and found the fourth best. Every
    kind of stock: 0.06 s; the routine's best reading place 29 to 121 of 120,124. On a real machine: 41 qubits
    and 39 spare, about 17,944 two-qubit gates (IBM states 5,000). So nothing here was found faster by the
    quantum routine; what helped was scoring everything.
- How to say it: a description of the week, not a forecast; the stretch has no tested direction; the baskets
  were chosen by me on Dec 19 (hindsight in which themes exist); one week. If it is to run at every check it
  needs its place in the engine and a declared forward test first. A fresh machine needs nothing installed
  (numpy and pandas only; `git fetch origin claude/upbeat-johnson-ucoh17` first).

## The three machines: CPU, wave computer, quantum machine (2026-12-28, at the person's request; `docs/MACHINES.md`, `research/machines/`)

Asked for: "get wave computer and quantum computer model and how it is using all 3 ... to handle our requirements and
things we are doing here." Both models were copied from the machine branch `claude/upbeat-johnson-ucoh17` at commit
`b90cf81` into `research/machines/`, byte for byte (checked by sha256; that branch is still never merged - its memory
bank differs). `scipy` and `torch` were installed on this container to run them.

- The wave computer (`wave_run.py`, experiment 52, 7 of 7 HOLD): light in channels; one pass multiplies a vector by a
  matrix. Its own limits: the twin is 47,444 times slower than plain multiplication, and k tangled units need 2^k
  channels (100 units about 2,486 Earths of hardware).
- The quantum machine (`two_lib.py`, experiment 49): 25 gates, five ways to answer, each with how far it may be off.
  Its own note: "It saves memory, not steps."
- The chain (experiment 56, 6 of 6 HOLD): CPU prepares and rounds, wave scores every position at once, quantum searches
  the 2,628 turns. Right answer (0.000 A against the plain scan), 132 looks against 2,628 - and 91 times more
  elementary steps than the CPU's own scan.
- Our own job, run here (`research/machines/ours_run.py`, `out/ours_run.out`): who moved with whom, 128 scan stocks at
  the close of 2026-12-24. The wave pass matched the CPU to 1.2e-14; the quantum search found the most-linked of 8,192
  pairs (AEE and AEP, 0.83) in a mean 97 looks in 20 of 20 tries. But loading those 8,192 measured numbers costs 8,192
  steps: the saving is in the looking, never in the loading, and our work is almost all loading.
- How to say it: the chain works and gives the right answer; it is a simulation on an ordinary processor; it is not a
  speed-up and not an edge. The standing line holds: a quantum computer speeds a search, it does not add information.
  Our bottleneck is not searching - it is that most of what we test has no edge in it.

### The cell on all three, and the latest push, run here (2027-01-02, at the person's request)

Asked: "look at the cell part with 3 components working (cpu, wave and quantum computer (virtual)) and latest push and
run it on the cell like it was intended to." Eight more files were copied from that branch at its head `c3972c5` (byte
for byte): the cell on three machines (`cell_space_run.py`, `cell_space.py`, `cell_life.py`, `cell_parts.py` = their
experiment 59) and the latest push `dock_energy.py` (their experiment 65's library: "the wave computer gives the poses,
the quantum machine gives the energy"; declared nowhere there and never run there) with `mol_lib.py`, `ground_lib.py`
and `bind_run.py`. `pyscf` installed here. Data not in git: the authors' archive (Zenodo 10.5281/zenodo.5780120, 203 MB,
in `var/cell/`; Zenodo answered 429 several times - retry slowly) and six structure files from RCSB (`var/pdb/`).

- THE CELL, run unchanged from the authors' own starting positions, genome and 3D structures
  (`out/cell_space_run.out`): **8 of 9 marks hold, the same 8 as on the machine branch**, with the same numbers where
  the physics is shared (wave field against hopping 0.0035; capture cloud 0.0071/0.0044; the quantum machine's 18
  passes 6.8e-15 from the wave computer's answers; the paper's averages met for polymerases 64.6, ribosomes 177.9 and
  proteins a message 4.15; the message half-life 1.48 against 1.97 is the one that fails, no polysomes). This container
  is faster: TRIO reached 55 minutes of cell life in 600 s (38 there), FINE 20 minutes, ALL-HOP 17 seconds, the authors'
  V100 25 cell-seconds. Of TRIO's 600 s the wave computer took 85 (15,848 passes) and the quantum machine 21 (18
  passes): without them the processor would have had 21% more time for the cell.
- THE LATEST PUSH, declared here first (`cell_dock_run.py`, readings TM1-TM8, practice in `out/cell_dock_practice.out`,
  declared in ff76d1d) and run once (`out/cell_dock_run.out`, 9cf31d9, about 6,700 s): **6 of 7 marks hold**.
  TM2 holds with a wall: two waters (24 qubits) 0.002-0.010 kcal/mol from the exact answer, oily-polar (28) 0.28 from
  CCSD(T), oily-oily (32) 1.13, and the salt bridge (42) 22% off at the largest tables it could finish in ten minutes,
  so the seven charged classes came from CCSD(T) at a second each. TM4 holds: the three-body term for three waters is
  real and small (chemistry +0.199 on pairs of -2.712; the machine +0.496, and 1,620 s against 1 s).
- **The answer to experiment 55's open question is no**: energy of this kind is not the missing part of docking. The
  wave computer kept a hit among its hundred places for 6 of 6 complexes (TM5), but ranking them by the table's energy
  beat shape overlap for only 1 of 6 (TM6a fails: 1PPE 1st to 79th, 1UDI 1st to 78th, 2SNI 3rd to 35th). A table of
  gas-phase contacts has no water and no price for burying a charge, so its favourite pose is a buried salt bridge tens
  of angstroms away. It rescued one case (TM6b): barnase with barstar, 19th by shape, 1st by energy at 2.87 A - the one
  interface of the six that really is a salt-bridge network. Filling the table out (TM6c) helps but does not turn it
  round.
- THE JOIN: in 3,319 cell-seconds TRIO a had 2,398 membrane proteins caught by a SecY, 22,242 messages taken up by
  ribosomes, 5,439 by degradosomes, 6,273 genes read. All four are measured on-rates - how fast two molecules meet, not
  how tightly they hold - so the energy layer changes nothing in the cell's numbers.
- Honest note: the printing of TM8 died the first time on a null in my glue (the dump keeps `wave` null for the
  arrangements that use neither machine); nothing measured changed, and the output file says so.

## The whole market as one state (2026-12-23; `docs/WHOLEMARKET.md`, `research/wholemarket/`)

- Asked: use the quantum simulator to cover the whole market at once, and backtest it with mirkovicdev/HFTENGINE.
- Built: each day is one 12-qubit state, a place per stock. The simulator holds it exactly and agrees with plain
  arithmetic, about a thousand times slower: a way to look at everything at once, no speed, no added information.
- Backtest on 2011-2023, rules committed first (71524ec): look-alike weeks for SPY ($305 against $475 held) and for
  stocks ($77), stocks left behind their patterns ($137 after costs, $1,319 before), storm warning: NONE passed, so
  nothing was declared for 2024-2026. Stocks left behind do bounce a little (t 4.0), as plain fallers do, but costs
  take it. Do not present any of it as an edge.
- HFTENGINE replays one crypto coin's order book for minutes: it cannot test stocks. Kept outside this repo
  (`/home/user/mirkovicdev/`), never to be added: its library can connect to a live exchange.
- To draw the map on another day: `panel_build.py`, then `map_now.py` (its last two days came from scratch files of
  4 p.m. prices; once the bank holds the closes that step is not needed).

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

## The SEC-closed warning (2026-12-27, at the person's request; `brain/edgarhours.py`)

- `scan watch`, the desk's case file (`[sec]`, citable), `attention` and the explorer now say when the SEC was closed on a
  weekday since the close, and when filings resume. A flagged stock then reads "no filing was possible since the close (SEC
  closed)" or names the closed days; a filing list that could not be read says so (it used to print "no filing").
- Closed days = federal holidays by rule + the SEC's closure notices, read live at each check. Checked against the SEC's
  daily index: all 92 empty weekdays of 2019 to 2026-12-25 named (85 by the holiday rule, 7 only by a notice); one day more,
  2021-06-18, was announced closed but has a small index. If the notices cannot be read the check says so. An unannounced
  outage is not detected. Checks recorded before 2026-12-27 carry no warning and are not edited.
- Attention's weights and the reasons' labels ("no news found") did not change; R2a-R2c's code was not touched.
- Seen on the way, not fixed: `earnradar.timing` counts a filing at 1-4 p.m. on a half day as during the session.

## Data plans compared (2026-12-27, at the person's request: "best buck for money")

- FREE and checked here: DoltHub `post-no-preference/{options,earnings,stocks}` (`dolt clone --depth 1`; 5 GB, about 10 minutes; CC BY-SA
  4.0, facts stated as public domain). Do not query its web API in parallel: it times out.
  - `options.option_chain`: bid, ask, volatility, greeks. Feb 2019 to now (weekly in 2019, then Mon/Wed/Fri, now each weekday); about 1,520
    stocks a day (S&P 500, 400 and 600), 1428 of our scan's 2,449; only four expiries, the nearest about two weeks out; failed
    companies in it (SIVB on 2023-03-08). Checked: call minus put plus strike gives the stock's real close within a median 0.07-0.23% on
    five dates of 2019-2026. The buy-sell gap on a call-put pair was a median 6-18% of its price.
  - `earnings.sales_estimate`, `eps_estimate`: weekly snapshots since September 2017, about 4,200 stocks a year. 24 of 24 forecasts recorded
    in `against_calls.jsonl` agree within 1% (median gap 0.13%); 2,135 of our 2,449 stocks had one in December.
  - `stocks.ohlcv`: daily prices since 2011 with symbols that are gone (SIVB, TWTR, FRC; 5,866 with a year or more, funds included).
- Paid, prices read on the makers' own pages: Alpha Vantage $49.99 a month (full chains since 2008, no daily limit, 75 a minute, our connector
  already speaks to it; its free key served Twitter's prices to its last day; no refunds; its option quotes not checked, the free key
  refuses them); ThetaData $40 (from 2020; needs its own program running); MarketData.app $30 (5 years; 30-day trial, no card); EODHD options
  $29.99 (from late 2023 only); Massive, once Polygon, $29 (2 years, no bid and ask); HistoricalOptionData $615 once for 5 years; ORATS $599
  once plus $99 a month; Norgate $630 a year (failed companies' prices).
- Advice given: pay nothing yet; test our size forecasts against option prices on the free set; buy one month of Alpha Vantage only if the
  test needs weekly options or the small stocks the free set lacks.

## Our sizes against option prices: tested, FAILED (2026-12-27; `docs/OPTIONS.md`, `docs/FREEDATA.md`)

- The person: "yes, load the free data and run the test". Loaded under `var/free/` (outside git; a reset loses it: `freedata pull`,
  `freedata build`, `optsize build`, about 25 minutes). 95 months of option quotes, 30 million daily closes, 7.3 million rows each of
  sales and earnings estimates.
- Method: the call and the put at the stock's price, bought at the asks or sold at the bids, held to expiry, settled on the real close.
  Rules chosen on 2019-2023, declared and committed (f84c201, d38273d), run once on 2024-01..2026-09 (7229ac9).
- O2a any week, does W1 know more than the price: -0.002 (p 0.60). O2b following it after costs: -5.9% a pair, 8 of 33 months up.
  O2c across a report, M1: +0.005 (p 0.40). O2d after costs: -0.3%. All FAIL. On 2019-2023 W1 had known a little more (+0.027); it did
  not last.
- The options charged 5.9%, stocks moved 5.7%, we said 5.3% (any week); 8.9%, 8.8%, 8.1% across a report. The options also ranked
  the moves better, in each year. So the option price is the better size forecast where a stock has options.
- Ledger now: 61 finished tests, 14 PASS, 47 FAIL.
- Next ideas, not started: (1) put the option price inside the scan's ranges (a new model, W2, with its own test); (2) the analysts'
  estimates, loaded but unused: a longer test of our promise habit against analysts (2017-2026 instead of 19 lines).
- The earnings radar now says M1's "dear" and "cheap" failed. V1 and O1 on the other branch ask the same question forward.

## The market thread (last desk note: `research/desk/2026-12-28/2026-12-29T0420Z.json`, Monday after the close)

- **Mon 2026-12-28, after the close (scan recorded, 2,447 stocks; note 2026-12-29T0420Z).** The day: S&P 500 -0.16%, Dow -0.11%,
  Nasdaq Composite -0.38%; by our funds SPY -0.22%, QQQ -0.32%, IWM -0.32%, chips (SMH) +0.72%; gold -1.06% to $3,607.90, the 10-year
  5.04%, VIX +4.1%, energy the best sector and utilities the worst. One stock closed outside its 9-in-10 range (XRX) and 8 outside
  2-in-3. CAUTION LEARNED: Yahoo's quote field `chartPreviousClose` pointed at Dec 23, not Dec 24, so the first index table of the
  night was wrong; always compute the day from the daily bars.
  - **Theme 1, rare earths run on an American step, not a Chinese one (reported).** The President said Sunday he would let S. 6088 take
    effect unsigned; Reuters reported last week that Beijing is weighing a rare-earth export ban. The small names ran (TMC +18.4%,
    UAMY +13.9%, USAR +13.1%, UUUU +5.8%) while MP, the largest US producer, rose 1.3%: third note in a row with that shape. China has
    still named NOTHING (a web search found nothing dated Dec 28).
  - **Theme 2, chip-machine makers rise a third session (inferred).** LRCX +3.8%, AMAT +2.2%, KLAC +2.3%, INTC +2.4% against NVDA +0.0%
    and MU -1.8%.
  - **Theme 3, crypto-linked stocks fell while bitcoin bounced (reported).** COIN -3.6%, MSTR -3.5%, HOOD -3.7%, DJT -9.2%, with the coin
    below $50,000 in the session and +1.8% by the close. NEW: a Christmas-Day deposit flaw let attackers take about $86m of COINBASE'S OWN
    assets (WSJ, relayed; customer balances untouched; more than its ~$62m third-quarter operating income). Case 8517f01b, press only;
    Coinbase has filed nothing with the SEC and its blog's newest security post is Nov 4.
  - **XRX +35.1% to $1.77, sixth session of a squeeze**, no filing, nothing in the feed; 58.45m shares short as of Nov 30 = 48.17% of the
    float (reported). THE ONE CALL of the note: XRX falls 5%+ by 2027-01-05, chance 60% (the scan's own band is -15.2%..+17.0%, middle
    near zero). Counter-fact checked: cheap and beaten-down stocks as a GROUP fell (under $2: median -1.59%, 31% rose), so this was not
    a junk rally.
  - **AVAH +5.9% after the close** is the one real after-hours move: S&P Dow Jones puts it in the SmallCap 600 before the open Jan 5,
    replacing Centerspace. ACM +8.8%, AB -4.3%, HROW +6.3% were SINGLE PRINTS (one minute each, nothing after).
  - Unexplained on the day: BALY +13.6% (casinos flat, no filing, no story), MBI, LEE, FLWS, DBI, DDD, BFLY -11.8%, ABR -7.2%.
  - COVERAGE GAP found: the wrap's two biggest movers, New Fortress Energy +26.7% and GoPro +25.9%, are NOT IN THE BANK at all (they
    have fallen out of the SEC top 3,000 and are not newer listings).
  - Lead added to case c9f34862: govinfo's status file for S. 6088 shows it presented to the President 2026-12-21, House 331-0, Senate by
    unanimous consent, no signature, veto or public law number; the engine's reader refuses XML, congress.gov still 403.
  - Scores quoted: scan 28 judged (2-in-3 65.1%, 9-in-10 89.7%); desk 7 judged, 5 right, Brier 0.209; S1 calls 23 judged, 2 right of 23,
    Brier 0.096; moonshots 3 readings (top 5% held 18 of 33 jumps, mean -1.92% a reading); ripple 818 stocks; expect and FDA records both
    say nothing yet.

- Fri 2026-12-25, evening (US CLOSED; no scan recorded, as on Thanksgiving; watch 03:45Z against Thursday's ranges, same five stray
  prices, bitcoin +0.5%). CORRECTION: the SEC's EDGAR was CLOSED Dec 24 and 25 (its notice of Dec 15; Dec 24 counts as a federal
  holiday for filings), so every "no filing" in the last three notes about Thursday's movers meant nothing (RPD, ABR, IEP, IREN,
  CCOI, TPR, CAPL, TOP and the five stray prices). EDGAR reopens MONDAY DEC 28, 6 a.m. New York, with everything held back since
  Wednesday night: read those names first at the 8:07 check. NEW case 851eaf63 (bill text on record): the most advanced data-centre
  chips must be refused to China; chips at the H200's level or below can still be licensed one by one (15 days' notice to Congress,
  at most half of US shipments; same line as the January 15 rule); the machine rules can be delayed once, by at most 90 days (May 31,
  or August 29). Nvidia stopped shipping H200 to China in November, so the room is worth little to it; China was 35% of Lam's last
  quarter and 27% of Applied's year (a ceiling, not the loss). Bill unsigned as far as found. No calls.
  TO OFFER: the watch and desk should say when the SEC is closed (engine code, not changed in a scheduled check).
- Fri 2026-12-25, midday (US CLOSED): the same five stray prices, nothing traded. No signing found (White House list, two
  searches), no Federal Register notice on January 10. Bitcoin +0.3% since Thursday's close. TWO CORRECTIONS of my notes: (1)
  US bitcoin funds took in $281.7M on Thursday, the largest day since Dec 8, so Thursday night's "large buyers do not explain
  it" was wrong for that day (week +$7.6M, December about -$1.7B); (2) the parts rule cannot be the whole reason China's
  machine makers fall: Naura is on the blacklist (rule of Dec 5, 2024), AMEC was not found on it, and both fell alike. NEW case
  70e65837: ACM Research (ACMR), listed in New York, is reached directly: its Shanghai unit is blacklisted, substantially all
  revenue is from mainland China, some US suppliers are already cut off (it believes it can find others); the bill would add
  allied countries' suppliers. ACMR -7.1% Tue, -1.6% Thu. Untested. Explorer Version 81 (id `1798220383-65cb`). No calls.
- Fri 2026-12-25, before the open (US CLOSED for Christmas; reopens Mon Dec 28): the watch shows the same five stray prices as
  Thursday night. Bill not signed as far as found (White House list read). Asia closed: Tokyo Electron -1.8%, Advantest -2.2%,
  Naura -3.9%, AMEC -3.5%, Northern Rare Earth +3.7%, Shenghe +10%. Bitcoin about +1% since Thursday's close, the 08:00Z options
  expiry quiet. NEW: (1) case be6540be: the truce extension leaves export controls out (a US official; NBC says otherwise), and
  the US pause on its own 50% rule (Affiliates Rule) ends JANUARY 10 like China's rare-earth pause (Federal Register, on record);
  in November the US renewed it only in the final days. Watch the Federal Register (its API lists the bureau's documents) and
  China's ministry. (2) case 8156da45: the bill's text counts Chinese chip-machine makers under US restrictions as covered
  facilities, so it bars parts to them too: a reason they fall (my inference), and it reaches parts makers MKSI, AEIS, UCTT,
  ICHR. Rules we had missed: Dec 15 worldwide licences for quantum cooling, cryo and backside-power chip software (no visible
  price reaction that day); 47 firms blacklisted from Dec 18. LESSON: read the Federal Register list of the Bureau of Industry
  and Security at each check while this theme is open. Explorer Version 80. No calls.
- Thu 2026-12-24, after the close (half day, 1 p.m.; scan of Dec 24: 2,449 stocks, 88 left out): S&P 500 +0.71%, VIX
  -5.5%, 75% rose, middle stock +0.7%; the week +1.8%. THE NEW FACT: at 12:38 p.m. New York time NBC published the
  President's words that he WILL SIGN the chip bill ("I'm not going to do a veto"; again to reporters that evening; case
  8837cfa9, not signed as far as found). My midday note, recorded the same minute, said nothing new was found. Minute
  prices: USAR -2.0% to +4.7%, MP -1.7% to +3.7%, LRCX -0.3% to -1.2%, TER -1.4% to -2.7%; AXTI -3.8%. Friday in Asia:
  Tokyo Electron -1.9%, Advantest -2.1%, Northern Rare Earth +4.5%, Shenghe +10%; China's own tool makers fell too
  (unexplained). My inference: traders had counted on a veto; the question is now China's answer (its pause ends Jan 10).
  Other themes: borrowed-money companies up without news (ABR +13.7%, IEP, IREN, CCOI) while WhiteFiber filed that credit
  is tightening; bitcoin's shares; XPLR 2.0% under the offer, CWEN +3.5% after +8%. Singles EOSE +17.0%, GNRC, XRX (+75%
  on the week), QNBC. Unexplained: RPD, TPR, CXM, CAPL, TOP; after hours MATW, KKR, GH, MNR, RIGL (one stray price each).
  No calls. MY LAM SIZE CALL (48%) MISSED: +0.2%. Explorer Version 79 (id `1798172688-6728`), scrubbed.
  WATCH Mon Dec 28: signing and China's answer, XPLR's merger agreement (case 2837a2ae), Singapore's charges, MATW and KKR.
- Thu 2026-12-24, midday (watch 17:34Z): SPY +0.7%, VIX -4.9%, 80% up; XIFR the only one outside 9-in-10. Rare earths had
  won back the morning's fall before the pledge; GNRC on the milder grid rule. Out of date on the bill as it was recorded.
- Thu 2026-12-24, before the open: China confirmed the truce to July 10, 2027; Ares buys XPLR at $11.00 a unit (XIFR +96%).
  Yahoo's feed was stuck on Wednesday evening's prices until after 13:42Z; Stocklake was the second source.
- Wed 2026-12-23, after the close (scan of Dec 23 recorded for 1,572 stocks; 887 left out because Yahoo's daily bars had
  blank closes for about a third of all stocks, the second night running; no scan of Dec 22 exists): S&P 500 +0.82%, Nasdaq
  +1.14%, Dow +0.65% (first close above 50,000 since Dec 9), VIX 15.68; middle stock +0.4%, 64% rose (4 p.m. prices).
  After hours nothing moved: 0 of 1,572 outside any range. Note (no calls), opens with the Coherent correction, six
  themes: (1) Chips and China: the US says the Busan truce runs to JULY 10, 2027 (posted 3:50 p.m. New York; China has not
  confirmed; its own rare-earth notice still ends Jan 10; case 7e9116fb). Minute prices split the causes: Nvidia (+4.4%)
  had risen before it (an unconfirmed report of a $250B SpaceX order), Lam's and Applied's whole gain (+0.7%) came after
  it. The chip bill reached the President DEC 21, so his last day is FRI JAN 1 (not Jan 2 as written before); machinery
  rules would be due May 31, with one waiver Aug 29. (2) Rare earths gave the gains back within a minute (USAR +19.1% to
  +8.5%, MP +7.4% to -2.0%). (3) Optical bounce; AXT's permits are not in the truce. (4) CDNS, SNPS did not rebound, not
  even on the truce: China looks the smaller part. (5) Oil -3.6% (no immediate plan to strike Iran), airlines up, oil
  companies level. (6) KBH +2.3%: my paper call (up, 53%) was RIGHT. Unexplained: the staffing firms (11 of 11 down: RHI,
  TBI, KFRC, BBSI, NSP), DXC, AGEN, FOSL, QNBC, IA, DBI, RAIL; outside the scan: IONQ, RGTI, QBTS down again while other
  jumpy stocks rose, AVXL +29.1%, FRMI +19.8%, TOP, BHF, COLD. Explorer Version 77 (1,572 stocks). WATCH: China's
  ministry on Thursday; LRCX size call judged at Thursday's 1 p.m. close; the bill by Jan 1.
- PRICE READER FIXED (2026-12-24, the person said "Fix price reader"; commit 9cd0e36, `brain/sources/prices.py`): a blank
  latest close is filled from Yahoo's regular-session price when it is of the same date, the session is over and it lies
  within the day's high and low; the fact says so (`last_close_from`). 411 filled that night, 406 of 406 later equal to the
  real close. The Dec 23 scan was completed before Thursday's open: 878 stocks added at 06:39Z, 2,450 in all, 87 left out
  (the watch, the desk note and explorer Version 77 of that night still cover 1,572). Widest is now AVXL, likeliest 20%+
  day CD 30.4%, EMAT 30.0%, AVXL 23.7%. Dec 23's ripple reading is recorded: 1 stock against its waves (BCO), real, not
  an error: a calm day (storm 0.68, 180 waves felt against 430-634 on the two days before). Dec 22 has neither.
- LESSONS of that night: the case file's `h:` lines are moves AGAINST THE MARKET, not plain moves (midday's note quoted
  them wrongly); 4 p.m. quotes of over-the-counter stocks (GTBIF, FMCC, FNMA) are not closes, use the bank's; blank
  closes make `ripple record` read missing stocks as unmoved, so its first Dec 23 reading was dropped before commit.
- Wed 2026-12-23, midday (watch 17:35Z against MONDAY's scan): SPY -0.2%, QQQ -0.8%, IWM -0.9%, VIX -3.4%, no
  market-wide flag; 15 outside 9-in-10, 119 outside 2-in-3. On the day calm: SPY +0.3%, NVDA +1.6%, toolmakers -0.5%
  to -1.6%; USAR +22%, MP +10% (Reuters report only, nothing announced); CDNS and SNPS did not rebound; KBH +2.5%
  against Tuesday although November's new-home sales (562,000) were the weakest since Sep 2022; quantum down a second
  day; HUBG -17% (auditor doubts the board's independence, its own 8-K). No decision on the bill by 17:30Z.
  The note holds a wrong sentence on Coherent (it buys these wafers in; see JOURNAL). No calls. KBH's paper call
  (53% up) is judged at 21:00Z: tell the person.
- Wed 2026-12-23, before the open (watch 13:32Z against MONDAY's scan; no scan of Tuesday exists): SPY -0.2%,
  QQQ -1.2%, IWM -0.5%, VIX +1.2%, no market-wide flag; 10 outside 9-in-10, 73 outside 2-in-3. Note (no
  calls), seven themes: (1) chips and China (reported): the President leans against S.6088 ("studying", no word
  on a veto); Reuters: China weighs a rare-earth ban and controls on foreign-made chip machinery (case 7d4743f8,
  press only; the suspended Oct 2025 rules are on record; suspension ends Jan 10); Lam's 10-K says China is the
  main source of rare earths critical to some products (27b3f4fa, first-hand); toolmakers -1.3% to -2% against
  Tuesday. (2) CORRECTION on CDNS/SNPS: Tuesday night's note leaned on the bill and missed OpenAI's Monday launch
  of a chip-designing model; the AI story looks like the larger part (ff9a8b78, the cause unverified). (3) Rare
  earths up again (MP, USAR, UUUU +6% to +7% on the morning), antimony not. (4) AI build-out's suppliers no
  bounce. (5) Oil gave back Tuesday's rise. (6) KB Home -2.8% early; my call (up, 53%) is judged at today's
  close. (7) MSTR/ASST with bitcoin. Data: PCE 3.8% (3.7% expected), GDP 4.3%, durable goods -1.6%.
  Unexplained: FORR, BSET, WH and ROCK (one or a few stray trades), MED, BAND, RILY, BFLY, DNA, AGEN. Explorer
  Version 75.
- Tue 2026-12-22, after the close (watch 04:36Z Dec 23, still against Monday's scan: Yahoo's daily bars for
  Tuesday had empty closes until past 12:51Z Dec 23, so the scan of Dec 22 was never recorded): S&P 500 -0.4% (first loss in five),
  Nasdaq -1.1%, Dow flat, chip fund SMH -4.7%; a chip day, not a market day (my count: median stock -0.15%,
  45% rose). 12 outside 9-in-10, 57 outside 2-in-3, after-hours trades included. Note (no calls), seven
  themes: (1) Chips and China (reported; the vote now ON RECORD, House Clerk roll call 382): the President
  has the bill, says it "could drive these stocks down", has not committed; next signing session Wed Dec 23
  4 p.m. ET. LRCX -5.8%, KLAC -5.9%, AMAT -5.6% (about -9% from Friday); China promised measures, named
  none. I read the bill's whole text (enrolled S. 6088 on govinfo.gov): AI-chip licences first, chip-machine
  rules 150 days after signing plus one 90-day delay, foreign-owned plants in China left out, review must
  consider advanced optics and lasers; no design software, no rare earths. My count: ten days without
  Sundays end Sat Jan 2; this Congress ends Jan 3; pages speak of a pocket veto. Two mergers wait on
  China's antitrust approval (MRVL/LITE, ACLS/VECO; first-hand); deal gaps show no extra worry. (2)
  Chip-design software (reported): CDNS -13.9%, SNPS -10.7%; a page names two causes, the bill and
  Monday's release of AI models by Anthropic; prices favour the bill (Autodesk rose Tuesday). The falls
  equal the whole China share of sales. The note discloses that Anthropic makes the agent writing it.
  (3) AI build-out: COHR -12.6%, AXTI -15.0%, quantum -10%, small nuclear -7% to -9%, hosts -5% to -10%;
  buyers rose (META, AMZN); a separate Commerce draft rule on renting AI computing to Chinese firms is due
  in a couple of weeks. (4) Minerals: UAMY +36.2%, MP +14.0%; close to a bet that the bill is signed.
  (5) Oil and gas up (Red Sea, Hormuz, cold). (6) KB Home missed after the close (orders -24%, $1.07 a
  share, Q1 margin 11.2-12.8%): about -3.3% after hours, against my paper call (up, 53%), judged at
  Wednesday's close. (7) The PJM power auction 16,313 MW short, price at its cap, producers flat.
  Singles: FLO, AIOT, CGEM, HUBG (auditor leaves), PESI, TREX, SN (FDA notice), FMC (credit line cut,
  dividend suspended), GLXY (court), VSNT, XRX (+18% more after hours), KMPR, MSTR. Unexplained: SPNT (one
  stray print), FORR, BSET, BAND, MED, BALY, BFLY, RILY, BHF, AMSF, KODK, RXT, and KOS inside theme 5.
  Test for Wednesday: signed = machinery makers give back the bounce; veto or lapse = they win back a good
  part of the 9%; minerals should move the other way.
- Tue 2026-12-22, midday (watch 17:35Z against Monday's scan): SPY -0.8%, QQQ -2.0%, IWM -1.0%, VIX +3.0%
  (page headers at the same time had the VIX about +6%); no market-wide flag; 6 outside 9-in-10 (AIOT, CDNS,
  SNPS, CGEM, COHR, FLO), 59 outside 2-in-3; five industries flagged (chip machinery median -7.9%,
  semiconductors -6.0%). Note (no calls), five themes: (1) chips and China deepened after the open
  (reported): LRCX -8.0%, KLAC -7.4%, AMAT -7.4%, about 10-11% below Friday's close; NVDA -5.1%, back
  inside its 2-in-3 range. A research page gives China's share of sales (Lam 34%, KLA 30%, Applied 27%,
  Nvidia 9%). CORRECTION to the morning note: a second page says only a signature makes the bill law for
  sure (an unsigned bill lapses if Congress has adjourned; this Congress ends Jan 3), a third says he is
  expected to sign, a fourth that it is uncertain; the date the bill was presented is not found. (2)
  Chip-design software fell hardest (CDNS -12.2%, SNPS -10.2%): a page reports the chip selling spread to
  them; their filed China shares (Cadence 13%, 16% last quarter; Synopsys 10%) are smaller than the
  toolmakers', so the size is unexplained; other software was flat, Autodesk +1.9%. (3) The rest of the AI
  build-out fell further than chips (COHR -14.7%, AXTI -15.2%, LITE -10.5%, hosts -6% to -11%, quantum
  -9%, small nuclear -6% to -8%; power producers about -1%; buyers flat): now reported reasons (Chinese
  use of AI computing hosted in the US, retaliation, supply chains) beside my inference (positions cut:
  the falls line up with hope in the price). (4) Minerals (now reported by two pages): MP +11.2%, UAMY
  +18.1%; Jan 1 Pentagon magnet rule, Jan 10 China's pause on rare-earth controls ends. (5) Retailers:
  consumer confidence fell 10.2 points to 92.2 (expectations 73.8) and the stores did not move; Monday's
  fall still has no cause; Hasbro's has its own (a broker's downgrade, per a page). Singles: CGEM -17.9%
  (CORRECTION: its release discloses a Grade 3 neurotoxicity event and protocol changes, missed in the
  morning), AIOT -23.5% (chief executive leaving), FLO +18.5% (the fund Hestia's letter, 7.2%), SANA
  -13.8% (priced a $100M share sale after Monday's jump), EZPW -6.2% (convertible notes redeemed, settled
  in shares), PESI +9.3%. Unexplained: VHI, BFLY, KOS, RXT. The morning's three single-print flags (HWM,
  TASK, APAM) vanished. Xerox -2.3%: a TV page puts Monday's jump down to a 'paper boom' on cyber fears.
  Explorer Version 73.
- Tue 2026-12-22, before the open (watch 13:32Z against Monday's scan): SPY -0.6%, QQQ -1.6%, IWM -0.5%,
  VIX +4.6%; no market-wide flag (the futures line was right, -0.5%); 0 outside 9-in-10, 12 outside
  2-in-3; two industries flagged (semiconductors median -4.5% of 59, printed circuit boards -4.6% of 8).
  Note (no calls), four themes: (1) chips and China, day two (reported): the selling spread from the
  machinery makers (LRCX -7.4%, KLAC -6.8%, AMAT -6.5%, about -10% from Friday's close) to the chip
  makers (NVDA -5.7%, AMD -5.9%, MU -5.8%) and the everyday-chip makers (NXPI, MPWR, ON, ADI, TXN);
  buyers of chips flat. New overnight, all press: Asia and Europe sold chip stocks (SK Hynix -5.2%,
  ASML about -4.5%), China's commerce ministry promised countermeasures, a page says the margins
  (331-0, unanimous consent) could override a veto, so the signature decides less than Monday's test
  assumed; the open part is the rule-writing. The price half of Monday's test is met, the signature or
  Commerce half is not. (2) The rest of the AI build-out fell with the chips though the bill does not
  reach it (inferred: positions cut): SMTC -9.0%, COHR -8.5%, optical parts, servers, VRT, power for AI
  (VST -2.6%, so +3.7% from Friday, back inside the Friday scan's 2-in-3 range: t5's kill test would be
  met at the close). (3) Minerals (inferred): UAMY +11.0%, MP +4.5% as China promises an answer; a
  page counts five past answers, all in minerals (a count, not a test). (4) Retailers flat, cause of
  Monday's fall still unknown. Singles: CGEM -13.9% after its Phase 1 data (verified event; +14.1% last
  night; why it fell is inference), AIOT -11.8% (as before), AMRZ +5.3% (an activist firm's statement),
  GILD +4.1% (FDA accelerated approval, company release). Unexplained: HWM (one 09:05Z print), TASK and
  APAM (last night's single readings), XRX +13.9% more (the one page naming a cause refuses readers).
  Paychex reported at 13:35Z: revenue $1,626.0M +4%, adjusted EPS $1.30; outlook mix changed (Management
  Solutions cut, PEO raised), total unchanged; its card PAYX-2026-12-22 is judged at today's close.
  The House roll call and the bill's page still not found. Explorer Version 72. Desk score unchanged.
- Mon 2026-12-21, after the close (scan of 2,449 stocks recorded in one run, 88 left out; watch 04:25Z):
  S&P 500 +0.6%, Dow +0.5%, Nasdaq +0.5%, a fourth rise; 10-year yield back at 5%. After hours flat; 0
  outside 9-in-10, 7 outside 2-in-3 (four of them single late readings: NOC, ABT, APAM, TASK); the
  market-wide flag was the futures line again (+2.8%). Against Friday's scan after one session (my
  count): 66 outside 2-in-3, 9 outside 9-in-10 (XRX +42.7, SANA +31.9, VKTX -27.7, NAVI +18.1, ANGX
  +14.3, AMSF +13.9, COCO -12.3, ELF -9.4, GM +7.4). Note (no calls, 5 themes): (1) Chips and China
  (reported; cases 2d7d8d07 and 516085c4, press only): the House passed the export bill 331-0, to the
  President; machinery makers closed -3% to -4% (from -5% to -6% at midday), about -1% more after
  hours; my midday test half met (passed, but they closed higher): passage was priced. (2) Carmakers
  (reported): GM +7.4, F +5.4, RIVN +10.3; THREE causes on three pages (the China car bill, a bank's
  note forecasting +20% industry profit in 2027, GM joining the Nasdaq-100 that day); my midday note
  gave one: a correction. (3) Retailers and household goods (inferred, unsettled): -4% to -7% as at
  midday, nothing on file, no page names a cause; my rates-or-China test met neither arm. Measured
  after the fact on 58 consumer names: Monday handed back Friday (rank correlation -0.50) but over
  three times as much; not year-end loss selling (-0.14 against the year's return; the year's winners
  fell as hard); since Dec 11 SPY +4.1% and the median consumer name -3.1%. (4) Obesity (reported,
  press only; case 12d76717): VKTX -27.7, MBX -11.5, GPCR -6.3; Viking about 7% above a month before.
  (5) Power (verified; case 4f62652c): VST +6.5, TLN +3.2, CEG +2.6; reactor builders flat to -3%.
  Singles: SANA (FDA clearance + $100M at $2.26, Friday's close; verified), NAVI ($100M buyback against
  $43.2bn of borrowings: out of proportion), ANGX (film box office), AIOT -13.2% after hours (chief
  executive steps down Jan 31, 2027; verified), CGEM +14.1% after hours (webcast of results Tue 7:30
  a.m.). Unexplained: XRX (+95% in three sessions, nothing filed, no story), AMSF, ELF, COCO, and the
  four late readings. Scan score: 25 judged, mean 63.2% / 88.8%; Dec 14-21 held 75.0% / 92.6%. Desk 5
  of 7. S1 calls 2 of 23, all judged. FDA forward record 3 closed. Ripple record: 27 stocks against
  their waves. Earnings cards: PAYX-2026-12-22, KBH-2026-12-23 (a KBH card first written under Dec 22
  was replaced before committing). Explorer Version 71. Tue: Cullinan webcast, Paychex, consumer
  confidence, KB Home after the close. Wed: GDP, PCE, new-home sales. Thu early close, Fri closed.
- Fri 2026-12-18, after the close (scan of 2,452 stocks recorded 03:55Z in one run, 85 left out; watch
  04:16Z): S&P 500 +1.46% to above 7,300, Nasdaq Comp +1.92%, Dow +1.23%, VIX -14.67% to ~17; week
  S&P +3.3%, Nasdaq 100 +5.6%; SPY itself +1.1% (its dividend date). After hours flat; bitcoin +4.9%;
  the watch's market-wide flag came from its stale futures line (+2.5%). 1 outside 9-in-10 after hours
  (HII -11.7% on one 22:07Z reading, nothing filed, a second service had it at the close by 00:47Z: a
  stray print, inferred), PAGP +4.3% likewise. Note (no calls, 8 themes): (1) AI hardware (reported):
  MU -6.2%, SNDK -4.4%, but MU ended 0.6% ABOVE Wednesday's close, so my midday confirm was half met;
  press only: three Chinese cloud companies reportedly ask two Korean makers to cut contracted memory
  (reported Dec 17, four people); Micron's growth 74/31/17 then a 7% guide. (2) Households (verified):
  DRI +6.0% outside its range, CCL +6.5, RCL +5.9, NCLH +7.0; NKE -6.6% (hiring-freeze headline,
  paywalled); JACK +15.4% is a round trip (+0.8% on the week). (3) Security (now reported: a third bank
  note, 'golden age'): +4.6% to +9.1%; IT services kept half. (4) Credit purchases (reported): builders
  -1% to -3.4%, WGO closed -6.0% again (cut its year; my midday 'recovered' was wrong), THO +2.0 (read-
  through failed), DFH -13.2% (-29.4% week, only a small insider purchase on file), KMX +7.0 (upgrade).
  (5) Relief (inferred): ABR faded to +2.0 from +16.3; IEP +29.4 (-39% Mon-Wed, still -14% week), CCOI
  +12.5 (+48% week, no cause), UNIT +9.4, quantum +11 to +17. (6) Bitcoin names: miners +5 to +8.4,
  holders flat; bitcoin -4% on the week (quantum worry, a page). (7) NEW Cannabis (reported; case
  1a5dbba1 press only): a DEA administrative law judge recommended keeping non-medical marijuana in
  Schedule I; GTBIF -24.3, TRLV -19.3; not final (administrator decides; 20 days for exceptions).
  (8) NEW Epilepsy (reported): PRAX -13.1 as the FDA published its rejection letter, XENE -7.2.
  Singles: PRGS -21.7, PWP -16.8 (-22.2 two days), BB +8.6, TE -5.5 (8-K: sale closed, ~$74.0M net,
  warrants for 148.6M more shares; verified), RHP -6.2, SCHL -9.2 (outlook reaffirmed; chief executive
  steps down; inferred). Unexplained: HII, PAGP, CD -24.6 (scan's likeliest 20% day, 43.2%), OXSQ -6.6
  (-18.1 week; 8-K after close: redeems $10.0M of 2028 notes Jan 19, 2027), EGHT -14.5, DAN, REAL, CHTR
  (+CMCSA), TMC +19.8, ODC, PNNT, IMMR, STRW, VTOL, GRND. Scan score: 24 judged, mean 62.8% / 88.7%;
  the week of Dec 11-18 held 72.7% / 93.2%. Moonshot weekly readings: 2 (top 5%: -5.8% then +3.5%
  against SPY). Desk 5 of 7. S1 calls all judged (2 of 23). FDA forward record: 3 closed (it counts
  Corcept's stale Dec 17 date). Report radar for Mon Dec 21: none listed. Explorer Version 68. Next
  week is short: Thu Dec 24 a half session, Fri Dec 25 closed; the scan's five sessions end Mon Dec 28.
- Fri 2026-12-18, midday (watch 17:34Z against the Dec 17 scan, 2,452 stocks): SPY +1.2%, QQQ +1.3%,
  IWM +1.2%, VIX -11.4%; MARKET-WIDE MOVE flagged; 4 outside 9-in-10 (PRGS -19.0%, PWP -19.0%, DRI
  +7.2%, PLUS +6.7%), 47 outside 2-in-3. The day turned from mixed to a third day of rally. Note
  (no calls): (1) AI hardware (reported): the selling narrowed to MEMORY (Micron -7.9%, about 1.3%
  below Wednesday's close; SanDisk -9.0%, WD -5.3%, Seagate -4.2%) while Nvidia, AMD, Dell, Apple,
  Microsoft rose; reported reason: Micron's remark on near-term NAND demand and spot NAND -20% in a
  week; my reading: a memory-price matter, not an AI-demand one (inferred); Credo and Applied Opto fell
  too. (2) Households that still spend (verified): DARDEN +7.2% (Uber delivery deal, Olive Garden),
  restaurants +4.2% median; CARNIVAL +6.8% with Royal Caribbean +6.4%, Norwegian +6.2% on record
  bookings and $7.7bn of deposits though its quarter and guide were under estimates (case 5c2d8eed, 3
  of 4 parts first-hand); consumer sentiment 56.4, a 10-month high. MY MORNING TEST ON CARNIVAL DID
  NOT HOLD as written (it followed bookings, not the earnings outlook). Jack in the Box +14.9%, no
  news (debt-amplified, inferred). Nike -3.9%. (3) Security software and IT services +5% to +10%
  (inferred): analysts' 2027 outlooks, Palo Alto's purchase, Google's security model; Accenture +5.9%
  on two upgrades; ePlus +6.7% with its group, no news; may be expiry-day positioning. (4) Big
  purchases on credit (inferred): Winnebago recovered to -1.1%, Thor +3.2% (my read-through FAILED);
  builders 1 to 4 points behind the market again; Dream Finders -9.6%. (5) Relief, not news
  (inferred): Arbor +16.3% (+48% in two sessions, nothing filed), Cogent +8.2%, quantum stocks +8% to
  +12%, credit funds catching up; my 'fades within days' guess wrong so far. (6) Bitcoin stocks split:
  miners and brokers up with the market, Strategy -2.0% with bitcoin. Singles: PROGRESS -19.0%
  (verified; shares now worth about its $1.2bn debt), PERELLA WEINBERG -19.0% (press only: two senior
  healthcare bankers reported leaving; case 4928d09d; -28% in two sessions), BLACKBERRY +14.9% from
  -5.0% pre-open (verified; record QNX, year raised), T1 ENERGY -13.6% (about 38% under its sale
  price), Ryman -6.0% (kept its Opry business, cut that unit's outlook), Brink's +4.7%. Unexplained:
  Oxford Square -8.3% (about 16% in three sessions, nothing filed), 8x8 -13.7%, Praxis -10.7%,
  Chaince -14.0%, Charter +7.1%, Dana, Vita Coco, RealReal, Bristow, Grindr, Supernus, Coke
  Consolidated. This morning's four unexplained pre-market moves all reverted (stray prints).
  Explorer Version 67. Desk score unchanged (7 judged, 5 right, Brier 0.209; says nothing under 30).
- Fri 2026-12-18, before the open (watch 13:31Z against the full Dec 17 scan, 2,452 stocks): SPY -0.6%,
  QQQ -0.6%, IWM -0.1%, VIX +1.7%; a page had S&P futures -0.2%, Nasdaq -0.5% (SPY's own dividend date
  is today, my inference for the gap; the service had not posted it). 1 outside 9-in-10 (PROGRESS
  SOFTWARE -13.4%, was -17.8% after hours), 7 outside 2-in-3. No calls. Central banks: BoJ raised to
  1.5% (7-2, expected), BoE held at 4% Thu (surprise), ECB raised to 2.75%. Themes: (1) MICRON -6.1%,
  about 0.7% above Wednesday's close; chips -1% to -3%. Its 10-Q (filed 00:07Z, read): capex about $24bn
  net in the first six months of fiscal 2027 and higher in H2 (case af64cb49 now 4 of 5 first-hand);
  CUSTOMER DEPOSITS: contract liabilities $26.69bn vs $12.91bn, $13.78bn received in the quarter,
  due back 2028-2033; remaining performance obligations $172bn at minimum prices; letters of credit
  $6.65bn; take-or-pay with floors and ceilings. Also an S-3ASR shelf (no sale announced). My reading:
  the risk moves from memory prices to the customers' funding. Sharon AI: up to $400M of loans to buy
  chips (8-K). (2) Reports: DARDEN +6.4% (sales +6.0%, year's sales about $13.75bn, EPS $11.20-11.35;
  the low end up $0.10 per a page), Bloomin' +7.4% with no news, Nike -3.2% (China -32%), Accenture
  +2.0% on an upgrade, BlackBerry -5.0% on its guide (headline). (3) Big purchases on credit: WINNEBAGO
  -6.0% (revenue -9.9%, industry shipments seen 7% lower in 2027); builders flat. (4) Bitcoin names -3%
  to -8% with bitcoin -2% to -3%. (5) Borrowed money: Thursday's risers mostly hold, nothing filed;
  Oxford Square's +5.8% reading not trusted (the size of its dividend). Singles: T1 ENERGY's -28.0% on
  Thursday explained by its 424B5 (74.3M shares and pre-funded warrants at $1.08, each with a warrant
  for two more; case 03c0df1c, first-hand); FIRST ADVANTAGE's -6.2%: Form 144s show a shareholder
  group distributed shares in kind on Dec 17 (a lead; the notice read covers 0.04% of shares).
  Unexplained: Ceva -9.0%, Farmers National -5.0%, Postal Realty -3.3%, Fidus -2.8% (no news; likely
  few trades).
- Thu 2026-12-17, after the close (watch 04:15Z Fri against the Dec 17 scan as first recorded: 1,579
  stocks, because about 870 had no closing price posted when it ran. The bars came at 06:26Z Fri; the
  re-run at 06:54Z ADDED 873 stocks, so the record now holds 2,452, with the first 1,579 rows unchanged.
  The 04:15Z watch and desk note saw only the first 1,579). The day closed S&P 500 +3.2%, Nasdaq 100 +4.4%, Dow +2.2% (pages); bank bars SPY
  +3.3%, QQQ +4.5%, IWM +2.5%; usual stock +1.5%, 82% up, likeliest-to-jump tenth median +5.6%. After
  hours SPY -0.4%, QQQ -0.7%; one stock outside 9-in-10: PROGRESS SOFTWARE -17.8% on a revenue warning
  (Q4 about $288M against its $297-305M guide; ex-Domo ARR +1%; debt $1.2bn against $1.5bn of market
  value; full results Tue Jan 19, 2027). Note has no calls. How it settled the midday themes: (1) AI
  hardware held to the close (NVDA +11.8%, AMD +11.6%, MU +7.2%), then MICRON'S RECORD REPORT WAS SOLD:
  revenue $63.61bn (+17.3% q/q, 4.66x a year ago), gross margin 86.7%, guide $68.0bn +/- $1.5bn (+6.9%
  q/q, under 1% above the $67.4bn expected, reported), $36bn more buyback; MU -6.6% after hours (about
  level with Wednesday), chips -1% to -4%. Reported reasons: capital spending of $24bn guided for the
  first half of fiscal 2027 against $27.37bn for all of 2026; prepared remarks said to name export
  licensing and data-centre financing as affecting its demand outlook (not read first-hand: the call
  page was behind a bot check). My inference: position (a 25% run in December) plus a cycle worry
  (supply follows an 87% margin); chip-machinery makers fell too. (2) Housing: builders ended 1.1 to 3.6
  points behind the market; LENNAR -5.5% (from -2.1%) as its call said incentives (12.8% of revenue) no
  longer bring buyers, about 70,000 deliveries planned against 77,670, dividend and buybacks under
  review (news pages). (3) Reports: Accenture -3.1% and CarMax +13.9% as at midday; FactSet turned to
  -2.4% with no reason found; NIKE revenue $11.0bn -11%, EPS $0.37, year kept, about -2% after hours.
  (4) Moderna faded from +22.1% to +9.6% (interim look of about 210 patients, no formal statistics);
  its year-long partners kept +3% to +13%, so their rise was the day's relief, not a read-through. (5)
  Borrowed money, still relief not repair (inferred): Xerox +30.9%, Arbor +27.4%, Rackspace +20.2%,
  Uniti +17.8%, Prospect +14.3% with nothing on file; credit funds lagged. CORRECTION: Oxford Square
  had a dividend date on Dec 17 (5.5% of price, posted by the price service only after midday); it
  closed -7.3% raw, -2.3% after the dividend; my midday 'no dividend, -11.3% unexplained' was half
  wrong; without the dividend it is down about 8% in two sessions, no filing. (6) Bitcoin stocks +5% to
  +17%; Strategy -2.6% after hours with bitcoin steady: they traded with the relief and the chips.
  Unexplained: Ribbon +23.4% (one customer route announced), CompX -12.1%, and outside the partial
  scan Liberty Capital -13.9%, Chaince Digital -10.0%. Open: the Bank of Japan's decision (not found by
  04:30Z); Darden before Friday's open (card recorded); options expiry; readout 3 (Jabil, Micron)
  21:47Z Fri; week-end scan and moonshot score Friday night. Explorer Version 64.
- Thu 2026-12-17, midday (watch 17:34Z against the Dec 16 scan). SPY +2.8%, QQQ +3.8%, IWM +2.1%, VIX
  -12.3%; market-wide flagged, fear not; 7 outside 9-in-10 and 46 outside 2-in-3 of 2,453. The gain came
  with HIGHER yields (10-year +0.08 pt, reported 4.98%; jobless claims 181,000; import prices +0.8%;
  housing starts 1.19M, -7.1% y/y) and the ECB raised its three rates 25bp (deposit 2.75% from Dec 23; its
  release, read). Note has no calls. Themes: (1) AI hardware extended (chip median +6.1%) on Beijing's
  account of a leaders' call that a U.S. official is reported to say changes no policy; Micron-Wolfspeed
  is on file from Wolfspeed's 8-K ($200.0M equity at a 20% premium + $125M prepaid fees = $325M of the
  $600M; rest not found), Micron's $25bn New York packaging plan (2031); nothing of it is revenue; Micron
  reports tonight. (2) Housing: the pre-market gap closed (builders flat, Lennar -2.1%): about what the
  market and the yield imply; starts and permits fell. (3) Reports: ACCENTURE REVERSED +5.2% -> -2.5% on
  its next-quarter range ($17.85-18.5bn, midpoint 2.6% under the $18.66bn expected; in its own release,
  which I had read without weighing that table) - the morning's kill, met; FactSet +1.1%; CarMax +14.2%;
  General Mills flat. Lesson: read the outlook table against expectations; a pre-market move is
  provisional. (4) Moderna +22.1% still with no figure for the benefit. (5) Borrowed money, my main
  inference: relief, not repair - lenders' median +3.1% and the most indebted, most fallen stocks rose
  most with nothing on file (Arbor +37.1%, Rackspace +22.1%, Uniti +14.4%, Xerox +13.5%; a second price
  source confirmed Arbor and Rackspace) while credit funds mostly lag and Prospect pays 8.95% ($25M more
  notes, on file). OXFORD SQUARE -11.3% after -6.0%: about 17% in two sessions, no dividend date, no
  filing - not a dividend; unexplained. (6) Bitcoin stocks +6% to +14% with bitcoin +5.1%. Singles
  verified: MillerKnoll -23.3%, Methode +38.4% (sells Hetronic for about $100M cash, about half its
  market value), Innovative Aerosystems +25.2% (results; the scan did not know its report date),
  Wolfspeed +35.7%, T1 Energy -27.8%. This morning's unexplained pre-market marks (Trupanion, TKO, SPX,
  Oshkosh, Mechanics) faded: prints on few trades. Leads: Senate testimony is a PDF the reader does not
  open; the Census page gave no figures. Explorer Version 63.
- Thu 2026-12-17, before the open (watch 13:32Z against the Dec 16 scan). SPY +1.3%, QQQ +1.9% before
  the open; 4 outside 9-in-10 (MillerKnoll -16.8%, Moderna +22.4%, Trupanion +10.8%, SS&C +7.7%), 10
  outside 2-in-3. Note: six themes, three singles, seven unexplained, no calls. **AI hardware (reported)**
  extends a third morning on announcements that are not revenue yet (Apple and Micron about $8.5bn from
  2028, case 939191a9 still press-only; an AI company in talks for about $17bn to buy Nvidia chips, case
  a53fc2ec; Samsung preparing up to $133bn); against it Nvidia's suspended China shipments, a bank's
  downgrade of Micron, and a Senate hearing on export controls at 14:00Z. **Housing (verified):** Lennar
  -7.5%, other builders about -2% with the market +1.3%. **Four reports (verified from their 8-Ks):**
  Accenture +5.2% (bookings $21.5bn, year kept), CarMax +7.8% (comparable used units +13.5% on lower
  prices), General Mills +0.6% (year kept at the low end), FactSet +6.1% (release not read). **Drug data
  (reported):** Moderna on an interim look at its cancer vaccine with Merck, taken without formal
  statistics. **Borrowed money (inferred):** quiet; **Oxford Square's falls (Wed -5.5%, this morning
  -5.8%) match its monthly dividend (about 5.1%, dated the 16th in Sep, Oct, Nov; no December date
  posted yet), so I withdrew it from last night's list of three funds that kept falling.** Bitcoin-linked
  stocks +5% to +10% with bitcoin +3.3%. Singles: MillerKnoll (carried), T1 Energy (-14.1%; sale priced at
  about $80.25M, a quarter of its market value), SS&C (joins the S&P MidCap 400 on Tue Dec 22). Britain's
  central bank held at 4%; the euro area's decision not read. Explorer Version 62. Desk score unchanged
  (7 judged, Brier 0.209).
- Wed 2026-12-16, the close (scan of Dec 16 recorded: 2,453 stocks, 84 left out; **the first recorded scan
  since Dec 14**; watch 04:26Z Dec 17). The market kept a gain at the close for the first time this week
  (SPY +1.1% after -1.3%; QQQ +2.0%). After hours: 1 outside 9-in-10 (MillerKnoll -17.9% on a cut year), 5
  outside 2-in-3 (Lennar -7.3%). The watch flagged a market-wide move that rests on its futures line
  (+2.5%, counting from an older bar): not taken at its word. Note: four themes, five singles, eleven
  unexplained, no calls. **Housing (verified, case b8bd3607 first-hand):** Lennar's orders -20%, gross
  margin 12.2% against 17.0%, and it guides the first quarter to a gross margin of about 11% with selling
  costs of about 11% (about break-even on homes, my arithmetic), 70,000 deliveries in fiscal 2027 against
  77,670; builders' index 24; the 10- and 30-year yields +0.06 on Wednesday. **AI hardware (reported):** the
  gain held and widened (Jabil +21.0% at the close; Nvidia +3.4%, still -0.3% over two sessions); a survey
  has 56% of fund managers expecting a large AI spender to cut within six months. **Borrowed money, tested
  (inferred):** the two-year yield FELL on Tuesday (4.72 -> 4.67 -> 4.71 by the Treasury's curve) and the
  junk-bond funds were flat both days, so neither rates nor a broad credit scare explains it; on Wednesday
  the group split three ways (credit funds mostly stopped except Prospect, PennantPark and Oxford Square;
  mortgage trusts fell with long yields; hotel trusts fell with no news). Prospect sells $25M more of its
  8.95% notes due 2031; Brighthouse arranged a $750M bank loan to repay its 3.70% notes due June 2027; 8x8
  registered a $75M shelf. **My midday statement that FS KKR had no dividend date was wrong** (ex-dividend
  Dec 16, about 4.3%); the note says so. **Drug data (verified):** Praxis's 8-K is on file, case eaf1278e
  now first-hand; GRAIL filed to sell $300M of stock hours after rising 14%. Still not on file: Micron's
  Apple agreement (case 939191a9), Capricor's 8-K. Desk score: 7 judged, 5 right of 7, Brier 0.209 (the Nu
  Skin and Modexus calls gave a 5% move a 6% and 7% chance and no such move came); under 30 it says nothing.
  Scan score: 22 judged, mean 62.0% and 88.2%; Dec 9-16 held 42.7% and 75.1%, the fifth poor reading in a
  row. Explorer Version 61. Thursday: Accenture, FactSet, General Mills before the open; Britain's and the
  euro area's central banks; Micron after the close (M1: middle 6.0%, 36% chance of more than the 8.2%
  priced).
- Wed 2026-12-16, midday (watch 17:36Z, **still against the Dec 14 scan**). SPY -0.7%, QQQ +0.3%, IWM -1.4%
  since Monday's close (about +0.5%, +1.0%, +0.2% on the day); 23 outside 9-in-10, 204 outside 2-in-3 (175 of
  the 223 flagged are down); no market-wide move, no rising fear. Note: five themes, ten singles, eight
  unexplained, no calls. (t1, verified) Jabil +13.7% on the day, a third off its pre-open +20%: the raised
  year ($50.4bn) asks the next three quarters to average about $12.6bn, the first quarter's level, with Q2
  guided to a $12.0bn midpoint and the margin step (6.1% to 6.9%) in the second half. (t2, reported) AI
  hardware kept the morning's gain at midday: Micron +5% on an Apple agreement of about $8.5bn from 2028
  (case 939191a9, press only; 2% of Micron's revenue a year), AMD, Western Digital, Arista +5% to +7%, F5
  +10% on a broker's note, Nvidia +0.6%; reported: an AI company in talks to buy about $17bn of Nvidia chips
  with money raised by Apollo, Goldman Sachs and Blackstone, the first deal out of Nvidia's $500bn financing
  arrangement (ties to case a53fc2ec). (t3, inferred) the consumer theme split at its test: yields +0.05 on
  the day, builders fell again (DFH -6.7%, LEN -3.1%), stores, restaurants and car dealers took back part of
  Tuesday (KMX, DIN, KSS, MAN, ULTA, TGT +3% to +4%), card lenders flat. (t4, inferred) borrowed money:
  nine private-credit funds, eight mortgage trusts, seven hotel trusts, timeshare and hotels, eight small
  banks down a second day with no news; five funds went ex-dividend Tuesday (PNNT 3.1%, OCSL 2.8%, ARCC
  2.6%, TSLX 2.5%, CSWC 1.1%), PSEC -8.5% and FSK had none; rates (short end) or credit, not told apart.
  (t5, verified) drug data with the correction owed: Xenon's release is on file (8-K 14:18Z), so first-hand;
  Praxis still has no 8-K (press only, case eaf1278e) and stands where it closed Monday (+7.0% Tue, -6.8%
  Wed); Axsome -9% on its commercial chief's notice (8-K 5.02). Singles: IEP -29.5% (a further -9% after
  the tender), EGHT -12.7% (verified: refinanced at SOFR + 6.25% against a 4% convertible), FFIV, KMTS, PFE,
  ACI, WOR, RICK, CAPR (chief executive resigned: headline only), HEI. Unexplained: TOP (four checks), MCS
  and ANGX with cinemas and parks, PSMT, IMMR (three), FOSL, CD, LMT and the defence group (third session;
  a broker cut GD two steps, the rest have nothing). Not read: December business surveys, builders' index.
  Explorer Version 60.
- Wed 2026-12-16, before the open (watch 13:33Z, **still against the Dec 14 scan: the Dec 15 scan was never
  recorded**, see the journal). SPY -0.6%, QQQ +0.6%, IWM -1.2% since Monday's close (about +0.7%, +1.4%,
  +0.5% on Tuesday's close); 13 outside 9-in-10 (ANNX -39.4%, ABSI -29.8%, XENE +24.6%, IEP -22.7%, ALKS
  +13.4%, JBL +20.0%, KMTS, ACI, WOR +13.8%, FSK -6.4%, RLAY, IMMR, IRDM), 116 outside 2-in-3; no market-wide
  move or rising fear flagged. Four themes, no calls. (1) **Jabil (verified, case 249bb8a0 first-hand)**:
  revenue $12.5bn against a promise of $10.6-11.4bn (habit's guess $11.59bn; top of its 9-in-10 range
  $12.48bn); year raised from $44.5bn to $50.4bn; AI-related revenue about $27.6bn, +92% (from ~40% to ~55%
  of revenue: nine tenths of the year's growth); balance sheet +$7.7bn in a quarter, payables $20.0bn on
  $1.3bn of equity. FLEX +11.3%, SANM +9.3% with it (Flex spins off its cloud and power business Jan 4,
  2027). (2) **Chips (reported)**: China's state agency, relayed second-hand, said the U.S. president is
  open to more chip exports (no list, no U.S. statement); AMD about +7%, MU +4.7%, NVDA +1.6% before the
  open; my inference: if the November rules behind Oracle's $13.3bn refunds are export rules, this bears on
  them. Reported: 56% of surveyed fund managers expect a cloud giant to cut capital spending within six
  months; MU reports Thu with ~$62bn expected. (3) **The consumer, after the test (inferred)**: Census,
  13:30Z: November retail sales 0.0% ($748.7bn, +6.2% on the year), but gasoline stations -5.3%; excluding
  cars and gasoline +0.7% (Oct +0.4%); restaurants +0.8%; car dealers 0.0% and +0.3% on the year; building
  materials -0.1%. So the two-day fall of stores and restaurants was not a weak November; what is left is
  the cost of money and credit (my inference). The group had not recovered minutes after the release.
  (4) **Drug data (verified for Alkermes; Xenon and Praxis from their releases as carried by a press
  site)**: XENE Phase 3 depression met its endpoint (19.8% stopped for side effects against 1.7%); ALKS
  Phase 2 hypersomnia; **PRAX: FDA complete response letter for relutrigine on Dec 15, eleven days before
  its Dec 27 date** (case eaf1278e, press only until it files; its Jan 29, 2027 date stands). Singles: IEP
  (case d1a76f80, first-hand: tender for up to $300m of its 2029/2030 notes at $500-570 per $1,000;
  reported: cut to B3, negative; the $1.4bn due May 2027 is not in the offer), WOR, IRDM, KMTS, ACI, HEI
  -7.0% (flight-support growth slowing), PFE, ARCC (dividend), EYPT (cuts 59% of staff). Unexplained: FSK,
  IMMR, VIRT, GYRE, TOP, SGP, BKD, MCS; SIGA's reading is one trade. No new filing from ORCL, NVDA, COF,
  AXP, ALL, MET, PFG, APO, PRU, LNC, BHF. Explorer Version 59.
- Tue 2026-12-15, after the close (watch read 04:28Z Dec 16 **against the Dec 14 scan**: Yahoo had not posted
  Tuesday's closing bars for stocks, each close empty, so the Dec 15 scan was not made at the usual hour; see
  the journal). Reported: S&P 500 -1.3% to 6,893, Dow -1.6%, Nasdaq Composite -0.9%; the Dow and the Nasdaq
  Composite are now down for the year. At the watch SPY -1.4%, QQQ -1.0%, IWM -1.8%, VIX +3.2%; builders,
  car dealers, car parts, restaurants and staffing each -3% to -4% at the middle stock; 8 outside 9-in-10
  (ABSI -33.3%, ANNX -35.1%, IEP -21.8%, KMTS -12.9%, ACI -11.0%, CAPR -20.5%, VIRT -11.3%, RLAY +17.0%),
  94 outside 2-in-3. Treasury curve: 10-year 4.84% (5.01% on Dec 8, before the Fed's rise), 2-year 4.67%
  (4.83%): stocks and yields fell together, a growth-and-credit worry, not inflation (my inference). Four
  themes, no calls. (1) **AI money (verified)**: at the close ORCL +9.9%, NET +10.3%, the builders' middle
  rise +2.6% (midday's confirm fired), NVDA -3.6% at its low for the year. Case 7c43ea2d (4 of 5 first-hand),
  Oracle's 10-Q filed 21:10Z: $11.9bn of net customer prepayments in the half; **$13.3bn of prepayments
  ($6.5bn current, $6.8bn non-current) "will be refunded" because of "U.S. regulatory requirements published
  in November 2026"** (rule and customers not named); a supplier committed up to $15.7bn of equipment loans at
  5.50%, undrawn (press, second-hand: the supplier is Nvidia); cash from operations $29.5bn against capital
  spending $59.3bn in the half; RPO $638bn (press: down on the quarter). Whether the $40bn of prepayments in
  Monday's funding statement counts the refunds, neither document says. (2) **The consumer and its lenders
  (inferred)**: LAD -5.9%, AZO -5.7%, DFH -8.6%, BLMN -9.3%, CBRL -6.6%, MAN -4.4%, AXP -3.5%, SYF -3.6%, V
  -2.7%. Capital One's November figures (first-hand, 23:59Z): card charge-offs 4.64% against 4.02% in
  October, which its footnote puts down to the Discover platform conversion ("in-line with seasonal
  expectations" without it); late card payments 3.94% against 3.87%; car loans 1.69% and 4.88% against 1.84%
  and 4.68%. The stocks have moved more than the data; retail sales on Wed Dec 16 are the test. (3) **Drug
  data (verified)**: Annexon -35% after hours (its Phase 3 "did not reach the Month 15 threshold", continues
  to Month 24, data in Q3 2027; it had fallen 31.1% on Dec 8 with no news found); Absci held -33.3% while a
  fund bought about 7.3m shares (reported). (4) **Security (verified)**: Allstate's 8-K (case 60812a95,
  first-hand): from Nov 18 it identified activity it "now believes were artificial intelligence-driven
  cyberattacks", took applications offline, not material, regulators asking; **the same Nov 18 date as
  MetLife, both filed Dec 15** (a lead, not a finding: no filing ties them). Principal's blackout ran Dec 3
  to Dec 15 (case dbce890d). ALL about -1% on its filing; security sellers +1.9% to +5.2%. Singles: IEP
  (after the close: the manager of its funds' portfolios resigned and takes a co-investment out; CVR Energy
  closed a $4,844m refinery purchase on new debt; a downgrade, headline only), KMTS, ACI (a downgrade on a
  company that had withdrawn its outlook), CAPR, RICK, ESOA, WOR +9.7% after hours (results), IRDM (FCC
  approval; the deal is expected to close Dec 17), PFE, ARCC (dividend). After hours: Heico about -3.5% on
  record results, Nordson about +1.4%. Unexplained: VIRT (two days), TOP, SGP, BKD, DHX, BSY, PSMT, MCS, ADC,
  IMMR.
- Tue 2026-12-15, midday (watch read 17:34Z against the Dec 14 scan): the bounce is gone outside technology.
  SPY -0.5%, QQQ +0.2%, IWM -0.9% at the watch; ten minutes later -0.7%, 0.0%, -1.0% and the Dow fund -1.3%;
  no market-wide move or rising fear flagged; 10-year yield 0.02 pt lower, oil -2.2%, bitcoin -2.0%.
  5 outside 9-in-10 (ABSI -34.1%, IEP -21.9%, KMTS -19.2%, ESOA -14.9%, RLAY +15.7%), 30 outside 2-in-3.
  Four themes, no calls. (1) **AI money (verified)**: ORCL +11.2%, NET +9.9% (FSLY, RBRK, DDOG +8% to +11%
  as Cloudflare's partners, no news of their own); NVDA -2.4% on a newspaper report (press only) that it gives
  Amazon 364 days and Meta 90 days to pay. Case a53fc2ec (3 of 4 parts first-hand): Nvidia's own 10-Q, filed
  Dec 9, already says "payment terms ranging from 90 days up to one year" for investment-grade customers;
  receivables $81.0bn on Oct 25 against $38.5bn on Jan 25; nine-month net income $183.3bn against cash from
  operations $122.7bn; guarantees up to $118.0bn ($105.0bn for a campus leased to an OpenAI affiliate). Only
  the customers' names are new. My inference: Oracle's "customers' and vendors' money" and Nvidia's longer
  terms are the same money from two ends; the gap sits with the chip seller. Builders -0.8% to +5.3% on a flat
  index: neither test fired. (2) **Outside technology nearly everything falls a second day (inferred)**: car
  dealers and parts -3% to -5%, card lenders -2.5% to -3.3%, HD -2.2%, LOW -2.7%, JPM -1.5%; Monday's fallers
  fell again (DFH -5.6%, CIX -5.7%, BLDR -4.2%): the morning's kill test did not fire. Reported: the Fed
  raised to 4%-4.25% on Dec 9 and signalled two more rises in 2027; the KBW Bank Index was 22.1% below its
  August record on Friday; two banks' strategists cut 2027 S&P targets. First-hand: American Express's
  November card write-offs 1.7% (1.6% Oct, 1.5% Sep), small business 2.3% (2.0%, 2.1%), filed 17:11Z after
  most of the fall. Yields did not rise, so "hot inflation" (a press headline) does not explain today.
  (3) **Drug data (verified)**: Absci's 26-week figure rests on seven patients (reported); it lost about
  $0.6bn and its rival Veradermics gained about $0.7bn; RLAY +15.9%, KOD +7.3%; SELLAS a second fall, -17.2%.
  (4) **Security (verified)**: MetLife's 8-K (case 7fac10c5, first-hand; filed 11:37Z and missed by the
  morning check): an event found Nov 18 in its U.S. Group Benefits portals, "certain data ... was exposed",
  not material; MET -2.4% like its peers; Principal says customers can transact again (reported); security
  sellers +2.6% to +10%. Singles: IEP (funds sold $194m of holdings; $1.4bn of debt due May 2027; the fall
  gives back last week's +33.5%; the trigger is my inference), PFE -4.5% (2027 outlook: $2.70-$2.90 against
  $2.94 expected), ACI -9.9% (a downgrade), CAPR -14.0% a day after its restructuring filing, FRD +7.5% (a
  buyback). ARCC -3.6% and OCSL -3.8% are their dividends coming off the price (2.6% each): the watch does
  not allow for dividend dates. Unexplained: VIRT, NCMI, MITK, SGP, SWBI; BALY and DMRA again.
- Tue 2026-12-15, before the open (watch read 13:32Z against the Dec 14 scan): a bounce, flagged market-wide.
  SPY +0.9%, QQQ +1.2%, IWM +0.4% at the watch; after the 13:30Z producer-price report (final demand -0.1% in
  November, +5.7% over twelve months; goods -1.4%, services +0.5%; without food, energy and trade +0.4%) they
  read +0.6%, +0.7%, 0.0%. Monday's close put the S&P 500 under 7,000, 10.7% below its October record: a
  correction again (reported). 3 outside 9-in-10 (ABSI -33.3%, KMTS -17.0%, ESOA -11.6%), 5 outside 2-in-3,
  all on their own news. Three themes, no calls. (1) **AI money, the morning after**: ORCL +6.3%, NET +6.6%;
  the builders +1.6% to +2.1% (about twice the index, their usual share), NVDA +0.3% on an agency report that
  it paused shipments of China-allowed chips; reported: Oracle resold the cluster Microsoft gave up at a 12%
  premium within 6.5 hours (one cluster), Nscale discussed equity from Google tied to its chips and a credit
  guarantee from Nvidia (talks). Oracle would need +17.6% to regain its $116.00 share sale. (2) **Monday's
  fallers are not bouncing** (inferred): DFH +0.3%, CIX +1.1%, most others untraded; last night's +5% prints
  did not hold; the price report trimmed the bounce (the long-bond fund -0.3%). (3) **Three drug readouts**:
  Kodiak +10.9% (late-stage trial met its endpoints at both doses, reported), Relay +11.4% (response rate 75%,
  FDA agreed the accelerated path, its 8-K), Absci -33.3% after first rising by half (its 8-K: one dose of
  three at 26 weeks, still blinded, full data Q2 2027): the market paid for complete evidence (my inference;
  the same shape as SELLAS on Monday). Last night's evening prints were stray or faded (CF -1.0%, GPC +0.1%,
  WTBA +0.2%). Bitcoin reads -0.1% since the close: last night's -5.9% either reversed or was the watch's
  older-bar flaw (not settled). Headline only: Bausch reaffirmed its $7.00 proposal for Vanda (13:00Z).
- Mon 2026-12-14, after the close (scan of Dec 14: 2,449 stocks, 88 left out; watch read 04:26Z Dec 15):
  a broad fall. S&P 500 -1.15%, Dow -1.01% (reported); the middle scanned stock -0.98%, 69% fell; after one
  session 91 (3.7%) outside Friday's 2-in-3 range and 9 (0.4%) outside its 9-in-10 (JOUT -17.4%, BALY -16.8%,
  CIX -13.4%, GENC -10.0%, TTWO -9.4%, VTOL -9.3%, BMY -8.4%, ORKA +16.3%, DMRA +22.8%). After hours SPY
  +0.4%; bitcoin -5.9% in the evening (most of it after extended trading ended; no cause read); Asia's
  chipmakers fell Tuesday morning (Korea -3%). Three themes, no calls. (1) **AI money after Oracle
  (verified)**: Oracle's release on its 8-K (case 03975889, first-hand): revenue +38% to $22.1bn, cloud
  infrastructure +146%, backlog $638bn (some analysts wanted $689bn, reported), free cash flow -$24.4bn in the
  quarter; it raised $20bn (86.2m shares at $116.00, the close is now 15.0% below that, and $10bn of notes) and
  says it is "fully funded" for fiscal 2027-2030 "excluding refinancing of existing debt"; about $110bn of
  outlays deferred by $40bn of customer prepayments, $45bn of customer-provided hardware and $25bn of vendor
  financing (5.5 times what markets supplied). Cloudflare's 8-K (case 4fa703f5, first-hand): a seven-year
  agreement for $8.6bn+ with an unnamed U.S. AI company ($7.9bn of CPU compute), $2.3bn of equipment paid
  from its own $5.1bn; NET +4.4% after hours. CoreWeave's own 8-K arrived: case fd9f2be9 is now first-hand
  (SOFR + 3.00%, due Dec 11, 2032, parent guarantee only for "bad acts"). In the session the builders fell
  again (CRWV -2.9%, APLD -3.0%, IREN -4.3%, WULF -5.7%, NVDA -3.1%); after Oracle they rose only with the
  market (+0.4% to +1.3%), so the kill condition "the builders rise together after Oracle" did not show.
  Reading (inference): money comes first from a strong customer's commitment, the vendor, or the builder's own
  cash, and only then from markets. (2) **The broad fall (inferred)**: the midday cyclical fall deepened and
  spread to consumer names (CIX, DFH -11.8%, DBI -11.8%, UAA -10.9%, NX, GENC, RH, MLKN, ADNT, WWW, USLM),
  with no cause reported for them; Johnson Outdoors (-27.8% Friday, -17.4% Monday on revenue -23.5% and no
  guidance) is the one reported consumer data point. DFH and CIX were about +5% after hours on thin trading.
  (3) **Security and outages (reported)**: Principal restored viewing access (PFG +5.0%), full function not
  yet, no date; Meta's and Microsoft's outages of Dec 13-14 were called technical (META -4.0%, MSFT -2.7%:
  the cause midday lacked). Insurers closed BHF +9.9%, LNC +7.4%, AFL -4.1%. Reported causes found for CMG
  (removing non-stick grill surfaces in about 2,000 restaurants) and TTWO (worry about OpenAI's new model).
  After hours on results: KMTS -14.4% (beat and raised; loss and spending grew; cash and investments $225m)
  and ESOA -11.6% (gross margin 10.2% against 12.6%). Unexplained: DMRA, BALY, VTOL, CIX, USLM, KURA/SNDX;
  evening prints of CF -8.8%, GPC -5.4%, WTBA +5.0% (probably stray).
- Mon 2026-12-14, midday (watch read 17:34Z against the Dec 11 scan): the market slipped through the session.
  SPY -0.3% at the watch, about -0.7% by 17:37Z (QQQ, IWM the same); VIX +1.8%; 10-year yield -0.04 pt, gold
  -1.6%, dollar +0.4%, oil +1.0%. 4 of 2,448 outside their 9-in-10 range (DMRA +16.3%, USLM -9.3%, ORKA +18.5%,
  BMY -8.3%), 42 outside 2-in-3 (news found for 21, none for 20). No market-wide flag. Metal Mining -4.3% (9).
  Four themes: (1) **AI money**: CoreWeave closed a $4.3bn loan rated investment grade (A-/Baa1/A low), SOFR +
  3 points (implied 7.4%, reported), due Dec 2032, repaid from one customer's contract with no claim on
  CoreWeave itself (case fd9f2be9, press only: its own release on a press page, no 8-K yet; an opinion page
  says the contract was Meta's and that CoreWeave's unsecured notes yielded nearly 18% in late November). So
  two financings public in one day, both on a strong customer's lease: the morning's narrow reading holds and
  its kill condition (a builder with no strong tenant closing a bond) is not met. CRWV +4% early, -0.3% at
  midday; APLD -3.4%, IREN -6.6%, WULF -8.9% (my morning read-through that Google's backstop placed it better
  did not show), CHRN -9.7% (its 8-K: first revenue from 4,000 GPUs at Odessa, no amount), NVDA -1.7% (a
  second broker cut its target, to $180 from $280), META -3.8% (cause not found), ORCL +3.0% before its report;
  software up with no news (DDOG +7.4%, SNOW +5.3%). (2) **Insurers, corrected**: the morning's "the insurers
  lift" was wrong. LNC's rise (+6.4%) has its own news: it hired Aflac's finance chief, effective March 1, 2027
  (Aflac's 8-K: he told Aflac on Dec 9, resigns Feb 28; AFL -5.0%). BHF holds +8.9%; MET -1.1%, PRU -0.3%.
  (3) **Security**: Athene, Apollo's insurance business, filed an 8-K: unauthorized activity found Dec 9,
  personal information of "a substantial number of individuals" reached, no material impact so far (case
  ee4b08f4; the card prints ON RECORD because the filer's number is not Apollo's, read it as first-hand);
  APO -2.4%. A client's 8-K (Ovintiv, item 5.04) puts on record that Principal's systems have been offline
  since about Dec 3 and the end "is not yet known" (case 2f369590); at least six listed companies report plan
  blackouts (reported). PFG +1.7%, HBAN +1.7% (press: a group claims to have taken its data; unverified),
  RDNT -3.7%, KODK +8.7% (the press now ties it to the incidents). (4) **Cyclicals, inferred**: building,
  furniture, car-parts and transport companies fell 5-11% with no news (MLKN, NX, TRN, WWW, GENC, CIX, LEA;
  DFH -7.6%, ADNT -7.8%, RH -8.8%; airlines gave back 3-5%) while the yield fell: stocks that usually rise
  when yields fall fell instead, which I read as a growth worry (my inference; no report; could be noise
  before Tuesday's producer prices). Singles: BMY (the stroke market is about a tenth of the AF market; the
  fall is doubt about the larger trial, Q1 2027), ORKA (held its gain), USAR -15.7% (selling 55,350,552 shares
  at $5.42 for $300.0m, 15% under Friday's close: it fell to the sale price), VNDA -10.7%, PRM +13.7% (joins
  the S&P SmallCap 600 on Wed Dec 16), ATLC -8.4% (all-stock purchase of a bank), QUIK, INCY, RICK (annual
  report tonight). Unexplained: DMRA (moved with Oruka; nothing published), USLM, CMG -7.7%, TTWO -6.8%, KURA
  and SNDX after the blood-cancer meeting. The morning's three early prints were stray or faded (ACM +1.5%,
  OGE +0.6%, CCSI -2.1%). Capricor filed a restructuring (about 45% of its workforce) and EyePoint a positive
  safety-committee recommendation. No calls. Desk 5 of 5 judged, 2 open; says nothing under 30. Explorer
  Version 54 (216 strings scrubbed).

- Mon 2026-12-14, before the open (watch read 13:32Z against the Dec 11 scan): quiet. SPY +0.2%, QQQ +0.0%, IWM
  +0.5%, VIX +1.5%; oil +0.6%. 0 stocks outside their 9-in-10 range, 7 outside 2-in-3 (BMY -7.7%, ORKA +15.1%,
  ACM +8.3%, CCSI -7.4%, KODK +11.7%, OGE +4.9%, VNDA -8.9%). No market-wide flag. Five themes: (1) **Brighthouse
  spoke**: its finance chief gave notice on Fri Dec 11 (8-K; "not related" to its accounts) and it says it has
  reinitiated a formal sale process with interest from multiple parties (case ad3ed1d6, first-hand); BHF +8.1%,
  still about 19.9% under Wednesday's close; LNC +3.9%, PFG +3.7%, PRU +1.9%, MET +1.0%. My Friday grouping of
  Brighthouse under "who owes most" is corrected: its own sale story fits better. (2) **AI money, narrowed**:
  Applied Digital's subsidiary closed $1.49bn of 8.500% secured notes due 2031 at 95.607 (about 9.6% to the
  buyer; priced Dec 8) for a Louisiana building leased to a Meta subsidiary, with $989.0m held in escrow (case
  7e0eb63d, first-hand; the sum is 48% of APLD's market value). Friday's note named a builder closing a bond as
  what would kill the theme, so the strong form ("builders cannot get money") is withdrawn; what stands: the
  money is dear and conditional, and the split inside the builders runs by who stands behind the lease (Meta;
  Google for TeraWulf; nobody named for Nscale's paused campus). Evercore cut Nvidia's target to $151 and its
  2028 neocloud revenue estimate to $64bn from $177bn (opinion). Oracle reports after Monday's close (consensus
  revenue about $21.32bn; options price 14-15%; reported). (3) Huntington's statement: "a case of social
  engineering", no impacts to customer accounts; no 8-K. PFG nothing new. (4) Oil steady (about $77.8); a
  regional Fed president said Sunday "inflation is still way too high", more rises likely in 2027; Friday's
  moves in airlines and oil stocks neither extended nor taken back. (5) Nasdaq-100 changes: none of the ten
  moved beyond its usual range; Anthropic about -4% before its lockup ends Tue Dec 15 (about 303m shares).
  Singles: BMY (milvexian failed its Phase 3 stroke trial; AF trial reads out Q1 2027), ORKA (week-52 psoriasis
  data, its 8-K), VNDA (nothing new, no 8-K), KODK (microfilm story of Dec 12). Unexplained: ACM and OGE (each
  one early print), CCSI (third reading). No calls. Desk 5 of 5 judged, 2 open; says nothing under 30. Federal
  funding: a search says the stopgap ran to Dec 11 and the House passed one to March 19; the Senate's outcome
  not found. Explorer Version 53 (216 strings scrubbed).

- Fri 2026-12-11, after the close (scan of Dec 11: 2,448 stocks, 89 left out; watch read 04:17Z Dec 12): mixed
  and weaker than at midday. S&P 500 +0.3% (7,066), Nasdaq +1.1%, Dow -0.3%, small companies -0.3%; the week
  -3.2%, -2.5%, -3.5%; S&P 500 under its 200-day average; VIX 23.43. Oil -5.8% to $77.14. The midday note's
  headline ("oil lifted the market") was too wide and the close note says so: five of eleven sectors fell; the
  index's gain was the chip suppliers. Friday's session alone: 119 of 2,446 outside Thursday's 2-in-3 ranges,
  six outside 9-in-10 (JOUT -27.8%, RH -22.6%, GME -17.6%, BHF -15.9%, WTI -13.9%, SEVN +11.4%). After hours:
  SPY +0.4%, QQQ +0.3%, IWM +0.3%; 0 outside the new 9-in-10, 3 outside 2-in-3 (RDNT -5.6%, VNDA -8.2%, CCSI
  -5.5%). Six themes: (1) oil and the airlines held (UAL +10.8%, JBLU +14.7%; CVX -5.5%, HAL -8.0%) but the
  relief did not spread; the oil move rests on a House vote the press calls unlikely to pass the Senate; (2)
  AI money: suppliers up (AVGO +8.7%, LSCC +9.0%, MU +6.6%), builders down (IREN -12.2%, WULF -9.4%, SLNH
  -9.4%, APLD -8.4%, CRWV -7.2%); **ChronoScale (CHRN), Applied Digital's majority-owned subsidiary and the
  tenant of Soluna's $1.053bn lease, filed to sell up to $200m of 8% redeemable preferred to small investors
  ($184m after fees; case c486a251, first-hand)**; Nasdaq drops CoreWeave from the Nasdaq-100 on Mon Dec 21;
  (3) who owes most: RH and Brighthouse outside their 9-in-10 ranges (BHF about -25.9% in two sessions, still
  no filing or story), Icahn Enterprises +16.7% on reported bondholder groups (inferred for the group); (4)
  **Principal filed its 8-K at last**: suspicious activity found Dec 2, systems taken offline, "not material"
  (case 057fb29e now first-hand); a second 8-K the same evening: credit line reshaped Dec 9, a new $450m
  commercial paper program Dec 11, none issued; +5.3% after hours. **RadNet's 8-K**: three incidents at
  DeepHealth (Oct, Nov, Dec), "AI-driven attempted cybersecurity intrusions". Huntington: no filing. (5)
  **Vanda got a Complete Response Letter a day early** (two issues at a third-party manufacturer, no efficacy
  or safety deficiency; from its release on a press page, no 8-K yet: case 7f1e7cf9 press only); (6) the
  Nasdaq-100's yearly changes (in: Anthropic, GM, Hilton, Kimberly-Clark, Medline; out: Alnylam, CoreWeave,
  DexCom, Microchip, Old Dominion; effective before the open Dec 21). Singles: JOUT, GME, CORT. Unexplained:
  SEVN, CCSI, RBCAA, VSEC. No calls. Not known: whether federal funding lapsed at midnight Thursday.
  Records: scan score at 19 judged scans 64.3% and 89.8% (the Dec 3 and Dec 4 scans held 49.5%/82.2% and
  50.7%/84.1%, the weakest so far); desk 5 of 5 judged, 2 open (NUS, MOD, judged at Wednesday Dec 16's close),
  says nothing under 30; moonshots: first weekly reading (Dec 4) top 5% -5.78% against SPY, says nothing under
  30; S1 calls: none open. Ripple record: 65 against their waves. Reporters' cards: Dec 14 none listed, Dec 15
  ORCL (after Monday's close). FDA calendar: VNDA Dec 12 (the answer is already out), CORT Dec 17 (stale: now
  March 17, 2027), MLYS Dec 22. Explorer Version 52 (216 strings scrubbed by hand). Commit a173bd6.
  Next week: Oracle Mon Dec 14 after the close; producer prices Tue Dec 15; retail sales Wed Dec 16; Micron
  Thu Dec 17; readout 3 on Fri Dec 18.

- Fri 2026-12-11, midday (watch read 18:08Z against the Dec 10 scan): up. SPY +0.8%, QQQ +1.6%, IWM +0.6%, VIX
  -10.7%; oil -5.6%, 10-year yield -0.05 pt. 2 stocks outside their 9-in-10 range (JOUT -22.8% on results, GME
  -14.8%), 73 outside 2-in-3 (30 with their industry: airlines median +10.0%, oil producers -4.5%). No
  market-wide flag. Six themes: (1) oil's fall lifts airlines, sinks oil stocks 3-5 times what their usual rates
  imply, and pulls yields down (reported; the oil-to-market link is a headline plus my inference); (2) the AI
  group split in the session: suppliers up (AVGO +7.2%, MU +7.0%), builders down (CRWV, APLD, WULF about -6%,
  IREN -8%) after a Broadcom executive said its top five customers are about 80% of demand and it will not
  serve a builder without one of them behind it, a forecast cut the builders' 2027-2030 spending about 40%, and
  Texas disqualified 18 data-centre projects (all reported); SLNH faded from +25.3% to +6.8%; (3) RH -18.9%
  after three banks cut it naming its debt (net debt now about 1.75 times its market value) while its housing
  partners rose with lower yields; (4) insurers down a third day, BHF -12.8% with no news (inferred); (5)
  Vanda's rights plan and rejection of Bausch's $7.00 proposal on its own 8-K: case 1f3fd3b2 now FIRST-HAND;
  FDA decision due Sat Dec 12; (6) Principal -6.2%, day nine, lawsuit reported, no 8-K. Singles: GME, JOUT
  (year's profit rests on $15.6m of tariff refunds), CORT (faded to +7.6%), MEI (+25.2% after -57.4%).
  Unexplained: RBCAA (second check), VSEC. No calls. Explorer Version 51.
- **Machine reset on Dec 11 before the midday check.** The checkout survived; `var/` and the old scratchpad were
  gone. Rebuilt: prices by `scan run --refresh` (no record; 2,446 stocks, same ranges as the recorded scan), the
  memory bank from the Drive set "2026-12-11" (28,776 passages). At the 21:47Z readout: accounts, filings and
  releases read again for the 24 against-analyst companies only; `promises build` (1,273 promises of those 24
  companies: the library is NOT the full one) and `expect build` (107,105 episodes from the filings the bank
  holds; may be thinner than before). **Still not rebuilt:** the other companies' accounts and releases (so
  `promises show`, the desk's `[g:T]` lines and the company file are empty for them), prospectuses
  (`mosaic read`). New scratchpad: `/tmp/claude-0/s/747142970667/scratchpad` (helpers `readfind.py`, `grab.py` rewritten
  there). fastembed's model download was rate-limited once at Hugging Face during the attention pass.
- Fri 2026-12-11, before the open (watch read 13:34Z against the Dec 10 scan): flat. SPY +0.0%, QQQ +0.2%, IWM
  -0.1%, futures -0.1%, VIX -1.7%; Asia's and Europe's fall did not carry (futures were about -0.7%/-1.1% early,
  press). 2 stocks outside their 9-in-10 range (GME -14.0%, CORT +24.6%), 10 outside 2-in-3. No market-wide
  flag. Themes: (1) AI builders' money, day three, with a **correction**: the last note called Broadcom 'the
  supplier that does not lend'; the press says Broadcom guarantees two customers' borrowing ($1.5bn at Nov 1,
  about $50bn expected by end of fiscal 2027, one named as Anthropic). Not in Broadcom's 8-K or release; its 10-K
  is not filed: press only (case b2100d96). Soluna +25.3% on a 10-year, $1.053bn lease signed by its venture with
  Applied Digital; the tenant is majority-owned by Applied (first-hand, case b412c7d4). Oracle reports Mon Dec 14.
  (2) Oil -4.7% (House resolution on Iran; IEA sees demand down 2.7 mb/d): airlines about +4%, producers about
  -3%. (3) Principal -5.5% more with no filing of its own and no readable new story; Huntington -4.1%,
  investigating a claimed data theft (press); NSA's Dec 2 push to post-quantum cryptography is the reported
  setting, not a link. (4) RH's fall narrowed to -7.5%; RH filed an 8-K/A correcting its fiscal 2026 adjusted
  EBITDA margin outlook to 12.7%-13.0% (was 12.7%-13.2%). Singles: GME (filing), CORT (**FDA date moved from
  Dec 17 to March 17, 2027**, label talks; the engine's FDA calendar is stale until an 8-K names it), PL -12.3%,
  JEF and UFPT stray prints. Unexplained: IDXX +5.6%, RBCAA -6.5%. No calls. Desk score unchanged (5 of 5
  judged; says nothing under 30). Explorer Version 50. Commit 7190b96.
- Thu 2026-12-10, after the close (scan of Dec 10; watch read 04:58Z Dec 11): the worst session of the week. S&P
  500 -2.9%, Dow -3.1%, Nasdaq Composite -3.0%; every sector down at least 1.6%, 28 S&P stocks up (press); VIX
  26.2 (+26.5%); SPY -4.8% over five sessions. Dollar about +1%, gold about -3.5%, bitcoin about -7% and under
  $50,000, 10-year 4.93%, bonds bought: cash and safety (inference). Asia followed Friday: Taiwan -5.5%, Korea up
  to -5%, Nikkei -3.3% (press). **Careful: after the close the watch's futures line and its drivers are measured
  from WEDNESDAY's close** (Thursday's daily bar for futures, oil, gold, the dollar and bitcoin is not posted
  yet), so 'futures -3.2%' and the market-wide flag were an artefact; real futures about -0.2%.
  Scan: 2,446 stocks, 91 left out; typical 2-in-3 range ±5.7%. Scan score: Dec 3 to Dec 10 held 49.5% and 82.2%
  (weakest since the week to Nov 20); 18 judged, mean 65.1% and 90.1%. Watch: 2,445 checked, 1 outside 9-in-10
  (GameStop -13.1%), 6 outside 2-in-3 (PL -16.7%, RH -12.1%; JEF, BEN, UFPT were single late prints).
  Six themes, the thread being 'companies with greater financing needs' (press): (1) AI builders' money, day two:
  beside Nscale, Blue Owl's $20-25bn data-centre sale to a BlackRock-led group failed on valuation and Rowan
  paused a Texas project (grid); Broadcom +2.0% (results; takes neocloud business only with a top customer behind
  it) against Nvidia -5.5% ($118.0bn of guarantees). Caterpillar's Nscale order: $3.4bn (TIKR) or $1.4bn of
  $78.1bn (Baird): unverified. (2) Ten insurers fell 4-6 usual days more than the market (BHF, PFG, PRI, MET,
  RGA, PRU, AFL, HMN, CNO, AGO); first reported link is the failed Blue Owl sale; no insurer has said anything.
  (3) Who must ask for money pays: GameStop filed to sell up to 600m shares on 504.9m outstanding, partly for
  its eBay bid (case d17e4ba9, first-hand); RH net debt $2,276m, 4.6x EBITDA, about 1.4x market value, loans due
  Oct 20, 2028, exploring borrowing against real estate. (4) Household, part six: RH's letter ties its slowdown
  to mortgage rates going mid-6% to mid-7% (the press misread its home-sales figures, -8.8% Oct and -14.7% Nov,
  as RH's demand); Costco comps +7.7% ex petrol and currency, EPS $5.66 with $0.73 of one-offs, members
  stocking up after November outages. (5) Principal's outage on the record: McCormick's and First Community's
  8-Ks name Principal (suspicious activity Dec 2, systems offline Dec 3), American Express and Casey's filed the
  same without naming it; Principal has filed nothing (case 057fb29e, 2 of 3 parts on record). (6) Deals: Vanda
  +31.6%, Bausch -7.7%, no filings; FDA date Sat Dec 12; Viking +15.6% on an unconfirmed rumour. Unexplained:
  Xerox -17.3%, Community Health +17.3%, Icahn Enterprises +13.6%, GeneDx -16.5% (its 8-K came after the
  close). No calls. MBX call judged right: desk 5 of 5, 2 open (NUS, MOD on Dec 16). Shutdown deadline: midnight
  Fri Dec 11. Explorer Version 49.
  Housekeeping: the disk filled during the watch (the price cache keeps one stale Yahoo chart copy per symbol
  per day, about 0.4 GB a day). Freed 5.5 GB by deleting chart cache entries older than three days in
  `var/cache` (regenerable), pip's cache and old scratch arrays. A permanent fix is a code change: ask first.
- Thu 2026-12-10, midday (read 17:37Z): a market-wide fall and rising fear both flagged. S&P 500 -2.1%, Nasdaq
  100 -2.2%, Russell 2000 -2.2%, VIX +15.0%; dollar +0.7%, bitcoin -5.7%, gold -1.4%, 10-year yield -0.02 pt.
  7 of 2,443 outside their 9-in-10 range, 131 outside 2-in-3. Not the inflation report (as expected) and not long
  rates: a squeeze on borrowing. Three cases in four days: Brighthouse's buyer could not fund (Mon, its release),
  Methode's lenders cut its line $375m to $350m on Dec 8 (its 10-Q; case 1edd06a1, first-hand), Nscale paused a
  $45bn data centre (Wed, press). Nvidia's 10-Q: $118.0bn of guarantees, $105.0bn behind an OpenAI affiliate's
  leases; nothing paid. Life insurers -4.5% and private lenders about -4% with no stated cause (the credit link is
  my inference). Debt decides who is hit: Methode -55.1% (debt $309.5m, market value now about half of it; a
  top-five customer leaves Dec 31), CrossAmerica -18.2% (payout cut 24%), Coty -12.3% (Goldman Sell, debt 3.4x),
  Matthews +19.5% (Tesla pays in full). Vanda's board rejected Bausch's $7.00 and adopted a rights plan: +32.7%,
  about 18% under the proposal; FDA decision due by Sat Dec 12. Oxford reversed from -19% to +1.8%, no reason
  given; Hooker -9.9% on 'sluggish' demand. No calls. Explorer Version 48.
- Thu 2026-12-10, before the open (read 13:30Z, the minute the inflation report came out): S&P 500 -0.6%, Nasdaq
  100 -0.8%, Russell 2000 -0.6%. November consumer prices as expected (press, Stock Analysis; the bureau's page
  refuses readers): 3.7% over twelve months, -0.1% in the month on gasoline, core 2.9% (2.6% in September).
  Themes: (1) reported: Nscale paused a $45bn West Virginia data-centre project, financing 'not yet secured';
  CoreWeave, Iren, Applied Digital -2% to -3%, Nvidia flat, Broadcom +2.3%; my inference that the Fed's rise
  reaches the AI build-out through its borrowing. (2) Household extras, part four: Birkenstock about -18% (weak
  U.S. demand, excess inventory; press), Oxford -19.0% held (adjusted EPS now $0.80-$1.00 against $2.11; its
  $2.80 yearly dividend is about three times that), Goldman cut Target to Sell (apparel and home). (3) Bausch
  Health went public with a non-binding $7.00 cash proposal for Vanda first made Nov 30 (case 1f3fd3b2, press
  only; Vanda +40.3%, about 13% under it; FDA date Dec 12 is for a psoriasis drug). Considered a call on Vanda
  and made none (about 4 in 10 against the scan's 1 in 3). (4) inferred: Uranium Royalty (226.7m of 380.7m
  shares registered for resale; S-1 of Oct 1 amended Dec 9; lock-up to about Jan 23, 2027) and ChronoScale
  (100.6m shares registered Dec 4) both fell on Wednesday with no news. Singles: Methode -30.8% (shares now
  worth less than its long-term debt; no 8-K since mid-September mentions the departing customer), Ciena -6.8%
  (revenue +33%, year raised to $8.6bn, $5bn buyback, but an inventory charge), Adobe -6.2% alone (security
  names steady), Matthews +9.1% (settled with Tesla), Coty -7.4% (Goldman to Sell), Forward Industries
  (borrowed $109.8m against SOL). Strays: MGE Energy's late print and Norfolk Southern's +5.5%. No new call.
  Explorer Version 47.

- Wed 2026-12-09: S&P 500 +0.1%, Nasdaq 100 +0.6%, Russell 2000 +0.7% at the close (the bank's bars). The Fed
  raised a quarter point to 4 to 4-1/4 percent; its median for the end of 2027 went to 4.6% from 4.1% (two more
  rises), then 4.1% in 2028 (the Fed's pages, read; quoted in the note's `read`). The market took it calmly. The
  day: Chewy +28.2% (beat, kept its year) against Petco -24.3% (the cut held), Lululemon +3.7%, Campbell's -4.3%.
  Two cash takeovers on record: Modexus by Samsung ($267.35; case bcc85b1e first-hand once the 8-K came) +22.7%,
  Nu Skin by a private group ($5.30; case c7483844 first-hand) +42.9%; calls recorded at midday that each moves
  under 5% by Dec 16 (chance of a 5% move 0.07 and 0.06). Micron +11.1% (larger buyback took effect), Photronics
  -22.9% (its call: memory shortages weigh on cheap electronics), Brady -6.9%. Software and security fell into
  the close: Microsoft -4.0% (press: the EU named Azure a cloud gatekeeper; on record, case d757991e, but the page
  is dated Dec 8 and names AWS too, and Amazon ended -0.7%), Adobe -5.7%, Cloudflare -7.0%, SailPoint -8.6%,
  Rapid7 -12.9%. MBX +64.1% on its obesity trial, then filed to sell $400m of shares the same evening (-1.0%
  after hours); the Tuesday call (15% either way by Thursday's close) stands about 34% above its start.
  ChronoScale -18.0% and Chaince Digital -12.6% with nothing filed. After the close: Broadcom (revenue +97%, AI
  chips +245%, guides +100%; +2.7%), Adobe (guides recurring revenue +3% from 9.5%; -3.7%), Vail (pass units
  -12%, year kept; flat), Nvidia's late 10-Q (controls 'not effective', material weaknesses; +1.2%), Nu Skin's
  merger agreement (no shopping period, fee $10.9m, end date Sept 10, 2027). Outside their 9-in-10 range after
  hours: Methode -28.1% (inflation, Egypt freight, and its guidance leaves out a top-five car customer that
  leaves Dec 31, 5-10% of sales), Oxford -18.8% (cut its year; weak through the holiday start), Daktronics -12.8%
  (half its loss is one-off charges; components about $4m), Frequency Electronics +22.3% (revenue +35%), MGE
  Energy +5.6% (one late print, no news). Corrections I made to my own midday reading: a stock that has already
  fallen is not safe from a cut (Oxford); the move follows what is promised for the year, not the weak number
  (Vail). No new call. Scan: 2,444 stocks, 93 left out; score at 17 judged scans 66.0% and 90.6%. Desk calls 4 of
  4 right, 3 open, Brier 0.312, says nothing yet. Explorer Version 46. Open: inflation Thursday, Ciena before the open, Costco and
  Planet Labs after Thursday's close, the House hearing on Nvidia, Micron reported as due Dec 17. (The before-open
  and midday notes are in `research/desk/2026-12-08/`.)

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
- **Chip bill S. 6088, the latest (Sun 2026-12-27, 22:25Z; replaces "he will sign"):** the President posted that he will not sign it and
  will let it move forward; no veto; AP: law on Jan 1 without his signature (case c9f34862, press only; look for the President's own
  statement, then the public law number). China had promised countermeasures. Read it first at Monday's check before the open.
- News comes from the weekday checks (three a day) and from asking; no check runs at weekends.
- **The rebuild and the four free sets are DONE (2026-12-28; asked for as "Rebuild company data" and "load the four free sets after the
  releases").** Counted in the bank for the 2,537 companies of the four universes:
  - accounts 2,536 (missing: FOTB); earnings releases 104,720 of 2,508 companies (TSSI's 2013 release is gone from the SEC's site);
  - promises 19,836 of 1,017 companies (19,547 of 1,016 before the reset); report-day episodes 107,127 (107,583 before);
  - prospectuses 13,458 of 1,673 companies (one not read); insider trades 1,055,180 of 2,517 companies, 2010q4 to now;
  - FDA dates 1,049 decisions of 354 companies (1,045 of 350 before);
  - customers: 13,969 annual reports of 2,535 companies (12,175 of them of the 741 research companies, every year since 2010); 210 name a
    known customer in the latest report (63 of the 741; 62 before); 2,558 dated links to listed customers.
  - `python -m brain check` after it all: 0 errors, 33 warnings (all old prices of companies that stopped trading).
  - How: 34 companies that left the SEC's ticker list are read by company number; everything resumes; the SEC's speed limit sets the pace.
- **Gap 1, prices of companies that are gone (found 2026-12-28):** 36 companies have releases older than their stored prices; about 30 were
  bought or delisted (ROKU, KVUE, WBD, AES, TECH ...) and Yahoo stopped serving their history, so the reset lost it. The free DoltHub closes
  (`var/free/prices.npz`) reach back to the first release for 28 of the 36 (1,187 of 1,466 releases). They are raw closes from another
  source: they need split adjusting and a check against Yahoo before use. Not done; proposed.
- **Gap 2, filing lists cut short (there before the reset too):** the bank keeps the latest page of each company's SEC filing list (about
  1,000 filings). At 1,262 companies about 24,700 quarterly and annual reports since 2011 were filed before the list starts (JPM from Dec
  2025, META from July 2024, MSFT from Oct 2020), so about as many earnings releases were never listed or read. An estimate from the
  accounts' filing dates, not a count of releases. Way in: `customers.older_reports` does it for annual reports; the same for 8-Ks with
  item 2.02, never `sec.filings_for(all_pages=True)` over a universe. Every finished test ran without them. Not done; proposed.
