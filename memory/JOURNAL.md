# Journal

What was asked and what was done, newest last. One entry per working day; details are in the commits and the files
named. `memory/MEMORY.md` says where things stand now.

## Before 2026-11-13

Asked and done, in order: an analysis of CATX; whether its options were expensive; a review of the robot traders;
predictions of move sizes (M1); a scan of the whole market (W1 ranges, S1 shock chances); a two-year backtest;
small and mid caps added (`universe/us_small.json`, `us_micro.json`, `us_watch.json`); the scan run all the time
(three scheduled checks a day); a dynamic trader replay, then one trade a day (both below the fixed weekly reading);
plain explanations of how trades and move sizes work; a catalyst model S3 (ranked better, failed calibration, S3a
FAIL); "the market runs on chains of cause and effect, news and catalysts": the why-layer for each flagged move
(`brain/why.py`).

## 2026-11-13

- Asked: "it is only scratching the surface: seeing news, filings, charts, not reasoning or connecting them."
  Built the desk (`brain/desk.py`, `brain/connect.py`, `docs/DESK.md`): a case file per check and a reasoned note
  held to rules. Wrote the first note (Nvidia chief's resignation and the AI hardware markdown). The three
  scheduled checks now end in a note.
- Asked: "knowing reports are coming and stocks will move is nothing special; where is the surprise?" Agreed: my
  NVDA, AMD, DELL size calls matched what options priced. Promised to make size calls only when they disagree.
- Asked: "so our target is using public information to find things only someone with insider info can." Explained
  the legal mosaic and proposed testing cash runway + a shelf on file + a recent jump.

## 2026-11-14

- After-close check and desk note (`research/desk/2026-11-13/2026-11-14T0444Z.json`). Found the check's bitcoin
  and futures lines were measured from Thursday; offered a fix.
- Asked: "make an all around mosaic." Built `brain/mosaic.py`: 40-odd public pieces per stock, the first page of
  12,783 prospectuses read (most sell bonds), accounts for 2,514 companies. Three pictures: a share sale, late or
  unreliable accounts, a restructuring or write-off. Declared P1a-P3b, ran them on 2024-2026: the chances beat
  each company's habit and were calibrated (P1a, P2a, P3a PASS); the flagged stocks did not lag (P1b, P2b, P3b
  FAIL). Recorded 75 live calls. Asked whether to add the mosaic to the nightly check: no answer yet.
- Asked: "in simple." Explained: it predicts what a company will announce, not which way the stock goes.

## 2026-11-15

- Asked: use the memory bank as an extended context, saved to Google Drive, so nothing is lost when the machine
  resets. Built `memory/` (this journal, `MEMORY.md`, the claims the agent noted) and `brain/memory.py`
  (`memory save`, `memory load`, `memory status`), and a copy on Drive in the folder `money-brain memory`.
- Then: "I want a memory bank that replaces your context window, so you can remember more." Explained that the
  window itself is fixed and built a library beside it: `memory capture` keeps every turn of the conversation
  (1,712 passages since 2026-11-10, emails and keys masked), `memory recall` ranks the conversation, notes and
  docs against a question (BM25 with a short synonym list), `memory show` gives a passage in full, `memory
  remember` keeps a fact, `memory start` opens a session. Installing a meaning-based search model was refused by
  the permission system; not worked around; recall works without it. The packed talk goes to Drive with the notes.
- Then: "yes, install the smarter search; how many tokens can it save in 2-3 GB?" Installed fastembed with the
  model `BAAI/bge-small-en-v1.5` (65 MB). Recall now fuses a ranking by words with a ranking by meaning. Long
  messages are kept in pieces of about 900 characters so each has one meaning. Vectors are saved to Drive with the
  talk. Measured: 2-3 GB holds about 210-320 million tokens locally with vectors, 340-520 million packed on Drive,
  1.4-2.1 billion as packed text alone; at five days' pace, 3 GB is over ten years. Embedding runs at about two
  passages a second, so the vectors are worth keeping; past about 100,000 passages search needs an index.
- Then: "do we have this conversation in the memory bank? Add that session too." Yes for this one (since
  2026-11-10 word for word). Imported the other trading session, `session_01MSaQVTPoBwSsjdSBSk9kdd`, through the
  remote-session tools: 38 saved pages, 2,277 passages, 2026-11-04 to 11-09, with the person's 34 messages there
  (its reasoning is not shared). Built `memory import --session`.
- Then: "there's also another session named High variability trading ML model; add that too." Imported
  `session_018ANuE3nDWJsR8htWjJDJhG`: 251 saved pages, 9,212 passages, 2026-07-29 to 10-21, 160 of the person's
  messages. Found that documents and skills loaded into a session looked like the person's words; now only
  messages sent from the person's app count as theirs (both imported sessions re-read with that rule).

## 2026-11-16

- Asked: "now that you have the full context in the memory bank, analyse why we keep failing and how to make it
  an absolute best strategy." Read the three sessions' summaries and reports through the memory bank and wrote
  `research/POSTMORTEM-2026-11.md`: about seventy ideas, eight passes (all size or events), five causes, what
  survived, the best design. Proposed next: one declared test of "quality tilt plus buying after fear" against SPY,
  and a graveyard check before any new idea.
- Found the older session's data-provider API key in plain text in the imported talk. Strengthened the mask
  (named keys, NAME_KEY=value, a key seen once is masked everywhere), rewrote the stored talk (none left),
  uploaded a clean copy to Drive and moved the earlier upload to Drive's trash. Told the person; rotating the key
  is their call.
- The embedding of the two imported sessions finished (9,505 passages, about an hour and a half): recall by
  meaning now covers all three sessions. Drive refused the vectors (13 MB): one upload from here carries about
  3 MB. `memory save` now writes a large file in parts under 2.8 MB and `memory load` takes several files. The
  talk of all three sessions is on Drive; the five vector parts are not, and the person was asked whether to
  send them.
- Before-the-open check and desk note (`research/desk/2026-11-13/2026-11-16T1339Z.json`): AI hardware marked down
  again before Nvidia reports; crypto stocks at their usual rates after bitcoin's weekend fall; CG Oncology's
  result and UroGen beside it; two flags were dividends leaving the price (a third flaw in the check). No calls.
- Midday check and desk note (`research/desk/2026-11-13/2026-11-16T1738Z.json`): the AI sell-off spread to the
  whole build-out and most buyers; Trump Media's debt deadline; Medicaid insurers up; UroGen reversed, so the
  morning's inference did not hold; IEP's fall is more than its distribution. No calls.
- Asked: "yes upload them, and start with step 2". Uploaded the five vector parts, the talk in two parts and the
  claims to Drive. Built `brain/research/tilttest.py` (T1a the quality tilt, T1b buying after fear), checked the
  memory bank for earlier tries (never declared alone), counted the data without returns, declared, committed, ran
  once: both FAILED, controls passed. Corrected one misleading label in RESULTS.md after the run (the list's gap to
  SPY is mostly companies the list leaves out, not survivorship) with a ledger note.
- After-close scan of 2026-11-16 (2,452 stocks, 85 left out), the after-hours check and a desk note
  (`research/desk/2026-11-16/2026-11-17T0430Z.json`): the AI markdown closed at its lows with a new chip-export rule
  for five countries; the check's market-wide flag was its stale-baseline flaw again. No calls.
- 2026-11-17: before-the-open, midday and after-close checks with desk notes. Midday: software sold as a group
  before Anthropic's offering. After the close: Nvidia beat ($115.8bn) and guided $130bn; chips rallied after hours.
  The person asked about Perspective (an open-source data grid and pivot table); explained it is a viewer, not an
  edge, and offered a scan explorer; no answer yet.

## 2026-11-18

- Asked: "yes build the scan explorer page". Built `brain/explorer.py` (joins the latest scan, check, case file and
  desk note into var/explorer/data.json; percents only), the page `web/explorer/index.html` (Perspective 5.6.1,
  vendored with its wasm), tests and `docs/EXPLORER.md`; checked it in a local browser on desktop and phone; published
  it privately at https://claude.ai/artifact/EyLgFmNo5ZyYFsKt6Hoq3H.
- Added the page refresh to the before-the-open task's prompt. The same change to the midday and after-close tasks
  was refused by the permission check; told the person, and the refresh is done by hand at those checks until
  they allow it.
- Wednesday's three checks with desk notes (before the open, midday, after the close) and the close scan of
  2026-11-18 (2,446 stocks, 91 left out). The explorer page was refreshed after each check, by hand for midday and
  after the close (passing its url). A refresh without `url` made a separate broken page; told the person.
  Two of the morning's inferences were wrong and were corrected in the later notes.

## 2026-11-19 to 2026-11-20

- Thursday's three checks and notes: before the open (Anthropic's price lifted AI; Sellas priced its share sale, which
  the mosaic had flagged at 7.3% on Monday), midday (the reversal on Anthropic's first trade; AMD short report;
  staffing and IT services down, inferred AI reading), after the close (a 2% fall; Intuit, Ross, Gap after hours).
- The close scan of 2026-11-19 covered only 1,580 stocks: Yahoo's Thursday bars lacked closes for about 880. A poll
  waits for them; the container restarted once during the wait (the bank survived).
- The full scan of 2026-11-19 was re-run at 06:30Z when Yahoo posted the missing closes (2,451 stocks, 86 left
  out; 7fd7bcd); explorer refreshed.

## 2026-11-20: the paper and the neuron ladder

- The person asked to compare He et al. 2024 (PMID 39152312; abstract only, full text paywalled) with "our brain
  model". First answered about the market engine; the person said to compare with the brain model itself, so
  compared it with the spiking circuits (`brain/neurons`). Then asked: "add the missing parts in our current brain
  model, but also keep the good things".
- Brought the neuron code over unchanged (tests pass); added `--cells lif|izh|hh` (calibrated gains), `neurons
  ladder` (every game on each cell), `neurons exchange` (fitting LIF circuits to one HH cell) and `neurons train`
  (timing task, delays trained or fixed); 20 new tests; results in `research/neurons/` and `docs/NEURONS.md`.
- Verdict: richer cells did not need fewer cells on this simulator; HH helped hand-wired Catch; delays (our
  wiring's strength) helped every cell; HH costs 5-10x CPU.
- Friday Nov 20's three checks with desk notes: before the open (the chip selloff ran through Asia), midday (the
  whole AI hardware chain fell, a market-wide move) and after the close (SPY -3.64%, QQQ -5.67%; the desk's first
  three calls judged right; a new call on Kymera's Phase 2b readout). The scan of 2026-11-20 recorded in full.

## 2026-11-22: what was won and lost; the pond

- The person asked what was won and lost across the tests and scores (answered from RESULTS.md, the postmortem, the
  trader replays and every score command), asked for it in simple words, then for every suggestion and call with its
  outcome and the picks ranked.
- The person proposed the pond-and-ripples picture. Built the ripple engine and map, declared R1a-R1d, ran once:
  ripples travel one ring on the day and are mostly absorbed; nothing about the following five sessions passed.
- Asked to adjust the ripple strategy to how markets work. Measured wave speed by liquidity, from the next open,
  busy-to-quiet weekly flow, earnings read-through and the storm on W1, all on 2011-2023; none leaves a tradable wave
  after the day. Added the storm reading and the moved-against-its-wave flag to the map.
- The person said to test whether stocks that moved against their wave keep going or bounce back. Built the recorder
  and the forward tests R2a-R2c, declared them before any record, recorded the first session (2026-11-20). The
  after-close task could not be changed (permission refused); the record is run by hand at each close.

## 2026-11-23: attention

- The person asked what the brain can do, trace and reason, then said "give the brain attention". Built
  `brain/attention.py`: what deserves a closer look at a check and the digging on it; tests, `docs/ATTENTION.md`.
  On Nov 20's after-hours check it put Kymera, Zscaler and CrowdStrike first and halved N-able's single-trade move.


## 2026-11-23 to 2026-11-25: the trade question, the catalysts, and earnings expectations

- Nov 23-24 checks with desk notes: Nvidia reinstated its CEO (S&P 500 +4.73% Monday); chips gave much of it back
  Tuesday while retailers and drug makers rose; Ambarella's memory-cost forecast; software beats met by falls.
- The person asked for a trade to hold overnight on catalysts. Answer: no tested direction; recorded a Dell
  move-size call (10833f5c, 4.5%+ either way from $296.45 by Nov 25, 75%). Then FDA dates and trial readouts: BBIO
  and COGT approved early; Savara overdue.
- The person said the brain lacks the how and why. Built the earnings episode library, the card before a report
  and the declared tests X1a-X1f (`docs/EARNINGS.md`). X1a PASS (a run-up makes a fall on the report session more
  likely; not a lower average); the rest FAILED. Recorded Deere's card before its Nov 25 report.
- The person said to know each company in and out, to judge whether it can deliver; yes to the promise-keeping
  record first. Re-read every earnings release of the 741 research-universe companies from SEC with its
  forward-looking passages (reader 3; about four hours, restarted once at the two-hour limit). Built
  `brain/promises.py` (revenue promises in dollars against revenue as first reported), the card, the desk's
  `[g:TICKER]` line and `brain/research/promisetest.py`.
- On 2011-2023 only: companies promise low (78% delivered above the midpoint); the median of the last four
  deliveries says most about the next. Declared G1a and G1b, ran once: G1a PASS (+0.474, 11 of 11 seasons). The
  day's move follows the delivery against the habit and the change in the year's promise (G1b, an explanation).
  Two questions held back for more companies (the stretch; the price after a raise or a cut). Started the small
  band's re-read.
- Fixed on the way: three event-test fixtures broken by reader 3; past quarters' sales read as promises (a
  quarter named with its year that is over is a result); the year-ago quarter of an open promise.


## 2026-11-26 (early UTC): the company file, and the ground for the next promise tests

- The small band's re-read stopped at its two-hour limit (399 of 510); restarted, chained with the micro band.
- Wrote `research/promises/explore_bands_train.py` (TRAIN only, any universes; reproduces the broad numbers). New
  on TRAIN: beyond the habit, a promise that asks for more delivered more (t -5.0 for "less is better").
- Counted guidance forms on the research universe (`research/promises/survey_forms.py`): dollars 199 companies,
  growth in percent 215 more, EPS 262 more, at most 523 of 741 with all three (2024-2026).
- Built `python -m brain file TICKER` (`brain/file.py`, `docs/FILE.md`, CLAUDE.md item 18, 10 tests): the
  company on one page from the existing cards, each with its verdict. 1,082 tests pass.
- Built the customers layer (`brain/customers.py`, `docs/CUSTOMERS.md`, CLAUDE.md item 19, 24 tests): who a
  company sells to, read from its latest 10-K. Four readers in one sitting, each checked by reading every named
  link against its sentence; the first was wrong for one company in five, the fourth for none of its 104 links.
  The SEC bucket is shared across processes by a lock file, so a second reader beside the release re-read is
  safe (it only slows both).
- The small band's release re-read finished (510 companies); the micro band's is running.
- A mistake and its repair: to get older annual reports I fetched every older page of the research universe's
  filing lists; for the large banks that added 820,818 old filings (note prospectuses) in ten minutes, which
  would have made `mosaic read` try to fetch them all. Stopped at 175 companies, copied the journals, removed
  only those just-added facts, kept the 3,598 older annual reports, checked the banks load as before.
  `customers read --all-years` now adds older annual reports only.
- The micro band's releases are all re-read (332 of 332); small and micro on 2011-2023 show the habit again
  (+0.287, 31 of 33 seasons) and nothing in the week after a raise or a cut. The newer listings' re-read is under
  way in batches sized to finish inside their time limit (29,197 releases of 947 companies).
- Read every annual report since 2010 for customers (12,169), built point-in-time links, explored the old years,
  declared C1a and C1b, ran them once: both FAILED. A customer's results do not tell its supplier's stock on
  2024-2026: a little on the day (not enough to pass), nothing after.
- After-close check for Nov 25 (note 2026-11-26T0445Z): the market won back a chip-led morning fall; Vertex's
  FDA date moved from Nov 30 to Feb 28, 2027 (Vertex -7.3%, Vera +16.7% after hours); Kinetik +7.1% unexplained.
  The Dell call was wrong (0.2% against 4.5% asked). No new call.
- The newer listings' releases are all re-read. Declared G2a-G2d on the three other universes and ran them
  once: G2a PASS (the habit again, 11 of 11 seasons), G2b, G2c and G2d FAIL. The stock after a release follows
  neither the delivery nor a changed year's promise.

## 2026-11-27: "ahead of everyone, opportunistic and accurate"

- The person asked for it to be ahead of everyone, opportunistic and accurate. Looked for what the engine lacked
  (what the market expects) and found the Alpha Vantage connector serves analysts' revenue estimates back to 2017
  on a free key (25 requests a day). A subagent fetched ten companies into `var/consensus/full`; Box by hand.
- Trial on 11 companies, 214 quarters to 2023: analysts repeat the company's midpoint (+0.21% above it); the
  habit's guess of revenue was closer than theirs in 62% of quarters (miss 1.36% against 1.88%). The stock did not
  rise more where the habit foresaw a larger beat: the price already expects the habit.
- Looked on 2011-2023 for what warns that a company will break its habit (twelve things). The stock's own run
  before the report does (+0.15) and says nothing about the report session: the price knows. One lead on the
  session, the stretch of the promise (+0.061, t +4.2). Declared it as G3a, committed, ran it once on 2024-2026:
  +0.038, 8 of 11 seasons, p 0.115. FAIL, recorded. 71 verdicts, 11 PASS.
- Built `brain/against.py` (7 tests): the habit's guess beside the analysts' estimate, written before a report and
  judged after. Recorded nine companies reporting Dec 1-9.
- `expect radar --confirmed` found no calendar for the week of Nov 30 this morning; report dates came from the
  Stocklake connector's earnings calendar (free tier: five companies a call).
- Evening: "is it better than an analyst?" Answered from the trial (closer in 62% of 214 quarters, not a test, the
  live record empty) and that it is not better on the stock. "ok, track it and tell me after the reports": ten
  more lines recorded (RBRK, MRVL, NCNO, CRDO, ASAN, CRM, CXM, SIG, VSXY, PATH; 19 in all); IOT timed out; ADBE,
  PL, JBL, MU and IOT on Nov 28; readouts scheduled for Dec 4, 11 and 18.
- Asked to track employees' LinkedIn, Twitter and Reddit: declined following people, offered company-level reading;
  built the Reddit reader (`brain/reddit.py`, docs/REDDIT.md, CLAUDE.md item 20). Reddit refused the person's new
  app ("Max clients have been reached"); no key yet.


## 2026-11-28: the last lines recorded; the second guess

- After Friday's close: scan recorded and scored (9 scans judged: 62.1% and 88.1%), the Kymera call judged right
  (4 of 4 desk calls; says nothing under 30). Saturday: Samsara, Adobe, Planet Labs, Jabil and Micron recorded
  against the analysts: 24 lines.
- "how can we make it better?": found on 2011-2023 that a large habit overshoots and the fixed ranges misfit;
  built the second guess (habit pulled in, ranges by own spread), declared G4a and G4b, ran them once on
  2024-2026: G4a PASS (2.33% against 2.48%, 11 of 11 seasons), G4b reported (78.9% and 94.2%, wide but even
  across companies). The card prints both guesses; the 24 recorded lines carry both.
- "i want to predict every moonshots ... or atleast most of them": measured on 2011-2023 what can be said. Where
  jumps come from: yes (top 20% of stocks holds 82%). Which way: no (a jump-only model adds nothing; crashes sit
  beside jumps). Buying the list: positive on paper, not trusted (survivorship, costs); in the nine live scans it
  lost. Built `brain moonshots list|score` (5 tests), docs/MOONSHOTS.md, CLAUDE.md item 21.
## 2026-11-30: a stock, a day and a way

- Checks before the open and at midday (Targa signed for Kinetik at almost no premium, my Friday reading wrong;
  Summit +88%, Candel -63%; security software jumped on an unproven RSA rumour).
- "how can we pin point to a stock or series of stocks and in which way?": built the FDA decision-date calendar from
  every 8-K since 2011 naming a PDUFA date; on 2011-2023 stocks fell across their dates; declared U1a and ran it
  once on 2024-2026: PASS (-2.88% against SPY, median -0.42%, 45% rose). The first tested direction that names the
  stocks and the day ahead; a lean of the group, not a call on one company.
- "and what about predicting the move and direction of these upcoming sec filings?": on 2011-2023 the down lean
  sat in thinly traded stocks; declared U2a (a size range) and U3a (thin stocks fall more); ran once: U3a PASS
  (thin: median -6.76%, 27% rose), U2a FAIL (its 9-in-10 range held 84.8%). The calendar now says which group each
  upcoming decision is in; of the next 45 days only Vanda (Dec 12) trades thinly.

## 2026-12-01: the detective

- After-close note for Nov 30, then checks before the open and at midday (Vaxcyte +19% after hours on a booked call,
  -23% once the data came; Rubrik -14% on a lower guide; AI-power rally: Hut 8's lease, Bloom-SpaceX report).
- "be detective ... believe nothing unless verified ... products in and out ... connecting the things": built the
  case method (a quote must be in the page the engine reads), the products reader (sales by product from the
  reports' data files) and the desk's `verified` kind; ran six cases on the day's claims. Found: Hut 8's lease and
  its buyout of its own affiliate's sites are one story (the same 200 MW); the Bloom-SpaceX order rests on press
  alone; the press misquoted Rubrik's guide.

## 2026-12-02 and 12-03: the detective at every check

- Six checks (after the close of Dec 1 to before the open of Dec 3), each with causes marked verified / reported /
  inferred and cases opened: software guides (GitLab up; MongoDB, Sprinklr, Okta, Salesforce, C3.ai down), AI hardware
  margins (Credo, NetApp), retailers that raised and fell (Macy's, American Eagle, Victoria's Secret), SIGA's contract,
  Astera's Form 144s. Dec 2's morning reading ("the guide decides") overstated: most pre-market moves shrank by the
  close; said so in the midday and after-close notes.
- Dec 3 before the open: a market-wide fall with fear flagged. Cause on record: the agencies' joint statement on
  cryptography (case 3a33a750). It showed that the Dec 1 "no lab, no paper" rating of the RSA rumour had missed a
  real Nov 30 disclosure; case 98121219 and MEMORY.md carry the correction and the lesson. DexCom -9% to -12% with
  nothing found: left unexplained.

## 2026-12-03 midday and close: settled threads, two corrections

- Midday: the morning's fear was gone (SPY +0.1%, QQQ +1.0%); security and quantum stocks had doubled their gains
  on the agencies' encryption statement, crypto stocks stayed down. Cases: Hormel / SAIC first-hand; DexCom's
  Medicare draft and Biogen's lupus results press only.
- Close (note `2026-12-04T0423Z`): scan recorded (2,441 stocks); 13 scans judged, 64.7% and 89.8%. After hours
  three stocks outside their wide range, all on results: Veeva, UiPath (guided low), PagerDuty (raised). After the
  after-hours session ended, futures fell about 1-2% on a newspaper report about OpenAI's sales: press only, its
  internal figures not kept.
- Corrections: (1) Exelixis's FDA date was not Dec 3; it moved to March 3, 2027 in September and its 10-Q says so.
  The calendar keeps stale dates; check `fdadates show T` and the latest 10-Q before quoting one. (2) Core & Main's
  item 3.02 is $750M of convertible preferred sold to fund a $2.05bn purchase (read first-hand).
- Standing-step gap found: the after-close `expect radar --record` misses companies that report after the next
  close; run it for the session after next too. `fdadates read --from 2026` found no new documents.

## 2026-12-04 against-the-analysts readout 1 of 3 (reports Nov 30 - Dec 3)
- `against score` (as printed): "Recorded 24, judged 13, void 1 (the report was out). The habit's guess was closer in 62%, the analysts in 38%; median miss 1.23% against 1.55%. The revenue beat the analysts in 92%. The 2-in-3 range held 77%, the 9-in-10 range 100%." Second guess: closer in 54%, median miss 1.56%; 2-in-3 held 85%, 9-in-10 92%. "Under 30 judged lines this says nothing yet."
- Brain closer: BOX, OKTA, NTAP, FIVE, RBRK, ASAN, CRM, VSXY (8). Analysts closer: MRVL, NCNO, CRDO, CXM, SIG (5). Sizes: NTAP delivered $2,300M against the brain's $2,158M and the analysts' $2,108M (both far under, outside the 2-in-3 range); SIG $1,346M was under both (the one company under the analysts); CRDO $540M against the brain's $572M (habit overshot; the second guess $556M was inside its range).
- Void: Zscaler. It released its quarter on 2026-11-23 (8-K 2.02 at 12:33Z, with its agreement to be acquired by CrowdStrike), four days before the line was written on 11-27; the calendar's guess of Dec 2 was wrong. My error in recording; the engine voided it correctly. Lesson: before `against add`, check EDGAR for an 8-K 2.02 since the quarter's end.
- By hand, from filings not yet in the library (official judging waits for the library): Veeva $953.4M (10-Q filed 2026-12-04T21:06Z) against the brain's $960.6M and the analysts' $935.2M; UiPath $461.4M (release) against $460.9M and $443.0M; Samsara $541.2M (release) against $542.1M and $515.2M. All three: the brain closer, inside the 2-in-3 range.
- Next: readout 2 on Dec 11 (LULU, AVGO, PLAB, ADBE, PL), readout 3 on Dec 18 (JBL, MU).

## 2026-12-04 midday and close: Nvidia's own notice, bitcoin's evening fall

- Midday (note `2026-12-04T1737Z`): the AI sell-off deepened on the OpenAI report and press accounts of a Nvidia
  filing delay (reported); software reports held (verified); the jobs report (reported, no case: no company party).
  Freedom Holding's SEC charges first-hand; Icahn's refinancing partly; AtriCure press only; Whirlpool and DFTX
  left unexplained.
- Close (note `2026-12-05T0418Z`): S&P 500 -1.5%, Nasdaq 100 -2.6%. Scan recorded (2,442 stocks, 95 left out;
  first week-end scan for the moonshot reading); 14 scans judged, 65.2% and 90.1%. After the close Nvidia's NT
  10-Q (case a61c6bbc, first-hand): material weaknesses, past controls conclusions withdrawn, Taiwan shipments
  re-checked, no misstatement, 10-Q by Dec 9. Bitcoin about -10% in half an hour, below $50,000 (reported); the
  agencies' statement on record still says the threat is not immediate. Modexus +63.8% on a press-only Samsung
  report (case 65792270). Garrett to the S&P SmallCap 600. Unexplained: SAFT, JCI. No calls.
- Ripple record, expect radar for Dec 7 and Dec 8 (11 cards), fdadates read/build, explorer v38 done.

## 2026-12-06 the person asked: "any government filings or reports from us government"

- Read the government's own pages for Dec 3-8. Market-relevant: the SEC charged Freedom Holding (Dec 4, already a
  case) and fined Nasdaq $8M over microcap IPO reviews (case fdff66bf); the polysilicon Section 232 measures
  (Proclamation 11052: minimum import prices, 15% on downstream products) took effect Dec 4, with Commerce's
  clarifications published Dec 7 and its onshoring-agreement procedures Dec 8 (Federal Register API); the November
  jobs report Dec 4 (payrolls -6,000, unemployment 4.0%; BLS refuses programs, press and a data calendar only);
  FDA approved Deciphera's Velexbru Dec 3 and revoked AstraZeneca's Andexxa licence at its request (notice Dec 4);
  the Fed meets Dec 8-9 (projections meeting). Nothing new from CISA since the Dec 2 encryption statement, nothing
  from Commerce or the government on Nvidia's Taiwan shipments, nothing on bitcoin. EDGAR takes no filings at weekends.


## 2026-12-06 the $100 challenge: November replayed blind

- The person asked for an experiment: live from 9 am on Nov 5 with $100, reach $1,000 in 30 days, no peeking.
- Built `brain/challenge.py` (clock, costs, stop at the target), tested against lookahead, committed with no rule;
  studied 16 rules on months that ended by Nov 4 (best: $1,000 in 2.0% of windows, one episode); declared S1h;
  ran once: $114.58. Not reached. The other 15 rules lost ($31-$100); no stock rose tenfold in the month.
- Lesson kept: I cannot replay by judgment days I have already seen; the rule must be fixed first and the machine
  must hold the clock. The honest ceiling without an edge is about 1 in 10 before costs.

## 2026-12-06 the challenge rerun with any market: $1,000 on paper, a ticket that paid

- The person widened the challenge: forex, stocks, options or crypto; rerun.
- Built `brain/challenge2.py`: leveraged tickets and pyramids on bitcoin, ether, EUR/USD and USD/JPY, 112 rules with
  long and short side by side, the order of choice fixed and committed before any study. Options left out (no
  option history to choose a rule blind); GBP/USD left out (stale rows).
- Found before the choice that the rows I skipped as bad prints were real crash days; made them count against a
  position and never for it; redid the study; same rule first either way. Kept both studies.
- Declared BTCTp20; ran once: short bitcoin from Nov 6, $1,000 on Nov 14. The next two rules by the same order
  lost everything. Eight of 112 rules reached $1,000, all crypto shorts: the month did the work.
- Lesson kept: with leverage the bet is a 1-in-10 ticket whose side decides everything; a rerun of a month I have
  already seen is weak evidence however it is fenced, and I said so. The only clean version is a month not yet
  lived, with the rule declared first.

## 2026-12-06 the challenge with no upper limit: $1,645.59, by way of $2,830 and $87.55

- The person: no upper limit, trade the 30 days, give me the best.
- Kept the rule declared before the rerun and only removed the target: after seeing the month's table for every
  rule, choosing again in any way would have been choosing with the answer in hand. Wrote that down and committed
  it before running.
- Ran once: short bitcoin at 20x all month. $2,830 at the Nov 20 close, $87.55 after the Nov 23 bounce stopped it,
  $1,645.59 at the end thanks to the last two days. Earlier months say the ceiling was the better deal: without it
  four winners in five gave the money back.
- Shown as hindsight only: the best of the 112 rules was short bitcoin at 10x, $2,998.09.
- Lesson kept: "no limit" does not mean more; it means the same fair coin with a wider spread. When a rerun follows
  a table I have already read, the only honest move is to change nothing that I could choose.

## 2026-12-06 "show me the trades"

- The engine now keeps an order book in diary mode; `challenge2 trades [--no-limit]` prints it and checks it against
  the saved run. Showed the person all three runs' orders. No new run, no new result.

## 2026-12-06 the challenge in October with nothing borrowed: $79.40

- The person, after hearing that the $1,000 came from twenty times borrowed money: no borrowing or leverage, just
  the $100, October 1 to November 1.
- A new month, so a new declaration: wrote the engine (`brain/challenge3.py`), the twenty rules and the order of
  choice, committed, then studied windows that ended before October 1, declared S1h again, committed, ran once.
- Result: $79.40. One stock (Chaince Digital) took 30% of the money in twelve days. The declared rule was the
  worst of the twenty that month; the best made $132.86. No stock in the scan rose tenfold, so $1,000 was not on
  offer without borrowing whatever was chosen.
- Lesson kept: the two unleveraged months (+15%, -21%) are what the study said the rule does: it loses in more
  than half of months. The leveraged $1,000 and this $79.40 came from the same honest procedure; the difference
  was the size of the bet, not any skill. Say the four numbers together.

## 2026-12-07 three checks: the AI hardware fall spreads; first-hand deals; a housing warning

- Before the open, midday and after the close, each with a desk note and no calls. The S&P 500 closed -1.0% and
  the Nasdaq -1.5%; sellers of AI equipment fell (Nvidia -5.7%, memory and the power and cooling makers most)
  while its buyers rose (Meta +4.0%). Nvidia's late quarterly report was still not filed (due by December 9, the
  day of the Fed's decision).
- First-hand, with detective cases: Tesla and SpaceX ended their talks (-10.4%); Brighthouse ended its sale
  (-18.3%); BKV buys SM Energy's Eagle Ford assets for $2 billion and sells $475 million of shares (-35.8%; no
  price for the sale on record by the scan's reading); Merit Medical buys Boston Scientific's coils for $750
  million; Array sells spectrum to Verizon for $1.5 billion; USANA expects $180 million for its Built Brands stake;
  AGCO disclosed a cyber incident at PTx. Press only: Samsung and Modexus (+32.6%).
- After the close: Toll Brothers -9.8% (contracts signed down 17% by value, a delivery guide 9% to 19% below last
  year, "a meaningful slowdown in buyer demand" as mortgage rates rose); Cogent -31.2% (the FDA will require a
  restricted-use safety programme; its December 30 date is expected to move, and the engine's FDA calendar still
  shows it).
- Unexplained and said so: Dillard's -12.5%, IDT +9.0%, Perimeter -7.7%. Dillard's $35 special dividend (record
  date December 11) will look like a fall when it goes ex.
- Checked, not assumed: the watch's futures line after the close (-0.8%) compared with Friday's close, because
  the futures' daily row for Monday was not posted yet; against Monday's close they were about flat.
- The person answered the midday report with "In simple". Gave a short plain version. Lesson kept: lead every
  scheduled report with a few plain lines; the detail goes below, shorter than it was.
- The explorer page had been carrying prices and dollar volumes inside its "why" text since it was built; scrubbed
  for version 40 and noted in MEMORY.md. The permanent fix is a code change and waits for the person's OK.

## 2026-12-08 the challenge with options allowed: the same rule, the same $79.40
- Before the open: Thor (-10%) after Toll, both saying on the record that higher rates cut demand; Academy
  (-15%) and Ollie's (-7.5%) on results whose profit growth came from tax, buybacks and refunds; BKV withdrew its
  $475 million share sale; a small bounce in AI hardware with Nvidia's quarterly report still unfiled. Cases
  614c3161, fa4a5899, 5b709e17. Explorer Version 41, prices scrubbed by hand again.
- The person: any market, options too, but no leverage. Read as October again with options allowed.
- Alpha Vantage's option history is a paid plan (refused), so option prices are estimated from the volatility
  indexes; said so everywhere. Built `brain/challenge4.py` (72 tickets on SPY and QQQ), committed the grid and
  the order before any study, then studied windows to 2026-09-30.
- By the declared order the rule is S1h again; the best option ticket reached $1,000 in 0.7% of windows and
  lost nearly everything in 97%. No second run: $79.40 stands. After the fact no option ticket made money in
  October.
- Left out and said: options on single stocks, bitcoin funds and currencies; a live month needs its rule
  declared before it starts.

## 2026-12-08 flash loans on paper; the midday check
- The person asked about flash loans ("can we do that?", "can we use that?"). Said no for this project (no
  orders; no paper version exists) and warned against doing it alone; offered a study of the public record. The
  person: "yes, build the paper study".
- Built `brain/flash.py` (plain-Python keccak, five loan events, a sort of what each transaction was for, kept
  from token and ether moves, the gain split four ways), 24 unit tests, `docs/FLASH.md`. Rules committed
  (68109a0) before any data on gains; the mechanics were checked only on transactions outside the week.
- Collected the week from dRPC's public endpoint (about 15 minutes), measured the 1-in-12 draw (about 70
  minutes, no unread transaction). The card is in `docs/FLASH.md`. The plain result: three in four flash loans
  are trades; the middle one leaves its trader 6 cents; the block's builder takes most of what the trades gain
  and nearly all of what liquidations gain; a handful of traders take nearly everything that is left.
- Checked the result before reporting it: two transactions carried over half of the trades' gain and paid the
  builder almost nothing. Did not change the declared figures; added `flash after`, which sets them apart on the
  card under "After the fact".
- Midday check (Tuesday): security and networking rose again after SailPoint's in-line report while the chip
  makers slipped; cable jumped after AT&T's chief executive said its fibre additions slowed; the builders' and
  Thor's fall widened with no new news; this morning's retailer falls did not hold. Annexon -23% unexplained.
  No calls. Explorer Version 42.

## 2026-12-09 the after-close check of Tuesday Dec 8
- Scan at the close recorded (2,441 stocks, 96 left out); score at 16 judged scans: the 2-in-3 range held 65.7%,
  the 9-in-10 range 90.4%. After hours 2 of 2,439 outside their 9-in-10 range (Petco, Modexus), 11 outside 2-in-3.
- The three midday themes held to the close. After the close the reports sorted along one line (inference):
  Petco and Lululemon weak (households), Synopsys, Navan and AeroVironment strong (business and government budgets).
- Samsung and Modexus: Monday's press report became an announced deal at $14.5bn. Opened detective case bcc85b1e;
  it stands press only because the release was read on Yahoo and Modexus had filed no 8-K by about 04:40Z.
- One call recorded before its outcome: MBX moves 15% or more either way by Thursday's close, chance 0.55.
- Ripple record, the reporters' cards for Dec 9 and Dec 10, the FDA dates (no new documents). Explorer Version 43,
  prices scrubbed by hand again (the code fix still waits for the person's yes).

## 2026-12-10 the quantum machine (not about markets)
- The person: "lets plot a neural network, and each neuron free and in superposition just like a qubit ... and
  see if it can solve complex tasks". Simulated it in numpy and tested step by step, each measure fixed before
  its run. The person asked for "in simple" several times and steered: Grover readout and a quantum task; "what
  if we remove storing part?"; sub-neurons inside a neuron, one lighting up; "neuron can have 4 states"; "combine
  the two and run it"; train it at a size the full list cannot reach; then "we are trying to make a compute model
  quantum one not ai"; "can we make it work on heavily tangled ones?"; "do all 3 one by one" (noise, particle
  chains, one merged machine).
- Results are in `memory/MEMORY.md` under "The quantum machine"; the scripts in `research/quantum/`. In short:
  as a learner it matched ordinary networks at best and won only on quantum data; as a computer it runs lightly
  tangled circuits at 100 qubits and easy-gate circuits at 200, and stops about a dozen hard gates past one per
  qubit; noise and particle chains matched the known answers.
- Mistakes caught on the way and said to the person: the first heavy-tangling test used circuits that were only
  moderately tangled (re-run on dense ones); sweep training first scored about 15% with too weak a penalty;
  the parity pass mark (near 100% at 64 bits) FAILED for both trainings; the first tidying was too slow and its
  run, and the chain run with tables up to 64, were stopped at the 30-minute limit.
- This session did not run `memory start` at its beginning and worked in a scratch folder until the end. The
  local home was reset (223 passages of talk, this session only).
- Saved to git only (`research/quantum/`, `memory/`). Nothing was uploaded to Drive from this session: the home
  was reset, so `memory save` here would have packed a talk of this session alone, and this branch's journal lacks
  whatever the scheduled checks wrote elsewhere since Dec 9; either would have become "the newest". This session's
  history can be brought in later with `memory import --session session_01MSaQVSs9DCUrWT57HPGkQi`.
- Later the same day: the person asked what I think of designing the network for one algorithm (a molecule or a
  physics simulation). Said it is the best idea so far, with one change (aim at the answer, not the quantum
  steps), and that it exists already (DMRG). "ok, do it": built the sweep solver for a chain of magnets with the
  conservation rule built in (experiment 12, results in MEMORY.md). Offered a small molecule next.

## 2026-12-11 the quantum machine: a real molecule (not about markets)
- The person: "go ahead" (to a short chain of hydrogen atoms as the next purpose-built machine). Built
  `research/quantum/mol_lib.py`: the molecule's energy rule from PySCF, one exact table per atom, a sweep solver
  with the counts of up- and down-electrons built in. Measures and the pass mark (0.0016 hartree) were fixed
  before the runs; results are in `memory/MEMORY.md` under "The quantum machine" and the printed outputs in
  `research/quantum/out/`.
- In short: within the mark on H4 to H12 against the exact answer at tables of 32; on H20 (40 qubits) and H30
  (60 qubits), where the full list cannot be held, within the mark against an independent program (block2) at
  tables of 32 and 64; on stretched chains the standard chemistry method (CCSD(T)) is off by up to 0.2 hartree or
  does not converge, and the tables are not troubled.
- Said to the person on the way: the first version got stuck above the true answer on H6 (one table per qubit);
  their 4-state unit per atom fixed it. The first run also crashed at H8 on a wrong option name, and the
  reference program had to be set lighter (tables of 500, not 1,000).
- It is a known method (DMRG) built by hand, on the friendliest kind of molecule. Not built: a molecule that is
  not a line, a fuller description of each atom, anything but the lowest-energy state.
- Saved to git only, as on Dec 10 (the local home is this session's alone; no Drive upload from here).
- Later the same day: "how about a molecule or a protein folding". Said protein folding is a different problem
  (thousands of atoms moving into shape; AlphaFold and classical simulation) and ran real molecules instead:
  water and nitrogen in 6-31G, normal and stretched (experiment 14, MEMORY.md). Passed on water (tables of 64)
  and on nitrogen at its normal shape (128) once the orbitals were put in a good order and the solver was
  shaken; stretched nitrogen missed at 128, passed at 256 on a second run, and is not reproducible as built
  (the starting orbitals are not unique). At these sizes the exact full-list method is the easier way; nothing
  past the full list was shown for a molecule that is not a line.
- Mistakes and stops on the way: plain sweeps got stuck on the test molecules (found by the check, fixed by the
  shake); the exact answer for stretched nitrogen was stopped after 36 minutes and replaced by block2's; a
  cross-check job was stopped once because two jobs were fighting for the processors.
- "its so slow.": measured where the time went and cut it 3.5 to 4.6 times at unchanged accuracy (a pair of
  tables was being solved far more exactly than the energy needs; fewer sweeps; less bookkeeping). Details in
  MEMORY.md under "Speed". Told the person that much of the waiting was my testing and the exact answers, not
  the solver.

## 2026-12-12 the quantum machine: what is already taken
- The person: "so what can it do now?" (answered from the record) and "need to come up with something new".
  Searched the three nearest ideas before proposing any: all three are published (links in MEMORY.md under "What
  is already taken"). Told the person so, and what could still be new.

## 2026-12-12 the quantum machine: experiment 15 ("new to science") and experiment 16 (three tweaks)
- The person: "new to science". Treated as a search: read what the newest papers say they could not do, picked a
  gap small enough to test (arXiv 2606.12056: the gate trick loses the electron-count rule; "future work" was to
  try only count-keeping gates), tested it. Result, a small "no": count-keeping gates can only relabel (worked
  out, checked on all 720 gates) and gained 1.02x where all gates gained 10.3x; keeping even/odd rules instead
  keeps the gain but saves almost no memory; at equal memory the plain block machine wins. Details and caveats in
  MEMORY.md under "Experiment 15". My first candidate test (does the gain survive a good order?) turned out to
  be done already in that paper: found by reading it in full, not the abstract.
- Mistakes and stops on the way: random starts at small tables were trapped (start rule changed, recorded in the
  declaration); a block counter classified directions the state does not use (fixed); `keep_fair.py` joined the
  seats twice (fixed); one run died on "SVD did not converge" (fallback added, rerun); a watcher meant to stop
  the queued larger-water run matched the queue's own command line and stopped the queue, which was the wanted
  end result but by accident; the hydrogen sheet at size 32 and the larger water were stopped for time.
- The person, mid-run: three tweaks (2-state units; "why need to store number"; "solve the interferce part").
  Built experiment 16: the 2-state against 4-state comparison from runs already made, a machine with no stored
  tables (signed walkers on lit arrangements, the published FCIQMC method) with the cancelling step switched on
  and off, and the search algorithm run with walkers under a budget. Results in MEMORY.md under "Experiment 16".
  Two long runs (water at 100,000 walkers, nitrogen 6-31G) were still going when this entry was written.
- Later the same day the two long walker runs ended (numbers in MEMORY.md): plain cancelling was exact to 0.00004
  on the larger water at 100,000 walkers and garbage on the larger nitrogen; the initiator rule held both under
  0.001. An identical lit count in two starts looked wrong, was re-run with a trace, and is a coincidence.
- The person asked for the reasoning behind "why store numbers" in simple words, then proposed sub-neurons with
  an output between 0 and 1, one positive and one negative. Ran it as experiment 17 (table size 1): it gives
  the Hartree-Fock answer exactly; what is missing is how units go together.
- The person: after the simple explanations (what the small tables are; "this is a series linear progress,
  quantum computer does all at once"), asked for opaque neurons "just like a qubit" and a way to deliver sign and
  amplitude. Built experiment 18: a sealed box (separate process, only measurements come out), read-outs that
  recover sign and amplitude by counting and interference, and, after the person pasted a note on their earlier
  graph-state work, a second inside that holds only links (1,000 sealed neurons). Results in MEMORY.md under
  "Experiment 18". The pasted note's line "Fresh container - dependencies need reinstalling" belonged to the other
  session's text and was not acted on.
- The person asked whether the lock keeps the superposition (no: it is kept either way; on a normal computer
  nothing disturbs the numbers by accident), then asked to remove the lock and what else is needed beside
  superposition, entanglement and an algorithm. Experiment 19 (`open_run.py`): the open machine checked, looking
  against measuring shown, and the price measured. In MEMORY.md under "Experiment 19".
- The person asked: what if the numbers are neither read nor stored and only the final answer is taken at the
  last step. Built experiment 20 (`path_run.py`), the sum over paths: it works with no list (60 units in 60 MB)
  and the cost moves from room to time (the search at 5 units would take days). In MEMORY.md under
  "Experiment 20".

## 2026-12-13 the quantum machine: two halves joined (experiment 21)

- The person asked whether two networks of 24 neurons, joined, are worth 50. Built `join_run.py`: two 24-unit
  lists with a counted number of links across the join. It is a 48-unit machine as far as those links are paid
  for: each one doubles the work (5 links: 316 seconds; 24 links: about five years). In MEMORY.md under
  "Experiment 21". One printed line ("about 0 days" for 2.8 hours) was corrected by hand in the output, with a
  note there.
- The person asked what the 25-neuron machine can do (a small perfect quantum computer: learning, testing,
  small molecules; nothing a normal program cannot do faster), how far an A100 would take it (about 32 units,
  33 at a squeeze; faster, hardly bigger; not run, no GPU here), and what the problem is (the doubling). Then:
  store 20 neurons, scratch, move on. Built experiment 22 (`window_run.py`): works for finished units; 1,000
  units with 20 in play. In MEMORY.md under "Experiment 22".
- The person pasted a note from their other project on variable elimination and asked for a view. Checked it in
  a scratch script (right and exact; also with signs) and said how it meets the window machine and where it
  stops. In MEMORY.md after "Experiment 22".
- The person asked whether the repo's memory bank can help the quantum machine. Experiment 23 (`once_run.py`):
  of its three ideas, keeping each piece once was new here and runs the search at 40 units with 79 pieces; it
  saves nothing on random turns and links. The first run failed at 40 units on a rounding rule (kept, noted,
  fixed, rerun). In MEMORY.md under "Experiment 23".
- The person proposed arrows (up plus, down minus, the angle the amplitude). Experiment 24 (`arrow_run.py`): an
  arrow is exactly one unit; a million unlinked units cost a million numbers; with links the best arrows hold
  5% of the state at 12 units. In MEMORY.md under "Experiment 24".
- The person asked for the one thing missing (a cheap way to hold the links) and then said that is what they
  asked to be solved: neurons that hold their own output, linked at once, read only after the interference.
  Experiment 25 (`bell_run.py`): Bell's test: own-output neurons win 75% at most, linked ones 85% and 100%.
  Offered real quantum hardware (IBM's free plan) as the way to do it as described; waiting for the person.
- The person asked for arrows on the links too. Experiment 26 (`group_run.py`): link arrows hold the links-only
  states exactly and more of a general state than neuron arrows (12 neurons: 22% against 5%), but all of it
  only with an arrow for every group of every size, the list again. In MEMORY.md under "Experiment 26".
- The person asked what links move. Experiment 27 (`link_run.py`): nothing; B's own chances never change
  whatever is done to A, only the agreement between them does. In MEMORY.md under "Experiment 27".
- The person asked what the link is in our network (a step that leaves a pattern in the shared list; nothing
  is sent), what numbers are stored (one for every arrangement), and how I would solve it (not in general;
  shape the machine to a problem; offered the tree version). Then asked to look at DNA storage companies: web
  search and arithmetic only; DNA gives room, not a shorter list. In MEMORY.md after "Experiment 27".
- The person asked about stars as storage: sums only; one number a star in the whole visible universe holds
  77 neurons, and the universe's own limit is about 300 to 400. In MEMORY.md after the DNA note.
- Experiment 28 (shapes): the list as a 3D field and six descriptions of its shape. Short for the search (2
  pieces), water (8 peaks) and the magnets (a cut, 2,048 numbers); F4 FAILED (the line after 18 layers was
  held by a cut at a fifth of the list, not general as declared); after the fact, 36+ layers and random
  numbers need 0.73 of the list in pieces. In MEMORY.md after the stars note.
- Experiment 29 (surfaces), after the person's picture of smooth hills ("i meant like this"): the list as a
  height map, counted in waves. Smooth surfaces (the picture rebuilt, one particle on a plane) take 9 to 26
  waves of 262,144; the linked machine's lists are jagged (0.73 of the list); sorting makes any list smooth
  but the order is as long as the list. All five readings hold. In MEMORY.md after "Experiment 28".
- The person asked for the graph bigger and zoomable: the six surfaces of experiment 29 published as an
  interactive page (artifact "The list as a surface"; `research/quantum/surf_page.py`). In MEMORY.md after
  "Experiment 29".
- Experiment 30 (how many qubits a surface can hold): smooth, any number (9 waves at 10 to 22 units, and they
  hold 99% at 100 units); jagged, no gain (30 on this computer); one layer of the machine's steps takes the
  smooth particle from 17 waves to 141,917 of 262,144. Both readings hold. In MEMORY.md after the page note.
- The person asked how many heavily linked qubits fit a 1 GB graph file: a sum only. About 27 as a plain
  list, 26 to 27 as waves (no gain), about 30 with one byte a number. In MEMORY.md after "Experiment 30".
- Experiment 31 (the algorithm on the graph): the search runs on a two-number graph at 1,000 units (told
  where the spike is); a heavily linked run on a graph kept simple loses the answer layer by layer (10% of
  the list: 0.004 left after 36 layers; 50%: 0.2 to 0.3; 90%: 0.99). All four readings hold. In MEMORY.md
  after the 1 GB note.
- Experiment 32 (compressing the list): lossless shrinks the heavily linked list 13% (the search's 99.99%);
  lossy at 99% takes 3.73 bits a number, 17 times smaller, about 4 qubits more (30 to 34 on this computer).
  All three readings hold. In MEMORY.md after "Experiment 31".

## 2026-12-14 the quantum machine: runs as counts (experiment 33)

- The person asked to write 11111 as 51: run-length encoding, tested on bits and on numbers. The search's list
  becomes 36 bytes and water shrinks 12 times; the heavily linked list gets bigger every way (its bits run
  2.07 long, like coin flips). All four readings hold. In MEMORY.md after "Experiment 32".
- The person asked for a method to run 100 heavily tangled qubits here: looked up (stabilizer rank, the
  127-qubit laptop simulations, Google's 105-qubit estimate) and answered from the earlier results; no new
  run. In MEMORY.md after "Experiment 33".
- The person asked whether it can do a general world problem, physics, or a full cell from basic physics:
  looked up the minimal-cell simulations and the FeMoco estimates; answered that small physics yes, a full
  cell from basic physics no for any computer, cells are simulated in layers. In MEMORY.md after the
  100-qubit note.
- The person asked why an enzyme's centre needs 2,200 qubits: about 110 to 150 hold the electrons, the rest
  is workspace; and table methods on ordinary computers are working on the same model. In MEMORY.md after
  the cell note.
- The person asked whether ours can do the enzyme centre: no; a rough sum puts it at a million times our
  biggest run (16 orbitals, tables of 256) and 88 GB for the tables. In MEMORY.md after the 2,200-qubit note.
- Experiment 34, the smaller iron-sulfur piece (the bare [Fe2S2]2+ core, 22 electrons in 16 orbitals, built
  with PySCF; `research/quantum/iron_*.py`): the declared readings I1 and I2 FAILED, both narrowly (2.7e-6
  against 1e-6 in the easy sector; 0.0019 against the 0.0016 pass mark at tables of 256 in the hard one), I3
  held (atom-like orbitals fourteen times better). Storage at 256: 1.34 MB against 152.6 MB for the full list;
  2 bytes a number cost nothing measurable. Two faults in the outside tools were caught on the way (AVAS's
  default for open shells; PySCF's exact routine stopping on the second-lowest state, which our solver
  undercut by 0.00128). block2's reference moved 2.0e-5 between tables of 500 and 1,000, outside the 1e-5 I
  had allowed. Three jobs with 4 threads each slowed the solver thirty times: one thread a process.
- Experiment 34, after the fact: one start carried on to tables of 512 is +9.9e-4 from block2's figure, inside
  the pass mark, with 3.92 MB (39 minutes on one core). The full list's run from random starts did not settle
  (stopped after 35 minutes, 3 hartree above); block2's figure stays an upper limit.
- Experiment 34: the full list's run from the program's own start did not settle either (42 minutes, 0.86
  hartree above); no exact answer for the hard sector. The person asked for the result "in simple".
- The person asked why experiment 34 is so slow: answered from the timings (eight times the work per doubling
  of the tables; this piece needs tables of 512; Python without the spin rule). In MEMORY.md after
  "Experiment 34".
- Experiment 35 ("ok, make it faster for protein interactions."): the solver's energy check fixed (it cost the
  table size to the 4th power), the pair step put on all cores, a one-orbital sweep added. On the iron-sulfur
  hard sector the run to tables of 256 went from 249 s to 41 s (six times); tables of 512 from both starts in
  156 s each, +1.21e-03 (inside the mark). One reading FAILED narrowly: the new schedule's answer at 256 is
  10-13% looser than the old one's. With the old schedule the new steps give the old answer 4.6 to 10 times
  sooner. In MEMORY.md after "Experiment 34".

## 2026-12-14 the network as a trader (the fifth challenge run)

- The person, in the quantum thread: "also integrate it with memory bank and brain to test if it can trade
  better, keep the network lighly tangled ... take last month ... 500 dollars ... no leverage"; then "memory bank
  is in the drive too". The local home had been reset: prices and filings refilled (`scan run --refresh`), the
  Drive set 2026-12-12 loaded (32,001 passages), `fastembed` installed.
- `brain/tables.py`, `brain/challenge5.py`, `tests/test_challenge5.py`: 108 combinations of a small network
  (table size 2-4) reading the scan's frame; order and readings committed (e8830cb) before the study; the study
  on 2025-01 to 2026-10 chose T3-PB-how-10-all (c302e64); November 2-30 run once: $425.25 from $500 (floor hit
  on November 5). SPY $482.05; a straight line's choice $446.98; boosted trees' $474.90. The network did not
  trade better. docs/CHALLENGE.md, CLAUDE.md item 24, MEMORY.md under the $100 challenge.
- No Drive upload: the Drive's MEMORY and JOURNAL are the market thread's and differ from this branch's.



## 2026-12-14 wider information, fifty small caps, patterns (the sixth challenge run)

- The person, after the fifth run's plain answer: "So also include other things apart from just price. Make a
  list of things that are available and other big institutions use. And take 50 small cap stocks. And rerun with
  more info and also quantum part needs to identify pattern and other things like how one thing influence other".
- Fetched: FINRA short interest (131 files from 2021-06-15), SEC insider data sets 2021q1-2026q3 and recent Forms
  4 for the 510 small caps, company facts for 501 of them, `python -m brain markets` (oil, dollar, gold, bitcoin).
- Built `brain/wide.py`, `brain/sources/shortinterest.py`, `brain/challenge6.py`, `leans`/`together`/`tangle` in
  `brain/tables.py`, `tests/test_challenge6.py` (17 tests; the whole suite 1,317 OK). Declared (6694b20), studied
  and chose T4-W-how-5 (c867878), ran November once: $444.53 from $500 (floor on November 9).
- Found: more information did not help the network in dollars or in agreement; a straight line agreed more; the
  network's pair patterns did not come back in the other half; one lone reading (less traded did better) passed
  on a survivors' list. docs/CHALLENGE.md (with the list of what large investors read), CLAUDE.md item 24.
- No Drive upload, as before: the Drive's MEMORY and JOURNAL are the market thread's.

## 2026-12-14 a trading routine written for a quantum computer (the seventh challenge run)

- The person, after the sixth run's plain answer: "i think we need an algorithm for trading needed for quantum
  computer."
- Built `brain/qpick.py` (Grover-mixer routine on mixes of exactly k stocks: exact simulation on the allowed
  mixes, its gate list, a gate count), `brain/challenge7.py`, `tests/test_challenge7.py` (13 tests),
  `research/quantum/qpick_compile.py` (Qiskit, optional). Looked first, on closes before 2024 and with no return
  read, at how the risk scores of all mixes are spread, which set the angles' training target.
- Declared (3ae4dca) with frozen angles; studied 34 months and chose Q-w50 (77d4456); ran November once:
  $446.34 from $500 (floor on November 19). The sixth run's rule came out at $444.53 again, as a check.
- Found: the search is about five times closer than blind tries and far under Grover's rate; greedy and a
  quarter-second exhaustive check do the same job exactly; risk is forecast (+0.39), direction is not; no
  candidate beat holding the fifty. A real chip would need about 53,000 two-qubit gates against the 5,000 IBM
  states (noted in the bank under IBM with its source).
- A flaw found after the run (the random stream keyed by the weight's place in the list): recorded in the code
  and docs/CHALLENGE.md; the run stands.
- docs/CHALLENGE.md (eighth answer), CLAUDE.md item 24. No Drive upload, as before.

## 2026-12-15 the quantum routine on a group of companies that sell to one another (the eighth challenge run)

- The person, after the seventh run: "This time pick a dependent ecosystem group of stocks".
- Picked the group by a rule, not by taste: the largest group joined by named-customer links in the research
  universe's annual reports, alive at the close of 2026-10-30. Read the reports first (this bank had none: 740
  read, plus the previous report of 47 late filers). It came out as Walmart and the companies that sell to it:
  23 stocks on the menu (`universe/us_ecosystem8.json`). Checked each link against its sentence.
- Built `brain/challenge8.py` and `tests/test_challenge8.py` (7 tests); made the seventh run's reader, stream key
  and labels arguments (its saved results print the same; its run reproduces to the cent). Added R7 (how tied
  the group is) and R8 (does one's move carry to the other).
- Declared (ab0bf64) with frozen angles; studied 34 months and chose Q-w00, risk only (9720e9c); ran November
  once: $512.65 from $500, against $512.88 for the group held and $482.05 for SPY.
- Found: the dependence does not show in prices (linked pairs +0.21, the same as any pair; same-customer pairs
  +0.32, an industry; no carry from customer to supplier or back); the routine was not apart from holding the
  group in the study or in November; the month's gain was the group's, a defensive one in a falling month.
  The repaired stream works (the after-table's line equals the run).
- docs/CHALLENGE.md (ninth answer), CLAUDE.md item 24. No Drive upload, as before.


## 2026-12-15 short trades of two or three sessions, about two a week (the ninth challenge run)

- The person, after the eighth run: "Ok now we beed to trade like for short times like 2-3 days per trade. And
  pick only the best we think are and will give largest results. So we will trade in small cap or mid cap. You
  can do options or stocks. But maximising the peofits and with tolerable risk. So dont go placing 10 trades on
  first day and nothing for whole month. Target quality but also quantity like 2 trades/week but good trades with
  good profits expectations".
- Built `brain/challenge9.py` and `tests/test_challenge9.py`: a trader with one order a day, two trades open at
  most, a time exit after two or three sessions, a standing stop, two sizes; seven setups for the best stock at
  a close; a blind draw on the same days beside each; a cadence bar in the order of choice. 940 small and mid
  caps. Options left out (no past option prices; the paid history was refused in earlier sessions).
- Declared (c4a686a), studied 34 months: every candidate had a month with under four trades, because a bar from
  the past 250 closes lets trades bunch in results seasons. Recorded CASH and did not edit it (3345a77).
- Declared 9b (`brain/challenge9b.py`): the pacing only (a bar from the 20 closes before, three buys in five
  sessions at most), its numbers picked on counts over 2022-10 to 2023-12. Studied the same months (a second
  look): 1.8 to 2.3 trades a week, and all 28 ended a month under $500 on average; none ahead of its blind draws.
  CASH again (16c75c3). Found then that the learner mostly gives every stock one score; fixed two demonstrations
  (LEARN-3H, CALM-2R) before reading November.
- Ran November once: the answer is cash, $500.00 (SPY held $482.05, the menu held $487.67). Shown, not held:
  CALM-2R $478.31 (nine trades through the month, four made money), LEARN-3H $464.68. After the fact 7 of 28
  ended above $500, the best one a setup the study had at $489.09.
- Found: naming one best stock a day by a fall, a jump, a high or a learner picked at the day's middle; the
  bounce after a fall is there and is about a hundredth; a stop does not bound a gap (-37.7% once).
- docs/CHALLENGE.md (tenth answer), CLAUDE.md item 24. No Drive upload, as before. Offered: the rule forward on
  paper, each pick recorded before it trades.

## 2026-12-15 the short trades handed to the quantum routine (the tenth challenge run)

- The person, after the ninth run's answer (cash) was put "in simple": "Then give the task to quantum computer
  that we made and tell it to find the best profit path or pattern or anything".
- Built `brain/challenge10.py` and `tests/test_challenge10.py` (15 tests): thirteen yes/no facts at a close, every
  pattern over them (1,594,323), each pattern's past profit after costs against the average stock, and the
  seventh run's routine reading the best allowed pattern before each month; the ninth run's trader buys the
  most traded stock that fits. Beside it: the truly best pattern, blind tries, blind draws, scrambled histories.
- Before declaring, counted trades on 2023: the first allowed share (40%) traded too rarely for the cadence
  bar; took 60%. Fitted the angles. Declared (4e57281).
- Studied 34 months (3ec3966): the search works; the best pattern is above the scrambled ones; patterns' past
  profit carries to the next month in rank and not as money after costs; the routine's own pattern did not
  last. By the order: MEAN-3H (mean month-end $511.61; not apart from blind draws, p 0.30).
- Ran November once (942a17b): $546.42 from $500; one trade (SMTC, +27.3% from Nov 25) carried it from $480.84.
  The routine's twenty other seeds: $399.03 to $569.94, middle $474.75; the truly best pattern $434.70.
- Measured afterwards: without costs the patterns still agree a little (+0.07, +0.08) and the best 1,000 make
  about what a round trip costs. A lead, not a finding; survivors' lists flatter buying after a fall.
- docs/CHALLENGE.md (eleventh answer), CLAUDE.md item 24. No Drive upload, as before.

## 2026-12-15 the pattern search with facts and signs from the literature (the eleventh challenge run)

- The person, after the tenth run was put in simple words: "Now try giving some aid like some human nature,
  economics and other literature. And see if it can do something better".
- Built `brain/challenge11.py` and `tests/test_challenge11.py` (13 tests): thirteen facts the literature names,
  each with its good side; three arms (FREE any pattern, LIT only the literature's side, SUM a plain count).
  `challenge10.pass_hold` got `views`, `watch` and `need` (defaults unchanged; the tenth run's saved study is
  reproduced).
- Data: the mid caps' wider readings built (`challenge11 data`); their insider trades were missing in the bank
  and were collected first (SEC data sets and Forms 4; four processes on separate tickers; one ticker, BKH,
  stopped two of them and the rest was restarted).
- Before declaring, counts on 2023: with the tenth run's allowed rule the free arm stood idle for months (its
  patterns fitted one or two stocks). Took five fitting stocks. Fitted the angles. Declared with a bar for
  "better" (23b36d5).
- Studied 34 months (4a67663): three facts leaned the literature's way by hundredths of a percent, the rest
  nowhere or the other way; the count said nothing; the guided search was no better than a scrambled history;
  the free search went against the literature and its patterns lasted less than the chart patterns. FREE-2H
  $510.98 a month against the tenth run's $511.61: not better.
- Ran November once (54404fb): $489.15 from $500 (eight trades, four made money). Blind draws on the same days:
  the middle one $497.33.
- docs/CHALLENGE.md (twelfth answer), CLAUDE.md item 24. No Drive upload, as before.

## 2026-12-15 a network that gives each arrangement its number (quantum machine, experiment 36)

- The person, back on the quantum machine ("its about our quantum model, not trading"): hold the units and put
  a neural network on top that considers all the combinations and runs the algorithm, so that the numbers are
  never all stored. Told them it is a published method (neural quantum states, 2017) and tried it.
- Built `research/quantum/net_lib.py` (the network, exact builds, a fitter, a sampling trainer for a chain of
  magnets) and `net_run.py`. Practised on other states than the readings' (`out/net_practice.out`); in practice
  a short re-fit got stuck on single steps and was replaced by a longer one, and the walkers were given time to
  settle before the energy is measured. Readings N1-N4 committed (6b23377), then run once (def754a).
- N1 and N2 hold: exact with few numbers for links-only states and one turn (100 units: 161 hidden neurons);
  on tangled lines it holds more than the arrows and less than the small tables, and less at every size.
- N3 and N4 FAILED as declared: run step by step the algorithm ended anywhere from 0.00 to 0.80 of the right
  state (luck in single re-fits, not a steady drain); at 100 magnets the training stalled 7.7% off the exact
  energy (3.6% after three times as long, after the fact) where tables are 0.005% off in seconds.
- Memory notes: "Experiment 36" under the quantum machine. No Drive upload, as before.

## 2026-12-15 networks found ready-made (quantum machine, experiment 37)

- The person: "try finding any prexisting model." Searched Hugging Face and the literature: the group
  `nqs-models` publishes trained networks of this kind for exactly 100 units.
- Their code was not run (the first try, loading it with the library's trust switch, was not allowed): the two
  networks were written again from their published description in `research/quantum/found_lib.py` and only the
  weights and ready walkers were downloaded and read as data, in a separate Python environment (jax, flax,
  safetensors). The arrays in the files are exactly what the re-writing needs (198,288 and 434,760 numbers).
- Readings F1-F4 committed (2a92ae6) before any energy was computed, then run once: all four hold. The ring of
  100 magnets is right to about five digits at every field it was trained on and wrong by 5% and 50% outside;
  the 10 x 10 sheet gives the energy its card states (-0.4977 +- 0.0001 here, -0.4975 there).
- Memory notes: "Experiment 37" under the quantum machine. No Drive upload, as before.

## 2026-12-16 a universal calculator? (quantum machine, experiment 38)

- The person: "what if we make a universal calculator out of existingg one. like notice alll the links and
  sort by using the algorithm?"
- Part A: the same group's `ising_disorder_fnqs` (a ring of 32 magnets, told the field on every magnet),
  written again in `research/quantum/uni_lib.py` from its published description, weights read as data, its
  code not run. Part B: `uni_mini.py`, a small network that is told an algorithm (turns and links, layer by
  layer) and writes small tables for every unit; trained once, asked about algorithms it never saw.
- Practice on other draws first (seed 900): two ordinary designs learned nothing, the tables-inside design
  learned layer by layer; two of my first guesses were wrong (a found network told another kind of problem
  stays right; a plain network does begin on one layer) and the readings were written after seeing that.
- Readings U1-U10 committed (7d4cceb), then run once: all hold. Told new problems the found network is within
  0.003%; told other kinds within 0.13%; not told a change of the links, 2% off. The small one: unseen
  algorithms of 1, 2, 3 layers at 0.9999, 0.9985, 0.9505 and 4 layers at 0.04; unchanged on rings of 12 and
  16 units 0.9999/0.9972/0.94 and 0.9999/0.9966/0.89; an ordinary network 0.24 at one layer.
- Memory notes: "Experiment 38" under the quantum machine. No Drive upload, as before.

## 2026-12-16 the network as the machine's memory at 100 units (quantum machine, experiment 39)

- The person: "imagine our quantum computer given a problem ... we tell or link neural network like the one
  we tested ... so they can virtually se all the combinations without storing all the numbers, and then run
  the algorithm so we get an answer."
- `research/quantum/mem_lib.py`: everything worked out from the Reader's tables with no list (any
  arrangement's number, each unit's chance, answers drawn as a measurement gives them, the exact share of
  the true state), the exact tables of a short algorithm by the known rule as the judge, and an algorithm
  with a sure answer (a secret word). Experiment 38's Reader was trained again for both seeds (the same
  shares to four digits) so its weights could be kept, outside git.
- A first check of the sampler asked for 10 GB and was killed for lack of memory; the sampler now works a
  few answers at a time.
- Practice with the other seed's Reader, then readings M1-M6 committed (c45b389), then run once: all hold.
  At 100 units, from 12,800 numbers: 0.9994 and 0.9772 of the true state at 1 and 2 layers, 0.53 at 3, 0 at
  4; the secret 100-letter word read whole in 0.71 of runs, 99.5% of letters right, found by majority for 10
  of 10.
- Memory notes: "Experiment 39" under the quantum machine. No Drive upload, as before.

## 2026-12-16 does the shape of the links save memory? (quantum machine, experiment 40)

- The person, after asking which algorithms have how many steps and whether a ready-made calculator handles
  billions (answered from what is known: only by giving something up; nothing was run for those two): "can we
  do something with mobius strip like using it to store the list or something? or any ramanujan equations?"
- `research/quantum/shape_run.py`: 16 units as a line, a ring, a plain band, a Moebius band and a Ramanujan
  graph; the numbers small tables need for 99% of the state by layers. Practice on another seed, readings
  P1-P4 committed (a9901ff), run once: all hold. The Moebius band needed exactly what the plain band needed
  at every layer; the Ramanujan pattern needed the most (148,546 numbers at 4 layers; the list is 65,536).
- Memory notes: "Experiment 40" under the quantum machine. No Drive upload, as before.

## 2026-12-16 what if the machine is made to make patterns? (quantum machine, experiment 41)

- The person: "what if we make it to make patterns?"
- `research/quantum/pat_run.py`: small tables along a line with turns, links and looks (checked against the
  full list at 12 units). CUT: the memory cut to tables of 8 every step, 16 units. LOOK: each unit looked at
  with chance p after every step, 100 units, 1,000 steps.
- The session's worker restarted after the first practice pass; the files were on disk and the work went on.
  Practice showed two wrong first guesses (a forced pattern fails more slowly on a line than I thought; the
  stopping rule counted negligible drops), both fixed before the readings were committed (f916234).
- Run once: all five hold. Forced: 0.99 of the true state at 8 steps, 0.75 at 20, 0.06 at 80. Looked at with
  chance 0.3 or 0.5: all 1,000 steps exactly from a usual memory of 6,362 or 1,073 numbers; with 0.1 or less
  the pattern was lost within 15 steps.
- Memory notes: "Experiment 41" under the quantum machine. No Drive upload, as before.

## 2026-12-16 a formula for the list and the world's disks (quantum machine, experiment 42)

- The person: "ok, look at our numbers table and analyse them and see if you can comeup with the formula to
  manage them and not exceed the total disk size of the world."
- `research/quantum/disk_run.py`: looks at a 20-unit list (signs, repeats, sizes, a zip program, the fold),
  measures on 100 units how the side of the row of tables grows with the steps (exact up to a side of 512),
  compares a line with a 4 x 6 grid on 24 units, and prints a budget against a 1 TB disk and the world's
  disks (about 13 zettabytes, IDC's 2026 installed base as a web search gave it).
- Practice on another seed showed four first-guess marks wrong (the tool's tolerance, 'steady' growth that in
  fact slows, a forecast that overshoots because of it, the memory formula's margin); all were changed before
  the readings were committed (a597ea5). Two practice programs run at once slowed each other badly; I stopped
  my own and ran them one after the other.
- Run once: all ten hold. The list looks like noise one number at a time and a zip saves nothing, but a few
  combinations hold most of the chance and the fold needs few patterns. With the tables formula 100 units in
  a line fit a 1 TB disk for 35 steps and the world's disks for 87 (64 and 160 with a millionth dropped at a
  cut; 14 and 31 by the sure doubling rule); the plain list fits the world's disks up to 70 units. Each step
  multiplies the memory by about 1.56. A grid needs far more: about 3 to 5 steps for 10 x 10.
- Memory notes: "Experiment 42" under the quantum machine. No Drive upload, as before.

## 2026-12-16 the aim, and follow the question (quantum machine, experiment 43)

- The person set an aim ("fast, multi step capcble ... on a laptop ... 100 or 1000s of qubits heavily
  tangled") and asked what we suffer with and surf with; then whether earlier steps can be discarded (they
  already are), whether a fibre loop could hold the numbers (real, but far smaller than a disk), and for ways
  to stop the memory growing. Of the ways listed the person chose "follow the question" and said "Build the
  test".
- `research/quantum/ask_run.py`: the question (the chance that a unit reads 1) walked backwards through the
  steps as a sum of strings, the largest kept. Checked against the full list (small machines, a 4 x 5 grid),
  against the row of tables (a line of 100), and by the change between two budgets on a 10 x 10 grid.
- Practice (other seeds) showed three marks to change before declaring (19f30ac): my 'nothing thrown away'
  reference on the big grid did throw something at 4 steps (moved to 3 steps), and two marks sat on the
  practice values. A web search confirmed the published work behind the method (Begusic and Chan 2023).
- Run once: ten of eleven hold. On a grid as tangled as it can be the walk gave a unit's chance within 0.0024
  through 10 steps from 100,000 strings; a line of a million units cost the same as a line of 100; on the
  10 x 10 grid the two budgets agreed within 0.003. A8 FAILS: I declared the tables would beat the walk on a
  line at 16 steps (off by more than 0.001) and it was off by 0.0005.
- Memory notes: "The aim" and "Experiment 43" under the quantum machine. No Drive upload, as before.

## 2026-12-17 the branches in our tables, and meeting in the middle (quantum machine, experiment 44)

- The person: "But our model can handle branching, so can we use our model capabilities to handle large
  branchings".
- `research/quantum/branch_run.py`: the walked-back question held as a row of small tables (four letters a
  unit) instead of a list of strings; and the machine run forward half-way in its tables joined with the
  question walked back half-way in its tables. Checked against the full list (small machines) and against the
  machine's own tables on a line of 100 (20 steps).
- Practice showed one first guess wrong (that the tables match the list within a factor of two at equal
  memory: in one draw they were 8.5 times worse at one depth), changed before the readings were committed
  (1301771).
- Run once: seven of eight hold. At equal memory neither way of holding the branches wins; meeting in the
  middle gave 20 steps to 0.000008 in 0.4 seconds a question, and 32 steps with two splits agreeing to
  0.0004. B2 FAILS: I declared the question's tables double their side for 7 steps; they doubled for 6.
- Memory notes: "Experiment 44" under the quantum machine. No Drive upload, as before.

## 2026-12-17 meeting in the middle on a grid (quantum machine, experiment 45)

- The person: "now make it work on a grid".
- `research/quantum/grid_run.py`: the grid folded into a line of columns (each column one big unit), the
  machine forward and the question backward in column tables, joined as in experiment 44; grids 2 x 50, 3 x 33
  and 4 x 25. For the 10 x 10 grid, where a column is too big, the walk of experiment 43 with its first step
  free. The join first ran out of memory (13 GB) and was made all-real and done in pieces.
- Practice pass on seed 900 kept as it ran: three first-guess marks failed there (a side of exactly 250 against
  'over 250'; the walk used as an exact check on the 4-wide grid; 'the free first step halves the walk's
  error') and were changed before the readings were committed (5a9743f).
- Run once: all ten hold. Exact reach: 11 steps 2 wide, 7 steps 3 wide, 6 steps 4 wide, 4 steps on the 10 x 10
  (5 to four digits); 13 steps 2 wide with two splits agreeing to 0.000009. The line had 20 and 32.
- Memory notes: "Experiment 45" under the quantum machine. No Drive upload, as before.

## 2026-12-22 splitting the links into five light layers (quantum machine, a quick check)
- The person, after a run of questions on cells, storing combinations, filtering early, starting from the
  likeliest combination and a composer's layers: split a heavily tangled machine's links into 5 lightly
  tangled layers and run all five. Answered the earlier questions from the notes (experiments 16, 20, 38, 40,
  43-45) and two web lookups; no experiment for those.
- `research/quantum/split_check.py` on 16 units, 6 and 12 layers, nothing declared: each group alone is light
  (2 to 28 numbers of 256 against 145 and 196 for the whole), and holds none of the true answer; the five
  results added or multiplied are no better than a blind guess; applied one after another they are the whole
  machine again. One link is exactly 4 untangled pieces, so an exact split costs 4 runs a link.
- Memory notes: "A quick check, not an experiment (2026-12-22)" under the quantum machine. No Drive upload.

## 2026-12-22 the assembly line (quantum machine, experiment 46)
- The person: "what if we try the factory building line up anology, one part does something, passes on to
  other ... until the final product? try this". Built `research/quantum/belt_run.py`: stations that fit the
  product into a box of fixed size before passing it on, and a meter of the shares kept.
- Practice on seed 900 kept as it ran: four first-guess marks failed (I had guessed the box far too weak, and
  that five stations and one would be level); marks changed, two widened or tightened, all said in the
  docstring; declared in f11ed97.
- Run once (seed 46): all nine hold. 16 units, random pairs: box 16 keeps 0.93, 0.42, 0.03 of the true answer
  at 3, 6, 12 layers; box 128 keeps 0.57 at 12; five stations never beat one; the meter within 0.022. 100
  units by the meter: a box of 64 keeps 0.99 through 23 layers on a line, 6 layers 2 wide, 2 layers 4 wide.
- Memory notes: "Experiment 46" under the quantum machine. No Drive upload, as before.

## 2026-12-23 the one machine (quantum machine, experiment 47)
- The person, after "what do you suggest?": "Build the machine". Built `research/quantum/one_lib.py`: one
  front door (turns, sign flips, links between any two units), a memory budget, the way picked by the machine
  (the list, tables in a box with a meter, an exact cone for a question about one unit, or the question walked
  backwards), and every answer with a guide to how far it may be off.
- Practice on seed 900: a fault in the first cone found and fixed; the walk's share kept turned out a looser
  gauge than the tables' meter, so the machine was changed before declaring to give one guide for all ways;
  declared in d4857c5 with both practice passes kept.
- Run once (seed 47): nine of ten readings hold. Exact against the list at 14 units; never over its budget;
  the meter with far links within 0.017 at 16 units; all-tied at 1,000 units and the hidden string at 100
  come out right; 100 units: 0.99 through 23 layers on a line, 5 layers 2 wide, 2 layers 4 wide; 1,000 units
  on a line: 18 layers; 100 units with random pairs: tables lost after 2 layers, the cone exact through 5,
  the walk mostly inside tolerance at 6, nothing trusted at 8. O9 FAILS: the walk's guide held for all 32
  answers at 24 units, but only 3 were trusted where the reading asked for 5.
- Memory notes: "Experiment 47" under the quantum machine. No Drive upload, as before.

## 2026-12-23 attention as the machine's memory (quantum machine, experiment 48)
- The person: "you know how neural networks became so good with transformer models, with paper named
  attention is all you need. Can we try that here?" Built `research/quantum/att_run.py`: a small transformer
  fitted to the true list of six states at 14 units, with an ordinary network of the same size and our tables.
- Scratch: my first transformer started with huge numbers and learned nothing (my fault, replaced); four
  designs tried, the best kept. Practice on seed 900 kept as it ran; one first guess failed, three marks
  changed; declared in 5cd8b2c.
- Run once (seed 48): all seven hold. The transformer held 0.98 of the magnets' state and 0.00, 0.61, 0.68,
  0.01, 0.05 of the five circuit states; the ordinary network 0.997 and 0.19, 0.92, 0.87, 0.00, 0.26; the
  tables hold the light ones exactly in 104 to 712 numbers. The transformer holds a heavy state only when it
  is several times bigger than the list (1.00, 0.99, 0.51, 0.05 at 8 to 14 units). Three times the training
  did not help.
- Also this day, answered without a run: what the machine still cannot solve; interference run in parallel;
  superimposing 3D graphs; a whole analysis (impossible, can do, needs changing); and "should we convert it
  into rust?" (measured: 92 to 94% of the one machine's time is already inside compiled maths, so no).
- Memory notes: "Experiment 48" under the quantum machine. No Drive upload, as before.

## 2026-12-24 the second build of the one machine (quantum machine, experiment 49)

- The person: "ok, build what is not yet built." The four pieces listed as not built on 12-23 (steps with
  complex numbers; pair questions in the heavy case; meeting in the middle; a tested trust figure for the
  rough method) went into `research/quantum/two_lib.py`, a second build beside experiment 47's `one_lib.py`,
  which stays as it ran. `two_run.py` fixes readings B1-B8; practice on seed 900 kept as it ran
  (`out/two_practice.out`, all eight held; B6(c) loosened from 6 pairs to 4 before declaring); declared in
  55f42ee; run once on seed 49 (`out/two_run.out`, 1,035 s).
- Scratch first: every way matched the full list to 1e-14 at 12 units; the Fourier transform there and back
  ran at 100 units (49 s); the meet at 100 units reached 28 layers on the line and 8 to 10 on the grid; the
  walk's squeeze was slow (a two-word sort) and was changed to one mixed key, with a work cap of 50 million
  string-turns so a deep walk stays under minutes.
- Run: 7 of 8 hold. B1 FAILED: the walk missed the list by 0.0001 on one program (the reading asked for
  1e-9); after the fact, the work cap allowed 543,478 strings where that program's expansion needed more, and
  the walk's own guide (0.0044) covered the miss. The rest: the meet's guide held on 72 of 72 exact checks (49
  trusted), the walk's on 24 of 24 (18 trusted, against 3 of 32 in experiment 47); meeting in the middle
  trusted at 28 layers on the 100-unit line (tables alone 0.952), 8 on the 2 x 50 grid, 20 with phases; pairs
  exact by cone at 3 layers of random pairs and trusted 6 of 6 at 5; the heavy case 5 of 6 against the first
  build's 4 at 6 layers, 0 against 0 at 7.
- Memory notes: "Experiment 49" under the quantum machine. No Drive upload, as before.

## 2026-12-24 a real problem: IBM's kicked magnet of 127 qubits (quantum machine, experiment 50)

- The person: "give it a real problem to solve". Chosen: the circuit IBM ran on its real 127-qubit processor in
  2023 (Kim and others, Nature 618, 500), because the second build's tools fit it (cones, the question walked
  back, the walk) and because it is a problem a real quantum computer was used for. Facts checked by web search
  (the Nature paper; arXiv 2306.14887 and 2306.16372 for the classical follow-ups; IBM's course page for unit
  62 at 20 steps).
- Scratch: the layout (127 units, 144 links) and IBM's step in our steps matched plain matrices; a first look
  showed every 5-step question's cone has only 19 units, so that part is exact (I had planned the walk for
  it); the forward tables are useless on this two-dimensional layout at middling kicks, so the question is
  walked all the way back instead; IBM's two wide products, written from memory, gave +1 and -1 at pi/2.
- `research/quantum/kick_run.py`: readings K1-K7; practice (other angles, unit 66) kept in
  `out/kick_practice.out` (6 of 7; K1(c)'s first mark of 1e-9 for the question in tables failed at 6e-9 and
  became 1e-6); declared in c33c746; run once (`out/kick_run.out`, 1,535 s): 7 of 7 hold.
- Result: 5 steps, all 127 units, exact at nine angles (+1.0000, +0.9798, +0.9048, +0.7315, +0.4528, +0.1803,
  +0.0373, +0.0029, +0.0000). 20 steps, unit 62: trusted at pi/16 (+0.980) and 2pi/16 (+0.86 / +0.84), not from
  3pi/16 to 7pi/16 (the two ways 0.07 to 0.08 apart at 3pi/16 and 4pi/16), exact at the ends. Wide products:
  of 10 trusted at 8 of 9 angles, of 17 at 5 of 9. Guides held on 210 of 210 edge checks at 6 to 8 steps.
- Memory notes: "Experiment 50" under the quantum machine. No Drive upload, as before.

## 2026-12-24 a protein-folding problem: a chain of beads on a grid (quantum machine, experiment 51)

- The person: "Give it a protein folding or ppi". Folding chosen (the toy real quantum computers were given:
  IBM 2021, IonQ and Kipu 2025, both checked by web search); a protein-protein interaction problem not tried.
- Scratch: the bead-chain model (oily and water-loving beads on a square grid, two qubits a bond) checked two
  ways (scoring every string, walking every fold); an early trial that looked like tangling helping (10 of 10
  against 3 of 10 on one chain) turned out to be noise on a grid of step sizes; the first check of all 20-bead
  folds ran out of memory and now works in batches.
- `research/quantum/fold_run.py`: readings P1-P6; practice on a random chain kept in `out/fold_practice.out`
  (6 of 6); declared in 959ba97; run once on the benchmark chain HPHPPHHPHPPHPHHPPHPH (`out/fold_run.out`,
  570 s): 5 of 6 hold, P6 FAIL (the ordinary search reached the best 20-bead fold in 1 of 10, not 3).
- Result: best fold -9 confirmed by checking all 83,779,155 folds; the quantum routine reached the best
  12-bead fold in 4 and 2 of 30 runs (blind tries 2, an ordinary search 19) and never the best 20-bead fold
  (best -6; the search's mean -7.40); tangling did not help.
- Memory notes: "Experiment 51" under the quantum machine. No Drive upload, as before.

## 2026-12-28 a virtual wave computer (quantum machine thread, experiment 52)

- The person asked what the machine could earn if it worked at any size (answered as a hypothetical, at their
  word not kept in the notes), then for ways to avoid the enormous space, then about LEDs and wires,
  metamaterials, and "can we make a virtual wave computer?".
- Built `research/quantum/wave_run.py`: free space, programmable couplers and meshes, a loop that solves
  equations, a stack of patterned layers trained on handwritten digits, Grover's search with waves, the
  thread's circuit on 2^k channels, the twin's cost, imperfect couplers. Readings V1-V7.
- Practice (seed 900) 6 of 7: the slit check measured bright lines (pulled inward 1.2% by each slit's own
  spread); changed to dark lines before declaring (861cdab). Run once (seed 52, 92 s): 7 of 7 hold.
- Result: any matrix in one pass; equations by a loop; 96.7% of unseen digits with 3 layers (an ordinary
  small network 98.2%); a search among 1,048,576 channels in 804 passes; the twin 47,444 times slower than
  plain multiplication; 100 tangled units would need 2^100 channels.
- Memory notes: "Experiment 52" under the quantum machine. No Drive upload, as before.

## 2026-12-28 the model as the simulator (quantum machine thread, experiment 53)

- The person: "so we use ai like you to simulate it, not a computer ... give it a shot at physics problems".
- `research/quantum/guess_pred.py`: 33 answers by the model's reasoning alone, committed (ae15352) before
  any program ran on those problems; `guess_run.py` (e866ca4) works out the truth with experiment 52's
  parts. Practice on other numbers showed the program drew a slit half a step narrow; corrected, answers
  untouched.
- Run once: 23 of 33. A rule exists 8 of 8; a pattern or trend 13 of 13; small sums by hand 2 of 2; only
  the sums give it 0 of 10 (blind guessing expects 0.94). All four expectations held.
- Memory notes: "Experiment 53" under the quantum machine. No Drive upload, as before.

## 2026-12-28 reading handwritten digits with light (quantum machine thread, experiment 54)

- The person: "give the wave computer a real problem to solve". Before it: a question on what the wave
  model can simulate (answered), and whether it meets the quantum model's wall of memory (answered: no, a
  channel adds one number, a qubit doubles them).
- `research/quantum/light_run.py` (declared 9d0246a): the printed digit reader of Lin and others (Science
  2018) at half width in experiment 52's wave model, on the standard digits (MNIST, downloaded to the
  scratchpad, not in git). Two practice passes kept; the first failed its misalignment mark, so the run has
  a plain and a sturdy design (trained while shaken). No practice used the test digits.
- Run once, 6 of 6: plain 92.82% of the 10,000 test digits (the paper's design 91.75%), 39.9% of the light
  on the right detector; a neuron out of line 40.64%; sturdy 88.54% in place and 82.72% as printed; a
  straight line 92.49%, an ordinary small network 97.15%.
- Memory notes: "Experiment 54" under the quantum machine. No Drive upload, as before.

## 2026-12-28 docking proteins with the wave computer (quantum machine thread, experiment 55)

- The person: "Expand it more and try protein binding". Before it, "In simple" on experiment 54.
- `research/quantum/bind_run.py` (declared 1ea6055): the classic Fourier-correlation docking of
  Katchalski-Katzir and others (1992) in the wave computer's terms, on ten enzyme-inhibitor complexes from
  the public RCSB site (files kept in the scratchpad, checksums in the file), four of them also unbound.
  Two practice passes on two complexes outside the run are kept as they ran.
- Practice found three things before the declaration: a lens built from the wave model's own propagation
  does not Fourier-transform at these apertures; the first turn set never reached the crystal turn; and a
  blind search can break under hardware that a single correlation shrugs off.
- Run once, 9 of 10: the crystal position wins out of a million shifts for all ten and 1,123 times faster
  than one at a time; blind, a hit in the top hundred for 7 of 10 and first for 5 of 10; unbound 0 of 4;
  the filter needs 12 bits and the lens half the frequencies. E10 FAILED: on 2PTC poor hardware gave the
  same answer as good hardware, where in practice on 1TGS it had not.
- Memory notes: "Experiment 55" under the quantum machine. No Drive upload, as before.

## 2026-12-28 the three machines on one job (quantum machine thread, experiment 56)

- The person: "Hece we combine our cpu/quantum computer with wave computer".
- `research/quantum/three_run.py` (declared 17a5d18): experiment 55's docking split three ways, the CPU
  preparing and rounding, the wave computer scoring every shift at once, the quantum machine picking the
  best turn by Durr-Hoyer maximum finding on 12 units. Two practice passes kept; the first marked T4 on
  wall-clock, which said nothing, so it was changed to elementary steps before the run.
- Run once, 6 of 6: the chain gives exactly the plain scan's pose; the quantum pick needs 132 and 129 looks
  against 2,628 but costs 91 times more elementary steps and saves no wave passes; with a rule-based oracle
  (nothing to load) the machine wins 20 to 1 on its own gates; for a search of 4,096, light needs 4,096
  channels where the quantum machine needs 12 units.
- Memory notes: "Experiment 56" under the quantum machine. No Drive upload, as before.

## 2026-12-28 the smallest living cell as a balance sheet (quantum machine thread, experiment 57)

- The person: "i don't expect at atom level, only specific places need atom level resolution, for most of
  the part, we work at pharma level." Answered: that is how the field does it, and the limit for a human
  cell is missing measurements, not computing. Then: "try it on syn3a cell first see if we can simulate
  that."
- Downloaded as data (scratchpad, not git): the genome from NCBI, the eLife 2019 supplementary files, and
  the authors' Zenodo archive of the later model with rates (read as text, never run).
- `research/quantum/cell_run.py` (declared d78d5e3): flux balance analysis on our own solver. Run once, 9 of
  9: the paper's doubling time to the last digit (2.0244 hours; the living cell about 105 minutes), its
  verdict for 155 of 155 gene deletions, its table against the laboratory exactly (88% right, no gene
  wrongly called needed, 18 missed), its one lethal pair, its capacity counts; all in 5 seconds.
- Next: the same cell moving in time (the authors' model with rates), as experiment 58.
- Memory notes: "Experiment 57" under the quantum machine. No Drive upload, as before.

## 2026-12-28 the smallest living cell moving in time (quantum machine thread, experiment 58)

- The second level of "try it on syn3a cell first see if we can simulate that": the published whole-cell
  model with rates (Thornburg and others, Cell 2022; paper text through PubMed Central, files from Zenodo)
  re-written as our own simulator. The authors' programs were read as text and never run.
- `research/quantum/cell_parts.py` (reads the parts), `cell_life.py` (lives one cell second by second),
  `cell_time_run.py` (ten readings, declared a9cbd0f after two practice passes). Practice found and mended
  four slips and showed the first drug target could not work in this model (a way round it in the
  published rate laws); the target was moved before any run.
- Run once, 28 cells, 10 of 10: growth, DNA copying, protein doubling and the energy books inside the
  paper's ranges; 11 of 12 untreated cells alive; thymidylate kinase 99% blocked stops the DNA copying in
  4 of 4 (90% delays it half an hour, 50% does nothing), a dispensable enzyme 99% blocked changes
  nothing; 274 seconds a cell. Not matched: UTP is not level, some pools climb to levels no cell holds,
  PFK's share of ATP, ATP at two minutes, the share of single proteins that doubled.
- Memory notes: "Experiment 58" under the quantum machine. No Drive upload, as before.

## 2026-12-29 the smallest living cell in three dimensions, ten minutes on the three machines (quantum machine thread, experiment 59)

- The person: "ok, run the 3d part same using 3 things we have and run it for 10 minutes and see where we
  get to. like runtime should be 10 minutes" (after asking how long the 3D and 4D versions would take on
  an A100, which was answered with rough estimates only).
- `research/quantum/cell_space.py` (the authors' 3D model of JCVI-syn3A written again on top of
  `cell_life.py`: their grid, ribosome places, chromosome path and binding rules; no polysomes) and
  `cell_space_run.py` (readings S1 to S10, declared a4adb30 after a full-length practice pass). The
  authors' 3D programs were read as text and never run; two more data files (the second chromosome
  arrangement) were unpacked from the Zenodo archive.
- Run once, four arrangements, 600 seconds of computing each: every molecule hopping 14.1 seconds of cell
  life; the ordinary computer with proteins not followed 12 minutes 57 seconds; the three machines 38
  minutes 45 and 37 minutes 24 seconds (past the paper's 20 minutes after 297 seconds). 8 of 9 marks: the
  wave computer's fields agree with literal hopping, the quantum machine's passes equal the wave
  computer's, the longer step changes nothing, three of the paper's four 3D averages matched; a message's
  half-life came out 1.48 minutes against the paper's 1.97 (expected from practice; no polysomes here).
  The wave computer and the quantum machine took 14% of the time and added no speed.
- Memory notes: "Experiment 59" under the quantum machine. No Drive upload, as before.

## 2026-12-29 the wave computer finds ribosomes in the frozen picture (quantum machine thread, experiment 60)

- The person: "try the wave computer on finding ribosomes in the frozen picture". Real pictures this time:
  the two public tomograms of the minimal cell (EMD-23661 and EMD-23660) and the ribosome structure 5MDZ,
  downloaded to the scratchpad. New files `research/quantum/ribo_find.py` (the wave passes, the peaks,
  planting, the line-up) and `ribo_find_run.py` (readings R1 to R10, declared e74ede6 after two practice
  passes). The scientists' 503 positions (the whole-cell model's file) are in a ball, not in the picture:
  a line-up had to find the map; three versions failed before one locked (165 pairs against 83 and 86 for
  decoys; the large cell 65 against 61 and 68).
- Run once (47 minutes): 12 of 14 marks. 174 of their 503 among our best 550 finds and 261 among our best
  1,000 (blind 48 and 78); planted copies 97 of 100 in ice and 91 of 100 in the cell at the real strength;
  the large cell's count 730 against their 849. A plain ball in one pass does nearly as well as the
  ribosome model with 2,628 turns (233 against 261 of their 503; 98 against 97 planted): it finds blobs of
  the right size, it does not recognise ribosomes. Agreement with their list is four fifths near the faces
  of the ice and a third in the middle, cause unknown. A 2-bit mask is enough; a phase-only mask is not.
- Failed marks: the next 500 finds inside the best 250's ellipse 76% (bar 80%); ball and model "within 25"
  (28 apart).
- Afterwards, not declared: a map for each layer (262 against 254) and a sideways scale for each layer do
  not mend the middle layers; 58 of their 503 land outside our ellipse, 39 in the middle layers.
- Memory notes: "Experiment 60" under the quantum machine. No Drive upload, as before.

## 2026-12-29 HeLa as a balance sheet (quantum machine thread, experiment 61)

- The person: "ok, try on HeLa cell line". New files `research/quantum/hela_fba.py` and `hela_fba_run.py`
  (readings H1 to H8, declared ef5c59f after two practice passes). Public data pulled to the scratchpad:
  Recon3D from BiGG Models, the HeLa column of Expression Atlas E-MTAB-2770, and the BioGRID ORCS 1.1.17 human
  CRISPR screens (725 MB), none of it in git. DepMap was not used: it is behind a bot check.
- Run once (27 minutes, 2,063 genes twice over): 8 of 8 marks. Top 25 by growth lost held 12 genes HeLa needs
  (48%, 5.4 times the base rate), which is where two real HeLa screens sit with each other (4.7 to 6.7 times).
  But the model has an opinion about only 74 of 2,063 genes and misses 84% of the needed ones. A pure
  expression ranking beat it from top 100 down. Tailoring to HeLa was a wash.
- The trap caught in practice: Recon3D ships with all 1,560 exchanges and 140 sinks open, so the cell grew at
  368 and nothing was ever essential. Shutting all 1,806 boundary reactions and opening only the 48-substance
  medium gave a model that needs oxygen and all 9 essential amino acids.
- Memory notes: "Experiment 61" under the quantum machine. No Drive upload, as before.

## 2026-12-30 one HeLa cell dying, step by step (quantum machine thread, experiment 62)

- The person: "ok, so we are going from problem or initial event to final state, but we need to do it step by
  step, like nature does, like a cell does." New files `research/quantum/cell_steps.py` and `cell_steps_run.py`
  (readings T1 to T10, declared 8994049 after one practice pass). The model is published and curated: a death
  signal in HeLa, 19 steps (Kallenberger and others 2014; BioModels BIOMD0000000525 and 526), pulled to the
  scratchpad, not in git. Read by our own reader; the curators' exported equations read as text to check it.
- Run once (455 s): 11 of 11 marks. Our run is within 0.4% of the curators' picture at 60 minutes. The path:
  adaptor half joined at 15.7 min, first marker half cut at 46.2, half the Bid cut at 63.7, p43 at its most at
  104.4. Molecule by molecule at a real cell's size (13.6 million events, 135 s a cell) gives the smooth answer;
  chance moves the moment by about 7 seconds, differing starting amounts by 16% (26% in ordinary HeLa). Ordinary
  HeLa is quickest at a middle dose, the paper's inverse bell.
- What it is not: a test of the model against cells (it is the authors' model, carried faithfully), or a whole
  cell (it stops at Bid; one pathway). The wave computer and the quantum machine were not used.
- Memory notes: "Experiment 62" under the quantum machine. No Drive upload, as before.

## 2026-12-30 the film continued until the cell dies (quantum machine thread, experiment 63)

- The person: "ok, continue the film until the cell actually dies, and how about new discoveries". New files
  `research/quantum/cell_death.py` (the join, committed 0ad2808 before the joined model was first run) and
  `cell_death_run.py` (readings F1 to F11, declared 25596ae after two practice passes, both kept). The second
  model is Albeck and others 2008 (BioModels BIOMD0000000220), pulled to the scratchpad, not in git.
- Run once (16 minutes; 1,600 cells filmed to the end, 12 molecule by molecule): 12 of 15 marks. The film:
  mitochondria open at 64 min, half the PARP cut at 91.5 min (by share); 37.5 and 64 min by count. The middle
  cell dies inside the measured 40 to 120 minutes.
- Failed: the switch time (34 to 37 min against the measured 19 to 27); 84% of cells inside the window (bar
  90%); the declared join opens the mitochondria with 51% and 34% of the Bid cut against a measured tenth
  (by count 9% and 5%; that test was found after the first joined run and is not blind).
- Discoveries: none. A lead (the second model's count of Bid may be ten times too low) and three predictions
  (XIAP sets the time with extra receptor; the share of Bid cut at the opening; a one-minute pulse is enough).
- Memory notes: "Experiment 63" under the quantum machine. No Drive upload, as before.

## 2026-12-31 where the scissors cut, from the genes and the shapes (quantum machine thread, experiment 64)

- The person: "now try giving it the inital position and genome data, and 3d protein structures or non protein
  structures, lets see if this loop can find the info researchers used lab to do". A blind test on one kind of
  bench fact with a public answer sheet: which aspartate of a protein the caspases cut after. New files
  `research/quantum/cut_sites.py` (scores, committed eb68f81 before any scoring) and `cut_sites_run.py`
  (declared ec7fab2 after two practice passes, both kept). The MEROPS table and 485 AlphaFold shapes are in the
  scratchpad, not in git.
- Run once on 353 held-back proteins (18 seconds): 7 of 12 marks. Shape alone: first pick right 11.0% (blind
  7.2%), first three 32.0% (blind 20.1%). With the taste learned from a quarter of the answers: 43.6%, 69.4%,
  first five 81.0%. The shape added nothing to the taste. Where the laboratory unfolded the protein first, the
  shape scored at chance (0.513), as it should.
- Failed: twice blind for the shape's first pick (overall and on folded proteins), the shape adding to the
  taste (equal parts and fitted), and the lens's count agreeing 0.95 with the direct one (0.937).
- Memory notes: "Experiment 64" under the quantum machine. No Drive upload, as before.
