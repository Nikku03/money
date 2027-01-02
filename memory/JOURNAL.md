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

## 2026-12-09 the before-open and midday checks of Wednesday
- Before the open: the household keeps essentials and cuts extras (Chewy up, Campbell's down); A10 and Ormat sold
  new shares into strength. No calls.
- Midday: four themes (pets: Chewy and Petco apart; two cash takeovers, Modexus and Nu Skin, both checked against
  their 8-Ks; memory short, Micron up and Photronics down; software sold with no cause established). Two calls
  recorded: Nu Skin and Modexus each move 5% or more by Dec 16, chances 0.06 and 0.07. Detective cases c7483844
  (Nu Skin) and d757991e (the EU's cloud gatekeepers, on record). Explorer Version 45.

## 2026-12-10 the after-close check of Wednesday Dec 9
- Scan recorded (2,444 stocks, 93 left out); score at 17 judged scans: 66.0% and 90.6%. After hours 5 of 2,443
  outside their 9-in-10 range: four results reports and one late print.
- Read first-hand: the Fed's two pages, Broadcom, Adobe, Nvidia's 10-Q and 8-K, MBX's prospectus, Vail, Nu Skin's
  merger agreement, and the four reporters (Methode, Oxford, Daktronics, Frequency Electronics).
- Caught before recording: the first draft blamed Methode's and Daktronics' falls on inflation alone. Reading on,
  Methode's guidance leaves out a top-five customer that exits Dec 31 (its 10-Q), and $12.3m of Daktronics' swing
  is one-off charges. The note says inflation is a third to a half of each story.
- Four themes (inflation from both ends; the household cuts extras, part three; hardware doubles while software
  slows; the two takeovers settle). No new call. Six names listed as unexplained.
- Ripple record, the reporters' cards for Dec 10 and Dec 11, the FDA dates (no new documents; Vanda Dec 12,
  Corcept Dec 17). Explorer Version 46, prices scrubbed by hand again (the code fix still waits for the person's yes).

## 2026-12-10 the before-open check of Thursday
- Watch read at 13:30Z, the minute the inflation report came out; 6 of 2,443 outside their 9-in-10 range.
- Read first-hand: Ciena's release, Bausch's release on Vanda (as carried on Yahoo), Matthews' and Forward
  Industries' 8-Ks, Uranium Royalty's amended resale registration, Oxford's release again for its guidance.
- The bureau's inflation page refused the reader (robots); took the figures from a press report read by the
  engine and said so. Inflation as expected: 3.7%, core 2.9%.
- Four themes: the Fed's rise and the paused $45bn data-centre project (reported; the link is inference);
  household extras, part four (Birkenstock, Oxford, Target); Bausch's unsigned bid for Vanda (case 1f3fd3b2);
  two unexplained fallers with big resale registrations on file (inferred).
- Weighed a call on Vanda and made none. Explorer Version 47. Full memory save left for the after-close check.

## 2026-12-10 the midday check of Thursday
- Watch read at 17:37Z: market-wide move and rising fear both flagged (S&P 500 -2.1%, VIX +15.0%); 7 outside
  9-in-10, 131 outside 2-in-3.
- Read first-hand: Methode's 10-Q and release (fifth credit amendment of Dec 8; the departing customer; the
  guidance table), Nvidia's 10-Q (guarantees of $118.0bn), CrossAmerica's and Matthews' 8-Ks, Hooker's release,
  Brighthouse's release of Dec 7. Press: the market story, the Fed's dots, Caterpillar and Nscale, Coty, Vanda's
  rejection (its own release as carried on Yahoo), Oxford's reversal.
- Cases: opened 1edd06a1 (Methode; all three parts first-hand); 1f3fd3b2 part 3 now sourced (press only).
- Four themes: financing that did not arrive (reported; the lender link inferred); debt decides who is hit
  hardest (inferred from first-hand facts); Vanda's board says no; household extras, part five. No calls.
- A draft said Lululemon reports tonight; I could not confirm it and removed it before recording.
- Explorer Version 48. Full memory save still left for the after-close check.

## 2026-12-10 the after-close check of Thursday (written 2026-12-11, about 05:20Z)
- Scan of the Dec 10 close recorded and pushed before anything else (26c8c41). Scan score read.
- The disk filled during the first after-hours watch (it checked 2,367 of 2,446). Freed 5.5 GB of stale chart
  cache and ran the watch again: 2,445 checked, GameStop the one stock outside its 9-in-10 range. Both records kept.
- Found the watch's futures and driver lines count from Wednesday's close after the close (Thursday's bar not
  posted): said so in the note instead of reporting a second 3% fall.
- Read first-hand: Costco's release, Planet Labs' release, RH's letter and 10-Q, GameStop's 8-K and prospectus
  supplement, the blackout 8-Ks of McCormick, American Express, Casey's and First Community, GeneDx's 8-K,
  Nvidia's 10-Q again. Press: Kiplinger's wrap, the futures and Asia stories, the insurers, Broadcom, TeraWulf,
  Principal's outage, the Viking rumour. Refused and left alone: CNN (paywall mark), two Yahoo round-ups (robots),
  Barchart, a crypto site.
- RH: the press summary gave 'down 14.7% in November' as RH's demand; RH's letter says existing home sales.
- Cases: 057fb29e (Principal's outage, on the record of its clients' filings; its own filing is a lead),
  d17e4ba9 (GameStop's share sale, first-hand).
- Note recorded with six themes and no calls. MBX call judged right (5 of 5; says nothing under 30).
- Ripple record (29 against their waves), reporters' cards for Dec 11 and Dec 14 (none new), FDA dates (Vanda
  Dec 12, Corcept Dec 17). Explorer Version 49. Full memory save and a new Drive set.

## 2026-12-11 the before-open check of Friday (about 14:10Z)

Scheduled check. Watch (13:34Z), case file, attention, note `research/desk/2026-12-10/2026-12-11T1334Z.json`
(four themes, six singles, two unexplained, no calls). Read the overnight pages; corrected the last note's
claim about Broadcom (press now reports customer guarantees; case b2100d96, press only, 10-K is the lead);
opened case b412c7d4 on Soluna's lease (first-hand). Found RH's 8-K/A (corrected margin outlook) and Corcept's
moved FDA date (March 17, 2027; no 8-K yet). Explorer Version 50 (215 strings scrubbed of prices by hand).
Committed 7190b96. Full memory save and Drive upload left for the after-close check.

## 2026-12-11 the midday check of Friday (about 19:20Z)

The machine was reset before this check: `var/` and the scratchpad gone, the checkout intact at 3587cae.
Rebuilt the prices (`scan run --refresh`, about 33 minutes), reinstalled fastembed, restored the memory bank
from the Drive set "2026-12-11", rewrote the reading helpers. Then the scheduled check: watch (18:08Z), case
file, attention (top six JOUT, RH, GME, UAL, HP, LUV), note `research/desk/2026-12-10/2026-12-11T1808Z.json`
(six themes, four singles, two unexplained, no calls). Vanda's 8-K of 14:00Z confirmed all three parts of
case 1f3fd3b2 (first-hand). Checked the note's arithmetic against prices before recording and fixed three
slips (an oil rate I had misremembered, a count, two airlines' ranges). Explorer Version 51 (215 strings
scrubbed by hand). Committed a8266ae. Still to rebuild after the reset: accounts, releases, episodes and
promises (needed for tonight's against-analyst readout) and the prospectus reading for the mosaic.

## 2026-12-11 against-the-analysts readout 2 of 3 (reports Dec 8 - Dec 10; about 22:15Z)
- After the reset the bank held no accounts or releases, so the steps grew: `brain ingest` (accounts and filings) and `brain releases` for all 24 recorded companies, `promises build` with no tickers (1,273 promises of 24 companies), `expect build` (107,105 episodes), then `against score`.
- `against score` (as printed): "Recorded 24, judged 17, void 2 (the report was out). The habit's guess was closer in 65%, the analysts in 35%; median miss 1.23% against 1.80%. The revenue beat the analysts in 94%. The 2-in-3 range held 76%, the 9-in-10 range 100%." Second guess, 17 lines: closer in 65%; median miss 1.40%; 2-in-3 held 88%, 9-in-10 94%. "Under 30 judged lines this says nothing yet."
- This batch. Official (10-Q on file): Lululemon $2,343.4M against the brain's $2,364.0M (0.87% off) and the analysts' $2,314.4M (1.25%): the brain closer. Planet Labs $107.1M against $114.5M (6.50%, outside the 2-in-3 range, inside the 9-in-10) and $104.3M (2.67%): the analysts closer; the second guess $109.8M was 2.48% off. By hand from exhibit 99.1 (accounts not filed): Broadcom $35,442M against $35,140M (0.86%) and $34,903M (1.54%): the brain closer. Photronics $220.3M against $221.6M (0.58%) and $216.9M (1.54%): the brain closer. Adobe $6,866M against $6,928M (0.90%) and $6,831M (0.52%): the analysts closer. All five came in above the analysts' figure.
- From readout 1's by-hand lines: UiPath ($461.4M) and Samsara ($541.2M) are now official, the brain closer in both. Veeva ($953.4M; the brain 0.74% off, the analysts 1.95%) is void by the engine: it reads Veeva's investor-day 8-K of 2026-11-06T00:16Z (item 2.02) as the results report. That filing gave no revenue; the CFO said the quarter would "meet or exceed the previously announced guidance". A misread of the rule, in my view; left as recorded, no code changed.
- Running count: official 11 to 6 (17 judged, 2 void); with the three by hand 13 to 7. Next: readout 3 on Dec 18 (JBL, MU).


## 2026-12-11 the after-close check of Friday (fired 03:23Z Dec 12)

Scheduled check. Scan of Dec 11 recorded (2,448 stocks, 89 left out; c6707cd), scan score (19 judged scans:
64.3% and 89.8%), after-hours watch (04:17Z: 0 outside 9-in-10, 3 outside 2-in-3), case file, attention (top
six VNDA, PFG, RDNT, HBAN, CVX, WTI), note `research/desk/2026-12-11/2026-12-12T0417Z.json` (six themes, three
singles, four unexplained, no calls).
- Read first-hand: Principal's two 8-Ks (the incident; the credit line and a $450m commercial paper program),
  RadNet's 8-K (three incidents, "AI-driven" attempts), ChronoScale's prospectus supplement and 8-K (up to
  $200m of 8% preferred sold to small investors), Soluna's lease exhibit again. Press: Kiplinger's and the
  Fool's wraps, Nasdaq's index release, Vanda's release on a press page, the Icahn bondholder story, a
  senator's "no cash bailout" remark, a bank's note on Broadcom.
- Cases: 057fb29e (Principal) now first-hand; 7f1e7cf9 (Vanda's FDA letter) press only, its 8-K is the lead;
  c486a251 (ChronoScale's offering) first-hand, tied to APLD and SLNH.
- The close note corrects the midday note's headline: oil did not lift the whole market (five of eleven
  sectors fell); the index's gain was the chip suppliers.
- A slip of my own while waiting: `pgrep -f 'brain explorer build'` inside a `python -c` loop matches the
  loop itself, so it waited the full nine minutes. Poll on the output file instead.
- Ripple record (65), reporters' cards for Dec 14 (none) and Dec 15 (ORCL), FDA dates, moonshots score (first
  weekly reading). Explorer Version 52. Committed a173bd6. Full memory save and a new Drive set.

## 2026-12-14 the before-open check of Monday (fired 13:10Z)

Scheduled check; the machine had survived the weekend. Watch (13:32Z), case file, attention (top six VNDA,
ORKA, PFG, BMY, BHF, PRU), note `research/desk/2026-12-11/2026-12-14T1332Z.json` (five themes, four singles,
three unexplained, no calls).
- Read first-hand: Brighthouse's 8-K and release (finance chief leaving; sale process restarted), Applied
  Digital's 8-K ($1.49bn of 8.5% notes at 95.607), Oruka's release. Press: Huntington's statement, the Nvidia
  target cut, Nscale's pause, Oracle's preview, the premarket movers, a Fed president's remarks, oil.
  Refused and left alone: two Yahoo futures pages, the Meta disruption and Bausch pages (paywall marks), the
  Bloomberg Government tracker (robots).
- Cases opened, both first-hand: ad3ed1d6 (Brighthouse), 7e0eb63d (Applied Digital's notes).
- Two corrections of Friday's close note, written into today's: Brighthouse belongs to its own sale story, not
  to "who owes most"; and a builder did close a bond, so "builders cannot get money" is withdrawn for the
  narrower "the money is dear and conditional".
- Explorer Version 53. Full memory save left for the after-close check.

## 2026-12-14 the midday check of Monday (fired 17:13Z)

Scheduled check. Watch (17:34Z), case file, attention (top six USAR, AFL, KURA, ORKA, QUIK, INCY), note
`research/desk/2026-12-11/2026-12-14T1734Z.json` (four themes, nine singles, six unexplained, no calls).
- Read first-hand: Athene's 8-K (found through the SEC's full-text search, the way `fdadates` uses it; Athene
  files under its own number, not Apollo's), Ovintiv's 8-K item 5.04 (a client's notice of Principal's
  blackout), Aflac's 8-K, ChronoScale's 8-K and release, Capricor's and EyePoint's 8-Ks. Press: CoreWeave's
  release and two analysis pages, Lincoln's release, the Principal, Kodak and "cyber worries" stories, Bristol
  Myers, gold, the week ahead. Refused and left alone: the "Top Midday Stories" page and a Vanda page (paywall
  marks), BioPharma Dive and Benzinga (403).
- Cases opened: fd9f2be9 (CoreWeave's $4.3bn loan; press only, lead: its 8-K), ee4b08f4 (Athene's incident;
  graded on record though Athene is Apollo's own business, so say first-hand), 2f369590 (Principal's outage
  since about Dec 3 with no end date; on record, from a client's filing).
- Two corrections of the morning note, written into this one: Lincoln's rise had its own news (a release at
  12:00Z that I had not read), so "the insurers lift" was wrong; and the read-through that TeraWulf was better
  placed did not show (-8.9%).
- The watch record keeps only the flagged stocks, so readings for theme names that are not flagged are taken
  by hand with `scanwatch.quote` and `market_close_on` (a table with each stock's ranges from the scan record).
- Explorer Version 54. Full memory save left for the after-close check.

## 2026-12-14 the after-close check of Monday (fired 03:23Z Dec 15)

Scheduled check. Scan recorded (`research/scans/2026-12-14.json`: 2,449 stocks, 88 left out), scan score
(20 scans judged: mean 63.9% and 89.6%; the week to Dec 14 held 56.5% and 86.9%), watch (04:26Z: 2 outside
9-in-10, 5 outside 2-in-3), case file, attention (top six KMTS, ESOA, DFH, NET, WNEB, CIX), note
`research/desk/2026-12-14/2026-12-15T0426Z.json` (three themes, six singles, nine unexplained, no calls).
- Read first-hand: Oracle's 8-K and results release, CoreWeave's 8-K and release, Cloudflare's 8-K and
  release, Kestra's and Energy Services of America's releases. Press: the evening market page, Asia's open,
  the outages list, Principal's restoration, Oracle coverage (three pages), Chipotle, Take-Two, SELLAS,
  Johnson Outdoors, Gencor, RCI. Refused and left alone: the "US Equity Indexes Drop" page (paywall marks),
  two TheStreet pages (403), the Yahoo `/m/` page on Incyte and its rival (robots.txt), a MarketBeat page
  (bot check).
- Cases: 03975889 (Oracle's funding statement, five parts, first-hand), 4fa703f5 (Cloudflare's agreement,
  four parts, first-hand); fd9f2be9 (CoreWeave's loan) raised from press only to first-hand by its own 8-K.
- Nightly records: `ripple record` (82 stocks against their waves, 3 with news; 16 sessions, 4 weeks),
  `expect radar --confirmed --record` for Dec 15 (ORCL, already out) and Dec 16 (HEI, JBL, NDSN),
  `fdadates read/build/calendar/score` (2 new documents, no dates; forward record 1 decision). Desk score: 5
  right of 5 judged, 2 open (NUS, MOD, judged at Wednesday's close). S1 calls: none open.
- `scan score` takes about 12 minutes: run it in the background. A new helper in the scratchpad,
  `readtext.py URL START N`, prints a stretch of a page as the engine reads it.
- Explorer Version 55 (213 strings scrubbed by hand, none with a dollar sign left).
- Full `memory save` (30,321 passages of talk, 253 claims); the set named `2026-12-15` (17 files) is on Drive.

## 2026-12-15 the before-open check of Tuesday (fired 13:10Z)

Scheduled check. Watch (13:32Z, market-wide flag), case file, attention (top six ABSI, KMTS, RLAY, ESOA, KOD,
NET), note `research/desk/2026-12-14/2026-12-15T1332Z.json` (three themes, two singles, four unexplained, no
calls).
- Read: the statistics office's producer-price release (a record; it came at 13:30Z, during the check),
  Absci's and Relay's releases on their 8-Ks, the pre-market movers page, the "correction" page, Oracle's
  resale of the Microsoft cluster (from its call, a press page), the Nvidia China-pause and Nscale reports.
  Refused and left alone: two market pages and a broker-note page (paywall marks), Yahoo `/m/` pages.
- A note marked `verified` must list the filing under `read` with a quote again, even when the case was
  checked the night before: the check refused last night's Oracle and Cloudflare URLs until they were listed.
- The watch's driver line for bitcoin (-5.9% last night, -0.1% this morning) is not reliable across the
  evening: say the doubt rather than report it as a move.
- Explorer Version 56 (213 strings scrubbed; one dollar sign left, a headline's deal price).

## 2026-12-15 the midday check of Tuesday (fired 17:13Z)

- Watch 17:34Z, case file, attention, desk note `research/desk/2026-12-14/2026-12-15T1734Z.json` (four themes,
  eight singles, seven unexplained, no calls). Desk score unchanged: 7 calls, 5 judged, 5 right; says nothing yet.
- Two new detective cases: 7fac10c5 (MetLife's security event, first-hand) and a53fc2ec (Nvidia's payment
  terms: three parts first-hand from its 10-Q of Dec 9, the customers' names press only). On a53fc2ec I first
  wrote a lead saying the newspaper's page was "not read (paywall)" without having tried it; a second lead on
  the same part corrects that. Do not write "tried" for something not tried.
- The morning check missed MetLife's 8-K (filed 11:37Z): MetLife was not flagged, so nobody looked. At each
  check, list the filings since the last check for the themes' companies, not only for flagged stocks.
- A new weakness of the watch: it compares prices and does not allow for a dividend date, so Ares Capital and
  Oaktree Specialty Lending were flagged on the day their quarterly dividends came off (2.6% each). Check a
  flagged high-yield stock's dividend date (the Alpha Vantage connector's DIVIDENDS) before reading it as news.
  A code fix waits for the person's yes.
- SEC answered 429 twice during the check (the desk build and attention read filings at the same time as my
  reads): wait for the engine's own steps to finish before reading filings by hand, and space the reads.
- A press story can be six days behind a filing: the Nvidia terms were in its 10-Q on Dec 9 and the stock
  moved on Dec 15 when a newspaper named two customers. Check the filing before calling a report new.
- Explorer Version 57 (213 strings scrubbed; no dollar sign left).

## 2026-12-15 the after-close check of Tuesday (fired 03:23Z Dec 16)

- The scan read Monday's close and wrote nothing: at 03:57Z Yahoo's daily chart held Tuesday's bar for the
  index but an empty close for every stock and fund (the engine rightly drops such a bar). Still empty at
  04:45Z. On 2026-11-19 the same thing lasted until about 06:30Z. So the order was changed: the watch (04:28Z),
  the case file, attention and the desk note were made against the Dec 14 scan
  (`research/desk/2026-12-14/2026-12-16T0428Z.json`: four themes, ten singles, ten unexplained, no calls), and
  the Dec 15 scan waits for the bars (a background poll, `pollbars2.py` in the scratchpad, and a scheduled
  wake-up). When they are posted: clear the cached daily charts fetched tonight, `scan run --refresh --record`,
  `scan score`, `ripple record`, `expect radar` for Dec 16 and 17, judge S1 calls, explorer, `memory save`.
- Tuesday's closing moves were read from the chart's regular-market price against Monday's close
  (`closemoves.py` in the scratchpad: close and latest trade, percents only), since the daily bars were empty.
- Three detective cases: 7c43ea2d (Oracle's 10-Q: $13.3bn of prepayments to be refunded under U.S. rules of
  November 2026; a $15.7bn supplier loan at 5.50%, undrawn; the supplier's name is press only, second-hand),
  60812a95 (Allstate: AI-driven cyberattacks from Nov 18, its own belief, regulators asking) and dbce890d
  (Principal's blackout Dec 3 to Dec 15). MetLife and Allstate give the same day, Nov 18: a lead to check, not
  a finding.
- A results release and the quarterly report can differ in what they show: Oracle's release (Dec 14) said
  "fully funded" and counted customers' prepayments; the refund of $13.3bn of them was in the 10-Q a day
  later, after the stock had risen 9.9%. Read the 10-Q when it comes, not only the release.
- Not recorded, on purpose: personal matters about an executive carried by two press pages; a person's
  private finances in the pages on Icahn Enterprises (only the company's facts and the public-role
  resignation are kept, with no name); details of an internal Allstate meeting relayed by a press page.
- Desk score unchanged: 7 calls, 5 judged, 5 right; under 30 it says nothing. FDA calendar re-read (113 dated
  events of 73 companies; Corcept's Dec 17 line is still the stale date). Bank check: 0 errors, 29 warnings.
- Explorer Version 58 (213 strings scrubbed; five dollar signs left, all headlines or a filing's own figure).

## 2026-12-16 the before-open check of Wednesday (fired 13:10Z)

- **The scan of Tuesday's close (Dec 15) was never recorded.** Yahoo's daily bars for stocks had an empty
  close from 03:57Z until some time between 13:11Z and 13:33Z on Dec 16 (polled at 04:45Z, 07:02Z, 10:00Z,
  13:11Z, 13:14Z: 0 of 20 each time; 13:33Z: 20 of 20). The engine writes no scan after 13:30Z on the next
  weekday (`scan.OPEN_UTC`), and a run takes 33 minutes, so there was no way to record it. W1c and the
  moonshot record have no reading for Dec 15. The prices were re-read afterwards (`scan run --refresh`), so
  the bank holds Tuesday's close. Three checks in a row (after the close, before the open, and the watch of
  each) were made against the Dec 14 scan. A fix in code (use the chart's regular-market price when the
  daily bar's close is empty) was put to the person at 10:00Z and is unanswered.
- Desk note `research/desk/2026-12-14/2026-12-16T1333Z.json`: four themes, twelve singles, nine unexplained,
  no calls. The test named for the consumer theme arrived (Census, 13:30Z): flat sales, but gasoline -5.3%
  and everything outside cars and gasoline +0.7%. The Census table is a PDF the engine's reader will not
  open (`not a web page`); it was read with `brain.net.fetch` and pypdf, and the note says so.
- Cases: 249bb8a0 (Jabil, first-hand), d1a76f80 (Icahn Enterprises' tender, first-hand), eaf1278e (Praxis's
  complete response letter: press only, with leads: the page read is the company's wire release on a press
  site and no 8-K was on file at 13:40Z). **A correction to the note, which cannot be edited:** its theme 4
  says 'verified from the companies' own releases'; that holds for Alkermes (its filing). For Xenon and
  Praxis the pages read are copies of their releases on a press site, which the detective grades as press.
  Check for their 8-Ks at the next check and say so in the next note.
- A new retail-sales case could not be opened: the detective needs a company as a party. The Census page is
  cited in the note as a record with a quote the engine found.
- Dividend dates explain part of three lenders' falls (ARCC 2.6 points, OCSL 2.8, TSLX 2.5, all ex-dividend
  on Dec 15); FSK's last date was Dec 1, so its fall is not that.
- Desk score unchanged: 7 calls, 5 judged, 5 right; under 30 it says nothing. Explorer Version 59 (213
  strings scrubbed; one headline withheld because it stated a share price; the six dollar signs left are
  company figures, deal sizes or market forecasts).

## 2026-12-16 the midday check of Wednesday (fired 17:13Z)

- Watch 17:36Z against the Dec 14 scan (the Dec 15 scan does not exist): 23 outside 9-in-10 (0.9%), 204
  outside 2-in-3 (8.3%); market_wide false, fear_up false. Desk note
  `research/desk/2026-12-14/2026-12-16T1736Z.json`: five themes, ten singles, eight unexplained, no calls.
- **The correction owed from the morning is in this note's theme 5:** Xenon's release is on file as an
  exhibit to its 8-K of 14:18Z (first-hand now); Praxis had filed nothing on the FDA's letter by 17:30Z, so
  its facts stay press only (case eaf1278e).
- New case 939191a9 (Micron and Apple, about $8.5bn of commitments, production from 2028): press only; the
  page read is their release on a press site; leads: Micron's 8-K or its own investor site (front page had
  no link; `investors.micron.com/news-releases` is a 404; a web search did not find the newswire page). In
  proportion: $2.83bn a year, 2% of Micron's revenue of the last four quarters.
- **A mistake caught before recording:** the draft said Prospect, PennantPark and FS KKR had no dividend
  date this week. The price service's record (the chart with its dividend events) shows PennantPark went
  ex-dividend on Dec 15 (about 3.1%) and Capital Southwest too (1.1%); Prospect's last was Nov 25 and FS
  KKR's Dec 1. The note was corrected: net of dividends the nine funds are down 1.6% to 8.5%. Check the
  dividend dates before writing about any income fund's fall.
- The morning's test of the consumer theme came in split (builders down again with yields up; stores and
  restaurants partly back), so the note moves the builders to a new theme on borrowed money and says its
  weak point: the 10-year is only +0.03 pt since Monday, so the engine's rate links carry 0.2% to 0.5% of
  moves of 8% to 9%.
- Pages refused and respected: Jabil's call highlights (bot check), the Praxis broker page, the OpenAI
  credit page, Jabil's guidance page and the defence page (paywalled marks), two Yahoo `/m/` pages
  (robots), biopharmadive and thestreet and hoteldive (403). A helper `moves3.py` in the scratchpad splits
  a move into Tuesday's and today's parts in percent.
- Desk score unchanged: 7 calls, 5 judged, 5 right; under 30 it says nothing. Explorer Version 60 (213
  strings scrubbed; two headlines withheld, one for a price target and one for a bitcoin price).

## 2026-12-16 the after-close check of Wednesday (fired 03:23Z Dec 17)

- Wednesday's closes were posted (20 of 20), so the scan recorded: `research/scans/2026-12-16.json`, 2,453
  stocks, 84 left out, the first since Dec 14. `scan score`: 22 judged, mean 62.0% / 88.2%; the Dec 9-16
  reading held 42.7% / 75.1%. `scan score` took over ten minutes this time: run it in the background.
- Watch 04:26Z: 1 outside 9-in-10 (MLKN), 5 outside 2-in-3 (MLKN, MCHB, OSK, LEN, TE). It flagged a
  market-wide move because its futures line read +2.5% (an older bar) while the index funds were +0.1% to
  +0.3% after hours; the oil line (+5.1%) has the same weakness. Said so in the note.
- Desk note `research/desk/2026-12-16/2026-12-17T0426Z.json`: four themes (housing verified; AI hardware
  reported; borrowed money inferred; drug data verified), five singles (MLKN, TE, IEP, EGHT, BKV), eleven
  unexplained, no calls.
- Cases: eaf1278e (Praxis's FDA letter) moved from press only to FIRST-HAND on its 8-K of 21:01Z; new case
  b8bd3607 (Lennar's quarter and guidance), first-hand on its release exhibit.
- **The test named at midday for the borrowed-money theme failed to confirm either cause.** Treasury's own
  curve (read through the engine's source module; the Treasury's page shows no rows to the page reader and
  its CSV is refused as "not a web page", so the note cites the page without a quote): two-year 4.72, 4.67,
  4.71 on Dec 14, 15, 16; 10-year 4.86, 4.84, 4.90. HYG and JNK were flat on both days. A market page gave
  Wednesday's 10-year as 4.84% (Tuesday's figure): the record contradicts it.
- **A mistake of mine, corrected in the note:** the midday note said FS KKR had no dividend date this
  week; the chart's dividend events now show Dec 16 (about 4.3%). ARMOUR was ex-dividend Dec 15 too. From
  now on use dividend-adjusted closes for every group table: `daymoves.py` in the scratchpad reads the
  bank's adjusted closes for all scan stocks (Tuesday, Wednesday, two sessions) and `divs.py` lists
  dividend dates as a percent of price. `qcheck.py` tests quotes with the detective's reader before
  `desk check`.
- Read and used: Lennar's 8-K exhibit, MillerKnoll's, Praxis's 8-K, Prospect's 424B5, Brighthouse's 8-K
  (a loan), Flex's 8-K (Axiom's $2.0bn preferred done; separation Jan 4), 8x8's S-3, an exit Schedule 13D
  on Immersion (the holder is not named in the note), BKV's and EyePoint's 8-Ks, GRAIL's 424B5, the Census
  retail-sales page, the builders' index page. Several market pages carried claims about a chief
  executive's private life: not recorded, not repeated.
- Refused and respected: the Yahoo page marked paywalled (the close's market summary), Yahoo `/m/` pages
  (robots), marketbeat (bot check).
- Other records: `ripple record` (30 stocks against their waves); `expect radar --report 2026-12-17
  --confirmed --record` (ACN, FDS, GIS; LEN already out); `fdadates read/build/calendar/score` (2
  decisions closed; says nothing; Corcept's and Praxis's stale dates still listed); `brain check` 0 errors,
  29 warnings. Explorer Version 61 (206 strings scrubbed, no dollar signs left).
- Desk score: 7 judged, 5 right of 7, Brier 0.209. "Right" counts the event happening: the two newest calls
  gave a 5% move in Nu Skin and Modexus a 6% and 7% chance and neither moved that much.

## 2026-12-17 the before-open check of Thursday (fired 13:10Z)

- Watch 13:32Z against the Dec 16 scan: 4 outside 9-in-10, 10 outside 2-in-3; a market-wide move flagged
  (the funds +1.3% and +1.9% do show it; the futures line read +2.2% against +1.2% to +1.3% on a market
  page: the older-bar weakness again).
- Desk note `research/desk/2026-12-16/2026-12-17T1332Z.json`: six themes, three singles, seven
  unexplained, no calls. Builder `mknote_pre1217.py` in the scratchpad; new helper `pre.py` prints any
  stock's move since the close from the latest explorer build (percent only; `--top N` for the extremes).
- Read first-hand: Accenture's, General Mills' and CarMax's results releases on their 8-Ks; T1 Energy's
  prospectus supplement. Read as copied by a news site: Merck's and Moderna's release, T1's pricing
  release, the index provider's release on SS&C. Records: the Bank of England's site (rate held at 4%),
  the Senate banking committee's hearing page (export controls, 9:00 in Washington).
- Not read: the euro area's decision (its site still showed September's rates), FactSet's release,
  Methode's 8-Ks, FuelCell's results, jobless claims. Three Yahoo pages marked themselves paywalled and
  were left alone.
- **Dividend lesson again:** a fresh read of dividend dates showed Oxford Square's monthly pattern (the
  16th, about 5.1% of its price) with no December date posted, while it fell 5.5% on Wednesday and 5.8%
  before the open. Last night's note counted it among three funds still falling; this note withdraws it
  until the date is posted.
- The Artifact tool refused the explorer publish until the published `data.json` had been read in this
  session (after a context summary it no longer counts the earlier publish): read it with action read
  and path data.json, then publish. Version 62.


## 2026-12-17 the midday check of Thursday (fired 17:13Z)

- Watch 17:34Z against the Dec 16 scan (2,453 checked; 7 outside 9-in-10, 46 outside 2-in-3; market-wide
  flagged). Desk note `research/desk/2026-12-16/2026-12-17T1734Z.json`: six themes, nine singles, eleven
  unexplained, no calls. Desk score unchanged: 7 judged, 5 right, Brier 0.209, says nothing under 30.
- What I got wrong this morning and said so in the note: I called Accenture's report good from its
  bookings and its unchanged year and did not set its next-quarter revenue range against expectations;
  the stock turned on that range (+5.2% before the open, -2.5% at midday). I also wrote the builders
  were 2% lower before the open; by midday they were flat (thin pre-market prints).
- Corrected before recording: "five new stocks outside 9-in-10" was six (T1 Energy too); I dropped a
  claim that Methode had recovered its whole Dec 10 fall, because the case file's daily moves and its
  market value figures did not agree; Lennar's delivery plan is a news page's figure, not first-hand.
- New helper in the scratchpad: `links.py URL PATTERN` lists a page's links (used to find the ECB's
  decision page and the Senate testimony PDF from the pages themselves, never from memory).
- A second price source (the Stocklake connector, delayed quotes) is a quick check that a large
  unexplained move is not a stray print; used for Arbor and Rackspace.
- The explorer needed one headline withheld by hand (it stated a share-price target). Version 63.
- Commit 2595e42 (watch, note, attention record).

## 2026-12-18 the after-close check of Thursday Dec 17 (fired 03:23Z Friday)

- The session's worker restarted at about 03:45Z in the middle of the scan: the run was lost with
  nothing recorded; disk, scratchpad and `var/` survived. Re-ran it.
- LATE BARS AGAIN: the scan recorded 1,579 stocks, not about 2,450 ('881 no price on the reading
  day'). The price service had posted Thursday's daily bar with an empty close for about 870 stocks,
  mostly newer listings (as on Nov 19 and Dec 15). The record rule lets a later run add the missing
  stocks before the next session opens (13:30Z): poll, then delete tonight's cached daily charts in
  `var/cache` (the `.json` beside each `.gz` holds the URL and fetch time) and run
  `scan run --refresh --record` again. Moderna, Wolfspeed, Rackspace, Uniti, Coinbase and others were
  not in the scan the note was held against, so they could not be members of its themes.
- After-hours watch 04:15Z: SPY -0.4%, QQQ -0.7%; 1 outside 9-in-10 (Progress Software -17.8%). Its
  futures line said +3.7% (older bar) and I now read its driver lines (oil, gold, bitcoin, dollar)
  the same way: a page header showed crude -0.3% where the watch said oil +3.0%.
- Desk note `research/desk/2026-12-17/2026-12-18T0415Z.json`: six themes, one single (Progress
  Software, verified from its 8-K), two unexplained (Ribbon, CompX), no calls. Desk score unchanged: 7
  judged, 5 right, Brier 0.209, says nothing under 30. Scan score: 23 judged, 2-in-3 held 62.3%,
  9-in-10 88.5%.
- Correction recorded in the note: Oxford Square's dividend date was Dec 17 (5.5% of price); the price
  service posted it only after my midday check, where I had written there was none.
- The promises card misread Progress Software's preliminary revenue ($288M for the quarter just ended)
  as a new promise for next quarter: one more reason to check `[g:T]` lines against the release.
- Pages read tonight again carried claims about people's private lives; nothing of that is recorded.
  Micron's call summary page was behind a bot check: not read.
- New helpers in the scratchpad: `daymoves2.py PREV DAY` (dividend-adjusted session moves of every
  scanned stock from the bank's bars), `dm.py DAY T...`, `closes2.py PREV T...` (regular-session close
  in percent for stocks whose daily bar is missing), `pollbars3.py DAY N` (polls 20 symbols for posted
  bars).
- Expect radar for Dec 18: Darden's card recorded; Nike's slot had passed. FDA dates: 113 events of 73
  companies; next Mineralys Dec 22; forward score 2 decisions, says nothing. Explorer Version 64.
- Commit 44a9a37 (scan, watch, note, attention record, earn_calls).


## 2026-12-18 Thursday's scan completed (06:26Z-07:05Z Friday)

- The price service posted Thursday's missing daily closes at 06:26Z (the two polls read 1 of 20 until
  06:21Z; Nov 19 was also about 06:30Z). Cleared the 2,639 daily-chart cache entries fetched that night
  and ran `scan run --refresh --record` again: `research/scans/2026-12-17.json` now holds 2,452 stocks
  (938 listed after 2010), 85 left out (5 with no price on the day). The first 1,579 rows are unchanged;
  873 were added, stamped 06:54Z, well before the 13:30Z limit.
- New at the top with the full list: T1 Energy (20%+ day 26.6%), Chaince Digital (27.9%), Annexon
  (23.5%), Evolution Metals (EMAT, 23.2%), Red Cat (16.1%), Wolfspeed (14.1%), Rackspace (14.0%).
  Their recent sessions look like real trading, not broken prices. Typical stock now 2 in 3 within 5.2%.
- `ripple record` for Dec 17: 46 stocks moved against their waves (3 with company news), 448 controls.
- Explorer Version 65: 2,452 stocks; the 873 added ones show ranges but no move or reasons, since the
  04:15Z watch read only the first 1,579. The before-open watch will read all of them.
- Lesson kept: on a late-bar night, run the first scan anyway (it gives the note its members), poll,
  then re-run before the open; a 06:40Z check-in is about the right time.

## 2026-12-18 the before-open check of Friday (fired 13:10Z)

- Watch 13:31Z on the full scan (2,452): one stock outside 9-in-10 (Progress Software), seven outside
  2-in-3; desk note `research/desk/2026-12-17/2026-12-18T1331Z.json`, five themes, three singles, four
  unexplained, no calls. Desk score unchanged (7 judged, 5 right, Brier 0.209; says nothing under 30).
- Read first-hand: Micron's 10-Q (capex plan; customer deposits of $26.69bn; $172bn of committed
  purchases) and its S-3ASR; Darden's release; T1 Energy's 424B5; a First Advantage Form 144; Sharon
  AI's 8-K. Micron case af64cb49 now 4 of 5 parts first-hand; new case 03c0df1c (T1 Energy).
- Corrected last night's reading of Micron: the simple memory-cycle fear is answered by the take-or-pay
  contracts and deposits; the risk I now name is the customers' funding (my inference, no source).
- The engine's weaknesses seen again: SPY's own dividend date (third Friday of the quarter) not allowed
  for; Oxford Square +5.8% the day after its dividend; pre-market flags on small stocks with no news;
  the futures line (+0.7%).
- A page again carried claims about people's private lives and a named person facing charges: nothing
  of that is recorded. Two market pages were marked paywalled: not read.
- Explorer Version 66 (2,452 stocks with a move; reasons for the first 1,579 only, as the build says).

## 2026-12-18 the midday check of Friday (fired 17:13Z)

- Watch at 17:34Z against the Dec 17 scan (2,452 stocks): SPY +1.2%, QQQ +1.3%, IWM +1.2%, VIX -11.4%;
  a market-wide move flagged; 4 outside 9-in-10, 47 outside 2-in-3. Recorded
  `research/scans/updates/2026-12-17/2026-12-18T1734Z.json`; attention and the desk note under the same
  stamp; no calls. Desk score unchanged.
- Read first-hand: Carnival's release (8-K exhibit, 14:16Z). Read as pages: the live market page,
  consumer sentiment (56.4), the memory makers after Micron, Credo, Royal Caribbean, Accenture, Nike,
  Darden's record high, Perella Weinberg, a bank's 2027 software outlook, Palo Alto's purchase,
  Google's security model, BlackBerry, Ryman, Progress, the quantum stocks. One page marked itself
  paywalled and was not read; three robots-disallowed pages were not read.
- New cases: 5c2d8eed (Carnival: 3 of 4 parts first-hand; the analysts' consensus is press only) and
  4928d09d (Perella Weinberg's reported departures: press only, lead written). No banker is named.
- Said plainly in the note: my morning test on Carnival was badly posed and did not hold; the
  Winnebago-to-Thor read-through failed; the 'relief fades within days' guess is wrong so far; the
  morning's -5.0% for BlackBerry was a pre-market reading I should not have leaned on.
- Filings since 13:30Z for the themes' companies: Carnival's 8-K only (and an officer's ownership form
  at Farmers National). Web searches found nothing dated today for Praxis, 8x8, Jack in the Box, Arbor.
- Explorer Version 67 (2,452 stocks with a move from the 17:34Z check; the midday note's themes).
- Engine weaknesses seen again: the futures line (+2.6%); SPY's dividend date; pre-market stray prints;
  the promises line on Progress; ePlus's industry too broad.

## 2026-12-18 against-the-analysts readout 3 of 3 (fired 21:47Z)

- Accounts re-read for the 24 companies (`brain ingest T --skip filings news prices`): new quarters for
  AVGO and PLAB; MU's 10-Q (filed Dec 18) is not in the SEC's data feed yet (fetched fresh at 21:48Z),
  JBL's and ADBE's accounts are not filed. `promises build` with no tickers: 1,302 promises of 29
  companies. `against score`: recorded 24, judged 19, void 2; closer in 68% against 32%; median miss
  0.87% against 1.56%; beat the analysts in 95%; ranges held 79% and 100%; under 30 judged lines it
  says nothing yet.
- By hand from the releases, labelled: Jabil $12,546M (brain closer; above the brain's 9-in-10 range),
  Micron $63,610M (analysts closer; the brain 11.2% too high, below its 9-in-10 range), Adobe $6,866M
  (analysts closer). With them: 22 companies, 14 to 8 (64%), median miss 1.06% against 1.68%, ranges
  held 73% and 91%.
- No code changed; `research/against_calls.jsonl` unchanged. JBL, MU and ADBE remain to be judged
  officially once their accounts reach the feed.

## 2026-12-19 the after-close check of Friday Dec 18 (fired 03:23Z)

- Scan recorded at 03:55Z in one run (2,452 stocks, 85 left out; no late bars this time). Watch at 04:16Z;
  desk note `research/desk/2026-12-18/2026-12-19T0416Z.json` (8 themes, 6 singles, 15 unexplained, no
  calls); attention, ripple record (80 against their waves), moonshot score, report radar for Dec 21
  (none listed), FDA dates, S1 calls (none open), explorer Version 68.
- New case 1a5dbba1 (cannabis ruling, press only; lead: the DEA's page of the hearing's orders did not
  list the recommended decision at 04:26Z).
- Said plainly as wrong or unsettled: my midday 'Winnebago recovered' (it closed -6.0% again); my midday
  confirm on Micron was half met (it ended above Wednesday's close); relief neither faded nor held as a
  group. I considered a call that Huntington Ingalls' after-hours print would revert and did not record
  it: a second data service already showed the price back at the close, so it would have padded the
  record with a near-certain call.
- Pages refused and respected: the cannabis tax-relief page and the Icahn 'activist action' page (closed
  to automated readers), the Nike hiring-freeze page (paywalled), a Winnebago call page (bot check).
- No code changed. Still open with the person: fixes to the watch (futures line, dividend dates, stray
  late prints), the FDA calendar's stale dates, the explorer's price phrases.
- Full `memory save` (34,518 passages of talk, 411 claims); the set named `2026-12-19` (19 files) is on
  Drive. `brain check`: 0 errors, 32 warnings (old prices on a few tickers).

## 2026-12-19 the strain map: the week redone with the quantum machine's way of asking (asked 19:36Z)

- The person asked for the build-up to be redone with "our newly made quantum computer". Memory here held
  none; it is the simulator of the person's other session on branch `claude/upbeat-johnson-ucoh17`
  (`brain/qpick.py`, `research/quantum/`). Read from git, not merged.
- Built `research/strain/strain_run.py` (41 units, ties, strain, the search over 749,398 groups of 5, the
  routine beside the exact answer, 104 earlier weeks) and `stocks_run.py` (2,452 stocks against their
  partners; 3^13 kinds of stock with scrambled weeks). Rules fixed in the docstrings before the first run.
- Found: the week ran along the year's ties; homebuilders and drug makers are the two stretched against
  them; the rally was narrow (the middle stock +0.31% against SPY +3.5%); the rebound was led by the most
  beaten-down wild stocks; nine quiet movers the daily checks never flagged. A strained pair did not come
  back the next week more often than not (49 of 104 weeks). The quantum routine found nothing faster than
  scoring everything (0.4 s), and did not read the exact best.
- First run of `stocks_run.py` used the day cache (rounded to 32 bits), which moved three counts by one to
  four stocks; switched to the unrounded book so a re-run gives the same lines.
- No engine code changed, nothing declared, no call made. `memory/MEMORY.md` has the section.

## 2026-12-21 before the open (check 2026-12-21T1332Z)

- Watch recorded at 13:32Z: 2 of 2,452 outside 9-in-10, 6 outside 2-in-3; the market-wide flag was the
  futures line again (+2.7% against +0.5% on a news page). Desk note recorded, no calls. Explorer Version 69.
- Four detective cases opened: 6ff0286b (lenders' shorter chip loans and Broadcom's backstop: press only,
  but Broadcom's annual report of Dec 16 shows guarantees capped at $43bn and $29bn, first-hand), 4f62652c
  (Vistra's 20-year supply of 1,872 MW to Amazon, first-hand), fb5cfaf1 (FDA approved Mineralys's Lohypto on
  Dec 21, a day before the calendar's date; the FDA's own record not looked up), 23566d50 (Strategy's week:
  $629.5M of stock sold, $68.3M into bitcoin, $328.3M into its preferred, $232.9M to cash; first-hand).
- Unexplained: Viking -17.0% and Accel -15.3% before the open (nothing on file, no cause on any page read),
  CG Oncology, Information Services. Adamas Trust -6.2% is its $0.30 dividend (6.1% of Friday's close).
- Still due tonight: the full `memory save` (it timed out on Dec 19) and a new Drive set.

## 2026-12-21 midday (check 2026-12-21T1734Z)

- Watch at 17:34Z: 3 of 2,452 outside 9-in-10 (Viking -26.0%, Vita Coco -11.2%, Sana +24.3%), 32 outside
  2-in-3. Desk note recorded, no calls. Explorer rebuilt from the midday check.
- The day turned on Washington and China: chip-machinery makers -5% to -6% before a House vote on the export
  bill (case 2d7d8d07, press only); carmakers up on a bill barring Chinese cars (one page); retailers that
  import their goods -3% to -8% with nothing on file (inferred; e.l.f.'s annual report says it sources
  primarily from China, first-hand).
- Viking's morning fall got its cause: AbbVie licensed a rival obesity drug from a Chinese developer for
  $150M upfront (case 12d76717, press only: AbbVie's site refuses readers, no 8-K). Capital One is buying
  Cars.com at $17.00 a share (case 2b3d3adb, first-hand; Cars.com is not in the scan).
- Accel's -15.3% before the open was a stray reading (-2.3% at midday).

## 2026-12-21 after the close (check 2026-12-22T0425Z)

- Scan recorded at Monday's close in one run (2,449 stocks, 88 left out; commit 9b03a3d). Scan score: 25
  judged, mean 63.2% / 88.8%. Watch at 04:25Z: 0 outside 9-in-10, 7 outside 2-in-3. Desk note recorded,
  no calls; desk score unchanged (5 of 7; says nothing under 30).
- The House passed the chip export bill 331-0 (new case 516085c4, press only; the roll call and the
  bill's page not found by search). Machinery makers closed -3% to -4%, above their midday lows.
- Correction to the midday note: GM's rise (+7.4%) has three reported causes (the car bill, a bank's
  note, joining the Nasdaq-100), not one.
- Retailers: cause still unknown. After the fact, on 58 consumer names: Monday handed back Friday's
  rise three times over; not year-end loss selling; they lag the S&P 500 by 7 points since Dec 11.
- Xerox +42.7% (+95% in three sessions) with nothing filed and no story: unexplained.
- An earnings card for KB Home was first written under Tuesday's session (it reports after Tuesday's
  close); the uncommitted line was removed and the card recorded for Wednesday's session instead.

- Full `memory save` ran in the background (1,154 new passages indexed; 35,684 passages of talk). New
  Drive set `2026-12-22`, 19 files, uploaded by file reference. `python -m brain check`: 0 errors, 53
  warnings. Explorer Version 71 (one headline about a person's wealth was left out of the published data).

## 2026-12-22 before the open (check 2026-12-22T1332Z)

- Watch against Monday's scan: SPY -0.6%, QQQ -1.6%; 12 of 2,449 outside 2-in-3, none outside 9-in-10;
  semiconductors' median -4.5%. No market-wide flag; the futures line agreed with the funds this time.
- Desk note recorded, no calls. Chips and China day two: the fall spread from machinery makers to chip
  makers and to the whole AI build-out (optical parts, servers, power). My reading: Monday priced the
  vote, this morning prices that the bill becomes law whatever the President does (veto-proof margins,
  one page) and that China answers (its commerce ministry promised countermeasures). The wider fall,
  beyond the bill's reach, I read as positions being cut (inference).
- Cullinan -13.9% after its data (it read +14.1% last night on the webcast notice). Amrize +5.3% on an
  activist firm's statement. Gilead +4.1% on an FDA approval. Xerox +13.9% more, still unexplained.
- Paychex's results read from its filing (13:35Z). Explorer Version 72 (one headline about a person's
  wealth left out again). The House roll call still not found by search.

## 2026-12-22 midday (check 2026-12-22T1735Z)

- Watch against Monday's scan: SPY -0.8%, QQQ -2.0%, IWM -1.0%; 59 of 2,449 outside 2-in-3, 6 outside
  9-in-10; chip machinery's median -7.9%, semiconductors' -6.0%. No market-wide flag.
- Desk note recorded, no calls. The chip selling deepened after the open and reached chip-design software
  (Cadence -12.2%, Synopsys -10.2%) and optical parts (Coherent -14.7%). Minerals rose on the bet that
  China answers through rare earths. Consumer confidence fell 10.2 points to 92.2; retailers flat.
- Two corrections to the morning note, written into this one: Cullinan's release discloses a Grade 3
  neurotoxicity event and protocol changes (my keyword search had missed it); and pages disagree on what
  happens to the chip bill without a signature (this Congress ends January 3), so 'the signature decides
  less than I assumed' is withdrawn.
- Lesson: a Yahoo page's header shows the market at the time the page is fetched, not at its publication
  time; do not use it to time a reaction. Read a release for safety events by reading it, not by keywords.
- Explorer Version 73 (five headlines' dollar sums replaced, one headline about a person's wealth left
  out). The House roll call and the bill's page still not found.

## 2026-12-22 afternoon (the user asked for the next big move and a trade into Friday)

- Answered: no tested edge in any direction until Thursday's early close. Counts on 2011-2023 (after the
  fact, not a test): after days the big chip stocks fell 4.5%+, the group was higher two sessions later 55%
  of the time (44% when the S&P 500 fell under 1.5% that day). Two paper calls recorded before their
  outcomes: KBH up by Dec 23 at 53% (2a94b510, with a paper trade), LRCX moves 4%+ either way by Dec 24 at
  48% (1a0a8fa4).
- Lead for cases 2d7d8d07 and 516085c4: the chip bill is S.6088, House roll call 382 (331-0, 101 not
  voting), per a trade site; check it against the House Clerk's page. The date of presentment is still
  unconfirmed. The House meets only pro forma on Dec 24.

## 2026-12-22 after the close (fired 03:23Z Dec 23)

- The scan read Monday's close and wrote nothing: Yahoo's daily bars for Dec 22 had empty closes (0 of 20
  test stocks at 03:54Z and at 04:40Z), as on Nov 19, Dec 15 and Dec 17. Order changed as on Dec 15: watch,
  case file, attention and desk note against Monday's scan (`research/desk/2026-12-21/2026-12-23T0436Z.json`,
  seven themes, no calls); the scan of Dec 22 waits for the bars. No scan is written after 13:30Z.
- Cases: the House vote is on record (516085c4, House Clerk roll call 382) and the bill's text was read in
  full (2d7d8d07, 06e0ea9e). New: d7273adb, 8f619e04, c2fad380, c9d5a54a, 8db6f562, 49d4dd14, b9a22f38,
  44a30d1a. c2fad380 corrects a press line: 43% of Marvell's revenue is shipped to China, but most of it to
  customers not based there.
- Caught before recording: 'KB Home cut prices' (its release says it is narrowing its premium to resale
  homes), 'Vistra's Amazon deal last week' (filed Monday), 'oil explains Kosmos' (+1.0 point of +15.5%).
  Lesson: check each sentence written from memory against its page before `desk note`; a note cannot be
  edited.
- The case file's story on Cadence and Synopsys names Anthropic's new models as a second cause. The agent is
  made by Anthropic; the note and the reply say so.
- FDA calendar rebuilt (3 decisions closed, says nothing yet). Desk calls 5 right of 7, says nothing yet.
- **The scan of Dec 22 was missed, the second this month after Dec 15.** Yahoo's daily bars for Tuesday still
  had empty closes at 12:51Z on Dec 23 (polled from 03:54Z), and a scan (about 33 minutes) could no longer end
  before 13:30Z, the engine's last moment to record one. There is no `research/scans/2026-12-22.json` and none
  is to be written afterwards. Wednesday's checks run against Monday's scan. Once the bars are posted: `ripple
  record` for Dec 22 (before Wednesday's close), judge the PAYX card.
- Found while waiting: the same Yahoo response holds Tuesday's 4 p.m. price in its `meta` block
  (`regularMarketPrice`, stamped 21:00Z Dec 22) while the bar's close is empty. A fix would fill the empty
  close from it when the stamp is that session's close. It is a change to the price reader, so it waits for
  the user's yes. 30 such prices were saved locally to compare with the bars when they come.

## 2026-12-23 before the open (fired 13:10Z)

- Watch, case file, attention and desk note against Monday's scan (`research/desk/2026-12-21/2026-12-23T1332Z.json`,
  seven themes, nine singles, ten unexplained, no calls). Explorer Version 75.
- **Correction of Tuesday night's note:** Cadence's and Synopsys's fall was put mostly on the chip bill, with only
  Anthropic's release as the second cause. OpenAI had launched a chip-designing model on Monday; pages and the
  shape of Tuesday's prices (Cadence slid all day, Lam opened at its worst) fit the AI story better. Against it:
  Cadence hardly moved on Monday afternoon when the news came out. Lesson: when a group falls more than the news
  explains, search for its own news before settling on the shared one.
- New cases: 7d4743f8 (China's reported rare-earth plan), 27b3f4fa (Lam and Chinese rare earths, first-hand),
  ff9a8b78 (AI behind the design-software fall). Marvell/Lumentum vote on Feb 9, 2027 (d7273adb).
- After the fact, one episode: on Oct 10, 2025, the session after China's wider rare-earth rules, LRCX -6.8%, KLAC
  -6.7%, MP +8.4%; by Oct 17 LRCX was back level and USAR 10.7% below its price of Oct 9.
- Early flags checked by the number of minutes traded: WH four minutes at one price, ROCK one trade. Yahoo still had
  no Dec 22 closes at 13:38Z. Pending: `ripple record` for Dec 22 before the close, the PAYX card, KBH's result to the
  person after the close.
- Two attention files (04:36Z and 13:32Z) quoted a news page naming AI models; the names were replaced with "[model
  name left out]" after the push, so the first versions stay in the git history. Before committing an attention file,
  search it for model names and stop on a match.

## 2026-12-23 midday (fired 17:13Z)

- Watch, case file, attention and desk note against Monday's scan (`research/desk/2026-12-21/2026-12-23T1735Z.json`,
  six themes, three singles, thirteen unexplained, no calls). Explorer Version 76.
- **Errors in the recorded note, which is never edited** (a script holding the fixes stopped halfway and the next
  command recorded the old draft): (1) it says Coherent makes indium phosphide wafers itself, which softens the blow:
  wrong. Its reports list those wafers among the parts it buys and say it is adding capacity that runs on the
  material amid an industry-wide shortage, so its need is rising. (2) Powerfleet was in its second session down, not
  its third. (3) TOP Financial was in its seventh session down in a row, not its sixth. (4) "near its low" for Anavex
  has no source in the case file, which says 89% below its yearly high. (5) Abacus: nearly all of the fall was today's,
  not all. Tonight's note opens with (1). Lesson: join the steps with `&&` or `set -e`, and record only after the
  corrected draft has been checked and searched for the old sentence.
- **Correction of this morning's note:** the optical-parts makers have a real Chinese channel. AXT's 10-Q: all three
  wafer lines need export permits from China's commerce ministry, indium phosphide permits are its largest challenge.
  Coherent's 10-K lists the wafers first among bought parts. That China slows permits now is one brokerage's
  expectation (case c9d1c523, a lead).
- After the fact: by usual size of move, since Monday the calmest fifth of 2,449 stocks had a median of +0.5% (66%
  rose), the jumpiest -2.7% (26% rose), and -2.0% without chip, electronics and computer makers. The selling is wider
  than chips.
- Hub Group's own 8-K: the auditor objects to the removal of the independent directors overseeing the accounting
  review; Nasdaq began a delisting process on Sep 16 (case 8db6f562). Abacus's late 10-Q: it reviews how it booked
  credits to fund investors.
- Engine weakness seen: the ticker TOP was tied to other movers by headlines holding the word "top".

## 2026-12-23, an experiment the person asked for: one trade from midday to the close

- Asked: "based on only info you had till last message above, which trade would you have chosen, no peeking in future
  and then what would have happened till todays close. just an experiment."
- Written and committed BEFORE any price after the midday message (17:46Z) was looked at. An experiment made after the
  fact in time, so it is not a forecast and enters no score.
- **The trade: buy KB Home (KBH), 100 dollars, no borrowing.** In at the first one-minute price at or after 17:50Z
  (12:50 p.m. New York), out at the 4 p.m. New York close. Before costs.
- Why: it is the only direction already on record (up by today's close, 53%, made on Tuesday), so it cannot be a pick
  bent by hindsight. It rose on a miss, on low guidance and on the weakest new-home sales since 2022, which suggests
  the bad news was expected. My chance that it ends above the entry: 52%. No tested edge.
- Runner-up, not chosen: selling USA Rare Earth short (a jump on a report nothing confirms; the October 2025 jump
  faded). Passed over because a short sale borrows shares and one headline can double the loss.
- **Result (looked up at 23:06Z, after the choice was committed as b0eb811):** KB Home from 12:50 p.m. to the 4 p.m.
  close: -0.45%, so 100 dollars became 99.55 (low -1.9% on the way). SPY over the same time +0.37%. The runner-up,
  USA Rare Earth sold short, would have made +15.4%: it lost about 15% between 3:40 and 3:50 p.m., when the
  administration's six-month extension of the trade truce with China was reported. That timing match is mine; do not
  present the short as a call that was made.
- The recorded call of Tuesday (2a94b510, KBH up by the Dec 23 close, 53%) came in: +2.3% from where it was made.
  The gain had been made by midday; buying at midday was late. Rare earths' "kill" test of the midday note (a word that
  the pause on the 2025 rules stays past January 10) looks met: verify the extension's terms at the after-close check.

## 2026-12-23, evening: the whole market as one state

- Asked (about 23:16Z): cover the whole market at once with the quantum simulator, and backtest it with HFTENGINE.
- HFTENGINE read, built and run outside this repo: one crypto coin's order book, minutes at a time, no stocks, no
  profit figure. Not usable for the bank's stocks. Its lesson (costs, delay, fills) went into our own backtest.
- Rules committed (71524ec), checked on random prices (finds nothing; later prices change no earlier pick), then run
  once on 2011-2023. None of four questions passed. Checked by hand apart from the program: the plain "50 that fell
  most" beat the average stock by 0.34% a week before costs (t 2.9), the same story.
- Tonight's map (`research/wholemarket/out/map_2026-12-23.out`): 65% of stocks rose; over five sessions SPY +5.8%, the
  middle stock +3.0%, 80% rose; about half of the five sessions' state is told by the past year's patterns; separate
  themes 16.1, an ordinary number. It used the 4 p.m. prices for Dec 22 and 23, not the bank's closes.

## 2026-12-24, early (Wednesday's after-close check)

- Yahoo's daily bars had no closing price for about a third of all stocks (checked every 8 minutes from 03:26Z to 04:25Z:
  the same third each time). The scan was run anyway: 1,572 stocks recorded, 887 left out as "no price on the reading
  day". Second night running (Dec 22's scan was never made). The price itself is in the same answer from Yahoo, in
  another field; the offer to change the reader is still open with the person.
- Case 7e9116fb opened (the truce to July 10, 2027): part 4 on record (the bill's 150 days), part 1 press only, part 2
  contradicted by the press (China had not confirmed), part 3 unverified.
- `ripple record` wrote a reading with 0 stocks; checked, and the missing stocks had been read as unmoved (Anavex -1.6%
  against a real +29%). Dropped before commit. Dec 23 has no reading unless the closes come before Thursday's close.
- Planned corrections to the midday note were checked against the bank's closes before recording: two of five were
  themselves wrong (Powerfleet's third day down was right; TOP was a fourth, not a seventh). Green Thumb was -2.5%, not
  -10.3%, and was taken out. Check a correction as hard as a claim.
- One market page (stocktitan.net) answered at 03:43Z and refused at 04:28Z: not retried, cited without a quote.
- Note recorded, no calls. KBH paper call right (+2.3%). Explorer Version 77.

## 2026-12-24, 06:20Z: the price reader

- The person said yes ("Fix price reader"). A blank latest close is now filled from the chart's regular-session price under
  strict conditions; new tests cover the cases (open session, delayed quote, earlier day, outside high and low, no
  trades). Full suite in three parallel parts: 1,288 tests, all pass, about 70 seconds.
- Dec 23's scan completed (878 added, 2,450 stocks). Yahoo began posting the real closes during the re-read, which gave a
  direct check: 406 of 406 filled prices equal the real close.
- Two of my own guesses were wrong and were caught by checking: that Yahoo leaves out dividends while the close is blank
  (written in docs/SCAN.md for a few minutes, removed), and that a stale saved table caused the low count in the ripple
  reading (it was simply a calm day; no code changed).

## 2026-12-24, the half day (three checks), and the evening of 2026-12-25 UTC

- Before the open: Yahoo's feed still gave Wednesday evening's prices; said so, used Stocklake. Midday: the feed worked.
- Midday's note was recorded at 17:38Z, the minute NBC published that the President will sign the chip bill. It said no
  decision was found. True when read, out of date when sent. Lesson: search the one open question again right before
  recording a note, not only at the start.
- After the close: scan of Dec 24 recorded (2,449), 27 scans judged (64.3% / 89.4%), Lam call missed (+0.2%), note with 19
  checked quotes, no calls, ripple reading 0 stocks (checked: a calm day, storm 0.63, four stones, prices complete).
- Three things that looked like results and were not: "bitcoin +4.9% since the close" (from Wednesday's close; +0.1% since
  Thursday's), five after-hours movers (one stray price each), and the mosaic's 0 of 25 share sales (papers not read).
- Two FDA dates in our calendar were out of date (Praxis, Cogent); found by reading the companies' own pages.

## 2026-12-25, Christmas (two checks, US markets closed)

- Before the open: no trading. Read the Federal Register: the US pause on its 50% rule and China's rare-earth pause both end
  on January 10 (case be6540be); the chip bill's text also bars parts to China's own machine makers (case 8156da45).
- Midday: corrected two of my own claims (fund money did come into bitcoin on Thursday; the parts rule does not explain AMEC,
  which was not found on the blacklist). Found ACM Research, the New York stock the parts rule reaches (case 70e65837).
- Lesson: an explanation that fits one case should be checked against the nearest case it should NOT fit (Naura against AMEC)
  before it goes into a note.
- One page read in the morning later answered with a bot check; not worked around, another page gave the same figures.
- After the close: no session, so no scan. Found that the SEC had been closed on Thursday too, though stocks traded: "no filing" in
  three notes was empty; said so. Read the bill's own words on what the President can soften (chips yes, machines hardly).
- Lesson: before reading "no filing" as evidence, check that the SEC was open (its EDGAR announcements page lists closures).

## 2026-12-27, the SEC-closed warning

- The person said "Add SEC closed warning". New `brain/edgarhours.py`, wired into the watch, the desk's case file, attention and
  the explorer; 11 new tests, the whole suite (1,299) passes; a live check on three stocks printed the warning.
- Built from the SEC's own list of 200 notices and its daily index, so the rule was checked on eight years, not on one week.
- Found while reading the code: when the SEC could not be reached, the check printed "no filing". It now says the list could
  not be read. Lesson: a failed look must never read like an empty one.

- Later the same day: went over what the engine does and lacks (57 finished tests: 14 pass, 43 fail), then compared data plans. A free
  database (DoltHub, post-no-preference) closes most of three gaps at once: past option quotes, analysts' forecasts since 2017 and prices of
  companies that are gone. Downloaded and checked, not taken on trust. Earlier notes said these needed a paid plan: wrong for most of it.
- Lesson: look for a free public copy, and measure it, before telling the person that something must be bought. And one lookup at a time on a
  free server: my five at once brought its web interface to a stop, and the download was the right way in.

- Evening: "yes, load the free data and run the test". Loaded the free set and ran O2a-O2d: our sizes against real option quotes. All four
  FAIL. The options knew what we knew and ranked the moves better.
- Two traps met on the way: a contract's later quotes are missing about half the time (so pairs are held to expiry and settled on the
  stock's close), and a quote that is off by chance looks like skill, because the same error sits in the ranking and in the return (so
  the knowledge tests read the ratio off the next expiry). On 2019-2023 that error was about half of the apparent skill.
- Exporting 30 million prices in one query ran out of memory; a year at a time works.
- Lesson: "size is what we forecast well" was measured against each stock's own history. Against the market's price for size it is
  nothing extra. Every skill has to be held against the price, not only against a simpler model.

- Night: "so, do we have all the data we needed and also the live news". Counted rather than guessed: prices for every stock sampled (to
  Dec 24), filing lists for 2,512 of 2,537 companies, but accounts for 9 and earnings releases for 2 of 150 sampled companies (I told the person 0: my count looked under the wrong name; corrected the same night): the Dec 11
  reset's loss is still open. News: read at three checks a weekday and on request, never a constant feed; none runs at weekends.
- The look itself found news minutes old: the President said on Sunday Dec 27 that he will NOT sign the chip bill after all, and will not
  veto it; AP says it becomes law on Jan 1 without him (case c9f34862, press only; the White House pages listed nothing at 22:25Z).
- Lesson: this turned over a point the last note rested on, on a Sunday, when no check runs. A gap in the news is widest at weekends.

## 2026-12-28 (night)

- "load the four free sets after the releases": customers, prospectuses, insider trades and FDA dates are queued behind the releases, which
  are still loading (all 2024-on are in; about 63,000 older ones were left at 02:39Z). The insider loader was tried on a scratch bank
  first: two quarters, 6,899 trades of 253 companies, and 51 recent forms, none failed.

- By 11:10Z everything was in: releases, then prospectuses, insider trades, FDA dates and customers (counts in MEMORY.md). The two-hour
  limit stopped the queue five times; each time nothing was torn and it went on from where it stopped. The SEC's search page refused one
  FDA request (HTTP 403) and answered the same request later.
- Comparing with the sizes before the reset, not only checking that the loaders ended, showed what was still short: 456 report days of
  about 30 companies that are gone (their old prices are no longer served), and an older gap nobody had measured: the filing lists hold
  only the latest thousand filings, so about 24,700 older reports at 1,262 companies were never on them, the big banks' most of all.
- Lesson: "every release on our list is loaded" is not "every release is loaded". Check the list itself against something independent
  (here, the filing dates in the accounts).

## 2026-12-28 (evening, the three machines)

- "go to this session(Quantum neural network exploration) and get wave computer and quantum computer model and how it is
  using all 3": read that session and its branch at `b90cf81`, copied the wave computer and the quantum machine into
  `research/machines/` (byte for byte), installed `scipy` and `torch`, and ran both here. Then ran one of OUR jobs on all
  three (`research/machines/ours_run.py`): the partner table of 128 scan stocks. Wave pass off the CPU by 1.2e-14;
  quantum search found the most-linked of 8,192 pairs in a mean 97 looks, 20 of 20. Written up in `docs/MACHINES.md`.
- The honest line, from their own readings and ours: the chain works, each junction costs what the next machine saves,
  and loading measured numbers is where our work actually lives. No edge, no speed-up, nothing declared.

## 2026-12-29 (after Monday's close)

- Full check: scan refreshed and recorded (2,447 stocks), watch recorded, desk note with 3 themes, 2 singles, 11 unexplained and ONE call
  (XRX down 5%+ by Jan 5, 60%), attention, ripple record, FDA calendar, moonshots and scan scores, explorer updated (seq 86).
- Two honest catches of the night: Yahoo's `chartPreviousClose` pointed at Dec 23, so my first index table was wrong (fixed from the daily
  bars); and my hunch that the day was a junk rally was WRONG - cheap, beaten-down stocks as a group fell, the big winners were their own.
- New case 8517f01b (Coinbase's $86m), new lead on c9f34862 (the bill's own status file).


## 2027-01-02 (the cell on three machines, and the latest push)

- "look at the cell part with 3 components working (cpu, wave and quantum computer (virtual)) and latest push and run it on the
  cell like it was intended to." Read the machine branch's head: the cell part is its experiment 59 (the smallest living cell in
  three dimensions on CPU + wave computer + quantum machine) and the latest push is `dock_energy.py`, experiment 65's library -
  the wave computer finds the docking poses, the quantum machine works out the energy - pushed there on Dec 31 and never run.
- Copied both (byte for byte, `c3972c5`), installed pyscf, fetched the authors' cell archive from Zenodo (429 three times; a slow
  retry loop got it) and six structure files from RCSB, and ran the cell unchanged: 8 of 9 marks, the same 8 as there, 55 minutes
  of cell life in 600 seconds of computing.
- Then declared TM1-TM8 for the new half, ran a practice pass first, fixed two readings because of it, committed the declaration,
  and ran once (about 6,700 s): 6 of 7 marks hold.
- What the run says, in plain words: the quantum machine's energies are right where chemistry can check them, up to about 32
  qubits, and it has a wall at the salt bridge (22% off, where CCSD(T) needs a second). And energy of this kind does NOT fix
  docking: ranking poses by it was worse than ranking them by shape for 5 of 6 complexes, because a gas-phase table has no water
  in it and charges nothing for burying a charge. It rescued exactly the one complex whose interface really is a salt-bridge
  network (barnase with barstar, 19th by shape, 1st by energy).
- The join to the cell: its four contacts are measured on-rates - how fast two molecules meet, not how tightly they hold - so the
  energy layer changes none of the cell's numbers. The chain works, each junction is checkable, and it is still no edge.
- Two honest notes: TM3's first form failed in practice (in a minimal basis the water dimer is repulsive at 2.8 A) and was
  narrowed to the charged pair BEFORE the run; and the printing of TM8 crashed on a null in my own glue, so that block and the
  marks were printed again by the same code after a one-line fix, which the output file states.
- Lesson: practice is what keeps a declared reading honest. Both bars that moved, moved before the run and for a measured reason.
