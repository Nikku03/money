# The detective: believe nothing unless verified

Asked for on 2026-12-01: "we need to be detective, look at everything, believe nothing unless verified. so for
example the 2 trades we took, one was phase 3 results and the other was spacex revenue report, so we took the data
present on web and also verified it on our own. digging into company, its products in and out, sale figures and
everything we could see and analyse. so it needs to do that too. and connecting the things is important."

Until then a desk note could call a cause "reported" because a news page said so, and nothing checked that the page
said it, or asked whether anyone had read the record behind the page. Three pieces close that gap.

```
python -m brain detective open "the claim" --party HUT --part "one checkable statement" [--part ...]
                               [--said-by URL] [--amount 7.2e9 --years 18] [--site investors.example.com]
python -m brain detective read URL --find "words"     # what the reader sees, to quote it exactly
python -m brain detective check ID --part N --url URL --quote "the record's own words" --verdict confirms|contradicts
python -m brain detective lead ID --part N --where "where the record should be" --tried "what was tried"
python -m brain detective show [ID]      # each part's standing, the quotes, the leads, the sum in proportion
python -m brain detective list [--open]  # every case, the weakest first
python -m brain detective connect [T]    # who is tied to whom, by which claim, and how far it is verified
python -m brain products show TICKER     # what it sells: revenue by product, segment, region, large customer
```

## 1. A case (`brain/detective.py`, `research/cases.jsonl`)

- **A claim is broken into parts**, each one statement a record could state. "Hut 8 signed a $7.2 billion AI lease"
  is four: it signed an 18-year lease worth $7.2 billion; the tenant develops AI models; the sum counts a yearly
  rent rise; the building is not built yet.
- **A part is checked by quoting a page the engine reads itself.** The engine fetches the page under the web rules
  (SEC with its user agent; robots.txt, paywalls, logins and bot checks respected; a PDF read as text) and refuses
  the check unless the quoted words are in what it read. A check cannot claim a page says what it does not say.
- **A page is graded by where it is**, not by how sure it sounds (`knowledge/record_sources.json`):
  - `record`: an independent public record: a regulator, a registry, a court, or the SEC filing of a company that is
    not a party to the claim;
  - `own`: a party's own words: its SEC filing, its own site, its release on a newswire. First-hand, and interested;
  - `press`: everything else: someone reporting what they read or heard.
- **A part's standing** is the best grade that confirms it: on record, first-hand, press only, or unverified;
  contradicted when a record or a party's own filing says otherwise (the press alone never contradicts a record).
  **A case stands where its weakest part stands**, and its card says how many parts rest on a record or a filing.
- **An open part gets a lead**: where its record should be and what was tried. A record the engine may not read
  (robots.txt) stays a lead a person can follow; it is never a reason to believe the press.
- **A sum is set against the company's own accounts** (the bank's SEC figures): what it is a year against the last
  four quarters' revenue, and whole against the market value.
- **Cases are tied by their parties** (`connect`): who is linked to whom by which claim, and how far that claim is
  verified. An unverified tie is a lead, not a link.

## 2. What a company sells (`brain/products.py`)

The accounts the bank already held are a company's totals. The split is in the data file filed with each report,
where each figure is tagged with the product, segment, region or customer it belongs to. `products show` reads the
latest annual report and the latest quarterly report after it, and gives revenue by product or service, by business
segment and by region, each against the same period a year earlier and as a share of the total; operating profit
by segment where tagged; and customers that bring a large share. Names come from the report's own label file.
It is first-hand (the company's own figures, the annual ones audited) and shows what the company chose to split
out. The company file (`brain file T`) carries its first lines in section 2.

## 3. The desk note

A cause in a note (`docs/DESK.md`) is now one of three kinds:

- **verified**: it rests on a filing the case file read at the SEC, or on a page of a record or of the company's own
  whose `quote` the engine found in it (a page under `read` may carry a `quote`; a quote that is not in the page,
  or a page that cannot be read, is refused);
- **reported**: a source states it, and nobody here has read the record behind it;
- **inferred**: the reasoner's own.

Every recorded note also keeps each cause's best source (an independent record, the company's own filing or release,
press only, none), and prints it.

## What it found on its first day (2026-12-01, six cases)

| Claim as the press had it | Standing | What reading the record added |
|---|---|---|
| Hut 8 signed an 18-year, $7.2 billion lease with an AI developer | first-hand (its 8-K's release) | The tenant is unnamed and the lease itself is not filed: the 8-K's "material agreement" item covers a different deal. The sum counts a 3% yearly rent rise; the building is due in Q2 2027. $400 million a year is 1.3 times Hut 8's revenue of the last four quarters; the whole sum is 95% of its market value |
| Hut 8 will take over American Bitcoin's sites for $460.7 million | first-hand (the 8-K) | American Bitcoin is Hut 8's own controlled affiliate. $460.7 million is the most it could pay ($25.0 million upfront, $25.0 million on removal, up to $410.7 million over 36 months). A removal notice went out the same day for about 200 megawatts: the capacity behind the AI lease. The two stories are one |
| SpaceX will buy 4.3 gigawatts of Bloom fuel cells | not verified: 3 of 4 parts press only, the contract with no source | The press cites Bloomberg citing a permit filing. Neither company has filed anything; the Texas permit search may not be read by a program. Bloom's annual report says its factory makes 1 gigawatt a year, to be 2 by the end of 2026: 4.3 gigawatts is over two years of the whole factory |
| Vaxcyte's infant vaccine fell short of some benchmarks | partly verified: 4 of 5 parts first-hand | Its own release: 7 of the 11 smaller shared serotypes met the threshold, two lower-dose groups get an extra dose of Pfizer's vaccine, the functional data come in Q2 2027. The trial registry could not be read by a program |
| Rubrik guided lower and missed what investors hoped for | partly verified: 3 of 4 parts first-hand | Its release confirms revenue and the lower guide. The press page gave the earnings guide as $0.7 to $0.9 a share; the release says $0.07 to $0.09. The "hoped-for" figure is one analyst's account, with no record |
| An AI lab has cracked RSA encryption | not verified | No lab, no paper; the press itself says nobody has shown it; nothing on RSA in CISA's advisories or NIST's news |

## What it is not

A standing says how well a statement is sourced, not that it is true: a company's own release is first-hand and
one-sided. "Confirms" is the reader's judgment; the quote is kept so anyone can judge it again. Nothing here says
what a stock will do: a verified fact is not a forecast, and the tests in `research/RESULTS.md` still decide what
counts as evidence about prices. Records are public ones only; anything that looks leaked or confidential is not a
record and is not stored.
