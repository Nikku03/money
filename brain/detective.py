"""The detective: a claim is believed only as far as a record the engine has read says it (docs/DETECTIVE.md).

    python -m brain detective open "the claim" --party HUT [--party ...] --part "one checkable statement" [--part ...]
                                 [--said-by URL ...] [--amount 7.2e9 --years 18] [--site investors.example.com]
    python -m brain detective read URL [--find "words"]          # what the reader sees, to quote it exactly
    python -m brain detective check ID --part N --url URL --quote "the record's own words"
                                 --verdict confirms|contradicts [--note "..."]
    python -m brain detective lead ID --part N --where "where the record should be" [--tried "what was tried"]
    python -m brain detective show [ID ...]                     # each part's standing, the quotes, what is still open
    python -m brain detective list [--open]                     # every case, the weakest first
    python -m brain detective connect [TICKER]                  # who is tied to whom, by which claim, and how far

Asked for on 2026-12-01: "we need to be detective, look at everything, believe nothing unless verified ... we took
the data present on web and also verified it on our own ... and connecting the things is important."

The method, as fixed rules:

1. A claim is broken into parts, each one statement that a record could state ("it signed a lease", "the lease is
   worth $7.2 billion", "the tenant builds AI models").
2. A part is checked by reading a page and quoting it. The engine reads the page itself, under the web rules (SEC
   with its user agent; robots.txt, paywalls, logins and bot checks respected; a PDF is read as text), and refuses the
   check unless the quoted words are in what it read. So a check cannot say a page states something it does not.
3. Every page has a grade, set by where it is, not by how sure it sounds:
     record  an independent public record: a regulator, a registry, a court, or the filing of a company that is not
             a party to the claim
     own     a party's own words: its SEC filing, its site, its release on a newswire. First-hand, and interested
     press   everything else: someone reporting what they read or heard
4. A part's standing is the best grade that confirms it: ON RECORD, FIRST-HAND, PRESS ONLY, or UNVERIFIED when nothing
   read states it; CONTRADICTED when a record or a party's own filing says otherwise. A case stands where its weakest
   part stands: a claim is only as verified as the part nobody has checked.
5. A part still open gets a lead: where its record should be and what was tried. An unread record is a lead, never a
   reason to believe the press.
6. A sum is set against the company's own accounts (the bank's SEC figures): what a $7.2 billion, 18-year lease is a
   year, against its revenue and its market value.
7. Cases are tied by their parties (``connect``): who is linked to whom, by which claim, and how far that claim is
   verified.

What it is not. A standing says how well a statement is sourced, not that it is true (a company's own release can
be wrong or one-sided), and nothing here says what a stock will do. The verdict "confirms" or "contradicts" is the
reader's judgment; the quote is kept so anyone can judge it again. Records are public ones only: if something looks
leaked or confidential it is not a record and is not stored.
"""
from __future__ import annotations

import hashlib
import html as _html
import io
import json
import os
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

from brain import config, net
from brain.timeutil import now_iso

SOURCES = config.ROOT / "knowledge" / "record_sources.json"
GRADES = ("record", "own", "press")
GRADE_WORDS = {"record": "an independent record", "own": "a party's own words", "press": "press"}
STANDINGS = ("contradicted", "unverified", "press only", "first-hand", "on record")     # the weakest first
VERDICTS = ("confirms", "contradicts")
MIN_QUOTE, MAX_QUOTE = 20, 600
MAX_PDF_PAGES = 400
_EDGAR = re.compile(r"/Archives/edgar/data/0*(\d+)/", re.IGNORECASE)
_SEC_HOSTS = ("sec.gov",)


class Refused(Exception):
    """A step the rules do not allow, said plainly."""


class Unread(Exception):
    """A page the reader could not or may not read."""


def cases_path() -> Path:
    return Path(os.environ.get("BRAIN_CASES") or config.ROOT / "research" / "cases.jsonl")


# ---------- reading a page ----------
def norm(s: str) -> str:
    """Text made comparable: entities and odd spaces resolved, curly quotes and long dashes made plain, case and
    runs of white space dropped. A quote matches when its normal form is in the page's."""
    s = unicodedata.normalize("NFKC", _html.unescape(str(s or "")))
    s = s.translate({0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"', 0x2013: "-", 0x2014: "-", 0x2212: "-",
                     0x2010: "-", 0x2011: "-", 0xA0: " ", 0xAE: "", 0x2122: "", 0x200B: ""})
    s = re.sub(r"\s+", " ", s).strip().lower()
    s = re.sub(r"\s+([,.;:%)])", r"\1", s)
    return re.sub(r"([($])\s+", r"\1", s)


def html_text(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript)\b.*?</\1>", " ", raw)
    raw = re.sub(r"(?s)<!--.*?-->", " ", raw)
    return re.sub(r"\s+", " ", _html.unescape(re.sub(r"(?s)<[^>]+>", " ", raw))).strip()


def pdf_text(body: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(body))
    return " ".join((p.extract_text() or "") for p in reader.pages[:MAX_PDF_PAGES])


def _is_sec(host: str) -> bool:
    return any(host == h or host.endswith("." + h) for h in _SEC_HOSTS)


def read_page(url: str) -> dict:
    """The text of one public page, read by the rules: ``{"text", "at", "kind"}``. Raises Unread with the reason."""
    u = urlparse(str(url or "").strip())
    if u.scheme not in ("http", "https") or not u.hostname:
        raise Unread("not an http(s) page")
    host = u.hostname.lower()
    if _is_sec(host):
        try:
            r = net.fetch(url, user_agent=config.sec_user_agent(), ttl=900)
        except net.FetchError as e:
            raise Unread(str(e)) from e
        body, at = r.body, r.fetched_at
        kind = "pdf" if body[:5] == b"%PDF-" else "html"
        return {"text": pdf_text(body) if kind == "pdf" else html_text(body.decode("utf-8", "replace")), "at": at,
                "kind": kind}
    from brain import scout
    from brain.web.gateway import Gateway
    with Gateway(mode="http") as g:
        page = g.open(url)
        if page.ok:
            return {"text": html_text(page.html), "at": page.fetched_at or now_iso(), "kind": "html"}
        if "application/pdf" not in page.error and not u.path.lower().endswith(".pdf"):
            raise Unread(page.error or "could not be read")
        if why := g.url_problem(url):                                   # a PDF: the same rules, then its bytes
            raise Unread(f"not read: {why}")
        target = url
        for _ in range(scout.MAX_REDIRECTS + 1):
            status, hdrs, body = g.reader._get(target)
            if status in (301, 302, 303, 307, 308) and hdrs.get("location"):
                from urllib.parse import urljoin
                target = urljoin(target, hdrs["location"])
                if why := g.url_problem(target):
                    raise Unread(f"redirected to a page the rules refuse: {why}")
                continue
            break
        if status != 200 or body[:5] != b"%PDF-":
            raise Unread(page.error or f"HTTP {status}")
        return {"text": pdf_text(body), "at": now_iso(), "kind": "pdf"}


def find(text: str, words: str, width: int = 260) -> list[str]:
    """The passages of ``text`` around ``words`` (case and spacing ignored), for quoting a page exactly."""
    out, pat = [], re.compile(r"\s+".join(re.escape(w) for w in words.split()), re.IGNORECASE)
    for m in pat.finditer(text):
        a, b = max(0, m.start() - width), min(len(text), m.end() + width)
        out.append(("..." if a else "") + text[a:b].strip() + ("..." if b < len(text) else ""))
        if len(out) >= 5:
            break
    return out


def quote_problem(quote: str, text: str) -> str | None:
    """Why ``quote`` cannot stand as the page's own words, or None when it is in the page."""
    q = norm(quote)
    if len(q) < MIN_QUOTE:
        return f"the quote is under {MIN_QUOTE} characters: quote enough of the record to carry the statement"
    if len(q) > MAX_QUOTE:
        return f"the quote is over {MAX_QUOTE} characters: quote the sentence that states it"
    if q in norm(text):
        return None
    words = q.split()
    for n in range(len(words) - 1, 2, -1):
        if " ".join(words[:n]) in norm(text):
            return (f"the page does not say that: it has the first {n} words (\"{' '.join(words[:n])}\") but not "
                    f"what follows (\"{' '.join(words[n:n + 6])}\")")
    return "the page does not say that: the quoted words are not in what the reader read"


# ---------- grading a source ----------
def load_sources(p: Path | None = None) -> dict:
    p = p or SOURCES
    return json.loads(p.read_text()) if p.exists() else {"record": [], "wire": []}


def _under(host: str, names) -> bool:
    return any(host == n or host.endswith("." + n) for n in names)


def grade(url: str, party_ciks: dict[int, str] | None = None, sites=(), sources: dict | None = None) -> tuple[str, str]:
    """A page's grade and why, from where it is. ``party_ciks`` maps the SEC number of each party to the claim to
    its ticker; ``sites`` are the parties' own sites."""
    src = load_sources() if sources is None else sources
    u = urlparse(url)
    host = (u.hostname or "").lower()
    if _is_sec(host):
        m = _EDGAR.search(u.path)
        if m:
            t = (party_ciks or {}).get(int(m.group(1)))
            return ("own", f"{t}'s own SEC filing") if t else ("record", "the SEC filing of a company not party to it")
        return "record", "the SEC's own page"
    if _under(host, [s.lower() for s in sites]):
        return "own", "a party's own site"
    if _under(host, src.get("wire", [])):
        return "own", "a company's release on a newswire"
    if host.endswith(".gov") or host.endswith(".mil") or re.search(r"\.gov\.[a-z]{2}$", host) \
            or _under(host, src.get("record", [])):
        return "record", "a public authority's record"
    return "press", "a page reporting it second-hand"


def party_ciks(parties, cik_for=None) -> dict[int, str]:
    """The SEC number of each party that has one (a private or foreign company has none)."""
    if cik_for is None:
        from brain.sources import sec
        cik_for = sec.cik_for
    out = {}
    for t in parties or []:
        try:
            out[int(cik_for(t))] = t
        except Exception:  # noqa: BLE001 - not listed at the SEC
            continue
    return out


# ---------- the ledger ----------
def read(p: Path | None = None) -> list[dict]:
    p = p or cases_path()
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]


def _append(rec: dict, p: Path | None = None) -> dict:
    p = p or cases_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


def cases(recs: list[dict]) -> dict[str, dict]:
    """Each case with its checks and leads gathered under it, in the order recorded."""
    out: dict[str, dict] = {}
    for r in recs:
        if r.get("type") == "case":
            out[r["id"]] = {**r, "checks": [], "leads": []}
        elif r.get("type") in ("check", "lead") and r.get("case") in out:
            out[r["case"]][r["type"] + "s"].append(r)
    return out


def find_case(recs: list[dict], cid: str) -> dict:
    cs = cases(recs)
    hits = [c for k, c in cs.items() if k.startswith(str(cid))]
    if len(hits) != 1:
        raise Refused(f"no case {cid!r}" if not hits else f"{cid!r} names {len(hits)} cases; give more of the id")
    return hits[0]


def open_case(claim: str, parts: list[str], parties: list[str], *, said_by=(), amount: float | None = None,
              years: float | None = None, sites=(), by: str = "agent", at: str | None = None, p: Path | None = None,
              cik_for=None) -> dict:
    claim = " ".join(str(claim or "").split())
    parts = [" ".join(str(x).split()) for x in parts or [] if str(x).strip()]
    parties = [str(t).upper() for t in parties or [] if str(t).strip()]
    if len(claim) < 15:
        raise Refused("say the claim in a full sentence")
    if not parts:
        raise Refused("break the claim into parts: each one statement a record could state (--part)")
    if not parties:
        raise Refused("name at least one party: the company the claim is about (--party)")
    for u in said_by:
        if not re.match(r"https?://[^/\s]+", str(u)):
            raise Refused(f"--said-by is the page that made the claim, an http(s) URL, not {u!r}")
    if (amount is not None and amount <= 0) or (years is not None and (years <= 0 or amount is None)):
        raise Refused("--amount is a positive sum in dollars; --years, with it, the years it runs over")
    at = at or now_iso()
    ciks = party_ciks(parties, cik_for)
    rec = {"type": "case", "id": hashlib.sha256(f"{claim}|{at}".encode()).hexdigest()[:8], "at": at, "by": by,
           "claim": claim, "parts": parts, "parties": parties, "ciks": {str(k): v for k, v in ciks.items()},
           "sites": [str(s).lower() for s in sites],
           "said_by": [{"url": u, "grade": grade(u, ciks, sites)[0]} for u in said_by]}
    if amount is not None:
        rec["amount"] = float(amount)
        if years is not None:
            rec["years"] = float(years)
    return _append(rec, p)


def add_check(cid: str, part: int, url: str, quote: str, verdict: str, *, note: str = "", reader=None,
              at: str | None = None, p: Path | None = None) -> dict:
    """Record that a page states (or denies) a part, after reading the page and finding the quote in it."""
    recs = read(p)
    case = find_case(recs, cid)
    if not 1 <= int(part) <= len(case["parts"]):
        raise Refused(f"case {case['id']} has parts 1 to {len(case['parts'])}")
    if verdict not in VERDICTS:
        raise Refused(f"--verdict is one of {VERDICTS}")
    try:
        page = (reader or read_page)(url)
    except Unread as e:
        raise Refused(f"the page was not read ({e}); a page that cannot be read verifies nothing. Record a lead "
                      "instead (detective lead)") from e
    if why := quote_problem(quote, page["text"]):
        raise Refused(why)
    ciks = {int(k): v for k, v in (case.get("ciks") or {}).items()}
    g, why = grade(url, ciks, case.get("sites") or ())
    return _append({"type": "check", "case": case["id"], "part": int(part), "at": at or now_iso(), "url": url,
                    "grade": g, "why": why, "quote": " ".join(str(quote).split()), "verdict": verdict,
                    "note": " ".join(str(note or "").split()), "read_at": page.get("at"), "kind": page.get("kind"),
                    "page_sha": hashlib.sha256(norm(page["text"]).encode()).hexdigest()[:16]}, p)


def add_lead(cid: str, part: int, where: str, tried: str = "", *, at: str | None = None, p: Path | None = None) -> dict:
    case = find_case(read(p), cid)
    if not 1 <= int(part) <= len(case["parts"]):
        raise Refused(f"case {case['id']} has parts 1 to {len(case['parts'])}")
    if len(str(where or "").strip()) < 10:
        raise Refused("--where says where the record should be (a registry, a filing, a permit office)")
    return _append({"type": "lead", "case": case["id"], "part": int(part), "at": at or now_iso(),
                    "where": " ".join(str(where).split()), "tried": " ".join(str(tried or "").split())}, p)


# ---------- standing (pure) ----------
def part_standing(checks: list[dict]) -> str:
    """Where one part stands from its checks: contradicted by a record or a party's own filing; else the best grade
    that confirms it; else unverified."""
    if any(c["verdict"] == "contradicts" and c["grade"] in ("record", "own") for c in checks):
        return "contradicted"
    ok = {c["grade"] for c in checks if c["verdict"] == "confirms"}
    return "on record" if "record" in ok else "first-hand" if "own" in ok else "press only" if "press" in ok \
        else "unverified"


def standing(case: dict) -> dict:
    """Each part's standing; the case's, which is its weakest part's; and the case's standing in words, which says
    how many parts rest on a record or a party's own filing and where the rest stand."""
    parts = []
    for k in range(1, len(case["parts"]) + 1):
        cs = [c for c in case["checks"] if c["part"] == k]
        parts.append(part_standing(cs))
    weakest = min(parts, key=STANDINGS.index)
    n, ok = len(parts), sum(1 for x in parts if x in ("on record", "first-hand"))
    if weakest == "contradicted":
        words = "CONTRADICTED: a record or a party's own filing says otherwise"
    elif ok == n:
        words = weakest.upper()
    elif ok:
        words = f"PARTLY VERIFIED: {ok} of {n} parts on a record or first-hand; the rest {weakest}"
    else:
        press = sum(1 for x in parts if x == "press only")
        words = "NOT VERIFIED: " + (f"{press} of {n} parts in the press only" if press else "nothing read states it") \
            + (f", {n - press} with no source" if 0 < press < n else "")
    return {"parts": parts, "case": weakest, "words": words}


# ---------- in proportion ----------
def _money(x: float) -> str:
    a = abs(x)
    s = f"${a / 1e9:.2f} billion" if a >= 1e9 else f"${a / 1e6:.1f} million" if a >= 1e6 else f"${a:,.0f}"
    return ("-" if x < 0 else "") + s


def proportion(case: dict, numbers: dict[str, dict | None]) -> list[str]:
    """The claim's sum against each party's own accounts (``numbers``: ticker -> the desk's figures from SEC XBRL)."""
    amt = case.get("amount")
    if not amt:
        return []
    yrs = case.get("years")
    per = amt / yrs if yrs else amt
    head = f"{_money(amt)} over {yrs:g} years is {_money(per)} a year" if yrs else f"{_money(amt)}"
    out = []
    for t in case["parties"]:
        n = numbers.get(t) or {}
        bits = []
        if n.get("revenue_4q"):
            r = per / n["revenue_4q"]
            bits.append((f"{r:.1f} times" if r >= 1 else f"{r * 100:.0f}% of") + f" its revenue of the last four "
                        f"quarters ({_money(n['revenue_4q'])} to {n.get('revenue_4q_to', '?')})")
        if n.get("market_value"):
            r = amt / n["market_value"]
            bits.append("the whole sum is " + (f"{r:.1f} times" if r >= 1 else f"{r * 100:.0f}% of")
                        + f" its market value ({_money(n['market_value'])})")
        out.append(f"{head}: for {t}, " + ("; ".join(bits) if bits else "no accounts in the bank to set it against"))
    return out


# ---------- the cards ----------
def _host(url: str) -> str:
    return (urlparse(url).hostname or "?").removeprefix("www.")


def case_lines(case: dict, numbers: dict | None = None) -> list[str]:
    st = standing(case)
    L = [f"CASE {case['id']} (opened {case['at'][:10]}): {case['claim']}",
         f"  parties: {', '.join(case['parties'])}"
         + ("   first said by: " + ", ".join(f"{_host(s['url'])} ({s['grade']})" for s in case.get("said_by", []))
            if case.get("said_by") else "   first said by: no page given"),
         f"  Standing: {st['words']}"]
    for k, text in enumerate(case["parts"], 1):
        L.append(f"  {k}. [{st['parts'][k - 1]}] {text}")
        for c in (c for c in case["checks"] if c["part"] == k):
            L.append(f"       {c['verdict']}, {c['grade']} ({c['why']}), {_host(c['url'])}, read {str(c.get('read_at'))[:16]}Z:")
            L.append(f"         \"{c['quote']}\"" + (f"  -- {c['note']}" if c.get("note") else ""))
            L.append(f"         <{c['url']}>")
        for ld in (ld for ld in case["leads"] if ld["part"] == k):
            L.append(f"       lead: {ld['where']}" + (f" (tried: {ld['tried']})" if ld.get("tried") else ""))
        if st["parts"][k - 1] in ("unverified", "press only") and not any(ld["part"] == k for ld in case["leads"]):
            L.append("       no record read and no lead written: say where its record should be (detective lead)")
    for ln in proportion(case, numbers or {}):
        L.append(f"  In proportion: {ln}")
    return L


def list_lines(recs: list[dict], only_open: bool = False) -> list[str]:
    cs = sorted(cases(recs).values(), key=lambda c: (STANDINGS.index(standing(c)["case"]), c["at"]))
    if only_open:
        cs = [c for c in cs if standing(c)["case"] in ("unverified", "press only")]
    if not cs:
        return ["No case" + (" still open." if only_open else " yet: python -m brain detective open ...")]
    L = [f"{len(cs)} case{'s' if len(cs) != 1 else ''}, the weakest first:"]
    for c in cs:
        st = standing(c)
        L.append(f"  {c['id']}  {'/'.join(c['parties'])}: {c['claim'][:120]}")
        L.append(f"            {st['words']}")
    L.append("A standing says how well a statement is sourced, not that it is true, and nothing about a stock's move.")
    return L


def connect_lines(recs: list[dict], ticker: str | None = None) -> list[str]:
    """Who is tied to whom by a claim, and how far that claim is verified."""
    cs = list(cases(recs).values())
    if ticker:
        t = ticker.upper()
        mine = [c for c in cs if t in c["parties"]]
        if not mine:
            return [f"{t}: no case names it"]
        L = [f"{t}: {len(mine)} case{'s' if len(mine) != 1 else ''} name it"]
        for c in sorted(mine, key=lambda c: c["at"], reverse=True):
            others = [x for x in c["parties"] if x != t]
            L.append(f"  {c['id']} [{standing(c)['case']}] {c['claim'][:120]}"
                     + (f"  -- ties it to {', '.join(others)}" if others else ""))
        return L
    alone: dict[str, int] = {}
    for c in cs:
        for t in set(c["parties"]):
            alone[t] = alone.get(t, 0) + 1
    if not cs:
        return ["No case yet."]
    tied = [c for c in cs if len(set(c["parties"])) > 1]
    L = [f"{len(cs)} cases name {len(alone)} companies; {len(tied)} of them tie companies together:"]
    for c in sorted(tied, key=lambda c: -STANDINGS.index(standing(c)["case"])):
        L.append(f"  {' ~ '.join(sorted(set(c['parties'])))}  [{standing(c)['case']}] {c['claim'][:110]}  ({c['id']})")
    hubs = sorted(((n, t) for t, n in alone.items() if n > 1), reverse=True)
    if hubs:
        L.append("Named in more than one case: " + ", ".join(f"{t} ({n})" for n, t in hubs))
    L.append("A tie is as strong as its claim's standing; an unverified tie is a lead, not a link.")
    return L


# ---------- the command ----------
def _numbers_for(parties: list[str]) -> dict:
    from brain import desk
    from brain.bank import Bank
    bank, out = Bank(), {}
    for t in parties:
        try:
            out[t] = desk.numbers(bank, t)
        except Exception:  # noqa: BLE001 - no accounts for this party
            out[t] = None
    return out


def _cmd(a) -> int:
    try:
        if a.action == "open":
            if not a.args:
                raise Refused("give the claim in quotes")
            rec = open_case(" ".join(a.args), a.part or [], a.party or [], said_by=a.said_by or [], amount=a.amount,
                            years=a.years, sites=a.site or [])
            print(f"opened case {rec['id']} with {len(rec['parts'])} parts; check each against a record "
                  f"(detective check {rec['id']} --part N --url ... --quote ...)")
        elif a.action == "read":
            if not a.args:
                raise Refused("give the page's URL")
            try:
                page = read_page(a.args[0])
            except Unread as e:
                print(f"not read: {e}")
                return 1
            g, why = grade(a.args[0])
            print(f"{a.args[0]}\n  read {page['at']} as {page['kind']}, {len(page['text'])} characters; as a source: "
                  f"{g} ({why}; a party's own filing counts as 'own' inside its case)")
            for hit in (find(page["text"], a.find) if a.find else [page["text"][:1500]]):
                print("  " + hit)
            if a.find and not find(page["text"], a.find):
                print(f"  the page does not have: {a.find}")
        elif a.action == "check":
            if not a.args or a.part is None or not a.url or not a.quote or not a.verdict:
                raise Refused("detective check ID --part N --url URL --quote \"...\" --verdict confirms|contradicts")
            rec = add_check(a.args[0], int(a.part[0]), a.url, a.quote, a.verdict, note=a.note or "")
            print(f"recorded: part {rec['part']} {rec['verdict']}, {rec['grade']} ({rec['why']})")
            print("\n".join(case_lines(find_case(read(), rec["case"]))))
        elif a.action == "lead":
            if not a.args or a.part is None or not a.where:
                raise Refused("detective lead ID --part N --where \"where the record should be\"")
            rec = add_lead(a.args[0], int(a.part[0]), a.where, a.tried or "")
            print(f"lead recorded on case {rec['case']}, part {rec['part']}")
        elif a.action == "show":
            recs = read()
            ids = a.args or list(cases(recs))
            for i in ids:
                c = find_case(recs, i)
                print("\n".join(case_lines(c, _numbers_for(c["parties"]) if c.get("amount") else None)))
                print()
        elif a.action == "list":
            print("\n".join(list_lines(read(), a.open)))
        else:
            print("\n".join(connect_lines(read(), a.args[0] if a.args else None)))
    except Refused as e:
        print(f"refused: {e}")
        return 1
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("detective", help="believe nothing unless verified: break a claim into parts, check each "
                                         "against a record the engine reads, and tie cases by their parties")
    p.add_argument("action", choices=["open", "read", "check", "lead", "show", "list", "connect"])
    p.add_argument("args", nargs="*")
    p.add_argument("--party", action="append", help="a company the claim is about (repeat)")
    p.add_argument("--part", action="append", help="open: one checkable statement (repeat); check, lead: its number")
    p.add_argument("--said-by", action="append", help="the page that made the claim (repeat)")
    p.add_argument("--site", action="append", help="a party's own site, e.g. investors.example.com (repeat)")
    p.add_argument("--amount", type=float, help="the claim's sum in dollars, to set against the parties' accounts")
    p.add_argument("--years", type=float, help="the years the sum runs over")
    p.add_argument("--url")
    p.add_argument("--quote")
    p.add_argument("--verdict", choices=list(VERDICTS))
    p.add_argument("--note")
    p.add_argument("--where")
    p.add_argument("--tried")
    p.add_argument("--find", help="read: show the passages around these words")
    p.add_argument("--open", action="store_true", help="list: only cases still unverified or press only")
    p.set_defaults(fn=_cmd)
