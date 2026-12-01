"""What a company sells, in its own filed figures (docs/DETECTIVE.md).

    python -m brain products show TICKER [...]       # sales by product, segment, region and large customer
    python -m brain products show TICKER --refresh   # read the reports again

Asked for on 2026-12-01: "digging into company, its products in and out, sale figures and everything we could see
and analyse." The accounts the bank already holds (SEC's company facts) are the company's totals. The split of those
totals, what each product, business and region brought, is in the data file filed with each report: every figure
there carries tags saying which product or segment it belongs to. This reads the latest annual report (10-K, 20-F or
40-F) and the latest quarterly report (10-Q) filed after it, and for each gives:

- revenue by product or service, by business segment and by region, each against the same period a year earlier
  (the same data file carries it) and as a share of the total;
- operating profit by business segment, where the company tags it;
- the customers that bring a tenth or more of revenue, as the report tags them (usually unnamed: "Customer A").

Names come from the report's own label file. A figure is first-hand: the company's own, as filed (the annual ones
audited). It is what the company chose to split out, in its own words: a company with one segment splits nothing,
and two companies' "products" are not the same thing. Fixed rules, no model: a figure tagged on two splits at once
(a product within a segment) is left out, a split whose parts add to under half of the total is marked partial, and one whose parts add to more
than the total says so (segments count their sales to each other).
A sales figure describes the business; it is not a forecast of the stock.
"""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET  # noqa: S405 - SEC's own data files, read as data
from datetime import date
from pathlib import Path

from brain import config, net
from brain.timeutil import now_iso

ANNUAL = ("10-K", "20-F", "40-F")
QUARTERLY = ("10-Q",)
REVENUE = ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
           "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet", "RevenuesNetOfInterestExpense",
           "Revenue")                                    # the last is IFRS's
PROFIT = ("OperatingIncomeLoss",)
SHARE = ("ConcentrationRiskPercentage",)
AXES = (("ProductOrServiceAxis", "by product or service"), ("StatementBusinessSegmentsAxis", "by business segment"),
        ("StatementGeographicalAxis", "by region"))
SEGMENT_AXIS, CUSTOMER_AXIS, BENCHMARK_AXIS = "StatementBusinessSegmentsAxis", "MajorCustomersAxis", \
    "ConcentrationRiskByBenchmarkAxis"
IGNORED = {("ConsolidationItemsAxis", "OperatingSegmentsMember")}     # says "a segment's own figure", nothing more
REVENUE_BENCHMARKS = ("SalesRevenueNetMember", "RevenueFromContractWithCustomerBenchmarkMember",
                      "SalesRevenueGoodsNetMember", "RevenuesMember")
YEAR_DAYS, QUARTER_DAYS = (350, 380), (80, 100)
PARTIAL, OVER = 0.5, 1.05
TTL = 6 * 3600
XBRLI = "{http://www.xbrl.org/2003/instance}"
XBRLDI = "{http://xbrl.org/2006/xbrldi}"
LINK = "{http://www.xbrl.org/2003/linkbase}"
XLINK = "{http://www.w3.org/1999/xlink}"


def cache_path(t: str) -> Path:
    p = config.home() / "products"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{t.upper()}.json"


def _local(q: str) -> str:
    return q.split(":")[-1].split("}")[-1]


# ---------- the data file (pure) ----------
def parse_instance(xml: str) -> dict:
    """A report's data file as contexts and figures. A context is a period (or a day) and the tags that say which
    product, segment, region or customer a figure belongs to."""
    root = ET.fromstring(xml)  # noqa: S314 - SEC's own data file
    ctx = {}
    for c in root.iter(XBRLI + "context"):
        dims = {}
        for m in c.iter(XBRLDI + "explicitMember"):
            dims[_local(m.get("dimension", ""))] = _local((m.text or "").strip())
        typed = any(True for _ in c.iter(XBRLDI + "typedMember"))
        per = c.find(XBRLI + "period")
        start = per.findtext(XBRLI + "startDate") if per is not None else None
        end = (per.findtext(XBRLI + "endDate") or per.findtext(XBRLI + "instant")) if per is not None else None
        ctx[c.get("id")] = {"dims": dims, "typed": typed, "start": (start or "").strip() or None,
                            "end": (end or "").strip() or None}
    facts, period_end = [], None
    for el in root:
        name = _local(el.tag)
        if name == "DocumentPeriodEndDate":
            period_end = (el.text or "").strip()
        if name not in REVENUE + PROFIT + SHARE or el.get("contextRef") not in ctx:
            continue
        try:
            v = float((el.text or "").strip())
        except ValueError:
            continue
        facts.append({"concept": name, "ctx": el.get("contextRef"), "value": v})
    return {"contexts": ctx, "facts": facts, "period_end": period_end}


def parse_labels(xml: str) -> dict[str, str]:
    """Each tag's plain name from the report's label file: 'IPhoneMember' -> 'iPhone'."""
    root = ET.fromstring(xml)  # noqa: S314
    loc, text, arcs = {}, {}, []
    for el in root.iter():
        tag = _local(el.tag)
        if tag == "loc":
            loc[el.get(XLINK + "label")] = (el.get(XLINK + "href") or "").split("#")[-1]
        elif tag == "label":
            role = (el.get(XLINK + "role") or "").rsplit("/", 1)[-1]
            text.setdefault(el.get(XLINK + "label"), {})[role] = " ".join((el.text or "").split())
        elif tag == "labelArc":
            arcs.append((el.get(XLINK + "from"), el.get(XLINK + "to")))
    out = {}
    for a, b in arcs:
        roles = text.get(b) or {}
        name = roles.get("terseLabel") or roles.get("label") or roles.get("verboseLabel")
        frag = loc.get(a)
        if name and frag:
            out.setdefault(frag.split("_", 1)[-1], re.sub(r"\s*\[(Member|Domain|Axis)\]\s*$", "", name))
    return out


def plain(member: str, labels: dict[str, str]) -> str:
    if member in labels:
        return labels[member]
    s = re.sub(r"Member$", "", member)
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", s)


def _days(a: str, b: str) -> int:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def _dims(c: dict) -> dict:
    return {k: v for k, v in c["dims"].items() if (k, v) not in IGNORED}


def split(inst: dict, labels: dict[str, str], span: tuple[int, int]) -> dict | None:
    """The report's period (``span`` days long, ending on its period end) split by each axis, with the same period
    a year earlier."""
    ctx, end = inst["contexts"], inst["period_end"]
    if not end:
        return None

    def period_of(c):
        if not c["start"] or not c["end"] or c["typed"]:
            return None
        if not span[0] <= _days(c["start"], c["end"]) <= span[1]:
            return None
        gap = _days(c["end"], end)
        return "now" if gap == 0 else "then" if 350 <= gap <= 380 else None

    def figures(concepts, want):
        """{(member, when): value} for figures of ``concepts`` whose only tags are ``want(dims) -> member``."""
        out: dict[tuple[str, str], float] = {}
        for f in inst["facts"]:
            if f["concept"] not in concepts:
                continue
            c = ctx[f["ctx"]]
            when = period_of(c)
            m = want(_dims(c)) if when else None
            if m is not None:
                key = (m, when)
                if key not in out or concepts.index(f["concept"]) < out[key][1]:
                    out[key] = (f["value"], concepts.index(f["concept"]))
        return {k: v[0] for k, v in out.items()}

    total = figures(REVENUE, lambda d: "" if not d else None)
    now_total, then_total = total.get(("", "now")), total.get(("", "then"))
    start = next((c["start"] for c in ctx.values() if period_of(c) == "now"), None)
    out = {"end": end, "start": start, "revenue": now_total, "revenue_then": then_total, "splits": [], "customers": []}
    for axis, title in AXES:
        rows = figures(REVENUE, lambda d, a=axis: d[a] if list(d) == [a] else None)
        members = sorted({m for m, w in rows if w == "now"}, key=lambda m: -rows[(m, "now")])
        if len(members) < 2:
            continue
        profit = figures(PROFIT, lambda d, a=axis: d[a] if list(d) == [a] else None) if axis == SEGMENT_AXIS else {}
        items = [{"name": plain(m, labels), "member": m, "revenue": rows[(m, "now")], "then": rows.get((m, "then")),
                  "profit": profit.get((m, "now")), "profit_then": profit.get((m, "then"))} for m in members]
        covered = sum(i["revenue"] for i in items) / now_total if now_total else None
        out["splits"].append({"axis": axis, "title": title, "items": items, "covered": covered})
    cust = figures(SHARE, lambda d: d.get(CUSTOMER_AXIS)
                   if CUSTOMER_AXIS in d and d.get(BENCHMARK_AXIS) in REVENUE_BENCHMARKS else None)
    for m in sorted({m for m, w in cust if w == "now"}, key=lambda m: -cust[(m, "now")]):
        out["customers"].append({"name": plain(m, labels), "share": cust[(m, "now")], "then": cust.get((m, "then"))})
    return out if (now_total or out["splits"]) else None


# ---------- reading the SEC ----------
def reports(ticker: str, fetch=net.fetch) -> list[dict]:
    """The latest annual report and the latest quarterly report filed after it."""
    from brain.sources import sec
    cik = sec.cik_for(ticker)
    sub = json.loads(fetch(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", user_agent=config.sec_user_agent(),
                           ttl=TTL).body)
    r = sub["filings"]["recent"]
    rows = [{"form": r["form"][i], "filed": r["filingDate"][i], "period": r["reportDate"][i],
             "accession": r["accessionNumber"][i], "cik": cik} for i in range(len(r["form"]))]
    year = next((x for x in rows if x["form"] in ANNUAL), None)
    quarter = next((x for x in rows if x["form"] in QUARTERLY), None)
    out = [year] if year else []
    if quarter and (not year or quarter["filed"] > year["filed"]):
        out.append(quarter)
    return out


def data_files(rep: dict, fetch=net.fetch) -> tuple[str | None, str | None]:
    """The URLs of a report's data file and its label file."""
    base = f"https://www.sec.gov/Archives/edgar/data/{rep['cik']}/{rep['accession'].replace('-', '')}"
    idx = json.loads(fetch(base + "/index.json", user_agent=config.sec_user_agent(), ttl=30 * 86400).body)
    names = [i["name"] for i in idx["directory"]["item"]]
    inst = next((n for n in names if n.endswith("_htm.xml")), None) or next(
        (n for n in names if n.endswith(".xml") and not re.search(r"_(cal|def|lab|pre)\.xml$|^FilingSummary|^R\d", n)),
        None)
    lab = next((n for n in names if n.endswith("_lab.xml")), None)
    return (f"{base}/{inst}" if inst else None), (f"{base}/{lab}" if lab else None)


def read(ticker: str, fetch=net.fetch) -> dict:
    """A company's sales splits from its latest annual and quarterly reports."""
    t = ticker.upper()
    out = {"t": t, "read_at": now_iso(), "reports": []}
    for rep in reports(t, fetch):
        inst_url, lab_url = data_files(rep, fetch)
        if not inst_url:
            out["reports"].append({**rep, "problem": "the report has no data file"})
            continue
        ua = config.sec_user_agent()
        inst = parse_instance(fetch(inst_url, user_agent=ua, ttl=365 * 86400).body.decode("utf-8", "replace"))
        labels = parse_labels(fetch(lab_url, user_agent=ua, ttl=365 * 86400).body.decode("utf-8", "replace")) \
            if lab_url else {}
        s = split(inst, labels, YEAR_DAYS if rep["form"] in ANNUAL else QUARTER_DAYS)
        out["reports"].append({**rep, "url": inst_url, **(s or {"problem": "no revenue figure for the report's period"})})
    return out


def load(ticker: str, refresh: bool = False, fetch=net.fetch) -> dict:
    p = cache_path(ticker)
    if p.exists() and not refresh:
        have = json.loads(p.read_text())
        try:
            newest = [r["accession"] for r in reports(ticker, fetch)]
        except Exception:  # noqa: BLE001 - offline: what was read last
            newest = [r["accession"] for r in have["reports"]]
        if newest == [r["accession"] for r in have["reports"]]:
            return have
    out = read(ticker, fetch)
    p.write_text(json.dumps(out, sort_keys=True))
    return out


# ---------- the card ----------
def _money(x: float) -> str:
    a = abs(x)
    s = f"${a / 1e9:,.2f} billion" if a >= 1e9 else f"${a / 1e6:,.1f} million" if a >= 1e6 else f"${a:,.0f}"
    return ("-" if x < 0 else "") + s


def _change(now: float | None, then: float | None) -> str:
    if now is None or not then or then <= 0:
        return ""
    return f"{(now / then - 1) * 100:+.0f}%"


def lines(data: dict, top: int = 8) -> list[str]:
    t = data["t"]
    if not data["reports"]:
        return [f"{t}: no annual or quarterly report at the SEC"]
    L = [f"{t}: what it sells, in its own filed figures"]
    for rep in data["reports"]:
        what = "The year" if rep["form"] in ANNUAL else "The quarter"
        head = f"  {what} to {rep.get('end') or rep['period']} ({rep['form']} filed {rep['filed']})"
        if rep.get("problem"):
            L.append(f"{head}: {rep['problem']}")
            continue
        if rep.get("revenue"):
            ch = _change(rep["revenue"], rep.get("revenue_then"))
            head += f": revenue {_money(rep['revenue'])}" + (
                f" (a year earlier {_money(rep['revenue_then'])}, {ch})" if ch else "")
        L.append(head)
        if not rep["splits"]:
            L.append("    the report splits its revenue no further (one product line, one segment)")
        for sp in rep["splits"]:
            cov = sp["covered"]
            part = "" if cov is None or PARTIAL <= cov <= OVER else \
                f" (partial: these add to {cov * 100:.0f}% of revenue)" if cov < PARTIAL else \
                f" (these add to {cov * 100:.0f}% of revenue: the parts count sales to each other)"
            L.append(f"    {sp['title']}{part}")
            for it in sp["items"][:top]:
                share = f"{it['revenue'] / rep['revenue'] * 100:.0f}%" if rep.get("revenue") else ""
                ch = _change(it["revenue"], it.get("then"))
                row = f"      {it['name'][:58]:<46} {_money(it['revenue']):>17} {share:>4}"
                if ch:
                    row += f"   a year earlier {_money(it['then'])}, {ch}"
                if it.get("profit") is not None:
                    row += f"   operating profit {_money(it['profit'])}"
                    if it.get("profit_then") is not None:
                        row += f" (a year earlier {_money(it['profit_then'])})"
                L.append(row)
            if len(sp["items"]) > top:
                L.append(f"      and {len(sp['items']) - top} smaller ones")
        if rep["customers"]:
            L.append("    customers that bring a large share of revenue, as the report tags them: "
                     + ", ".join(f"{c['name']} {c['share'] * 100:.0f}%"
                                 + (f" (a year earlier {c['then'] * 100:.0f}%)" if c.get("then") is not None else "")
                                 for c in rep["customers"][:6]))
        L.append(f"    <{rep['url']}>")
    L.append("  First-hand: the company's own figures as filed at the SEC, under its own names. It shows what the "
             "company chose to split out; it is not a forecast.")
    return L


def brief(data: dict, top: int = 4) -> list[str]:
    """A few lines for the company file: the latest period's largest split."""
    rep = next((r for r in reversed(data["reports"]) if r.get("splits")), None)
    if rep is None:
        return ["  its reports split revenue no further (python -m brain products show " + data["t"] + ")"]
    sp = rep["splits"][0]
    what = "year" if rep["form"] in ANNUAL else "quarter"
    bits = []
    for it in sp["items"][:top]:
        share = f" {it['revenue'] / rep['revenue'] * 100:.0f}%" if rep.get("revenue") else ""
        ch = _change(it["revenue"], it.get("then"))
        bits.append(f"{it['name']} {_money(it['revenue'])}{share}" + (f" ({ch})" if ch else ""))
    return [f"  what it sells, {sp['title']}, the {what} to {rep['end']} ({rep['form']}): " + "; ".join(bits)
            + f". Its own figures as filed; the full split: python -m brain products show {data['t']}"]


def _cmd(a) -> int:
    for t in a.tickers:
        try:
            print("\n".join(lines(load(t, a.refresh))))
        except Exception as e:  # noqa: BLE001 - one company's trouble is said, the rest go on
            print(f"{t.upper()}: not read ({type(e).__name__}: {str(e)[:160]})")
        print()
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("products", help="what a company sells in its own filed figures: revenue by product, segment, "
                                        "region and large customer, against a year earlier")
    p.add_argument("action", choices=["show"])
    p.add_argument("tickers", nargs="+")
    p.add_argument("--refresh", action="store_true")
    p.set_defaults(fn=_cmd)
