"""Flash loans on paper: what they are used for, what the trades among them make, and who collects it
(docs/FLASH.md).

Asked for on 2026-12-08 ("what about flash loan, and can we do that?", "but can we use that?", then "yes, build
the paper study"). A flash loan is borrowed and repaid inside one Ethereum transaction, and every one leaves a
public event on the chain. This module reads those events for one fixed week from a public endpoint with
read-only calls. It holds no key and no wallet, so it can send nothing: the study is a count of what others did.

The rules below were fixed and committed before any gain was looked at:

- **The week.** 2026-12-01 to 2026-12-07 (UTC days), Ethereum mainnet: the last seven complete days before the ask.
- **A flash loan** is one of five public events: Aave V3's and V2's FlashLoan, Balancer V2's (the same signature
  as Maker's flash mint), Morpho's, Uniswap V3's Flash. A loan taken inside a pool with no event of its own
  (Uniswap V2 and V4, Balancer V3) is not seen.
- **What a transaction was for**, by the other events in it, first match wins: a *liquidation* (a lending
  market's liquidation event), *own loans* (a borrower moving a position: supply, withdraw, borrow, repay),
  *trading* (none of those, and at least one exchange swap), *other*.
- **The sample.** Every flash-loan event of the week is counted. The money is measured on a fixed 1-in-K draw of
  the week's transactions (K = the count divided by 4,000, rounded up; a transaction is in when its hash is a
  multiple of K), because each one costs two more calls to a shared public endpoint.
- **The trader's own addresses**: the sender, the contract it called and every borrower the loan events name.
- **Kept** is what those addresses hold more of after the transaction than before: tokens (Transfer events;
  wrapped ether's Deposit and Withdrawal) and ether (the transaction's inner payments), valued in dollars at
  Aave's own price oracle at the start of that day. Gas is not in it.
- **The gain** of a trade is kept + what it paid the block's builder directly + the lender's fee. It splits
  into: the builder (the tip in the gas price plus the direct payment), the burn (the gas price's base part),
  the lender (the fee) and the trader (kept less all gas).
- **A clean trade** is a trading or liquidation transaction whose every token has a price and whose kept plus
  direct payment is at most a fifth of what it borrowed; a larger one moved its own money and is counted apart.
- **Nobody is named.** A trader is a contract address; the study counts and ranks them and publishes no address.

What it cannot see, said on the card: attempts that failed (a failed bundle never reaches the chain); a gain
sent to a third address in the same transaction (counted as not kept); what a newcomer would have won (it shows
what the winners won, which is the ceiling).
"""
from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from brain import config

ENDPOINT = "https://eth.drpc.org"            # dRPC's keyless public endpoint (read-only JSON-RPC)
AGENT = "money-brain research (public data study; read-only)"
DAYS = ("2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-05", "2026-12-06", "2026-12-07")
TARGET = 4000                                # transactions to measure in full
SPAN = 100                                   # blocks per log query (the endpoint's limit)
CLEAN = 0.20                                 # kept plus direct payment, as a share of the loan, at most
OUT = config.ROOT / "research" / "flash"
NAME = f"F1-{DAYS[0]}_{DAYS[-1]}"

# ---------------------------------------------------------------- the hash Ethereum names events by

_RC = (0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000, 0x000000000000808B,
       0x0000000080000001, 0x8000000080008081, 0x8000000000008009, 0x000000000000008A, 0x0000000000000088,
       0x0000000080008009, 0x000000008000000A, 0x000000008000808B, 0x800000000000008B, 0x8000000000008089,
       0x8000000000008003, 0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
       0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008)
_ROT = ((0, 36, 3, 41, 18), (1, 44, 10, 45, 2), (62, 6, 43, 15, 61), (28, 55, 25, 21, 56), (27, 20, 39, 8, 14))
_M = (1 << 64) - 1


def _rol(x: int, n: int) -> int:
    return ((x << n) | (x >> (64 - n))) & _M if n else x


def keccak256(data: bytes) -> bytes:
    """Keccak-256 (the original padding, not SHA-3's), in plain Python."""
    rate = 136
    p = bytearray(data)
    p.append(0x01)
    while len(p) % rate:
        p.append(0)
    p[-1] |= 0x80
    a = [[0] * 5 for _ in range(5)]
    for off in range(0, len(p), rate):
        for i in range(rate // 8):
            a[i % 5][i // 5] ^= int.from_bytes(p[off + 8 * i: off + 8 * i + 8], "little")
        for rc in _RC:
            c = [a[x][0] ^ a[x][1] ^ a[x][2] ^ a[x][3] ^ a[x][4] for x in range(5)]
            d = [c[(x - 1) % 5] ^ _rol(c[(x + 1) % 5], 1) for x in range(5)]
            a = [[a[x][y] ^ d[x] for y in range(5)] for x in range(5)]
            b = [[0] * 5 for _ in range(5)]
            for x in range(5):
                for y in range(5):
                    b[y][(2 * x + 3 * y) % 5] = _rol(a[x][y], _ROT[x][y])
            a = [[b[x][y] ^ ((~b[(x + 1) % 5][y]) & b[(x + 2) % 5][y]) for y in range(5)] for x in range(5)]
            a[0][0] ^= rc
    return b"".join(a[i % 5][i // 5].to_bytes(8, "little") for i in range(4))


def topic(sig: str) -> str:
    return "0x" + keccak256(sig.encode()).hex()


def selector(sig: str) -> str:
    return "0x" + keccak256(sig.encode())[:4].hex()


# ---------------------------------------------------------------- the events (fixed)

LOANS = {                                    # kind -> the event's signature
    "aave3": "FlashLoan(address,address,address,uint256,uint8,uint256,uint16)",
    "aave2": "FlashLoan(address,address,address,uint256,uint256,uint16)",
    "balancer": "FlashLoan(address,address,uint256,uint256)",      # Balancer V2; Maker's flash mint shares it
    "morpho": "FlashLoan(address,address,uint256)",
    "uniswap3": "Flash(address,address,uint256,uint256,uint256,uint256)",
}
LOAN_TOPIC = {topic(s): k for k, s in LOANS.items()}
LENDERS = {                                  # the emitting contracts seen most; anything else is "another"
    "0x87870bca3f3fd6335c3f4ce8392d69350b4fa4e2": "Aave V3",
    "0xba12222222228d8ba445958a75a0704d566bf2c8": "Balancer V2",
    "0xbbbbbbbbbb9cc5e90e3b3af64bdaf62c37eeffcb": "Morpho",
}
KIND_NAME = {"aave3": "another Aave V3 market", "aave2": "Aave V2 or a copy", "balancer": "a Balancer V2 copy or Maker",
             "morpho": "a Morpho copy", "uniswap3": "a Uniswap V3 pool"}
LIQUIDATION = tuple(topic(s) for s in (
    "LiquidationCall(address,address,address,uint256,uint256,address,bool)",            # Aave V2, V3 and copies
    "Liquidate(bytes32,address,address,uint256,uint256,uint256,uint256,uint256)",       # Morpho
    "AbsorbCollateral(address,address,address,uint256,uint256)",                        # Compound V3
    "BuyCollateral(address,address,uint256,uint256)",                                   # Compound V3
    "LiquidateBorrow(address,address,uint256,address,uint256)",                         # Compound V2 and copies
))
POSITION = tuple(topic(s) for s in (
    "Supply(address,address,address,uint256,uint16)", "Withdraw(address,address,address,uint256)",       # Aave V3
    "Borrow(address,address,address,uint256,uint8,uint256,uint16)", "Repay(address,address,address,uint256,bool)",
    "Deposit(address,address,address,uint256,uint16)",                                                   # Aave V2
    "Borrow(address,address,address,uint256,uint256,uint256,uint16)", "Repay(address,address,address,uint256)",
    "SupplyCollateral(bytes32,address,address,uint256)", "WithdrawCollateral(bytes32,address,address,address,uint256)",
    "Borrow(bytes32,address,address,address,uint256,uint256)", "Repay(bytes32,address,address,uint256,uint256)",
    "Supply(bytes32,address,address,uint256,uint256)", "Withdraw(bytes32,address,address,address,uint256,uint256)",
    "Supply(address,address,uint256)", "Withdraw(address,address,uint256)",                              # Compound V3
    "SupplyCollateral(address,address,address,uint256)", "WithdrawCollateral(address,address,address,uint256)",
    "Borrow(address,uint256)", "Repay(address,uint256)",                                                 # Euler V2
))
SWAP = tuple(topic(s) for s in (
    "Swap(address,uint256,uint256,uint256,uint256,address)",                            # Uniswap V2 and copies
    "Swap(address,address,int256,int256,uint160,uint128,int24)",                        # Uniswap V3
    "Swap(address,address,int256,int256,uint160,uint128,int24,uint128,uint128)",        # PancakeSwap V3
    "Swap(bytes32,address,int128,int128,uint160,uint128,int24,uint24)",                 # Uniswap V4
    "TokenExchange(address,int128,uint256,int128,uint256)",                             # Curve
    "TokenExchange(address,uint256,uint256,uint256,uint256)",
    "TokenExchangeUnderlying(address,int128,uint256,int128,uint256)",
    "TokenExchange(address,uint256,uint256,uint256,uint256,uint256,uint256)",
    "Swap(bytes32,address,address,uint256,uint256)",                                    # Balancer V2
    "Swap(address,address,address,uint256,uint256,uint256,uint256)",                    # Balancer V3
))
TRANSFER = topic("Transfer(address,address,uint256)")
DEPOSIT = topic("Deposit(address,uint256)")              # wrapped ether: ether in, token out
WITHDRAWAL = topic("Withdrawal(address,uint256)")        # wrapped ether: token in, ether out
WETH = "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2"
ETH = "eth"                                              # the key ether's own net is kept under
CLASSES = ("liquidation", "own loans", "trading", "other")
CLASS_SAYS = {"liquidation": "closing someone's failing loan for the reward",
              "own loans": "a borrower rearranging their own loan",
              "trading": "trading between exchanges (arbitrage and the like)",
              "other": "something else"}


def _addr(word: str) -> str:
    """The address in a 32-byte word (a topic or a data slot)."""
    return "0x" + word[-40:].lower()


def _words(data: str) -> list[str]:
    d = data[2:] if data.startswith("0x") else data
    return [d[i:i + 64] for i in range(0, len(d), 64)]


def decode(log: dict) -> list[dict]:
    """The loans one flash-loan event states: kind, lender (the emitter), borrower, token, amount, fee.
    Uniswap V3's event gives two amounts with no token: token is 0 or 1 (the pool's first or second)."""
    kind = LOAN_TOPIC.get(log["topics"][0].lower())
    if kind is None:
        return []
    t, w, lender = log["topics"], _words(log["data"]), log["address"].lower()
    n = [int(x, 16) for x in w]
    try:
        if kind == "aave3":      # target*, initiator, asset*, amount, mode, premium, referral*
            return [{"kind": kind, "lender": lender, "borrower": _addr(t[1]), "also": _addr(w[0]), "token": _addr(t[2]),
                     "amount": n[1], "fee": n[3] if n[2] == 0 else 0}]
        if kind == "aave2":      # target*, initiator*, asset*, amount, premium, referral
            return [{"kind": kind, "lender": lender, "borrower": _addr(t[1]), "also": _addr(t[2]), "token": _addr(t[3]),
                     "amount": n[0], "fee": n[1]}]
        if kind == "balancer":
            if len(t) == 3:      # recipient*, token*, amount, fee
                return [{"kind": kind, "lender": lender, "borrower": _addr(t[1]), "token": _addr(t[2]),
                         "amount": n[0], "fee": n[1]}]
            return [{"kind": kind, "lender": lender, "borrower": _addr(t[1]), "token": _addr(w[0]),   # Maker
                     "amount": n[1], "fee": n[2]}]
        if kind == "morpho":     # caller*, token*, assets
            return [{"kind": kind, "lender": lender, "borrower": _addr(t[1]), "token": _addr(t[2]),
                     "amount": n[0], "fee": 0}]
        out = []                 # uniswap3: sender*, recipient*, amount0, amount1, paid0, paid1
        for i in (0, 1):
            if n[i]:
                out.append({"kind": kind, "lender": lender, "borrower": _addr(t[2]), "also": _addr(t[1]), "token": i,
                            "amount": n[i], "fee": n[2 + i]})
        return out
    except (IndexError, ValueError):
        return []                # another contract's event with the same name and another shape


def lender_name(loan: dict) -> str:
    return LENDERS.get(loan["lender"]) or KIND_NAME[loan["kind"]]


def classify(topics) -> str:
    """What a transaction was for, from the first topic of each of its events. First match wins."""
    s = {t.lower() for t in topics}
    if s & set(LIQUIDATION):
        return "liquidation"
    if s & set(POSITION):
        return "own loans"
    if s & set(SWAP):
        return "trading"
    return "other"


# ---------------------------------------------------------------- one transaction's money

def value_moves(frame: dict) -> list[tuple[str, str, int]]:
    """Every payment of ether inside a transaction, from its call trace: (from, to, wei). A call that failed
    moved nothing, nor did anything beneath it; a delegated call or a read moves nothing by itself."""
    out: list[tuple[str, str, int]] = []

    def walk(f: dict) -> None:
        if f.get("error"):
            return
        v = int(f.get("value") or "0x0", 16)
        if v and f.get("type", "CALL").upper() in ("CALL", "CREATE", "CREATE2", "SELFDESTRUCT") and f.get("to"):
            out.append((f["from"].lower(), f["to"].lower(), v))
        for c in f.get("calls") or ():
            walk(c)

    walk(frame)
    return out


def nets(logs: list[dict], moves: list[tuple[str, str, int]], own: set[str]) -> dict[str, int]:
    """What the trader's own addresses hold more (or less) of after the transaction: token -> units, with
    ether under ``ETH``. Gas is not in it. Payments among the trader's own addresses cancel."""
    net: dict[str, int] = defaultdict(int)
    for lg in logs:
        t = [x.lower() for x in lg["topics"]]
        tok = lg["address"].lower()
        if t and t[0] == TRANSFER and len(t) == 3:                     # a token moved (4 topics is an NFT)
            v = int(lg["data"], 16) if lg["data"] not in ("0x", "") else 0
            if _addr(t[2]) in own:
                net[tok] += v
            if _addr(t[1]) in own:
                net[tok] -= v
        elif t and tok == WETH and len(t) == 2 and t[0] in (DEPOSIT, WITHDRAWAL):
            v = int(lg["data"], 16)
            if _addr(t[1]) in own:
                net[tok] += v if t[0] == DEPOSIT else -v
    for a, b, v in moves:
        if b in own and a not in own:
            net[ETH] += v
        if a in own and b not in own:
            net[ETH] -= v
    return {k: v for k, v in net.items() if v}


def to_builder(moves: list[tuple[str, str, int]], builder: str) -> int:
    """Ether paid straight to the block's builder inside the transaction (beside the tip in the gas price)."""
    return sum(v for _, b, v in moves if b == builder.lower())


def gas(receipt: dict, block: dict) -> tuple[int, int]:
    """(burnt, tip) in wei: the base part of the gas price is destroyed, the rest goes to the builder."""
    used, price = int(receipt["gasUsed"], 16), int(receipt["effectiveGasPrice"], 16)
    base = int(block.get("baseFeePerGas") or "0x0", 16)
    return base * used, max(price - base, 0) * used


def dollars(net: dict[str, int], price: dict[str, float], decimals: dict[str, int]) -> tuple[float, bool]:
    """A net in dollars and whether every token in it had a price. Ether is priced as wrapped ether."""
    total, full = 0.0, True
    for tok, v in net.items():
        key = WETH if tok == ETH else tok
        p = price.get(key)
        if p is None or (tok != ETH and key not in decimals):
            full = False
            continue
        total += v / 10 ** (18 if tok == ETH else decimals[key]) * p
    return total, full


def own_addresses(receipt: dict, loans: list[dict]) -> set[str]:
    """The trader's own addresses: the sender, the contract it called, every borrower the loan events name."""
    own = {receipt["from"].lower(), (receipt.get("to") or receipt["from"]).lower()}
    for ln in loans:
        own.add(ln["borrower"])
        if ln.get("also"):
            own.add(ln["also"])
    return own


def measure(tx: str, receipt: dict, trace: dict, block: dict, loans: list[dict], price: dict[str, float],
            decimals: dict[str, int]) -> dict:
    """One flash-loan transaction: what it was for, what it borrowed, and where its money went, in dollars.
    ``loans`` are its decoded loan events with ``token`` already an address."""
    logs = receipt["logs"]
    own = own_addresses(receipt, loans)
    moves = value_moves(trace)
    net = nets(logs, moves, own)
    kept, full = dollars(net, price, decimals)
    eth = price.get(WETH)
    burnt, tip = gas(receipt, block)
    direct = to_builder(moves, block["miner"])
    borrowed, fee, loans_priced = 0.0, 0.0, True
    for ln in loans:
        p, d = price.get(ln["token"]), decimals.get(ln["token"])
        if p is None or d is None:
            loans_priced = False
            continue
        borrowed += ln["amount"] / 10 ** d * p
        fee += ln["fee"] / 10 ** d * p
    wei = (eth or 0.0) / 1e18
    rec = {"tx": tx, "day": day_of(int(block["timestamp"], 16)), "trader": (receipt.get("to") or receipt["from"]).lower(),
           "class": classify(lg["topics"][0] for lg in logs if lg["topics"]),
           "lenders": sorted({lender_name(ln) for ln in loans}), "loans": len(loans),
           "priced": bool(full and loans_priced and eth), "borrowed": borrowed, "fee": fee,
           "kept": kept, "burnt": burnt * wei, "tip": tip * wei, "direct": direct * wei}
    rec.update(split(rec))
    return rec


def split(rec: dict) -> dict:
    """The gain of a transaction and who got it. The four parts add up to the gain."""
    gain = rec["kept"] + rec["direct"] + rec["fee"]
    return {"gain": gain, "trader_net": rec["kept"] - rec["burnt"] - rec["tip"], "builder": rec["tip"] + rec["direct"],
            "clean": bool(rec["priced"] and rec["class"] in ("trading", "liquidation") and rec["borrowed"] > 0
                          and abs(rec["kept"] + rec["direct"]) <= CLEAN * rec["borrowed"])}


def day_of(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def in_sample(tx: str, k: int) -> bool:
    return int(tx, 16) % k == 0


def draw(n: int, target: int = TARGET) -> int:
    """K of the 1-in-K draw for ``n`` transactions."""
    return max(1, math.ceil(n / target))


# ---------------------------------------------------------------- the summary (no address in it)

def _q(xs: list[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return 0.0
    i = (len(s) - 1) * q
    lo, hi = int(math.floor(i)), int(math.ceil(i))
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def _top(by: dict[str, float], n: int) -> float:
    """The share of the positive total held by the ``n`` largest."""
    pos = sorted((v for v in by.values() if v > 0), reverse=True)
    return sum(pos[:n]) / sum(pos) if pos else 0.0


def survey(loans: list[dict], price_by_day: dict[str, dict[str, float]], decimals: dict[str, int]) -> dict:
    """The whole week from its loan events alone: how many, from which lender, how much, how concentrated."""
    txs = {ln["tx"] for ln in loans}
    by_lender: dict[str, dict] = defaultdict(lambda: {"loans": 0, "borrowed": 0.0, "unpriced": 0})
    by_day: Counter = Counter()
    per_borrower: Counter = Counter()
    seen = set()
    for ln in loans:
        row = by_lender[lender_name(ln)]
        row["loans"] += 1
        p, d = price_by_day.get(ln["day"], {}).get(ln["token"]), decimals.get(ln["token"])
        if p is None or d is None:
            row["unpriced"] += 1
        else:
            row["borrowed"] += ln["amount"] / 10 ** d * p
        if ln["tx"] not in seen:
            seen.add(ln["tx"])
            by_day[ln["day"]] += 1
            per_borrower[ln["borrower"]] += 1
    counts = sorted(per_borrower.values(), reverse=True)
    return {"loans": len(loans), "transactions": len(txs), "by_day": dict(sorted(by_day.items())),
            "by_lender": {k: {"loans": v["loans"], "borrowed": round(v["borrowed"]), "unpriced": v["unpriced"]}
                          for k, v in sorted(by_lender.items(), key=lambda kv: -kv[1]["loans"])},
            "borrowed": round(sum(v["borrowed"] for v in by_lender.values())),
            "borrowers": len(counts), "top1_share": counts[0] / len(txs) if counts else 0.0,
            "top5_share": sum(counts[:5]) / len(txs) if counts else 0.0,
            "top20_share": sum(counts[:20]) / len(txs) if counts else 0.0,
            "one_time_borrowers": sum(1 for c in counts if c == 1)}


def summary(recs: list[dict], k: int, failed: int = 0) -> dict:
    """The measured draw: what the transactions were for, and for the clean trades the gain and its split."""
    out: dict = {"k": k, "measured": len(recs), "not_measured": failed, "classes": {}}
    for c in CLASSES:
        rs = [r for r in recs if r["class"] == c]
        out["classes"][c] = {"n": len(rs), "share": len(rs) / len(recs) if recs else 0.0,
                             "priced": sum(1 for r in rs if r["priced"]),
                             "borrowed": round(sum(r["borrowed"] for r in rs)),
                             "median_borrowed": round(_q([r["borrowed"] for r in rs if r["priced"]], 0.5)),
                             "median_cost": round(_q([r["burnt"] + r["tip"] + r["direct"] + r["fee"]
                                                      for r in rs if r["priced"]], 0.5), 2)}
    for c in ("trading", "liquidation"):
        rs = [r for r in recs if r["class"] == c]
        clean = [r for r in rs if r["clean"]]
        gain = sum(r["gain"] for r in clean)
        parts = {"trader": sum(r["trader_net"] for r in clean), "builder": sum(r["builder"] for r in clean),
                 "burn": sum(r["burnt"] for r in clean), "lender": sum(r["fee"] for r in clean)}
        by: dict[str, float] = defaultdict(float)
        n_by: Counter = Counter()
        for r in clean:
            by[r["trader"]] += r["trader_net"]
            n_by[r["trader"]] += 1
        few = [t for t, n in n_by.items() if n <= 2]
        out[c] = {"n": len(rs), "clean": len(clean), "unpriced": sum(1 for r in rs if not r["priced"]),
                  "moved_own_money": sum(1 for r in rs if r["priced"] and not r["clean"]),
                  "gain": round(gain), "gain_week": round(gain * k),
                  "parts": {p: round(v) for p, v in parts.items()},
                  "shares": {p: (v / gain if gain > 0 else 0.0) for p, v in parts.items()},
                  "median_gain": round(_q([r["gain"] for r in clean], 0.5), 2),
                  "median_trader_net": round(_q([r["trader_net"] for r in clean], 0.5), 2),
                  "q10_trader_net": round(_q([r["trader_net"] for r in clean], 0.1), 2),
                  "q90_trader_net": round(_q([r["trader_net"] for r in clean], 0.9), 2),
                  "lost": sum(1 for r in clean if r["trader_net"] < 0) / len(clean) if clean else 0.0,
                  "under_1": sum(1 for r in clean if r["trader_net"] < 1) / len(clean) if clean else 0.0,
                  "median_gas": round(_q([r["burnt"] + r["tip"] for r in clean], 0.5), 2),
                  "median_borrowed": round(_q([r["borrowed"] for r in clean], 0.5)),
                  "traders": len(by), "traders_ahead": sum(1 for v in by.values() if v > 0),
                  "top1": _top(by, 1), "top5": _top(by, 5), "top10": _top(by, 10),
                  "top5_trades": sum(n for _, n in n_by.most_common(5)) / len(clean) if clean else 0.0,
                  "occasional": {"traders": len(few), "trades": sum(n_by[t] for t in few),
                                 "net": round(sum(by[t] for t in few), 2),
                                 "ahead": sum(1 for t in few if by[t] > 0)}}
    return out


def after(recs: list[dict], ether: dict[str, float] | None = None) -> dict:
    """What was looked at once the result was in (not declared, so it changes no figure above it): how much of
    the trades' gain rests on its two largest transactions, the split without them, the traders by how often they
    trade, and the days. ``ether`` is ether's price at the start of each day."""
    T = sorted([r for r in recs if r["class"] == "trading" and r["clean"]], key=lambda r: -r["gain"])
    L = [r for r in recs if r["class"] == "liquidation" and r["clean"]]

    def parts(rs: list[dict]) -> dict:
        g = sum(r["gain"] for r in rs)
        p = {"trader": sum(r["trader_net"] for r in rs), "builder": sum(r["builder"] for r in rs),
             "burn": sum(r["burnt"] for r in rs), "lender": sum(r["fee"] for r in rs)}
        return {"n": len(rs), "gain": round(g), "shares": {k: (v / g if g > 0 else 0.0) for k, v in p.items()}}

    def groups(rs: list[dict]) -> tuple[dict, dict]:
        by: dict[str, float] = defaultdict(float)
        n_by: Counter = Counter()
        for r in rs:
            by[r["trader"]] += r["trader_net"]
            n_by[r["trader"]] += 1

        def one(ts: list[str]) -> dict:
            return {"traders": len(ts), "trades": sum(n_by[t] for t in ts), "net": round(sum(by[t] for t in ts), 2),
                    "ahead": sum(1 for t in ts if by[t] > 0), "median": round(_q([by[t] for t in ts], 0.5), 2)}
        return one([t for t, n in n_by.items() if n <= 2]), one([t for t, n in n_by.items() if n > 2])

    total = sum(r["gain"] for r in T)
    rest = T[2:]
    few, regular = groups(rest)
    paid = [r for r in rest if r["direct"] > 0]
    days = {}
    for d in sorted({r["day"] for r in recs}):
        days[d] = {"transactions": sum(1 for r in recs if r["day"] == d),
                   "trades_gain": round(sum(r["gain"] for r in T if r["day"] == d)),
                   "traders_net": round(sum(r["trader_net"] for r in T if r["day"] == d)),
                   "liquidations": sum(1 for r in L if r["day"] == d),
                   "liquidations_gain": round(sum(r["gain"] for r in L if r["day"] == d)),
                   "ether": round((ether or {}).get(d, 0.0))}
    falls = [1 - days[b]["ether"] / days[a]["ether"] for a, b in zip(list(days), list(days)[1:])
             if days[a]["ether"] and days[b]["ether"]]
    return {"largest_two": [{"gain": round(r["gain"]), "borrowed": round(r["borrowed"]),
                             "to_builder": round(r["builder"], 2)} for r in T[:2]],
            "largest_two_share": (sum(r["gain"] for r in T[:2]) / total if total > 0 else 0.0),
            "without_them": parts(rest),
            "occasional_without_them": few, "regular_without_them": regular,
            "borrowed": round(sum(r["borrowed"] for r in T)),
            "gain_per_1000_borrowed": (1000 * total / sum(r["borrowed"] for r in T)
                                       if sum(r["borrowed"] for r in T) > 0 else 0.0),
            "over_100": (sum(1 for r in T if r["trader_net"] > 100) / len(T) if T else 0.0),
            "over_1000": sum(1 for r in T if r["trader_net"] > 1000), "trades": len(T),
            "paid_builder_directly": {"n": len(paid), "builder_share": (
                sum(r["builder"] for r in paid) / sum(r["gain"] for r in paid)
                if paid and sum(r["gain"] for r in paid) > 0 else 0.0)},
            "days": days, "largest_fall_in_ether_within_a_day": round(max(falls), 3) if falls else 0.0}


def _usd(x: float) -> str:
    a = abs(x)
    s = f"${a / 1e9:.2f} billion" if a >= 1e9 else f"${a / 1e6:.1f} million" if a >= 1e6 else f"${a:,.0f}" if a >= 100 \
        else f"${a:,.2f}"
    return ("-" if x < 0 else "") + s


def card(doc: dict) -> str:
    """The study in plain lines."""
    s, m = doc["survey"], doc.get("measure")
    L = [f"Flash loans on Ethereum, {doc['days'][0]} to {doc['days'][-1]} (public records; nothing traded)",
         f"  The week: {s['loans']:,} flash loans in {s['transactions']:,} transactions, about "
         f"{s['transactions'] / len(doc['days']):,.0f} a day; {_usd(s['borrowed'])} borrowed (tokens with a price).",
         "  By lender: " + "; ".join(f"{k} {v['loans']:,} ({_usd(v['borrowed'])})" for k, v in s["by_lender"].items()) + ".",
         f"  Who borrows: {s['borrowers']:,} borrowing contracts. The busiest one made {s['top1_share']:.0%} of the "
         f"transactions, the busiest five {s['top5_share']:.0%}, the busiest twenty {s['top20_share']:.0%}; "
         f"{s['one_time_borrowers']:,} appeared once."]
    if not m:
        return "\n".join(L + ["  The money is not measured yet (flash measure)."])
    L.append(f"  Measured in full: 1 transaction in {m['k']} ({m['measured']:,}; {m['not_measured']} could not be read).")
    L.append("  What they were for: " + "; ".join(
        f"{CLASS_SAYS[c]} {m['classes'][c]['share']:.0%}" for c in CLASSES) + ".")
    for c, label in (("trading", "Trades"), ("liquidation", "Liquidations")):
        t = m[c]
        if not t["clean"]:
            L.append(f"  {label}: {t['n']} in the draw, none measured cleanly.")
            continue
        sh = t["shares"]
        L += [f"  {label}: {t['clean']:,} measured cleanly of {t['n']:,} ({t['unpriced']} had a token with no price, "
              f"{t['moved_own_money']} moved their own money).",
              f"    The gain: {_usd(t['gain'])} in the draw, about {_usd(t['gain_week'])} for the whole week.",
              f"    Who got it: the trader {sh['trader']:.0%}, the block's builder {sh['builder']:.0%}, "
              f"burnt as gas {sh['burn']:.0%}, the lender {sh['lender']:.0%}.",
              f"    One trade: borrowed {_usd(t['median_borrowed'])}, gained {_usd(t['median_gain'])}, left the trader "
              f"{_usd(t['median_trader_net'])} (the middle one; one in ten left under {_usd(t['q10_trader_net'])}, one in "
              f"ten over {_usd(t['q90_trader_net'])}). {t['lost']:.0%} lost money after gas; {t['under_1']:.0%} left "
              f"under $1. Gas for one: {_usd(t['median_gas'])}.",
              f"    Who the traders are: {t['traders']:,} contracts, {t['traders_ahead']:,} of them ahead. The best one "
              f"took {t['top1']:.0%} of what traders made, the best five {t['top5']:.0%}, the best ten {t['top10']:.0%}; "
              f"the five busiest made {t['top5_trades']:.0%} of the trades.",
              f"    Occasional traders (one or two trades in the draw): {t['occasional']['traders']:,} contracts, "
              f"{t['occasional']['trades']:,} trades, {_usd(t['occasional']['net'])} between them; "
              f"{t['occasional']['ahead']:,} ahead."]
    a = doc.get("after")
    if a:
        w, big, k = a["without_them"], a["largest_two"], m["k"]
        o, g = a["occasional_without_them"], a["regular_without_them"]
        L += ["  After the fact (looked at once the result was in; not declared, so no figure above changes):",
              f"    Two transactions carry {a['largest_two_share']:.0%} of the trades' gain ("
              + " and ".join(_usd(b["gain"]) for b in big) + "); they paid the block's builder "
              + " and ".join(_usd(b["to_builder"]) for b in big) + ", which is not how a contested trade looks. They "
              "may be people taking their own money out through a contract the rules do not recognise.",
              f"    Without them: {_usd(w['gain'])} in the draw, about {_usd(w['gain'] * k)} for the week: the trader "
              f"{w['shares']['trader']:.0%}, the block's builder {w['shares']['builder']:.0%}, burnt as gas "
              f"{w['shares']['burn']:.0%}.",
              f"    Occasional traders without them: {o['traders']:,} contracts, {o['trades']:,} trades, "
              f"{_usd(o['net'])} between them; {o['ahead']:,} ahead; the middle one {_usd(o['median'])}.",
              f"    Regular traders (three or more trades in the draw): {g['traders']:,} contracts, {g['trades']:,} "
              f"trades, {_usd(g['net'])} between them; {g['ahead']:,} ahead; the middle one {_usd(g['median'])}.",
              f"    A trade left its trader over $100 in {a['over_100']:.1%} of cases and over $1,000 in "
              f"{a['over_1000']} of {a['trades']:,}. The clean trades borrowed {_usd(a['borrowed'])} between them: "
              f"{_usd(a['gain_per_1000_borrowed'])} gained for each $1,000 borrowed.",
              "    By day (ether at the start of the day; the trades' gain; the liquidations' gain): " + "; ".join(
                  f"{d[5:]} {_usd(v['ether'])}, {_usd(v['trades_gain'])}, {_usd(v['liquidations_gain'])}"
                  for d, v in a["days"].items()) + ".",
              f"    Kept is valued at each day's opening price, and ether fell as much as "
              f"{a['largest_fall_in_ether_within_a_day']:.0%} from one day's start to the next: gains held in ether on "
              "the falling days are valued up to that much too high."]
    L += ["  Not seen: attempts that failed and never reached the chain; a gain sent to a third address in the same",
          "  transaction (counted as not kept); loans taken inside a pool with no event (Uniswap V2 and V4, Balancer V3).",
          "  This counts what the winners won. It is not a forecast, and nothing here was or can be traded."]
    return "\n".join(L)


# ---------------------------------------------------------------- reading the chain (read-only)

class ChainError(RuntimeError):
    pass


class Chain:
    """Read-only JSON-RPC to a public endpoint: identified, paced, backing off when told to slow down."""

    def __init__(self, url: str = ENDPOINT, gap: float = 1.0, timeout: float = 90.0):
        self.url, self.gap, self.timeout, self._last, self.calls = url, gap, timeout, 0.0, 0

    def _post(self, payload):
        body = json.dumps(payload).encode()
        for attempt in range(7):
            wait = self._last + self.gap - time.time()
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            self.calls += 1
            req = urllib.request.Request(self.url, data=body, headers={"User-Agent": AGENT,
                                                                       "content-type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.loads(r.read())
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 407):                         # refused: do not get around it
                    raise ChainError(f"refused: HTTP {e.code}") from e
                try:
                    out = json.loads(e.read())                        # an error said in the body (a bad range, say)
                except (ValueError, OSError):
                    out = None
                if e.code in (429, 500, 502, 503, 504):
                    out = None
                elif out is None:
                    raise ChainError(f"HTTP {e.code}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
                out = None
            if out is not None and not _limited(out):
                return out
            time.sleep(min(20.0 * (attempt + 1), 120.0))              # asked to slow down, or a passing fault
        raise ChainError("the endpoint kept refusing or failing; stopped")

    def call(self, method: str, params: list):
        out = self._post({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
        if "error" in out:
            raise ChainError(f"{method}: {str(out['error'])[:200]}")
        return out.get("result")

    def batch(self, calls: list[tuple[str, list]]) -> list:
        """Up to three calls in one request; each answer is its result or a ChainError."""
        out = self._post([{"jsonrpc": "2.0", "id": i, "method": m, "params": p} for i, (m, p) in enumerate(calls)])
        if isinstance(out, dict):
            raise ChainError(f"batch: {str(out.get('error'))[:200]}")
        by = {o.get("id"): o for o in out}
        return [ChainError(str(by[i]["error"])[:200]) if i not in by or "error" in by[i] else by[i].get("result")
                for i in range(len(calls))]

    def view(self, to: str, sig: str, args: str = "", block: str = "latest") -> str:
        """A read-only call of a contract's function; the raw answer."""
        return self.call("eth_call", [{"to": to, "data": selector(sig) + args}, block])


def _limited(out) -> bool:
    errs = [o.get("error") for o in (out if isinstance(out, list) else [out]) if isinstance(o, dict) and o.get("error")]
    return any(isinstance(e, dict) and (e.get("code") in (15, 429) or "rate limit" in str(e.get("message", "")).lower())
               for e in errs)


def first_block_at(chain: Chain, ts: int, hi: int) -> int:
    """The first block stamped at or after ``ts`` (a search between an early guess and ``hi``)."""
    def stamp(n: int) -> int:
        return int(chain.call("eth_getBlockByNumber", [hex(n), False])["timestamp"], 16)
    lo = max(1, hi - int((stamp(hi) - ts) / 12) - 2000)
    while stamp(lo) >= ts:
        lo = max(1, lo - 5000)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if stamp(mid) >= ts:
            hi = mid
        else:
            lo = mid
    return hi


def home() -> Path:
    p = config.home() / "flash" / f"{DAYS[0]}_{DAYS[-1]}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load(p: Path, default):
    return json.loads(p.read_text()) if p.exists() else default


def _lines(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def bounds(chain: Chain) -> dict:
    """Each day's first block, and the block after the week's last."""
    p = home() / "blocks.json"
    b = _load(p, {})
    if len(b) == len(DAYS) + 1:
        return b
    head = int(chain.call("eth_blockNumber", []), 16)
    marks = list(DAYS) + ["end"]
    for i, d in enumerate(marks):
        if d in b:
            continue
        day = DAYS[-1] if d == "end" else d
        ts = int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()) + (86400 if d == "end" else 0)
        b[d] = first_block_at(chain, ts, head)
        p.write_text(json.dumps(b))
    return b


def collect(chain: Chain, say=print) -> list[dict]:
    """Every flash-loan event of the week, decoded, kept under the home (not in git). Picks up where it stopped."""
    b = bounds(chain)
    p, done_p = home() / "loans.jsonl", home() / "done.json"
    done = _load(done_p, {"next": b[DAYS[0]]})
    days = [(d, b[d]) for d in DAYS]
    with p.open("a") as f:
        while done["next"] < b["end"]:
            a = done["next"]
            z = min(a + SPAN - 1, b["end"] - 1)
            logs = chain.call("eth_getLogs", [{"fromBlock": hex(a), "toBlock": hex(z), "topics": [list(LOAN_TOPIC)]}])
            for lg in logs:
                n = int(lg["blockNumber"], 16)
                day = [d for d, first in days if first <= n][-1]
                for ln in decode(lg):
                    f.write(json.dumps({**ln, "tx": lg["transactionHash"].lower(), "block": n, "day": day,
                                        "li": int(lg["logIndex"], 16)}) + "\n")
            f.flush()
            done["next"] = z + 1
            done_p.write_text(json.dumps(done))
            if ((z + 1 - b[DAYS[0]]) // SPAN) % 50 == 0:
                say(f"  loans: blocks to {z} of {b['end'] - 1}")
    return unique(_lines(p))


def unique(loans: list[dict]) -> list[dict]:
    """Each loan once (a stretch of blocks read twice after a stop writes its lines twice)."""
    seen, out = set(), []
    for ln in loans:
        key = (ln["tx"], ln.get("li"), str(ln["token"]), ln["amount"])
        if key not in seen:
            seen.add(key)
            out.append(ln)
    return out


def pool_tokens(chain: Chain, loans: list[dict]) -> list[dict]:
    """Give a Uniswap V3 loan its token's address (the pool's first or second)."""
    p = home() / "pools.json"
    pools = _load(p, {})
    for ln in loans:
        if ln["kind"] != "uniswap3" or not isinstance(ln["token"], int):
            continue
        if ln["lender"] not in pools:
            try:
                pools[ln["lender"]] = [_addr(chain.view(ln["lender"], "token0()")), _addr(chain.view(ln["lender"], "token1()"))]
            except ChainError:
                pools[ln["lender"]] = [None, None]
            p.write_text(json.dumps(pools))
        ln["token"] = pools[ln["lender"]][ln["token"]] or "unknown"
    return loans


def prices(chain: Chain, tokens: set[str], say=print) -> tuple[dict[str, dict[str, float]], dict[str, int]]:
    """Dollars per whole token at the start of each day, from Aave V3's own price oracle, and each token's
    decimals. A token the oracle does not list has no price."""
    p = home() / "prices.json"
    doc = _load(p, {"price": {}, "decimals": {}, "none": []})
    b = bounds(chain)
    pool = next(a for a, n in LENDERS.items() if n == "Aave V3")
    provider = _addr(chain.view(pool, "ADDRESSES_PROVIDER()"))
    oracle = _addr(chain.view(provider, "getPriceOracle()"))
    unit = int(chain.view(oracle, "BASE_CURRENCY_UNIT()"), 16)
    todo = sorted(t for t in tokens | {WETH} if t.startswith("0x") and t not in doc["decimals"] and t not in doc["none"])
    for i, t in enumerate(todo):
        arg = t[2:].rjust(64, "0")
        try:
            first = int(chain.view(oracle, "getAssetPrice(address)", arg, hex(b[DAYS[0]])), 16)
            dec = int(chain.view(t, "decimals()"), 16)
        except (ChainError, ValueError):
            first = 0
            dec = None
        if not first or dec is None or dec > 36:
            doc["none"].append(t)
        else:
            doc["decimals"][t] = dec
            for d in DAYS:
                v = first if d == DAYS[0] else int(chain.view(oracle, "getAssetPrice(address)", arg, hex(b[d])), 16)
                doc["price"].setdefault(d, {})[t] = v / unit
        p.write_text(json.dumps(doc))
        if (i + 1) % 25 == 0:
            say(f"  prices: {i + 1} of {len(todo)} tokens")
    return doc["price"], doc["decimals"]


def measure_week(chain: Chain, loans: list[dict], say=print) -> tuple[list[dict], int, int]:
    """Measure the fixed draw in full. Returns (records, K, how many could not be read)."""
    by_tx: dict[str, list[dict]] = defaultdict(list)
    for ln in loans:
        by_tx[ln["tx"]].append(ln)
    k = draw(len(by_tx))
    todo = sorted(t for t in by_tx if in_sample(t, k))
    raw_p = home() / "raw.jsonl"
    have = {r["tx"]: r for r in _lines(raw_p)}
    with raw_p.open("a") as f:
        for i, tx in enumerate(todo):
            if tx in have:
                continue
            blk = hex(by_tx[tx][0]["block"])
            try:
                rc, tr, bl = chain.batch([("eth_getTransactionReceipt", [tx]),
                                          ("debug_traceTransaction", [tx, {"tracer": "callTracer"}]),
                                          ("eth_getBlockByNumber", [blk, False])])
            except ChainError as e:
                rc = tr = bl = e
            if any(isinstance(x, ChainError) or x is None for x in (rc, tr, bl)):
                row = {"tx": tx, "failed": True}
            else:
                money = (TRANSFER, DEPOSIT, WITHDRAWAL)
                row = {"tx": tx, "from": rc["from"], "to": rc.get("to"), "gasUsed": rc["gasUsed"],
                       "effectiveGasPrice": rc["effectiveGasPrice"],
                       "logs": [{"address": lg["address"], "topics": lg["topics"],          # every event's name;
                                 "data": lg["data"] if lg["topics"][0].lower() in money else "0x"}  # data for money
                                for lg in rc["logs"] if lg["topics"]],
                       "moves": value_moves(tr), "miner": bl["miner"], "baseFeePerGas": bl.get("baseFeePerGas"),
                       "timestamp": bl["timestamp"]}
            have[tx] = row
            f.write(json.dumps(row) + "\n")
            f.flush()
            if (i + 1) % 100 == 0:
                say(f"  measured {i + 1} of {len(todo)}")
    tokens = {ln["token"] for ln in loans if isinstance(ln["token"], str)}
    for tx in todo:                                                      # price what a trader ended with more or less of
        r = have[tx]
        if not r.get("failed"):
            own = own_addresses(r, by_tx[tx])
            tokens |= set(nets(r["logs"], [tuple(m) for m in r["moves"]], own)) - {ETH}
    price, decimals = prices(chain, tokens, say)
    recs, failed = [], 0
    for tx in todo:
        r = have[tx]
        if r.get("failed"):
            failed += 1
            continue
        block = {"miner": r["miner"], "baseFeePerGas": r["baseFeePerGas"], "timestamp": r["timestamp"]}
        receipt = {"from": r["from"], "to": r["to"], "gasUsed": r["gasUsed"], "effectiveGasPrice": r["effectiveGasPrice"],
                   "logs": r["logs"]}
        trace = {"calls": [{"type": "CALL", "from": a, "to": b_, "value": hex(v)} for a, b_, v in r["moves"]]}
        day = day_of(int(r["timestamp"], 16))
        recs.append(measure(tx, receipt, trace, block, by_tx[tx], price.get(day, {}), decimals))
    return recs, k, failed


def publishable(doc: dict) -> dict:
    """Refuse to write a summary that carries an address or a transaction hash."""
    text = json.dumps(doc)
    if re.search(r"0x[0-9a-fA-F]{40}", text):
        raise ValueError("an address or a hash is in the summary: not written")
    return doc


def cmd(a) -> int:
    path = OUT / f"{NAME}.json"
    if a.what == "plan":
        print(__doc__.split("The rules below", 1)[1].split('What it cannot see', 1)[0].strip())
        print(f"\nEndpoint: {ENDPOINT} (read-only). Kept locally under {home()} (not in git); the summary in {path}.")
        return 0
    if a.what == "show":
        if not path.exists():
            print("No study yet: flash collect, then flash measure.")
            return 1
        print(card(json.loads(path.read_text())))
        return 0
    if a.what == "after":
        rp = home() / "records.jsonl"
        if not path.exists() or not rp.exists():
            print("Nothing measured here yet: flash collect, then flash measure.")
            return 1
        doc = json.loads(path.read_text())
        doc["after"] = after(_lines(rp), {d: p.get(WETH, 0.0)
                                          for d, p in _load(home() / "prices.json", {}).get("price", {}).items()})
        path.write_text(json.dumps(publishable(doc), indent=1) + "\n")
        print(card(doc))
        return 0
    chain = Chain()
    OUT.mkdir(parents=True, exist_ok=True)
    doc = _load(path, {"id": NAME, "days": list(DAYS), "chain": "Ethereum mainnet", "source": ENDPOINT})
    loans = pool_tokens(chain, collect(chain))
    if a.what == "collect":
        price, decimals = prices(chain, {ln["token"] for ln in loans if isinstance(ln["token"], str)})
        doc["survey"] = survey(loans, price, decimals)
        doc["collected_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
        path.write_text(json.dumps(publishable(doc), indent=1) + "\n")
        print(card(doc))
        return 0
    if "measure" in doc and not a.again:
        print("Already measured (the draw is fixed; --again says why in the write-up).")
        print(card(doc))
        return 0
    recs, k, failed = measure_week(chain, loans)
    price, decimals = prices(chain, set())
    doc["survey"] = survey(loans, price, decimals)
    doc["measure"] = summary(recs, k, failed)
    doc["measured_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    (home() / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    path.write_text(json.dumps(publishable(doc), indent=1) + "\n")
    print(card(doc))
    return 0


def add_cli(sub) -> None:
    p = sub.add_parser("flash", help="flash loans on paper: what a week of them was for and who collected the "
                                     "gain (public records, read-only; docs/FLASH.md)")
    p.add_argument("what", choices=("plan", "collect", "measure", "show", "after"))
    p.add_argument("--again", action="store_true", help="measure again over a saved study (say why in the write-up)")
    p.set_defaults(fn=cmd)
