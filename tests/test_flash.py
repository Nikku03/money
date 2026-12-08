"""The flash-loan paper study (brain/flash.py): the hash, the event readers, the sorting rule, one
transaction's money, the split of a gain, the draw and the summary. No network: every chain answer is made up."""
import json
import unittest
from pathlib import Path

from brain import flash

A, B, C, D = ("0x" + c * 40 for c in "abcd")          # trader's wallet, its contract, a pool, the block's builder
TOKEN = "0x" + "7" * 40


def word(x) -> str:
    return (x[2:] if isinstance(x, str) else format(x, "x")).rjust(64, "0")


def t(addr: str) -> str:
    return "0x" + word(addr)


def transfer(token, src, dst, amount):
    return {"address": token, "topics": [flash.TRANSFER, t(src), t(dst)], "data": "0x" + word(amount)}


def morpho_loan(borrower, token, amount, tx="0x" + "1" * 64):
    return {"address": "0xbbbbbbbbbb9cc5e90e3b3af64bdaf62c37eeffcb", "transactionHash": tx, "blockNumber": "0x10",
            "logIndex": "0x1", "topics": [flash.topic(flash.LOANS["morpho"]), t(borrower), t(token)],
            "data": "0x" + word(amount)}


class Hash(unittest.TestCase):
    def test_known_values(self):
        self.assertEqual(flash.keccak256(b"").hex(), "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470")
        self.assertEqual(flash.topic("Transfer(address,address,uint256)"),
                         "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef")
        self.assertEqual(flash.selector("decimals()"), "0x313ce567")
        self.assertEqual(flash.selector("transfer(address,uint256)"), "0xa9059cbb")

    def test_a_long_input_crosses_blocks(self):
        self.assertEqual(len(flash.keccak256(b"x" * 500)), 32)
        self.assertNotEqual(flash.keccak256(b"x" * 136), flash.keccak256(b"x" * 137))


class Events(unittest.TestCase):
    def test_morpho(self):
        (ln,) = flash.decode(morpho_loan(B, TOKEN, 5_000))
        self.assertEqual((ln["kind"], ln["borrower"], ln["token"], ln["amount"], ln["fee"]), ("morpho", B, TOKEN, 5_000, 0))
        self.assertEqual(flash.lender_name(ln), "Morpho")

    def test_aave3_fee_only_when_repaid_in_the_transaction(self):
        base = {"address": "0x87870bca3f3fd6335c3f4ce8392d69350b4fa4e2",
                "topics": [flash.topic(flash.LOANS["aave3"]), t(B), t(TOKEN), "0x" + word(0)]}
        (ln,) = flash.decode({**base, "data": "0x" + word(A) + word(1_000) + word(0) + word(5)})
        self.assertEqual((ln["borrower"], ln["also"], ln["token"], ln["amount"], ln["fee"]), (B, A, TOKEN, 1_000, 5))
        (ln,) = flash.decode({**base, "data": "0x" + word(A) + word(1_000) + word(2) + word(5)})   # kept as a debt
        self.assertEqual(ln["fee"], 0)

    def test_balancer_and_maker_share_a_name(self):
        tp = flash.topic(flash.LOANS["balancer"])
        (ln,) = flash.decode({"address": "0xba12222222228d8ba445958a75a0704d566bf2c8", "topics": [tp, t(B), t(TOKEN)],
                              "data": "0x" + word(900) + word(0)})
        self.assertEqual((flash.lender_name(ln), ln["token"], ln["amount"]), ("Balancer V2", TOKEN, 900))
        (ln,) = flash.decode({"address": C, "topics": [tp, t(B)], "data": "0x" + word(TOKEN) + word(700) + word(1)})
        self.assertEqual((ln["token"], ln["amount"], ln["fee"]), (TOKEN, 700, 1))
        self.assertEqual(flash.lender_name(ln), "a Balancer V2 copy or Maker")

    def test_uniswap_gives_one_loan_per_side_borrowed(self):
        lg = {"address": C, "topics": [flash.topic(flash.LOANS["uniswap3"]), t(A), t(B)],
              "data": "0x" + word(0) + word(400) + word(0) + word(2)}
        (ln,) = flash.decode(lg)
        self.assertEqual((ln["token"], ln["amount"], ln["fee"], ln["borrower"]), (1, 400, 2, B))

    def test_another_event_or_shape_is_not_a_loan(self):
        self.assertEqual(flash.decode(transfer(TOKEN, A, B, 1)), [])
        self.assertEqual(flash.decode({"address": C, "topics": [flash.topic(flash.LOANS["morpho"])], "data": "0x"}), [])

    def test_the_five_names_differ(self):
        self.assertEqual(len(flash.LOAN_TOPIC), 5)


class Sorting(unittest.TestCase):
    def test_first_match_wins(self):
        liq, pos, swap = flash.LIQUIDATION[0], flash.POSITION[0], flash.SWAP[0]
        self.assertEqual(flash.classify([swap, pos, liq]), "liquidation")
        self.assertEqual(flash.classify([swap, pos]), "own loans")
        self.assertEqual(flash.classify([swap, flash.TRANSFER]), "trading")
        self.assertEqual(flash.classify([flash.TRANSFER]), "other")
        self.assertEqual(flash.classify([swap.upper().replace("0X", "0x")]), "trading")

    def test_no_name_is_in_two_lists(self):
        all_ = flash.LIQUIDATION + flash.POSITION + flash.SWAP
        self.assertEqual(len(all_), len(set(all_)))
        self.assertFalse(set(all_) & set(flash.LOAN_TOPIC))


class Money(unittest.TestCase):
    def trace(self):
        return {"type": "CALL", "from": A, "to": B, "value": "0x0", "calls": [
            {"type": "CALL", "from": C, "to": B, "value": hex(10 ** 18)},                     # a pool pays the contract
            {"type": "CALL", "from": B, "to": D, "value": hex(4 * 10 ** 17)},                 # the contract pays the builder
            {"type": "DELEGATECALL", "from": B, "to": C, "value": hex(9 * 10 ** 18)},         # moves nothing
            {"type": "CALL", "from": B, "to": C, "value": hex(5 * 10 ** 18), "error": "reverted",
             "calls": [{"type": "CALL", "from": C, "to": A, "value": hex(10 ** 18)}]},        # failed: nothing beneath
            {"type": "CALL", "from": B, "to": A, "value": hex(10 ** 17)}]}                    # to its own wallet: cancels

    def test_payments_inside_a_transaction(self):
        moves = flash.value_moves(self.trace())
        self.assertEqual(moves, [(C, B, 10 ** 18), (B, D, 4 * 10 ** 17), (B, A, 10 ** 17)])
        self.assertEqual(flash.to_builder(moves, D.upper().replace("0X", "0x")), 4 * 10 ** 17)

    def test_nets_count_tokens_ether_and_wrapped_ether(self):
        logs = [transfer(TOKEN, C, B, 1_000), transfer(TOKEN, B, C, 400), transfer(TOKEN, B, A, 50),   # last one cancels
                {"address": TOKEN, "topics": [flash.TRANSFER, t(C), t(B), "0x" + word(7)], "data": "0x"},  # an NFT: ignored
                {"address": flash.WETH, "topics": [flash.WITHDRAWAL, t(B)], "data": "0x" + word(10 ** 18)},
                {"address": TOKEN, "topics": [flash.DEPOSIT, t(B)], "data": "0x" + word(5)}]            # not wrapped ether
        net = flash.nets(logs, flash.value_moves(self.trace()), {A, B})
        self.assertEqual(net, {TOKEN: 600, flash.WETH: -10 ** 18, flash.ETH: 10 ** 18 - 4 * 10 ** 17})

    def test_gas_splits_into_burn_and_tip(self):
        self.assertEqual(flash.gas({"gasUsed": hex(100_000), "effectiveGasPrice": hex(30)}, {"baseFeePerGas": hex(20)}),
                         (2_000_000, 1_000_000))

    def test_dollars_and_missing_prices(self):
        price, dec = {TOKEN: 2.0, flash.WETH: 3000.0}, {TOKEN: 6, flash.WETH: 18}
        self.assertEqual(flash.dollars({TOKEN: 5_000_000, flash.ETH: 10 ** 17}, price, dec), (10.0 + 300.0, True))
        usd, full = flash.dollars({TOKEN: 5_000_000, C: 9}, price, dec)
        self.assertEqual((usd, full), (10.0, False))

    def one(self, kept_tokens=30_000_000, tip_price=30):
        """A trade: borrows 100,000 of a $1 token from Morpho, ends with 30 more, pays the builder 0.004 ether."""
        loans = [{**ln, "tx": "0x1"} for ln in flash.decode(morpho_loan(B, TOKEN, 100_000 * 10 ** 6))]
        receipt = {"from": A, "to": B, "gasUsed": hex(200_000), "effectiveGasPrice": hex(tip_price * 10 ** 9),
                   "logs": [transfer(TOKEN, C, B, 100_000 * 10 ** 6 + kept_tokens), transfer(TOKEN, B, C, 100_000 * 10 ** 6),
                            {"address": C, "topics": [flash.SWAP[0]], "data": "0x"}]}
        trace = {"type": "CALL", "from": A, "to": B, "calls": [{"type": "CALL", "from": B, "to": D, "value": hex(4 * 10 ** 15)},
                                                                {"type": "CALL", "from": C, "to": B, "value": hex(4 * 10 ** 15)}]}
        block = {"miner": D, "baseFeePerGas": hex(20 * 10 ** 9), "timestamp": hex(1796083200)}
        return flash.measure("0x1", receipt, trace, block, loans, {TOKEN: 1.0, flash.WETH: 2500.0}, {TOKEN: 6, flash.WETH: 18})

    def test_one_trade_and_its_split(self):
        r = self.one()
        self.assertEqual((r["class"], r["priced"], r["clean"], r["lenders"]), ("trading", True, True, ["Morpho"]))
        self.assertAlmostEqual(r["borrowed"], 100_000.0)
        self.assertAlmostEqual(r["kept"], 30.0)                       # the ether in and out cancel
        self.assertAlmostEqual(r["direct"], 10.0)                     # 0.004 ether at $2,500
        self.assertAlmostEqual(r["burnt"], 10.0)                      # 200,000 gas at 20 gwei
        self.assertAlmostEqual(r["tip"], 5.0)                         # and 10 gwei over it
        self.assertAlmostEqual(r["gain"], 40.0)
        self.assertAlmostEqual(r["trader_net"] + r["builder"] + r["burnt"] + r["fee"], r["gain"])
        self.assertAlmostEqual(r["trader_net"], 15.0)

    def test_a_transaction_that_moved_its_own_money_is_not_a_clean_trade(self):
        self.assertFalse(self.one(kept_tokens=30_000 * 10 ** 6)["clean"])      # kept 30% of the loan
        r = self.one()
        self.assertFalse(flash.split({**r, "priced": False})["clean"])
        self.assertFalse(flash.split({**r, "class": "own loans"})["clean"])


class DrawAndSummary(unittest.TestCase):
    def test_draw(self):
        self.assertEqual(flash.draw(3_999), 1)
        self.assertEqual(flash.draw(52_000), 13)
        self.assertTrue(flash.in_sample("0x" + "0" * 63 + "d", 13))
        self.assertFalse(flash.in_sample("0x" + "0" * 63 + "e", 13))

    def recs(self):
        out = []
        for i, (trader, net) in enumerate([("x", 100.0)] * 6 + [("y", 20.0)] * 2 + [("z", -5.0)] + [("w", 1.0)]):
            out.append({"tx": str(i), "trader": trader, "class": "trading", "priced": True, "clean": True, "borrowed": 1e5,
                        "fee": 0.0, "kept": net + 10, "burnt": 6.0, "tip": 4.0, "direct": 30.0, "gain": net + 40.0,
                        "trader_net": net, "builder": 34.0})
        out.append({"tx": "u", "trader": "q", "class": "own loans", "priced": True, "clean": False, "borrowed": 5e5,
                    "fee": 0.0, "kept": -3.0, "burnt": 2.0, "tip": 1.0, "direct": 0.0, "gain": -3.0, "trader_net": -6.0,
                    "builder": 1.0})
        return out

    def test_summary_adds_up_and_ranks(self):
        m = flash.summary(self.recs(), k=13, failed=2)
        self.assertEqual((m["measured"], m["not_measured"], m["classes"]["trading"]["n"]), (11, 2, 10))
        tr = m["trading"]
        self.assertEqual((tr["clean"], tr["traders"], tr["traders_ahead"]), (10, 4, 3))
        self.assertEqual(tr["gain"], 636 + 400)
        self.assertEqual(tr["gain_week"], (636 + 400) * 13)
        self.assertAlmostEqual(sum(tr["shares"].values()), 1.0)
        self.assertAlmostEqual(tr["top1"], 600 / 641)
        self.assertEqual(tr["occasional"], {"traders": 3, "trades": 4, "net": 36.0, "ahead": 2})
        self.assertAlmostEqual(tr["lost"], 0.1)

    def test_after_sets_the_two_largest_apart(self):
        recs = self.recs()
        for i, r in enumerate(recs):
            r["day"] = "2026-12-01" if i < 5 else "2026-12-02"
        recs[0].update(gain=5000.0, trader_net=4990.0, builder=0.5, direct=0.0)     # one transaction far above the rest
        a = flash.after(recs, {"2026-12-01": 2000.0, "2026-12-02": 1800.0})
        total = 5000 + 5 * 140 + 2 * 60 + 35 + 41
        self.assertEqual([b["gain"] for b in a["largest_two"]], [5000, 140])
        self.assertAlmostEqual(a["largest_two_share"], 5140 / total)
        self.assertEqual((a["without_them"]["n"], a["without_them"]["gain"]), (8, total - 5140))
        self.assertAlmostEqual(sum(a["without_them"]["shares"].values()), 1.0)
        self.assertEqual(a["occasional_without_them"], {"traders": 3, "trades": 4, "net": 36.0, "ahead": 2, "median": 1.0})
        self.assertEqual(a["regular_without_them"], {"traders": 1, "trades": 4, "net": 400.0, "ahead": 1, "median": 400.0})
        self.assertEqual((a["over_100"], a["over_1000"], a["trades"]), (0.1, 1, 10))
        self.assertAlmostEqual(a["paid_builder_directly"]["builder_share"], 8 * 34 / 756)
        self.assertEqual(a["days"]["2026-12-01"]["transactions"], 5)
        self.assertEqual(a["days"]["2026-12-01"]["trades_gain"], 5000 + 4 * 140)
        self.assertEqual(a["days"]["2026-12-02"]["transactions"], 6)
        self.assertAlmostEqual(a["largest_fall_in_ether_within_a_day"], 0.1)
        # the declared summary is not touched by the later look
        before = flash.summary(recs, 13)
        doc = {"days": list(flash.DAYS), "measure": before, "after": a, "survey": {
            "loans": 1, "transactions": 1, "borrowed": 1.0, "by_lender": {}, "borrowers": 1, "top1_share": 1.0,
            "top5_share": 1.0, "top20_share": 1.0, "one_time_borrowers": 1}}
        text = flash.card(flash.publishable(doc))
        self.assertIn("After the fact", text)
        self.assertIn("not declared", text)
        self.assertEqual(flash.summary(recs, 13), before)

    def test_survey_counts_the_week(self):
        loans = [{"kind": "morpho", "lender": "0xbbbbbbbbbb9cc5e90e3b3af64bdaf62c37eeffcb", "borrower": B, "token": TOKEN,
                  "amount": 2_000_000, "fee": 0, "tx": f"0x{i}", "day": "2026-12-01"} for i in range(3)]
        loans.append({**loans[0], "borrower": C, "tx": "0x9", "token": C, "day": "2026-12-02"})
        s = flash.survey(loans, {"2026-12-01": {TOKEN: 1.0}}, {TOKEN: 6})
        self.assertEqual((s["loans"], s["transactions"], s["borrowers"], s["one_time_borrowers"]), (4, 4, 2, 1))
        self.assertEqual(s["by_lender"]["Morpho"], {"loans": 4, "borrowed": 6, "unpriced": 1})
        self.assertAlmostEqual(s["top1_share"], 0.75)

    def test_card_and_no_address_published(self):
        loans = [{"kind": "morpho", "lender": "0xbbbbbbbbbb9cc5e90e3b3af64bdaf62c37eeffcb", "borrower": B, "token": TOKEN,
                  "amount": 2_000_000, "fee": 0, "tx": "0x1", "day": "2026-12-01"}]
        doc = {"days": list(flash.DAYS), "survey": flash.survey(loans, {"2026-12-01": {TOKEN: 1.0}}, {TOKEN: 6}),
               "measure": flash.summary(self.recs(), 13)}
        text = flash.card(flash.publishable(doc))
        self.assertIn("Who got it: the trader", text)
        self.assertIn("nothing traded", text)
        self.assertNotIn("0x", json.dumps(doc))
        with self.assertRaises(ValueError):
            flash.publishable({"trader": B})

    def test_unique_drops_a_stretch_read_twice(self):
        a = {"tx": "0x1", "li": 3, "token": TOKEN, "amount": 5}
        self.assertEqual(flash.unique([a, dict(a), {**a, "li": 4}]), [a, {**a, "li": 4}])


class Client(unittest.TestCase):
    def test_a_slow_down_answer_is_recognised(self):
        self.assertTrue(flash._limited({"error": {"code": 15, "message": "You reached Public endpoint rate limit"}}))
        self.assertTrue(flash._limited([{"result": "0x1"}, {"error": {"code": -1, "message": "Rate limit hit"}}]))
        self.assertFalse(flash._limited({"error": {"code": 3, "message": "execution reverted"}}))
        self.assertFalse(flash._limited({"result": "0x1"}))

    def test_it_can_only_read(self):
        src = Path(flash.__file__).read_text()
        for word_ in ("eth_sendRawTransaction", "eth_sendTransaction", "eth_sign", "private_key", "privateKey"):
            self.assertNotIn(word_, src)


if __name__ == "__main__":
    unittest.main()
