"""Experiment 18: sealed neurons, and sign and amplitude delivered through measurements alone.

DECLARED before any delivery was read (2026-12-12; only seal_check.py had been run, which uses exact expected
counts and an open twin). The box and the read-outs are in seal_lib.py.

A. A big neuron delivers its answer. The state is SECRET: drawn inside the box, known to nobody outside.
   A1  one big neuron (2 units, its 4 sub-neurons): 5 secrets; 100, 10,000 and 1,000,000 measurements per read-out
   A2  three big neurons (6 units, 64 arrangements): 3 secrets; 10,000 and 1,000,000 measurements per read-out
   The read-out is `deliver` (the most frequent arrangement is the reference, every other one is read by letting
   it interfere with the reference). The box judges the delivered answer and returns only: the worst error, the
   root-mean-square error and the number of wrong signs among amplitudes larger than 0.01.
B. Known steps: the search on 8 units, stopped after 6 rounds and the marking flip (the marked arrangement then
   carries a minus sign). Read-out with the helper unit (`signed`): the marked arrangement and 5 others, 10,000
   and 1,000,000 measurements each. Truth from the public steps, worked out in the open.
C. A molecule: the ground state of small water, worked out inside the box and never sent out.
   C1  the 12 most frequent arrangements of 1,000,000 plain measurements, each read against the most frequent one
       with 1,000,000 measurements; judged by the box.
   C2  the energy from measurements alone (`energy`): 10,000, 1,000,000 and 100,000,000 measurements in all,
       3 repeats each; error against the exact energy.
Readings, fixed now:
 D1  'it behaves like qubits from outside': seal_check.py passes (it did).
 D2  'sign and amplitude are delivered': at 1,000,000 measurements per read-out every delivered amplitude is
     within 0.005 of the truth and every sign is right where the amplitude is larger than 0.01, in every case of
     A, B and C1; and the worst error at 1,000,000 is between 1/30 and 1/3 of the worst at 10,000 (the square-root
     law says 1/10).
 D3  'sealing is free' if 10,000 measurements give the energy within 0.0016 in all three repeats. Otherwise the
     number needed is reported: 1,000,000 * (root-mean-square error at 1,000,000 / 0.0016)^2.
What I expect, so it can be wrong: D2 holds; D3 fails, the energy needing tens of millions of measurements, where
the open machine reads the energy off its tables with none."""
import sys, json, time, numpy as np
from seal_lib import Box, open_state, deliver, signed, search_steps, energy, water_rule
if __name__ == '__main__':
    rng = np.random.default_rng(int.from_bytes(__import__('os').urandom(8), 'little')); res = {}; t0 = time.time()
    print("A. a big neuron delivers its answer (secret states; the box only says how far off the delivered answer is)")
    for label, m, secrets, shot_list in (('A1 one big neuron (4 sub-neurons)', 2, 5, (100, 10000, 1000000)), ('A2 three big neurons (64 arrangements)', 6, 3, (10000, 1000000))):
        box = Box(m)
        for shots in shot_list:
            js = [box.judge([('secret', k, m)], deliver(box, [('secret', k, m)], m, shots), 0.01, m) for k in range(secrets)]
            worst = max(j['worst'] for j in js); wrong = sum(j['wrong_signs'] for j in js); counted = sum(j['counted'] for j in js); res[(label[:2], shots)] = (worst, wrong)
            print(f"   {label}, {shots:9,d} measurements per read-out, {secrets} secrets: worst error {worst:.4f}, typical {np.mean([j['rms'] for j in js]):.4f}; wrong signs {wrong} of {counted}", flush=True)
        print(f"      measurements used: {box.shots:,}"); box.close()
    print("B. known steps: the search on 8 units after 6 rounds and the marking flip (helper read-out)")
    m = 8; marked = int(rng.integers(1 << m)); st = search_steps(m, marked, 6, stop_after_flip=True); truth = open_state(st, m).real; others = [int(x) for x in rng.choice([x for x in range(1 << m) if x != marked], 5, replace=False)]; box = Box(m + 1)
    for shots in (10000, 1000000):
        got = {x: signed(box, st, x, m, shots) for x in [marked] + others}; worst = max(abs(got[x] - truth[x]) for x in got); wrong = sum(np.sign(got[x]) != np.sign(truth[x]) for x in got if abs(truth[x]) > 0.01); res[('B', shots)] = (worst, int(wrong))
        print(f"   {shots:9,d} measurements per read-out: marked arrangement delivered {got[marked]:+.4f} (truth {truth[marked]:+.4f}), another {got[others[0]]:+.4f} (truth {truth[others[0]]:+.4f}); worst error of the six {worst:.4f}; wrong signs {wrong}", flush=True)
    box.close()
    print("C. small water: the ground state is worked out inside the box and never leaves it")
    S, c, (h, eri, ec, nel) = water_rule(); from pyscf import fci
    ex = fci.direct_spin1.FCI().kernel(h, eri, len(h), nel, ecore=ec)[0]; box = Box(14); rec = [('load', 'water')]
    for shots in (10000, 1000000):
        ans = deliver(box, rec, 14, shots, most=12); j = box.judge(rec, ans, 0.01, 14); res[('C1', shots)] = (j['worst'], j['wrong_signs'])
        print(f"   C1 {shots:9,d} measurements per read-out: {j['delivered']} arrangements delivered, worst error {j['worst']:.4f}, wrong signs {j['wrong_signs']} of {j['counted']}; largest amplitude not delivered {j['largest_not_delivered']:.3f}", flush=True)
    top = sorted(ans.items(), key=lambda kv: -abs(kv[1]))[:6]; print("      the six largest as delivered: " + ", ".join(f"{v:+.4f}" for _, v in top))
    en = {}
    for shots in (10000, 1000000, 100000000):
        errs = [energy(box, S, c, shots, rng) - ex for _ in range(3)]; en[shots] = errs
        print(f"   C2 energy from {shots:11,d} measurements, three repeats: error " + ", ".join(f"{e:+.5f}" for e in errs), flush=True)
    box.close()
    ok2 = all(res[k][0] < 0.005 and res[k][1] == 0 for k in res if k[1] == 1000000) and all(1 / 30 < res[(a, 1000000)][0] / res[(a, 10000)][0] < 1 / 3 for a in ('A1', 'A2', 'B', 'C1'))
    print("readings")
    print("   D2 sign and amplitude delivered: " + ('holds' if ok2 else 'fails') + "   (worst error at 10,000 -> 1,000,000 measurements: " + ", ".join(f"{a} {res[(a, 10000)][0]:.4f} -> {res[(a, 1000000)][0]:.4f}" for a in ('A1', 'A2', 'B', 'C1')) + ")")
    free = all(abs(e) < 0.0016 for e in en[10000]); rms = float(np.sqrt(np.mean(np.square(en[1000000])))); need = 1e6 * (rms / 0.0016) ** 2
    print(f"   D3 sealing is free: {'holds' if free else 'fails'}; measurements needed for the energy to 0.0016, from the error at 1,000,000 ({rms:.5f}): about {need:,.0f}")
    print(f"   inside the box the state is still 2^14 = 16,384 numbers for water; sealing hides them, it does not shrink them   ({time.time() - t0:.0f}s)")
    print('RESULT ' + json.dumps(dict(res={f"{a} {b}": v for (a, b), v in res.items()}, energy={str(k): v for k, v in en.items()}, need=need, D2=bool(ok2), D3=bool(free))))
