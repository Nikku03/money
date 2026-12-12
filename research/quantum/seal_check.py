"""Checks of the sealed box (experiment 18), before any delivery is read.
1. Sealed: every request other than run / judge is refused; the handle outside holds no numbers of the state.
2. It behaves like qubits from outside: outcomes come with the right frequencies; measuring twice gives the same
   answer (the first look fixes it); linked units always agree; two states that look identical when measured
   (same lights, opposite hidden sign) give opposite answers after one mixing step.
3. The read-out arithmetic is right: with an OPEN twin that returns the exact expected counts instead of random
   ones, the delivered signs and amplitudes equal the truth, and the energy equals the exact energy."""
import numpy as np
from seal_lib import Box, open_state, deliver, signed, search_steps, energy, water_rule, _water_state, _do
class OpenTwin:
    """Not sealed: returns the exact expected counts (shots times the chance). Only to check the arithmetic."""
    def __init__(s, units, loaded=None): s.units = units; s.loaded = loaded or {}
    def run(s, recipe, shots, read=None):
        n = s.units; steps = list(recipe); psi = np.zeros(1 << n, dtype=complex); psi[0] = 1
        if steps and steps[0][0] == 'load': v = s.loaded[steps.pop(0)[1]]; psi[:] = 0; psi[:len(v)] = v
        for st in steps: _do(psi, n, st)
        read = list(range(n)) if read is None else read; idx = np.arange(1 << n); key = sum(((idx >> u) & 1) << j for j, u in enumerate(read)); p = np.bincount(key, weights=np.abs(psi) ** 2, minlength=1 << len(read))
        return {int(k): float(p[k] * shots) for k in np.nonzero(p > 1e-18)[0]}
def random_steps(m, gates, rng):
    st = [('ry', q, float(rng.uniform(0, 2 * np.pi))) for q in range(m)]
    for _ in range(gates):
        a, b = (int(x) for x in rng.choice(m, 2, replace=False)); st.append([('ry', a, float(rng.uniform(0, 2 * np.pi))), ('cx', a, b), ('cz', a, b), ('h', a)][int(rng.integers(4))])
    return st
if __name__ == '__main__':
    ok = True; rng = np.random.default_rng(0)
    def say(name, good, text):
        global ok; ok &= bool(good); print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)
    box = Box(8); box.run([('secret', 0, 8)], 10)
    refused = [str(box.ask(*q)) for q in (('state',), ('copy',), ('amplitude', 3), ('secret', 0, 8), ('seed',), ('rng',))]
    say('sealed', all(r.startswith('refused') for r in refused), f"requests for the state, a copy, an amplitude, the secret, the random seed: {sorted(set(refused))}; the handle outside holds {sorted(vars(box))}")
    st = random_steps(8, 40, rng); N = 1000000; c = box.run(st, N); p = np.abs(open_state(st, 8)) ** 2; use = p * N >= 5; obs = np.array([c.get(x, 0) for x in range(256)]); chi = float((((obs - p * N) ** 2 / (p * N))[use]).sum() / (use.sum() - 1))
    say('frequencies', 0.75 < chi < 1.3, f"a public random recipe on 8 units, {N:,} measurements: spread of the counts around amplitude squared = {chi:.2f} of what chance alone gives (1 is right)")
    c = box.run([('h', 0), ('measure', 0), ('measure', 0)], 2000, read=[0]); same = all(k[0][0] == k[0][1] == k[1] for k in c); ones = sum(v for k, v in c.items() if k[1] == 1)
    say('collapse', same and 800 < ones < 1200, f"one unit mixed, then measured three times in a row, 2,000 tries: the three answers agreed every time: {same}; answer 1 in {ones}")
    c = box.run([('h', 0), ('cx', 0, 1), ('cx', 0, 2)], 10000, read=[0, 1, 2]); say('linked', set(c) == {0, 7} and 4700 < c[0] < 5300, f"three linked units, 10,000 measurements: outcomes {dict(sorted(c.items()))} (only all-0 and all-1)")
    a = box.run([('h', 0)], 10000, read=[0]); b = box.run([('x', 0), ('h', 0)], 10000, read=[0]); a2 = box.run([('h', 0), ('h', 0)], 10000, read=[0]); b2 = box.run([('x', 0), ('h', 0), ('h', 0)], 10000, read=[0])
    say('hidden sign', abs(a.get(1, 0) - 5000) < 250 and abs(b.get(1, 0) - 5000) < 250 and a2 == {0: 10000} and b2 == {1: 10000}, f"plus-plus and plus-minus measured directly: answer 1 in {a.get(1, 0)} and {b.get(1, 0)} of 10,000 (they look the same); after one mixing step: {a2} and {b2}")
    box.close()
    st = random_steps(4, 14, rng); truth = open_state(st, 4).real; tw = OpenTwin(5); got = deliver(tw, st, 4, 1.0); sg = np.sign(truth[max(got, key=lambda x: abs(got[x]))]); e1 = max(abs(got[x] - sg * truth[x]) for x in got)
    gs = search_steps(4, 11, 2, stop_after_flip=True); tg = open_state(gs, 4).real; e2 = max(abs(signed(tw, gs, x, 4, 1.0) - tg[x]) for x in range(16))
    say('read-out arithmetic', e1 < 1e-9 and e2 < 1e-9 and len(got) == 16, f"with exact expected counts: interference read-out of all 16 arrangements off by {e1:.0e}; helper read-out of the search state off by {e2:.0e} (marked one {tg[11]:+.3f}, others {tg[0]:+.3f})")
    S, c, (h, eri, ec, nel) = water_rule(); v = _water_state(); from pyscf import fci
    ex = fci.direct_spin1.FCI().kernel(h, eri, len(h), nel, ecore=ec)[0]; ee = energy(OpenTwin(14, {'water': v}), S, c, 1.0, None)
    say('energy arithmetic', abs(ee - ex) < 1e-7, f"small water, {len(c)} strings on 14 units: energy from exact expected counts {ee:.9f}, exact {ex:.9f}, difference {ee - ex:+.1e}")
    print('PASS' if ok else 'SOME FAIL')
