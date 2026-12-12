"""The path machine (experiment 20): no list of numbers stored, nothing read on the way, only the final answer.

The person (2026-12-12): "what if we dont read and dont store the numbers but extend it to last step where we get
only the final answer?"

That can be done, and it is a known method: Feynman's sum over paths. A list of steps is followed one PATH at a
time. A path is one definite arrangement after every step: a mixing step is where it forks (the unit comes out 0
or 1), every other step moves it along or flips its sign. The amplitude of a final arrangement is the sum of the
signed weights of all the paths that end there. Nothing about the state is ever held: a path is one whole number
(the arrangement) and one weight. The machine works on a million paths at a time, whatever the number of units.
   A mixing step whose unit is not changed again has its outcome fixed by the final arrangement asked for, so it
   does not fork (`forced`).
What it answers is the amplitude (sign and size) of ONE final arrangement that is named; it does not say which
arrangement to ask about.

Readings, fixed before the run:
  P1  same answers as the stored list: on random lists of steps (10 to 14 units, links, small turns) and on the
      search at 2, 3 and 4 units, the amplitudes agree to 1e-10.
  P2  it needs no list: a 60-unit run (20 forking steps with small turns among 300 linking steps, then a small
      turn on every unit, so the finished state has every one of its 2^60 arrangements lit) gives the amplitude
      of named arrangements, equal to a second, different way of working it out, in a working memory that does
      not depend on the number of units.
      (First run of this file: the closing step was a mixing step on every unit and the one arrangement named at
      random had amplitude exactly zero in both ways, which checks nothing. Changed to small turns, where no
      amplitude is zero, and to three named arrangements, before P2 was read.)
  P3  the price moves from room to time: the paths double with every forking step. The search with its full
      number of rounds: run at 2, 3 and 4 units, counted for 5 and 10.
  P4  a sample of the paths is no way out: the answer is the small difference between the plus paths and the
      minus paths, so a random 10 million of the 5-unit search's paths give noise larger than the answer.
Run:  python path_run.py > out/path_run.out
"""
import time, tracemalloc, numpy as np
from seal_lib import open_state, search_steps
S2 = 2 ** -0.5; CH = 1 << 20

def forced(steps, n):
    """For each step: True for a mixing step after which nothing changes its unit again."""
    free = [True] * n; out = [False] * len(steps)
    for i in range(len(steps) - 1, -1, -1):
        st = steps[i]
        if st[0] in ('h', 'ry'): out[i] = free[st[1]]; free[st[1]] = False
        elif st[0] == 'x': free[st[1]] = False
        elif st[0] == 'cx': free[st[2]] = False
    return out
def forks(steps, n): f = forced(steps, n); return [i for i, st in enumerate(steps) if st[0] in ('h', 'ry') and not f[i]]
def paths(steps, n, y, sample=None, rng=None):
    """The amplitude of final arrangement y after the steps, from all-zero, as a sum over paths.
    Returns (amplitude, paths followed, paths that count plus, paths that count minus).
    With `sample`: that many paths picked at random instead of all (the estimate is scaled up)."""
    br = forks(steps, n); slot = {i: j for j, i in enumerate(br)}; total = 1 << len(br); amp = 0.0; P = M = 0; done = 0
    for c in (range(0, total, CH) if sample is None else range(sample // CH)):
        p = np.arange(c, min(c + CH, total), dtype=np.int64) if sample is None else rng.integers(0, total, size=CH, dtype=np.int64)
        x = np.zeros(len(p), dtype=np.int64); w = np.ones(len(p)); done += len(p)
        for i, st in enumerate(steps):
            op = st[0]
            if op in ('h', 'ry'):
                q = st[1]; old = (x >> q) & 1; new = ((p >> slot[i]) & 1) if i in slot else np.int64((y >> q) & 1)
                if op == 'h': w *= S2 * (1 - 2 * (old & new))
                else: w *= np.where(old == new, np.cos(st[2] / 2), np.where(new == 1, 1.0, -1.0) * np.sin(st[2] / 2))
                x ^= (old ^ new) << q
            elif op == 'x': x ^= 1 << st[1]
            elif op == 'z': w *= 1 - 2 * ((x >> st[1]) & 1)
            elif op == 'cx': x ^= ((x >> st[1]) & 1) << st[2]
            elif op == 'cz': w *= 1 - 2 * ((x >> st[1]) & (x >> st[2]) & 1)
            elif op == 'phase':
                mask = sum(1 << u for u in st[2]); pat = sum(((st[1] >> j) & 1) << u for j, u in enumerate(st[2])); w *= 1 - 2 * ((x & mask) == pat)
            elif op == 'neg': w *= -1
            else: raise ValueError(f"the path machine has no step {op}")
        wh = w[x == y]; amp += float(wh.sum()); P += int((wh > 0).sum()); M += int((wh < 0).sum())
    return (amp if sample is None else amp * total / done), done, P, M

def random_steps(n, nfork, nturn, nlink, rng, close=True):
    """Links and flips at random, `nfork` mixing steps of which `nturn` are small turns dropped in at random places,
    and (close) a small turn on every unit at the end."""
    ops = []
    for _ in range(nlink):
        k = int(rng.integers(4)); a, b = (int(v) for v in rng.choice(n, 2, replace=False))
        ops.append(('cx', a, b) if k == 0 else ('cz', a, b) if k == 1 else ('x', a) if k == 2 else ('z', a))
    for j in range(nfork):
        q = int(rng.integers(n)); ops.insert(int(rng.integers(len(ops) + 1)), ('ry', q, float(rng.uniform(0.3, 1.2))) if j < nturn else ('h', q))
    return ops, ([('ry', q, float(rng.uniform(0.3, 1.2))) for q in range(n)] if close else [])
def lit_list(steps, closing, n, ys):
    """The second way, for the check: keep only the LIT arrangements of the state before the closing steps (a short
    list when the forking steps are few), then work the closing steps out for each named arrangement."""
    k = np.zeros(1, dtype=np.int64); v = np.ones(1)
    for st in steps:
        op = st[0]
        if op in ('h', 'ry'):
            q = st[1]; old = (k >> q) & 1; k0 = k & ~np.int64(1 << q); k1 = k0 | np.int64(1 << q)
            if op == 'h': v0 = v * S2; v1 = v * S2 * (1 - 2 * old)
            else: c, s = np.cos(st[2] / 2), np.sin(st[2] / 2); v0 = v * np.where(old == 0, c, -s); v1 = v * np.where(old == 0, s, c)
            k, inv = np.unique(np.concatenate([k0, k1]), return_inverse=True); v = np.bincount(inv, weights=np.concatenate([v0, v1]), minlength=len(k)); keep = np.abs(v) > 1e-15; k, v = k[keep], v[keep]
        elif op == 'x': k = k ^ (1 << st[1])
        elif op == 'z': v = v * (1 - 2 * ((k >> st[1]) & 1))
        elif op == 'cx': k = k ^ (((k >> st[1]) & 1) << st[2])
        elif op == 'cz': v = v * (1 - 2 * ((k >> st[1]) & (k >> st[2]) & 1))
    out = []
    for y in ys:
        w = v.copy()
        for _, q, t in closing: old = (k >> q) & 1; new = (y >> q) & 1; w *= np.where(old == new, np.cos(t / 2), (1.0 if new else -1.0) * np.sin(t / 2))
        out.append(float(w.sum()))
    return out, k, v

def main():
    print("THE PATH MACHINE (experiment 20): no list of numbers kept; the final answer as a sum over paths\n")
    print("How interference looks here (one unit, two mixing steps; each path weighs a half)")
    for name, pre in (('plus-plus ', []), ('plus-minus', [('x', 0)])):
        for y in (0, 1):
            a, cnt, P, M = paths(pre + [('h', 0), ('h', 0)], 1, y); print(f"    {name} ends at {y}: {P} path(s) plus, {M} minus  ->  amplitude {a:+.4f}")
    print("    same signs add up, opposite signs cancel: nothing was stored and nothing was read on the way\n")

    rng = np.random.default_rng(20); worst = 0.0; n_checked = 0; nonzero = 0
    for n in (10, 12, 14):
        for _ in range(3):
            a, b = random_steps(n, 8, 3, 5 * n, rng); psi = open_state(a + b, n)
            for y in rng.integers(0, 1 << n, size=20): worst = max(worst, abs(paths(a + b, n, int(y))[0] - psi[int(y)].real)); n_checked += 1; nonzero += abs(psi[int(y)]) > 1e-9
    print(f"P1  against the stored list, random steps on 10, 12 and 14 units: {n_checked} amplitudes ({nonzero} of them not zero), largest difference {worst:.1e}")
    rows = []; p1 = worst < 1e-10; rate = None
    for n in (2, 3, 4):
        N = 1 << n; w = N // 3; R = int(np.pi / 4 * np.sqrt(N)); st = search_steps(n, w, R); t = time.time(); a, cnt, P, M = paths(st, n, w); dt = time.time() - t
        ref = open_state(st, n)[w].real; p1 = p1 and abs(a - ref) < 1e-10; rows.append((n, N, R, len(forks(st, n)), cnt, dt, a, ref, P, M)); rate = cnt / dt
    print(f"    the search at 2, 3 and 4 units agrees with the list too (table under P3)\n    P1 {'holds' if p1 else 'FAILS'}\n")

    print("P2  60 units, no list")
    n = 60; a, b = random_steps(n, 20, 4, 300, rng); st = a + b
    refs, k, v = lit_list(a, b, n, []); near = int(k[np.argmax(np.abs(v))]); flip = near
    for q in rng.choice(n, 6, replace=False): flip ^= 1 << int(q)
    names = (('the likeliest arrangement before the closing turns', near), ('the same with six units flipped', flip), ('one picked at random', int(rng.integers(0, 1 << 60))))
    refs = lit_list(a, b, n, [y for _, y in names])[0]; p2 = True; tracemalloc.start(); t = time.time(); got = [paths(st, n, y) for _, y in names]; dt = time.time() - t; peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    print(f"    steps: {len(st)} ({sum(s[0] in ('cx', 'cz') for s in st)} links, {sum(s[0] == 'ry' for s in st)} small turns, {sum(s[0] == 'h' for s in st)} mixing steps); forking steps: {len(forks(st, n))}")
    print(f"    paths followed for each named arrangement: {got[0][1]:,}; {dt / 3:.1f} seconds each; working memory at its highest {peak / 1e6:.0f} MB")
    for (name, y), (amp, cnt, P, M), ref in zip(names, got, refs):
        print(f"    {name + ':':<52} amplitude {amp:+.6e}   second way {ref:+.6e}"); p2 = p2 and abs(amp - ref) < 1e-9 * abs(ref) and abs(ref) > 1e-300
    print(f"    the state before the closing turns has {len(k):,} lit arrangements; after them all 2^60 = {2.0 ** 60:.1e} are lit")
    print(f"    a full list for 60 units: {2.0 ** 60 * 8:.1e} bytes")
    print(f"    P2 {'holds' if p2 else 'FAILS'}\n")

    print("P3  the price: the search with its full number of rounds (the marked arrangement's final amplitude)")
    print(f"    {'units':>5} {'list holds':>11} {'rounds':>7} {'forking steps':>14} {'paths':>16} {'seconds':>12} {'from paths':>11} {'from list':>10} {'plus paths':>12} {'minus paths':>12}")
    for n, N, R, B, cnt, dt, a, ref, P, M in rows: print(f"    {n:>5} {N:>11,} {R:>7} {B:>14} {cnt:>16,} {dt:>12.2f} {a:>+11.6f} {ref:>+10.6f} {P:>12,} {M:>12,}")
    for n in (5, 10):
        N = 1 << n; R = int(np.pi / 4 * np.sqrt(N)); B = 2 * n * R; sec = 2.0 ** B / rate
        print(f"    {n:>5} {N:>11,} {R:>7} {B:>14} {2.0 ** B:>16.1e} {'about ' + (f'{sec / 86400:.0f} days' if n == 5 else f'{sec / 3.15e7:.0e} yr'):>12} {'not run':>11} {open_state(search_steps(n, N // 3, R), n)[N // 3].real:>+10.6f}")
    print("    the list doubles with every UNIT; the paths double with every FORKING STEP, and a search needs many of them\n")

    print("P4  a sample of the paths instead of all of them (the 5-unit search, 10,000,000 random paths of 1.1e12)")
    n = 5; N = 32; w = N // 3; R = 4; st = search_steps(n, w, R); truth = open_state(st, n)[w].real; est = []
    for _ in range(3): est.append(paths(st, n, w, sample=10 * CH, rng=rng)[0])
    print(f"    truth {truth:+.4f};  three samples gave " + ',  '.join(f"{e:+.1f}" for e in est))
    wt = 2.0 ** (-(n * (2 * R + 1)) / 2); print(f"    each path weighs {wt:.1e}; the answer is plus paths minus minus paths = {truth / wt:,.0f} out of {2.0 ** 40:.1e}")
    p4 = np.std(est) > 3 * abs(truth) or max(abs(e - truth) for e in est) > 3 * abs(truth); print(f"    P4 {'holds' if p4 else 'FAILS'}: the sample's noise is larger than the answer\n")
    print("Reading: P1 " + ('holds' if p1 else 'FAILS') + ", P2 " + ('holds' if p2 else 'FAILS') + ", P3 as the table shows, P4 " + ('holds' if p4 else 'FAILS') + ".")
    print("Not storing the numbers is possible. It swaps room for time: nothing to hold, and every path to walk.")

if __name__ == '__main__': main()
