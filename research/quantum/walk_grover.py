"""Experiment 16, part 3: interference at the end of a quantum algorithm, with walkers instead of stored numbers.

The algorithm is the search of experiments 1-5 (Grover's): n units of 2 states, one marked arrangement among
2^n; every round flips the sign of the marked one and then 'reflects about the average'. On a quantum computer the
last rounds make the wrong answers cancel and the marked one add up. Here the state is signed walkers on lit
arrangements and nothing else:
   a flip step     changes the sign of the walkers on some arrangements
   a mixing step   (Hadamard on one unit) each walker leaves one child on each of the two arrangements that differ
                   in that unit; the child is minus when the unit was 1 and stays 1; then plus and minus walkers
                   on the same arrangement delete each other  (the interference)
   a budget        when there are more walkers than the budget, they are thinned at random, fairly (an
                   arrangement with c walkers keeps c*f on average), and the overall scale is kept track of
With no budget this is exact arithmetic in whole numbers (checked below against the ordinary calculation). The
arrangements are held here in one long array only because n is small; the design's memory is the walkers.

DECLARED before the runs (2026-12-12): n = 8, 10, 12, 14, 16; the usual number of rounds, round(pi/4 * sqrt(2^n));
budgets of 2^n times 1/64, 1/16, 1/4, 1, 4, 16, 64, 256; 20 tries each (fresh random marked arrangement and
random thinning). Measure: the chance that one read-out gives the marked arrangement, c(marked)^2 / sum of c^2,
averaged over the tries (a quantum computer: about 1). Also 'cancelling off': the same with plus and minus walkers
kept side by side (two arrays), read out from their difference.
Reading, fixed now: 'interference survives with few walkers' if the chance is 0.5 or more with a budget of 2^n/16
or less at every n. Otherwise the smallest budget that gives 0.5 is reported for each n, and whether it grows
faster than 2^n. What I expect, so it can be wrong: it does not survive; the budget needed is several times 2^n
and its multiple grows with n, so counting walkers costs more than storing the 2^n numbers."""
import sys, json, numpy as np
def thin(c, budget, rng):
    tot = np.abs(c).sum()
    if tot <= budget: return c
    x = np.abs(c) * (budget / tot); k = np.floor(x); k += rng.random(len(c)) < x - k; return (np.sign(c) * k).astype(np.int64)
def mix(c, q, n):
    v = c.reshape(1 << (n - 1 - q), 2, 1 << q); out = np.empty_like(v); out[:, 0] = v[:, 0] + v[:, 1]; out[:, 1] = v[:, 0] - v[:, 1]; return out.reshape(-1)
def search(n, budget, rng, cancel=True):
    N = 1 << n; m = int(rng.integers(N)); rounds = int(round(np.pi / 4 * np.sqrt(N))); start = int(min(budget, 1 << 40)) if budget else 1
    if cancel:
        c = np.zeros(N, dtype=np.int64); c[0] = start
        def layer(c):
            for q in range(n):
                c = mix(c, q, n)
                if budget: c = thin(c, budget, rng)
                elif np.abs(c).max() > 1 << 50: c = c // 2                 # (exact mode only) keep whole numbers in range; the lost halves are below 1e-15 of the size
            return c
        c = layer(c)
        for _ in range(rounds): c[m] = -c[m]; c = layer(c); c = -c; c[0] = -c[0]; c = layer(c)
        d = c.astype(float)
    else:                                                                   # plus and minus walkers side by side, never netted
        p = np.zeros(N, dtype=np.int64); g = np.zeros(N, dtype=np.int64); p[0] = start
        def layer(p, g):
            for q in range(n):
                vp = p.reshape(1 << (n - 1 - q), 2, 1 << q); vg = g.reshape(1 << (n - 1 - q), 2, 1 << q); np_ = np.empty_like(vp); ng = np.empty_like(vg)
                np_[:, 0] = vp[:, 0] + vp[:, 1]; ng[:, 0] = vg[:, 0] + vg[:, 1]; np_[:, 1] = vp[:, 0] + vg[:, 1]; ng[:, 1] = vg[:, 0] + vp[:, 1]; p, g = np_.reshape(-1), ng.reshape(-1)
                tot = p.sum() + g.sum()
                if tot > budget: both = thin(np.concatenate([p, g]), budget, rng); p, g = both[:N], both[N:]
            return p, g
        p, g = layer(p, g)
        for _ in range(rounds):
            p[m], g[m] = g[m], p[m]; p, g = layer(p, g); p, g = g, p; p[0], g[0] = g[0], p[0]; p, g = layer(p, g)
        d = (p - g).astype(float)
    tot = (d ** 2).sum(); return float(d[m] ** 2 / tot) if tot else 0.0
if __name__ == '__main__':
    rng = np.random.default_rng(0); ok = True
    for n in (4, 6, 8, 10):                                                 # the check: no budget = the ordinary calculation
        N = 1 << n; m = 3; psi = np.full(N, N ** -.5)
        for _ in range(int(round(np.pi / 4 * np.sqrt(N)))): psi[m] = -psi[m]; psi = 2 * psi.mean() - psi
        got = np.mean([search(n, 0, rng) for _ in range(3)]); ok &= abs(got - psi[m] ** 2) < 1e-9; print(f"check n={n}: no budget {got:.10f}, ordinary calculation {psi[m] ** 2:.10f}  {'PASS' if abs(got - psi[m] ** 2) < 1e-9 else 'FAIL'}")
    assert ok
    ns = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else [8, 10, 12, 14, 16]; tries = 20; ratios = [1 / 64, 1 / 16, 1 / 4, 1, 4, 16, 64, 256]
    print("chance that the read-out gives the marked arrangement (20 tries each); budget = walkers allowed, as a multiple of the 2^n arrangements")
    print("   n   arrangements  rounds   " + "  ".join(f"{('1/' + str(int(1 / r))) if r < 1 else str(int(r)):>6s}" for r in ratios) + "     smallest budget for 0.5")
    for n in ns:
        N = 1 << n; row = [float(np.mean([search(n, max(int(N * r), 1), rng) for _ in range(tries)])) for r in ratios]; first = next((r for r, v in zip(ratios, row) if v >= .5), None)
        print(f"  {n:2d}   {N:10,d}   {int(round(np.pi / 4 * np.sqrt(N))):5d}   " + "  ".join(f"{v:6.3f}" for v in row) + f"     {'none tried' if first is None else f'{first:g} x 2^n = {int(N * first):,} walkers'}", flush=True)
        print('RESULT ' + json.dumps(dict(n=n, cancel=True, ratios=ratios, chance=row)), flush=True)
    print("the same with cancelling off (plus and minus walkers side by side)")
    for n in ns[:3]:
        N = 1 << n; row = [float(np.mean([search(n, max(int(N * r), 2), rng, cancel=False) for _ in range(tries)])) for r in ratios]
        print(f"  {n:2d}   {N:10,d}   {int(round(np.pi / 4 * np.sqrt(N))):5d}   " + "  ".join(f"{v:6.3f}" for v in row), flush=True)
        print('RESULT ' + json.dumps(dict(n=n, cancel=False, ratios=ratios, chance=row)), flush=True)
