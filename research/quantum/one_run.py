"""Experiment 47: the one machine (2026-12-23). After experiment 46 the person asked "what do you suggest?";
I suggested one machine with a front door, a memory budget, a trust meter, a fallback and links between far
units, and they answered: "Build the machine". The machine is `one_lib.py` (read its docstring first). This
script checks that it does what it says, where that can be checked, and reports how far it goes at 100 and
1,000 units, where it cannot.

A 'layer' below is a wild turn (ry, an angle drawn from -pi to pi) on every unit and then links (cz): between
neighbours on a line or grid, or between random pairs (every unit in one pair). The budget is 3,276,800
numbers (26 megabytes) unless said, which gives a box of 64 at 100 units; the tolerance is 0.1 (an answer is
'trusted' when its guide says it is off by 0.1 at most: for the tables that is a meter of 0.99).

Readings, fixed before the run (seed 47; practice on seed 900 came first, see below):
  O1  The tools agree with the full list on 14 units (6 programs each, turns, sign flips, far links, cnots):
      the tables with a big box (share of the true state within 1e-9 of 1, every unit's chance within 1e-8);
      the cone (within 1e-9); the walk with nothing dropped (within 1e-9); and 20,000 whole readings (every
      unit's frequency within 0.02 of its chance).
  O2  The budget is kept: in every run of this script the most numbers the machine held (list, tables, cone or
      walk) is at or under its budget.
  O3  The meter is honest with far links: 16 units, random pairs, 6 layers, 5 machines, boxes of 8, 32, 64 and
      128: the meter is within 0.08 of the true share of the answer for all 20; no unit's chance is further
      from the truth than the guide sqrt(1 - meter) in any of them; and where the meter is 0.98 or more (at
      least 3 of the 20) no unit's chance is off by more than 0.02.
  O4  Two known algorithms come out right through the front door: the all-tied state on 1,000 units (200
      whole readings, each all 0s or all 1s, both kinds seen) and the hidden string on 100 units (20 readings,
      each equal to the string), both with the meter at 1 within 1e-9.
  O5  100 units, links between neighbours: the meter stays at 0.99 or more through 18 layers on the line, 5
      layers 2 wide and 2 layers 4 wide.
  O6  1,000 units on a line with a box of 64 (a budget of 32,768,000 numbers, 262 megabytes): the meter stays
      at 0.99 or more through 12 layers.
  O7  Where two ways can both answer they agree: 2 x 50 after 4 layers, six questions: the tables' chance
      (meter 0.999 or more) and the exact cone agree within 0.001.
  O8  100 units with random pairs, the heavy case experiment 46 could not run: the tables' meter is under 0.9
      after 1 layer and under 0.2 after 2. The front door then answers by the cone, exactly, for every one of
      6 questions at 1, 2, 3, 4 and 5 layers. At 7 and 8 layers at most 2 of the 12 answers are trusted, and
      the rest are flagged.
  O9  The walk's guide, on 24 units with random pairs where the truth is known (a budget of 30,000 numbers,
      so the cone does not fit; 3 machines of 6 layers, 12 questions each): every walk answer is within its
      guide, half of sqrt(1 - kept), of the truth; and the trusted ones (at least 5) are within 0.05.
  O10 The door picks the list at 21 units and the tables at 22 (2^21 fits the budget, 2^22 does not).

Known before the readings were fixed (practice, seed 900):
  - Scratch runs while building: the tools against the list (as O1); the grids at 100 units (0.99 through 21,
    6 and 2 layers); random pairs at 100 units (meter 0.53 after 1 layer and 0.035 after 2; the cone exact to
    5 layers with 1, 2, 4, 8 and 14-16 units; the walk keeping 0.94 to 1.00 at 6 layers, 0.41 to 0.97 at 7,
    0.36 to 0.94 at 8).
  - A fault found and fixed while building: the first cone let every link of a layer pass the question on, so
    a line's cone grew to the whole line in one layer. A link passes it on only where a turn has been met.
  - Against experiment 46's column engine on the same practice machines this engine loses a little more where
    the grid is wide (4 x 25 at 3 and 4 layers: 0.882 and 0.450 against 0.956 and 0.702): it fits the product
    back into the box after every single link, the column engine once for the four links between two columns.
    Experiment 46's L4 said the same: more fittings lose more.
  - `out/one_practice.out` is this script's FIRST practice pass as it ran, on an earlier form of the machine
    (one trust mark of 0.99 for the meter and for the walk's share kept alike). O3, O6 and O7 held on first
    guesses with room (worst 0.028; 18 layers; a gap of 6e-7). O9's first guess FAILED (it asked for 3 walk
    answers that kept 0.99 or more; there was 1). Looking closer on three practice machines (35 walk answers)
    showed the walk's share kept is a much looser gauge than the tables' meter: one answer that kept 0.990
    missed by 0.024, while tables with a meter of 0.99 missed no chance by more than 0.0033 (20 practice
    runs). So the machine was changed before declaring: every answer now carries `off`, a guide on one scale
    (sqrt(1 - meter) for the tables, half of sqrt(1 - kept) for the walk), and 'trusted' means off at or under
    a tolerance. All 35 practice walk answers were inside their guide; the 8 trusted ones missed by 0.024 at
    most. O3 gained its second and third parts, O8 its last part ('at most 2 of 12' in place of 'none': with
    the new rule one practice answer at 7 layers that kept 0.972 counts as trusted), and O9 was rewritten.
    `out/one_practice2.out` is the final script's pass on the practice seed.

Limits, said before the run: the guides cannot be checked at 100 or 1,000 units; one machine a case there;
wild turns only; a guide is not an error bar, and the walk's is a rule of thumb seen on 35 practice answers; a
question is about one unit's chance (and whole readings from the list or the tables); real amplitudes only.
Nothing new to science; a simulation.
"""
import sys, time, numpy as np
from one_lib import One, list_run, cone
from ask_run import grid_nbr, edges_of

B = 3_276_800


def layered(n, K, links_of, rng, budget=B, tol=0.1):
    m = One(n, budget=budget, tol=tol); marks = []
    for k in range(K):
        for u in range(n): m.turn(u, rng.uniform(-np.pi, np.pi))
        for a, b in links_of(rng): m.link(a, b)
        marks.append(len(m.G))
    return m, marks


def pairs_of(n): return lambda g: [(int(p[j]), int(p[j + 1])) for p in [g.permutation(n)] for j in range(0, n - 1, 2)]
def exact(psi, n, u): p = np.moveaxis((psi ** 2).reshape((2,) * n), u, 0); return float(p[1].sum() / p.sum())
def share(a, b): return float((a @ b) ** 2 / ((a @ a) * (b @ b)))


def mixed(m, n, layers, rng):
    """A program with everything in it: turns, sign flips, far links, a mix and a cnot."""
    for _ in range(layers):
        for u in range(n):
            m.turn(u, rng.uniform(-np.pi, np.pi))
            if rng.random() < 0.3: m.sign(u)
        for a, b in pairs_of(n)(rng): m.link(a, b)
        m.mix(int(rng.integers(n))); a, b = rng.choice(n, 2, replace=False); m.cnot(int(a), int(b))


def main(practice=False):
    t00 = time.time(); seed = 900 if practice else 47; ok = {}; over = []
    def note(m, name):
        if m.peak > m.budget: over.append((name, m.peak, m.budget))
    print("THE ONE MACHINE (experiment 47)" + ("   [practice]" if practice else "") + "\n")

    # ---- O1 the tools
    rng = np.random.default_rng(seed); n = 14; w = [0.0] * 5
    for trial in range(6):
        m = One(n, budget=8 * n * 128 * 128); mixed(m, n, 3 + trial % 3, rng); truth = list_run(n, m.G); m.run(force='tables'); note(m, 'O1 tables')
        d = m.T.dense().reshape((2,) * n).transpose(m.pos).reshape(-1); w[0] = max(w[0], abs(1 - share(d, truth)))
        w[1] = max(w[1], max(abs(m.chance(u)['chance'] - exact(truth, n, u)) for u in range(n)))
        m2 = One(n, budget=4096, tol=-1.0); mixed(m2, n, 2, rng); t2 = list_run(n, m2.G); m2.run(force='tables'); m2.meter = 0.0
        for u in range(n):
            r = m2.chance(u)
            if r['way'] == 'cone': w[2] = max(w[2], abs(r['chance'] - exact(t2, n, u)))
        m3 = One(n, budget=40_000_000, tol=-1.0); mixed(m3, n, 3, rng); t3 = list_run(n, m3.G); m3.run(force='tables'); m3.meter = 0.0; m3.fits_list = lambda k: False
        for u in (1, 7, 12): r = m3.chance(u); assert r['way'] == 'walk' and r['kept'] > 1 - 1e-9; w[3] = max(w[3], abs(r['chance'] - exact(t3, n, u)))
    m = One(10, budget=8 * 10 * 32 * 32, seed=seed); mixed(m, 10, 3, rng); t = list_run(10, m.G); m.run(force='tables'); out, tr = m.read(20000); note(m, 'O1 reads')
    w[4] = float(np.abs(out.mean(0) - np.array([exact(t, 10, u) for u in range(10)])).max())
    ok['O1'] = w[0] < 1e-9 and w[1] < 1e-8 and w[2] < 1e-9 and w[3] < 1e-9 and w[4] < 0.02
    print(f"TOOLS against the full list (14 units): tables' share off by {w[0]:.1e}, chances by {w[1]:.1e}; the cone by {w[2]:.1e}; the walk by {w[3]:.1e}; 20,000 readings by {w[4]:.4f}")
    print(f"  O1: {'holds' if ok['O1'] else 'FAILS'}")

    # ---- O3 the meter with far links
    print("\nTHE METER WITH FAR LINKS (16 units, random pairs, 6 layers, 5 machines):\n    box   share of the true answer             the meter                            the largest miss of a unit's chance")
    worst = 0.0; inside = True; near = []
    for box in (8, 32, 64, 128):
        sh, me, mi = [], [], []
        for j in range(5):
            m, _ = layered(16, 6, pairs_of(16), np.random.default_rng(seed * 100 + j), budget=8 * 16 * box * box); truth = list_run(16, m.G); m.run(force='tables'); note(m, 'O3')
            d = m.T.dense().reshape((2,) * 16).transpose(m.pos).reshape(-1); sh.append(share(d, truth)); me.append(m.meter); worst = max(worst, abs(sh[-1] - me[-1]))
            mi.append(max(abs(m.T.chance(m.pos[u]) - exact(truth, 16, u)) for u in range(16))); inside &= mi[-1] <= np.sqrt(max(0.0, 1 - m.meter)); near += [mi[-1]] if m.meter >= 0.98 else []
        print(f"    {box:>3}   {' '.join(f'{v:.4f}' for v in sh)}   {' '.join(f'{v:.4f}' for v in me)}   {' '.join(f'{v:.4f}' for v in mi)}")
    ok['O3'] = worst <= 0.08 and inside and len(near) >= 3 and max(near) <= 0.02
    print(f"  O3 (meter within 0.08, all 20; every miss inside sqrt(1 - meter); meter 0.98 or more: at least 3, miss within 0.02): worst {worst:.4f}; inside {inside}; {len(near)} with largest miss {max(near, default=float('nan')):.4f}  {'holds' if ok['O3'] else 'FAILS'}")

    # ---- O4 two known algorithms
    t0 = time.time(); g = One(1000, seed=seed); g.mix(0)
    for i in range(999): g.cnot(i, i + 1)
    out, tr = g.read(200); s = out.sum(1); note(g, 'O4 tied'); z, o, other = int((s == 0).sum()), int((s == 1000).sum()), int(((s > 0) & (s < 1000)).sum())
    print(f"\nKNOWN ALGORITHMS.\n  all tied, 1,000 units: {z} readings all 0s, {o} all 1s, {other} other; meter {tr:.10f}; way {g.way}; {g.peak:,} numbers at most; {time.time() - t0:.1f} s")
    t0 = time.time(); n = 100; hid = np.random.default_rng(seed + 1).integers(0, 2, n); b = One(n + 1, seed=seed); b.flip(n); b.mix(n)
    for i in range(n): b.mix(i)
    for i in range(n):
        if hid[i]: b.cnot(i, n)
    for i in range(n): b.mix(i)
    out, tr2 = b.read(20); hit = int((out[:, :n] == hid).all(1).sum()); note(b, 'O4 hidden')
    print(f"  hidden string, 100 units ({int(hid.sum())} links to one far unit): {hit} of 20 readings equal to it; meter {tr2:.10f}; way {b.way}; {b.peak:,} numbers at most; {time.time() - t0:.1f} s")
    ok['O4'] = other == 0 and z > 0 and o > 0 and hit == 20 and tr > 1 - 1e-9 and tr2 > 1 - 1e-9; print(f"  O4: {'holds' if ok['O4'] else 'FAILS'}")

    # ---- O5 100 units, neighbours
    print("\n100 UNITS, LINKS BETWEEN NEIGHBOURS (budget 3,276,800 numbers, box 64): the meter after each layer")
    thru = {}; keepm = {}
    for (r, c, K) in ((1, 100, 30), (2, 50, 12), (4, 25, 6)):
        E = edges_of(r * c, grid_nbr(r, c)); m, marks = layered(r * c, K, lambda g: E, np.random.default_rng(seed * 10 + r)); line = []; t0 = time.time()
        for k in range(K):
            m.run(upto=marks[k]); line.append(m.meter)
            if (r, k) == (2, 3): keepm['m'] = m; keepm['meter'] = m.meter; keepm['tab'] = [m.T.chance(m.pos[u]) for u in (0, 21, 48, 50, 77, 99)]; keepm['G'] = list(m.G[: marks[k]])
        thru[r] = next((k for k, v in enumerate(line) if v < 0.99), K); note(m, f'O5 {r}x{c}')
        print(f"  {r} x {c:<3}: 0.99 or more through {thru[r]} layers; {m.peak:,} numbers at most; {time.time() - t0:.0f} s\n      " + " ".join(f"{v:.3f}" if v >= 1e-3 else f"{v:.0e}" for v in line))
    ok['O5'] = thru[1] >= 18 and thru[2] >= 5 and thru[4] >= 2; print(f"  O5 (through 18, 5, 2 layers): {thru[1]}, {thru[2]}, {thru[4]}  {'holds' if ok['O5'] else 'FAILS'}")

    # ---- O6 1,000 units
    B1000 = 8 * 1000 * 64 * 64; E = edges_of(1000, grid_nbr(1, 1000)); m, marks = layered(1000, 20, lambda g: E, np.random.default_rng(seed * 10 + 9), budget=B1000); line = []; t0 = time.time()
    for k in range(20): m.run(upto=marks[k]); line.append(m.meter)
    t1000 = next((k for k, v in enumerate(line) if v < 0.99), 20); note(m, 'O6'); ok['O6'] = t1000 >= 12
    print(f"\n1,000 UNITS ON A LINE (budget {B1000:,} numbers, box {m.box}): 0.99 or more through {t1000} layers; {m.peak:,} numbers at most; {time.time() - t0:.0f} s\n      " + " ".join(f"{v:.3f}" for v in line))
    print(f"  O6 (through 12 layers): {t1000}  {'holds' if ok['O6'] else 'FAILS'}")

    # ---- O7 two ways agree
    qs = (0, 21, 48, 50, 77, 99); ex = []; sz = []
    for u in qs: S, g = cone(keepm['G'], [u]); psi = list_run(len(S), g); ex.append(exact(psi, len(S), S.index(u))); sz.append(len(S))
    gap = max(abs(a - b) for a, b in zip(ex, keepm['tab'])); ok['O7'] = keepm['meter'] >= 0.999 and gap <= 0.001
    print(f"\nTWO WAYS AGREE (2 x 50 after 4 layers, 6 questions): tables (meter {keepm['meter']:.6f}) against the exact cone ({min(sz)} to {max(sz)} units): largest gap {gap:.1e}")
    print(f"  O7 (meter 0.999 or more, gap within 0.001): {'holds' if ok['O7'] else 'FAILS'}")

    # ---- O8 random pairs at 100 units
    print("\n100 UNITS, RANDOM PAIRS (the heavy case). Six questions after each layer:")
    n = 100; m, marks = layered(n, 8, pairs_of(n), np.random.default_rng(seed + 5)); qs = (3, 20, 41, 58, 77, 96); met = []; ways = {}; trusted = {}
    for k in range(8):
        t0 = time.time()
        if k < 2: m.run(upto=marks[k]); met.append(m.meter)
        else: m.done = marks[k]; m.meter = min(m.meter, 1e-9)       # the tables are long lost by now; no time is spent on them
        rs = [m.chance(u) for u in qs]; ways[k] = [r['way'] for r in rs]; trusted[k] = [r['trusted'] for r in rs]; note(m, 'O8')
        print(f"  {k + 1} layers: tables' meter {('%.3f' % m.meter) if k < 2 else 'lost'}; answers by " + ", ".join(f"{r['way']} {r['chance']:.4f} (off {r['off']:.3f}" + (f", {r['units']} units)" if 'units' in r else ")") for r in rs) + f"   {time.time() - t0:.0f} s")
    ok['O8'] = met[0] < 0.9 and met[1] < 0.2 and all(w == 'cone' and t for k in range(5) for w, t in zip(ways[k], trusted[k])) and sum(trusted[6]) + sum(trusted[7]) <= 2
    print(f"  O8 (meter under 0.9, 0.2; the cone for all at 1-5 layers; at most 2 of 12 trusted at 7, 8): {met[0]:.3f}, {met[1]:.3f}; cone {sum(w == 'cone' for k in range(5) for w in ways[k])} of 30; trusted at 6 layers {sum(trusted[5])} of 6, at 7: {sum(trusted[6])}, at 8: {sum(trusted[7])}  {'holds' if ok['O8'] else 'FAILS'}")

    # ---- O9 the walk's guide where the truth is known
    print("\nTHE WALK'S GUIDE (24 units, random pairs, 6 layers, budget 30,000 numbers so the cone does not fit):\n    machine  share kept and the miss of each walk answer")
    class _T:                                                # the tables are not run here: only the fallback is being read
        def chance(s, p): return 0.5
    allr = []
    for j in range(3):
        m, _ = layered(24, 6, pairs_of(24), np.random.default_rng(seed * 7 + 6 + 10 * j), budget=30_000); truth = list_run(24, m.G); m.way = 'tables'; m.done = len(m.G); m.meter = 0.0; m.pos = np.arange(24); m.T = _T(); row = []
        for u in range(0, 24, 2):
            r = m.chance(u); miss = abs(r['chance'] - exact(truth, 24, u)); note(m, 'O9')
            if r['way'] == 'walk': row.append(f"{r['kept']:.3f} {miss:.4f}"); allr.append((r['kept'], miss, r['off'], r['trusted']))
            else: row.append(f"({r['way']})")
        print(f"    {j + 1:>4}     " + "  ".join(row))
    good = [x[1] for x in allr if x[3]]; outside = sum(1 for x in allr if x[1] > x[2]); rest = [x[1] for x in allr if not x[3]]
    ok['O9'] = outside == 0 and len(good) >= 5 and max(good) <= 0.05
    print(f"    {len(allr)} walk answers; outside their guide: {outside}; trusted: {len(good)}, largest miss {max(good, default=float('nan')):.4f}; not trusted: {len(rest)}, largest miss {max(rest, default=float('nan')):.4f}")
    print(f"  O9 (all inside the guide; trusted ones at least 5 and within 0.05): {'holds' if ok['O9'] else 'FAILS'}")

    # ---- O10 the door, O2 the budget
    a = One(21); a.mix(0); a.cnot(0, 20); a.run(); b = One(22); b.mix(0); b.cnot(0, 21); b.run(); note(a, 'O10'); note(b, 'O10'); ok['O10'] = a.way == 'list' and b.way == 'tables'
    print(f"\nTHE DOOR: 21 units -> {a.way} ({a.peak:,} numbers); 22 units -> {b.way} ({b.peak:,} numbers).  O10: {'holds' if ok['O10'] else 'FAILS'}")
    ok['O2'] = not over; print(f"THE BUDGET: runs over their budget: {len(over)} {over if over else ''}  O2: {'holds' if ok['O2'] else 'FAILS'}")
    print("\n" + "  ".join(f"{k} {'holds' if ok[k] else 'FAILS'}" for k in sorted(ok, key=lambda x: int(x[1:]))) + f"\n{time.time() - t00:.0f} s")


if __name__ == "__main__": main(practice="practice" in sys.argv)
