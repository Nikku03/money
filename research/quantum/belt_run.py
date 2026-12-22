"""Experiment 46: the assembly line (2026-12-22). The person, after the quick check `split_check.py` showed
that five light part-machines run apart do not put back together: "but what if we try the factory building
line up anology, one part does something, passes on to other, add something more, then passes, then adds
until the final product? try this"

What is tested. A line of stations. Each station does its share of the machine's links on the product it
was handed and passes the product on. With a belt that carries anything, that is the whole machine again
(the quick check's last row). So the question is the belt: if every station must fit the product into a BOX
of fixed size before passing it on (small tables of side D at most; what does not fit is thrown away, the
smallest weights first), how much of the true answer reaches the end, and does a METER (the shares kept at
every fitting, multiplied) say so honestly?

Part A, the person's line as said: 16 units held as the full list (65,536 numbers) so the truth is known. A
layer is a wild turn (ry) on every unit and a link (cz) between 8 random pairs; every link is dealt to one of
5 stations in turn, as in the quick check. The belt fits the product into the box after every station ('five
stations') or once a layer ('one station'). 5 machines each at 3, 6 and 12 layers; boxes of 4, 16, 64, 128
and 256 (256 holds anything 16 units can make).

Part B, 100 units: the grid machine of experiment 45 (a wild turn on every unit, a link to every neighbour),
100 units as a line (1 x 100), 2 wide (2 x 50) and 4 wide (4 x 25), one station a layer, the box 16 and 64,
read by its meter alone: no truth exists there. The meter is checked first where truth exists: the same
machine with 16 units (1 x 16, 2 x 8, 4 x 4) against the full list.

Known science, nothing new: this is how a line of small tables is always run (apply a step, cut the tables
back, go on: Vidal 2003-2004), and the thread's own `qc_lib.py` already lost wild circuits this way (16
units, 12 layers: 9.7% to 92.2% held for tables 4 to 32). That the product of the shares kept is a fair
estimate of the share of the true answer is a published result (Zhou, Stoudenmire and Waintal, Phys. Rev. X
2020, 'What limits the simulation of quantum computers?': named from memory, not looked up for this run).
Everything is a noiseless simulation. Nothing ran on a real quantum computer.

Readings, fixed before the run (seed 46; a practice pass on seed 900 came first, see below):
  L1  A belt that carries anything is the machine: with the box at 256 the share of the true answer is 1
      within 1e-9 for all 15 machines, five stations and one.
  L2  A small box loses the answer as the work grows: with the box at 16 the mean share of the true answer
      (five stations) is over 0.7 at 3 layers, between 0.1 and 0.6 at 6 and under 0.15 at 12.
  L3  The meter is honest on this machine: at the boxes of 16 and 64 it is within 0.08 of the true share for
      every one of the 30 machines-and-boxes (five stations; 3, 6 and 12 layers).
  L4  More stations do not help: at the boxes of 16 and 64 the mean share with five stations is not above
      the mean share with one station a layer by more than 0.02, at 3, 6 and 12 layers.
  L5  At 12 layers the boxes of 128 and under keep a mean share under 0.9; the box of 256 keeps 0.99 or more.
  L6  The meter is honest on the grid machine too: on 1 x 16, 2 x 8 and 4 x 4 (3 machines each, boxes 4 and
      16, at 8, 4 and 3 layers) it is within 0.08 of the true share for all 18.
  L7  At 100 units a box of 64 keeps the meter at 0.99 or more through 18 layers on the line, 5 layers 2 wide
      and 2 layers 4 wide.
  L8  At 100 units a box of 64 has lost half (meter under 0.5) by 13 layers 2 wide and by 6 layers 4 wide; on
      the line the meter is still over 0.3 after 40 layers.
  L9  A smaller box loses it sooner: the box of 16 falls under 0.5 by 24 layers on the line, 9 layers 2 wide
      and 4 layers 4 wide, and on every shape at an earlier layer than the box of 64 (or the box of 64 never
      does within the layers run: 40, 16 and 8).

Known before the readings were fixed (practice, seed 900; `out/belt_practice.out` is the first pass as it
ran, with my first-guess marks; `out/belt_practice2.out` is a second look at 100 units with more layers):
  - L1, L3, L5 and L6 held on first-guess marks. L3 and L6 were 'within 0.05' and held with little room (worst
    0.035 and 0.045), so the mark was widened to 0.08: a loosening, said here. L5 was 'under 0.99' and was
    tightened to 'under 0.9' (the box of 128 kept 0.68).
  - L2's first guess (over 0.5 at 3 layers, under 0.05 at 12) FAILED by a hair (0.8665 and 0.0539); it became
    the three bands above (the pass: 0.8665, 0.3059, 0.0539).
  - L4's first guess (five stations and one within 0.05 of each other) FAILED: the gap was up to 0.068, always
    in favour of ONE station (more fittings lose more). It became the one-sided reading above.
  - L7's first guess (a box of 64 carries the product whole for 6, 3 and 1 layers and no more, the 2^layers
    rule) FAILED on the line: the meter stayed above 1 - 1e-6 for 11 layers. With wild turns the weights fall
    off fast, so far less is lost than the rule's worst case. L8's first guess (meter under 0.01 by 12, 6 and
    3 layers) FAILED on every shape: it was nowhere near lost. I had guessed the box far too weak. The second
    look gave the layers the marks above were set from (box 64 under 0.99 at layer 22, 7, 3; under 0.5 at
    never-in-40, 11, 5; box 16 under 0.5 at 20, 7, 3).
  - Not run: random pairs at 100 units (the tables here are a line of columns; a link between far units is
    not built), boxes over 64 at 100 units (minutes a layer 4 wide), and any check of the meter at 100 units
    (no truth exists there; it is checked at 16).
"""
import sys, time, numpy as np
from disk_run import list_step
from ask_run import grid_nbr, edges_of
from grid_run import Cols, cut

N16 = 16


def squeeze(s, n, D):
    """Fit the product into the box: tables of side D at most, cut left to right, the smallest weights dropped.
    Returns the fitted product (as a list again, length 1) and the share kept."""
    tot = float(s @ s); M = s.reshape(1, -1); T = []; l = 1
    for q in range(n - 1):
        M = M.reshape(l * 2, -1); u, sv, vh = np.linalg.svd(M, full_matrices=False); m = min(D, int((sv > 1e-14 * sv[0]).sum()))
        T.append(u[:, :m].reshape(l, 2, m)); M = sv[:m, None] * vh[:m]; l = m
    keep = float((M ** 2).sum() / tot); v = T[0].reshape(2, -1)
    for t in T[1:]: v = (v @ t.reshape(t.shape[0], -1)).reshape(-1, t.shape[2])
    v = (v @ M.reshape(l, 2)).reshape(-1); return v / np.linalg.norm(v), keep


def turns(s, n, th):
    s = s.reshape((2,) * n)
    for i in range(n): c, w = np.cos(th[i] / 2), np.sin(th[i] / 2); a = np.moveaxis(s, i, 0); a0 = a[0].copy(); a[0] = c * a0 - w * a[1]; a[1] *= c; a[1] += w * a0
    return s.reshape(-1)


def links(s, n, pairs):
    s = s.reshape((2,) * n)
    for i, j in pairs: sl = [slice(None)] * n; sl[i] = 1; sl[j] = 1; s[tuple(sl)] *= -1
    return s.reshape(-1)


def machine(rng, n, layers):
    """Wild turns and 8 random pairs a layer; every link dealt to one of 5 stations in turn."""
    th = rng.uniform(-np.pi, np.pi, (layers, n)); L = []; c = 0
    for _ in range(layers):
        p = rng.permutation(n); row = []
        for j in range(0, n, 2): row.append((int(p[j]), int(p[j + 1]), c % 5)); c += 1
        L.append(row)
    return th, L


def whole(th, L, n):
    s = np.zeros(1 << n); s[0] = 1.0
    for k in range(len(th)): s = links(turns(s, n, th[k]), n, [(a, b) for a, b, _ in L[k]])
    return s


def belt(th, L, n, D, five):
    """The line: every station does its links on the product it was handed, fits it into the box, passes it on."""
    s = np.zeros(1 << n); s[0] = 1.0; meter = 1.0
    for k in range(len(th)):
        s = turns(s, n, th[k])
        if five:
            for g in range(5): s, keep = squeeze(links(s, n, [(a, b) for a, b, st in L[k] if st == g]), n, D); meter *= keep
        else: s, keep = squeeze(links(s, n, [(a, b) for a, b, _ in L[k]]), n, D); meter *= keep
    return s, meter


def need99(s, n):
    p = np.linalg.svd(s.reshape(1 << (n // 2), -1), compute_uv=False) ** 2; p /= p.sum(); return int(np.searchsorted(np.cumsum(p), 0.99) + 1)


class Belt(Cols):
    """Experiment 45's grid machine with a meter: the shares kept at every cut, multiplied."""
    def __init__(s, r, c, cap): super().__init__(r, c, cap, 1e-12); s.meter = 1.0
    def step(s, th):
        D = s.D
        for x in range(s.cols):
            M = np.ones((1, 1))
            for y in range(s.r): c_, w = np.cos(th[x * s.r + y] / 2), np.sin(th[x * s.r + y] / 2); M = np.kron(M, np.array([[c_, -w], [w, c_]]))
            s.A[x] = np.einsum('xy,lyr->lxr', s.V[:, None] * M, s.A[x])
        for x in range(s.cols - 1):
            a, b = s.A[x], s.A[x + 1]; l, rr = a.shape[0], b.shape[2]; t = np.einsum('lxm,myr->lxyr', a, b) * s.H[None, :, :, None]
            u, sv, vh, lost, forced, keep = cut(t.reshape(l * D, D * rr), s.eps, s.cap); s.meter *= keep; sv = sv / np.sqrt(keep); m = sv.size
            s.A[x] = u.reshape(l, D, m); s.A[x + 1] = (sv[:, None] * vh).reshape(m, D, rr)
        for x in range(s.cols - 1, 0, -1):
            a = s.A[x]; l, _, rr = a.shape; q, R = np.linalg.qr(a.reshape(l, D * rr).T); k = q.shape[1]; s.A[x] = q.T.reshape(k, D, rr); s.A[x - 1] = np.einsum('lxm,mk->lxk', s.A[x - 1], R.T)
    def dense(s):
        v = s.A[0].reshape(s.D, -1)
        for a in s.A[1:]: v = (v @ a.reshape(a.shape[0], -1)).reshape(-1, a.shape[2])
        return v.reshape(-1)


def share(a, b): return float((a @ b) ** 2 / ((a @ a) * (b @ b)))


def main(practice=False):
    t00 = time.time(); seed = 900 if practice else 46; ok = {}
    print("THE ASSEMBLY LINE (experiment 46)" + ("   [practice]" if practice else "") + "\n")

    # ---- PART A
    print("PART A. 16 units, random pairs, 5 stations. Share of the true answer that reaches the end (mean of 5 machines).")
    BOX = (4, 16, 64, 128, 256); LAY = (3, 6, 12); S5 = {}; S1 = {}; M5 = {}; raw = {}; worst1 = 0.0
    for K in LAY:
        rng = np.random.default_rng(seed * 100 + K); ms = [machine(rng, N16, K) for _ in range(5)]; tr = [whole(th, L, N16) for th, L in ms]
        nd = [need99(t, N16) for t in tr]; print(f"\n  {K} layers ({8 * K} links). The whole machine needs {min(nd)} to {max(nd)} of 256 numbers at the middle for 99%.")
        print("    box   five stations: share   meter      one station: share   meter")
        for D in BOX:
            a5 = [belt(th, L, N16, D, True) for th, L in ms]; a1 = [belt(th, L, N16, D, False) for th, L in ms]
            s5 = [share(a[0], t) for a, t in zip(a5, tr)]; s1 = [share(a[0], t) for a, t in zip(a1, tr)]
            S5[K, D], S1[K, D] = float(np.mean(s5)), float(np.mean(s1)); M5[K, D] = float(np.mean([a[1] for a in a5])); raw[K, D] = [(x, a[1]) for x, a in zip(s5, a5)]
            if D == 256: worst1 = max(worst1, max(abs(1 - x) for x in s5 + s1))
            print(f"    {D:>3}   {S5[K, D]:>20.6f}   {M5[K, D]:.6f}   {S1[K, D]:>18.6f}   {np.mean([a[1] for a in a1]):.6f}")
    ok['L1'] = worst1 < 1e-9; print(f"\n  L1 (box 256 is the machine, within 1e-9): worst miss {worst1:.1e}  {'holds' if ok['L1'] else 'FAILS'}")
    ok['L2'] = S5[3, 16] > 0.7 and 0.1 < S5[6, 16] < 0.6 and S5[12, 16] < 0.15
    print(f"  L2 (box 16: share over 0.7 at 3 layers, 0.1 to 0.6 at 6, under 0.15 at 12): {S5[3, 16]:.4f}, {S5[6, 16]:.4f}, {S5[12, 16]:.4f}  {'holds' if ok['L2'] else 'FAILS'}")
    pairs = [p for K in LAY for D in (16, 64) for p in raw[K, D]]; off = max(abs(m - x) for x, m in pairs); ok['L3'] = off <= 0.08
    print(f"  L3 (the meter within 0.08 of the truth, boxes 16 and 64, all {len(pairs)}): worst {off:.4f}  {'holds' if ok['L3'] else 'FAILS'}")
    gain = max(S5[K, D] - S1[K, D] for K in LAY for D in (16, 64)); gap = max(S1[K, D] - S5[K, D] for K in LAY for D in (16, 64)); ok['L4'] = gain <= 0.02
    print(f"  L4 (five stations not above one by more than 0.02, boxes 16 and 64): largest gain of five {gain:+.4f}; largest gain of one {gap:+.4f}  {'holds' if ok['L4'] else 'FAILS'}")
    ok['L5'] = all(S5[12, D] < 0.9 for D in (4, 16, 64, 128)) and S5[12, 256] >= 0.99
    print(f"  L5 (12 layers: boxes to 128 keep under 0.9, 256 keeps 0.99): {', '.join(f'{S5[12, D]:.4f}' for D in BOX)}  {'holds' if ok['L5'] else 'FAILS'}")

    # ---- PART B, the meter where truth exists
    print("\nPART B. The grid machine (links between neighbours), one station a layer.")
    print("\n  16 units, the meter against the truth (3 machines each):\n    shape   layers  box   share of the truth        the meter")
    fair = True; worst6 = 0.0
    for (r, c, K) in ((1, 16, 8), (2, 8, 4), (4, 4, 3)):
        E = edges_of(r * c, grid_nbr(r, c))
        for D in (4, 16):
            sh, me = [], []
            for j in range(3):
                rng = np.random.default_rng(seed * 1000 + r * 10 + j); th = rng.uniform(-np.pi, np.pi, (K, r * c)); psi = np.zeros(1 << (r * c)); psi[0] = 1.0; m = Belt(r, c, D)
                for k in range(K): psi = list_step(psi, r * c, th[k], E); m.step(th[k])
                x, y = share(m.dense(), psi), m.meter; sh.append(x); me.append(y)
                fair &= abs(x - y) <= 0.08; worst6 = max(worst6, abs(x - y))
            print(f"    {r} x {c:<3}  {K:>4}  {D:>4}   {' '.join(f'{v:.4f}' for v in sh)}    {' '.join(f'{v:.4f}' for v in me)}")
    ok['L6'] = bool(fair); print(f"  L6 (meter within 0.08 of the truth, all 18): worst {worst6:.4f}  {'holds' if ok['L6'] else 'FAILS'}")

    # ---- PART B, 100 units
    print("\n  100 units, by the meter alone (one machine each):")
    first = {}; last = {}; end = {}
    for (r, c, KMAX) in ((1, 100, 40), (2, 50, 16), (4, 25, 8)):
        rng = np.random.default_rng(seed * 10 + r); th = rng.uniform(-np.pi, np.pi, (KMAX, r * c))
        for D in (16, 64):
            m = Belt(r, c, D); line = []; t0 = time.time()
            for k in range(KMAX): m.step(th[k]); line.append(m.meter)
            under = lambda lim: next((k + 1 for k, v in enumerate(line) if v < lim), None)
            first[r, D] = (under(0.99), under(0.5), under(0.01)); last[r, D] = (under(0.99) or KMAX + 1) - 1; end[r, D] = line[-1]
            print(f"    {r} x {c:<3} box {D:>2}: {m.numbers():>9,} numbers; meter under 0.99 at layer {under(0.99)}, under 0.5 at {under(0.5)}, under 0.01 at {under(0.01)}; after {KMAX} layers {line[-1]:.1e}   ({time.time() - t0:.0f} s)")
            print("        " + " ".join(f'{v:.3f}' if v >= 1e-3 else f'{v:.0e}' for v in line))
    ok['L7'] = last[1, 64] >= 18 and last[2, 64] >= 5 and last[4, 64] >= 2
    print(f"  L7 (box 64 keeps 0.99 through 18, 5, 2 layers): through {last[1, 64]}, {last[2, 64]}, {last[4, 64]}  {'holds' if ok['L7'] else 'FAILS'}")
    h = lambda r, D: first[r, D][1]
    ok['L8'] = (h(2, 64) or 99) <= 13 and (h(4, 64) or 99) <= 6 and end[1, 64] > 0.3
    print(f"  L8 (box 64 under 0.5 by 13 layers 2 wide, by 6 layers 4 wide; the line over 0.3 after 40): {h(2, 64)}, {h(4, 64)}, {end[1, 64]:.3f}  {'holds' if ok['L8'] else 'FAILS'}")
    ok['L9'] = (h(1, 16) or 99) <= 24 and (h(2, 16) or 99) <= 9 and (h(4, 16) or 99) <= 4 and all((h(r, 16) or 99) < (h(r, 64) or 999) for r in (1, 2, 4))
    print(f"  L9 (box 16 under 0.5 by 24, 9, 4 layers, each sooner than box 64): {h(1, 16)}, {h(2, 16)}, {h(4, 16)} against {h(1, 64)}, {h(2, 64)}, {h(4, 64)}  {'holds' if ok['L9'] else 'FAILS'}")
    print(f"\n  The list for 100 units would hold 2^100 = {2.0 ** 100:.1e} numbers.")
    print("\n" + "  ".join(f"{k} {'holds' if v else 'FAILS'}" for k, v in ok.items()) + f"\n{time.time() - t00:.0f} s")


if __name__ == "__main__": main(practice="practice" in sys.argv)
