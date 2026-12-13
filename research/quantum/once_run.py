"""Keep each piece once (experiment 23): the memory bank's ideas tried on the quantum machine.

The person (2026-12-13): "look for memory bank in the repo and see if that can help."

The memory bank (`docs/MEMORY.md`, `brain/memory.py`) is "a library beside the desk". Three ideas are in it:
  1. keep everything OUTSIDE the small working space (on disk, on Drive) and bring back what is needed;
  2. keep each thing ONCE ("a page imported twice adds nothing"; "each passage is embedded once");
  3. keep what MATTERS and a short summary of the rest (results clipped, recall ranks the passages that matter).
On the quantum machine: (1) is the list on a disk: a disk is larger than memory, but every unit still doubles it
(arithmetic in the output; not run). (3) is what the walkers (experiment 16: only the lit arrangements) and the
small tables (cut to a size) already do. (2) had not been tried, and this file tries it:

   the list of 2^n numbers is kept as a tree of halves. The top splits on the last unit: the half where it is 0
   and the half where it is 1; each half splits again, down to single numbers. A half that is a MULTIPLE of a
   half already kept is not kept again: it points to the one kept, with its multiplier. Steps work on the tree.

This is a known method: decision diagrams for quantum states (QMDD; Zulehner and Wille's simulator). Nothing here
is new to science. In the search every unmarked arrangement has the same amplitude, so the list repeats itself
almost everywhere. (The small tables already ran the search at 30 units in experiment 8; this reaches the same
place by another road.) In every search test of this folder the program is TOLD which arrangement is marked, to
play the part of the lock being tried; that tests the machine and is not a search anyone needed.

Readings, fixed before the run:
  D1  it is right: the tree equals the full list on the search (10 and 16 units, every amplitude, steps and the
      short way of writing a round alike) and on random turns and links (8 and 10 units).
  D2  it helps where the list repeats: the search with its full number of rounds at 24, 30, 36 and 40 units with
      a few dozen pieces kept; the chance of the right answer against the known formula.
  D3  it does not help where every number differs: turns and links at random on 6 to 14 units need about as many
      pieces as the list has numbers.
  First run (out/once_run_first.out): D1 and D3 held; D2 held at 24, 30 and 36 units and FAILED at 40 (a 'chance'
  of 21.7). Cause found by following the run: the test for 'the same piece' rounded to 11 decimals (see `sig`).
  Changed to 11 significant digits and everything run again; the readings and their marks were not changed.
Run:  python once_run.py > out/once_run.out
"""
import sys, math, time, numpy as np
from seal_lib import open_state, search_steps
sys.setrecursionlimit(10000)
D = 11; S2 = 2 ** -0.5; H = ((S2, S2), (S2, -S2)); Z = ((1.0, 0.0), (0.0, -1.0)); ZERO = (0.0, 0)

def sig(a):
    """A number to 11 SIGNIFICANT digits, for deciding whether two pieces are the same. (First run: 11 decimals. At
    40 units the multipliers are near 1e-6 and change by less than 1e-11 from one round to the next, so a new piece
    was taken for the one before it and the answer drifted to a 'chance' of 21.7; kept in out/once_run_first.out.)"""
    if a == 0: return 0.0
    m, ex = math.frexp(a); return (round(m, D), ex)
class Tree:
    """Pieces: piece 0 is the single number 1. A piece of level L is two edges (multiplier, piece of level L-1):
    the half where unit L-1 is 0 and the half where it is 1. An edge with multiplier 0 is an empty half."""
    def __init__(s): s.uniq = {}; s.lvl = [0]; s.kids = [None]
    def mk(s, lvl, e0, e1):
        (w0, c0), (w1, c1) = e0, e1
        if w0 == 0 and w1 == 0: return ZERO
        top = w0 if abs(w0) >= abs(w1) * (1 - 1e-9) else w1; a0 = w0 / top; a1 = w1 / top
        if abs(a0) < 1e-13: a0 = 0.0; c0 = 0
        if abs(a1) < 1e-13: a1 = 0.0; c1 = 0
        key = (lvl, sig(a0), c0, sig(a1), c1); nid = s.uniq.get(key)
        if nid is None: nid = len(s.lvl); s.uniq[key] = nid; s.lvl.append(lvl); s.kids.append(((a0, c0), (a1, c1)))   # a piece not seen before
        return (top, nid)
    def add(s, e1, e2, memo):
        (w1, n1), (w2, n2) = e1, e2
        if w1 == 0: return e2
        if w2 == 0: return e1
        if n1 == n2: w = w1 + w2; return ZERO if abs(w) < 1e-13 * max(abs(w1), abs(w2)) else (w, n1)
        t = w2 / w1; key = (n1, n2, sig(t)); r = memo.get(key)
        if r is None:
            (a0, c0), (a1, c1) = s.kids[n1]; (b0, d0), (b1, d1) = s.kids[n2]
            r = s.mk(s.lvl[n1], s.add((a0, c0), (t * b0, d0), memo), s.add((a1, c1), (t * b1, d1), memo)); memo[key] = r
        return (w1 * r[0], r[1])
    def gate(s, e, q, G, memo):
        """A step on unit q (a 2 x 2 table G): found where the tree splits on unit q, done there by adding halves."""
        w, nd = e
        if w == 0: return e
        r = memo.get(nd)
        if r is None:
            (a0, c0), (a1, c1) = s.kids[nd]; L = s.lvl[nd]
            if L == q + 1: m = {}; r = s.mk(L, s.add((G[0][0] * a0, c0), (G[0][1] * a1, c1), m), s.add((G[1][0] * a0, c0), (G[1][1] * a1, c1), m))
            else: r = s.mk(L, s.gate((a0, c0), q, G, memo), s.gate((a1, c1), q, G, memo))
            memo[nd] = r
        return (w * r[0], r[1])
    def link(s, e, a, b, memo):
        """cz: where unit a is 1, unit b gets its sign flip (a above b)."""
        w, nd = e
        if w == 0: return e
        r = memo.get(nd)
        if r is None:
            k0, k1 = s.kids[nd]; L = s.lvl[nd]
            r = s.mk(L, k0, s.gate(k1, b, Z, {})) if L == a + 1 else s.mk(L, s.link(k0, a, b, memo), s.link(k1, a, b, memo)); memo[nd] = r
        return (w * r[0], r[1])
    def flip(s, e, x):
        """Flip the sign of arrangement x."""
        w, nd = e
        if w == 0: return e
        if nd == 0: return (-w, 0)
        k = list(s.kids[nd]); L = s.lvl[nd]; b = (x >> (L - 1)) & 1; k[b] = s.flip(k[b], x); r = s.mk(L, k[0], k[1]); return (w * r[0], r[1])
    def total(s, e, memo):
        w, nd = e
        if w == 0: return 0.0
        if nd == 0: return w
        r = memo.get(nd)
        if r is None: r = s.total(s.kids[nd][0], memo) + s.total(s.kids[nd][1], memo); memo[nd] = r
        return w * r
    def ones(s, n):
        e = (1.0, 0)
        for L in range(1, n + 1): e = s.mk(L, e, e)
        return e
    def start(s, n):
        e = (1.0, 0)
        for L in range(1, n + 1): e = s.mk(L, e, ZERO)
        return e
    def amp(s, e, x):
        w, nd = e
        while nd != 0 and w != 0: a, nd = s.kids[nd][(x >> (s.lvl[nd] - 1)) & 1]; w *= a
        return w
    def pieces(s, e):
        seen = set(); todo = [e[1]] if e[0] != 0 else []
        while todo:
            nd = todo.pop()
            if nd in seen or nd == 0: continue
            seen.add(nd); todo += [c for a, c in s.kids[nd] if a != 0]
        return len(seen)
    def as_list(s, e, n):
        def go(e, L):
            if e[0] == 0: return np.zeros(1 << L)
            if L == 0: return np.array([e[0]])
            k0, k1 = s.kids[e[1]]; return e[0] * np.concatenate([go(k0, L - 1), go(k1, L - 1)])
        return go(e, n)
    def tidy(s, e):
        """Throw away the pieces no longer pointed to (a fresh tree holding only what the state uses)."""
        new = Tree(); memo = {0: (1.0, 0)}
        def cp(nd):
            r = memo.get(nd)
            if r is None:
                (a0, c0), (a1, c1) = s.kids[nd]; f0 = cp(c0) if a0 != 0 else ZERO; f1 = cp(c1) if a1 != 0 else ZERO
                r = new.mk(s.lvl[nd], (a0 * f0[0], f0[1]), (a1 * f1[0], f1[1])); memo[nd] = r
            return r
        r = cp(e[1]); return new, (e[0] * r[0], r[1])
def run_steps(steps, n):
    t = Tree(); e = t.start(n); most = 0
    for st in steps:
        op = st[0]
        if op == 'h': e = t.gate(e, st[1], H, {})
        elif op == 'ry': c, sn = np.cos(st[2] / 2), np.sin(st[2] / 2); e = t.gate(e, st[1], ((c, -sn), (sn, c)), {})
        elif op == 'cz': a, b = max(st[1], st[2]), min(st[1], st[2]); e = t.link(e, a, b, {})
        elif op == 'phase': assert list(st[2]) == list(range(n)); e = t.flip(e, st[1])
        elif op == 'neg': e = (-e[0], e[1])
        else: raise ValueError(op)
        if len(t.lvl) > 200000: t, e = t.tidy(e)
        most = max(most, t.pieces(e))
    return t, e, most
def search(n, w, rounds, watch=1000):
    """The search by the short way of writing a round: flip the marked sign, then flip every amplitude about the average."""
    t = Tree(); one = t.ones(n); e = (2.0 ** (-n / 2), one[1]); most = 0
    for r in range(rounds):
        e = t.flip(e, w); mean = t.total(e, {}) / 2.0 ** n; e = t.add((2 * mean * one[0], one[1]), (-e[0], e[1]), {})
        if len(t.lvl) > 100000: t, e = t.tidy(e); one = t.ones(n)
        if r % watch == 0 or r == rounds - 1: most = max(most, t.pieces(e))
    return t, e, most
def line_steps(n, layers, rng): return [s for l in range(layers) for q in range(l % 2, n - 1, 2) for s in (('ry', q, float(rng.uniform(0.4, 2.7))), ('ry', q + 1, float(rng.uniform(0.4, 2.7))), ('cz', q, q + 1))]

def main():
    print("KEEP EACH PIECE ONCE (experiment 23): the memory bank's ideas on the quantum machine\n")
    print("Idea 1, the list on a disk in place of memory (arithmetic, 8 bytes a number; not run):")
    for gb in (15, 1000, 1000000): print(f"    {gb:>9,} GB holds {int(np.floor(np.log2(gb * 1e9 / 8)))} units")
    print("    a thousand times the space buys ten units; and every step still has to pass over all of it\n")

    print("D1  the check against the full list")
    worst = 0.0
    for n in (10, 16):
        N = 1 << n; w = N // 3; R = int(np.pi / 4 * np.sqrt(N)); t, e, _ = search(n, w, R); a = t.as_list(e, n); ref = np.full(N, N ** -0.5)
        for _ in range(R): ref[w] = -ref[w]; m = ref.mean(); ref *= -1; ref += 2 * m
        d = float(np.abs(a - ref).max()); worst = max(worst, d); line = f"    the search on {n} units, {R} rounds: largest difference {d:.1e}"
        if n == 10: t2, e2, _ = run_steps(search_steps(n, w, R), n); b = t2.as_list(e2, n); d2 = float(min(np.abs(b - ref).max(), np.abs(b + ref).max())); worst = max(worst, d2); line += f";  carried out step by step: {d2:.1e}"
        print(line)
    for n in (8, 10):
        st = line_steps(n, n, np.random.default_rng(23 + n)); t, e, _ = run_steps(st, n); ref = open_state(st, n).real; d = float(np.abs(t.as_list(e, n) - ref).max()); worst = max(worst, d)
        print(f"    turns and links at random on {n} units ({len(st)} steps): largest difference {d:.1e}")
    ok1 = worst < 1e-8; print(f"    D1 {'holds' if ok1 else 'FAILS'}\n")

    print("D2  the search with its full number of rounds (the list machine of experiment 19 took 82 seconds at 24 units)")
    print(f"    {'units':>5} {'the list would hold':>20} {'rounds':>8} {'pieces kept at most':>20} {'seconds':>8} {'chance of the right answer':>27} {'by the formula':>15}")
    ok2 = True
    for n in (24, 30, 36, 40):
        N = 1 << n; w = N // 3; R = int(np.pi / 4 * np.sqrt(N)); t0 = time.time(); t, e, most = search(n, w, R); dt = time.time() - t0
        p = t.amp(e, w) ** 2; f = np.sin((2 * R + 1) * np.arcsin(2.0 ** (-n / 2))) ** 2; ok2 = ok2 and abs(p - f) < 1e-6 and most < 200
        print(f"    {n:>5} {N:>20,} {R:>8,} {most:>20} {dt:>8.1f} {p:>27.9f} {f:>15.9f}", flush=True)
    print(f"    D2 {'holds' if ok2 else 'FAILS'}")
    print("    what is left is the number of rounds, which doubles every two units (a quantum computer needs the same rounds):")
    for n in (50, 60, 100): print(f"      {n:>3} units: {np.pi / 4 * 2.0 ** (n / 2):.1e} rounds")

    print("\nD3  turns and links at random (as many layers as units): no two halves alike")
    print(f"    {'units':>5} {'the list holds':>15} {'pieces kept':>12} {'seconds':>8}")
    rows = []
    for n in (6, 8, 10, 12, 14):
        st = line_steps(n, n, np.random.default_rng(23 + n)); t0 = time.time(); t, e, most = run_steps(st, n); cnt = t.pieces(e); rows.append((n, cnt)); print(f"    {n:>5} {1 << n:>15,} {cnt:>12,} {time.time() - t0:>8.1f}", flush=True)
    ok3 = all(cnt > 0.5 * (1 << n) for n, cnt in rows); print(f"    D3 {'holds' if ok3 else 'FAILS'}: about one piece for every number of the list; nothing is saved\n")
    print("Reading: D1 " + ('holds' if ok1 else 'FAILS') + ", D2 " + ('holds' if ok2 else 'FAILS') + ", D3 " + ('holds' if ok3 else 'FAILS') + ".")
    print("Keeping each piece once helps exactly where the list repeats itself, and not at all where it does not.")

if __name__ == '__main__': main()
