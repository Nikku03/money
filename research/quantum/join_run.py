"""Two halves joined (experiment 21).

The person (2026-12-12): "what if we make 2 neural networks each containing 24 neurons and then join them? will
that give us the equivalent of 50 neurons?"

Two lists of 2^24 numbers side by side are two SEPARATE 24-unit machines: together they can only say 'the left is
in this state and the right in that one', with no linking between them. What a 48-unit machine has on top is
linking across the middle. This file joins the halves the known way (splitting a state at a cut; in the
literature the Schrodinger-Feynman hybrid, or circuit cutting): every step inside a half works on that half's
list; a link across the join (a controlled sign flip between a left unit a and a right unit b) is a FORK:
    either left unit a is 0 and nothing happens on the right,
    or     left unit a is 1 and right unit b gets its sign flip.
The state of all 48 units is the sum, over all the forks' outcomes ('leaves'), of (left list) x (right list). The
leaves are walked one after another, so only the two lists and one copy of them for every fork are held.
Nothing here is new to science.

Readings, fixed before the run:
  J1  the joined machine is right: at 10 + 10 units, with 0 to 6 links across the join, its whole state equals
      the full list's (2^20 numbers) and so does the amount of linking across the join.
  J2  at 24 + 24 = 48 units it delivers sign and amplitude of named arrangements; with up to 4 links across, the
      chances of all 2^48 arrangements add up to 1 (worked out from the leaves, no list of 2^48 kept).
  J3  the price: the leaves double with every link across the join. Time measured for 0 to 5 links; the linking
      across the join against the 24 units of linking a full 48-unit state can hold; at 24 links the leaves are
      as many as a full list's rows (arithmetic).
The question's answer is read from J3: two halves give the equivalent of 48 units only as far as the links across
the join are paid for.
Run:  python join_run.py > out/join_run.out
"""
import time, tracemalloc, numpy as np
from seal_lib import open_state
S2 = 2 ** -0.5

def k_h(v, q): w = v.reshape(-1, 2, 1 << q); a = w[:, 0, :].copy(); w[:, 0, :] += w[:, 1, :]; np.subtract(a, w[:, 1, :], out=w[:, 1, :]); v *= S2
def k_ry(v, q, t):
    c, s = np.cos(t / 2), np.sin(t / 2); w = v.reshape(-1, 2, 1 << q); a = w[:, 0, :].copy(); w[:, 0, :] *= c; w[:, 0, :] -= s * w[:, 1, :]; w[:, 1, :] *= c; a *= s; w[:, 1, :] += a
def k_cz(v, a, b):
    if a < b: a, b = b, a
    v.reshape(-1, 2, 1 << (a - b - 1), 2, 1 << b)[:, 1, :, 1, :] *= -1
def step(v, st):
    if st[0] == 'h': k_h(v, st[1])
    elif st[0] == 'ry': k_ry(v, st[1], st[2])
    elif st[0] == 'cz': k_cz(v, st[1], st[2])
    else: raise ValueError(st[0])

def program(nh, c, rng, layers=3):
    """Each half: a mixing step on every unit and a ring of links, then `layers - 1` times a small turn on every
    unit and a ring of links, then a last small turn on every unit. The c links across the join (each on its own
    pair of units) are shared out over the gaps between the layers."""
    cross = list(zip((int(a) for a in rng.choice(nh, c, replace=False)), (int(b) for b in rng.choice(nh, c, replace=False)))); prog = []
    for l in range(layers):
        for side in 'LR':
            prog += [(side, ('h', q) if l == 0 else ('ry', q, float(rng.uniform(0.4, 2.7)))) for q in range(nh)] + [(side, ('cz', q, (q + 1) % nh)) for q in range(nh)]
        if l < layers - 1: prog += [('X', a, b) for a, b in cross[l::layers - 1]]
    return prog + [(side, ('ry', q, float(rng.uniform(0.4, 2.7)))) for side in 'LR' for q in range(nh)]

def joined(prog, nh, names=(), keep=False):
    """Walk the leaves. Returns the amplitudes of the named arrangements (left units are bits 0..nh-1, right units
    the bits above), the number of leaves, and (keep) the leaves' lists."""
    L = np.zeros(1 << nh); R = np.zeros(1 << nh); L[0] = R[0] = 1; amp = np.zeros(len(names)); leaves = []; mask = (1 << nh) - 1; count = [0]
    def go(L, R, i):
        while i < len(prog):
            st = prog[i]; i += 1
            if st[0] == 'L': step(L, st[1])
            elif st[0] == 'R': step(R, st[1])
            else:
                _, a, b = st; L1 = L.copy(); L1.reshape(-1, 2, 1 << a)[:, 0, :] = 0; L.reshape(-1, 2, 1 << a)[:, 1, :] = 0; R1 = R.copy(); R1.reshape(-1, 2, 1 << b)[:, 1, :] *= -1
                go(L1, R1, i); del L1, R1                                     # left unit a is 1: the right unit gets its flip
        count[0] += 1
        for j, y in enumerate(names): amp[j] += L[y & mask] * R[y >> nh]
        if keep: leaves.append((L, R))
    go(L, R, 0); return amp, count[0], leaves
def gram(leaves): GL = np.array([[a[0] @ b[0] for b in leaves] for a in leaves]); GR = np.array([[a[1] @ b[1] for b in leaves] for a in leaves]); return GL, GR
def linking(spec): spec = spec[spec > 1e-14]; return float(-(spec * np.log2(spec)).sum())
def as_steps(prog, nh): return [tuple([st[1][0]] + [u + (nh if st[0] == 'R' else 0) for u in st[1][1:2 if st[1][0] == 'ry' else 3]] + list(st[1][2:] if st[1][0] == 'ry' else [])) if st[0] != 'X' else ('cz', st[1], st[2] + nh) for st in prog]

def main():
    print("TWO HALVES JOINED (experiment 21)\n")
    rng = np.random.default_rng(21); nh = 10; ok1 = True
    print("J1  the check at 10 + 10 units against the full list (1,048,576 numbers)")
    print(f"    {'links across':>12} {'leaves':>7} {'largest difference':>19} {'linking across: joined':>23} {'full list':>10}")
    for c in range(7):
        prog = program(nh, c, rng); _, n_leaf, leaves = joined(prog, nh, keep=True); psi = sum(np.outer(R, L) for L, R in leaves)
        ref = open_state(as_steps(prog, nh), 2 * nh); assert np.abs(ref.imag).max() < 1e-12; ref = ref.real.reshape(1 << nh, 1 << nh); d = float(np.abs(psi - ref).max())
        GL, GR = gram(leaves); e1 = linking(np.linalg.eigvals(GR @ GL).real); e2 = linking(np.linalg.svd(ref, compute_uv=False) ** 2); ok1 = ok1 and d < 1e-10 and abs(e1 - e2) < 1e-6
        print(f"    {c:>12} {n_leaf:>7} {d:>19.1e} {e1:>23.4f} {e2:>10.4f}")
    print(f"    J1 {'holds' if ok1 else 'FAILS'}\n")

    nh = 24; names = [int(v) for v in rng.integers(0, 1 << 48, size=3)]; rows = []; ok2 = True
    print("J2, J3  24 + 24 = 48 units (a full list would be 2^48 = 2.8e14 numbers, 2.3e15 bytes)")
    print(f"    {'links across':>12} {'leaves':>7} {'seconds':>8} {'memory':>9} {'linking across (of 24)':>23} {'all chances add to':>19}   amplitudes of three named arrangements")
    for c in range(6):
        prog = program(nh, c, rng); tracemalloc.start(); t = time.time(); amp, n_leaf, leaves = joined(prog, nh, names, keep=c <= 4); dt = time.time() - t; peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
        if leaves:
            GL, GR = gram(leaves); tot = float((GL * GR).sum()); ent = linking(np.linalg.eigvals(GR @ GL).real); ok2 = ok2 and abs(tot - 1) < 1e-9; extra = f"{ent:>23.4f} {tot:>19.10f}"
        else: extra = f"{'not worked out':>23} {'not worked out':>19}"
        del leaves; rows.append((c, n_leaf, dt))
        print(f"    {c:>12} {n_leaf:>7} {dt:>8.1f} {peak / 1e9:>7.2f}GB {extra}   " + ',  '.join(f"{a:+.4e}" for a in amp), flush=True)
    print("    (memory includes the leaves kept for the two extra columns; without them: the two lists and one copy of both for every link)")
    print(f"    J2 {'holds' if ok2 else 'FAILS'}")
    per = rows[-1][2] / rows[-1][1]; ok3 = all(r[1] == 2 ** r[0] for r in rows)
    print(f"\n    the leaves double with every link across the join: {'yes' if ok3 else 'NO'}; about {per:.1f} seconds a leaf at the end")
    print("    by arithmetic, not run:")
    for c in (10, 16, 24):
        sec = 2 ** c * per; print(f"      {c:>2} links across: {2 ** c:>12,} leaves, about {f'{sec / 3600:.1f} hours' if sec < 86400 else f'{sec / 86400:,.0f} days'}" + ("   (as many leaves as a 24-unit list has rows: the full 48-unit cost)" if c == 24 else ""))
    print("\nReading: J1 " + ('holds' if ok1 else 'FAILS') + ", J2 " + ('holds' if ok2 else 'FAILS') + ", J3 as the table shows.")
    print("Two halves of 24 are a 48-unit machine only as far as the links across the join are paid for: every one doubles the work.")

if __name__ == '__main__': main()
