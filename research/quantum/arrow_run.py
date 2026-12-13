"""Arrows (experiment 24).

The person (2026-12-13): "What if we used arrows for direction like downwards for negative and upwards for
positive and angle of each arrow representing amplitude?"

One arrow for one unit, on a circle. Pointing right: the unit is surely 0. Straight up: surely 1, with a plus
sign. Straight down: surely 1, with a minus sign. In between it is a mix: at angle a the amplitude of 0 is cos(a)
and the amplitude of 1 is sin(a), so up is plus, down is minus, and the angle says how much of each. The two
chances always add to 1. This is the usual picture of one qubit (with every kind of number allowed the circle
becomes a ball, the Bloch sphere); nothing here is new to science. Steps on one unit only turn or mirror its arrow:
   small turn by t: the arrow turns by t/2;   mixing step: a -> 45 degrees - a;   flip: a -> 90 degrees - a;
   sign flip: a -> -a.
The amplitude of an arrangement of many units is the product of each arrow's part: its sign is the product of
the signs. It is the same idea as experiment 17 (one number a unit), drawn as arrows.

Readings, fixed before the run:
  R1  without links, one arrow a unit is exact: equal to the full list on 12 units after 300 one-unit steps
      (1e-10), and it carries 1,000,000 units with one number each.
  R2  links are what arrows cannot hold: two mixed units linked once, and three units that agree, are held to a
      share of 0.5 by the best arrows; on a line with turns and links (as many layers as units) the share held by
      the best arrows falls as units are added and is under 0.1 at 12 units.
Run:  python arrow_run.py > out/arrow_run.out
"""
import time, numpy as np
from seal_lib import open_state

def turn(a, st):
    op, q = st[0], st[1]
    if op == 'ry': a[q] += st[2] / 2
    elif op == 'h': a[q] = np.pi / 4 - a[q]
    elif op == 'x': a[q] = np.pi / 2 - a[q]
    elif op == 'z': a[q] = -a[q]
    else: raise ValueError(f"an arrow has no step {op}")
def arrows_list(a):
    """Every arrangement's amplitude from the arrows (small n only): bit q of the arrangement is unit q."""
    v = np.ones(1)
    for q in range(len(a)): v = np.concatenate([v * np.cos(a[q]), v * np.sin(a[q])])
    return v
def best_arrows(psi, n, starts=12, rng=None):
    """The arrows that hold the largest share of a state: each arrow in turn is set to what the others leave for it."""
    T = psi.reshape((2,) * n); best = 0.0
    for s in range(starts):
        vs = [np.array([1.0, 0.0]) if s == 0 else (lambda t: np.array([np.cos(t), np.sin(t)]))(rng.uniform(-np.pi, np.pi)) for _ in range(n)]; ov = 0.0
        for sweep in range(200):
            old = ov
            for k in range(n):
                g = T
                for j in range(n - 1, -1, -1):
                    if j != k: g = np.tensordot(g, vs[j], axes=([j], [0]))
                ov = float(np.linalg.norm(g)); vs[k] = g / ov if ov > 0 else vs[k]
            if abs(ov - old) < 1e-12: break
        best = max(best, ov * ov)
    return best
def line_steps(n, layers, rng): return [s for l in range(layers) for q in range(l % 2, n - 1, 2) for s in (('ry', q, float(rng.uniform(0.4, 2.7))), ('ry', q + 1, float(rng.uniform(0.4, 2.7))), ('cz', q, q + 1))]

def main():
    rng = np.random.default_rng(24); deg = 180 / np.pi
    print("ARROWS (experiment 24): one arrow a unit; up is plus, down is minus, the angle says how much\n")
    print("One unit as an arrow")
    for name, a in (('pointing right', 0.0), ('45 degrees up', np.pi / 4), ('straight up', np.pi / 2), ('45 degrees down', -np.pi / 4), ('20 degrees down', -np.pi / 9)):
        print(f"    {name:<16} amplitude of 0: {np.cos(a):+.4f}   amplitude of 1: {np.sin(a):+.4f}   chances {np.cos(a) ** 2:.3f} and {np.sin(a) ** 2:.3f}")
    a = np.zeros(1); turn(a, ('h', 0)); p = a[0] * deg; b = np.zeros(1); turn(b, ('x', 0)); turn(b, ('h', 0)); m = b[0] * deg; turn(a, ('h', 0)); turn(b, ('h', 0))
    print(f"    plus-plus is the arrow at {p:+.0f} degrees and plus-minus the arrow at {m:+.0f}; a mixing step sends them to {a[0] * deg:+.0f} (surely 0) and {b[0] * deg:+.0f} (surely 1)\n")

    print("R1  no links: one arrow a unit")
    n = 12; steps = []
    for _ in range(300):
        k = int(rng.integers(4)); q = int(rng.integers(n)); steps.append(('ry', q, float(rng.uniform(-3, 3))) if k == 0 else (('h', 'x', 'z')[k - 1], q))
    a = np.zeros(n)
    for st in steps: turn(a, st)
    ref = open_state(steps, n); d = float(np.abs(arrows_list(a) - ref.real).max()); print(f"    12 units, 300 one-unit steps: the arrows against the full list of 4,096 numbers, largest difference {d:.1e}")
    N = 1000000; a = np.zeros(N); t = time.time()
    for _ in range(5):
        a += rng.uniform(-3, 3, size=N) / 2; h = rng.random(N) < 0.5; a[h] = np.pi / 4 - a[h]; z = rng.random(N) < 0.3; a[z] = -a[z]
    x = rng.integers(0, 2, size=N); part = np.where(x == 0, np.cos(a), np.sin(a)); sign = '+' if (part < 0).sum() % 2 == 0 else '-'; lg = float(np.log10(np.abs(part)).sum())
    print(f"    1,000,000 units, about 9,000,000 one-unit steps: {time.time() - t:.2f} seconds, 1,000,000 numbers held")
    print(f"    a named arrangement of all the units: sign {sign}, amplitude's size 10^{lg:.1f} (from {int((part < 0).sum()):,} arrows whose part is minus)")
    ok1 = d < 1e-10; print(f"    R1 {'holds' if ok1 else 'FAILS'}\n")

    print("R2  with links: the share of the state the best arrows can hold")
    two = open_state([('h', 0), ('h', 1), ('cz', 0, 1)], 2).real; three = open_state([('h', 0), ('cx', 0, 1), ('cx', 0, 2)], 3).real
    s2 = best_arrows(two, 2, rng=rng); s3 = best_arrows(three, 3, rng=rng)
    print(f"    two mixed units, one link: {s2:.4f}        three units that agree (000 and 111): {s3:.4f}")
    print(f"    a line with turns and links, as many layers as units:\n    {'units':>5} {'links':>6} {'arrows hold':>12} {'numbers: arrows':>16} {'the list':>9}")
    rows = []
    for n in (2, 4, 6, 8, 10, 12):
        st = line_steps(n, n, np.random.default_rng(240 + n)); psi = open_state(st, n).real; sh = best_arrows(psi, n, rng=rng); rows.append(sh)
        print(f"    {n:>5} {sum(s[0] == 'cz' for s in st):>6} {sh:>12.4f} {n:>16} {1 << n:>9,}")
    ok2 = abs(s2 - 0.5) < 1e-6 and abs(s3 - 0.5) < 1e-6 and rows[-1] < 0.1; print(f"    R2 {'holds' if ok2 else 'FAILS'}\n")
    print("Reading: R1 " + ('holds' if ok1 else 'FAILS') + ", R2 " + ('holds' if ok2 else 'FAILS') + ".")
    print("An arrow is the whole of one unit, sign and amplitude. What arrows cannot hold is the linking between units;")
    print("an arrow for every ARRANGEMENT can, and that is the full list again, drawn as arrows.")

if __name__ == '__main__': main()
