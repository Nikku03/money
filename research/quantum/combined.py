"""Experiment 4: 4-state neurons that also share a small table with their neighbours (design E).
Measures fixed before running: share of the state held at n = 8, 12, 16 for four kinds of state, against
B (4-state, private) and C (2-state with tables), with the numbers each stores; and tangled-or-not at n=8
with 8 pairs, run on each design's copy. 'Moderately tangled' (4 rounds, strength 0.6) is new here."""
import numpy as np, time
from designs_lib import *
kinds = {"lightly tangled": light, "moderately tangled": lambda n: light(n, .6, 4), "fully random": lambda n: haar(2 ** n)}
print("share of the state held  (numbers stored)")
print(" n  kind               | B 4-state    | C table 2    | C table 4    | E 4-state+table 2 | E 4-state+table 4 | full")
for n, N in ((8, 100), (12, 100), (16, 30)):
    for name, make in kinds.items():
        F = []
        for _ in range(N):
            psi = make(n); q, p = (2,) * n, (4,) * (n // 2)
            c2, c4, e2, e4 = mps(psi, q, 2), mps(psi, q, 4), mps(psi, p, 2), mps(psi, p, 4)
            F.append([rank1(psi, p)[0], c2[0], c4[0], e2[0], e4[0]])
        F = np.mean(F, 0)
        print(f"{n:2d}  {name:18s} | {F[0]:.3f} ({2*n:3d})  | {F[1]:.3f} ({c2[3]:3d})  | {F[2]:.3f} ({c4[3]:3d})  | {F[3]:.3f} ({e2[3]:3d})       | {F[4]:.3f} ({e4[3]:3d})       | {2**n}")
print("\ntangled-or-not, n=8, 8 pairs (200 states a kind): accuracy when the test runs on each design's copy")
T = 8; q, p = (2,) * 8, (4,) * 4
for name, make in kinds.items():
    hit = np.zeros(6)
    for _ in range(200):
        psi = make(8)
        cps = [rank1(psi, p)[1], mps(psi, q, 2)[2], mps(psi, q, 4)[2], mps(psi, p, 2)[2], mps(psi, p, 4)[2], psi]
        hit += [1 - nofire(c) ** T for c in cps]
    a = (hit / 200 + 1) / 2
    print(f"  product vs {name:18s}: B {a[0]:.3f} | C2 {a[1]:.3f} | C4 {a[2]:.3f} | E2 {a[3]:.3f} | E4 {a[4]:.3f} | full list {a[5]:.3f}")
print("  false alarms on product states: 0 (a product state is held exactly by every design and never fires)")
