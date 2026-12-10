# correctness first: the new machine against the full list on small circuits
from easy_lib import *
r = np.random.default_rng(0); worst = 1; wz = 0
for trial in range(30):
    n = int(r.integers(3, 9)); circ = circuit(n, 60, int(r.integers(0, 25)), r)
    v = np.zeros((2,) * n, complex); v[(0,) * n] = 1
    for g in circ: v = gate_full(v, g)
    e = run_easy(n, circ, 10 ** 6); f = abs(np.vdot(e.full(), v.reshape(-1))) ** 2; worst = min(worst, f)
    p = np.abs(v) ** 2
    for q in range(n): wz = max(wz, abs(e.expect_z(q) - (p.sum(tuple(k for k in range(n) if k != q)) @ [1, -1])))
print("30 random small circuits: lowest match with the full list", round(worst, 12), "| largest error in a qubit's average reading", f"{wz:.2e}")
