# correctness of the merged machine against the full list (small circuits): state, rotations, tidy, readings
from machine import *; from easy_lib import gate_full, circuit
r = np.random.default_rng(3); worst = 1; wp = 0; moved = 0
for trial in range(40):
    n = int(r.integers(3, 8)); circ = circuit(n, 50, int(r.integers(0, 30)), r)
    for _ in range(int(r.integers(0, 6))): circ.insert(int(r.integers(len(circ))), ('rz', int(r.integers(n)), float(r.uniform(0, 6))))
    v = np.zeros((2,) * n, complex); v[(0,) * n] = 1
    for g in circ:
        if g[0] == 'rz': v = np.moveaxis(np.tensordot(np.diag([np.exp(-1j * g[2] / 2), np.exp(1j * g[2] / 2)]), v, axes=(1, g[1])), 0, g[1])
        else: v = gate_full(v, g)
    p = np.abs(v) ** 2
    for tidy in (False, True):
        m = run(Machine(n, 10 ** 6, tidy=tidy), circ); G1['rz'] = None; worst = min(worst, abs(np.vdot(m.full(), v.reshape(-1))) ** 2); moved += m.moved
        for seed in range(3): bits, pb = m.sample(seed); wp = max(wp, abs(pb - p[tuple(bits)]))
print(f"40 random small circuits, with and without tidying: lowest match with the full list {worst:.12f}; largest error in a reading's chance {wp:.1e}; tidying moved {moved} gates into the ledger")
