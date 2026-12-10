"""Experiment 7. Measures fixed before running: does each circuit give the right answer, how many numbers
the design stores against the full list, and (random circuits) how much of the true state it holds."""
from qc_lib import *; import time
r = np.random.default_rng(0)

n = 100; q = QC(n, 2); q.g1(H, 0)
for k in range(n - 1): q.g2(CNOT, k)
runs = [q.sample() for _ in range(20)]
print(f"1. link 100 qubits so all agree (GHZ): 20 readings, all-0 {sum(sum(x)==0 for x in runs)}, all-1 {sum(sum(x)==n for x in runs)}, mixed {sum(0<sum(x)<n for x in runs)};"
      f" numbers {q.numbers()} (full list 2^100 = 1.3e30); kept {q.kept:.6f}")

n = 100; secret = r.integers(0, 2, n); q = QC(n, 2)
for k in range(n): q.g1(H, k)
for k in range(n):
    if secret[k]: q.g1(Zg, k)                            # the oracle's kick-back for a hidden bit
for k in range(n): q.g1(H, k)
print(f"2. find a hidden 100-bit string in one question (Bernstein-Vazirani): right = {q.sample() == list(secret)}; numbers {q.numbers()}; tables all size {max(q.tables())}")

print("3. random circuits (heavy tangling), 16 qubits, checked against the full list of 65,536 numbers")
def brick(q, depth, gates):
    for dpt in range(depth):
        for k in range(dpt % 2, q.n - 1, 2): q.g2(gates[dpt][k], k)
n = 16; gates = [[haar4(r) for _ in range(n)] for _ in range(12)]
def exact(depth):
    v = np.zeros((2,) * n, complex); v[(0,) * n] = 1
    for dpt in range(depth):
        for k in range(dpt % 2, n - 1, 2):
            v = np.moveaxis(np.tensordot(gates[dpt][k].reshape(2, 2, 2, 2), v, axes=([2, 3], [k, k + 1])), (0, 1), (k, k + 1))
    return v.reshape(-1)
print("   layers | share of the true state held, tables up to 4 / 8 / 16 / 32 | numbers at 32 | its own estimate at 32")
for depth in (2, 4, 6, 8, 12):
    ex = exact(depth); row = []
    for chi in (4, 8, 16, 32):
        q = QC(n, chi); brick(q, depth, gates); row.append(abs(np.vdot(q.full(), ex)) ** 2)
    print(f"   {depth:6d} | {row[0]:.3f} / {row[1]:.3f} / {row[2]:.3f} / {row[3]:.3f} | {q.numbers():6d} | {q.kept:.3f}")
print("   the same at 60 qubits (full list 2^60 = 1.2e18; no check possible, so only its own estimate)")
n = 60; gates = [[haar4(r) for _ in range(n)] for _ in range(12)]
for depth in (2, 4, 6, 8, 12):
    row = []
    for chi in (16, 64):
        t = time.time(); q = QC(n, chi); brick(q, depth, gates); row.append((q.kept, q.numbers(), time.time() - t))
    print(f"   {depth:6d} | tables up to 16: {row[0][0]:.3f} ({row[0][1]} numbers) | up to 64: {row[1][0]:.3f} ({row[1][1]} numbers, {row[1][2]:.0f}s)", flush=True)
