"""Experiment 11: does tidying (moving untangling easy gates into the ledger) push the wall out?
Same dense circuits as 8b. Measures fixed before running: largest table, numbers stored and share kept,
with and without tidying, as hard gates pass one per qubit; at 16 qubits checked against the full list.
Then single readings at 60 qubits with 60 hard gates."""
from machine import *; from easy_lib import gate_full; import time, sys
sys.argv = ['x']; exec(open('easy_run2.py').read().split('print("16 qubits')[0].split('import time')[1])
print("16 qubits (full list 65,536), tables allowed up to 256")
print(" hard gates | without tidying: held  largest table  numbers | with tidying: held  largest table  numbers  gates moved  seconds")
n = 16
for hard in (16, 20, 24, 28, 32):
    circ = dense(n, n, hard, 5); v = np.zeros((2,) * n, complex); v[(0,) * n] = 1
    for g in circ: v = gate_full(v, g)
    v = v.reshape(-1); a = run(Machine(n, 256), circ); t = time.time(); b = run(Machine(n, 256, tidy=True), circ)
    f = lambda m: abs(np.vdot(m.full(), v)) ** 2
    print(f" {hard:10d} | {f(a):.6f}  {a.biggest():4d}  {a.numbers():7d} | {f(b):.6f}  {b.biggest():4d}  {b.numbers():7d}  {b.moved:5d}  {time.time()-t:.0f}s", flush=True)
n = 40; print("\n40 qubits, 40 layers, tables allowed up to 32 (own estimate of share kept)")
print(" hard gates | without tidying: kept  largest table  numbers | with tidying: kept  largest table  numbers  gates moved  seconds")
for hard in (40, 46, 52, 58, 64):
    circ = dense(n, n, hard, 7); a = run(Machine(n, 32), circ); t = time.time(); b = run(Machine(n, 32, tidy=True), circ)
    print(f" {hard:10d} | {a.kept:.6f}  {a.biggest():4d}  {a.numbers():7d} | {b.kept:.6f}  {b.biggest():4d}  {b.numbers():7d}  {b.moved:5d}  {time.time()-t:.0f}s", flush=True)
n = 60; circ = dense(n, n, 60, 7); m = run(Machine(n, 64), circ); t = time.time()
print("\n60 qubits, 60 layers, 60 hard gates: three single readings of all qubits")
for seed in range(3): bits, p = m.sample(seed); print("  ", "".join(map(str, bits)), f" chance of this exact reading {p:.3e}")
print(f"   ({time.time()-t:.1f}s for three readings)")
