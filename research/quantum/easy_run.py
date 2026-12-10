"""Experiment 8: heavy tangling. Random circuits of easy gates (H, S, CNOT on neighbours; 40 gates a qubit)
with some hard gates (T) mixed in. Plain design (tables only) against the design with the ledger.
Measures fixed before running: share of the true state held (16 qubits, against the full list);
at 60 and 200 qubits each machine's own estimate, the largest table and the numbers stored."""
from easy_lib import *; from qc_lib import QC, H as Hm, CNOT; import time
RC = np.eye(4)[[0, 3, 2, 1]]
def run_plain(n, circ, chi):
    q = QC(n, chi)
    for g in circ:
        if g[0] == 'cx': q.g2(CNOT if g[1] < g[2] else RC, min(g[1], g[2]))
        else: q.g1(G1[g[0]], g[1])
    return q
def tangling(v, n):
    s = np.linalg.svd(v.reshape(2 ** (n // 2), -1), compute_uv=False) ** 2; s = s[s > 1e-15]; return float(-(s * np.log2(s)).sum())
r = np.random.default_rng(1)
print("16 qubits, checked against the full list (65,536 numbers). Tangling across the middle: 8.0 is the most possible.")
print(" hard gates | tangling | plain, tables<=16 | plain, <=32 | with ledger: held  largest table  numbers  hard gates absorbed/grown")
n = 16
for hard in (0, 8, 16, 32, 64):
    circ = circuit(n, 40 * n, hard, r); v = np.zeros((2,) * n, complex); v[(0,) * n] = 1
    for g in circ: v = gate_full(v, g)
    v = v.reshape(-1); p16, p32 = run_plain(n, circ, 16), run_plain(n, circ, 32); e = run_easy(n, circ, 256)
    f = lambda x: abs(np.vdot(x, v)) ** 2
    print(f" {hard:10d} | {tangling(v, n):7.2f}  | {f(p16.full()):.3f} ({p16.numbers():5d})     | {f(p32.full()):.3f} ({p32.numbers():5d}) | {f(e.full()):.6f}   {e.biggest():4d}   {e.numbers():6d}   {e.absorbed}/{e.grown}", flush=True)
for n in (60, 200):
    print(f"\n{n} qubits (no full list possible: each machine's own estimate of what it kept)")
    print(" hard gates | plain, tables<=64: kept  numbers | with ledger: kept  largest table  numbers  ledger marks  absorbed/grown  seconds")
    for hard in (0, n // 3, n, 2 * n):
        circ = circuit(n, 40 * n, hard, r); t = time.time(); e = run_easy(n, circ, 64); te = time.time() - t
        if n == 60: p = run_plain(n, circ, 64); ps = f"{p.kept:.3g}  {p.numbers():7d}"
        else: ps = "not run"
        zs = [e.expect_z(q) for q in range(0, n, max(1, n // 8))]
        print(f" {hard:10d} | {ps:>24s}      | {e.kept:.6f}   {e.biggest():4d}   {e.numbers():7d}   {e.ledger_marks():7d}   {e.absorbed}/{e.grown}   {te:.0f}s", flush=True)
