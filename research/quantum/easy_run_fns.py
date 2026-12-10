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
