"""Compile the mix-picking routine (brain/qpick.py) with IBM's open compiler and count its two-qubit gates:
on a machine where any two qubits meet, and on a 10 x 12 square grid (the layout of a 120-qubit chip).

Not part of the brain: it needs `pip install qiskit` (2.6.3 was used), which the brain does not. On small cases it
also checks that the compiled circuit reads each mix with the chances the short list gives.

    python research/quantum/qpick_compile.py 50 5 3      # stocks, held, layers

Measured on 2026-12-14 (two-qubit gates, any two qubits / the grid):
    6 hold 2, 1 layer        242 /    397        16 hold 4, 1 layer     1,682 /  3,341
   20 hold 5, 1 layer      2,704 /  5,396        50 hold 5, 1 layer     8,914 / 19,833
   20 hold 5, 3 layers     6,640 / 13,983        50 hold 5, 3 layers   22,630 / 53,155 (23,244 deep)
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from brain import qpick as q
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import RYGate
from qiskit.transpiler import CouplingMap
from qiskit.quantum_info import Statevector

def circuit(n, k, p, seed=0, spare=True):
    rng = np.random.default_rng(seed)
    own, pair = rng.normal(size=n), np.triu(rng.normal(size=(n, n)), 1)
    gl = q.gates(n, k, own, pair, [0.5] * p, [-1.2] * p)
    anc = max(n - 2, 0) if spare else 0                       # clean spare qubits for the many-qubit turn
    qc = QuantumCircuit(n + anc)
    for g in gl:
        kind = g[0]
        if kind == "x": qc.x(g[1])
        elif kind == "cx": qc.cx(g[1], g[2])
        elif kind == "cry": qc.cry(g[1], g[2], g[3])
        elif kind == "ccry": qc.append(RYGate(g[1]).control(2), [g[2], g[3], g[4]])
        elif kind == "p": qc.p(g[1], g[2])
        elif kind == "cp": qc.cp(g[1], g[2], g[3])
        elif kind == "mcp":
            zeros = [i for i in range(n) if not (g[2] >> i) & 1]
            for i in zeros: qc.x(i)
            ctrl, tgt = list(range(n - 1)), n - 1
            if anc:                                            # flip-free: mark with a many-controlled X around a phase
                qc.mcx(ctrl, n, list(range(n + 1, n + anc)), mode="v-chain") if anc > 1 else qc.mcx(ctrl, n)
                qc.cp(g[1], n, tgt)
                qc.mcx(ctrl, n, list(range(n + 1, n + anc)), mode="v-chain") if anc > 1 else qc.mcx(ctrl, n)
            else:
                qc.mcp(g[1], ctrl, tgt)
            for i in zeros: qc.x(i)
    return qc, own, pair

def count(qc, cmap=None, level=1):
    t0 = time.time()
    out = transpile(qc, basis_gates=["cz", "rz", "sx", "x"], coupling_map=cmap, optimization_level=level, seed_transpiler=1)
    ops = out.count_ops()
    return ops.get("cz", 0), out.depth(lambda i: i.operation.num_qubits == 2), time.time() - t0

if __name__ == "__main__":
    n, k, p = (int(x) for x in sys.argv[1:4])
    qc, own, pair = circuit(n, k, p)
    if n <= 8:                                                # the compiled circuit gives the same chances as the short list
        sv = Statevector.from_instruction(qc).probabilities(list(range(n)))
        idx = q.mixes(n, k); z = q.score(own, pair, idx)
        place = (1 << idx.astype(np.int64)).sum(1)
        print("the circuit's chances equal the short list's:", np.allclose(sv[place], q.amplify(z, [0.5] * p, [-1.2] * p), atol=1e-9))
    print(f"{n} stocks holding {k}, {p} layer(s): {qc.num_qubits} qubits; this repo's plain breakdown: {q.two_qubit_gates(n, k, p)['total']:,} two-qubit gates")
    a = count(qc)
    print(f"  compiled, any two qubits can meet: {a[0]:,} two-qubit gates, {a[1]:,} deep ({a[2]:.0f}s)")
    grid = CouplingMap.from_grid(10, 12)
    if qc.num_qubits <= 120:
        b = count(qc, grid)
        print(f"  compiled for a 10 x 12 square grid (120 qubits): {b[0]:,} two-qubit gates, {b[1]:,} deep ({b[2]:.0f}s)")
