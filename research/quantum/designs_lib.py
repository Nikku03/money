"""Experiment 3: which neuron design can hold a quantum state without the full list?
Designs: A private 2-state neurons; B private 4-state neurons (a neuron = 2 neighbouring qubits);
C neighbours share a small table (size 2 or 4); D the full list.
Measures fixed before running: (1) share of the state held (fidelity of the best fit found), by size n and
kind of state; (2) on n=4, accuracy on tangled-or-not with 8 pairs when the singlet test is run on each
design's copy of the state (never-fires on product states is checked)."""
import numpy as np
r = np.random.default_rng(0)
def haar(d): z = r.normal(size=d) + 1j * r.normal(size=d); return z / np.linalg.norm(z)
def u2(): q, R = np.linalg.qr(r.normal(size=(2, 2)) + 1j * r.normal(size=(2, 2))); return q * (np.diag(R) / abs(np.diag(R)))
def product(n):
    s = haar(2)
    for _ in range(n - 1): s = np.kron(s, haar(2))
    return s
def light(n, a=0.4, rounds=2):                       # product state, then weak gates between neighbours
    s = product(n).reshape((2,) * n); zz = np.exp(-1j * a * np.array([[1, -1], [-1, 1]]))
    for _ in range(rounds):
        for start in (0, 1):
            for i in range(start, n - 1, 2):
                sl = [None] * n; sl[i] = slice(None); sl[i + 1] = slice(None); s = s * zz[tuple(sl)]
        for i in range(n): s = np.moveaxis(np.tensordot(u2(), s, axes=(1, i)), 0, i)
    return s.reshape(-1)
def rank1(psi, dims):                                # private neurons: best product of per-neuron states
    T = psi.reshape(dims); best = 0
    for start in range(4):
        f = [haar(d) for d in dims]
        if start == 0:                               # start from the cut-down table fit
            f = [t.reshape(-1) / np.linalg.norm(t) for t in mps(psi, dims, 1)[1]]
        for _ in range(40):
            for k in range(len(dims)):
                v = T
                for j in reversed(range(len(dims))):
                    if j != k: v = np.tensordot(v, f[j].conj(), axes=(j, 0))
                f[k] = v / np.linalg.norm(v)
        best = max(best, np.linalg.norm(v) ** 2)
    out = f[0]
    for g in f[1:]: out = np.kron(out, g)
    return best, out
def mps(psi, dims, chi):                             # neighbours share a table of size chi
    ts = []; rest = psi.reshape(1, -1)
    for d in dims[:-1]:
        u, s, vh = np.linalg.svd(rest.reshape(rest.shape[0] * d, -1), full_matrices=False)
        k = min(chi, len(s)); ts.append(u[:, :k].reshape(-1, d, k)); rest = s[:k, None] * vh[:k]
    ts.append(rest.reshape(rest.shape[0], dims[-1], 1))
    phi = ts[0]
    for t in ts[1:]: phi = np.tensordot(phi, t, axes=(-1, 0))
    phi = phi.reshape(-1); phi /= np.linalg.norm(phi)
    return abs(np.vdot(phi, psi)) ** 2, ts, phi, sum(t.size for t in ts)
S = np.zeros((4, 4)); S[1, 1] = S[2, 2] = .5; S[1, 2] = S[2, 1] = -.5      # singlet projector
def nofire(phi, n=4):
    n = int(np.log2(len(phi)))                                # chance that no pair reads 11 in one two-copy shot
    two = np.kron(phi, phi).reshape((2,) * (2 * n))
    for i in range(n):
        t = np.moveaxis(two, (i, n + i), (-2, -1)); sh = t.shape
        two = np.moveaxis((t.reshape(-1, 4) @ (np.eye(4) - S).T).reshape(sh), (-2, -1), (i, n + i))
    return np.linalg.norm(two) ** 2

