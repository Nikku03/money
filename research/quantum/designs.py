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
def nofire(phi, n=4):                                # chance that no pair reads 11 in one two-copy shot
    two = np.kron(phi, phi).reshape((2,) * (2 * n))
    for i in range(n):
        t = np.moveaxis(two, (i, n + i), (-2, -1)); sh = t.shape
        two = np.moveaxis((t.reshape(-1, 4) @ (np.eye(4) - S).T).reshape(sh), (-2, -1), (i, n + i))
    return np.linalg.norm(two) ** 2

kinds = {"product": product, "lightly tangled": light, "fully random": lambda n: haar(2 ** n)}
print("share of the state each design holds (mean of 100 states)")
print(" n  kind             | A 2-state | B 4-state | C table 2 | C table 4 | numbers: A   B   C2   C4   full")
for n in (4, 8, 12):
    for name, make in kinds.items():
        F = []
        for _ in range(100):
            psi = make(n); c2 = mps(psi, (2,) * n, 2); c4 = mps(psi, (2,) * n, 4)
            F.append([rank1(psi, (2,) * n)[0], rank1(psi, (4,) * (n // 2))[0], c2[0], c4[0]])
        F = np.mean(F, 0)
        print(f"{n:2d}  {name:16s} |   {F[0]:.3f}   |   {F[1]:.3f}   |   {F[2]:.3f}   |   {F[3]:.3f}   | {2*n:3d} {2*n:3d} {c2[3]:4d} {c4[3]:4d} {2**n:5d}")

print("\ntangled-or-not on n=4, 8 pairs: accuracy when the test runs on each design's copy (500 states a kind)")
T = 8
for name in ("lightly tangled", "fully random"):
    hit = np.zeros(5); false = 0
    for _ in range(500):
        psi = kinds[name](4); p = product(4)
        false += 1 - nofire(rank1(p, (2,) * 4)[1]) ** T
        cps = [rank1(psi, (2,) * 4)[1], rank1(psi, (4, 4))[1], mps(psi, (2,) * 4, 2)[2], mps(psi, (2,) * 4, 4)[2], psi]
        hit += [1 - nofire(c) ** T for c in cps]
    acc = (hit / 500 + 1 - false / 500) / 2
    print(f"  product vs {name:16s}: A {acc[0]:.3f} | B {acc[1]:.3f} | C table 2 {acc[2]:.3f} | C table 4 {acc[3]:.3f} | full list {acc[4]:.3f}   (false alarms on product states {false/500:.4f})")
