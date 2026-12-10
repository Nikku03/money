"""The design as a quantum computer: qubits in pairs (a 4-state neuron), neighbouring neurons share a table
of at most chi. Gates act on the tables directly; the full list of 2^n numbers is never built."""
import numpy as np
H = np.array([[1, 1], [1, -1]]) / 2 ** .5; Xg = np.array([[0, 1], [1, 0.]]); Zg = np.diag([1., -1])
CNOT = np.eye(4)[[0, 1, 3, 2]]
class QC:
    def __init__(s, n, chi, rng=None):
        s.n, s.chi = n, chi; s.A = [np.zeros((1, 2, 1), complex) for _ in range(n)]
        for a in s.A: a[0, 0, 0] = 1
        s.c = 0; s.kept = 1.0; s.rng = rng or np.random.default_rng(0)
    def center(s, k):
        while s.c < k:
            a = s.A[s.c]; q, r = np.linalg.qr(a.reshape(-1, a.shape[2])); s.A[s.c] = q.reshape(a.shape[0], 2, -1)
            s.A[s.c + 1] = np.tensordot(r, s.A[s.c + 1], 1); s.c += 1
        while s.c > k:
            a = s.A[s.c]; q, r = np.linalg.qr(a.reshape(a.shape[0], -1).T); s.A[s.c] = q.T.reshape(-1, 2, a.shape[2])
            s.A[s.c - 1] = np.tensordot(s.A[s.c - 1], r.T, 1); s.c -= 1
    def g1(s, U, k): s.A[k] = np.einsum('st,atb->asb', U, s.A[k])
    def g2(s, U, k):                                     # gate on qubits k, k+1
        s.center(k); a, b = s.A[k], s.A[k + 1]
        th = np.einsum('stuv,aub,bvc->astc', U.reshape(2, 2, 2, 2), a, b)
        u, S, vh = np.linalg.svd(th.reshape(a.shape[0] * 2, -1), full_matrices=False)
        cap = s.chi if k % 2 == 1 else 10 ** 9           # inside a neuron nothing is cut; between neurons: chi
        m = max(1, min(cap, int((S > 1e-12 * S[0]).sum()))); w = (S[:m] ** 2).sum() / (S ** 2).sum(); s.kept *= w
        s.A[k] = u[:, :m].reshape(a.shape[0], 2, m); s.A[k + 1] = (S[:m, None] * vh[:m] / np.sqrt((S[:m] ** 2).sum())).reshape(m, 2, -1); s.c = k + 1
    def sample(s):
        s.center(0); v = np.ones((1,), complex); out = []
        for a in s.A:
            t = np.tensordot(v, a, 1); p = (np.abs(t) ** 2).sum(1); p /= p.sum(); b = int(s.rng.random() < p[1]); out.append(b); v = t[b] / np.sqrt(p[b])
        return out
    def numbers(s): return sum(a.size for a in s.A)
    def tables(s): return [a.shape[2] for a in s.A[:-1]]
    def full(s):
        v = s.A[0]
        for a in s.A[1:]: v = np.tensordot(v, a, 1)
        return v.reshape(-1)
def haar4(r): q, R = np.linalg.qr(r.normal(size=(4, 4)) + 1j * r.normal(size=(4, 4))); return q * (np.diag(R) / abs(np.diag(R)))
