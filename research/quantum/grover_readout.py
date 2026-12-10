"""Experiment 1: Grover-style readout (amplitude estimation) of a trained quantum classifier.
Measures fixed before running: (a) mean |p_hat - p|, (b) share of decisions that differ from the
exact circuit's, on all 400 unseen points and on those within 0.1 of the boundary,
(c) accuracy against the true labels; each at equal cost = number of circuit calls (U or U-dagger)."""
import numpy as np, qnn_lib as q

def rings(N, r):
    rad = np.where(r.random(N) < .5, .35, .8); a = r.uniform(0, 2 * np.pi, N)
    Z = np.c_[rad * np.cos(a), rad * np.sin(a)] + r.normal(0, .07, (N, 2))
    return Z, np.where(rad < .5, 1., -1.)
r0 = np.random.default_rng(0)
Xtr, ytr = rings(120, r0); Xte, yte = rings(400, r0)
L = 4; q.rng = np.random.default_rng(11)
th = q.train_q(Xtr, ytr, 2, L, steps=250)

C01 = np.eye(4)[[0, 1, 3, 2]]; C10 = np.eye(4)[[0, 3, 2, 1]]
def unitary(th, X):                                   # the whole circuit as a 4x4 matrix per input
    t = th.reshape(L, 2, 2); A = np.tile(np.eye(4, dtype=complex), (len(X), 1, 1))
    for l in range(L):
        g = [np.einsum('ij,bjk->bik', q.rz(t[l, k, 1]) @ q.ry(t[l, k, 0]), q.rx(np.pi * X[:, k])) for k in (0, 1)]
        layer = np.einsum('bij,bkl->bikjl', g[0], g[1]).reshape(-1, 4, 4)
        A = (C10 @ C01) @ layer @ A
    return A
A = unitary(th, Xte)
psi = A[:, :, 0]
p = (np.abs(psi[:, :2]) ** 2).sum(1)                  # exact chance that qubit 0 reads 0
assert np.allclose(2 * p - 1, q.circuit(th, Xte, 2, L))
S0 = np.diag([-1, 1, 1, 1.]); Sg = np.diag([-1, -1, 1, 1.])
Q = -A @ S0 @ np.conj(A.transpose(0, 2, 1)) @ Sg      # one Grover step: 2 circuit calls
theta = np.arcsin(np.sqrt(p))
def amplified(k):                                     # really apply the Grover step k times
    s = psi.copy()
    for _ in range(k): s = np.einsum('bij,bj->bi', Q, s)
    return (np.abs(s[:, :2]) ** 2).sum(1)
KS = [0, 1, 2, 4, 8, 16, 32, 64]
PK = np.array([amplified(k) for k in KS])
assert np.allclose(PK, [np.sin((2 * k + 1) * theta) ** 2 for k in KS])
print(f"trained circuit: exact accuracy on 400 unseen points {np.mean(np.sign(2*p-1)==yte):.3f}; "
      f"{np.sum(np.abs(p-.5)<.1)} points within 0.1 of the boundary")
print("plain amplification of one point with p=%.3f: k=0..3 gives %s  (it overshoots: no use by itself)"
      % (p[0], np.round([np.sin((2*k+1)*theta[0])**2 for k in range(4)], 3)))

grid = np.linspace(1e-4, np.pi / 2 - 1e-4, 6000); NS = 8; REP = 20
near = np.abs(p - .5) < .1; exact = p > .5
def mlae(J, rs, f=1.0):
    ll = np.zeros((len(p), len(grid)))
    for j in range(J):
        m = 2 * KS[j] + 1; F = f ** m
        h = rs.binomial(NS, F * PK[j] + (1 - F) / 2)[:, None]
        P = np.clip(F * np.sin(m * grid) ** 2 + (1 - F) / 2, 1e-9, 1 - 1e-9)[None]
        ll += h * np.log(P) + (NS - h) * np.log(1 - P)
    return np.sin(grid[ll.argmax(1)]) ** 2
def row(est):
    e = np.array(est)
    return (np.abs(e - p).mean(), np.mean((e > .5) != exact), np.mean(((e > .5) != exact)[:, near]),
            np.mean(np.where(e > .5, 1, -1) == yte))
print("\ncalls   | plain repeats: err  wrong  wrong-near  acc | Grover readout: err  wrong  wrong-near  acc | same, 1% noise per call")
for J in range(1, len(KS) + 1):
    cost = NS * sum(2 * k + 1 for k in KS[:J]); rs = np.random.default_rng(J)
    c = row([rs.binomial(cost, p) / cost for _ in range(REP)])
    g = row([mlae(J, rs) for _ in range(REP)])
    n = row([mlae(J, rs, .99) for _ in range(REP)])
    fm = lambda t: f"{t[0]:.4f} {t[1]:.3f} {t[2]:.3f} {t[3]:.3f}"
    print(f"{cost:6d}  | {fm(c)} | {fm(g)} | {fm(n)}")
