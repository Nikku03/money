"""Experiment 10: a chain of n quantum magnets on the table machine, moved forward in small time steps.
Each magnet pulls on its neighbour (strength 1) and feels a sideways field (strength g). Start: all pointing
along the field; then the field is suddenly lowered to g = 0.5 and the chain evolves.
Measures fixed before running: the middle magnet's average reading along the field over time, against
(i) the full list at 14 magnets and (ii) the exact free-particle solution of this model at 100 magnets;
the largest table needed as time goes on; the drift in total energy (it should stay constant)."""
import numpy as np, scipy.linalg as sla, scipy.sparse as sp, scipy.sparse.linalg as spl, time
from qc_lib import QC, H as Hm
X = np.array([[0, 1], [1, 0.]]); Z = np.diag([1., -1]); Y = np.array([[0, -1j], [1j, 0]]); I2 = np.eye(2)
def kron(ops):
    out = np.array([[1.]])
    for o in ops: out = np.kron(out, o)
    return out
def ham_dense(n, g): return sum(-kron([Z if q in (k, k + 1) else I2 for q in range(n)]) for k in range(n - 1)) + sum(-g * kron([X if q == k else I2 for q in range(n)]) for k in range(n))
def majoranas(n): return [kron([X] * j + [P] + [I2] * (n - j - 1)) for j in range(n) for P in (Z, Y)]
# --- free-particle solution: read its rules off a 4-magnet chain, then check them on 6
def rules(n, g):
    c = majoranas(n); Hd = ham_dense(n, g); A = np.array([[(-2j * np.trace(Hd @ c[b] @ c[a]) / 2 ** n).real if a != b else 0 for b in range(2 * n)] for a in range(2 * n)])
    plus = np.ones(2 ** n) / 2 ** (n / 2); G = np.array([[(1j * plus @ c[a] @ c[b] @ plus).real if a != b else 0 for b in range(2 * n)] for a in range(2 * n)])
    alpha = (np.trace(X_at(n, 0) @ (1j * c[0] @ c[1])) / 2 ** n).real
    return A, G, alpha
def X_at(n, k): return kron([X if q == k else I2 for q in range(n)])
A4, G4, alpha = rules(4, .5); a1, a2, gam = A4[0, 1] / .5, A4[1, 2], G4[0, 1]
def free(n, g, times):
    A = np.zeros((2 * n, 2 * n)); G = np.zeros((2 * n, 2 * n))
    for j in range(n): A[2 * j, 2 * j + 1] = a1 * g; G[2 * j, 2 * j + 1] = gam
    for j in range(n - 1): A[2 * j + 1, 2 * j + 2] = a2
    A -= A.T; G -= G.T; out = []
    for t in times: E = sla.expm(A * t); Gt = E @ G @ E.T; out.append([alpha * Gt[2 * j, 2 * j + 1] for j in range(n)])
    return np.array(out)
assert np.allclose(free(4, .5, [0])[0], 1)
n = 6; Hd = ham_dense(n, .5); plus = np.ones(2 ** n) / 2 ** (n / 2); ts = [0.5, 1.7, 3.0]
ex = [[(np.conj(v) @ X_at(n, k) @ v).real for k in range(n)] for v in (sla.expm(-1j * Hd * t) @ plus for t in ts)]
print("free-particle solution against the full list at 6 magnets: largest difference", f"{np.abs(free(n, .5, ts) - ex).max():.1e}")

# --- the table machine with time steps
def evolve(n, g, chi, dt, T, record):
    q = QC(n, chi)
    for k in range(n): q.g1(Hm, k)
    def gate(k, tau):
        h = -np.kron(Z, Z) - g * ((1 if k == 0 else .5) * np.kron(X, I2) + (1 if k == n - 2 else .5) * np.kron(I2, X)); return sla.expm(-1j * tau * h)
    ge = [gate(k, dt / 2) for k in range(n - 1)]; go = [gate(k, dt) for k in range(n - 1)]
    def ex1(op, k): q.center(k); a = q.A[k]; return np.einsum('asb,st,atb->', a.conj(), op, a).real
    def energy():
        e = sum(-g * ex1(X, k) for k in range(n))
        for k in range(n - 1): q.center(k); th = np.einsum('asb,btc->astc', q.A[k], q.A[k + 1]); e -= np.einsum('astc,s,t,astc->', th.conj(), [1, -1], [1, -1], th).real
        return e
    e0 = energy(); out = {}; steps = int(round(T / dt))
    for s in range(1, steps + 1):
        for k in range(0, n - 1, 2): q.g2(ge[k], k)
        for k in range(1, n - 1, 2): q.g2(go[k], k)
        for k in range(0, n - 1, 2): q.g2(ge[k], k)
        t = round(s * dt, 6)
        if t in record: out[t] = (ex1(X, n // 2), max(q.tables()), q.kept, q.numbers(), energy() - e0)
    return out
n = 14; ts = [1.0, 2.0, 3.0, 4.0]; Hs = sp.csr_matrix(ham_dense(n, .5)); v = np.ones(2 ** n, complex) / 2 ** (n / 2); exact = {}
Xm = sp.csr_matrix(X_at(n, n // 2)); tprev = 0
for t in ts: v = spl.expm_multiply(-1j * Hs * (t - tprev), v); tprev = t; exact[t] = (np.conj(v) @ (Xm @ v)).real
print("\n14 magnets: middle magnet's reading along the field")
print("   time | full list | free-particle | table machine, step 0.05 | step 0.025")
fr = free(n, .5, ts)[:, n // 2]; a = evolve(n, .5, 64, .05, 4, ts); b = evolve(n, .5, 64, .025, 4, ts)
for i, t in enumerate(ts): print(f"   {t:4.1f} | {exact[t]:.6f}  | {fr[i]:.6f}      | {a[t][0]:.6f}                 | {b[t][0]:.6f}")
n = 100; ts = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0]; fr = free(n, .5, ts)[:, n // 2]
print("\n100 magnets (full list: 2^100): middle magnet's reading; exact = the free-particle solution")
for chi in (8, 16, 64):
    t0 = time.time(); a = evolve(n, .5, chi, .05, 8, ts)
    print(f"   tables up to {chi}  ({time.time() - t0:.0f}s)\n   time | exact     | machine   | error    | largest table | own estimate kept | numbers | energy drift")
    for i, t in enumerate(ts): print(f"   {t:4.1f} | {fr[i]:.6f}  | {a[t][0]:.6f}  | {abs(a[t][0] - fr[i]):.1e}  | {a[t][1]:4d}          | {a[t][2]:.6f}          | {a[t][3]:7d} | {a[t][4]:+.1e}", flush=True)
