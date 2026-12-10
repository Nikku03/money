"""Experiment 2: a task with quantum structure. Is a 4-qubit state a product state or entangled?
Each learner gets 2T physical copies of the state and nothing else.
Quantum learner: one small trainable 2-qubit circuit (shared), applied to qubit i of copy A and qubit i of
  copy B, reads both; says 'entangled' if any pair ever reads 11.
Classical learner: measures every copy by itself (all qubits, same basis), then a network on the counts.
Measure fixed before running: accuracy on 4,000 unseen states (half of each kind) at T = 1, 2, 4, 8 pairs."""
import numpy as np
r = np.random.default_rng(0); n = 4
def haar(d, N): z = r.normal(size=(N, d)) + 1j * r.normal(size=(N, d)); return z / np.linalg.norm(z, axis=1, keepdims=True)
def product(N):
    s = haar(2, N)
    for _ in range(n - 1): s = np.einsum('bi,bj->bij', s, haar(2, N)).reshape(N, -1)
    return s
def data(N): return np.concatenate([product(N), haar(2 ** n, N)]), np.r_[np.zeros(N), np.ones(N)]
def reduced(S, i):                                     # state of qubit i alone
    t = np.moveaxis(S.reshape((-1,) + (2,) * n), i + 1, 1).reshape(len(S), 2, -1)
    return np.einsum('bik,bjk->bij', t, t.conj())

# --- train the quantum unit: 12 angles, minimise firing on product pairs minus firing on entangled pairs
Str, ytr = data(1000)
def pairM(S):                                          # mean over states and qubits of rho (x) rho
    return np.mean([np.einsum('bij,bkl->bikjl', R, R).reshape(-1, 4, 4).mean(0) for R in (reduced(S, i) for i in range(n))], 0)
M = pairM(Str[ytr == 0]) - pairM(Str[ytr == 1])
ry = lambda a: np.array([[np.cos(a/2), -np.sin(a/2)], [np.sin(a/2), np.cos(a/2)]], dtype=complex)
rz = lambda a: np.diag([np.exp(-1j*a/2), np.exp(1j*a/2)])
C01 = np.eye(4)[[0, 1, 3, 2]]
def V(th):
    U = np.eye(4, dtype=complex)
    for l, t in enumerate(th.reshape(3, 2, 2)):
        U = np.kron(rz(t[0, 1]) @ ry(t[0, 0]), rz(t[1, 1]) @ ry(t[1, 0])) @ U
        if l < 2: U = C01 @ U
    return U
loss = lambda th: np.real(V(th)[3] @ M @ V(th)[3].conj())
singlet = np.array([0, 1, -1, 0]) / np.sqrt(2)
units = []
for start in range(5):
    th = r.uniform(-np.pi, np.pi, 12); m = np.zeros(12); v = np.zeros(12)
    for t in range(1, 401):
        g = np.array([(loss(th + e) - loss(th - e)) / 2 for e in np.eye(12) * np.pi / 2])
        m = .9 * m + .1 * g; v = .999 * v + .001 * g * g
        th -= .1 * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-8)
    w = V(th)[3].conj()                                # the pair state that makes it read 11
    fire = lambda S: np.mean([np.real(np.einsum('i,bij,j->b', w.conj(), np.einsum('bij,bkl->bikjl', R, R).reshape(-1, 4, 4), w)).mean() for R in (reduced(S, i) for i in range(n))])
    print(f"start {start}: reads 11 on product pairs {fire(Str[ytr==0]):.4f}, on entangled pairs {fire(Str[ytr==1]):.4f}, overlap with the singlet {abs(w.conj() @ singlet)**2:.4f}")
    units.append(th)
th = units[0]

# --- sampling real shots
def q_shots(S, T):                                     # T pairs; True if any pair reads 11
    N = len(S); U = V(th); hit = np.zeros(N, bool)
    two = np.einsum('ba,bc->bac', S, S).reshape((N,) + (2,) * (2 * n))
    for i in range(n): two = apply_pair(two, U, i)
    P = np.abs(two.reshape(N, -1)) ** 2; P /= P.sum(1, keepdims=True); cum = P.cumsum(1)
    idx_bits = ((np.arange(4 ** n)[:, None] >> np.arange(2 * n - 1, -1, -1)) & 1).astype(bool)
    anyfire = (idx_bits[:, :n] & idx_bits[:, n:]).any(1)   # qubit i of A and of B both 1
    for _ in range(T):
        k = (r.random(N)[:, None] > cum).sum(1).clip(0, 4 ** n - 1); hit |= anyfire[k]
    return hit
def apply_pair(two, U, i):
    t = np.moveaxis(two, (i + 1, n + i + 1), (-2, -1)); sh = t.shape
    t = (t.reshape(-1, 4) @ U.T).reshape(sh)
    return np.moveaxis(t, (-2, -1), (i + 1, n + i + 1))
def c_counts(S, T):                                    # 2T copies, each measured alone; ones per qubit
    P = np.abs(S) ** 2; cum = P.cumsum(1); bits = (np.arange(2 ** n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
    out = np.zeros((len(S), n))
    for _ in range(2 * T): out += bits[(r.random(len(S))[:, None] > cum).sum(1).clip(0, 2 ** n - 1)]
    return out / (2 * T)
def mlp(X, y, Xt, h=16, steps=3000, lr=.02):
    W1 = r.normal(0, 1, (X.shape[1], h)); b1 = np.zeros(h); W2 = r.normal(0, .5, h); b2 = np.zeros(1)
    ps = [W1, b1, W2, b2]; ms = [np.zeros_like(a) for a in ps]; vs = [np.zeros_like(a) for a in ps]
    for t in range(1, steps + 1):
        H = np.tanh(X @ ps[0] + ps[1]); o = 1 / (1 + np.exp(-(H @ ps[2] + ps[3]))); d = (o - y) / len(y)
        dH = np.outer(d, ps[2]) * (1 - H * H)
        for a, g, m, v in zip(ps, [X.T @ dH, dH.sum(0), H.T @ d, np.array([d.sum()])], ms, vs):
            m[:] = .9 * m + .1 * g; v[:] = .999 * v + .001 * g * g
            a -= lr * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-8)
    return (np.tanh(Xt @ ps[0] + ps[1]) @ ps[2] + ps[3]) > 0

Sbig, ybig = data(4000); Ste, yte = data(2000)
print("\npairs  copies | quantum (12 angles)  | classical network on counts | classical hand rule (how lopsided the counts are)")
for T in (1, 2, 4, 8):
    qa = np.mean(q_shots(Ste, T) == yte)
    Ctr, Cte = c_counts(Sbig, T), c_counts(Ste, T)
    ca = np.mean(mlp(Ctr, ybig, Cte) == yte)
    s_tr, s_te = ((Ctr - .5) ** 2).sum(1), ((Cte - .5) ** 2).sum(1)
    cuts = np.unique(s_tr); best = max(cuts, key=lambda c: np.mean((s_tr < c) == ybig))
    print(f"{T:4d}  {2*T:5d}   | {qa:.3f}                | {ca:.3f}                       | {np.mean((s_te < best) == yte):.3f}")
