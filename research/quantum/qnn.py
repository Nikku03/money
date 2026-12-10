import numpy as np
rng = np.random.default_rng(0)

def apply1(state, U, q, n):
    # state (B, 2,...,2); U (2,2) or (B,2,2)
    s = np.moveaxis(state, q + 1, -1)
    if U.ndim == 2:
        s = s @ U.T
    else:
        sh = s.shape
        s = np.einsum('bij,b...j->b...i', U, s.reshape(sh[0], -1, 2).reshape(sh))
    return np.moveaxis(s, -1, q + 1)

def cnot(state, c, t, n):
    s = np.moveaxis(state, (c + 1, t + 1), (-2, -1)).copy()
    s[..., 1, :] = s[..., 1, ::-1]
    return np.moveaxis(s, (-2, -1), (c + 1, t + 1))

def rx(a):
    a = np.atleast_1d(a); c, s = np.cos(a / 2), np.sin(a / 2)
    return np.stack([np.stack([c, -1j * s], -1), np.stack([-1j * s, c], -1)], -2)
def ry(a):
    c, s = np.cos(a / 2), np.sin(a / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)
def rz(a):
    return np.array([[np.exp(-1j * a / 2), 0], [0, np.exp(1j * a / 2)]])

def circuit(theta, X, n, L):
    B = len(X)
    st = np.zeros((B,) + (2,) * n, dtype=complex); st[(slice(None),) + (0,) * n] = 1
    th = theta.reshape(L, n, 2)
    for l in range(L):
        for q in range(n):
            st = apply1(st, rx(np.pi * X[:, q]), q, n)      # data in
            st = apply1(st, ry(th[l, q, 0]), q, n)          # trainable
            st = apply1(st, rz(th[l, q, 1]), q, n)
        for q in range(n):
            if n > 1: st = cnot(st, q, (q + 1) % n, n)      # connections
    p = np.abs(st) ** 2
    p0 = p.reshape(B, 2, -1).sum(-1)                        # measure qubit 0
    return p0[:, 0] - p0[:, 1]                              # <Z0> in [-1,1]

def train_q(X, y, n, L, steps=300, lr=0.1):
    P = L * n * 2; th = rng.uniform(-np.pi, np.pi, P)
    m = np.zeros(P); v = np.zeros(P)
    for t in range(1, steps + 1):
        out = circuit(th, X, n, L); g = np.zeros(P)
        for i in range(P):                                  # parameter-shift: exact gradient
            e = np.zeros(P); e[i] = np.pi / 2
            d = (circuit(th + e, X, n, L) - circuit(th - e, X, n, L)) / 2
            g[i] = np.mean(2 * (out - y) * d)
        m = .9 * m + .1 * g; v = .999 * v + .001 * g * g
        th -= lr * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-8)
    return th

def mlp(X, y, Xt, yt, h, steps=3000, lr=0.05, seed=0):
    r = np.random.default_rng(seed); d = X.shape[1]
    W1 = r.normal(0, 1, (d, h)); b1 = np.zeros(h); W2 = r.normal(0, 1, h); b2 = 0.
    ps = [W1, b1, W2, np.array([b2])]; ms = [np.zeros_like(p) for p in ps]; vs = [np.zeros_like(p) for p in ps]
    for t in range(1, steps + 1):
        H = np.tanh(X @ ps[0] + ps[1]); o = np.tanh(H @ ps[2] + ps[3][0])
        do = 2 * (o - y) * (1 - o * o) / len(y)
        dH = np.outer(do, ps[2]) * (1 - H * H)
        gs = [X.T @ dH, dH.sum(0), H.T @ do, np.array([do.sum()])]
        for p, g, m, v in zip(ps, gs, ms, vs):
            m[:] = .9 * m + .1 * g; v[:] = .999 * v + .001 * g * g
            p -= lr * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-8)
    f = lambda Z: np.tanh(np.tanh(Z @ ps[0] + ps[1]) @ ps[2] + ps[3][0])
    return np.mean(np.sign(f(X)) == y), np.mean(np.sign(f(Xt)) == yt)

acc = lambda o, y: np.mean(np.sign(o) == y)

# Task 1: parity of 4 bits (no straight line separates it)
X = np.array([[(i >> k) & 1 for k in range(4)] for i in range(16)], float)
y = 1 - 2 * (X.sum(1) % 2)
th = train_q(X, y, 4, 1, steps=150)
print("parity-4  quantum (8 angles, 1 layer):  acc", acc(circuit(th, X, 4, 1), y))
print("parity-4  MLP 4-4-1 (25 numbers):       acc", [mlp(X, y, X, y, 4, seed=s)[0] for s in range(5)])

# Task 2: two rings, train/test
def rings(N, r):
    rad = np.where(r.random(N) < .5, .35, .8); a = r.uniform(0, 2 * np.pi, N)
    Z = np.c_[rad * np.cos(a), rad * np.sin(a)] + r.normal(0, .07, (N, 2))
    return Z, np.where(rad < .5, 1., -1.)
Xtr, ytr = rings(120, rng); Xte, yte = rings(400, rng)
for seed in range(3):
    rng = np.random.default_rng(10 + seed)
    th = train_q(Xtr, ytr, 2, 4, steps=250)
    print(f"rings  quantum 2 qubits x 4 layers (16 angles) seed {seed}: train {acc(circuit(th, Xtr, 2, 4), ytr):.3f} test {acc(circuit(th, Xte, 2, 4), yte):.3f}")
for seed in range(3):
    a, b = mlp(Xtr, ytr, Xte, yte, 4, seed=seed)
    print(f"rings  MLP 2-4-1 (17 numbers) seed {seed}: train {a:.3f} test {b:.3f}")

# Reading the answer: the circuit gives a chance, each run gives one bit
o = circuit(th, Xte[:1], 2, 4)[0]; p = (1 + o) / 2
for shots in (1, 10, 100, 1000):
    est = np.random.default_rng(1).binomial(shots, p) / shots
    print(f"readout: true chance of '0' {p:.3f}; estimated from {shots} runs: {est:.3f}")

# A quantum algorithm on top: Grover search over 2^n items
for n in (4, 10):
    N = 2 ** n; s = np.full(N, 1 / np.sqrt(N)); k = int(np.pi / 4 * np.sqrt(N))
    for _ in range(k):
        s[3] *= -1; s = 2 * s.mean() - s
    print(f"Grover n={n}: {N} items, {k} steps, chance of the marked one {s[3]**2:.3f} (classical guess: ~{N//2} looks)")
