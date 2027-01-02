"""A purpose-built machine for one job: the lowest-energy state of a chain of magnets.
Each magnet pulls on its neighbour: H = sum over neighbours of  (flip-flop)/2 + delta * (up-down agreement).
delta = 0 is the XX chain (exactly solvable at any size); delta = 1 is the Heisenberg chain.
Method: sweep along the chain; at each pair of neighbouring tables, solve for the lowest energy exactly, split
the pair again, move on. rule=True builds in the conservation law (the number of up-magnets never changes):
every table row and column carries a count, an entry is allowed only where the counts add up, and only the
allowed entries are stored."""
import numpy as np
Sz = np.diag([.5, -.5]); Sp = np.array([[0, 1], [0, 0.]]); Sm = Sp.T.copy(); I2 = np.eye(2)
def bond_h(delta): return .5 * (np.kron(Sp, Sm) + np.kron(Sm, Sp)) + delta * np.kron(Sz, Sz)
def mpo(delta):
    W = np.zeros((5, 5, 2, 2)); W[0, 0] = I2; W[1, 0] = Sp; W[2, 0] = Sm; W[3, 0] = Sz
    W[4, 1] = .5 * Sm; W[4, 2] = .5 * Sp; W[4, 3] = delta * Sz; W[4, 4] = I2; return W
def grow_L(L, A, W):
    t = np.tensordot(L, A, axes=(2, 0)); t = np.tensordot(t, W, axes=([1, 2], [0, 3]))
    return np.tensordot(A.conj(), t, axes=([0, 1], [0, 3])).transpose(0, 2, 1)
def grow_R(R, A, W):
    t = np.tensordot(A, R, axes=(2, 2)); t = np.tensordot(t, W, axes=([3, 1], [1, 3]))
    return np.tensordot(A.conj(), t, axes=([2, 1], [1, 3])).transpose(0, 2, 1)
def lanczos(apply, v0, kmax=30, tol=1e-12):
    v = v0 / np.linalg.norm(v0); V = [v]; w = apply(v); al = [v @ w]; be = []; w = w - al[0] * v
    E, y = al[0], np.ones(1)
    for j in range(1, min(kmax, len(v0))):
        b = np.linalg.norm(w)
        if b < 1e-13: break
        v = w / b
        for _ in range(2):
            for u in V: v = v - (u @ v) * u
        v /= np.linalg.norm(v); V.append(v); be.append(b); w = apply(v); al.append(v @ w); w = w - al[-1] * v - b * V[-2]
        T = np.diag(al) + np.diag(be, 1) + np.diag(be, -1); ev, evec = np.linalg.eigh(T); E, y = ev[0], evec[:, 0]
        if abs(np.linalg.norm(w) * y[-1]) < tol: break
    return E, sum(c * u for c, u in zip(y, V))
class Chain:
    def __init__(s, n, delta, rule):
        s.n, s.W, s.rule = n, mpo(delta), rule; s.q = np.array([1, 0]) if rule else np.array([0, 0])
        s.A, s.ql = [], [np.array([0])]
        for k in range(n):                               # start: up, down, up, down ...
            a = np.zeros((1, 2, 1)); a[0, k % 2, 0] = 1; s.A.append(a); s.ql.append(s.ql[-1] + s.q[k % 2])
        s.L = [None] * (n + 1); s.R = [None] * (n + 1); s.L[0] = np.zeros((1, 5, 1)); s.L[0][0, 4, 0] = 1
        s.R[n] = np.zeros((1, 5, 1)); s.R[n][0, 0, 0] = 1
        for k in range(n - 1, 1, -1): s.R[k] = grow_R(s.R[k + 1], s.A[k], s.W)
        s.cut = 0.0; s.biggest_problem = 0
    def _pair(s, k, chi, right):
        L, R, W = s.L[k], s.R[k + 2], s.W; th = np.tensordot(s.A[k], s.A[k + 1], axes=(2, 0)); l, r = th.shape[0], th.shape[3]
        M = (s.ql[k][:, None, None, None] + s.q[None, :, None, None] + s.q[None, None, :, None]) == s.ql[k + 2][None, None, None, :]
        def apply(v):
            x = np.zeros(th.shape); x[M] = v
            t = np.tensordot(L, x, axes=(2, 0)); t = np.tensordot(t, W, axes=([1, 2], [0, 3])); t = np.tensordot(t, W, axes=([3, 1], [0, 3]))
            return np.tensordot(t, R, axes=([1, 3], [2, 1]))[M]
        s.biggest_problem = max(s.biggest_problem, int(M.sum())); E, v = lanczos(apply, th[M]); th = np.zeros(th.shape); th[M] = v
        mat = th.reshape(l * 2, 2 * r); cr = (s.ql[k][:, None] + s.q[None, :]).ravel(); cc = (s.ql[k + 2][None, :] - s.q[:, None]).ravel(); parts = []
        for c in np.intersect1d(cr, cc):
            rows, cols = np.flatnonzero(cr == c), np.flatnonzero(cc == c); u, S, vh = np.linalg.svd(mat[np.ix_(rows, cols)], full_matrices=False)
            parts += [(S[j], c, rows, cols, u[:, j], vh[j]) for j in range(len(S))]
        parts.sort(key=lambda p: -p[0]); keep = [p for p in parts[:chi] if p[0] > 1e-12 * parts[0][0]]; m = len(keep)
        tot = sum(p[0] ** 2 for p in parts); w = sum(p[0] ** 2 for p in keep); s.cut = max(s.cut, 1 - w / tot)
        U = np.zeros((l * 2, m)); Vh = np.zeros((m, 2 * r)); S = np.array([p[0] for p in keep]) / np.sqrt(w)
        for j, p in enumerate(keep): U[p[2], j] = p[4]; Vh[j, p[3]] = p[5]
        s.ql[k + 1] = np.array([p[1] for p in keep])
        if right: s.A[k] = U.reshape(l, 2, m); s.A[k + 1] = (S[:, None] * Vh).reshape(m, 2, r); s.L[k + 1] = grow_L(L, s.A[k], W)
        else: s.A[k] = (U * S).reshape(l, 2, m); s.A[k + 1] = Vh.reshape(m, 2, r); s.R[k + 1] = grow_R(R, s.A[k + 1], W)
        return E
    def sweep(s, chi):
        s.cut = 0.0
        for k in range(s.n - 1): s._pair(k, chi, True)
        for k in range(s.n - 2, -1, -1): s._pair(k, chi, False)
    def energy(s):                                       # of the state as stored
        L = s.L[0]; N = np.ones((1, 1))
        for a in s.A: L = grow_L(L, a, s.W); N = np.einsum('ab,asc,bsd->cd', N, a, a)
        return L[0, 0, 0] / N[0, 0]
    def numbers(s): return sum(int(((s.ql[k][:, None, None] + s.q[None, :, None]) == s.ql[k + 1][None, None, :]).sum()) for k in range(s.n))
    def tables(s): return max(len(x) for x in s.ql)
    def ups(s):                                          # average number of up-magnets
        tot = 0.0
        for j in range(s.n):
            Lm = np.ones((1, 1)); 
            for k, a in enumerate(s.A): Lm = np.einsum('ab,asc,st,btd->cd', Lm, a, (Sz + .5 * I2) if k == j else I2, a)
            tot += Lm[0, 0]
        N = np.ones((1, 1))
        for a in s.A: N = np.einsum('ab,asc,bsd->cd', N, a, a)
        return tot / N[0, 0]
def exact_xx(n): e = np.cos(np.pi * np.arange(1, n + 1) / (n + 1)); return e[e < 0].sum()
def exact_full(n, delta):                                # the full list: lowest energy by Lanczos on all 2^n numbers
    import scipy.sparse.linalg as spl
    h = bond_h(delta).reshape(2, 2, 2, 2)
    def mv(v):
        v = v.reshape((2,) * n); out = np.zeros_like(v)
        for k in range(n - 1): out += np.moveaxis(np.tensordot(h, v, axes=([2, 3], [k, k + 1])), (0, 1), (k, k + 1))
        return out.reshape(-1)
    return spl.eigsh(spl.LinearOperator((2 ** n, 2 ** n), matvec=mv, dtype=float), k=1, which='SA', tol=1e-12)[0][0]
