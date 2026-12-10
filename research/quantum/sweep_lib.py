"""Sweep training: one pair of neighbouring tables at a time is solved exactly (least squares against the
labels, with a small penalty lam), then split in two again; the split keeps only what the pair really
shares (up to chi_max), so every table finds its own size. Then move one step along and repeat."""
import numpy as np
def feats(X, d):
    f = np.stack([np.cos(np.pi / 2 * X), np.sin(np.pi / 2 * X)], -1)
    if d == 4: f = np.einsum('bki,bkj->bkij', f[:, 0::2], f[:, 1::2]).reshape(len(X), -1, 4)
    return f
def sweep_fit(P, Y, evals, chi_max, lam, sweeps=3, tol=1e-3, chi0=2, seed=0, log=None):
    """P (B,N,d) inputs, Y (B,C) one-hot. evals: list of (P, labels). Returns per half-sweep accuracies, sizes, numbers."""
    r = np.random.default_rng(seed); B, N, d = P.shape; C = Y.shape[1]; sets = [P] + [e[0] for e in evals]
    A = [None] * N; dims = [1] + [chi0] * (N - 1) + [1]
    for k in range(N): A[k] = np.eye(dims[k], dims[k + 1])[:, None, :].repeat(d, 1) / d ** .5 + .1 * r.normal(size=(dims[k], d, dims[k + 1]))
    L = [[None] * (N + 1) for _ in sets]; R = [[None] * (N + 1) for _ in sets]
    for s, Ps in enumerate(sets): L[s][0] = np.ones((len(Ps), 1)); R[s][N] = np.ones((len(Ps), 1))
    def push_R(k):                                       # environment of everything from neuron k rightwards
        out = [np.einsum('bs,asc,bc->ba', Ps[:, k], A[k], R[s][k + 1]) for s, Ps in enumerate(sets)]
        c = np.linalg.norm(out[0], axis=1).mean()
        for s in range(len(sets)): R[s][k] = out[s] / c
    def push_L(k):
        out = [np.einsum('ba,bs,asc->bc', L[s][k], Ps[:, k], A[k]) for s, Ps in enumerate(sets)]
        c = np.linalg.norm(out[0], axis=1).mean()
        for s in range(len(sets)): L[s][k + 1] = out[s] / c
    for k in range(N - 1, 1, -1): push_R(k)
    hist = []
    for sw in range(sweeps):
        for direction in (+1, -1):
            order = range(N - 1) if direction > 0 else range(N - 2, -1, -1)
            for j in order:
                F = [np.einsum('ba,bs,bt,bc->bastc', L[s][j], Ps[:, j], Ps[:, j + 1], R[s][j + 2]).reshape(len(Ps), -1) for s, Ps in enumerate(sets)]
                D = F[0].shape[1]
                if D <= B: W = np.linalg.solve(F[0].T @ F[0] + lam * np.eye(D), F[0].T @ Y)
                else: W = F[0].T @ np.linalg.solve(F[0] @ F[0].T + lam * np.eye(B), Y)
                T = W.reshape(L[0][j].shape[1], d, d, R[0][j + 2].shape[1], C); a, _, _, c, _ = T.shape
                if direction > 0: M = T.reshape(a * d, d * c * C)
                else: M = T.transpose(0, 1, 4, 2, 3).reshape(a * d * C, d * c)
                U, S, Vh = np.linalg.svd(M, full_matrices=False); k = max(1, min(chi_max, int((S > tol * S[0]).sum())))
                last = j == (N - 2 if direction > 0 else 0)
                if direction > 0: A[j] = U[:, :k].reshape(a, d, k); rest = (S[:k, None] * Vh[:k]).reshape(k, d, c, C)
                else: A[j + 1] = Vh[:k].reshape(k, d, c); rest = (U[:, :k] * S[:k]).reshape(a, d, C, k)
                if last:                                 # score the model as stored (after the split)
                    Tt = np.einsum('ask,ktcl->astcl', A[j], rest) if direction > 0 else np.einsum('aslk,ktc->astcl', rest, A[j + 1])
                    Wt = Tt.reshape(-1, C); acc = [float(((F[0] @ Wt).argmax(1) == Y.argmax(1)).mean())]
                    acc += [float(((F[s + 1] @ Wt).argmax(1) == e[1]).mean()) for s, e in enumerate(evals)]
                    sizes = [A[i].shape[2] for i in range(N - 1)]; sizes[j] = k
                    numbers = sum(A[i].size for i in range(N) if i not in (j, j + 1)) + (A[j].size if direction > 0 else A[j + 1].size) + rest.size
                    hist.append((acc, sizes, numbers))
                    if log: print(f"   sweep {sw + 1}{'a' if direction > 0 else 'b'}: {np.round(acc, 3)}  numbers {numbers}  table sizes {min(sizes)}-{max(sizes)}", flush=True)
                else:
                    push_L(j) if direction > 0 else push_R(j + 1)
    return hist
