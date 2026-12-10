"""Grover's search on the design: the two reflections are applied to the tables directly.
Measure: chance of reading the marked item after the textbook number of steps; numbers stored."""
import numpy as np, time
def prod(vecs): return [v.reshape(1, 2, 1).astype(complex) for v in vecs]
def overlap(a, b):
    e = np.ones((1, 1), complex)
    for x, y in zip(a, b): e = np.einsum('ab,asc,bsd->cd', e, x.conj(), y)
    return e[0, 0]
def add(a, ca, b, cb, chi):                              # ca*a + cb*b, then squeezed back to tables of chi
    n = len(a); out = []
    for k, (x, y) in enumerate(zip(a, b)):
        if k == 0: t = np.concatenate([ca * x, cb * y], 2)
        elif k == n - 1: t = np.concatenate([x, y], 0)
        else:
            t = np.zeros((x.shape[0] + y.shape[0], 2, x.shape[2] + y.shape[2]), complex)
            t[:x.shape[0], :, :x.shape[2]] = x; t[x.shape[0]:, :, x.shape[2]:] = y
        out.append(t)
    for k in range(n - 1, 0, -1):                        # tidy from the right
        t = out[k]; q, r = np.linalg.qr(t.reshape(t.shape[0], -1).T); out[k] = q.T.reshape(-1, 2, t.shape[2]); out[k - 1] = np.tensordot(out[k - 1], r.T, 1)
    for k in range(n - 1):                               # cut from the left
        t = out[k]; u, S, vh = np.linalg.svd(t.reshape(-1, t.shape[2]), full_matrices=False); m = max(1, min(chi, int((S > 1e-10 * S[0]).sum())))
        out[k] = u[:, :m].reshape(t.shape[0], 2, m); out[k + 1] = np.tensordot(S[:m, None] * vh[:m], out[k + 1], 1)
    return out
r = np.random.default_rng(0)
for n in (10, 20, 30):
    t0 = time.time(); m = r.integers(0, 2, n); M = prod([np.eye(2)[b] for b in m]); S = prod([np.ones(2) / 2 ** .5] * n)
    psi = [x.copy() for x in S]; steps = int(np.pi / 4 * 2 ** (n / 2)); big = 0
    for _ in range(steps):
        psi = add(psi, 1, M, -2 * overlap(M, psi), 2)    # oracle: flip the sign of the marked item
        psi = add(S, 2 * overlap(S, psi), psi, -1, 2)    # the diffusion step
        big = max(big, max(x.shape[2] for x in psi))
    p = abs(overlap(M, psi)) ** 2 / abs(overlap(psi, psi))
    print(f"Grover, {n} qubits: {2**n:,} items, {steps:,} steps, chance of the marked item {p:.6f}; numbers stored {sum(x.size for x in psi)} (full list {2**n:,}); largest table {big}; {time.time()-t0:.0f}s", flush=True)
