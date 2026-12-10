"""The design plus a separate ledger for the 'easy' gates (H, S, CNOT).
State = C |phi>: C is a product of easy gates, kept only as a ledger of 2n rows of n small marks
(what C turns each Z and X into); |phi> is the table design. An easy gate only edits the ledger.
A hard gate (T) = a*I + b*Z; seen through the ledger, Z becomes a string P of single-qubit flips, so the
tables get a*phi + b*P*phi. If P flips a qubit of phi that is still untouched (|0>), that sum is again an
easy gate on a one-qubit change: it goes into the ledger and the tables do not grow at all."""
import numpy as np
A_T = np.exp(1j * np.pi / 8) * np.cos(np.pi / 8); B_T = -1j * np.exp(1j * np.pi / 8) * np.sin(np.pi / 8)
PAULI = {(0, 0): np.eye(2), (1, 0): np.array([[0, 1], [1, 0.]]), (0, 1): np.diag([1., -1]), (1, 1): np.array([[0, -1], [1, 0.]])}  # X^x Z^z
class Easy:
    def __init__(s, n, chi):
        s.n, s.chi = n, chi; s.x = np.zeros((2 * n, n), np.uint8); s.z = np.zeros((2 * n, n), np.uint8); s.ph = np.zeros(2 * n, int)
        s.z[np.arange(n), np.arange(n)] = 1; s.x[n + np.arange(n), np.arange(n)] = 1       # rows 0..n-1: Z images; n..2n-1: X images
        s.phi = [np.array([1, 0], complex).reshape(1, 2, 1) for _ in range(n)]; s.free = np.ones(n, bool)
        s.kept = 1.0; s.left = []; s.right = []; s.absorbed = 0; s.grown = 0
    def _mul(s, a, b, extra=0):                          # row a <- i^extra * row a * row b
        s.ph[a] = (s.ph[a] + s.ph[b] + 2 * int((s.z[a] & s.x[b]).sum()) + extra) % 4; s.x[a] ^= s.x[b]; s.z[a] ^= s.z[b]
    # --- an easy gate of the circuit: edit the ledger only
    def h(s, q):
        for arr in (s.x, s.z): arr[[q, s.n + q]] = arr[[s.n + q, q]]
        s.ph[[q, s.n + q]] = s.ph[[s.n + q, q]]; s.left.append(('h', q))
    def s_(s, q): s._mul(s.n + q, q, 3); s.left.append(('s', q))
    def cnot(s, c, t): s._mul(s.n + c, s.n + t); s._mul(t, c); s.left.append(('cx', c, t))
    # --- easy gates pushed under the ledger (C <- C*D): every row is re-read through D
    def _rh(s, k): s.ph[:] = (s.ph + 2 * (s.x[:, k] & s.z[:, k])) % 4; s.x[:, k], s.z[:, k] = s.z[:, k].copy(), s.x[:, k].copy(); s.right.append(('h', k))
    def _rs(s, k): s.ph[:] = (s.ph + 3 * s.x[:, k]) % 4; s.z[:, k] ^= s.x[:, k]; s.right.append(('s', k))
    def _rsd(s, k): s.ph[:] = (s.ph + s.x[:, k]) % 4; s.z[:, k] ^= s.x[:, k]; s.right.append(('sd', k))
    def _rcx(s, c, t): s.x[:, t] ^= s.x[:, c]; s.z[:, c] ^= s.z[:, t]; s.right.append(('cx', c, t))
    # --- a hard gate
    def t(s, q):
        x, z, ph = s.x[q].copy(), s.z[q].copy(), int(s.ph[q])
        cand = np.flatnonzero(s.free & (x == 1))
        if len(cand):
            j = int(cand[0]); rest = [k for k in np.flatnonzero(x | z) if k != j]; nY = sum(int(x[k] & z[k]) for k in rest)
            M = s.phi[j][:, 0, :]; s.phi[j] = np.stack([A_T * M, B_T * 1j ** ((ph + 3 * nY) % 4) * M], 1); s.free[j] = False; s.absorbed += 1
            for k in rest:                               # controlled-(X, Z or Y) from j onto k, as easy gates
                if x[k] and z[k]: s._rs(k); s._rcx(j, k); s._rsd(k)
                elif x[k]: s._rcx(j, k)
                else: s._rh(k); s._rcx(j, k); s._rh(k)
        else:
            s.phi = s._add(s.phi, A_T, s._apply(x, z, ph), B_T); s.grown += 1
    def _apply(s, x, z, ph):
        out = [np.einsum('st,atb->asb', PAULI[(int(x[k]), int(z[k]))], a) for k, a in enumerate(s.phi)]; out[0] = out[0] * 1j ** ph; return out
    def _add(s, a, ca, b, cb):
        n = s.n; out = []
        for k, (u, v) in enumerate(zip(a, b)):
            if k == 0: t = np.concatenate([ca * u, cb * v], 2)
            elif k == n - 1: t = np.concatenate([u, v], 0)
            else:
                t = np.zeros((u.shape[0] + v.shape[0], 2, u.shape[2] + v.shape[2]), complex); t[:u.shape[0], :, :u.shape[2]] = u; t[u.shape[0]:, :, u.shape[2]:] = v
            out.append(t)
        for k in range(n - 1, 0, -1):
            t = out[k]; q, r = np.linalg.qr(t.reshape(t.shape[0], -1).T); out[k] = q.T.reshape(-1, 2, t.shape[2]); out[k - 1] = np.tensordot(out[k - 1], r.T, 1)
        out[0] = out[0] / np.linalg.norm(out[0])
        for k in range(n - 1):
            t = out[k]; u, S, vh = np.linalg.svd(t.reshape(-1, t.shape[2]), full_matrices=False); m = max(1, min(s.chi, int((S > 1e-12 * S[0]).sum())))
            s.kept *= (S[:m] ** 2).sum() / (S ** 2).sum()
            out[k] = u[:, :m].reshape(t.shape[0], 2, m); out[k + 1] = np.tensordot(S[:m, None] * vh[:m] / np.sqrt((S[:m] ** 2).sum()), out[k + 1], 1)
        return out
    def expect_z(s, q):                                  # the average reading of qubit q
        b = s._apply(s.x[q], s.z[q], int(s.ph[q])); e = np.ones((1, 1), complex)
        for u, v in zip(s.phi, b): e = np.einsum('ab,asc,bsd->cd', e, u.conj(), v)
        return float(e[0, 0].real)
    def numbers(s): return sum(a.size for a in s.phi)
    def ledger_marks(s): return 2 * s.n * (2 * s.n + 2)
    def biggest(s): return max(a.shape[2] for a in s.phi)
    def full(s):                                         # only for checking at small n
        v = s.phi[0]
        for a in s.phi[1:]: v = np.tensordot(v, a, 1)
        v = v.reshape((2,) * s.n)
        for g in s.right[::-1]: v = gate_full(v, g)
        for g in s.left: v = gate_full(v, g)
        return v.reshape(-1)
G1 = {'h': np.array([[1, 1], [1, -1]]) / 2 ** .5, 's': np.diag([1, 1j]), 'sd': np.diag([1, -1j]), 't': np.diag([1, np.exp(1j * np.pi / 4)])}
def gate_full(v, g):
    if g[0] == 'cx':
        c, t = g[1], g[2]; v = v.copy(); idx = [slice(None)] * v.ndim; idx[c] = 1; sub = v[tuple(idx)]
        v[tuple(idx)] = np.flip(sub, axis=t - (t > c)); return v
    return np.moveaxis(np.tensordot(G1[g[0]], v, axes=(1, g[1])), 0, g[1])
def circuit(n, gates, hard, r):                          # random easy gates on neighbours, with `hard` T gates mixed in
    out = []
    for _ in range(gates):
        u = r.random(); q = int(r.integers(n))
        if u < .25: out.append(('h', q))
        elif u < .5: out.append(('s', q))
        else:
            c = int(r.integers(n - 1)); out.append(('cx', c, c + 1) if r.random() < .5 else ('cx', c + 1, c))
    for p in sorted(r.choice(gates, hard, replace=False), reverse=True) if hard else []: out.insert(int(p), ('t', int(r.integers(n))))
    return out
def run_easy(n, circ, chi):
    e = Easy(n, chi)
    for g in circ:
        if g[0] == 'h': e.h(g[1])
        elif g[0] == 's': e.s_(g[1])
        elif g[0] == 'cx': e.cnot(g[1], g[2])
        else: e.t(g[1])
    return e
