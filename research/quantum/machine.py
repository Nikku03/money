"""One machine. Machine(n, chi, ledger=True): easy gates go to the ledger, tables carry the rest.
Machine(n, chi, ledger=False): tables only (best when tangling is light and gates are general).
Gates: h, s, cnot, t, rz(angle). Readings: sample() (every qubit once, like a real run, with that reading's
exact chance) and expect_z(q). tidy=True: after a hard gate that made the tables grow, look for easy gates
on neighbouring pairs that untangle the tables, and move them into the ledger."""
import numpy as np, copy
from easy_lib import Easy, A_T, B_T, G1
from qc_lib import QC, CNOT
RC = np.eye(4)[[0, 3, 2, 1]]
LOC = [[], ['h'], ['s'], ['h', 's'], ['s', 'h'], ['h', 's', 'h']]
def _words():
    out = []
    for a in LOC:
        for b in LOC:
            pre = [(g, 0) for g in a] + [(g, 1) for g in b]
            out.append(pre + [('cx', 0, 1)]); out.append(pre + [('cx', 0, 1), ('cx', 1, 0)])
    return out
def _mat(word):
    U = np.eye(4, dtype=complex)
    for g in word:
        if g[0] == 'cx': M = CNOT if g[1] == 0 else RC
        else: M = np.kron(G1[g[0]], np.eye(2)) if g[1] == 0 else np.kron(np.eye(2), G1[g[0]])
        U = M @ U
    return U
WORDS = _words(); MATS = np.array([_mat(w) for w in WORDS])
def _ent(S): p = S ** 2; p = p[p > 1e-16] / p.sum(); return float(-(p * np.log(p)).sum())
class Ledger(Easy):
    def __init__(s, n, chi, tidy=False): super().__init__(n, chi); s.tidy = tidy; s.moved = 0
    def rot(s, q, a, b):                                 # the gate a*I + b*Z on qubit q
        x, z, ph = s.x[q].copy(), s.z[q].copy(), int(s.ph[q]); cand = np.flatnonzero(s.free & (x == 1))
        if len(cand):
            j = int(cand[0]); rest = [k for k in np.flatnonzero(x | z) if k != j]; nY = sum(int(x[k] & z[k]) for k in rest)
            M = s.phi[j][:, 0, :]; s.phi[j] = np.stack([a * M, b * 1j ** ((ph + 3 * nY) % 4) * M], 1); s.free[j] = False; s.absorbed += 1
            for k in rest:
                if x[k] and z[k]: s._rs(k); s._rcx(j, k); s._rsd(k)
                elif x[k]: s._rcx(j, k)
                else: s._rh(k); s._rcx(j, k); s._rh(k)
            return True
        s.grown += 1
        if not s.tidy: s.phi = s._add(s.phi, a, s._apply(x, z, ph), b); return False
        cap = s.chi; s.chi = 2 * cap; s.phi = s._add(s.phi, a, s._apply(x, z, ph), b); s.chi = cap
        if s.biggest() > 1: s._tidy(); s._squeeze()
        return False
    def t(s, q): s.rot(q, A_T, B_T)
    def rz(s, q, angle): s.rot(q, np.cos(angle / 2), -1j * np.sin(angle / 2))
    def _pair(s, k, to_left):                            # try every easy gate on tables k, k+1; keep the one that untangles most
        a, b = s.phi[k], s.phi[k + 1]; th = np.einsum('aub,bvc->auvc', a, b); l, r_ = a.shape[0], b.shape[2]
        if not (s.free[k] or s.free[k + 1]) and a.shape[2] > 1:
            cand = np.einsum('wstuv,auvc->wastc', MATS.reshape(-1, 2, 2, 2, 2), th).reshape(len(MATS), l * 2, 2 * r_)
            both = np.concatenate([th.reshape(1, l * 2, 2 * r_), cand]); ct = both.conj().transpose(0, 2, 1)
            pur = (np.abs(both @ ct if l <= r_ else ct @ both) ** 2).sum((1, 2)); best = int(np.argmax(pur[1:]))
            if pur[1 + best] > pur[0] * (1 + 1e-9):
                th = cand[best].reshape(l, 2, 2, r_); s.moved += 1
                for g in WORDS[best]:                    # phi <- D phi, so the ledger gets D's inverse on its right
                    if g[0] == 'cx': s._rcx(k + g[1], k + g[2])
                    elif g[0] == 'h': s._rh(k + g[1])
                    else: s._rsd(k + g[1])
        u, S, vh = np.linalg.svd(th.reshape(l * 2, -1), full_matrices=False); m = max(1, int((S > 1e-12 * S[0]).sum()))
        if to_left: s.phi[k] = (u[:, :m] * S[:m]).reshape(l, 2, m); s.phi[k + 1] = vh[:m].reshape(m, 2, r_)
        else: s.phi[k] = u[:, :m].reshape(l, 2, m); s.phi[k + 1] = (S[:m, None] * vh[:m]).reshape(m, 2, r_)
    def _squeeze(s):                                     # cut every table back to the limit, from the right
        for k in range(s.n - 1, 0, -1):
            t = s.phi[k]; u, S, vh = np.linalg.svd(t.reshape(t.shape[0], -1), full_matrices=False); m = max(1, min(s.chi, int((S > 1e-12 * S[0]).sum())))
            w = (S[:m] ** 2).sum(); s.kept *= w / (S ** 2).sum(); s.phi[k] = vh[:m].reshape(m, 2, t.shape[2])
            s.phi[k - 1] = np.tensordot(s.phi[k - 1], u[:, :m] * S[:m] / np.sqrt(w), 1)
    def _tidy(s):
        for k in range(s.n - 2, -1, -1): s._pair(k, True)
        for k in range(s.n - 1): s._pair(k, False)
    def measure(s, q):                                   # read qubit q now; returns (bit, chance of that bit)
        x, z, ph = s.x[q].copy(), s.z[q].copy(), int(s.ph[q])
        if len(np.flatnonzero(s.free & (x == 1))):
            sign = 1 if s.rng.random() < .5 else -1
            s.rot(q, 2 ** -.5, sign * 2 ** -.5); return (0 if sign == 1 else 1), .5
        e = s.expect_z(q); p0 = min(1, max(0, (1 + e) / 2)); bit = int(s.rng.random() >= p0); sign = 1 - 2 * bit
        s.phi = s._add(s.phi, .5, s._apply(x, z, ph), .5 * sign); return bit, (p0 if bit == 0 else 1 - p0)
    def sample(s, seed=0):
        c = copy.deepcopy(s); c.rng = np.random.default_rng(seed); c.tidy = False; bits, p = [], 1.0
        for q in range(s.n): b, pq = c.measure(q); bits.append(b); p *= pq
        return bits, p
class Tables(QC):
    def h(s, q): s.g1(G1['h'], q)
    def s_(s, q): s.g1(G1['s'], q)
    def t(s, q): s.g1(G1['t'], q)
    def rz(s, q, angle): s.g1(np.diag([np.exp(-1j * angle / 2), np.exp(1j * angle / 2)]), q)
    def cnot(s, c, t):
        assert abs(c - t) == 1, "tables-only mode: neighbours only"; s.g2(CNOT if c < t else RC, min(c, t))
    def expect_z(s, q): s.center(q); a = s.A[q]; return float(np.einsum('asb,s,asb->', a.conj(), [1, -1], a).real)
    def biggest(s): return max(s.tables())
def Machine(n, chi, ledger=True, tidy=False): return Ledger(n, chi, tidy) if ledger else Tables(n, chi)
def run(m, circ):
    for g in circ:
        if g[0] == 'h': m.h(g[1])
        elif g[0] == 's': m.s_(g[1])
        elif g[0] == 'cx': m.cnot(g[1], g[2])
        elif g[0] == 't': m.t(g[1])
        else: m.rz(g[1], g[2])
    return m
