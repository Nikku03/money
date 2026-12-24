"""The one machine, second build (2026-12-23): experiment 47's machine (`one_lib.py`, left as it ran) with the
four things it did not have. The person: "ok, build what is not yet built."

  1. Steps with complex numbers: `phase(u, phi)` (the gate diag(1, e^{i phi}); S and T are phase(pi/2) and
     phase(pi/4)), `rx`, `cphase` (a controlled phase, built from two cnots and three phases), `swap`, and the
     quantum Fourier transform `qft` / `iqft` as shorthands. With `turn` (ry) and `link` (cz) the set is
     universal. The list and the tables turn complex only when the program has a phase in it; the question,
     walked backwards, stays real (a phase mixes a unit's X and Y letters).
  2. Questions about two units: `pair(u, v)` gives the four joint chances (00, 01, 10, 11), the chance the two
     agree, and the tie (how far the joint chances are from independent), by the same ways as `chance`.
  3. Meeting in the middle: when the tables cannot be trusted at the end, the machine is run forward only to
     the step where the meter still allows half the tolerance, the question is walked BACKWARD through the
     rest as its own line of tables (one table a unit, picked by the unit's letter I, X, Z or Y; a link
     between any two units made exactly as four pieces run down the line, then fitted into its own box), and
     the two are joined in the middle. Each side carries part of the steps. (Experiment 44's MEET, now with
     links between any two units and with phases.)
  4. The walk (the question as a budgeted list of strings) now holds twice the strings for the same budget,
     squeezes them faster, and carries a second gauge beside the share kept: the change of its answer when run
     again with a quarter of the strings (experiment 43's A5 gauge). Its `off` is the larger of the two.

Every answer carries `off`, a guide to how far the chance may be off, `trusted` (off at or under the
tolerance, 0.1 unless set) and `way`: list (exact), tables (off = sqrt(1 - meter), a bound if the meter is
the true share), cone (exact; only the steps that can reach the asked units, run on the full list of the units
they touch), meet (off = the tables' guide at the split + half of sqrt(1 - the question's share kept), a rule
of thumb) or walk (off = the larger of half of sqrt(1 - kept) and twice the change between the two budgets, a
rule of thumb). A pair's `off` adds the guides of the three expectations it is made of. The machine never holds
more numbers than its budget in any one way (a complex number counts as one number). Nothing here is new to
science (matrix product states and operators, the mixed Schroedinger-Heisenberg picture, light cones, Pauli
propagation), and nothing runs on a real quantum computer: it is a simulation.
"""
import time, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee
from ask_run import Question, ONE

PAULI = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[1, 0], [0, -1]], [[0, -1j], [1j, 0]]])     # the letters I, X, Z, Y
XBIT = np.array([0, 1, 0, 1])
Z2 = np.diag([1.0, -1.0])
CZ_A, CZ_B = [np.diag([1.0, 0.0]), np.diag([0.0, 1.0])], [np.eye(2), Z2]                              # cz = |0><0| x I + |1><1| x Z


def _svd(M):
    try: return np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        import scipy.linalg; return scipy.linalg.svd(M, full_matrices=False, lapack_driver='gesvd')
def _ry(th): c, w = np.cos(th / 2), np.sin(th / 2); return np.array([[c, -w], [w, c]])
def _ph(phi): return np.diag([1.0, np.exp(1j * phi)])
def _qturn(th):
    """A question's letters back through a turn: X -> cos X + sin Z, Z -> cos Z - sin X; I and Y stay."""
    M = np.eye(4); c, w = np.cos(th), np.sin(th); M[1, 1] = c; M[1, 2] = -w; M[2, 1] = w; M[2, 2] = c; return M
def _qphase(phi):
    """Back through a phase: X -> cos X - sin Y, Y -> cos Y + sin X; I and Z stay."""
    M = np.eye(4); c, w = np.cos(phi), np.sin(phi); M[1, 1] = c; M[1, 3] = w; M[3, 1] = -w; M[3, 3] = c; return M
QSIGN = np.diag([1.0, -1.0, 1.0, -1.0])
def _qcz():
    """Back through a link, as four pieces: the piece k = (x of a, x of b) projects each unit on its x bit; where the
    other unit carries an X, the letter is multiplied by Z (I <-> Z, or X -> Y, Y -> -X, which carries the sign)."""
    swapIZ = np.zeros((4, 4)); swapIZ[0, 2] = swapIZ[2, 0] = swapIZ[1, 1] = swapIZ[3, 3] = 1.0
    swapXY = np.zeros((4, 4)); swapXY[3, 1] = 1.0; swapXY[1, 3] = -1.0; swapXY[0, 0] = swapXY[2, 2] = 1.0
    Ma, Mb = [], []
    for xa in (0, 1):
        for xb in (0, 1):
            Pa = np.diag((XBIT == xa).astype(float)); Pb = np.diag((XBIT == xb).astype(float))
            Ma.append(((swapXY if xa else swapIZ) if xb else np.eye(4)) @ Pa); Mb.append(((swapXY if xb else swapIZ) if xa else np.eye(4)) @ Pb)
    return Ma, Mb
QCZ_A, QCZ_B = _qcz()


class Line:
    """A line of small tables in a box, with a meter: the state (two values a unit) or a question (four letters a
    unit). Positions, not units: the machine maps one to the other. The state is rescaled after every fitting
    (renorm); a question is not, since its scale is the answer."""
    def __init__(s, n, d, box, start, dtype=float, renorm=True, eps=1e-14):
        s.n, s.d, s.box, s.eps, s.renorm = int(n), int(d), int(box), eps, renorm; s.A = []
        for p in range(n): a = np.zeros((1, d, 1), dtype); a[0, start[p], 0] = 1.0; s.A.append(a)
        s.c = 0; s.meter = 1.0; s.peak = d * n; s.cuts = 0; s.side = 1
    def numbers(s): return sum(a.size for a in s.A)
    def complex(s): s.A = [a.astype(complex) for a in s.A]
    def centre(s, x):
        while s.c < x:
            a = s.A[s.c]; l, _, r = a.shape; q, R = np.linalg.qr(a.reshape(l * s.d, r)); s.A[s.c] = q.reshape(l, s.d, q.shape[1]); s.A[s.c + 1] = np.tensordot(R, s.A[s.c + 1], axes=(1, 0)); s.c += 1
        while s.c > x:
            a = s.A[s.c]; l, _, r = a.shape; q, R = np.linalg.qr(a.reshape(l, s.d * r).T); s.A[s.c] = q.T.reshape(q.shape[1], s.d, r); s.A[s.c - 1] = np.tensordot(s.A[s.c - 1], R.T, axes=(2, 0)); s.c -= 1
    def one(s, p, M): s.A[p] = np.einsum('xy,lyr->lxr', M, s.A[p])
    def link(s, a, b, Ma, Mb):
        """sum_k Ma[k] (x) Mb[k] on positions a and b, made exactly as K pieces run down the line, then fitted back
        into the box: a QR sweep back from b, then a cut at every bond from a to b."""
        if a > b: a, b = b, a
        K = len(Ma); s.centre(a); A = s.A[a]; l, _, r = A.shape; new = np.zeros((l, s.d, r, K), A.dtype)
        for k in range(K): new[..., k] = np.einsum('xy,lyr->lxr', Ma[k], A)
        s.A[a] = new.reshape(l, s.d, r * K)
        for j in range(a + 1, b):
            A = s.A[j]; l, _, r = A.shape; new = np.zeros((l, K, s.d, r, K), A.dtype)
            for k in range(K): new[:, k, :, :, k] = A
            s.A[j] = new.reshape(l * K, s.d, r * K)
        A = s.A[b]; l, _, r = A.shape; new = np.zeros((l, K, s.d, r), A.dtype)
        for k in range(K): new[:, k] = np.einsum('xy,lyr->lxr', Mb[k], A)
        s.A[b] = new.reshape(l * K, s.d, r); s.peak = max(s.peak, s.numbers())
        for j in range(b, a, -1):
            A = s.A[j]; l, _, r = A.shape; q, R = np.linalg.qr(A.reshape(l, s.d * r).T); s.A[j] = q.T.reshape(q.shape[1], s.d, r); s.A[j - 1] = np.tensordot(s.A[j - 1], R.T, axes=(2, 0))
        for j in range(a, b):
            A = s.A[j]; l, _, r = A.shape; u, sv, vh = _svd(A.reshape(l * s.d, r)); w = sv ** 2; tot = w.sum(); tail = tot - np.cumsum(w); tail[-1] = 0.0
            m = min(int(np.argmax(tail <= s.eps * tot)) + 1, s.box); keep = float(w[:m].sum() / tot) if tot > 0 else 1.0; s.meter *= keep; s.cuts += 1; s.side = max(s.side, m)
            s.A[j] = u[:, :m].reshape(l, s.d, m); s.A[j + 1] = np.tensordot((sv[:m] / (np.sqrt(keep) if s.renorm else 1.0))[:, None] * vh[:m], s.A[j + 1], axes=(1, 0))
        s.c = b
    # ---- the state
    def chance(s, p): s.centre(p); a = np.abs(s.A[p]) ** 2; return float(a[:, 1, :].sum() / a.sum())
    def joint(s, pu, pv):
        """The four joint chances of positions pu and pv, J[x of pu, x of pv]."""
        if pu > pv: return s.joint(pv, pu).T
        s.centre(pu); A = s.A[pu]; L = np.einsum('lxr,lys->xyrs', A.conj(), A)
        for j in range(pu + 1, pv): B = s.A[j]; L = np.einsum('xyab,aut,bus->xyts', L, B.conj(), B)
        B = s.A[pv]; rho = np.einsum('xyab,avt,bwt->xvyw', L, B.conj(), B); J = np.real(np.einsum('xvxv->xv', rho)); return J / J.sum()
    def dense(s):
        v = s.A[0].reshape(s.d, -1)
        for a in s.A[1:]: v = (v @ a.reshape(a.shape[0], -1)).reshape(-1, a.shape[2])
        return v.reshape(-1)
    def read(s, rng, shots):
        """Whole readings, one unit after another, each with its chance given the ones already read."""
        s.centre(0); V = np.ones((shots, 1), s.A[0].dtype); out = np.zeros((shots, s.n), np.uint8)
        for j in range(s.n):
            T = np.einsum('sl,lxr->sxr', V, s.A[j]); p = (np.abs(T) ** 2).sum(2); p1 = p[:, 1] / p.sum(1); x = (rng.random(shots) < p1).astype(np.uint8); out[:, j] = x
            V = T[np.arange(shots), x, :]; V /= np.linalg.norm(V, axis=1, keepdims=True)
        return out
    # ---- a question
    def answer(s):
        """A question at the start, where every unit is 0: only strings of I and Z count."""
        v = np.ones((1, 1))
        for a in s.A: v = v @ (a[:, 0, :] + a[:, 2, :])
        return float(np.real(v[0, 0]))


def meet(F, Q):
    """<state| question |state>: the state's tables F and the question's tables Q on the same positions."""
    L = np.ones((1, 1, 1), complex)
    for j in range(F.n):
        A = F.A[j]; W = np.einsum('bpq,pxy->bxyq', Q.A[j], PAULI)
        L = np.einsum('abc,axr->bcxr', L, A.conj()); L = np.einsum('bcxr,bxyq->cryq', L, W); L = np.einsum('cryq,cys->rqs', L, A)
    return float(L[0, 0, 0].real)


class Walk(Question):
    """Experiment 43's list of strings with the two steps it lacked and a quicker squeeze."""
    def squeeze(s):
        """Equal strings are added together; then only the largest are kept. Rows are brought together by one mixed
        key; two rows are added only where their strings are equal, so a clash of keys costs a missed sum at most."""
        h = np.zeros(s.C.size, np.uint64)
        for j in range(s.W): h = (h ^ s.X[:, j]) * np.uint64(0x9E3779B97F4A7C15); h = (h ^ (h >> np.uint64(31)) ^ s.Z[:, j]) * np.uint64(0xC2B2AE3D27D4EB4F); h ^= h >> np.uint64(29)
        o = np.argsort(h, kind='stable'); X, Z, C = s.X[o], s.Z[o], s.C[o]
        new = np.ones(C.size, bool); new[1:] = (X[1:] != X[:-1]).any(1) | (Z[1:] != Z[:-1]).any(1); st = np.nonzero(new)[0]; C = np.add.reduceat(C, st); X, Z = X[st], Z[st]
        if C.size > s.budget: k = np.argpartition(-np.abs(C), s.budget - 1)[: s.budget]; X, Z, C = X[k], Z[k], C[k]
        s.X, s.Z, s.C = X, Z, C
    def sign(s, i): w, sh = i >> 6, np.uint64(i & 63); s.C[((s.X[:, w] >> sh) & ONE).astype(bool)] *= -1
    def phase(s, i, phi):
        """Back through a phase: X -> cos X - sin Y, Y -> cos Y + sin X; I and Z stay."""
        w, sh = i >> 6, np.uint64(i & 63); xi = (s.X[:, w] >> sh) & ONE; zi = (s.Z[:, w] >> sh) & ONE; idx = np.nonzero(xi)[0]
        if idx.size == 0: return
        nc = s.C[idx] * np.where(zi[idx] == ONE, np.sin(phi), -np.sin(phi)); s.C[idx] *= np.cos(phi); nz = s.Z[idx].copy(); nz[:, w] ^= ONE << sh
        s.X = np.concatenate([s.X, s.X[idx]]); s.Z = np.concatenate([s.Z, nz]); s.C = np.concatenate([s.C, nc]); s.rows = max(s.rows, s.C.size)


def list_run(n, G, psi=None):
    if psi is None: psi = np.zeros(1 << n, complex if any(g[0] == 'p' for g in G) else float); psi[0] = 1.0
    elif not np.iscomplexobj(psi) and any(g[0] == 'p' for g in G): psi = psi.astype(complex)
    psi = psi.reshape((2,) * n)
    for g in G:
        if g[0] == 't': c, w = np.cos(g[2] / 2), np.sin(g[2] / 2); a = np.moveaxis(psi, g[1], 0); a0 = a[0].copy(); a[0] = c * a0 - w * a[1]; a[1] *= c; a[1] += w * a0
        elif g[0] == 'p': np.moveaxis(psi, g[1], 0)[1] *= np.exp(1j * g[2])
        elif g[0] == 'z': np.moveaxis(psi, g[1], 0)[1] *= -1
        else: sl = [slice(None)] * n; sl[g[1]] = 1; sl[g[2]] = 1; psi[tuple(sl)] *= -1
    return psi.reshape(-1)


def cone(G, asked):
    """Walking the program backwards: the units that can reach the asked ones (sorted) and the steps that matter,
    in the units' own numbering. The question starts as Z on the asked units; a turn can put an X where a unit
    already carries something; a link matters only where one of its units can carry an X (it then leaves a Z on
    the other); a sign flip or a phase matters only where an X can be."""
    S = set(asked); X = set(); keep = []
    for g in reversed(G):
        if g[0] == 'l':
            if g[1] in X or g[2] in X: S.update((g[1], g[2])); keep.append(g)
        elif g[0] == 't':
            if g[1] in S: X.add(g[1]); keep.append(g)
        elif g[1] in X: keep.append(g)
    return sorted(S), keep[::-1]
def reindex(G, S):
    pos = {u: i for i, u in enumerate(S)}
    return [(g[0], pos[g[1]], pos[g[2]]) if g[0] == 'l' else (g[0], pos[g[1]]) + tuple(g[2:]) for g in G]
def joint_of(psi, n, i, j):
    pr = (np.abs(psi) ** 2).reshape((2,) * n); J = pr.sum(axis=tuple(k for k in range(n) if k not in (i, j)))
    return (J if i < j else J.T) / J.sum()


def best_order(n, G):
    """Where each unit sits on the line: the order that keeps linked units close (reverse Cuthill-McKee), or the
    order as given if that is no worse."""
    L = [(g[1], g[2]) for g in G if g[0] == 'l']
    if not L: return np.arange(n)
    a = np.array(L); M = coo_matrix((np.ones(len(L) * 2), (np.r_[a[:, 0], a[:, 1]], np.r_[a[:, 1], a[:, 0]])), shape=(n, n)).tocsr()
    perm = reverse_cuthill_mckee(M, symmetric_mode=True); pos = np.empty(n, int); pos[perm] = np.arange(n)
    span = lambda p: int(np.abs(p[a[:, 0]] - p[a[:, 1]]).sum())
    return pos if span(pos) < span(np.arange(n)) else np.arange(n)


class One:
    def __init__(s, n, budget=3_276_800, tol=0.1, seed=0):
        s.n, s.budget, s.tol = int(n), int(budget), float(tol); s.G = []; s.way = None; s.rng = np.random.default_rng(seed); s.peak = 0; s._fwd = None
    # ---- the program
    def turn(s, u, th): s.G.append(('t', int(u), float(th)))
    def phase(s, u, phi): s.G.append(('p', int(u), float(phi)))
    def sign(s, u): s.G.append(('z', int(u)))
    def link(s, a, b): assert a != b; s.G.append(('l', int(a), int(b)))
    def mix(s, u): s.sign(u); s.turn(u, np.pi / 2)                    # H
    def flip(s, u): s.sign(u); s.turn(u, np.pi)                       # X
    def s_gate(s, u): s.phase(u, np.pi / 2)
    def t_gate(s, u, dagger=False): s.phase(u, -np.pi / 4 if dagger else np.pi / 4)
    def rx(s, u, th): s.mix(u); s.phase(u, th); s.mix(u)              # up to a phase of the whole
    def cnot(s, c, t): s.mix(t); s.link(c, t); s.mix(t)
    def swap(s, a, b): s.cnot(a, b); s.cnot(b, a); s.cnot(a, b)
    def cphase(s, a, b, phi): s.cnot(a, b); s.phase(b, -phi / 2); s.cnot(a, b); s.phase(a, phi / 2); s.phase(b, phi / 2)
    def toffoli(s, a, b, t):
        """The standard build from H, T, T-dagger and cnots."""
        s.mix(t); s.cnot(b, t); s.t_gate(t, True); s.cnot(a, t); s.t_gate(t); s.cnot(b, t); s.t_gate(t, True); s.cnot(a, t); s.t_gate(b); s.t_gate(t); s.mix(t); s.cnot(a, b); s.t_gate(a); s.t_gate(b, True); s.cnot(a, b)
    def qft(s, units):
        m = len(units)
        for j in range(m):
            s.mix(units[j])
            for k in range(j + 1, m): s.cphase(units[k], units[j], np.pi / 2 ** (k - j))
        for j in range(m // 2): s.swap(units[j], units[m - 1 - j])
    def iqft(s, units):
        m = len(units)
        for j in range(m // 2): s.swap(units[j], units[m - 1 - j])
        for j in range(m - 1, -1, -1):
            for k in range(m - 1, j, -1): s.cphase(units[k], units[j], -np.pi / 2 ** (k - j))
            s.mix(units[j])
    def fits_list(s, k): return k <= 40 and (1 << k) <= s.budget
    # ---- running it
    def _apply(s, T, h):
        if h[0] == 't': T.one(s.pos[h[1]], _ry(h[2]))
        elif h[0] == 'p': T.one(s.pos[h[1]], _ph(h[2]))
        elif h[0] == 'z': T.one(s.pos[h[1]], Z2)
        else: T.link(s.pos[h[1]], s.pos[h[2]], CZ_A, CZ_B)
    def run(s, upto=None, force=None):
        """Runs the program (or goes on with it up to step `upto`). The way and the order of the units on the
        line are chosen once, from the whole program as written when it is first run."""
        t0 = time.time(); upto = len(s.G) if upto is None else upto
        if s.way is None:
            s.way = force or ('list' if s.fits_list(s.n) else 'tables'); s.done = 0; s.meter = 1.0; s.seconds = 0.0; s.meters = [1.0]; s.cplx = any(g[0] == 'p' for g in s.G)
            if s.way == 'list': s.psi = np.zeros(1 << s.n, complex if s.cplx else float); s.psi[0] = 1.0; s.peak = s.psi.size; s.box = None
            else: s.box = max(1, int(np.sqrt(s.budget / (8 * s.n)))); s.pos = best_order(s.n, s.G); s.T = Line(s.n, 2, s.box, [0] * s.n, complex if s.cplx else float)
        g = s.G[s.done: upto]
        if not s.cplx and any(h[0] == 'p' for h in g):
            s.cplx = True
            if s.way == 'list': s.psi = s.psi.astype(complex)
            else: s.T.complex()
        if s.way == 'list': s.psi = list_run(s.n, g, s.psi)
        else:
            for h in g: s._apply(s.T, h); s.meters.append(s.T.meter)
            s.meter = s.T.meter; s.peak = max(s.peak, s.T.peak, s.T.numbers())
        s.done = upto; s.seconds += time.time() - t0; return s
    def _forward(s, m):
        """A fresh run of the tables to step m (for meeting in the middle); kept for the next question."""
        if s._fwd is None or s._fwd[0] != m:
            F = Line(s.n, 2, s.box, [0] * s.n, complex if s.cplx else float)
            for h in s.G[:m]: s._apply(F, h)
            s._fwd = (m, F); s.peak = max(s.peak, F.peak)
        return s._fwd[1]
    # ---- the ways of answering about a few units (the average of their Z product, with a guide on the +-1 scale)
    def _meet(s, units, split=None):
        """`split` (a step number) is for tests; left out, the machine goes forward while its meter allows half the tolerance."""
        thr = 1 - (s.tol / 2) ** 2; m = max(i for i, v in enumerate(s.meters) if v >= thr) if split is None else int(split)
        back = s.G[m: s.done]; S, kept = cone(back, units); F = s._forward(m); fn = F.numbers()
        span = max([abs(s.pos[h[1]] - s.pos[h[2]]) - 1 for h in kept if h[0] == 'l'] + [1]); boxq = s.box
        while boxq > 1 and fn + 4 * s.n * boxq ** 2 + 64 * span * boxq ** 2 + 8 * s.box ** 2 * boxq > s.budget: boxq -= 1
        asked = {s.pos[u] for u in units}; Q = Line(s.n, 4, boxq, [2 if p in asked else 0 for p in range(s.n)], float, renorm=False)
        for h in reversed(kept):
            if h[0] == 't': Q.one(s.pos[h[1]], _qturn(h[2]))
            elif h[0] == 'p': Q.one(s.pos[h[1]], _qphase(h[2]))
            elif h[0] == 'z': Q.one(s.pos[h[1]], QSIGN)
            else: Q.link(s.pos[h[1]], s.pos[h[2]], QCZ_A, QCZ_B)
        v = meet(F, Q); kq = max(0.0, min(1.0, Q.meter)); s.peak = max(s.peak, fn + Q.peak, fn + Q.numbers() + 8 * s.box ** 2 * Q.side)
        return dict(value=v, off_z=2 * np.sqrt(max(0.0, 1 - s.meters[m])) + np.sqrt(1 - kq), split=(m, len(back)), fwd_meter=s.meters[m], kept=Q.meter, boxq=boxq, side=Q.side, units=len(S))
    def _walk1(s, S, kept, units, rows):
        pos = {u: i for i, u in enumerate(S)}; Q = Walk(len(S), [pos[u] for u in units], rows)
        for h in reversed(kept):
            if h[0] == 't': Q.turn(pos[h[1]], h[2])
            elif h[0] == 'p': Q.phase(pos[h[1]], h[2])
            elif h[0] == 'z': Q.sign(pos[h[1]])
            else: Q.link(pos[h[1]], pos[h[2]])
            if Q.C.size > 2 * rows: Q.squeeze()
        Q.squeeze(); return Q.answer(), Q.kept(), int(Q.C.size)
    def _walk(s, units):
        """Twice experiment 47's strings for the same budget (a row is 2W + 1 numbers and the list may reach four times
        its kept size between squeezes), run again with a quarter of them for the second gauge. A work limit keeps a
        deep walk from taking minutes: strings x turns in the cone stay under 50 million."""
        S, kept = cone(s.G[: s.done], units); W = (len(S) + 63) // 64; turns = sum(1 for h in kept if h[0] in 'tp'); rows = max(100, min(s.budget // (4 * (2 * W + 1)), 50_000_000 // max(1, turns)))
        v, k, strings = s._walk1(S, kept, units, rows); v4, _, _ = s._walk1(S, kept, units, max(100, rows // 4)); s.peak = max(s.peak, 4 * rows * (2 * W + 1))
        return dict(value=v, off_z=max(np.sqrt(max(0.0, 1 - k)), 2 * abs(v - v4)), kept=k, change=abs(v - v4), units=len(S), strings=strings)
    # ---- asking it
    def chance(s, u, force=None, split=None):
        """The chance that unit u reads 1, the way it was found and how far it may be off."""
        if s.way is None: s.run()
        if s.way == 'list': p = np.moveaxis(np.abs(s.psi.reshape((2,) * s.n)) ** 2, u, 0); return dict(chance=float(p[1].sum() / p.sum()), way='list', off=0.0, trusted=True)
        off = float(np.sqrt(max(0.0, 1 - s.meter))); tab = dict(chance=s.T.chance(s.pos[u]), way='tables', off=off, trusted=off <= s.tol, meter=s.meter)
        if force == 'tables' or (force is None and tab['trusted']): return tab
        cands = [tab] if force is None else []; S, kept = cone(s.G[: s.done], [u])
        if force == 'cone' or (force is None and s.fits_list(len(S))):
            psi = list_run(len(S), reindex(kept, S)); p = np.moveaxis(np.abs(psi.reshape((2,) * len(S))) ** 2, S.index(u), 0); s.peak = max(s.peak, psi.size)
            return dict(chance=float(p[1].sum() / p.sum()), way='cone', off=0.0, trusted=True, units=len(S))
        if force in (None, 'meet'):
            mt = s._meet([u], split); r = dict(chance=(1 - mt['value']) / 2, way='meet', off=mt['off_z'] / 2, trusted=mt['off_z'] / 2 <= s.tol, **{k: mt[k] for k in ('split', 'fwd_meter', 'kept', 'boxq', 'side', 'units')})
            if force == 'meet' or r['trusted']: return r
            cands.append(r)
        wk = s._walk([u]); r = dict(chance=(1 - wk['value']) / 2, way='walk', off=wk['off_z'] / 2, trusted=wk['off_z'] / 2 <= s.tol, **{k: wk[k] for k in ('kept', 'change', 'units', 'strings')})
        if force == 'walk' or r['trusted']: return r
        cands.append(r); return min(cands, key=lambda d: d['off'])
    def pair(s, u, v, force=None, split=None):
        """The four joint chances of units u and v (J[u's bit, v's bit]), the chance they agree, the tie (the chance
        of both 1 less what it would be if they were independent), and how far the chances may be off."""
        def pack(J, way, off, **more):
            J = np.asarray(J, float); pu, pv = J[1].sum(), J[:, 1].sum()
            return dict(joint=J, agree=float(J[0, 0] + J[1, 1]), tie=float(J[1, 1] - pu * pv), chance_u=float(pu), chance_v=float(pv), way=way, off=float(off), trusted=off <= s.tol, **more)
        def from_z(zu, zv, zuv): return np.array([[1 + zu + zv + zuv, 1 + zu - zv - zuv], [1 - zu + zv - zuv, 1 - zu - zv + zuv]]) / 4
        if s.way is None: s.run()
        if s.way == 'list': return pack(joint_of(s.psi, s.n, u, v), 'list', 0.0, units=s.n)
        off = float(np.sqrt(max(0.0, 1 - s.meter))); tab = pack(s.T.joint(s.pos[u], s.pos[v]), 'tables', off, meter=s.meter, units=s.n)
        if force == 'tables' or (force is None and tab['trusted']): return tab
        cands = [tab] if force is None else []; S, kept = cone(s.G[: s.done], [u, v])
        if force == 'cone' or (force is None and s.fits_list(len(S))):
            psi = list_run(len(S), reindex(kept, S)); s.peak = max(s.peak, psi.size); return pack(joint_of(psi, len(S), S.index(u), S.index(v)), 'cone', 0.0, units=len(S))
        if force in (None, 'meet'):
            a, b, c = s._meet([u], split), s._meet([v], split), s._meet([u, v], split); r = pack(from_z(a['value'], b['value'], c['value']), 'meet', (a['off_z'] + b['off_z'] + c['off_z']) / 4, split=c['split'], fwd_meter=c['fwd_meter'], kept=min(a['kept'], b['kept'], c['kept']), boxq=c['boxq'], units=len(S))
            if force == 'meet' or r['trusted']: return r
            cands.append(r)
        a, b, c = s._walk([u]), s._walk([v]), s._walk([u, v]); r = pack(from_z(a['value'], b['value'], c['value']), 'walk', (a['off_z'] + b['off_z'] + c['off_z']) / 4, kept=min(a['kept'], b['kept'], c['kept']), units=len(S), strings=max(a['strings'], b['strings'], c['strings']))
        if force == 'walk' or r['trusted']: return r
        cands.append(r); return min(cands, key=lambda d: d['off'])
    def read(s, shots=1):
        """Whole readings (a row of 0s and 1s for the units, in the units' own order) and the meter."""
        if s.way is None: s.run()
        if s.way == 'list':
            p = np.abs(s.psi) ** 2; k = s.rng.choice(p.size, size=shots, p=p / p.sum()); out = ((k[:, None] >> (s.n - 1 - np.arange(s.n))[None, :]) & 1).astype(np.uint8)
            return out, 1.0
        return s.T.read(s.rng, shots)[:, s.pos], s.meter
