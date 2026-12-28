"""The one machine (2026-12-23): one front door for what experiments 1 to 46 tested piece by piece.

You write a program for any number of units: a turn (ry, any angle) or a sign flip (Z) on a unit, a link (cz)
between ANY two units, and the usual shorthands built from them (mix = H, flip = X, cnot). You give a memory
budget in numbers (8 bytes each). The machine picks the way, never holds more than the budget in its list or
its tables, and gives every answer with how far it may be off.

  the list     every number, exact. Chosen when 2^units fits the budget.
  the tables   experiment 46's assembly line: a line of small tables in a box of fixed side, the smallest
               weights dropped at every fitting, and a METER that multiplies the shares kept. The box is the
               largest side for which the tables fit the budget even while a far link is being made
               (8 x units x side^2 numbers). A link between far units is made exactly as two pieces run down
               the line (cz = |0><0| x I + |1><1| x Z) and then fitted back into the box.
  the cone     for a question about one unit when the tables cannot be trusted: only the steps that can reach
               that unit are kept (walking the program backwards) and run on the full list of the units they
               touch. Exact. Used when that list fits the budget.
  the walk     experiment 43's follow-the-question for the same case when the cone is too big: the question
               walked backwards as a budgeted list of strings, with the share of it kept.

Every answer carries `off`, a guide to how far the chance may be off, and `trusted` (off at or under the
tolerance, 0.1 unless set): 0 for the list and the cone; sqrt(1 - meter) for the tables, which is the most a
chance can be off if the meter is the true share of the answer (a tolerance of 0.1 is a meter of 0.99); and
half of sqrt(1 - kept) for the walk, which is a rule of thumb and no bound. These are guides, not error bars:
experiments 46 and 47 checked them where the truth is known (16 and 24 units); nothing can check them at 100.
Amplitudes are real (ry and cz keep them real), so everything here is real arithmetic. Not in this build: the
ledger for easy steps (`easy_lib.py`), meeting in the middle (`branch_run.py`, `grid_run.py`), and steps with
complex numbers. Nothing here is new to science (matrix product states with truncation, light cones, Pauli
propagation), and nothing runs on a real quantum computer: it is a simulation.
"""
import time, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee
from ask_run import Question, ONE


def _svd(M):
    try: return np.linalg.svd(M, full_matrices=False)
    except np.linalg.LinAlgError:
        import scipy.linalg; return scipy.linalg.svd(M, full_matrices=False, lapack_driver='gesvd')


class Tabs:
    """A line of small tables with a box and a meter. Positions, not units: the machine maps one to the other."""
    def __init__(s, n, box, eps=1e-14):
        s.n, s.box, s.eps = n, box, eps; s.A = [np.array([1.0, 0.0]).reshape(1, 2, 1) for _ in range(n)]; s.c = 0; s.meter = 1.0; s.peak = 2 * n; s.cuts = 0; s.side = 1
    def numbers(s): return sum(a.size for a in s.A)
    def centre(s, x):
        while s.c < x:
            a = s.A[s.c]; l, _, r = a.shape; q, R = np.linalg.qr(a.reshape(l * 2, r)); s.A[s.c] = q.reshape(l, 2, q.shape[1]); s.A[s.c + 1] = np.tensordot(R, s.A[s.c + 1], axes=(1, 0)); s.c += 1
        while s.c > x:
            a = s.A[s.c]; l, _, r = a.shape; q, R = np.linalg.qr(a.reshape(l, 2 * r).T); s.A[s.c] = q.T.reshape(q.shape[1], 2, r); s.A[s.c - 1] = np.tensordot(s.A[s.c - 1], R.T, axes=(2, 0)); s.c -= 1
    def one(s, p, M): s.A[p] = np.einsum('xy,lyr->lxr', M, s.A[p])
    def link(s, a, b):
        if a > b: a, b = b, a
        s.centre(a); A = s.A[a]; l, _, r = A.shape; new = np.zeros((l, 2, r, 2)); new[:, 0, :, 0] = A[:, 0, :]; new[:, 1, :, 1] = A[:, 1, :]; s.A[a] = new.reshape(l, 2, 2 * r)
        for j in range(a + 1, b):
            A = s.A[j]; l, _, r = A.shape; new = np.zeros((l, 2, 2, r, 2)); new[:, 0, :, :, 0] = A; new[:, 1, :, :, 1] = A; s.A[j] = new.reshape(l * 2, 2, r * 2)
        A = s.A[b]; l, _, r = A.shape; new = np.zeros((l, 2, 2, r)); new[:, 0] = A; new[:, 1] = A; new[:, 1, 1, :] *= -1; s.A[b] = new.reshape(l * 2, 2, r)
        s.peak = max(s.peak, s.numbers())
        for j in range(b, a, -1):
            A = s.A[j]; l, _, r = A.shape; q, R = np.linalg.qr(A.reshape(l, 2 * r).T); s.A[j] = q.T.reshape(q.shape[1], 2, r); s.A[j - 1] = np.tensordot(s.A[j - 1], R.T, axes=(2, 0))
        for j in range(a, b):
            A = s.A[j]; l, _, r = A.shape; u, sv, vh = _svd(A.reshape(l * 2, r)); w = sv ** 2; tot = w.sum(); tail = tot - np.cumsum(w); tail[-1] = 0.0
            m = min(int(np.argmax(tail <= s.eps * tot)) + 1, s.box); keep = float(w[:m].sum() / tot); s.meter *= keep; s.cuts += 1; s.side = max(s.side, m)
            s.A[j] = u[:, :m].reshape(l, 2, m); s.A[j + 1] = np.tensordot((sv[:m] / np.sqrt(keep))[:, None] * vh[:m], s.A[j + 1], axes=(1, 0))
        s.c = b
    def chance(s, p): s.centre(p); a = s.A[p]; return float((a[:, 1, :] ** 2).sum() / (a ** 2).sum())
    def dense(s):
        v = s.A[0].reshape(2, -1)
        for a in s.A[1:]: v = (v @ a.reshape(a.shape[0], -1)).reshape(-1, a.shape[2])
        return v.reshape(-1)
    def read(s, rng, shots):
        """Whole readings, one unit after another, each with its chance given the ones already read."""
        s.centre(0); V = np.ones((shots, 1)); out = np.zeros((shots, s.n), np.uint8)
        for j in range(s.n):
            T = np.einsum('sl,lxr->sxr', V, s.A[j]); p = (T ** 2).sum(2); p1 = p[:, 1] / p.sum(1); x = (rng.random(shots) < p1).astype(np.uint8); out[:, j] = x
            V = T[np.arange(shots), x, :]; V /= np.linalg.norm(V, axis=1, keepdims=True)
        return out


class Walk(Question):
    def sign(s, i): w, sh = i >> 6, np.uint64(i & 63); s.C[((s.X[:, w] >> sh) & ONE).astype(bool)] *= -1


def list_run(n, G, psi=None):
    if psi is None: psi = np.zeros(1 << n); psi[0] = 1.0
    psi = psi.reshape((2,) * n)
    for g in G:
        if g[0] == 't': c, w = np.cos(g[2] / 2), np.sin(g[2] / 2); a = np.moveaxis(psi, g[1], 0); a0 = a[0].copy(); a[0] = c * a0 - w * a[1]; a[1] *= c; a[1] += w * a0
        elif g[0] == 'z': np.moveaxis(psi, g[1], 0)[1] *= -1
        else: sl = [slice(None)] * n; sl[g[1]] = 1; sl[g[2]] = 1; psi[tuple(sl)] *= -1
    return psi.reshape(-1)


def cone(G, asked):
    """Walking the program backwards: the units that can reach the asked ones, and the steps that matter. The
    question starts as Z on the asked units; a turn can put an X where a unit already carries something; a link
    matters only where one of its two units can carry an X (it then leaves a Z on the other); a sign flip
    matters only where an X can be."""
    S = set(asked); X = set(); keep = []
    for g in reversed(G):
        if g[0] == 'l':
            if g[1] in X or g[2] in X: S.update((g[1], g[2])); keep.append(g)
        elif g[0] == 't':
            if g[1] in S: X.add(g[1]); keep.append(g)
        elif g[1] in X: keep.append(g)
    S = sorted(S); pos = {u: i for i, u in enumerate(S)}
    return S, [(g[0], pos[g[1]], g[2]) if g[0] == 't' else (g[0], pos[g[1]]) if g[0] == 'z' else (g[0], pos[g[1]], pos[g[2]]) for g in keep[::-1]]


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
        s.n, s.budget, s.tol = int(n), int(budget), float(tol); s.G = []; s.way = None; s.rng = np.random.default_rng(seed); s.peak = 0
    # ---- the program
    def turn(s, u, th): s.G.append(('t', int(u), float(th)))
    def sign(s, u): s.G.append(('z', int(u)))
    def link(s, a, b): assert a != b; s.G.append(('l', int(a), int(b)))
    def mix(s, u): s.sign(u); s.turn(u, np.pi / 2)        # H
    def flip(s, u): s.sign(u); s.turn(u, np.pi)           # X
    def cnot(s, c, t): s.mix(t); s.link(c, t); s.mix(t)
    def fits_list(s, k): return k <= 40 and (1 << k) <= s.budget
    # ---- running it
    def run(s, upto=None, force=None):
        """Runs the program (or goes on with it up to step `upto`). The way and the order of the units on the
        line are chosen once, from the whole program as written when it is first run."""
        t0 = time.time(); upto = len(s.G) if upto is None else upto
        if s.way is None:
            s.way = force or ('list' if s.fits_list(s.n) else 'tables'); s.done = 0; s.meter = 1.0; s.seconds = 0.0
            if s.way == 'list': s.psi = np.zeros(1 << s.n); s.psi[0] = 1.0; s.peak = s.psi.size; s.box = None
            else: s.box = max(1, int(np.sqrt(s.budget / (8 * s.n)))); s.pos = best_order(s.n, s.G); s.T = Tabs(s.n, s.box)
        g = s.G[s.done: upto]
        if s.way == 'list': s.psi = list_run(s.n, g, s.psi)
        else:
            T = s.T
            for h in g:
                if h[0] == 't': c, w = np.cos(h[2] / 2), np.sin(h[2] / 2); T.one(s.pos[h[1]], np.array([[c, -w], [w, c]]))
                elif h[0] == 'z': T.one(s.pos[h[1]], np.diag([1.0, -1.0]))
                else: T.link(s.pos[h[1]], s.pos[h[2]])
            s.meter = T.meter; s.peak = max(s.peak, T.peak, T.numbers())
        s.done = upto; s.seconds += time.time() - t0; return s
    # ---- asking it
    def chance(s, u):
        """The chance that unit u reads 1, the way it was found and how far it may be off."""
        if s.way is None: s.run()
        if s.way == 'list': p = np.moveaxis((s.psi ** 2).reshape((2,) * s.n), u, 0); return dict(chance=float(p[1].sum() / p.sum()), way='list', off=0.0, trusted=True)
        off = float(np.sqrt(max(0.0, 1 - s.meter))); tab = dict(chance=s.T.chance(s.pos[u]), way='tables', off=off, trusted=off <= s.tol, meter=s.meter)
        if tab['trusted']: return tab
        S, g = cone(s.G[: s.done], [u])
        if s.fits_list(len(S)):
            psi = list_run(len(S), g); p = np.moveaxis((psi ** 2).reshape((2,) * len(S)), S.index(u), 0); s.peak = max(s.peak, psi.size)
            return dict(chance=float(p[1].sum() / p.sum()), way='cone', off=0.0, trusted=True, units=len(S))
        W = (len(S) + 63) // 64; rows = max(100, s.budget // (8 * (2 * W + 1))); Q = Walk(len(S), [S.index(u)], rows)
        for h in reversed(g):
            if h[0] == 't': Q.turn(h[1], h[2])
            elif h[0] == 'z': Q.sign(h[1])
            else: Q.link(h[1], h[2])
            if Q.C.size > 2 * rows: Q.squeeze()
        Q.squeeze(); kept = Q.kept(); s.peak = max(s.peak, Q.rows * (2 * W + 1)); off = float(0.5 * np.sqrt(max(0.0, 1 - kept)))
        walk = dict(chance=float((1 - Q.answer()) / 2), way='walk', off=off, trusted=off <= s.tol, kept=kept, units=len(S), strings=int(Q.C.size))
        return walk if walk['off'] <= tab['off'] else tab
    def read(s, shots=1):
        """Whole readings (a row of 0s and 1s for the units, in the units' own order) and the meter."""
        if s.way is None: s.run()
        if s.way == 'list':
            p = s.psi ** 2; k = s.rng.choice(p.size, size=shots, p=p / p.sum()); out = ((k[:, None] >> (s.n - 1 - np.arange(s.n))[None, :]) & 1).astype(np.uint8)
            return out, 1.0
        return s.T.read(s.rng, shots)[:, s.pos], s.meter
