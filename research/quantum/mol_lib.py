"""A purpose-built machine for a real molecule: a chain of hydrogen atoms.
Each atom gives one orbital; each orbital is two qubits (an up-electron seat and a down-electron seat), and the
two together are one 4-state unit (empty, down, up, both), laid along the chain. The molecule's full energy rule
(every electron's motion, its pull to every nucleus and its push on every other electron, from the standard
STO-6G description, PySCF) is turned into one table per qubit without dropping any term (numbers under 1e-13
count as zero), and the two tables of an atom are joined. Then the sweep solver finds the lowest-energy state,
with two conservation rules built into the tables: the number of up-electrons and the number of down-electrons
never change.
Why one unit per atom and not one table per qubit: with the rules built in, a pair of neighbouring qubit tables
can only use electron counts both its neighbours already carry, so a count dropped at a small table size never
came back and the solver stayed above the true answer (H6: +2.2e-3 at every table size). A pair of atom units
can bring a count back."""
import numpy as np, scipy.sparse as sp, time
from math import comb
from scipy.sparse.csgraph import maximum_bipartite_matching
I2 = np.eye(2); Zm = np.diag([1., -1.]); CR = np.array([[0, 0], [1, 0.]]); AN = CR.T.copy()

def integrals(natoms, R):
    """Hydrogen chain, spacing R (bohr). Returns numbers in atom-centred orthogonal orbitals, and the PySCF objects."""
    from pyscf import gto
    mol = gto.M(atom=[('H', (0, 0, i * R)) for i in range(natoms)], basis='sto-6g', unit='Bohr', verbose=0)
    S = mol.intor('int1e_ovlp'); w, v = np.linalg.eigh(S); X = v @ np.diag(w ** -.5) @ v.T
    h = X.T @ (mol.intor('int1e_kin') + mol.intor('int1e_nuc')) @ X
    eri = np.einsum('pqrs,pa,qb,rc,sd->abcd', mol.intor('int2e'), X, X, X, X, optimize=True)
    return h, eri, mol.energy_nuc(), mol

def references(h, eri, ecore, mol, do_fci=True):
    """Exact answer in this description (the full list) and the standard chemistry approximations."""
    from pyscf import fci, scf, cc
    K = len(h); out = {}
    if do_fci:
        f = fci.direct_spin1.FCI(); f.conv_tol = 1e-12; f.max_cycle = 400; out['exact'] = f.kernel(h, eri, K, (K // 2, K // 2), ecore=ecore)[0]
    mf = scf.RHF(mol); mf.conv_tol = 1e-11; mf.kernel(); out['hf'] = mf.e_tot
    try:
        c = cc.CCSD(mf); c.max_cycle = 200; c.kernel(); out['ccsd'] = c.e_tot if c.converged else None
        out['ccsd_t'] = c.e_tot + c.ccsd_t() if c.converged else None
    except Exception: out['ccsd'] = out['ccsd_t'] = None
    return out

class Alphabet:
    def __init__(s): s.keys = {}; s.mats = []
    def canon(s, M):
        flat = M.ravel(); nz = np.flatnonzero(np.abs(flat) > 1e-14)
        if len(nz) == 0: return None, 0.0
        c = flat[nz[0]]; key = tuple(np.round(flat / c, 12))
        if key not in s.keys: s.keys[key] = len(s.mats); s.mats.append(M / c)
        return s.keys[key], c

def strings(h, eri, ecore, tol=1e-13):
    """Every term of the energy rule as a string of one small operator per qubit (signs between electrons included)."""
    K = len(h); n = 2 * K; al = Alphabet(); IID = al.canon(I2)[0]; ZID = al.canon(Zm)[0]; cache = {}; out = {}
    def local(rel):
        if rel not in cache:
            M = I2
            for cmp_, dag in rel:
                if cmp_ == 0: M = M @ (CR if dag else AN)
                elif cmp_ > 0: M = M @ Zm
            cache[rel] = al.canon(M)
        return cache[rel]
    def add(coef, ops):
        s = []; prev = -1; c = coef
        for pos in sorted(set(i for i, _ in ops)):
            cnt = sum(1 for i, _ in ops if i >= pos); s += [ZID if cnt % 2 else IID] * (pos - prev - 1)
            oid, sc = local(tuple((0 if i == pos else (1 if i > pos else -1), d) for i, d in ops))
            if oid is None: return
            s.append(oid); c *= sc; prev = pos
        s += [IID] * (n - prev - 1); key = tuple(s); out[key] = out.get(key, 0.0) + c
    add(ecore, [])
    for p in range(K):
        for q in range(K):
            if abs(h[p, q]) > tol:
                for sg in (0, 1): add(h[p, q], [(2 * p + sg, 1), (2 * q + sg, 0)])
            for r in range(K):
                for t in range(K):
                    v = eri[p, q, r, t]
                    if abs(v) > tol:
                        for sg in (0, 1):
                            for ta in (0, 1): add(.5 * v, [(2 * p + sg, 1), (2 * r + ta, 1), (2 * t + ta, 0), (2 * q + sg, 0)])
    return {k: c for k, c in out.items() if abs(c) > tol}, al, n

def build_tables(terms, n, al):
    """One table per qubit that together reproduce every term exactly (a matrix product operator), kept sparse.
    At each cut the shared index is chosen as a smallest vertex cover of the 'left part - right part' graph."""
    keys = list(terms.keys()); coefs = [terms[k] for k in keys]; T = len(keys)
    suf = [0] * T; first = [None] * n; rest = [None] * n
    for k in range(n - 1, -1, -1):
        pair = {}; f = []; r_ = []; new = [0] * T
        for t in range(T):
            key = (keys[t][k], suf[t]); j = pair.get(key)
            if j is None: j = len(f); pair[key] = j; f.append(key[0]); r_.append(key[1])
            new[t] = j
        first[k], rest[k], suf = f, r_, new
    states = [dict(zip(suf, coefs))]; Ws = []; dims = [1]
    for k in range(n):
        f, r_ = first[k], rest[k]; rowid = {}; rows = []; colid = {}; cols = []; Er = []; Ec = []; Ew = []
        for i, d in enumerate(states):
            for sid, c in d.items():
                ru = (i, f[sid]); u = rowid.get(ru)
                if u is None: u = len(rows); rowid[ru] = u; rows.append(ru)
                v = colid.get(r_[sid])
                if v is None: v = len(cols); colid[r_[sid]] = v; cols.append(r_[sid])
                Er.append(u); Ec.append(v); Ew.append(c)
        nr, nc = len(rows), len(cols)
        match = maximum_bipartite_matching(sp.csr_matrix((np.ones(len(Er)), (Er, Ec)), shape=(nr, nc)), perm_type='column')
        adj = [[] for _ in range(nr)]
        for u, v in zip(Er, Ec): adj[u].append(v)
        row_of_col = [-1] * nc
        for u in range(nr):
            if match[u] >= 0: row_of_col[match[u]] = u
        Zr = [False] * nr; Zc = [False] * nc; stack = [u for u in range(nr) if match[u] < 0]
        for u in stack: Zr[u] = True
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if not Zc[v] and match[u] != v:
                    Zc[v] = True; w = row_of_col[v]
                    if w >= 0 and not Zr[w]: Zr[w] = True; stack.append(w)
        assert sum(not z for z in Zr) + sum(Zc) == int((match >= 0).sum())
        new_states = []; W = {}; rs = {}; cs = {}
        for u, v, c in zip(Er, Ec, Ew):
            i, o = rows[u]
            if not Zr[u]:                                # this left part keeps its own index
                j = rs.get(u)
                if j is None: j = len(new_states); rs[u] = j; new_states.append({}); W[(i, j)] = al.mats[o].copy()
                new_states[j][cols[v]] = c
            else:                                        # this right part gets an index; the left parts are summed into it
                j = cs.get(v)
                if j is None: j = len(new_states); cs[v] = j; new_states.append({cols[v]: 1.0})
                W[(i, j)] = W.get((i, j), 0) + c * al.mats[o]
        states = new_states; Ws.append(W); dims.append(len(states))
    last = {}
    for (i, j), M in Ws[-1].items(): last[(i, 0)] = last.get((i, 0), 0) + M * states[j][0]
    Ws[-1] = last; dims[-1] = 1
    return Ws, dims

def join_atoms(Ws, dims):
    """Join each atom's two qubit tables into one table for a 4-state unit (index 2*up + down)."""
    out = []
    for p in range(len(Ws) // 2):
        by = {}; W = {}
        for (b, j), M in Ws[2 * p + 1].items(): by.setdefault(b, []).append((j, M))
        for (i, b), M in Ws[2 * p].items():
            for j, M2 in by.get(b, []): W[(i, j)] = W.get((i, j), 0) + np.kron(M, M2)
        out.append(W)
    return out, dims[::2]

def to_sparse(Ws, dims, d):
    Mf, Mb = [], []
    for k, W in enumerate(Ws):
        r1, c1, v1, r2, c2, v2 = [], [], [], [], [], []
        for (a, b), M in W.items():
            for s, t in zip(*np.nonzero(np.abs(M) > 1e-15)):
                r1.append(b * d + s); c1.append(a * d + t); v1.append(M[s, t]); r2.append(a * d + s); c2.append(b * d + t); v2.append(M[s, t])
        Mf.append(sp.csr_matrix((v1, (r1, c1)), shape=(dims[k + 1] * d, dims[k] * d))); Mb.append(sp.csr_matrix((v2, (r2, c2)), shape=(dims[k] * d, dims[k + 1] * d)))
    return Mf, Mb

def dense_from_tables(Ws, dims):                         # only for checking at a few qubits
    n = len(Ws); cur = {0: np.ones((1, 1))}
    for k, W in enumerate(Ws):
        nxt = {}
        for (a, b), M in W.items():
            if a in cur: nxt[b] = nxt.get(b, 0) + np.kron(cur[a], M)
        cur = nxt
    return cur[0]
def dense_from_terms(terms, al):
    out = 0
    for key, c in terms.items():
        M = np.ones((1, 1))
        for o in key: M = np.kron(M, al.mats[o])
        out = out + c * M
    return out

def lanczos(apply, v0, kmax=40, tol=1e-11):
    v = v0 / np.linalg.norm(v0); V = [v]; w = apply(v); al = [v @ w]; be = []; w = w - al[0] * v; E, y = al[0], np.ones(1)
    for j in range(1, min(kmax, len(v0))):
        b = np.linalg.norm(w)
        if b < 1e-13: break
        v = w / b
        for _ in range(2):
            for u in V: v = v - (u @ v) * u
        v /= np.linalg.norm(v); V.append(v); be.append(b); w = apply(v); al.append(v @ w); w = w - al[-1] * v - b * V[-2]
        ev, evec = np.linalg.eigh(np.diag(al) + np.diag(be, 1) + np.diag(be, -1)); E, y = ev[0], evec[:, 0]
        if abs(np.linalg.norm(w) * y[-1]) < tol: break
    return E, sum(c * u for c, u in zip(y, V))

class Molecule:
    """Ws, dims: the qubit tables from build_tables. One 4-state unit per atom; `chi` caps the tables between atoms.
    Everything the solver keeps is stored in blocks, one per electron count, as the two rules allow."""
    def __init__(s, Ws, dims, natoms, win=2, seed=0, nelec=None):
        s.nel = nelec or (natoms // 2, natoms // 2); s.n = natoms; s.d = d = 4; Wa, s.dims = join_atoms(Ws, dims); s.Mf, s.Mb = to_sparse(Wa, s.dims, 4)
        s.q = [np.array([0, 1, 1000, 1001])] * s.n; q = s.q[0]; s.rng = np.random.default_rng(seed + 1000); DEAD = 10 ** 9
        s.Q = [np.zeros(1, dtype=np.int64)]              # the electron counts each index of the energy tables carries
        for k, W in enumerate(Wa):
            Qn = np.full(s.dims[k + 1], DEAD, dtype=np.int64)
            for (i, j), M in W.items():
                ss, tt = np.nonzero(np.abs(M) > 1e-15)
                if len(ss) == 0: continue
                dq = set((q[tt] - q[ss]).tolist()); assert len(dq) == 1; val = s.Q[k][i] + dq.pop(); assert Qn[j] in (DEAD, val); Qn[j] = val
            s.Q.append(Qn)
        assert s.Q[-1][0] == 0
        s.G = [{int(v): np.flatnonzero(Qk == v) for v in np.unique(Qk) if v != DEAD} for Qk in s.Q]; pos = [np.zeros(len(Qk), dtype=np.int64) for Qk in s.Q]
        for k, g in enumerate(s.G):
            for ix in g.values(): pos[k][ix] = np.arange(len(ix))
        s.fw, s.bw = [], []                              # each atom's energy table, cut up by electron count
        for k, W in enumerate(Wa):
            f, b = {}, {}
            for (i, j), M in W.items():
                for s_, t_ in zip(*np.nonzero(np.abs(M) > 1e-15)):
                    s_, t_ = int(s_), int(t_)
                    f.setdefault((int(s.Q[k][i]), s_, t_), []).append((pos[k + 1][j], pos[k][i], M[s_, t_])); b.setdefault((int(s.Q[k + 1][j]), s_, t_), []).append((pos[k][i], pos[k + 1][j], M[s_, t_]))
            fk, bk = {}, {}
            for (Qa, s_, t_), e in f.items():
                Qv = Qa + int(q[t_] - q[s_]); r_, c_, v_ = zip(*e); fk.setdefault(Qa, []).append((s_, t_, Qv, sp.csr_matrix((v_, (r_, c_)), shape=(len(s.G[k + 1][Qv]), len(s.G[k][Qa])))))
            for (Qb, s_, t_), e in b.items():
                Qv = Qb - int(q[t_] - q[s_]); r_, c_, v_ = zip(*e); bk.setdefault(Qb, []).append((s_, t_, Qv, sp.csr_matrix((v_, (r_, c_)), shape=(len(s.G[k][Qv]), len(s.G[k + 1][Qb])))))
            s.fw.append(fk); s.bw.append(bk)
        s._start(win, seed); tot = int(s.ql[s.n][0])
        s.L = [None] * (s.n + 1); s.R = [None] * (s.n + 1); s.L[0] = {(0, 0): np.ones((1, 1, 1))}; s.R[s.n] = {(tot, tot): np.ones((1, 1, 1))}
        for k in range(s.n - 1, 1, -1):
            cols, cs = s._cols(k); s.R[k] = s._close_R(s._half_R(k, s.R[k + 1], cols, cs), s.A[k].reshape(len(s.ql[k]), -1), cols, s.ql[k])
        s.cut = 0.0; s.matvecs = 0; s.check = False; s.tol = 1e-11; s.kmax = 40   # how exactly each pair is solved (the experiments used these)
    def _start(s, win, seed):
        """The start: a mix of every arrangement whose running counts of up- and down-electrons stay within `win`
        of an even spread, put in the solver's standard form count by count."""
        K = s.n; Nu, Nd = s.nel; d = s.d; rng = np.random.default_rng(seed); lab = []
        for k in range(K + 1):
            lab.append([u * 1000 + dn for u in range(min(k, Nu) + 1) for dn in range(min(k, Nd) + 1)
                        if Nu - u <= K - k and Nd - dn <= K - k and abs(u - Nu * k / K) <= win and abs(dn - Nd * k / K) <= win])
        for k in range(K): lab[k + 1] = [c for c in lab[k + 1] if any(c - a in s.q[k] for a in lab[k])]
        for k in range(K - 1, -1, -1): lab[k] = [a for a in lab[k] if any(c - a in s.q[k] for c in lab[k + 1])]
        s.ql = [np.array(x) for x in lab]; s.A = []
        for k in range(K):
            ok = (s.ql[k][:, None, None] + s.q[k][None, :, None]) == s.ql[k + 1][None, None, :]
            s.A.append(ok * (1 + .1 * rng.random(ok.shape)))
        for k in range(K - 1, 0, -1):
            A = s.A[k]; l, _, r = A.shape; mat = A.reshape(l, d * r); colc = (s.ql[k + 1][None, :] - s.q[k][:, None]).ravel(); rows_, labs, T = [], [], []
            for c in np.unique(s.ql[k]):
                rows, cols = np.flatnonzero(s.ql[k] == c), np.flatnonzero(colc == c)
                if len(cols) == 0: continue
                u, S, vh = np.linalg.svd(mat[np.ix_(rows, cols)], full_matrices=False)
                for j in np.flatnonzero(S > 1e-12 * S[0]):
                    row = np.zeros(d * r); row[cols] = vh[j]; rows_.append(row); labs.append(c); t = np.zeros(l); t[rows] = u[:, j] * S[j]; T.append(t)
            s.A[k] = np.array(rows_).reshape(-1, d, r); s.ql[k] = np.array(labs); s.A[k - 1] = np.tensordot(s.A[k - 1], np.array(T).T, axes=(2, 0))
        s.A[0] = s.A[0] / np.linalg.norm(s.A[0])
    def _rows(s, k):
        """For each electron count mu: the (left index, atom state) pairs that carry it, grouped by atom state so that
        every piece of a block is one plain slice; `sl[(mu, state)]` is that slice."""
        d = s.d; q = s.q[k]; parts = {}; rows, sl = {}, {}
        for a in np.unique(s.ql[k]):
            ix = np.flatnonzero(s.ql[k] == a)
            for s1 in range(d): parts.setdefault(int(a) + int(q[s1]), []).append((s1, ix * d + s1))
        for m, lst in parts.items():
            pos = 0
            for s1, arr in lst: sl[(m, s1)] = (pos, pos + len(arr)); pos += len(arr)
            rows[m] = np.concatenate([arr for _, arr in lst])
        return rows, sl
    def _cols(s, k):
        q = s.q[k]; r = len(s.ql[k + 1]); parts = {}; cols, sl = {}, {}
        for b in np.unique(s.ql[k + 1]):
            ix = np.flatnonzero(s.ql[k + 1] == b)
            for s2 in range(s.d): parts.setdefault(int(b) - int(q[s2]), []).append((s2, s2 * r + ix))
        for m, lst in parts.items():
            pos = 0
            for s2, arr in lst: sl[(m, s2)] = (pos, pos + len(arr)); pos += len(arr)
            cols[m] = np.concatenate([arr for _, arr in lst])
        return cols, sl
    def _half_L(s, k, L, rows, sl):
        """Everything left of atom k, joined with atom k's energy table: blocks (count out, count in) -> (out, table index, in)."""
        q = s.q[k]; out = {}
        for (al, be), Lb in L.items():
            na, nA, nb = Lb.shape; X2 = Lb.transpose(1, 0, 2).reshape(nA, na * nb)
            for s1, t1, Qv, Wm in s.fw[k].get(be - al, ()):
                mo, m = al + int(q[s1]), be + int(q[t1])
                if mo not in rows or m not in rows: continue
                blk = out.get((mo, m))
                if blk is None: blk = out[(mo, m)] = np.zeros((len(rows[mo]), Wm.shape[0], len(rows[m])))
                r0, r1 = sl[(mo, s1)]; c0, c1 = sl[(m, t1)]; blk[r0:r1, :, c0:c1] = (Wm @ X2).reshape(-1, na, nb).transpose(1, 0, 2)
        return out
    def _half_R(s, k, R, cols, sl):
        """Atom k's energy table joined with everything right of it."""
        q = s.q[k]; out = {}
        for (al, be), Rb in R.items():
            na, nB, nb = Rb.shape; X2 = Rb.transpose(1, 0, 2).reshape(nB, na * nb)
            for s2, t2, Qv, Wm in s.bw[k].get(be - al, ()):
                mo, m = al - int(q[s2]), be - int(q[t2])
                if mo not in cols or m not in cols: continue
                blk = out.get((mo, m))
                if blk is None: blk = out[(mo, m)] = np.zeros((len(cols[mo]), Wm.shape[0], len(cols[m])))
                r0, r1 = sl[(mo, s2)]; c0, c1 = sl[(m, t2)]; blk[r0:r1, :, c0:c1] = (Wm @ X2).reshape(-1, na, nb).transpose(1, 0, 2)
        return out
    def _close_L(s, half, U, rows, qnew):
        out = {}; j = {int(m): np.flatnonzero(qnew == m) for m in np.unique(qnew)}
        for (mo, m), la in half.items():
            if mo in j and m in j: out[(mo, m)] = np.tensordot(U[np.ix_(rows[mo], j[mo])].T, la, 1) @ U[np.ix_(rows[m], j[m])]
        return out
    def _close_R(s, half, Vh, cols, qnew):
        out = {}; j = {int(m): np.flatnonzero(qnew == m) for m in np.unique(qnew)}
        for (mo, m), rb in half.items():
            if mo in j and m in j: out[(mo, m)] = np.tensordot(Vh[np.ix_(j[mo], cols[mo])], rb, 1) @ Vh[np.ix_(j[m], cols[m])].T
        return out
    def _whole(s, blocks, ql, k):                         # a side table written out whole (only for the check)
        out = np.zeros((len(ql), s.dims[k], len(ql)))
        for (al, be), b in blocks.items(): out[np.ix_(np.flatnonzero(ql == al), s.G[k][be - al], np.flatnonzero(ql == be))] = b
        return out
    def _plain(s, k, x):
        """The pair's energy rule applied the plain way, on the whole block of numbers (kept as a check)."""
        d = s.d; L, R = s._whole(s.L[k], s.ql[k], k), s._whole(s.R[k + 2], s.ql[k + 2], k + 2); l, r = L.shape[0], R.shape[0]; w0, w1, w2 = s.dims[k], s.dims[k + 1], s.dims[k + 2]
        t = (L.reshape(l * w0, l) @ x.reshape(l, d * d * r)).reshape(l, w0, d, d, r)                          # lb a s1' s2' rk
        t = (s.Mf[k] @ t.transpose(1, 2, 0, 3, 4).reshape(w0 * d, l * d * r)).reshape(w1, d, l, d, r)        # c s1 lb s2' rk
        t = (s.Mf[k + 1] @ t.transpose(0, 3, 1, 2, 4).reshape(w1 * d, d * l * r)).reshape(w2, d, d, l, r)    # b s2 s1 lb rk
        return np.tensordot(t, R, axes=([0, 4], [1, 2])).transpose(2, 1, 0, 3).reshape(l * d, d * r)
    def _pair(s, k, chi, right, noise=0.0):
        """Two neighbouring atoms at once. The two rules split the pair's numbers into blocks, one per electron count
        on the table between the two atoms; every part of the energy rule moves a block to a block, so only those
        small products are done, and the split into two tables is done block by block."""
        d = s.d; l, r = len(s.ql[k]), len(s.ql[k + 2]); mat = np.tensordot(s.A[k], s.A[k + 1], axes=(2, 0)).reshape(l * d, d * r)
        (rows, rs), (cols, cs) = s._rows(k), s._cols(k + 1); mus = sorted(set(rows) & set(cols)); rows = {m: rows[m] for m in mus}; cols = {m: cols[m] for m in mus}
        off = {}; tot = 0
        for m in mus: off[m] = (tot, len(rows[m]), len(cols[m])); tot += len(rows[m]) * len(cols[m])
        hl, hr = s._half_L(k, s.L[k], rows, rs), s._half_R(k + 1, s.R[k + 2], cols, cs); blocks = []
        for (mo, m), la in hl.items():
            rb = hr.get((mo, m))
            if rb is None: continue
            keep = (np.abs(la).max(axis=(0, 2)) > 0) & (np.abs(rb).max(axis=(0, 2)) > 0)
            if keep.any(): blocks.append((off[m], off[mo], np.ascontiguousarray(la[:, keep].reshape(-1, la.shape[2])), np.ascontiguousarray(rb[:, keep].transpose(1, 2, 0).reshape(-1, rb.shape[0])), int(keep.sum())))
        def apply(v):
            s.matvecs += 1; y = np.zeros_like(v)
            for (a0, n, mm), (b0, n2, m2), LA, RB, nc in blocks:
                y[b0:b0 + n2 * m2] += ((LA @ v[a0:a0 + n * mm].reshape(n, mm)).reshape(n2, nc * mm) @ RB).ravel()
            if s.check:
                x = np.zeros((l * d, d * r))
                for m in mus: a0, n, mm = off[m]; x[np.ix_(rows[m], cols[m])] = v[a0:a0 + n * mm].reshape(n, mm)
                yp = s._plain(k, x); z = yp.copy()
                for m in mus: a0, n, mm = off[m]; assert np.abs(yp[np.ix_(rows[m], cols[m])].ravel() - y[a0:a0 + n * mm]).max() < 1e-11; z[np.ix_(rows[m], cols[m])] = 0
                assert np.abs(z).max() < 1e-11
            return y
        E, v = lanczos(apply, np.concatenate([mat[np.ix_(rows[m], cols[m])].ravel() for m in mus]), kmax=s.kmax, tol=s.tol)
        if noise: v = v + noise * s.rng.standard_normal(len(v)) / np.sqrt(len(v))
        parts = []
        for m in mus:
            a0, n, mm = off[m]; u, S, vh = np.linalg.svd(v[a0:a0 + n * mm].reshape(n, mm), full_matrices=False)
            parts += [(S[j], m, rows[m], cols[m], u[:, j], vh[j]) for j in range(len(S))]
        parts.sort(key=lambda p: -p[0]); keep = [p for p in parts[:chi] if p[0] > 1e-12 * parts[0][0]]; m = len(keep)
        tot = sum(p[0] ** 2 for p in parts); wgt = sum(p[0] ** 2 for p in keep); s.cut = max(s.cut, 1 - wgt / tot)
        U = np.zeros((l * d, m)); Vh = np.zeros((m, d * r)); S = np.array([p[0] for p in keep]) / np.sqrt(wgt)
        for j, p in enumerate(keep): U[p[2], j] = p[4]; Vh[j, p[3]] = p[5]
        s.ql[k + 1] = np.array([p[1] for p in keep])
        if right: s.A[k] = U.reshape(l, d, m); s.A[k + 1] = (S[:, None] * Vh).reshape(m, d, r); s.L[k + 1] = s._close_L(hl, U, rows, s.ql[k + 1])
        else: s.A[k] = (U * S).reshape(l, d, m); s.A[k + 1] = Vh.reshape(m, d, r); s.R[k + 1] = s._close_R(hr, Vh, cols, s.ql[k + 1])
        return E
    def sweep(s, chi, noise=0.0):
        s.cut = 0.0
        for k in range(s.n - 1): s._pair(k, chi, True, noise)
        for k in range(s.n - 2, -1, -1): E = s._pair(k, chi, False, noise)
        return E
    def energy(s):
        """The energy of the state as stored, recomputed from the tables alone (not taken from the solver's last step)."""
        L = s.L[0]; N = np.ones((1, 1))
        for k, a in enumerate(s.A):
            rows, rs = s._rows(k); L = s._close_L(s._half_L(k, L, rows, rs), a.reshape(-1, a.shape[2]), rows, s.ql[k + 1]); N = np.tensordot(np.tensordot(N, a, (0, 0)), a, ((0, 1), (0, 1)))   # in two steps: the one-step form cost the table size to the 4th power
        return next(iter(L.values()))[0, 0, 0] / N[0, 0]
    def numbers(s): return sum(int(((s.ql[k][:, None, None] + s.q[k][None, :, None]) == s.ql[k + 1][None, None, :]).sum()) for k in range(s.n))
    def numbers_plain(s): return sum(a.size for a in s.A)
    def table(s): return max(len(x) for x in s.ql)
def full_list(natoms): return comb(natoms, natoms // 2) ** 2
