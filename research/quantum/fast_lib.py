"""A faster solver: the same tables and rules as mol_lib.Molecule, three changes in how the work is done.
(1) The pair step's products (one per pair of blocks) run on all cores at once, each on one core; the blocks are
    independent, so the numbers are the same up to rounding. Set OMP_NUM_THREADS=1 so the cores are not shared twice.
(2) A one-orbital step (`sweep1`): the tables on both sides of one orbital are held fixed and only that orbital's
    numbers are solved for. It cannot enlarge a table or move room between electron counts, so it only polishes
    what a pair sweep has laid out, but each product is about six times smaller than the pair step's.
(3) A schedule built on that (`fast`): at each table size one shaken pair sweep solved loosely (it is there to lay
    the tables out, and its answer is cut and shaken straight after), then one-orbital sweeps to polish.
Not changed: the energy rule, the blocks, the order of the orbitals, the cut by largest weights, the shake.
(mol_lib.energy's norm was also put in two steps: as written it cost the table size to the fourth power and took
most of the reported time at tables of 256 and 512.)"""
import os; from concurrent.futures import ThreadPoolExecutor; from mol_lib import *
CORES = int(os.environ.get('FAST_CORES', os.cpu_count() or 1)); POOL = ThreadPoolExecutor(CORES)
class Fast(Molecule):
    def _solve(s, pairs, off, v0):
        """pairs: (offset of the block read, offset of the block written, left factor, right factor, table indices kept)."""
        pairs.sort(key=lambda b: -(b[2].size * b[0][2] + b[3].size * b[1][1]))
        def one(b, v): (a0, n, mm), (b0, n2, m2), LA, RB, nc = b; return (LA @ v[a0:a0 + n * mm].reshape(n, mm)).reshape(n2, nc * mm) @ RB
        def apply(v):
            s.matvecs += 1; y = np.zeros_like(v)
            for b, t in zip(pairs, POOL.map(lambda b: one(b, v), pairs)): b0, n2, m2 = b[1]; y[b0:b0 + n2 * m2] += t.ravel()
            return y
        return lanczos(apply, v0, kmax=s.kmax, tol=s.tol)
    @staticmethod
    def _factors(left, right, off):
        out = []
        for (mo, m), la in left.items():
            rb = right.get((mo, m))
            if rb is None or mo not in off or m not in off: continue
            keep = (np.abs(la).max(axis=(0, 2)) > 0) & (np.abs(rb).max(axis=(0, 2)) > 0)
            if keep.any(): out.append((off[m], off[mo], np.ascontiguousarray(la[:, keep].reshape(-1, la.shape[2])), np.ascontiguousarray(rb[:, keep].transpose(1, 2, 0).reshape(-1, rb.shape[0])), int(keep.sum())))
        return out
    def _pair(s, k, chi, right, noise=0.0):
        d = s.d; l, r = len(s.ql[k]), len(s.ql[k + 2]); mat = np.tensordot(s.A[k], s.A[k + 1], axes=(2, 0)).reshape(l * d, d * r)
        (rows, rs), (cols, cs) = s._rows(k), s._cols(k + 1); mus = sorted(set(rows) & set(cols)); rows = {m: rows[m] for m in mus}; cols = {m: cols[m] for m in mus}
        off = {}; tot = 0
        for m in mus: off[m] = (tot, len(rows[m]), len(cols[m])); tot += len(rows[m]) * len(cols[m])
        hl, hr = s._half_L(k, s.L[k], rows, rs), s._half_R(k + 1, s.R[k + 2], cols, cs)
        E, v = s._solve(s._factors(hl, hr, off), off, np.concatenate([mat[np.ix_(rows[m], cols[m])].ravel() for m in mus]))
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
    def _single(s, k, right):
        """One orbital with both side tables fixed. Going right, its numbers are a block (left table x its own state)
        by (right table) for each electron count on the table to its right; going left the mirror image. After the
        solve the block is split so the orbital's table is in the solver's standard form and the rest moves on."""
        d = s.d; A = s.A[k]; l, _, r = A.shape
        if right:
            mat = A.reshape(l * d, r); side, sl = s._rows(k); far = {int(m): np.flatnonzero(s.ql[k + 1] == m) for m in np.unique(s.ql[k + 1])}
        else:
            mat = A.reshape(l, d * r); side, sl = s._cols(k); far = {int(m): np.flatnonzero(s.ql[k] == m) for m in np.unique(s.ql[k])}
        mus = sorted(set(side) & set(far)); side = {m: side[m] for m in mus}; off = {}; tot = 0
        for m in mus:
            n, mm = (len(side[m]), len(far[m])) if right else (len(far[m]), len(side[m])); off[m] = (tot, n, mm); tot += n * mm
        if right: half = s._half_L(k, s.L[k], side, sl); pairs = s._factors(half, s.R[k + 1], off); v0 = [mat[np.ix_(side[m], far[m])].ravel() for m in mus]
        else: half = s._half_R(k, s.R[k + 1], side, sl); pairs = s._factors(s.L[k], half, off); v0 = [mat[np.ix_(far[m], side[m])].ravel() for m in mus]
        E, v = s._solve(pairs, off, np.concatenate(v0)); us, vs, labs = [], [], []
        for m in mus:
            a0, n, mm = off[m]; u, S, vh = np.linalg.svd(v[a0:a0 + n * mm].reshape(n, mm), full_matrices=False); ok = S > 1e-14
            for j in np.flatnonzero(ok): us.append((m, u[:, j] * (1.0 if right else S[j]))); vs.append((m, vh[j] * (S[j] if right else 1.0))); labs.append(m)
        new = len(labs)
        if right:
            U = np.zeros((l * d, new)); C = np.zeros((new, r))
            for j, ((m, u), (_, vh)) in enumerate(zip(us, vs)): U[side[m], j] = u; C[j, far[m]] = vh
            s.ql[k + 1] = np.array(labs); s.A[k] = U.reshape(l, d, new); s.A[k + 1] = np.tensordot(C, s.A[k + 1], 1); s.L[k + 1] = s._close_L(half, U, side, s.ql[k + 1])
        else:
            Vh = np.zeros((new, d * r)); C = np.zeros((l, new))
            for j, ((m, u), (_, vh)) in enumerate(zip(us, vs)): Vh[j, side[m]] = vh; C[far[m], j] = u
            s.ql[k] = np.array(labs); s.A[k] = Vh.reshape(new, d, r); s.A[k - 1] = np.tensordot(s.A[k - 1], C, 1); s.R[k] = s._close_R(half, Vh, side, s.ql[k])
        return E
    def sweep1(s):
        """One-orbital sweep: right over orbitals 0..n-2, then left over n-1..1. Starts and ends as a pair sweep does."""
        for k in range(s.n - 1): s._single(k, True)
        for k in range(s.n - 1, 0, -1): E = s._single(k, False)
        return E
def fast(m, chi, last, loose=5, polish=2):
    """One shaken pair sweep solved loosely (at most `loose` steps a pair), then `polish` one-orbital sweeps (one more at the last size)."""
    m.tol, m.kmax = 1e-5, loose; m.sweep(chi, noise=1e-3); m.tol, m.kmax = 1e-6, 14
    for _ in range(polish + (1 if last else 0)): m.sweep1()
