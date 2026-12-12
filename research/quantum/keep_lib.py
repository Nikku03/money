"""Can the 'ledger' trick keep the counting rules?  (experiment 15)

The published trick (Clifford-augmented matrix product states; for molecules arXiv 2506.16026 and 2606.12056):
besides the tables, keep a list of simple two-qubit gates that 'untangle' the state, and fold them into the
energy rule, which stays a list of Pauli strings of the same length. The June 2026 paper tries 20 kinds of gate
at every bond (the 720 two-qubit Clifford gates, counted up to what happens on each qubit alone afterwards) and
reports about the accuracy of twice the table size. Its cost: most of those gates break the two counting rules
(number of up and of down electrons), so the tables can no longer be stored in blocks. Its last page: 'Future
work needs to investigate the possibility of restoring U(1) symmetry, e.g., by only considering U(1) preserving
Clifford disentanglers.' This file is the tool for that test.

Everything here is the plain (no blocks) version on one table per qubit, as in the paper, so that the gate sets
can be compared in the same program:
  pauli_strings   the molecule's energy rule as Pauli strings (Jordan-Wigner, up/down seats interleaved)
  Gates           the 720 gates, their 20 kinds, and which of them keep the count
  Dense           tables + sweep solver + the untangling step + folding the gates into the energy rule
The steps follow the June 2026 paper's Figure 1(b): solve, untangle the solved state bond by bond (the gate that
gives the lowest Renyi-1/2 entropy), cut back to the table size, rewrite the energy rule, solve again, repeat."""
import numpy as np, scipy.sparse as sp, itertools, time
from mol_lib import strings, build_tables, to_sparse
PA = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1.]).astype(complex)]
RP = [np.eye(2), np.array([[0, 1.], [1, 0]]), np.array([[0, 1.], [-1, 0]]), np.diag([1., -1.])]      # I, X, iY, Z: all real

def pauli_strings(h, eri, ecore, tol=1e-12):
    """The energy rule as Pauli strings. Returns S (strings x qubits, entries 0..3 for I,X,Y,Z) and real weights."""
    terms, al, n = strings(h, eri, ecore)
    dec = [[(p, np.trace(PA[p] @ M) / 2) for p in range(4) if abs(np.trace(PA[p] @ M)) > 1e-14] for M in al.mats]
    out = {}
    for key, c in terms.items():
        base = bytearray(n); multi = []; c = complex(c)
        for k, o in enumerate(key):
            d = dec[o]
            if len(d) == 1: base[k] = d[0][0]; c *= d[0][1]
            else: multi.append((k, d))
        for combo in itertools.product(*[d for _, d in multi]):
            b = bytearray(base); cc = c
            for (k, _), (p, x) in zip(multi, combo): b[k] = p; cc *= x
            kb = bytes(b); out[kb] = out.get(kb, 0) + cc
    keys = [k for k, v in out.items() if abs(v) > tol]
    assert max(abs(out[k].imag) for k in keys) < 1e-10
    return np.frombuffer(b''.join(keys), dtype=np.uint8).reshape(len(keys), n).copy(), np.array([out[k].real for k in keys])

def apply_strings(S, c, psi):
    """The energy rule applied to a full list of 2^n numbers (only for checking, small n)."""
    n = S.shape[1]; idx = np.arange(len(psi)); out = np.zeros(len(psi), dtype=complex); w = 1 << np.arange(n - 1, -1, -1)
    for s, cc in zip(S, c):
        xm = int(((s == 1) | (s == 2)) @ w); zm = int(((s == 2) | (s == 3)) @ w); ny = int((s == 2).sum())
        par = np.zeros(len(psi), dtype=np.int64); t = idx & zm
        while t.any(): par ^= t & 1; t >>= 1
        out[idx ^ xm] += cc * (1j) ** ny * (1 - 2 * par) * psi
    return out

class Gates:
    """The two-qubit Clifford gates up to Pauli gates (720), sorted into kinds that act alike on the tangling
    across the bond (two gates are of one kind when they differ by a gate on each qubit alone, applied after)."""
    def __init__(s):
        H = np.array([[1, 1], [1, -1]]) / np.sqrt(2); Sg = np.diag([1, 1j]); I = np.eye(2)
        CN = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
        s.PP = [np.kron(PA[a], PA[b]) for a in range(4) for b in range(4)]; s.tabs = {}
        gens = [np.kron(H, I), np.kron(I, H), np.kron(Sg, I), np.kron(I, Sg), CN]
        s.U = [np.eye(4, dtype=complex)]; s.key = {s.action(s.U[0])[0]: 0}; todo = [0]
        while todo:
            i = todo.pop()
            for g in gens:
                V = g @ s.U[i]; k = s.action(V)[0]
                if k not in s.key: s.key[k] = len(s.U); s.U.append(V); todo.append(s.key[k])
        loc1 = [np.eye(2, dtype=complex)]; seen = {s.act1(loc1[0])}; todo = [0]
        while todo:
            i = todo.pop()
            for g in (H, Sg):
                V = g @ loc1[i]; k = s.act1(V)
                if k not in seen: seen.add(k); loc1.append(V); todo.append(len(loc1) - 1)
        s.local = [np.kron(a, b) for a in loc1 for b in loc1]
        s.kind_of = []; kinds = {}
        for U in s.U:
            k = min(s.action(Lc @ U)[0] for Lc in s.local); s.kind_of.append(kinds.setdefault(k, len(kinds)))
        s.nkinds = len(kinds)
        s.keeps = [s.keeps_count(U) for U in s.U]
        CZ = np.diag([1, 1, 1, -1]).astype(complex); SW = np.eye(4, dtype=complex)[[0, 2, 1, 3]]
        s.named = {'none': np.eye(4, dtype=complex), 'sign': CZ, 'swap': SW, 'fswap': SW @ CZ}
        s.kind_named = {nm: s.kind_of[s.key[s.action(U)[0]]] for nm, U in s.named.items()}
        s.rep = {}                                         # one gate per kind: the named one where there is one, else a real one if the kind has one
        for nm, k in s.kind_named.items(): s.rep[k] = s.named[nm]
        for U, k in zip(s.U, s.kind_of):
            if k in s.rep: continue
            for Lc in s.local:
                V = Lc @ U; ph = V.flat[np.flatnonzero(np.abs(V.ravel()) > 1e-9)[0]]; V = V / (ph / abs(ph))
                if np.abs(V.imag).max() < 1e-12: s.rep[k] = V.real.astype(complex); break
        for U, k in zip(s.U, s.kind_of): s.rep.setdefault(k, U)
        s.keep_kinds = sorted(set(k for k, kp in zip(s.kind_of, s.keeps) if kp))
    def action(s, U):
        """Where the gate sends each of the 16 Pauli pairs: (target pair, sign)."""
        tg = []; sg = []
        for P in s.PP:
            M = U @ P @ U.conj().T; ov = np.array([np.trace(Q @ M).real / 4 for Q in s.PP]); j = int(np.argmax(np.abs(ov)))
            assert abs(abs(ov[j]) - 1) < 1e-9
            tg.append(j); sg.append(int(np.sign(ov[j])))
        return tuple(tg), np.array(sg)
    def act1(s, V):
        out = []
        for P in PA[1:]:
            M = V @ P @ V.conj().T; ov = [abs(np.trace(Q @ M)) / 2 for Q in PA]; out.append(int(np.argmax(ov)))
        return tuple(out)
    def keeps_count(s, U):
        """True when the gate (up to Pauli gates) leaves 'how many of the two seats are taken' unchanged."""
        tg = s.action(U)[0]; return {tg[3 * 4 + 0], tg[0 * 4 + 3]} == {12, 3}              # Z on a seat goes to Z on a seat
    def table(s, U):
        key = U.tobytes()
        if key not in s.tabs: tg, sg = s.action(U); tg = np.array(tg); s.tabs[key] = ((tg // 4).astype(np.uint8), (tg % 4).astype(np.uint8), sg.astype(float))
        return s.tabs[key]
    def labelled(s, a, b):
        """Candidates at a bond whose two seats carry the labels a and b (one bit per kept yes/no rule; a rule is the
        product of Z over the seats that carry its bit). A kind is allowed when, after it, every kept rule is still a
        product of one-seat pieces that agree on each seat; the gate handed back is the member of the kind after which
        those pieces are Z again. Returns [(gate, new a, new b)], 'none' first."""
        if not hasattr(s, 'tg'):
            s.tg = {k: s.action(s.rep[k])[0] for k in range(s.nkinds)}; s.to_z = {}
            H = np.array([[1, 1], [1, -1]]) / np.sqrt(2); Sg = np.diag([1, 1j]); pool = [np.eye(2), H, Sg, H @ Sg, Sg @ H, H @ Sg @ H, H @ Sg.conj(), Sg @ H @ Sg]
            for sig in (1, 2, 3): s.to_z[sig] = next(V.astype(complex) for V in pool if s.act1(V)[sig - 1] == 3)
            s.lab_cache = {}
        bits = [i for i in range(max(a, b).bit_length()) if (a | b) >> i & 1]; pats = frozenset(((a >> i) & 1, (b >> i) & 1) for i in bits)
        if pats not in s.lab_cache:
            lst = []
            for k in [s.kind_named['none']] + [k for k in range(s.nkinds) if k != s.kind_named['none']]:
                tg = s.tg[k]; img = {(1, 0): divmod(tg[12], 4), (0, 1): divmod(tg[3], 4), (1, 1): divmod(tg[15], 4)}
                f1 = {img[p_][0] for p_ in pats} - {0}; f2 = {img[p_][1] for p_ in pats} - {0}
                if len(f1) > 1 or len(f2) > 1: continue
                V = np.kron(s.to_z[f1.pop()] if f1 else np.eye(2), s.to_z[f2.pop()] if f2 else np.eye(2)) @ s.rep[k]
                ph = V.flat[np.flatnonzero(np.abs(V.ravel()) > 1e-9)[0]]; V = V / (ph / abs(ph)); V = V.real.copy() if np.abs(V.imag).max() < 1e-12 else V
                lst.append((V, {p_: (int(img[p_][0] != 0), int(img[p_][1] != 0)) for p_ in pats}))
            s.lab_cache[pats] = lst
        out = []
        for V, mp in s.lab_cache[pats]:
            na = nb = 0
            for i in bits:
                x, y = mp[((a >> i) & 1, (b >> i) & 1)]; na |= x << i; nb |= y << i
            out.append((V, na, nb))
        return out
    def kinds(s, which):
        """The candidate gates of a set: 'none' first. Real gates are handed over as real arrays."""
        ks = {'plain': [s.kind_named['none']], 'reorder': [s.kind_named[x] for x in ('none', 'fswap')], 'keep': [s.kind_named[x] for x in ('none', 'sign', 'swap', 'fswap')],
              'all': [s.kind_named['none']] + [k for k in range(s.nkinds) if k != s.kind_named['none']]}[which]
        return [s.rep[k].real.copy() if np.abs(s.rep[k].imag).max() == 0 else s.rep[k] for k in ks]

def svd(a, full_matrices=True, compute_uv=True):
    """numpy's split of a table; if its fast routine gives up ('SVD did not converge', seen once in the nitrogen
    run at table size 32), the slower, sturdier routine is used. Same answer either way."""
    try: return np.linalg.svd(a, full_matrices=full_matrices, compute_uv=compute_uv)
    except np.linalg.LinAlgError:
        import scipy.linalg as sl
        return sl.svd(a, full_matrices=full_matrices, compute_uv=compute_uv, lapack_driver='gesvd')
def lanczos(apply, v0, kmax=16, tol=1e-7):
    v = v0 / np.linalg.norm(v0); V = [v]; w = apply(v); al = [np.vdot(v, w).real]; be = []; w = w - al[0] * v; E, y = al[0], np.ones(1)
    for j in range(1, min(kmax, len(v0))):
        b = np.linalg.norm(w)
        if b < 1e-12: break
        v = w / b
        for _ in range(2):
            for u in V: v = v - np.vdot(u, v) * u
        v /= np.linalg.norm(v); V.append(v); be.append(b); w = apply(v); al.append(np.vdot(v, w).real); w = w - al[-1] * v - b * V[-2]
        ev, evec = np.linalg.eigh(np.diag(al) + np.diag(be, 1) + np.diag(be, -1)); E, y = ev[0], evec[:, 0]
        if abs(np.linalg.norm(w) * y[-1]) < tol: break
    return E, sum(c * u for c, u in zip(y, V))

class Dense:
    """Tables with no blocks (one per qubit, size at most M), the sweep solver, and the gate list."""
    def __init__(s, S, c, M, seed=0):
        s.S0, s.c0 = S, c; s.S = S.copy(); s.c = c.copy(); s.n = n = S.shape[1]; s.M = M; s.gates = []; s.tol, s.kmax = 1e-7, 16; s.q = None
        rng = np.random.default_rng(seed); d = [min(2 ** k, 2 ** (n - k), M) for k in range(n + 1)]
        s.A = [rng.standard_normal((d[k], 2, d[k + 1])) for k in range(n)]
        for k in range(n - 1, 0, -1):
            a, _, b = s.A[k].shape; q, r = np.linalg.qr(s.A[k].reshape(a, 2 * b).T); s.A[k] = q.T.reshape(-1, 2, b); s.A[k - 1] = np.tensordot(s.A[k - 1], r.T, (2, 0))
        s.A[0] /= np.linalg.norm(s.A[0]); s.rule()
    def copy(s):
        t = object.__new__(Dense); t.__dict__.update(s.__dict__); t.S = s.S.copy(); t.c = s.c.copy(); t.A = [a.copy() for a in s.A]; t.gates = list(s.gates)
        t.L = list(s.L); t.R = list(s.R); t.q = None if s.q is None else list(s.q); return t
    def rule(s):
        """(Re)write the energy rule as one table per qubit, exactly, and rebuild the side tables (centre at qubit 0)."""
        ny = (s.S == 2).sum(1); co = s.c * (-1j) ** ny; cplx = np.abs(co.imag).max() > 0
        if not cplx: co = co.real
        class Al: mats = RP
        Ws, dims = build_tables({bytes(k): v for k, v in zip(s.S, co)}, s.n, Al); s.w = dims; s.Mf, s.Mb = to_sparse(Ws, dims, 2)
        if cplx or any(np.iscomplexobj(a) for a in s.A): s.A = [a.astype(complex) for a in s.A]
        s.envs()
    def envs(s):
        s.L = [None] * (s.n + 1); s.R = [None] * (s.n + 1); s.L[0] = np.ones((1, 1, 1)); s.R[s.n] = np.ones((1, 1, 1))
        for k in range(s.n - 1, 0, -1): s.R[k] = s.right(k)
    def cut_to(s, M):
        """Cut the tables down to size M (the centre starts and ends at qubit 0) and rebuild the side tables."""
        s.M = M
        for right in (True, False):
            for k in (range(s.n - 1) if right else range(s.n - 2, -1, -1)):
                s.A[k], s.A[k + 1], _ = s.split(np.tensordot(s.A[k], s.A[k + 1], (2, 0)), right, M)
        s.envs()
    def left(s, k):                                         # side table of everything up to and including qubit k
        L, A = s.L[k], s.A[k]; a1, w, a = L.shape; a2 = A.shape[2]
        T = np.tensordot(L, A, (2, 0)).transpose(1, 2, 0, 3).reshape(w * 2, a1 * a2); T = (s.Mf[k] @ T).reshape(-1, 2, a1, a2)
        return np.tensordot(A.conj(), T, ([0, 1], [2, 1]))
    def right(s, k):                                        # side table of everything from qubit k on
        R, B = s.R[k + 1], s.A[k]; b1, w, b2 = R.shape; b = B.shape[0]
        T = np.tensordot(B, R, (2, 2)).transpose(3, 1, 0, 2).reshape(w * 2, b * b1); T = (s.Mb[k] @ T).reshape(-1, 2, b, b1)
        return np.tensordot(B.conj(), T, ([1, 2], [1, 3]))
    def apply(s, k, x, shp):
        L, R = s.L[k], s.R[k + 2]; ml, _, _, mr = shp; wl = L.shape[1]; wr = R.shape[1]
        T = np.tensordot(L, x.reshape(shp), (2, 0)).transpose(1, 2, 0, 3, 4).reshape(wl * 2, ml * 2 * mr)
        T = (s.Mf[k] @ T).reshape(-1, 2, ml, 2, mr).transpose(0, 3, 2, 1, 4); wm = T.shape[0]
        T = (s.Mf[k + 1] @ T.reshape(wm * 2, ml * 2 * mr)).reshape(wr, 2, ml, 2, mr).transpose(2, 3, 1, 0, 4).reshape(ml * 4, wr * mr)
        return (T @ R.transpose(1, 2, 0).reshape(wr * mr, mr)).ravel()
    def split(s, th, right, M):
        ml, _, _, mr = th.shape; U, sv, Vh = svd(th.reshape(ml * 2, 2 * mr), full_matrices=False); m = min(M, int((sv > 1e-14 * sv[0]).sum()))
        cut = float((sv[m:] ** 2).sum() / (sv ** 2).sum()); U, sv, Vh = U[:, :m], sv[:m] / np.linalg.norm(sv[:m]), Vh[:m]
        return (U.reshape(ml, 2, m), (sv[:, None] * Vh).reshape(m, 2, mr), cut) if right else ((U * sv).reshape(ml, 2, m), Vh.reshape(m, 2, mr), cut)
    def sweep(s):
        E = None; s.cut = 0.0
        for right in (True, False):
            for k in (range(s.n - 1) if right else range(s.n - 2, -1, -1)):
                th = np.tensordot(s.A[k], s.A[k + 1], (2, 0)); shp = th.shape
                E, v = lanczos(lambda x: s.apply(k, x, shp), th.ravel(), s.kmax, s.tol)
                s.A[k], s.A[k + 1], cut = s.split(v.reshape(shp), right, s.M); s.cut = max(s.cut, cut)
                if right: s.L[k + 1] = s.left(k)
                else: s.R[k + 1] = s.right(k + 1)
        return E
    def solve(s, most=30, stop=1e-9, least=2):
        Es = []
        for i in range(most):
            Es.append(s.sweep())
            if i + 1 >= least and abs(Es[-1] - Es[-2]) < stop: break
        s.sweeps = len(Es); return Es[-1]
    @staticmethod
    def half(sv): p = sv / np.linalg.norm(sv); return 2 * np.log(p.sum())          # Renyi-1/2 entropy of a bond
    def untangle(s, cands, rounds=6, gain=1e-9, room=1):
        """Bond by bond, try each gate of `cands` on the solved state, keep the one with the lowest entropy, cut back
        to the table size. Returns how many gates were put on the list. The centre starts and ends at qubit 0."""
        put = 0
        for _ in range(rounds):
            new = 0
            for right in (True, False):
                for k in (range(s.n - 1) if right else range(s.n - 2, -1, -1)):
                    th = np.tensordot(s.A[k], s.A[k + 1], (2, 0)); ml, _, _, mr = th.shape; th = th.reshape(ml, 4, mr); best = None
                    here = cands if s.q is None else GATES.labelled(s.q[k], s.q[k + 1])
                    for g, U in enumerate(here):
                        if s.q is not None: U = U[0]
                        t2 = th if g == 0 else np.einsum('ij,ajb->aib', U, th)
                        e = s.half(svd(t2.reshape(ml * 2, 2 * mr), compute_uv=False))
                        if best is None or e < best[0] - gain: best = (e, g, t2)
                    if best[1] and s.q is None: s.gates.append((k, cands[best[1]])); new += 1
                    elif best[1]: s.gates.append((k, here[best[1]][0])); s.q[k], s.q[k + 1] = here[best[1]][1:]; new += 1
                    s.A[k], s.A[k + 1], _ = s.split(best[2].reshape(ml, 2, 2, mr), right, s.M * room)
            put += new
            if not new: break
        if room > 1: M = s.M; s.cut_to(M)
        return put
    def fold(s, done):
        """Fold the gates put on the list since position `done` into the energy rule (still the same number of strings)."""
        for k, U in s.gates[done:]:
            ta, tb, sg = GATES.table(U); idx = s.S[:, k].astype(int) * 4 + s.S[:, k + 1]; s.S[:, k], s.S[:, k + 1] = ta[idx], tb[idx]; s.c = s.c * sg[idx]
        s.rule()
    def entropy(s):
        """Largest Renyi-1/2 entropy over the bonds (centre at qubit 0 before and after)."""
        A = [a.copy() for a in s.A]; top = 0.0
        for k in range(s.n - 1):
            th = np.tensordot(A[k], A[k + 1], (2, 0)); ml, _, _, mr = th.shape; U, sv, Vh = svd(th.reshape(ml * 2, 2 * mr), full_matrices=False)
            top = max(top, s.half(sv)); A[k + 1] = (sv[:, None] * Vh).reshape(-1, 2, mr)
        return top
    def full(s):
        """The state as a full list of 2^n numbers in the ORIGINAL description (gates undone). Only for checking."""
        v = np.ones((1, 1), dtype=complex)
        for a in s.A: v = np.tensordot(v, a, (v.ndim - 1, 0)).reshape(-1, a.shape[2])
        v = v.reshape([2] * s.n)
        for k, U in reversed(s.gates):
            v = np.moveaxis(np.tensordot(U.conj().T.reshape(2, 2, 2, 2), v, ([2, 3], [k, k + 1])), [0, 1], [k, k + 1])
        return v.ravel()
    def numbers(s): return sum(a.size for a in s.A)
    def rules_hold(s):
        """True when every string of the (folded) energy rule commutes with every kept yes/no rule (exact, by counting)."""
        q = np.array(s.q); xy = (s.S == 1) | (s.S == 2)
        return all(not (xy[:, (q >> i & 1) == 1].sum(1) % 2).any() for i in range(int(q.max()).bit_length()))
    def blocks(s, small=1e-7):
        """What storing the tables in blocks of the kept yes/no rules would take. At every bond the directions the
        solved state really uses (weight above `small` of the largest) are sorted by their values of the rules; a block
        machine stores only the pieces that join matching values. Returns (numbers with blocks, numbers without blocks
        for the same directions, how far the rules are from exactly +1/-1 on those directions)."""
        A = [a.copy() for a in s.A]; nb = int(max(s.q)).bit_length(); E = [np.ones((1, 1))] * nb; sec = [{0: 1}]; off = 0.0
        for k in range(s.n - 1):
            a, _, b = A[k].shape; Q, R = np.linalg.qr(A[k].reshape(a * 2, b)); A[k] = Q.reshape(a, 2, -1); A[k + 1] = np.tensordot(R, A[k + 1], (1, 0))
            E = [sum((1 - 2 * (x * (s.q[k] >> i & 1))) * A[k][:, x, :].conj().T @ E[i] @ A[k][:, x, :] for x in (0, 1)) for i in range(nb)]
            U, sv, _ = svd(R); U = U[:, :len(sv)][:, sv > small * sv[0]]; Es = [U.conj().T @ e @ U for e in E]
            rng = np.random.default_rng(0); w, v = np.linalg.eigh(sum(r * (e + e.conj().T) / 2 for r, e in zip(rng.standard_normal(nb), Es))); d = {}
            for j in range(v.shape[1]):
                vals = [np.vdot(v[:, j], e @ v[:, j]).real for e in Es]; off = max(off, max(abs(abs(x) - 1) for x in vals))
                key = sum((x < 0) << i for i, x in enumerate(vals)); d[key] = d.get(key, 0) + 1
            sec.append(d)
        last = A[-1]; tot = np.vdot(last.ravel(), last.ravel()).real
        end = sum((sum((1 - 2 * (x * (s.q[-1] >> i & 1))) * np.trace(last[:, x, :].conj().T @ E[i] @ last[:, x, :]).real for x in (0, 1)) / tot < 0) << i for i in range(nb)); sec.append({end: 1})
        with_blocks = sum(dl * sec[k + 1].get(sg ^ (x * s.q[k]), 0) for k in range(s.n) for sg, dl in sec[k].items() for x in (0, 1))
        return with_blocks, sum(2 * sum(sec[k].values()) * sum(sec[k + 1].values()) for k in range(s.n)), off

GATES = Gates()

def camps(m, cands, outer=12, stop=1e-8, room=1):
    """Solve, untangle, fold, solve again, until nothing changes. `m` must be solved already. Returns the lowest
    energy met (every one of them is an energy of a real state of the original molecule, so the lowest is fair)."""
    best = None; E = None; done = 0
    for it in range(outer):
        if it: E = m.E = m.solve(most=12)
        else: E = m.E
        if best is not None and E > best - stop: best = min(best, E); break
        best = E if best is None else min(best, E)
        if not m.untangle(cands, room=room): break
        m.fold(done); done = len(m.gates)
        if m.q is not None: assert m.rules_hold()
    return best

# ---------- the molecules of the test ----------
def symmetric(atom, basis, group):
    """Hartree-Fock orbitals that each carry a clean mirror/rotation label (PySCF, the molecule's symmetry switched on).
    Returns h, eri, ecore, (up, down), and each orbital's label (3 bits; labels multiply by XOR)."""
    from pyscf import gto, scf, ao2mo, symm
    mol = gto.M(atom=atom, basis=basis, unit='Angstrom', verbose=0, symmetry=group); mf = scf.RHF(mol); mf.conv_tol = 1e-11; mf.kernel(); assert mf.converged
    C = mf.mo_coeff; h = C.T @ mf.get_hcore() @ C; eri = ao2mo.restore(1, ao2mo.kernel(mol, C), len(h))
    return h, eri, float(mol.energy_nuc()), (mol.nelectron // 2, mol.nelectron // 2), np.array(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C))
def seat_labels(K, orbsym=None):
    """Label of every seat: bit 0 = an up seat, bit 1 = a down seat, bits 2.. = the orbital's mirror/rotation label."""
    return [(1 << sg) | ((int(orbsym[p_]) << 2) if orbsym is not None else 0) for p_ in range(K) for sg in (0, 1)]
def n2(R=1.095): return [('N', (0, 0, 0)), ('N', (0, 0, R))]
def h12_sheet(R=1.0): return [('H', (i * R, j * R, 0)) for i in range(3) for j in range(4)]
def oao(atom, basis='sto-3g'):
    """Atom-centred orthogonal orbitals (the paper's 'OAO') for a hydrogen cluster, and the exact answer's inputs."""
    from pyscf import gto
    mol = gto.M(atom=atom, basis=basis, unit='Angstrom', verbose=0); Sm = mol.intor('int1e_ovlp'); w, v = np.linalg.eigh(Sm); X = v @ np.diag(w ** -.5) @ v.T
    h = X.T @ (mol.intor('int1e_kin') + mol.intor('int1e_nuc')) @ X; eri = np.einsum('pqrs,pa,qb,rc,sd->abcd', mol.intor('int2e'), X, X, X, X, optimize=True)
    return h, eri, float(mol.energy_nuc()), (mol.nelectron // 2, mol.nelectron // 2)
