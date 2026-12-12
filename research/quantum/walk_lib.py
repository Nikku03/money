"""No stored tables: the state is WHICH ARRANGEMENTS ARE LIT AND HOW MANY TIMES  (experiment 16).

The person's design (2026-12-12): every unit has sub-neurons, one of which is lit; 'the lit sub-neuron is itself
the number, so why store numbers?'; and the wrong answers should cancel by interference, as in a quantum computer.

One lit sub-neuron per unit is one arrangement of the electrons (which seats are taken). A quantum state is many
arrangements at once, each with a size and a sign. Here nothing but arrangements is kept: a list of lit
arrangements, each with a whole number of signed 'walkers' on it (+3 means lit three times with a plus sign).
One step:
  spread   every walker tries one move to another arrangement (one or two electrons change seats); the chance of
           leaving a child there is the strength of the energy rule between the two arrangements; the child's sign
           is the parent's sign times minus the sign of the rule
  fade     walkers on arrangements of high energy die, on low energy they multiply
  cancel   a plus and a minus walker on the same arrangement delete each other  (the interference)
Repeated, what survives is the lowest-energy state. This is a published method (walkers with cancellation:
Booth, Thom and Alavi 2009, 'FCIQMC'); with `initiator` > 0 it is their later variant in which only arrangements
with that many walkers may light up an unlit one. Nothing here is new to science; it is the person's design
built and measured.
What is stored: the lit arrangements (one whole number each for seats, one for the count). No tables.
The energy rule's strengths between arrangements are worked out from the molecule's integrals when needed."""
import numpy as np, time
from math import comb

class Rule:
    """Strength of the energy rule between arrangements (Slater's rules), for many walkers at once.
    An arrangement is two whole numbers: bit k of `a` = the up seat of orbital k is taken, of `b` = the down seat."""
    def __init__(s, h, eri, ecore, nel):
        s.h, s.eri, s.ec, s.K, s.nel = h, eri, ecore, len(h), nel; K = s.K
        s.J3 = np.einsum('iakk->iak', eri).copy(); s.K3 = np.einsum('ikka->iak', eri).copy(); s.Jm = np.einsum('kkll->kl', eri).copy(); s.Km = np.einsum('kllk->kl', eri).copy()
        s.hd = np.diag(h).copy(); s.w = (1 << np.arange(K)).astype(np.int64)
    def occ(s, x): return ((x[:, None] >> np.arange(s.K)) & 1).astype(np.int8)
    def diag(s, a, b):
        A, B = s.occ(a).astype(float), s.occ(b).astype(float); T = A + B
        return s.ec + T @ s.hd + .5 * (((T @ s.Jm) * T).sum(1) - ((A @ s.Km) * A).sum(1) - ((B @ s.Km) * B).sum(1))
    @staticmethod
    def between(O, i, a):
        """Sign of moving an electron from seat i to seat a in a row of seats O (how many taken seats it jumps)."""
        cs = np.cumsum(O, 1); r = np.arange(len(O)); lo, hi = np.minimum(i, a), np.maximum(i, a)
        return 1 - 2 * ((cs[r, hi] - cs[r, lo] - O[r, hi]) & 1)
    def single(s, a, b, up, i, p):
        """One electron of spin `up` moves from orbital i to p. Returns new (a, b) and the rule's strength."""
        A, B = s.occ(a), s.occ(b); same = np.where(up[:, None], A, B); other = np.where(up[:, None], B, A)
        v = s.h[i, p] + (s.J3[i, p] * (same + other)).sum(1) - (s.K3[i, p] * same).sum(1); v = v * s.between(same, i, p)
        flip = s.w[i] ^ s.w[p]; return np.where(up, a ^ flip, a), np.where(up, b, b ^ flip), v
    def double_os(s, a, b, i, p, j, q):
        """An up electron i->p and a down electron j->q."""
        A, B = s.occ(a), s.occ(b); v = s.eri[i, p, j, q] * s.between(A, i, p) * s.between(B, j, q)
        return a ^ s.w[i] ^ s.w[p], b ^ s.w[j] ^ s.w[q], v
    def double_ss(s, a, b, up, i, p, j, q):
        """Two electrons of the same spin: i->p and j->q."""
        x = np.where(up, a, b); O = s.occ(x); s1 = s.between(O, i, p); x1 = x ^ s.w[i] ^ s.w[p]; s2 = s.between(s.occ(x1), j, q); x2 = x1 ^ s.w[j] ^ s.w[q]
        v = (s.eri[i, p, j, q] - s.eri[i, q, j, p]) * s1 * s2; return np.where(up, x2, a), np.where(up, b, x2), v
    def all_moves(s, a0, b0):
        """Every arrangement one or two seat-changes away from (a0, b0), with the rule's strength (for checks and for
        the energy read-out against the starting arrangement)."""
        K = s.K; out_a, out_b, out_v = [], [], []
        occ = {True: [k for k in range(K) if a0 >> k & 1], False: [k for k in range(K) if b0 >> k & 1]}; vir = {u: [k for k in range(K) if k not in occ[u]] for u in occ}
        def add(res):
            out_a.append(res[0]); out_b.append(res[1]); out_v.append(res[2])
        one = lambda n_: (np.full(n_, a0, dtype=np.int64), np.full(n_, b0, dtype=np.int64))
        for u in (True, False):
            ip = np.array([(i, p) for i in occ[u] for p in vir[u]], dtype=np.int64).reshape(-1, 2)
            if len(ip): add(s.single(*one(len(ip)), np.full(len(ip), u), ip[:, 0], ip[:, 1]))
            qd = np.array([(i, p, j, q) for x, i in enumerate(occ[u]) for j in occ[u][x + 1:] for y, p in enumerate(vir[u]) for q in vir[u][y + 1:]], dtype=np.int64).reshape(-1, 4)
            if len(qd): add(s.double_ss(*one(len(qd)), np.full(len(qd), u), qd[:, 0], qd[:, 1], qd[:, 2], qd[:, 3]))
        qd = np.array([(i, p, j, q) for i in occ[True] for p in vir[True] for j in occ[False] for q in vir[False]], dtype=np.int64).reshape(-1, 4)
        if len(qd): add(s.double_os(*one(len(qd)), qd[:, 0], qd[:, 1], qd[:, 2], qd[:, 3]))
        return np.concatenate(out_a), np.concatenate(out_b), np.concatenate(out_v)

class Walkers:
    def __init__(s, rule, start=20, tau=0.005, cancel=True, initiator=0, seed=0, p_single=0.1, grow=0.2):
        s.r = rule; K = rule.K; na, nb = rule.nel; s.tau, s.cancel, s.init, s.ps = tau, cancel, initiator, p_single; s.rng = np.random.default_rng(seed)
        a0 = (1 << na) - 1; b0 = (1 << nb) - 1; s.ref = (a0, b0); s.a = np.array([a0], dtype=np.int64); s.b = np.array([b0], dtype=np.int64); s.n = np.array([start], dtype=np.int64)
        s.E0 = float(rule.diag(s.a, s.b)[0]); s.S = s.E0 + grow; ra, rb, rv = rule.all_moves(a0, b0); s.rkey = ra * (1 << K) + rb; o = np.argsort(s.rkey); s.rkey, s.rv = s.rkey[o], rv[o]
        s.n_os = na * (K - na) * nb * (K - nb); s.n_ss = [comb(na, 2) * comb(K - na, 2), comb(nb, 2) * comb(K - nb, 2)]; s.p_os = s.n_os / (s.n_os + sum(s.n_ss)); s.steps = 0
    def pick(s, O, want, r):
        """Seat number of the (r+1)-th seat that is taken (want=1) or free (want=0), row by row."""
        m = (O == want); return np.argmax((np.cumsum(m, 1) == (r + 1)[:, None]) & m, 1)
    def step(s):
        r, rng, K = s.r, s.rng, s.r.K; na, nb = r.nel; cnt = np.abs(s.n); idx = np.repeat(np.arange(len(s.n)), cnt); W = len(idx)
        a, b, sg = s.a[idx], s.b[idx], np.sign(s.n)[idx]; A, B = r.occ(a), r.occ(b); u = rng.random(W); kind = np.where(u < s.ps, 0, np.where(rng.random(W) < s.p_os, 1, 2))
        na_, nb_, nv = a.copy(), b.copy(), np.zeros(W); pg = np.ones(W)
        m = kind == 0                                                    # one electron moves
        if m.any():
            up = rng.random(m.sum()) < .5; O = np.where(up[:, None], A[m], B[m]); ne = np.where(up, na, nb)
            i = s.pick(O, 1, rng.integers(0, ne)); p = s.pick(O, 0, rng.integers(0, K - ne)); na_[m], nb_[m], nv[m] = r.single(a[m], b[m], up, i, p); pg[m] = s.ps * .5 / (ne * (K - ne))
        m = kind == 1                                                    # one up and one down electron move
        if m.any():
            c = m.sum(); i = s.pick(A[m], 1, rng.integers(0, na, c)); p = s.pick(A[m], 0, rng.integers(0, K - na, c)); j = s.pick(B[m], 1, rng.integers(0, nb, c)); q = s.pick(B[m], 0, rng.integers(0, K - nb, c))
            na_[m], nb_[m], nv[m] = r.double_os(a[m], b[m], i, p, j, q); pg[m] = (1 - s.ps) * s.p_os / s.n_os
        m = kind == 2                                                    # two electrons of one spin move
        if m.any():
            c = m.sum(); pu = s.n_ss[0] / max(sum(s.n_ss), 1); up = rng.random(c) < pu; O = np.where(up[:, None], A[m], B[m]); ne = np.where(up, na, nb)
            r1 = rng.integers(0, ne); r2 = (r1 + 1 + rng.integers(0, ne - 1)) % ne; v1 = rng.integers(0, K - ne); v2 = (v1 + 1 + rng.integers(0, K - ne - 1)) % (K - ne)
            i = s.pick(O, 1, np.minimum(r1, r2)); j = s.pick(O, 1, np.maximum(r1, r2)); p = s.pick(O, 0, np.minimum(v1, v2)); q = s.pick(O, 0, np.maximum(v1, v2))
            na_[m], nb_[m], nv[m] = r.double_ss(a[m], b[m], up, i, p, j, q); pg[m] = (1 - s.ps) * (1 - s.p_os) * np.where(up, pu / max(s.n_ss[0], 1), (1 - pu) / max(s.n_ss[1], 1))
        x = s.tau * np.abs(nv) / pg; kids = np.floor(x).astype(np.int64) + (rng.random(W) < x - np.floor(x)); keep = kids > 0
        ka, kb, kn, par = na_[keep], nb_[keep], (kids * -np.sign(nv).astype(np.int64) * sg)[keep], cnt[idx][keep]
        x = s.tau * (r.diag(s.a, s.b) - s.S) * cnt; d = np.floor(np.abs(x)).astype(np.int64) + (rng.random(len(x)) < np.abs(x) - np.floor(np.abs(x))); left = np.maximum(cnt - np.sign(x).astype(np.int64) * d, 0)
        old = s.a * (1 << K) + s.b; key = ka * (1 << K) + kb
        if s.init:                                                       # only well-lit arrangements may light an unlit one
            lit = np.isin(key, old); ok = lit | (par >= s.init); key, kn = key[ok], kn[ok]
        s.spawned = int(np.abs(kn).sum()); key = np.concatenate([old, key]); n = np.concatenate([left * np.sign(s.n), kn])
        if s.cancel: uk, inv = np.unique(key, return_inverse=True); tot = np.zeros(len(uk), dtype=np.int64); np.add.at(tot, inv, n)
        else:                                                            # no interference: plus and minus walkers on one arrangement live side by side
            k2 = key * 2 + (n < 0); u2, inv = np.unique(k2, return_inverse=True); tot = np.zeros(len(u2), dtype=np.int64); np.add.at(tot, inv, n); uk = u2 // 2
        live = tot != 0; uk, tot = uk[live], tot[live]; s.a, s.b, s.n = uk >> K, uk & ((1 << K) - 1), tot; s.steps += 1
    def walkers(s): return int(np.abs(s.n).sum())
    def lit(s): return len(np.unique(s.a * (1 << s.r.K) + s.b))
    def readout(s):
        """The two sums the energy is read from: walkers on the starting arrangement, and rule-weighted walkers next to it."""
        key = s.a * (1 << s.r.K) + s.b; n0 = int(s.n[key == s.ref[0] * (1 << s.r.K) + s.ref[1]].sum()); pos = np.searchsorted(s.rkey, key); pos[pos == len(s.rkey)] = 0; hit = s.rkey[pos] == key
        return n0, float((s.rv[pos[hit]] * s.n[hit]).sum())
    def signal(s):
        """Share of the walkers left after plus and minus on the same arrangement are netted (1 = nothing to cancel)."""
        key = s.a * (1 << s.r.K) + s.b; uk, inv = np.unique(key, return_inverse=True); tot = np.zeros(len(uk), dtype=np.int64); np.add.at(tot, inv, s.n); return float(np.abs(tot).sum() / max(np.abs(s.n).sum(), 1))
    def run(s, target, hold, every=10, damp=0.1, pull=0.0025, log=None, grow_most=200000):
        """Grow to `target` walkers with the fade level fixed, then hold the number steady for `hold` steps by moving
        the fade level. The energy is read from the second half of the held steps, twice over: from the walkers
        on and next to the starting arrangement ('E'), and from the fade level that holds the number steady
        ('shift'). Returns both, and what was stored."""
        grown = None; last = None; rows = []; trace = []; t = 0
        while True:
            s.step(); w = s.walkers(); t += 1
            if w == 0: return dict(dead=True, steps=t, trace=trace)
            if grown is None and w >= target: grown = t; last = w
            if grown is None and t >= grow_most: return dict(short=True, steps=t, walkers=w, lit=s.lit(), trace=trace)
            if grown is not None and t % every == 0: s.S -= (damp * np.log(w / last) + pull * np.log(w / target)) / (every * s.tau); last = w
            n0, nx = s.readout()
            if grown is not None: rows.append((nx, n0, s.S, w, len(s.n)))
            if log and t % log == 0: trace.append((t, w, s.lit(), n0, s.E0 + (nx / n0 if n0 else np.nan), s.S))
            if w > 40 * target: return dict(blown=True, steps=t, walkers=w, lit=s.lit(), trace=trace)
            if grown is not None and t - grown >= hold: break
        R = np.array(rows[len(rows) // 2:]); den = R[:, 1].sum()
        return dict(E=float(s.E0 + R[:, 0].sum() / den) if den else float('nan'), shift=float(R[:, 2].mean()), walkers=int(R[:, 3].max()), lit=int(R[:, 4].max()), ref=float(np.abs(R[:, 1]).mean() / R[:, 3].mean()), signal=s.signal(), grown=grown, trace=trace)
