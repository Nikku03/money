"""Experiment 50: a real problem for the machine. IBM's kicked magnet of 127 qubits (Kim and others, 'Evidence
for the utility of quantum computing before fault tolerance', Nature 618, 500, 2023): on its real 127-qubit
processor IBM ran a magnet of 127 spins on the chip's own layout (144 links), kicked again and again: every step
turns every spin about X by an angle theta and then applies exp(i pi/4 ZZ) on every link. IBM measured the average
magnetisation and two wide products after 5 steps, which it could also check exactly on an ordinary computer, and
the magnetisation of unit 62 after 20 steps, which it called beyond exact checking. Within weeks others computed
all of it on ordinary computers (Tindall and others, tensor networks with belief propagation; Begusic and Chan,
sparse Pauli dynamics; and more). Nothing here is new to science, and nothing ran on a real quantum computer:
this asks what OUR machine (the second build, two_lib.py) can answer about that problem, and what its trust
label says. Added for this problem, in this file: right angles taken exactly in the walk (a quarter turn only
relabels a string), the walk's work limit as a setting, a question about the product of Z over several units,
and the question walked all the way back in tables (meeting at the start, where the state is all zeros).

Usage: python kick_run.py            the run (angles k pi/16, k = 0..8; the deep question on unit 62)
       python kick_run.py practice   the practice pass (angles (k + 1/2) pi/16, k = 0..7; the deep question on unit 66)

Readings, fixed before the run (an answer is the average of Z, between -1 and 1; its guide `off` is on that
scale and it is trusted when off <= 0.2, which is the machine's 0.1 on a chance):
  K1  The setup is exact. (a) The layout has 127 units and 144 links, with 2, 89 and 36 units of 1, 2 and 3
      links. (b) Our build of IBM's step equals the plain matrices on a path of 3 and a star of 4 units (three
      steps, three angles): 1 - overlap at most 1e-12. (c) On a 21-unit piece of the layout after 5 steps, at
      three angles and six units, the cone and the walk (with a budget that drops nothing) are each within
      1e-9 of the full list, and the question in tables within 1e-6.
  K2  The known points at 127 units. With no kick (theta 0) every unit's Z is exactly 1 after 5 and after 20
      steps; at theta pi/2 every unit's Z is exactly 0 after 5 and after 20 steps; IBM's two wide products at
      pi/2 after 5 steps are exactly +1 or -1. In every case the walk holds a single string.
  K3  Part 1, IBM's average magnetisation after 5 steps: at every angle all 127 answers come from the cone
      (exact; cones of 19 units at most) within the standard budget of 3,276,800 numbers, and for the deep unit
      the question walked back in tables keeps everything (1 within 1e-9) and agrees with the cone within 1e-6.
  K4  The guides beyond 5 steps, where the list can still check them: at 6, 7 and 8 steps on up to six units
      near the layout's edge whose cones fit the list (21 units at most), at every inner angle, with a small
      budget (45,056 numbers) so that the question in tables and the walk must drop something. Every miss is
      within its guide (miss <= off + 1e-9), for both ways.
  K5  Part 2, IBM's deep question (unit 62, 20 steps), by the question in tables and by the walk (standard
      budget; the walk's work limit 1e9). (a) At theta 0 both give exactly 1 and at pi/2 exactly 0. (b) At the
      weakest kick, pi/16, both are trusted and agree within 0.01. (c) From 3pi/16 to 7pi/16 neither is
      trusted: the machine does not vouch for IBM's hard range. 2pi/16 is reported.
  K6  Part 3, IBM's two wide products after 5 steps, by the tightest of the meet (at the machine's split), the
      question in tables and the walk. The product of 10 is trusted at 6 or more of the 9 angles; the product of
      17 at 4 or more; the product of 17 is not trusted at 4pi/16, 5pi/16 and 6pi/16.
  K7  Budget. No machine's peak count of numbers held exceeds its budget.

Known before the readings were fixed (scratch trials and the practice pass, out/kick_practice.out, 1,657 s). The
problem has no dice, so practice used the angles between the declared ones and unit 66 for the deep question,
not IBM's unit 62 (unit 64, the mirror image of 62, was not touched):
  - the layout, the step and the known points are facts and were checked beforehand. IBM's two wide products
    are written from my memory of the paper; at pi/2 they came out +1 and -1 with a single string each (ours is
    one sign convention), which is how their letters were checked: a wrong string would give 0;
  - after 5 steps every unit's cone has 19 units or fewer, so all 127 answers are exact, 11 s an angle (I had
    planned the walk for this and had not expected the cone to fit). Practice curve: +0.9951, +0.9515,
    +0.8331, +0.6011, +0.3057, +0.0903, +0.0123, +0.0003;
  - beyond 5 steps on edge units both guides held on 120 of 120 answers (largest miss of a trusted answer
    0.049; the guides are loose: misses up to 0.40 under guides up to 1.0);
  - the deep question on unit 66: trusted at 0.5pi/16 and 1.5pi/16 (the two ways 0.00001 and 0.004 apart); at
    2.5pi/16 the walk was trusted (0.198) and the question in tables was not (0.283), 0.019 apart; from
    3.5pi/16 on neither, and at 3.5pi/16 the two ways were 0.12 apart (+0.409 and +0.290): there the estimate
    is not settled, so the label is right and not only cautious;
  - the wide products: the product of 10 was trusted at 7 of 8 practice angles (not at 5.5pi/16), the product
    of 17 at 4 of 8 (not from 3.5pi/16 to 6.5pi/16); the meet did most of it (its forward part costs at most
    0.1 by design).
First guesses that practice changed: K1(c) asked the question in tables for 1e-9; it came within 6e-9 (its
tables drop parts under 1e-14 of the weight), so its mark became 1e-6; the practice file shows K1 failing on the
first mark. Nothing else was changed.
"""
import sys, time, numpy as np
sys.path.insert(0, '.')
import two_lib
from two_lib import One, Walk, cone, list_run, reindex
from scipy.linalg import expm
ONE = np.uint64(1)

def heavy_hex():
    """The 127-unit heavy-hex layout of IBM's Eagle chips: seven rows joined by four bridge units each."""
    rows = [list(range(0, 14)), list(range(18, 33)), list(range(37, 52)), list(range(56, 71)), list(range(75, 90)), list(range(94, 109)), list(range(113, 127))]
    E = [(r[i], r[i + 1]) for r in rows for i in range(len(r) - 1)]
    br = {14: (0, 18), 15: (4, 22), 16: (8, 26), 17: (12, 30), 33: (20, 39), 34: (24, 43), 35: (28, 47), 36: (32, 51), 52: (37, 56), 53: (41, 60), 54: (45, 64), 55: (49, 68),
          71: (58, 77), 72: (62, 81), 73: (66, 85), 74: (70, 89), 90: (75, 94), 91: (79, 98), 92: (83, 102), 93: (87, 106), 109: (96, 114), 110: (100, 118), 111: (104, 122), 112: (108, 126)}
    for b, (u, v) in br.items(): E += [(u, b), (b, v)]
    return 127, sorted((min(a, b), max(a, b)) for a, b in E)

class Walk3(Walk):
    """The second build's walk with right angles taken exactly: a quarter or half turn (or phase) only relabels a
    string and never splits it."""
    def turn(s, i, th):
        c, w_ = np.cos(th), np.sin(th)
        if abs(w_) > 1e-12 and abs(c) > 1e-12: return Walk.turn(s, i, th)
        w, sh = i >> 6, np.uint64(i & 63); xi = (s.X[:, w] >> sh) & ONE; zi = (s.Z[:, w] >> sh) & ONE; hit = (xi ^ zi).astype(bool)
        if not hit.any(): return
        if abs(w_) <= 1e-12: s.C[hit] *= np.round(c); return
        s.C[hit] *= np.where(xi[hit] == ONE, np.round(w_), -np.round(w_)); s.X[hit, w] ^= ONE << sh; s.Z[hit, w] ^= ONE << sh
    def phase(s, i, phi):
        c, w_ = np.cos(phi), np.sin(phi)
        if abs(w_) > 1e-12 and abs(c) > 1e-12: return Walk.phase(s, i, phi)
        w, sh = i >> 6, np.uint64(i & 63); xi = ((s.X[:, w] >> sh) & ONE).astype(bool)
        if not xi.any(): return
        if abs(w_) <= 1e-12: s.C[xi] *= np.round(c); return
        zi = (s.Z[xi, w] >> sh) & ONE; s.C[xi] *= np.where(zi == ONE, np.round(w_), -np.round(w_)); s.Z[xi, w] ^= ONE << sh

class Kick(One):
    """The second build with the exact right angles in its walk, the walk's work limit as a setting, and a
    question about the product of Z over several units."""
    def __init__(s, n, budget=3_276_800, tol=0.1, seed=0, work=50_000_000): One.__init__(s, n, budget, tol, seed); s.work = int(work)
    def _walk1(s, S, kept, units, rows):
        pos = {u: i for i, u in enumerate(S)}; Q = Walk3(len(S), [pos[u] for u in units], rows); top = 1
        for h in reversed(kept):
            if h[0] == 't': Q.turn(pos[h[1]], h[2])
            elif h[0] == 'p': Q.phase(pos[h[1]], h[2])
            elif h[0] == 'z': Q.sign(pos[h[1]])
            else: Q.link(pos[h[1]], pos[h[2]])
            if Q.C.size > 2 * rows: Q.squeeze(); top = max(top, Q.C.size)
        Q.squeeze(); return Q.answer(), Q.kept(), max(top, int(Q.C.size))
    def _walk(s, units):
        S, kept = cone(s.G[: s.done], units); W = (len(S) + 63) // 64; turns = sum(1 for h in kept if h[0] == 't' and abs(np.sin(2 * h[2])) > 1e-12) + sum(1 for h in kept if h[0] == 'p' and abs(np.sin(2 * h[2])) > 1e-12)
        rows = max(100, min(s.budget // (4 * (2 * W + 1)), s.work // max(1, turns)))
        v, k, strings = s._walk1(S, kept, units, rows); v4, _, _ = s._walk1(S, kept, units, max(100, rows // 4)); s.peak = max(s.peak, 4 * rows * (2 * W + 1))
        return dict(value=v, off_z=max(np.sqrt(max(0.0, 1 - k)), 2 * abs(v - v4)), kept=k, change=abs(v - v4), units=len(S), strings=strings, rows=rows)
    def zz(s, units, force=None, split=None):
        """The average of the product of Z over the units (between -1 and 1), the way, and how far it may be off."""
        if s.way is None: s.run()
        units = list(units)
        if s.way == 'list':
            p = np.abs(s.psi) ** 2; idx = np.arange(p.size); par = np.zeros(p.size, int)
            for u in units: par ^= (idx >> (s.n - 1 - u)) & 1
            return dict(value=float((p * (1 - 2 * par)).sum() / p.sum()), way='list', off=0.0, trusted=True)
        S, kept = cone(s.G[: s.done], units)
        if force == 'cone' or (force is None and s.fits_list(len(S))):
            psi = list_run(len(S), reindex(kept, S)); s.peak = max(s.peak, psi.size); p = np.abs(psi) ** 2; idx = np.arange(p.size); par = np.zeros(p.size, int)
            for u in units: par ^= (idx >> (len(S) - 1 - S.index(u))) & 1
            return dict(value=float((p * (1 - 2 * par)).sum() / p.sum()), way='cone', off=0.0, trusted=True, units=len(S))
        cands = []
        if force == 'meet' or (force is None and s.meters is not None):
            mt = s._meet(units, split); r = dict(value=mt['value'], way='meet', off=mt['off_z'], trusted=mt['off_z'] <= 2 * s.tol, **{k: mt[k] for k in ('split', 'fwd_meter', 'kept', 'boxq', 'side', 'units')})
            if force == 'meet' or r['trusted']: return r
            cands.append(r)
        wk = s._walk(units); r = dict(value=wk['value'], way='walk', off=wk['off_z'], trusted=wk['off_z'] <= 2 * s.tol, **{k: wk[k] for k in ('kept', 'change', 'units', 'strings', 'rows')})
        if force == 'walk' or r['trusted']: return r
        cands.append(r); return min(cands, key=lambda d: d['off'])

    # ---- for a deep two-dimensional problem: no forward run is needed to ask a question walked all the way back
    def prepare(s):
        """Fixes the order of the units on the line and marks the program as written, without running the tables."""
        s.way = 'tables'; s.pos = two_lib.best_order(s.n, s.G); s.cplx = any(g[0] == 'p' for g in s.G); s.done = len(s.G); s.box = max(1, int(np.sqrt(s.budget / (8 * s.n)))); s.meter = None; s.meters = None; return s
    def back(s, units, boxq=None):
        """The question alone: walked back in tables from the end to the start, where the state is all zeros (meeting
        in the middle with the split at the start). Its guide is the share its tables dropped."""
        S, kept = cone(s.G[: s.done], units); span = max([abs(s.pos[h[1]] - s.pos[h[2]]) - 1 for h in kept if h[0] == 'l'] + [1])
        if boxq is None: boxq = max(1, int(np.sqrt(s.budget / (4 * s.n + 64 * span))))
        asked = {s.pos[u] for u in units}; Q = two_lib.Line(s.n, 4, boxq, [2 if p in asked else 0 for p in range(s.n)], float, renorm=False)
        for h in reversed(kept):
            if h[0] == 't': Q.one(s.pos[h[1]], two_lib._qturn(h[2]))
            elif h[0] == 'p': Q.one(s.pos[h[1]], two_lib._qphase(h[2]))
            elif h[0] == 'z': Q.one(s.pos[h[1]], two_lib.QSIGN)
            else: Q.link(s.pos[h[1]], s.pos[h[2]], two_lib.QCZ_A, two_lib.QCZ_B)
        v = float(np.real(Q.answer())); kq = max(0.0, min(1.0, Q.meter)); s.peak = max(s.peak, Q.peak)
        return dict(value=v, way='back', off=float(np.sqrt(1 - kq)), trusted=np.sqrt(1 - kq) <= 2 * s.tol, kept=Q.meter, boxq=boxq, side=Q.side, units=len(S), span=span)

def kicked(n, E, theta, steps, cls=Kick, **kw):
    """IBM's circuit in this machine's steps: every step turns every unit about X by theta and then applies
    exp(i pi/4 ZZ) on every edge. An X-turn is S, a Y-turn, S-dagger; exp(i pi/4 ZZ) is a link with S-dagger on
    both ends; the S steps between two Y-turns add up to one right-angle phase for each unit by its degree."""
    deg = np.zeros(n, int)
    for a, b in E: deg[a] += 1; deg[b] += 1
    m = cls(n, **kw); m.marks = []
    for k in range(steps):
        for q in range(n): m.turn(q, theta)
        for a, b in E: m.link(a, b)
        for q in range(n):
            d = deg[q] % 4
            if d == 1: m.phase(q, -np.pi / 2)
            elif d == 2: m.sign(q)
            elif d == 3: m.phase(q, np.pi / 2)
        m.marks.append(len(m.G))
    for q in range(n): m.phase(q, -np.pi / 2)
    return m

def wide(m, xs, ys, zs):
    """Basis changes at the end, so that the product of Z over the units reads X on xs, Y on ys and Z on zs."""
    for u in xs: m.mix(u)
    for u in ys: m.phase(u, -np.pi / 2); m.mix(u)
    return list(xs) + list(ys) + list(zs)
W10 = ([13, 29, 31], [9, 30], [8, 12, 17, 28, 32])                                   # IBM's product of 10
W17 = ([37, 41, 52, 56, 57, 58, 62, 79], [75], [38, 40, 42, 63, 72, 80, 90, 91])     # IBM's product of 17

def main():
    MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
    if MODE == 'run': ANG = [(k * np.pi / 16, {0: '0', 8: 'pi/2'}.get(k, f'{k}pi/16')) for k in range(9)]; DEEP = 62; ENDS = {0: 1.0, 8: 0.0}; TRUST = [1]; NOT = [3, 4, 5, 6, 7]; W17NOT = [4, 5, 6]; W10MIN, W17MIN = 6, 4; INNER = list(range(1, 8)); DSTEPS = 20; DEPTHS = (6, 7, 8); CAP = 6
    elif MODE == 'practice': ANG = [((k + 0.5) * np.pi / 16, f'{k}.5pi/16') for k in range(8)]; DEEP = 66; ENDS = {}; TRUST = [0, 1]; NOT = [3, 4, 5, 6, 7]; W17NOT = [3, 4, 5]; W10MIN, W17MIN = 6, 3; INNER = list(range(8)); DSTEPS = 20; DEPTHS = (6, 7, 8); CAP = 6
    else: ANG = [(0.3, '0.3'), (1.2, '1.2')]; DEEP = 66; ENDS = {}; TRUST = [0]; NOT = [1]; W17NOT = [1]; W10MIN, W17MIN = 1, 1; INNER = [0, 1]; DSTEPS = 8; DEPTHS = (6,); CAP = 2
    T0 = time.time(); PEAKS = []; HOLD = {}
    def say(*a): print(*a, flush=True)
    def verdict(name, ok, text): HOLD[name] = bool(ok); say(f"  {name}: {'HOLD' if ok else 'FAIL'}. {text}")
    def note(m): PEAKS.append((m.peak, m.budget))
    say(f"Experiment 50: IBM's kicked magnet of 127 qubits on our machine. Mode: {MODE}. Angles: {', '.join(nm for _, nm in ANG)}. The deep question is on unit {DEEP}.\n")
    n, E = heavy_hex(); deg = np.zeros(n, int)
    for a, b in E: deg[a] += 1; deg[b] += 1

    # K1
    say("K1. The setup.")
    counts = np.bincount(deg).tolist(); say(f"  (a) {n} units, {len(E)} links, units with 1, 2, 3 links: {counts[1:]}")
    X = np.array([[0, 1], [1, 0]], complex); Z = np.diag([1.0, -1.0]).astype(complex); I2 = np.eye(2, dtype=complex)
    def op(P, q, k):
        M = np.array([[1.0 + 0j]])
        for j in range(k): M = np.kron(M, P if j == q else I2)
        return M
    worst_b = 0
    for name, k, EE in (("path of 3", 3, [(0, 1), (1, 2)]), ("star of 4", 4, [(0, 1), (0, 2), (0, 3)])):
        for th in (ANG[1][0], ANG[len(ANG) // 2][0], np.pi / 2):
            U = np.eye(1 << k, dtype=complex)
            for step in range(3): U = expm(-1j * th / 2 * sum(op(X, q, k) for q in range(k))) @ U; U = expm(1j * np.pi / 4 * sum(op(Z, a, k) @ op(Z, b, k) for a, b in EE)) @ U
            worst_b = max(worst_b, 1 - abs(np.vdot(U[:, 0], list_run(k, kicked(k, EE, th, 3).G))))
    say(f"  (b) our step against the plain matrices (a path of 3, a star of 4; 3 steps; 3 angles): 1 - overlap at most {worst_b:.1e}")
    keep = list(range(0, 9)) + [14, 15, 16] + list(range(18, 27)); idx = {u: i for i, u in enumerate(keep)}; E21 = [(idx[a], idx[b]) for a, b in E if a in idx and b in idx]; w1 = dict(cone=0.0, back=0.0, walk=0.0); k1min = 1.0
    for i in ((1, len(ANG) // 2, len(ANG) - 2) if MODE != 'smoke' else (0,)):
        th = ANG[i][0]; m = kicked(21, E21, th, 5, budget=40_000_000, work=10 ** 12).prepare(); truth = list_run(21, m.G); p = np.abs(truth) ** 2; p /= p.sum(); P = p.reshape((2,) * 21)
        for u in (0, 4, 10, 12, 16, 20):
            ex = float((P.sum(tuple(j for j in range(21) if j != u)) * [1, -1]).sum()); c = m.zz([u], force='cone'); b = m.back([u]); w = m.zz([u], force='walk'); k1min = min(k1min, b['kept'], w['kept'])
            for key, r in (('cone', c), ('back', b), ('walk', w)): w1[key] = max(w1[key], abs(r['value'] - ex))
        note(m); say(f"  (c) the 21-unit piece ({len(E21)} links), 5 steps, theta {ANG[i][1]}: done")
    say(f"      largest miss against the list: cone {w1['cone']:.1e}, question in tables {w1['back']:.1e}, walk {w1['walk']:.1e}; the least kept {k1min:.12f}")
    verdict('K1', n == 127 and len(E) == 144 and counts[1:] == [2, 89, 36] and worst_b <= 1e-12 and w1['cone'] <= 1e-9 and w1['walk'] <= 1e-9 and w1['back'] <= 1e-6, f"layout {n}/{len(E)}/{counts[1:]}; step {worst_b:.1e}; piece {max(w1.values()):.1e}.")

    # K2
    say("\nK2. The known points at 127 units.")
    ok2 = True
    for steps in (5, DSTEPS):
        for th, nm, want in ((0.0, '0', 1.0), (np.pi / 2, 'pi/2', 0.0)):
            m = kicked(n, E, th, steps, work=10 ** 9).prepare(); vals = [m.zz([q], force='walk') for q in range(n)]; note(m)
            miss = max(abs(v['value'] - want) for v in vals); st = max(v['strings'] for v in vals); ok2 = ok2 and miss <= 1e-12 and st == 1
            say(f"  theta {nm}, {steps} steps: every unit's Z by the walk: largest distance from {want:.0f} is {miss:.1e}; strings held at most {st}")
    wv = []
    for nm, obs in (("the product of 10", W10), ("the product of 17", W17)):
        m = kicked(n, E, np.pi / 2, 5, work=10 ** 9); units = wide(m, *obs); m.prepare(); r = m.zz(units, force='walk'); note(m); wv.append(r['value']); ok2 = ok2 and abs(abs(r['value']) - 1) <= 1e-12 and r['strings'] == 1
        say(f"  theta pi/2, 5 steps, {nm}: {r['value']:+.6f} (strings {r['strings']}; its cone has {r['units']} units)")
    verdict('K2', ok2, f"no kick 1, quarter kick 0, the wide products {wv[0]:+.0f} and {wv[1]:+.0f}.")

    # K3
    say("\nK3. Part 1: the average magnetisation after 5 steps, all 127 units.")
    say("  theta       average Z    lowest    highest   unit %d    by cones  largest cone  question in tables (kept, gap)   seconds" % DEEP); ok3 = True; MZ = []
    for th, nm in ANG:
        m = kicked(n, E, th, 5).prepare(); t0 = time.time(); res = [m.zz([q]) for q in range(n)]; vals = [r['value'] for r in res]; cones = sum(r['way'] == 'cone' for r in res); big = max(r['units'] for r in res)
        b = m.back([DEEP]); gap = abs(b['value'] - vals[DEEP]); note(m); MZ.append(float(np.mean(vals))); ok3 = ok3 and cones == n and abs(b['kept'] - 1) <= 1e-9 and gap <= 1e-6 and m.peak <= m.budget
        say(f"  {nm:<10}  {np.mean(vals):+.6f}  {min(vals):+.5f}  {max(vals):+.5f}  {vals[DEEP]:+.6f}  {cones:>3}/127   {big:>3}           {b['kept']:.10f}, {gap:.1e}            {time.time() - t0:.0f}")
    verdict('K3', ok3, f"the curve: {' '.join(f'{v:+.4f}' for v in MZ)}.")

    # K4
    say("\nK4. The guides beyond 5 steps, on units near the edge whose cones fit the list (small budget 45,056).")
    rows = []
    for steps in DEPTHS:
        base = kicked(n, E, 0.5, steps).prepare(); sizes = sorted((len(cone(base.G, [q])[0]), q) for q in range(64)); units = [q for sz, q in sizes if sz <= 21][:CAP]; t0 = time.time(); part = []
        for i in INNER:
            th = ANG[i][0]; big = kicked(n, E, th, steps).prepare(); small = kicked(n, E, th, steps, budget=45_056, work=10 ** 9).prepare()
            for q in units:
                ex = big.zz([q], force='cone')['value']; b = small.back([q]); w = small.zz([q], force='walk'); part.append((steps, i, q, abs(b['value'] - ex), b['off'], abs(w['value'] - ex), w['off']))
            note(big); note(small)
        for nm, a, o in (("question in tables", 3, 4), ("walk", 5, 6)):
            tr = [r for r in part if r[o] <= 0.2]
            say(f"  {steps} steps, units {units} (cones of {', '.join(str(sz) for sz, q in sizes if q in units)}), {nm}: inside its guide {sum(1 for r in part if r[a] <= r[o] + 1e-9)} of {len(part)}; trusted {len(tr)} (largest miss {max([r[a] for r in tr], default=0):.4f}); largest miss of all {max(r[a] for r in part):.4f}; guides from {min(r[o] for r in part):.4f} to {max(r[o] for r in part):.4f}" + (f"; {time.time() - t0:.0f} s" if nm == 'walk' else ''))
        rows += part
    inb = sum(1 for r in rows if r[3] <= r[4] + 1e-9); inw = sum(1 for r in rows if r[5] <= r[6] + 1e-9)
    verdict('K4', inb == len(rows) and inw == len(rows), f"question in tables inside its guide {inb} of {len(rows)}; walk {inw} of {len(rows)}; the largest miss of a trusted answer {max([r[3] for r in rows if r[4] <= 0.2] + [r[5] for r in rows if r[6] <= 0.2], default=0):.4f}.")

    # K5
    say(f"\nK5. Part 2: IBM's deep question, unit {DEEP} after {DSTEPS} steps.")
    say("  theta       question in tables: Z, may be off, kept, trusted     walk: Z, may be off, kept, trusted        apart     seconds"); deep = []
    for th, nm in ANG:
        m = kicked(n, E, th, DSTEPS, work=10 ** 9).prepare(); t0 = time.time(); b = m.back([DEEP]); w = m.zz([DEEP], force='walk'); note(m); deep.append((b, w))
        say(f"  {nm:<10}  {b['value']:+.5f}  {b['off']:.4f}  {b['kept']:.5f}  {'yes' if b['trusted'] else 'no ':<3}                     {w['value']:+.5f}  {w['off']:.4f}  {w['kept']:.5f}  {'yes' if w['trusted'] else 'no ':<3}             {abs(b['value'] - w['value']):.5f}   {time.time() - t0:.0f}")
    a5 = all(abs(deep[i][0]['value'] - v) <= 1e-9 and abs(deep[i][1]['value'] - v) <= 1e-9 for i, v in ENDS.items())
    b5 = all(deep[i][0]['trusted'] and deep[i][1]['trusted'] and abs(deep[i][0]['value'] - deep[i][1]['value']) <= 0.01 for i in TRUST)
    c5 = all(not deep[i][0]['trusted'] and not deep[i][1]['trusted'] for i in NOT)
    verdict('K5', a5 and b5 and c5, f"(a) the ends exact: {a5}; (b) trusted and agreeing at {', '.join(ANG[i][1] for i in TRUST)}: {b5}; (c) not trusted at {', '.join(ANG[i][1] for i in NOT)}: {c5}.")

    # K6
    say("\nK6. Part 3: IBM's two wide products after 5 steps (the tightest of the meet, the question in tables and the walk).")
    say("  theta       product of 10: Z, may be off, by, trusted      product of 17: Z, may be off, by, trusted      tables' meter   seconds"); wide_res = []
    for th, nm in ANG:
        m = kicked(n, E, th, 5, work=10 ** 9); u10 = wide(m, *W10); u17 = wide(m, *W17); t0 = time.time(); m.run(); best = []
        for units in (u10, u17):
            a = m.zz(units, force='meet'); b = m.back(units); w = m.zz(units, force='walk'); best.append(min((a, b, w), key=lambda d: d['off']))
        note(m); wide_res.append(best)
        say(f"  {nm:<10}  " + "      ".join(f"{r['value']:+.5f}  {r['off']:.4f}  {r['way']:<5} {'yes' if r['trusted'] else 'no ':<3}           " for r in best) + f"{m.meter:.4f}          {time.time() - t0:.0f}")
    t10 = sum(r[0]['trusted'] for r in wide_res); t17 = sum(r[1]['trusted'] for r in wide_res); n17 = all(not wide_res[i][1]['trusted'] for i in W17NOT)
    verdict('K6', t10 >= W10MIN and t17 >= W17MIN and n17, f"the product of 10 trusted at {t10} of {len(ANG)} angles; the product of 17 at {t17}; the product of 17 not trusted at {', '.join(ANG[i][1] for i in W17NOT)}: {n17}.")

    # K7
    over = [(pk, bd) for pk, bd in PEAKS if pk > bd]
    verdict('K7', not over, f"{len(PEAKS)} machines; over budget {len(over)}; the largest share of a budget used {max(pk / bd for pk, bd in PEAKS):.3f}.")
    say(f"\nSummary: {sum(HOLD.values())} of {len(HOLD)} readings hold: " + ", ".join(f"{k} {'HOLD' if v else 'FAIL'}" for k, v in sorted(HOLD.items())) + f". {time.time() - T0:.0f} s. Nothing ran on a real quantum computer.")

if __name__ == '__main__': main()
