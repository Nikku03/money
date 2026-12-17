"""Meeting in the middle on a grid (experiment 45)

The person (2026-12-17), after experiment 44 (on a line of units the machine run forward half-way in its tables
and the question walked back half-way in its tables, joined in the middle, about doubled the reach): "now make it
work on a grid".

What is done, on the thread's machine (a step = a turn on every unit, any angle, then a link between every two
neighbours; 'wild' turns), now with the units on a grid of r rows and c columns:
  COLUMNS  the grid is folded into a line of columns. A column of r units is treated as one big unit: 2^r states
           for the machine, 4^r strings of letters for the question. The links inside a column cost nothing; the
           links between two neighbouring columns are one cut of the tables. Experiment 44's meeting then runs as
           it did on the line: the machine forward through the first steps, the question back through the rest,
           joined in the middle. Tried on grids of about 100 units that are 2, 3 and 4 wide (2 x 50, 3 x 33,
           4 x 25).
  FREE     on a grid too wide for that (10 x 10) the machine's half is one step. After one step the machine is
           still simple enough that every string of the question can be read off it directly, so the walk of
           experiment 43 (a list of strings) skips its last splitting, which is its largest.
Nothing here is new to science. Treating the columns of a strip as the sites of a line of tables is how matrix
product states have long been used on strips and cylinders, and it is known that the cost then grows
exponentially with the width (a cut of the tables crosses one link for every row); the mixed
Schroedinger-Heisenberg picture is in the published simulations of IBM's 127-qubit experiment (Begusic, Gray and
Chan, Science Advances 2024, and others). What is known and NOT tested here: for wide grids the tables want to be
a sheet (not built in this thread), and a sheet can only be read approximately; gentle turns; a whole outcome of
all units (the answer is still one unit's chance). Nothing ran on a quantum computer.

Known before the readings were fixed (practice, seed 900 in scratch scripts, not kept; then one pass of this
script on seed 900, out/grid_practice.out, kept as it ran with its first-guess marks):
  Tools: on a 2 x 6 and a 3 x 4 grid the machine's column tables, the question's column tables, their meeting
  at every split and the walk with a free first step gave the full list's chance within 3e-9.
  2 x 50: the machine's exact side was 4, 16, 63, 169, 306, 529, 905 after 1 to 7 steps (0.1 to 83 seconds a
  step) and over 1,100 at 8 (6 minutes for that step); held light (1e-8 dropped at a cut) 4, 16, 47, 95, 155,
  240, 394, 662 and over 1,200 at 9. The question's side was 1, 2, 8, 32, 128 after 1 to 5 layers back and over
  256 at 6 (a cap of 256 cut 4e-6 to 1e-5 there, and 8e-4 to 2e-3 at 7). Against the full list of the units
  that matter (2 to 6 steps; 22 units at 5 steps, 26 at 6, where the list took 97 seconds a question) the
  meeting was within 2e-9 with the exact half and 2e-6 with the light one. 10 steps as 5 + 5, 6 + 4 and 7 + 3
  with nothing cut gave the same six digits; 12 steps as 6 + 6, 7 + 5 and 8 + 4 agreed to 0.000002; 13 steps as
  7 + 6 and 8 + 5 to 0.000001; 0.2 to 8 seconds a question. The walk with 100,000 strings was off by 0.001 to
  0.005 on single questions at 8, 9 and 10 steps, with a free first step sometimes closer and sometimes not.
  A first try at 12 steps with the exact half of 7 steps (side 905) ran out of memory in the join (over 13
  GB); the join was then made all-real (letters I, X, Z and XZ) and done in pieces.
  3 x 33: the machine's exact side 8, 64, 422 after 1 to 3 steps; light 8, 61, 260 and at 4 steps the cap of
  500 bit (4.6e-6 cut; 32 seconds). The question's side 1, 2, 8 to 16, 56 to 128 after 1 to 4 layers. 5 and 6
  steps by several splits, and 7 steps as 3 + 4 and 4 + 3, agreed to 0.000002; 8 steps as 4 + 4 took 8 seconds
  a question (one split only).
  4 x 25: the machine's exact side 16, 256 after 1 and 2 steps (4 seconds); the question's side 1, 2, 8 to 16,
  56 to 224 after 1 to 4 layers (4 seconds a question). 4 and 5 steps by two or three splits agreed to
  0.000001; 6 steps as 2 + 4 took 7 seconds a question; the walk at 6 steps was off it by 0.00034 (100,000
  strings), 0.00005 (the same with a free first step) and 0.00002 (1,000,000 strings, free first step).
  10 x 10: the plain walk is exact at 3 steps (9,860 rows); with a free first step it is exact at 4 (9,860
  rows; the plain walk with 100,000 strings was off by 0.0002 there). At 5 steps the free walk kept 0.992 of
  the question with 100,000 strings, 0.99997 with 3,000,000 (19 seconds a question) and 0.9999999 with
  16,000,000 (94 million rows, 9 GB, 100 seconds a question: still not exact, and too heavy to use here); the
  100,000 and 3,000,000 answers differed by 0.00005. At 6 steps it kept 0.88 (100,000) and 0.95 (1,000,000).
  The machine's own column tables on a 10 x 10 grid were not run: one column has 1,024 states and after one
  step a side of up to 1,024 (a single table of a billion numbers).
  The pass of this script (seed 900, other draws than the scratch scripts; 809 seconds). 2 x 50: exact side 4,
  16, 64, 209, 356, 725 (30 seconds for the sixth step); light 4, 16, 63, 127, 187, 321, 605, and at step 8 the
  cap of 1,024 bit (88 seconds). 10 steps two ways: 8e-10 apart; 12 steps 0.000014; 13 steps 0.000011, at 22
  and 30 seconds a question; at 13 steps the chances were within 0.044 of a half. The walk at 10 steps was off
  the meeting by 0.0013 (plain) and 0.0010 (free first step); a blind guess by 0.05. 3 x 33: exact side 8, 64,
  414; 7 steps two ways 5e-7 apart. 4 x 25: exact side 16, 250; 5 steps by two splits the same six digits; the
  walk with a free first step and 1,000,000 strings threw something away at 5 steps (0.00002 off) and at 6
  steps kept 0.82 of the question and was 0.0006 off; with 100,000 strings at 6 steps the plain walk was off by
  0.0019 and the one with a free first step by 0.0013. 10 x 10: as in scratch.
  First guesses that the pass showed wrong, changed before declaring: G3 said 'over 250' and the 4-wide grid's
  side after 2 steps was 250 (256 in scratch): it is now '200 or more'. G5's marks were 0.00005 and 30 seconds,
  with 0.000014 and 29.8 seconds in the pass: they are 0.0001 and 60 seconds. G7 said that at 5 steps the walk
  with a free first step and 1,000,000 strings throws nothing away and agrees within 1e-6, and that at 6 steps
  it is within 0.0002: in the pass it threw something away at 5 and was 0.0006 off at 6. The walk is now only a
  loose check there (within 0.002), and the reading rests on the two splits and on nothing being cut. G10 said
  the free first step at least halves the walk's error at 6 steps on the 4-wide grid; in the pass it went from
  0.0019 to 0.0013 (in scratch from 0.00034 to 0.00005): it now says only 'lower'.

Settings, fixed before the run: seed 45 (each part its own stream); wild turns; four questions on each narrow
grid (columns 6 and 2 left of the middle, 1 and 5 right of it; rows first, last, middle, first) and units 44,
45, 55 on the 10 x 10 grid; the machine's exact half drops 1e-12 at a cut up to a side of 1,024 and the light
half 1e-8 (up to 1,024 on the 2-wide grid, 500 on the 3-wide); the question's tables drop 1e-12 at a cut up to a
side of 256 (2 and 3 wide) or 600 (4 wide); 'nothing cut' means no cap bit in either half; differences are of
the chance, the largest over the questions unless it says root mean square.

Readings, fixed before the run:
  G1  the tools are right on small grids (2 x 6 at 5 steps, 3 x 4 at 4 steps, every unit): the machine's column
      tables, the question's column tables, their meeting at every split and the walk with a free first step
      give the full list's chance within 1e-6.
  G2  and on the grids of 100: where the full list of the units that matter still fits, the meeting gives its
      chance within 1e-6 (2 wide at 5 steps, 3 wide at 3, 4 wide at 2); and on the 2-wide grid 10 steps as 5 + 5
      and as 6 + 4, with nothing cut in either half, agree within 1e-6.
  G3  the width is paid by the machine's tables: their exact side is 200 or more after 5 steps on the 2-wide
      grid, after 3 on the 3-wide and after 2 on the 4-wide (on the line it was 192 after 13).
  G4  the question's tables hardly notice the width: 4 layers back need a side under 600 on all three grids
      (the cap of 600 never bites, any of the four questions).
  G5  2 wide, past the exact: 12 steps as 7 + 5 and as 6 + 6, and 13 steps as 8 + 5 and as 7 + 6, agree within
      0.0001 for every question, in under 60 seconds a question.
  G6  3 wide: 7 steps as 3 + 4 (nothing cut) and as 4 + 3 agree within 0.0001.
  G7  4 wide: 5 steps as 2 + 3 and as 1 + 4, nothing cut, agree within 1e-6; 6 steps as 2 + 4 has nothing cut;
      and the walk with a free first step and 1,000,000 strings (a loose check from outside) is within 0.002 of
      the meeting at 5 and at 6 steps.
  G8  on a narrow grid the meeting leaves the walk behind: at 10 steps on the 2-wide grid the walk with 100,000
      strings, plain or with a free first step, is off the meeting by more than 0.0003 (root mean square).
  G9  10 x 10: with a free first step the walk with 100,000 strings is exact at 4 steps (it reports that it
      kept everything) where the plain walk is not; at 5 steps its answers with 100,000 and with 3,000,000
      strings differ by under 0.0003.
  G10 the free first step helps the walk: at 6 steps on the 4-wide grid with 100,000 strings its error against
      the meeting is lower than the plain walk's.
Printed, not a reading: 11 steps on the 2-wide grid as 6 + 5, 8 steps on the 3-wide as 4 + 4, the table of how
far each grid went, and how far the chances are from a half.
Run:  python grid_run.py > out/grid_run.out      (about 14 minutes)
"""
import sys, time, numpy as np
from disk_run import list_step
from ask_run import ask, grid_nbr, edges_of, near, rms, Question, ONE

MATS = np.zeros((4, 2, 2)); MATS[0] = np.eye(2); MATS[1] = [[0, 1], [1, 0]]; MATS[2] = [[1, 0], [0, -1]]; MATS[3] = [[0, -1], [1, 0]]      # I, X, Z and XZ: all real

def cut(M, eps, cap):
    """Split a block in two, dropping the smallest weights: all that fit under eps of the total, or down to cap."""
    rows = np.flatnonzero(np.abs(M).max(1) > 0); cols = np.flatnonzero(np.abs(M).max(0) > 0)
    u_, sv, vh_ = np.linalg.svd(M[np.ix_(rows, cols)], full_matrices=False); w = sv ** 2; tot = w.sum(); tail = tot - np.cumsum(w); tail[-1] = 0.0
    m = int(np.argmax(tail <= eps * tot)) + 1; forced = 0.0
    if m > cap: m = cap; forced = float(tail[m - 1] / tot)
    u = np.zeros((M.shape[0], m)); u[rows] = u_[:, :m]; vh = np.zeros((m, M.shape[1])); vh[:, cols] = vh_[:m]
    return u, sv[:m], vh, float(tail[m - 1] / tot), forced, float(w[:m].sum() / tot)

class Cols:
    """The machine on a grid of r rows and c columns, held as a line of columns: one table for each column, picked
    by the 2^r states of its r units (unit = column * r + row; row 0 is the first place of the column's state)."""
    def __init__(s, r, c, cap, eps=1e-12):
        s.r, s.cols, s.D, s.cap, s.eps = r, c, 1 << r, cap, eps; e = np.zeros(s.D); e[0] = 1
        s.A = [e.reshape(1, s.D, 1).copy() for _ in range(c)]; s.lost = 0.0; s.forced = 0.0; s.c = 0
        st = np.arange(s.D); bit = lambda y: (st >> (r - 1 - y)) & 1; s.V = np.ones(s.D)
        for y in range(r - 1): s.V *= 1 - 2 * (bit(y) & bit(y + 1))
        both = st[:, None] & st[None, :]; pc = np.zeros_like(both)
        for y in range(r): pc += (both >> y) & 1
        s.H = (1 - 2 * (pc & 1)).astype(float)
    def numbers(s): return sum(a.size for a in s.A)
    def side(s): return max(a.shape[2] for a in s.A)
    def step(s, th):
        """The turns, the links inside each column, the links between neighbouring columns (left to right, each
        cut made at the centre), and the centre brought back to column 0."""
        assert s.c == 0; D = s.D
        for x in range(s.cols):
            M = np.ones((1, 1))
            for y in range(s.r): c_, w = np.cos(th[x * s.r + y] / 2), np.sin(th[x * s.r + y] / 2); M = np.kron(M, np.array([[c_, -w], [w, c_]]))
            s.A[x] = np.einsum('xy,lyr->lxr', s.V[:, None] * M, s.A[x])
        for x in range(s.cols - 1):
            a, b = s.A[x], s.A[x + 1]; l, rr = a.shape[0], b.shape[2]; t = np.einsum('lxm,myr->lxyr', a, b) * s.H[None, :, :, None]
            u, sv, vh, lost, forced, keep = cut(t.reshape(l * D, D * rr), s.eps, s.cap); s.lost += lost; s.forced += forced; sv = sv / np.sqrt(keep); m = sv.size
            s.A[x] = u.reshape(l, D, m); s.A[x + 1] = (sv[:, None] * vh).reshape(m, D, rr)
        for x in range(s.cols - 1, 0, -1):
            a = s.A[x]; l, _, rr = a.shape; q, R = np.linalg.qr(a.reshape(l, D * rr).T); k = q.shape[1]; s.A[x] = q.T.reshape(k, D, rr); s.A[x - 1] = np.einsum('lxm,mk->lxk', s.A[x - 1], R.T)

class Half:
    """The machine's column tables at a step, kept for meeting; the centre is moved to where a question starts."""
    def __init__(s, m): s.A = [a.copy() for a in m.A]; s.c = 0; s.D = m.D; s.side = m.side(); s.numbers = m.numbers(); s.forced = m.forced
    def centre(s, x):
        D = s.D
        while s.c < x: a = s.A[s.c]; l, _, r = a.shape; q, R = np.linalg.qr(a.reshape(l * D, r)); s.A[s.c] = q.reshape(l, D, -1); s.A[s.c + 1] = np.einsum('km,mxr->kxr', R, s.A[s.c + 1]); s.c += 1
        while s.c > x: a = s.A[s.c]; l, _, r = a.shape; q, R = np.linalg.qr(a.reshape(l, D * r).T); s.A[s.c] = q.T.reshape(-1, D, r); s.A[s.c - 1] = np.einsum('lxm,mk->lxk', s.A[s.c - 1], R.T); s.c -= 1

class Letters:
    """Fixed tables for a column of r units, each with a letter (0 I, 1 X, 2 Z, 3 XZ; letter = x + 2 z; XZ is Y up to a
    factor, and with it every number stays real). Back through a link: z_a ^= x_b, z_b ^= x_a, sign -1 if both have x."""
    def __init__(s, r):
        s.r = r; D = s.D = 4 ** r; P = np.arange(D); let = lambda Q_, y: (Q_ >> (2 * (r - 1 - y))) & 3; pack = lambda L: sum(L[y] << (2 * (r - 1 - y)) for y in range(r))
        def move(a, b, sg):
            xa, za, xb, zb = a & 1, a >> 1, b & 1, b >> 1; return xa + 2 * (za ^ xb), xb + 2 * (zb ^ xa), sg * np.where(xa & xb, -1.0, 1.0)
        L = [let(P, y) for y in range(r)]; sg = np.ones(D)
        for y in range(r - 1): L[y], L[y + 1], sg = move(L[y], L[y + 1], sg)
        s.vnew, s.vsgn = pack(L), sg                                           # the links inside a column
        Pa, Pb = np.meshgrid(P, P, indexing='ij'); La = [let(Pa, y) for y in range(r)]; Lb = [let(Pb, y) for y in range(r)]; sg = np.ones((D, D))
        for y in range(r): La[y], Lb[y], sg = move(La[y], Lb[y], sg)
        s.hnew, s.hsgn = (pack(La) * D + pack(Lb)).ravel(), sg.ravel()         # the links between two columns
        s.hasx = np.zeros(D, bool); s.iz = np.ones(D, bool)
        for y in range(r): s.hasx |= (let(P, y) & 1).astype(bool); s.iz &= ((let(P, y) & 1) == 0)
        s.mats = np.zeros((D, 1 << r, 1 << r))
        for p in range(D):
            M = np.ones((1, 1))
            for y in range(r): M = np.kron(M, MATS[(p >> (2 * (r - 1 - y))) & 3])
            s.mats[p] = M
    def turn(s, th):
        """Back through a turn: Z -> cos Z - sin X, X -> cos X + sin Z; I and XZ stay."""
        M = np.ones((1, 1))
        for y in range(s.r): c, sn = np.cos(th[y]), np.sin(th[y]); M = np.kron(M, np.array([[1, 0, 0, 0], [0, c, -sn, 0], [0, sn, c, 0], [0, 0, 0, 1.0]]))
        return M

class ColsQ:
    """The question's branches on a grid, held as a line of columns: one table for each column, picked by the 4^r
    strings of letters on its r units. Nothing is rescaled when a table is cut."""
    def __init__(s, LT, S, asked, cap, eps=1e-12):
        s.LT, s.S, s.D, s.cap, s.eps = LT, S, LT.D, cap, eps; r = LT.r; s.A = []; s.forced = 0.0
        for x in range(S):
            p = sum(2 << (2 * (r - 1 - y)) for (xx, y) in asked if xx == x); a = np.zeros((1, s.D, 1)); a[0, p, 0] = 1; s.A.append(a)
    def numbers(s): return sum(a.size for a in s.A)
    def side(s): return max(a.shape[2] for a in s.A)
    def layer(s, th):
        """Back through a step: its links (inside the columns, then between them), then its turns. th[column][row]."""
        LT, D = s.LT, s.D
        for x in range(s.S):
            a = s.A[x]
            if a[:, LT.hasx, :].any(): b = np.empty_like(a); b[:, LT.vnew, :] = LT.vsgn[None, :, None] * a; s.A[x] = b
        for x in range(s.S - 1):
            a, b = s.A[x], s.A[x + 1]; l, rr = a.shape[0], b.shape[2]
            if a.shape[2] == 1 and not a[:, LT.hasx, :].any() and not b[:, LT.hasx, :].any(): continue      # no X on either column: the links change nothing
            t = np.einsum('lpm,mqr->lpqr', a, b).reshape(l, D * D, rr); t2 = np.empty_like(t); t2[:, LT.hnew, :] = LT.hsgn[None, :, None] * t; del t
            u, sv, vh, lost, forced, keep = cut(t2.reshape(l * D, D * rr), s.eps, s.cap); del t2; s.forced += forced; m = sv.size
            s.A[x] = u.reshape(l, D, m); s.A[x + 1] = (sv[:, None] * vh).reshape(m, D, rr)
        for x in range(s.S): s.A[x] = np.einsum('pq,lqr->lpr', LT.turn(th[x]), s.A[x])
        for x in range(s.S - 1, 0, -1):
            a = s.A[x]; l, _, rr = a.shape
            if l == 1 and s.A[x - 1].shape[2] == 1: nrm = np.sqrt((a ** 2).sum()); s.A[x] = a / nrm; s.A[x - 1] = s.A[x - 1] * nrm; continue
            q, R = np.linalg.qr(a.reshape(l, D * rr).T); k = q.shape[1]; s.A[x] = q.T.reshape(k, D, rr); s.A[x - 1] = np.einsum('lxm,mk->lxk', s.A[x - 1], R.T)
    def answer(s):
        """Every unit starts at 0, so only strings of I and Z count."""
        v = np.ones((1, 1))
        for a in s.A: v = v @ a[:, s.LT.iz, :].sum(1)
        return float(v[0, 0])

def walk_back(LT, q, th, r, c, cap, eps=1e-12, log=None):
    """The question about unit q of an r x c grid, walked back through the steps whose turns are th."""
    K = len(th); xq, yq = q // r, q % r; lo, hi = max(0, xq - K), min(c - 1, xq + K); B = ColsQ(LT, hi - lo + 1, [(xq - lo, yq)], cap, eps)
    for k in range(K - 1, -1, -1):
        B.layer(np.asarray(th[k]).reshape(c, r)[lo: hi + 1])
        if log is not None: log.append((B.side(), B.forced))
    return B, lo

def meet(half, B, lo):
    """<machine| question |machine>: the machine's column tables and the question's over the columns lo .. lo +
    B.S - 1. Outside those columns the question is I and the machine's tables fold to nothing. Done in pieces
    along the machine's left side, so that no single block is large."""
    half.centre(lo); A = half.A; L = np.eye(A[lo].shape[0])[:, None, :]
    for j in range(B.S):
        a = A[lo + j]; W = np.einsum('apb,pxy->axyb', B.A[j], B.LT.mats); f, q_, D, f2, q2 = L.shape[0], L.shape[1], a.shape[1], a.shape[2], W.shape[3]
        new = np.zeros((f2, f2, q2)); piece = max(1, int(4e7 // max(1, max(q_, q2) * D * f2)))
        for l0 in range(0, f, piece):
            T = np.tensordot(L[l0: l0 + piece], a, axes=(2, 0)); T = np.tensordot(T, W, axes=([1, 2], [0, 2])); new += np.tensordot(a[l0: l0 + piece], T, axes=([0, 1], [0, 2])); del T
        L = new.transpose(0, 2, 1)
    return float(np.einsum('rbr->', L))

def ask_free(asked, th, nbr, budget):
    """The walk of experiment 43 with the first step free: the question is walked back to the end of step 1 and
    through that step's links, and then each string is read off the turned start directly (X counts sin of its
    unit's turn, Z counts cos, XZ nothing), with no more splitting."""
    K = len(th); reg = near(asked, K, nbr); pos = {u: i for i, u in enumerate(reg)}; E = [(pos[u], pos[v]) for u in reg for v in nbr(u) if v in pos and u < v]
    Q = Question(len(reg), [pos[q] for q in asked], budget)
    for k in range(K - 1, 0, -1):
        for a, b in E: Q.link(a, b)
        for u in reg: Q.turn(pos[u], th[k][u])
        Q.squeeze()
    for a, b in E: Q.link(a, b)
    f = Q.C.copy()
    for u in reg:
        i = pos[u]; w, sh = i >> 6, np.uint64(i & 63); x = ((Q.X[:, w] >> sh) & ONE).astype(bool); z = ((Q.Z[:, w] >> sh) & ONE).astype(bool)
        if x.any() or z.any(): f *= np.where(x & z, 0.0, np.where(x, np.sin(th[0][u]), np.where(z, np.cos(th[0][u]), 1.0)))
    return float(f.sum()), Q.kept(), Q.rows, len(reg)

def truth(q, th, r, c):
    """The full list on the columns within K of the asked unit's (nothing else can matter): its chance of 1."""
    K = len(th); xq, yq = q // r, q % r; lo, hi = max(0, xq - K), min(c - 1, xq + K); cs = hi - lo + 1; n = cs * r; E = edges_of(n, grid_nbr(r, cs)); psi = np.zeros(1 << n); psi[0] = 1
    for k in range(K): psi = list_step(psi, n, np.asarray(th[k]).reshape(c, r)[lo: hi + 1].reshape(-1), E)
    p = np.moveaxis((psi ** 2).reshape((2,) * n), (xq - lo) * r + yq, 0); return float(p[1].sum() / p.sum()), n

def asked_units(r, c): return [(c // 2 + dx) * r + y for dx, y in ((-6, 0), (-2, r - 1), (1, r // 2), (5, 0))]
def fmt(v, d=6): return " ".join(f"{x:.{d}f}" for x in v)

def main(practice=False):
    t00 = time.time(); seed = 900 if practice else 45; ok = {}; REACH = []
    print("MEETING IN THE MIDDLE ON A GRID (experiment 45)" + ("   [practice]" if practice else "") + "\n")

    # ---- TOOLS
    rng = np.random.default_rng([seed, 1]); d = dict(machine=0.0, question=0.0, meet=0.0, free=0.0)
    for r, c, K in ((2, 6, 5), (3, 4, 4)):
        n = r * c; th = rng.uniform(-np.pi, np.pi, (K, n)); nbr = grid_nbr(r, c); E = edges_of(n, nbr); psi = np.zeros(1 << n); psi[0] = 1; LT = Letters(r)
        for k in range(K): psi = list_step(psi, n, th[k], E)
        p = (psi ** 2).reshape((2,) * n); true = np.array([np.moveaxis(p, u, 0)[1].sum() for u in range(n)]); m = Cols(r, c, 10 ** 9, 1e-15)
        for split in range(K + 1):
            if split: m.step(th[split - 1])
            h = Half(m); key = 'question' if split == 0 else 'machine' if split == K else 'meet'
            for q in range(n): B, lo = walk_back(LT, q, th[split:], r, c, 10 ** 9, 1e-15); d[key] = max(d[key], abs((1 - meet(h, B, lo)) / 2 - true[q]))
        d['free'] = max(d['free'], max(abs((1 - ask_free([q], th, nbr, 10 ** 9)[0]) / 2 - true[q]) for q in range(n)))
    ok[1] = max(d.values()) < 1e-6
    print(f"TOOLS  a 2 x 6 grid (5 steps) and a 3 x 4 grid (4 steps), every unit's chance against the full list, nothing dropped: the machine's column tables {d['machine']:.1e}; the question's column tables {d['question']:.1e}; their meeting at every split {d['meet']:.1e}; the walk with a free first step {d['free']:.1e}   G1 {'holds' if ok[1] else 'FAILS'}\n", flush=True)

    def go(K, f, half, cap, LT, th, r, c, qs):
        t0 = time.time(); out = []; side = 0; forced = 0.0; nums = 0
        for q in qs: B, lo = walk_back(LT, q, th[f:K], r, c, cap); out.append((1 - meet(half, B, lo)) / 2); side = max(side, B.side()); forced = max(forced, B.forced); nums = max(nums, B.numbers())
        return dict(x=np.array(out), t=(time.time() - t0) / len(qs), side=side, clean=(forced == 0.0 and half.forced == 0.0), nums=nums, f=f, b=K - f)
    def say(K, g, note=""): return f"    {K:>2} steps as {g['f']} + {g['b']}: {fmt(g['x'])}   ({g['t']:.1f} s a question; the question's side {g['side']}{'; nothing cut' if g['clean'] else ''}){note}"
    def forward(r, c, th, KE, KL, capL, keepE, keepL):
        ex = Cols(r, c, 1024); li = Cols(r, c, capL, 1e-8); H = {}; rows = []
        for k in range(1, max(KE, KL) + 1):
            te = tl = None
            if k <= KE:
                t0 = time.time(); ex.step(th[k - 1]); te = time.time() - t0
                if k in keepE: H['E', k] = Half(ex)
            if k <= KL:
                t0 = time.time(); li.step(th[k - 1]); tl = time.time() - t0
                if k in keepL: H['L', k] = Half(li)
            rows.append((k, ex.side() if k <= KE else None, ex.numbers() if k <= KE else None, ex.forced if k <= KE else None, te, li.side() if k <= KL else None, li.numbers() if k <= KL else None, li.forced if k <= KL else None, tl))
        print("      steps forward       " + " ".join(f"{k:>11}" for k, *_ in rows)); print("      exact: side         " + " ".join(f"{(str(x[1]) if x[1] is not None else '-'):>11}" for x in rows)); print("      exact: numbers      " + " ".join(f"{(format(x[2], ',') if x[2] is not None else '-'):>11}" for x in rows))
        print("      exact: seconds      " + " ".join(f"{(format(x[4], '.1f') if x[4] is not None else '-'):>11}" for x in rows))
        if KL: print("      light: side         " + " ".join(f"{(str(x[5]) + ('*' if x[7] else '') if x[5] is not None else '-'):>11}" for x in rows) + "      (* the cap bit)"); print("      light: seconds      " + " ".join(f"{(format(x[8], '.1f') if x[8] is not None else '-'):>11}" for x in rows))
        if ex.forced: print(f"      (the exact half was cut by its cap: {ex.forced:.1e})")
        return H, {x[0]: x[1] for x in rows}
    def backsides(LT, th, r, c, qs, layers, cap=600):
        out = []; t0 = time.time()
        for q in qs: log = []; walk_back(LT, q, th[:layers], r, c, cap, 1e-12, log); out.append(log)
        print(f"      the question's side by layers walked back (the four questions; cap {cap}): " + "; ".join(f"{k + 1}: {min(l[k][0] for l in out)}" + (f" to {max(l[k][0] for l in out)}" if max(l[k][0] for l in out) > min(l[k][0] for l in out) else "") + ("*" if any(l[k][1] for l in out) else "") for k in range(layers)) + f"   [{(time.time() - t0) / len(qs):.1f} s a question]")
        return max(l[3][0] for l in out), not any(l[3][1] for l in out)

    # ---- 2 WIDE
    r, c = 2, 50; n = r * c; rng = np.random.default_rng([seed, 2]); th = rng.uniform(-np.pi, np.pi, (13, n)); qs = asked_units(r, c); nbr = grid_nbr(r, c); LT = Letters(r)
    print(f"2 WIDE  a 2 x 50 grid, 100 units, wild turns; questions about units {', '.join(map(str, qs))}")
    H, sideE = forward(r, c, th, 6, 8, 1024, (3, 5, 6), (6, 7, 8)); s4, c4 = backsides(LT, th, r, c, qs, 5); G4 = [(s4, c4)]
    tl = [truth(q, th[:5], r, c) for q in qs]; g = go(5, 3, H['E', 3], 256, LT, th, r, c, qs); G2 = [float(np.abs(g['x'] - np.array([t[0] for t in tl])).max())]
    print(f"    5 steps as 3 + 2 against the full list of the {tl[0][1]} units that matter: largest difference {G2[0]:.1e}")
    a = go(10, 5, H['E', 5], 256, LT, th, r, c, qs); b = go(10, 6, H['E', 6], 256, LT, th, r, c, qs); gap10 = float(np.abs(a['x'] - b['x']).max()); clean10 = a['clean'] and b['clean']; ref10 = a['x']
    print(say(10, a)); print(say(10, b, f"   largest difference {gap10:.1e}"), flush=True)
    e = go(11, 6, H['E', 6], 256, LT, th, r, c, qs); print(say(11, e)); exact2 = 11 if e['clean'] else 10
    gaps = []; slow = 0.0
    for K, f1, f2 in ((12, 7, 6), (13, 8, 7)):
        a = go(K, f1, H['L', f1], 256, LT, th, r, c, qs); b = go(K, f2, H['L', f2], 256, LT, th, r, c, qs); gaps.append(float(np.abs(a['x'] - b['x']).max())); slow = max(slow, a['t'], b['t'])
        print(say(K, a)); print(say(K, b, f"   largest difference {gaps[-1]:.1e}"), flush=True)
    far13 = float(np.abs(a['x'] - 0.5).max())
    t0 = time.time(); wp = np.array([(1 - ask([q], th[:10], nbr, 10 ** 5)[0]) / 2 for q in qs]); tp = (time.time() - t0) / len(qs); t0 = time.time(); wf = np.array([(1 - ask_free([q], th[:10], nbr, 10 ** 5)[0]) / 2 for q in qs]); tf = (time.time() - t0) / len(qs)
    ep, ef = rms(wp - ref10), rms(wf - ref10)
    print(f"    the walk (a list of 100,000 strings) at 10 steps, against the meeting: plain off by {ep:.5f} ({tp:.1f} s a question), with a free first step {ef:.5f} ({tf:.1f} s); a blind guess of a half is off by {rms(ref10 - 0.5):.4f}")
    ok[5] = all(g_ < 1e-4 for g_ in gaps) and slow < 60; ok[8] = ep > 3e-4 and ef > 3e-4
    print(f"    at 13 steps the four chances are within {far13:.4f} of a half")
    print(f"    G5 (12 and 13 steps: two splits agree within 0.0001, under 60 s a question) {'holds' if ok[5] else 'FAILS'}   G8 (the walk with 100,000 strings is off the meeting by more than 0.0003 at 10 steps) {'holds' if ok[8] else 'FAILS'}\n", flush=True)
    G3 = [sideE[5] >= 200]; REACH.append(("2 x 50", f"6 steps exactly (side {sideE[6]}), 8 light", "5 layers, 6 with a cut", f"{exact2} steps", f"13: two splits agree to {gaps[1]:.0e}", f"{slow:.0f} s")); del H

    # ---- 3 WIDE
    r, c = 3, 33; n = r * c; rng = np.random.default_rng([seed, 3]); th = rng.uniform(-np.pi, np.pi, (8, n)); qs = asked_units(r, c); LT = Letters(r)
    print(f"3 WIDE  a 3 x 33 grid, 99 units, wild turns; questions about units {', '.join(map(str, qs))}")
    H, sideE = forward(r, c, th, 3, 4, 500, (2, 3), (4,)); s4, c4 = backsides(LT, th, r, c, qs, 4); G4.append((s4, c4))
    tl = [truth(q, th[:3], r, c) for q in qs]; g = go(3, 2, H['E', 2], 256, LT, th, r, c, qs); G2.append(float(np.abs(g['x'] - np.array([t[0] for t in tl])).max()))
    print(f"    3 steps as 2 + 1 against the full list of the {tl[0][1]} units that matter: largest difference {G2[-1]:.1e}")
    a = go(7, 3, H['E', 3], 256, LT, th, r, c, qs); b = go(7, 4, H['L', 4], 256, LT, th, r, c, qs); gap7 = float(np.abs(a['x'] - b['x']).max()); print(say(7, a)); print(say(7, b, f"   largest difference {gap7:.1e}"), flush=True)
    e = go(8, 4, H['L', 4], 256, LT, th, r, c, qs); print(say(8, e, "   (one split only: nothing to check it against)"))
    ok[6] = a['clean'] and gap7 < 1e-4; G3.append(sideE[3] >= 200); REACH.append(("3 x 33", f"3 steps exactly (side {sideE[3]}), 4 light", "4 layers", f"{7 if a['clean'] else 6} steps", f"7: two splits agree to {gap7:.0e}", f"{max(a['t'], b['t'], e['t']):.0f} s"))
    print(f"    G6 (7 steps as 3 + 4, nothing cut, and as 4 + 3 agree within 0.0001) {'holds' if ok[6] else 'FAILS'}\n", flush=True); del H

    # ---- 4 WIDE
    r, c = 4, 25; n = r * c; rng = np.random.default_rng([seed, 4]); th = rng.uniform(-np.pi, np.pi, (6, n)); qs = asked_units(r, c); nbr = grid_nbr(r, c); LT = Letters(r)
    print(f"4 WIDE  a 4 x 25 grid, 100 units, wild turns; questions about units {', '.join(map(str, qs))}")
    H, sideE = forward(r, c, th, 2, 0, 1024, (1, 2), ()); s4, c4 = backsides(LT, th, r, c, qs, 4); G4.append((s4, c4))
    tl = [truth(q, th[:2], r, c) for q in qs]; g = go(2, 1, H['E', 1], 600, LT, th, r, c, qs); G2.append(float(np.abs(g['x'] - np.array([t[0] for t in tl])).max()))
    print(f"    2 steps as 1 + 1 against the full list of the {tl[0][1]} units that matter: largest difference {G2[-1]:.1e}")
    a = go(5, 2, H['E', 2], 600, LT, th, r, c, qs); b = go(5, 1, H['E', 1], 600, LT, th, r, c, qs); t0 = time.time(); w5 = [ask_free([q], th[:5], nbr, 10 ** 6) for q in qs]; t5 = (time.time() - t0) / len(qs); x5 = np.array([(1 - w[0]) / 2 for w in w5]); kept5 = min(w[1] for w in w5)
    gap5 = float(np.abs(a['x'] - b['x']).max()); walk5 = float(np.abs(a['x'] - x5).max()); print(say(5, a)); print(say(5, b, f"   largest difference {gap5:.1e}"))
    print(f"     5 steps by the walk with a free first step, 1,000,000 strings: {fmt(x5)}   ({t5:.1f} s a question; {'nothing' if kept5 > 1 - 1e-9 else 'something'} thrown away)   largest difference from the meeting {walk5:.1e}", flush=True)
    e = go(6, 2, H['E', 2], 600, LT, th, r, c, qs); print(say(6, e)); t0 = time.time(); w6 = [ask_free([q], th[:6], nbr, 10 ** 6) for q in qs]; t6 = (time.time() - t0) / len(qs); x6 = np.array([(1 - w[0]) / 2 for w in w6])
    f5 = np.array([(1 - ask_free([q], th[:6], nbr, 10 ** 5)[0]) / 2 for q in qs]); p5 = np.array([(1 - ask([q], th[:6], nbr, 10 ** 5)[0]) / 2 for q in qs]); gap6 = float(np.abs(x6 - e['x']).max()); ef, ep = rms(f5 - e['x']), rms(p5 - e['x'])
    print(f"     6 steps by the walk, against the meeting: 1,000,000 strings with a free first step, largest difference {gap6:.1e} ({t6:.1f} s a question; it kept {min(w[1] for w in w6):.4f} of the question); 100,000 strings: plain off by {ep:.1e}, with a free first step {ef:.1e} (root mean square)")
    ok[7] = gap5 < 1e-6 and a['clean'] and b['clean'] and e['clean'] and walk5 < 2e-3 and gap6 < 2e-3; ok[10] = ef < ep; G3.append(sideE[2] >= 200)
    REACH.append(("4 x 25", f"2 steps exactly (side {sideE[2]})", "4 layers", f"{6 if e['clean'] else 5} steps", f"6: the walk within {gap6:.0e}", f"{e['t']:.0f} s"))
    print(f"    G7 (5 steps two ways within 1e-6, nothing cut; 6 steps as 2 + 4 with nothing cut; the walk within 0.002 of the meeting at 5 and 6) {'holds' if ok[7] else 'FAILS'}   G10 (at 6 steps the free first step lowers the walk's error) {'holds' if ok[10] else 'FAILS'}\n", flush=True); del H
    ok[2] = max(G2) < 1e-6 and clean10 and gap10 < 1e-6; ok[3] = all(G3); ok[4] = all(s_ < 600 and c_ for s_, c_ in G4)

    # ---- 10 x 10
    n = 100; nbr = grid_nbr(10, 10); qs = (44, 45, 55); rng = np.random.default_rng([seed, 5]); th = rng.uniform(-np.pi, np.pi, (6, n)); T = {}
    print("10 x 10  100 units, wild turns; questions about units 44, 45, 55. One column has 1,024 states and after one step its table a side of up to 1,024: the machine's half is the one free step, and the question is a list of strings (experiment 43's walk)")
    print(f"    {'steps':>5} | {'plain walk, 100,000 strings':>30} {'kept':>9} {'rows':>10} {'time':>6} | {'free first step, 100,000 strings':>32} {'kept':>12} {'rows':>10} {'time':>6}")
    for K in (3, 4, 5, 6):
        t0 = time.time(); gp = [ask([q], th[:K], nbr, 10 ** 5) for q in qs]; t1 = (time.time() - t0) / 3; t0 = time.time(); gf = [ask_free([q], th[:K], nbr, 10 ** 5) for q in qs]; t2 = (time.time() - t0) / 3
        T[K] = dict(p=np.array([(1 - g_[0]) / 2 for g_ in gp]), f=np.array([(1 - g_[0]) / 2 for g_ in gf]), kp=min(g_[1] for g_ in gp), kf=min(g_[1] for g_ in gf))
        print(f"    {K:>5} | {fmt(T[K]['p']):>30} {T[K]['kp']:>9.6f} {max(g_[2] for g_ in gp):>10,} {t1:>4.1f} s | {fmt(T[K]['f']):>32} {T[K]['kf']:>12.9f} {max(g_[2] for g_ in gf):>10,} {t2:>4.1f} s", flush=True)
    t0 = time.time(); gb = [ask_free([q], th[:5], nbr, 3 * 10 ** 6) for q in qs]; tb = (time.time() - t0) / 3; xb = np.array([(1 - g_[0]) / 2 for g_ in gb]); gap = float(np.abs(xb - T[5]['f']).max())
    print(f"        5 | with a free first step and 3,000,000 strings: {fmt(xb)}   kept {min(g_[1] for g_ in gb):.9f}   {tb:.1f} s a question; largest difference from 100,000 strings {gap:.1e}")
    ex4 = T[4]['kf'] > 1 - 1e-9; ok[9] = ex4 and T[4]['kp'] < 1 - 1e-9 and gap < 3e-4
    print(f"    G9 (with a free first step the walk is exact at 4 steps where the plain walk is not; at 5 steps its two budgets agree within 0.0003) {'holds' if ok[9] else 'FAILS'}\n")

    # ---- the grids side by side
    print(f"    G2 (right against the full list on the grids of 100: {', '.join(f'{x:.0e}' for x in G2)}; 10 steps on the 2-wide grid two ways, nothing cut: {gap10:.0e}) {'holds' if ok[2] else 'FAILS'}")
    print(f"    G3 (the width is paid by the machine's tables: an exact side of 200 or more after 5, 3 and 2 steps) {'holds' if ok[3] else 'FAILS'}   G4 (the question's tables hardly notice it: 4 layers back need a side of {', '.join(str(s_) for s_, _ in G4)}, under 600) {'holds' if ok[4] else 'FAILS'}\n")
    print("HOW FAR  about 100 units, wild turns, one unit's chance")
    print(f"    {'grid':>8} | {'the machine carries':>40} | {'the question carries':>24} | {'exact (nothing cut)':>19} | {'deepest checked':>34} | {'slowest question':>16}")
    print(f"    {'1 x 100':>8} | experiment 44, a line: the machine's tables exact to 20 steps, 20 steps as 10 + 10 within 0.000008 of them, 32 steps with two splits agreeing to 0.0004")
    for name, ms, qs_, ex, deep, tt in REACH: print(f"    {name:>8} | {ms:>40} | {qs_:>24} | {ex:>19} | {deep:>34} | {tt:>16}")
    print(f"    {'10 x 10':>8} | {'1 step (free)':>40} | {'3 layers, as a list':>24} | {('4 steps' if ex4 else '3 steps'):>19} | {'5: two budgets agree to ' + format(gap, '.0e'):>34} | {f'{tb:.0f} s':>16}")
    print("\nReading: " + ", ".join(f"G{i} {'holds' if ok[i] else 'FAILS'}" for i in sorted(ok)) + f".   [{time.time() - t00:.0f} s]")

if __name__ == '__main__': main(practice=len(sys.argv) > 1 and sys.argv[1] == 'practice')
