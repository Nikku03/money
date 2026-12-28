"""Follow the question, not the machine (experiment 43)

The person (2026-12-16), after experiment 42 (the row of tables is a budget, not a cure) and a list of ways to stop
the memory growing: "i like the follow the question method. tell me more about it and what can it do for us?",
then: "Build the test".

The method. Until now the whole machine was pushed forward through every step and everything about every unit was
carried (the list, or the row of tables). Here the question asked at the end ('what is the chance that unit q
reads 1?') is walked BACKWARDS through the steps instead. The question is held as a sum of strings, one of I, X, Y,
Z for every unit, each with a weight. Going back through a link moves a string to another string; going back
through a turn splits a string with X or Z on that unit in two (weights cos and sin of the turn). At the start
every unit is 0, so only strings of I and Z count and the answer is the sum of their weights. Only the largest
strings are kept (a budget); the share of the question that was thrown away is tracked. The memory is the budget,
whatever the number of units: a question after k steps touches only the units within k links of unit q.
Nothing here is new to science: this is working in the Heisenberg picture with Pauli strings ('Pauli propagation',
'sparse Pauli dynamics'); with it Begusic and Chan (2023) and Begusic, Gray and Chan (Science Advances, 2024)
matched on one laptop the 127-qubit experiment IBM published in Nature in 2023 (Kim and others). What is also
known and NOT tested here: with every turn a quarter turn no string ever splits and the walk is exact at any size
(a restricted kind of machine); the method gives averages of a few units, not a whole outcome of all units.
Nothing ran on a quantum computer.

What is done, on the thread's machine (a step = a turn on every unit, then a link between every two neighbours;
WILD turns are any angle, as in every earlier experiment; GENTLE turns are at most a quarter of that, up to pi/4):
  TOOL   with nothing thrown away the walk must give the full list's answer (8 units in a line, 3 x 3 grid).
  GRID   a 4 x 5 grid, 20 units, where the full list gives the truth: 8 questions (the chance that a unit reads
         1) after 4, 6, 8, 10 steps, budgets of 10,000 and 100,000 strings, wild and gentle turns; beside it how
         many patterns the fold of the list needs (what the row of tables would have to carry), the blind guess
         (every chance is a half), and four questions about two neighbours (the chance that they read the same).
  LINE   100 units in a line, wild turns: 5 questions after 4, 8, 12, 16, 20 steps against the row of tables
         (experiment 42's, exact up to a side of 512).
  SIZE   the same turns around the asked unit, set in a line of 1,000,000 units and in a 32 x 32 grid.
  BIG    a 10 x 10 grid, 3 questions about middle units after 4, 6, 8, 10 steps, wild and gentle. No truth
         exists here beyond a few steps: at 3 steps the walk throws nothing away, then there is only the
         change between the two budgets.

Known before the readings were fixed (practice, seeds 900 and 901 with one stream of draws in scratch scripts, not
kept; then one pass of this script on seed 900, out/ask_practice.out, kept as it ran with its first-guess marks):
  With nothing thrown away the walk agreed with the full list to 1e-15. Line of 20 units, wild, 12 steps: error
  of the chance 0.0088, 0.0012, 0.0000 with 1,000, 10,000, 100,000 strings (blind guess 0.19). Grid 4 x 5, wild,
  100,000 strings: error 0.0000, 0.0005, 0.0025, 0.0020 (scratch) and 0.0004, 0.0010, 0.0019, 0.0030 (script) at
  4, 6, 8, 10 steps while the blind guess's error fell 0.20, 0.10, 0.07, 0.04: with wild turns a unit's own
  chance drifts to a coin flip. The fold needed 949, 1,023, 1,023, 1,024 of 1,024 patterns there. Grid 4 x 6:
  0.0001, 0.0013, 0.0008, 0.0006; with a million strings 0.0000, 0.0005, 0.0009, 0.0004 at 2, 20, 36, 54 seconds
  a question, too slow to use here. Gentle, 4 x 5: 0.0000, 0.0000, 0.0001, 0.0005 (blind 0.32, 0.31, 0.27, 0.22).
  The error of the larger budget's answer was 0.07 to 1.0 times the change between the budgets. Two neighbours
  at once: off by at most 0.0025. Line of 100, wild, against the tables: 100,000 strings 0.0000, 0.0000, 0.0006,
  0.0025, 0.0022 at 4, 8, 12, 16, 20 steps (blind 0.23, 0.13, 0.03, 0.03, 0.02; scratch: 0.0000, 0.0000, 0.0004,
  0.0040, 0.0026); 10,000 strings 0.0000, 0.0022, 0.0023, 0.0088, 0.0089: on a line the tables (exact to step
  16) do better. A line of 1,000,000 units gave the line of 100's answer to 12 digits in the same 2 seconds.
  10 x 10 grid: wild chances within 0.04 of a half at 8 and 10 steps; gentle chances 0.08 to 0.53; the two
  budgets' answers differed by at most 0.0024. The share thrown away was often large (0.7 and more) where the
  error was small: it is not a meter of the error of a one-unit question, so the change between budgets is used
  as the gauge instead.
  First guesses that the pass showed wrong, changed before declaring: A10 took a walk with a budget of 2,000,000
  strings at 4 steps on the 10 x 10 grid for 'nothing thrown away', and something was thrown (10.9 million rows;
  the two answers differed by 0.0002): it is now 'at 3 steps the walk throws nothing away', which a separate
  check on the practice seed showed (9,860 rows at most). A5's mark was 'no more than the change' and sat exactly on it at one depth (0.0030 against
  0.0030): now 'no more than twice the change'. A2's 0.004 and A6's 0.004 were within a third of the practice
  values and are 0.005.

Settings, fixed before the run: seed 43 (each part its own stream); budgets 10,000 and 100,000 strings (a walk is
squeezed to its budget when it passes four times that); errors are of the chance (a number between 0 and 1), root
mean square over the questions of a row.

Readings, fixed before the run:
  A1  the tool is right: with nothing thrown away the walk gives the full list's chance for every unit (8 in a
      line and a 3 x 3 grid, 5 steps) within 1e-10.
  A2  it answers where the tables give up: on the 4 x 5 grid with wild turns the fold needs over 900 of the 1,024
      patterns at 8 steps, and with 100,000 strings the error of the chance is under 0.005 at 4, 6, 8 and 10
      steps and under a third of the blind guess's error at 4, 6 and 8.
  A3  with wild turns a unit's own chance drifts to a coin flip: on the 4 x 5 grid the blind guess's error at 10
      steps is under half of its error at 4 steps.
  A4  gentle turns keep something to ask and are easy: on the 4 x 5 grid the blind guess's error stays over 0.1
      at every depth and the error with 100,000 strings under 0.003.
  A5  the gauge works: on the 4 x 5 grid, both kinds of turns, every depth, the error of the 100,000-string
      answer is no more than twice the change from the 10,000-string answer (or under 0.0001).
  A6  two units at once: the chance that two neighbours read the same (4 pairs, 6 steps, both kinds of turns,
      100,000 strings) is within 0.005 of the full list's.
  A7  100 units in a line, wild turns: with 100,000 strings the chance is within 0.002 of the tables' at 4, 8 and
      12 steps.
  A8  but on a line the tables go further: at 16 steps, where the tables have cut nothing, the walk with 100,000
      strings is off by more than 0.001.
  A9  size is free: the same turns around the asked unit in a line of 1,000,000 units give the answer of the line
      of 100 to 12 digits, and in a 32 x 32 grid the answer of the 10 x 10 grid (4 steps).
  A10 the 10 x 10 grid at 3 steps: the walk with 100,000 strings throws nothing away (it reports that it kept
      everything, so by A1 its answer is exact), both kinds of turns.
  A11 the 10 x 10 grid at 6, 8 and 10 steps (no truth; the gauge only): the answers with 10,000 and 100,000
      strings differ by under 0.005, both kinds of turns.
Run:  python ask_run.py > out/ask_run.out      (about 9 minutes)
"""
import sys, time, numpy as np
from disk_run import Row, list_step, need

ONE = np.uint64(1)

class Question:
    """A question about the end of a run, walked backwards: a sum of strings (I, X, Y or Z for every unit of the
    region; unit i is bit i of the X and Z words: X alone is X, Z alone is Z, both is Y) with weights."""
    def __init__(s, S, asked, budget):
        s.W = (S + 63) // 64; s.X = np.zeros((1, s.W), np.uint64); s.Z = np.zeros((1, s.W), np.uint64); s.C = np.ones(1); s.budget = budget; s.rows = 1
        for q in asked: s.Z[0, q >> 6] |= ONE << np.uint64(q & 63)
    def link(s, a, b):
        wa, sa, wb, sb = a >> 6, np.uint64(a & 63), b >> 6, np.uint64(b & 63); xa = (s.X[:, wa] >> sa) & ONE; xb = (s.X[:, wb] >> sb) & ONE
        if not (xa.any() or xb.any()): return
        za = (s.Z[:, wa] >> sa) & ONE; zb = (s.Z[:, wb] >> sb) & ONE
        s.C[(xa & xb & (za ^ zb)).astype(bool)] *= -1; s.Z[:, wa] ^= xb << sa; s.Z[:, wb] ^= xa << sb
    def turn(s, i, th):
        """Back through a turn: Z -> cos Z - sin X, X -> cos X + sin Z; I and Y stay."""
        w, sh = i >> 6, np.uint64(i & 63); xi = (s.X[:, w] >> sh) & ONE; zi = (s.Z[:, w] >> sh) & ONE; idx = np.nonzero(xi ^ zi)[0]
        if idx.size == 0: return
        nc = s.C[idx] * np.where(xi[idx] == ONE, np.sin(th), -np.sin(th)); s.C[idx] *= np.cos(th)
        nx = s.X[idx].copy(); nz = s.Z[idx].copy(); nx[:, w] ^= ONE << sh; nz[:, w] ^= ONE << sh
        s.X = np.concatenate([s.X, nx]); s.Z = np.concatenate([s.Z, nz]); s.C = np.concatenate([s.C, nc]); s.rows = max(s.rows, s.C.size)
        if s.C.size > 4 * s.budget: s.squeeze()
    def squeeze(s):
        """Equal strings are added together; then only the largest are kept."""
        o = np.lexsort([s.Z[:, j] for j in range(s.W)] + [s.X[:, j] for j in range(s.W)]); X, Z, C = s.X[o], s.Z[o], s.C[o]
        new = np.ones(C.size, bool); new[1:] = (X[1:] != X[:-1]).any(1) | (Z[1:] != Z[:-1]).any(1); st = np.nonzero(new)[0]; C = np.add.reduceat(C, st); X, Z = X[st], Z[st]
        if C.size > s.budget: k = np.argpartition(-np.abs(C), s.budget - 1)[: s.budget]; X, Z, C = X[k], Z[k], C[k]
        s.X, s.Z, s.C = X, Z, C
    def answer(s): return float(s.C[~s.X.any(1)].sum())
    def kept(s): return float((s.C ** 2).sum())

def near(asked, K, nbr):
    """The units within K links of the asked ones: nothing else can matter after K steps."""
    d = {q: 0 for q in asked}; front = list(asked)
    for r in range(1, K + 1):
        nxt = []
        for u in front:
            for v in nbr(u):
                if v not in d: d[v] = r; nxt.append(v)
        front = nxt
    return sorted(d)

def ask(asked, th, nbr, budget):
    """th[k][unit]: the turns of step k+1. Returns the average of the product of Z over the asked units after all
    the steps, the share of the question kept, the most rows held at once, the units touched."""
    K = len(th); reg = near(asked, K, nbr); pos = {u: i for i, u in enumerate(reg)}; E = [(pos[u], pos[v]) for u in reg for v in nbr(u) if v in pos and u < v]
    Q = Question(len(reg), [pos[q] for q in asked], budget)
    for k in range(K - 1, -1, -1):
        for a, b in E: Q.link(a, b)
        for u in reg: Q.turn(pos[u], th[k][u])
        Q.squeeze()
    return Q.answer(), Q.kept(), Q.rows, len(reg)

def line_nbr(n): return lambda u: [v for v in (u - 1, u + 1) if 0 <= v < n]
def grid_nbr(r, c): return lambda u: [x * r + y for x, y in ((u // r, u % r - 1), (u // r, u % r + 1), (u // r - 1, u % r), (u // r + 1, u % r)) if 0 <= x < c and 0 <= y < r]
def edges_of(n, nbr): return [(u, v) for u in range(n) for v in nbr(u) if u < v]
def ones(psi, n):
    """From the full list: the chance that each unit reads 1."""
    p = (psi ** 2).reshape((2,) * n); return np.array([p.sum(axis=tuple(j for j in range(n) if j != i))[1] for i in range(n)]) / p.sum()
def same(psi, n, a, b):
    p = (psi ** 2).reshape((2,) * n).sum(axis=tuple(j for j in range(n) if j not in (a, b))); return float((p[0, 0] + p[1, 1]) / p.sum())
def chances(row):
    """From the row of tables: the chance that each unit reads 1 (the centre is walked along a copy)."""
    A = [a.copy() for a in row.A]; out = np.zeros(row.n)
    for i in range(row.n):
        a = A[i]; out[i] = float((a[:, 1, :] ** 2).sum() / (a ** 2).sum())
        if i < row.n - 1: l, _, r = a.shape; q, rr = np.linalg.qr(a.reshape(l * 2, r)); A[i + 1] = np.einsum('km,mxr->kxr', rr, A[i + 1])
    return out
def rms(v): return float(np.sqrt(np.mean(np.square(v))))

def main(practice=False):
    t00 = time.time(); seed = 900 if practice else 43; ok = {}; SMALL, LARGE = 10 ** 4, 10 ** 5
    print("FOLLOW THE QUESTION, NOT THE MACHINE (experiment 43)" + ("   [practice]" if practice else "") + "\n")

    # ---- TOOL
    rng = np.random.default_rng([seed, 1]); worst = 0.0
    for n, nbr in ((8, line_nbr(8)), (9, grid_nbr(3, 3))):
        th = rng.uniform(-np.pi, np.pi, (5, n)); psi = np.zeros(1 << n); psi[0] = 1
        for k in range(5): psi = list_step(psi, n, th[k], edges_of(n, nbr))
        got = np.array([(1 - ask([q], th, nbr, 10 ** 9)[0]) / 2 for q in range(n)]); worst = max(worst, float(np.abs(got - ones(psi, n)).max()))
    ok[1] = worst < 1e-10
    print(f"TOOL  nothing thrown away, 8 units in a line and a 3 x 3 grid, 5 steps, every unit's chance against the full list: largest difference {worst:.1e}   A1 {'holds' if ok[1] else 'FAILS'}\n")

    # ---- GRID
    n = 20; nbr = grid_nbr(4, 5); edges = edges_of(n, nbr); qs = (0, 2, 5, 6, 9, 10, 13, 17); pairs = ((5, 6), (9, 10), (6, 10), (13, 17)); depths = (4, 6, 8, 10); G = {}
    print(f"GRID  4 x 5 grid, 20 units, the truth from the full list ({1 << n:,} numbers); 8 questions (the chance that a unit reads 1); errors are root mean square")
    for kind, top in (("wild", np.pi), ("gentle", np.pi / 4)):
        rng = np.random.default_rng([seed, 2, int(kind == "gentle")]); th = rng.uniform(-top, top, (10, n)); psi = np.zeros(1 << n); psi[0] = 1
        print(f"    {kind} turns (up to {top:.2f}):")
        print(f"    {'steps':>5} | {'the fold needs':>14} | {'blind guess is off':>18} | {'10,000 strings off':>18} | {'100,000 strings off':>19} {'change':>8} {'thrown away':>11} {'most rows':>10} {'time each':>9}")
        for K in range(1, 11):
            psi = list_step(psi, n, th[K - 1], edges)
            if K not in depths: continue
            S = np.linalg.svd(psi.reshape(1 << 10, 1 << 10), compute_uv=False); fold = need(S ** 2 / (S ** 2).sum(), 1e-12); true = ones(psi, n)[list(qs)]
            a = np.array([(1 - ask([q], th[:K], nbr, SMALL)[0]) / 2 for q in qs]); t0 = time.time(); got = [ask([q], th[:K], nbr, LARGE) for q in qs]; b = np.array([(1 - g[0]) / 2 for g in got])
            G[kind, K] = dict(fold=fold, blind=rms(true - 0.5), small=rms(a - true), large=rms(b - true), change=rms(a - b))
            print(f"    {K:>5} | {fold:>5} of 1,024 | {G[kind, K]['blind']:>18.4f} | {G[kind, K]['small']:>18.4f} | {G[kind, K]['large']:>19.4f} {G[kind, K]['change']:>8.4f} {1 - np.mean([g[1] for g in got]):>11.3f} {max(g[2] for g in got):>10,} {(time.time() - t0) / len(qs):>7.1f} s", flush=True)
            if K == 6:
                tp = np.array([same(psi, n, u, v) for u, v in pairs]); gp = np.array([(1 + ask([u, v], th[:K], nbr, LARGE)[0]) / 2 for u, v in pairs]); G[kind, 'pair'] = float(np.abs(gp - tp).max())
                print(f"          two neighbours at once (the chance they read the same; 4 pairs, 6 steps, 100,000 strings): truth {' '.join(f'{x:.4f}' for x in tp)}; largest error {G[kind, 'pair']:.4f}")
    w = {K: G["wild", K] for K in depths}; g = {K: G["gentle", K] for K in depths}
    ok[2] = w[8]['fold'] > 900 and all(w[K]['large'] < 0.005 for K in depths) and all(w[K]['large'] < w[K]['blind'] / 3 for K in (4, 6, 8))
    ok[3] = w[10]['blind'] < w[4]['blind'] / 2
    ok[4] = all(g[K]['blind'] > 0.1 and g[K]['large'] < 0.003 for K in depths)
    ok[5] = all(v['large'] <= max(2 * v['change'], 1e-4) for v in list(w.values()) + list(g.values()))
    ok[6] = G["wild", 'pair'] < 0.005 and G["gentle", 'pair'] < 0.005
    print(f"    A2 (it answers where the tables give up: wild turns, the fold needs {w[8]['fold']} of 1,024 at 8 steps) {'holds' if ok[2] else 'FAILS'}   A3 (with wild turns a unit's own chance drifts to a coin flip: blind error {w[4]['blind']:.3f} at 4 steps, {w[10]['blind']:.3f} at 10) {'holds' if ok[3] else 'FAILS'}")
    print(f"    A4 (gentle turns keep something to ask and are easy) {'holds' if ok[4] else 'FAILS'}   A5 (the gauge: the larger budget's error is no more than twice the change between budgets) {'holds' if ok[5] else 'FAILS'}   A6 (two units at once) {'holds' if ok[6] else 'FAILS'}\n")

    # ---- LINE
    rng = np.random.default_rng([seed, 3]); n = 100; K = 20; th = rng.uniform(-np.pi, np.pi, (K, n)); row = Row(n, 512); qs = (30, 40, 50, 60, 70); nbr = line_nbr(n); ref = {}; t0 = time.time()
    for k in range(1, K + 1):
        row.turns(th[k - 1]); row.links(); row.look(0, rng)
        if k % 4 == 0: ref[k] = (chances(row)[list(qs)], row.numbers(), row.forced, time.time() - t0)
    print(f"LINE  100 units in a line, wild turns, 5 questions, against the row of tables (exact up to a side of 512; {time.time() - t0:.0f} s for its 20 steps, every unit at once)")
    print(f"    {'steps':>5} | {'tables hold':>11} {'cut by the 512':>14} | {'blind guess is off':>18} | {'10,000 strings off':>18} | {'100,000 strings off':>19} {'worst':>7} {'thrown away':>11} {'units touched':>13} {'time each':>9}")
    L = {}
    for k in (4, 8, 12, 16, 20):
        true = ref[k][0]; a = np.array([(1 - ask([q], th[:k], nbr, SMALL)[0]) / 2 for q in qs]); t0 = time.time(); got = [ask([q], th[:k], nbr, LARGE) for q in qs]; b = np.array([(1 - g_[0]) / 2 for g_ in got])
        L[k] = dict(large=rms(b - true), small=rms(a - true), blind=rms(true - 0.5), forced=ref[k][2])
        print(f"    {k:>5} | {ref[k][1]:>11,} {ref[k][2]:>14.1e} | {L[k]['blind']:>18.4f} | {L[k]['small']:>18.4f} | {L[k]['large']:>19.4f} {np.abs(b - true).max():>7.4f} {1 - np.mean([g_[1] for g_ in got]):>11.3f} {got[0][3]:>13} {(time.time() - t0) / len(qs):>7.1f} s", flush=True)
    ok[7] = all(L[k]['large'] < 0.002 for k in (4, 8, 12)); ok[8] = L[16]['forced'] == 0.0 and L[16]['large'] > 0.001
    print(f"    A7 (100,000 strings agree with the tables through 12 steps) {'holds' if ok[7] else 'FAILS'}   A8 (on a line the tables go further: at 16 steps they have cut nothing and the walk is off by {L[16]['large']:.4f}) {'holds' if ok[8] else 'FAILS'}\n")

    # ---- SIZE
    rng = np.random.default_rng([seed, 4]); N = 1_000_000; t0 = time.time(); small = ask([50], th[:12], nbr, LARGE); t1 = time.time() - t0
    big = rng.uniform(-np.pi, np.pi, (12, N)); big[:, N // 2 - 12: N // 2 + 13] = th[:12, 38:63]; t0 = time.time(); far = ask([N // 2], big, line_nbr(N), LARGE); t2 = time.time() - t0; del big
    th10 = rng.uniform(-np.pi, np.pi, (4, 100)); th32 = rng.uniform(-np.pi, np.pi, (4, 1024))
    for dx in range(-4, 5):
        for dy in range(-4, 5):
            if abs(dx) + abs(dy) <= 4: th32[:, (16 + dx) * 32 + 16 + dy] = th10[:, (4 + dx) * 10 + 4 + dy]
    g10 = ask([44], th10, grid_nbr(10, 10), LARGE); g32 = ask([16 * 32 + 16], th32, grid_nbr(32, 32), LARGE)
    ok[9] = abs(small[0] - far[0]) < 1e-12 and abs(g10[0] - g32[0]) < 1e-12
    print(f"SIZE  the same turns around the asked unit, 12 steps: a line of 100 units {(1 - small[0]) / 2:.12f} in {t1:.1f} s; a line of 1,000,000 units {(1 - far[0]) / 2:.12f} in {t2:.1f} s ({far[3]} units touched of 1,000,000)")
    print(f"      4 steps: a 10 x 10 grid {(1 - g10[0]) / 2:.12f}; a 32 x 32 grid (1,024 units) {(1 - g32[0]) / 2:.12f} ({g32[3]} units touched)   A9 {'holds' if ok[9] else 'FAILS'}\n")

    # ---- BIG
    n = 100; nbr = grid_nbr(10, 10); qs = (44, 45, 55); B = {}
    print("BIG  a 10 x 10 grid, 100 units, 3 questions about middle units. No truth exists here beyond a few steps: the gauge is the change between the two budgets")
    for kind, top in (("wild", np.pi), ("gentle", np.pi / 4)):
        rng = np.random.default_rng([seed, 5, int(kind == "gentle")]); th = rng.uniform(-top, top, (10, n))
        print(f"    {kind} turns:  {'steps':>5} | {'the three chances, 100,000 strings':>34} | {'change from 10,000':>18} | {'thrown away':>11} {'units touched':>13} {'most rows':>10} {'time each':>9}")
        for K in (3, 4, 6, 8, 10):
            a = np.array([(1 - ask([q], th[:K], nbr, SMALL)[0]) / 2 for q in qs]); t0 = time.time(); got = [ask([q], th[:K], nbr, LARGE) for q in qs]; b = np.array([(1 - g_[0]) / 2 for g_ in got]); B[kind, K] = dict(change=rms(a - b), b=b)
            line_ = f"                   {K:>5} | {' '.join(f'{x:.4f}' for x in b):>34} | {B[kind, K]['change']:>18.4f} | {1 - np.mean([g_[1] for g_ in got]):>11.3f} {got[0][3]:>13} {max(g_[2] for g_ in got):>10,} {(time.time() - t0) / len(qs):>7.1f} s"
            if K == 3:
                B[kind, 'exact'] = min(g_[1] for g_ in got) > 1 - 1e-9; line_ += f"   ({'nothing was' if B[kind, 'exact'] else 'SOMETHING WAS'} thrown away: the answer is exact)"
            print(line_, flush=True)
    ok[10] = all(B[kind, 'exact'] for kind in ("wild", "gentle")); ok[11] = all(B[kind, K]['change'] < 0.005 for kind in ("wild", "gentle") for K in (6, 8, 10))
    far_ = max(float(np.abs(B["wild", K]['b'] - 0.5).max()) for K in (8, 10))
    print(f"    with wild turns the three chances are within {far_:.4f} of a half at 8 and 10 steps; with gentle turns they run from {min(B['gentle', K]['b'].min() for K in (4, 6, 8, 10)):.3f} to {max(B['gentle', K]['b'].max() for K in (4, 6, 8, 10)):.3f}")
    print(f"    A10 (at 3 steps nothing is thrown away: exact) {'holds' if ok[10] else 'FAILS'}   A11 (at 6, 8, 10 steps the two budgets agree within 0.005; a gauge, not a truth) {'holds' if ok[11] else 'FAILS'}")
    print(f"\n    memory: 100,000 strings of up to 100 units are {LARGE * 5 * 8 / 1e6:.0f} MB, and four times that while a step is worked; the row of tables at step 20 of the line held {ref[20][1] * 8 / 1e6:,.0f} MB; a 10 x 10 grid's list would be 2^100 numbers")
    print("\nReading: " + ", ".join(f"A{i} {'holds' if ok[i] else 'FAILS'}" for i in sorted(ok)) + f".   [{time.time() - t00:.0f} s]")

if __name__ == '__main__': main(practice=len(sys.argv) > 1 and sys.argv[1] == 'practice')
