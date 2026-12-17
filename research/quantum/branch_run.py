"""The branches held in our tables, and meeting in the middle (experiment 44)

The person (2026-12-17), after experiment 43 (a question walked backwards splits into more and more strings, and
only the largest were kept in a list): "But our model can handle branching, so can we use our model capabilities
to handle large branchings".

Two known ways to do that, both tried here on a line of units (a step = a turn on every unit, any angle, then a
link between every two neighbours; the thread's 'wild' machine):
  TABLES  hold the question's branches the way the machine's own state is held: not a list of strings with
          weights, but a row of small tables, one for each unit, picked by that unit's letter (I, X, Z or Y) and
          multiplied along the row. A link is then a sweep that cuts the tables back to a chosen side; a turn
          mixes two letters of one unit and costs nothing.
  MEET    use both rows at once: the machine is run FORWARD through the first half of the steps in its own tables
          (experiment 42's), the question is walked BACKWARD through the second half in its tables, and the two
          are joined in the middle. Each row then has only half the steps to carry.
Nothing here is new to science: the first is a matrix product operator in the Heisenberg picture, the second the
mixed Schroedinger-Heisenberg picture; both are in the published simulations of IBM's 127-qubit experiment
(Begusic, Gray and Chan, Science Advances 2024, and others). What is known and NOT tested here: on a grid the
tables want a sheet, not a row (not built in this thread); the answer is still one unit's chance, not a whole
outcome of all units. Nothing ran on a quantum computer.

Known before the readings were fixed (practice, seed 900 with one stream of draws in scratch scripts, not kept;
then one pass of this script on seed 900, out/branch_practice.out, kept as it ran with its first-guess marks):
  With nothing dropped the question's tables gave the full list's chance (2e-15) and so did meeting in the middle
  (12 units, 8 steps, three splits; 6e-12). The side the question's tables need for 12 digits was 1, 2, 4, 8, 16,
  32, 64, then 128, 220, 297, 308, 436, 555 (scratch) and 116, 199, 342, 426, 631, 689 (script) after 8 to 13
  steps walked back; the machine's tables had a largest side of 74 to 76 at 8 steps and 183 to 267 at 12: the
  question tangles faster than the machine. At about the same memory (a side of 64, 145,000 to 289,000 numbers,
  against 100,000 strings, 300,000 numbers) neither way of holding the branches won: error of the chance at 12,
  16, 20 steps 0.0003, 0.0016, 0.0027 against 0.0004, 0.0040, 0.0026 (scratch) and 0.0025, 0.0017, 0.0031
  against 0.0003, 0.0014, 0.0009 (script). A side of 128 (up to 1.0 million numbers) gave 0.0000 to 0.0002,
  0.0002, 0.0008 (6 seconds a question at 20 steps). Meeting in the middle: 16 steps as 8 + 8 and 20 steps as
  10 + 10 were within 0.000009 of the machine's tables (0.1 and 0.4 to 0.7 seconds a question), with the
  machine's half held 'light' (1e-8 dropped at a cut: a side of 67 to 77 at 10 steps where the exact tables have
  132 to 148). The 41 units around unit 50, run alone, gave the same eight digits. Beyond the truth: 24 steps as
  12 + 12 and as 14 + 10 agreed to 0.00002 and 0.00009; 32 steps as 16 + 16 and as 20 + 12 to 0.00008 and 0.00036
  (as 12 + 20 to 0.0009: twenty steps is too many for the question's side of 128); 40 steps as 20 + 20 took 13
  seconds a question and has nothing to be checked against. With wild turns the chances at 24 to 40 steps were
  within 0.06 of a half.
  First guesses that the pass showed wrong, changed before declaring: B3 said the tables' error at the same
  memory is no more than twice the list's; in the pass it was 8.5, 1.2 and 3.6 times the list's (in the scratch
  draw 0.65, 0.4 and 1.0 times): B3 now says only that neither wins by ten. B8's mark was 0.0005, with 0.00036
  in the pass: it is 0.001. The line 'for scale' quoted the tables' cap as their side and now uses their count.

Settings, fixed before the run: seed 44 (each part its own stream); 100 units, wild turns, questions about units
30, 40, 50, 60, 70; the truth is the machine's tables exact up to a side of 512 (20 steps); the question's tables
drop 1e-12 at a cut up to their side (64 or 128); the machine's half for meeting drops 1e-8 at a cut; errors are
of the chance, root mean square over the five questions.

Readings, fixed before the run:
  B1  the tools are right: with nothing dropped the question's tables give the full list's chance for every unit
      (10 units, 6 steps) and so does meeting in the middle (12 units, 8 steps, splits 2 + 6, 4 + 4, 6 + 2), both
      within 1e-8.
  B2  the question tangles faster than the machine: the side its tables need (12 digits) doubles at each of the
      first 7 steps walked back, and at 8 and at 12 steps it is larger than the largest side of the machine's
      tables after as many steps forward.
  B3  at the same memory neither way of holding the branches wins clearly: with a side of 64 the tables hold no
      more numbers than 100,000 strings (300,000), and their error is between a tenth of and ten times the
      list's at 12, 16 and 20 steps.
  B4  more memory helps the tables: with a side of 128 the error is under the side-64 error at 12, 16 and 20
      steps and under 0.0015 at 20.
  B5  meeting in the middle is close to exact where the truth is known: 16 steps as 8 + 8 and 20 steps as 10 + 10
      are within 0.0001 of the machine's tables, in under 3 seconds a question.
  B6  and far better than either walk alone: at 20 steps its error is under a tenth of the list's (100,000
      strings) and under a tenth of the question's tables' (side 128).
  B7  size is free here too: the 41 units around unit 50, run alone, give the 100-unit answer at 20 steps (within
      1e-5).
  B8  beyond the truth (a gauge, not a truth): 24 steps as 12 + 12 and as 14 + 10, and 32 steps as 16 + 16 and as
      20 + 12, agree within 0.001 for every question.
Printed, not a reading: 40 steps as 20 + 20, and what the machine's own tables would need for 32 and 40 steps by
experiment 42's growth.
Run:  python branch_run.py > out/branch_run.out      (about 7 minutes)
"""
import sys, time, numpy as np
from disk_run import Row, list_step
from ask_run import ask, line_nbr, chances, ones, edges_of, rms

# letters: 0 I, 1 X, 2 Z, 3 Y (letter = x + 2 z). Back through a link: (letter a, letter b) -> (a', b') with a sign.
MOVE = []
for pa in range(4):
    for pb in range(4):
        xa, za, xb, zb = pa & 1, pa >> 1, pb & 1, pb >> 1
        MOVE.append((pa, pb, xa + 2 * (za ^ xb), xb + 2 * (zb ^ xa), -1.0 if (xa & xb & (za ^ zb)) else 1.0))
PAULI = np.zeros((4, 2, 2), complex); PAULI[0] = np.eye(2); PAULI[1] = [[0, 1], [1, 0]]; PAULI[2] = [[1, 0], [0, -1]]; PAULI[3] = [[0, -1j], [1j, 0]]

class Branches:
    """The question's branches as a row of small tables: the weight of a string of letters = one table for each
    unit, picked by that unit's letter, multiplied along the row. Nothing is rescaled when a table is cut."""
    def __init__(s, S, asked, cap, eps=1e-12):
        s.S = S; s.cap = cap; s.eps = eps; s.A = []; s.c = 0; s.forced = 0.0
        for i in range(S): a = np.zeros((1, 4, 1)); a[0, 2 if i in asked else 0, 0] = 1; s.A.append(a)
    def numbers(s): return sum(a.size for a in s.A)
    def side(s): return max(a.shape[2] for a in s.A)
    def links(s):
        assert s.c == 0
        for i in range(s.S - 1):
            a, b = s.A[i], s.A[i + 1]; l, r = a.shape[0], b.shape[2]
            if a.shape[2] == 1 and not a[:, [1, 3], :].any() and not b[:, [1, 3], :].any(): continue      # no X or Y on either unit: the link changes nothing
            t = np.einsum('lpm,mqr->lpqr', a, b); t2 = np.empty_like(t)
            for pa, pb, qa, qb, sg in MOVE: t2[:, qa, qb, :] = sg * t[:, pa, pb, :]
            u, sv, vh = np.linalg.svd(t2.reshape(l * 4, 4 * r), full_matrices=False); w = sv ** 2; tot = w.sum(); tail = tot - np.cumsum(w); m = int(np.argmax(tail <= s.eps * tot)) + 1
            if m > s.cap: m = s.cap; s.forced += float(tail[m - 1])
            s.A[i] = u[:, :m].reshape(l, 4, m); s.A[i + 1] = (sv[:m, None] * vh[:m]).reshape(m, 4, r)
        s.c = s.S - 1
    def turns(s, th):
        """Back through a turn: Z -> cos Z - sin X, X -> cos X + sin Z; I and Y stay."""
        for i in range(s.S):
            c, sn = np.cos(th[i]), np.sin(th[i]); a = s.A[i]; x = a[:, 1, :].copy(); z = a[:, 2, :].copy(); a[:, 1, :] = c * x - sn * z; a[:, 2, :] = sn * x + c * z
    def back(s):
        for i in range(s.S - 1, 0, -1):
            a = s.A[i]; l, _, r = a.shape
            if l == 1 and s.A[i - 1].shape[2] == 1: nrm = np.sqrt((a ** 2).sum()); s.A[i] = a / nrm; s.A[i - 1] = s.A[i - 1] * nrm; continue
            q, rr = np.linalg.qr(a.reshape(l, 4 * r).T); k = q.shape[1]; s.A[i] = q.T.reshape(k, 4, r); s.A[i - 1] = np.einsum('lxm,mk->lxk', s.A[i - 1], rr.T)
        s.c = 0
    def answer(s):
        """Every unit starts at 0, so only strings of I and Z count."""
        v = np.ones((1, 1))
        for a in s.A: v = v @ (a[:, 0, :] + a[:, 2, :])
        return float(v[0, 0])
    def kept(s): return float((s.A[s.c] ** 2).sum())

def walk_back(q, th, n, cap, eps=1e-12, log=None):
    """The question about unit q of a line of n units, walked back through the steps whose turns are th."""
    K = len(th); lo, hi = max(0, q - K), min(n - 1, q + K); B = Branches(hi - lo + 1, [q - lo], cap, eps)
    for k in range(K - 1, -1, -1):
        B.links(); B.turns(th[k][lo: hi + 1]); B.back()
        if log is not None: log.append((B.side(), B.forced))
    return B, lo

class Snap:
    """A copy of the machine's tables at a step."""
    def __init__(s, row): s.A = [a.copy() for a in row.A]; s.n = row.n; s.side = row.side(); s.numbers = row.numbers()

def meet(snap, B, lo):
    """<machine| question |machine>: the machine's tables (centre at unit 0) and the question's tables over the
    units lo .. lo + B.S - 1. Outside those units the question is I, and the machine's tables fold to nothing."""
    A = list(snap.A)
    for i in range(lo): a = A[i]; l, _, r = a.shape; q, rr = np.linalg.qr(a.reshape(l * 2, r)); A[i + 1] = np.einsum('km,mxr->kxr', rr, A[i + 1])
    L = np.eye(A[lo].shape[0], dtype=complex)[:, None, :]
    for j in range(B.S):
        a = A[lo + j]; W = np.einsum('apb,pxy->axyb', B.A[j], PAULI); T = np.tensordot(L, a, axes=(2, 0)); T = np.tensordot(T, W, axes=([1, 2], [0, 2])); L = np.tensordot(a, T, axes=([0, 1], [0, 2])).transpose(0, 2, 1)
    return float(np.einsum('rbr->', L).real)

def main(practice=False):
    t00 = time.time(); seed = 900 if practice else 44; ok = {}
    print("THE BRANCHES HELD IN OUR TABLES, AND MEETING IN THE MIDDLE (experiment 44)" + ("   [practice]" if practice else "") + "\n")

    # ---- TOOLS
    rng = np.random.default_rng([seed, 1]); n = 10; th = rng.uniform(-np.pi, np.pi, (6, n)); psi = np.zeros(1 << n); psi[0] = 1; E = edges_of(n, line_nbr(n))
    for k in range(6): psi = list_step(psi, n, th[k], E)
    d1 = float(np.abs(np.array([(1 - walk_back(q, th, n, 10 ** 9, 1e-15)[0].answer()) / 2 for q in range(n)]) - ones(psi, n)).max())
    n = 12; th = rng.uniform(-np.pi, np.pi, (8, n)); psi = np.zeros(1 << n); psi[0] = 1; E = edges_of(n, line_nbr(n)); d2 = 0.0
    for k in range(8): psi = list_step(psi, n, th[k], E)
    true = ones(psi, n)
    for split in (2, 4, 6):
        row = Row(n, 10 ** 9, eps=1e-15)
        for k in range(split): row.turns(th[k]); row.links(); row.look(0, rng)
        for q in range(n): B, lo = walk_back(q, th[split:], n, 10 ** 9, 1e-15); d2 = max(d2, abs((1 - meet(Snap(row), B, lo)) / 2 - true[q]))
    ok[1] = d1 < 1e-8 and d2 < 1e-8
    print(f"TOOLS  nothing dropped, every unit's chance against the full list: the question's tables (10 units, 6 steps) {d1:.1e}; meeting in the middle (12 units, 8 steps, three splits) {d2:.1e}   B1 {'holds' if ok[1] else 'FAILS'}\n")

    # ---- the machine forward, in its tables: exact (the truth) and light (for meeting)
    rng = np.random.default_rng([seed, 2]); n = 100; th = rng.uniform(-np.pi, np.pi, (40, n)); qs = (30, 40, 50, 60, 70); nbr = line_nbr(n)
    exact = Row(n, 512); light = Row(n, 512, eps=1e-8); ref = {}; SL = {}; fside = {}; t0 = time.time()
    for k in range(1, 21):
        exact.turns(th[k - 1]); exact.links(); exact.look(0, rng); light.turns(th[k - 1]); light.links(); light.look(0, rng); fside[k] = (exact.side(), exact.numbers(), exact.forced)
        if k in (12, 16, 20): ref[k] = chances(exact)[list(qs)]
        if k in (8, 10, 12, 14, 16, 20): SL[k] = Snap(light)
    tf = time.time() - t0
    print(f"MACHINE  100 units in a line, wild turns, run forward 20 steps in its own tables: exact up to a side of 512 (the truth; it had cut {exact.forced:.0e} by step 20) and light (1e-8 dropped at a cut; for meeting)   [{tf:.0f} s for both]")
    print("    steps forward   " + " ".join(f"{k:>10}" for k in (8, 10, 12, 14, 16, 20)))
    print("    exact: side     " + " ".join(f"{fside[k][0]:>10,}" for k in (8, 10, 12, 14, 16, 20))); print("    exact: numbers  " + " ".join(f"{fside[k][1]:>10,}" for k in (8, 10, 12, 14, 16, 20)))
    print("    light: side     " + " ".join(f"{SL[k].side:>10,}" for k in (8, 10, 12, 14, 16, 20))); print("    light: numbers  " + " ".join(f"{SL[k].numbers:>10,}" for k in (8, 10, 12, 14, 16, 20)) + "\n")

    # ---- GROW
    log = []; walk_back(50, th[:13], n, 700, 1e-12, log); sides = [l[0] for l in log]; clean = [l[1] == 0.0 for l in log]
    ok[2] = all(sides[k] == 2 ** k for k in range(7)) and clean[7] and clean[11] and sides[7] > fside[8][0] and sides[11] > fside[12][0]
    print("GROW  the side the question's tables need for 12 digits (unit 50), by steps walked back, beside the machine's largest side after as many steps forward")
    print("    steps      " + " ".join(f"{k:>5}" for k in range(1, 14))); print("    question   " + " ".join(f"{s_ if c else '>' + str(s_):>5}" for s_, c in zip(sides, clean))); print("    machine    " + " ".join(f"{fside[k][0]:>5}" for k in range(1, 14)))
    print(f"    B2 (the question tangles faster than the machine: its side doubles at each of the first 7 steps and is larger at 8 and 12) {'holds' if ok[2] else 'FAILS'}\n")

    # ---- SAME MEMORY
    print("SAME MEMORY  the question walked back all the way, its branches held as a list of strings or as a row of tables; error of the chance against the machine's tables, 5 questions")
    print(f"    {'steps':>5} | {'blind guess':>11} | {'list 10,000':>11} | {'list 100,000':>12} {'numbers':>9} {'time each':>9} | {'tables, side 64':>15} {'numbers':>9} {'time each':>9} | {'tables, side 128':>16} {'numbers':>9} {'thrown away':>11} {'time each':>9}")
    M = {}
    for K in (12, 16, 20):
        true = ref[K]; a = np.array([(1 - ask([q], th[:K], nbr, 10 ** 4)[0]) / 2 for q in qs]); t0 = time.time(); b = np.array([(1 - ask([q], th[:K], nbr, 10 ** 5)[0]) / 2 for q in qs]); tb = (time.time() - t0) / 5
        t0 = time.time(); g64 = [walk_back(q, th[:K], n, 64)[0] for q in qs]; t64 = (time.time() - t0) / 5; t0 = time.time(); g128 = [walk_back(q, th[:K], n, 128)[0] for q in qs]; t128 = (time.time() - t0) / 5
        c64 = np.array([(1 - g.answer()) / 2 for g in g64]); c128 = np.array([(1 - g.answer()) / 2 for g in g128])
        M[K] = dict(blind=rms(true - 0.5), l4=rms(a - true), l5=rms(b - true), t64=rms(c64 - true), t128=rms(c128 - true), n64=max(g.numbers() for g in g64), n128=max(g.numbers() for g in g128))
        print(f"    {K:>5} | {M[K]['blind']:>11.4f} | {M[K]['l4']:>11.5f} | {M[K]['l5']:>12.5f} {300000:>9,} {tb:>7.1f} s | {M[K]['t64']:>15.5f} {M[K]['n64']:>9,} {t64:>7.1f} s | {M[K]['t128']:>16.5f} {M[K]['n128']:>9,} {1 - np.mean([g.kept() for g in g128]):>11.3f} {t128:>7.1f} s", flush=True)
    ok[3] = all(M[K]['n64'] <= 300000 and M[K]['l5'] / 10 <= M[K]['t64'] <= 10 * M[K]['l5'] for K in (12, 16, 20)); ok[4] = all(M[K]['t128'] < M[K]['t64'] for K in (12, 16, 20)) and M[20]['t128'] < 0.0015
    print(f"    B3 (at the same memory neither wins by ten: the tables' error is {', '.join(f"{M[K]['t64'] / M[K]['l5']:.1f}" for K in (12, 16, 20))} times the list's) {'holds' if ok[3] else 'FAILS'}   B4 (more memory helps the tables: a side of 128 is under 0.0015 at 20 steps) {'holds' if ok[4] else 'FAILS'}\n")

    # ---- MEET
    def go(K, fwd, snap=None):
        t0 = time.time(); out = []; snap = SL[fwd] if snap is None else snap
        for q in qs: B, lo = walk_back(q, th[fwd:K], n, 128); out.append((1 - meet(snap, B, lo)) / 2)
        return np.array(out), (time.time() - t0) / len(qs), B.side()
    print("MEET  the machine forward through the first steps in its tables (light), the question backward through the rest in its tables (side up to 128), joined in the middle")
    R = {}
    for K, fwd in ((16, 8), (20, 10)):
        R[K, fwd] = go(K, fwd); e = rms(R[K, fwd][0] - ref[K])
        print(f"    {K} steps as {fwd} + {K - fwd}: off the machine's tables by {e:.6f} (blind guess {rms(ref[K] - 0.5):.4f}); machine's half {SL[fwd].numbers:,} numbers, question's side {R[K, fwd][2]}; {R[K, fwd][1]:.1f} s a question", flush=True); R[K, 'err'] = e
    ok[5] = R[16, 'err'] < 1e-4 and R[20, 'err'] < 1e-4 and R[16, 8][1] < 3 and R[20, 10][1] < 3
    ok[6] = R[20, 'err'] < M[20]['l5'] / 10 and R[20, 'err'] < M[20]['t128'] / 10
    sub = Row(41, 512, eps=1e-8)
    for k in range(10): sub.turns(th[k][30:71]); sub.links(); sub.look(0, rng)
    B, lo = walk_back(20, [t[30:71] for t in th[10:20]], 41, 128); alone = (1 - meet(Snap(sub), B, lo)) / 2; whole = R[20, 10][0][2]; ok[7] = abs(alone - whole) < 1e-5
    print(f"    the 41 units around unit 50, run alone: {alone:.8f}; inside the 100 units: {whole:.8f}")
    print(f"    B5 (close to exact where the truth is known) {'holds' if ok[5] else 'FAILS'}   B6 (under a tenth of the error of either walk alone at 20 steps: the list {M[20]['l5']:.5f}, the tables {M[20]['t128']:.5f}) {'holds' if ok[6] else 'FAILS'}   B7 (size is free) {'holds' if ok[7] else 'FAILS'}\n")

    # ---- BEYOND
    print("BEYOND  past the 20 steps where the truth is known: the same number worked out by two different splits (a gauge, not a truth)")
    gaps = []
    for K, f1, f2 in ((24, 12, 14), (32, 16, 20)):
        a = go(K, f1); b = go(K, f2); gap = float(np.abs(a[0] - b[0]).max()); gaps.append(gap)
        print(f"    {K} steps as {f1} + {K - f1}: {' '.join(f'{x:.5f}' for x in a[0])}  ({a[1]:.1f} s a question)"); print(f"    {K} steps as {f2} + {K - f2}: {' '.join(f'{x:.5f}' for x in b[0])}  ({b[1]:.1f} s a question)   largest difference {gap:.5f}", flush=True)
    ok[8] = all(g < 0.001 for g in gaps); a = go(40, 20)
    print(f"    40 steps as 20 + 20: {' '.join(f'{x:.5f}' for x in a[0])}  ({a[1]:.1f} s a question; nothing to check it against)")
    print(f"    B8 (two splits agree within 0.001 at 24 and at 32 steps) {'holds' if ok[8] else 'FAILS'}")
    n16 = fside[16][1]; print(f"    for scale: the machine's own tables held {n16:,} numbers at 16 steps; by experiment 42's growth (the memory about 1.56 times a step) 32 steps would ask for about {n16 * 1.56 ** 16:.1e} numbers and 40 steps {n16 * 1.56 ** 24:.1e}")
    print("\nReading: " + ", ".join(f"B{i} {'holds' if ok[i] else 'FAILS'}" for i in sorted(ok)) + f".   [{time.time() - t00:.0f} s]")

if __name__ == '__main__': main(practice=len(sys.argv) > 1 and sys.argv[1] == 'practice')
