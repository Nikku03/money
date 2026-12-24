"""Experiment 51: a protein-folding problem for the machine, of the kind real quantum computers have been given.
The model is the classic toy of folding (Lau and Dill 1989): a chain of beads of two kinds, oily (H) and
water-loving (P), laid on a square grid; a fold is good when oily beads that are not neighbours along the chain
sit next to each other (each such contact counts -1), and two beads may not share a square. Finding the best
fold is hard in general (Berger and Leighton 1998). Real machines were given the same kind of problem with other
grids and contact tables: IBM folded a 10-amino-acid chain on 22 simulated qubits and a 7-amino-acid one on 9
real qubits (Robert, Barkoutsos, Woerner, Tavernelli, npj Quantum Information 7, 38, 2021), IonQ and Kipu up to
12 amino acids on 33 real qubits (arXiv 2506.07866, 2025), each fold written as two qubits for every bond, as
here. The routine is IBM's kind: a circuit of turns and links makes whole readings, each reading is a fold, an
ordinary computer scores the folds, and the angles are turned so that the best fifth of the readings improves
(SPSA on CVaR). Nothing here is new to science; nothing ran on a real quantum computer; and a bead chain on a
grid is a cartoon of a protein, not a protein.

Usage: python fold_run.py            the run (the standard 20-bead benchmark chain HPHPPHHPHPPHPHHPPHPH and a
                                     12-bead window of it; seeds 51000 + s)
       python fold_run.py practice   the practice pass (a random 20-bead chain from seed 900 and a 12-bead window
                                     of it; seeds 900000 + s)

Fixed before the run: two qubits for every bond after the first (20 qubits for 12 beads, 36 for 20); a penalty of
3 for every pair of beads on one square; the routine with 2 layers, a last layer of turns, 100 readings and 100
steps at 12 beads (20,000 folds scored), 200 readings and 300 steps at 20 beads (120,000), step sizes a 0.15
and c 0.2 for every version (my first choice; a grid of twelve on three practice chains showed only noise);
three versions: no links (no tangling: every qubit a coin of its own), links along the line (light tangling,
run in tables), random pairs (heavy tangling, run on the full list, 12 beads only); beside it blind tries and an
ordinary search (simulated annealing on the same bits) with the same number of folds scored. The 12-bead chain
is the 12-bead window of the 20-bead chain whose best fold is rarest among all its strings (the first, on ties).

Readings, fixed before the run:
  P1  The model is right. (a) The 12-bead chain has 30,073 valid strings (the known 120,292 self-avoiding walks
      of 11 steps, over 4); no string with beads on one square scores better than the best valid fold; scoring
      every string and walking every fold agree on the best energy and on the number of best folds. (b) The
      20-bead chain has 83,779,155 folds (the known 335,116,620 over 4), and the benchmark chain's best energy
      is -9, the published best.
  P2  The machine runs the routine exactly: every circuit in tables has a meter of 1 (within 1e-9) at 20 and at
      36 qubits, and no machine holds more numbers than its budget.
  P3  12 beads, against blind tries (30 seeds each): the routine's count of seeds that reach the best fold,
      without links and with links along the line, is within 8 of the blind tries' count: no better than
      guessing at this size.
  P4  12 beads, does tangling help: the counts with and without links are within 8 of each other of 30. Heavy
      tangling (5 seeds) is reported.
  P5  The ordinary search does at least as well as every version of the routine: at 12 beads its count is at
      least theirs; at 20 beads its mean best energy is lower.
  P6  20 beads, 36 qubits (10 seeds each): no version of the routine reaches the best fold; the ordinary
      search reaches it in 3 or more of 10.

Known before the readings were fixed (practice, kept in out/fold_practice.out; the benchmark chain was not
run through anything before this file was committed, and its published best of -9 is as I recall it from the
literature, Unger and Moult 1993): the practice chain HHPHPHPHHHHHHPHHHPHP has 83,779,155 folds, best -10
(136 folds); its 12-bead window HPHPHHHHHHPH has best -6 (4 strings of 1,048,576; 20,000 blind tries reach
one with chance 0.07). Practice gave 6 of 6: at 12 beads the routine reached the best fold in 2 of 30 without
links, 5 of 30 with links along the line and 0 of 5 with heavy tangling, blind tries in 2 of 30, the ordinary
search in 25 of 30; at 20 beads the routine's best was -9 once in 20 runs, never -10 (with links most of its
last readings were not valid folds at all: 2% valid), the ordinary search reached -10 in 5 of 10. First
guesses that practice showed wrong: one early trial on one chain with 10 seeds had the linked version at 10 of
10 and the unlinked at 3 of 10, which looked like tangling helping; a grid of twelve step sizes on three chains
(8 seeds each) then gave 10 to 21 of 24 for both with no pattern, so P4 expects no difference. The first fold
walk had a wrong overlap check (an assertion caught it), and the first check of all 20-bead folds ran out of
memory (it now works in batches). In P5 the heavy version's count (5 seeds) is compared by share. The mode
`smoke` is a quick trial with few seeds.
"""
import sys, time, numpy as np
sys.path.insert(0, '.')
from two_lib import One

DX = np.array([1, 0, -1, 0]); DY = np.array([0, 1, 0, -1]); LAM = 3; DX16 = DX.astype(np.int16); DY16 = DY.astype(np.int16)

def positions(dirs):
    """dirs (M, N-2): the directions of bonds 2..N-1 (the first bond is fixed along +x). Returns x, y (M, N)."""
    M = dirs.shape[0]; sx = np.concatenate([np.zeros((M, 1), np.int16), np.ones((M, 1), np.int16), DX16[dirs]], 1); sy = np.concatenate([np.zeros((M, 2), np.int16), DY16[dirs]], 1)
    return np.cumsum(sx, 1, dtype=np.int16), np.cumsum(sy, 1, dtype=np.int16)
def score(seq, dirs):
    """Contacts between oily beads that are neighbours on the grid but not along the chain, and beads on one square."""
    N = len(seq); x, y = positions(dirs); M = dirs.shape[0]; over = np.zeros(M, int); con = np.zeros(M, int)
    for i in range(N):
        for j in range(i + 2, N, 2): over += (x[:, i] == x[:, j]) & (y[:, i] == y[:, j])
        if seq[i] == 'H':
            for j in range(i + 3, N, 2):
                if seq[j] == 'H': con += (np.abs(x[:, i] - x[:, j]) + np.abs(y[:, i] - y[:, j])) == 1
    return con, over
def energy(seq, bits):
    """bits (M, 2(N-2)) of 0/1: two for each free bond. Energy = -contacts + LAM x overlaps."""
    dirs = bits[:, 0::2].astype(int) * 2 + bits[:, 1::2]; con, over = score(seq, dirs); return -con + LAM * over, over == 0
def all_bits(n, lo, hi): idx = np.arange(lo, hi, dtype=np.int64); return ((idx[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.uint8)
def table(seq):
    """Every bitstring's energy (chains of 12 beads or fewer)."""
    n = 2 * (len(seq) - 2); E = np.empty(1 << n, np.int16); V = np.empty(1 << n, bool)
    for lo in range(0, 1 << n, 1 << 17): e, v = energy(seq, all_bits(n, lo, min(1 << n, lo + (1 << 17)))); E[lo: lo + e.size] = e; V[lo: lo + e.size] = v
    return E, V
def enumerate_folds(seq, rows=400_000):
    """Every self-avoiding fold with the first bond fixed, level by level: their number, the best energy, how many reach it."""
    N = len(seq); front = np.zeros((1, 0), np.int8)
    def grow(d):
        M = d.shape[0]; d4 = np.repeat(d, 4, 0); new = np.tile(np.arange(4, dtype=np.int8), M); d4 = np.concatenate([d4, new[:, None]], 1); x, y = positions(d4.astype(int)); ok = np.ones(d4.shape[0], bool); k = d4.shape[1] + 1
        for i in range(k - 2, -1, -2): ok &= ~((x[:, i] == x[:, k]) & (y[:, i] == y[:, k]))
        return d4[ok]
    split = min(N - 2, 9)
    for _ in range(split): front = grow(front)
    total = 0; best = 0; nbest = 0; keep = None; chunk = max(1, int(rows / 2.7 ** (N - 2 - split)))
    for lo in range(0, front.shape[0], chunk):
        d = front[lo: lo + chunk]
        for _ in range(N - 2 - split): d = grow(d)
        con, over = score(seq, d.astype(int)); assert not over.any(); total += d.shape[0]; b = int(con.max()) if d.shape[0] else 0
        if b > best: best, nbest, keep = b, int((con == b).sum()), d[con == b][0].copy()
        elif b == best: nbest += int((con == b).sum())
    return total, -best, nbest, keep

def links_of(kind, n, L, rng):
    if kind == 'none': return [[] for _ in range(L)]
    if kind == 'line': return [[(a, a + 1) for a in range(n - 1)] for _ in range(L)]
    return [[(int(p[j]), int(p[j + 1])) for j in range(0, n - 1, 2)] for p in (rng.permutation(n) for _ in range(L))]     # 'pairs'
def readings(n, links, theta, shots, seed, force=None):
    """One run of the machine: layers of turns and links, a last layer of turns, then `shots` whole readings."""
    m = One(n, seed=seed)
    for l, ll in enumerate(links):
        for u in range(n): m.turn(u, theta[l, u])
        for a, b in ll: m.link(a, b)
    for u in range(n): m.turn(u, theta[-1, u])
    m.run(force=force); out, meter = m.read(shots); return out.astype(np.uint8), meter, m
def cvar(E, alpha): k = max(1, int(np.ceil(alpha * E.size))); return float(np.sort(E)[:k].mean())
def fold_routine(seq, kind, seed, L=2, shots=100, iters=100, alpha=0.2, a=0.15, c=0.2, force=None):
    """The variational routine real machines were given: sample folds from a circuit, score them on an ordinary
    computer, and turn the circuit's angles so that the best fifth of the samples gets better (SPSA on CVaR)."""
    n = 2 * (len(seq) - 2); rng = np.random.default_rng(seed); links = links_of(kind, n, L, rng); theta = rng.uniform(-0.1, 0.1, (L + 1, n)); theta[0] += np.pi / 2
    best = (10 ** 6, None); evals = 0; hist = []; meter_min = 1.0; peak = 0; call = 0
    for k in range(iters):
        ak = a / (k + 1 + 0.1 * iters) ** 0.602 * (1 + 0.1 * iters) ** 0.602; ck = c / (k + 1) ** 0.101; d = rng.choice([-1.0, 1.0], theta.shape); f = []
        for sgn in (1, -1):
            call += 1; out, meter, m = readings(n, links, theta + sgn * ck * d, shots, seed * 100003 + call, force); E, V = energy(seq, out); evals += shots; meter_min = min(meter_min, meter); peak = max(peak, m.peak); f.append(cvar(E, alpha))
            if V.any() and E[V].min() < best[0]: i = np.nonzero(V)[0][np.argmin(E[V])]; best = (int(E[i]), out[i].copy())
        g = (f[0] - f[1]) / (2 * ck); theta = theta - ak * np.clip(g, -5, 5) * d; hist.append(min(f)); vlast = float(V.mean())
    return dict(best=best[0], bits=best[1], evals=evals, meter=meter_min, peak=peak, hist=hist, way=m.way, valid_last=vlast, budget=m.budget)
def blind(seq, evals, seed):
    n = 2 * (len(seq) - 2); rng = np.random.default_rng(seed); best = 10 ** 6
    for lo in range(0, evals, 20000):
        b = rng.integers(0, 2, (min(20000, evals - lo), n), dtype=np.uint8); E, V = energy(seq, b)
        if V.any(): best = min(best, int(E[V].min()))
    return best
def anneal(seq, evals, seed, T0=2.0, T1=0.1, chains=20):
    """An ordinary search with the same number of scorings: `chains` folds, each changing one bit at a time and
    keeping a worse fold now and then, less and less often."""
    n = 2 * (len(seq) - 2); rng = np.random.default_rng(seed); b = rng.integers(0, 2, (chains, n), dtype=np.uint8); E, V = energy(seq, b); best = int(E[V].min()) if V.any() else 10 ** 6; steps = evals // chains - 1
    for t in range(steps):
        T = T0 * (T1 / T0) ** (t / max(1, steps - 1)); j = rng.integers(0, n, chains); nb = b.copy(); nb[np.arange(chains), j] ^= 1; En, Vn = energy(seq, nb)
        acc = (En <= E) | (rng.random(chains) < np.exp(-(En - E) / T)); b[acc] = nb[acc]; E = np.where(acc, En, E)
        if Vn.any(): best = min(best, int(En[Vn].min()))
    return best

def draw(seq, bits):
    """A small picture of a fold: beads as H or P, bonds as - and |."""
    dirs = (bits[0::2].astype(int) * 2 + bits[1::2])[None]; x, y = positions(dirs); x = x[0] - x.min(); y = y[0] - y.min(); g = [[' '] * (2 * int(x.max()) + 1) for _ in range(2 * int(y.max()) + 1)]
    for i in range(len(seq)):
        g[2 * int(y[i])][2 * int(x[i])] = seq[i]
        if i: g[int(y[i] + y[i - 1])][int(x[i] + x[i - 1])] = '-' if y[i] == y[i - 1] else '|'
    return '\n'.join('      ' + ''.join(r).rstrip() for r in reversed(g))

def main():
    MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'
    if MODE == 'run': SEQ20 = 'HPHPPHHPHPPHPHHPPHPH'; BASE = 51000; PUBLISHED = -9
    else: SEQ20 = ''.join(np.random.default_rng(900).choice(['H', 'P'], 20, p=[0.55, 0.45])); BASE = 900000; PUBLISHED = None
    S12, S20, H12 = (30, 10, 5) if MODE != 'smoke' else (3, 2, 1)
    T0 = time.time(); HOLD = {}; PEAKS = []; METERS = []
    def say(*a): print(*a, flush=True)
    def verdict(name, ok, text): HOLD[name] = bool(ok); say(f"  {name}: {'HOLD' if ok else 'FAIL'}. {text}")
    say(f"Experiment 51: folding a chain of beads with the machine. Mode: {MODE}. The 20-bead chain: {SEQ20}.\n")

    # P1
    say("P1. The model.")
    wins = []
    for w in range(9):
        s12 = SEQ20[w: w + 12]; E, V = table(s12); opt = int(E[V].min()); wins.append((int((E[V] == opt).sum()), w, s12, opt, int(V.sum()), int(E.min())))
    g12, w12, SEQ12, OPT12, valid12, allmin12 = min(wins); tot12, walk12, nb12, _ = enumerate_folds(SEQ12)
    say(f"  the nine 12-bead windows: best strings {[x[0] for x in wins]}; chosen: beads {w12 + 1} to {w12 + 12}, {SEQ12}")
    say(f"  (a) {SEQ12}: valid strings {valid12:,} of {1 << 20:,}; best valid fold {OPT12}, best over all strings {allmin12}; by walking every fold: {tot12:,} folds, best {walk12}, best folds {nb12} (by scoring every string: {g12}); a blind try reaches a best fold with chance {g12 / 2 ** 20:.6f}, so 20,000 tries do with chance {1 - (1 - g12 / 2 ** 20) ** 20000:.2f}")
    t0 = time.time(); tot20, OPT20, nb20, keep20 = enumerate_folds(SEQ20)
    say(f"  (b) {SEQ20}: {tot20:,} folds, best {OPT20}, best folds {nb20}; {time.time() - t0:.0f} s. One of the best folds:\n" + draw(SEQ20, np.array([[d >> 1, d & 1] for d in keep20]).reshape(-1)))
    verdict('P1', valid12 == 30073 and allmin12 == OPT12 and walk12 == OPT12 and tot12 == 30073 and nb12 == g12 and tot20 == 83779155 and (PUBLISHED is None or OPT20 == PUBLISHED), f"12 beads {valid12:,} strings, best {OPT12} both ways; 20 beads {tot20:,} folds, best {OPT20}" + (f" (published {PUBLISHED})." if PUBLISHED is not None else "."))

    def runs(seq, kind, seeds, shots, iters, force):
        t0 = time.time(); res = [fold_routine(seq, kind, BASE + s, shots=shots, iters=iters, force=force) for s in range(seeds)]
        for r in res: PEAKS.append((r['peak'], r['budget'])); METERS.append(r['meter']) if r['way'] == 'tables' else None
        return res, (time.time() - t0) / seeds

    # 12 beads
    say(f"\n12 beads, 20 qubits ({SEQ12}; best {OPT12}); 20,000 folds scored in every run.")
    r12 = {}
    for kind, force, seeds, name in (('none', 'tables', S12, 'no links'), ('line', 'tables', S12, 'links along the line'), ('pairs', None, H12, 'random pairs (heavy)')):
        res, sec = runs(SEQ12, kind, seeds, 100, 100, force); r12[kind] = res
        say(f"  the routine, {name:<22}: reached the best fold in {sum(r['best'] == OPT12 for r in res)} of {seeds}; best found from {min(r['best'] for r in res)} to {max(r['best'] for r in res)}; valid among the last readings {np.mean([r['valid_last'] for r in res]):.2f}; the best fifth went from {np.mean([r['hist'][0] for r in res]):+.2f} to {np.mean([r['hist'][-1] for r in res]):+.2f}; by {res[0]['way']}; {sec:.0f} s a run")
    bl12 = [blind(SEQ12, 20000, BASE + s) for s in range(S12)]; sa12 = [anneal(SEQ12, 20000, BASE + s) for s in range(S12)]
    cn, cl, cb, cs = sum(r['best'] == OPT12 for r in r12['none']), sum(r['best'] == OPT12 for r in r12['line']), sum(x == OPT12 for x in bl12), sum(x == OPT12 for x in sa12); ch = sum(r['best'] == OPT12 for r in r12['pairs'])
    say(f"  blind tries                       : reached the best fold in {cb} of {S12}\n  an ordinary search                : reached the best fold in {cs} of {S12}")
    verdict('P3', abs(cn - cb) <= 8 and abs(cl - cb) <= 8, f"no links {cn}, links along the line {cl}, blind tries {cb}, of {S12}.")
    verdict('P4', abs(cl - cn) <= 8, f"with links {cl}, without {cn}, of {S12}; heavy tangling {ch} of {H12}.")

    # 20 beads
    say(f"\n20 beads, 36 qubits ({SEQ20}; best {OPT20}); 120,000 folds scored in every run.")
    r20 = {}
    for kind, name in (('none', 'no links'), ('line', 'links along the line')):
        res, sec = runs(SEQ20, kind, S20, 200, 300, None); r20[kind] = res
        say(f"  the routine, {name:<22}: best found {[r['best'] for r in res]}; reached the best fold in {sum(r['best'] == OPT20 for r in res)} of {S20}; valid among the last readings {np.mean([r['valid_last'] for r in res]):.2f}; the best fifth went from {np.mean([r['hist'][0] for r in res]):+.2f} to {np.mean([r['hist'][-1] for r in res]):+.2f}; by {res[0]['way']}; {sec:.0f} s a run")
    bl20 = [blind(SEQ20, 120000, BASE + s) for s in range(S20)]; t0 = time.time(); sa20 = [anneal(SEQ20, 120000, BASE + s) for s in range(S20)]
    say(f"  blind tries                       : best found {bl20}\n  an ordinary search                : best found {sa20}; reached the best fold in {sum(x == OPT20 for x in sa20)} of {S20}; {(time.time() - t0) / S20:.0f} s a run")
    bestrun = min(r20['none'] + r20['line'], key=lambda r: r['best']); say(f"  the routine's best fold ({bestrun['best']}):\n" + draw(SEQ20, bestrun['bits']))
    m_none, m_line, m_sa = np.mean([r['best'] for r in r20['none']]), np.mean([r['best'] for r in r20['line']]), np.mean(sa20)
    verdict('P5', cs >= cn and cs >= cl and (cs * H12 >= ch * S12) and m_sa < m_none and m_sa < m_line, f"12 beads: search {cs}, routine {cn} and {cl} of {S12} (heavy {ch} of {H12}); 20 beads, mean best energy: search {m_sa:+.2f}, routine {m_none:+.2f} and {m_line:+.2f}.")
    reach = sum(r['best'] == OPT20 for r in r20['none'] + r20['line']); verdict('P6', reach == 0 and sum(x == OPT20 for x in sa20) >= 3, f"the routine reached the best fold in {reach} of {2 * S20} runs; the ordinary search in {sum(x == OPT20 for x in sa20)} of {S20}.")
    over = [(p, b) for p, b in PEAKS if p > b]
    verdict('P2', min(METERS) >= 1 - 1e-9 and not over, f"{len(METERS)} runs in tables, the lowest meter {min(METERS):.12f}; {len(PEAKS)} runs, over budget {len(over)}.")
    n20 = 2 * (len(SEQ20) - 2); say(f"\nFor a real machine the 20-bead routine is small: {n20} qubits, {3 * n20} turns and {2 * (n20 - 1)} two-qubit links in a circuit.")
    say(f"Summary: {sum(HOLD.values())} of {len(HOLD)} readings hold: " + ", ".join(f"{k} {'HOLD' if v else 'FAIL'}" for k, v in sorted(HOLD.items())) + f". {time.time() - T0:.0f} s. Nothing ran on a real quantum computer.")

if __name__ == '__main__': main()
