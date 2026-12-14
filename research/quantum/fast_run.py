"""Experiment 35: the molecule solver made faster, measured on the iron-sulfur piece of experiment 34.
Asked 2026-12-14, after "but why is it so slow?": "ok, make it faster for protein interactions."
What a faster solver serves: the metal centres inside proteins (iron-sulfur clusters and the like), the part where
electrons are tangled and ordinary methods fail. Whole-protein interactions (docking, folding) are done with other
tools; this does the hard centre of one.
Three changes (fast_lib.py), none to the answer's rules:
  (1) the energy check's norm in two steps (it cost the table size to the 4th power and was most of the reported time),
  (2) the pair step's products on all cores at once, one core each,
  (3) a new schedule: one shaken pair sweep solved loosely (5 steps a pair), then one-orbital sweeps to polish
      (one a size, two at the last size). Settings chosen on nitrogen alone, where the exact answer is known
      (scratch run, 2026-12-14: same final error as the old schedule to 1.5%, a third of its time); the iron-sulfur
      hard sector was not used to choose them.
Seen before these readings were fixed (scratch, same day): changes 1 and 2 alone on this piece at tables of 256,
start 0: 242 s as reported in experiment 34 -> 49 s, energy the same to 5e-9. The new schedule had not been run on it.

Readings fixed before the run (hard sector: 11 up, 11 down; 'atom' orbitals; tables 32, 64, 128, 256; starts 0 and 1;
reference block2's figure at tables of 1,000, -3318.74396500, an upper limit that was still moving by 0.00002):
F0  The one-orbital step is right: on the easy sector (16 up, 6 down; exact by the full list) the new schedule to
    128 and then two one-orbital sweeps with each orbital solved to 1e-11 land within 1e-8 of the exact energy.
    (A scratch run of the step had shown -4.5e-13 by another route; this is a check, not a discovery.)
F1  Same answer: at 256 the new schedule's error is no more than 10% above the old schedule's recorded error from
    the same start (experiment 34: +1.892e-03 and +1.885e-03).
F2  Faster: the whole run 32 -> 256 from start 0, timed here on this machine,
    (a) on one core takes at most half the time of the solver as experiment 34 ran it (old steps, old schedule,
        old energy check, one core), and (b) on four cores at most a quarter.
F3  What the speed buys: carried on to tables of 512, the error against block2's figure is under 0.0015 from both
    starts (the chemists' mark is 0.0016; 0.0001 is kept in hand because block2's figure is an upper limit).
    Experiment 34 reached +9.9e-04 at 512 after the fact, from one start, in 2,313 s for that size as reported.
Not a reading: the time and the numbers stored at 512.
Run: FAST_CORES=4 python fast_run.py after 0   (then: after 1)     32 -> 256 -> 512, new solver, four cores
     FAST_CORES=1 python fast_run.py one                           32 -> 256, new solver, one core, start 0
     python fast_run.py before                                     32 -> 256 as experiment 34 ran it, start 0
     python fast_run.py easy                                       F0
     python fast_run.py verdict
After the fact: FAST_CORES=4 python fast_run.py same    (the new steps with the old schedule: the same answer, timed)
Each with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1, one at a time (the price bank was being refilled beside them,
about half a core)."""
import sys, time, json; from iron_lib import *; from fast_lib import *
p = piece(); K = p['K']; up, down = p['nel']; half = ((up + down) // 2, (up + down) // 2); REF = json.load(open(os.path.join(HOME, 'ref_spin_0.json')))['e1000']
OLD = {s: json.load(open(os.path.join(HOME, f'run_atom_{s}.json')))[-1][1][0] - REF for s in (0, 1)}; CHIS = (32, 64, 128, 256)
def build(nel, sd, cls):
    h, eri, ecore = p['atom']; perm = order(h, eri, 'talk'); h2, e2 = reorder(h, eri, perm); terms, al, n = strings(h2, e2, ecore); Ws, dims = build_tables(terms, n, al)
    return cls(Ws, dims, K, win=K, nelec=nel, seed=sd)
def energy_old(m):
    """The energy check as experiment 34 ran it: the norm in one step."""
    L = m.L[0]; N = np.ones((1, 1))
    for k, a in enumerate(m.A): rows, rs = m._rows(k); L = m._close_L(m._half_L(k, L, rows, rs), a.reshape(-1, a.shape[2]), rows, m.ql[k + 1]); N = np.einsum('ab,asc,bsd->cd', N, a, a)
    return next(iter(L.values()))[0, 0, 0] / N[0, 0]
def go(m, sched, check, chis, tag):
    rows = []; T = 0.0
    for chi in chis:
        t0 = time.time(); sched(m, chi, chi == chis[-1]); e = float(check(m)); dt = time.time() - t0; T += dt; rows.append((chi, e, m.numbers(), dt))
        print(f"      tables up to {chi:3d}: energy {e:.8f}  error {e - REF:+.3e}  numbers {m.numbers():9,}  {dt:6.1f}s  (so far {T:6.1f}s, {m.matvecs} products)", flush=True)
    json.dump(rows, open(os.path.join(HOME, f'fast_{tag}.json'), 'w')); return rows
mode = sys.argv[1]
if mode == 'after':
    sd = int(sys.argv[2]); print(f"New solver, {CORES} cores, start {sd}: hard sector, 'atom' orbitals", flush=True); m = build(half, sd, Fast); rows = go(m, fast_now := (lambda m, chi, last: fast(m, chi, last, loose=5, polish=1)), lambda m: m.energy(), CHIS, f'after_{sd}')
    t0 = time.time(); fast_now(m, 512, True); e = float(m.energy()); dt = time.time() - t0; rows.append((512, e, m.numbers(), dt)); json.dump(rows, open(os.path.join(HOME, f'fast_after_{sd}.json'), 'w'))
    print(f"      tables up to 512: energy {e:.8f}  error {e - REF:+.3e}  numbers {m.numbers():9,} ({m.numbers() * 8 / 1e6:.2f} MB)  {dt:6.1f}s", flush=True)
elif mode == 'one': print(f"New solver, {CORES} core, start 0", flush=True); go(build(half, 0, Fast), lambda m, chi, last: fast(m, chi, last, loose=5, polish=1), lambda m: m.energy(), CHIS, 'one')
elif mode == 'before': print("As experiment 34 ran it (old steps, old schedule, old energy check), one core, start 0", flush=True); go(build(half, 0, Molecule), light, energy_old, CHIS, 'before')
elif mode == 'easy':
    h, eri, ecore = p['atom']; ex, ss, _, _ = exact(h, eri, ecore, (up, down)); out = []
    for sd in (0, 1):
        m = build((up, down), sd, Fast)
        for chi in (16, 32, 64, 128): fast(m, chi, chi == 128, loose=5, polish=1)
        e1 = m.energy() - ex; m.tol, m.kmax = 1e-11, 40; m.sweep1(); m.sweep1(); e2 = m.energy() - ex; out.append((e1, e2)); print(f"   start {sd}: {e1:+.2e} after the new schedule at 128, {e2:+.2e} after two exact one-orbital sweeps", flush=True)
    json.dump(out, open(os.path.join(HOME, 'fast_easy.json'), 'w'))
elif mode == 'same':
    print(f"After the fact, no pass mark: the new solver's steps ({CORES} cores, new energy check) with the OLD schedule, start 0, as experiment 34's run to 512 went. The answer should be the same; only the time changes.", flush=True)
    was = json.load(open(os.path.join(HOME, 'run_more_atom_0.json'))); m = build(half, 0, Fast); T = 0.0
    for (chi, en, _) in was:
        t0 = time.time(); light(m, chi, chi == 512); e = float(m.energy()); dt = time.time() - t0; T += dt
        print(f"      tables up to {chi:3d}: energy {e:.8f}  error {e - REF:+.3e}  from experiment 34's energy {e - en[0]:+.1e}  numbers {m.numbers():9,}  {dt:6.1f}s  (so far {T:6.1f}s)", flush=True)
elif mode == 'verdict':
    g = lambda t: json.load(open(os.path.join(HOME, f'fast_{t}.json'))); ez = g('easy'); a = {s: g(f'after_{s}') for s in (0, 1)}; one = g('one'); bef = g('before')
    f0 = all(abs(e2) < 1e-8 for _, e2 in ez); print(f"F0 {'holds' if f0 else 'FAILED'}: easy sector after two exact one-orbital sweeps: " + " / ".join(f"{e2:+.1e}" for _, e2 in ez) + "  (new schedule alone at 128: " + " / ".join(f"{e1:+.1e}" for e1, _ in ez) + ")")
    e256 = {s: a[s][3][1] - REF for s in (0, 1)}; f1 = all(e256[s] <= 1.10 * OLD[s] for s in (0, 1))
    print(f"F1 {'holds' if f1 else 'FAILED'}: error at 256, new schedule " + " / ".join(f"{e256[s]:+.3e}" for s in (0, 1)) + "; old schedule (experiment 34) " + " / ".join(f"{OLD[s]:+.3e}" for s in (0, 1)) + f"; ratio " + " / ".join(f"{e256[s] / OLD[s]:.3f}" for s in (0, 1)))
    tb = sum(r[3] for r in bef); t1 = sum(r[3] for r in one); t4 = sum(r[3] for r in a[0][:4]); fa, fb = t1 <= tb / 2, t4 <= tb / 4
    print(f"F2 (a) {'holds' if fa else 'FAILED'}: 32 -> 256 on one core {t1:.0f}s against {tb:.0f}s before: {tb / t1:.1f} times faster")
    print(f"F2 (b) {'holds' if fb else 'FAILED'}: on four cores {t4:.0f}s: {tb / t4:.1f} times faster   (the old run's energies here: " + ", ".join(f"{r[1] - REF:+.3e}" for r in bef) + ")")
    e512 = {s: a[s][4][1] - REF for s in (0, 1)}; f3 = all(e512[s] < 1.5e-3 for s in (0, 1))
    print(f"F3 {'holds' if f3 else 'FAILED'}: error at 512 " + " / ".join(f"{e512[s]:+.3e}" for s in (0, 1)) + f" against block2's upper-limit figure (mark 0.0015); that size took " + " / ".join(f"{a[s][4][3]:.0f}s" for s in (0, 1)) + f", {a[0][4][2]:,} numbers = {a[0][4][2] * 8 / 1e6:.2f} MB; whole run 32 -> 512: " + " / ".join(f"{sum(r[3] for r in a[s]):.0f}s" for s in (0, 1)))
