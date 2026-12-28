"""Experiment 56: the three machines on one job. The person: "Hece we combine our cpu/quantum computer with
wave computer". The job is experiment 55's: which way do two proteins lock together. It splits into three
parts of three different kinds, one for each machine we have built in this thread.

  the CPU            pours the two molecules into a cube of 1.2 A cells, lists the turns, and rounds the
                     answer at the end. Exact, one thing at a time.
  the wave computer  scores EVERY relative position of the two molecules at once, for one turn, by a Fourier
                     correlation: a lens's far field is a Fourier transform (textbook; the wave model of
                     experiment 52 was tested against the textbook, V1 and V5), so one pass of light scores
                     about a million shifts. Experiment 55 measured that pass at 1,123 times a shift-by-shift
                     scan.
  the quantum        searches the LIST OF TURNS for the best-scoring one. 2,628 turns fit in 12 units
  machine            (4,096 rows). Finding the largest of N by amplitude amplification is Durr and Hoyer
                     (1996): Grover for anything above a standing best, the best raised whenever the reading
                     beats it. The machine is `two_lib.One` of experiment 47's second build.

So: the CPU prepares, the wave computer scores, the quantum machine picks. What is tested is whether the
chain is correct, and where it is cheaper or dearer than the plain scan of experiment 55.

Fixed before the run. Everything about the docking is experiment 55's and unchanged (1.2 A cells, skin 2.0 A
worth +1, core -15, 2,628 turns every 20 degrees, the ligand handed over turned at random by the same seeds,
the answer rounded with 26 small turns of +/- 8 degrees). The quantum search: 12 units (4,096 rows, the
2,628 turns and 1,468 rows that are never marked), Durr-Hoyer with the usual schedule (the number of Grover
rounds drawn evenly below a bound that starts at 1 and grows by 6/5 whenever a reading fails to beat the
standing best, capped at the square root of 4,096), a budget of 400 looks, 20 tries with different seeds; a
look is one oracle call. The marked set is "score above the standing best".

HOW HONEST THE QUANTUM PART IS, said plainly. Two reflections make a Grover round: the oracle (a sign on
every marked row) and the reflection about the mean. For the DOCKING search the oracle is applied straight
to the machine's own list of numbers, because an oracle that knows 2,628 measured scores cannot be written
as a short circuit: a real machine would have to be told them, one by one. That is the whole point of
reading T4, and the cost of writing that oracle as gates is counted there. For the SEARCH THE MACHINE CAN
DO BY ITSELF (reading T5) the oracle is a rule about the row's number, and there both reflections are built
from the machine's own gates (turns, links, Toffolis, helper units) and run through the machine, so that
reading uses nothing but the machine.

Usage: python -I three_run.py DATA            the run (seed 56): 2PTC and 1PPE
       python -I three_run.py DATA practice   the practice pass (seed 900) on 1TGS, which is not in the run
DATA is the folder of structure files of experiment 55 (same checksums).

Readings, fixed before the run
T1  Each part is what it claims. The wave computer's correlation equals the exact one to machine precision
    (relative error under 1e-12). The quantum machine, running Grover built from its own gates on 1,024
    rows with one marked row, leaves at least 99% of the chance on that row and returns every helper unit
    to 0.
T2  The chain is correct: for each complex, CPU grids, a wave pass a turn, the quantum machine's pick, then
    rounding, lands on the same final pose as the plain scan of experiment 55, within 0.01 A.
T3  The quantum search is cheaper in LOOKS: over the real turn scores it finds the true best turn in at
    least 18 of 20 tries, using a mean of at most 250 looks, against 2,628 for the plain scan.
T4  And dearer in WORK: the oracle needs every turn's score, so the chain spends at least as many wave
    passes as the plain scan (2,628 against 2,628); and counted in elementary steps the quantum pick costs
    at least 50 times the CPU's scan of those same scores, because each of its looks is a Grover round of
    about 1,800 gates where the CPU's look is one comparison.
T5  Where the quantum part really wins: with an oracle the machine works out from the row's number alone
    (no measured data to load), it finds the marked row of 1,024 in the Grover count of about 25 looks,
    against 512 for an average scan: a saving of at least 10 times, with at least 99% of the chance on the
    marked row.
T6  The three bills for the same search of 4,096 things: the CPU needs 4,096 looks and holds 4,096 numbers;
    the wave computer needs about 50 passes but 4,096 CHANNELS, with at least 99% of the light on the
    marked channel; the quantum machine needs about 50 looks on 12 UNITS. Hardware grows as N for light and
    as log N for the quantum machine.

Known before the run (practice and what came before it)
- Experiment 55 (declared 1ea6055, run ebc8337): the docking itself. Its 2PTC and 1PPE both ranked first
  after rounding, 2.09 A and 2.25 A from the crystal pose. The pieces are imported from its file unchanged.
- Practice, Grover built from the machine's own gates (helper units for the many-control sign): 16 rows in
  3 rounds left 96.13% on the marked row; 64 rows in 6 rounds 99.66%; 1,024 rows in 25 rounds 99.95%, with
  35,370 gates in all (1,414 a round) and every helper back at 0, in 53 seconds.
- Practice, maximum finding over the 2,628 real turn scores of 1TGS (its best turn scored 217, the next
  212, and only one turn was within 1% of the best): with a budget of 200 looks the true best turn was
  found in 17 of 20 tries (mean 126 looks); with 400, in 20 of 20 (mean 146); with 1,000, the same 20 of 20
  and the same mean. The marks above are set from that.
- Scoring all 2,628 turns of 1TGS took 1.8 minutes of wave passes, which is the same work the plain scan
  does, and the quantum search then runs on numbers that already exist. One Grover round written as gates
  at 12 units is about 1,786 gates, so 148 looks is about 264,000 gates against the CPU's 2,628
  comparisons: about 100 times more. The first version of this file marked T4 on wall-clock instead, which
  held only by a tenth of a second and said nothing; it was changed before the run and practice run again.
- Limits: the quantum machine is a simulation and nothing ran on a real quantum computer; the wave computer
  is a simulation and nothing ran on light; the docking oracle is applied to the machine's numbers rather
  than built from gates, which no real machine could do for free (T4 counts what it would cost); the
  Durr-Hoyer schedule is the usual one, not tuned here; two complexes; a look is counted as one oracle
  call, which hides that a real oracle call is itself a circuit.
"""
import sys, time, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from bind_run import (read_pdb, radii, rotations, rotmat, draw_turn, box_for, dock, refine, pose_of, rmsd,
                      receptor_grid, ligand_grid, cluster, STEP, TURN_STEP)
from wave_run import search as wave_search
from two_lib import One

CASES = (('2ptc', 'E', 'I', 'trypsin with its inhibitor'), ('1ppe', 'E', 'I', 'trypsin with a squash inhibitor'))
PRACTICE = (('1tgs', 'Z', 'I', 'trypsinogen with a pancreatic inhibitor'),)
ROWS, BUDGET, TRIES = 4096, 400, 20

# ---- the quantum machine: Grover from its own gates ----

def mcz(m, ctrl, anc):
    """A sign on the one row where every control unit reads 1, from the machine's own gates and helper units."""
    k = len(ctrl)
    if k == 1: return m.sign(ctrl[0])
    if k == 2: return m.link(ctrl[0], ctrl[1])
    m.toffoli(ctrl[0], ctrl[1], anc[0])
    for i in range(2, k - 1): m.toffoli(ctrl[i], anc[i - 2], anc[i - 1])
    m.link(ctrl[k - 1], anc[k - 3])
    for i in range(k - 2, 1, -1): m.toffoli(ctrl[i], anc[i - 2], anc[i - 1])
    m.toffoli(ctrl[0], ctrl[1], anc[0])

def mark_row(m, x, data, anc):
    """A sign on row x alone: a rule about the row's number, so the machine needs no data."""
    zero = [u for j, u in enumerate(data) if not (x >> (len(data) - 1 - j)) & 1]
    for u in zero: m.flip(u)
    mcz(m, data, anc)
    for u in zero: m.flip(u)

def diffuse(m, data, anc):
    """The reflection about the mean."""
    for u in data: m.mix(u)
    for u in data: m.flip(u)
    mcz(m, data, anc)
    for u in data: m.flip(u)
    for u in data: m.mix(u)

def grover_on_machine(k, x, run=True, seed=56):
    """Grover for one marked row among 2^k, built from the machine's gates. Returns the machine and its rounds."""
    data = list(range(k)); anc = list(range(k, k + max(1, k - 2))); rounds = int(round(np.pi / 4 * np.sqrt(1 << k)))
    m = One(k + len(anc), budget=8_388_608, seed=seed)
    for u in data: m.mix(u)
    for _ in range(rounds): mark_row(m, x, data, anc); diffuse(m, data, anc)
    if run: m.run()
    return m, rounds, data, anc

def durr_hoyer(scores, rng, budget=BUDGET, rows=ROWS):
    """Maximum finding (Durr and Hoyer, 1996). The oracle is a sign on the rows above the standing best,
    applied straight to the machine's numbers; the reflection about the mean is the same arithmetic the
    machine's diffuser does. Returns the row it settles on and the looks it spent."""
    flat = np.ones(rows) / np.sqrt(rows); y = int(rng.integers(len(scores))); best = scores[y]; looks = 0; bound = 1.0
    while looks < budget:
        marked = scores > best
        if not marked.any(): break
        rounds = min(int(rng.integers(0, max(1, int(min(bound, np.sqrt(rows)))))) + 1, budget - looks)
        if rounds <= 0: break
        psi = flat.copy(); sign = np.ones(rows); sign[:len(scores)][marked] = -1
        for _ in range(rounds): psi = psi * sign; psi = 2 * psi.mean() - psi
        looks += rounds; p = psi ** 2; j = int(rng.choice(rows, p=p / p.sum()))
        if j < len(scores) and scores[j] > best: best, y, bound = scores[j], j, 1.0
        else: bound = min(bound * 6 / 5, np.sqrt(rows))
    return y, looks

# ---- the chain ----

def turn_scores(R, L, rots, n, lo):
    """The wave computer's part: one pass a turn, each pass scoring every shift. Returns the best score a
    turn, the cell it sat in, and the seconds spent."""
    t0 = time.time(); out = dock(R, L, rots, n, lo, keep=1); sc = np.full(len(rots), -np.inf); cell = np.zeros(len(rots), int)
    for v, i, c in out: sc[i], cell[i] = v, c
    return sc, cell, time.time() - t0

def main():
    DATA = sys.argv[1]; MODE = sys.argv[2] if len(sys.argv) > 2 else 'run'; RUN = MODE == 'run'; SEED = 56 if RUN else 900; T0 = time.time(); HOLD = {}
    def say(*a): print(*a, flush=True)
    def verdict(nm, ok, text): HOLD[nm] = bool(ok); say(f"  {nm}: {'HOLD' if ok else 'FAIL'}. {text}")
    def path(p): return f"{DATA}/{p}.pdb"
    cases = CASES if RUN else PRACTICE; rots = rotations(TURN_STEP)
    say(f"Experiment 56: the CPU, the wave computer and the quantum machine on one job. Mode: {MODE}; seed {SEED}.\n")
    say(f"The job: docking, as in experiment 55. {len(rots):,} turns, about a million shifts a turn.\n")

    say("T1. Each part on its own.")
    pdb, rc, lc, what = cases[0]; R = read_pdb(path(pdb), rc); L = read_pdb(path(pdb), lc); n, lo = box_for(R, L, STEP)
    GR = receptor_grid(R['xyz'], radii(R), lo, n, STEP); GL = ligand_grid(L['xyz'], radii(L), lo, n, STEP)
    wave = np.fft.irfftn(np.fft.rfftn(GR) * np.conj(np.fft.rfftn(GL)), (n, n, n), axes=(0, 1, 2))
    exact = np.zeros((n, n, n)); cells = np.array(np.nonzero(GL)).T
    for j in range(200):                                          # 200 shifts checked the slow way, cell by cell
        s3 = np.unravel_index(j * 7919 % (n ** 3), (n, n, n)); d = (cells + np.array(s3)) % n; exact[s3] = GR[d[:, 0], d[:, 1], d[:, 2]].sum()
    picked = [np.unravel_index(j * 7919 % (n ** 3), (n, n, n)) for j in range(200)]; err = max(abs(wave[p] - exact[p]) for p in picked) / max(abs(wave[p]) for p in picked)
    say(f"  the wave computer: one pass scores {n ** 3:,} shifts; against 200 of them worked out cell by cell, the worst is off by {err:.1e} of the largest")
    k = 10; x = (1 << k) * 2 // 3; t0 = time.time(); m, rounds, data, anc = grover_on_machine(k, x, seed=SEED); p = np.abs(m.psi) ** 2; rowsp = p.reshape(1 << k, -1).sum(1); clean = float(p.reshape(1 << k, -1)[:, 0].sum())
    say(f"  the quantum machine: {k} units ({1 << k:,} rows) and {len(anc)} helpers, {rounds} rounds, {len(m.G):,} gates, {time.time() - t0:.0f} s;")
    say(f"    the marked row holds {rowsp[x] * 100:.2f}% of the chance (a blind pick gives {100 / (1 << k):.2f}%), the next best {np.sort(rowsp)[-2] * 100:.2f}%; the helpers are back at 0 for {clean * 100:.1f}% of it")
    say(f"  the CPU: it must look at all {len(rots):,} turns, one at a time, and holds every number exactly")
    verdict('T1', err < 1e-12 and rowsp[x] >= 0.99 and clean > 0.999, f"the wave pass is off by {err:.1e} (mark: under 1e-12); the marked row holds {rowsp[x] * 100:.2f}% (mark: 99%); helpers clean {clean * 100:.1f}%.")

    say("\nT2/T3/T4. The chain, end to end.")
    same, looks_all, found_all, passes_chain, passes_scan, t_chain, t_scan = [], [], [], 0, 0, 0.0, 0.0
    for ci, (pdb, rc, lc, what) in enumerate(cases):
        R = read_pdb(path(pdb), rc); L = read_pdb(path(pdb), lc); truth = L['xyz'].copy()
        S = draw_turn(np.random.default_rng((56 if RUN else 900) + ci)); c = truth.mean(0); M = dict(L); M['xyz'] = (S @ (truth - c).T).T + c
        n, lo = box_for(R, M, STEP); sc, cell, t_wave = turn_scores(R, M, rots, n, lo); passes_chain += len(rots); passes_scan += len(rots)
        say(f"  {pdb.upper()} {what}: box {n}; the wave computer scored every turn in {t_wave / 60:.1f} min ({len(rots):,} passes)")
        # the CPU's own way: look at every turn's score
        t0 = time.time(); best_cpu = int(np.argmax(sc)); t_cpu_pick = time.time() - t0
        # the quantum machine's way
        t0 = time.time(); picks = [durr_hoyer(sc, np.random.default_rng(1000 + ci * 100 + s)) for s in range(TRIES)]; t_q = time.time() - t0
        got = sum(1 for y, _ in picks if y == best_cpu); looks = float(np.mean([lk for _, lk in picks])); found_all.append(got); looks_all.append(looks)
        say(f"    the quantum machine picked the same turn as the CPU in {got} of {TRIES} tries, using a mean of {looks:.0f} looks against the CPU's {len(rots):,}; {t_q:.1f} s for all {TRIES}")
        pose_cpu = refine(R, M, [(float(sc[best_cpu]), tuple(rots[best_cpu]), int(cell[best_cpu]))], n, lo)[0]
        yq = picks[0][0]; pose_q = refine(R, M, [(float(sc[yq]), tuple(rots[yq]), int(cell[yq]))], n, lo)[0]
        Pc = pose_of(M, pose_cpu[1], pose_cpu[2], n); Pq = pose_of(M, pose_q[1], pose_q[2], n); gap = rmsd(Pc, Pq); same.append(gap)
        say(f"    after rounding: the plain scan's pose is {rmsd(Pc, truth):.2f} A from the crystal one, the chain's {rmsd(Pq, truth):.2f} A; the two are {gap:.3f} A apart")
        t_chain += t_wave + t_q / TRIES; t_scan += t_wave + t_cpu_pick
    verdict('T2', max(same) <= 0.01, f"the chain and the plain scan land on the same pose, {max(same):.3f} A apart at worst (mark: 0.01 A).")
    verdict('T3', min(found_all) >= 18 and max(looks_all) <= 250, f"the true best turn found in {min(found_all)} of {TRIES} at worst (mark: 18), using a mean of {max(looks_all):.0f} looks at worst (mark: 250), against {len(rots):,}.")
    gates_round = len(grover_on_machine(12, 0, run=False)[0].G) // int(round(np.pi / 4 * 64))   # one round written as gates, counted without running
    say(f"  the chain spent {passes_chain:,} wave passes, the plain scan {passes_scan:,}: the same, because the oracle can only mark a turn whose score is already known")
    say(f"  written as gates at 12 units, one Grover round is about {gates_round:,} gates, and the machine would also have to be told all {len(rots):,} scores, one by one")
    ops_q = max(looks_all) * gates_round + len(rots); ops_cpu = len(rots); ratio = ops_q / ops_cpu
    say(f"  in elementary steps the quantum pick costs about {ops_q:,.0f} (its looks as gates, plus being told the {len(rots):,} scores) against the CPU's {ops_cpu:,} comparisons: {ratio:.0f} times more")
    say(f"  wall-clock, reported not marked: the chain {t_chain / 60:.2f} min, the plain scan {t_scan / 60:.2f} min (the wave passes are nearly all of both)")
    verdict('T4', passes_chain >= passes_scan and ratio >= 50, f"wave passes {passes_chain:,} against {passes_scan:,} (mark: no fewer); the quantum pick costs {ratio:.0f} times the CPU's scan in elementary steps (mark: 50).")

    say("\nT5. A search the quantum machine can do by itself, with no data to load.")
    scan_looks = (1 << k) / 2; saving = scan_looks / rounds
    say(f"  the rule 'the row's number is {x}' needs no data: both reflections are the machine's own gates")
    say(f"  {rounds} looks against {scan_looks:,.0f} for an average scan of {1 << k:,} rows: {saving:.0f} times fewer, with {rowsp[x] * 100:.2f}% of the chance on the marked row")
    verdict('T5', saving >= 10 and rowsp[x] >= 0.99, f"{saving:.0f} times fewer looks (mark: 10) and {rowsp[x] * 100:.2f}% on the marked row (mark: 99%).")

    say("\nT6. The same search of 4,096 things, each machine's bill.")
    t0 = time.time(); light, passes = wave_search(ROWS, ROWS // 3); t_w = time.time() - t0; qrounds = int(round(np.pi / 4 * np.sqrt(ROWS)))
    say(f"  the CPU            : {ROWS:,} looks, {ROWS:,} numbers held")
    say(f"  the wave computer  : {passes} passes, but {ROWS:,} channels of hardware; {light[ROWS // 3] * 100:.2f}% of the light on the marked channel ({t_w * 1000:.0f} ms)")
    say(f"  the quantum machine: about {qrounds} looks on {int(np.log2(ROWS))} units; its hardware grows as the logarithm, the wave computer's as the number itself")
    verdict('T6', light[ROWS // 3] >= 0.99 and passes <= 60 and qrounds <= 60, f"the wave search puts {light[ROWS // 3] * 100:.2f}% of the light on the marked channel in {passes} passes (marks: 99%, 60); the quantum machine about {qrounds} looks on {int(np.log2(ROWS))} units.")

    say(f"\nSummary: {sum(HOLD.values())} of {len(HOLD)} readings hold: " + ", ".join(f"{a} {'HOLD' if b else 'FAIL'}" for a, b in sorted(HOLD.items(), key=lambda t: int(t[0][1:]))) + f". {(time.time() - T0) / 60:.1f} minutes. A simulation: nothing ran on light and nothing ran on a real quantum computer.")

if __name__ == '__main__': main()
