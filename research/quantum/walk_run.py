"""Experiment 16, part 2: no stored tables. The state is the lit arrangements and how many signed walkers sit on
each (walk_lib.py); the question is whether cancelling plus against minus (interference) is what makes it work,
and whether it needs less memory than the tables.

DECLARED before any run below was read (2026-12-12). Small water (7 orbitals, 441 arrangements) was tried first
while the program was written (2,000 walkers: cancelling on -0.0001 from exact in two starts, off +0.005 with
single readings off by 0.1 and more); it is run again here but is not a test.

Molecules (Hartree-Fock orbitals in energy order, the starting arrangement is the Hartree-Fock one; the molecules
of experiment 14, mol2_lib.py):
   h2os   water, small basis        7 orbitals      441 arrangements    exact from PySCF
   n2s    nitrogen, small basis    10 orbitals   14,400 arrangements    exact from PySCF
   h2o    water, 6-31G             13 orbitals    1,656,369             exact from PySCF
   n2     nitrogen, 6-31G, 2 frozen 16 orbitals  19,079,424             exact -109.10298547 (PySCF, experiment 14)
Settings, the same for every run of a molecule: 50 walkers to start; they multiply with the fade level 0.2 above
the Hartree-Fock energy until the wanted number is reached; then the number is held for `hold` steps and the
energy is read from the second half of them. Time step 0.005 (small basis) or 0.003 (6-31G). hold = 10,000 steps,
6,000 for runs of 100,000 walkers. Starts (seeds) 0, 1, 2; two starts for 100,000 walkers.
Three ways:  off = no cancelling (plus and minus walkers on one arrangement live side by side)
             on  = plus and minus on one arrangement delete each other
             on+ = on, and only an arrangement with 3 or more walkers may light an unlit one (the published
                   'initiator' refinement)
Walker numbers: h2os 500 and 5,000; n2s 2,000 and 20,000; h2o 10,000 and 100,000; n2 100,000 (on and on+ only).

Measures: error = energy read minus exact, the mean of the starts, and the largest single start;
lit = most arrangements lit at once while reading; signal = share of the walkers left when plus and minus on the
same arrangement are netted at the end.
Readings, fixed now:
 R1  'the walk finds the energy' in a setting: |mean error| under 0.001 and every start within 0.002.
 R2  'cancelling is what does it' for a molecule: at its larger walker number, 'on' or 'on+' meets R1 and 'off'
     does not. If 'off' meets R1 too, cancelling was not needed there and that is said.
 R3  'no tables pays' for h2o and n2: some setting meets R1 while lighting fewer arrangements than the numbers
     the block machine of experiment 14 stored at its first table size under 0.001 (water: 9,717 numbers at table
     64, error 0.00023; nitrogen: 48,904 numbers at table 128, error 0.00052). Otherwise it does not pay there.
What I expect, written down so it can be wrong: R1 and R2 hold; R3 fails for water and is close for nitrogen."""
import sys, time, json, os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from multiprocessing import Pool
from walk_lib import Rule, Walkers
from mol2_lib import molecule, WATER, N2
CASES = {'h2os': (WATER, 'sto-3g', 0, 0.005, (500, 5000)), 'n2s': (N2, 'sto-3g', 0, 0.005, (2000, 20000)), 'h2o': (WATER, '6-31g', 0, 0.003, (10000, 100000)), 'n2': (N2, '6-31g', 2, 0.003, (100000,))}
EXACT = {'n2': -109.10298547}
MODES = {'off': (False, 0), 'on': (True, 0), 'on+': (True, 3)}
def one(job):
    name, target, mode, seed = job; atom, basis, frozen, tau, _ = CASES[name]; h, eri, ec, _, _, nel = molecule(atom(), basis, frozen); rule = Rule(h, eri, ec, nel)
    cancel, init = MODES[mode]; t = time.time(); w = Walkers(rule, start=50, tau=tau, cancel=cancel, initiator=init, seed=seed, grow=0.2); r = w.run(target, 6000 if target >= 100000 else 10000); r.pop('trace', None)
    r.update(case=name, target=target, mode=mode, seed=seed, secs=round(time.time() - t)); return r
if __name__ == '__main__':
    name = sys.argv[1]; atom, basis, frozen, tau, targets = CASES[name]; modes = sys.argv[2].split(',') if len(sys.argv) > 2 else list(MODES); procs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    h, eri, ec, _, _, nel = molecule(atom(), basis, frozen); K = len(h)
    if name in EXACT: ex = EXACT[name]
    else:
        from pyscf import fci
        f = fci.direct_spin1.FCI(); f.conv_tol = 1e-11; f.max_cycle = 400; ex = f.kernel(h, eri, K, nel, ecore=ec)[0]
    from math import comb
    print(f"{name}: {K} orbitals, {comb(K, nel[0]) * comb(K, nel[1]):,} arrangements, exact {ex:.8f}, Hartree-Fock {Rule(h, eri, ec, nel).diag(np.array([(1 << nel[0]) - 1]), np.array([(1 << nel[1]) - 1]))[0] - ex:+.4f} from it", flush=True)
    jobs = [(name, tg, md, sd) for tg in targets for md in modes for sd in ((0, 1) if tg >= 100000 else (0, 1, 2))]
    with Pool(procs) as pool:
        for r in pool.imap(one, jobs):
            if 'E' in r: print(f"   {r['target']:7d} walkers  {r['mode']:3s}  start {r['seed']}: error {r['E'] - ex:+.5f}  (fade level {r['shift'] - ex:+.5f})  lit {r['lit']:7d}  signal {r['signal']:.2f}  walkers on the starting arrangement {r['ref']:.3f}  ({r['secs']}s)", flush=True)
            else: print(f"   {r['target']:7d} walkers  {r['mode']:3s}  start {r['seed']}: no reading {dict((k, v) for k, v in r.items() if k in ('dead', 'short', 'blown', 'steps', 'walkers'))}", flush=True)
            r['exact'] = ex; print('RESULT ' + json.dumps(r), flush=True)
