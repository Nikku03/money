# For scale: the established program (block2: compiled, with the spin rule built in as well) on the same three
# problems, small tables (50 then 100 of its kind), timed the same way. Exact answers are those of the earlier runs.
import time; from speed_run import *; from b2_lib import block2_energy
for case, ref in ((('water',), -76.12083748), (('n2',), -109.10298547), (('chain', 20, 1.8), -10.82587887)):
    if case[0] == 'chain': h, eri, ecore, mol = integrals(case[1], case[2]); nel = (case[1] // 2,) * 2
    else:
        geom, basis, frozen = CASES[case[0]]; h, eri, ecore, mf, fr, nel = molecule(geom(1.0), basis, frozen); h, eri = reorder(h, eri, order(h, eri, 'talk'))
    t0 = time.time(); e2, e1 = block2_energy(h, eri, ecore, bonds=(50, 100), nelec=nel); print(f"{case}: block2 error {e2 - ref:+.2e} at tables of 100 ({e1 - ref:+.2e} at 50), {time.time() - t0:.0f}s for both", flush=True)
