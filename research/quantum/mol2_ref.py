# A second opinion on the exact answers of experiment 14 from the independent program (block2, lowest state of
# zero total spin, tables of 500 then 1,000), in the same orbitals. Run as: python mol2_ref.py n2 2.0
import sys, time; from mol2_lib import *; from b2_lib import block2_energy
from mol2_run_cases import CASES
name, f = sys.argv[1], float(sys.argv[2]); geom, basis, frozen = CASES[name]; t0 = time.time()
h, eri, ecore, mf, fr, nel = molecule(geom(f), basis, frozen); h2, eri2 = reorder(h, eri, order(h, eri, 'talk')); e2, e1 = block2_energy(h2, eri2, ecore, bonds=(500, 1000), nelec=nel)
print(f"{name}, bonds x{f}: block2 at tables of 1,000: {e2:.8f}; at 500 it was {e1 - e2:+.1e} from that; Hartree-Fock {mf.e_tot:.8f}   ({time.time() - t0:.0f}s)", flush=True)
