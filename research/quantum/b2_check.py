# the reference program against the exact answer, where the exact answer can be computed
import time; from mol_lib import *; from b2_lib import block2_energy
for nat, R in ((4, 1.8), (6, 3.6), (10, 1.8), (10, 3.6), (12, 1.8)):
    h, eri, ecore, mol = integrals(nat, R); ex = references(h, eri, ecore, mol)['exact']; t0 = time.time(); e2, e1 = block2_energy(h, eri, ecore, bonds=(100, 200))
    print(f"H{nat} at {R}: block2 minus exact {e2 - ex:+.1e} (tables of 200), {e1 - ex:+.1e} (tables of 100)   {time.time() - t0:.0f}s", flush=True)
