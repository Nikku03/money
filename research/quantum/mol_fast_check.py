# the faster core step must give the same numbers as the plain one (checked inside every application), and stay exact
from mol_lib import *; import time
for nat, R, top in ((4, 1.8, 16), (6, 1.8, 64), (6, 3.6, 64)):
    h, eri, ecore, mol = integrals(nat, R); terms, al, n = strings(h, eri, ecore); Ws, dims = build_tables(terms, n, al); ex = references(h, eri, ecore, mol)['exact']
    m = Molecule(Ws, dims, nat, win=nat); m.check = True; t0 = time.time(); errs = []
    for chi in (4, 8, 16, 32, 64):
        if chi > top: break
        for _ in range(3): m.sweep(chi)
        errs.append(m.energy() - ex)
    print(f"H{nat} at {R}: fast step equals plain step in all {m.matvecs} applications; errors " + " ".join(f"{e:+.1e}" for e in errs) + f"  {time.time() - t0:.0f}s", flush=True)
