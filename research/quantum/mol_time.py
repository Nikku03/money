import sys, time; from mol_lib import *
nat = int(sys.argv[1]); R = float(sys.argv[2]); t0 = time.time()
h, eri, ecore, mol = integrals(nat, R); terms, al, n = strings(h, eri, ecore); t1 = time.time(); Ws, dims = build_tables(terms, n, al)
print(f"H{nat}: {len(terms)} terms ({t1 - t0:.0f}s), tables built in {time.time() - t1:.0f}s, largest index between atoms {max(dims[::2])}", flush=True)
m = Molecule(Ws, dims, nat, win=2)
for chi in (16, 32, 64):
    t0 = time.time(); m.matvecs = 0; E = m.sweep(chi); print(f"  tables {chi}: one sweep {time.time() - t0:.0f}s, {m.matvecs} applications, energy {E:.8f}", flush=True)
