# After the speed changes: the block step must still equal the plain step in every application (water, STO-6G), and
# the lighter schedule must still reach the exact answer when the tables are large enough (water and nitrogen, STO-6G).
import time; from mol2_lib import *; from speed_run import after
for name, geom in (('water', WATER), ('n2', N2)):
    h, eri, ecore, mf, fr, nel = molecule(geom(1.0), 'sto-6g', 0); K = len(h); r = refs(h, eri, ecore, mf, fr, nel)
    for how in ('energy', 'talk'):
        h2, eri2 = reorder(h, eri, order(h, eri, how)); terms, al, n = strings(h2, eri2, ecore); Ws, dims = build_tables(terms, n, al)
        for seed in (0, 1):
            m = Molecule(Ws, dims, K, win=K, nelec=nel, seed=seed); m.check = name == 'water'; errs = []; t0 = time.time(); chis = (8, 16, 32, 64, 128, 256, 1024)
            for chi in chis: after(m, chi, chi == chis[-1], False); errs.append(m.energy() - r['exact'])
            print(f"{name} order {how:6s} start {seed}: " + " ".join(f"{e:+.1e}" for e in errs) + (f"   block step equals plain step in all {m.matvecs} applications" if m.check else "") + f"   {time.time() - t0:.0f}s", flush=True)
