# Correctness on small molecules where the tables can be made as large as the molecule can need: the solver must
# then reach the exact answer (full list, PySCF), in both orders and from every start. 'plain' is the sweep used
# on the hydrogen chains; 'shaken' adds a small random shake to each pair in the first two sweeps at each table
# size (the usual remedy when a solver with built-in rules gets stuck), then two sweeps without.
import sys, time; from mol2_lib import *
SHAKEN = (1e-3, 1e-4, 0, 0)
if __name__ == "__main__":
    for name, basis, frozen in (('water', 'sto-6g', 0), ('lih', '6-31g', 0), ('n2', 'sto-6g', 0)):
        h, eri, ecore, mf, fr, nel = molecule({'water': WATER, 'n2': N2, 'lih': LIH}[name](1.0), basis, frozen); K = len(h); r = refs(h, eri, ecore, mf, fr, nel)
        print(f"{name} {basis}: {K} orbitals, full list {full_list2(K, nel):,}; errors at tables up to 8, 16, 32, 64, 128, 256, 1024", flush=True)
        for how in ('energy', 'talk'):
            h2, eri2 = reorder(h, eri, order(h, eri, how)); terms, al, n = strings(h2, eri2, ecore); Ws, dims = build_tables(terms, n, al)
            for label, sched in (('plain', (0, 0, 0)), ('shaken', SHAKEN)):
                for seed in (0, 1, 2):
                    m = Molecule(Ws, dims, K, win=K, nelec=nel, seed=seed); errs = []; t0 = time.time()
                    for chi in (8, 16, 32, 64, 128, 256, 1024):
                        for nz in sched: m.sweep(chi, noise=nz)
                        errs.append(m.energy() - r['exact'])
                    print(f"   order {how:6s} {label:6s} start {seed}: " + " ".join(f"{e:+.1e}" for e in errs) + f"   largest table {m.table()}  {time.time() - t0:.0f}s", flush=True)
