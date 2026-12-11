"""Experiment 14: real molecules that are not a line of atoms. Water and nitrogen in the 6-31G description
(water: 13 orbitals = 26 qubits; nitrogen with its two innermost orbitals kept full: 16 orbitals = 32 qubits),
each at its normal shape and with its bonds stretched to twice their length, where the standard methods are known
to fail (for nitrogen that is the breaking of a triple bond).
Fixed before running: the error against the exact answer (full list, PySCF) by table size, from two starts, the
worse one deciding; pass mark 0.0016 hartree; the two orders of the orbitals ('energy' and 'talk', mol2_lib.py);
the shaken sweep of mol2_check.py (four sweeps a size); the numbers stored against the full list; and the errors
of Hartree-Fock, CCSD and CCSD(T) for scale.
Run as: python mol2_run.py water 16,32,64,128,256 0,1      python mol2_run.py n2 16,32,64,128 0,1 1.0
For stretched nitrogen the exact answer had not finished after 36 minutes and was stopped; its reference is the
independent program's answer (mol2_ref.py: block2, tables of 1,000, which had moved 1.1e-7 from tables of 500):
python mol2_run.py n2 16,32,64,128 0,1 2.0 -108.84770946
It missed the mark at tables of 128, so the better order was run once more up to 256:
python mol2_run.py n2 16,32,64,128,256 0,1 2.0 -108.84770946 talk"""
import sys, time; from mol2_lib import *; from mol2_check import SHAKEN
from mol2_run_cases import CASES
name = sys.argv[1]; chis = [int(x) for x in sys.argv[2].split(",")]; starts = [int(x) for x in sys.argv[3].split(",")]
stretches = [float(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1.0, 2.0]; geom, basis, frozen = CASES[name]; given = float(sys.argv[5]) if len(sys.argv) > 5 else None; orders = sys.argv[6].split(",") if len(sys.argv) > 6 else ['energy', 'talk']
for f in stretches:
    t0 = time.time(); h, eri, ecore, mf, fr, nel = molecule(geom(f), basis, frozen); K = len(h); r = refs(h, eri, ecore, mf, fr, nel, exact=given is None); ex = r['exact'] if given is None else given
    g = lambda v: "did not converge" if v is None else f"{v - ex:+.2e}"
    print(f"\n{name}, bonds x{f}: {K} orbitals ({2 * K} qubits), {sum(nel)} electrons; full list {full_list2(K, nel):,} numbers; {'exact' if given is None else 'reference (block2, not the exact answer)'} {ex:.8f} ({time.time() - t0:.0f}s)")
    print(f"   standard methods, error: Hartree-Fock {g(r['hf'])}, CCSD {g(r['ccsd'])}, CCSD(T) {g(r['ccsd_t'])}", flush=True)
    for how in orders:
        perm = order(h, eri, how); h2, eri2 = reorder(h, eri, perm); t0 = time.time(); terms, al, n = strings(h2, eri2, ecore); Ws, dims = build_tables(terms, n, al)
        print(f"   order '{how}' {perm.tolist()}: {len(terms):,} terms, largest index of the energy tables between orbitals {max(dims[::2])} (built in {time.time() - t0:.0f}s)", flush=True)
        ms = [Molecule(Ws, dims, K, win=K, nelec=nel, seed=sd) for sd in starts]
        for chi in chis:
            t0 = time.time(); errs = []
            for m in ms:
                for nz in SHAKEN: m.sweep(chi, noise=nz)
                errs.append(m.energy() - ex)
            worst = max(errs, key=abs)
            print(f"      tables up to {chi:3d}: error " + " / ".join(f"{e:+.2e}" for e in errs) + f"  {'PASS' if abs(worst) < 1.6e-3 else 'fail'}   largest table used {max(m.table() for m in ms):3d}   numbers {max(m.numbers() for m in ms):8,} (without the rules {max(m.numbers_plain() for m in ms):9,})   {time.time() - t0:4.0f}s", flush=True)
