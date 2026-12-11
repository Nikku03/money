"""Experiment 13b: a chain too long for the full list. H20 (40 qubits; the full list would be 34 billion numbers,
about 270 GB) and H30 (60 qubits; 2.4e16 numbers), at spacing 1.8 and 3.6 bohr.
Run as: python mol_big.py 20 16,32,64,128,256 250,500 1.8   (then the same with 3.6)   and   python mol_big.py 30 16,32,64,128 150,300
No exact answer can be computed here, so the reference is an independent, established program (block2) running the
same kind of method with much larger tables (500 for H20, 300 for H30, with the spin rule built in as well; its
value at half that size is printed too, to show how much the reference itself still moves), checked beforehand against the exact answer on H4 to H12.
Measures fixed before running: error against that reference by table size (pass mark 0.0016 hartree); the change in
our own energy from one table size to the next (what one can see without any reference); numbers stored; and
the errors of Hartree-Fock, CCSD and CCSD(T) against the same reference."""
import sys, time; from mol_lib import *; from b2_lib import block2_energy
nat = int(sys.argv[1]); chis = [int(x) for x in sys.argv[2].split(",")]; bonds = tuple(int(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else (250, 500); spacings = [float(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [1.8, 3.6]
for R in spacings:
    t0 = time.time(); h, eri, ecore, mol = integrals(nat, R); terms, al, n = strings(h, eri, ecore); Ws, dims = build_tables(terms, n, al); tb = time.time() - t0
    ref = references(h, eri, ecore, mol, do_fci=False); t0 = time.time(); eb, eb1 = block2_energy(h, eri, ecore, bonds=bonds); tr = time.time() - t0
    f = lambda v: "did not converge" if v is None else f"{v - eb:+.2e}"
    print(f"\nH{nat}, spacing {R}: full list {full_list(nat):.2e} numbers; {len(terms):,} terms, largest index of the energy tables between atoms {max(dims[::2])} (built in {tb:.0f}s)")
    print(f"   reference (block2, tables of {bonds[1]}): {eb:.8f}; at tables of {bonds[0]} it was {eb1 - eb:+.1e} from that ({tr:.0f}s)\n   standard methods against it: Hartree-Fock {f(ref['hf'])}, CCSD {f(ref['ccsd'])}, CCSD(T) {f(ref['ccsd_t'])}", flush=True)
    m = Molecule(Ws, dims, nat, win=2); prev = None
    for chi in chis:
        t0 = time.time()
        for _ in range(3): m.sweep(chi)
        e = m.energy(); err = e - eb
        print(f"   tables up to {chi:3d}: energy {e:.8f}  against the reference {err:+.2e}  {'PASS' if abs(err) < 1.6e-3 else 'fail'}   change from the size before {'' if prev is None else f'{e - prev:+.1e}'}   numbers {m.numbers():9,} (without the rules {m.numbers_plain():10,})   largest share cut {m.cut:.1e}   {time.time() - t0:4.0f}s", flush=True)
        prev = e
