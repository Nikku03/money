"""Experiment 13: hydrogen chains H4 to H12 (STO-6G), at spacing 1.8 bohr (near normal) and 3.6 bohr (stretched,
where electrons are strongly tied to each other and the standard methods are known to struggle).
Measures fixed before running: energy error against the exact answer in this description (full configuration
interaction, PySCF), by table size; pass mark 'chemical accuracy' = 0.0016 hartree; numbers stored with the two
rules built in, without them (the same tables stored whole), and in the full list; the errors of Hartree-Fock,
CCSD and CCSD(T) for scale; and on H8 the answer must not depend on the start."""
from mol_lib import *
import time
for R in (1.8, 3.6):
    for nat in (4, 6, 8, 10, 12):
        t0 = time.time(); h, eri, ecore, mol = integrals(nat, R); terms, al, n = strings(h, eri, ecore); Ws, dims = build_tables(terms, n, al); tb = time.time() - t0
        ref = references(h, eri, ecore, mol); ex = ref['exact']; f = lambda v: "did not converge" if v is None else f"{v - ex:+.2e}"
        print(f"\nH{nat}, spacing {R}: exact {ex:.8f}; full list {full_list(nat):,} numbers; {len(terms):,} terms, largest index of the energy tables between atoms {max(dims[::2])} (built in {tb:.0f}s)")
        print(f"   standard methods, error: Hartree-Fock {f(ref['hf'])}, CCSD {f(ref['ccsd'])}, CCSD(T) {f(ref['ccsd_t'])}", flush=True)
        m = Molecule(Ws, dims, nat, win=nat)
        for chi in (8, 16, 32, 64):
            t0 = time.time()
            for _ in range(3): m.sweep(chi)
            err = m.energy() - ex
            print(f"   tables up to {chi:3d}: error {err:+.2e}  {'PASS' if abs(err) < 1.6e-3 else 'fail'}   largest table used {m.table():3d}   numbers {m.numbers():7,} (without the rules {m.numbers_plain():9,})   largest share cut {m.cut:.1e}   {time.time() - t0:4.0f}s", flush=True)
        if nat == 8:
            for win, seed in ((1, 1), (2, 2), (8, 3)):
                m2 = Molecule(Ws, dims, nat, win=win, seed=seed)
                for chi in (8, 16, 32, 64):
                    for _ in range(3): m2.sweep(chi)
                print(f"   another start (window {win}, seed {seed}), tables up to 64: error {m2.energy() - ex:+.2e}", flush=True)
