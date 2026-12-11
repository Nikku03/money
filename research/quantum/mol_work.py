# how much the solver itself keeps while working (the state's numbers are only part of it): H20 at spacing 1.8
from mol_lib import *
h, eri, ecore, mol = integrals(20, 1.8); terms, al, n = strings(h, eri, ecore); Ws, dims = build_tables(terms, n, al); m = Molecule(Ws, dims, 20, win=2)
for chi in (16, 32, 64):
    for _ in range(3): m.sweep(chi)
    side = sum(b.size for d_ in m.L + m.R if d_ for b in d_.values()); rule = sum(M.nnz for M in m.Mf)
    print(f"tables up to {chi}: the state {m.numbers():,} numbers; the energy rule's tables {rule:,} numbers; the solver's side tables {side:,} numbers; full list {full_list(20):.2e}", flush=True)
