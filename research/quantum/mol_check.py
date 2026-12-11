# correctness first: the tables against the plain sum of terms; the terms against the exact answer; then the solver,
# which must reach the exact answer once its tables are as large as the molecule can need (4 to the half-length),
# from every start, after climbing up from small tables (the first version failed exactly this on H6).
from mol_lib import *
import time
for nat, R in ((2, 1.4), (4, 1.8), (4, 3.6), (6, 1.8), (6, 3.6), (8, 1.8), (8, 3.6)):
    h, eri, ecore, mol = integrals(nat, R); terms, al, n = strings(h, eri, ecore); Ws, dims = build_tables(terms, n, al); ref = references(h, eri, ecore, mol)
    line = f"H{nat} at {R}: {len(terms)} terms"
    if n <= 8:
        D1, D2 = dense_from_tables(Ws, dims), dense_from_terms(terms, al); D3 = dense_from_tables(*join_atoms(Ws, dims)); bits = (np.arange(2 ** n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
        sec = (bits[:, 0::2].sum(1) == nat // 2) & (bits[:, 1::2].sum(1) == nat // 2); e_terms = np.linalg.eigvalsh(D2[np.ix_(sec, sec)])[0]
        line += f"; qubit tables vs sum of terms {np.abs(D1 - D2).max():.1e}; atom tables vs sum of terms {np.abs(D3 - D2).max():.1e}; lowest energy of the terms minus exact {e_terms - ref['exact']:+.1e}"
    print(line + f"   [exact {ref['exact']:.8f}, full list {full_list(nat)}]", flush=True)
    top = 4 ** (nat // 2)
    for win, seed in ((nat, 0), (1, 1), (2, 2)):
        t0 = time.time(); m = Molecule(Ws, dims, nat, win=win, seed=seed); errs = []; chi = 4
        while True:
            for _ in range(3): m.sweep(chi)
            errs.append(m.energy() - ref['exact'])
            if chi >= top: break
            chi = min(2 * chi, top)
        print(f"   start (window {win}, seed {seed}): error at tables 4, 8, ... {top}: " + " ".join(f"{e:+.1e}" for e in errs) + f"   never below exact: {min(errs) > -1e-9}   {time.time() - t0:.0f}s", flush=True)
