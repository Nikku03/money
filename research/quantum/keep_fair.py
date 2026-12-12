"""Experiment 15, the fair comparison (written before it was run): the same molecules and the same order in the
block machine of experiments 13-14 (both counts kept, one 4-state unit per orbital, the fast schedule of
speed_run.py, two starts, the worse one counts), at table sizes 4, 8, 16, ... It prints the error and the numbers
stored at each size. To be read against keep_run.py's results: for the published trick at table size M (no
blocks, 2*M*M numbers a qubit, fewer at the ends), take the block machine at the largest size that stores no
more numbers. The trick 'pays at equal memory' only if its error is the lower one."""
import sys, time
from keep_run import case
from mol_lib import strings, build_tables, join_atoms, Molecule
from pyscf import fci
def dense_numbers(n, M): d = [min(2 ** k, 2 ** (n - k), M) for k in range(n + 1)]; return sum(2 * d[k] * d[k + 1] for k in range(n))
if __name__ == '__main__':
    name = sys.argv[1]; chis = [int(x) for x in sys.argv[2].split(',')]; h, eri, ec, nel, sym = case(name); K = len(h)
    f = fci.direct_spin1.FCI(); f.conv_tol = 1e-11; f.max_cycle = 400; ex = f.kernel(h, eri, K, nel, ecore=ec)[0]
    terms, al, n = strings(h, eri, ec); Ws, dims = build_tables(terms, n, al); rows = {}      # Molecule joins the two seats of an orbital into one 4-state unit itself
    for seed in (0, 1):
        m = Molecule(Ws, dims, K, win=K, nelec=nel, seed=seed); t = time.time()
        for chi in chis:
            m.tol, m.kmax = 1e-5, 10; m.sweep(chi, noise=1e-3); m.tol, m.kmax = 1e-6, 14; m.sweep(chi); m.sweep(chi)
            rows.setdefault(chi, []).append((m.energy() - ex, m.numbers()))
    print(f"{name}: {2 * K} qubits; block machine (counts kept), worse of two starts")
    for chi in chis: print(f"   table {chi:4d}: error {max(r[0] for r in rows[chi]):+.2e}   numbers stored {max(r[1] for r in rows[chi]):7d}")
    print("   no blocks, numbers stored at table size M: " + ", ".join(f"{M}: {dense_numbers(2 * K, M)}" for M in (8, 16, 32, 64)))
