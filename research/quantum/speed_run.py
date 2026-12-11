"""Speed: the same solver with a lighter schedule. 'before' is the schedule of experiments 13 and 14 (each pair solved
to 1e-11 with up to 40 steps; three plain sweeps a size on chains, four shaken sweeps on molecules). 'after' solves
each pair only as exactly as the energy needs (the energy's error is the square of the pair's leftover: 1e-5 then
1e-6, at most 10 then 14 steps) and does two sweeps a size (one shaken, one clean) plus one more at the last size.
Same tables, same rules; the question is the time for the same accuracy. Exact answers are those of the earlier runs.
out/speed_run_before_after.out: both schedules, before the bookkeeping change (blocks filled by plain slices);
out/speed_run_after2.out: 'after' with that change too (python speed_run.py after)."""
import sys, time; from mol2_lib import *; from mol2_run_cases import CASES
def build(case):
    if case[0] == 'chain':
        h, eri, ecore, mol = integrals(case[1], case[2]); K = case[1]; nel = (K // 2, K // 2); win = 2
    else:
        geom, basis, frozen = CASES[case[0]]; h, eri, ecore, mf, fr, nel = molecule(geom(1.0), basis, frozen); K = len(h); h, eri = reorder(h, eri, order(h, eri, 'talk')); win = K
    terms, al, n = strings(h, eri, ecore); Ws, dims = build_tables(terms, n, al); return Ws, dims, K, nel, win
def before(m, chi, last, chain):
    for nz in ((0, 0, 0) if chain else (1e-3, 1e-4, 0, 0)): m.sweep(chi, noise=nz)
def after(m, chi, last, chain):
    m.tol, m.kmax = 1e-5, 10; m.sweep(chi, noise=0 if chain else 1e-3); m.tol, m.kmax = 1e-6, 14; m.sweep(chi)
    if last: m.sweep(chi)
if __name__ == "__main__":
    for case, ref, chis in ((('water',), -76.12083748, (16, 32, 64, 128)), (('n2',), -109.10298547, (16, 32, 64, 128)), (('chain', 20, 1.8), -10.82587887, (16, 32, 64, 128))):
        Ws, dims, K, nel, win = build(case); print(f"\n{case}: {K} orbitals", flush=True)
        for name, sched in [x for x in (('before', before), ('after', after)) if not sys.argv[1:] or x[0] in sys.argv[1:]]:
            m = Molecule(Ws, dims, K, win=win, nelec=nel, seed=0); T = 0; line = []
            for chi in chis:
                t0 = time.time(); sched(m, chi, chi == chis[-1], case[0] == 'chain'); T += time.time() - t0; line.append(f"{chi}: {m.energy() - ref:+.2e} ({T:.0f}s)")
            print(f"   {name:6s} error at tables (time so far)  " + "   ".join(line) + f"   applications {m.matvecs:,}", flush=True)
