"""References for the iron-sulfur piece of iron_lib.py, computed by other people's programs, never by our solver.
python iron_ref.py ladder   block2 (the same kind of table method, compiled, with the spin rule built in): the lowest
                            state of each total spin 0 to 5, at tables of 500 then 1,000, 'atom' orbitals in 'talk'
                            order. Its spin-5 answer is held against the full list's (8,008 arrangements).
python iron_ref.py exact    the full list (PySCF) with 11 electrons up and 11 down: 19,079,424 arrangements; the two
                            lowest states of the total spin block2 found lowest, from random starts (run after the ladder).
Each writes its numbers to var/quantum_iron/ref_ladder.json or ref_exact.json, which iron_run.py reads."""
import sys, time, json; from iron_lib import *
p = piece(); K = p['K']; up, down = p['nel']; h, eri, ecore = p['atom']; t0 = time.time()
if sys.argv[1] == 'ladder':
    h2, e2 = reorder(h, eri, order(h, eri, 'talk')); ex5, ss5, ok5, _ = exact(h, eri, ecore, (up, down)); out = {'exact_spin5': ex5, 'ladder': {}}
    print(f"iron-sulfur core: {K} orbitals, {up + down} electrons. Full list with all ten d electrons parallel ({up} up, {down} down): {ex5:.8f} (S(S+1) = {ss5:.2f}); mean field {p['hf']:.8f}", flush=True)
    for S in range(6):
        t = time.time(); e2k, e1k = block2_spin(h2, e2, ecore, (up, down), 2 * S); out['ladder'][str(S)] = (e2k, e1k)
        print(f"   total spin {S}: block2 at tables of 1,000: {e2k:.8f}; at 500 it was {e1k - e2k:+.1e} from that" + (f"; against the full list {e2k - ex5:+.1e}" if S == 5 else "") + f"   ({time.time() - t:.0f}s)", flush=True)
    es = {int(S): v[0] for S, v in out['ladder'].items()}; low = min(es, key=es.get); nxt = min((S for S in es if S != low), key=es.get)
    print(f"lowest: total spin {low} at {es[low]:.8f}; the next state up is total spin {nxt}, {es[nxt] - es[low]:.6f} hartree above; the all-parallel state is {es[5] - es[low]:.6f} above")
    json.dump(out, open(os.path.join(HOME, 'ref_ladder.json'), 'w'))
else:
    es = {int(S): v[0] for S, v in json.load(open(os.path.join(HOME, 'ref_ladder.json')))['ladder'].items()}; low = min(es, key=es.get)
    nel = ((up + down) // 2, (up + down) // 2); e, ss, ok, all_ = exact(h, eri, ecore, nel, roots=2, spin=low, tol=1e-10, cycles=300)
    print(f"full list, {nel[0]} up and {nel[1]} down, {full_list2(K, nel):,} arrangements, two states of total spin {low} (block2's lowest) from random starts: {e:.8f} and {max(all_) - e:+.6f}; S(S+1) of the lower {ss:.4f}; settled: {ok}; against block2 {e - es[low]:+.1e}   ({time.time() - t0:.0f}s)", flush=True)
    json.dump({'exact': e, 'ss': ss, 'settled': ok, 'seconds': time.time() - t0}, open(os.path.join(HOME, 'ref_exact.json'), 'w'))
