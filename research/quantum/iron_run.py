"""Experiment 34: the smaller iron-and-sulfur piece ("ok, try the smaller iron and sulfur piece", "and use the latest
and best method we have, to optimize the storage"). The piece is the bare core of the smallest iron-sulfur cluster,
two irons bridged by two sulfurs, built here from basic physics (iron_lib.py: its shape, its description and what
it leaves out). Its working centre is 22 electrons in 16 orbitals = 32 qubits. Stored plainly that is a list of
2^32 numbers; with the electron-count rule and equal numbers of up and down electrons, 19,079,424.
The method is the best one this project has for a molecule's storage: the tables cut into blocks by electron count
(experiments 13-14; experiment 15 found it better at equal memory than the published gate trick), the orbitals in
'talk' order along the solver's line, and the lighter shaken schedule of speed_run.py. New here: the orbitals are
first turned until each sits on one atom ('atom'), the usual practice for these clusters.

Fixed before the run (the references come from other programs, iron_ref.py, and were not held against our solver):
I1  the tools agree where the answer is easy. With all ten d electrons parallel (16 up, 6 down: 8,008
    arrangements) our solver reaches the full list's exact energy to 1e-6 hartree at tables of 128 or less, in both
    orbital sets; the two sets' exact energies agree to 1e-8; and the exact energy is not above the mean field's.
I2  the hard part: equal up and down (11 and 11), where the two irons' spins cancel. 'atom' orbitals, tables up to
    32, 64, 128, 256, two starts, the worse one deciding: within 0.0016 hartree (the usual pass mark) of the
    reference at 256 or less. The reference is the full list's exact answer if that run settles; if not, block2's
    lowest state over every total spin at tables of 1,000, provided it moved less than 1e-5 from tables of 500.
I3  the orbitals matter: at every table size the 'atom' set's worse error is smaller than the 'built' set's.
As measured, no pass mark: the numbers stored and their bytes against the full list; the same tables with every
number rounded to 4 bytes, 2 bytes and 1 byte, and what that does to the energy; the gap to the next state (from
the reference); the time.
Not claimed whatever the result: this is a home-made 4-atom piece with 16 orbitals. The scientists' usual small
test has 20 orbitals and a published shape; the enzyme centre has 76.
Run as: python iron_run.py easy      python iron_run.py hard      then, with the references in: python iron_run.py verdict
(the hard runs print their energies and keep them in var/quantum_iron/run_hard.json; the references are read only
by `verdict`, so the runs and the references can be computed at the same time)
After the fact: python iron_run.py after
The hard runs proved some ten times slower than nitrogen's (out/iron_run_hard_stopped.out: stopped during tables of
128), so the same four runs (two sets, two starts, same sizes, same schedule) were run side by side, one process
each on one core: python iron_run.py one atom 0   (and atom 1, built 0, built 1); `verdict` gathers them."""
import sys, time, json; from iron_lib import *
p = piece(); K = p['K']; up, down = p['nel']; MARK = 1.6e-3; half = ((up + down) // 2, (up + down) // 2)
def run(name, nel, chis, ref, starts=(0, 1), sizes=False, each=None):
    h, eri, ecore = p[name]; ms = []
    for sd in starts: m, perm, nterms, big = machine(h, eri, ecore, nel, sd); ms.append(m)
    where = "  (" + " ".join(p['sits'][i].split()[0] for i in perm) + ")" if name == 'atom' else ""
    print(f"   '{name}' orbitals, order {perm.tolist()}{where}: {nterms:,} terms, largest index of the energy tables {big}", flush=True); rows = []
    for chi in chis:
        t0 = time.time()
        for m in ms: light(m, chi, chi == chis[-1])
        en = [float(m.energy()) for m in ms]; errs = [e - (ref or 0.0) for e in en]; worst = max(errs, key=abs); nums = max(m.numbers() for m in ms); rows.append((chi, worst, nums) if ref is not None else (chi, en, nums))
        print(f"      tables up to {chi:3d}: " + ("error " + " / ".join(f"{e:+.2e}" for e in errs) if ref is not None else "energy " + " / ".join(f"{e:.8f}" for e in en)) + f"   largest table used {max(m.table() for m in ms):3d}   numbers {nums:9,}   {time.time() - t0:4.0f}s", flush=True)
        if sizes:
            m = ms[0]; keep = m.A; e0 = m.energy(); n = m.numbers(); line = []
            for label, by, f in (('4 bytes', 4, lambda a: a.astype(np.float32).astype(float)), ('2 bytes', 2, lambda a: a.astype(np.float16).astype(float)),
                                 ('1 byte', 1, lambda a: np.round(a / np.abs(a).max() * 127) * np.abs(a).max() / 127)):
                m.A = [f(a) for a in keep]; line.append(f"{label}: {n * by / 1e6:.3f} MB, energy moves {m.energy() - e0:+.1e}"); m.A = keep
            print(f"         first start's tables, {n:,} numbers: 8 bytes each {n * 8 / 1e6:.3f} MB; rounded to " + "; ".join(line), flush=True)
        if each: each(rows)
    return rows
if sys.argv[1] == 'easy':
    print(f"I1  All ten d electrons parallel ({up} up, {down} down): {full_list2(K, (up, down)):,} arrangements. Mean field {p['hf']:.8f}"); ex = {}; ok = True
    for name in ('atom', 'built'):
        h, eri, ecore = p[name]; ex[name], ss, _, _ = exact(h, eri, ecore, (up, down)); print(f"   '{name}': full list {ex[name]:.8f} (S(S+1) = {ss:.2f}), {ex[name] - p['hf']:+.6f} from the mean field", flush=True)
        rows = run(name, (up, down), (16, 32, 64, 128), ex[name]); ok = ok and any(abs(w) < 1e-6 for _, w, _ in rows)
    same = abs(ex['atom'] - ex['built']) < 1e-8; below = max(ex.values()) <= p['hf'] + 1e-9
    print(f"I1 {'holds' if ok and same and below else 'FAILED'}: solver within 1e-6 at 128 or less in both sets: {ok}; the two sets' exact energies agree ({ex['atom'] - ex['built']:+.1e}): {same}; exact not above the mean field: {below}")
elif sys.argv[1] == 'after':
    print("After the fact, no pass mark: the 'atom' set of I1 again, then two more sweeps at 128 with each pair solved to 1e-11 (the lighter schedule stops each pair at 1e-6)")
    h, eri, ecore = p['atom']; ex, _, _, _ = exact(h, eri, ecore, (up, down))
    for sd in (0, 1):
        m = machine(h, eri, ecore, (up, down), sd)[0]
        for chi in (16, 32, 64, 128): light(m, chi, chi == 128)
        e1 = m.energy() - ex; m.tol, m.kmax = 1e-11, 40; m.sweep(128); m.sweep(128); print(f"   start {sd}: {e1:+.2e} after the lighter schedule, {m.energy() - ex:+.2e} after the two exact sweeps", flush=True)
elif sys.argv[1] == 'hard':
    N = full_list2(K, half); print(f"I2  Equal up and down ({half[0]} and {half[1]}): {N:,} arrangements = {N * 8 / 1e6:.1f} MB at 8 bytes a number; stored plainly, 2^{2 * K} numbers = {2 ** (2 * K) * 8 / 1e9:.1f} GB")
    print("    (energies as the runs go; the references are read afterwards by: python iron_run.py verdict)"); chis = (32, 64, 128, 256); a = run('atom', half, chis, None, sizes=True)
    print("I3  The same with the orbitals as built (spread over the atoms):"); b = run('built', half, chis, None); json.dump({'atom': a, 'built': b}, open(os.path.join(HOME, 'run_hard.json'), 'w'))
elif sys.argv[1] == 'one':
    name, sd = sys.argv[2], int(sys.argv[3]); out = os.path.join(HOME, f"run_{name}_{sd}.json"); print(f"One start ({sd}) of the '{name}' set, {half[0]} up and {half[1]} down; energies as the run goes")
    run(name, half, (32, 64, 128, 256), None, starts=(sd,), sizes=(name == 'atom' and sd == 0), each=lambda rows: json.dump(rows, open(out, 'w')))
elif sys.argv[1] == 'more':
    name, sd = sys.argv[2], int(sys.argv[3]); out = os.path.join(HOME, f"run_more_{name}_{sd}.json")
    print(f"After the fact, no pass mark: start {sd} of the '{name}' set carried on to tables of 512 (256 is then not the last size: two sweeps there, not three)")
    run(name, half, (32, 64, 128, 256, 512), None, starts=(sd,), each=lambda rows: json.dump(rows, open(out, 'w')))
else:
    f = os.path.join(HOME, 'ref_exact.json'); lad = json.load(open(os.path.join(HOME, 'ref_ladder.json'))); es = {int(S): v for S, v in lad['ladder'].items()}; low = min(es, key=lambda S: es[S][0]); N = full_list2(K, half)
    r = json.load(open(f)) if os.path.exists(f) else None; print(f"block2 against the full list where the list is small (all ten d electrons parallel): {es[5][0] - lad['exact_spin5']:+.1e}")
    if r and r['settled'] and r.get('spin', low) == low: ref = r['exact']; print(f"Reference: the full list's exact answer {ref:.8f} (S(S+1) = {r['ss']:.3f}; {r['seconds']:.0f}s); block2's lowest (total spin {low}) is {es[low][0] - ref:+.1e} from it")
    else:
        ref = es[low][0]; moved = abs(es[low][1] - es[low][0]); print(f"Reference: block2's lowest state (total spin {low}) at tables of 1,000, {ref:.8f}; it moved {moved:.1e} from tables of 500 ({'under' if moved < 1e-5 else 'NOT under'} the 1e-5 allowed). The full list's run " + ("did not settle" if r else "had not finished")); print("" if moved < 1e-5 else "   block2's condition is not met, so its number is not a settled reference. It is still an upper limit (its method, like ours, can only come down to the lowest energy from above): every error below is at least what is printed, so a miss stands and a pass would not")
    order_ = sorted(es, key=lambda S: es[S][0]); print(f"   the ladder of total spins, hartree above the lowest (block2): " + ", ".join(f"spin {S}: {es[S][0] - es[low][0]:.6f}" for S in order_))
    d = {}
    for k in ('atom', 'built'):
        one = [json.load(open(g)) for g in (os.path.join(HOME, f"run_{k}_{sd}.json") for sd in (0, 1)) if os.path.exists(g)]
        d[k] = [(x[0][0], [y[1][0] for y in x], max(y[2] for y in x)) for x in zip(*one)] if len(one) == 2 else []
    if all(len(v) == 0 for v in d.values()): d = json.load(open(os.path.join(HOME, 'run_hard.json')))
    rows = {k: [(c, max((e - ref for e in en), key=abs), n) for c, en, n in v] for k, v in d.items()}
    for k in ('atom', 'built'): print(f"   '{k}' orbitals ({len(d[k])} of 4 table sizes run from both starts), error by table size (two starts): " + "   ".join(f"{c}: " + " / ".join(f"{e - ref:+.2e}" for e in en) for c, en, n in d[k]))
    a, b = rows['atom'], rows['built']; hit = [(c, w, n) for c, w, n in a if abs(w) < MARK]; under = min(min(e - ref for e in en) for v in d.values() for c, en, n in v)
    print(f"   lowest any run went against the reference: {under:+.1e} (a run cannot truly go below the lowest state; -1e-6 or lower would put the reference in doubt)")
    if hit: c, w, n = hit[0]; print(f"I2 holds: inside the pass mark at tables of {c} (worse start {w:+.2e}) with {n:,} numbers = {n * 8 / 1e6:.3f} MB: 1 part in {N / n:,.0f} of the full list, 1 in {2 ** (2 * K) / n:,.0f} of the plain list")
    elif len(a) == 4: print(f"I2 FAILED: the worse start is {a[-1][1]:+.2e} at tables of {a[-1][0]}, outside the pass mark of {MARK}")
    else: print(f"I2 not complete: not inside the pass mark at the {len(a)} sizes run so far")
    better = all(abs(x[1]) < abs(y[1]) for x, y in zip(a, b)); full = len(a) == 4 and len(b) == 4; print(f"I3 {('holds' if better else 'FAILED') if full else ('not complete (' + ('so far holds' if better else 'already FAILED') + ')')}: 'atom' against 'built', worse error by table size: " + ", ".join(f"{x[0]}: {abs(x[1]):.1e} / {abs(y[1]):.1e}" for x, y in zip(a, b)))
    g = os.path.join(HOME, 'run_more_atom_0.json')
    more = [x for x in json.load(open(g)) if x[0] >= 256] if os.path.exists(g) else []
    if more: print("After the fact, no pass mark: one start of the 'atom' set carried on past 256 (out/iron_run_more_atom_0.out): " + "   ".join(f"{c}: {en[0] - ref:+.2e} with {n:,} numbers = {n * 8 / 1e6:.2f} MB" for c, en, n in more))
