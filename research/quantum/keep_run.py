"""Experiment 15: does the published 'ledger' trick survive if it is only allowed the gates that keep the
counting rules?  Written down before the runs (only water/STO-3G at table sizes 8 and 16 had been seen, in
keep_check.py; it is reported and marked as seen):

Molecules, as in the June 2026 paper (arXiv 2606.12056): Hartree-Fock orbitals in the order that puts orbitals
that interact most next to each other (Fiedler order of the exchange numbers, the paper's baseline), up and down
seats interleaved, Jordan-Wigner; for the hydrogen sheet atom-centred orbitals.
  n2s    N2, STO-3G, 1.095 A            20 qubits   table sizes 8 16 32
  h2os   water, STO-3G                  14 qubits   table sizes 8 16      (seen before the declaration)
  h12    12 hydrogens, 3x4 sheet, 1.0 A 24 qubits   table sizes 32 64
  h2o    water, 6-31G                   26 qubits   table sizes 16 32 (64 if time)
Four gate sets, all inside the same plain program, each continued from the same solved plain state:
  plain    no gates
  reorder  none, fswap                     (moving a seat past its neighbour: reordering only)
  keep     none, sign, swap, fswap         (every kind that keeps the count: 4 of the 20)
  all      all 20 kinds                    (the published trick)
Three random starts; each method's result is its lowest energy over the three. Exact answer: PySCF full list.
Measures: error against exact; gain = plain error / method error (errors under 1e-9 count as 1e-9); over all
cases whose plain error is above 1e-7, the geometric mean gain of each set, and
  share kept = log(gain of keep) / log(gain of all).
Readings fixed now:
  the program reproduces the trick only if 'all' gains 2x or more on average (the paper: about the accuracy of
  twice the table size); otherwise the comparison says nothing;
  share kept >= 0.5: the rule-keeping version keeps the gain;  <= 0.25: it gives the gain up;  between: partial.

Added the same day, before any result of the runs above had been read: two more gate sets, for what CAN be kept.
A count cannot survive a gate that mixes configurations, but a yes/no rule that is a product of Z's can: any of
the 720 gates turns it into another product of one-seat pieces. It stays usable for blocks as long as the pieces
of the different rules agree on every seat, which rules out some kinds at some bonds (never all).
  parity   every kind that keeps two yes/no rules: 'up electrons even or odd', 'down electrons even or odd'
  sym      the same plus the molecule's mirror/rotation labels (water 2 more rules, N2 3 more; none for the sheet)
Same measures and the same readings (share kept against 'all'). Also printed: how many numbers the tables would
take in blocks of the kept rules, read off the solved state, against the plain count. The molecules' orbitals
now come from a Hartree-Fock run with the symmetry switched on (so that every orbital has a clean label); the
first run (out/keep_n2s.out) used the same molecule without that switch and is kept as run.

Changed after the first nitrogen run, and why: at table size 8 all three random starts stopped 0.307 above exact,
which is worse than plain Hartree-Fock (a table of size 1 holds that): the solver was caught in a wrong state, not
at the best state of that size. (At size 16 the three starts agreed with each other and with the paper's figure.)
So every start is now: random tables of size 32 or the wanted size, whichever is larger, solved; then, if the
wanted size is smaller, cut down to it and solved again. Nothing else changed; out/keep_n2s.out stays as run and
nitrogen is run again as out/keep_n2s_b.out. For time, the two larger molecules are run from two starts at table
sizes 16 and 32 (not 32 and 64 as first written); larger sizes only if time allows.
(A first water run printed wrong block counts: the counter also sorted directions the state does not use, whose
rule values are arbitrary. It now sorts only directions above 1e-7 of the largest; the run was repeated.)"""
import sys, time, json
from keep_lib import *
from mol2_lib import molecule, order, reorder, WATER
from pyscf import fci
def case(name, old=False):
    sym = None
    if name == 'h12': h, eri, ec, nel = oao(h12_sheet(1.0))
    elif old:
        atom, basis = {'n2s': (n2(), 'sto-3g'), 'h2os': (WATER(), 'sto-3g'), 'h2o': (WATER(), '6-31g'), 'n2': (n2(), '6-31g')}[name]
        h, eri, ec, mf, fr, nel = molecule(atom, basis)
    else:
        atom, basis, grp = {'n2s': (n2(), 'sto-3g', 'D2h'), 'h2os': (WATER(), 'sto-3g', 'C2v'), 'h2o': (WATER(), '6-31g', 'C2v'), 'n2': (n2(), '6-31g', 'D2h')}[name]
        h, eri, ec, nel, sym = symmetric(atom, basis, grp)
    p = order(h, eri, 'talk'); h, eri = reorder(h, eri, p); return h, eri, ec, nel, (None if sym is None else sym[p])
def kinds_used(m):
    out = {}
    for _, U in m.gates:
        k = GATES.kind_of[GATES.key[GATES.action(U)[0]]]; nm = {v: n_ for n_, v in GATES.kind_named.items()}.get(k, 'breaks the count'); out[nm] = out.get(nm, 0) + 1
    return out
if __name__ == '__main__':
    name = sys.argv[1]; Ms = [int(x) for x in sys.argv[2].split(',')]; seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    sets = sys.argv[4].split(',') if len(sys.argv) > 4 else ['reorder', 'keep', 'parity', 'sym', 'all']
    old = len(sys.argv) > 5 and sys.argv[5] == 'old'
    h, eri, ec, nel, sym = case(name, old); t = time.time(); S, c = pauli_strings(h, eri, ec)
    if sym is None and 'sym' in sets: sets.remove('sym')
    lab = {'parity': seat_labels(len(h)), 'sym': seat_labels(len(h), sym)}
    if sym is not None: print(f"orbital labels along the line: {list(map(int, sym))}", flush=True)
    f = fci.direct_spin1.FCI(); f.conv_tol = 1e-11; f.max_cycle = 400; ex = f.kernel(h, eri, len(h), nel, ecore=ec)[0]
    print(f"{name}: {S.shape[1]} qubits, {len(c)} strings, exact {ex:.10f} ({time.time() - t:.0f}s)", flush=True)
    for M in Ms:
        res = {}; info = {}
        for seed in range(seeds):
            t = time.time(); m0 = Dense(S, c, max(M, 32), seed=seed); m0.E = m0.solve()
            if M < 32: m0.cut_to(M); m0.E = m0.solve()
            res.setdefault('plain', []).append(m0.E - ex)
            print(f"  size {M} start {seed}: plain {m0.E - ex:+.3e} ({m0.sweeps} sweeps, rule table {max(m0.w)}, top entropy {m0.entropy():.3f}, {time.time() - t:.0f}s)", flush=True)
            for which in sets:
                t = time.time(); m = m0.copy(); extra = ''
                if which in lab: m.q = list(lab[which]); assert m.rules_hold(); best = camps(m, None); wb, wo, off = m.blocks(); extra = f"  in blocks {wb} of {wo} numbers (rules off by {off:.0e})"
                else: best = camps(m, GATES.kinds(which))
                res.setdefault(which, []).append(best - ex); info[(which, seed)] = kinds_used(m)
                print(f"      {which:8s} {best - ex:+.3e}  gain {max(m0.E - ex, 1e-9) / max(best - ex, 1e-9):8.2f}  gates {len(m.gates):4d} {kinds_used(m)}  rule table {max(m.w)}, top entropy {m.entropy():.3f}, {time.time() - t:.0f}s{extra}", flush=True)
        low = {k: min(v) for k, v in res.items()}
        print(f"RESULT {json.dumps(dict(case=name, M=M, qubits=int(S.shape[1]), **{k: float(v) for k, v in low.items()}))}", flush=True)
