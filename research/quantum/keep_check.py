"""Checks for experiment 15 before any result is read (prints PASS or the failure)."""
import sys, time
from keep_lib import *
from mol_lib import integrals, dense_from_tables
from mol2_lib import molecule, order, reorder, WATER
ok = True
def say(name, good, text):
    global ok; ok &= bool(good); print(f"{'ok  ' if good else 'FAIL'} {name}: {text}", flush=True)

# 1. the gates
G = GATES; nkeep = sum(G.keeps); named = sorted(G.kind_named.values())
say('gates', len(G.U) == 720 and G.nkinds == 20, f"{len(G.U)} gates up to Pauli gates, {G.nkinds} kinds (the paper: 720 and 20)")
say('keepers', nkeep == 16 and G.keep_kinds == named and len(set(named)) == 4,
    f"{nkeep} of 720 gates keep the count; they fall in {len(G.keep_kinds)} of the 20 kinds, and those are exactly none / sign / swap / fswap: {G.keep_kinds == named}")
real = sum(1 for k in range(20) if np.abs(G.rep[k].imag).max() == 0); print(f"     kinds with a real gate to stand for them: {real} of 20")
mono = lambda U: bool(((np.abs(U) > 1e-9).sum(0) == 1).all() and ((np.abs(U) > 1e-9).sum(1) == 1).all())      # one entry a row and a column: relabels arrangements, at most with a phase
say('relabel only', all(mono(U) for U, kp in zip(G.U, G.keeps) if kp) and all(mono(U) for U in G.named.values()),
    f"each of the 16 count-keeping gates sends every arrangement of the two seats to ONE arrangement (it relabels and at most changes a phase; it never mixes); "
    f"gates of that relabelling type among all 720: {sum(mono(U) for U in G.U)}")

# 2. the energy rule as Pauli strings and as tables, on a molecule small enough to write out whole (H4, 8 qubits)
h, eri, ecore, mol = integrals(4, 1.8); S, c = pauli_strings(h, eri, ecore); n = S.shape[1]; dim = 2 ** n
Hd = np.array([apply_strings(S, c, np.eye(dim)[i]) for i in range(dim)]).T
m = Dense(S, c, 4, seed=1); 
class Al: mats = RP
ny = (S == 2).sum(1); Ws, dims = build_tables({bytes(k): v for k, v in zip(S, (c * (-1j) ** ny).real)}, n, Al)
say('tables', np.abs(dense_from_tables(Ws, dims) - Hd).max() < 1e-12 and np.abs(Hd.imag).max() < 1e-12, f"tables = sum of the {len(c)} strings to {np.abs(dense_from_tables(Ws, dims) - Hd).max():.1e}")
from pyscf import fci
ex = fci.direct_spin1.FCI().kernel(h, eri, 4, (2, 2), ecore=ecore)[0]; ev = np.linalg.eigvalsh(Hd.real)
say('strings', abs(ev[0] - ex) < 1e-9, f"lowest energy of the strings over every electron count {ev[0]:.10f}, exact for the neutral molecule {ex:.10f}")
m = Dense(S, c, 16, seed=2); E = m.solve(); psi = m.full(); E2 = np.vdot(psi, apply_strings(S, c, psi)).real
say('solver H4', abs(E - ex) < 1e-8 and abs(E2 - E) < 1e-9, f"tables as large as needed: {E - ex:+.1e} from exact; energy recomputed from the full list differs by {abs(E2 - E):.1e}")

# 3. water (14 qubits): solver exact at full size, and the gate list is honest (undo the gates, recompute with the ORIGINAL rule)
hh, ee, ec, mf, fr, nel = molecule(WATER(), 'sto-3g'); p = order(hh, ee, 'talk'); hh, ee = reorder(hh, ee, p); S, c = pauli_strings(hh, ee, ec)
ex = fci.direct_spin1.FCI().kernel(hh, ee, len(hh), nel, ecore=ec)[0]; print(f"     water STO-3G: {len(c)} strings on {S.shape[1]} qubits, exact {ex:.10f}")
t = time.time(); m = Dense(S, c, 128, seed=0); E = m.solve(); say('solver water', abs(E - ex) < 1e-7, f"full-size tables: {E - ex:+.1e} from exact ({m.sweeps} sweeps, {time.time() - t:.0f}s)")
w = 1 << np.arange(S.shape[1] - 1, -1, -1); idx = np.arange(2 ** S.shape[1]); occ = np.array([[(i >> b) & 1 for b in range(S.shape[1] - 1, -1, -1)] for i in idx])
for which in ('keep', 'all'):
    m = Dense(S, c, 8, seed=0); m.E = m.solve(); E0 = m.E; best = camps(m, G.kinds(which)); psi = m.full(); psi /= np.linalg.norm(psi)
    E2 = np.vdot(psi, apply_strings(S, c, psi)).real; pr = np.abs(psi) ** 2; nu = pr @ occ[:, 0::2].sum(1); nd = pr @ occ[:, 1::2].sum(1)
    vu = pr @ occ[:, 0::2].sum(1) ** 2 - nu ** 2
    say(f'gate list ({which})', abs(E2 - m.E) < 1e-8 and best <= E0 + 1e-9 and E2 > ex - 1e-9,
        f"table size 8: plain {E0 - ex:+.2e}, with gates {best - ex:+.2e} ({len(m.gates)} gates); energy of the un-gated full list differs from the solver's by {abs(E2 - m.E):.1e}; "
        f"up/down electrons {nu:.6f}/{nd:.6f}, spread of the up count {vu:.1e}")
# 4. the even/odd rules: allowed kinds at a bond, and the rules are exact in the solved state after the gates
from keep_run import case
n_all = len(G.labelled(1, 1)); n_res = len(G.labelled(1, 2)); n_zero = len(G.labelled(1, 0))
say('even/odd kinds', (n_all, n_zero, n_res) == (20, 20, 12), f"kinds allowed at a bond: {n_all} of 20 when the two seats carry the same label, {n_zero} when one carries none, {n_res} when they carry different ones")
h4, e4, c4, nel4, sym4 = case('h2os'); S, c = pauli_strings(h4, e4, c4); n = S.shape[1]; idx = np.arange(2 ** n)
for nm, lab in (('parity', seat_labels(len(h4))), ('sym', seat_labels(len(h4), sym4))):
    m = Dense(S, c, 32, seed=0); m.E = m.solve(); m.cut_to(8); m.E = m.solve(); m.q = list(lab); first = m.rules_hold(); best = camps(m, None)
    v = np.ones((1, 1), dtype=complex)
    for a in m.A: v = np.tensordot(v, a, (v.ndim - 1, 0)).reshape(-1, a.shape[2])
    psi = v.ravel(); psi /= np.linalg.norm(psi); vals = []
    for i in range(int(max(lab)).bit_length()):
        par = np.zeros(len(psi), dtype=int)
        for k in range(n):
            if m.q[k] >> i & 1: par ^= (idx >> (n - 1 - k)) & 1
        vals.append(float((np.abs(psi) ** 2 * (1 - 2 * par)).sum()))
    wb, wo, off = m.blocks()
    say(f'rules kept ({nm})', first and m.rules_hold() and max(abs(abs(x) - 1) for x in vals) < 1e-8 and off < 1e-6,
        f"{len(vals)} yes/no rules; every string of the folded energy rule respects them; their values in the solved state (full list): {np.round(vals, 8)}; "
        f"{len(m.gates)} gates; in blocks {wb} of {wo} numbers")
print('PASS' if ok else 'FAILED')
