"""Experiment 17 (2026-12-12): the person's design 'one sub-neuron positive, the other negative, the intensity the
sub-neuron's own output between 0 and 1'. Every unit then carries its own strength and sign, and nothing is kept
about how units go together. In the table machine that is exactly table size 1 (no link between neighbours).
Run on the two small molecules of experiment 15 with the same program (keep_lib.Dense, 2-state units): the best
state of that form is found by solving at size 32 and cutting down to size 1 (two starts, the lower one counts),
and is set beside table sizes 2, 4, 8 and the Hartree-Fock starting arrangement (every unit simply on or off).
Nothing is declared: it is a measurement of one design, said before the run to be expected near Hartree-Fock.
Part 2: the smallest case where units go together, two units that always agree ('both 0 or both 1'): the best
any each-unit-on-its-own state can do is printed (exact arithmetic over a fine grid)."""
import sys, time, numpy as np
from keep_lib import Dense, pauli_strings, symmetric, n2
from keep_run import case
from mol2_lib import WATER
from pyscf import fci
if __name__ == '__main__':
    for name, atom, basis, grp in (('h2os', WATER(), 'sto-3g', 'C2v'), ('n2s', n2(), 'sto-3g', 'D2h')):
        h0, e0, ec0, nel0, _ = symmetric(atom, basis, grp); o = range(nel0[0]); hf = ec0 + 2 * sum(h0[i, i] for i in o) + sum(2 * e0[i, i, j, j] - e0[i, j, j, i] for i in o for j in o)
        h, eri, ec, nel, sym = case(name); S, c = pauli_strings(h, eri, ec); f = fci.direct_spin1.FCI(); f.conv_tol = 1e-11; ex = f.kernel(h, eri, len(h), nel, ecore=ec)[0]
        print(f"{name}: {S.shape[1]} units of 2 states, exact {ex:.8f}; every unit simply on or off (Hartree-Fock): error {hf - ex:+.5f}", flush=True)
        for M in (1, 2, 4, 8):
            es = []
            for seed in (0, 1):
                m = Dense(S, c, 32, seed=seed); m.E = m.solve(); m.cut_to(M); es.append(m.solve() - ex)
            print(f"   table size {M}{' (each unit on its own: the design asked for)' if M == 1 else ''}: error {min(es):+.5f}   numbers stored {m.numbers()}", flush=True)
    t = np.linspace(0, np.pi, 721); a = np.cos(t)[:, None]; b = np.sin(t)[:, None]; A = a * a.T; B = b * b.T      # unit 1 = (a, b), unit 2 = (a', b'), all signs covered by the angle
    print(f"two units that always agree, (00 + 11)/sqrt 2: best overlap any each-unit-on-its-own state reaches {np.abs((A + B) / np.sqrt(2)).max() ** 2:.3f} (1 = the same state)")
    print(f"   read out, such a state says 'agree' {0.5:.2f} of the time at its most even; the real state says 'agree' 1.00 of the time")
