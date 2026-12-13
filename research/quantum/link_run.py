"""What does a link move? (experiment 27: a small check)

The person (2026-12-13): "ok, what does links move?"

Nothing travels along a link. This file checks that on the machine: two neurons A and B are linked, then things
are done to A only (turned by various angles, or measured), and B's own chances are worked out each time, beside
how often A and B agree. Known physics (entanglement carries no signal); nothing here is new to science.

Readings, fixed before the run:
  K1  whatever is done to A, B's own chance of answering 1 stays exactly where it was.
  K2  what changes is the pattern BETWEEN them: how often their answers agree.
  K3  a link step moves no amplitude: it flips one sign ('where A is 1 and B is 1'), and after it the pair can no
      longer be described as two separate arrows (the best two arrows hold half).
Run:  python link_run.py > out/link_run.out
"""
import numpy as np
from seal_lib import open_state
from arrow_run import best_arrows

def chances(steps):
    p = np.abs(open_state(steps, 2)) ** 2          # arrangement = A + 2 B
    return p[2] + p[3], p[0] + p[3], p[1] + p[3]   # B answers 1; A and B agree; A answers 1
def main():
    print("WHAT DOES A LINK MOVE? (experiment 27)\n")
    pair = [('h', 0), ('cx', 0, 1)]; b0, agree0, _ = chances(pair)
    print(f"A and B linked (they hold 00 and 11 together): B answers 1 with chance {b0:.4f}; they agree {agree0:.4f} of the time\n")
    print("Now something is done to A only:")
    print(f"    {'what is done to A':<28} {'B answers 1':>12} {'A and B agree':>14}")
    worst = 0.0; agrees = []
    for deg in (0, 30, 60, 90, 180):
        b, ag, _ = chances(pair + [('ry', 0, np.radians(deg))]); worst = max(worst, abs(b - b0)); agrees.append(ag); print(f"    {'A turned by ' + str(deg) + ' degrees':<28} {b:>12.4f} {ag:>14.4f}")
    # A measured and its answer thrown away: B's chances are the average over A's two answers
    psi = open_state(pair, 2); b_meas = sum(abs(psi[a + 2]) ** 2 for a in (0, 1)); worst = max(worst, abs(b_meas - b0)); print(f"    {'A measured, answer ignored':<28} {b_meas:>12.4f} {'':>14}")
    ok1 = worst < 1e-12; ok2 = max(agrees) - min(agrees) > 0.9
    print(f"    K1 {'holds' if ok1 else 'FAILS'}: B's own chances never move (largest change {worst:.1e})")
    print(f"    K2 {'holds' if ok2 else 'FAILS'}: only the agreement between them changes ({min(agrees):.2f} to {max(agrees):.2f})\n")
    before = open_state([('h', 0), ('h', 1)], 2).real; after = open_state([('h', 0), ('h', 1), ('cz', 0, 1)], 2).real
    print("A link step inside a computation (two mixed neurons; amplitudes of 00, 01, 10, 11):")
    print(f"    before the link: {', '.join(f'{v:+.2f}' for v in before)}     two separate arrows hold {best_arrows(before, 2, rng=np.random.default_rng(1)):.2f} of it")
    print(f"    after the link:  {', '.join(f'{v:+.2f}' for v in after)}     two separate arrows hold {best_arrows(after, 2, rng=np.random.default_rng(1)):.2f} of it")
    ok3 = np.allclose(np.abs(before), np.abs(after)) and abs(best_arrows(after, 2, rng=np.random.default_rng(1)) - 0.5) < 1e-9
    print(f"    K3 {'holds' if ok3 else 'FAILS'}: no amplitude moved; one sign flipped; the pair is now one thing\n")
    print("Reading: K1 " + ('holds' if ok1 else 'FAILS') + ", K2 " + ('holds' if ok2 else 'FAILS') + ", K3 " + ('holds' if ok3 else 'FAILS') + ".")
    print("A link moves nothing from one neuron to the other. It makes what one does depend on the other.")
if __name__ == '__main__': main()
