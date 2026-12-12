"""The open machine (experiment 19): the lock of experiment 18 taken off again.

The person (2026-12-12): "ok, then lets remove the lock, just make sure superposition is there. now if we have
superpostion, entanglement and algorithm, what else is needed?"

Here the state is a plain list of numbers in this program: anyone may read any amplitude and its sign at any time.
Nothing is fitted and nothing is new to science; this is a check and a measurement of the price.

Readings, fixed before the run:
  O1  superposition is there without the lock: the two states that differ only in a hidden sign give, after one
      mixing step, exactly (1, 0) and (0, 1); three linked units hold only 000 and 111.
  O2  LOOKING does not disturb it, MEASURING does: a search on 10 units read in full after every round ends in the
      same state, number for number, as one nobody looked at; the same search measured once in the middle (one
      arrangement picked by chance, the rest gone) loses most of its chance of the right answer.
  O3  sign and amplitude and the energy of small water are read off directly, with no measurements (the sealed box
      needed about a million a read-out and about 60 million for the energy).
  O4  the price: the same search on 10 to 24 units; the numbers held double with every unit and the work grows
      faster than a plain look through the list would.
Run:  python open_run.py > out/open_run.out
"""
import time, numpy as np
from seal_lib import open_state, _do, search_steps, water_rule, rule_parts, _water_state

def show(psi, n): return ',  '.join(f"{x:0{n}b}: {psi[x].real:+.4f}" for x in range(1 << n) if abs(psi[x]) > 1e-9)
def rounds_for(n): return int(np.pi / 4 * np.sqrt(1 << n))
def one_round(psi, w):
    """A search round written the short way: flip the marked sign, then flip every amplitude about the average."""
    psi[w] = -psi[w]; m = psi.mean(); psi *= -1; psi += 2 * m

def main():
    print("THE OPEN MACHINE (experiment 19): the lock is off; every number can be read at any time\n")
    print("O1  superposition without the lock (amplitudes read directly, nothing measured)")
    pp = open_state([('h', 0)], 1); pm = open_state([('x', 0), ('h', 0)], 1)
    print(f"    plus-plus    {show(pp, 1)}    after one mixing step  {show(open_state([('h', 0), ('h', 0)], 1), 1)}")
    print(f"    plus-minus   {show(pm, 1)}    after one mixing step  {show(open_state([('x', 0), ('h', 0), ('h', 0)], 1), 1)}")
    a = open_state([('h', 0), ('h', 0)], 1); b = open_state([('x', 0), ('h', 0), ('h', 0)], 1)
    ghz = open_state([('h', 0), ('cx', 0, 1), ('cx', 0, 2)], 3); print(f"    three linked units   {show(ghz, 3)}")
    o1 = abs(a[0] - 1) < 1e-12 and abs(b[1] - 1) < 1e-12 and np.count_nonzero(np.abs(ghz) > 1e-12) == 2
    print(f"    O1 {'holds' if o1 else 'FAILS'}\n")

    print("O2  looking against measuring: a search on 10 units (1,024 arrangements), 25 rounds")
    n = 10; N = 1 << n; w = 677; R = rounds_for(n); units = list(range(n)); allh = [('h', q) for q in units]
    rnd = [('phase', w, units)] + allh + [('neg',), ('phase', 0, units)] + allh
    psi = np.zeros(N, dtype=complex); psi[0] = 1; seen = []
    for st in allh: _do(psi, n, st)
    for r in range(R):
        for st in rnd: _do(psi, n, st)
        seen.append(psi.copy())                                    # the whole state read, signs and all, every round
    blind = open_state(search_steps(n, w, R), n); diff = float(np.abs(psi - blind).max())
    print("    the marked arrangement's amplitude as read while it ran: " + ',  '.join(f"round {r}: {seen[r - 1][w].real:+.3f}" for r in (1, 5, 10, 15, 20, 25)))
    print(f"    looked at every round:  chance of the right answer {abs(psi[w]) ** 2:.4f};  largest difference from a run nobody looked at: {diff:.1e}")
    # measured once after round 12: an arrangement x comes out with chance |amplitude|^2 and the state becomes x alone
    G = np.eye(N); G[w, w] = -1; G = (2 * np.full((N, N), 1 / N) - np.eye(N)) @ G; rest = np.linalg.matrix_power(G, R - 12)
    p12 = np.abs(seen[11]) ** 2; meas = float(p12 @ (rest[w, :] ** 2)); fast = np.full(N, N ** -0.5)
    for _ in range(R): one_round(fast, w)
    same = float(min(np.abs(fast - psi.real).max(), np.abs(fast + psi.real).max()))
    print(f"    measured once after round 12, then carried on:  chance of the right answer {meas:.4f}")
    print(f"    (the short way of writing a round gives the same state as the steps: largest difference {same:.1e})")
    o2 = diff < 1e-12 and meas < 0.5 * abs(psi[w]) ** 2
    print(f"    O2 {'holds' if o2 else 'FAILS'}: reading the numbers changes nothing; measuring is what ends a superposition\n")

    print("O3  small water in the open (16,384 numbers): the answer read off, no measurements")
    S, c, _ = water_rule(); parts = rule_parts(S, c); v = _water_state(); nq = S.shape[1]; idx = np.arange(1 << nq); hv = np.zeros(1 << nq)
    for xm, d in parts.items(): hv[idx ^ xm] += d * v
    top = np.argsort(-np.abs(v))[:6]; sg = np.sign(v[top[0]])
    print("    six largest amplitudes with their signs: " + ',  '.join(f"{sg * v[x]:+.4f}" for x in top))
    print(f"    energy read off: {float(v @ hv):.6f}   (the sealed box: off by about 0.002 after 100,000,000 measurements)\n")

    print("O4  the price: the same search, more units (each one doubles the list)")
    print(f"    {'units':>5} {'numbers held':>14} {'memory':>10} {'rounds':>7} {'numbers touched':>17} {'plain looks':>12} {'seconds':>8} {'chance right':>13}")
    for n in range(10, 26, 2):
        N = 1 << n; w = N // 3; R = rounds_for(n); psi = np.full(N, N ** -0.5); t = time.time()
        for _ in range(R): one_round(psi, w)
        dt = time.time() - t; mem = N * 8
        print(f"    {n:>5} {N:>14,} {mem / 1e6:>8.1f}MB {R:>7,} {R * N:>17,} {N // 2:>12,} {dt:>8.2f} {psi[w] ** 2:>13.4f}", flush=True)
    print("    'numbers touched' is what this machine did; 'plain looks' is what checking the list one by one needs on average.")
    print("    A quantum computer does a round with a few steps for each unit, however long the list; this machine touches every number.\n")
    print("    by arithmetic (8 bytes a number), not run:")
    for n in (30, 40, 50, 300): print(f"    {n:>5} units: {2.0 ** n:.1e} numbers, {2.0 ** n * 8:.1e} bytes" + ("   (about 1e80 atoms in the visible universe)" if n == 300 else ""))
    print("\n    what 1,000 units need, by what the state contains (arithmetic; the experiments named ran each kind):")
    print("      superposition, no links (experiment 17)                    2,000 numbers")
    print("      links of the easy kind, no small turns (experiment 18 E)   1,000,000 bits (ran: 32 seconds)")
    print("      few links, small turns (the tables, size 64)               about 8,000,000 numbers")
    print(f"      many links AND small turns, all together                   {2.0 ** 1000:.0e} numbers")

if __name__ == '__main__': main()
