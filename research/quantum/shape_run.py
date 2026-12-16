"""Does the SHAPE of the links save memory? A Moebius band and a Ramanujan graph (experiment 40).

The person (2026-12-16), after experiment 39 (short algorithms held without the list; long ones not): "can we do
something with mobius strip like using it to store the list or something? or any ramanujan equations?"

What can be tested of it. The memory a state needs as small tables depends on how its units are linked, so five
ways to link 16 units are set side by side, each run with the same kind of algorithm (a layer: a turn on every
unit, any angle, then a link along every edge of the shape):
  line      15 links, two neighbours each;
  ring      the line closed;
  band      two rings of 8 joined by 8 rungs (a ribbon closed the plain way): 24 links, three a unit;
  Moebius   the same ribbon closed with a half twist (the top row runs into the bottom row): 24 links, three a unit;
  Ramanujan 24 links, three a unit, in the pattern of the Moebius-Kantor graph: a 'Ramanujan graph', the family of
            link patterns (named after Ramanujan's conjecture) that mix as well as a pattern with that many links
            can.
For each the numbers that small tables need to hold 99% of the state are counted (experiment 23's way; the units
are laid in a row in the shape's natural order and in 10 shuffled orders, and the best is kept) and set against
the list (65,536 numbers).
Known beforehand, nothing new to science: a strip with a twist has no more room than a strip without one; what
tables need is set by how much tangling a cut through the shape must carry, so a well-mixing pattern is the worst
for storing and the best for spreading. Where twists and Ramanujan graphs do matter in quantum computing is the
opposite job: protecting what is stored from errors (codes on twisted surfaces; codes built on such graphs), and
the same number theory gives the shortest way to build any turn from a fixed set of moves. None of that is tested
here.

Known before the readings were fixed (practice, seed 900, 3 algorithms a cell; out/shape_practice.out is kept):
  the practice pass ran in 89 seconds. Numbers needed for 99% at 1, 2, 3, 4 layers: line 120, 424, 424, 765; ring
  323, 1,448, 3,667, 3,667; band 1,875, 15,016, 43,688, 87,379; Moebius 2,557, 11,603, 43,688, 87,379; Ramanujan
  2,557, 43,688, 109,224, 131,069 (tables that large hold more numbers than the list itself). The tables' sizes
  are tried in doublings, so the counts move in coarse steps.

Settings, fixed before the run: seed 40; 16 units; 1 to 4 layers; 5 random algorithms a cell (the same turns for
every shape); tables of 1, 2, 4, ... 256, the smallest that holds 99%.

Readings, fixed before the run:
  P1  the shapes are what they are called: the band, the Moebius band and the Ramanujan pattern each give every
      unit three links; the twist is real (the plain band can be two-coloured, the Moebius band cannot); the
      Ramanujan pattern passes Ramanujan's bound (its mixing number is at most 2 x root 2 = 2.828).
  P2  the twist changes nothing: at every number of layers the Moebius band needs within a factor 1.5 of what
      the plain band needs.
  P3  more links, more memory, and the well-mixing pattern is no cheaper: at 2 and 3 layers line <= ring <=
      either band; and at every number of layers the Ramanujan pattern needs at least two thirds of what the
      costlier band needs.
  P4  no shape stores a long algorithm small: at 4 layers each of the three shapes with three links a unit needs
      at least a quarter of the list's 65,536 numbers.
Run:  python shape_run.py > out/shape_run.out      (a few minutes)
"""
import sys, time, numpy as np
from net_lib import tables

N = 16
def shapes():
    line = [(i, i + 1) for i in range(N - 1)]; ring = line + [(N - 1, 0)]; C = N // 2; band = []; moeb = []
    for c in range(C):                                       # column c: unit 2c on the top row, 2c+1 on the bottom row
        d = (c + 1) % C; twist = c == C - 1
        band += [(2 * c, 2 * c + 1), (2 * c, 2 * d), (2 * c + 1, 2 * d + 1)]
        moeb += [(2 * c, 2 * c + 1), (2 * c, 2 * d + (1 if twist else 0)), (2 * c + 1, 2 * d + (0 if twist else 1))]
    rama = [(2 * i, 2 * ((i + 1) % 8)) for i in range(8)] + [(2 * i, 2 * i + 1) for i in range(8)] + [(2 * i + 1, 2 * ((i + 3) % 8) + 1) for i in range(8)]   # outer ring on even units, a spoke to each odd unit, the inner units joined three apart
    return {'line': line, 'ring': ring, 'band': band, 'Moebius': moeb, 'Ramanujan': rama}
def spectrum(edges):
    A = np.zeros((N, N))
    for a, b in edges: A[a, b] = A[b, a] = 1
    return np.sort(np.linalg.eigvalsh(A))[::-1], A.sum(1)
def run(edges, turns):
    """The full list after the layers: turns[l, i] on unit i, then a link along every edge."""
    psi = np.zeros((2,) * N); psi[(0,) * N] = 1
    for th in turns:
        for i in range(N):
            c, s = np.cos(th[i] / 2), np.sin(th[i] / 2); a = np.moveaxis(psi, i, 0); a0, a1 = a[0].copy(), a[1].copy(); a[0] = c * a0 - s * a1; a[1] = s * a0 + c * a1
        for a, b in edges: sl = [slice(None)] * N; sl[a] = 1; sl[b] = 1; psi[tuple(sl)] *= -1
    return psi
def needed(psi, rng, orders=10):
    """The fewest numbers small tables need to hold 99% of the state, over the natural order and shuffled ones."""
    best = None
    for k in range(orders + 1):
        v = (psi if k == 0 else np.transpose(psi, rng.permutation(N))).reshape(-1)
        for chi in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            sh, num = tables(v, N, chi)
            if sh >= 0.99: break
        if best is None or num < best[0]: best = (num, chi, k)
    return best

def main(practice=False):
    t00 = time.time(); seed = 900 if practice else 40; rng = np.random.default_rng(seed); S = shapes(); draws = 3 if practice else 5; LAYERS = (1, 2, 3, 4)
    print("DOES THE SHAPE OF THE LINKS SAVE MEMORY? (experiment 40)" + ("   [practice]" if practice else "") + "\n")
    print("P1  the shapes are what they are called (16 units)")
    sp = {k: spectrum(v) for k, v in S.items()}
    for k in S: e, deg = sp[k]; print(f"    {k:<10} {len(S[k]):>2} links, {int(deg.min())} to {int(deg.max())} a unit; mixing number (second largest size among the pattern's own numbers; smaller mixes better): {np.sort(np.abs(e))[::-1][np.sort(np.abs(e))[::-1] < deg.max() - 1e-9][0]:.3f}")
    eb, em, er = sp['band'][0], sp['Moebius'][0], sp['Ramanujan'][0]; second = lambda e: np.sort(np.abs(e))[::-1][np.sort(np.abs(e))[::-1] < 3 - 1e-9][0]
    twisted = abs(eb[-1] + 3) < 1e-9 and em[-1] > -3 + 1e-6; is_rama = second(er) <= 2 * np.sqrt(2) + 1e-9 and all(sp[k][1].min() == 3 == sp[k][1].max() for k in ('band', 'Moebius', 'Ramanujan'))
    print(f"    the twist is real (the plain band can be two-coloured, the Moebius band cannot): {twisted};  the Ramanujan pattern passes Ramanujan's bound (mixing number at most 2.828): {is_rama}")
    ok1 = twisted and is_rama; print(f"    P1 {'holds' if ok1 else 'FAILS'}\n")
    res = {}
    for L in LAYERS:
        for d in range(draws):
            turns = rng.uniform(-np.pi, np.pi, (L, N))
            for k in S: res.setdefault((k, L), []).append(needed(run(S[k], turns), rng))
    print(f"P2-P4  numbers that small tables need to hold 99% of the state (mean of {draws} algorithms; the list is {1 << N:,} numbers)")
    print(f"    {'layers':>6} | " + " ".join(f"{k:>10}" for k in S) + " | the tables' size needed (middle algorithm): " + ", ".join(S))
    mean = {}
    for L in LAYERS:
        for k in S: mean[k, L] = float(np.mean([r[0] for r in res[k, L]]))
        print(f"    {L:>6} | " + " ".join(f"{mean[k, L]:>10,.0f}" for k in S) + " | " + " ".join(f"{int(np.median([r[1] for r in res[k, L]])):>4}" for k in S))
    ok2 = all(0.67 <= mean['Moebius', L] / mean['band', L] <= 1.5 for L in LAYERS)
    ok3 = all(mean['line', L] <= mean['ring', L] <= min(mean['band', L], mean['Moebius', L]) for L in (2, 3)) and all(mean['Ramanujan', L] >= 0.67 * max(mean['band', L], mean['Moebius', L]) for L in LAYERS)
    ok4 = all(mean[k, 4] >= (1 << N) / 4 for k in ('band', 'Moebius', 'Ramanujan'))
    print(f"    P2 (the twist changes nothing) {'holds' if ok2 else 'FAILS'}   P3 (more links, more memory; the well-mixing pattern no cheaper) {'holds' if ok3 else 'FAILS'}   P4 (by 4 layers no three-link shape is far under the list) {'holds' if ok4 else 'FAILS'}")
    print(f"\nReading: P1 {'holds' if ok1 else 'FAILS'}, P2 {'holds' if ok2 else 'FAILS'}, P3 {'holds' if ok3 else 'FAILS'}, P4 {'holds' if ok4 else 'FAILS'}.   [{time.time() - t00:.0f} s]")

if __name__ == '__main__': main(practice=len(sys.argv) > 1 and sys.argv[1] == 'practice')
