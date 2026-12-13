"""The algorithm run on the graph (experiment 31).

The person (2026-12-13): "what if we make a simple graph layered on top of neurons so representing the neuron
output in graph sense then use algorithm on graph for interference?"

So the list is never kept. A simple graph of the neurons' output is kept in its place (a few pieces of a shape),
every step of the algorithm is done on the graph, and the interference happens between the graph's pieces.

A. The search. Its graph is 'a flat floor and one spike': two numbers, the floor's height b and the spike's
   height a. One round on the graph (N points): the spike changes sign; the average is m = ((N-1) b - a) / N;
   every height is mirrored about it: b -> 2m - b, a -> 2m + a. Two numbers in, two numbers out, whatever N is.
   At 100 and 1,000 units the rounds are too many to step through one by one (about 2^50 and 2^500), so the
   round's rule (a 2 x 2 table) is raised to that power by repeated squaring, in arithmetic of 6,000 binary digits.
   What the graph must be told to be drawn at all: WHERE the spike is, which is the item the search is for.

B. A heavily linked run: the line of 18 units, 36 layers of turns and links, from all units at 0. The graph is
   kept SIMPLE: after every layer only its K largest pieces are kept, the rest are dropped, and the next layer
   works on what is left. Three graphs: points (the largest heights), smooth waves (cosine waves over the 512 x
   512 surface), unit waves (plus/minus patterns over the units). At the end: how much of the right final state
   the graph still holds (the overlap squared, the graph taken at full strength). The layer is applied by going
   to the list and back, which gives the same numbers as doing the step on the graph; a machine with only the
   graph could not go that way at large sizes.

Readings, fixed before the run:
  A1  the two-number graph of the search gives the same heights as the full list after every round at 10, 14 and
      18 units (1e-12).
  A2  run on the graph alone, the search ends with the marked item's chance over 0.999 at 40 units (stepped), and
      at 100 and 1,000 units (by repeated squaring).
  B1  keeping all the pieces gives the right final state (1e-10), in each of the three graphs.
  B2  a simple graph does not carry the heavily linked run: kept at 1% and at 10% of the list's count it ends
      holding under 0.01 of the right state, and kept at 50% under 0.5, in each of the three graphs.
  Kept at 90% it is reported as measured.

Run:  python graph_run.py > out/graph_run.out
"""
import time, numpy as np
from scipy.fft import dctn, idctn
from join_run import k_h, k_ry, k_cz
from open_run import one_round

def graph_round(b, a, N): m = ((N - 1) * b - a) / N; return 2 * m - b, 2 * m + a
def rounds_for(n): th = np.arcsin(2.0 ** (-n / 2)); return int(round((np.pi / 2 / th - 1) / 2))
def by_squaring(n):
    """The marked item's chance after the full number of rounds on N = 2^n points, from the 2 x 2 rule alone."""
    import mpmath as mp
    mp.mp.prec = 6000; N = mp.mpf(2) ** n; th = mp.asin(1 / mp.sqrt(N)); k = int(mp.nint((mp.pi / (2 * th) - 1) / 2)); R = mp.matrix([[2 * (N - 1) / N - 1, -2 / N], [2 * (N - 1) / N, 1 - 2 / N]])
    v = (R ** k) * mp.matrix([1 / mp.sqrt(N), 1 / mp.sqrt(N)]); return k, v[1] ** 2, (N - 1) * v[0] ** 2 + v[1] ** 2

def layer(v, n, l, ang):
    for i, q in enumerate(range(l % 2, n - 1, 2)): k_ry(v, q, ang[l][2 * i]); k_ry(v, q + 1, ang[l][2 * i + 1]); k_cz(v, q, q + 1)
def uw(v, n):
    v = v.copy()
    for q in range(n): k_h(v, q)
    return v
GRAPHS = {'points': (lambda v, n: v.copy(), lambda g, n: g.copy()),
          'smooth waves': (lambda v, n: dctn(v.reshape(1 << (n - n // 2), 1 << (n // 2)), norm='ortho').ravel(), lambda g, n: idctn(g.reshape(1 << (n - n // 2), 1 << (n // 2)), norm='ortho').ravel()),
          'unit waves': (uw, uw)}
def simple_run(n, layers, ang, name, K, truth):
    """The run with only the K largest pieces of the graph kept after every layer. Returns the share of the right
    state held after each layer."""
    fwd, back = GRAPHS[name]; N = 1 << n; v = np.zeros(N); v[0] = 1; held = []
    for l in range(layers):
        layer(v, n, l, ang); g = fwd(v, n)
        if K < N: g[np.argpartition(np.abs(g), N - K)[:N - K]] = 0
        v = back(g, n); held.append(float((v @ truth[l]) ** 2 / (v @ v)))
    return held

def main():
    t0 = time.time(); rng = np.random.default_rng(31)
    print("THE ALGORITHM RUN ON THE GRAPH (experiment 31)\n")
    print("A. The search on its graph: a flat floor and one spike, two numbers")
    worst = 0.0
    for n in (10, 14, 18):
        N = 1 << n; w = int(rng.integers(N)); psi = np.full(N, N ** -0.5); b = a = N ** -0.5
        for _ in range(rounds_for(n)): one_round(psi, w); b, a = graph_round(b, a, N); worst = max(worst, abs(psi[w] - a), abs(np.delete(psi, w) - b).max())
        print(f"   {n} units: {rounds_for(n):,} rounds; the list's marked chance {psi[w] ** 2:.9f}, the graph's {a * a:.9f}")
    print(f"A1  the graph's two numbers against the full list, every round, 10/14/18 units: largest difference {worst:.1e}  -> {'holds' if worst < 1e-12 else 'FAILS'}")
    n = 40; N = float(1 << n); b = a = N ** -0.5; k = rounds_for(n); t1 = time.time()
    for _ in range(k): b, a = graph_round(b, a, N)
    c40 = a * a; print(f"   40 units: {k:,} rounds stepped on two numbers in {time.time() - t1:.1f} s; the marked item's chance {c40:.9f}; all chances add to {(N - 1) * b * b + a * a:.9f}")
    big = {}
    for n in (100, 1000):
        k, c, tot = by_squaring(n); big[n] = float(c); ks = str(k); print(f"   {n} units: {ks if len(ks) < 24 else ks[:6] + '... (' + str(len(ks)) + ' digits)'} rounds by repeated squaring; the marked item's chance {float(c):.12f}; all chances add to {float(tot):.12f}")
    ok = c40 > 0.999 and all(v > 0.999 for v in big.values()); print(f"A2  the marked item's chance on the graph alone at 40, 100, 1,000 units: {c40:.6f}, {big[100]:.6f}, {big[1000]:.6f}  -> {'holds' if ok else 'FAILS'}")
    print("   The graph was told where the spike is. That place is the answer the search is for: the graph does not find it.\n")

    n = 18; N = 1 << n; layers = 36; ang = [[float(x) for x in rng.uniform(0.4, 2.7, size=n)] for _ in range(layers)]
    v = np.zeros(N); v[0] = 1; truth = []
    for l in range(layers): layer(v, n, l, ang); truth.append(v.copy())
    print(f"B. A heavily linked run kept as a simple graph: {n} units ({N:,} numbers), {layers} layers of turns and links")
    print("   After every layer only the K largest pieces are kept. Share of the right state held after layer:")
    print(f"   {'graph':<14}{'K':>9}{'of list':>9}" + ''.join(f"{l:>9}" for l in (1, 2, 4, 6, 12, 18, 24, 36)))
    res = {}
    for name in GRAPHS:
        for frac in (0.01, 0.10, 0.50, 0.90, 1.0):
            K = N if frac == 1.0 else int(round(frac * N)); h = simple_run(n, layers, ang, name, K, truth); res[name, frac] = h
            print(f"   {name:<14}{K:>9,}{frac:>9.0%}" + ''.join(f"{h[l - 1]:>9.4f}" for l in (1, 2, 4, 6, 12, 18, 24, 36)))
    e = max(abs(1 - res[g, 1.0][-1]) for g in GRAPHS); print(f"B1  all pieces kept: furthest from the right state {e:.1e}  -> {'holds' if e < 1e-10 else 'FAILS'}")
    lo = max(res[g, f][-1] for g in GRAPHS for f in (0.01, 0.10)); mid = max(res[g, 0.50][-1] for g in GRAPHS)
    print(f"B2  after {layers} layers: kept at 1% or 10% the most held is {lo:.2e}; kept at 50% the most held is {mid:.4f}  -> {'holds' if lo < 0.01 and mid < 0.5 else 'FAILS'}")
    print(f"    kept at 90% (as measured): {', '.join(g + ' ' + format(res[g, 0.90][-1], '.4f') for g in GRAPHS)}")
    print(f"\n{time.time() - t0:.0f} s in all.")
if __name__ == '__main__': main()
