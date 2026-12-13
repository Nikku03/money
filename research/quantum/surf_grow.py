"""How many units a surface can hold (experiment 30).

The person (2026-12-13), after the zoomable surfaces: "but how many qubits number can we store this way."

Two things decide it. First: do the waves needed grow with the number of units? A smooth surface is the same hills
however finely it is sampled, so they should not. Second: does the surface stay smooth when the machine works on
it? The machine's steps (small turns, links) act on arrangements, not on places.

Already seen in experiment 29 and when the page was built: the surface like the picture took 9 waves for 99% at
10, 14, 16 and 18 units, and the particle 17. New here: 22 units, 100 units, and what the steps do.

At 100 units the list has 2^100 numbers and cannot be made. The surface like the picture is a formula, so its
height can be worked out at any point; the nine waves are taken from the 22-unit surface and held against the
formula at a million points drawn at random from the 2^100. A wave is a place and a value: two numbers.

Readings, fixed before the run:
  B1  the surface like the picture needs 9 waves (give or take 2) for 99% at 10, 14, 18 and 22 units, and the nine
      waves of the 22-unit surface hold over 99% of the 100-unit surface (a million random points).
  B2  smoothness does not survive the machine's steps: start from the particle's surface on 18 units (17 waves),
      run the line's layers of turns and links on it; after 6 layers waves need more than half of the list's
      count for 99%. Each layer is reported.
Arithmetic, not a reading: what each way of storing takes at 100 units, and on this computer (15 GB).

Run:  python surf_grow.py > out/surf_grow.out
"""
import time, numpy as np
from scipy.fft import dctn
from join_run import k_ry, k_cz
from shape_run import need
from surf_run import like_picture, particle, surface, waves, rough

def F(s, t): return 0.6 * np.sin(2 * np.pi * 1.5 * s) * np.cos(2 * np.pi * 0.5 * t) + 0.3 * np.sin(2 * np.pi * t + 1) + 0.2 * np.cos(2 * np.pi * 0.75 * s)   # like_picture's formula
def wave(k, s): return np.ones_like(s) if k == 0 else 2 ** 0.5 * np.cos(np.pi * k * s)

def main():
    t0 = time.time(); rng = np.random.default_rng(30)
    print("HOW MANY UNITS A SURFACE CAN HOLD (experiment 30)\n")
    print("1. Do the waves grow with the number of units? (waves that hold 99% / 99.9%)")
    print(f"   {'units':>6}{'points':>16}{'like the picture':>20}{'the particle':>16}")
    got = {}
    for n in (10, 14, 18, 22):
        Z = surface(like_picture(n), n); a, b, _ = waves(Z); got[n] = a; p = waves(surface(particle(n), n)) if n <= 18 else None
        print(f"   {n:>6}{1 << n:>16,}{str(a) + ' / ' + str(b):>20}{(str(p[0]) + ' / ' + str(p[1])) if p else 'not worked out':>16}")
    # the nine largest waves of the 22-unit surface, held against the formula at random points of the 100-unit surface
    n = 22; L = 1 << (n // 2); Z = surface(like_picture(n), n); W = dctn(Z, norm='ortho'); top = np.argsort(np.abs(W).ravel())[::-1][:9]; kl = [divmod(int(i), L) for i in top]; c = W.ravel()[top]
    s22 = (np.arange(L) + 0.5) / L; norm = np.sqrt((F(*np.meshgrid(s22, s22, indexing='ij')) ** 2).mean()); M = 1_000_000
    s = (rng.integers(0, 1 << 50, size=M, dtype=np.uint64).astype(np.float64) + 0.5) / 2.0 ** 50; t = (rng.integers(0, 1 << 50, size=M, dtype=np.uint64).astype(np.float64) + 0.5) / 2.0 ** 50
    f = F(s, t) / norm; g = sum(ci * wave(k, s) * wave(l, t) for ci, (k, l) in zip(c, kl)); held = 1 - float(((f - g) ** 2).mean() / (f ** 2).mean())
    print(f"   100 units: 2^100 = {2 ** 100:,} points. The nine waves of the 22-unit surface (they hold {float((c ** 2).sum()):.4%} of it)")
    print(f"   hold {held:.4%} of the 100-unit surface, judged at {M:,} points drawn at random.")
    ok = all(abs(got[m] - 9) <= 2 for m in got) and held > 0.99
    print(f"B1  9 waves (give or take 2) at 10, 14, 18, 22 units: {[got[m] for m in sorted(got)]}; over 99% at 100 units: {held:.4f}  -> {'holds' if ok else 'FAILS'}\n")

    print("2. Does the surface stay smooth when the machine works on it? The particle on 18 units, then layers of turns and links:")
    n = 18; N = 1 << n; v = particle(n).copy(); print(f"   {'layers':>7}{'roughness':>11}{'waves for 99%':>15}{'share of the list':>19}")
    rows = {}
    for l in range(0, 13):
        if l:
            for q in range((l - 1) % 2, n - 1, 2): k_ry(v, q, float(rng.uniform(0.4, 2.7))); k_ry(v, q + 1, float(rng.uniform(0.4, 2.7))); k_cz(v, q, q + 1)
        if l <= 6 or l == 12: Z = surface(v, n); a = waves(Z)[0]; rows[l] = a; print(f"   {l:>7}{rough(Z):>11.4f}{a:>15,}{a / N:>19.4f}")
    assert abs(v @ v - 1) < 1e-9
    print(f"B2  after 6 layers waves need {rows[6]:,} of {N:,} ({rows[6] / N:.4f} of the list)  -> {'holds' if rows[6] > N / 2 else 'FAILS'}\n")

    print("3. Arithmetic: what it takes to store (8 bytes a number)")
    print(f"   a smooth surface as waves: {got[22]} waves = {2 * got[22]} numbers, at 10 units and at 100 alike.")
    print(f"   the plain list at 100 units: 2^100 numbers = {8 * 2 ** 100 / 1e12:.1e} terabytes.")
    cap = 15e9 / 8; print(f"   this computer (15 GB = {cap:,.0f} numbers): a plain list of {int(np.floor(np.log2(cap)))} units. A jagged surface in waves needs")
    print(f"   0.73 of the list in waves (experiment 29), two numbers each: 1.47 lists, so {int(np.floor(np.log2(cap / 1.47)))} units at most, and only 99% of it.")
    print(f"\n{time.time() - t0:.0f} s in all.")
if __name__ == '__main__': main()
