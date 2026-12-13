"""Compressing the list (experiment 32).

The person (2026-12-13), after 'about 30 heavily tangled qubits on this computer': "can we compress it?"

Two kinds of compressing, both done with real compressors on the real bytes:
   lossless   every number comes back exactly. zip (zlib), bzip2, xz, and xz after regrouping the bytes (all
              first bytes of the numbers together, all second bytes, ...), a usual trick for lists of numbers.
   lossy      the numbers are first rounded to steps of a fixed size (the wider the step, the fewer bits a
              number), then compressed losslessly. What comes back is close, not equal: the share of the state
              it holds is reported (the overlap squared with the true list).
Lists: 18 units, 262,144 numbers, 8 bytes each = 2,097,152 bytes (water: 14 units, 131,072 bytes).
   heavily linked   the line after 108 layers of turns and links (experiments 28 to 31)
   search           the search halfway (201 rounds)
   smooth           the surface like the person's picture; and the particle on a plane
   magnets, water   as in experiment 28

A floor known from theory (not measured here): numbers that are like independent draws from a bell curve cannot
be kept to 99% in fewer than 3.32 bits each, however they are compressed (half of log2(1/0.01)).

Readings, fixed before the run:
  Z1  no lossless method shrinks the heavily linked list by more than 15%.
  Z2  lossless methods shrink the search's list by more than 99%.
  Z3  rounded so that 99% of the state is held, the heavily linked list packs into under 4 bits a number, and
      not under 3.32.
  The other lists, and rounding for 99.9% and 99.99%, are reported as measured.

Run:  python zip_run.py > out/zip_run.out
"""
import bz2, lzma, time, zlib, numpy as np
from shape_run import search_field, magnets_field, general_field
from surf_run import like_picture, particle

def regroup(b, width): return np.frombuffer(b, dtype=np.uint8).reshape(-1, width).T.tobytes()
def lossless(b, width=8):
    return {'zip': len(zlib.compress(b, 9)), 'bzip2': len(bz2.compress(b, 9)), 'xz': len(lzma.compress(b, preset=9 | lzma.PRESET_EXTREME)),
            'regrouped + xz': len(lzma.compress(regroup(b, width), preset=9 | lzma.PRESET_EXTREME)) if width > 1 else None}
def rounded(psi, step):
    """Round to whole steps (of `step` usual sizes). Returns the whole numbers of steps and the share held."""
    d = step * psi.std(); q = np.rint(psi / d); back = q * d; assert np.abs(q).max() < 32768; return q.astype(np.int8 if np.abs(q).max() < 128 else np.int16), float((psi @ back) ** 2 / (back @ back))
def step_for(psi, target):
    lo, hi = 0.001, 4.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if rounded(psi, mid)[1] >= target: lo = mid
        else: hi = mid
    return lo

def main():
    from seal_lib import _water_state
    t0 = time.time(); n = 18; N = 1 << n
    wa = np.real(_water_state()); wa = wa / np.linalg.norm(wa)
    lists = [('heavily linked', general_field(n, 108, np.random.default_rng(28 + 108))), ('search', search_field(n, (20 << 12) | (40 << 6) | 25, 201)),
             ('smooth (picture)', like_picture(n)), ('smooth (particle)', particle(n)), ('magnets', magnets_field(n)[0]), ('water', wa)]
    print("COMPRESSING THE LIST (experiment 32)\n")
    print("1. Lossless: every number comes back exactly. Size after compressing, as a share of the plain file (8 bytes a number).")
    print(f"   {'list':<20}{'plain bytes':>13}{'zip':>9}{'bzip2':>9}{'xz':>9}{'regrouped + xz':>17}{'best':>9}")
    best = {}
    for name, psi in lists:
        b = np.ascontiguousarray(psi, dtype='<f8').tobytes(); r = lossless(b); best[name] = min(r.values()) / len(b); assert np.array_equal(np.frombuffer(lzma.decompress(lzma.compress(b)), dtype='<f8'), psi)
        print(f"   {name:<20}{len(b):>13,}" + ''.join(f"{r[k] / len(b):>{w}.4f}" for k, w in (('zip', 9), ('bzip2', 9), ('xz', 9), ('regrouped + xz', 17))) + f"{best[name]:>9.4f}")
    h = best['heavily linked']; print(f"Z1  the heavily linked list shrinks by {1 - h:.2%} at best  -> {'holds' if 1 - h < 0.15 else 'FAILS'}")
    s = best['search']; print(f"Z2  the search's list shrinks by {1 - s:.4%} at best  -> {'holds' if 1 - s > 0.99 else 'FAILS'}\n")

    print("2. Lossy: round the heavily linked list to steps, then compress. Bits a number after compressing (plain: 64).")
    print(f"   {'share held':>12}{'step, usual sizes':>19}{'levels used':>13}{'zip':>8}{'bzip2':>8}{'xz':>8}{'best':>8}{'times smaller':>15}{'floor':>8}")
    psi = lists[0][1]; got = {}
    for target in (0.99, 0.999, 0.9999):
        st = step_for(psi, target); q, held = rounded(psi, st); r = lossless(q.tobytes(), 1); bits = {k: 8 * v / N for k, v in r.items() if v}; bb = min(bits.values()); got[target] = (bb, held)
        print(f"   {held:>12.6f}{st:>19.4f}{len(np.unique(q)):>13,}{bits['zip']:>8.2f}{bits['bzip2']:>8.2f}{bits['xz']:>8.2f}{bb:>8.2f}{64 / bb:>15.1f}{0.5 * np.log2(1 / (1 - target)):>8.2f}")
    bb, held = got[0.99]; print(f"Z3  for 99% held ({held:.4f}): {bb:.2f} bits a number  -> {'holds' if 3.32 <= bb < 4 and held >= 0.99 else 'FAILS'}\n")

    print("3. What that buys, in units (each unit more doubles the list):")
    for label, f in (('lossless', 1 / h), ('99% held', 64 / got[0.99][0]), ('99.9% held', 64 / got[0.999][0]), ('99.99% held', 64 / got[0.9999][0])):
        print(f"   {label:<12} {f:>6.2f} times smaller = {np.log2(f):.1f} units more   (15 GB: {int(np.floor(np.log2(15e9 / 8 * f)))} units; a file of 2^30 bytes: {int(np.floor(np.log2(2 ** 30 / 8 * f)))})")
    print("   (15 GB is taken as 15,000,000,000 bytes with no working room. The lossless 31 is by a hair: 1.146 x 1.875e9 numbers")
    print("    against 2^31 = 2.147e9. In practice lossless compressing does not add a unit.)")
    print(f"\n{time.time() - t0:.0f} s in all.")
if __name__ == '__main__': main()
