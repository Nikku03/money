"""Writing runs as counts (experiment 33).

The person (2026-12-13): "what if we store numbers as binary bits, but instead of like 11111 we write 51. in
order to sort it."

Read as: to shorten it. A run of equal bits is written as its length and the bit: 11111 -> '5 ones'. This is
run-length encoding, an old and real way of compressing. It wins when runs are long. Three ways of costing what
is written, from the person's own notation to the thriftiest:
   as text      '51': one character for the count (a run over 9 is split) and one for the bit, 8 bits a character
   a byte a run one byte holds the count (up to 255); the bit is not written, since runs alternate
   thriftiest   the count in a code that gives short counts few bits (1 bit for a run of 1, 3 bits for 2 or 3,
                5 bits for 4 to 7, ...: the Elias gamma code); the bit is not written
The same idea one level up: runs of equal NUMBERS, written as (how many, the number), 4 + 8 bytes a run.
If 'sort' was meant as sorting the bits so that equal ones sit together: then the two counts are all that is
left, and the order, which is the information, has to be kept beside them; experiment 29 (S5) measured that the
order is as long as the list.

Lists: 18 units, 262,144 numbers of 8 bytes = 16,777,216 bits (water: 14 units).
   heavily linked (the line after 108 layers), the search halfway, the smooth surface like the picture, water.

Readings, fixed before the run:
  E1  there and back is exact: the runs give back every bit, for every list.
  E2  the heavily linked list's bits are like coin flips: runs average between 1.9 and 2.3 bits, and writing
      runs makes the file BIGGER than the plain bits in all three costings.
  E3  the search's list is 3 runs of equal numbers, under 100 bytes for 2,097,152.
  E4  the heavily linked list has no two equal neighbours: 262,144 runs of one number each, so (how many, the
      number) takes more room than the list.
  The other figures are reported as measured.

Run:  python rle_run.py > out/rle_run.out
"""
import time, numpy as np
from shape_run import search_field, general_field
from surf_run import like_picture
from zip_run import rounded, step_for

def runs_of(x):
    """Lengths of the runs of equal neighbours in x, and the first value."""
    cut = np.flatnonzero(x[1:] != x[:-1]); return np.diff(np.concatenate(([-1], cut, [x.size - 1]))), x[0]
def bit_costs(L):
    """Bits needed to write the run lengths L three ways."""
    text = int(np.ceil(L / 9).sum()) * 16; pieces = np.ceil(L / 255).astype(np.int64); byte = int((2 * pieces - 1).sum()) * 8   # a split run needs an empty run of the other bit between its pieces
    gamma = int((2 * np.floor(np.log2(L)).astype(np.int64) + 1).sum()) + 1; return text, byte, gamma

def main():
    from seal_lib import _water_state
    t0 = time.time(); n = 18; N = 1 << n
    wa = np.real(_water_state()); wa = wa / np.linalg.norm(wa); heavy = general_field(n, 108, np.random.default_rng(28 + 108))
    lists = [('heavily linked', heavy), ('search', search_field(n, (20 << 12) | (40 << 6) | 25, 201)), ('smooth (picture)', like_picture(n)), ('water', wa)]
    print("WRITING RUNS AS COUNTS (experiment 33): 11111 written as '5 ones'\n")
    print("1. Runs of equal BITS. Size after writing the runs, as a multiple of the plain bits (under 1 is smaller, over 1 is bigger).")
    print(f"   {'list':<18}{'plain bits':>13}{'runs':>12}{'bits a run':>12}{'longest':>9}{'as text 51':>12}{'a byte a run':>14}{'thriftiest':>12}")
    R = {}; exact = True
    for name, psi in lists:
        bits = np.unpackbits(np.frombuffer(np.ascontiguousarray(psi, dtype='>f8').tobytes(), dtype=np.uint8)); L, first = runs_of(bits)
        back = np.repeat((first + np.arange(L.size)) % 2, L).astype(np.uint8); exact &= bool(np.array_equal(back, bits)); c = bit_costs(L); R[name] = (bits.size / L.size, [x / bits.size for x in c])
        print(f"   {name:<18}{bits.size:>13,}{L.size:>12,}{bits.size / L.size:>12.3f}{int(L.max()):>9}{c[0] / bits.size:>12.3f}{c[1] / bits.size:>14.3f}{c[2] / bits.size:>12.3f}")
    print(f"E1  the runs give back every bit, all lists  -> {'holds' if exact else 'FAILS'}")
    m, c = R['heavily linked']; print(f"E2  heavily linked: {m:.3f} bits a run; written as runs it is {c[0]:.2f}, {c[1]:.2f} and {c[2]:.3f} times the plain size  -> {'holds' if 1.9 < m < 2.3 and min(c) > 1 else 'FAILS'}\n")

    print("2. Runs of equal NUMBERS, written as (how many, the number): 12 bytes a run.")
    print(f"   {'list':<18}{'numbers':>10}{'runs':>10}{'plain bytes':>13}{'as runs':>11}{'times plain':>13}")
    Q = {}
    for name, psi in lists:
        L, _ = runs_of(np.ascontiguousarray(psi, dtype='<f8').view(np.uint64)); Q[name] = (L.size, 12 * L.size, 8 * psi.size); print(f"   {name:<18}{psi.size:>10,}{L.size:>10,}{8 * psi.size:>13,}{12 * L.size:>11,}{12 * L.size / (8 * psi.size):>13.6f}")
    r = Q['search']; print(f"E3  the search: {r[0]} runs, {r[1]} bytes for {r[2]:,}  -> {'holds' if r[0] == 3 and r[1] < 100 else 'FAILS'}")
    r = Q['heavily linked']; print(f"E4  heavily linked: {r[0]:,} runs for {N:,} numbers, {r[1]:,} bytes against {r[2]:,}  -> {'holds' if r[0] == N and r[1] > r[2] else 'FAILS'}\n")

    print("3. The heavily linked list rounded first (so that 99% of the state is held), then runs of equal rounded numbers:")
    q, held = rounded(heavy, step_for(heavy, 0.99)); L, _ = runs_of(q); print(f"   {len(np.unique(q))} different values, {L.size:,} runs for {N:,} numbers ({N / L.size:.3f} a run, the longest {int(L.max())}); held {held:.4f}")
    print(f"   as (how many, value), a byte each: {2 * L.size:,} bytes, against {N:,} bytes plain (a byte a number) and {int(3.73 * N / 8):,} with xz (experiment 32).")
    print(f"\n{time.time() - t0:.0f} s in all.")
if __name__ == '__main__': main()
