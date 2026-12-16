"""The network as the machine's memory, at 100 units (experiment 39).

The person (2026-12-16), after experiment 38: "imagine our quantum computer given a problem, so it arranges its
qubit links and shape of connection and every neuron has an output. So the problem is storing all the numbers of
every combination, now to eridicate it, we tell or link neural network like the one we tested. So it can see how
each qubit is linked and what output they have. So they can virtually se all the combinations without storing all
the numbers, and then run the algorithm so we get an answer."

That is experiment 38's Reader put to work, and the step not yet taken there: 100 units, and an ANSWER. Here the
machine is given an algorithm on a ring of 100 units; the trained Reader (the one tested: same seed, trained again
the same way so its weights could be kept; 168,833 numbers) is told every turn and link and writes two 8 x 8
tables a unit: 12,800 numbers, the machine's whole memory, where the list would be 2^100 = 1.3e30. Every
combination is then 'seen' only when asked for (its tables multiplied round the ring), and the machine is read the
way a quantum computer is: one arrangement a run, drawn by its chance (mem_lib.py).
Judged exactly, with no list: for a short algorithm the known rule writes exact tables of size 2^layers, and the
share of one table-state in another is a product of small matrices.
An algorithm with a sure answer is also given (mem_lib.secret): turns and links, the same links again, the turns
undone plus half a turn on the units of a secret word of 100 letters; a perfect machine reads the word every run.
It is unlike the Reader's training (no unit there is left unturned in a used layer, no layer repeats its links).
Nothing here is new to science (matrix product states and their sampling; a network that writes them), and
nothing ran on a quantum computer.

Known before the readings were fixed (practice: the Reader of seed 900, other draws; out/mem_practice.out is kept):
  the tools agree with the full list where one can be stored (numbers to 1e-16, shares to 1e-6); both Readers
  trained again give experiment 38's shares to four digits. The practice Reader (seed 900) at 100 units: unseen
  algorithms of 1, 2, 3, 4 layers at 0.9990, 0.9716, 0.2940, 0.0000 of the true state (at 8 units 0.9999, 0.9973,
  0.9210, 0.0508), close to what the loss a unit at 16 units gives if it simply repeats (0.9989, 0.9658, 0.3143);
  each unit's chance of reading 1 off by 0.0011 as a rule and 0.0134 at most at 1 layer, 0.0070 and 0.0530 at 2
  layers (my first mark for 2 layers, every unit within 0.05, was missed by that one unit; the mark below was
  written after seeing it), 0.0443 and 0.3333 at 3; the secret word of 100 letters read whole in 0.43 of runs,
  98.9% of the letters right in a run, and found by the letter-by-letter majority of 100 runs for 10 words of 10
  (9 of 10 at 16 units). Nothing of seed 38's Reader beyond its 8-unit shares had been computed.

Settings, fixed before the run: seed 38. Rings of 8, 16, 50 and 100 units; 20 unseen random algorithms of each
length (1 to 4 layers) at each size; 10 secret words at each size, 100 runs each.

Readings, fixed before the run:
  M1  the tools are right where the full list can be stored: the exact tables give the list's numbers and each
      unit's chance of reading 1 (8 and 12 units, 1 to 4 layers, to 1e-10); the Reader trained again is the one
      tested (experiment 38's unseen 8-unit shares to four digits); a share worked out from tables equals the
      share worked out from lists (to 1e-4); answers drawn from tables follow the list's chances as closely as
      draws from the list itself do.
  M2  short algorithms at 100 units, never seen, from a memory of 12,800 numbers: the mean share of the true
      state is at least 0.99 at 1 layer and at least 0.9 at 2 layers.
  M3  small errors multiply: at 3 layers the mean share falls with every larger ring (8 > 16 > 50 > 100) and is
      under 0.7 at 100; and at 1, 2 and 3 layers the share at 100 units is within 0.1 of what the loss a unit
      seen at 16 units gives when it simply repeats (share at 16, to the power 100/16).
  M4  what the machine would show at 100 units, each unit's chance of reading 1 against the exact chance: at
      1 layer every unit within 0.02; at 2 layers the usual miss under 0.02 and every unit within 0.1.
  M5  an answer: on the algorithm with a sure answer, at 100 units, a run gets at least 95% of the word's
      letters right and the letter-by-letter majority of 100 runs finds the whole word for at least 8 words of
      10; but it is not a perfect machine: the chance that one run reads the whole word falls with every larger
      ring and is under 0.9 at 100.
  M6  the wall is where it was: at 4 layers the mean share at 100 units is under 0.01.
Run:  python mem_run.py train 38 WEIGHTS_FILE        (27 minutes; experiment 38's Reader again)
      python mem_run.py WEIGHTS_FILE > out/mem_run.out    (a few minutes)
"""
import sys, time, numpy as np
from mem_lib import *
from uni_mini import draw, simulate, bits, shares, numbers
from uni_run import SLOTS

TESTED = {38: (0.9999, 0.9985, 0.9505, 0.0422), 900: (0.9999, 0.9975, 0.9160, 0.0583)}      # experiment 38's unseen 8-unit shares (out/uni_mini.out, out/uni_practice.out)
SIZES = (8, 16, 50, 100)

def main(path, practice=False):
    t00 = time.time(); seed = 900 if practice else 38; model = load_reader(path); rng = np.random.default_rng(seed + 39)
    print("THE NETWORK AS THE MACHINE'S MEMORY, AT 100 UNITS (experiment 39)" + ("   [practice]" if practice else "") + "\n")
    print("M1  the tools, where the full list can still be stored")
    worst = w1 = 0.0
    for n in (8, 12):
        for L in range(1, SLOTS + 1):
            th, lk = draw(3, L, rng, SLOTS, n); psi = simulate(th, lk); X = bits(n).astype(int)
            for c in range(3): T = exact_tables(th[c], lk[c]); worst = max(worst, np.abs(ring_amp(T, X) - psi[c]).max()); w1 = max(w1, np.abs(ring_ones(T) - (psi[c] ** 2) @ bits(n)).max())
    print(f"    the exact tables against the full list, 8 and 12 units, 1 to 4 layers: numbers within {worst:.1e}, each unit's chance of reading 1 within {w1:.1e}")
    same = []; gap = 0.0
    for L in range(1, SLOTS + 1):
        th, lk = draw(100, L, np.random.default_rng(seed + 8000 + L), SLOTS, 8); psi = simulate(th, lk); by_list = shares(model, th, lk, psi)
        by_tab = np.array([ring_share(exact_tables(th[c], lk[c]), reader_tables(model, th[c], lk[c])) for c in range(100)]); gap = max(gap, np.abs(by_list - by_tab).max()); same.append(by_list.mean())
    ok_same = all(abs(a - b) < 0.0005 for a, b in zip(same, TESTED[seed]))
    print("    the Reader trained again is the one tested: experiment 38's unseen 8-unit algorithms, by layers: " + " ".join(f"{x:.4f}" for x in same) + "  (there: " + " ".join(f"{x:.4f}" for x in TESTED[seed]) + f")   {'the same' if ok_same else 'NOT the same'}")
    print(f"    share worked out from tables against share worked out from lists, those 400 algorithms: within {gap:.1e}")
    th, lk = draw(1, 2, rng, SLOTS, 8); T = reader_tables(model, th[0], lk[0]); p = ring_amp(T, bits(8).astype(int)) ** 2; p = p / p.sum(); X = ring_sample(T, 20000, rng)
    tv = 0.5 * np.abs(np.bincount((X * (1 << np.arange(8))).sum(1), minlength=256) / 20000 - p).sum(); tv0 = 0.5 * np.abs(np.bincount(rng.choice(256, 20000, p=p), minlength=256) / 20000 - p).sum()
    print(f"    20,000 answers drawn from the Reader's tables (8 units): {tv:.4f} from its own list's chances (20,000 draws from that list itself: {tv0:.4f})")
    ok1 = worst < 1e-10 and w1 < 1e-10 and ok_same and gap < 1e-4 and tv < 2 * tv0 + 0.01; print(f"    M1 {'holds' if ok1 else 'FAILS'}\n")

    print(f"The machine's memory for a ring of 100 units: the Reader's {numbers(model):,} numbers (the same for any ring and any algorithm) and the tables it writes,")
    print(f"100 x 2 x 8 x 8 = 12,800 numbers. The list would be 2^100 = {2.0 ** 100:.2e} numbers.\n")
    res = {}; miss = {}
    for n in SIZES:
        for L in range(1, SLOTS + 1):
            th, lk = draw(20, L, np.random.default_rng(seed + 39000 + 100 * n + L), SLOTS, n); sh = []; ms = []
            for c in range(20): E = exact_tables(th[c, :L], lk[c, :L]); R = reader_tables(model, th[c], lk[c]); sh.append(ring_share(E, R)); ms.append(np.abs(ring_ones(E) - ring_ones(R)))
            res[n, L] = np.array(sh); miss[n, L] = np.array(ms)
    print("M2, M3, M6  unseen random algorithms: the share of the true state the machine's memory holds (mean of 20; 1 = exact)")
    print(f"    {'layers':>6} | " + " ".join(f"{str(n) + ' units':>10}" for n in SIZES) + f" | {'worst at 100':>12} | {'if the loss a unit at 16 simply repeats, at 100':>48}")
    for L in range(1, SLOTS + 1): print(f"    {L:>6} | " + " ".join(f"{res[n, L].mean():>10.4f}" for n in SIZES) + f" | {res[100, L].min():>12.4f} | {res[16, L].mean() ** (100 / 16):>48.4f}")
    m = {L: float(res[100, L].mean()) for L in range(1, SLOTS + 1)}; ok2 = m[1] >= 0.99 and m[2] >= 0.9
    ok3 = all(res[a, 3].mean() > res[b, 3].mean() for a, b in zip(SIZES, SIZES[1:])) and m[3] < 0.7 and all(abs(m[L] - res[16, L].mean() ** (100 / 16)) < 0.1 for L in (1, 2, 3)); ok6 = m[4] < 0.01
    print(f"    M2 {'holds' if ok2 else 'FAILS'}   M3 {'holds' if ok3 else 'FAILS'}   M6 {'holds' if ok6 else 'FAILS'}\n")
    print("M4  what the machine would show: each unit's chance of reading 1, against the exact chance (100 units; 20 algorithms x 100 units a row)")
    print(f"    {'layers':>6} | {'usual miss':>10} {'largest miss':>13}")
    for L in range(1, SLOTS + 1): print(f"    {L:>6} | {miss[100, L].mean():>10.4f} {miss[100, L].max():>13.4f}")
    ok4 = miss[100, 1].max() < 0.02 and miss[100, 2].mean() < 0.02 and miss[100, 2].max() < 0.1; print(f"    M4 {'holds' if ok4 else 'FAILS'}\n")

    print("M5  an algorithm with a sure answer: a secret word of one letter a unit (10 words a size, 100 runs a word)")
    print(f"    {'units':>6} | {'chance one run reads the whole word':>35} | {'letters right in a run':>23} | {'words found by the letter-by-letter majority of 100 runs':>58}")
    sec = {}
    for n in SIZES:
        one = []; letters = []; found = 0
        for k in range(10):
            th, lk, s = secret(n, np.random.default_rng(seed + 39500 + 100 * n + k), SLOTS); R = reader_tables(model, th, lk)
            one.append(float(np.exp(2 * np.log(max(abs(ring_amp(R, s[None])[0]), 1e-300)) - ring_inner(R, R)[0]))); X = ring_sample(R, 100, rng); letters.append((X == s).mean()); found += int(((X.mean(0) > 0.5) == s).all())
        sec[n] = (float(np.mean(one)), float(np.mean(letters)), found); print(f"    {n:>6} | {sec[n][0]:>35.4f} | {100 * sec[n][1]:>22.1f}% | {found:>52} of 10")
    ok5 = M5(sec); print(f"    M5 {'holds' if ok5 else 'FAILS'}\n")
    print("Reading: " + ", ".join(f"M{i + 1} {'holds' if ok else 'FAILS'}" for i, ok in enumerate((ok1, ok2, ok3, ok4, ok5, ok6))) + f".   [{time.time() - t00:.0f} s]")

def M5(sec): one = [sec[n][0] for n in SIZES]; return sec[100][1] >= 0.95 and sec[100][2] >= 8 and all(a > b for a, b in zip(one, one[1:])) and one[-1] < 0.9

if __name__ == '__main__':
    if sys.argv[1] == 'train': print(f"seed {sys.argv[2]}: unseen 8-unit shares by layers: " + " ".join(f"{x:.4f}" for x in train_reader(int(sys.argv[2]), sys.argv[3])))
    else: main(sys.argv[1], practice=len(sys.argv) > 2 and sys.argv[2] == 'practice')
