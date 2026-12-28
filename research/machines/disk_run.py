"""A formula for the list, and how far it goes on the world's disks (experiment 42)

The person (2026-12-16): "ok, look at our numbers table and analyse them and see if you can comeup with the
formula to manage them and not exceed the total disk size of the world."

What is done, on the thread's kind of algorithm (a line of units; a step is a turn on every unit, any angle, then a
link between every two neighbours):
  LOOK     the list itself at 20 units (1,048,576 numbers) after 2, 8 and 20 steps: signs, repeats, sizes,
           neighbours, what a zip program saves (against dice-thrown numbers), and what folding the list in the
           middle shows (how many patterns the fold needs of the 1,024 it could need).
  FORMULA  the known one, a row of small tables (a 'matrix product state'): the number of a combination = one
           small table for each unit, picked by that unit's 0 or 1, multiplied along the row. The row holds about
           2 x units x side x side numbers (16 bytes x units x side x side), where the side is how many patterns a
           cut of the row must carry.
  GROWTH   100 units (the list would be 2^100 numbers): after every step, at the 40 cuts in the middle of the row,
           the side needed to hold the state to 12 digits, and the side needed when a millionth may be dropped at
           a cut. Tables exact (only what weighs under 1e-12 is dropped at a cut) up to a side of 512; the run
           stops when tables of 512 no longer hold the state.
  SHAPE    24 units as a line and as a 4 x 6 grid, from the full list: the side the middle cut needs (one link
           crosses it on the line, four on the grid).
  BUDGET   from the measured growth: the steps whose tables fit a 1 TB disk and the world's disks. The world's
           disks: IDC puts the installed base of storage at about 13 zettabytes in 2026 (1.3e22 bytes;
           https://www.idc.com/resource-center/definitions/what-are-the-global-datasphere-and-global-storagesphere/,
           as a web search of 2026-12-16 gave it). Beside it the rule that needs no measurement: one link across
           a cut can at most double the side, so after k steps the side is never over 2^k on a line.
Nothing here is new to science: the row of tables is the matrix product state (experiments 23-35 of this thread
used it), that tangling across a cut grows with the steps and with the links crossing it is the known growth of
entanglement, and the doubling rule is the link's rank. What the budget is NOT: a measurement past the steps run
here. It carries the last measured growth forward, which is a guess; the time to work with tables that large runs
out long before the disks do; other algorithms (other turns, more links) grow faster, up to the doubling rule.
Nothing ran on a quantum computer.

Known before the readings were fixed (practice, seed 900: a first look with one stream of draws, not kept, and
then two passes of this script with a stream for each part; out/disk_practice.out is the second pass):
  LOOK: plus signs 0.4986 to 0.5005 of the numbers; no size appeared twice; the largest 1% of the combinations
  held 0.88, 0.62, 0.46 (first look) and 0.77, 0.54, 0.38 (script) of all the chance at 2, 8 and 20 steps (dice-
  thrown numbers: 0.08); a zip program (zlib) shrank the list to 0.962 to 0.969 of its size and dice-thrown numbers
  to 0.959; the fold needed 4, 60, 353 and 4, 34, 390 patterns of 1,024. GROWTH: the side for 12 digits was 2, 4,
  8, 14.4, 21.7, 30.3, 40.9, 55.3 at steps 1 to 8 and then grew by 1.29 falling to 1.18 a step (315.8 at step 16,
  the last step before tables of 512 cut anything; the doubling rule allows 65,536 there); in the first look by
  1.28 falling to 1.20 (312.8 at step 17). The side with a millionth dropped grew by 1.24 falling to 1.09 a step
  from step 8 (137.8 at step 21; first look 122.0). The tangling across a cut rose from 0.39 bits to 2.56 bits at
  step 21, by 0.16 bits a step early and 0.04 late (first look: 0.14 and 0.10): the growth slows, so carrying the
  last factor forward overstates the memory if that goes on. The run stopped at step 22; a step at a side of 512
  took about 35 seconds. LOSS: lost 5.8e-05 against 7.9e-05 dropped. SHAPE (two algorithms each): the line's
  middle cut needed a side of 8 to 14 at step 4; the grid's 16, 201 to 240, 1,293 to 1,712 and 3,235 to 3,696 at
  steps 1 to 4. BUDGET as that pass printed it: 100 units in a line fit a 1 TB disk for 37 steps and the world's
  disks for 93 (65 and 164 with a millionth dropped; 14 and 31 by the doubling rule).
  First-guess marks that the first pass of the script showed wrong, changed before declaring: the tool's mark was
  1e-10 (what is dropped at a cut, 1e-12, moves a weight by up to about 1e-6; the difference was 2.6e-08); 'steady
  growth, a factor between 1.1 and 1.35' (step 8 had 1.35 and the factor falls with the steps: now 'far under
  doubling and still growing', and the slowing is a reading of its own); 'the factor of steps 8 to 13 gives the
  last exact step within 15%' (it gave 20% too much, because the growth slows: now 'never understates'); '2 x
  units x side x side within 25% of the real count' (it was 17% to 40% over; the first look 11% under to 14% over:
  now within a factor of 1.5, which is less than one step's growth). My first plan also had a full-list check of
  the growth at 24 units; it was dropped for time (experiment 41's Q1 and D3 below check the tool).

Settings, fixed before the run: seed 42 (each part its own stream). LOOK: 20 units, steps 2, 8, 20. GROWTH: 100
units, tables up to 512, the cuts between units 30|31 ... 69|70; a step is 'exact' while tables of 512 have cut
nothing; the side with a millionth dropped is read while they have cut under 1e-8 in all. The growth factor carried
into the budget is the mean factor of the last 6 steps read. LOSS: 20 units, 12 steps, a millionth dropped at every
cut, against the full list. SHAPE: 24 units, 2 algorithms each, 6 steps. BUDGET: disks of 1e12 and 1.3e22 bytes,
8 bytes a number.

Readings, fixed before the run:
  D1  the list looks like noise one number at a time: at 2, 8 and 20 steps plus signs are 0.49 to 0.51 of the
      numbers, over 99.9% of the sizes appear once, and a zip program saves no more than 2 points more than it
      saves on dice-thrown numbers.
  D2  but it is not noise: the largest 1% of the combinations hold over a fifth of all the chance at each of the
      three steps (dice: about 0.08), and folded in the middle the list needs under a tenth of the 1,024 patterns
      at 8 steps and under two thirds at 20.
  D3  the tool is right: the weights of the patterns at the middle cut read from the row of tables are the fold's
      of the full list (16 units, 10 steps; within 1e-6).
  D4  the doubling rule holds and is far from reached: at every step the largest side is no more than 2^steps,
      and at the last exact step the side needed is under a hundredth of 2^steps.
  D5  far under doubling and still growing: from step 8 the side for 12 digits grows by a factor between 1.05 and
      1.5 at every exact step (there are at least 14), and the side with a millionth dropped by a factor between
      1.05 and 1.35 at every step it is read.
  D6  the growth slows: with a millionth dropped, the mean factor of the last 4 steps read is under the mean
      factor of steps 8 to 11.
  D7  carried forward, the early growth never understates: the factor of steps 8 to 13 gives for the last exact
      step a side between 0.95 and 1.5 times the side needed.
  D8  the memory formula is right to within a step's growth: 2 x units x side x side is between two thirds of and
      1.5 times the tables' real count at every exact step from 8.
  D9  dropping a millionth at a cut costs about what it says: at 20 units after 12 steps the share of the true
      state lost is between a third of and three times the sum of what was dropped.
  D10 the shape decides: at step 4 the grid's middle cut needs a side over 1,000 (both algorithms) and the line's
      under 50.
The BUDGET is printed from the last factors read and is not a reading.
Run:  python disk_run.py > out/disk_run.out      (about 8 minutes)
"""
import sys, time, zlib, numpy as np
from pat_run import Line, full_step

WORLD = 1.3e22; DISK = 1e12; BYTES = 8

class Row(Line):
    """The line of tables, also keeping at the watched cuts the weights of the patterns before anything is dropped."""
    watch = ()
    def links(s):
        assert s.c == 0; s.spec = {}
        for i in range(s.n - 1):
            a, b = s.A[i], s.A[i + 1]; l, r = a.shape[0], b.shape[2]; th = np.einsum('lxm,myr->lxyr', a, b); th[:, 1, 1, :] *= -1
            u, S, vh = np.linalg.svd(th.reshape(l * 2, 2 * r), full_matrices=False); w = S ** 2; tot = w.sum(); tail = tot - np.cumsum(w); m = int(np.argmax(tail <= s.eps * tot)) + 1
            if i in s.watch: s.spec[i] = w / tot
            if m > s.cap: m = s.cap; s.forced += float(tail[m - 1] / tot)
            s.lost += float(tail[m - 1] / tot); S = S[:m] / np.sqrt(w[:m].sum() / tot); s.A[i] = u[:, :m].reshape(l, 2, m); s.A[i + 1] = (S[:, None] * vh[:m]).reshape(m, 2, r)
        s.c = s.n - 1

def bits_of(p): p = p[p > 1e-300]; return float(-(p * np.log2(p)).sum())
def need(p, eps): return int(np.argmax(1 - np.cumsum(p) <= eps)) + 1                 # p falls along its length
def gmean(v): return float(np.exp(np.mean(np.log(v))))
def list_step(psi, n, th, edges):
    """A step on the full list for any shape: the turns, then a link on every listed pair."""
    psi = psi.reshape((2,) * n)
    for i in range(n): c, w = np.cos(th[i] / 2), np.sin(th[i] / 2); a = np.moveaxis(psi, i, 0); a0 = a[0].copy(); a[0] = c * a0 - w * a[1]; a[1] *= c; a[1] += w * a0
    for i, j in edges: sl = [slice(None)] * n; sl[i] = 1; sl[j] = 1; psi[tuple(sl)] *= -1
    return psi.reshape(-1)
def fit_steps(B, n, k0, side0, g): return int(np.floor(k0 + np.log(np.sqrt(B / (2 * BYTES * n)) / side0) / np.log(g)))
def fit_rule(B, n, links=1): return int(np.floor(np.log2(np.sqrt(B / (2 * BYTES * n))) / links))

def main(practice=False):
    t00 = time.time(); seed = 900 if practice else 42; ok = {}
    print("A FORMULA FOR THE LIST, AND HOW FAR IT GOES ON THE WORLD'S DISKS (experiment 42)" + ("   [practice]" if practice else "") + "\n")

    # ---- LOOK
    rng = np.random.default_rng([seed, 1]); n = 20; N = 1 << n; psi = np.zeros(N); psi[0] = 1; row = Row(n, 10 ** 9); look = {}
    dice = rng.standard_normal(N) / np.sqrt(N); zd = len(zlib.compress(dice.tobytes(), 9)) / dice.nbytes; td = float(np.sort(dice ** 2)[::-1][: N // 100].sum() / (dice ** 2).sum())
    print(f"LOOK  the list itself: {n} units, {N:,} numbers (dice-thrown numbers beside it: a zip keeps {zd:.3f} of their size; their largest 1% hold {td:.3f} of the chance)")
    print(f"    {'steps':>5} | {'plus signs':>10} | {'sizes seen once':>15} | {'largest 1% hold':>15} | {'99% of the chance is in':>23} | {'neighbours alike':>16} | {'a zip keeps':>11} | {'the fold needs':>14} | {'the tables hold':>15}")
    for k in range(1, 21):
        th = rng.uniform(-np.pi, np.pi, n); row.turns(th); row.links(); row.look(0, rng); psi, _ = full_step(psi, n, th, [])
        if k in (2, 8, 20):
            ch = np.sort(psi ** 2)[::-1]; cum = np.cumsum(ch) / ch.sum(); top = float(cum[N // 100 - 1]); in99 = (int(np.argmax(cum >= 0.99)) + 1) / N
            S = np.linalg.svd(psi.reshape(1 << 10, 1 << 10), compute_uv=False); p = S ** 2 / (S ** 2).sum()
            look[k] = dict(plus=float((psi > 0).mean()), once=np.unique(np.abs(psi)).size / N, top=top, z=len(zlib.compress(psi.tobytes(), 9)) / psi.nbytes, fold=need(p, 1e-12))
            nb = float(np.corrcoef(np.abs(psi[:-1]), np.abs(psi[1:]))[0, 1])
            print(f"    {k:>5} | {look[k]['plus']:>10.4f} | {look[k]['once']:>15.4%} | {top:>15.3f} | {in99:>12.1%} of them | {nb:>+16.2f} | {look[k]['z']:>11.3f} | {look[k]['fold']:>6} of 1,024 | {row.numbers():>15,}", flush=True)
            if k == 20: print("    five of the numbers after 20 steps:  " + "   ".join(f"{x:020b} {psi[x]:+.6f}" for x in (0, 1, 2, 3, 777777)))
    ok[1] = all(0.49 <= v['plus'] <= 0.51 and v['once'] > 0.999 and v['z'] >= zd - 0.02 for v in look.values())
    ok[2] = all(v['top'] > 0.2 for v in look.values()) and look[8]['fold'] < 102.4 and look[20]['fold'] < 1024 * 2 / 3
    print(f"    D1 (one number at a time it looks like noise) {'holds' if ok[1] else 'FAILS'}   D2 (but a few combinations hold most of the chance, and the fold needs few patterns) {'holds' if ok[2] else 'FAILS'}\n")

    # ---- the tool
    rng = np.random.default_rng([seed, 2]); n = 16; row = Row(n, 10 ** 9); row.watch = (7,); psi = np.zeros(1 << n); psi[0] = 1
    for k in range(10): th = rng.uniform(-np.pi, np.pi, n); row.turns(th); row.links(); sp = row.spec[7]; row.look(0, rng); psi, _ = full_step(psi, n, th, [])
    S = np.linalg.svd(psi.reshape(256, 256), compute_uv=False); p = S ** 2 / (S ** 2).sum(); q = np.zeros(256); q[: len(sp)] = sp[:256]; d = float(np.abs(p - q).max()); ok[3] = d < 1e-6
    print(f"TOOL  the patterns' weights at the middle cut, read from the row of tables against the full list's fold (16 units, 10 steps): largest difference {d:.1e}   D3 {'holds' if ok[3] else 'FAILS'}\n")

    # ---- GROWTH
    rng = np.random.default_rng([seed, 3]); n = 100; cap = 512; row = Row(n, cap); row.watch = tuple(range(30, 70)); G = []
    print(f"GROWTH  {n} units (the list: 2^100 = {2.0 ** 100:.2e} numbers), tables exact up to a side of {cap}; the side needed is the usual one of the 40 cuts in the middle")
    print(f"    {'step':>4} | {'tangling at a cut':>17} | {'side for 12 digits':>18} {'x':>5} | {'side, a millionth dropped':>25} {'x':>5} | {'largest side':>12} {'doubling rule':>13} | {'numbers held':>12} {'2 x units x side^2':>18} | {'cut by the 512':>14} | time")
    for k in range(1, 61):
        t0 = time.time(); row.turns(rng.uniform(-np.pi, np.pi, n)); row.links(); sp = list(row.spec.values())
        g = dict(k=k, bits=float(np.mean([bits_of(p) for p in sp])), s12=gmean([need(p, 1e-12) for p in sp]), s6=gmean([need(p, 1e-6) for p in sp]), side=row.side(), held=row.numbers(), forced=row.forced, t=time.time() - t0)
        g['exact'] = row.forced == 0.0; g['read6'] = row.forced < 1e-8; G.append(g); f12 = g['s12'] / G[-2]['s12'] if k > 1 else float('nan'); f6 = g['s6'] / G[-2]['s6'] if k > 1 else float('nan')
        print(f"    {k:>4} | {g['bits']:>12.3f} bits | {g['s12'] if g['exact'] else float('nan'):>18.1f} {f12 if g['exact'] else float('nan'):>5.2f} | {g['s6'] if g['read6'] else float('nan'):>25.1f} {f6 if g['read6'] else float('nan'):>5.2f} | {g['side']:>12} {2 ** k:>13,} | {g['held']:>12,} {2 * n * g['s12'] ** 2 if g['exact'] else float('nan'):>18,.0f} | {g['forced']:>14.1e} | {g['t']:.0f} s", flush=True)
        if row.forced > 1e-8: break
        row.look(0, rng)
    E = [g for g in G if g['exact']]; R = [g for g in G if g['read6']]; K12 = E[-1]['k']; K6 = R[-1]['k']; by = {g['k']: g for g in G}
    ok[4] = all(g['side'] <= 2 ** g['k'] for g in G) and E[-1]['s12'] < 2.0 ** K12 / 100
    f12 = [by[k]['s12'] / by[k - 1]['s12'] for k in range(8, K12 + 1)]; f6 = [by[k]['s6'] / by[k - 1]['s6'] for k in range(8, K6 + 1)]
    ok[5] = K12 >= 14 and all(1.05 <= f <= 1.5 for f in f12) and all(1.05 <= f <= 1.35 for f in f6)
    ok[6] = float(np.mean(f6[-4:])) < float(np.mean(f6[:4]))
    early = (by[13]['s12'] / by[8]['s12']) ** 0.2; guess = by[13]['s12'] * early ** (K12 - 13); ok[7] = 0.95 <= guess / E[-1]['s12'] <= 1.5
    off = [2 * n * by[k]['s12'] ** 2 / by[k]['held'] for k in range(8, K12 + 1)]; ok[8] = min(off) >= 2 / 3 and max(off) <= 1.5
    g12 = (E[-1]['s12'] / by[K12 - 6]['s12']) ** (1 / 6); g6 = (R[-1]['s6'] / by[K6 - 6]['s6']) ** (1 / 6); tcap = G[-1]['t']
    print(f"    exact to step {K12} (the side for 12 digits is read to there); the side with a millionth dropped is read to step {K6}; the run stopped at step {G[-1]['k']}")
    print(f"    D4 (never over the doubling rule, and at step {K12} the side needed is {E[-1]['s12']:.0f} against the rule's {2 ** K12:,}) {'holds' if ok[4] else 'FAILS'}")
    print(f"    D5 (far under doubling and still growing from step 8: the side for 12 digits by {min(f12):.2f} to {max(f12):.2f} a step, with a millionth dropped by {min(f6):.2f} to {max(f6):.2f}) {'holds' if ok[5] else 'FAILS'}")
    print(f"    D6 (the growth slows: with a millionth dropped, {np.mean(f6[:4]):.3f} a step over steps 8 to 11 and {np.mean(f6[-4:]):.3f} over the last 4 read) {'holds' if ok[6] else 'FAILS'}")
    print(f"    D7 (the factor of steps 8 to 13, {early:.3f}, gives {guess:.1f} for step {K12}, where {E[-1]['s12']:.1f} was needed: {guess / E[-1]['s12']:.2f} times) {'holds' if ok[7] else 'FAILS'}")
    print(f"    D8 (2 x units x side x side is {min(off):.2f} to {max(off):.2f} times the tables' real count, steps 8 to {K12}) {'holds' if ok[8] else 'FAILS'}")
    print(f"    the growth factors carried into the budget (the last 6 steps read): {g12:.3f} a step for 12 digits, {g6:.3f} with a millionth dropped; the tangling rose by {(by[8]['bits'] - by[2]['bits']) / 6:.2f} bits a step over steps 2 to 8 and by {(R[-1]['bits'] - by[K6 - 6]['bits']) / 6:.2f} over the last 6\n")

    # ---- LOSS
    rng = np.random.default_rng([seed, 4]); n = 20; row = Row(n, 10 ** 9, eps=1e-6); full = Row(n, 10 ** 9); psi = np.zeros(1 << n); psi[0] = 1
    for k in range(12): th = rng.uniform(-np.pi, np.pi, n); row.turns(th); row.links(); row.look(0, rng); full.turns(th); full.links(); full.look(0, rng); psi, _ = full_step(psi, n, th, [])
    v = row.state(); miss = 1 - float((v @ psi) ** 2 / ((v @ v) * (psi @ psi))); ok[9] = row.lost / 3 <= miss <= 3 * row.lost
    print(f"LOSS  20 units, 12 steps, a millionth dropped at every cut: the tables hold {row.numbers():,} numbers (to 12 digits: {full.numbers():,}; the list: {1 << n:,});")
    print(f"    share of the true state lost {miss:.2e}; the sum of what was dropped {row.lost:.2e} (ratio {miss / row.lost:.2f})   D9 {'holds' if ok[9] else 'FAILS'}\n")

    # ---- SHAPE
    n = 24; rows_, cols = 4, 6; line = [(i, i + 1) for i in range(n - 1)]
    grid = [(c * rows_ + r, c * rows_ + r + 1) for c in range(cols) for r in range(rows_ - 1)] + [(c * rows_ + r, (c + 1) * rows_ + r) for c in range(cols - 1) for r in range(rows_)]
    print(f"SHAPE  24 units from the full list ({1 << n:,} numbers): the side the middle cut needs for 12 digits (it could need 4,096). Line: 1 link crosses the cut; 4 x 6 grid: {sum(1 for i, j in grid if i < 12 <= j)} links")
    shape = {}
    for name, edges in (("line", line), ("grid", grid)):
        for a in range(2):
            rng = np.random.default_rng([seed, 5, a]); psi = np.zeros(1 << n); psi[0] = 1; out = []
            for k in range(6): psi = list_step(psi, n, rng.uniform(-np.pi, np.pi, n), edges); S = np.linalg.svd(psi.reshape(1 << 12, 1 << 12), compute_uv=False); p = S ** 2 / (S ** 2).sum(); out.append((need(p, 1e-12), bits_of(p)))
            shape[name, a] = out; print(f"    {name}, algorithm {a + 1}:  side at steps 1 to 6: " + " ".join(f"{s:>5,}" for s, _ in out) + "    tangling in bits: " + " ".join(f"{b:5.2f}" for _, b in out), flush=True)
    ok[10] = all(shape["grid", a][3][0] > 1000 and shape["line", a][3][0] < 50 for a in range(2)); gg = gmean([shape["grid", a][2][0] / shape["grid", a][0][0] for a in range(2)]) ** 0.5
    print(f"    D10 (at step 4 the grid's cut needs a side over 1,000 and the line's under 50) {'holds' if ok[10] else 'FAILS'}      the grid's side grew by about {gg:.1f} a step over steps 1 to 3 ({gg ** 0.25:.2f} for each link that crosses)\n")

    # ---- BUDGET
    s12, s6 = E[-1]['s12'], R[-1]['s6']
    print("BUDGET  how far the formula goes (not a reading: the measured growth of the last steps, carried forward)")
    print(f"    the formula: number(combination) = table_1[bit 1] x table_2[bit 2] x ... x table_n[bit n];   bytes = 16 x units x side x side;   side = {s12:.0f} x {g12:.3f}^(steps - {K12}) for 12 digits on a line")
    print(f"    the plain list (8 bytes a number): a 1 TB disk holds {int(np.floor(np.log2(DISK / BYTES)))} units' list; the world's disks ({WORLD:.1e} bytes) hold {int(np.floor(np.log2(WORLD / BYTES)))} units'")
    print(f"    {'':<58} | {'1 TB disk':>10} | {'the world':>10} | {'1,000 worlds':>12}")
    for label, nn in (("100 units in a line", 100), ("1,000 units in a line", 1000)):
        print(f"    {label + ', steps by the doubling rule (sure)':<58} | {fit_rule(DISK, nn):>10} | {fit_rule(WORLD, nn):>10} | {fit_rule(1000 * WORLD, nn):>12}")
        print(f"    {label + ', to 12 digits (measured growth)':<58} | {fit_steps(DISK, nn, K12, s12, g12):>10} | {fit_steps(WORLD, nn, K12, s12, g12):>10} | {fit_steps(1000 * WORLD, nn, K12, s12, g12):>12}")
        print(f"    {label + ', a millionth dropped at a cut':<58} | {fit_steps(DISK, nn, K6, s6, g6):>10} | {fit_steps(WORLD, nn, K6, s6, g6):>10} | {fit_steps(1000 * WORLD, nn, K6, s6, g6):>12}")
    kw = fit_steps(WORLD, 100, K6, s6, g6); print(f"      (a millionth at each of 99 cuts for {kw} steps adds up to about {99 * kw * 1e-6:.1%} of the state lost, by D9's rule)")
    side_w = np.sqrt(WORLD / (2 * BYTES * 100)); gl = gg ** 0.25
    print(f"    {'100 units as a 10 x 10 grid, doubling rule':<58} | {fit_rule(DISK, 100, 10):>10} | {fit_rule(WORLD, 100, 10):>10} | {fit_rule(1000 * WORLD, 100, 10):>12}")
    print(f"    {'  the same, by the small grid (a guess)':<58} | {np.log(np.sqrt(DISK / 1600)) / np.log(gl ** 10):>10.1f} | {np.log(side_w) / np.log(gl ** 10):>10.1f} | {np.log(side_w * np.sqrt(1000)) / np.log(gl ** 10):>12.1f}")
    kd = fit_steps(DISK, 100, K12, s12, g12); side_d = np.sqrt(DISK / 1600); yr = 3.156e7
    print(f"    time, by the usual rule that the work grows with the side cubed (a step at a side of {cap} took {tcap:.0f} s here): a step at the 1 TB side ({side_d:,.0f}) about {tcap * (side_d / cap) ** 3 / 86400:,.0f} days; at the world's side ({side_w:.1e}) about {tcap * (side_w / cap) ** 3 / yr:.0e} years")
    print(f"    a disk 1.3e10 times larger than 1 TB buys {fit_steps(WORLD, 100, K12, s12, g12) - kd} more steps: each step multiplies the memory by about {g12 ** 2:.2f}")
    print("\nReading: " + ", ".join(f"D{i} {'holds' if ok[i] else 'FAILS'}" for i in sorted(ok)) + f".   [{time.time() - t00:.0f} s]")

if __name__ == '__main__': main(practice=len(sys.argv) > 1 and sys.argv[1] == 'practice')
