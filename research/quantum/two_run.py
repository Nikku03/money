"""Experiment 49: the second build of the one machine (two_lib.py), tested where the exact answer is still available
and tried at 100 units. Nothing here is new to science: the tables are matrix product states, the question in
tables a matrix product operator, the meet the mixed Schrodinger-Heisenberg picture, the walk a budgeted Pauli
expansion, the Fourier transform the textbook circuit. Everything is a noiseless simulation on an ordinary computer.

Readings, fixed before the run:
  B1  Exact tools at 12 units. On 4 random programs with complex steps (turns, phases, signs, random-pair links,
      a cnot, a controlled phase, a T step, an x-turn) every way (tables, cone, meet, walk) gives every single
      chance and every pair's joint within 1e-9 of the full list; the Toffoli built from H, T and cnots is right
      on all 8 inputs; the Fourier transform there and back at 10 units returns x in 20 of 20 readings.
  B2  Budget. No run's peak count of numbers held exceeds its budget.
  B3  A complex algorithm at 100 units. The Fourier transform there and back on a random x, in tables: the meter
      is 1 (within 1e-9), 20 of 20 readings equal x, and the peak stays within the budget.
  B4  The meet's guide, where the list can check it: 22 units, box 16 (budget 45,056); a line at 14 and at 16
      layers and a 2 x 11 grid at 7 layers; 3 machines each (the third with phases on every unit); 8 questions
      each, 72 forced meet answers. Every miss is within its guide (miss <= off + 1e-9); at least 36 are trusted
      (off <= 0.1); the largest miss among the trusted answers is 0.1 or less.
  B5  The meet's reach at 100 units (budget 3,276,800, box 64): a line at 28 layers, a 2 x 50 grid at 8 layers,
      a line with phases at 20 layers; 6 questions each. The tables' meter is under 0.99 in all three (the tables
      alone would not answer with trust); all 18 answers are trusted by the door (meet or cone); the meet at a
      split three layers earlier agrees with the door's answer within 0.01 on every question.
  B6  Pair questions at 100 units. (a) On a line after 4 layers the tables' joints are within 1e-6 of the cone's
      exact joints on 6 pairs. (b) On random pairs after 3 layers the cone answers all 6 pairs exactly (off 0).
      (c) On random pairs after 5 layers at least 4 of the 6 pairs are trusted (walk or meet).
  B7  The heavy case against the first build (one_lib.py): 100 units, random pairs, 6 and 7 layers, the same
      programs and budget, the same 6 questions. The second build has at least as many trusted answers as the
      first at each depth and more in total.
  B8  The walk's guides, where the list can check them: 22 units, random pairs, 6 layers, 3 machines (the third
      with phases), 8 questions each, 24 forced walk answers. Every miss is within its guide (miss <= off + 1e-9);
      at least 12 are trusted; the largest miss among the trusted answers is 0.1 or less.

Known before the readings were fixed (practice, seed 900, out/two_practice.out, 1,041 s, all eight held; and
scratch trials on the same seed): the tools matched the list to 1e-14; the Fourier transform there and back ran at
100 units in about a minute (3,152 numbers held, side 2: the transform of a plain string is a product state);
the meet answered with trust at 28 layers on the 100-unit line (tables alone trusted to about 20) and at 8 to 10
layers on the 2 x 50 grid (tables: 6), two splits agreeing within 0.003; at 22 units the meet's guide held on all
72 answers (trusted 24, 12 and 17 of 24 at the three settings of B4, largest trusted miss 0.026); the walk's
guides held on all 24 answers at 6 layers (19 trusted, largest trusted miss 0.0034; in a scratch trial at 7
layers 10 trusted); pairs in the heavy case at 5 layers were trusted on 4 of 6 in practice and 6 of 6 in a
scratch trial, which is why B6(c) asks for 4; in the heavy case at 100 units the second build was trusted on 4
of 6 at 6 layers against the first build's 2, and 2 against 2 at 7 (a scratch trial on other programs: 5 against
4, and 0 against 0). An exact answer has off 0 and a miss of 1e-16, which is why the guide check allows 1e-9.
The first guesses that practice changed: B6(c) asked for all 6 pairs; nothing else.
Seeds: practice 900; the run 49.
"""
import sys, time, numpy as np
sys.path.insert(0, '.')
import two_lib, one_lib
from two_lib import One, list_run, joint_of
from ask_run import grid_nbr, edges_of

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 49
T0 = time.time(); PEAKS = []; HOLD = {}
def say(*a): print(*a, flush=True)
def verdict(name, ok, text): HOLD[name] = bool(ok); say(f"  {name}: {'HOLD' if ok else 'FAIL'}. {text}")
def note(m): PEAKS.append((m.peak, m.budget))
def exact(psi, n, u): p = np.moveaxis(np.abs(psi.reshape((2,) * n)) ** 2, u, 0); return float(p[1].sum() / p.sum())
def mixed(m, n, layers, rng):
    for _ in range(layers):
        for u in range(n):
            m.turn(u, rng.uniform(-np.pi, np.pi))
            if rng.random() < 0.5: m.phase(u, rng.uniform(-np.pi, np.pi))
            if rng.random() < 0.2: m.sign(u)
        p = rng.permutation(n)
        for j in range(0, n - 1, 2): m.link(int(p[j]), int(p[j + 1]))
        a, b = rng.choice(n, 2, replace=False); m.cnot(int(a), int(b)); a, b = rng.choice(n, 2, replace=False); m.cphase(int(a), int(b), rng.uniform(-np.pi, np.pi)); m.t_gate(int(rng.integers(n))); m.rx(int(rng.integers(n)), rng.uniform(-np.pi, np.pi))
def layered(n, K, E, rng, phases=False, **kw):
    """K layers of wild turns (and phases) with the links E; E None means random pairs, fresh each layer."""
    m = One(n, **kw)
    for k in range(K):
        for u in range(n):
            m.turn(u, rng.uniform(-np.pi, np.pi))
            if phases: m.phase(u, rng.uniform(-np.pi, np.pi))
        links = E if E is not None else [(int(p[j]), int(p[j + 1])) for p in [rng.permutation(n)] for j in range(0, n - 1, 2)]
        for a, b in links: m.link(a, b)
    return m
def qft_round(nn, rng, force=None):
    x = rng.integers(0, 2, nn); m = One(nn)
    for i in range(nn):
        if x[i]: m.flip(i)
    m.qft(list(range(nn))); m.iqft(list(range(nn))); t0 = time.time(); m.run(force=force); out, meter = m.read(20); note(m)
    return int((out == x).all(1).sum()), meter, m, time.time() - t0

say(f"Experiment 49: the second build of the one machine. Seed {SEED}.\n")
rng = np.random.default_rng(SEED)

# B1
say("B1. Exact tools at 12 units.")
n = 12; worst = dict(tables=0, cone=0, meet=0, walk=0, ptables=0, pcone=0, pmeet=0, pwalk=0)
for trial in range(4):
    m = One(n, budget=8 * n * 128 * 128 * 40); mixed(m, n, 2 + trial % 2, rng); truth = list_run(n, m.G); m.run(force='tables'); note(m); half = len(m.G) // 2
    for u in range(n):
        ex = exact(truth, n, u)
        for way in ('tables', 'cone', 'meet', 'walk'): r = m.chance(u, force=way, split=half); worst[way] = max(worst[way], abs(r['chance'] - ex))
    for (u, v) in ((0, 5), (3, 4), (11, 2), (7, 8)):
        ex = joint_of(truth, n, u, v)
        for way in ('tables', 'cone', 'meet', 'walk'): r = m.pair(u, v, force=way, split=half); worst['p' + way] = max(worst['p' + way], float(np.abs(r['joint'] - ex).max()))
    say(f"  program {trial + 1}: {len(m.G)} steps, complex {m.cplx}")
bad = 0
for a in (0, 1):
    for b in (0, 1):
        for t in (0, 1):
            m = One(3)
            if a: m.flip(0)
            if b: m.flip(1)
            if t: m.flip(2)
            m.toffoli(0, 1, 2); out, _ = m.read(5); note(m); bad += int((out != [a, b, t ^ (a & b)]).any())
q10, met10, _, _ = qft_round(10, rng)
say("  largest miss against the list: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()) + f"; Toffoli wrong on {bad} of 8; Fourier there and back at 10 units: {q10} of 20 readings equal x")
verdict('B1', max(worst.values()) <= 1e-9 and bad == 0 and q10 == 20, f"largest miss {max(worst.values()):.1e}; Toffoli {8 - bad} of 8; Fourier {q10} of 20.")

# B3
say("\nB3. The Fourier transform there and back at 100 units.")
q100, met100, m100, t100 = qft_round(100, rng)
say(f"  {m100.way}, side {m100.T.side}, {len(m100.G):,} steps, meter {met100:.12f}, {q100} of 20 readings equal x, peak {m100.peak:,} of budget {m100.budget:,}, {t100:.0f} s")
verdict('B3', m100.way == 'tables' and abs(met100 - 1) <= 1e-9 and q100 == 20 and m100.peak <= m100.budget, f"meter {met100:.9f}, {q100} of 20, peak {m100.peak:,}.")

# B4
say("\nB4. The meet's guide at 22 units (box 16).")
n = 22; qs = [1, 4, 7, 10, 12, 15, 18, 20]; rows_all = []
for shape, E, K in (('line', edges_of(n, grid_nbr(1, n)), 14), ('line', edges_of(n, grid_nbr(1, n)), 16), ('2 x 11', edges_of(n, grid_nbr(2, 11)), 7)):
    rows = []; t0 = time.time()
    for trial in range(3):
        m = layered(n, K, E, rng, trial == 2, budget=45_056); truth = list_run(n, m.G); m.run(); note(m)
        for u in qs:
            ex = exact(truth, n, u); d = m.chance(u); mt = m.chance(u, force='meet'); rows.append((d['way'], d['trusted'], abs(d['chance'] - ex), d['off'], abs(mt['chance'] - ex), mt['off'], mt['kept'], m.meter))
    ways = {w: sum(1 for r in rows if r[0] == w) for w in ('tables', 'cone', 'meet', 'walk')}; tr = [r for r in rows if r[5] <= 0.1]
    say(f"  {shape}, {K} layers: tables' meters {' '.join(f'{x:.3f}' for x in sorted(set(round(r[7], 3) for r in rows)))}; forced meet: inside its guide {sum(1 for r in rows if r[4] <= r[5] + 1e-9)} of 24, trusted {len(tr)} (largest miss {max([r[4] for r in tr], default=0):.4f}), largest miss of all {max(r[4] for r in rows):.4f}, question's kept {min(r[6] for r in rows):.3f} to {max(r[6] for r in rows):.3f}; the door chose {ways}, its answers outside their guide {sum(1 for r in rows if r[2] > r[3] + 1e-9)}; {time.time() - t0:.0f} s")
    rows_all += rows
tr = [r for r in rows_all if r[5] <= 0.1]; inside = sum(1 for r in rows_all if r[4] <= r[5] + 1e-9); worst_tr = max([r[4] for r in tr], default=0)
verdict('B4', inside == len(rows_all) and len(tr) >= 36 and worst_tr <= 0.1, f"inside the guide {inside} of {len(rows_all)}; trusted {len(tr)}; largest trusted miss {worst_tr:.4f}.")

# B5
say("\nB5. The meet's reach at 100 units.")
n = 100; qs = (7, 23, 41, 58, 77, 92); ok5 = True; meters5 = []
for shape, E, K, phases in (('line', edges_of(n, grid_nbr(1, n)), 28, False), ('2 x 50', edges_of(n, grid_nbr(2, 50)), 8, False), ('line with phases', edges_of(n, grid_nbr(1, n)), 20, True)):
    m = One(n); marks = []
    for k in range(K):
        for u in range(n):
            m.turn(u, rng.uniform(-np.pi, np.pi))
            if phases: m.phase(u, rng.uniform(-np.pi, np.pi))
        for a, b in E: m.link(a, b)
        marks.append(len(m.G))
    t0 = time.time(); m.run(); note(m); rs = [m.chance(u) for u in qs]; lay = lambda step: sum(1 for x in marks if x <= step)
    mt = [x for x in rs if x['way'] == 'meet']; split_layers = lay(mt[0]['split'][0]) if mt else K // 2; other = marks[max(0, split_layers - 3) - 1] if split_layers >= 4 else 0
    r2 = [m.chance(u, force='meet', split=other) for u in qs]; gap = max(abs(a['chance'] - b['chance']) for a, b in zip(rs, r2)); trusted = sum(x['trusted'] for x in rs); meters5.append(m.meter)
    say(f"  {shape}, {K} layers: tables' meter {m.meter:.4f}; answers by {', '.join(sorted(set(x['way'] for x in rs)))}; trusted {trusted} of 6; off {' '.join(f'{x[chr(111)+chr(102)+chr(102)]:.3f}' for x in rs)}; split {split_layers} + {K - split_layers} layers" + (f"; question's kept {min(x['kept'] for x in mt):.4f} at least, its box {mt[0]['boxq']}" if mt else "") + f"; the split at {max(0, split_layers - 3)} layers agrees within {gap:.4f}; peak {m.peak:,}; {time.time() - t0:.0f} s")
    say("     chances      " + " ".join(f"{x['chance']:.4f}" for x in rs) + "\n     other split  " + " ".join(f"{x['chance']:.4f}" for x in r2))
    ok5 = ok5 and m.meter < 0.99 and trusted == 6 and gap <= 0.01
verdict('B5', ok5, f"tables' meters {' '.join(f'{x:.3f}' for x in meters5)}; see the lines above.")

# B6
say("\nB6. Pair questions at 100 units.")
pairs = ((7, 8), (23, 41), (58, 60), (3, 96), (77, 78), (41, 92))
m = layered(n, 4, edges_of(n, grid_nbr(1, n)), rng); m.run(); note(m); gap6 = 0
for u, v in pairs: a = m.pair(u, v, force='tables'); b = m.pair(u, v, force='cone'); gap6 = max(gap6, float(np.abs(a['joint'] - b['joint']).max()))
say(f"  (a) line, 4 layers: meter {m.meter:.6f}; tables' joints against the cone's exact ones: largest gap {gap6:.2e}; ties by the cone {' '.join(f'{m.pair(u, v, force=chr(99)+chr(111)+chr(110)+chr(101))[chr(116)+chr(105)+chr(101)]:+.4f}' for u, v in pairs)}")
res6 = {}
for K in (3, 5):
    m = layered(n, K, None, rng); m.run(); note(m); t0 = time.time(); pr = [m.pair(u, v) for u, v in pairs]; res6[K] = pr
    say(f"  random pairs, {K} layers: trusted {sum(r['trusted'] for r in pr)} of 6 ({', '.join(r['way'] for r in pr)}); off {' '.join(f'{r[chr(111)+chr(102)+chr(102)]:.3f}' for r in pr)}; ties {' '.join(f'{r[chr(116)+chr(105)+chr(101)]:+.4f}' for r in pr)}; units in the cones {' '.join(str(r['units']) for r in pr)}; {time.time() - t0:.0f} s")
b6 = gap6 <= 1e-6 and all(r['way'] == 'cone' and r['off'] == 0 for r in res6[3]) and sum(r['trusted'] for r in res6[5]) >= 4
verdict('B6', b6, f"(a) gap {gap6:.1e}; (b) cone exact on {sum(1 for r in res6[3] if r['way'] == 'cone' and r['off'] == 0)} of 6; (c) trusted {sum(r['trusted'] for r in res6[5])} of 6 at 5 layers.")

# B7
say("\nB7. The heavy case against the first build.")
tot1 = tot2 = 0; each = True
for K in (6, 7):
    m2 = layered(n, K, None, rng); m1 = one_lib.One(n); m1.G = list(m2.G)
    t0 = time.time(); m1.run(); r1 = [m1.chance(u) for u in qs]; t1 = time.time() - t0
    t0 = time.time(); m2.run(); note(m2); r2 = [m2.chance(u) for u in qs]; t2 = time.time() - t0
    c1, c2 = sum(r['trusted'] for r in r1), sum(r['trusted'] for r in r2); tot1 += c1; tot2 += c2; each = each and c2 >= c1
    say(f"  {K} layers: first build trusted {c1} of 6 ({', '.join(r['way'] for r in r1)}; off {' '.join(f'{r[chr(111)+chr(102)+chr(102)]:.3f}' for r in r1)}; {t1:.0f} s); second build trusted {c2} of 6 ({', '.join(r['way'] for r in r2)}; off {' '.join(f'{r[chr(111)+chr(102)+chr(102)]:.3f}' for r in r2)}; {t2:.0f} s)")
    say("     chances first  " + " ".join(f"{r['chance']:.4f}" for r in r1) + "\n     chances second " + " ".join(f"{r['chance']:.4f}" for r in r2))
verdict('B7', each and tot2 > tot1, f"trusted in total: second build {tot2}, first build {tot1}.")

# B8
say("\nB8. The walk's guides at 22 units, random pairs, 6 layers.")
n = 22; qs8 = [1, 4, 7, 10, 12, 15, 18, 20]; rows = []; t0 = time.time()
for trial in range(3):
    m = layered(n, 6, None, rng, trial == 2); truth = list_run(n, m.G); m.run(); note(m)
    for u in qs8:
        ex = exact(truth, n, u); w = m.chance(u, force='walk'); d = m.chance(u); rows.append((abs(w['chance'] - ex), w['off'], w['kept'], w['trusted'], w['change'], w['strings'], d['way'], d['trusted']))
tr = [r for r in rows if r[3]]; inside = sum(1 for r in rows if r[0] <= r[1] + 1e-9); worst_tr = max([r[0] for r in tr], default=0)
say(f"  inside the guide {inside} of {len(rows)}; largest miss {max(r[0] for r in rows):.4f}; trusted {len(tr)} (largest miss {worst_tr:.4f}); kept {min(r[2] for r in rows):.4f} to {max(r[2] for r in rows):.4f}; the second gauge (change with a quarter of the strings) up to {max(r[4] for r in rows):.4f}; strings up to {max(r[5] for r in rows):,}; the door chose {dict((w, sum(1 for r in rows if r[6] == w)) for w in ('tables', 'cone', 'meet', 'walk'))}, trusted {sum(1 for r in rows if r[7])}; {time.time() - t0:.0f} s")
verdict('B8', inside == len(rows) and len(tr) >= 12 and worst_tr <= 0.1, f"inside {inside} of {len(rows)}; trusted {len(tr)}; largest trusted miss {worst_tr:.4f}.")

# B2
over = [(p, b) for p, b in PEAKS if p > b]
verdict('B2', not over, f"{len(PEAKS)} runs; over budget {len(over)}; the largest share of a budget used {max(p / b for p, b in PEAKS):.3f}.")

say(f"\nSummary: {sum(HOLD.values())} of {len(HOLD)} readings hold: " + ", ".join(f"{k} {'HOLD' if v else 'FAIL'}" for k, v in sorted(HOLD.items())) + f". {time.time() - T0:.0f} s. Nothing ran on a real quantum computer.")
