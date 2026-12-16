"""A universal calculator? (experiment 38)

The person (2026-12-15), after experiment 37 (networks found ready-made, each the answer to one kind of question):
"what if we make a universal calculator out of existingg one. like notice alll the links and sort by using the
algorithm?"

Two parts.
 A  The existing one that comes closest. The makers of the found networks went this way themselves: a network that
    is TOLD THE PROBLEM along with the arrangement ('foundation neural-network quantum states', Rende, Viteritti,
    Becca, Scardicchio, Laio and Carleo, Nature Communications 16, 7213 (2025)). The one read here
    (`ising_disorder_fnqs`, uni_lib.py): a ring of 32 magnets, every magnet with its own field g_i between 0 and
    1, links of strength 1/e; it is shown the 32 fields. How far does 'told the problem' reach: new problems of the
    kind it was taught, problems of another kind that it is told, and a change it is not told (the links)?
 B  The person's idea in miniature (uni_mini.py): a network that is TOLD THE ALGORITHM (every turn and every
    link, layer by layer), trained once on many algorithms and then asked about algorithms it never saw.
Nothing here is new to science, and nothing ran on a quantum computer. Known beforehand: a calculator that gave
the number of any arrangement for ANY algorithm, quickly and from a small store, would make quantum computers
unnecessary, and that is believed impossible (finding such numbers is among the hardest counting problems); so the
question is how far a calculator can go, not whether it can go all the way.

Known before the readings were fixed (practice, on other draws: seed 900; both practice outputs are kept).
 A: the re-writing stores exactly the published 326,124 numbers; on the card's own example problem and on one
    practice draw the energy read was within 0.012% of the exact one at every reading, from walkers started at
    random, settled after 4 sweeps. One practice pass with one or two problems of each kind
    (`uni_run.py found FOLDER practice`, out/uni_found_practice.out; its U3 and U4 are an earlier numbering):
    the taught kind +0.0014% and +0.0020%; the same field everywhere (0.25) -0.0013%; a draw in rising order
    -0.0007%; a draw between 0 and 2 +0.16%; a draw between 1 and 2 +0.10%; the links at 0.5 and at 0.25, which
    it is not told, +1.8% and +2.5%. My first guess, that any other kind would be further off, was wrong for
    the patterns that stay in the taught range; the readings below were written after seeing that.
 B: an ordinary network told the algorithm (a transformer, and a plain network of 842,241 numbers) learned nothing
    in 1,500 practice steps, not even one layer (share 0.003): the signs defeat it. A design with small tables
    inside (the Reader) learned one layer, then two, then three in turn. Tables of 16 learn four times slower
    and were left out. The whole of part B was then run once on the practice seed (`uni_run.py mini practice`,
    out/uni_practice.out; its U5-U9 are U6-U10 here): unseen algorithms of 1, 2, 3 and 4 layers stood at 0.9999,
    0.9975, 0.9160 and 0.0583; on rings of 12 and 16 units 0.9999, 0.9966, 0.9038, 0.0104 and 0.9998, 0.9941,
    0.8332, 0.0098; with 30 and 300 examples a length the 2-layer share was 0.026 and 0.982; the plain network,
    given 6,000 steps, had begun on one layer (0.259) and nothing else (my first guess, under 0.1, was wrong).
    Tables of 8 cut to fit each algorithm alone, with its full list in hand, hold all of these at 0.995 or more:
    the lists are not hard to hold; the rule that WRITES the tables from the algorithm is what must be learned.

Settings, fixed before the run.
 A: seed 38. 512 walkers started at random; 12 sweeps to settle (24 outside the taught kind), then 6 rounds of one
    sweep and one energy reading (3,072 samples). An error bar is the spread of the walkers' own means.
    The problems: T1-T10 ten new draws of g between 0 and 1 (the taught kind);
    S  the same field on every magnet: 0.25, 0.5, 0.75;      O  the draws T1-T3 put in rising order round the ring;
    W  three draws between 0 and 2 (twice as wide);           H  three draws between 1 and 2 (larger than any taught);
    L  the draws T1-T3 with the links at 0.5, and at 0.25, instead of 1/e (the network is not told the links).
 B: seed 38. A ring of 8 units; algorithms of 1, 2, 3 and 4 layers (4 slots; an unused slot is 'do nothing'); the
    Reader with tables of 8 x 8 (one network of 3 hidden layers of 256 for every unit); 3,000 training algorithms
    of each length; 40,000 steps of 32 algorithms x 256 arrangements, least squares, rate 0.001 rising then
    falling. Judged on 100 unseen algorithms of each length by SHARE (the share of the true state its numbers
    hold; 1 is exact). The same trained Reader is then put, unchanged, on rings of 12 and 16 units (20 unseen
    algorithms of each length; the full lists of 4,096 and 65,536 numbers are the truth). Beside it: the same
    Reader trained on 300 and on 30 algorithms of each length; the plain network (6,000 steps, which takes it
    about one and a half times the Reader's computer time); and tables of 8 on a line cut to fit each algorithm
    on its own (experiment 23's way).

Readings, fixed before the run:
  U1  the tools are right: the free-fermion answer for a ring with its own link and field everywhere equals the
      full list at 8, 10 and 12 magnets (to 1e-8); the sampler's local energy on the exact state of 12 magnets
      with random links and fields equals the exact energy for every walker (to 1e-6); the batch simulator of
      part B equals the plainest loop (to 1e-12).
  U2  told a new problem of the kind it was taught, the found network is right: all ten within 0.1% of exact.
  U3  told a problem in a pattern it was never taught, with fields still in the taught range (S and O), it
      stays right: all six within 0.1%.
  U4  told fields larger than any it was taught (W and H), it is further off, and not lost: the mean miss of
      each is above the largest miss of U2, and all six are within 1%.
  U5  not told, it cannot know: with the links changed, the mean miss at 0.5 and at 0.25 is each above the
      largest miss of every problem it was told (T, S, O, W, H).
  U6  the small one learns to read short algorithms it never saw: mean share at least 0.95 at 1 layer and at 2.
  U7  and it has a wall: the mean share falls with every layer added (1 >= 2 >= 3 >= 4 layers), and at 4 layers,
      where the known exact rule of this kind needs tables of 16 (they double with every layer), it is under 0.5.
  U8  what it learned is a rule, not a size: on rings of 12 and of 16 units, never seen in training, the mean
      share at 1 layer and at 2 is at least 0.9.
  U9  the rule comes from many examples: on unseen 2-layer algorithms the mean share rises from 30 to 300 to
      3,000 training algorithms a length, and with 30 it is under 0.5.
  U10 an ordinary network told the same thing is far behind: below the Reader at every length, under 0.5 on
      unseen 1-layer algorithms and under 0.1 on unseen 2-layer ones.
Run:  <a Python with jax and safetensors> uni_run.py found FOLDER_WITH_THE_DOWNLOAD > out/uni_found.out   (about 25 minutes)
      python uni_run.py mini > out/uni_mini.out                                                         (about 45 minutes, 4 cores)
"""
import sys, time, numpy as np

# ---------------------------------------------------------------- part A: the found network that is told its problem
def found(folder, practice=False):
    from uni_lib import jax, jnp, load_weights, many_log, ring_tools, ring_any, ring_terms, lowest, table_log, count, LINK
    t00 = time.time(); seed = 900 if practice else 38; key = jax.random.PRNGKey(seed); rng = np.random.default_rng(seed); n = 32
    print("A CALCULATOR THAT IS TOLD THE PROBLEM (experiment 38, part A)" + ("   [practice]" if practice else "") + "\n")
    print("U1  the tools, on small cases where the full list can be stored")
    worst = 0.0; r1 = np.random.default_rng(seed + 1)
    for m in (8, 10, 12):
        for _ in range(3): J = r1.uniform(0.1, 1.0, m); f = r1.uniform(0, 1, m); e, v = lowest(m, ring_terms(J, f)); worst = max(worst, abs(e - ring_any(J, f)))
    print(f"    free fermions against the full list, 8, 10 and 12 magnets, random links and fields: largest difference {worst:.1e}")
    tab = table_log(v * np.sign(v[0]), 12); sw, en = ring_tools(lambda S, g: tab(S).real, 12); S = jnp.asarray(r1.choice([-1.0, 1.0], size=(64, 12))); key, k = jax.random.split(key); S, _ = sw(S, k, 0.0)
    d1 = float(np.abs(np.asarray(en(S, 0.0, jnp.asarray(J), jnp.asarray(f))) - e).max()); print(f"    the sampler on the exact state of 12 magnets with random links and fields: every walker's local energy within {d1:.1e} of the exact {e:.6f}")
    okA = worst < 1e-8 and d1 < 1e-6; print(f"    (U1's first two parts {'hold' if okA else 'FAIL'}; the third is in part B)\n")

    w = load_weights(folder + "/ising_disorder_fnqs"); sweep, energy = ring_tools(lambda S, g: many_log(w, S, g), n)
    print(f"The found network: a ring of {n} magnets, told the field on every magnet; it stores {count(w):,} numbers (the list: 2^32 = {2.0 ** 32:.2e})")
    def judge(g, links, settle):
        nonlocal key; t0 = time.time(); g = jnp.asarray(g, dtype=jnp.float64); J = jnp.full(n, float(links)); S = jnp.asarray(rng.choice([-1.0, 1.0], size=(512, n))); per = []
        for it in range(settle + 6):
            key, k = jax.random.split(key); S, _ = sweep(S, k, g)
            if it >= settle: per.append(np.asarray(energy(S, g, J, g)))
        per = np.array(per); m = per.mean(0); ex = ring_any(np.asarray(J), np.asarray(g)); return ex, m.mean(), m.std() / np.sqrt(len(m)), (m.mean() - ex) / abs(ex), per.mean(1), time.time() - t0
    def show(name, r): print(f"    {name:<26} | {r[0]:>10.5f} {r[1]:>10.5f} {r[2]:>8.5f} | {100 * r[3]:>+9.4f}% | " + " ".join(f"{x:.3f}" for x in r[4]) + f"   [{r[5]:.0f} s]", flush=True)
    head = f"    {'problem':<26} | {'exact':>10} {'network':>10} {'+-':>8} | {'off by':>10} | rounds"
    T = [rng.uniform(0, 1, n) for _ in range(10)]; kinds = {}
    print("\nU2  new problems of the kind it was taught (a field between 0 and 1 drawn for every magnet)\n" + head)
    kinds['T'] = [judge(g, LINK, 12) for g in (T[:2] if practice else T)]
    for i, r in enumerate(kinds['T']): show(f"T{i + 1}", r)
    big = max(abs(r[3]) for r in kinds['T']); ok2 = big < 0.001; print(f"    largest miss {100 * big:.4f}%   U2 {'holds' if ok2 else 'FAILS'}")
    print("\nU3, U4  problems of another kind, which it IS told\n" + head)
    groups = (('S', "the same field everywhere", [(f"all {x}", np.full(n, x)) for x in (0.25, 0.5, 0.75)]),
              ('O', "T1-T3 in rising order", [(f"T{i + 1} sorted", np.sort(T[i])) for i in range(3)]),
              ('W', "twice as wide (0 to 2)", [(f"wide {i + 1}", rng.uniform(0, 2, n)) for i in range(3)]),
              ('H', "larger than taught (1 to 2)", [(f"high {i + 1}", rng.uniform(1, 2, n)) for i in range(3)]))
    for tag, what, probs in groups:
        kinds[tag] = [judge(g, LINK, 24) for _, g in (probs[:1] if practice else probs)]
        for (name, _), r in zip(probs, kinds[tag]): show(f"{tag}  {name}", r)
    means = {t: float(np.mean([abs(r[3]) for r in kinds[t]])) for t in kinds}; far = {t: max(abs(r[3]) for r in kinds[t]) for t in kinds}; told_worst = max(far.values())
    ok3 = far['S'] < 0.001 and far['O'] < 0.001; ok4 = means['W'] > big and means['H'] > big and far['W'] < 0.01 and far['H'] < 0.01
    print("    mean miss (largest): " + ", ".join(f"{what} {100 * means[t]:.4f}% ({100 * far[t]:.4f}%)" for t, what, _ in groups) + f"; the taught kind's largest {100 * big:.4f}%")
    print(f"    U3 {'holds' if ok3 else 'FAILS'}   U4 {'holds' if ok4 else 'FAILS'}")
    print("\nU5  a change it is NOT told: the links' strength (taught at 1/e = 0.368)\n" + head)
    for tag, links in (('L5', 0.5), ('L25', 0.25)):
        kinds[tag] = [judge(T[i], links, 24) for i in range(1 if practice else 3)]
        for i, r in enumerate(kinds[tag]): show(f"T{i + 1}, links at {links}", r)
    m5, m25 = (float(np.mean([abs(r[3]) for r in kinds[t]])) for t in ('L5', 'L25')); ok5 = m5 > told_worst and m25 > told_worst
    print(f"    mean miss: links at 0.5 {100 * m5:.4f}%, links at 0.25 {100 * m25:.4f}%; the largest miss of any problem it was told {100 * told_worst:.4f}%   U5 {'holds' if ok5 else 'FAILS'}")
    print(f"\nReading (part A): U1 (first two parts) {'holds' if okA else 'FAILS'}, U2 {'holds' if ok2 else 'FAILS'}, U3 {'holds' if ok3 else 'FAILS'}, U4 {'holds' if ok4 else 'FAILS'}, U5 {'holds' if ok5 else 'FAILS'}.   [{time.time() - t00:.0f} s]")

# ---------------------------------------------------------------- part B: the small one that is told the algorithm
SLOTS = 4
def job_reader(per, seed, steps):
    import torch; from uni_mini import draw, simulate, Reader, train, shares, numbers
    torch.set_num_threads(1); torch.manual_seed(seed + per); rng = np.random.default_rng(seed + per); n = 8; t0 = time.time(); log = []
    parts = [draw(per, L, rng, SLOTS, n) for L in range(1, SLOTS + 1)]; th = np.concatenate([p[0] for p in parts]); lk = np.concatenate([p[1] for p in parts]); psi = simulate(th, lk)
    model = train(Reader(SLOTS), th, lk, psi, steps, seed, log=lambda *a: log.append(a)); res = {'numbers': numbers(model), 'log': log}
    res['seen'] = [float(shares(model, th[i * per:i * per + min(per, 100)], lk[i * per:i * per + min(per, 100)], psi[i * per:i * per + min(per, 100)]).mean()) for i in range(SLOTS)]
    for m, C in ((8, 100), (12, 20), (16, 20)):
        res[m] = []
        for L in range(1, SLOTS + 1): a, b = draw(C, L, np.random.default_rng(seed + 1000 * m + L), SLOTS, m); res[m].append(shares(model, a, b, simulate(a, b)))
    res['time'] = time.time() - t0; return res
def job_plain(per, seed, steps):
    import torch; from uni_mini import draw, simulate, Plain, train, shares, numbers
    torch.set_num_threads(1); torch.manual_seed(seed + 7); rng = np.random.default_rng(seed + per); n = 8; t0 = time.time(); log = []
    parts = [draw(per, L, rng, SLOTS, n) for L in range(1, SLOTS + 1)]; th = np.concatenate([p[0] for p in parts]); lk = np.concatenate([p[1] for p in parts]); psi = simulate(th, lk)
    model = train(Plain(SLOTS, n), th, lk, psi, steps, seed, log=lambda *a: log.append(a)); res = {'numbers': numbers(model), 'log': log, 8: []}
    res['seen'] = [float(shares(model, th[i * per:i * per + 100], lk[i * per:i * per + 100], psi[i * per:i * per + 100]).mean()) for i in range(SLOTS)]
    for L in range(1, SLOTS + 1): a, b = draw(100, L, np.random.default_rng(seed + 8000 + L), SLOTS, n); res[8].append(shares(model, a, b, simulate(a, b)))
    res['time'] = time.time() - t0; return res
def call(a): return a[0](*a[1:])

def mini(practice=False):
    import multiprocessing as mp; from uni_mini import draw, simulate, one_by_one; from net_lib import tables
    t00 = time.time(); seed = 900 if practice else 38; steps = 40000
    print("A CALCULATOR THAT IS TOLD THE ALGORITHM (experiment 38, part B)" + ("   [practice]" if practice else "") + "\n")
    a, b = draw(6, 3, np.random.default_rng(seed + 2), SLOTS, 8); d = max(np.abs(simulate(a, b)[c] - one_by_one(a[c], b[c])).max() for c in range(6)); ok1 = d < 1e-12
    print(f"U1  (third part) the batch simulator against the plainest loop, 6 algorithms of 3 layers on 8 units: largest difference {d:.1e}   {'holds' if ok1 else 'FAILS'}\n")
    with mp.get_context('spawn').Pool(4) as pool: big, mid, small, plain = pool.map(call, [(job_reader, 3000, seed, steps), (job_reader, 300, seed, steps), (job_reader, 30, seed, steps), (job_plain, 3000, seed, 6000)])
    ref = {}
    for m, C in ((8, 100), (12, 20), (16, 20)):
        ref[m] = []
        for L in range(1, SLOTS + 1): a, b = draw(C, L, np.random.default_rng(seed + 1000 * m + L), SLOTS, m); p = simulate(a, b); ref[m].append(float(np.mean([tables(p[c].astype(complex), m, 8)[0] for c in range(C)])))
    print(f"The Reader: a ring of 8 units (the list: 256 numbers); tables of 8 x 8; it stores {big['numbers']:,} numbers, the same for a ring of any size.")
    print(f"Trained once on 12,000 algorithms (3,000 of each length), {steps:,} steps, {big['time'] / 60:.0f} minutes on one core.")
    print("    training (step, loss): " + "  ".join(f"{s:,} {l:.3f}" for s, l, _ in big['log']))
    print("\nU6, U7  algorithms it never saw, by their number of layers (share of the true state; 1 = exact)")
    print(f"    {'layers':>6} | {'seen in training':>16} | {'NEVER SEEN: mean':>16} {'middle':>8} {'worst of 100':>13} {'above 0.99':>11} | {'tables of 8 cut to fit each one alone':>38}")
    for L in range(SLOTS): s = big[8][L]; print(f"    {L + 1:>6} | {big['seen'][L]:>16.4f} | {s.mean():>16.4f} {np.median(s):>8.4f} {s.min():>13.4f} {int((s > 0.99).sum()):>7} of {len(s)} | {ref[8][L]:>38.4f}")
    m8 = [float(s.mean()) for s in big[8]]; ok6 = m8[0] >= 0.95 and m8[1] >= 0.95; ok7 = m8[0] >= m8[1] >= m8[2] >= m8[3] and m8[3] < 0.5
    print(f"    U6 {'holds' if ok6 else 'FAILS'}   U7 {'holds' if ok7 else 'FAILS'}")
    print("\nU8  the same trained Reader, unchanged, on larger rings it never saw (20 unseen algorithms of each length)")
    print(f"    {'layers':>6} | {'8 units (256)':>16} | {'12 units (4,096)':>18} {'worst':>8} {'cut to fit':>11} | {'16 units (65,536)':>18} {'worst':>8} {'cut to fit':>11}")
    for L in range(SLOTS): print(f"    {L + 1:>6} | {m8[L]:>16.4f} | {big[12][L].mean():>18.4f} {big[12][L].min():>8.4f} {ref[12][L]:>11.4f} | {big[16][L].mean():>18.4f} {big[16][L].min():>8.4f} {ref[16][L]:>11.4f}")
    print("    ('cut to fit': tables of 8 on a line, cut to fit each algorithm on its own, with the full list in hand)")
    ok8 = all(big[m][L].mean() >= 0.9 for m in (12, 16) for L in (0, 1)); print(f"    U8 {'holds' if ok8 else 'FAILS'}")
    print("\nU9  how many examples it takes (the same Reader and steps; training algorithms of each length)")
    print(f"    {'examples':>8} | " + " | ".join(f"{L} layer{'s' if L > 1 else ' '}: seen  unseen" for L in range(1, SLOTS + 1)))
    for per, r in ((30, small), (300, mid), (3000, big)): print(f"    {per:>8} | " + " | ".join(f"{'':>8}{r['seen'][L]:>7.4f} {r[8][L].mean():>7.4f}" for L in range(SLOTS)))
    u = [float(r[8][1].mean()) for r in (small, mid, big)]; ok9 = u[0] < u[1] < u[2] and u[0] < 0.5; print(f"    U9 {'holds' if ok9 else 'FAILS'}")
    print(f"\nU10 an ordinary network told the same thing (no tables inside; {plain['numbers']:,} numbers, 6,000 steps, {plain['time'] / 60:.0f} minutes)")
    print("    training (step, loss): " + "  ".join(f"{s:,} {l:.3f}" for s, l, _ in plain['log']))
    print("    share by layers:  seen " + " ".join(f"{x:.4f}" for x in plain['seen']) + "   never seen " + " ".join(f"{s.mean():.4f}" for s in plain[8]))
    pm = [float(x.mean()) for x in plain[8]]; ok10 = all(pm[L] < m8[L] for L in range(SLOTS)) and pm[0] < 0.5 and pm[1] < 0.1; print(f"    U10 {'holds' if ok10 else 'FAILS'}")
    print("\nReading (part B): " + ", ".join(f"{k} {'holds' if ok else 'FAILS'}" for k, ok in (("U1 (third part)", ok1), ("U6", ok6), ("U7", ok7), ("U8", ok8), ("U9", ok9), ("U10", ok10))) + f".   [{time.time() - t00:.0f} s]")

if __name__ == '__main__':
    if sys.argv[1] == 'found': found(sys.argv[2], practice=len(sys.argv) > 3 and sys.argv[3] == 'practice')
    else: mini(practice=len(sys.argv) > 2 and sys.argv[2] == 'practice')
