"""A network that gives each arrangement its number (experiment 36).

The person (2026-12-15): "what if we hold the neurons states, and instead of storing each probability or
combination number, we just hold the 100 qubits states, and give a neural network on top of it, that can consider
all the combinations and run the algorithm, just an attempt to avoid storing all the numbers and blowing up the
memory."

That is a known method: a 'neural quantum state' (Carleo and Troyer 2017; steps applied to the network: Jonsson,
Bauer and Carleo 2018). The network and its parts are in net_lib.py. Nothing here is new to science, and nothing
ran on a quantum computer.

PRACTICE. The fitter and the sampling trainer were written and their settings chosen on other states than the
readings': lines of turns and links drawn with other seeds (900 + neurons), and chains of 12, 20 and 40 magnets.
`python net_run.py practice` runs exactly this script on them (out/net_practice.out). Settings fixed there:
4 random starts a fit; the magnets: 1,000 walkers, one hidden neuron a magnet, 20 training steps a magnet, step
0.05, damping 0.001, and 20 sweeps for the walkers to settle before the energy is measured (on a rough untrained
network the walkers had not settled and one sampled energy stood 5 of its errors off). The re-fit after every
step of N3 goes on until a round of 100 moves gains under 1e-7 (30 rounds at most): a shorter one (400 moves)
was tried first and got stuck on single steps (12 practice units ended at 0.0008 of the right state, having lost
a third of it in one step of the third layer where the longer re-fit lost under a hundredth). With the longer
re-fit 12 units take over an hour, so N3 stops at 10 units. The exact builds of N1 follow from a formula and were
checked against the list at 12 units while the parts were written.

Readings, fixed before the run (on the states of experiments 24 and 26: seeds 240 + neurons):
  N1  what it holds exactly. The links-only state of experiment 26 (12 units, 20 links): one hidden neuron a link,
      share 1. The same after one small turn of unit 0, which the arrows of experiment 26 held only with 1,585
      arrows on groups of 5: ONE more hidden neuron, share 1. The same build at 100 units (a ring and 60 chords,
      one turn): its number for each of 2,000 random arrangements equals the direct count, with under 1,500
      numbers that are not zero, where the list would be 2^100 and tables on a line would need size 2^(the number
      of independent links across the middle).
  N2  what it loses. On the lines of turns and links (as many layers as neurons, 4 to 12 neurons), fitted to the
      list: (a) with one hidden neuron a unit it holds more than neuron and link arrows at every size from 6 up;
      (b) more hidden neurons hold more; (c) at 12 units even four hidden neurons a unit (1,272 numbers; the
      list: 4,096) lose more than a twentieth of the state; (d) on these lines the small tables hold more with
      fewer numbers: tables of 8 at 12 units (under 1,000 numbers) hold more than the network of 1,272.
  N3  the algorithm run ON the network (two hidden neurons a unit): the first layer is built exactly, then after
      every step (two turns and a link) the network is re-fitted to its own state with that step applied, seeing
      the whole list (the best case: from samples it can only be worse). (a) the share of the right state it holds
      at the end is lower than after the first layer and no higher than half-way, at 6, 8 and 10 units; (b) at
      8 and 10 units it ends holding less than the same network fitted to the final state directly (N2); (c) at
      8 and 10 units it ends holding under half of the right state.
  N4  100 units, no list anywhere. The lowest-energy state of the chain of 100 magnets of experiment 12, trained
      from 1,000 sampled arrangements at a time: (a) at 12 magnets the sampled energy agrees with the same
      network's energy taken from every arrangement (within 4 of its statistical errors); (b) at 100 magnets the
      network (10,200 numbers) comes within 0.5% of the exact lowest energy; (c) the tables of experiment 12 with
      about as many numbers (size 16 with the rule built in) are closer.
Run:  python net_run.py > out/net_run.out          (about half an hour on 4 cores)
"""
import sys, time, numpy as np, torch, multiprocessing as mp
from net_lib import Net, share, fit, climb, tables, Magnets
from seal_lib import open_state, _do
from arrow_run import best_arrows, line_steps
import group_run
from ground_lib import Chain, exact_xx

def line_state(n, seed): return open_state(line_steps(n, n, np.random.default_rng(seed)), n).real
def job_arrows(n, seed):
    psi = line_state(n, seed); rng = np.random.default_rng(3600 + n); s1, w1, _ = group_run.fit(psi, n, 1, rng, shakes=10)
    s1 = max(s1, best_arrows(psi, n, rng=rng)); s2, _, m2 = group_run.fit(psi, n, 2, rng, prev=w1, shakes=4); return s1, s2, len(m2)
def job_fit(n, seed, alpha):
    torch.set_num_threads(1); sh, net = fit(line_state(n, seed), n, alpha * n, np.random.default_rng(3600 + 10 * n + alpha), starts=4); return sh, net.numbers()
def job_run(n, seed, shake=0):
    """The line's steps applied to the network itself. Returns (share after the exact first layer, share of the
    right state after every layer, the share each re-fit kept of its own target). `shake` (added after the run,
    for net_after.py; 0 is the run's own) draws the idle hidden neurons' small starting weights anew."""
    torch.set_num_threads(1); rng = np.random.default_rng(3700 + n + 1000 * shake); steps = line_steps(n, n, np.random.default_rng(seed)); M = 2 * n
    bricks = [steps[i:i + 3] for i in range(0, len(steps), 3)]; per = [len(range(l % 2, n - 1, 2)) for l in range(n)]
    net = Net(n); true = np.zeros(1 << n, complex); true[0] = 1
    for b in bricks[:per[0]]:
        for st in b: _do(true, n, st)
        net.a[b[0][1]] += np.log(np.tan(b[0][2] / 2)); net.a[b[1][1]] += np.log(np.tan(b[1][2] / 2)); net.link(b[2][1], b[2][2])
    first = share(net, true)
    while net.hidden < M: net.add(-2.0, 0.05 * (rng.normal(size=n) + 1j * rng.normal(size=n)))      # idle hidden neurons, nearly 'no effect'
    _, net = climb(true, net); shares = [share(net, true)]; kept = []; k = per[0]
    for l in range(1, n):
        for b in bricks[k:k + per[l]]:
            cur = net.state()
            for st in b: _do(true, n, st); _do(cur, n, st)
            s, net = climb(cur, net); kept.append(s)
        k += per[l]; shares.append(share(net, true))
    return first, shares, kept
def job_magnets(n):
    rng = np.random.default_rng(3800 + n); m = Magnets(n, n, 1000, rng); trace = []; t0 = time.time()
    for it in range(20 * n):
        e, se = m.step(0.05, 0.001)
        if it % (4 * n) == 0: trace.append((it, e, se))
    one = m.measure(1); e, se = m.measure(20); return trace, one, (e, se), m.numbers(), (m.exact() if n <= 14 else None), time.time() - t0
def call(a): return a[0](*a[1:])

def rank2(rows):
    """How many independent rows a 0/1 table has (arithmetic modulo 2); rows are given as whole numbers."""
    rows = list(rows); r = 0
    while rows:
        p = rows.pop()
        if p: r += 1; low = p & -p; rows = [x ^ p if x & low else x for x in rows]
    return r
def ring(n, chords, hop): return [(q, (q + 1) % n) for q in range(n)] + [(q, (q + hop) % n) for q in range(chords)]
def built(n, links, t):
    """The links-only state after one turn t of unit 0, as a network: a hidden neuron a link, and one for the turn."""
    net = Net(n)
    for a, b in links: net.link(a, b)
    nb = sorted({b if a == 0 else a for a, b in links if 0 in (a, b)}); net.tie([0] + nb, np.log(np.tan(t / 2)) + 1j * np.pi); return net, nb

def main(practice=False):
    t00 = time.time(); base = 900 if practice else 240; sizes = (4, 6, 8, 10, 12); runs = (6, 8, 10); chain = (12, 20, 40) if practice else (12, 100)
    print("A NETWORK THAT GIVES EACH ARRANGEMENT ITS NUMBER (experiment 36)" + ("   -- PRACTICE: other states than the readings' --" if practice else "") + "\n")
    jobs = [(job_magnets, n) for n in chain[::-1]] + [(job_run, n, base + n) for n in runs[::-1]] + [(job_fit, n, base + n, al) for n in sizes[::-1] for al in (4, 2, 1)] + [(job_arrows, n, base + n) for n in sizes[::-1]]
    with mp.get_context('spawn').Pool(4) as pool: res = dict(zip([(j[0].__name__[4:], j[1]) + j[3:] for j in jobs], pool.map(call, jobs, chunksize=1)))

    n = 12; links = ring(n, 8, 5); t = 0.6
    G = open_state([('h', q) for q in range(n)] + [('cz', a, b) for a, b in links], n); T = open_state([('h', q) for q in range(n)] + [('cz', a, b) for a, b in links] + [('ry', 0, t)], n)
    net, nb = built(n, links, t); plain = Net(n)
    for a, b in links: plain.link(a, b)
    s0, s1 = share(plain, G), share(net, T)
    print("N1  what the network holds exactly")
    print(f"    12 units, 20 links (the links-only state of experiment 26): {plain.hidden} hidden neurons, {plain.numbers(used=True)} numbers not zero, share {s0:.10f}")
    print(f"    the same after one small turn of unit 0 (links to {nb}): {net.hidden} hidden neurons, {net.numbers(used=True)} numbers not zero, share {s1:.10f}")
    print(f"       (the network without the last hidden neuron holds {share(plain, T):.4f}; experiment 26's arrows needed 1,585, on groups of 5)")
    n = 100; links = ring(n, 60, 37); big, nb = built(n, links, t); rng = np.random.default_rng(36); X = (rng.random((2000, n)) < 0.5).astype(float)
    got = np.exp(big.log(X) - big.log(np.zeros((1, n)))[0]); act = sum(X[:, a] * X[:, b] for a, b in links); par = (X[:, [0] + nb].sum(1)) % 2
    c, s = np.cos(t / 2), np.sin(t / 2); want = (-1.0) ** act * (c - s * (-1.0) ** par) / (c - s); worst = float(np.abs(got - want).max())
    half = [sum(1 << (b - 50) for a, b in [(min(l), max(l)) for l in links] if a == q and b >= 50) for q in range(50)]; cut = rank2(half)
    print(f"    100 units, {len(links)} links and one turn: {big.hidden} hidden neurons, {big.numbers(used=True):,} numbers not zero (all weights written out: {big.numbers():,})")
    print(f"       its number for 2,000 random arrangements against the direct count: largest difference {worst:.1e}")
    print(f"       the list would be 2^100 = {2 ** 100:.2e} numbers; tables on a line would need size 2^{cut} at the middle ({cut} independent links cross it)")
    ok1 = abs(s0 - 1) < 1e-9 and abs(s1 - 1) < 1e-9 and worst < 1e-9 and big.numbers(used=True) < 1500; print(f"    N1 {'holds' if ok1 else 'FAILS'}\n")

    print("N2  what it loses: lines of turns and links, as many layers as neurons; the SHARE of the state held (numbers stored)")
    print(f"    {'neurons':>7} {'list':>6} | {'neuron arrows':>13} {'+ link arrows':>15} | {'network x1':>14} {'x2':>14} {'x4':>14} | {'tables of 4':>14} {'of 8':>14} {'of 16':>14}")
    a_ok = b_ok = True; F = {}
    for n in sizes:
        psi = line_state(n, base + n); s1, s2, m2 = res[('arrows', n)]; f = [res[('fit', n, al)] for al in (1, 2, 4)]; tb = [tables(psi, n, chi) for chi in (4, 8, 16)]; F[n] = f; F[('t', n)] = tb
        cell = lambda x: f"{x[0]:.4f} ({x[1]:,})".rjust(14)
        print(f"    {n:>7} {1 << n:>6,} | {s1:>13.4f} {f'{s2:.4f} ({m2})':>15} | {cell(f[0])} {cell(f[1])} {cell(f[2])} | {cell(tb[0])} {cell(tb[1])} {cell(tb[2])}")
        if n >= 6: a_ok = a_ok and f[0][0] > s2
        b_ok = b_ok and f[1][0] >= f[0][0] - 0.02 and f[2][0] >= f[1][0] - 0.02
    c_ok = F[12][2][0] < 0.95; d_ok = F[('t', 12)][1][0] > F[12][2][0] and F[('t', 12)][1][1] < 1000
    print(f"    (a) {'holds' if a_ok else 'FAILS'}   (b) {'holds' if b_ok else 'FAILS'}   (c) {'holds' if c_ok else 'FAILS'}   (d) {'holds' if d_ok else 'FAILS'}")
    ok2 = a_ok and b_ok and c_ok and d_ok; print(f"    N2 {'holds' if ok2 else 'FAILS'}\n")

    print("N3  the algorithm run ON the network (two hidden neurons a unit; re-fitted after every step, seeing the whole list)")
    print(f"    {'neurons':>7} {'steps':>6} | share of the right state after layer 1, layer 2, half the layers, three quarters, all | {'fitted directly':>15} | {'a re-fit keeps':>14} {'all re-fits multiplied':>23}")
    a3 = b3 = True; end = {}
    for n in runs:
        first, sh, kept = res[('run', n)]; q = [sh[0], sh[1], sh[n // 2 - 1], sh[3 * n // 4 - 1], sh[-1]]; direct = F[n][1][0]; end[n] = sh[-1]
        print(f"    {n:>7} {len(kept):>6} | {'  '.join(f'{x:.4f}' for x in q):^84} | {direct:>15.4f} | {np.mean(kept):>14.4f} {np.prod(kept):>23.4f}")
        a3 = a3 and sh[-1] < sh[0] - 0.01 and sh[-1] <= sh[n // 2 - 1] + 0.02
        if n >= 8: b3 = b3 and sh[-1] < direct
    c3 = end[8] < 0.5 and end[10] < 0.5
    print(f"    (the first layer built exactly holds {min(res[('run', n)][0] for n in runs):.10f} of it at every size)")
    print(f"    (a) {'holds' if a3 else 'FAILS'}   (b) {'holds' if b3 else 'FAILS'}   (c) {'holds' if c3 else 'FAILS'}")
    ok3 = a3 and b3 and c3; print(f"    N3 {'holds' if ok3 else 'FAILS'}\n")

    print("N4  no list anywhere: the lowest-energy state of a chain of magnets, trained from 1,000 sampled arrangements at a time")
    a4 = b4 = c4 = True
    for n in chain:
        trace, one, (e, se), num, same, sec = res[('magnets', n)]; ex = exact_xx(n); rel = (e - ex) / abs(ex)
        print(f"    {n} magnets: the list would be {2.0 ** n:.3g} numbers; the network stores {num:,}; exact lowest energy {ex:.6f}")
        print("       training (step: energy): " + "   ".join(f"{it}: {x:.4f}" for it, x, _ in trace))
        print(f"       from 1,000 samples {one[0]:.5f} +- {one[1]:.5f}; from 20,000 samples {e:.6f} +- {se:.6f}; off the exact value by {e - ex:+.6f} ({100 * rel:+.4f}%)   [{sec:.0f} s]")
        if same is not None: print(f"       check: the same network's energy from every arrangement {same:.6f} (the samples are off it by {abs(e - same) / se:.1f} of their errors)"); a4 = a4 and abs(e - same) < 4 * se
        if n == chain[-1]:
            b4 = abs(rel) < 0.005; c = Chain(n, 0., True); near = None
            for chi, sw in ((8, 3), (16, 2), (32, 2)):
                for _ in range(sw): c.sweep(chi)
                te = c.energy() - ex; print(f"       tables of {chi:>2} with the rule built in (experiment 12): {c.numbers():>6,} numbers, off by {te:+.2e} ({100 * te / abs(ex):+.5f}%)")
                if chi == 16: near = abs(te)
            c4 = near < abs(e - ex)
    print(f"    (a) {'holds' if a4 else 'FAILS'}   (b) {'holds' if b4 else 'FAILS'}   (c) {'holds' if c4 else 'FAILS'}")
    ok4 = a4 and b4 and c4; print(f"    N4 {'holds' if ok4 else 'FAILS'}\n")
    print("Reading: " + ", ".join(f"N{i + 1} {'holds' if ok else 'FAILS'}" for i, ok in enumerate((ok1, ok2, ok3, ok4))) + f".   [{time.time() - t00:.0f} s]")
    print("The memory does not blow up: the network is small at any size. What it holds is another matter: a few hidden neurons hold")
    print("simple states and some heavily linked ones exactly; a state made by many turns and links drains out of it step by step.")

if __name__ == '__main__': main(practice=len(sys.argv) > 1 and sys.argv[1] == 'practice')
