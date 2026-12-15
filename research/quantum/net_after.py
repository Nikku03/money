"""Experiment 36, after the fact: why N3 and N4 failed. NOT declared; measured after the readings were taken, and
nothing here changes them (out/net_run.out stands).

  A  N3 again, step by step. First the reading's own 6-unit run with every re-fit shown: what the network held of
     its target before and after the re-fit, and its largest weight. Then the same runs with the idle hidden
     neurons' small starting weights drawn anew (5 draws at 6 and 8 units, 3 at 10): how far the end is luck.
  B  N4 again: the 100 magnets, same seed and settings, trained three times as long (6,000 steps).
Run:  python net_after.py > out/net_after.out          (about half an hour on 4 cores)
"""
import time, numpy as np, torch, multiprocessing as mp
from net_lib import Net, share, climb, Magnets
from seal_lib import _do
from arrow_run import line_steps
from ground_lib import exact_xx
from net_run import job_run, call

def detail(n, seed):
    """job_run's loop (shake 0) with every re-fit reported."""
    torch.set_num_threads(1); rng = np.random.default_rng(3700 + n); steps = line_steps(n, n, np.random.default_rng(seed)); M = 2 * n
    bricks = [steps[i:i + 3] for i in range(0, len(steps), 3)]; per = [len(range(l % 2, n - 1, 2)) for l in range(n)]
    net = Net(n); true = np.zeros(1 << n, complex); true[0] = 1; rows = []
    for b in bricks[:per[0]]:
        for st in b: _do(true, n, st)
        net.a[b[0][1]] += np.log(np.tan(b[0][2] / 2)); net.a[b[1][1]] += np.log(np.tan(b[1][2] / 2)); net.link(b[2][1], b[2][2])
    while net.hidden < M: net.add(-2.0, 0.05 * (rng.normal(size=n) + 1j * rng.normal(size=n)))
    _, net = climb(true, net); k = per[0]
    for l in range(1, n):
        for b in bricks[k:k + per[l]]:
            cur = net.state(); old = net
            for st in b: _do(true, n, st); _do(cur, n, st)
            s, net = climb(cur, net); rows.append((l + 1, b[0][1], b[1][1], share(old, cur), s, share(net, true), float(np.abs(np.concatenate([net.a, net.b, net.W.ravel()])).max())))
        k += per[l]
    return rows
def long_magnets(n, steps):
    rng = np.random.default_rng(3800 + n); m = Magnets(n, n, 1000, rng); trace = []; t0 = time.time()
    for it in range(steps):
        e, se = m.step(0.05, 0.001)
        if it % 400 == 0: trace.append((it, e))
    return trace, m.measure(20), time.time() - t0

def main():
    t00 = time.time(); draws = {6: 5, 8: 5, 10: 3}
    jobs = [(long_magnets, 100, 6000), (detail, 6, 246)] + [(job_run, n, 240 + n, k) for n in (10, 8, 6) for k in range(1, draws[n] + 1)]
    with mp.get_context('spawn').Pool(4) as pool: res = pool.map(call, jobs, chunksize=1)
    print("EXPERIMENT 36, AFTER THE FACT (not declared; the readings in out/net_run.out stand)\n")
    print("A  the algorithm run on the network, looked at step by step")
    print("   the reading's 6-unit run (it ended holding 0.0000 of the right state; the same network fitted directly holds 1.0000):")
    print(f"   {'layer':>5} {'turns on':>9} | {'held of its target before the re-fit':>37} {'after':>8} | {'of the right state':>18} {'largest weight':>15}")
    for l, q0, q1, before, after, right, big in res[1]: print(f"   {l:>5} {f'{q0} and {q1}':>9} | {before:>37.4f} {after:>8.4f} | {right:>18.4f} {big:>15.1f}")
    print("\n   the same runs with the idle hidden neurons started anew: share of the right state at the end")
    k = 2
    for n in (10, 8, 6):
        ends = [res[k + j][1][-1] for j in range(draws[n])]; k += draws[n]
        print(f"   {n:>3} units: " + "  ".join(f"{x:.4f}" for x in ends) + f"     (the reading's own run: {({6: 0.0000, 8: 0.7956, 10: 0.1403})[n]:.4f}; fitted directly: {({6: 1.0000, 8: 0.9881, 10: 0.8391})[n]:.4f})")
    trace, (e, se), sec = res[0]; ex = exact_xx(100)
    print("\nB  the 100 magnets trained three times as long (same seed and settings; the reading stopped at step 2,000, 7.74% off)")
    print("   training (step: energy, how far off): " + "   ".join(f"{it}: {x:.3f} ({100 * (x - ex) / abs(ex):+.2f}%)" for it, x in trace))
    print(f"   after 6,000 steps, from 20,000 samples: {e:.6f} +- {se:.6f}; exact {ex:.6f}; off by {e - ex:+.6f} ({100 * (e - ex) / abs(ex):+.4f}%)   [{sec:.0f} s]")
    print(f"\n[{time.time() - t00:.0f} s]")

if __name__ == '__main__': main()
