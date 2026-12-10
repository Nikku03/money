"""Experiment 12: the lowest-energy state of a chain of magnets, three ways.
(1) the general machine (qc_lib: small steps of 'cooling' until it settles), (2) the purpose-built sweep
solver, (3) the same with the conservation rule built in.
Measures fixed before running: energy error against the exact answer (20 magnets: the full list of 1,048,576
numbers; 100 magnets: the exact formula for the XX chain, and for the Heisenberg chain the rule solver at
tables of 128 as reference), numbers stored, seconds."""
from ground_lib import *; from qc_lib import QC; import scipy.linalg as sla, time, sys
def general(n, delta, chi, plan):
    q = QC(n, chi); h = bond_h(delta)
    for k in range(1, n, 2): q.g1(np.array([[0, 1], [1, 0.]]), k)
    for dt, steps in plan:
        ge, go = sla.expm(-dt / 2 * h), sla.expm(-dt * h)
        for _ in range(steps):
            for k in range(0, n - 1, 2): q.g2(ge, k)
            for k in range(1, n - 1, 2): q.g2(go, k)
            for k in range(0, n - 1, 2): q.g2(ge, k)
    e = 0.0
    for k in range(n - 1): q.center(k); th = np.einsum('asb,btc->astc', q.A[k], q.A[k + 1]).reshape(q.A[k].shape[0], 4, -1); e += np.einsum('aic,ij,ajc->', th.conj(), h, th).real
    return e, q.numbers()
PLAN = [(.2, 200), (.1, 200), (.05, 200), (.02, 100)]
for n in (20, 100):
    for delta, name in ((0., "XX chain"), (1., "Heisenberg chain")):
        t = time.time(); res = {}
        for rule in (False, True):
            c = Chain(n, delta, rule)
            for chi, sw in ((8, 3), (16, 2), (32, 2), (64, 2)) + (((128, 2),) if (rule and n == 100) else ()):
                t0 = time.time()
                for _ in range(sw): c.sweep(chi)
                res[(rule, chi)] = (c.energy(), c.numbers(), time.time() - t0, c.cut, c.biggest_problem)
        if n == 20: ex = exact_full(n, delta); src = "the full list"
        elif delta == 0: ex = exact_xx(n); src = "the exact formula"
        else: ex = res[(True, 128)][0]; src = "the rule solver at tables of 128 (reference, not exact)"
        print(f"\n{n} magnets, {name}: lowest energy {ex:.10f} from {src}" + (f"; formula {exact_xx(n):.10f}" if (n == 20 and delta == 0) else ""))
        print("   method                      tables<=  energy error   numbers stored   seconds   largest small problem")
        for chi in (8, 16, 32, 64):
            for rule in (False, True):
                e, num, sec, cut, big = res[(rule, chi)]
                print(f"   sweeps, {'rule built in' if rule else 'no rule      '}        {chi:4d}     {e - ex:+.2e}     {num:9d}     {sec:6.1f}     {big}")
        if (True, 128) in res: e, num, sec, cut, big = res[(True, 128)]; print(f"   sweeps, rule built in         128     {e - ex:+.2e}     {num:9d}     {sec:6.1f}     {big}   (largest share cut in its last sweep {cut:.1e})")
        sys.stdout.flush()
        for chi in ((8, 16) if n == 20 else (16,)):
            t0 = time.time(); e, num = general(n, delta, chi, PLAN); print(f"   general machine, cooling     {chi:4d}     {e - ex:+.2e}     {num:9d}     {time.time() - t0:6.1f}", flush=True)
