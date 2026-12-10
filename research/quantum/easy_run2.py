"""Experiment 8b: the same comparison on dense circuits (a full layer of CNOTs with random H and S on every
qubit, n layers), because 8a's circuits turned out only moderately tangled. One base circuit per size; the
hard gates are added to it. Measures as in 8a."""
from easy_lib import *; from easy_run_fns import run_plain, tangling; import time
def dense(n, depth, hard, seed):
    r = np.random.default_rng(seed); out = []
    for d in range(depth):
        for q in range(n):
            u = r.integers(3)
            if u == 0: out.append(('h', q))
            elif u == 1: out.append(('s', q))
            else: out += [('h', q), ('s', q)]
        for k in range(d % 2, n - 1, 2): out.append(('cx', k, k + 1) if r.random() < .5 else ('cx', k + 1, k))
    r2 = np.random.default_rng(seed + 1000 + hard)
    for p in sorted(r2.choice(len(out), hard, replace=False), reverse=True) if hard else []: out.insert(int(p), ('t', int(r2.integers(n))))
    return out
print("16 qubits, checked against the full list (65,536 numbers). Tangling across the middle: 8.0 is the most possible.")
print(" hard gates | tangling | plain, tables<=16 | plain, <=32 | plain, <=64 | with ledger: held  largest table  numbers  absorbed/grown")
n = 16
for hard in (0, 8, 16, 20, 24, 32):
    circ = dense(n, n, hard, 5); v = np.zeros((2,) * n, complex); v[(0,) * n] = 1
    for g in circ: v = gate_full(v, g)
    v = v.reshape(-1); f = lambda x: abs(np.vdot(x, v)) ** 2; ps = [run_plain(n, circ, c) for c in (16, 32, 64)]; e = run_easy(n, circ, 256)
    print(f" {hard:10d} | {tangling(v, n):7.2f}  | " + " | ".join(f"{f(p.full()):.3f} ({p.numbers():5d})" for p in ps) + f" | {f(e.full()):.6f}   {e.biggest():4d}   {e.numbers():6d}   {e.absorbed}/{e.grown}", flush=True)
for n in (60, 200):
    print(f"\n{n} qubits, {n} layers (no full list possible: each machine's own estimate of what it kept)")
    print(" hard gates | plain, tables<=64: kept  numbers  seconds | with ledger (tables<=64): kept  largest table  numbers  ledger marks  absorbed/grown  seconds")
    for hard in (0, n // 2, n, n + 6, n + 12):
        circ = dense(n, n, hard, 7); t = time.time(); e = run_easy(n, circ, 64); te = time.time() - t
        if n == 60 and hard in (0, n): t = time.time(); p = run_plain(n, circ, 64); ps = f"{p.kept:.2e}  {p.numbers():7d}  {time.time()-t:.0f}s"
        else: ps = "not run"
        print(f" {hard:10d} | {ps:>30s} | {e.kept:.6f}   {e.biggest():4d}   {e.numbers():7d}   {e.ledger_marks():7d}   {e.absorbed}/{e.grown}   {te:.0f}s", flush=True)
