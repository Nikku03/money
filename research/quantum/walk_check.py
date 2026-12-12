"""Checks of the walker machine (experiment 16) before any run is read.
1. The energy rule between arrangements (worked out when needed, never stored) is the molecule's: the full list
   built from it has the exact lowest energy (PySCF's).
2. The random moves are fair: averaged over many tries, a walker's children land on each arrangement in
   proportion to the rule's strength (so the walk is the energy rule on average).
3. Without the cancel step the walkers solve a different problem, the same rule with every sign made
   'agreeing'; its lowest energy is printed (it is what a walk without interference heads for)."""
import numpy as np, sys
from itertools import combinations
from walk_lib import Rule, Walkers
from keep_lib import symmetric, n2
from pyscf import fci
WATER = [('O', (0, 0, 0)), ('H', (0.7572, 0.5865, 0)), ('H', (-0.7572, 0.5865, 0))]
def h4(R=1.0): return [('H', (0, 0, i * R)) for i in range(4)]
def full_list(K, nel):
    ua = [sum(1 << k for k in c) for c in combinations(range(K), nel[0])]; ub = [sum(1 << k for k in c) for c in combinations(range(K), nel[1])]
    return np.array([x for x in ua for _ in ub], dtype=np.int64), np.array([y for _ in ua for y in ub], dtype=np.int64)
def matrix(rule, a, b):
    K = rule.K; key = a * (1 << K) + b; o = np.argsort(key); H = np.zeros((len(a), len(a))); H[np.arange(len(a)), np.arange(len(a))] = rule.diag(a, b)
    for x in range(len(a)):
        ma, mb, mv = rule.all_moves(int(a[x]), int(b[x])); pos = o[np.searchsorted(key[o], ma * (1 << K) + mb)]; H[pos, x] += mv
    return H
if __name__ == '__main__':
    ok = True
    for name, atom, basis, grp in (('H4 chain', h4(), 'sto-3g', 'D2h'), ('water', WATER, 'sto-3g', 'C2v'), ('nitrogen', n2(), 'sto-3g', 'D2h')):
        h, eri, ec, nel, _ = symmetric(atom, basis, grp); K = len(h); rule = Rule(h, eri, ec, nel); a, b = full_list(K, nel)
        f = fci.direct_spin1.FCI(); f.conv_tol = 1e-11; ex = f.kernel(h, eri, K, nel, ecore=ec)[0]
        if len(a) > 3000: print(f"{name}: {len(a)} arrangements, exact {ex:.8f} (full matrix skipped)"); continue
        H = matrix(rule, a, b); sym = np.abs(H - H.T).max(); e = np.linalg.eigvalsh(H)[0]; U = -np.abs(H); U[np.arange(len(a)), np.arange(len(a))] = np.diag(H); eu = np.linalg.eigvalsh(U)[0]
        good = abs(e - ex) < 1e-8 and sym < 1e-10; ok &= good
        print(f"{name}: {len(a)} arrangements; lowest energy from the rule {e:.10f}, exact {ex:.10f}, difference {e - ex:+.1e}, rule symmetric to {sym:.0e}  {'PASS' if good else 'FAIL'}")
        print(f"     without signs (what a walk with no cancelling heads for): {eu:.6f}, which is {eu - ex:+.4f} from the exact energy")
        # 2. fair moves: from a non-starting arrangement, many walkers, one step with no fading
        x = len(a) // 3; w = Walkers(rule, start=1, tau=0.01, seed=1); N = 400000; w.a = np.array([a[x]]); w.b = np.array([b[x]]); w.n = np.array([N], dtype=np.int64); w.S = float(rule.diag(w.a, w.b)[0]); w.step()
        key = a * (1 << K) + b; o = np.argsort(key); got = np.zeros(len(a)); got[o[np.searchsorted(key[o], w.a * (1 << K) + w.b)]] = w.n; got[x] -= N; want = -w.tau * H[:, x] * N; want[x] = 0
        dev = np.abs(got - want); tol = 5 * np.sqrt(np.abs(want) + 1) + 5; fair = bool((dev < tol).all()); ok &= fair
        print(f"     fair moves: {N} walkers on one arrangement, one step: children on {int((got != 0).sum())} arrangements, wanted on {int((np.abs(want) > 1e-9).sum())}; largest miss {dev.max():.0f} walkers where {np.abs(want)[dev.argmax()]:.0f} were due  {'PASS' if fair else 'FAIL'}")
    print('ALL PASS' if ok else 'SOME FAIL')
