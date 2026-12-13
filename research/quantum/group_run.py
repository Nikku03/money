"""Arrows on links, and on larger groups (experiment 26).

The person (2026-12-13), after experiment 24 (one arrow a neuron cannot hold links): "so what if we apply arrow
for link of neurons?"

One arrow for every neuron, and one more for every PAIR of neurons (a link arrow). The amplitude of an
arrangement is the product of the arrows that apply to it: a neuron's arrow applies when that neuron is 1, a link
arrow applies when both its neurons are 1. An arrow here is one signed number (down is minus; its size is how
strongly it acts; 1 means 'no effect'). A link arrow of exactly -1 is the plain link of the earlier experiments.
Then the same with an arrow for every group of three, of four, and so on.
In the literature: Jastrow / correlator product states, a pair-product description; nothing here is new to
science. What is measured is the SHARE of a state the best arrows found can hold (1 = all of it). The arrows are
found by fitting: one arrow at a time is set to its best value with the others held, from several starts (`fit`),
so a share is 'at least this much'. (A first fitter, L-BFGS from the cut-off expansion, did worse than experiment
24's on the same states and overflowed; it was replaced before any reading was taken.)

Readings, fixed before the run:
  L1  link arrows hold the links-only states of experiment 18 exactly: 12 neurons, 20 links, 32 arrows, share 1.
  L2  on the lines of experiment 24 (turns and links, as many layers as neurons) link arrows hold more than
      neuron arrows alone at every size from 4 to 12, and still lose most of the state by 12.
  L3  groups of every size, 10 neurons: the share rises with the group size and reaches 1 only when groups of all
      10 are allowed, where the arrows number 1,023, the list's own size.
  L4  one small turn breaks it: the state of L1 after a small turn of one neuron (which has 4 links) is no longer
      held by neuron and link arrows; it needs arrows on groups of 5.
Run:  python group_run.py > out/group_run.out
"""
import itertools, numpy as np
from seal_lib import open_state
from arrow_run import best_arrows

def groups(n, k): return [sum(1 << q for q in c) for size in range(1, k + 1) for c in itertools.combinations(range(n), size)]
def applies(n, masks): x = np.arange(1 << n)[:, None]; m = np.array(masks)[None, :]; return ((x & m) == m).astype(float)
def expansion(psi, n):
    """The state's own expansion into groups: the arrow of every group, exactly (all group sizes)."""
    L = np.log(np.abs(psi)); s = (psi < 0).astype(np.int64); x = np.arange(1 << n)
    for q in range(n): hi = (x >> q) & 1 == 1; L[hi] -= L[x[hi] ^ (1 << q)]; s[hi] ^= s[x[hi] ^ (1 << q)]
    return np.where(s == 1, -1.0, 1.0) * np.exp(L)
def phi_of(w, P): return np.where((P @ (w < 0)) % 2 == 1, -1.0, 1.0) * np.exp(P @ np.log(np.maximum(np.abs(w), 1e-300)))
def share(w, P, psi): f = phi_of(w, P); return float((psi @ f) ** 2 / (f @ f))
def ascend(psi, P, w, sweeps=1500, tol=1e-11):
    """One arrow at a time, set to its best value with all the others held (a closed formula: the arrangements an
    arrow applies to and the rest are separate parts of the state). The share never goes down. Returns (share, arrows)."""
    w = w.copy(); f = phi_of(w, P); idx = [np.flatnonzero(P[:, p]) for p in range(P.shape[1])]; old = (psi @ f) ** 2 / (f @ f)
    for _ in range(sweeps):
        A = psi @ f; U = f @ f
        for p, I in enumerate(idx):
            fi = f[I]; b_ = psi[I] @ fi; be = fi @ fi; a_ = A - b_; al = U - be
            if abs(a_) < 1e-200 or be < 1e-200 or b_ == 0 or al <= 0: continue
            r = (b_ * al) / (a_ * be); f[I] = fi * r; w[p] *= r; A = a_ + r * b_; U = al + r * r * be
        new = (psi @ f) ** 2 / (f @ f)
        if new - old < tol: break
        old = new
    return float(new), w
def fit(psi, n, k, rng, prev=None, shakes=2):
    """Best arrows found on groups up to size k. Starts: the best arrows of the size below (new arrows at 1, 'no
    effect'), the state's own expansion cut off at k, arrows all at 1, and shaken copies. Returns (share, arrows, masks)."""
    masks = groups(n, k); P = applies(n, masks); starts = [np.ones(len(masks)), np.clip(np.abs(expansion(psi, n)[masks]), 1e-3, 1e3) * np.sign(expansion(psi, n)[masks])]
    if prev is not None: w = np.ones(len(masks)); w[:len(prev)] = prev; starts.insert(0, w)
    if k == n: starts.append(expansion(psi, n)[masks])                                   # every group allowed: the expansion itself is exact
    starts += [starts[0] * np.exp(0.5 * rng.normal(size=len(masks))) * np.where(rng.random(len(masks)) < 0.1, -1.0, 1.0) for _ in range(shakes)]
    best = (-1.0, None)
    for w0 in starts:
        r = ascend(psi, P, w0)
        if r[0] > best[0]: best = r
    return best[0], best[1], masks
def line_steps(n, layers, rng): return [s for l in range(layers) for q in range(l % 2, n - 1, 2) for s in (('ry', q, float(rng.uniform(0.4, 2.7))), ('ry', q + 1, float(rng.uniform(0.4, 2.7))), ('cz', q, q + 1))]

def main():
    rng = np.random.default_rng(26)
    print("ARROWS ON LINKS, AND ON LARGER GROUPS (experiment 26)\n")
    n = 12; links = [(q, (q + 1) % n) for q in range(n)] + [(q, (q + 5) % n) for q in range(8)]
    G = open_state([('h', q) for q in range(n)] + [('cz', a, b) for a, b in links], n).real
    print("L1  the links-only state: 12 neurons, 20 links")
    masks = groups(n, 1) + [(1 << a) | (1 << b) for a, b in links]; w = np.array([1.0] * n + [-1.0] * len(links)); sh = share(w, applies(n, masks), G)
    print(f"    a neuron arrow of 1 on every neuron and a link arrow of -1 on every link: {len(w)} arrows hold a share of {sh:.10f} (the list: {1 << n:,} numbers)")
    ok1 = abs(sh - 1) < 1e-9; print(f"    L1 {'holds' if ok1 else 'FAILS'}\n")

    print("L2  a line with turns and links (the states of experiment 24): share held")
    print(f"    {'neurons':>7} {'neuron arrows only':>19} {'with link arrows':>17} {'arrows':>7} {'the list':>9}")
    ok2 = True; last = None
    for n in (2, 4, 6, 8, 10, 12):
        psi = open_state(line_steps(n, n, np.random.default_rng(240 + n)), n).real; s1, w1, _ = fit(psi, n, 1, rng, shakes=10); s1 = max(s1, best_arrows(psi, n, rng=rng)); s2, _, m2 = fit(psi, n, 2, rng, prev=w1, shakes=4)
        print(f"    {n:>7} {s1:>19.4f} {s2:>17.4f} {len(m2):>7} {1 << n:>9,}", flush=True); ok2 = ok2 and (n < 4 or s2 > s1); last = s2
    ok2 = ok2 and last < 0.5; print(f"    L2 {'holds' if ok2 else 'FAILS'}\n")

    n = 10; psi = open_state(line_steps(n, n, np.random.default_rng(240 + n)), n).real
    print("L3  arrows on groups of every size, 10 neurons (the same line state)")
    print(f"    {'groups up to':>12} {'arrows':>7} {'share held':>11}")
    rows = []; prev = None
    for k in range(1, n + 1):
        s, prev, m = fit(psi, n, k, rng, prev=prev, shakes=6 if k == 1 else 1); rows.append(s); print(f"    {k:>12} {len(m):>7,} {s:>11.4f}", flush=True)
    ok3 = rows[-1] > 1 - 1e-6 and all(r < 1 - 1e-6 for r in rows[:-1]) and all(b >= a - 0.02 for a, b in zip(rows, rows[1:])); print(f"    L3 {'holds' if ok3 else 'FAILS'}\n")

    n = 12; T = open_state([('h', q) for q in range(n)] + [('cz', a, b) for a, b in links] + [('ry', 0, 0.6)], n).real
    print("L4  the links-only state of L1 after ONE small turn of neuron 0 (it has 4 links)")
    print(f"    {'groups up to':>12} {'arrows':>7} {'share held':>11}")
    r4 = []; prev = None
    for k in (1, 2, 3, 4, 5):
        s, prev, m = fit(T, n, k, rng, prev=prev, shakes=1); r4.append(s); print(f"    {k:>12} {len(m):>7,} {s:>11.4f}", flush=True)
    ok4 = r4[1] < 1 - 1e-6 and r4[4] > 1 - 1e-6; print(f"    L4 {'holds' if ok4 else 'FAILS'}\n")
    print("Reading: L1 " + ('holds' if ok1 else 'FAILS') + ", L2 " + ('holds' if ok2 else 'FAILS') + ", L3 " + ('holds' if ok3 else 'FAILS') + ", L4 " + ('holds' if ok4 else 'FAILS') + ".")
    print("A link arrow ties two neurons. Linking also ties three, four, and all of them at once; an arrow for every group is the list.")

if __name__ == '__main__': main()
