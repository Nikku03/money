"""Experiment 9: noise and error correction. Measures fixed before running:
(0) the flip rules agree with the full list on random small circuits;
(a) repetition code: measured failure rate against the textbook formula;
(b) 7-qubit Steane code: every single error corrected (all 21 tried); failure rate against an unprotected qubit;
(c) surface code, distances 3-11, flip noise with perfect checks: failure rate by distance; the known
    threshold for this setting is about 10.3%."""
from noise_lib import *; from easy_lib import gate_full, G1; from math import comb; import pymatching, time
r = np.random.default_rng(0)
# (0) rules check: push a random flip through random easy gates, compare with the full list
P1 = {'x': np.array([[0, 1], [1, 0.]]), 'z': np.diag([1., -1])}; bad = 0
for trial in range(200):
    n = int(r.integers(2, 6)); v = r.normal(size=(2,) * n) + 1j * r.normal(size=(2,) * n); v /= np.linalg.norm(v)
    f = Frames(n, 1); ex, ez = r.integers(0, 2, n).astype(bool), r.integers(0, 2, n).astype(bool); f.x[0] = ex; f.z[0] = ez
    def pauli(w, x, z):
        for q in range(n):
            if z[q]: w = np.moveaxis(np.tensordot(P1['z'], w, axes=(1, q)), 0, q)
            if x[q]: w = np.moveaxis(np.tensordot(P1['x'], w, axes=(1, q)), 0, q)
        return w
    a = pauli(v, ex, ez); b = v
    for _ in range(20):
        u = r.random(); q = int(r.integers(n))
        if u < .3: g = ('h', q); f.h(q)
        elif u < .6: g = ('s', q); f.s_(q)
        else:
            c, t = r.choice(n, 2, replace=False); g = ('cx', int(c), int(t)); f.cnot(int(c), int(t))
        a, b = gate_full(a, g), gate_full(b, g)
    bad += abs(abs(np.vdot(a, pauli(b, f.x[0], f.z[0]))) - 1) > 1e-9
print(f"(0) flip rules against the full list: {200 - bad} of 200 random circuits agree")

shots = 200000
print(f"\n(a) repetition code, flip chance p on each of d qubits, {shots:,} noisy runs a cell: measured failure (formula)")
for d in (3, 7, 15, 25):
    row = []
    for p in (.01, .05, .1, .2, .3):
        f = Frames(2 * d - 1, shots, 1); data = list(range(d)); f.flip_x(p, data); syn = []
        for k in range(d - 1): f.cnot(k, d + k); f.cnot(k + 1, d + k); syn.append(f.measure(d + k))
        syn = np.array(syn).T; guess = np.concatenate([np.zeros((shots, 1), bool), np.cumsum(syn, 1) % 2 == 1], 1)   # error if qubit 0 is fine
        guess ^= (guess.sum(1) > d / 2)[:, None]                                                                     # else its mirror: take the lighter
        fail = ((f.x[:, :d] ^ guess).any(1)).mean(); th = sum(comb(d, k) * p ** k * (1 - p) ** (d - k) for k in range((d + 1) // 2, d + 1))
        row.append(f"{fail:.5f} ({th:.5f})")
    print(f"   d={d:2d}: " + "  ".join(row))

Hm = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], bool)
def steane(f):                                           # 6 check qubits: 7-9 read Z-checks (catch X flips), 10-12 read X-checks (catch Z flips)
    sx, sz = [], []
    for k in range(3):
        for q in np.flatnonzero(Hm[k]): f.cnot(int(q), 7 + k)
        sx.append(f.measure(7 + k))
    for k in range(3):
        f.h(10 + k)
        for q in np.flatnonzero(Hm[k]): f.cnot(10 + k, int(q))
        f.h(10 + k); sz.append(f.measure(10 + k))
    fail = np.zeros(len(f.x), bool)
    for syn, err in ((np.array(sx).T, f.x), (np.array(sz).T, f.z)):
        pos = syn @ [1, 2, 4]; fix = np.zeros((len(pos), 7), bool); fix[np.arange(len(pos)), np.maximum(pos - 1, 0)] = pos > 0
        fail |= (err[:, :7] ^ fix).sum(1) % 2 == 1
    return fail
f = Frames(13, 21); k = 0
for q in range(7):
    for ex, ez in ((1, 0), (0, 1), (1, 1)): f.x[k, q] = ex; f.z[k, q] = ez; k += 1
print(f"\n(b) Steane code: single errors corrected: {21 - steane(f).sum()} of 21")
print("    error chance p per qubit | protected qubit fails | unprotected qubit fails (= p)")
for p in (.001, .003, .01, .03, .06, .1):
    f = Frames(13, 2000000, 2); f.depolarise(p, list(range(7))); print(f"    {p:<24g} | {steane(f).mean():.6f}              | {p}")

print("\n(c) surface code, flip chance p per data qubit, perfect checks, 20,000 noisy runs a cell: failure rate")
ps = (.04, .06, .08, .10, .12, .14); print("    distance  qubits |" + "".join(f"  p={p:.2f}" for p in ps))
for d in (3, 5, 7, 9, 11):
    X, Z = surface(d); nd = d * d; Hz = np.zeros((len(Z), nd), np.uint8); Hx = np.zeros((len(X), nd), np.uint8)
    for k, q in enumerate(Z): Hz[k, q] = 1
    for k, q in enumerate(X): Hx[k, q] = 1
    assert len(X) == len(Z) == (nd - 1) // 2 and not ((Hx @ Hz.T) % 2).any()
    cands = [np.eye(d, dtype=np.uint8)[0][:, None].repeat(d, 1).reshape(-1), np.eye(d, dtype=np.uint8)[0][None].repeat(d, 0).reshape(-1)]   # a row, a column
    lz = [c for c in cands if not ((Hx @ c) % 2).any()][0]                                                                               # the logical reading
    m = pymatching.Matching(Hz); row = []
    for p in ps:
        f = Frames(nd + len(Z), 20000, 3); f.flip_x(p, list(range(nd))); syn = []
        for k, q in enumerate(Z):
            for dq in q: f.cnot(dq, nd + k)
            syn.append(f.measure(nd + k))
        fix = m.decode_batch(np.array(syn).T.astype(np.uint8)); res = f.x[:, :nd] ^ fix.astype(bool)
        assert not ((res @ Hz.T) % 2).any(); row.append((res @ lz % 2).mean())
    print(f"    {d:8d}  {nd + len(Z) + len(X):6d} |" + "".join(f"  {x:.4f}" for x in row), flush=True)
