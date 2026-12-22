"""A quick check, not a declared experiment (2026-12-22). The person: "lets say in 100 qubit system,
heavily tangled one, and split the connections from heavily tangled to lets say 5 lightly tangled layes,
each containing all 100 neurons but just lightly tangled because the connections are shared into 5 layers.
and we run the algorithm on all 5 in same time or a single algorithm."

What it does: 16 units held as the full list (65,536 numbers). A layer is a wild turn (ry) on every unit and
then a link (cz) between 8 random pairs. Every link is dealt to one of 5 groups in turn. Then: the whole
machine; each group alone (the same turns, only its own links); the 5 results added; the 5 results
multiplied; and the 5 groups applied one after another inside each layer (which is the whole machine again).
Tangling is read at the middle cut: bits (8 is the most for 16 units) and how many numbers hold 99%.

Nothing was fixed before it ran: no readings, no practice pass, one machine at 6 layers and one at 12 (the
seed is the number of layers). Say it as a quick look, never as a tested result.

Known science, nothing new: a link is not a sum of its parts done separately, because links act one after
another on the same state. What does hold exactly is that ONE link is a sum of 4 untangled pieces,
cz = (II + ZI + IZ - ZZ)/2 (checked on the last line), so a machine is a sum of untangled machines, 4 for
every link written out that way (circuit cutting; the paths of experiment 20). Nothing ran on a real
quantum computer.
"""
import numpy as np
n = 16; N = 2 ** n
idx = np.arange(N); bit = [(idx >> (n - 1 - q)) & 1 for q in range(n)]
def ry(s, q, th):
    c, w = np.cos(th / 2), np.sin(th / 2); v = s.reshape(2 ** q, 2, -1)
    a, b = v[:, 0, :].copy(), v[:, 1, :].copy(); v[:, 0, :] = c * a - w * b; v[:, 1, :] = w * a + c * b
    return v.reshape(N)
def cz(s, a, b): s[(bit[a] & bit[b]) == 1] *= -1; return s
def run(turns, links, keep=None, order=None):
    s = np.zeros(N); s[0] = 1.0
    for L, th in enumerate(turns):
        for q in range(n): s = ry(s, q, th[q])
        lk = [e for e in links[L] if keep is None or e[2] in keep]
        if order is not None: lk = sorted(lk, key=lambda e: order.index(e[2]))
        for a, b, g in lk: s = cz(s, a, b)
    return s
def tangle(s):
    p = np.linalg.svd(s.reshape(2 ** (n // 2), -1), compute_uv=False) ** 2; p = p / p.sum()
    e = -(p[p > 1e-15] * np.log2(p[p > 1e-15])).sum(); k = int(np.searchsorted(np.cumsum(p), 0.99) + 1)
    return e, k
share = lambda a, b: float(np.dot(a, b) ** 2 / (np.dot(a, a) * np.dot(b, b)))
for layers in (6, 12):
    rng = np.random.default_rng(layers); turns = rng.uniform(-np.pi, np.pi, (layers, n)); links = []; c = 0
    for L in range(layers):
        perm = rng.permutation(n); row = []
        for j in range(0, n, 2): row.append((perm[j], perm[j + 1], c % 5)); c += 1
        links.append(row)
    truth = run(turns, links); e, k = tangle(truth)
    print(f"\n{layers} layers, {c} links, 16 qubits. Tangling at the middle (bits, 8 is the most; numbers for 99%):")
    print(f"  the whole machine          {e:4.2f} bits, {k:3d} of 256")
    alone = []
    for g in range(5):
        s = run(turns, links, keep={g}); alone.append(s); e, k = tangle(s)
        print(f"  group {g+1} alone ({sum(1 for r in links for x in r if x[2]==g):2d} links)  {e:4.2f} bits, {k:3d} of 256, share of the true answer {share(s, truth):.6f}")
    seq = run(turns, links, order=[4, 2, 0, 3, 1])
    print(f"  the 5 groups one after another inside each layer: share {share(seq, truth):.12f}")
    print(f"  the 5 results added together: share {share(sum(alone), truth):.6f}")
    print(f"  the 5 results multiplied:     share {share(np.prod(alone, axis=0), truth):.6f}")
    print(f"  a blind guess:                share {share(np.random.default_rng(1).standard_normal(N), truth):.6f}")
I2, Z = np.eye(2), np.diag([1.0, -1.0]); CZ = np.diag([1.0, 1, 1, -1])
print("\nA link written as untangled pieces: (II + ZI + IZ - ZZ)/2 equals the link:",
      np.allclose(CZ, (np.kron(I2, I2) + np.kron(Z, I2) + np.kron(I2, Z) - np.kron(Z, Z)) / 2))
