"""Noise for the easy-gate machine. An error is a random flip (X, Z or both) on a qubit; the same rules the
ledger uses carry each flip through the easy gates, so many noisy runs are followed at once and only the
flips are stored (2 bits a qubit a run). A reading is 'flipped' when an X-type flip sits on the measured qubit."""
import numpy as np
class Frames:
    def __init__(s, n, shots, seed=0): s.x = np.zeros((shots, n), bool); s.z = np.zeros((shots, n), bool); s.r = np.random.default_rng(seed)
    def h(s, q): s.x[:, q], s.z[:, q] = s.z[:, q].copy(), s.x[:, q].copy()
    def s_(s, q): s.z[:, q] ^= s.x[:, q]
    def cnot(s, c, t): s.x[:, t] ^= s.x[:, c]; s.z[:, c] ^= s.z[:, t]
    def flip_x(s, p, qs): s.x[:, qs] ^= s.r.random((len(s.x), len(qs))) < p
    def depolarise(s, p, qs):                            # with chance p: X, Y or Z, equally likely
        u = s.r.random((len(s.x), len(qs))); k = s.r.integers(0, 3, u.shape); hit = u < p
        s.x[:, qs] ^= hit & (k != 2); s.z[:, qs] ^= hit & (k != 0)
    def measure(s, q): out = s.x[:, q].copy(); s.x[:, q] = False; s.z[:, q] = False; return out
def surface(d):                                          # rotated surface code: checks as lists of data qubits
    idx = lambda r, c: r * d + c; X, Z = [], []
    for i in range(-1, d):
        for j in range(-1, d):
            q = [idx(r, c) for r, c in ((i, j), (i, j + 1), (i + 1, j), (i + 1, j + 1)) if 0 <= r < d and 0 <= c < d]
            kind = 'Z' if (i + j) % 2 == 0 else 'X'
            if len(q) == 4 or (len(q) == 2 and ((kind == 'X' and i in (-1, d - 1)) or (kind == 'Z' and j in (-1, d - 1)))): (Z if kind == 'Z' else X).append(q)
    return X, Z
