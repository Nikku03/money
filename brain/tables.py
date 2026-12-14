"""A lightly tangled network as a learner (docs/CHALLENGE.md, the fifth run).

The object the quantum machine of ``research/quantum/`` stores its states in, used here to learn from data: a line
of small tables, one per input, each joined to its neighbours by ``chi`` numbers (the table size; a matrix product
state's bond dimension). With chi = 1 the inputs are not tied at all: the answer is a product of one-input curves.
Each step up lets neighbouring inputs act together a little more. "Lightly tangled" is a chi of 2 to 4.

  an input    a number in [0, 1] (a rank or a percentile), read as the pair (cos(pi x / 2), sin(pi x / 2))
  the answer  the product of the tables along the line, each table reduced by its input's pair; a number
  training    one table at a time with the others held: the answer is then a straight-line function of that
              table's numbers, so they are found exactly by least squares with a small penalty (``lam``). Then
              the next table, to the end of the line and back (a sweep). Nothing is random but the start (``seed``).

It holds ``inputs x 2 x chi x chi`` numbers at most: 416 for thirteen inputs at chi = 4.
"""
from __future__ import annotations

import numpy as np

CHUNK = 100_000


def pairs(X: np.ndarray) -> np.ndarray:
    """(rows, inputs) in [0, 1] -> (rows, inputs, 2)."""
    a = (np.pi / 2) * np.asarray(X, np.float64)
    return np.stack([np.cos(a), np.sin(a)], -1)


class Tables:
    def __init__(self, n: int, chi: int, lam: float = 1e-4, sweeps: int = 2, seed: int = 0):
        self.n, self.chi, self.lam, self.sweeps = int(n), int(chi), float(lam), int(sweeps)
        rng = np.random.default_rng(seed)
        dims = [1] + [self.chi] * (self.n - 1) + [1]
        self.A = [np.eye(dims[k], dims[k + 1])[:, None, :].repeat(2, 1) / np.sqrt(2)
                  + 0.1 * rng.normal(size=(dims[k], 2, dims[k + 1])) for k in range(self.n)]
        self.mean, self.sd = 0.0, 1.0

    @property
    def numbers(self) -> int:
        return int(sum(a.size for a in self.A))

    def _site(self, P: np.ndarray, k: int) -> np.ndarray:
        """Table k reduced by each row's pair: (rows, left, right)."""
        a = self.A[k]
        return (P[:, k] @ a.transpose(1, 0, 2).reshape(2, -1)).reshape(len(P), a.shape[0], a.shape[2])

    def _solve(self, P: np.ndarray, k: int, L: np.ndarray, R: np.ndarray, t: np.ndarray) -> None:
        a, c = L.shape[1], R.shape[1]
        D = a * 2 * c
        G, g = np.zeros((D, D)), np.zeros(D)
        for i in range(0, len(t), CHUNK):
            F = (L[i:i + CHUNK, :, None, None] * P[i:i + CHUNK, k][:, None, :, None]
                 * R[i:i + CHUNK, None, None, :]).reshape(-1, D)
            G += F.T @ F
            g += F.T @ t[i:i + CHUNK]
        G /= len(t)
        g /= len(t)
        self.A[k] = np.linalg.solve(G + self.lam * (np.trace(G) / D + 1e-300) * np.eye(D), g).reshape(a, 2, c)

    def _push(self, P: np.ndarray, k: int, E: np.ndarray, right: bool) -> np.ndarray:
        """The rows' products up to and with table k, from the left (``right``) or from the right. The table is
        rescaled so the products keep a mean length of one; the next table solved takes up the scale."""
        M = self._site(P, k)
        out = np.einsum("ba,bac->bc", E, M) if right else np.einsum("bac,bc->ba", M, E)
        s = float(np.linalg.norm(out, axis=1).mean()) or 1.0
        self.A[k] = self.A[k] / s
        return out / s

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Tables":
        P = pairs(X)
        B, n = len(P), self.n
        y = np.asarray(y, np.float64)
        self.mean, self.sd = float(y.mean()), float(y.std()) or 1.0
        t = (y - self.mean) / self.sd
        one = np.ones((B, 1))
        R: list = [None] * (n + 1)
        L: list = [None] * (n + 1)
        R[n], L[0] = one, one
        for k in range(n - 1, 0, -1):
            R[k] = self._push(P, k, R[k + 1], right=False)
        for _ in range(self.sweeps):
            for k in range(n):
                self._solve(P, k, L[k], R[k + 1], t)
                if k < n - 1:
                    L[k + 1] = self._push(P, k, L[k], right=True)
            for k in range(n - 1, -1, -1):
                self._solve(P, k, L[k], R[k + 1], t)
                if k > 0:
                    R[k] = self._push(P, k, R[k + 1], right=False)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(len(X))
        for i in range(0, len(X), CHUNK):
            P = pairs(X[i:i + CHUNK])
            v = np.ones((len(P), 1))
            for k in range(self.n):
                v = np.einsum("ba,bac->bc", v, self._site(P, k))
            out[i:i + CHUNK] = v[:, 0]
        return self.mean + self.sd * out
