"""Choosing a mix the way a quantum computer would: amplify the good mixes among all the allowed ones.

The part of trading that is a search through combinations is the choice of the mix: which ``k`` of ``n`` stocks to
hold. That is the part a quantum computer is built for. It does not see the future and it adds no information: it
only searches, among mixes scored by a rule fixed beforehand.

  the qubits       one per stock: 1 is held, 0 is not. The machine is kept among the mixes that hold exactly ``k``.
  the score        a number for every mix, lower is better, made of each stock's own part and each pair's part
                   (how two stocks move together). On a quantum computer that is one small rotation per stock and
                   one two-qubit rotation per pair. Scores are put in their own spread (mean 0, spread 1).
  the routine      start with every allowed mix equally likely (a Dicke state). Then ``p`` times: turn each mix by
                   its score times an angle; then reflect about the equal state by a second angle (the Grover
                   mixer). Good mixes add up, the rest cancel. Read the qubits: one mix comes out. Read ``shots``
                   times and keep the best by the score (a normal computer scores those few).
                   This is the Quantum Alternating Operator Ansatz with a Grover mixer (Baertschi and Eidenbenz,
                   2020), on the textbook problem of portfolio choice.
  simulated        exactly. Because the machine never leaves the allowed mixes, its state is one number per mix:
                   2,118,760 for 5 of 50, not the 2^50 of the full list. The same rule that let the molecule
                   solver store only allowed entries. ``tests/test_challenge7.py`` checks it against the full list,
                   gate by gate, on small cases.
  the yardstick    after ``p`` rounds the plain quantum search makes a good mix about (2p + 1)^2 times likelier
                   than a blind draw (Grover's rate, ``ceiling``), and no search that knows nothing of how the
                   scores are built does better: a saving in tries, not a new answer.

``gates`` writes the routine as the gates a quantum computer would run, and ``two_qubit_gates`` counts them.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np

BINS = 4096                 # training the angles: scores are grouped this finely (mixes with one score act as one)
CNOTS = {"cx": 1, "cry": 2, "ccry": 8, "cp": 2}     # two-qubit gates each gate breaks into (a plain breakdown)


@lru_cache(maxsize=8)
def mixes(n: int, k: int) -> np.ndarray:
    """Every way of holding ``k`` of ``n``: (ways, k) stock numbers, each row ascending."""
    return np.array(list(combinations(range(n), k)), dtype=np.int16).reshape(-1, k)


def score(own: np.ndarray, pair: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """For every mix: its stocks' own parts plus each pair's part (``pair`` is read above its diagonal)."""
    out = np.zeros(len(idx))
    k = idx.shape[1]
    for a in range(k):
        out += own[idx[:, a]]
        for b in range(a + 1, k):
            out += pair[idx[:, a], idx[:, b]]
    return out


def standard(c: np.ndarray) -> np.ndarray:
    sd = float(c.std())
    return (c - c.mean()) / (sd if sd > 0 else 1.0)


def amplify(z: np.ndarray, gammas, betas) -> np.ndarray:
    """The chance of reading each mix after the routine, exactly. ``z``: one score per allowed mix."""
    phi = np.ones(len(z), complex)                      # each mix's number, times the square root of how many
    for g, b in zip(gammas, betas):
        phi *= np.exp(-1j * g * z)
        phi += (np.exp(-1j * b) - 1) * phi.mean()
    p = phi.real ** 2 + phi.imag ** 2
    return p / len(z)


def binned(z: np.ndarray, bins: int = BINS, lo: float | None = None, hi: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(the bins' centres, the share of mixes in each): mixes with the same score act as one, so the routine's
    chances depend only on how the scores are spread. Empty bins are kept (share 0)."""
    lo = float(z.min()) if lo is None else lo
    hi = float(z.max()) if hi is None else hi
    w, edges = np.histogram(z, bins=bins, range=(lo, hi + 1e-12))
    return (edges[:-1] + edges[1:]) / 2, w / len(z)


def binned_chances(zb: np.ndarray, wb: np.ndarray, angles) -> np.ndarray:
    """The chance of reading a mix of each bin (the bins' shares times their mixes' chance). ``zb`` and ``wb``
    may be stacks of problems (problems, bins). ``angles``: the gammas, then the betas."""
    p = len(angles) // 2
    phi = np.ones(np.shape(zb), complex)
    for g, b in zip(angles[:p], angles[p:]):
        phi = phi * np.exp(-1j * g * zb)
        phi = phi + (np.exp(-1j * b) - 1) * (wb * phi).sum(-1, keepdims=True)
    return wb * (phi.real ** 2 + phi.imag ** 2)


def mean_score(zb: np.ndarray, wb: np.ndarray, angles) -> float:
    """The mean score the routine reads (over the stack of problems, if one is given)."""
    return float((binned_chances(zb, wb, angles) * zb).sum(-1).mean())


def tail_chance(zb: np.ndarray, wb: np.ndarray, angles, top: float) -> float:
    """The chance that one reading is among the best ``top`` share of mixes (mean over the stack)."""
    pr = binned_chances(zb, wb, angles)
    cum = np.cumsum(wb, -1)
    inside = np.clip((top - (cum - wb)) / np.where(wb > 0, wb, 1.0), 0.0, 1.0)      # the share of each bin in the tail
    return float((pr * inside).sum(-1).mean())


def train(zb: np.ndarray, wb: np.ndarray, depth: int, top: float | None = None) -> dict[int, dict]:
    """Angles for 1 to ``depth`` layers, fitted on a stack of earlier problems (binned scores). With ``top`` they
    make the chance of reading one of the best ``top`` share of mixes as large as they can; without, the mean
    score as low. Layer by layer: each depth starts from the one before with a small layer added at either end.
    No randomness. Returns {p: {"gammas", "betas", "mean", "tail"}}."""
    from scipy.optimize import minimize

    def loss(a):
        return -tail_chance(zb, wb, a, top) if top else mean_score(zb, wb, a)
    out, g, b = {}, np.array([]), np.array([])
    for p in range(1, depth + 1):
        best = None
        firsts = ((0.7, -np.pi / 2), (0.4, -np.pi / 2), (1.2, -np.pi / 2), (0.2, -np.pi / 3))
        for g0, b0 in firsts if p == 1 else firsts[:2]:
            for where in ("end", "start"):
                x0 = np.concatenate([g, [g0], b, [b0]] if where == "end" else [[g0], g, [b0], b])
                r = minimize(loss, x0, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-8, "maxiter": 600 * p})
                r = minimize(loss, r.x, method="BFGS", options={"gtol": 1e-7})
                if best is None or r.fun < best.fun - 1e-9:
                    best = r
                if p == 1:
                    break
        g, b = best.x[:p], best.x[p:]
        out[p] = {"gammas": [float(x) for x in g], "betas": [float(x) for x in b],
                  "mean": mean_score(zb, wb, best.x), "tail": tail_chance(zb, wb, best.x, top) if top else None}
    return out


def shots(prob: np.ndarray, n: int, rng) -> np.ndarray:
    """``n`` readings of the machine: mix numbers drawn by their chance."""
    cdf = np.cumsum(prob)
    return np.minimum(np.searchsorted(cdf, rng.random(n) * cdf[-1], side="right"), len(prob) - 1)


def ceiling(share: float, p: int) -> float:
    """Grover's rate: the chance of reading one of the best ``share`` of mixes after ``p`` rounds of the plain
    quantum search (a yes/no mark on those mixes). It is the yardstick: no quantum search that knows nothing of
    how the scores are built can do better (Bennett et al. 1997; Zalka 1999)."""
    return float(np.sin(min(np.pi / 2, (2 * p + 1) * np.arcsin(np.sqrt(share)))) ** 2)


def place_of_best(prob: np.ndarray, order: np.ndarray, n: int) -> float:
    """Where the best of ``n`` readings lands in the middle case: the share of all mixes that are better than it.
    ``order`` sorts the mixes from best to worst. Exact, no drawing: the place whose mixes and all better ones
    hold a chance of 1 - 0.5^(1/n) of being read."""
    need = 1 - 0.5 ** (1 / n)
    cum = np.cumsum(prob[order])
    return float(np.searchsorted(cum, need, side="left")) / len(prob)


# ---------- the routine as gates ----------
def dicke_gates(n: int, k: int) -> list[tuple]:
    """Gates that turn "the last k qubits are 1" into every mix of k of n equally (Baertschi and Eidenbenz, 2019:
    split and shift, one qubit settled at a time). Qubits are numbered 0 to n-1."""
    out: list[tuple] = []

    def scs(m: int, kk: int) -> None:                   # acts on the first m qubits; settles qubit m-1
        last = m - 1
        a = m - 2
        out.extend([("cx", a, last), ("cry", 2 * np.arccos(np.sqrt(1 / m)), last, a), ("cx", a, last)])
        for l in range(2, kk + 1):
            c, d = m - 1 - l, m - l
            out.extend([("cx", c, last), ("ccry", 2 * np.arccos(np.sqrt(l / m)), d, last, c), ("cx", c, last)])
    for m in range(n, k, -1):
        scs(m, k)
    for m in range(k, 1, -1):
        scs(m, m - 1)
    return out


def inverse(gates: list[tuple]) -> list[tuple]:
    out = []
    for g in reversed(gates):
        out.append((g[0], -g[1], *g[2:]) if g[0] in ("cry", "ccry", "p", "cp", "mcp") else g)
    return out


def gates(n: int, k: int, own: np.ndarray, pair: np.ndarray, gammas, betas) -> list[tuple]:
    """The whole routine. ``own`` and ``pair`` are the score's parts (already in the score's spread)."""
    start = [("x", q) for q in range(n - k, n)]
    prep = dicke_gates(n, k)
    out = [*start, *prep]
    marked = sum(1 << q for q in range(n - k, n))
    for g, b in zip(gammas, betas):
        out.extend(("p", -g * float(own[i]), i) for i in range(n))
        out.extend(("cp", -g * float(pair[i, j]), i, j) for i in range(n) for j in range(i + 1, n))
        out.extend([*inverse(prep), ("mcp", -float(b), marked), *prep])
    return out


def run_gates(gate_list: list[tuple], n: int) -> np.ndarray:
    """The full list of 2^n numbers after the gates (small ``n`` only: the check, not the machine). Bit q of a
    place in the list is qubit q."""
    s = np.zeros(1 << n, complex)
    s[0] = 1
    idx = np.arange(1 << n)
    bit = lambda q: (idx >> q) & 1                                              # noqa: E731
    for g in gate_list:
        kind = g[0]
        if kind == "x":
            s = s[idx ^ (1 << g[1])]
        elif kind == "cx":
            c, t = g[1], g[2]
            s = np.where(bit(c) == 1, s[idx ^ (1 << t)], s)
        elif kind in ("cry", "ccry"):
            th, t = g[1], g[-1]
            on = np.ones(1 << n, bool)
            for c in g[2:-1]:
                on &= bit(c) == 1
            co, si = np.cos(th / 2), np.sin(th / 2)
            other = s[idx ^ (1 << t)]
            turned = np.where(bit(t) == 0, co * s - si * other, si * other + co * s)
            s = np.where(on, turned, s)
        elif kind == "p":
            s = np.where(bit(g[2]) == 1, s * np.exp(1j * g[1]), s)
        elif kind == "cp":
            s = np.where((bit(g[2]) == 1) & (bit(g[3]) == 1), s * np.exp(1j * g[1]), s)
        elif kind == "mcp":
            s = s.copy()
            s[g[2]] *= np.exp(1j * g[1])
        else:
            raise ValueError(kind)
    return s


def two_qubit_gates(n: int, k: int, p: int) -> dict:
    """How many two-qubit gates the routine needs on a machine where any two qubits can meet, by a plain
    breakdown (``CNOTS``; the reflection's many-qubit turn with n-2 spare qubits, 12 a qubit). An estimate of
    size, not a compiled circuit: a published count for the Dicke gates (Mukherjee et al. 2020, 5nk - 5k^2 - 2n) is
    half of this breakdown's at 50 and 5, and a real chip, where only neighbours meet, needs more."""
    prep = dicke_gates(n, k)
    d = sum(CNOTS.get(g[0], 0) for g in prep)
    cost = CNOTS["cp"] * n * (n - 1) // 2
    reflect = 12 * (n - 2)
    return {"prepare": d, "score, a layer": cost, "reflect, a layer": 2 * d + reflect,
            "total": d + p * (cost + 2 * d + reflect), "qubits": n, "spare qubits": n - 2}
