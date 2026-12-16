"""The Reader as the machine's memory (experiment 39): the parts.

Experiment 38's Reader is told what an algorithm does to each unit and writes two small tables for it. Here those
tables ARE the machine's memory: for 100 units, 100 x 2 x 8 x 8 = 12,800 numbers instead of the list of 2^100.
Everything the machine is asked is worked out from the tables, never from a list:
  ring_amp      the number of any arrangement (its units' tables multiplied round the ring);
  ring_ones     each unit's chance of reading 1;
  ring_sample   answers drawn the way a quantum computer gives them (one arrangement a run, by its chance);
  ring_share    how much of another state, also held as tables, this one holds (exactly, with no list).
The truth at 100 units, for a short algorithm: exact_tables writes the tables of the same kind by the known rule
(no training; their size is 2^layers), so the Reader can be judged exactly where no list can be stored.
Nothing here is new to science: these are matrix product states on a ring and their standard operations.
"""
import numpy as np

def exact_tables(th, lk):
    """The exact tables of one algorithm (th, lk of shape (layers, n), as in uni_mini.draw): (n, 2, D, D) with
    D = 2^layers. A table's row counts what the unit read after every layer; the last one must be the unit's value."""
    L, n = th.shape; D = 1 << L; a = np.arange(D); bit = lambda l: (a >> l) & 1; T = np.zeros((n, 2, D, D))
    for i in range(n):
        w = np.ones(D); sign = np.ones((D, D))
        for l in range(L):
            c, s = np.cos(th[l, i] / 2), np.sin(th[l, i] / 2); w = w * np.array([[c, -s], [s, c]])[bit(l), bit(l - 1) if l else 0 * a]
            if lk[l, i]: sign = sign * (1 - 2 * np.outer(bit(l), bit(l)))
        for x in (0, 1): T[i, x] = ((bit(L - 1) == x) * w)[:, None] * sign
    return T
def reader_tables(model, th, lk):
    """The tables the trained Reader writes for one algorithm: (n, 2, 8, 8)."""
    import torch; from uni_mini import told
    with torch.no_grad(): f = torch.tensor(told(th[None], lk[None]), dtype=torch.float32); T = model.net(f).view(th.shape[1], 2, model.D, model.D) + 0.5 * torch.eye(model.D)
    return T.double().numpy()

def ring_amp(T, X):
    """The numbers of the arrangements X (m, n) of 0/1, up to one common factor."""
    M = T[0][X[:, 0]]
    for i in range(1, len(T)): M = M @ T[i][X[:, i]]
    return np.trace(M, axis1=1, axis2=2)
def _pairs(A, B): return [np.kron(A[i, 0], B[i, 0]) + np.kron(A[i, 1], B[i, 1]) for i in range(len(A))]
def ring_inner(A, B):
    """log of |sum over all arrangements of A's number times B's number|, and its sign; no list is made."""
    M = None; ls = 0.0
    for E in _pairs(A, B): M = E if M is None else M @ E; s = np.abs(M).max(); M = M / s; ls += np.log(s)
    t = np.trace(M); return ls + np.log(max(abs(t), 1e-300)), np.sign(t)
def ring_share(A, B): return float(np.exp(2 * ring_inner(A, B)[0] - ring_inner(A, A)[0] - ring_inner(B, B)[0]))
def ring_ones(T):
    """Each unit's chance of reading 1."""
    n = len(T); E1 = [np.kron(T[i, 1], T[i, 1]) for i in range(n)]; E = _pairs(T, T); d = E[0].shape[0]; left = [np.eye(d)]; right = [np.eye(d)]
    for i in range(n - 1): M = left[-1] @ E[i]; left.append(M / np.abs(M).max())
    for i in range(n - 1, 0, -1): M = E[i] @ right[-1]; right.append(M / np.abs(M).max())
    right = right[::-1]; return np.array([np.sum((left[i] @ E1[i]) * right[i].T) / np.sum((left[i] @ E[i]) * right[i].T) for i in range(n)])
def ring_sample(T, m, rng):
    """m answers drawn as a measurement would give them: unit by unit, each by its chance given the units already read."""
    n = len(T); E = [[np.kron(T[i, x], T[i, x]) for x in (0, 1)] for i in range(n)]; d = E[0][0].shape[0]; F = [None] * n + [np.eye(d)]
    for i in range(n - 1, -1, -1): M = (E[i][0] + E[i][1]) @ F[i + 1]; F[i] = M / np.abs(M).max()
    out = []; part = max(1, 4_000_000 // (d * d))                      # a few at a time: the working store stays small
    for lo in range(0, m, part):
        k = min(part, m - lo); Lm = np.broadcast_to(np.eye(d), (k, d, d)).copy(); X = np.zeros((k, n), dtype=np.int64)
        for i in range(n):
            cand = [Lm @ E[i][x] for x in (0, 1)]; p = [np.clip(np.einsum('mab,ba->m', c, F[i + 1]), 0, None) for c in cand]
            X[:, i] = rng.random(k) * (p[0] + p[1]) < p[1]; Lm = np.where(X[:, i, None, None] == 1, cand[1], cand[0]); Lm = Lm / np.abs(Lm).max(axis=(1, 2), keepdims=True)
        out.append(X)
    return np.concatenate(out)

def secret(n, rng, slots):
    """An algorithm with a SURE answer: turns and links; the same links again (they undo themselves); the turns
    undone, plus half a turn on the units of a secret word s. A perfect machine reads s every time."""
    th = np.zeros((slots, n)); lk = np.zeros((slots, n)); s = rng.integers(0, 2, n); th[0] = rng.uniform(-np.pi, np.pi, n); lk[0] = lk[1] = rng.integers(0, 2, n)
    th[2] = (-th[0] + np.pi * s + np.pi) % (2 * np.pi) - np.pi; return th, lk, s

def train_reader(seed, path, per=3000, steps=40000):
    """Experiment 38's Reader, trained again exactly as there (uni_run.job_reader: same draws, same steps), and its
    weights kept in `path`. Returns its mean share on experiment 38's unseen 8-unit algorithms, by layers."""
    import torch; from uni_mini import draw, simulate, Reader, train, shares; from uni_run import SLOTS
    torch.set_num_threads(1); torch.manual_seed(seed + per); rng = np.random.default_rng(seed + per); n = 8
    parts = [draw(per, L, rng, SLOTS, n) for L in range(1, SLOTS + 1)]; th = np.concatenate([p[0] for p in parts]); lk = np.concatenate([p[1] for p in parts]); psi = simulate(th, lk)
    model = train(Reader(SLOTS), th, lk, psi, steps, seed); torch.save(model.state_dict(), path); out = []
    for L in range(1, SLOTS + 1): a, b = draw(100, L, np.random.default_rng(seed + 8000 + L), SLOTS, n); out.append(float(shares(model, a, b, simulate(a, b)).mean()))
    return out
def load_reader(path):
    import torch; from uni_mini import Reader; from uni_run import SLOTS
    model = Reader(SLOTS); model.load_state_dict(torch.load(path)); return model.eval()
