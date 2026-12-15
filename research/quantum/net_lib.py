"""A network that gives each arrangement its number (experiment 36): the parts.

The person (2026-12-15): "what if we hold the neurons states, and instead of storing each probability or
combination number, we just hold the 100 qubits states, and give a neural network on top of it, that can consider
all the combinations and run the algorithm, just an attempt to avoid storing all the numbers and blowing up the
memory."

In the literature this is a 'neural quantum state' (Carleo and Troyer, Science 2017): the list of 2^n numbers is
never stored; a small network is, and when it is shown one arrangement of the n units (each 0 or 1) it returns
that arrangement's number. Nothing here is new to science.

The network here is the one of that paper (a restricted Boltzmann machine): the n units, and M hidden neurons
each tied to all of them:
    number(x) = exp(a.x) * product over hidden neurons j of (1 + exp(b_j + W_j.x)),      x in {0,1}^n
Numbers stored: a (n), b (M), W (M x n). In `Net` they are complex (two real numbers each), so the network can
give minus signs; in `Magnets` they are real and a known sign rule is put in by hand (said where it is used).

  Net        the network; `link` ties two units exactly with one more hidden neuron (Jonsson, Bauer and Carleo
             2018); `state` writes out its whole list, for checks at sizes where a list can be stored.
  fit        the best network found for a state given as a list: its SHARE of the state (1 = all of it) pushed
             up by a standard optimiser (L-BFGS) from several starts. A share is 'at least this much'.
  tables     the share of a state that small tables on a line keep (cut by the standard splitting, left to right).
  Magnets    a chain of magnets whose lowest-energy state is sought from SAMPLED arrangements only (variational
             Monte Carlo with the 'stochastic reconfiguration' step): no list anywhere, any number of units.
"""
import numpy as np, torch
torch.set_default_dtype(torch.float64)

def bits(n): return ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(float)      # a row = an arrangement, column q = unit q
def lse(z):
    """log(1 + exp(z)) for complex z, without overflow."""
    z = np.asarray(z, dtype=complex); pos = z.real > 0; zz = np.where(pos, -z, z)
    return np.log1p(np.exp(zz)) + np.where(pos, z, 0)

class Net:
    def __init__(s, n, M=0): s.n = n; s.a = np.zeros(n, complex); s.b = np.zeros(M, complex); s.W = np.zeros((M, n), complex)
    hidden = property(lambda s: len(s.b))
    def numbers(s, used=False):
        """Real numbers stored (a complex one counts as two); used=True counts only those that are not zero."""
        z = np.concatenate([s.a, s.b, s.W.ravel()]); return 2 * int((np.abs(z) > 0).sum() if used else z.size)
    def log(s, X): X = np.asarray(X, float); return X @ s.a + lse(s.b[None, :] + X @ s.W.T).sum(axis=1)
    def state(s): L = s.log(bits(s.n)); v = np.exp(L - L.real.max()); return v / np.linalg.norm(v)
    def add(s, b, w): s.b = np.append(s.b, b); s.W = np.vstack([s.W, np.asarray(w, complex)[None, :]])
    def tie(s, units, b):
        """One hidden neuron on a group of units: the factor 1 + exp(b) * (-1)^(how many of them are 1)."""
        w = np.zeros(s.n, complex); w[list(units)] = 1j * np.pi; s.add(b, w)
    def link(s, p, q):
        """The plain link of the earlier experiments (minus sign where both units are 1), exactly."""
        s.a[p] += .5j * np.pi; s.a[q] += .5j * np.pi; s.tie((p, q), .5j * np.pi)
    def copy(s): c = Net(s.n); c.a, c.b, c.W = s.a.copy(), s.b.copy(), s.W.copy(); return c

def share(net, psi): f = net.state(); return float(abs(np.vdot(psi, f)) ** 2 / np.vdot(psi, psi).real)

def _logs(p, X, n, M):
    k = n + M + n * M; z = torch.complex(p[:k], p[k:]); a, b, W = z[:n], z[n:n + M], z[n + M:].reshape(M, n)
    th = b[None, :] + X @ W.T; pos = th.real > 0; zz = torch.where(pos, -th, th)
    return X @ a + (torch.log(1 + torch.exp(zz)) + torch.where(pos, th, torch.zeros_like(th))).sum(1)
def _loss(p, X, t, n, M):
    L = _logs(p, X, n, M); v = torch.exp(L - L.real.max().detach()); c = (t.conj() * v).sum()
    return -torch.log(c.abs() ** 2 / (v.abs() ** 2).sum() + 1e-300)
def _pack(net): z = np.concatenate([net.a, net.b, net.W.ravel()]); return np.concatenate([z.real, z.imag])
def _unpack(p, n, M):
    k = n + M + n * M; z = p[:k] + 1j * p[k:]; net = Net(n, M); net.a, net.b, net.W = z[:n].copy(), z[n:n + M].copy(), z[n + M:].reshape(M, n).copy(); return net
def random_net(n, M, rng, scale):
    net = Net(n, M); c = lambda *sh: rng.normal(size=sh) + 1j * rng.normal(size=sh)
    net.a = 0.1 * c(n); net.b = scale * c(M); net.W = scale * c(M, n); return net
def climb(psi, net, rounds=30, steps=100, tol=1e-7):
    """Push one network's share of a listed state up (L-BFGS), from where it stands. Returns (share, network)."""
    n, M = net.n, net.hidden; X = torch.tensor(bits(n), dtype=torch.complex128); t = torch.tensor(np.asarray(psi, complex) / np.linalg.norm(psi))
    p = torch.tensor(_pack(net), requires_grad=True)
    with torch.no_grad(): best = (float(torch.exp(-_loss(p, X, t, n, M))), p.detach().clone())
    opt = torch.optim.LBFGS([p], lr=1.0, max_iter=steps, history_size=40, line_search_fn='strong_wolfe', tolerance_grad=1e-11, tolerance_change=1e-13)
    def closure(): opt.zero_grad(); l = _loss(p, X, t, n, M); l.backward(); return l
    for _ in range(rounds):
        try: opt.step(closure)
        except Exception: break
        with torch.no_grad(): sh = float(torch.exp(-_loss(p, X, t, n, M)))
        if not np.isfinite(sh): break
        gain = sh - best[0]
        if sh > best[0]: best = (sh, p.detach().clone())
        if gain < tol: break
    return best[0], _unpack(best[1].numpy(), n, M)
def fit(psi, n, M, rng, starts=6, scales=(0.3, 1.0), **kw):
    """The best network of M hidden neurons found for a listed state, from several random starts."""
    best = (-1.0, None)
    for s in range(starts):
        r = climb(psi, random_net(n, M, rng, scales[s % len(scales)]), **kw)
        if r[0] > best[0]: best = r
    return best

def tables(psi, n, chi):
    """Small tables on a line, none larger than chi: (share of the state kept, numbers stored)."""
    psi = np.asarray(psi); rem = psi.reshape(1, -1); A = []; l = 1
    for k in range(n - 1):
        u, S, vh = np.linalg.svd(rem.reshape(l * 2, -1), full_matrices=False); m = min(chi, len(S)); A.append(u[:, :m].reshape(l, 2, m)); rem = S[:m, None] * vh[:m]; l = m
    A.append(rem.reshape(l, 2, 1)); f = A[0]
    for t in A[1:]: f = np.tensordot(f, t, axes=(-1, 0))
    f = f.reshape(-1); return float(abs(np.vdot(psi, f)) ** 2 / (np.vdot(f, f).real * np.vdot(psi, psi).real)), sum(t.size for t in A) * (2 if np.iscomplexobj(psi) else 1)

def lncosh(x): x = np.abs(x); return x + np.log1p(np.exp(-2 * x)) - np.log(2.0)
class Magnets:
    """A chain of n magnets; neighbours trade places (the 'XX chain' of experiment 12: H = sum of flip-flop / 2),
    half of them up. The lowest-energy state is sought as  sign(s) * exp(a.s + sum_j lncosh(b_j + W_j.s)),  s = +-1,
    with real a, b, W. The sign is the known rule for such chains (Marshall's: minus for every up-magnet on an odd
    place); the network learns the sizes. Only sampled arrangements are ever held (`walkers` of them)."""
    def __init__(s, n, M, walkers, rng, scale=0.01):
        s.n, s.M, s.rng = n, M, rng; s.a = np.zeros(n); s.b = scale * rng.normal(size=M); s.W = scale * rng.normal(size=(M, n))
        s.S = np.array([rng.permutation(np.repeat([1.0, -1.0], n // 2)) for _ in range(walkers)]); s.th = s.b + s.S @ s.W.T
    def numbers(s): return s.a.size + s.b.size + s.W.size
    def lognum(s, S): return S @ s.a + lncosh(s.b + S @ s.W.T).sum(1)
    def sweep(s, k=1):
        """Each walker proposes k*n exchanges of two unlike magnets (half the time neighbours) and takes each with
        the chance the network's numbers give (Metropolis)."""
        n, R = s.n, len(s.S); rows = np.arange(R)
        for _ in range(k * n):
            near = s.rng.random(R) < 0.5; i = np.where(near, s.rng.integers(0, n - 1, R), s.rng.integers(0, n, R)); j = np.where(near, i + 1, s.rng.integers(0, n, R))
            si, sj = s.S[rows, i], s.S[rows, j]; d = -2 * si[:, None] * (s.W[:, i] - s.W[:, j]).T
            lr = -2 * si * (s.a[i] - s.a[j]) + (lncosh(s.th + d) - lncosh(s.th)).sum(1)
            acc = (si != sj) & (np.log(s.rng.random(R)) < 2 * lr)
            s.S[rows[acc], i[acc]] = -si[acc]; s.S[rows[acc], j[acc]] = -sj[acc]; s.th[acc] += d[acc]
    def local(s):
        """Each walker's 'local energy': what the energy would be if the state were all in its arrangement."""
        S, th = s.S, s.th; base = lncosh(th).sum(1); E = np.zeros(len(S))
        for k in range(s.n - 1):
            d = -2 * S[:, k][:, None] * (s.W[:, k] - s.W[:, k + 1])[None, :]
            lr = -2 * S[:, k] * (s.a[k] - s.a[k + 1]) + lncosh(th + d).sum(1) - base
            E -= 0.5 * np.where(S[:, k] != S[:, k + 1], np.exp(np.minimum(lr, 50.0)), 0.0)
        return E
    def step(s, rate, damp, sweeps=1):
        """One training step from the walkers alone. Returns the energy they gave and its statistical error."""
        s.th = s.b + s.S @ s.W.T; s.sweep(sweeps); E = s.local(); T = np.tanh(s.th); S = s.S; R = len(S)
        SS, TT = S @ S.T, T @ T.T; K = SS + TT + TT * SS; K -= K.mean(0, keepdims=True); K -= K.mean(1, keepdims=True)
        v = np.linalg.solve(K / R + damp * np.eye(R), (E - E.mean()) / R); v -= v.mean()
        s.a -= rate * (S.T @ v); s.b -= rate * (T.T @ v); s.W -= rate * ((T * v[:, None]).T @ S); s.th = s.b + S @ s.W.T
        return float(E.mean()), float(E.std() / np.sqrt(R))
    def measure(s, rounds, sweeps=2, settle=20):
        """The energy of the network as it stands, from rounds * walkers sampled arrangements: (mean, error). The
        walkers first move for `settle` sweeps, so that they follow the network as it now is."""
        s.th = s.b + s.S @ s.W.T; tot = np.zeros(len(s.S)); s.sweep(settle)
        for _ in range(rounds): s.sweep(sweeps); tot += s.local()
        m = tot / rounds; return float(m.mean()), float(m.std() / np.sqrt(len(m)))
    def exact(s):
        """For a small chain only: the same network's energy from every arrangement (a check on the sampling)."""
        import itertools
        n = s.n; ups = list(itertools.combinations(range(n), n // 2)); S = -np.ones((len(ups), n))
        for r, u in enumerate(ups): S[r, list(u)] = 1
        f = np.exp(s.lognum(S)); idx = {tuple(r): i for i, r in enumerate(S.astype(int).tolist())}; Hf = np.zeros(len(S))
        for k in range(n - 1):
            un = np.flatnonzero(S[:, k] != S[:, k + 1]); T = S[un].copy(); T[:, [k, k + 1]] = T[:, [k + 1, k]]
            Hf[un] -= 0.5 * f[[idx[tuple(r)] for r in T.astype(int).tolist()]]
        return float(f @ Hf / (f @ f))
