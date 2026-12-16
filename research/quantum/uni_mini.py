"""A calculator that is told the algorithm (experiment 38): the parts of the small one.

An algorithm here is the thread's kind: a ring of n units, all at 0; a LAYER is a turn on every unit (ry, any
angle) and then links (cz) between some neighbours. Three ways to get an arrangement's number:
  simulate   the full list, gate by gate (2^n numbers): the truth everything is judged against;
  Reader     the person's idea, in miniature: ONE small network, the same for every unit, is shown what the
             algorithm does to a unit (its turn in every layer, its links to the right and to the left) and writes
             two small tables for it (unit at 0, unit at 1). An arrangement's number is the tables of its units
             multiplied round the ring. It is trained once on many algorithms and then asked about algorithms it
             never saw. What it stores does not grow with the ring.
  Plain      the same question put to an ordinary network with no tables inside (arrangement and algorithm in,
             number out), the way the found networks take their problem.
Nothing here is new to science: tables multiplied round a ring are matrix product states (experiments 23-35), a
network that writes them is a 'hypernetwork', and what a layered algorithm needs is known: the tables' size doubles
with every layer.
"""
import time, numpy as np, torch, torch.nn as nn

def bits(n): return ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(np.float64)                 # bits[x, i]: unit i in arrangement x
def draw(C, L, rng, slots, n):
    """C random algorithms of L layers on a ring of n: angles th[c, l, i]; lk[c, l, i] = 1 links units i and i+1.
    Layers beyond L are 'do nothing' (angle 0, no link), which is exact."""
    th = np.zeros((C, slots, n)); lk = np.zeros((C, slots, n)); th[:, :L] = rng.uniform(-np.pi, np.pi, (C, L, n)); lk[:, :L] = rng.integers(0, 2, (C, L, n)); return th, lk
def simulate(th, lk):
    """The full list of every algorithm (C, 2^n), gate by gate."""
    C, slots, n = th.shape; N = 1 << n; B = bits(n); pair = B * np.roll(B, -1, axis=1); psi = np.zeros((C, N)); psi[:, 0] = 1; psi = psi.reshape((C,) + (2,) * n)
    for l in range(slots):
        for i in range(n):
            c, s = np.cos(th[:, l, i] / 2), np.sin(th[:, l, i] / 2); a = np.moveaxis(psi, 1 + (n - 1 - i), 1); a0, a1 = a[:, 0].copy(), a[:, 1].copy()
            sh = (C,) + (1,) * (n - 1); a[:, 0] = c.reshape(sh) * a0 - s.reshape(sh) * a1; a[:, 1] = s.reshape(sh) * a0 + c.reshape(sh) * a1
        psi = (psi.reshape(C, N) * (1 - 2 * ((lk[:, l] @ pair.T) % 2))).reshape((C,) + (2,) * n)
    return psi.reshape(C, N)
def one_by_one(th, lk):
    """One algorithm's full list by the plainest loop (a check of `simulate`)."""
    slots, n = th.shape; N = 1 << n; idx = np.arange(N); v = np.zeros(N); v[0] = 1
    for l in range(slots):
        for i in range(n):
            c, s = np.cos(th[l, i] / 2), np.sin(th[l, i] / 2); lo, hi = v[idx & ~(1 << i)], v[idx | (1 << i)]; v = np.where((idx >> i) & 1 == 0, c * lo - s * hi, s * lo + c * hi)
        for i in range(n):
            if lk[l, i]: v = v * (1 - 2 * (((idx >> i) & 1) * ((idx >> ((i + 1) % n)) & 1)))
    return v
def told(th, lk):
    """What a unit is told: for every layer the cos and sin of half its turn, its link to the right, its link to the left."""
    f = np.stack([np.cos(th / 2), np.sin(th / 2), lk, np.roll(lk, 1, axis=-1)], -1); return f.transpose(0, 2, 1, 3).reshape(th.shape[0], th.shape[2], -1)

class Reader(nn.Module):
    def __init__(s, slots, D=8, width=256, depth=3):
        super().__init__(); s.D = D; m = [nn.Linear(4 * slots, width), nn.GELU()]
        for _ in range(depth - 1): m += [nn.Linear(width, width), nn.GELU()]
        s.net = nn.Sequential(*m, nn.Linear(width, 2 * D * D)); s.scale = nn.Parameter(torch.zeros(()))
    def forward(s, xb, f):                       # xb (m, n) of 0/1 ; f (C, n, 4 slots) -> numbers (C, m)
        C, n, _ = f.shape; T = s.net(f).view(C, n, 2, s.D, s.D) + 0.5 * torch.eye(s.D); M = T[:, 0][:, xb[:, 0]]
        for i in range(1, n): M = M @ T[:, i][:, xb[:, i]]
        return torch.exp(s.scale) * M.diagonal(dim1=-2, dim2=-1).sum(-1)
class Plain(nn.Module):
    def __init__(s, slots, n, width=512, depth=4):
        super().__init__(); m = [nn.Linear(n * (1 + 4 * slots), width), nn.GELU()]
        for _ in range(depth - 1): m += [nn.Linear(width, width), nn.GELU()]
        s.net = nn.Sequential(*m, nn.Linear(width, 1))
    def forward(s, xb, f):
        C, n, _ = f.shape; m = len(xb); z = torch.cat([(2.0 * xb - 1)[None, :, :, None].expand(C, m, n, 1), f[:, None].expand(C, m, n, f.shape[-1])], -1); return s.net(z.reshape(C, m, -1))[..., 0]
def numbers(model): return sum(p.numel() for p in model.parameters())

def shares(model, th, lk, psi):
    """For each algorithm the share of the true state the model's numbers hold (1 = the same state)."""
    n = th.shape[2]; X = torch.tensor(bits(n), dtype=torch.long); F = torch.tensor(told(th, lk), dtype=torch.float32); step = max(1, (1 << 13) // (1 << n)); out = []
    with torch.no_grad():
        for c in range(0, len(th), step): f = model(X, F[c:c + step]).double().numpy(); p = psi[c:c + step]; out.extend((f * p).sum(1) ** 2 / np.maximum((f * f).sum(1) * (p * p).sum(1), 1e-300))
    return np.array(out)
def train(model, th, lk, psi, steps, seed, rate=1e-3, batch=32, log=None):
    """Least squares on the numbers of 256 arrangements of `batch` training algorithms a step."""
    n = th.shape[2]; N = 1 << n; F = torch.tensor(told(th, lk), dtype=torch.float32); Y = torch.tensor(psi * np.sqrt(N), dtype=torch.float32); X = torch.tensor(bits(n), dtype=torch.long)
    opt = torch.optim.Adam(model.parameters(), lr=rate); sched = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=steps, pct_start=0.05); g = torch.Generator().manual_seed(seed); t0 = time.time()
    for it in range(steps):
        ci = torch.randint(0, len(th), (batch,), generator=g); xi = torch.randperm(N, generator=g)[:256]; loss = ((model(X[xi], F[ci]) - Y[ci][:, xi]) ** 2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if log and (it + 1) % (steps // 8) == 0: log(it + 1, loss.item(), time.time() - t0)
    return model
