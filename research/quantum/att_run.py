"""Experiment 48: attention as the machine's memory (2026-12-23). The person: "you know how neural networks
became so good with transformer models, with paper named attention is all you need. Can we try that here?"

Attention has been used twice in this thread, never for this. Experiment 37 read ready-made transformers that
hold the lowest-energy state of 100 magnets (right to five digits, each for the one question it was trained
on); experiment 38 mentions a small transformer that learned nothing when asked to write a state from an
algorithm's description. Here the plain question: can a small transformer BE the machine's memory? It is shown
an arrangement of the units (a row of 0s and 1s) and must return that arrangement's number. It is fitted to
the true list, which is the best case (at 100 units there is no list to fit to). Beside it, at the same size:
an ordinary network with no attention, and our tables.

The transformer (the design of Vaswani and others, 2017, named from memory): each unit's 0 or 1 becomes 16
numbers plus 16 for its place; two blocks, each of attention with four heads (every unit looks at every other
unit) and a small ordinary layer; then all the units' numbers are read together by one hidden layer of 32 into
one number. The ordinary network: the row of 0s and 1s through two hidden layers, as wide as gives it no more
weights than the transformer. Both are fitted the same way (Adam, the share of the true state as the score,
1,500 steps of 1,024 arrangements, the step size warmed up over 100 steps and then lowered to zero).
The tables: the list cut into a line of tables of side D at most, largest weights kept (as in experiment 46).

States, 14 units (a list of 16,384 numbers): the lowest-energy state of a chain of 14 magnets in a field as
strong as their pull (a state with a pattern and no minus signs); the thread's machine (a wild turn on every
unit, then links) after 1, 2 and 4 layers on a line; and after 2 and 8 layers of random pairs (the heavy case).

Readings, fixed before the run (seed 48; practice on seed 900 came first, see below):
  A1  Tools: tables with no cap give back every list (1 - share under 1e-9); the magnets' state is a true
      lowest state (the energy rule applied to it returns it, within 1e-8).
  A2  The pattern: on the magnets' state both networks hold 0.95 or more, and tables hold 0.99 of it with
      under 200 numbers.
  A3  The light circuit: the line after 1 and 2 layers is held exactly by tables of side 2 and 4; the
      transformer holds under 0.9 of each.
  A4  The heavy case (random pairs, 8 layers): the transformer holds under 0.3, and tables with no more
      numbers than the transformer has weights hold at least twice the transformer's share.
  A5  Attention against none: on none of the six states is the transformer ahead of the ordinary network by
      more than 0.05.
  A6  Size, the heavy state at 8, 10, 12 and 14 units: the transformer holds 0.9 or more at 8 and at 10 units
      (where it has 34 and 10 times more weights than the list has numbers), less at 12 than at 10, and less
      at 14 than at 12.
  A7  Three times the training (4,500 steps) on the 1-layer line and on the heavy state at 14 units: the gain
      is under 0.2 on both, and both stay under 0.5.

Known before the readings were fixed (scratch and practice, seed 900):
  - Speed set the sizes: one step of the transformer on 1,024 arrangements takes about 35 thousandths of a
    second on this computer (no graphics card), about ten times the ordinary network's.
  - Four designs of the transformer's last stage were tried at 10 and 12 units. The first (every unit adds a
    size and a sign angle, the number is exp(size) x cos(pi x angle)) started with huge numbers and learned
    nothing, not even one layer; scored by the share it learned a state with no links (0.994) and nothing with
    one layer of links (0.003). The mean of the units' numbers read by a hidden layer: 0.27 and 0.00 on one
    layer (two readouts), 0.82 and 0.84 on two. All the units' numbers read together by a hidden layer was the
    best (0.95, 0.92 and 0.84 on a 1-layer line, a 2-layer line and 8 layers of pairs at 10 units, where the
    ordinary network had 0.94, 0.92 and 0.78 with half the weights) and is the design used here. So 'the
    transformer' below is the best of four on practice, one seed.
  - `out/att_practice.out` is this script's practice pass as it ran, with first-guess marks. At 14 units the
    transformer held 0.98 of the magnets' state and 0.0000, 0.17, 0.50, 0.0000 and 0.07 of the five circuit
    states; the ordinary network 0.996 and 0.003, 0.73, 0.81, 0.03, 0.15: ahead on all six. I had not
    expected the 1-layer line to be the worst: at 10 units the networks had held 0.95 of it, but there they
    have ten times more weights than the list has numbers and can learn it by heart; at 14 units they
    cannot, and they do not find the rule of the signs. One first guess FAILED: A4 said equal-size tables
    would also hold under half of the heavy state, and they held 0.57 (the transformer 0.07); A4 now says
    what practice showed. Three marks were changed and are said here: A3 tightened from 'under 0.99' to
    'under 0.9'; A6 reworded, because 8 and 10 units were both near 1 (1.0000 and 0.9965), so 'falls at every
    step' could turn on a rounding; A7 loosened from a gain 'under 0.1' to 'under 0.2' (the heavy state
    gained 0.093 in practice) with 'both stay under 0.5' in place of 'the 1-layer line stays under 0.99'.
    A2 gained its tables part (104 numbers in practice). One fault in the printout was fixed: the side shown
    for 'tables, no more numbers' was the largest side tried, not the side the tables needed.

Limits, said before the run: a share is 'at least' (one fit, one start, a fixed number of steps; better
training may hold more); small networks on one processor, where the published ones used many graphics cards
for days; fitted to the list, which cannot be done at 100 units; 14 units at most; one design; wild turns
only. Nothing new to science (neural quantum states: Carleo and Troyer 2017; with transformers: Viteritti,
Rende and others, the makers of experiment 37's networks), and nothing ran on a real quantum computer.
"""
import sys, time, numpy as np, torch, torch.nn as nn
from one_lib import list_run

torch.set_num_threads(4)
STEPS, BATCH = 1500, 1024


def share(a, b): return float((a @ b) ** 2 / ((a @ a) * (b @ b) + 1e-300))


def machine(n, K, kind, rng):
    G = []
    for k in range(K):
        for u in range(n): G.append(('t', u, rng.uniform(-np.pi, np.pi)))
        if kind == 'line': E = [(i, i + 1) for i in range(n - 1)]
        else: p = rng.permutation(n); E = [(int(p[j]), int(p[j + 1])) for j in range(0, n - 1, 2)]
        for a, b in E: G.append(('l', a, b))
    return np.asarray(list_run(n, G)).reshape(-1).copy()


def magnets(n, h=1.0):
    """The lowest-energy state of an open chain of n magnets: neighbours pull to agree, a field h turns them."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    N = 1 << n; idx = np.arange(N); z = 1 - 2 * ((idx[:, None] >> (n - 1 - np.arange(n))) & 1); diag = -(z[:, :-1] * z[:, 1:]).sum(1).astype(float)
    def mv(v):
        v = np.asarray(v, dtype=float).reshape(-1); t = v.reshape((2,) * n); out = diag * v
        for i in range(n): out = out - h * np.flip(t, axis=i).reshape(-1)
        return out
    w, V = eigsh(LinearOperator((N, N), matvec=mv, dtype=np.float64), k=1, which='SA', tol=1e-12); v = V[:, 0] * np.sign(V[:, 0].sum())
    return v, float(np.abs(mv(v) - w[0] * v).max())


def tables(psi, n, D):
    """The list as a line of tables of side D at most. Returns the share of the list they hold and their numbers."""
    A = psi.reshape(1, -1); left = 1; mats = []; numbers = 0
    for i in range(n - 1):
        U, S, Vt = np.linalg.svd(A.reshape(left * 2, -1), full_matrices=False); k = max(1, min(D, int((S > 1e-13 * S[0]).sum())))
        mats.append(U[:, :k].reshape(left, 2, k)); numbers += left * 2 * k; A = S[:k, None] * Vt[:k]; left = k
    mats.append(A.reshape(left, 2, 1)); numbers += left * 2; out = mats[0]
    for m in mats[1:]: out = np.tensordot(out, m, axes=(-1, 0))
    return share(out.reshape(-1), psi), numbers


SIDES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
def tables_need(psi, n, mark=0.99):
    for D in SIDES:
        s, k = tables(psi, n, D)
        if s >= mark: return D, k, s
    return None, None, s
def tables_under(psi, n, P):
    best = None
    for D in SIDES:
        s, k = tables(psi, n, D)
        if k > P or (best and k == best[1]): break
        best = (D, k, s)
    return best


class Block(nn.Module):
    def __init__(s, d, heads):
        super().__init__(); s.n1 = nn.LayerNorm(d); s.att = nn.MultiheadAttention(d, heads, batch_first=True); s.n2 = nn.LayerNorm(d); s.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
    def forward(s, x): y = s.n1(x); x = x + s.att(y, y, y, need_weights=False)[0]; return x + s.ff(s.n2(x))


class Transformer(nn.Module):
    def __init__(s, n, d=16, heads=4, blocks=2, h=32):
        super().__init__(); s.tok = nn.Embedding(2, d); s.pos = nn.Parameter(0.1 * torch.randn(n, d)); s.blocks = nn.ModuleList([Block(d, heads) for _ in range(blocks)]); s.norm = nn.LayerNorm(d)
        s.read = nn.Sequential(nn.Linear(n * d, h), nn.GELU(), nn.Linear(h, 1))
    def forward(s, b):
        x = s.tok(b) + s.pos
        for blk in s.blocks: x = blk(x)
        return s.read(s.norm(x).flatten(1))[:, 0]


class Ordinary(nn.Module):
    def __init__(s, n, h):
        super().__init__(); s.f = nn.Sequential(nn.Linear(n, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
    def forward(s, b): return s.f(2.0 * b.float() - 1.0)[:, 0]


def count(net): return sum(p.numel() for p in net.parameters())
def ordinary_for(n, P):
    """The widest ordinary network with no more weights than P."""
    h = 2
    while (n * (h + 1) + (h + 1) + (h + 1) * (h + 1) + (h + 1) + (h + 1) + 1) <= P: h += 1
    return Ordinary(n, h)


def fit(net, psi, n, seed, steps=STEPS, lr=2e-3, warm=100):
    N = 1 << n; idx = torch.arange(N); bits = ((idx[:, None] >> (n - 1 - torch.arange(n))) & 1); y = torch.tensor(psi * np.sqrt(N), dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=lr); g = torch.Generator().manual_seed(seed)
    for t in range(steps):
        for gp in opt.param_groups: gp['lr'] = lr * min(1.0, (t + 1) / warm) * 0.5 * (1 + np.cos(np.pi * t / steps))
        if N <= BATCH: b, yy = bits, y
        else: j = torch.randint(N, (BATCH,), generator=g); b, yy = bits[j], y[j]
        f = net(b); loss = 1 - (f @ yy) ** 2 / ((f @ f) * (yy @ yy) + 1e-12); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): f = torch.cat([net(bits[i:i + 16384]) for i in range(0, N, 16384)]).double().numpy()
    return share(f, psi)


def both(psi, n, seed, steps=STEPS, ordinary=True):
    torch.manual_seed(seed); a = Transformer(n); P = count(a); t0 = time.time(); sa = fit(a, psi, n, seed, steps); ta = time.time() - t0
    if not ordinary: return sa, P, ta
    torch.manual_seed(seed); o = ordinary_for(n, P); t0 = time.time(); so = fit(o, psi, n, seed, steps); return sa, P, ta, so, count(o), time.time() - t0


def main(practice=False):
    t00 = time.time(); seed = 900 if practice else 48; ok = {}; n = 14; N = 1 << n
    print("ATTENTION AS THE MACHINE'S MEMORY (experiment 48)" + ("   [practice]" if practice else "") + "\n")
    mag, resid = magnets(n)
    states = [("magnets' lowest state", mag), ("line, 1 layer", machine(n, 1, 'line', np.random.default_rng(seed + 1))), ("line, 2 layers", machine(n, 2, 'line', np.random.default_rng(seed + 2))),
              ("line, 4 layers", machine(n, 4, 'line', np.random.default_rng(seed + 4))), ("pairs, 2 layers", machine(n, 2, 'pairs', np.random.default_rng(seed + 12))), ("pairs, 8 layers", machine(n, 8, 'pairs', np.random.default_rng(seed + 18)))]
    whole = max(abs(1 - tables(psi, n, 128)[0]) for _, psi in states); ok['A1'] = whole < 1e-9 and resid < 1e-8
    print(f"TOOLS: tables with no cap give back the six lists within {whole:.1e}; the magnets' state returns from its energy rule within {resid:.1e}.  A1: {'holds' if ok['A1'] else 'FAILS'}")

    print(f"\nSIX STATES AT {n} UNITS (the list is {N:,} numbers). Share of the true state held:\n    state                    transformer   ordinary network   tables, no more numbers       tables that hold 0.99")
    res = {}
    for j, (name, psi) in enumerate(states):
        sa, P, ta, so, Po, to = both(psi, n, seed * 10 + j); D1, k1, s1 = tables_under(psi, n, P); D2, k2, s2 = tables_need(psi, n); res[name] = (sa, so, s1, D2, k2, s2)
        print(f"    {name:<24} {sa:.4f}        {so:.4f}             {s1:.4f} (side {D1}, {k1:,})" + (f"      side {D2}, {k2:,} numbers" if D2 else "      none up to side 128") + f"      [{ta:.0f} s, {to:.0f} s]", flush=True)
    print(f"    the transformer has {P:,} weights, the ordinary network {Po:,}")
    mg = res["magnets' lowest state"]; ok['A2'] = mg[0] >= 0.95 and mg[1] >= 0.95 and mg[4] is not None and mg[4] < 200
    print(f"  A2 (the pattern: both networks 0.95 or more on the magnets; tables hold 0.99 with under 200 numbers): {mg[0]:.4f}, {mg[1]:.4f}; {mg[4]} numbers  {'holds' if ok['A2'] else 'FAILS'}")
    e1 = tables(states[1][1], n, 2); e2 = tables(states[2][1], n, 4); ok['A3'] = abs(1 - e1[0]) < 1e-9 and abs(1 - e2[0]) < 1e-9 and res["line, 1 layer"][0] < 0.9 and res["line, 2 layers"][0] < 0.9
    print(f"  A3 (the light circuit: tables of side 2 and 4 exact; the transformer under 0.9): tables off by {abs(1 - e1[0]):.1e} ({e1[1]} numbers) and {abs(1 - e2[0]):.1e} ({e2[1]} numbers); transformer {res['line, 1 layer'][0]:.4f}, {res['line, 2 layers'][0]:.4f}  {'holds' if ok['A3'] else 'FAILS'}")
    hv = res["pairs, 8 layers"]; ok['A4'] = hv[0] < 0.3 and hv[2] >= 2 * hv[0]
    print(f"  A4 (the heavy case: the transformer under 0.3; equal-size tables at least twice its share): {hv[0]:.4f}, {hv[2]:.4f}  {'holds' if ok['A4'] else 'FAILS'}")
    lead = max(v[0] - v[1] for v in res.values()); ok['A5'] = lead <= 0.05
    print(f"  A5 (attention never ahead of none by more than 0.05): largest lead {lead:+.4f}; ahead on {sum(v[0] > v[1] for v in res.values())} of 6  {'holds' if ok['A5'] else 'FAILS'}")

    print("\nSIZE: the heavy state (random pairs, 8 layers) as the units grow:\n    units   list      transformer's weights   its share")
    sz = {}
    for m in (8, 10, 12):
        psi = machine(m, 8, 'pairs', np.random.default_rng(seed + 18 + m)); sa, P, ta = both(psi, m, seed * 10 + 50 + m, ordinary=False); sz[m] = sa
        print(f"    {m:>3}   {1 << m:>6,}   {P:>8,} ({P / (1 << m):.1f} lists)     {sa:.4f}   [{ta:.0f} s]", flush=True)
    sz[14] = hv[0]; P14 = count(Transformer(14)); print(f"    {14:>3}   {N:>6,}   {P14:>8,} ({P14 / N:.1f} lists)     {sz[14]:.4f}")
    ok['A6'] = sz[8] >= 0.9 and sz[10] >= 0.9 and sz[12] < sz[10] and sz[14] < sz[12]
    print(f"  A6 (0.9 or more at 8 and 10 units; less at 12 than at 10; less at 14 than at 12): {'holds' if ok['A6'] else 'FAILS'}")

    print("\nTHREE TIMES THE TRAINING (4,500 steps), the transformer at 14 units:")
    gains = []
    for j, name in ((1, "line, 1 layer"), (5, "pairs, 8 layers")):
        sa, P, ta = both(states[j][1], n, seed * 10 + j, steps=3 * STEPS, ordinary=False); gains.append((name, res[name][0], sa))
        print(f"    {name:<18} {res[name][0]:.4f} -> {sa:.4f}   [{ta:.0f} s]", flush=True)
    ok['A7'] = all(b - a < 0.2 and b < 0.5 for _, a, b in gains)
    print(f"  A7 (gain under 0.2 on both; both still under 0.5): {'holds' if ok['A7'] else 'FAILS'}")
    print("\n" + "  ".join(f"{k} {'holds' if ok[k] else 'FAILS'}" for k in sorted(ok)) + f"\n{time.time() - t00:.0f} s")


if __name__ == "__main__": main(practice="practice" in sys.argv)
