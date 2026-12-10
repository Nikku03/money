"""Experiment 6: sweep training with tables that find their own size.
Digits: settings chosen on the validation split (4-state neurons, tables up to 16, penalty 1, 3 sweeps);
the others are printed for comparison. 1,297 to learn from, 500 unseen, 3 starts.
Parity: declared pass mark: unseen accuracy near 100% at 64 bits (it was 50% with gradient training)."""
from sweep_lib import *; from sklearn.datasets import load_digits; import torch
from brain_lib import mlp, fit, count
D = load_digits(); p = np.random.default_rng(0).permutation(len(D.data)); X = D.data[p] / 16; y = D.target[p]; Y = np.eye(10)[y]
tr, te = slice(0, 1297), slice(1297, 1797)
print("digits: design, tables up to     numbers   learned   unseen (3 starts)      mean   table sizes found")
for d, chi, lam in ((4, 16, 1), (2, 16, 1), (4, 8, 1), (2, 8, 10)):
    P = feats(X, d); res = []
    for seed in range(3):
        h = sweep_fit(P[tr], Y[tr], [(P[te], y[te])], chi, lam, sweeps=3, seed=seed)[-1]; res.append(h)
    a = np.array([h[0] for h in res]); s = res[0][1]
    print(f"{'E 4-state' if d == 4 else 'C 2-state'} + sweep, up to {chi:2d}       {res[0][2]:6d}    {a[:,0].mean():.3f}    {np.round(a[:,1],3)}   {a[:,1].mean():.3f}   {s}", flush=True)
Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y); res = []
for seed in range(3):
    torch.manual_seed(seed); m = mlp(64, 400, 10); res.append(fit(m, Xt[tr], yt[tr], [(Xt[tr], yt[tr]), (Xt[te], yt[te])], 80, .01, seed=seed))
a = np.array(res); print(f"ordinary network, 400 hidden     {count(m):6d}    {a[:,0].mean():.3f}    {np.round(a[:,1],3)}   {a[:,1].mean():.3f}", flush=True)

print("\nparity of n bits, sweep training (4,000 to learn from, 2,000 unseen), unseen accuracy after each half-sweep")
r = np.random.default_rng(1)
for n in (8, 16, 32, 64):
    Xp = r.integers(0, 2, (6000, n)).astype(float); yp = (Xp.sum(1) % 2).astype(int); Yp = np.eye(2)[yp]; a, b = slice(0, 4000), slice(4000, 6000)
    for d in (4, 2):
        P = feats(Xp, d)
        for lam in (1e-3, 1):
            h = sweep_fit(P[a], Yp[a], [(P[b], yp[b])], 4, lam, sweeps=3)
            print(f"n={n:2d} {'E 4-state' if d == 4 else 'C 2-state'} penalty {lam:g}: {[round(x[0][1], 3) for x in h]}  sizes {min(h[-1][1])}-{max(h[-1][1])}", flush=True)
