"""Experiment 5: train the designs as brains on 64 inputs (full list: 2^64 = 1.8e19 numbers per class).
Task 1: handwritten digits 8x8 (10 classes), 1,297 to learn from, 500 unseen. Settings fixed on a validation
split beforehand: 80 epochs, learning rate 0.003 (neuron designs) and 0.01 (ordinary networks), 3 starts.
Task 2 (a probe): parity of n bits, 4,000 to learn from, 2,000 unseen, 60 epochs, 2 starts.
Measure: accuracy on the unseen set, every start printed."""
from brain_lib import *; from sklearn.datasets import load_digits
D = load_digits(); r = np.random.default_rng(0); p = r.permutation(len(D.data))
X = torch.tensor(D.data[p] / 16, dtype=torch.float32); y = torch.tensor(D.target[p]); tr, te = slice(0, 1297), slice(1297, 1797)
designs = [("ordinary: straight-line model", lambda: torch.nn.Linear(64, 10), 0, .01),
           ("ordinary network, 32 hidden", lambda: mlp(64, 32, 10), 0, .01),
           ("ordinary network, 110 hidden", lambda: mlp(64, 110, 10), 0, .01),
           ("A 2-state, private", lambda: Private(64, 2, 10), 2, .003),
           ("B 4-state, private", lambda: Private(32, 4, 10), 4, .003),
           ("C 2-state + table 4", lambda: Tables(64, 2, 4, 10), 2, .003),
           ("E 4-state + table 4", lambda: Tables(32, 4, 4, 10), 4, .003),
           ("C 2-state + table 8", lambda: Tables(64, 2, 8, 10), 2, .003),
           ("E 4-state + table 8", lambda: Tables(32, 4, 8, 10), 4, .003)]
print("digits, 64 inputs                 numbers   learned set   unseen set (3 starts)        mean")
for name, mk, d, lr in designs:
    f = (lambda Z: feat(Z, d)) if d else (lambda Z: Z); res = []
    for seed in range(3):
        torch.manual_seed(seed); m = mk(); res.append(fit(m, f(X[tr]), y[tr], [(f(X[tr]), y[tr]), (f(X[te]), y[te])], 80, lr, seed=seed))
    res = np.array(res)
    print(f"{name:32s} {count(m):6d}     {res[:,0].mean():.3f}        {np.round(res[:,1],3)}   {res[:,1].mean():.3f}", flush=True)

print("\nparity of n bits                  numbers   unseen set (2 starts)")
g = torch.Generator().manual_seed(1)
for n in (16, 32, 64):
    Xp = torch.randint(0, 2, (6000, n), generator=g).float(); yp = (Xp.sum(1) % 2).long(); a, b = slice(0, 4000), slice(4000, 6000)
    for name, mk, d, lr in (("ordinary network, 64 hidden", lambda: mlp(n, 64, 2), 0, .01),
                            ("C 2-state + table 2", lambda: Tables(n, 2, 2, 2), 2, .003),
                            ("E 4-state + table 2", lambda: Tables(n // 2, 4, 2, 2), 4, .003)):
        f = (lambda Z: feat(Z, d)) if d else (lambda Z: Z); res = []
        for seed in range(2):
            torch.manual_seed(seed); m = mk(); res.append(fit(m, f(Xp[a]), yp[a], [(f(Xp[b]), yp[b])], 60, lr, seed=seed)[0])
        print(f"n={n:2d} {name:27s} {count(m):6d}     {np.round(res,3)}", flush=True)
