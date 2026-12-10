# setting the learning rate on a validation split only (the test split is not touched here)
import sys; from brain_lib import *; from sklearn.datasets import load_digits
D = load_digits(); r = np.random.default_rng(0); p = r.permutation(len(D.data))
X = torch.tensor(D.data[p] / 16, dtype=torch.float32); y = torch.tensor(D.target[p])
tr, va = slice(0, 1097), slice(1097, 1297)
for lr in (0.003, 0.01, 0.03):
    out = []
    for name, mk, d in (("B", lambda: Private(32, 4, 10), 4), ("C4", lambda: Tables(64, 2, 4, 10), 2), ("E4", lambda: Tables(32, 4, 4, 10), 4), ("MLP", lambda: mlp(64, 32, 10), 0)):
        torch.manual_seed(0); m = mk(); f = (lambda Z: feat(Z, d)) if d else (lambda Z: Z)
        out.append(f"{name} {fit(m, f(X[tr]), y[tr], [(f(X[va]), y[va])], 40, lr)[0]:.3f}")
    print(lr, out, flush=True)
