# choosing the settings on a validation split only (the 500 test digits are not loaded into any score here)
from sweep_lib import *; from sklearn.datasets import load_digits; import time
D = load_digits(); p = np.random.default_rng(0).permutation(len(D.data)); X = D.data[p] / 16; y = D.target[p]; Y = np.eye(10)[y]
tr, va = slice(0, 1097), slice(1097, 1297)
for d in (4, 2):
    P = feats(X, d)
    for chi in (4, 8, 16):
        for lam in (1e-3, 1e-2, 1e-1):
            t = time.time(); h = sweep_fit(P[tr], Y[tr], [(P[va], y[va])], chi, lam, sweeps=2)
            print(f"d={d} chi={chi:2d} lam={lam:g}: validation by half-sweep {[round(a[0][1], 3) for a in h]}  learned {h[-1][0][0]:.3f}  numbers {h[-1][2]}  {time.time()-t:.0f}s", flush=True)
