import numpy as np, qnn_lib as q
X = np.array([[(i >> k) & 1 for k in range(4)] for i in range(16)], float)
y = 1 - 2 * (X.sum(1) % 2)
for L in (1, 2, 3):
    res = []
    for seed in range(5):
        q.rng = np.random.default_rng(seed)
        th = q.train_q(X, y, 4, L, steps=150)
        res.append(float(q.acc(q.circuit(th, X, 4, L), y)))
    print(f"parity-4 quantum, {L} layer(s), {L*8} angles, 5 starts: {res}")
