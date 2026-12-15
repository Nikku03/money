"""Networks found ready-made (experiment 37): the parts.

Two networks of the kind of experiment 36 that others trained and published (Hugging Face, the group
`nqs-models`; R. Rende, L. L. Viteritti and co-authors):
  ising_fnqs             a chain of 100 magnets in a field h (periodic), ONE network for every h from 0.8 to 1.2
                         ('foundation neural-network quantum state'), 198,288 numbers;
  j1j2_square_10x10_05   a 10 x 10 sheet of 100 magnets with competing pulls (the J1-J2 model at J2/J1 = 0.5),
                         434,760 numbers.
Their published code is NOT run here. The two networks are written again below from their published description
(small 'vision transformers': the magnets cut into patches of 4, a few layers that mix the patches with fixed
position weights, and a last layer that turns the result into the arrangement's number), and only their published
weights (model.safetensors) and ready walkers (spins) are read, as data. A check that the re-writing is right:
the numbers it needs are exactly the arrays in the files, and it reproduces the energies the authors state.

Needs jax, safetensors and flax (only to open the walkers' file); not part of the repo's own environment.
"""
import numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

def load(folder):
    """The published weights and the authors' ready walkers, as plain arrays."""
    from safetensors.numpy import load_file
    from flax.serialization import msgpack_restore
    w = {k[len("params."):]: jnp.asarray(v) for k, v in load_file(f"{folder}/model.safetensors").items()}
    return w, np.asarray(msgpack_restore(open(f"{folder}/spins", "rb").read()))
def count(w): return int(sum(v.size for v in w.values()))

def dense(w, name, x): return x @ w[name + ".kernel"] + w[name + ".bias"]
def norm(w, name, x): m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True); return (x - m) / jnp.sqrt(v + 1e-6) * w[name + ".scale"] + w[name + ".bias"]
def lncosh(x): x = x * jnp.where(x.real < 0, -1.0, 1.0); return x + jnp.log1p(jnp.exp(-2.0 * x)) - jnp.log(2.0)
def mix1d(J): return jnp.stack([jnp.roll(J, i, axis=-1) for i in range(J.shape[1])], axis=1)          # position weights, the same for every patch along a ring
def mix2d(J):
    h, L = J.shape; s = int(round(L ** 0.5)); G = J.reshape(h, s, s)
    return jnp.stack([jnp.roll(jnp.roll(G, i, axis=-2), j, axis=-1).reshape(h, L) for i in range(s) for j in range(s)], axis=1)
def block(w, name, x, Jm, heads, act):
    y = dense(w, name + ".attn.v", norm(w, name + ".layer_norm_1", x)); B, L, d = y.shape
    y = jnp.matmul(Jm, y.reshape(B, L, heads, d // heads).transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3).reshape(B, L, d)
    x = x + dense(w, name + ".attn.W", y)
    return x + dense(w, name + ".ff.layers_2", act(dense(w, name + ".ff.layers_0", norm(w, name + ".layer_norm_2", x))))
def chain_log(w, S, h, layers=6, heads=12, b=4):
    """ising_fnqs: the log of the number of each arrangement in S (rows of +-1), at field h."""
    B = S.shape[0]; x = S.reshape(B, -1, b); x = dense(w, "embed", jnp.concatenate([x, jnp.full((B, x.shape[1], 1), h, dtype=S.dtype)], -1))
    for l in range(layers): x = block(w, f"encoder.layers_{l}", x, mix1d(w[f"encoder.layers_{l}.attn.J"]), heads, jax.nn.relu)
    z = norm(w, "output.out_layer_norm", x.sum(1)); return lncosh(norm(w, "output.norm0", dense(w, "output.output_layer0", z))).sum(-1)
def sheet_log(w, S, layers=8, heads=12, b=2):
    """j1j2_square_10x10_05: the (complex) log of the number of each arrangement in S; the sheet is read row by row."""
    B = S.shape[0]; s = int(round((S.shape[1] // b ** 2) ** 0.5)); x = dense(w, "patches_and_embed.embed", S.reshape(B, s, b, s, b).transpose(0, 1, 3, 2, 4).reshape(B, s * s, b * b))
    for l in range(layers): x = block(w, f"encoder.layers_{l}", x, mix2d(w[f"encoder.layers_{l}.attn.J"]), heads, jax.nn.gelu)
    z = norm(w, "output.out_layer_norm", x.sum(1))
    return lncosh(norm(w, "output.norm2", dense(w, "output.output_layer0", z)) + 1j * norm(w, "output.norm3", dense(w, "output.output_layer1", z))).sum(-1)

def chain_tools(logpsi, n):
    """For a ring of n magnets, H = - sum s_i s_(i+1) - h sum (flip of i)  (Pauli form). logpsi(S, h) gives the log
    numbers. Returns sweep(S, key, h): n single flips proposed to every walker (Metropolis); energy(S, h): each
    walker's local energy."""
    def step(carry, key):
        S, L, h = carry; k1, k2 = jax.random.split(key); B = S.shape[0]
        T = S * (1 - 2 * jax.nn.one_hot(jax.random.randint(k1, (B,), 0, n), n, dtype=S.dtype)); LT = logpsi(T, h)
        acc = jnp.log(jax.random.uniform(k2, (B,))) < 2 * (LT - L).real
        return (jnp.where(acc[:, None], T, S), jnp.where(acc, LT, L), h), acc.mean()
    @jax.jit
    def sweep(S, key, h): (S, _, _), a = jax.lax.scan(step, (S, logpsi(S, h), h), jax.random.split(key, n)); return S, a.mean()
    @jax.jit
    def energy(S, h):
        L = logpsi(S, h); R = jax.lax.map(lambda i: jnp.exp(logpsi(S.at[:, i].set(-S[:, i]), h) - L), jnp.arange(n))
        return -(S * jnp.roll(S, -1, axis=1)).sum(1) - h * R.sum(0)
    return sweep, energy
def sheet_bonds(s, J2):
    """Pairs of a periodic s x s sheet read row by row: neighbours (pull 1) and diagonal neighbours (pull J2)."""
    at = lambda r, c: (r % s) * s + (c % s); bi, bj, J = [], [], []
    for r in range(s):
        for c in range(s):
            for (dr, dc, g) in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, J2), (1, -1, J2)): bi.append(at(r, c)); bj.append(at(r + dr, c + dc)); J.append(g)
    return np.array(bi), np.array(bj), np.array(J)
def sheet_tools(logpsi, bonds, n):
    """H = sum over pairs of J * (sigma_i . sigma_j)  (Pauli form; divide by 4 n for the energy a magnet in spin
    units). logpsi(S) gives the log numbers. Returns sweep(S, key): n exchanges of an unlike pair proposed to every
    walker; energy(S): each walker's local energy (complex)."""
    bi, bj, J = (jnp.asarray(b) for b in bonds); nb = len(J)
    def swap(S, i, j): return S + (jnp.take_along_axis(S, j[:, None], 1) - jnp.take_along_axis(S, i[:, None], 1)) * (jax.nn.one_hot(i, n, dtype=S.dtype) - jax.nn.one_hot(j, n, dtype=S.dtype))
    def step(carry, key):
        S, L = carry; k1, k2 = jax.random.split(key); B = S.shape[0]; b = jax.random.randint(k1, (B,), 0, nb); i, j = bi[b], bj[b]
        T = swap(S, i, j); LT = logpsi(T); unlike = jnp.take_along_axis(S, i[:, None], 1)[:, 0] != jnp.take_along_axis(S, j[:, None], 1)[:, 0]
        acc = unlike & (jnp.log(jax.random.uniform(k2, (B,))) < 2 * (LT - L).real)
        return (jnp.where(acc[:, None], T, S), jnp.where(acc, LT, L)), acc.mean()
    @jax.jit
    def sweep(S, key): (S, _), a = jax.lax.scan(step, (S, logpsi(S)), jax.random.split(key, n)); return S, a.mean()
    @jax.jit
    def energy(S):
        L = logpsi(S)
        def one(b):
            i, j, g = b; si, sj = S[:, i], S[:, j]; T = S.at[:, i].set(sj).at[:, j].set(si)
            return g * (si * sj + 2.0 * (si != sj) * jnp.exp(logpsi(T) - L))
        return jax.lax.map(one, (bi, bj, J)).sum(0)
    return sweep, energy

def ring_exact(n, h):
    """The exact lowest energy of the ring of n magnets at field h (the known free-fermion formula)."""
    k = (2 * np.arange(n) + 1) * np.pi / n; return float(-np.sqrt(1 + h * h - 2 * h * np.cos(k)).sum())
def lowest(n, terms):
    """Lowest energy and state of a small system by the full list. terms: ('zz', i, j, g), ('x', i, g), ('dot', i, j, g)."""
    import scipy.sparse as sp, scipy.sparse.linalg as sla
    N = 1 << n; idx = np.arange(N); bit = lambda i: ((idx >> i) & 1) * 2 - 1; rows, cols, vals = [], [], []; diag = np.zeros(N)
    for t in terms:
        if t[0] == 'zz': diag += t[3] * bit(t[1]) * bit(t[2])
        elif t[0] == 'x': rows.append(idx ^ (1 << t[1])); cols.append(idx); vals.append(np.full(N, float(t[2])))
        else:
            _, i, j, g = t; diag += g * bit(i) * bit(j); un = idx[bit(i) != bit(j)]; rows.append(un ^ (1 << i) ^ (1 << j)); cols.append(un); vals.append(np.full(len(un), 2.0 * g))
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N)) + sp.diags(diag)
    e, v = sla.eigsh(H, k=1, which='SA', tol=1e-12); return float(e[0]), v[:, 0]
def table_log(v, n):
    """A small system's exact state as a 'network': the log number of an arrangement looked up in the list."""
    tab = jnp.log(jnp.asarray(v).astype(complex)); pw = jnp.asarray(1 << np.arange(n))
    return lambda S: tab[((S > 0) * pw).sum(-1)]
