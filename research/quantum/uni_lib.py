"""A calculator that is told the problem (experiment 38): the parts for the found network.

The found network `ising_disorder_fnqs` (Hugging Face, the group `nqs-models`; R. Rende, L. L. Viteritti and
co-authors, 'foundation neural-network quantum states', Nature Communications 16, 7213 (2025)): a ring of 32
magnets,
        H = - (1/e) sum s_i s_(i+1)  -  h0 sum g_i (flip of i)          (Pauli form),
where every magnet has its OWN field: g_i is drawn between 0 and 1. The network is shown the arrangement AND the 32
numbers g, so one network answers every such problem. The revision read here is h0 = 1.0 (326,124 numbers; its card:
trained on 2,000 draws of g, on 4 large graphics cards for about two hours).

As in experiment 37 the published code is NOT run. The network is written again below from its published
description, and only its published weights (model.safetensors) are read, as data.

Needs jax and safetensors; not part of the repo's own environment.
"""
import numpy as np, jax, jax.numpy as jnp
from found_lib import dense, norm, lncosh, block, count, lowest, table_log, ring_exact

LINK = 1.0 / np.e                                                # the links' strength the network was trained with

def load_weights(folder):
    from safetensors.numpy import load_file
    return {k[len("params."):]: jnp.asarray(v) for k, v in load_file(f"{folder}/model.safetensors").items()}
def many_log(w, S, g, layers=6, heads=12, b=4):
    """ising_disorder_fnqs: the log of the number of each arrangement in S (rows of +-1), TOLD the problem g (one
    number a magnet). Arrangement and problem are cut into the same patches of 4 and read by the same first layer."""
    e = lambda x: dense(w, "patches_and_embed.embed", x.reshape(x.shape[0], -1, b))
    x = jnp.concatenate([e(S), e(jnp.broadcast_to(g, S.shape))], -1)
    for l in range(layers): x = block(w, f"encoder.layers_{l}", x, w[f"encoder.layers_{l}.attn.J"], heads, jax.nn.gelu)
    z = norm(w, "output.out_layer_norm", x.sum(1)); return lncosh(norm(w, "output.norm0", dense(w, "output.output_layer0", z))).sum(-1)

def ring_tools(logpsi, n):
    """For a ring of n magnets, H = - sum J_i s_i s_(i+1) - sum f_i (flip of i). logpsi(S, told) gives the log
    numbers of a network that is told `told`. Returns sweep(S, key, told): n single flips proposed to every walker;
    energy(S, told, J, f): each walker's local energy for the problem with links J and fields f (one number each)."""
    def step(carry, key):
        S, L, told = carry; k1, k2 = jax.random.split(key); B = S.shape[0]
        T = S * (1 - 2 * jax.nn.one_hot(jax.random.randint(k1, (B,), 0, n), n, dtype=S.dtype)); LT = logpsi(T, told)
        acc = jnp.log(jax.random.uniform(k2, (B,))) < 2 * (LT - L).real
        return (jnp.where(acc[:, None], T, S), jnp.where(acc, LT, L), told), acc.mean()
    @jax.jit
    def sweep(S, key, told): (S, _, _), a = jax.lax.scan(step, (S, logpsi(S, told), told), jax.random.split(key, n)); return S, a.mean()
    @jax.jit
    def energy(S, told, J, f):
        L = logpsi(S, told); R = jax.lax.map(lambda i: jnp.exp(logpsi(S.at[:, i].set(-S[:, i]), told) - L), jnp.arange(n))
        return -(J * S * jnp.roll(S, -1, axis=1)).sum(1) - (f[:, None] * R).sum(0)
    return sweep, energy

def ring_any(J, f):
    """The exact lowest energy of the ring with link J_i between magnets i and i+1 and field f_i on magnet i (all
    positive; an even number of magnets): the magnets written as free fermions (Lieb, Schultz and Mattis 1961;
    Pfeuty 1970), which costs a table of n x n numbers instead of the list of 2^n."""
    J, f = np.asarray(J, float), np.asarray(f, float); n = len(f); A = np.diag(f)
    for i in range(n): A[i, (i + 1) % n] += J[i] if i < n - 1 else -J[i]
    return float(-np.linalg.svd(A, compute_uv=False).sum())
def ring_terms(J, f): n = len(f); return [('zz', i, (i + 1) % n, -float(J[i])) for i in range(n)] + [('x', i, -float(f[i])) for i in range(n)]
