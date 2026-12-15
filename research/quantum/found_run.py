"""Networks found ready-made (experiment 37).

The person (2026-12-15), after experiment 36 (my own small network: fine on memory, weak on training): "try
finding any prexisting model."

Found (Hugging Face, group `nqs-models`; R. Rende, L. L. Viteritti and co-authors; Communications Physics 7, 260
(2024) and their 'foundation neural-network quantum states'): networks of the same kind, already trained, for
exactly 100 units. Two are read here (found_lib.py says how; their code is not run, their weights are read as data):
  the chain   ising_fnqs: a ring of 100 magnets in a field h; one network for every h from 0.8 to 1.2; 198,288
              numbers; its card: trained on 4 large graphics cards for a few hours. The exact answer is known at
              any size (a formula), so the network can be judged.
  the sheet   j1j2_square_10x10_05: a 10 x 10 sheet of 100 magnets with competing pulls; 434,760 numbers; its card:
              40 large graphics cards for about four days, energy a magnet -0.497505. No exact answer exists.
Nothing here is new to science; nothing ran on a quantum computer; these are answers to one kind of question (the
lowest-energy state of magnets), not a machine that runs any quantum algorithm.

Known before the readings were fixed: the files open, the arrays in them are exactly the ones my re-writing needs
(198,288 and 434,760 numbers), a forward pass takes about 0.12 s for 512 arrangements, and the chain's ready
walkers lie in the file in the order of h (their magnetisation falls along it). No energy of either network had
been computed. F1's small cases were run alone while the tools were written (`found_run.py FOLDER tools`).

Settings, fixed before the run: the chain: for each h the 512 ready walkers nearest to it in the file, 6 sweeps
to settle (12 outside the trained range), then 6 rounds of one sweep and one energy reading (3,072 samples); the
sheet: the first 256 ready walkers, 2 sweeps to settle, 4 rounds (1,024 samples). An error bar is the spread of the
walkers' own means.

Readings, fixed before the run:
  F1  the tools are right, on small cases with the full list: the ring's formula equals the full list at 8, 10 and
      12 magnets; the sampler's local energy on the exact state of 12 magnets, and on the exact state of a 4 x 4
      sheet, equals the exact energy for every walker (to 1e-6).
  F2  the chain of 100 magnets: at h = 0.8, 0.9, 1.0, 1.1 and 1.2 the found network's energy is within 0.5% of the
      exact one, the mark my own network of experiment 36 missed on its chain (7.74% off; 3.65% after 30 minutes).
  F3  one network for a family, and only for it: outside the range it was trained on (h = 0.6 and h = 1.4) it is
      further off than anywhere inside.
  F4  the sheet of 100 magnets: read here, the published weights give the energy a magnet the card states,
      -0.497505, within 0.0005.
Run:  <a Python with jax, flax, safetensors> found_run.py FOLDER_WITH_THE_TWO_DOWNLOADS > out/found_run.out
      (about 40 minutes on 4 cores)
"""
import sys, time, numpy as np
from found_lib import *

def judge(sweep, energy, S, key, settle, rounds, *a):
    """Settle the walkers, then read the energy `rounds` times. Returns (each round's mean, mean, error, share of moves taken)."""
    acc = []
    for _ in range(settle): key, k = jax.random.split(key); S, r = sweep(S, k, *a); acc.append(float(r))
    per = []
    for _ in range(rounds): key, k = jax.random.split(key); S, r = sweep(S, k, *a); acc.append(float(r)); per.append(np.asarray(energy(S, *a)))
    per = np.array(per); m = per.mean(0); return per.mean(1), m.mean(), m.std() / np.sqrt(len(m)), float(np.mean(acc))

def main(folder, tools_only=False):
    t00 = time.time(); key = jax.random.PRNGKey(37); rng = np.random.default_rng(37)
    print("NETWORKS FOUND READY-MADE (experiment 37)\n")
    print("F1  the tools, on small cases where the full list can be stored")
    worst = 0.0
    for n in (8, 10, 12):
        for h in (0.8, 1.0, 1.2): e, _ = lowest(n, [('zz', i, (i + 1) % n, -1.0) for i in range(n)] + [('x', i, -h) for i in range(n)]); worst = max(worst, abs(e - ring_exact(n, h)))
    print(f"    the ring's formula against the full list at 8, 10, 12 magnets and h = 0.8, 1.0, 1.2: largest difference {worst:.1e}")
    n = 12; h = 1.0; e, v = lowest(n, [('zz', i, (i + 1) % n, -1.0) for i in range(n)] + [('x', i, -h) for i in range(n)]); tab = table_log(v * np.sign(v[0]), n)
    sw, en = chain_tools(lambda S, h: tab(S).real, n); S = jnp.asarray(rng.choice([-1.0, 1.0], size=(64, n))); key, k = jax.random.split(key); S, _ = sw(S, k, h)
    d1 = float(np.abs(np.asarray(en(S, h)) - e).max()); print(f"    the ring's sampler on the exact state of 12 magnets: every walker's local energy within {d1:.1e} of the exact {e:.6f}")
    s = 4; bonds = sheet_bonds(s, 0.5); e, v = lowest(s * s, [('dot', int(i), int(j), float(g)) for i, j, g in zip(*bonds)]); tab = table_log(v, s * s)
    sw, en = sheet_tools(tab, bonds, s * s); S = np.array([rng.permutation(np.repeat([1.0, -1.0], s * s // 2)) for _ in range(400)]); keep = np.abs(v[((S > 0) * (1 << np.arange(s * s))).sum(1)]) > 1e-6
    S = jnp.asarray(S[keep][:64]); d2 = float(np.abs(np.asarray(en(S)) - e).max())
    print(f"    the sheet's sampler on the exact state of a 4 x 4 sheet: every walker's local energy within {d2:.1e} of the exact {e:.6f} ({e / (4 * s * s):.6f} a magnet)")
    ok1 = worst < 1e-6 and d1 < 1e-6 and d2 < 1e-6; print(f"    F1 {'holds' if ok1 else 'FAILS'}\n")
    if tools_only: return

    w, sp = load(folder + "/ising_fnqs"); n = 100; sweep, energy = chain_tools(lambda S, h: chain_log(w, S, h), n)
    print(f"F2, F3  the chain: a ring of {n} magnets; the found network stores {count(w):,} numbers (the list: 2^100 = {2.0 ** 100:.2e})")
    print(f"    {'h':>5} {'':>10} | {'exact energy':>13} {'the network':>13} {'+-':>8} | {'off by':>9} {'+-':>8} | rounds (energy a magnet)")
    off = {}
    for h in (0.8, 0.9, 1.0, 1.1, 1.2, 0.6, 1.4):
        t0 = time.time(); inside = 0.8 <= h <= 1.2; c = int(np.clip(round((h - 0.8) / 0.4 * len(sp)), 256, len(sp) - 256)); S = jnp.asarray(sp[c - 256:c + 256])
        key, k = jax.random.split(key); per, m, se, acc = judge(sweep, energy, S, k, 6 if inside else 12, 6, h); ex = ring_exact(n, h); off[h] = (m - ex) / abs(ex)
        print(f"    {h:>5.1f} {'trained' if inside else 'NOT trained':>10} | {ex:>13.5f} {m:>13.5f} {se:>8.5f} | {100 * off[h]:>+8.4f}% {100 * se / abs(ex):>7.4f}% | " + " ".join(f"{x / n:.5f}" for x in per) + f"   [{time.time() - t0:.0f} s]", flush=True)
    ins = [abs(off[h]) for h in (0.8, 0.9, 1.0, 1.1, 1.2)]; ok2 = max(ins) < 0.005; ok3 = min(abs(off[0.6]), abs(off[1.4])) > max(ins)
    print(f"    inside the trained range the largest miss is {100 * max(ins):.4f}%; outside it {100 * abs(off[0.6]):.4f}% (h = 0.6) and {100 * abs(off[1.4]):.4f}% (h = 1.4)")
    print(f"    F2 {'holds' if ok2 else 'FAILS'}   F3 {'holds' if ok3 else 'FAILS'}\n")

    w2, sp2 = load(folder + "/j1j2_square_10x10_05"); bonds = sheet_bonds(10, 0.5); sweep, energy = sheet_tools(lambda S: sheet_log(w2, S), bonds, 100); t0 = time.time()
    key, k = jax.random.split(key); per, m, se, acc = judge(sweep, energy, jnp.asarray(sp2[:256]), k, 2, 4); e, se = m.real / 400, se / 400
    print(f"F4  the sheet: 10 x 10 magnets with competing pulls; the found network stores {count(w2):,} numbers")
    print(f"    energy a magnet, read here from 1,024 samples: {e:.6f} +- {se:.6f}; the card states -0.497505; difference {e + 0.497505:+.6f}   [{time.time() - t0:.0f} s]")
    print("    rounds: " + " ".join(f"{x.real / 400:.6f}" for x in per) + f"   (imaginary part of the mean {m.imag / 400:+.1e})")
    ok4 = abs(e + 0.497505) < 0.0005; print(f"    F4 {'holds' if ok4 else 'FAILS'}\n")
    print("Reading: " + ", ".join(f"F{i + 1} {'holds' if ok else 'FAILS'}" for i, ok in enumerate((ok1, ok2, ok3, ok4))) + f".   [{time.time() - t00:.0f} s]")

if __name__ == '__main__': main(sys.argv[1], tools_only=len(sys.argv) > 2 and sys.argv[2] == 'tools')
