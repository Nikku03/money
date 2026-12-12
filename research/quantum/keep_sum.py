"""Experiment 15: the declared measures, read from the outputs (out/keep_*.out). Nitrogen at table size 32 is read
from out/keep_n2s_32.out (the first pass stopped in its third start on a numerical-library failure)."""
import json, glob, numpy as np
rows = {}
for f in ('out/keep_n2s_b.out', 'out/keep_n2s_32.out', 'out/keep_h2os.out', 'out/keep_h12.out'):
    for line in open(f):
        if line.startswith('RESULT '): r = json.loads(line[7:]); rows[(r['case'], r['M'])] = r
sets = ('reorder', 'keep', 'parity', 'sym', 'all'); gains = {k: [] for k in sets}
print("error against the exact energy (lowest of the starts) and gain = plain error / error")
for (case, M), r in sorted(rows.items()):
    counted = r['plain'] > 1e-7; line = f"  {case:5s} table {M:3d}: plain {r['plain']:.3e}"
    for k in sets:
        if k in r:
            g = r['plain'] / max(abs(r[k]), 1e-9); line += f"   {k} {abs(r[k]):.2e} ({g:.2f}x)"
            if counted: gains[k].append(g)
    print(line + ("" if counted else "   (not counted: plain error under 1e-7)"))
gm = {k: float(np.exp(np.mean(np.log(v)))) for k, v in gains.items() if v}
print("average gain (geometric mean): " + ", ".join(f"{k} {gm[k]:.2f}x over {len(gains[k])} cases" for k in sets if k in gm))
for k in ('keep', 'parity', 'sym'):
    both = [(a, b) for a, b in zip(gains[k], gains['all'][:len(gains[k])])]
    if k == 'sym': idx = [i for i, key in enumerate(sorted(x for x in rows if rows[x]['plain'] > 1e-7)) if 'sym' in rows[key]]; al = [gains['all'][i] for i in idx]
    else: al = gains['all']
    share = np.log(gm[k]) / np.log(float(np.exp(np.mean(np.log(al))))); print(f"share of the gain kept by '{k}': {share:.2f}   ({'keeps the gain' if share >= .5 else 'gives it up' if share <= .25 else 'partial'})")
print(f"the program reproduces the trick (all 20 kinds gain 2x or more on average): {gm['all'] >= 2}")
