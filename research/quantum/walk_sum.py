"""Experiment 16: the declared measures of the walker runs, read from out/walk_<case>.out."""
import json, os, numpy as np
BLOCK = {'h2o': (9717, 64, 0.00023), 'n2': (48904, 128, 0.00052)}; FULL = {}
for case in ('h2os', 'n2s', 'h2o', 'n2'):
    f = f'out/walk_{case}.out'
    if not os.path.exists(f): continue
    rows = {}; head = open(f).readline().strip(); print(head)
    for line in open(f):
        if line.startswith('RESULT '): r = json.loads(line[7:]); rows.setdefault((r['target'], r['mode']), []).append(r)
    meets = {}
    for (tg, md), rs in sorted(rows.items(), key=lambda x: (x[0][0], ['off', 'on', 'on+'].index(x[0][1]))):
        good = [r for r in rs if 'E' in r]
        if len(good) < len(rs) or not good: print(f"   {tg:7d} walkers  {md:3s}: {len(rs) - len(good)} of {len(rs)} starts gave no reading"); meets[(tg, md)] = False; continue
        e = np.array([r['E'] - r['exact'] for r in good]); ok = abs(e.mean()) < 1e-3 and np.abs(e).max() < 2e-3; meets[(tg, md)] = (ok, max(r['lit'] for r in good))
        print(f"   {tg:7d} walkers  {md:3s}: mean error {e.mean():+.5f}, largest {np.abs(e).max():.5f} ({len(e)} starts)   lit {max(r['lit'] for r in good):7,d}   signal {np.mean([r['signal'] for r in good]):.2f}   R1 {'holds' if ok else 'fails'}")
    top = max(t for t, _ in rows); on = any(meets.get((top, m), (False,))[0] for m in ('on', 'on+') if meets.get((top, m))); off = meets.get((top, 'off'))
    if off is not None: print(f"   R2 (cancelling is what does it, at {top:,} walkers): {'holds' if on and not (off and off[0]) else 'fails'}")
    if case in BLOCK:
        fits = sorted(v[1] for v in meets.values() if v and v[0]); nb, tb, eb = BLOCK[case]
        print(f"   R3 (no tables pays): fewest lit arrangements in a setting that meets R1: {fits[0] if fits else 'none'}; block machine {nb:,} numbers (table {tb}, error {eb})  ->  {'pays' if fits and fits[0] < nb else 'does not pay'}")
