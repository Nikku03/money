"""The surfaces of experiment 29 as a page to turn and zoom.

The person (2026-12-13), after the picture of experiment 29: "but make the graph bigger. so we can even xoom in."

Builds var/quantum_surfaces/ (outside git) for publishing as an artifact page: index.html from surf_page.html, and
one data file a surface and size under data/. Two sizes: 14 units (128 x 128 = 16,384 points) and 16 units
(256 x 256 = 65,536). Nothing new is declared or tested: the surfaces are experiment 29's, made at these sizes,
and 'waves' and 'roughness' are its two measures (surf_run.py). A height is the surface's number over its
tallest point, in thousandths. The heavily linked line has 108 layers at both sizes.

Run:  python surf_page.py
"""
import json, os, numpy as np
from shape_run import oklab_L
from surf_run import fields, surface, waves, rough

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'var', 'quantum_surfaces')
KEYS = {'like the picture': 'like', 'particle': 'particle', 'magnets': 'magnets', 'search': 'search', 'line, 108 layers': 'linked', 'sorted': 'sorted'}
LIGHT = ['#0e3d7e', '#257de0', '#9dc8f7', '#efefef', '#f6b3b0', '#dc3c3d', '#7d1418']
DARK = ['#b6d5f8', '#338ced', '#1d4f8c', '#383838', '#8a2a2c', '#eb6263', '#f8c1bf']

def main():
    # the height scale must run one way on each arm: darker to the ends on a light page, lighter to the ends on a dark one
    L = oklab_L(LIGHT); assert all(L[i] < L[i + 1] for i in range(3)) and all(L[i] > L[i + 1] for i in range(3, 6)), L
    D = oklab_L(DARK); assert all(D[i] > D[i + 1] for i in range(3)) and all(D[i] < D[i + 1] for i in range(3, 6)), D
    os.makedirs(os.path.join(OUT, 'data'), exist_ok=True); meta = {'sizes': {}}; page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'surf_page.html')).read()
    for c in LIGHT + DARK: assert c in page, c
    for n in (14, 16):
        fs, (w, k, ch) = fields(n, 108); side = 1 << (n // 2); meta['sizes'][n] = {'side': side, 'points': 1 << n, 'search_rounds': k, 'surfaces': {}}
        for name, psi, _ in fs:
            if name not in KEYS: continue
            Z = surface(psi, n); a, b, _e = waves(Z); q = np.rint(Z / np.abs(Z).max() * 1000).astype(int); key = KEYS[name]
            meta['sizes'][n]['surfaces'][key] = {'waves99': a, 'waves999': b, 'rough': round(rough(Z), 4)}
            path = os.path.join(OUT, 'data', f'{key}-{n}.json'); open(path, 'w').write('[\n' + ',\n'.join('[' + ','.join(map(str, row)) + ']' for row in q.tolist()) + '\n]\n')
            print(f"{n} units  {key:<9} waves for 99%: {a:>7,} of {1 << n:,}   roughness {rough(Z):.4f}   {os.path.getsize(path) / 1024:.0f} KB")
    assert page.count('__META__') == 1; open(os.path.join(OUT, 'index.html'), 'w').write(page.replace('__META__', json.dumps(meta)))
    print(f"\nPage written to {os.path.normpath(OUT)}")
if __name__ == '__main__': main()
