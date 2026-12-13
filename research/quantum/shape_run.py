"""Shapes (experiment 28).

The person (2026-12-13): "what if instead of storing the numbers, we map out a field graph, in 3d, and each
number instead of being a number is stored as graph shape?"

The list of a machine with n units has 2^n numbers. Fold it into a box: a third of the units count along each
side, so 18 units make a field of 64 x 64 x 64 points, and the number at each point is the height of the field
there. The folding loses and gains nothing: it is the same list.
'Storing the shape' means describing the field in pieces in place of point by point. Six descriptions, each
exact when every piece is kept:
   peaks          the points one by one, largest first (the list itself, sorted)
   flat + peaks   one level for the whole field, then the points that stand out from it
   waves          smooth waves of every length along each side (cosine waves)
   boxes          the average of the field, then corrections on boxes of every size (Haar)
   unit waves     plus/minus patterns over the units (every unit mixed once)
   cut in two     a sum of (pattern on the first half of the units) x (pattern on the second half)
A description is short when a few pieces carry nearly everything. For every field and description: how many
pieces hold 99% of the state, and 99.9% (what is left out is 1%, or 0.1%, of the sum of squares). A piece is a
place and a value, two numbers to store. For the cut a piece is a pattern on each half, and it is counted in
numbers: pieces x 2 x 2^(n/2).

Four fields:
   search    the search on 18 units halfway (201 rounds: the marked item's chance is one half)
   water     small water's lowest-energy state (14 units: a field of 16 x 32 x 32)
   magnets   the lowest-energy state of a chain of 18 magnets: neighbours linked, against a sideways pull of the
             same strength
   general   18 units on a line after 18 layers of turns and links (experiment 24's line)

Readings, fixed before the run:
  F1  every description is exact with all its pieces: there and back gives the field again (1e-10).
  F2  the search's field is flat with one spike: 'flat + peaks' holds 99.9% of it in 2 pieces, while 'peaks'
      alone needs more than half of the list.
  F3  water's field is a few peaks: its shortest description holds 99% in pieces numbering under 1% of the list.
  F4  the general field has no shape these descriptions can use: each of the six needs more than half of the
      list's count to hold 99%.
  The magnets are reported as measured, with no pass mark: which description suits them was not known.

Why no way of writing can be short for every field (counting, not a measurement): descriptions of a given length
are only so many, and the fields that differ from each other are far more, so most fields have no short
description in any language fixed beforehand. A shape is short only when the field is simple in that language.

After the first run (2026-12-13; out/shape_run_first.out): F1, F2 and F3 held and F4 FAILED. The line after 18
layers is not a general field: cut in two, 53 patterns of 512 hold 99% of it (54,272 numbers, a fifth of the list).
On a line only one pair of neighbours joins the two halves, so 18 layers link them less than the reading assumed.
F4 stays as declared and failed. Added after the fact, measured with no pass mark: the same line after 36, 54,
72 and 108 layers, and a field of random numbers. That run also printed 'for a general linked field none of them
is shorter than the list' whatever the result; the sentence now follows what was measured.

Run:  python shape_run.py > out/shape_run.out      (also draws out/shape_fields.png)
"""
import sys, time, numpy as np
from scipy.fft import dctn, idctn
from join_run import k_h, k_ry, k_cz
from open_run import one_round

S2 = 2 ** -0.5
def box(n): a = n // 3; b = (n - a + 1) // 2; return 1 << a, 1 << b, 1 << (n - a - b)
def haar_axis(x, ax, back=False):
    x = np.moveaxis(x, ax, 0).copy(); L = x.shape[0]
    if not back:
        m = L
        while m > 1: a = (x[0:m:2] + x[1:m:2]) * S2; d = (x[0:m:2] - x[1:m:2]) * S2; x[:m // 2] = a; x[m // 2:m] = d; m //= 2
    else:
        m = 1
        while m < L: a = x[:m].copy(); d = x[m:2 * m].copy(); x[0:2 * m:2] = (a + d) * S2; x[1:2 * m:2] = (a - d) * S2; m *= 2
    return np.moveaxis(x, 0, ax)
def haar(F, back=False):
    for ax in range(F.ndim): F = haar_axis(F, ax, back)
    return F
def unit_waves(psi, n):
    v = psi.copy()
    for q in range(n): k_h(v, q)
    return v
def need(c, share, have=0.0):
    """How many of the largest pieces of c are needed for their squares, with `have`, to reach `share`."""
    if have >= share - 1e-13: return 0
    cum = have + np.cumsum(np.sort(np.asarray(c).ravel() ** 2)[::-1]); return int(np.searchsorted(cum, share - 1e-13) + 1)

NAMES = ['peaks', 'flat + peaks', 'waves', 'boxes', 'unit waves', 'cut in two']
def describe(psi, n):
    """For each description: (pieces for 99%, pieces for 99.9%, the largest there-and-back error)."""
    N = 1 << n; F = psi.reshape(box(n)); out = {}; m = psi.mean(); r = psi - m; h = n // 2
    out['peaks'] = [need(psi, s) for s in (.99, .999)] + [0.0]
    out['flat + peaks'] = [1 + need(r, s, have=N * m * m) for s in (.99, .999)] + [float(np.abs(m + r - psi).max())]
    W = dctn(F, norm='ortho'); out['waves'] = [need(W, s) for s in (.99, .999)] + [float(np.abs(idctn(W, norm='ortho') - F).max())]
    B = haar(F); out['boxes'] = [need(B, s) for s in (.99, .999)] + [float(np.abs(haar(B, back=True) - F).max())]
    U = unit_waves(psi, n); out['unit waves'] = [need(U, s) for s in (.99, .999)] + [float(np.abs(unit_waves(U, n) - psi).max())]
    M = psi.reshape(1 << (n - h), 1 << h); u, sv, vt = np.linalg.svd(M, full_matrices=False)
    out['cut in two'] = [need(sv, s) for s in (.99, .999)] + [float(np.abs((u * sv) @ vt - M).max())]
    for k, v in out.items(): assert abs((np.asarray({'peaks': psi, 'flat + peaks': psi, 'waves': W, 'boxes': B, 'unit waves': U, 'cut in two': sv}[k]) ** 2).sum() - 1) < 1e-9, k
    return out

def search_field(n, w, rounds):
    psi = np.full(1 << n, 2.0 ** (-n / 2))
    for _ in range(rounds): one_round(psi, w)
    return psi
def magnets_field(n, pull=1.0):
    from scipy.sparse.linalg import LinearOperator, eigsh
    N = 1 << n; idx = np.arange(N); s = [1 - 2 * ((idx >> q) & 1) for q in range(n)]; d = -sum(s[q] * s[q + 1] for q in range(n - 1)).astype(float)
    def mv(v):
        v = np.asarray(v).reshape(-1); out = d * v
        for q in range(n): out -= pull * v.reshape(-1, 2, 1 << q)[:, ::-1, :].reshape(-1)
        return out
    e, v = eigsh(LinearOperator((N, N), matvec=mv, dtype=float), k=1, which='SA', tol=1e-10, v0=np.full(N, N ** -0.5)); v = v[:, 0]
    return v / np.linalg.norm(v) * np.sign(v.sum()), float(e[0])
def general_field(n, layers, rng):
    v = np.zeros(1 << n); v[0] = 1
    for l in range(layers):
        for q in range(l % 2, n - 1, 2): k_ry(v, q, float(rng.uniform(0.4, 2.7))); k_ry(v, q + 1, float(rng.uniform(0.4, 2.7))); k_cz(v, q, q + 1)
    return v

def oklab_L(hexs):
    out = []
    for h in hexs:
        c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]); c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
        l = 0.4122214708 * c[0] + 0.5363325363 * c[1] + 0.0514459929 * c[2]; m = 0.2119034982 * c[0] + 0.6806995451 * c[1] + 0.1073969566 * c[2]; s = 0.0883024619 * c[0] + 0.2817188376 * c[1] + 0.6299787005 * c[2]
        out.append(0.2104542553 * l ** (1 / 3) + 0.7936177850 * m ** (1 / 3) - 0.0040720468 * s ** (1 / 3))
    return out
# blue (below zero) <-> red (above zero), a neutral grey for zero; three steps an arm, lightness rising to the middle
STOPS = ['#0e3d7e', '#257de0', '#9dc8f7', '#efefef', '#f6b3b0', '#dc3c3d', '#7d1418']
def picture(views, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    L = oklab_L(STOPS); assert all(L[i] < L[i + 1] for i in range(3)) and all(L[i] > L[i + 1] for i in range(3, 6)), L
    ink, ink2, hair = '#191919', '#666666', '#e7e7e7'; plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 11, 'text.color': ink})
    cmap = LinearSegmentedColormap.from_list('minus_plus', STOPS); rows = (len(views) + 1) // 2; fig, axs = plt.subplots(rows, 2, figsize=(8.4, 4.55 * rows + 1.2)); fig.patch.set_facecolor('#ffffff')
    for ax in axs.ravel()[len(views):]: ax.axis('off')
    for ax, (title, sub, S, mark) in zip(axs.ravel(), views):
        im = ax.imshow(S, cmap=cmap, vmin=-3, vmax=3, interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color(hair); sp.set_linewidth(1)
        ax.set_title(title, loc='left', fontsize=13, fontweight='bold', color=ink, pad=22); ax.text(0, 1.025, sub, transform=ax.transAxes, fontsize=10.5, color=ink2, va='bottom')
        if mark:
            (r, c), label = mark; side = -1 if c > S.shape[1] * 0.55 else 1
            ax.annotate(label, xy=(c, r), xytext=(c + side * S.shape[1] * 0.16, r - S.shape[0] * 0.16), fontsize=10, color=ink, ha='left' if side > 0 else 'right', va='center', arrowprops=dict(arrowstyle='-', color=ink2, lw=0.8, shrinkA=2, shrinkB=5))
    top = 1 - 0.5 / (4.55 * rows + 1.2); fig.suptitle('One slice through each field', x=0.06, y=top, ha='left', va='top', fontsize=15, fontweight='bold', color=ink)
    fig.text(0.06, top - 0.42 / (4.55 * rows + 1.2), "Every small square is one number of the list. Colour is its height, in the field's usual size.\n'Describe it' means: hold 99% of it.", fontsize=10.5, color=ink2, ha='left', va='top')
    H = 4.55 * rows + 1.2; fig.subplots_adjust(left=0.06, right=0.94, top=1 - 2.05 / H, bottom=1.15 / H, hspace=0.32, wspace=0.12)
    cax = fig.add_axes([0.25, 0.6 / H, 0.5, 0.13 / H]); cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-3, 0, 3]); cb.outline.set_edgecolor(hair); cb.ax.tick_params(length=0, labelsize=10, labelcolor=ink2)
    cb.ax.set_xticklabels(['3 or more below zero (minus)', 'zero', '3 or more above zero (plus)']); fig.savefig(path, dpi=200, facecolor='#ffffff'); plt.close(fig)

def main():
    from seal_lib import _water_state
    t0 = time.time(); rng = np.random.default_rng(28); n = 18; N = 1 << n; w = (20 << 12) | (40 << 6) | 25
    print("SHAPES (experiment 28): the list folded into a 3D field, and how short a description of its shape can be")
    print("A piece is a place and a value (two numbers). The cut is counted in numbers. 'share' is of the list's count.\n")
    s = search_field(n, w, 201); mg, e = magnets_field(n); g = general_field(n, n, rng); wa = np.real(_water_state()); wa = wa / np.linalg.norm(wa)
    fields = [('search', n, s, f"18 units, 201 rounds, the marked item's chance {s[w] ** 2:.4f}"), ('water', 14, wa, "14 units, small water's lowest-energy state"),
              ('magnets', n, mg, f"18 magnets in a chain, lowest energy {e:.6f}"), ('general', n, g, "18 units on a line, 18 layers of turns and links")]
    res = {}
    for name, m, psi, what in fields:
        assert abs(psi @ psi - 1) < 1e-9; res[name] = describe(psi, m); M = 1 << m; a, b, c = box(m)
        print(f"{name}: {what}. The list: {M:,} numbers, a field of {a} x {b} x {c}.")
        print(f"   {'description':<14}{'for 99%':>12}{'share':>9}{'for 99.9%':>13}{'share':>9}   counted in")
        for k in NAMES:
            p1, p2, err = res[name][k]; f = 2 * (1 << (m // 2)) if k == 'cut in two' else 1
            print(f"   {k:<14}{p1 * f:>12,}{p1 * f / M:>9.4f}{p2 * f:>13,}{p2 * f / M:>9.4f}   {'numbers (' + str(p1) + ' and ' + str(p2) + ' pieces)' if f > 1 else 'pieces'}")
        best = min(NAMES, key=lambda k: res[name][k][0] * (2 * (1 << (m // 2)) if k == 'cut in two' else 2)); print(f"   shortest for 99%, in numbers to store: {best}\n")
    f1 = max(v[2] for r in res.values() for v in r.values()); print(f"F1  there and back, the largest difference over all fields and descriptions: {f1:.1e}  -> {'holds' if f1 < 1e-10 else 'FAILS'}")
    a, b = res['search']['flat + peaks'][1], res['search']['peaks'][0]; print(f"F2  search: 'flat + peaks' holds 99.9% in {a} pieces; 'peaks' alone needs {b:,} of {N:,} for 99%  -> {'holds' if a == 2 and b > N / 2 else 'FAILS'}")
    cnt = {k: res['water'][k][0] * (2 * 128 if k == 'cut in two' else 1) for k in NAMES}; k = min(cnt, key=cnt.get); print(f"F3  water: shortest is '{k}', {cnt[k]:,} of {1 << 14:,} ({cnt[k] / (1 << 14):.4%})  -> {'holds' if cnt[k] < 0.01 * (1 << 14) else 'FAILS'}")
    cnt = {k: res['general'][k][0] * (2 * 512 if k == 'cut in two' else 1) for k in NAMES}; k = min(cnt, key=cnt.get); print(f"F4  general: the least any description needs for 99% is {cnt[k]:,} of {N:,} ('{k}', {cnt[k] / N:.4f} of the list)  -> {'holds' if cnt[k] > N / 2 else 'FAILS'}")
    cnt = {k: res['magnets'][k][0] * (2 * 512 if k == 'cut in two' else 1) for k in NAMES}; k = min(cnt, key=cnt.get); print(f"    magnets (as measured): shortest is '{k}', {cnt[k]:,} of {N:,} ({cnt[k] / N:.4%}); the peaks alone need {res['magnets']['peaks'][0]:,}")
    print("\nAfter the fact (added because F4 failed; measured, no pass mark). For 99%, of a list of 262,144 numbers:")
    print(f"   {'field':<22}{'peaks':>10}{'cut: patterns of 512':>23}{'cut: numbers':>15}{'least of the six':>19}{'share':>8}")
    deep = {}
    for name, psi in [('line, 18 layers', g)] + [(f'line, {L} layers', general_field(n, L, np.random.default_rng(28 + L))) for L in (36, 54, 72, 108)] + [('random numbers', (lambda x: x / np.linalg.norm(x))(np.random.default_rng(2028).standard_normal(N)))]:
        r = describe(psi, n); c = {k: r[k][0] * (1024 if k == 'cut in two' else 1) for k in NAMES}; k = min(c, key=c.get); deep[name] = (psi, r, c[k])
        print(f"   {name:<22}{r['peaks'][0]:>10,}{r['cut in two'][0]:>23,}{c['cut in two']:>15,}{c[k]:>19,}{c[k] / N:>8.4f}")
    print("   (a sparse piece is a place and a value, so pieces over half the list's count are longer than the list)")
    print("\nWhat it says: a shape is a description. It is short when the field is simple in the words of that description")
    print("(flat with a spike; a few peaks; two halves that hardly depend on each other), and which words work differs")
    print("from field to field. The line after 18 layers still had such a shape, which the reading F4 had not expected:")
    print("its two halves depend little on each other. With more layers that shape goes, and the count for the line")
    print("after 108 layers and for random numbers is given above. The tables of experiments 8-17, 'keep each piece")
    print("once' (23) and the arrows (24, 26) are descriptions of this kind too.")
    views = []; last = 'line, 108 layers'
    for name, m, psi, r in [(f[0], f[1], f[2], res[f[0]]) for f in fields[:3]] + [('general', n, g, res['general']), ('deep', n, deep[last][0], deep[last][1])]:
        F = psi.reshape(box(m)) * np.sqrt(1 << m); i, rr, c = np.unravel_index(np.abs(F).argmax(), F.shape); f = lambda k: 2 * (1 << (m // 2)) if k == 'cut in two' else 2
        best = min(NAMES, key=lambda k: r[k][0] * f(k)); nums = r[best][0] * f(best)
        title = {'search': 'The search, halfway', 'water': 'Water', 'magnets': 'A chain of magnets', 'general': 'A line, 18 layers of links', 'deep': 'The same line, 108 layers'}[name]
        sub = f"{nums:,} numbers describe it, not {1 << m:,}" if nums < (1 << m) else f"nothing shorter than its {1 << m:,} numbers"
        views.append((title, sub, F[i], ((rr, c), 'the marked item') if name == 'search' else None))
    path = 'out/shape_fields.png'; picture(views, path); print(f"\nPicture: {path} (for each field, the slice that holds its largest point). {time.time() - t0:.0f} s in all.")
if __name__ == '__main__': main()
