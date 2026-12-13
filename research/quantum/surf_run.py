"""Surfaces (experiment 29).

The person (2026-12-13), after experiment 28, with a picture of a smooth surface of hills and valleys over a
32 x 32 grid: "i meant like this."

So: lay the list out flat. Half of the units count along X, the other half along Y, and the number is the height
Z. 18 units give a surface over 512 x 512 points. A surface like the picture is SMOOTH: a point is nearly as high
as its neighbours, so a few broad waves describe all of it, and the points need not be stored. Two measures:
   waves       how many cosine waves (largest first) hold 99% and 99.9% of the surface; a wave is a place and a
               value, two numbers to store
   roughness   the usual squared step between neighbouring points, over twice the spread of the heights:
               0 = neighbours alike (smooth hills), 1 = a neighbour says nothing about a point
Neighbours in two orders: counting order (0, 1, 2, 3 ...), and the order in which neighbouring points differ in
exactly one unit (Gray order). A change of order moves points; it does not change the list.

Surfaces:
   like the picture   three smooth waves, built by hand to look like the person's picture
   particle           one particle on a plane with two dips, its lowest-energy state WORKED OUT, not built from
                      waves; its position is written in the units (half for X, half for Y), so it is a real
                      state of the same machine
   search, water, magnets, the line after 18 and after 108 layers: experiment 28's fields
   sorted             the line after 108 layers with its points put in order of height

Readings, fixed before the run (18 units, 262,144 points):
  S1  waves are exact with all of them, and the Gray order is a rearrangement only (1e-10).
  S2  the surface like the picture: waves hold 99.9% of it with under 0.1% of the list's count (262).
  S3  the particle: waves hold 99.9% of it with under 1% of the list's count (2,621).
  S4  the line after 108 layers is not a smooth surface in either order: roughness between 0.9 and 1.1, and waves
      need more than half of the list's count for 99%.
  S5  any list can be MADE smooth by sorting it: the sorted surface is held to 99% by waves numbering under 1%
      of the list, but the order it was sorted from has as many places as the list has numbers.
  The search, water, the magnets and the line after 18 layers are reported as measured.

Run:  python surf_run.py > out/surf_run.out      (also draws out/surf_hills.png, at 10 units: 32 x 32 points)
"""
import time, numpy as np
from scipy.fft import dctn, idctn
from shape_run import need, search_field, magnets_field, general_field, STOPS, oklab_L

def grid(n): h = n // 2; return 1 << (n - h), 1 << h
def gray(L): p = np.arange(L); return p ^ (p >> 1)
def surface(psi, n, order='count'):
    R, C = grid(n); Z = psi.reshape(R, C); return Z[np.ix_(gray(R), gray(C))] if order == 'gray' else Z
def rough(Z): a = Z[1:] - Z[:-1]; b = Z[:, 1:] - Z[:, :-1]; return float(((a * a).sum() + (b * b).sum()) / (a.size + b.size) / (2 * Z.var()))
def waves(Z): W = dctn(Z, norm='ortho'); return need(W, .99), need(W, .999), float(np.abs(idctn(W, norm='ortho') - Z).max())

def like_picture(n):
    R, C = grid(n); s, t = np.meshgrid((np.arange(R) + 0.5) / R, (np.arange(C) + 0.5) / C, indexing='ij')
    Z = 0.6 * np.sin(2 * np.pi * 1.5 * s) * np.cos(2 * np.pi * 0.5 * t) + 0.3 * np.sin(2 * np.pi * t + 1) + 0.2 * np.cos(2 * np.pi * 0.75 * s); return (Z / np.linalg.norm(Z)).ravel()
def particle(n):
    """Lowest-energy state of one particle on the square -1..1 with walls: energy of motion plus a bowl with two
    dips set across the diagonal (so X and Y do not separate)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    L = grid(n)[0]; assert grid(n)[1] == L; dx = 2 / L; x = -1 + dx * (np.arange(L) + 0.5); D = sp.diags([2 * np.ones(L), -np.ones(L - 1), -np.ones(L - 1)], [0, 1, -1]) / dx ** 2; I = sp.identity(L)
    X, Y = np.meshgrid(x, x, indexing='ij'); u = (X - Y) * 2 ** -0.5; v = (X + Y) * 2 ** -0.5; V = 1500 * (u * u - 0.45 ** 2) ** 2 + 0.5 * 325 * v * v
    e, w = eigsh((sp.kron(D, I) + sp.kron(I, D) + sp.diags(V.ravel())).tocsc(), k=1, sigma=V.min() - 1.0, which='LM'); w = w[:, 0]; return w / np.linalg.norm(w) * np.sign(w.sum())
def halfway(n): th = np.arcsin(2.0 ** (-n / 2)); return int(round((np.pi / 4 / th - 1) / 2))

def fields(n, deep):
    """The surfaces at n units, as lists. `deep`: the number of layers of the heavily linked line."""
    R, C = grid(n); w = (int(0.62 * R) << (n // 2)) | int(0.4 * C); k = halfway(n); s = search_field(n, w, k); line = general_field(n, deep, np.random.default_rng(28 + deep))
    return [('like the picture', like_picture(n), False), ('particle', particle(n), False), ('search', s, True), ('magnets', magnets_field(n)[0], True),
            (f'line, {n} layers', general_field(n, n, np.random.default_rng(28)), True), (f'line, {deep} layers', line, True), ('sorted', np.sort(line), False)], (w, k, float(s[w] ** 2))

def hills(views, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    Lk = oklab_L(STOPS); assert all(Lk[i] < Lk[i + 1] for i in range(3)) and all(Lk[i] > Lk[i + 1] for i in range(3, 6)), Lk
    ink, ink2, hair = '#191919', '#666666', '#e7e7e7'; plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 11, 'text.color': ink})
    cmap = LinearSegmentedColormap.from_list('minus_plus', STOPS); rows = (len(views) + 1) // 2; H = 4.3 * rows + 1.9; fig = plt.figure(figsize=(8.4, H)); fig.patch.set_facecolor('#ffffff')
    for i, (title, sub, Z) in enumerate(views):
        # a face takes the colour of its corner furthest from zero, so a spike keeps its colour
        ax = fig.add_subplot(rows, 2, i + 1, projection='3d'); Z = Z / np.abs(Z).max(); R, C = Z.shape; X, Y = np.meshgrid(np.arange(R), np.arange(C), indexing='ij')
        q = np.stack([Z[:-1, :-1], Z[1:, :-1], Z[:-1, 1:], Z[1:, 1:]]); fc = cmap((np.take_along_axis(q, np.abs(q).argmax(0)[None], 0)[0] + 1) / 2); ax.plot_surface(X, Y, Z, facecolors=fc, rstride=1, cstride=1, shade=False, edgecolor=(0.1, 0.1, 0.1, 0.35), linewidth=0.25, antialiased=True)
        ax.set_zlim(-1, 1); ax.set_box_aspect((1, 1, 0.55)); ax.view_init(elev=28, azim=-52); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([-1, 0, 1]); ax.set_zticklabels(['', '0', '']); ax.tick_params(axis='z', colors=ink2, labelsize=9, pad=-2)
        for a in (ax.xaxis, ax.yaxis, ax.zaxis): a.set_pane_color((1, 1, 1, 1)); a.pane.set_edgecolor(hair); a.line.set_color('#c2c2c2'); a._axinfo['grid'].update(color=hair, linewidth=0.6)
        ax.set_xlabel('X', color=ink2, fontsize=9, labelpad=-12); ax.set_ylabel('Y', color=ink2, fontsize=9, labelpad=-12)
        ax.text2D(0.04, 1.02, title, transform=ax.transAxes, fontsize=13, fontweight='bold', color=ink, va='bottom'); ax.text2D(0.04, 0.955, sub, transform=ax.transAxes, fontsize=10.5, color=ink2, va='bottom')
    fig.suptitle('The lists drawn as surfaces, like your picture', x=0.06, y=1 - 0.45 / H, ha='left', va='top', fontsize=15, fontweight='bold', color=ink)
    fig.text(0.06, 1 - 0.9 / H, "Each surface has 32 x 32 = 1,024 points; the height of a point is its number, drawn against the\nsurface's tallest point. Under each name: how many waves hold 99% of it.", fontsize=10.5, color=ink2, ha='left', va='top', linespacing=1.4)
    fig.subplots_adjust(left=0.0, right=1.0, top=1 - 1.75 / H, bottom=0.95 / H, hspace=0.12, wspace=0.0)
    cax = fig.add_axes([0.25, 0.55 / H, 0.5, 0.13 / H]); sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-1, 1)); cb = fig.colorbar(sm, cax=cax, orientation='horizontal', ticks=[-1, 0, 1]); cb.outline.set_edgecolor(hair)
    cb.ax.tick_params(length=0, labelsize=10, labelcolor=ink2); cb.ax.set_xticklabels(['lowest (minus)', 'zero', 'highest (plus)']); fig.savefig(path, dpi=200, facecolor='#ffffff'); plt.close(fig)

def main():
    from seal_lib import _water_state
    t0 = time.time(); n = 18; N = 1 << n
    print("SURFACES (experiment 29): the list laid flat, half the units along X, half along Y, the number as the height")
    print("waves: how many cosine waves hold 99% / 99.9% (a wave is a place and a value). roughness: 0 smooth, 1 unrelated neighbours.\n")
    fl, (w, k, ch) = fields(n, 108); wa = np.real(_water_state()); wa = wa / np.linalg.norm(wa); fl.insert(3, ('water', wa, True))
    print(f"18 units: 512 x 512 = {N:,} points (water: 14 units, 128 x 128 = 16,384). The search: {k} rounds, the marked item's chance {ch:.4f}.")
    print(f"   {'surface':<20}{'order':<8}{'roughness':>10}{'waves 99%':>12}{'share':>9}{'waves 99.9%':>14}{'share':>9}")
    res = {}; err = 0.0
    for name, psi, both in fl:
        m = int(np.log2(psi.size)); assert abs(psi @ psi - 1) < 1e-9
        for order in (('count', 'gray') if both else ('count',)):
            Z = surface(psi, m, order); a, b, e = waves(Z); err = max(err, e, abs(np.sort(Z.ravel()) - np.sort(psi)).max()); res[name, order] = (rough(Z), a, b, psi.size)
            print(f"   {name:<20}{order:<8}{res[name, order][0]:>10.4f}{a:>12,}{a / psi.size:>9.4f}{b:>14,}{b / psi.size:>9.4f}")
    print(f"\nS1  there and back, and the Gray order holding the same numbers: largest difference {err:.1e}  -> {'holds' if err < 1e-10 else 'FAILS'}")
    r = res['like the picture', 'count']; print(f"S2  like the picture: {r[2]:,} waves hold 99.9% ({r[2] / N:.4%} of {N:,})  -> {'holds' if r[2] < 0.001 * N else 'FAILS'}")
    r = res['particle', 'count']; print(f"S3  the particle: {r[2]:,} waves hold 99.9% ({r[2] / N:.4%})  -> {'holds' if r[2] < 0.01 * N else 'FAILS'}")
    rs = [res['line, 108 layers', o] for o in ('count', 'gray')]; ok = all(0.9 < x[0] < 1.1 and x[1] > N / 2 for x in rs)
    print(f"S4  the line after 108 layers: roughness {rs[0][0]:.4f} and {rs[1][0]:.4f}, waves for 99% {rs[0][1]:,} and {rs[1][1]:,} of {N:,}  -> {'holds' if ok else 'FAILS'}")
    r = res['sorted', 'count']; print(f"S5  the same list sorted by height: roughness {r[0]:.6f}, {r[1]:,} waves hold 99% ({r[1] / N:.4%}); the order it came from: {N:,} places  -> {'holds' if r[1] < 0.01 * N else 'FAILS'}")
    print("\nThe picture's surfaces (10 units, 32 x 32 = 1,024 points; the heavily linked line after 60 layers), waves for 99%:")
    fs, (w, k, ch) = fields(10, 60); views = []
    names = {'like the picture': 'Like your picture', 'particle': 'One particle on a plane', 'search': 'The search, halfway', 'magnets': 'A chain of magnets', 'line, 60 layers': 'Heavily linked neurons', 'sorted': 'The same, sorted by height'}
    for name, psi, _ in fs:
        if name not in names: continue
        Z = surface(psi, 10); a, b, e = waves(Z); print(f"   {name:<20}roughness {rough(Z):.4f}   waves {a:>5,} of 1,024")
        views.append((names[name], f"{a:,} waves" + (" and a list of 1,024 places" if name == 'sorted' else " (flat + one spike: 2 pieces)" if name == 'search' else ""), Z))
    path = 'out/surf_hills.png'; hills(views, path); print(f"   (the search at 10 units: {k} rounds, the marked item's chance {ch:.4f})\n\nPicture: {path}. {time.time() - t0:.0f} s in all.")
if __name__ == '__main__': main()
