"""Experiment 60, the pieces: finding ribosomes in a frozen picture of the smallest living cell with the virtual wave
computer. The runner is ribo_find_run.py; what was fixed before it ran is in its docstring.

The picture is a cryo-electron tomogram: the cell frozen in a thin film of ice, photographed from many tilts and
put back together as a block of grey values (here 17.06 A a voxel, 8 bits). A ribosome shows as a dark blob about
14 voxels across. The standard way to find them is template matching (from memory, not read here: Frangakis and
others 2002; Roseman 2003 for the local normalising): a model of the ribosome is slid over the picture and, at every
position and for every way of turning the model, the picture under it is compared with it. The sliding is a
correlation, and a correlation is what a lens, a mask and a lens do in one pass of light (Vander Lugt's matched
filter, 1964): the first lens gives the picture's transform, the mask multiplies it by the model's, the second lens
gives the score at every position at once. That is the wave computer's pass in experiments 52, 55 and 59.

class Finder is that machine: the picture on a field of channels (one a voxel), one pass for each turn of the
model, the best score kept at every position. Two more passes (the picture and its square through the transform of
a plain ball) give the picture's own mean and spread under the ball, so the score is a correlation between -1 and 1
whatever the local contrast. Everything else here is an ordinary computer's work: pouring the model's atoms on a
grid, turning it, picking the peaks, planting copies at known places, and trying to line our finds up with the
scientists' own list.

Nothing here ran on light. Nothing here is new to science."""
import gzip, hashlib, struct, time, numpy as np, scipy.fft as sfft, scipy.ndimage as ndi
from scipy.optimize import minimize
from scipy.spatial import cKDTree

VOX = 17.06                                   # A a voxel, both tomograms (their headers)
BOX = 32                                      # the model's cube, voxels
OVER = 2                                      # the model is kept on a grid this many times finer and binned after turning
RES = 40.0                                    # A: the model is blurred to this (the pictures hold nothing finer: first zero of the microscope's contrast near 34 A)
RBALL = 9.0                                   # voxels: the ball the comparison is made in (15 nm; all of the model's mass is inside)
APART = 11.0                                  # voxels: two finds are at least this far apart (19 nm, a ribosome's width)
WEDGE = 60.0                                  # degrees: the tilts went from -60 to +60 about the y axis
ZNUM = dict(C=6, N=7, O=8, P=15, S=16, MG=12, ZN=30)
SHA = {'emd_23660.map.gz': 'f194dfb883e218162643930d1be8d97991b717387ae389f4707bf66cdbd9fb3c', 'emd_23661.map.gz': 'ad9de2f63ecbc4ef10e42b29f60ba354ef604d8a7f5947b7a6ec4b983ebfb8e3',
       '5mdz.cif.gz': '58b3d4d56fa932db0e95aafcda73ac06b00493e27f3c1caa6fed01f994f95d6f'}

# ---------------------------------------------------------------- reading the public files
def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
def read_map(path):
    """A tomogram in the MRC format, read by hand: the 1024-byte header, then the grey values as (z, y, x)."""
    b = gzip.open(path, 'rb').read(); nx, ny, nz, mode = struct.unpack('<4i', b[:16]); ext = struct.unpack('<i', b[92:96])[0]
    return np.frombuffer(b, {0: np.int8, 1: np.int16, 2: np.float32}[mode], nx * ny * nz, 1024 + ext).reshape(nz, ny, nx)
def read_cif(path):
    """The atoms of a structure file (mmCIF): where each is and how many electrons it has."""
    cols = []; xyz = []; w = []
    with gzip.open(path, 'rt') as f:
        for line in f:
            if line.startswith('_atom_site.'): cols.append(line.strip().split('.')[1]); continue
            if cols and line.startswith('ATOM'):
                p = line.split()
                if not xyz: ix = [cols.index('Cartn_' + c) for c in 'xyz']; ie = cols.index('type_symbol')
                xyz.append((float(p[ix[0]]), float(p[ix[1]]), float(p[ix[2]]))); w.append(ZNUM.get(p[ie], 7))
    return np.array(xyz), np.array(w, float)

# ---------------------------------------------------------------- the model and its turns
def template(xyz, w, res=RES, n=BOX, over=OVER):
    """The atoms poured on a grid `over` times finer than the picture's and blurred (a Gaussian that passes half at
    1/res); mass is positive. Returned on the fine grid, (n * over) cubed, as (z, y, x)."""
    m = n * over; step = VOX / over; c = (xyz * w[:, None]).sum(0) / w.sum(); g = (xyz - c) / step + m / 2.0
    H = np.histogramdd(g[:, ::-1], bins=(m, m, m), range=((0, m),) * 3, weights=w)[0]; k2 = sum(np.meshgrid(*(sfft.fftfreq(m, step) ** 2,) * 3, indexing='ij'))
    return sfft.ifftn(sfft.fftn(H) * np.exp(-np.log(2.0) * k2 * res * res)).real
def euler_set(step):
    """Turns: both outer angles every `step` degrees, the middle one evenly in its cosine, no repeats at the poles
    (experiment 55's set: 2,628 turns at 20 degrees, 744 at 30, 208 at 45, 24 at 90)."""
    na = int(round(360 / step)); nb = int(round(180 / step)) + 1; out = []
    for j, b in enumerate(np.degrees(np.arccos(np.linspace(1, -1, nb)))):
        for a in (np.arange(na) * step if 0 < j < nb - 1 else [0.0]):
            for g in np.arange(na) * step: out.append(rotmat(a, b, g))
    return out
def rotmat(al, be, ga):
    a, b, g = np.radians([al, be, ga]); Rz = lambda t: np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]); Ry = lambda t: np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    return Rz(a) @ Ry(b) @ Rz(g)
def random_turn(rng):
    a, b, c, d = (lambda q: q / np.linalg.norm(q))(rng.normal(size=4))
    return np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)], [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)], [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]])
def turned(Tf, R, over=OVER):
    """The fine model turned by R about its centre, then binned to the picture's grid."""
    m = Tf.shape[0]; c = (m - 1) / 2.0; out = ndi.affine_transform(Tf, R.T, offset=c - R.T @ np.array([c, c, c]), order=1, mode='constant'); n = m // over
    return out.reshape(n, over, n, over, n, over).mean((1, 3, 5))
def ball(n, r):
    z = np.arange(n) - (n - 1) / 2.0; return (z[:, None, None] ** 2 + z[None, :, None] ** 2 + z[None, None, :] ** 2) <= r * r
def seen(t, wedge=WEDGE):
    """A small cube as the microscope would have seen it: the wedge of directions it never looked from taken out."""
    m = t.shape[0]; kz = sfft.fftfreq(m)[:, None, None]; kx = sfft.rfftfreq(m)[None, None, :]; return sfft.irfftn(sfft.rfftn(t) * (np.abs(kz) <= np.abs(kx) * np.tan(np.radians(wedge)) + 1e-9), s=t.shape)

# ---------------------------------------------------------------- the wave computer
def limited(bits=None, phase_only=False):
    """What a built mask can hold: its strength and its phase each rounded to `bits` bits, or the phase alone."""
    def f(FT):
        a = np.abs(FT); ph = np.angle(FT)
        if phase_only: return np.exp(1j * ph).astype(np.complex64) * (a > 0)
        lev = 2 ** bits - 1; a = np.round(a / a.max() * lev) / lev; ph = np.round(ph / (2 * np.pi) * 2 ** bits) * (2 * np.pi / 2 ** bits); return (a * np.exp(1j * ph)).astype(np.complex64)
    return f
class Finder:
    """The picture V (z, y, x) on a field of channels, padded in z by the model's cube. A pass is lens, mask, lens: the
    picture's transform times a mask, transformed back, which is the score of the mask's model at every position."""
    def __init__(s, V, n=BOX, r=RBALL, wedge=WEDGE, workers=4):
        s.w = workers; s.n = n; s.M = ball(n, r); s.N = int(s.M.sum()); s.shape0 = V.shape; s.wedge = wedge; s.r = int(np.ceil(r)); s.z0 = n // 2 - s.r - 1
        s.shape = (sfft.next_fast_len(V.shape[0] + n, real=True), V.shape[1], V.shape[2]); s.V = np.zeros(s.shape, np.float32); s.V[s.z0:s.z0 + V.shape[0]] = V - V.mean()
        s.FV = sfft.rfftn(s.V, workers=s.w); s.passes = 0; s.seconds = 0.0                              # the first lens, once: the picture's transform
        if wedge:                                                                                       # directions the microscope never looked from
            kz = sfft.fftfreq(s.shape[0])[:, None, None]; kx = sfft.rfftfreq(s.shape[2])[None, None, :]; s.FV *= (np.abs(kz) <= np.abs(kx) * np.tan(np.radians(wedge)) + 1e-9)
            m = 2 * n; kz = sfft.fftfreq(m)[:, None, None]; kx = sfft.rfftfreq(m)[None, None, :]; s.Wsmall = (np.abs(kz) <= np.abs(kx) * np.tan(np.radians(wedge)) + 1e-9) & np.ones((m, m, 1), bool); s.dbl = np.ones(m // 2 + 1); s.dbl[1:-1] = 2
        s.buf = np.empty_like(s.FV); FM = s.big(s.M.astype(np.float32)); mean = s.lens(FM) / s.N                # the picture's mean under the ball: one pass
        msq = sfft.irfftn(sfft.rfftn(s.V * s.V, workers=s.w) * np.conj(FM), s=s.shape, workers=s.w) / s.N; s.passes += 1   # and its mean square: one pass on the squared picture
        s.sd = np.sqrt(np.maximum(msq - mean ** 2, 1e-6)).astype(np.float32)
    def big(s, t):
        """The transform of a small cube on the big field, one axis at a time (the cube sits at the field's corner)."""
        F = sfft.rfft(t, n=s.shape[2], axis=2); F = sfft.fft(F, n=s.shape[1], axis=1, workers=s.w); return sfft.fft(F, n=s.shape[0], axis=0, workers=s.w)
    def lens(s, FT):
        t0 = time.time(); np.conjugate(FT, out=s.buf); s.buf *= s.FV; out = sfft.irfftn(s.buf, s=s.shape, workers=s.w); s.passes += 1; s.seconds += time.time() - t0; return out
    def strength(s, t):
        """The size of a masked model as the microscope would have seen it."""
        if not s.wedge: return float(np.sqrt((t.astype(float) ** 2).sum()))
        m = 2 * s.n; F = sfft.rfftn(t, s=(m, m, m)); return float(np.sqrt(((np.abs(F) ** 2) * s.Wsmall * s.dbl).sum() / m ** 3))
    def mask_of(s, t):
        """The mask for one model: inside the ball only, its mean taken off, unit size, then its transform."""
        t = np.where(s.M, t - t[s.M].mean(), 0.0).astype(np.float32); return s.big(t / s.strength(t))
    def search(s, Tf, rots, sign=-1.0, cube=None, filt=None, noise=(), rng=None, tell=None):
        """One pass for each turn; the best score at every position is kept. sign -1: mass is dark in the picture.
        cube: a fixed model instead of the turned one. filt: what a built mask can hold. noise: the detector's noise as
        shares of each pass's largest value; then a list of maps is returned, the first without noise."""
        best = [np.full(s.shape, -np.inf, np.float32) for _ in range(1 + len(noise))]; t0 = time.time()
        for i, R in enumerate(rots):
            FT = s.mask_of(sign * (turned(Tf, R) if cube is None else cube))
            if filt is not None: FT = filt(FT)
            c = s.lens(FT); np.maximum(best[0], c, out=best[0])
            for k, share in enumerate(noise): np.maximum(best[k + 1], c + rng.normal(0, share * float(c.max()), c.shape).astype(np.float32), out=best[k + 1])
            if tell and (i + 1) % tell == 0: print('      turn %d of %d, %.0f s' % (i + 1, len(rots), time.time() - t0), flush=True)
        out = [s.centred(b) for b in best]; return out if noise else out[0]
    def centred(s, best):
        """Scores by the ball's centre in the picture's own voxels (z, y, x); -inf where the ball would stick out of
        the picture. A cube with its corner at p has its centre at p + (n - 1) / 2, between voxels; the centre is
        given as p + n / 2 (half a voxel up)."""
        z, y, x = s.shape0; h = s.n // 2; out = np.full(s.shape0, -np.inf, np.float32); sc = best / (np.sqrt(s.N) * s.sd)
        zc = np.arange(s.r, z - s.r); out[s.r:z - s.r, h:y - h, h:x - h] = sc[zc + s.z0 - h][:, :y - 2 * h, :x - 2 * h]; return out
    def local_sd(s):
        """The picture's spread under the ball, by the ball's centre."""
        return s.centred(s.sd * s.sd * np.sqrt(s.N))
    def ready(s, t):
        """A model made ready for scoring one position at a time: the ball's values, mean off, unit size."""
        m = np.where(s.M, t - t[s.M].mean(), 0.0); return (m / s.strength(m))[s.M].astype(np.float32)
    def direct(s, mv, p):
        """The same score worked out for one position only (centre p), for checking a pass and for timing."""
        h = s.n // 2; z, y, x = p; w = s.V[z + s.z0 - h:z + s.z0 + h, y - h:y + h, x - h:x + h][s.M]; return float(mv @ w / (np.sqrt(s.N) * w.std()))

def peaks(score, count, apart=APART):
    """The best `count` positions (z, y, x), greedily, each at least `apart` voxels from the ones before."""
    mx = (ndi.maximum_filter(score, size=3) == score) & np.isfinite(score); idx = np.argwhere(mx); val = score[mx]; o = np.argsort(-val)[:count * 30]; idx = idx[o]; val = val[o]
    keep = np.zeros((count, 3)); kv = np.zeros(count); k = 0
    for p, v in zip(idx, val):
        if k and (((keep[:k] - p) ** 2).sum(1) < apart * apart).any(): continue
        keep[k] = p; kv[k] = v; k += 1
        if k == count: break
    return keep[:k], kv[:k]
def found(truth, finds, within=4.0):
    """How many of `truth` have one of `finds` within `within` voxels, each find counted once."""
    if not len(finds) or not len(truth): return 0
    d, j = cKDTree(finds).query(truth, distance_upper_bound=within); return len(set(j[np.isfinite(d)].tolist()))

# ---------------------------------------------------------------- planting copies at known places
def spots(rng, shape, count, apart, margin, avoid=None, keep_out=0.0, ok=None):
    """Random centres (z, y, x): `apart` from each other, `margin` from the sides, `keep_out` from `avoid`."""
    out = []; tries = 0
    while len(out) < count and tries < 400000:
        tries += 1; p = np.array([rng.integers(margin[0], shape[0] - margin[0]), rng.integers(margin[1], shape[1] - margin[1]), rng.integers(margin[2], shape[2] - margin[2])])
        if ok is not None and not ok(p): continue
        if out and (((np.array(out) - p) ** 2).sum(1) < apart * apart).any(): continue
        if avoid is not None and len(avoid) and (((avoid - p) ** 2).sum(1) < keep_out * keep_out).any(): continue
        out.append(p)
    return np.array(out)
def plant(box, Tf, where, rng, size, M, wedge=WEDGE, sign=-1.0):
    """Copies of the model added to a picture at `where`, each at a random turn of its own (none of the search's
    turns), seen through the wedge, and sized so that the model at that very turn would read `size` there."""
    out = box.copy(); h = Tf.shape[0] // OVER // 2
    for p in where:
        t = sign * turned(Tf, random_turn(rng)); t = t - t[~M].mean(); c = seen(t, wedge) if wedge else t; m = np.where(M, c - c[M].mean(), 0.0); a = size / np.sqrt((m * m).sum())
        z, y, x = (int(v) for v in p); zs = slice(max(z - h, 0), min(z + h, out.shape[0])); out[zs, y - h:y + h, x - h:x + h] += (a * c[zs.start - (z - h):zs.stop - (z - h)]).astype(np.float32)
    return out

# ---------------------------------------------------------------- the cell's outline, from the finds themselves
def cell_of(P):
    """The ellipse (in x, y) with the centre and the spread of the points P (x, y, z): for points spread evenly in an
    ellipse this is the ellipse itself. Returns the centre and M with (p - c) M (p - c) <= 1 inside."""
    c = P[:, :2].mean(0); return c, np.linalg.inv(4.0 * np.cov(P[:, :2].T))
def inside(P, c, M, grow=1.0):
    v = P[:, :2] - c; return np.einsum('na,ab,nb->n', v, M, v) <= grow * grow

# ---------------------------------------------------------------- lining our finds up with the scientists' list
# Their list is not in the picture's coordinates: by their paper (Gilbert and others 2021) the cell, flattened on the
# grid, was fitted by an ellipsoid and made round by a linear map, and the points were then rounded to 8 nm boxes.
# The map is not given. A cloud made round by its own mean and spread differs from theirs by a turn or a mirror only,
# so every turn and its mirror is tried on a blurred map of our finds, the best are improved by raising the overlap
# of the two clouds taken as sums of soft balls that shrink step by step (the mixture line-up of Jian and Vemuri,
# from memory), and last by least squares on matched pairs.
def root(C, power):
    w, U = np.linalg.eigh(C); return (U * w ** power) @ U.T
def all_turns(step):
    na = int(round(360 / step)); nb = int(round(180 / step)) + 1; al = np.radians(np.arange(na) * step); a, b, g = (v.ravel() for v in np.meshgrid(al, np.arccos(np.linspace(1, -1, nb)), al, indexing='ij'))
    ca, sa, cb, sb, cg, sg = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(g), np.sin(g)
    return np.stack([np.stack([ca * cb * cg - sa * sg, -ca * cb * sg - sa * cg, ca * sb], -1), np.stack([sa * cb * cg + ca * sg, -sa * cb * sg + ca * cg, sa * sb], -1), np.stack([-sb * cg, sb * sg, cb], -1)], -2)
def pairs(Q, P, tol):
    """One-to-one pairs (their point i, our find j) within tol voxels, nearest first."""
    d, j = cKDTree(P).query(Q, k=4, distance_upper_bound=tol); cand = sorted((d[i, m], i, j[i, m]) for i in range(len(Q)) for m in range(4) if np.isfinite(d[i, m])); ui = set(); uj = set(); out = []
    for dd, i, jj in cand:
        if i in ui or jj in uj: continue
        ui.add(i); uj.add(jj); out.append((i, jj))
    return np.array(out, int).reshape(-1, 2)
def decoy(rng, like, apart=1.5):
    """A cloud like theirs that has nothing to do with any picture: whole-box points in their ball, none closer than `apart`."""
    R = np.sqrt((like ** 2).sum(1)).max(); out = []
    while len(out) < len(like):
        p = np.round(rng.uniform(-R, R, 3))
        if (p ** 2).sum() > R * R or (out and (((np.array(out) - p) ** 2).sum(1) < apart * apart).any()): continue
        out.append(p)
    return np.array(out)
def coarse(A, P, sig=(12.0, 12.0, 5.0), step=4.0, keep=60, chunk=4000, bin_=2.0, pad=60):
    muA, muP = A.mean(0), P.mean(0); WA = root(np.cov(A.T), -0.5); SP = root(np.cov(P.T), 0.5); X = (A - muA) @ WA.T; lo = np.floor(P.min(0)) - pad; shape = tuple(int(v) for v in np.ceil((P.max(0) + pad - lo) / bin_))
    H = np.zeros(shape, np.float32); np.add.at(H, tuple(np.floor((P - lo) / bin_).astype(int).T), 1.0); G = ndi.gaussian_filter(H, [v / bin_ for v in sig], mode='constant'); sh = np.array(shape); Q = all_turns(step); out = []
    for mirror in (1.0, -1.0):
        Xm = X * np.array([1.0, 1.0, mirror])
        for i in range(0, len(Q), chunk):
            q = Q[i:i + chunk]; g = np.floor((np.einsum('ab,qbc,nc->qna', SP, q, Xm) + muP - lo) / bin_).astype(int); ok = ((g >= 0) & (g < sh)).all(2); g = np.clip(g, 0, sh - 1); sc = (G[g[..., 0], g[..., 1], g[..., 2]] * ok).sum(1)
            for j in np.argsort(-sc)[:keep]: out.append((float(sc[j]), SP @ q[j] @ np.diag([1.0, 1.0, mirror]) @ WA))
    out.sort(key=lambda t: -t[0]); return [(B, muP - B @ muA) for _, B in out[:keep]]
def soften(A, P, B, d, sigmas=(12.0, 8.0, 5.0, 3.5), iters=40):
    n, m = len(A), len(P)
    for sg in sigmas:
        def f(v):
            Y = A @ v[:9].reshape(3, 3).T + v[9:]; D1 = Y[:, None, :] - P[None, :, :]; k1 = np.exp(-(D1 ** 2).sum(2) / (4 * sg * sg)); D2 = Y[:, None, :] - Y[None, :, :]; k2 = np.exp(-(D2 ** 2).sum(2) / (4 * sg * sg))
            gY = (-2 * (k2[:, :, None] * D2).sum(1) / (2 * sg * sg)) / n ** 2 + (2 * (k1[:, :, None] * D1).sum(1) / (2 * sg * sg)) / (n * m); return (k2.sum() / n ** 2 - 2 * k1.sum() / (n * m)) * 1e3, np.r_[(gY.T @ A).ravel(), gY.sum(0)] * 1e3
        r = minimize(f, np.r_[B.ravel(), d], jac=True, method='L-BFGS-B', options=dict(maxiter=iters)); B = r.x[:9].reshape(3, 3); d = r.x[9:]
    return B, d
def line_up(A, P, tol=7.0, starts=24, step=4.0):
    """How many of their points A (box units) pair with our finds P (x, y, z voxels) under the best linear map found."""
    best = (0, None, None)
    for B, d in coarse(A, P, step=step)[:starts]:
        B, d = soften(A, P, B, d)
        for t in (7, 6, 6):
            pr = pairs(A @ B.T + d, P, t)
            if len(pr) < 12: break
            sol = np.linalg.lstsq(np.c_[A[pr[:, 0]], np.ones(len(pr))], P[pr[:, 1]], rcond=None)[0]; B = sol[:3].T; d = sol[3]
        n = len(pairs(A @ B.T + d, P, tol))
        if n > best[0]: best = (n, B, d)
    return best
def pretend(rng, P, share, n=503):
    """A list like theirs made from our own finds P, to see that the line-up works when the answer is known: `share`
    of it are our finds, the rest strangers in the same cloud; squashed into a ball with a 6-degree tilt and a turn,
    shifted, rounded to whole boxes, shuffled."""
    k = int(n * share); mine = P[rng.choice(len(P), k, replace=False)]; mu = P.mean(0); C = np.cov(P.T); Ci = np.linalg.inv(C); S = root(C, 0.5); strangers = []
    while len(strangers) < n - k:
        q = mu + rng.normal(size=3) @ S
        if (q - mu) @ Ci @ (q - mu) < 4.2 and np.sqrt(((P - q) ** 2).sum(1)).min() > APART: strangers.append(q)
    def about(a, t):
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)
    ax = rng.normal(size=2); ax = np.r_[ax / np.linalg.norm(ax), 0.0]; sd = np.sqrt(np.diag(C)); W = about(np.array([0, 0, 1.0]), np.radians(rng.uniform(0, 360))) @ about(ax, np.radians(6.0)) @ np.diag(11.4 / sd)
    return np.round((np.r_[mine, np.array(strangers)] - mu - np.array([6.0, -4.0, 2.0])) @ W.T)[rng.permutation(n)]
