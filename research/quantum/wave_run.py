"""Experiment 52: a virtual wave computer.
The person: "we can work with wave computer ... we know how light moves, we know physics, we can design
metamaterial, and predict unlike quantum computer. can we make a virtual wave computer?" A wave computer
computes with ordinary waves (light, microwaves): channels that carry a wave, couplers that mix two channels,
masks that delay or dim, lenses, free space. This file is one in software: it follows the wave's height and
timing (one complex number) in every channel, by the textbook rules of scalar waves. Unlike the quantum
machine of this folder, n channels are n numbers, not 2^n. Everything here is known science and nothing is
new: any lossless device as a mesh of programmable couplers (Reck and others 1994, as I recall it; Clements
and others, Optica 3, 1460, 2016), a metamaterial loop that solves equations (Mohammadi Estakhri, Edwards,
Engheta, Science 363, 1333, 2019), stacks of patterned layers that classify pictures with light (Lin and
others, Science 361, 1004, 2018), Grover's search done with ordinary waves (Bhattacharya, van Linden van den
Heuvell, Spreeuw 2002, and a quantum circuit on 2^k channels, Cerf, Adami, Kwiat 1998, both as I recall
them). Nothing was fabricated and nothing ran on light: this is a simulation on an ordinary computer.

Usage: python wave_run.py            the run (seed 52; slits 40 wavelengths apart, screen at 20,000)
       python wave_run.py practice   the practice pass (seed 900; slits 30 apart, screen at 15,000)

Fixed before the run: lengths in wavelengths; free space by the angular-spectrum rule on a ring of points
half a wavelength apart, waves steeper than 30 degrees dropped in the slit check and steeper than 58 degrees
(sine 0.85) in the stack, so that no light goes round the ring; a programmable coupler = phase shifter, 50/50
coupler, phase shifter, 50/50 coupler, a phase shifter on each output; a mesh = Reck's triangle of n(n-1)/2
such cells; any matrix = mesh, attenuators, mesh and one known gain; the loop g = b + K g with
K = 1 - A/(largest eigenvalue of A), stopped when a trip changes nothing above 1e-13; the stack: pictures of
8 x 8 (scikit-learn's 1,797 handwritten digits, 1,347 to learn from and 450 unseen, split by the seed) lit as
a transparency 32 wavelengths wide, 3 phase masks of 32 x 32 pixels one wavelength wide, 16 wavelengths
apart, ten square detectors, the brightest names the digit; trained 30 rounds (Adam, step 0.05); beside it a
straight line (logistic regression) and an ordinary small network (64 hidden units) on the same pictures.

Readings, fixed before the run:
  V1  The waves are right. (a) A lossless mesh keeps the energy within 1e-9. (b) Two slits: the four dark
      lines nearest the middle of the screen are (wavelength x distance / slit spacing) apart within 1%.
      (c) Sent back, the wave returns to its start within 1e-9.
  V2  It can be designed to do any matrix job in one pass: meshes of 8, 16, 32 and 64 channels equal a
      drawn lossless matrix within 1e-9, and mesh, attenuators, mesh equals any drawn matrix (16 and 32
      channels) within 1e-9.
  V3  A loop solves equations: for systems of 16 unknowns whose difficulty (condition number) is 10, 100 and
      1,000 the settled wave is within 1e-8 of the ordinary solution; the round trips stay under the
      textbook bound and grow with the difficulty (more than 5 times from each to the next).
  V4  A stack of patterned layers learns: with 3 masks it names 90% or more of the unseen digits; with no
      mask it is at chance (under 20%); and the ordinary small network is at least as good as the stack.
  V5  It can even run quantum routines, at a price in channels: Grover's search on 1,024, 32,768 and
      1,048,576 channels puts 99% or more of the light on the marked channel after pi/4 x sqrt(channels)
      passes; and the thread's circuit of 10 units (4 layers) on 1,024 channels equals the machine's own
      list within 1e-9.
  V6  The twin is cheap and adds no speed: its time for one layer grows in proportion to the channels (time
      a channel within 3 times between 65,536 and 4,194,304 channels), and it multiplies by a 64 x 64 matrix
      at least 100 times more slowly than plain multiplication on the same computer.
  V7  Real parts are not perfect: with every coupler off by 0.02 radians (drawn) the likeness of the mesh to
      its design (1 is perfect) falls as the mesh grows, 8 over 16 over 32 over 64 channels (the mean of 5
      meshes each), and is under 0.99 at 64.

Known before the readings were fixed (scratch and the practice pass, kept as it ran in
out/wave_practice.out: 6 of 7, V1 failing on its first mark): every part matched plain matrices to 1e-14 or
better; the loop took 255, 2,509 and 22,997 round trips; the stack named 94.7% of unseen digits with 3 masks
(96.2% on an earlier scratch split), 77.6% with 1 and 11.6% with none, the straight line 95.8%, the ordinary
network 96.9%, and under 1% of the light reached the detectors; the search put 99.95% or more of the light
on the marked channel; the 10-unit circuit matched the machine's list exactly; a layer cost about 60 to 76
billionths of a second a channel; the twin was about 50,000 times slower than plain multiplication; likeness
with couplers off by 0.02 was 0.9949, 0.9885, 0.9748, 0.9518. First guesses that practice showed wrong:
(1) V1(b) first measured the bright lines, which came 494 to 495 apart where the textbook says 500 (1.2%
off): each slit's own spreading dims the pattern away from the middle and pulls the bright lines inward; the
dark lines are not pulled, so the reading now measures those (checked on the practice slits before this file
was committed: 501, 500, 501). (2) The first slit check let all waves through: sharp slit edges send a
little light at grazing angles, which goes round the ring of points and spoils the pattern and the return
(off by 3e-5); the slit check now drops waves steeper than 30 degrees and compares the return with that
start. The seed of the run (52) and its slits (40 apart, 20,000 away) were not tried before.
"""
import sys, time, numpy as np, torch
sys.path.insert(0, '.')

# ---- the parts ----
B50 = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)

# ---- free space: a scalar wave on a line of points (lengths in wavelengths) ----
def travel(u, z, dx, cut=1.0):
    """The wave u on a line of points dx apart, after travelling z (angular spectrum; waves steeper than
    asin(cut) are dropped; the line is a ring, so keep the light away from its ends)."""
    f = np.fft.fftfreq(u.shape[-1], dx); k = 1 - f ** 2; ok = (np.abs(f) <= cut) & (k > 0); H = np.where(ok, np.exp(2j * np.pi * z * np.sqrt(np.where(ok, k, 0))), 0)
    return np.fft.ifft(np.fft.fft(u) * H)

# ---- a mesh of programmable couplers: any lossless device of n channels ----
def coupler(e=0.0): c, s = np.cos(np.pi / 4 + e), np.sin(np.pi / 4 + e); return np.array([[c, 1j * s], [1j * s, c]])
def cell(th, ph, al, be, e1=0.0, e2=0.0):
    """A programmable coupler as it is built: a phase shifter, a 50/50 coupler, a phase shifter, a 50/50
    coupler, and a phase shifter on each output. e1, e2: how far its two couplers are from 50/50."""
    return np.diag([np.exp(1j * al), np.exp(1j * be)]) @ coupler(e2) @ np.diag([np.exp(1j * th), 1]) @ coupler(e1) @ np.diag([np.exp(1j * ph), 1])
def settings(V):
    """The four phases that make a perfect cell equal the 2 x 2 lossless V."""
    a00, a01 = abs(V[0, 0]), abs(V[0, 1]); th = 2 * np.arctan2(a00, a01); ph = np.angle(V[0, 0]) - np.angle(V[0, 1]) if a00 > 1e-13 and a01 > 1e-13 else 0.0
    al = np.angle(V[0, 1]) - np.pi / 2 - th / 2 if a01 > 1e-13 else np.angle(V[0, 0]) - np.pi / 2 - th / 2 - ph
    be = np.angle(V[1, 1]) + np.pi / 2 - th / 2 if a00 > 1e-13 else np.angle(V[1, 0]) - np.pi / 2 - th / 2 - ph
    return th, ph, al, be
def design(U):
    """A triangle of n(n-1)/2 cells on neighbouring channels and a last row of phases that equals U (Reck's
    scheme: empty the matrix below its diagonal, one entry a cell)."""
    U = np.array(U, complex); n = U.shape[0]; cells = []
    for i in range(n - 1, 0, -1):
        for j in range(i):
            u, v = U[i, j], U[i, j + 1]; r = np.hypot(abs(u), abs(v))
            G = np.array([[v, np.conj(u)], [-u, np.conj(v)]]) / r if r > 1e-300 else np.eye(2, dtype=complex)
            U[:, [j, j + 1]] = U[:, [j, j + 1]] @ G; cells.append((j,) + settings(G.conj().T))
    return cells, np.angle(np.diag(U)).copy()
def through(cells, last, x, errs=None):
    """The wave x (n,) or (n, m) after the mesh; errs (K, 2): each cell's two couplers' errors."""
    x = np.array(x, complex)
    for k, (j, th, ph, al, be) in enumerate(cells):
        e1, e2 = errs[k] if errs is not None else (0.0, 0.0); x[[j, j + 1]] = cell(th, ph, al, be, e1, e2) @ x[[j, j + 1]]
    return (np.exp(1j * last) * x.T).T
def matrix_of(cells, last, n, errs=None): return through(cells, last, np.eye(n, dtype=complex), errs)
def any_matrix(A):
    """Any square matrix as mesh, attenuators, mesh (its singular values), with one known gain at the end."""
    W, s, Vh = np.linalg.svd(A); g = s.max(); return design(Vh), s / g, design(W), g
def device(dev, x): (c1, l1), att, (c2, l2), g = dev; y = through(c1, l1, x); y = (att * y.T).T; return g * through(c2, l2, y)

# ---- a loop: the wave goes round through a passive device K until it settles: g = b + K g ----
def loop(apply_K, b, tol=1e-13, most=10 ** 6):
    g = np.array(b, complex); trips = 0
    while trips < most:
        new = b + apply_K(g); trips += 1; d = np.abs(new - g).max(); g = new
        if d < tol * max(1.0, np.abs(g).max()): break
    return g, trips

# ---- layers on very many channels at once ----
def brick(a, th, ph, odd):
    """One layer: a phase on every channel, then a coupler of angle th on every pair of neighbours."""
    a = a * np.exp(1j * ph); n = a.size; lo = 1 if odd else 0; m = (n - lo) // 2; p = a[lo: lo + 2 * m].reshape(m, 2); c, s = np.cos(th[:m]), 1j * np.sin(th[:m])
    out = a.copy(); out[lo: lo + 2 * m: 2] = c * p[:, 0] + s * p[:, 1]; out[lo + 1: lo + 2 * m: 2] = s * p[:, 0] + c * p[:, 1]; return out
def lens(a): return np.fft.fft(a) / np.sqrt(a.size)
def lens_back(a): return np.fft.ifft(a) * np.sqrt(a.size)
def search(N, marked, passes=None):
    """Grover's search done with a wave: every channel lit equally; a pass = a half-wave dot on the marked
    channel, a lens, a mask that flips everything but the centre, a lens back."""
    a = np.full(N, 1 / np.sqrt(N), complex); passes = int(np.floor(np.pi / 4 * np.sqrt(N))) if passes is None else passes
    for _ in range(passes):
        a[marked] *= -1; A = lens(a); A[1:] *= -1; a = lens_back(A)
    return np.abs(a) ** 2, passes
def qubits_on_waves(k, layers, thetas):
    """The thread's circuit (a turn on every unit, then links along the line) on 2^k channels: a turn of unit
    q is a coupler between every two channels that differ in that bit; a link is a half-wave mask."""
    a = np.zeros(1 << k, complex); a[0] = 1; idx = np.arange(1 << k)
    for l in range(layers):
        for q in range(k):
            c, s = np.cos(thetas[l, q] / 2), np.sin(thetas[l, q] / 2); t = a.reshape((2,) * k); t = np.moveaxis(t, q, 0); t = np.stack([c * t[0] - s * t[1], s * t[0] + c * t[1]]); a = np.moveaxis(t, 0, q).reshape(-1)
        for q in range(k - 1): a = np.where(((idx >> (k - 1 - q)) & 1) & ((idx >> (k - 2 - q)) & 1), -a, a)
    return a

# ---- a stack of patterned layers that light crosses (in torch, so that it can be trained) ----
G, AP, PIX, DX, Z, CUT = 128, 64, 2, 0.5, 16.0, 0.85      # grid points, aperture, grid points a mask pixel, pitch, layer spacing (wavelengths), steepest wave kept (sine)
def transfer(z=Z):
    f = np.fft.fftfreq(G, DX); fx, fy = np.meshgrid(f, f, indexing='ij'); k = 1 - fx ** 2 - fy ** 2; ok = (fx ** 2 + fy ** 2 <= CUT ** 2) & (k > 0)
    return torch.tensor(np.where(ok, np.exp(2j * np.pi * z * np.sqrt(np.where(ok, k, 0))), 0), dtype=torch.complex64)
LO = (G - AP) // 2
def spots():
    """Ten square detectors (8 x 8 grid points each) in rows of 3, 4, 3 inside the aperture."""
    c = [(12, x) for x in (16, 32, 48)] + [(32, x) for x in (10, 24, 40, 54)] + [(52, x) for x in (16, 32, 48)]; m = torch.zeros(10, G, G)
    for k, (y, x) in enumerate(c): m[k, LO + y - 4: LO + y + 4, LO + x - 4: LO + x + 4] = 1
    return m
def lit(images):
    """8 x 8 pictures (values 0..16) as a lit transparency filling the aperture."""
    a = torch.tensor(images.reshape(-1, 8, 8) / 16.0, dtype=torch.float32).repeat_interleave(AP // 8, 1).repeat_interleave(AP // 8, 2); u = torch.zeros(a.shape[0], G, G, dtype=torch.complex64); u[:, LO: LO + AP, LO: LO + AP] = a.to(torch.complex64); return u
def forward(u, phases, H, SP, wall, shift=0):
    """The light through the stack: travel, mask, ..., travel; returns the light on each detector and the share of the entering light that lands on them."""
    e0 = (u.abs() ** 2).sum((1, 2))
    if shift: u = torch.roll(u, shift, 2)
    for p in phases:
        u = torch.fft.ifft2(torch.fft.fft2(u) * H); m = torch.zeros(G, G, dtype=torch.complex64); m[LO: LO + AP, LO: LO + AP] = torch.exp(1j * p.repeat_interleave(PIX, 0).repeat_interleave(PIX, 1)); u = u * m
    u = torch.fft.ifft2(torch.fft.fft2(u) * H) * wall; I = (u.abs() ** 2).unsqueeze(1); d = (I * SP).sum((2, 3)); return d, d.sum(1) / e0
def train(Xtr, ytr, layers, seed, epochs=40, lr=0.05, beta=12.0, batch=100, say=None):
    torch.manual_seed(seed); H = transfer(); SP = spots(); wall = torch.zeros(G, G); wall[LO: LO + AP, LO: LO + AP] = 1
    ph = [torch.nn.Parameter(torch.rand(AP // PIX, AP // PIX) * 2 * np.pi) for _ in range(layers)]; opt = torch.optim.Adam(ph, lr=lr) if layers else None; U = lit(Xtr); y = torch.tensor(ytr, dtype=torch.long); g = torch.Generator().manual_seed(seed)
    for ep in range(epochs if layers else 0):
        perm = torch.randperm(U.shape[0], generator=g); tot = 0.0
        for lo in range(0, U.shape[0], batch):
            idx = perm[lo: lo + batch]; d, eff = forward(U[idx], ph, H, SP, wall); loss = torch.nn.functional.cross_entropy(beta * d / d.sum(1, keepdim=True), y[idx]); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        if say and (ep % 10 == 9 or ep == 0): say(f"    round {ep + 1}: loss {tot / U.shape[0]:.3f}")
    return [p.detach() for p in ph], (H, SP, wall)
def test(X, y, ph, kit, noise=0.0, shift=0, seed=0):
    H, SP, wall = kit; g = torch.Generator().manual_seed(seed); ph = [p + noise * torch.randn(p.shape, generator=g) for p in ph] if noise else ph; right = 0; effs = []
    with torch.no_grad():
        for lo in range(0, X.shape[0], 200):
            d, eff = forward(lit(X[lo: lo + 200]), ph, H, SP, wall, shift); right += int((d.argmax(1).numpy() == y[lo: lo + 200]).sum()); effs.append(eff)
    return right / X.shape[0], float(torch.cat(effs).mean())

def lines(I, xs, dark, near):
    """Positions of the bright (or dark) lines nearest the middle: local peaks over 0.2 of the largest light
    (or local dips under 0.05 of it)."""
    w = 40; big = I.max(); pk = [i for i in range(w, I.size - w) if ((I[i] < 0.05 * big and I[i] == I[i - w: i + w + 1].min()) if dark else (I[i] > 0.2 * big and I[i] == I[i - w: i + w + 1].max()))]
    pos = xs[pk]; return np.sort(pos[np.argsort(np.abs(pos))[:near]])

def main():
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from two_lib import One
    MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'; SEED = 52 if MODE == 'run' else 900; D, W, ZS = (40.0, 8.0, 20000.0) if MODE == 'run' else (30.0, 6.0, 15000.0)
    rng = np.random.default_rng(SEED); T0 = time.time(); HOLD = {}
    def say(*a): print(*a, flush=True)
    def verdict(name, ok, text): HOLD[name] = bool(ok); say(f"  {name}: {'HOLD' if ok else 'FAIL'}. {text}")
    def rand_u(n): Q, R = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))); return Q * (np.diag(R) / np.abs(np.diag(R)))
    def rand_x(n): return rng.normal(size=n) + 1j * rng.normal(size=n)
    say(f"Experiment 52: a virtual wave computer. Mode: {MODE}; seed {SEED}.\n")

    say("V1. The waves.")
    worst_e = 0.0
    for n in (8, 64):
        cells, last = design(rand_u(n)); x = rand_x(n); worst_e = max(worst_e, abs(np.linalg.norm(through(cells, last, x)) / np.linalg.norm(x) - 1))
    N, dx = 1 << 16, 0.5; xs = (np.arange(N) - N // 2) * dx; slits = ((np.abs(xs - D / 2) < W / 2) | (np.abs(xs + D / 2) < W / 2)).astype(complex); start = travel(slits, 0.0, dx, cut=0.5); v = travel(start, ZS, dx, cut=0.5); I = np.abs(v) ** 2
    pos = lines(I, xs, False, 5); dk = lines(I, xs, True, 4); gaps = np.diff(dk); theory = ZS / D; back = travel(v, -ZS, dx, cut=0.5); rev = np.abs(back - start).max(); edge = I[: N // 16].sum() / I.sum()
    say(f"  (a) energy after a lossless mesh: off by {worst_e:.1e}")
    say(f"  (b) two slits {D:.0f} wavelengths apart, a screen {ZS:,.0f} away: bright lines at {', '.join(f'{p:+.1f}' for p in pos)}; dark lines at {', '.join(f'{p:+.1f}' for p in dk)}, apart {', '.join(f'{g:.1f}' for g in gaps)}; the textbook says {theory:.1f}; light near the ends of the ring {edge:.1e}")
    say(f"  (c) sent back: off by {rev:.1e}")
    verdict('V1', worst_e < 1e-9 and len(gaps) == 3 and np.abs(gaps / theory - 1).max() < 0.01 and rev < 1e-9, f"energy {worst_e:.1e}; dark lines' spacing within {np.abs(gaps / theory - 1).max() * 100:.2f}% of the textbook; return {rev:.1e}.")

    say("\nV2. Any matrix in one pass.")
    worst = 0.0
    for n in (8, 16, 32, 64):
        U = rand_u(n); cells, last = design(U); off = np.abs(matrix_of(cells, last, n) - U).max(); worst = max(worst, off); say(f"  {n} channels: {len(cells):,} programmable couplers; worst entry off by {off:.1e}")
    worst2 = 0.0
    for n in (16, 32):
        A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); dev = any_matrix(A); x = rand_x(n); off = np.abs(device(dev, x) - A @ x).max() / np.abs(A @ x).max(); worst2 = max(worst2, off); say(f"  any matrix, {n} channels (mesh, {n} attenuators, mesh: {n * (n - 1):,} couplers): off by {off:.1e}")
    verdict('V2', worst < 1e-9 and worst2 < 1e-9, f"lossless matrices within {worst:.1e}, any matrix within {worst2:.1e}.")

    say("\nV3. A loop that solves equations (16 unknowns).")
    trips_all = []; ok3 = True
    for kappa in (10, 100, 1000):
        n = 16; Q = rand_u(n); lam = np.linspace(1, kappa, n); A = (Q * lam) @ Q.conj().T; b = rand_x(n); K = np.eye(n) - A / lam.max(); dev = any_matrix(K); g, trips = loop(lambda g: K @ g, b / lam.max()); off = np.abs(g - np.linalg.solve(A, b)).max() / np.abs(g).max(); bound = np.log(1e-13) / np.log(1 - 1 / kappa)
        dev_gap = np.abs(loop(lambda g: device(dev, g), b / lam.max(), most=100)[0] - loop(lambda g: K @ g, b / lam.max(), most=100)[0]).max(); trips_all.append(trips); ok3 &= off < 1e-8 and trips <= bound and dev_gap < 1e-9
        say(f"  difficulty {kappa:>5,}: settled after {trips:,} round trips (bound {bound:,.0f}); off the ordinary solution by {off:.1e}; the loop's device as a mesh agrees with its matrix within {dev_gap:.1e} (100 trips)")
    verdict('V3', ok3 and trips_all[1] > 5 * trips_all[0] and trips_all[2] > 5 * trips_all[1], f"round trips {trips_all[0]:,}, {trips_all[1]:,}, {trips_all[2]:,}.")

    say("\nV4. A stack of patterned layers that learns to read digits.")
    d = load_digits(); perm = rng.permutation(1797); tr, te = perm[:1347], perm[1347:]; X, y = d.data, d.target
    line = LogisticRegression(max_iter=5000).fit(X[tr] / 16, y[tr]).score(X[te] / 16, y[te]); small = MLPClassifier((64,), max_iter=2000, random_state=SEED).fit(X[tr] / 16, y[tr]).score(X[te] / 16, y[te]); acc = {}
    for layers in (0, 1, 3):
        t0 = time.time(); ph, kit = train(X[tr], y[tr], layers, SEED, epochs=30); a_tr, _ = test(X[tr], y[tr], ph, kit); a_te, eff = test(X[te], y[te], ph, kit); acc[layers] = a_te
        say(f"  the stack with {layers} masks ({layers * 1024:,} phases): seen digits {a_tr * 100:.1f}%, unseen {a_te * 100:.1f}%; share of the light that lands on the detectors {eff * 100:.1f}%; {time.time() - t0:.0f} s")
        if layers == 3:
            say("    masks made wrongly by 0.2, 0.5, 1.0 radians: unseen " + ", ".join(f"{test(X[te], y[te], ph, kit, noise=s, seed=SEED)[0] * 100:.1f}%" for s in (0.2, 0.5, 1.0)))
            say("    the picture moved sideways by 0.5, 1, 2 wavelengths: unseen " + ", ".join(f"{test(X[te], y[te], ph, kit, shift=s)[0] * 100:.1f}%" for s in (1, 2, 4)))
    say(f"  a straight line: unseen {line * 100:.1f}%; an ordinary small network: unseen {small * 100:.1f}%")
    verdict('V4', acc[3] >= 0.90 and acc[0] < 0.20 and small >= acc[3], f"3 masks {acc[3] * 100:.1f}%, no mask {acc[0] * 100:.1f}%, 1 mask {acc[1] * 100:.1f}%; the straight line {line * 100:.1f}%, the ordinary network {small * 100:.1f}%.")

    say("\nV5. Quantum routines on waves.")
    ok5 = True
    for N in (1 << 10, 1 << 15, 1 << 20):
        t0 = time.time(); m = int(rng.integers(N)); I, p = search(N, m); ok5 &= I[m] >= 0.99 and int(np.argmax(I)) == m; say(f"  search among {N:>9,} channels: {p:,} passes; light on the marked channel {I[m] * 100:.2f}%; {time.time() - t0:.1f} s")
    k, L = 10, 4; th = rng.uniform(0, np.pi, (L, k)); a = qubits_on_waves(k, L, th); mach = One(k, seed=SEED)
    for l in range(L):
        for q in range(k): mach.turn(q, th[l, q])
        for q in range(k - 1): mach.link(q, q + 1)
    mach.run(force='list'); gap = float(np.abs(np.abs(np.asarray(mach.psi).reshape(-1)) ** 2 - np.abs(a) ** 2).max()); say(f"  the thread's circuit, 10 units, 4 layers, on 1,024 channels: largest gap from the machine's list {gap:.1e}")
    verdict('V5', ok5 and gap < 1e-9, "the marked channel took the light at all three sizes; the circuit matches." if ok5 and gap < 1e-9 else f"search ok {ok5}; gap {gap:.1e}.")

    say("\nV6. What the twin costs.")
    per = {}
    for e in (16, 18, 20, 22):
        N = 1 << e; a = np.full(N, 1 / np.sqrt(N), complex); th = rng.uniform(0, np.pi, N // 2); ph = rng.uniform(0, 2 * np.pi, N); t0 = time.time()
        for r in range(20): a = brick(a, th, ph, r % 2)
        dt = (time.time() - t0) / 20; per[e] = dt / N; say(f"  {N:>9,} channels: {dt * 1e3:7.1f} ms a layer ({dt / N * 1e9:.0f} billionths of a second a channel); energy {np.sum(np.abs(a) ** 2):.9f}")
    n = 64; A = rng.normal(size=(n, n)); dev = any_matrix(A); x = rng.normal(size=n); t0 = time.time(); device(dev, x); t1 = time.time() - t0; t0 = time.time()
    for _ in range(2000): A @ x
    t2 = (time.time() - t0) / 2000; ratio = max(per.values()) / min(per.values()); say(f"  multiplying by a 64 x 64 matrix: the twin {t1 * 1e3:.1f} ms, plain multiplication {t2 * 1e6:.2f} millionths of a second: the twin is {t1 / t2:,.0f} times slower")
    verdict('V6', ratio < 3 and t1 / t2 >= 100, f"time a channel within {ratio:.1f} times from 65,536 to 4,194,304 channels; the twin {t1 / t2:,.0f} times slower than plain multiplication.")
    say("  channels a wave computer needs to hold k tangled units, the twin's time for one layer, and the size at one channel a square micrometre:")
    for kq in (10, 20, 30, 50, 100):
        ch = 2.0 ** kq; sec = ch * per[22]; t = f"{sec:.2g} s" if sec < 3600 else (f"{sec / 3600:.2g} hours" if sec < 86400 * 365 else f"{sec / 86400 / 365:.2g} years"); area = ch * 1e-12
        say(f"    {kq:>3} units: {ch:.3g} channels; {t}; {area:.2g} square metres" + (f" ({area / 5.1e14:,.0f} times the Earth's surface)" if area > 5.1e14 else ""))

    say("\nV7. Imperfect parts.")
    row = []
    for n in (8, 16, 32, 64):
        f = []
        for r in range(5): U = rand_u(n); cells, last = design(U); M = matrix_of(cells, last, n, rng.normal(0, 0.02, (len(cells), 2))); f.append(abs(np.trace(U.conj().T @ M)) ** 2 / n ** 2)
        row.append(float(np.mean(f)))
    say("  couplers off by 0.02 radians: likeness to the design at 8, 16, 32, 64 channels: " + ", ".join(f"{x:.4f}" for x in row))
    verdict('V7', row[0] > row[1] > row[2] > row[3] and row[3] < 0.99, f"{row[0]:.4f}, {row[1]:.4f}, {row[2]:.4f}, {row[3]:.4f}.")
    say(f"\nSummary: {sum(HOLD.values())} of {len(HOLD)} readings hold: " + ", ".join(f"{k} {'HOLD' if v else 'FAIL'}" for k, v in sorted(HOLD.items())) + f". {time.time() - T0:.0f} s. A simulation: nothing was built and nothing ran on light.")

if __name__ == '__main__': main()
