"""Experiment 54: a real problem for the wave computer: reading handwritten digits with light.
The person: "give the wave computer a real problem to solve". The problem is the one a real wave computer was
built for: Lin, Rivenson, Yardimci, Veli, Jarrahi, Ozcan, "All-optical machine learning using diffractive deep
neural networks", Science 361, 1004 (2018; arXiv 1804.08711, read for this file). They trained in a computer,
then 3D-printed, five phase-only plates, 8 x 8 cm, 30 mm apart, 0.2 million neurons in all, lit at 0.4 THz
(wavelength 0.75 mm); a handwritten digit is the lit object, ten detector regions sit behind the last plate,
and the brightest names the digit. Their figures: trained on about 55,000 of the standard digits (MNIST),
91.75% of the 10,000 test digits named right in the computer, 38 to 53% of the output light on the right
detector; printed, the plates agreed with the computer on 88% of 50 printed digits (chosen among those the
computer had right); each plate absorbed about 51% of the power. Later work of the same group reports about
97% for five phase-only plates with another training rule, and trains plates while moving them so that they
survive being out of line (both from memory and a web search's report; neither read here).
Here the same device is built in the virtual wave computer of experiment 52 at HALF its width: plates of
100 x 100 neurons (50,000 neurons in all, a quarter of theirs), each neuron 0.5333 wavelengths as theirs,
plates 20 wavelengths apart (theirs 40, so the angles are the same). The full size was timed and is out of
reach on this computer (about 3 s a batch of 100 digits, hours a round). Nothing was printed and nothing ran
on light; nothing here is new to science.

Usage: python -I light_run.py DATA            the run (seed 54): trains on the first 55,000 training digits,
                                              6 rounds a design, and reads the 10,000 test digits once
       python -I light_run.py DATA practice   the practice pass (seed 900): trains on 10,000 of those 55,000,
                                              3 rounds, and reads the 5,000 training digits kept aside; it
                                              makes no use of the test digits
DATA is the folder with the four MNIST files as downloaded (checked against the checksums below; the files
are not in the repository).

Fixed before the run: free space by the angular-spectrum rule on a window of 200 x 200 points with the
plate's opening in the middle and everything outside it blocked at every plate (waves steeper than sine
0.93 dropped, so no light goes round the window); the digit lit as a transparency, 3 x 3 points a picture
pixel; ten square detectors of 8 x 8 points in rows of 3, 4, 3; every plate starts flat (no delay anywhere);
training by Adam (step 0.05, batches of 100) on cross-entropy of 12 x each detector's share of the
detectors' light, less 0.3 x the logarithm of the share of the output light that reaches the detectors (so
that the light is not thrown away). Two designs, the same but for one thing: PLAIN is trained with its
plates in place; STURDY is trained while shaken (at every batch each plate is moved sideways by a drawn -1,
0 or +1 neuron each way). Imperfect hardware, each case drawn 4 times (mean and worst given): plates
printed wrongly (every neuron's delay off by a drawn 0.2, 0.5 or 1.0 radian); plates out of line (each
moved by a drawn whole number of neurons up to 1, or up to 3, each way; a neuron is 0.4 mm in the printed
device); absorption that grows with thickness (amplitude exp(-0.1135 x thickness), thickness the delay
counted from its thinnest point half a turn under flat, so a flat plate passes 49% of the power: a simple
model of mine, not the paper's measurement); and "as printed": 0.2 radian, up to 1 neuron and absorption
together. "Agreement" is the paper's measure: of the digits the perfect design names right, the share the
imperfect one names right too. Beside it, on the same digits: a straight line (logistic regression) and an
ordinary small network (784, 128, 10).

Readings, fixed before the run
L1  The data and the device are what they should be: the four files match their checksums (60,000 and
    10,000 digits of 28 x 28); free space keeps a smooth beam's energy within 1e-4 and gives its width after
    one gap within 1% of the textbook's.
L2  The plain design names at least 91.75% of the 10,000 test digits right: the paper's own figure for its
    full-size design in its computer.
L3  At least 15% of the light that leaves the last plate's opening lands on the right detector (the paper:
    38 to 53%).
L4  The plain design shrugs off printing errors and absorption but not being out of line: delays off by 0.5
    radian cost under 3 points (mean of 4 draws), absorption under 2 points, and plates out of line by up to
    1 neuron cost 10 points or more.
L5  Training while shaken buys sturdiness and costs accuracy: out of line by up to 1 neuron the sturdy
    design loses under 5 points; as printed its agreement with its own perfect reading is at least 88% (the
    paper's printed figure); and with its plates in place it names fewer digits right than the plain design.
L6  An ordinary small network names at least as many test digits right as the plain plates, and the plain
    plates more than a straight line.

Known before the run (the practice pass and what came before it)
- Timing: at half width a batch of 100 digits forward and back takes about 0.2 s (a round of 55,000 about
  two minutes); at the paper's full width 3 s a batch.
- First guesses that practice showed wrong. (1) The first practice pass (out/light_practice.out, as it ran)
  started every plate from random delays: 92.98% of the practice digits named right, and L4 FAILED there:
  with each plate one neuron out of line it named about 9% (blind guessing), and "as printed" 6% where I
  had set a mark of 88% agreement. A plate that starts random keeps neighbours with unrelated delays, so
  moving it by one neuron scrambles it. (2) A scratch comparison on the practice digits: random start
  trained while shaken did not learn at all (9.6%); flat start, plates in place: 93.14%, and 36 to 79% with
  a neuron out of line; flat start, shaken: 87.30%, and 82 to 86% out of line. So every plate starts flat
  and the run has two designs. (3) The first absorption rule counted thickness from zero delay, which is
  where a flat-start plate's delays sit, so the plate's thickness step ran through its most used delays; a
  designer would not put it there: thickness is counted from half a turn under flat. (4) Without the
  efficiency term 5.8% of the light reached the right detector, with it 20.1%, at about one point less
  accuracy.
- The second practice pass (out/light_practice2.out; 10,000 digits, 3 rounds, read on 5,000 kept aside): 6
  of 6. Plain 93.14%, 26.5% of the light on the right detector; 0.5 radian cost 0.88 points, absorption
  none, one neuron out of line 37 points (55.93% named right), as printed 54.39%. Sturdy 87.30% in place,
  82.93% out of line (4.37 points, close to L5's mark of 5), as printed 83.12% (agreement 92.67%). A
  straight line 92.26%, an ordinary small network 94.48%.
- The marks were set after practice. The run trains on five and a half times the digits for twice the
  rounds, so its figures should come out somewhat higher; how much is not known.
- No practice or scratch run made any use of the 10,000 test digits; the run reads them once.
- Limits: half the paper's width; scalar waves through thin plates, no reflections; a plate can be out of
  line only by whole neurons here (0.4 mm in the printed device; a careful print is probably closer than
  that, which this grid cannot show); the absorption rule is mine; one seed. Reading these digits is an
  easy, solved problem (ordinary networks pass 99%), and the twin is slower than an ordinary network: what
  is tested is whether the virtual wave computer can design a device that a real one was built as.
"""
import gzip, hashlib, os, sys, time, numpy as np, torch

SHA = {'train-images-idx3-ubyte.gz': '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609', 'train-labels-idx1-ubyte.gz': '3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c',
       't10k-images-idx3-ubyte.gz': '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6', 't10k-labels-idx1-ubyte.gz': 'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6'}
def load(folder):
    """The standard handwritten digits (MNIST) from the four downloaded files, read as plain bytes."""
    out = {}
    for name, sha in SHA.items():
        raw = open(os.path.join(folder, name), 'rb').read(); assert hashlib.sha256(raw).hexdigest() == sha, name; b = gzip.decompress(raw); magic = int.from_bytes(b[:4], 'big'); n = int.from_bytes(b[4:8], 'big')
        out[name] = np.frombuffer(b, np.uint8, offset=16).reshape(n, 28, 28) if magic == 2051 else np.frombuffer(b, np.uint8, offset=8)
        assert magic in (2051, 2049) and out[name].shape[0] == n
    return out['train-images-idx3-ubyte.gz'], out['train-labels-idx1-ubyte.gz'], out['t10k-images-idx3-ubyte.gz'], out['t10k-labels-idx1-ubyte.gz']

class Stack:
    """The printed digit reader of Lin and others (2018), in wavelengths: phase-only plates of N x N neurons
    0.5333 wavelengths wide (0.4 mm at 0.75 mm), Z wavelengths apart, light of one colour, ten detectors."""
    DX = 0.4 / 0.75
    def __init__(s, N, Z, layers=5, cut=0.93):
        s.N, s.Z, s.L = N, Z, layers; s.G = 2 * N; s.lo = N // 2; G = s.G; f = np.fft.fftfreq(G, s.DX); fx, fy = np.meshgrid(f, f, indexing='ij'); k = 1 - fx ** 2 - fy ** 2; ok = (fx ** 2 + fy ** 2 <= cut ** 2) & (k > 0)
        s.H = torch.tensor(np.where(ok, np.exp(2j * np.pi * Z * np.sqrt(np.where(ok, k, 0))), 0), dtype=torch.complex64); s.wall = torch.zeros(G, G); s.wall[s.lo: s.lo + N, s.lo: s.lo + N] = 1
        s.ph = [torch.nn.Parameter(torch.zeros(N, N)) for _ in range(layers)]              # every plate starts flat
        d = max(2, round(N * 0.08)); rows = [(0.22, (0.25, 0.5, 0.75)), (0.5, (0.17, 0.39, 0.61, 0.83)), (0.78, (0.25, 0.5, 0.75))]; s.spots = torch.zeros(10, G, G); k = 0
        for y, xs in rows:
            for x in xs: cy, cx = s.lo + round(y * N), s.lo + round(x * N); s.spots[k, cy - d // 2: cy - d // 2 + d, cx - d // 2: cx - d // 2 + d] = 1; k += 1
        s.scale = (N * 84 // 100) // 28                      # grid points a picture pixel: the digit fills about 84% of the opening
    def lit(s, imgs):
        a = torch.tensor(np.asarray(imgs), dtype=torch.float32) / 255.0; a = a.repeat_interleave(s.scale, 1).repeat_interleave(s.scale, 2); w = a.shape[1]; o = s.lo + (s.N - w) // 2
        u = torch.zeros(a.shape[0], s.G, s.G, dtype=torch.complex64); u[:, o: o + w, o: o + w] = a.to(torch.complex64); return u
    def plates(s, ph, loss=0.0, shifts=None):
        """Each plate as the light meets it. loss: absorption that grows with thickness (amplitude exp(-loss x
        thickness), thickness counted from half a turn under flat); shifts: each plate moved sideways by whole neurons."""
        out = []
        for l, p in enumerate(ph):
            t = torch.exp(1j * p) * (torch.exp(-loss * ((p + np.pi) % (2 * np.pi))) if loss else 1.0)
            m = torch.zeros(s.G, s.G, dtype=torch.complex64); m[s.lo: s.lo + s.N, s.lo: s.lo + s.N] = t
            if shifts is not None: m = torch.roll(m, (int(shifts[l][0]), int(shifts[l][1])), (0, 1))
            out.append(m)
        return out
    def forward(s, u, plates, field=False):
        for m in plates: u = torch.fft.ifft2(torch.fft.fft2(u) * s.H) * m
        u = torch.fft.ifft2(torch.fft.fft2(u) * s.H); I = u.abs() ** 2; d = (I.unsqueeze(1) * s.spots).sum((2, 3)); tot = (I * s.wall).sum((1, 2))
        return (d, tot, I) if field else (d, tot)
    def train(s, X, y, epochs, seed, lr=0.05, beta=12.0, eff=0.0, batch=100, say=None, shake=0):
        opt = torch.optim.Adam(s.ph, lr=lr); g = torch.Generator().manual_seed(seed); yt = torch.tensor(np.asarray(y), dtype=torch.long); n = len(yt)
        for ep in range(epochs):
            perm = torch.randperm(n, generator=g); tot = 0.0; t0 = time.time()
            for lo in range(0, n, batch):
                idx = perm[lo: lo + batch]; sh = torch.randint(-shake, shake + 1, (s.L, 2), generator=g).tolist() if shake else None; d, T = s.forward(s.lit(X[idx.numpy()]), s.plates(s.ph, shifts=sh)); share = d / d.sum(1, keepdim=True); loss = torch.nn.functional.cross_entropy(beta * share, yt[idx])
                if eff: loss = loss - eff * torch.log(d.sum(1) / T).mean()
                opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
            if say: say(f"    round {ep + 1}: loss {tot / n:.3f}; {time.time() - t0:.0f} s")
    def test(s, X, y, noise=0.0, loss=0.0, shift=0, seed=0, give=False):
        g = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed); ph = [p.detach() + (noise * torch.randn(p.shape, generator=g) if noise else 0) for p in s.ph]
        shifts = [(rng.integers(-shift, shift + 1), rng.integers(-shift, shift + 1)) for _ in ph] if shift else None; P = s.plates(ph, loss, shifts); pred = []; right_share = []; det_share = []
        with torch.no_grad():
            for lo in range(0, len(y), 200):
                d, T = s.forward(s.lit(X[lo: lo + 200]), P); yy = torch.tensor(np.asarray(y[lo: lo + 200]), dtype=torch.long); pred.append(d.argmax(1).numpy()); right_share.append((d[torch.arange(len(yy)), yy] / T).numpy()); det_share.append((d.sum(1) / T).numpy())
        pred = np.concatenate(pred); res = dict(acc=float((pred == np.asarray(y)).mean()), right=float(np.concatenate(right_share).mean()), det=float(np.concatenate(det_share).mean()))
        return (res, pred) if give else res

LOSS, DRAWS = 0.1135, 4
CASES = (('printed wrongly by 0.2 radian', dict(noise=0.2)), ('printed wrongly by 0.5 radian', dict(noise=0.5)), ('printed wrongly by 1.0 radian', dict(noise=1.0)), ('out of line by up to 1 neuron', dict(shift=1)),
         ('out of line by up to 3 neurons', dict(shift=3)), ('absorption', dict(loss=LOSS)), ('as printed (0.2 radian, 1 neuron, absorption)', dict(noise=0.2, shift=1, loss=LOSS)))

def imperfect(s, X, y, pred0, seed, say):
    """The design on imperfect hardware: each case drawn DRAWS times; mean and worst share named right, mean agreement."""
    y = np.asarray(y); ok0 = pred0 == y; rows = {}
    for name, kw in CASES:
        acc, agree, right = [], [], []
        for k in range(1 if name == 'absorption' else DRAWS): r, p = s.test(X, y, seed=seed * 10 + k, give=True, **kw); acc.append(r['acc']); agree.append(float((p[ok0] == y[ok0]).mean())); right.append(r['right'])
        rows[name] = dict(acc=float(np.mean(acc)), worst=float(np.min(acc)), agree=float(np.mean(agree)), right=float(np.mean(right)))
        say(f"  {name:<46}: {rows[name]['acc'] * 100:6.2f}% named right (worst draw {rows[name]['worst'] * 100:6.2f}%); agreement {rows[name]['agree'] * 100:6.2f}%; light on the right detector {rows[name]['right'] * 100:5.1f}%")
    return rows

def ordinary(Xtr, ytr, Xte, yte, seed):
    """An ordinary small network on the same digits (784, 128, 10; 5 rounds of Adam)."""
    torch.manual_seed(seed); net = torch.nn.Sequential(torch.nn.Linear(784, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10)); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    A = torch.tensor(Xtr.reshape(-1, 784) / 255.0, dtype=torch.float32); b = torch.tensor(np.asarray(ytr), dtype=torch.long); g = torch.Generator().manual_seed(seed)
    for ep in range(5):
        perm = torch.randperm(len(b), generator=g)
        for lo in range(0, len(b), 100): idx = perm[lo: lo + 100]; loss = torch.nn.functional.cross_entropy(net(A[idx]), b[idx]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return float((net(torch.tensor(Xte.reshape(-1, 784) / 255.0, dtype=torch.float32)).argmax(1).numpy() == np.asarray(yte)).mean())

def picture(s, X, y, path):
    """One digit, the first plate and the light on the detectors, as a picture file."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    with torch.no_grad(): d, T, I = s.forward(s.lit(X[:1]), s.plates([p.detach() for p in s.ph]), field=True)
    a, b = s.lo, s.lo + s.N; fig, ax = plt.subplots(1, 4, figsize=(13, 3.6), dpi=160)
    ax[0].imshow(X[0], cmap='gray'); ax[0].set_title(f"1. A handwritten digit goes in (a {int(y[0])})", fontsize=10)
    ax[1].imshow((s.ph[0].detach().numpy() + np.pi) % (2 * np.pi), cmap='twilight'); ax[1].set_title("2. The first of five patterned plates", fontsize=10)
    ax[2].imshow(I[0, a:b, a:b].numpy(), cmap='magma'); ax[2].set_title("3. The light that comes out", fontsize=10)
    for k in range(10):
        ys, xs = np.nonzero(s.spots[k].numpy()); ax[2].add_patch(plt.Rectangle((xs.min() - a - 0.5, ys.min() - a - 0.5), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, fill=False, edgecolor='white', linewidth=0.8)); ax[2].text(xs.mean() - a, ys.min() - a - 2.5, str(k), color='white', ha='center', va='bottom', fontsize=8)
    share = (d[0] / d[0].sum()).numpy(); ax[3].bar(range(10), share * 100, color='#4c6a92'); ax[3].set_xticks(range(10)); ax[3].set_xlabel("detector"); ax[3].set_ylabel("share of the detectors' light, %"); ax[3].set_title(f"4. The brightest detector is the answer: {int(share.argmax())}", fontsize=10)
    for k in (0, 1, 2): ax[k].set_xticks([]); ax[k].set_yticks([])
    for sp in ('top', 'right'): ax[3].spines[sp].set_visible(False)
    fig.suptitle("A simulation: nothing was printed and nothing ran on light", fontsize=8, y=0.02, color='#555555'); fig.tight_layout(); fig.savefig(path); plt.close(fig)

def main():
    from sklearn.linear_model import LogisticRegression
    DATA = sys.argv[1]; MODE = sys.argv[2] if len(sys.argv) > 2 else 'run'; SEED = 54 if MODE == 'run' else 900; T0 = time.time(); HOLD = {}
    def say(*a): print(*a, flush=True)
    def verdict(name, ok, text): HOLD[name] = bool(ok); say(f"  {name}: {'HOLD' if ok else 'FAIL'}. {text}")
    say(f"Experiment 54: reading handwritten digits with light. Mode: {MODE}; seed {SEED}.\n")
    Xall, yall, Xt, yt = load(DATA); rng = np.random.default_rng(SEED)
    if MODE == 'run': tr = np.arange(55000); Xte, yte = Xt, yt; rounds = 6; what = "the 10,000 test digits"
    else: tr = np.sort(rng.permutation(55000)[:10000]); Xte, yte = Xall[55000:], yall[55000:]; rounds = 3; what = "the 5,000 training digits kept aside (practice)"
    Xtr, ytr = Xall[tr], yall[tr]; yte = np.asarray(yte)

    say("L1. The data and the device.")
    s = Stack(100, 20.0); x = (torch.arange(s.G) - s.G / 2) * s.DX; beam = torch.exp(-(x[:, None] ** 2 + x[None, :] ** 2) / (2 * 6.0 ** 2)).to(torch.complex64)[None]; out = torch.fft.ifft2(torch.fft.fft2(beam) * s.H)
    e_off = abs(float((out.abs() ** 2).sum() / (beam.abs() ** 2).sum()) - 1); w0 = float(((beam.abs() ** 2)[0].sum(1) * x ** 2).sum() / (beam.abs() ** 2).sum()) ** 0.5; w1 = float(((out.abs() ** 2)[0].sum(1) * x ** 2).sum() / (out.abs() ** 2).sum()) ** 0.5; w_th = (w0 ** 2 + (s.Z / (4 * np.pi * w0)) ** 2) ** 0.5
    say(f"  the four files match their checksums: {Xall.shape[0]:,} training and {Xt.shape[0]:,} test digits of 28 x 28; each digit 0-9 appears {np.bincount(yall).min():,} to {np.bincount(yall).max():,} times in training")
    say(f"  the device: {s.L} plates of {s.N} x {s.N} neurons ({s.L * s.N * s.N:,} in all; the printed one {5 * 200 * 200:,}), each {s.DX:.4f} wavelengths, plates {s.Z:.0f} wavelengths apart; a picture pixel is {s.scale} x {s.scale} points; a detector {int(s.spots[0].sum())} points")
    say(f"  a smooth beam after one gap: energy off by {e_off:.1e}; its width went from {w0:.3f} to {w1:.3f} wavelengths, the textbook says {w_th:.3f}")
    verdict('L1', Xall.shape == (60000, 28, 28) and Xt.shape == (10000, 28, 28) and e_off < 1e-4 and abs(w1 / w_th - 1) < 0.01, f"data as recorded; energy {e_off:.1e}; beam width within {abs(w1 / w_th - 1) * 100:.2f}% of the textbook.")

    say(f"\nL2. Learning, the plain design: {len(ytr):,} digits, {rounds} rounds.")
    t0 = time.time(); s.train(Xtr, ytr, rounds, SEED, eff=0.3, say=say); t_train = time.time() - t0; base, pred0 = s.test(Xte, yte, give=True); seen = s.test(Xtr[:5000], ytr[:5000])
    say(f"  trained in {t_train / 60:.1f} minutes. Digits it learned from: {seen['acc'] * 100:.2f}% named right. {what}: {base['acc'] * 100:.2f}% named right ({int(round(base['acc'] * len(yte))):,} of {len(yte):,})")
    say("  the paper's own figure, full size, in its computer: 91.75% of the 10,000 test digits")
    verdict('L2', base['acc'] >= L2_MARK, f"{base['acc'] * 100:.2f}% against the mark of {L2_MARK * 100:.2f}%.")

    say("\nL3. Where the light goes.")
    say(f"  of the light that leaves the last plate's opening, {base['right'] * 100:.1f}% lands on the right detector and {base['det'] * 100:.1f}% on the ten detectors together (the paper: 38 to 53% on the right one)")
    verdict('L3', base['right'] >= L3_MARK, f"{base['right'] * 100:.1f}% on the right detector against the mark of {L3_MARK * 100:.0f}%.")

    say(f"\nL4. The plain design on imperfect hardware ({DRAWS} draws a case; agreement = of the digits the perfect design names right, the share still named right).")
    rows = imperfect(s, Xte, yte, pred0, SEED, say); c05 = (base['acc'] - rows['printed wrongly by 0.5 radian']['acc']) * 100; cab = (base['acc'] - rows['absorption']['acc']) * 100; cmv = (base['acc'] - rows['out of line by up to 1 neuron']['acc']) * 100
    verdict('L4', c05 < L4_PRINT and cab < L4_ABSORB and cmv >= L4_MOVED, f"printing errors of 0.5 radian cost {c05:.2f} points (mark: under {L4_PRINT}); absorption {cab:.2f} (under {L4_ABSORB}); one neuron out of line {cmv:.2f} (mark: {L4_MOVED} or more).")

    say(f"\nL5. The sturdy design: the same plates trained while shaken by up to 1 neuron; {len(ytr):,} digits, {rounds} rounds.")
    s2 = Stack(100, 20.0); t0 = time.time(); s2.train(Xtr, ytr, rounds, SEED, eff=0.3, shake=1, say=say); t_train2 = time.time() - t0; base2, pred2 = s2.test(Xte, yte, give=True)
    say(f"  trained in {t_train2 / 60:.1f} minutes. {what}, plates in place: {base2['acc'] * 100:.2f}% named right; light on the right detector {base2['right'] * 100:.1f}%")
    rows2 = imperfect(s2, Xte, yte, pred2, SEED, say); cmv2 = (base2['acc'] - rows2['out of line by up to 1 neuron']['acc']) * 100; ap = rows['as printed (0.2 radian, 1 neuron, absorption)']; ap2 = rows2['as printed (0.2 radian, 1 neuron, absorption)']
    say(f"  as printed, the plain design names {ap['acc'] * 100:.2f}% right and the sturdy one {ap2['acc'] * 100:.2f}%; the paper's printed plates agreed with its computer on 88% of 50 printed digits")
    verdict('L5', cmv2 < L5_MOVED and ap2['agree'] >= L5_AGREE and base2['acc'] < base['acc'], f"one neuron out of line costs the sturdy design {cmv2:.2f} points (mark: under {L5_MOVED}); as printed its agreement is {ap2['agree'] * 100:.2f}% (mark: {L5_AGREE * 100:.0f}%); in place it names {base2['acc'] * 100:.2f}% against the plain design's {base['acc'] * 100:.2f}% (mark: lower).")

    say("\nL6. Ordinary learners on the same digits.")
    t0 = time.time(); line = LogisticRegression(max_iter=300).fit(Xtr.reshape(-1, 784) / 255.0, ytr).score(Xte.reshape(-1, 784) / 255.0, yte); t_line = time.time() - t0; t0 = time.time(); small = ordinary(Xtr, ytr, Xte, yte, SEED); t_small = time.time() - t0
    say(f"  a straight line: {line * 100:.2f}% ({t_line:.0f} s to train); an ordinary small network: {small * 100:.2f}% ({t_small:.0f} s to train); the plain plates: {base['acc'] * 100:.2f}% ({t_train:.0f} s to train); the sturdy plates: {base2['acc'] * 100:.2f}%")
    verdict('L6', small >= base['acc'] and base['acc'] > line, f"the ordinary network {small * 100:.2f}%, the plain plates {base['acc'] * 100:.2f}%, the straight line {line * 100:.2f}%.")

    say("\nWhat it costs (reported, not a reading).")
    t0 = time.time(); s.test(Xte[:2000], yte[:2000]); per = (time.time() - t0) / 2000; length_mm = (s.L + 1) * s.Z * 0.75
    say(f"  the twin reads a digit in {per * 1e3:.1f} thousandths of a second on this computer; in a printed copy the light would cross the {length_mm:.0f} mm of plates in {length_mm / 299.79:.2f} billionths of a second, with no power but the lamp")
    if MODE == 'run':
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'light_reads_digit.png'); picture(s, Xte, yte, path); say("  a picture of the first test digit going through the plain design: out/light_reads_digit.png")
    say(f"\nSummary: {sum(HOLD.values())} of {len(HOLD)} readings hold: " + ", ".join(f"{k} {'HOLD' if v else 'FAIL'}" for k, v in sorted(HOLD.items())) + f". {time.time() - T0:.0f} s. A simulation: nothing was printed and nothing ran on light.")

L2_MARK, L3_MARK, L4_PRINT, L4_ABSORB, L4_MOVED, L5_MOVED, L5_AGREE = 0.9175, 0.15, 3.0, 2.0, 10.0, 5.0, 0.88
if __name__ == '__main__': main()
