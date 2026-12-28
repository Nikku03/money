"""Experiment 53, part 2: the model as the simulator, scored.
guess_pred.py holds 33 answers the language model gave by reasoning alone, committed (ae15352) before this
file existed. This file computes each answer with the parts of the virtual wave computer (wave_run.py) and
scores them. Known science throughout; a simulation; nothing ran on light.

Usage: python guess_run.py            the run: the 33 questions as asked, scored once
       python guess_run.py practice   the same program on OTHER numbers (other slits, sizes, seeds), with no
                                      scoring: it only shows that the program runs. It was run after the
                                      answers were committed, so it could not shape them.

Readings, fixed in guess_pred.py before any run (what the model expected of itself):
  M1  where a rule exists (A):                 7 or more right of 8
  M2  where a pattern or trend exists (B):     8 or more right of 13
  M3  small sums by hand (C):                  2 of 2
  M4  where only the sums give it (D):         at chance, 3 or fewer right of 10 (blind guessing expects 0.94)

Fixed here, before the run, where guess_pred.py says only "drawn": the dice of B1-B3 are seed 53, of B10
seed 5310, of B11 seed 5311; the digits of B12 and B13 are split by seed 53 and trained from seed 53; the
marked channel of the search is 1,234; a dark line is a dip under 0.05 of the brightest light; A1 is the mean
of the three gaps between the four dark lines nearest the middle, A2 and A6 the mean distance of the two
nearest.

Known before the run: the first practice pass (out/guess_practice.out, kept as it ran, on other numbers)
showed a flaw in this program, not in the answers: a slit "12 wide" was drawn as 23 points half a wavelength
apart, 11.5 wide, because the points sat on the slit's edges, and its first dark line came at 1,310 where a
slit 12 wide gives 1,254. The points now sit half a step off the middle, so a slit of width w is exactly
w / 0.5 points (second practice pass: out/guess_practice2.out). This changes what the program computes for
A2 (and A1 and A6 by under half a percent); guess_pred.py was not touched. Nothing else was changed.
"""
import sys, time, numpy as np
sys.path.insert(0, '.')
from wave_run import travel, cell, design, matrix_of, through, loop, brick, lens, search, train, test
from guess_pred import PRED, HOW

RUN = dict(slits=(50.0, 10.0, 30000.0), slit=(20.0, 30000.0), delay=1.0, off=0.1, search=(4096, (50, 25, 100)), focus=(2000.0, 200.0), speckle=(4096, 53), period=40,
           walk=(64, 32, 40, 0.6, np.pi / 10), mesh=(128, 5310), loop=(300, 5311), stack=((2, 5), 30, 53),
           chain=(0.7, 1.3, 0.4, 1.1), small=(8, 6, 0.6), dice16=(53001, 53002, 53003, 53004, 53005), dice8=(53006, 53007, 53008, 53009, 53010))
PRACTICE = dict(slits=(30.0, 6.0, 15000.0), slit=(12.0, 15000.0), delay=0.7, off=0.05, search=(1024, (25, 12, 50)), focus=(1500.0, 100.0), speckle=(1024, 900), period=30,
                walk=(64, 32, 60, 0.5, np.pi / 15), mesh=(24, 900), loop=(30, 900), stack=((2,), 3, 900),
                chain=(0.3, 0.9, 1.0, 0.5), small=(8, 4, 0.5), dice16=(900001, 900002), dice8=(900003, 900004))

def dips(I, xs, w, near):
    """The dark lines nearest the middle: dips under 0.05 of the brightest light, lowest within w points."""
    big = I.max(); pk = [i for i in range(w, I.size - w) if I[i] < 0.05 * big and I[i] == I[i - w: i + w + 1].min()]; pos = xs[pk]; return np.sort(pos[np.argsort(np.abs(pos))[:near]])
def rand_u(rng, n): Q, R = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))); return Q * (np.diag(R) / np.abs(np.diag(R)))
def corr(a, b): return float(np.corrcoef(a, b)[0, 1])

def truths(P, say):
    T = {}; dx = 0.5
    # A1, A2: slits
    N = 1 << 17; xs = (np.arange(N) - N // 2 + 0.5) * dx; d, w, z = P['slits']; u = ((np.abs(xs - d / 2) < w / 2) | (np.abs(xs + d / 2) < w / 2)).astype(complex); I = np.abs(travel(travel(u, 0.0, dx, cut=0.5), z, dx, cut=0.5)) ** 2; dk = dips(I, xs, 40, 4); T['A1'] = float(np.diff(dk).mean()); say(f"  A1: dark lines at {', '.join(f'{p:+.1f}' for p in dk)}")
    w, z = P['slit']; u = (np.abs(xs) < w / 2).astype(complex); I = np.abs(travel(travel(u, 0.0, dx, cut=0.5), z, dx, cut=0.5)) ** 2; dk = dips(I, xs, 40, 2); T['A2'] = float(np.abs(dk).mean()); say(f"  A2: dark lines at {', '.join(f'{p:+.1f}' for p in dk)}")
    # A3, A4: one cell
    T['A3'] = float(abs(cell(P['delay'], 0, 0, 0)[0, 0]) ** 2); T['A4'] = float(abs(cell(P['delay'], 0, 0, 0, P['off'], P['off'])[0, 0]) ** 2)
    # A5: the search
    Ns, passes = P['search']
    for k, p in zip(('A5a', 'A5b', 'A5c'), passes): T[k] = float(search(Ns, 1234 % Ns, p)[0][1234 % Ns])
    # A6: a lens
    f, a = P['focus']; N = 1 << 14; xs = (np.arange(N) - N // 2 + 0.5) * dx; u = (np.abs(xs) < a / 2) * np.exp(-1j * np.pi * xs ** 2 / f); I = np.abs(travel(u, f, dx, cut=0.5)) ** 2; dk = dips(I, xs, 8, 2); T['A6'] = float(np.abs(dk).mean()); say(f"  A6: dark lines at {', '.join(f'{p:+.1f}' for p in dk)}")
    # B1-B3: speckle
    Ns, seed = P['speckle']; rng = np.random.default_rng(seed); r = np.abs(lens(np.exp(1j * rng.uniform(0, 2 * np.pi, Ns)) / np.sqrt(Ns))) ** 2 * Ns; T['B1'] = float(100 * (r > 2).mean()); T['B2'] = float(100 * (r < 0.5).mean()); T['B3'] = float(r.max())
    # B4-B6: a grating (the Talbot effect)
    p = P['period']; pts = 2 * p; N = pts * 512; u = ((np.arange(N) % pts) < pts // 2).astype(complex); start = travel(u, 0.0, dx, cut=0.5); I0 = np.abs(start) ** 2; zT = 2.0 * p * p
    I1 = np.abs(travel(start, zT, dx, cut=0.5)) ** 2; I2 = np.abs(travel(start, zT / 2, dx, cut=0.5)) ** 2; T['B4'] = corr(I1, I0); T['B5'] = corr(I2, np.roll(I0, pts // 2)); T['B6'] = corr(I2, I0)
    # B7-B9: spreading, and a staircase of delays
    n, start_ch, L, ang, alpha = P['walk']
    for key, ph in (('B7', np.zeros(n)), ('B8', alpha * np.arange(n))):
        a = np.zeros(n, complex); a[start_ch] = 1
        for r in range(L): a = brick(a, np.full(n // 2, ang), ph, r % 2)
        I = np.abs(a) ** 2; T[key] = float(I[start_ch - 10: start_ch + 11].sum())
    T['B9'] = int(np.argmax(I)); say(f"  B9: with the staircase the brightest channel holds {I.max() * 100:.1f}% of the light")
    # B10: imperfect meshes
    n, seed = P['mesh']; rng = np.random.default_rng(seed); f = []
    for _ in range(5): U = rand_u(rng, n); cells, last = design(U); M = matrix_of(cells, last, n, rng.normal(0, 0.02, (len(cells), 2))); f.append(abs(np.trace(U.conj().T @ M)) ** 2 / n ** 2)
    T['B10'] = float(np.mean(f))
    # B11: the loop
    kappa, seed = P['loop']; rng = np.random.default_rng(seed); Q = rand_u(rng, 16); lam = np.linspace(1, kappa, 16); A = (Q * lam) @ Q.conj().T; b = rng.normal(size=16) + 1j * rng.normal(size=16); K = np.eye(16) - A / lam.max(); g, trips = loop(lambda g: K @ g, b / lam.max()); T['B11'] = int(trips)
    # B12, B13: the stack
    from sklearn.datasets import load_digits
    layers_list, epochs, seed = P['stack']; dg = load_digits(); perm = np.random.default_rng(seed).permutation(1797); tr, te = perm[:1347], perm[1347:]
    for key, layers in zip(('B12', 'B13'), layers_list): ph, kit = train(dg.data[tr], dg.target[tr], layers, seed, epochs=epochs); T[key] = float(100 * test(dg.data[te], dg.target[te], ph, kit)[0])
    # C1: a chain of three couplers
    t1, d1, t2, t3 = P['chain']; a = np.array([1, 0, 0], complex)
    def cp(a, i, t): c, s = np.cos(t), 1j * np.sin(t); a = a.copy(); a[i], a[i + 1] = c * a[i] + s * a[i + 1], s * a[i] + c * a[i + 1]; return a
    a = cp(a, 0, t1); a[1] *= np.exp(1j * d1); a = cp(a, 1, t2); a = cp(a, 0, t3); T['C1'] = tuple(float(x) for x in np.abs(a) ** 2)
    # C2: a small brick device
    n, L, ang = P['small']; a = np.zeros(n, complex); a[0] = 1
    for r in range(L): a = brick(a, np.full(n // 2, ang), np.zeros(n), r % 2)
    I = np.abs(a) ** 2; T['C2'] = (int(np.argmax(I)), float(I.max()))
    # D: devices drawn by dice
    for k, seed in enumerate(P['dice16']):
        rng = np.random.default_rng(seed); cells, last = design(rand_u(rng, 16)); x = np.zeros(16, complex); x[0] = 1; T[f'D{k + 1}'] = int(np.argmax(np.abs(through(cells, last, x)) ** 2))
    for k, seed in enumerate(P['dice8']):
        rng = np.random.default_rng(seed); a = np.zeros(8, complex); a[0] = 1
        for r in range(30): th = rng.uniform(0, np.pi, 4); ph = rng.uniform(0, 2 * np.pi, 8); a = brick(a, th, ph, r % 2)
        T[f'D{len(P["dice16"]) + k + 1}'] = int(np.argmax(np.abs(a) ** 2))
    return T

def fmt(v): return '(' + ', '.join(fmt(x) for x in v) + ')' if isinstance(v, tuple) else (f"{v:,}" if isinstance(v, int) else (f"{v:.7f}" if abs(v) < 0.001 else f"{v:,.4f}"))
def main():
    MODE = sys.argv[1] if len(sys.argv) > 1 else 'run'; T0 = time.time()
    def say(*a): print(*a, flush=True)
    say(f"Experiment 53: the model as the simulator. Mode: {MODE}.\n")
    if MODE != 'run':
        T = truths(PRACTICE, say); say("\nThe program's answers on the practice numbers (no scoring):")
        for k in sorted(T, key=lambda s: (s[0], int(''.join(c for c in s[1:] if c.isdigit())), s)): say(f"  {k}: {fmt(T[k])}")
        say(f"\n{time.time() - T0:.0f} s."); return
    T = truths(RUN, say); t_comp = time.time() - T0; score = {k: [0, 0] for k in 'ABCD'}
    say("\n  id    the model said    the wave computer    verdict   the question")
    for pid, q, ans, lo, hi in PRED:
        tr = T[pid]
        if pid == 'C1': ok = all(abs(a - b) <= lo for a, b in zip(ans, tr))
        elif pid == 'C2': ok = ans[0] == tr[0] and abs(ans[1] - tr[1]) <= lo
        else: ok = lo <= tr <= hi
        score[pid[0]][0] += ok; score[pid[0]][1] += 1; say(f"  {pid:<4}  {fmt(ans):>26}  {fmt(tr):>26}   {'right' if ok else 'WRONG'}   {q}")
    say(""); HOLD = {}
    for name, g, rule, text in (('M1', 'A', lambda r: r >= 7, 'a rule exists'), ('M2', 'B', lambda r: r >= 8, 'a pattern or trend exists'), ('M3', 'C', lambda r: r == 2, 'small sums by hand'), ('M4', 'D', lambda r: r <= 3, 'only the sums give it (expected at chance)')):
        r, n = score[g]; HOLD[name] = rule(r); say(f"  {name}: {'HOLD' if HOLD[name] else 'FAIL'}. {text}: the model was right in {r} of {n}.")
    say(f"\nThe wave computer worked out all 33 answers in {t_comp:.0f} s. Blind guessing in D expects 0.94 right of 10.")
    say(f"Summary: {sum(HOLD.values())} of {len(HOLD)} readings hold: " + ", ".join(f"{k} {'HOLD' if v else 'FAIL'}" for k, v in sorted(HOLD.items())) + f". The model was right in {sum(v[0] for v in score.values())} of 33. A simulation: nothing ran on light.")

if __name__ == '__main__': main()
