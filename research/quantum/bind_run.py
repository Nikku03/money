"""Experiment 55: a real problem for the wave computer, part two: which way do two proteins lock together?
The person: "Expand it more and try protein binding". Protein docking is the natural next problem for a wave
computer, because the standard method is a Fourier correlation and a lens does a Fourier transform in one
pass of light. Katchalski-Katzir, Shariv, Eisenstein, Friesem, Aflalo and Vakser, PNAS 89, 2195 (1992) put
the two molecules on a grid and correlated them, so that every relative position is scored at once; the same
idea, with better scoring, is in today's FTDock, ZDOCK and PIPER (from memory, not read here). Their paper
says plainly that the correlation could be done optically; that is what is tested here.

The pieces, as fixed before the run. The big molecule (the receptor) is poured into a cube of 1.2 A cells:
every cell within an atom's radius is core, worth -15; every cell outside that but within 2.0 A of an atom
is skin, worth +1. The small molecule (the ligand) is 1 wherever its atoms sit. The score of a placement is
the overlap of the two cubes: skin against skin rewards touching, core against anything punishes going
through. One Fourier correlation gives that score for EVERY shift at once (about a million of them). Turning
is not free: the ligand is re-poured for each of 2,628 turns (both outer angles every 20 degrees, the middle
one evenly in its cosine, 0 and 180 included), so a complex costs 2,628 correlations, which is about 2.4
billion placements scored. The ligand is handed over turned at random first, so its crystal turn is not in
the set. The ten best answers that are more than 5 A apart are kept, then each is rounded: the 26 small
turns of +/- 8 degrees about the three axes, with the shift kept within 3 cells of the answer. A hit is a
pose whose ligand heavy atoms sit within 5 A (root mean square) of where the crystal structure puts them.
Ten complexes are docked as bound (both sides taken from the complex, the easy case) and four also as
unbound (each side from its own separate structure, superposed by matched alpha carbons onto the complex to
say where the answer is: the real case, because a protein changes shape a little when it binds).
Scale, against experiment 54: the digit device had 10,000 channels a plate; here the field is 96 x 96 x 96,
about 900,000 channels, and the search scores about 2.4 billion placements a complex.

What a built correlator would add, also fixed before the run: the lens only passes angles up to its aperture
(frequencies above a share of the grid's are dropped); the filter that holds the receptor's transform is a
transparency of limited precision (amplitude and phase each rounded to 8 bits, or phase only, the classic
matched filter); and the detector adds noise (a share of the peak, drawn fresh for every cell).

Usage: python -I bind_run.py DATA            the run (seed 55): ten bound complexes, four unbound pairs,
                                             the limits of a built correlator
       python -I bind_run.py DATA practice   the practice pass (seed 900) on two complexes that are NOT in
                                             the run: 1TGS (trypsinogen with its inhibitor) and 1CSE
                                             (subtilisin Carlsberg with eglin c)
DATA is the folder with the structure files as downloaded from the public RCSB site (checked against the
checksums below; the files are not in the repository).

Readings, fixed before the run
E1  The pieces are what they should be: every structure file matches its checksum; each bound complex's two
    sides touch (at least 100 pairs of heavy atoms within 4.5 A); each unbound partner lands on its bound
    counterpart within 2 A on at least 50 matched alpha carbons.
E2  Given the crystal turn, one correlation finds the crystal position: the best of about a million shifts
    is the crystal one, within one cell, for all ten bound complexes.
E3  Blind (the ligand turned at random, all 2,628 turns, the hundred best answers kept 5 A apart): a hit is
    among them for at least 7 of the 10 bound complexes.
E4  A hit is among the TEN best for at least 4 of the 10.
E5  After rounding the ten best, a hit is ranked first for at least 3 of the 10.
E6  The easy case does not carry over: of the four pairs docked unbound, fewer have a hit among the hundred
    best than the same four docked bound.
E7  Scoring every shift at once is worth it: the measured correlation is at least 100 times faster than
    scoring the same shifts one at a time.
E8  A built correlator needs dynamic range in its filter: with amplitude and phase held to 8 bits the
    crystal position is LOST for at least 8 of the 10, and with 12 bits it is KEPT for at least 8 of the 10.
E9  Its aperture matters too: cut to half the grid's frequencies the crystal position is kept for at least
    8 of the 10; cut to a quarter it is lost for at least 8 of the 10.
E10 A blind search asks far more of the hardware than one correlation does. On the first complex, the whole
    blind search through a 16-bit filter with noise at 0.1% of the peak gives the same first answer after
    rounding as the search with no limits, within 1 A; through a 12-bit filter with noise at 1% of the peak
    (both of which pass at the crystal turn, E8) it does not.

Known before the run (practice and what came before it)
- A lens's far field is the Fourier transform of what went into it: textbook, and the wave model of
  experiment 52 was tested against the textbook (V1, V5). That relation is used here. First guess that
  practice showed wrong: I first built the lens out of the wave model's own propagation (open air, a curved
  glass, open air) to do the transform by simulated light. On a grid that holds a protein it does not
  reproduce the transform at all (worst point off by 1 to 3 times the peak): a lens that maps an N-point
  grid onto an N-point grid needs angles right at the limit the grid can carry, where the small-angle
  approximation behind "a lens Fourier-transforms" breaks. A real correlator uses a long focal length and a
  wide bench, which this grid cannot hold. So the transform here is the textbook relation, and what is
  tested instead is what a BUILT correlator would suffer: aperture, filter precision, detector noise.
- Practice (out/bind_practice.out, and six searches before it on the same two complexes, 1TGS and 1CSE,
  which are NOT in the run): with three start turns each, a hit was among the hundred best answers 6 times
  of 6 (ranks 8, 13, 5, 4, 15, 2), among the ten best 4 times of 6, and after rounding the first answer was
  a hit 4 times of 6 (1.32, 19.18, 0.38, 1.86, 26.23, 1.61 A). The best any turn of the set can reach was
  1.1 to 2.1 A, so the turn set, not the scoring, sets the floor. The marks above are set from that.
- The skin's thickness and the core's penalty were tuned on those two practice complexes: against 250 turns
  drawn at random, the crystal pose's margin was best with a 2.0 A skin and a core of -15 (283 against a
  best of 170, and 252 against 169). A 1.4 A skin was tighter (128 against 90) and a 3.6 A skin let seven
  of the 250 random turns beat the crystal pose.
- The filter's precision was probed on the practice complexes before the marks were set: the zero-frequency
  term of the product is 26,000 to 32,000 times the middling one and is the largest, so rounding amplitude
  to a scale set by the largest term throws the rest away. At 8 bits the best shift came 21 to 22 cells
  from the crystal one; at 12 and 16 bits, 0 cells; dropping the zero-frequency term first and keeping 8
  bits was worse, not better (29 and 41 cells), because the low frequencies next to it are nearly as large.
- The hardware was probed on the practice complex before the marks were set, over the WHOLE blind search
  (out/bind_practice.out holds the first of these as it ran): with no limits the first answer after rounding
  was 1.32 A; with noise at 0.1% of the peak, 1.32 A again and the same ranks; with noise at 1%, 21.44 A;
  with a 12-bit filter and no noise, 29.60 A; with 16 bits and 1% noise, 21.44 A; with 12 bits and 0.1%
  noise, 29.60 A. So each limit alone can break a blind search that scores 2.4 billion placements, while
  both pass a single correlation: the output has a million cells, so the largest of a million noise draws
  (about 4.7 times the noise's own size) competes with the true peak, which stands only a few percent above
  the best wrong answers. E10 is declared from that.
- An earlier practice pass (not kept) searched with a turn set whose middle angle never reached 0, so the
  crystal turn was unreachable: every answer was 20 to 50 A out. That is a flaw in the turn set, not a
  finding about docking. A first version of this file also crashed in its last section (two values for one
  argument) and rounded answers for the top ten only; both are fixed here.
- The crystal structures are the answer sheet: with both sides taken from the complex, the shapes already
  fit, which flatters any docking method. The unbound pairs are the honest test.
- Limits: shape only, no electric charge, no water, no flexibility; one scoring rule tuned on two
  complexes; 20-degree turns, so even a perfect search is a degree or two out before rounding; the ligand's
  atoms are the crystal's, so bound docking cannot be worse than the structure it came from; ten complexes
  of one easy family (enzymes with their inhibitors, plus barnase with barstar); the correlator's limits are
  modelled, not measured on a bench; nothing ran on light.
"""
import hashlib, os, sys, time, numpy as np

SHA = {
    '2ptc': '0b3880b05cfba506159267e7e2f3c851b89ea736e9ce822e0c0102d720e26ee9', '1ppe': 'fe51b4280055199c644214049f59a752e6124d858eaea29c1a2f721fb03ed0bb',
    '1cgi': 'c3299f16d91f023a9bfa6f613366b57002d88d6b807fafccf6b3982675e55e27', '1cho': '9a4dcccc53bbce1c252ffc8fd342c671a845dae6ed422cdd3cf223e2633a1c51',
    '1acb': 'd753d0b47ecf132682365efb19f8aa8be5914412bc04f964fabf1becff833027', '2sni': '57b46925c1ab2fca27da0ea48a9f00b2e9fbb296ea9b61bc57f4f8f452ac7380',
    '2sic': 'c7ad72ffaebd3de630fafcfb8b120f70113ab03f878bb36d6cf37e40629d2cb5', '1brs': '0076aae54252706a8c8c02f7b1e71ce2394b0e928b413590b4ac12aade9e8f6c',
    '1avx': '8c1e6b6817720797c4da419df80c5e86e914e574bba30e581f9de43ae625a917', '1udi': 'f8364e341e49bc5f681265793483578fc6171cc7b26e618af5a85dac48a168c2',
    '2ptn': 'aa8551e6c6396a9cba3c677a95b18fd098b860d9f7eb1c355be726cfc2049cec', '4pti': 'cd9b0faf2e66c0e031f30d1c84cb359691b8f5819f1b0f784be15f6005d58e08',
    '1chg': '4799dd5155d5609f2c212e674bc61db66a9161bb68df1aa334d1fe3741dbbfd8', '1hpt': 'a0f79fe2203283484fe9747c4568309808659d26440bbf1bb94ab4c6d3acdbb1',
    '1sup': '3a98eab111bba57fe69cbd29ad1b42a3403d3c8205bbd3e70b0664322a26efa6', '2ci2': '8a42f06a0a59074eddf9ac6274962057fc965a1256dce268d96b9d903ba4ae4d',
    '1a2p': 'f666c1dc491d6994a859f647953c7c8bc9546fdaa4a9be6dfb520955ffbbf903', '1a19': '0cd033f1646ae3da136276ebaa0eee6de825f647910308d5a39c22c683162d4e',
    '1tgs': '9309f77985dfa59638f86f4254eca880b031523e918143debcd71a4bc1d2250f', '1cse': '853f4969f291d012451e074159eda195205430e13111ab370a26911a03e4d34d'}
BOUND = (('2ptc', 'E', 'I', 'trypsin with its inhibitor'), ('1ppe', 'E', 'I', 'trypsin with a squash inhibitor'), ('1cgi', 'E', 'I', 'chymotrypsinogen with a pancreatic inhibitor'),
         ('1cho', 'EFG', 'I', 'chymotrypsin with an ovomucoid inhibitor'), ('1acb', 'E', 'I', 'chymotrypsin with eglin c'), ('2sni', 'E', 'I', 'subtilisin novo with inhibitor 2'),
         ('2sic', 'E', 'I', 'subtilisin with a streptomyces inhibitor'), ('1brs', 'A', 'D', 'barnase with barstar'), ('1avx', 'A', 'B', 'trypsin with soybean inhibitor'),
         ('1udi', 'E', 'I', 'uracil-DNA glycosylase with its inhibitor'))
UNBOUND = (('2ptc', '2ptn', 'A', '4pti', 'A'), ('1cgi', '1chg', 'A', '1hpt', 'A'), ('2sni', '1sup', 'A', '2ci2', 'I'), ('1brs', '1a2p', 'A', '1a19', 'A'))
PRACTICE = (('1tgs', 'Z', 'I', 'trypsinogen with a pancreatic inhibitor'), ('1cse', 'E', 'I', 'subtilisin Carlsberg with eglin c'))
STEP, SKIN, CORE, TURN_STEP, KEEP, WANT, FINE_DEG, WIN = 1.2, 2.0, -15.0, 20, 3, 100, 8.0, 3
RAD = {'C': 1.7, 'N': 1.55, 'O': 1.52, 'S': 1.8, 'P': 1.8, 'SE': 1.9}

# ---- the structures ----

def read_pdb(path, chains=None):
    """Heavy protein atoms of a structure file: first model, no hydrogens, no water or other extras."""
    out = []
    for line in open(path):
        if line.startswith('ENDMDL'): break
        if not line.startswith('ATOM'): continue
        if line[16] not in (' ', 'A'): continue
        el = line[76:78].strip().upper() or line[12:16].strip()[0]
        if el in ('H', 'D'): continue
        if chains is not None and line[21] not in chains: continue
        out.append((line[12:16].strip(), line[17:20].strip(), int(line[22:26]), el, float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return dict(name=np.array([o[0] for o in out]), res=np.array([o[1] for o in out]), seq=np.array([o[2] for o in out]), el=np.array([o[3] for o in out]), xyz=np.array([[o[4], o[5], o[6]] for o in out]))

def radii(a): return np.array([RAD.get(e, 1.7) for e in a['el']])

def contacts(A, B, cut=4.5):
    d = np.linalg.norm(A['xyz'][:, None, :] - B['xyz'][None, :, :], axis=2); return int((d < cut).sum()), float(d.min())

def ca_match(A, B):
    """Alpha carbons of two structures matched by residue number and name."""
    ka = {(s, r): x for s, r, x, nm in zip(A['seq'], A['res'], A['xyz'], A['name']) if nm == 'CA'}
    kb = {(s, r): x for s, r, x, nm in zip(B['seq'], B['res'], B['xyz'], B['name']) if nm == 'CA'}
    keys = sorted(set(ka) & set(kb)); return np.array([ka[k] for k in keys]), np.array([kb[k] for k in keys])

def kabsch(P, Q):
    """The turn and shift that put P on Q, and the distance left over."""
    pc, qc = P.mean(0), Q.mean(0); H = (P - pc).T @ (Q - qc); U, S, Vt = np.linalg.svd(H); D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    return R, qc - R @ pc, float(np.sqrt((((R @ (P - pc).T).T + qc - Q) ** 2).sum(1).mean()))

# ---- the cubes ----

def grid_of(xyz, r, lo, n, step, shell=0.0):
    g = np.zeros((n, n, n), bool); rr = r + shell; idx = np.floor((xyz - lo) / step).astype(int); reach = int(np.ceil(rr.max() / step))
    for k in range(len(xyz)):
        i, j, l = idx[k]; i0, i1 = max(i - reach, 0), min(i + reach + 1, n); j0, j1 = max(j - reach, 0), min(j + reach + 1, n); l0, l1 = max(l - reach, 0), min(l + reach + 1, n)
        if i0 >= i1 or j0 >= j1 or l0 >= l1: continue
        cx = lo[0] + (np.arange(i0, i1) + 0.5) * step - xyz[k, 0]; cy = lo[1] + (np.arange(j0, j1) + 0.5) * step - xyz[k, 1]; cz = lo[2] + (np.arange(l0, l1) + 0.5) * step - xyz[k, 2]
        g[i0:i1, j0:j1, l0:l1] |= cx[:, None, None] ** 2 + cy[None, :, None] ** 2 + cz[None, None, :] ** 2 <= rr[k] ** 2
    return g

def receptor_grid(xyz, r, lo, n, step, skin=SKIN, core=CORE):
    inside = grid_of(xyz, r, lo, n, step); fat = grid_of(xyz, r, lo, n, step, shell=skin); g = np.zeros((n, n, n)); g[fat & ~inside] = 1.0; g[inside] = core; return g

def ligand_grid(xyz, r, lo, n, step): return grid_of(xyz, r, lo, n, step).astype(float)

def box_for(R, L, step, pad=4.0):
    span = (R['xyz'].max(0) - R['xyz'].min(0)) + 2 * (L['xyz'].max(0) - L['xyz'].min(0)).max() + pad; n = int(np.ceil(span.max() / step)); n += n % 2
    return n, R['xyz'].mean(0) - n * step / 2

# ---- turning ----

def rotations(step_deg):
    a = np.arange(0, 360, step_deg) * np.pi / 180; nb = int(round(180 / step_deg)) + 1; cb = np.arccos(np.linspace(1, -1, nb)); out = []
    for be in cb:
        for al in a:
            for ga in (a if abs(np.sin(be)) > 1e-9 else [0.0]): out.append((al, be, ga))
    return np.array(out)

def rotmat(al, be, ga):
    ca, sa, cb, sb, cg, sg = np.cos(al), np.sin(al), np.cos(be), np.sin(be), np.cos(ga), np.sin(ga)
    return np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]) @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]) @ np.array([[cg, -sg, 0], [sg, cg, 0], [0, 0, 1]])

def turn_of(M):
    be = np.arccos(np.clip(M[2, 2], -1, 1))
    if abs(np.sin(be)) < 1e-9: return float(np.arctan2(M[1, 0], M[0, 0])), float(be), 0.0
    return float(np.arctan2(M[1, 2], M[0, 2])), float(be), float(np.arctan2(M[2, 1], -M[2, 0]))

def small_turns(deg):
    out = []
    for a in (-deg, 0, deg):
        for b in (-deg, 0, deg):
            for c in (-deg, 0, deg):
                if a == b == c == 0: continue
                t = np.radians([a, b, c]); cx, sx, cy, sy, cz, sz = np.cos(t[0]), np.sin(t[0]), np.cos(t[1]), np.sin(t[1]), np.cos(t[2]), np.sin(t[2])
                out.append(np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]))
    return out

def draw_turn(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q); w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

# ---- the search ----

def filtered(F, cut=None, bits=None, phase_only=False, hole=None, drop_dc=False):
    """What a built correlator's filter does to the receptor's transform."""
    if cut is not None: F = F * hole
    if drop_dc: F = F.copy(); F[0, 0, 0] = 0
    if phase_only: F = np.where(np.abs(F) > 0, F / np.maximum(np.abs(F), 1e-12), 0)
    if bits is not None:
        st = np.abs(F).max() / (2 ** bits - 1); q = 2 * np.pi / 2 ** bits; F = np.round(np.abs(F) / st) * st * np.exp(1j * np.round(np.angle(F) / q) * q)
    return F

def aperture(n, cut):
    f0, f2 = np.fft.fftfreq(n), np.fft.rfftfreq(n); q = (f0[:, None, None] ** 2 + f0[None, :, None] ** 2 + f2[None, None, :] ** 2) ** 0.5; return q <= cut * 0.5

def dock(R, L, rots, n, lo, keep=KEEP, cut=None, bits=None, phase_only=False, drop_dc=False, noise=0.0, seed=0, tell=None):
    """Every turn, every shift at once. Returns the best answers, each (score, which turn, which cell)."""
    FR = np.fft.rfftn(receptor_grid(R['xyz'], radii(R), lo, n, STEP)); rng = np.random.default_rng(seed); hole = aperture(n, cut) if cut is not None else None
    c = L['xyz'].mean(0); X = L['xyz'] - c; rr = radii(L); out = []
    for i, t in enumerate(rots):
        Y = (rotmat(*t) @ X.T).T + c; F = filtered(FR * np.conj(np.fft.rfftn(ligand_grid(Y, rr, lo, n, STEP))), cut, bits, phase_only, hole, drop_dc); C = np.fft.irfftn(F, (n, n, n), axes=(0, 1, 2))
        if noise: C = C + rng.normal(scale=noise * C.max(), size=C.shape)
        flat = C.ravel(); idx = np.argpartition(flat, -keep)[-keep:]
        for j in idx: out.append((float(flat[j]), i, int(j)))
        if tell and (i + 1) % tell == 0: print(f"      turn {i + 1}/{len(rots)}", flush=True)
    out.sort(reverse=True); return out

def pose_of(L, turn, cell, n):
    s = np.array(np.unravel_index(cell, (n, n, n))); s = ((s + n // 2) % n) - n // 2; c = L['xyz'].mean(0); return (rotmat(*turn) @ (L['xyz'] - c).T).T + c + s * STEP

def rmsd(A, B): return float(np.sqrt(((A - B) ** 2).sum(1).mean()))

def cluster(poses, L, rots, n, within=5.0, want=WANT, look=20000):
    """The best answers, each a different place: an answer within 5 A of a better one is dropped.
    The 5 A test uses every tenth atom, which is enough to tell places apart and keeps it quick."""
    out = []; thin = slice(None, None, 10)
    for sc, i, cell in poses[:look]:
        P = pose_of(L, rots[i], cell, n)
        if any(rmsd(P[thin], q[1][thin]) < within for q in out): continue
        out.append(((sc, tuple(rots[i]), cell), P))
        if len(out) >= want: break
    return out

def refine(R, L, answers, n, lo, deg=FINE_DEG, win=WIN):
    """Round each answer: the 26 small turns, the shift kept near the answer's own."""
    FR = np.fft.rfftn(receptor_grid(R['xyz'], radii(R), lo, n, STEP)); c = L['xyz'].mean(0); X = L['xyz'] - c; rr = radii(L); out = []
    for sc, turn, cell in answers:
        base = rotmat(*turn); s0 = np.array(np.unravel_index(cell, (n, n, n))); best = (sc, tuple(turn), cell)
        for S in small_turns(deg):
            t = turn_of(S @ base); Y = (rotmat(*t) @ X.T).T + c; C = np.fft.irfftn(FR * np.conj(np.fft.rfftn(ligand_grid(Y, rr, lo, n, STEP))), (n, n, n), axes=(0, 1, 2))
            w = [np.arange(s0[k] - win, s0[k] + win + 1) % n for k in range(3)]; sub = C[np.ix_(*w)]; j = np.unravel_index(sub.argmax(), sub.shape)
            if float(sub[j]) > best[0]: best = (float(sub[j]), t, int(np.ravel_multi_index([w[0][j[0]], w[1][j[1]], w[2][j[2]]], (n, n, n))))
        out.append(best)
    out.sort(key=lambda t: -t[0]); return out

def one_case(R, L, truth, rots, start, say, name, **kw):
    """One docking: hand the ligand over turned at random, search every turn, keep a hundred places, round the ten best."""
    rng = np.random.default_rng(start); S = draw_turn(rng); c = truth.mean(0); M = dict(L); M['xyz'] = (S @ (truth - c).T).T + c
    n, lo = box_for(R, M, STEP); floor = min(rmsd((rotmat(*t) @ (M['xyz'] - c).T).T + c, truth) for t in rots)
    t0 = time.time(); out = dock(R, M, rots, n, lo, **kw); kept = cluster(out, M, rots, n)
    rr = [rmsd(P, truth) for _, P in kept]; h10 = next((k + 1 for k, r in enumerate(rr[:10]) if r <= 5.0), None); h100 = next((k + 1 for k, r in enumerate(rr) if r <= 5.0), None)
    fine = refine(R, M, [q[0] for q in kept[:10]], n, lo); fr = [rmsd(pose_of(M, t, cl, n), truth) for _, t, cl in fine]; dt = time.time() - t0
    say(f"  {name:<44} box {n:3}: the best any turn can reach is {floor:.2f} A; hit at rank {str(h10 or '-'):>3} of ten, {str(h100 or '-'):>3} of a hundred; closest kept {min(rr):5.2f} A")
    say(f"  {'':<44} after rounding the first answer is {fr[0]:6.2f} A from the crystal pose{'   <- a hit' if fr[0] <= 5 else ''}; {dt / 60:.1f} min")
    return dict(top10=h10, top100=h100, first=fr[0], closest=min(rr), floor=floor, n=n)

def main():
    DATA = sys.argv[1]; MODE = sys.argv[2] if len(sys.argv) > 2 else 'run'; SEED = 55 if MODE == 'run' else 900; RUN = MODE == 'run'; T0 = time.time(); HOLD = {}
    def say(*a): print(*a, flush=True)
    def verdict(nm, ok, text): HOLD[nm] = bool(ok); say(f"  {nm}: {'HOLD' if ok else 'FAIL'}. {text}")
    def path(p): return os.path.join(DATA, p + '.pdb')
    def mark(run_mark, practice_mark): return run_mark if RUN else practice_mark
    say(f"Experiment 55: docking proteins by Fourier correlation, the wave computer's natural job. Mode: {MODE}; seed {SEED}.\n")
    rots = rotations(TURN_STEP); cases = BOUND if RUN else PRACTICE; m = len(cases)
    say(f"The turn set: {len(rots):,} turns, every {TURN_STEP} degrees.\n")

    say("E1. The pieces.")
    bad = [k for k, v in SHA.items() if hashlib.sha256(open(path(k), 'rb').read()).hexdigest() != v]; touch = []
    for pdb, rc, lc, what in cases:
        R = read_pdb(path(pdb), rc); L = read_pdb(path(pdb), lc); nc, dmin = contacts(R, L); touch.append(nc)
        say(f"  {pdb.upper()} {what:<44} receptor {len(R['xyz']):5} atoms, ligand {len(L['xyz']):4}; {nc:4} pairs of atoms within 4.5 A, closest {dmin:.2f} A")
    ub = []
    for b, ur, urc, ul, ulc in UNBOUND:
        rc = dict((c[0], c[1]) for c in BOUND)[b]; lc = dict((c[0], c[2]) for c in BOUND)[b]
        P, Q = ca_match(read_pdb(path(ur), urc), read_pdb(path(b), rc)); P2, Q2 = ca_match(read_pdb(path(ul), ulc), read_pdb(path(b), lc)); _, _, e1 = kabsch(P, Q); _, _, e2 = kabsch(P2, Q2); ub.append((len(P), e1, len(P2), e2))
        say(f"  {b.upper()} unbound: receptor {ur.upper()} {len(P):3} alpha carbons matched, {e1:.2f} A left over; ligand {ul.upper()} {len(P2):3} matched, {e2:.2f} A left over")
    verdict('E1', not bad and min(touch) >= 100 and all(a >= 50 and e <= 2.0 and b2 >= 50 and e2 <= 2.0 for a, e, b2, e2 in ub),
            f"{len(SHA)} files match their checksums; fewest contacts {min(touch)}; the unbound structures fit within {max(max(u[1], u[3]) for u in ub):.2f} A." if not bad else f"checksums wrong: {bad}")

    say("\nE2. Given the crystal turn, one correlation finds the crystal position (the best of about a million shifts).")
    crystal = []
    for pdb, rc, lc, what in cases:
        R = read_pdb(path(pdb), rc); L = read_pdb(path(pdb), lc); n, lo = box_for(R, L, STEP); sc, _, cell = dock(R, L, np.array([[0.0, 0.0, 0.0]]), n, lo, keep=1)[0]
        s3 = np.array(np.unravel_index(cell, (n, n, n))); s3 = ((s3 + n // 2) % n) - n // 2; off = float(np.abs(s3).max())
        crystal.append((pdb, rc, lc, n, lo, float(sc), off)); say(f"  {pdb.upper()}: {n ** 3:,} shifts scored at once; the best is {off:.0f} cells from the crystal one; its score {sc:.0f}")
    verdict('E2', all(c[6] <= 1 for c in crystal), f"worst miss {max(c[6] for c in crystal):.0f} cells (mark: 1 or less) over {m} complexes.")

    say("\nE3/E4/E5. Blind: the ligand handed over turned at random, every turn tried, a hundred places kept, the ten best rounded.")
    res = [one_case(read_pdb(path(pdb), rc), read_pdb(path(pdb), lc), read_pdb(path(pdb), lc)['xyz'].copy(), rots, SEED + k, say, f"{pdb.upper()} {what}") for k, (pdb, rc, lc, what) in enumerate(cases)]
    h100 = sum(1 for r in res if r['top100']); h10 = sum(1 for r in res if r['top10']); hf = sum(1 for r in res if r['first'] <= 5.0)
    say(f"  a hit among the hundred best for {h100} of {m}; among the ten best for {h10} of {m}; first after rounding for {hf} of {m}")
    verdict('E3', h100 >= mark(7, 2), f"{h100} of {m} (mark: {mark(7, 2)}).")
    verdict('E4', h10 >= mark(4, 1), f"{h10} of {m} (mark: {mark(4, 1)}).")
    verdict('E5', hf >= mark(3, 1), f"{hf} of {m} (mark: {mark(3, 1)}).")

    if RUN:
        say("\nE6. The same four complexes docked unbound: each side taken from its own separate structure.")
        ures = []
        for k, (b, ur, urc, ul, ulc) in enumerate(UNBOUND):
            rc = dict((c[0], c[1]) for c in BOUND)[b]; lc = dict((c[0], c[2]) for c in BOUND)[b]; Rb = read_pdb(path(b), rc); Lb = read_pdb(path(b), lc); Ru = read_pdb(path(ur), urc); Lu = read_pdb(path(ul), ulc)
            P, Q = ca_match(Ru, Rb); M1, t1, _ = kabsch(P, Q); Ru = dict(Ru); Ru['xyz'] = (M1 @ Ru['xyz'].T).T + t1
            P2, Q2 = ca_match(Lu, Lb); M2, t2, _ = kabsch(P2, Q2); Lu = dict(Lu); Lu['xyz'] = (M2 @ Lu['xyz'].T).T + t2
            ures.append(one_case(Ru, Lu, Lu['xyz'].copy(), rots, SEED + 100 + k, say, f"{b.upper()} unbound ({ur.upper()} + {ul.upper()})"))
        uh = sum(1 for r in ures if r['top100']); names = [u[0] for u in UNBOUND]; bh = sum(1 for r, c in zip(res, BOUND) if r['top100'] and c[0] in names)
        say(f"  a hit among the hundred best for {uh} of {len(ures)} unbound, against {bh} of {len(ures)} for the same four bound")
        verdict('E6', uh < bh, f"unbound {uh} of {len(ures)}, bound {bh} of {len(ures)} (mark: fewer).")

    say("\nE7. What scoring every shift at once is worth.")
    pdb, rc, lc, n, lo, sc0, _ = crystal[0]; R = read_pdb(path(pdb), rc); L = read_pdb(path(pdb), lc); GR = receptor_grid(R['xyz'], radii(R), lo, n, STEP); GL = ligand_grid(L['xyz'], radii(L), lo, n, STEP)
    t0 = time.time(); [np.fft.irfftn(np.fft.rfftn(GR) * np.conj(np.fft.rfftn(GL)), (n, n, n), axes=(0, 1, 2)) for _ in range(3)]; t_corr = (time.time() - t0) / 3
    cells = np.array(np.nonzero(GL)).T; t0 = time.time()
    for k in range(300): d = (cells + k + 1) % n; float(GR[d[:, 0], d[:, 1], d[:, 2]].sum())
    t_one = (time.time() - t0) / 300; speed = (t_one * n ** 3) / t_corr
    say(f"  one correlation scores all {n ** 3:,} shifts in {t_corr * 1000:.0f} ms; one at a time costs {t_one * 1e6:.0f} millionths of a second each, so {t_one * n ** 3 / 60:.1f} minutes for the same shifts")
    say(f"  the whole search is {len(rots):,} turns x {n ** 3:,} shifts = {len(rots) * n ** 3 / 1e9:.1f} billion placements a complex; the digit device of experiment 54 had 10,000 channels a plate")
    verdict('E7', speed >= 100, f"{speed:,.0f} times faster (mark: 100).")

    say("\nE8/E9. What a built correlator would suffer, at the crystal turn.")
    lim = {}
    for nm, kw in (('filter at 8 bits', dict(bits=8)), ('filter at 12 bits', dict(bits=12)), ('filter at 16 bits', dict(bits=16)), ('zero term dropped, then 8 bits', dict(bits=8, drop_dc=True)),
                   ('phase-only filter', dict(phase_only=True)), ('detector noise at 1% of the peak', dict(noise=0.01)), ('12 bits and 1% noise together', dict(bits=12, noise=0.01)),
                   ('aperture cut to three quarters', dict(cut=0.75)), ('aperture cut to half', dict(cut=0.5)), ('aperture cut to a quarter', dict(cut=0.25))):
        ok = 0
        for pdb, rc, lc, n, lo, sc0, _ in crystal:
            out = dock(read_pdb(path(pdb), rc), read_pdb(path(pdb), lc), np.array([[0.0, 0.0, 0.0]]), n, lo, keep=1, seed=SEED, **kw)
            s3 = np.array(np.unravel_index(out[0][2], (n, n, n))); s3 = ((s3 + n // 2) % n) - n // 2; ok += int(np.abs(s3).max() <= 1)
        lim[nm] = ok; say(f"  {nm:<32}: the crystal position still wins for {ok} of {m}")
    verdict('E8', (m - lim['filter at 8 bits']) >= mark(8, 2) and lim['filter at 12 bits'] >= mark(8, 2),
            f"8 bits loses it for {m - lim['filter at 8 bits']} of {m} (mark: {mark(8, 2)}); 12 bits keeps it for {lim['filter at 12 bits']} of {m} (mark: {mark(8, 2)}).")
    verdict('E9', lim['aperture cut to half'] >= mark(8, 2) and (m - lim['aperture cut to a quarter']) >= mark(8, 2),
            f"half keeps it for {lim['aperture cut to half']} of {m} (mark: {mark(8, 2)}); a quarter loses it for {m - lim['aperture cut to a quarter']} of {m} (mark: {mark(8, 2)}).")

    say("\nE10. The whole blind search as a built correlator would do it.")
    pdb, rc, lc, what = cases[0]; R = read_pdb(path(pdb), rc); L = read_pdb(path(pdb), lc)
    good = one_case(R, L, L['xyz'].copy(), rots, SEED, say, f"{pdb.upper()}: 16-bit filter, 0.1% noise", bits=16, noise=0.001)
    poor = one_case(R, L, L['xyz'].copy(), rots, SEED, say, f"{pdb.upper()}: 12-bit filter, 1% noise", bits=12, noise=0.01)
    verdict('E10', abs(good['first'] - res[0]['first']) <= 1.0 and abs(poor['first'] - res[0]['first']) > 1.0,
            f"with no limits the first answer is {res[0]['first']:.2f} A from the crystal pose; good hardware gives {good['first']:.2f} A (mark: within 1 A), poor hardware {poor['first']:.2f} A (mark: further than 1 A).")
    if RUN:
        for cutv in (0.5, 0.25): one_case(R, L, L['xyz'].copy(), rots, SEED, say, f"{pdb.upper()}: aperture cut to {cutv:g}", cut=cutv)
        say("  (the two aperture rows above are reported, not a reading)")

    say(f"\nSummary: {sum(HOLD.values())} of {len(HOLD)} readings hold: " + ", ".join(f"{k} {'HOLD' if v else 'FAIL'}" for k, v in sorted(HOLD.items(), key=lambda t: int(t[0][1:]))) + f". {(time.time() - T0) / 60:.1f} minutes. A simulation: nothing ran on light, and nothing was docked on a bench.")

if __name__ == '__main__': main()
