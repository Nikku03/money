"""Experiment 60: the wave computer finds ribosomes in a frozen picture of the smallest living cell.
The person: "try the wave computer on finding ribosomes in the frozen picture". In the plan for the cell (after
experiment 59) the wave computer's one untested job was "finds the big machines in the frozen picture". This tries
it on the real pictures.

The pictures. Two cryo-electron tomograms of JCVI-syn3A, public at the Electron Microscopy Data Bank: EMD-23661
(the "small cell") and EMD-23660 (the "large cell"), from Gilbert, Thornburg, Lam, Rashid, Glass, Villa, Dame and
Luthey-Schulten, Frontiers in Molecular Biosciences 8, 644133 (2021). Each is 960 x 928 voxels of 17.06 A and 91 or
111 deep, 8 bits a voxel; the cell was flattened on the grid to about 160 nm, so it fills the depth. The scientists
found the ribosomes in these pictures by template matching with the ribosome structure 5MDZ (Protein Data Bank)
blurred to 20 A; their positions for the small cell (503 of them) went into the whole-cell model of experiments 58
and 59. The same structure is the model here.

The method, as fixed before the run (ribo_find.py). The model's atoms are poured on a grid, blurred to 40 A and
turned; inside a ball of 9 voxels its mean is taken off. A pass of the wave computer (lens, mask, lens) gives the
model's score at every position of the picture at once; the mask is the turned model's transform with the wedge of
directions the microscope never looked from (tilts beyond 60 degrees) taken out. Two more passes give the picture's
own mean and spread under the ball, so a score is a correlation between -1 and 1. The best score over all turns is
kept at every position, and the finds are the best positions at least 11 voxels (19 nm) apart. Mass is dark in
these pictures. Turns: both outer angles every 20 degrees, the middle one evenly in its cosine (2,628 turns; 744
at 30 degrees, 208 at 45, 24 at 90).

How a find is judged. Three kinds of truth, none perfect:
 a. The scientists' own 503 positions for the small cell. Their file is not in the picture's coordinates: the cell's
    cloud was made into a ball by a linear map that is not published, and rounded to 8 nm boxes. The map is found
    here by a line-up (ribo_find.line_up) of their ball with our best 550 finds; so that our own finds cannot simply
    make their own match, decoy clouds go through the very same steps, the map is fitted again on half their points
    and counted on the other half, and their points are moved sideways to see what a blind list would pair.
 b. Their counts: 547 found in the small cell and 849 in the large one by their first way of matching (718 and 1,136
    by their second), before trimming.
 c. Copies of the model planted at known places in the real picture, each at a random turn of its own, seen through
    the wedge, as strong as the real ones (the middle strength of the best 250 finds), at half and at a quarter.

Usage: python -I ribo_find_run.py DATA CELL            the run (seed 60)
       python -I ribo_find_run.py DATA CELL practice   the practice pass (seed 900), coarser turns everywhere
DATA holds emd_23661.map.gz, emd_23660.map.gz and 5mdz.cif.gz as downloaded (checksums in ribo_find.py); CELL is the
folder of the whole-cell model's published files (Zenodo 10.5281/zenodo.5780120), for their list of positions. None
of these files is in the repository.

Readings, fixed before the run
R1  The pieces are what they should be: the three files match their checksums; a copy written into the picture is
    found at its place with score 1.000 at its own turn; one pass equals the score worked out one position at a
    time, at five positions, within 0.001.
R2  The finds are in the cell. The best 250 finds of the small cell (turns every 20 degrees) give an ellipse (their
    centre and spread); of the finds ranked 251 to 750 at least 80% lie inside it, though it covers under 70% of
    the searched area.
R3  The count carries from one cell to the other (turns every 30 degrees in both): with the score cut that leaves
    547 finds in the small cell, the large cell has within a fifth of their 849.
R4  Planted copies in real ice beside the large cell (100 copies, turns every 30 degrees): at the real ones'
    strength at least 85 are among the best 200 finds. Half and quarter strength are reported.
R5  Planted inside the small cell, among the real ones (100 copies at the real strength, 14 voxels or more from
    the best 1,000 finds): at least 60 are among the best 647 finds (their 547 and our 100).
R6  On planted copies a plain ball does as well as the ribosome's shape: at none of the three strengths does the
    model find 6 or more copies beyond what a ball of 7 voxels finds in ONE pass (best 200). The mirror image of
    the ribosome is reported.
R7  The list does not hang on fine turns: of the best 500 finds at 20 degrees, turns every 30 degrees share at least
    75% (a find within 5 voxels). Turns every 45 degrees, one turn, the ball and the mirror image are reported.
R8  What a built correlator would add, on the ice with copies at the real strength (turns every 90 degrees): with
    the mask held to 8 bits (strength and phase each) the count is within 5 of the count with no limits. Six, four
    and two bits, a phase-only mask, and detector noise of 1%, 5% and 20% of each pass's largest value are reported.
R9  Every position at once is worth it: a pass is at least 100 times faster than scoring the same positions one at
    a time (measured, with the count of multiplications beside it).
R10 Against the scientists' own positions.
    a. The line-up works where the answer is known: a pretend list (60% of it our own finds, the rest strangers;
       squashed, tilted, rounded, shuffled) pairs at least twice what a decoy cloud does. 40% is reported.
    b. Their list fits the small cell's picture and not the large cell's (which it is not from): against our best
       550 finds at least 1.5 times the larger of two decoys in the small cell, under 1.5 times in the large.
    c. The map is not fitted to its own pairs: fitted again on half their points, the other half pairs at least 0.8
       times as often.
    d. Their ribosomes are in our list far more than blind: of their 503, those with one of our best 1,000 finds
       within 7 voxels (12 nm) are at least 2.5 times the count when their points are moved 25 voxels sideways.
    e. The shape adds little there too: among the best 1,000, the ribosome model and the plain ball pair within 25
       of each other of their 503. One turn, coarser turns and the mirror image are reported, and the share paired
       by depth in the ice.

Known before the run (the practice pass, out/ribo_find_practice.out, turns every 45 degrees; 12 of 14 marks)
- Their list lines up with the small cell: 171 of 503 pair with our best 550 finds (decoys 79 and 75; the large
  cell 67 against 61 and 61); held out 87 of 252 against 81 of 251 fitted. The map: one of their boxes is 9.8, 7.7
  and 1.5 voxels (the cell flattened 6.5 times). The offsets of the pairs are what rounding to their boxes gives.
- Only part of their list is in ours: 171 of 503 among our best 550, 248 among our best 1,000 (blind 43 and 77), 314
  among 2,000. By depth: about two thirds paired near the two faces of the ice, a third in the middle layers. Why is
  not known; no offset in depth was found. The practice mark R10e was then "the model pairs at least 25 more than
  the ball": it did not hold (248 against 232; one turn 242; the mirror image 260), so the reading was turned round.
- Planted in ice: 98 of 100 at the real strength, 52 at half, 11 at a quarter; the ball 99, 50 and 16. In the cell:
  84 of 100. Counts: 712 in the large cell against their 849. The ellipse: 85% of the next 500 inside, covering 67%.
- A built mask: 8, 6 and 4 bits all within 3 of no limits (93); 2 bits 86; phase only 19; noise of 20% loses all.
- R7 in practice compared 45 with 90 degrees: 74% shared (under the bar; the run compares 20 with 30).
- Slips mended in practice: the picture's padded faces gave false peaks (scores are now given only where the ball is
  inside the picture); the real ones' strength was first worked out without the square root of the ball's size; the
  timing of "one position at a time" first re-made the model at every position (105,896 times; now 3,438 times, and
  243 times by count of multiplications); the first passes took 0.73 s (the model's transform is now made one axis
  at a time: 0.18 s).
- First guesses that practice showed wrong: the cell's outline from the picture's roughness (it outlined the support
  film's edge, then nearly the whole frame; the outline is now the ellipse of the best finds, R2); the line-up on
  half the cell, and then on half their points, found nothing (the cloud is tilted in its ball and half a list is too
  thin), and so did the first whole-cell version, which only locks when four fifths of the points are shared; the one
  used locks at three fifths. For a while the list was taken as not matchable.

Limits
- Nothing ran on light: the lens is a Fourier transform on an ordinary processor, and the virtual machine adds no
  speed. A built correlator works on flat pictures; a block of 27 million voxels would have to be laid out as
  tiles or done slice by slice, which is not tested here. Each turn needs its own mask, made by a computer.
- The scientists' list is itself a template match with a high cut (their second way found 718 where the first found
  547), rounded to 8 nm boxes (up to 6 voxels sideways here), for one cell. A pair is "within 12 nm", not "the same
  ribosome". The map is found from our own finds; the decoys, the held-out half and the sideways moves guard that.
- Planted copies have the model's own shape and strength by construction: the easy case. The ice has dark specks
  of its own, counted as false finds.
- The practice pass used their whole list (the line-up needs all of it), so the run is not blind to it; what is new
  in the run is finer turns, fresh planted copies and fresh decoys. The bars above were set from the practice pass.
- Template matching, its local normalising and the matched filter are known science. Nothing here is new to science.
"""
import os, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '4')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import ribo_find as rf

SMALL = ('emd_23661.map.gz', 256, 736, 280, 730)        # file, y0, y1, x0, x1: the cell with a margin
LARGE = ('emd_23660.map.gz', 170, 670, 220, 720)
ICE = ('emd_23660.map.gz', 100, 820, 730, 950)          # the ice beside the large cell
THEIRS = 'RDME_gCME_ODE/model_data/s1c15/s1c15_coords_nm_adaptive_fitting_s1c15_trans_8nm.txt'
THEIR_COUNT = dict(small=547, large=849)                # their first way of matching, before trimming (their Table 1)

def say(*a): print(*a, flush=True)
def box_of(D, spec):
    f, y0, y1, x0, x1 = spec; return rf.read_map(os.path.join(D, f))[:, y0:y1, x0:x1].astype(np.float32)
def shared(a, b, within=5.0): return rf.found(a, b, within)
def xyz(zyx): return np.c_[zyx[:, 2], zyx[:, 1], zyx[:, 0]]
def lineup_job(A, Ps, Pl, seed, step, starts):
    """The line-ups, in a process of their own beside the searches: where the answer is known, then their real list
    against each cell, each with decoy clouds put through the very same steps."""
    rl = np.random.default_rng(seed); out = {}; t0 = time.time()
    for share in (0.6, 0.4):
        fake = rf.pretend(rl, Ps, share); out['known%d' % (100 * share)] = (rf.line_up(fake, Ps, step=step, starts=starts)[0], rf.line_up(rf.decoy(rl, fake), Ps, step=step, starts=starts)[0])
    out['small'] = rf.line_up(A, Ps, step=step, starts=starts); out['small_decoys'] = [rf.line_up(rf.decoy(rl, A), Ps, step=step, starts=starts)[0] for _ in range(2)]
    out['large'] = rf.line_up(A, Pl, step=step, starts=starts)[0]; out['large_decoys'] = [rf.line_up(rf.decoy(rl, A), Pl, step=step, starts=starts)[0] for _ in range(2)]; out['seconds'] = time.time() - t0; return out

def main():
    D, CELL = sys.argv[1], sys.argv[2]; practice = len(sys.argv) > 3 and sys.argv[3] == 'practice'; seed = 900 if practice else 60; marks = []; T0 = time.time()
    MAIN, COUNT, PLANT, HARD, MORE = (45, 45, 45, 90, (90,)) if practice else (20, 30, 30, 90, (45,)); LSTEP, LSTARTS = (6.0, 8) if practice else (4.0, 24)
    say('Experiment 60%s: finding ribosomes in the frozen picture with the virtual wave computer (seed %d)' % (' (practice)' if practice else '', seed))
    def mark(name, ok): marks.append((name, bool(ok))); say('   -> %s: %s' % (name, 'HOLDS' if ok else 'DOES NOT HOLD'))

    # ---------------------------------------------------------------- R1 the pieces
    say('\nR1 The pieces')
    good = all(rf.sha(os.path.join(D, f)) == h for f, h in rf.SHA.items()); say('   the three public files match their checksums: %s' % good)
    xyz_, w = rf.read_cif(os.path.join(D, '5mdz.cif.gz')); Tf = rf.template(xyz_, w); t1 = rf.turned(Tf, np.eye(3)); Mb = rf.ball(rf.BOX, rf.RBALL)
    say('   the model: %d atoms of the ribosome structure 5MDZ, blurred to %.0f A on %.2f A voxels; %.1f%% of its mass is inside the ball of %d voxels' % (len(w), rf.RES, rf.VOX, 100 * t1[Mb].sum() / t1.sum(), Mb.sum()))
    small = box_of(D, SMALL); rng = np.random.default_rng(seed); R = rf.random_turn(rng); sub = small[:, :160, :160].copy(); t = -rf.turned(Tf, R); tm = np.where(Mb, t - t[Mb].mean(), 0.0); h = rf.BOX // 2
    sub[45 - h:45 + h, 80 - h:80 + h, 80 - h:80 + h] = np.where(Mb, tm / tm.std() * 5, sub[45 - h:45 + h, 80 - h:80 + h, 80 - h:80 + h]); G = rf.Finder(sub, wedge=None); g = G.search(Tf, [R]); at = np.unravel_index(np.argmax(g), g.shape)
    say('   a copy written into the picture at (45, 80, 80), searched at its own turn: best score %.4f at %s' % (g.max(), tuple(int(v) for v in at)))
    pos = [(int(rng.integers(12, 79)), int(rng.integers(40, 120)), int(rng.integers(40, 120))) for _ in range(5)]; mv = G.ready(t); err = max(abs(float(g[p]) - G.direct(mv, p)) for p in pos)
    say('   one pass against the same score worked out one position at a time, five positions: largest difference %.1e' % err)
    mark('R1 the pieces are what they should be', good and abs(float(g.max()) - 1) < 2e-3 and tuple(at) == (45, 80, 80) and err < 1e-3)

    # ---------------------------------------------------------------- the searches of the two cells
    F = rf.Finder(small); lists = {}; secs = {}
    def run(key, rots, model=None, **kw):
        t0 = time.time(); p0 = F.passes; sc = F.search(Tf if model is None else model, rots, **kw); pk, pv = rf.peaks(sc, 2000); lists[key] = (pk, pv); secs[key] = (time.time() - t0, F.passes - p0); return sc
    sc_main = run(COUNT, rf.euler_set(COUNT))
    large = box_of(D, LARGE); FL = rf.Finder(large); t0 = time.time(); pkl, pvl = rf.peaks(FL.search(Tf, rf.euler_set(COUNT)), 3000); large_note = (np.prod(FL.shape) / 1e6, len(rf.euler_set(COUNT)), time.time() - t0); lshape = large.shape; del FL, large
    A = np.loadtxt(os.path.join(CELL, THEIRS), delimiter=','); Ps = xyz(lists[COUNT][0])[:550]; Pl = xyz(pkl)
    import multiprocessing as mp
    pool = mp.get_context('fork').Pool(1); job = pool.apply_async(lineup_job, (A, Ps, Pl[:550], seed + 6, LSTEP, LSTARTS))        # runs beside what follows
    if MAIN != COUNT: sc_main = run(MAIN, rf.euler_set(MAIN), tell=500)
    others = [st for st in (COUNT,) + MORE if st != MAIN]
    for st in others:
        if st not in lists: run(st, rf.euler_set(st))
    Tm = Tf[:, :, ::-1].copy(); ballc = rf.ball(rf.BOX, 7.0).astype(np.float32); one = [np.eye(3)]; run('one', one); run('ball', one, cube=ballc); run('mirror', rf.euler_set(COUNT), model=Tm)

    # ---------------------------------------------------------------- R2 the small cell
    say('\nR2 The small cell (EMD-23661): a field of %d x %d x %d = %.1f million channels' % (*F.shape, np.prod(F.shape) / 1e6))
    pk, pv = lists[MAIN]; say('   turns every %d degrees: %d passes, %.0f s (%.3f s a pass)' % (MAIN, secs[MAIN][1], secs[MAIN][0], secs[MAIN][0] / secs[MAIN][1]))
    say('   scores of the finds ranked 1, 100, 250, 547, 1000, 2000: %s' % ', '.join('%.3f' % pv[i] for i in (0, 99, 249, 546, 999, 1999)))
    P = xyz(pk); c, M = rf.cell_of(P[:250]); area = np.pi / np.sqrt(np.linalg.det(M)); searched = (small.shape[1] - rf.BOX) * (small.shape[2] - rf.BOX); ins = rf.inside(P, c, M)
    say('   the ellipse of the best 250 finds: centre (%.0f, %.0f) in the box, half-widths %s voxels; it covers %.0f%% of the searched area' % (c[0], c[1], ' and '.join('%.0f' % v for v in 1 / np.sqrt(np.linalg.eigvalsh(M))[::-1]), 100 * area / searched))
    share = float(ins[250:750].mean()); say('   of the finds ranked 251 to 750: %.0f%% inside it (of 751 to 1250: %.0f%%; of 1251 to 2000: %.0f%%)' % (100 * share, 100 * ins[750:1250].mean(), 100 * ins[1250:2000].mean()))
    mark('R2 the next 500 finds are inside the cell: at least 80% in an ellipse that covers under 70% of the searched area', share >= 0.80 and area / searched < 0.70)

    # ---------------------------------------------------------------- R3 counts against the scientists' counts
    say('\nR3 Counts against the scientists\' own (turns every %d degrees in both cells)' % COUNT)
    say('   the large cell (EMD-23660): a field of %.1f million channels, %d passes, %.0f s' % large_note)
    pvs = lists[COUNT][1]; cut = float(pvs[THEIR_COUNT['small'] - 1]); nl = int((pvl >= cut).sum()); say('   the score that leaves %d finds in the small cell (their count there): %.4f' % (THEIR_COUNT['small'], cut))
    say('   the large cell at the same score: %d finds; their count %d (ours is %.0f%% of theirs)' % (nl, THEIR_COUNT['large'], 100.0 * nl / THEIR_COUNT['large']))
    cl, Ml = rf.cell_of(Pl[:250]); say('   the large cell: of its finds ranked 251 to 750, %.0f%% inside the ellipse of its best 250 (which covers %.0f%% of the searched area)' % (100 * rf.inside(Pl, cl, Ml)[250:750].mean(), 100 * np.pi / np.sqrt(np.linalg.det(Ml)) / ((lshape[1] - rf.BOX) * (lshape[2] - rf.BOX))))
    mark('R3 the count carries from one cell to the other: within a fifth of their %d' % THEIR_COUNT['large'], abs(nl / THEIR_COUNT['large'] - 1) <= 0.2)

    # ---------------------------------------------------------------- R4 planted copies in ice
    say('\nR4 Copies planted at known places in real ice (beside the large cell), each at a random turn of its own; turns every %d degrees' % PLANT)
    sd = F.local_sd(); zi, yi, xi = (pk[:250, k].astype(int) for k in range(3)); size = pv[:250] * sd[zi, yi, xi] * np.sqrt(F.N); a1 = float(np.median(size))
    say('   how strong the real ones are: the best 250 finds of the small cell read %.0f in the middle (10th to 90th percentile %.0f to %.0f), in grey steps' % (a1, *np.percentile(size, (10, 90))))
    ice = box_of(D, ICE); where = rf.spots(np.random.default_rng(seed + 1), ice.shape, 100, 16, (12, 24, 24)); rots = rf.euler_set(PLANT); res = {}
    FI = rf.Finder(ice); b0 = rf.peaks(FI.search(Tf, rots), 200)[1]; say('   the ice before planting: best score %.3f, 100th %.3f, 200th %.3f (the ice has dark specks of its own)' % (b0[0], b0[99], b0[199])); del FI
    for part in (1.0, 0.5, 0.25):
        FP = rf.Finder(rf.plant(ice, Tf, where, np.random.default_rng(seed + 2), a1 * part, Mb)); p1 = rf.peaks(FP.search(Tf, rots), 200)[0]; p2 = rf.peaks(FP.search(Tf, one, cube=ballc), 200)[0]; res[part] = [rf.found(where, p1[:100]), rf.found(where, p1), rf.found(where, p2[:100]), rf.found(where, p2)]
        if part == 0.5: p3 = rf.peaks(FP.search(Tm, rots), 200)[0]; res['mirror'] = (rf.found(where, p3[:100]), rf.found(where, p3))
        if part == 1.0: FH = FP
        say('   100 copies at %3.0f%% of the real strength: among the best 100 finds %3d, among the best 200 %3d;  a plain ball (1 pass): %3d and %3d' % (100 * part, *res[part]))
    say('   the mirror image of the ribosome on the copies at 50%%: %d and %d' % res['mirror'])
    mark('R4 at the real ones\' strength the planted copies are found: at least 85 of 100 among the best 200', res[1.0][1] >= 85)
    mark('R6 on planted copies a plain ball does as well: at no strength does the ribosome model find 6 or more copies beyond the ball (best 200)', all(res[p][1] - res[p][3] < 6 for p in (1.0, 0.5, 0.25)))

    # ---------------------------------------------------------------- R5 planted copies inside the cell
    say('\nR5 Copies planted inside the small cell, among the real ones (100 copies, at the real strength, 14 voxels or more from the best 1,000 finds)')
    inner = lambda p: bool(rf.inside(np.array([[p[2], p[1], p[0]]], float), c, M, 0.9)[0]); wh2 = rf.spots(np.random.default_rng(seed + 3), small.shape, 100, 16, (12, 24, 24), avoid=lists[COUNT][0][:1000], keep_out=14.0, ok=inner); nb = THEIR_COUNT['small'] + 100
    FC = rf.Finder(rf.plant(small, Tf, wh2, np.random.default_rng(seed + 4), a1, Mb)); pc = rf.peaks(FC.search(Tf, rots), 1000)[0]; n5 = [rf.found(wh2, pc[:nb]), rf.found(wh2, pc)]; p5b = rf.peaks(FC.search(Tf, one, cube=ballc), 1000)[0]; del FC
    say('   planted %d; among the best %d finds: %d; among the best 1,000: %d;  a plain ball (1 pass): %d and %d' % (len(wh2), nb, n5[0], n5[1], rf.found(wh2, p5b[:nb]), rf.found(wh2, p5b)))
    mark('R5 in the crowd they are still found: at least 60 of 100 among the best %d' % nb, n5[0] >= 60)

    # ---------------------------------------------------------------- R7 turns
    say('\nR7 How many turns (the small cell; a find is shared when the other list has one within 5 voxels)')
    a500 = lists[MAIN][0][:500]; sh = {}; names = {'one': 'one turn only (1 pass)', 'ball': 'a plain ball of 7 voxels (1 pass)', 'mirror': 'the mirror image of the ribosome, turns every %d degrees' % COUNT, MAIN: 'the ribosome model, turns every %d degrees (%d passes)' % (MAIN, len(rf.euler_set(MAIN)))}
    for st in others: names[st] = 'the ribosome model, turns every %d degrees (%d passes)' % (st, len(rf.euler_set(st)))
    for key in others + ['one', 'ball', 'mirror']: sh[key] = shared(a500, lists[key][0][:500]); say('   %-62s shares %3d of the best 500 (%.0f%%); its 500th score %.3f' % (names[key] + ':', sh[key], sh[key] / 5.0, lists[key][1][499]))
    mark('R7 the list does not hang on fine turns: turns every %d degrees share at least 75%% of the best 500' % others[0], sh[others[0]] >= 375)

    # ---------------------------------------------------------------- R8 what a built correlator would need
    say('\nR8 What a built correlator would add (the ice with copies at the real strength; turns every %d degrees, %d passes; found among the best 200)' % (HARD, len(rf.euler_set(HARD))))
    rh = rf.euler_set(HARD); outs = FH.search(Tf, rh, noise=(0.01, 0.05, 0.2), rng=np.random.default_rng(seed + 5)); base = rf.found(where, rf.peaks(outs[0], 200)[0]); say('   no limits: %d of 100' % base); hw = {}
    for name, o in zip(('1%', '5%', '20%'), outs[1:]): hw['noise ' + name] = rf.found(where, rf.peaks(o, 200)[0]); say('   detector noise of %s of each pass\'s largest value: %d' % (name, hw['noise ' + name]))
    for bits in (8, 6, 4, 2): hw[bits] = rf.found(where, rf.peaks(FH.search(Tf, rh, filt=rf.limited(bits)), 200)[0]); say('   the mask held to %d bits (strength and phase each): %d' % (bits, hw[bits]))
    hw['phase'] = rf.found(where, rf.peaks(FH.search(Tf, rh, filt=rf.limited(phase_only=True)), 200)[0]); say('   a phase-only mask: %d' % hw['phase'])
    say('   the picture itself is 8 bits a voxel as deposited (values -128 to 127)')
    mark('R8 an 8-bit mask is enough here: within 5 of the count with no limits', abs(hw[8] - base) <= 5)
    del FH

    # ---------------------------------------------------------------- R9 speed
    say('\nR9 Speed')
    mv = F.ready(-rf.turned(Tf, R)); pos = [(int(rng.integers(12, 79)), int(rng.integers(40, 440)), int(rng.integers(40, 410))) for _ in range(200)]; t0 = time.time(); n = 0
    while time.time() - t0 < 2.0:
        for p in pos: F.direct(mv, p)
        n += len(pos)
    per = (time.time() - t0) / n; valid = int(np.isfinite(sc_main).sum()); apass = secs[MAIN][0] / secs[MAIN][1]; ratio = per * valid / apass
    say('   one position at a time (the ball\'s %d voxels multiplied and summed): %.1f millionths of a second each, times %d positions = %.0f s a turn; one pass: %.3f s; %.0f times faster' % (F.N, per * 1e6, valid, per * valid, apass, ratio))
    say('   by count: %.1f billion multiplications a turn one at a time; at a billion a second that is %.0f s, %.0f times a pass' % (F.N * valid / 1e9, F.N * valid / 1e9, F.N * valid / 1e9 / apass))
    say('   the whole search of the small cell: %d turns x %d positions = %.1f billion placements scored in %.0f s' % (secs[MAIN][1], valid, secs[MAIN][1] * valid / 1e9, secs[MAIN][0]))
    say('   (the lens here is an ordinary Fourier transform on the processor: the virtual machine adds no speed of its own)')
    mark('R9 every position at once is worth it: a pass is at least 100 times faster than one position at a time', ratio >= 100)

    # ---------------------------------------------------------------- R10 the scientists' own positions
    say('\nR10 Against the scientists\' own 503 positions for the small cell (their list is the cell\'s cloud made into a ball by a linear map they did not publish, rounded to 8 nm boxes)')
    out = job.get(); pool.close(); k60, k40 = out['known60'], out['known40']
    say('   the line-up tried where the answer is known (a pretend list, 60%% of it our own finds): %d of 503 pair up within 7 voxels; a decoy cloud: %d' % k60)
    say('   the same with 40%% of it our own finds: %d; a decoy cloud: %d' % k40)
    mark('R10a the line-up works where the answer is known: at 60% overlap at least twice the decoy\'s pairs', k60[0] >= 2 * k60[1])
    n, B, d = out['small']; ds, dl = out['small_decoys'], out['large_decoys']
    say('   their 503 against our best 550 finds (turns every %d degrees) in the small cell: %d pair up; two decoy clouds put through the same steps: %d and %d' % (COUNT, n, *ds))
    say('   the same against the large cell (which their list is not from): %d; two decoy clouds: %d and %d  (the line-ups took %.0f s beside the searches)' % (out['large'], *dl, out['seconds']))
    mark('R10b their list fits the small cell\'s picture and not the large cell\'s: at least 1.5 times the larger decoy there, under 1.5 times here', n >= 1.5 * max(ds) and out['large'] < 1.5 * max(dl))
    u, sv, vt = np.linalg.svd(B); Q = A @ B.T + d; say('   the map found: one of their 8 nm boxes is %.2f, %.2f and %.2f voxels along the cell\'s three axes (the cell was flattened %.1f times); the thin axis is the picture\'s depth (%.2f)' % (*sv, sv[0] / sv[2], abs(u[2, 2])))
    half = np.random.default_rng(seed + 7).permutation(len(A)) < len(A) // 2; Bh, dh = rf.soften(A[half], Ps, B, d, sigmas=(5.0, 3.5))
    for tl in (7, 6, 6): q = rf.pairs(A[half] @ Bh.T + dh, Ps, tl); sol = np.linalg.lstsq(np.c_[A[half][q[:, 0]], np.ones(len(q))], Ps[q[:, 1]], rcond=None)[0]; Bh = sol[:3].T; dh = sol[3]
    hin, hout = len(rf.pairs(A[half] @ Bh.T + dh, Ps, 7.0)), len(rf.pairs(A[~half] @ Bh.T + dh, Ps, 7.0)); say('   held out: the map fitted again on %d of their points pairs %d of them, and %d of the other %d' % (half.sum(), hin, hout, (~half).sum()))
    mark('R10c the map is not fitted to its own pairs: the held-out half pairs at least 0.8 times as often as the fitted half', hout / (~half).sum() >= 0.8 * hin / half.sum())
    shifts = [np.array(v, float) for v in ((25, 0, 0), (-25, 0, 0), (0, 25, 0), (0, -25, 0))]; tab = {}
    say('   how many of their 503 have one of our finds within 7 voxels (12 nm), with the same map for every list; blind = their points moved 25 voxels sideways, mean of four ways:')
    for key in [MAIN] + others + ['one', 'ball', 'mirror']:
        L = xyz(lists[key][0]); tab[key] = [len(rf.pairs(Q, L[:m], 7.0)) for m in (550, 1000, 2000)] + [float(np.mean([len(rf.pairs(Q + v, L[:m], 7.0)) for v in shifts])) for m in (550, 1000)]
        say('   %-62s best 550: %3d (blind %3.0f)   best 1,000: %3d (blind %3.0f)   best 2,000: %3d' % (names[key] + ':', tab[key][0], tab[key][3], tab[key][1], tab[key][4], tab[key][2]))
    mark('R10d their ribosomes are in our list far more than blind: among our best 1,000 at least 2.5 times the blind count', tab[MAIN][1] >= 2.5 * tab[MAIN][4])
    mark('R10e the shape adds little there too: the ribosome model and the plain ball pair within 25 of each other among the best 1,000', abs(tab[MAIN][1] - tab['ball'][1]) < 25)
    pr = rf.pairs(Q, P[:1000], 7.0); hit = np.zeros(len(A), bool); hit[pr[:, 0]] = True; r = P[:1000][pr[:, 1]] - Q[pr[:, 0]]
    say('   pairs with our best 1,000: offsets %.1f, %.1f and %.1f voxels (root mean square) along x, y and depth; rounding to their boxes alone gives %.1f and %.1f sideways' % (*np.sqrt((r ** 2).mean(0)), *(np.sort(np.abs(B[:2]).max(1)) / np.sqrt(12))[::-1]))
    say('   by depth in the ice (their ball\'s third axis, six layers from one face to the other): share of their points paired with our best 1,000: %s' % ', '.join('%.0f%% of %d' % (100 * hit[(A[:, 2] >= lo) & (A[:, 2] < lo + 8)].mean(), ((A[:, 2] >= lo) & (A[:, 2] < lo + 8)).sum()) for lo in range(-24, 24, 8)))

    say('\nMarks: %d of %d hold' % (sum(ok for _, ok in marks), len(marks)))
    for name, ok in marks: say('   %-5s %s' % ('yes' if ok else 'NO', name))
    say('passes on the small cell\'s field: %d; time in all %.0f s' % (F.passes, time.time() - T0))

if __name__ == '__main__': main()
