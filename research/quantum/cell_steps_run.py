"""Experiment 62: one HeLa cell dying, step by step.

The person, after experiment 61's balance sheet: "ok, so we are going from problem or initial event to final
state, but we need to do it step by step, like nature does, like a cell does." A balance sheet has no time in it:
it names an end state and says nothing of the way there. This follows the way.

The system. A death signal (the ligand CD95L, 500 ng/ml) reaches a HeLa cell. Receptors switch on, the adaptor
FADD joins them and makes platforms, caspase-8 lands on a platform and is cut in two places (to p43, which stays on
the platform and does most of the cutting, then to p18, which floats free and soon dies), and the caspase cuts Bid,
whose cut form carries the message on to the mitochondria. The biologists also put two marker proteins in the cell
that glow differently once cut, and filmed single cells. Their model of it: Kallenberger, Beaudouin, Claus, Fischer,
Sorger, Legewie and Eils, Science Signaling 7, ra23 (2014): 18 substances, 19 steps, 15 rate constants fitted to
those films. It is public and curated at BioModels (BIOMD0000000525 for HeLa cells made to carry extra receptor,
BIOMD0000000526 for ordinary HeLa).

Three ways to run the same 19 steps, all our own code (cell_steps.py). The model file is read by our own reader;
the curators' exported equations are read as text, as a second transcription to check ours against; nobody's
program is run.
 - smooth: amounts as continuous numbers, moved on by our own stepper in steps of 3 seconds. The published way.
 - a standard solver, only to check the stepper.
 - molecule by molecule: one reaction event at a time, its moment and its kind drawn at random with chances set by
   how many molecules are about (Gillespie's method, as for the minimal cell of experiment 58).

Usage: python -I cell_steps_run.py DATA            the run (seed 62)
       python -I cell_steps_run.py DATA practice   the practice pass (seed 900, fewer cells)
DATA holds BIOMD0000000525.xml, BIOMD0000000526.xml and BIOMD0000000525.ode as downloaded from BioModels
(checksums in this file). None is in the repository.

Readings, fixed before the run
T1  The model is read right: the files match their checksums; 18 substances and 19 steps; "who changes in which
    step" has no entry different from the curators' own exported equations; and the steps laid out as plain
    products give the rate laws as written to 1 part in a million at 200 random states.
T2  The smooth run is the published one: 60 minutes after the signal, the two markers, p43 and p18 are within 3%
    of the curators' picture (their run, "checked with the authors"; read off the picture by eye: 3980, 175, 47,
    8.4).
T3  Our stepper is right: within a thousandth of a unit of a standard solver, any substance, any time.
T4  The path: seven moments in the order practice showed (the adaptor half joined, uncut caspase-8 on the platforms
    at its most, first marker half cut, Bid half cut, second marker half cut, p43 at its most, p18 at its most), and
    p43 does more than half of the Bid cutting (the paper: p43 "is responsible for most of the caspase-8 activity").
T5  Molecule by molecule gives the smooth answer in a cell this size: 8 cells at 1,935 molecules a unit (the
    paper's 3 x 10^5 caspase-8 molecules a cell are the model's 155 units), their mean within 1% of the smooth run
    at 60 minutes for the same four quantities.
T6  Chance alone is small here: across identical real-size cells the moment half the Bid is cut varies by under 1%
    (sd over mean), and over 1, 10 and 100 molecules a unit (200, 200 and 60 cells) the spread falls as the size to
    a power between -0.6 and -0.4 (the square-root law).
T7  a. What makes cells differ is what they start with: 400 cells whose six starting amounts are each drawn with a
       25% spread show at least 10 times the chance-only spread of T6.
    b. As the paper found, ordinary HeLa cells differ more from one another than the cells with extra receptor.
T8  The dose curve has the published shape: over the paper's doses (50 ng/ml to 10 micrograms/ml) ordinary HeLa is
    quickest at a middle dose and slower again at the highest (the paper's "inverse bell"). The cells with extra
    receptor are reported.
T9  The signal washed away after 1, 2, 5, 10, 20 and 40 minutes: reported. A question only a step-by-step model
    can be asked; nothing here to check the answer against.
T10 What it costs, reported: seconds, events, and what stands between this and a whole cell.

Known before the run (the practice pass, out/cell_steps_practice.out; 11 of 11 marks; 138 s)
- Read right: 47 entries of "who changes in which step" in the curators' export, 47 in ours, none different.
- At 60 minutes ours against the picture: 3974.7 for about 3980, 174.4 for about 175, 46.8 for about 47, 8.43 for
  about 8.4. Against the standard solver: 4 parts in 100 million of a unit.
- The path: adaptor half joined at 15.7 min, uncut caspase-8 on platforms at its most at 28.6, first marker half
  cut at 46.2, Bid half cut at 63.7, second marker at 91.6, p43 at its most at 104.4, p18 at 107.1. p43 did 85% of
  the Bid cutting. A free p18's half-life is 10.7 min by the model's constant (the paper's best fits: about 7).
- Molecule by molecule: 7,036 events a cell at 1 molecule a unit, 13.6 million at real size (100 s a cell). The
  moment half the Bid is cut varied by 7.2%, 1.9%, 0.71% and, at real size, 0.14% (4 cells: 63.80, 63.67, 63.89,
  63.77 min for the smooth run's 63.73): the power came out -0.50.
- Different starting amounts (100 cells): spread 14% with extra receptor (a tenth of cells before 52 min, a tenth
  after 77), 25% for ordinary HeLa (136 and 265 min around a middle of 197). That is 100 times chance alone.
- Dose, ordinary HeLa: 418, 307, 222, 192, 188, 241, 365, 665 min from 50 ng/ml to 10 micrograms/ml: quickest at
  1,000. With extra receptor: 119 down to 55 and back to 57.
- Washed away after 1 minute half the Bid is still cut, 20 hours on; after 10 minutes, at 94 min; after 40, on time.
- Slips mended in practice: the time unit is minutes, first taken for seconds (the first run had the cell dead in
  41 seconds); half-moments were first read between readings 50 minutes apart (41 for 46.2 min); six of the 19 rate
  laws have a sum inside, so "every law is one product" was wrong and each law is now spread into products (25 in
  all); walking the rate laws at every event cost about 50 millionths of a second an event, laid out it costs 7.
- A first guess that practice showed wrong: that chance at the level of molecules is why cells of one kind die at
  different times. At this size (about 13 million molecules in the pathway) it moves the moment by about 5 seconds.

Limits
- This is the authors' model, carried faithfully by our own code. T1 to T3 test our code. T4, T7b and T8 hold the
  model against statements in the paper that the model was built and fitted to show, so they test that nothing was
  lost in carrying it, not that the model is right about cells. T5 to T7a are facts about the model at a cell's
  size, not measurements of cells.
- It stops at Bid. The mitochondria, the later caspases and death itself are not in it. "Half the Bid cut" is our
  yardstick for a cell's moment; the paper uses a level of cut Bid drawn for each cell.
- The 25% spread of starting amounts is ours (a usual figure for protein levels from cell to cell). The paper
  measured its own spreads; they are in its supplement, which was not read.
- The size (1,935 molecules a unit) rests on one figure in the paper. Chance is put on the 19 steps only: the
  switching-on of receptors by ligand is a formula in the model, not steps, so chance there is left out; a step
  that needs two of the same molecule uses n times n, not n times n-1; and molecules have no place, though the
  paper itself stresses that p43 stays at the platform.
- Washing the signal away assumes the receptors switch off at once while the platforms already built stay as the
  model has them (they fall apart with a half-life of about 9 hours). Untested.
- 19 steps and 15 constants, known because one laboratory filmed single cells for this one pathway. Nothing like
  it exists for a whole human cell. Experiment 61's 10,600 reactions have no rate constants at all.
- The wave computer and the quantum machine were not used. Following steps in time is the ordinary computer's work.
- Kinetic models, Runge-Kutta and Gillespie's method are textbook. Nothing here is new to science.
- HeLa cells come from a tumour taken from Henrietta Lacks in 1951 without her knowledge or consent. Everything
  used here is public and about the cell line's chemistry.
"""

import math, os, sys, time
import multiprocessing as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cell_steps as cs

MODEL = 'BIOMD0000000525.xml'        # HeLa cells made to carry extra receptor ("CD95-HeLa"): the paper's main cells
WILD = 'BIOMD0000000526.xml'         # ordinary HeLa: about a tenth of the receptor
EXPORT = 'BIOMD0000000525.ode'
SHA = {MODEL: '8f913de0a7e30cba776859ae02d622c980966ab5adb881f4316ad0362158a3dc', WILD: '86701a1a083d8465c21af7a3dcd2865b0c02b989dbf8aec8b131070a9a91b381', EXPORT: '2485178d6124b1560f0e76bd1b1c6ed5d8a0615fa542d8ccefa2f51ce9e2a854'}
PICTURE = {'PrER_mGFP': 3980.0, 'PrNES_mCherry': 175.0, 'p43': 47.0, 'p18': 8.4}    # the curators' picture at 60 min
REAL = 3.0e5 / 155.0                 # molecules per unit: the paper's 3 x 10^5 caspase-8 molecules a cell are 155 units
END = 600.0                          # minutes followed
DAY = 1440.0
SPREAD = 0.25                        # cell-to-cell spread of starting amounts (ours, not the paper's; see Limits)
VARIED = ('CD95', 'FADD', 'p55free', 'Bid', 'PrNES_mCherry', 'PrER_mGFP')
NG = 16.6 / 500.0                    # model units of ligand per ng/ml
DOSES = (50, 100, 250, 500, 1000, 2500, 5000, 10000)


def say(s):
    print(s, flush=True)


def cv(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / x.mean())


def one_cell(job):
    """One cell lived molecule by molecule, in a process of its own."""
    path, scale, seed, end = job
    M = cs.Steps(path); F = cs.Fast(M); i = {s: k for k, s in enumerate(F.names)}
    y0 = F.start(); grid = np.array([60.0])
    t0 = time.time()
    out, seen, count = cs.one_by_one(F, y0, end, scale, np.random.default_rng(seed), grid,
                                     watch=[(i['Bid'], y0[i['Bid']] / 2), (i['PrNES_mCherry'], y0[i['PrNES_mCherry']] / 2)])
    return dict(bid=seen[0], marker=seen[1], at60=out[0], events=int(count.sum()), count=count, seconds=time.time() - t0)


def main():
    D = sys.argv[1]
    practice = len(sys.argv) > 2 and sys.argv[2] == 'practice'
    seed = 900 if practice else 62
    CELLS = {1: 100, 10: 60, 100: 12, 'real': 4} if practice else {1: 200, 10: 200, 100: 60, 'real': 8}
    NVAR = 100 if practice else 400
    marks = []
    T0 = time.time()
    rng = np.random.default_rng(seed)
    say('Experiment 62%s: one HeLa cell dying, step by step (seed %d)' % (' (practice)' if practice else '', seed))

    def mark(name, ok):
        marks.append((name, bool(ok)))
        say('   -> %s: %s' % (name, 'HOLDS' if ok else 'DOES NOT HOLD'))

    # ---------------------------------------------------------------- T1 the reader
    say('\nT1 The model is read right')
    good = all(cs.sha(os.path.join(D, f)) == h for f, h in SHA.items())
    say('   the three files match their checksums: %s' % good)
    M = cs.Steps(os.path.join(D, MODEL)); F = cs.Fast(M); ix = {s: k for k, s in enumerate(F.names)}
    say('   %s' % M.name)
    say('   %d substances, %d steps, %d constants, %d rule; no step changes %s' % (
        len(M.species), len(M.rxn), len(M.param), len(M.rules), ' and '.join(M.fixed)))
    ex = cs.exported(os.path.join(D, EXPORT), M.species)
    mine = {(M.species[a], b + 1): M.S[a, b] for a in range(M.S.shape[0]) for b in range(M.S.shape[1]) if M.S[a, b]}
    diff = sum(1 for k in set(ex) | set(mine) if ex.get(k, 0.0) != mine.get(k, 0.0))
    say('   who changes in which step, against the curators\' own exported equations: %d entries theirs, %d ours, %d differ' % (
        len(ex), len(mine), diff))
    y0 = F.start(); r2 = np.random.default_rng(1); worst = 0.0
    for _ in range(200):
        y = y0.copy(); y[:len(M.species)] = np.where(F.moving[:len(M.species)], r2.random(len(M.species)) * 300, y[:len(M.species)])
        a, b = M.rates(y[:len(M.species)]), F.rates(y)
        worst = max(worst, float(np.max(abs(a - b) / (abs(a) + 1e-12))))
    say('   the %d steps laid out as %d plain products against the rate laws as written, 200 random states: largest difference %.1e' % (
        len(M.rxn), len(F.coef), worst))
    mark('T1 the model is read right: checksums, 18 substances and 19 steps, no entry differs from the curators\' export, fast form equal to 1 part in a million',
         good and len(M.species) == 18 and len(M.rxn) == 19 and diff == 0 and len(ex) > 30 and worst < 1e-6)

    # ---------------------------------------------------------------- T2 the published curves
    say('\nT2 Against the curators\' picture (their run of the same model, checked with the authors), 60 minutes after the signal')
    t0 = time.time(); ts, ys = cs.smooth(F, y0, END, 0.05); t_smooth = time.time() - t0
    k60 = int(np.argmin(abs(ts - 60.0))); off = {}
    for s, v in PICTURE.items():
        off[s] = abs(ys[k60, ix[s]] / v - 1)
        say('   %-14s ours %8.2f   read off their picture: about %g   (%.1f%% apart)' % (s, ys[k60, ix[s]], v, 100 * off[s]))
    mark('T2 the smooth run is the published one: all four within 3% of the picture at 60 minutes', max(off.values()) < 0.03)

    # ---------------------------------------------------------------- T3 our stepper
    say('\nT3 Our own stepper against a standard solver (600 minutes, %d steps of 3 seconds)' % (len(ts) - 1))
    tr, yr = cs.reference(F, y0, END); kk = [int(np.argmin(abs(ts - t))) for t in tr]
    d3 = float(np.max(abs(ys[kk] - yr)))
    say('   largest difference in any substance at any time: %.1e of the model\'s units (the largest amount is %.0f); ours took %.2f s' % (d3, yr.max(), t_smooth))
    mark('T3 our stepper is right: within a thousandth of a unit of the standard solver', d3 < 1e-3)

    # ---------------------------------------------------------------- T4 the path
    say('\nT4 The path, in order (what a balance sheet has no notion of)')
    half = lambda s: cs.half_time(ts, ys[:, ix[s]], y0[ix[s]] / 2)
    peak = lambda s: (float(ts[ys[:, ix[s]].argmax()]), float(ys[:, ix[s]].max()))
    path = [('half the adaptor (FADD) has joined a switched-on receptor', half('FADD')),
            ('uncut caspase-8 on the platforms at its most (%.0f units)' % peak('DISCp55')[1], peak('DISCp55')[0]),
            ('the first marker protein half cut', half('PrNES_mCherry')),
            ('half the Bid cut (the message that goes on to the mitochondria)', half('Bid')),
            ('the second marker protein half cut', half('PrER_mGFP')),
            ('the half-cut caspase p43, the main cutter, at its most (%.0f units)' % peak('p43')[1], peak('p43')[0]),
            ('the free caspase p18 at its most (%.1f units)' % peak('p18')[1], peak('p18')[0])]
    for nm, t in path:
        say('   %6.1f min  %s' % (t, nm))
    order = [t for _, t in path]
    say('   at 600 min: Bid left %.2f of %.0f; p43 left %.1f; caspase-8 never used %.1f of %.0f' % (
        ys[-1, ix['Bid']], y0[ix['Bid']], ys[-1, ix['p43']], ys[-1, ix['p55free']], y0[ix['p55free']]))
    w43 = np.trapezoid(ys[:, ix['Bid']] * ys[:, ix['p43']], ts); w18 = np.trapezoid(ys[:, ix['Bid']] * ys[:, ix['p18']], ts)
    say('   who cut the Bid: p43 (held on the platform) %.0f%%, p18 (free) %.0f%%. The paper: p43 "is responsible for most of the caspase-8 activity".' % (
        100 * w43 / (w43 + w18), 100 * w18 / (w43 + w18)))
    say('   a free p18 lasts %.1f minutes (half-life, from the model\'s constant); the paper\'s best fits say about 7' % (math.log(2) / M.param['kdiss_p18']))
    mark('T4 the path is in the order practice showed, and p43 does more than half of the Bid cutting',
         all(order[k] < order[k + 1] for k in range(len(order) - 1)) and w43 > w18)

    # ---------------------------------------------------------------- T5, T6 molecule by molecule
    say('\nT5 Molecule by molecule: one reaction event at a time, drawn at random (a real cell: %.0f molecules a unit, from the paper\'s 3 x 10^5 caspase-8 molecules)' % REAL)
    pool = mp.get_context('fork').Pool(4)
    res = {}
    for sc in (1, 10, 100, 'real'):
        jobs = [(os.path.join(D, MODEL), REAL if sc == 'real' else float(sc), seed * 1000 + 17 * n + (0 if sc == 'real' else int(sc)), END) for n in range(CELLS[sc])]
        t0 = time.time(); res[sc] = pool.map(one_cell, jobs)
        r = res[sc]; bt = np.array([x['bid'] for x in r if x['bid'] is not None])
        say('   %-28s %3d cells, %10.0f events a cell, %6.1f s a cell: half the Bid cut at %.2f min in the middle, spread (sd / mean) %.3f%%%s' % (
            ('a real cell (%.0f a unit)' % REAL) if sc == 'real' else ('%d molecule%s a unit' % (sc, '' if sc == 1 else 's')),
            len(r), np.mean([x['events'] for x in r]), np.mean([x['seconds'] for x in r]), float(np.median(bt)), 100 * cv(bt),
            '' if len(bt) == len(r) else '; %d never got there' % (len(r) - len(bt))))
    pool.close()
    real = res['real']; m60 = np.mean([x['at60'] for x in real], axis=0); o5 = {}
    for s in PICTURE:
        o5[s] = abs(m60[ix[s]] / ys[k60, ix[s]] - 1)
    say('   the real-size cells at 60 min, their mean against the smooth run: %s' % ', '.join('%s %.2f%% apart' % (s, 100 * o5[s]) for s in PICTURE))
    say('   smooth says half the Bid is cut at %.2f min; the real-size cells: %s' % (half('Bid'), ', '.join('%.2f' % x['bid'] for x in real)))
    mark('T5 molecule by molecule gives the smooth answer in a cell this size: the mean within 1% at 60 minutes', max(o5.values()) < 0.01)

    say('\nT6 How much does chance alone make identical cells differ')
    cvs = {sc: cv([x['bid'] for x in res[sc] if x['bid'] is not None]) for sc in res}
    xs = np.log([1.0, 10.0, 100.0]); yv = np.log([cvs[1], cvs[10], cvs[100]]); slope = float(np.polyfit(xs, yv, 1)[0])
    pred = cvs[100] * math.sqrt(100.0 / REAL)
    say('   spread of the half-Bid moment: %.1f%% at 1 molecule a unit, %.2f%% at 10, %.3f%% at 100: it falls as size to the power %.2f (the square-root law says -0.50)' % (
        100 * cvs[1], 100 * cvs[10], 100 * cvs[100], slope))
    say('   so a real cell should show %.3f%%; the %d real-size cells show %.3f%% (%.0f seconds on a moment of about %.0f minutes)' % (
        100 * pred, len(real), 100 * cvs['real'], 60 * cvs['real'] * half('Bid'), half('Bid')))
    mark('T6 chance alone is small here: under 1% in a real-size cell, and the spread follows the square-root law (power between -0.6 and -0.4)',
         cvs['real'] < 0.01 and -0.6 < slope < -0.4)

    # ---------------------------------------------------------------- T7 where the differences come from
    say('\nT7 Cells that start with different amounts (each of %s drawn with a %.0f%% spread around the model\'s middle values; %d cells; smooth; a day)' % (
        ', '.join(VARIED), 100 * SPREAD, NVAR))
    sig = math.sqrt(math.log(1 + SPREAD ** 2)); out7 = {}
    for nm, fn in (('HeLa with extra receptor', MODEL), ('ordinary HeLa', WILD)):
        Mx = cs.Steps(os.path.join(D, fn)); Fx = cs.Fast(Mx); jx = {s: k for k, s in enumerate(Fx.names)}
        Y = np.tile(Fx.start(), (NVAR, 1)); z = np.random.default_rng(seed + 7).standard_normal((NVAR, len(VARIED)))
        for c, s in enumerate(VARIED):
            Y[:, jx[s]] *= np.exp(sig * z[:, c])
        Y = Fx.rules(Y)
        tt, yy = cs.smooth(Fx, Y, DAY, 0.1, every=2, keep=[jx['Bid']])
        th = np.array([cs.half_time(tt, yy[:, c, 0], Y[c, jx['Bid']] / 2) or np.nan for c in range(NVAR)])
        t1 = cs.half_time(*(lambda a: (a[0], a[1][:, 0]))(cs.smooth(Fx, Fx.start(), DAY, 0.1, every=2, keep=[jx['Bid']])), Fx.start()[jx['Bid']] / 2)
        got = th[np.isfinite(th)]
        out7[nm] = dict(cv=cv(got), med=float(np.median(got)), lo=float(np.percentile(got, 10)), hi=float(np.percentile(got, 90)), never=int(NVAR - len(got)), mid=t1,
                        receptor=Mx.start['CD95'])
        say('   %-25s (receptor %3.0f units): the middle cell cuts half its Bid at %s min; across cells the middle is %.0f min, a tenth before %.0f and a tenth after %.0f; spread %.0f%%; never within a day: %d' % (
            nm, Mx.start['CD95'], '%.0f' % t1 if t1 else 'never', out7[nm]['med'], out7[nm]['lo'], out7[nm]['hi'], 100 * out7[nm]['cv'], out7[nm]['never']))
    a7, b7 = out7['HeLa with extra receptor'], out7['ordinary HeLa']
    say('   against chance alone (%.3f%%): differing amounts make %.0f times the spread' % (100 * cvs['real'], a7['cv'] / cvs['real']))
    mark('T7a what makes cells differ is what they start with, not chance: at least 10 times the chance-only spread', a7['cv'] >= 10 * cvs['real'])
    mark('T7b as the paper found, ordinary HeLa cells differ more from one another than the cells with extra receptor', b7['cv'] > a7['cv'])

    # ---------------------------------------------------------------- T8 dose
    say('\nT8 More or less of the signal (the paper\'s range of doses; the moment half the Bid is cut; smooth; a day)')
    dose = {}
    for nm, fn in (('HeLa with extra receptor', MODEL), ('ordinary HeLa', WILD)):
        Mx = cs.Steps(os.path.join(D, fn)); Fx = cs.Fast(Mx); jx = {s: k for k, s in enumerate(Fx.names)}
        Y = np.array([Fx.start({'CD95L': d * NG}) for d in DOSES])
        tt, yy = cs.smooth(Fx, Y, DAY, 0.1, every=2, keep=[jx['Bid']])
        dose[nm] = [cs.half_time(tt, yy[:, c, 0], Y[c, jx['Bid']] / 2) for c in range(len(DOSES))]
        say('   %-25s %s' % (nm + ':', '   '.join('%s ng/ml %s' % (d, ('%.0f min' % t) if t else 'never') for d, t in zip(DOSES, dose[nm]))))
    da, dw = dose['HeLa with extra receptor'], dose['ordinary HeLa']
    fin = [(t if t else 1e9) for t in dw]; best = int(np.argmin(fin))
    say('   ordinary HeLa is quickest at %s ng/ml and slower again above it (the paper measured this "inverse bell")' % DOSES[best])
    say('   a tenth of the usual dose (50 for 500 ng/ml) takes %.1f times as long with extra receptor' % (da[0] / da[3]))
    mark('T8 the dose curve has the published shape: ordinary HeLa is quickest at a middle dose, not the highest', 0 < best < len(DOSES) - 1)

    # ---------------------------------------------------------------- T9 the signal taken away
    say('\nT9 The signal washed away part-way (a question only a step-by-step model can be asked; nothing here to check it against)')
    for tw in (1.0, 2.0, 5.0, 10.0, 20.0, 40.0):
        t1, y1 = cs.smooth(F, y0, tw, 0.05)
        yb = y1[-1].copy(); yb[ix['CD95L']] = 0.0; yb = F.rules(yb)
        t2, y2 = cs.smooth(F, yb, DAY - tw, 0.1, every=2, keep=[ix['Bid']])
        th = cs.half_time(np.r_[t1, tw + t2[1:]], np.r_[y1[:, ix['Bid']], y2[1:, 0]], y0[ix['Bid']] / 2)
        say('   washed away after %4.0f min: %s' % (tw, ('half the Bid is still cut, at %.0f min' % th) if th else 'half the Bid is never cut (%.0f%% cut after a day)' % (100 * (1 - y2[-1, 0] / y0[ix['Bid']]))))
    mark('T9 reported', True)

    # ---------------------------------------------------------------- T10 cost
    say('\nT10 What it costs')
    ev = np.mean([x['events'] for x in real]); sec = np.mean([x['seconds'] for x in real])
    say('   smooth: %.2f s for one cell\'s 10 hours. Molecule by molecule at real size: %.0f million events, %.0f s a cell (%.1f millionths of a second an event)' % (
        t_smooth, ev / 1e6, sec, 1e6 * sec / ev))
    say('   this is 19 steps among 18 substances, about %.0f million molecules. A whole HeLa cell has billions of protein molecules and tens of thousands of kinds of step,' % (
        REAL * sum(M.start[s] for s in M.species if s not in M.fixed) / 1e6))
    say('   and these 15 rate constants exist because one laboratory watched single cells die for this one pathway. The ordinary computer did all of it.')
    mark('T10 reported', True)

    say('\nMarks: %d of %d hold' % (sum(ok for _, ok in marks), len(marks)))
    for name, ok in marks:
        say('   %-5s %s' % ('yes' if ok else 'NO', name))
    say('time in all %.0f s' % (time.time() - T0))


if __name__ == '__main__':
    main()
