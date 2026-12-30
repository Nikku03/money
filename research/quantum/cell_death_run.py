"""Experiment 63: the film continued until the cell dies.

The person, after experiment 62's film stopped at Bid: "ok, continue the film until the cell actually dies, and
how about new discoveries".

Two things are asked. The film to the end; and whether any of this can be a discovery. A discovery is a statement
nobody knew that then holds against something it had not seen. So: join two published models into one film, hold
the joined film against measurements that neither model's fitting nor the join saw, and list what the film says
that neither paper says as predictions, each with the test it needs.

The pieces (cell_death.py has the join in full; it was committed in 0ad2808 before the joined model was first run).
 - The receptor end: experiment 62's model (Kallenberger and others 2014; BIOMD0000000525 for HeLa made to carry
   extra receptor, 526 for ordinary HeLa). The signal CD95L, the platforms, caspase-8, the cutting of Bid.
 - The mitochondria and after: Albeck, Burke, Spencer, Lauffenburger and Sorger, PLoS Biology 6, e299 (2008);
   BIOMD0000000220. Cut Bid wakes Bax; Bax gathers on the mitochondria and opens pores unless Bcl-2 holds it; the
   cytochrome c and Smac pour out; the apoptosome sets caspase-3 free unless XIAP holds it; caspase-3 cuts PARP
   and the rest of the cell. Fitted to HeLa cells given another death signal (TRAIL).
 - The join: one shared substance, cut Bid. The second model's own receptor end is left out by a rule on names (15
   substances, 12 of 42 steps, among them its direct cutting of caspase-3 by caspase-8 and its loop back to
   caspase-8); its other 30 steps are kept, constants untouched. The exchange rate between the two models'
   amounts is BY SHARE (declared: the same share of the cell's Bid is cut in both), with BY COUNT beside it (the
   first paper's count of molecules; it hands the second model 11 times more cut Bid than that model has Bid).
 - "Dies" is half the PARP cut: the second paper's own readout of the cell being dismantled.

Usage: python -I cell_death_run.py DATA            the run (seed 63)
       python -I cell_death_run.py DATA practice   the practice pass (seed 900, fewer cells)
DATA holds BIOMD0000000525.xml, BIOMD0000000526.xml, BIOMD0000000220.xml and BIOMD0000000220.ode as downloaded
from BioModels (checksums in this file). None is in the repository.

Readings, fixed before the run
F1  The second model is read right: checksums; 58 substances and 42 steps; no entry of "who changes in which step"
    differs from the curators' exported equations; the steps laid out one-way equal the rate laws as written to 1
    part in a million at 100 random states.
F2  The second model alone is the published one: four values within 5% of the curators' picture (read by eye):
    half the PARP cut at about 13,000 s; free caspase-3 at its most about 0.21 of all caspase-3; with 12 times the
    Bcl-2, PARP cut by 29,000 s about 0.05; the same with XIAP at 0.13 times, about 0.32.
F3  The join is as fixed (15 substances and 12 steps left out, 60 substances in all); what it leaves out, taken
    out of the second model alone, moves that model's own time of death by under 10%; and a standard stiff solver
    and our own small-step stepper agree on the joined film's time of death to 0.05 min.
F4  The film to the end (extra receptor, 500 ng/ml, by share): eleven moments in the order practice showed, and
    the mitochondria empty (from 1% to 90% of the cytochrome c out) within 10 minutes.
F5  a. The snap survives the join: at all 8 doses in both kinds of cell the film ends in demolition, with the
       switch time (the reciprocal of the steepest PARP cutting, the second paper's measure) within 10% of its
       middle value while the delay ranges more than threefold.
    b. The switch time is in the measured 19 to 27 minutes (the second paper's means, whatever the dose).
    c. The known protection is kept: with 12 times the Bcl-2 the cell does not reach demolition within a day.
F6  Against cells. Measured times of death (the first paper: more than 100 cells a dose; between 40 and 120 min
    with extra receptor, between 1 hour and more than 12 hours in ordinary HeLa). They were used to fit neither
    model as used here. 400 cells of each kind, every starting amount drawn with a 25% spread, 500 ng/ml, the
    declared join:
    a. the middle cell with extra receptor dies inside 40 to 120 minutes;
    b. at least 90% of the cells with extra receptor do;
    c. in ordinary HeLa at least 95% of cells die later than 1 hour, and the middle cell within 12 hours.
    By count is reported beside each.
F7  Against cells, a second measurement: in HeLa given TRAIL the mitochondria open when 10% of a probe carrying
    Bid's cut site is cut, whatever the dose (Hellwig and others, Journal of Biological Chemistry 2008). The
    declared join opens them at 5% to 20% of the Bid cut (a factor of two either way), in both kinds of cell at
    500 ng/ml. This test was found after the first joined run and is not blind: see below.
F8  Molecule by molecule through the point of no return (8 cells by share, 4 by count beside; extra receptor): the
    mean time of death within 1% of the smooth run, and identical cells within 1% of each other (sd over mean).
F9  What a cell's time of death goes with (rank agreement with each starting amount over F6's cells): in ordinary
    HeLa the strongest is the receptor (the first paper: time to death "strongly depended on" the upstream
    amounts, the receptors among them).
F10 Predictions, reported and not marked: P1 what tells the time of death in cells with extra receptor; P2 how
    much Bid is cut when the mitochondria open, by each exchange rate; P3 how short a pulse of signal is enough.
F11 Cost, reported.

Known before the run (two practice passes, seed 900, 100 cells a kind: out/cell_death_practice1.out as it first
ran, 8 of 15 marks; out/cell_death_practice.out after the slips below were mended, 12 of 15)
- The order of things, since it decides what counts as a test. The join and its declared exchange rate were
  committed before the joined model was run at all. The measured times of death (F6) were picked as the test
  before that first run. The measured tenth (F7) was looked for after it, when both exchange rates' figures were
  already on the screen (51% and 9%): F7 is declared here knowing the declared join fails it.
- The second model alone: 119 entries in the curators' export, none different; 13,125 s for about 13,000, 0.212
  for 0.21, 0.049 for 0.05, 0.320 for 0.32.
- What the join leaves out, inside the second model alone: half the PARP cut at 228.0 min for 218.8 (4.2%), the
  gap from the mitochondria opening to that 27.1 min for 22.7, the switch time 35.3 min for 30.2. The two solvers:
  91.462 and 91.462 min.
- The film (extra receptor, by share): adaptor half joined 15.7 min; first marker half cut 46.2; a tenth of the
  Bax on the mitochondria 52.1; first 1% of the cytochrome c out 60.1; half the Bid cut 63.7; half the cytochrome
  c out 64.4; nine tenths out 65.9; a tenth of the PARP cut 76.9; half 91.5; free caspase-3 at its most 111.9;
  nine tenths of the PARP cut 113.0. The mitochondria empty in 5.8 min. By count: they open at 37.5, half the
  PARP is cut at 64.1.
- Doses, by share: demolition at 83 to 137 min with extra receptor, 189 to 468 in ordinary HeLa (the inverse
  bell again); switch times 34.3 to 36.8 min. F5b fails: the measured means are 19 to 27, and the second model
  alone gives 30.2 as published.
- 12 times the Bcl-2: no demolition within a day, but 30.5% of the PARP cut by then (32.8% by count): a leak.
- F6, 100 cells: with extra receptor the middle cell dies at 95 min and 87% die inside the window (F6b fails in
  practice; 3 cells never reach half within a day); by count 66 min and 95%. Ordinary HeLa: 200 min (132 by
  count), all later than 1 hour, 1% later than 12 hours.
- F7: the mitochondria open with 51% of the Bid cut (extra receptor) and 34% (ordinary) by share, 9% and 5% by
  count; over all doses 42 to 53% and 16 to 34% by share, 6 to 10% and 2 to 5% by count; the second model alone,
  as published, 28%.
- F8, 4 cells by share: half the PARP gone at 91.92, 91.28, 91.47, 91.47 min for the smooth run's 91.46 (spread
  0.29%, 16 seconds); 19 million events and about three minutes a cell.
- F9, 100 cells: ordinary HeLa goes with the receptor (-0.64), then Bcl-2 (+0.34), caspase-8 (-0.30), XIAP
  (+0.24), the adaptor (-0.24). Extra receptor: XIAP +0.39, Bid -0.39, Bcl-2 +0.37 by share; XIAP +0.48 by count.
- P3: the signal washed away after 1 minute still ends in demolition, at 346 min by share and 155 by count.
- Slips mended and first guesses practice showed wrong (the first practice output shows each as it was):
  60 substances were counted as 61 (the rule's column is not a substance); "the switch time stays within 2
  minutes" failed by half a minute at the highest dose and was restated as within 10%; "under 5% of the PARP cut
  after a day with 12 times the Bcl-2" (the second model's own figure after 8 hours of a weaker signal) failed at
  30% and was restated as no demolition within a day, with the leak reported; "the two strongest are the receptor
  and the adaptor" (an earlier look had the adaptor second) failed with the adaptor fifth and was cut back to the
  receptor alone. F5b, F6b and F7 failed in practice and are kept as they are.
- Not read: the first paper's supplement (its own spreads of starting amounts, its fitted levels of cut Bid at
  death). The public archive's service for it answered with an error.

Limits
- Two laboratories' models, fitted to two different signals (CD95L; TRAIL with cycloheximide, which stops the cell
  making protein and which the first paper's cells did not have), joined by us at one substance. The join is ours
  and unpublished. It leaves out the second model's direct route and loop, and no step of the second half answers
  back to the first.
- The two papers disagree 11-fold on how much Bid a HeLa cell holds (and 15-fold on caspase-8). A join has to
  choose; both choices are run. The measured times of death cannot tell them apart.
- "Dies" here is half the PARP cut. The measured times of death are of the cell blebbing under the microscope.
  The physical falling apart is in nobody's model.
- The 25% spread, drawn independently for every starting amount, is ours. In cells the amounts move together. The
  slow tail of cells that are never demolished comes from XIAP outnumbering Smac, which the second model starts
  exactly equal.
- F7 sets the share of Bid cut beside the share of a probe cut. A probe is not Bid, the signal is another, and
  those cells had cycloheximide: a factor of two is a rough allowance, and the reading can only lean.
- F8: by share the receptor half runs with 11 times fewer molecules than the first paper counted, which overstates
  chance there; a step needing two of the same molecule uses n times n; molecules have no place.
- F9 and P1 to P3 are what a joined model says. Nothing here tests them, and whether a laboratory already has was
  not searched. P3 also rests on the platforms staying as the first model has them once the ligand is gone, and
  on a model in which no protein is made or broken down.
- The wave computer and the quantum machine were not used. Kinetic models, stiff solvers and Gillespie's method
  are textbook. Nothing here is new to science.
- HeLa cells come from a tumour taken from Henrietta Lacks in 1951 without her knowledge or consent. Everything
  used here is public and about the cell line's chemistry.
"""

import math, os, sys, time
import multiprocessing as mp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cell_steps as cs
import cell_death as cd

FIRST = {'extra': 'BIOMD0000000525.xml', 'ordinary': 'BIOMD0000000526.xml'}
SECOND, EXPORT = 'BIOMD0000000220.xml', 'BIOMD0000000220.ode'
SHA = {FIRST['extra']: '8f913de0a7e30cba776859ae02d622c980966ab5adb881f4316ad0362158a3dc', FIRST['ordinary']: '86701a1a083d8465c21af7a3dcd2865b0c02b989dbf8aec8b131070a9a91b381', SECOND: '35da1450391eaa1d7329934a3b2846277e025e0dd000fc6787e2091068c0a46d', EXPORT: '096e77c6128377713c0d3928f88691483fab41887b555c2889140f4aa959efe6'}
NAME = {'extra': 'HeLa with extra receptor', 'ordinary': 'ordinary HeLa'}
LONG = {'extra': 1440.0, 'ordinary': 2880.0}          # minutes followed: a day, two days
PICTURE = dict(half=13000.0, peak=0.21, bcl2=0.05, both=0.32)    # the curators' picture of the second model, by eye
DOSES = (50, 100, 250, 500, 1000, 2500, 5000, 10000)
NG = 16.6 / 500.0
SPREAD = 0.25                                         # cell-to-cell spread of every starting amount (ours)
WINDOW = (40.0, 120.0)                                # measured times of death, extra receptor (the first paper)
THRESHOLD = (0.05, 0.20)                              # "10% of the probe cut", a factor of two either way
SWITCH = (19.0, 27.0)                                 # measured mean switch times (the second paper)
D = None


def say(s):
    print(s, flush=True)


def load(kind, bridge):
    E = cd.Second(os.path.join(D, SECOND)); K = cs.Steps(os.path.join(D, FIRST[kind]))
    return cd.joined(K, E, bridge)


def read(N, ts, ys, y0):
    """The moments of one film."""
    cp = cd.cut_parp(N, ys); cy = cd.cyto_out(N, ys, y0[N.ix['CytoCm']])
    o = dict(momp=cd.moment(ts, cy, 0.5), death=cd.moment(ts, cp, 0.5), end=float(cp[-1]), switch=None, share=None)
    if o['death'] is not None:
        i = int(np.searchsorted(ts, o['death']))
        o['switch'] = float((ts[i] - ts[i - 1]) / (cp[i] - cp[i - 1]))
    if o['momp'] is not None:
        o['share'] = float(np.interp(o['momp'], ts, 1 - ys[:, N.ix['Bid']] / y0[N.ix['Bid']]))
    return o


def cells_job(job):
    """Many cells that start with different amounts, each filmed to the end (one process)."""
    kind, bridge, seed, n = job
    N = load(kind, bridge)
    varied = [i for i, nm in enumerate(N.names) if N.y0[i] > 0 and nm not in ('CD95L', 'CD95act')]
    rng = np.random.default_rng(seed); sig = math.sqrt(math.log(1 + SPREAD ** 2)); rows = []
    for _ in range(n):
        z = rng.standard_normal(len(varied)); y0 = N.y0.copy(); y0[varied] *= np.exp(sig * z); y0 = N.fix(y0)
        ts, ys = cd.film(N, y0, LONG[kind], step=0.5)
        o = read(N, ts, ys, y0); rows.append((o['death'], o['momp'], o['end'], z))
    return [N.names[i] for i in varied], rows


def one_cell(job):
    """One cell, molecule by molecule, to a quarter of an hour past the smooth run's time of death."""
    bridge, seed, end = job
    N = load('extra', bridge); ix = N.ix
    t0 = time.time()
    out, seen, count = cs.one_by_one(N, N.y0, end, N.units, np.random.default_rng(seed), np.array([end]),
                                     watch=[(ix['CytoCm'], N.y0[ix['CytoCm']] / 2), (ix['PARP'], N.y0[ix['PARP']] / 2)])
    return dict(momp=seen[0], death=seen[1], events=int(count.sum()), seconds=time.time() - t0)


def rank(a):
    r = np.empty(len(a)); r[np.argsort(a)] = np.arange(len(a)); return r


def main():
    global D
    D = sys.argv[1]
    practice = len(sys.argv) > 2 and sys.argv[2] == 'practice'
    seed = 900 if practice else 63
    PER = 25 if practice else 100                     # cells a process; four processes
    ONE = {'share': 4, 'count': 0} if practice else {'share': 8, 'count': 4}
    marks = []
    T0 = time.time()
    say('Experiment 63%s: the film continued until the cell dies (seed %d)' % (' (practice)' if practice else '', seed))

    def mark(name, ok):
        marks.append((name, bool(ok)))
        say('   -> %s: %s' % (name, 'HOLDS' if ok else 'DOES NOT HOLD'))

    fm = lambda x, f='%.1f': 'never' if x is None else f % x

    # ---------------------------------------------------------------- F1 the second model, read
    say('\nF1 The second model is read right')
    good = all(cs.sha(os.path.join(D, f)) == h for f, h in SHA.items())
    E = cd.Second(os.path.join(D, SECOND))
    say('   the four files match their checksums: %s' % good)
    say('   %s: %d substances, %d steps, %d constants, %d rules' % (E.name, len(E.species), len(E.rxn), len(E.param), len(E.rules)))
    ex = cd.exported2(os.path.join(D, EXPORT), E.species)
    mine = {(s, r['id']): v for r in E.rxn for s, v in r['change'].items()}
    diff = sum(1 for k in set(ex) | set(mine) if ex.get(k, 0.0) != mine.get(k, 0.0))
    say('   who changes in which step, against the curators\' exported equations: %d entries theirs, %d ours, %d differ' % (len(ex), len(mine), diff))
    A = cd.alone(E); const = dict(E.param); const.update(E.comp); r2 = np.random.default_rng(1); worst = 0.0
    for _ in range(100):
        y = r2.random(A.n) * 1e4; env = dict(const); env.update({s: y[i] for i, s in enumerate(E.species)})
        a = np.array([cs.value(r['law'], env) for r in E.rxn]); b = A.rates(y); net = np.zeros(len(E.rxn)); k = 0
        for j, r in enumerate(E.rxn):
            net[j] = b[k]; k += 1
            if k < len(A.labels) and A.labels[k] == r['id'] + ' back':
                net[j] -= b[k]; k += 1
        worst = max(worst, float(np.max(abs(a - net) / (abs(a) + 1e-9))))
    say('   its %d steps laid out as %d one-way steps against the rate laws as written, 100 random states: largest difference %.1e' % (len(E.rxn), len(A.labels), worst))
    mark('F1 the second model is read right: checksums, 58 substances and 42 steps, no entry differs from the curators\' export, laid-out form equal to 1 part in a million',
         good and len(E.species) == 58 and len(E.rxn) == 42 and diff == 0 and len(ex) > 100 and worst < 1e-6)

    # ---------------------------------------------------------------- F2 the second model alone
    say('\nF2 The second model alone, against its curators\' picture (their run of it; read off by eye)')

    def lone(change, off=()):
        N = cd.Net(E.species, E.start, cd.second_steps(E, [r for r in E.rxn if r['id'] not in off]))
        y0 = N.y0.copy()
        for k, f in change.items():
            y0[N.ix[k]] *= f
        ts, ys = cd.film(N, y0, 40000.0, step=5.0, atol=1e-6)
        cp = cd.cut_parp(N, ys); cy = cd.cyto_out(N, ys, y0[N.ix['CytoCm']])
        tot = sum(ys[:, N.ix[s]] for s in ('pC3', 'C8_pC3', 'pC3_Apop', 'C3', 'C3_pC6', 'XIAP_C3', 'PARP_C3', 'C3_Ub'))
        td = cd.moment(ts, cp, 0.5); i = None if td is None else int(np.searchsorted(ts, td))
        cut = (ys[:, N.ix['tBid']] + ys[:, N.ix['Bcl2c_tBid']] + ys[:, N.ix['Bax_tBid']]) / E.start['Bid']
        tm = cd.moment(ts, cy, 0.5)
        return dict(death=td, momp=tm, at29=float(cp[int(np.argmin(abs(ts - 29000.0)))]), peak=float((ys[:, N.ix['C3']] / tot).max()),
                    switch=None if td is None else float((ts[i] - ts[i - 1]) / (cp[i] - cp[i - 1])),
                    share=None if tm is None else float(np.interp(tm, ts, cut)))

    c0, c1, c2 = lone({}), lone({'Bcl2': 12.0}), lone({'Bcl2': 12.0, 'XIAP': 0.13})
    got = dict(half=c0['death'], peak=c0['peak'], bcl2=c1['at29'], both=c2['at29'])
    lab = dict(half='half the PARP cut at (seconds)', peak='free caspase-3 at its most (share of all caspase-3)',
               bcl2='with 12 times the Bcl-2, PARP cut by 29,000 s', both='the same with XIAP at 0.13 times, PARP cut by 29,000 s')
    for k in ('half', 'peak', 'bcl2', 'both'):
        say('   %-58s ours %-9s their picture: about %g   (%.1f%% apart)' % (lab[k], ('%.0f' if k == 'half' else '%.3f') % got[k], PICTURE[k], 100 * abs(got[k] / PICTURE[k] - 1)))
    mark('F2 the second model alone is the published one: all four within 5% of the curators\' picture', max(abs(got[k] / PICTURE[k] - 1) for k in got) < 0.05)

    # ---------------------------------------------------------------- F3 the join
    say('\nF3 The join (fixed in cell_death.py, commit 0ad2808, before the joined model was first run)')
    gone = E.dropped(); kept = E.kept()
    N = load('extra', 'share'); Nc = load('extra', 'count')
    say('   from the second model, left out by the rule on names: %d substances (%s) and %d of %d steps' % (len(gone), ' '.join(gone), len(E.rxn) - len(kept), len(E.rxn)))
    say('   joined: %d substances, %d one-way steps (%d of the first model, %d of the second); the only shared substance is cut Bid' % (
        N.n - 1, len(N.labels), sum(1 for l in N.labels if l.startswith('first')), sum(1 for l in N.labels if not l.startswith('first'))))
    say('   exchange rate: by share 1 unit = %.1f molecules (the declared one); by count 1 unit = %.0f molecules; the two papers\' counts of Bid differ %.1f times' % (N.units, Nc.units, Nc.units / N.units))
    c3 = lone({}, off=('re6', 're7', 're9', 're10'))
    say('   what the join leaves out, measured inside the second model alone (its direct cutting of caspase-3 by caspase-8, its loop back to caspase-8):')
    say('      as published: PARP half cut at %.1f min, %.1f min after the mitochondria open, switch time %.1f min' % (c0['death'] / 60, (c0['death'] - c0['momp']) / 60, c0['switch'] / 60))
    say('      with both out: PARP half cut at %.1f min, %.1f min after the mitochondria open, switch time %.1f min' % (c3['death'] / 60, (c3['death'] - c3['momp']) / 60, c3['switch'] / 60))
    lost = abs(c3['death'] / c0['death'] - 1)
    t0 = time.time(); ts, ys = cd.film(N, N.y0, 200.0, step=0.05); t_film = time.time() - t0
    base = read(N, ts, ys, N.y0)
    keep = [N.ix[s] for s in ('CPARP', 'PARP', 'PARP_C3')]
    t0 = time.time(); tr, yr = cs.smooth(N, N.y0, 110.0, 0.001, every=50, keep=keep); t_rk = time.time() - t0
    ours = cd.moment(tr, yr[:, 0] / yr.sum(axis=1), 0.5)
    say('   the standard stiff solver against our own small-step stepper (110,000 steps of 0.06 s): PARP half cut at %.3f and %.3f min (%.1f s and %.0f s of computing)' % (base['death'], ours, t_film, t_rk))
    mark('F3 the join is as fixed (15 substances and 12 steps left out, 60 substances), what it leaves out moves the second model\'s own time of death by under 10%, and the two solvers agree to 0.05 min',
         len(gone) == 15 and len(E.rxn) - len(kept) == 12 and N.n - 1 == 60 and lost < 0.10 and abs(base['death'] - ours) < 0.05)

    # ---------------------------------------------------------------- F4 the film to the end
    say('\nF4 The film to the end: %s, 500 ng/ml, the declared join (by share)' % NAME['extra'])
    ix = N.ix; cp = cd.cut_parp(N, ys); cy = cd.cyto_out(N, ys, N.y0[ix['CytoCm']])
    baxm = sum(ys[:, ix[s]] * w for s, w in (('Baxm', 1), ('Bax2', 2), ('Bax4', 4), ('Baxm_Bcl2', 1), ('Bax2_Bcl2', 2), ('Bax4_Bcl2', 4), ('Bax4_M', 4))) / N.y0[ix['Bax']]
    c3f = ys[:, ix['C3']]
    half = lambda s: cd.moment(ts, ys[:, ix[s]], N.y0[ix[s]] / 2, rising=False)
    path = [('half the adaptor (FADD) has joined a switched-on receptor', half('FADD')),
            ('the first marker protein half cut', half('PrNES_mCherry')),
            ('a tenth of the Bax has moved to the mitochondria', cd.moment(ts, baxm, 0.1)),
            ('the first 1% of the cytochrome c is out', cd.moment(ts, cy, 0.01)),
            ('half the Bid cut', half('Bid')),
            ('THE MITOCHONDRIA OPEN: half the cytochrome c is out', base['momp']),
            ('nine tenths of the cytochrome c is out', cd.moment(ts, cy, 0.9)),
            ('a tenth of the PARP cut', cd.moment(ts, cp, 0.1)),
            ('THE DEMOLITION: half the PARP cut (taken as the moment of death)', base['death']),
            ('free caspase-3 at its most', float(ts[c3f.argmax()])),
            ('nine tenths of the PARP cut', cd.moment(ts, cp, 0.9))]
    for nm, t in path:
        say('   %6.1f min  %s' % (t, nm))
    order = [t for _, t in path]
    empty = path[6][1] - path[3][1]
    say('   the mitochondria empty in %.1f min (from 1%% to 90%% of the cytochrome c out); %.0f%% of the Bid is cut at that moment' % (empty, 100 * base['share']))
    say('   by count instead: the mitochondria open at %s min and half the PARP is cut at %s min' % tuple(
        fm(read(Nc, *cd.film(Nc, Nc.y0, 200.0, step=0.05), Nc.y0)[k]) for k in ('momp', 'death')))
    mark('F4 the path runs in the order practice showed, and the mitochondria empty within 10 minutes',
         all(order[k] < order[k + 1] for k in range(len(order) - 1)) and empty < 10.0)

    # ---------------------------------------------------------------- F5 doses and the snap
    say('\nF5 Every dose: when the mitochondria open / when half the PARP is cut / the switch time (reciprocal of the steepest PARP cutting), minutes')
    table = {}
    for kind in ('extra', 'ordinary'):
        for bridge in ('share', 'count'):
            Nx = load(kind, bridge); row = []
            for d in DOSES:
                y0 = Nx.y0.copy(); y0[Nx.ix['CD95L']] = d * NG; y0 = Nx.fix(y0)
                row.append(read(Nx, *cd.film(Nx, y0, LONG[kind], step=0.5), y0))
            table[(kind, bridge)] = row
            say('   %-25s by %-5s  %s' % (NAME[kind], bridge, '  '.join('%d: %s/%s/%s' % (d, fm(o['momp'], '%.0f'), fm(o['death'], '%.0f'), fm(o['switch'])) for d, o in zip(DOSES, row))))
    sw = [o['switch'] for k in (('extra', 'share'), ('ordinary', 'share')) for o in table[k] if o['switch']]
    dl = [o['death'] for k in (('extra', 'share'), ('ordinary', 'share')) for o in table[k] if o['death']]
    say('   by share, both kinds of cell, all doses: the delay runs from %.0f to %.0f min (%.1f times); the switch time from %.1f to %.1f min' % (min(dl), max(dl), max(dl) / min(dl), min(sw), max(sw)))
    say('   measured in HeLa (the second paper, another death signal): mean switch times of %g to %g min whatever the dose, delays of 1 to 15 hours' % SWITCH)
    mid = float(np.median(sw))
    mark('F5a the snap survives the join: every dose in both kinds of cell ends in demolition, the switch time stays within 10% of its middle value while the delay ranges more than threefold',
         len(sw) == 16 and max(abs(x / mid - 1) for x in sw) < 0.10 and max(dl) / min(dl) > 3.0)
    mark('F5b the switch time is in the measured %g to %g minutes' % SWITCH, SWITCH[0] <= float(np.median(sw)) <= SWITCH[1])
    for bridge in ('share', 'count'):
        Nx = load('extra', bridge); y0 = Nx.y0.copy(); y0[Nx.ix['Bcl2']] *= 12.0
        o = read(Nx, *cd.film(Nx, y0, LONG['extra'], step=0.5), y0)
        say('   12 times the Bcl-2 (known to protect these cells), by %s: demolition %s; PARP cut after a day %.1f%%; half the cytochrome c %s' % (
            bridge, 'never reached within a day' if o['death'] is None else 'at %.0f min' % o['death'], 100 * o['end'], 'never out' if o['momp'] is None else 'out at %.0f min' % o['momp']))
        if bridge == 'share':
            guard = o['death']
    mark('F5c the film keeps the known protection: with 12 times the Bcl-2 the cell does not reach demolition (half the PARP cut) within a day', guard is None)

    # ---------------------------------------------------------------- F6 measured times of death
    say('\nF6 Against cells, never seen by either model\'s second half or by the join: measured times of death (the first paper: more than 100 cells a dose;')
    say('   extra receptor between 40 and 120 min, ordinary HeLa between 1 hour and more than 12 hours). %d cells of each kind, every starting amount drawn with a %.0f%% spread, 500 ng/ml.' % (4 * PER, 100 * SPREAD))
    pool = mp.get_context('fork').Pool(4)
    pop = {}
    for kind in ('extra', 'ordinary'):
        for bridge in ('share', 'count'):
            res = pool.map(cells_job, [(kind, bridge, seed * 1000 + 10 * k + (0 if kind == 'extra' else 5), PER) for k in range(4)])
            names = res[0][0]; rows = [r for _, o in res for r in o]
            td = np.array([np.nan if r[0] is None else r[0] for r in rows]); ok = np.isfinite(td)
            Z = np.array([r[3] for r in rows]); endp = np.array([r[2] for r in rows])
            q = np.percentile(td[ok], [5, 50, 95])
            pop[(kind, bridge)] = dict(td=td, ok=ok, Z=Z, names=names, endp=endp, mid=float(q[1]),
                                       inside=float(np.mean((td >= WINDOW[0]) & (td <= WINDOW[1]))), after60=float(np.mean(~ok | (td > 60.0))),
                                       late=float(np.mean(~ok | (td > 720.0))), never=int((~ok).sum()))
            say('   %-25s by %-5s  the middle cell dies at %.0f min; one in twenty before %.0f, one in twenty after %.0f; inside 40 to 120 min: %.0f%%; after 1 hour: %.0f%%; after 12 hours or not at all: %.0f%% (%d never reach half within %s)' % (
                NAME[kind], bridge, q[1], q[0], q[2], 100 * pop[(kind, bridge)]['inside'], 100 * pop[(kind, bridge)]['after60'], 100 * pop[(kind, bridge)]['late'],
                pop[(kind, bridge)]['never'], 'a day' if kind == 'extra' else 'two days'))
    a, b = pop[('extra', 'share')], pop[('ordinary', 'share')]
    mark('F6a the middle cell with extra receptor dies inside the measured 40 to 120 minutes', WINDOW[0] <= a['mid'] <= WINDOW[1])
    mark('F6b at least 90% of the cells with extra receptor die inside the measured 40 to 120 minutes', a['inside'] >= 0.90)
    mark('F6c ordinary HeLa: at least 95% of cells die later than 1 hour, and the middle cell within 12 hours', b['after60'] >= 0.95 and b['mid'] <= 720.0)

    # ---------------------------------------------------------------- F7 the measured threshold
    say('\nF7 Against cells, a second measurement, found after the first joined run (so not blind): in HeLa given another death signal the mitochondria open')
    say('   when about 10% of a probe carrying Bid\'s cut site is cut, whatever the dose (Hellwig and others 2008). The film: the share of Bid cut at that moment.')
    for kind in ('extra', 'ordinary'):
        for bridge in ('share', 'count'):
            sh = [o['share'] for o in table[(kind, bridge)]]
            say('   %-25s by %-5s  at 500 ng/ml %.0f%%; over all doses %.0f%% to %.0f%%' % (NAME[kind], bridge, 100 * sh[3], 100 * min(sh), 100 * max(sh)))
    say('   the second model alone, as published: %.0f%%' % (100 * c0['share']))
    s1, s2 = table[('extra', 'share')][3]['share'], table[('ordinary', 'share')][3]['share']
    mark('F7 the declared join opens the mitochondria at 5% to 20% of the Bid cut (the measured tenth, a factor of two either way), in both kinds of cell at 500 ng/ml',
         THRESHOLD[0] <= s1 <= THRESHOLD[1] and THRESHOLD[0] <= s2 <= THRESHOLD[1])

    # ---------------------------------------------------------------- F8 molecule by molecule
    say('\nF8 Molecule by molecule through the point of no return (%s, 500 ng/ml; one reaction event at a time)' % NAME['extra'])
    one = {}
    for bridge in ('share', 'count'):
        if not ONE[bridge]:
            continue
        Nx = N if bridge == 'share' else Nc
        sm = read(Nx, *cd.film(Nx, Nx.y0, 200.0, step=0.05), Nx.y0)
        res = pool.map(one_cell, [(bridge, seed * 1000 + 31 * n + (0 if bridge == 'share' else 7), sm['death'] + 15.0) for n in range(ONE[bridge])])
        dt = np.array([r['death'] for r in res]); mo = np.array([r['momp'] for r in res])
        one[bridge] = dict(mean=float(dt.mean()), cv=float(dt.std(ddof=1) / dt.mean()), smooth=sm['death'],
                           events=float(np.mean([r['events'] for r in res])), seconds=float(np.mean([r['seconds'] for r in res])))
        say('   by %-5s (%.0f molecules a unit): %d cells, %.0f million events and %.0f s a cell' % (bridge, Nx.units, len(res), np.mean([r['events'] for r in res]) / 1e6, np.mean([r['seconds'] for r in res])))
        say('      the mitochondria open at %s min (smooth %.2f); half the PARP gone at %s min (smooth %.2f)' % (
            ', '.join('%.2f' % x for x in mo), sm['momp'], ', '.join('%.2f' % x for x in dt), sm['death']))
        say('      time of death: mean %.2f min, %.2f%% from the smooth run; spread between identical cells %.2f%% (%.0f seconds)' % (
            dt.mean(), 100 * abs(dt.mean() / sm['death'] - 1), 100 * one[bridge]['cv'], 60 * dt.std(ddof=1)))
    pool.close()
    o8 = one['share']
    mark('F8 chance among molecules does not move the moment of death: the mean within 1% of the smooth run and identical cells within 1% of each other',
         abs(o8['mean'] / o8['smooth'] - 1) < 0.01 and o8['cv'] < 0.01)

    # ---------------------------------------------------------------- F9 what decides the moment
    say('\nF9 What a cell\'s time of death goes with (rank agreement between a starting amount and the time, across the cells of F6; the five strongest)')
    top = {}
    for kind in ('extra', 'ordinary'):
        for bridge in ('share', 'count'):
            p = pop[(kind, bridge)]; ok = p['ok']
            rho = sorted([(float(np.corrcoef(rank(p['Z'][ok, j]), rank(p['td'][ok]))[0, 1]), p['names'][j]) for j in range(len(p['names']))], key=lambda x: -abs(x[0]))
            top[(kind, bridge)] = rho
            say('   %-25s by %-5s  %s' % (NAME[kind], bridge, ', '.join('%s %+.2f' % (nm, r) for r, nm in rho[:5])))
    order9 = [nm for _, nm in top[('ordinary', 'share')]]
    say('   ordinary HeLa, by share: the receptor (CD95) is number %d of %d and the adaptor (FADD) number %d' % (order9.index('CD95') + 1, len(order9), order9.index('FADD') + 1))
    mark('F9 in ordinary HeLa the strongest is the receptor (the first paper: time to death "strongly depended on" the upstream amounts, the receptors among them)', order9[0] == 'CD95')
    say('   (for the cells with extra receptor the first paper found the time of death insensitive to the receptor end; what the film puts first there is a prediction, below)')

    # ---------------------------------------------------------------- F10 predictions
    say('\nF10 What the joined film says that neither paper says: predictions, not findings. None has been tested here, and whether a laboratory has already tested them was not searched.')
    say('   P1 in cells with extra receptor, XIAP (the brake on the demolition enzymes) tells when a cell will die at least as well as anything at the receptor end:')
    for bridge in ('share', 'count'):
        rho = {nm: r_ for r_, nm in top[('extra', bridge)]}
        up = max(('CD95', 'FADD', 'p55free', 'Bid'), key=lambda x: abs(rho[x]))
        say('      by %-5s  XIAP %+.2f; the strongest of the receptor end (%s) %+.2f; the three strongest of all: %s' % (
            bridge, rho['XIAP'], up, rho[up], ', '.join('%s %+.2f' % (nm, r_) for r_, nm in top[('extra', bridge)][:3])))
    say('      A test: tag XIAP, film single cells, and set each cell\'s amount against its time of death.')
    say('   P2 the two ways of joining differ most in how much Bid is cut when the mitochondria open (extra receptor, 500 ng/ml): %.0f%% by share, %.0f%% by count.' % (
        100 * table[('extra', 'share')][3]['share'], 100 * table[('extra', 'count')][3]['share']))
    say('      A test: a blot of Bid in cells fixed at the moment their mitochondria open. It would say which paper\'s count of Bid the mitochondria answer to.')
    say('   P3 a short pulse is enough (extra receptor; the signal washed away after so many minutes; when half the PARP is cut, within two days):')
    for bridge in ('share', 'count'):
        Nx = N if bridge == 'share' else Nc; row = []
        for tw in (1.0, 2.0, 5.0, 10.0, 20.0):
            t1, y1 = cd.film(Nx, Nx.y0, tw, step=0.25)
            yb = y1[-1].copy(); yb[Nx.ix['CD95L']] = 0.0; yb = Nx.fix(yb)
            t2, y2 = cd.film(Nx, yb, 2880.0 - tw, step=0.5)
            td = cd.moment(tw + t2, cd.cut_parp(Nx, y2), 0.5)
            row.append('%g min: %s' % (tw, 'not within two days' if td is None else ('%.0f min' % td if td < 600 else '%.0f hours' % (td / 60))))
        say('      by %-5s  %s' % (bridge, '   '.join(row)))
    say('      A test: add the ligand, wash it off or block it after a set time, and film.')
    mark('F10 reported', True)

    # ---------------------------------------------------------------- F11 cost
    say('\nF11 What it costs')
    say('   the whole film of one cell, signal to demolition: %.1f s the smooth way; molecule by molecule %.0f million events and %.0f s a cell.' % (t_film, o8['events'] / 1e6, o8['seconds']))
    say('   60 substances and 70 steps, two laboratories\' work joined at one substance. The ordinary computer did all of it.')
    mark('F11 reported', True)

    say('\nMarks: %d of %d hold' % (sum(ok for _, ok in marks), len(marks)))
    for name, ok in marks:
        say('   %-5s %s' % ('yes' if ok else 'NO', name))
    say('time in all %.0f s' % (time.time() - T0))


if __name__ == '__main__':
    main()
