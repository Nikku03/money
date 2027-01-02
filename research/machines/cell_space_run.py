"""Experiment 59: the smallest living cell in three dimensions, on the three machines, in ten minutes of
computing. The person: "ok, run the 3d part same using 3 things we have and run it for 10 minutes and see
where we get to. like runtime should be 10 minutes".

Experiment 58 lived the cell stirred, with no places. Its authors also published a three-dimensional model
(Thornburg and others, Cell 185:345, 2022, doi 10.1016/j.cell.2021.12.025; files at Zenodo, doi
10.5281/zenodo.5780120): the cell on a grid of 8 nm boxes, every molecule hopping every 30 millionths of a
second. Their paper: 8 hours on a Tesla V100 graphics card (10 on a Titan V) for the first 20 minutes of the
cell's life, which is as far as the published 3D model goes (it copies no DNA and keeps its shape).
cell_space.py writes that model again in our own code (its header lists what is read from the authors' files,
the rules, and the differences that are ours: above all, no polysomes). This experiment gives each of four
arrangements 600 seconds of computing, on one processor core each, side by side, and looks where each stands.

ALL-HOP  the ordinary computer alone, the authors' way: every drifting molecule (about 68,000 proteins, 187
         polymerases, the messages) hops every 30 millionths of a second.
FINE     the ordinary computer alone, proteins not followed (taken as evenly spread); polymerases and
         messages hop at the authors' step.
TRIO a   the three machines. The ordinary computer hops polymerases and messages at four times the step,
         throws the chance events and runs the chemistry. The virtual wave computer carries the proteins as
         one field: one pass a second for all of them, five short passes for every new membrane protein's
         cloud. The quantum machine repeats some of the wave computer's passes with its own gates on 18 units:
         the six start-up passes, and one cloud pass in every five minutes of cell life.
TRIO b   the same, another seed and the archive's second arrangement of the chromosome.
ALL-HOP, FINE and TRIO a start from the same cell (one seed: the same messages, polymerases, degradosomes and
SecY in the same boxes). The 600 seconds count everything a cell's process does, set-up included.

All three machines are programs on this container's processor. The wave computer here is the processor doing
Fourier transforms and the quantum machine is the processor keeping a list: neither adds speed (experiments
52 and 56), so the question is not whether they are fast but how far each arrangement gets and whether what
each machine hands on is right. Nothing ran on light or on a real quantum computer.

Usage: python -I cell_space_run.py DATA            the run: 600 seconds each, seeds 59001 and 59002
       python -I cell_space_run.py DATA practice   practice: seeds 900001 and 900002, CELL_BUDGET seconds each
DATA is the authors' archive unpacked (not kept in git), holding CME_ODE/ and RDME_gCME_ODE/. Their programs
are read as text only and never run. The 3 SyntaxWarnings on the error stream come from reading that text.

Readings, fixed before the run (a mark is HOLDS or DOES NOT HOLD; the others are reported):
S1   (reported) How much of the cell's life each arrangement has lived when its 600 seconds are over, and the
     second at which TRIO a passes the paper's 20 minutes. Beside it, from the paper's own figure: the
     authors' program on their V100, 25 cell-seconds in 600 seconds.
S2a  The wave computer against literal hopping. The proteins start with a fifth in the shell and spread to
     an even 15.6%. The share in the shell after 0.03, 1, 3, 10, 30 and 100 thousandths of a second, as the
     wave computer's field gives it (six passes), is within 0.006 of the share counted on ALL-HOP's 68,000
     hopped proteins at all six times (the count's sampling error is 0.0014).
S2b  The same for a new membrane protein's cloud: from 20 ribosomes, the share caught by a SecY within 50
     thousandths of a second, read off the wave computer's cloud, is within 0.015 of the share counted on
     20,000 hopped walkers, in both TRIO cells.
S3   The quantum machine's passes give the wave computer's answers: the largest difference, relative to the
     field's largest number, is under 1e-9, in both TRIO cells. Reported: seconds a pass on each.
S4   The four-times-longer step does not change the cell: over the seconds FINE finished, the bindings that
     happened as a share of what an evenly stirred cell would expect (the same free molecules, no places)
     differ between FINE and TRIO a by less than 0.05 for a message on a ribosome, 0.10 for a message on a
     degradosome and 0.10 for a polymerase on a gene (about two and a half sampling errors each at the
     counts practice gave). Reported: the mean numbers of messages and of working ribosomes and polymerases.
S5   (reported) Does it matter where things are? The same shares for the TRIO cells over the paper's span.
S6   Against the paper's 3D averages, over the paper's span (the first 20 minutes of cell life, the start
     included, as its cells also start with nothing bound), the mean of the two TRIO cells within a fifth of
     the paper's figure. Four marks: polymerases reading a gene (the paper: 63 of 187); ribosomes making a
     protein (220 of 503); a message's half-life (1.97 minutes; ours is 0.693 x the messages' summed
     lifetime over the number taken apart); proteins made from one message ("about four"; ours is proteins
     made over messages taken apart). A TRIO cell that does not reach 20 minutes fails all four.
S7   (reported) TRIO's computing time by machine, and how much more time the ordinary computer alone would
     have had for the cell without the other two.
S8   The cells stay alive: every cell that passed two minutes still burns sugar at more than 0.05 mM a
     second at every minute mark (experiment 58's rule for a dead cell).
S9   (reported) The start, where all three overlap: the cells after ALL-HOP's last full second; and a new
     membrane protein's mean wait for a SecY in each arrangement.
S10  (reported, and outside the published model) Where the TRIO cells stand when the time is up.

Known before the run.
- The practice pass (out/cell_space_practice.out; seeds 900001 and 900002; 600 seconds each): ALL-HOP 15.7
  cell-seconds, FINE 14 minutes 37 seconds, TRIO 43 minutes 19 and 43 minutes 6 seconds; TRIO a passed the
  paper's 20 minutes after 273 seconds. S2a: largest difference 0.0026. S2b: the cloud ran 0.009 and 0.011
  above the hopped count (and 0.005 to 0.011 on three cells tried before; it leaves out that walkers near a
  SecY are used up). S3: 6.8e-15; a quantum pass took 1.04 seconds, a wave pass 0.005. S4: differences
  0.033, 0.008, 0.015. S5: ribosome 0.97 and 0.99, degradosome 0.92 and 0.94, gene 1.01 and 1.00 (a
  message near a ribosome or a degradosome is used up before the next arrives: a few percent fewer bindings
  than stirring would give). S6: polymerases 65.7 (holds); ribosomes 180.7 (inside the bar by five); half-
  life 1.48 minutes (DOES NOT HOLD: the bar is 1.58 to 2.36); proteins from a message 4.13 (holds). S7: the
  wave computer took 63 and 66 seconds and the quantum machine 16 of each TRIO cell's 600. S8 held; ATP ran
  from 1.9 mM up to 8 and 12 mM by minute 43. So 8 of 9 marks held in practice, and the bars were not moved:
  the half-life mark is expected to fail in the run too, and the ribosome mark may. The likely reason is
  ours: without polysomes a message spends more of its life free, where a degradosome can take it.
- A shorter practice pass (200 seconds each, not kept) and single cells tried by hand came before; they
  gave the speeds (ALL-HOP about 38 seconds of computing for one cell-second, FINE 0.68, TRIO 0.23).
- Slips found in practice and mended before this was fixed: (1) two cells run side by side without one
  thread each fought over the processor and crawled; each cell now has one thread, as in experiment 58. (2)
  The first full-length practice pass stopped near its end: the lens leaves rounding dust below zero in a
  cloud, and a chance cannot be negative; clouds are now cut off at zero. (3) After 5 cell-seconds TRIO a
  had lost 9 messages where ALL-HOP and FINE, from the same cell, had lost none; eight starting cells lived
  10 seconds each way showed no difference (73 against 74 messages taken apart by second 5), so it was that
  cell's luck.
- First guesses that practice showed wrong. (1) ALL-HOP was expected to manage a few cell-seconds; it
  manages about 15, because our all-hop program is far lighter than the authors' (it looks up no table of
  7,000 reactions in every box), which also makes its comparison with their graphics card loose. (2) TRIO
  was expected to reach about the paper's 20 minutes; it goes about twice as far, so S10 was added and
  flagged. (3) The wave computer's pass for all the proteins was expected to show something each second;
  it shows an even field every time, because a protein crosses this cell in about a hundredth of a second.
  What the pass says is that the 68,000 proteins need no following; its passes with content are the
  short ones (S2a, S2b). (4) The quantum machine was first set to repeat a pass in every minute of cell
  life; at a second a pass that was a tenth of the time, and it was set to every five minutes before the
  first practice pass of this file. (5) A fifth arrangement (TRIO without the quantum machine) was dropped
  for S7's measured seconds, and the freed core given to a second TRIO cell.
- Limits. This is the authors' 3D model with their numbers, written again and simplified (cell_space.py's
  list): a reproduction with stated differences, nothing new to science. One cell an arrangement, two for
  TRIO, so every comparison between arrangements carries one cell's luck. ALL-HOP overlaps the others for
  about 15 seconds of a 105-minute life, so "the shortcut agrees with hopping everything" rests on S2a, S2b
  and S4, not on whole lives side by side. Only the paper's text could be compared, not its figures, and
  how the paper averaged its half-lives is not known to us. The speed comes from an ordinary-computer
  shortcut (not following molecules whose places change nothing in this model, and a longer step for the
  slow ones), not from the wave computer or the quantum machine, which here are slower ways of doing what
  the processor does; on a real quantum computer a field could be neither loaded nor read back whole. The
  shortcut is right for this model, where a protein's place matters only for meeting SecY; a model with
  crowding or with enzymes that must meet in space would need the proteins followed. Past minute 20 the
  cell copies no DNA and keeps its shape, so what S10 shows is the rules running on, not a cell.
  Everything is a simulation.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')    # one core a cell
import sys, time, multiprocessing as mp, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # with python -I the script's own folder is not searched; add it (ours, not the data's)
import cell_life, cell_space as cs

PAPER = dict(rnap=63.0, ribo=220.0, half=1.97, reads=4.0); SPAN = 1200          # the paper's 3D averages, and its span: 20 minutes of cell life
GPU = 1200 / (8 * 3600.0)                                                       # the authors' Tesla V100: 20 minutes of cell life in 8 hours

def live(job):
    label, mode, seed, rep, X, budget = job; t0 = time.time()
    P = cell_life.load(X + 'CME_ODE/'); C = cs.Cell3D(P, seed, X + 'RDME_gCME_ODE/', mode, rep, deadline=t0 + budget); setup = time.time() - t0
    while C.step(): pass
    o = C.result(); o.update(label=label, seed=seed, rep=rep, setup=setup, total=time.time() - t0); return o

def at(o, name, t):
    """A column of the cell's record at second t (0 at the start)."""
    return float(o['rows'][t - 1][cs.COLS.index(name)]) if t > 0 else 0.0
def mean(o, name, a, b): i = cs.COLS.index(name); return float(np.mean([r[i] for r in o['rows'][a:b]]))
def clock(sec): return '%d min %04.1f s' % (sec // 60, sec % 60)

def main():
    X = sys.argv[1].rstrip('/') + '/'; MODE = sys.argv[2] if len(sys.argv) > 2 else 'run'; RUN = MODE == 'run'; T0 = time.time(); HOLD = {}
    BUDGET = 600.0 if RUN else float(os.environ.get('CELL_BUDGET', 150)); BASE = 59000 if RUN else 900000
    jobs = [('ALL-HOP', 'allhop', BASE + 1, 1, X, BUDGET), ('FINE', 'fine', BASE + 1, 1, X, BUDGET), ('TRIO a', 'trio', BASE + 1, 1, X, BUDGET), ('TRIO b', 'trio', BASE + 2, 2, X, BUDGET)]
    with mp.get_context('fork').Pool(4) as pool: res = pool.map(live, jobs, chunksize=1)
    if os.environ.get('CELL_DUMP'): import json; json.dump(res, open(os.environ['CELL_DUMP'], 'w'))     # the raw measurements, for safe keeping (not in git)
    A, F, Ta, Tb = res; trio = [Ta, Tb]; reach = lambda o: o['t'] + o['partial']
    def mark(key, ok): HOLD[key] = bool(ok); return 'HOLDS' if ok else 'DOES NOT HOLD'
    print('Experiment 59: the smallest cell in three dimensions, %d seconds of computing for each arrangement (%s)' % (BUDGET, 'the run' if RUN else 'practice'))
    print('seeds %d, %d; four arrangements side by side, one core each; the whole thing took %.1f s' % (BASE + 1, BASE + 2, time.time() - T0))
    print('\nThe cell on the grid: %s boxes a protein or a message may be in (%s of them the shell under the membrane), %s for a polymerase;' % tuple('{:,}'.format(v) for v in Ta['sites'][:1] + Ta['sites'][2:] + Ta['sites'][1:2]))
    print('503 ribosomes, 120 degradosomes, 66 SecY, 187 polymerases, %d messages at the start (%d in cell b), %s proteins that drift (those in the membrane are not counted).' % (Ta['messages0'], Tb['messages0'], '{:,}'.format(Ta['nptn'])))
    # ---- S1
    print('\nS1  Where each arrangement got to in %d seconds of computing' % BUDGET)
    what = {'allhop': 'every molecule, every 30 us', 'fine': 'polymerases, messages: 30 us', 'trio': 'polymerases, messages: 120 us'}
    print('    %-8s %-30s %8s %10s %18s %14s %12s' % ('', 'what hops', 'hopping', 'set-up s', 'cell time reached', 's a cell-sec', 'x cell life'))
    for o in res:
        r = reach(o); per = (o['total'] - o['setup']) / max(r, 1e-9)
        print('    %-8s %-30s %8s %10.1f %18s %14.2f %12.3f' % (o['label'], what[o['mode']], '{:,}'.format(o['hopping'] + o['moving']), o['setup'], clock(r), per, r / o['total']))
    print('    the authors\' own program on their graphics card (a Tesla V100; the paper: 8 hours for 20 minutes of cell life): %.1f cell-seconds in %d s' % (GPU * BUDGET, BUDGET))
    print('    TRIO a passed the paper\'s 20 minutes of cell life after %s of computing' % (('%.0f s' % Ta['rows'][SPAN - 1][1]) if Ta['t'] >= SPAN else 'more than the time given (not reached)'))
    # ---- S2
    se = float(np.sqrt(0.16 * 0.84 / A['nptn'])); print('\nS2  The wave computer against literal hopping: the proteins\' share in the shell as they spread (they start with a fifth there)')
    print('    %10s %14s %14s %12s      (the hopped share\'s sampling error: %.4f)' % ('after ms', 'hopped', 'wave field', 'difference', se)); worst = None
    if len(A['share']) == len(Ta['share']):
        worst = 0.0
        for (ms, h), (ms2, w) in zip(A['share'], Ta['share']): print('    %10.2f %14.4f %14.4f %+12.4f' % (ms, h, w, w - h)); worst = max(worst, abs(w - h))
        print('    largest difference %.4f; bar: under 0.006 at all six times: %s' % (worst, mark('S2a', worst < 0.006)))
    else: print('    ALL-HOP did not get through the first tenth of a second: %s' % mark('S2a', False))
    print('    a new membrane protein\'s cloud: the share caught by a SecY within 50 ms, from 20 ribosomes, read off the wave computer\'s cloud and counted on 20,000 hopped walkers'); dc = []
    for o in trio: c = o['cloud']; dc.append(abs(c[0] - c[1])); print('    %-8s cloud %.4f, hopped %.4f (sampling error %.4f), difference %+.4f' % (o['label'], c[0], c[1], np.sqrt(c[1] * (1 - c[1]) / c[2]), c[0] - c[1]))
    print('    bar: both within 0.015: %s' % mark('S2b', max(dc) < 0.015))
    w = Ta['wave']; wb = Tb['wave']; print('    wave passes in all (cell a): %s, of them %s in the loops that shape the wall plates for %d pass lengths; %.1f s' % ('{:,}'.format(w[0]), '{:,}'.format(w[1]), w[3], w[2]))
    print('    after every second\'s pass the protein field was even to %.1e (a) and %.1e (b): a second is long enough to spread a protein everywhere' % (Ta['uneven'], Tb['uneven']))
    # ---- S3
    q = Ta['q']; qb = Tb['q']; qd = max(Ta['qdiff'], Tb['qdiff']); per_w = w[2] / max(w[0], 1)
    print('\nS3  The quantum machine repeats some of the wave computer\'s passes with its own gates (18 units, a list of 262,144 numbers)')
    print('    passes repeated: %d (a), %d (b); gates a pass: %d; largest difference from the wave computer\'s answer, relative: %.1e; bar: under 1e-9: %s' % (q[0], qb[0], q[2], qd, mark('S3', q[0] > 0 and qb[0] > 0 and qd < 1e-9)))
    print('    seconds a pass: quantum machine %.2f, wave computer %.4f (%.0f times as long)' % (q[1] / max(q[0], 1), per_w, q[1] / max(q[0], 1) / per_w))
    # ---- S4
    tf = F['t']; print('\nS4  Does the four-times-longer step change the cell? FINE against TRIO, over the %d cell-seconds FINE finished' % tf)
    print('    bindings that happened, as a share of what an evenly stirred cell would expect'); print('    %-8s %22s %22s %22s' % ('', 'message on ribosome', 'message on degradosome', 'polymerase on gene')); ok4 = tf >= 60; rat = {}
    for o in (F, Ta, Tb):
        t = min(tf, o['t']); rat[o['label']] = [at(o, k, t) / max(at(o, x, t), 1e-9) for k, x in (('rib', 'x_rib'), ('degb', 'x_deg'), ('gene', 'x_gene'))] if t else [0, 0, 0]
        print('    %-8s %22s %22s %22s' % ((o['label'],) + tuple('%.3f (%d)' % (rat[o['label']][i], at(o, k, t)) for i, k in enumerate(('rib', 'degb', 'gene')))))
    d = [abs(rat['FINE'][i] - rat['TRIO a'][i]) for i in range(3)]; ok4 = ok4 and d[0] < 0.05 and d[1] < 0.10 and d[2] < 0.10
    print('    FINE against TRIO a (the same starting cell): differences %.3f, %.3f, %.3f; bars: 0.05, 0.10, 0.10: %s' % (d[0], d[1], d[2], mark('S4', ok4)))
    if tf > 150:
        print('    means from second 120 to %d:  %8s %10s %12s' % (tf, 'messages', 'ribosomes', 'polymerases'))
        for o in (F, Ta, Tb):
            if o['t'] >= tf: print('    %-28s %8.1f %10.1f %12.1f' % (o['label'], mean(o, 'messages', 120, tf), mean(o, 'ribo', 120, tf), mean(o, 'rnap', 120, tf)))
    # ---- S5, S6
    print('\nS5  Does it matter where things are? TRIO, the paper\'s span (the first 20 minutes, or as far as reached): bindings as a share of the stirred expectation')
    for o in trio:
        t = min(SPAN, o['t'])
        if t: print('    %-8s to second %4d: ribosome %.3f (%d), degradosome %.3f (%d), gene %.3f (%d)' % (o['label'], t, at(o, 'rib', t) / at(o, 'x_rib', t), at(o, 'rib', t), at(o, 'degb', t) / at(o, 'x_deg', t), at(o, 'degb', t), at(o, 'gene', t) / at(o, 'x_gene', t), at(o, 'gene', t)))
    print('\nS6  Against the paper\'s 3D averages, over the paper\'s span (the first 20 minutes of cell life); bars: within a fifth of the paper\'s figure')
    full = [o for o in trio if o['t'] >= SPAN]; vals = {}
    for o in full:
        vals[o['label']] = dict(rnap=mean(o, 'rnap', 0, SPAN), ribo=mean(o, 'ribo', 0, SPAN), half=np.log(2) * at(o, 'msec', SPAN) / max(at(o, 'broken', SPAN), 1) / 60, reads=at(o, 'proteins', SPAN) / max(at(o, 'broken', SPAN), 1))
    names = dict(rnap='polymerases reading a gene, of 187', ribo='ribosomes making a protein, of 503', half='a message\'s half-life, minutes', reads='proteins made from one message')
    print('    %-38s %10s %10s %10s %10s %16s' % ('', 'TRIO a', 'TRIO b', 'mean', 'paper', 'bar'))
    for k in ('rnap', 'ribo', 'half', 'reads'):
        if len(full) == 2:
            a, b = vals['TRIO a'][k], vals['TRIO b'][k]; m = (a + b) / 2; lo, hi = 0.8 * PAPER[k], 1.2 * PAPER[k]
            print('    %-38s %10.2f %10.2f %10.2f %10.2f %7.2f to %-6.2f %s' % (names[k], a, b, m, PAPER[k], lo, hi, mark('S6 ' + k, lo <= m <= hi)))
        else: print('    %-38s not reached: %s' % (names[k], mark('S6 ' + k, False)))
    for o in full: print('    %-8s in those 20 minutes: %d messages made, %d taken apart, %d proteins made, %d put into the membrane; %d messages at the end; ATP %.2f mM' % (o['label'], at(o, 'made', SPAN), at(o, 'broken', SPAN), at(o, 'proteins', SPAN), at(o, 'inserted', SPAN), at(o, 'messages', SPAN), at(o, 'atp', SPAN)))
    # ---- S7
    print('\nS7  TRIO\'s computing time by machine')
    for o in trio:
        wv, qq = o['wave'][2], o['q'][1]; rest = o['total'] - wv - qq
        print('    %-8s ordinary computer %.1f s (hopping, chance events, chemistry, set-up); wave computer %.1f s (%s passes); quantum machine %.1f s (%d passes)' % (o['label'], rest, wv, '{:,}'.format(o['wave'][0]), qq, o['q'][0]))
        print('             without the other two, the ordinary computer alone would have had %.0f%% more time for the cell' % (100 * (wv + qq) / rest))
    # ---- S8
    print('\nS8  The cells stay alive (sugar is burnt at more than 0.05 mM a second at every minute mark), for the cells that passed two minutes'); alive = True; any8 = False
    for o in res:
        if o['t'] >= 120:
            any8 = True; g = [at(o, 'pgi', t) for t in range(60, o['t'] + 1, 60)]; a = [at(o, 'atp', t) for t in range(60, o['t'] + 1, 60)]; alive = alive and min(g) > 0.05
            print('    %-8s sugar burning %.3f to %.3f mM/s; ATP %.2f to %.2f mM (at the minute marks)' % (o['label'], min(g), max(g), min(a), max(a)))
    print('    %s' % mark('S8', alive and any8))
    # ---- S9, S10
    ta = A['t']; print('\nS9  The start, where all three overlap: after ALL-HOP\'s last full second (second %d), from the same starting cell' % ta)
    if ta:
        print('    %-8s %10s %10s %12s %10s %10s' % ('', 'messages', 'ribosomes', 'polymerases', 'proteins', 'bindings'))
        for o in (A, F, Ta): print('    %-8s %10d %10d %12d %10d %10d' % (o['label'], at(o, 'messages', ta), at(o, 'ribo', ta), at(o, 'rnap', ta), at(o, 'proteins', ta), at(o, 'rib', ta) + at(o, 'degb', ta) + at(o, 'gene', ta)))
    c = [np.array(o['capt']) for o in res]
    print('    a new membrane protein\'s wait for a SecY, mean seconds (count): ALL-HOP %s; FINE %.3f (%d); TRIO a %.3f (%d); TRIO b %.3f (%d)' % (('%.3f (%d)' % (c[0].mean(), len(c[0]))) if len(c[0]) else 'none yet', c[1].mean(), len(c[1]), c[2].mean(), len(c[2]), c[3].mean(), len(c[3])))
    print('\nS10 Beyond the paper\'s span (reported only: the published 3D model has no DNA copying and a fixed shape, and its authors stopped at 20 minutes)')
    for o in trio:
        if o['t'] > SPAN: t = o['t']; print('    %-8s at %s: %d messages, %d ribosomes at work, %d polymerases at work, ATP %.2f mM; since minute 20: %d messages made, %d proteins' % (o['label'], clock(t), at(o, 'messages', t), at(o, 'ribo', t), at(o, 'rnap', t), at(o, 'atp', t), at(o, 'made', t) - at(o, 'made', SPAN), at(o, 'proteins', t) - at(o, 'proteins', SPAN)))
    print('\nMarks: %d of %d hold (%s)' % (sum(HOLD.values()), len(HOLD), ', '.join('%s %s' % (k, 'yes' if v else 'no') for k, v in HOLD.items())))

if __name__ == '__main__': main()
