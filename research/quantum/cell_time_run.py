"""Experiment 58: the smallest living cell, moving in time. The person: "try it on syn3a cell first see if we
can simulate that." Experiment 57 did the cell as a balance sheet; this is the second level, where things move.

JCVI-syn3A's makers and their colleagues published a model of the whole cell with rates (Thornburg and others,
Cell 185:345, 2022, doi 10.1016/j.cell.2021.12.025; files at Zenodo, doi 10.5281/zenodo.5780120): every gene
read into messages and proteins by chance events, the DNA copied gene by gene, 175 chemical reactions as rate
equations, the membrane growing, all exchanged once a second for one cell cycle. Their program needs their
own simulator and roughly four hours of computing for one cell. This experiment re-writes that model as one
small simulator of our own (cell_parts.py reads the parts, cell_life.py lives the cell) and asks whether it
behaves as the paper says its cells do, and what such a thing is for: a drug is tried on it.

How the authors' files are used. Their data tables are read as data. The part of the model that exists only
inside their Python programs is read as text: the programs are never run or imported; Python's ast module
builds a tree from the text without executing it and the numbers are read off the tree (cell_parts.py). The
rules of gene reading, protein making, DNA copying, bill paying and growth were read by us in their program
text and written again in cell_life.py, whose header lists the differences that are ours (the loading of
transfer RNAs is followed as rate equations, not molecule by molecule; amounts are not rounded; a second or
third origin is a separate small machine; the solver's tolerances).

Usage: python -I cell_time_run.py DATA            the run: 28 cells, seeds from 58001
       python -I cell_time_run.py DATA practice   the practice pass: 10 cells, seeds from 900001
DATA is the folder CME_ODE of the authors' archive (not kept in git), holding model_data/ and program/.
Every cell lives 120 minutes of its own time (the paper's longest). Four cells at a time, one core each.
The cells: 12 untreated (4 in practice); thymidylate kinase blocked by 50%, 90% and 99%, 4 cells each (1, 1
and 2 in practice); deoxyribose-phosphate aldolase blocked by 99%, 4 cells (2 in practice). Blocking an enzyme
is multiplying its two speed constants by what is left; it stands in for a drug that holds that much of it.

Readings, fixed before the run (the paper's figures are for its well-stirred cells, 174 healthy of 207):
L1  The parts: our reader assembles 175 reactions (the authors' count) and 455 protein genes (their genome
    file).
L2  The first two minutes: the five sugar-burning speeds the authors saved from their own run (PGI 0.808,
    PFK 0.853, FBA 0.709, TPI 0.705, GAPD 1.409 mM a second) are matched within 15% by our middle cell.
L3  Staying alive: at least two thirds of the untreated cells still burn sugar at 120 minutes (in the paper
    16% ran out of the intermediate PEP, which the sugar uptake itself needs, so they never recover). The
    readings L4 to L8 are for the living cells, as the paper's are.
L4  Growth: the middle cell doubles its volume inside 56 to 72 minutes and its surface inside 88 to 112 (the
    paper's ranges), and at least half of the cells are inside each.
L5  DNA: the middle cell starts copying inside 3 to 36 minutes and has one full copy inside 56 to 90, and at
    least half of the cells are inside each.
L6  Proteins: at 105 minutes all proteins together are 1.75 to 2.25 times the start in the middle cell.
L7  Energy over minutes 2 to 10: glucose uptake within 20% of the paper's 15,000 molecules a second, ATP for
    pumping within 40% of 5,000 a second, ATP for loading transfer RNAs between 60% and 160% of 2,500, and
    the step PFK the largest single user of ATP inside the chemistry with at least 40%.
L8  Pools: ATP and GTP are higher at 120 minutes than at 10 in every living cell (the paper: they keep
    rising); the DNA letter dATP is under 0.01 mM at a ten-minute mark in at least half of them (the paper:
    it runs low and slows the copying).
L9  The drug test. With thymidylate kinase 99% blocked no living cell finishes copying its DNA and none gets
    past 1.5 chromosomes' worth; with it half blocked, and with the aldolase 99% blocked, the living cells
    finish within 10 minutes of the untreated cells' range (all but one at most in each group). The
    laboratory finds the first gene (0045) essential and the second (0732) dispensable.
L10 Time: the middle cell's two hours take under 900 seconds of one core.

Known before the run.
- The practice pass (out/cell_time_practice.out; seeds 900001 on; 14 minutes): 175 reactions, 455 genes;
  speeds at two minutes 0.765, 0.753, 0.707, 0.692, 1.265 (the worst 12% under theirs); 3 of 4 untreated
  cells alive (one died at minute 70); volume doubled at 63 to 73 minutes, surface at 92 to 106; copying
  started at 2.0 to 5.9 minutes (9.2 in the cell that died; 2.0 to 32 over all ten cells, their mean 11) and
  was done at 58 to 78; a second round in 3 of 3, at 65 to 103 minutes; DNA at the end 3.0 chromosomes'
  worth on average; proteins 2.07 to 2.27 times the start at 105 minutes; glucose 16,875 a second, pumping
  5,832 ATP, loading 3,145 ATP, PFK 49%; 26 times faster than the cell lives. The drug: half blocked,
  copied at minute 71; 90%, at minute 83; 99%, never (1.16 and 1.20 chromosomes' worth at the end, the cell
  still growing: surface doubled at minute 110 and 114); aldolase 99% blocked, one cell copied at minute 75
  and one died at minute 63.
- Where our cells are known to differ from the paper's, none of it a mark: ATP at two minutes is 3.79 mM
  against their 3.20 (at one minute 3.33 against 3.30); PFK takes 49% of the chemistry's ATP, the paper
  says 75%; the paper calls UTP and CTP roughly level, here UTP swings between 0.2 and 8 mM; ATP ends at 30
  to 56 mM and pyrophosphate at up to 128 mM, which no living cell holds (the paper says of its own
  phosphate and pyrophosphate that the high levels may be wrong for this cell; its figures were not
  available to us, only its text); single proteins: 37% of them, averaged over three cells, stand inside
  1.75 to 2.25 times their start, the paper has 77% over 174 cells (a protein with ten copies is made from
  one or two messages in a cell's life, or none, so the share rests on how many cells are averaged).
- Slips found in practice and mended before this was fixed: (1) the amino acids used were at first taken
  from the loaded transfer RNAs once a second, which capped protein making at one pool a second and left
  bills unpaid; they are now owed evenly through the second and paid by the authors' own fast step. (2) A
  line that clipped amounts at zero inside the solver made it crawl; removed. (3) The glucose figure was
  printed in the wrong unit. (4) Speeds were first read just after the bills were paid, where they are off;
  they are read at the end of the second's chemistry, as the authors save theirs.
- First guesses that practice showed wrong: the first drug target was thymidine kinase (gene 0140, which
  the laboratory finds essential). Blocked 99% it did not stop the copying: in this model a nucleotidase,
  written as a reversible step, runs backwards when phosphate is high and makes the same product from
  thymidine. That is a property of the published rate laws, not of a cell. The test was moved one step on,
  to thymidylate kinase, the only step to the DNA letter T in the model, before any run. The first thought
  of reading every cell, dead or alive, was dropped for the paper's own rule (healthy cells only).
- The run's printing and verdict lines were tried once on made-up cells (no cell lived, nothing kept) to catch
  typing errors before the long run.
- Limits. This is the authors' model, with their numbers, on our simulator: a reproduction with stated
  differences, not a discovery, and nothing here is new to science. Only their text and one saved example
  (two minutes, five speeds) could be compared, not their figures or full runs. The cell has no shape and
  does not divide; the ribosome count does not grow; nothing regulates genes; amounts of metabolites at
  the start are scaled from another bacterium. A drug here is a blocked enzyme: nothing about how a
  molecule reaches or binds it. The drug test shows what the model says, which for one gene agrees with
  the laboratory's essential/dispensable verdict; it is not a test of a real drug. Everything is a
  simulation.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')    # one core a cell
import sys, time, hashlib, multiprocessing as mp, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # with python -I the script's own folder is not searched; add it (ours, not the data's)
import cell_life

SHA = {'model_data/Central_AA_Zane_Balanced_direction_fixed_nounqATP.tsv': '3b86daa5d789be83', 'model_data/Nucleotide_Kinetic_Parameters.tsv': 'dd6313764727aa79',
       'model_data/lipid_NoH2O_balanced_model.tsv': 'b09eee8d8a8fbff4', 'model_data/transport_NoH2O_Zane-TB-DB.tsv': 'eb7f83a113835afb', 'model_data/iMB155_NoH2O.xml': '7fcbf208937cbb96',
       'model_data/GlobalParameters_Zane-TB-DB.csv': '1745c8590b76489a', 'model_data/syn3A.gb': 'f1d1d19b3624c839', 'model_data/syn2.gb': '89a188cbcbf36fa9', 'model_data/proteomics.xlsx': '15fcd1b557c2d816',
       'model_data/reconstruction.xlsx': '8c7bae7647c05774', 'model_data/mRNA_counts.csv': 'e229c361a7b8aa6b', 'model_data/trna_metabolites_synthase.csv': 'bafc768f4822a8dc',
       'program/defMetRxns.py': '26c324620daf3a71', 'program/lipid_patch.py': '4e38a83d3f9cc6c6', 'program/PPP_patch.py': '0b98bc768418961c', 'program/in_out.py': '0ba307adf58aec30'}
REF = dict(PGI=0.808334, PFK=0.852968, FBA=0.709221, TPI=0.705314, GAPD=1.409079)     # the authors' own saved run at two minutes, mM a second
MIN = 120; SA_START = 231875 + 270956; V_CAP = 6.70e-17
P = None

def live(job):
    """One cell lived for two hours; returns what was measured."""
    label, seed, block = job; t0 = time.time(); C = cell_life.Cell(P, seed, block=block); M = C.M; L = len(C.seq); F = cell_life.F0
    atp = M.N[M.ix['M_atp_c']]; o = dict(label=label, seed=seed, rows=[], t_vol=None, t_sa=None, dead=None, n_react=len(M.order), n_sub=len(C.names), n_genes=C.nG); ipgi = M.order.index('PGI')
    def ratio(): return (C.n0 + C.made).sum() / C.n0.sum()
    for _ in range(MIN * 60):
        C.step()
        if o['t_vol'] is None and C.V >= V_CAP * 0.99999: o['t_vol'] = C.t / 60
        if o['t_sa'] is None and C.SA >= 2 * SA_START: o['t_sa'] = C.t / 60
        if C.t % 60 == 0 and o['dead'] is None and C.flux[ipgi] < 0.05: o['dead'] = C.t / 60        # sugar burning has stopped (it runs at 0.6 to 0.9)
        if C.t == 60: o['atp1'] = C.conc('M_atp_c'); o['dnaa1'] = C.dnaa
        if C.t == 120: o['flux2'] = {k: float(C.flux[M.order.index(k)]) for k in REF}; o['atp2'] = C.conc('M_atp_c'); o['dnaa2'] = C.dnaa; cum2 = C.cum.copy(); ch2 = C.charge_cum; tot2 = dict(C.tot)
        if C.t == 600:                                    # the energy books of minutes 2 to 10, a second
            v = (C.cum - cum2) / 480; col = atp * v; use = -col[col < 0].sum(); ids = M.order
            o['budget'] = dict(glucose=float(v[ids.index('PGI')]), made=float(col[col > 0].sum()), pgk_pyk=float(col[ids.index('PGK')] + col[ids.index('PYK')]), used=float(use),
                               pfk=float(-col[ids.index('PFK')] / use), synthase=float(-col[ids.index('ATPase')] / use),
                               transport=float(-sum(col[i] for i, k in enumerate(ids) if (k.endswith('abc') or k == 'Kt6') and col[i] < 0)), charging=float((C.charge_cum - ch2) / 480),
                               rna=float((C.tot['ATP_trsc'] - tot2['ATP_trsc'] + C.tot['ATP_mRNAdeg'] - tot2['ATP_mRNAdeg']) / 480), gtp=float((C.tot['ATP_translat'] - tot2['ATP_translat']) / 480),
                               proteins=float((C.tot['aa'] - tot2['aa']) / 480))
        if C.t == 105 * 60: r = (C.n0 + C.made) / C.n0; o['r105'] = [float(x) for x in r]; o['band105'] = float(((r >= 1.75) & (r <= 2.25)).mean()); o['prot105'] = float(ratio())
        if C.t % 600 == 0 or C.t == 60:
            o['rows'].append(dict(min=C.t / 60, sa=C.SA / SA_START, vol=C.V / cell_life.V0, prot=float(ratio()), mrna=float(C.mrna.sum()), dna=1 + C.bp_done / L, atp=C.conc('M_atp_c'), gtp=C.conc('M_gtp_c'),
                                  utp=C.conc('M_utp_c'), ctp=C.conc('M_ctp_c'), datp=C.conc('M_datp_c'), dttp=C.conc('M_dttp_c'), pi=C.conc('M_pi_c'), ppi=C.conc('M_ppi_c'), unpaid=float(C.unpaid_total()),
                                  charged=float(sum(C.y[C.ix[ch]] for ch, un in C.payer.values()) / sum(C.y[C.ix[ch]] + C.y[C.ix[un]] for ch, un in C.payer.values()))))
    o.update(fire=[x / 60 for x in C.t_fire], done=[x / 60 for x in C.t_done], dna=1 + C.bp_done / L, prot=float(ratio()), events=C.tot['events'], rrna=C.rrna_made, wall=time.time() - t0,
             arms=[len(a) for a in C.armtag], armbp=float(sum(a.sum() for a in C.armn)), nrna=len(C.R), mrna0=float(o['rows'][0]['mrna']))
    return o

def main():
    global P
    DATA = sys.argv[1].rstrip('/') + '/'; MODE = sys.argv[2] if len(sys.argv) > 2 else 'run'; RUN = MODE == 'run'; T0 = time.time(); HOLD = {}; BASE = 58000 if RUN else 900000
    def say(*a): print(*a, flush=True)
    def verdict(nm, ok, text): HOLD[nm] = bool(ok); say(f"  {nm}: {'HOLD' if ok else 'FAIL'}. {text}")
    def rng(x, f='%.0f'): x = [v for v in x if v is not None]; return (f + ' to ' + f + ' (middle ' + f + ')') % (min(x), max(x), float(np.median(x))) if x else 'none'
    say(f"Experiment 58: the smallest living cell, JCVI-syn3A, moving in time. Mode: {MODE}.\n")
    files = ['model_data/' + f for f in ('Central_AA_Zane_Balanced_direction_fixed_nounqATP.tsv', 'Nucleotide_Kinetic_Parameters.tsv', 'lipid_NoH2O_balanced_model.tsv', 'transport_NoH2O_Zane-TB-DB.tsv',
             'iMB155_NoH2O.xml', 'GlobalParameters_Zane-TB-DB.csv', 'syn3A.gb', 'syn2.gb', 'proteomics.xlsx', 'reconstruction.xlsx', 'mRNA_counts.csv', 'trna_metabolites_synthase.csv')] + \
            ['program/' + f for f in ('defMetRxns.py', 'lipid_patch.py', 'PPP_patch.py', 'in_out.py')]
    for fn in files:
        got = hashlib.sha256(open(DATA + fn, 'rb').read()).hexdigest()[:16]
        if got != SHA[fn]: raise SystemExit(f"{fn}: checksum {got}, expected {SHA[fn]}")
    P = cell_life.load(DATA)                                # read once; the cells below are copies of this process
    nU, nD = (12, 4) if RUN else (4, 2)
    jobs = [('untreated', BASE + 1 + i, None) for i in range(nU)]
    for share, tag in ((0.5, 100), (0.9, 200), (0.99, 300)): jobs += [(f'thymidylate kinase blocked {share * 100:.0f}%', BASE + tag + 1 + i, {'TMPK': share}) for i in range(nD if (RUN or share == 0.99) else 1)]
    jobs += [('deoxyribose-phosphate aldolase blocked 99%', BASE + 401 + i, {'DRPA': 0.99}) for i in range(nD)]
    with mp.get_context('fork').Pool(4) as pool: res = pool.map(live, jobs, chunksize=1)
    if os.environ.get('CELL_DUMP'): import json; json.dump(res, open(os.environ['CELL_DUMP'], 'w'))     # the raw measurements, for safe keeping (not in git)
    A = [r for r in res if r['label'] == 'untreated']; r0 = A[0]; U = [r for r in A if r['dead'] is None]

    say("L1. The parts, as our reader assembled them from the authors' files.")
    say(f"  chemistry: {r0['n_react']} reactions; with the loading of transfer RNAs {r0['n_sub']} substances followed")
    say(f"  genes: {r0['n_genes']} for proteins, {r0['nrna'] - 2} for transfer RNAs, 2 ribosomal operons; the chromosome as {r0['arms'][0]} + {r0['arms'][1]} stretches, {r0['armbp']:,.0f} letters")
    say(f"  cells lived: {len(res)} ({len(A)} untreated), each for {MIN} minutes of its life, seeds from {BASE + 1}")
    if RUN: verdict('L1', r0['n_react'] == 175 and r0['n_genes'] == 455, f"{r0['n_react']} reactions (the authors' count: 175), {r0['n_genes']} protein genes (their genome file: 455).")

    say("\nL2. The first two minutes against the authors' own saved run (their example notebook), all untreated cells.")
    say(f"  {'':8}{'theirs':>9}{'ours, middle cell':>20}{'ours, range':>22}")
    worst = 0
    for k, ref in REF.items():
        x = [r['flux2'][k] for r in A]; md = float(np.median(x)); worst = max(worst, abs(md / ref - 1)); say(f"  {k:8}{ref:>9.3f}{md:>20.3f}{min(x):>14.3f} to {max(x):.3f}   mM a second")
    a1 = float(np.median([r['atp1'] for r in A])); a2 = float(np.median([r['atp2'] for r in A])); d2 = [r['dnaa2'] for r in A]
    say(f"  ATP at 1 and 2 minutes: theirs 3.30 and 3.20 mM; ours {a1:.2f} and {a2:.2f}. Free DnaA at 2 minutes: theirs 107 of 148; ours {rng(d2)}")
    if RUN: verdict('L2', worst <= 0.15, f"the five sugar-burning speeds are within {worst * 100:.0f}% of theirs at the worst (mark: 15%). ATP at 2 minutes is {abs(a2 / 3.20 - 1) * 100:.0f}% from theirs (not a mark; see Known before the run).")

    say("\nL3. Cells that stay alive. In the paper 33 of 207 cells (16%) ran out of the sugar-burning intermediate PEP, which stops sugar uptake for good;")
    say("    its figures are for the 174 healthy ones. A cell counts as dead here when its sugar burning has stopped at a minute mark.")
    say(f"  {'':46}{'seed':>8}{'died':>7}{'copy starts':>13}{'copy done':>11}{'2nd round':>11}{'volume x2':>11}{'surface x2':>12}{'DNA end':>9}{'proteins':>10}{'messages':>10}")
    mm = lambda x: f"{x:.1f}" if x is not None else '-'
    for r in res: say(f"  {r['label']:46}{r['seed']:>8}{mm(r['dead']):>7}{mm(r['fire'][0] if r['fire'] else None):>13}{mm(r['done'][0] if r['done'] else None):>11}{mm(r['fire'][1] if len(r['fire']) > 1 else None):>11}{mm(r['t_vol']):>11}{mm(r['t_sa']):>12}{r['dna']:>9.2f}{r['prot']:>10.2f}{r['rows'][-1]['mrna']:>10.0f}")
    say(f"  untreated cells alive at {MIN} minutes: {len(U)} of {len(A)}; they died at minute {', '.join(mm(r['dead']) for r in A if r['dead'] is not None) or '-'}")
    if RUN: verdict('L3', len(U) >= 2 * len(A) / 3, f"{len(U)} of {len(A)} untreated cells stay alive (mark: two thirds; the paper 84%). The readings below are for these, as the paper's are.")

    say("\nL4. Growth. The paper's cells: volume doubles at 56 to 72 minutes (mean 64), surface at 88 to 112 (mean 97).")
    tv = [r['t_vol'] for r in U]; ts = [r['t_sa'] for r in U]
    say(f"  ours: volume doubles at {rng(tv, '%.1f')} minutes, surface at {rng(ts, '%.1f')}")
    inv = sum(1 for x in tv if x is not None and 56 <= x <= 72); ins = sum(1 for x in ts if x is not None and 88 <= x <= 112)
    mid = lambda x: float(np.median([v for v in x if v is not None])) if any(v is not None for v in x) else float('nan')
    if RUN: verdict('L4', 56 <= mid(tv) <= 72 and 88 <= mid(ts) <= 112 and inv >= 0.5 * len(U) and ins >= 0.5 * len(U), f"the middle cell doubles its volume at minute {mid(tv):.1f} and its surface at {mid(ts):.1f} (marks: 56 to 72, 88 to 112); {inv} of {len(U)} cells are inside the paper's range for volume and {ins} of {len(U)} for surface (mark: half for each).")

    say("\nL5. Copying the DNA. The paper's cells: copying starts at 3 to 36 minutes (mean 10), is done at 56 to 90 (mean about 70);")
    say("    141 of 174 start a second round at 58 to 110 minutes (mean 82); DNA at the end 2.8 chromosomes' worth on average, 3.8 at most.")
    f1 = [r['fire'][0] if r['fire'] else None for r in U]; dn = [r['done'][0] if r['done'] else None for r in U]; f2 = [r['fire'][1] for r in U if len(r['fire']) > 1]; dna = [r['dna'] for r in U]
    say(f"  ours: copying starts at {rng(f1, '%.1f')} minutes, is done at {rng(dn, '%.1f')} ({sum(1 for x in dn if x is None)} cells not done by {MIN} minutes)")
    say(f"  a second round starts in {len(f2)} of {len(U)} cells, at {rng(f2, '%.1f')} minutes; DNA at the end {rng(dna, '%.2f')} chromosomes' worth, mean {float(np.mean(dna)):.2f}")
    inf = sum(1 for x in f1 if x is not None and 3 <= x <= 36); ind = sum(1 for x in dn if x is not None and 56 <= x <= 90)
    if RUN: verdict('L5', 3 <= mid(f1) <= 36 and 56 <= mid(dn) <= 90 and inf >= 0.5 * len(U) and ind >= 0.5 * len(U), f"the middle cell starts copying at minute {mid(f1):.1f} and is done at {mid(dn):.1f} (marks: 3 to 36, 56 to 90); {inf} of {len(U)} cells start inside the paper's range and {ind} of {len(U)} finish inside it (mark: half for each).")

    say("\nL6. Proteins. The paper: about 77,000 at the start; at 105 minutes 350 of 452 proteins (77%) stand at 1.75 to 2.25 times their start.")
    b = [r['band105'] for r in U]; p = [r['prot105'] for r in U]; mean = np.mean([r['r105'] for r in U], axis=0); bandm = float(((mean >= 1.75) & (mean <= 2.25)).mean())
    say(f"  ours: all proteins together at 105 minutes are {rng(p, '%.2f')} times the start")
    say(f"  proteins inside 1.75 to 2.25 times: {bandm * 100:.0f}% when each protein is averaged over the cells ({int(round(bandm * len(mean)))} of {len(mean)}); in single cells {rng([x * 100 for x in b])}%")
    say(f"  the averaged proteins run from {mean.min():.2f} to {mean.max():.2f} times their start, the middle one {float(np.median(mean)):.2f}")
    say(f"  messages (RNA copies of genes) in a cell: {rng([r['mrna0'] for r in U])} after a minute, {rng([r['rows'][-1]['mrna'] for r in U])} at the end (the paper: 150 on average at the start)")
    if RUN: verdict('L6', 1.75 <= float(np.median(p)) <= 2.25, f"all proteins together are {float(np.median(p)):.2f} times the start in the middle cell (mark: 1.75 to 2.25). The share of single proteins inside the band is {bandm * 100:.0f}% (the paper: 77% over 174 cells; not a mark, see Known before the run).")

    say("\nL7. The energy books, a second, over minutes 2 to 10 (middle cell). The paper's figures in brackets.")
    B = {k: float(np.median([r['budget'][k] for r in U])) for k in U[0]['budget']}; g = B['glucose']
    say(f"  glucose taken up: {g:,.0f} molecules (15,000)")
    say(f"  ATP made: {B['made']:,.0f}, of it {B['pgk_pyk']:,.0f} by the two sugar-burning steps (about 35,000 at first; 45,000 at most)")
    say(f"  ATP spent inside the chemistry: {B['used']:,.0f}; the largest single user is the step PFK with {B['pfk'] * 100:.0f}% (75%); the ATP synthase running backwards {B['synthase'] * 100:.0f}% (about 10%)")
    say(f"  pumping things in: {B['transport']:,.0f} ATP (about 5,000); loading transfer RNAs: {B['charging']:,.0f} ATP (about 2,500)")
    say(f"  reading genes and clearing messages: {B['rna']:,.0f} ATP; making proteins: {B['gtp']:,.0f} GTP for {B['proteins']:,.0f} amino acids joined")
    if RUN: verdict('L7', 0.8 <= g / 15000 <= 1.2 and 0.6 <= B['transport'] / 5000 <= 1.4 and 0.6 <= B['charging'] / 2500 <= 1.6 and B['pfk'] >= 0.4,
                    f"glucose {g / 15000 * 100:.0f}% of the paper's figure (mark: 80 to 120), pumping {B['transport'] / 5000 * 100:.0f}% (60 to 140), loading {B['charging'] / 2500 * 100:.0f}% (60 to 160), PFK the largest user with {B['pfk'] * 100:.0f}% (mark: 40 or more; the paper 75).")

    say("\nL8. The pools over the two hours (mM; middle cell at each time). The paper: ATP and GTP keep rising; UTP and CTP stay roughly level;")
    say("    phosphate and pyrophosphate swing the most; the DNA letter dATP runs low and slows the copying.")
    say(f"  {'minute':>8}" + ''.join(f"{k:>9}" for k in ('ATP', 'GTP', 'UTP', 'CTP', 'dATP', 'dTTP', 'Pi', 'PPi')) + f"{'loaded tRNA':>13}{'unpaid':>9}")
    mins = [x['min'] for x in U[0]['rows']]; med = lambda key, i: float(np.median([r['rows'][i][key] for r in U]))
    for i, m in enumerate(mins):
        if m in (1, 10, 30, 60, 90, 120): say(f"  {m:>8.0f}" + ''.join(f"{med(k, i):>9.2f}" for k in ('atp', 'gtp', 'utp', 'ctp', 'datp', 'dttp', 'pi', 'ppi')) + f"{med('charged', i) * 100:>12.0f}%{med('unpaid', i):>9.0f}")
    i10, iend = mins.index(10), len(mins) - 1; up = sum(1 for r in U if r['rows'][iend]['atp'] > r['rows'][i10]['atp'] and r['rows'][iend]['gtp'] > r['rows'][i10]['gtp'])
    utp = [[r['rows'][i]['utp'] for i in range(len(mins)) if mins[i] >= 10] for r in U]; swing = float(np.median([max(x) / max(min(x), 1e-3) for x in utp]))
    low = sum(1 for r in U if min(x['datp'] for x in r['rows']) < 0.01); top = max(r['rows'][iend]['atp'] for r in U)
    say(f"  the highest ATP at the end among the cells: {top:.0f} mM; pyrophosphate at the end: {rng([r['rows'][iend]['ppi'] for r in U])} mM")
    if RUN: verdict('L8', up == len(U) and low >= 0.5 * len(U), f"ATP and GTP are higher at the end than at minute 10 in {up} of {len(U)} cells (mark: all); dATP is under 0.01 mM at a ten-minute mark in {low} of {len(U)} (mark: half). UTP's highest reading after minute 10 is {swing:.0f} times its lowest in the middle cell (the paper calls it roughly level; not a mark, see Known before the run).")

    say("\nL9. A drug test in the computer: block one enzyme and let the cell live. Thymidylate kinase (gene 0045) is the one gate to the DNA letter T;")
    say("    the laboratory finds the gene essential. Deoxyribose-phosphate aldolase (gene 0732) the laboratory finds dispensable. Cells alive at the end only.")
    say(f"  {'':46}{'alive':>8}{'DNA copied':>12}{'done (min)':>24}{'DNA at end':>12}{'surface x2 (min)':>18}{'proteins at end':>17}")
    T = {}
    for lab in dict.fromkeys(r['label'] for r in res):
        X = [r for r in res if r['label'] == lab]; L = [r for r in X if r['dead'] is None]; dn_ = [r['done'][0] for r in L if r['done']]; T[lab] = L; sa_ = [r['t_sa'] for r in L if r['t_sa'] is not None]
        say(f"  {lab:46}{f'{len(L)} of {len(X)}':>8}{f'{len(dn_)} of {len(L)}':>12}{(rng(dn_, '%.0f') if dn_ else 'never'):>24}{(float(np.median([r['dna'] for r in L])) if L else float('nan')):>12.2f}{(float(np.median(sa_)) if sa_ else float('nan')):>18.1f}{(float(np.median([r['prot'] for r in L])) if L else float('nan')):>17.2f}")
    k99 = T['thymidylate kinase blocked 99%']; k50 = T['thymidylate kinase blocked 50%']; ctl = T['deoxyribose-phosphate aldolase blocked 99%']; und = [x for x in dn if x is not None]
    if RUN:
        stall = sum(1 for r in k99 if not r['done']); inr = lambda L: sum(1 for r in L if r['done'] and und and min(und) - 10 <= r['done'][0] <= max(und) + 10)
        verdict('L9', len(k99) > 0 and stall == len(k99) and max(r['dna'] for r in k99) < 1.5 and inr(ctl) >= len(ctl) - 1 and inr(k50) >= len(k50) - 1,
                f"with thymidylate kinase 99% blocked {stall} of {len(k99)} living cells never finish copying their DNA and none gets past {max([r['dna'] for r in k99] or [0]):.2f} chromosomes' worth (marks: all; under 1.5); with it half blocked {inr(k50)} of {len(k50)}, and with the aldolase 99% blocked {inr(ctl)} of {len(ctl)}, finish within 10 minutes of the untreated cells' range (mark: all but one at most).")

    w = [r['wall'] for r in res]; total = time.time() - T0; ev = float(np.median([r['events'] for r in U]))
    say(f"\nL10. Time. One cell's two hours took {rng(w)} seconds of one core here ({MIN * 60 / float(np.median(w)):.0f} times faster than the cell lives); {ev:,.0f} gene and DNA events in the middle living cell;")
    say(f"    all {len(res)} cells, four at a time: {total / 60:.1f} minutes. The paper: roughly 4 hours a cell for its own program.")
    if RUN: verdict('L10', float(np.median(w)) < 900, f"{float(np.median(w)):.0f} s a cell (mark: under 900).")
    if RUN: say(f"\nSummary: {sum(HOLD.values())} of {len(HOLD)} readings hold: " + ", ".join(f"{a} {'HOLD' if b else 'FAIL'}" for a, b in sorted(HOLD.items(), key=lambda kv: int(kv[0][1:]))) + ". The authors' published model on our own simulator: a reproduction with stated differences, not a discovery. Everything is a simulation.")
    else: say("\nPractice pass: no verdicts.")

if __name__ == '__main__': main()
