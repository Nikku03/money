"""Experiment 57: the smallest living cell, at the level of a balance sheet. The person, after being told a
whole human cell is out of reach but the simplest bacterium has been done: "try it on syn3a cell first see if
we can simulate that."

JCVI-syn3A is a bacterium built in the laboratory with the smallest genome of any cell that grows by itself:
543,379 letters, 493 genes. Its makers and their colleagues published its parts list: the genome (NCBI
CP016816.2), the 338 chemical reactions its 155 metabolic genes are known to run and which gene makes which
enzyme (Breuer and others, eLife 8:e36842, 2019), how many copies of each protein a cell holds, and, for every
gene, whether the cell survives when the gene is broken (a laboratory test in which a jumping piece of DNA
lands in genes at random; a gene that is never found broken in the survivors is needed).

This experiment is the first of two levels. It asks what the cell must do to keep its books balanced: every
substance made as fast as it is used, the cell taking what it can from its food, and growing as fast as that
allows (flux balance analysis, Varma and Palsson 1994). Nothing moves in time here; that is the next level
(the same authors' model with rates, Thornburg and others, Cell 185:345, 2022, which is to be tried next).

Everything is written here from the published files, read as data: the network file, the laboratory table
and the capacity table. No program of the authors is run. The balance is a linear programme solved with
scipy. A gene is taken out by closing every reaction that needs it (a reaction with two alternative enzymes
stays open until both are gone; one whose enzyme has several parts closes when any part is gone). A deletion
is lethal when the cell can no longer grow, or when the closed reaction is one the model says must run (the
proton pump and protein turnover), which is the paper's own rule ("growth rate is zero or the problem becomes
infeasible").

Usage: python -I cell_run.py DATA            the run: the network as published in eLife 2019
       python -I cell_run.py DATA practice   the practice pass: the authors' later variant of the network
                                             (2022), which the laboratory table was not scored against
DATA holds the downloaded files (not kept in git): iMB155_elife.xml and iMB155_2022.xml (the network),
elife-supp3-v3.xlsx (the laboratory table), elife-supp7-v3.xlsx (capacities), CP016816.2.gb (the genome).

Readings, fixed before the run
C1  The parts list is the published one: 493 genes (452 for proteins, 38 for RNA, 3 broken ones) on 543,379
    letters, and a network of 338 reactions, 304 substances and 155 genes.
C2  Growth: the balanced cell doubles in the paper's 2.02 hours, within 1%. (Measured: about 105 minutes.)
C3  Taking out each of the 155 genes in turn gives the paper's own verdicts in at least 153.
C4  Against the laboratory: counting "needed" as the laboratory's essential or quasi-essential (the cell
    lives but grows badly), the model is right for at least 85% of the 153 genes that can be scored, and
    it never calls a gene needed that the laboratory found dispensable.
C5  Its misses are all on one side: at least 15 genes it calls dispensable are needed in the laboratory.
C6  Two genes at a time: among the genes that are dispensable one by one, exactly one pair is lethal
    together, the two amino acid permeases (0876 and 0878), as the paper reports.
C7  Capacity: of the reactions for which a capacity can be worked out (copies of the enzyme times how fast
    one copy works), the paper counts 105, of which 86 carry flux and 19 are asked for more than their
    capacity. Ours: within 3, 6 and 5 of those.
C8  Room to spare, which is what a drug has to overcome: of the reactions of needed genes that carry flux
    and have a capacity at or above their need, more than half keep full growth with half the enzyme
    blocked, and at least a quarter with nine tenths blocked.
C9  The whole of it (the balance, 155 single deletions, every pair of dispensable genes, the capacity
    scans) runs in under two minutes on this machine.

Known before the run
- Looked at while building, on the eLife network itself: the balance gave 0.34239 per hour, a doubling time
  of 2.0244 hours, the paper's figure to the last digit; taking out each gene gave 114 lethal by growth
  alone and 123, the paper's count, once a closed must-run reaction counts as lethal (the eight parts of the
  proton pump and the protein-turnover gene: with those reactions simply closed the model grows slightly
  FASTER, because they cost energy). The table against the laboratory was seen in that look as well. So
  C2 to C5 are checks that the file gives what the probe gave, not blind readings.
- Not looked at before the run on the eLife network: pairs of genes (C6), capacities (C7, C8) and the time
  (C9). The practice pass ran those on the 2022 variant of the network only (out/cell_practice.out): that
  variant, with other food limits, doubles in 61 minutes; 122 single deletions lethal; two lethal pairs
  (0114 with 0697 as well as 0876 with 0878); capacities for 103 reactions, 84 carrying flux, 20 over
  capacity; 55 reactions with room to spare, of which 91% keep full growth at half blocked and 80% at nine
  tenths. The marks of C8 were written before that pass and are left as written, far below what it showed.
- The first practice pass counted the laboratory table by its older gene names, which repeat, and so
  miscounted the parts list (486 genes); and it reported every lethal deletion as "a must-run reaction",
  which was wrong wording. Both were fixed before the run.
- The paper's own score against the laboratory (its Table 4): of 153 genes, 101 needed in both, 22 called
  needed where the laboratory says quasi-essential, 4 called dispensable where the laboratory says
  essential, 14 called dispensable where it says quasi-essential, 12 dispensable in both, none called needed
  that the laboratory found dispensable. Accuracy 88% with quasi-essential counted as needed.
- Limits: a balance sheet has no time, no amounts and no doses: an enzyme is either there or not, and a cell
  that the laboratory finds sick but alive cannot be told from a healthy one. The 155 genes are a third of
  the genome; the other 338 (the machinery that copies DNA and makes proteins, and 91 genes nobody can name
  a job for) are not in it. The growth rate rests on measured food uptake and an energy cost fitted by the
  authors. Capacities use turnover numbers measured in other organisms. This is the authors' model run on
  our own solver: it shows we can run it and that it scores as they say, not that we found anything new.
"""
import sys, re, time, hashlib, itertools, numpy as np, xml.etree.ElementTree as ET
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

SHA = {'iMB155_elife.xml': '068b6be71c083dd5', 'iMB155_2022.xml': '1b0aa97d734f3933', 'elife-supp3-v3.xlsx': 'b9c4972141d0dea8',
       'elife-supp7-v3.xlsx': '2800fb36b9f8a354', 'CP016816.2.gb': '68df484b43bfb6fb'}
FBC = '{http://www.sbml.org/sbml/level3/version1/fbc/version2}'

def read_sbml(path):
    """A flux-balance model from an SBML file (fbc package), read by hand: substances, reactions with their
    allowed ranges, the objective and each reaction's gene rule."""
    root = ET.parse(path).getroot(); ns = {'s': root.tag.split('}')[0][1:]}; model = root.find('s:model', ns)
    par = {p.get('id'): float(p.get('value')) for p in model.find('s:listOfParameters', ns)}
    mets = [sp.get('id') for sp in model.find('s:listOfSpecies', ns)]; mi = {m: i for i, m in enumerate(mets)}
    gp = {g.get(FBC + 'id'): g.get(FBC + 'label') for g in model.find(FBC + 'listOfGeneProducts')}
    R = model.find('s:listOfReactions', ns); rx = []; S = lil_matrix((len(mets), len(R)))
    def rule(node):
        tag = node.tag.replace(FBC, '')
        return gp[node.get(FBC + 'geneProduct')] if tag == 'geneProductRef' else (tag, [rule(c) for c in node])
    for j, r in enumerate(R):
        for side, sign in (('s:listOfReactants', -1), ('s:listOfProducts', 1)):
            L = r.find(side, ns)
            if L is not None:
                for sr in L: S[mi[sr.get('species')], j] += sign * float(sr.get('stoichiometry', 1))
        g = r.find(FBC + 'geneProductAssociation')
        rx.append(dict(id=r.get('id'), lb=par[r.get(FBC + 'lowerFluxBound')], ub=par[r.get(FBC + 'upperFluxBound')], rule=rule(g[0]) if g is not None and len(g) else None))
    obj = {}
    for o in model.find(FBC + 'listOfObjectives'):
        for f in o.find(FBC + 'listOfFluxObjectives'): obj[f.get(FBC + 'reaction')] = float(f.get(FBC + 'coefficient'))
    return dict(mets=mets, rx=rx, S=S.tocsr(), obj=obj, genes=sorted(set(gp.values())), idx={r['id']: j for j, r in enumerate(rx)})

def works(rule, out):
    """Does the reaction still have an enzyme when the genes in `out` are gone?"""
    if rule is None: return True
    if isinstance(rule, str): return rule not in out
    return all(works(c, out) for c in rule[1]) if rule[0] == 'and' else any(works(c, out) for c in rule[1])
def genes_of(rule):
    if rule is None: return set()
    return {rule} if isinstance(rule, str) else set().union(*[genes_of(c) for c in rule[1]])

def solve(M, lo, hi, c=None):
    if c is None:
        c = np.zeros(len(M['rx']))
        for k, v in M['obj'].items(): c[M['idx'][k]] = -v
    res = linprog(c, A_eq=M['S'], b_eq=np.zeros(M['S'].shape[0]), bounds=np.column_stack([lo, hi]), method='highs')
    return (res.fun, res.x) if res.status == 0 else (None, None)
def bounds(M): return np.array([r['lb'] for r in M['rx']]), np.array([r['ub'] for r in M['rx']])
MUST, NONE = -1.0, -2.0
def growth(M, out=()):
    """The fastest balanced growth with the genes in `out` removed. MUST when a reaction the model says must
    run has lost its enzyme, NONE when no balanced state exists at all."""
    lo, hi = bounds(M); out = set(out)
    for j, r in enumerate(M['rx']):
        if out and r['rule'] is not None and not works(r['rule'], out):
            if lo[j] > 0 or hi[j] < 0: return MUST
            lo[j] = hi[j] = 0.0
    f, x = solve(M, lo, hi); return NONE if f is None else -f
def lethal(mu): return mu < 1e-6

def thrifty(M):
    """The balanced state at full growth that moves the least material in total (so that the answer is one
    state and not any of many): each reaction split into a forward and a backward part."""
    lo, hi = bounds(M); f, x = solve(M, lo, hi); mu = -f; n = len(M['rx']); from scipy.sparse import hstack
    S2 = hstack([M['S'], -M['S']]).tocsr(); b = M['idx'][next(iter(M['obj']))]
    lo2 = np.concatenate([np.maximum(lo, 0), np.maximum(-hi, 0)]); hi2 = np.concatenate([np.maximum(hi, 0), np.maximum(-lo, 0)])
    lo2[b] = mu * (1 - 1e-9); res = linprog(np.ones(2 * n), A_eq=S2, b_eq=np.zeros(S2.shape[0]), bounds=np.column_stack([lo2, hi2]), method='highs')
    return mu, res.x[:n] - res.x[n:]

def need(M, j, mu):
    """The least flux (in size) reaction j must carry for the cell to keep growing at mu."""
    lo, hi = bounds(M); lo[M['idx'][next(iter(M['obj']))]] = mu * (1 - 1e-6); c = np.zeros(len(M['rx'])); c[j] = 1.0
    fmin, _ = solve(M, lo, hi, c); fmax, _ = solve(M, lo, hi, -c)
    if fmin is None or fmax is None: return 0.0, 0
    vmin, vmax = fmin, -fmax
    if vmin > 1e-9: return vmin, 1
    if vmax < -1e-9: return -vmax, -1
    return 0.0, 0

def table(path, sheet=0):
    import openpyxl
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[sheet]; rows = list(ws.iter_rows(values_only=True)); hdr = [str(h).strip() for h in rows[0] if h is not None]
    return [dict(zip(hdr, r[:len(hdr)])) for r in rows[1:] if r[0] is not None]

def main():
    DATA = sys.argv[1]; MODE = sys.argv[2] if len(sys.argv) > 2 else 'run'; RUN = MODE == 'run'; T0 = time.time(); HOLD = {}
    def say(*a): print(*a, flush=True)
    def verdict(nm, ok, text): HOLD[nm] = bool(ok); say(f"  {nm}: {'HOLD' if ok else 'FAIL'}. {text}")
    say(f"Experiment 57: the smallest living cell, JCVI-syn3A, as a balance sheet. Mode: {MODE}.\n")
    for fn, want in SHA.items():
        got = hashlib.sha256(open(f"{DATA}/{fn}", 'rb').read()).hexdigest()[:16]
        if got != want: raise SystemExit(f"{fn}: checksum {got}, expected {want}")
    net = 'iMB155_elife.xml' if RUN else 'iMB155_2022.xml'; M = read_sbml(f"{DATA}/{net}"); ROWS = table(f"{DATA}/elife-supp3-v3.xlsx"); LAB = {r['Locus name (syn1.0)']: r for r in ROWS if r['Locus name (syn1.0)']}

    say("C1. The parts list.")
    gb = open(f"{DATA}/CP016816.2.gb").read(); letters = len(re.sub(r'[^acgtn]', '', gb[gb.index('ORIGIN') + 6:].lower()))
    kinds = {}
    for r in ROWS: kinds[r['Feature type']] = kinds.get(r['Feature type'], 0) + 1
    rna = kinds.get('tRNA', 0) + kinds.get('rRNA', 0) + kinds.get('ncRNA', 0) + kinds.get('tmRNA', 0); genes = kinds.get('CDS', 0) + rna + kinds.get('pseudo', 0)
    say(f"  the genome file: {letters:,} letters, {len(re.findall(r'^     gene  ', gb, flags=re.M))} gene entries; the laboratory table: {kinds}")
    say(f"  so {genes} genes: {kinds.get('CDS', 0)} for proteins, {rna} for RNA ({kinds.get('tRNA', 0)} transfer, {kinds.get('rRNA', 0)} ribosomal, {kinds.get('ncRNA', 0) + kinds.get('tmRNA', 0)} other), {kinds.get('pseudo', 0)} broken; plus {kinds.get('manip', 0)} put in for handling the genome in yeast")
    say(f"  the network ({net}): {len(M['rx'])} reactions, {len(M['mets'])} substances, {len(M['genes'])} genes; {sum(1 for r in M['rx'] if r['rule'] is None)} reactions have no gene")
    if RUN: verdict('C1', genes == 493 and kinds.get('CDS') == 452 and rna == 38 and letters == 543379 and (len(M['rx']), len(M['mets']), len(M['genes'])) == (338, 304, 155), f"{genes} genes ({kinds.get('CDS')} + {rna} + {kinds.get('pseudo')}), {letters:,} letters; {len(M['rx'])} reactions, {len(M['mets'])} substances, {len(M['genes'])} genes (published: 493; 452, 38, 3; 543,379; 338, 304, 155).")

    say("\nC2. Growth of the balanced cell.")
    t0 = time.time(); mu0 = growth(M); td = np.log(2) / mu0
    say(f"  fastest balanced growth {mu0:.5f} per hour: one doubling in {td:.3f} hours ({td * 60:.0f} minutes), worked out in {(time.time() - t0) * 1000:.0f} ms")
    say(f"  the paper's model: 2.02 hours. Measured in the laboratory: about 105 minutes, so this network is {abs(td * 60 / 105 - 1) * 100:.0f}% {'slower' if td * 60 > 105 else 'faster'} than the living cell")
    if RUN: verdict('C2', abs(td / 2.0244 - 1) < 0.01, f"{td:.4f} hours against the paper's 2.02 (mark: within 1%).")

    say("\nC3-C5. One gene out at a time.")
    t0 = time.time(); KO = {g: growth(M, [g]) for g in M['genes']}; t_single = time.time() - t0
    ours = {g: lethal(KO[g]) for g in KO}; must = [g for g in KO if KO[g] == MUST]; nobal = [g for g in KO if KO[g] == NONE]
    say(f"  {sum(ours.values())} of {len(ours)} deletions are lethal: {sum(ours.values()) - len(must) - len(nobal)} leave no growth, {len(nobal)} leave no balanced state, {len(must)} close a reaction the model says must run ({', '.join(g[-4:] for g in must)}); {t_single:.1f} s")
    slow = sorted((np.log(2) / KO[g], g) for g in KO if not ours[g] and abs(np.log(2) / KO[g] - td) > 0.004)
    say("  deletions that change the doubling time without killing: " + ", ".join(f"{g[-4:]} {t:.2f} h" for t, g in slow))
    if RUN:
        pub = {g: LAB[g]['Essentiality (FBA)'] for g in ours}; same = sum(1 for g in ours if ours[g] == (pub[g] == 'Essential'))
        verdict('C3', same >= 153, f"the same verdict as the paper's own for {same} of {len(ours)} genes (mark: 153).")
        tech = [g for g in ours if pub[g] == 'FBATechNoness']; score = [g for g in ours if g not in tech]; lab = {g: LAB[g]['Essentiality'] for g in score}
        T = {(a, b): sum(1 for g in score if ours[g] == a and lab[g] == b) for a in (True, False) for b in ('Essential', 'Quasiessential', 'Nonessential')}
        say(f"  against the laboratory, {len(score)} genes (two the paper sets aside because their reactions cannot run in the model):")
        say(f"    {'':28}{'model: needed':>16}{'model: dispensable':>20}")
        for b, name in (('Essential', 'lab: essential'), ('Quasiessential', 'lab: lives, grows badly'), ('Nonessential', 'lab: dispensable')): say(f"    {name:28}{T[(True, b)]:>16}{T[(False, b)]:>20}")
        right = T[(True, 'Essential')] + T[(True, 'Quasiessential')] + T[(False, 'Nonessential')]; strong = T[(True, 'Nonessential')]; miss = T[(False, 'Essential')] + T[(False, 'Quasiessential')]
        strict = (T[(True, 'Essential')] + T[(False, 'Quasiessential')] + T[(False, 'Nonessential')]) / len(score)
        say(f"    right for {right} of {len(score)} ({right / len(score) * 100:.0f}%) when 'grows badly' counts as needed; {strict * 100:.0f}% when it counts as dispensable")
        verdict('C4', right / len(score) >= 0.85 and strong == 0, f"right for {right / len(score) * 100:.1f}% (mark: 85%); genes called needed that the laboratory found dispensable: {strong} (mark: 0).")
        verdict('C5', miss >= 15, f"{miss} genes the model calls dispensable are needed in the laboratory ({T[(False, 'Essential')]} essential, {T[(False, 'Quasiessential')]} grow badly) (mark: at least 15).")

    say("\nC6. Two genes out at a time, among those dispensable one by one.")
    free = [g for g in ours if not ours[g]]; t0 = time.time(); pairs = [(a, b) for a, b in itertools.combinations(free, 2) if lethal(growth(M, [a, b]))]; t_pairs = time.time() - t0
    say(f"  {len(free)} genes, {len(free) * (len(free) - 1) // 2} pairs tried in {t_pairs:.1f} s; lethal together: {[(a[-4:], b[-4:]) for a, b in pairs]}")
    if RUN: verdict('C6', [tuple(sorted((a[-4:], b[-4:]))) for a, b in pairs] == [('0876', '0878')], f"{len(pairs)} lethal pair(s): {[(a[-4:], b[-4:]) for a, b in pairs]} (the paper: only 0876 with 0878).")

    say("\nC7. Does each enzyme have the capacity for what the balance asks of it?")
    CAP = {}
    for r in table(f"{DATA}/elife-supp7-v3.xlsx"):
        try: vmax = float(r['Vmax (mmol/gDwh)'])
        except (TypeError, ValueError): continue
        try: vmin = abs(float(r['Vmin (mmol/gDwh)']))
        except (TypeError, ValueError): vmin = None
        if r['Subsystem'] not in ('Exchange', 'Biomass production', 'Macromolecules') and 'R_' + str(r['Reaction ID']) in M['idx']: CAP['R_' + str(r['Reaction ID'])] = (vmax, vmin)
    t0 = time.time(); mu, v = thrifty(M); flowing = [k for k in CAP if abs(v[M['idx'][k]]) > 1e-9]
    over = [k for k in flowing if abs(v[M['idx'][k]]) > ((CAP[k][0] if v[M['idx'][k]] > 0 else (CAP[k][1] if CAP[k][1] is not None else CAP[k][0])) + 1e-12)]
    ratio = sorted((((CAP[k][0] if v[M['idx'][k]] > 0 else (CAP[k][1] if CAP[k][1] is not None else CAP[k][0])) / abs(v[M['idx'][k]])), k) for k in flowing)
    say(f"  capacities for {len(CAP)} reactions; {len(flowing)} carry flux in the thriftiest balanced state; {len(over)} are asked for more than their capacity")
    say("  the tightest (capacity as a share of what is asked): " + ", ".join(f"{k[2:]} {a:.3f}" for a, k in ratio[:6]))
    if RUN: verdict('C7', abs(len(CAP) - 105) <= 3 and abs(len(flowing) - 86) <= 6 and abs(len(over) - 19) <= 5, f"{len(CAP)} with a capacity, {len(flowing)} carrying flux, {len(over)} over capacity (the paper: 105, 86, 19; marks: within 3, 6, 5).")

    say("\nC8. Room to spare: how much of an enzyme can be blocked before growth is touched.")
    rows = []
    for k in flowing:
        j = M['idx'][k]; gs = genes_of(M['rx'][j]['rule'])
        if not gs or not any(ours.get(g, False) for g in gs): continue
        nd, sign = need(M, j, mu)
        if nd <= 0: continue
        cap = CAP[k][0] if sign > 0 else (CAP[k][1] if CAP[k][1] is not None else CAP[k][0])
        if cap >= nd: rows.append((1 - nd / cap, k, nd, cap))
    rows.sort(); spare = np.array([r[0] for r in rows]); half = float((spare >= 0.5).mean()) if len(rows) else 0.0; nine = float((spare >= 0.9).mean()) if len(rows) else 0.0
    say(f"  {len(rows)} reactions of needed genes carry a flux the cell cannot do without and have the capacity for it")
    say(f"  share that keep full growth with half the enzyme blocked: {half * 100:.0f}%; with nine tenths blocked: {nine * 100:.0f}%; with 99% blocked: {float((spare >= 0.99).mean()) * 100:.0f}%; the middle one tolerates {np.median(spare) * 100:.0f}%")
    say("  least room (a blocker bites soonest): " + ", ".join(f"{k[2:]} {s * 100:.0f}%" for s, k, _, _ in rows[:8]))
    say("  most room: " + ", ".join(f"{k[2:]} {s * 100:.2f}%" for s, k, _, _ in rows[-5:]))
    t_cap = time.time() - t0
    if RUN: verdict('C8', half > 0.5 and nine >= 0.25, f"{half * 100:.0f}% keep full growth at half blocked (mark: more than 50%), {nine * 100:.0f}% at nine tenths blocked (mark: 25%).")

    total = time.time() - T0
    say(f"\nC9. Time: the whole of it took {total:.1f} s on this machine ({t_single:.1f} s single deletions, {t_pairs:.1f} s pairs, {t_cap:.1f} s capacities).")
    if RUN: verdict('C9', total < 120, f"{total:.1f} s (mark: under 120).")
    if RUN: say(f"\nSummary: {sum(HOLD.values())} of {len(HOLD)} readings hold: " + ", ".join(f"{a} {'HOLD' if b else 'FAIL'}" for a, b in sorted(HOLD.items())) + ". The authors' published model on our own solver: a reproduction, not a discovery. Nothing here moves in time.")
    else: say("\nPractice pass on the 2022 variant of the network: no verdicts.")

if __name__ == '__main__': main()
